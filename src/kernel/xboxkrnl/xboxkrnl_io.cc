// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/logging.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xevent.h"
#include "xello/kernel/xfile.h"
#include "xello/kernel/xthread.h"
#include "xello/memory/memory.h"
#include "xello/vfs/vfs_device.h"
#include "xello/vfs/vfs_entry.h"
#include "xello/vfs/vfs_file.h"
#include "xello/vfs/virtual_file_system.h"

#include "xboxkrnl_internal.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xello::kernel::xboxkrnl {

namespace {

class DirectoryVfsFile final : public vfs::VfsFile {
 public:
  explicit DirectoryVfsFile(const std::shared_ptr<vfs::VfsEntry>& entry) noexcept
      : vfs::VfsFile(entry.get(), entry, entry ? entry->device_shared() : nullptr,
                     vfs::VfsFileAccess::kReadOnly) {}

  vfs::VfsStatus ReadSync(std::span<std::byte> /*buffer*/, std::uint64_t /*byte_offset*/,
                          std::size_t* out_bytes_read) override {
    if (out_bytes_read != nullptr) {
      *out_bytes_read = 0U;
    }
    return vfs::VfsStatus::kIsADirectory;
  }
};

// Authentic Xbox 360 / Windows NT wildcard matcher (FsRtlIsNameInExpression semantics).
// Supports standard '*', '?' as well as NT/XDK DOS wildcards translated by FindFirstFileA:
//   '<' (DOS_STAR): matches 0+ chars, not consuming the final '.' in text
//   '>' (DOS_QM):   matches 1 char (not final '.'), or 0 chars at '.' or end-of-name
//   '"' (DOS_DOT):  matches '.' or 0 chars at end-of-name
// Also matches trailing ".*" against extensionless names (e.g. "save*.*" vs "save01").
// Iterative O(|pattern| * |text|) DP with zero exponential backtracking.
[[nodiscard]] bool WildcardMatchIgnoreCase(std::string_view pattern, std::string_view text) {
  if (pattern.empty() || pattern == "*" || pattern == "*.*" || pattern == R"(<"<)") {
    return true;
  }

  const std::size_t text_len = text.size();
  const std::size_t last_dot = text.rfind('.');
  constexpr std::size_t k_stack_cap = 264U;
  std::array<std::uint8_t, k_stack_cap> stack_curr{};
  std::array<std::uint8_t, k_stack_cap> stack_next{};
  std::vector<std::uint8_t> heap_curr;
  std::vector<std::uint8_t> heap_next;

  std::uint8_t* curr = stack_curr.data();
  std::uint8_t* next = stack_next.data();
  if (text_len + 1U > k_stack_cap) {
    heap_curr.assign(text_len + 1U, 0U);
    heap_next.assign(text_len + 1U, 0U);
    curr = heap_curr.data();
    next = heap_next.data();
  }
  curr[0] = 1U;

  for (std::size_t p = 0U; p < pattern.size(); ++p) {
    std::fill_n(next, text_len + 1U, static_cast<std::uint8_t>(0U));
    const char pc = pattern[p];
    if (pc == '*') {
      bool active = false;
      for (std::size_t t = 0U; t <= text_len; ++t) {
        active = active || (curr[t] != 0U);
        if (active) {
          next[t] = 1U;
        }
      }
    } else if (pc == '<') {
      // DOS_STAR: 0+ characters, stopping before the final '.' in `text`.
      bool active = false;
      for (std::size_t t = 0U; t <= text_len; ++t) {
        active = active || (curr[t] != 0U);
        if (active) {
          next[t] = 1U;
        }
        if (t < text_len && t == last_dot) {
          active = false;
        }
      }
    } else if (pc == '?') {
      for (std::size_t t = 0U; t < text_len; ++t) {
        if (curr[t] != 0U) {
          next[t + 1U] = 1U;
        }
      }
    } else if (pc == '>') {
      // DOS_QM: 0 chars at '.' or end-of-name; 1 char otherwise (not final '.').
      for (std::size_t t = 0U; t <= text_len; ++t) {
        if (curr[t] == 0U) {
          continue;
        }
        if (t == text_len || text[t] == '.') {
          next[t] = 1U;
        }
        if (t < text_len && t != last_dot) {
          next[t + 1U] = 1U;
        }
      }
    } else if (pc == '"') {
      // DOS_DOT: matches literal '.' or 0 chars at end-of-name.
      for (std::size_t t = 0U; t <= text_len; ++t) {
        if (curr[t] == 0U) {
          continue;
        }
        if (t < text_len && text[t] == '.') {
          next[t + 1U] = 1U;
        } else if (t == text_len) {
          next[t] = 1U;
        }
      }
    } else {
      const int lower_p = std::tolower(static_cast<unsigned char>(pc));
      for (std::size_t t = 0U; t < text_len; ++t) {
        if (curr[t] != 0U && std::tolower(static_cast<unsigned char>(text[t])) == lower_p) {
          next[t + 1U] = 1U;
        }
      }
      // Match trailing ".*" against extensionless filenames (e.g. "save*.*" -> "save01").
      if (pc == '.' && (p + 2U == pattern.size()) && pattern[p + 1U] == '*' &&
          curr[text_len] != 0U) {
        next[text_len] = 1U;
      }
    }
    std::swap(curr, next);
  }

  return curr[text_len] != 0U;
}

[[nodiscard]] std::string ResolveObjectAttributesFullPath(KernelState& ks,
                                                          std::uint32_t obj_attr_ptr) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized() || obj_attr_ptr == 0U) {
    return {};
  }

  GuestObjectAttributes attr{};
  mem->CopyFromGuest(&attr, obj_attr_ptr, sizeof(attr));
  const std::string name = ReadGuestAnsiString(*mem, attr.object_name_ptr.Value());
  const std::uint32_t root_handle = attr.root_directory.Value();

  if (root_handle != 0U && root_handle != 0xFFFFFFFDU && root_handle != x_invalid_handle_value) {
    if (ObjectRef<XFile> parent = ks.object_table().LookupObject<XFile>(root_handle); parent) {
      std::string combined = parent->name();
      if (!name.empty()) {
        if (!combined.empty() && combined.back() != '\\') {
          combined.push_back('\\');
        }
        combined.append(name);
      }
      return vfs::VirtualFileSystem::NormalizePath(combined);
    }
  }
  return vfs::VirtualFileSystem::NormalizePath(name);
}

[[nodiscard]] vfs::VfsFileAccess DesiredAccessToVfsAccess(std::uint32_t desired_access,
                                                          bool is_directory) noexcept {
  if (is_directory) {
    return vfs::VfsFileAccess::kReadOnly;
  }
  const bool want_write = (desired_access & (x_generic_write | x_generic_all | x_file_write_data |
                                             x_file_append_data)) != 0U;
  const bool want_read =
      (desired_access & (x_generic_read | x_generic_all | x_file_read_data)) != 0U;
  if (want_write && want_read) {
    return vfs::VfsFileAccess::kReadWrite;
  }
  if (want_write) {
    return vfs::VfsFileAccess::kReadWrite;
  }
  return vfs::VfsFileAccess::kReadOnly;
}

void UpdateDispatcherHeaderSignal(memory::Memory* mem, const XObject& obj,
                                  std::int32_t signal_state) noexcept {
  const std::uint32_t guest_ptr = obj.guest_object_ptr();
  if (mem == nullptr || !mem->IsInitialized() || guest_ptr == 0U) {
    return;
  }
  if (mem->shadow_page_table().LoadAddress(guest_ptr + 4U).IsWritable()) {
    mem->Write<std::uint32_t>(guest_ptr + offsetof(GuestDispatcherHeader, signal_state),
                              static_cast<std::uint32_t>(signal_state));
  }
}

void ResetAsyncIoTargets(KernelState& ks, XFile& xfile, std::uint32_t event_handle) {
  memory::Memory* mem = ks.memory();
  xfile.ResetIoEvent();
  UpdateDispatcherHeaderSignal(mem, xfile, 0);

  const std::uint32_t clean_handle = event_handle & ~1U;
  if (clean_handle != 0U && event_handle != x_invalid_handle_value) {
    if (ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(clean_handle); ev) {
      (void)ev->Reset();
      UpdateDispatcherHeaderSignal(mem, *ev, 0);
    }
  }
}

void CompleteFileIoOperation(KernelState& ks, XboxkrnlState& krnl_state, XFile& xfile,
                             XThread* submitting_thread, std::uint32_t event_handle,
                             std::uint32_t apc_routine, std::uint32_t apc_context,
                             std::uint32_t io_status_ptr, std::uint32_t status,
                             std::uint32_t bytes_transferred) {
  if (ks.IsShuttingDown() || ks.IsTitleTerminationRequested()) {
    return;
  }
  memory::Memory* mem = ks.memory();
  if (mem != nullptr && mem->IsInitialized()) {
    WriteGuestIoStatus(*mem, io_status_ptr, status, bytes_transferred);
  }
  // Release fence guarantees guest data buffer + IO_STATUS_BLOCK stores are globally visible
  // before FILE_OBJECT.Event, hEvent, I/O APC, or IoCompletion port packets wake waiters.
  std::atomic_thread_fence(std::memory_order_release);

  xfile.SignalIoEvent();
  UpdateDispatcherHeaderSignal(mem, xfile, 1);

  const std::uint32_t clean_handle = event_handle & ~1U;
  if (clean_handle != 0U && event_handle != x_invalid_handle_value) {
    if (ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(clean_handle); ev) {
      UpdateDispatcherHeaderSignal(mem, *ev, 1);
      (void)ev->Set();
    }
  }

  const std::uint32_t clean_apc_routine = apc_routine & ~1U;
  if (clean_apc_routine != 0U && submitting_thread != nullptr) {
    // Authentic NT / Xbox 360 (`IopCompleteRequest` / `XAPILIB`): `ReadFileEx` / `WriteFileEx`
    // set bit 0 on `PIO_APC_ROUTINE` (`XapiFileIoCompletion | 1U`) to mark an XAPI UserMode
    // completion routine. Strip bit 0 before invoking the 4-byte-aligned PPC64 entry point and
    // queue as a **UserMode APC** (`apc_mode = 1U`) so it executes ONLY during alertable UserMode
    // waits (`SleepEx(..., TRUE)` / `NtWaitForSingleObjectEx(..., UserMode, TRUE)`) and wakes the
    // caller with `STATUS_USER_APC` (`0x000000C0` = `WAIT_IO_COMPLETION`).
    submitting_thread->EnqueueApc(clean_apc_routine, apc_context, io_status_ptr, 0U,
                                  /*kernel_routine=*/0U, /*guest_apc_ptr=*/0U, /*apc_mode=*/1U);
  }

  std::uint32_t port_handle = 0U;
  std::uint32_t completion_key = 0U;
  xfile.GetIoCompletion(&port_handle, &completion_key);
  // `[S6-KRN-03]`: NT suppresses IOCP packet delivery when an explicit APC routine is supplied,
  // when ApcContext == NULL, or when bit 0 is set on a valid Event handle (never on
  // INVALID_HANDLE_VALUE = 0xFFFFFFFF).
  const bool suppress_port = (apc_routine != 0U) || (apc_context == 0U) ||
                             (event_handle != x_invalid_handle_value && (event_handle & 1U) != 0U);
  if (port_handle != 0U && !suppress_port) {
    if (ObjectRef<XEvent> port_ev = ks.object_table().LookupObject<XEvent>(port_handle); port_ev) {
      std::scoped_lock lock(krnl_state.io_completion_mutex);
      if (const auto it = krnl_state.io_completions.find(port_ev.Get());
          it != krnl_state.io_completions.end() && !it->second.closed) {
        it->second.packets.push_back(XboxkrnlState::IoCompletionPacket{
            .key_context = completion_key,
            .apc_context = apc_context,
            .io_status = status,
            .io_information = bytes_transferred,
        });
        (void)port_ev->Set();
      }
    }
  }
}

[[nodiscard]] std::uint32_t AsyncIoZeroLengthReturnStatus(const XFile& xfile, std::uint32_t status,
                                                          std::uint32_t event_handle,
                                                          std::uint32_t apc_routine,
                                                          std::uint32_t apc_context) noexcept {
  std::uint32_t port_handle = 0U;
  xfile.GetIoCompletion(&port_handle, nullptr);
  const bool has_async_target = (event_handle != 0U && event_handle != x_invalid_handle_value) ||
                                (apc_routine != 0U) || (apc_context != 0U) || (port_handle != 0U);
  if (!xfile.is_sync() && has_async_target && NtSucceeded(status)) {
    return x_status_pending;
  }
  return status;
}

enum class ParsedFileOffsetKind : std::uint8_t {
  kCurrentPosition = 0U,
  kEndOfFile = 1U,
  kExplicit = 2U,
  kInvalid = 3U,
};

struct ParsedFileOffset {
  ParsedFileOffsetKind kind = ParsedFileOffsetKind::kCurrentPosition;
  std::uint64_t value = 0ULL;
};

[[nodiscard]] bool IsGuestIoBufferMapped(const memory::Memory& mem, std::uint32_t guest_addr,
                                         std::uint32_t length, bool require_write = false) noexcept;

[[nodiscard]] ParsedFileOffset ReadGuestFileOffset(const memory::Memory& mem,
                                                   std::uint32_t byte_offset_ptr) {
  if (byte_offset_ptr == 0U) {
    return ParsedFileOffset{.kind = ParsedFileOffsetKind::kCurrentPosition, .value = 0ULL};
  }
  if (!IsGuestIoBufferMapped(mem, byte_offset_ptr, sizeof(std::uint64_t))) {
    return ParsedFileOffset{.kind = ParsedFileOffsetKind::kInvalid, .value = 0ULL};
  }
  const auto raw = static_cast<std::int64_t>(mem.Read<std::uint64_t>(byte_offset_ptr));
  // NT special values:
  //   -1 (0xFFFFFFFFFFFFFFFF): FILE_WRITE_TO_END_OF_FILE
  //   -2 (0xFFFFFFFFFFFFFFFE): FILE_USE_FILE_POINTER_POSITION
  if (raw == -1) {
    return ParsedFileOffset{.kind = ParsedFileOffsetKind::kEndOfFile, .value = 0ULL};
  }
  if (raw == -2) {
    return ParsedFileOffset{.kind = ParsedFileOffsetKind::kCurrentPosition, .value = 0ULL};
  }
  if (raw < 0) {
    return ParsedFileOffset{.kind = ParsedFileOffsetKind::kInvalid, .value = 0ULL};
  }
  return ParsedFileOffset{
      .kind = ParsedFileOffsetKind::kExplicit,
      .value = static_cast<std::uint64_t>(raw),
  };
}

[[nodiscard]] std::span<std::byte> AcquireThreadLocalIoStagingBuffer(std::size_t desired_size) {
  constexpr std::size_t k_max_io_chunk = 1024U * 1024U;
  const std::size_t target = std::min<std::size_t>(desired_size, k_max_io_chunk);
  thread_local std::vector<std::byte> tls_staging;
  if (tls_staging.size() < target) {
    tls_staging.resize(target);
  }
  return {tls_staging.data(), target};
}

[[nodiscard]] bool HasPathDriveOrRootPrefix(std::string_view path) noexcept {
  if (path.empty()) {
    return false;
  }
  if (path.front() == '\\' || path.front() == '/') {
    return true;
  }
  for (std::size_t i = 0U; i < path.size(); ++i) {
    const char c = path[i];
    if (c == '\\' || c == '/') {
      return false;
    }
    if (c == ':') {
      return i > 0U;
    }
  }
  return false;
}

[[nodiscard]] bool StartsWithDevicePrefixIgnoreCase(std::string_view path) noexcept {
  constexpr std::string_view k_device_prefix = R"(\device\)";
  if (path.size() < k_device_prefix.size()) {
    return false;
  }
  for (std::size_t i = 0U; i < k_device_prefix.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(path[i])) !=
        static_cast<unsigned char>(k_device_prefix[i])) {
      return false;
    }
  }
  return true;
}

void CreateOrOpenFileImpl(KernelState& ks, cpu::ppc::PPCContext& ctx, std::uint32_t handle_ptr,
                          std::uint32_t desired_access, std::uint32_t obj_attr_ptr,
                          std::uint32_t io_status_ptr, std::uint32_t file_attributes,
                          std::uint32_t share_access, std::uint32_t create_disposition,
                          std::uint32_t create_options) {
  memory::Memory* mem = ks.memory();
  vfs::VirtualFileSystem* vfs = ks.vfs();
  if (mem == nullptr || !mem->IsInitialized() || vfs == nullptr || handle_ptr == 0U ||
      obj_attr_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::string path = ResolveObjectAttributesFullPath(ks, obj_attr_ptr);
  if (path.empty()) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_object_name_not_found, x_file_does_not_exist);
    ReturnStatus(ctx, x_status_object_name_not_found);
    return;
  }

  const bool request_dir = (create_options & x_file_directory_file) != 0U;
  const bool request_non_dir = (create_options & x_file_non_directory_file) != 0U;
  const bool is_sync =
      (create_options & (x_file_synchronous_io_alert | x_file_synchronous_io_nonalert)) != 0U;

  std::shared_ptr<vfs::VfsEntry> entry = vfs->ResolvePathShared(path);
  std::uint32_t disposition_info = x_file_opened;
  bool truncate_after_open = false;

  if (!entry && (create_disposition == x_file_open || create_disposition == x_file_overwrite)) {
    if (HleThunkDispatcher::IsHleTraceEnabled()) {
      XELLO_LOG_INFO(base::LogCategory::kKernel,
                     "HLE-IO tid={} open('{}', disp={}, sync={}) -> NO_SUCH_FILE",
                     XThread::GetCurrentThreadId(), path, create_disposition, is_sync);
    }
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_no_such_file, x_file_does_not_exist);
    ReturnStatus(ctx, x_status_no_such_file);
    return;
  }

  if (entry != nullptr) {
    if (create_disposition == x_file_create) {
      WriteGuestIoStatus(*mem, io_status_ptr, x_status_object_name_collision, x_file_exists);
      ReturnStatus(ctx, x_status_object_name_collision);
      return;
    }
    if (request_dir && !entry->is_directory()) {
      WriteGuestIoStatus(*mem, io_status_ptr, x_status_not_a_directory, 0U);
      ReturnStatus(ctx, x_status_not_a_directory);
      return;
    }
    if (request_non_dir && entry->is_directory()) {
      WriteGuestIoStatus(*mem, io_status_ptr, x_status_file_is_a_directory, 0U);
      ReturnStatus(ctx, x_status_file_is_a_directory);
      return;
    }
    if (create_disposition == x_file_supersede) {
      disposition_info = x_file_superseded;
      truncate_after_open = !entry->is_directory();
    } else if (create_disposition == x_file_overwrite ||
               create_disposition == x_file_overwrite_if) {
      disposition_info = x_file_overwritten;
      truncate_after_open = !entry->is_directory();
    } else {
      disposition_info = x_file_opened;
    }
  } else {
    if (create_disposition == x_file_open || create_disposition == x_file_overwrite) {
      WriteGuestIoStatus(*mem, io_status_ptr, x_status_no_such_file, x_file_does_not_exist);
      ReturnStatus(ctx, x_status_no_such_file);
      return;
    }
    vfs::VfsAttributes vfs_attrs =
        request_dir ? vfs::VfsAttributes::kDirectory : vfs::VfsAttributes::kNormal;
    if ((file_attributes & static_cast<std::uint32_t>(vfs::VfsAttributes::kReadOnly)) != 0U) {
      vfs_attrs |= vfs::VfsAttributes::kReadOnly;
    }
    const vfs::VfsStatus create_status = vfs->CreateEntryShared(path, vfs_attrs, &entry);
    if (create_status != vfs::VfsStatus::kSuccess || !entry) {
      const std::uint32_t nt_err = VfsStatusToNtStatus(create_status);
      WriteGuestIoStatus(*mem, io_status_ptr, nt_err, 0U);
      ReturnStatus(ctx, nt_err);
      return;
    }
    disposition_info = x_file_created;
  }

  std::unique_ptr<vfs::VfsFile> vfs_file;
  if (entry->is_directory()) {
    vfs_file = std::make_unique<DirectoryVfsFile>(entry);
  } else {
    const vfs::VfsFileAccess vfs_access = truncate_after_open
                                              ? vfs::VfsFileAccess::kReadWrite
                                              : DesiredAccessToVfsAccess(desired_access, false);
    const vfs::VfsStatus open_status = entry->Open(vfs_access, &vfs_file);
    if (open_status != vfs::VfsStatus::kSuccess || !vfs_file) {
      const std::uint32_t nt_err = VfsStatusToNtStatus(open_status);
      WriteGuestIoStatus(*mem, io_status_ptr, nt_err, 0U);
      ReturnStatus(ctx, nt_err);
      return;
    }
  }

  if (truncate_after_open) {
    const vfs::VfsStatus trunc_status = vfs_file->SetLength(0U);
    if (trunc_status != vfs::VfsStatus::kSuccess) {
      const std::uint32_t nt_err = VfsStatusToNtStatus(trunc_status);
      WriteGuestIoStatus(*mem, io_status_ptr, nt_err, 0U);
      ReturnStatus(ctx, nt_err);
      return;
    }
  }

  auto xfile = MakeObject<XFile>(&ks);
  if (!xfile->Initialize(std::move(vfs_file), desired_access, share_access, is_sync)) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_unsuccessful, 0U);
    ReturnStatus(ctx, x_status_unsuccessful);
    return;
  }

  std::uint32_t out_handle = x_invalid_handle_value;
  const std::uint32_t add_status = ks.object_table().AddHandle(xfile, &out_handle);
  if (add_status != x_status_success) {
    WriteGuestIoStatus(*mem, io_status_ptr, add_status, 0U);
    ReturnStatus(ctx, add_status);
    return;
  }

  mem->Write<std::uint32_t>(handle_ptr, out_handle);
  if (HleThunkDispatcher::IsHleTraceEnabled()) {
    XELLO_LOG_INFO(base::LogCategory::kKernel,
                   "HLE-IO tid={} open('{}', disp={}, sync={}) -> OK handle=0x{:08X}",
                   XThread::GetCurrentThreadId(), path, create_disposition, is_sync, out_handle);
  }
  WriteGuestIoStatus(*mem, io_status_ptr, x_status_success, disposition_info);
  ReturnStatus(ctx, x_status_success);
}

[[nodiscard]] bool IsGuestIoBufferMapped(const memory::Memory& mem, std::uint32_t guest_addr,
                                         std::uint32_t length, bool require_write) noexcept {
  if (!mem.IsInitialized() || guest_addr == 0U || length == 0U) {
    return false;
  }
  const std::uint64_t end =
      static_cast<std::uint64_t>(guest_addr) + static_cast<std::uint64_t>(length);
  if (end > 0x100000000ULL) {
    return false;
  }
  std::uint64_t page = static_cast<std::uint64_t>(guest_addr) & ~0xFFFULL;
  while (page < end) {
    const memory::ShadowPageEntry entry =
        mem.shadow_page_table().LoadAddress(static_cast<std::uint32_t>(page));
    if (require_write ? !entry.IsWritable() : (entry.Access() == memory::PageAccess::kNoAccess)) {
      return false;
    }
    page += memory::guest_page_size_4k;
  }
  return true;
}

[[nodiscard]] std::uint32_t EnsureGuestObjectPtr(KernelState& ks, XObject* obj) {
  if (obj == nullptr) {
    return 0U;
  }
  if (const std::uint32_t existing = obj->guest_object_ptr(); existing != 0U) {
    if (!ks.object_table().LookupByGuestPtr(existing)) {
      ks.object_table().RegisterGuestObject(existing, obj);
    }
    return existing;
  }

  std::size_t struct_size = 0x20U;
  std::uint8_t disp_type = 0U;
  switch (obj->type()) {
    case ObjectType::kFile:
      struct_size = 0x60U;  // X_FILE_OBJECT
      disp_type = 5U;
      break;
    case ObjectType::kTimer:
      struct_size = 0x40U;  // X_KTIMER
      disp_type = 8U;
      break;
    case ObjectType::kMutant:
      struct_size = 0x28U;  // X_KMUTANT
      disp_type = 2U;
      break;
    case ObjectType::kSemaphore:
      struct_size = 0x20U;  // X_KSEMAPHORE
      disp_type = 5U;
      break;
    case ObjectType::kEvent:
      struct_size = 0x18U;  // X_KEVENT
      disp_type = 1U;
      break;
    default:
      struct_size = 0x20U;
      disp_type = 0U;
      break;
  }

  const std::uint32_t stub_ptr = ks.AllocateKernelMemory(struct_size, 16U);
  if (stub_ptr == 0U) {
    return 0U;
  }
  if (memory::Memory* mem = ks.memory(); mem != nullptr && mem->IsInitialized()) {
    GuestDispatcherHeader hdr{};
    hdr.type = disp_type;
    hdr.absolute = 0U;
    hdr.size = static_cast<std::uint8_t>(struct_size / 4U);
    hdr.inserted = 0U;
    hdr.signal_state = obj->IsSignaled() ? 1 : 0;
    hdr.wait_list_flink = stub_ptr + 8U;
    hdr.wait_list_blink = stub_ptr + 8U;
    mem->CopyToGuest(stub_ptr, &hdr, sizeof(hdr));
  }
  ks.object_table().RegisterGuestObject(stub_ptr, obj);
  return stub_ptr;
}

}  // namespace

void WriteGuestIoStatus(memory::Memory& mem, std::uint32_t io_status_ptr, std::uint32_t status,
                        std::uint32_t information) {
  if (io_status_ptr == 0U || !mem.IsInitialized() ||
      !IsGuestIoBufferMapped(mem, io_status_ptr, sizeof(GuestIoStatusBlock),
                             /*require_write=*/true)) {
    return;
  }
  GuestIoStatusBlock iosb{};
  iosb.status = status;
  iosb.information = information;
  mem.CopyToGuest(io_status_ptr, &iosb, sizeof(iosb));
}

void NtCreateFile(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t desired_access = ArgU32(ctx, 1U);
  const std::uint32_t obj_attr_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t io_status_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t file_attributes = ArgU32(ctx, 5U);
  const std::uint32_t share_access = ArgU32(ctx, 6U);
  const std::uint32_t create_disposition = ArgU32(ctx, 7U);
  const std::uint32_t create_options =
      (mem != nullptr && mem->IsInitialized()) ? ArgU32(*mem, ctx, 8U) : ArgU32(ctx, 8U);

  CreateOrOpenFileImpl(ks, ctx, handle_ptr, desired_access, obj_attr_ptr, io_status_ptr,
                       file_attributes, share_access, create_disposition, create_options);
}

void NtOpenFile(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t handle_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t desired_access = ArgU32(ctx, 1U);
  const std::uint32_t obj_attr_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t io_status_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t share_access = ArgU32(ctx, 4U);
  const std::uint32_t open_options = ArgU32(ctx, 5U);

  CreateOrOpenFileImpl(ks, ctx, handle_ptr, desired_access, obj_attr_ptr, io_status_ptr, 0U,
                       share_access, x_file_open, open_options);
}

void NtReadFile(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t file_handle = ArgU32(ctx, 0U);
  const std::uint32_t event_handle = ArgU32(ctx, 1U);
  const std::uint32_t apc_routine = ArgGuestAddr(ctx, 2U);
  const std::uint32_t apc_context = ArgU32(ctx, 3U);
  const std::uint32_t io_status_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t buffer_ptr = ArgGuestAddr(ctx, 5U);
  const std::uint32_t length = ArgU32(ctx, 6U);
  const std::uint32_t byte_offset_ptr = ArgGuestAddr(ctx, 7U);

  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnStatus(ctx, x_status_unsuccessful);
    return;
  }

  ObjectRef<XFile> xfile = ks.object_table().LookupObject<XFile>(file_handle);
  if (!xfile) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_invalid_handle, 0U);
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }

  // NT async I/O contract: clear event before I/O, write IO_STATUS_BLOCK before signaling event.
  ResetAsyncIoTargets(ks, *xfile, event_handle);
  const auto krnl_state = GetXboxkrnlState(ks);
  XThread* caller_thread = XThread::GetCurrentThread();

  if (length == 0U) {
    CompleteFileIoOperation(ks, *krnl_state, *xfile, caller_thread, event_handle, apc_routine,
                            apc_context, io_status_ptr, x_status_success, 0U);
    ReturnStatus(ctx, AsyncIoZeroLengthReturnStatus(*xfile, x_status_success, event_handle,
                                                    apc_routine, apc_context));
    return;
  }
  if (buffer_ptr == 0U ||
      !IsGuestIoBufferMapped(*mem, buffer_ptr, length, /*require_write=*/true)) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_invalid_parameter, 0U);
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const ParsedFileOffset parsed_offset = ReadGuestFileOffset(*mem, byte_offset_ptr);
  if (parsed_offset.kind == ParsedFileOffsetKind::kInvalid ||
      parsed_offset.kind == ParsedFileOffsetKind::kEndOfFile) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_invalid_parameter, 0U);
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  const std::optional<std::uint64_t> explicit_offset =
      (parsed_offset.kind == ParsedFileOffsetKind::kExplicit)
          ? std::optional<std::uint64_t>(parsed_offset.value)
          : std::nullopt;
  std::uint64_t start_offset = 0ULL;
  const std::uint32_t prep_status = xfile->PrepareIoRange(
      explicit_offset, length, /*is_write=*/false, &start_offset, nullptr, nullptr);
  if (prep_status != x_status_success) {
    WriteGuestIoStatus(*mem, io_status_ptr, prep_status, 0U);
    ReturnStatus(ctx, prep_status);
    return;
  }

  auto run_read = [&ks, krnl_state, xfile, start_offset, update_pos = xfile->is_sync(), buffer_ptr,
                   length, event_handle, apc_routine, apc_context,
                   io_status_ptr](XThread* target_thread) -> std::uint32_t {
    memory::Memory* m = ks.memory();
    if (m == nullptr || !m->IsInitialized() || ks.IsShuttingDown() ||
        ks.IsTitleTerminationRequested()) {
      return x_status_cancelled;
    }
    const std::span<std::byte> staging = AcquireThreadLocalIoStagingBuffer(length);
    std::size_t total_read = 0U;
    std::uint32_t status = x_status_success;
    while (total_read < length) {
      if (ks.IsShuttingDown() || ks.IsTitleTerminationRequested()) {
        return x_status_cancelled;
      }
      const std::size_t step = std::min<std::size_t>(staging.size(), length - total_read);
      std::size_t chunk_read = 0U;
      status = xfile->ReadAtOffset(std::span<std::byte>(staging.data(), step),
                                   start_offset + total_read, update_pos, &chunk_read);
      if (chunk_read > 0U) {
        if (!IsGuestIoBufferMapped(*m, buffer_ptr + static_cast<std::uint32_t>(total_read),
                                   static_cast<std::uint32_t>(chunk_read),
                                   /*require_write=*/true)) {
          status = x_status_invalid_parameter;
          break;
        }
        m->CopyToGuest(buffer_ptr + static_cast<std::uint32_t>(total_read), staging.data(),
                       chunk_read);
        total_read += chunk_read;
      }
      if (!NtSucceeded(status) || chunk_read < step) {
        if (status == x_status_end_of_file && total_read > 0U) {
          status = x_status_success;
        }
        break;
      }
    }

    if (ks.IsShuttingDown() || ks.IsTitleTerminationRequested()) {
      return x_status_cancelled;
    }
    CompleteFileIoOperation(ks, *krnl_state, *xfile, target_thread, event_handle, apc_routine,
                            apc_context, io_status_ptr, status,
                            static_cast<std::uint32_t>(total_read));
    return status;
  };

  if (!xfile->is_sync()) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_pending, 0U);
    ObjectRef<XThread> submitting_ref =
        (caller_thread != nullptr) ? RetainObject(caller_thread) : ObjectRef<XThread>{};
    if (ks.EnqueueAsyncIoTask([run_read, submitting_ref = std::move(submitting_ref)]() mutable {
          (void)run_read(submitting_ref.Get());
        })) {
      ReturnStatus(ctx, x_status_pending);
      return;
    }
  }

  ReturnStatus(ctx, run_read(caller_thread));
}

void NtReadFileScatter(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t file_handle = ArgU32(ctx, 0U);
  const std::uint32_t event_handle = ArgU32(ctx, 1U);
  const std::uint32_t apc_routine = ArgGuestAddr(ctx, 2U);
  const std::uint32_t apc_context = ArgU32(ctx, 3U);
  const std::uint32_t io_status_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t segment_array_ptr = ArgGuestAddr(ctx, 5U);
  const std::uint32_t length = ArgU32(ctx, 6U);
  const std::uint32_t byte_offset_ptr = ArgGuestAddr(ctx, 7U);

  if (mem == nullptr || !mem->IsInitialized() || segment_array_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  ObjectRef<XFile> xfile = ks.object_table().LookupObject<XFile>(file_handle);
  if (!xfile) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_invalid_handle, 0U);
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }

  ResetAsyncIoTargets(ks, *xfile, event_handle);
  const auto krnl_state = GetXboxkrnlState(ks);
  XThread* caller_thread = XThread::GetCurrentThread();

  if (length == 0U) {
    CompleteFileIoOperation(ks, *krnl_state, *xfile, caller_thread, event_handle, apc_routine,
                            apc_context, io_status_ptr, x_status_success, 0U);
    ReturnStatus(ctx, AsyncIoZeroLengthReturnStatus(*xfile, x_status_success, event_handle,
                                                    apc_routine, apc_context));
    return;
  }

  // Validate and snapshot scatter page pointers synchronously so invalid segment arrays fail
  // immediately instead of faulting asynchronously on the worker thread.
  struct ScatterSegment {
    std::uint32_t page_va = 0U;
    std::uint32_t bytes = 0U;
  };
  std::vector<ScatterSegment> segments;
  {
    std::size_t rem = length;
    std::uint32_t seg_idx = 0U;
    while (rem > 0U) {
      const std::uint32_t seg_entry_va = segment_array_ptr + (seg_idx * 8U);
      if (!IsGuestIoBufferMapped(*mem, seg_entry_va, 8U)) {
        WriteGuestIoStatus(*mem, io_status_ptr, x_status_invalid_parameter, 0U);
        ReturnStatus(ctx, x_status_invalid_parameter);
        return;
      }
      const auto page_va = mem->Read<std::uint32_t>(seg_entry_va);
      if ((page_va & ~0xFFFU) == 0U) {
        break;
      }
      const auto step =
          static_cast<std::uint32_t>(std::min<std::size_t>(memory::guest_page_size_4k, rem));
      if (!IsGuestIoBufferMapped(*mem, page_va, step, /*require_write=*/true)) {
        WriteGuestIoStatus(*mem, io_status_ptr, x_status_invalid_parameter, 0U);
        ReturnStatus(ctx, x_status_invalid_parameter);
        return;
      }
      segments.push_back(ScatterSegment{.page_va = page_va, .bytes = step});
      rem -= step;
      ++seg_idx;
    }
  }

  const ParsedFileOffset parsed_offset = ReadGuestFileOffset(*mem, byte_offset_ptr);
  if (parsed_offset.kind == ParsedFileOffsetKind::kInvalid ||
      parsed_offset.kind == ParsedFileOffsetKind::kEndOfFile) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_invalid_parameter, 0U);
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  const std::optional<std::uint64_t> explicit_offset =
      (parsed_offset.kind == ParsedFileOffsetKind::kExplicit)
          ? std::optional<std::uint64_t>(parsed_offset.value)
          : std::nullopt;
  std::uint64_t start_offset = 0ULL;
  const std::uint32_t prep_status = xfile->PrepareIoRange(
      explicit_offset, length, /*is_write=*/false, &start_offset, nullptr, nullptr);
  if (prep_status != x_status_success) {
    WriteGuestIoStatus(*mem, io_status_ptr, prep_status, 0U);
    ReturnStatus(ctx, prep_status);
    return;
  }

  const auto segments_ptr = std::make_shared<std::vector<ScatterSegment>>(std::move(segments));
  auto run_scatter = [&ks, krnl_state, xfile, start_offset, update_pos = xfile->is_sync(),
                      segments_ptr, event_handle, apc_routine, apc_context,
                      io_status_ptr](XThread* target_thread) -> std::uint32_t {
    memory::Memory* m = ks.memory();
    if (m == nullptr || !m->IsInitialized() || ks.IsShuttingDown() ||
        ks.IsTitleTerminationRequested()) {
      return x_status_cancelled;
    }
    std::array<std::byte, memory::guest_page_size_4k> page_buf{};
    std::size_t copied = 0U;
    std::uint32_t status = x_status_success;
    for (const ScatterSegment& seg : *segments_ptr) {
      if (ks.IsShuttingDown() || ks.IsTitleTerminationRequested()) {
        return x_status_cancelled;
      }
      std::size_t chunk_read = 0U;
      status = xfile->ReadAtOffset(std::span<std::byte>(page_buf.data(), seg.bytes),
                                   start_offset + copied, update_pos, &chunk_read);
      if (chunk_read > 0U) {
        if (!IsGuestIoBufferMapped(*m, seg.page_va, static_cast<std::uint32_t>(chunk_read),
                                   /*require_write=*/true)) {
          status = x_status_invalid_parameter;
          break;
        }
        m->CopyToGuest(seg.page_va, page_buf.data(), chunk_read);
        copied += chunk_read;
      }
      if (!NtSucceeded(status) || chunk_read < seg.bytes) {
        if (status == x_status_end_of_file && copied > 0U) {
          status = x_status_success;
        }
        break;
      }
    }

    if (ks.IsShuttingDown() || ks.IsTitleTerminationRequested()) {
      return x_status_cancelled;
    }
    CompleteFileIoOperation(ks, *krnl_state, *xfile, target_thread, event_handle, apc_routine,
                            apc_context, io_status_ptr, status, static_cast<std::uint32_t>(copied));
    return status;
  };

  if (!xfile->is_sync()) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_pending, 0U);
    ObjectRef<XThread> submitting_ref =
        (caller_thread != nullptr) ? RetainObject(caller_thread) : ObjectRef<XThread>{};
    if (ks.EnqueueAsyncIoTask([run_scatter, submitting_ref = std::move(submitting_ref)]() mutable {
          (void)run_scatter(submitting_ref.Get());
        })) {
      ReturnStatus(ctx, x_status_pending);
      return;
    }
  }

  ReturnStatus(ctx, run_scatter(caller_thread));
}

void NtWriteFile(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t file_handle = ArgU32(ctx, 0U);
  const std::uint32_t event_handle = ArgU32(ctx, 1U);
  const std::uint32_t apc_routine = ArgGuestAddr(ctx, 2U);
  const std::uint32_t apc_context = ArgU32(ctx, 3U);
  const std::uint32_t io_status_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t buffer_ptr = ArgGuestAddr(ctx, 5U);
  const std::uint32_t length = ArgU32(ctx, 6U);
  const std::uint32_t byte_offset_ptr = ArgGuestAddr(ctx, 7U);

  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnStatus(ctx, x_status_unsuccessful);
    return;
  }

  ObjectRef<XFile> xfile = ks.object_table().LookupObject<XFile>(file_handle);
  if (!xfile) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_invalid_handle, 0U);
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }

  // NT async I/O contract: clear event before I/O, write IO_STATUS_BLOCK before signaling event.
  ResetAsyncIoTargets(ks, *xfile, event_handle);
  const auto krnl_state = GetXboxkrnlState(ks);
  XThread* caller_thread = XThread::GetCurrentThread();

  if (length == 0U) {
    CompleteFileIoOperation(ks, *krnl_state, *xfile, caller_thread, event_handle, apc_routine,
                            apc_context, io_status_ptr, x_status_success, 0U);
    ReturnStatus(ctx, AsyncIoZeroLengthReturnStatus(*xfile, x_status_success, event_handle,
                                                    apc_routine, apc_context));
    return;
  }
  if (buffer_ptr == 0U || !IsGuestIoBufferMapped(*mem, buffer_ptr, length)) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_invalid_parameter, 0U);
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const ParsedFileOffset parsed_offset = ReadGuestFileOffset(*mem, byte_offset_ptr);
  if (parsed_offset.kind == ParsedFileOffsetKind::kInvalid) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_invalid_parameter, 0U);
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  const bool append_to_eof = (parsed_offset.kind == ParsedFileOffsetKind::kEndOfFile);
  const std::optional<std::uint64_t> explicit_offset =
      (parsed_offset.kind == ParsedFileOffsetKind::kExplicit)
          ? std::optional<std::uint64_t>(parsed_offset.value)
          : std::nullopt;
  std::uint64_t start_offset = 0ULL;
  const std::uint32_t prep_status = xfile->PrepareIoRange(
      explicit_offset, length, /*is_write=*/true, &start_offset, nullptr, nullptr, append_to_eof);
  if (prep_status != x_status_success) {
    WriteGuestIoStatus(*mem, io_status_ptr, prep_status, 0U);
    ReturnStatus(ctx, prep_status);
    return;
  }

  auto run_write = [&ks, krnl_state, xfile, start_offset, update_pos = xfile->is_sync(), buffer_ptr,
                    length, event_handle, apc_routine, apc_context,
                    io_status_ptr](XThread* target_thread) -> std::uint32_t {
    memory::Memory* m = ks.memory();
    if (m == nullptr || !m->IsInitialized() || ks.IsShuttingDown() ||
        ks.IsTitleTerminationRequested()) {
      return x_status_cancelled;
    }
    const std::span<std::byte> staging = AcquireThreadLocalIoStagingBuffer(length);
    std::size_t total_written = 0U;
    std::uint32_t status = x_status_success;
    while (total_written < length) {
      if (ks.IsShuttingDown() || ks.IsTitleTerminationRequested()) {
        return x_status_cancelled;
      }
      const std::size_t step = std::min<std::size_t>(staging.size(), length - total_written);
      if (!IsGuestIoBufferMapped(*m, buffer_ptr + static_cast<std::uint32_t>(total_written),
                                 static_cast<std::uint32_t>(step))) {
        status = x_status_invalid_parameter;
        break;
      }
      m->CopyFromGuest(staging.data(), buffer_ptr + static_cast<std::uint32_t>(total_written),
                       step);
      std::size_t chunk_written = 0U;
      status = xfile->WriteAtOffset(std::span<const std::byte>(staging.data(), step),
                                    start_offset + total_written, update_pos, &chunk_written);
      total_written += chunk_written;
      if (!NtSucceeded(status) || chunk_written < step) {
        break;
      }
    }

    if (ks.IsShuttingDown() || ks.IsTitleTerminationRequested()) {
      return x_status_cancelled;
    }
    CompleteFileIoOperation(ks, *krnl_state, *xfile, target_thread, event_handle, apc_routine,
                            apc_context, io_status_ptr, status,
                            static_cast<std::uint32_t>(total_written));
    return status;
  };

  if (!xfile->is_sync()) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_pending, 0U);
    ObjectRef<XThread> submitting_ref =
        (caller_thread != nullptr) ? RetainObject(caller_thread) : ObjectRef<XThread>{};
    if (ks.EnqueueAsyncIoTask([run_write, submitting_ref = std::move(submitting_ref)]() mutable {
          (void)run_write(submitting_ref.Get());
        })) {
      ReturnStatus(ctx, x_status_pending);
      return;
    }
  }

  ReturnStatus(ctx, run_write(caller_thread));
}

void NtWriteFileGather(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t file_handle = ArgU32(ctx, 0U);
  const std::uint32_t event_handle = ArgU32(ctx, 1U);
  const std::uint32_t apc_routine = ArgGuestAddr(ctx, 2U);
  const std::uint32_t apc_context = ArgU32(ctx, 3U);
  const std::uint32_t io_status_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t segment_array_ptr = ArgGuestAddr(ctx, 5U);
  const std::uint32_t length = ArgU32(ctx, 6U);
  const std::uint32_t byte_offset_ptr = ArgGuestAddr(ctx, 7U);

  if (mem == nullptr || !mem->IsInitialized() || segment_array_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  ObjectRef<XFile> xfile = ks.object_table().LookupObject<XFile>(file_handle);
  if (!xfile) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_invalid_handle, 0U);
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }

  ResetAsyncIoTargets(ks, *xfile, event_handle);
  const auto krnl_state = GetXboxkrnlState(ks);
  XThread* caller_thread = XThread::GetCurrentThread();

  if (length == 0U) {
    CompleteFileIoOperation(ks, *krnl_state, *xfile, caller_thread, event_handle, apc_routine,
                            apc_context, io_status_ptr, x_status_success, 0U);
    ReturnStatus(ctx, AsyncIoZeroLengthReturnStatus(*xfile, x_status_success, event_handle,
                                                    apc_routine, apc_context));
    return;
  }

  struct GatherSegment {
    std::uint32_t page_va = 0U;
    std::uint32_t bytes = 0U;
  };
  std::vector<GatherSegment> segments;
  {
    std::size_t rem = length;
    std::uint32_t seg_idx = 0U;
    while (rem > 0U) {
      const std::uint32_t seg_entry_va = segment_array_ptr + (seg_idx * 8U);
      if (!IsGuestIoBufferMapped(*mem, seg_entry_va, 8U)) {
        WriteGuestIoStatus(*mem, io_status_ptr, x_status_invalid_parameter, 0U);
        ReturnStatus(ctx, x_status_invalid_parameter);
        return;
      }
      const auto page_va = mem->Read<std::uint32_t>(seg_entry_va);
      if ((page_va & ~0xFFFU) == 0U) {
        break;
      }
      const auto step =
          static_cast<std::uint32_t>(std::min<std::size_t>(memory::guest_page_size_4k, rem));
      if (!IsGuestIoBufferMapped(*mem, page_va, step)) {
        WriteGuestIoStatus(*mem, io_status_ptr, x_status_invalid_parameter, 0U);
        ReturnStatus(ctx, x_status_invalid_parameter);
        return;
      }
      segments.push_back(GatherSegment{.page_va = page_va, .bytes = step});
      rem -= step;
      ++seg_idx;
    }
  }

  const ParsedFileOffset parsed_offset = ReadGuestFileOffset(*mem, byte_offset_ptr);
  if (parsed_offset.kind == ParsedFileOffsetKind::kInvalid) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_invalid_parameter, 0U);
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  const bool append_to_eof = (parsed_offset.kind == ParsedFileOffsetKind::kEndOfFile);
  const std::optional<std::uint64_t> explicit_offset =
      (parsed_offset.kind == ParsedFileOffsetKind::kExplicit)
          ? std::optional<std::uint64_t>(parsed_offset.value)
          : std::nullopt;
  std::uint64_t start_offset = 0ULL;
  const std::uint32_t prep_status = xfile->PrepareIoRange(
      explicit_offset, length, /*is_write=*/true, &start_offset, nullptr, nullptr, append_to_eof);
  if (prep_status != x_status_success) {
    WriteGuestIoStatus(*mem, io_status_ptr, prep_status, 0U);
    ReturnStatus(ctx, prep_status);
    return;
  }

  const auto segments_ptr = std::make_shared<std::vector<GatherSegment>>(std::move(segments));
  auto run_gather = [&ks, krnl_state, xfile, start_offset, update_pos = xfile->is_sync(),
                     segments_ptr, event_handle, apc_routine, apc_context,
                     io_status_ptr](XThread* target_thread) -> std::uint32_t {
    memory::Memory* m = ks.memory();
    if (m == nullptr || !m->IsInitialized() || ks.IsShuttingDown() ||
        ks.IsTitleTerminationRequested()) {
      return x_status_cancelled;
    }
    std::array<std::byte, memory::guest_page_size_4k> page_buf{};
    std::size_t total_written = 0U;
    std::uint32_t status = x_status_success;
    for (const GatherSegment& seg : *segments_ptr) {
      if (ks.IsShuttingDown() || ks.IsTitleTerminationRequested()) {
        return x_status_cancelled;
      }
      if (!IsGuestIoBufferMapped(*m, seg.page_va, seg.bytes)) {
        status = x_status_invalid_parameter;
        break;
      }
      m->CopyFromGuest(page_buf.data(), seg.page_va, seg.bytes);
      std::size_t chunk_written = 0U;
      status = xfile->WriteAtOffset(std::span<const std::byte>(page_buf.data(), seg.bytes),
                                    start_offset + total_written, update_pos, &chunk_written);
      total_written += chunk_written;
      if (!NtSucceeded(status) || chunk_written < seg.bytes) {
        break;
      }
    }

    if (ks.IsShuttingDown() || ks.IsTitleTerminationRequested()) {
      return x_status_cancelled;
    }
    CompleteFileIoOperation(ks, *krnl_state, *xfile, target_thread, event_handle, apc_routine,
                            apc_context, io_status_ptr, status,
                            static_cast<std::uint32_t>(total_written));
    return status;
  };

  if (!xfile->is_sync()) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_pending, 0U);
    ObjectRef<XThread> submitting_ref =
        (caller_thread != nullptr) ? RetainObject(caller_thread) : ObjectRef<XThread>{};
    if (ks.EnqueueAsyncIoTask([run_gather, submitting_ref = std::move(submitting_ref)]() mutable {
          (void)run_gather(submitting_ref.Get());
        })) {
      ReturnStatus(ctx, x_status_pending);
      return;
    }
  }

  ReturnStatus(ctx, run_gather(caller_thread));
}

void NtQueryInformationFile(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t file_handle = ArgU32(ctx, 0U);
  const std::uint32_t io_status_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t file_info_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t length = ArgU32(ctx, 3U);
  const std::uint32_t info_class = ArgU32(ctx, 4U);

  if (mem == nullptr || !mem->IsInitialized() || file_info_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  ObjectRef<XFile> xfile = ks.object_table().LookupObject<XFile>(file_handle);
  if (!xfile) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_invalid_handle, 0U);
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }

  FileInfo info{};
  const std::uint32_t query_status = xfile->QueryInfo(&info);
  if (query_status != x_status_success) {
    WriteGuestIoStatus(*mem, io_status_ptr, query_status, 0U);
    ReturnStatus(ctx, query_status);
    return;
  }

  std::uint32_t written = 0U;
  std::uint32_t status = x_status_success;

  switch (info_class) {
    case x_file_basic_information: {
      if (length < 40U) {
        status = x_status_info_length_mismatch;
        break;
      }
      mem->Write<std::uint64_t>(file_info_ptr + 0U, info.create_time);
      mem->Write<std::uint64_t>(file_info_ptr + 8U, info.access_time);
      mem->Write<std::uint64_t>(file_info_ptr + 16U, info.write_time);
      mem->Write<std::uint64_t>(file_info_ptr + 24U, info.write_time);
      mem->Write<std::uint32_t>(file_info_ptr + 32U, static_cast<std::uint32_t>(info.attributes));
      mem->Write<std::uint32_t>(file_info_ptr + 36U, 0U);
      written = 40U;
      break;
    }
    case x_file_standard_information: {
      if (length < 24U) {
        status = x_status_info_length_mismatch;
        break;
      }
      mem->Write<std::uint64_t>(file_info_ptr + 0U, info.allocation_size);
      mem->Write<std::uint64_t>(file_info_ptr + 8U, info.size);
      mem->Write<std::uint32_t>(file_info_ptr + 16U, 1U);  // number_of_links
      mem->Write<std::uint8_t>(file_info_ptr + 20U, 0U);   // delete_pending
      mem->Write<std::uint8_t>(file_info_ptr + 21U, info.is_directory ? 1U : 0U);
      mem->Write<std::uint16_t>(file_info_ptr + 22U, 0U);
      written = 24U;
      break;
    }
    case x_file_internal_information: {
      if (length < 8U) {
        status = x_status_info_length_mismatch;
        break;
      }
      mem->Write<std::uint64_t>(file_info_ptr, static_cast<std::uint64_t>(file_handle));
      written = 8U;
      break;
    }
    case x_file_name_information: {
      const auto name_len = static_cast<std::uint32_t>(info.path.size());
      if (length < 4U) {
        status = x_status_info_length_mismatch;
        break;
      }
      mem->Write<std::uint32_t>(file_info_ptr, name_len);
      const std::uint32_t avail = length - 4U;
      const std::uint32_t to_copy = std::min(avail, name_len);
      if (to_copy > 0U) {
        mem->CopyToGuest(file_info_ptr + 4U, info.path.data(), to_copy);
      }
      written = 4U + to_copy;
      if (to_copy < name_len) {
        status = x_status_buffer_overflow;
      }
      break;
    }
    case x_file_position_information: {
      if (length < 8U) {
        status = x_status_info_length_mismatch;
        break;
      }
      mem->Write<std::uint64_t>(file_info_ptr, info.position);
      written = 8U;
      break;
    }
    case x_file_mode_information: {
      if (length < 4U) {
        status = x_status_info_length_mismatch;
        break;
      }
      mem->Write<std::uint32_t>(file_info_ptr,
                                xfile->is_sync() ? x_file_synchronous_io_nonalert : 0U);
      written = 4U;
      break;
    }
    case x_file_alignment_information: {
      if (length < 4U) {
        status = x_status_info_length_mismatch;
        break;
      }
      mem->Write<std::uint32_t>(file_info_ptr, 0U);
      written = 4U;
      break;
    }
    case x_file_network_open_information: {
      if (length < sizeof(GuestFileNetworkOpenInfo)) {
        status = x_status_info_length_mismatch;
        break;
      }
      GuestFileNetworkOpenInfo net_info{};
      net_info.creation_time = info.create_time;
      net_info.last_access_time = info.access_time;
      net_info.last_write_time = info.write_time;
      net_info.change_time = info.write_time;
      net_info.allocation_size = info.allocation_size;
      net_info.end_of_file = info.size;
      net_info.file_attributes = static_cast<std::uint32_t>(info.attributes);
      net_info.unknown = 0U;
      mem->CopyToGuest(file_info_ptr, &net_info, sizeof(net_info));
      written = static_cast<std::uint32_t>(sizeof(net_info));
      break;
    }
    case x_file_attribute_tag_information: {
      if (length < 8U) {
        status = x_status_info_length_mismatch;
        break;
      }
      mem->Write<std::uint32_t>(file_info_ptr + 0U, static_cast<std::uint32_t>(info.attributes));
      mem->Write<std::uint32_t>(file_info_ptr + 4U, 0U);
      written = 8U;
      break;
    }
    case x_file_all_information: {
      constexpr std::uint32_t fixed_size = 100U;
      if (length < fixed_size) {
        status = x_status_info_length_mismatch;
        break;
      }
      mem->ZeroGuest(file_info_ptr, fixed_size);
      // Basic (0..39)
      mem->Write<std::uint64_t>(file_info_ptr + 0U, info.create_time);
      mem->Write<std::uint64_t>(file_info_ptr + 8U, info.access_time);
      mem->Write<std::uint64_t>(file_info_ptr + 16U, info.write_time);
      mem->Write<std::uint64_t>(file_info_ptr + 24U, info.write_time);
      mem->Write<std::uint32_t>(file_info_ptr + 32U, static_cast<std::uint32_t>(info.attributes));
      // Standard (40..63)
      mem->Write<std::uint64_t>(file_info_ptr + 40U, info.allocation_size);
      mem->Write<std::uint64_t>(file_info_ptr + 48U, info.size);
      mem->Write<std::uint32_t>(file_info_ptr + 56U, 1U);
      mem->Write<std::uint8_t>(file_info_ptr + 61U, info.is_directory ? 1U : 0U);
      // Internal (64..71), EA (72..75), Access (76..79), Position (80..87), Mode (88..91),
      // Alignment (92..95), NameLength (96..99)
      mem->Write<std::uint64_t>(file_info_ptr + 64U, static_cast<std::uint64_t>(file_handle));
      mem->Write<std::uint32_t>(file_info_ptr + 76U, xfile->access());
      mem->Write<std::uint64_t>(file_info_ptr + 80U, info.position);
      mem->Write<std::uint32_t>(file_info_ptr + 88U,
                                xfile->is_sync() ? x_file_synchronous_io_nonalert : 0U);
      const auto name_len = static_cast<std::uint32_t>(info.path.size());
      mem->Write<std::uint32_t>(file_info_ptr + 96U, name_len);
      const std::uint32_t avail = length - fixed_size;
      const std::uint32_t to_copy = std::min(avail, name_len);
      if (to_copy > 0U) {
        mem->CopyToGuest(file_info_ptr + fixed_size, info.path.data(), to_copy);
      }
      written = fixed_size + to_copy;
      if (to_copy < name_len) {
        status = x_status_buffer_overflow;
      }
      break;
    }
    default:
      status = x_status_invalid_info_class;
      break;
  }

  WriteGuestIoStatus(*mem, io_status_ptr, status, written);
  ReturnStatus(ctx, status);
}

void NtSetInformationFile(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t file_handle = ArgU32(ctx, 0U);
  const std::uint32_t io_status_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t file_info_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t length = ArgU32(ctx, 3U);
  const std::uint32_t info_class = ArgU32(ctx, 4U);

  if (mem == nullptr || !mem->IsInitialized() || file_info_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  ObjectRef<XFile> xfile = ks.object_table().LookupObject<XFile>(file_handle);
  if (!xfile) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_invalid_handle, 0U);
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }

  std::uint32_t status = x_status_success;
  switch (info_class) {
    case x_file_basic_information: {
      if (length < 40U) {
        status = x_status_info_length_mismatch;
      }
      break;
    }
    case x_file_rename_information: {
      if (length < sizeof(GuestFileRenameInfo)) {
        status = x_status_info_length_mismatch;
        break;
      }
      if (ks.vfs() == nullptr || xfile->name().empty() ||
          !IsGuestIoBufferMapped(*mem, file_info_ptr, sizeof(GuestFileRenameInfo))) {
        status = x_status_invalid_parameter;
        break;
      }
      GuestFileRenameInfo rename_info{};
      mem->CopyFromGuest(&rename_info, file_info_ptr, sizeof(rename_info));
      const std::uint16_t name_len = rename_info.file_name.length.Value();
      const std::uint32_t name_buf = rename_info.file_name.buffer.Value();
      if (name_len == 0U || name_buf == 0U || !IsGuestIoBufferMapped(*mem, name_buf, name_len)) {
        status = x_status_invalid_parameter;
        break;
      }
      std::string new_name(name_len, '\0');
      mem->CopyFromGuest(new_name.data(), name_buf, name_len);
      while (!new_name.empty() && new_name.back() == '\0') {
        new_name.pop_back();
      }
      if (new_name.empty()) {
        status = x_status_invalid_parameter;
        break;
      }

      const std::string src_path = xfile->name();
      const std::shared_ptr<vfs::VfsDevice> src_dev = ks.vfs()->FindDeviceShared(src_path);
      if (!src_dev) {
        status = x_status_no_such_file;
        break;
      }

      std::string dst_path;
      const std::uint32_t root_handle = rename_info.root_directory.Value();
      if (root_handle != 0U && root_handle != 0xFFFFFFFDU &&
          root_handle != x_invalid_handle_value) {
        ObjectRef<XFile> parent = ks.object_table().LookupObject<XFile>(root_handle);
        if (!parent) {
          status = x_status_invalid_handle;
          break;
        }
        std::string combined = parent->name();
        if (!combined.empty() && combined.back() != '\\') {
          combined.push_back('\\');
        }
        combined.append(new_name);
        dst_path = vfs::VirtualFileSystem::NormalizePath(combined);
      } else if (HasPathDriveOrRootPrefix(new_name)) {
        dst_path = vfs::VirtualFileSystem::NormalizePath(new_name);
        // Handle volume-relative paths (e.g. "\save.dat") that do not name a device or symlink.
        if (!dst_path.empty() && dst_path.front() == '\\' &&
            !StartsWithDevicePrefixIgnoreCase(dst_path) && !ks.vfs()->FindDeviceShared(dst_path)) {
          std::string combined = src_dev->MountPath();
          combined.append(dst_path);
          dst_path = vfs::VirtualFileSystem::NormalizePath(combined);
        }
      } else {
        const std::size_t last_sep = src_path.find_last_of('\\');
        std::string combined =
            (last_sep == std::string::npos) ? std::string{} : src_path.substr(0U, last_sep);
        if (!combined.empty() && combined.back() != '\\') {
          combined.push_back('\\');
        }
        combined.append(new_name);
        dst_path = vfs::VirtualFileSystem::NormalizePath(combined);
      }

      const std::shared_ptr<vfs::VfsDevice> dst_dev = ks.vfs()->FindDeviceShared(dst_path);
      if (!dst_dev) {
        status = x_status_object_path_not_found;
        break;
      }
      if (dst_dev.get() != src_dev.get()) {
        status = x_status_not_same_device;
        break;
      }

      const vfs::VfsFileAccess prev_access = xfile->vfs_access();
      if (vfs::HasWriteAccess(prev_access)) {
        (void)xfile->Flush();
      }

      const vfs::VfsStatus rename_status =
          ks.vfs()->RenameEntry(src_path, dst_path, rename_info.replace_if_exists != 0U);
      status = VfsStatusToNtStatus(rename_status);
      if (rename_status == vfs::VfsStatus::kSuccess) {
        if (std::shared_ptr<vfs::VfsEntry> new_entry = ks.vfs()->ResolvePathShared(dst_path);
            new_entry != nullptr) {
          std::unique_ptr<vfs::VfsFile> rebound_file;
          if (new_entry->is_directory()) {
            rebound_file = std::make_unique<DirectoryVfsFile>(new_entry);
          } else {
            (void)new_entry->Open(prev_access, &rebound_file);
          }
          xfile->RebindAfterRename(std::move(rebound_file), new_entry->absolute_path());
        } else {
          xfile->set_name(dst_path);
        }
      }
      break;
    }
    case x_file_disposition_information: {
      if (length < 1U) {
        status = x_status_info_length_mismatch;
        break;
      }
      const bool delete_file = mem->Read<std::uint8_t>(file_info_ptr) != 0U;
      if (delete_file && ks.vfs() != nullptr && !xfile->name().empty()) {
        const std::string path = xfile->name();
        xfile->Close();
        status = VfsStatusToNtStatus(ks.vfs()->DeleteEntry(path));
      }
      break;
    }
    case x_file_position_information: {
      if (length < 8U) {
        status = x_status_info_length_mismatch;
        break;
      }
      const auto new_pos = mem->Read<std::uint64_t>(file_info_ptr);
      status = xfile->SetPosition(new_pos);
      break;
    }
    case x_file_mode_information: {
      if (length < 4U) {
        status = x_status_info_length_mismatch;
      }
      break;
    }
    case x_file_allocation_information:
    case x_file_end_of_file_information: {
      if (length < 8U) {
        status = x_status_info_length_mismatch;
        break;
      }
      const auto new_len = mem->Read<std::uint64_t>(file_info_ptr);
      status = xfile->SetLength(new_len);
      break;
    }
    case x_file_completion_information: {
      if (length < sizeof(GuestFileCompletionInfo)) {
        status = x_status_info_length_mismatch;
        break;
      }
      GuestFileCompletionInfo comp_info{};
      mem->CopyFromGuest(&comp_info, file_info_ptr, sizeof(comp_info));
      const std::uint32_t port_handle = comp_info.port_handle.Value();
      if (port_handle != 0U) {
        ObjectRef<XEvent> port_ev = ks.object_table().LookupObject<XEvent>(port_handle);
        if (!port_ev) {
          status = x_status_invalid_handle;
          break;
        }
        const auto krnl_state = GetXboxkrnlState(ks);
        std::scoped_lock lock(krnl_state->io_completion_mutex);
        const auto it = krnl_state->io_completions.find(port_ev.Get());
        if (it == krnl_state->io_completions.end() || it->second.closed) {
          status = x_status_object_type_mismatch;
          break;
        }
      }
      xfile->SetIoCompletion(port_handle, comp_info.key_context.Value());
      break;
    }
    default:
      status = x_status_invalid_info_class;
      break;
  }

  WriteGuestIoStatus(*mem, io_status_ptr, status, length);
  ReturnStatus(ctx, status);
}

void NtQueryVolumeInformationFile(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t file_handle = ArgU32(ctx, 0U);
  const std::uint32_t io_status_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t fs_info_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t length = ArgU32(ctx, 3U);
  const std::uint32_t fs_info_class = ArgU32(ctx, 4U);

  if (mem == nullptr || !mem->IsInitialized() || fs_info_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  ObjectRef<XFile> xfile = ks.object_table().LookupObject<XFile>(file_handle);
  if (!xfile || xfile->entry() == nullptr) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_invalid_handle, 0U);
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }

  const vfs::VfsDevice* dev = xfile->entry()->device();
  const bool read_only = (dev != nullptr) ? dev->IsReadOnly() : true;
  std::uint32_t written = 0U;
  std::uint32_t status = x_status_success;

  switch (fs_info_class) {
    case x_file_fs_volume_information: {
      // Authentic Xbox 360 FILE_FS_VOLUME_INFORMATION uses ANSI CHAR VolumeLabel[1] at +0x11
      // (no 1-byte UTF-16 alignment pad after BOOLEAN SupportsObjects at +0x10).
      constexpr std::string_view label = "XELLO";
      constexpr std::uint32_t header_size = 17U;
      if (length < header_size) {
        status = x_status_info_length_mismatch;
        break;
      }
      mem->Write<std::uint64_t>(fs_info_ptr + 0U, 0ULL);
      mem->Write<std::uint32_t>(fs_info_ptr + 8U, 0x12345678U);
      mem->Write<std::uint32_t>(fs_info_ptr + 12U, static_cast<std::uint32_t>(label.size()));
      mem->Write<std::uint8_t>(fs_info_ptr + 16U, 0U);
      const std::uint32_t to_copy =
          std::min<std::uint32_t>(length - header_size, static_cast<std::uint32_t>(label.size()));
      if (to_copy > 0U) {
        mem->CopyToGuest(fs_info_ptr + header_size, label.data(), to_copy);
      }
      written = header_size + to_copy;
      break;
    }
    case x_file_fs_size_information: {
      if (length < 24U) {
        status = x_status_info_length_mismatch;
        break;
      }
      const std::uint64_t total_units = (dev != nullptr && dev->total_allocation_units() > 0U)
                                            ? dev->total_allocation_units()
                                            : 0x00100000ULL;
      const std::uint64_t avail_units =
          (dev != nullptr) ? dev->available_allocation_units() : (read_only ? 0ULL : 0x00080000ULL);
      const std::uint32_t sectors_per_unit =
          (dev != nullptr) ? dev->sectors_per_allocation_unit() : 8U;
      const std::uint32_t bytes_per_sector = (dev != nullptr) ? dev->bytes_per_sector() : 2048U;

      mem->Write<std::uint64_t>(fs_info_ptr + 0U, total_units);
      mem->Write<std::uint64_t>(fs_info_ptr + 8U, avail_units);
      mem->Write<std::uint32_t>(fs_info_ptr + 16U, sectors_per_unit);
      mem->Write<std::uint32_t>(fs_info_ptr + 20U, bytes_per_sector);
      written = 24U;
      break;
    }
    case x_file_fs_device_information: {
      if (length < 8U) {
        status = x_status_info_length_mismatch;
        break;
      }
      // FILE_DEVICE_CD_ROM = 0x02, FILE_DEVICE_DISK = 0x07
      mem->Write<std::uint32_t>(fs_info_ptr + 0U, read_only ? 0x00000002U : 0x00000007U);
      mem->Write<std::uint32_t>(fs_info_ptr + 4U, read_only ? 0x00040001U : 0x00000020U);
      written = 8U;
      break;
    }
    case x_file_fs_attribute_information: {
      const std::string_view fs_name = read_only ? "GDFX" : "FATX";
      constexpr std::uint32_t header_size = 12U;
      if (length < header_size) {
        status = x_status_info_length_mismatch;
        break;
      }
      mem->Write<std::uint32_t>(fs_info_ptr + 0U, read_only ? 0x00080000U : 0x00000003U);
      mem->Write<std::uint32_t>(fs_info_ptr + 4U, 255U);
      mem->Write<std::uint32_t>(fs_info_ptr + 8U, static_cast<std::uint32_t>(fs_name.size()));
      const std::uint32_t to_copy =
          std::min<std::uint32_t>(length - header_size, static_cast<std::uint32_t>(fs_name.size()));
      if (to_copy > 0U) {
        mem->CopyToGuest(fs_info_ptr + header_size, fs_name.data(), to_copy);
      }
      written = header_size + to_copy;
      break;
    }
    default:
      status = x_status_invalid_info_class;
      break;
  }

  WriteGuestIoStatus(*mem, io_status_ptr, status, written);
  ReturnStatus(ctx, status);
}

void NtQueryDirectoryFile(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t file_handle = ArgU32(ctx, 0U);
  const std::uint32_t event_handle = ArgU32(ctx, 1U);
  const std::uint32_t apc_routine = ArgGuestAddr(ctx, 2U);
  const std::uint32_t apc_context = ArgU32(ctx, 3U);
  const std::uint32_t io_status_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t file_info_ptr = ArgGuestAddr(ctx, 5U);
  const std::uint32_t length = ArgU32(ctx, 6U);
  const std::uint32_t file_name_ptr = ArgGuestAddr(ctx, 7U);
  const bool restart_scan =
      ((mem != nullptr && mem->IsInitialized()) ? ArgU32(*mem, ctx, 8U) : ArgU32(ctx, 8U)) != 0U;

  if (mem == nullptr || !mem->IsInitialized() || file_info_ptr == 0U ||
      length < sizeof(GuestFileDirectoryInfo)) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  ObjectRef<XFile> xfile = ks.object_table().LookupObject<XFile>(file_handle);
  if (!xfile || xfile->entry() == nullptr) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_invalid_handle, 0U);
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }

  vfs::VfsEntry* dir = xfile->entry();
  if (!dir->is_directory()) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_not_a_directory, 0U);
    ReturnStatus(ctx, x_status_not_a_directory);
    return;
  }

  std::string pattern;
  if (file_name_ptr != 0U) {
    pattern = ReadGuestAnsiString(*mem, file_name_ptr);
    xfile->set_directory_enum_pattern(pattern);
  } else if (restart_scan) {
    xfile->set_directory_enum_pattern({});
  } else {
    pattern = xfile->directory_enum_pattern();
  }
  const std::size_t initial_cursor = restart_scan ? 0U : xfile->directory_enum_index();
  std::size_t cursor = initial_cursor;
  const auto& children = dir->children();

  const vfs::VfsEntry* matched = nullptr;
  std::size_t matched_index = 0U;
  while (cursor < children.size()) {
    const vfs::VfsEntry* child = children[cursor].get();
    ++cursor;
    if (child != nullptr && WildcardMatchIgnoreCase(pattern, child->name())) {
      matched = child;
      matched_index = cursor - 1U;
      break;
    }
  }

  if (matched == nullptr) {
    xfile->set_directory_enum_index(cursor);
    const std::uint32_t done_status =
        (initial_cursor == 0U) ? x_status_no_such_file : x_status_no_more_files;
    WriteGuestIoStatus(*mem, io_status_ptr, done_status, 0U);
    ReturnStatus(ctx, done_status);
    return;
  }

  const auto name_len = static_cast<std::uint32_t>(matched->name().size());
  const std::uint32_t required =
      static_cast<std::uint32_t>(sizeof(GuestFileDirectoryInfo)) + name_len;
  if (length < required) {
    // Do NOT advance directory_enum_index when the caller's buffer is too small.
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_buffer_too_small, 0U);
    ReturnStatus(ctx, x_status_buffer_too_small);
    return;
  }

  xfile->set_directory_enum_index(cursor);

  GuestFileDirectoryInfo out{};
  out.next_entry_offset = 0U;
  out.file_index = static_cast<std::uint32_t>(matched_index);
  out.creation_time = matched->timestamps().create_timestamp;
  out.last_access_time = matched->timestamps().access_timestamp;
  out.last_write_time = matched->timestamps().write_timestamp;
  out.change_time = matched->timestamps().write_timestamp;
  out.end_of_file = matched->size();
  out.allocation_size = matched->allocation_size();
  out.file_attributes = static_cast<std::uint32_t>(matched->attributes());
  out.file_name_length = name_len;

  mem->CopyToGuest(file_info_ptr, &out, sizeof(out));
  if (name_len > 0U) {
    mem->CopyToGuest(file_info_ptr + static_cast<std::uint32_t>(sizeof(out)),
                     matched->name().data(), name_len);
  }

  const auto krnl_state = GetXboxkrnlState(ks);
  CompleteFileIoOperation(ks, *krnl_state, *xfile, XThread::GetCurrentThread(), event_handle,
                          apc_routine, apc_context, io_status_ptr, x_status_success, required);
  ReturnStatus(ctx, x_status_success);
}

void NtQueryFullAttributesFile(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  vfs::VirtualFileSystem* vfs = ks.vfs();
  const std::uint32_t obj_attr_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t file_info_ptr = ArgGuestAddr(ctx, 1U);

  if (mem == nullptr || !mem->IsInitialized() || vfs == nullptr || obj_attr_ptr == 0U ||
      file_info_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::string path = ResolveObjectAttributesFullPath(ks, obj_attr_ptr);
  const vfs::VfsEntry* entry = vfs->ResolvePath(path);
  if (entry == nullptr) {
    ReturnStatus(ctx, x_status_no_such_file);
    return;
  }

  GuestFileNetworkOpenInfo info{};
  info.creation_time = entry->timestamps().create_timestamp;
  info.last_access_time = entry->timestamps().access_timestamp;
  info.last_write_time = entry->timestamps().write_timestamp;
  info.change_time = entry->timestamps().write_timestamp;
  info.allocation_size = entry->allocation_size();
  info.end_of_file = entry->size();
  info.file_attributes = static_cast<std::uint32_t>(entry->attributes());
  info.unknown = 0U;

  mem->CopyToGuest(file_info_ptr, &info, sizeof(info));
  ReturnStatus(ctx, x_status_success);
}

void NtFlushBuffersFile(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t file_handle = ArgU32(ctx, 0U);
  const std::uint32_t io_status_ptr = ArgGuestAddr(ctx, 1U);

  ObjectRef<XFile> xfile = ks.object_table().LookupObject<XFile>(file_handle);
  if (!xfile) {
    if (mem != nullptr && mem->IsInitialized()) {
      WriteGuestIoStatus(*mem, io_status_ptr, x_status_invalid_handle, 0U);
    }
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }

  const std::uint32_t status = xfile->Flush();
  if (mem != nullptr && mem->IsInitialized()) {
    WriteGuestIoStatus(*mem, io_status_ptr, status, 0U);
  }
  ReturnStatus(ctx, status);
}

void NtDeleteFile(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  vfs::VirtualFileSystem* vfs = ks.vfs();
  const std::uint32_t obj_attr_ptr = ArgGuestAddr(ctx, 0U);
  if (vfs == nullptr || obj_attr_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  const std::string path = ResolveObjectAttributesFullPath(ks, obj_attr_ptr);
  ReturnStatus(ctx, VfsStatusToNtStatus(vfs->DeleteEntry(path)));
}

void NtDeviceIoControlFile(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t io_status_ptr = ArgGuestAddr(ctx, 4U);
  if (mem != nullptr && mem->IsInitialized()) {
    WriteGuestIoStatus(*mem, io_status_ptr, x_status_not_supported, 0U);
  }
  ReturnStatus(ctx, x_status_not_supported);
}

void NtClose(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t handle = ArgU32(ctx, 0U);
  ObjectRef<XEvent> closing_ev = ks.object_table().LookupObject<XEvent>(handle);
  const std::uint32_t status = ks.object_table().RemoveHandle(handle);
  if (status == x_status_success && closing_ev && closing_ev->handle_ref_count() == 0) {
    const auto state = GetXboxkrnlState(ks);
    bool wake_waiters = false;
    {
      std::scoped_lock lock(state->io_completion_mutex);
      if (const auto it = state->io_completions.find(closing_ev.Get());
          it != state->io_completions.end()) {
        it->second.closed = true;
        it->second.packets.clear();
        state->io_completions.erase(it);
        wake_waiters = true;
      }
    }
    if (wake_waiters) {
      (void)closing_ev->Set();
    }
  }
  ReturnStatus(ctx, status);
}

void NtDuplicateObject(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t src_handle = ArgU32(ctx, 0U);
  const std::uint32_t new_handle_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t options = ArgU32(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || new_handle_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  std::uint32_t dup_handle = x_invalid_handle_value;
  const std::uint32_t status = ks.object_table().DuplicateHandle(src_handle, &dup_handle);
  if (status != x_status_success) {
    ReturnStatus(ctx, status);
    return;
  }

  if ((options & 1U) != 0U) {  // DUPLICATE_CLOSE_SOURCE
    (void)ks.object_table().RemoveHandle(src_handle);
  }

  mem->Write<std::uint32_t>(new_handle_ptr, dup_handle);
  ReturnStatus(ctx, x_status_success);
}

void ObCreateSymbolicLink(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  vfs::VirtualFileSystem* vfs = ks.vfs();
  const std::uint32_t link_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t target_ptr = ArgGuestAddr(ctx, 1U);

  if (mem == nullptr || !mem->IsInitialized() || vfs == nullptr || link_ptr == 0U ||
      target_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::string link = ReadGuestAnsiString(*mem, link_ptr);
  const std::string target = ReadGuestAnsiString(*mem, target_ptr);
  if (link.empty() || target.empty()) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  ReturnStatus(
      ctx, vfs->RegisterSymbolicLink(link, target) ? x_status_success : x_status_invalid_parameter);
}

void ObDeleteSymbolicLink(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  vfs::VirtualFileSystem* vfs = ks.vfs();
  const std::uint32_t link_ptr = ArgGuestAddr(ctx, 0U);

  if (mem == nullptr || !mem->IsInitialized() || vfs == nullptr || link_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::string link = ReadGuestAnsiString(*mem, link_ptr);
  ReturnStatus(
      ctx, vfs->UnregisterSymbolicLink(link) ? x_status_success : x_status_object_name_not_found);
}

void ObTranslateSymbolicLink(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  vfs::VirtualFileSystem* vfs = ks.vfs();
  const std::uint32_t link_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_ansi_ptr = ArgGuestAddr(ctx, 1U);

  if (mem == nullptr || !mem->IsInitialized() || vfs == nullptr || link_ptr == 0U ||
      out_ansi_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::string link = ReadGuestAnsiString(*mem, link_ptr);
  const std::string resolved = vfs->ResolveSymbolicLinks(link);

  GuestAnsiString dst{};
  mem->CopyFromGuest(&dst, out_ansi_ptr, sizeof(dst));
  const std::uint16_t max_len = dst.maximum_length.Value();
  const std::uint32_t buf_ptr = dst.buffer.Value();
  if (buf_ptr == 0U || max_len < resolved.size()) {
    ReturnStatus(ctx, x_status_buffer_too_small);
    return;
  }

  if (!resolved.empty()) {
    mem->CopyToGuest(buf_ptr, resolved.data(), resolved.size());
  }
  dst.length = static_cast<std::uint16_t>(resolved.size());
  mem->CopyToGuest(out_ansi_ptr, &dst, sizeof(dst));
  ReturnStatus(ctx, x_status_success);
}

void ObReferenceObject(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t guest_obj_ptr = ArgGuestAddr(ctx, 0U);
  if (ObjectRef<XObject> obj = ks.object_table().LookupByGuestPtr(guest_obj_ptr); obj) {
    obj->RetainPointerReference();
  }
  ReturnU32(ctx, 0U);
}

void ObReferenceObjectByHandle(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t object_type_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_object_ptr = ArgGuestAddr(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || out_object_ptr == 0U ||
      !IsGuestIoBufferMapped(*mem, out_object_ptr, sizeof(std::uint32_t),
                             /*require_write=*/true)) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  ObjectRef<XObject> obj = ks.object_table().LookupObject(handle);
  if (!obj) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }

  if (object_type_ptr != 0U) {
    const auto state = GetXboxkrnlState(ks);
    const std::optional<ObjectType> expected = GuestTypePtrToObjectType(*state, object_type_ptr);
    if (expected.has_value() && obj->type() != *expected) {
      ReturnStatus(ctx, x_status_object_type_mismatch);
      return;
    }
  }

  // Acquire the guest pointer reference before publishing `guest_ptr` so concurrent handle
  // closure + thread exit can never reap the guest control block out from under the caller.
  obj->RetainPointerReference();
  const std::uint32_t guest_ptr = EnsureGuestObjectPtr(ks, obj.Get());
  if (guest_ptr == 0U) {
    (void)obj->ReleasePointerReference();
    ReturnStatus(ctx, x_status_no_memory);
    return;
  }

  mem->Write<std::uint32_t>(out_object_ptr, guest_ptr);
  ReturnStatus(ctx, x_status_success);
}

void ObReferenceObjectByName(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t name_ansi_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t object_type_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t out_object_ptr = ArgGuestAddr(ctx, 4U);

  if (mem == nullptr || !mem->IsInitialized() || name_ansi_ptr == 0U || out_object_ptr == 0U ||
      !IsGuestIoBufferMapped(*mem, out_object_ptr, sizeof(std::uint32_t),
                             /*require_write=*/true)) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::string name = ReadGuestAnsiString(*mem, name_ansi_ptr);
  std::uint32_t handle = x_invalid_handle_value;
  const std::uint32_t find_status = ks.object_table().GetObjectByName(name, &handle);
  if (find_status != x_status_success) {
    ReturnStatus(ctx, find_status);
    return;
  }

  ObjectRef<XObject> obj = ks.object_table().LookupObject(handle);
  if (!obj) {
    ReturnStatus(ctx, x_status_object_name_not_found);
    return;
  }

  if (object_type_ptr != 0U) {
    const auto state = GetXboxkrnlState(ks);
    const std::optional<ObjectType> expected = GuestTypePtrToObjectType(*state, object_type_ptr);
    if (expected.has_value() && obj->type() != *expected) {
      ReturnStatus(ctx, x_status_object_type_mismatch);
      return;
    }
  }

  obj->RetainPointerReference();
  const std::uint32_t guest_ptr = EnsureGuestObjectPtr(ks, obj.Get());
  if (guest_ptr == 0U) {
    (void)obj->ReleasePointerReference();
    ReturnStatus(ctx, x_status_no_memory);
    return;
  }
  mem->Write<std::uint32_t>(out_object_ptr, guest_ptr);
  ReturnStatus(ctx, x_status_success);
}

void ObOpenObjectByName(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t obj_attr_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 3U);

  if (mem == nullptr || !mem->IsInitialized() || obj_attr_ptr == 0U || out_handle_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::string name = ResolveObjectAttributesName(*mem, obj_attr_ptr);
  std::uint32_t existing_handle = x_invalid_handle_value;
  const std::uint32_t find_status = ks.object_table().GetObjectByName(name, &existing_handle);
  if (find_status != x_status_success) {
    ReturnStatus(ctx, find_status);
    return;
  }

  std::uint32_t dup_handle = x_invalid_handle_value;
  const std::uint32_t dup_status = ks.object_table().DuplicateHandle(existing_handle, &dup_handle);
  if (dup_status != x_status_success) {
    ReturnStatus(ctx, dup_status);
    return;
  }

  mem->Write<std::uint32_t>(out_handle_ptr, dup_handle);
  ReturnStatus(ctx, x_status_success);
}

void ObOpenObjectByPointer(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  // Xbox 360 NT signature: ObOpenObjectByPointer(PVOID Object, POBJECT_TYPE ObjectType, PHANDLE
  // Handle)
  const std::uint32_t guest_obj_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t object_type_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || guest_obj_ptr == 0U || out_handle_ptr == 0U ||
      !IsGuestIoBufferMapped(*mem, out_handle_ptr, sizeof(std::uint32_t),
                             /*require_write=*/true)) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  std::optional<ObjectType> expected = std::nullopt;
  if (object_type_ptr != 0U) {
    const auto state = GetXboxkrnlState(ks);
    expected = GuestTypePtrToObjectType(*state, object_type_ptr);
  }

  std::uint32_t handle = x_invalid_handle_value;
  const std::uint32_t status =
      ks.object_table().OpenHandleByGuestPtr(guest_obj_ptr, expected, &handle);
  if (status != x_status_success) {
    ReturnStatus(ctx, status);
    return;
  }
  mem->Write<std::uint32_t>(out_handle_ptr, handle);
  ReturnStatus(ctx, x_status_success);
}

void ObDereferenceObject(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t guest_obj_ptr = ArgGuestAddr(ctx, 0U);
  if (ObjectRef<XObject> obj = ks.object_table().LookupByGuestPtr(guest_obj_ptr); obj) {
    (void)obj->ReleasePointerReference();
  }
  ReturnU32(ctx, 0U);
}

void ObLookupThreadByThreadId(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t thread_id = ArgU32(ctx, 0U);
  const std::uint32_t out_thread_ptr = ArgGuestAddr(ctx, 1U);

  if (mem == nullptr || !mem->IsInitialized() || out_thread_ptr == 0U ||
      !IsGuestIoBufferMapped(*mem, out_thread_ptr, sizeof(std::uint32_t),
                             /*require_write=*/true)) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  ObjectRef<XThread> thread = ks.GetThreadById(thread_id);
  if (!thread) {
    ReturnStatus(ctx, x_status_not_found);
    return;
  }

  // Acquire pointer reference BEFORE reading kthread_guest_addr() so concurrent reaping cannot
  // reclaim the guest KTHREAD block between lookup and return (`[S7-KRN-02]`).
  thread->RetainPointerReference();
  const std::uint32_t kthread_ptr = thread->kthread_guest_addr();
  if (kthread_ptr == 0U) {
    (void)thread->ReleasePointerReference();
    ReturnStatus(ctx, x_status_not_found);
    return;
  }
  mem->Write<std::uint32_t>(out_thread_ptr, kthread_ptr);
  ReturnStatus(ctx, x_status_success);
}

void ObLookupAnyThreadByThreadId(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  ObLookupThreadByThreadId(ks, ctx);
}

void ObIsTitleObject(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t guest_obj_ptr = ArgGuestAddr(ctx, 0U);
  const ObjectRef<XObject> obj = ks.object_table().LookupByGuestPtr(guest_obj_ptr);
  ReturnBool(ctx, obj != nullptr);
}

void ObGetWaitableObject(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t guest_obj_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_waitable_ptr = ArgGuestAddr(ctx, 1U);

  if (mem == nullptr || !mem->IsInitialized() || out_waitable_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const ObjectRef<XObject> obj = ks.object_table().LookupByGuestPtr(guest_obj_ptr);
  if (!obj || !obj->IsWaitable()) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  mem->Write<std::uint32_t>(out_waitable_ptr, guest_obj_ptr);
  ReturnStatus(ctx, x_status_success);
}

// ============================================================================
// File System Cache, NT I/O Manager, Completion Ports & STFS Device Helpers
// ============================================================================

void FscSetCacheElementCount(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t count = ArgU32(ctx, 0U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->io_completion_mutex);
  state->fsc_cache_element_count = count;
  ReturnStatus(ctx, x_status_success);
}

void IoCheckShareAccess(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnStatus(ctx, x_status_success);
}

void IoCompleteRequest(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, 0U);
}

void IoCreateDevice(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t out_device_ptr = ArgGuestAddr(ctx, 6U);
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  const std::uint32_t dev_va = ks.AllocateKernelMemory(0x60U, 16U);
  if (dev_va == 0U) {
    ReturnStatus(ctx, x_status_no_memory);
    return;
  }
  if (out_device_ptr != 0U) {
    mem->Write<std::uint32_t>(out_device_ptr, dev_va);
  }
  ReturnStatus(ctx, x_status_success);
}

void IoDeleteDevice(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t dev_va = ArgGuestAddr(ctx, 0U);
  if (dev_va != 0U) {
    ks.FreeKernelMemory(dev_va);
  }
  ReturnU32(ctx, 0U);
}

void IoDismountVolume(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnStatus(ctx, x_status_success);
}

void IoDismountVolumeByFileHandle(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnStatus(ctx, x_status_success);
}

void IoInvalidDeviceRequest(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  constexpr std::uint32_t status_invalid_device_request = 0xC0000010U;
  ReturnStatus(ctx, status_invalid_device_request);
}

void IoRemoveShareAccess(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, 0U);
}

void IoSetShareAccess(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, 0U);
}

void NtCreateIoCompletion(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle_out = ArgGuestAddr(ctx, 0U);
  const std::uint32_t obj_attr_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t max_concurrency = ArgU32(ctx, 3U);
  if (mem == nullptr || !mem->IsInitialized() || handle_out == 0U ||
      !IsGuestIoBufferMapped(*mem, handle_out, sizeof(std::uint32_t), /*require_write=*/true)) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::string name =
      (obj_attr_ptr != 0U) ? ResolveObjectAttributesName(*mem, obj_attr_ptr) : std::string{};
  if (!name.empty()) {
    std::uint32_t existing_handle = x_invalid_handle_value;
    if (ks.object_table().GetObjectByName(name, &existing_handle) == x_status_success) {
      ObjectRef<XEvent> existing_ev = ks.object_table().LookupObject<XEvent>(existing_handle);
      bool is_iocp = false;
      if (existing_ev) {
        const auto state = GetXboxkrnlState(ks);
        std::scoped_lock lock(state->io_completion_mutex);
        const auto it = state->io_completions.find(existing_ev.Get());
        is_iocp = (it != state->io_completions.end() && !it->second.closed);
      }
      if (!is_iocp) {
        ReturnStatus(ctx, x_status_object_type_mismatch);
        return;
      }
      std::uint32_t dup_handle = x_invalid_handle_value;
      const std::uint32_t dup_st = ks.object_table().DuplicateHandle(existing_handle, &dup_handle);
      if (dup_st != x_status_success) {
        ReturnStatus(ctx, dup_st);
        return;
      }
      mem->Write<std::uint32_t>(handle_out, dup_handle);
      ReturnStatus(ctx, x_status_object_name_exists);
      return;
    }
  }

  auto ev = MakeObject<XEvent>(&ks);
  ev->Initialize(/*manual_reset=*/true, /*initial_state=*/false);
  if (!name.empty()) {
    ev->set_name(name);
  }
  std::uint32_t handle = x_invalid_handle_value;
  const std::uint32_t st = ks.object_table().AddHandle(ev, &handle);
  if (st != x_status_success) {
    ReturnStatus(ctx, st);
    return;
  }
  if (!name.empty()) {
    (void)ks.object_table().AddNameMapping(name, handle);
  }
  {
    const auto state = GetXboxkrnlState(ks);
    std::scoped_lock lock(state->io_completion_mutex);
    state->io_completions[ev.Get()] = XboxkrnlState::IoCompletionPortState{
        .packets = {},
        .max_concurrency = max_concurrency,
        .closed = false,
    };
  }
  mem->Write<std::uint32_t>(handle_out, handle);
  ReturnStatus(ctx, x_status_success);
}

void NtQueryIoCompletion(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t info_class = ArgU32(ctx, 1U);
  const std::uint32_t info_buf = ArgGuestAddr(ctx, 2U);
  const std::uint32_t info_len = ArgU32(ctx, 3U);
  const std::uint32_t return_len_ptr = ArgGuestAddr(ctx, 4U);

  if (mem == nullptr || !mem->IsInitialized() || info_buf == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  if (info_class != 0U) {  // IoCompletionBasicInformation = 0
    ReturnStatus(ctx, x_status_invalid_info_class);
    return;
  }
  if (info_len < sizeof(GuestIoCompletionBasicInfo)) {
    ReturnStatus(ctx, x_status_info_length_mismatch);
    return;
  }
  if (!IsGuestIoBufferMapped(*mem, info_buf, sizeof(GuestIoCompletionBasicInfo),
                             /*require_write=*/true) ||
      (return_len_ptr != 0U && !IsGuestIoBufferMapped(*mem, return_len_ptr, sizeof(std::uint32_t),
                                                      /*require_write=*/true))) {
    ReturnStatus(ctx, x_status_access_violation);
    return;
  }

  ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(handle);
  if (!ev) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }

  std::int32_t depth = 0;
  {
    const auto state = GetXboxkrnlState(ks);
    std::scoped_lock lock(state->io_completion_mutex);
    const auto it = state->io_completions.find(ev.Get());
    if (it == state->io_completions.end() || it->second.closed) {
      ReturnStatus(ctx, x_status_object_type_mismatch);
      return;
    }
    depth = static_cast<std::int32_t>(it->second.packets.size());
  }

  GuestIoCompletionBasicInfo info{};
  info.depth = depth;
  mem->CopyToGuest(info_buf, &info, sizeof(info));
  if (return_len_ptr != 0U) {
    mem->Write<std::uint32_t>(return_len_ptr, static_cast<std::uint32_t>(sizeof(info)));
  }
  ReturnStatus(ctx, x_status_success);
}

void NtSetIoCompletion(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t key_ctx = ArgU32(ctx, 1U);
  const std::uint32_t apc_ctx = ArgU32(ctx, 2U);
  const std::uint32_t io_status = ArgU32(ctx, 3U);
  const std::uint32_t io_info = ArgU32(ctx, 4U);

  ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(handle);
  if (!ev) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }
  {
    const auto state = GetXboxkrnlState(ks);
    std::scoped_lock lock(state->io_completion_mutex);
    const auto it = state->io_completions.find(ev.Get());
    if (it == state->io_completions.end()) {
      ReturnStatus(ctx, x_status_object_type_mismatch);
      return;
    }
    if (it->second.closed) {
      ReturnStatus(ctx, x_status_invalid_handle);
      return;
    }
    it->second.packets.push_back(XboxkrnlState::IoCompletionPacket{
        .key_context = key_ctx,
        .apc_context = apc_ctx,
        .io_status = io_status,
        .io_information = io_info,
    });
    (void)ev->Set();
  }
  ReturnStatus(ctx, x_status_success);
}

void NtRemoveIoCompletion(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t key_out = ArgGuestAddr(ctx, 1U);
  const std::uint32_t apc_out = ArgGuestAddr(ctx, 2U);
  const std::uint32_t iosb_out = ArgGuestAddr(ctx, 3U);
  const std::uint32_t timeout_ptr = ArgGuestAddr(ctx, 4U);

  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  if ((key_out != 0U &&
       !IsGuestIoBufferMapped(*mem, key_out, sizeof(std::uint32_t), /*require_write=*/true)) ||
      (apc_out != 0U &&
       !IsGuestIoBufferMapped(*mem, apc_out, sizeof(std::uint32_t), /*require_write=*/true)) ||
      (iosb_out != 0U && !IsGuestIoBufferMapped(*mem, iosb_out, sizeof(GuestIoStatusBlock),
                                                /*require_write=*/true)) ||
      (timeout_ptr != 0U &&
       !IsGuestIoBufferMapped(*mem, timeout_ptr, sizeof(std::uint64_t), /*require_write=*/false))) {
    ReturnStatus(ctx, x_status_access_violation);
    return;
  }

  ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(handle);
  if (!ev) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }

  const auto state = GetXboxkrnlState(ks);
  {
    std::scoped_lock lock(state->io_completion_mutex);
    if (!state->io_completions.contains(ev.Get())) {
      ReturnStatus(ctx, x_status_object_type_mismatch);
      return;
    }
  }

  const auto try_pop = [&](XboxkrnlState::IoCompletionPacket* out_pkt, bool* out_closed) -> bool {
    *out_closed = false;
    std::scoped_lock lock(state->io_completion_mutex);
    const auto it = state->io_completions.find(ev.Get());
    if (it == state->io_completions.end() || it->second.closed) {
      *out_closed = true;
      return false;
    }
    if (it->second.packets.empty()) {
      (void)ev->Reset();
      return false;
    }
    *out_pkt = it->second.packets.front();
    it->second.packets.pop_front();
    if (it->second.packets.empty()) {
      (void)ev->Reset();
    }
    return true;
  };

  XboxkrnlState::IoCompletionPacket pkt{};
  bool port_closed = false;
  const std::optional<std::uint64_t> initial_timeout_ns = ReadNtTimeoutNs(*mem, timeout_ptr);
  const auto start_tp = std::chrono::steady_clock::now();

  if (!try_pop(&pkt, &port_closed)) {
    if (port_closed) {
      ReturnStatus(ctx, x_status_cancelled);
      return;
    }
    if (initial_timeout_ns.has_value() && *initial_timeout_ns == 0ULL) {
      ReturnStatus(ctx, x_status_timeout);
      return;
    }
    for (;;) {
      std::optional<std::uint64_t> remaining_ns = initial_timeout_ns;
      if (initial_timeout_ns.has_value()) {
        const auto elapsed_ns =
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - start_tp)
                                           .count());
        if (elapsed_ns >= *initial_timeout_ns) {
          if (try_pop(&pkt, &port_closed)) {
            break;
          }
          ReturnStatus(ctx, port_closed ? x_status_cancelled : x_status_timeout);
          return;
        }
        remaining_ns = *initial_timeout_ns - elapsed_ns;
      }

      const std::uint32_t wst = ev->Wait(remaining_ns, /*alertable=*/true, /*wait_mode=*/1U);
      if (wst == x_status_timeout) {
        if (try_pop(&pkt, &port_closed)) {
          break;
        }
        ReturnStatus(ctx, port_closed ? x_status_cancelled : x_status_timeout);
        return;
      }
      if (wst != x_status_success) {
        ReturnStatus(ctx, wst);
        return;
      }
      if (try_pop(&pkt, &port_closed)) {
        break;
      }
      if (port_closed) {
        ReturnStatus(ctx, x_status_cancelled);
        return;
      }
    }
  }

  if (key_out != 0U) {
    mem->Write<std::uint32_t>(key_out, pkt.key_context);
  }
  if (apc_out != 0U) {
    mem->Write<std::uint32_t>(apc_out, pkt.apc_context);
  }
  WriteGuestIoStatus(*mem, iosb_out, pkt.io_status, pkt.io_information);
  ReturnStatus(ctx, x_status_success);
}

void StfsCreateDevice(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnStatus(ctx, x_status_success);
}

void StfsControlDevice(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnStatus(ctx, x_status_success);
}

}  // namespace xello::kernel::xboxkrnl
