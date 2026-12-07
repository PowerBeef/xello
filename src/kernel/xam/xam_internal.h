// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/base/endian.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xam.h"
#include "xello/kernel/xobject.h"
#include "xello/memory/memory.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace xello::kernel::xam::detail {

// Registers an authentic HLE ordinal handler while cleaning up any stale unimplemented Phase-1
// seed entry with the same name at a different ordinal so name lookups resolve unambiguously.
inline void RegisterHleOrdinal(KernelState& ks, std::string_view library, std::uint16_t ordinal,
                               std::string_view name, HleHandler handler) {
  ExportResolver& resolver = ks.export_resolver();
  if (const ExportEntry* existing = resolver.FindExportByName(library, name);
      existing != nullptr && existing->ordinal != ordinal && !existing->implemented) {
    ExportEntry renamed = *existing;
    renamed.name = "ord_" + std::to_string(existing->ordinal);
    (void)resolver.RegisterExport(std::move(renamed));
  }
  (void)ks.hle_dispatcher().RegisterHandler(library, ordinal, name, handler);
}

// Converts a Win32/Xbox X_ERROR_* code into the authentic Xbox 360 XOVERLAPPED::dwExtendedError
// HRESULT (`S_OK` on success, `HRESULT_FROM_WIN32(err)` on Win32 errors such as
// `ERROR_NO_SUCH_USER` -> `0x80070525`, preserving existing negative HRESULTs verbatim).
[[nodiscard]] constexpr std::uint32_t ToOverlappedExtendedError(std::uint32_t err) noexcept {
  if (err == x_error_success) {
    return 0U;
  }
  if ((err & 0x80000000U) != 0U) {
    return err;
  }
  return 0x80070000U | (err & 0xFFFFU);
}

// Validates that `[guest_addr, guest_addr + byte_size)` is mapped readable (and writable when
// `require_write == true`) across every covered 4 KiB guest page, excluding MMIO (0x7F000000..).
[[nodiscard]] inline bool IsGuestRangeAccessible(const memory::Memory& memory,
                                                 std::uint32_t guest_addr, std::size_t byte_size,
                                                 bool require_write) noexcept {
  if (!memory.IsInitialized() || guest_addr == 0U || byte_size == 0U) {
    return false;
  }
  const std::uint64_t end =
      static_cast<std::uint64_t>(guest_addr) + static_cast<std::uint64_t>(byte_size);
  if (end > 0x100000000ULL || memory::Memory::OverlapsMmioWindow(guest_addr, byte_size)) {
    return false;
  }
  constexpr std::uint64_t guest_page_size = 0x1000ULL;
  constexpr std::uint64_t guest_page_mask = ~(guest_page_size - 1ULL);
  const std::uint64_t first_page = static_cast<std::uint64_t>(guest_addr) & guest_page_mask;
  const std::uint64_t last_page = (end - 1ULL) & guest_page_mask;
  const auto& spt = memory.shadow_page_table();
  for (std::uint64_t page = first_page; page <= last_page; page += guest_page_size) {
    const auto entry = spt.LoadAddress(static_cast<std::uint32_t>(page));
    if (!entry.IsReadable()) {
      return false;
    }
    if (require_write && !entry.IsWritable()) {
      return false;
    }
  }
  return true;
}

// Reads a NUL-terminated UTF-16BE string from guest RAM into UTF-8 with page-by-page bounds checks.
[[nodiscard]] inline std::string ReadGuestUtf16BeString(const memory::Memory& memory,
                                                        std::uint32_t guest_addr,
                                                        std::size_t max_chars = 1024U) {
  if (guest_addr == 0U || !memory.IsInitialized() || max_chars == 0U) {
    return {};
  }
  constexpr std::uint64_t k_page_mask = ~0xFFFULL;
  std::uint64_t validated_page = ~0ULL;
  std::string out;
  for (std::size_t i = 0U; i < max_chars; ++i) {
    const std::uint64_t addr64 =
        static_cast<std::uint64_t>(guest_addr) + static_cast<std::uint64_t>(i * 2U);
    if (addr64 + 2ULL > 0x100000000ULL) {
      break;
    }
    const std::uint64_t first_page = addr64 & k_page_mask;
    const std::uint64_t last_page = (addr64 + 1ULL) & k_page_mask;
    if (first_page != validated_page || last_page != validated_page) {
      if (!IsGuestRangeAccessible(memory, static_cast<std::uint32_t>(addr64), 2U,
                                  /*require_write=*/false)) {
        break;
      }
      validated_page = last_page;
    }
    const auto cu =
        static_cast<std::uint32_t>(memory.Read<std::uint16_t>(static_cast<std::uint32_t>(addr64)));
    if (cu == 0U) {
      break;
    }
    if (cu < 0x80U) {
      out.push_back(static_cast<char>(cu));
    } else if (cu < 0x800U) {
      out.push_back(static_cast<char>(0xC0U | (cu >> 6U)));
      out.push_back(static_cast<char>(0x80U | (cu & 0x3FU)));
    } else {
      out.push_back(static_cast<char>(0xE0U | (cu >> 12U)));
      out.push_back(static_cast<char>(0x80U | ((cu >> 6U) & 0x3FU)));
      out.push_back(static_cast<char>(0x80U | (cu & 0x3FU)));
    }
  }
  return out;
}

// Decodes a fixed-capacity big-endian UTF-16 array into UTF-8.
[[nodiscard]] inline std::string DecodeUtf16BeBuffer(const base::be<std::uint16_t>* units,
                                                     std::size_t max_units) {
  if (units == nullptr || max_units == 0U) {
    return {};
  }
  std::string out;
  for (std::size_t i = 0U; i < max_units; ++i) {
    const std::uint32_t cu = units[i].Value();
    if (cu == 0U) {
      break;
    }
    if (cu < 0x80U) {
      out.push_back(static_cast<char>(cu));
    } else if (cu < 0x800U) {
      out.push_back(static_cast<char>(0xC0U | (cu >> 6U)));
      out.push_back(static_cast<char>(0x80U | (cu & 0x3FU)));
    } else {
      out.push_back(static_cast<char>(0xE0U | (cu >> 12U)));
      out.push_back(static_cast<char>(0x80U | ((cu >> 6U) & 0x3FU)));
      out.push_back(static_cast<char>(0x80U | (cu & 0x3FU)));
    }
  }
  return out;
}

// Encodes UTF-8 text into UTF-16BE code units (BMP) with NUL terminator.
// Returns the number of non-NUL code units written.
inline std::size_t EncodeUtf16BeBuffer(base::be<std::uint16_t>* dst, std::size_t max_units,
                                       std::string_view text) noexcept {
  if (dst == nullptr || max_units == 0U) {
    return 0U;
  }
  for (std::size_t i = 0U; i < max_units; ++i) {
    dst[i] = 0U;
  }
  if (max_units == 1U) {
    return 0U;
  }
  std::size_t written = 0U;
  std::size_t i = 0U;
  while (i < text.size() && (written + 1U) < max_units) {
    const auto b0 = static_cast<std::uint8_t>(text[i]);
    std::uint32_t cp = 0U;
    if ((b0 & 0x80U) == 0U) {
      cp = b0;
      i += 1U;
    } else if ((b0 & 0xE0U) == 0xC0U && (i + 1U) < text.size()) {
      const auto b1 = static_cast<std::uint8_t>(text[i + 1U]);
      cp = (static_cast<std::uint32_t>(b0 & 0x1FU) << 6U) | static_cast<std::uint32_t>(b1 & 0x3FU);
      i += 2U;
    } else if ((b0 & 0xF0U) == 0xE0U && (i + 2U) < text.size()) {
      const auto b1 = static_cast<std::uint8_t>(text[i + 1U]);
      const auto b2 = static_cast<std::uint8_t>(text[i + 2U]);
      cp = (static_cast<std::uint32_t>(b0 & 0x0FU) << 12U) |
           (static_cast<std::uint32_t>(b1 & 0x3FU) << 6U) | static_cast<std::uint32_t>(b2 & 0x3FU);
      i += 3U;
    } else {
      cp = '?';
      i += 1U;
    }
    dst[written++] = static_cast<std::uint16_t>(cp & 0xFFFFU);
  }
  dst[written] = 0U;
  return written;
}

// Counts the number of non-NUL BMP UTF-16 code units EncodeUtf16BeBuffer will produce for `text`.
[[nodiscard]] inline std::size_t CountUtf16BeCodeUnits(std::string_view text) noexcept {
  std::size_t count = 0U;
  std::size_t i = 0U;
  while (i < text.size()) {
    const auto b0 = static_cast<std::uint8_t>(text[i]);
    if ((b0 & 0x80U) == 0U) {
      i += 1U;
    } else if ((b0 & 0xE0U) == 0xC0U && (i + 1U) < text.size()) {
      i += 2U;
    } else if ((b0 & 0xF0U) == 0xE0U && (i + 2U) < text.size()) {
      i += 3U;
    } else {
      i += 1U;
    }
    ++count;
  }
  return count;
}

// Writes UTF-8 text as NUL-terminated UTF-16BE into guest RAM.
inline std::size_t WriteGuestUtf16BeString(memory::Memory& memory, std::uint32_t guest_addr,
                                           std::string_view text, std::size_t max_chars) {
  if (guest_addr == 0U || !memory.IsInitialized() || max_chars == 0U) {
    return 0U;
  }
  std::vector<base::be<std::uint16_t>> buf(max_chars, base::be<std::uint16_t>{0U});
  const std::size_t count = EncodeUtf16BeBuffer(buf.data(), buf.size(), text);
  const std::size_t write_bytes = (count + 1U) * sizeof(std::uint16_t);
  if (!IsGuestRangeAccessible(memory, guest_addr, write_bytes, /*require_write=*/true)) {
    return 0U;
  }
  memory.CopyToGuest(guest_addr, buf.data(), write_bytes);
  return count;
}

// Retail Xbox 360 XAM private enumerator header returned by XamGetPrivateEnumStructureFromHandle
// (ordinal 0x024F). Guest XDK helpers (`XContentAggregateEnumerate`, etc.) inspect `+0x00`
// (`app_id`), `+0x04` (`open_message`), `+0x0C` (`user_index`), `+0x10` (`items_per_enumerate`),
// and pass `+0x18` (`extra_data`) to `XMsgInProcessCall`, then release via `ObDereferenceObject`.
inline constexpr std::uint32_t xam_app_id_xam = 0x000000FEU;
inline constexpr std::uint32_t xam_msg_content_enumerate = 0x00020005U;
inline constexpr std::uint32_t xam_msg_content_close = 0x00020006U;
inline constexpr std::uint32_t xam_msg_device_enumerate = 0x0002000BU;
inline constexpr std::uint32_t xam_msg_device_close = 0x0002000CU;
inline constexpr std::uint32_t xam_msg_content_aggregate_enumerate = 0x0002000EU;
inline constexpr std::uint32_t xam_msg_content_aggregate_close = 0x0002000FU;
inline constexpr std::uint32_t xam_msg_achievement_enumerate = 0x000B0001U;
inline constexpr std::uint32_t xam_msg_achievement_close = 0x000B0002U;
inline constexpr std::uint32_t xam_msg_friends_enumerate = 0x00050002U;
inline constexpr std::uint32_t xam_msg_friends_close = 0x00050003U;
inline constexpr std::uint32_t xam_msg_avatar_enumerate = 0x000F0001U;
inline constexpr std::uint32_t xam_msg_avatar_close = 0x000F0002U;

struct GuestXamEnumeratorHeader {
  base::be<std::uint32_t> app_id{0U};               // +0x00
  base::be<std::uint32_t> open_message{0U};         // +0x04
  base::be<std::uint32_t> close_message{0U};        // +0x08
  base::be<std::uint32_t> user_index{0U};           // +0x0C
  base::be<std::uint32_t> items_per_enumerate{1U};  // +0x10
  base::be<std::uint32_t> flags{0U};                // +0x14
};
static_assert(sizeof(GuestXamEnumeratorHeader) == 0x18U);

// Clean-room Xbox 360 offline XGI session kernel object managed by ObjectTable (supports both
// XamSessionCreateHandle / XamSessionRefObjByHandle / ObDereferenceObject and NtClose cleanly).
class XSessionObject final : public XObject {
 public:
  static constexpr ObjectType object_type = ObjectType::kEventQueue;
  static constexpr std::size_t session_info_bytes = 60U;  // XNKID(8) + XNADDR(36) + XNKEY(16)

  explicit XSessionObject(KernelState* ks) noexcept : XObject(ks, ObjectType::kEventQueue) {}

  ~XSessionObject() override { ReleasePrivateBuffer(/*unregister_from_table=*/false); }

  [[nodiscard]] bool IsWaitable() const noexcept override { return false; }

  void SetHandle(std::uint32_t handle) noexcept {
    std::scoped_lock lock(session_mutex_);
    handle_ = handle;
    if (private_guest_ptr_ != 0U && kernel_state_ != nullptr &&
        kernel_state_->memory() != nullptr && kernel_state_->memory()->IsInitialized()) {
      kernel_state_->memory()->Write<std::uint32_t>(private_guest_ptr_, handle_);
    }
  }

  [[nodiscard]] std::uint32_t handle() const noexcept {
    std::scoped_lock lock(session_mutex_);
    return handle_;
  }

  [[nodiscard]] std::uint32_t EnsurePrivateBuffer() {
    std::uint32_t newly_allocated = 0U;
    std::uint32_t result = 0U;
    {
      std::scoped_lock lock(session_mutex_);
      if (private_guest_ptr_ != 0U) {
        return private_guest_ptr_;
      }
      if (kernel_state_ != nullptr && kernel_state_->memory() != nullptr &&
          kernel_state_->memory()->IsInitialized()) {
        constexpr std::uint32_t k_session_obj_bytes = 0x40U;
        private_guest_ptr_ = kernel_state_->AllocateKernelMemory(k_session_obj_bytes, 16U);
        if (private_guest_ptr_ != 0U) {
          kernel_state_->memory()->ZeroGuest(private_guest_ptr_, k_session_obj_bytes);
          if (handle_ != 0U) {
            kernel_state_->memory()->Write<std::uint32_t>(private_guest_ptr_, handle_);
          }
          newly_allocated = private_guest_ptr_;
        }
      }
      result = private_guest_ptr_;
    }
    if (newly_allocated != 0U && kernel_state_ != nullptr) {
      kernel_state_->object_table().RegisterGuestObject(newly_allocated, this);
    }
    return result;
  }

  struct StateSnapshot {
    std::uint32_t flags = 0U;
    std::uint32_t user_index = 0U;
    std::uint32_t max_public_slots = 0U;
    std::uint32_t max_private_slots = 0U;
    std::uint32_t member_count = 0U;
    std::uint64_t nonce = 0ULL;
    std::array<std::uint8_t, session_info_bytes> session_info{};
    bool created = false;
    bool started = false;
    bool ended = false;
    bool deleted = false;
  };

  void Configure(std::uint32_t flags, std::uint32_t user_index, std::uint32_t max_public_slots,
                 std::uint32_t max_private_slots, std::uint64_t nonce,
                 const std::array<std::uint8_t, session_info_bytes>& session_info) noexcept {
    std::scoped_lock lock(session_mutex_);
    state_.flags = flags;
    state_.user_index = user_index;
    state_.max_public_slots = max_public_slots;
    state_.max_private_slots = max_private_slots;
    state_.nonce = nonce;
    state_.session_info = session_info;
    state_.created = true;
    state_.started = false;
    state_.ended = false;
    state_.deleted = false;
  }

  void Modify(std::uint32_t flags, std::uint32_t max_public_slots,
              std::uint32_t max_private_slots) noexcept {
    std::scoped_lock lock(session_mutex_);
    state_.flags = flags;
    state_.max_public_slots = max_public_slots;
    state_.max_private_slots = max_private_slots;
  }

  void JoinMembers(std::uint32_t count) noexcept {
    std::scoped_lock lock(session_mutex_);
    const std::uint32_t max_total =
        std::max<std::uint32_t>(state_.max_public_slots + state_.max_private_slots, 1U);
    state_.member_count = std::min(max_total, state_.member_count + count);
  }

  void LeaveMembers(std::uint32_t count) noexcept {
    std::scoped_lock lock(session_mutex_);
    state_.member_count = (count >= state_.member_count) ? 0U : (state_.member_count - count);
  }

  void Start() noexcept {
    std::scoped_lock lock(session_mutex_);
    state_.started = true;
    state_.ended = false;
  }

  void End() noexcept {
    std::scoped_lock lock(session_mutex_);
    state_.started = false;
    state_.ended = true;
  }

  void MarkDeleted() noexcept {
    std::scoped_lock lock(session_mutex_);
    state_.started = false;
    state_.deleted = true;
  }

  void UpdateSessionInfo(const std::array<std::uint8_t, session_info_bytes>& info) noexcept {
    std::scoped_lock lock(session_mutex_);
    state_.session_info = info;
  }

  [[nodiscard]] StateSnapshot Snapshot() const noexcept {
    std::scoped_lock lock(session_mutex_);
    return state_;
  }

 protected:
  void OnAllHandlesClosed() override {
    if (pointer_ref_count() == 0) {
      ReleasePrivateBuffer(/*unregister_from_table=*/true);
    }
  }

  void OnPointerReferencesZero() override {
    if (handle_ref_count() == 0) {
      ReleasePrivateBuffer(/*unregister_from_table=*/true);
    }
  }

 private:
  void ReleasePrivateBuffer(bool unregister_from_table) noexcept {
    std::uint32_t addr = 0U;
    {
      std::scoped_lock lock(session_mutex_);
      addr = private_guest_ptr_;
      private_guest_ptr_ = 0U;
    }
    if (addr != 0U && kernel_state_ != nullptr) {
      if (unregister_from_table) {
        kernel_state_->object_table().UnregisterGuestObject(addr);
      }
      kernel_state_->FreeKernelMemory(addr);
    }
  }

  mutable std::mutex session_mutex_;
  std::uint32_t handle_ = 0U;
  std::uint32_t private_guest_ptr_ = 0U;
  StateSnapshot state_{};
};

// Base kernel object for XAM handle-based enumerators (stored inside ObjectTable so NtClose and
// KernelState::Shutdown() manage ownership cleanly with zero leaks).
class XEnumerator : public XObject {
 public:
  static constexpr ObjectType object_type = ObjectType::kEventQueue;

  enum class Kind : std::uint8_t {
    kGeneric = 0U,
    kContent = 1U,
    kDevice = 2U,
    kAchievement = 3U,
    kStats = 4U,
    kFriends = 5U,
    kAvatarAssets = 6U,
  };

  XEnumerator(KernelState* ks, Kind kind, std::uint32_t items_per_enumerate,
              std::uint32_t item_size, std::uint32_t extra_size = 0U)
      : XObject(ks, ObjectType::kEventQueue),
        kind_(kind),
        items_per_enumerate_(items_per_enumerate),
        item_size_(item_size),
        extra_size_(extra_size) {}

  ~XEnumerator() override { ReleasePrivateBuffer(/*unregister_from_table=*/false); }

  [[nodiscard]] bool IsWaitable() const noexcept override { return false; }
  [[nodiscard]] Kind kind() const noexcept { return kind_; }
  [[nodiscard]] std::uint32_t items_per_enumerate() const noexcept { return items_per_enumerate_; }
  [[nodiscard]] std::uint32_t item_size() const noexcept { return item_size_; }
  [[nodiscard]] std::uint32_t extra_size() const noexcept { return extra_size_; }

  void SetHeaderMetadata(std::uint32_t app_id, std::uint32_t open_message,
                         std::uint32_t close_message, std::uint32_t user_index,
                         std::uint32_t flags) noexcept {
    std::scoped_lock lock(enum_mutex_);
    app_id_ = app_id;
    open_message_ = open_message;
    close_message_ = close_message;
    user_index_ = user_index;
    flags_ = flags;
  }

  void SetHandle(std::uint32_t handle) noexcept {
    std::scoped_lock lock(enum_mutex_);
    handle_ = handle;
    if (private_guest_ptr_ != 0U && kernel_state_ != nullptr &&
        kernel_state_->memory() != nullptr && kernel_state_->memory()->IsInitialized()) {
      kernel_state_->memory()->Write<std::uint32_t>(
          private_guest_ptr_ + static_cast<std::uint32_t>(sizeof(GuestXamEnumeratorHeader)),
          handle_);
    }
  }

  [[nodiscard]] std::uint32_t EnsurePrivateBuffer() {
    std::uint32_t newly_allocated = 0U;
    std::uint32_t result = 0U;
    {
      std::scoped_lock lock(enum_mutex_);
      if (private_guest_ptr_ != 0U) {
        return private_guest_ptr_;
      }
      if (kernel_state_ != nullptr && kernel_state_->memory() != nullptr &&
          kernel_state_->memory()->IsInitialized()) {
        const std::uint32_t total_size = std::max<std::uint32_t>(
            static_cast<std::uint32_t>(sizeof(GuestXamEnumeratorHeader)) + extra_size_, 0x40U);
        private_guest_ptr_ = kernel_state_->AllocateKernelMemory(total_size, 16U);
        if (private_guest_ptr_ != 0U) {
          kernel_state_->memory()->ZeroGuest(private_guest_ptr_, total_size);
          GuestXamEnumeratorHeader hdr{};
          hdr.app_id = app_id_;
          hdr.open_message = open_message_;
          hdr.close_message = close_message_;
          hdr.user_index = user_index_;
          hdr.items_per_enumerate = items_per_enumerate_;
          hdr.flags = flags_;
          kernel_state_->memory()->CopyToGuest(private_guest_ptr_, &hdr, sizeof(hdr));
          if (handle_ != 0U) {
            kernel_state_->memory()->Write<std::uint32_t>(
                private_guest_ptr_ + static_cast<std::uint32_t>(sizeof(GuestXamEnumeratorHeader)),
                handle_);
          }
          newly_allocated = private_guest_ptr_;
        }
      }
      result = private_guest_ptr_;
    }
    if (newly_allocated != 0U && kernel_state_ != nullptr) {
      kernel_state_->object_table().RegisterGuestObject(newly_allocated, this);
    }
    return result;
  }

  // Writes up to items_per_enumerate_ items into guest RAM at `buffer_ptr`.
  // Returns x_error_success (with *out_count > 0) or x_error_no_more_files when exhausted.
  virtual std::uint32_t WriteNextBatch(memory::Memory& memory, std::uint32_t buffer_ptr,
                                       std::uint32_t buffer_size, std::uint32_t* out_count) {
    (void)memory;
    (void)buffer_ptr;
    (void)buffer_size;
    if (out_count != nullptr) {
      *out_count = 0U;
    }
    return x_error_no_more_files;
  }

  // Writes the next aggregate-enumerate XMsgInProcessCall (`0x0002000E`) entry (`0x200` B buffer).
  virtual std::uint32_t WriteNextAggregateMessage(memory::Memory& memory, std::uint32_t buffer_ptr,
                                                  std::uint32_t buffer_size,
                                                  std::uint32_t* out_count) {
    (void)memory;
    (void)buffer_ptr;
    (void)buffer_size;
    if (out_count != nullptr) {
      *out_count = 0U;
    }
    return 0x80070012U;  // HRESULT_FROM_WIN32(ERROR_NO_MORE_FILES)
  }

 protected:
  void OnAllHandlesClosed() override {
    if (pointer_ref_count() == 0) {
      ReleasePrivateBuffer(/*unregister_from_table=*/true);
    }
  }

  void OnPointerReferencesZero() override {
    if (handle_ref_count() == 0) {
      ReleasePrivateBuffer(/*unregister_from_table=*/true);
    }
  }

  void ReleasePrivateBuffer(bool unregister_from_table) {
    std::uint32_t ptr_to_free = 0U;
    {
      std::scoped_lock lock(enum_mutex_);
      ptr_to_free = std::exchange(private_guest_ptr_, 0U);
    }
    if (ptr_to_free != 0U && kernel_state_ != nullptr) {
      kernel_state_->FreeKernelMemory(ptr_to_free);
      if (unregister_from_table) {
        // Drop the guest_ptr_table_ reference last (may destroy `this` if final ref).
        kernel_state_->object_table().UnregisterGuestObject(ptr_to_free, this);
      }
    }
  }

  mutable std::mutex enum_mutex_;
  Kind kind_ = Kind::kGeneric;
  std::uint32_t items_per_enumerate_ = 1U;
  std::uint32_t item_size_ = 0U;
  std::uint32_t extra_size_ = 0U;
  std::uint32_t app_id_ = xam_app_id_xam;
  std::uint32_t open_message_ = 0U;
  std::uint32_t close_message_ = 0U;
  std::uint32_t user_index_ = 0U;
  std::uint32_t flags_ = 0U;
  std::uint32_t handle_ = 0U;
  std::uint32_t private_guest_ptr_ = 0U;
  std::size_t cursor_ = 0U;
};

// Handles `XMsgInProcessCall(app=0xFE, msg=0x0002000E, req_ptr)` for `XContentAggregateEnumerate`.
[[nodiscard]] std::uint32_t HandleContentAggregateEnumerateMessage(KernelState& ks,
                                                                   std::uint32_t req_ptr);

// Concrete kernel object backing XamTaskSchedule / XamTaskShouldExit / XamTaskCloseHandle.
class XamTaskObject final : public XObject {
 public:
  static constexpr ObjectType object_type = ObjectType::kEventQueue;

  XamTaskObject(KernelState* ks, std::uint32_t callback_addr, std::uint32_t param_addr) noexcept
      : XObject(ks, ObjectType::kEventQueue),
        callback_addr_(callback_addr),
        param_addr_(param_addr) {}

  ~XamTaskObject() override = default;

  [[nodiscard]] bool IsWaitable() const noexcept override { return false; }
  void RequestCancel() noexcept { cancelled_.store(true, std::memory_order_release); }
  [[nodiscard]] bool IsCancelled() const noexcept {
    return cancelled_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint32_t callback_addr() const noexcept { return callback_addr_; }
  [[nodiscard]] std::uint32_t param_addr() const noexcept { return param_addr_; }

 private:
  std::uint32_t callback_addr_ = 0U;
  std::uint32_t param_addr_ = 0U;
  std::atomic<bool> cancelled_{false};
};

// Concrete kernel object backing XamCacheOpenFile (@692) / XamCacheCloseFile (@693).
class XamCacheFileObject final : public XObject {
 public:
  static constexpr ObjectType object_type = ObjectType::kFile;

  XamCacheFileObject(KernelState* ks, std::uint32_t file_type, std::uint64_t cache_key,
                     std::uint32_t guest_entry_ptr) noexcept
      : XObject(ks, ObjectType::kFile),
        file_type_(file_type),
        cache_key_(cache_key),
        guest_entry_ptr_(guest_entry_ptr) {}

  ~XamCacheFileObject() override = default;

  [[nodiscard]] bool IsWaitable() const noexcept override { return false; }
  [[nodiscard]] std::uint32_t file_type() const noexcept { return file_type_; }
  [[nodiscard]] std::uint64_t cache_key() const noexcept { return cache_key_; }
  [[nodiscard]] std::uint32_t guest_entry_ptr() const noexcept { return guest_entry_ptr_; }

 private:
  std::uint32_t file_type_ = 0U;
  std::uint64_t cache_key_ = 0ULL;
  std::uint32_t guest_entry_ptr_ = 0U;
};

// Shuts down and detaches any WSA async overlapped/event hub bound to `ks` (idempotent).
void ShutdownXamNet(KernelState& ks);

}  // namespace xello::kernel::xam::detail
