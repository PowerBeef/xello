// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/logging.h"
#include "xello/kernel/content_manager.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xam.h"
#include "xello/vfs/virtual_file_system.h"

#include "xam_internal.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace xello::kernel::xam {

namespace {

using detail::ToOverlappedExtendedError;

[[nodiscard]] ContentPackageInfo ReadGuestContentData(const memory::Memory& memory,
                                                      std::uint32_t content_data_ptr) {
  GuestXContentData raw{};
  memory.CopyFromGuest(&raw, content_data_ptr, sizeof(raw));

  ContentPackageInfo info{};
  info.device_id = raw.device_id.Value();
  info.content_type = raw.content_type.Value();
  info.display_name = detail::DecodeUtf16BeBuffer(raw.display_name, content_max_display_name_chars);
  const std::size_t fname_len = ::strnlen(raw.file_name, content_max_file_name_chars);
  info.file_name.assign(raw.file_name, fname_len);
  return info;
}

void WriteGuestContentData(memory::Memory& memory, std::uint32_t dst_addr,
                           const ContentPackageInfo& info) {
  GuestXContentData raw{};
  raw.device_id = info.device_id;
  raw.content_type = info.content_type;
  (void)detail::EncodeUtf16BeBuffer(raw.display_name, content_max_display_name_chars,
                                    info.display_name);
  const std::size_t copy_len = std::min(info.file_name.size(), content_max_file_name_chars);
  if (copy_len > 0U) {
    std::memcpy(raw.file_name, info.file_name.data(), copy_len);
  }
  memory.CopyToGuest(dst_addr, &raw, sizeof(raw));
}

void WriteGuestContentAggregateData(memory::Memory& memory, std::uint32_t dst_addr,
                                    const ContentPackageInfo& info, std::uint32_t fallback_title_id,
                                    std::uint64_t fallback_xuid) {
  GuestXContentAggregateData raw{};
  raw.content_data.device_id = info.device_id;
  raw.content_data.content_type = info.content_type;
  (void)detail::EncodeUtf16BeBuffer(raw.content_data.display_name, content_max_display_name_chars,
                                    info.display_name);
  const std::size_t copy_len = std::min(info.file_name.size(), content_max_file_name_chars);
  if (copy_len > 0U) {
    std::memcpy(raw.content_data.file_name, info.file_name.data(), copy_len);
  }
  raw.title_id = (info.title_id != 0U) ? info.title_id : fallback_title_id;
  raw.xuid = (info.creator_xuid != 0ULL) ? info.creator_xuid : fallback_xuid;
  memory.CopyToGuest(dst_addr, &raw, sizeof(raw));
}

void WriteGuestDeviceData(memory::Memory& memory, std::uint32_t dst_addr,
                          const StorageDeviceInfo& info) {
  GuestXDeviceData raw{};
  raw.device_id = info.device_id;
  raw.device_type = info.device_type;
  raw.total_bytes = info.total_bytes;
  raw.free_bytes = info.free_bytes;
  (void)detail::EncodeUtf16BeBuffer(raw.friendly_name, content_max_friendly_name_chars,
                                    info.friendly_name);
  memory.CopyToGuest(dst_addr, &raw, sizeof(raw));
}

[[nodiscard]] std::uint64_t ResolveUserXuid(KernelState& ks, std::uint32_t user_index) {
  const ProfileManager& pm = GetXamState(ks).profile_manager();
  if (user_index == user_index_any) {
    for (std::uint32_t i = 0U; i < max_user_slots; ++i) {
      if (const auto prof = pm.GetProfile(i); prof.has_value()) {
        return prof->xuid;
      }
    }
    return default_offline_xuid_base;
  }
  if (const auto prof = pm.GetProfile(user_index); prof.has_value()) {
    return prof->xuid;
  }
  return 0ULL;
}

class XContentEnumerator final : public detail::XEnumerator {
 public:
  XContentEnumerator(KernelState* ks, std::vector<ContentPackageInfo> items,
                     std::uint32_t max_items)
      : XEnumerator(ks, Kind::kContent, std::max(1U, max_items),
                    static_cast<std::uint32_t>(sizeof(GuestXContentData))),
        items_(std::move(items)) {}

  std::uint32_t WriteNextBatch(memory::Memory& memory, std::uint32_t buffer_ptr,
                               std::uint32_t buffer_size, std::uint32_t* out_count) override {
    std::scoped_lock lock(enum_mutex_);
    if (out_count != nullptr) {
      *out_count = 0U;
    }
    if (cursor_ >= items_.size()) {
      return x_error_no_more_files;
    }
    if (buffer_ptr == 0U || buffer_size < sizeof(GuestXContentData)) {
      return x_error_insufficient_buffer;
    }

    const std::size_t remaining = items_.size() - cursor_;
    const std::size_t max_by_buf = buffer_size / sizeof(GuestXContentData);
    const std::size_t count =
        std::min({remaining, static_cast<std::size_t>(items_per_enumerate_), max_by_buf});
    if (count == 0U) {
      return x_error_insufficient_buffer;
    }

    for (std::size_t i = 0U; i < count; ++i) {
      const std::uint32_t dst =
          buffer_ptr + static_cast<std::uint32_t>(i * sizeof(GuestXContentData));
      WriteGuestContentData(memory, dst, items_[cursor_ + i]);
    }
    cursor_ += count;
    if (out_count != nullptr) {
      *out_count = static_cast<std::uint32_t>(count);
    }
    return x_error_success;
  }

 private:
  std::vector<ContentPackageInfo> items_;
};

class XContentAggregateEnumerator final : public detail::XEnumerator {
 public:
  XContentAggregateEnumerator(KernelState* ks, std::vector<ContentPackageInfo> items,
                              std::uint32_t fallback_title_id, std::uint64_t fallback_xuid)
      : XEnumerator(ks, Kind::kContent, 1U,
                    static_cast<std::uint32_t>(sizeof(GuestXContentAggregateData)), 0x20U),
        items_(std::move(items)),
        fallback_title_id_(fallback_title_id),
        fallback_xuid_(fallback_xuid) {}

  std::uint32_t WriteNextBatch(memory::Memory& memory, std::uint32_t buffer_ptr,
                               std::uint32_t buffer_size, std::uint32_t* out_count) override {
    std::scoped_lock lock(enum_mutex_);
    if (out_count != nullptr) {
      *out_count = 0U;
    }
    if (cursor_ >= items_.size()) {
      return x_error_no_more_files;
    }
    if (buffer_ptr == 0U || buffer_size < sizeof(GuestXContentAggregateData)) {
      return x_error_insufficient_buffer;
    }

    const std::size_t remaining = items_.size() - cursor_;
    const std::size_t max_by_buf = buffer_size / sizeof(GuestXContentAggregateData);
    const std::size_t count =
        std::min({remaining, static_cast<std::size_t>(items_per_enumerate_), max_by_buf});
    if (count == 0U) {
      return x_error_insufficient_buffer;
    }

    for (std::size_t i = 0U; i < count; ++i) {
      const std::uint32_t dst =
          buffer_ptr + static_cast<std::uint32_t>(i * sizeof(GuestXContentAggregateData));
      WriteGuestContentAggregateData(memory, dst, items_[cursor_ + i], fallback_title_id_,
                                     fallback_xuid_);
    }
    cursor_ += count;
    if (out_count != nullptr) {
      *out_count = static_cast<std::uint32_t>(count);
    }
    return x_error_success;
  }

  // Retail XDK `XContentAggregateEnumerate` sends `XMsgInProcessCall(0xFE, 0x0002000E)` with a
  // `0x200`-byte scratch buffer and reads `XCONTENT_DATA` (`0x134` B) at `+0x00` and `title_id` at
  // `+0x140` (`lwz r3, 0x1C0(r1)` relative to `r1 + 0x80`).
  std::uint32_t WriteNextAggregateMessage(memory::Memory& memory, std::uint32_t buffer_ptr,
                                          std::uint32_t buffer_size,
                                          std::uint32_t* out_count) override {
    std::scoped_lock lock(enum_mutex_);
    if (out_count != nullptr) {
      *out_count = 0U;
    }
    if (cursor_ >= items_.size()) {
      return 0x80070012U;  // HRESULT_FROM_WIN32(ERROR_NO_MORE_FILES)
    }
    if (buffer_ptr == 0U || buffer_size < 0x144U) {
      return 0x8007007AU;  // HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER)
    }
    const ContentPackageInfo& item = items_[cursor_++];
    memory.ZeroGuest(buffer_ptr, std::min<std::uint32_t>(buffer_size, 0x200U));
    WriteGuestContentData(memory, buffer_ptr, item);
    const std::uint64_t xuid = (item.creator_xuid != 0ULL) ? item.creator_xuid : fallback_xuid_;
    const std::uint32_t tid = (item.title_id != 0U) ? item.title_id : fallback_title_id_;
    memory.Write<std::uint64_t>(buffer_ptr + 0x138U, xuid);
    memory.Write<std::uint32_t>(buffer_ptr + 0x140U, tid);
    if (out_count != nullptr) {
      *out_count = 1U;
    }
    return x_error_success;
  }

 private:
  std::vector<ContentPackageInfo> items_;
  std::uint32_t fallback_title_id_ = 0U;
  std::uint64_t fallback_xuid_ = 0ULL;
};

class XDeviceEnumerator final : public detail::XEnumerator {
 public:
  XDeviceEnumerator(KernelState* ks, std::vector<StorageDeviceInfo> devices,
                    std::uint32_t max_items)
      : XEnumerator(ks, Kind::kDevice, std::max(1U, max_items),
                    static_cast<std::uint32_t>(sizeof(GuestXDeviceData))),
        devices_(std::move(devices)) {}

  std::uint32_t WriteNextBatch(memory::Memory& memory, std::uint32_t buffer_ptr,
                               std::uint32_t buffer_size, std::uint32_t* out_count) override {
    std::scoped_lock lock(enum_mutex_);
    if (out_count != nullptr) {
      *out_count = 0U;
    }
    if (cursor_ >= devices_.size()) {
      return x_error_no_more_files;
    }
    if (buffer_ptr == 0U || buffer_size < sizeof(GuestXDeviceData)) {
      return x_error_insufficient_buffer;
    }
    const std::size_t remaining = devices_.size() - cursor_;
    const std::size_t max_by_buf = buffer_size / sizeof(GuestXDeviceData);
    const std::size_t count =
        std::min({remaining, static_cast<std::size_t>(items_per_enumerate_), max_by_buf});
    for (std::size_t i = 0U; i < count; ++i) {
      const std::uint32_t dst =
          buffer_ptr + static_cast<std::uint32_t>(i * sizeof(GuestXDeviceData));
      WriteGuestDeviceData(memory, dst, devices_[cursor_ + i]);
    }
    cursor_ += count;
    if (out_count != nullptr) {
      *out_count = static_cast<std::uint32_t>(count);
    }
    return x_error_success;
  }

 private:
  std::vector<StorageDeviceInfo> devices_;
};

void HandleContentCreateCommon(KernelState& ks, cpu::ppc::PPCContext& ctx, std::uint32_t user_index,
                               std::uint32_t root_name_ptr, std::uint32_t content_data_ptr,
                               std::uint32_t flags, std::uint32_t disposition_ptr,
                               std::uint32_t license_mask_ptr, std::uint32_t overlapped_ptr) {
  if (overlapped_ptr != 0U &&
      (ks.memory() == nullptr ||
       !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                       /*require_write=*/true))) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  const auto finish = [&](std::uint32_t err, std::uint32_t disp_out) {
    if (overlapped_ptr != 0U) {
      CompleteOverlapped(ks, overlapped_ptr, err, ToOverlappedExtendedError(err),
                         (err == x_error_success) ? disp_out : 0U);
      ReturnU32(ctx, x_error_io_pending);
    } else {
      ReturnU32(ctx, err);
    }
  };

  if (root_name_ptr == 0U || content_data_ptr == 0U || ks.memory() == nullptr ||
      !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), content_data_ptr, sizeof(GuestXContentData),
                                      /*require_write=*/false)) {
    finish(x_error_invalid_parameter, 0U);
    return;
  }

  const std::string root_name = ReadGuestString(*ks.memory(), root_name_ptr, 128U);
  const ContentPackageInfo info = ReadGuestContentData(*ks.memory(), content_data_ptr);
  const std::uint64_t user_xuid = ResolveUserXuid(ks, user_index);

  XamState& xam = GetXamState(ks);
  std::uint32_t disposition = content_disposition_existing;
  const std::uint32_t err = xam.content_manager().CreateContent(
      user_index, user_xuid, ks.title_id(), root_name, info, flags, &disposition);

  XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                  "XamContentCreate(user={}, root='{}', file='{}', dev={}, type=0x{:X}, "
                  "flags=0x{:X}, ov=0x{:08X}) -> err=0x{:X} disp={}",
                  user_index, root_name, info.file_name, info.device_id, info.content_type, flags,
                  overlapped_ptr, err, disposition);

  if (err == x_error_success) {
    if (disposition_ptr != 0U &&
        detail::IsGuestRangeAccessible(*ks.memory(), disposition_ptr, sizeof(std::uint32_t),
                                       /*require_write=*/true)) {
      ks.memory()->Write<std::uint32_t>(disposition_ptr, disposition);
    }
    if (license_mask_ptr != 0U &&
        detail::IsGuestRangeAccessible(*ks.memory(), license_mask_ptr, sizeof(std::uint32_t),
                                       /*require_write=*/true)) {
      ks.memory()->Write<std::uint32_t>(license_mask_ptr, xam.content_manager().license_mask());
    }
  }
  finish(err, disposition);
}

// Ordinal 0x024E (590): XamCreateEnumeratorHandle(user_index, app_id, open_msg, close_msg,
//                                                 extra_size, item_count, flags, out_handle_ptr)
void XamCreateEnumeratorHandle_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t app_id = ArgU32(ctx, 1U);
  const std::uint32_t open_msg = ArgU32(ctx, 2U);
  const std::uint32_t close_msg = ArgU32(ctx, 3U);
  const std::uint32_t extra_size = ArgU32(ctx, 4U);
  const std::uint32_t item_count = std::max(1U, ArgU32(ctx, 5U));
  const std::uint32_t flags = ArgU32(ctx, 6U);
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 7U);

  if (out_handle_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_handle_ptr, sizeof(std::uint32_t),
                                      /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  auto enumerator = MakeObject<detail::XEnumerator>(&ks, detail::XEnumerator::Kind::kGeneric,
                                                    item_count, 0U, extra_size);
  enumerator->SetHeaderMetadata(app_id, open_msg, close_msg, user_index, flags);
  if (extra_size > 0U && enumerator->EnsurePrivateBuffer() == 0U) {
    ReturnU32(ctx, x_error_not_enough_memory);
    return;
  }

  std::uint32_t handle = x_invalid_handle_value;
  if (ks.object_table().AddHandle(enumerator, &handle) != x_status_success) {
    ReturnU32(ctx, x_error_not_enough_memory);
    return;
  }
  enumerator->SetHandle(handle);

  ks.memory()->Write<std::uint32_t>(out_handle_ptr, handle);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x024F (591): XamGetPrivateEnumStructureFromHandle(handle, out_ptr)
void XamGetPrivateEnumStructureFromHandle_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 1U);

  if (out_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_ptr, sizeof(std::uint32_t),
                                      /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  ObjectRef<XObject> obj = ks.object_table().LookupObject(handle);
  auto* enumerator = dynamic_cast<detail::XEnumerator*>(obj.Get());
  if (enumerator == nullptr) {
    ReturnU32(ctx, x_error_invalid_handle);
    return;
  }

  const std::uint32_t priv_ptr = enumerator->EnsurePrivateBuffer();
  if (priv_ptr == 0U) {
    ReturnU32(ctx, x_error_invalid_handle);
    return;
  }
  // Authentic Xbox 360 contract: XamGetPrivateEnumStructureFromHandle retains a pointer reference
  // on the kernel enumerator object, which callers release via `ObDereferenceObject(priv_ptr)`.
  enumerator->RetainPointerReference();
  ks.memory()->Write<std::uint32_t>(out_ptr, priv_ptr);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0250 (592): XamEnumerate(handle, flags, buffer_ptr, buffer_size, items_returned_ptr,
//                                    overlapped_ptr)
void XamEnumerate_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t flags = ArgU32(ctx, 1U);
  std::uint32_t buffer_ptr = ArgGuestAddr(ctx, 2U);
  std::uint32_t buffer_size = ArgU32(ctx, 3U);
  const std::uint32_t items_returned_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 5U);

  const auto finish = [&](std::uint32_t err, std::uint32_t items_written) {
    XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                    "XamEnumerate(h=0x{:08X}, flags=0x{:X}, buf=0x{:08X}, sz={}, ov=0x{:08X}) -> "
                    "err=0x{:X} items={}",
                    handle, flags, buffer_ptr, buffer_size, overlapped_ptr, err, items_written);
    if (items_returned_ptr != 0U && ks.memory() != nullptr &&
        detail::IsGuestRangeAccessible(*ks.memory(), items_returned_ptr, sizeof(std::uint32_t),
                                       /*require_write=*/true)) {
      ks.memory()->Write<std::uint32_t>(items_returned_ptr, items_written);
    }
    if (overlapped_ptr != 0U) {
      if (ks.memory() == nullptr ||
          !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                          /*require_write=*/true)) {
        ReturnU32(ctx, x_error_invalid_parameter);
        return;
      }
      CompleteOverlapped(ks, overlapped_ptr, err, ToOverlappedExtendedError(err), items_written);
      ReturnU32(ctx, x_error_io_pending);
    } else {
      ReturnU32(ctx, err);
    }
  };

  if (ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    finish(x_error_invalid_parameter, 0U);
    return;
  }

  ObjectRef<XObject> obj = ks.object_table().LookupObject(handle);
  auto* enumerator = dynamic_cast<detail::XEnumerator*>(obj.Get());
  if (enumerator == nullptr) {
    finish(x_error_invalid_handle, 0U);
    return;
  }

  // Private buffer fallback when guest passes buffer_ptr == 0 on an enumerator with private
  // storage.
  if (buffer_ptr == 0U) {
    const std::uint32_t private_buf = enumerator->EnsurePrivateBuffer();
    if (private_buf != 0U) {
      buffer_ptr = private_buf;
      if (buffer_size == 0U) {
        buffer_size = enumerator->extra_size();
      }
    }
  }
  if (buffer_ptr != 0U && buffer_size > 0U &&
      !detail::IsGuestRangeAccessible(*ks.memory(), buffer_ptr, buffer_size,
                                      /*require_write=*/true)) {
    finish(x_error_invalid_parameter, 0U);
    return;
  }

  std::uint32_t count = 0U;
  const std::uint32_t err =
      enumerator->WriteNextBatch(*ks.memory(), buffer_ptr, buffer_size, &count);
  finish(err, count);
}

// Ordinal 0x0258 (600): XamContentCreate
void XamContentCreate_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  HandleContentCreateCommon(ks, ctx, ArgU32(ctx, 0U), ArgGuestAddr(ctx, 1U), ArgGuestAddr(ctx, 2U),
                            ArgU32(ctx, 3U), ArgGuestAddr(ctx, 4U), ArgGuestAddr(ctx, 5U),
                            ArgGuestAddr(ctx, 6U));
}

// Ordinal 0x0259 (601): XamContentCreateEx (adds cache_size at 6, content_size at 7, overlapped at
// 8)
void XamContentCreateEx_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t overlapped_ptr =
      (ks.memory() != nullptr) ? ArgU32(*ks.memory(), ctx, 8U) : ArgGuestAddr(ctx, 8U);
  HandleContentCreateCommon(ks, ctx, ArgU32(ctx, 0U), ArgGuestAddr(ctx, 1U), ArgGuestAddr(ctx, 2U),
                            ArgU32(ctx, 3U), ArgGuestAddr(ctx, 4U), ArgGuestAddr(ctx, 5U),
                            overlapped_ptr);
}

// Ordinal 0x025A (602): XamContentClose(root_name_ptr, overlapped_ptr)
void XamContentClose_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t root_name_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 1U);

  if (overlapped_ptr != 0U &&
      (ks.memory() == nullptr ||
       !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                       /*require_write=*/true))) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  std::uint32_t err = x_error_invalid_parameter;
  std::string root_name;
  if (root_name_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    root_name = ReadGuestString(*ks.memory(), root_name_ptr, 128U);
    err = GetXamState(ks).content_manager().CloseContent(root_name);
  }
  XELLO_LOG_DEBUG(base::LogCategory::kKernel, "XamContentClose(root='{}', ov=0x{:08X}) -> 0x{:X}",
                  root_name, overlapped_ptr, err);
  if (overlapped_ptr != 0U) {
    CompleteOverlapped(ks, overlapped_ptr, err, ToOverlappedExtendedError(err), 0U);
    ReturnU32(ctx, x_error_io_pending);
    return;
  }
  ReturnU32(ctx, err);
}

// Ordinal 0x025B (603): XamContentDelete(user_index, content_data_ptr, overlapped_ptr)
void XamContentDelete_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t content_data_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 2U);

  if (overlapped_ptr != 0U &&
      (ks.memory() == nullptr ||
       !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                       /*require_write=*/true))) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  std::uint32_t err = x_error_invalid_parameter;
  if (content_data_ptr != 0U && ks.memory() != nullptr &&
      detail::IsGuestRangeAccessible(*ks.memory(), content_data_ptr, sizeof(GuestXContentData),
                                     /*require_write=*/false)) {
    const ContentPackageInfo info = ReadGuestContentData(*ks.memory(), content_data_ptr);
    const std::uint64_t xuid = ResolveUserXuid(ks, user_index);
    err = GetXamState(ks).content_manager().DeleteContent(xuid, ks.title_id(), info);
  }
  if (overlapped_ptr != 0U) {
    CompleteOverlapped(ks, overlapped_ptr, err, ToOverlappedExtendedError(err), 0U);
    ReturnU32(ctx, x_error_io_pending);
    return;
  }
  ReturnU32(ctx, err);
}

// Ordinal 0x025C (604): XamContentCreateEnumerator(user_index, device_id, content_type,
//                                                  content_flags, max_items, out_buf_size_ptr,
//                                                  out_handle_ptr)
void XamContentCreateEnumerator_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t device_id = ArgU32(ctx, 1U);
  const std::uint32_t content_type = ArgU32(ctx, 2U);
  const std::uint32_t content_flags = ArgU32(ctx, 3U);
  const bool include_common = (content_flags & content_flag_enum_exclude_common) == 0U;
  const std::uint32_t max_items = std::max(1U, ArgU32(ctx, 4U));
  const std::uint32_t out_buf_size_ptr = ArgGuestAddr(ctx, 5U);
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 6U);

  if (out_handle_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_handle_ptr, sizeof(std::uint32_t),
                                      /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }
  if (out_buf_size_ptr != 0U &&
      !detail::IsGuestRangeAccessible(*ks.memory(), out_buf_size_ptr, sizeof(std::uint32_t),
                                      /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  const std::uint64_t xuid = ResolveUserXuid(ks, user_index);
  std::vector<ContentPackageInfo> items = GetXamState(ks).content_manager().ListContent(
      xuid, ks.title_id(), content_type, device_id, include_common);
  const std::size_t item_count = items.size();

  auto enumerator = MakeObject<XContentEnumerator>(&ks, std::move(items), max_items);
  enumerator->SetHeaderMetadata(detail::xam_app_id_xam, detail::xam_msg_content_enumerate,
                                detail::xam_msg_content_close, user_index, content_flags);
  std::uint32_t handle = x_invalid_handle_value;
  if (ks.object_table().AddHandle(enumerator, &handle) != x_status_success) {
    ReturnU32(ctx, x_error_not_enough_memory);
    return;
  }
  enumerator->SetHandle(handle);

  if (out_buf_size_ptr != 0U) {
    ks.memory()->Write<std::uint32_t>(
        out_buf_size_ptr, max_items * static_cast<std::uint32_t>(sizeof(GuestXContentData)));
  }
  ks.memory()->Write<std::uint32_t>(out_handle_ptr, handle);
  XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                  "XamContentCreateEnumerator(user={}, dev={}, type=0x{:X}, flags=0x{:X}, max={}) "
                  "-> handle=0x{:08X} items={}",
                  user_index, device_id, content_type, content_flags, max_items, handle,
                  item_count);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x025D (605): XamContentCreateDeviceEnumerator(content_type, content_flags, max_items,
//                                                        out_buf_size_ptr, out_handle_ptr)
void XamContentCreateDeviceEnumerator_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t content_flags = ArgU32(ctx, 1U);
  const std::uint32_t max_items = std::max(1U, ArgU32(ctx, 2U));
  const std::uint32_t out_buf_size_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 4U);

  if (out_handle_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_handle_ptr, sizeof(std::uint32_t),
                                      /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }
  if (out_buf_size_ptr != 0U &&
      !detail::IsGuestRangeAccessible(*ks.memory(), out_buf_size_ptr, sizeof(std::uint32_t),
                                      /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  std::vector<StorageDeviceInfo> devices;
  if (const auto hdd = GetXamState(ks).content_manager().GetDeviceInfo(storage_device_id_hdd);
      hdd.has_value()) {
    devices.push_back(*hdd);
  }

  auto enumerator = MakeObject<XDeviceEnumerator>(&ks, std::move(devices), max_items);
  enumerator->SetHeaderMetadata(detail::xam_app_id_xam, detail::xam_msg_device_enumerate,
                                detail::xam_msg_device_close, 0U, content_flags);
  std::uint32_t handle = x_invalid_handle_value;
  if (ks.object_table().AddHandle(enumerator, &handle) != x_status_success) {
    ReturnU32(ctx, x_error_not_enough_memory);
    return;
  }
  enumerator->SetHandle(handle);

  if (out_buf_size_ptr != 0U) {
    ks.memory()->Write<std::uint32_t>(
        out_buf_size_ptr, max_items * static_cast<std::uint32_t>(sizeof(GuestXDeviceData)));
  }
  ks.memory()->Write<std::uint32_t>(out_handle_ptr, handle);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x025E (606): XamContentGetDeviceData(device_id, out_device_data_ptr)
void XamContentGetDeviceData_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t device_id = ArgU32(ctx, 0U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 1U);

  if (out_ptr == 0U || ks.memory() == nullptr ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_ptr, sizeof(GuestXDeviceData),
                                      /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }
  const auto info = GetXamState(ks).content_manager().GetDeviceInfo(device_id);
  if (!info.has_value()) {
    ReturnU32(ctx, x_error_device_not_connected);
    return;
  }
  WriteGuestDeviceData(*ks.memory(), out_ptr, *info);
  XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                  "XamContentGetDeviceData(dev={}, out=0x{:08X}) -> OK (free={} B)", device_id,
                  out_ptr, info->free_bytes);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x025F (607): XamContentGetDeviceName(device_id, out_name_ptr, name_chars)
void XamContentGetDeviceName_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t device_id = ArgU32(ctx, 0U);
  const std::uint32_t out_name_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t name_chars = ArgU32(ctx, 2U);

  if (out_name_ptr == 0U || name_chars == 0U || ks.memory() == nullptr ||
      !ks.memory()->IsInitialized()) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }
  const auto info = GetXamState(ks).content_manager().GetDeviceInfo(device_id);
  if (!info.has_value()) {
    ReturnU32(ctx, x_error_device_not_connected);
    return;
  }
  if (name_chars < info->friendly_name.size() + 1U) {
    ReturnU32(ctx, x_error_insufficient_buffer);
    return;
  }
  (void)detail::WriteGuestUtf16BeString(*ks.memory(), out_name_ptr, info->friendly_name,
                                        name_chars);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0260 (608): XamContentSetThumbnail(user_index, content_data_ptr, thumb_ptr,
//                                              thumb_bytes, overlapped_ptr)
void XamContentSetThumbnail_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t content_data_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t thumb_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t thumb_bytes = ArgU32(ctx, 3U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 4U);

  if (overlapped_ptr != 0U &&
      (ks.memory() == nullptr ||
       !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                       /*require_write=*/true))) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  std::uint32_t err = x_error_invalid_parameter;
  const bool thumb_valid =
      (thumb_bytes == 0U) || (thumb_ptr != 0U && ks.memory() != nullptr &&
                              detail::IsGuestRangeAccessible(*ks.memory(), thumb_ptr, thumb_bytes,
                                                             /*require_write=*/false));
  if (content_data_ptr != 0U && thumb_bytes <= (256U * 1024U) && thumb_valid &&
      ks.memory() != nullptr &&
      detail::IsGuestRangeAccessible(*ks.memory(), content_data_ptr, sizeof(GuestXContentData),
                                     /*require_write=*/false)) {
    const ContentPackageInfo info = ReadGuestContentData(*ks.memory(), content_data_ptr);
    const std::uint64_t xuid = ResolveUserXuid(ks, user_index);
    std::vector<std::uint8_t> bytes(thumb_bytes);
    if (thumb_bytes > 0U) {
      ks.memory()->CopyFromGuest(bytes.data(), thumb_ptr, thumb_bytes);
    }
    err = GetXamState(ks).content_manager().SetThumbnail(xuid, ks.title_id(), info, bytes);
  }
  if (overlapped_ptr != 0U) {
    CompleteOverlapped(ks, overlapped_ptr, err, ToOverlappedExtendedError(err),
                       (err == x_error_success) ? thumb_bytes : 0U);
    ReturnU32(ctx, x_error_io_pending);
    return;
  }
  ReturnU32(ctx, err);
}

// Ordinal 0x0261 (609): XamContentGetThumbnail(user_index, content_data_ptr, out_thumb_ptr,
//                                              inout_thumb_bytes_ptr, overlapped_ptr)
void XamContentGetThumbnail_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t content_data_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_thumb_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t inout_size_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 4U);

  if (overlapped_ptr != 0U &&
      (ks.memory() == nullptr ||
       !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                       /*require_write=*/true))) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  std::uint32_t err = x_error_invalid_parameter;
  std::uint32_t transferred = 0U;
  if (content_data_ptr != 0U && inout_size_ptr != 0U && ks.memory() != nullptr &&
      detail::IsGuestRangeAccessible(*ks.memory(), content_data_ptr, sizeof(GuestXContentData),
                                     /*require_write=*/false) &&
      detail::IsGuestRangeAccessible(*ks.memory(), inout_size_ptr, sizeof(std::uint32_t),
                                     /*require_write=*/true)) {
    const auto cap = ks.memory()->Read<std::uint32_t>(inout_size_ptr);
    const ContentPackageInfo info = ReadGuestContentData(*ks.memory(), content_data_ptr);
    const std::uint64_t xuid = ResolveUserXuid(ks, user_index);
    std::vector<std::uint8_t> thumb;
    err = GetXamState(ks).content_manager().GetThumbnail(xuid, ks.title_id(), info, &thumb);
    if (err == x_error_success) {
      const auto actual_size = static_cast<std::uint32_t>(thumb.size());
      ks.memory()->Write<std::uint32_t>(inout_size_ptr, actual_size);
      transferred = actual_size;
      if (out_thumb_ptr != 0U) {
        if (cap < actual_size) {
          err = x_error_insufficient_buffer;
        } else if (actual_size > 0U) {
          if (!detail::IsGuestRangeAccessible(*ks.memory(), out_thumb_ptr, actual_size,
                                              /*require_write=*/true)) {
            err = x_error_invalid_parameter;
            transferred = 0U;
          } else {
            ks.memory()->CopyToGuest(out_thumb_ptr, thumb.data(), actual_size);
          }
        }
      }
    } else {
      ks.memory()->Write<std::uint32_t>(inout_size_ptr, 0U);
    }
  }
  if (overlapped_ptr != 0U) {
    CompleteOverlapped(ks, overlapped_ptr, err, ToOverlappedExtendedError(err), transferred);
    ReturnU32(ctx, x_error_io_pending);
    return;
  }
  ReturnU32(ctx, err);
}

// Ordinal 0x0262 (610): XamContentGetCreator(user_index, content_data_ptr, out_is_creator_ptr,
//                                            out_creator_xuid_ptr, overlapped_ptr)
void XamContentGetCreator_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t content_data_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_is_creator_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t out_creator_xuid_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 4U);

  if (overlapped_ptr != 0U &&
      (ks.memory() == nullptr ||
       !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                       /*require_write=*/true))) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  std::uint32_t err = x_error_invalid_parameter;
  if (content_data_ptr != 0U && ks.memory() != nullptr &&
      detail::IsGuestRangeAccessible(*ks.memory(), content_data_ptr, sizeof(GuestXContentData),
                                     /*require_write=*/false)) {
    const ContentPackageInfo info = ReadGuestContentData(*ks.memory(), content_data_ptr);
    const std::uint64_t xuid = ResolveUserXuid(ks, user_index);
    bool is_creator = false;
    std::uint64_t creator_xuid = 0ULL;
    err = GetXamState(ks).content_manager().GetCreator(xuid, ks.title_id(), info, &is_creator,
                                                       &creator_xuid);
    if (err == x_error_success) {
      if (out_is_creator_ptr != 0U) {
        if (detail::IsGuestRangeAccessible(*ks.memory(), out_is_creator_ptr, sizeof(std::uint32_t),
                                           /*require_write=*/true)) {
          ks.memory()->Write<std::uint32_t>(out_is_creator_ptr, is_creator ? 1U : 0U);
        } else {
          err = x_error_invalid_parameter;
        }
      }
      if (err == x_error_success && out_creator_xuid_ptr != 0U) {
        if (detail::IsGuestRangeAccessible(*ks.memory(), out_creator_xuid_ptr,
                                           sizeof(std::uint64_t), /*require_write=*/true)) {
          ks.memory()->Write<std::uint64_t>(out_creator_xuid_ptr, creator_xuid);
        } else {
          err = x_error_invalid_parameter;
        }
      }
    }
  }
  if (overlapped_ptr != 0U) {
    CompleteOverlapped(ks, overlapped_ptr, err, ToOverlappedExtendedError(err), 0U);
    ReturnU32(ctx, x_error_io_pending);
    return;
  }
  ReturnU32(ctx, err);
}

// Ordinal 0x0265 (613): XamContentGetDeviceState(device_id, overlapped_ptr)
void XamContentGetDeviceState_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t device_id = ArgU32(ctx, 0U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 1U);

  const bool connected = GetXamState(ks).content_manager().GetDeviceInfo(device_id).has_value();
  const std::uint32_t err = connected ? x_error_success : x_error_device_not_connected;
  XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                  "XamContentGetDeviceState(dev={}, ov=0x{:08X}) -> 0x{:X}", device_id,
                  overlapped_ptr, err);
  if (overlapped_ptr != 0U) {
    if (ks.memory() == nullptr ||
        !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                        /*require_write=*/true)) {
      ReturnU32(ctx, x_error_invalid_parameter);
      return;
    }
    CompleteOverlapped(ks, overlapped_ptr, err, ToOverlappedExtendedError(err), 0U);
    ReturnU32(ctx, x_error_io_pending);
    return;
  }
  ReturnU32(ctx, err);
}

// Ordinal 0x0266 (614): XamContentGetLicenseMask(out_mask_ptr, overlapped_ptr)
void XamContentGetLicenseMask_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t out_mask_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 1U);

  if (out_mask_ptr == 0U || ks.memory() == nullptr ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_mask_ptr, sizeof(std::uint32_t),
                                      /*require_write=*/true)) {
    if (overlapped_ptr != 0U && ks.memory() != nullptr &&
        detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                       /*require_write=*/true)) {
      CompleteOverlapped(ks, overlapped_ptr, x_error_invalid_parameter,
                         ToOverlappedExtendedError(x_error_invalid_parameter));
      ReturnU32(ctx, x_error_io_pending);
    } else {
      ReturnU32(ctx, x_error_invalid_parameter);
    }
    return;
  }

  ks.memory()->Write<std::uint32_t>(out_mask_ptr, GetXamState(ks).content_manager().license_mask());
  if (overlapped_ptr != 0U) {
    if (!detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                        /*require_write=*/true)) {
      ReturnU32(ctx, x_error_invalid_parameter);
      return;
    }
    CompleteOverlapped(ks, overlapped_ptr, x_error_success, 0U, 0U);
    ReturnU32(ctx, x_error_io_pending);
    return;
  }
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0267 (615): XamContentFlush(root_name_ptr, overlapped_ptr)
void XamContentFlush_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t root_name_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 1U);

  if (overlapped_ptr != 0U &&
      (ks.memory() == nullptr ||
       !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                       /*require_write=*/true))) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  std::uint32_t err = x_error_invalid_parameter;
  std::string root_name;
  if (root_name_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    root_name = ReadGuestString(*ks.memory(), root_name_ptr, 128U);
    err = GetXamState(ks).content_manager().FlushContent(root_name);
  }
  XELLO_LOG_DEBUG(base::LogCategory::kKernel, "XamContentFlush(root='{}', ov=0x{:08X}) -> 0x{:X}",
                  root_name, overlapped_ptr, err);
  if (overlapped_ptr != 0U) {
    CompleteOverlapped(ks, overlapped_ptr, err, ToOverlappedExtendedError(err), 0U);
    ReturnU32(ctx, x_error_io_pending);
    return;
  }
  ReturnU32(ctx, err);
}

// Ordinal 0x0269 (617): XamContentOpenFile(user_index, root_name_ptr, file_path_ptr, flags,
//                                          disposition_ptr, license_mask_ptr, overlapped_ptr)
void XamContentOpenFile_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t root_name_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t file_path_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t flags = ArgU32(ctx, 3U);
  const std::uint32_t disposition_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t license_mask_ptr = ArgGuestAddr(ctx, 5U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 6U);

  if (overlapped_ptr != 0U &&
      (ks.memory() == nullptr ||
       !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                       /*require_write=*/true))) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  const auto finish = [&](std::uint32_t err, std::uint32_t disp_out) {
    if (overlapped_ptr != 0U) {
      CompleteOverlapped(ks, overlapped_ptr, err, ToOverlappedExtendedError(err),
                         (err == x_error_success) ? disp_out : 0U);
      ReturnU32(ctx, x_error_io_pending);
    } else {
      ReturnU32(ctx, err);
    }
  };

  if (root_name_ptr == 0U || file_path_ptr == 0U || ks.memory() == nullptr ||
      !ks.memory()->IsInitialized()) {
    finish(x_error_invalid_parameter, 0U);
    return;
  }

  const std::string root_name = ReadGuestString(*ks.memory(), root_name_ptr, 128U);
  const std::string file_path = ReadGuestString(*ks.memory(), file_path_ptr, 512U);
  if (root_name.empty() || file_path.empty()) {
    finish(x_error_invalid_parameter, 0U);
    return;
  }

  XamState& xam = GetXamState(ks);
  std::uint32_t disposition = content_disposition_existing;
  const std::uint32_t err =
      xam.content_manager().OpenContentFile(user_index, root_name, file_path, flags, &disposition);

  XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                  "XamContentOpenFile(user={}, root='{}', path='{}', flags=0x{:X}, ov=0x{:08X}) "
                  "-> err=0x{:X}",
                  user_index, root_name, file_path, flags, overlapped_ptr, err);

  if (err == x_error_success) {
    if (disposition_ptr != 0U &&
        detail::IsGuestRangeAccessible(*ks.memory(), disposition_ptr, sizeof(std::uint32_t),
                                       /*require_write=*/true)) {
      ks.memory()->Write<std::uint32_t>(disposition_ptr, disposition);
    }
    if (license_mask_ptr != 0U &&
        detail::IsGuestRangeAccessible(*ks.memory(), license_mask_ptr, sizeof(std::uint32_t),
                                       /*require_write=*/true)) {
      ks.memory()->Write<std::uint32_t>(license_mask_ptr, xam.content_manager().license_mask());
    }
  }
  finish(err, disposition);
}

// Ordinal 0x0257 (599): XamContentLaunchImageFromFileInternal(image_location_ptr, xex_name_ptr)
void XamContentLaunchImageFromFileInternal_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t image_location_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t second_arg = ArgGuestAddr(ctx, 1U);

  if (image_location_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  const std::string image_location = ReadGuestString(*ks.memory(), image_location_ptr, 512U);
  if (image_location.empty()) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  std::string xex_name;
  std::uint32_t flags = 0U;
  if (second_arg != 0U) {
    if (ks.memory()->QueryProtect(second_arg) != memory::PageAccess::kNoAccess) {
      xex_name = ReadGuestString(*ks.memory(), second_arg, 256U);
    } else {
      flags = second_arg;
    }
  }
  if (xex_name.empty()) {
    xex_name = "default.xex";
  }

  if (ks.vfs() == nullptr || ks.vfs()->ResolvePath(image_location) == nullptr) {
    XELLO_LOG_WARN(base::LogCategory::kKernel,
                   "XamContentLaunchImageFromFileInternal('{}', '{}', flags=0x{:X}): not found",
                   image_location, xex_name, flags);
    ReturnU32(ctx, x_error_file_not_found);
    return;
  }

  LaunchTitleRequest req{};
  req.mount_path = image_location;
  req.target_path = xex_name;
  req.flags = flags;
  req.is_content_package = true;
  req.requested = true;
  XELLO_LOG_INFO(base::LogCategory::kKernel,
                 "XamContentLaunchImageFromFileInternal('{}', '{}', flags=0x{:X})", req.mount_path,
                 req.target_path, req.flags);
  GetXamState(ks).RecordLaunchTitleRequest(std::move(req));
  ks.RequestTitleTermination(0U);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0271 (625): XamContentCreateInternal(root_name_ptr, content_data_ptr, flags,
//                                                disposition_ptr, license_mask_ptr, cache_size,
//                                                content_size, overlapped_ptr)
void XamContentCreateInternal_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t root_name_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t content_data_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t flags = ArgU32(ctx, 2U);
  const std::uint32_t disposition_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t license_mask_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 7U);

  if (overlapped_ptr != 0U &&
      (ks.memory() == nullptr ||
       !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                       /*require_write=*/true))) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  const auto finish = [&](std::uint32_t err, std::uint32_t disp_out) {
    if (overlapped_ptr != 0U) {
      CompleteOverlapped(ks, overlapped_ptr, err, ToOverlappedExtendedError(err),
                         (err == x_error_success) ? disp_out : 0U);
      ReturnU32(ctx, x_error_io_pending);
    } else {
      ReturnU32(ctx, err);
    }
  };

  if (root_name_ptr == 0U || content_data_ptr == 0U || ks.memory() == nullptr ||
      !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), content_data_ptr, sizeof(GuestXContentData),
                                      /*require_write=*/false)) {
    finish(x_error_invalid_parameter, 0U);
    return;
  }

  const std::string root_name = ReadGuestString(*ks.memory(), root_name_ptr, 128U);
  ContentPackageInfo info = ReadGuestContentData(*ks.memory(), content_data_ptr);

  XamState& xam = GetXamState(ks);
  std::uint32_t eff_title_id = ks.title_id();
  std::uint64_t eff_xuid = 0ULL;
  std::uint32_t user_index = user_index_any;
  bool used_aggregate_title = false;
  if (detail::IsGuestRangeAccessible(*ks.memory(), content_data_ptr,
                                     sizeof(GuestXContentAggregateData),
                                     /*require_write=*/false)) {
    const auto agg_title = ks.memory()->Read<std::uint32_t>(
        content_data_ptr +
        static_cast<std::uint32_t>(offsetof(GuestXContentAggregateData, title_id)));
    const auto agg_xuid = ks.memory()->Read<std::uint64_t>(
        content_data_ptr + static_cast<std::uint32_t>(offsetof(GuestXContentAggregateData, xuid)));
    const std::optional<std::uint32_t> matched_user =
        (agg_xuid != 0ULL) ? xam.profile_manager().FindUserIndexByXuid(agg_xuid) : std::nullopt;
    const bool xuid_looks_valid =
        (agg_xuid == 0ULL || agg_xuid == 0xFFFFFFFFFFFFFFFFULL || matched_user.has_value());
    const bool matches_dlc = (agg_title != 0U) && xam.content_manager().HasDiscoveredDlcPackage(
                                                      agg_title, info.content_type, info.file_name);
    if (agg_title != 0U &&
        (ks.title_id() == 0U || agg_title == ks.title_id() || matches_dlc || xuid_looks_valid)) {
      eff_title_id = agg_title;
      used_aggregate_title = (agg_title != ks.title_id());
      if (matched_user.has_value()) {
        user_index = *matched_user;
        eff_xuid = agg_xuid;
      } else if (agg_xuid != 0ULL && agg_xuid != 0xFFFFFFFFFFFFFFFFULL) {
        eff_xuid = agg_xuid;
      }
    }
  } else if (detail::IsGuestRangeAccessible(*ks.memory(), content_data_ptr,
                                            sizeof(GuestXContentData) + sizeof(std::uint32_t),
                                            /*require_write=*/false)) {
    const auto agg_title = ks.memory()->Read<std::uint32_t>(
        content_data_ptr +
        static_cast<std::uint32_t>(offsetof(GuestXContentAggregateData, title_id)));
    if (agg_title != 0U && (ks.title_id() == 0U || agg_title == ks.title_id() ||
                            xam.content_manager().HasDiscoveredDlcPackage(
                                agg_title, info.content_type, info.file_name))) {
      eff_title_id = agg_title;
      used_aggregate_title = (agg_title != ks.title_id());
    }
  }
  if (eff_xuid == 0ULL) {
    eff_xuid = ResolveUserXuid(ks, user_index_any);
  }
  info.title_id = eff_title_id;

  std::uint32_t disposition = content_disposition_existing;
  std::uint32_t err = xam.content_manager().CreateContent(user_index, eff_xuid, eff_title_id,
                                                          root_name, info, flags, &disposition);
  if ((err == x_error_file_not_found || err == x_error_path_not_found) && used_aggregate_title &&
      ks.title_id() != 0U) {
    // Caller passed a 308-byte GuestXContentData whose trailing stack bytes did not match a real
    // cross-title package; fall back cleanly to the active title ID.
    eff_title_id = ks.title_id();
    info.title_id = eff_title_id;
    user_index = user_index_any;
    eff_xuid = ResolveUserXuid(ks, user_index_any);
    err = xam.content_manager().CreateContent(user_index, eff_xuid, eff_title_id, root_name, info,
                                              flags, &disposition);
  }

  XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                  "XamContentCreateInternal(user={}, tid=0x{:08X}, root='{}', file='{}', dev={}, "
                  "type=0x{:X}, flags=0x{:X}, ov=0x{:08X}) -> err=0x{:X} disp={}",
                  user_index, eff_title_id, root_name, info.file_name, info.device_id,
                  info.content_type, flags, overlapped_ptr, err, disposition);

  if (err == x_error_success) {
    if (disposition_ptr != 0U &&
        detail::IsGuestRangeAccessible(*ks.memory(), disposition_ptr, sizeof(std::uint32_t),
                                       /*require_write=*/true)) {
      ks.memory()->Write<std::uint32_t>(disposition_ptr, disposition);
    }
    if (license_mask_ptr != 0U &&
        detail::IsGuestRangeAccessible(*ks.memory(), license_mask_ptr, sizeof(std::uint32_t),
                                       /*require_write=*/true)) {
      ks.memory()->Write<std::uint32_t>(license_mask_ptr, xam.content_manager().license_mask());
    }
  }
  finish(err, disposition);
}

// Ordinal 0x0279 (633): XamContentAggregateCreateEnumerator(xuid, device_id, content_type,
//                                                           target_title_id, out_handle_ptr)
void XamContentAggregateCreateEnumerator_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint64_t xuid = ArgU64(ctx, 0U);
  const std::uint32_t device_id = ArgU32(ctx, 1U);
  const std::uint32_t content_type = ArgU32(ctx, 2U);
  const std::uint32_t target_title_id = ArgU32(ctx, 3U);
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 4U);

  if (out_handle_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_handle_ptr, sizeof(std::uint32_t),
                                      /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  const bool is_any_xuid = (xuid == 0ULL || xuid == 0xFFFFFFFFULL || xuid == 0xFFFFFFFFFFFFFFFFULL);
  const std::uint32_t eff_title_id =
      (target_title_id == 0xFFFFFFFFU)
          ? 0U
          : ((target_title_id != 0U) ? target_title_id : ks.title_id());
  const std::uint64_t eff_xuid = is_any_xuid ? ResolveUserXuid(ks, user_index_any) : xuid;
  std::uint32_t eff_user_index = 0U;
  if (!is_any_xuid) {
    if (const auto idx = GetXamState(ks).profile_manager().FindUserIndexByXuid(xuid);
        idx.has_value()) {
      eff_user_index = *idx;
    }
  }
  std::vector<ContentPackageInfo> items = GetXamState(ks).content_manager().ListContent(
      eff_xuid, eff_title_id, content_type, device_id, /*include_common=*/true);
  const std::size_t item_count = items.size();

  auto enumerator =
      MakeObject<XContentAggregateEnumerator>(&ks, std::move(items), eff_title_id, eff_xuid);
  enumerator->SetHeaderMetadata(detail::xam_app_id_xam, detail::xam_msg_content_aggregate_enumerate,
                                detail::xam_msg_content_aggregate_close, eff_user_index, 0U);
  std::uint32_t handle = x_invalid_handle_value;
  if (ks.object_table().AddHandle(enumerator, &handle) != x_status_success) {
    ReturnU32(ctx, x_error_not_enough_memory);
    return;
  }
  enumerator->SetHandle(handle);
  if (enumerator->EnsurePrivateBuffer() == 0U) {
    (void)ks.object_table().RemoveHandle(handle);
    ReturnU32(ctx, x_error_not_enough_memory);
    return;
  }

  ks.memory()->Write<std::uint32_t>(out_handle_ptr, handle);
  XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                  "XamContentAggregateCreateEnumerator(xuid=0x{:016X}, dev={}, type=0x{:X}, "
                  "tid=0x{:08X}) -> handle=0x{:08X} items={}",
                  eff_xuid, device_id, content_type, eff_title_id, handle, item_count);
  ReturnU32(ctx, x_error_success);
}

}  // namespace

namespace detail {

std::uint32_t HandleContentAggregateEnumerateMessage(KernelState& ks, std::uint32_t req_ptr) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized() || req_ptr == 0U ||
      !IsGuestRangeAccessible(*mem, req_ptr, 0x1CU, /*require_write=*/false)) {
    return 0x80070057U;  // E_INVALIDARG
  }
  const auto extra_data_ptr = mem->Read<std::uint32_t>(req_ptr + 0x08U);
  const auto out_buf_ptr = mem->Read<std::uint32_t>(req_ptr + 0x0CU);
  const auto out_buf_size = mem->Read<std::uint32_t>(req_ptr + 0x10U);
  const auto out_items_ptr = mem->Read<std::uint32_t>(req_ptr + 0x18U);
  if (extra_data_ptr == 0U || !IsGuestRangeAccessible(*mem, extra_data_ptr, sizeof(std::uint32_t),
                                                      /*require_write=*/false)) {
    return 0x80070006U;  // E_HANDLE
  }
  const auto handle = mem->Read<std::uint32_t>(extra_data_ptr);
  ObjectRef<XObject> obj = ks.object_table().LookupObject(handle);
  auto* enumerator = dynamic_cast<XEnumerator*>(obj.Get());
  if (enumerator == nullptr) {
    return 0x80070006U;  // E_HANDLE
  }
  if (out_buf_ptr == 0U || out_buf_size == 0U ||
      !IsGuestRangeAccessible(*mem, out_buf_ptr, out_buf_size, /*require_write=*/true)) {
    return 0x80070057U;
  }
  std::uint32_t items_written = 0U;
  const std::uint32_t hr =
      enumerator->WriteNextAggregateMessage(*mem, out_buf_ptr, out_buf_size, &items_written);
  if (out_items_ptr != 0U &&
      IsGuestRangeAccessible(*mem, out_items_ptr, sizeof(std::uint32_t), /*require_write=*/true)) {
    mem->Write<std::uint32_t>(out_items_ptr, items_written);
  }
  return hr;
}

}  // namespace detail

std::size_t RegisterXamContentExports(KernelState& ks) {
  constexpr std::string_view lib = "xam.xex";
  detail::RegisterHleOrdinal(ks, lib, 0x024EU, "XamCreateEnumeratorHandle",
                             &XamCreateEnumeratorHandle_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x024FU, "XamGetPrivateEnumStructureFromHandle",
                             &XamGetPrivateEnumStructureFromHandle_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0250U, "XamEnumerate", &XamEnumerate_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0257U, "XamContentLaunchImageFromFileInternal",
                             &XamContentLaunchImageFromFileInternal_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0258U, "XamContentCreate", &XamContentCreate_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0259U, "XamContentCreateEx", &XamContentCreateEx_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x025AU, "XamContentClose", &XamContentClose_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x025BU, "XamContentDelete", &XamContentDelete_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x025CU, "XamContentCreateEnumerator",
                             &XamContentCreateEnumerator_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x025DU, "XamContentCreateDeviceEnumerator",
                             &XamContentCreateDeviceEnumerator_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x025EU, "XamContentGetDeviceData",
                             &XamContentGetDeviceData_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x025FU, "XamContentGetDeviceName",
                             &XamContentGetDeviceName_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0260U, "XamContentSetThumbnail",
                             &XamContentSetThumbnail_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0261U, "XamContentGetThumbnail",
                             &XamContentGetThumbnail_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0262U, "XamContentGetCreator", &XamContentGetCreator_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0265U, "XamContentGetDeviceState",
                             &XamContentGetDeviceState_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0266U, "XamContentGetLicenseMask",
                             &XamContentGetLicenseMask_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0267U, "XamContentFlush", &XamContentFlush_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0269U, "XamContentOpenFile", &XamContentOpenFile_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0271U, "XamContentCreateInternal",
                             &XamContentCreateInternal_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0279U, "XamContentAggregateCreateEnumerator",
                             &XamContentAggregateCreateEnumerator_Shim);
  return 21U;
}

}  // namespace xello::kernel::xam
