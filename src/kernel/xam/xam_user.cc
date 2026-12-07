// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/bit_ops.h"
#include "xello/base/logging.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/profile_manager.h"
#include "xello/kernel/xam.h"

#include "xam_internal.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace xello::kernel::xam {

namespace {

constexpr std::uint32_t x_e_no_such_user = 0x80070525U;
constexpr std::uint32_t x_e_invalid_arg = 0x80070057U;
constexpr std::uint32_t max_achievement_text_bytes = 256U;
constexpr std::size_t max_tile_texture_bytes = 16U * 1024U * 1024U;

// Valid clean-room 1x1 opaque RGB PNG (67 bytes) returned by XamReadTile in offline mode.
constexpr std::array<std::uint8_t, 67> offline_tile_png = {
    0x89U, 0x50U, 0x4EU, 0x47U, 0x0DU, 0x0AU, 0x1AU, 0x0AU, 0x00U, 0x00U, 0x00U, 0x0DU,
    0x49U, 0x48U, 0x44U, 0x52U, 0x00U, 0x00U, 0x00U, 0x01U, 0x00U, 0x00U, 0x00U, 0x01U,
    0x08U, 0x02U, 0x00U, 0x00U, 0x00U, 0x90U, 0x77U, 0x53U, 0xDEU, 0x00U, 0x00U, 0x00U,
    0x0CU, 0x49U, 0x44U, 0x41U, 0x54U, 0x08U, 0xD7U, 0x63U, 0x60U, 0xC8U, 0xF8U, 0x0FU,
    0x00U, 0x01U, 0x3EU, 0x01U, 0x18U, 0xD1U, 0x39U, 0x00U, 0x00U, 0x00U, 0x00U, 0x49U,
    0x45U, 0x4EU, 0x44U, 0xAEU, 0x42U, 0x60U, 0x82U,
};

using detail::ToOverlappedExtendedError;

[[nodiscard]] bool TryParseHexSlice(std::string_view hex, std::uint32_t* out_value) noexcept {
  if (hex.empty() || hex.size() > 8U || out_value == nullptr) {
    return false;
  }
  std::uint32_t acc = 0U;
  for (const char ch : hex) {
    acc <<= 4U;
    if (ch >= '0' && ch <= '9') {
      acc |= static_cast<std::uint32_t>(ch - '0');
    } else if (ch >= 'a' && ch <= 'f') {
      acc |= static_cast<std::uint32_t>(ch - 'a' + 10);
    } else if (ch >= 'A' && ch <= 'F') {
      acc |= static_cast<std::uint32_t>(ch - 'A' + 10);
    } else {
      return false;
    }
  }
  *out_value = acc;
  return true;
}

class XAchievementEnumerator final : public detail::XEnumerator {
 public:
  XAchievementEnumerator(KernelState* ks, std::vector<AchievementRecord> items,
                         std::uint32_t max_count, std::uint32_t detail_flags)
      : XEnumerator(ks, Kind::kAchievement, std::max(1U, max_count),
                    static_cast<std::uint32_t>(sizeof(GuestXAchievementDetails))),
        items_(std::move(items)),
        detail_flags_(detail_flags) {}

  std::uint32_t WriteNextBatch(memory::Memory& memory, std::uint32_t buffer_ptr,
                               std::uint32_t buffer_size, std::uint32_t* out_count) override {
    std::scoped_lock lock(enum_mutex_);
    if (out_count != nullptr) {
      *out_count = 0U;
    }
    if (cursor_ >= items_.size()) {
      return x_error_no_more_files;
    }
    if (buffer_ptr == 0U || buffer_size < sizeof(GuestXAchievementDetails)) {
      return x_error_insufficient_buffer;
    }

    const std::size_t remaining = items_.size() - cursor_;
    const std::size_t max_by_capacity = buffer_size / sizeof(GuestXAchievementDetails);
    const std::size_t count =
        std::min({remaining, static_cast<std::size_t>(items_per_enumerate_), max_by_capacity});
    if (count == 0U) {
      return x_error_insufficient_buffer;
    }

    memory.ZeroGuest(buffer_ptr, buffer_size);

    std::uint32_t string_cursor =
        buffer_ptr + static_cast<std::uint32_t>(count * sizeof(GuestXAchievementDetails));
    const std::uint32_t buffer_end = buffer_ptr + buffer_size;

    const auto append_utf16 = [&](std::string_view text) -> std::uint32_t {
      const std::size_t needed_bytes = (text.size() + 1U) * sizeof(std::uint16_t);
      if (string_cursor + needed_bytes > buffer_end) {
        return 0U;
      }
      const std::uint32_t dst = string_cursor;
      const std::size_t written =
          detail::WriteGuestUtf16BeString(memory, dst, text, text.size() + 1U);
      string_cursor += static_cast<std::uint32_t>((written + 1U) * sizeof(std::uint16_t));
      return dst;
    };

    const bool include_label = (detail_flags_ == 0U) || ((detail_flags_ & 0x01U) != 0U);
    const bool include_desc = (detail_flags_ == 0U) || ((detail_flags_ & 0x02U) != 0U);
    const bool include_unach = (detail_flags_ == 0U) || ((detail_flags_ & 0x04U) != 0U);

    for (std::size_t i = 0U; i < count; ++i) {
      const AchievementRecord& rec = items_[cursor_ + i];
      GuestXAchievementDetails guest{};
      guest.id = rec.id;
      guest.label_ptr = include_label ? append_utf16(rec.label) : 0U;
      guest.description_ptr = include_desc ? append_utf16(rec.description) : 0U;
      guest.unachieved_ptr = include_unach ? append_utf16(rec.unachieved_description) : 0U;
      guest.image_id = rec.image_id;
      guest.gamerscore = rec.gamerscore;
      guest.unlock_time = rec.unlock_time_filetime;
      guest.flags = rec.flags;
      guest.pad_24 = 0U;

      const std::uint32_t item_addr =
          buffer_ptr + static_cast<std::uint32_t>(i * sizeof(GuestXAchievementDetails));
      memory.CopyToGuest(item_addr, &guest, sizeof(guest));
    }

    cursor_ += count;
    if (out_count != nullptr) {
      *out_count = static_cast<std::uint32_t>(count);
    }
    return x_error_success;
  }

 private:
  std::vector<AchievementRecord> items_;
  std::uint32_t detail_flags_ = 0U;
};

class XEmptyStatsEnumerator final : public detail::XEnumerator {
 public:
  XEmptyStatsEnumerator(KernelState* ks, std::uint32_t max_count)
      : XEnumerator(ks, Kind::kStats, std::max(1U, max_count), 64U) {}
};

// Authentic Xbox 360 XamProfileEnumerate output record (0x188 bytes / 392 bytes):
//   +0x00 (8 B):   be<uint64_t> xuid_offline (local profile XUID)
//   +0x08 (0x17C): XAMACCOUNTINFO (reserved/live flags, UTF-16BE gamertag[16], xuid_online, ...)
//   +0x184 (4 B):  be<uint32_t> device_id (XCONTENTDEVICEID)
struct GuestXamProfileEnumerateInfo {
  base::be<std::uint64_t> xuid_offline{0ULL};
  base::be<std::uint32_t> account_reserved_flags{0U};
  base::be<std::uint32_t> account_live_flags{0U};
  base::be<std::uint16_t> gamertag[16]{};
  base::be<std::uint64_t> xuid_online{0ULL};
  base::be<std::uint32_t> cached_user_flags{0U};
  std::uint8_t account_reserved_34[0x148]{};
  base::be<std::uint32_t> device_id{0U};
};
static_assert(sizeof(GuestXamProfileEnumerateInfo) == 0x188U);
static_assert(offsetof(GuestXamProfileEnumerateInfo, xuid_offline) == 0x00U);
static_assert(offsetof(GuestXamProfileEnumerateInfo, gamertag) == 0x10U);
static_assert(offsetof(GuestXamProfileEnumerateInfo, xuid_online) == 0x30U);
static_assert(offsetof(GuestXamProfileEnumerateInfo, device_id) == 0x184U);
static_assert(std::is_trivially_copyable_v<GuestXamProfileEnumerateInfo>);

class XProfileEnumerator final : public detail::XEnumerator {
 public:
  XProfileEnumerator(KernelState* ks, std::vector<UserProfile> profiles, std::uint32_t device_id)
      : XEnumerator(ks, Kind::kGeneric, 1U,
                    static_cast<std::uint32_t>(sizeof(GuestXamProfileEnumerateInfo))),
        profiles_(std::move(profiles)),
        device_id_(device_id) {}

  std::uint32_t WriteNextBatch(memory::Memory& memory, std::uint32_t buffer_ptr,
                               std::uint32_t buffer_size, std::uint32_t* out_count) override {
    std::scoped_lock lock(enum_mutex_);
    if (out_count != nullptr) {
      *out_count = 0U;
    }
    if (cursor_ >= profiles_.size()) {
      return x_error_no_more_files;
    }
    if (buffer_ptr == 0U || buffer_size < sizeof(GuestXamProfileEnumerateInfo)) {
      return x_error_insufficient_buffer;
    }

    const std::size_t remaining = profiles_.size() - cursor_;
    const std::size_t max_by_capacity = buffer_size / sizeof(GuestXamProfileEnumerateInfo);
    const std::size_t count =
        std::min({remaining, static_cast<std::size_t>(items_per_enumerate_), max_by_capacity});
    if (count == 0U) {
      return x_error_insufficient_buffer;
    }

    const std::uint32_t resolved_device_id =
        (device_id_ != 0U) ? device_id_ : storage_device_id_hdd;
    for (std::size_t i = 0U; i < count; ++i) {
      const UserProfile& prof = profiles_[cursor_ + i];
      GuestXamProfileEnumerateInfo guest{};
      guest.xuid_offline = prof.xuid;
      guest.account_live_flags =
          IsOnlineCapableXuid(prof.xuid) ? x_user_info_flag_live_enabled : 0U;
      (void)detail::EncodeUtf16BeBuffer(guest.gamertag, 16U, prof.gamertag);
      guest.xuid_online = IsOnlineCapableXuid(prof.xuid) ? prof.xuid : 0ULL;
      guest.cached_user_flags = (prof.country & 0xFFU) | ((prof.language & 0xFFU) << 8U);
      guest.device_id = resolved_device_id;

      const std::uint32_t dst =
          buffer_ptr + static_cast<std::uint32_t>(i * sizeof(GuestXamProfileEnumerateInfo));
      memory.CopyToGuest(dst, &guest, sizeof(guest));
    }

    cursor_ += count;
    if (out_count != nullptr) {
      *out_count = static_cast<std::uint32_t>(count);
    }
    return x_error_success;
  }

 private:
  std::vector<UserProfile> profiles_;
  std::uint32_t device_id_ = 0U;
};

[[nodiscard]] std::uint32_t ResolveEffectiveUserIndex(const ProfileManager& pm,
                                                      std::uint32_t user_index) noexcept {
  if (user_index == user_index_any) {
    for (std::uint32_t i = 0U; i < max_user_slots; ++i) {
      if (pm.IsSignedIn(i)) {
        return i;
      }
    }
    return 0U;
  }
  return user_index;
}

[[nodiscard]] std::uint32_t ComputeSettingExtraBytes(const ProfileSetting& s,
                                                     bool reserve_max_from_id) noexcept {
  const std::uint32_t encoded_max = (s.setting_id >> 16U) & 0x0FFFU;
  std::uint32_t actual = 0U;
  if (s.source != SettingSource::kNoValue) {
    if (s.type == SettingDataType::kUnicode) {
      const std::size_t units = detail::CountUtf16BeCodeUnits(s.unicode_value) + 1U;
      actual = base::AlignUp<std::uint32_t>(
          static_cast<std::uint32_t>(units * sizeof(std::uint16_t)), 4U);
    } else if (s.type == SettingDataType::kBinary) {
      actual = base::AlignUp<std::uint32_t>(static_cast<std::uint32_t>(s.binary_value.size()), 4U);
    }
  }
  if (reserve_max_from_id &&
      (s.type == SettingDataType::kUnicode || s.type == SettingDataType::kBinary)) {
    const auto max_aligned = base::AlignUp<std::uint32_t>(encoded_max, 4U);
    return std::max(actual, max_aligned);
  }
  return actual;
}

void HandleReadProfileSettingsCommon(KernelState& ks, cpu::ppc::PPCContext& ctx,
                                     std::uint32_t title_id, std::uint32_t user_index,
                                     std::uint32_t xuid_count, std::uint32_t xuids_ptr,
                                     std::uint32_t setting_count, std::uint32_t setting_ids_ptr,
                                     std::uint32_t buffer_size_ptr, std::uint32_t buffer_ptr,
                                     std::uint32_t overlapped_ptr) {
  const auto finish = [&](std::uint32_t err) {
    if (overlapped_ptr != 0U) {
      if (ks.memory() == nullptr ||
          !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                          /*require_write=*/true)) {
        ReturnU32(ctx, x_error_invalid_parameter);
        return;
      }
      CompleteOverlapped(ks, overlapped_ptr, err, detail::ToOverlappedExtendedError(err), 0U);
      ReturnU32(ctx, x_error_io_pending);
    } else {
      ReturnU32(ctx, err);
    }
  };

  if (ks.memory() == nullptr || !ks.memory()->IsInitialized() || setting_count == 0U ||
      setting_count > 1024U || setting_ids_ptr == 0U || buffer_size_ptr == 0U ||
      !detail::IsGuestRangeAccessible(*ks.memory(), setting_ids_ptr,
                                      static_cast<std::size_t>(setting_count) * 4U,
                                      /*require_write=*/false) ||
      !detail::IsGuestRangeAccessible(*ks.memory(), buffer_size_ptr, sizeof(std::uint32_t),
                                      /*require_write=*/true)) {
    finish(x_error_invalid_parameter);
    return;
  }

  if (xuid_count > 0U &&
      (xuids_ptr == 0U || xuid_count > 64U ||
       !detail::IsGuestRangeAccessible(*ks.memory(), xuids_ptr,
                                       static_cast<std::size_t>(xuid_count) * sizeof(std::uint64_t),
                                       /*require_write=*/false))) {
    finish(x_error_invalid_parameter);
    return;
  }

  ProfileManager& pm = GetXamState(ks).profile_manager();
  const std::uint32_t eff_title_id = (title_id != 0U) ? title_id : ks.title_id();
  const bool is_size_query = (buffer_ptr == 0U);

  struct TargetUserEntry {
    bool signed_in = false;
    std::uint32_t user_index = 0U;
    std::uint64_t xuid = 0U;
  };
  std::vector<TargetUserEntry> targets;
  if (xuid_count > 0U) {
    targets.reserve(xuid_count);
    for (std::uint32_t u = 0U; u < xuid_count; ++u) {
      const auto req_xuid = ks.memory()->Read<std::uint64_t>(
          xuids_ptr + (u * static_cast<std::uint32_t>(sizeof(std::uint64_t))));
      TargetUserEntry entry{};
      entry.xuid = req_xuid;
      if (const auto idx = pm.FindUserIndexByXuid(req_xuid); idx.has_value()) {
        entry.signed_in = true;
        entry.user_index = *idx;
      } else if (xuid_count == 1U && !is_size_query) {
        finish(x_error_no_such_user);
        return;
      }
      targets.push_back(entry);
    }
  } else {
    const std::uint32_t target_user = ResolveEffectiveUserIndex(pm, user_index);
    const auto prof = pm.GetProfile(target_user);
    if (!prof.has_value() && (!is_size_query || user_index != user_index_any)) {
      finish(x_error_no_such_user);
      return;
    }
    TargetUserEntry entry{};
    entry.signed_in = prof.has_value();
    entry.user_index = target_user;
    entry.xuid = prof.has_value() ? prof->xuid : 0U;
    targets.push_back(entry);
  }

  std::vector<std::uint32_t> setting_ids(setting_count);
  for (std::uint32_t i = 0U; i < setting_count; ++i) {
    setting_ids[i] = ks.memory()->Read<std::uint32_t>(setting_ids_ptr + (i * 4U));
  }

  const std::uint32_t total_entries = static_cast<std::uint32_t>(targets.size()) * setting_count;
  std::vector<ProfileSetting> settings;
  settings.reserve(total_entries);
  std::uint32_t actual_extra_bytes = 0U;
  std::uint32_t size_query_extra_bytes = 0U;

  for (const TargetUserEntry& target : targets) {
    for (const std::uint32_t id : setting_ids) {
      ProfileSetting s{};
      if (target.signed_in) {
        (void)pm.ReadSetting(target.user_index, eff_title_id, id, &s);
      } else {
        s.setting_id = id;
        s.type = DataTypeFromSettingId(id);
        s.source = SettingSource::kNoValue;
      }
      actual_extra_bytes += ComputeSettingExtraBytes(s, /*reserve_max_from_id=*/false);
      size_query_extra_bytes += ComputeSettingExtraBytes(s, /*reserve_max_from_id=*/true);
      settings.push_back(std::move(s));
    }
  }

  const std::uint32_t header_and_array_size =
      static_cast<std::uint32_t>(sizeof(GuestXUserReadProfileSettingsResult)) +
      (total_entries * static_cast<std::uint32_t>(sizeof(GuestXUserProfileSetting)));
  const std::uint32_t actual_required_size = header_and_array_size + actual_extra_bytes;
  const std::uint32_t query_required_size = header_and_array_size + size_query_extra_bytes;

  const auto provided_size = ks.memory()->Read<std::uint32_t>(buffer_size_ptr);

  XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                  "XamUserReadProfileSettings(title=0x{:08X}, user={}, xuids={}, settings={}, "
                  "provided={}, actual_req={}, query_req={}, buf=0x{:08X}, ov=0x{:08X})",
                  eff_title_id, user_index, xuid_count, setting_count, provided_size,
                  actual_required_size, query_required_size, buffer_ptr, overlapped_ptr);

  if (is_size_query || provided_size < actual_required_size) {
    ks.memory()->Write<std::uint32_t>(buffer_size_ptr,
                                      is_size_query ? query_required_size : actual_required_size);
    // Size-query / insufficient-buffer must return ERROR_INSUFFICIENT_BUFFER synchronously
    // even when an overlapped pointer is provided.
    ReturnU32(ctx, x_error_insufficient_buffer);
    return;
  }

  if (!detail::IsGuestRangeAccessible(*ks.memory(), buffer_ptr, actual_required_size,
                                      /*require_write=*/true)) {
    finish(x_error_invalid_parameter);
    return;
  }

  ks.memory()->Write<std::uint32_t>(buffer_size_ptr, actual_required_size);
  ks.memory()->ZeroGuest(buffer_ptr, actual_required_size);

  const std::uint32_t settings_array_ptr =
      buffer_ptr + static_cast<std::uint32_t>(sizeof(GuestXUserReadProfileSettingsResult));
  GuestXUserReadProfileSettingsResult header{};
  header.settings_count = total_entries;
  header.settings_ptr = settings_array_ptr;
  ks.memory()->CopyToGuest(buffer_ptr, &header, sizeof(header));

  std::uint32_t extra_cursor = buffer_ptr + header_and_array_size;
  std::uint32_t out_index = 0U;
  for (const TargetUserEntry& target : targets) {
    for (std::uint32_t i = 0U; i < setting_count; ++i, ++out_index) {
      const ProfileSetting& s = settings[out_index];
      GuestXUserProfileSetting out{};
      out.source = static_cast<std::uint32_t>(s.source);
      if (xuid_count > 0U) {
        out.user.xuid = target.xuid;
      } else {
        out.user.user_index = target.user_index;
      }
      out.setting_id = s.setting_id;
      out.data.type = static_cast<std::uint8_t>(s.type);

      if (s.source != SettingSource::kNoValue) {
        switch (s.type) {
          case SettingDataType::kContext:
          case SettingDataType::kInt32:
            out.data.value.s32 = s.int32_value;
            break;
          case SettingDataType::kInt64:
          case SettingDataType::kDateTime:
            out.data.value.s64 = s.int64_value;
            break;
          case SettingDataType::kFloat:
            out.data.value.f32 = s.float_value;
            break;
          case SettingDataType::kDouble:
            out.data.value.f64 = s.double_value;
            break;
          case SettingDataType::kUnicode: {
            const std::size_t max_units = detail::CountUtf16BeCodeUnits(s.unicode_value) + 1U;
            const std::size_t written = detail::WriteGuestUtf16BeString(*ks.memory(), extra_cursor,
                                                                        s.unicode_value, max_units);
            const auto byte_size =
                static_cast<std::uint32_t>((written + 1U) * sizeof(std::uint16_t));
            out.data.value.unicode.size = byte_size;
            out.data.value.unicode.ptr = extra_cursor;
            extra_cursor += base::AlignUp<std::uint32_t>(byte_size, 4U);
            break;
          }
          case SettingDataType::kBinary: {
            const auto byte_size = static_cast<std::uint32_t>(s.binary_value.size());
            if (byte_size > 0U) {
              ks.memory()->CopyToGuest(extra_cursor, s.binary_value.data(), byte_size);
            }
            out.data.value.binary.size = byte_size;
            out.data.value.binary.ptr = (byte_size > 0U) ? extra_cursor : 0U;
            extra_cursor += base::AlignUp<std::uint32_t>(byte_size, 4U);
            break;
          }
          case SettingDataType::kNull:
            break;
        }
      }

      const std::uint32_t entry_addr =
          settings_array_ptr +
          (out_index * static_cast<std::uint32_t>(sizeof(GuestXUserProfileSetting)));
      ks.memory()->CopyToGuest(entry_addr, &out, sizeof(out));
    }
  }

  finish(x_error_success);
}

// Ordinal 0x020A (522): XamUserGetXUID(user_index, type_mask, out_xuid_ptr)
void XamUserGetXUID_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t type_mask = ArgU32(ctx, 1U);
  (void)type_mask;
  const std::uint32_t out_xuid_ptr = ArgGuestAddr(ctx, 2U);

  if (out_xuid_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    ReturnHResult(ctx, x_e_invalid_arg);
    return;
  }

  const ProfileManager& pm = GetXamState(ks).profile_manager();
  const auto profile = pm.GetProfile(user_index);
  if (!profile.has_value()) {
    ks.memory()->Write<std::uint64_t>(out_xuid_ptr, 0ULL);
    ReturnHResult(ctx, x_e_no_such_user);
    return;
  }

  ks.memory()->Write<std::uint64_t>(out_xuid_ptr, profile->xuid);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x020E (526): XamUserGetName(user_index, out_buf_ptr, buf_len)
void XamUserGetName_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t out_buf_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t buf_len = ArgU32(ctx, 2U);

  if (out_buf_ptr == 0U || buf_len == 0U || ks.memory() == nullptr ||
      !ks.memory()->IsInitialized()) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  const ProfileManager& pm = GetXamState(ks).profile_manager();
  const auto profile = pm.GetProfile(user_index);
  if (!profile.has_value()) {
    ks.memory()->Write<std::uint8_t>(out_buf_ptr, 0U);
    ReturnU32(ctx, x_error_no_such_user);
    return;
  }

  (void)WriteGuestString(*ks.memory(), out_buf_ptr, profile->gamertag, buf_len);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0210 (528): XamUserGetSigninState(user_index)
void XamUserGetSigninState_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const SignInState state = GetXamState(ks).profile_manager().GetSignInState(user_index);
  ReturnU32(ctx, static_cast<std::uint32_t>(state));
}

// Ordinal 0x0211 (529): XamUserGetIndexFromXUID(xuid, flags, out_index_ptr)
void XamUserGetIndexFromXUID_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint64_t xuid = ArgU64(ctx, 0U);
  const std::uint32_t flags = ArgU32(ctx, 1U);
  (void)flags;
  const std::uint32_t out_index_ptr = ArgGuestAddr(ctx, 2U);

  if (out_index_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }
  const auto idx = GetXamState(ks).profile_manager().FindUserIndexByXuid(xuid);
  if (!idx.has_value()) {
    ReturnU32(ctx, x_error_no_such_user);
    return;
  }
  ks.memory()->Write<std::uint32_t>(out_index_ptr, *idx);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0212 (530): XamUserCheckPrivilege(user_index, privilege_type, out_result_ptr)
void XamUserCheckPrivilege_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t privilege = ArgU32(ctx, 1U);
  (void)privilege;
  const std::uint32_t out_result_ptr = ArgGuestAddr(ctx, 2U);

  if (out_result_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  const ProfileManager& pm = GetXamState(ks).profile_manager();
  const std::uint32_t target = ResolveEffectiveUserIndex(pm, user_index);
  if (!pm.IsSignedIn(target)) {
    ks.memory()->Write<std::uint32_t>(out_result_ptr, 0U);
    ReturnU32(ctx, x_error_no_such_user);
    return;
  }

  // Grant standard offline privileges so single-player and local co-op flows proceed cleanly.
  ks.memory()->Write<std::uint32_t>(out_result_ptr, 1U);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0213 (531): XamUserAreUsersFriends(user_index, xuids_ptr, xuid_count, out_result_ptr,
//                                              overlapped_ptr)
void XamUserAreUsersFriends_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  (void)user_index;
  const std::uint32_t xuids_ptr = ArgGuestAddr(ctx, 1U);
  (void)xuids_ptr;
  const std::uint32_t xuid_count = ArgU32(ctx, 2U);
  (void)xuid_count;
  const std::uint32_t out_result_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 4U);

  if (overlapped_ptr != 0U &&
      (ks.memory() == nullptr ||
       !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                       /*require_write=*/true))) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  std::uint32_t err = x_error_success;
  if (out_result_ptr != 0U) {
    if (ks.memory() == nullptr ||
        !detail::IsGuestRangeAccessible(*ks.memory(), out_result_ptr, sizeof(std::uint32_t),
                                        /*require_write=*/true)) {
      err = x_error_invalid_parameter;
    } else {
      ks.memory()->Write<std::uint32_t>(out_result_ptr, 0U);  // Offline mode: not Live friends.
    }
  }
  if (overlapped_ptr != 0U) {
    CompleteOverlapped(ks, overlapped_ptr, err, detail::ToOverlappedExtendedError(err), 0U);
    ReturnU32(ctx, x_error_io_pending);
    return;
  }
  ReturnU32(ctx, err);
}

// Ordinal 0x0217 (535): XamUserGetMembershipTierFromXUID(xuid)
void XamUserGetMembershipTierFromXUID_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint64_t xuid = ArgU64(ctx, 0U);
  const auto profile = GetXamState(ks).profile_manager().GetProfileByXuid(xuid);
  if (!profile.has_value()) {
    ReturnU32(ctx, static_cast<std::uint32_t>(MembershipTier::kNone));
    return;
  }
  ReturnU32(ctx, static_cast<std::uint32_t>(profile->membership_tier));
}

// Ordinal 0x0218 (536): XamUserGetOnlineCountryFromXUID(xuid)
void XamUserGetOnlineCountryFromXUID_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint64_t xuid = ArgU64(ctx, 0U);
  XamState& xam = GetXamState(ks);
  if (xuid == 0ULL || !xam.profile_manager().FindUserIndexByXuid(xuid).has_value()) {
    ReturnU32(ctx, 0U);
    return;
  }
  ReturnU32(ctx, xam.locale() & 0xFFU);
}

// Ordinal 0x021B (539): XamUserGetMembershipTier(user_index)
void XamUserGetMembershipTier_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const auto profile = GetXamState(ks).profile_manager().GetProfile(user_index);
  if (!profile.has_value()) {
    ReturnU32(ctx, static_cast<std::uint32_t>(MembershipTier::kNone));
    return;
  }
  ReturnU32(ctx, static_cast<std::uint32_t>(profile->membership_tier));
}

// Ordinal 0x0219 (537): XamUserReadProfileSettings
void XamUserReadProfileSettings_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t overlapped_ptr =
      (ks.memory() != nullptr) ? ArgU32(*ks.memory(), ctx, 8U) : ArgGuestAddr(ctx, 8U);
  HandleReadProfileSettingsCommon(ks, ctx, ArgU32(ctx, 0U), ArgU32(ctx, 1U), ArgU32(ctx, 2U),
                                  ArgGuestAddr(ctx, 3U), ArgU32(ctx, 4U), ArgGuestAddr(ctx, 5U),
                                  ArgGuestAddr(ctx, 6U), ArgGuestAddr(ctx, 7U), overlapped_ptr);
}

// Ordinal 0x022A (554): XamUserReadProfileSettingsEx (extra unk arg at index 7)
void XamUserReadProfileSettingsEx_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t buffer_ptr =
      (ks.memory() != nullptr) ? ArgU32(*ks.memory(), ctx, 8U) : ArgGuestAddr(ctx, 8U);
  const std::uint32_t overlapped_ptr =
      (ks.memory() != nullptr) ? ArgU32(*ks.memory(), ctx, 9U) : ArgGuestAddr(ctx, 9U);
  HandleReadProfileSettingsCommon(ks, ctx, ArgU32(ctx, 0U), ArgU32(ctx, 1U), ArgU32(ctx, 2U),
                                  ArgGuestAddr(ctx, 3U), ArgU32(ctx, 4U), ArgGuestAddr(ctx, 5U),
                                  ArgGuestAddr(ctx, 6U), buffer_ptr, overlapped_ptr);
}

// Ordinal 0x021A (538): XamUserWriteProfileSettings(title_id, user_index, count, settings_ptr,
//                                                   overlapped_ptr)
void XamUserWriteProfileSettings_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t title_id = ArgU32(ctx, 0U);
  const std::uint32_t user_index = ArgU32(ctx, 1U);
  const std::uint32_t count = ArgU32(ctx, 2U);
  const std::uint32_t settings_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 4U);

  if (overlapped_ptr != 0U &&
      (ks.memory() == nullptr ||
       !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                       /*require_write=*/true))) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  const auto finish = [&](std::uint32_t err) {
    if (overlapped_ptr != 0U) {
      CompleteOverlapped(ks, overlapped_ptr, err, detail::ToOverlappedExtendedError(err), 0U);
      ReturnU32(ctx, x_error_io_pending);
    } else {
      ReturnU32(ctx, err);
    }
  };

  if (ks.memory() == nullptr || !ks.memory()->IsInitialized() || count == 0U || count > 1024U ||
      settings_ptr == 0U ||
      !detail::IsGuestRangeAccessible(
          *ks.memory(), settings_ptr,
          static_cast<std::size_t>(count) * sizeof(GuestXUserProfileSetting),
          /*require_write=*/false)) {
    finish(x_error_invalid_parameter);
    return;
  }

  ProfileManager& pm = GetXamState(ks).profile_manager();
  const std::uint32_t target_user = ResolveEffectiveUserIndex(pm, user_index);
  if (!pm.IsSignedIn(target_user)) {
    finish(x_error_no_such_user);
    return;
  }

  const std::uint32_t eff_title_id = (title_id != 0U) ? title_id : ks.title_id();
  XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                  "XamUserWriteProfileSettings(title=0x{:08X}, user={}, count={}, ov=0x{:08X})",
                  eff_title_id, target_user, count, overlapped_ptr);
  for (std::uint32_t i = 0U; i < count; ++i) {
    GuestXUserProfileSetting raw{};
    const std::uint32_t addr =
        settings_ptr + (i * static_cast<std::uint32_t>(sizeof(GuestXUserProfileSetting)));
    ks.memory()->CopyFromGuest(&raw, addr, sizeof(raw));

    ProfileSetting setting{};
    setting.setting_id = raw.setting_id.Value();
    setting.type = static_cast<SettingDataType>(raw.data.type);
    if (setting.type == SettingDataType::kNull) {
      setting.type = DataTypeFromSettingId(setting.setting_id);
    }
    setting.source = SettingSource::kTitle;

    switch (setting.type) {
      case SettingDataType::kContext:
      case SettingDataType::kInt32:
        setting.int32_value = raw.data.value.s32.Value();
        break;
      case SettingDataType::kInt64:
      case SettingDataType::kDateTime:
        setting.int64_value = raw.data.value.s64.Value();
        break;
      case SettingDataType::kFloat:
        setting.float_value = raw.data.value.f32.Value();
        break;
      case SettingDataType::kDouble:
        setting.double_value = raw.data.value.f64.Value();
        break;
      case SettingDataType::kUnicode: {
        const std::uint32_t byte_len = std::min(raw.data.value.unicode.size.Value(), 8192U);
        const std::uint32_t str_ptr = raw.data.value.unicode.ptr.Value();
        if (str_ptr != 0U && byte_len >= 2U &&
            detail::IsGuestRangeAccessible(*ks.memory(), str_ptr, byte_len,
                                           /*require_write=*/false)) {
          setting.unicode_value =
              detail::ReadGuestUtf16BeString(*ks.memory(), str_ptr, byte_len / 2U);
        }
        break;
      }
      case SettingDataType::kBinary: {
        const std::uint32_t byte_len = std::min(raw.data.value.binary.size.Value(), 65536U);
        const std::uint32_t bin_ptr = raw.data.value.binary.ptr.Value();
        if (bin_ptr != 0U && byte_len > 0U &&
            detail::IsGuestRangeAccessible(*ks.memory(), bin_ptr, byte_len,
                                           /*require_write=*/false)) {
          setting.binary_value.resize(byte_len);
          ks.memory()->CopyFromGuest(setting.binary_value.data(), bin_ptr, byte_len);
        }
        break;
      }
      case SettingDataType::kNull:
        break;
    }

    (void)pm.WriteSetting(target_user, eff_title_id, setting);
  }

  finish(x_error_success);
}

// Ordinal 0x0227 (551): XamUserGetSigninInfo(user_index, flags, out_info_ptr)
void XamUserGetSigninInfo_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t flags = ArgU32(ctx, 1U);
  (void)flags;
  const std::uint32_t out_info_ptr = ArgGuestAddr(ctx, 2U);

  if (out_info_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    ReturnHResult(ctx, x_e_invalid_arg);
    return;
  }

  GuestXUserSigninInfo info{};
  const auto profile = GetXamState(ks).profile_manager().GetProfile(user_index);
  if (!profile.has_value()) {
    ks.memory()->CopyToGuest(out_info_ptr, &info, sizeof(info));
    ReturnHResult(ctx, x_e_no_such_user);
    return;
  }

  info.xuid = profile->xuid;
  info.unk08 = IsOnlineCapableXuid(profile->xuid) ? x_user_info_flag_live_enabled : 0U;
  info.signin_state = static_cast<std::uint32_t>(profile->sign_in_state);
  info.unk10 = 0U;
  info.unk14 = 0U;
  const std::size_t copy_len = std::min(profile->gamertag.size(), sizeof(info.name) - 1U);
  std::memcpy(info.name, profile->gamertag.data(), copy_len);
  info.name[copy_len] = '\0';

  ks.memory()->CopyToGuest(out_info_ptr, &info, sizeof(info));
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x02EE (750): XamUserCreateAchievementEnumerator(title_id, user_index, xuid, flags,
//                                                          starting_index, max_count,
//                                                          out_buffer_size_ptr, out_handle_ptr)
void XamUserCreateAchievementEnumerator_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t title_id = ArgU32(ctx, 0U);
  const std::uint32_t user_index = ArgU32(ctx, 1U);
  const std::uint64_t xuid = ArgU64(ctx, 2U);
  const std::uint32_t detail_flags = ArgU32(ctx, 3U);
  const std::uint32_t starting_index = ArgU32(ctx, 4U);
  const std::uint32_t max_count = std::max(1U, ArgU32(ctx, 5U));
  const std::uint32_t out_buf_size_ptr = ArgGuestAddr(ctx, 6U);
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 7U);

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

  ProfileManager& pm = GetXamState(ks).profile_manager();
  std::uint32_t target_user = user_index;
  if (xuid != 0U) {
    if (const auto idx = pm.FindUserIndexByXuid(xuid); idx.has_value()) {
      target_user = *idx;
    }
  } else {
    target_user = ResolveEffectiveUserIndex(pm, user_index);
  }

  const std::uint32_t eff_title_id = (title_id != 0U) ? title_id : ks.title_id();
  std::vector<AchievementRecord> all = pm.GetAchievements(target_user, eff_title_id);
  if (starting_index < all.size()) {
    all.erase(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(starting_index));
  } else {
    all.clear();
  }

  auto enumerator =
      MakeObject<XAchievementEnumerator>(&ks, std::move(all), max_count, detail_flags);
  enumerator->SetHeaderMetadata(detail::xam_app_id_xam, detail::xam_msg_achievement_enumerate,
                                detail::xam_msg_achievement_close, target_user, detail_flags);
  std::uint32_t handle = x_invalid_handle_value;
  if (ks.object_table().AddHandle(enumerator, &handle) != x_status_success) {
    ReturnU32(ctx, x_error_not_enough_memory);
    return;
  }
  enumerator->SetHandle(handle);

  if (out_buf_size_ptr != 0U) {
    const std::uint32_t per_item =
        static_cast<std::uint32_t>(sizeof(GuestXAchievementDetails)) + max_achievement_text_bytes;
    ks.memory()->Write<std::uint32_t>(out_buf_size_ptr, max_count * per_item);
  }
  ks.memory()->Write<std::uint32_t>(out_handle_ptr, handle);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x02EF (751):
//   DWORD XamReadTile(tile_type, title_id, image_id, user_index, out_buf_ptr, inout_size_ptr,
//                     overlapped_ptr)
void XamReadTile_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t out_buf_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t inout_size_ptr = ArgGuestAddr(ctx, 5U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 6U);

  if (overlapped_ptr != 0U &&
      (ks.memory() == nullptr ||
       !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                       /*require_write=*/true))) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  std::uint32_t err = x_error_invalid_parameter;
  std::uint32_t bytes_written = 0U;
  if (inout_size_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized() &&
      detail::IsGuestRangeAccessible(*ks.memory(), inout_size_ptr, sizeof(std::uint32_t),
                                     /*require_write=*/true)) {
    const auto cap = ks.memory()->Read<std::uint32_t>(inout_size_ptr);
    const auto needed = static_cast<std::uint32_t>(offline_tile_png.size());
    ks.memory()->Write<std::uint32_t>(inout_size_ptr, needed);
    if (out_buf_ptr == 0U || cap < needed) {
      err = (out_buf_ptr == 0U) ? x_error_success : x_error_insufficient_buffer;
    } else if (!detail::IsGuestRangeAccessible(*ks.memory(), out_buf_ptr, needed,
                                               /*require_write=*/true)) {
      err = x_error_invalid_parameter;
    } else {
      ks.memory()->CopyToGuest(out_buf_ptr, offline_tile_png.data(), needed);
      bytes_written = needed;
      err = x_error_success;
    }
  }

  if (overlapped_ptr != 0U) {
    CompleteOverlapped(ks, overlapped_ptr, err, ToOverlappedExtendedError(err), bytes_written);
    ReturnU32(ctx, x_error_io_pending);
    return;
  }
  ReturnU32(ctx, err);
}

// Ordinal 0x02F0 (752):
//   DWORD XamWriteGamerTile(user_index, title_id, image_id_big, image_id_small, flags,
//                           overlapped_ptr)
void XamWriteGamerTile_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t title_id = ArgU32(ctx, 1U);
  const std::uint32_t image_id_big = ArgU32(ctx, 2U);
  const std::uint32_t image_id_small = ArgU32(ctx, 3U);
  const std::uint32_t flags = ArgU32(ctx, 4U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 5U);

  if (overlapped_ptr != 0U &&
      (ks.memory() == nullptr ||
       !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                       /*require_write=*/true))) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                  "XamWriteGamerTile(user={}, title=0x{:08X}, big=0x{:08X}, small=0x{:08X}, "
                  "flags=0x{:X}, ov=0x{:08X}) -> OK",
                  user_index, title_id, image_id_big, image_id_small, flags, overlapped_ptr);

  if (overlapped_ptr != 0U) {
    CompleteOverlapped(ks, overlapped_ptr, x_error_success, 0U, 0U);
    ReturnU32(ctx, x_error_io_pending);
    return;
  }
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x02F5 (757):
//   DWORD XamReadTileToTexture(tile_type, title_id, image_id, user_index, out_buf_ptr, pitch,
//                              height, overlapped_ptr)
void XamReadTileToTexture_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t title_id = ArgU32(ctx, 1U);
  const std::uint64_t image_id = ArgU64(ctx, 2U);
  const std::uint32_t user_index = ArgU32(ctx, 3U);
  const std::uint32_t out_buf_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t pitch = ArgU32(ctx, 5U);
  const std::uint32_t height = ArgU32(ctx, 6U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 7U);

  if (overlapped_ptr != 0U &&
      (ks.memory() == nullptr ||
       !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                       /*require_write=*/true))) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  const std::uint64_t total_bytes_u64 =
      static_cast<std::uint64_t>(pitch) * static_cast<std::uint64_t>(height);
  std::uint32_t err = x_error_invalid_parameter;
  std::uint32_t written = 0U;

  if (out_buf_ptr != 0U && pitch >= 4U && height > 0U && total_bytes_u64 > 0ULL &&
      total_bytes_u64 <= max_tile_texture_bytes && ks.memory() != nullptr &&
      ks.memory()->IsInitialized() &&
      detail::IsGuestRangeAccessible(*ks.memory(), out_buf_ptr,
                                     static_cast<std::size_t>(total_bytes_u64),
                                     /*require_write=*/true)) {
    // Render a deterministic clean-room opaque ARGB8888 gamerpic tile keyed on
    // (title_id, image_id, user_index) so titles never consume uninitialized texture memory.
    const std::uint64_t mix = (static_cast<std::uint64_t>(title_id) << 32U) ^ image_id ^
                              (static_cast<std::uint64_t>(user_index + 1U) * 0x9E3779B97F4A7C15ULL);
    const auto base_r = static_cast<std::uint8_t>(0x30U + ((mix >> 0U) & 0x7FU));
    const auto base_g = static_cast<std::uint8_t>(0x40U + ((mix >> 8U) & 0x7FU));
    const auto base_b = static_cast<std::uint8_t>(0x50U + ((mix >> 16U) & 0x7FU));

    const std::uint32_t width_px = pitch / 4U;
    std::vector<std::uint8_t> row(pitch, 0U);
    for (std::uint32_t y = 0U; y < height; ++y) {
      const bool border_y = (y == 0U || y + 1U == height);
      for (std::uint32_t x = 0U; x < width_px; ++x) {
        const bool border = border_y || (x == 0U || x + 1U == width_px);
        const std::uint8_t r =
            border ? 0xE0U : static_cast<std::uint8_t>(base_r + ((x * 32U) / width_px));
        const std::uint8_t g =
            border ? 0xE8U : static_cast<std::uint8_t>(base_g + ((y * 32U) / height));
        const std::uint8_t b = border ? 0xF0U : base_b;
        const std::size_t off = static_cast<std::size_t>(x) * 4U;
        // Xbox 360 D3DFMT_A8R8G8B8 big-endian byte layout: [A, R, G, B].
        row[off + 0U] = 0xFFU;
        row[off + 1U] = r;
        row[off + 2U] = g;
        row[off + 3U] = b;
      }
      ks.memory()->CopyToGuest(out_buf_ptr + (y * pitch), row.data(), row.size());
    }
    written = static_cast<std::uint32_t>(total_bytes_u64);
    err = x_error_success;
  }

  if (overlapped_ptr != 0U) {
    CompleteOverlapped(ks, overlapped_ptr, err, ToOverlappedExtendedError(err), written);
    ReturnU32(ctx, x_error_io_pending);
    return;
  }
  ReturnU32(ctx, err);
}

// Ordinal 0x030A (778):
//   DWORD XamParseGamerTileKey(key_ptr, out1_ptr, out2_ptr, out3_ptr)
void XamParseGamerTileKey_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t key_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out1_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out2_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t out3_ptr = ArgGuestAddr(ctx, 3U);

  if (key_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), key_ptr, 2U, /*require_write=*/false)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }
  const auto check_out = [&](std::uint32_t ptr) -> bool {
    return ptr == 0U || detail::IsGuestRangeAccessible(*ks.memory(), ptr, sizeof(std::uint32_t),
                                                       /*require_write=*/true);
  };
  if (!check_out(out1_ptr) || !check_out(out2_ptr) || !check_out(out3_ptr)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  // Detect UTF-16BE (`0x00 <ascii>`) vs ASCII key strings transparently.
  std::string key_str;
  const auto b0 = ks.memory()->Read<std::uint8_t>(key_ptr);
  const auto b1 = ks.memory()->Read<std::uint8_t>(key_ptr + 1U);
  if (b0 == 0U && b1 != 0U) {
    key_str = detail::ReadGuestUtf16BeString(*ks.memory(), key_ptr, 64U);
  } else {
    key_str = ReadGuestString(*ks.memory(), key_ptr, 64U);
  }

  // Strip separators (`-`, `_`, whitespace) and parse Xbox 360 hex gamer-tile keys:
  //   16 hex chars: TTTTTTTT XXXX YYYY -> out1 = TitleID, out2 = Set/Type, out3 = ImageID
  //   24 hex chars: TTTTTTTT AAAAAAAA BBBBBBBB -> out1, out2, out3
  std::string compact;
  compact.reserve(key_str.size());
  for (const char ch : key_str) {
    if (std::isxdigit(static_cast<unsigned char>(ch)) != 0) {
      compact.push_back(ch);
    }
  }

  std::uint32_t part1 = 0U;
  std::uint32_t part2 = 0U;
  std::uint32_t part3 = 0U;
  const bool parsed_hex = (compact.size() >= 24U &&
                           TryParseHexSlice(std::string_view(compact).substr(0U, 8U), &part1) &&
                           TryParseHexSlice(std::string_view(compact).substr(8U, 8U), &part2) &&
                           TryParseHexSlice(std::string_view(compact).substr(16U, 8U), &part3)) ||
                          (compact.size() >= 16U &&
                           TryParseHexSlice(std::string_view(compact).substr(0U, 8U), &part1) &&
                           TryParseHexSlice(std::string_view(compact).substr(8U, 4U), &part2) &&
                           TryParseHexSlice(std::string_view(compact).substr(12U, 4U), &part3));
  if (!parsed_hex) {
    if (key_str.empty()) {
      ReturnU32(ctx, x_error_invalid_parameter);
      return;
    }
    // Deterministic FNV-1a fallback for non-hex symbolic keys.
    std::uint32_t h = 2166136261U;
    for (const unsigned char ch : key_str) {
      h ^= ch;
      h *= 16777619U;
    }
    part1 = ks.title_id() != 0U ? ks.title_id() : 0xFFFE07D1U;
    part2 = (h >> 16U) & 0xFFFFU;
    part3 = h & 0xFFFFU;
  }

  if (out1_ptr != 0U) {
    ks.memory()->Write<std::uint32_t>(out1_ptr, part1);
  }
  if (out2_ptr != 0U) {
    ks.memory()->Write<std::uint32_t>(out2_ptr, part2);
  }
  if (out3_ptr != 0U) {
    ks.memory()->Write<std::uint32_t>(out3_ptr, part3);
  }
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x02F7 (759): XamUserCreateStatsEnumerator
// Authentic xam.xex stats enumerator backing both XUserCreateStatsEnumeratorByRank and
// XUserCreateStatsEnumeratorByXuid in Xbox 360 titles (returns clean empty offline enumerator).
void XamUserCreateStatsEnumerator_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t max_count = std::max(1U, ArgU32(ctx, 2U));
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

  auto enumerator = MakeObject<XEmptyStatsEnumerator>(&ks, max_count);
  enumerator->SetHeaderMetadata(detail::xam_app_id_xam, 0x000B0005U, 0x000B0006U, 0U, 0U);
  std::uint32_t handle = x_invalid_handle_value;
  if (ks.object_table().AddHandle(enumerator, &handle) != x_status_success) {
    ReturnU32(ctx, x_error_not_enough_memory);
    return;
  }
  enumerator->SetHandle(handle);

  if (out_buf_size_ptr != 0U) {
    ks.memory()->Write<std::uint32_t>(out_buf_size_ptr, max_count * 64U);
  }
  ks.memory()->Write<std::uint32_t>(out_handle_ptr, handle);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0208 (520):
//   HRESULT XamUserGetDeviceContext(user_index, category, out_device_context_ptr)
// Queries the peripheral/voice device context bound to a user slot (top nibble 0x70000000 marks
// Kinect/voice array devices). Returns S_OK with 0 (no auxiliary device) for signed-in users.
void XamUserGetDeviceContext_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t out_ctx_ptr = ArgGuestAddr(ctx, 2U);

  if (out_ctx_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized() ||
      !ks.memory()->shadow_page_table().LoadAddress(out_ctx_ptr).IsWritable()) {
    ReturnHResult(ctx, x_e_invalid_arg);
    return;
  }

  ks.memory()->Write<std::uint32_t>(out_ctx_ptr, 0U);
  ProfileManager& pm = GetXamState(ks).profile_manager();
  const std::uint32_t eff = ResolveEffectiveUserIndex(pm, user_index);
  if (eff >= max_user_slots || !pm.IsSignedIn(eff)) {
    ReturnHResult(ctx, x_e_no_such_user);
    return;
  }
  ReturnHResult(ctx, x_error_success);
}

// Ordinal 0x02F3 (755): XamUserCreateTitlesPlayedEnumerator
void XamUserCreateTitlesPlayedEnumerator_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t max_count = std::max(1U, ArgU32(ctx, 4U));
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

  auto enumerator = MakeObject<XEmptyStatsEnumerator>(&ks, max_count);
  enumerator->SetHeaderMetadata(detail::xam_app_id_xam, 0x000B0003U, 0x000B0004U, user_index, 0U);
  std::uint32_t handle = x_invalid_handle_value;
  if (ks.object_table().AddHandle(enumerator, &handle) != x_status_success) {
    ReturnU32(ctx, x_error_not_enough_memory);
    return;
  }
  enumerator->SetHandle(handle);

  if (out_buf_size_ptr != 0U) {
    ks.memory()->Write<std::uint32_t>(out_buf_size_ptr, max_count * 64U);
  }
  ks.memory()->Write<std::uint32_t>(out_handle_ptr, handle);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0231 (561): DWORD XamProfileCreateEnumerator(device_id, out_handle_ptr)
void XamProfileCreateEnumerator_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t device_id = ArgU32(ctx, 0U);
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 1U);

  if (out_handle_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_handle_ptr, sizeof(std::uint32_t),
                                      /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  std::vector<UserProfile> profiles;
  if (device_id == 0U || device_id == storage_device_id_hdd) {
    const ProfileManager& pm = GetXamState(ks).profile_manager();
    for (std::uint32_t slot = 0U; slot < max_user_slots; ++slot) {
      if (const auto prof = pm.GetProfile(slot); prof.has_value()) {
        profiles.push_back(*prof);
      }
    }
  }

  auto enumerator = MakeObject<XProfileEnumerator>(&ks, std::move(profiles), device_id);
  enumerator->SetHeaderMetadata(detail::xam_app_id_xam, 0U, 0U, user_index_any, device_id);

  std::uint32_t handle = x_invalid_handle_value;
  if (ks.object_table().AddHandle(enumerator, &handle) != x_status_success) {
    ReturnU32(ctx, x_error_not_enough_memory);
    return;
  }
  enumerator->SetHandle(handle);

  ks.memory()->Write<std::uint32_t>(out_handle_ptr, handle);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0232 (562): DWORD XamProfileEnumerate(handle, flags, buffer_ptr, overlapped_ptr)
void XamProfileEnumerate_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t flags = ArgU32(ctx, 1U);
  const std::uint32_t buffer_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 3U);
  (void)flags;

  const auto finish = [&](std::uint32_t err, std::uint32_t items_written) {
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

  if (buffer_ptr == 0U || !detail::IsGuestRangeAccessible(*ks.memory(), buffer_ptr,
                                                          sizeof(GuestXamProfileEnumerateInfo),
                                                          /*require_write=*/true)) {
    finish(x_error_invalid_parameter, 0U);
    return;
  }

  std::uint32_t items_written = 0U;
  const std::uint32_t err = enumerator->WriteNextBatch(
      *ks.memory(), buffer_ptr, static_cast<std::uint32_t>(sizeof(GuestXamProfileEnumerateInfo)),
      &items_written);
  finish(err, items_written);
}

}  // namespace

std::size_t RegisterXamUserExports(KernelState& ks) {
  constexpr std::string_view lib = "xam.xex";
  detail::RegisterHleOrdinal(ks, lib, 0x0208U, "XamUserGetDeviceContext",
                             &XamUserGetDeviceContext_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x020AU, "XamUserGetXUID", &XamUserGetXUID_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x020EU, "XamUserGetName", &XamUserGetName_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0210U, "XamUserGetSigninState",
                             &XamUserGetSigninState_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0211U, "XamUserGetIndexFromXUID",
                             &XamUserGetIndexFromXUID_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0212U, "XamUserCheckPrivilege",
                             &XamUserCheckPrivilege_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0213U, "XamUserAreUsersFriends",
                             &XamUserAreUsersFriends_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0217U, "XamUserGetMembershipTierFromXUID",
                             &XamUserGetMembershipTierFromXUID_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0218U, "XamUserGetOnlineCountryFromXUID",
                             &XamUserGetOnlineCountryFromXUID_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0219U, "XamUserReadProfileSettings",
                             &XamUserReadProfileSettings_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x021AU, "XamUserWriteProfileSettings",
                             &XamUserWriteProfileSettings_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x021BU, "XamUserGetMembershipTier",
                             &XamUserGetMembershipTier_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0227U, "XamUserGetSigninInfo", &XamUserGetSigninInfo_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x022AU, "XamUserReadProfileSettingsEx",
                             &XamUserReadProfileSettingsEx_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0231U, "XamProfileCreateEnumerator",
                             &XamProfileCreateEnumerator_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0232U, "XamProfileEnumerate", &XamProfileEnumerate_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02EEU, "XamUserCreateAchievementEnumerator",
                             &XamUserCreateAchievementEnumerator_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02EFU, "XamReadTile", &XamReadTile_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02F0U, "XamWriteGamerTile", &XamWriteGamerTile_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02F3U, "XamUserCreateTitlesPlayedEnumerator",
                             &XamUserCreateTitlesPlayedEnumerator_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02F5U, "XamReadTileToTexture", &XamReadTileToTexture_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02F7U, "XamUserCreateStatsEnumerator",
                             &XamUserCreateStatsEnumerator_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x030AU, "XamParseGamerTileKey", &XamParseGamerTileKey_Shim);
  return 23U;
}

}  // namespace xello::kernel::xam
