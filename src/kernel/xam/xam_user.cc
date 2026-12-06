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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace xello::kernel::xam {

namespace {

constexpr std::uint32_t x_e_no_such_user = 0x80070525U;
constexpr std::uint32_t x_e_invalid_arg = 0x80070057U;
constexpr std::uint32_t max_achievement_text_bytes = 256U;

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
      CompleteOverlapped(ks, overlapped_ptr, err, (err == x_error_success) ? 0U : err, 0U);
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
    CompleteOverlapped(ks, overlapped_ptr, err, (err == x_error_success) ? 0U : err, 0U);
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
      CompleteOverlapped(ks, overlapped_ptr, err, (err == x_error_success) ? 0U : err, 0U);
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

  if (out_handle_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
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
  std::uint32_t handle = x_invalid_handle_value;
  if (ks.object_table().AddHandle(enumerator, &handle) != x_status_success) {
    ReturnU32(ctx, x_error_not_enough_memory);
    return;
  }

  if (out_buf_size_ptr != 0U) {
    const std::uint32_t per_item =
        static_cast<std::uint32_t>(sizeof(GuestXAchievementDetails)) + max_achievement_text_bytes;
    ks.memory()->Write<std::uint32_t>(out_buf_size_ptr, max_count * per_item);
  }
  ks.memory()->Write<std::uint32_t>(out_handle_ptr, handle);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x02F7 (759): XamUserCreateStatsEnumerator
// Authentic xam.xex stats enumerator backing both XUserCreateStatsEnumeratorByRank and
// XUserCreateStatsEnumeratorByXuid in Xbox 360 titles (returns clean empty offline enumerator).
void XamUserCreateStatsEnumerator_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t max_count = std::max(1U, ArgU32(ctx, 2U));
  const std::uint32_t out_buf_size_ptr = ArgGuestAddr(ctx, 5U);
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 6U);

  if (out_handle_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  auto enumerator = MakeObject<XEmptyStatsEnumerator>(&ks, max_count);
  std::uint32_t handle = x_invalid_handle_value;
  if (ks.object_table().AddHandle(enumerator, &handle) != x_status_success) {
    ReturnU32(ctx, x_error_not_enough_memory);
    return;
  }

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
  const std::uint32_t max_count = std::max(1U, ArgU32(ctx, 4U));
  const std::uint32_t out_buf_size_ptr = ArgGuestAddr(ctx, 5U);
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 6U);

  if (out_handle_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  auto enumerator = MakeObject<XEmptyStatsEnumerator>(&ks, max_count);
  std::uint32_t handle = x_invalid_handle_value;
  if (ks.object_table().AddHandle(enumerator, &handle) != x_status_success) {
    ReturnU32(ctx, x_error_not_enough_memory);
    return;
  }

  if (out_buf_size_ptr != 0U) {
    ks.memory()->Write<std::uint32_t>(out_buf_size_ptr, max_count * 64U);
  }
  ks.memory()->Write<std::uint32_t>(out_handle_ptr, handle);
  ReturnU32(ctx, x_error_success);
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
  detail::RegisterHleOrdinal(ks, lib, 0x02EEU, "XamUserCreateAchievementEnumerator",
                             &XamUserCreateAchievementEnumerator_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02F3U, "XamUserCreateTitlesPlayedEnumerator",
                             &XamUserCreateTitlesPlayedEnumerator_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02F7U, "XamUserCreateStatsEnumerator",
                             &XamUserCreateStatsEnumerator_Shim);
  return 17U;
}

}  // namespace xello::kernel::xam
