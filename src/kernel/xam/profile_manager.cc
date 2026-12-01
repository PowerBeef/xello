// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/profile_manager.h"

#include "xello/base/clock.h"
#include "xello/base/endian.h"
#include "xello/base/logging.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xam.h"
#include "xello/kernel/xnotify_listener.h"
#include "xello/vfs/host_path_device.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <span>
#include <sstream>
#include <utility>

namespace xello::kernel::xam {

namespace {

constexpr std::uint32_t gpd_file_magic = 0x584D4750U;  // "XMGP"
constexpr std::uint32_t gpd_file_version = 1U;

[[nodiscard]] std::string FormatXuidHex(std::uint64_t xuid) {
  std::ostringstream oss;
  oss << std::uppercase << std::hex << std::setw(16) << std::setfill('0') << xuid;
  return oss.str();
}

void WriteLeU8(std::ostream& os, std::uint8_t value) {
  os.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void WriteLeU32(std::ostream& os, std::uint32_t value) {
  os.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void WriteLeU64(std::ostream& os, std::uint64_t value) {
  os.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void WriteLeString(std::ostream& os, std::string_view text) {
  WriteLeU32(os, static_cast<std::uint32_t>(text.size()));
  if (!text.empty()) {
    os.write(text.data(), static_cast<std::streamsize>(text.size()));
  }
}

[[nodiscard]] bool ReadLeU8(std::istream& is, std::uint8_t* out) {
  return static_cast<bool>(is.read(reinterpret_cast<char*>(out), sizeof(*out)));
}

[[nodiscard]] bool ReadLeU32(std::istream& is, std::uint32_t* out) {
  return static_cast<bool>(is.read(reinterpret_cast<char*>(out), sizeof(*out)));
}

[[nodiscard]] bool ReadLeU64(std::istream& is, std::uint64_t* out) {
  return static_cast<bool>(is.read(reinterpret_cast<char*>(out), sizeof(*out)));
}

[[nodiscard]] bool ReadLeString(std::istream& is, std::string* out, std::uint32_t max_len = 4096U) {
  std::uint32_t len = 0U;
  if (!ReadLeU32(is, &len) || len > max_len) {
    return false;
  }
  out->assign(len, '\0');
  if (len == 0U) {
    return true;
  }
  return static_cast<bool>(is.read(out->data(), static_cast<std::streamsize>(len)));
}

}  // namespace

UserProfile ProfileManager::MakeDefaultProfile(std::uint32_t user_index) {
  UserProfile profile{};
  profile.xuid = default_offline_xuid_base + static_cast<std::uint64_t>(user_index);
  if (user_index == 0U) {
    profile.gamertag = std::string(default_gamertag);
  } else {
    profile.gamertag = "XelloPlayer" + std::to_string(user_index + 1U);
  }
  profile.sign_in_state = SignInState::kSignedInLocally;
  profile.country = default_country_us;
  profile.language = default_language_english;
  profile.region = default_region_all;
  profile.gamerscore = 0U;
  profile.membership_tier = MembershipTier::kSilver;
  return profile;
}

void ProfileManager::SeedDefaultSettingsLocked(SlotState& slot) {
  const auto seed = [&](ProfileSetting setting) {
    const std::uint64_t key = MakeSettingKey(0U, setting.setting_id);
    if (!slot.settings.contains(key)) {
      slot.settings.emplace(key, std::move(setting));
    }
  };

  seed(ProfileSetting::MakeInt32(setting_id_gamercard_zone, 0, SettingSource::kDefault));
  seed(ProfileSetting::MakeInt32(setting_id_gamer_yaxis_inversion, 0, SettingSource::kDefault));
  seed(ProfileSetting::MakeInt32(setting_id_option_controller_vibration, 1,
                                 SettingSource::kDefault));
  seed(ProfileSetting::MakeInt32(setting_id_gamercard_cred,
                                 static_cast<std::int32_t>(slot.profile.gamerscore),
                                 SettingSource::kDefault));
  seed(ProfileSetting::MakeInt32(setting_id_gamercard_region,
                                 static_cast<std::int32_t>(slot.profile.region),
                                 SettingSource::kDefault));
  seed(ProfileSetting::MakeFloat(setting_id_gamercard_rep, 5.0F, SettingSource::kDefault));
  seed(ProfileSetting::MakeInt32(setting_id_option_voice_muted, 0, SettingSource::kDefault));
  seed(
      ProfileSetting::MakeInt32(setting_id_option_voice_thru_speakers, 0, SettingSource::kDefault));
  seed(ProfileSetting::MakeInt32(setting_id_option_voice_volume, 10, SettingSource::kDefault));
  seed(ProfileSetting::MakeInt32(setting_id_gamercard_titles_played, 1, SettingSource::kDefault));
  seed(ProfileSetting::MakeInt32(setting_id_gamercard_achievements_earned, 0,
                                 SettingSource::kDefault));
  seed(ProfileSetting::MakeInt32(setting_id_gamer_difficulty, 1, SettingSource::kDefault));
  seed(ProfileSetting::MakeInt32(setting_id_gamer_control_sensitivity, 1, SettingSource::kDefault));
  seed(ProfileSetting::MakeInt32(setting_id_gamer_auto_aim, 1, SettingSource::kDefault));
  seed(ProfileSetting::MakeInt32(setting_id_gamer_auto_center, 0, SettingSource::kDefault));
  seed(ProfileSetting::MakeInt32(setting_id_gamer_race_transmission, 0, SettingSource::kDefault));
  seed(
      ProfileSetting::MakeInt32(setting_id_gamer_race_camera_location, 0, SettingSource::kDefault));
  seed(ProfileSetting::MakeInt32(setting_id_gamer_race_brake_control, 0, SettingSource::kDefault));
  seed(ProfileSetting::MakeInt32(setting_id_gamer_race_accelerator_control, 0,
                                 SettingSource::kDefault));
}

ProfileManager::ProfileManager(KernelState* kernel_state, std::filesystem::path profile_root)
    : kernel_state_(kernel_state), profile_root_(std::move(profile_root)) {
  // Slot 0 is signed in locally by default.
  SlotState& slot0 = slots_[0];
  slot0.signed_in = true;
  slot0.profile = MakeDefaultProfile(0U);
  SeedDefaultSettingsLocked(slot0);
  if (!profile_root_.empty()) {
    (void)LoadSlotLocked(slot0);
  }
}

void ProfileManager::SetProfileRoot(std::filesystem::path profile_root) {
  std::scoped_lock lock(mutex_);
  profile_root_ = std::move(profile_root);
  if (profile_root_.empty()) {
    return;
  }
  for (SlotState& slot : slots_) {
    if (slot.signed_in) {
      (void)LoadSlotLocked(slot);
    }
  }
}

std::filesystem::path ProfileManager::profile_root() const {
  std::scoped_lock lock(mutex_);
  return profile_root_;
}

void ProfileManager::SetAchievementUnlockCallback(AchievementUnlockCallback callback) {
  std::scoped_lock lock(mutex_);
  achievement_callback_ = std::move(callback);
}

std::uint32_t ProfileManager::ComputeSignedInMaskLocked() const noexcept {
  std::uint32_t mask = 0U;
  for (std::uint32_t i = 0U; i < max_user_slots; ++i) {
    if (slots_[i].signed_in) {
      mask |= (1U << i);
    }
  }
  return mask;
}

bool ProfileManager::SignIn(std::uint32_t user_index, UserProfile profile) {
  if (user_index >= max_user_slots) {
    return false;
  }
  if (profile.xuid == 0U) {
    profile.xuid = default_offline_xuid_base + static_cast<std::uint64_t>(user_index);
  }
  if (profile.gamertag.empty()) {
    profile.gamertag = MakeDefaultProfile(user_index).gamertag;
  } else if (profile.gamertag.size() > max_gamertag_chars) {
    profile.gamertag.resize(max_gamertag_chars);
  }
  if (profile.sign_in_state == SignInState::kNotSignedIn) {
    profile.sign_in_state = SignInState::kSignedInLocally;
  }

  std::uint32_t signed_in_mask = 0U;
  {
    std::scoped_lock lock(mutex_);
    SlotState& slot = slots_[user_index];
    slot.signed_in = true;
    slot.profile = std::move(profile);
    slot.settings.clear();
    slot.achievements.clear();
    SeedDefaultSettingsLocked(slot);
    if (!profile_root_.empty()) {
      (void)LoadSlotLocked(slot);
    }
    signed_in_mask = ComputeSignedInMaskLocked();
  }

  if (kernel_state_ != nullptr) {
    (void)kernel_state_->BroadcastNotification(x_notify_sys_signin_changed, signed_in_mask);
  }
  return true;
}

bool ProfileManager::SignOut(std::uint32_t user_index) {
  if (user_index >= max_user_slots) {
    return false;
  }

  bool was_signed_in = false;
  std::uint32_t signed_in_mask = 0U;
  {
    std::scoped_lock lock(mutex_);
    SlotState& slot = slots_[user_index];
    was_signed_in = slot.signed_in;
    if (!was_signed_in) {
      return false;
    }
    if (!profile_root_.empty()) {
      (void)SaveSlotLocked(slot);
    }
    slot.signed_in = false;
    slot.profile = UserProfile{};
    slot.profile.sign_in_state = SignInState::kNotSignedIn;
    slot.settings.clear();
    slot.achievements.clear();
    signed_in_mask = ComputeSignedInMaskLocked();
  }

  if (kernel_state_ != nullptr) {
    (void)kernel_state_->BroadcastNotification(x_notify_sys_signin_changed, signed_in_mask);
  }
  return true;
}

bool ProfileManager::IsSignedIn(std::uint32_t user_index) const noexcept {
  if (user_index >= max_user_slots) {
    return false;
  }
  std::scoped_lock lock(mutex_);
  return slots_[user_index].signed_in;
}

SignInState ProfileManager::GetSignInState(std::uint32_t user_index) const noexcept {
  if (user_index >= max_user_slots) {
    return SignInState::kNotSignedIn;
  }
  std::scoped_lock lock(mutex_);
  return slots_[user_index].signed_in ? slots_[user_index].profile.sign_in_state
                                      : SignInState::kNotSignedIn;
}

std::uint32_t ProfileManager::GetSignedInMask() const noexcept {
  std::scoped_lock lock(mutex_);
  return ComputeSignedInMaskLocked();
}

std::optional<UserProfile> ProfileManager::GetProfile(std::uint32_t user_index) const {
  if (user_index >= max_user_slots) {
    return std::nullopt;
  }
  std::scoped_lock lock(mutex_);
  if (!slots_[user_index].signed_in) {
    return std::nullopt;
  }
  return slots_[user_index].profile;
}

std::optional<UserProfile> ProfileManager::GetProfileByXuid(std::uint64_t xuid) const {
  if (xuid == 0U) {
    return std::nullopt;
  }
  std::scoped_lock lock(mutex_);
  for (const SlotState& slot : slots_) {
    if (slot.signed_in && slot.profile.xuid == xuid) {
      return slot.profile;
    }
  }
  return std::nullopt;
}

std::optional<std::uint32_t> ProfileManager::FindUserIndexByXuid(std::uint64_t xuid) const {
  if (xuid == 0U) {
    return std::nullopt;
  }
  std::scoped_lock lock(mutex_);
  for (std::uint32_t i = 0U; i < max_user_slots; ++i) {
    if (slots_[i].signed_in && slots_[i].profile.xuid == xuid) {
      return i;
    }
  }
  return std::nullopt;
}

bool ProfileManager::ReadSetting(std::uint32_t user_index, std::uint32_t title_id,
                                 std::uint32_t setting_id, ProfileSetting* out_setting) const {
  if (user_index >= max_user_slots || out_setting == nullptr) {
    return false;
  }
  std::scoped_lock lock(mutex_);
  const SlotState& slot = slots_[user_index];
  if (!slot.signed_in) {
    return false;
  }

  // Dynamic profile stats override stored values so gamerscore/achievement count stay current.
  if (setting_id == setting_id_gamercard_cred) {
    *out_setting = ProfileSetting::MakeInt32(
        setting_id, static_cast<std::int32_t>(slot.profile.gamerscore), SettingSource::kTitle);
    return true;
  }
  if (setting_id == setting_id_gamercard_achievements_earned) {
    std::int32_t earned = 0;
    for (const auto& [key, ach] : slot.achievements) {
      (void)key;
      if (ach.unlocked) {
        ++earned;
      }
    }
    *out_setting = ProfileSetting::MakeInt32(setting_id, earned, SettingSource::kTitle);
    return true;
  }

  const std::uint64_t key = MakeSettingKey(title_id, setting_id);
  if (const auto it = slot.settings.find(key); it != slot.settings.end()) {
    *out_setting = it->second;
    return true;
  }

  // Unset setting returns kNoValue with the expected type extracted from setting_id.
  ProfileSetting missing{};
  missing.setting_id = setting_id;
  missing.type = DataTypeFromSettingId(setting_id);
  missing.source = SettingSource::kNoValue;
  *out_setting = std::move(missing);
  return true;
}

bool ProfileManager::WriteSetting(std::uint32_t user_index, std::uint32_t title_id,
                                  const ProfileSetting& setting) {
  if (user_index >= max_user_slots) {
    return false;
  }

  std::uint32_t signed_in_mask = 0U;
  {
    std::scoped_lock lock(mutex_);
    SlotState& slot = slots_[user_index];
    if (!slot.signed_in) {
      return false;
    }

    ProfileSetting stored = setting;
    if (stored.type == SettingDataType::kNull) {
      stored.type = DataTypeFromSettingId(stored.setting_id);
    }
    if (stored.source == SettingSource::kNoValue) {
      stored.source = SettingSource::kTitle;
    }

    const std::uint64_t key = MakeSettingKey(title_id, stored.setting_id);
    slot.settings.insert_or_assign(key, std::move(stored));

    if (!profile_root_.empty()) {
      (void)SaveSlotLocked(slot);
    }
    signed_in_mask = ComputeSignedInMaskLocked();
  }

  if (kernel_state_ != nullptr) {
    (void)kernel_state_->BroadcastNotification(x_notify_sys_profile_setting_changed,
                                               signed_in_mask);
  }
  return true;
}

bool ProfileManager::RegisterAchievement(std::uint32_t user_index, AchievementRecord record) {
  if (user_index >= max_user_slots || record.id == 0U) {
    return false;
  }
  std::scoped_lock lock(mutex_);
  SlotState& slot = slots_[user_index];
  if (!slot.signed_in) {
    return false;
  }
  const std::uint64_t key = MakeAchievementKey(record.title_id, record.id);
  const auto existing = slot.achievements.find(key);
  if (existing != slot.achievements.end() && existing->second.unlocked && !record.unlocked) {
    // Preserve prior unlock state when re-registering achievement metadata.
    record.unlocked = true;
    record.unlock_time_filetime = existing->second.unlock_time_filetime;
    record.flags |= achievement_flag_achieved;
  }
  slot.achievements.insert_or_assign(key, std::move(record));
  return true;
}

bool ProfileManager::UnlockAchievement(std::uint32_t user_index, std::uint32_t title_id,
                                       std::uint32_t achievement_id, std::string_view label,
                                       std::uint32_t gamerscore, std::string_view description) {
  if (user_index >= max_user_slots || achievement_id == 0U) {
    return false;
  }

  AchievementRecord unlocked_copy{};
  AchievementUnlockCallback cb_copy;
  bool newly_unlocked = false;

  {
    std::scoped_lock lock(mutex_);
    SlotState& slot = slots_[user_index];
    if (!slot.signed_in) {
      return false;
    }

    const std::uint64_t key = MakeAchievementKey(title_id, achievement_id);
    AchievementRecord& rec = slot.achievements[key];
    if (rec.id == 0U) {
      rec.id = achievement_id;
      rec.title_id = title_id;
      rec.flags = achievement_flag_show_unachieved;
    }
    if (!label.empty()) {
      rec.label = std::string(label);
    } else if (rec.label.empty()) {
      rec.label = "Achievement #" + std::to_string(achievement_id);
    }
    if (!description.empty()) {
      rec.description = std::string(description);
    }
    if (gamerscore > 0U) {
      rec.gamerscore = gamerscore;
    }

    if (!rec.unlocked) {
      rec.unlocked = true;
      rec.flags |= achievement_flag_achieved;
      rec.unlock_time_filetime = base::QueryGuestSystemTime();
      slot.profile.gamerscore += rec.gamerscore;
      newly_unlocked = true;
      unlocked_copy = rec;
      cb_copy = achievement_callback_;
      if (!profile_root_.empty()) {
        (void)SaveSlotLocked(slot);
      }
    }
  }

  if (newly_unlocked) {
    XELLO_LOG_INFO(base::LogCategory::kKernel,
                   "Unlocked achievement {} ('{}', {}G) for user {} title 0x{:08X}",
                   unlocked_copy.id, unlocked_copy.label, unlocked_copy.gamerscore, user_index,
                   unlocked_copy.title_id);
    if (cb_copy) {
      cb_copy(user_index, unlocked_copy);
    }
    if (kernel_state_ != nullptr) {
      (void)kernel_state_->BroadcastNotification(x_notify_live_achievement_unlocked,
                                                 unlocked_copy.id);
    }
  }
  return true;
}

std::vector<AchievementRecord> ProfileManager::GetAchievements(std::uint32_t user_index,
                                                               std::uint32_t title_id) const {
  std::vector<AchievementRecord> out;
  if (user_index >= max_user_slots) {
    return out;
  }
  std::scoped_lock lock(mutex_);
  const SlotState& slot = slots_[user_index];
  if (!slot.signed_in) {
    return out;
  }
  out.reserve(slot.achievements.size());
  for (const auto& [key, rec] : slot.achievements) {
    (void)key;
    if (title_id == 0U || rec.title_id == title_id) {
      out.push_back(rec);
    }
  }
  std::ranges::sort(out, [](const AchievementRecord& a, const AchievementRecord& b) {
    if (a.title_id != b.title_id) {
      return a.title_id < b.title_id;
    }
    return a.id < b.id;
  });
  return out;
}

std::filesystem::path ProfileManager::ProfileFilePathLocked(std::uint64_t xuid) const {
  return profile_root_ / FormatXuidHex(xuid) / "profile.xmgpd";
}

bool ProfileManager::SaveProfileToDisk(std::uint32_t user_index) const {
  if (user_index >= max_user_slots) {
    return false;
  }
  std::scoped_lock lock(mutex_);
  if (!slots_[user_index].signed_in || profile_root_.empty()) {
    return false;
  }
  return SaveSlotLocked(slots_[user_index]);
}

bool ProfileManager::LoadProfileFromDisk(std::uint32_t user_index) {
  if (user_index >= max_user_slots) {
    return false;
  }
  std::scoped_lock lock(mutex_);
  if (!slots_[user_index].signed_in || profile_root_.empty()) {
    return false;
  }
  return LoadSlotLocked(slots_[user_index]);
}

bool ProfileManager::SaveSlotLocked(const SlotState& slot) const {
  if (profile_root_.empty() || !slot.signed_in) {
    return false;
  }
  const std::filesystem::path path = ProfileFilePathLocked(slot.profile.xuid);
  std::error_code ec;
  std::filesystem::create_directories(path.parent_path(), ec);
  if (ec) {
    return false;
  }

  std::ostringstream os(std::ios::binary);
  WriteLeU32(os, gpd_file_magic);
  WriteLeU32(os, gpd_file_version);
  WriteLeU64(os, slot.profile.xuid);
  WriteLeString(os, slot.profile.gamertag);
  WriteLeU32(os, slot.profile.country);
  WriteLeU32(os, slot.profile.language);
  WriteLeU32(os, slot.profile.region);
  WriteLeU32(os, slot.profile.gamerscore);

  WriteLeU32(os, static_cast<std::uint32_t>(slot.settings.size()));
  for (const auto& [key, setting] : slot.settings) {
    WriteLeU64(os, key);
    WriteLeU32(os, setting.setting_id);
    WriteLeU8(os, static_cast<std::uint8_t>(setting.type));
    WriteLeU32(os, static_cast<std::uint32_t>(setting.source));
    WriteLeU32(os, static_cast<std::uint32_t>(setting.int32_value));
    WriteLeU64(os, static_cast<std::uint64_t>(setting.int64_value));
    WriteLeU32(os, std::bit_cast<std::uint32_t>(setting.float_value));
    WriteLeU64(os, std::bit_cast<std::uint64_t>(setting.double_value));
    WriteLeString(os, setting.unicode_value);
    WriteLeU32(os, static_cast<std::uint32_t>(setting.binary_value.size()));
    if (!setting.binary_value.empty()) {
      os.write(reinterpret_cast<const char*>(setting.binary_value.data()),
               static_cast<std::streamsize>(setting.binary_value.size()));
    }
  }

  WriteLeU32(os, static_cast<std::uint32_t>(slot.achievements.size()));
  for (const auto& [key, ach] : slot.achievements) {
    (void)key;
    WriteLeU32(os, ach.id);
    WriteLeU32(os, ach.title_id);
    WriteLeU32(os, ach.image_id);
    WriteLeU32(os, ach.gamerscore);
    WriteLeU32(os, ach.flags);
    WriteLeU64(os, ach.unlock_time_filetime);
    WriteLeU8(os, ach.unlocked ? 1U : 0U);
    WriteLeString(os, ach.label);
    WriteLeString(os, ach.description);
    WriteLeString(os, ach.unachieved_description);
  }

  if (!os) {
    return false;
  }
  const std::string blob = os.str();
  return vfs::WriteHostFileAtomic(
             path, std::span<const std::byte>(reinterpret_cast<const std::byte*>(blob.data()),
                                              blob.size())) == vfs::VfsStatus::kSuccess;
}

bool ProfileManager::LoadSlotLocked(SlotState& slot) const {
  if (profile_root_.empty() || !slot.signed_in) {
    return false;
  }
  const std::filesystem::path path = ProfileFilePathLocked(slot.profile.xuid);
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec)) {
    return false;
  }

  std::ifstream is(path, std::ios::binary);
  if (!is) {
    return false;
  }

  std::uint32_t magic = 0U;
  std::uint32_t version = 0U;
  std::uint64_t xuid = 0U;
  std::string gamertag;
  std::uint32_t country = 0U;
  std::uint32_t language = 0U;
  std::uint32_t region = 0U;
  std::uint32_t gamerscore = 0U;
  if (!ReadLeU32(is, &magic) || magic != gpd_file_magic || !ReadLeU32(is, &version) ||
      version != gpd_file_version || !ReadLeU64(is, &xuid) || !ReadLeString(is, &gamertag, 64U) ||
      !ReadLeU32(is, &country) || !ReadLeU32(is, &language) || !ReadLeU32(is, &region) ||
      !ReadLeU32(is, &gamerscore)) {
    return false;
  }

  std::uint32_t setting_count = 0U;
  if (!ReadLeU32(is, &setting_count) || setting_count > 16384U) {
    return false;
  }

  std::unordered_map<std::uint64_t, ProfileSetting> loaded_settings;
  for (std::uint32_t i = 0U; i < setting_count; ++i) {
    std::uint64_t key = 0U;
    ProfileSetting s{};
    std::uint8_t type_raw = 0U;
    std::uint32_t src_raw = 0U;
    std::uint32_t i32_raw = 0U;
    std::uint64_t i64_raw = 0U;
    std::uint32_t f32_raw = 0U;
    std::uint64_t f64_raw = 0U;
    std::uint32_t bin_len = 0U;
    if (!ReadLeU64(is, &key) || !ReadLeU32(is, &s.setting_id) || !ReadLeU8(is, &type_raw) ||
        !ReadLeU32(is, &src_raw) || !ReadLeU32(is, &i32_raw) || !ReadLeU64(is, &i64_raw) ||
        !ReadLeU32(is, &f32_raw) || !ReadLeU64(is, &f64_raw) ||
        !ReadLeString(is, &s.unicode_value, 4096U) || !ReadLeU32(is, &bin_len) ||
        bin_len > 65536U) {
      return false;
    }
    s.type = static_cast<SettingDataType>(type_raw);
    s.source = static_cast<SettingSource>(src_raw);
    s.int32_value = static_cast<std::int32_t>(i32_raw);
    s.int64_value = static_cast<std::int64_t>(i64_raw);
    s.float_value = std::bit_cast<float>(f32_raw);
    s.double_value = std::bit_cast<double>(f64_raw);
    s.binary_value.resize(bin_len);
    if (bin_len > 0U && !is.read(reinterpret_cast<char*>(s.binary_value.data()),
                                 static_cast<std::streamsize>(bin_len))) {
      return false;
    }
    loaded_settings.insert_or_assign(key, std::move(s));
  }

  std::uint32_t ach_count = 0U;
  if (!ReadLeU32(is, &ach_count) || ach_count > 16384U) {
    return false;
  }

  std::unordered_map<std::uint64_t, AchievementRecord> loaded_achs;
  for (std::uint32_t i = 0U; i < ach_count; ++i) {
    AchievementRecord rec{};
    std::uint8_t unlocked_u8 = 0U;
    if (!ReadLeU32(is, &rec.id) || !ReadLeU32(is, &rec.title_id) || !ReadLeU32(is, &rec.image_id) ||
        !ReadLeU32(is, &rec.gamerscore) || !ReadLeU32(is, &rec.flags) ||
        !ReadLeU64(is, &rec.unlock_time_filetime) || !ReadLeU8(is, &unlocked_u8) ||
        !ReadLeString(is, &rec.label, 512U) || !ReadLeString(is, &rec.description, 1024U) ||
        !ReadLeString(is, &rec.unachieved_description, 1024U)) {
      return false;
    }
    rec.unlocked = (unlocked_u8 != 0U);
    const std::uint64_t key = MakeAchievementKey(rec.title_id, rec.id);
    loaded_achs.insert_or_assign(key, std::move(rec));
  }

  slot.profile.gamertag = std::move(gamertag);
  slot.profile.country = country;
  slot.profile.language = language;
  slot.profile.region = region;
  slot.profile.gamerscore = gamerscore;
  for (auto& [k, v] : loaded_settings) {
    slot.settings.insert_or_assign(k, std::move(v));
  }
  for (auto& [k, v] : loaded_achs) {
    slot.achievements.insert_or_assign(k, std::move(v));
  }
  return true;
}

}  // namespace xello::kernel::xam
