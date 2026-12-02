// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace xello::kernel {
class KernelState;
}  // namespace xello::kernel

namespace xello::kernel::xam {

// ============================================================================
// Xbox 360 Local User Profile Constants & Data Types
// ============================================================================

inline constexpr std::uint32_t max_user_slots = 4U;
inline constexpr std::uint32_t user_index_any = 0x000000FFU;
inline constexpr std::uint32_t user_index_none = 0x000000FEU;

// Offline Xbox Live-capable XUID base (0x0009... online-compatible XUID namespace so retail
// titles requiring Live-capable XUIDs for DLC/car packs — e.g. Forza 4 Disc 2 & Halo 4 Disc 2 —
// unlock cleanly in offline play).
inline constexpr std::uint64_t default_offline_xuid_base = 0x0009000000000001ULL;
inline constexpr std::uint32_t x_user_info_flag_live_enabled = 0x00000001U;
inline constexpr std::string_view default_gamertag = "XelloPlayer";
inline constexpr std::size_t max_gamertag_chars = 15U;

[[nodiscard]] constexpr bool IsOnlineCapableXuid(std::uint64_t xuid) noexcept {
  return (xuid >> 48U) == 0x0009ULL;
}

inline constexpr std::uint32_t default_country_us = 103U;
inline constexpr std::uint32_t default_language_english = 1U;
inline constexpr std::uint32_t default_region_all = 0x00FFU;

// Standard Xbox 360 sign-in states (eXUserSigninState_*).
enum class SignInState : std::uint32_t {
  kNotSignedIn = 0U,
  kSignedInLocally = 1U,
  kSignedInToLive = 2U,
};

// Standard Xbox 360 XUSER_DATA_TYPE_* discriminators.
enum class SettingDataType : std::uint8_t {
  kContext = 0U,
  kInt32 = 1U,
  kInt64 = 2U,
  kDouble = 3U,
  kUnicode = 4U,
  kFloat = 5U,
  kBinary = 6U,
  kDateTime = 7U,
  kNull = 0xFFU,
};

// Standard Xbox 360 XSOURCE_* profile setting provenance values.
enum class SettingSource : std::uint32_t {
  kNoValue = 0U,
  kDefault = 1U,
  kTitle = 2U,
  kPermissionDenied = 3U,
};

// Standard Xbox 360 membership tier values.
enum class MembershipTier : std::uint32_t {
  kNone = 0U,
  kSilver = 3U,
  kGold = 6U,
  kFamilyGold = 9U,
};

// Common Xbox 360 profile setting IDs (type encoded in bits [27:24]).
inline constexpr std::uint32_t setting_id_gamercard_zone = 0x10040001U;
inline constexpr std::uint32_t setting_id_gamer_yaxis_inversion = 0x10040002U;
inline constexpr std::uint32_t setting_id_option_controller_vibration = 0x10040003U;
inline constexpr std::uint32_t setting_id_gamercard_cred = 0x10040006U;
inline constexpr std::uint32_t setting_id_gamercard_region = 0x10040007U;
inline constexpr std::uint32_t setting_id_gamercard_rep = 0x5004000BU;
inline constexpr std::uint32_t setting_id_option_voice_muted = 0x1004000CU;
inline constexpr std::uint32_t setting_id_option_voice_thru_speakers = 0x1004000DU;
inline constexpr std::uint32_t setting_id_option_voice_volume = 0x1004000EU;
inline constexpr std::uint32_t setting_id_gamercard_titles_played = 0x10040012U;
inline constexpr std::uint32_t setting_id_gamercard_achievements_earned = 0x10040013U;
inline constexpr std::uint32_t setting_id_gamer_difficulty = 0x10040015U;
inline constexpr std::uint32_t setting_id_gamer_control_sensitivity = 0x10040018U;
inline constexpr std::uint32_t setting_id_gamer_auto_aim = 0x10040022U;
inline constexpr std::uint32_t setting_id_gamer_auto_center = 0x10040023U;
inline constexpr std::uint32_t setting_id_gamer_race_transmission = 0x1004001AU;
inline constexpr std::uint32_t setting_id_gamer_race_camera_location = 0x1004001BU;
inline constexpr std::uint32_t setting_id_gamer_race_brake_control = 0x1004001CU;
inline constexpr std::uint32_t setting_id_gamer_race_accelerator_control = 0x1004001DU;
inline constexpr std::uint32_t setting_id_title_specific1 = 0x63E83FFFU;
inline constexpr std::uint32_t setting_id_title_specific2 = 0x63E83FFEU;
inline constexpr std::uint32_t setting_id_title_specific3 = 0x63E83FFDU;

// Achievement flag bitmasks matching Xbox 360 XACHIEVEMENT_DETAILS.
inline constexpr std::uint32_t achievement_flag_show_unachieved = 0x00000008U;
inline constexpr std::uint32_t achievement_flag_achieved_online = 0x00010000U;
inline constexpr std::uint32_t achievement_flag_achieved = 0x00020000U;

// Extracts the SettingDataType encoded in bits [31:28] of an Xbox 360 setting ID.
[[nodiscard]] constexpr SettingDataType DataTypeFromSettingId(std::uint32_t setting_id) noexcept {
  const auto nibble = static_cast<std::uint8_t>((setting_id >> 28U) & 0x0FU);
  switch (nibble) {
    case 0U:
      return SettingDataType::kContext;
    case 1U:
      return SettingDataType::kInt32;
    case 2U:
      return SettingDataType::kInt64;
    case 3U:
      return SettingDataType::kDouble;
    case 4U:
      return SettingDataType::kUnicode;
    case 5U:
      return SettingDataType::kFloat;
    case 6U:
      return SettingDataType::kBinary;
    case 7U:
      return SettingDataType::kDateTime;
    default:
      return SettingDataType::kNull;
  }
}

// Returns true if `setting_id` is a title-specific profile setting (`[S7-KRN-06]`):
// matches the 3 title-specific slots (`0x3FFD..0x3FFF`) across ANY XDK data-type nibble
// (bits [31:28]) and max-size field (bits [27:16]), as well as the title-specific flag bit 14.
[[nodiscard]] constexpr bool IsTitleSpecificSetting(std::uint32_t setting_id) noexcept {
  const std::uint32_t low = setting_id & 0x3FFFU;
  return (low >= 0x3FFDU && low <= 0x3FFFU) || ((setting_id & 0x00004000U) != 0U);
}

struct ProfileSetting {
  std::uint32_t setting_id = 0U;
  SettingDataType type = SettingDataType::kNull;
  SettingSource source = SettingSource::kNoValue;
  std::int32_t int32_value = 0;
  std::int64_t int64_value = 0;
  float float_value = 0.0F;
  double double_value = 0.0;
  std::string unicode_value;
  std::vector<std::uint8_t> binary_value;

  [[nodiscard]] static ProfileSetting MakeInt32(std::uint32_t id, std::int32_t value,
                                                SettingSource src = SettingSource::kTitle) {
    ProfileSetting s{};
    s.setting_id = id;
    s.type = SettingDataType::kInt32;
    s.source = src;
    s.int32_value = value;
    return s;
  }

  [[nodiscard]] static ProfileSetting MakeInt64(std::uint32_t id, std::int64_t value,
                                                SettingSource src = SettingSource::kTitle) {
    ProfileSetting s{};
    s.setting_id = id;
    s.type = SettingDataType::kInt64;
    s.source = src;
    s.int64_value = value;
    return s;
  }

  [[nodiscard]] static ProfileSetting MakeFloat(std::uint32_t id, float value,
                                                SettingSource src = SettingSource::kTitle) {
    ProfileSetting s{};
    s.setting_id = id;
    s.type = SettingDataType::kFloat;
    s.source = src;
    s.float_value = value;
    return s;
  }

  [[nodiscard]] static ProfileSetting MakeDouble(std::uint32_t id, double value,
                                                 SettingSource src = SettingSource::kTitle) {
    ProfileSetting s{};
    s.setting_id = id;
    s.type = SettingDataType::kDouble;
    s.source = src;
    s.double_value = value;
    return s;
  }

  [[nodiscard]] static ProfileSetting MakeUnicode(std::uint32_t id, std::string value,
                                                  SettingSource src = SettingSource::kTitle) {
    ProfileSetting s{};
    s.setting_id = id;
    s.type = SettingDataType::kUnicode;
    s.source = src;
    s.unicode_value = std::move(value);
    return s;
  }

  [[nodiscard]] static ProfileSetting MakeBinary(std::uint32_t id, std::vector<std::uint8_t> value,
                                                 SettingSource src = SettingSource::kTitle) {
    ProfileSetting s{};
    s.setting_id = id;
    s.type = SettingDataType::kBinary;
    s.source = src;
    s.binary_value = std::move(value);
    return s;
  }
};

struct AchievementRecord {
  std::uint32_t id = 0U;
  std::uint32_t title_id = 0U;
  std::uint32_t image_id = 0U;
  std::uint32_t gamerscore = 0U;
  std::uint32_t flags = achievement_flag_show_unachieved;
  std::uint64_t unlock_time_filetime = 0U;
  std::string label;
  std::string description;
  std::string unachieved_description;
  bool unlocked = false;
};

struct UserProfile {
  std::uint64_t xuid = default_offline_xuid_base;
  std::string gamertag{default_gamertag};
  SignInState sign_in_state = SignInState::kSignedInLocally;
  std::uint32_t country = default_country_us;
  std::uint32_t language = default_language_english;
  std::uint32_t region = default_region_all;
  std::uint32_t gamerscore = 0U;
  MembershipTier membership_tier = MembershipTier::kSilver;
};

using AchievementUnlockCallback =
    std::function<void(std::uint32_t user_index, const AchievementRecord& achievement)>;

// Manages up to 4 local offline Xbox 360 profiles, GPD key-value setting persistence,
// local achievement unlock storage, and XNotify sign-in / setting / achievement broadcasts.
class ProfileManager {
 public:
  explicit ProfileManager(KernelState* kernel_state = nullptr,
                          std::filesystem::path profile_root = {});
  ~ProfileManager() = default;

  ProfileManager(const ProfileManager&) = delete;
  ProfileManager& operator=(const ProfileManager&) = delete;
  ProfileManager(ProfileManager&&) = delete;
  ProfileManager& operator=(ProfileManager&&) = delete;

  // Configures an optional host directory for persistent GPD setting & achievement storage.
  void SetProfileRoot(std::filesystem::path profile_root);
  [[nodiscard]] std::filesystem::path profile_root() const;

  void SetAchievementUnlockCallback(AchievementUnlockCallback callback);

  // Signs a profile into slot `user_index` (0..3) and broadcasts XN_SYS_SIGNINCHANGED.
  bool SignIn(std::uint32_t user_index, UserProfile profile);

  // Signs out slot `user_index` (0..3) and broadcasts XN_SYS_SIGNINCHANGED.
  bool SignOut(std::uint32_t user_index);

  [[nodiscard]] bool IsSignedIn(std::uint32_t user_index) const noexcept;
  [[nodiscard]] SignInState GetSignInState(std::uint32_t user_index) const noexcept;
  [[nodiscard]] std::uint32_t GetSignedInMask() const noexcept;

  [[nodiscard]] std::optional<UserProfile> GetProfile(std::uint32_t user_index) const;
  [[nodiscard]] std::optional<UserProfile> GetProfileByXuid(std::uint64_t xuid) const;
  [[nodiscard]] std::optional<std::uint32_t> FindUserIndexByXuid(std::uint64_t xuid) const;

  // GPD key-value setting reads/writes (title_id scopes title-specific settings).
  [[nodiscard]] bool ReadSetting(std::uint32_t user_index, std::uint32_t title_id,
                                 std::uint32_t setting_id, ProfileSetting* out_setting) const;
  bool WriteSetting(std::uint32_t user_index, std::uint32_t title_id,
                    const ProfileSetting& setting);

  // Local achievement registration, unlock, and enumeration.
  bool RegisterAchievement(std::uint32_t user_index, AchievementRecord record);
  bool UnlockAchievement(std::uint32_t user_index, std::uint32_t title_id,
                         std::uint32_t achievement_id, std::string_view label = {},
                         std::uint32_t gamerscore = 0U, std::string_view description = {});
  [[nodiscard]] std::vector<AchievementRecord> GetAchievements(std::uint32_t user_index,
                                                               std::uint32_t title_id = 0U) const;

  // Explicit persistence helpers (called automatically on WriteSetting / UnlockAchievement
  // whenever `profile_root_` is non-empty).
  bool SaveProfileToDisk(std::uint32_t user_index) const;
  bool LoadProfileFromDisk(std::uint32_t user_index);

  [[nodiscard]] static UserProfile MakeDefaultProfile(std::uint32_t user_index);

 private:
  struct SlotState {
    bool signed_in = false;
    UserProfile profile{};
    // Keyed by (effective_title_id << 32) | setting_id.
    std::unordered_map<std::uint64_t, ProfileSetting> settings;
    // Keyed by (title_id << 32) | achievement_id.
    std::unordered_map<std::uint64_t, AchievementRecord> achievements;
  };

  [[nodiscard]] static constexpr std::uint64_t MakeSettingKey(std::uint32_t title_id,
                                                              std::uint32_t setting_id) noexcept {
    const std::uint32_t scope = IsTitleSpecificSetting(setting_id) ? title_id : 0U;
    return (static_cast<std::uint64_t>(scope) << 32U) | static_cast<std::uint64_t>(setting_id);
  }

  [[nodiscard]] static constexpr std::uint64_t MakeAchievementKey(
      std::uint32_t title_id, std::uint32_t achievement_id) noexcept {
    return (static_cast<std::uint64_t>(title_id) << 32U) |
           static_cast<std::uint64_t>(achievement_id);
  }

  static void SeedDefaultSettingsLocked(SlotState& slot);
  [[nodiscard]] std::filesystem::path ProfileFilePathLocked(std::uint64_t xuid) const;
  bool SaveSlotLocked(const SlotState& slot) const;
  bool LoadSlotLocked(SlotState& slot) const;
  [[nodiscard]] std::uint32_t ComputeSignedInMaskLocked() const noexcept;

  KernelState* kernel_state_ = nullptr;
  mutable std::mutex mutex_;
  std::filesystem::path profile_root_;
  std::array<SlotState, max_user_slots> slots_{};
  AchievementUnlockCallback achievement_callback_;
};

}  // namespace xello::kernel::xam
