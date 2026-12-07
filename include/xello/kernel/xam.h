// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/base/endian.h"
#include "xello/kernel/content_manager.h"
#include "xello/kernel/profile_manager.h"
#include "xello/kernel/xobject.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xello::kernel {
class KernelState;
}  // namespace xello::kernel

namespace xello::kernel::xam {

// ============================================================================
// Additional Xbox 360 Notification IDs
// ============================================================================

inline constexpr std::uint32_t x_notify_sys_disc_changed = 0x00000016U;
inline constexpr std::uint32_t x_notify_live_achievement_unlocked = 0x02000006U;
inline constexpr std::uint32_t x_e_nui_device_not_connected = 0x83010001U;

// ============================================================================
// Guest-Visible Big-Endian Xbox 360 XAM ABI Structures
// ============================================================================

// Xbox 360 XAM_OVERLAPPED (28 bytes / 0x1C).
struct GuestXamOverlapped {
  base::be<std::uint32_t> result;              // 0x00: NTSTATUS / X_STATUS_PENDING / X_ERROR_*
  base::be<std::uint32_t> length;              // 0x04: bytes / items transferred
  base::be<std::uint32_t> context;             // 0x08: internal / caller context
  base::be<std::uint32_t> event;               // 0x0C: optional KEVENT handle
  base::be<std::uint32_t> completion_routine;  // 0x10: optional guest completion APC
  base::be<std::uint32_t> completion_context;  // 0x14: optional completion context
  base::be<std::uint32_t> extended_error;      // 0x18: extended Win32 / HRESULT error
};
static_assert(sizeof(GuestXamOverlapped) == 0x1CU);
static_assert(std::is_standard_layout_v<GuestXamOverlapped>);
static_assert(std::is_trivially_copyable_v<GuestXamOverlapped>);

// Xbox 360 XINPUT_GAMEPAD (12 bytes).
struct GuestXInputGamepad {
  base::be<std::uint16_t> buttons;
  std::uint8_t left_trigger;
  std::uint8_t right_trigger;
  base::be<std::int16_t> thumb_lx;
  base::be<std::int16_t> thumb_ly;
  base::be<std::int16_t> thumb_rx;
  base::be<std::int16_t> thumb_ry;
};
static_assert(sizeof(GuestXInputGamepad) == 12U);

// Xbox 360 XINPUT_STATE (16 bytes).
struct GuestXInputState {
  base::be<std::uint32_t> packet_number;
  GuestXInputGamepad gamepad;
};
static_assert(sizeof(GuestXInputState) == 16U);

// Xbox 360 XINPUT_VIBRATION (4 bytes).
struct GuestXInputVibration {
  base::be<std::uint16_t> left_motor_speed;
  base::be<std::uint16_t> right_motor_speed;
};
static_assert(sizeof(GuestXInputVibration) == 4U);

// Xbox 360 XINPUT_CAPABILITIES (20 bytes).
struct GuestXInputCapabilities {
  std::uint8_t type;
  std::uint8_t sub_type;
  base::be<std::uint16_t> flags;
  GuestXInputGamepad gamepad;
  GuestXInputVibration vibration;
};
static_assert(sizeof(GuestXInputCapabilities) == 20U);

// Xbox 360 XINPUT_KEYSTROKE (8 bytes).
struct GuestXInputKeystroke {
  base::be<std::uint16_t> virtual_key;
  base::be<std::uint16_t> unicode;
  base::be<std::uint16_t> flags;
  std::uint8_t user_index;
  std::uint8_t hid_code;
};
static_assert(sizeof(GuestXInputKeystroke) == 8U);

// Xbox 360 XUSER_SIGNIN_INFO (40 bytes / 0x28).
struct GuestXUserSigninInfo {
  base::be<std::uint64_t> xuid;
  base::be<std::uint32_t> unk08;
  base::be<std::uint32_t> signin_state;
  base::be<std::uint32_t> unk10;
  base::be<std::uint32_t> unk14;
  char name[16];
};
static_assert(sizeof(GuestXUserSigninInfo) == 0x28U);

// Xbox 360 XUSER_DATA (16 bytes / 0x10).
struct GuestXUserData {
  std::uint8_t type;
  std::uint8_t pad_01[7];
  union {
    base::be<std::int32_t> s32;
    base::be<std::int64_t> s64;
    base::be<double> f64;
    base::be<float> f32;
    struct {
      base::be<std::uint32_t> size;
      base::be<std::uint32_t> ptr;
    } unicode;
    struct {
      base::be<std::uint32_t> size;
      base::be<std::uint32_t> ptr;
    } binary;
    base::be<std::uint64_t> filetime;
  } value;
};
static_assert(sizeof(GuestXUserData) == 0x10U);
static_assert(offsetof(GuestXUserData, value) == 0x08U);

// Xbox 360 XUSER_PROFILE_SETTING (40 bytes / 0x28).
struct GuestXUserProfileSetting {
  base::be<std::uint32_t> source;
  base::be<std::uint32_t> pad_04;
  union {
    base::be<std::uint32_t> user_index;
    base::be<std::uint64_t> xuid;
  } user;
  base::be<std::uint32_t> setting_id;
  base::be<std::uint32_t> pad_14;
  GuestXUserData data;
};
static_assert(sizeof(GuestXUserProfileSetting) == 0x28U);
static_assert(offsetof(GuestXUserProfileSetting, user) == 0x08U);
static_assert(offsetof(GuestXUserProfileSetting, setting_id) == 0x10U);
static_assert(offsetof(GuestXUserProfileSetting, data) == 0x18U);

// Xbox 360 XUSER_READ_PROFILE_SETTING_RESULT (8 bytes).
struct GuestXUserReadProfileSettingsResult {
  base::be<std::uint32_t> settings_count;
  base::be<std::uint32_t> settings_ptr;
};
static_assert(sizeof(GuestXUserReadProfileSettingsResult) == 0x08U);

// Xbox 360 XACHIEVEMENT_DETAILS (40 bytes / 0x28 fixed header; string pointers trail in buffer).
struct GuestXAchievementDetails {
  base::be<std::uint32_t> id;
  base::be<std::uint32_t> label_ptr;
  base::be<std::uint32_t> description_ptr;
  base::be<std::uint32_t> unachieved_ptr;
  base::be<std::uint32_t> image_id;
  base::be<std::uint32_t> gamerscore;
  base::be<std::uint64_t> unlock_time;
  base::be<std::uint32_t> flags;
  base::be<std::uint32_t> pad_24;
};
static_assert(sizeof(GuestXAchievementDetails) == 0x28U);

// Xbox 360 XCONTENT_DATA (308 bytes / 0x134).
struct GuestXContentData {
  base::be<std::uint32_t> device_id;
  base::be<std::uint32_t> content_type;
  base::be<std::uint16_t> display_name[content_max_display_name_chars];
  char file_name[content_max_file_name_chars];
  std::uint8_t padding[2];
};
static_assert(sizeof(GuestXContentData) == 0x134U);

// Xbox 360 XCONTENT_CROSS_TITLE_DATA / XCONTENT_AGGREGATE_DATA (320 bytes / 0x140).
struct GuestXContentAggregateData {
  GuestXContentData content_data;
  base::be<std::uint32_t> title_id;
  base::be<std::uint64_t> xuid;
};
static_assert(sizeof(GuestXContentAggregateData) == 0x140U);
static_assert(offsetof(GuestXContentAggregateData, title_id) == 0x134U);
static_assert(offsetof(GuestXContentAggregateData, xuid) == 0x138U);

// Xbox 360 XDEVICE_DATA (80 bytes / 0x50: 27 UTF-16BE chars + 2 bytes tail pad).
struct GuestXDeviceData {
  base::be<std::uint32_t> device_id;
  base::be<std::uint32_t> device_type;
  base::be<std::uint64_t> total_bytes;
  base::be<std::uint64_t> free_bytes;
  base::be<std::uint16_t> friendly_name[content_max_friendly_name_chars];
  std::uint8_t padding[2];
};
static_assert(sizeof(GuestXDeviceData) == 0x50U);
static_assert(offsetof(GuestXDeviceData, total_bytes) == 0x08U);
static_assert(offsetof(GuestXDeviceData, free_bytes) == 0x10U);
static_assert(offsetof(GuestXDeviceData, friendly_name) == 0x18U);

// Xbox 360 MESSAGEBOX_RESULT (4 bytes).
struct GuestMessageBoxResult {
  base::be<std::uint32_t> button_pressed;
};
static_assert(sizeof(GuestMessageBoxResult) == 4U);

// Xbox 360 XNADDR (36 bytes / 0x24).
struct GuestXnAddr {
  base::be<std::uint32_t> ina;
  base::be<std::uint32_t> ina_online;
  base::be<std::uint16_t> port_online;
  std::uint8_t ab_enet[6];
  std::uint8_t ab_online[20];
};
static_assert(sizeof(GuestXnAddr) == 0x24U);

// Xbox 360 WSADATA (400 bytes / 0x190).
struct GuestWsaData {
  base::be<std::uint16_t> version;
  base::be<std::uint16_t> high_version;
  char description[257];
  char system_status[129];
  base::be<std::uint16_t> max_sockets;
  base::be<std::uint16_t> max_udp_dg;
  std::uint8_t pad_18a[2];
  base::be<std::uint32_t> vendor_info_ptr;
};
static_assert(sizeof(GuestWsaData) == 0x190U);

// Retail Xbox 360 XAM cache file context header (`XamCacheOpenFile` / `XamCacheCloseFile`,
// ordinals 0x02B4 / 0x02B5). Retail titles allocate 0x248-byte zeroed contexts whose leading
// 24 bytes hold the guest handle, cache file type, flags, and 64-bit cache key.
inline constexpr std::size_t xam_cache_file_context_bytes = 0x248U;

struct GuestXamCacheFileHeader {
  base::be<std::uint32_t> handle;     // 0x00: guest kernel handle (0 when closed)
  base::be<std::uint32_t> file_type;  // 0x04: XAM_CACHE_FILE_TYPE (e.g. 0x18)
  base::be<std::uint32_t> flags;      // 0x08: optional flags / status
  base::be<std::uint32_t> reserved;   // 0x0C: alignment / reserved
  base::be<std::uint64_t> key;        // 0x10: 64-bit cache entry key
};
static_assert(sizeof(GuestXamCacheFileHeader) == 0x18U);
static_assert(offsetof(GuestXamCacheFileHeader, file_type) == 0x04U);
static_assert(offsetof(GuestXamCacheFileHeader, key) == 0x10U);
static_assert(std::is_standard_layout_v<GuestXamCacheFileHeader>);
static_assert(std::is_trivially_copyable_v<GuestXamCacheFileHeader>);

// ============================================================================
// Pluggable System UI Dialog Bridge (Headless Auto-Dismiss or Native UI Hook)
// ============================================================================

enum class UiDialogKind : std::uint8_t {
  kMessageBox = 0U,
  kKeyboard = 1U,
  kSignin = 2U,
  kDeviceSelector = 3U,
  kGamerCard = 4U,
  kAchievements = 5U,
  kDirtyDiscError = 6U,
  kFriends = 7U,
  kFriendRequest = 8U,
  kPlayers = 9U,
  kPlayerReview = 10U,
  kMarketplace = 11U,
  kMarketplaceDownload = 12U,
  kMessageCompose = 13U,
  kMessages = 14U,
  kParty = 15U,
  kCommunitySessions = 16U,
  kLiveUpsell = 17U,
  kForcedNameChange = 18U,
};

struct UiDialogRequest {
  UiDialogKind kind = UiDialogKind::kMessageBox;
  std::uint32_t user_index = 0U;
  std::uint32_t flags = 0U;
  std::uint32_t focus_button = 0U;
  std::uint64_t target_xuid = 0U;
  std::string title;
  std::string text;
  std::string default_input;
  std::vector<std::string> buttons;
  std::uint32_t content_type = 0U;
  std::uint64_t total_requested = 0U;
  std::uint32_t entry_point = 0U;
  std::uint64_t offer_id = 0U;
};

struct UiDialogResponse {
  std::uint32_t result_code = x_error_success;
  std::uint32_t selected_button = 0U;
  std::uint32_t selected_device_id = storage_device_id_hdd;
  std::string text_result;
};

using UiDialogCallback = std::function<UiDialogResponse(const UiDialogRequest&)>;

// ============================================================================
// XamConfig & Per-KernelState XamState
// ============================================================================

// Xbox 360 XC_LOCALE_* system locale constants (returned by xam.xex!@1495 / 0x05D7 XGetLocale).
inline constexpr std::uint32_t default_system_locale_us = 36U;  // XC_LOCALE_UNITED_STATES (0x24)

struct XamConfig {
  std::filesystem::path content_root;
  std::filesystem::path profile_root;
  std::vector<std::filesystem::path> dlc_search_dirs;
  std::filesystem::path optional_system_update_dir;
  std::uint32_t license_mask = default_offline_license_mask;
  std::uint32_t language = default_language_english;
  std::uint32_t locale = default_country_us;
  std::uint32_t system_locale = default_system_locale_us;
  UiDialogCallback ui_callback;
};

struct LaunchTitleRequest {
  std::string target_path;
  std::string mount_path;
  std::string command_line;
  std::uint32_t flags = 0U;
  bool is_content_package = false;
  bool requested = false;
};

// Per-KernelState XAM runtime state (automatically torn down on KernelState::Shutdown()).
class XamState {
 public:
  XamState(KernelState* kernel_state, const XamConfig& config);
  ~XamState();

  XamState(const XamState&) = delete;
  XamState& operator=(const XamState&) = delete;
  XamState(XamState&&) = delete;
  XamState& operator=(XamState&&) = delete;

  void Shutdown();

  [[nodiscard]] ProfileManager& profile_manager() noexcept { return profile_manager_; }
  [[nodiscard]] const ProfileManager& profile_manager() const noexcept { return profile_manager_; }

  [[nodiscard]] ContentManager& content_manager() noexcept { return content_manager_; }
  [[nodiscard]] const ContentManager& content_manager() const noexcept { return content_manager_; }

  void SetUiCallback(UiDialogCallback callback);
  [[nodiscard]] UiDialogResponse DispatchUiDialog(const UiDialogRequest& request) const;

  // Launch data & title relaunch state.
  void SetLaunchData(std::vector<std::uint8_t> data);
  [[nodiscard]] std::vector<std::uint8_t> GetLaunchData() const;
  void RecordLaunchTitleRequest(LaunchTitleRequest request);
  [[nodiscard]] LaunchTitleRequest GetLaunchTitleRequest() const;
  void ClearLaunchTitleRequest();

  // Locale, language, UI toast configuration & inactivity state.
  [[nodiscard]] std::uint32_t language() const noexcept {
    return language_.load(std::memory_order_acquire);
  }
  void set_language(std::uint32_t language) noexcept {
    language_.store(language, std::memory_order_release);
  }
  [[nodiscard]] std::uint32_t locale() const noexcept {
    return locale_.load(std::memory_order_acquire);
  }
  void set_locale(std::uint32_t locale) noexcept {
    locale_.store(locale, std::memory_order_release);
  }
  [[nodiscard]] std::uint32_t system_locale() const noexcept {
    return system_locale_.load(std::memory_order_acquire);
  }
  void set_system_locale(std::uint32_t system_locale) noexcept {
    system_locale_.store(system_locale, std::memory_order_release);
  }

  [[nodiscard]] std::uint32_t notify_ui_position() const noexcept {
    return notify_ui_position_.load(std::memory_order_acquire);
  }
  void set_notify_ui_position(std::uint32_t pos) noexcept {
    notify_ui_position_.store(pos, std::memory_order_release);
  }
  [[nodiscard]] std::uint32_t notify_ui_delay_ms() const noexcept {
    return notify_ui_delay_ms_.load(std::memory_order_acquire);
  }
  void set_notify_ui_delay_ms(std::uint32_t ms) noexcept {
    notify_ui_delay_ms_.store(ms, std::memory_order_release);
  }

  [[nodiscard]] bool inactivity_processing_enabled() const noexcept {
    return inactivity_processing_enabled_.load(std::memory_order_acquire);
  }
  void set_inactivity_processing_enabled(bool enabled) noexcept {
    inactivity_processing_enabled_.store(enabled, std::memory_order_release);
  }
  void RecordInactivityReset(std::uint64_t timestamp_ns) noexcept {
    last_activity_timestamp_ns_.store(timestamp_ns, std::memory_order_release);
    inactivity_reset_count_.fetch_add(1U, std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t last_activity_timestamp_ns() const noexcept {
    return last_activity_timestamp_ns_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint64_t inactivity_reset_count() const noexcept {
    return inactivity_reset_count_.load(std::memory_order_acquire);
  }

  [[nodiscard]] bool input_autobind_enabled() const noexcept {
    return input_autobind_enabled_.load(std::memory_order_acquire);
  }
  void set_input_autobind_enabled(bool enabled) noexcept {
    input_autobind_enabled_.store(enabled, std::memory_order_release);
  }

  [[nodiscard]] std::uint32_t background_download_mode() const noexcept {
    return background_download_mode_.load(std::memory_order_acquire);
  }
  void set_background_download_mode(std::uint32_t mode) noexcept {
    background_download_mode_.store(mode, std::memory_order_release);
  }

  // Offline XNet / Winsock state.
  [[nodiscard]] std::int32_t wsa_last_error() const noexcept {
    return wsa_last_error_.load(std::memory_order_acquire);
  }
  void set_wsa_last_error(std::int32_t err) noexcept {
    wsa_last_error_.store(err, std::memory_order_release);
  }
  std::uint32_t IncrementWsaRefCount() noexcept {
    return wsa_ref_count_.fetch_add(1U, std::memory_order_acq_rel) + 1U;
  }
  std::uint32_t DecrementWsaRefCount() noexcept {
    std::uint32_t cur = wsa_ref_count_.load(std::memory_order_acquire);
    while (cur > 0U &&
           !wsa_ref_count_.compare_exchange_weak(cur, cur - 1U, std::memory_order_acq_rel)) {
    }
    return (cur > 0U) ? (cur - 1U) : 0U;
  }
  [[nodiscard]] std::uint32_t wsa_ref_count() const noexcept {
    return wsa_ref_count_.load(std::memory_order_acquire);
  }
  std::uint32_t IncrementXNetRefCount() noexcept {
    return xnet_ref_count_.fetch_add(1U, std::memory_order_acq_rel) + 1U;
  }
  std::uint32_t DecrementXNetRefCount() noexcept {
    std::uint32_t cur = xnet_ref_count_.load(std::memory_order_acquire);
    while (cur > 0U &&
           !xnet_ref_count_.compare_exchange_weak(cur, cur - 1U, std::memory_order_acq_rel)) {
    }
    return (cur > 0U) ? (cur - 1U) : 0U;
  }
  [[nodiscard]] std::uint32_t xnet_ref_count() const noexcept {
    return xnet_ref_count_.load(std::memory_order_acquire);
  }

  // Cached guest ExecutionId struct allocation (owned by kernel heap).
  [[nodiscard]] std::uint32_t cached_execution_id_guest_ptr() const noexcept {
    return cached_execution_id_guest_ptr_.load(std::memory_order_acquire);
  }
  void set_cached_execution_id_guest_ptr(std::uint32_t addr) noexcept {
    cached_execution_id_guest_ptr_.store(addr, std::memory_order_release);
  }

  [[nodiscard]] OptionalSystemAssetsResult optional_system_assets() const {
    std::scoped_lock lock(mutex_);
    return optional_system_assets_;
  }

  // Tracked XamVoiceCreate guest context pointers (released via XamVoiceClose / kernel heap).
  void TrackVoiceContext(std::uint32_t guest_ptr);
  [[nodiscard]] bool ReleaseVoiceContext(std::uint32_t guest_ptr);
  [[nodiscard]] bool HasVoiceContext(std::uint32_t guest_ptr) const;

  // Clean-room per-KernelState XAM cache file tracking (XamCacheOpenFile/CloseFile/Reset).
  struct OpenCacheHandleInfo {
    std::uint32_t file_type = 0U;
    std::uint64_t key = 0ULL;
  };
  struct CacheRuntimeState {
    std::unordered_map<std::uint32_t, OpenCacheHandleInfo> open_handles;
    std::unordered_map<std::uint32_t, std::unordered_set<std::uint64_t>> entries_by_type;
    std::uint32_t reset_count = 0U;
  };

  void TrackCacheHandle(std::uint32_t handle, std::uint32_t file_type, std::uint64_t key);
  bool UntrackCacheHandle(std::uint32_t handle, bool remove_cached_entry = false);
  [[nodiscard]] bool HasOpenCacheHandle(std::uint32_t handle) const;
  [[nodiscard]] std::size_t OpenCacheHandleCount() const;
  [[nodiscard]] std::size_t CachedEntryCount(std::uint32_t file_type) const;
  std::size_t ResetCacheEntries(std::uint32_t file_type);
  [[nodiscard]] std::uint32_t cache_reset_count() const noexcept;

  // Clean-room per-KernelState Xbox 360 Avatar runtime state (1000-byte XAVATAR_METADATA slots).
  static constexpr std::size_t avatar_metadata_bytes = 0x3E8U;
  struct AvatarRuntimeState {
    bool initialized = false;
    std::uint32_t coordinate_system = 0U;
    std::uint32_t init_flags = 0U;
    std::array<std::array<std::uint8_t, avatar_metadata_bytes>, max_user_slots> user_manifests{};
    std::array<bool, max_user_slots> has_custom_manifest{};
    std::uint32_t custom_asset_count = 0U;
    std::uint32_t random_counter = 0U;
  };

  void InitializeAvatar(std::uint32_t coordinate_system, std::uint32_t flags) noexcept;
  void ShutdownAvatar() noexcept;
  [[nodiscard]] bool IsAvatarInitialized() const noexcept;
  void SetAvatarManifest(std::uint32_t user_index,
                         const std::array<std::uint8_t, avatar_metadata_bytes>& manifest) noexcept;
  [[nodiscard]] bool TryGetAvatarManifest(
      std::uint32_t user_index,
      std::array<std::uint8_t, avatar_metadata_bytes>* out_manifest) const noexcept;
  std::uint32_t IncrementAvatarCustomAssetCount() noexcept;
  [[nodiscard]] std::uint32_t NextAvatarRandomSequence() noexcept;

  // Clean-room per-KernelState XMP (app 0xFA) background music & XGI (app 0xFB) offline
  // presence/session state (reset cleanly on XamState::Shutdown()).
  struct XmpRuntimeState {
    std::uint32_t playback_state = 0U;       // 0 = idle/stopped, 1 = playing, 2 = paused
    std::uint32_t playback_controller = 0U;  // 0 = title owns music, 1 = guide/system
    std::uint32_t playback_behavior = 0U;
    float volume = 1.0F;
    std::uint32_t next_playlist_handle = 0x584D5001U;
    std::unordered_set<std::uint32_t> playlist_handles;
  };

  struct XgiRuntimeState {
    std::uint64_t next_session_nonce = 0x58454C4C00000001ULL;
    // Per-user (user_index 0..3) context ID -> uint32_t value & property ID -> raw payload bytes.
    std::array<std::unordered_map<std::uint32_t, std::uint32_t>, max_user_slots> user_contexts;
    std::array<std::unordered_map<std::uint32_t, std::vector<std::uint8_t>>, max_user_slots>
        user_properties;
  };

  [[nodiscard]] std::uint32_t XmpGetPlaybackState() const noexcept;
  void XmpSetPlaybackState(std::uint32_t state) noexcept;
  [[nodiscard]] std::uint32_t XmpGetPlaybackController() const noexcept;
  void XmpSetPlaybackController(std::uint32_t controller) noexcept;
  void XmpSetPlaybackBehavior(std::uint32_t behavior) noexcept;
  [[nodiscard]] float XmpGetVolume() const noexcept;
  void XmpSetVolume(float volume) noexcept;
  [[nodiscard]] std::uint32_t XmpCreatePlaylist();
  bool XmpDeletePlaylist(std::uint32_t playlist_handle);
  [[nodiscard]] bool XmpHasPlaylist(std::uint32_t playlist_handle) const;

  [[nodiscard]] std::uint64_t XgiAllocateSessionNonce() noexcept;
  void XgiSetUserContext(std::uint32_t user_index, std::uint32_t context_id, std::uint32_t value);
  [[nodiscard]] std::optional<std::uint32_t> XgiGetUserContext(std::uint32_t user_index,
                                                               std::uint32_t context_id) const;
  void XgiSetUserProperty(std::uint32_t user_index, std::uint32_t property_id,
                          std::vector<std::uint8_t> data);
  [[nodiscard]] std::optional<std::vector<std::uint8_t>> XgiGetUserProperty(
      std::uint32_t user_index, std::uint32_t property_id) const;

  // Deferred XN_SYS_UI / XOVERLAPPED pacing controls & announcement deduplication (P2-4).
  [[nodiscard]] bool force_async_ui_completion() const noexcept {
    return force_async_ui_completion_.load(std::memory_order_acquire);
  }
  void set_force_async_ui_completion(bool enabled) noexcept {
    force_async_ui_completion_.store(enabled, std::memory_order_release);
  }
  [[nodiscard]] bool ShouldBroadcastSigninChanged(std::uint32_t signed_in_mask) noexcept;
  [[nodiscard]] bool ShouldBroadcastStorageChanged(std::uint32_t device_id) noexcept;
  void ScheduleDeferredUiCompletion(std::uint32_t overlapped_guest_ptr, std::uint32_t delay_ms,
                                    std::function<void(KernelState&)> on_complete);
  bool CancelPendingUiOverlapped(std::uint32_t overlapped_guest_ptr);
  [[nodiscard]] bool HasPendingUiOverlapped(std::uint32_t overlapped_guest_ptr) const;
  [[nodiscard]] bool IsSystemUiActive() const noexcept;
  void NotifyOverlappedCompleted() noexcept;
  void WaitForPendingOverlapped(std::uint32_t overlapped_guest_ptr, std::uint32_t timeout_ms);
  [[nodiscard]] bool HasCustomUiCallback() const noexcept;

 private:
  struct AsyncUiHub;

  KernelState* kernel_state_ = nullptr;
  ProfileManager profile_manager_;
  ContentManager content_manager_;

  mutable std::mutex mutex_;
  UiDialogCallback ui_callback_;
  std::vector<std::uint8_t> launch_data_;
  LaunchTitleRequest launch_title_request_{};
  OptionalSystemAssetsResult optional_system_assets_{};
  std::vector<std::uint32_t> voice_contexts_;
  CacheRuntimeState cache_state_{};
  AvatarRuntimeState avatar_state_{};
  XmpRuntimeState xmp_state_{};
  XgiRuntimeState xgi_state_{};
  std::shared_ptr<AsyncUiHub> async_ui_hub_;
  bool has_announced_signin_mask_ = false;
  std::uint32_t announced_signin_mask_ = 0U;
  bool has_announced_storage_device_ = false;
  std::uint32_t announced_storage_device_id_ = 0U;

  std::atomic<std::uint32_t> language_{default_language_english};
  std::atomic<std::uint32_t> locale_{default_country_us};
  std::atomic<std::uint32_t> system_locale_{default_system_locale_us};
  std::atomic<std::uint32_t> notify_ui_position_{0U};
  std::atomic<std::uint32_t> notify_ui_delay_ms_{0U};
  std::atomic<bool> inactivity_processing_enabled_{true};
  std::atomic<std::uint64_t> last_activity_timestamp_ns_{0U};
  std::atomic<std::uint64_t> inactivity_reset_count_{0U};
  std::atomic<bool> input_autobind_enabled_{true};
  std::atomic<std::uint32_t> background_download_mode_{0U};
  std::atomic<bool> force_async_ui_completion_{false};

  std::atomic<std::int32_t> wsa_last_error_{0};
  std::atomic<std::uint32_t> wsa_ref_count_{0U};
  std::atomic<std::uint32_t> xnet_ref_count_{0U};
  std::atomic<std::uint32_t> cached_execution_id_guest_ptr_{0U};
  std::atomic<bool> shut_down_{false};
};

// ============================================================================
// Top-Level xam.xex Registration & Lifecycle API
// ============================================================================

// Registers all xam.xex HLE ordinals on `ks` and binds a fresh XamState (automatically released
// on KernelState::Shutdown()). Returns the total number of registered xam.xex ordinals.
std::size_t RegisterXamExports(KernelState& ks, const XamConfig& config = {});

// Stops and joins any background PASSIVE_LEVEL XAM task workers for `ks` while A64/Memory are live.
void StopXamTasks(KernelState& ks);

// Explicitly tears down and detaches the XamState bound to `ks` (idempotent).
void ShutdownXam(KernelState& ks);

// Returns the XamState bound to `ks` (auto-creates with defaults if not yet initialized).
[[nodiscard]] XamState& GetXamState(KernelState& ks);
[[nodiscard]] XamState* FindXamState(const KernelState& ks);

// Marks a guest XAM_OVERLAPPED struct pending (ERROR_IO_PENDING) and resets its KEVENT if present.
bool BeginOverlapped(KernelState& ks, std::uint32_t overlapped_guest_ptr);

// Completes a guest XAM_OVERLAPPED struct, signals its KEVENT handle if present, and queues
// completion APC/DPC when a live A64Backend is attached.
void CompleteOverlapped(KernelState& ks, std::uint32_t overlapped_guest_ptr, std::uint32_t result,
                        std::uint32_t extended_error = 0U, std::uint32_t length = 0U,
                        std::uint32_t submitting_thread_id = 0U);

// Per-domain registration entrypoints (called by RegisterXamExports).
std::size_t RegisterXamInputExports(KernelState& ks);
std::size_t RegisterXamUserExports(KernelState& ks);
std::size_t RegisterXamContentExports(KernelState& ks);
std::size_t RegisterXamMiscExports(KernelState& ks);
std::size_t RegisterXamNetExports(KernelState& ks);
std::size_t RegisterXamAvatarExports(KernelState& ks);

}  // namespace xello::kernel::xam
