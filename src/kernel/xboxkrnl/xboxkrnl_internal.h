// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xobject.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xello::kernel::xboxkrnl {

inline constexpr std::size_t xma_context_count = 320U;
inline constexpr std::size_t xaudio_voice_category_count = 8U;

// Synthetic module handles returned by XexGetModuleHandle for built-in HLE OS modules.
inline constexpr std::uint32_t hle_module_handle_xboxkrnl = 0x80000100U;
inline constexpr std::uint32_t hle_module_handle_xam = 0x80000200U;
inline constexpr std::uint32_t hle_module_handle_xbdm = 0x80000300U;

struct PoolAllocationRecord {
  std::uint32_t size = 0U;
  std::uint32_t tag = 0U;
  bool from_virtual_heap = false;
};

struct CriticalSectionHostState {
  // All fields guarded by KernelState::wait_coordinator().mutex() so Shutdown() and
  // RequestTitleTermination() wake blocked waiters cleanly.
  //
  // Contended wait/handoff state paired with the lock-free guest-RAM fast path on aligned RW
  // GuestRtlCriticalSection structs:
  std::int32_t waiter_count = 0;
  bool released_for_waiter = false;
  std::uint64_t generation = 0U;

  // Legacy locked fallback state used strictly when cs_ptr is unaligned or not backed by direct
  // writable guest RAM.
  std::uint32_t fallback_owner_thread_id = 0U;
  std::int32_t fallback_recursion_count = 0;
  std::int32_t fallback_waiter_count = 0;
};

struct RwLockHostState {
  // All fields guarded by KernelState::wait_coordinator().mutex() so Shutdown() and
  // RequestTitleTermination() wake blocked waiters cleanly and exclusive vs shared ownership is
  // tracked strictly host-side (never trusting mutable guest RAM).
  std::uint32_t exclusive_owner_thread_id = 0U;
  std::uint32_t exclusive_recursion = 0U;
  std::uint32_t total_shared_count = 0U;
  std::uint32_t exclusive_waiters = 0U;
  std::unordered_map<std::uint32_t, std::uint32_t> shared_owners;  // thread_id -> recursion
};

struct XmaContextRecord {
  bool allocated = false;
  bool enabled = false;
  std::uint32_t guest_context_ptr = 0U;
  std::uint32_t input_buf0_ptr = 0U;
  std::uint32_t input_buf0_size = 0U;
  std::uint32_t input_buf1_ptr = 0U;
  std::uint32_t input_buf1_size = 0U;
  std::uint32_t input_read_offset = 0U;
  std::uint32_t output_read_offset = 0U;
  std::uint32_t output_write_offset = 0U;
  bool input_buf0_valid = false;
  bool input_buf1_valid = false;
  bool output_buf_valid = false;
  std::uint32_t loop_start = 0U;
  std::uint32_t loop_end = 0U;
  std::uint8_t loop_count = 0U;
  std::uint8_t loop_subframe_end = 0U;
  std::uint8_t loop_subframe_skip = 0U;
};

struct FallbackXenosMmioRegs {
  std::array<std::atomic<std::uint32_t>, 0x20000U / 4U> words{};
};

struct FallbackXmaMmioRegs {
  std::array<std::atomic<std::uint32_t>, 0x10000U / 4U> words{};
};

// Exported kernel variable guest addresses allocated inside KernelState's TLSF heap.
struct ExportedKernelVariables {
  std::uint32_t xbox_krnl_version = 0U;
  std::uint32_t xbox_krnl_base_version = 0U;
  std::uint32_t xbox_hardware_info = 0U;
  std::uint32_t ex_console_game_region = 0U;
  std::uint32_t ex_loaded_command_line = 0U;
  std::uint32_t ex_loaded_image_name = 0U;
  std::uint32_t ke_timestamp_bundle = 0U;
  std::uint32_t ke_cert_monitor_data = 0U;
  std::uint32_t ke_debug_monitor_data = 0U;
  std::uint32_t xex_executable_module_handle = 0U;
  std::uint32_t ex_thread_object_type = 0U;
  std::uint32_t ex_event_object_type = 0U;
  std::uint32_t ex_mutant_object_type = 0U;
  std::uint32_t ex_semaphore_object_type = 0U;
  std::uint32_t ex_timer_object_type = 0U;
  std::uint32_t io_file_object_type = 0U;
  std::uint32_t ob_directory_object_type = 0U;
  std::uint32_t ob_symbolic_link_object_type = 0U;
  std::uint32_t vd_global_device = 0U;
  std::uint32_t vd_global_xam_device = 0U;
  std::uint32_t vd_gpu_clock_in_mhz = 0U;
  std::uint32_t vd_hsio_calibration_lock = 0U;
};

// Per-KernelState xboxkrnl HLE runtime state. Holds strictly lightweight plain-data records
// (never retains ObjectRef<XObject> or owns threads) so repeated Initialize/Shutdown cycles leak
// zero objects and zero handles.
struct XboxkrnlState {
  XboxkrnlState();

  ExportedKernelVariables vars{};

  // Memory pool, encrypted memory, and UserMode `sc` / page-table state.
  std::mutex memory_mutex;
  std::unordered_map<std::uint32_t, PoolAllocationRecord> pool_allocs;
  std::unordered_map<std::uint32_t, std::uint32_t> encrypted_allocs;  // guest_addr -> size
  std::unordered_map<std::uint16_t, std::uint32_t> user_mode_sc_return_pcs;
  std::unordered_set<std::uint32_t> user_mode_scanned_modules;
  std::uint32_t user_mode_page_dir_va = 0U;
  std::vector<std::uint32_t> synced_user_mode_ptes;  // 0x8000 entries for 64 KiB pages < 0x80000000

  // Threading, critical sections, RW locks, host-thread TLS/IRQL fallback.
  std::mutex sync_mutex;
  std::atomic<std::uint32_t> critical_section_entry_count{0U};
  std::unordered_map<std::uint32_t, std::shared_ptr<CriticalSectionHostState>> critical_sections;
  std::unordered_map<std::uint32_t, std::shared_ptr<RwLockHostState>> rw_locks;
  std::unordered_map<std::uint32_t, std::int32_t> thread_priority_class;
  std::unordered_map<std::uint32_t, bool> thread_disable_boost;
  std::unordered_map<std::uint32_t, std::uint32_t> thread_critical_region_depth;
  std::unordered_map<std::uint32_t, std::uint32_t> host_thread_irql;
  std::unordered_map<std::uint64_t, std::uint32_t> host_fallback_tls;  // (tid<<32)|slot -> value
  std::atomic<std::uint32_t> last_bugcheck_code{0U};

  // Video state.
  std::mutex video_mutex;
  std::uint32_t ring_buffer_base = 0U;
  std::uint32_t ring_buffer_log2_size = 0U;
  bool ring_buffer_active = false;
  std::uint32_t ring_buffer_phys_base = 0U;
  std::uint64_t ring_buffer_size_bytes = 0U;
  std::uint32_t system_cmd_buffer_ptr = 0U;
  std::uint32_t system_cmd_buffer_gpu_id_addr = 0U;
  struct GraphicsNotificationEntry {
    std::uint32_t routine = 0U;
    std::uint32_t context = 0U;
    std::uint32_t registration_ptr = 0U;
  };

  std::uint32_t vblank_callback_routine = 0U;
  std::uint32_t vblank_callback_user_data = 0U;
  std::vector<GraphicsNotificationEntry> graphics_notifications;
  bool fallback_xenos_mmio_registered = false;
  std::shared_ptr<FallbackXenosMmioRegs> fallback_xenos_mmio_regs;

  // Audio & XMA state.
  std::mutex audio_mutex;
  std::array<float, xaudio_voice_category_count> voice_category_volumes{};
  std::unordered_map<std::uint32_t, std::uint32_t> audio_client_context_cells;
  bool audio_ducker_enabled = false;
  float audio_ducker_level = 0.0F;
  float audio_ducker_threshold = 0.0F;
  std::uint16_t audio_ducker_attack_time_ms = 50U;
  std::uint16_t audio_ducker_release_time_ms = 200U;
  std::uint16_t audio_ducker_hold_time_ms = 100U;
  std::array<XmaContextRecord, xma_context_count> xma_contexts{};
  std::unordered_map<std::uint32_t, std::uint32_t> xma_ptr_to_index;
  bool fallback_xma_mmio_registered = false;
  std::shared_ptr<FallbackXmaMmioRegs> fallback_xma_mmio_regs;

  // IO completion packet queues keyed by event handle (pure POD, no ObjectRef retained).
  struct IoCompletionPacket {
    std::uint32_t key_context = 0U;
    std::uint32_t apc_context = 0U;
    std::uint32_t io_status = 0U;
    std::uint32_t io_information = 0U;
  };
  std::mutex io_completion_mutex;
  std::unordered_map<std::uint32_t, std::deque<IoCompletionPacket>> io_completions;
  std::uint32_t fsc_cache_element_count = 16U;

  // XConfig, module handles, notifications, cached XEX header fields.
  std::mutex misc_mutex;
  std::unordered_map<std::uint32_t, std::vector<std::uint8_t>> xconfig_settings;
  std::vector<std::uint32_t> title_terminate_notifs;
  std::vector<std::uint32_t> thread_notifs;
  std::unordered_map<std::uint32_t, std::string> module_handle_to_name;
  std::unordered_map<std::string, std::uint32_t> module_name_to_handle;
  std::unordered_map<std::string, std::uint16_t> module_tls_indices;
  std::uint16_t next_dll_tls_index = 1U;
  std::uint32_t next_module_handle = 0x80000400U;
  std::unordered_map<const XexModule*, std::uint32_t> cached_xex_exec_info_ptrs;
  std::unordered_map<const XexModule*, std::uint32_t> cached_xex_tls_info_ptrs;
  std::unordered_set<const XexModule*> dll_main_initialized_modules;
};

// Returns (or creates) the XboxkrnlState associated with `ks`.
[[nodiscard]] std::shared_ptr<XboxkrnlState> GetXboxkrnlState(KernelState& ks);

// Resets and replaces the XboxkrnlState for `ks` (called by RegisterXboxkrnlExports).
[[nodiscard]] std::shared_ptr<XboxkrnlState> ResetXboxkrnlState(KernelState& ks);

// Shared helpers used across translation units.
[[nodiscard]] std::optional<std::uint64_t> ReadNtTimeoutNs(const memory::Memory& mem,
                                                           std::uint32_t timeout_ptr) noexcept;
[[nodiscard]] ObjectRef<XObject> ResolveKernelDispatcherObject(KernelState& ks,
                                                               std::uint32_t guest_ptr);
[[nodiscard]] std::string ResolveObjectAttributesName(const memory::Memory& mem,
                                                      std::uint32_t obj_attr_ptr);
[[nodiscard]] std::uint32_t ObjectTypeToGuestTypePtr(const XboxkrnlState& state,
                                                     ObjectType type) noexcept;
[[nodiscard]] std::optional<ObjectType> GuestTypePtrToObjectType(const XboxkrnlState& state,
                                                                 std::uint32_t type_ptr) noexcept;
[[nodiscard]] std::string FormatGuestPrintf(const memory::Memory& mem,
                                            const cpu::ppc::PPCContext& ctx,
                                            std::uint32_t fmt_guest_ptr,
                                            std::uint32_t first_vararg_index);
void WriteGuestIoStatus(memory::Memory& mem, std::uint32_t io_status_ptr, std::uint32_t status,
                        std::uint32_t information);
void UnregisterFallbackXenosMmio(KernelState& ks, const std::shared_ptr<XboxkrnlState>& state);
void UnregisterFallbackXmaMmio(KernelState& ks, const std::shared_ptr<XboxkrnlState>& state);

}  // namespace xello::kernel::xboxkrnl
