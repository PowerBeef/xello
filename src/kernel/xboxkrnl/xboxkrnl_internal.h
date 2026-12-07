// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/gpu/common/graphics_system.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xobject.h"
#include "xello/memory/memory.h"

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
  WaiterNode* handoff_waiter = nullptr;
  std::uint64_t generation = 0U;

  // Legacy locked fallback state used strictly when cs_ptr is unaligned or not backed by direct
  // writable guest RAM.
  std::uint32_t fallback_owner_thread_id = 0U;
  std::int32_t fallback_recursion_count = 0;
  std::int32_t fallback_waiter_count = 0;
  WaiterNode* fallback_handoff_waiter = nullptr;
};

struct RwLockHostState {
  // All fields guarded by KernelState::wait_coordinator().mutex() so Shutdown() and
  // RequestTitleTermination() wake blocked waiters cleanly and exclusive vs shared ownership is
  // tracked strictly host-side (never trusting mutable guest RAM).
  std::uint32_t exclusive_owner_thread_id = 0U;
  std::uint32_t exclusive_recursion = 0U;
  std::uint32_t total_shared_count = 0U;
  std::uint32_t exclusive_waiters = 0U;
  WaiterNode* exclusive_handoff_waiter = nullptr;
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

struct EncryptedAllocRecord {
  std::uint32_t size = 0U;
  std::uint32_t region_type = 0U;
};

struct UserModeFpuSnapshot {
  std::uint32_t trap_iar = 0U;
  std::uint32_t trap_sp = 0U;
  std::uint32_t fpscr = 0U;
  std::uint32_t vscr = 0U;
  std::array<double, cpu::ppc::num_fprs> f{};
  std::array<cpu::ppc::Vec128, cpu::ppc::num_vrs> v{};
};

struct TitleTerminateNotificationEntry {
  std::uint32_t registration_ptr = 0U;
  std::uint32_t routine = 0U;
  std::uint32_t priority = 0U;
};

struct ThreadNotificationEntry {
  std::uint32_t registration_ptr = 0U;
  std::uint32_t routine = 0U;
};

// Per-KernelState xboxkrnl HLE runtime state. Holds strictly lightweight plain-data records
// (never retains ObjectRef<XObject> or owns threads) so repeated Initialize/Shutdown cycles leak
// zero objects and zero handles.
struct XboxkrnlState {
  XboxkrnlState();

  ExportedKernelVariables vars{};

  // Memory pool, encrypted memory, and UserMode `sc` / page-table / FPU+VMX snapshot state.
  std::mutex memory_mutex;
  std::unordered_map<std::uint32_t, PoolAllocationRecord> pool_allocs;
  std::unordered_map<std::uint32_t, EncryptedAllocRecord> encrypted_allocs;  // guest_addr -> record
  std::unordered_map<std::uint16_t, std::uint32_t> user_mode_sc_return_pcs;
  std::unordered_set<std::uint32_t> user_mode_scanned_modules;
  std::uint32_t user_mode_page_dir_va = 0U;
  std::vector<std::uint32_t> synced_user_mode_ptes;  // 0x8000 entries for 64 KiB pages < 0x80000000
  // Bounded per-thread UserMode FPU+VMX trap history (up to 8 entries/thread) so
  // KeContextFromKframes restores exact UserMode FPRs/VRs even across nested KeEnterUserMode calls.
  std::unordered_map<std::uint32_t, std::deque<UserModeFpuSnapshot>> user_mode_fpu_snapshots;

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
  gpu::DisplayMode fallback_display_mode{};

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
  std::uint32_t xma_context_table_va = 0U;
  bool owns_xma_context_table = false;
  bool fallback_xma_mmio_registered = false;
  std::shared_ptr<FallbackXmaMmioRegs> fallback_xma_mmio_regs;

  // IO completion packet queues keyed by underlying XEvent* identity (pure POD, no ObjectRef
  // retained — supports NtDuplicateObject sharing and cleans up on last NtClose).
  struct IoCompletionPacket {
    std::uint32_t key_context = 0U;
    std::uint32_t apc_context = 0U;
    std::uint32_t io_status = 0U;
    std::uint32_t io_information = 0U;
  };
  struct IoCompletionPortState {
    std::deque<IoCompletionPacket> packets;
    std::uint32_t max_concurrency = 0U;
    bool closed = false;
  };
  std::mutex io_completion_mutex;
  std::unordered_map<const void*, IoCompletionPortState> io_completions;
  std::uint32_t fsc_cache_element_count = 16U;

  // XConfig, module handles, notifications, cached XEX header fields.
  std::mutex misc_mutex;
  std::unordered_map<std::uint32_t, std::vector<std::uint8_t>> xconfig_settings;
  std::vector<TitleTerminateNotificationEntry> title_terminate_notifs;
  bool title_terminate_invoked = false;
  std::vector<ThreadNotificationEntry> thread_notifs;
  std::uint32_t next_etx_reg_handle = 0x45545801U;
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

// LDI (LZX Decompression Interface) & camera device request handlers (xboxkrnl_ldi.cc).
void LDIResetDecompression(KernelState& ks, cpu::ppc::PPCContext& ctx);
void LDICreateDecompression(KernelState& ks, cpu::ppc::PPCContext& ctx);
void LDIDecompress(KernelState& ks, cpu::ppc::PPCContext& ctx);
void LDIDestroyDecompression(KernelState& ks, cpu::ppc::PPCContext& ctx);
void PsCamDeviceRequest(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ResetXboxkrnlLdiState(KernelState& ks);
void ShutdownXboxkrnlLdiState(KernelState& ks);

[[nodiscard]] inline bool IsGuestRangeMapped(const memory::Memory& mem, std::uint32_t guest_addr,
                                             std::uint32_t size) noexcept {
  if (!mem.IsInitialized() || size == 0U) {
    return false;
  }
  const std::uint64_t end =
      static_cast<std::uint64_t>(guest_addr) + static_cast<std::uint64_t>(size);
  if (end > 0x100000000ULL || memory::Memory::OverlapsMmioWindow(guest_addr, size)) {
    return false;
  }
  std::uint64_t page = static_cast<std::uint64_t>(guest_addr) & ~0xFFFULL;
  while (page < end) {
    if (mem.shadow_page_table().LoadAddress(static_cast<std::uint32_t>(page)).Access() ==
        memory::PageAccess::kNoAccess) {
      return false;
    }
    page += memory::guest_page_size_4k;
  }
  return true;
}

[[nodiscard]] inline bool IsGuestRangeReadable(const memory::Memory& mem, std::uint32_t guest_addr,
                                               std::uint32_t size) noexcept {
  if (!mem.IsInitialized() || guest_addr == 0U || size == 0U) {
    return false;
  }
  const std::uint64_t end =
      static_cast<std::uint64_t>(guest_addr) + static_cast<std::uint64_t>(size);
  if (end > 0x100000000ULL || memory::Memory::OverlapsMmioWindow(guest_addr, size)) {
    return false;
  }
  std::uint64_t page = static_cast<std::uint64_t>(guest_addr) & ~0xFFFULL;
  while (page < end) {
    if (!mem.shadow_page_table().LoadAddress(static_cast<std::uint32_t>(page)).IsReadable()) {
      return false;
    }
    page += memory::guest_page_size_4k;
  }
  return true;
}

[[nodiscard]] inline bool IsGuestRangeWritable(const memory::Memory& mem, std::uint32_t guest_addr,
                                               std::uint32_t size) noexcept {
  if (!mem.IsInitialized() || guest_addr == 0U || size == 0U) {
    return false;
  }
  const std::uint64_t end =
      static_cast<std::uint64_t>(guest_addr) + static_cast<std::uint64_t>(size);
  if (end > 0x100000000ULL || memory::Memory::OverlapsMmioWindow(guest_addr, size)) {
    return false;
  }
  std::uint64_t page = static_cast<std::uint64_t>(guest_addr) & ~0xFFFULL;
  while (page < end) {
    if (!mem.shadow_page_table().LoadAddress(static_cast<std::uint32_t>(page)).IsWritable()) {
      return false;
    }
    page += memory::guest_page_size_4k;
  }
  return true;
}

}  // namespace xello::kernel::xboxkrnl
