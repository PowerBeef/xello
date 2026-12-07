// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/base/endian.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/kernel/kernel_state.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace xello::kernel::xboxkrnl {

// ============================================================================
// Additional Xbox 360 / NT Status Codes Used Across xboxkrnl.exe
// ============================================================================

inline constexpr std::uint32_t x_status_object_name_exists = 0x40000000U;
inline constexpr std::uint32_t x_status_buffer_overflow = 0x80000005U;
inline constexpr std::uint32_t x_status_no_more_files = 0x80000006U;
inline constexpr std::uint32_t x_status_info_length_mismatch = 0xC0000004U;
inline constexpr std::uint32_t x_status_access_violation = 0xC0000005U;
inline constexpr std::uint32_t x_status_invalid_info_class = 0xC0000003U;
inline constexpr std::uint32_t x_status_conflicting_addresses = 0xC0000018U;
inline constexpr std::uint32_t x_status_object_path_not_found = 0xC000003AU;
inline constexpr std::uint32_t x_status_invalid_image_format = 0xC000007BU;
inline constexpr std::uint32_t x_status_not_supported = 0xC00000BBU;
inline constexpr std::uint32_t x_status_not_same_device = 0xC00000D4U;
inline constexpr std::uint32_t x_status_file_is_a_directory = 0xC00000BAU;
inline constexpr std::uint32_t x_status_not_a_directory = 0xC0000103U;
inline constexpr std::uint32_t x_status_entrypoint_not_found = 0xC0000139U;
inline constexpr std::uint32_t x_status_not_found = 0xC0000225U;

// ============================================================================
// NT Virtual / Physical Memory Flags & Page Protections
// ============================================================================

inline constexpr std::uint32_t x_mem_commit = 0x00001000U;
inline constexpr std::uint32_t x_mem_reserve = 0x00002000U;
inline constexpr std::uint32_t x_mem_decommit = 0x00004000U;
inline constexpr std::uint32_t x_mem_release = 0x00008000U;
inline constexpr std::uint32_t x_mem_free = 0x00010000U;
inline constexpr std::uint32_t x_mem_private = 0x00020000U;
inline constexpr std::uint32_t x_mem_reset = 0x00080000U;
inline constexpr std::uint32_t x_mem_top_down = 0x00100000U;
inline constexpr std::uint32_t x_mem_nozero = 0x00800000U;
inline constexpr std::uint32_t x_mem_large_pages = 0x20000000U;
inline constexpr std::uint32_t x_mem_16mb_pages = 0x80000000U;

inline constexpr std::uint32_t x_page_noaccess = 0x00000001U;
inline constexpr std::uint32_t x_page_readonly = 0x00000002U;
inline constexpr std::uint32_t x_page_readwrite = 0x00000004U;
inline constexpr std::uint32_t x_page_writecopy = 0x00000008U;
inline constexpr std::uint32_t x_page_execute = 0x00000010U;
inline constexpr std::uint32_t x_page_execute_read = 0x00000020U;
inline constexpr std::uint32_t x_page_execute_readwrite = 0x00000040U;
inline constexpr std::uint32_t x_page_execute_writecopy = 0x00000080U;
inline constexpr std::uint32_t x_page_guard = 0x00000100U;
inline constexpr std::uint32_t x_page_nocache = 0x00000200U;
inline constexpr std::uint32_t x_page_writecombine = 0x00000400U;

// ============================================================================
// NT File I/O Dispositions, Options & Info Classes
// ============================================================================

inline constexpr std::uint32_t x_file_supersede = 0U;
inline constexpr std::uint32_t x_file_open = 1U;
inline constexpr std::uint32_t x_file_create = 2U;
inline constexpr std::uint32_t x_file_open_if = 3U;
inline constexpr std::uint32_t x_file_overwrite = 4U;
inline constexpr std::uint32_t x_file_overwrite_if = 5U;

inline constexpr std::uint32_t x_file_superseded = 0U;
inline constexpr std::uint32_t x_file_opened = 1U;
inline constexpr std::uint32_t x_file_created = 2U;
inline constexpr std::uint32_t x_file_overwritten = 3U;
inline constexpr std::uint32_t x_file_exists = 4U;
inline constexpr std::uint32_t x_file_does_not_exist = 5U;

inline constexpr std::uint32_t x_file_directory_file = 0x00000001U;
inline constexpr std::uint32_t x_file_synchronous_io_alert = 0x00000010U;
inline constexpr std::uint32_t x_file_synchronous_io_nonalert = 0x00000020U;
inline constexpr std::uint32_t x_file_non_directory_file = 0x00000040U;

inline constexpr std::uint32_t x_generic_read = 0x80000000U;
inline constexpr std::uint32_t x_generic_write = 0x40000000U;
inline constexpr std::uint32_t x_generic_all = 0x10000000U;
inline constexpr std::uint32_t x_file_read_data = 0x00000001U;
inline constexpr std::uint32_t x_file_write_data = 0x00000002U;
inline constexpr std::uint32_t x_file_append_data = 0x00000004U;

inline constexpr std::uint32_t x_file_basic_information = 4U;
inline constexpr std::uint32_t x_file_standard_information = 5U;
inline constexpr std::uint32_t x_file_internal_information = 6U;
inline constexpr std::uint32_t x_file_name_information = 9U;
inline constexpr std::uint32_t x_file_rename_information = 10U;
inline constexpr std::uint32_t x_file_disposition_information = 13U;
inline constexpr std::uint32_t x_file_position_information = 14U;
inline constexpr std::uint32_t x_file_mode_information = 16U;
inline constexpr std::uint32_t x_file_alignment_information = 17U;
inline constexpr std::uint32_t x_file_all_information = 18U;
inline constexpr std::uint32_t x_file_allocation_information = 19U;
inline constexpr std::uint32_t x_file_end_of_file_information = 20U;
inline constexpr std::uint32_t x_file_completion_information = 30U;
inline constexpr std::uint32_t x_file_network_open_information = 34U;
inline constexpr std::uint32_t x_file_attribute_tag_information = 35U;

inline constexpr std::uint32_t x_file_fs_volume_information = 1U;
inline constexpr std::uint32_t x_file_fs_size_information = 3U;
inline constexpr std::uint32_t x_file_fs_device_information = 4U;
inline constexpr std::uint32_t x_file_fs_attribute_information = 5U;

// ============================================================================
// Guest-Visible Big-Endian Xbox 360 Kernel Structures
// ============================================================================

struct GuestAnsiString {
  base::be<std::uint16_t> length;
  base::be<std::uint16_t> maximum_length;
  base::be<std::uint32_t> buffer;
};
static_assert(sizeof(GuestAnsiString) == 8U);
static_assert(std::is_trivially_copyable_v<GuestAnsiString>);

struct GuestUnicodeString {
  base::be<std::uint16_t> length;
  base::be<std::uint16_t> maximum_length;
  base::be<std::uint32_t> buffer;
};
static_assert(sizeof(GuestUnicodeString) == 8U);
static_assert(std::is_trivially_copyable_v<GuestUnicodeString>);

struct GuestObjectAttributes {
  base::be<std::uint32_t> root_directory;
  base::be<std::uint32_t> object_name_ptr;
  base::be<std::uint32_t> attributes;
};
static_assert(sizeof(GuestObjectAttributes) == 12U);
static_assert(std::is_trivially_copyable_v<GuestObjectAttributes>);

struct GuestIoStatusBlock {
  base::be<std::uint32_t> status;
  base::be<std::uint32_t> information;
};
static_assert(sizeof(GuestIoStatusBlock) == 8U);
static_assert(std::is_trivially_copyable_v<GuestIoStatusBlock>);

struct GuestFileCompletionInfo {
  base::be<std::uint32_t> port_handle;
  base::be<std::uint32_t> key_context;
};
static_assert(sizeof(GuestFileCompletionInfo) == 8U);
static_assert(std::is_trivially_copyable_v<GuestFileCompletionInfo>);

struct GuestIoCompletionBasicInfo {
  base::be<std::int32_t> depth;
};
static_assert(sizeof(GuestIoCompletionBasicInfo) == 4U);
static_assert(std::is_trivially_copyable_v<GuestIoCompletionBasicInfo>);

// Authentic Xbox 360 EX_TITLE_TERMINATE_REGISTRATION layout (16 bytes, big-endian).
struct GuestExTitleTerminateRegistration {
  base::be<std::uint32_t> notification_routine;  // +0x00
  base::be<std::uint32_t> priority;              // +0x04
  base::be<std::uint32_t> list_flink;            // +0x08
  base::be<std::uint32_t> list_blink;            // +0x0C
};
static_assert(sizeof(GuestExTitleTerminateRegistration) == 16U);
static_assert(std::is_trivially_copyable_v<GuestExTitleTerminateRegistration>);

// Authentic Xbox 360 FILE_RENAME_INFORMATION layout (16 bytes, big-endian).
// Verified against retail XDK MoveFileA/MoveFileExA call sites:
//   +0x00: BOOLEAN ReplaceIfExists
//   +0x04: HANDLE  RootDirectory (0 or 0xFFFFFFFD for none)
//   +0x08: ANSI_STRING FileName (inline length, maximum_length, buffer)
struct GuestFileRenameInfo {
  std::uint8_t replace_if_exists;
  std::uint8_t pad[3];
  base::be<std::uint32_t> root_directory;
  GuestAnsiString file_name;
};
static_assert(sizeof(GuestFileRenameInfo) == 0x10U);
static_assert(std::is_trivially_copyable_v<GuestFileRenameInfo>);
static_assert(offsetof(GuestFileRenameInfo, root_directory) == 0x04U);
static_assert(offsetof(GuestFileRenameInfo, file_name) == 0x08U);

struct GuestMemoryBasicInfo {
  base::be<std::uint32_t> base_address;
  base::be<std::uint32_t> allocation_base;
  base::be<std::uint32_t> allocation_protect;
  base::be<std::uint32_t> region_size;
  base::be<std::uint32_t> state;
  base::be<std::uint32_t> protect;
  base::be<std::uint32_t> type;
};
static_assert(sizeof(GuestMemoryBasicInfo) == 28U);
static_assert(std::is_trivially_copyable_v<GuestMemoryBasicInfo>);

struct GuestMmStatistics {
  base::be<std::uint32_t> length;
  base::be<std::uint32_t> total_physical_pages;
  base::be<std::uint32_t> kernel_pages;
  base::be<std::uint32_t> title_available_pages;
  base::be<std::uint32_t> title_total_virtual_memory_bytes;
  base::be<std::uint32_t> title_reserved_virtual_memory_bytes;
  base::be<std::uint32_t> title_physical_pages;
  base::be<std::uint32_t> title_pool_pages;
  base::be<std::uint32_t> title_stack_pages;
  base::be<std::uint32_t> title_image_pages;
  base::be<std::uint32_t> title_heap_pages;
  base::be<std::uint32_t> title_virtual_pages;
  base::be<std::uint32_t> title_page_table_pages;
  base::be<std::uint32_t> title_cache_pages;
  base::be<std::uint32_t> system_available_pages;
  base::be<std::uint32_t> system_total_virtual_memory_bytes;
  base::be<std::uint32_t> system_reserved_virtual_memory_bytes;
  base::be<std::uint32_t> system_physical_pages;
  base::be<std::uint32_t> system_pool_pages;
  base::be<std::uint32_t> system_stack_pages;
  base::be<std::uint32_t> system_image_pages;
  base::be<std::uint32_t> system_heap_pages;
  base::be<std::uint32_t> system_virtual_pages;
  base::be<std::uint32_t> system_page_table_pages;
  base::be<std::uint32_t> system_cache_pages;
  base::be<std::uint32_t> highest_physical_page;
};
static_assert(sizeof(GuestMmStatistics) == 0x68U);
static_assert(std::is_trivially_copyable_v<GuestMmStatistics>);

struct GuestDispatcherHeader {
  std::uint8_t type;
  std::uint8_t absolute;
  std::uint8_t size;
  std::uint8_t inserted;
  base::be<std::int32_t> signal_state;
  base::be<std::uint32_t> wait_list_flink;
  base::be<std::uint32_t> wait_list_blink;
};
static_assert(sizeof(GuestDispatcherHeader) == 16U);
static_assert(std::is_trivially_copyable_v<GuestDispatcherHeader>);

// Authentic Xbox 360 X_LDR_DATA_TABLE_ENTRY layout pointed to by *XexExecutableModuleHandle
// and returned by XexGetModuleHandle / XexLoadImage for loaded XEX2 modules.
struct GuestLdrDataTableEntry {
  base::be<std::uint32_t> in_load_order_flink;     // +0x00
  base::be<std::uint32_t> in_load_order_blink;     // +0x04
  base::be<std::uint32_t> in_closure_order_flink;  // +0x08
  base::be<std::uint32_t> in_closure_order_blink;  // +0x0C
  base::be<std::uint32_t> in_init_order_flink;     // +0x10
  base::be<std::uint32_t> in_init_order_blink;     // +0x14
  base::be<std::uint32_t> nt_headers_base;         // +0x18 (PE IMAGE_NT_HEADERS VA)
  base::be<std::uint32_t> image_base;              // +0x1C (DllBase / ImageBase)
  base::be<std::uint32_t> size_of_nt_image;        // +0x20
  GuestUnicodeString full_dll_name;                // +0x24..+0x2B
  GuestUnicodeString base_dll_name;                // +0x2C..+0x33
  base::be<std::uint32_t> flags;                   // +0x34
  base::be<std::uint32_t> size_of_full_image;      // +0x38
  base::be<std::uint32_t> entry_point;             // +0x3C
  base::be<std::uint16_t> load_count;              // +0x40
  base::be<std::uint16_t> tls_index;               // +0x42 (ModuleIndex / TlsIndex)
  base::be<std::uint32_t> dll_base_original;       // +0x44
  base::be<std::uint32_t> checksum;                // +0x48
  base::be<std::uint32_t> module_load_flags;       // +0x4C
  base::be<std::uint32_t> time_date_stamp;         // +0x50
  base::be<std::uint32_t> loaded_imports;          // +0x54
  base::be<std::uint32_t> xex_header_base;         // +0x58
  std::uint8_t reserved_5c[0x64];                  // +0x5C..+0xBF
};
static_assert(sizeof(GuestLdrDataTableEntry) == 0xC0U);
static_assert(std::is_standard_layout_v<GuestLdrDataTableEntry>);
static_assert(std::is_trivially_copyable_v<GuestLdrDataTableEntry>);
static_assert(offsetof(GuestLdrDataTableEntry, nt_headers_base) == 0x18U);
static_assert(offsetof(GuestLdrDataTableEntry, image_base) == 0x1CU);
static_assert(offsetof(GuestLdrDataTableEntry, size_of_nt_image) == 0x20U);
static_assert(offsetof(GuestLdrDataTableEntry, full_dll_name) == 0x24U);
static_assert(offsetof(GuestLdrDataTableEntry, base_dll_name) == 0x2CU);
static_assert(offsetof(GuestLdrDataTableEntry, size_of_full_image) == 0x38U);
static_assert(offsetof(GuestLdrDataTableEntry, entry_point) == 0x3CU);
static_assert(offsetof(GuestLdrDataTableEntry, xex_header_base) == 0x58U);

// Populates (or refreshes) the guest GuestLdrDataTableEntry for `mod` and returns its guest VA.
[[nodiscard]] std::uint32_t EnsureModuleLdrEntry(KernelState& ks, XexModule* mod);

// Synchronizes *XexExecutableModuleHandle, ExLoadedImageName, and ExLoadedCommandLine with
// ks.executable_module().
void SyncExecutableModuleHandle(KernelState& ks);

// Refreshes the guest KeTimeStampBundle (system_time + interrupt_time) from GuestClock.
void RefreshKeTimeStampBundle(KernelState& ks) noexcept;

// Scrubs abandoned RTL_CRITICAL_SECTION ownership held by an exiting guest thread (`[S7-KRN-04]`)
// and wakes any peer threads waiting on those critical sections.
void AbandonCriticalSectionsOwnedBy(KernelState& ks, std::uint32_t kthread_guest_addr,
                                    std::uint32_t thread_id);

// Invokes and drains registered ExRegisterTitleTerminateNotification callbacks in descending
// priority order (safe & idempotent; never recurses on re-entrant termination requests).
void InvokeTitleTerminateNotifications(KernelState& ks);

// Xbox 360 XTHREAD_NOTIFICATION layout (12 bytes):
//   +0x00: LIST_ENTRY (Flink, Blink)
//   +0x08: PEX_THREAD_NOTIFICATION_ROUTINE Routine
struct GuestExThreadNotification {
  base::be<std::uint32_t> list_flink;
  base::be<std::uint32_t> list_blink;
  base::be<std::uint32_t> routine;
};
static_assert(sizeof(GuestExThreadNotification) == 12U);
static_assert(std::is_trivially_copyable_v<GuestExThreadNotification>);

// Invokes all registered ExRegisterThreadNotification routines on `thread` for thread creation
// (`create == true`) or thread exit (`create == false`).
void InvokeThreadNotifications(KernelState& ks, XThread& thread, bool create);

struct GuestRtlCriticalSection {
  GuestDispatcherHeader header;
  base::be<std::int32_t> lock_count;
  base::be<std::int32_t> recursion_count;
  base::be<std::uint32_t> owning_thread;
};
static_assert(sizeof(GuestRtlCriticalSection) == 28U);
static_assert(std::is_trivially_copyable_v<GuestRtlCriticalSection>);

struct GuestKeApc {
  std::uint8_t type;
  std::uint8_t enqueued;
  std::uint8_t apc_mode;
  std::uint8_t pad;
  base::be<std::uint32_t> thread_ptr;
  base::be<std::uint32_t> list_flink;
  base::be<std::uint32_t> list_blink;
  base::be<std::uint32_t> kernel_routine;
  base::be<std::uint32_t> rundown_routine;
  base::be<std::uint32_t> normal_routine;
  base::be<std::uint32_t> normal_context;
  base::be<std::uint32_t> system_arg1;
  base::be<std::uint32_t> system_arg2;
};
static_assert(sizeof(GuestKeApc) == 40U);
static_assert(std::is_trivially_copyable_v<GuestKeApc>);

struct GuestKeDpc {
  base::be<std::uint16_t> type;
  std::uint8_t inserted_number;
  std::uint8_t target_cpu;
  base::be<std::uint32_t> list_flink;
  base::be<std::uint32_t> list_blink;
  base::be<std::uint32_t> deferred_routine;
  base::be<std::uint32_t> deferred_context;
  base::be<std::uint32_t> arg1;
  base::be<std::uint32_t> arg2;
};
static_assert(sizeof(GuestKeDpc) == 28U);
static_assert(std::is_trivially_copyable_v<GuestKeDpc>);

struct GuestVideoMode {
  base::be<std::uint32_t> display_width;
  base::be<std::uint32_t> display_height;
  base::be<std::uint32_t> is_interlaced;
  base::be<std::uint32_t> is_widescreen;
  base::be<std::uint32_t> is_hi_def;
  base::be<float> refresh_rate;
  base::be<std::uint32_t> video_standard;
  base::be<std::uint32_t> unknown_0x8a;
  base::be<std::uint32_t> unknown_0x01;
  base::be<std::uint32_t> reserved[3];
};
static_assert(sizeof(GuestVideoMode) == 48U);
static_assert(std::is_trivially_copyable_v<GuestVideoMode>);

struct GuestTimeFields {
  base::be<std::int16_t> year;
  base::be<std::int16_t> month;
  base::be<std::int16_t> day;
  base::be<std::int16_t> hour;
  base::be<std::int16_t> minute;
  base::be<std::int16_t> second;
  base::be<std::int16_t> millisecond;
  base::be<std::int16_t> weekday;
};
static_assert(sizeof(GuestTimeFields) == 16U);
static_assert(std::is_trivially_copyable_v<GuestTimeFields>);

struct GuestXboxKrnlVersion {
  base::be<std::uint16_t> major;
  base::be<std::uint16_t> minor;
  base::be<std::uint16_t> build;
  base::be<std::uint16_t> qfe;
};
static_assert(sizeof(GuestXboxKrnlVersion) == 8U);
static_assert(std::is_trivially_copyable_v<GuestXboxKrnlVersion>);

struct GuestXboxHardwareInfo {
  base::be<std::uint32_t> flags;
  std::uint8_t number_of_processors;
  std::uint8_t pci_bridge_revision_id;
  std::uint8_t reserved[6];
  base::be<std::uint16_t> bldr_magic;
  base::be<std::uint16_t> bldr_flags;
};
static_assert(sizeof(GuestXboxHardwareInfo) == 16U);
static_assert(std::is_trivially_copyable_v<GuestXboxHardwareInfo>);

// Authentic Xbox 360 KeTimeStampBundle (24 bytes, big-endian):
//   +0x00: interrupt_time (100ns monotonic ticks since boot)
//   +0x08: system_time    (100ns FILETIME ticks since 1601-01-01 UTC)
//   +0x10: tick_count     (milliseconds since boot; read inline by XDK GetTickCount())
//   +0x14: padding        (reserved alignment padding)
struct GuestTimestampBundle {
  base::be<std::uint64_t> interrupt_time;
  base::be<std::uint64_t> system_time;
  base::be<std::uint32_t> tick_count;
  base::be<std::uint32_t> padding;
};
static_assert(sizeof(GuestTimestampBundle) == 24U);
static_assert(offsetof(GuestTimestampBundle, interrupt_time) == 0x00U);
static_assert(offsetof(GuestTimestampBundle, system_time) == 0x08U);
static_assert(offsetof(GuestTimestampBundle, tick_count) == 0x10U);
static_assert(offsetof(GuestTimestampBundle, padding) == 0x14U);
static_assert(std::is_trivially_copyable_v<GuestTimestampBundle>);

struct GuestXeCryptShaState {
  base::be<std::uint32_t> count;
  base::be<std::uint32_t> state[5];
  std::uint8_t buffer[64];
};
static_assert(sizeof(GuestXeCryptShaState) == 88U);
static_assert(std::is_trivially_copyable_v<GuestXeCryptShaState>);

struct GuestXeCryptMd5State {
  base::be<std::uint32_t> count;
  base::be<std::uint32_t> state[4];
  std::uint8_t buffer[64];
};
static_assert(sizeof(GuestXeCryptMd5State) == 84U);
static_assert(std::is_trivially_copyable_v<GuestXeCryptMd5State>);

struct GuestXeCryptSha256State {
  base::be<std::uint32_t> count;
  base::be<std::uint32_t> state[8];
  std::uint8_t buffer[64];
};
static_assert(sizeof(GuestXeCryptSha256State) == 100U);
static_assert(std::is_trivially_copyable_v<GuestXeCryptSha256State>);

struct GuestXeCryptSha512State {
  base::be<std::uint64_t> count;
  base::be<std::uint64_t> state[8];
  std::uint8_t buffer[128];
};
static_assert(sizeof(GuestXeCryptSha512State) == 200U);
static_assert(std::is_trivially_copyable_v<GuestXeCryptSha512State>);

struct GuestXeCryptHmacShaState {
  GuestXeCryptShaState sha_state[2];  // [0] = inner hash state, [1] = outer hash state
};
static_assert(sizeof(GuestXeCryptHmacShaState) == 176U);
static_assert(std::is_trivially_copyable_v<GuestXeCryptHmacShaState>);

struct GuestXeCryptHmacMd5State {
  GuestXeCryptMd5State md5_state[2];  // [0] = inner hash state, [1] = outer hash state
};
static_assert(sizeof(GuestXeCryptHmacMd5State) == 168U);
static_assert(std::is_trivially_copyable_v<GuestXeCryptHmacMd5State>);

struct GuestXeCryptRc4State {
  std::uint8_t s[256];
  std::uint8_t i;
  std::uint8_t j;
};
static_assert(sizeof(GuestXeCryptRc4State) == 258U);
static_assert(std::is_trivially_copyable_v<GuestXeCryptRc4State>);

struct GuestXeCryptAesState {
  std::uint8_t key[16];
  std::uint8_t reserved[160];
};
static_assert(sizeof(GuestXeCryptAesState) == 176U);
static_assert(std::is_trivially_copyable_v<GuestXeCryptAesState>);

struct GuestXeCryptDesState {
  std::uint8_t key[8];
  std::uint8_t reserved[120];
};
static_assert(sizeof(GuestXeCryptDesState) == 128U);
static_assert(std::is_trivially_copyable_v<GuestXeCryptDesState>);

struct GuestXeCryptDes3State {
  GuestXeCryptDesState des_state[3];
};
static_assert(sizeof(GuestXeCryptDes3State) == 384U);
static_assert(std::is_trivially_copyable_v<GuestXeCryptDes3State>);

struct GuestFileDirectoryInfo {
  base::be<std::uint32_t> next_entry_offset;
  base::be<std::uint32_t> file_index;
  base::be<std::uint64_t> creation_time;
  base::be<std::uint64_t> last_access_time;
  base::be<std::uint64_t> last_write_time;
  base::be<std::uint64_t> change_time;
  base::be<std::uint64_t> end_of_file;
  base::be<std::uint64_t> allocation_size;
  base::be<std::uint32_t> file_attributes;
  base::be<std::uint32_t> file_name_length;
};
static_assert(sizeof(GuestFileDirectoryInfo) == 64U);
static_assert(std::is_trivially_copyable_v<GuestFileDirectoryInfo>);

struct GuestFileNetworkOpenInfo {
  base::be<std::uint64_t> creation_time;
  base::be<std::uint64_t> last_access_time;
  base::be<std::uint64_t> last_write_time;
  base::be<std::uint64_t> change_time;
  base::be<std::uint64_t> allocation_size;
  base::be<std::uint64_t> end_of_file;
  base::be<std::uint32_t> file_attributes;
  base::be<std::uint32_t> unknown;
};
static_assert(sizeof(GuestFileNetworkOpenInfo) == 56U);
static_assert(std::is_trivially_copyable_v<GuestFileNetworkOpenInfo>);

// ============================================================================
// Registration & Teardown API
// ============================================================================

// Registers the complete Xbox 360 xboxkrnl.exe HLE function & kernel variable export suite
// at authentic Xbox 360 retail NT ordinals into `ks.hle_dispatcher()` and `ks.export_resolver()`.
void RegisterXboxkrnlExports(KernelState& ks);

// Releases per-KernelState xboxkrnl host bookkeeping cleanly (optional; also auto-reset on next
// RegisterXboxkrnlExports call).
void ShutdownXboxkrnlExports(KernelState& ks);

// Returns total number of xboxkrnl.exe exports (functions + variables) in the canonical table.
[[nodiscard]] std::size_t RegisteredXboxkrnlExportCount() noexcept;

// ============================================================================
// Direct Handler Declarations (for Dispatch Table & Unit Verification)
// ============================================================================

// Memory (xboxkrnl_memory.cc)
void NtAllocateVirtualMemory(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtFreeVirtualMemory(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtProtectVirtualMemory(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtQueryVirtualMemory(KernelState& ks, cpu::ppc::PPCContext& ctx);
void MmAllocatePhysicalMemoryEx(KernelState& ks, cpu::ppc::PPCContext& ctx);
void MmAllocatePhysicalMemory(KernelState& ks, cpu::ppc::PPCContext& ctx);
void MmFreePhysicalMemory(KernelState& ks, cpu::ppc::PPCContext& ctx);
void MmGetPhysicalAddress(KernelState& ks, cpu::ppc::PPCContext& ctx);
void MmIsAddressValid(KernelState& ks, cpu::ppc::PPCContext& ctx);
void MmQueryAddressProtect(KernelState& ks, cpu::ppc::PPCContext& ctx);
void MmSetAddressProtect(KernelState& ks, cpu::ppc::PPCContext& ctx);
void MmQueryAllocationSize(KernelState& ks, cpu::ppc::PPCContext& ctx);
void MmQueryStatistics(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtAllocateEncryptedMemory(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtFreeEncryptedMemory(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ExAllocatePoolTypeWithTag(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ExAllocatePoolWithTag(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ExAllocatePool(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ExFreePool(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ExQueryPoolBlockSize(KernelState& ks, cpu::ppc::PPCContext& ctx);
void MmMapIoSpace(KernelState& ks, cpu::ppc::PPCContext& ctx);
void MmUnmapIoSpace(KernelState& ks, cpu::ppc::PPCContext& ctx);
void MmCreateKernelStack(KernelState& ks, cpu::ppc::PPCContext& ctx);
void MmDeleteKernelStack(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeGetImagePageTableEntry(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeContextFromKframes(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeCreateUserMode(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeDeleteUserMode(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeEnterUserMode(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeLeaveUserMode(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeFlushUserModeCurrentTb(KernelState& ks, cpu::ppc::PPCContext& ctx);
[[nodiscard]] bool DispatchUserModeSyscall(KernelState& ks, cpu::ppc::PPCContext& ctx);

// Threading & Sync (xboxkrnl_threading.cc)
void ExCreateThread(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ExTerminateThread(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ExTerminateTitleProcess(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtResumeThread(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtSuspendThread(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeResumeThread(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeSuspendThread(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtYieldExecution(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeGetCurrentProcessType(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeSetCurrentProcessType(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeSetAffinityThread(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeSetBasePriorityThread(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeQueryBasePriorityThread(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeSetPriorityClassThread(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeSetPriorityThread(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeSetDisableBoostThread(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeAlertThread(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeAlertResumeThread(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeTestAlertThread(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeWaitForSingleObject(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeWaitForMultipleObjects(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtWaitForSingleObjectEx(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtWaitForMultipleObjectsEx(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtSignalAndWaitForSingleObjectEx(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeDelayExecutionThread(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeStallExecutionProcessor(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeInitializeEvent(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeSetEvent(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeSetEventBoostPriority(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeResetEvent(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KePulseEvent(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtCreateEvent(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtSetEvent(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtClearEvent(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtPulseEvent(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtQueryEvent(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeInitializeMutant(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeReleaseMutant(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtCreateMutant(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtReleaseMutant(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtQueryMutant(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeInitializeSemaphore(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeReleaseSemaphore(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtCreateSemaphore(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtReleaseSemaphore(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtQuerySemaphore(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeInitializeTimerEx(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeSetTimer(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeSetTimerEx(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeCancelTimer(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtCreateTimer(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtSetTimerEx(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtCancelTimer(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtQueryTimer(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeInitializeApc(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeInsertQueueApc(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeRemoveQueueApc(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtQueueApcThread(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KiApcNormalRoutineNop(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeInitializeDpc(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeInsertQueueDpc(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeEnterCriticalRegion(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeLeaveCriticalRegion(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlInitializeCriticalSection(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlInitializeCriticalSectionAndSpinCount(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlEnterCriticalSection(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlTryEnterCriticalSection(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlLeaveCriticalSection(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KfAcquireSpinLock(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KfReleaseSpinLock(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeAcquireSpinLockAtRaisedIrql(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeReleaseSpinLockFromRaisedIrql(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeTryToAcquireSpinLockAtRaisedIrql(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeRaiseIrqlToDpcLevel(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KfRaiseIrql(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KfLowerIrql(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ExInitializeReadWriteLock(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ExAcquireReadWriteLockExclusive(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ExAcquireReadWriteLockShared(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ExReleaseReadWriteLock(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeLockL2(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeUnlockL2(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeEnableFpuExceptions(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeFlushCacheRange(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeSweepDcacheRange(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeSweepIcacheRange(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeSaveFloatingPointState(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeRestoreFloatingPointState(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeSaveVectorUnitState(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeRestoreVectorUnitState(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeTlsAlloc(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeTlsFree(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeTlsGetValue(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeTlsSetValue(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeQueryPerformanceFrequency(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeQueryPerformanceCounter(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeQuerySystemTime(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeQueryInterruptTime(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtSetSystemTime(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeBugCheck(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeBugCheckEx(KernelState& ks, cpu::ppc::PPCContext& ctx);
void KeSetCurrentStackPointers(KernelState& ks, cpu::ppc::PPCContext& ctx);
void InterlockedFlushSList(KernelState& ks, cpu::ppc::PPCContext& ctx);
void InterlockedPopEntrySList(KernelState& ks, cpu::ppc::PPCContext& ctx);

// File I/O & Object Manager (xboxkrnl_io.cc)
void NtCreateFile(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtOpenFile(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtReadFile(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtReadFileScatter(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtWriteFile(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtWriteFileGather(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtQueryInformationFile(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtSetInformationFile(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtQueryVolumeInformationFile(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtQueryDirectoryFile(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtQueryFullAttributesFile(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtFlushBuffersFile(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtDeleteFile(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtDeviceIoControlFile(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtClose(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtDuplicateObject(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ObCreateSymbolicLink(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ObDeleteSymbolicLink(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ObTranslateSymbolicLink(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ObReferenceObject(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ObReferenceObjectByHandle(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ObReferenceObjectByName(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ObOpenObjectByName(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ObOpenObjectByPointer(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ObDereferenceObject(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ObLookupThreadByThreadId(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ObLookupAnyThreadByThreadId(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ObIsTitleObject(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ObGetWaitableObject(KernelState& ks, cpu::ppc::PPCContext& ctx);
void FscSetCacheElementCount(KernelState& ks, cpu::ppc::PPCContext& ctx);
void IoCheckShareAccess(KernelState& ks, cpu::ppc::PPCContext& ctx);
void IoCompleteRequest(KernelState& ks, cpu::ppc::PPCContext& ctx);
void IoCreateDevice(KernelState& ks, cpu::ppc::PPCContext& ctx);
void IoDeleteDevice(KernelState& ks, cpu::ppc::PPCContext& ctx);
void IoDismountVolume(KernelState& ks, cpu::ppc::PPCContext& ctx);
void IoDismountVolumeByFileHandle(KernelState& ks, cpu::ppc::PPCContext& ctx);
void IoInvalidDeviceRequest(KernelState& ks, cpu::ppc::PPCContext& ctx);
void IoRemoveShareAccess(KernelState& ks, cpu::ppc::PPCContext& ctx);
void IoSetShareAccess(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtCreateIoCompletion(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtQueryIoCompletion(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtRemoveIoCompletion(KernelState& ks, cpu::ppc::PPCContext& ctx);
void NtSetIoCompletion(KernelState& ks, cpu::ppc::PPCContext& ctx);
void StfsCreateDevice(KernelState& ks, cpu::ppc::PPCContext& ctx);
void StfsControlDevice(KernelState& ks, cpu::ppc::PPCContext& ctx);

// Video Bridge (xboxkrnl_video.cc — strictly via IGraphicsSystem*)
void VdInitializeEngines(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdShutdownEngines(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdInitializeRingBuffer(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdEnableRingBufferRPtrWriteBack(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdGetSystemCommandBuffer(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdSetSystemCommandBuffer(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdSetSystemCommandBufferGpuIdentifierAddress(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdQuerySystemCommandBuffer(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdSwap(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdGetCurrentDisplayMode(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdGetCurrentDisplayInformation(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdGetCurrentDisplayGamma(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdGetDisplayModeOverride(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdQueryVideoMode(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdQueryVideoFlags(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdSetDisplayMode(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdSetDisplayModeOverride(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdEnableDisableClockGating(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdSetGraphicsInterruptCallback(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdPersistDisplay(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdInitializeScaler(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdInitializeScalerCommandBuffer(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdCallGraphicsNotificationRoutines(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdRegisterGraphicsNotification(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdBlockUntilGUIIdle(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdIsHSIOTrainingSucceeded(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdGetGraphicsAsicID(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdRetrainEDRAM(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdRetrainEDRAMWorker(KernelState& ks, cpu::ppc::PPCContext& ctx);
void VdSet3dVideoFormat(KernelState& ks, cpu::ppc::PPCContext& ctx);

// Audio & XMA Bridge (xboxkrnl_audio.cc — strictly via IAudioSystem*)
void XAudioGetVoiceCategoryVolumeChangeMask(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XAudioGetVoiceCategoryVolume(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XAudioSetVoiceCategoryVolume(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XAudioRegisterRenderDriverClient(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XAudioUnregisterRenderDriverClient(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XAudioSubmitRenderDriverFrame(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XAudioGetSpeakerConfig(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XAudioEnableDucker(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XAudioGetDuckerLevel(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XAudioGetDuckerThreshold(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XAudioGetDuckerAttackTime(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XAudioGetDuckerReleaseTime(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XAudioGetDuckerHoldTime(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XMACreateContext(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XMAInitializeContext(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XMAReleaseContext(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XMAEnableContext(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XMADisableContext(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XMAGetOutputBufferWriteOffset(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XMASetOutputBufferReadOffset(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XMAGetOutputBufferReadOffset(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XMASetOutputBufferValid(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XMAIsOutputBufferValid(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XMASetInputBuffer0Valid(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XMAIsInputBuffer0Valid(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XMASetInputBuffer1Valid(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XMAIsInputBuffer1Valid(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XMASetInputBuffer0(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XMASetInputBuffer1(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XMAGetPacketMetadata(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XMABlockWhileInUse(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XMASetLoopData(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XMASetInputBufferReadOffset(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XMAGetInputBufferReadOffset(KernelState& ks, cpu::ppc::PPCContext& ctx);

// Modules, Config, Debug, RTL & Crypto (xboxkrnl_crypto_rtl_misc.cc)
void XexLoadImage(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XexLoadImageFromMemory(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XexUnloadImage(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XexGetModuleHandle(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XexGetProcedureAddress(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XexCheckExecutablePrivilege(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XexGetModuleSection(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XexPcToFileHeader(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XexLoadImageHeaders(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ExGetXConfigSetting(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ExSetXConfigSetting(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ExRegisterTitleTerminateNotification(KernelState& ks, cpu::ppc::PPCContext& ctx);
void ExRegisterThreadNotification(KernelState& ks, cpu::ppc::PPCContext& ctx);
void HalReturnToFirmware(KernelState& ks, cpu::ppc::PPCContext& ctx);
void HalSendSMCMessage(KernelState& ks, cpu::ppc::PPCContext& ctx);
void DbgPrint(KernelState& ks, cpu::ppc::PPCContext& ctx);
void DbgBreakPoint(KernelState& ks, cpu::ppc::PPCContext& ctx);
void DbgBreakPointWithStatus(KernelState& ks, cpu::ppc::PPCContext& ctx);

void RtlInitAnsiString(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlInitUnicodeString(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlFreeAnsiString(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlFreeUnicodeString(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlAnsiStringToUnicodeString(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlUnicodeStringToAnsiString(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlCompareMemory(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlCompareMemoryUlong(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlFillMemoryUlong(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlCompareString(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlCompareStringN(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlCompareUnicodeString(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlUpcaseUnicodeChar(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlCaptureContext(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlRaiseException(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlUnwind(KernelState& ks, cpu::ppc::PPCContext& ctx);
void CSpecificHandler(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlMultiByteToUnicodeN(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlUnicodeToMultiByteN(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlImageXexHeaderField(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlNtStatusToDosError(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlScprintf(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlSnprintf(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlSprintf(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlScwprintf(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlSnwprintf(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlSwprintf(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlVscprintf(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlVsnprintf(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlVsprintf(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlVscwprintf(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlVsnwprintf(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlVswprintf(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlTimeToTimeFields(KernelState& ks, cpu::ppc::PPCContext& ctx);
void RtlTimeFieldsToTime(KernelState& ks, cpu::ppc::PPCContext& ctx);

void XeCryptShaInit(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptShaUpdate(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptShaFinal(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptSha(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptSha256Init(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptSha256Update(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptSha256Final(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptSha256(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptSha384Init(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptSha384Update(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptSha384Final(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptSha384(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptSha512Init(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptSha512Update(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptSha512Final(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptSha512(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptMd5Init(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptMd5Update(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptMd5Final(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptMd5(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptHmacMd5Init(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptHmacMd5Update(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptHmacMd5Final(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptHmacMd5(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptHmacShaInit(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptHmacShaUpdate(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptHmacShaFinal(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptHmacSha(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptHmacShaVerify(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptAesKey(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptAesEcb(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptAesCbc(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptDesKey(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptDesEcb(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptDesCbc(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptDes3Key(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptDes3Ecb(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptDes3Cbc(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptRc4Key(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptRc4Ecb(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptRc4(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptRandom(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptRotSumSha(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptBnDwLePkcs1Format(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptBnDwLePkcs1Verify(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptBnQwBeSigVerify(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptBnQwNeModExp(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptBnQwNeRsaPubCrypt(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeCryptBnQw_SwapDwQwLeBe(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeKeysGetConsoleID(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeKeysConsolePrivateKeySign(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XeKeysConsoleSignatureVerification(KernelState& ks, cpu::ppc::PPCContext& ctx);

// Xbox Live Vision Camera (XUsbcam* — disconnected camera stubs)
void XUsbcamSetCaptureMode(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XUsbcamGetConfig(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XUsbcamSetConfig(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XUsbcamGetState(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XUsbcamReadFrame(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XUsbcamSnapshot(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XUsbcamSetView(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XUsbcamGetView(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XUsbcamCreate(KernelState& ks, cpu::ppc::PPCContext& ctx);
void XUsbcamDestroy(KernelState& ks, cpu::ppc::PPCContext& ctx);

// Xbox 360 Event Tracing (ETX / ETW telemetry producer stubs)
void EtxProducerLogEvent(KernelState& ks, cpu::ppc::PPCContext& ctx);
void EtxProducerRegister(KernelState& ks, cpu::ppc::PPCContext& ctx);
void EtxProducerUnregister(KernelState& ks, cpu::ppc::PPCContext& ctx);

}  // namespace xello::kernel::xboxkrnl
