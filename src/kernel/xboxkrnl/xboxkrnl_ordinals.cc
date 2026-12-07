// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/clock.h"
#include "xello/base/endian.h"
#include "xello/base/logging.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/memory/memory.h"

#include "xboxkrnl_internal.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace xello::kernel::xboxkrnl {

namespace {

inline constexpr std::string_view k_xboxkrnl_lib = "xboxkrnl.exe";

struct FunctionOrdinalEntry {
  std::uint16_t ordinal;
  const char* name;
  HleHandler handler;
};

// Complete authentic Xbox 360 retail NT ordinal registration table for xboxkrnl.exe
// (cross-verified against retail 2.0.17559.0 / Xenia Canary xboxkrnl_table.inc).
constexpr FunctionOrdinalEntry k_function_table[] = {
    // Debug & HAL
    {.ordinal = 0x0001U, .name = "DbgBreakPoint", .handler = DbgBreakPoint},
    {.ordinal = 0x0002U, .name = "DbgBreakPointWithStatus", .handler = DbgBreakPointWithStatus},
    {.ordinal = 0x0003U, .name = "DbgPrint", .handler = DbgPrint},
    {.ordinal = 0x0028U, .name = "HalReturnToFirmware", .handler = HalReturnToFirmware},
    {.ordinal = 0x0029U, .name = "HalSendSMCMessage", .handler = HalSendSMCMessage},

    // Executive (Ex*), FSC, Interlocked SList & I/O Manager (Io*)
    {.ordinal = 0x0007U,
     .name = "ExAcquireReadWriteLockExclusive",
     .handler = ExAcquireReadWriteLockExclusive},
    {.ordinal = 0x0008U,
     .name = "ExAcquireReadWriteLockShared",
     .handler = ExAcquireReadWriteLockShared},
    {.ordinal = 0x0009U, .name = "ExAllocatePool", .handler = ExAllocatePool},
    {.ordinal = 0x000AU, .name = "ExAllocatePoolWithTag", .handler = ExAllocatePoolWithTag},
    {.ordinal = 0x000BU, .name = "ExAllocatePoolTypeWithTag", .handler = ExAllocatePoolTypeWithTag},
    {.ordinal = 0x000DU, .name = "ExCreateThread", .handler = ExCreateThread},
    {.ordinal = 0x000FU, .name = "ExFreePool", .handler = ExFreePool},
    {.ordinal = 0x0010U, .name = "ExGetXConfigSetting", .handler = ExGetXConfigSetting},
    {.ordinal = 0x0011U, .name = "ExInitializeReadWriteLock", .handler = ExInitializeReadWriteLock},
    {.ordinal = 0x0013U, .name = "ExQueryPoolBlockSize", .handler = ExQueryPoolBlockSize},
    {.ordinal = 0x0014U,
     .name = "ExRegisterThreadNotification",
     .handler = ExRegisterThreadNotification},
    {.ordinal = 0x0015U,
     .name = "ExRegisterTitleTerminateNotification",
     .handler = ExRegisterTitleTerminateNotification},
    {.ordinal = 0x0016U, .name = "ExReleaseReadWriteLock", .handler = ExReleaseReadWriteLock},
    {.ordinal = 0x0018U, .name = "ExSetXConfigSetting", .handler = ExSetXConfigSetting},
    {.ordinal = 0x0019U, .name = "ExTerminateThread", .handler = ExTerminateThread},
    {.ordinal = 0x001AU, .name = "ExTerminateTitleProcess", .handler = ExTerminateTitleProcess},
    {.ordinal = 0x0021U, .name = "FscSetCacheElementCount", .handler = FscSetCacheElementCount},
    {.ordinal = 0x002BU, .name = "InterlockedFlushSList", .handler = InterlockedFlushSList},
    {.ordinal = 0x002CU, .name = "InterlockedPopEntrySList", .handler = InterlockedPopEntrySList},
    {.ordinal = 0x0034U, .name = "IoCheckShareAccess", .handler = IoCheckShareAccess},
    {.ordinal = 0x0035U, .name = "IoCompleteRequest", .handler = IoCompleteRequest},
    {.ordinal = 0x0037U, .name = "IoCreateDevice", .handler = IoCreateDevice},
    {.ordinal = 0x0039U, .name = "IoDeleteDevice", .handler = IoDeleteDevice},
    {.ordinal = 0x003BU, .name = "IoDismountVolume", .handler = IoDismountVolume},
    {.ordinal = 0x003CU,
     .name = "IoDismountVolumeByFileHandle",
     .handler = IoDismountVolumeByFileHandle},
    {.ordinal = 0x0041U, .name = "IoInvalidDeviceRequest", .handler = IoInvalidDeviceRequest},
    {.ordinal = 0x0045U, .name = "IoRemoveShareAccess", .handler = IoRemoveShareAccess},
    {.ordinal = 0x0047U, .name = "IoSetShareAccess", .handler = IoSetShareAccess},

    // Kernel Core, Sync, APC/DPC, Spinlocks, Clocks & TLS (Ke* / Kf*)
    {.ordinal = 0x004DU,
     .name = "KeAcquireSpinLockAtRaisedIrql",
     .handler = KeAcquireSpinLockAtRaisedIrql},
    {.ordinal = 0x004EU, .name = "KeAlertResumeThread", .handler = KeAlertResumeThread},
    {.ordinal = 0x004FU, .name = "KeAlertThread", .handler = KeAlertThread},
    {.ordinal = 0x0052U, .name = "KeBugCheck", .handler = KeBugCheck},
    {.ordinal = 0x0053U, .name = "KeBugCheckEx", .handler = KeBugCheckEx},
    {.ordinal = 0x0054U, .name = "KeCancelTimer", .handler = KeCancelTimer},
    {.ordinal = 0x0056U, .name = "KeContextFromKframes", .handler = KeContextFromKframes},
    {.ordinal = 0x0058U, .name = "KeCreateUserMode", .handler = KeCreateUserMode},
    {.ordinal = 0x005AU, .name = "KeDelayExecutionThread", .handler = KeDelayExecutionThread},
    {.ordinal = 0x005BU, .name = "KeDeleteUserMode", .handler = KeDeleteUserMode},
    {.ordinal = 0x005DU, .name = "KeEnableFpuExceptions", .handler = KeEnableFpuExceptions},
    {.ordinal = 0x005FU, .name = "KeEnterCriticalRegion", .handler = KeEnterCriticalRegion},
    {.ordinal = 0x0060U, .name = "KeEnterUserMode", .handler = KeEnterUserMode},
    {.ordinal = 0x0061U, .name = "KeFlushCacheRange", .handler = KeFlushCacheRange},
    {.ordinal = 0x0064U, .name = "KeFlushUserModeCurrentTb", .handler = KeFlushUserModeCurrentTb},
    {.ordinal = 0x0066U, .name = "KeGetCurrentProcessType", .handler = KeGetCurrentProcessType},
    {.ordinal = 0x006BU, .name = "KeLockL2", .handler = KeLockL2},
    {.ordinal = 0x006CU, .name = "KeUnlockL2", .handler = KeUnlockL2},
    {.ordinal = 0x006DU, .name = "KeInitializeApc", .handler = KeInitializeApc},
    {.ordinal = 0x006FU, .name = "KeInitializeDpc", .handler = KeInitializeDpc},
    {.ordinal = 0x0070U, .name = "KeInitializeEvent", .handler = KeInitializeEvent},
    {.ordinal = 0x0072U, .name = "KeInitializeMutant", .handler = KeInitializeMutant},
    {.ordinal = 0x0074U, .name = "KeInitializeSemaphore", .handler = KeInitializeSemaphore},
    {.ordinal = 0x0075U, .name = "KeInitializeTimerEx", .handler = KeInitializeTimerEx},
    {.ordinal = 0x007AU, .name = "KeInsertQueueApc", .handler = KeInsertQueueApc},
    {.ordinal = 0x007BU, .name = "KeInsertQueueDpc", .handler = KeInsertQueueDpc},
    {.ordinal = 0x007DU, .name = "KeLeaveCriticalRegion", .handler = KeLeaveCriticalRegion},
    {.ordinal = 0x007EU, .name = "KeLeaveUserMode", .handler = KeLeaveUserMode},
    {.ordinal = 0x007FU, .name = "KePulseEvent", .handler = KePulseEvent},
    {.ordinal = 0x0081U, .name = "KeQueryBasePriorityThread", .handler = KeQueryBasePriorityThread},
    {.ordinal = 0x0082U, .name = "KeQueryInterruptTime", .handler = KeQueryInterruptTime},
    {.ordinal = 0x0083U,
     .name = "KeQueryPerformanceFrequency",
     .handler = KeQueryPerformanceFrequency},
    {.ordinal = 0x0084U, .name = "KeQuerySystemTime", .handler = KeQuerySystemTime},
    {.ordinal = 0x0085U, .name = "KeRaiseIrqlToDpcLevel", .handler = KeRaiseIrqlToDpcLevel},
    {.ordinal = 0x0087U, .name = "KeReleaseMutant", .handler = KeReleaseMutant},
    {.ordinal = 0x0088U, .name = "KeReleaseSemaphore", .handler = KeReleaseSemaphore},
    {.ordinal = 0x0089U,
     .name = "KeReleaseSpinLockFromRaisedIrql",
     .handler = KeReleaseSpinLockFromRaisedIrql},
    {.ordinal = 0x008FU, .name = "KeResetEvent", .handler = KeResetEvent},
    {.ordinal = 0x0090U,
     .name = "KeRestoreFloatingPointState",
     .handler = KeRestoreFloatingPointState},
    {.ordinal = 0x0091U, .name = "KeRestoreVectorUnitState", .handler = KeRestoreVectorUnitState},
    {.ordinal = 0x0092U, .name = "KeResumeThread", .handler = KeResumeThread},
    {.ordinal = 0x0095U, .name = "KeSaveFloatingPointState", .handler = KeSaveFloatingPointState},
    {.ordinal = 0x0096U, .name = "KeSaveVectorUnitState", .handler = KeSaveVectorUnitState},
    {.ordinal = 0x0097U, .name = "KeSetAffinityThread", .handler = KeSetAffinityThread},
    {.ordinal = 0x0099U, .name = "KeSetBasePriorityThread", .handler = KeSetBasePriorityThread},
    {.ordinal = 0x009AU, .name = "KeSetCurrentProcessType", .handler = KeSetCurrentProcessType},
    {.ordinal = 0x009BU, .name = "KeSetCurrentStackPointers", .handler = KeSetCurrentStackPointers},
    {.ordinal = 0x009CU, .name = "KeSetDisableBoostThread", .handler = KeSetDisableBoostThread},
    {.ordinal = 0x009DU, .name = "KeSetEvent", .handler = KeSetEvent},
    {.ordinal = 0x009EU, .name = "KeSetEventBoostPriority", .handler = KeSetEventBoostPriority},
    {.ordinal = 0x00A2U, .name = "KeSetPriorityClassThread", .handler = KeSetPriorityClassThread},
    {.ordinal = 0x00A3U, .name = "KeSetPriorityThread", .handler = KeSetPriorityThread},
    {.ordinal = 0x00A6U, .name = "KeSetTimer", .handler = KeSetTimer},
    {.ordinal = 0x00A7U, .name = "KeSetTimerEx", .handler = KeSetTimerEx},
    {.ordinal = 0x00A8U, .name = "KeStallExecutionProcessor", .handler = KeStallExecutionProcessor},
    {.ordinal = 0x00A9U, .name = "KeSuspendThread", .handler = KeSuspendThread},
    {.ordinal = 0x00AAU, .name = "KeSweepDcacheRange", .handler = KeSweepDcacheRange},
    {.ordinal = 0x00ABU, .name = "KeSweepIcacheRange", .handler = KeSweepIcacheRange},
    {.ordinal = 0x00ACU, .name = "KeTestAlertThread", .handler = KeTestAlertThread},
    {.ordinal = 0x00AEU,
     .name = "KeTryToAcquireSpinLockAtRaisedIrql",
     .handler = KeTryToAcquireSpinLockAtRaisedIrql},
    {.ordinal = 0x00AFU, .name = "KeWaitForMultipleObjects", .handler = KeWaitForMultipleObjects},
    {.ordinal = 0x00B0U, .name = "KeWaitForSingleObject", .handler = KeWaitForSingleObject},
    {.ordinal = 0x00B1U, .name = "KfAcquireSpinLock", .handler = KfAcquireSpinLock},
    {.ordinal = 0x00B2U, .name = "KfRaiseIrql", .handler = KfRaiseIrql},
    {.ordinal = 0x00B3U, .name = "KfLowerIrql", .handler = KfLowerIrql},
    {.ordinal = 0x00B4U, .name = "KfReleaseSpinLock", .handler = KfReleaseSpinLock},

    // LDI (LZX Decompression Interface)
    {.ordinal = 0x00B5U, .name = "LDIResetDecompression", .handler = LDIResetDecompression},
    {.ordinal = 0x00B6U, .name = "LDICreateDecompression", .handler = LDICreateDecompression},
    {.ordinal = 0x00B7U, .name = "LDIDecompress", .handler = LDIDecompress},
    {.ordinal = 0x00B8U, .name = "LDIDestroyDecompression", .handler = LDIDestroyDecompression},

    {.ordinal = 0x0152U, .name = "KeTlsAlloc", .handler = KeTlsAlloc},
    {.ordinal = 0x0153U, .name = "KeTlsFree", .handler = KeTlsFree},
    {.ordinal = 0x0154U, .name = "KeTlsGetValue", .handler = KeTlsGetValue},
    {.ordinal = 0x0155U, .name = "KeTlsSetValue", .handler = KeTlsSetValue},
    {.ordinal = 0x01DFU, .name = "KiApcNormalRoutineNop", .handler = KiApcNormalRoutineNop},
    {.ordinal = 0x02F0U, .name = "KeRemoveQueueApc", .handler = KeRemoveQueueApc},

    // Memory Manager (Mm* / Nt*VirtualMemory / Nt*EncryptedMemory)
    {.ordinal = 0x00B9U, .name = "MmAllocatePhysicalMemory", .handler = MmAllocatePhysicalMemory},
    {.ordinal = 0x00BAU,
     .name = "MmAllocatePhysicalMemoryEx",
     .handler = MmAllocatePhysicalMemoryEx},
    {.ordinal = 0x00BBU, .name = "MmCreateKernelStack", .handler = MmCreateKernelStack},
    {.ordinal = 0x00BCU, .name = "MmDeleteKernelStack", .handler = MmDeleteKernelStack},
    {.ordinal = 0x00BDU, .name = "MmFreePhysicalMemory", .handler = MmFreePhysicalMemory},
    {.ordinal = 0x00BEU, .name = "MmGetPhysicalAddress", .handler = MmGetPhysicalAddress},
    {.ordinal = 0x00BFU, .name = "MmIsAddressValid", .handler = MmIsAddressValid},
    {.ordinal = 0x00C2U, .name = "MmMapIoSpace", .handler = MmMapIoSpace},
    {.ordinal = 0x00C4U, .name = "MmQueryAddressProtect", .handler = MmQueryAddressProtect},
    {.ordinal = 0x00C5U, .name = "MmQueryAllocationSize", .handler = MmQueryAllocationSize},
    {.ordinal = 0x00C6U, .name = "MmQueryStatistics", .handler = MmQueryStatistics},
    {.ordinal = 0x00C7U, .name = "MmSetAddressProtect", .handler = MmSetAddressProtect},
    {.ordinal = 0x00CAU, .name = "MmUnmapIoSpace", .handler = MmUnmapIoSpace},
    {.ordinal = 0x00CCU, .name = "NtAllocateVirtualMemory", .handler = NtAllocateVirtualMemory},
    {.ordinal = 0x00DCU, .name = "NtFreeVirtualMemory", .handler = NtFreeVirtualMemory},
    {.ordinal = 0x00E1U, .name = "NtProtectVirtualMemory", .handler = NtProtectVirtualMemory},
    {.ordinal = 0x00EEU, .name = "NtQueryVirtualMemory", .handler = NtQueryVirtualMemory},
    {.ordinal = 0x028AU, .name = "NtAllocateEncryptedMemory", .handler = NtAllocateEncryptedMemory},
    {.ordinal = 0x028BU, .name = "NtFreeEncryptedMemory", .handler = NtFreeEncryptedMemory},
    {.ordinal = 0x02A4U, .name = "KeGetImagePageTableEntry", .handler = KeGetImagePageTableEntry},

    // NT Sync, Timers, File I/O & Object Manager (Nt* / Ob*)
    {.ordinal = 0x00CDU, .name = "NtCancelTimer", .handler = NtCancelTimer},
    {.ordinal = 0x00CEU, .name = "NtClearEvent", .handler = NtClearEvent},
    {.ordinal = 0x00CFU, .name = "NtClose", .handler = NtClose},
    {.ordinal = 0x00D1U, .name = "NtCreateEvent", .handler = NtCreateEvent},
    {.ordinal = 0x00D2U, .name = "NtCreateFile", .handler = NtCreateFile},
    {.ordinal = 0x00D3U, .name = "NtCreateIoCompletion", .handler = NtCreateIoCompletion},
    {.ordinal = 0x00D4U, .name = "NtCreateMutant", .handler = NtCreateMutant},
    {.ordinal = 0x00D5U, .name = "NtCreateSemaphore", .handler = NtCreateSemaphore},
    {.ordinal = 0x00D7U, .name = "NtCreateTimer", .handler = NtCreateTimer},
    {.ordinal = 0x00D8U, .name = "NtDeleteFile", .handler = NtDeleteFile},
    {.ordinal = 0x00D9U, .name = "NtDeviceIoControlFile", .handler = NtDeviceIoControlFile},
    {.ordinal = 0x00DAU, .name = "NtDuplicateObject", .handler = NtDuplicateObject},
    {.ordinal = 0x00DBU, .name = "NtFlushBuffersFile", .handler = NtFlushBuffersFile},
    {.ordinal = 0x00DFU, .name = "NtOpenFile", .handler = NtOpenFile},
    {.ordinal = 0x00E2U, .name = "NtPulseEvent", .handler = NtPulseEvent},
    {.ordinal = 0x00E3U, .name = "NtQueueApcThread", .handler = NtQueueApcThread},
    {.ordinal = 0x00E4U, .name = "NtQueryDirectoryFile", .handler = NtQueryDirectoryFile},
    {.ordinal = 0x00E6U, .name = "NtQueryEvent", .handler = NtQueryEvent},
    {.ordinal = 0x00E7U, .name = "NtQueryFullAttributesFile", .handler = NtQueryFullAttributesFile},
    {.ordinal = 0x00E8U, .name = "NtQueryInformationFile", .handler = NtQueryInformationFile},
    {.ordinal = 0x00E9U, .name = "NtQueryIoCompletion", .handler = NtQueryIoCompletion},
    {.ordinal = 0x00EAU, .name = "NtQueryMutant", .handler = NtQueryMutant},
    {.ordinal = 0x00EBU, .name = "NtQuerySemaphore", .handler = NtQuerySemaphore},
    {.ordinal = 0x00EDU, .name = "NtQueryTimer", .handler = NtQueryTimer},
    {.ordinal = 0x00EFU,
     .name = "NtQueryVolumeInformationFile",
     .handler = NtQueryVolumeInformationFile},
    {.ordinal = 0x00F0U, .name = "NtReadFile", .handler = NtReadFile},
    {.ordinal = 0x00F1U, .name = "NtReadFileScatter", .handler = NtReadFileScatter},
    {.ordinal = 0x00F2U, .name = "NtReleaseMutant", .handler = NtReleaseMutant},
    {.ordinal = 0x00F3U, .name = "NtReleaseSemaphore", .handler = NtReleaseSemaphore},
    {.ordinal = 0x00F4U, .name = "NtRemoveIoCompletion", .handler = NtRemoveIoCompletion},
    {.ordinal = 0x00F5U, .name = "NtResumeThread", .handler = NtResumeThread},
    {.ordinal = 0x00F6U, .name = "NtSetEvent", .handler = NtSetEvent},
    {.ordinal = 0x00F7U, .name = "NtSetInformationFile", .handler = NtSetInformationFile},
    {.ordinal = 0x00F8U, .name = "NtSetIoCompletion", .handler = NtSetIoCompletion},
    {.ordinal = 0x00F9U, .name = "NtSetSystemTime", .handler = NtSetSystemTime},
    {.ordinal = 0x00FAU, .name = "NtSetTimerEx", .handler = NtSetTimerEx},
    {.ordinal = 0x00FBU,
     .name = "NtSignalAndWaitForSingleObjectEx",
     .handler = NtSignalAndWaitForSingleObjectEx},
    {.ordinal = 0x00FCU, .name = "NtSuspendThread", .handler = NtSuspendThread},
    {.ordinal = 0x00FDU, .name = "NtWaitForSingleObjectEx", .handler = NtWaitForSingleObjectEx},
    {.ordinal = 0x00FEU,
     .name = "NtWaitForMultipleObjectsEx",
     .handler = NtWaitForMultipleObjectsEx},
    {.ordinal = 0x00FFU, .name = "NtWriteFile", .handler = NtWriteFile},
    {.ordinal = 0x0100U, .name = "NtWriteFileGather", .handler = NtWriteFileGather},
    {.ordinal = 0x0101U, .name = "NtYieldExecution", .handler = NtYieldExecution},
    {.ordinal = 0x0103U, .name = "ObCreateSymbolicLink", .handler = ObCreateSymbolicLink},
    {.ordinal = 0x0104U, .name = "ObDeleteSymbolicLink", .handler = ObDeleteSymbolicLink},
    {.ordinal = 0x0105U, .name = "ObDereferenceObject", .handler = ObDereferenceObject},
    {.ordinal = 0x0107U, .name = "ObGetWaitableObject", .handler = ObGetWaitableObject},
    {.ordinal = 0x0109U, .name = "ObIsTitleObject", .handler = ObIsTitleObject},
    {.ordinal = 0x010AU,
     .name = "ObLookupAnyThreadByThreadId",
     .handler = ObLookupAnyThreadByThreadId},
    {.ordinal = 0x010BU, .name = "ObLookupThreadByThreadId", .handler = ObLookupThreadByThreadId},
    {.ordinal = 0x010DU, .name = "ObOpenObjectByName", .handler = ObOpenObjectByName},
    {.ordinal = 0x010EU, .name = "ObOpenObjectByPointer", .handler = ObOpenObjectByPointer},
    {.ordinal = 0x010FU, .name = "ObReferenceObject", .handler = ObReferenceObject},
    {.ordinal = 0x0110U, .name = "ObReferenceObjectByHandle", .handler = ObReferenceObjectByHandle},
    {.ordinal = 0x0111U, .name = "ObReferenceObjectByName", .handler = ObReferenceObjectByName},
    {.ordinal = 0x0113U, .name = "ObTranslateSymbolicLink", .handler = ObTranslateSymbolicLink},

    // Runtime Library (Rtl* / CRT Formatting / SEH)
    {.ordinal = 0x0114U,
     .name = "RtlAnsiStringToUnicodeString",
     .handler = RtlAnsiStringToUnicodeString},
    {.ordinal = 0x0119U, .name = "RtlCaptureContext", .handler = RtlCaptureContext},
    {.ordinal = 0x011AU, .name = "RtlCompareMemory", .handler = RtlCompareMemory},
    {.ordinal = 0x011BU, .name = "RtlCompareMemoryUlong", .handler = RtlCompareMemoryUlong},
    {.ordinal = 0x011CU, .name = "RtlCompareString", .handler = RtlCompareString},
    {.ordinal = 0x011DU, .name = "RtlCompareStringN", .handler = RtlCompareStringN},
    {.ordinal = 0x011EU, .name = "RtlCompareUnicodeString", .handler = RtlCompareUnicodeString},
    {.ordinal = 0x0125U, .name = "RtlEnterCriticalSection", .handler = RtlEnterCriticalSection},
    {.ordinal = 0x0126U, .name = "RtlFillMemoryUlong", .handler = RtlFillMemoryUlong},
    {.ordinal = 0x0127U, .name = "RtlFreeAnsiString", .handler = RtlFreeAnsiString},
    {.ordinal = 0x0128U, .name = "RtlFreeUnicodeString", .handler = RtlFreeUnicodeString},
    {.ordinal = 0x012BU, .name = "RtlImageXexHeaderField", .handler = RtlImageXexHeaderField},
    {.ordinal = 0x012CU, .name = "RtlInitAnsiString", .handler = RtlInitAnsiString},
    {.ordinal = 0x012DU, .name = "RtlInitUnicodeString", .handler = RtlInitUnicodeString},
    {.ordinal = 0x012EU,
     .name = "RtlInitializeCriticalSection",
     .handler = RtlInitializeCriticalSection},
    {.ordinal = 0x012FU,
     .name = "RtlInitializeCriticalSectionAndSpinCount",
     .handler = RtlInitializeCriticalSectionAndSpinCount},
    {.ordinal = 0x0130U, .name = "RtlLeaveCriticalSection", .handler = RtlLeaveCriticalSection},
    {.ordinal = 0x0133U, .name = "RtlMultiByteToUnicodeN", .handler = RtlMultiByteToUnicodeN},
    {.ordinal = 0x0135U, .name = "RtlNtStatusToDosError", .handler = RtlNtStatusToDosError},
    {.ordinal = 0x0136U, .name = "RtlRaiseException", .handler = RtlRaiseException},
    {.ordinal = 0x0139U, .name = "_scprintf", .handler = RtlScprintf},
    {.ordinal = 0x013AU, .name = "_snprintf", .handler = RtlSnprintf},
    {.ordinal = 0x013BU, .name = "sprintf", .handler = RtlSprintf},
    {.ordinal = 0x013CU, .name = "_scwprintf", .handler = RtlScwprintf},
    {.ordinal = 0x013DU, .name = "_snwprintf", .handler = RtlSnwprintf},
    {.ordinal = 0x013EU, .name = "swprintf", .handler = RtlSwprintf},
    {.ordinal = 0x013FU, .name = "RtlTimeFieldsToTime", .handler = RtlTimeFieldsToTime},
    {.ordinal = 0x0140U, .name = "RtlTimeToTimeFields", .handler = RtlTimeToTimeFields},
    {.ordinal = 0x0141U,
     .name = "RtlTryEnterCriticalSection",
     .handler = RtlTryEnterCriticalSection},
    {.ordinal = 0x0142U,
     .name = "RtlUnicodeStringToAnsiString",
     .handler = RtlUnicodeStringToAnsiString},
    {.ordinal = 0x0143U, .name = "RtlUnicodeToMultiByteN", .handler = RtlUnicodeToMultiByteN},
    {.ordinal = 0x0147U, .name = "RtlUnwind", .handler = RtlUnwind},
    {.ordinal = 0x0149U, .name = "RtlUpcaseUnicodeChar", .handler = RtlUpcaseUnicodeChar},
    {.ordinal = 0x014CU, .name = "_vscprintf", .handler = RtlVscprintf},
    {.ordinal = 0x014DU, .name = "_vsnprintf", .handler = RtlVsnprintf},
    {.ordinal = 0x014EU, .name = "vsprintf", .handler = RtlVsprintf},
    {.ordinal = 0x014FU, .name = "_vscwprintf", .handler = RtlVscwprintf},
    {.ordinal = 0x0150U, .name = "_vsnwprintf", .handler = RtlVsnwprintf},
    {.ordinal = 0x0151U, .name = "vswprintf", .handler = RtlVswprintf},
    {.ordinal = 0x01A5U, .name = "__C_specific_handler", .handler = CSpecificHandler},

    // Cryptography (XeCrypt*)
    {.ordinal = 0x0159U, .name = "XeCryptAesKey", .handler = XeCryptAesKey},
    {.ordinal = 0x015AU, .name = "XeCryptAesEcb", .handler = XeCryptAesEcb},
    {.ordinal = 0x015BU, .name = "XeCryptAesCbc", .handler = XeCryptAesCbc},
    {.ordinal = 0x0162U, .name = "XeCryptBnDwLePkcs1Format", .handler = XeCryptBnDwLePkcs1Format},
    {.ordinal = 0x0163U, .name = "XeCryptBnDwLePkcs1Verify", .handler = XeCryptBnDwLePkcs1Verify},
    {.ordinal = 0x0169U, .name = "XeCryptBnQwBeSigVerify", .handler = XeCryptBnQwBeSigVerify},
    {.ordinal = 0x016BU, .name = "XeCryptBnQwNeModExp", .handler = XeCryptBnQwNeModExp},
    {.ordinal = 0x016DU, .name = "XeCryptBnQwNeRsaPubCrypt", .handler = XeCryptBnQwNeRsaPubCrypt},
    {.ordinal = 0x0170U, .name = "XeCryptBnQw_SwapDwQwLeBe", .handler = XeCryptBnQw_SwapDwQwLeBe},
    {.ordinal = 0x0175U, .name = "XeCryptDesKey", .handler = XeCryptDesKey},
    {.ordinal = 0x0176U, .name = "XeCryptDesEcb", .handler = XeCryptDesEcb},
    {.ordinal = 0x0177U, .name = "XeCryptDesCbc", .handler = XeCryptDesCbc},
    {.ordinal = 0x0178U, .name = "XeCryptDes3Key", .handler = XeCryptDes3Key},
    {.ordinal = 0x0179U, .name = "XeCryptDes3Ecb", .handler = XeCryptDes3Ecb},
    {.ordinal = 0x017AU, .name = "XeCryptDes3Cbc", .handler = XeCryptDes3Cbc},
    {.ordinal = 0x017BU, .name = "XeCryptHmacMd5Init", .handler = XeCryptHmacMd5Init},
    {.ordinal = 0x017CU, .name = "XeCryptHmacMd5Update", .handler = XeCryptHmacMd5Update},
    {.ordinal = 0x017DU, .name = "XeCryptHmacMd5Final", .handler = XeCryptHmacMd5Final},
    {.ordinal = 0x017EU, .name = "XeCryptHmacMd5", .handler = XeCryptHmacMd5},
    {.ordinal = 0x017FU, .name = "XeCryptHmacShaInit", .handler = XeCryptHmacShaInit},
    {.ordinal = 0x0180U, .name = "XeCryptHmacShaUpdate", .handler = XeCryptHmacShaUpdate},
    {.ordinal = 0x0181U, .name = "XeCryptHmacShaFinal", .handler = XeCryptHmacShaFinal},
    {.ordinal = 0x0182U, .name = "XeCryptHmacSha", .handler = XeCryptHmacSha},
    {.ordinal = 0x0183U, .name = "XeCryptHmacShaVerify", .handler = XeCryptHmacShaVerify},
    {.ordinal = 0x0184U, .name = "XeCryptMd5Init", .handler = XeCryptMd5Init},
    {.ordinal = 0x0185U, .name = "XeCryptMd5Update", .handler = XeCryptMd5Update},
    {.ordinal = 0x0186U, .name = "XeCryptMd5Final", .handler = XeCryptMd5Final},
    {.ordinal = 0x0187U, .name = "XeCryptMd5", .handler = XeCryptMd5},
    {.ordinal = 0x018AU, .name = "XeCryptRandom", .handler = XeCryptRandom},
    {.ordinal = 0x018BU, .name = "XeCryptRc4Key", .handler = XeCryptRc4Key},
    {.ordinal = 0x018CU, .name = "XeCryptRc4Ecb", .handler = XeCryptRc4Ecb},
    {.ordinal = 0x018DU, .name = "XeCryptRc4", .handler = XeCryptRc4},
    {.ordinal = 0x018EU, .name = "XeCryptRotSumSha", .handler = XeCryptRotSumSha},
    {.ordinal = 0x018FU, .name = "XeCryptShaInit", .handler = XeCryptShaInit},
    {.ordinal = 0x0190U, .name = "XeCryptShaUpdate", .handler = XeCryptShaUpdate},
    {.ordinal = 0x0191U, .name = "XeCryptShaFinal", .handler = XeCryptShaFinal},
    {.ordinal = 0x0192U, .name = "XeCryptSha", .handler = XeCryptSha},
    {.ordinal = 0x0310U, .name = "XeCryptSha256Init", .handler = XeCryptSha256Init},
    {.ordinal = 0x0311U, .name = "XeCryptSha256Update", .handler = XeCryptSha256Update},
    {.ordinal = 0x0312U, .name = "XeCryptSha256Final", .handler = XeCryptSha256Final},
    {.ordinal = 0x0313U, .name = "XeCryptSha256", .handler = XeCryptSha256},
    {.ordinal = 0x0314U, .name = "XeCryptSha384Init", .handler = XeCryptSha384Init},
    {.ordinal = 0x0315U, .name = "XeCryptSha384Update", .handler = XeCryptSha384Update},
    {.ordinal = 0x0318U, .name = "XeCryptSha384Final", .handler = XeCryptSha384Final},
    {.ordinal = 0x031EU, .name = "XeCryptSha384", .handler = XeCryptSha384},
    {.ordinal = 0x031FU, .name = "XeCryptSha512Init", .handler = XeCryptSha512Init},
    {.ordinal = 0x0323U, .name = "XeCryptSha512Update", .handler = XeCryptSha512Update},
    {.ordinal = 0x0324U, .name = "XeCryptSha512Final", .handler = XeCryptSha512Final},
    {.ordinal = 0x0325U, .name = "XeCryptSha512", .handler = XeCryptSha512},

    // XEX Module Loader (Xex*)
    {.ordinal = 0x0194U,
     .name = "XexCheckExecutablePrivilege",
     .handler = XexCheckExecutablePrivilege},
    {.ordinal = 0x0195U, .name = "XexGetModuleHandle", .handler = XexGetModuleHandle},
    {.ordinal = 0x0196U, .name = "XexGetModuleSection", .handler = XexGetModuleSection},
    {.ordinal = 0x0197U, .name = "XexGetProcedureAddress", .handler = XexGetProcedureAddress},
    {.ordinal = 0x0199U, .name = "XexLoadImage", .handler = XexLoadImage},
    {.ordinal = 0x019AU, .name = "XexLoadImageFromMemory", .handler = XexLoadImageFromMemory},
    {.ordinal = 0x019BU, .name = "XexLoadImageHeaders", .handler = XexLoadImageHeaders},
    {.ordinal = 0x019CU, .name = "XexPcToFileHeader", .handler = XexPcToFileHeader},
    {.ordinal = 0x01A1U, .name = "XexUnloadImage", .handler = XexUnloadImage},
    {.ordinal = 0x0246U, .name = "XeKeysGetConsoleID", .handler = XeKeysGetConsoleID},
    {.ordinal = 0x0256U,
     .name = "XeKeysConsolePrivateKeySign",
     .handler = XeKeysConsolePrivateKeySign},
    {.ordinal = 0x0257U,
     .name = "XeKeysConsoleSignatureVerification",
     .handler = XeKeysConsoleSignatureVerification},
    {.ordinal = 0x0259U, .name = "StfsCreateDevice", .handler = StfsCreateDevice},
    {.ordinal = 0x025AU, .name = "StfsControlDevice", .handler = StfsControlDevice},

    // Video Bridge (Vd*)
    {.ordinal = 0x01B0U, .name = "VdBlockUntilGUIIdle", .handler = VdBlockUntilGUIIdle},
    {.ordinal = 0x01B1U,
     .name = "VdCallGraphicsNotificationRoutines",
     .handler = VdCallGraphicsNotificationRoutines},
    {.ordinal = 0x01B4U,
     .name = "VdEnableDisableClockGating",
     .handler = VdEnableDisableClockGating},
    {.ordinal = 0x01B6U,
     .name = "VdEnableRingBufferRPtrWriteBack",
     .handler = VdEnableRingBufferRPtrWriteBack},
    {.ordinal = 0x01B9U, .name = "VdGetCurrentDisplayGamma", .handler = VdGetCurrentDisplayGamma},
    {.ordinal = 0x01BAU,
     .name = "VdGetCurrentDisplayInformation",
     .handler = VdGetCurrentDisplayInformation},
    {.ordinal = 0x01BBU, .name = "VdGetDisplayModeOverride", .handler = VdGetDisplayModeOverride},
    {.ordinal = 0x01BCU, .name = "VdGetGraphicsAsicID", .handler = VdGetGraphicsAsicID},
    {.ordinal = 0x01BDU, .name = "VdGetSystemCommandBuffer", .handler = VdGetSystemCommandBuffer},
    {.ordinal = 0x01C2U, .name = "VdInitializeEngines", .handler = VdInitializeEngines},
    {.ordinal = 0x01C3U, .name = "VdInitializeRingBuffer", .handler = VdInitializeRingBuffer},
    {.ordinal = 0x01C4U, .name = "VdInitializeScaler", .handler = VdInitializeScaler},
    {.ordinal = 0x01C5U,
     .name = "VdInitializeScalerCommandBuffer",
     .handler = VdInitializeScalerCommandBuffer},
    {.ordinal = 0x01C6U, .name = "VdIsHSIOTrainingSucceeded", .handler = VdIsHSIOTrainingSucceeded},
    {.ordinal = 0x01C7U, .name = "VdPersistDisplay", .handler = VdPersistDisplay},
    {.ordinal = 0x01C8U,
     .name = "VdQuerySystemCommandBuffer",
     .handler = VdQuerySystemCommandBuffer},
    {.ordinal = 0x01C9U, .name = "VdQueryVideoFlags", .handler = VdQueryVideoFlags},
    {.ordinal = 0x01CAU, .name = "VdQueryVideoMode", .handler = VdQueryVideoMode},
    {.ordinal = 0x01CDU,
     .name = "VdRegisterGraphicsNotification",
     .handler = VdRegisterGraphicsNotification},
    {.ordinal = 0x01D3U, .name = "VdSetDisplayMode", .handler = VdSetDisplayMode},
    {.ordinal = 0x01D4U, .name = "VdSetDisplayModeOverride", .handler = VdSetDisplayModeOverride},
    {.ordinal = 0x01D5U,
     .name = "VdSetGraphicsInterruptCallback",
     .handler = VdSetGraphicsInterruptCallback},
    {.ordinal = 0x01D8U, .name = "VdSetSystemCommandBuffer", .handler = VdSetSystemCommandBuffer},
    {.ordinal = 0x01D9U,
     .name = "VdSetSystemCommandBufferGpuIdentifierAddress",
     .handler = VdSetSystemCommandBufferGpuIdentifierAddress},
    {.ordinal = 0x01DBU, .name = "VdSwap", .handler = VdSwap},
    {.ordinal = 0x01DCU, .name = "VdShutdownEngines", .handler = VdShutdownEngines},
    {.ordinal = 0x025BU, .name = "VdSwap", .handler = VdSwap},
    {.ordinal = 0x0269U, .name = "VdRetrainEDRAM", .handler = VdRetrainEDRAM},
    {.ordinal = 0x026AU, .name = "VdRetrainEDRAMWorker", .handler = VdRetrainEDRAMWorker},
    {.ordinal = 0x0369U, .name = "VdSet3dVideoFormat", .handler = VdSet3dVideoFormat},

    // Audio & XMA Bridge (XAudio* / XMA*)
    {.ordinal = 0x01F3U,
     .name = "XAudioRegisterRenderDriverClient",
     .handler = XAudioRegisterRenderDriverClient},
    {.ordinal = 0x01F4U,
     .name = "XAudioUnregisterRenderDriverClient",
     .handler = XAudioUnregisterRenderDriverClient},
    {.ordinal = 0x01F5U,
     .name = "XAudioSubmitRenderDriverFrame",
     .handler = XAudioSubmitRenderDriverFrame},
    {.ordinal = 0x01F7U,
     .name = "XAudioGetVoiceCategoryVolumeChangeMask",
     .handler = XAudioGetVoiceCategoryVolumeChangeMask},
    {.ordinal = 0x01F8U,
     .name = "XAudioGetVoiceCategoryVolume",
     .handler = XAudioGetVoiceCategoryVolume},
    {.ordinal = 0x01F9U,
     .name = "XAudioSetVoiceCategoryVolume",
     .handler = XAudioSetVoiceCategoryVolume},
    {.ordinal = 0x01FFU, .name = "XAudioGetSpeakerConfig", .handler = XAudioGetSpeakerConfig},
    {.ordinal = 0x034DU, .name = "XAudioEnableDucker", .handler = XAudioEnableDucker},
    {.ordinal = 0x0350U, .name = "XAudioGetDuckerLevel", .handler = XAudioGetDuckerLevel},
    {.ordinal = 0x0351U, .name = "XAudioGetDuckerThreshold", .handler = XAudioGetDuckerThreshold},
    {.ordinal = 0x0353U, .name = "XAudioGetDuckerAttackTime", .handler = XAudioGetDuckerAttackTime},
    {.ordinal = 0x0355U,
     .name = "XAudioGetDuckerReleaseTime",
     .handler = XAudioGetDuckerReleaseTime},
    {.ordinal = 0x0357U, .name = "XAudioGetDuckerHoldTime", .handler = XAudioGetDuckerHoldTime},
    {.ordinal = 0x021AU, .name = "XUsbcamSetCaptureMode", .handler = XUsbcamSetCaptureMode},
    {.ordinal = 0x021BU, .name = "XUsbcamGetConfig", .handler = XUsbcamGetConfig},
    {.ordinal = 0x021CU, .name = "XUsbcamSetConfig", .handler = XUsbcamSetConfig},
    {.ordinal = 0x021DU, .name = "XUsbcamGetState", .handler = XUsbcamGetState},
    {.ordinal = 0x021EU, .name = "XUsbcamReadFrame", .handler = XUsbcamReadFrame},
    {.ordinal = 0x021FU, .name = "XUsbcamSnapshot", .handler = XUsbcamSnapshot},
    {.ordinal = 0x0220U, .name = "XUsbcamSetView", .handler = XUsbcamSetView},
    {.ordinal = 0x0221U, .name = "XUsbcamGetView", .handler = XUsbcamGetView},
    {.ordinal = 0x0222U, .name = "XUsbcamCreate", .handler = XUsbcamCreate},
    {.ordinal = 0x0223U, .name = "XUsbcamDestroy", .handler = XUsbcamDestroy},
    {.ordinal = 0x030DU, .name = "PsCamDeviceRequest", .handler = PsCamDeviceRequest},

    // Event Tracing (ETX / ETW Telemetry Producers)
    {.ordinal = 0x0332U, .name = "EtxProducerLogEvent", .handler = EtxProducerLogEvent},
    {.ordinal = 0x0334U, .name = "EtxProducerRegister", .handler = EtxProducerRegister},
    {.ordinal = 0x0335U, .name = "EtxProducerUnregister", .handler = EtxProducerUnregister},
    {.ordinal = 0x0224U, .name = "XMACreateContext", .handler = XMACreateContext},
    {.ordinal = 0x0225U, .name = "XMAInitializeContext", .handler = XMAInitializeContext},
    {.ordinal = 0x0226U, .name = "XMAReleaseContext", .handler = XMAReleaseContext},
    {.ordinal = 0x0227U, .name = "XMAEnableContext", .handler = XMAEnableContext},
    {.ordinal = 0x0228U, .name = "XMADisableContext", .handler = XMADisableContext},
    {.ordinal = 0x0229U,
     .name = "XMAGetOutputBufferWriteOffset",
     .handler = XMAGetOutputBufferWriteOffset},
    {.ordinal = 0x022AU,
     .name = "XMASetOutputBufferReadOffset",
     .handler = XMASetOutputBufferReadOffset},
    {.ordinal = 0x022BU,
     .name = "XMAGetOutputBufferReadOffset",
     .handler = XMAGetOutputBufferReadOffset},
    {.ordinal = 0x022CU, .name = "XMASetOutputBufferValid", .handler = XMASetOutputBufferValid},
    {.ordinal = 0x022DU, .name = "XMAIsOutputBufferValid", .handler = XMAIsOutputBufferValid},
    {.ordinal = 0x022EU, .name = "XMASetInputBuffer0Valid", .handler = XMASetInputBuffer0Valid},
    {.ordinal = 0x022FU, .name = "XMAIsInputBuffer0Valid", .handler = XMAIsInputBuffer0Valid},
    {.ordinal = 0x0230U, .name = "XMASetInputBuffer1Valid", .handler = XMASetInputBuffer1Valid},
    {.ordinal = 0x0231U, .name = "XMAIsInputBuffer1Valid", .handler = XMAIsInputBuffer1Valid},
    {.ordinal = 0x0232U, .name = "XMASetInputBuffer0", .handler = XMASetInputBuffer0},
    {.ordinal = 0x0233U, .name = "XMASetInputBuffer1", .handler = XMASetInputBuffer1},
    {.ordinal = 0x0234U, .name = "XMAGetPacketMetadata", .handler = XMAGetPacketMetadata},
    {.ordinal = 0x0235U, .name = "XMABlockWhileInUse", .handler = XMABlockWhileInUse},
    {.ordinal = 0x0236U, .name = "XMASetLoopData", .handler = XMASetLoopData},
    {.ordinal = 0x0237U,
     .name = "XMASetInputBufferReadOffset",
     .handler = XMASetInputBufferReadOffset},
    {.ordinal = 0x0238U,
     .name = "XMAGetInputBufferReadOffset",
     .handler = XMAGetInputBufferReadOffset},

    // Non-colliding extended convenience aliases (outside retail Xbox 360 range 0x0001..0x0360)
    {.ordinal = 0x03F0U, .name = "KeQueryPerformanceCounter", .handler = KeQueryPerformanceCounter},
    {.ordinal = 0x03F1U, .name = "VdGetCurrentDisplayMode", .handler = VdGetCurrentDisplayMode},
};

inline constexpr std::size_t k_exported_variable_count = 22U;

struct StateRegistry {
  std::mutex mutex;
  std::unordered_map<KernelState*, std::shared_ptr<XboxkrnlState>> by_kernel;
};

[[nodiscard]] StateRegistry& GlobalStateRegistry() {
  static StateRegistry registry;
  return registry;
}

void SeedDefaultXConfig(std::unordered_map<std::uint32_t, std::vector<std::uint8_t>>& map) {
  auto put_be32 = [&](std::uint16_t cat, std::uint16_t set, std::uint32_t val) {
    std::vector<std::uint8_t> bytes(4U);
    base::StoreBigEndian<std::uint32_t>(bytes.data(), val);
    map[(static_cast<std::uint32_t>(cat) << 16U) | set] = std::move(bytes);
  };
  auto put_bytes = [&](std::uint16_t cat, std::uint16_t set,
                       std::initializer_list<std::uint8_t> list) {
    map[(static_cast<std::uint32_t>(cat) << 16U) | set] = std::vector<std::uint8_t>(list);
  };

  // Category 0x0001: XCONFIG_SECURED_CATEGORY
  // Category 0x0001: XCONFIG_CONSOLE_CATEGORY (and legacy secured alias)
  put_be32(0x0001U, 0x0001U, 0x00001000U);                                  // AV_REGION / CONSOLE
  put_bytes(0x0001U, 0x0002U, {0x00U, 0x50U, 0xF2U, 0x00U, 0x00U, 0x01U});  // MAC_ADDRESS

  // Category 0x0002: XCONFIG_SECURED_CATEGORY (authentic Xbox 360 layout; retains legacy 0x0003+
  // keys so existing callers/tests remain compatible).
  put_bytes(0x0002U, 0x0001U, {0x00U, 0x50U, 0xF2U, 0x00U, 0x00U, 0x01U});  // SECURED_MAC_ADDRESS
  put_be32(0x0002U, 0x0002U, 0x00001000U);  // SECURED_AV_REGION (NTSC-M)
  put_be32(0x0002U, 0x0003U, 0x00000001U);  // LANGUAGE = English (1)
  put_be32(0x0002U, 0x0004U, 0x00040000U);  // VIDEO_FLAGS = HD 720p
  put_be32(0x0002U, 0x0005U, 0x00010001U);  // AUDIO_FLAGS
  put_be32(0x0002U, 0x0006U, 0x00000000U);  // RETAIL_FLAGS
  put_bytes(0x0002U, 0x0007U, {103U});      // COUNTRY = US (103)
  put_be32(0x0002U, 0x0009U, 0x00000000U);  // PC_FLAGS
  put_be32(0x0002U, 0x000AU, 0x00000000U);  // ARCADE_FLAGS
  put_be32(0x0002U, 0x000BU, 0x00000001U);  // AV_PACK = HDMI
  put_be32(0x0002U, 0x000EU, 103U);         // LOCALE = US

  // Category 0x0003: XCONFIG_USER_CATEGORY (authentic Xbox 360 retail setting IDs & widths)
  put_be32(0x0003U, 0x0001U, 0x00000000U);  // TIME_ZONE_BIAS = UTC
  put_be32(0x0003U, 0x0002U, 0x00000000U);  // TIME_ZONE_STD_NAME (4-byte packed ID)
  put_be32(0x0003U, 0x0003U, 0x00000000U);  // TIME_ZONE_DLT_NAME (4-byte packed ID)
  put_be32(0x0003U, 0x0004U, 0x00000000U);  // TIME_ZONE_STD_DATE (4-byte packed date)
  put_be32(0x0003U, 0x0005U, 0x00000000U);  // TIME_ZONE_DLT_DATE (4-byte packed date)
  put_be32(0x0003U, 0x0006U, 0x00000000U);  // TIME_ZONE_STD_BIAS
  put_be32(0x0003U, 0x0007U, 0x00000000U);  // TIME_ZONE_DLT_BIAS
  put_be32(0x0003U, 0x0008U, 0x00000000U);  // TIME_ZONE_FLAGS
  put_be32(0x0003U, 0x0009U, 0x00000001U);  // LANGUAGE = English (1)
  put_be32(0x0003U, 0x000AU, 0x00040000U);  // VIDEO_FLAGS = HD 720p
  put_be32(0x0003U, 0x000BU, 0x00010001U);  // AUDIO_FLAGS = Surround+AC3
  put_be32(0x0003U, 0x000CU, 0x00000000U);  // RETAIL_FLAGS
  put_be32(0x0003U, 0x000DU, 0x00000000U);  // DEVKIT_FLAGS
  put_bytes(0x0003U, 0x000EU, {103U});      // COUNTRY = US (103, 1 byte)
  put_be32(0x0003U, 0x000FU, 0x00000000U);  // PC_FLAGS
  put_be32(0x0003U, 0x0010U, 0x00000000U);  // ARCADE_FLAGS
  put_be32(0x0003U, 0x0011U, 0x00000000U);  // AV_COMPONENT_SCREENSZ
  put_be32(0x0003U, 0x0012U, 0x00000000U);  // AV_VGA_SCREENSZ
  put_be32(0x0003U, 0x0013U, 0x00000000U);  // AV_COMPONENT_SETTINGS
  put_be32(0x0003U, 0x0014U, 0x00000000U);  // AV_VGA_SETTINGS
  put_be32(0x0003U, 0x0015U, 0x00000000U);  // AV_HDMI_SETTINGS
  put_be32(0x0003U, 0x0016U, 0x00000000U);  // PC_GAME
  put_be32(0x0003U, 0x0017U, 0x00000000U);  // PC_MOVIE
  put_be32(0x0003U, 0x0018U, 103U);         // LOCALE = US
}

[[nodiscard]] std::uint32_t AllocateObjectTypeDescriptor(KernelState& ks, std::uint32_t pool_tag) {
  const std::uint32_t addr = ks.AllocateKernelMemory(16U, 16U);
  if (addr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    ks.memory()->Write<std::uint32_t>(addr + 0U, pool_tag);
  }
  return addr;
}

void AllocateAndRegisterKernelVariables(KernelState& ks, XboxkrnlState& state) {
  memory::Memory* mem = ks.memory();
  HleThunkDispatcher& disp = ks.hle_dispatcher();

  const auto alloc_var = [&](std::size_t size, std::size_t align = 16U) -> std::uint32_t {
    return ks.AllocateKernelMemory(size, align);
  };

  // 1. XboxKrnlVersion (2.0.17559.0) & XboxKrnlBaseVersion
  state.vars.xbox_krnl_version = alloc_var(sizeof(GuestXboxKrnlVersion));
  state.vars.xbox_krnl_base_version = alloc_var(sizeof(GuestXboxKrnlVersion));
  if (mem != nullptr && mem->IsInitialized()) {
    GuestXboxKrnlVersion ver{};
    ver.major = 2U;
    ver.minor = 0U;
    ver.build = 17559U;
    ver.qfe = 0U;
    if (state.vars.xbox_krnl_version != 0U) {
      mem->CopyToGuest(state.vars.xbox_krnl_version, &ver, sizeof(ver));
    }
    if (state.vars.xbox_krnl_base_version != 0U) {
      mem->CopyToGuest(state.vars.xbox_krnl_base_version, &ver, sizeof(ver));
    }
  }

  // 2. XboxHardwareInfo (retail Xenon 6 hardware threads)
  state.vars.xbox_hardware_info = alloc_var(sizeof(GuestXboxHardwareInfo));
  if (mem != nullptr && mem->IsInitialized() && state.vars.xbox_hardware_info != 0U) {
    GuestXboxHardwareInfo hw{};
    hw.flags = 0x00000000U;
    hw.number_of_processors = 6U;
    hw.pci_bridge_revision_id = 0U;
    hw.bldr_magic = 0x584DU;
    hw.bldr_flags = 0U;
    mem->CopyToGuest(state.vars.xbox_hardware_info, &hw, sizeof(hw));
  }

  // 3. ExConsoleGameRegion (NTSC-U / North America 0x000000FF)
  state.vars.ex_console_game_region = alloc_var(4U);
  if (mem != nullptr && mem->IsInitialized() && state.vars.ex_console_game_region != 0U) {
    mem->Write<std::uint32_t>(state.vars.ex_console_game_region, 0x000000FFU);
  }

  // 4. ExLoadedCommandLine & ExLoadedImageName
  state.vars.ex_loaded_command_line = alloc_var(512U);
  state.vars.ex_loaded_image_name = alloc_var(256U);
  if (mem != nullptr && mem->IsInitialized()) {
    if (state.vars.ex_loaded_command_line != 0U) {
      (void)WriteGuestString(*mem, state.vars.ex_loaded_command_line, "default.xex", 512U);
    }
    if (state.vars.ex_loaded_image_name != 0U) {
      (void)WriteGuestString(*mem, state.vars.ex_loaded_image_name, R"(\Device\Cdrom0\default.xex)",
                             256U);
    }
  }

  // 5. KeTimeStampBundle
  state.vars.ke_timestamp_bundle = alloc_var(sizeof(GuestTimestampBundle));
  ks.set_ke_timestamp_bundle_guest_addr(state.vars.ke_timestamp_bundle);
  ks.RefreshKeTimeStampBundle();

  // 6. Monitor pointers & XexExecutableModuleHandle (backed by full GuestLdrDataTableEntry)
  state.vars.ke_cert_monitor_data = alloc_var(4U);
  state.vars.ke_debug_monitor_data = alloc_var(4U);
  state.vars.xex_executable_module_handle = alloc_var(4U);
  const std::uint32_t exe_handle_target = alloc_var(sizeof(GuestLdrDataTableEntry));
  if (mem != nullptr && mem->IsInitialized() && state.vars.xex_executable_module_handle != 0U) {
    mem->Write<std::uint32_t>(state.vars.xex_executable_module_handle, exe_handle_target);
  }

  // 7. Kernel Object Types (distinct non-zero descriptors)
  state.vars.ex_thread_object_type = AllocateObjectTypeDescriptor(ks, 0x54687264U);
  state.vars.ex_event_object_type = AllocateObjectTypeDescriptor(ks, 0x45766E74U);
  state.vars.ex_mutant_object_type = AllocateObjectTypeDescriptor(ks, 0x4D757461U);
  state.vars.ex_semaphore_object_type = AllocateObjectTypeDescriptor(ks, 0x53656D61U);
  state.vars.ex_timer_object_type = AllocateObjectTypeDescriptor(ks, 0x54696D72U);
  state.vars.io_file_object_type = AllocateObjectTypeDescriptor(ks, 0x46696C65U);
  state.vars.ob_directory_object_type = AllocateObjectTypeDescriptor(ks, 0x44697220U);
  state.vars.ob_symbolic_link_object_type = AllocateObjectTypeDescriptor(ks, 0x53796D4CU);

  // 8. Video globals (VdGpuClockInMHz = 500 MHz Xenos R500)
  state.vars.vd_global_device = alloc_var(4U);
  state.vars.vd_global_xam_device = alloc_var(4U);
  state.vars.vd_gpu_clock_in_mhz = alloc_var(4U);
  state.vars.vd_hsio_calibration_lock = alloc_var(sizeof(GuestRtlCriticalSection));
  if (mem != nullptr && mem->IsInitialized() && state.vars.vd_gpu_clock_in_mhz != 0U) {
    mem->Write<std::uint32_t>(state.vars.vd_gpu_clock_in_mhz, 500U);
  }

  // Register every exported kernel variable at its authentic Xbox 360 retail NT ordinal.
  disp.RegisterVariable(k_xboxkrnl_lib, 0x000CU, "ExConsoleGameRegion",
                        state.vars.ex_console_game_region);
  disp.RegisterVariable(k_xboxkrnl_lib, 0x000EU, "ExEventObjectType",
                        state.vars.ex_event_object_type);
  disp.RegisterVariable(k_xboxkrnl_lib, 0x0012U, "ExMutantObjectType",
                        state.vars.ex_mutant_object_type);
  disp.RegisterVariable(k_xboxkrnl_lib, 0x0017U, "ExSemaphoreObjectType",
                        state.vars.ex_semaphore_object_type);
  disp.RegisterVariable(k_xboxkrnl_lib, 0x001BU, "ExThreadObjectType",
                        state.vars.ex_thread_object_type);
  disp.RegisterVariable(k_xboxkrnl_lib, 0x001CU, "ExTimerObjectType",
                        state.vars.ex_timer_object_type);
  disp.RegisterVariable(k_xboxkrnl_lib, 0x003EU, "IoFileObjectType",
                        state.vars.io_file_object_type);
  disp.RegisterVariable(k_xboxkrnl_lib, 0x0059U, "KeDebugMonitorData",
                        state.vars.ke_debug_monitor_data);
  disp.RegisterVariable(k_xboxkrnl_lib, 0x00ADU, "KeTimeStampBundle",
                        state.vars.ke_timestamp_bundle);
  disp.RegisterVariable(k_xboxkrnl_lib, 0x0106U, "ObDirectoryObjectType",
                        state.vars.ob_directory_object_type);
  disp.RegisterVariable(k_xboxkrnl_lib, 0x0112U, "ObSymbolicLinkObjectType",
                        state.vars.ob_symbolic_link_object_type);
  disp.RegisterVariable(k_xboxkrnl_lib, 0x0156U, "XboxHardwareInfo", state.vars.xbox_hardware_info);
  disp.RegisterVariable(k_xboxkrnl_lib, 0x0157U, "XboxKrnlBaseVersion",
                        state.vars.xbox_krnl_base_version);
  disp.RegisterVariable(k_xboxkrnl_lib, 0x0158U, "XboxKrnlVersion", state.vars.xbox_krnl_version);
  disp.RegisterVariable(k_xboxkrnl_lib, 0x0193U, "XexExecutableModuleHandle",
                        state.vars.xex_executable_module_handle);
  disp.RegisterVariable(k_xboxkrnl_lib, 0x01AEU, "ExLoadedCommandLine",
                        state.vars.ex_loaded_command_line);
  disp.RegisterVariable(k_xboxkrnl_lib, 0x01AFU, "ExLoadedImageName",
                        state.vars.ex_loaded_image_name);
  disp.RegisterVariable(k_xboxkrnl_lib, 0x01BEU, "VdGlobalDevice", state.vars.vd_global_device);
  disp.RegisterVariable(k_xboxkrnl_lib, 0x01BFU, "VdGlobalXamDevice",
                        state.vars.vd_global_xam_device);
  disp.RegisterVariable(k_xboxkrnl_lib, 0x01C0U, "VdGpuClockInMHz", state.vars.vd_gpu_clock_in_mhz);
  disp.RegisterVariable(k_xboxkrnl_lib, 0x01C1U, "VdHSIOCalibrationLock",
                        state.vars.vd_hsio_calibration_lock);
  disp.RegisterVariable(k_xboxkrnl_lib, 0x0266U, "KeCertMonitorData",
                        state.vars.ke_cert_monitor_data);
}

}  // namespace

XboxkrnlState::XboxkrnlState() {
  voice_category_volumes.fill(1.0F);
  SeedDefaultXConfig(xconfig_settings);
}

std::shared_ptr<XboxkrnlState> GetXboxkrnlState(KernelState& ks) {
  StateRegistry& reg = GlobalStateRegistry();
  std::scoped_lock lock(reg.mutex);
  auto& entry = reg.by_kernel[&ks];
  if (!entry) {
    entry = std::make_shared<XboxkrnlState>();
  }
  return entry;
}

std::shared_ptr<XboxkrnlState> ResetXboxkrnlState(KernelState& ks) {
  auto fresh = std::make_shared<XboxkrnlState>();
  StateRegistry& reg = GlobalStateRegistry();
  std::scoped_lock lock(reg.mutex);
  reg.by_kernel[&ks] = fresh;
  return fresh;
}

std::uint32_t ObjectTypeToGuestTypePtr(const XboxkrnlState& state, ObjectType type) noexcept {
  switch (type) {
    case ObjectType::kThread:
      return state.vars.ex_thread_object_type;
    case ObjectType::kEvent:
      return state.vars.ex_event_object_type;
    case ObjectType::kMutant:
      return state.vars.ex_mutant_object_type;
    case ObjectType::kSemaphore:
      return state.vars.ex_semaphore_object_type;
    case ObjectType::kTimer:
      return state.vars.ex_timer_object_type;
    case ObjectType::kFile:
      return state.vars.io_file_object_type;
    default:
      return 0U;
  }
}

std::optional<ObjectType> GuestTypePtrToObjectType(const XboxkrnlState& state,
                                                   std::uint32_t type_ptr) noexcept {
  if (type_ptr == 0U) {
    return std::nullopt;
  }
  if (type_ptr == state.vars.ex_thread_object_type) {
    return ObjectType::kThread;
  }
  if (type_ptr == state.vars.ex_event_object_type) {
    return ObjectType::kEvent;
  }
  if (type_ptr == state.vars.ex_mutant_object_type) {
    return ObjectType::kMutant;
  }
  if (type_ptr == state.vars.ex_semaphore_object_type) {
    return ObjectType::kSemaphore;
  }
  if (type_ptr == state.vars.ex_timer_object_type) {
    return ObjectType::kTimer;
  }
  if (type_ptr == state.vars.io_file_object_type) {
    return ObjectType::kFile;
  }
  return std::nullopt;
}

void RegisterXboxkrnlExports(KernelState& ks) {
  ResetXboxkrnlLdiState(ks);
  const std::shared_ptr<XboxkrnlState> state = ResetXboxkrnlState(ks);
  AllocateAndRegisterKernelVariables(ks, *state);
  if (ks.executable_module() != nullptr) {
    SyncExecutableModuleHandle(ks);
  }

  HleThunkDispatcher& disp = ks.hle_dispatcher();
  for (const FunctionOrdinalEntry& entry : k_function_table) {
    (void)disp.RegisterHandler(k_xboxkrnl_lib, entry.ordinal, entry.name, entry.handler);
  }

  XELLO_LOG_INFO(base::LogCategory::kKernel,
                 "Registered {} xboxkrnl.exe HLE exports ({} functions + {} kernel variables)",
                 RegisteredXboxkrnlExportCount(), std::size(k_function_table),
                 k_exported_variable_count);
}

std::uint32_t EnsureModuleLdrEntry(KernelState& ks, XexModule* mod) {
  memory::Memory* mem = ks.memory();
  if (mod == nullptr || mem == nullptr || !mem->IsInitialized()) {
    return 0U;
  }

  const std::shared_ptr<XboxkrnlState> state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->misc_mutex);

  std::uint32_t ldr_va = mod->ldr_entry_guest_addr();
  if (ldr_va == 0U && mod == ks.executable_module() &&
      state->vars.xex_executable_module_handle != 0U) {
    ldr_va = mem->Read<std::uint32_t>(state->vars.xex_executable_module_handle);
  }
  if (ldr_va == 0U) {
    ldr_va = ks.AllocateKernelMemory(sizeof(GuestLdrDataTableEntry), 16U);
    if (ldr_va == 0U) {
      return 0U;
    }
  }

  // Allocate and write UTF-16BE FullDllName and BaseDllName if not yet initialized.
  GuestLdrDataTableEntry existing{};
  mem->CopyFromGuest(&existing, ldr_va, sizeof(existing));

  const std::string raw_name = mod->name().empty() ? std::string("default.xex") : mod->name();
  const std::size_t slash_pos = raw_name.find_last_of("\\/");
  const std::string base_name =
      (slash_pos == std::string::npos) ? raw_name : raw_name.substr(slash_pos + 1U);
  const std::string full_name =
      (slash_pos == std::string::npos) ? ("game:\\" + base_name) : raw_name;

  const auto write_utf16_string = [&](const std::string& text,
                                      std::uint32_t existing_buf) -> GuestUnicodeString {
    const std::size_t char_count = std::min<std::size_t>(text.size(), 255U);
    const auto buf_bytes = static_cast<std::uint32_t>((char_count + 1U) * 2U);
    std::uint32_t buf_va = existing_buf;
    if (buf_va == 0U) {
      buf_va = ks.AllocateKernelMemory(std::max<std::uint32_t>(buf_bytes, 512U), 4U);
    }
    GuestUnicodeString ustr{};
    if (buf_va != 0U) {
      for (std::size_t i = 0U; i < char_count; ++i) {
        mem->Write<std::uint16_t>(buf_va + static_cast<std::uint32_t>(i * 2U),
                                  static_cast<std::uint16_t>(static_cast<unsigned char>(text[i])));
      }
      mem->Write<std::uint16_t>(buf_va + static_cast<std::uint32_t>(char_count * 2U), 0U);
      ustr.length = static_cast<std::uint16_t>(char_count * 2U);
      ustr.maximum_length = static_cast<std::uint16_t>((char_count + 1U) * 2U);
      ustr.buffer = buf_va;
    }
    return ustr;
  };

  GuestLdrDataTableEntry ldr{};
  ldr.in_load_order_flink = ldr_va;
  ldr.in_load_order_blink = ldr_va;
  ldr.in_closure_order_flink = ldr_va + 0x08U;
  ldr.in_closure_order_blink = ldr_va + 0x08U;
  ldr.in_init_order_flink = ldr_va + 0x10U;
  ldr.in_init_order_blink = ldr_va + 0x10U;
  const std::uint32_t base_addr = mod->base_address();
  std::uint32_t nt_hdrs_va = base_addr;
  if (base_addr != 0U && mod->mapped_size() >= 0x40U &&
      mem->QueryProtect(base_addr) != memory::PageAccess::kNoAccess) {
    const std::uint8_t* dos_bytes = mem->TranslateVirtual(base_addr);
    if (dos_bytes != nullptr && dos_bytes[0] == 'M' && dos_bytes[1] == 'Z') {
      const auto e_lfanew = base::LoadLittleEndian<std::uint32_t>(
          reinterpret_cast<const std::byte*>(dos_bytes + 0x3CU));
      if (e_lfanew < mod->mapped_size() && e_lfanew + 4U <= mod->mapped_size()) {
        nt_hdrs_va = base_addr + e_lfanew;
      }
    }
  }
  ldr.nt_headers_base = nt_hdrs_va;
  ldr.image_base = base_addr;
  ldr.size_of_nt_image = (mod->mapped_size() != 0U) ? mod->mapped_size() : mod->image_size();
  ldr.full_dll_name = write_utf16_string(full_name, existing.full_dll_name.buffer);
  ldr.base_dll_name = write_utf16_string(base_name, existing.base_dll_name.buffer);
  ldr.flags = 0x00004000U;
  ldr.size_of_full_image = mod->image_size();
  ldr.entry_point = mod->entry_point();
  ldr.load_count = 1U;
  const std::string key = ExportResolver::NormalizeLibraryName(mod->name());
  std::uint16_t tls_idx = ks.GetOrAssignModuleTlsIndex(mod);
  if (mod != ks.executable_module() && tls_idx != 0xFFFFU) {
    state->module_tls_indices[key] = tls_idx;
    state->next_dll_tls_index = std::max<std::uint16_t>(state->next_dll_tls_index,
                                                        static_cast<std::uint16_t>(tls_idx + 1U));
  }
  ldr.tls_index = tls_idx;
  ldr.dll_base_original = base_addr;
  ldr.checksum = mod->headers().checksum;
  ldr.time_date_stamp = mod->headers().timestamp;
  ldr.xex_header_base = mod->xex_header_guest_addr();
  mem->CopyToGuest(ldr_va, &ldr, sizeof(ldr));

  mod->set_ldr_entry_guest_addr(ldr_va);
  state->module_name_to_handle[key] = ldr_va;
  state->module_handle_to_name[ldr_va] = mod->name();
  if (tls_idx != 0xFFFFU) {
    ks.SyncModuleTlsAcrossThreads(mod);
  }
  return ldr_va;
}

void SyncExecutableModuleHandle(KernelState& ks) {
  XexModule* exe = ks.executable_module();
  memory::Memory* mem = ks.memory();
  if (exe == nullptr || mem == nullptr || !mem->IsInitialized()) {
    return;
  }
  const std::uint32_t ldr_va = EnsureModuleLdrEntry(ks, exe);
  const std::shared_ptr<XboxkrnlState> state = GetXboxkrnlState(ks);
  if (ldr_va != 0U && state->vars.xex_executable_module_handle != 0U) {
    mem->Write<std::uint32_t>(state->vars.xex_executable_module_handle, ldr_va);
  }
  if (!exe->name().empty()) {
    if (state->vars.ex_loaded_image_name != 0U) {
      const std::string img = (exe->name().find('\\') != std::string::npos)
                                  ? exe->name()
                                  : (R"(\Device\Cdrom0\)" + exe->name());
      (void)WriteGuestString(*mem, state->vars.ex_loaded_image_name, img, 256U);
    }
    if (state->vars.ex_loaded_command_line != 0U) {
      (void)WriteGuestString(*mem, state->vars.ex_loaded_command_line, exe->name(), 512U);
    }
  }
}

void RefreshKeTimeStampBundle(KernelState& ks) noexcept {
  ks.RefreshKeTimeStampBundle();
}

void ShutdownXboxkrnlExports(KernelState& ks) {
  ks.ShutdownAsyncIoWorker();
  ShutdownXboxkrnlLdiState(ks);
  std::shared_ptr<XboxkrnlState> prev;
  {
    StateRegistry& reg = GlobalStateRegistry();
    std::scoped_lock lock(reg.mutex);
    if (const auto it = reg.by_kernel.find(&ks); it != reg.by_kernel.end()) {
      prev = std::move(it->second);
      reg.by_kernel.erase(it);
    }
  }
  UnregisterFallbackXenosMmio(ks, prev);
  UnregisterFallbackXmaMmio(ks, prev);
}

std::size_t RegisteredXboxkrnlExportCount() noexcept {
  return std::size(k_function_table) + k_exported_variable_count;
}

}  // namespace xello::kernel::xboxkrnl
