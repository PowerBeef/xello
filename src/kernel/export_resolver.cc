// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/export_resolver.h"

#include "xello/base/bit_ops.h"
#include "xello/base/logging.h"

#include <algorithm>
#include <cctype>
#include <utility>

namespace xello::kernel {

namespace {

struct OrdinalSeed {
  std::uint16_t ordinal;
  const char* name;
  ExportType type;

  constexpr OrdinalSeed(std::uint16_t ord, const char* nm, ExportType ty) noexcept
      : ordinal(ord), name(nm), type(ty) {}
};

// Authentic Xbox 360 retail 2.0.17559.0 NT ordinal metadata seeds for xboxkrnl.exe
// (harmonized with src/kernel/xboxkrnl/xboxkrnl_ordinals.cc).
constexpr OrdinalSeed xbox_krnl_ordinals[] = {
    // Debug, Executive, FSC, Interlocked SList, HAL & I/O Manager
    {0x0001U, "DbgBreakPoint", ExportType::kFunction},
    {0x0002U, "DbgBreakPointWithStatus", ExportType::kFunction},
    {0x0003U, "DbgPrint", ExportType::kFunction},
    {0x0007U, "ExAcquireReadWriteLockExclusive", ExportType::kFunction},
    {0x0008U, "ExAcquireReadWriteLockShared", ExportType::kFunction},
    {0x0009U, "ExAllocatePool", ExportType::kFunction},
    {0x000AU, "ExAllocatePoolWithTag", ExportType::kFunction},
    {0x000BU, "ExAllocatePoolTypeWithTag", ExportType::kFunction},
    {0x000CU, "ExConsoleGameRegion", ExportType::kVariable},
    {0x000DU, "ExCreateThread", ExportType::kFunction},
    {0x000EU, "ExEventObjectType", ExportType::kVariable},
    {0x000FU, "ExFreePool", ExportType::kFunction},
    {0x0010U, "ExGetXConfigSetting", ExportType::kFunction},
    {0x0011U, "ExInitializeReadWriteLock", ExportType::kFunction},
    {0x0012U, "ExMutantObjectType", ExportType::kVariable},
    {0x0013U, "ExQueryPoolBlockSize", ExportType::kFunction},
    {0x0014U, "ExRegisterThreadNotification", ExportType::kFunction},
    {0x0015U, "ExRegisterTitleTerminateNotification", ExportType::kFunction},
    {0x0016U, "ExReleaseReadWriteLock", ExportType::kFunction},
    {0x0017U, "ExSemaphoreObjectType", ExportType::kVariable},
    {0x0018U, "ExSetXConfigSetting", ExportType::kFunction},
    {0x0019U, "ExTerminateThread", ExportType::kFunction},
    {0x001AU, "ExTerminateTitleProcess", ExportType::kFunction},
    {0x001BU, "ExThreadObjectType", ExportType::kVariable},
    {0x001CU, "ExTimerObjectType", ExportType::kVariable},
    {0x0021U, "FscSetCacheElementCount", ExportType::kFunction},
    {0x0028U, "HalReturnToFirmware", ExportType::kFunction},
    {0x0029U, "HalSendSMCMessage", ExportType::kFunction},
    {0x002BU, "InterlockedFlushSList", ExportType::kFunction},
    {0x002CU, "InterlockedPopEntrySList", ExportType::kFunction},
    {0x0034U, "IoCheckShareAccess", ExportType::kFunction},
    {0x0035U, "IoCompleteRequest", ExportType::kFunction},
    {0x0037U, "IoCreateDevice", ExportType::kFunction},
    {0x0039U, "IoDeleteDevice", ExportType::kFunction},
    {0x003BU, "IoDismountVolume", ExportType::kFunction},
    {0x003CU, "IoDismountVolumeByFileHandle", ExportType::kFunction},
    {0x003EU, "IoFileObjectType", ExportType::kVariable},
    {0x0041U, "IoInvalidDeviceRequest", ExportType::kFunction},
    {0x0045U, "IoRemoveShareAccess", ExportType::kFunction},
    {0x0047U, "IoSetShareAccess", ExportType::kFunction},

    // Kernel Core, Sync, APC/DPC, Spinlocks, Clocks & TLS (Ke* / Kf*)
    {0x004DU, "KeAcquireSpinLockAtRaisedIrql", ExportType::kFunction},
    {0x004EU, "KeAlertResumeThread", ExportType::kFunction},
    {0x004FU, "KeAlertThread", ExportType::kFunction},
    {0x0052U, "KeBugCheck", ExportType::kFunction},
    {0x0053U, "KeBugCheckEx", ExportType::kFunction},
    {0x0054U, "KeCancelTimer", ExportType::kFunction},
    {0x0056U, "KeContextFromKframes", ExportType::kFunction},
    {0x0058U, "KeCreateUserMode", ExportType::kFunction},
    {0x0059U, "KeDebugMonitorData", ExportType::kVariable},
    {0x005AU, "KeDelayExecutionThread", ExportType::kFunction},
    {0x005BU, "KeDeleteUserMode", ExportType::kFunction},
    {0x005DU, "KeEnableFpuExceptions", ExportType::kFunction},
    {0x005FU, "KeEnterCriticalRegion", ExportType::kFunction},
    {0x0060U, "KeEnterUserMode", ExportType::kFunction},
    {0x0061U, "KeFlushCacheRange", ExportType::kFunction},
    {0x0064U, "KeFlushUserModeCurrentTb", ExportType::kFunction},
    {0x0066U, "KeGetCurrentProcessType", ExportType::kFunction},
    {0x006BU, "KeLockL2", ExportType::kFunction},
    {0x006CU, "KeUnlockL2", ExportType::kFunction},
    {0x006DU, "KeInitializeApc", ExportType::kFunction},
    {0x006FU, "KeInitializeDpc", ExportType::kFunction},
    {0x0070U, "KeInitializeEvent", ExportType::kFunction},
    {0x0072U, "KeInitializeMutant", ExportType::kFunction},
    {0x0074U, "KeInitializeSemaphore", ExportType::kFunction},
    {0x0075U, "KeInitializeTimerEx", ExportType::kFunction},
    {0x007AU, "KeInsertQueueApc", ExportType::kFunction},
    {0x007BU, "KeInsertQueueDpc", ExportType::kFunction},
    {0x007DU, "KeLeaveCriticalRegion", ExportType::kFunction},
    {0x007EU, "KeLeaveUserMode", ExportType::kFunction},
    {0x007FU, "KePulseEvent", ExportType::kFunction},
    {0x0081U, "KeQueryBasePriorityThread", ExportType::kFunction},
    {0x0082U, "KeQueryInterruptTime", ExportType::kFunction},
    {0x0083U, "KeQueryPerformanceFrequency", ExportType::kFunction},
    {0x0084U, "KeQuerySystemTime", ExportType::kFunction},
    {0x0085U, "KeRaiseIrqlToDpcLevel", ExportType::kFunction},
    {0x0087U, "KeReleaseMutant", ExportType::kFunction},
    {0x0088U, "KeReleaseSemaphore", ExportType::kFunction},
    {0x0089U, "KeReleaseSpinLockFromRaisedIrql", ExportType::kFunction},
    {0x008FU, "KeResetEvent", ExportType::kFunction},
    {0x0090U, "KeRestoreFloatingPointState", ExportType::kFunction},
    {0x0091U, "KeRestoreVectorUnitState", ExportType::kFunction},
    {0x0092U, "KeResumeThread", ExportType::kFunction},
    {0x0095U, "KeSaveFloatingPointState", ExportType::kFunction},
    {0x0096U, "KeSaveVectorUnitState", ExportType::kFunction},
    {0x0097U, "KeSetAffinityThread", ExportType::kFunction},
    {0x0099U, "KeSetBasePriorityThread", ExportType::kFunction},
    {0x009AU, "KeSetCurrentProcessType", ExportType::kFunction},
    {0x009BU, "KeSetCurrentStackPointers", ExportType::kFunction},
    {0x009CU, "KeSetDisableBoostThread", ExportType::kFunction},
    {0x009DU, "KeSetEvent", ExportType::kFunction},
    {0x009EU, "KeSetEventBoostPriority", ExportType::kFunction},
    {0x00A2U, "KeSetPriorityClassThread", ExportType::kFunction},
    {0x00A3U, "KeSetPriorityThread", ExportType::kFunction},
    {0x00A6U, "KeSetTimer", ExportType::kFunction},
    {0x00A7U, "KeSetTimerEx", ExportType::kFunction},
    {0x00A8U, "KeStallExecutionProcessor", ExportType::kFunction},
    {0x00A9U, "KeSuspendThread", ExportType::kFunction},
    {0x00AAU, "KeSweepDcacheRange", ExportType::kFunction},
    {0x00ABU, "KeSweepIcacheRange", ExportType::kFunction},
    {0x00ACU, "KeTestAlertThread", ExportType::kFunction},
    {0x00ADU, "KeTimeStampBundle", ExportType::kVariable},
    {0x00AEU, "KeTryToAcquireSpinLockAtRaisedIrql", ExportType::kFunction},
    {0x00AFU, "KeWaitForMultipleObjects", ExportType::kFunction},
    {0x00B0U, "KeWaitForSingleObject", ExportType::kFunction},
    {0x00B1U, "KfAcquireSpinLock", ExportType::kFunction},
    {0x00B2U, "KfRaiseIrql", ExportType::kFunction},
    {0x00B3U, "KfLowerIrql", ExportType::kFunction},
    {0x00B4U, "KfReleaseSpinLock", ExportType::kFunction},

    // LDI (LZX Decompression Interface)
    {0x00B5U, "LDIResetDecompression", ExportType::kFunction},
    {0x00B6U, "LDICreateDecompression", ExportType::kFunction},
    {0x00B7U, "LDIDecompress", ExportType::kFunction},
    {0x00B8U, "LDIDestroyDecompression", ExportType::kFunction},

    // Memory Manager (Mm* / Nt*)
    {0x00B9U, "MmAllocatePhysicalMemory", ExportType::kFunction},
    {0x00BAU, "MmAllocatePhysicalMemoryEx", ExportType::kFunction},
    {0x00BBU, "MmCreateKernelStack", ExportType::kFunction},
    {0x00BCU, "MmDeleteKernelStack", ExportType::kFunction},
    {0x00BDU, "MmFreePhysicalMemory", ExportType::kFunction},
    {0x00BEU, "MmGetPhysicalAddress", ExportType::kFunction},
    {0x00BFU, "MmIsAddressValid", ExportType::kFunction},
    {0x00C2U, "MmMapIoSpace", ExportType::kFunction},
    {0x00C4U, "MmQueryAddressProtect", ExportType::kFunction},
    {0x00C5U, "MmQueryAllocationSize", ExportType::kFunction},
    {0x00C6U, "MmQueryStatistics", ExportType::kFunction},
    {0x00C7U, "MmSetAddressProtect", ExportType::kFunction},
    {0x00CAU, "MmUnmapIoSpace", ExportType::kFunction},
    {0x00CCU, "NtAllocateVirtualMemory", ExportType::kFunction},
    {0x00CDU, "NtCancelTimer", ExportType::kFunction},
    {0x00CEU, "NtClearEvent", ExportType::kFunction},
    {0x00CFU, "NtClose", ExportType::kFunction},
    {0x00D1U, "NtCreateEvent", ExportType::kFunction},
    {0x00D2U, "NtCreateFile", ExportType::kFunction},
    {0x00D3U, "NtCreateIoCompletion", ExportType::kFunction},
    {0x00D4U, "NtCreateMutant", ExportType::kFunction},
    {0x00D5U, "NtCreateSemaphore", ExportType::kFunction},
    {0x00D7U, "NtCreateTimer", ExportType::kFunction},
    {0x00D8U, "NtDeleteFile", ExportType::kFunction},
    {0x00D9U, "NtDeviceIoControlFile", ExportType::kFunction},
    {0x00DAU, "NtDuplicateObject", ExportType::kFunction},
    {0x00DBU, "NtFlushBuffersFile", ExportType::kFunction},
    {0x00DCU, "NtFreeVirtualMemory", ExportType::kFunction},
    {0x00DFU, "NtOpenFile", ExportType::kFunction},
    {0x00E1U, "NtProtectVirtualMemory", ExportType::kFunction},
    {0x00E2U, "NtPulseEvent", ExportType::kFunction},
    {0x00E3U, "NtQueueApcThread", ExportType::kFunction},
    {0x00E4U, "NtQueryDirectoryFile", ExportType::kFunction},
    {0x00E6U, "NtQueryEvent", ExportType::kFunction},
    {0x00E7U, "NtQueryFullAttributesFile", ExportType::kFunction},
    {0x00E8U, "NtQueryInformationFile", ExportType::kFunction},
    {0x00E9U, "NtQueryIoCompletion", ExportType::kFunction},
    {0x00EAU, "NtQueryMutant", ExportType::kFunction},
    {0x00EBU, "NtQuerySemaphore", ExportType::kFunction},
    {0x00EDU, "NtQueryTimer", ExportType::kFunction},
    {0x00EEU, "NtQueryVirtualMemory", ExportType::kFunction},
    {0x00EFU, "NtQueryVolumeInformationFile", ExportType::kFunction},
    {0x00F0U, "NtReadFile", ExportType::kFunction},
    {0x00F1U, "NtReadFileScatter", ExportType::kFunction},
    {0x00F2U, "NtReleaseMutant", ExportType::kFunction},
    {0x00F3U, "NtReleaseSemaphore", ExportType::kFunction},
    {0x00F4U, "NtRemoveIoCompletion", ExportType::kFunction},
    {0x00F5U, "NtResumeThread", ExportType::kFunction},
    {0x00F6U, "NtSetEvent", ExportType::kFunction},
    {0x00F7U, "NtSetInformationFile", ExportType::kFunction},
    {0x00F8U, "NtSetIoCompletion", ExportType::kFunction},
    {0x00F9U, "NtSetSystemTime", ExportType::kFunction},
    {0x00FAU, "NtSetTimerEx", ExportType::kFunction},
    {0x00FBU, "NtSignalAndWaitForSingleObjectEx", ExportType::kFunction},
    {0x00FCU, "NtSuspendThread", ExportType::kFunction},
    {0x00FDU, "NtWaitForSingleObjectEx", ExportType::kFunction},
    {0x00FEU, "NtWaitForMultipleObjectsEx", ExportType::kFunction},
    {0x00FFU, "NtWriteFile", ExportType::kFunction},
    {0x0100U, "NtWriteFileGather", ExportType::kFunction},
    {0x0101U, "NtYieldExecution", ExportType::kFunction},

    // Object Manager (Ob*)
    {0x0103U, "ObCreateSymbolicLink", ExportType::kFunction},
    {0x0104U, "ObDeleteSymbolicLink", ExportType::kFunction},
    {0x0105U, "ObDereferenceObject", ExportType::kFunction},
    {0x0106U, "ObDirectoryObjectType", ExportType::kVariable},
    {0x0107U, "ObGetWaitableObject", ExportType::kFunction},
    {0x0109U, "ObIsTitleObject", ExportType::kFunction},
    {0x010AU, "ObLookupAnyThreadByThreadId", ExportType::kFunction},
    {0x010BU, "ObLookupThreadByThreadId", ExportType::kFunction},
    {0x010DU, "ObOpenObjectByName", ExportType::kFunction},
    {0x010EU, "ObOpenObjectByPointer", ExportType::kFunction},
    {0x010FU, "ObReferenceObject", ExportType::kFunction},
    {0x0110U, "ObReferenceObjectByHandle", ExportType::kFunction},
    {0x0111U, "ObReferenceObjectByName", ExportType::kFunction},
    {0x0112U, "ObSymbolicLinkObjectType", ExportType::kVariable},
    {0x0113U, "ObTranslateSymbolicLink", ExportType::kFunction},

    // Runtime Library (Rtl*), TLS & System Variables
    {0x0114U, "RtlAnsiStringToUnicodeString", ExportType::kFunction},
    {0x0119U, "RtlCaptureContext", ExportType::kFunction},
    {0x011AU, "RtlCompareMemory", ExportType::kFunction},
    {0x011BU, "RtlCompareMemoryUlong", ExportType::kFunction},
    {0x011CU, "RtlCompareString", ExportType::kFunction},
    {0x011DU, "RtlCompareStringN", ExportType::kFunction},
    {0x011EU, "RtlCompareUnicodeString", ExportType::kFunction},
    {0x0125U, "RtlEnterCriticalSection", ExportType::kFunction},
    {0x0126U, "RtlFillMemoryUlong", ExportType::kFunction},
    {0x0127U, "RtlFreeAnsiString", ExportType::kFunction},
    {0x0128U, "RtlFreeUnicodeString", ExportType::kFunction},
    {0x012BU, "RtlImageXexHeaderField", ExportType::kFunction},
    {0x012CU, "RtlInitAnsiString", ExportType::kFunction},
    {0x012DU, "RtlInitUnicodeString", ExportType::kFunction},
    {0x012EU, "RtlInitializeCriticalSection", ExportType::kFunction},
    {0x012FU, "RtlInitializeCriticalSectionAndSpinCount", ExportType::kFunction},
    {0x0130U, "RtlLeaveCriticalSection", ExportType::kFunction},
    {0x0133U, "RtlMultiByteToUnicodeN", ExportType::kFunction},
    {0x0135U, "RtlNtStatusToDosError", ExportType::kFunction},
    {0x0136U, "RtlRaiseException", ExportType::kFunction},
    {0x0139U, "_scprintf", ExportType::kFunction},
    {0x013AU, "_snprintf", ExportType::kFunction},
    {0x013BU, "sprintf", ExportType::kFunction},
    {0x013CU, "_scwprintf", ExportType::kFunction},
    {0x013DU, "_snwprintf", ExportType::kFunction},
    {0x013EU, "swprintf", ExportType::kFunction},
    {0x013FU, "RtlTimeFieldsToTime", ExportType::kFunction},
    {0x0140U, "RtlTimeToTimeFields", ExportType::kFunction},
    {0x0141U, "RtlTryEnterCriticalSection", ExportType::kFunction},
    {0x0142U, "RtlUnicodeStringToAnsiString", ExportType::kFunction},
    {0x0143U, "RtlUnicodeToMultiByteN", ExportType::kFunction},
    {0x0147U, "RtlUnwind", ExportType::kFunction},
    {0x0149U, "RtlUpcaseUnicodeChar", ExportType::kFunction},
    {0x014CU, "_vscprintf", ExportType::kFunction},
    {0x014DU, "_vsnprintf", ExportType::kFunction},
    {0x014EU, "vsprintf", ExportType::kFunction},
    {0x014FU, "_vscwprintf", ExportType::kFunction},
    {0x0150U, "_vsnwprintf", ExportType::kFunction},
    {0x0151U, "vswprintf", ExportType::kFunction},
    {0x0152U, "KeTlsAlloc", ExportType::kFunction},
    {0x0153U, "KeTlsFree", ExportType::kFunction},
    {0x0154U, "KeTlsGetValue", ExportType::kFunction},
    {0x0155U, "KeTlsSetValue", ExportType::kFunction},
    {0x0156U, "XboxHardwareInfo", ExportType::kVariable},
    {0x0157U, "XboxKrnlBaseVersion", ExportType::kVariable},
    {0x0158U, "XboxKrnlVersion", ExportType::kVariable},

    // Cryptography (XeCrypt*) & XEX Loader (Xex*)
    {0x0159U, "XeCryptAesKey", ExportType::kFunction},
    {0x015AU, "XeCryptAesEcb", ExportType::kFunction},
    {0x015BU, "XeCryptAesCbc", ExportType::kFunction},
    {0x0162U, "XeCryptBnDwLePkcs1Format", ExportType::kFunction},
    {0x0163U, "XeCryptBnDwLePkcs1Verify", ExportType::kFunction},
    {0x0169U, "XeCryptBnQwBeSigVerify", ExportType::kFunction},
    {0x016BU, "XeCryptBnQwNeModExp", ExportType::kFunction},
    {0x016DU, "XeCryptBnQwNeRsaPubCrypt", ExportType::kFunction},
    {0x0170U, "XeCryptBnQw_SwapDwQwLeBe", ExportType::kFunction},
    {0x0175U, "XeCryptDesKey", ExportType::kFunction},
    {0x0176U, "XeCryptDesEcb", ExportType::kFunction},
    {0x0177U, "XeCryptDesCbc", ExportType::kFunction},
    {0x0178U, "XeCryptDes3Key", ExportType::kFunction},
    {0x0179U, "XeCryptDes3Ecb", ExportType::kFunction},
    {0x017AU, "XeCryptDes3Cbc", ExportType::kFunction},
    {0x017BU, "XeCryptHmacMd5Init", ExportType::kFunction},
    {0x017CU, "XeCryptHmacMd5Update", ExportType::kFunction},
    {0x017DU, "XeCryptHmacMd5Final", ExportType::kFunction},
    {0x017EU, "XeCryptHmacMd5", ExportType::kFunction},
    {0x017FU, "XeCryptHmacShaInit", ExportType::kFunction},
    {0x0180U, "XeCryptHmacShaUpdate", ExportType::kFunction},
    {0x0181U, "XeCryptHmacShaFinal", ExportType::kFunction},
    {0x0182U, "XeCryptHmacSha", ExportType::kFunction},
    {0x0183U, "XeCryptHmacShaVerify", ExportType::kFunction},
    {0x0184U, "XeCryptMd5Init", ExportType::kFunction},
    {0x0185U, "XeCryptMd5Update", ExportType::kFunction},
    {0x0186U, "XeCryptMd5Final", ExportType::kFunction},
    {0x0187U, "XeCryptMd5", ExportType::kFunction},
    {0x018AU, "XeCryptRandom", ExportType::kFunction},
    {0x018BU, "XeCryptRc4Key", ExportType::kFunction},
    {0x018CU, "XeCryptRc4Ecb", ExportType::kFunction},
    {0x018DU, "XeCryptRc4", ExportType::kFunction},
    {0x018EU, "XeCryptRotSumSha", ExportType::kFunction},
    {0x018FU, "XeCryptShaInit", ExportType::kFunction},
    {0x0190U, "XeCryptShaUpdate", ExportType::kFunction},
    {0x0191U, "XeCryptShaFinal", ExportType::kFunction},
    {0x0192U, "XeCryptSha", ExportType::kFunction},
    {0x0193U, "XexExecutableModuleHandle", ExportType::kVariable},
    {0x0194U, "XexCheckExecutablePrivilege", ExportType::kFunction},
    {0x0195U, "XexGetModuleHandle", ExportType::kFunction},
    {0x0196U, "XexGetModuleSection", ExportType::kFunction},
    {0x0197U, "XexGetProcedureAddress", ExportType::kFunction},
    {0x0199U, "XexLoadImage", ExportType::kFunction},
    {0x019AU, "XexLoadImageFromMemory", ExportType::kFunction},
    {0x019BU, "XexLoadImageHeaders", ExportType::kFunction},
    {0x019CU, "XexPcToFileHeader", ExportType::kFunction},
    {0x01A1U, "XexUnloadImage", ExportType::kFunction},
    {0x01A5U, "__C_specific_handler", ExportType::kFunction},
    {0x01AEU, "ExLoadedCommandLine", ExportType::kVariable},
    {0x01AFU, "ExLoadedImageName", ExportType::kVariable},

    // Video Bridge (Vd*) & KiApcNormalRoutineNop
    {0x01B0U, "VdBlockUntilGUIIdle", ExportType::kFunction},
    {0x01B1U, "VdCallGraphicsNotificationRoutines", ExportType::kFunction},
    {0x01B4U, "VdEnableDisableClockGating", ExportType::kFunction},
    {0x01B6U, "VdEnableRingBufferRPtrWriteBack", ExportType::kFunction},
    {0x01B9U, "VdGetCurrentDisplayGamma", ExportType::kFunction},
    {0x01BAU, "VdGetCurrentDisplayInformation", ExportType::kFunction},
    {0x01BBU, "VdGetDisplayModeOverride", ExportType::kFunction},
    {0x01BCU, "VdGetGraphicsAsicID", ExportType::kFunction},
    {0x01BDU, "VdGetSystemCommandBuffer", ExportType::kFunction},
    {0x01BEU, "VdGlobalDevice", ExportType::kVariable},
    {0x01BFU, "VdGlobalXamDevice", ExportType::kVariable},
    {0x01C0U, "VdGpuClockInMHz", ExportType::kVariable},
    {0x01C1U, "VdHSIOCalibrationLock", ExportType::kVariable},
    {0x01C2U, "VdInitializeEngines", ExportType::kFunction},
    {0x01C3U, "VdInitializeRingBuffer", ExportType::kFunction},
    {0x01C4U, "VdInitializeScaler", ExportType::kFunction},
    {0x01C5U, "VdInitializeScalerCommandBuffer", ExportType::kFunction},
    {0x01C6U, "VdIsHSIOTrainingSucceeded", ExportType::kFunction},
    {0x01C7U, "VdPersistDisplay", ExportType::kFunction},
    {0x01C8U, "VdQuerySystemCommandBuffer", ExportType::kFunction},
    {0x01C9U, "VdQueryVideoFlags", ExportType::kFunction},
    {0x01CAU, "VdQueryVideoMode", ExportType::kFunction},
    {0x01CDU, "VdRegisterGraphicsNotification", ExportType::kFunction},
    {0x01D3U, "VdSetDisplayMode", ExportType::kFunction},
    {0x01D4U, "VdSetDisplayModeOverride", ExportType::kFunction},
    {0x01D5U, "VdSetGraphicsInterruptCallback", ExportType::kFunction},
    {0x01D8U, "VdSetSystemCommandBuffer", ExportType::kFunction},
    {0x01D9U, "VdSetSystemCommandBufferGpuIdentifierAddress", ExportType::kFunction},
    // Preserved Phase-1 metadata compatibility alias for xex_loader_test.cc (ordinal 475);
    // authentic retail VdSwap is registered at 0x025B and preferred by FindExportByName.
    {0x01DBU, "VdSwap", ExportType::kFunction},
    {0x01DCU, "VdShutdownEngines", ExportType::kFunction},
    {0x01DFU, "KiApcNormalRoutineNop", ExportType::kFunction},

    // Audio & XMA Bridge (XAudio* / XMA*)
    {0x01F3U, "XAudioRegisterRenderDriverClient", ExportType::kFunction},
    {0x01F4U, "XAudioUnregisterRenderDriverClient", ExportType::kFunction},
    {0x01F5U, "XAudioSubmitRenderDriverFrame", ExportType::kFunction},
    {0x01F7U, "XAudioGetVoiceCategoryVolumeChangeMask", ExportType::kFunction},
    {0x01F8U, "XAudioGetVoiceCategoryVolume", ExportType::kFunction},
    {0x01F9U, "XAudioSetVoiceCategoryVolume", ExportType::kFunction},
    {0x01FFU, "XAudioGetSpeakerConfig", ExportType::kFunction},
    {0x021AU, "XUsbcamSetCaptureMode", ExportType::kFunction},
    {0x021BU, "XUsbcamGetConfig", ExportType::kFunction},
    {0x021CU, "XUsbcamSetConfig", ExportType::kFunction},
    {0x021DU, "XUsbcamGetState", ExportType::kFunction},
    {0x021EU, "XUsbcamReadFrame", ExportType::kFunction},
    {0x021FU, "XUsbcamSnapshot", ExportType::kFunction},
    {0x0220U, "XUsbcamSetView", ExportType::kFunction},
    {0x0221U, "XUsbcamGetView", ExportType::kFunction},
    {0x0222U, "XUsbcamCreate", ExportType::kFunction},
    {0x0223U, "XUsbcamDestroy", ExportType::kFunction},
    {0x0224U, "XMACreateContext", ExportType::kFunction},
    {0x0225U, "XMAInitializeContext", ExportType::kFunction},
    {0x0226U, "XMAReleaseContext", ExportType::kFunction},
    {0x0227U, "XMAEnableContext", ExportType::kFunction},
    {0x0228U, "XMADisableContext", ExportType::kFunction},
    {0x0229U, "XMAGetOutputBufferWriteOffset", ExportType::kFunction},
    {0x022AU, "XMASetOutputBufferReadOffset", ExportType::kFunction},
    {0x022BU, "XMAGetOutputBufferReadOffset", ExportType::kFunction},
    {0x022CU, "XMASetOutputBufferValid", ExportType::kFunction},
    {0x022DU, "XMAIsOutputBufferValid", ExportType::kFunction},
    {0x022EU, "XMASetInputBuffer0Valid", ExportType::kFunction},
    {0x022FU, "XMAIsInputBuffer0Valid", ExportType::kFunction},
    {0x0230U, "XMASetInputBuffer1Valid", ExportType::kFunction},
    {0x0231U, "XMAIsInputBuffer1Valid", ExportType::kFunction},
    {0x0232U, "XMASetInputBuffer0", ExportType::kFunction},
    {0x0233U, "XMASetInputBuffer1", ExportType::kFunction},
    {0x0234U, "XMAGetPacketMetadata", ExportType::kFunction},
    {0x0235U, "XMABlockWhileInUse", ExportType::kFunction},
    {0x0236U, "XMASetLoopData", ExportType::kFunction},
    {0x0237U, "XMASetInputBufferReadOffset", ExportType::kFunction},
    {0x0238U, "XMAGetInputBufferReadOffset", ExportType::kFunction},

    // High-Ordinal Keys, STFS, Video, Encrypted Memory, APC & Ducker APIs
    {0x0246U, "XeKeysGetConsoleID", ExportType::kFunction},
    {0x0256U, "XeKeysConsolePrivateKeySign", ExportType::kFunction},
    {0x0257U, "XeKeysConsoleSignatureVerification", ExportType::kFunction},
    {0x0259U, "StfsCreateDevice", ExportType::kFunction},
    {0x025AU, "StfsControlDevice", ExportType::kFunction},
    {0x025BU, "VdSwap", ExportType::kFunction},
    {0x0266U, "KeCertMonitorData", ExportType::kVariable},
    {0x0269U, "VdRetrainEDRAM", ExportType::kFunction},
    {0x026AU, "VdRetrainEDRAMWorker", ExportType::kFunction},
    {0x0369U, "VdSet3dVideoFormat", ExportType::kFunction},
    {0x028AU, "NtAllocateEncryptedMemory", ExportType::kFunction},
    {0x028BU, "NtFreeEncryptedMemory", ExportType::kFunction},
    {0x02A4U, "KeGetImagePageTableEntry", ExportType::kFunction},
    {0x02F0U, "KeRemoveQueueApc", ExportType::kFunction},
    {0x030DU, "PsCamDeviceRequest", ExportType::kFunction},
    {0x0310U, "XeCryptSha256Init", ExportType::kFunction},
    {0x0311U, "XeCryptSha256Update", ExportType::kFunction},
    {0x0312U, "XeCryptSha256Final", ExportType::kFunction},
    {0x0313U, "XeCryptSha256", ExportType::kFunction},
    {0x0314U, "XeCryptSha384Init", ExportType::kFunction},
    {0x0315U, "XeCryptSha384Update", ExportType::kFunction},
    {0x0318U, "XeCryptSha384Final", ExportType::kFunction},
    {0x031EU, "XeCryptSha384", ExportType::kFunction},
    {0x031FU, "XeCryptSha512Init", ExportType::kFunction},
    {0x0323U, "XeCryptSha512Update", ExportType::kFunction},
    {0x0324U, "XeCryptSha512Final", ExportType::kFunction},
    {0x0325U, "XeCryptSha512", ExportType::kFunction},
    {0x0332U, "EtxProducerLogEvent", ExportType::kFunction},
    {0x0334U, "EtxProducerRegister", ExportType::kFunction},
    {0x0335U, "EtxProducerUnregister", ExportType::kFunction},
    {0x034DU, "XAudioEnableDucker", ExportType::kFunction},
    {0x0350U, "XAudioGetDuckerLevel", ExportType::kFunction},
    {0x0351U, "XAudioGetDuckerThreshold", ExportType::kFunction},
    {0x0353U, "XAudioGetDuckerAttackTime", ExportType::kFunction},
    {0x0355U, "XAudioGetDuckerReleaseTime", ExportType::kFunction},
    {0x0357U, "XAudioGetDuckerHoldTime", ExportType::kFunction},
    {0x03F0U, "KeQueryPerformanceCounter", ExportType::kFunction},
    {0x03F1U, "VdGetCurrentDisplayMode", ExportType::kFunction},
};

// Authentic Xbox 360 retail 2.0.17559.0 ordinal metadata seeds for xam.xex
// (harmonized with src/kernel/xam/xam_*.cc).
constexpr OrdinalSeed xam_ordinals[] = {
    // XNet / Winsock (Offline & System Link LAN)
    {0x0001U, "NetDll_WSAStartup", ExportType::kFunction},
    {0x0002U, "NetDll_WSACleanup", ExportType::kFunction},
    {0x0003U, "NetDll_socket", ExportType::kFunction},
    {0x0004U, "NetDll_closesocket", ExportType::kFunction},
    {0x0005U, "NetDll_shutdown", ExportType::kFunction},
    {0x0006U, "NetDll_ioctlsocket", ExportType::kFunction},
    {0x0007U, "NetDll_setsockopt", ExportType::kFunction},
    {0x0008U, "NetDll_getsockopt", ExportType::kFunction},
    {0x0009U, "NetDll_getsockname", ExportType::kFunction},
    {0x000BU, "NetDll_bind", ExportType::kFunction},
    {0x000CU, "NetDll_connect", ExportType::kFunction},
    {0x000DU, "NetDll_listen", ExportType::kFunction},
    {0x000EU, "NetDll_accept", ExportType::kFunction},
    {0x000FU, "NetDll_select", ExportType::kFunction},
    {0x0010U, "NetDll_WSAEventSelect", ExportType::kFunction},
    {0x0011U, "NetDll_WSAGetOverlappedResult", ExportType::kFunction},
    {0x0012U, "NetDll_recv", ExportType::kFunction},
    {0x0014U, "NetDll_recvfrom", ExportType::kFunction},
    {0x0015U, "NetDll_WSARecvFrom", ExportType::kFunction},
    {0x0016U, "NetDll_send", ExportType::kFunction},
    {0x0018U, "NetDll_sendto", ExportType::kFunction},
    {0x0019U, "NetDll_WSASendTo", ExportType::kFunction},
    {0x001AU, "NetDll_inet_addr", ExportType::kFunction},
    {0x001BU, "NetDll_WSAGetLastError", ExportType::kFunction},
    {0x001CU, "NetDll_WSASetLastError", ExportType::kFunction},
    {0x001DU, "NetDll_WSACreateEvent", ExportType::kFunction},
    {0x001EU, "NetDll_WSACloseEvent", ExportType::kFunction},
    {0x001FU, "NetDll_WSASetEvent", ExportType::kFunction},
    {0x0020U, "NetDll_WSAResetEvent", ExportType::kFunction},
    {0x0024U, "NetDll_WSAStartupEx", ExportType::kFunction},
    {0x0033U, "NetDll_XNetStartup", ExportType::kFunction},
    {0x0034U, "NetDll_XNetCleanup", ExportType::kFunction},
    {0x0035U, "NetDll_XNetRandom", ExportType::kFunction},
    {0x0036U, "NetDll_XNetCreateKey", ExportType::kFunction},
    {0x0037U, "NetDll_XNetRegisterKey", ExportType::kFunction},
    {0x0038U, "NetDll_XNetUnregisterKey", ExportType::kFunction},
    {0x0039U, "NetDll_XNetXnAddrToInAddr", ExportType::kFunction},
    {0x003CU, "NetDll_XNetInAddrToXnAddr", ExportType::kFunction},
    {0x003FU, "NetDll_XNetUnregisterInAddr", ExportType::kFunction},
    {0x0040U, "NetDll_XNetXnAddrToMachineId", ExportType::kFunction},
    {0x0041U, "NetDll_XNetConnect", ExportType::kFunction},
    {0x0042U, "NetDll_XNetGetConnectStatus", ExportType::kFunction},
    {0x0043U, "NetDll_XNetDnsLookup", ExportType::kFunction},
    {0x0044U, "NetDll_XNetDnsRelease", ExportType::kFunction},
    {0x0045U, "NetDll_XNetQosListen", ExportType::kFunction},
    {0x0046U, "NetDll_XNetQosLookup", ExportType::kFunction},
    {0x0047U, "NetDll_XNetQosServiceLookup", ExportType::kFunction},
    {0x0048U, "NetDll_XNetQosRelease", ExportType::kFunction},
    {0x0049U, "NetDll_XNetGetTitleXnAddr", ExportType::kFunction},
    {0x004AU, "NetDll_XNetGetDebugXnAddr", ExportType::kFunction},
    {0x004BU, "NetDll_XNetGetEthernetLinkStatus", ExportType::kFunction},
    {0x0050U, "NetDll_XNetStartupEx", ExportType::kFunction},
    {0x00C9U, "NetDll_XHttpStartup", ExportType::kFunction},
    {0x00CAU, "NetDll_XHttpShutdown", ExportType::kFunction},
    {0x0136U, "NetDll_XNetLogonGetTitleID", ExportType::kFunction},

    // Input & Inactivity
    {0x0190U, "XamInputGetCapabilities", ExportType::kFunction},
    {0x0191U, "XamInputGetState", ExportType::kFunction},
    {0x0192U, "XamInputSetState", ExportType::kFunction},
    {0x0193U, "XamInputGetKeystroke", ExportType::kFunction},
    {0x0194U, "XamInputEnableAutobind", ExportType::kFunction},
    {0x0195U, "XamInputRawState", ExportType::kFunction},
    {0x0198U, "XamInputGetKeystrokeEx", ExportType::kFunction},
    {0x01A0U, "XamEnableInactivityProcessing", ExportType::kFunction},
    {0x01A1U, "XamResetInactivity", ExportType::kFunction},

    // Loader, Tasks, Heap & Overlapped
    {0x01A4U, "XamLoaderLaunchTitle", ExportType::kFunction},
    {0x01A5U, "XamLoaderLaunchTitleEx", ExportType::kFunction},
    {0x01A6U, "XamLoaderSetLaunchData", ExportType::kFunction},
    {0x01A7U, "XamLoaderGetLaunchDataSize", ExportType::kFunction},
    {0x01A8U, "XamLoaderGetLaunchData", ExportType::kFunction},
    {0x01A9U, "XamLoaderTerminateTitle", ExportType::kFunction},
    {0x01AFU, "XamTaskSchedule", ExportType::kFunction},
    {0x01B1U, "XamTaskCloseHandle", ExportType::kFunction},
    {0x01B2U, "XamTaskCancel", ExportType::kFunction},
    {0x01B3U, "XamTaskShouldExit", ExportType::kFunction},
    {0x01CFU, "XamGetCurrentTitleId", ExportType::kFunction},
    {0x01DAU, "XCustomSetDynamicActions", ExportType::kFunction},
    {0x01DBU, "XCustomGetLastActionPress", ExportType::kFunction},
    {0x01DCU, "XCustomGetLastActionPressEx", ExportType::kFunction},
    {0x01DDU, "XCustomRegisterDynamicActions", ExportType::kFunction},
    {0x01DEU, "XCustomUnregisterDynamicActions", ExportType::kFunction},
    {0x01DFU, "XCustomGetCurrentGamercard", ExportType::kFunction},
    {0x01EAU, "XamAlloc", ExportType::kFunction},
    {0x01ECU, "XamFree", ExportType::kFunction},
    {0x01F4U, "XMsgInProcessCall", ExportType::kFunction},
    {0x01F5U, "XMsgCompleteIORequest", ExportType::kFunction},
    {0x01F7U, "XMsgStartIORequest", ExportType::kFunction},
    {0x01F8U, "XMsgCancelIORequest", ExportType::kFunction},
    {0x01FBU, "XamGetOverlappedResult", ExportType::kFunction},
    {0x01FCU, "XMsgStartIORequestEx", ExportType::kFunction},

    // Users, Profiles & Settings
    {0x0208U, "XamUserGetDeviceContext", ExportType::kFunction},
    {0x020AU, "XamUserGetXUID", ExportType::kFunction},
    {0x020EU, "XamUserGetName", ExportType::kFunction},
    {0x0210U, "XamUserGetSigninState", ExportType::kFunction},
    {0x0211U, "XamUserGetIndexFromXUID", ExportType::kFunction},
    {0x0212U, "XamUserCheckPrivilege", ExportType::kFunction},
    {0x0213U, "XamUserAreUsersFriends", ExportType::kFunction},
    {0x0217U, "XamUserGetMembershipTierFromXUID", ExportType::kFunction},
    {0x0218U, "XamUserGetOnlineCountryFromXUID", ExportType::kFunction},
    {0x0219U, "XamUserReadProfileSettings", ExportType::kFunction},
    {0x021AU, "XamUserWriteProfileSettings", ExportType::kFunction},
    {0x021BU, "XamUserGetMembershipTier", ExportType::kFunction},
    {0x0227U, "XamUserGetSigninInfo", ExportType::kFunction},
    {0x022AU, "XamUserReadProfileSettingsEx", ExportType::kFunction},
    {0x0231U, "XamProfileCreateEnumerator", ExportType::kFunction},
    {0x0232U, "XamProfileEnumerate", ExportType::kFunction},

    // Content & Enumerators
    {0x024EU, "XamCreateEnumeratorHandle", ExportType::kFunction},
    {0x024FU, "XamGetPrivateEnumStructureFromHandle", ExportType::kFunction},
    {0x0250U, "XamEnumerate", ExportType::kFunction},
    {0x0257U, "XamContentLaunchImageFromFileInternal", ExportType::kFunction},
    {0x0258U, "XamContentCreate", ExportType::kFunction},
    {0x0259U, "XamContentCreateEx", ExportType::kFunction},
    {0x025AU, "XamContentClose", ExportType::kFunction},
    {0x025BU, "XamContentDelete", ExportType::kFunction},
    {0x025CU, "XamContentCreateEnumerator", ExportType::kFunction},
    {0x025DU, "XamContentCreateDeviceEnumerator", ExportType::kFunction},
    {0x025EU, "XamContentGetDeviceData", ExportType::kFunction},
    {0x025FU, "XamContentGetDeviceName", ExportType::kFunction},
    {0x0260U, "XamContentSetThumbnail", ExportType::kFunction},
    {0x0261U, "XamContentGetThumbnail", ExportType::kFunction},
    {0x0262U, "XamContentGetCreator", ExportType::kFunction},
    {0x0265U, "XamContentGetDeviceState", ExportType::kFunction},
    {0x0266U, "XamContentGetLicenseMask", ExportType::kFunction},
    {0x0267U, "XamContentFlush", ExportType::kFunction},
    {0x0269U, "XamContentOpenFile", ExportType::kFunction},
    {0x0271U, "XamContentCreateInternal", ExportType::kFunction},
    {0x0279U, "XamContentAggregateCreateEnumerator", ExportType::kFunction},

    // ExecutionId, Notifications, System UI & High-Ordinal Helpers
    {0x0280U, "XamGetExecutionId", ExportType::kFunction},
    {0x0282U, "XamGetSystemVersion", ExportType::kFunction},
    {0x028AU, "XamNotifyCreateListener", ExportType::kFunction},
    {0x028BU, "XNotifyGetNext", ExportType::kFunction},
    {0x028CU, "XNotifyPositionUI", ExportType::kFunction},
    {0x028DU, "XNotifyDelayUI", ExportType::kFunction},
    {0x0291U, "XamNotifyCreateListenerInternal", ExportType::kFunction},
    {0x02ADU, "XamInputGetCapabilitiesEx", ExportType::kFunction},
    {0x02BCU, "XamShowSigninUI", ExportType::kFunction},
    {0x02BDU, "XamShowSigninUIEx", ExportType::kFunction},
    {0x02BFU, "XamShowFriendsUI", ExportType::kFunction},
    {0x02C0U, "XamShowMessagesUI", ExportType::kFunction},
    {0x02C1U, "XamShowKeyboardUI", ExportType::kFunction},
    {0x02C4U, "XamShowGamerCardUI", ExportType::kFunction},
    {0x02C5U, "XamShowAchievementsUI", ExportType::kFunction},
    {0x02C6U, "XamShowPlayerReviewUI", ExportType::kFunction},
    {0x02C7U, "XamShowMarketplaceUI", ExportType::kFunction},
    {0x02C8U, "XamShowPlayersUI", ExportType::kFunction},
    {0x02CAU, "XamShowMessageBoxUI", ExportType::kFunction},
    {0x02CBU, "XamShowDeviceSelectorUI", ExportType::kFunction},
    {0x02CCU, "XamShowMessageComposeUI", ExportType::kFunction},
    {0x02CEU, "XamShowFriendRequestUI", ExportType::kFunction},
    {0x02D5U, "XamShowGamerCardUIForXUID", ExportType::kFunction},
    {0x02D6U, "XamShowForcedNameChangeUI", ExportType::kFunction},
    {0x02D7U, "XamShowLiveUpsellUI", ExportType::kFunction},
    {0x02D9U, "XamShowDirtyDiscErrorUI", ExportType::kFunction},
    {0x02DCU, "XamShowMessageBoxUIEx", ExportType::kFunction},
    {0x02E7U, "XamShowMarketplaceDownloadItemsUI", ExportType::kFunction},
    {0x02E8U, "XamShowMarketplaceUIEx", ExportType::kFunction},
    {0x02ECU, "XamIsUIActive", ExportType::kFunction},
    {0x02EEU, "XamUserCreateAchievementEnumerator", ExportType::kFunction},
    {0x02EFU, "XamReadTile", ExportType::kFunction},
    {0x02F0U, "XamWriteGamerTile", ExportType::kFunction},
    {0x02F3U, "XamUserCreateTitlesPlayedEnumerator", ExportType::kFunction},
    {0x02F5U, "XamReadTileToTexture", ExportType::kFunction},
    {0x02F7U, "XamUserCreateStatsEnumerator", ExportType::kFunction},
    {0x0305U, "XamShowPartyUI", ExportType::kFunction},
    {0x030AU, "XamParseGamerTileKey", ExportType::kFunction},
    {0x030BU, "XamShowCommunitySessionsUI", ExportType::kFunction},
    {0x030CU, "XamVoiceCreate", ExportType::kFunction},
    {0x030DU, "XamVoiceHeadsetPresent", ExportType::kFunction},
    {0x030EU, "XamVoiceSubmitPacket", ExportType::kFunction},
    {0x030FU, "XamVoiceClose", ExportType::kFunction},
    {0x0316U, "XamSessionCreateHandle", ExportType::kFunction},
    {0x0317U, "XamSessionRefObjByHandle", ExportType::kFunction},
    {0x03CAU, "XGetAudioFlags", ExportType::kFunction},
    {0x03CBU, "XGetAVPack", ExportType::kFunction},
    {0x03CCU, "XGetGameRegion", ExportType::kFunction},
    {0x03CDU, "XGetLanguage", ExportType::kFunction},
    {0x03CEU, "XapipGetLocale", ExportType::kFunction},
    {0x03CFU, "XGetVideoFlags", ExportType::kFunction},
    {0x03D0U, "XGetVideoStandard", ExportType::kFunction},
    {0x03D1U, "XGetVideoMode", ExportType::kFunction},
    {0x03D2U, "XamGetLanguage", ExportType::kFunction},
    {0x043AU, "XGetOverlappedExtendedError", ExportType::kFunction},
    {0x043BU, "XGetOverlappedResult", ExportType::kFunction},
    {0x0482U, "XamXlfsInitializeUploadQueue", ExportType::kFunction},
    {0x0497U, "XamVoiceIsActiveProcess", ExportType::kFunction},
    {0x04A9U, "XamGetLocale", ExportType::kFunction},
    {0x05D7U, "XGetLocale", ExportType::kFunction},
    {0x05DCU, "XamAvatarInitialize", ExportType::kFunction},
    {0x05DDU, "XamAvatarShutdown", ExportType::kFunction},
    {0x05DEU, "XamAvatarGetManifestLocalUser", ExportType::kFunction},
    {0x05DFU, "XamAvatarGetManifestsByXuid", ExportType::kFunction},
    {0x05E0U, "XamAvatarGetAssetsResultSize", ExportType::kFunction},
    {0x05E1U, "XamAvatarGetAssets", ExportType::kFunction},
    {0x05E2U, "XamAvatarGenerateMipMaps", ExportType::kFunction},
    {0x05E3U, "XamAvatarSetCustomAsset", ExportType::kFunction},
    {0x05E4U, "XamAvatarSetManifest", ExportType::kFunction},
    {0x05E7U, "XamAvatarLoadAnimation", ExportType::kFunction},
    {0x05E8U, "XamAvatarBeginEnumAssets", ExportType::kFunction},
    {0x05E9U, "XamAvatarEndEnumAssets", ExportType::kFunction},
    {0x05EAU, "XamAvatarEnumAssets", ExportType::kFunction},
    {0x05EBU, "XamAvatarGetMetadataRandom", ExportType::kFunction},
    {0x05EEU, "XamAvatarGetMetadataSignedOutProfileCount", ExportType::kFunction},
    {0x05EFU, "XamAvatarGetMetadataSignedOutProfile", ExportType::kFunction},
    {0x05F7U, "XamAvatarGetInstalledAssetPackageDescription", ExportType::kFunction},
    {0x0686U, "XamXStudioRequest", ExportType::kFunction},
    {0x07E1U, "XamNuiGetDepthCalibration", ExportType::kFunction},
    {0x0849U, "XamNuiIdentityGetSessionId", ExportType::kFunction},
    {0x084AU, "XamNuiIdentityIdentifyWithBiometric", ExportType::kFunction},
    {0x0863U, "XamNuiSkeletonGetBestSkeletonIndex", ExportType::kFunction},
    {0x0865U, "XamNuiGetDeviceSerialNumber", ExportType::kFunction},
    {0x0869U, "XamNuiCameraElevationGetAngle", ExportType::kFunction},
    {0x086AU, "XamNuiCameraElevationSetAngle", ExportType::kFunction},
    {0x086DU, "XamNuiCameraTiltSetCallback", ExportType::kFunction},
    {0x0870U, "XamNuiCameraTiltReportStatus", ExportType::kFunction},
    {0x0873U, "XamNuiEnableChatMic", ExportType::kFunction},
    {0x0880U, "XamNuiIsDeviceReady", ExportType::kFunction},
    {0x0881U, "XamNuiGetLoadedHud", ExportType::kFunction},
    {0x0883U, "XamNuiCameraRememberFloor", ExportType::kFunction},
    {0x0885U, "XamNuiGetDeviceStatus", ExportType::kFunction},
    {0x0895U, "XamNuiCameraTiltGetStatus", ExportType::kFunction},
    {0x09BBU, "XamMediaVerificationCreate", ExportType::kFunction},
    {0x09C4U, "XamBackgroundDownloadSetMode", ExportType::kFunction},
    {0x0AFFU, "XamPartyGetUserList", ExportType::kFunction},
    {0x0B00U, "XamPartySendGameInvites", ExportType::kFunction},
    {0x0B0BU, "XamPartySetCustomData", ExportType::kFunction},
    {0x0B10U, "XamPartyGetBandwidth", ExportType::kFunction},
};

// Authentic Xbox 360 retail/devkit ordinal metadata seeds for xbdm.xex
// (harmonized with src/kernel/xbdm/xbdm.cc).
constexpr OrdinalSeed xbdm_ordinals[] = {
    {0x0001U, "DmAllocatePool", ExportType::kFunction},
    {0x0002U, "DmAllocatePoolWithTag", ExportType::kFunction},
    {0x0008U, "DmFreePool", ExportType::kFunction},
    {0x000AU, "DmGetMemory", ExportType::kFunction},
    {0x000DU, "DmGetThreadList", ExportType::kFunction},
    {0x0010U, "DmGetXbeInfo", ExportType::kFunction},
    {0x0011U, "DmGetXboxName", ExportType::kFunction},
    {0x0015U, "DmIsDebuggerPresent", ExportType::kFunction},
    {0x001EU, "DmRegisterCommandProcessor", ExportType::kFunction},
    {0x0024U, "DmSendNotificationString", ExportType::kFunction},
    {0x0028U, "DmSetMemory", ExportType::kFunction},
    {0x0052U, "DmCaptureStackBackTrace", ExportType::kFunction},
    {0x005AU, "DmSetProfilingOptions", ExportType::kFunction},
    {0x008DU, "DmMapDevkitDrive", ExportType::kFunction},
};

[[nodiscard]] bool EqualsIgnoreCaseAscii(std::string_view lhs, std::string_view rhs) noexcept {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (std::size_t i = 0U; i < lhs.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(lhs[i])) !=
        std::tolower(static_cast<unsigned char>(rhs[i]))) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] std::string BasenameOnly(std::string_view name) {
  const std::size_t slash = name.find_last_of("\\/");
  if (slash != std::string_view::npos) {
    name.remove_prefix(slash + 1U);
  }
  return std::string(name);
}

void WritePatchedU32(xello::memory::Memory& memory, std::uint32_t guest_addr, std::uint32_t value) {
  const auto page_base =
      xello::base::AlignDown<std::uint32_t>(guest_addr, xello::memory::guest_page_size_4k);
  const xello::memory::PageAccess prev = memory.QueryProtect(page_base);
  const bool needs_temp_write = !xello::memory::HasWriteAccess(prev);

  if (needs_temp_write) {
    (void)memory.Protect(
        page_base, xello::memory::guest_page_size_4k,
        xello::memory::CombinePageAccess(prev, xello::memory::PageAccess::kReadWrite));
  }

  memory.Write<std::uint32_t>(guest_addr, value);

  if (needs_temp_write) {
    (void)memory.Protect(page_base, xello::memory::guest_page_size_4k, prev);
  }
}

void WritePatchedThunk(xello::memory::Memory& memory, std::uint32_t thunk_addr, std::uint32_t w0,
                       std::uint32_t w1, std::uint32_t w2, std::uint32_t w3) {
  const auto first_page =
      xello::base::AlignDown<std::uint32_t>(thunk_addr, xello::memory::guest_page_size_4k);
  const auto last_page =
      xello::base::AlignDown<std::uint32_t>(thunk_addr + 12U, xello::memory::guest_page_size_4k);

  const xello::memory::PageAccess prev0 = memory.QueryProtect(first_page);
  const bool rw0 = !xello::memory::HasWriteAccess(prev0);
  xello::memory::PageAccess prev1 = prev0;
  bool rw1 = false;

  if (rw0) {
    (void)memory.Protect(
        first_page, xello::memory::guest_page_size_4k,
        xello::memory::CombinePageAccess(prev0, xello::memory::PageAccess::kReadWrite));
  }
  if (last_page != first_page) {
    prev1 = memory.QueryProtect(last_page);
    rw1 = !xello::memory::HasWriteAccess(prev1);
    if (rw1) {
      (void)memory.Protect(
          last_page, xello::memory::guest_page_size_4k,
          xello::memory::CombinePageAccess(prev1, xello::memory::PageAccess::kReadWrite));
    }
  }

  memory.Write<std::uint32_t>(thunk_addr + 0U, w0);
  memory.Write<std::uint32_t>(thunk_addr + 4U, w1);
  memory.Write<std::uint32_t>(thunk_addr + 8U, w2);
  memory.Write<std::uint32_t>(thunk_addr + 12U, w3);

  if (rw1) {
    (void)memory.Protect(last_page, xello::memory::guest_page_size_4k, prev1);
  }
  if (rw0) {
    (void)memory.Protect(first_page, xello::memory::guest_page_size_4k, prev0);
  }
}

}  // namespace

// ============================================================================
// ExportResolver
// ============================================================================

std::string ExportResolver::NormalizeLibraryName(std::string_view library_name) {
  std::string base = BasenameOnly(library_name);
  std::string lowered;
  lowered.reserve(base.size());
  for (const unsigned char ch : base) {
    lowered.push_back(static_cast<char>(std::tolower(ch)));
  }
  return lowered;
}

bool ExportResolver::IsBuiltinHleLibrary(std::string_view library_name) {
  const std::string norm = NormalizeLibraryName(library_name);
  return norm == "xboxkrnl.exe" || norm == "xam.xex" || norm == "xbdm.xex";
}

void ExportResolver::RegisterDefaultPhase1Metadata() {
  const auto seed_table = [&](std::string_view lib_name, std::span<const OrdinalSeed> seeds) {
    for (const auto& seed : seeds) {
      RegisterExport(ExportEntry{
          .library_name = std::string(lib_name),
          .ordinal = seed.ordinal,
          .name = seed.name,
          .type = seed.type,
          .origin = ExportOrigin::kHleStub,
          .guest_address = 0U,
          .hle_id = 0U,
          .implemented = false,
      });
    }
  };

  seed_table("xboxkrnl.exe", xbox_krnl_ordinals);
  seed_table("xam.xex", xam_ordinals);
  seed_table("xbdm.xex", xbdm_ordinals);
}

std::uint32_t ExportResolver::RegisterExport(ExportEntry entry) {
  entry.library_name = NormalizeLibraryName(entry.library_name);
  std::unique_lock lock(mutex_);
  if (entry.origin != ExportOrigin::kGuestDll && entry.hle_id == 0U) {
    entry.hle_id = next_hle_id_++;
  }
  const std::uint32_t assigned_id = entry.hle_id;
  libraries_[entry.library_name].by_ordinal[entry.ordinal] = std::move(entry);
  return assigned_id;
}

std::size_t ExportResolver::RegisterModuleExports(const XexModule& module) {
  const std::string lib_name = NormalizeLibraryName(module.name());
  std::size_t count = 0U;
  for (const auto& exp : module.exports()) {
    RegisterExport(ExportEntry{
        .library_name = lib_name,
        .ordinal = exp.ordinal,
        .name = exp.name.empty() ? ("ord_" + std::to_string(exp.ordinal)) : exp.name,
        .type = exp.is_variable ? ExportType::kVariable : ExportType::kFunction,
        .origin = ExportOrigin::kGuestDll,
        .guest_address = exp.guest_address,
        .hle_id = 0U,
        .implemented = true,
    });
    ++count;
  }
  return count;
}

void ExportResolver::Reset() {
  std::unique_lock lock(mutex_);
  libraries_.clear();
  next_hle_id_ = 1U;
}

const ExportEntry* ExportResolver::FindExport(std::string_view library_name,
                                              std::uint16_t ordinal) const {
  const std::string norm = NormalizeLibraryName(library_name);
  std::shared_lock lock(mutex_);
  const auto lib_it = libraries_.find(norm);
  if (lib_it == libraries_.end()) {
    return nullptr;
  }
  const auto exp_it = lib_it->second.by_ordinal.find(ordinal);
  if (exp_it == lib_it->second.by_ordinal.end()) {
    return nullptr;
  }
  return &exp_it->second;
}

const ExportEntry* ExportResolver::FindExportByName(std::string_view library_name,
                                                    std::string_view name) const {
  const std::string norm = NormalizeLibraryName(library_name);
  std::shared_lock lock(mutex_);
  const auto lib_it = libraries_.find(norm);
  if (lib_it == libraries_.end()) {
    return nullptr;
  }
  const ExportEntry* best = nullptr;
  for (const auto& [ord, entry] : lib_it->second.by_ordinal) {
    (void)ord;
    if (!EqualsIgnoreCaseAscii(entry.name, name)) {
      continue;
    }
    if (best == nullptr || (entry.implemented && !best->implemented) ||
        (entry.implemented == best->implemented && entry.ordinal > best->ordinal)) {
      best = &entry;
    }
  }
  return best;
}

std::optional<ExportEntry> ExportResolver::FindExportCopy(std::string_view library_name,
                                                          std::uint16_t ordinal) const {
  const std::string norm = NormalizeLibraryName(library_name);
  std::shared_lock lock(mutex_);
  const auto lib_it = libraries_.find(norm);
  if (lib_it == libraries_.end()) {
    return std::nullopt;
  }
  const auto exp_it = lib_it->second.by_ordinal.find(ordinal);
  if (exp_it == lib_it->second.by_ordinal.end()) {
    return std::nullopt;
  }
  return exp_it->second;
}

std::optional<ExportEntry> ExportResolver::FindExportByNameCopy(std::string_view library_name,
                                                                std::string_view name) const {
  const std::string norm = NormalizeLibraryName(library_name);
  std::shared_lock lock(mutex_);
  const auto lib_it = libraries_.find(norm);
  if (lib_it == libraries_.end()) {
    return std::nullopt;
  }
  const ExportEntry* best = nullptr;
  for (const auto& [ord, entry] : lib_it->second.by_ordinal) {
    (void)ord;
    if (!EqualsIgnoreCaseAscii(entry.name, name)) {
      continue;
    }
    if (best == nullptr || (entry.implemented && !best->implemented) ||
        (entry.implemented == best->implemented && entry.ordinal > best->ordinal)) {
      best = &entry;
    }
  }
  if (best == nullptr) {
    return std::nullopt;
  }
  return *best;
}

std::size_t ExportResolver::ExportCount(std::string_view library_name) const {
  std::shared_lock lock(mutex_);
  if (!library_name.empty()) {
    const auto it = libraries_.find(NormalizeLibraryName(library_name));
    return (it != libraries_.end()) ? it->second.by_ordinal.size() : 0U;
  }
  std::size_t total = 0U;
  for (const auto& [name, tbl] : libraries_) {
    (void)name;
    total += tbl.by_ordinal.size();
  }
  return total;
}

std::vector<std::string> ExportResolver::KnownLibraries() const {
  std::shared_lock lock(mutex_);
  std::vector<std::string> libs;
  libs.reserve(libraries_.size());
  for (const auto& [name, tbl] : libraries_) {
    (void)tbl;
    libs.push_back(name);
  }
  std::ranges::sort(libs);
  return libs;
}

// ============================================================================
// ModuleManager
// ============================================================================

ModuleManager::ModuleManager(xello::memory::Memory* memory, ExportResolver* resolver) noexcept
    : memory_(memory), resolver_(resolver) {}

XexModule* ModuleManager::LoadModuleFromBuffer(std::string_view name,
                                               std::span<const std::byte> data,
                                               const XexKeyRing& key_ring,
                                               XexLoadResult* out_result) {
  auto mod = std::make_unique<XexModule>();
  const XexLoadResult result = mod->LoadFromBuffer(name, data, memory_, key_ring);
  if (out_result != nullptr) {
    *out_result = result;
  }
  if (!result.ok() || !result.headers_parsed || !mod->is_loaded()) {
    return nullptr;
  }
  if (resolver_ != nullptr && !mod->exports().empty()) {
    (void)resolver_->RegisterModuleExports(*mod);
  }
  XexModule* raw = mod.get();
  {
    std::unique_lock lock(mutex_);
    modules_.push_back(std::move(mod));
  }
  return raw;
}

XexModule* ModuleManager::LoadModuleFromVfs(std::string_view vfs_path,
                                            const xello::vfs::VirtualFileSystem& vfs,
                                            const XexKeyRing& key_ring, XexLoadResult* out_result) {
  auto mod = std::make_unique<XexModule>();
  const XexLoadResult result = mod->LoadFromVfs(vfs_path, vfs, memory_, key_ring);
  if (out_result != nullptr) {
    *out_result = result;
  }
  if (!result.ok() || !result.headers_parsed || !mod->is_loaded()) {
    return nullptr;
  }
  if (resolver_ != nullptr && !mod->exports().empty()) {
    (void)resolver_->RegisterModuleExports(*mod);
  }
  XexModule* raw = mod.get();
  {
    std::unique_lock lock(mutex_);
    modules_.push_back(std::move(mod));
  }
  return raw;
}

XexModule* ModuleManager::LoadModuleFromHostFile(const std::filesystem::path& path,
                                                 const XexKeyRing& key_ring,
                                                 XexLoadResult* out_result) {
  auto mod = std::make_unique<XexModule>();
  const XexLoadResult result = mod->LoadFromHostFile(path, memory_, key_ring);
  if (out_result != nullptr) {
    *out_result = result;
  }
  if (!result.ok() || !result.headers_parsed || !mod->is_loaded()) {
    return nullptr;
  }
  if (resolver_ != nullptr && !mod->exports().empty()) {
    (void)resolver_->RegisterModuleExports(*mod);
  }
  XexModule* raw = mod.get();
  {
    std::unique_lock lock(mutex_);
    modules_.push_back(std::move(mod));
  }
  return raw;
}

XexModule* ModuleManager::FindModule(std::string_view name) const {
  const std::string target = ExportResolver::NormalizeLibraryName(name);
  std::shared_lock lock(mutex_);
  for (const auto& mod : modules_) {
    if (ExportResolver::NormalizeLibraryName(mod->name()) == target) {
      return mod.get();
    }
    if (!mod->headers().original_pe_name.empty() &&
        ExportResolver::NormalizeLibraryName(mod->headers().original_pe_name) == target) {
      return mod.get();
    }
  }
  return nullptr;
}

XexModule* ModuleManager::FindModuleContainingAddress(std::uint32_t guest_addr) const {
  std::shared_lock lock(mutex_);
  for (const auto& mod : modules_) {
    if (mod && mod->ContainsGuestAddress(guest_addr)) {
      return mod.get();
    }
  }
  return nullptr;
}

std::vector<XexModule*> ModuleManager::SnapshotModules() const {
  std::shared_lock lock(mutex_);
  std::vector<XexModule*> snapshot;
  snapshot.reserve(modules_.size());
  for (const auto& mod : modules_) {
    if (mod) {
      snapshot.push_back(mod.get());
    }
  }
  return snapshot;
}

ImportResolutionReport ModuleManager::ResolveImports(XexModule& module,
                                                     const xello::vfs::VirtualFileSystem* vfs,
                                                     const XexKeyRing* key_ring) {
  ImportResolutionReport report{};
  std::unordered_set<std::string> resolving_set;
  ResolveImportsInternal(module, vfs, key_ring, resolving_set, &report);
  return report;
}

void ModuleManager::ResolveImportsInternal(XexModule& module,
                                           const xello::vfs::VirtualFileSystem* vfs,
                                           const XexKeyRing* key_ring,
                                           std::unordered_set<std::string>& resolving_set,
                                           ImportResolutionReport* report) {
  const std::string self_key = ExportResolver::NormalizeLibraryName(module.name());
  if (!resolving_set.insert(self_key).second) {
    return;
  }

  std::unordered_set<std::string> missing_libs_seen;
  std::unordered_set<std::string> attempted_dlls;

  for (auto& imp : module.mutable_imports()) {
    ++report->total_imports;
    const std::string norm_lib = ExportResolver::NormalizeLibraryName(imp.library_name);

    const ExportEntry* found =
        (resolver_ != nullptr) ? resolver_->FindExport(norm_lib, imp.ordinal) : nullptr;

    // Attempt on-demand dependent guest DLL load from VFS when library is not a built-in HLE OS
    // module and hasn't been loaded yet.
    if (found == nullptr && !ExportResolver::IsBuiltinHleLibrary(norm_lib) && vfs != nullptr &&
        FindModule(norm_lib) == nullptr && attempted_dlls.insert(norm_lib).second) {
      const std::string candidate_path = "game:\\" + imp.library_name;
      if (vfs->ResolvePath(candidate_path) != nullptr) {
        const XexKeyRing effective_keys = (key_ring != nullptr) ? *key_ring : XexKeyRing{};
        XexLoadResult dep_res{};
        if (XexModule* dep = LoadModuleFromVfs(candidate_path, *vfs, effective_keys, &dep_res);
            dep != nullptr && dep->is_loaded()) {
          report->loaded_dependent_modules.push_back(imp.library_name);
          ResolveImportsInternal(*dep, vfs, key_ring, resolving_set, report);
          if (resolver_ != nullptr) {
            found = resolver_->FindExport(norm_lib, imp.ordinal);
          }
        } else {
          XELLO_LOG_WARN(base::LogCategory::kKernel,
                         "ModuleManager: failed loading dependent DLL '{}' ({}): {}",
                         candidate_path, ToString(dep_res.status), dep_res.error_detail);
        }
      } else if (missing_libs_seen.insert(norm_lib).second) {
        report->missing_libraries.push_back(imp.library_name);
      }
    }

    if (found != nullptr) {
      imp.resolved = true;
      imp.resolved_name = found->name;
      imp.resolved_target_addr = found->guest_address;
      if (found->origin == ExportOrigin::kGuestDll) {
        ++report->resolved_guest_dll;
      } else {
        ++report->resolved_hle;
      }
      if (module.is_mapped_in_memory() && memory_ != nullptr) {
        PatchGuestImportSlot(imp, found);
      }
    } else {
      imp.resolved = false;
      ++report->unresolved;
      report->unresolved_ordinals.emplace_back(imp.library_name, imp.ordinal);
      if (module.is_mapped_in_memory() && memory_ != nullptr) {
        PatchGuestImportSlot(imp, nullptr);
      }
    }
  }
}

void ModuleManager::PatchGuestImportSlot(const XexImportEntry& import_entry,
                                         const ExportEntry* resolved_export) {
  if (memory_ == nullptr || !memory_->IsInitialized()) {
    return;
  }

  if (import_entry.is_variable) {
    if (import_entry.table_guest_addr != 0U && resolved_export != nullptr &&
        resolved_export->guest_address != 0U) {
      WritePatchedU32(*memory_, import_entry.table_guest_addr, resolved_export->guest_address);
    }
    return;
  }

  // Function import: patch guest DLL trampoline or HLE syscall thunk.
  if (resolved_export != nullptr && resolved_export->origin == ExportOrigin::kGuestDll &&
      resolved_export->guest_address != 0U) {
    const std::uint32_t target = resolved_export->guest_address;
    if (import_entry.table_guest_addr != 0U) {
      WritePatchedU32(*memory_, import_entry.table_guest_addr, target);
    }
    if (import_entry.thunk_guest_addr != 0U) {
      // PPC64 absolute branch trampoline (16 bytes):
      //   lis   r11, hi16(target)   (0x3D600000 | hi16)
      //   ori   r11, r11, lo16      (0x616B0000 | lo16)
      //   mtctr r11                 (0x7D6903A6)
      //   bctr                      (0x4E800420)
      const std::uint32_t hi16 = (target >> 16U) & 0xFFFFU;
      const std::uint32_t lo16 = target & 0xFFFFU;
      WritePatchedThunk(*memory_, import_entry.thunk_guest_addr, 0x3D600000U | hi16,
                        0x616B0000U | lo16, 0x7D6903A6U, 0x4E800420U);
    }
    return;
  }

  // HLE thunk (or unresolved stub): encode recognizable PPC syscall dispatch stub:
  //   li  r0, <hle_id_or_tagged_ord>  (0x38000000 | id15)
  //   sc                              (0x44000002)
  //   blr                             (0x4E800020)
  //   nop                             (0x60000000)
  // Unresolved ordinals are tagged with bit 14 (0x4000) so they remain positive 16-bit immediates
  // for `li r0` and never collide with valid HleThunkDispatcher hle_id slots.
  const std::uint32_t dispatch_id =
      (resolved_export != nullptr && resolved_export->hle_id != 0U)
          ? (resolved_export->hle_id & 0x7FFFU)
          : (0x4000U | (static_cast<std::uint32_t>(import_entry.ordinal) & 0x3FFFU));
  if (import_entry.thunk_guest_addr != 0U) {
    WritePatchedThunk(*memory_, import_entry.thunk_guest_addr, 0x38000000U | dispatch_id,
                      0x44000002U, 0x4E800020U, 0x60000000U);
    if (import_entry.table_guest_addr != 0U) {
      WritePatchedU32(*memory_, import_entry.table_guest_addr, import_entry.thunk_guest_addr);
    }
  } else if (import_entry.table_guest_addr != 0U && resolved_export != nullptr &&
             resolved_export->guest_address != 0U) {
    WritePatchedU32(*memory_, import_entry.table_guest_addr, resolved_export->guest_address);
  }
}

void ModuleManager::UnloadAll() {
  std::unique_lock lock(mutex_);
  if (memory_ != nullptr && memory_->IsInitialized()) {
    for (auto& mod : modules_) {
      mod->Unload(*memory_);
    }
  }
  modules_.clear();
}

}  // namespace xello::kernel
