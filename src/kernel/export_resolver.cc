// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/kernel/export_resolver.h"

#include "xmetal/base/bit_ops.h"
#include "xmetal/base/logging.h"

#include <algorithm>
#include <cctype>
#include <utility>

namespace xmetal::kernel {

namespace {

struct OrdinalSeed {
  std::uint16_t ordinal;
  const char* name;
  ExportType type;

  constexpr OrdinalSeed(std::uint16_t ord, const char* nm, ExportType ty) noexcept
      : ordinal(ord), name(nm), type(ty) {}
};

constexpr OrdinalSeed xbox_krnl_ordinals[] = {
    {1, "DbgBreakPoint", ExportType::kFunction},
    {2, "DbgBreakPointWithStatus", ExportType::kFunction},
    {3, "DbgPrint", ExportType::kFunction},
    {7, "ExAllocatePool", ExportType::kFunction},
    {8, "ExAllocatePoolWithTag", ExportType::kFunction},
    {9, "ExAllocatePoolTypeWithTag", ExportType::kFunction},
    {10, "ExConsoleGameRegion", ExportType::kVariable},
    {11, "ExCreateThread", ExportType::kFunction},
    {12, "ExEventObjectType", ExportType::kVariable},
    {13, "ExFreePool", ExportType::kFunction},
    {14, "ExGetXConfigSetting", ExportType::kFunction},
    {15, "ExInitializeReadWriteLock", ExportType::kFunction},
    {16, "ExMutantObjectType", ExportType::kVariable},
    {17, "ExQueryPoolBlockSize", ExportType::kFunction},
    {18, "ExRegisterThreadNotification", ExportType::kFunction},
    {19, "ExRegisterTitleTerminateNotification", ExportType::kFunction},
    {20, "ExSemaphoreObjectType", ExportType::kVariable},
    {21, "ExSetXConfigSetting", ExportType::kFunction},
    {22, "ExTerminateThread", ExportType::kFunction},
    {23, "ExTerminateTitleProcess", ExportType::kFunction},
    {24, "ExThreadObjectType", ExportType::kVariable},
    {25, "ExTimerObjectType", ExportType::kVariable},
    {26, "MmGetPoolAllocatedSize", ExportType::kFunction},
    {27, "MmGetPoolTotalSize", ExportType::kFunction},
    {40, "HalReturnToFirmware", ExportType::kFunction},
    {41, "HalSendSMCMessage", ExportType::kFunction},
    {66, "KeAcquireSpinLockAtRaisedIrql", ExportType::kFunction},
    {67, "KeAlertResumeThread", ExportType::kFunction},
    {68, "KeAlertThread", ExportType::kFunction},
    {70, "KeBugCheck", ExportType::kFunction},
    {71, "KeBugCheckEx", ExportType::kFunction},
    {82, "KeDelayExecutionThread", ExportType::kFunction},
    {86, "KeEnableFpuExceptions", ExportType::kFunction},
    {87, "KeEnterCriticalRegion", ExportType::kFunction},
    {91, "KeFlushCacheRange", ExportType::kFunction},
    {94, "KeGetCurrentProcessType", ExportType::kFunction},
    {95, "KeInitializeApc", ExportType::kFunction},
    {96, "KeInitializeDpc", ExportType::kFunction},
    {97, "KeInitializeEvent", ExportType::kFunction},
    {98, "KeInitializeMutant", ExportType::kFunction},
    {99, "KeInitializeQueue", ExportType::kFunction},
    {100, "KeInitializeSemaphore", ExportType::kFunction},
    {101, "KeInitializeTimerEx", ExportType::kFunction},
    {104, "KeInsertQueue", ExportType::kFunction},
    {105, "KeInsertQueueApc", ExportType::kFunction},
    {106, "KeInsertQueueDpc", ExportType::kFunction},
    {107, "KeLeaveCriticalRegion", ExportType::kFunction},
    {108, "KeLockL2", ExportType::kFunction},
    {113, "KePulseEvent", ExportType::kFunction},
    {114, "KeQueryBasePriorityThread", ExportType::kFunction},
    {115, "KeQueryInterruptTime", ExportType::kFunction},
    {116, "KeQueryPerformanceFrequency", ExportType::kFunction},
    {117, "KeQuerySystemTime", ExportType::kFunction},
    {118, "KeRaiseIrqlToDpcLevel", ExportType::kFunction},
    {123, "KeReleaseMutant", ExportType::kFunction},
    {124, "KeReleaseSemaphore", ExportType::kFunction},
    {125, "KeReleaseSpinLockFromRaisedIrql", ExportType::kFunction},
    {128, "KeRemoveQueue", ExportType::kFunction},
    {131, "KeResetEvent", ExportType::kFunction},
    {132, "KeRestoreFloatingPointState", ExportType::kFunction},
    {133, "KeRestoreVectorUnitState", ExportType::kFunction},
    {134, "KeResumeThread", ExportType::kFunction},
    {137, "KeSaveFloatingPointState", ExportType::kFunction},
    {138, "KeSaveVectorUnitState", ExportType::kFunction},
    {139, "KeSetAffinityThread", ExportType::kFunction},
    {140, "KeSetBasePriorityThread", ExportType::kFunction},
    {141, "KeSetCurrentProcessType", ExportType::kFunction},
    {143, "KeSetDisableBoostThread", ExportType::kFunction},
    {144, "KeSetEvent", ExportType::kFunction},
    {145, "KeSetEventBoostPriority", ExportType::kFunction},
    {146, "KeSetPriorityClassThread", ExportType::kFunction},
    {147, "KeSetPriorityThread", ExportType::kFunction},
    {148, "KeSetTimer", ExportType::kFunction},
    {149, "KeSetTimerEx", ExportType::kFunction},
    {151, "KeStallExecutionProcessor", ExportType::kFunction},
    {152, "KeSuspendThread", ExportType::kFunction},
    {153, "KeSweepDcacheRange", ExportType::kFunction},
    {154, "KeSweepIcacheRange", ExportType::kFunction},
    {155, "KeTestAlertThread", ExportType::kFunction},
    {156, "KeTimeStampBundle", ExportType::kVariable},
    {157, "KeTlsAlloc", ExportType::kFunction},
    {158, "KeTlsFree", ExportType::kFunction},
    {159, "KeTlsGetValue", ExportType::kFunction},
    {160, "KeTlsSetValue", ExportType::kFunction},
    {163, "KeUnlockL2", ExportType::kFunction},
    {164, "KeWaitForMultipleObjects", ExportType::kFunction},
    {165, "KeWaitForSingleObject", ExportType::kFunction},
    {166, "KfAcquireSpinLock", ExportType::kFunction},
    {167, "KfLowerIrql", ExportType::kFunction},
    {168, "KfRaiseIrql", ExportType::kFunction},
    {169, "KfReleaseSpinLock", ExportType::kFunction},
    {177, "KeTryToAcquireSpinLockAtRaisedIrql", ExportType::kFunction},
    {180, "MmAllocatePhysicalMemory", ExportType::kFunction},
    {181, "MmAllocatePhysicalMemoryEx", ExportType::kFunction},
    {183, "MmCreateKernelStack", ExportType::kFunction},
    {184, "MmDeleteKernelStack", ExportType::kFunction},
    {185, "MmFreePhysicalMemory", ExportType::kFunction},
    {186, "MmGetPhysicalAddress", ExportType::kFunction},
    {187, "MmIsAddressValid", ExportType::kFunction},
    {190, "MmMapIoSpace", ExportType::kFunction},
    {192, "MmQueryAddressProtect", ExportType::kFunction},
    {193, "MmQueryAllocationSize", ExportType::kFunction},
    {194, "MmQueryStatistics", ExportType::kFunction},
    {195, "MmSetAddressProtect", ExportType::kFunction},
    {198, "MmUnmapIoSpace", ExportType::kFunction},
    {204, "NtAllocateVirtualMemory", ExportType::kFunction},
    {205, "NtCancelTimer", ExportType::kFunction},
    {206, "NtClearEvent", ExportType::kFunction},
    {207, "NtClose", ExportType::kFunction},
    {208, "NtCreateDirectoryObject", ExportType::kFunction},
    {209, "NtCreateEvent", ExportType::kFunction},
    {210, "NtCreateFile", ExportType::kFunction},
    {211, "NtCreateIoCompletion", ExportType::kFunction},
    {212, "NtCreateMutant", ExportType::kFunction},
    {213, "NtCreateSemaphore", ExportType::kFunction},
    {214, "NtCreateSymbolicLinkObject", ExportType::kFunction},
    {215, "NtCreateTimer", ExportType::kFunction},
    {216, "NtDeleteFile", ExportType::kFunction},
    {217, "NtDeviceIoControlFile", ExportType::kFunction},
    {218, "NtDuplicateObject", ExportType::kFunction},
    {219, "NtFlushBuffersFile", ExportType::kFunction},
    {220, "NtFreeVirtualMemory", ExportType::kFunction},
    {223, "NtOpenFile", ExportType::kFunction},
    {225, "NtProtectVirtualMemory", ExportType::kFunction},
    {226, "NtPulseEvent", ExportType::kFunction},
    {227, "NtQueueApcThread", ExportType::kFunction},
    {228, "NtQueryDirectoryFile", ExportType::kFunction},
    {230, "NtQueryEvent", ExportType::kFunction},
    {231, "NtQueryFullAttributesFile", ExportType::kFunction},
    {232, "NtQueryInformationFile", ExportType::kFunction},
    {234, "NtQueryMutant", ExportType::kFunction},
    {235, "NtQuerySemaphore", ExportType::kFunction},
    {237, "NtQueryTimer", ExportType::kFunction},
    {238, "NtQueryVirtualMemory", ExportType::kFunction},
    {239, "NtQueryVolumeInformationFile", ExportType::kFunction},
    {240, "NtReadFile", ExportType::kFunction},
    {241, "NtReadFileScatter", ExportType::kFunction},
    {242, "NtReleaseMutant", ExportType::kFunction},
    {243, "NtReleaseSemaphore", ExportType::kFunction},
    {245, "NtResumeThread", ExportType::kFunction},
    {246, "NtSetEvent", ExportType::kFunction},
    {247, "NtSetInformationFile", ExportType::kFunction},
    {249, "NtSetSystemTime", ExportType::kFunction},
    {250, "NtSetTimerEx", ExportType::kFunction},
    {251, "NtSignalAndWaitForSingleObjectEx", ExportType::kFunction},
    {252, "NtSuspendThread", ExportType::kFunction},
    {253, "NtWaitForSingleObjectEx", ExportType::kFunction},
    {254, "NtWaitForMultipleObjectsEx", ExportType::kFunction},
    {255, "NtWriteFile", ExportType::kFunction},
    {256, "NtWriteFileGather", ExportType::kFunction},
    {257, "NtYieldExecution", ExportType::kFunction},
    {259, "ObCreateSymbolicLink", ExportType::kFunction},
    {260, "ObDeleteSymbolicLink", ExportType::kFunction},
    {261, "ObDereferenceObject", ExportType::kFunction},
    {262, "ObDirectoryObjectType", ExportType::kVariable},
    {263, "ObGetWaitableObject", ExportType::kFunction},
    {264, "ObInsertObject", ExportType::kFunction},
    {265, "ObIsTitleObject", ExportType::kFunction},
    {266, "ObLookupAnyThreadByThreadId", ExportType::kFunction},
    {267, "ObLookupThreadByThreadId", ExportType::kFunction},
    {269, "ObOpenObjectByName", ExportType::kFunction},
    {270, "ObOpenObjectByPointer", ExportType::kFunction},
    {271, "ObReferenceObject", ExportType::kFunction},
    {272, "ObReferenceObjectByHandle", ExportType::kFunction},
    {273, "ObReferenceObjectByName", ExportType::kFunction},
    {274, "ObSymbolicLinkObjectType", ExportType::kVariable},
    {275, "ObTranslateSymbolicLink", ExportType::kFunction},
    {277, "RtlAnsiStringToUnicodeString", ExportType::kFunction},
    {282, "RtlCaptureContext", ExportType::kFunction},
    {283, "RtlCompareMemory", ExportType::kFunction},
    {284, "RtlCompareMemoryUlong", ExportType::kFunction},
    {285, "RtlCompareString", ExportType::kFunction},
    {287, "RtlCompareUnicodeString", ExportType::kFunction},
    {294, "RtlEnterCriticalSection", ExportType::kFunction},
    {298, "RtlFreeAnsiString", ExportType::kFunction},
    {299, "RtlFreeUnicodeString", ExportType::kFunction},
    {300, "RtlGetCallersAddress", ExportType::kFunction},
    {301, "RtlGetStackLimits", ExportType::kFunction},
    {302, "RtlImageXexHeaderField", ExportType::kFunction},
    {303, "RtlInitAnsiString", ExportType::kFunction},
    {304, "RtlInitUnicodeString", ExportType::kFunction},
    {305, "RtlInitializeCriticalSection", ExportType::kFunction},
    {306, "RtlInitializeCriticalSectionAndSpinCount", ExportType::kFunction},
    {307, "RtlLeaveCriticalSection", ExportType::kFunction},
    {308, "RtlLookupFunctionEntry", ExportType::kFunction},
    {310, "RtlMultiByteToUnicodeN", ExportType::kFunction},
    {312, "RtlNtStatusToDosError", ExportType::kFunction},
    {313, "RtlRaiseException", ExportType::kFunction},
    {314, "RtlRaiseStatus", ExportType::kFunction},
    {316, "RtlScprintf", ExportType::kFunction},
    {317, "RtlSnprintf", ExportType::kFunction},
    {318, "RtlSprintf", ExportType::kFunction},
    {320, "RtlSnwprintf", ExportType::kFunction},
    {321, "RtlSwprintf", ExportType::kFunction},
    {322, "RtlTimeFieldsToTime", ExportType::kFunction},
    {323, "RtlTimeToTimeFields", ExportType::kFunction},
    {324, "RtlTryEnterCriticalSection", ExportType::kFunction},
    {325, "RtlUnicodeStringToAnsiString", ExportType::kFunction},
    {326, "RtlUnicodeToMultiByteN", ExportType::kFunction},
    {330, "RtlUnwind", ExportType::kFunction},
    {331, "RtlUnwind2", ExportType::kFunction},
    {334, "RtlVirtualUnwind", ExportType::kFunction},
    {336, "RtlVsnprintf", ExportType::kFunction},
    {337, "RtlVsprintf", ExportType::kFunction},
    {339, "RtlVsnwprintf", ExportType::kFunction},
    {340, "RtlVswprintf", ExportType::kFunction},
    {342, "XboxHardwareInfo", ExportType::kVariable},
    {343, "XboxKrnlBaseVersion", ExportType::kVariable},
    {344, "XboxKrnlVersion", ExportType::kVariable},
    {345, "XeCryptAesKey", ExportType::kFunction},
    {346, "XeCryptAesEcb", ExportType::kFunction},
    {347, "XeCryptAesCbc", ExportType::kFunction},
    {385, "XeCryptShaInit", ExportType::kFunction},
    {386, "XeCryptShaUpdate", ExportType::kFunction},
    {387, "XeCryptShaFinal", ExportType::kFunction},
    {388, "XeCryptSha", ExportType::kFunction},
    {399, "XeCryptRandom", ExportType::kFunction},
    {403, "XexExecutableModuleHandle", ExportType::kVariable},
    {404, "XexCheckExecutablePrivilege", ExportType::kFunction},
    {405, "XexGetModuleHandle", ExportType::kFunction},
    {406, "XexGetModuleSection", ExportType::kFunction},
    {407, "XexGetProcedureAddress", ExportType::kFunction},
    {408, "XexLoadExecutable", ExportType::kFunction},
    {409, "XexLoadImage", ExportType::kFunction},
    {410, "XexLoadImageFromMemory", ExportType::kFunction},
    {411, "XexLoadImageHeaders", ExportType::kFunction},
    {412, "XexPcToFileHeader", ExportType::kFunction},
    {417, "XexUnloadImage", ExportType::kFunction},
    {418, "XexUnloadImageAndExitThread", ExportType::kFunction},
    {419, "XexUnloadTitleModules", ExportType::kFunction},
    {420, "XexVerifyImageHeaders", ExportType::kFunction},
    {432, "VdCallGraphicsNotificationRoutines", ExportType::kFunction},
    {439, "VdGetCurrentDisplayGamma", ExportType::kFunction},
    {440, "VdGetCurrentDisplayInformation", ExportType::kFunction},
    {442, "VdGetGraphicsAsicID", ExportType::kFunction},
    {443, "VdGetSystemCommandBuffer", ExportType::kFunction},
    {444, "VdGlobalDevice", ExportType::kVariable},
    {445, "VdGlobalXamDevice", ExportType::kVariable},
    {446, "VdGpuClockInMHz", ExportType::kVariable},
    {447, "VdHSIOCalibrationLock", ExportType::kVariable},
    {448, "VdInitializeEngines", ExportType::kFunction},
    {449, "VdInitializeRingBuffer", ExportType::kFunction},
    {450, "VdInitializeScaler", ExportType::kFunction},
    {451, "VdInitializeScalerCommandBuffer", ExportType::kFunction},
    {455, "VdQueryVideoFlags", ExportType::kFunction},
    {456, "VdQueryVideoMode", ExportType::kFunction},
    {465, "VdSetDisplayMode", ExportType::kFunction},
    {467, "VdSetGraphicsInterruptCallback", ExportType::kFunction},
    {470, "VdSetSystemCommandBuffer", ExportType::kFunction},
    {474, "VdShutdownEngines", ExportType::kFunction},
    {475, "VdSwap", ExportType::kFunction},
    {478, "VdEnableRingBufferRPtrWriteBack", ExportType::kFunction},
    {480, "XAudioGetSpeakerConfig", ExportType::kFunction},
    {481, "XAudioGetVoiceCategoryVolume", ExportType::kFunction},
    {482, "XAudioGetVoiceCategoryVolumeChangeMask", ExportType::kFunction},
    {483, "XAudioRegisterRenderDriverClient", ExportType::kFunction},
    {484, "XAudioStartEngine", ExportType::kFunction},
    {485, "XAudioStopEngine", ExportType::kFunction},
    {486, "XAudioSubmitRenderDriverFrame", ExportType::kFunction},
    {487, "XAudioUnregisterRenderDriverClient", ExportType::kFunction},
    {488, "XMACreateContext", ExportType::kFunction},
    {489, "XMAReleaseContext", ExportType::kFunction},
    {490, "XMAEnableContext", ExportType::kFunction},
    {491, "XMADisableContext", ExportType::kFunction},
    {492, "XMAGetOutputBufferWriteOffset", ExportType::kFunction},
    {493, "XMASetOutputBufferReadOffset", ExportType::kFunction},
    {494, "XMAGetOutputBufferReadOffset", ExportType::kFunction},
    {495, "XMASetOutputBufferValid", ExportType::kFunction},
    {496, "XMAIsOutputBufferValid", ExportType::kFunction},
    {497, "XMASetInputBuffer0Valid", ExportType::kFunction},
    {498, "XMAIsInputBuffer0Valid", ExportType::kFunction},
    {499, "XMASetInputBuffer1Valid", ExportType::kFunction},
    {500, "XMAIsInputBuffer1Valid", ExportType::kFunction},
    {501, "XMASetInputBuffer0", ExportType::kFunction},
    {502, "XMASetInputBuffer1", ExportType::kFunction},
    {503, "XMAGetPacketMetadata", ExportType::kFunction},
    {504, "XMABlockWhileInUse", ExportType::kFunction},
    {505, "XMASetContextData", ExportType::kFunction},
    {506, "XMAGetContextData", ExportType::kFunction},
    {509, "XMASetLoopData", ExportType::kFunction},
    {510, "XMASetInputBufferReadOffset", ExportType::kFunction},
    {511, "XMAGetInputBufferReadOffset", ExportType::kFunction},
    {579, "ExLoadedCommandLine", ExportType::kVariable},
    {580, "ExLoadedImageName", ExportType::kVariable},
    {610, "NtAllocateEncryptedMemory", ExportType::kFunction},
    {611, "NtFreeEncryptedMemory", ExportType::kFunction},
};

constexpr OrdinalSeed xam_ordinals[] = {
    {1, "NetDll_WSAStartup", ExportType::kFunction},
    {2, "NetDll_WSACleanup", ExportType::kFunction},
    {3, "NetDll_socket", ExportType::kFunction},
    {4, "NetDll_closesocket", ExportType::kFunction},
    {5, "NetDll_shutdown", ExportType::kFunction},
    {6, "NetDll_ioctlsocket", ExportType::kFunction},
    {7, "NetDll_setsockopt", ExportType::kFunction},
    {8, "NetDll_getsockopt", ExportType::kFunction},
    {9, "NetDll_getsockname", ExportType::kFunction},
    {10, "NetDll_getpeername", ExportType::kFunction},
    {11, "NetDll_bind", ExportType::kFunction},
    {12, "NetDll_connect", ExportType::kFunction},
    {13, "NetDll_listen", ExportType::kFunction},
    {14, "NetDll_accept", ExportType::kFunction},
    {15, "NetDll_select", ExportType::kFunction},
    {18, "NetDll_recv", ExportType::kFunction},
    {20, "NetDll_recvfrom", ExportType::kFunction},
    {22, "NetDll_send", ExportType::kFunction},
    {24, "NetDll_sendto", ExportType::kFunction},
    {51, "NetDll_XNetStartup", ExportType::kFunction},
    {52, "NetDll_XNetCleanup", ExportType::kFunction},
    {53, "NetDll_XNetRandom", ExportType::kFunction},
    {73, "NetDll_XNetGetTitleXnAddr", ExportType::kFunction},
    {75, "NetDll_XNetGetEthernetLinkStatus", ExportType::kFunction},
    {400, "XamInputGetCapabilities", ExportType::kFunction},
    {401, "XamInputGetState", ExportType::kFunction},
    {402, "XamInputSetState", ExportType::kFunction},
    {403, "XamInputGetKeystroke", ExportType::kFunction},
    {404, "XamInputEnableAutobind", ExportType::kFunction},
    {405, "XamInputRawState", ExportType::kFunction},
    {412, "XamInputGetKeystrokeEx", ExportType::kFunction},
    {420, "XamLoaderLaunchTitle", ExportType::kFunction},
    {421, "XamLoaderLaunchTitleEx", ExportType::kFunction},
    {422, "XamLoaderSetLaunchData", ExportType::kFunction},
    {423, "XamLoaderGetLaunchDataSize", ExportType::kFunction},
    {424, "XamLoaderGetLaunchData", ExportType::kFunction},
    {425, "XamLoaderTerminateTitle", ExportType::kFunction},
    {463, "XamGetExecutionId", ExportType::kFunction},
    {464, "XamGetSystemVersion", ExportType::kFunction},
    {470, "XamAlloc", ExportType::kFunction},
    {472, "XamFree", ExportType::kFunction},
    {476, "XamContentGetLicenseMask", ExportType::kFunction},
    {522, "XamUserGetXUID", ExportType::kFunction},
    {523, "XamUserGetSigninState", ExportType::kFunction},
    {524, "XamUserGetIndexFromXUID", ExportType::kFunction},
    {525, "XamUserGetXUIDFromIndex", ExportType::kFunction},
    {526, "XamUserGetName", ExportType::kFunction},
    {528, "XamUserGetSigninInfo", ExportType::kFunction},
    {530, "XamUserCheckPrivilege", ExportType::kFunction},
    {531, "XamUserAreUsersFriends", ExportType::kFunction},
    {536, "XamUserReadProfileSettings", ExportType::kFunction},
    {537, "XamUserWriteProfileSettings", ExportType::kFunction},
    {538, "XamUserCreateAchievementEnumerator", ExportType::kFunction},
    {539, "XamUserCreateStatsEnumerator", ExportType::kFunction},
    {551, "XamUserGetMembershipTierFromXUID", ExportType::kFunction},
    {590, "XamEnumerate", ExportType::kFunction},
    {591, "XamCreateEnumeratorHandle", ExportType::kFunction},
    {592, "XamGetPrivateEnumStructureFromHandle", ExportType::kFunction},
    {600, "XamContentCreate", ExportType::kFunction},
    {601, "XamContentCreateEx", ExportType::kFunction},
    {602, "XamContentClose", ExportType::kFunction},
    {603, "XamContentGetThumbnail", ExportType::kFunction},
    {604, "XamContentSetThumbnail", ExportType::kFunction},
    {605, "XamContentDelete", ExportType::kFunction},
    {606, "XamContentCreateEnumerator", ExportType::kFunction},
    {607, "XamContentCreateDeviceEnumerator", ExportType::kFunction},
    {608, "XamContentGetDeviceData", ExportType::kFunction},
    {609, "XamContentGetDeviceName", ExportType::kFunction},
    {611, "XamContentGetDeviceState", ExportType::kFunction},
    {612, "XamContentFlush", ExportType::kFunction},
    {614, "XamContentGetCreator", ExportType::kFunction},
    {640, "XamTaskSchedule", ExportType::kFunction},
    {641, "XamTaskShouldExit", ExportType::kFunction},
    {642, "XamTaskCloseHandle", ExportType::kFunction},
    {643, "XamTaskCancel", ExportType::kFunction},
    {650, "XamNotifyCreateListener", ExportType::kFunction},
    {651, "XamNotifyGetNext", ExportType::kFunction},
    {652, "XamNotifyDestroyListener", ExportType::kFunction},
    {653, "XamNotifyCreateListenerInternal", ExportType::kFunction},
    {700, "XamShowSigninUI", ExportType::kFunction},
    {701, "XamShowFriendsUI", ExportType::kFunction},
    {704, "XamShowKeyboardUI", ExportType::kFunction},
    {714, "XamShowMessageBoxUI", ExportType::kFunction},
    {715, "XamShowDeviceSelectorUI", ExportType::kFunction},
    {745, "XamShowMessageBoxUIEx", ExportType::kFunction},
};

constexpr OrdinalSeed xbdm_ordinals[] = {
    {1, "DmAllocatePool", ExportType::kFunction},
    {2, "DmAllocatePoolWithTag", ExportType::kFunction},
    {4, "DmFreePool", ExportType::kFunction},
    {6, "DmGetMemory", ExportType::kFunction},
    {8, "DmGetThreadList", ExportType::kFunction},
    {9, "DmGetXbeInfo", ExportType::kFunction},
    {10, "DmGetXboxName", ExportType::kFunction},
    {14, "DmIsDebuggerPresent", ExportType::kFunction},
    {17, "DmMapDevkitDrive", ExportType::kFunction},
    {21, "DmSendNotificationString", ExportType::kFunction},
    {26, "DmSetMemory", ExportType::kFunction},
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

void WritePatchedU32(xmetal::memory::Memory& memory, std::uint32_t guest_addr,
                     std::uint32_t value) {
  const auto page_base =
      xmetal::base::AlignDown<std::uint32_t>(guest_addr, xmetal::memory::guest_page_size_4k);
  const xmetal::memory::PageAccess prev = memory.QueryProtect(page_base);
  const bool needs_temp_write = !xmetal::memory::HasWriteAccess(prev);

  if (needs_temp_write) {
    (void)memory.Protect(
        page_base, xmetal::memory::guest_page_size_4k,
        xmetal::memory::CombinePageAccess(prev, xmetal::memory::PageAccess::kReadWrite));
  }

  memory.Write<std::uint32_t>(guest_addr, value);

  if (needs_temp_write) {
    (void)memory.Protect(page_base, xmetal::memory::guest_page_size_4k, prev);
  }
}

void WritePatchedThunk(xmetal::memory::Memory& memory, std::uint32_t thunk_addr, std::uint32_t w0,
                       std::uint32_t w1, std::uint32_t w2, std::uint32_t w3) {
  const auto first_page =
      xmetal::base::AlignDown<std::uint32_t>(thunk_addr, xmetal::memory::guest_page_size_4k);
  const auto last_page =
      xmetal::base::AlignDown<std::uint32_t>(thunk_addr + 12U, xmetal::memory::guest_page_size_4k);

  const xmetal::memory::PageAccess prev0 = memory.QueryProtect(first_page);
  const bool rw0 = !xmetal::memory::HasWriteAccess(prev0);
  xmetal::memory::PageAccess prev1 = prev0;
  bool rw1 = false;

  if (rw0) {
    (void)memory.Protect(
        first_page, xmetal::memory::guest_page_size_4k,
        xmetal::memory::CombinePageAccess(prev0, xmetal::memory::PageAccess::kReadWrite));
  }
  if (last_page != first_page) {
    prev1 = memory.QueryProtect(last_page);
    rw1 = !xmetal::memory::HasWriteAccess(prev1);
    if (rw1) {
      (void)memory.Protect(
          last_page, xmetal::memory::guest_page_size_4k,
          xmetal::memory::CombinePageAccess(prev1, xmetal::memory::PageAccess::kReadWrite));
    }
  }

  memory.Write<std::uint32_t>(thunk_addr + 0U, w0);
  memory.Write<std::uint32_t>(thunk_addr + 4U, w1);
  memory.Write<std::uint32_t>(thunk_addr + 8U, w2);
  memory.Write<std::uint32_t>(thunk_addr + 12U, w3);

  if (rw1) {
    (void)memory.Protect(last_page, xmetal::memory::guest_page_size_4k, prev1);
  }
  if (rw0) {
    (void)memory.Protect(first_page, xmetal::memory::guest_page_size_4k, prev0);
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

const ExportEntry* ExportResolver::FindExport(std::string_view library_name,
                                              std::uint16_t ordinal) const {
  const std::string norm = NormalizeLibraryName(library_name);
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
  const auto lib_it = libraries_.find(norm);
  if (lib_it == libraries_.end()) {
    return nullptr;
  }
  for (const auto& [ord, entry] : lib_it->second.by_ordinal) {
    (void)ord;
    if (EqualsIgnoreCaseAscii(entry.name, name)) {
      return &entry;
    }
  }
  return nullptr;
}

std::size_t ExportResolver::ExportCount(std::string_view library_name) const {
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

ModuleManager::ModuleManager(xmetal::memory::Memory* memory, ExportResolver* resolver) noexcept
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
  if (!result.headers_parsed) {
    return nullptr;
  }
  if (result.image_loaded && resolver_ != nullptr && !mod->exports().empty()) {
    (void)resolver_->RegisterModuleExports(*mod);
  }
  XexModule* raw = mod.get();
  modules_.push_back(std::move(mod));
  return raw;
}

XexModule* ModuleManager::LoadModuleFromVfs(std::string_view vfs_path,
                                            const xmetal::vfs::VirtualFileSystem& vfs,
                                            const XexKeyRing& key_ring, XexLoadResult* out_result) {
  auto mod = std::make_unique<XexModule>();
  const XexLoadResult result = mod->LoadFromVfs(vfs_path, vfs, memory_, key_ring);
  if (out_result != nullptr) {
    *out_result = result;
  }
  if (!result.headers_parsed) {
    return nullptr;
  }
  if (result.image_loaded && resolver_ != nullptr && !mod->exports().empty()) {
    (void)resolver_->RegisterModuleExports(*mod);
  }
  XexModule* raw = mod.get();
  modules_.push_back(std::move(mod));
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
  if (!result.headers_parsed) {
    return nullptr;
  }
  if (result.image_loaded && resolver_ != nullptr && !mod->exports().empty()) {
    (void)resolver_->RegisterModuleExports(*mod);
  }
  XexModule* raw = mod.get();
  modules_.push_back(std::move(mod));
  return raw;
}

XexModule* ModuleManager::FindModule(std::string_view name) const {
  const std::string target = ExportResolver::NormalizeLibraryName(name);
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

ImportResolutionReport ModuleManager::ResolveImports(XexModule& module,
                                                     const xmetal::vfs::VirtualFileSystem* vfs,
                                                     const XexKeyRing* key_ring) {
  ImportResolutionReport report{};
  std::unordered_set<std::string> resolving_set;
  ResolveImportsInternal(module, vfs, key_ring, resolving_set, &report);
  return report;
}

void ModuleManager::ResolveImportsInternal(XexModule& module,
                                           const xmetal::vfs::VirtualFileSystem* vfs,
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
  //   li  r0, <hle_id_or_ord>  (0x38000000 | id16)
  //   sc                       (0x44000002)
  //   blr                      (0x4E800020)
  //   nop                      (0x60000000)
  const std::uint32_t dispatch_id =
      (resolved_export != nullptr && resolved_export->hle_id != 0U)
          ? (resolved_export->hle_id & 0xFFFFU)
          : (static_cast<std::uint32_t>(import_entry.ordinal) & 0xFFFFU);
  if (import_entry.thunk_guest_addr != 0U) {
    WritePatchedThunk(*memory_, import_entry.thunk_guest_addr, 0x38000000U | dispatch_id,
                      0x44000002U, 0x4E800020U, 0x60000000U);
    if (import_entry.table_guest_addr != 0U) {
      WritePatchedU32(*memory_, import_entry.table_guest_addr, import_entry.thunk_guest_addr);
    }
  }
}

void ModuleManager::UnloadAll() {
  if (memory_ != nullptr && memory_->IsInitialized()) {
    for (auto& mod : modules_) {
      mod->Unload(*memory_);
    }
  }
  modules_.clear();
}

}  // namespace xmetal::kernel
