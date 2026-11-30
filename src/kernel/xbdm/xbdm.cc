// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/kernel/xbdm.h"

#include "xmetal/base/logging.h"
#include "xmetal/kernel/hle_abi.h"
#include "xmetal/kernel/kernel_state.h"
#include "xmetal/vfs/virtual_file_system.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

namespace xmetal::kernel::xbdm {

namespace {

inline void RegisterXbdmOrdinal(KernelState& ks, std::uint16_t ordinal, std::string_view name,
                                HleHandler handler) {
  constexpr std::string_view lib = "xbdm.xex";
  ExportResolver& resolver = ks.export_resolver();
  if (const ExportEntry* existing = resolver.FindExportByName(lib, name);
      existing != nullptr && existing->ordinal != ordinal && !existing->implemented) {
    ExportEntry renamed = *existing;
    renamed.name = "ord_" + std::to_string(existing->ordinal);
    (void)resolver.RegisterExport(std::move(renamed));
  }
  (void)ks.hle_dispatcher().RegisterHandler(lib, ordinal, name, handler);
}

// Ordinal 0x0010 (16): DmGetXbeInfo(name_ptr, out_info_ptr)
void DmGetXbeInfo_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t name_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_info_ptr = ArgGuestAddr(ctx, 1U);

  if (out_info_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    ReturnU32(ctx, xbdm_invalid_arg);
    return;
  }

  GuestDmXbeInfo info{};
  std::string launch_path = "game:\\default.xex";
  if (name_ptr != 0U) {
    const std::string requested = ReadGuestString(*ks.memory(), name_ptr, 255U);
    if (!requested.empty()) {
      launch_path = requested;
    }
  } else if (const XexModule* mod = ks.executable_module();
             mod != nullptr && !mod->name().empty()) {
    launch_path = "game:\\" + mod->name();
  }

  const std::size_t copy_len = std::min(launch_path.size(), sizeof(info.launch_path) - 1U);
  if (copy_len > 0U) {
    std::memcpy(info.launch_path, launch_path.data(), copy_len);
  }
  info.launch_path[copy_len] = '\0';

  if (const XexModule* mod = ks.executable_module(); mod != nullptr) {
    info.timestamp = mod->headers().timestamp;
    info.checksum = mod->headers().checksum;
    info.stack_size = (mod->headers().default_stack_size != 0U) ? mod->headers().default_stack_size
                                                                : default_thread_stack_size;
  } else {
    info.timestamp = 0U;
    info.checksum = 0U;
    info.stack_size = default_thread_stack_size;
  }

  ks.memory()->CopyToGuest(out_info_ptr, &info, sizeof(info));
  ReturnU32(ctx, xbdm_noerr);
}

// Ordinal 0x0015 (21): DmIsDebuggerPresent() -> 0 (FALSE)
void DmIsDebuggerPresent_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, 0U);
}

// Ordinal 0x001E (30): DmRegisterCommandProcessor(prefix_ptr, processor_ptr)
void DmRegisterCommandProcessor_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t prefix_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t proc_ptr = ArgGuestAddr(ctx, 1U);
  std::string prefix;
  if (prefix_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    prefix = ReadGuestString(*ks.memory(), prefix_ptr, 128U);
  }
  XMETAL_LOG_DEBUG(base::LogCategory::kKernel,
                   "[xbdm] DmRegisterCommandProcessor(prefix='{}', proc=0x{:08X})", prefix,
                   proc_ptr);
  ReturnU32(ctx, xbdm_noerr);
}

// Ordinal 0x0024 (36): DmSendNotificationString(message_ptr) -> routes to os_log / spdlog
void DmSendNotificationString_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t msg_ptr = ArgGuestAddr(ctx, 0U);
  if (msg_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    const std::string msg = ReadGuestString(*ks.memory(), msg_ptr, 2048U);
    XMETAL_LOG_INFO(base::LogCategory::kKernel, "[xbdm] {}", msg);
  }
  ReturnU32(ctx, xbdm_noerr);
}

// Ordinal 0x0052 (82): DmCaptureStackBackTrace(frames_to_capture, out_back_trace_ptr)
void DmCaptureStackBackTrace_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t frames = ArgU32(ctx, 0U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 1U);

  if (out_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    ReturnU32(ctx, xbdm_invalid_arg);
    return;
  }

  const std::uint32_t clamped = std::min(frames, 256U);
  for (std::uint32_t i = 0U; i < clamped; ++i) {
    const std::uint32_t addr = (i == 0U) ? static_cast<std::uint32_t>(ctx.lr) : 0U;
    ks.memory()->Write<std::uint32_t>(out_ptr + (i * 4U), addr);
  }
  ReturnU32(ctx, xbdm_noerr);
}

// Ordinal 0x005A (90): DmSetProfilingOptions(flags)
void DmSetProfilingOptions_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t flags = ArgU32(ctx, 0U);
  XMETAL_LOG_DEBUG(base::LogCategory::kKernel, "[xbdm] DmSetProfilingOptions(0x{:08X})", flags);
  ReturnU32(ctx, xbdm_noerr);
}

// Ordinal 0x008D (141): DmMapDevkitDrive()
void DmMapDevkitDrive_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  if (vfs::VirtualFileSystem* vfs = ks.vfs(); vfs != nullptr) {
    (void)vfs->RegisterSymbolicLink("devkit:", vfs::kHarddiskPartition1Path);
  }
  ReturnU32(ctx, xbdm_noerr);
}

}  // namespace

std::size_t RegisterXbdmExports(KernelState& ks) {
  RegisterXbdmOrdinal(ks, 0x0010U, "DmGetXbeInfo", &DmGetXbeInfo_Shim);
  RegisterXbdmOrdinal(ks, 0x0015U, "DmIsDebuggerPresent", &DmIsDebuggerPresent_Shim);
  RegisterXbdmOrdinal(ks, 0x001EU, "DmRegisterCommandProcessor", &DmRegisterCommandProcessor_Shim);
  RegisterXbdmOrdinal(ks, 0x0024U, "DmSendNotificationString", &DmSendNotificationString_Shim);
  RegisterXbdmOrdinal(ks, 0x0052U, "DmCaptureStackBackTrace", &DmCaptureStackBackTrace_Shim);
  RegisterXbdmOrdinal(ks, 0x005AU, "DmSetProfilingOptions", &DmSetProfilingOptions_Shim);
  RegisterXbdmOrdinal(ks, 0x008DU, "DmMapDevkitDrive", &DmMapDevkitDrive_Shim);
  return 7U;
}

}  // namespace xmetal::kernel::xbdm
