// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/logging.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/memory/memory.h"
#include "xello/memory/mmio.h"

#include "xboxkrnl_internal.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <memory>
#include <mutex>

namespace xello::kernel::xboxkrnl {

namespace {

// Strict subsystem boundary: xboxkrnl_video.cc interacts with the GPU exclusively via
// xello::gpu::IGraphicsSystem (zero Metal / QuartzCore headers).

[[nodiscard]] gpu::DisplayMode QueryEffectiveDisplayMode(const KernelState& ks) noexcept {
  if (gpu::IGraphicsSystem* gs = ks.graphics_system(); gs != nullptr) {
    return gs->GetCurrentDisplayMode();
  }
  return gpu::DisplayMode{};
}

void WriteGuestVideoMode(memory::Memory& mem, std::uint32_t video_mode_ptr,
                         const gpu::DisplayMode& mode) {
  GuestVideoMode guest_mode{};
  guest_mode.display_width = mode.width;
  guest_mode.display_height = mode.height;
  guest_mode.is_interlaced = mode.is_interlaced ? 1U : 0U;
  guest_mode.is_widescreen = mode.is_widescreen ? 1U : 0U;
  guest_mode.is_hi_def = mode.is_hi_def ? 1U : 0U;
  guest_mode.refresh_rate = mode.refresh_rate;
  guest_mode.video_standard = mode.video_standard;
  guest_mode.unknown_0x8a = 0x4AU;
  guest_mode.unknown_0x01 = 1U;
  mem.CopyToGuest(video_mode_ptr, &guest_mode, sizeof(guest_mode));
}

// Xenos CP ring-buffer register dword indices inside [0x7FC80000, 0x7FCA0000).
inline constexpr std::uint32_t reg_cp_rb_base = 0x01C0U;
inline constexpr std::uint32_t reg_cp_rb_cntl = 0x01C1U;
inline constexpr std::uint32_t reg_cp_rb_rptr = 0x01C4U;
inline constexpr std::uint32_t reg_cp_rb_wptr = 0x01C5U;

void EnsureFallbackXenosMmioRegistered(KernelState& ks,
                                       const std::shared_ptr<XboxkrnlState>& state) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    return;
  }

  std::scoped_lock lock(state->video_mutex);
  if (state->fallback_xenos_mmio_registered) {
    return;
  }
  // If a real graphics backend (e.g. Metal4GraphicsSystem) already owns the Xenos MMIO window,
  // leave its callbacks untouched.
  if (mem->mmio_registry().IsMmioAddress(memory::xenos_gpu_mmio_base)) {
    return;
  }

  auto regs = std::make_shared<FallbackXenosMmioRegs>();
  regs->words[reg_cp_rb_base].store(state->ring_buffer_base, std::memory_order_relaxed);
  regs->words[reg_cp_rb_cntl].store(state->ring_buffer_log2_size, std::memory_order_relaxed);

  KernelState* ks_ptr = &ks;
  std::weak_ptr<XboxkrnlState> weak_state = state;
  const bool ok = mem->mmio_registry().RegisterRange(
      memory::xenos_gpu_mmio_base, memory::xenos_gpu_mmio_size,
      [regs, ks_ptr, weak_state](std::uint32_t guest_addr) -> std::uint32_t {
        const std::uint32_t reg_idx = (guest_addr - memory::xenos_gpu_mmio_base) >> 2U;
        if (reg_idx == reg_cp_rb_rptr) {
          if (const auto strong_state = weak_state.lock();
              strong_state && ks_ptr->IsInitialized() && !ks_ptr->IsShuttingDown()) {
            if (gpu::IGraphicsSystem* gs = ks_ptr->graphics_system(); gs != nullptr) {
              return gs->GetReadPointer();
            }
          }
        }
        return (reg_idx < regs->words.size()) ? regs->words[reg_idx].load(std::memory_order_relaxed)
                                              : 0U;
      },
      [regs, ks_ptr, weak_state](std::uint32_t guest_addr, std::uint32_t value) {
        const std::uint32_t reg_idx = (guest_addr - memory::xenos_gpu_mmio_base) >> 2U;
        if (reg_idx < regs->words.size()) {
          regs->words[reg_idx].store(value, std::memory_order_relaxed);
        }
        if (reg_idx == reg_cp_rb_wptr) {
          if (const auto strong_state = weak_state.lock();
              strong_state && ks_ptr->IsInitialized() && !ks_ptr->IsShuttingDown()) {
            if (gpu::IGraphicsSystem* gs = ks_ptr->graphics_system(); gs != nullptr) {
              gs->UpdateWritePointer(value);
            }
          }
        }
      },
      "xenos-gpu-mmio-fallback");
  if (ok) {
    state->fallback_xenos_mmio_regs = std::move(regs);
    state->fallback_xenos_mmio_registered = true;
  }
}

}  // namespace

void UnregisterFallbackXenosMmio(KernelState& ks, const std::shared_ptr<XboxkrnlState>& state) {
  if (!state) {
    return;
  }
  bool should_unregister = false;
  {
    std::scoped_lock lock(state->video_mutex);
    should_unregister = state->fallback_xenos_mmio_registered;
    state->fallback_xenos_mmio_registered = false;
    state->fallback_xenos_mmio_regs.reset();
  }
  if (should_unregister) {
    if (memory::Memory* mem = ks.memory(); mem != nullptr && mem->IsInitialized()) {
      (void)mem->mmio_registry().UnregisterRange(memory::xenos_gpu_mmio_base);
    }
  }
}

void VdInitializeEngines(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t gpu_write_back_ptr = ArgGuestAddr(ctx, 0U);
  const auto state = GetXboxkrnlState(ks);
  std::uint32_t rb_base = 0U;
  std::uint32_t rb_log2_size = 0U;
  {
    std::scoped_lock lock(state->video_mutex);
    rb_base = state->ring_buffer_base;
    rb_log2_size = state->ring_buffer_log2_size;
  }

  EnsureFallbackXenosMmioRegistered(ks, state);

  if (gpu::IGraphicsSystem* gs = ks.graphics_system(); gs != nullptr) {
    if (!gs->InitializeEngines(gpu_write_back_ptr, rb_base, rb_log2_size)) {
      ReturnU32(ctx, 0U);
      return;
    }
  }
  // Xbox 360 VdInitializeEngines returns BOOL TRUE (1) on success.
  ReturnU32(ctx, 1U);
}

void VdShutdownEngines(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  UnregisterFallbackXenosMmio(ks, GetXboxkrnlState(ks));
  if (gpu::IGraphicsSystem* gs = ks.graphics_system(); gs != nullptr) {
    gs->SetInterruptCallback({});
  }
  ReturnU32(ctx, 0U);
}

void VdInitializeRingBuffer(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t rb_base = ArgGuestAddr(ctx, 0U);
  const std::uint32_t rb_log2_size = ArgU32(ctx, 1U);

  const auto state = GetXboxkrnlState(ks);
  {
    std::scoped_lock lock(state->video_mutex);
    state->ring_buffer_base = rb_base;
    state->ring_buffer_log2_size = rb_log2_size;
    if (state->fallback_xenos_mmio_regs) {
      state->fallback_xenos_mmio_regs->words[reg_cp_rb_base].store(rb_base,
                                                                   std::memory_order_relaxed);
      state->fallback_xenos_mmio_regs->words[reg_cp_rb_cntl].store(rb_log2_size,
                                                                   std::memory_order_relaxed);
    }
  }

  EnsureFallbackXenosMmioRegistered(ks, state);

  if (gpu::IGraphicsSystem* gs = ks.graphics_system(); gs != nullptr) {
    (void)gs->InitializeRingBuffer(rb_base, rb_log2_size);
  }
  ReturnU32(ctx, 0U);
}

void VdEnableRingBufferRPtrWriteBack(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t block_size_log2 = ArgU32(ctx, 1U);
  if (gpu::IGraphicsSystem* gs = ks.graphics_system(); gs != nullptr) {
    gs->EnableReadPointerWriteBack(ptr, block_size_log2);
  }
  ReturnU32(ctx, 0U);
}

void VdGetSystemCommandBuffer(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t out_ptr0 = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_ptr1 = ArgGuestAddr(ctx, 1U);

  const auto state = GetXboxkrnlState(ks);
  std::uint32_t cmd_buf = 0U;
  {
    std::scoped_lock lock(state->video_mutex);
    if (state->system_cmd_buffer_ptr == 0U) {
      state->system_cmd_buffer_ptr = ks.AllocateKernelMemory(0x1000U, 0x100U);
    }
    cmd_buf = state->system_cmd_buffer_ptr;
  }

  if (mem != nullptr && mem->IsInitialized()) {
    if (out_ptr0 != 0U) {
      mem->Write<std::uint32_t>(out_ptr0, cmd_buf);
    }
    if (out_ptr1 != 0U) {
      mem->Write<std::uint32_t>(out_ptr1, 0U);
    }
  }
  ReturnU32(ctx, 0U);
}

void VdSetSystemCommandBuffer(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t ptr0 = ArgGuestAddr(ctx, 0U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->video_mutex);
  if (ptr0 != 0U) {
    state->system_cmd_buffer_ptr = ptr0;
  }
  ReturnU32(ctx, 0U);
}

void VdSetSystemCommandBufferGpuIdentifierAddress(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t addr = ArgGuestAddr(ctx, 0U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->video_mutex);
  state->system_cmd_buffer_gpu_id_addr = addr;
  ReturnU32(ctx, 0U);
}

void VdQuerySystemCommandBuffer(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->video_mutex);
  ReturnU32(ctx, state->system_cmd_buffer_ptr);
}

void VdSwap(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t buffer_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t frontbuffer_ptr_ptr = ArgGuestAddr(ctx, 5U);

  std::uint32_t frontbuffer_ptr = buffer_ptr;
  if (frontbuffer_ptr_ptr != 0U && mem != nullptr && mem->IsInitialized()) {
    const auto indirect_fb = mem->Read<std::uint32_t>(frontbuffer_ptr_ptr);
    if (indirect_fb != 0U) {
      frontbuffer_ptr = indirect_fb;
    }
  }

  if (gpu::IGraphicsSystem* gs = ks.graphics_system(); gs != nullptr) {
    const gpu::DisplayMode mode = gs->GetCurrentDisplayMode();
    (void)gs->Swap(frontbuffer_ptr, mode.width, mode.height);
  }
  ks.RefreshKeTimeStampBundle();
  ReturnStatus(ctx, x_status_success);
}

void VdQueryVideoMode(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t video_mode_ptr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || video_mode_ptr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }
  WriteGuestVideoMode(*mem, video_mode_ptr, QueryEffectiveDisplayMode(ks));
  ReturnU32(ctx, 0U);
}

void VdGetCurrentDisplayMode(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  VdQueryVideoMode(ks, ctx);
}

void VdGetCurrentDisplayInformation(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t display_info_ptr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || display_info_ptr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }

  const gpu::DisplayMode mode = QueryEffectiveDisplayMode(ks);
  constexpr std::uint32_t display_info_size = 0x58U;
  mem->ZeroGuest(display_info_ptr, display_info_size);
  // Xbox 360 D3D_DISPLAY_INFO key offsets: frontbuffer width/height at +0x00/+0x02,
  // display width/height at +0x44/+0x46.
  mem->Write<std::uint16_t>(display_info_ptr + 0x00U, static_cast<std::uint16_t>(mode.width));
  mem->Write<std::uint16_t>(display_info_ptr + 0x02U, static_cast<std::uint16_t>(mode.height));
  mem->Write<std::uint32_t>(display_info_ptr + 0x04U, 0U);
  mem->Write<std::uint16_t>(display_info_ptr + 0x44U, static_cast<std::uint16_t>(mode.width));
  mem->Write<std::uint16_t>(display_info_ptr + 0x46U, static_cast<std::uint16_t>(mode.height));
  ReturnU32(ctx, 0U);
}

void VdGetCurrentDisplayGamma(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t arg0_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t arg1_ptr = ArgGuestAddr(ctx, 1U);
  if (mem != nullptr && mem->IsInitialized()) {
    if (arg0_ptr != 0U) {
      mem->Write<std::uint32_t>(arg0_ptr, 2U);
    }
    if (arg1_ptr != 0U) {
      mem->Write<float>(arg1_ptr, 2.2222223F);
    }
  }
  ReturnU32(ctx, 0U);
}

void VdGetDisplayModeOverride(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t width_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t height_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t refresh_ptr = ArgGuestAddr(ctx, 2U);
  const gpu::DisplayMode mode = QueryEffectiveDisplayMode(ks);
  if (mem != nullptr && mem->IsInitialized()) {
    if (width_ptr != 0U) {
      mem->Write<std::uint32_t>(width_ptr, mode.width);
    }
    if (height_ptr != 0U) {
      mem->Write<std::uint32_t>(height_ptr, mode.height);
    }
    if (refresh_ptr != 0U) {
      mem->Write<float>(refresh_ptr, mode.refresh_rate);
    }
  }
  ReturnU32(ctx, 0U);
}

void VdQueryVideoFlags(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const gpu::DisplayMode mode = QueryEffectiveDisplayMode(ks);
  std::uint32_t flags = 0U;
  if (mode.is_widescreen) {
    flags |= 0x00000001U;
  }
  if (mode.is_hi_def) {
    flags |= 0x00000002U;
  }
  if (mode.is_interlaced) {
    flags |= 0x00000004U;
  }
  ReturnU32(ctx, flags);
}

void VdSetDisplayMode(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t mode_flags = ArgU32(ctx, 0U);
  if (gpu::IGraphicsSystem* gs = ks.graphics_system(); gs != nullptr) {
    gpu::DisplayMode mode = gs->GetCurrentDisplayMode();
    if (mode_flags == 0x40000000U) {
      mode.width = 1920U;
      mode.height = 1080U;
      mode.is_hi_def = true;
      mode.is_widescreen = true;
    }
    gs->SetDisplayMode(mode);
  }
  ReturnStatus(ctx, x_status_success);
}

void VdSetDisplayModeOverride(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t width = ArgU32(ctx, 0U);
  const std::uint32_t height = ArgU32(ctx, 1U);
  const std::uint32_t refresh_bits = ArgU32(ctx, 2U);

  if (gpu::IGraphicsSystem* gs = ks.graphics_system(); gs != nullptr) {
    gpu::DisplayMode mode = gs->GetCurrentDisplayMode();
    if (width >= 320U && width <= 3840U) {
      mode.width = width;
    }
    if (height >= 240U && height <= 2160U) {
      mode.height = height;
    }
    if (refresh_bits != 0U) {
      const auto refresh = std::bit_cast<float>(refresh_bits);
      if (refresh >= 24.0F && refresh <= 240.0F) {
        mode.refresh_rate = refresh;
      }
    }
    if (mode.height > 0U) {
      mode.aspect_ratio = static_cast<float>(mode.width) / static_cast<float>(mode.height);
    }
    mode.is_hi_def = (mode.height >= 720U);
    mode.is_widescreen = (mode.aspect_ratio >= 1.5F);
    gs->SetDisplayMode(mode);
  }
  ReturnStatus(ctx, x_status_success);
}

void VdEnableDisableClockGating(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, 0U);
}

void VdSetGraphicsInterruptCallback(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t callback_routine = ArgGuestAddr(ctx, 0U);
  const std::uint32_t user_data = ArgU32(ctx, 1U);

  const auto state = GetXboxkrnlState(ks);
  {
    std::scoped_lock lock(state->video_mutex);
    state->vblank_callback_routine = callback_routine;
    state->vblank_callback_user_data = user_data;
  }

  if (gpu::IGraphicsSystem* gs = ks.graphics_system(); gs != nullptr) {
    if (callback_routine == 0U) {
      gs->SetInterruptCallback({});
    } else {
      KernelState* ks_ptr = &ks;
      std::weak_ptr<XboxkrnlState> weak_state = state;
      gs->SetInterruptCallback([ks_ptr, weak_state = std::move(weak_state), callback_routine,
                                user_data](std::uint32_t source, std::uint32_t /*cpu*/) {
        const auto strong_state = weak_state.lock();
        if (!strong_state || !ks_ptr->IsInitialized() || ks_ptr->IsShuttingDown()) {
          return;
        }
        ks_ptr->RefreshKeTimeStampBundle();
        // Route VBlank / swap interrupt into KernelState's DpcDispatcher -> XHostThread.
        ks_ptr->QueueDpc(callback_routine, source, user_data);
      });
    }
  }
  ReturnU32(ctx, 0U);
}

void VdPersistDisplay(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 1U);
  if (out_ptr != 0U && mem != nullptr && mem->IsInitialized()) {
    mem->Write<std::uint32_t>(out_ptr, 0U);
  }
  ReturnBool(ctx, true);
}

void VdInitializeScaler(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, 0U);
}

void VdInitializeScalerCommandBuffer(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  // On Xbox 360, VdInitializeScalerCommandBuffer takes 9 args; arg 8 (stack0) is cmd_buf_ptr.
  const std::uint32_t cmd_buf_ptr =
      (mem != nullptr && mem->IsInitialized()) ? ArgU32(*mem, ctx, 8U) : ArgU32(ctx, 8U);
  if (cmd_buf_ptr != 0U && mem != nullptr && mem->IsInitialized()) {
    // Emit single PM4 Type-2 NOP packet (0x80000000) so scaler submission is always valid.
    mem->Write<std::uint32_t>(cmd_buf_ptr, 0x80000000U);
  }
  // Returns command buffer word count written (0 = no extra scaler packets required).
  ReturnU32(ctx, 0U);
}

void VdCallGraphicsNotificationRoutines(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, 0U);
}

void VdRegisterGraphicsNotification(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t notif_ptr = ArgGuestAddr(ctx, 0U);
  const bool add = ArgU32(ctx, 1U) != 0U;
  if (notif_ptr != 0U) {
    const auto state = GetXboxkrnlState(ks);
    std::scoped_lock lock(state->video_mutex);
    if (add) {
      if (std::ranges::find(state->graphics_notifications, notif_ptr) ==
          state->graphics_notifications.end()) {
        state->graphics_notifications.push_back(notif_ptr);
      }
    } else {
      std::erase(state->graphics_notifications, notif_ptr);
    }
  }
  ReturnU32(ctx, 0U);
}

void VdBlockUntilGUIIdle(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, 0U);
}

void VdIsHSIOTrainingSucceeded(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnBool(ctx, true);
}

void VdGetGraphicsAsicID(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  // Standard Xenos R500 ASIC revision identifier.
  ReturnU32(ctx, 0x00020000U);
}

void VdRetrainEDRAM(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnStatus(ctx, x_status_success);
}

void VdRetrainEDRAMWorker(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnStatus(ctx, x_status_success);
}

void VdSet3dVideoFormat(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnStatus(ctx, x_status_success);
}

}  // namespace xello::kernel::xboxkrnl
