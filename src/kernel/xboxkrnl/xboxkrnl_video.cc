// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/logging.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/gpu/common/pm4.h"
#include "xello/gpu/common/registers.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xthread.h"
#include "xello/memory/memory.h"
#include "xello/memory/mmio.h"

#include "xboxkrnl_internal.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace xello::kernel::xboxkrnl {

namespace {

// Strict subsystem boundary: xboxkrnl_video.cc interacts with the GPU exclusively via
// xello::gpu::IGraphicsSystem and pure C++ xello::gpu::common types (zero Metal / QuartzCore).

inline constexpr std::uint32_t max_ring_buffer_log2_size = 24U;
// Retail Xbox 360 d3d9.lib reserves 64 dwords (256 B) for VdSwap in the primary command buffer.
inline constexpr std::uint32_t retail_vd_swap_slot_dwords = 64U;

[[nodiscard]] bool IsGuestRangeAccessible(const memory::Memory& mem, std::uint32_t guest_addr,
                                          std::size_t byte_size, bool require_write) noexcept {
  if (!mem.IsInitialized() || guest_addr == 0U || byte_size == 0U) {
    return false;
  }
  const std::uint64_t end =
      static_cast<std::uint64_t>(guest_addr) + static_cast<std::uint64_t>(byte_size);
  if (end > 0x100000000ULL) {
    return false;
  }
  constexpr std::uint64_t page_size = memory::guest_page_size_4k;
  constexpr std::uint64_t page_mask = ~(page_size - 1ULL);
  const std::uint64_t first_page = static_cast<std::uint64_t>(guest_addr) & page_mask;
  const std::uint64_t last_page = (end - 1ULL) & page_mask;
  const auto& spt = mem.shadow_page_table();
  for (std::uint64_t page = first_page; page <= last_page; page += page_size) {
    const auto page_va = static_cast<std::uint32_t>(page);
    const auto entry = spt.LoadAddress(page_va);
    if (memory::Memory::IsPhysicalMirrorAddress(page_va)) {
      // Physical mirrors (0xA0000000..0xFFFFFFFF) are always backed by permanently-RW 512 MiB
      // physical RAM unless explicitly protected read-only / no-access in the shadow page table.
      if (entry.IsAllocated()) {
        if (!entry.IsReadable() || (require_write && !entry.IsWritable())) {
          return false;
        }
      }
      continue;
    }
    if (!entry.IsAllocated() || !entry.IsReadable() || (require_write && !entry.IsWritable())) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool NormalizeToPhysical(std::uint32_t guest_or_phys,
                                       std::uint32_t* out_phys) noexcept {
  if (out_phys == nullptr) {
    return false;
  }
  if (memory::Memory::IsPhysicalMirrorAddress(guest_or_phys)) {
    *out_phys = memory::Memory::PhysicalMirrorToPhysical(guest_or_phys);
    return true;
  }
  if (guest_or_phys < static_cast<std::uint32_t>(memory::physical_ram_size)) {
    *out_phys = guest_or_phys;
    return true;
  }
  return false;
}

[[nodiscard]] constexpr bool IsPlausibleSwapDimension(std::uint32_t dim) noexcept {
  return dim >= 16U && dim <= 4096U;
}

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
  const auto state = GetXboxkrnlState(ks);
  {
    std::scoped_lock lock(state->video_mutex);
    state->ring_buffer_active = false;
    state->ring_buffer_phys_base = 0U;
    state->ring_buffer_size_bytes = 0U;
    state->vblank_callback_routine = 0U;
    state->vblank_callback_user_data = 0U;
  }
  UnregisterFallbackXenosMmio(ks, state);
  if (gpu::IGraphicsSystem* gs = ks.graphics_system(); gs != nullptr) {
    gs->SetInterruptCallback({});
  }
  ReturnU32(ctx, 0U);
}

void VdInitializeRingBuffer(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t rb_base = ArgGuestAddr(ctx, 0U);
  const std::uint32_t rb_log2_size = ArgU32(ctx, 1U);

  std::uint32_t phys_base = 0U;
  const bool valid_phys = NormalizeToPhysical(rb_base, &phys_base);
  const bool valid_size = (rb_log2_size > 0U && rb_log2_size <= max_ring_buffer_log2_size);
  const std::uint64_t rb_size_bytes = valid_size ? (1ULL << (rb_log2_size + 3U)) : 0ULL;
  const bool fits_ram = valid_phys && valid_size &&
                        (static_cast<std::uint64_t>(phys_base) + rb_size_bytes <=
                         static_cast<std::uint64_t>(memory::physical_ram_size));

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

  bool gs_ok = true;
  if (gpu::IGraphicsSystem* gs = ks.graphics_system(); gs != nullptr) {
    gs_ok = gs->InitializeRingBuffer(rb_base, rb_log2_size);
  }

  {
    std::scoped_lock lock(state->video_mutex);
    state->ring_buffer_active = fits_ram && gs_ok;
    state->ring_buffer_phys_base = fits_ram ? phys_base : 0U;
    state->ring_buffer_size_bytes = fits_ram ? rb_size_bytes : 0ULL;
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
      // Xbox 360 VdGetSystemCommandBuffer populates a 0x94-byte system command/scaler block at p0.
      // Zero the full 0x94-byte struct before writing the header pointer so retail d3d9.lib does
      // not interpret uninitialized stack garbage at +0x08/+0x1C/+0x20..+0x90 as an active system
      // overlay scaler override (which causes an infinite filter-tap convergence loop).
      constexpr std::uint32_t system_cmd_block_size = 0x94U;
      if (IsGuestRangeAccessible(*mem, out_ptr0, system_cmd_block_size, /*require_write=*/true)) {
        mem->ZeroGuest(out_ptr0, system_cmd_block_size);
      }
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
  const bool mem_ready = (mem != nullptr && mem->IsInitialized());

  const std::uint32_t buffer_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t fetch_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t unk2_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t unk3_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t frontbuffer_ptr_ptr = ArgGuestAddr(ctx, 5U);
  const std::uint32_t arg6_ptr = ArgGuestAddr(ctx, 6U);
  const std::uint32_t arg7_ptr = ArgGuestAddr(ctx, 7U);

  const gpu::DisplayMode display_mode = QueryEffectiveDisplayMode(ks);
  gpu::SwapSurfaceInfo surface{};
  surface.width = display_mode.width;
  surface.height = display_mode.height;

  // Retail Xbox 360 d3d9.lib ABI (verified live across retail XGD2/XGD3 titles):
  //   r3  (arg 0): buffer_ptr            (64-dword writable primary command-buffer slot)
  //   r4  (arg 1): fetch_ptr             (6-dword big-endian SQ_TEX frontbuffer fetch constant)
  //   r5  (arg 2): unk2                  (system command buffer / device GPU pointer)
  //   r6  (arg 3): unk3                  (swap filter/gamma parameter pointer)
  //   r7  (arg 4): unk4                  (flags / reserved, 0)
  //   r8  (arg 5): frontbuffer_ptr_ptr   (uint32_t* guest frontbuffer address)
  //   r9  (arg 6): texture_format_ptr    (uint32_t* TextureFormat enum; legacy synthetic width_ptr)
  //   r10 (arg 7): color_space_ptr       (uint32_t* color space; legacy synthetic height_ptr)
  //   s8  (arg 8): width_ptr             (uint32_t* display width in pixels)
  //   s9  (arg 9): height_ptr            (uint32_t* display height in pixels)
  bool has_fetch_dims = false;
  if (mem_ready && fetch_ptr != 0U &&
      IsGuestRangeAccessible(*mem, fetch_ptr, gpu::swap_fetch_constant_words * 4U,
                             /*require_write=*/false)) {
    gpu::TextureFetchConstant tex_fetch{};
    bool any_nonzero = false;
    for (std::uint32_t i = 0U; i < gpu::swap_fetch_constant_words; ++i) {
      tex_fetch.words[i] = mem->Read<std::uint32_t>(fetch_ptr + (i * 4U));
      any_nonzero = any_nonzero || (tex_fetch.words[i] != 0U);
    }
    if (any_nonzero) {
      surface.fetch_words = tex_fetch.words;
      surface.has_fetch = true;

      const std::uint32_t fetch_base = tex_fetch.base_address();
      if (fetch_base != 0U) {
        surface.frontbuffer_ptr = fetch_base;
      }
      const std::uint32_t fetch_w = tex_fetch.width_2d();
      const std::uint32_t fetch_h = tex_fetch.height_2d();
      if (IsPlausibleSwapDimension(fetch_w) && IsPlausibleSwapDimension(fetch_h)) {
        surface.width = fetch_w;
        surface.height = fetch_h;
        has_fetch_dims = true;
      }
    }
  }

  if (mem_ready && frontbuffer_ptr_ptr != 0U &&
      IsGuestRangeAccessible(*mem, frontbuffer_ptr_ptr, sizeof(std::uint32_t),
                             /*require_write=*/false)) {
    const auto indirect_fb = mem->Read<std::uint32_t>(frontbuffer_ptr_ptr);
    if (indirect_fb != 0U) {
      if (surface.frontbuffer_ptr == 0U) {
        surface.frontbuffer_ptr = indirect_fb;
      }
      if (surface.has_fetch && (surface.fetch_words[1] & 0xFFFFF000U) == 0U) {
        surface.fetch_words[1] =
            (surface.fetch_words[1] & 0x00000FFFU) | (indirect_fb & 0xFFFFF000U);
      }
    }
  }

  if (mem_ready && surface.has_fetch && (surface.fetch_words[1] & 0x3FU) == 0U && arg6_ptr != 0U &&
      IsGuestRangeAccessible(*mem, arg6_ptr, sizeof(std::uint32_t), /*require_write=*/false)) {
    const auto fmt = mem->Read<std::uint32_t>(arg6_ptr);
    if (fmt > 0U && fmt < 64U) {
      surface.fetch_words[1] = (surface.fetch_words[1] & ~0x3FU) | fmt;
    }
  }

  if (mem_ready && !has_fetch_dims) {
    // Prefer authentic retail stack args 8..9 (width_ptr, height_ptr) BEFORE legacy synthetic
    // args 6..7 so retail texture_format_ptr / color_space_ptr are never mistaken for dimensions.
    const auto try_read_dims = [&](std::uint32_t w_ptr, std::uint32_t h_ptr) -> bool {
      if (w_ptr == 0U || h_ptr == 0U ||
          !IsGuestRangeAccessible(*mem, w_ptr, sizeof(std::uint32_t), false) ||
          !IsGuestRangeAccessible(*mem, h_ptr, sizeof(std::uint32_t), false)) {
        return false;
      }
      const auto w = mem->Read<std::uint32_t>(w_ptr);
      const auto h = mem->Read<std::uint32_t>(h_ptr);
      if (IsPlausibleSwapDimension(w) && IsPlausibleSwapDimension(h)) {
        surface.width = w;
        surface.height = h;
        return true;
      }
      return false;
    };
    const std::uint32_t arg8_ptr = ArgU32(*mem, ctx, 8U);
    const std::uint32_t arg9_ptr = ArgU32(*mem, ctx, 9U);
    if (!try_read_dims(arg8_ptr, arg9_ptr)) {
      (void)try_read_dims(arg6_ptr, arg7_ptr);
    }
  }

  const auto state = GetXboxkrnlState(ks);
  bool rb_active = false;
  std::uint32_t rb_phys_base = 0U;
  std::uint64_t rb_size_bytes = 0U;
  {
    std::scoped_lock lock(state->video_mutex);
    rb_active = state->ring_buffer_active;
    rb_phys_base = state->ring_buffer_phys_base;
    rb_size_bytes = state->ring_buffer_size_bytes;
  }

  bool in_ring_buffer = false;
  std::uint32_t buf_phys = 0U;
  if (rb_active && buffer_ptr != 0U) {
    if (NormalizeToPhysical(buffer_ptr, &buf_phys)) {
      in_ring_buffer = (buf_phys >= rb_phys_base) &&
                       (static_cast<std::uint64_t>(buf_phys) +
                            static_cast<std::uint64_t>(gpu::pm4_xe_swap_packet_dwords) * 4ULL <=
                        static_cast<std::uint64_t>(rb_phys_base) + rb_size_bytes);
    }
  }

  // Authentic Xbox 360 command-stream path: when a ring buffer is active and the caller passes a
  // writable command-buffer slot (either inside the ring buffer itself or a primary command buffer
  // accompanied by a fetch constant / frontbuffer / system cmd args), write the big-endian
  // PM4_XE_SWAP + PM4_NOP packet sequence into `buffer_ptr` so CommandProcessor executes all
  // preceding draws and eDRAM resolves strictly in order before presenting.
  const bool has_cmd_stream_context = in_ring_buffer || surface.has_fetch ||
                                      frontbuffer_ptr_ptr != 0U || unk2_ptr != 0U || unk3_ptr != 0U;
  const bool inject_pm4 =
      rb_active && mem_ready && buffer_ptr != 0U && (buffer_ptr & 3U) == 0U &&
      has_cmd_stream_context &&
      IsGuestRangeAccessible(*mem, buffer_ptr, gpu::pm4_xe_swap_packet_dwords * 4U,
                             /*require_write=*/true);

  if (inject_pm4) {
    const auto packet = gpu::Pm4MakeXeSwapPacket(surface.frontbuffer_ptr, surface.width,
                                                 surface.height, surface.fetch_words);
    for (std::uint32_t i = 0U; i < gpu::pm4_xe_swap_packet_dwords; ++i) {
      mem->Write<std::uint32_t>(buffer_ptr + (i * 4U), packet[i]);
    }

    // Retail d3d9.lib always reserves a full 64-dword (256 B) VdSwap slot in its command buffer
    // ring and does NOT re-zero the slot when the command buffer wraps and reuses prior-frame IB
    // memory. Real Xbox 360 VdSwap overwrites all 64 dwords, so unconditionally NOP-fill the
    // trailing 48 dwords (+0x40..+0xFC) to prevent stale prior-frame packets from desynchronizing
    // the CommandProcessor before the post-swap fence packets at +0x100.
    constexpr std::uint32_t tail_offset_bytes = gpu::pm4_xe_swap_packet_dwords * 4U;
    constexpr std::uint32_t tail_dwords =
        retail_vd_swap_slot_dwords - gpu::pm4_xe_swap_packet_dwords;
    constexpr std::uint32_t tail_bytes = tail_dwords * 4U;
    const bool tail_fits_ring =
        !in_ring_buffer || (static_cast<std::uint64_t>(buf_phys) +
                                static_cast<std::uint64_t>(retail_vd_swap_slot_dwords) * 4ULL <=
                            static_cast<std::uint64_t>(rb_phys_base) + rb_size_bytes);
    if (tail_fits_ring && IsGuestRangeAccessible(*mem, buffer_ptr + tail_offset_bytes, tail_bytes,
                                                 /*require_write=*/true)) {
      for (std::uint32_t i = 0U; i < tail_dwords; ++i) {
        mem->Write<std::uint32_t>(buffer_ptr + tail_offset_bytes + (i * 4U),
                                  gpu::pm4_type2_nop_word);
      }
    }

    // Backends with an active CommandProcessor (e.g. Metal4) execute PM4_XE_SWAP asynchronously
    // in exact command-stream order via OnSwapSurface — never call synchronous gs->SwapSurface()
    // here (which would run out-of-order and risk deadlocking CPU vs GPU PM4_WAIT_REG_MEM).
    // Headless NullGraphicsSystem has no CommandProcessor, so record the swap directly there.
    if (gpu::IGraphicsSystem* gs = ks.graphics_system();
        gs != nullptr && gs->BackendName() == "null") {
      (void)gs->SwapSurface(surface);
    }
  } else {
    // Legacy/synthetic direct-swap fallback (buffer_ptr == 0, uninitialized ring buffer, or
    // synthetic tests passing a raw guest RGBA8 framebuffer address in arg 0).
    if (surface.frontbuffer_ptr == 0U && buffer_ptr != 0U) {
      surface.frontbuffer_ptr = buffer_ptr;
    }
    if (gpu::IGraphicsSystem* gs = ks.graphics_system(); gs != nullptr) {
      (void)gs->SwapSurface(surface);
    }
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
  // Xbox 360 VdGetCurrentDisplayInformation (0x58-byte display info struct):
  //   +0x00 / +0x02 (uint16): frontbuffer width / height
  //   +0x44 / +0x46 (uint16): display window X / Y origin (0, 0)
  //   +0x48 / +0x4A (uint16): display window width / height (read by retail d3d9.lib scaler setup)
  //   +0x56         (uint16): active display horizontal width (read alongside +0x48/+0x4A)
  mem->Write<std::uint16_t>(display_info_ptr + 0x00U, static_cast<std::uint16_t>(mode.width));
  mem->Write<std::uint16_t>(display_info_ptr + 0x02U, static_cast<std::uint16_t>(mode.height));
  mem->Write<std::uint32_t>(display_info_ptr + 0x04U, 0U);
  mem->Write<std::uint16_t>(display_info_ptr + 0x48U, static_cast<std::uint16_t>(mode.width));
  mem->Write<std::uint16_t>(display_info_ptr + 0x4AU, static_cast<std::uint16_t>(mode.height));
  mem->Write<std::uint16_t>(display_info_ptr + 0x56U, static_cast<std::uint16_t>(mode.width));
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
  // Xbox 360 VdSetDisplayMode(flags): retail d3d9.lib passes 0x40000000 (default HD mode) during
  // presentation setup to commit/maintain the console's active display mode (720p by default), NOT
  // to override the display resolution to 1920x1080. Only VdSetDisplayModeOverride changes WxH.
  const std::uint32_t mode_flags = ArgU32(ctx, 0U);
  if (gpu::IGraphicsSystem* gs = ks.graphics_system(); gs != nullptr) {
    gpu::DisplayMode mode = gs->GetCurrentDisplayMode();
    if ((mode_flags & 0x00000002U) != 0U) {
      // Bit 1 marks SD/480p-576p presentation hint; preserve existing dimensions.
      mode.is_hi_def = (mode.height >= 720U);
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
                                user_data](std::uint32_t source, std::uint32_t cpu) {
        const auto strong_state = weak_state.lock();
        if (!strong_state || !ks_ptr->IsInitialized() || ks_ptr->IsShuttingDown()) {
          return;
        }
        ks_ptr->RefreshKeTimeStampBundle();
        // Route VBlank / PM4_INTERRUPT into KernelState's DpcDispatcher -> XHostThread.
        // For PM4_INTERRUPT (source == 1), `cpu` carries the 6-bit Xenon hardware-thread mask
        // from the packet payload; dispatch once per set bit with authentic KPCR->current_cpu
        // (0..5) so d3d9.lib clears `SCRATCH_REG0 &= ~(1 << KPCR->current_cpu)` immediately.
        if (source == gpu::swap_interrupt_source) {
          const std::uint32_t cpu_mask = cpu & 0x3FU;
          if (cpu_mask != 0U) {
            for (std::uint32_t hw = 0U; hw < max_hardware_threads; ++hw) {
              if ((cpu_mask & (1U << hw)) != 0U) {
                ks_ptr->QueueDpcOnCpu(hw, callback_routine, source, user_data);
              }
            }
          } else {
            ks_ptr->QueueDpcOnCpu(0U, callback_routine, source, user_data);
          }
          return;
        }
        const std::uint32_t target_cpu = (cpu < max_hardware_threads) ? cpu : 0U;
        ks_ptr->QueueDpcOnCpu(target_cpu, callback_routine, source, user_data);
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
  if (cmd_buf_ptr != 0U && mem != nullptr && mem->IsInitialized() &&
      IsGuestRangeAccessible(*mem, cmd_buf_ptr, sizeof(std::uint32_t), /*require_write=*/true)) {
    // Emit single PM4 Type-2 NOP packet (0x80000000) so scaler submission is always valid.
    mem->Write<std::uint32_t>(cmd_buf_ptr, gpu::pm4_type2_nop_word);
  }
  // Returns command buffer word count written (0 = no extra scaler packets required).
  ReturnU32(ctx, 0U);
}

void VdCallGraphicsNotificationRoutines(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t reason = ArgU32(ctx, 0U);
  const std::uint32_t args_ptr = ArgGuestAddr(ctx, 1U);

  std::vector<std::uint32_t> callbacks;
  {
    const auto state = GetXboxkrnlState(ks);
    std::scoped_lock lock(state->video_mutex);
    callbacks = state->graphics_notifications;
  }

  memory::Memory* mem = ks.memory();
  XThread* cur_thread = XThread::GetCurrentThread();
  if (mem != nullptr && mem->IsInitialized() && cur_thread != nullptr && !callbacks.empty()) {
    for (const std::uint32_t cb_addr : callbacks) {
      if (cb_addr != 0U && (cb_addr & 3U) == 0U &&
          IsGuestRangeAccessible(*mem, cb_addr, sizeof(std::uint32_t), /*require_write=*/false)) {
        (void)cur_thread->ExecuteGuestCallback(cb_addr, reason, args_ptr);
      }
    }
  }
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
