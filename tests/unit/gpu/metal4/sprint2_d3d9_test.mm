// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/bit_ops.h"
#include "xello/base/cvar.h"
#include "xello/base/endian.h"
#include "xello/gpu/common/command_processor.h"
#include "xello/gpu/common/edram_math.h"
#include "xello/gpu/common/pm4.h"
#include "xello/gpu/common/registers.h"
#include "xello/gpu/common/texture_tiling.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/gpu/metal4/pipeline_cache.h"
#include "xello/gpu/ucode/msl4_emitter.h"
#include "xello/gpu/ucode/ucode.h"
#include "xello/memory/memory.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <span>
#include <string_view>
#include <vector>

namespace xello::gpu::metal4 {
namespace {

bool RequireLiveMetal4Device() {
  const auto caps = ProbeMetal4Capabilities();
  if (!caps.has_device) {
    const char* req = std::getenv("XELLO_REQUIRE_GPU");
    if (req != nullptr && std::string_view(req) == "1") {
      FAIL("XELLO_REQUIRE_GPU=1 set, but MTLCreateSystemDefaultDevice() returned nil.");
    }
    return false;
  }
  REQUIRE(caps.supports_apple9);
  REQUIRE(caps.supports_metal4);
  return true;
}

class Sprint2UcodeBuilder {
 public:
  std::uint32_t AddCf(const ucode::ControlFlowInstruction& cf) {
    const auto idx = static_cast<std::uint32_t>(cfs_.size());
    cfs_.push_back(cf);
    return idx;
  }

  std::uint32_t AddAlu(const ucode::AluInstruction& alu) {
    const auto idx = static_cast<std::uint32_t>(body_.size());
    body_.push_back(ucode::EncodeAlu(alu));
    return idx;
  }

  std::uint32_t AddVFetch(const ucode::VertexFetchInstruction& vf) {
    const auto idx = static_cast<std::uint32_t>(body_.size());
    body_.push_back(ucode::EncodeVertexFetch(vf));
    return idx;
  }

  [[nodiscard]] std::vector<std::uint32_t> Build() const {
    std::vector<ucode::ControlFlowInstruction> padded = cfs_;
    if ((padded.size() % 2U) != 0U) {
      padded.push_back(ucode::ControlFlowInstruction{.opcode = ucode::ControlFlowOpcode::kNop});
    }
    const auto cf_slots = static_cast<std::uint32_t>(padded.size() / 2U);
    for (auto& cf : padded) {
      if (ucode::IsControlFlowExec(cf.opcode)) {
        cf.address += cf_slots;
      }
    }

    std::vector<std::uint32_t> out;
    out.reserve((cf_slots + body_.size()) * 3U);
    for (std::size_t i = 0U; i < padded.size(); i += 2U) {
      const ucode::RawInstructionSlot pair = ucode::PackControlFlowPair(
          ucode::EncodeControlFlow(padded[i]), ucode::EncodeControlFlow(padded[i + 1U]));
      out.push_back(pair.dword_0);
      out.push_back(pair.dword_1);
      out.push_back(pair.dword_2);
    }
    for (const auto& slot : body_) {
      out.push_back(slot.dword_0);
      out.push_back(slot.dword_1);
      out.push_back(slot.dword_2);
    }
    return out;
  }

 private:
  std::vector<ucode::ControlFlowInstruction> cfs_;
  std::vector<ucode::RawInstructionSlot> body_;
};

// Standard Xenos VS: pulls float4 pos @ offset 0 and float4 color @ offset 4 (stride 8 dwords)
// from a configurable vertex fetch slot (`fetch_slot = const_index * 3 + const_index_sel`).
[[nodiscard]] std::vector<std::uint32_t> BuildPosColorVsUcode(std::uint8_t fetch_slot = 0U,
                                                              std::uint8_t stride_dwords = 8U,
                                                              std::int32_t color_offset = 4) {
  Sprint2UcodeBuilder b;
  const std::uint8_t c_idx = fetch_slot / 3U;
  const std::uint8_t c_sel = fetch_slot % 3U;
  const std::uint32_t f0 = b.AddVFetch(ucode::VertexFetchInstruction{
      .opcode = ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 1U,
      .dst_swiz = 0x688U,
      .const_index = c_idx,
      .const_index_sel = c_sel,
      .format = ucode::VertexFormat::k32_32_32_32Float,
      .is_mini_fetch = false,
      .stride = stride_dwords,
      .offset = 0,
  });
  (void)b.AddVFetch(ucode::VertexFetchInstruction{
      .opcode = ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 2U,
      .dst_swiz = 0x688U,
      .const_index = c_idx,
      .const_index_sel = c_sel,
      .format = ucode::VertexFormat::k32_32_32_32Float,
      .is_mini_fetch = true,
      .stride = stride_dwords,
      .offset = color_offset,
  });
  const std::uint32_t pos_alu = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 62U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
  });
  const std::uint32_t col_alu = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {2U, 2U, 0U},
  });

  (void)b.AddCf(
      {.opcode = ucode::ControlFlowOpcode::kExec, .address = f0, .count = 2U, .serialize = 0x5U});
  (void)b.AddCf({.opcode = ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = ucode::AllocType::kPosition,
                 .alloc_size = 0U});
  (void)b.AddCf({.opcode = ucode::ControlFlowOpcode::kExec, .address = pos_alu, .count = 1U});
  (void)b.AddCf({.opcode = ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = ucode::AllocType::kInterpolators,
                 .alloc_size = 0U});
  (void)b.AddCf({.opcode = ucode::ControlFlowOpcode::kExecEnd, .address = col_alu, .count = 1U});
  return b.Build();
}

// Pass-through Xenos PS: exports r0 (interpolator 0) -> oC0.
[[nodiscard]] std::vector<std::uint32_t> BuildPassThroughPsUcode() {
  Sprint2UcodeBuilder b;
  const std::uint32_t alu = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 0U, 0U},
  });
  (void)b.AddCf({.opcode = ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = ucode::AllocType::kInterpolators,
                 .alloc_size = 0U});
  (void)b.AddCf({.opcode = ucode::ControlFlowOpcode::kExecEnd, .address = alu, .count = 1U});
  return b.Build();
}

[[nodiscard]] constexpr std::uint8_t Swiz4(ucode::SwizzleChannel c0, ucode::SwizzleChannel c1,
                                           ucode::SwizzleChannel c2,
                                           ucode::SwizzleChannel c3) noexcept {
  return ucode::EncodeAluSwizzle(std::array<ucode::SwizzleChannel, 4U>{c0, c1, c2, c3});
}

// Param-gen PS for VPOS + VFACE verification:
//   r[1] = param_gen register: (is_front ? abs(vpos.x) : -abs(vpos.x), vpos.y, pt.x, pt.y)
//   c0   = float4(1/64, 1/64, 0, 1)
//   oC0  = float4(abs(r1.x)/64, abs(r1.y)/64, (r1.x > 0) ? 1 : 0, 1)
[[nodiscard]] std::vector<std::uint32_t> BuildVposVfacePsUcode() {
  using S = ucode::SwizzleChannel;
  Sprint2UcodeBuilder b;
  const std::uint32_t a0 = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMul,
      .vector_dest = 2U,
      .vector_write_mask = 0x3U,
      .export_data = false,
      .src_reg = {1U, 0U, 0U},
      .src_is_const = {false, true, false},
      .src_abs = {true, false, false},
  });
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kSgt,
      .vector_dest = 2U,
      .vector_write_mask = 0x4U,
      .export_data = false,
      .src_reg = {1U, 0U, 0U},
      .src_is_const = {false, true, false},
      .src_swiz = {Swiz4(S::kX, S::kX, S::kX, S::kX), Swiz4(S::kZ, S::kZ, S::kZ, S::kZ), 0U},
  });
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 2U,
      .vector_write_mask = 0x8U,
      .export_data = false,
      .src_reg = {0U, 0U, 0U},
      .src_is_const = {true, true, false},
      .src_swiz = {Swiz4(S::kW, S::kW, S::kW, S::kW), Swiz4(S::kW, S::kW, S::kW, S::kW), 0U},
  });
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {2U, 2U, 0U},
  });
  (void)b.AddCf({.opcode = ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = ucode::AllocType::kInterpolators,
                 .alloc_size = 0U});
  (void)b.AddCf({.opcode = ucode::ControlFlowOpcode::kExecEnd, .address = a0, .count = 4U});
  return b.Build();
}

// Param-gen PS for Point Sprite UV verification:
//   r[1].zw = point_coord.xy in [0, 1]
//   c0      = float4(0, 0, 1, 1)
//   oC0     = float4(r1.z, r1.w, 1.0, 1.0)
[[nodiscard]] std::vector<std::uint32_t> BuildPointCoordPsUcode() {
  using S = ucode::SwizzleChannel;
  Sprint2UcodeBuilder b;
  const std::uint32_t a0 = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 2U,
      .vector_write_mask = 0x3U,
      .export_data = false,
      .src_reg = {1U, 1U, 0U},
      .src_swiz = {Swiz4(S::kZ, S::kW, S::kZ, S::kW), Swiz4(S::kZ, S::kW, S::kZ, S::kW), 0U},
  });
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 2U,
      .vector_write_mask = 0xCU,
      .export_data = false,
      .src_reg = {0U, 0U, 0U},
      .src_is_const = {true, true, false},
      .src_swiz = {Swiz4(S::kZ, S::kZ, S::kZ, S::kZ), Swiz4(S::kZ, S::kZ, S::kZ, S::kZ), 0U},
  });
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {2U, 2U, 0U},
  });
  (void)b.AddCf({.opcode = ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = ucode::AllocType::kInterpolators,
                 .alloc_size = 0U});
  (void)b.AddCf({.opcode = ucode::ControlFlowOpcode::kExecEnd, .address = a0, .count = 3U});
  return b.Build();
}

struct VertexPosColor {
  float x, y, z, w;
  float r, g, b, a;
};

void WriteBeVertices(xello::memory::Memory& memory, std::uint32_t phys_addr,
                     std::span<const VertexPosColor> verts) {
  auto* dst = memory.TranslatePhysical(phys_addr);
  std::size_t off = 0U;
  for (const auto& v : verts) {
    const std::array<float, 8U> f = {v.x, v.y, v.z, v.w, v.r, v.g, v.b, v.a};
    for (const float val : f) {
      xello::base::StoreBigEndian<std::uint32_t>(dst + off, std::bit_cast<std::uint32_t>(val));
      off += 4U;
    }
  }
}

void ConfigureVfc(RegisterFile& regs, std::uint32_t slot, std::uint32_t phys_addr,
                  std::uint32_t size_dwords, Endian endian = Endian::k8in32) {
  VertexFetchConstant vfc{};
  vfc.words[0] = (phys_addr & 0xFFFFFFFCU) | 0x3U;  // type = 3 (vertex fetch)
  vfc.words[1] = (static_cast<std::uint32_t>(endian) & 0x3U) | ((size_dwords & 0x3FFFFFFU) << 2U);
  regs.SetVertexFetchConstant(slot, vfc);
}

void WriteFloatReg(RegisterFile& regs, Register reg, float val) {
  regs.Write(reg, std::bit_cast<std::uint32_t>(val));
}

void ConfigureStandardRt(RegisterFile& regs, std::uint32_t w,
                         ColorRenderTargetFormat fmt = ColorRenderTargetFormat::k_8_8_8_8,
                         MsaaSamples msaa = MsaaSamples::k1X, bool pix_center_gl = true) {
  PaSuVtxCntl vtx_cntl{};
  vtx_cntl.set_pix_center(pix_center_gl);
  regs.Write(Register::kPaSuVtxCntl, vtx_cntl.raw);

  RbModeControl mc{};
  mc.set_edram_mode(EdramMode::kColorDepth);
  regs.Write(Register::kRbModeControl, mc.raw);

  RbSurfaceInfo si{};
  si.set_surface_pitch(w);
  si.set_msaa_samples(msaa);
  regs.Write(Register::kRbSurfaceInfo, si.raw);

  RbColorInfo ci{};
  ci.set_color_base(0U);
  ci.set_color_format(fmt);
  regs.Write(Register::kRbColorInfo, ci.raw);

  RbDepthInfo di{};
  di.set_depth_base(1024U);
  di.set_depth_format(DepthRenderTargetFormat::kD24S8);
  regs.Write(Register::kRbDepthInfo, di.raw);
}

[[nodiscard]] std::array<std::uint8_t, 4U> SamplePixel(std::span<const std::uint8_t> rgba,
                                                       std::uint32_t width, std::uint32_t x,
                                                       std::uint32_t y) {
  const std::size_t off = (static_cast<std::size_t>(y) * width + x) * 4U;
  return {rgba[off + 0U], rgba[off + 1U], rgba[off + 2U], rgba[off + 3U]};
}

[[nodiscard]] TextureFetchConstant Make2DTextureFetch(
    std::uint32_t phys_addr, std::uint32_t width, std::uint32_t height, TextureFormat fmt,
    Endian endian, bool tiled, std::array<std::uint8_t, 4U> swiz = {0, 1, 2, 3}) {
  const auto pitch_px = static_cast<std::uint32_t>(xello::base::AlignUp(width, 32U));
  TextureFetchConstant tfc{};
  tfc.words[0] = 2U | ((tiled ? 1U : 0U) << 31U) | (((pitch_px / 32U) & 0x1FFU) << 22U);
  tfc.words[1] = (static_cast<std::uint32_t>(fmt) & 0x3FU) |
                 ((static_cast<std::uint32_t>(endian) & 0x3U) << 6U) | (phys_addr & 0xFFFFF000U);
  tfc.words[2] = ((width - 1U) & 0x1FFFU) | (((height - 1U) & 0x1FFFU) << 13U);
  // TextureFetchConstant::swizzle() lives in SQ_TEX_3 bits [12:1] (3 bits per RGBA lane).
  const std::uint32_t swiz12 = ((static_cast<std::uint32_t>(swiz[0]) & 0x7U) << 0U) |
                               ((static_cast<std::uint32_t>(swiz[1]) & 0x7U) << 3U) |
                               ((static_cast<std::uint32_t>(swiz[2]) & 0x7U) << 6U) |
                               ((static_cast<std::uint32_t>(swiz[3]) & 0x7U) << 9U);
  tfc.words[3] = PackTextureFetchSwizzle(swiz12);
  tfc.words[4] = 0U;
  tfc.words[5] = static_cast<std::uint32_t>(TextureDimension::k2D) << 9U;
  return tfc;
}

[[nodiscard]] std::uint16_t Float32ToHalfBits(float v) noexcept {
  const auto h = static_cast<__fp16>(v);
  std::uint16_t bits = 0U;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

}  // namespace

// =============================================================================
// D3D9-GAP-01: VdSwap Frontbuffer -> MetalFxPresenter -> CAMetalLayer + Readback
// =============================================================================

TEST_CASE("Sprint 2 D3D9-GAP-01: Live VdSwap frontbuffer untile, MetalFxPresenter, CAMetalLayer "
          "& universal readback",
          "[gpu][metal4][sprint2][d3d9]") {
  if (!RequireLiveMetal4Device()) {
    return;
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  constexpr std::uint32_t k_w = 64U;
  constexpr std::uint32_t k_h = 64U;

  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_readback_capture = true;
  cfg.enable_mesh_pipelines = true;
  cfg.start_command_processor_thread = false;
  cfg.enable_vblank_thread = false;
  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  std::atomic<std::uint64_t> present_cb_count{0U};
  gpu.SetFramePresentCallback([&](std::uint32_t /*w*/, std::uint32_t /*h*/, std::uint64_t /*n*/) {
    present_cb_count.fetch_add(1U, std::memory_order_relaxed);
  });

  // 1. Tiled 8_8_8_8 guest frontbuffer with BGRA swizzle submitted via PM4_XE_SWAP (has_fetch=1).
  constexpr std::uint32_t k_fb_tiled_phys = 0x00800000U;
  auto* fb_tiled_ram = memory.TranslatePhysical(k_fb_tiled_phys);
  for (std::uint32_t y = 0U; y < k_h; ++y) {
    for (std::uint32_t x = 0U; x < k_w; ++x) {
      // Memory layout (host LE bytes after k8in32 swap -> B=byte0, G=byte1, R=byte2, A=byte3):
      // Top-left: RED, Top-right: GREEN, Bottom-left: BLUE, Bottom-right: WHITE.
      std::uint8_t r = 0U;
      std::uint8_t g = 0U;
      std::uint8_t b = 0U;
      if (y < k_h / 2U) {
        if (x < k_w / 2U) {
          r = 240U;
        } else {
          g = 220U;
        }
      } else {
        if (x < k_w / 2U) {
          b = 200U;
        } else {
          r = 250U;
          g = 245U;
          b = 235U;
        }
      }
      // Pack as (B, G, R, A) in logical 32-bit word -> BE in guest RAM via k8in32.
      const std::uint32_t logical = static_cast<std::uint32_t>(b) |
                                    (static_cast<std::uint32_t>(g) << 8U) |
                                    (static_cast<std::uint32_t>(r) << 16U) | (0xFFU << 24U);
      const std::uint32_t tile_off = TiledOffset2D(x, y, k_w, 4U);
      xello::base::StoreBigEndian<std::uint32_t>(fb_tiled_ram + tile_off, logical);
    }
  }
  memory.dirty_tracker().MarkRangeDirty(k_fb_tiled_phys, k_w * k_h * 4U);

  // BGRA swizzle: out.x = Z(2=R), out.y = Y(1=G), out.z = X(0=B), out.w = W(3=A).
  const TextureFetchConstant tfc_bgra = Make2DTextureFetch(
      k_fb_tiled_phys, k_w, k_h, TextureFormat::k_8_8_8_8, Endian::k8in32, true, {2, 1, 0, 3});
  const auto xe_swap_pkt = Pm4MakeXeSwapPacket(k_fb_tiled_phys, k_w, k_h, tfc_bgra.words);
  constexpr std::uint32_t k_swap_ib_phys = 0x00830000U;
  auto* swap_ib_ram = memory.TranslatePhysical(k_swap_ib_phys);
  for (std::size_t i = 0U; i < xe_swap_pkt.size(); ++i) {
    xello::base::StoreBigEndian<std::uint32_t>(swap_ib_ram + (i * 4U), xe_swap_pkt[i]);
  }
  REQUIRE(gpu.command_processor()->ExecuteIndirectBuffer(
      k_swap_ib_phys, static_cast<std::uint32_t>(xe_swap_pkt.size())));

  std::vector<std::uint8_t> rgba;
  std::uint32_t out_w = 0U;
  std::uint32_t out_h = 0U;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba, &out_w, &out_h));
  REQUIRE(out_w == k_w);
  REQUIRE(out_h == k_h);
  REQUIRE(present_cb_count.load() == 1U);
  REQUIRE(gpu.LastSwapInfo().swap_count == 1U);
  REQUIRE(gpu.LastSwapSurfaceInfo().has_fetch);
  REQUIRE(gpu.Stats().frontbuffer_swaps_presented >= 1U);

  const auto p_tl = SamplePixel(rgba, k_w, 16U, 16U);
  const auto p_tr = SamplePixel(rgba, k_w, 48U, 16U);
  const auto p_bl = SamplePixel(rgba, k_w, 16U, 48U);
  const auto p_br = SamplePixel(rgba, k_w, 48U, 48U);
  CHECK(p_tl[0] >= 235U);
  CHECK(p_tl[1] <= 5U);
  CHECK(p_tl[2] <= 5U);
  CHECK(p_tr[0] <= 5U);
  CHECK(p_tr[1] >= 215U);
  CHECK(p_tr[2] <= 5U);
  CHECK(p_bl[0] <= 5U);
  CHECK(p_bl[1] <= 5U);
  CHECK(p_bl[2] >= 195U);
  CHECK(p_br[0] >= 245U);
  CHECK(p_br[1] >= 240U);
  CHECK(p_br[2] >= 230U);

  // 2. Linear 2_10_10_10_FLOAT_EDRAM (7e3 HDR) frontbuffer via SwapSurface (RGBA16F -> RGBA8).
  constexpr std::uint32_t k_fb_7e3_phys = 0x00840000U;
  auto* fb_7e3_ram = memory.TranslatePhysical(k_fb_7e3_phys);
  const std::uint32_t hdr_word =
      Pack7e3Rgb10A2(Float4{.x = 0.75F, .y = 0.25F, .z = 0.50F, .w = 1.0F});
  for (std::uint32_t y = 0U; y < k_h; ++y) {
    for (std::uint32_t x = 0U; x < k_w; ++x) {
      xello::base::StoreBigEndian<std::uint32_t>(fb_7e3_ram + ((y * k_w + x) * 4U), hdr_word);
    }
  }
  memory.dirty_tracker().MarkRangeDirty(k_fb_7e3_phys, k_w * k_h * 4U);
  const TextureFetchConstant tfc_7e3 = Make2DTextureFetch(
      k_fb_7e3_phys, k_w, k_h, TextureFormat::k_2_10_10_10_FLOAT_EDRAM, Endian::k8in32, false);
  SwapSurfaceInfo swap_7e3{};
  swap_7e3.frontbuffer_ptr = k_fb_7e3_phys;
  swap_7e3.width = k_w;
  swap_7e3.height = k_h;
  swap_7e3.fetch_words = tfc_7e3.words;
  swap_7e3.has_fetch = true;
  (void)gpu.SwapSurface(swap_7e3);
  // S7-GPU-03: HDR (7e3 / FP16) Step 2 RGBA8 readbacks route through ACES Filmic + sRGB encode:
  //   linear (0.75, 0.25, 0.50) -> ACES+sRGB ~= (223, 165, 206).
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba, &out_w, &out_h));
  const auto p_hdr = SamplePixel(rgba, k_w, 32U, 32U);
  CHECK(std::abs(static_cast<int>(p_hdr[0]) - 223) <= 8);
  CHECK(std::abs(static_cast<int>(p_hdr[1]) - 165) <= 8);
  CHECK(std::abs(static_cast<int>(p_hdr[2]) - 206) <= 8);

  // 3. Tiled 16_16_16_16_FLOAT frontbuffer via SwapSurface.
  constexpr std::uint32_t k_fb_f16_phys = 0x00880000U;
  auto* fb_f16_ram = memory.TranslatePhysical(k_fb_f16_phys);
  const std::uint16_t h_r = Float32ToHalfBits(0.25F);
  const std::uint16_t h_g = Float32ToHalfBits(0.75F);
  const std::uint16_t h_b = Float32ToHalfBits(1.0F);
  const std::uint16_t h_a = Float32ToHalfBits(1.0F);
  for (std::uint32_t y = 0U; y < k_h; ++y) {
    for (std::uint32_t x = 0U; x < k_w; ++x) {
      const std::uint32_t off = TiledOffset2D(x, y, k_w, 8U);
      const std::array<std::uint16_t, 4U> px = {h_r, h_g, h_b, h_a};
      std::memcpy(fb_f16_ram + off, px.data(), sizeof(px));
    }
  }
  memory.dirty_tracker().MarkRangeDirty(k_fb_f16_phys, k_w * k_h * 8U);
  const TextureFetchConstant tfc_f16 = Make2DTextureFetch(
      k_fb_f16_phys, k_w, k_h, TextureFormat::k_16_16_16_16_FLOAT, Endian::kNone, true);
  SwapSurfaceInfo swap_f16{};
  swap_f16.frontbuffer_ptr = k_fb_f16_phys;
  swap_f16.width = k_w;
  swap_f16.height = k_h;
  swap_f16.fetch_words = tfc_f16.words;
  swap_f16.has_fetch = true;
  (void)gpu.SwapSurface(swap_f16);
  // linear (0.25, 0.75, 1.00) -> ACES+sRGB ~= (165, 223, 232).
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba, &out_w, &out_h));
  const auto p_f16 = SamplePixel(rgba, k_w, 32U, 32U);
  CHECK(std::abs(static_cast<int>(p_f16[0]) - 165) <= 6);
  CHECK(std::abs(static_cast<int>(p_f16[1]) - 223) <= 6);
  CHECK(std::abs(static_cast<int>(p_f16[2]) - 232) <= 6);

  // 4. Live CAMetalLayer + CAMetalDisplayLink + MetalFxPresenter (MTL4FXSpatialScaler 64->128)!
  @autoreleasepool {
    CAMetalLayer* layer = [CAMetalLayer layer];
    layer.device = MTLCreateSystemDefaultDevice();
    layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    layer.drawableSize = CGSizeMake(128.0, 128.0);
    layer.framebufferOnly = NO;
    // Acquire a real live CAMetalDrawable before CAMetalDisplayLink attaches (macOS 27 forbids
    // calling -nextDrawable directly once a CAMetalDisplayLink owns the layer), then deliver it
    // through DispatchSyntheticUpdateForTesting to exercise the exact live DisplayLink path!
    id<CAMetalDrawable> live_drawable = [layer nextDrawable];
    REQUIRE(live_drawable != nil);

    REQUIRE(gpu.AttachPresentationLayer((__bridge void*)layer));
    gpu.SetUpscalerMode(UpscalerMode::kSpatial);

    // SwapSurface untiles the frontbuffer & caches it for DisplayLink without throwing
    // CAMetalLayerInvalidOperation!
    (void)gpu.SwapSurface(swap_f16);

    DisplayLinkUpdate upd{};
    upd.drawable_handle = (__bridge void*)live_drawable;
    upd.drawable_texture_handle = (__bridge void*)live_drawable.texture;
    upd.drawable_width = static_cast<std::uint32_t>(live_drawable.texture.width);
    upd.drawable_height = static_cast<std::uint32_t>(live_drawable.texture.height);
    upd.target_timestamp_s = CACurrentMediaTime() + 0.008;
    upd.target_presentation_timestamp_s = upd.target_timestamp_s + 0.008;
    gpu.display_link()->DispatchSyntheticUpdateForTesting(upd);

    const Metal4GraphicsStats st = gpu.Stats();
    CHECK(st.layer_attached);
    CHECK(st.display_link.frames_presented >= 1U);
    CHECK(st.display_link.present_at_time_count >= 1U);
    CHECK(st.metalfx.spatial_passes_encoded >= 1U);
    CHECK(st.metalfx.present_blits_encoded >= 1U);

    REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba, &out_w, &out_h));
    const auto p_pres = SamplePixel(rgba, k_w, 32U, 32U);
    CHECK(std::abs(static_cast<int>(p_pres[1]) - 223) <= 6);
    CHECK(std::abs(static_cast<int>(p_pres[2]) - 232) <= 6);

    gpu.DetachPresentationLayer();
  }

  // 5. Universal RT0 fallback readback on 4x MSAA + RGBA16Float RT0 (frontbuffer_ptr == 0).
  const auto vs_ucode = BuildPosColorVsUcode();
  const auto ps_ucode = BuildPassThroughPsUcode();
  gpu.OnShaderLoad(ShaderType::kVertex, 0x00100000U, vs_ucode);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00101000U, ps_ucode);

  constexpr std::uint32_t k_vb_phys = 0x00900000U;
  const std::array<VertexPosColor, 6U> quad = {{
      {.x = -1.0F, .y = -1.0F, .z = 0.5F, .w = 1.0F, .r = 0.8F, .g = 0.4F, .b = 0.2F, .a = 1.0F},
      {.x = 1.0F, .y = -1.0F, .z = 0.5F, .w = 1.0F, .r = 0.8F, .g = 0.4F, .b = 0.2F, .a = 1.0F},
      {.x = 1.0F, .y = 1.0F, .z = 0.5F, .w = 1.0F, .r = 0.8F, .g = 0.4F, .b = 0.2F, .a = 1.0F},
      {.x = -1.0F, .y = -1.0F, .z = 0.5F, .w = 1.0F, .r = 0.8F, .g = 0.4F, .b = 0.2F, .a = 1.0F},
      {.x = 1.0F, .y = 1.0F, .z = 0.5F, .w = 1.0F, .r = 0.8F, .g = 0.4F, .b = 0.2F, .a = 1.0F},
      {.x = -1.0F, .y = 1.0F, .z = 0.5F, .w = 1.0F, .r = 0.8F, .g = 0.4F, .b = 0.2F, .a = 1.0F},
  }};
  WriteBeVertices(memory, k_vb_phys, quad);

  auto& regs = gpu.command_processor()->register_file();
  ConfigureStandardRt(regs, k_w, ColorRenderTargetFormat::k_16_16_16_16_FLOAT, MsaaSamples::k4X);
  ConfigureVfc(regs, 0U, k_vb_phys, static_cast<std::uint32_t>(quad.size() * 8U));
  DrawCallInfo draw{};
  draw.primitive_type = PrimitiveType::kTriangleList;
  draw.index_source = IndexSource::kAutoIndex;
  draw.index_count = 6U;
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);

  // S7-GPU-03: RGBA16Float RT0 (0.8, 0.4, 0.2) -> ACES+sRGB ~= (225, 194, 149).
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba, &out_w, &out_h));
  const auto p_msaa = SamplePixel(rgba, k_w, 32U, 32U);
  CHECK(std::abs(static_cast<int>(p_msaa[0]) - 225) <= 6);
  CHECK(std::abs(static_cast<int>(p_msaa[1]) - 194) <= 6);
  CHECK(std::abs(static_cast<int>(p_msaa[2]) - 149) <= 6);

  // 6. OnResolve -> Swap(resolved_phys, w, h) (without explicit fetch_words) lookup test!
  constexpr std::uint32_t k_resolve_phys = 0x00940000U;
  ConfigureStandardRt(regs, k_w, ColorRenderTargetFormat::k_8_8_8_8, MsaaSamples::k1X);
  gpu.OnDraw(draw);
  ResolveInfo resolve{};
  resolve.copy_control.set_copy_src_select(0U);
  resolve.copy_control.set_copy_sample_select(CopySampleSelect::kSample0);
  resolve.copy_control.set_copy_command(CopyCommand::kRaw);
  resolve.copy_dest_base_phys = k_resolve_phys;
  resolve.copy_dest_pitch.set_copy_dest_pitch(k_w);
  resolve.copy_dest_pitch.set_copy_dest_height(k_h);
  resolve.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
  resolve.copy_dest_info.set_copy_dest_endian(Endian::k8in32);
  resolve.copy_dest_info.set_copy_dest_array(true);
  resolve.surface_info = regs.rb_surface_info();
  resolve.source_color_info = regs.rb_color_info(0U);
  gpu.OnResolve(resolve);
  (void)gpu.Swap(k_resolve_phys, k_w, k_h);

  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba, &out_w, &out_h));
  const auto p_res = SamplePixel(rgba, k_w, 32U, 32U);
  CHECK(std::abs(static_cast<int>(p_res[0]) - 204) <= 6);
  CHECK(std::abs(static_cast<int>(p_res[1]) - 102) <= 6);
  CHECK(std::abs(static_cast<int>(p_res[2]) - 51) <= 6);

  gpu.Shutdown();
}

// =============================================================================
// D3D9-GAP-02: Single-Applied Positive & Negative BaseVertexIndex
// =============================================================================

TEST_CASE("Sprint 2 D3D9-GAP-02: Single-applied positive and negative BaseVertexIndex on indexed "
          "and non-indexed draws",
          "[gpu][metal4][sprint2][d3d9]") {
  if (!RequireLiveMetal4Device()) {
    return;
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  constexpr std::uint32_t k_w = 64U;
  constexpr std::uint32_t k_h = 64U;

  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_readback_capture = true;
  cfg.start_command_processor_thread = false;
  cfg.enable_vblank_thread = false;
  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  gpu.OnShaderLoad(ShaderType::kVertex, 0x00100000U, BuildPosColorVsUcode());
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00101000U, BuildPassThroughPsUcode());

  // 18 vertices in one VB: [0..5]=RED, [6..11]=GREEN, [12..17]=BLUE.
  constexpr std::uint32_t k_vb_phys = 0x00400000U;
  constexpr std::uint32_t k_ib_pos_phys = 0x00420000U;
  constexpr std::uint32_t k_ib_neg_phys = 0x00421000U;
  std::vector<VertexPosColor> verts;
  const std::array<std::array<float, 3U>, 3U> colors = {{
      {1.0F, 0.0F, 0.0F},  // 0..5: RED
      {0.0F, 1.0F, 0.0F},  // 6..11: GREEN
      {0.0F, 0.0F, 1.0F},  // 12..17: BLUE
  }};
  for (const auto& c : colors) {
    verts.push_back(
        {.x = -1.0F, .y = -1.0F, .z = 0.5F, .w = 1.0F, .r = c[0], .g = c[1], .b = c[2], .a = 1.0F});
    verts.push_back(
        {.x = 1.0F, .y = -1.0F, .z = 0.5F, .w = 1.0F, .r = c[0], .g = c[1], .b = c[2], .a = 1.0F});
    verts.push_back(
        {.x = 1.0F, .y = 1.0F, .z = 0.5F, .w = 1.0F, .r = c[0], .g = c[1], .b = c[2], .a = 1.0F});
    verts.push_back(
        {.x = -1.0F, .y = -1.0F, .z = 0.5F, .w = 1.0F, .r = c[0], .g = c[1], .b = c[2], .a = 1.0F});
    verts.push_back(
        {.x = 1.0F, .y = 1.0F, .z = 0.5F, .w = 1.0F, .r = c[0], .g = c[1], .b = c[2], .a = 1.0F});
    verts.push_back(
        {.x = -1.0F, .y = 1.0F, .z = 0.5F, .w = 1.0F, .r = c[0], .g = c[1], .b = c[2], .a = 1.0F});
  }
  WriteBeVertices(memory, k_vb_phys, verts);

  const std::array<std::uint16_t, 6U> ib_zero = {0U, 1U, 2U, 3U, 4U, 5U};
  const std::array<std::uint16_t, 6U> ib_twelve = {12U, 13U, 14U, 15U, 16U, 17U};
  for (std::size_t i = 0U; i < 6U; ++i) {
    xello::base::StoreBigEndian<std::uint16_t>(memory.TranslatePhysical(k_ib_pos_phys) + (i * 2U),
                                               ib_zero[i]);
    xello::base::StoreBigEndian<std::uint16_t>(memory.TranslatePhysical(k_ib_neg_phys) + (i * 2U),
                                               ib_twelve[i]);
  }

  auto& regs = gpu.command_processor()->register_file();
  ConfigureStandardRt(regs, k_w);
  ConfigureVfc(regs, 0U, k_vb_phys, static_cast<std::uint32_t>(verts.size() * 8U));

  std::vector<std::uint8_t> rgba;

  // 1. Indexed draw with indices [0..5] + base_vertex = +6 -> MUST be GREEN (NOT BLUE!).
  DrawCallInfo draw_pos{};
  draw_pos.primitive_type = PrimitiveType::kTriangleList;
  draw_pos.index_source = IndexSource::kDma;
  draw_pos.index_format = IndexFormat::kInt16;
  draw_pos.index_endian = Endian::k8in16;
  draw_pos.index_count = 6U;
  draw_pos.index_buffer_phys_addr = k_ib_pos_phys;
  draw_pos.index_buffer_size_words = 3U;
  draw_pos.base_vertex = 6;
  gpu.OnDraw(draw_pos);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  auto px = SamplePixel(rgba, k_w, 32U, 32U);
  CHECK(px[0] <= 5U);
  CHECK(px[1] >= 250U);
  CHECK(px[2] <= 5U);

  // 2. Indexed draw with indices [12..17] + negative base_vertex = -6 -> MUST be GREEN!
  DrawCallInfo draw_neg = draw_pos;
  draw_neg.index_buffer_phys_addr = k_ib_neg_phys;
  draw_neg.base_vertex = -6;
  gpu.OnDraw(draw_neg);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  px = SamplePixel(rgba, k_w, 32U, 32U);
  CHECK(px[0] <= 5U);
  CHECK(px[1] >= 250U);
  CHECK(px[2] <= 5U);

  // 3. Non-indexed (kAutoIndex) draw with base_vertex = +6 -> MUST be GREEN (NOT BLUE!).
  DrawCallInfo draw_auto{};
  draw_auto.primitive_type = PrimitiveType::kTriangleList;
  draw_auto.index_source = IndexSource::kAutoIndex;
  draw_auto.index_count = 6U;
  draw_auto.base_vertex = 6;
  gpu.OnDraw(draw_auto);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  px = SamplePixel(rgba, k_w, 32U, 32U);
  CHECK(px[0] <= 5U);
  CHECK(px[1] >= 250U);
  CHECK(px[2] <= 5U);

  gpu.Shutdown();
}

// =============================================================================
// D3D9-GAP-03: Half-Pixel Offset (PIX_CENTER + CVar) & VPOS / VFACE param_gen
// =============================================================================

TEST_CASE("Sprint 2 D3D9-GAP-03: Half-pixel offset PIX_CENTER toggle and VPOS / VFACE param_gen",
          "[gpu][metal4][sprint2][d3d9]") {
  if (!RequireLiveMetal4Device()) {
    return;
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  constexpr std::uint32_t k_w = 64U;
  constexpr std::uint32_t k_h = 64U;

  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_readback_capture = true;
  cfg.start_command_processor_thread = false;
  cfg.enable_vblank_thread = false;
  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  gpu.OnShaderLoad(ShaderType::kVertex, 0x00100000U, BuildPosColorVsUcode());
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00101000U, BuildPassThroughPsUcode());

  auto& regs = gpu.command_processor()->register_file();
  ConfigureStandardRt(regs, k_w);
  regs.Write(Register::kRbClearColor, 0xFF000000U);

  // Vertical strip covering window X in [15.25, 31.25]:
  //   - pix_center = 1 (0 px shift): covers x=15 (15.5 inside), misses x=31 (31.5 outside).
  //   - pix_center = 0 (+0.5 px shift): [15.75, 31.75] misses x=15, covers x=31!
  const auto px_to_ndc = [](float px) { return (px / 64.0F) * 2.0F - 1.0F; };
  constexpr std::uint32_t k_vb_strip = 0x00440000U;
  const float x0 = px_to_ndc(15.25F);
  const float x1 = px_to_ndc(31.25F);
  const std::array<VertexPosColor, 6U> strip = {{
      {.x = x0, .y = -1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
      {.x = x1, .y = -1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
      {.x = x1, .y = 1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
      {.x = x0, .y = -1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
      {.x = x1, .y = 1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
      {.x = x0, .y = 1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
  }};
  WriteBeVertices(memory, k_vb_strip, strip);
  ConfigureVfc(regs, 0U, k_vb_strip, static_cast<std::uint32_t>(strip.size() * 8U));

  DrawCallInfo draw{};
  draw.primitive_type = PrimitiveType::kTriangleList;
  draw.index_source = IndexSource::kAutoIndex;
  draw.index_count = 6U;

  std::vector<std::uint8_t> rgba;

  // Case A: PIX_CENTER = 1 (OpenGL/Metal center, no +0.5 shift).
  PaSuVtxCntl vtx_cntl{};
  vtx_cntl.set_pix_center(true);
  regs.Write(Register::kPaSuVtxCntl, vtx_cntl.raw);
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(SamplePixel(rgba, k_w, 15U, 32U)[0] >= 250U);
  CHECK(SamplePixel(rgba, k_w, 31U, 32U)[0] <= 5U);

  // Case B: PIX_CENTER = 0 (D3D9 center, +0.5 px shift when gpu.half_pixel_offset=true).
  vtx_cntl.set_pix_center(false);
  regs.Write(Register::kPaSuVtxCntl, vtx_cntl.raw);
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(SamplePixel(rgba, k_w, 15U, 32U)[0] <= 5U);
  CHECK(SamplePixel(rgba, k_w, 31U, 32U)[0] >= 250U);

  // Case C: Toggle gpu.half_pixel_offset = false with PIX_CENTER = 0 -> disables shift!
  REQUIRE(xello::base::CVarRegistry::Instance().SetFromString("gpu.half_pixel_offset", "false"));
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(SamplePixel(rgba, k_w, 15U, 32U)[0] >= 250U);
  CHECK(SamplePixel(rgba, k_w, 31U, 32U)[0] <= 5U);
  REQUIRE(xello::base::CVarRegistry::Instance().SetFromString("gpu.half_pixel_offset", "true"));

  // Case D: SQ_PROGRAM_CNTL::param_gen + SQ_CONTEXT_MISC::param_gen_pos = 1 (VPOS + VFACE).
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00102000U, BuildVposVfacePsUcode());
  regs.SetFloat4Constant(256U, Float4{.x = 1.0F / 64.0F, .y = 1.0F / 64.0F, .z = 0.0F, .w = 1.0F});

  SqProgramCntl prog{};
  prog.set_param_gen(true);
  regs.Write(Register::kSqProgramCntl, prog.raw);
  SqContextMisc misc{};
  misc.set_param_gen_pos(1U);
  regs.Write(Register::kSqContextMisc, misc.raw);

  PaSuScModeCntl mode{};
  mode.set_cull_mode(CullMode::kNone);
  mode.set_face_cw(true);  // CW = front face
  regs.Write(Register::kPaSuScModeCntl, mode.raw);
  vtx_cntl.set_pix_center(false);
  regs.Write(Register::kPaSuVtxCntl, vtx_cntl.raw);

  // Two triangles: left half is CW (front-facing, VFACE > 0 -> B=255), right half is CCW
  // (back-facing, VFACE < 0 -> B=0).
  constexpr std::uint32_t k_vb_vface = 0x00450000U;
  const std::array<VertexPosColor, 6U> vface_tris = {{
      // Left CW in screen space: top-left -> top-right -> bottom-left (CW!)
      {.x = -0.95F, .y = 0.95F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
      {.x = -0.05F, .y = 0.95F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
      {.x = -0.95F, .y = -0.95F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
      // Right CCW in screen space: top-left -> bottom-left -> top-right (CCW!)
      {.x = 0.05F, .y = 0.95F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
      {.x = 0.05F, .y = -0.95F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
      {.x = 0.95F, .y = 0.95F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
  }};
  WriteBeVertices(memory, k_vb_vface, vface_tris);
  ConfigureVfc(regs, 0U, k_vb_vface, static_cast<std::uint32_t>(vface_tris.size() * 8U));

  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));

  // Sample front-facing left triangle at (10, 12): VPOS = (10, 12) -> R ≈ 40, G ≈ 48, B = 255.
  const auto p_front = SamplePixel(rgba, k_w, 10U, 12U);
  CHECK(std::abs(static_cast<int>(p_front[0]) -
                 static_cast<int>(std::lround(10.0 * 255.0 / 64.0))) <= 4);
  CHECK(std::abs(static_cast<int>(p_front[1]) -
                 static_cast<int>(std::lround(12.0 * 255.0 / 64.0))) <= 4);
  CHECK(p_front[2] >= 250U);

  // Sample back-facing right triangle at (42, 12): VPOS = (42, 12) -> R ≈ 167, G ≈ 48, B = 0.
  const auto p_back = SamplePixel(rgba, k_w, 42U, 12U);
  CHECK(std::abs(static_cast<int>(p_back[0]) -
                 static_cast<int>(std::lround(42.0 * 255.0 / 64.0))) <= 4);
  CHECK(std::abs(static_cast<int>(p_back[1]) -
                 static_cast<int>(std::lround(12.0 * 255.0 / 64.0))) <= 4);
  CHECK(p_back[2] <= 5U);

  gpu.Shutdown();
}

// =============================================================================
// D3D9-GAP-04: Tier-A Single-Sided & Two-Sided Stencil Masking
// =============================================================================

TEST_CASE("Sprint 2 D3D9-GAP-04: Tier-A single-sided and two-sided stencil masking",
          "[gpu][metal4][sprint2][d3d9]") {
  if (!RequireLiveMetal4Device()) {
    return;
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  constexpr std::uint32_t k_w = 64U;
  constexpr std::uint32_t k_h = 64U;

  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_readback_capture = true;
  cfg.start_command_processor_thread = false;
  cfg.enable_vblank_thread = false;
  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  gpu.OnShaderLoad(ShaderType::kVertex, 0x00100000U, BuildPosColorVsUcode());
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00101000U, BuildPassThroughPsUcode());

  constexpr std::uint32_t k_vb_center = 0x00460000U;
  constexpr std::uint32_t k_vb_full_green = 0x00461000U;
  constexpr std::uint32_t k_vb_two_tris = 0x00462000U;
  constexpr std::uint32_t k_vb_full_red = 0x00463000U;
  constexpr std::uint32_t k_vb_full_blue = 0x00464000U;

  const auto make_quad = [](float x0, float y0, float x1, float y1, float r, float g, float b) {
    return std::array<VertexPosColor, 6U>{{
        {.x = x0, .y = y0, .z = 0.5F, .w = 1.0F, .r = r, .g = g, .b = b, .a = 1.0F},
        {.x = x1, .y = y0, .z = 0.5F, .w = 1.0F, .r = r, .g = g, .b = b, .a = 1.0F},
        {.x = x1, .y = y1, .z = 0.5F, .w = 1.0F, .r = r, .g = g, .b = b, .a = 1.0F},
        {.x = x0, .y = y0, .z = 0.5F, .w = 1.0F, .r = r, .g = g, .b = b, .a = 1.0F},
        {.x = x1, .y = y1, .z = 0.5F, .w = 1.0F, .r = r, .g = g, .b = b, .a = 1.0F},
        {.x = x0, .y = y1, .z = 0.5F, .w = 1.0F, .r = r, .g = g, .b = b, .a = 1.0F},
    }};
  };
  WriteBeVertices(memory, k_vb_center, make_quad(-0.5F, -0.5F, 0.5F, 0.5F, 1.0F, 0.0F, 1.0F));
  WriteBeVertices(memory, k_vb_full_green, make_quad(-1.0F, -1.0F, 1.0F, 1.0F, 0.0F, 1.0F, 0.0F));
  WriteBeVertices(memory, k_vb_full_red, make_quad(-1.0F, -1.0F, 1.0F, 1.0F, 1.0F, 0.0F, 0.0F));
  WriteBeVertices(memory, k_vb_full_blue, make_quad(-1.0F, -1.0F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F));

  const std::array<VertexPosColor, 6U> two_tris = {{
      // Left half CW (front)
      {.x = -0.9F, .y = 0.9F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
      {.x = -0.1F, .y = 0.9F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
      {.x = -0.9F, .y = -0.9F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
      // Right half CCW (back)
      {.x = 0.1F, .y = 0.9F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
      {.x = 0.1F, .y = -0.9F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
      {.x = 0.9F, .y = 0.9F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
  }};
  WriteBeVertices(memory, k_vb_two_tris, two_tris);

  auto& regs = gpu.command_processor()->register_file();
  ConfigureStandardRt(regs, k_w);
  regs.Write(Register::kRbClearColor, 0xFF800000U);  // Dark blue background (A=FF, B=80, G=0, R=0)
  RbDepthClearValue dcv{};
  dcv.set_depth_clear(0xFFFFFFU);
  dcv.set_stencil_clear(0U);
  regs.Write(Register::kRbDepthClearValue, dcv.raw);

  DrawCallInfo draw{};
  draw.primitive_type = PrimitiveType::kTriangleList;
  draw.index_source = IndexSource::kAutoIndex;
  draw.index_count = 6U;

  // --- Subtest A: Single-sided stencil mask ---
  // Pass 1: Write stencil = 0x5A inside center quad with RB_COLOR_MASK = 0.
  regs.Write(Register::kRbColorMask, 0U);
  RbDepthControl dc{};
  dc.set_stencil_enable(true);
  dc.set_stencil_func(CompareFunction::kAlways);
  dc.set_stencil_fail(StencilOp::kKeep);
  dc.set_stencil_zfail(StencilOp::kKeep);
  dc.set_stencil_zpass(StencilOp::kReplace);
  regs.Write(Register::kRbDepthControl, dc.raw);
  RbStencilRefMask srm{};
  srm.set_stencil_ref(0x5AU);
  srm.set_stencil_mask(0xFFU);
  srm.set_stencil_write_mask(0xFFU);
  regs.Write(Register::kRbStencilRefMask, srm.raw);
  ConfigureVfc(regs, 0U, k_vb_center, 48U);
  gpu.OnDraw(draw);

  // Pass 2: Draw fullscreen GREEN masked to stencil == 0x5A.
  regs.Write(Register::kRbColorMask, 0xFU);
  dc.set_stencil_func(CompareFunction::kEqual);
  dc.set_stencil_zpass(StencilOp::kKeep);
  regs.Write(Register::kRbDepthControl, dc.raw);
  srm.set_stencil_write_mask(0U);
  regs.Write(Register::kRbStencilRefMask, srm.raw);
  ConfigureVfc(regs, 0U, k_vb_full_green, 48U);
  gpu.OnDraw(draw);

  (void)gpu.Swap(0U, k_w, k_h);
  std::vector<std::uint8_t> rgba;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));

  const auto p_center = SamplePixel(rgba, k_w, 32U, 32U);
  const auto p_outer = SamplePixel(rgba, k_w, 4U, 4U);
  CHECK(p_center[0] <= 5U);
  CHECK(p_center[1] >= 250U);
  CHECK(p_center[2] <= 5U);
  CHECK(p_outer[0] <= 5U);
  CHECK(p_outer[1] <= 5U);
  CHECK(std::abs(static_cast<int>(p_outer[2]) - 0x80) <= 4);

  // --- Subtest B: Two-sided stencil (backface_enable = true) ---
  regs.Write(Register::kRbClearColor, 0xFF000000U);  // Black background
  PaSuScModeCntl mode{};
  mode.set_cull_mode(CullMode::kNone);
  mode.set_face_cw(true);
  regs.Write(Register::kPaSuScModeCntl, mode.raw);

  regs.Write(Register::kRbColorMask, 0U);
  RbDepthControl dc2{};
  dc2.set_stencil_enable(true);
  dc2.set_backface_enable(true);
  dc2.set_stencil_func(CompareFunction::kAlways);
  dc2.set_stencil_fail(StencilOp::kKeep);
  dc2.set_stencil_zfail(StencilOp::kKeep);
  dc2.set_stencil_zpass(StencilOp::kReplace);
  dc2.set_stencil_func_bf(CompareFunction::kAlways);
  dc2.set_stencil_fail_bf(StencilOp::kKeep);
  dc2.set_stencil_zfail_bf(StencilOp::kKeep);
  dc2.set_stencil_zpass_bf(StencilOp::kReplace);
  regs.Write(Register::kRbDepthControl, dc2.raw);

  RbStencilRefMask srm_f{};
  srm_f.set_stencil_ref(0x11U);
  srm_f.set_stencil_mask(0xFFU);
  srm_f.set_stencil_write_mask(0xFFU);
  regs.Write(Register::kRbStencilRefMask, srm_f.raw);

  RbStencilRefMask srm_b{};
  srm_b.set_stencil_ref(0x22U);
  srm_b.set_stencil_mask(0xFFU);
  srm_b.set_stencil_write_mask(0xFFU);
  regs.Write(Register::kRbStencilRefMaskBf, srm_b.raw);

  ConfigureVfc(regs, 0U, k_vb_two_tris, 48U);
  gpu.OnDraw(draw);

  // Pass 2: Fullscreen RED where stencil == 0x11 (front-facing left triangle).
  regs.Write(Register::kRbColorMask, 0xFU);
  RbDepthControl dc_eq{};
  dc_eq.set_stencil_enable(true);
  dc_eq.set_backface_enable(false);
  dc_eq.set_stencil_func(CompareFunction::kEqual);
  dc_eq.set_stencil_zpass(StencilOp::kKeep);
  regs.Write(Register::kRbDepthControl, dc_eq.raw);

  srm_f.set_stencil_ref(0x11U);
  srm_f.set_stencil_write_mask(0U);
  regs.Write(Register::kRbStencilRefMask, srm_f.raw);
  ConfigureVfc(regs, 0U, k_vb_full_red, 48U);
  gpu.OnDraw(draw);

  // Pass 3: Fullscreen BLUE where stencil == 0x22 (back-facing right triangle).
  srm_f.set_stencil_ref(0x22U);
  regs.Write(Register::kRbStencilRefMask, srm_f.raw);
  ConfigureVfc(regs, 0U, k_vb_full_blue, 48U);
  gpu.OnDraw(draw);

  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));

  const auto p_left = SamplePixel(rgba, k_w, 10U, 12U);
  const auto p_right = SamplePixel(rgba, k_w, 42U, 12U);
  const auto p_bg = SamplePixel(rgba, k_w, 60U, 60U);
  CHECK(p_left[0] >= 250U);
  CHECK(p_left[1] <= 5U);
  CHECK(p_left[2] <= 5U);
  CHECK(p_right[0] <= 5U);
  CHECK(p_right[1] <= 5U);
  CHECK(p_right[2] >= 250U);
  CHECK(p_bg[0] <= 5U);
  CHECK(p_bg[1] <= 5U);
  CHECK(p_bg[2] <= 5U);

  gpu.Shutdown();
}

// =============================================================================
// D3D9-GAP-05: Tier-A Alpha Test, Alpha-To-Coverage & RB_COLOR_MASK == 0 Z-Prepass
// =============================================================================

TEST_CASE("Sprint 2 D3D9-GAP-05: Tier-A alpha test discard, alpha-to-coverage & RB_COLOR_MASK==0 "
          "Z-prepass",
          "[gpu][metal4][sprint2][d3d9]") {
  if (!RequireLiveMetal4Device()) {
    return;
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  constexpr std::uint32_t k_w = 64U;
  constexpr std::uint32_t k_h = 64U;

  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_readback_capture = true;
  cfg.start_command_processor_thread = false;
  cfg.enable_vblank_thread = false;
  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  gpu.OnShaderLoad(ShaderType::kVertex, 0x00100000U, BuildPosColorVsUcode());
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00101000U, BuildPassThroughPsUcode());

  auto& regs = gpu.command_processor()->register_file();
  ConfigureStandardRt(regs, k_w);

  // --- Subtest A: Tier-A Fixed-Function Alpha Test ---
  // Clear to BLUE (R=0, G=0, B=255), draw RED quad with alpha ramping 0.0 (left) -> 1.0 (right),
  // alpha_test_enable = true, alpha_func = kGreater, alpha_ref = 0.5.
  regs.Write(Register::kRbClearColor, 0xFFFF0000U);  // Blue clear
  constexpr std::uint32_t k_vb_alpha = 0x00470000U;
  const std::array<VertexPosColor, 6U> alpha_quad = {{
      {.x = -1.0F, .y = -1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 0.0F, .a = 0.0F},
      {.x = 1.0F, .y = -1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 0.0F, .a = 1.0F},
      {.x = 1.0F, .y = 1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 0.0F, .a = 1.0F},
      {.x = -1.0F, .y = -1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 0.0F, .a = 0.0F},
      {.x = 1.0F, .y = 1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 0.0F, .a = 1.0F},
      {.x = -1.0F, .y = 1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 0.0F, .a = 0.0F},
  }};
  WriteBeVertices(memory, k_vb_alpha, alpha_quad);

  RbColorControl cc{};
  cc.set_alpha_test_enable(true);
  cc.set_alpha_func(CompareFunction::kGreater);
  regs.Write(Register::kRbColorControl, cc.raw);
  WriteFloatReg(regs, Register::kRbAlphaRef, 0.5F);
  ConfigureVfc(regs, 0U, k_vb_alpha, 48U);

  DrawCallInfo draw{};
  draw.primitive_type = PrimitiveType::kTriangleList;
  draw.index_source = IndexSource::kAutoIndex;
  draw.index_count = 6U;
  gpu.OnDraw(draw);

  (void)gpu.Swap(0U, k_w, k_h);
  std::vector<std::uint8_t> rgba;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));

  const auto p_left = SamplePixel(rgba, k_w, 12U, 32U);
  const auto p_right = SamplePixel(rgba, k_w, 52U, 32U);
  CHECK(p_left[0] <= 5U);
  CHECK(p_left[2] >= 250U);   // Discarded -> stayed BLUE
  CHECK(p_right[0] >= 250U);  // Passed -> turned RED
  CHECK(p_right[2] <= 5U);

  // --- Subtest B: RB_COLOR_MASK == 0 Z-Prepass Preserving RT Color ---
  cc.set_alpha_test_enable(false);
  regs.Write(Register::kRbColorControl, cc.raw);
  regs.Write(Register::kRbClearColor, 0xFFFFFF00U);  // CYAN (A=FF, B=FF, G=FF, R=0)
  RbDepthClearValue dcv{};
  dcv.set_depth_clear(0xFFFFFFU);  // Far = 1.0
  regs.Write(Register::kRbDepthClearValue, dcv.raw);

  constexpr std::uint32_t k_vb_zpre = 0x00471000U;
  constexpr std::uint32_t k_vb_shade = 0x00472000U;
  const std::array<VertexPosColor, 6U> zpre_quad = {{
      {.x = -0.5F, .y = -0.5F, .z = 0.25F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 1.0F, .a = 1.0F},
      {.x = 0.5F, .y = -0.5F, .z = 0.25F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 1.0F, .a = 1.0F},
      {.x = 0.5F, .y = 0.5F, .z = 0.25F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 1.0F, .a = 1.0F},
      {.x = -0.5F, .y = -0.5F, .z = 0.25F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 1.0F, .a = 1.0F},
      {.x = 0.5F, .y = 0.5F, .z = 0.25F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 1.0F, .a = 1.0F},
      {.x = -0.5F, .y = 0.5F, .z = 0.25F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 1.0F, .a = 1.0F},
  }};
  const std::array<VertexPosColor, 6U> shade_quad = {{
      {.x = -1.0F, .y = -1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 0.0F, .a = 1.0F},
      {.x = 1.0F, .y = -1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 0.0F, .a = 1.0F},
      {.x = 1.0F, .y = 1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 0.0F, .a = 1.0F},
      {.x = -1.0F, .y = -1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 0.0F, .a = 1.0F},
      {.x = 1.0F, .y = 1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 0.0F, .a = 1.0F},
      {.x = -1.0F, .y = 1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 1.0F, .b = 0.0F, .a = 1.0F},
  }};
  WriteBeVertices(memory, k_vb_zpre, zpre_quad);
  WriteBeVertices(memory, k_vb_shade, shade_quad);

  // Pass 1: Z-prepass with RB_COLOR_MASK == 0 (writes depth=0.25, preserves CYAN color!).
  regs.Write(Register::kRbColorMask, 0U);
  RbDepthControl dc{};
  dc.set_z_enable(true);
  dc.set_z_write_enable(true);
  dc.set_z_func(CompareFunction::kLess);
  regs.Write(Register::kRbDepthControl, dc.raw);
  ConfigureVfc(regs, 0U, k_vb_zpre, 48U);
  gpu.OnDraw(draw);

  // Pass 2: Fullscreen YELLOW at z=0.5 with kLess -> occluded in center, visible in border!
  regs.Write(Register::kRbColorMask, 0xFU);
  dc.set_z_write_enable(false);
  regs.Write(Register::kRbDepthControl, dc.raw);
  ConfigureVfc(regs, 0U, k_vb_shade, 48U);
  gpu.OnDraw(draw);

  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));

  const auto p_c = SamplePixel(rgba, k_w, 32U, 32U);
  const auto p_o = SamplePixel(rgba, k_w, 4U, 4U);
  CHECK(p_c[0] <= 5U);
  CHECK(p_c[1] >= 250U);
  CHECK(p_c[2] >= 250U);  // Center stayed CYAN (NOT magenta, NOT yellow!)
  CHECK(p_o[0] >= 250U);
  CHECK(p_o[1] >= 250U);
  CHECK(p_o[2] <= 5U);  // Outer turned YELLOW

  // --- Subtest C: alpha_to_mask_enable PSO key + 4x MSAA draw ---
  ConfigureStandardRt(regs, k_w, ColorRenderTargetFormat::k_8_8_8_8, MsaaSamples::k4X);
  regs.Write(Register::kRbDepthControl, 0U);
  cc.set_alpha_to_mask_enable(true);
  regs.Write(Register::kRbColorControl, cc.raw);
  ConfigureVfc(regs, 0U, k_vb_alpha, 48U);
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(SamplePixel(rgba, k_w, 56U, 32U)[0] >= 200U);

  gpu.Shutdown();
}

// =============================================================================
// D3D9-GAP-06: Viewport Sign Flips, VTE Bypass, Window Offset, Screen Scissor & Depth Clip
// =============================================================================

TEST_CASE("Sprint 2 D3D9-GAP-06: Y-flipped & reversed-Z viewport, VTE bypass, PA_SC_WINDOW_OFFSET, "
          "screen-scissor intersection & depth clip mode",
          "[gpu][metal4][sprint2][d3d9]") {
  if (!RequireLiveMetal4Device()) {
    return;
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  constexpr std::uint32_t k_w = 64U;
  constexpr std::uint32_t k_h = 64U;

  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_readback_capture = true;
  cfg.start_command_processor_thread = false;
  cfg.enable_vblank_thread = false;
  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  gpu.OnShaderLoad(ShaderType::kVertex, 0x00100000U, BuildPosColorVsUcode());
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00101000U, BuildPassThroughPsUcode());

  auto& regs = gpu.command_processor()->register_file();
  ConfigureStandardRt(regs, k_w);
  regs.Write(Register::kRbClearColor, 0xFF000000U);

  DrawCallInfo draw{};
  draw.primitive_type = PrimitiveType::kTriangleList;
  draw.index_source = IndexSource::kAutoIndex;
  draw.index_count = 6U;
  std::vector<std::uint8_t> rgba;

  // --- Subtest A: Y-flipped viewport (y_scale = +32 > 0) + CullMode::kBack winding inversion ---
  // Top-half CW triangle in standard D3D9 NDC (y in [0.25, 0.90]):
  // Under y_scale = +32, y_offset = +32, it MUST flip to the BOTTOM half (y in [40, 61]) AND
  // remain visible under CullMode::kBack (proving MTLWinding inversion!).
  constexpr std::uint32_t k_vb_yflip = 0x00480000U;
  const std::array<VertexPosColor, 3U> top_tri_cw = {{
      {.x = -0.8F, .y = 0.9F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 0.0F, .a = 1.0F},
      {.x = 0.8F, .y = 0.9F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 0.0F, .a = 1.0F},
      {.x = 0.0F, .y = 0.25F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 0.0F, .a = 1.0F},
  }};
  WriteBeVertices(memory, k_vb_yflip, top_tri_cw);
  WriteFloatReg(regs, Register::kPaClVportXScale, 32.0F);
  WriteFloatReg(regs, Register::kPaClVportXOffset, 32.0F);
  WriteFloatReg(regs, Register::kPaClVportYScale, 32.0F);  // Positive Y scale -> Y-flipped!
  WriteFloatReg(regs, Register::kPaClVportYOffset, 32.0F);
  WriteFloatReg(regs, Register::kPaClVportZScale, 1.0F);
  WriteFloatReg(regs, Register::kPaClVportZOffset, 0.0F);
  PaSuScModeCntl mode{};
  mode.set_cull_mode(CullMode::kBack);
  mode.set_face_cw(true);
  regs.Write(Register::kPaSuScModeCntl, mode.raw);
  ConfigureVfc(regs, 0U, k_vb_yflip, 24U);

  DrawCallInfo tri_draw = draw;
  tri_draw.index_count = 3U;
  gpu.OnDraw(tri_draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(SamplePixel(rgba, k_w, 32U, 12U)[0] <= 5U);    // Top half is empty
  CHECK(SamplePixel(rgba, k_w, 32U, 52U)[0] >= 250U);  // Bottom half has RED triangle (not culled!)

  // --- Subtest B: Reversed-Z viewport (z_scale = -1, z_offset = 1) + OpenGL dx_clip_space_def=0
  // ---
  WriteFloatReg(regs, Register::kPaClVportYScale, -32.0F);
  WriteFloatReg(regs, Register::kPaClVportZScale, -1.0F);
  WriteFloatReg(regs, Register::kPaClVportZOffset, 1.0F);
  mode.set_cull_mode(CullMode::kNone);
  regs.Write(Register::kPaSuScModeCntl, mode.raw);

  RbDepthClearValue dcv{};
  dcv.set_depth_clear(0U);  // Clear depth to 0.0
  regs.Write(Register::kRbDepthClearValue, dcv.raw);
  RbDepthControl dc{};
  dc.set_z_enable(true);
  dc.set_z_write_enable(true);
  dc.set_z_func(CompareFunction::kGreater);
  regs.Write(Register::kRbDepthControl, dc.raw);

  constexpr std::uint32_t k_vb_z02 = 0x00481000U;
  constexpr std::uint32_t k_vb_z06 = 0x00482000U;
  const std::array<VertexPosColor, 6U> quad_z02 = {{
      {.x = -1.0F, .y = -1.0F, .z = 0.2F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 0.0F, .a = 1.0F},
      {.x = 1.0F, .y = -1.0F, .z = 0.2F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 0.0F, .a = 1.0F},
      {.x = 1.0F, .y = 1.0F, .z = 0.2F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 0.0F, .a = 1.0F},
      {.x = -1.0F, .y = -1.0F, .z = 0.2F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 0.0F, .a = 1.0F},
      {.x = 1.0F, .y = 1.0F, .z = 0.2F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 0.0F, .a = 1.0F},
      {.x = -1.0F, .y = 1.0F, .z = 0.2F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 0.0F, .a = 1.0F},
  }};
  const std::array<VertexPosColor, 6U> quad_z06 = {{
      {.x = -1.0F, .y = -1.0F, .z = 0.6F, .w = 1.0F, .r = 0.0F, .g = 1.0F, .b = 0.0F, .a = 1.0F},
      {.x = 1.0F, .y = -1.0F, .z = 0.6F, .w = 1.0F, .r = 0.0F, .g = 1.0F, .b = 0.0F, .a = 1.0F},
      {.x = 1.0F, .y = 1.0F, .z = 0.6F, .w = 1.0F, .r = 0.0F, .g = 1.0F, .b = 0.0F, .a = 1.0F},
      {.x = -1.0F, .y = -1.0F, .z = 0.6F, .w = 1.0F, .r = 0.0F, .g = 1.0F, .b = 0.0F, .a = 1.0F},
      {.x = 1.0F, .y = 1.0F, .z = 0.6F, .w = 1.0F, .r = 0.0F, .g = 1.0F, .b = 0.0F, .a = 1.0F},
      {.x = -1.0F, .y = 1.0F, .z = 0.6F, .w = 1.0F, .r = 0.0F, .g = 1.0F, .b = 0.0F, .a = 1.0F},
  }};
  WriteBeVertices(memory, k_vb_z02, quad_z02);
  WriteBeVertices(memory, k_vb_z06, quad_z06);

  ConfigureVfc(regs, 0U, k_vb_z02, 48U);
  gpu.OnDraw(draw);  // z_clip=0.2 -> window depth 0.8 (RED)
  ConfigureVfc(regs, 0U, k_vb_z06, 48U);
  gpu.OnDraw(draw);  // z_clip=0.6 -> window depth 0.4 < 0.8 (rejected!)
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(SamplePixel(rgba, k_w, 32U, 32U)[0] >= 250U);
  CHECK(SamplePixel(rgba, k_w, 32U, 32U)[1] <= 5U);

  // OpenGL clip space (dx_clip_space_def = 0): z_clip = -0.5 maps to z_ndc = 0.25 -> visible!
  regs.Write(Register::kRbDepthControl, 0U);
  WriteFloatReg(regs, Register::kPaClVportZScale, 0.5F);
  WriteFloatReg(regs, Register::kPaClVportZOffset, 0.5F);
  PaClClipCntl clip{};
  clip.set_dx_clip_space_def(false);
  regs.Write(Register::kPaClClipCntl, clip.raw);
  constexpr std::uint32_t k_vb_zneg = 0x00483000U;
  const std::array<VertexPosColor, 6U> quad_zneg = {{
      {.x = -1.0F, .y = -1.0F, .z = -0.5F, .w = 1.0F, .r = 0.0F, .g = 0.0F, .b = 1.0F, .a = 1.0F},
      {.x = 1.0F, .y = -1.0F, .z = -0.5F, .w = 1.0F, .r = 0.0F, .g = 0.0F, .b = 1.0F, .a = 1.0F},
      {.x = 1.0F, .y = 1.0F, .z = -0.5F, .w = 1.0F, .r = 0.0F, .g = 0.0F, .b = 1.0F, .a = 1.0F},
      {.x = -1.0F, .y = -1.0F, .z = -0.5F, .w = 1.0F, .r = 0.0F, .g = 0.0F, .b = 1.0F, .a = 1.0F},
      {.x = 1.0F, .y = 1.0F, .z = -0.5F, .w = 1.0F, .r = 0.0F, .g = 0.0F, .b = 1.0F, .a = 1.0F},
      {.x = -1.0F, .y = 1.0F, .z = -0.5F, .w = 1.0F, .r = 0.0F, .g = 0.0F, .b = 1.0F, .a = 1.0F},
  }};
  WriteBeVertices(memory, k_vb_zneg, quad_zneg);
  ConfigureVfc(regs, 0U, k_vb_zneg, 48U);
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(SamplePixel(rgba, k_w, 32U, 32U)[2] >= 250U);

  // Restore D3D clip space.
  clip.set_dx_clip_space_def(true);
  regs.Write(Register::kPaClClipCntl, clip.raw);
  WriteFloatReg(regs, Register::kPaClVportZScale, 1.0F);
  WriteFloatReg(regs, Register::kPaClVportZOffset, 0.0F);

  // --- Subtest C: Pre-transformed screen-space PA_CL_VTE_CNTL + negative PA_SC_WINDOW_OFFSET ---
  // Vertices at window pixels (8, 40)..(56, 56) shifted by PA_SC_WINDOW_OFFSET = (0, -32)
  // MUST land at y in [8, 24] (leaving y = 48 black!).
  constexpr std::uint32_t k_vb_scr = 0x00484000U;
  const std::array<VertexPosColor, 6U> scr_quad = {{
      {.x = 8.0F, .y = 40.0F, .z = 0.5F, .w = 1.0F, .r = 0.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
      {.x = 56.0F, .y = 40.0F, .z = 0.5F, .w = 1.0F, .r = 0.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
      {.x = 56.0F, .y = 56.0F, .z = 0.5F, .w = 1.0F, .r = 0.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
      {.x = 8.0F, .y = 40.0F, .z = 0.5F, .w = 1.0F, .r = 0.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
      {.x = 56.0F, .y = 56.0F, .z = 0.5F, .w = 1.0F, .r = 0.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
      {.x = 8.0F, .y = 56.0F, .z = 0.5F, .w = 1.0F, .r = 0.0F, .g = 1.0F, .b = 1.0F, .a = 1.0F},
  }};
  WriteBeVertices(memory, k_vb_scr, scr_quad);
  PaClVteCntl vte{};
  vte.set_vtx_xy_fmt(true);
  vte.set_vtx_z_fmt(true);
  vte.set_vtx_w0_fmt(true);
  regs.Write(Register::kPaClVteCntl, vte.raw);
  PaScWindowOffset win_off{};
  win_off.set_window_x_offset(0);
  win_off.set_window_y_offset(-32);
  regs.Write(Register::kPaScWindowOffset, win_off.raw);
  mode.set_vtx_window_offset_enable(true);
  regs.Write(Register::kPaSuScModeCntl, mode.raw);
  ConfigureVfc(regs, 0U, k_vb_scr, 48U);
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(SamplePixel(rgba, k_w, 32U, 16U)[1] >= 250U);
  CHECK(SamplePixel(rgba, k_w, 32U, 16U)[2] >= 250U);
  CHECK(SamplePixel(rgba, k_w, 32U, 48U)[1] <= 5U);

  // Also test standard VTE viewport + negative PA_SC_WINDOW_OFFSET (originY = -32 on live Metal
  // 4!).
  regs.Write(Register::kPaClVteCntl, reset_pa_cl_vte_cntl);
  ConfigureVfc(regs, 0U, k_vb_z02, 48U);  // Fullscreen RED [-1..1] shifted up by -32 -> top half!
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(SamplePixel(rgba, k_w, 32U, 16U)[0] >= 250U);
  CHECK(SamplePixel(rgba, k_w, 32U, 48U)[0] <= 5U);

  // Restore window offset = (0, 0).
  regs.Write(Register::kPaScWindowOffset, 0U);
  mode.set_vtx_window_offset_enable(false);
  regs.Write(Register::kPaSuScModeCntl, mode.raw);

  // --- Subtest D: PA_SC_SCREEN_SCISSOR ∩ PA_SC_WINDOW_SCISSOR Intersection ---
  // Window scissor [8..56, 8..56] ∩ Screen scissor [24..64, 24..64] = [24..56, 24..56].
  regs.Write(Register::kRbClearColor, 0xFFFF0000U);  // BLUE background
  PaScScissorCoord w_tl{};
  w_tl.set_x(8U);
  w_tl.set_y(8U);
  PaScScissorCoord w_br{};
  w_br.set_x(56U);
  w_br.set_y(56U);
  regs.Write(Register::kPaScWindowScissorTl, w_tl.raw);
  regs.Write(Register::kPaScWindowScissorBr, w_br.raw);

  PaScScissorCoord s_tl{};
  s_tl.set_x(24U);
  s_tl.set_y(24U);
  PaScScissorCoord s_br{};
  s_br.set_x(64U);
  s_br.set_y(64U);
  regs.Write(Register::kPaScScreenScissorTl, s_tl.raw);
  regs.Write(Register::kPaScScreenScissorBr, s_br.raw);

  ConfigureVfc(regs, 0U, k_vb_z02, 48U);  // Fullscreen RED
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(SamplePixel(rgba, k_w, 16U, 16U)[2] >= 250U);  // Outside screen scissor -> BLUE
  CHECK(SamplePixel(rgba, k_w, 40U, 40U)[0] >= 250U);  // Inside intersection -> RED
  CHECK(SamplePixel(rgba, k_w, 60U, 60U)[2] >= 250U);  // Outside window scissor -> BLUE

  // Clear scissors.
  regs.Write(Register::kPaScWindowScissorTl, 0U);
  regs.Write(Register::kPaScWindowScissorBr, 0U);
  regs.Write(Register::kPaScScreenScissorTl, 0U);
  regs.Write(Register::kPaScScreenScissorBr, 0U);

  // --- Subtest E: PA_CL_CLIP_CNTL::clip_disable -> MTLDepthClipModeClamp vs Clip ---
  constexpr std::uint32_t k_vb_z15 = 0x00485000U;
  const std::array<VertexPosColor, 6U> quad_z15 = {{
      {.x = -1.0F, .y = -1.0F, .z = 1.5F, .w = 1.0F, .r = 0.0F, .g = 1.0F, .b = 0.0F, .a = 1.0F},
      {.x = 1.0F, .y = -1.0F, .z = 1.5F, .w = 1.0F, .r = 0.0F, .g = 1.0F, .b = 0.0F, .a = 1.0F},
      {.x = 1.0F, .y = 1.0F, .z = 1.5F, .w = 1.0F, .r = 0.0F, .g = 1.0F, .b = 0.0F, .a = 1.0F},
      {.x = -1.0F, .y = -1.0F, .z = 1.5F, .w = 1.0F, .r = 0.0F, .g = 1.0F, .b = 0.0F, .a = 1.0F},
      {.x = 1.0F, .y = 1.0F, .z = 1.5F, .w = 1.0F, .r = 0.0F, .g = 1.0F, .b = 0.0F, .a = 1.0F},
      {.x = -1.0F, .y = 1.0F, .z = 1.5F, .w = 1.0F, .r = 0.0F, .g = 1.0F, .b = 0.0F, .a = 1.0F},
  }};
  WriteBeVertices(memory, k_vb_z15, quad_z15);
  ConfigureVfc(regs, 0U, k_vb_z15, 48U);

  // clip_disable = true -> MTLDepthClipModeClamp -> z=1.5 clamped and visible (GREEN)!
  clip.set_clip_disable(true);
  regs.Write(Register::kPaClClipCntl, clip.raw);
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(SamplePixel(rgba, k_w, 32U, 32U)[1] >= 250U);

  // clip_disable = false -> MTLDepthClipModeClip -> z=1.5 clipped away (stays BLUE)!
  clip.set_clip_disable(false);
  regs.Write(Register::kPaClClipCntl, clip.raw);
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(SamplePixel(rgba, k_w, 32U, 32U)[1] <= 5U);
  CHECK(SamplePixel(rgba, k_w, 32U, 32U)[2] >= 250U);

  gpu.Shutdown();
}

// =============================================================================
// D3D9-GAP-07: Guest Translated VS & PS on MTL4MeshRenderPipelineDescriptor
// =============================================================================

TEST_CASE("Sprint 2 D3D9-GAP-07: Guest translated VS & PS on MTL4MeshRenderPipelineDescriptor "
          "(kRectangleList, kQuadList, sized kPointList)",
          "[gpu][metal4][sprint2][d3d9]") {
  if (!RequireLiveMetal4Device()) {
    return;
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  constexpr std::uint32_t k_w = 64U;
  constexpr std::uint32_t k_h = 64U;

  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_readback_capture = true;
  cfg.enable_mesh_pipelines = true;
  cfg.start_command_processor_thread = false;
  cfg.enable_vblank_thread = false;
  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  // Build guest VS reading from NON-ZERO fetch slot 1 with NON-32B stride = 12 dwords (48 bytes):
  //   [0..3]: pos.xyzw, [4..7]: dummy padding, [8..11]: color.rgba!
  // This proves TryDispatchGuestMeshDrawLocked executes the REAL guest VS (never the 32B fallback).
  const auto vs_48b = BuildPosColorVsUcode(/*fetch_slot=*/1U, /*stride_dwords=*/12U,
                                           /*color_offset=*/8);
  const auto ps_pass = BuildPassThroughPsUcode();
  gpu.OnShaderLoad(ShaderType::kVertex, 0x0010A000U, vs_48b);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x0010B000U, ps_pass);

  struct Vertex48B {
    std::array<float, 4U> pos;
    std::array<float, 4U> pad;
    std::array<float, 4U> color;
  };
  const auto write_be_48b = [&](std::uint32_t phys, std::span<const Vertex48B> vs) {
    auto* dst = memory.TranslatePhysical(phys);
    std::size_t off = 0U;
    for (const auto& v : vs) {
      for (const float f : v.pos) {
        xello::base::StoreBigEndian<std::uint32_t>(dst + off, std::bit_cast<std::uint32_t>(f));
        off += 4U;
      }
      for (const float f : v.pad) {
        xello::base::StoreBigEndian<std::uint32_t>(dst + off, std::bit_cast<std::uint32_t>(f));
        off += 4U;
      }
      for (const float f : v.color) {
        xello::base::StoreBigEndian<std::uint32_t>(dst + off, std::bit_cast<std::uint32_t>(f));
        off += 4U;
      }
    }
  };

  auto& regs = gpu.command_processor()->register_file();
  ConfigureStandardRt(regs, k_w);
  regs.Write(Register::kRbClearColor, 0xFF000000U);

  // --- Subtest A: kRectangleList (3 vertices -> extrapolate 4th corner v3 = v1 + v2 - v0!) ---
  // Leave CullMode::kBack active to also prove kRectangleList ignores face culling!
  PaSuScModeCntl mode{};
  mode.set_cull_mode(CullMode::kBack);
  mode.set_face_cw(true);
  regs.Write(Register::kPaSuScModeCntl, mode.raw);

  constexpr std::uint32_t k_vb_rect = 0x00490000U;
  // v0 = top-left (0.1, 0.1, 0.1)
  // v1 = top-right (0.9, 0.1, 0.1) [RED]
  // v2 = bottom-left (0.1, 0.9, 0.1) [GREEN]
  // -> extrapolated v3 = bottom-right = v1 + v2 - v0 = (0.9, 0.9, 0.1) [YELLOW]!
  const std::array<Vertex48B, 3U> rect_verts = {{
      {.pos = {-1.0F, 1.0F, 0.5F, 1.0F}, .pad = {0, 0, 0, 0}, .color = {0.1F, 0.1F, 0.1F, 1.0F}},
      {.pos = {1.0F, 1.0F, 0.5F, 1.0F}, .pad = {0, 0, 0, 0}, .color = {0.9F, 0.1F, 0.1F, 1.0F}},
      {.pos = {-1.0F, -1.0F, 0.5F, 1.0F}, .pad = {0, 0, 0, 0}, .color = {0.1F, 0.9F, 0.1F, 1.0F}},
  }};
  write_be_48b(k_vb_rect, rect_verts);
  ConfigureVfc(regs, 1U, k_vb_rect, static_cast<std::uint32_t>(rect_verts.size() * 12U));

  DrawCallInfo rect_draw{};
  rect_draw.primitive_type = PrimitiveType::kRectangleList;
  rect_draw.index_source = IndexSource::kAutoIndex;
  rect_draw.index_count = 3U;
  gpu.OnDraw(rect_draw);
  (void)gpu.Swap(0U, k_w, k_h);

  std::vector<std::uint8_t> rgba;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  const Metal4GraphicsStats st_rect = gpu.Stats();
  REQUIRE(st_rect.guest_mesh_shader_draws >= 1U);
  REQUIRE(st_rect.pipelines.compiled_guest_mesh_psos >= 1U);

  const auto c_tl = SamplePixel(rgba, k_w, 2U, 2U);
  const auto c_tr = SamplePixel(rgba, k_w, 61U, 2U);
  const auto c_bl = SamplePixel(rgba, k_w, 2U, 61U);
  const auto c_br = SamplePixel(rgba, k_w, 61U, 61U);
  CHECK(c_tl[0] <= 45U);
  CHECK(c_tl[1] <= 45U);
  CHECK(c_tr[0] >= 210U);
  CHECK(c_tr[1] <= 45U);
  CHECK(c_bl[0] <= 45U);
  CHECK(c_bl[1] >= 210U);
  // Extrapolated 4th corner (bottom-right) MUST be YELLOW (R >= 210, G >= 210, B <= 40)!
  CHECK(c_br[0] >= 210U);
  CHECK(c_br[1] >= 210U);
  CHECK(c_br[2] <= 45U);

  // --- Subtest B: Indexed 16-bit BE kQuadList via Guest Mesh Pipeline ---
  mode.set_cull_mode(CullMode::kNone);
  regs.Write(Register::kPaSuScModeCntl, mode.raw);
  constexpr std::uint32_t k_vb_quad = 0x00491000U;
  constexpr std::uint32_t k_ib_quad = 0x00492000U;
  const std::array<Vertex48B, 4U> quad_verts = {{
      {.pos = {-0.5F, 0.5F, 0.5F, 1.0F}, .pad = {0, 0, 0, 0}, .color = {0.0F, 0.0F, 1.0F, 1.0F}},
      {.pos = {0.5F, 0.5F, 0.5F, 1.0F}, .pad = {0, 0, 0, 0}, .color = {0.0F, 0.0F, 1.0F, 1.0F}},
      {.pos = {0.5F, -0.5F, 0.5F, 1.0F}, .pad = {0, 0, 0, 0}, .color = {0.0F, 0.0F, 1.0F, 1.0F}},
      {.pos = {-0.5F, -0.5F, 0.5F, 1.0F}, .pad = {0, 0, 0, 0}, .color = {0.0F, 0.0F, 1.0F, 1.0F}},
  }};
  write_be_48b(k_vb_quad, quad_verts);
  const std::array<std::uint16_t, 4U> quad_ib = {0U, 1U, 2U, 3U};
  for (std::size_t i = 0U; i < 4U; ++i) {
    xello::base::StoreBigEndian<std::uint16_t>(memory.TranslatePhysical(k_ib_quad) + (i * 2U),
                                               quad_ib[i]);
  }
  ConfigureVfc(regs, 1U, k_vb_quad, static_cast<std::uint32_t>(quad_verts.size() * 12U));

  DrawCallInfo quad_draw{};
  quad_draw.primitive_type = PrimitiveType::kQuadList;
  quad_draw.index_source = IndexSource::kDma;
  quad_draw.index_format = IndexFormat::kInt16;
  quad_draw.index_endian = Endian::k8in16;
  quad_draw.index_count = 4U;
  quad_draw.index_buffer_phys_addr = k_ib_quad;
  quad_draw.index_buffer_size_words = 2U;
  gpu.OnDraw(quad_draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(gpu.Stats().guest_mesh_shader_draws >= 2U);
  CHECK(SamplePixel(rgba, k_w, 32U, 32U)[2] >= 250U);
  CHECK(SamplePixel(rgba, k_w, 4U, 4U)[2] <= 5U);

  // --- Subtest C: Sized kPointList (PA_SU_POINT_SIZE = 16x16 px) + Point Sprite UVs ---
  gpu.OnShaderLoad(ShaderType::kPixel, 0x0010C000U, BuildPointCoordPsUcode());
  regs.SetFloat4Constant(256U, Float4{.x = 0.0F, .y = 0.0F, .z = 1.0F, .w = 1.0F});

  SqProgramCntl prog{};
  prog.set_param_gen(true);
  regs.Write(Register::kSqProgramCntl, prog.raw);
  SqContextMisc misc{};
  misc.set_param_gen_pos(1U);
  regs.Write(Register::kSqContextMisc, misc.raw);

  // PA_SU_POINT_SIZE is 12.4 fixed-point HALF-extent: half = 8 px -> 8 * 16 = 128 (diameter = 16).
  PaSuPointSize ps_reg{};
  ps_reg.set_width(128U);
  ps_reg.set_height(128U);
  regs.Write(Register::kPaSuPointSize, ps_reg.raw);
  PaSuPointMinMax pmm{};
  pmm.set_min_size(16U);   // 2 px min
  pmm.set_max_size(512U);  // 64 px max
  regs.Write(Register::kPaSuPointMinMax, pmm.raw);

  constexpr std::uint32_t k_vb_pt = 0x00493000U;
  const std::array<Vertex48B, 1U> pt_vert = {{
      {.pos = {0.0F, 0.0F, 0.5F, 1.0F}, .pad = {0, 0, 0, 0}, .color = {1.0F, 1.0F, 1.0F, 1.0F}},
  }};
  write_be_48b(k_vb_pt, pt_vert);
  ConfigureVfc(regs, 1U, k_vb_pt, 12U);

  DrawCallInfo pt_draw{};
  pt_draw.primitive_type = PrimitiveType::kPointList;
  pt_draw.index_source = IndexSource::kAutoIndex;
  pt_draw.index_count = 1U;
  gpu.OnDraw(pt_draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(gpu.Stats().guest_mesh_shader_draws >= 3U);

  // Center 16x16 sprite spans [24..40, 24..40]: corner (4,4) stays black; inside sprite has B=255,
  // R increases left->right and G increases top->bottom!
  const auto p_bg = SamplePixel(rgba, k_w, 4U, 4U);
  const auto p_s_tl = SamplePixel(rgba, k_w, 26U, 26U);
  const auto p_s_br = SamplePixel(rgba, k_w, 38U, 38U);
  CHECK(p_bg[2] <= 5U);
  CHECK(p_s_tl[2] >= 250U);
  CHECK(p_s_br[2] >= 250U);
  CHECK(p_s_br[0] > p_s_tl[0] + 100U);
  CHECK(p_s_br[1] > p_s_tl[1] + 100U);

  gpu.Shutdown();
}

// =============================================================================
// BUG-10 Audit Regression: FlushFrameLocked fence wait, MRT1 resolve reopen &
// OpenTitleShaderArchive PSO cache invalidation
// =============================================================================

TEST_CASE("Sprint 2 BUG-10: Idle wait_for_gpu fence coherence, MRT1 resolve reopen preserves RT0 "
          "& OpenTitleShaderArchive resets cached PSO",
          "[gpu][metal4][sprint2][d3d9][bug10]") {
  if (!RequireLiveMetal4Device()) {
    return;
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  constexpr std::uint32_t k_w = 64U;
  constexpr std::uint32_t k_h = 64U;

  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_readback_capture = true;
  cfg.start_command_processor_thread = false;
  cfg.enable_vblank_thread = false;
  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  // Build dual-MRT PS: exports r0 -> oC0 and c0 -> oC1!
  Sprint2UcodeBuilder ps_b;
  const std::uint32_t ps_a0 = ps_b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 0U, 0U},
  });
  (void)ps_b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 1U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 0U, 0U},
      .src_is_const = {true, true, false},
  });
  (void)ps_b.AddCf({.opcode = ucode::ControlFlowOpcode::kAlloc,
                    .alloc_type = ucode::AllocType::kInterpolators,
                    .alloc_size = 1U});
  (void)ps_b.AddCf({.opcode = ucode::ControlFlowOpcode::kExecEnd, .address = ps_a0, .count = 2U});

  gpu.OnShaderLoad(ShaderType::kVertex, 0x0010D000U, BuildPosColorVsUcode());
  gpu.OnShaderLoad(ShaderType::kPixel, 0x0010E000U, ps_b.Build());

  constexpr std::uint32_t k_vb_phys = 0x004A0000U;
  const std::array<VertexPosColor, 6U> quad = {{
      {.x = -1.0F, .y = -1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 0.0F, .a = 1.0F},
      {.x = 1.0F, .y = -1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 0.0F, .a = 1.0F},
      {.x = 1.0F, .y = 1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 0.0F, .a = 1.0F},
      {.x = -1.0F, .y = -1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 0.0F, .a = 1.0F},
      {.x = 1.0F, .y = 1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 0.0F, .a = 1.0F},
      {.x = -1.0F, .y = 1.0F, .z = 0.5F, .w = 1.0F, .r = 1.0F, .g = 0.0F, .b = 0.0F, .a = 1.0F},
  }};
  WriteBeVertices(memory, k_vb_phys, quad);

  auto& regs = gpu.command_processor()->register_file();
  ConfigureStandardRt(regs, k_w);
  // Configure MRT1 at non-overlapping eDRAM tile base 512 with GREEN via PS c0!
  RbColorInfo ci1{};
  ci1.set_color_base(512U);
  ci1.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
  regs.Write(Register::kRbColor1Info, ci1.raw);
  regs.SetFloat4Constant(256U, Float4{.x = 0.0F, .y = 1.0F, .z = 0.0F, .w = 1.0F});
  ConfigureVfc(regs, 0U, k_vb_phys, 48U);

  DrawCallInfo draw{};
  draw.primitive_type = PrimitiveType::kTriangleList;
  draw.index_source = IndexSource::kAutoIndex;
  draw.index_count = 6U;

  // 1. Render dual-MRT (RT0=RED, RT1=GREEN), flush async via Swap (leaves !IsFrameActive), then
  //    verify OnFlushPendingWork() waits on last_submitted_fence even when idle!
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE_FALSE(gpu.context()->IsFrameActive());
  gpu.OnFlushPendingWork();
  CHECK(gpu.context()->CompletedFenceValue() >= gpu.context()->LastSubmittedFenceValue());

  // 2. With active_render_encoder == nil, resolve MRT1 (copy_src_select=1) via
  //    ReopenTierARenderEncoderForResolveLocked: must resolve GREEN into guest RAM AND preserve
  //    RT0's primary `color_texture` (not clobber it to nil)!
  constexpr std::uint32_t k_mrt1_resolve_phys = 0x004B0000U;
  ResolveInfo res1{};
  res1.copy_control.set_copy_src_select(1U);
  res1.copy_control.set_copy_sample_select(CopySampleSelect::kSample0);
  res1.copy_control.set_copy_command(CopyCommand::kRaw);
  res1.copy_dest_base_phys = k_mrt1_resolve_phys;
  res1.copy_dest_pitch.set_copy_dest_pitch(k_w);
  res1.copy_dest_pitch.set_copy_dest_height(k_h);
  res1.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
  res1.copy_dest_info.set_copy_dest_endian(Endian::kNone);
  res1.copy_dest_info.set_copy_dest_array(false);
  res1.surface_info = regs.rb_surface_info();
  res1.source_color_info = ci1;
  gpu.OnResolve(res1);
  gpu.OnFlushPendingWork();

  const std::uint8_t* mrt1_ram = memory.TranslatePhysical(k_mrt1_resolve_phys);
  const std::size_t mid_off = static_cast<std::size_t>(TiledOffset2D(32U, 32U, k_w, 4U));
  CHECK(mrt1_ram[mid_off + 0U] <= 5U);
  CHECK(mrt1_ram[mid_off + 1U] >= 250U);  // MRT1 GREEN resolved cleanly!
  CHECK(mrt1_ram[mid_off + 2U] <= 5U);

  // Swap(0) fallback must STILL read back RT0 RED cleanly (proving color_texture != nil!).
  (void)gpu.Swap(0U, k_w, k_h);
  std::vector<std::uint8_t> rgba;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  const auto p_rt0 = SamplePixel(rgba, k_w, 32U, 32U);
  CHECK(p_rt0[0] >= 250U);
  CHECK(p_rt0[1] <= 5U);

  // 3. OpenTitleShaderArchive mid-session must clear cached PSO handles cleanly so the next draw
  //    re-binds fresh compiled PSOs with zero Metal validation errors!
  const std::filesystem::path tmp_arch_dir =
      std::filesystem::temp_directory_path() / "xello_bug10_archive_test";
  std::error_code ec;
  std::filesystem::remove_all(tmp_arch_dir, ec);
  REQUIRE(gpu.OpenTitleShaderArchive(0x584C0010U, tmp_arch_dir));
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(SamplePixel(rgba, k_w, 32U, 32U)[0] >= 250U);

  gpu.Shutdown();
  std::filesystem::remove_all(tmp_arch_dir, ec);
}

TEST_CASE("Sprint2 VBlank sets D1MODE_INT_STATUS (0x7FC86544) bit 0 and MMIO ack clears it",
          "[gpu][metal4][sprint2][d3d9][vblank]") {
  if (!RequireLiveMetal4Device()) {
    return;
  }

  constexpr std::uint32_t k_d1mode_int_status_mmio = 0x7FC86544U;
  constexpr std::uint32_t k_vblank_bit = 0x1U;

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  Metal4GraphicsConfig cfg{};
  cfg.default_width = 64U;
  cfg.default_height = 64U;
  cfg.enable_mmio_hooks = true;
  cfg.start_command_processor_thread = false;
  cfg.enable_vblank_thread = true;
  cfg.vblank_interval_us = 40000U;  // 40 ms: fast & race-free for test verification
  cfg.enable_async_specialization = false;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  // Verify initial state before first VBlank tick (40 ms away): bit 0 must be 0.
  std::uint32_t status = 0xFFFFFFFFU;
  REQUIRE(memory.mmio_registry().Read32(k_d1mode_int_status_mmio, &status));
  CHECK((status & k_vblank_bit) == 0U);

  std::mutex cb_mutex;
  std::condition_variable cb_cv;
  std::uint32_t vblank_events = 0U;
  std::uint32_t status_in_callback = 0U;

  gpu.SetInterruptCallback([&](std::uint32_t source, std::uint32_t /*cpu_mask*/) {
    if (source != vblank_interrupt_source) {
      return;
    }
    std::uint32_t observed = 0U;
    (void)memory.mmio_registry().Read32(k_d1mode_int_status_mmio, &observed);
    {
      std::scoped_lock lock(cb_mutex);
      status_in_callback = observed;
      ++vblank_events;
    }
    cb_cv.notify_all();
  });

  auto wait_for_tick = [&](std::uint32_t target_tick) {
    std::unique_lock lock(cb_mutex);
    return cb_cv.wait_for(lock, std::chrono::seconds(2),
                          [&]() { return vblank_events >= target_tick; });
  };

  // Tick 1: bit 0 must be set BEFORE callback fires, remain set for async DPCs, and clear on W1C
  // write (0x1).
  REQUIRE(wait_for_tick(1U));
  {
    std::scoped_lock lock(cb_mutex);
    CHECK((status_in_callback & k_vblank_bit) == k_vblank_bit);
  }
  REQUIRE(memory.mmio_registry().Read32(k_d1mode_int_status_mmio, &status));
  CHECK((status & k_vblank_bit) == k_vblank_bit);

  REQUIRE(memory.mmio_registry().Write32(k_d1mode_int_status_mmio, 0x1U));
  REQUIRE(memory.mmio_registry().Read32(k_d1mode_int_status_mmio, &status));
  CHECK((status & k_vblank_bit) == 0U);

  // Tick 2: next VBlank re-arms bit 0, and Avivo VBLANK_ACK write (0x10) clears bit 0.
  REQUIRE(wait_for_tick(2U));
  REQUIRE(memory.mmio_registry().Read32(k_d1mode_int_status_mmio, &status));
  CHECK((status & k_vblank_bit) == k_vblank_bit);

  REQUIRE(memory.mmio_registry().Write32(k_d1mode_int_status_mmio, 0x10U));
  REQUIRE(memory.mmio_registry().Read32(k_d1mode_int_status_mmio, &status));
  CHECK((status & k_vblank_bit) == 0U);

  // Tick 3: next VBlank re-arms bit 0, and clear-to-0 write (0x0) clears bit 0.
  REQUIRE(wait_for_tick(3U));
  REQUIRE(memory.mmio_registry().Read32(k_d1mode_int_status_mmio, &status));
  CHECK((status & k_vblank_bit) == k_vblank_bit);

  REQUIRE(memory.mmio_registry().Write32(k_d1mode_int_status_mmio, 0x0U));
  REQUIRE(memory.mmio_registry().Read32(k_d1mode_int_status_mmio, &status));
  CHECK((status & k_vblank_bit) == 0U);

  gpu.SetInterruptCallback({});
  gpu.Shutdown();
}

}  // namespace xello::gpu::metal4
