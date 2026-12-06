// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "presentation/present_types.h"
#include "xello/base/bit_ops.h"
#include "xello/base/cvar.h"
#include "xello/gpu/common/command_processor.h"
#include "xello/gpu/common/edram_math.h"
#include "xello/gpu/common/pm4.h"
#include "xello/gpu/common/registers.h"
#include "xello/gpu/common/texture_tiling.h"
#include "xello/gpu/metal4/edram_manager.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/gpu/metal4/metalfx_presenter.h"
#include "xello/gpu/metal4/pipeline_cache.h"
#include "xello/gpu/metal4/texture_cache.h"
#include "xello/gpu/ucode/msl4_emitter.h"
#include "xello/gpu/ucode/ucode.h"
#include "xello/memory/memory.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include <malloc/malloc.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <span>
#include <string_view>
#include <thread>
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

class Sprint3UcodeBuilder {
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

  std::uint32_t AddTFetch(const ucode::TextureFetchInstruction& tf) {
    const auto idx = static_cast<std::uint32_t>(body_.size());
    body_.push_back(ucode::EncodeTextureFetch(tf));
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

// VS: pulls float4 pos @ offset 0 and float4 color/uv @ offset 4 (stride 8 dwords).
[[nodiscard]] std::vector<std::uint32_t> BuildPosColorVsUcode(std::uint8_t fetch_slot = 0U) {
  Sprint3UcodeBuilder b;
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
      .stride = 8U,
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
      .stride = 8U,
      .offset = 4,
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

// VS: pulls packed 3-component float3 pos @ offset 0 (stride 6 dwords, triggers RGB32Float
// texture_buffer vfetch!) and float2 color_rg @ offset 4 (stride 6 dwords) from fetch_slot 95.
[[nodiscard]] std::vector<std::uint32_t> BuildRgb32FloatRingVsUcode() {
  Sprint3UcodeBuilder b;
  const std::uint8_t c_idx = 95U / 3U;
  const std::uint8_t c_sel = 95U % 3U;
  const std::uint32_t f0 = b.AddVFetch(ucode::VertexFetchInstruction{
      .opcode = ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 1U,
      .dst_swiz = 0xA88U,  // x, y, z, 1.0
      .const_index = c_idx,
      .const_index_sel = c_sel,
      .format = ucode::VertexFormat::k32_32_32Float,
      .is_mini_fetch = false,
      .stride = 6U,
      .offset = 0,
  });
  (void)b.AddVFetch(ucode::VertexFetchInstruction{
      .opcode = ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 2U,
      .dst_swiz = 0xA48U,  // x, y, 0.0, 1.0
      .const_index = c_idx,
      .const_index_sel = c_sel,
      .format = ucode::VertexFormat::k32_32Float,
      .is_mini_fetch = true,
      .stride = 6U,
      .offset = 4,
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

// VS with vertex memexport (writes pos -> eM0 at index 0) + position export for CullMode testing.
[[nodiscard]] std::vector<std::uint32_t> BuildMemExportPosColorVsUcode() {
  Sprint3UcodeBuilder b;
  const std::uint32_t f0 = b.AddVFetch(ucode::VertexFetchInstruction{
      .opcode = ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 1U,
      .dst_swiz = 0x688U,
      .const_index = 0U,
      .const_index_sel = 0U,
      .format = ucode::VertexFormat::k32_32_32_32Float,
      .is_mini_fetch = false,
      .stride = 8U,
      .offset = 0,
  });
  (void)b.AddVFetch(ucode::VertexFetchInstruction{
      .opcode = ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 2U,
      .dst_swiz = 0x688U,
      .const_index = 0U,
      .const_index_sel = 0U,
      .format = ucode::VertexFormat::k32_32_32_32Float,
      .is_mini_fetch = true,
      .stride = 8U,
      .offset = 4,
  });
  const std::uint32_t ea_alu = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kAdd,
      .vector_dest = 32U,  // eA
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 0U, 0U},
      .src_is_const = {false, true, false},
  });
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,  // eM0 (inside AllocType::kMemory)
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {2U, 2U, 0U},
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
                 .alloc_type = ucode::AllocType::kMemory,
                 .alloc_size = 0U});
  (void)b.AddCf({.opcode = ucode::ControlFlowOpcode::kExec, .address = ea_alu, .count = 2U});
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

[[nodiscard]] std::vector<std::uint32_t> BuildPassThroughPsUcode() {
  Sprint3UcodeBuilder b;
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

[[nodiscard]] std::vector<std::uint32_t> BuildSampleTex2DPsUcode(std::uint8_t tex_slot = 0U) {
  Sprint3UcodeBuilder b;
  const std::uint32_t tf0 = b.AddTFetch(ucode::TextureFetchInstruction{
      .opcode = ucode::FetchOpcode::kTextureFetch,
      .src_reg = 0U,
      .src_swiz = 0x24U,
      .dst_reg = 1U,
      .dst_swiz = 0x688U,
      .const_index = tex_slot,
      .dimension = ucode::TextureDimension::k2D,
      .use_computed_lod = true,
  });
  const std::uint32_t alu = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
  });
  (void)b.AddCf(
      {.opcode = ucode::ControlFlowOpcode::kExec, .address = tf0, .count = 1U, .serialize = 0x1U});
  (void)b.AddCf({.opcode = ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = ucode::AllocType::kInterpolators,
                 .alloc_size = 0U});
  (void)b.AddCf({.opcode = ucode::ControlFlowOpcode::kExecEnd, .address = alu, .count = 1U});
  return b.Build();
}

struct VertexPosColor4 {
  float px = 0.0F;
  float py = 0.0F;
  float pz = 0.0F;
  float pw = 1.0F;
  float r = 0.0F;
  float g = 0.0F;
  float b = 0.0F;
  float a = 1.0F;

  constexpr VertexPosColor4(float x, float y, float z, float w, float cr, float cg, float cb,
                            float ca) noexcept
      : px(x), py(y), pz(z), pw(w), r(cr), g(cg), b(cb), a(ca) {}
};

void WriteBeVertices(xello::memory::Memory& mem, std::uint32_t phys_addr,
                     std::span<const VertexPosColor4> verts) {
  auto* dst = reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(phys_addr));
  std::size_t w = 0U;
  for (const auto& v : verts) {
    const float vals[8] = {v.px, v.py, v.pz, v.pw, v.r, v.g, v.b, v.a};
    for (float f : vals) {
      dst[w++] = GpuEndianSwap32(std::bit_cast<std::uint32_t>(f), Endian::k8in32);
    }
  }
}

void ConfigureVfc(RegisterFile& regs, std::uint32_t slot, std::uint32_t phys_addr,
                  std::uint32_t size_dwords, Endian endian) {
  VertexFetchConstant vfc{};
  vfc.words[0] = (phys_addr & ~0x3U) | 3U;
  vfc.words[1] = static_cast<std::uint32_t>(endian) | ((size_dwords & 0x00FFFFFFU) << 2U);
  regs.SetVertexFetchConstant(slot, vfc);
}

void ConfigureStandardPassState(RegisterFile& regs, std::uint32_t w, std::uint32_t h,
                                std::uint32_t color_base = 0U, std::uint32_t depth_base = 512U) {
  RbSurfaceInfo si{};
  si.set_surface_pitch(w);
  si.set_msaa_samples(MsaaSamples::k1X);
  regs.Write(Register::kRbSurfaceInfo, si.raw);

  RbColorInfo ci{};
  ci.set_color_base(color_base);
  ci.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
  regs.Write(Register::kRbColorInfo, ci.raw);

  RbDepthInfo di{};
  di.set_depth_base(depth_base);
  di.set_depth_format(DepthRenderTargetFormat::kD24S8);
  regs.Write(Register::kRbDepthInfo, di.raw);

  RbModeControl mc{};
  mc.set_edram_mode(EdramMode::kColorDepth);
  regs.Write(Register::kRbModeControl, mc.raw);

  RbColorMask cm{};
  cm.set_write_mask(0U, 0xFU);
  regs.Write(Register::kRbColorMask, cm.raw);

  regs.Write(Register::kRbClearColor, 0x00000000U);

  PaClVteCntl vte{};
  vte.set_vport_x_scale_ena(true);
  vte.set_vport_x_offset_ena(true);
  vte.set_vport_y_scale_ena(true);
  vte.set_vport_y_offset_ena(true);
  vte.set_vport_z_scale_ena(true);
  vte.set_vport_z_offset_ena(true);
  vte.set_vtx_w0_fmt(true);
  regs.Write(Register::kPaClVteCntl, vte.raw);

  PaClClipCntl clip{};
  clip.set_dx_clip_space_def(true);
  regs.Write(Register::kPaClClipCntl, clip.raw);

  regs.WriteFloat(Register::kPaClVportXScale, static_cast<float>(w) * 0.5F);
  regs.WriteFloat(Register::kPaClVportXOffset, static_cast<float>(w) * 0.5F);
  regs.WriteFloat(Register::kPaClVportYScale, -static_cast<float>(h) * 0.5F);
  regs.WriteFloat(Register::kPaClVportYOffset, static_cast<float>(h) * 0.5F);
  regs.WriteFloat(Register::kPaClVportZScale, 1.0F);
  regs.WriteFloat(Register::kPaClVportZOffset, 0.0F);
}

[[nodiscard]] std::array<std::uint8_t, 4U> SampleRgba8(const std::vector<std::uint8_t>& rgba,
                                                       std::uint32_t w, std::uint32_t x,
                                                       std::uint32_t y) noexcept {
  const std::size_t off = (static_cast<std::size_t>(y) * w + x) * 4U;
  return {rgba[off + 0U], rgba[off + 1U], rgba[off + 2U], rgba[off + 3U]};
}

[[nodiscard]] TextureFetchConstant MakeTexFetch2D(
    std::uint32_t phys_addr, std::uint32_t width, std::uint32_t height, TextureFormat fmt,
    Endian endian, bool tiled, std::uint32_t swizzle12 = 0x688U,
    TextureSign sx = TextureSign::kUnsigned, TextureSign sy = TextureSign::kUnsigned,
    TextureSign sz = TextureSign::kUnsigned, TextureSign sw = TextureSign::kUnsigned,
    std::uint32_t clamp_xy = 2U, std::uint32_t filter = 0U, std::uint32_t mip_max = 0U,
    std::uint32_t border_color = 0U, bool stacked = false, std::uint32_t depth_slices = 1U) {
  TextureFetchConstant tfc{};
  tfc.words[0] = 2U | (static_cast<std::uint32_t>(sx) << 2U) |
                 (static_cast<std::uint32_t>(sy) << 4U) | (static_cast<std::uint32_t>(sz) << 6U) |
                 (static_cast<std::uint32_t>(sw) << 8U) | ((clamp_xy & 7U) << 10U) |
                 ((clamp_xy & 7U) << 13U) | ((clamp_xy & 7U) << 16U) | (tiled ? (1U << 31U) : 0U);
  tfc.words[1] = (static_cast<std::uint32_t>(fmt) & 0x3FU) |
                 ((static_cast<std::uint32_t>(endian) & 3U) << 6U) | (stacked ? (1U << 10U) : 0U) |
                 (phys_addr & 0xFFFFF000U);
  if (stacked && depth_slices > 1U) {
    tfc.words[2] = ((width - 1U) & 0x1FFFU) | (((height - 1U) & 0x1FFFU) << 13U) |
                   (((depth_slices - 1U) & 0x3FU) << 26U);
  } else {
    tfc.words[2] = ((width - 1U) & 0x1FFFU) | (((height - 1U) & 0x1FFFU) << 13U);
  }
  tfc.words[3] = PackTextureFetchSwizzle(swizzle12) | ((filter & 3U) << 19U) |
                 ((filter & 3U) << 21U) | ((filter & 3U) << 23U);
  tfc.words[4] = ((mip_max & 0xFU) << 6U);
  tfc.words[5] = (border_color & 3U) | (static_cast<std::uint32_t>(TextureDimension::k2D) << 9U);
  return tfc;
}

}  // namespace

// =============================================================================
// Sprint #3 Test 1: Immediate Indices + Tier-B ROV Guest Mesh Draws (Rect & Quad)
// =============================================================================
TEST_CASE("Sprint 3 Part 1: Guest Mesh IndexSource::kImmediate & Tier-B ROV Rect/Quad Draws",
          "[gpu][metal4][sprint3][rov]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  constexpr std::uint32_t k_w = 64U;
  constexpr std::uint32_t k_h = 64U;

  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_readback_capture = true;
  cfg.enable_tier_b_rov = true;
  cfg.enable_mesh_pipelines = true;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  RegisterFile& regs = gpu.command_processor()->register_file();
  ConfigureStandardPassState(regs, k_w, k_h);

  const auto vs = BuildPosColorVsUcode(0U);
  const auto ps = BuildPassThroughPsUcode();
  gpu.OnShaderLoad(ShaderType::kVertex, 0x1000U, vs);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x2000U, ps);

  // Vertex buffer containing:
  //   [0..2]: Top-left rect (v0=(-1,1), v1=(0,1), v2=(-1,0)) -> extrapolated v3=(0,0) in RED
  //   [3..6]: Bottom-right quad ((0,0), (1,0), (1,-1), (0,-1)) in GREEN
  constexpr std::uint32_t k_vb_phys = 0x00400000U;
  const std::array<VertexPosColor4, 7U> verts = {{
      // RectList (left half, top half) -> RED
      {-1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {0.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {-1.0F, 0.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      // QuadList (right half, bottom half) -> GREEN
      {0.0F, 0.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, 0.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {0.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
  }};
  WriteBeVertices(memory, k_vb_phys, verts);
  ConfigureVfc(regs, 0U, k_vb_phys, static_cast<std::uint32_t>(verts.size() * 8U), Endian::k8in32);

  // 1A: Tier-A kRectangleList with IndexSource::kImmediate (16-bit endian-swapped inline indices).
  {
    const std::uint16_t i0 = GpuEndianSwap16(0U, Endian::k8in16);
    const std::uint16_t i1 = GpuEndianSwap16(1U, Endian::k8in16);
    const std::uint16_t i2 = GpuEndianSwap16(2U, Endian::k8in16);
    const std::array<std::uint32_t, 2U> imm16 = {
        static_cast<std::uint32_t>(i0) | (static_cast<std::uint32_t>(i1) << 16U),
        static_cast<std::uint32_t>(i2),
    };
    DrawCallInfo draw{};
    draw.primitive_type = PrimitiveType::kRectangleList;
    draw.index_source = IndexSource::kImmediate;
    draw.index_format = IndexFormat::kInt16;
    draw.index_endian = Endian::k8in16;
    draw.index_count = 3U;
    draw.inline_indices = imm16;
    gpu.OnDraw(draw);
  }

  // 1B: Tier-A kQuadList with IndexSource::kImmediate (32-bit inline indices).
  {
    const std::array<std::uint32_t, 4U> imm32 = {
        GpuEndianSwap32(3U, Endian::k8in32),
        GpuEndianSwap32(4U, Endian::k8in32),
        GpuEndianSwap32(5U, Endian::k8in32),
        GpuEndianSwap32(6U, Endian::k8in32),
    };
    DrawCallInfo draw{};
    draw.primitive_type = PrimitiveType::kQuadList;
    draw.index_source = IndexSource::kImmediate;
    draw.index_format = IndexFormat::kInt32;
    draw.index_endian = Endian::k8in32;
    draw.index_count = 4U;
    draw.inline_indices = imm32;
    gpu.OnDraw(draw);
  }

  (void)gpu.Swap(0U, k_w, k_h);
  std::vector<std::uint8_t> rgba;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(gpu.Stats().guest_mesh_shader_draws >= 2U);

  // Top-left rect corner (16,16) & extrapolated v3 corner (28,28) must be RED!
  const auto p_tl = SampleRgba8(rgba, k_w, 16U, 16U);
  const auto p_v3 = SampleRgba8(rgba, k_w, 28U, 28U);
  CHECK(p_tl[0] >= 250U);
  CHECK(p_tl[1] <= 5U);
  CHECK(p_v3[0] >= 250U);
  CHECK(p_v3[1] <= 5U);

  // Bottom-right quad (48,48) must be GREEN!
  const auto p_br = SampleRgba8(rgba, k_w, 48U, 48U);
  CHECK(p_br[0] <= 5U);
  CHECK(p_br[1] >= 250U);

  // 1C: Tier-B ROV guest mesh draws (force overlap between color_base=0 & depth_base=0 so
  //     EdramTierPolicy escalates to Tier-B ROV, mirroring Forza 4 Disc 2!).
  ConfigureStandardPassState(regs, k_w, k_h, /*color_base=*/0U, /*depth_base=*/0U);
  RbDepthControl dc{};
  dc.set_z_enable(true);
  dc.set_z_write_enable(true);
  dc.set_z_func(CompareFunction::kAlways);
  regs.Write(Register::kRbDepthControl, dc.raw);

  {
    const std::array<std::uint32_t, 4U> imm_rect = {0U, 1U, 2U, 0U};
    DrawCallInfo rect_draw{};
    rect_draw.primitive_type = PrimitiveType::kRectangleList;
    rect_draw.index_source = IndexSource::kImmediate;
    rect_draw.index_format = IndexFormat::kInt32;
    rect_draw.index_endian = Endian::kNone;
    rect_draw.index_count = 3U;
    rect_draw.inline_indices = std::span<const std::uint32_t>(imm_rect.data(), 3U);
    gpu.OnDraw(rect_draw);

    const std::array<std::uint32_t, 4U> imm_quad = {3U, 4U, 5U, 6U};
    DrawCallInfo quad_draw{};
    quad_draw.primitive_type = PrimitiveType::kQuadList;
    quad_draw.index_source = IndexSource::kImmediate;
    quad_draw.index_format = IndexFormat::kInt32;
    quad_draw.index_endian = Endian::kNone;
    quad_draw.index_count = 4U;
    quad_draw.inline_indices = imm_quad;
    gpu.OnDraw(quad_draw);
  }

  constexpr std::uint32_t k_rov_resolve_phys = 0x00500000U;
  ResolveInfo res{};
  res.copy_control.set_copy_src_select(0U);
  res.copy_control.set_copy_sample_select(CopySampleSelect::kSample0);
  res.copy_control.set_copy_command(CopyCommand::kRaw);
  res.copy_dest_base_phys = k_rov_resolve_phys;
  res.copy_dest_pitch.set_copy_dest_pitch(k_w);
  res.copy_dest_pitch.set_copy_dest_height(k_h);
  res.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
  res.copy_dest_info.set_copy_dest_endian(Endian::kNone);
  res.copy_dest_info.set_copy_dest_array(false);
  res.surface_info = regs.rb_surface_info();
  res.source_color_info = regs.rb_color_info(0U);
  res.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
  gpu.OnResolve(res);
  gpu.OnFlushPendingWork();

  const Metal4GraphicsStats st = gpu.Stats();
  CHECK(st.tier_b_passes >= 1U);
  CHECK(st.guest_mesh_shader_draws >= 4U);

  const std::uint8_t* rov_ram = memory.TranslatePhysical(k_rov_resolve_phys);
  const auto off_v3 = static_cast<std::size_t>(TiledOffset2D(28U, 28U, k_w, 4U));
  const auto off_br = static_cast<std::size_t>(TiledOffset2D(48U, 48U, k_w, 4U));
  CHECK(rov_ram[off_v3 + 0U] >= 250U);  // Extrapolated rect corner RED in Tier-B ROV!
  CHECK(rov_ram[off_v3 + 1U] <= 5U);
  CHECK(rov_ram[off_br + 0U] <= 5U);
  CHECK(rov_ram[off_br + 1U] >= 250U);  // QuadList GREEN in Tier-B ROV!

  gpu.Shutdown();
}

// =============================================================================
// Sprint #3 Test 2 (D3D9-GAP-08): YUY2/UYVY 4:2:2, Precision Formats, 2D Array
// =============================================================================
TEST_CASE("Sprint 3 Part 2 (D3D9-GAP-08): YUY2/UYVY, 16-bit/Depth/AS_16/Signed & 2D Array",
          "[gpu][metal4][sprint3][texture]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  constexpr std::uint32_t k_w = 32U;
  constexpr std::uint32_t k_h = 32U;
  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_readback_capture = true;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  auto* ctx = gpu.context();
  auto* tc = gpu.texture_cache();
  auto* bt = gpu.barrier_tracker();
  RegisterFile& regs = gpu.command_processor()->register_file();

  // 2A: Verify exact host MTLPixelFormat mapping across D3D9-GAP-08 formats.
  struct FormatExpect {
    TextureFormat fmt;
    TextureSign sign;
    MTLPixelFormat expected;

    constexpr FormatExpect(TextureFormat f, TextureSign s, MTLPixelFormat e) noexcept
        : fmt(f), sign(s), expected(e) {}
  };
  const std::array<FormatExpect, 12U> checks = {{
      {TextureFormat::k_24_8, TextureSign::kUnsigned, MTLPixelFormatRG32Float},
      {TextureFormat::k_24_8_FLOAT, TextureSign::kUnsigned, MTLPixelFormatRG32Float},
      {TextureFormat::k_16, TextureSign::kUnsigned, MTLPixelFormatR16Unorm},
      {TextureFormat::k_16, TextureSign::kSigned, MTLPixelFormatR16Float},
      {TextureFormat::k_16_16, TextureSign::kUnsigned, MTLPixelFormatRG16Unorm},
      {TextureFormat::k_16_16_16_16, TextureSign::kUnsigned, MTLPixelFormatRGBA16Unorm},
      {TextureFormat::k_16_16_16_16, TextureSign::kGamma, MTLPixelFormatRGBA16Float},
      {TextureFormat::k_8_8_8_8_AS_16_16_16_16, TextureSign::kGamma, MTLPixelFormatRGBA16Float},
      {TextureFormat::k_2_10_10_10_AS_16_16_16_16, TextureSign::kGamma, MTLPixelFormatRGBA16Float},
      {TextureFormat::k_2_10_10_10, TextureSign::kSigned, MTLPixelFormatRGBA16Float},
      {TextureFormat::k_8, TextureSign::kSigned, MTLPixelFormatR8Snorm},
      {TextureFormat::k_8_8, TextureSign::kSigned, MTLPixelFormatRG8Snorm},
  }};

  REQUIRE(ctx->BeginFrame());
  bt->BeginCommandBuffer();
  for (std::size_t i = 0U; i < checks.size(); ++i) {
    const std::uint32_t phys = 0x00600000U + static_cast<std::uint32_t>(i * 0x10000U);
    const TextureFetchConstant tfc =
        MakeTexFetch2D(phys, 16U, 16U, checks[i].fmt, Endian::kNone, false, 0x688U, checks[i].sign,
                       checks[i].sign, checks[i].sign, checks[i].sign);
    const TextureResolveResult res = tc->ResolveTexture(tfc, bt);
    REQUIRE(res.ok);
    CHECK(res.host_pixel_format == static_cast<std::uint32_t>(checks[i].expected));
  }

  // 2B: MTLTextureType2DArray (`stacked == 1` with `depth_stack == 3`).
  constexpr std::uint32_t k_arr_phys = 0x00780000U;
  const TextureFetchConstant arr_tfc =
      MakeTexFetch2D(k_arr_phys, 16U, 16U, TextureFormat::k_8_8_8_8, Endian::kNone, false, 0x688U,
                     TextureSign::kUnsigned, TextureSign::kUnsigned, TextureSign::kUnsigned,
                     TextureSign::kUnsigned, 2U, 0U, 0U, 0U, /*stacked=*/true, /*depth_slices=*/3U);
  const TextureResolveResult arr_res = tc->ResolveTexture(arr_tfc, bt);
  REQUIRE(arr_res.ok);
  CHECK(arr_res.is_2d_array);
  CHECK(arr_res.depth == 3U);

  bt->EndCommandBuffer();
  const std::uint64_t f0 = ctx->EndAndCommitFrame();
  REQUIRE(ctx->WaitForFence(f0, 5000U));

  // 2C: Live GPU draw sampling YUY2 (0x0B) & UYVY (0x0C) 4:2:2 macro-pixels.
  //     Write 2x1 macro-pixels: Cr=200, Y0=60, Cb=100, Y1=220 across a 32x32 texture.
  constexpr std::uint32_t k_yuy2_phys = 0x00800000U;
  constexpr std::uint32_t k_uyvy_phys = 0x00820000U;
  // YUY2 (k_Cr_Y1_Cb_Y0_REP): Cr[31:24]=200, Y1[23:16]=220, Cb[15:8]=100, Y0[7:0]=60
  const std::uint32_t yuy2_word = (200U << 24U) | (220U << 16U) | (100U << 8U) | 60U;
  // UYVY (k_Y1_Cr_Y0_Cb_REP): Y1[31:24]=220, Cr[23:16]=200, Y0[15:8]=60, Cb[7:0]=100
  const std::uint32_t uyvy_word = (220U << 24U) | (200U << 16U) | (60U << 8U) | 100U;
  auto* yuy2_dst = reinterpret_cast<std::uint32_t*>(memory.TranslatePhysical(k_yuy2_phys));
  auto* uyvy_dst = reinterpret_cast<std::uint32_t*>(memory.TranslatePhysical(k_uyvy_phys));
  // Pitch for 32-wide linear 4:2:2 (16 macro-pixels/row, 256B aligned -> 64 uint32s/row).
  for (std::uint32_t y = 0U; y < k_h; ++y) {
    for (std::uint32_t mx = 0U; mx < 64U; ++mx) {
      yuy2_dst[y * 64U + mx] = yuy2_word;
      uyvy_dst[y * 64U + mx] = uyvy_word;
    }
  }
  memory.dirty_tracker().MarkRangeDirty(k_yuy2_phys, 0x10000U);
  memory.dirty_tracker().MarkRangeDirty(k_uyvy_phys, 0x10000U);

  ConfigureStandardPassState(regs, k_w, k_h);
  const auto vs = BuildPosColorVsUcode(0U);
  // Use texture fetch slot 1 (dwords 6..11), disjoint from vf0 (dwords 0..1) in unified Xenos
  // 192-dword fetch-constant storage.
  const auto ps = BuildSampleTex2DPsUcode(1U);
  gpu.OnShaderLoad(ShaderType::kVertex, 0x1000U, vs);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x2000U, ps);

  // Fullscreen quad with UV (0,0)->(1,1) sampled with point filter so even x reads Y0 and odd x
  // reads Y1.
  constexpr std::uint32_t k_vb_phys = 0x00410000U;
  const std::array<VertexPosColor4, 6U> quad = {{
      {-1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {1.0F, -1.0F, 0.5F, 1.0F, 1.0F, 1.0F, 0.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
  }};
  WriteBeVertices(memory, k_vb_phys, quad);
  ConfigureVfc(regs, 0U, k_vb_phys, static_cast<std::uint32_t>(quad.size() * 8U), Endian::k8in32);

  DrawCallInfo draw{};
  draw.primitive_type = PrimitiveType::kTriangleList;
  draw.index_source = IndexSource::kAutoIndex;
  draw.index_count = 6U;

  for (const auto& [phys, fmt] : std::array<std::pair<std::uint32_t, TextureFormat>, 2U>{{
           {k_yuy2_phys, TextureFormat::k_Cr_Y1_Cb_Y0_REP},
           {k_uyvy_phys, TextureFormat::k_Y1_Cr_Y0_Cb_REP},
       }}) {
    const TextureFetchConstant tfc =
        MakeTexFetch2D(phys, k_w, k_h, fmt, Endian::kNone, false, 0x688U);
    regs.SetTextureFetchConstant(1U, tfc);
    gpu.OnDraw(draw);
    (void)gpu.Swap(0U, k_w, k_h);
    std::vector<std::uint8_t> rgba;
    REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
    const auto p_even = SampleRgba8(rgba, k_w, 4U, 4U);
    const auto p_odd = SampleRgba8(rgba, k_w, 5U, 4U);
    // R=Cr(200), G=Y0(60) on even / Y1(220) on odd, B=Cb(100), A=255
    CHECK(std::abs(static_cast<int>(p_even[0]) - 200) <= 2);
    CHECK(std::abs(static_cast<int>(p_even[1]) - 60) <= 2);
    CHECK(std::abs(static_cast<int>(p_even[2]) - 100) <= 2);
    CHECK(std::abs(static_cast<int>(p_odd[0]) - 200) <= 2);
    CHECK(std::abs(static_cast<int>(p_odd[1]) - 220) <= 2);
    CHECK(std::abs(static_cast<int>(p_odd[2]) - 100) <= 2);
  }

  gpu.Shutdown();
}

// =============================================================================
// Sprint #3 Test 3 (D3D9-GAP-09/12/14): Hardware Occlusion Queries, Edge
// Rasterizer States, Full RGB* vfetch Mapping & 2 MiB Ring Staging
// =============================================================================
TEST_CASE(
    "Sprint 3 Part 3 (D3D9-GAP-09/12/14): VizQuery/ZPD, CullFrontAndBack, Strip 0xFFFF & RGB*",
    "[gpu][metal4][sprint3]") {
  // 3A: Verify [GPU-NEW-01] strict 3-component RGB32Float vfetch mapping (1/2/4-component formats
  //     must return MTLPixelFormatInvalid == 0 so they never alias 3-component strides).
  {
    const auto check_fmt = [](ucode::VertexFormat vf, bool is_signed, bool is_norm,
                              MTLPixelFormat expected_fmt, std::uint32_t expected_bytes) {
      ucode::RgbVFetchBinding b{};
      b.format = vf;
      b.is_signed = is_signed;
      b.is_normalized = is_norm;
      const RgbVFetchFormatInfo info = InspectRgbVFetchFormat(b);
      CHECK(info.mtl_pixel_format == static_cast<std::uint32_t>(expected_fmt));
      CHECK(info.element_bytes == expected_bytes);
    };
    check_fmt(ucode::VertexFormat::k32_32_32Float, false, false, MTLPixelFormatRGB32Float, 12U);
    check_fmt(ucode::VertexFormat::k8, false, true, MTLPixelFormatInvalid, 0U);
    check_fmt(ucode::VertexFormat::k8_8, false, true, MTLPixelFormatInvalid, 0U);
    check_fmt(ucode::VertexFormat::k8_8_8_8, false, true, MTLPixelFormatInvalid, 0U);
    check_fmt(ucode::VertexFormat::k16_16_16_16, false, true, MTLPixelFormatInvalid, 0U);
    check_fmt(ucode::VertexFormat::k16_16_16_16Float, false, false, MTLPixelFormatInvalid, 0U);
    check_fmt(ucode::VertexFormat::k32_32_32_32, false, false, MTLPixelFormatInvalid, 0U);
    check_fmt(ucode::VertexFormat::k32_32_32_32Float, false, false, MTLPixelFormatInvalid, 0U);
  }

  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  constexpr std::uint32_t k_w = 64U;
  constexpr std::uint32_t k_h = 64U;
  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_readback_capture = true;
  cfg.enable_tier_b_rov = false;
  cfg.enable_rgb_vfetch_texture_buffers = true;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  RegisterFile& regs = gpu.command_processor()->register_file();
  ConfigureStandardPassState(regs, k_w, k_h);

  const auto vs = BuildPosColorVsUcode(0U);
  const auto ps = BuildPassThroughPsUcode();
  gpu.OnShaderLoad(ShaderType::kVertex, 0x1000U, vs);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x2000U, ps);

  // Near quad (z=0.25, covers center 32x32 = 1024 pixels) + Far occluded quad (z=0.75, same area).
  constexpr std::uint32_t k_vb_phys = 0x00420000U;
  const std::array<VertexPosColor4, 12U> quads = {{
      // Near blocker / visible quad [0..5]
      {-0.5F, 0.5F, 0.25F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {0.5F, 0.5F, 0.25F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {-0.5F, -0.5F, 0.25F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {0.5F, 0.5F, 0.25F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {0.5F, -0.5F, 0.25F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {-0.5F, -0.5F, 0.25F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      // Far occluded quad [6..11]
      {-0.5F, 0.5F, 0.75F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {0.5F, 0.5F, 0.75F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {-0.5F, -0.5F, 0.75F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {0.5F, 0.5F, 0.75F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {0.5F, -0.5F, 0.75F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {-0.5F, -0.5F, 0.75F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
  }};
  WriteBeVertices(memory, k_vb_phys, quads);
  ConfigureVfc(regs, 0U, k_vb_phys, static_cast<std::uint32_t>(quads.size() * 8U), Endian::k8in32);

  RbDepthControl dc{};
  dc.set_z_enable(true);
  dc.set_z_write_enable(true);
  dc.set_z_func(CompareFunction::kLess);
  regs.Write(Register::kRbDepthControl, dc.raw);

  // 3B: Live hardware PM4_VIZ_QUERY: visible quad -> ~1024 samples; occluded quad -> exact 0!
  constexpr std::uint32_t k_viz_vis_phys = 0x00520000U;
  constexpr std::uint32_t k_viz_occ_phys = 0x00520100U;
  std::memset(memory.TranslatePhysical(k_viz_vis_phys), 0, 16U);
  std::memset(memory.TranslatePhysical(k_viz_occ_phys), 0, 16U);

  DrawCallInfo draw_near{};
  draw_near.primitive_type = PrimitiveType::kTriangleList;
  draw_near.index_source = IndexSource::kAutoIndex;
  draw_near.index_count = 6U;
  draw_near.base_vertex = 0;

  VizQueryInfo q_vis_begin{
      .query_id = 1U, .is_end = false, .guest_addr = k_viz_vis_phys, .endian = Endian::k8in32};
  VizQueryInfo q_vis_end{
      .query_id = 1U, .is_end = true, .guest_addr = k_viz_vis_phys, .endian = Endian::k8in32};
  gpu.OnVizQuery(q_vis_begin);
  gpu.OnDraw(draw_near);
  gpu.OnVizQuery(q_vis_end);

  std::uint32_t raw_vis = 0U;
  std::memcpy(&raw_vis, memory.TranslatePhysical(k_viz_vis_phys), sizeof(raw_vis));
  const std::uint32_t vis_word = GpuEndianSwap32(raw_vis, Endian::k8in32);
  CHECK((vis_word & pm4_viz_query_done_bit) != 0U);
  const std::uint32_t vis_samples = vis_word & ~pm4_viz_query_done_bit;
  CHECK(vis_samples >= 900U);
  CHECK(vis_samples <= 1152U);

  DrawCallInfo draw_far = draw_near;
  draw_far.base_vertex = 6;
  VizQueryInfo q_occ_begin{
      .query_id = 2U, .is_end = false, .guest_addr = k_viz_occ_phys, .endian = Endian::k8in32};
  VizQueryInfo q_occ_end{
      .query_id = 2U, .is_end = true, .guest_addr = k_viz_occ_phys, .endian = Endian::k8in32};
  gpu.OnVizQuery(q_occ_begin);
  gpu.OnDraw(draw_far);
  gpu.OnVizQuery(q_occ_end);

  std::uint32_t raw_occ = 0U;
  std::memcpy(&raw_occ, memory.TranslatePhysical(k_viz_occ_phys), sizeof(raw_occ));
  const std::uint32_t occ_word = GpuEndianSwap32(raw_occ, Endian::k8in32);
  CHECK((occ_word & pm4_viz_query_done_bit) != 0U);
  CHECK((occ_word & ~pm4_viz_query_done_bit) == 0U);  // Exact GPU 0, NOT fallback 1!
  CHECK(gpu.Stats().viz_queries_resolved >= 2U);

  // 3C: Live hardware PM4_EVENT_WRITE_ZPD (64-byte mixed-endian XDK layout: BE 0xFFFFFEED sentinel
  //     cleared, dword 0 == 0, and dword 4 (+16 B, ZPass_A) receives LE 32-bit sample count).
  constexpr std::uint32_t k_zpd_begin_phys = 0x00520220U;
  constexpr std::uint32_t k_zpd_end_phys = 0x00520200U;
  auto* zpd_begin_words =
      reinterpret_cast<std::uint32_t*>(memory.TranslatePhysical(k_zpd_begin_phys));
  auto* zpd_end_words = reinterpret_cast<std::uint32_t*>(memory.TranslatePhysical(k_zpd_end_phys));
  for (std::uint32_t i = 0U; i < 8U; ++i) {
    zpd_begin_words[i] = 0xDEAD0000U | i;  // START block has no sentinel pre-filled!
    zpd_end_words[i] = GpuEndianSwap32(pm4_zpd_sentinel, Endian::k8in32);  // BE 0xFFFFFEED
  }
  regs.Write(Register::kRbSampleCountCtl, 1U);
  gpu.OnEventWriteZpd(0x15U, k_zpd_begin_phys);  // ZPASS_DONE begin
  dc.set_z_func(CompareFunction::kAlways);
  regs.Write(Register::kRbDepthControl, dc.raw);
  gpu.OnDraw(draw_near);
  gpu.OnEventWriteZpd(0x15U, k_zpd_end_phys);  // ZPASS_DONE end
  const std::uint32_t zpd_end_w4_be = GpuEndianSwap32(zpd_end_words[4], Endian::k8in32);
  const std::uint32_t zpd_end_w4_le = GpuEndianSwap32(zpd_end_words[4], Endian::kNone);
  const std::uint32_t zpd_begin_w4_le = GpuEndianSwap32(zpd_begin_words[4], Endian::kNone);
  CHECK(zpd_end_words[0] == 0U);
  CHECK(zpd_begin_words[0] == 0U);
  CHECK(zpd_end_w4_be != pm4_zpd_sentinel);
  CHECK(zpd_end_w4_le - zpd_begin_w4_le >= 900U);
  CHECK(gpu.Stats().zpd_events_resolved >= 2U);
  regs.Write(Register::kRbSampleCountCtl, 0U);

  // 3D: CullMode::kFrontAndBack (skips rasterization while preserving vertex memexport).
  (void)gpu.Swap(0U, k_w, k_h);
  regs.Write(Register::kRbClearColor, 0x00000000U);
  PaSuScModeCntl su{};
  su.set_cull_mode(CullMode::kFrontAndBack);
  regs.Write(Register::kPaSuScModeCntl, su.raw);

  gpu.OnDraw(draw_near);
  CHECK(gpu.Stats().front_and_back_culled_draws >= 1U);

  // Now load a vertex-memexport VS under CullMode::kFrontAndBack: 0 pixels rasterized, BUT
  // guest RAM receives the exported vertex color via memexport!
  constexpr std::uint32_t k_me_phys = 0x00530000U;
  std::memset(memory.TranslatePhysical(k_me_phys), 0, 64U);
  const auto me_vs = BuildMemExportPosColorVsUcode();
  gpu.OnShaderLoad(ShaderType::kVertex, 0x1100U, me_vs);
  ucode::MemExportStreamDesc me_desc{};
  me_desc.base_address_bytes = k_me_phys;
  me_desc.max_elements = 16U;
  me_desc.endian = ucode::Endian::kNone;
  me_desc.format = ucode::MemExportFormat::k_32_32_32_32_FLOAT;
  me_desc.element_stride_dwords = 4U;
  gpu.SetMemExportStreamOverride(0U, me_desc);
  gpu.OnDraw(draw_near);
  gpu.OnFlushPendingWork();
  gpu.ClearMemExportStreamOverrides();

  float exported[4] = {};
  std::memcpy(exported, memory.TranslatePhysical(k_me_phys), sizeof(exported));
  CHECK(exported[1] >= 0.99F);  // GREEN color exported even with CullMode::kFrontAndBack!

  // Confirm 0 pixels were rasterized under CullMode::kFrontAndBack.
  (void)gpu.Swap(0U, k_w, k_h);
  std::vector<std::uint8_t> rgba;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  const auto p_culled = SampleRgba8(rgba, k_w, 32U, 32U);
  CHECK(p_culled[0] == 0U);
  CHECK(p_culled[1] == 0U);
  CHECK(p_culled[2] == 0U);

  // 3E: 16-bit strip index buffer containing 0xFFFF with multi_prim_ib_ena == 0 promotes to U32,
  //     and FillMode::kPoint executes cleanly without validation errors.
  gpu.OnShaderLoad(ShaderType::kVertex, 0x1000U, vs);
  su.raw = 0U;
  su.set_cull_mode(CullMode::kNone);
  regs.Write(Register::kPaSuScModeCntl, su.raw);

  const std::array<std::uint32_t, 2U> strip_imm = {
      0U | (1U << 16U),
      2U | (0xFFFFU << 16U),
  };
  DrawCallInfo strip_draw{};
  strip_draw.primitive_type = PrimitiveType::kTriangleStrip;
  strip_draw.index_source = IndexSource::kImmediate;
  strip_draw.index_format = IndexFormat::kInt16;
  strip_draw.index_endian = Endian::kNone;
  strip_draw.index_count = 4U;
  strip_draw.inline_indices = strip_imm;
  gpu.OnDraw(strip_draw);
  CHECK(gpu.Stats().strip_index_promotions >= 1U);

  su.set_poly_mode(1U);
  su.set_polymode_front_ptype(FillMode::kPoint);
  regs.Write(Register::kPaSuScModeCntl, su.raw);
  gpu.OnDraw(draw_near);

  // 3F: Large 2 MiB big-endian dynamic ring VB with RGB32Float texture_buffer vfetch (RE5 pattern):
  //     10 consecutive kRectangleList draws with advancing base_vertex must NEVER starve the
  //     constant ring and must render non-black pixels cleanly!
  su.raw = 0U;
  regs.Write(Register::kPaSuScModeCntl, su.raw);
  const auto ring_vs = BuildRgb32FloatRingVsUcode();
  gpu.OnShaderLoad(ShaderType::kVertex, 0x1200U, ring_vs);
  constexpr std::uint32_t k_ring_vb_phys = 0x01000000U;
  // Write 3 vertices at base_vertex = 15 (stride = 6 dwords = 24 bytes -> offset 360 bytes).
  auto* ring_dst = reinterpret_cast<std::uint32_t*>(memory.TranslatePhysical(k_ring_vb_phys));
  const std::array<std::array<float, 6U>, 3U> rect_verts = {{
      {-1.0F, 1.0F, 0.5F, 0.0F, 1.0F, 0.5F},
      {1.0F, 1.0F, 0.5F, 0.0F, 1.0F, 0.5F},
      {-1.0F, -1.0F, 0.5F, 0.0F, 1.0F, 0.5F},
  }};
  for (std::uint32_t v = 0U; v < 3U; ++v) {
    const std::uint32_t base_w = (15U + v) * 6U;
    for (std::uint32_t k = 0U; k < 6U; ++k) {
      ring_dst[base_w + k] =
          GpuEndianSwap32(std::bit_cast<std::uint32_t>(rect_verts[v][k]), Endian::k8in32);
    }
  }
  ConfigureVfc(regs, 95U, k_ring_vb_phys, 524288U /* 2 MiB */, Endian::k8in32);

  DrawCallInfo ring_draw{};
  ring_draw.primitive_type = PrimitiveType::kRectangleList;
  ring_draw.index_source = IndexSource::kAutoIndex;
  ring_draw.index_count = 3U;
  ring_draw.base_vertex = 15;
  for (int rep = 0; rep < 10; ++rep) {
    gpu.OnDraw(ring_draw);
  }
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  const auto p_ring = SampleRgba8(rgba, k_w, 48U, 48U);
  CHECK(p_ring[0] >= 250U);
  CHECK(p_ring[1] >= 120U);
  CHECK(p_ring[1] <= 135U);
  CHECK(gpu.Stats().rgb_vfetch_views_stamped >= 10U);

  gpu.Shutdown();
}

// =============================================================================
// Sprint #3 Test 4: Frontbuffer Opaque Alpha, Tiled RB_COPY->VdSwap Round-Trip,
//                   Sampler SQ_TEX_3..5 Extraction & PA_CL_UCP User Clip Planes
// =============================================================================
TEST_CASE("Sprint 3 Parts 4-5: Opaque Frontbuffer, Tiled RB_COPY->VdSwap, Samplers & UCP Clipping",
          "[gpu][metal4][sprint3]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  constexpr std::uint32_t k_w = 128U;
  constexpr std::uint32_t k_h = 128U;
  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_readback_capture = true;
  cfg.enable_tier_b_rov = false;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  RegisterFile& regs = gpu.command_processor()->register_file();
  ConfigureStandardPassState(regs, k_w, k_h);

  const auto vs = BuildPosColorVsUcode(0U);
  const auto ps = BuildPassThroughPsUcode();
  gpu.OnShaderLoad(ShaderType::kVertex, 0x1000U, vs);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x2000U, ps);

  // 4A: Render left half RED (A=0.0) and right half BLUE (A=0.0) into eDRAM, resolve via RB_COPY
  //     (copy_dest_array == 0, out-of-bounds copy_dest_pixel_offset == 0x800 guarded!), and present
  //     via authentic retail VdSwap SQ_TEX (tiled=1, swiz=0xA0A at bits [12:1])!
  constexpr std::uint32_t k_vb_phys = 0x00440000U;
  const std::array<VertexPosColor4, 12U> halves = {{
      // Left half -> RED with A=0.0!
      {-1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 0.0F},
      {0.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 0.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 0.0F},
      {0.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 0.0F},
      {0.0F, -1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 0.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 0.0F},
      // Right half -> BLUE with A=0.0!
      {0.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 0.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 0.0F},
      {0.0F, -1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 0.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 0.0F},
      {1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 0.0F},
      {0.0F, -1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 0.0F},
  }};
  WriteBeVertices(memory, k_vb_phys, halves);
  ConfigureVfc(regs, 0U, k_vb_phys, static_cast<std::uint32_t>(halves.size() * 8U), Endian::k8in32);

  DrawCallInfo draw{};
  draw.primitive_type = PrimitiveType::kTriangleList;
  draw.index_source = IndexSource::kAutoIndex;
  draw.index_count = 12U;
  gpu.OnDraw(draw);

  constexpr std::uint32_t k_fb_phys = 0x00900000U;
  ResolveInfo res{};
  res.copy_control.set_copy_src_select(0U);
  res.copy_control.set_copy_sample_select(CopySampleSelect::kSample0);
  res.copy_control.set_copy_command(CopyCommand::kRaw);
  res.copy_dest_base_phys = k_fb_phys;
  res.copy_dest_pitch.set_copy_dest_pitch(k_w);
  res.copy_dest_pitch.set_copy_dest_height(k_h);
  res.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
  res.copy_dest_info.set_copy_dest_endian(Endian::kNone);
  res.copy_dest_info.set_copy_dest_array(false);
  res.copy_dest_info.set_copy_dest_swap(true);  // Retail D3DFMT_LE_X8R8G8B8 BGRA swap!
  res.copy_dest_pixel_offset = 0x00000800U;     // Out-of-bounds offset guarded safely!
  res.surface_info = regs.rb_surface_info();
  res.source_color_info = regs.rb_color_info(0U);
  res.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
  gpu.OnResolve(res);

  // Authentic retail VdSwap SQ_TEX frontbuffer descriptor (swiz=0xA0A -> (B,G,R,1) at bits [12:1]).
  SwapSurfaceInfo swap_info{};
  swap_info.frontbuffer_ptr = k_fb_phys;
  swap_info.width = k_w;
  swap_info.height = k_h;
  swap_info.has_fetch = true;
  swap_info.fetch_words = {
      2U | ((k_w / 32U) << 22U) | (1U << 31U),
      static_cast<std::uint32_t>(TextureFormat::k_8_8_8_8) | (k_fb_phys & 0xFFFFF000U),
      ((k_w - 1U) & 0x1FFFU) | (((k_h - 1U) & 0x1FFFU) << 13U),
      PackTextureFetchSwizzle(0xA0AU),
      0U,
      static_cast<std::uint32_t>(TextureDimension::k2D) << 9U,
  };
  (void)gpu.SwapSurface(swap_info);

  std::vector<std::uint8_t> rgba;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  // Check top-left, bottom-left, top-right, AND bottom-right tile (verifies zero tile seams +
  // opaque A=255 even when guest alpha was 0!).
  const auto p_tl = SampleRgba8(rgba, k_w, 16U, 16U);
  const auto p_bl = SampleRgba8(rgba, k_w, 16U, 112U);
  const auto p_tr = SampleRgba8(rgba, k_w, 112U, 16U);
  const auto p_br = SampleRgba8(rgba, k_w, 112U, 112U);
  CHECK(p_tl[0] >= 250U);
  CHECK(p_tl[2] <= 5U);
  CHECK(p_tl[3] == 255U);
  CHECK(p_bl[0] >= 250U);
  CHECK(p_bl[2] <= 5U);
  CHECK(p_bl[3] == 255U);
  CHECK(p_tr[0] <= 5U);
  CHECK(p_tr[2] >= 250U);
  CHECK(p_tr[3] == 255U);
  CHECK(p_br[0] <= 5U);
  CHECK(p_br[2] >= 250U);
  CHECK(p_br[3] == 255U);

  // Also test synthetic frontbuffer Swap(k_fb_phys, k_w, k_h) (no explicit fetch_words).
  (void)gpu.Swap(k_fb_phys, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  const auto p_syn_tl = SampleRgba8(rgba, k_w, 16U, 16U);
  const auto p_syn_br = SampleRgba8(rgba, k_w, 112U, 112U);
  CHECK(p_syn_tl[0] >= 250U);
  CHECK(p_syn_tl[3] == 255U);
  CHECK(p_syn_br[2] >= 250U);
  CHECK(p_syn_br[3] == 255U);

  // 4B: PA_CL_UCP_0..5 user clip planes: clip x < 0 (plane = (1, 0, 0, 0), ucp_ena = 0x1).
  // VdSwap never clears eDRAM on retail hardware; explicitly clear eDRAM before the clipped pass.
  gpu.NotifyEdramFullClear();
  regs.Write(Register::kRbClearColor, 0x00000000U);
  PaClClipCntl clip{};
  clip.set_dx_clip_space_def(true);
  clip.set_ucp_ena(0x1U);
  regs.Write(Register::kPaClClipCntl, clip.raw);
  regs.WriteFloat(Register::kPaClUcp0X, 1.0F);
  regs.WriteFloat(Register::kPaClUcp0Y, 0.0F);
  regs.WriteFloat(Register::kPaClUcp0Z, 0.0F);
  regs.WriteFloat(Register::kPaClUcp0W, 0.0F);

  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  const auto p_clipped_left = SampleRgba8(rgba, k_w, 16U, 64U);
  const auto p_kept_right = SampleRgba8(rgba, k_w, 112U, 64U);
  CHECK(p_clipped_left[0] == 0U);
  CHECK(p_clipped_left[2] == 0U);
  CHECK(p_kept_right[2] >= 250U);
  CHECK(p_kept_right[3] == 255U);

  // 4C: Verify SQ_TEX_3..5 sampler state extraction (words[3] filters, lodMaxClamp, border_color).
  auto* ctx = gpu.context();
  auto* tc = gpu.texture_cache();
  auto* bt = gpu.barrier_tracker();
  REQUIRE(ctx->BeginFrame());
  bt->BeginCommandBuffer();
  const TextureFetchConstant smp_tfc_a =
      MakeTexFetch2D(0x00A00000U, 16U, 16U, TextureFormat::k_8_8_8_8, Endian::kNone, false, 0x688U,
                     TextureSign::kUnsigned, TextureSign::kUnsigned, TextureSign::kUnsigned,
                     TextureSign::kUnsigned, 6U /* ClampBorder */, 1U /* Linear */, 4U /* maxLOD */,
                     2U /* OpaqueWhite */);
  const TextureFetchConstant smp_tfc_b =
      MakeTexFetch2D(0x00A00000U, 16U, 16U, TextureFormat::k_8_8_8_8, Endian::kNone, false, 0x688U,
                     TextureSign::kUnsigned, TextureSign::kUnsigned, TextureSign::kUnsigned,
                     TextureSign::kUnsigned, 6U /* ClampBorder */, 0U /* Point */, 2U /* maxLOD */,
                     1U /* OpaqueBlack */);
  const TextureResolveResult r_a = tc->ResolveTexture(smp_tfc_a, bt);
  const TextureResolveResult r_b = tc->ResolveTexture(smp_tfc_b, bt);
  REQUIRE(r_a.ok);
  REQUIRE(r_b.ok);
  CHECK(r_a.applied_max_lod == 4.0F);
  CHECK(r_b.applied_max_lod == 2.0F);
  CHECK(r_a.sampler_resource_id != r_b.sampler_resource_id);
  bt->EndCommandBuffer();
  const std::uint64_t f_smp = ctx->EndAndCommitFrame();
  REQUIRE(ctx->WaitForFence(f_smp, 5000U));

  gpu.Shutdown();
}

TEST_CASE("Sprint 3 Wave 3: Retail eDRAM clear isolation, DepthOnly, 4x fast-clear & no-op draws",
          "[gpu][metal4][sprint3][wave3]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Live Metal 4.1 device unavailable in sandboxed ctest.");
  }

  RegisterEdramModeCVar();
  auto& cvars = xello::base::CVarRegistry::Instance();
  struct RestoreEdramMode {
    xello::base::CVarRegistry& reg;
    ~RestoreEdramMode() noexcept {
      bool restored = false;
      try {
        restored = reg.Set<std::string>("gpu.edram_mode", "auto",
                                        xello::base::CVarSource::kRuntimeOverride);
      } catch (...) {
        restored = false;
      }
      (void)restored;
    }
  } restore_mode{cvars};
  REQUIRE(
      cvars.Set<std::string>("gpu.edram_mode", "auto", xello::base::CVarSource::kRuntimeOverride));

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  Metal4GraphicsConfig cfg{};
  cfg.default_width = 128U;
  cfg.default_height = 128U;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_readback_capture = true;
  cfg.enable_mesh_pipelines = true;
  cfg.enable_tier_b_rov = true;
  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&mem));

  constexpr std::uint32_t k_w = 128U;
  constexpr std::uint32_t k_h = 128U;
  RegisterFile& regs = gpu.command_processor()->register_file();
  ConfigureStandardPassState(regs, k_w, k_h, /*color_base=*/0U, /*depth_base=*/512U);

  const auto vs = BuildPosColorVsUcode(0U);
  const auto ps = BuildPassThroughPsUcode();
  gpu.OnShaderLoad(ShaderType::kVertex, 0U, vs);
  gpu.OnShaderLoad(ShaderType::kPixel, 0U, ps);

  auto build_swap_info = [&](std::uint32_t fb_phys) {
    SwapSurfaceInfo swap_info{};
    swap_info.frontbuffer_ptr = fb_phys;
    swap_info.width = k_w;
    swap_info.height = k_h;
    swap_info.has_fetch = true;
    swap_info.fetch_words = {
        2U | ((k_w / 32U) << 22U) | (1U << 31U),
        static_cast<std::uint32_t>(TextureFormat::k_8_8_8_8) | (fb_phys & 0xFFFFF000U),
        ((k_w - 1U) & 0x1FFFU) | (((k_h - 1U) & 0x1FFFU) << 13U),
        PackTextureFetchSwizzle(0xA0AU),
        0U,
        static_cast<std::uint32_t>(TextureDimension::k2D) << 9U,
    };
    return swap_info;
  };

  auto build_color_resolve = [&](std::uint32_t color_base, std::uint32_t dest_phys, bool clear_c,
                                 std::uint32_t clear_rgba, bool clear_d = false) {
    ResolveInfo res{};
    res.copy_control.set_copy_command(CopyCommand::kRaw);
    res.copy_control.set_copy_src_select(0U);
    res.copy_control.set_copy_sample_select(CopySampleSelect::kSample0);
    res.copy_control.set_color_clear_enable(clear_c);
    res.copy_control.set_depth_clear_enable(clear_d);
    res.copy_dest_base_phys = dest_phys;
    res.copy_dest_pitch.set_copy_dest_pitch(k_w);
    res.copy_dest_pitch.set_copy_dest_height(k_h);
    res.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
    res.copy_dest_info.set_copy_dest_endian(Endian::kNone);
    res.copy_dest_info.set_copy_dest_array(false);
    res.copy_dest_info.set_copy_dest_swap(true);
    res.surface_info = regs.rb_surface_info();
    res.source_color_info = regs.rb_color_info(0U);
    res.source_color_info.set_color_base(color_base);
    res.source_depth_info = regs.rb_depth_info();
    res.clear_color = clear_rgba;
    res.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
    return res;
  };

  // -------------------------------------------------------------------------
  // 1. Stale RB_CLEAR_COLOR isolation across edram_base & VdSwap (RE:Rev2)
  // -------------------------------------------------------------------------
  constexpr std::uint32_t k_vb_blue = 0x00100000U;
  constexpr std::uint32_t k_vb_red = 0x00102000U;
  constexpr std::uint32_t k_fb_a = 0x00200000U;
  constexpr std::uint32_t k_fb_b = 0x00240000U;
  constexpr std::uint32_t k_fb_off = 0x00280000U;

  const std::array<VertexPosColor4, 3U> blue_full = {
      VertexPosColor4(-1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F),
      VertexPosColor4(3.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F),
      VertexPosColor4(-1.0F, -3.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F),
  };
  WriteBeVertices(mem, k_vb_blue, blue_full);
  ConfigureVfc(regs, 0U, k_vb_blue, 24U, Endian::k8in32);

  DrawCallInfo tri_draw{};
  tri_draw.primitive_type = PrimitiveType::kTriangleList;
  tri_draw.index_source = IndexSource::kAutoIndex;
  tri_draw.index_count = 3U;
  gpu.OnDraw(tri_draw);

  // Resolve edram_base=0 without clearing, then resolve an unrelated offscreen surface (base=256)
  // with color_clear_enable=1 & pure white 0xFFFFFFFF, then VdSwap.
  gpu.OnResolve(build_color_resolve(/*color_base=*/0U, k_fb_a, /*clear_c=*/false, 0x00000000U));
  regs.Write(Register::kRbClearColor, 0xFFFFFFFFU);
  gpu.OnResolve(build_color_resolve(/*color_base=*/256U, k_fb_off, /*clear_c=*/true, 0xFFFFFFFFU));
  (void)gpu.SwapSurface(build_swap_info(k_fb_a));

  // Draw a small centered red triangle onto edram_base=0 (corners remain untouched).
  const std::array<VertexPosColor4, 3U> red_center = {
      VertexPosColor4(0.0F, 0.35F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F),
      VertexPosColor4(0.35F, -0.35F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F),
      VertexPosColor4(-0.35F, -0.35F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F),
  };
  WriteBeVertices(mem, k_vb_red, red_center);
  ConfigureVfc(regs, 0U, k_vb_red, 24U, Endian::k8in32);
  gpu.OnDraw(tri_draw);
  gpu.OnResolve(build_color_resolve(/*color_base=*/0U, k_fb_b, /*clear_c=*/false, 0xFFFFFFFFU));
  (void)gpu.SwapSurface(build_swap_info(k_fb_b));

  std::vector<std::uint8_t> rgba;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  const auto p_corner = SampleRgba8(rgba, k_w, 8U, 8U);
  const auto p_center = SampleRgba8(rgba, k_w, 64U, 64U);
  // Corner must remain blue (NOT clobbered to white by stale RB_CLEAR_COLOR or VdSwap!).
  CHECK(p_corner[0] <= 5U);
  CHECK(p_corner[1] <= 5U);
  CHECK(p_corner[2] >= 250U);
  // Center must be red.
  CHECK(p_center[0] >= 250U);
  CHECK(p_center[2] <= 5U);

  // -------------------------------------------------------------------------
  // 2. z_enable=0/z_write_enable=1 + EdramMode::kDepthOnly (Halo 4 / RE5)
  // -------------------------------------------------------------------------
  gpu.NotifyEdramFullClear();
  ConfigureStandardPassState(regs, k_w, k_h, /*color_base=*/0U, /*depth_base=*/0U);
  // D3D9 default: ZENABLE=0, ZWRITEENABLE=1 on overlapping depth_base=0 must NOT escalate to ROV!
  RbDepthControl dc_disabled{};
  dc_disabled.set_z_enable(false);
  dc_disabled.set_z_write_enable(true);
  regs.Write(Register::kRbDepthControl, dc_disabled.raw);

  const std::array<VertexPosColor4, 3U> green_full = {
      VertexPosColor4(-1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F),
      VertexPosColor4(3.0F, 1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F),
      VertexPosColor4(-1.0F, -3.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F),
  };
  constexpr std::uint32_t k_vb_green = 0x00104000U;
  WriteBeVertices(mem, k_vb_green, green_full);
  ConfigureVfc(regs, 0U, k_vb_green, 24U, Endian::k8in32);
  const std::uint64_t tier_b_before_zdis = gpu.Stats().tier_b_passes;
  gpu.OnDraw(tri_draw);
  CHECK(gpu.Stats().tier_b_passes == tier_b_before_zdis);

  // Now switch to EdramMode::kDepthOnly on separate depth_base=512 and draw a red fullscreen tri;
  // color RT0 at base=0 must NOT be overwritten with red.
  RbDepthInfo di_sep{};
  di_sep.set_depth_base(512U);
  di_sep.set_depth_format(DepthRenderTargetFormat::kD24FS8);
  regs.Write(Register::kRbDepthInfo, di_sep.raw);
  RbModeControl mc_depth_only{};
  mc_depth_only.set_edram_mode(EdramMode::kDepthOnly);
  regs.Write(Register::kRbModeControl, mc_depth_only.raw);
  RbDepthControl dc_always{};
  dc_always.set_z_enable(true);
  dc_always.set_z_write_enable(true);
  dc_always.set_z_func(CompareFunction::kAlways);
  regs.Write(Register::kRbDepthControl, dc_always.raw);

  const std::array<VertexPosColor4, 3U> red_full = {
      VertexPosColor4(-1.0F, 1.0F, 0.25F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F),
      VertexPosColor4(3.0F, 1.0F, 0.25F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F),
      VertexPosColor4(-1.0F, -3.0F, 0.25F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F),
  };
  constexpr std::uint32_t k_vb_red_full = 0x00106000U;
  WriteBeVertices(mem, k_vb_red_full, red_full);
  ConfigureVfc(regs, 0U, k_vb_red_full, 24U, Endian::k8in32);
  gpu.OnDraw(tri_draw);

  // Resolve color RT0 at base=0 and verify it is still pure green!
  RbModeControl mc_cd{};
  mc_cd.set_edram_mode(EdramMode::kColorDepth);
  regs.Write(Register::kRbModeControl, mc_cd.raw);
  gpu.OnResolve(build_color_resolve(/*color_base=*/0U, k_fb_a, /*clear_c=*/false, 0x00000000U));
  (void)gpu.SwapSurface(build_swap_info(k_fb_a));
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  const auto p_do = SampleRgba8(rgba, k_w, 64U, 64U);
  CHECK(p_do[0] <= 5U);
  CHECK(p_do[1] >= 250U);
  CHECK(p_do[2] <= 5U);

  // -------------------------------------------------------------------------
  // 3. 4x-MSAA half-pitch D3DDevice::Clear -> 1x reversed-Z + no-op draws (FM4)
  // -------------------------------------------------------------------------
  gpu.NotifyEdramFullClear();
  ConfigureStandardPassState(regs, k_w, k_h, /*color_base=*/0U, /*depth_base=*/512U);
  RbSurfaceInfo si_4x{};
  si_4x.set_surface_pitch(k_w / 2U);
  si_4x.set_msaa_samples(MsaaSamples::k4X);
  regs.Write(Register::kRbSurfaceInfo, si_4x.raw);
  PaClVteCntl vte_clear{};
  vte_clear.set_vtx_xy_fmt(true);
  vte_clear.set_vtx_z_fmt(true);
  regs.Write(Register::kPaClVteCntl, vte_clear.raw);
  regs.Write(Register::kRbDepthControl, dc_always.raw);

  // Screen-space 4x half-pitch rect covering [-0.5..63.5] x [-0.5..63.5], color=teal, z=0.0.
  const std::array<VertexPosColor4, 3U> clear_rect = {
      VertexPosColor4(-0.5F, -0.5F, 0.0F, 1.0F, 0.0F, 0.5F, 1.0F, 1.0F),
      VertexPosColor4(63.5F, -0.5F, 0.0F, 1.0F, 0.0F, 0.5F, 1.0F, 1.0F),
      VertexPosColor4(-0.5F, 63.5F, 0.0F, 1.0F, 0.0F, 0.5F, 1.0F, 1.0F),
  };
  constexpr std::uint32_t k_vb_clear = 0x00108000U;
  WriteBeVertices(mem, k_vb_clear, clear_rect);
  ConfigureVfc(regs, 0U, k_vb_clear, 24U, Endian::k8in32);

  const std::uint64_t tier_b_before_fc = gpu.Stats().tier_b_passes;
  DrawCallInfo rect_draw{};
  rect_draw.primitive_type = PrimitiveType::kRectangleList;
  rect_draw.index_source = IndexSource::kAutoIndex;
  rect_draw.index_count = 3U;
  gpu.OnDraw(rect_draw);

  // Submit a D3D9 dummy no-op point draw (RB_COLOR_MASK=0, ZENABLE=0) while stale 4x half-pitch
  // RB_SURFACE_INFO is still set; must NOT escalate to ROV or corrupt tiles!
  regs.Write(Register::kRbColorMask, 0U);
  regs.Write(Register::kRbDepthControl, 0U);
  DrawCallInfo dummy_pt{};
  dummy_pt.primitive_type = PrimitiveType::kPointList;
  dummy_pt.index_source = IndexSource::kAutoIndex;
  dummy_pt.index_count = 1U;
  gpu.OnDraw(dummy_pt);

  // Restore 1x target + reversed-Z (kGreaterEqual) and draw a yellow triangle at z=0.5.
  ConfigureStandardPassState(regs, k_w, k_h, /*color_base=*/0U, /*depth_base=*/512U);
  RbDepthControl dc_revz{};
  dc_revz.set_z_enable(true);
  dc_revz.set_z_write_enable(true);
  dc_revz.set_z_func(CompareFunction::kGreaterEqual);
  regs.Write(Register::kRbDepthControl, dc_revz.raw);

  const std::array<VertexPosColor4, 3U> yellow_tri = {
      VertexPosColor4(0.0F, 0.4F, 0.5F, 1.0F, 1.0F, 1.0F, 0.0F, 1.0F),
      VertexPosColor4(0.4F, -0.4F, 0.5F, 1.0F, 1.0F, 1.0F, 0.0F, 1.0F),
      VertexPosColor4(-0.4F, -0.4F, 0.5F, 1.0F, 1.0F, 1.0F, 0.0F, 1.0F),
  };
  constexpr std::uint32_t k_vb_yellow = 0x0010A000U;
  WriteBeVertices(mem, k_vb_yellow, yellow_tri);
  ConfigureVfc(regs, 0U, k_vb_yellow, 24U, Endian::k8in32);
  gpu.OnDraw(tri_draw);

  CHECK(gpu.Stats().tier_b_passes == tier_b_before_fc);

  gpu.OnResolve(build_color_resolve(/*color_base=*/0U, k_fb_b, /*clear_c=*/false, 0x00000000U));
  (void)gpu.SwapSurface(build_swap_info(k_fb_b));
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  // Bottom-right corner (112, 112) must be teal -> proves 2x XY remap spanned full 128x128!
  const auto p_fc_br = SampleRgba8(rgba, k_w, 112U, 112U);
  const auto p_fc_center = SampleRgba8(rgba, k_w, 64U, 64U);
  CHECK(p_fc_br[0] <= 5U);
  CHECK(p_fc_br[1] >= 120U);
  CHECK(p_fc_br[1] <= 136U);
  CHECK(p_fc_br[2] >= 250U);
  // Center must be yellow -> proves 1x reversed-Z draw passed against 4x fast-cleared depth=0.0!
  CHECK(p_fc_center[0] >= 250U);
  CHECK(p_fc_center[1] >= 250U);
  CHECK(p_fc_center[2] <= 5U);

  // -------------------------------------------------------------------------
  // 4. Tier-B ROV 32-bpp k_2_10_10_10_AS_16_16_16_16 -> k_2_10_10_10 resolve
  //    & simultaneous depth_clear_enable on color resolve
  // -------------------------------------------------------------------------
  REQUIRE(cvars.Set<std::string>("gpu.edram_mode", "tier_b",
                                 xello::base::CVarSource::kRuntimeOverride));
  gpu.NotifyEdramFullClear();
  ConfigureStandardPassState(regs, k_w, k_h, /*color_base=*/0U, /*depth_base=*/512U);
  regs.Write(Register::kRbDepthControl, dc_always.raw);
  // Draw green onto edram_base=0 in Tier-B ROV, then resolve with depth_clear_enable=true (1.0).
  ConfigureVfc(regs, 0U, k_vb_green, 24U, Endian::k8in32);
  gpu.OnDraw(tri_draw);
  ResolveInfo rov_res =
      build_color_resolve(/*color_base=*/0U, k_fb_a, /*clear_c=*/false, 0x00000000U,
                          /*clear_d=*/true);
  rov_res.depth_clear_value.set_depth_clear(0x00FFFFFFU);  // 1.0 in D24S8
  rov_res.depth_clear_value.set_stencil_clear(0U);
  gpu.OnResolve(rov_res);
  (void)gpu.SwapSurface(build_swap_info(k_fb_a));
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  const auto p_rov = SampleRgba8(rgba, k_w, 64U, 64U);
  CHECK(p_rov[0] <= 5U);
  CHECK(p_rov[1] >= 250U);
  CHECK(p_rov[2] <= 5U);

  // Verify ROV engine directly treats k_2_10_10_10_AS_16_16_16_16 as 32-bpp matching k_2_10_10_10.
  auto* ctx = gpu.context();
  auto* rov_eng = gpu.edram_rov_engine();
  REQUIRE(ctx->BeginFrame());
  gpu.barrier_tracker()->BeginCommandBuffer();
  EdramRovClearRequest as16_clr{};
  as16_clr.rect_x = 0U;
  as16_clr.rect_y = 0U;
  as16_clr.rect_width = 64U;
  as16_clr.rect_height = 64U;
  as16_clr.msaa_samples = MsaaSamples::k1X;
  as16_clr.clear_color = true;
  as16_clr.color_edram_base = 0U;
  as16_clr.color_pitch_tiles = 1U;
  as16_clr.color_format = ColorRenderTargetFormat::k_2_10_10_10_AS_16_16_16_16;
  as16_clr.clear_color_value = {1.0F, 0.5F, 0.25F, 1.0F};
  REQUIRE(rov_eng->EncodeRovClear(as16_clr));
  EdramRovColorResolveRequest as16_res{};
  as16_res.edram_base = 0U;
  as16_res.edram_pitch_tiles = 1U;
  as16_res.src_rt_format = ColorRenderTargetFormat::k_2_10_10_10;
  as16_res.msaa_samples = MsaaSamples::k1X;
  as16_res.dest_base_bytes = 0x00300000U;
  as16_res.dest_pitch_pixels = 64U;
  as16_res.rect_width = 64U;
  as16_res.rect_height = 64U;
  as16_res.dest_format = ColorFormat::k_8_8_8_8;
  as16_res.endian = Endian::kNone;
  as16_res.dest_tiled = false;
  REQUIRE(rov_eng->EncodeRovResolveColorToGuest(as16_res));
  gpu.barrier_tracker()->EndCommandBuffer();
  const std::uint64_t f_as16 = ctx->EndAndCommitFrame();
  REQUIRE(ctx->WaitForFence(f_as16, 5000U));
  const std::uint8_t* as16_px = mem.TranslatePhysical(0x00300000U + (32U * 64U + 32U) * 4U);
  CHECK(as16_px[0] >= 250U);
  CHECK(as16_px[1] >= 124U);
  CHECK(as16_px[1] <= 132U);
  CHECK(as16_px[2] >= 60U);
  CHECK(as16_px[2] <= 68U);

  // -------------------------------------------------------------------------
  // 5. Cross-tier k_8_8_8_8_GAMMA PWL sync (no double-PWL) & ROV->Tier-A clear
  //    coherency (RE: Revelations 2)
  // -------------------------------------------------------------------------
  REQUIRE(
      cvars.Set<std::string>("gpu.edram_mode", "auto", xello::base::CVarSource::kRuntimeOverride));
  gpu.NotifyEdramFullClear();
  ConfigureStandardPassState(regs, k_w, k_h, /*color_base=*/0U, /*depth_base=*/512U);
  RbColorInfo ci_pwl{};
  ci_pwl.set_color_base(0U);
  ci_pwl.set_color_format(ColorRenderTargetFormat::k_8_8_8_8_GAMMA);
  regs.Write(Register::kRbColorInfo, ci_pwl.raw);
  // Draw linear red = 0.05 (single PWL = 0.20 ~= 51/255; double PWL would be ~115/255!) in Tier-A.
  const std::array<VertexPosColor4, 3U> dim_pwl_full = {
      VertexPosColor4(-1.0F, 1.0F, 0.5F, 1.0F, 0.05F, 0.0F, 0.0F, 1.0F),
      VertexPosColor4(3.0F, 1.0F, 0.5F, 1.0F, 0.05F, 0.0F, 0.0F, 1.0F),
      VertexPosColor4(-1.0F, -3.0F, 0.5F, 1.0F, 0.05F, 0.0F, 0.0F, 1.0F),
  };
  constexpr std::uint32_t k_vb_dim_pwl = 0x0010C000U;
  WriteBeVertices(mem, k_vb_dim_pwl, dim_pwl_full);
  ConfigureVfc(regs, 0U, k_vb_dim_pwl, 24U, Endian::k8in32);
  gpu.OnDraw(tri_draw);

  // Force Tier-A -> Tier-B ROV materialization of base=0 by overlapping depth_base=0 with
  // z_func=kNever (so MaterializeTierASurfacesToRov runs without overwriting color@0).
  RbDepthInfo di_ov{};
  di_ov.set_depth_base(0U);
  di_ov.set_depth_format(DepthRenderTargetFormat::kD24S8);
  regs.Write(Register::kRbDepthInfo, di_ov.raw);
  RbDepthControl dc_never{};
  dc_never.set_z_enable(true);
  dc_never.set_z_write_enable(false);
  dc_never.set_z_func(CompareFunction::kNever);
  regs.Write(Register::kRbDepthControl, dc_never.raw);
  const std::uint64_t tb_before_pwl = gpu.Stats().tier_b_passes;
  gpu.OnDraw(tri_draw);
  CHECK(gpu.Stats().tier_b_passes > tb_before_pwl);

  // Resolve k_8_8_8_8_GAMMA -> k_8_8_8_8_GAMMA with color_clear_enable=true (black 0x00000000).
  ResolveInfo pwl_res =
      build_color_resolve(/*color_base=*/0U, k_fb_a, /*clear_c=*/true, 0x00000000U);
  pwl_res.source_color_info.set_color_format(ColorRenderTargetFormat::k_8_8_8_8_GAMMA);
  pwl_res.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8_GAMMA);
  gpu.OnResolve(pwl_res);
  (void)gpu.SwapSurface(build_swap_info(k_fb_a));
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  const auto p_pwl = SampleRgba8(rgba, k_w, 64U, 64U);
  CHECK(p_pwl[0] >= 56U);
  CHECK(p_pwl[0] <=
        70U);  // Single PWL (51) -> linear 0.05 -> sRGB (~63); catches double-PWL (~124)!
  CHECK(p_pwl[1] <= 5U);
  CHECK(p_pwl[2] <= 5U);

  // Subsequent Tier-A pass on base=0 must observe the ROV resolve's black clear (NOT stale dim
  // red).
  ConfigureStandardPassState(regs, k_w, k_h, /*color_base=*/0U, /*depth_base=*/512U);
  regs.Write(Register::kRbColorInfo, ci_pwl.raw);
  ConfigureVfc(regs, 0U, k_vb_yellow, 24U, Endian::k8in32);
  gpu.OnDraw(tri_draw);
  ResolveInfo post_clr_res =
      build_color_resolve(/*color_base=*/0U, k_fb_b, /*clear_c=*/false, 0x00000000U);
  post_clr_res.source_color_info.set_color_format(ColorRenderTargetFormat::k_8_8_8_8_GAMMA);
  post_clr_res.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8_GAMMA);
  gpu.OnResolve(post_clr_res);
  (void)gpu.SwapSurface(build_swap_info(k_fb_b));
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  const auto p_post_corner = SampleRgba8(rgba, k_w, 8U, 8U);
  CHECK(p_post_corner[0] <= 5U);
  CHECK(p_post_corner[1] <= 5U);
  CHECK(p_post_corner[2] <= 5U);

  gpu.Shutdown();
}

// =============================================================================
// Sprint #4 Track 4: Killed-Pixel memexport Guard, Retail const0100 Stream
//                    Constant, Warm MTL4Archive Auto-Persistence & Hitch Removal
// =============================================================================
TEST_CASE("Sprint 4 Track 4: Killed-pixel memexport suppression, retail const0100 stream, "
          "Shutdown MTL4Archive persistence & zero-stall OnMemoryWrite",
          "[gpu][metal4][sprint4]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Live Metal 4.1 device unavailable in sandboxed ctest.");
  }

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  const std::filesystem::path tmp_cache_dir =
      std::filesystem::temp_directory_path() / "xello_sprint4_gpu_archive_test";
  std::error_code ec;
  std::filesystem::remove_all(tmp_cache_dir, ec);

  constexpr std::uint32_t k_w = 64U;
  constexpr std::uint32_t k_h = 64U;

  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_readback_capture = true;
  cfg.shader_cache_dir = tmp_cache_dir;

  {
    Metal4GraphicsSystem gpu(cfg);
    REQUIRE(gpu.Initialize(&mem));

    // 1. SetActiveTitleId and OpenTitleShaderArchive update ActiveTitleId while
    //    GetEffectiveReadbackMode stays title-agnostic ReadbackMode::kFast under kAuto.
    CHECK(gpu.GetEffectiveReadbackMode() == ReadbackMode::kFast);
    gpu.SetActiveTitleId(0x4D530910U);
    CHECK(gpu.ActiveTitleId() == 0x4D530910U);
    CHECK(gpu.GetEffectiveReadbackMode() == ReadbackMode::kFast);
    REQUIRE(gpu.OpenTitleShaderArchive(0x434307D4U, tmp_cache_dir));
    CHECK(gpu.ActiveTitleId() == 0x434307D4U);
    CHECK(gpu.GetEffectiveReadbackMode() == ReadbackMode::kFast);

    // 2. Idle OnEventWrite + OnMemoryWrite must NOT emit empty SignalFence or GPU waits!
    const std::uint64_t fences_0 = gpu.context()->Stats().fence_signals;
    const std::uint64_t waits_0 = gpu.context()->Stats().fence_waits;
    gpu.OnEventWrite(0x16U);
    gpu.OnMemoryWrite(0x00100000U, 1U, false, Endian::k8in32);
    CHECK(gpu.context()->Stats().fence_signals == fences_0);
    CHECK(gpu.context()->Stats().fence_waits == waits_0);

    // 3. Build pixel shader with authentic retail GPU_MEMEXPORT_STREAM_CONSTANT + const0100 +
    //    kill_gt AFTER eM0 write:
    //      slot 0: mad eA, r0, c2, c0   (c2 = (0, 1, 0, 0), c0 = retail xe_gpu_memexport_stream_t)
    //      slot 1: max eM0, r0, r0
    //      slot 2: kill_gt _, c1, r0    (kills if any lane of c1 > r0; c1 = (-10, -10, -10, 0.5)
    //                                    -> kills when r0.w < 0.5!)
    //      slot 3: max oC0, r0, r0
    Sprint3UcodeBuilder ps_b;
    const std::uint32_t s_me = ps_b.AddAlu(ucode::AluInstruction{
        .vector_opc = ucode::AluVectorOpcode::kMulAdd,
        .vector_dest = 32U,  // eA
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 2U, 0U},
        .src_is_const = {false, true, true},
    });
    (void)ps_b.AddAlu(ucode::AluInstruction{
        .vector_opc = ucode::AluVectorOpcode::kMax,
        .vector_dest = 0U,  // eM0
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });
    (void)ps_b.AddAlu(ucode::AluInstruction{
        .vector_opc = ucode::AluVectorOpcode::kKillGt,
        .vector_dest = 0U,
        .vector_write_mask = 0x0U,
        .src_reg = {1U, 0U, 0U},
        .src_is_const = {true, false, false},
    });
    (void)ps_b.AddAlu(ucode::AluInstruction{
        .vector_opc = ucode::AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });
    (void)ps_b.AddCf({.opcode = ucode::ControlFlowOpcode::kAlloc,
                      .alloc_type = ucode::AllocType::kMemory,
                      .alloc_size = 0U});
    // Place `mad eA` + `max eM0` BEFORE `alloc colors` and `kill_gt` + `max oC0` AFTER `alloc
    // colors` so even cross-clause `kMemExportCommit` staging is verified live on Apple M6!
    (void)ps_b.AddCf({.opcode = ucode::ControlFlowOpcode::kExec, .address = s_me, .count = 2U});
    (void)ps_b.AddCf({.opcode = ucode::ControlFlowOpcode::kAlloc,
                      .alloc_type = ucode::AllocType::kInterpolators,
                      .alloc_size = 0U});
    (void)ps_b.AddCf(
        {.opcode = ucode::ControlFlowOpcode::kExecEnd, .address = s_me + 2U, .count = 2U});

    const auto vs = BuildPosColorVsUcode(0U);
    const auto ps_me = ps_b.Build();
    const auto ps_plain = BuildPassThroughPsUcode();
    gpu.OnShaderLoad(ShaderType::kVertex, 0x21000U, vs);
    gpu.OnShaderLoad(ShaderType::kPixel, 0x22000U, ps_me);

    RegisterFile& regs = gpu.command_processor()->register_file();
    ConfigureStandardPassState(regs, k_w, k_h);
    // Flat-shade interp0 (param_shade [15:0] bit 0 = 0) so vertex values (1, elem_index, payload,
    // alpha) arrive exact with zero interpolation blur!
    regs.Write(Register::kSqInterpolatorCntl, 0xFFFFFFFEU);

    constexpr std::uint32_t k_me_phys = 0x00600000U;
    auto* me_words = reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_me_phys));
    for (std::size_t i = 0U; i < 64U; ++i) {
      me_words[i] = 0xCAFEBABEU;
    }

    // Authentic retail Xbox 360 GPU_MEMEXPORT_STREAM_CONSTANT in PS c[0] (256 + 0):
    //   w0 = (k_me_phys >> 2) | (1u << 30)
    //   w1 = 0x4B000000u
    //   w2 = 0u (Endian::kNone) | (0x26u << 8) (k_32_32_32_32_FLOAT) | (1u << 16) | (0x4B0u << 20)
    //   w3 = 0x4B000000u | 16u (max_elements = 16)
    const Float4 stream_c0{
        .x = std::bit_cast<float>(((k_me_phys >> 2U) & 0x3FFFFFFFU) | (1U << 30U)),
        .y = std::bit_cast<float>(0x4B000000U),
        .z = std::bit_cast<float>((0x26U << 8U) | (1U << 16U) | (0x4B0U << 20U)),
        .w = std::bit_cast<float>(0x4B000000U | 16U),
    };
    regs.SetFloat4Constant(256U + 0U, stream_c0);
    regs.SetFloat4Constant(256U + 1U, Float4{.x = -10.0F, .y = -10.0F, .z = -10.0F, .w = 0.5F});
    regs.SetFloat4Constant(256U + 2U, Float4{.x = 0.0F, .y = 1.0F, .z = 0.0F, .w = 0.0F});

    // Enable Tier-A alpha test (alpha_func = kGreaterEqual, ref = 0.75) to ALSO verify alpha-test
    // discard suppresses memexport!
    RbColorControl cc{};
    cc.set_alpha_test_enable(true);
    cc.set_alpha_func(CompareFunction::kGreaterEqual);
    regs.Write(Register::kRbColorControl, cc.raw);
    regs.WriteFloat(Register::kRbAlphaRef, 0.75F);

    // Three quads:
    //   [0..5]   Killed by `kill_gt` (r0.w = 0.1 < 0.5) targeting elem 1 -> MUST stay 0xCAFEBABE!
    //   [6..11]  Survives `kill_gt` (r0.w = 0.6 >= 0.5) BUT killed by Tier-A alpha test
    //            (0.6 < 0.75) targeting elem 2 -> MUST stay 0xCAFEBABE!
    //   [12..17] Survives BOTH (`r0.w = 1.0 >= 0.75`) targeting elem 3 -> writes (1.0, 3.0, 42.5,
    //   1.0)!
    constexpr std::uint32_t k_vb_me = 0x00610000U;
    const std::array<VertexPosColor4, 18U> me_quads = {{
        // Quad 0 (left third): elem 1, w=0.1 -> killed by kill_gt
        {-0.9F, 0.5F, 0.5F, 1.0F, 1.0F, 1.0F, 99.0F, 0.1F},
        {-0.4F, 0.5F, 0.5F, 1.0F, 1.0F, 1.0F, 99.0F, 0.1F},
        {-0.9F, -0.5F, 0.5F, 1.0F, 1.0F, 1.0F, 99.0F, 0.1F},
        {-0.4F, 0.5F, 0.5F, 1.0F, 1.0F, 1.0F, 99.0F, 0.1F},
        {-0.4F, -0.5F, 0.5F, 1.0F, 1.0F, 1.0F, 99.0F, 0.1F},
        {-0.9F, -0.5F, 0.5F, 1.0F, 1.0F, 1.0F, 99.0F, 0.1F},
        // Quad 1 (middle third): elem 2, w=0.6 -> killed by alpha_test (< 0.75)
        {-0.2F, 0.5F, 0.5F, 1.0F, 1.0F, 2.0F, 88.0F, 0.6F},
        {0.2F, 0.5F, 0.5F, 1.0F, 1.0F, 2.0F, 88.0F, 0.6F},
        {-0.2F, -0.5F, 0.5F, 1.0F, 1.0F, 2.0F, 88.0F, 0.6F},
        {0.2F, 0.5F, 0.5F, 1.0F, 1.0F, 2.0F, 88.0F, 0.6F},
        {0.2F, -0.5F, 0.5F, 1.0F, 1.0F, 2.0F, 88.0F, 0.6F},
        {-0.2F, -0.5F, 0.5F, 1.0F, 1.0F, 2.0F, 88.0F, 0.6F},
        // Quad 2 (right third): elem 3, w=1.0 -> survives!
        {0.4F, 0.5F, 0.5F, 1.0F, 1.0F, 3.0F, 42.5F, 1.0F},
        {0.9F, 0.5F, 0.5F, 1.0F, 1.0F, 3.0F, 42.5F, 1.0F},
        {0.4F, -0.5F, 0.5F, 1.0F, 1.0F, 3.0F, 42.5F, 1.0F},
        {0.9F, 0.5F, 0.5F, 1.0F, 1.0F, 3.0F, 42.5F, 1.0F},
        {0.9F, -0.5F, 0.5F, 1.0F, 1.0F, 3.0F, 42.5F, 1.0F},
        {0.4F, -0.5F, 0.5F, 1.0F, 1.0F, 3.0F, 42.5F, 1.0F},
    }};
    WriteBeVertices(mem, k_vb_me, me_quads);
    ConfigureVfc(regs, 0U, k_vb_me, static_cast<std::uint32_t>(me_quads.size() * 8U),
                 Endian::k8in32);

    DrawCallInfo me_draw{};
    me_draw.primitive_type = PrimitiveType::kTriangleList;
    me_draw.index_source = IndexSource::kAutoIndex;
    me_draw.index_count = 18U;
    gpu.OnDraw(me_draw);

    // Because `frame_has_memexport == true`, OnMemoryWrite MUST flush & await GPU completion!
    gpu.OnMemoryWrite(0x00100004U, 2U, false, Endian::k8in32);
    CHECK_FALSE(gpu.context()->IsFrameActive());

    // Elem 1 (offset 4..7 words) & Elem 2 (offset 8..11 words) MUST remain 0xCAFEBABE!
    CHECK(me_words[4U] == 0xCAFEBABEU);
    CHECK(me_words[5U] == 0xCAFEBABEU);
    CHECK(me_words[8U] == 0xCAFEBABEU);
    CHECK(me_words[9U] == 0xCAFEBABEU);

    // Elem 3 (offset 12..15 words) MUST contain (1.0f, 3.0f, 42.5f, 1.0f)!
    CHECK(std::abs(std::bit_cast<float>(me_words[12U]) - 1.0F) < 1e-4F);
    CHECK(std::abs(std::bit_cast<float>(me_words[13U]) - 3.0F) < 1e-4F);
    CHECK(std::abs(std::bit_cast<float>(me_words[14U]) - 42.5F) < 1e-4F);
    CHECK(std::abs(std::bit_cast<float>(me_words[15U]) - 1.0F) < 1e-4F);

    // 4. Verify P1-1: changing SQ_INTERPOLATOR_CNTL centroid/flat masks on 4x MSAA does NOT
    //    recompile the vertex shader!
    regs.Write(Register::kRbColorControl, 0U);
    gpu.OnShaderLoad(ShaderType::kPixel, 0x23000U, ps_plain);
    DrawCallInfo plain_draw = me_draw;
    plain_draw.index_count = 6U;
    plain_draw.base_vertex = 12;
    const std::uint64_t shaders_before_msaa = gpu.pipeline_cache()->Stats().compiled_shaders;
    RbSurfaceInfo si_4x{};
    si_4x.set_surface_pitch(k_w);
    si_4x.set_msaa_samples(MsaaSamples::k4X);
    regs.Write(Register::kRbSurfaceInfo, si_4x.raw);
    regs.Write(Register::kSqInterpolatorCntl, 0xFFFEFFFFU);  // interp0 centroid on 4x MSAA
    gpu.OnDraw(plain_draw);
    CHECK(gpu.pipeline_cache()->Stats().compiled_shaders == shaders_before_msaa);

    // Submit async Swap (frame_has_draws becomes false, zero GPU->RAM write in flight) and verify
    // subsequent OnEventWrite + OnMemoryWrite at start of next frame do NOT trigger bogus GPU
    // fence signals or waits!
    (void)gpu.Swap(0U, k_w, k_h);
    const std::uint64_t post_swap_signals = gpu.context()->Stats().fence_signals;
    const std::uint64_t post_swap_waits = gpu.context()->Stats().fence_waits;
    gpu.OnEventWrite(0x16U);
    gpu.OnMemoryWrite(0x00100008U, 3U, false, Endian::k8in32);
    CHECK(gpu.context()->Stats().fence_signals == post_swap_signals);
    CHECK(gpu.context()->Stats().fence_waits == post_swap_waits);

    // 5. Shutdown() WITHOUT manual FlushTitleShaderArchiveSync() must auto-persist .mtl4archive!
    gpu.Shutdown();
  }

  const char* sv_env = std::getenv("MTL_SHADER_VALIDATION");
  const bool sv_on = (sv_env != nullptr && std::strcmp(sv_env, "1") == 0);
  if (!sv_on) {
    const std::string_view fam = DetectRuntimeGpuFamilyTag();
    const std::filesystem::path arch_path = BuildShaderArchivePath(tmp_cache_dir, 0x434307D4U, fam);
    REQUIRE(std::filesystem::is_regular_file(arch_path));
    CHECK(std::filesystem::file_size(arch_path) >= 64U);

    // Warm relaunch via Metal4GraphicsSystem loads the auto-persisted archive!
    Metal4GraphicsSystem warm_gpu(cfg);
    REQUIRE(warm_gpu.Initialize(&mem));
    REQUIRE(warm_gpu.OpenTitleShaderArchive(0x434307D4U, tmp_cache_dir));
    CHECK(warm_gpu.pipeline_cache()->HasLoadedArchive());
    warm_gpu.Shutdown();
  }

  std::filesystem::remove_all(tmp_cache_dir, ec);
}

// =============================================================================
// Sprint #5 Live Metal 4.1 Test: Bink Linear 256B Row Pitch, 3D LUT tfetch3D
// vol_mag_filter, vfetch_mini r0-Clobber Latch, and Warm Zero-Alloc Hot Path
// =============================================================================
TEST_CASE("Sprint 5 Live Metal 4.1: Bink 640x16 linear 256B pitch, 3D LUT vol_mag_filter, "
          "raw-XDK vfetch_mini r0 latch, and warm zero-alloc shader/draw hot path",
          "[gpu][metal4][sprint5]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Live Metal 4.1 device unavailable in sandboxed ctest.");
  }

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  constexpr std::uint32_t k_w = 32U;
  constexpr std::uint32_t k_h = 16U;
  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_readback_capture = true;
  cfg.enable_async_specialization = false;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&mem));
  RegisterFile& regs = gpu.command_processor()->register_file();
  ConfigureStandardPassState(regs, k_w, k_h);

  // 1. Bink FMV 640x16 linear `k_8` chroma plane: logical width = 640 B, Xenos row_pitch = 768 B.
  //    Populate row y with distinct luma `(16 + y * 14)`, leaving bytes [640..767] = 0 so any
  //    unaligned `storage_width_blocks` (640) untile shifts row 1+ into the zero padding!
  constexpr std::uint32_t k_bink_phys = 0x00880000U;
  {
    std::uint8_t* dst = mem.TranslatePhysical(k_bink_phys);
    std::memset(dst, 0, 768U * 16U);
    for (std::uint32_t y = 0U; y < 16U; ++y) {
      const auto row_val = static_cast<std::uint8_t>(16U + y * 14U);
      std::memset(dst + y * 768U, row_val, 640U);
    }
    mem.dirty_tracker().MarkRangeDirty(k_bink_phys, 0x4000U);

    const auto vs_uv = BuildPosColorVsUcode(0U);
    const auto ps_tex = BuildSampleTex2DPsUcode(1U);
    gpu.OnShaderLoad(ShaderType::kVertex, 0x30000U, vs_uv);
    gpu.OnShaderLoad(ShaderType::kPixel, 0x31000U, ps_tex);

    constexpr std::uint32_t k_vb_phys = 0x00440000U;
    const std::array<VertexPosColor4, 6U> quad = {{
        {-1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F},
        {1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
        {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
        {1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
        {1.0F, -1.0F, 0.5F, 1.0F, 1.0F, 1.0F, 0.0F, 1.0F},
        {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
    }};
    WriteBeVertices(mem, k_vb_phys, quad);
    ConfigureVfc(regs, 0U, k_vb_phys, static_cast<std::uint32_t>(quad.size() * 8U), Endian::k8in32);

    // Swizzle .xxx1 (0 | (0<<3) | (0<<6) | (5<<9) = 0xA00) expands R8 -> (Y, Y, Y, 1).
    const TextureFetchConstant bink_tfc =
        MakeTexFetch2D(k_bink_phys, 640U, 16U, TextureFormat::k_8, Endian::kNone,
                       /*tiled=*/false, 0xA00U);
    regs.SetTextureFetchConstant(1U, bink_tfc);

    DrawCallInfo draw{};
    draw.primitive_type = PrimitiveType::kTriangleList;
    draw.index_source = IndexSource::kAutoIndex;
    draw.index_count = 6U;
    gpu.OnDraw(draw);
    (void)gpu.Swap(0U, k_w, k_h);

    std::vector<std::uint8_t> rgba;
    REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
    // Row 0 -> 16, Row 8 -> 16 + 8*14 = 128, Row 15 -> 16 + 15*14 = 226 (right edge x=30 reads
    // u ~= 610/640 inside valid [0..639], NOT the zeroed [640..767] pitch pad!).
    const auto p_r0 = SampleRgba8(rgba, k_w, 30U, 0U);
    const auto p_r8 = SampleRgba8(rgba, k_w, 30U, 8U);
    const auto p_r15 = SampleRgba8(rgba, k_w, 30U, 15U);
    CHECK(std::abs(static_cast<int>(p_r0[0]) - 16) <= 2);
    CHECK(std::abs(static_cast<int>(p_r8[0]) - 128) <= 2);
    CHECK(std::abs(static_cast<int>(p_r15[0]) - 226) <= 2);
  }

  // 2. Live GPU raw-XDK `vfetch_full r0, r0.x, vf0` + `vfetch_mini r1, vf0`:
  //    vfetch_full overwrites r0 with vertex position, while vfetch_mini fetches per-vertex RGBA
  //    color from offset 4 dwords using `vfetch_latched_vidx`!
  {
    // Slot 0: Exec(2, cnt=2, fetch*2) + Alloc(pos)
    // Slot 1: Alloc(interpolators, size=1, 0xC400) + ExecEnd(4, cnt=2, alu)
    // Slot 2: vfetch_full r0.xyzw, r0.x, vf0 (float4 @ offset 0, stride 8)
    // Slot 3: vfetch_mini r1.xyzw, vf0 (float4 @ offset 4, garbage low stride byte 0xFF)
    // Slot 4: export oPos = max(r0, r0)
    // Slot 5: export o0 = max(r1, r1)
    constexpr std::array<std::uint32_t, 6U * 3U> k_latch_vs = {
        0x00052002U, 0x00001000U, 0xC2000000U, 0x00000001U, 0x2004C400U, 0x20000000U,
        0x00080000U, 0x00262688U, 0x00000008U, 0x00081000U, 0x40262688U, 0x000004FFU,
        0xC80F803EU, 0x00000000U, 0xC2000000U, 0xC80F8000U, 0x00000000U, 0xC2010100U,
    };
    // Pass-through PS: oC0 = r0
    constexpr std::array<std::uint32_t, 2U * 3U> k_passthru_ps = {
        0x00000000U, 0x1001C400U, 0x20000000U, 0xC80F8000U, 0x00000000U, 0xC2000000U,
    };

    gpu.OnShaderLoad(ShaderType::kVertex, 0x32000U, k_latch_vs);
    gpu.OnShaderLoad(ShaderType::kPixel, 0x33000U, k_passthru_ps);

    constexpr std::uint32_t k_vb_latch = 0x00450000U;
    // Full left-half rectangle [-1, 0] x [-1, 1] = green (0, 1, 0, 1) (vertices 0..5);
    // full right-half rectangle [0, 1] x [-1, 1] = blue (0, 0, 1, 1) (vertices 6..11).
    // If vfetch_mini read clobbered `r[0].x` (-1.0..+1.0) instead of `vfetch_latched_vidx`
    // (0..11), vertices 6..11 would read vertex 0/1's green color instead of blue!
    const std::array<VertexPosColor4, 12U> split_quad = {{
        {-1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
        {0.0F, 1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
        {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
        {0.0F, 1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
        {0.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
        {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
        {0.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F},
        {1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F},
        {0.0F, -1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F},
        {1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F},
        {1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F},
        {0.0F, -1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F},
    }};
    WriteBeVertices(mem, k_vb_latch, split_quad);
    ConfigureVfc(regs, 0U, k_vb_latch, static_cast<std::uint32_t>(split_quad.size() * 8U),
                 Endian::k8in32);

    DrawCallInfo draw{};
    draw.primitive_type = PrimitiveType::kTriangleList;
    draw.index_source = IndexSource::kAutoIndex;
    draw.index_count = 12U;
    gpu.OnDraw(draw);
    (void)gpu.Swap(0U, k_w, k_h);

    std::vector<std::uint8_t> rgba;
    REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
    const auto p_left = SampleRgba8(rgba, k_w, 8U, 8U);
    const auto p_right = SampleRgba8(rgba, k_w, 24U, 8U);
    CHECK(p_left[1] >= 250U);
    CHECK(p_left[2] <= 5U);
    CHECK(p_right[1] <= 5U);
    CHECK(p_right[2] >= 250U);

    // 3. Warm zero-alloc shader-switch & draw hot-path invariant:
    //    Alternating warm shaders via OnShaderLoad MUST perform zero heap allocations in our C++
    //    shader/PSO lookup fast path, and 32 warm draws execute with 0 cold shader/PSO compiles.
    const auto vs_alt = BuildPosColorVsUcode(0U);
    gpu.OnShaderLoad(ShaderType::kVertex, 0x30000U, vs_alt);
    gpu.OnDraw(draw);
    (void)gpu.Swap(0U, k_w, k_h);

    const std::uint64_t cold_shaders_before = gpu.pipeline_cache()->Stats().compiled_shaders;
    const std::uint64_t cold_psos_before =
        gpu.pipeline_cache()->Stats().compiled_unspecialized_psos +
        gpu.pipeline_cache()->Stats().specialized_psos;

    malloc_statistics_t m_before{};
    malloc_statistics_t m_after{};
    @autoreleasepool {
      malloc_zone_statistics(malloc_default_zone(), &m_before);
      for (int i = 0; i < 64; ++i) {
        gpu.OnShaderLoad(ShaderType::kVertex, 0x32000U, k_latch_vs);
        gpu.OnShaderLoad(ShaderType::kVertex, 0x30000U, vs_alt);
        gpu.OnShaderLoad(ShaderType::kPixel, 0x33000U, k_passthru_ps);
      }
      malloc_zone_statistics(malloc_default_zone(), &m_after);
    }
    CHECK(m_after.blocks_in_use <= m_before.blocks_in_use);

    for (int i = 0; i < 32; ++i) {
      gpu.OnShaderLoad(ShaderType::kVertex, 0x32000U, k_latch_vs);
      gpu.OnDraw(draw);
      gpu.OnShaderLoad(ShaderType::kVertex, 0x30000U, vs_alt);
      gpu.OnDraw(draw);
    }
    (void)gpu.Swap(0U, k_w, k_h);
    CHECK(gpu.pipeline_cache()->Stats().compiled_shaders == cold_shaders_before);
    CHECK((gpu.pipeline_cache()->Stats().compiled_unspecialized_psos +
           gpu.pipeline_cache()->Stats().specialized_psos) == cold_psos_before);
  }

  gpu.Shutdown();
}

TEST_CASE("Sprint 5 Wave 2: PWL/sRGB present [SHOT-01/02], mid-frame VRR snapshot [GPU-NEW-02], "
          "Tier-B ROV VizQuery [GPU-NEW-06] & resolution_scale preservation [APP-NEW-04]",
          "[gpu][metal4][sprint5][wave2]") {
  // 1. CPU-verifiable resolution_scale clamping & SetDisplayMode preservation (runs in sandbox!).
  RegisterResolutionScaleCVar();
  auto& cvars = xello::base::CVarRegistry::Instance();
  struct RestoreResScale {
    xello::base::CVarRegistry& reg;
    ~RestoreResScale() noexcept {
      try {
        (void)reg.Set<std::int64_t>("gpu.resolution_scale", 1,
                                    xello::base::CVarSource::kRuntimeOverride);
      } catch (...) {  // NOLINT(bugprone-empty-catch)
        // Best-effort CVar restoration during test teardown.
      }
    }
  } restore_scale{cvars};

  {
    NullGraphicsConfig null_cfg{.enable_vblank_thread = false};
    NullGraphicsSystem null_gs(null_cfg);
    CHECK(null_gs.GetResolutionScale() == 1U);
    null_gs.SetResolutionScale(2U);
    CHECK(null_gs.GetResolutionScale() == 2U);
    null_gs.SetResolutionScale(99U);
    CHECK(null_gs.GetResolutionScale() == 3U);
  }

  {
    Metal4GraphicsConfig uninit_cfg{};
    uninit_cfg.default_width = 1280U;
    uninit_cfg.default_height = 720U;
    uninit_cfg.enable_vblank_thread = false;
    uninit_cfg.start_command_processor_thread = false;
    Metal4GraphicsSystem uninit_gpu(uninit_cfg);
    uninit_gpu.SetResolutionScale(2U);
    CHECK(uninit_gpu.GetResolutionScale() == 2U);
    // [S6-GPU-03]: Internal eDRAM RTs stay at native 1x guest dimensions; MetalFX scales to 2x/3x
    // at presentation time without inflating eDRAM pitch or breaking sub-pixel offsets.
    CHECK(uninit_gpu.RenderTargetWidth() == 1280U);
    CHECK(uninit_gpu.RenderTargetHeight() == 720U);
    // SetDisplayMode(1280x720) must preserve 2x presentation scale while reporting 1280x720!
    DisplayMode dm{.width = 1280U, .height = 720U};
    uninit_gpu.SetDisplayMode(dm);
    CHECK(uninit_gpu.GetCurrentDisplayMode().width == 1280U);
    CHECK(uninit_gpu.GetCurrentDisplayMode().height == 720U);
    CHECK(uninit_gpu.GetResolutionScale() == 2U);
    uninit_gpu.SetResolutionScale(1U);
  }

  if (!RequireLiveMetal4Device()) {
    SKIP("Live Metal 4.1 device unavailable in sandboxed ctest.");
  }

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  constexpr std::uint32_t k_w = 64U;
  constexpr std::uint32_t k_h = 64U;
  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_readback_capture = true;
  cfg.enable_tier_b_rov = true;
  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&mem));

  // 2. [S6-GPU-03] Live SetResolutionScale(2U) + SetDisplayMode({64, 64}) keeps native 1x
  //    internal eDRAM RT dimensions (64x64) while preserving 2x MetalFX presentation scale!
  gpu.SetResolutionScale(2U);
  CHECK(gpu.GetResolutionScale() == 2U);
  CHECK(gpu.RenderTargetWidth() == k_w);
  CHECK(gpu.RenderTargetHeight() == k_h);
  gpu.SetDisplayMode(DisplayMode{.width = k_w, .height = k_h});
  CHECK(gpu.GetResolutionScale() == 2U);
  CHECK(gpu.RenderTargetWidth() == k_w);
  CHECK(gpu.RenderTargetHeight() == k_h);
  gpu.SetResolutionScale(1U);
  CHECK(gpu.RenderTargetWidth() == k_w);
  CHECK(gpu.RenderTargetHeight() == k_h);

  // 3. [S6-GPU-01] RE: Revelations 2 linear-SDR RGBA16Float (k_8_8_8_8 + kGamma) -> sRGB readback:
  //    true black (0,0,0) -> RGB(0,0,0); dark PWL code 2 -> preserved dark sRGB ~RGB(6,6,6)
  //    (NOT crushed to black by an overly aggressive 1/255 linear floor!); midtone PWL -> sRGB.
  constexpr std::uint32_t k_fb_rev2 = 0x00600000U;
  auto* rev2_ram = reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_fb_rev2));
  for (std::uint32_t y = 0U; y < k_h; ++y) {
    for (std::uint32_t x = 0U; x < k_w; ++x) {
      std::uint32_t word = 0xFF000000U;
      if (y >= 16U && y < 32U) {
        word = 0xFF020202U;  // PWL code 2 -> linear ~0.00196 -> sRGB ~6
      } else if (y >= 32U) {
        word = 32U | (52U << 8U) | (155U << 16U) | (255U << 24U);
      }
      rev2_ram[y * k_w + x] = word;
    }
  }
  mem.dirty_tracker().MarkRangeDirty(k_fb_rev2, k_w * k_h * 4U);
  const TextureFetchConstant tfc_rev2 = MakeTexFetch2D(
      k_fb_rev2, k_w, k_h, TextureFormat::k_8_8_8_8, Endian::kNone, /*tiled=*/false, 0x688U,
      TextureSign::kGamma, TextureSign::kGamma, TextureSign::kGamma, TextureSign::kUnsigned);
  SwapSurfaceInfo swap_rev2{};
  swap_rev2.frontbuffer_ptr = k_fb_rev2;
  swap_rev2.width = k_w;
  swap_rev2.height = k_h;
  swap_rev2.fetch_words = tfc_rev2.words;
  swap_rev2.has_fetch = true;
  (void)gpu.SwapSurface(swap_rev2);

  std::vector<std::uint8_t> rgba;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  const auto p_rev2_black = SampleRgba8(rgba, k_w, 16U, 8U);
  const auto p_rev2_dark = SampleRgba8(rgba, k_w, 16U, 24U);
  const auto p_rev2_logo = SampleRgba8(rgba, k_w, 16U, 48U);
  CHECK(p_rev2_black[0] == 0U);
  CHECK(p_rev2_black[1] == 0U);
  CHECK(p_rev2_black[2] == 0U);
  CHECK(p_rev2_dark[0] >= 5U);
  CHECK(p_rev2_dark[0] <= 8U);
  CHECK(p_rev2_logo[0] >= 44U);
  CHECK(p_rev2_logo[1] >= 55U);
  CHECK(p_rev2_logo[2] >= 160U);

  // 4. [S6-GPU-01] Forza Motorsport 4 unlinearized PWL frontbuffer (sign=kUnsigned +
  //    pwl_gamma_ramp): true black hits RGB(0,0,0), dark PWL code 2 preserves sRGB ~6, and
  //    PWL(32,52,155) decodes PWL -> sRGB without double-gamma darkening!
  const TextureFetchConstant tfc_fm4 = MakeTexFetch2D(k_fb_rev2, k_w, k_h, TextureFormat::k_8_8_8_8,
                                                      Endian::kNone, /*tiled=*/false, 0x688U);
  SwapSurfaceInfo swap_fm4{};
  swap_fm4.frontbuffer_ptr = k_fb_rev2;
  swap_fm4.width = k_w;
  swap_fm4.height = k_h;
  swap_fm4.fetch_words = tfc_fm4.words;
  swap_fm4.has_fetch = true;
  swap_fm4.pwl_gamma_ramp = true;
  (void)gpu.SwapSurface(swap_fm4);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  const auto p_fm4_letterbox = SampleRgba8(rgba, k_w, 16U, 8U);
  const auto p_fm4_dark = SampleRgba8(rgba, k_w, 16U, 24U);
  const auto p_fm4_mid = SampleRgba8(rgba, k_w, 16U, 48U);
  CHECK(p_fm4_letterbox[0] == 0U);
  CHECK(p_fm4_letterbox[1] == 0U);
  CHECK(p_fm4_letterbox[2] == 0U);
  CHECK(p_fm4_dark[0] >= 5U);
  CHECK(p_fm4_dark[0] <= 8U);
  CHECK(p_fm4_mid[2] >= 160U);

  // 4b. [S6-GPU-01] k_2_10_10_10_AS_16_16_16_16 with sign=kUnsigned MUST NOT apply forced PWL
  //     (no double-gamma darkening on mid-grey 512/1023 ~= 0.50 -> RGB ~128, NOT ~64!).
  constexpr std::uint32_t k_fb_as16 = 0x00620000U;
  auto* as16_ram = reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_fb_as16));
  // Packed 2_10_10_10: R=512, G=512, B=512, A=3
  const std::uint32_t mid_2101010 = 512U | (512U << 10U) | (512U << 20U) | (3U << 30U);
  std::fill_n(as16_ram, k_w * k_h, mid_2101010);
  mem.dirty_tracker().MarkRangeDirty(k_fb_as16, k_w * k_h * 4U);
  const TextureFetchConstant tfc_as16 =
      MakeTexFetch2D(k_fb_as16, k_w, k_h, TextureFormat::k_2_10_10_10_AS_16_16_16_16, Endian::kNone,
                     /*tiled=*/false, 0x688U);
  SwapSurfaceInfo swap_as16{};
  swap_as16.frontbuffer_ptr = k_fb_as16;
  swap_as16.width = k_w;
  swap_as16.height = k_h;
  swap_as16.fetch_words = tfc_as16.words;
  swap_as16.has_fetch = true;
  (void)gpu.SwapSurface(swap_as16);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  const auto p_as16 = SampleRgba8(rgba, k_w, 16U, 16U);
  CHECK(p_as16[0] >= 120U);
  CHECK(p_as16[0] <= 136U);

  // 5. [GPU-NEW-02] VRR DisplayLink tick succeeds via standalone command buffer + snapshot texture
  //    EVEN WHILE context()->IsFrameActive() == true!
  @autoreleasepool {
    CAMetalLayer* layer = [CAMetalLayer layer];
    layer.device = MTLCreateSystemDefaultDevice();
    layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    layer.drawableSize = CGSizeMake(64.0, 64.0);
    layer.framebufferOnly = NO;
    id<CAMetalDrawable> drawable = [layer nextDrawable];
    REQUIRE(drawable != nil);

    REQUIRE(gpu.AttachPresentationLayer((__bridge void*)layer));
    (void)gpu.SwapSurface(swap_fm4);

    // Open an active guest frame so context()->IsFrameActive() == true during the VRR tick!
    REQUIRE(gpu.context()->BeginFrame());
    gpu.barrier_tracker()->BeginCommandBuffer();
    REQUIRE(gpu.context()->IsFrameActive());

    const std::uint64_t pres_before = gpu.Stats().display_link.frames_presented;
    DisplayLinkUpdate upd{};
    upd.drawable_handle = (__bridge void*)drawable;
    upd.drawable_texture_handle = (__bridge void*)drawable.texture;
    upd.drawable_width = 64U;
    upd.drawable_height = 64U;
    upd.target_timestamp_s = CACurrentMediaTime() + 0.008;
    upd.target_presentation_timestamp_s = upd.target_timestamp_s + 0.008;
    gpu.display_link()->DispatchSyntheticUpdateForTesting(upd);
    CHECK(gpu.Stats().display_link.frames_presented == pres_before + 1U);
    CHECK(gpu.context()->IsFrameActive());

    gpu.barrier_tracker()->EndCommandBuffer();
    (void)gpu.context()->EndAndCommitFrame();
    gpu.DetachPresentationLayer();
  }

  // 6. [GPU-NEW-06] Tier-B ROV hardware occlusion query (discard_fragment() on occluded ROV quad)
  //    & dirty-page tracking on OnVizQuery + OnEventWriteZpd!
  RegisterEdramModeCVar();
  REQUIRE(cvars.Set<std::string>("gpu.edram_mode", "tier_b",
                                 xello::base::CVarSource::kRuntimeOverride));
  gpu.NotifyEdramFullClear();
  RegisterFile& regs = gpu.command_processor()->register_file();
  ConfigureStandardPassState(regs, k_w, k_h, /*color_base=*/0U, /*depth_base=*/512U);
  RbDepthControl dc{};
  dc.set_z_enable(true);
  dc.set_z_write_enable(true);
  dc.set_z_func(CompareFunction::kLess);
  regs.Write(Register::kRbDepthControl, dc.raw);
  // Clear ROV depth to 1.0 (0xFFFFFF00) before drawing near (0.25) & occluded far (0.75) quads!
  ResolveInfo clr_rov{};
  clr_rov.copy_control.set_copy_command(CopyCommand::kNull);
  clr_rov.copy_control.set_color_clear_enable(true);
  clr_rov.copy_control.set_depth_clear_enable(true);
  clr_rov.depth_clear_value.set_depth_clear(0x00FFFFFFU);
  clr_rov.surface_info = regs.rb_surface_info();
  clr_rov.source_color_info = regs.rb_color_info(0U);
  clr_rov.source_depth_info = regs.rb_depth_info();
  clr_rov.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
  gpu.OnResolve(clr_rov);

  const auto vs = BuildPosColorVsUcode(0U);
  const auto ps = BuildPassThroughPsUcode();
  gpu.OnShaderLoad(ShaderType::kVertex, 0x41000U, vs);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x42000U, ps);

  constexpr std::uint32_t k_vb_rov_viz = 0x00640000U;
  const std::array<VertexPosColor4, 12U> quads = {{
      {-0.5F, 0.5F, 0.25F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {0.5F, 0.5F, 0.25F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {-0.5F, -0.5F, 0.25F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {0.5F, 0.5F, 0.25F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {0.5F, -0.5F, 0.25F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {-0.5F, -0.5F, 0.25F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {-0.5F, 0.5F, 0.75F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {0.5F, 0.5F, 0.75F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {-0.5F, -0.5F, 0.75F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {0.5F, 0.5F, 0.75F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {0.5F, -0.5F, 0.75F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {-0.5F, -0.5F, 0.75F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
  }};
  WriteBeVertices(mem, k_vb_rov_viz, quads);
  ConfigureVfc(regs, 0U, k_vb_rov_viz, static_cast<std::uint32_t>(quads.size() * 8U),
               Endian::k8in32);

  constexpr std::uint32_t k_rov_vis_phys = 0x00650000U;
  constexpr std::uint32_t k_rov_occ_phys = 0x00651000U;
  constexpr std::uint32_t k_rov_zpd_phys = 0x00652000U;
  (void)mem.dirty_tracker().ConsumeDirtyPagesInRange(k_rov_vis_phys, 0x3000U,
                                                     [](std::uint32_t) noexcept {});

  DrawCallInfo d_near{.primitive_type = PrimitiveType::kTriangleList,
                      .index_source = IndexSource::kAutoIndex,
                      .index_count = 6U,
                      .base_vertex = 0};
  gpu.OnVizQuery({.query_id = 3U, .is_end = false, .guest_addr = k_rov_vis_phys});
  gpu.OnDraw(d_near);
  gpu.OnVizQuery({.query_id = 3U, .is_end = true, .guest_addr = k_rov_vis_phys});

  DrawCallInfo d_far = d_near;
  d_far.base_vertex = 6;
  gpu.OnVizQuery({.query_id = 4U, .is_end = false, .guest_addr = k_rov_occ_phys});
  gpu.OnDraw(d_far);
  gpu.OnVizQuery({.query_id = 4U, .is_end = true, .guest_addr = k_rov_occ_phys});
  gpu.OnEventWriteZpd(0x04U, k_rov_zpd_phys);

  std::uint32_t raw_vis = 0U;
  std::uint32_t raw_occ = 0U;
  std::memcpy(&raw_vis, mem.TranslatePhysical(k_rov_vis_phys), 4U);
  std::memcpy(&raw_occ, mem.TranslatePhysical(k_rov_occ_phys), 4U);
  CHECK((GpuEndianSwap32(raw_vis, Endian::k8in32) & ~pm4_viz_query_done_bit) >= 900U);
  CHECK((GpuEndianSwap32(raw_occ, Endian::k8in32) & ~pm4_viz_query_done_bit) == 0U);
  CHECK(mem.dirty_tracker().ConsumeDirtyPagesInRange(k_rov_vis_phys, 4U,
                                                     [](std::uint32_t) noexcept {}) == 1U);
  CHECK(mem.dirty_tracker().ConsumeDirtyPagesInRange(k_rov_occ_phys, 4U,
                                                     [](std::uint32_t) noexcept {}) == 1U);
  CHECK(mem.dirty_tracker().ConsumeDirtyPagesInRange(k_rov_zpd_phys, 4U,
                                                     [](std::uint32_t) noexcept {}) == 1U);

  (void)cvars.Set<std::string>("gpu.edram_mode", "auto", xello::base::CVarSource::kRuntimeOverride);
  gpu.Shutdown();
}

TEST_CASE("Sprint 7 Live Metal 4.1: RE:Rev2 clear-resolve coherence, Diablo III SInt bloom "
          "exp_bias identity & cross-encoder TextureCache WAR barrier",
          "[gpu][metal4]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Live Metal 4.1 device unavailable in sandboxed ctest.");
  }

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  constexpr std::uint32_t k_w = 64U;
  constexpr std::uint32_t k_h = 64U;
  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_readback_capture = true;
  cfg.enable_tier_b_rov = true;
  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&mem));

  auto& cvars = xello::base::CVarRegistry::Instance();
  RegisterEdramModeCVar();
  REQUIRE(
      cvars.Set<std::string>("gpu.edram_mode", "auto", xello::base::CVarSource::kRuntimeOverride));

  RegisterFile& regs = gpu.command_processor()->register_file();
  ConfigureStandardPassState(regs, k_w, k_h, /*color_base=*/0U, /*depth_base=*/512U);

  const auto vs = BuildPosColorVsUcode(0U);
  const auto ps_plain = BuildPassThroughPsUcode();
  const auto ps_tex = BuildSampleTex2DPsUcode(1U);
  gpu.OnShaderLoad(ShaderType::kVertex, 0x71000U, vs);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x72000U, ps_plain);

  // 1. RE:Rev2 pure-white screen regression:
  //    First draw bright white (1,1,1,1) into RT0, then issue a kNull clear-only resolve with
  //    dark clear color (0x10, 0x20, 0x30, 0xFF) followed IMMEDIATELY by a kColor resolve to
  //    guest RAM without an intervening draw. ReopenTierARenderEncoderForResolveLocked MUST
  //    consume pending_color_clears so resolved guest RAM gets dark (0x10,0x20,0x30), NOT white!
  constexpr std::uint32_t k_vb_white = 0x00700000U;
  const std::array<VertexPosColor4, 6U> white_quad = {{
      {-1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F},
      {1.0F, -1.0F, 0.5F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F},
  }};
  WriteBeVertices(mem, k_vb_white, white_quad);
  ConfigureVfc(regs, 0U, k_vb_white, static_cast<std::uint32_t>(white_quad.size() * 8U),
               Endian::k8in32);
  DrawCallInfo full_quad{.primitive_type = PrimitiveType::kTriangleList,
                         .index_source = IndexSource::kAutoIndex,
                         .index_count = 6U,
                         .base_vertex = 0};
  gpu.OnDraw(full_quad);

  // Issue dark clear-only resolve (0xFF102030 -> R=0x10, G=0x20, B=0x30, A=0xFF)
  ResolveInfo dark_clear{};
  dark_clear.copy_control.set_copy_command(CopyCommand::kNull);
  dark_clear.copy_control.set_color_clear_enable(true);
  dark_clear.clear_color = 0xFF102030U;
  dark_clear.surface_info = regs.rb_surface_info();
  dark_clear.source_color_info = regs.rb_color_info(0U);
  dark_clear.source_depth_info = regs.rb_depth_info();
  dark_clear.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
  gpu.OnResolve(dark_clear);

  constexpr std::uint32_t k_clear_dest = 0x00710000U;
  std::memset(mem.TranslatePhysical(k_clear_dest), 0xFF, k_w * k_h * 4U);
  ResolveInfo copy_after_clear{};
  copy_after_clear.copy_control.set_copy_command(CopyCommand::kRaw);
  copy_after_clear.copy_control.set_copy_src_select(0U);
  copy_after_clear.copy_control.set_copy_sample_select(CopySampleSelect::kSample0);
  copy_after_clear.copy_dest_base_phys = k_clear_dest;
  copy_after_clear.copy_dest_pitch.set_copy_dest_pitch(k_w);
  copy_after_clear.copy_dest_pitch.set_copy_dest_height(k_h);
  copy_after_clear.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
  copy_after_clear.copy_dest_info.set_copy_dest_endian(Endian::kNone);
  copy_after_clear.copy_dest_info.set_copy_dest_array(false);  // linear
  copy_after_clear.surface_info = regs.rb_surface_info();
  copy_after_clear.source_color_info = regs.rb_color_info(0U);
  copy_after_clear.source_depth_info = regs.rb_depth_info();
  copy_after_clear.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
  gpu.OnResolve(copy_after_clear);
  // Swap + ReadbackLastFrameRGBA8 waits for GPU completion of the frame containing the resolve.
  SwapSurfaceInfo swap_clear{};
  swap_clear.frontbuffer_ptr = k_clear_dest;
  swap_clear.width = k_w;
  swap_clear.height = k_h;
  swap_clear.fetch_words = MakeTexFetch2D(k_clear_dest, k_w, k_h, TextureFormat::k_8_8_8_8,
                                          Endian::kNone, /*tiled=*/true, 0x688U)
                               .words;
  swap_clear.has_fetch = true;
  (void)gpu.SwapSurface(swap_clear);
  std::vector<std::uint8_t> rgba;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  const auto p_clear = SampleRgba8(rgba, k_w, 32U, 32U);
  CHECK(p_clear[0] < 0x40U);
  CHECK(p_clear[1] < 0x40U);
  CHECK(p_clear[2] < 0x40U);

  std::uint32_t resolved_px = 0U;
  std::memcpy(&resolved_px,
              static_cast<const std::uint8_t*>(mem.TranslatePhysical(k_clear_dest)) +
                  TiledOffset2D(32U, 32U, k_w, 4U),
              4U);
  const auto res_r = static_cast<std::uint8_t>(resolved_px & 0xFFU);
  const auto res_g = static_cast<std::uint8_t>((resolved_px >> 8U) & 0xFFU);
  const auto res_b = static_cast<std::uint8_t>((resolved_px >> 16U) & 0xFFU);
  CHECK(res_r < 0x40U);
  CHECK(res_g < 0x40U);
  CHECK(res_b < 0x40U);

  // 2. Diablo III 4-stage HDR bloom identity:
  //    Stage 1: Draw RGB(0.50, 0.25, 0.75) into k_16_16_16_16 eDRAM with color_exp_bias = +5
  //             (scaled by 2^5 = 32 -> (16, 8, 24) inside [-32, +32] signed eDRAM range).
  //    Stage 2: Resolve to k_16_16_16_16 with dnum = 3 (kSInt) + copy_dest_exp_bias = +10
  //             (scaled by 2^10 = 1024 -> int16 (16384, 8192, 24576)).
  //    Stage 3: Sample back with num_format = 1 (INTEGER) + sign = kSigned + exp_adjust = -15
  //             (scaled by 2^-15 -> recovers exact (0.50, 0.25, 0.75), NO cyan-white blowout!).
  RbColorInfo ci16{};
  ci16.set_color_base(0U);
  ci16.set_color_format(ColorRenderTargetFormat::k_16_16_16_16);
  ci16.set_color_exp_bias(5);
  regs.Write(Register::kRbColorInfo, ci16.raw);

  constexpr std::uint32_t k_vb_bloom = 0x00720000U;
  const std::array<VertexPosColor4, 6U> bloom_quad = {{
      {-1.0F, 1.0F, 0.5F, 1.0F, 0.50F, 0.25F, 0.75F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 0.50F, 0.25F, 0.75F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.50F, 0.25F, 0.75F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 0.50F, 0.25F, 0.75F, 1.0F},
      {1.0F, -1.0F, 0.5F, 1.0F, 0.50F, 0.25F, 0.75F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.50F, 0.25F, 0.75F, 1.0F},
  }};
  WriteBeVertices(mem, k_vb_bloom, bloom_quad);
  ConfigureVfc(regs, 0U, k_vb_bloom, static_cast<std::uint32_t>(bloom_quad.size() * 8U),
               Endian::k8in32);
  gpu.OnDraw(full_quad);

  constexpr std::uint32_t k_bloom_dest = 0x00730000U;
  std::memset(mem.TranslatePhysical(k_bloom_dest), 0, k_w * k_h * 8U);
  ResolveInfo bloom_res{};
  bloom_res.copy_control.set_copy_command(CopyCommand::kRaw);
  bloom_res.copy_control.set_copy_src_select(0U);
  bloom_res.copy_control.set_copy_sample_select(CopySampleSelect::kSample0);
  bloom_res.copy_dest_base_phys = k_bloom_dest;
  bloom_res.copy_dest_pitch.set_copy_dest_pitch(k_w);
  bloom_res.copy_dest_pitch.set_copy_dest_height(k_h);
  bloom_res.copy_dest_info.set_copy_dest_format(ColorFormat::k_16_16_16_16);
  bloom_res.copy_dest_info.set_copy_dest_endian(Endian::kNone);
  bloom_res.copy_dest_info.set_copy_dest_array(false);  // linear
  bloom_res.copy_dest_info.set_copy_dest_number(3U);    // kSInt
  bloom_res.copy_dest_info.set_copy_dest_exp_bias(10);  // +10 -> * 1024
  bloom_res.surface_info = regs.rb_surface_info();
  bloom_res.source_color_info = regs.rb_color_info(0U);
  bloom_res.source_depth_info = regs.rb_depth_info();
  bloom_res.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
  gpu.OnResolve(bloom_res);

  // Reset RT0 to standard 8_8_8_8 (exp_bias = 0) and sample the resolved 16_16_16_16 integer bloom!
  ConfigureStandardPassState(regs, k_w, k_h, /*color_base=*/0U, /*depth_base=*/512U);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x73000U, ps_tex);
  TextureFetchConstant tfc_bloom = MakeTexFetch2D(
      k_bloom_dest, k_w, k_h, TextureFormat::k_16_16_16_16, Endian::kNone, /*tiled=*/true, 0x688U,
      TextureSign::kSigned, TextureSign::kSigned, TextureSign::kSigned, TextureSign::kSigned);
  // Set SQ_TEX_3 bit 0 = 1 (num_format = INTEGER) and bits [18:13] = -15 (6-bit signed = 0x31)!
  tfc_bloom.words[3] |= 1U;
  tfc_bloom.words[3] =
      (tfc_bloom.words[3] & ~(0x3FU << 13U)) | ((static_cast<std::uint32_t>(-15) & 0x3FU) << 13U);
  regs.SetTextureFetchConstant(1U, tfc_bloom);
  constexpr std::uint32_t k_vb_uv = 0x00740000U;
  const std::array<VertexPosColor4, 6U> uv_quad = {{
      {-1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {1.0F, -1.0F, 0.5F, 1.0F, 1.0F, 1.0F, 0.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
  }};
  WriteBeVertices(mem, k_vb_uv, uv_quad);
  ConfigureVfc(regs, 0U, k_vb_uv, static_cast<std::uint32_t>(uv_quad.size() * 8U), Endian::k8in32);
  gpu.OnDraw(full_quad);

  constexpr std::uint32_t k_bloom_fb = 0x00750000U;
  ResolveInfo bloom_out = copy_after_clear;
  bloom_out.copy_dest_base_phys = k_bloom_fb;
  bloom_out.source_color_info = regs.rb_color_info(0U);
  gpu.OnResolve(bloom_out);
  SwapSurfaceInfo swap_bloom{};
  swap_bloom.frontbuffer_ptr = k_bloom_fb;
  swap_bloom.width = k_w;
  swap_bloom.height = k_h;
  swap_bloom.fetch_words = MakeTexFetch2D(k_bloom_fb, k_w, k_h, TextureFormat::k_8_8_8_8,
                                          Endian::kNone, /*tiled=*/true, 0x688U)
                               .words;
  swap_bloom.has_fetch = true;
  (void)gpu.SwapSurface(swap_bloom);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  const auto p_bloom = SampleRgba8(rgba, k_w, 32U, 32U);
  // Expect ~(128, 64, 191) — NOT saturated cyan-white (255, 255, 255)!
  CHECK(p_bloom[0] >= 112U);
  CHECK(p_bloom[0] <= 144U);
  CHECK(p_bloom[1] >= 48U);
  CHECK(p_bloom[1] <= 80U);
  CHECK(p_bloom[2] >= 175U);
  CHECK(p_bloom[2] <= 207U);

  // 3. MCLA / RE:Rev2 cross-encoder TextureCache WAR barrier regression:
  //    Upload two distinct uncompressed textures back-to-back into separate draws within the same
  //    frame (reusing TextureCache's shared linear_staging_buf across separate compute encoders).
  //    64x64 k_8_8_8_8 matches the Xenos 256-byte linear row stride exactly (64 px/row).
  constexpr std::uint32_t k_tex_red = 0x00760000U;
  constexpr std::uint32_t k_tex_blue = 0x00770000U;
  std::fill_n(reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_tex_red)), 64U * 64U,
              0xFF0000FFU);  // R=255, G=0, B=0, A=255
  std::fill_n(reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_tex_blue)), 64U * 64U,
              0xFFFF0000U);  // R=0, G=0, B=255, A=255
  mem.dirty_tracker().MarkRangeDirty(k_tex_red, 64U * 64U * 4U);
  mem.dirty_tracker().MarkRangeDirty(k_tex_blue, 64U * 64U * 4U);

  const TextureFetchConstant tfc_red =
      MakeTexFetch2D(k_tex_red, 64U, 64U, TextureFormat::k_8_8_8_8, Endian::kNone, false, 0x688U);
  const TextureFetchConstant tfc_blue =
      MakeTexFetch2D(k_tex_blue, 64U, 64U, TextureFormat::k_8_8_8_8, Endian::kNone, false, 0x688U);
  // Left half = red texture, right half = blue texture (2 back-to-back draws & uploads).
  constexpr std::uint32_t k_vb_lr = 0x00780000U;
  const std::array<VertexPosColor4, 12U> lr_quads = {{
      {-1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F},
      {0.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {0.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {0.0F, -1.0F, 0.5F, 1.0F, 1.0F, 1.0F, 0.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {0.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {0.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {1.0F, -1.0F, 0.5F, 1.0F, 1.0F, 1.0F, 0.0F, 1.0F},
      {0.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
  }};
  WriteBeVertices(mem, k_vb_lr, lr_quads);
  ConfigureVfc(regs, 0U, k_vb_lr, static_cast<std::uint32_t>(lr_quads.size() * 8U), Endian::k8in32);
  regs.SetTextureFetchConstant(1U, tfc_red);
  gpu.OnDraw(DrawCallInfo{.primitive_type = PrimitiveType::kTriangleList,
                          .index_source = IndexSource::kAutoIndex,
                          .index_count = 6U,
                          .base_vertex = 0});
  regs.SetTextureFetchConstant(1U, tfc_blue);
  gpu.OnDraw(DrawCallInfo{.primitive_type = PrimitiveType::kTriangleList,
                          .index_source = IndexSource::kAutoIndex,
                          .index_count = 6U,
                          .base_vertex = 6});
  gpu.OnResolve(bloom_out);
  (void)gpu.SwapSurface(swap_bloom);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  const auto p_left = SampleRgba8(rgba, k_w, 16U, 32U);
  const auto p_right = SampleRgba8(rgba, k_w, 48U, 32U);
  CHECK(p_left[0] >= 240U);
  CHECK(p_left[2] <= 15U);
  CHECK(p_right[0] <= 15U);
  CHECK(p_right[2] >= 240U);

  gpu.Shutdown();
}

// =============================================================================
// Sprint 8 CPU + Live Metal 4.1 Golden Tests:
//   1. Predicated Tiling resolve rect PA_SC_WINDOW_OFFSET + PA_SC_SCREEN_SCISSOR + 6-face cubemap
//   2. Live 3-strip Predicated Tiling accumulation (Tier-A 2x MSAA & Tier-B ROV 4x MSAA, zero seam)
//   3. Live FP32 HDR RB_BLEND_RED/GREEN/BLUE/ALPHA constant blend (>1.0 & negative) on 7e3 & FP16
//   4. Live Tier-A Dual-Source SRC1 blending + MRT automatic Tier-B ROV escalation
//   5. Live Dynamic 6-face cubemap resolve + Tier-A 20e4 depth-as-color (0..39 <-> 40..79) resolve
// =============================================================================

namespace {

[[nodiscard]] std::vector<std::uint32_t> BuildDualSourceConstPsUcode() {
  Sprint3UcodeBuilder b;
  const std::uint32_t alu0 = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,  // oC0 = c0
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 0U, 0U},
      .src_is_const = {true, true, false},
  });
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 1U,  // oC1 (SRC1) = c1
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
      .src_is_const = {true, true, false},
  });
  (void)b.AddCf({.opcode = ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = ucode::AllocType::kInterpolators,
                 .alloc_size = 0U});
  (void)b.AddCf({.opcode = ucode::ControlFlowOpcode::kExecEnd, .address = alu0, .count = 2U});
  return b.Build();
}

}  // namespace

TEST_CASE("Sprint 8 CPU: Predicated Tiling Resolve Rects (PA_SC_WINDOW_OFFSET/SCREEN_SCISSOR) & "
          "6-Face Cubemap Slice Offsets",
          "[gpu][metal4][edram][sprint8]") {
  // 1. 3-strip 1280x720 Predicated Tiling (tile heights 256, 256, 208) with negative window_offset.
  const std::array<std::uint32_t, 3U> tile_tops = {0U, 256U, 512U};
  const std::array<std::uint32_t, 3U> tile_heights = {256U, 256U, 208U};
  for (std::size_t t = 0U; t < 3U; ++t) {
    ResolveInfo info{};
    info.copy_control.set_copy_src_select(0U);
    info.copy_control.set_color_clear_enable(true);
    info.copy_dest_base_phys = 0x01000000U;
    info.copy_dest_pitch.set_copy_dest_pitch(1280U);
    info.copy_dest_pitch.set_copy_dest_height(720U);
    info.copy_dest_pixel_offset = (tile_tops[t] << 16U);
    info.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
    info.copy_dest_info.set_copy_dest_array(false);
    info.window_scissor = ScissorRect{
        .left = 0U,
        .top = tile_tops[t],
        .right = 1280U,
        .bottom = tile_tops[t] + tile_heights[t],
        .window_offset_disable = false,
    };
    info.window_offset.set_window_x_offset(0);
    info.window_offset.set_window_y_offset(-static_cast<std::int32_t>(tile_tops[t]));

    const EdramColorResolveRequest creq = EdramManager::BuildColorResolveRequest(info, 1280U, 720U);
    CHECK(creq.rect_x == 0U);
    CHECK(creq.rect_y == 0U);
    CHECK(creq.rect_width == 1280U);
    CHECK(creq.rect_height == tile_heights[t]);
    CHECK(creq.dest_offset_x == 0U);
    CHECK(creq.dest_offset_y == tile_tops[t]);

    const EdramDepthTransferRequest dreq =
        EdramManager::BuildDepthResolveRequest(info, 1280U, 720U);
    CHECK(dreq.rect_x == 0U);
    CHECK(dreq.rect_y == 0U);
    CHECK(dreq.rect_width == 1280U);
    CHECK(dreq.rect_height == tile_heights[t]);
    CHECK(dreq.guest_offset_y == tile_tops[t]);
  }

  // 2. window_offset_disable = true ignores PA_SC_WINDOW_OFFSET; screen_scissor clips post-offset.
  {
    ResolveInfo info{};
    info.copy_dest_base_phys = 0x01000000U;
    info.copy_dest_pitch.set_copy_dest_pitch(1280U);
    info.copy_dest_pitch.set_copy_dest_height(720U);
    info.window_scissor = ScissorRect{
        .left = 64U,
        .top = 128U,
        .right = 640U,
        .bottom = 384U,
        .window_offset_disable = true,
    };
    info.screen_scissor = ScissorRect{.left = 100U, .top = 160U, .right = 500U, .bottom = 300U};
    info.window_offset.set_window_x_offset(-64);
    info.window_offset.set_window_y_offset(-128);
    const EdramColorResolveRequest creq = EdramManager::BuildColorResolveRequest(info, 1280U, 720U);
    CHECK(creq.rect_x == 100U);
    CHECK(creq.rect_y == 160U);
    CHECK(creq.rect_width == 400U);
    CHECK(creq.rect_height == 140U);
  }

  // 3. Dynamic 6-face cubemap / 2D-array slice offset (4 KiB-aligned 32x32 tiled slices).
  {
    constexpr std::uint32_t k_cube_base = 0x02000000U;
    constexpr std::uint32_t k_slice_64x64_rgba8 = 64U * 64U * 4U;  // 16,384 B (4 KiB aligned)
    for (std::uint32_t face = 0U; face < 6U; ++face) {
      ResolveInfo info{};
      info.copy_dest_base_phys = k_cube_base;
      info.copy_dest_pitch.set_copy_dest_pitch(64U);
      info.copy_dest_pitch.set_copy_dest_height(64U);
      info.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
      info.copy_dest_info.set_copy_dest_array(true);
      info.copy_dest_info.set_copy_dest_slice(face);
      info.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = 64U, .bottom = 64U};

      const EdramColorResolveRequest creq = EdramManager::BuildColorResolveRequest(info, 64U, 64U);
      CHECK(creq.dest_base_bytes == k_cube_base + (face * k_slice_64x64_rgba8));

      const EdramDepthTransferRequest dreq = EdramManager::BuildDepthResolveRequest(info, 64U, 64U);
      CHECK(dreq.guest_base_bytes == k_cube_base + (face * k_slice_64x64_rgba8));
    }
  }
}

TEST_CASE("Sprint 8 Live Metal 4.1: Multi-Tile Predicated Tiling, FP32 HDR Blend Constant, "
          "Tier-A Dual-Source SRC1, Cubemap & 20e4 Depth-as-Color",
          "[gpu][metal4][sprint8]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Live Metal 4.1 device unavailable in sandboxed ctest.");
  }

  RegisterEdramModeCVar();
  const auto prev_edram_mode =
      xello::base::CVarRegistry::Instance().Get<std::string>("gpu.edram_mode");
  struct EdramModeResetGuard {
    std::string saved;
    ~EdramModeResetGuard() noexcept {
      try {
        (void)xello::base::CVarRegistry::Instance().Set<std::string>("gpu.edram_mode", saved);
      } catch (...) {
      }
    }
  } mode_guard{.saved = prev_edram_mode.value_or("auto")};

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  Metal4GraphicsConfig cfg{};
  cfg.default_width = 128U;
  cfg.default_height = 192U;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_readback_capture = true;
  cfg.enable_tier_b_rov = true;
  cfg.readback_mode = ReadbackMode::kFull;
  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&mem));

  RegisterFile& regs = gpu.command_processor()->register_file();
  const auto vs_pos_col = BuildPosColorVsUcode(0U);
  const auto ps_passthrough = BuildPassThroughPsUcode();
  const auto ps_dual_const = BuildDualSourceConstPsUcode();
  gpu.OnShaderLoad(ShaderType::kVertex, 0x81000U, vs_pos_col);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x82000U, ps_passthrough);

  const DrawCallInfo full_quad{
      .primitive_type = PrimitiveType::kTriangleList,
      .index_source = IndexSource::kAutoIndex,
      .index_count = 6U,
      .base_vertex = 0,
  };

  // 1. Multi-tile 3-strip Predicated Tiling accumulation (128x192 -> 3x 128x64 strips) across
  //    BOTH Tier-A 2x MSAA and Tier-B ROV 4x MSAA!
  constexpr std::uint32_t k_pt_w = 128U;
  constexpr std::uint32_t k_pt_h = 192U;
  constexpr std::uint32_t k_vb_grad = 0x00800000U;
  const std::array<VertexPosColor4, 6U> grad_quad = {{
      {-1.0F, 1.0F, 0.5F, 1.0F, 0.10F, 0.20F, 0.90F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 0.10F, 0.20F, 0.90F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.90F, 0.80F, 0.10F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 0.10F, 0.20F, 0.90F, 1.0F},
      {1.0F, -1.0F, 0.5F, 1.0F, 0.90F, 0.80F, 0.10F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.90F, 0.80F, 0.10F, 1.0F},
  }};
  WriteBeVertices(mem, k_vb_grad, grad_quad);

  const std::array<std::pair<const char*, MsaaSamples>, 2U> pt_modes = {{
      {"tier_a", MsaaSamples::k2X},
      {"tier_b", MsaaSamples::k4X},
  }};

  std::vector<std::uint8_t> rgba;
  for (std::size_t m = 0U; m < pt_modes.size(); ++m) {
    (void)xello::base::CVarRegistry::Instance().Set<std::string>("gpu.edram_mode",
                                                                 pt_modes[m].first);
    const std::uint32_t k_pt_fb = 0x00810000U + static_cast<std::uint32_t>(m * 0x40000U);
    std::memset(mem.TranslatePhysical(k_pt_fb), 0, k_pt_w * k_pt_h * 4U);

    ConfigureStandardPassState(regs, k_pt_w, k_pt_h, /*color_base=*/0U, /*depth_base=*/512U);
    PaSuScModeCntl su_pt{};
    su_pt.set_vtx_window_offset_enable(true);
    regs.Write(Register::kPaSuScModeCntl, su_pt.raw);
    RbSurfaceInfo si = regs.rb_surface_info();
    si.set_msaa_samples(pt_modes[m].second);
    regs.Write(Register::kRbSurfaceInfo, si.raw);
    ConfigureVfc(regs, 0U, k_vb_grad, static_cast<std::uint32_t>(grad_quad.size() * 8U),
                 Endian::k8in32);

    for (std::uint32_t tile = 0U; tile < 3U; ++tile) {
      const std::uint32_t tile_y = tile * 64U;
      PaScWindowOffset win_off{};
      win_off.set_window_x_offset(0);
      win_off.set_window_y_offset(-static_cast<std::int32_t>(tile_y));
      regs.Write(Register::kPaScWindowOffset, win_off.raw);

      PaScScissorCoord tl{};
      tl.set_x(0U);
      tl.set_y(tile_y);
      tl.set_window_offset_disable(false);
      PaScScissorCoord br{};
      br.set_x(k_pt_w);
      br.set_y(tile_y + 64U);
      regs.Write(Register::kPaScWindowScissorTl, tl.raw);
      regs.Write(Register::kPaScWindowScissorBr, br.raw);

      gpu.OnDraw(full_quad);

      ResolveInfo res{};
      res.copy_control.set_copy_command(CopyCommand::kConvert);
      res.copy_control.set_copy_src_select(0U);
      res.copy_control.set_copy_sample_select(CopySampleSelect::kAverage4Samples);
      res.copy_control.set_color_clear_enable(true);
      res.copy_control.set_clear_mask(0xFU);
      res.copy_dest_base_phys = k_pt_fb;
      res.copy_dest_pitch.set_copy_dest_pitch(k_pt_w);
      res.copy_dest_pitch.set_copy_dest_height(k_pt_h);
      res.copy_dest_pixel_offset = (tile_y << 16U);
      res.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
      res.copy_dest_info.set_copy_dest_endian(Endian::kNone);
      res.copy_dest_info.set_copy_dest_array(false);
      res.surface_info = regs.rb_surface_info();
      res.source_color_info = regs.rb_color_info(0U);
      res.source_depth_info = regs.rb_depth_info();
      res.window_scissor = regs.GetWindowScissor();
      res.window_offset = regs.pa_sc_window_offset();
      gpu.OnResolve(res);
    }

    SwapSurfaceInfo swap{};
    swap.frontbuffer_ptr = k_pt_fb;
    swap.width = k_pt_w;
    swap.height = k_pt_h;
    swap.fetch_words = MakeTexFetch2D(k_pt_fb, k_pt_w, k_pt_h, TextureFormat::k_8_8_8_8,
                                      Endian::kNone, /*tiled=*/true, 0x688U)
                           .words;
    swap.has_fetch = true;
    (void)gpu.SwapSurface(swap);
    REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));

    // Verify all 3 horizontal strips populated smoothly with zero missing bottom strips or seams!
    const auto s0 = SampleRgba8(rgba, k_pt_w, 64U, 32U);
    const auto s1 = SampleRgba8(rgba, k_pt_w, 64U, 96U);
    const auto s2 = SampleRgba8(rgba, k_pt_w, 64U, 160U);
    CHECK(s0[2] > s0[0] + 100U);  // Top strip blue-dominant
    CHECK(std::abs(static_cast<int>(s1[0]) - static_cast<int>(s1[2])) <= 12);  // Mid neutral
    CHECK(s2[0] > s2[2] + 100U);  // Bottom strip red-dominant

    const auto b0_up = SampleRgba8(rgba, k_pt_w, 64U, 63U);
    const auto b0_dn = SampleRgba8(rgba, k_pt_w, 64U, 64U);
    const auto b1_up = SampleRgba8(rgba, k_pt_w, 64U, 127U);
    const auto b1_dn = SampleRgba8(rgba, k_pt_w, 64U, 128U);
    CHECK(std::abs(static_cast<int>(b0_up[0]) - static_cast<int>(b0_dn[0])) <= 4);
    CHECK(std::abs(static_cast<int>(b0_up[2]) - static_cast<int>(b0_dn[2])) <= 4);
    CHECK(std::abs(static_cast<int>(b1_up[0]) - static_cast<int>(b1_dn[0])) <= 4);
    CHECK(std::abs(static_cast<int>(b1_up[2]) - static_cast<int>(b1_dn[2])) <= 4);
  }

  // Reset window offset/scissor to full 128x192 for remaining sub-goldens.
  regs.Write(Register::kPaScWindowOffset, 0U);
  {
    PaScScissorCoord tl{};
    PaScScissorCoord br{};
    br.set_x(k_pt_w);
    br.set_y(k_pt_h);
    regs.Write(Register::kPaScWindowScissorTl, tl.raw);
    regs.Write(Register::kPaScWindowScissorBr, br.raw);
  }

  // 2. FP32 HDR RB_BLEND_RED/GREEN/BLUE/ALPHA constant blend (>1.0 & negative) across Tier-A 7e3
  //    programmable blending AND Tier-B ROV 16_16_16_16_FLOAT!
  constexpr std::uint32_t k_vb_bg = 0x00890000U;
  constexpr std::uint32_t k_vb_fg = 0x008A0000U;
  const std::array<VertexPosColor4, 6U> hdr_bg = {{
      {-1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F},
      {1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F},
  }};
  const std::array<VertexPosColor4, 6U> hdr_fg = {{
      {-1.0F, 1.0F, 0.5F, 1.0F, 0.5F, 0.4F, 1.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 0.5F, 0.4F, 1.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.5F, 0.4F, 1.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 0.5F, 0.4F, 1.0F, 1.0F},
      {1.0F, -1.0F, 0.5F, 1.0F, 0.5F, 0.4F, 1.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.5F, 0.4F, 1.0F, 1.0F},
  }};
  WriteBeVertices(mem, k_vb_bg, hdr_bg);
  WriteBeVertices(mem, k_vb_fg, hdr_fg);

  const std::array<std::pair<const char*, ColorRenderTargetFormat>, 2U> hdr_cases = {{
      {"tier_a", ColorRenderTargetFormat::k_2_10_10_10_FLOAT},
      {"tier_b", ColorRenderTargetFormat::k_16_16_16_16_FLOAT},
  }};
  for (std::size_t hci = 0U; hci < hdr_cases.size(); ++hci) {
    (void)xello::base::CVarRegistry::Instance().Set<std::string>("gpu.edram_mode",
                                                                 hdr_cases[hci].first);
    ConfigureStandardPassState(regs, k_pt_w, k_pt_h, /*color_base=*/0U, /*depth_base=*/1024U);
    RbColorInfo ci = regs.rb_color_info(0U);
    ci.set_color_format(hdr_cases[hci].second);
    regs.Write(Register::kRbColorInfo, ci.raw);

    // Draw background (0, 0, 1, 1) with blending disabled.
    RbBlendControl no_blend{};
    no_blend.set_color_src_blend(BlendFactor::kOne);
    no_blend.set_color_dest_blend(BlendFactor::kZero);
    no_blend.set_alpha_src_blend(BlendFactor::kOne);
    no_blend.set_alpha_dest_blend(BlendFactor::kZero);
    regs.Write(Register::kRbBlendControl0, no_blend.raw);
    ConfigureVfc(regs, 0U, k_vb_bg, static_cast<std::uint32_t>(hdr_bg.size() * 8U), Endian::k8in32);
    gpu.OnDraw(full_quad);

    // Draw HDR overlay with unclamped FP32 blend constant (4.0, 2.5, -0.5, 1.0):
    //   out = dst + src * bc = (0 + 0.5*4.0, 0 + 0.4*2.5, 1.0 + 1.0*(-0.5)) = (2.0, 1.0, 0.5).
    regs.WriteFloat(Register::kRbBlendRed, 4.0F);
    regs.WriteFloat(Register::kRbBlendGreen, 2.5F);
    regs.WriteFloat(Register::kRbBlendBlue, -0.5F);
    regs.WriteFloat(Register::kRbBlendAlpha, 1.0F);
    RbBlendControl const_add{};
    const_add.set_color_src_blend(BlendFactor::kConstantColor);
    const_add.set_color_comb_fcn(BlendOp::kAdd);
    const_add.set_color_dest_blend(BlendFactor::kOne);
    const_add.set_alpha_src_blend(BlendFactor::kOne);
    const_add.set_alpha_comb_fcn(BlendOp::kAdd);
    const_add.set_alpha_dest_blend(BlendFactor::kZero);
    regs.Write(Register::kRbBlendControl0, const_add.raw);
    ConfigureVfc(regs, 0U, k_vb_fg, static_cast<std::uint32_t>(hdr_fg.size() * 8U), Endian::k8in32);
    gpu.OnDraw(full_quad);

    // Resolve with exp_bias = -1 (* 0.5) so (2.0, 1.0, 0.5) maps cleanly to (1.0, 0.5, 0.25).
    const std::uint32_t k_hdr_fb = 0x008C0000U + static_cast<std::uint32_t>(hci * 0x40000U);
    ResolveInfo hres{};
    hres.copy_control.set_copy_command(CopyCommand::kConvert);
    hres.copy_control.set_copy_src_select(0U);
    hres.copy_control.set_copy_sample_select(CopySampleSelect::kSample0);
    hres.copy_control.set_color_clear_enable(true);
    hres.copy_control.set_clear_mask(0xFU);
    hres.copy_dest_base_phys = k_hdr_fb;
    hres.copy_dest_pitch.set_copy_dest_pitch(k_pt_w);
    hres.copy_dest_pitch.set_copy_dest_height(k_pt_h);
    hres.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
    hres.copy_dest_info.set_copy_dest_endian(Endian::kNone);
    hres.copy_dest_info.set_copy_dest_exp_bias(-1);
    hres.surface_info = regs.rb_surface_info();
    hres.source_color_info = regs.rb_color_info(0U);
    hres.source_depth_info = regs.rb_depth_info();
    hres.window_scissor = regs.GetWindowScissor();
    gpu.OnResolve(hres);

    SwapSurfaceInfo swap{};
    swap.frontbuffer_ptr = k_hdr_fb;
    swap.width = k_pt_w;
    swap.height = k_pt_h;
    swap.fetch_words = MakeTexFetch2D(k_hdr_fb, k_pt_w, k_pt_h, TextureFormat::k_8_8_8_8,
                                      Endian::kNone, /*tiled=*/true, 0x688U)
                           .words;
    swap.has_fetch = true;
    (void)gpu.SwapSurface(swap);
    REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));

    const auto p_hdr = SampleRgba8(rgba, k_pt_w, 64U, 96U);
    CHECK(p_hdr[0] >= 245U);
    CHECK(p_hdr[1] >= 118U);
    CHECK(p_hdr[1] <= 138U);
    CHECK(p_hdr[2] >= 54U);
    CHECK(p_hdr[2] <= 74U);
  }

  // 3. Tier-A Dual-Source SRC1 Blending (no ROV escalation!) + MRT Conflict Tier-B Escalation.
  (void)xello::base::CVarRegistry::Instance().Set<std::string>("gpu.edram_mode", "auto");
  ConfigureStandardPassState(regs, k_pt_w, k_pt_h, /*color_base=*/0U, /*depth_base=*/1024U);
  RbBlendControl off_blend{};
  off_blend.set_color_src_blend(BlendFactor::kOne);
  off_blend.set_color_dest_blend(BlendFactor::kZero);
  off_blend.set_alpha_src_blend(BlendFactor::kOne);
  off_blend.set_alpha_dest_blend(BlendFactor::kZero);
  regs.Write(Register::kRbBlendControl0, off_blend.raw);

  constexpr std::uint32_t k_vb_ds_bg = 0x00940000U;
  const std::array<VertexPosColor4, 6U> ds_bg = {{
      {-1.0F, 1.0F, 0.5F, 1.0F, 0.4F, 0.8F, 0.4F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 0.4F, 0.8F, 0.4F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.4F, 0.8F, 0.4F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 0.4F, 0.8F, 0.4F, 1.0F},
      {1.0F, -1.0F, 0.5F, 1.0F, 0.4F, 0.8F, 0.4F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.4F, 0.8F, 0.4F, 1.0F},
  }};
  WriteBeVertices(mem, k_vb_ds_bg, ds_bg);
  ConfigureVfc(regs, 0U, k_vb_ds_bg, static_cast<std::uint32_t>(ds_bg.size() * 8U), Endian::k8in32);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x82000U, ps_passthrough);
  gpu.OnDraw(full_quad);

  const std::uint64_t tier_b_before_ds = gpu.Stats().tier_b_passes;
  gpu.OnShaderLoad(ShaderType::kPixel, 0x83000U, ps_dual_const);
  regs.SetFloat4Constant(vs_float4_const_count + 0U,
                         Float4{.x = 0.8F, .y = 0.2F, .z = 0.1F, .w = 1.0F});  // oC0 (SRC0)
  regs.SetFloat4Constant(vs_float4_const_count + 1U,
                         Float4{.x = 0.25F, .y = 0.5F, .z = 0.75F, .w = 1.0F});  // oC1 (SRC1)
  RbBlendControl src1_blend{};
  src1_blend.set_color_src_blend(BlendFactor::kOne);
  src1_blend.set_color_comb_fcn(BlendOp::kAdd);
  src1_blend.set_color_dest_blend(BlendFactor::kSrc1Color);
  src1_blend.set_alpha_src_blend(BlendFactor::kOne);
  src1_blend.set_alpha_comb_fcn(BlendOp::kAdd);
  src1_blend.set_alpha_dest_blend(BlendFactor::kZero);
  regs.Write(Register::kRbBlendControl0, src1_blend.raw);
  gpu.OnDraw(full_quad);
  CHECK(gpu.Stats().tier_b_passes == tier_b_before_ds);

  constexpr std::uint32_t k_ds_fb = 0x00960000U;
  ResolveInfo ds_res{};
  ds_res.copy_control.set_copy_command(CopyCommand::kConvert);
  ds_res.copy_control.set_copy_src_select(0U);
  ds_res.copy_control.set_copy_sample_select(CopySampleSelect::kSample0);
  ds_res.copy_control.set_color_clear_enable(true);
  ds_res.copy_control.set_clear_mask(0xFU);
  ds_res.copy_dest_base_phys = k_ds_fb;
  ds_res.copy_dest_pitch.set_copy_dest_pitch(k_pt_w);
  ds_res.copy_dest_pitch.set_copy_dest_height(k_pt_h);
  ds_res.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
  ds_res.copy_dest_info.set_copy_dest_endian(Endian::kNone);
  ds_res.surface_info = regs.rb_surface_info();
  ds_res.source_color_info = regs.rb_color_info(0U);
  ds_res.source_depth_info = regs.rb_depth_info();
  ds_res.window_scissor = regs.GetWindowScissor();
  gpu.OnResolve(ds_res);

  SwapSurfaceInfo swap_ds{};
  swap_ds.frontbuffer_ptr = k_ds_fb;
  swap_ds.width = k_pt_w;
  swap_ds.height = k_pt_h;
  swap_ds.fetch_words = MakeTexFetch2D(k_ds_fb, k_pt_w, k_pt_h, TextureFormat::k_8_8_8_8,
                                       Endian::kNone, /*tiled=*/true, 0x688U)
                            .words;
  swap_ds.has_fetch = true;
  (void)gpu.SwapSurface(swap_ds);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  // Expected: oC0 + dst * oC1 = (0.8 + 0.1, 0.2 + 0.4, 0.1 + 0.3) = (0.9, 0.6, 0.4) ->
  // (230,153,102)
  const auto p_ds = SampleRgba8(rgba, k_pt_w, 64U, 96U);
  CHECK(p_ds[0] >= 220U);
  CHECK(p_ds[0] <= 240U);
  CHECK(p_ds[1] >= 143U);
  CHECK(p_ds[1] <= 163U);
  CHECK(p_ds[2] >= 92U);
  CHECK(p_ds[2] <= 112U);

  // MRT + Dual-Source conflict must automatically escalate to Tier-B ROV!
  RbColorInfo ci1{};
  ci1.set_color_base(512U);
  ci1.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
  regs.Write(Register::kRbColor1Info, ci1.raw);
  RbColorMask mrt_mask{};
  mrt_mask.set_write_mask(0U, 0xFU);
  mrt_mask.set_write_mask(1U, 0xFU);
  regs.Write(Register::kRbColorMask, mrt_mask.raw);
  gpu.OnDraw(full_quad);
  CHECK(gpu.Stats().tier_b_passes > tier_b_before_ds);

  // 4. Dynamic 6-face cubemap resolve slice isolation + Tier-A 20e4 depth-as-color resolve.
  regs.Write(Register::kRbBlendControl0, off_blend.raw);
  ConfigureStandardPassState(regs, 64U, 64U, /*color_base=*/0U, /*depth_base=*/512U);
  {
    PaScScissorCoord tl{};
    PaScScissorCoord br{};
    br.set_x(64U);
    br.set_y(64U);
    regs.Write(Register::kPaScWindowScissorTl, tl.raw);
    regs.Write(Register::kPaScWindowScissorBr, br.raw);
  }
  gpu.OnShaderLoad(ShaderType::kPixel, 0x82000U, ps_passthrough);
  constexpr std::uint32_t k_cube_base = 0x00A00000U;
  constexpr std::uint32_t k_cube_slice_bytes = 64U * 64U * 4U;
  std::memset(mem.TranslatePhysical(k_cube_base), 0, k_cube_slice_bytes * 6U);

  constexpr std::uint32_t k_vb_red = 0x009C0000U;
  constexpr std::uint32_t k_vb_grn = 0x009D0000U;
  const std::array<VertexPosColor4, 6U> red_q = {{
      {-1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {1.0F, -1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
  }};
  const std::array<VertexPosColor4, 6U> grn_q = {{
      {-1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
  }};
  WriteBeVertices(mem, k_vb_red, red_q);
  WriteBeVertices(mem, k_vb_grn, grn_q);

  // Face 0 (red) and Face 3 (green) resolved into the same cubemap base via copy_dest_slice.
  ConfigureVfc(regs, 0U, k_vb_red, static_cast<std::uint32_t>(red_q.size() * 8U), Endian::k8in32);
  gpu.OnDraw(full_quad);
  ResolveInfo cube_res{};
  cube_res.copy_control.set_copy_command(CopyCommand::kConvert);
  cube_res.copy_control.set_copy_src_select(0U);
  cube_res.copy_control.set_copy_sample_select(CopySampleSelect::kSample0);
  cube_res.copy_control.set_color_clear_enable(true);
  cube_res.copy_control.set_clear_mask(0xFU);
  cube_res.copy_dest_base_phys = k_cube_base;
  cube_res.copy_dest_pitch.set_copy_dest_pitch(64U);
  cube_res.copy_dest_pitch.set_copy_dest_height(64U);
  cube_res.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
  cube_res.copy_dest_info.set_copy_dest_endian(Endian::kNone);
  cube_res.copy_dest_info.set_copy_dest_array(true);
  cube_res.copy_dest_info.set_copy_dest_slice(0U);
  cube_res.surface_info = regs.rb_surface_info();
  cube_res.source_color_info = regs.rb_color_info(0U);
  cube_res.source_depth_info = regs.rb_depth_info();
  cube_res.window_scissor = regs.GetWindowScissor();
  gpu.OnResolve(cube_res);

  ConfigureVfc(regs, 0U, k_vb_grn, static_cast<std::uint32_t>(grn_q.size() * 8U), Endian::k8in32);
  gpu.OnDraw(full_quad);
  cube_res.copy_dest_info.set_copy_dest_slice(3U);
  gpu.OnResolve(cube_res);

  // Tier-A 20e4 depth-as-color (0..39 <-> 40..79) cross-role resolve.
  RbDepthInfo d20{};
  d20.set_depth_base(512U);
  d20.set_depth_format(DepthRenderTargetFormat::kD24FS8);
  regs.Write(Register::kRbDepthInfo, d20.raw);
  RbDepthControl dc{};
  dc.set_z_enable(true);
  dc.set_z_write_enable(true);
  dc.set_z_func(CompareFunction::kAlways);
  regs.Write(Register::kRbDepthControl, dc.raw);
  gpu.OnDraw(full_quad);

  constexpr std::uint32_t k_depth_as_color_dest = 0x00A40000U;
  std::memset(mem.TranslatePhysical(k_depth_as_color_dest), 0, 64U * 64U * 4U);
  ResolveInfo dac_res{};
  dac_res.copy_control.set_copy_command(CopyCommand::kConvert);
  dac_res.copy_control.set_copy_src_select(0U);  // Color source pointing at depth eDRAM base!
  dac_res.copy_control.set_copy_sample_select(CopySampleSelect::kSample0);
  dac_res.copy_dest_base_phys = k_depth_as_color_dest;
  dac_res.copy_dest_pitch.set_copy_dest_pitch(64U);
  dac_res.copy_dest_pitch.set_copy_dest_height(64U);
  dac_res.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
  dac_res.copy_dest_info.set_copy_dest_endian(Endian::kNone);
  dac_res.surface_info = regs.rb_surface_info();
  dac_res.source_color_info.set_color_base(512U);
  dac_res.source_color_info.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
  dac_res.source_depth_info = regs.rb_depth_info();
  dac_res.window_scissor = regs.GetWindowScissor();
  gpu.OnResolve(dac_res);

  // Flush GPU so guestRAMBuffer writes from cubemap & depth-as-color resolves are visible on CPU.
  gpu.OnFlushPendingWork();
  const auto* face0_words =
      reinterpret_cast<const std::uint32_t*>(mem.TranslatePhysical(k_cube_base));
  const auto* face1_words = reinterpret_cast<const std::uint32_t*>(
      mem.TranslatePhysical(k_cube_base + k_cube_slice_bytes));
  const auto* face3_words = reinterpret_cast<const std::uint32_t*>(
      mem.TranslatePhysical(k_cube_base + (3U * k_cube_slice_bytes)));
  CHECK(face0_words[0] == 0xFF0000FFU);  // Face 0 = red
  CHECK(face1_words[0] == 0x00000000U);  // Face 1 = untouched
  CHECK(face3_words[0] == 0xFF00FF00U);  // Face 3 = green

  // Depth 0.5 in 20e4 (shifted << 8 for 24-bit depth + 8-bit stencil) at swapped tile column!
  const std::uint32_t expected_20e4_word = (Float32To20e4(0.5F) << 8U);
  const auto* dac_words =
      reinterpret_cast<const std::uint32_t*>(mem.TranslatePhysical(k_depth_as_color_dest));
  bool found_20e4_depth_word = false;
  for (std::size_t idx = 0U; idx < 64U * 64U; ++idx) {
    if (dac_words[idx] == expected_20e4_word) {
      found_20e4_depth_word = true;
      break;
    }
  }
  CHECK(found_20e4_depth_word);

  gpu.Shutdown();
}

TEST_CASE("S7-APP-01.1: GPU CVar hooks (texture_cache_budget_mib & compiler_threads)",
          "[gpu][cvar][s7]") {
  RegisterTextureCacheCVars();
  RegisterShaderCacheCVars();
  auto& reg = xello::base::CVarRegistry::Instance();

  const auto orig_budget = reg.Get<std::uint64_t>("gpu.texture_cache_budget_mib").value_or(1536ULL);
  const auto orig_threads = reg.Get<std::uint64_t>("gpu.compiler_threads").value_or(2ULL);

  // Restore defaults on scope exit so sibling tests always see clean defaults.
  struct RestoreGuard {
    std::uint64_t budget;
    std::uint64_t threads;
    ~RestoreGuard() {
      auto& r = xello::base::CVarRegistry::Instance();
      (void)r.Set<std::uint64_t>("gpu.texture_cache_budget_mib", budget,
                                 xello::base::CVarSource::kRuntimeOverride);
      (void)r.Set<std::uint64_t>("gpu.compiler_threads", threads,
                                 xello::base::CVarSource::kRuntimeOverride);
    }
  } guard{.budget = orig_budget, .threads = orig_threads};

  // 1. gpu.texture_cache_budget_mib: default 1536 MiB, clamped to [64, 8192] MiB, live update.
  REQUIRE(reg.Find("gpu.texture_cache_budget_mib").has_value());
  CHECK(GetConfiguredTextureCacheBudgetBytes() == orig_budget * 1024ULL * 1024ULL);

  REQUIRE(reg.Set<std::uint64_t>("gpu.texture_cache_budget_mib", 512ULL,
                                 xello::base::CVarSource::kRuntimeOverride));
  CHECK(GetConfiguredTextureCacheBudgetBytes() == 512ULL * 1024ULL * 1024ULL);

  REQUIRE(reg.Set<std::uint64_t>("gpu.texture_cache_budget_mib", 8ULL,
                                 xello::base::CVarSource::kRuntimeOverride));
  CHECK(GetConfiguredTextureCacheBudgetBytes() == 64ULL * 1024ULL * 1024ULL);

  REQUIRE(reg.Set<std::uint64_t>("gpu.texture_cache_budget_mib", 99999ULL,
                                 xello::base::CVarSource::kRuntimeOverride));
  CHECK(GetConfiguredTextureCacheBudgetBytes() == 8192ULL * 1024ULL * 1024ULL);

  // 2. gpu.compiler_threads: default 2, clamped to [1, 8], live update.
  REQUIRE(reg.Find("gpu.compiler_threads").has_value());
  CHECK(GetConfiguredCompilerThreads() ==
        std::clamp<std::uint32_t>(static_cast<std::uint32_t>(orig_threads), 1U, 8U));

  REQUIRE(reg.Set<std::uint64_t>("gpu.compiler_threads", 4ULL,
                                 xello::base::CVarSource::kRuntimeOverride));
  CHECK(GetConfiguredCompilerThreads() == 4U);

  REQUIRE(reg.Set<std::uint64_t>("gpu.compiler_threads", 0ULL,
                                 xello::base::CVarSource::kRuntimeOverride));
  CHECK(GetConfiguredCompilerThreads() == 1U);

  REQUIRE(reg.Set<std::uint64_t>("gpu.compiler_threads", 32ULL,
                                 xello::base::CVarSource::kRuntimeOverride));
  CHECK(GetConfiguredCompilerThreads() == 8U);
}

TEST_CASE("S7-GPU-01..05 Live Metal 4.1: 16b index, 2x/3x scale, HDR, VRR, PWL & UINT16 FP32",
          "[gpu][metal4][s7]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("No Apple Silicon Metal 4 device available in sandbox.");
  }

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  constexpr std::uint32_t k_w = 64U;
  constexpr std::uint32_t k_h = 64U;
  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_mmio_hooks = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_vblank_thread = false;
  cfg.enable_readback_capture = true;
  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&mem));

  const auto vs_ucode = BuildPosColorVsUcode();
  const auto ps_ucode = BuildPassThroughPsUcode();
  gpu.OnShaderLoad(ShaderType::kVertex, 0x00200000U, vs_ucode);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00201000U, ps_ucode);

  auto& regs = gpu.command_processor()->register_file();

  // ---------------------------------------------------------------------------
  // 1. [S7-GPU-01] Live 16-bit indexed draw with Endian::k8in32 at 2-byte-aligned phys_addr + 2
  // ---------------------------------------------------------------------------
  {
    constexpr std::uint32_t k_vb_phys = 0x00B00000U;
    constexpr std::uint32_t k_ib_phys_base = 0x00B04000U;
    // Vertices 0..2 = RED fullscreen triangle, vertices 3..5 = GREEN fullscreen triangle.
    const std::array<VertexPosColor4, 6U> verts = {{
        VertexPosColor4(-1.0F, -1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F),
        VertexPosColor4(3.0F, -1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F),
        VertexPosColor4(-1.0F, 3.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F),
        VertexPosColor4(-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F),
        VertexPosColor4(3.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F),
        VertexPosColor4(-1.0F, 3.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F),
    }};
    WriteBeVertices(mem, k_vb_phys, verts);

    // Encode guest 16-bit index stream starting at phys + 2 (halfword 1) under Endian::k8in32:
    //   Under Endian::k8in32, after the 32-bit byte-swap [b0,b1,b2,b3] -> [b3,b2,b1,b0], logical
    //   halfword 0 (phys+0) is the LOW 16 bits and logical halfword 1 (phys+2) is the HIGH 16
    //   bits of the 32-bit word:
    //     word 0 (phys+0..3): logical (hw1 << 16) | hw0 = (3 << 16) | 0 -> hw0=0, hw1=3
    //     word 1 (phys+4..7): logical (hw3 << 16) | hw2 = (5 << 16) | 4 -> hw2=4, hw3=5
    //   Reading 3 indices at phys+2 (logical halfwords 1, 2, 3) under k8in32 MUST yield
    //   {3, 4, 5} (GREEN)! (Without the S7-GPU-01 (hw ^ 1) swap, phys+2 reads {0, 5, 4} = mixed!)
    auto* ib_words = reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_ib_phys_base));
    ib_words[0] = GpuEndianSwap32((3U << 16U) | 0U, Endian::k8in32);
    ib_words[1] = GpuEndianSwap32((5U << 16U) | 4U, Endian::k8in32);
    mem.dirty_tracker().MarkRangeDirty(k_ib_phys_base, 8U);

    ConfigureStandardPassState(regs, k_w, k_h, 0U, 512U);
    ConfigureVfc(regs, 0U, k_vb_phys, static_cast<std::uint32_t>(verts.size() * 8U),
                 Endian::k8in32);
    DrawCallInfo draw{};
    draw.primitive_type = PrimitiveType::kTriangleList;
    draw.index_source = IndexSource::kDma;
    draw.index_format = IndexFormat::kInt16;
    draw.index_endian = Endian::k8in32;
    draw.index_buffer_phys_addr = k_ib_phys_base + 2U;
    draw.index_count = 3U;
    gpu.OnDraw(draw);
    (void)gpu.Swap(0U, k_w, k_h);

    std::vector<std::uint8_t> rgba;
    std::uint32_t out_w = 0U;
    std::uint32_t out_h = 0U;
    REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba, &out_w, &out_h));
    REQUIRE(out_w == k_w);
    REQUIRE(out_h == k_h);
    const auto px = SampleRgba8(rgba, out_w, 32U, 32U);
    CHECK(static_cast<int>(px[0]) <= 5);
    CHECK(static_cast<int>(px[1]) >= 250);
    CHECK(static_cast<int>(px[2]) <= 5);
  }

  // ---------------------------------------------------------------------------
  // 2. [S7-GPU-02] 2x/3x resolution_scale on PNG readbacks (kSpatial/kTemporal/kNone) &
  //    CAMetalLayer.drawableSize updates
  // ---------------------------------------------------------------------------
  {
    constexpr std::uint32_t k_fb_sdr = 0x00B20000U;
    auto* fb_ram = reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_fb_sdr));
    // Solid RGBA = (40, 180, 220, 255).
    const std::uint32_t solid_px = 40U | (180U << 8U) | (220U << 16U) | (255U << 24U);
    std::fill_n(fb_ram, k_w * k_h, solid_px);
    mem.dirty_tracker().MarkRangeDirty(k_fb_sdr, k_w * k_h * 4U);
    const TextureFetchConstant tfc_sdr =
        MakeTexFetch2D(k_fb_sdr, k_w, k_h, TextureFormat::k_8_8_8_8, Endian::kNone, false, 0x688U);
    SwapSurfaceInfo swap_sdr{};
    swap_sdr.frontbuffer_ptr = k_fb_sdr;
    swap_sdr.width = k_w;
    swap_sdr.height = k_h;
    swap_sdr.fetch_words = tfc_sdr.words;
    swap_sdr.has_fetch = true;

    for (const UpscalerMode mode :
         {UpscalerMode::kSpatial, UpscalerMode::kTemporal, UpscalerMode::kNone}) {
      gpu.SetUpscalerMode(mode);
      for (const std::uint32_t scale : {2U, 3U}) {
        gpu.SetResolutionScale(scale);
        (void)gpu.SwapSurface(swap_sdr);
        std::vector<std::uint8_t> rgba;
        std::uint32_t out_w = 0U;
        std::uint32_t out_h = 0U;
        REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba, &out_w, &out_h));
        CHECK(out_w == k_w * scale);
        CHECK(out_h == k_h * scale);
        const auto px = SampleRgba8(rgba, out_w, out_w / 2U, out_h / 2U);
        CHECK(std::abs(static_cast<int>(px[0]) - 40) <= 6);
        CHECK(std::abs(static_cast<int>(px[1]) - 180) <= 6);
        CHECK(std::abs(static_cast<int>(px[2]) - 220) <= 6);
      }
    }
    gpu.SetResolutionScale(1U);

    // Verify CAMetalLayer.drawableSize tracks 2x/3x scale and restores cleanly at 1x.
    @autoreleasepool {
      CAMetalLayer* layer = [CAMetalLayer layer];
      layer.device = MTLCreateSystemDefaultDevice();
      layer.drawableSize = CGSizeMake(k_w, k_h);
      REQUIRE(gpu.AttachPresentationLayer((__bridge void*)layer));
      gpu.SetResolutionScale(2U);
      CHECK(static_cast<std::uint32_t>(layer.drawableSize.width) == k_w * 2U);
      CHECK(static_cast<std::uint32_t>(layer.drawableSize.height) == k_h * 2U);
      gpu.SetResolutionScale(3U);
      CHECK(static_cast<std::uint32_t>(layer.drawableSize.width) == k_w * 3U);
      CHECK(static_cast<std::uint32_t>(layer.drawableSize.height) == k_h * 3U);
      gpu.SetResolutionScale(1U);
      CHECK(static_cast<std::uint32_t>(layer.drawableSize.width) == k_w);
      CHECK(static_cast<std::uint32_t>(layer.drawableSize.height) == k_h);
      gpu.DetachPresentationLayer();
    }
  }

  // ---------------------------------------------------------------------------
  // 3. [S7-GPU-03] Unclamped linear HDR passthrough (> 1.0) through swizzle_bake + MetalFX HDR +
  //    ACES+sRGB HDR readback
  // ---------------------------------------------------------------------------
  {
    const auto f16 = [](float v) -> std::uint16_t {
      return std::bit_cast<std::uint16_t>(static_cast<_Float16>(v));
    };

    // 3a. HDR RGBA16Float frontbuffer with >1.0 peak (4.0, 1.0, 0.25) -> ACES+sRGB distinguishes
    //     4.0 (~248) cleanly from 1.0 (~232) and 0.25 (~165).
    constexpr std::uint32_t k_fb_hdr = 0x00B40000U;
    auto* hdr_ram = mem.TranslatePhysical(k_fb_hdr);
    const std::array<std::uint16_t, 4U> hdr_px = {f16(4.0F), f16(1.0F), f16(0.25F), f16(1.0F)};
    for (std::uint32_t y = 0U; y < k_h; ++y) {
      for (std::uint32_t x = 0U; x < k_w; ++x) {
        std::memcpy(hdr_ram + ((y * k_w + x) * 8U), hdr_px.data(), sizeof(hdr_px));
      }
    }
    mem.dirty_tracker().MarkRangeDirty(k_fb_hdr, k_w * k_h * 8U);
    const TextureFetchConstant tfc_hdr = MakeTexFetch2D(
        k_fb_hdr, k_w, k_h, TextureFormat::k_16_16_16_16_FLOAT, Endian::kNone, false, 0x688U);
    SwapSurfaceInfo swap_hdr{};
    swap_hdr.frontbuffer_ptr = k_fb_hdr;
    swap_hdr.width = k_w;
    swap_hdr.height = k_h;
    swap_hdr.fetch_words = tfc_hdr.words;
    swap_hdr.has_fetch = true;
    (void)gpu.SwapSurface(swap_hdr);
    std::vector<std::uint8_t> rgba;
    REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
    const auto p_hi = SampleRgba8(rgba, k_w, 32U, 32U);
    CHECK(p_hi[0] >= 242U);                                 // ACES+sRGB(4.0) ~= 248
    CHECK(std::abs(static_cast<int>(p_hi[1]) - 232) <= 6);  // ACES+sRGB(1.0) ~= 232
    CHECK(std::abs(static_cast<int>(p_hi[2]) - 165) <= 6);  // ACES+sRGB(0.25) ~= 165
    CHECK(p_hi[0] > p_hi[1] + 8U);                          // Distinct >1.0 highlight roll-off!

    // 3b. Non-identity swizzled (BGR -> RGB: swiz 0x64A) HDR RGBA16Float at 2x resolution_scale
    //     forces swizzle_bake -> k_present_output_linear_hdr_passthrough -> MetalFX kHdr -> ACES.
    //     R channel reads input B (0.25 -> ~165), B channel reads input R (4.0 -> ~248 > 232)!
    const TextureFetchConstant tfc_hdr_swz = MakeTexFetch2D(
        k_fb_hdr, k_w, k_h, TextureFormat::k_16_16_16_16_FLOAT, Endian::kNone, false, 0x60AU);
    SwapSurfaceInfo swap_hdr_swz = swap_hdr;
    swap_hdr_swz.fetch_words = tfc_hdr_swz.words;
    gpu.SetUpscalerMode(UpscalerMode::kSpatial);
    gpu.SetResolutionScale(2U);
    (void)gpu.SwapSurface(swap_hdr_swz);
    std::uint32_t out_w = 0U;
    std::uint32_t out_h = 0U;
    REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba, &out_w, &out_h));
    REQUIRE(out_w == k_w * 2U);
    REQUIRE(out_h == k_h * 2U);
    const auto p_swz = SampleRgba8(rgba, out_w, out_w / 2U, out_h / 2U);
    CHECK(std::abs(static_cast<int>(p_swz[0]) - 165) <= 6);  // Swizzled R <- B (0.25)
    CHECK(std::abs(static_cast<int>(p_swz[1]) - 232) <= 6);  // Swizzled G <- G (1.0)
    CHECK(p_swz[2] >= 242U);                                 // Swizzled B <- R (4.0 unclamped!)
    CHECK(p_swz[2] > p_swz[1] + 8U);
    gpu.SetResolutionScale(1U);
  }

  // ---------------------------------------------------------------------------
  // 4. [S7-GPU-04] Triple-buffered VRR rapid ticks + RGB10A2Unorm snapshot + attach/detach
  // ---------------------------------------------------------------------------
  {
    constexpr std::uint32_t k_fb_10b = 0x00B60000U;
    auto* fb10 = reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_fb_10b));
    const std::uint32_t word10 = 768U | (512U << 10U) | (256U << 20U) | (3U << 30U);
    std::fill_n(fb10, k_w * k_h, word10);
    mem.dirty_tracker().MarkRangeDirty(k_fb_10b, k_w * k_h * 4U);
    const TextureFetchConstant tfc_10b = MakeTexFetch2D(
        k_fb_10b, k_w, k_h, TextureFormat::k_2_10_10_10, Endian::kNone, false, 0x688U);
    SwapSurfaceInfo swap_10b{};
    swap_10b.frontbuffer_ptr = k_fb_10b;
    swap_10b.width = k_w;
    swap_10b.height = k_h;
    swap_10b.fetch_words = tfc_10b.words;
    swap_10b.has_fetch = true;

    @autoreleasepool {
      CAMetalLayer* layer = [CAMetalLayer layer];
      layer.device = MTLCreateSystemDefaultDevice();
      layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
      layer.drawableSize = CGSizeMake(128.0, 128.0);
      layer.framebufferOnly = NO;
      layer.maximumDrawableCount = 3;

      std::vector<id<CAMetalDrawable>> drawables;
      for (int i = 0; i < 3; ++i) {
        id<CAMetalDrawable> d = [layer nextDrawable];
        REQUIRE(d != nil);
        drawables.push_back(d);
      }

      REQUIRE(gpu.AttachPresentationLayer((__bridge void*)layer));
      gpu.SetUpscalerMode(UpscalerMode::kSpatial);
      (void)gpu.SwapSurface(swap_10b);

      // Fire 3 consecutive rapid VRR ticks exercising all 3 triple-buffered VRR slots, per-cmdbuf
      // MetalFX fences, and 16-slot present_params_buf without blocking or racing.
      const double base_ts = CACurrentMediaTime();
      for (int i = 0; i < 3; ++i) {
        DisplayLinkUpdate upd{};
        upd.drawable_handle = (__bridge void*)drawables[static_cast<std::size_t>(i)];
        upd.drawable_texture_handle =
            (__bridge void*)drawables[static_cast<std::size_t>(i)].texture;
        upd.drawable_width = 128U;
        upd.drawable_height = 128U;
        upd.target_timestamp_s = base_ts + (0.008 * static_cast<double>(i + 1));
        upd.target_presentation_timestamp_s = upd.target_timestamp_s + 0.008;
        gpu.display_link()->DispatchSyntheticUpdateForTesting(upd);
      }
      const Metal4GraphicsStats st = gpu.Stats();
      CHECK(st.display_link.frames_presented >= 3U);
      CHECK(st.metalfx.spatial_passes_encoded >= 3U);

      gpu.DetachPresentationLayer();
      // Rapid re-attach + immediate detach must remain 100% safe.
      REQUIRE(gpu.AttachPresentationLayer((__bridge void*)layer));
      gpu.DetachPresentationLayer();
    }
  }

  // ---------------------------------------------------------------------------
  // 5. [S7-GPU-05] 1-LSB PWL black pedestal -> 0 (code=2 preserved), UINT16 FP32 with
  //    exp_adjust=-16, and PipelineCache Open/CloseTitleArchive concurrent stress
  // ---------------------------------------------------------------------------
  {
    // 5a. 1-LSB PWL black pedestal (code 1) snaps cleanly to 0, while code 2 preserves sRGB ~6.
    constexpr std::uint32_t k_fb_pwl = 0x00B80000U;
    auto* pwl_ram = reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_fb_pwl));
    for (std::uint32_t y = 0U; y < k_h; ++y) {
      for (std::uint32_t x = 0U; x < k_w; ++x) {
        // Top half: PWL code 1 (1-LSB black pedestal); bottom half: PWL code 2 (dark detail).
        const std::uint32_t c = (y < 32U) ? 1U : 2U;
        pwl_ram[y * k_w + x] = c | (c << 8U) | (c << 16U) | (255U << 24U);
      }
    }
    mem.dirty_tracker().MarkRangeDirty(k_fb_pwl, k_w * k_h * 4U);
    const TextureFetchConstant tfc_pwl = MakeTexFetch2D(
        k_fb_pwl, k_w, k_h, TextureFormat::k_8_8_8_8, Endian::kNone, false, 0x688U,
        TextureSign::kGamma, TextureSign::kGamma, TextureSign::kGamma, TextureSign::kUnsigned);
    SwapSurfaceInfo swap_pwl{};
    swap_pwl.frontbuffer_ptr = k_fb_pwl;
    swap_pwl.width = k_w;
    swap_pwl.height = k_h;
    swap_pwl.fetch_words = tfc_pwl.words;
    swap_pwl.has_fetch = true;
    (void)gpu.SwapSurface(swap_pwl);
    std::vector<std::uint8_t> rgba;
    REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
    const auto p_pedestal = SampleRgba8(rgba, k_w, 32U, 16U);
    const auto p_code2 = SampleRgba8(rgba, k_w, 32U, 48U);
    CHECK(p_pedestal[0] == 0U);
    CHECK(p_pedestal[1] == 0U);
    CHECK(p_pedestal[2] == 0U);
    CHECK(p_code2[0] >= 5U);
    CHECK(p_code2[0] <= 8U);

    // 5b. UINT16 texture with num_format=1 (integer) and exp_adjust=-16 stays in RGBA32Float
    //     (preserving exact 16-bit precision & non-zero values where FP16 underflows/truncates).
    //     Use 32x16 linear k_16_16_16_16 (32 * 8 B = 256 B/row exact Xenos linear row pitch)
    //     and texture fetch slot 1 (dwords 6..11, disjoint from vf0 at dwords 0..1).
    constexpr std::uint32_t k_u16_phys = 0x00BA0000U;
    constexpr std::uint32_t k_u16_w = 32U;
    constexpr std::uint32_t k_u16_h = 16U;
    auto* u16_ram = reinterpret_cast<std::uint16_t*>(mem.TranslatePhysical(k_u16_phys));
    // R = 49152 (0.75 * 65536), G = 32768 (0.50 * 65536), B = 16384 (0.25 * 65536), A = 65535.
    // With exp_adjust = -16 (2^-16), FP32 yields exact (0.75, 0.50, 0.25, ~1.0);
    // under old FP16, exp_adjust=-16 flushed small 16-bit codes to subnormal/zero and truncated
    // lower mantissa bits!
    for (std::uint32_t i = 0U; i < k_u16_w * k_u16_h; ++i) {
      u16_ram[i * 4U + 0U] = 49152U;
      u16_ram[i * 4U + 1U] = 32768U;
      u16_ram[i * 4U + 2U] = 16384U;
      u16_ram[i * 4U + 3U] = 65535U;
    }
    mem.dirty_tracker().MarkRangeDirty(k_u16_phys, k_u16_w * k_u16_h * 8U);
    TextureFetchConstant tfc_u16 = MakeTexFetch2D(
        k_u16_phys, k_u16_w, k_u16_h, TextureFormat::k_16_16_16_16, Endian::kNone, false, 0x688U);
    // Set SQ_TEX_3 bit 0 = 1 (num_format = integer) and SQ_TEX_3[18:13] = -16 (6-bit signed).
    tfc_u16.words[3] = (tfc_u16.words[3] & ~(0x3FU << 13U)) | 1U |
                       ((static_cast<std::uint32_t>(-16) & 0x3FU) << 13U);
    REQUIRE(tfc_u16.num_format() == 1U);
    REQUIRE(tfc_u16.exp_adjust() == -16);

    const auto tex_ps = BuildSampleTex2DPsUcode(1U);
    gpu.OnShaderLoad(ShaderType::kPixel, 0x00202000U, tex_ps);
    constexpr std::uint32_t k_uv_vb = 0x00BC0000U;
    const std::array<VertexPosColor4, 3U> uv_tri = {{
        VertexPosColor4(-1.0F, -1.0F, 0.5F, 1.0F, 0.5F, 0.5F, 0.0F, 1.0F),
        VertexPosColor4(3.0F, -1.0F, 0.5F, 1.0F, 0.5F, 0.5F, 0.0F, 1.0F),
        VertexPosColor4(-1.0F, 3.0F, 0.5F, 1.0F, 0.5F, 0.5F, 0.0F, 1.0F),
    }};
    WriteBeVertices(mem, k_uv_vb, uv_tri);
    ConfigureStandardPassState(regs, k_w, k_h, 0U, 512U);
    ConfigureVfc(regs, 0U, k_uv_vb, static_cast<std::uint32_t>(uv_tri.size() * 8U), Endian::k8in32);
    regs.SetTextureFetchConstant(1U, tfc_u16);
    DrawCallInfo draw_u16{};
    draw_u16.primitive_type = PrimitiveType::kTriangleList;
    draw_u16.index_source = IndexSource::kAutoIndex;
    draw_u16.index_count = 3U;
    gpu.OnDraw(draw_u16);
    (void)gpu.Swap(0U, k_w, k_h);
    REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
    const auto p_u16 = SampleRgba8(rgba, k_w, 32U, 32U);
    CHECK(std::abs(static_cast<int>(p_u16[0]) - 191) <= 4);
    CHECK(std::abs(static_cast<int>(p_u16[1]) - 128) <= 4);
    CHECK(std::abs(static_cast<int>(p_u16[2]) - 64) <= 4);

    // 5c. PipelineCache concurrent OpenTitleArchive / CloseTitleArchive + compile stress (verifies
    //     flush_mutex -> compiler_serializer_mutex -> mutex lock order with zero deadlocks/races).
    PipelineCache* pcache = gpu.pipeline_cache();
    REQUIRE(pcache != nullptr);
    const std::filesystem::path tmp_archive_dir =
        std::filesystem::temp_directory_path() / "xello_s7_gpu05_archive_stress";
    std::error_code ec;
    std::filesystem::remove_all(tmp_archive_dir, ec);

    std::atomic<bool> stop_stress{false};
    std::thread archive_thread([&]() {
      for (std::uint32_t i = 0U; i < 8U && !stop_stress.load(std::memory_order_acquire); ++i) {
        (void)pcache->OpenTitleArchive(0x53370001U + (i & 1U), tmp_archive_dir);
        pcache->CloseTitleArchive(/*flush_before_close=*/false);
      }
    });
    const ShaderCompileResult vs_res = pcache->GetOrCompileShader(vs_ucode, ShaderType::kVertex);
    const ShaderCompileResult ps_res = pcache->GetOrCompileShader(ps_ucode, ShaderType::kPixel);
    REQUIRE(vs_res.ok);
    REQUIRE(ps_res.ok);
    for (int i = 0; i < 8; ++i) {
      RenderPipelineKey key{};
      key.vs_hash = vs_res.ucode_hash;
      key.ps_hash = ps_res.ucode_hash;
      key.color_target_mask = 0x1U;
      key.attachments[0].format = ColorRenderTargetFormat::k_8_8_8_8;
      key.attachments[0].write_mask = static_cast<std::uint8_t>(1U + (i % 15));
      (void)pcache->GetOrCreateRenderPipeline(key);
    }
    stop_stress.store(true, std::memory_order_release);
    archive_thread.join();
    std::filesystem::remove_all(tmp_archive_dir, ec);
  }

  gpu.Shutdown();
}

}  // namespace xello::gpu::metal4
