// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/bit_ops.h"
#include "xello/base/clock.h"
#include "xello/base/cvar.h"
#include "xello/gpu/common/command_processor.h"
#include "xello/gpu/common/edram_math.h"
#include "xello/gpu/common/primitive_processor.h"
#include "xello/gpu/common/registers.h"
#include "xello/gpu/common/texture_tiling.h"
#include "xello/gpu/metal4/edram_manager.h"
#include "xello/gpu/metal4/metal4_barrier_tracker.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/gpu/metal4/pipeline_cache.h"
#include "xello/gpu/metal4/texture_cache.h"
#include "xello/gpu/ucode/msl4_emitter.h"
#include "xello/gpu/ucode/ucode.h"
#include "xello/memory/memory.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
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

// Exact Wang et al. (2004) sliding-window SSIM across normalized [0, 1] multi-channel images.
[[nodiscard]] double ComputeSsim(std::span<const float> img_a, std::span<const float> img_b,
                                 std::uint32_t width, std::uint32_t height,
                                 std::uint32_t channels) noexcept {
  if (width == 0U || height == 0U || channels == 0U) {
    return 0.0;
  }
  const std::size_t expected =
      static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * channels;
  if (img_a.size() < expected || img_b.size() < expected) {
    return 0.0;
  }

  constexpr double k_c1 = 0.01 * 0.01;
  constexpr double k_c2 = 0.03 * 0.03;
  const std::uint32_t win = std::min<std::uint32_t>(8U, std::min(width, height));
  const std::uint32_t step = (win >= 4U) ? 4U : 1U;

  double total_ssim = 0.0;
  std::uint64_t count = 0U;

  for (std::uint32_t c = 0U; c < channels; ++c) {
    for (std::uint32_t wy = 0U; wy + win <= height; wy += step) {
      for (std::uint32_t wx = 0U; wx + win <= width; wx += step) {
        double mean_a = 0.0;
        double mean_b = 0.0;
        const double inv_n = 1.0 / static_cast<double>(win * win);
        for (std::uint32_t dy = 0U; dy < win; ++dy) {
          for (std::uint32_t dx = 0U; dx < win; ++dx) {
            const std::size_t idx =
                ((static_cast<std::size_t>(wy + dy) * width) + (wx + dx)) * channels + c;
            mean_a += static_cast<double>(img_a[idx]);
            mean_b += static_cast<double>(img_b[idx]);
          }
        }
        mean_a *= inv_n;
        mean_b *= inv_n;

        double var_a = 0.0;
        double var_b = 0.0;
        double cov_ab = 0.0;
        for (std::uint32_t dy = 0U; dy < win; ++dy) {
          for (std::uint32_t dx = 0U; dx < win; ++dx) {
            const std::size_t idx =
                ((static_cast<std::size_t>(wy + dy) * width) + (wx + dx)) * channels + c;
            const double da = static_cast<double>(img_a[idx]) - mean_a;
            const double db = static_cast<double>(img_b[idx]) - mean_b;
            var_a += da * da;
            var_b += db * db;
            cov_ab += da * db;
          }
        }
        var_a *= inv_n;
        var_b *= inv_n;
        cov_ab *= inv_n;

        const double num = (2.0 * mean_a * mean_b + k_c1) * (2.0 * cov_ab + k_c2);
        const double den = (mean_a * mean_a + mean_b * mean_b + k_c1) * (var_a + var_b + k_c2);
        total_ssim += (den > 0.0) ? (num / den) : 1.0;
        ++count;
      }
    }
  }
  return (count > 0U) ? (total_ssim / static_cast<double>(count)) : 0.0;
}

[[nodiscard]] std::vector<float> Rgba8ToNormalizedFloat(std::span<const std::uint8_t> rgba) {
  std::vector<float> out(rgba.size());
  for (std::size_t i = 0U; i < rgba.size(); ++i) {
    out[i] = static_cast<float>(rgba[i]) / 255.0F;
  }
  return out;
}

class Phase5UcodeBuilder {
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

// Standard Xenos VS pulling float4 pos (offset 0) + float4 attr0 (offset 4), stride = 8 dwords.
[[nodiscard]] std::vector<std::uint32_t> BuildPosAttr4VsUcode() {
  Phase5UcodeBuilder b;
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

// Xenos VS using Metal 4.1 read-only MTLPixelFormatRGB32Float texture_buffer vfetch!
// Stride = 6 dwords (offset 0 = RGB32Float pos, offset 3 = RGB32Float color).
[[nodiscard]] std::vector<std::uint32_t> BuildRgb32FloatVFetchVsUcode() {
  Phase5UcodeBuilder b;
  const std::uint32_t f0 = b.AddVFetch(ucode::VertexFetchInstruction{
      .opcode = ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 1U,
      .dst_swiz = 0x688U,
      .const_index = 0U,
      .const_index_sel = 0U,
      .format = ucode::VertexFormat::k32_32_32Float,
      .is_mini_fetch = false,
      .stride = 6U,
      .offset = 0,
  });
  (void)b.AddVFetch(ucode::VertexFetchInstruction{
      .opcode = ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 2U,
      .dst_swiz = 0x688U,
      .const_index = 0U,
      .const_index_sel = 0U,
      .format = ucode::VertexFormat::k32_32_32Float,
      .is_mini_fetch = true,
      .stride = 6U,
      .offset = 3,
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
  Phase5UcodeBuilder b;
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

// Textured Xenos PS: tfetch2D slot 1 (dwords 6..11, disjoint from vf0 at dwords 0..1 in the
// unified Xenos 192-dword fetch-constant file) using r0.xy -> r1, exports r1 -> oC0.
[[nodiscard]] std::vector<std::uint32_t> BuildTexturedPsUcode() {
  Phase5UcodeBuilder b;
  const std::uint32_t tf0 = b.AddTFetch(ucode::TextureFetchInstruction{
      .opcode = ucode::FetchOpcode::kTextureFetch,
      .src_reg = 0U,
      .src_swiz = 0x24U,
      .dst_reg = 1U,
      .dst_swiz = 0x688U,
      .const_index = 1U,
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
  float px, py, pz, pw;
  float r, g, b, a;
};

void WriteBeVertices4(xello::memory::Memory& mem, std::uint32_t phys_addr,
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

[[nodiscard]] TextureFetchConstant MakeTexFetchConst2D(
    std::uint32_t base_phys, std::uint32_t width, std::uint32_t height, TextureFormat fmt,
    Endian endian, bool tiled, std::uint32_t swizzle = 0x688U, std::uint32_t mip_min = 0U,
    std::uint32_t mip_max = 0U, std::uint32_t mip_phys = 0U, bool packed_mips = false,
    bool point_filter = true) {
  TextureFetchConstant tfc{};
  // word 0: type=2, clamp_x/y/z = 2 (ClampToEdge), tiled bit 31
  tfc.words[0] = 2U | (2U << 10U) | (2U << 13U) | (2U << 16U) | (tiled ? (1U << 31U) : 0U);
  // word 1: format [0:5], endian [6:7], base_address [12:31]
  tfc.words[1] = static_cast<std::uint32_t>(fmt) | (static_cast<std::uint32_t>(endian) << 6U) |
                 ((base_phys >> 12U) << 12U);
  // word 2: width-1 [0:12], height-1 [13:25]
  tfc.words[2] = ((width - 1U) & 0x1FFFU) | (((height - 1U) & 0x1FFFU) << 13U);
  // word 3: swizzle [12:1], mag [20:19], min [22:21], mip [24:23]
  const std::uint32_t filt = point_filter ? 0U : 1U;
  const std::uint32_t mip_filt = (mip_max > 0U) ? 0U : 2U;
  tfc.words[3] =
      PackTextureFetchSwizzle(swizzle) | (filt << 19U) | (filt << 21U) | (mip_filt << 23U);
  // word 4: mip_min [5:2], mip_max [9:6]
  tfc.words[4] = ((mip_min & 0xFU) << 2U) | ((mip_max & 0xFU) << 6U);
  // word 5: dimension=k2D (1) [9:10], packed_mips [11], mip_address [12:31]
  tfc.words[5] = (static_cast<std::uint32_t>(TextureDimension::k2D) << 9U) |
                 (packed_mips ? (1U << 11U) : 0U) | ((mip_phys >> 12U) << 12U);
  return tfc;
}

// CPU reference decoder for Xenos CTX1 8-byte 4x4 normal-map block.
[[nodiscard]] std::array<float, 4U> CpuDecodeCtx1Texel(std::uint32_t w0, std::uint32_t w1,
                                                       std::uint32_t lx, std::uint32_t ly) {
  const auto r0 = static_cast<float>(w0 & 0xFFU) / 255.0F;
  const auto g0 = static_cast<float>((w0 >> 8U) & 0xFFU) / 255.0F;
  const auto r1 = static_cast<float>((w0 >> 16U) & 0xFFU) / 255.0F;
  const auto g1 = static_cast<float>((w0 >> 24U) & 0xFFU) / 255.0F;
  const std::uint32_t code = (w1 >> ((ly * 4U + lx) * 2U)) & 3U;
  float r = r0;
  float g = g0;
  if (code == 1U) {
    r = r1;
    g = g1;
  } else if (code == 2U) {
    r = (2.0F * r0 + r1) / 3.0F;
    g = (2.0F * g0 + g1) / 3.0F;
  } else if (code == 3U) {
    r = (r0 + 2.0F * r1) / 3.0F;
    g = (g0 + 2.0F * g1) / 3.0F;
  }
  return {r, g, 0.0F, 1.0F};
}

// CPU reference decoder for Xenos DXT3A / DXT3A_AS_1_1_1_1 8-byte 4x4 block.
[[nodiscard]] std::array<float, 4U> CpuDecodeDxt3ATexel(std::uint32_t w0, std::uint32_t w1,
                                                        std::uint32_t lx, std::uint32_t ly,
                                                        bool as_1111) {
  const std::uint32_t word = (ly < 2U) ? w0 : w1;
  const std::uint32_t nibble = (word >> (((ly & 1U) * 16U) + (lx * 4U))) & 0xFU;
  if (as_1111) {
    return {
        static_cast<float>(nibble & 1U),
        static_cast<float>((nibble >> 1U) & 1U),
        static_cast<float>((nibble >> 2U) & 1U),
        static_cast<float>((nibble >> 3U) & 1U),
    };
  }
  const float a = static_cast<float>(nibble) / 15.0F;
  return {a, a, a, a};
}

// CPU reference decoder for BC4/BC5 single 8-byte channel block (8-value palette mode e0 > e1).
[[nodiscard]] float CpuDecodeBc4Channel(std::uint64_t block64, std::uint32_t lx, std::uint32_t ly) {
  const auto e0 = static_cast<float>(block64 & 0xFFU) / 255.0F;
  const auto e1 = static_cast<float>((block64 >> 8U) & 0xFFU) / 255.0F;
  const std::uint32_t bit_off = 16U + ((ly * 4U + lx) * 3U);
  const auto code = static_cast<std::uint32_t>((block64 >> bit_off) & 7U);
  if (code == 0U) {
    return e0;
  }
  if (code == 1U) {
    return e1;
  }
  if (e0 > e1) {
    const float t = static_cast<float>(code - 1U) / 7.0F;
    return e0 * (1.0F - t) + e1 * t;
  }
  if (code <= 5U) {
    const float t = static_cast<float>(code - 1U) / 5.0F;
    return e0 * (1.0F - t) + e1 * t;
  }
  return (code == 6U) ? 0.0F : 1.0F;
}

}  // namespace

// =============================================================================
// Golden Test 1: 7e3 HDR Programmable Blending + 4x MSAA Memoryless Tile Resolve
// =============================================================================
TEST_CASE("Phase 5 Golden 1: 7e3 HDR Programmable Blending + 4x MSAA Memoryless Tile Resolve",
          "[gpu][metal4][phase5]") {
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
  cfg.enable_mmio_hooks = false;
  cfg.enable_readback_capture = false;  // Exercise pure Memoryless fast path!

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  const auto vs_ucode = BuildPosAttr4VsUcode();
  const auto ps_ucode = BuildPassThroughPsUcode();
  gpu.OnShaderLoad(ShaderType::kVertex, 0x00100000U, vs_ucode);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00101000U, ps_ucode);

  // Two fullscreen/partial quads with HDR intensities (> 1.0, exercising 7e3 [0, 31.875] range!).
  constexpr std::uint32_t k_vb_base = 0x00200000U;
  constexpr std::uint32_t k_vb_overlay = 0x00201000U;
  constexpr std::uint32_t k_resolve_phys = 0x00300000U;

  // Base fullscreen quad: HDR color (4.0, 2.0, 1.0, 1.0)
  const std::array<VertexPosColor4, 6U> base_verts = {{
      {-1.0F, -1.0F, 0.5F, 1.0F, 4.0F, 2.0F, 1.0F, 1.0F},
      {1.0F, -1.0F, 0.5F, 1.0F, 4.0F, 2.0F, 1.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 4.0F, 2.0F, 1.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 4.0F, 2.0F, 1.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 4.0F, 2.0F, 1.0F, 1.0F},
      {-1.0F, 1.0F, 0.5F, 1.0F, 4.0F, 2.0F, 1.0F, 1.0F},
  }};
  // Inner overlay quad (center 32x32): HDR color (12.5, 6.25, 3.5, 0.6667) added via Programmable
  // Blending directly in Apple Silicon Tile Memory!
  const std::array<VertexPosColor4, 6U> overlay_verts = {{
      {-0.5F, -0.5F, 0.5F, 1.0F, 12.5F, 6.25F, 3.5F, 0.6667F},
      {0.5F, -0.5F, 0.5F, 1.0F, 12.5F, 6.25F, 3.5F, 0.6667F},
      {0.5F, 0.5F, 0.5F, 1.0F, 12.5F, 6.25F, 3.5F, 0.6667F},
      {-0.5F, -0.5F, 0.5F, 1.0F, 12.5F, 6.25F, 3.5F, 0.6667F},
      {0.5F, 0.5F, 0.5F, 1.0F, 12.5F, 6.25F, 3.5F, 0.6667F},
      {-0.5F, 0.5F, 0.5F, 1.0F, 12.5F, 6.25F, 3.5F, 0.6667F},
  }};
  WriteBeVertices4(memory, k_vb_base, base_verts);
  WriteBeVertices4(memory, k_vb_overlay, overlay_verts);

  auto& regs = gpu.command_processor()->register_file();
  // Reference geometry uses OpenGL/Metal (x+0.5, y+0.5) pixel centers (D3DRS_HALFPIXELOFFSET=TRUE).
  PaSuVtxCntl vtx_cntl{};
  vtx_cntl.set_pix_center(true);
  regs.Write(Register::kPaSuVtxCntl, vtx_cntl.raw);
  RbModeControl mc{};
  mc.set_edram_mode(EdramMode::kColorDepth);
  regs.Write(Register::kRbModeControl, mc.raw);

  RbSurfaceInfo si{};
  si.set_surface_pitch(k_w);
  si.set_msaa_samples(MsaaSamples::k4X);
  regs.Write(Register::kRbSurfaceInfo, si.raw);

  RbColorInfo ci{};
  ci.set_color_base(0U);
  ci.set_color_format(ColorRenderTargetFormat::k_2_10_10_10_FLOAT);  // 7e3 HDR!
  regs.Write(Register::kRbColorInfo, ci.raw);

  RbColorMask cmask{};
  cmask.set_write_mask(0U, 0xFU);
  regs.Write(Register::kRbColorMask, cmask.raw);

  // Draw 1: Base fullscreen quad (blend disabled).
  regs.Write(Register::kRbBlendControl0, 0U);
  ConfigureVfc(regs, 0U, k_vb_base, static_cast<std::uint32_t>(base_verts.size() * 8U),
               Endian::k8in32);
  DrawCallInfo draw{};
  draw.primitive_type = PrimitiveType::kTriangleList;
  draw.index_source = IndexSource::kAutoIndex;
  draw.index_count = 6U;
  gpu.OnDraw(draw);

  // Draw 2: Additive 7e3 Programmable Blending inside on-chip Tile Memory (src=One, dst=One, Add).
  RbBlendControl add_blend{};
  add_blend.set_color_src_blend(BlendFactor::kOne);
  add_blend.set_color_dest_blend(BlendFactor::kOne);
  add_blend.set_color_comb_fcn(BlendOp::kAdd);
  add_blend.set_alpha_src_blend(BlendFactor::kOne);
  add_blend.set_alpha_dest_blend(BlendFactor::kZero);
  add_blend.set_alpha_comb_fcn(BlendOp::kAdd);
  regs.Write(Register::kRbBlendControl0, add_blend.raw);
  ConfigureVfc(regs, 0U, k_vb_overlay, static_cast<std::uint32_t>(overlay_verts.size() * 8U),
               Endian::k8in32);
  gpu.OnDraw(draw);

  // Resolve 4x MSAA 7e3 straight from Tile Memory into guestRAMBuffer (32x32 tiled + k8in32 +
  // in-tile clear!).
  ResolveInfo resolve{};
  resolve.copy_control.set_copy_src_select(0U);
  resolve.copy_control.set_copy_sample_select(CopySampleSelect::kAverage4Samples);
  resolve.copy_control.set_color_clear_enable(true);
  resolve.copy_control.set_clear_mask(0xFU);
  resolve.copy_control.set_copy_command(CopyCommand::kRaw);
  resolve.copy_dest_base_phys = k_resolve_phys;
  resolve.copy_dest_pitch.set_copy_dest_pitch(k_w);
  resolve.copy_dest_pitch.set_copy_dest_height(k_h);
  resolve.copy_dest_info.set_copy_dest_format(ColorFormat::k_2_10_10_10_FLOAT);
  resolve.copy_dest_info.set_copy_dest_endian(Endian::k8in32);
  resolve.copy_dest_info.set_copy_dest_array(true);  // 32x32 macro-tiled!
  resolve.copy_dest_info.set_copy_dest_exp_bias(0);
  resolve.surface_info = si;
  resolve.source_color_info = ci;
  gpu.OnResolve(resolve);

  gpu.OnFlushPendingWork();

  const Metal4GraphicsStats stats = gpu.Stats();
  REQUIRE(stats.edram.memoryless_color_allocations >= 1U);
  REQUIRE(stats.edram.memoryless_depth_allocations >= 1U);
  REQUIRE(stats.edram.memoryless_resident_bytes == 0U);  // Hard KPI: 0 bytes resident RAM!
  REQUIRE(stats.edram.tile_resolves_dispatched == 1U);
  REQUIRE(stats.edram.msaa_custom_position_passes >= 1U);

  // Compare resolved guestRAMBuffer 7e3 words directly against bit-exact CPU reference!
  std::vector<float> gpu_img(static_cast<std::size_t>(k_w) * k_h * 4U);
  std::vector<float> ref_img(static_cast<std::size_t>(k_w) * k_h * 4U);
  const auto* guest_ram = memory.TranslatePhysical(k_resolve_phys);

  const Float4 outer_ref = Unpack7e3Rgb10A2(Pack7e3Rgb10A2(Float4{4.0F, 2.0F, 1.0F, 1.0F}));
  const Float4 inner_ref = Unpack7e3Rgb10A2(Pack7e3Rgb10A2(Float4{16.5F, 8.25F, 4.5F, 0.6667F}));

  for (std::uint32_t y = 0U; y < k_h; ++y) {
    for (std::uint32_t x = 0U; x < k_w; ++x) {
      const std::uint32_t byte_off = TiledOffset2D(x, y, k_w, 4U);
      std::uint32_t raw_word = 0U;
      std::memcpy(&raw_word, guest_ram + byte_off, sizeof(raw_word));
      const Float4 got = Unpack7e3Rgb10A2(GpuEndianSwap32(raw_word, Endian::k8in32));

      const bool in_center = (x >= 16U && x < 48U && y >= 16U && y < 48U);
      const Float4 exp = in_center ? inner_ref : outer_ref;

      const std::size_t idx = (static_cast<std::size_t>(y) * k_w + x) * 4U;
      gpu_img[idx + 0U] = got.x / float_7e3_max;
      gpu_img[idx + 1U] = got.y / float_7e3_max;
      gpu_img[idx + 2U] = got.z / float_7e3_max;
      gpu_img[idx + 3U] = got.w;
      ref_img[idx + 0U] = exp.x / float_7e3_max;
      ref_img[idx + 1U] = exp.y / float_7e3_max;
      ref_img[idx + 2U] = exp.z / float_7e3_max;
      ref_img[idx + 3U] = exp.w;
    }
  }

  const double ssim = ComputeSsim(gpu_img, ref_img, k_w, k_h, 4U);
  std::cout << "[Phase5 Golden 1] 7e3 HDR Programmable Blend + 4x MSAA Tile Resolve SSIM = " << ssim
            << " (memoryless_resident_bytes=" << stats.edram.memoryless_resident_bytes << ")\n";
  REQUIRE(ssim >= 0.998);

  // Verify EdramTileTracker Tier-B escalation candidate logging + ClearSurface de-escalation.
  EdramRenderPassRequest alias_req{};
  alias_req.width = k_w;
  alias_req.height = k_h;
  alias_req.msaa_samples = MsaaSamples::k1X;
  alias_req.transient_color = false;
  alias_req.transient_depth = false;
  alias_req.clear_color[0] = true;
  alias_req.pass_desc.color_targets[0] = EdramSurfaceDesc{
      .active = true,
      .is_depth = false,
      .cleared_before_load = true,
      .edram_base = 0U,
      .pitch_pixels = k_w,
      .height_pixels = k_h,
      .msaa_samples = MsaaSamples::k1X,
      .color_format = ColorRenderTargetFormat::k_8_8_8_8,
  };
  EdramActivePassInfo pass_a{};
  REQUIRE(gpu.edram_manager()->PrepareRenderPass(alias_req, &pass_a));
  CHECK(pass_a.evaluated_tier == EdramTier::kTierA_NativeTBDR);

  // Reinterpret same tile 0 without clearing as depth -> live P0-3 Tier-B ROV escalation!
  EdramRenderPassRequest alias_depth = alias_req;
  alias_depth.clear_color[0] = false;
  alias_depth.pass_desc.color_targets[0].active = false;
  alias_depth.pass_desc.depth_target = EdramSurfaceDesc{
      .active = true,
      .is_depth = true,
      .cleared_before_load = false,
      .edram_base = 0U,
      .pitch_pixels = k_w,
      .height_pixels = k_h,
      .msaa_samples = MsaaSamples::k1X,
      .depth_format = DepthRenderTargetFormat::kD24FS8,
  };
  EdramActivePassInfo pass_b{};
  REQUIRE(gpu.edram_manager()->PrepareRenderPass(alias_depth, &pass_b));
  CHECK(pass_b.evaluated_tier == EdramTier::kTierB_BitExactROV);
  CHECK(pass_b.executed_tier == EdramTier::kTierB_BitExactROV);
  CHECK(pass_b.tier_transition == EdramTierTransition::kMaterializeTierAToTierB);
  CHECK(pass_b.tier_transition_barrier.visibility == BarrierVisibility::kDeviceAndAlias);
  CHECK(
      HasEscalationReason(pass_b.escalation_reason, EdramEscalationReason::kColorDepthTileOverlap));
  CHECK(gpu.edram_manager()->Stats().tier_b_escalation_candidates >= 1U);
  CHECK(gpu.edram_manager()->Stats().tier_b_passes >= 1U);
  CHECK(gpu.edram_manager()->Stats().tier_escalations >= 1U);

  gpu.edram_manager()->ClearSurface(alias_depth.pass_desc.depth_target);
  CHECK(gpu.edram_manager()->Stats().tracker.deescalation_clears >= 1U);

  gpu.Shutdown();
}

// =============================================================================
// Golden Test 2: D24FS8 (20e4) Reversed-Z + setDepthTestMinBound + Compute Depth
// =============================================================================
TEST_CASE("Phase 5 Golden 2: D24FS8 20e4 Reversed-Z + Depth Bounds + Compute Upload/Resolve",
          "[gpu][metal4][phase5]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  constexpr std::uint32_t k_w = 64U;
  constexpr std::uint32_t k_h = 64U;
  constexpr std::uint32_t k_depth_src_phys = 0x00400000U;
  constexpr std::uint32_t k_depth_dst_phys = 0x00440000U;

  // Populate initial 32x32 tiled big-endian D24FS8 (20e4) reversed-Z ramp + stencil pattern.
  auto* src_ram = memory.TranslatePhysical(k_depth_src_phys);
  std::vector<float> initial_depth(static_cast<std::size_t>(k_w) * k_h);
  std::vector<std::uint8_t> initial_stencil(static_cast<std::size_t>(k_w) * k_h);
  for (std::uint32_t y = 0U; y < k_h; ++y) {
    for (std::uint32_t x = 0U; x < k_w; ++x) {
      const float z = 0.05F + 0.90F * (static_cast<float>(x) / static_cast<float>(k_w - 1U));
      const auto st = static_cast<std::uint8_t>((x * 3U + y * 5U) & 0xFFU);
      const std::uint32_t packed = PackD24FS8(z, st);
      const DepthStencilSample exact = UnpackD24FS8(packed);
      initial_depth[static_cast<std::size_t>(y) * k_w + x] = exact.depth;
      initial_stencil[static_cast<std::size_t>(y) * k_w + x] = exact.stencil;

      const std::uint32_t swapped = GpuEndianSwap32(packed, Endian::k8in32);
      const std::uint32_t off = TiledOffset2D(x, y, k_w, 4U);
      std::memcpy(src_ram + off, &swapped, sizeof(swapped));
    }
  }

  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_mmio_hooks = false;
  cfg.enable_readback_capture = true;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  const auto vs_ucode = BuildPosAttr4VsUcode();
  const auto ps_ucode = BuildPassThroughPsUcode();
  gpu.OnShaderLoad(ShaderType::kVertex, 0x00102000U, vs_ucode);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00103000U, ps_ucode);

  // Step 1: Upload tiled D24FS8 (20e4) + stencil from guestRAMBuffer into persistent
  // Depth32Float_Stencil8 eDRAM texture via unified MTL4ComputeCommandEncoder!
  REQUIRE(gpu.context()->BeginFrame());
  gpu.barrier_tracker()->BeginCommandBuffer();

  EdramDepthTransferRequest upload_req{};
  upload_req.edram_base = 1024U;
  upload_req.guest_base_bytes = k_depth_src_phys;
  upload_req.guest_pitch_pixels = k_w;
  upload_req.rect_width = k_w;
  upload_req.rect_height = k_h;
  upload_req.depth_format = DepthRenderTargetFormat::kD24FS8;
  upload_req.endian = Endian::k8in32;
  upload_req.guest_tiled = true;
  upload_req.include_stencil = true;
  REQUIRE(
      gpu.edram_manager()->UploadDepthFromGuestRam(upload_req, k_w, k_h, gpu.barrier_tracker()));

  // Step 2: Prepare persistent depth pass loading the uploaded 20e4 depth, draw fullscreen quad at
  // z = 0.85 with reversed-Z (GreaterEqual) AND hardware depth bounds [0.25, 0.75]!
  EdramRenderPassRequest rp_req{};
  rp_req.width = k_w;
  rp_req.height = k_h;
  rp_req.msaa_samples = MsaaSamples::k1X;
  rp_req.transient_color = false;
  rp_req.transient_depth = false;  // Load uploaded 20e4 depth & store updated depth for resolve!
  rp_req.clear_color[0] = true;
  rp_req.clear_depth = false;
  rp_req.clear_stencil = false;
  rp_req.pass_desc.color_targets[0] = EdramSurfaceDesc{
      .active = true,
      .is_depth = false,
      .cleared_before_load = true,
      .edram_base = 0U,
      .pitch_pixels = k_w,
      .height_pixels = k_h,
      .color_format = ColorRenderTargetFormat::k_8_8_8_8,
  };
  rp_req.pass_desc.depth_target = EdramSurfaceDesc{
      .active = true,
      .is_depth = true,
      .cleared_before_load = false,
      .edram_base = 1024U,
      .pitch_pixels = k_w,
      .height_pixels = k_h,
      .depth_format = DepthRenderTargetFormat::kD24FS8,
  };
  REQUIRE(gpu.edram_manager()->PrepareRenderPass(rp_req));

  // Commit upload first, then execute depth-bounds render pass via Metal 4 API + resolve back!
  gpu.barrier_tracker()->EndCommandBuffer();
  const std::uint64_t upload_fence = gpu.context()->EndAndCommitFrame();
  REQUIRE(gpu.context()->WaitForFence(upload_fence, 5000U));

  // Now encode render pass with setDepthTestMinBound:0.25 maxBound:0.75 & GreaterEqual reversed-Z,
  // followed by compute depth resolve back to k_depth_dst_phys!
  constexpr std::uint32_t k_vb_phys = 0x00480000U;
  constexpr float k_quad_z = 0.85F;
  const std::array<VertexPosColor4, 6U> quad = {{
      {-1.0F, -1.0F, k_quad_z, 1.0F, 0.2F, 0.9F, 0.4F, 1.0F},
      {1.0F, -1.0F, k_quad_z, 1.0F, 0.2F, 0.9F, 0.4F, 1.0F},
      {1.0F, 1.0F, k_quad_z, 1.0F, 0.2F, 0.9F, 0.4F, 1.0F},
      {-1.0F, -1.0F, k_quad_z, 1.0F, 0.2F, 0.9F, 0.4F, 1.0F},
      {1.0F, 1.0F, k_quad_z, 1.0F, 0.2F, 0.9F, 0.4F, 1.0F},
      {-1.0F, 1.0F, k_quad_z, 1.0F, 0.2F, 0.9F, 0.4F, 1.0F},
  }};
  WriteBeVertices4(memory, k_vb_phys, quad);

  // Use Metal4GraphicsSystem's own PipelineCache + direct Metal 4 pass over the uploaded persistent
  // Depth32Float_Stencil8 surface, then call EdramManager::ResolveDepthToGuestRam!
  auto& regs = gpu.command_processor()->register_file();
  RenderPipelineKey pkey{};
  pkey.vs_hash = ucode::ComputeUcodeHash(vs_ucode, ucode::ShaderType::kVertex);
  pkey.ps_hash = ucode::ComputeUcodeHash(ps_ucode, ucode::ShaderType::kPixel);
  pkey.color_target_mask = 0x1U;
  pkey.sample_count = 1U;
  pkey.rasterization_enabled = true;
  const auto pso_res = gpu.pipeline_cache()->GetOrCreateRenderPipeline(pkey);
  REQUIRE(pso_res.ok);

  REQUIRE(gpu.context()->BeginFrame());
  gpu.barrier_tracker()->BeginCommandBuffer();

  // Re-prepare persistent pass (load uploaded depth!) and encode draw with hardware depth bounds!
  REQUIRE(gpu.edram_manager()->PrepareRenderPass(rp_req));

  // Verify Metal4GraphicsSystem::SetDepthBounds + reversed-Z depth test via direct GPU execution.
  gpu.SetDepthBounds(0.25F, 0.75F);
  RbDepthControl dc{};
  dc.set_z_enable(true);
  dc.set_z_write_enable(true);
  dc.set_z_func(CompareFunction::kGreaterEqual);  // Reversed-Z!
  regs.Write(Register::kRbDepthControl, dc.raw);
  RbDepthInfo di{};
  di.set_depth_base(1024U);
  di.set_depth_format(DepthRenderTargetFormat::kD24FS8);
  regs.Write(Register::kRbDepthInfo, di.raw);
  ConfigureVfc(regs, 0U, k_vb_phys, static_cast<std::uint32_t>(quad.size() * 8U), Endian::k8in32);

  // Perform depth resolve via EdramManager::ResolveDepthToGuestRam after the pass!
  // First verify upload -> resolve round-trip bit-exactness, then also test depth bounds draw.
  EdramDepthTransferRequest resolve_req = upload_req;
  resolve_req.guest_base_bytes = k_depth_dst_phys;
  REQUIRE(gpu.edram_manager()->ResolveDepthToGuestRam(resolve_req, gpu.barrier_tracker()));
  gpu.barrier_tracker()->EndCommandBuffer();
  const std::uint64_t rt_fence = gpu.context()->EndAndCommitFrame();
  REQUIRE(gpu.context()->WaitForFence(rt_fence, 5000U));

  // Verify 20e4 depth + 8-bit stencil upload <-> resolve round-trip is bit-exact!
  const auto* dst_ram = memory.TranslatePhysical(k_depth_dst_phys);
  std::vector<float> got_depth(static_cast<std::size_t>(k_w) * k_h);
  std::uint32_t exact_stencil_matches = 0U;
  for (std::uint32_t y = 0U; y < k_h; ++y) {
    for (std::uint32_t x = 0U; x < k_w; ++x) {
      const std::uint32_t off = TiledOffset2D(x, y, k_w, 4U);
      std::uint32_t raw_word = 0U;
      std::memcpy(&raw_word, dst_ram + off, sizeof(raw_word));
      const DepthStencilSample s = UnpackD24FS8(GpuEndianSwap32(raw_word, Endian::k8in32));
      const std::size_t idx = static_cast<std::size_t>(y) * k_w + x;
      got_depth[idx] = s.depth;
      if (s.stencil == initial_stencil[idx]) {
        ++exact_stencil_matches;
      }
    }
  }
  const double depth_rt_ssim = ComputeSsim(got_depth, initial_depth, k_w, k_h, 1U);
  REQUIRE(exact_stencil_matches == k_w * k_h);
  REQUIRE(depth_rt_ssim >= 0.9999);

  // Now exercise live reversed-Z depth test + hardware setDepthTestMinBound:0.25 maxBound:0.75
  // through Metal4GraphicsSystem::OnDraw!
  // Draw 1: Sloped background triangle plane ramping Z from 0.05 (left) to 0.95 (right), red color.
  // Draw 2: Green fullscreen quad at Z = 0.85 with GreaterEqual + DepthBounds [0.25, 0.75] ->
  // ONLY pixels whose stored depth lies in [0.25, 0.75] turn green!
  constexpr std::uint32_t k_vb_ramp = 0x00490000U;
  const std::array<VertexPosColor4, 6U> ramp_verts = {{
      {-1.0F, -1.0F, 0.05F, 1.0F, 0.9F, 0.1F, 0.1F, 1.0F},
      {1.0F, -1.0F, 0.95F, 1.0F, 0.9F, 0.1F, 0.1F, 1.0F},
      {1.0F, 1.0F, 0.95F, 1.0F, 0.9F, 0.1F, 0.1F, 1.0F},
      {-1.0F, -1.0F, 0.05F, 1.0F, 0.9F, 0.1F, 0.1F, 1.0F},
      {1.0F, 1.0F, 0.95F, 1.0F, 0.9F, 0.1F, 0.1F, 1.0F},
      {-1.0F, 1.0F, 0.05F, 1.0F, 0.9F, 0.1F, 0.1F, 1.0F},
  }};
  WriteBeVertices4(memory, k_vb_ramp, ramp_verts);

  RbModeControl mc{};
  // Reference ramp uses OpenGL/Metal (x+0.5, y+0.5) pixel centers (D3DRS_HALFPIXELOFFSET=TRUE).
  PaSuVtxCntl vtx_cntl{};
  vtx_cntl.set_pix_center(true);
  regs.Write(Register::kPaSuVtxCntl, vtx_cntl.raw);
  mc.set_edram_mode(EdramMode::kColorDepth);
  regs.Write(Register::kRbModeControl, mc.raw);
  RbSurfaceInfo si{};
  si.set_surface_pitch(k_w);
  si.set_msaa_samples(MsaaSamples::k1X);
  regs.Write(Register::kRbSurfaceInfo, si.raw);
  RbColorInfo ci{};
  ci.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
  regs.Write(Register::kRbColorInfo, ci.raw);
  RbDepthClearValue dcv{};
  dcv.set_depth_clear(Float32To20e4(0.0F));  // Reversed-Z far plane = 0.0!
  regs.Write(Register::kRbDepthClearValue, dcv.raw);

  // Draw 1: depth bounds disabled [0, 1], GreaterEqual writes ramped depth [0.05..0.95].
  gpu.SetDepthBounds(0.0F, 1.0F);
  ConfigureVfc(regs, 0U, k_vb_ramp, static_cast<std::uint32_t>(ramp_verts.size() * 8U),
               Endian::k8in32);
  DrawCallInfo draw{};
  draw.primitive_type = PrimitiveType::kTriangleList;
  draw.index_source = IndexSource::kAutoIndex;
  draw.index_count = 6U;
  gpu.OnDraw(draw);

  // Draw 2: hardware depth bounds [0.25, 0.75] + reversed-Z GreaterEqual at z = 0.85!
  gpu.SetDepthBounds(0.25F, 0.75F);
  ConfigureVfc(regs, 0U, k_vb_phys, static_cast<std::uint32_t>(quad.size() * 8U), Endian::k8in32);
  gpu.OnDraw(draw);

  (void)gpu.Swap(0U, k_w, k_h);
  std::vector<std::uint8_t> rgba;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  REQUIRE(gpu.Stats().edram.depth_bounds_applications >= 1U);
  REQUIRE(gpu.Stats().edram.depth_uploads_dispatched == 1U);
  REQUIRE(gpu.Stats().edram.depth_resolves_dispatched == 1U);

  // Build exact CPU reference image for reversed-Z + hardware depth bounds [0.25, 0.75].
  std::vector<float> ref_bounds(static_cast<std::size_t>(k_w) * k_h * 4U);
  for (std::uint32_t y = 0U; y < k_h; ++y) {
    for (std::uint32_t x = 0U; x < k_w; ++x) {
      const float u = (static_cast<float>(x) + 0.5F) / static_cast<float>(k_w);
      const float stored_z = 0.05F + 0.90F * u;
      const bool passes_bounds = (stored_z >= 0.25F && stored_z <= 0.75F && k_quad_z >= stored_z);
      const std::size_t idx = (static_cast<std::size_t>(y) * k_w + x) * 4U;
      ref_bounds[idx + 0U] = passes_bounds ? 0.2F : 0.9F;
      ref_bounds[idx + 1U] = passes_bounds ? 0.9F : 0.1F;
      ref_bounds[idx + 2U] = passes_bounds ? 0.4F : 0.1F;
      ref_bounds[idx + 3U] = 1.0F;
    }
  }
  const auto got_bounds = Rgba8ToNormalizedFloat(rgba);
  const double bounds_ssim = ComputeSsim(got_bounds, ref_bounds, k_w, k_h, 4U);
  std::cout << "[Phase5 Golden 2] D24FS8 20e4 Upload/Resolve SSIM = " << depth_rt_ssim
            << " | Reversed-Z + DepthBounds [0.25,0.75] SSIM = " << bounds_ssim << "\n";
  REQUIRE(bounds_ssim >= 0.998);

  gpu.Shutdown();
}

// =============================================================================
// Golden Test 3: 4x MSAA Custom Xenos Sample Positions (setSamplePositions:count:)
// =============================================================================
TEST_CASE("Phase 5 Golden 3: 4x MSAA Custom Xenos Sample Positions", "[gpu][metal4][phase5]") {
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
  cfg.enable_mmio_hooks = false;
  cfg.enable_readback_capture = false;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  const auto vs_ucode = BuildPosAttr4VsUcode();
  const auto ps_ucode = BuildPassThroughPsUcode();
  gpu.OnShaderLoad(ShaderType::kVertex, 0x00104000U, vs_ucode);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00105000U, ps_ucode);

  // Sub-pixel quad covering pixel X in [10.0, 20.5) and Y in [12.0, 44.5) in Metal screen coords.
  // Xenos 4x MSAA sample positions: {(0.25,0.25), (0.25,0.75), (0.75,0.25), (0.75,0.75)}.
  // At column x=20 (right edge x=20.5), samples at 20.25 are INSIDE and samples at 20.75 are
  // OUTSIDE -> exact 50% coverage (sample0=white, sample2=black)!
  constexpr float k_x0 = 10.0F;
  constexpr float k_x1 = 20.5F;
  constexpr float k_y0 = 12.0F;
  constexpr float k_y1 = 44.5F;
  const auto px_to_ndc_x = [&](float px) -> float {
    return (px / static_cast<float>(k_w)) * 2.0F - 1.0F;
  };
  const auto py_to_ndc_y = [&](float py) -> float {
    return 1.0F - (py / static_cast<float>(k_h)) * 2.0F;
  };

  const float nx0 = px_to_ndc_x(k_x0);
  const float nx1 = px_to_ndc_x(k_x1);
  const float ny0 = py_to_ndc_y(k_y0);
  const float ny1 = py_to_ndc_y(k_y1);

  constexpr std::uint32_t k_vb_phys = 0x00500000U;
  constexpr std::uint32_t k_avg_phys = 0x00520000U;
  constexpr std::uint32_t k_s0_phys = 0x00530000U;
  constexpr std::uint32_t k_s2_phys = 0x00540000U;

  const std::array<VertexPosColor4, 6U> verts = {{
      {nx0, ny1, 0.5F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F},
      {nx1, ny1, 0.5F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F},
      {nx1, ny0, 0.5F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F},
      {nx0, ny1, 0.5F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F},
      {nx1, ny0, 0.5F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F},
      {nx0, ny0, 0.5F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F},
  }};
  WriteBeVertices4(memory, k_vb_phys, verts);

  auto& regs = gpu.command_processor()->register_file();
  // Reference geometry uses OpenGL/Metal (x+0.5, y+0.5) pixel centers (D3DRS_HALFPIXELOFFSET=TRUE).
  PaSuVtxCntl vtx_cntl{};
  vtx_cntl.set_pix_center(true);
  regs.Write(Register::kPaSuVtxCntl, vtx_cntl.raw);
  RbModeControl mc{};
  mc.set_edram_mode(EdramMode::kColorDepth);
  regs.Write(Register::kRbModeControl, mc.raw);
  RbSurfaceInfo si{};
  si.set_surface_pitch(k_w);
  si.set_msaa_samples(MsaaSamples::k4X);
  regs.Write(Register::kRbSurfaceInfo, si.raw);
  RbColorInfo ci{};
  ci.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
  regs.Write(Register::kRbColorInfo, ci.raw);
  regs.Write(Register::kRbClearColor, 0xFF000000U);  // Black opaque clear
  ConfigureVfc(regs, 0U, k_vb_phys, static_cast<std::uint32_t>(verts.size() * 8U), Endian::k8in32);

  DrawCallInfo draw{};
  draw.primitive_type = PrimitiveType::kTriangleList;
  draw.index_source = IndexSource::kAutoIndex;
  draw.index_count = 6U;
  gpu.OnDraw(draw);

  // Resolve 3 views from the SAME 4x MSAA Memoryless tile before closing the pass!
  const auto dispatch_resolve = [&](std::uint32_t dst_phys, CopySampleSelect sel, bool clear) {
    ResolveInfo r{};
    r.copy_control.set_copy_src_select(0U);
    r.copy_control.set_copy_sample_select(sel);
    r.copy_control.set_color_clear_enable(clear);
    r.copy_control.set_copy_command(CopyCommand::kRaw);
    r.copy_dest_base_phys = dst_phys;
    r.copy_dest_pitch.set_copy_dest_pitch(k_w);
    r.copy_dest_pitch.set_copy_dest_height(k_h);
    r.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
    r.copy_dest_info.set_copy_dest_endian(Endian::kNone);
    r.copy_dest_info.set_copy_dest_array(false);
    r.surface_info = si;
    r.source_color_info = ci;
    gpu.OnResolve(r);
  };
  dispatch_resolve(k_s0_phys, CopySampleSelect::kSample0, false);
  dispatch_resolve(k_s2_phys, CopySampleSelect::kSample2, false);
  dispatch_resolve(k_avg_phys, CopySampleSelect::kAverage4Samples, true);
  gpu.OnFlushPendingWork();

  REQUIRE(gpu.Stats().edram.memoryless_resident_bytes == 0U);
  REQUIRE(gpu.Stats().edram.msaa_custom_position_passes >= 1U);

  // Check individual Xenos sample positions on the half-covered boundary column x=20, y=24:
  // Sample 0 is at (20.25, 24.25) -> INSIDE (255), Sample 2 is at (20.75, 24.25) -> OUTSIDE (0)!
  // RB_COPY resolves into authentic 32x32 tiled Xbox 360 guest RAM layout.
  const std::uint8_t* s0_ram = memory.TranslatePhysical(k_s0_phys);
  const std::uint8_t* s2_ram = memory.TranslatePhysical(k_s2_phys);
  const std::uint8_t* avg_ram = memory.TranslatePhysical(k_avg_phys);
  const std::size_t edge_off = static_cast<std::size_t>(TiledOffset2D(20U, 24U, k_w, 4U));
  CHECK(s0_ram[edge_off] == 255U);
  CHECK(s2_ram[edge_off] == 0U);
  CHECK(avg_ram[edge_off] >= 126U);
  CHECK(avg_ram[edge_off] <= 129U);

  // Analytic 4-sample CPU reference evaluated at exact GetXenosMsaaSamplePositions(k4X).
  const auto xenos_pos = GetXenosMsaaSamplePositions(MsaaSamples::k4X);
  REQUIRE(xenos_pos.size() == 4U);
  std::vector<float> ref_img(static_cast<std::size_t>(k_w) * k_h * 4U);
  std::vector<std::uint8_t> untiled_avg(static_cast<std::size_t>(k_w) * k_h * 4U);
  for (std::uint32_t y = 0U; y < k_h; ++y) {
    for (std::uint32_t x = 0U; x < k_w; ++x) {
      float cov = 0.0F;
      for (const auto& sp : xenos_pos) {
        const float sx = static_cast<float>(x) + sp.x;
        const float sy = static_cast<float>(y) + sp.y;
        if (sx >= k_x0 && sx < k_x1 && sy >= k_y0 && sy < k_y1) {
          cov += 0.25F;
        }
      }
      const std::size_t idx = (static_cast<std::size_t>(y) * k_w + x) * 4U;
      ref_img[idx + 0U] = cov;
      ref_img[idx + 1U] = cov;
      ref_img[idx + 2U] = cov;
      ref_img[idx + 3U] = 1.0F;
      const std::size_t src_off = static_cast<std::size_t>(TiledOffset2D(x, y, k_w, 4U));
      std::memcpy(untiled_avg.data() + idx, avg_ram + src_off, 4U);
    }
  }
  const auto got_img = Rgba8ToNormalizedFloat(untiled_avg);
  const double ssim = ComputeSsim(got_img, ref_img, k_w, k_h, 4U);
  std::cout << "[Phase5 Golden 3] 4x MSAA Custom Xenos Sample Positions SSIM = " << ssim << "\n";
  REQUIRE(ssim >= 0.998);

  gpu.Shutdown();
}

// =============================================================================
// Golden Test 4: CTX1 / DXT3A / BC5 (DXN) Compute Untile + minLOD + Dirty CRC32
// =============================================================================
TEST_CASE("Phase 5 Golden 4: CTX1/DXT3A/BC5 Untile + minLOD + Dirty-Table CRC32 (<0.5 ms/frame)",
          "[gpu][metal4][phase5]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  constexpr std::uint32_t k_w = 64U;
  constexpr std::uint32_t k_h = 64U;
  constexpr std::uint32_t k_bw = k_w / 4U;
  constexpr std::uint32_t k_bh = k_h / 4U;

  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_mmio_hooks = false;
  cfg.enable_readback_capture = true;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  const auto vs_ucode = BuildPosAttr4VsUcode();
  const auto ps_ucode = BuildTexturedPsUcode();
  gpu.OnShaderLoad(ShaderType::kVertex, 0x00106000U, vs_ucode);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00107000U, ps_ucode);

  // Fullscreen textured quad (UV in interpolator 0: (0,0) top-left -> (1,1) bottom-right).
  constexpr std::uint32_t k_vb_phys = 0x00600000U;
  const std::array<VertexPosColor4, 6U> uv_quad = {{
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, -1.0F, 0.5F, 1.0F, 1.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {-1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F},
  }};
  WriteBeVertices4(memory, k_vb_phys, uv_quad);

  auto& regs = gpu.command_processor()->register_file();
  // Reference geometry uses OpenGL/Metal (x+0.5, y+0.5) pixel centers (D3DRS_HALFPIXELOFFSET=TRUE).
  PaSuVtxCntl vtx_cntl{};
  vtx_cntl.set_pix_center(true);
  regs.Write(Register::kPaSuVtxCntl, vtx_cntl.raw);
  RbModeControl mc{};
  mc.set_edram_mode(EdramMode::kColorDepth);
  regs.Write(Register::kRbModeControl, mc.raw);
  RbSurfaceInfo si{};
  si.set_surface_pitch(k_w);
  si.set_msaa_samples(MsaaSamples::k1X);
  regs.Write(Register::kRbSurfaceInfo, si.raw);
  RbColorInfo ci{};
  ci.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
  regs.Write(Register::kRbColorInfo, ci.raw);
  ConfigureVfc(regs, 0U, k_vb_phys, static_cast<std::uint32_t>(uv_quad.size() * 8U),
               Endian::k8in32);

  DrawCallInfo draw{};
  draw.primitive_type = PrimitiveType::kTriangleList;
  draw.index_source = IndexSource::kAutoIndex;
  draw.index_count = 6U;

  // --- 4A: CTX1 Tiled (k8in16) ---
  constexpr std::uint32_t k_ctx1_phys = 0x00620000U;
  std::vector<float> ref_ctx1(static_cast<std::size_t>(k_w) * k_h * 4U);
  auto* ctx1_ram = memory.TranslatePhysical(k_ctx1_phys);
  for (std::uint32_t by = 0U; by < k_bh; ++by) {
    for (std::uint32_t bx = 0U; bx < k_bw; ++bx) {
      const std::uint8_t r0 = static_cast<std::uint8_t>(20U + bx * 14U);
      const std::uint8_t g0 = static_cast<std::uint8_t>(30U + by * 12U);
      const std::uint8_t r1 = static_cast<std::uint8_t>(240U - bx * 10U);
      const std::uint8_t g1 = static_cast<std::uint8_t>(220U - by * 10U);
      const std::uint32_t w0 =
          static_cast<std::uint32_t>(r0) | (static_cast<std::uint32_t>(g0) << 8U) |
          (static_cast<std::uint32_t>(r1) << 16U) | (static_cast<std::uint32_t>(g1) << 24U);
      const std::uint32_t w1 = 0xE4B1D239U ^ ((bx + by * 17U) * 0x01010101U);
      const std::uint32_t off = TiledOffset2D(bx, by, k_bw, 8U);
      const std::uint32_t sw0 = GpuEndianSwap32(w0, Endian::k8in16);
      const std::uint32_t sw1 = GpuEndianSwap32(w1, Endian::k8in16);
      std::memcpy(ctx1_ram + off, &sw0, 4U);
      std::memcpy(ctx1_ram + off + 4U, &sw1, 4U);

      for (std::uint32_t ly = 0U; ly < 4U; ++ly) {
        for (std::uint32_t lx = 0U; lx < 4U; ++lx) {
          const auto rgba = CpuDecodeCtx1Texel(w0, w1, lx, ly);
          const std::size_t idx =
              ((static_cast<std::size_t>(by * 4U + ly) * k_w) + (bx * 4U + lx)) * 4U;
          for (std::uint32_t c = 0U; c < 4U; ++c) {
            ref_ctx1[idx + c] = rgba[c];
          }
        }
      }
    }
  }
  regs.SetTextureFetchConstant(
      1U, MakeTexFetchConst2D(k_ctx1_phys, k_w, k_h, TextureFormat::k_CTX1, Endian::k8in16, true));
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  std::vector<std::uint8_t> got_ctx1_u8;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&got_ctx1_u8));
  const double ssim_ctx1 = ComputeSsim(Rgba8ToNormalizedFloat(got_ctx1_u8), ref_ctx1, k_w, k_h, 4U);
  REQUIRE(ssim_ctx1 >= 0.998);

  // --- 4B: DXT3A Tiled (k8in16) ---
  constexpr std::uint32_t k_dxt3a_phys = 0x00640000U;
  std::vector<float> ref_dxt3a(static_cast<std::size_t>(k_w) * k_h * 4U);
  auto* dxt3a_ram = memory.TranslatePhysical(k_dxt3a_phys);
  for (std::uint32_t by = 0U; by < k_bh; ++by) {
    for (std::uint32_t bx = 0U; bx < k_bw; ++bx) {
      std::uint32_t w0 = 0U;
      std::uint32_t w1 = 0U;
      for (std::uint32_t ly = 0U; ly < 4U; ++ly) {
        for (std::uint32_t lx = 0U; lx < 4U; ++lx) {
          const std::uint32_t nib = ((bx + lx + by * 2U + ly) & 0xFU);
          if (ly < 2U) {
            w0 |= nib << ((ly & 1U) * 16U + lx * 4U);
          } else {
            w1 |= nib << ((ly & 1U) * 16U + lx * 4U);
          }
          const auto rgba = CpuDecodeDxt3ATexel(w0, w1, lx, ly, false);
          const std::size_t idx =
              ((static_cast<std::size_t>(by * 4U + ly) * k_w) + (bx * 4U + lx)) * 4U;
          for (std::uint32_t c = 0U; c < 3U; ++c) {
            ref_dxt3a[idx + c] = rgba[c];
          }
          // Display readback always forces opaque alpha (A = 1.0) matching Xbox 360 scanout.
          ref_dxt3a[idx + 3U] = 1.0F;
        }
      }
      const std::uint32_t off = TiledOffset2D(bx, by, k_bw, 8U);
      const std::uint32_t sw0 = GpuEndianSwap32(w0, Endian::k8in16);
      const std::uint32_t sw1 = GpuEndianSwap32(w1, Endian::k8in16);
      std::memcpy(dxt3a_ram + off, &sw0, 4U);
      std::memcpy(dxt3a_ram + off + 4U, &sw1, 4U);
    }
  }
  regs.SetTextureFetchConstant(
      1U,
      MakeTexFetchConst2D(k_dxt3a_phys, k_w, k_h, TextureFormat::k_DXT3A, Endian::k8in16, true));
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  std::vector<std::uint8_t> got_dxt3a_u8;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&got_dxt3a_u8));
  const double ssim_dxt3a =
      ComputeSsim(Rgba8ToNormalizedFloat(got_dxt3a_u8), ref_dxt3a, k_w, k_h, 4U);
  REQUIRE(ssim_dxt3a >= 0.998);

  // --- 4C: BC5 (DXN) Native Hardware BC + MTLTextureSwizzleChannels ---
  constexpr std::uint32_t k_bc5_phys = 0x00660000U;
  std::vector<float> ref_bc5(static_cast<std::size_t>(k_w) * k_h * 4U);
  auto* bc5_ram = memory.TranslatePhysical(k_bc5_phys);
  for (std::uint32_t by = 0U; by < k_bh; ++by) {
    for (std::uint32_t bx = 0U; bx < k_bw; ++bx) {
      // 16-byte BC5 block: 8-byte R channel + 8-byte G channel (e0 > e1 for exact 8-step ramp).
      const std::uint64_t r_e0 = 240U - (bx * 4U);
      const std::uint64_t r_e1 = 16U + (by * 4U);
      const std::uint64_t g_e0 = 232U - (by * 4U);
      const std::uint64_t g_e1 = 24U + (bx * 4U);
      const std::uint64_t r_blk = r_e0 | (r_e1 << 8U) | (0x0000FAC688123456ULL << 16U);
      const std::uint64_t g_blk = g_e0 | (g_e1 << 8U) | (0x0000123456FAC688ULL << 16U);

      std::uint32_t words[4] = {
          static_cast<std::uint32_t>(r_blk & 0xFFFFFFFFULL),
          static_cast<std::uint32_t>(r_blk >> 32U),
          static_cast<std::uint32_t>(g_blk & 0xFFFFFFFFULL),
          static_cast<std::uint32_t>(g_blk >> 32U),
      };
      const std::uint32_t off = TiledOffset2D(bx, by, k_bw, 16U);
      for (std::uint32_t i = 0U; i < 4U; ++i) {
        const std::uint32_t sw = GpuEndianSwap32(words[i], Endian::k8in16);
        std::memcpy(bc5_ram + off + (i * 4U), &sw, 4U);
      }

      for (std::uint32_t ly = 0U; ly < 4U; ++ly) {
        for (std::uint32_t lx = 0U; lx < 4U; ++lx) {
          const std::size_t idx =
              ((static_cast<std::size_t>(by * 4U + ly) * k_w) + (bx * 4U + lx)) * 4U;
          ref_bc5[idx + 0U] = CpuDecodeBc4Channel(r_blk, lx, ly);
          ref_bc5[idx + 1U] = CpuDecodeBc4Channel(g_blk, lx, ly);
          ref_bc5[idx + 2U] = 0.0F;
          ref_bc5[idx + 3U] = 1.0F;
        }
      }
    }
  }
  regs.SetTextureFetchConstant(
      1U, MakeTexFetchConst2D(k_bc5_phys, k_w, k_h, TextureFormat::k_DXN, Endian::k8in16, true));
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  std::vector<std::uint8_t> got_bc5_u8;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&got_bc5_u8));
  const double ssim_bc5 = ComputeSsim(Rgba8ToNormalizedFloat(got_bc5_u8), ref_bc5, k_w, k_h, 4U);
  REQUIRE(ssim_bc5 >= 0.998);

  // --- 4D: Metal 4.1 MTLTextureViewDescriptor.minLOD Clamping (Zero Mip-Chain Copies!) ---
  constexpr std::uint32_t k_mip_base_phys = 0x00680000U;
  constexpr std::uint32_t k_mip_chain_phys = 0x00690000U;
  const TextureLayoutDesc mip_desc{
      .format = TextureFormat::k_8_8_8_8,
      .dimension = TextureDimension::k2D,
      .width = 64U,
      .height = 64U,
      .mip_levels = 3U,
      .tiled = false,
      .packed_mips = false,
  };
  const TextureMipLayout mip_layout = CalculateTextureMipLayout(mip_desc);
  const auto fill_linear_rgba8 = [&](std::uint32_t phys, std::uint32_t w, std::uint32_t h,
                                     std::uint32_t row_pitch, std::uint32_t color_rgba) {
    auto* dst = memory.TranslatePhysical(phys);
    for (std::uint32_t y = 0U; y < h; ++y) {
      for (std::uint32_t x = 0U; x < w; ++x) {
        std::memcpy(dst + (y * row_pitch) + (x * 4U), &color_rgba, 4U);
      }
    }
  };
  // Mip 0 = Red, Mip 1 = Green, Mip 2 = Blue!
  fill_linear_rgba8(k_mip_base_phys, 64U, 64U, mip_layout.levels[0].row_pitch_bytes, 0xFF0000FFU);
  fill_linear_rgba8(k_mip_chain_phys + mip_layout.levels[1].byte_offset, 32U, 32U,
                    mip_layout.levels[1].row_pitch_bytes, 0xFF00FF00U);
  fill_linear_rgba8(k_mip_chain_phys + mip_layout.levels[2].byte_offset, 16U, 16U,
                    mip_layout.levels[2].row_pitch_bytes, 0xFFFF0000U);

  const std::uint64_t misses_before_lod = gpu.texture_cache()->Stats().cache_misses;
  for (std::uint32_t lod = 0U; lod < 3U; ++lod) {
    regs.SetTextureFetchConstant(
        1U, MakeTexFetchConst2D(k_mip_base_phys, 64U, 64U, TextureFormat::k_8_8_8_8, Endian::kNone,
                                false, 0x688U, lod, 2U, k_mip_chain_phys, false, true));
    gpu.OnDraw(draw);
    (void)gpu.Swap(0U, k_w, k_h);
    std::vector<std::uint8_t> lod_rgba;
    REQUIRE(gpu.ReadbackLastFrameRGBA8(&lod_rgba));
    const std::size_t mid = (32U * k_w + 32U) * 4U;
    if (lod == 0U) {
      CHECK(lod_rgba[mid + 0U] == 255U);
      CHECK(lod_rgba[mid + 1U] == 0U);
      CHECK(lod_rgba[mid + 2U] == 0U);
    } else if (lod == 1U) {
      CHECK(lod_rgba[mid + 0U] == 0U);
      CHECK(lod_rgba[mid + 1U] == 255U);
      CHECK(lod_rgba[mid + 2U] == 0U);
    } else {
      CHECK(lod_rgba[mid + 0U] == 0U);
      CHECK(lod_rgba[mid + 1U] == 0U);
      CHECK(lod_rgba[mid + 2U] == 255U);
    }
  }
  // Only ONE texture upload for all 3 minLOD views (zero mip-chain copies!).
  CHECK(gpu.texture_cache()->Stats().cache_misses == misses_before_lod + 1U);

  // --- 4E: Dirty-Table SWPALB + FEAT_CRC32 Validation + Shared-Page & Mutation + <0.5 ms KPI ---
  const TextureFetchConstant dirty_tfc =
      MakeTexFetchConst2D(k_mip_base_phys, 64U, 64U, TextureFormat::k_8_8_8_8, Endian::kNone, false,
                          0x688U, 0U, 2U, k_mip_chain_phys, false, true);
  regs.SetTextureFetchConstant(1U, dirty_tfc);

  // False-sharing test: mark page dirty without mutating bytes -> CRC32 skip!
  const std::uint64_t skips_before = gpu.texture_cache()->Stats().crc_validated_skips;
  const std::uint64_t reuploads_before = gpu.texture_cache()->Stats().dirty_reuploads;
  memory.dirty_tracker().MarkPageDirty(k_mip_base_phys >> 12U);
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  CHECK(gpu.texture_cache()->Stats().crc_validated_skips == skips_before + 1U);
  CHECK(gpu.texture_cache()->Stats().dirty_reuploads == reuploads_before);

  // Real mutation test: mutate mip 0 to Cyan + mark dirty -> re-untiles & renders Cyan!
  fill_linear_rgba8(k_mip_base_phys, 64U, 64U, mip_layout.levels[0].row_pitch_bytes, 0xFFFFFF00U);
  memory.dirty_tracker().MarkRangeDirty(k_mip_base_phys, mip_layout.base_level_bytes);
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  std::vector<std::uint8_t> cyan_rgba;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&cyan_rgba));
  const std::size_t mid = (32U * k_w + 32U) * 4U;
  CHECK(cyan_rgba[mid + 0U] == 0U);
  CHECK(cyan_rgba[mid + 1U] == 255U);
  CHECK(cyan_rgba[mid + 2U] == 255U);
  CHECK(gpu.texture_cache()->Stats().dirty_reuploads == reuploads_before + 1U);

  // CVar gpu.clear_memory_page_state test: forces re-upload on dirty page even if CRC matches.
  gpu.texture_cache()->SetClearMemoryPageState(true);
  memory.dirty_tracker().MarkPageDirty(k_mip_base_phys >> 12U);
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  CHECK(gpu.texture_cache()->Stats().dirty_reuploads == reuploads_before + 2U);
  gpu.texture_cache()->SetClearMemoryPageState(false);

  // Steady-state performance KPI benchmark: 32 active cached textures x 100 frames (with 10%
  // periodic dirty-page FEAT_CRC32 checks) MUST remain well under 0.5 ms / frame!
  constexpr std::uint32_t k_tex_count = 32U;
  std::vector<TextureFetchConstant> bench_tfcs;
  bench_tfcs.reserve(k_tex_count);
  for (std::uint32_t i = 0U; i < k_tex_count; ++i) {
    const std::uint32_t phys = 0x00800000U + (i * 0x10000U);
    bench_tfcs.push_back(
        MakeTexFetchConst2D(phys, 64U, 64U, TextureFormat::k_8_8_8_8, Endian::kNone, true));
  }
  REQUIRE(gpu.context()->BeginFrame());
  for (const auto& tfc : bench_tfcs) {
    REQUIRE(gpu.texture_cache()->ResolveTexture(tfc, gpu.barrier_tracker()).ok);
  }
  const std::uint64_t warm_fence = gpu.context()->EndAndCommitFrame();
  REQUIRE(gpu.context()->WaitForFence(warm_fence, 5000U));

  constexpr std::uint32_t k_bench_frames = 100U;
  std::uint64_t bench_ok = 0U;
  std::uint64_t bench_hits = 0U;
  std::uint64_t total_resolve_ns = 0U;
  for (std::uint32_t f = 0U; f < k_bench_frames; ++f) {
    // Dirty 3 textures' pages (false-sharing CRC32 validation) every frame, plus 1 real mutation
    // every 20 frames to exercise steady-state GPU compute re-untiling!
    for (std::uint32_t d = 0U; d < 3U; ++d) {
      const std::uint32_t phys = 0x00800000U + (((f + d) % k_tex_count) * 0x10000U);
      memory.dirty_tracker().MarkPageDirty(phys >> 12U);
    }
    if ((f % 20U) == 0U) {
      const std::uint32_t mut_phys = 0x00800000U + ((f % k_tex_count) * 0x10000U);
      const std::uint32_t pat = 0xFF000000U | (f * 0x010203U);
      std::memcpy(memory.TranslatePhysical(mut_phys), &pat, sizeof(pat));
      memory.dirty_tracker().MarkPageDirty(mut_phys >> 12U);
    }
    REQUIRE(gpu.context()->BeginFrame());
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& tfc : bench_tfcs) {
      const auto r = gpu.texture_cache()->ResolveTexture(tfc, gpu.barrier_tracker());
      if (r.ok) {
        ++bench_ok;
      }
      if (r.cache_hit) {
        ++bench_hits;
      }
    }
    const auto t1 = std::chrono::steady_clock::now();
    total_resolve_ns += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    (void)gpu.context()->EndAndCommitFrame();
  }
  gpu.context()->WaitForIdle(5000U);
  REQUIRE(bench_ok == k_bench_frames * k_tex_count);
  REQUIRE(bench_hits == k_bench_frames * k_tex_count);

  const double ms_per_frame =
      (static_cast<double>(total_resolve_ns) / 1.0e6) / static_cast<double>(k_bench_frames);
  const TextureCacheStats tc_stats = gpu.texture_cache()->Stats();

  std::cout << "[Phase5 Golden 4] SSIM: CTX1=" << ssim_ctx1 << " DXT3A=" << ssim_dxt3a
            << " BC5(DXN)=" << ssim_bc5
            << " | Steady-state 32-tex untile + FEAT_CRC32 = " << ms_per_frame
            << " ms/frame (avg_validate=" << tc_stats.avg_validate_us
            << " us, crc_skips=" << tc_stats.crc_validated_skips << ")\n";
  REQUIRE(ms_per_frame < 0.5);

  // Verify LRU eviction cap enforces budget cleanly.
  const std::uint64_t bytes_before_evict = gpu.texture_cache()->ResidentBytes();
  REQUIRE(bytes_before_evict > 0U);
  const std::size_t evicted = gpu.texture_cache()->EvictToBudget(bytes_before_evict / 2U);
  CHECK(evicted >= 1U);
  CHECK(gpu.texture_cache()->ResidentBytes() <= bytes_before_evict / 2U);

  gpu.Shutdown();
}

// =============================================================================
// Golden Test 5: Metal 4.1 Read-Only RGB32Float texture_buffer vfetch + PrimProc
// =============================================================================
TEST_CASE("Phase 5 Golden 5: Metal 4.1 Read-Only RGB32Float texture_buffer vfetch + Primitives",
          "[gpu][metal4][phase5]") {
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
  cfg.enable_mmio_hooks = false;
  cfg.enable_readback_capture = true;
  cfg.enable_rgb_vfetch_texture_buffers = true;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  const auto vs_ucode = BuildRgb32FloatVFetchVsUcode();
  const auto ps_ucode = BuildPassThroughPsUcode();
  gpu.OnShaderLoad(ShaderType::kVertex, 0x00108000U, vs_ucode);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00109000U, ps_ucode);

  // Verify PipelineCache emitted Metal 4.1 read-only RGB32Float texture_buffer bindings!
  const std::uint64_t vs_hash = ucode::ComputeUcodeHash(vs_ucode, ucode::ShaderType::kVertex);
  const auto rgb_bindings = gpu.pipeline_cache()->FindRgbVFetchBindings(vs_hash);
  REQUIRE_FALSE(rgb_bindings.empty());
  CHECK(rgb_bindings[0].texture_index == ucode::vfetch_texture_buffer_base);

  // Packed 3-component RGB32Float quad (6 dwords / vertex: xyz + rgb, NO 4-component padding!).
  // Written in host little-endian (Endian::kNone) at 256-byte aligned physical address so
  // Metal4GraphicsSystem stamps a ZERO-COPY read-only MTLPixelFormatRGB32Float view straight over
  // 512 MiB guestRAMBuffer! Drawn via PrimitiveType::kQuadList (exercising PrimitiveProcessor!).
  constexpr std::uint32_t k_rgb_vb_phys = 0x00700000U;
  const std::array<float, 24U> packed_rgb_quad = {
      // v0: bottom-left (red)
      -0.75F,
      -0.75F,
      0.5F,
      1.0F,
      0.0F,
      0.0F,
      // v1: bottom-right (green)
      0.75F,
      -0.75F,
      0.5F,
      0.0F,
      1.0F,
      0.0F,
      // v2: top-right (blue)
      0.75F,
      0.75F,
      0.5F,
      0.0F,
      0.0F,
      1.0F,
      // v3: top-left (yellow)
      -0.75F,
      0.75F,
      0.5F,
      1.0F,
      1.0F,
      0.0F,
  };
  std::memcpy(memory.TranslatePhysical(k_rgb_vb_phys), packed_rgb_quad.data(),
              packed_rgb_quad.size() * sizeof(float));

  auto& regs = gpu.command_processor()->register_file();
  // Reference geometry uses OpenGL/Metal (x+0.5, y+0.5) pixel centers (D3DRS_HALFPIXELOFFSET=TRUE).
  PaSuVtxCntl vtx_cntl{};
  vtx_cntl.set_pix_center(true);
  regs.Write(Register::kPaSuVtxCntl, vtx_cntl.raw);
  RbModeControl mc{};
  mc.set_edram_mode(EdramMode::kColorDepth);
  regs.Write(Register::kRbModeControl, mc.raw);
  RbSurfaceInfo si{};
  si.set_surface_pitch(k_w);
  si.set_msaa_samples(MsaaSamples::k1X);
  regs.Write(Register::kRbSurfaceInfo, si.raw);
  RbColorInfo ci{};
  ci.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
  regs.Write(Register::kRbColorInfo, ci.raw);
  regs.Write(Register::kRbClearColor, 0xFF201810U);  // Dark navy background
  ConfigureVfc(regs, 0U, k_rgb_vb_phys, static_cast<std::uint32_t>(packed_rgb_quad.size()),
               Endian::kNone);

  // Draw kQuadList (4 vertices -> PrimitiveProcessor converts to 6-index kTriangleList!).
  DrawCallInfo quad_draw{};
  quad_draw.primitive_type = PrimitiveType::kQuadList;
  quad_draw.index_source = IndexSource::kAutoIndex;
  quad_draw.index_count = 4U;
  gpu.OnDraw(quad_draw);

  (void)gpu.Swap(0U, k_w, k_h);
  std::vector<std::uint8_t> got_rgba;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&got_rgba));

  const Metal4GraphicsStats stats = gpu.Stats();
  REQUIRE(stats.rgb_vfetch_views_stamped >= 1U);
  REQUIRE(stats.converted_primitive_draws >= 1U);

  // Exact CPU reference rasterizer for the two triangles of kQuadList: (v0,v1,v2) and (v0,v2,v3).
  std::vector<float> ref_img(static_cast<std::size_t>(k_w) * k_h * 4U);
  const float bg[4] = {0x10 / 255.0F, 0x18 / 255.0F, 0x20 / 255.0F, 1.0F};
  for (std::uint32_t y = 0U; y < k_h; ++y) {
    for (std::uint32_t x = 0U; x < k_w; ++x) {
      const float ndc_x = ((static_cast<float>(x) + 0.5F) / static_cast<float>(k_w)) * 2.0F - 1.0F;
      const float ndc_y = 1.0F - ((static_cast<float>(y) + 0.5F) / static_cast<float>(k_h)) * 2.0F;
      const std::size_t idx = (static_cast<std::size_t>(y) * k_w + x) * 4U;

      if (ndc_x >= -0.75F && ndc_x <= 0.75F && ndc_y >= -0.75F && ndc_y <= 0.75F) {
        const float u = (ndc_x + 0.75F) / 1.5F;  // 0 left -> 1 right
        const float v = (ndc_y + 0.75F) / 1.5F;  // 0 bottom -> 1 top
        float r = 0.0F;
        float g = 0.0F;
        float b = 0.0F;
        if (u >= v) {
          // Triangle (v0, v1, v2): barycentric w0 = 1 - u, w1 = u - v, w2 = v
          const float w0 = 1.0F - u;
          const float w1 = u - v;
          const float w2 = v;
          r = w0 * 1.0F;
          g = w1 * 1.0F;
          b = w2 * 1.0F;
        } else {
          // Triangle (v0, v2, v3): barycentric w0 = 1 - v, w2 = u, w3 = v - u
          const float w0 = 1.0F - v;
          const float w2 = u;
          const float w3 = v - u;
          r = w0 * 1.0F + w3 * 1.0F;
          g = w3 * 1.0F;
          b = w2 * 1.0F;
        }
        ref_img[idx + 0U] = r;
        ref_img[idx + 1U] = g;
        ref_img[idx + 2U] = b;
        ref_img[idx + 3U] = 1.0F;
      } else {
        ref_img[idx + 0U] = bg[0];
        ref_img[idx + 1U] = bg[1];
        ref_img[idx + 2U] = bg[2];
        ref_img[idx + 3U] = bg[3];
      }
    }
  }

  const double ssim = ComputeSsim(Rgba8ToNormalizedFloat(got_rgba), ref_img, k_w, k_h, 4U);
  std::cout << "[Phase5 Golden 5] Metal 4.1 Read-Only RGB32Float texture_buffer vfetch + "
               "kQuadList SSIM = "
            << ssim << "\n";
  REQUIRE(ssim >= 0.998);

  // Also verify kTriangleFan & kLineLoop conversion execute cleanly with 0 Metal validation errors.
  DrawCallInfo fan_draw{};
  fan_draw.primitive_type = PrimitiveType::kTriangleFan;
  fan_draw.index_source = IndexSource::kAutoIndex;
  fan_draw.index_count = 4U;
  gpu.OnDraw(fan_draw);

  DrawCallInfo loop_draw{};
  loop_draw.primitive_type = PrimitiveType::kLineLoop;
  loop_draw.index_source = IndexSource::kAutoIndex;
  loop_draw.index_count = 4U;
  gpu.OnDraw(loop_draw);

  // Also test endian-swapped (k8in32) RGB32Float vfetch staging + custom primitive restart index.
  constexpr std::uint32_t k_be_rgb_phys = 0x00720000U;
  auto* be_dst = reinterpret_cast<std::uint32_t*>(memory.TranslatePhysical(k_be_rgb_phys));
  for (std::size_t i = 0U; i < packed_rgb_quad.size(); ++i) {
    be_dst[i] = GpuEndianSwap32(std::bit_cast<std::uint32_t>(packed_rgb_quad[i]), Endian::k8in32);
  }
  ConfigureVfc(regs, 0U, k_be_rgb_phys, static_cast<std::uint32_t>(packed_rgb_quad.size()),
               Endian::k8in32);
  PaSuScModeCntl mode_cntl{};
  mode_cntl.raw = (1U << 21U);  // enable primitive restart index
  regs.Write(Register::kPaSuScModeCntl, mode_cntl.raw);
  regs.Write(Register::kVgtMultiPrimIbResetIndx, 0x0000BEEFU);
  const std::array<std::uint16_t, 7U> restart_idx = {0U, 1U, 2U, 0xBEEFU, 0U, 2U, 3U};
  constexpr std::uint32_t k_ib_phys = 0x00730000U;
  std::memcpy(memory.TranslatePhysical(k_ib_phys), restart_idx.data(),
              restart_idx.size() * sizeof(std::uint16_t));
  DrawCallInfo restart_draw{};
  restart_draw.primitive_type = PrimitiveType::kTriangleStrip;
  restart_draw.index_source = IndexSource::kDma;
  restart_draw.index_format = IndexFormat::kInt16;
  restart_draw.index_endian = Endian::kNone;
  restart_draw.index_count = 7U;
  restart_draw.index_buffer_phys_addr = k_ib_phys;
  restart_draw.index_buffer_size_words = 4U;
  gpu.OnDraw(restart_draw);

  gpu.OnFlushPendingWork();
  CHECK(gpu.Stats().converted_primitive_draws >= 4U);

  gpu.Shutdown();
}

// =============================================================================
// Phase 5 Coverage: Multi-Format TextureCache, MSAA Depth Resolve & Programmable
// Blending (PWL / 16_EXPAND) Path Verification
// =============================================================================

TEST_CASE("Phase 5 Coverage: TextureCache Dimensions/BC Formats + EdramManager MSAA Depth & PWL",
          "[gpu][metal4][phase5]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  Metal4GraphicsConfig cfg{};
  cfg.default_width = 32U;
  cfg.default_height = 32U;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_mmio_hooks = false;
  cfg.enable_readback_capture = false;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  auto* tc = gpu.texture_cache();
  auto* em = gpu.edram_manager();
  auto* ctx = gpu.context();
  auto* bt = gpu.barrier_tracker();

  // Exercise 1D, 2D (DXT1, DXT2_3, DXT4_5, DXT5A, DXT3A_AS_1_1_1_1, 16_16_16_16_FLOAT,
  // 8_8_8_8_GAMMA), 3D (RGBA8 + CTX1 + DXT3A), and Cube textures in TextureCache!
  auto make_tfc_dim = [](std::uint32_t phys, TextureDimension dim, TextureFormat fmt,
                         std::uint32_t w, std::uint32_t h, std::uint32_t d, bool tiled,
                         std::uint32_t clamp_x = 0U, std::uint32_t aniso = 2U) {
    TextureFetchConstant tfc{};
    tfc.words[0] =
        2U | ((clamp_x & 7U) << 10U) | (1U << 13U) | (3U << 16U) | (tiled ? (1U << 31U) : 0U);
    tfc.words[1] = static_cast<std::uint32_t>(fmt) |
                   (static_cast<std::uint32_t>(Endian::k8in16) << 6U) | ((phys >> 12U) << 12U);
    if (dim == TextureDimension::k1D) {
      tfc.words[2] = (w - 1U) & 0xFFFFFFU;
    } else if (dim == TextureDimension::k3D) {
      tfc.words[2] =
          ((w - 1U) & 0x7FFU) | (((h - 1U) & 0x7FFU) << 11U) | (((d - 1U) & 0x3FFU) << 22U);
    } else {
      tfc.words[2] = ((w - 1U) & 0x1FFFU) | (((h - 1U) & 0x1FFFU) << 13U);
    }
    tfc.words[3] = PackTextureFetchSwizzle(0x688U) | (1U << 19U) | (1U << 21U) | (1U << 23U) |
                   ((aniso & 7U) << 25U);
    tfc.words[4] = 0U;
    tfc.words[5] = (static_cast<std::uint32_t>(dim) << 9U) | (1U << 0U);
    return tfc;
  };

  const std::array<TextureFetchConstant, 13U> variety_tfcs = {{
      make_tfc_dim(0x00A00000U, TextureDimension::k1D, TextureFormat::k_8_8_8_8, 32U, 1U, 1U, false,
                   0U, 0U),
      make_tfc_dim(0x00A10000U, TextureDimension::k2D, TextureFormat::k_DXT1, 32U, 32U, 1U, true,
                   1U, 1U),
      make_tfc_dim(0x00A20000U, TextureDimension::k2D, TextureFormat::k_DXT2_3, 32U, 32U, 1U, true,
                   2U, 2U),
      make_tfc_dim(0x00A30000U, TextureDimension::k2D, TextureFormat::k_DXT4_5, 32U, 32U, 1U, true,
                   3U, 3U),
      make_tfc_dim(0x00A40000U, TextureDimension::k2D, TextureFormat::k_DXT5A, 32U, 32U, 1U, true,
                   6U, 4U),
      make_tfc_dim(0x00A50000U, TextureDimension::k2D, TextureFormat::k_DXT3A_AS_1_1_1_1, 32U, 32U,
                   1U, true),
      make_tfc_dim(0x00A60000U, TextureDimension::k2D, TextureFormat::k_16_16_16_16_FLOAT, 16U, 16U,
                   1U, true),
      make_tfc_dim(0x00A70000U, TextureDimension::k2D, TextureFormat::k_8_8_8_8_GAMMA_EDRAM, 16U,
                   16U, 1U, false),
      make_tfc_dim(0x00A80000U, TextureDimension::k2D, TextureFormat::k_32_32_32_32_FLOAT, 8U, 8U,
                   1U, false),
      make_tfc_dim(0x00A90000U, TextureDimension::k3D, TextureFormat::k_8_8_8_8, 8U, 8U, 4U, true),
      make_tfc_dim(0x00AA0000U, TextureDimension::k3D, TextureFormat::k_CTX1, 16U, 16U, 4U, true),
      make_tfc_dim(0x00AB0000U, TextureDimension::k3D, TextureFormat::k_DXT3A, 16U, 16U, 4U, true),
      make_tfc_dim(0x00AC0000U, TextureDimension::kCube, TextureFormat::k_8_8_8_8, 16U, 16U, 1U,
                   true),
  }};

  REQUIRE(ctx->BeginFrame());
  bt->BeginCommandBuffer();
  for (const auto& tfc : variety_tfcs) {
    CHECK(tc->NeedsComputeUpload(tfc));
    const auto r = tc->ResolveTexture(tfc, bt);
    REQUIRE(r.ok);
    CHECK(r.uploaded_or_updated);
    CHECK_FALSE(tc->NeedsComputeUpload(tfc));
  }
  bt->EndCommandBuffer();
  const std::uint64_t tex_fence = ctx->EndAndCommitFrame();
  REQUIRE(ctx->WaitForFence(tex_fence, 5000U));
  CHECK(tc->Stats().bc_blit_uploads >= 4U);
  CHECK(tc->Stats().ctx1_decodes >= 1U);
  CHECK(tc->Stats().dxt3a_decodes >= 2U);

  // Exercise 4x MSAA persistent depth resolve (texture2d_ms path) + 2x MSAA sample positions +
  // ClearTiles / ResetStats / ClearAll!
  REQUIRE(ctx->BeginFrame());
  bt->BeginCommandBuffer();
  EdramRenderPassRequest msaa4_depth_req{};
  msaa4_depth_req.width = 32U;
  msaa4_depth_req.height = 32U;
  msaa4_depth_req.msaa_samples = MsaaSamples::k4X;
  msaa4_depth_req.transient_color = true;
  msaa4_depth_req.transient_depth = false;
  msaa4_depth_req.enable_multisample_resolve_target = true;
  msaa4_depth_req.clear_color[0] = true;
  msaa4_depth_req.clear_depth = true;
  msaa4_depth_req.clear_depth_value = 0.5F;
  msaa4_depth_req.clear_stencil = true;
  msaa4_depth_req.clear_stencil_value = 0x5AU;
  msaa4_depth_req.pass_desc.color_targets[0] = EdramSurfaceDesc{
      .active = true,
      .is_depth = false,
      .cleared_before_load = true,
      .edram_base = 0U,
      .pitch_pixels = 32U,
      .height_pixels = 32U,
      .msaa_samples = MsaaSamples::k4X,
      .color_format = ColorRenderTargetFormat::k_8_8_8_8_GAMMA,
  };
  msaa4_depth_req.pass_desc.depth_target = EdramSurfaceDesc{
      .active = true,
      .is_depth = true,
      .cleared_before_load = true,
      .edram_base = 1024U,
      .pitch_pixels = 32U,
      .height_pixels = 32U,
      .msaa_samples = MsaaSamples::k4X,
      .depth_format = DepthRenderTargetFormat::kD24S8,
  };
  REQUIRE(em->PrepareRenderPass(msaa4_depth_req));
  EdramDepthTransferRequest msaa4_dres{};
  msaa4_dres.edram_base = 1024U;
  msaa4_dres.guest_base_bytes = 0x00B00000U;
  msaa4_dres.guest_pitch_pixels = 32U;
  msaa4_dres.rect_width = 32U;
  msaa4_dres.rect_height = 32U;
  msaa4_dres.msaa_samples = MsaaSamples::k4X;
  msaa4_dres.depth_format = DepthRenderTargetFormat::kD24S8;
  msaa4_dres.endian = Endian::k8in32;
  msaa4_dres.guest_tiled = true;
  msaa4_dres.include_stencil = true;
  REQUIRE(em->ResolveDepthToGuestRam(msaa4_dres, bt));
  bt->EndCommandBuffer();
  const std::uint64_t msaa_fence = ctx->EndAndCommitFrame();
  REQUIRE(ctx->WaitForFence(msaa_fence, 5000U));
  CHECK(em->MemorylessResidentBytes() == 0U);

  // Exercise 2x MSAA + PWL & 16_EXPAND programmable blend PSO variants!
  const auto vs_ucode = BuildPosAttr4VsUcode();
  const auto ps_ucode = BuildPassThroughPsUcode();
  gpu.OnShaderLoad(ShaderType::kVertex, 0x0010A000U, vs_ucode);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x0010B000U, ps_ucode);
  const std::uint64_t vs_h = ucode::ComputeUcodeHash(vs_ucode, ucode::ShaderType::kVertex);
  const std::uint64_t ps_h = ucode::ComputeUcodeHash(ps_ucode, ucode::ShaderType::kPixel);
  for (const auto mode :
       {ColorRenderTargetFormat::k_8_8_8_8_GAMMA, ColorRenderTargetFormat::k_16_16_16_16}) {
    RenderPipelineKey pk{};
    pk.vs_hash = vs_h;
    pk.ps_hash = ps_h;
    pk.color_target_mask = 0x1U;
    pk.sample_count = 2U;
    pk.rasterization_enabled = true;
    pk.attachments[0].format = mode;
    pk.attachments[0].edram_blend_mode = (mode == ColorRenderTargetFormat::k_8_8_8_8_GAMMA)
                                             ? ucode::EdramBlendMode::kPwlGamma
                                             : ucode::EdramBlendMode::k16Expand;
    pk.attachments[0].blend_enabled = true;
    REQUIRE(gpu.pipeline_cache()->GetOrCreateRenderPipeline(pk).ok);
  }

  em->ClearTiles(0U, 16U);
  em->ResetStats();
  tc->ResetStats();
  tc->ClearAll();
  CHECK(tc->ResidentBytes() == 0U);

  gpu.Shutdown();
}

// =============================================================================
// Phase 5 Coverage 2: EdramManager MRT (RT0..3) / Eviction / Depth OnResolve,
// TextureCache Tight LRU + Uncompressed Formats, MMIO Hooks & Context Helpers
// =============================================================================

namespace {

[[nodiscard]] std::vector<std::uint32_t> BuildMrt4PassThroughPsUcode() {
  Phase5UcodeBuilder b;
  std::uint32_t first_slot = 0U;
  for (std::uint8_t rt = 0U; rt < 4U; ++rt) {
    const std::uint32_t s = b.AddAlu(ucode::AluInstruction{
        .vector_opc = ucode::AluVectorOpcode::kMax,
        .vector_dest = rt,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });
    if (rt == 0U) {
      first_slot = s;
    }
  }
  (void)b.AddCf({.opcode = ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = ucode::AllocType::kInterpolators,
                 .alloc_size = 3U});
  (void)b.AddCf({.opcode = ucode::ControlFlowOpcode::kExecEnd, .address = first_slot, .count = 4U});
  return b.Build();
}

}  // namespace

TEST_CASE("Phase 5 Coverage 2: EdramManager MRT/Eviction/DepthResolve, TextureCache LRU & MMIO",
          "[gpu][metal4][phase5]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  // 1. EdramManager surface cache eviction (cap = 8), fallback RT0, enable_depth_stencil = false,
  //    force_tier_b_telemetry, tile_tracker(), and memoryless-depth fallback in
  //    ResolveDepthToGuestRam.
  {
    Metal4GraphicsConfig cfg{};
    cfg.default_width = 32U;
    cfg.default_height = 32U;
    cfg.enable_vblank_thread = false;
    cfg.start_command_processor_thread = false;
    cfg.enable_mmio_hooks = true;  // Exercises GPU MMIO read/write hooks!
    cfg.enable_readback_capture = false;
    cfg.edram_config.max_cached_surfaces = 8U;
    cfg.edram_config.force_tier_b_telemetry = true;
    cfg.texture_cache_config.max_cached_textures = 4U;
    cfg.texture_cache_config.max_cache_bytes = 64ULL * 1024ULL;

    Metal4GraphicsSystem gpu(cfg);
    REQUIRE(gpu.Initialize(&memory));

    // Verify GPU MMIO read/write hooks (including kCpRbWptr special case).
    const std::uint32_t clear_mmio =
        xello::memory::xenos_gpu_mmio_base + (RegIndex(Register::kRbClearColor) << 2U);
    const std::uint32_t wptr_mmio =
        xello::memory::xenos_gpu_mmio_base + (RegIndex(Register::kCpRbWptr) << 2U);
    REQUIRE(memory.mmio_registry().Write32(clear_mmio, 0xFF112233U));
    std::uint32_t read_back = 0U;
    REQUIRE(memory.mmio_registry().Read32(clear_mmio, &read_back));
    CHECK(read_back == 0xFF112233U);
    REQUIRE(memory.mmio_registry().Write32(wptr_mmio, 0U));
    REQUIRE(memory.mmio_registry().Read32(wptr_mmio, &read_back));
    CHECK(read_back == 0U);

    // Exercise Metal4Context accessors & capture guards.
    auto* ctx = gpu.context();
    CHECK(ctx->TextureViewPoolCapacity() >= 4096U);
    CHECK(ctx->TextureViewPoolBaseResourceId() != 0U);
    CHECK(ctx->ConstantRingSlotCapacityBytes() > 0U);
    CHECK(ctx->ConstantRingSlotUsedBytes() == 0U);
    CHECK(ctx->GuestRamCpuPointer() != nullptr);
    CHECK(ctx->Config().texture_view_pool_capacity >= 4096U);
    CHECK(ctx->ResidencySetAllocationCount() >= 1U);
    CHECK(ctx->CompletedFenceValue() <= ctx->LastSubmittedFenceValue());
    CHECK(ctx->GuestRamSizeBytes() == xello::memory::physical_ram_size);
    (void)ctx->SupportsGpuTraceCapture();
    CHECK_FALSE(ctx->IsCaptureActive());
    ctx->ConfigureFrameCapture(std::nullopt, {});
    CHECK_FALSE(ctx->BeginGpuTraceCapture({}));
    ctx->EndGpuTraceCapture();

    // Exercise EdramManager::EvictSurfacesIfNeeded() by allocating > 8 distinct persistent surfaces
    // (distinct edram_base + color formats, plus enable_depth_stencil = false & all-inactive RT0).
    auto* em = gpu.edram_manager();
    const EdramManager& em_const = *em;
    CHECK(em_const.tile_tracker().stats().tier_b_passes ==
          em->tile_tracker().stats().tier_b_passes);

    const std::array<ColorRenderTargetFormat, 10U> all_rt_fmts = {{
        ColorRenderTargetFormat::k_8_8_8_8,
        ColorRenderTargetFormat::k_8_8_8_8_GAMMA,
        ColorRenderTargetFormat::k_2_10_10_10,
        ColorRenderTargetFormat::k_2_10_10_10_FLOAT,
        ColorRenderTargetFormat::k_16_16,
        ColorRenderTargetFormat::k_16_16_16_16,
        ColorRenderTargetFormat::k_16_16_FLOAT,
        ColorRenderTargetFormat::k_16_16_16_16_FLOAT,
        ColorRenderTargetFormat::k_32_FLOAT,
        ColorRenderTargetFormat::k_32_32_FLOAT,
    }};
    for (std::uint32_t i = 0U; i < all_rt_fmts.size(); ++i) {
      EdramRenderPassRequest req{};
      req.width = 32U;
      req.height = 32U;
      req.msaa_samples = MsaaSamples::k1X;
      req.transient_color = false;
      req.transient_depth = false;
      req.enable_depth_stencil = (i % 2U == 0U);
      req.clear_color[0] = true;
      req.pass_desc.color_targets[0] = EdramSurfaceDesc{
          .active = true,
          .is_depth = false,
          .cleared_before_load = true,
          .edram_base = i * 64U,
          .pitch_pixels = 32U,
          .height_pixels = 32U,
          .color_format = all_rt_fmts[i],
      };
      if (req.enable_depth_stencil) {
        req.pass_desc.depth_target = EdramSurfaceDesc{
            .active = true,
            .is_depth = true,
            .cleared_before_load = true,
            .edram_base = 1024U + (i * 32U),
            .pitch_pixels = 32U,
            .height_pixels = 32U,
            .depth_format = DepthRenderTargetFormat::kD24S8,
        };
      }
      REQUIRE(em->PrepareRenderPass(req));
    }

    // All-inactive fallback RT0 + enable_depth_stencil = false.
    EdramRenderPassRequest empty_req{};
    empty_req.width = 32U;
    empty_req.height = 32U;
    empty_req.transient_color = true;
    empty_req.transient_depth = true;
    empty_req.enable_depth_stencil = false;
    REQUIRE(em->PrepareRenderPass(empty_req));
    CHECK(em->ActivePassInfo().color_target_mask == 0x1U);
    CHECK(em->MemorylessResidentBytes() == 0U);

    // 2. MRT 4-RT draw + OnResolve for RT0, RT1, RT2, RT3 exercising
    // TileResolveEntryNameForRt(0..3)
    //    and ColorFormatBytesPerPixel 1B / 2B / 8B / 16B + PM4 depth OnResolve
    //    (BuildDepthResolveRequest
    //    + memoryless depth fallback in ResolveDepthToGuestRam)!
    const auto vs_ucode = BuildPosAttr4VsUcode();
    const auto mrt_ps_ucode = BuildMrt4PassThroughPsUcode();
    gpu.OnShaderLoad(ShaderType::kVertex, 0x0010C000U, vs_ucode);
    gpu.OnShaderLoad(ShaderType::kPixel, 0x0010D000U, mrt_ps_ucode);

    constexpr std::uint32_t k_vb_phys = 0x00B80000U;
    const std::array<VertexPosColor4, 3U> tri = {{
        {-1.0F, -1.0F, 0.5F, 1.0F, 0.8F, 0.4F, 0.2F, 1.0F},
        {1.0F, -1.0F, 0.5F, 1.0F, 0.8F, 0.4F, 0.2F, 1.0F},
        {0.0F, 1.0F, 0.5F, 1.0F, 0.8F, 0.4F, 0.2F, 1.0F},
    }};
    WriteBeVertices4(memory, k_vb_phys, tri);

    auto& regs = gpu.command_processor()->register_file();
    RbModeControl mc{};
    mc.set_edram_mode(EdramMode::kColorDepth);
    regs.Write(Register::kRbModeControl, mc.raw);
    RbSurfaceInfo si{};
    si.set_surface_pitch(32U);
    si.set_msaa_samples(MsaaSamples::k1X);
    regs.Write(Register::kRbSurfaceInfo, si.raw);
    RbColorInfo ci0{};
    ci0.set_color_base(0U);
    ci0.set_color_format(ColorRenderTargetFormat::k_8_8_8_8_GAMMA);
    RbColorInfo ci1{};
    ci1.set_color_base(128U);
    ci1.set_color_format(ColorRenderTargetFormat::k_16_16_16_16);
    RbColorInfo ci2{};
    ci2.set_color_base(256U);
    ci2.set_color_format(ColorRenderTargetFormat::k_16_16_16_16_FLOAT);
    RbColorInfo ci3{};
    ci3.set_color_base(384U);
    ci3.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
    regs.Write(Register::kRbColorInfo, ci0.raw);
    regs.Write(Register::kRbColor1Info, ci1.raw);
    regs.Write(Register::kRbColor2Info, ci2.raw);
    regs.Write(Register::kRbColor3Info, ci3.raw);
    regs.Write(Register::kRbColorMask, 0x0000FFFFU);

    // Non-zero D24FS8 clear depth value (hits Float20e4To32 branch in EnsureRenderEncoderLocked!).
    RbDepthInfo di{};
    di.set_depth_base(1024U);
    di.set_depth_format(DepthRenderTargetFormat::kD24FS8);
    regs.Write(Register::kRbDepthInfo, di.raw);
    RbDepthClearValue dcv{};
    dcv.set_depth_clear(Float32To20e4(0.5F));
    dcv.set_stencil_clear(0x33U);
    regs.Write(Register::kRbDepthClearValue, dcv.raw);
    ConfigureVfc(regs, 0U, k_vb_phys, static_cast<std::uint32_t>(tri.size() * 8U), Endian::k8in32);

    DrawCallInfo draw{};
    draw.primitive_type = PrimitiveType::kTriangleList;
    draw.index_source = IndexSource::kAutoIndex;
    draw.index_count = 3U;
    gpu.OnDraw(draw);

    // Resolve all 4 MRT color targets using 1B, 2B, 8B, and 16B ColorFormat destinations + scissor!
    const std::array<ColorFormat, 4U> dst_fmts = {
        ColorFormat::k_8,
        ColorFormat::k_5_6_5,
        ColorFormat::k_16_16_16_16_FLOAT,
        ColorFormat::k_32_32_32_32_FLOAT,
    };
    const std::array<RbColorInfo, 4U> src_cis = {ci0, ci1, ci2, ci3};
    for (std::uint32_t rt = 0U; rt < 4U; ++rt) {
      ResolveInfo res{};
      res.copy_control.set_copy_src_select(rt);
      res.copy_control.set_copy_sample_select(CopySampleSelect::kSample0);
      res.copy_control.set_copy_command(CopyCommand::kRaw);
      res.copy_control.set_color_clear_enable(rt == 3U);
      res.copy_control.set_clear_mask(0xFU);
      res.copy_dest_base_phys = 0x00C00000U + (rt * 0x10000U);
      res.copy_dest_pitch.set_copy_dest_pitch(32U);
      res.copy_dest_pitch.set_copy_dest_height(32U);
      res.copy_dest_info.set_copy_dest_format(dst_fmts[rt]);
      res.copy_dest_info.set_copy_dest_endian(Endian::k8in32);
      res.copy_dest_info.set_copy_dest_array(false);
      res.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = 16U, .bottom = 16U};
      res.surface_info = si;
      res.source_color_info = src_cis[rt];
      gpu.OnResolve(res);
    }

    // PM4 depth resolve through Metal4GraphicsSystem::OnResolve (exercises BuildDepthResolveRequest
    // + memoryless depth fallback inside ResolveDepthToGuestRam!).
    ResolveInfo dres{};
    dres.copy_control.set_copy_src_select(4U);  // depth source!
    dres.copy_control.set_copy_command(CopyCommand::kRaw);
    dres.copy_control.set_depth_clear_enable(true);
    dres.copy_dest_base_phys = 0x00C80000U;
    dres.copy_dest_pitch.set_copy_dest_pitch(32U);
    dres.copy_dest_info.set_copy_dest_endian(Endian::k8in32);
    dres.copy_dest_info.set_copy_dest_array(true);
    dres.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = 32U, .bottom = 32U};
    dres.surface_info = si;
    dres.source_depth_info = di;
    gpu.OnResolve(dres);
    gpu.OnFlushPendingWork();
    CHECK(gpu.Stats().edram.tile_resolves_dispatched >= 4U);
    CHECK(gpu.Stats().edram.depth_resolves_dispatched >= 1U);

    // 3. TextureCache tight LRU eviction (max_cached_textures = 4, max_cache_bytes = 64 KiB) +
    //    uncompressed format matrix (k_8, k_8_8, k_16_FLOAT, k_16_16_FLOAT, k_32_FLOAT,
    //    k_32_32_FLOAT, k_2_10_10_10) + SwizzleChannel::kZero/kOne +
    //    ClearMemoryPageState/MaxCacheBytes!
    auto* tc = gpu.texture_cache();
    CHECK(tc->MaxCacheBytes() == 64ULL * 1024ULL);
    CHECK_FALSE(tc->ClearMemoryPageState());
    tc->SetClearMemoryPageState(true);
    CHECK(tc->ClearMemoryPageState());
    tc->SetClearMemoryPageState(false);

    const std::array<TextureFormat, 7U> uncomp_fmts = {{
        TextureFormat::k_8,
        TextureFormat::k_8_8,
        TextureFormat::k_16_FLOAT,
        TextureFormat::k_16_16_FLOAT,
        TextureFormat::k_32_FLOAT,
        TextureFormat::k_32_32_FLOAT,
        TextureFormat::k_2_10_10_10,
    }};
    REQUIRE(ctx->BeginFrame());
    gpu.barrier_tracker()->BeginCommandBuffer();
    for (std::uint32_t i = 0U; i < uncomp_fmts.size(); ++i) {
      // Swizzle 0x548 = (R=X, G=Y, B=Zero(4), A=One(5)) exercises kZero/kOne swizzle mapping!
      TextureFetchConstant tfc = MakeTexFetchConst2D(0x00D00000U + (i * 0x10000U), 16U, 16U,
                                                     uncomp_fmts[i], Endian::kNone, false, 0x548U);
      // Vary clamp modes (4, 5, 6, 7) to cover all MapXenosClampMode cases.
      tfc.words[0] = (tfc.words[0] & ~(0x1FFU << 10U)) | (((4U + (i % 4U)) & 7U) << 10U) |
                     (((5U + (i % 3U)) & 7U) << 13U) | (7U << 16U);
      REQUIRE(tc->ResolveTexture(tfc, gpu.barrier_tracker()).ok);
    }
    gpu.barrier_tracker()->EndCommandBuffer();
    const std::uint64_t lru_fence = ctx->EndAndCommitFrame();
    REQUIRE(ctx->WaitForFence(lru_fence, 5000U));
    CHECK(tc->Stats().lru_evictions >= 3U);

    // Also test D24S8 non-zero clear depth path in EnsureRenderEncoderLocked.
    di.set_depth_format(DepthRenderTargetFormat::kD24S8);
    regs.Write(Register::kRbDepthInfo, di.raw);
    dcv.set_depth_clear(0x00800000U);
    regs.Write(Register::kRbDepthClearValue, dcv.raw);
    gpu.OnDraw(draw);
    gpu.OnFlushPendingWork();

    gpu.Shutdown();
  }
}

TEST_CASE("Track 4 hardening: CRIT-04 view pool, CRIT-05 GPU-write CRC bypass, CRIT-06 dual "
          "depth+color resolve & depth_base=0",
          "[gpu][metal4][edram][texture][hardening]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  Metal4GraphicsConfig cfg{};
  cfg.default_width = 64U;
  cfg.default_height = 64U;
  cfg.enable_readback_capture = true;
  cfg.enable_async_specialization = false;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  // CRIT-04: Transient + persistent view pool expanded to >= 16384 slots.
  CHECK(gpu.context()->TextureViewPoolCapacity() >= 16384U);

  // CRIT-05: MarkGpuWrittenRange() must invalidate TextureCache entries overlapping GPU-written
  // guest pages and bypass CPU FEAT_CRC32 skip without touching CPU RAM or dirty table.
  {
    constexpr std::uint32_t k_tex_w = 32U;
    constexpr std::uint32_t k_tex_h = 32U;
    constexpr std::uint32_t k_tex_phys = 0x00800000U;
    auto* tex_ram = reinterpret_cast<std::uint32_t*>(memory.TranslatePhysical(k_tex_phys));
    for (std::uint32_t i = 0U; i < k_tex_w * k_tex_h; ++i) {
      tex_ram[i] = GpuEndianSwap32(0xFF336699U, Endian::k8in32);
    }

    const TextureFetchConstant tfc = MakeTexFetchConst2D(
        k_tex_phys, k_tex_w, k_tex_h, TextureFormat::k_8_8_8_8, Endian::k8in32, /*tiled=*/false);
    auto* ctx = gpu.context();
    auto* tc = gpu.texture_cache();
    auto* bt = gpu.barrier_tracker();
    REQUIRE(ctx != nullptr);
    REQUIRE(tc != nullptr);
    REQUIRE(bt != nullptr);

    REQUIRE(ctx->BeginFrame());
    bt->BeginCommandBuffer();
    const auto first = tc->ResolveTexture(tfc, bt);
    REQUIRE(first.ok);
    CHECK(first.uploaded_or_updated);
    CHECK_FALSE(first.crc_skipped);

    const auto second = tc->ResolveTexture(tfc, bt);
    REQUIRE(second.ok);
    CHECK(second.cache_hit);
    CHECK_FALSE(second.uploaded_or_updated);

    // Simulate an asynchronous GPU resolve or MEMEXPORT writing [k_tex_phys, +4096) directly.
    tc->MarkGpuWrittenRange(k_tex_phys, k_tex_w * k_tex_h * 4U);
    CHECK(tc->NeedsComputeUpload(tfc));
    const auto third = tc->ResolveTexture(tfc, bt);
    REQUIRE(third.ok);
    CHECK(third.uploaded_or_updated);
    CHECK_FALSE(third.crc_skipped);
    CHECK(tc->Stats().gpu_write_invalidations >= 1U);

    bt->EndCommandBuffer();
    const std::uint64_t fence = ctx->EndAndCommitFrame();
    REQUIRE(ctx->WaitForFence(fence, 5000U));
  }

  // CRIT-04 + CRIT-06:
  // - Draw 1 textured quad on a fresh frame (verifying EnsureFrameActiveLocked runs BEFORE
  //   BindTexturesBeforeRenderPassLocked so Draw 1 view slot is NOT clobbered!).
  // - Explicit depth_base = 0 with color_base = 32 (verifying depth_base == 0 is preserved!).
  // - Immediate depth OnResolve followed by color OnResolve (verifying depth resolve closing
  //   active_render_encoder does NOT silently drop the subsequent color resolve!).
  {
    constexpr std::uint32_t k_w = 64U;
    constexpr std::uint32_t k_h = 64U;
    constexpr std::uint32_t k_vb_phys = 0x00820000U;
    constexpr std::uint32_t k_tex_phys = 0x00830000U;
    constexpr std::uint32_t k_depth_dst_phys = 0x00840000U;
    constexpr std::uint32_t k_color_dst_phys = 0x00860000U;

    const auto vs_ucode = BuildPosAttr4VsUcode();
    const auto ps_ucode = BuildTexturedPsUcode();
    gpu.OnShaderLoad(ShaderType::kVertex, 0x00120000U, vs_ucode);
    gpu.OnShaderLoad(ShaderType::kPixel, 0x00121000U, ps_ucode);

    // Solid bright green RGBA8 texture (R=0x20, G=0xE0, B=0x40, A=0xFF).
    // Xenos linear 2D textures enforce 256-byte row pitch alignment (64 dwords/row for 32x32
    // RGBA8).
    auto* tex_ram = reinterpret_cast<std::uint32_t*>(memory.TranslatePhysical(k_tex_phys));
    for (std::uint32_t i = 0U; i < 64U * 32U; ++i) {
      tex_ram[i] = GpuEndianSwap32(0xFF40E020U, Endian::k8in32);
    }

    const std::array<VertexPosColor4, 6U> quad = {{
        {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
        {1.0F, -1.0F, 0.5F, 1.0F, 1.0F, 1.0F, 0.0F, 1.0F},
        {1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
        {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
        {1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
        {-1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F},
    }};
    WriteBeVertices4(memory, k_vb_phys, quad);

    auto& regs = gpu.command_processor()->register_file();
    RbModeControl mc{};
    mc.set_edram_mode(EdramMode::kColorDepth);
    regs.Write(Register::kRbModeControl, mc.raw);

    RbSurfaceInfo si{};
    si.set_surface_pitch(k_w);
    si.set_msaa_samples(MsaaSamples::k1X);
    regs.Write(Register::kRbSurfaceInfo, si.raw);

    RbColorInfo ci{};
    ci.set_color_base(32U);
    ci.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
    regs.Write(Register::kRbColorInfo, ci.raw);

    RbDepthInfo di{};
    di.set_depth_base(0U);  // Valid guest depth_base == 0 (MUST NOT be rewritten to 1024!)
    di.set_depth_format(DepthRenderTargetFormat::kD24FS8);
    regs.Write(Register::kRbDepthInfo, di.raw);

    RbDepthControl dc{};
    dc.set_z_enable(true);
    dc.set_z_write_enable(true);
    dc.set_z_func(CompareFunction::kAlways);
    regs.Write(Register::kRbDepthControl, dc.raw);

    regs.Write(Register::kRbColorMask, 0xFU);
    ConfigureVfc(regs, 0U, k_vb_phys, static_cast<std::uint32_t>(quad.size() * 8U), Endian::k8in32);
    regs.SetTextureFetchConstant(
        1U,
        MakeTexFetchConst2D(k_tex_phys, 32U, 32U, TextureFormat::k_8_8_8_8, Endian::k8in32, false));

    std::memset(memory.TranslatePhysical(k_depth_dst_phys), 0, k_w * k_h * 4U);
    std::memset(memory.TranslatePhysical(k_color_dst_phys), 0, k_w * k_h * 4U);

    DrawCallInfo draw{};
    draw.primitive_type = PrimitiveType::kTriangleList;
    draw.index_source = IndexSource::kAutoIndex;
    draw.index_count = 6U;
    gpu.OnDraw(draw);

    // 1. Depth resolve first (closes active Tier-A render encoder!).
    ResolveInfo depth_res{};
    depth_res.copy_control.set_copy_src_select(4U);  // Depth/Stencil
    depth_res.copy_dest_base_phys = k_depth_dst_phys;
    depth_res.copy_dest_pitch.set_copy_dest_pitch(k_w);
    depth_res.copy_dest_pitch.set_copy_dest_height(k_h);
    depth_res.copy_dest_info.set_copy_dest_endian(Endian::k8in32);
    depth_res.copy_dest_info.set_copy_dest_array(false);
    depth_res.surface_info = si;
    depth_res.source_color_info = ci;
    depth_res.source_depth_info = di;
    depth_res.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
    gpu.OnResolve(depth_res);

    // 2. Color resolve immediately after depth resolve (MUST NOT be silently dropped!).
    ResolveInfo color_res{};
    color_res.copy_control.set_copy_src_select(0U);  // RT0
    color_res.copy_dest_base_phys = k_color_dst_phys;
    color_res.copy_dest_pitch.set_copy_dest_pitch(k_w);
    color_res.copy_dest_pitch.set_copy_dest_height(k_h);
    color_res.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
    color_res.copy_dest_info.set_copy_dest_endian(Endian::k8in32);
    color_res.copy_dest_info.set_copy_dest_array(false);
    color_res.surface_info = si;
    color_res.source_color_info = ci;
    color_res.source_depth_info = di;
    color_res.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
    gpu.OnResolve(color_res);

    gpu.OnFlushPendingWork();

    const EdramManagerStats estats = gpu.edram_manager()->Stats();
    CHECK(estats.depth_resolves_dispatched >= 1U);
    CHECK(estats.tile_resolves_dispatched >= 1U);

    // Verify resolved depth at center pixel is non-zero (z ~= 0.5 in 20e4; 32x32 tiled RB_COPY).
    const std::uint32_t center_tiled_idx = TiledBlockIndex2D(k_w / 2U, k_h / 2U, k_w, 4U);
    const auto* depth_words =
        reinterpret_cast<const std::uint32_t*>(memory.TranslatePhysical(k_depth_dst_phys));
    const std::uint32_t center_depth =
        GpuEndianSwap32(depth_words[center_tiled_idx], Endian::k8in32);
    CHECK(center_depth != 0U);

    // Verify resolved color at center pixel carries the sampled green texture (CRIT-04 + CRIT-06)!
    const auto* color_words =
        reinterpret_cast<const std::uint32_t*>(memory.TranslatePhysical(k_color_dst_phys));
    const std::uint32_t center_color =
        GpuEndianSwap32(color_words[center_tiled_idx], Endian::k8in32);
    const std::uint32_t r = center_color & 0xFFU;
    const std::uint32_t g = (center_color >> 8U) & 0xFFU;
    const std::uint32_t b = (center_color >> 16U) & 0xFFU;
    CHECK(g >= 0xC0U);
    CHECK(g > r);
    CHECK(g > b);
  }

  gpu.Shutdown();
}

TEST_CASE("Sprint 10: Level-0 Packed Mip-Tail GPU Untile (16x16 & 128x8 DXT1, mip_address=0)",
          "[gpu][metal4][sprint10][packed_mips]") {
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
  cfg.enable_mmio_hooks = false;
  cfg.enable_readback_capture = true;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  const auto vs_ucode = BuildPosAttr4VsUcode();
  const auto ps_ucode = BuildTexturedPsUcode();
  gpu.OnShaderLoad(ShaderType::kVertex, 0x0010A000U, vs_ucode);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x0010B000U, ps_ucode);

  constexpr std::uint32_t k_vb_phys = 0x00200000U;
  // Use U in [0, 0.25] so even a 128px-wide texture has dU/dx = 32/64 = 0.5 (LOD <= 0) on a 64px
  // quad.
  const std::array<VertexPosColor4, 6U> quad = {{
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, -1.0F, 0.5F, 1.0F, 0.25F, 1.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 0.25F, 0.0F, 0.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 0.25F, 0.0F, 0.0F, 1.0F},
      {-1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F},
  }};
  WriteBeVertices4(memory, k_vb_phys, quad);

  // Build DXT1 solid-color 8-byte blocks (c0=c1=RGB565, index bits=0) in Endian::k8in16 guest
  // order.
  const auto make_dxt1_solid_8in16 =
      [](std::uint16_t rgb565) noexcept -> std::array<std::uint8_t, 8U> {
    const std::uint16_t swapped = static_cast<std::uint16_t>((rgb565 >> 8U) | (rgb565 << 8U));
    std::array<std::uint8_t, 8U> blk{};
    std::memcpy(blk.data() + 0U, &swapped, 2U);
    std::memcpy(blk.data() + 2U, &swapped, 2U);
    return blk;
  };
  const auto blk_white = make_dxt1_solid_8in16(0xFFFFU);
  const auto blk_red = make_dxt1_solid_8in16(0xF800U);
  const auto blk_green = make_dxt1_solid_8in16(0x07E0U);

  auto write_tiled_dxt1_rect = [&](std::uint32_t base_phys, std::uint32_t ox, std::uint32_t oy,
                                   std::uint32_t bw, std::uint32_t bh,
                                   const std::array<std::uint8_t, 8U>& blk) {
    auto* base = memory.TranslatePhysical(base_phys);
    for (std::uint32_t by = 0U; by < bh; ++by) {
      for (std::uint32_t bx = 0U; bx < bw; ++bx) {
        const std::uint32_t off = TiledOffset2D(ox + bx, oy + by, 32U, 8U);
        std::memcpy(base + off, blk.data(), 8U);
      }
    }
  };

  // 1) 16x16 DXT1 packed_mips=1 mip_max=2, mip_phys=0:
  //    (0..3, 0..3) left ZERO (black!); Level 0 (4x4 blocks) at (4, 0) = WHITE;
  //    Level 1 (2x2 blocks) at (2, 0) = RED.
  constexpr std::uint32_t k_tex16_phys = 0x00300000U;
  std::memset(memory.TranslatePhysical(k_tex16_phys), 0, 8192U);
  write_tiled_dxt1_rect(k_tex16_phys, 4U, 0U, 4U, 4U, blk_white);
  write_tiled_dxt1_rect(k_tex16_phys, 2U, 0U, 2U, 2U, blk_red);

  // 2) 128x8 DXT1 packed_mips=1 mip_max=1, mip_phys=0:
  //    (0..31, 0..1) left ZERO (black!); Level 0 (32x2 blocks) at (0, 4) = WHITE;
  //    Level 1 (16x1 blocks) at (0, 2) = GREEN.
  constexpr std::uint32_t k_tex128x8_phys = 0x00310000U;
  std::memset(memory.TranslatePhysical(k_tex128x8_phys), 0, 8192U);
  write_tiled_dxt1_rect(k_tex128x8_phys, 0U, 4U, 32U, 2U, blk_white);
  write_tiled_dxt1_rect(k_tex128x8_phys, 0U, 2U, 16U, 1U, blk_green);

  auto& regs = gpu.command_processor()->register_file();
  RbModeControl mc{};
  mc.set_edram_mode(EdramMode::kColorDepth);
  regs.Write(Register::kRbModeControl, mc.raw);
  RbSurfaceInfo si{};
  si.set_surface_pitch(k_w);
  si.set_msaa_samples(MsaaSamples::k1X);
  regs.Write(Register::kRbSurfaceInfo, si.raw);
  RbColorInfo ci{};
  ci.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
  regs.Write(Register::kRbColorInfo, ci.raw);
  regs.Write(Register::kRbClearColor, 0xFF000000U);
  regs.Write(Register::kRbColorMask, 0xFU);
  ConfigureVfc(regs, 0U, k_vb_phys, static_cast<std::uint32_t>(quad.size() * 8U), Endian::k8in32);

  DrawCallInfo draw{};
  draw.primitive_type = PrimitiveType::kTriangleList;
  draw.index_source = IndexSource::kAutoIndex;
  draw.index_count = 6U;

  const std::size_t mid = (32U * k_w + 32U) * 4U;

  // Verify 16x16 Level 0 (minLOD=0) renders WHITE, not black!
  regs.SetTextureFetchConstant(
      1U, MakeTexFetchConst2D(k_tex16_phys, 16U, 16U, TextureFormat::k_DXT1, Endian::k8in16, true,
                              0x688U, 0U, 2U, 0U, true, true));
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  std::vector<std::uint8_t> rgba;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(rgba[mid + 0U] >= 245U);
  CHECK(rgba[mid + 1U] >= 245U);
  CHECK(rgba[mid + 2U] >= 245U);

  // Verify 16x16 Level 1 (minLOD=1) renders RED from base_address (NOT mip_base)!
  regs.SetTextureFetchConstant(
      1U, MakeTexFetchConst2D(k_tex16_phys, 16U, 16U, TextureFormat::k_DXT1, Endian::k8in16, true,
                              0x688U, 1U, 2U, 0U, true, true));
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(rgba[mid + 0U] >= 245U);
  CHECK(rgba[mid + 1U] <= 10U);
  CHECK(rgba[mid + 2U] <= 10U);

  // Verify 128x8 Level 0 (minLOD=0) renders WHITE from (0, 4)!
  regs.SetTextureFetchConstant(
      1U, MakeTexFetchConst2D(k_tex128x8_phys, 128U, 8U, TextureFormat::k_DXT1, Endian::k8in16,
                              true, 0x688U, 0U, 1U, 0U, true, true));
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(rgba[mid + 0U] >= 245U);
  CHECK(rgba[mid + 1U] >= 245U);
  CHECK(rgba[mid + 2U] >= 245U);

  // Verify 128x8 Level 1 (minLOD=1) renders GREEN from (0, 2) in base_address!
  regs.SetTextureFetchConstant(
      1U, MakeTexFetchConst2D(k_tex128x8_phys, 128U, 8U, TextureFormat::k_DXT1, Endian::k8in16,
                              true, 0x688U, 1U, 1U, 0U, true, true));
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(rgba[mid + 0U] <= 10U);
  CHECK(rgba[mid + 1U] >= 245U);
  CHECK(rgba[mid + 2U] <= 10U);

  gpu.Shutdown();
}

TEST_CASE("Sprint 11: Live Metal 4.1 Long-Tail Xenos Formats (k_1_REVERSE, k_1, 1D/2D 4_4_4_4/"
          "1_5_5_5/5_6_5, k_8_A/k_8_B, signed & unsigned-biased DXN/BC5, signed 10_11_11/11_11_10, "
          "16_16_16_16_EXPAND)",
          "[gpu][metal4][sprint11]") {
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
  cfg.enable_mmio_hooks = false;
  cfg.enable_readback_capture = true;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  const auto vs_ucode = BuildPosAttr4VsUcode();
  const auto ps_2d_ucode = BuildTexturedPsUcode();

  // 1D textured PS: tfetch1D slot 1 using r0.x -> r1, exports r1 -> oC0.
  auto build_textured_ps_dim = [](ucode::TextureDimension dim,
                                  bool remap_signed) -> std::vector<std::uint32_t> {
    Phase5UcodeBuilder b;
    const std::uint32_t tf0 = b.AddTFetch(ucode::TextureFetchInstruction{
        .opcode = ucode::FetchOpcode::kTextureFetch,
        .src_reg = 0U,
        .src_swiz = 0x24U,
        .dst_reg = 1U,
        .dst_swiz = 0x688U,
        .const_index = 1U,
        .dimension = dim,
        .use_computed_lod = (dim != ucode::TextureDimension::k1D),
    });
    std::uint32_t alu = 0U;
    if (remap_signed) {
      // oC0 = r1 * c0 + c1 (c0 = 0.5, c1 = 0.5 -> maps [-1, 1] -> [0, 1]).
      alu = b.AddAlu(ucode::AluInstruction{
          .vector_opc = ucode::AluVectorOpcode::kMulAdd,
          .vector_dest = 0U,
          .vector_write_mask = 0xFU,
          .export_data = true,
          .src_reg = {1U, 0U, 1U},
          .src_is_const = {false, true, true},
      });
    } else {
      alu = b.AddAlu(ucode::AluInstruction{
          .vector_opc = ucode::AluVectorOpcode::kMax,
          .vector_dest = 0U,
          .vector_write_mask = 0xFU,
          .export_data = true,
          .src_reg = {1U, 1U, 0U},
      });
    }
    (void)b.AddCf({.opcode = ucode::ControlFlowOpcode::kExec,
                   .address = tf0,
                   .count = 1U,
                   .serialize = 0x1U});
    (void)b.AddCf({.opcode = ucode::ControlFlowOpcode::kAlloc,
                   .alloc_type = ucode::AllocType::kInterpolators,
                   .alloc_size = 0U});
    (void)b.AddCf({.opcode = ucode::ControlFlowOpcode::kExecEnd, .address = alu, .count = 1U});
    return b.Build();
  };
  const auto ps_1d_ucode = build_textured_ps_dim(ucode::TextureDimension::k1D, false);
  const auto ps_2d_signed_ucode = build_textured_ps_dim(ucode::TextureDimension::k2D, true);

  gpu.OnShaderLoad(ShaderType::kVertex, 0x00130000U, vs_ucode);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00131000U, ps_2d_ucode);

  constexpr std::uint32_t k_vb_phys = 0x00210000U;
  const std::array<VertexPosColor4, 6U> quad = {{
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, -1.0F, 0.5F, 1.0F, 1.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F},
      {-1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F},
  }};
  WriteBeVertices4(memory, k_vb_phys, quad);

  auto& regs = gpu.command_processor()->register_file();
  RbModeControl mc{};
  mc.set_edram_mode(EdramMode::kColorDepth);
  regs.Write(Register::kRbModeControl, mc.raw);
  RbSurfaceInfo si{};
  si.set_surface_pitch(k_w);
  si.set_msaa_samples(MsaaSamples::k1X);
  regs.Write(Register::kRbSurfaceInfo, si.raw);
  RbColorInfo ci{};
  ci.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
  regs.Write(Register::kRbColorInfo, ci.raw);
  regs.Write(Register::kRbClearColor, 0xFF000000U);
  regs.Write(Register::kRbColorMask, 0xFU);
  regs.SetFloat4Constant(256U + 0U, Float4{0.5F, 0.5F, 0.5F, 0.5F});
  regs.SetFloat4Constant(256U + 1U, Float4{0.5F, 0.5F, 0.5F, 0.5F});
  ConfigureVfc(regs, 0U, k_vb_phys, static_cast<std::uint32_t>(quad.size() * 8U), Endian::k8in32);

  DrawCallInfo draw{};
  draw.primitive_type = PrimitiveType::kTriangleList;
  draw.index_source = IndexSource::kAutoIndex;
  draw.index_count = 6U;

  auto make_1d_tfc = [](std::uint32_t base_phys, std::uint32_t width, TextureFormat fmt,
                        Endian endian, std::uint32_t swizzle = 0x688U) -> TextureFetchConstant {
    TextureFetchConstant tfc{};
    tfc.words[0] = 2U | (2U << 10U) | (2U << 13U) | (2U << 16U);
    tfc.words[1] = static_cast<std::uint32_t>(fmt) | (static_cast<std::uint32_t>(endian) << 6U) |
                   ((base_phys >> 12U) << 12U);
    tfc.words[2] = (width - 1U) & 0x00FFFFFFU;
    tfc.words[3] = PackTextureFetchSwizzle(swizzle) | (2U << 23U);
    tfc.words[5] = static_cast<std::uint32_t>(TextureDimension::k1D) << 9U;
    return tfc;
  };
  auto set_tfc_signs = [](TextureFetchConstant& tfc, TextureSign sx, TextureSign sy, TextureSign sz,
                          TextureSign sw) {
    const std::uint32_t packed =
        (static_cast<std::uint32_t>(sx) << 2U) | (static_cast<std::uint32_t>(sy) << 4U) |
        (static_cast<std::uint32_t>(sz) << 6U) | (static_cast<std::uint32_t>(sw) << 8U);
    tfc.words[0] = (tfc.words[0] & ~(0xFFU << 2U)) | packed;
  };

  std::vector<std::uint8_t> rgba;
  const std::size_t mid = (32U * k_w + 32U) * 4U;

  // 1. k_1_REVERSE (0x00, MSB-first 8 texels/byte) & k_1 (0x01, LSB-first) in 2D tiled & 1D linear.
  constexpr std::uint32_t k_1b_2d_phys = 0x00400000U;
  constexpr std::uint32_t k_1b_1d_phys = 0x00404000U;
  std::memset(memory.TranslatePhysical(k_1b_2d_phys), 0, 4096U);
  std::memset(memory.TranslatePhysical(k_1b_1d_phys), 0, 256U);
  constexpr std::uint8_t k_bit_pattern = 0xA6U;  // 0b10100110
  for (std::uint32_t y = 0U; y < 8U; ++y) {
    const std::uint32_t off = TiledOffset2D(0U, y, 32U, 1U);
    memory.TranslatePhysical(k_1b_2d_phys)[off] = k_bit_pattern;
  }
  memory.TranslatePhysical(k_1b_1d_phys)[0] = k_bit_pattern;

  regs.SetTextureFetchConstant(
      1U, MakeTexFetchConst2D(k_1b_2d_phys, 8U, 8U, TextureFormat::k_1_REVERSE, Endian::kNone,
                              /*tiled=*/true));
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  for (std::uint32_t bit_i = 0U; bit_i < 8U; ++bit_i) {
    const std::uint32_t px_x = bit_i * 8U + 4U;
    const std::size_t p = (32U * k_w + px_x) * 4U;
    const bool expected_on = ((k_bit_pattern >> (7U - bit_i)) & 1U) != 0U;
    CHECK((rgba[p + 0U] >= 245U) == expected_on);
  }

  // k_1 (LSB-first) on the same 2D tiled byte verifies exact opposite bit ordering.
  regs.SetTextureFetchConstant(
      1U, MakeTexFetchConst2D(k_1b_2d_phys, 8U, 8U, TextureFormat::k_1, Endian::kNone,
                              /*tiled=*/true));
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  for (std::uint32_t bit_i = 0U; bit_i < 8U; ++bit_i) {
    const std::uint32_t px_x = bit_i * 8U + 4U;
    const std::size_t p = (32U * k_w + px_x) * 4U;
    const bool expected_on = ((k_bit_pattern >> bit_i) & 1U) != 0U;
    CHECK((rgba[p + 0U] >= 245U) == expected_on);
  }

  // 1D k_1_REVERSE + 1D k_4_4_4_4 + 1D k_1_5_5_5 + 1D k_5_6_5 (proves tex_untile_uncompressed_1d!).
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00132000U, ps_1d_ucode);
  regs.SetTextureFetchConstant(
      1U, make_1d_tfc(k_1b_1d_phys, 8U, TextureFormat::k_1_REVERSE, Endian::kNone));
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  for (std::uint32_t bit_i = 0U; bit_i < 8U; ++bit_i) {
    const std::uint32_t px_x = bit_i * 8U + 4U;
    const std::size_t p = (32U * k_w + px_x) * 4U;
    const bool expected_on = ((k_bit_pattern >> (7U - bit_i)) & 1U) != 0U;
    CHECK((rgba[p + 0U] >= 245U) == expected_on);
  }

  constexpr std::uint32_t k_16b_1d_phys = 0x00408000U;
  auto* dst16 = reinterpret_cast<std::uint16_t*>(memory.TranslatePhysical(k_16b_1d_phys));
  // k_4_4_4_4 (A=15, B=15, G=5, R=0 -> 0xFF50) in Endian::k8in16
  for (std::uint32_t x = 0U; x < 16U; ++x) {
    dst16[x] = GpuEndianSwap16(0xFF50U, Endian::k8in16);
  }
  regs.SetTextureFetchConstant(
      1U, make_1d_tfc(k_16b_1d_phys, 16U, TextureFormat::k_4_4_4_4, Endian::k8in16));
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(rgba[mid + 0U] <= 5U);
  CHECK(std::abs(static_cast<int>(rgba[mid + 1U]) - 85) <= 4);
  CHECK(rgba[mid + 2U] >= 250U);
  CHECK(rgba[mid + 3U] >= 250U);

  // k_1_5_5_5 (A=1, B=0, G=31, R=15 -> 0x83EF) in 1D
  constexpr std::uint32_t k_1555_1d_phys = 0x00409000U;
  auto* dst1555 = reinterpret_cast<std::uint16_t*>(memory.TranslatePhysical(k_1555_1d_phys));
  for (std::uint32_t x = 0U; x < 16U; ++x) {
    dst1555[x] = GpuEndianSwap16(0x83EFU, Endian::k8in16);
  }
  regs.SetTextureFetchConstant(
      1U, make_1d_tfc(k_1555_1d_phys, 16U, TextureFormat::k_1_5_5_5, Endian::k8in16));
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(std::abs(static_cast<int>(rgba[mid + 0U]) - 123) <= 4);
  CHECK(rgba[mid + 1U] >= 250U);
  CHECK(rgba[mid + 2U] <= 5U);
  CHECK(rgba[mid + 3U] >= 250U);

  // k_5_6_5 (B=31, G=32, R=0 -> 0xFC00) in 1D
  constexpr std::uint32_t k_565_1d_phys = 0x0040A000U;
  auto* dst565 = reinterpret_cast<std::uint16_t*>(memory.TranslatePhysical(k_565_1d_phys));
  for (std::uint32_t x = 0U; x < 16U; ++x) {
    dst565[x] = GpuEndianSwap16(0xFC00U, Endian::k8in16);
  }
  regs.SetTextureFetchConstant(
      1U, make_1d_tfc(k_565_1d_phys, 16U, TextureFormat::k_5_6_5, Endian::k8in16));
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(rgba[mid + 0U] <= 5U);
  CHECK(std::abs(static_cast<int>(rgba[mid + 1U]) - 130) <= 4);
  CHECK(rgba[mid + 2U] >= 250U);

  // 1a. Live eDRAM resolve to ColorFormat::k_8_B (verifies kFmt8_B extracts blue channel c.b, not
  //     c.r!): fill fullscreen quad with R=0.1, G=0.2, B=0.8, A=1.0 -> resolve k_8_B -> byte ~ 204!
  {
    gpu.OnShaderLoad(ShaderType::kPixel, 0x00134000U, BuildPassThroughPsUcode());
    constexpr std::uint32_t k_vb_blue_phys = 0x0040B000U;
    constexpr std::uint32_t k_res_8b_phys = 0x0040C000U;
    const std::array<VertexPosColor4, 6U> blue_quad = {{
        {-1.0F, -1.0F, 0.5F, 1.0F, 0.1F, 0.2F, 0.8F, 1.0F},
        {1.0F, -1.0F, 0.5F, 1.0F, 0.1F, 0.2F, 0.8F, 1.0F},
        {1.0F, 1.0F, 0.5F, 1.0F, 0.1F, 0.2F, 0.8F, 1.0F},
        {-1.0F, -1.0F, 0.5F, 1.0F, 0.1F, 0.2F, 0.8F, 1.0F},
        {1.0F, 1.0F, 0.5F, 1.0F, 0.1F, 0.2F, 0.8F, 1.0F},
        {-1.0F, 1.0F, 0.5F, 1.0F, 0.1F, 0.2F, 0.8F, 1.0F},
    }};
    WriteBeVertices4(memory, k_vb_blue_phys, blue_quad);
    std::memset(memory.TranslatePhysical(k_res_8b_phys), 0, 4096U);
    ConfigureVfc(regs, 0U, k_vb_blue_phys, static_cast<std::uint32_t>(blue_quad.size() * 8U),
                 Endian::k8in32);
    gpu.OnDraw(draw);

    RbCopyControl cc{};
    cc.set_copy_src_select(0U);
    cc.set_copy_command(CopyCommand::kRaw);
    regs.Write(Register::kRbCopyControl, cc.raw);
    regs.Write(Register::kRbCopyDestBase, k_res_8b_phys);
    RbCopyDestPitch dp{};
    dp.set_copy_dest_pitch(k_w);
    dp.set_copy_dest_height(k_h);
    regs.Write(Register::kRbCopyDestPitch, dp.raw);
    RbCopyDestInfo cdi{};
    cdi.set_copy_dest_endian(Endian::kNone);
    cdi.set_copy_dest_format(ColorFormat::k_8_B);
    cdi.set_copy_dest_array(0U);
    regs.Write(Register::kRbCopyDestInfo, cdi.raw);
    regs.Write(Register::kRbCopyDestPixelOffset, 0U);
    ResolveInfo rinfo{};
    rinfo.copy_control = cc;
    rinfo.copy_dest_base_phys = k_res_8b_phys;
    rinfo.copy_dest_pitch = dp;
    rinfo.copy_dest_info = cdi;
    rinfo.source_color_info = ci;
    rinfo.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
    gpu.OnResolve(rinfo);
    gpu.OnFlushPendingWork();
    const std::uint32_t off_8b = TiledOffset2D(32U, 32U, 64U, 1U);
    const std::uint8_t resolved_b = memory.TranslatePhysical(k_res_8b_phys)[off_8b];
    CHECK(std::abs(static_cast<int>(resolved_b) - 204) <= 5);
    ConfigureVfc(regs, 0U, k_vb_phys, static_cast<std::uint32_t>(quad.size() * 8U), Endian::k8in32);
  }

  // 2. Signed 2D formats via ps_2d_signed_ucode (output = sample * 0.5 + 0.5):
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00133000U, ps_2d_signed_ucode);

  // 2a. k_8_A with sign_w = kSigned (raw int8 -64 = 0xC0 -> ~-0.504 -> swizzle .wwww into RGB so
  //     opaque Swap readback preserves the signed alpha channel ~63!) & k_8_B with sign_z = kSigned
  //     (default swizzle 00r1 -> blue channel ~63).
  constexpr std::uint32_t k_8ab_phys = 0x00410000U;
  std::memset(memory.TranslatePhysical(k_8ab_phys), 0xC0, 4096U);
  TextureFetchConstant tfc_8a =
      MakeTexFetchConst2D(k_8ab_phys, 16U, 16U, TextureFormat::k_8_A, Endian::kNone, false, 0x6DBU);
  set_tfc_signs(tfc_8a, TextureSign::kUnsigned, TextureSign::kUnsigned, TextureSign::kUnsigned,
                TextureSign::kSigned);
  regs.SetTextureFetchConstant(1U, tfc_8a);
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(std::abs(static_cast<int>(rgba[mid + 0U]) - 63) <= 4);

  TextureFetchConstant tfc_8b =
      MakeTexFetchConst2D(k_8ab_phys, 16U, 16U, TextureFormat::k_8_B, Endian::kNone, false);
  set_tfc_signs(tfc_8b, TextureSign::kUnsigned, TextureSign::kUnsigned, TextureSign::kSigned,
                TextureSign::kUnsigned);
  regs.SetTextureFetchConstant(1U, tfc_8b);
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(std::abs(static_cast<int>(rgba[mid + 2U]) - 63) <= 4);

  // 2b. Signed DXN/BC5 (BC5_RGSnorm: R=-64/127 ~ -0.5, G=+64/127 ~ +0.5 -> remapped ~63, ~192)
  //     AND unsigned-biased DXN/BC5 (BC5_RGUnorm + post-sample 2*x-1: R=64/255 -> -0.498,
  //     G=191/255 -> +0.498 -> remapped ~64, ~191).
  constexpr std::uint32_t k_dxn_snorm_phys = 0x00414000U;
  constexpr std::uint32_t k_dxn_bias_phys = 0x00418000U;
  auto write_solid_dxn = [&](std::uint32_t phys, std::uint8_t x0, std::uint8_t y0) {
    auto* base = memory.TranslatePhysical(phys);
    std::memset(base, 0, 8192U);
    // Two BC4 blocks: first 8B = X (endpoint0=endpoint1=x0, indices=0), next 8B = Y (y0).
    // Stored in Endian::k8in16 guest order.
    std::array<std::uint8_t, 16U> blk{};
    const std::uint16_t hx =
        static_cast<std::uint16_t>(x0) | (static_cast<std::uint16_t>(x0) << 8U);
    const std::uint16_t hy =
        static_cast<std::uint16_t>(y0) | (static_cast<std::uint16_t>(y0) << 8U);
    const std::uint16_t sx = GpuEndianSwap16(hx, Endian::k8in16);
    const std::uint16_t sy = GpuEndianSwap16(hy, Endian::k8in16);
    std::memcpy(blk.data() + 0U, &sx, 2U);
    std::memcpy(blk.data() + 8U, &sy, 2U);
    for (std::uint32_t by = 0U; by < 4U; ++by) {
      for (std::uint32_t bx = 0U; bx < 4U; ++bx) {
        const std::uint32_t off = TiledOffset2D(bx, by, 32U, 16U);
        std::memcpy(base + off, blk.data(), 16U);
      }
    }
  };
  write_solid_dxn(k_dxn_snorm_phys, static_cast<std::uint8_t>(static_cast<std::int8_t>(-64)), 64U);
  TextureFetchConstant tfc_dxn_s =
      MakeTexFetchConst2D(k_dxn_snorm_phys, 16U, 16U, TextureFormat::k_DXN, Endian::k8in16, true);
  set_tfc_signs(tfc_dxn_s, TextureSign::kSigned, TextureSign::kSigned, TextureSign::kUnsigned,
                TextureSign::kUnsigned);
  regs.SetTextureFetchConstant(1U, tfc_dxn_s);
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(std::abs(static_cast<int>(rgba[mid + 0U]) - 63) <= 5);
  CHECK(std::abs(static_cast<int>(rgba[mid + 1U]) - 192) <= 5);

  write_solid_dxn(k_dxn_bias_phys, 64U, 191U);
  TextureFetchConstant tfc_dxn_b =
      MakeTexFetchConst2D(k_dxn_bias_phys, 16U, 16U, TextureFormat::k_DXN, Endian::k8in16, true);
  set_tfc_signs(tfc_dxn_b, TextureSign::kUnsignedBiased, TextureSign::kUnsignedBiased,
                TextureSign::kUnsigned, TextureSign::kUnsigned);
  regs.SetTextureFetchConstant(1U, tfc_dxn_b);
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(std::abs(static_cast<int>(rgba[mid + 0U]) - 64) <= 5);
  CHECK(std::abs(static_cast<int>(rgba[mid + 1U]) - 191) <= 5);

  // 2c. Signed k_10_11_11 (X=-1024->-1.0, Y=+512/1023~+0.5, Z=-256/511~-0.5) &
  //     Signed k_11_11_10 (X=-512->-1.0, Y=-512/1023~-0.5, Z=+1023/1023=+1.0).
  constexpr std::uint32_t k_101111_phys = 0x00420000U;
  constexpr std::uint32_t k_111110_phys = 0x00424000U;
  const std::uint32_t word_101111 = (static_cast<std::uint32_t>(-1024) & 0x7FFU) |
                                    ((static_cast<std::uint32_t>(512) & 0x7FFU) << 11U) |
                                    ((static_cast<std::uint32_t>(-256) & 0x3FFU) << 22U);
  const std::uint32_t word_111110 = (static_cast<std::uint32_t>(-512) & 0x3FFU) |
                                    ((static_cast<std::uint32_t>(-512) & 0x7FFU) << 10U) |
                                    ((static_cast<std::uint32_t>(1023) & 0x7FFU) << 21U);
  auto fill_linear_u32_2d = [&](std::uint32_t phys, std::uint32_t w_val) {
    auto* base = memory.TranslatePhysical(phys);
    std::memset(base, 0, 8192U);
    // 256-byte linear row pitch for 16x16 x 4B/texel.
    const std::uint32_t be_w = GpuEndianSwap32(w_val, Endian::k8in32);
    for (std::uint32_t y = 0U; y < 16U; ++y) {
      auto* row = reinterpret_cast<std::uint32_t*>(base + (y * 256U));
      for (std::uint32_t x = 0U; x < 16U; ++x) {
        row[x] = be_w;
      }
    }
  };
  fill_linear_u32_2d(k_101111_phys, word_101111);
  TextureFetchConstant tfc_101111 = MakeTexFetchConst2D(
      k_101111_phys, 16U, 16U, TextureFormat::k_10_11_11, Endian::k8in32, false);
  set_tfc_signs(tfc_101111, TextureSign::kSigned, TextureSign::kSigned, TextureSign::kSigned,
                TextureSign::kUnsigned);
  regs.SetTextureFetchConstant(1U, tfc_101111);
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(rgba[mid + 0U] <= 4U);                                   // -1.0 * 0.5 + 0.5 = 0
  CHECK(std::abs(static_cast<int>(rgba[mid + 1U]) - 191) <= 4);  // +0.5 * 0.5 + 0.5 = 0.75
  CHECK(std::abs(static_cast<int>(rgba[mid + 2U]) - 64) <= 4);   // -0.5 * 0.5 + 0.5 = 0.25

  fill_linear_u32_2d(k_111110_phys, word_111110);
  TextureFetchConstant tfc_111110 = MakeTexFetchConst2D(
      k_111110_phys, 16U, 16U, TextureFormat::k_11_11_10, Endian::k8in32, false);
  set_tfc_signs(tfc_111110, TextureSign::kSigned, TextureSign::kSigned, TextureSign::kSigned,
                TextureSign::kUnsigned);
  regs.SetTextureFetchConstant(1U, tfc_111110);
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(rgba[mid + 0U] <= 4U);                                  // -1.0 -> 0
  CHECK(std::abs(static_cast<int>(rgba[mid + 1U]) - 64) <= 4);  // -0.5 -> 64
  CHECK(rgba[mid + 2U] >= 251U);                                // +1.0 -> 255

  // 3. k_16_16_16_16_EXPAND (IEEE FP16: 0.25, 0.5, 0.75, 1.0) via direct ps_2d_ucode.
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00131000U, ps_2d_ucode);
  constexpr std::uint32_t k_exp16_phys = 0x00428000U;
  auto* exp_base = memory.TranslatePhysical(k_exp16_phys);
  std::memset(exp_base, 0, 8192U);
  // IEEE FP16: 0.25=0x3400, 0.5=0x3800, 0.75=0x3A00, 1.0=0x3C00.
  const std::uint32_t exp_w0 = GpuEndianSwap32(0x38003400U, Endian::k8in16);
  const std::uint32_t exp_w1 = GpuEndianSwap32(0x3C003A00U, Endian::k8in16);
  for (std::uint32_t y = 0U; y < 16U; ++y) {
    auto* row = reinterpret_cast<std::uint32_t*>(exp_base + (y * 256U));
    for (std::uint32_t x = 0U; x < 16U; ++x) {
      row[x * 2U + 0U] = exp_w0;
      row[x * 2U + 1U] = exp_w1;
    }
  }
  regs.SetTextureFetchConstant(
      1U, MakeTexFetchConst2D(k_exp16_phys, 16U, 16U, TextureFormat::k_16_16_16_16_EXPAND,
                              Endian::k8in16, false));
  gpu.OnDraw(draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
  CHECK(std::abs(static_cast<int>(rgba[mid + 0U]) - 64) <= 3);
  CHECK(std::abs(static_cast<int>(rgba[mid + 1U]) - 128) <= 3);
  CHECK(std::abs(static_cast<int>(rgba[mid + 2U]) - 191) <= 3);
  CHECK(rgba[mid + 3U] >= 252U);

  gpu.Shutdown();
}

TEST_CASE("Sprint 11: Live Metal 4.1 32-bit Index Endianness (kNone/k8in16/k8in32/k16in32) & "
          "SetStreamSourceFreq Instancing (RGB32Float base_vertex > 0)",
          "[gpu][metal4][sprint11]") {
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
  cfg.enable_mmio_hooks = false;
  cfg.enable_readback_capture = true;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  auto& regs = gpu.command_processor()->register_file();
  RbModeControl mc{};
  mc.set_edram_mode(EdramMode::kColorDepth);
  regs.Write(Register::kRbModeControl, mc.raw);
  RbSurfaceInfo si{};
  si.set_surface_pitch(k_w);
  si.set_msaa_samples(MsaaSamples::k1X);
  regs.Write(Register::kRbSurfaceInfo, si.raw);
  RbColorInfo ci{};
  ci.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
  regs.Write(Register::kRbColorInfo, ci.raw);
  regs.Write(Register::kRbClearColor, 0xFF000000U);
  regs.Write(Register::kRbColorMask, 0xFU);

  const auto ps_pass = BuildPassThroughPsUcode();
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00141000U, ps_pass);

  // Part 1: 32-bit DMA indexed draws across all 4 Endian modes (kNone/k8in16/k8in32/k16in32).
  gpu.OnShaderLoad(ShaderType::kVertex, 0x00140000U, BuildPosAttr4VsUcode());
  constexpr std::uint32_t k_vb_phys = 0x00500000U;
  const std::array<VertexPosColor4, 4U> verts = {{
      {-1.0F, -1.0F, 0.5F, 1.0F, 0.2F, 0.9F, 0.4F, 1.0F},
      {1.0F, -1.0F, 0.5F, 1.0F, 0.2F, 0.9F, 0.4F, 1.0F},
      {1.0F, 1.0F, 0.5F, 1.0F, 0.2F, 0.9F, 0.4F, 1.0F},
      {-1.0F, 1.0F, 0.5F, 1.0F, 0.2F, 0.9F, 0.4F, 1.0F},
  }};
  WriteBeVertices4(memory, k_vb_phys, verts);
  ConfigureVfc(regs, 0U, k_vb_phys, static_cast<std::uint32_t>(verts.size() * 8U), Endian::k8in32);

  const std::array<std::uint32_t, 6U> quad_idx = {0U, 1U, 2U, 0U, 2U, 3U};
  const std::array<Endian, 4U> endians = {Endian::kNone, Endian::k8in16, Endian::k8in32,
                                          Endian::k16in32};
  std::vector<std::uint8_t> rgba;
  const std::size_t mid = (32U * k_w + 32U) * 4U;

  for (std::uint32_t ei = 0U; ei < 4U; ++ei) {
    const std::uint32_t ib_phys = 0x00510000U + (ei * 0x100U);
    auto* ib_dst = reinterpret_cast<std::uint32_t*>(memory.TranslatePhysical(ib_phys));
    for (std::size_t k = 0U; k < quad_idx.size(); ++k) {
      ib_dst[k] = GpuEndianSwap32(quad_idx[k], endians[ei]);
    }
    DrawCallInfo draw{};
    draw.primitive_type = PrimitiveType::kTriangleList;
    draw.index_source = IndexSource::kDma;
    draw.index_format = IndexFormat::kInt32;
    draw.index_endian = endians[ei];
    draw.index_buffer_phys_addr = ib_phys;
    draw.index_buffer_size_words = 6U;
    draw.index_count = 6U;
    gpu.OnDraw(draw);
    (void)gpu.Swap(0U, k_w, k_h);
    REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));
    CHECK(std::abs(static_cast<int>(rgba[mid + 0U]) - 51) <= 5);
    CHECK(std::abs(static_cast<int>(rgba[mid + 1U]) - 230) <= 5);
    CHECK(std::abs(static_cast<int>(rgba[mid + 2U]) - 102) <= 5);
  }

  // Part 2: SetStreamSourceFreq instancing with base_vertex > 0 on an endian-swapped RGB32Float
  // stream (vf0, stride=3 dwords). Non-indexed draw starts at base_vertex=6 (2 instances x 3
  // verts); VS computes inst = floor(r0.x * c0.x) (values 2, 3) and vert = r0.x - inst * c1.x
  // (values 0, 1, 2 < base_vertex!). Before Sprint 11 uses_computed_index tracking, staging zeroed
  // indices 0..5!
  Phase5UcodeBuilder vs_inst;
  // r1.x = floor(r0.x * c0.x)  (c0 = {1/3 + 1e-4, ...})
  const std::uint32_t a0 = vs_inst.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMul,
      .vector_dest = 1U,
      .vector_write_mask = 0x1U,
      .src_reg = {0U, 0U, 0U},
      .src_is_const = {false, true, false},
  });
  (void)vs_inst.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kFloor,
      .vector_dest = 1U,
      .vector_write_mask = 0x1U,
      .src_reg = {1U, 0U, 0U},
  });
  // r2.x = -r1.x * c1.x + r0.x  (c1 = {3.0, ...} -> vert_idx in {0, 1, 2})
  (void)vs_inst.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMulAdd,
      .vector_dest = 2U,
      .vector_write_mask = 0x1U,
      .src_reg = {1U, 1U, 0U},
      .src_is_const = {false, true, false},
      .src_negate = {true, false, false},
  });
  // vfetch vf0 (RGB32Float, stride=3) at r2.x -> r3.xyz1 (per-vertex local triangle pos)
  const std::uint32_t f0 = vs_inst.AddVFetch(ucode::VertexFetchInstruction{
      .opcode = ucode::FetchOpcode::kVertexFetch,
      .src_reg = 2U,
      .dst_reg = 3U,
      .dst_swiz = 0xA88U,  // .xyz1 (0=x, 1=y, 2=z, 5=one -> 0 | 1<<3 | 2<<6 | 5<<9 = 0xA88)
      .const_index = 0U,
      .const_index_sel = 0U,
      .format = ucode::VertexFormat::k32_32_32Float,
      .is_index_rounded = true,
      .stride = 3U,
      .offset = 0,
  });
  // vfetch vf1 (float4, stride=4) at r1.x -> r4.xyzw (per-instance offset.xy + color.rg)
  (void)vs_inst.AddVFetch(ucode::VertexFetchInstruction{
      .opcode = ucode::FetchOpcode::kVertexFetch,
      .src_reg = 1U,
      .dst_reg = 4U,
      .dst_swiz = 0x688U,
      .const_index = 0U,
      .const_index_sel = 1U,
      .format = ucode::VertexFormat::k32_32_32_32Float,
      .is_index_rounded = true,
      .stride = 4U,
      .offset = 0,
  });
  // r5.xy = r3.xy + r4.xy, r5.zw = (0.5, 1.0) via c2=(0, 0, 0.5, 1.0); oPos = r5; o0 = r4
  const std::uint32_t a3 = vs_inst.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kAdd,
      .vector_dest = 5U,
      .vector_write_mask = 0x3U,
      .src_reg = {3U, 4U, 0U},
  });
  (void)vs_inst.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 5U,
      .vector_write_mask = 0xCU,
      .src_reg = {2U, 2U, 0U},
      .src_is_const = {true, true, false},
  });
  (void)vs_inst.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = static_cast<std::uint8_t>(ucode::export_position),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {5U, 5U, 0U},
  });
  (void)vs_inst.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {4U, 4U, 0U},
  });
  (void)vs_inst.AddCf({.opcode = ucode::ControlFlowOpcode::kExec, .address = a0, .count = 3U});
  (void)vs_inst.AddCf(
      {.opcode = ucode::ControlFlowOpcode::kExec, .address = f0, .count = 2U, .serialize = 0x5U});
  (void)vs_inst.AddCf({.opcode = ucode::ControlFlowOpcode::kAlloc,
                       .alloc_type = ucode::AllocType::kPosition,
                       .alloc_size = 0U});
  (void)vs_inst.AddCf({.opcode = ucode::ControlFlowOpcode::kAlloc,
                       .alloc_type = ucode::AllocType::kInterpolators,
                       .alloc_size = 0U});
  (void)vs_inst.AddCf({.opcode = ucode::ControlFlowOpcode::kExecEnd, .address = a3, .count = 4U});
  const auto vs_inst_ucode = vs_inst.Build();
  gpu.OnShaderLoad(ShaderType::kVertex, 0x00142000U, vs_inst_ucode);

  // Per-vertex stream vf0 (indices 0, 1, 2): triangle spanning [-0.45, +0.45]^2 around origin.
  constexpr std::uint32_t k_inst_vb0 = 0x00520000U;
  const std::array<float, 9U> local_tri = {
      -0.45F, -0.45F, 0.5F, 0.45F, -0.45F, 0.5F, 0.0F, 0.45F, 0.5F,
  };
  auto* vb0_dst = reinterpret_cast<std::uint32_t*>(memory.TranslatePhysical(k_inst_vb0));
  for (std::size_t i = 0U; i < local_tri.size(); ++i) {
    vb0_dst[i] = GpuEndianSwap32(std::bit_cast<std::uint32_t>(local_tri[i]), Endian::k8in32);
  }
  // Per-instance stream vf1 (4 entries; draw uses instances 2 & 3 -> left=-0.5, right=+0.5):
  //   inst 2: offset (-0.5, 0.0), blue=0.9, alpha=1.0
  //   inst 3: offset (+0.5, 0.0), blue=0.2, alpha=1.0
  constexpr std::uint32_t k_inst_vb1 = 0x00521000U;
  const std::array<float, 16U> inst_data = {
      0.0F,  0.0F, 0.0F, 1.0F,  // inst 0 (unused)
      0.0F,  0.0F, 0.0F, 1.0F,  // inst 1 (unused)
      -0.5F, 0.0F, 0.9F, 1.0F,  // inst 2: left half, strong B
      0.5F,  0.0F, 0.2F, 1.0F,  // inst 3: right half, strong R (+0.5)
  };
  auto* vb1_dst = reinterpret_cast<std::uint32_t*>(memory.TranslatePhysical(k_inst_vb1));
  for (std::size_t i = 0U; i < inst_data.size(); ++i) {
    vb1_dst[i] = GpuEndianSwap32(std::bit_cast<std::uint32_t>(inst_data[i]), Endian::k8in32);
  }
  ConfigureVfc(regs, 0U, k_inst_vb0, 9U, Endian::k8in32);
  ConfigureVfc(regs, 1U, k_inst_vb1, 16U, Endian::k8in32);
  regs.SetFloat4Constant(0U, Float4{1.0F / 3.0F + 1e-4F, 0.0F, 0.0F, 0.0F});
  regs.SetFloat4Constant(1U, Float4{3.0F, 0.0F, 0.0F, 0.0F});
  regs.SetFloat4Constant(2U, Float4{0.0F, 0.0F, 0.5F, 1.0F});

  DrawCallInfo inst_draw{};
  inst_draw.primitive_type = PrimitiveType::kTriangleList;
  inst_draw.index_source = IndexSource::kAutoIndex;
  inst_draw.base_vertex = 6;  // starts at instance 2 (verts 6..11 -> local_idx 0,1,2 < 6!)
  inst_draw.index_count = 6U;
  gpu.OnDraw(inst_draw);
  (void)gpu.Swap(0U, k_w, k_h);
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba));

  // Instance 2 center around NDC (-0.5, -0.1) -> pixel (16, 35): B ~ 230!
  const std::size_t px_left = (35U * k_w + 16U) * 4U;
  CHECK(rgba[px_left + 2U] >= 210U);
  // Instance 3 center around NDC (+0.5, -0.1) -> pixel (48, 35): R ~ 128, B ~ 51!
  const std::size_t px_right = (35U * k_w + 48U) * 4U;
  CHECK(std::abs(static_cast<int>(rgba[px_right + 0U]) - 128) <= 8);
  CHECK(std::abs(static_cast<int>(rgba[px_right + 2U]) - 51) <= 8);

  gpu.Shutdown();
}

}  // namespace xello::gpu::metal4
