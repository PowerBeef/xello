// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/cvar.h"
#include "xello/gpu/common/command_processor.h"
#include "xello/gpu/common/edram_math.h"
#include "xello/gpu/common/registers.h"
#include "xello/gpu/common/texture_tiling.h"
#include "xello/gpu/common/xenos.h"
#include "xello/gpu/metal4/edram_manager.h"
#include "xello/gpu/metal4/edram_rov.h"
#include "xello/gpu/metal4/mesh_pipeline.h"
#include "xello/gpu/metal4/metal4_barrier_tracker.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/gpu/metal4/pipeline_cache.h"
#include "xello/gpu/ucode/msl4_emitter.h"
#include "xello/gpu/ucode/ucode.h"
#include "xello/gpu/ucode/ucode_decoder.h"
#include "xello/memory/memory.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <array>
#include <bit>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xello::gpu::metal4 {
namespace {

using Catch::Approx;

struct ScopedEdramModeReset {
  ScopedEdramModeReset() { RegisterEdramModeCVar(); }
  ~ScopedEdramModeReset() {
    (void)xello::base::CVarRegistry::Instance().Set<std::string>(
        "gpu.edram_mode", "auto", xello::base::CVarSource::kRuntimeOverride);
  }
};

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

// Minimal Xenos R500 microcode assembler matching tests/unit/gpu/metal4/metal4_core_test.mm.
class MemExportUcodeBuilder {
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

// Xenos ALU 8-bit source swizzles use additive encoding:
//   channel[i] = (((raw >> 2*i) & 3) + i) & 3
// So identity `.xyzw` is 0x00U and broadcast `.xxxx` is EncodeAluSwizzle({kX,kX,kX,kX}) == 0x6CU.
constexpr std::uint8_t k_swiz_xxxx =
    ucode::EncodeAluSwizzle({ucode::SwizzleChannel::kX, ucode::SwizzleChannel::kX,
                             ucode::SwizzleChannel::kX, ucode::SwizzleChannel::kX});

// Builds a real Xenos Vertex Shader containing `alloc export` (`eA`, `eM0`..`eM3`) that computes
// one transformed 4x4 skinning matrix per vertex (`vid`) and exports all 4 float4 rows directly
// into zero-copy UMA guest RAM via stream 0 (configured in float constant c[10]):
//   r1      = r0.xxxx * c[0]           (elem_base = vid * 4.0)
//   r2..r5  = r0.xxxx * c[5] + c[1..4] (4 transformed float4 matrix rows)
//   eA      = r1 + c[10]               (GPU_MEMEXPORT_STREAM_CONSTANT in c[10])
//   eM0..3  = r2..r5                   (writes 4 consecutive float4 rows -> 64 bytes/matrix)
std::vector<std::uint32_t> BuildSkinningMatrix4x4MemExportVsUcode() {
  MemExportUcodeBuilder b;

  const std::uint32_t alu_start = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMul,
      .vector_dest = 1U,
      .vector_write_mask = 0xFU,
      .src_reg = {0U, 0U, 0U},
      .src_is_const = {false, true, false},
      .src_swiz = {k_swiz_xxxx, 0x00U, 0x00U},
  });
  for (std::uint8_t row = 0U; row < 4U; ++row) {
    (void)b.AddAlu(ucode::AluInstruction{
        .vector_opc = ucode::AluVectorOpcode::kMulAdd,
        .vector_dest = static_cast<std::uint8_t>(2U + row),
        .vector_write_mask = 0xFU,
        .src_reg = {0U, 5U, static_cast<std::uint8_t>(1U + row)},
        .src_is_const = {false, true, true},
        .src_swiz = {k_swiz_xxxx, 0x00U, 0x00U},
    });
  }

  const std::uint32_t mem_start = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kAdd,
      .vector_dest = static_cast<std::uint8_t>(ucode::export_mem_addr),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 10U, 0U},
      .src_is_const = {false, true, false},
      .src_swiz = {0x00U, 0x00U, 0x00U},
  });
  for (std::uint8_t row = 0U; row < 4U; ++row) {
    (void)b.AddAlu(ucode::AluInstruction{
        .vector_opc = ucode::AluVectorOpcode::kMax,
        .vector_dest = static_cast<std::uint8_t>(ucode::export_mem_data_first + row),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {static_cast<std::uint8_t>(2U + row), static_cast<std::uint8_t>(2U + row), 0U},
        .src_swiz = {0x00U, 0x00U, 0x00U},
    });
  }

  const std::uint32_t pos_slot = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = static_cast<std::uint8_t>(ucode::export_position),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
      .src_is_const = {true, true, false},
      .src_swiz = {0x00U, 0x00U, 0x00U},
  });

  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec,
      .address = alu_start,
      .count = 5U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kMemory,
      .alloc_size = 3U,  // eM0..eM3 (4 vectors = 1 full 4x4 matrix)
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec,
      .address = mem_start,
      .count = 5U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kPosition,
      .alloc_size = 0U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExecEnd,
      .address = pos_slot,
      .count = 1U,
  });
  return b.Build();
}

// Builds a simple passthrough VS pulling float4 pos + float4 color from vfetch slot 0.
std::vector<std::uint32_t> BuildSimplePosColorVsUcode() {
  MemExportUcodeBuilder b;
  const std::uint32_t vf_start = b.AddVFetch(ucode::VertexFetchInstruction{
      .opcode = ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 1U,
      .dst_swiz = 0x688U,
      .const_index = 0U,
      .format = ucode::VertexFormat::k32_32_32_32Float,
      .stride = 8U,
      .offset = 0,
  });
  (void)b.AddVFetch(ucode::VertexFetchInstruction{
      .opcode = ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 2U,
      .dst_swiz = 0x688U,
      .const_index = 0U,
      .format = ucode::VertexFormat::k32_32_32_32Float,
      .is_mini_fetch = true,
      .stride = 8U,
      .offset = 4,
  });
  const std::uint32_t pos_slot = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = static_cast<std::uint8_t>(ucode::export_position),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
      .src_swiz = {0x00U, 0x00U, 0x00U},
  });
  const std::uint32_t col_slot = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {2U, 2U, 0U},
      .src_swiz = {0x00U, 0x00U, 0x00U},
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec,
      .address = vf_start,
      .count = 2U,
      .serialize = 0x5U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kPosition,
      .alloc_size = 0U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec,
      .address = pos_slot,
      .count = 1U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kInterpolators,
      .alloc_size = 0U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExecEnd,
      .address = col_slot,
      .count = 1U,
  });
  return b.Build();
}

// Builds a real Xenos Pixel Shader with `alloc export` writing oC0 = r0 and memexporting c[1]
// to stream 0 (configured in PS float constant c[10], index offset c[0].x).
std::vector<std::uint32_t> BuildMemExportPsUcode() {
  MemExportUcodeBuilder b;
  const std::uint32_t col_slot = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 0U, 0U},
      .src_swiz = {0x00U, 0x00U, 0x00U},
  });
  const std::uint32_t mem_start = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kAdd,
      .vector_dest = static_cast<std::uint8_t>(ucode::export_mem_addr),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 10U, 0U},
      .src_is_const = {true, true, false},
      .src_swiz = {0x00U, 0x00U, 0x00U},
  });
  (void)b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = static_cast<std::uint8_t>(ucode::export_mem_data_first),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
      .src_is_const = {true, true, false},
      .src_swiz = {0x00U, 0x00U, 0x00U},
  });

  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kInterpolators,
      .alloc_size = 0U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec,
      .address = col_slot,
      .count = 1U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kMemory,
      .alloc_size = 0U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExecEnd,
      .address = mem_start,
      .count = 2U,
  });
  return b.Build();
}

// Simple passthrough PS exporting oC0 = r0 (used for Tier-B ROV translated shader round-trip).
std::vector<std::uint32_t> BuildPassThroughPsUcode() {
  MemExportUcodeBuilder b;
  const std::uint32_t col_slot = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 0U, 0U},
      .src_swiz = {0x00U, 0x00U, 0x00U},
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kInterpolators,
      .alloc_size = 0U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExecEnd,
      .address = col_slot,
      .count = 1U,
  });
  return b.Build();
}

void WriteFloat4Const(RegisterFile& regs, std::uint32_t base_reg, std::uint32_t slot,
                      const std::array<float, 4U>& val) {
  const std::uint32_t idx = base_reg + slot * 4U;
  for (std::uint32_t c = 0U; c < 4U; ++c) {
    regs.Write(idx + c, std::bit_cast<std::uint32_t>(val[c]));
  }
}

void WriteRaw4Const(RegisterFile& regs, std::uint32_t base_reg, std::uint32_t slot,
                    const std::array<std::uint32_t, 4U>& words) {
  const std::uint32_t idx = base_reg + slot * 4U;
  for (std::uint32_t c = 0U; c < 4U; ++c) {
    regs.Write(idx + c, words[c]);
  }
}

void WriteBeFloat4ToPhysical(xello::memory::Memory& mem, std::uint32_t phys_addr,
                             const std::array<float, 4U>& v) {
  auto* dst = mem.TranslatePhysical(phys_addr);
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    const std::uint32_t swapped =
        GpuEndianSwap32(std::bit_cast<std::uint32_t>(v[i]), Endian::k8in32);
    std::memcpy(dst + (static_cast<std::size_t>(i) * 4U), &swapped, sizeof(swapped));
  }
}

void ConfigureVfc0(RegisterFile& regs, std::uint32_t phys_addr, std::uint32_t size_dwords,
                   Endian endian) {
  const std::uint32_t word0 = (phys_addr & ~0x3U) | 3U;
  const std::uint32_t word1 =
      (static_cast<std::uint32_t>(endian) & 0x3U) | ((size_dwords & 0x00FFFFFFU) << 2U);
  regs.Write(fetch_const_base + 0U, word0);
  regs.Write(fetch_const_base + 1U, word1);
}

}  // namespace

// =============================================================================
// 1. Pure Unit Checks (100% Sandbox-Safe, Always Runs Without GPU!)
// =============================================================================

TEST_CASE("Phase 7 Wave 7B: XelloFetchConstantsLayout 1344 B contract, packing & dirty ranges",
          "[gpu][metal4][phase7][memexport]") {
  STATIC_REQUIRE(sizeof(ucode::XelloFetchConstantsLayout) == 1344U);
  STATIC_REQUIRE(alignof(ucode::XelloFetchConstantsLayout) == 16U);
  STATIC_REQUIRE(offsetof(ucode::XelloFetchConstantsLayout, vertex_fetch) == 0U);
  STATIC_REQUIRE(offsetof(ucode::XelloFetchConstantsLayout, texture_fetch) == 768U);
  STATIC_REQUIRE(offsetof(ucode::XelloFetchConstantsLayout, memexport_streams) == 1280U);
  STATIC_REQUIRE(sizeof(ucode::XelloRovOmParamsLayout) == 128U);
  STATIC_REQUIRE(offsetof(ucode::XelloRovOmParamsLayout, blend_constant) == 112U);

  const ucode::MemExportStreamDesc desc{
      .base_address_bytes = 0x00400000U,
      .max_elements = 32U,
      .format = ucode::MemExportFormat::k_32_32_32_32_FLOAT,
      .endian = ucode::Endian::k8in32,
      .is_signed = false,
      .is_normalized = false,
      .swap_rb = false,
      .element_stride_dwords = 4U,
      .exp_adjust = 0,
  };

  // Canonical packing contract.
  const auto packed = ucode::PackMemExportStreamConstant(desc);
  CHECK(packed[0] == (0x00400000U >> 2U));
  CHECK(packed[1] == 32U);
  CHECK((packed[2] & 0x3FU) ==
        static_cast<std::uint32_t>(ucode::MemExportFormat::k_32_32_32_32_FLOAT));
  CHECK(((packed[2] >> 6U) & 0x3U) == static_cast<std::uint32_t>(Endian::k8in32));
  CHECK(((packed[2] >> 16U) & 0xFFU) == 4U);
  CHECK(packed[3] == 0U);

  // Xenos GPU_MEMEXPORT_STREAM_CONSTANT round-trip through DecodeXenosMemExportStreamConstant.
  const auto gpu_const = PackXenosGpuMemExportConstant(desc);
  CHECK((gpu_const[0] & 0xFF800000U) == 0x4B000000U);
  CHECK((gpu_const[1] >> 30U) == 1U);
  const auto decoded = DecodeXenosMemExportStreamConstant(gpu_const);
  CHECK(decoded == packed);

  // Pre-packed passthrough also decodes identically; empty constant disables writes cleanly.
  CHECK(DecodeXenosMemExportStreamConstant(packed) == packed);
  CHECK(DecodeXenosMemExportStreamConstant({0U, 0U, 0U, 0U}) ==
        std::array<std::uint32_t, 4U>{0U, 0U, 0U, 0U});

  // ComputeMemExportDirtyRange matches exact 32 * 4 * 4 = 512 B written range.
  const ucode::MemExportDirtyRange dirty = ucode::ComputeMemExportDirtyRange(packed, 0U);
  CHECK(dirty.stream_index == 0U);
  CHECK(dirty.physical_base_bytes == 0x00400000U);
  CHECK(dirty.size_bytes == 512U);

  // Negative exp_adjust sign-extension round-trip.
  ucode::MemExportStreamDesc signed_desc = desc;
  signed_desc.is_signed = true;
  signed_desc.is_normalized = true;
  signed_desc.swap_rb = true;
  signed_desc.exp_adjust = -4;
  signed_desc.format = ucode::MemExportFormat::k_16_16_16_16_FLOAT;
  signed_desc.element_stride_dwords = 2U;
  CHECK(DecodeXenosMemExportStreamConstant(PackXenosGpuMemExportConstant(signed_desc)) ==
        ucode::PackMemExportStreamConstant(signed_desc));
}

TEST_CASE("Phase 7 Wave 7B: Metal4GraphicsSystem Tier-A <-> Tier-B, Mesh & memexport wiring",
          "[gpu][metal4][phase7][memexport]") {
  ScopedEdramModeReset mode_guard;

  Metal4GraphicsSystem gpu;
  REQUIRE(gpu.edram_rov_engine() != nullptr);
  REQUIRE(gpu.edram_tier_policy() != nullptr);
  REQUIRE(gpu.mesh_pipeline_manager() != nullptr);

  // RegisterEdramModeCVar() runs on construction and defaults to "auto".
  CHECK(GetConfiguredEdramModeOverride() == EdramModeOverride::kAuto);

  // Verify MeshPipelineManager topology classification is cleanly accessible.
  CHECK(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::kRectangleList));
  CHECK(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::kQuadList));
  CHECK(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::kPointList));
  CHECK(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::kTrianglePatch));
  CHECK(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::kQuadPatch));
  CHECK(MeshPipelineManager::SupportsPrimitiveType(PrimitiveType::kLinePatch));

  // Verify automatic Tier-A -> Tier-B ROV escalation on depth-as-color tile aliasing ->
  // NotifyEdramResolveClear -> automatic de-escalation back to Tier-A Native TBDR!
  EdramPassDesc clean_pass{};
  clean_pass.color_targets[0] = EdramSurfaceDesc{
      .active = true,
      .is_depth = false,
      .cleared_before_load = true,
      .edram_base = 0U,
      .pitch_pixels = 640U,
      .height_pixels = 360U,
      .msaa_samples = MsaaSamples::k1X,
      .color_format = ColorRenderTargetFormat::k_8_8_8_8,
  };
  clean_pass.depth_target = EdramSurfaceDesc{
      .active = true,
      .is_depth = true,
      .cleared_before_load = true,
      .edram_base = 1024U,
      .pitch_pixels = 640U,
      .height_pixels = 360U,
      .msaa_samples = MsaaSamples::k1X,
      .depth_format = DepthRenderTargetFormat::kD24FS8,
  };

  const EdramTierDecision d0 = gpu.BeginEdramPassTier(clean_pass);
  CHECK(d0.selected_tier == EdramTier::kTierA_NativeTBDR);
  CHECK(d0.transition == EdramTierTransition::kNone);

  // Reinterpret Depth tiles [1024..] as Color without clearing -> MUST escalate to Tier-B ROV
  // with kMaterializeTierAToTierB transition barrier!
  EdramPassDesc alias_pass{};
  alias_pass.color_targets[0] = EdramSurfaceDesc{
      .active = true,
      .is_depth = false,
      .cleared_before_load = false,
      .edram_base = 1024U,
      .pitch_pixels = 640U,
      .height_pixels = 360U,
      .msaa_samples = MsaaSamples::k1X,
      .color_format = ColorRenderTargetFormat::k_8_8_8_8,
  };
  const EdramTierDecision d1 = gpu.BeginEdramPassTier(alias_pass);
  CHECK(d1.selected_tier == EdramTier::kTierB_BitExactROV);
  CHECK(d1.transition == EdramTierTransition::kMaterializeTierAToTierB);
  CHECK(HasEscalationReason(d1.escalation_reason, EdramEscalationReason::kColorDepthTileOverlap));

  // Clear aliased tiles -> subsequent clean pass MUST automatically de-escalate back to Tier-A!
  gpu.NotifyEdramResolveClear(alias_pass.color_targets[0]);
  const EdramTierDecision d2 = gpu.BeginEdramPassTier(clean_pass);
  CHECK(d2.selected_tier == EdramTier::kTierA_NativeTBDR);

  const Metal4GraphicsStats stats = gpu.Stats();
  CHECK(stats.tier_a_passes == 2U);
  CHECK(stats.tier_b_passes == 1U);
  CHECK(stats.tier_escalations == 1U);
  CHECK(stats.tier_deescalations == 1U);
  CHECK(stats.edram_rov.tier_transition_barriers >= 1U);

  // Verify the actual Xenos skinning-matrix memexport microcode translates cleanly to MSL 4.1
  // in both standard vertex mode and compute_memexport_mode!
  const auto vs_ucode = BuildSkinningMatrix4x4MemExportVsUcode();
  const ucode::CompiledShader vs_compiled =
      ucode::CompileUcodeToMsl4(vs_ucode, ucode::ShaderType::kVertex);
  REQUIRE(vs_compiled.ok);
  CHECK(vs_compiled.memexport_info.active);
  CHECK(vs_compiled.memexport_info.requires_device_alias_barrier);
  CHECK(vs_compiled.memexport_info.requires_shared_event_signal);
  CHECK(vs_compiled.memexport_info.stream_mask == 0x01U);
  CHECK(vs_compiled.memexport_info.data_register_mask == 0x0FU);
  CHECK(vs_compiled.memexport_info.stream_const_indices[0] == 10);
  CHECK(vs_compiled.msl_source.find("device uint* guest_ram [[buffer(3)]]") != std::string::npos);

  ucode::EmitOptions cs_opts{};
  cs_opts.compute_memexport_mode = true;
  const ucode::CompiledShader cs_compiled =
      ucode::CompileUcodeToMsl4(vs_ucode, ucode::ShaderType::kVertex, cs_opts);
  REQUIRE(cs_compiled.ok);
  CHECK(cs_compiled.is_compute_memexport);
  CHECK(cs_compiled.memexport_info.active);
  CHECK(cs_compiled.msl_source.find("kernel void xenos_cs_memexport_main(") != std::string::npos);
}

// =============================================================================
// 2. Live Metal 4.1 Zero-Copy UMA memexport Round-Trip (VS, Compute, PS, Tess)
// =============================================================================

TEST_CASE("Phase 7 Live Metal 4.1: Zero-copy UMA memexport VS 4x4 skinning, Compute, PS & Tess",
          "[gpu][metal4][phase7][memexport][live]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU unavailable in restricted sandbox.");
  }
  ScopedEdramModeReset mode_guard;

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize({}));

  Metal4GraphicsConfig cfg{};
  cfg.default_width = 64U;
  cfg.default_height = 64U;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_mmio_hooks = false;
  cfg.enable_async_specialization = false;
  cfg.edram_rov_config.enable_cpu_readback = true;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));
  REQUIRE(gpu.edram_rov_engine()->IsInitialized());
  REQUIRE(gpu.mesh_pipeline_manager()->IsInitialized());

  auto& regs = gpu.command_processor()->register_file();

  // --- Subtest 1: Real Xenos Vertex Shader `alloc export` 4x4 Skinning Matrices (Zero Copy!) ---
  {
    constexpr std::uint32_t k_bone_count = 8U;
    constexpr std::uint32_t k_vs_out_phys = 0x00400000U;
    constexpr std::uint32_t k_vs_out_vaddr =
        xello::memory::physical_mirror_64k_base + k_vs_out_phys;

    // Clear target region and clear dirty tracking before GPU scatter-write.
    std::memset(memory.TranslatePhysical(k_vs_out_phys), 0, k_bone_count * 64U);
    memory.dirty_tracker().ResetAllClean();

    const auto vs_ucode = BuildSkinningMatrix4x4MemExportVsUcode();
    gpu.OnShaderLoad(ShaderType::kVertex, 0x00100000U, vs_ucode);

    const std::array<std::array<float, 4U>, 4U> base_mat = {{
        {1.0F, 0.0F, 0.0F, 10.0F},
        {0.0F, 2.0F, 0.0F, 20.0F},
        {0.0F, 0.0F, 3.0F, 30.0F},
        {0.0F, 0.0F, 0.0F, 1.0F},
    }};
    const std::array<float, 4U> delta = {0.5F, -0.25F, 1.25F, 0.0F};

    WriteFloat4Const(regs, vs_const_base, 0U, {4.0F, 4.0F, 4.0F, 4.0F});
    for (std::uint32_t r = 0U; r < 4U; ++r) {
      WriteFloat4Const(regs, vs_const_base, 1U + r, base_mat[r]);
    }
    WriteFloat4Const(regs, vs_const_base, 5U, delta);

    const ucode::MemExportStreamDesc stream0{
        .base_address_bytes = k_vs_out_phys,
        .max_elements = k_bone_count * 4U,
        .format = ucode::MemExportFormat::k_32_32_32_32_FLOAT,
        .endian = ucode::Endian::k8in32,
        .is_signed = false,
        .is_normalized = false,
        .element_stride_dwords = 4U,
    };
    WriteRaw4Const(regs, vs_const_base, 10U, PackXenosGpuMemExportConstant(stream0));

    // Rasterization-disabled render-pass vertex memexport (Xenos EdramMode::kNop).
    RbModeControl mc{};
    mc.set_edram_mode(EdramMode::kNop);
    regs.Write(Register::kRbModeControl, mc.raw);

    DrawCallInfo draw{};
    draw.primitive_type = PrimitiveType::kPointList;
    draw.index_source = IndexSource::kAutoIndex;
    draw.index_count = k_bone_count;
    gpu.OnDraw(draw);

    // Flush + signal MTLSharedEvent for CPU consumption (ZERO staging buffer / blit!).
    const std::uint64_t fence = gpu.FlushMemExportForCpuRead(/*wait_for_gpu=*/true);
    REQUIRE(fence > 0U);
    CHECK(memory.dirty_tracker().HasDirtyPagesInRange(k_vs_out_phys, k_bone_count * 64U));

    // Read exact big-endian transformed 4x4 matrices straight from Memory::Read<uint32_t>()!
    for (std::uint32_t bone = 0U; bone < k_bone_count; ++bone) {
      for (std::uint32_t row = 0U; row < 4U; ++row) {
        for (std::uint32_t col = 0U; col < 4U; ++col) {
          const std::uint32_t byte_off = (bone * 16U + row * 4U + col) * 4U;
          const std::uint32_t word = memory.Read<std::uint32_t>(k_vs_out_vaddr + byte_off);
          const float got = std::bit_cast<float>(word);
          const float expected = base_mat[row][col] + static_cast<float>(bone) * delta[col];
          CHECK(got == Approx(expected).margin(1e-6F));
        }
      }
    }

    // --- Subtest 1B: Same Xenos VS lowered via compute_memexport_mode = true! ---
    constexpr std::uint32_t k_cs_out_phys = 0x00410000U;
    constexpr std::uint32_t k_cs_out_vaddr =
        xello::memory::physical_mirror_64k_base + k_cs_out_phys;
    std::memset(memory.TranslatePhysical(k_cs_out_phys), 0, k_bone_count * 64U);
    ucode::MemExportStreamDesc cs_stream = stream0;
    cs_stream.base_address_bytes = k_cs_out_phys;
    WriteRaw4Const(regs, vs_const_base, 10U, PackXenosGpuMemExportConstant(cs_stream));

    const std::uint64_t vs_hash = ucode::ComputeUcodeHash(vs_ucode, ucode::ShaderType::kVertex);
    REQUIRE(gpu.DispatchComputeMemExport(vs_hash, k_bone_count, /*wait_for_cpu_read=*/true));

    for (std::uint32_t bone = 0U; bone < k_bone_count; ++bone) {
      for (std::uint32_t row = 0U; row < 4U; ++row) {
        for (std::uint32_t col = 0U; col < 4U; ++col) {
          const std::uint32_t byte_off = (bone * 16U + row * 4U + col) * 4U;
          const std::uint32_t word = memory.Read<std::uint32_t>(k_cs_out_vaddr + byte_off);
          const float got = std::bit_cast<float>(word);
          const float expected = base_mat[row][col] + static_cast<float>(bone) * delta[col];
          CHECK(got == Approx(expected).margin(1e-6F));
        }
      }
    }
  }

  // --- Subtest 2: Pixel Shader `memexport` Round-Trip (Big-Endian Zero-Copy UMA) ---
  {
    constexpr std::uint32_t k_ps_vb_phys = 0x00420000U;
    constexpr std::uint32_t k_ps_out_phys = 0x00430000U;
    constexpr std::uint32_t k_ps_out_vaddr =
        xello::memory::physical_mirror_64k_base + k_ps_out_phys;
    std::memset(memory.TranslatePhysical(k_ps_out_phys), 0, 64U);

    // Fullscreen triangle covering the 64x64 RT.
    WriteBeFloat4ToPhysical(memory, k_ps_vb_phys + 0U, {-1.0F, -1.0F, 0.5F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_ps_vb_phys + 16U, {0.25F, 0.5F, 0.75F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_ps_vb_phys + 32U, {3.0F, -1.0F, 0.5F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_ps_vb_phys + 48U, {0.25F, 0.5F, 0.75F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_ps_vb_phys + 64U, {-1.0F, 3.0F, 0.5F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_ps_vb_phys + 80U, {0.25F, 0.5F, 0.75F, 1.0F});
    ConfigureVfc0(regs, k_ps_vb_phys, 24U, Endian::k8in32);

    const auto simple_vs = BuildSimplePosColorVsUcode();
    const auto memexp_ps = BuildMemExportPsUcode();
    gpu.OnShaderLoad(ShaderType::kVertex, 0x00102000U, simple_vs);
    gpu.OnShaderLoad(ShaderType::kPixel, 0x00103000U, memexp_ps);

    const std::array<float, 4U> ps_payload = {3.5F, -7.25F, 11.75F, 42.0F};
    WriteFloat4Const(regs, ps_const_base, 0U, {0.0F, 0.0F, 0.0F, 0.0F});
    WriteFloat4Const(regs, ps_const_base, 1U, ps_payload);
    const ucode::MemExportStreamDesc ps_stream{
        .base_address_bytes = k_ps_out_phys,
        .max_elements = 4U,
        .format = ucode::MemExportFormat::k_32_32_32_32_FLOAT,
        .endian = ucode::Endian::k8in32,
        .element_stride_dwords = 4U,
    };
    WriteRaw4Const(regs, ps_const_base, 10U, PackXenosGpuMemExportConstant(ps_stream));

    RbModeControl mc{};
    mc.set_edram_mode(EdramMode::kColorDepth);
    regs.Write(Register::kRbModeControl, mc.raw);

    DrawCallInfo draw{};
    draw.primitive_type = PrimitiveType::kTriangleList;
    draw.index_source = IndexSource::kAutoIndex;
    draw.index_count = 3U;
    gpu.OnDraw(draw);

    REQUIRE(gpu.FlushMemExportForCpuRead(/*wait_for_gpu=*/true) > 0U);
    for (std::uint32_t c = 0U; c < 4U; ++c) {
      const std::uint32_t word = memory.Read<std::uint32_t>(k_ps_out_vaddr + c * 4U);
      CHECK(std::bit_cast<float>(word) == Approx(ps_payload[c]).margin(1e-6F));
    }
  }

  // --- Subtest 3: Compute Tessellation + `memexport` Round-Trip via Metal4GraphicsSystem::OnDraw
  // ---
  {
    constexpr std::uint32_t k_tess_vb_phys = 0x00440000U;
    constexpr std::uint32_t k_tess_out_phys = 0x00450000U;
    constexpr std::uint32_t k_tess_out_vaddr =
        xello::memory::physical_mirror_64k_base + k_tess_out_phys;
    std::memset(memory.TranslatePhysical(k_tess_out_phys), 0, 1024U);

    // 3 triangle patch control points (stride = 32 B: pos float4 + color float4, big-endian).
    WriteBeFloat4ToPhysical(memory, k_tess_vb_phys + 0U, {-0.5F, -0.5F, 0.25F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_tess_vb_phys + 16U, {1.0F, 0.0F, 0.0F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_tess_vb_phys + 32U, {0.5F, -0.5F, 0.25F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_tess_vb_phys + 48U, {0.0F, 1.0F, 0.0F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_tess_vb_phys + 64U, {0.0F, 0.5F, 0.25F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_tess_vb_phys + 80U, {0.0F, 0.0F, 1.0F, 1.0F});
    ConfigureVfc0(regs, k_tess_vb_phys, 24U, Endian::k8in32);

    regs.Write(Register::kVgtHosCntl, 0U);  // Discrete tessellation
    regs.Write(Register::kVgtHosMinTessLevel, std::bit_cast<std::uint32_t>(1.0F));
    regs.Write(Register::kVgtHosMaxTessLevel, std::bit_cast<std::uint32_t>(2.0F));

    gpu.SetMemExportStreamOverride(
        0U, ucode::MemExportStreamDesc{
                .base_address_bytes = k_tess_out_phys,
                .max_elements = 16U,
                .format = ucode::MemExportFormat::k_32_32_32_32_FLOAT,
                .endian = ucode::Endian::k8in32,
                .element_stride_dwords = 8U,  // 32 B/vertex (position + color)
            });

    RbModeControl mc{};
    mc.set_edram_mode(EdramMode::kNop);
    regs.Write(Register::kRbModeControl, mc.raw);

    DrawCallInfo tess_draw{};
    tess_draw.primitive_type = PrimitiveType::kTrianglePatch;
    tess_draw.index_source = IndexSource::kAutoIndex;
    tess_draw.index_count = 3U;
    gpu.OnDraw(tess_draw);
    gpu.ClearMemExportStreamOverrides();

    REQUIRE(gpu.FlushMemExportForCpuRead(/*wait_for_gpu=*/true) > 0U);

    // Discrete level 2 triangle emits 6 vertices (3 corners + 3 edge midpoints); verify vertex 0
    // matches CP0 (-0.5, -0.5, 0.25, 1.0) in exact big-endian UMA RAM!
    const float v0x = std::bit_cast<float>(memory.Read<std::uint32_t>(k_tess_out_vaddr + 0U));
    const float v0y = std::bit_cast<float>(memory.Read<std::uint32_t>(k_tess_out_vaddr + 4U));
    const float v0z = std::bit_cast<float>(memory.Read<std::uint32_t>(k_tess_out_vaddr + 8U));
    const float v0w = std::bit_cast<float>(memory.Read<std::uint32_t>(k_tess_out_vaddr + 12U));
    CHECK(v0x == Approx(-0.5F).margin(1e-5F));
    CHECK(v0y == Approx(-0.5F).margin(1e-5F));
    CHECK(v0z == Approx(0.25F).margin(1e-5F));
    CHECK(v0w == Approx(1.0F).margin(1e-5F));
  }

  // --- Subtest 4: Translated Xenos Shader Executing in Tier-B ROV Mode via gpu.edram_mode ---
  {
    REQUIRE(xello::base::CVarRegistry::Instance().Set<std::string>(
        "gpu.edram_mode", "tier_b", xello::base::CVarSource::kRuntimeOverride));

    constexpr std::uint32_t k_rov_vb_phys = 0x00460000U;
    WriteBeFloat4ToPhysical(memory, k_rov_vb_phys + 0U, {-1.0F, -1.0F, 0.5F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_rov_vb_phys + 16U, {0.2F, 0.6F, 0.8F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_rov_vb_phys + 32U, {3.0F, -1.0F, 0.5F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_rov_vb_phys + 48U, {0.2F, 0.6F, 0.8F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_rov_vb_phys + 64U, {-1.0F, 3.0F, 0.5F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_rov_vb_phys + 80U, {0.2F, 0.6F, 0.8F, 1.0F});
    ConfigureVfc0(regs, k_rov_vb_phys, 24U, Endian::k8in32);

    gpu.OnShaderLoad(ShaderType::kVertex, 0x00104000U, BuildSimplePosColorVsUcode());
    gpu.OnShaderLoad(ShaderType::kPixel, 0x00105000U, BuildPassThroughPsUcode());

    RbModeControl mc{};
    mc.set_edram_mode(EdramMode::kColorDepth);
    regs.Write(Register::kRbModeControl, mc.raw);
    RbColorInfo ci{};
    ci.set_color_base(0U);
    ci.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
    regs.Write(Register::kRbColorInfo, ci.raw);

    DrawCallInfo rov_draw{};
    rov_draw.primitive_type = PrimitiveType::kTriangleList;
    rov_draw.index_source = IndexSource::kAutoIndex;
    rov_draw.index_count = 3U;
    gpu.OnDraw(rov_draw);
    gpu.OnFlushPendingWork();

    const std::uint32_t sample_off =
        EdramSampleOffsetBytes(0U, 1U, 16U, 8U, 0U, MsaaSamples::k1X, false, false);
    const std::uint32_t got_word = gpu.edram_rov_engine()->ReadRawEdramWord(sample_off);
    CHECK((got_word & 0xFFU) == 51U);
    CHECK(((got_word >> 8U) & 0xFFU) == 153U);
    CHECK(((got_word >> 16U) & 0xFFU) == 204U);
    CHECK(((got_word >> 24U) & 0xFFU) == 255U);
  }

  const Metal4GraphicsStats final_stats = gpu.Stats();
  CHECK(final_stats.memexport_draws >= 4U);
  CHECK(final_stats.memexport_barriers >= 4U);
  CHECK(final_stats.memexport_shared_events >= 3U);
  CHECK(final_stats.tess_draws >= 1U);
  CHECK(final_stats.tier_b_passes >= 1U);
  CHECK(final_stats.pipelines.compiled_rov_psos >= 1U);
  CHECK(final_stats.pipelines.compiled_compute_memexport_psos >= 1U);

  gpu.Shutdown();
}

namespace {

struct ScopedReadbackModeReset {
  ScopedReadbackModeReset() { RegisterReadbackModeCVar(); }
  ~ScopedReadbackModeReset() {
    (void)xello::base::CVarRegistry::Instance().Set<std::string>(
        "gpu.readback_mode", "auto", xello::base::CVarSource::kRuntimeOverride);
  }
};

}  // namespace

// =============================================================================
// Sprint 1 Wave 1A — P0-8: MTLCompileOptions TowardZero + Safe Math + Invariance
// =============================================================================
TEST_CASE("Sprint 1 P0-8: Metal 4.1 Compile Options Enforce TowardZero, Safe Math, and Invariance",
          "[gpu][metal4][p0][p0_8]") {
  const Msl41CompileOptionsSummary opts = InspectMsl41CompileOptions();
  CHECK(opts.is_metal_4_1);
  CHECK(opts.is_math_mode_safe);
  CHECK(opts.is_rounding_toward_zero);
  CHECK(opts.preserve_invariance);

  if (!RequireLiveMetal4Device()) {
    return;
  }

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(nullptr));
  PipelineCache cache;
  REQUIRE(cache.Initialize(&ctx));

  const std::string msl_src = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct P08Out {
  float4 pos [[position, invariant]];
  float4 col;
};

vertex P08Out p08_vs_main(uint vid [[vertex_id]]) {
  P08Out o;
  o.pos = float4(0.0f, 0.0f, 0.5f, 1.0f);
  o.col = float4(static_cast<float>(vid), 1.0f, 0.0f, 1.0f);
  return o;
}
)MSL";

  const Msl4CompileReport report = cache.CompileMsl4Source(msl_src, "p08_vs_main");
  CHECK(report.ok);
  CHECK(report.error_message.empty());

  cache.Shutdown();
  ctx.Shutdown();
}

// =============================================================================
// Sprint 1 Wave 1A — P0-7: Tier-A PA_SU_POLY_OFFSET Depth Bias Parity
// =============================================================================
TEST_CASE("Sprint 1 P0-7: Tier-A PA_SU_POLY_OFFSET Depth Bias Math and Live Metal 4.1 Decal Pass",
          "[gpu][metal4][p0][p0_7]") {
  // --- Pure headless math verification ---
  {
    RegisterFile regs;
    regs.Reset();

    // Default disabled state.
    const TierADepthBiasParams disabled = ComputeTierADepthBias(regs);
    CHECK_FALSE(disabled.enabled);
    CHECK(disabled.depth_bias == 0.0F);
    CHECK(disabled.slope_scale == 0.0F);
    CHECK(disabled.clamp == 0.0F);

    // Front polygon offset enabled with D24S8 (24-bit UNORM -> 2^24 scale, 1/16 slope scale).
    PaSuScModeCntl mode{};
    mode.set_poly_offset_front_enable(true);
    mode.set_cull_mode(CullMode::kBack);
    regs.Write(Register::kPaSuScModeCntl, mode.raw);

    RbDepthInfo d24{};
    d24.set_depth_format(DepthRenderTargetFormat::kD24S8);
    regs.Write(Register::kRbDepthInfo, d24.raw);

    regs.WriteFloat(k_reg_pa_su_poly_offset_front_scale, 32.0F);
    regs.WriteFloat(k_reg_pa_su_poly_offset_front_offset, 2.0F / 16777216.0F);

    const TierADepthBiasParams front_d24 = ComputeTierADepthBias(regs);
    CHECK(front_d24.enabled);
    CHECK(front_d24.slope_scale == Approx(2.0F).margin(1e-6F));
    CHECK(front_d24.depth_bias == Approx(2.0F).margin(1e-5F));
    CHECK(front_d24.clamp == 0.0F);

    // Switch to D24FS8 (20e4 float depth -> 2^23 scale onto Depth32Float_Stencil8 mantissa).
    RbDepthInfo d24f{};
    d24f.set_depth_format(DepthRenderTargetFormat::kD24FS8);
    regs.Write(Register::kRbDepthInfo, d24f.raw);
    regs.WriteFloat(k_reg_pa_su_poly_offset_front_offset, -3.0F / 8388608.0F);

    const TierADepthBiasParams front_20e4 = ComputeTierADepthBias(regs);
    CHECK(front_20e4.enabled);
    CHECK(front_20e4.depth_bias == Approx(-3.0F).margin(1e-5F));
    CHECK(front_20e4.slope_scale == Approx(2.0F).margin(1e-6F));

    // Back-face selection when culling front faces (both front & back enabled).
    mode.set_poly_offset_back_enable(true);
    mode.set_cull_mode(CullMode::kFront);
    regs.Write(Register::kPaSuScModeCntl, mode.raw);
    regs.WriteFloat(k_reg_pa_su_poly_offset_back_scale, -16.0F);
    regs.WriteFloat(k_reg_pa_su_poly_offset_back_offset, 4.0F / 8388608.0F);

    const TierADepthBiasParams back_selected = ComputeTierADepthBias(regs);
    CHECK(back_selected.enabled);
    CHECK(back_selected.slope_scale == Approx(-1.0F).margin(1e-6F));
    CHECK(back_selected.depth_bias == Approx(4.0F).margin(1e-5F));

    // Back-only enabled with CullMode::kNone selects back params.
    mode.set_poly_offset_front_enable(false);
    mode.set_poly_offset_back_enable(true);
    mode.set_cull_mode(CullMode::kNone);
    regs.Write(Register::kPaSuScModeCntl, mode.raw);
    const TierADepthBiasParams back_only = ComputeTierADepthBias(regs);
    CHECK(back_only.enabled);
    CHECK(back_only.slope_scale == Approx(-1.0F).margin(1e-6F));

    // CullMode::kFrontAndBack disables bias cleanly.
    mode.set_cull_mode(CullMode::kFrontAndBack);
    regs.Write(Register::kPaSuScModeCntl, mode.raw);
    CHECK_FALSE(ComputeTierADepthBias(regs).enabled);

    // Non-finite inputs sanitize to 0.0F without NaN propagation.
    mode.set_poly_offset_front_enable(true);
    mode.set_cull_mode(CullMode::kNone);
    regs.Write(Register::kPaSuScModeCntl, mode.raw);
    regs.WriteFloat(k_reg_pa_su_poly_offset_front_scale, std::numeric_limits<float>::quiet_NaN());
    regs.WriteFloat(k_reg_pa_su_poly_offset_front_offset, std::numeric_limits<float>::infinity());
    const TierADepthBiasParams sanitized = ComputeTierADepthBias(regs);
    CHECK(sanitized.enabled);
    CHECK(sanitized.slope_scale == 0.0F);
    CHECK(sanitized.depth_bias == 0.0F);
  }

  // --- Live Metal 4.1 coplanar decal draw verification ---
  if (!RequireLiveMetal4Device()) {
    return;
  }

  ScopedEdramModeReset mode_guard;
  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  Metal4GraphicsConfig cfg{};
  cfg.default_width = 64U;
  cfg.default_height = 64U;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_mmio_hooks = false;
  cfg.enable_readback_capture = true;
  cfg.enable_tier_b_rov = false;  // Keep strictly on Tier-A for P0-7 hardware setDepthBias test.

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  RegisterFile& regs = gpu.command_processor()->register_file();
  gpu.OnShaderLoad(ShaderType::kVertex, 0x00106000U, BuildSimplePosColorVsUcode());
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00107000U, BuildPassThroughPsUcode());

  constexpr std::uint32_t k_base_vb_phys = 0x00480000U;
  constexpr std::uint32_t k_decal_vb_phys = 0x00481000U;

  // Base red triangle at Z = 0.5F.
  WriteBeFloat4ToPhysical(memory, k_base_vb_phys + 0U, {-1.0F, -1.0F, 0.5F, 1.0F});
  WriteBeFloat4ToPhysical(memory, k_base_vb_phys + 16U, {1.0F, 0.0F, 0.0F, 1.0F});
  WriteBeFloat4ToPhysical(memory, k_base_vb_phys + 32U, {3.0F, -1.0F, 0.5F, 1.0F});
  WriteBeFloat4ToPhysical(memory, k_base_vb_phys + 48U, {1.0F, 0.0F, 0.0F, 1.0F});
  WriteBeFloat4ToPhysical(memory, k_base_vb_phys + 64U, {-1.0F, 3.0F, 0.5F, 1.0F});
  WriteBeFloat4ToPhysical(memory, k_base_vb_phys + 80U, {1.0F, 0.0F, 0.0F, 1.0F});

  // Coplanar green decal triangle at exact same Z = 0.5F.
  WriteBeFloat4ToPhysical(memory, k_decal_vb_phys + 0U, {-1.0F, -1.0F, 0.5F, 1.0F});
  WriteBeFloat4ToPhysical(memory, k_decal_vb_phys + 16U, {0.0F, 1.0F, 0.0F, 1.0F});
  WriteBeFloat4ToPhysical(memory, k_decal_vb_phys + 32U, {3.0F, -1.0F, 0.5F, 1.0F});
  WriteBeFloat4ToPhysical(memory, k_decal_vb_phys + 48U, {0.0F, 1.0F, 0.0F, 1.0F});
  WriteBeFloat4ToPhysical(memory, k_decal_vb_phys + 64U, {-1.0F, 3.0F, 0.5F, 1.0F});
  WriteBeFloat4ToPhysical(memory, k_decal_vb_phys + 80U, {0.0F, 1.0F, 0.0F, 1.0F});

  RbModeControl mc{};
  mc.set_edram_mode(EdramMode::kColorDepth);
  regs.Write(Register::kRbModeControl, mc.raw);

  RbColorInfo ci{};
  ci.set_color_base(0U);
  ci.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
  regs.Write(Register::kRbColorInfo, ci.raw);

  RbDepthInfo di{};
  di.set_depth_base(1024U);
  di.set_depth_format(DepthRenderTargetFormat::kD24FS8);
  regs.Write(Register::kRbDepthInfo, di.raw);

  // Draw 1: Base red surface at Z = 0.5 with standard Z-test (kLessEqual) and bias disabled.
  RbDepthControl dc{};
  dc.set_z_enable(true);
  dc.set_z_write_enable(true);
  dc.set_z_func(CompareFunction::kLessEqual);
  regs.Write(Register::kRbDepthControl, dc.raw);
  ConfigureVfc0(regs, k_base_vb_phys, 24U, Endian::k8in32);

  DrawCallInfo draw{};
  draw.primitive_type = PrimitiveType::kTriangleList;
  draw.index_source = IndexSource::kAutoIndex;
  draw.index_count = 3U;
  gpu.OnDraw(draw);

  // Draw 2: Coplanar green decal at exact Z = 0.5 with STRICT kLess Z-test + negative depth bias.
  // Without setDepthBias, Z = 0.5 < 0.5 would FAIL and pixels would remain red!
  dc.set_z_func(CompareFunction::kLess);
  dc.set_z_write_enable(false);
  regs.Write(Register::kRbDepthControl, dc.raw);

  PaSuScModeCntl decal_mode{};
  decal_mode.set_poly_offset_front_enable(true);
  decal_mode.set_cull_mode(CullMode::kNone);
  regs.Write(Register::kPaSuScModeCntl, decal_mode.raw);
  regs.WriteFloat(k_reg_pa_su_poly_offset_front_scale, 0.0F);
  regs.WriteFloat(k_reg_pa_su_poly_offset_front_offset, -16.0F / 8388608.0F);
  ConfigureVfc0(regs, k_decal_vb_phys, 24U, Endian::k8in32);
  gpu.OnDraw(draw);

  gpu.OnSwap(0U, 64U, 64U);

  std::vector<std::uint8_t> rgba;
  std::uint32_t out_w = 0U;
  std::uint32_t out_h = 0U;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba, &out_w, &out_h));
  REQUIRE(out_w == 64U);
  REQUIRE(out_h == 64U);
  const std::size_t center_off = (32U * 64U + 32U) * 4U;
  CHECK(rgba[center_off + 0U] <= 5U);
  CHECK(rgba[center_off + 1U] >= 250U);
  CHECK(rgba[center_off + 2U] <= 5U);
  CHECK(gpu.Stats().edram.depth_bias_applications >= 2U);

  gpu.Shutdown();
}

// =============================================================================
// Sprint 1 Wave 1A — P0-6: 3-Mode Zero-Copy UMA gpu.readback_mode
// =============================================================================
TEST_CASE("Sprint 1 P0-6: Zero-Copy UMA gpu.readback_mode (none / fast / full / auto)",
          "[gpu][metal4][p0][p0_6]") {
  ScopedReadbackModeReset rb_guard;

  // --- CVar parsing & TitleID auto-selection ---
  CHECK(GetConfiguredReadbackMode() == ReadbackMode::kAuto);
  CHECK(ParseReadbackMode("none") == ReadbackMode::kNone);
  CHECK(ParseReadbackMode(" NONE ") == ReadbackMode::kNone);
  CHECK(ParseReadbackMode("off") == ReadbackMode::kNone);
  CHECK(ParseReadbackMode("fast") == ReadbackMode::kFast);
  CHECK(ParseReadbackMode("async") == ReadbackMode::kFast);
  CHECK(ParseReadbackMode("full") == ReadbackMode::kFull);
  CHECK(ParseReadbackMode("exact") == ReadbackMode::kFull);
  CHECK(ParseReadbackMode("sync") == ReadbackMode::kFull);
  CHECK(ParseReadbackMode("auto") == ReadbackMode::kAuto);
  CHECK(ParseReadbackMode("unknown_val") == ReadbackMode::kAuto);
  CHECK(ReadbackModeName(ReadbackMode::kAuto) == "auto");
  CHECK(ReadbackModeName(ReadbackMode::kNone) == "none");
  CHECK(ReadbackModeName(ReadbackMode::kFast) == "fast");
  CHECK(ReadbackModeName(ReadbackMode::kFull) == "full");

  // Title-agnostic hardware-behavioral auto-resolution: kAuto always resolves to kFast baseline
  // regardless of TitleID (small <= 512x320 color resolves retire synchronously in OnResolve).
  CHECK(ResolveEffectiveReadbackMode(ReadbackMode::kAuto, 0x4D530910U) == ReadbackMode::kFast);
  CHECK(ResolveEffectiveReadbackMode(ReadbackMode::kAuto, 0x434307D4U) == ReadbackMode::kFast);
  CHECK(ResolveEffectiveReadbackMode(ReadbackMode::kAuto, 0x4D530919U) == ReadbackMode::kFast);
  CHECK(ResolveEffectiveReadbackMode(ReadbackMode::kAuto, 0x584107D1U) == ReadbackMode::kFast);
  CHECK(ResolveEffectiveReadbackMode(ReadbackMode::kAuto, 0x00000000U) == ReadbackMode::kFast);
  CHECK(ResolveEffectiveReadbackMode(ReadbackMode::kNone, 0x4D530910U) == ReadbackMode::kNone);
  CHECK(ResolveEffectiveReadbackMode(ReadbackMode::kFast, 0x4D530910U) == ReadbackMode::kFast);
  CHECK(ResolveEffectiveReadbackMode(ReadbackMode::kFull, 0x00000000U) == ReadbackMode::kFull);

  REQUIRE(xello::base::CVarRegistry::Instance().Set<std::string>(
      "gpu.readback_mode", "full", xello::base::CVarSource::kRuntimeOverride));
  CHECK(GetConfiguredReadbackMode() == ReadbackMode::kFull);
  REQUIRE(xello::base::CVarRegistry::Instance().Set<std::string>(
      "gpu.readback_mode", "auto", xello::base::CVarSource::kRuntimeOverride));

  if (!RequireLiveMetal4Device()) {
    return;
  }

  ScopedEdramModeReset mode_guard;
  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  constexpr std::uint32_t k_w = 64U;
  constexpr std::uint32_t k_h = 64U;
  constexpr std::uint32_t k_vb_phys = 0x00490000U;
  constexpr std::uint32_t k_resolve_phys = 0x00500000U;

  // Solid blue-cyan fullscreen triangle: RGBA = (0, 64, 255, 255).
  WriteBeFloat4ToPhysical(memory, k_vb_phys + 0U, {-1.0F, -1.0F, 0.5F, 1.0F});
  WriteBeFloat4ToPhysical(memory, k_vb_phys + 16U, {0.0F, 64.0F / 255.0F, 1.0F, 1.0F});
  WriteBeFloat4ToPhysical(memory, k_vb_phys + 32U, {3.0F, -1.0F, 0.5F, 1.0F});
  WriteBeFloat4ToPhysical(memory, k_vb_phys + 48U, {0.0F, 64.0F / 255.0F, 1.0F, 1.0F});
  WriteBeFloat4ToPhysical(memory, k_vb_phys + 64U, {-1.0F, 3.0F, 0.5F, 1.0F});
  WriteBeFloat4ToPhysical(memory, k_vb_phys + 80U, {0.0F, 64.0F / 255.0F, 1.0F, 1.0F});

  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_mmio_hooks = false;
  cfg.enable_readback_capture = true;
  cfg.enable_tier_b_rov = true;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  RegisterFile& regs = gpu.command_processor()->register_file();
  gpu.OnShaderLoad(ShaderType::kVertex, 0x00108000U, BuildSimplePosColorVsUcode());
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00109000U, BuildPassThroughPsUcode());
  ConfigureVfc0(regs, k_vb_phys, 24U, Endian::k8in32);

  RbModeControl mc{};
  mc.set_edram_mode(EdramMode::kColorDepth);
  regs.Write(Register::kRbModeControl, mc.raw);

  RbColorInfo ci{};
  ci.set_color_base(0U);
  ci.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
  regs.Write(Register::kRbColorInfo, ci.raw);

  auto make_resolve = [&]() {
    ResolveInfo r{};
    r.copy_control.set_copy_src_select(0U);
    r.copy_control.set_copy_command(CopyCommand::kRaw);
    r.copy_dest_base_phys = k_resolve_phys;
    r.copy_dest_pitch.set_copy_dest_pitch(k_w);
    r.copy_dest_pitch.set_copy_dest_height(k_h);
    r.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
    r.copy_dest_info.set_copy_dest_endian(Endian::kNone);
    r.copy_dest_info.set_copy_dest_array(0U);
    r.surface_info.set_surface_pitch(k_w);
    r.surface_info.set_msaa_samples(MsaaSamples::k1X);
    r.source_color_info = ci;
    r.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
    return r;
  };

  auto fill_sentinel = [&](std::uint32_t sentinel) {
    auto* dst = reinterpret_cast<std::uint32_t*>(memory.TranslatePhysical(k_resolve_phys));
    for (std::uint32_t i = 0U; i < k_w * k_h; ++i) {
      dst[i] = sentinel;
    }
  };

  auto read_pixel_center = [&]() {
    const auto* dst = memory.TranslatePhysical(k_resolve_phys);
    std::uint32_t word = 0U;
    std::memcpy(&word, dst + static_cast<std::size_t>(TiledOffset2D(32U, 32U, k_w, 4U)),
                sizeof(word));
    return word;
  };

  DrawCallInfo draw{};
  draw.primitive_type = PrimitiveType::kTriangleList;
  draw.index_source = IndexSource::kAutoIndex;
  draw.index_count = 3U;

  // --- Mode 1: kNone skips guest RAM resolve write ---
  gpu.SetReadbackMode(ReadbackMode::kNone);
  CHECK(gpu.GetEffectiveReadbackMode() == ReadbackMode::kNone);
  fill_sentinel(0xDEADBEEFU);
  gpu.OnDraw(draw);
  gpu.OnResolve(make_resolve());
  gpu.OnFlushPendingWork();
  CHECK(read_pixel_center() == 0xDEADBEEFU);
  CHECK(gpu.Stats().readback_skipped_resolves == 1U);

  // --- Mode 2: kFull awaits MTLSharedEvent immediately (zero extra flush needed!) ---
  gpu.SetReadbackMode(ReadbackMode::kFull);
  CHECK(gpu.GetEffectiveReadbackMode() == ReadbackMode::kFull);
  fill_sentinel(0xCAFEBABEU);
  gpu.OnDraw(draw);
  gpu.OnResolve(make_resolve());
  // Immediately observe GPU-resolved pixels in zero-copy shared guestRAMBuffer without flushing!
  const std::uint32_t full_px = read_pixel_center();
  CHECK((full_px & 0xFFU) <= 2U);
  CHECK(((full_px >> 8U) & 0xFFU) >= 62U);
  CHECK(((full_px >> 8U) & 0xFFU) <= 66U);
  CHECK(((full_px >> 16U) & 0xFFU) >= 253U);
  CHECK(((full_px >> 24U) & 0xFFU) == 255U);
  CHECK(gpu.Stats().readback_full_resolves == 1U);

  // --- Mode 3: kFast resolves zero-copy asynchronously with ZERO CPU stall ---
  gpu.SetReadbackMode(ReadbackMode::kFast);
  CHECK(gpu.GetEffectiveReadbackMode() == ReadbackMode::kFast);
  fill_sentinel(0x11223344U);
  gpu.OnDraw(draw);
  gpu.OnResolve(make_resolve());
  // Frame remains active (not force-flushed/stalled) on kFast!
  CHECK(gpu.context()->IsFrameActive());
  CHECK(gpu.Stats().readback_fast_resolves == 1U);
  // Once frame commits & retires, guest RAM holds exact resolved pixels.
  gpu.OnFlushPendingWork();
  const std::uint32_t fast_px = read_pixel_center();
  CHECK((fast_px & 0xFFU) <= 2U);
  CHECK(((fast_px >> 8U) & 0xFFU) >= 62U);
  CHECK(((fast_px >> 8U) & 0xFFU) <= 66U);
  CHECK(((fast_px >> 16U) & 0xFFU) >= 253U);
  CHECK(((fast_px >> 24U) & 0xFFU) == 255U);
  CHECK(gpu.Stats().effective_readback_mode == ReadbackMode::kFast);

  // --- Mode 4: kAuto immediately retires small non-depth color resolves (<= 512x320) for ANY
  //     title (100% title-agnostic hardware-behavioral UMA sync; zero TitleID special cases!) ---
  gpu.SetActiveTitleId(0x584107D1U);
  gpu.SetReadbackMode(ReadbackMode::kAuto);
  CHECK(gpu.GetEffectiveReadbackMode() == ReadbackMode::kFast);
  fill_sentinel(0x55667788U);
  gpu.OnDraw(draw);
  gpu.OnResolve(make_resolve());
  const std::uint32_t auto_px = read_pixel_center();
  CHECK((auto_px & 0xFFU) <= 2U);
  CHECK(((auto_px >> 8U) & 0xFFU) >= 62U);
  CHECK(((auto_px >> 8U) & 0xFFU) <= 66U);
  CHECK(((auto_px >> 16U) & 0xFFU) >= 253U);
  CHECK(((auto_px >> 24U) & 0xFFU) == 255U);
  CHECK(gpu.Stats().readback_full_resolves == 2U);

  gpu.Shutdown();
}

// =============================================================================
// Sprint 1 Wave 1A — P0-3: Live Tier-B ROV Escalation Dispatch & Sync
// =============================================================================
TEST_CASE("Sprint 1 P0-3: Live Tier-B ROV Escalation, Materialization, Depth Swap & De-Escalation",
          "[gpu][metal4][p0][p0_3]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  ScopedEdramModeReset mode_guard;
  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  constexpr std::uint32_t k_w =
      80U;  // Exactly 1 eDRAM tile wide (80x16) for clean column-swap check
  constexpr std::uint32_t k_h = 32U;

  Metal4GraphicsConfig cfg{};
  cfg.default_width = k_w;
  cfg.default_height = k_h;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_mmio_hooks = false;
  cfg.enable_readback_capture = true;
  cfg.enable_tier_b_rov = true;
  cfg.edram_rov_config.enable_cpu_readback = true;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));
  REQUIRE(gpu.edram_manager()->rov_engine() == gpu.edram_rov_engine());

  // --- Subtest A: Live Tier-A -> Tier-B Materialization (Color + Swapped Depth) & De-Escalation
  // ---
  {
    REQUIRE(gpu.context()->BeginFrame());
    gpu.barrier_tracker()->BeginCommandBuffer();

    // Pass 1 (Tier-A Native TBDR): clear color tile 0 to (51, 153, 204, 255) and depth tile 64 to
    // D24S8 depth=0.25F, stencil=0x5AU.
    EdramRenderPassRequest pass1_req{};
    pass1_req.width = k_w;
    pass1_req.height = k_h;
    pass1_req.msaa_samples = MsaaSamples::k1X;
    pass1_req.transient_color = false;
    pass1_req.transient_depth = false;
    pass1_req.enable_depth_stencil = true;
    pass1_req.clear_color[0] = true;
    pass1_req.clear_color_values[0] = {51.0F / 255.0F, 153.0F / 255.0F, 204.0F / 255.0F, 1.0F};
    pass1_req.clear_depth = true;
    pass1_req.clear_depth_value = 0.25F;
    pass1_req.clear_stencil = true;
    pass1_req.clear_stencil_value = 0x5AU;
    pass1_req.pass_desc.color_targets[0] = EdramSurfaceDesc{
        .active = true,
        .is_depth = false,
        .cleared_before_load = true,
        .edram_base = 0U,
        .pitch_pixels = k_w,
        .height_pixels = k_h,
        .msaa_samples = MsaaSamples::k1X,
        .color_format = ColorRenderTargetFormat::k_8_8_8_8,
    };
    pass1_req.pass_desc.depth_target = EdramSurfaceDesc{
        .active = true,
        .is_depth = true,
        .cleared_before_load = true,
        .edram_base = 64U,
        .pitch_pixels = k_w,
        .height_pixels = k_h,
        .msaa_samples = MsaaSamples::k1X,
        .depth_format = DepthRenderTargetFormat::kD24S8,
    };

    EdramActivePassInfo pass1_info{};
    REQUIRE(gpu.edram_manager()->PrepareRenderPass(pass1_req, &pass1_info));
    CHECK(pass1_info.executed_tier == EdramTier::kTierA_NativeTBDR);

    // Execute Pass 1 render encoder so the clear actually lands in Tier-A textures.
    // (End it immediately before Pass 2 escalation.)
    gpu.OnFlushPendingWork();

    // Actually render a Tier-A draw via OnDraw so Pass 1 executes cleanly on the GPU, then alias!
    gpu.NotifyEdramFullClear();
    RegisterFile& regs = gpu.command_processor()->register_file();
    gpu.OnShaderLoad(ShaderType::kVertex, 0x0010A000U, BuildSimplePosColorVsUcode());
    gpu.OnShaderLoad(ShaderType::kPixel, 0x0010B000U, BuildPassThroughPsUcode());

    constexpr std::uint32_t k_p03_vb_phys = 0x004A0000U;
    WriteBeFloat4ToPhysical(memory, k_p03_vb_phys + 0U, {-1.0F, -1.0F, 0.25F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_p03_vb_phys + 16U,
                            {51.0F / 255.0F, 153.0F / 255.0F, 204.0F / 255.0F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_p03_vb_phys + 32U, {3.0F, -1.0F, 0.25F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_p03_vb_phys + 48U,
                            {51.0F / 255.0F, 153.0F / 255.0F, 204.0F / 255.0F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_p03_vb_phys + 64U, {-1.0F, 3.0F, 0.25F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_p03_vb_phys + 80U,
                            {51.0F / 255.0F, 153.0F / 255.0F, 204.0F / 255.0F, 1.0F});
    ConfigureVfc0(regs, k_p03_vb_phys, 24U, Endian::k8in32);

    RbModeControl mc{};
    mc.set_edram_mode(EdramMode::kColorDepth);
    regs.Write(Register::kRbModeControl, mc.raw);

    RbColorInfo ci{};
    ci.set_color_base(0U);
    ci.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
    regs.Write(Register::kRbColorInfo, ci.raw);

    RbDepthInfo di{};
    di.set_depth_base(64U);
    di.set_depth_format(DepthRenderTargetFormat::kD24S8);
    regs.Write(Register::kRbDepthInfo, di.raw);

    RbDepthControl dc{};
    dc.set_z_enable(true);
    dc.set_z_write_enable(true);
    dc.set_z_func(CompareFunction::kAlways);
    regs.Write(Register::kRbDepthControl, dc.raw);

    RbDepthClearValue dcv{};
    dcv.set_depth_clear(0xFFFFFFU);
    dcv.set_stencil_clear(0x5AU);
    regs.Write(Register::kRbDepthClearValue, dcv.raw);

    DrawCallInfo draw{};
    draw.primitive_type = PrimitiveType::kTriangleList;
    draw.index_source = IndexSource::kAutoIndex;
    draw.index_count = 3U;
    gpu.OnDraw(draw);

    // Mid-frame live aliasing: bind color at depth's tile 64 and depth at color's tile 0!
    // Under gpu.edram_mode="auto", Metal4GraphicsSystem closes Tier-A, escalates LIVE to Tier-B
    // ROV, materializes Tier-A color & depth into the 10 MiB raw eDRAM buffer with explicit
    // MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias barriers, and executes the
    // ROV shader!
    RbColorInfo alias_ci{};
    alias_ci.set_color_base(64U);
    alias_ci.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
    regs.Write(Register::kRbColorInfo, alias_ci.raw);

    RbDepthInfo alias_di{};
    alias_di.set_depth_base(0U);
    alias_di.set_depth_format(DepthRenderTargetFormat::kD24S8);
    regs.Write(Register::kRbDepthInfo, alias_di.raw);

    // Disable depth write on Pass 2 so we can inspect the materialized Tier-A color bytes at tile 0
    // AND verify the Tier-B ROV write at tile 64!
    dc.set_z_enable(false);
    dc.set_z_write_enable(false);
    regs.Write(Register::kRbDepthControl, dc.raw);

    // Restrict Pass 2 ROV green write to columns [0..39] (x < 40) so column 50 (hardware-swapped
    // depth for pixel (10, 4) from Pass 1!) remains untouched for exact column-swap verification!
    PaScScissorCoord sc_tl{};
    sc_tl.set_x(0U);
    sc_tl.set_y(0U);
    PaScScissorCoord sc_br{};
    sc_br.set_x(40U);
    sc_br.set_y(k_h);
    regs.Write(Register::kPaScWindowScissorTl, sc_tl.raw);
    regs.Write(Register::kPaScWindowScissorBr, sc_br.raw);

    // Draw a solid green quad into aliased color tile 64 via Tier-B ROV.
    constexpr std::uint32_t k_p03_vb2_phys = 0x004A1000U;
    WriteBeFloat4ToPhysical(memory, k_p03_vb2_phys + 0U, {-1.0F, -1.0F, 0.5F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_p03_vb2_phys + 16U, {0.0F, 1.0F, 0.0F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_p03_vb2_phys + 32U, {3.0F, -1.0F, 0.5F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_p03_vb2_phys + 48U, {0.0F, 1.0F, 0.0F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_p03_vb2_phys + 64U, {-1.0F, 3.0F, 0.5F, 1.0F});
    WriteBeFloat4ToPhysical(memory, k_p03_vb2_phys + 80U, {0.0F, 1.0F, 0.0F, 1.0F});
    ConfigureVfc0(regs, k_p03_vb2_phys, 24U, Endian::k8in32);
    gpu.OnDraw(draw);
    gpu.OnFlushPendingWork();

    const Metal4GraphicsStats escalated_stats = gpu.Stats();
    CHECK(escalated_stats.tier_a_passes >= 1U);
    CHECK(escalated_stats.tier_b_passes >= 1U);
    CHECK(escalated_stats.tier_escalations >= 1U);
    CHECK(escalated_stats.edram.tier_b_passes >= 1U);
    CHECK(escalated_stats.edram.tier_escalations >= 1U);
    CHECK(escalated_stats.edram.tier_a_to_b_materializations >= 1U);
    CHECK(escalated_stats.edram.tier_transition_barriers >= 1U);

    // Verify Pass 1's Tier-A color pixel (10, 4) at tile 0 materialized bit-identically into the
    // 10 MiB raw eDRAM buffer!
    const std::uint32_t tile0_color_off =
        EdramSampleOffsetBytes(0U, 1U, 10U, 4U, 0U, MsaaSamples::k1X, false, false);
    const std::uint32_t mat_color = gpu.edram_rov_engine()->ReadRawEdramWord(tile0_color_off);
    CHECK((mat_color & 0xFFU) == 51U);
    CHECK(((mat_color >> 8U) & 0xFFU) == 153U);
    CHECK(((mat_color >> 16U) & 0xFFU) == 204U);
    CHECK(((mat_color >> 24U) & 0xFFU) == 255U);

    // Verify Pass 1's Tier-A depth pixel (10, 4) at tile 64 materialized into 10 MiB raw eDRAM at
    // the hardware-swapped depth column (10 + 40 = 50) with D24S8 depth ~= 0.25F and stencil 0x5A!
    const std::uint32_t tile64_depth_off =
        EdramSampleOffsetBytes(64U, 1U, 10U, 4U, 0U, MsaaSamples::k1X, false, /*is_depth=*/true);
    const std::uint32_t mat_depth = gpu.edram_rov_engine()->ReadRawEdramWord(tile64_depth_off);
    const float got_z = static_cast<float>(mat_depth >> 8U) / 16777215.0F;
    const std::uint8_t got_stencil = static_cast<std::uint8_t>(mat_depth & 0xFFU);
    CHECK(got_z == Approx(0.25F).margin(1e-4F));
    CHECK(got_stencil == 0x5AU);

    // Verify Pass 2's live Tier-B ROV draw wrote green (0, 255, 0, 255) into aliased tile 64!
    const std::uint32_t tile64_color_off =
        EdramSampleOffsetBytes(64U, 1U, 10U, 4U, 0U, MsaaSamples::k1X, false, false);
    const std::uint32_t rov_green = gpu.edram_rov_engine()->ReadRawEdramWord(tile64_color_off);
    CHECK((rov_green & 0xFFU) == 0U);
    CHECK(((rov_green >> 8U) & 0xFFU) == 255U);
    CHECK(((rov_green >> 16U) & 0xFFU) == 0U);
    CHECK(((rov_green >> 24U) & 0xFFU) == 255U);

    // --- Subtest B: Full Clear De-Escalation back to Tier-A Native TBDR ---
    gpu.NotifyEdramFullClear();
    ci.set_color_base(0U);
    regs.Write(Register::kRbColorInfo, ci.raw);
    di.set_depth_base(64U);
    regs.Write(Register::kRbDepthInfo, di.raw);
    gpu.OnDraw(draw);
    gpu.OnFlushPendingWork();

    const Metal4GraphicsStats deesc_stats = gpu.Stats();
    CHECK(deesc_stats.tier_deescalations >= 1U);
    CHECK(deesc_stats.edram.tier_deescalations >= 1U);
  }

  gpu.Shutdown();
}

}  // namespace xello::gpu::metal4
