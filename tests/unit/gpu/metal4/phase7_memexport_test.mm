// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/base/cvar.h"
#include "xmetal/gpu/common/command_processor.h"
#include "xmetal/gpu/common/edram_math.h"
#include "xmetal/gpu/common/registers.h"
#include "xmetal/gpu/common/xenos.h"
#include "xmetal/gpu/metal4/edram_rov.h"
#include "xmetal/gpu/metal4/mesh_pipeline.h"
#include "xmetal/gpu/metal4/metal4_barrier_tracker.h"
#include "xmetal/gpu/metal4/metal4_context.h"
#include "xmetal/gpu/metal4/metal4_graphics_system.h"
#include "xmetal/gpu/metal4/pipeline_cache.h"
#include "xmetal/gpu/ucode/msl4_emitter.h"
#include "xmetal/gpu/ucode/ucode.h"
#include "xmetal/gpu/ucode/ucode_decoder.h"
#include "xmetal/memory/memory.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <array>
#include <bit>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xmetal::gpu::metal4 {
namespace {

using Catch::Approx;

struct ScopedEdramModeReset {
  ScopedEdramModeReset() { RegisterEdramModeCVar(); }
  ~ScopedEdramModeReset() {
    (void)xmetal::base::CVarRegistry::Instance().Set<std::string>(
        "gpu.edram_mode", "auto", xmetal::base::CVarSource::kRuntimeOverride);
  }
};

bool RequireLiveMetal4Device() {
  const auto caps = ProbeMetal4Capabilities();
  if (!caps.has_device) {
    const char* req = std::getenv("XMETAL_REQUIRE_GPU");
    if (req != nullptr && std::string_view(req) == "1") {
      FAIL("XMETAL_REQUIRE_GPU=1 set, but MTLCreateSystemDefaultDevice() returned nil.");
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

void WriteBeFloat4ToPhysical(xmetal::memory::Memory& mem, std::uint32_t phys_addr,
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

TEST_CASE("Phase 7 Wave 7B: XMetalFetchConstantsLayout 1344 B contract, packing & dirty ranges",
          "[gpu][metal4][phase7][memexport]") {
  STATIC_REQUIRE(sizeof(ucode::XMetalFetchConstantsLayout) == 1344U);
  STATIC_REQUIRE(alignof(ucode::XMetalFetchConstantsLayout) == 16U);
  STATIC_REQUIRE(offsetof(ucode::XMetalFetchConstantsLayout, vertex_fetch) == 0U);
  STATIC_REQUIRE(offsetof(ucode::XMetalFetchConstantsLayout, texture_fetch) == 768U);
  STATIC_REQUIRE(offsetof(ucode::XMetalFetchConstantsLayout, memexport_streams) == 1280U);
  STATIC_REQUIRE(sizeof(ucode::XMetalRovOmParamsLayout) == 112U);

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

  xmetal::memory::Memory memory;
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
        xmetal::memory::physical_mirror_64k_base + k_vs_out_phys;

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
        xmetal::memory::physical_mirror_64k_base + k_cs_out_phys;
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
        xmetal::memory::physical_mirror_64k_base + k_ps_out_phys;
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
        xmetal::memory::physical_mirror_64k_base + k_tess_out_phys;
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
    REQUIRE(xmetal::base::CVarRegistry::Instance().Set<std::string>(
        "gpu.edram_mode", "tier_b", xmetal::base::CVarSource::kRuntimeOverride));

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

}  // namespace xmetal::gpu::metal4
