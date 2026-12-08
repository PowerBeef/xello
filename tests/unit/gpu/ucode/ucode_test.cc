// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/ucode/ucode.h"

#include "xello/base/cvar.h"
#include "xello/base/endian.h"
#include "xello/gpu/common/edram_math.h"
#include "xello/gpu/common/registers.h"
#include "xello/gpu/metal4/edram_rov.h"
#include "xello/gpu/ucode/module_info.h"
#include "xello/gpu/ucode/msl4_emitter.h"
#include "xello/gpu/ucode/ucode_analyzer.h"
#include "xello/gpu/ucode/ucode_decoder.h"
#include "xello/gpu/ucode/ucode_ir.h"
#include "xello/kernel/xex_module.h"
#include "xello/memory/memory.h"
#include "xello/runtime/patcher.h"
#include "xello/runtime/title_profile.h"
#include "xello/vfs/disc_image_device.h"
#include "xello/vfs/virtual_file_system.h"

#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace xello::gpu::ucode {
namespace {

// Helper builder assembling bit-exact Xenos microcode dwords from CF + clause instructions.
class UcodeProgramBuilder {
 public:
  std::uint32_t AddCf(const ControlFlowInstruction& cf) {
    const auto idx = static_cast<std::uint32_t>(cfs_.size());
    cfs_.push_back(cf);
    return idx;
  }

  std::uint32_t AddAluSlot(const AluInstruction& alu) {
    const auto idx = static_cast<std::uint32_t>(body_slots_.size());
    body_slots_.push_back(EncodeAlu(alu));
    return idx;
  }

  std::uint32_t AddVFetchSlot(const VertexFetchInstruction& vf) {
    const auto idx = static_cast<std::uint32_t>(body_slots_.size());
    body_slots_.push_back(EncodeVertexFetch(vf));
    return idx;
  }

  std::uint32_t AddTFetchSlot(const TextureFetchInstruction& tf) {
    const auto idx = static_cast<std::uint32_t>(body_slots_.size());
    body_slots_.push_back(EncodeTextureFetch(tf));
    return idx;
  }

  // Finalizes CF stream (padding odd CF count with NOP) and relocates Exec clause addresses
  // relative to the start of the body section.
  [[nodiscard]] std::vector<std::uint32_t> Build() const {
    std::vector<ControlFlowInstruction> padded = cfs_;
    if ((padded.size() % 2U) != 0U) {
      padded.push_back(ControlFlowInstruction{.opcode = ControlFlowOpcode::kNop});
    }
    const auto cf_slot_count = static_cast<std::uint32_t>(padded.size() / 2U);

    // Relocate Exec addresses by cf_slot_count so body_slot 0 lands at slot cf_slot_count.
    for (auto& cf : padded) {
      if (IsControlFlowExec(cf.opcode)) {
        cf.address += cf_slot_count;
      }
    }

    std::vector<std::uint32_t> dwords;
    dwords.reserve((cf_slot_count + body_slots_.size()) * 3U);

    for (std::size_t i = 0U; i < padded.size(); i += 2U) {
      const RawInstructionSlot pair =
          PackControlFlowPair(EncodeControlFlow(padded[i]), EncodeControlFlow(padded[i + 1U]));
      dwords.push_back(pair.dword_0);
      dwords.push_back(pair.dword_1);
      dwords.push_back(pair.dword_2);
    }
    for (const auto& slot : body_slots_) {
      dwords.push_back(slot.dword_0);
      dwords.push_back(slot.dword_1);
      dwords.push_back(slot.dword_2);
    }
    return dwords;
  }

 private:
  std::vector<ControlFlowInstruction> cfs_;
  std::vector<RawInstructionSlot> body_slots_;
};

std::uint16_t MakeFetchSequence(std::uint32_t count, bool all_fetch) noexcept {
  std::uint16_t seq = 0U;
  for (std::uint32_t i = 0U; i < count; ++i) {
    if (all_fetch) {
      seq = static_cast<std::uint16_t>(seq | (1U << (i * 2U)));
    }
  }
  return seq;
}

std::vector<std::uint8_t> BuildD3d9ShaderContainer(ShaderType type,
                                                   std::span<const std::uint32_t> ucode_dwords,
                                                   std::string_view debug_path = {},
                                                   bool add_literal_prefix = false,
                                                   bool big_endian_ucode = true) {
  const std::uint32_t magic =
      (type == ShaderType::kVertex) ? shader_container_magic_vertex : shader_container_magic_pixel;

  std::vector<std::uint8_t> virt(shader_container_header_size, 0U);

  std::uint32_t debug_offset = 0U;
  if (!debug_path.empty()) {
    debug_offset = static_cast<std::uint32_t>(virt.size());
    for (const char ch : debug_path) {
      virt.push_back(static_cast<std::uint8_t>(ch));
    }
    virt.push_back(0U);
    while ((virt.size() % 4U) != 0U) {
      virt.push_back(0U);
    }
  }

  std::uint32_t shader_desc_offset = 0U;
  const std::uint32_t literal_prefix_bytes = add_literal_prefix ? 32U : 0U;
  const std::uint32_t ucode_bytes = static_cast<std::uint32_t>(ucode_dwords.size() * 4U);
  const std::uint32_t physical_size = literal_prefix_bytes + ucode_bytes;

  if (add_literal_prefix) {
    shader_desc_offset = static_cast<std::uint32_t>(virt.size());
    virt.resize(virt.size() + 8U, 0U);
    xello::base::StoreBigEndian<std::uint32_t>(virt.data() + shader_desc_offset,
                                               literal_prefix_bytes);
    xello::base::StoreBigEndian<std::uint32_t>(virt.data() + shader_desc_offset + 4U, ucode_bytes);
  }

  const auto virtual_size = static_cast<std::uint32_t>(virt.size());
  xello::base::StoreBigEndian<std::uint32_t>(virt.data() + 0x00U, magic);
  xello::base::StoreBigEndian<std::uint32_t>(virt.data() + 0x04U, virtual_size);
  xello::base::StoreBigEndian<std::uint32_t>(virt.data() + 0x08U, physical_size);
  xello::base::StoreBigEndian<std::uint32_t>(virt.data() + 0x0CU, debug_offset);
  xello::base::StoreBigEndian<std::uint32_t>(virt.data() + 0x18U, shader_desc_offset);

  std::vector<std::uint8_t> blob = std::move(virt);
  blob.resize(static_cast<std::size_t>(virtual_size) + static_cast<std::size_t>(physical_size), 0U);
  std::uint8_t* ucode_dst = blob.data() + virtual_size + literal_prefix_bytes;
  for (std::size_t i = 0U; i < ucode_dwords.size(); ++i) {
    if (big_endian_ucode) {
      xello::base::StoreBigEndian<std::uint32_t>(ucode_dst + i * 4U, ucode_dwords[i]);
    } else {
      xello::base::StoreLittleEndian<std::uint32_t>(ucode_dst + i * 4U, ucode_dwords[i]);
    }
  }
  return blob;
}

}  // namespace

TEST_CASE("ModuleName reports xello-gpu-ucode", "[gpu][ucode]") {
  CHECK(ModuleName() == "xello-gpu-ucode");
}

TEST_CASE("Xenos ISA bit-exact encode/decode round-trips across CF, ALU, VFetch, TFetch",
          "[gpu][ucode]") {
  SECTION("Control Flow pair packing and all 16 CF opcodes") {
    const std::vector<ControlFlowInstruction> samples = {
        ControlFlowInstruction{.opcode = ControlFlowOpcode::kNop},
        ControlFlowInstruction{
            .opcode = ControlFlowOpcode::kExec,
            .addressing_mode = AddressingMode::kAbsolute,
            .address = 0x123U,
            .count = 5U,
            .serialize = 0xAB5U,
            .vc = 0x2DU,
            .is_yield = true,
            .is_predicate_clean = true,
        },
        ControlFlowInstruction{
            .opcode = ControlFlowOpcode::kExecEnd,
            .address = 42U,
            .count = 3U,
            .serialize = 0x015U,
        },
        ControlFlowInstruction{
            .opcode = ControlFlowOpcode::kCondExec,
            .address = 10U,
            .count = 2U,
            .bool_addr = 17U,
            .condition = true,
        },
        ControlFlowInstruction{
            .opcode = ControlFlowOpcode::kCondExecEnd,
            .address = 14U,
            .count = 1U,
            .bool_addr = 17U,
            .condition = false,
        },
        ControlFlowInstruction{
            .opcode = ControlFlowOpcode::kCondExecPred,
            .address = 20U,
            .count = 4U,
            .condition = true,
            .is_predicated = true,
        },
        ControlFlowInstruction{
            .opcode = ControlFlowOpcode::kCondExecPredEnd,
            .address = 24U,
            .count = 1U,
            .condition = false,
            .is_predicated = true,
        },
        ControlFlowInstruction{
            .opcode = ControlFlowOpcode::kCondExecPredClean,
            .address = 30U,
            .count = 2U,
            .is_predicate_clean = true,
            .condition = true,
            .is_predicated = true,
        },
        ControlFlowInstruction{
            .opcode = ControlFlowOpcode::kCondExecPredCleanEnd,
            .address = 32U,
            .count = 1U,
            .is_predicate_clean = true,
            .condition = false,
            .is_predicated = true,
        },
        ControlFlowInstruction{
            .opcode = ControlFlowOpcode::kLoopStart,
            .addressing_mode = AddressingMode::kAbsolute,
            .address = 18U,
            .loop_id = 7U,
            .is_repeat = true,
        },
        ControlFlowInstruction{
            .opcode = ControlFlowOpcode::kLoopEnd,
            .addressing_mode = AddressingMode::kAbsolute,
            .address = 4U,
            .condition = true,
            .loop_id = 7U,
            .is_predicated_break = true,
        },
        ControlFlowInstruction{
            .opcode = ControlFlowOpcode::kCondCall,
            .addressing_mode = AddressingMode::kAbsolute,
            .address = 40U,
            .bool_addr = 9U,
            .condition = true,
            .is_predicated = false,
            .is_unconditional = false,
        },
        ControlFlowInstruction{.opcode = ControlFlowOpcode::kReturn},
        ControlFlowInstruction{
            .opcode = ControlFlowOpcode::kCondJmp,
            .address = 12U,
            .condition = true,
            .is_predicated = true,
            .is_unconditional = false,
            .direction = true,
        },
        ControlFlowInstruction{
            .opcode = ControlFlowOpcode::kAlloc,
            .alloc_type = AllocType::kInterpolators,
            .alloc_size = 3U,
            .is_unserialized = true,
            .alloc_mode = true,
        },
        ControlFlowInstruction{.opcode = ControlFlowOpcode::kMarkVsFetchDone},
    };

    for (std::size_t i = 0U; i + 1U < samples.size(); i += 2U) {
      const RawControlFlowWord raw_a = EncodeControlFlow(samples[i]);
      const RawControlFlowWord raw_b = EncodeControlFlow(samples[i + 1U]);
      const RawInstructionSlot packed = PackControlFlowPair(raw_a, raw_b);
      const auto unpacked = UnpackControlFlowPair(packed);
      CHECK(unpacked[0] == raw_a);
      CHECK(unpacked[1] == raw_b);
      CHECK(DecodeControlFlow(unpacked[0]) == samples[i]);
      CHECK(DecodeControlFlow(unpacked[1]) == samples[i + 1U]);
      CHECK_FALSE(DisassembleControlFlow(samples[i], static_cast<std::uint32_t>(i)).empty());
      CHECK_FALSE(
          DisassembleControlFlow(samples[i + 1U], static_cast<std::uint32_t>(i + 1U)).empty());
    }
  }

  SECTION("ALU additive swizzle and full dual-issue ALU round-trip") {
    const std::array<SwizzleChannel, 4U> ident = {
        SwizzleChannel::kX,
        SwizzleChannel::kY,
        SwizzleChannel::kZ,
        SwizzleChannel::kW,
    };
    CHECK(EncodeAluSwizzle(ident) == 0x00U);
    CHECK(DecodeAluSwizzle(0x00U) == ident);

    const std::array<SwizzleChannel, 4U> rev = {
        SwizzleChannel::kW,
        SwizzleChannel::kZ,
        SwizzleChannel::kY,
        SwizzleChannel::kX,
    };
    const std::uint8_t raw_rev = EncodeAluSwizzle(rev);
    CHECK(DecodeAluSwizzle(raw_rev) == rev);

    AluInstruction alu{};
    alu.vector_opc = AluVectorOpcode::kMulAdd;
    alu.scalar_opc = AluScalarOpcode::kRecipSqIeee;
    alu.vector_dest = 12U;
    alu.vector_dest_rel = true;
    alu.vector_write_mask = 0x7U;
    alu.vector_clamp = true;
    alu.scalar_dest = 5U;
    alu.scalar_write_mask = 0x8U;
    alu.scalar_clamp = true;
    alu.export_data = false;
    alu.abs_constants = true;
    alu.src_reg = {3U, 199U, 7U};
    alu.src_is_const = {false, true, false};
    alu.src_rel_addr = {true, false, false};
    alu.src_abs = {true, true, false};
    alu.src_swiz = {raw_rev, 0x00U,
                    EncodeAluSwizzle({SwizzleChannel::kZ, SwizzleChannel::kZ, SwizzleChannel::kZ,
                                      SwizzleChannel::kZ})};
    alu.src_negate = {true, false, true};
    alu.pred_select = AluPredicateSelect::kEqual;
    alu.pred_condition = true;
    alu.relative_addressing = RelativeRegister::kLoopAL;
    alu.const_0_rel_abs = true;

    const RawInstructionSlot encoded = EncodeAlu(alu);
    const AluInstruction decoded = DecodeAlu(encoded);
    CHECK(decoded == alu);
    CHECK(DisassembleAlu(decoded, ShaderType::kVertex).find("mad_sat") != std::string::npos);
    CHECK(DisassembleAlu(decoded, ShaderType::kVertex).find("rsq_sat") != std::string::npos);
  }

  SECTION("VFetch full/mini and TFetch bit-exact round-trip") {
    VertexFetchInstruction vf{};
    vf.opcode = FetchOpcode::kVertexFetch;
    vf.src_reg = 0U;
    vf.src_swiz = 1U;
    vf.dst_reg = 4U;
    vf.dst_swiz = EncodeFetchDstSwizzle(
        {SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ, SwizzleChannel::kOne});
    vf.const_index = 10U;
    vf.const_index_sel = 2U;
    vf.prefetch_count = 3U;
    vf.format = VertexFormat::k32_32_32Float;
    vf.is_signed = true;
    vf.is_normalized = false;
    vf.is_index_rounded = true;
    vf.exp_adjust = -4;
    vf.is_mini_fetch = false;
    vf.stride = 8U;
    vf.offset = -128;
    vf.pred_select = true;
    vf.pred_condition = true;

    const VertexFetchInstruction vf_dec = DecodeVertexFetch(EncodeVertexFetch(vf));
    CHECK(vf_dec == vf);
    CHECK(vf_dec.fetch_slot() == 32U);

    TextureFetchInstruction tf{};
    tf.opcode = FetchOpcode::kTextureFetch;
    tf.src_reg = 2U;
    tf.dst_reg = 9U;
    tf.const_index = 13U;
    tf.dimension = TextureDimension::kCube;
    tf.fetch_valid_only = true;
    tf.unnormalized_coords = false;
    tf.src_swiz =
        EncodeTextureSrcSwizzle({SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ});
    tf.dst_swiz = EncodeFetchDstSwizzle(
        {SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ, SwizzleChannel::kW});
    tf.mag_filter = TextureFilter::kLinear;
    tf.min_filter = TextureFilter::kLinear;
    tf.mip_filter = TextureFilter::kPoint;
    tf.aniso_filter = AnisoFilter::kMax8to1;
    tf.use_computed_lod = true;
    tf.use_register_lod = false;
    tf.use_register_gradients = false;
    tf.lod_bias = -16;
    tf.offset_x = 4;
    tf.offset_y = -6;
    tf.offset_z = 2;
    tf.pred_select = true;
    tf.pred_condition = false;

    const TextureFetchInstruction tf_dec = DecodeTextureFetch(EncodeTextureFetch(tf));
    CHECK(tf_dec == tf);
  }

  SECTION("Error paths and helper metadata checks") {
    const std::vector<std::uint32_t> empty;
    CHECK_FALSE(DecodeShader(empty, ShaderType::kVertex).ok);

    const std::vector<std::uint32_t> bad_len = {1U, 2U};
    CHECK_FALSE(DecodeShader(bad_len, ShaderType::kVertex).ok);

    const std::vector<std::uint8_t> bad_bytes = {1U, 2U, 3U};
    CHECK_FALSE(DecodeShaderBytes(bad_bytes, ShaderType::kPixel).ok);

    // Out-of-bounds clause reference.
    const ControlFlowInstruction bad_exec{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = 50U,
        .count = 2U,
    };
    const RawInstructionSlot pair = PackControlFlowPair(
        EncodeControlFlow(bad_exec),
        EncodeControlFlow(ControlFlowInstruction{.opcode = ControlFlowOpcode::kNop}));
    const std::array<std::uint32_t, 3U> oob_dwords = {pair.dword_0, pair.dword_1, pair.dword_2};
    CHECK_FALSE(DecodeShader(oob_dwords, ShaderType::kVertex).ok);

    // Verify all format component counts, byte sizes, and mnemonic names.
    CHECK(VertexFormatComponentCount(VertexFormat::k32_32_32Float) == 3U);
    CHECK(VertexFormatByteSize(VertexFormat::k32_32_32Float) == 12U);
    CHECK(VertexFormatIsPacked3Component(VertexFormat::k32_32_32Float));
    CHECK(VertexFormatComponentCount(VertexFormat::k8) == 1U);
    CHECK(VertexFormatComponentCount(VertexFormat::k8_8) == 2U);
    CHECK(VertexFormatComponentCount(VertexFormat::k8_8_8_8) == 4U);
    CHECK(VertexFormatComponentCount(VertexFormat::kUndefined) == 0U);
    CHECK(VertexFormatByteSize(VertexFormat::k8) == 1U);
    CHECK(VertexFormatByteSize(VertexFormat::k8_8) == 2U);
    CHECK(VertexFormatByteSize(VertexFormat::k8_8_8_8) == 4U);
    CHECK(VertexFormatByteSize(VertexFormat::k16_16_16_16Float) == 8U);
    CHECK(VertexFormatByteSize(VertexFormat::k32_32_32_32Float) == 16U);
    CHECK(VertexFormatByteSize(VertexFormat::kUndefined) == 0U);
    CHECK(TextureFilterName(TextureFilter::kPoint) == "point");
    CHECK(TextureFilterName(TextureFilter::kLinear) == "linear");
    CHECK(TextureFilterName(TextureFilter::kBaseMap) == "basemap");
    CHECK(TextureFilterName(TextureFilter::kUseFetchConst) == "const");
    CHECK(AllocTypeName(AllocType::kNone) == "none");
    CHECK(AllocTypeName(AllocType::kPosition) == "position");
    CHECK(AllocTypeName(AllocType::kInterpolators) == "interpolators");
    CHECK(AllocTypeName(AllocType::kMemory) == "export");
    CHECK(FetchOpcodeName(FetchOpcode::kVertexFetch) == "vfetch");
    CHECK(VertexFormatName(VertexFormat::kUndefined) == "FMT_UNDEFINED");
    CHECK(SwizzleChannelChar(SwizzleChannel::kUnused) == '?');
    CHECK(SwizzleChannelChar(SwizzleChannel::kKeep) == '_');

    // Verify EncodeFetch / DecodeFetch for both vertex and texture fetches.
    FetchInstruction f_vtx{};
    f_vtx.is_vertex_fetch = true;
    f_vtx.opcode = FetchOpcode::kVertexFetch;
    f_vtx.vfetch.dst_reg = 3U;
    f_vtx.vfetch.format = VertexFormat::k32_32_32Float;
    f_vtx.vfetch.pred_select = true;
    f_vtx.vfetch.pred_condition = true;
    f_vtx.vfetch.exp_adjust = 3;
    const FetchInstruction f_vtx_dec = DecodeFetch(EncodeFetch(f_vtx));
    CHECK(f_vtx_dec == f_vtx);
    CHECK(DisassembleFetch(f_vtx_dec).find("(p0) vfetch_full") != std::string::npos);
    CHECK(DisassembleFetch(f_vtx_dec).find("exp=3") != std::string::npos);

    FetchInstruction f_tex{};
    f_tex.is_vertex_fetch = false;
    f_tex.opcode = FetchOpcode::kTextureFetch;
    f_tex.tfetch.opcode = FetchOpcode::kTextureFetch;
    f_tex.tfetch.dst_reg = 4U;
    f_tex.tfetch.dimension = TextureDimension::k3D;
    f_tex.tfetch.unnormalized_coords = true;
    f_tex.tfetch.use_register_lod = true;
    f_tex.tfetch.use_register_gradients = true;
    f_tex.tfetch.offset_x = 2;
    f_tex.tfetch.pred_select = true;
    f_tex.tfetch.pred_condition = false;
    const FetchInstruction f_tex_dec = DecodeFetch(EncodeFetch(f_tex));
    CHECK(f_tex_dec == f_tex);
    const std::string tf_dis = DisassembleFetch(f_tex_dec);
    CHECK(tf_dis.find("(!p0) tfetch3D") != std::string::npos);
    CHECK(tf_dis.find("unnorm") != std::string::npos);
    CHECK(tf_dis.find("reg_lod") != std::string::npos);
    CHECK(tf_dis.find("reg_grad") != std::string::npos);
    CHECK(tf_dis.find("offset=") != std::string::npos);

    // Excess microcode slots error path.
    const std::vector<std::uint32_t> huge((max_microcode_slots + 1U) * 3U, 0U);
    CHECK_FALSE(DecodeShader(huge, ShaderType::kPixel).ok);

    // Empty DecodedShader passed to AnalyzeAndLiftShader.
    const DecodedShader empty_decoded{};
    CHECK_FALSE(AnalyzeAndLiftShader(empty_decoded).ok);

    // DecodeShader with swap_big_endian = true & DecodeShaderBytes (BE and LE).
    UcodeProgramBuilder tiny_b;
    const std::uint32_t s0 = tiny_b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });
    tiny_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s0,
        .count = 1U,
    });
    const std::vector<std::uint32_t> host_dwords = tiny_b.Build();
    std::vector<std::uint32_t> be_dwords(host_dwords.size());
    std::vector<std::uint8_t> be_bytes(host_dwords.size() * 4U);
    std::vector<std::uint8_t> le_bytes(host_dwords.size() * 4U);
    for (std::size_t i = 0U; i < host_dwords.size(); ++i) {
      be_dwords[i] = xello::base::ByteSwap(host_dwords[i]);
      xello::base::StoreBigEndian<std::uint32_t>(be_bytes.data() + i * 4U, host_dwords[i]);
      xello::base::StoreLittleEndian<std::uint32_t>(le_bytes.data() + i * 4U, host_dwords[i]);
    }
    const DecodeResult swapped =
        DecodeShader(be_dwords, ShaderType::kPixel, DecodeOptions{.swap_big_endian = true});
    REQUIRE(swapped.ok);
    const DecodeResult from_be = DecodeShaderBytes(be_bytes, ShaderType::kPixel, true);
    const DecodeResult from_le = DecodeShaderBytes(le_bytes, ShaderType::kPixel, false);
    REQUIRE(from_be.ok);
    REQUIRE(from_le.ok);
    CHECK(swapped.shader.ucode_hash == from_be.shader.ucode_hash);
    CHECK(from_be.shader.ucode_hash == from_le.shader.ucode_hash);
  }
}

TEST_CASE("Golden Test 1: Passthrough textured/colored 3D vertex shader (vfetch_full/mini + MVP)",
          "[gpu][ucode]") {
  UcodeProgramBuilder b;

  // Body slots 0..2: vfetch_full (pos -> r1.xyz1), vfetch_mini (uv -> r2.xy01), vfetch_mini (col ->
  // r3).
  VertexFetchInstruction vf_pos{};
  vf_pos.src_reg = 0U;
  vf_pos.src_swiz = 0U;
  vf_pos.dst_reg = 1U;
  vf_pos.dst_swiz = EncodeFetchDstSwizzle(
      {SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ, SwizzleChannel::kOne});
  vf_pos.const_index = 0U;
  vf_pos.const_index_sel = 0U;
  vf_pos.format = VertexFormat::k32_32_32Float;
  vf_pos.stride = 6U;
  vf_pos.offset = 0;
  const std::uint32_t s_vfetch = b.AddVFetchSlot(vf_pos);

  VertexFetchInstruction vf_uv{};
  vf_uv.is_mini_fetch = true;
  vf_uv.dst_reg = 2U;
  vf_uv.dst_swiz = EncodeFetchDstSwizzle(
      {SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZero, SwizzleChannel::kOne});
  vf_uv.format = VertexFormat::k32_32Float;
  vf_uv.offset = 3;
  b.AddVFetchSlot(vf_uv);

  VertexFetchInstruction vf_col{};
  vf_col.is_mini_fetch = true;
  vf_col.dst_reg = 3U;
  vf_col.dst_swiz = EncodeFetchDstSwizzle({SwizzleChannel::kZ, SwizzleChannel::kY,
                                           SwizzleChannel::kX, SwizzleChannel::kW});  // D3DCOLOR
  vf_col.format = VertexFormat::k8_8_8_8;
  vf_col.is_signed = false;
  vf_col.is_normalized = true;
  vf_col.offset = 5;
  b.AddVFetchSlot(vf_col);

  // Body slots 3..6: MVP 4x DOT4v -> oPos.x/y/z/w.
  const std::uint32_t s_mvp = b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kDot4,
      .vector_dest = static_cast<std::uint8_t>(export_position),
      .vector_write_mask = 0x1U,
      .export_data = true,
      .src_reg = {1U, 0U, 0U},
      .src_is_const = {false, true, false},
  });
  b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kDot4,
      .vector_dest = static_cast<std::uint8_t>(export_position),
      .vector_write_mask = 0x2U,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
      .src_is_const = {false, true, false},
  });
  b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kDot4,
      .vector_dest = static_cast<std::uint8_t>(export_position),
      .vector_write_mask = 0x4U,
      .export_data = true,
      .src_reg = {1U, 2U, 0U},
      .src_is_const = {false, true, false},
  });
  b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kDot4,
      .vector_dest = static_cast<std::uint8_t>(export_position),
      .vector_write_mask = 0x8U,
      .export_data = true,
      .src_reg = {1U, 3U, 0U},
      .src_is_const = {false, true, false},
  });

  // Body slots 7..8: export oInterp0 = r2 (UV), oInterp1 = r3 (color).
  const std::uint32_t s_interp = b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {2U, 2U, 0U},
      .src_is_const = {false, false, false},
  });
  b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kMax,
      .vector_dest = 1U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {3U, 3U, 0U},
      .src_is_const = {false, false, false},
  });

  // CF stream.
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExec,
      .address = s_vfetch,
      .count = 3U,
      .serialize = MakeFetchSequence(3U, true),
  });
  b.AddCf(ControlFlowInstruction{.opcode = ControlFlowOpcode::kMarkVsFetchDone});
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kAlloc,
      .alloc_type = AllocType::kPosition,
      .alloc_size = 0U,
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExec,
      .address = s_mvp,
      .count = 4U,
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kAlloc,
      .alloc_type = AllocType::kInterpolators,
      .alloc_size = 1U,
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExecEnd,
      .address = s_interp,
      .count = 2U,
  });

  const std::vector<std::uint32_t> dwords = b.Build();
  const CompiledShader compiled = CompileUcodeToMsl4(dwords, ShaderType::kVertex);
  REQUIRE(compiled.ok);

  const std::string disasm = DisassembleShader(compiled.decoded);
  CHECK(disasm.find("vfetch_full") != std::string::npos);
  CHECK(disasm.find("vfetch_mini") != std::string::npos);
  CHECK(disasm.find("dp4 oPos.x") != std::string::npos);

  const std::string ir_dump = DumpShaderIr(compiled.ir_module);
  CHECK(ir_dump.find("vfetch") != std::string::npos);
  CHECK(ir_dump.find("export") != std::string::npos);

  const auto& meta = compiled.ir_module.metadata;
  CHECK(meta.shader_type == ShaderType::kVertex);
  CHECK(meta.writes_position);
  CHECK(meta.interpolator_mask == 0x3U);
  REQUIRE(meta.vertex_bindings.size() == 3U);
  CHECK(meta.vertex_bindings[0].fetch_slot == 0U);
  CHECK(meta.vertex_bindings[1].fetch_slot == 0U);
  CHECK(meta.vertex_bindings[1].stride == 6U);  // Inherited from vfetch_full!
  CHECK(meta.vertex_bindings[1].offset == 3);
  CHECK(meta.vertex_bindings[2].offset == 5);
  CHECK(meta.FloatConstantIndices() == std::vector<std::uint32_t>{0U, 1U, 2U, 3U});

  // Verify canonical Metal 4.1 bindless layout & invariant position.
  CHECK(compiled.entry_point_name == "xenos_vs_main");
  CHECK(compiled.msl_source.find("constant XelloSystemConstants& sys [[buffer(0)]]") !=
        std::string::npos);
  CHECK(compiled.msl_source.find("constant float4* float_consts [[buffer(1)]]") !=
        std::string::npos);
  CHECK(compiled.msl_source.find("constant XelloFetchConstants& fetch_consts [[buffer(2)]]") !=
        std::string::npos);
  CHECK(compiled.msl_source.find("device const uint* guest_ram [[buffer(3)]]") !=
        std::string::npos);
  CHECK(compiled.msl_source.find("float4 position [[position, invariant]];") != std::string::npos);
  CHECK(compiled.msl_source.find("xenos_vfetch_32_32_32_float") != std::string::npos);
  CHECK(compiled.msl_source.find("xenos_vfetch_32_32_float") != std::string::npos);
  CHECK(compiled.msl_source.find("xenos_vfetch_8_8_8_8") != std::string::npos);
  CHECK(compiled.msl_source.find("xenos_mul(") != std::string::npos);
  CHECK(compiled.msl_source.find("out.interp0") != std::string::npos);
  CHECK(compiled.msl_source.find("out.interp1") != std::string::npos);

  // Verify Phase 5 Metal 4.1 RGB texture-buffer hook.
  EmitOptions rgb_opts{};
  rgb_opts.entry_point_name = "vs_rgb_hook";
  rgb_opts.use_rgb_texture_buffers_vfetch = true;
  rgb_opts.enable_invariant_position = false;
  const EmitResult rgb_msl = EmitMsl4(compiled.ir_module, rgb_opts);
  REQUIRE(rgb_msl.ok);
  CHECK(rgb_msl.entry_point_name == "vs_rgb_hook");
  CHECK(
      rgb_msl.msl_source.find("texture_buffer<float, access::read> vfetch_rgb_0 [[texture(32)]]") !=
      std::string::npos);
  CHECK(rgb_msl.msl_source.find("vfetch_rgb_0.read(") != std::string::npos);
  CHECK(rgb_msl.msl_source.find("invariant") == std::string::npos);
}

TEST_CASE("Golden Test 2: Textured + lit pixel shader with tfetch 2D, MULADDv, RECIPSQ, KILLGTv",
          "[gpu][ucode]") {
  UcodeProgramBuilder b;

  // Slot 0: tfetch2D r2, r0.xy, tf0
  TextureFetchInstruction tf{};
  tf.opcode = FetchOpcode::kTextureFetch;
  tf.src_reg = 0U;
  tf.dst_reg = 2U;
  tf.const_index = 0U;
  tf.dimension = TextureDimension::k2D;
  tf.src_swiz =
      EncodeTextureSrcSwizzle({SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ});
  tf.dst_swiz = EncodeFetchDstSwizzle(
      {SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ, SwizzleChannel::kW});
  const std::uint32_t s_tf = b.AddTFetchSlot(tf);

  // Slot 1: dp3 r3.x, r1, r1 (length squared of interpolated normal r1)
  const std::uint32_t s_lit = b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kDot3,
      .vector_dest = 3U,
      .vector_write_mask = 0x1U,
      .src_reg = {1U, 1U, 0U},
      .src_is_const = {false, false, false},
  });
  // Slot 2: rsq r3.y, r3.x (inverse length; scalar ALU reads operand 0 from src3_swiz[3] W lane)
  b.AddAluSlot(AluInstruction{
      .scalar_opc = AluScalarOpcode::kRecipSqIeee,
      .scalar_dest = 3U,
      .scalar_write_mask = 0x2U,
      .src_reg = {0U, 0U, 3U},
      .src_is_const = {false, false, false},
      .src_swiz = {0x00U, 0x00U,
                   EncodeAluSwizzle({SwizzleChannel::kX, SwizzleChannel::kX, SwizzleChannel::kX,
                                     SwizzleChannel::kX})},
  });
  // Slot 3: mad r4.xyzw, r2, c0, c1 (texture * diffuse + ambient)
  b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kMulAdd,
      .vector_dest = 4U,
      .vector_write_mask = 0xFU,
      .vector_clamp = true,
      .src_reg = {2U, 0U, 1U},
      .src_is_const = {false, true, true},
  });
  // Slot 4: kill_gt r0, c2, r2.wwww (alpha test discard when threshold c2 > alpha)
  b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kKillGt,
      .vector_dest = 0U,
      .vector_write_mask = 0x0U,
      .src_reg = {2U, 2U, 0U},
      .src_is_const = {true, false, false},
      .src_swiz = {0x00U,
                   EncodeAluSwizzle({SwizzleChannel::kW, SwizzleChannel::kW, SwizzleChannel::kW,
                                     SwizzleChannel::kW}),
                   0x00U},
  });
  // Slot 5: export oColor0 = r4 * r3.yyyy
  const std::uint32_t s_exp = b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kMul,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {4U, 3U, 0U},
      .src_is_const = {false, false, false},
      .src_swiz = {0x00U,
                   EncodeAluSwizzle({SwizzleChannel::kY, SwizzleChannel::kY, SwizzleChannel::kY,
                                     SwizzleChannel::kY}),
                   0x00U},
  });

  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExec,
      .address = s_tf,
      .count = 1U,
      .serialize = MakeFetchSequence(1U, true),
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExec,
      .address = s_lit,
      .count = 4U,
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kAlloc,
      .alloc_type = AllocType::kInterpolators,
      .alloc_size = 0U,
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExecEnd,
      .address = s_exp,
      .count = 1U,
  });

  const CompiledShader compiled = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
  REQUIRE(compiled.ok);
  CHECK(DisassembleShader(compiled.decoded).find("tfetch2D") != std::string::npos);
  CHECK(DumpShaderIr(compiled.ir_module).find("kill") != std::string::npos);

  const auto& meta = compiled.ir_module.metadata;
  CHECK(meta.shader_type == ShaderType::kPixel);
  CHECK(meta.interpolator_mask == 0x3U);  // r0 (UV) and r1 (normal) read before write!
  CHECK(meta.color_target_mask == 0x1U);
  CHECK(meta.uses_kill);
  REQUIRE(meta.texture_bindings.size() == 1U);
  CHECK(meta.texture_bindings[0].fetch_slot == 0U);
  CHECK(meta.texture_bindings[0].dimension == TextureDimension::k2D);

  CHECK(compiled.msl_source.find("fragment PixelOut xenos_ps_main") != std::string::npos);
  CHECK(compiled.msl_source.find("texture2d<float, access::sample> tex_0 [[texture(0)]]") !=
        std::string::npos);
  CHECK(compiled.msl_source.find("sampler smp_0 [[sampler(0)]]") != std::string::npos);
  CHECK(compiled.msl_source.find("tex_0.sample(smp_0,") != std::string::npos);
  CHECK(compiled.msl_source.find("xenos_rsq(") != std::string::npos);
  CHECK(compiled.msl_source.find("saturate(") != std::string::npos);
  CHECK(compiled.msl_source.find("discard_fragment();") != std::string::npos);
  CHECK(compiled.msl_source.find("out.color0") != std::string::npos);
}

TEST_CASE("Golden Test 3: Dual-issue Vector+Scalar ALU, pv/ps reuse, modifiers & predication",
          "[gpu][ucode]") {
  UcodeProgramBuilder b;

  // Slot 0: Dual-issue ADDv r2.xy, r0.yxzw, -|c0| || MULs r3.x, r0.z, r0.w
  const std::uint32_t s_dual = b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kAdd,
      .scalar_opc = AluScalarOpcode::kMuls,
      .vector_dest = 2U,
      .vector_write_mask = 0x3U,
      .vector_clamp = true,
      .scalar_dest = 3U,
      .scalar_write_mask = 0x1U,
      .abs_constants = true,
      .src_reg = {0U, 0U, 0U},
      .src_is_const = {false, true, false},
      .src_abs = {false, true, false},
      .src_swiz = {EncodeAluSwizzle({SwizzleChannel::kY, SwizzleChannel::kX, SwizzleChannel::kZ,
                                     SwizzleChannel::kW}),
                   0x00U,
                   EncodeAluSwizzle({SwizzleChannel::kZ, SwizzleChannel::kW, SwizzleChannel::kX,
                                     SwizzleChannel::kY})},
      .src_negate = {false, true, false},
  });

  // Slot 1: PRED_SETE_PUSHv r4.x, r2, c1 || ADD_PREVs r3.y, r2.x (reuses ps!)
  b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kPredSetEqPush,
      .scalar_opc = AluScalarOpcode::kAddPrev,
      .vector_dest = 4U,
      .vector_write_mask = 0x1U,
      .scalar_dest = 3U,
      .scalar_write_mask = 0x2U,
      .src_reg = {2U, 1U, 2U},
      .src_is_const = {false, true, false},
  });

  // Slot 2: Predicated (!p0) MUL_PREVs + RETAIN_PREV export path
  b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kMul,
      .scalar_opc = AluScalarOpcode::kMulPrev,
      .vector_dest = 2U,
      .vector_write_mask = 0xFU,
      .scalar_dest = 3U,
      .scalar_write_mask = 0x4U,
      .src_reg = {2U, 3U, 0U},
      .src_is_const = {false, false, false},
      .pred_select = AluPredicateSelect::kNotEqual,
      .pred_condition = false,
  });

  // Slot 3 (then branch for kCondExecPred p0): export oColor0 = r2
  const std::uint32_t s_then = b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kMax,
      .scalar_opc = AluScalarOpcode::kRetainPrev,
      .vector_dest = 0U,
      .vector_write_mask = 0x7U,
      .scalar_dest = 0U,
      .scalar_write_mask = 0x8U,
      .export_data = true,
      .src_reg = {2U, 2U, 0U},
      .src_is_const = {false, false, false},
  });

  // Slot 4 (else branch for kCondExecPredEnd !p0): export oColor0 = r3
  const std::uint32_t s_else = b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {3U, 3U, 0U},
      .src_is_const = {false, false, false},
  });

  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExec,
      .address = s_dual,
      .count = 3U,
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kAlloc,
      .alloc_type = AllocType::kInterpolators,
      .alloc_size = 0U,
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kCondExecPredClean,
      .address = s_then,
      .count = 1U,
      .condition = true,
      .is_predicated = true,
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kCondExecPredCleanEnd,
      .address = s_else,
      .count = 1U,
      .condition = false,
      .is_predicated = true,
  });

  const CompiledShader compiled = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
  REQUIRE(compiled.ok);
  CHECK(DisassembleShader(compiled.decoded).find("cexecpred") != std::string::npos);
  CHECK(DumpShaderIr(compiled.ir_module).find("if (p0)") != std::string::npos);

  CHECK(compiled.ir_module.metadata.uses_predication);
  CHECK(compiled.msl_source.find("p0 = (") != std::string::npos);
  CHECK(compiled.msl_source.find("if (!p0) {") != std::string::npos);
  CHECK(compiled.msl_source.find("if (p0) {") != std::string::npos);
  CHECK(compiled.msl_source.find("} else {") != std::string::npos);
  CHECK(compiled.msl_source.find("+ ps)") != std::string::npos);
  CHECK(compiled.msl_source.find("xenos_mul(") != std::string::npos);
  CHECK(compiled.msl_source.find("(-fabs(float_consts[0]))") != std::string::npos);
}

TEST_CASE(
    "Golden Test 4: Structured CondExec if/else, LoopStart/End with aL, CondJmp & Subroutines",
    "[gpu][ucode]") {
  UcodeProgramBuilder b;

  // Slot 0: loop body ADDv r1, r1, c[4 + aL]
  const std::uint32_t s_loop_body = b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kAdd,
      .vector_dest = 1U,
      .vector_write_mask = 0xFU,
      .src_reg = {1U, 4U, 0U},
      .src_is_const = {false, true, false},
      .src_rel_addr = {false, true, false},
      .relative_addressing = RelativeRegister::kLoopAL,
      .const_0_rel_abs = true,
  });

  // Slot 1: then branch MULv r1, r1, c2
  const std::uint32_t s_cond_then = b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kMul,
      .vector_dest = 1U,
      .vector_write_mask = 0xFU,
      .src_reg = {1U, 2U, 0U},
      .src_is_const = {false, true, false},
  });

  // Slot 2: else branch ADDv r1, r1, c3
  const std::uint32_t s_cond_else = b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kAdd,
      .vector_dest = 1U,
      .vector_write_mask = 0xFU,
      .src_reg = {1U, 3U, 0U},
      .src_is_const = {false, true, false},
  });

  // Slot 3: subroutine body ADDv r1, r1, c10
  const std::uint32_t s_sub = b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kAdd,
      .vector_dest = 1U,
      .vector_write_mask = 0xFU,
      .src_reg = {1U, 10U, 0U},
      .src_is_const = {false, true, false},
  });

  // Slot 4: final export oColor0 = r1
  const std::uint32_t s_export = b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
      .src_is_const = {false, false, false},
  });

  // CF[0]: LoopStart aL3 (jumps to CF[3] if 0 iterations)
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kLoopStart,
      .addressing_mode = AddressingMode::kAbsolute,
      .address = 3U,
      .loop_id = 3U,
  });
  // CF[1]: Exec loop body
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExec,
      .address = s_loop_body,
      .count = 1U,
  });
  // CF[2]: LoopEnd aL3 with predicated break
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kLoopEnd,
      .addressing_mode = AddressingMode::kAbsolute,
      .address = 1U,
      .condition = true,
      .loop_id = 3U,
      .is_predicated_break = true,
  });
  // CF[3]: CondExec b5 == 1
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kCondExec,
      .address = s_cond_then,
      .count = 1U,
      .bool_addr = 5U,
      .condition = true,
  });
  // CF[4]: CondExec b5 == 0 (merges into else!)
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kCondExec,
      .address = s_cond_else,
      .count = 1U,
      .bool_addr = 5U,
      .condition = false,
  });
  // CF[5]: CondJmp if b6 == 0 skip to CF[8] (diamond if/else)
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kCondJmp,
      .addressing_mode = AddressingMode::kAbsolute,
      .address = 8U,
      .bool_addr = 6U,
      .condition = false,
  });
  // CF[6]: CondCall subroutine at CF[11]
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kCondCall,
      .addressing_mode = AddressingMode::kAbsolute,
      .address = 11U,
      .is_unconditional = true,
  });
  // CF[7]: Unconditional jump over else branch to CF[9]
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kCondJmp,
      .addressing_mode = AddressingMode::kAbsolute,
      .address = 9U,
      .is_unconditional = true,
  });
  // CF[8]: Else branch of CondJmp diamond
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExec,
      .address = s_cond_else,
      .count = 1U,
  });
  // CF[9]: Alloc colors
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kAlloc,
      .alloc_type = AllocType::kInterpolators,
      .alloc_size = 0U,
  });
  // CF[10]: ExecEnd export
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExecEnd,
      .address = s_export,
      .count = 1U,
  });
  // CF[11]: Subroutine entry
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExec,
      .address = s_sub,
      .count = 1U,
  });
  // CF[12]: Subroutine return
  b.AddCf(ControlFlowInstruction{.opcode = ControlFlowOpcode::kReturn});

  const CompiledShader compiled = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
  REQUIRE(compiled.ok);
  CHECK(DisassembleShader(compiled.decoded).find("endloop") != std::string::npos);
  const std::string ir_dump = DumpShaderIr(compiled.ir_module);
  CHECK(ir_dump.find("subroutine xenos_sub_11") != std::string::npos);
  CHECK(ir_dump.find("loop (aL3)") != std::string::npos);
  CHECK(ir_dump.find("call xenos_sub_11()") != std::string::npos);
  CHECK(ir_dump.find("return") != std::string::npos);

  const auto& meta = compiled.ir_module.metadata;
  CHECK(meta.uses_loops);
  CHECK(meta.uses_dynamic_indexing);
  CHECK(meta.uses_subroutines);
  CHECK(meta.IsLoopConstantUsed(3U));
  CHECK(meta.IsBoolConstantUsed(5U));
  CHECK(meta.IsBoolConstantUsed(6U));
  CHECK(meta.LoopConstantIndices() == std::vector<std::uint32_t>{3U});
  CHECK(meta.BoolConstantIndices() == std::vector<std::uint32_t>{5U, 6U});

  CHECK(compiled.msl_source.find("sys.loop_constants[3u]") != std::string::npos);
  CHECK(compiled.msl_source.find(
            "for (uint loop_iter = 0u; loop_iter < loop_count; ++loop_iter)") != std::string::npos);
  CHECK(compiled.msl_source.find("float_consts[clamp(int(4) + aL, 0, 255)]") != std::string::npos);
  CHECK(compiled.msl_source.find("if (p0) { break; }") != std::string::npos);
  CHECK(compiled.msl_source.find("xenos_bool_const(sys, 5u)") != std::string::npos);
  CHECK(compiled.msl_source.find("xenos_bool_const(sys, 6u)") != std::string::npos);
  CHECK(compiled.msl_source.find("static void xenos_sub_11(") != std::string::npos);
  CHECK(compiled.msl_source.find(
            "xenos_sub_11(r, pv, ps, a0, aL, p0, out, sys, float_consts, fetch_consts, "
            "guest_ram);") != std::string::npos);
}

TEST_CASE("Golden Test 5: Cube/3D/1D tfetch, getCompTexLOD, getGradients, oDepth & memexport",
          "[gpu][ucode]") {
  UcodeProgramBuilder b;

  // Slot 0: CUBEv r2, r0, r0
  const std::uint32_t s_start = b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kCube,
      .vector_dest = 2U,
      .vector_write_mask = 0xFU,
      .src_reg = {0U, 0U, 0U},
      .src_is_const = {false, false, false},
  });

  // Slot 1: setTexLOD r0.x
  TextureFetchInstruction set_lod{};
  set_lod.opcode = FetchOpcode::kSetTextureLod;
  set_lod.src_reg = 0U;
  b.AddTFetchSlot(set_lod);

  // Slot 2: setGradientH r0.xyz
  TextureFetchInstruction set_gh{};
  set_gh.opcode = FetchOpcode::kSetTextureGradientsH;
  set_gh.src_reg = 0U;
  b.AddTFetchSlot(set_gh);

  // Slot 3: setGradientV r1.xyz
  TextureFetchInstruction set_gv{};
  set_gv.opcode = FetchOpcode::kSetTextureGradientsV;
  set_gv.src_reg = 1U;
  b.AddTFetchSlot(set_gv);

  // Slot 4: tfetchCube r3, r2.xyz, tf1 (reg gradients)
  TextureFetchInstruction tf_cube{};
  tf_cube.opcode = FetchOpcode::kTextureFetch;
  tf_cube.src_reg = 2U;
  tf_cube.dst_reg = 3U;
  tf_cube.const_index = 1U;
  tf_cube.dimension = TextureDimension::kCube;
  tf_cube.use_register_gradients = true;
  b.AddTFetchSlot(tf_cube);

  // Slot 5: tfetch3D r4, r0.xyz, tf2 (unnormalized + offset + reg lod)
  TextureFetchInstruction tf_3d{};
  tf_3d.opcode = FetchOpcode::kTextureFetch;
  tf_3d.src_reg = 0U;
  tf_3d.dst_reg = 4U;
  tf_3d.const_index = 2U;
  tf_3d.dimension = TextureDimension::k3D;
  tf_3d.unnormalized_coords = true;
  tf_3d.use_register_lod = true;
  tf_3d.offset_x = 2;
  tf_3d.offset_y = -2;
  tf_3d.offset_z = 4;
  b.AddTFetchSlot(tf_3d);

  // Slot 6: tfetch1D r5, r0.x, tf3 (lod bias)
  TextureFetchInstruction tf_1d{};
  tf_1d.opcode = FetchOpcode::kTextureFetch;
  tf_1d.src_reg = 0U;
  tf_1d.dst_reg = 5U;
  tf_1d.const_index = 3U;
  tf_1d.dimension = TextureDimension::k1D;
  tf_1d.lod_bias = 16;
  const std::uint32_t s_queries = b.AddTFetchSlot(tf_1d);

  // Slot 7: getCompTexLOD r6, r0.xy, tf4 (2D)
  TextureFetchInstruction tf_lod{};
  tf_lod.opcode = FetchOpcode::kGetTextureComputedLod;
  tf_lod.src_reg = 0U;
  tf_lod.dst_reg = 6U;
  tf_lod.const_index = 4U;
  tf_lod.dimension = TextureDimension::k2D;
  b.AddTFetchSlot(tf_lod);

  // Slot 8: getGradients r7, r0.xy, tf4
  TextureFetchInstruction tf_grad{};
  tf_grad.opcode = FetchOpcode::kGetTextureGradients;
  tf_grad.src_reg = 0U;
  tf_grad.dst_reg = 7U;
  tf_grad.const_index = 4U;
  tf_grad.dimension = TextureDimension::k2D;
  b.AddTFetchSlot(tf_grad);

  // Slot 9: getWeights r8, r0.xy, tf4
  TextureFetchInstruction tf_w{};
  tf_w.opcode = FetchOpcode::kGetTextureWeights;
  tf_w.src_reg = 0U;
  tf_w.dst_reg = 8U;
  tf_w.const_index = 4U;
  tf_w.dimension = TextureDimension::k2D;
  b.AddTFetchSlot(tf_w);

  // Slot 10: getBCF r9, r0.xy, tf4
  TextureFetchInstruction tf_bcf{};
  tf_bcf.opcode = FetchOpcode::kGetTextureBorderColorFrac;
  tf_bcf.src_reg = 0U;
  tf_bcf.dst_reg = 9U;
  tf_bcf.const_index = 4U;
  tf_bcf.dimension = TextureDimension::k2D;
  b.AddTFetchSlot(tf_bcf);

  // Slot 11: export oColor0 = r3 + r4; Slot 12: scalar-only export oDepth = r6.w + r6.x.
  // Xenos R500 export_data routes all lanes to vector_dest (one export target per ALU slot).
  const std::uint32_t s_exp = b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kAdd,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {3U, 4U, 0U},
      .src_is_const = {false, false, false},
  });
  b.AddAluSlot(AluInstruction{
      .scalar_opc = AluScalarOpcode::kAdds,
      .vector_dest = static_cast<std::uint8_t>(export_depth),
      .vector_write_mask = 0x0U,
      .scalar_dest = static_cast<std::uint8_t>(export_depth),
      .scalar_write_mask = 0x1U,
      .export_data = true,
      .src_reg = {0U, 0U, 6U},
      .src_is_const = {false, false, false},
  });
  // Slot 13..14: also consume r5, r7, r8, r9 via memexport eA & eM0
  const std::uint32_t s_mem = b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kAdd,
      .vector_dest = static_cast<std::uint8_t>(export_mem_addr),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {5U, 7U, 0U},
      .src_is_const = {false, false, false},
  });
  b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kAdd,
      .vector_dest = static_cast<std::uint8_t>(export_mem_data_first),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {8U, 9U, 0U},
      .src_is_const = {false, false, false},
  });

  // Clause 0: slot 0 ALU + slots 1..5 Fetch
  std::uint16_t seq0 = 0U;
  for (std::uint32_t k = 1U; k < 6U; ++k) {
    seq0 = static_cast<std::uint16_t>(seq0 | (1U << (k * 2U)));
  }
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExec,
      .address = s_start,
      .count = 6U,
      .serialize = seq0,
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExec,
      .address = s_queries,
      .count = 5U,
      .serialize = MakeFetchSequence(5U, true),
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kAlloc,
      .alloc_type = AllocType::kInterpolators,
      .alloc_size = 0U,
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExec,
      .address = s_exp,
      .count = 2U,
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kAlloc,
      .alloc_type = AllocType::kMemory,
      .alloc_size = 1U,
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExecEnd,
      .address = s_mem,
      .count = 2U,
  });

  const CompiledShader compiled = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
  REQUIRE(compiled.ok);
  const std::string disasm = DisassembleShader(compiled.decoded);
  CHECK(disasm.find("oDepth") != std::string::npos);
  CHECK(disasm.find("eA") != std::string::npos);
  CHECK(disasm.find("eM0") != std::string::npos);
  CHECK(disasm.find("oC0") != std::string::npos);
  CHECK(DumpShaderIr(compiled.ir_module).find("tfetch") != std::string::npos);

  const auto& meta = compiled.ir_module.metadata;
  CHECK(meta.writes_depth);
  CHECK(meta.uses_memexport);
  CHECK(meta.texture_bindings.size() == 4U);  // slots 1, 2, 3, 4

  CHECK(compiled.msl_source.find("xenos_cube(") != std::string::npos);
  CHECK(compiled.msl_source.find("texturecube<float, access::sample> tex_1 [[texture(1)]]") !=
        std::string::npos);
  CHECK(compiled.msl_source.find("texture3d<float, access::sample> tex_2 [[texture(2)]]") !=
        std::string::npos);
  CHECK(compiled.msl_source.find("texture1d<float, access::sample> tex_3 [[texture(3)]]") !=
        std::string::npos);
  CHECK(compiled.msl_source.find("texture2d<float, access::sample> tex_4 [[texture(4)]]") !=
        std::string::npos);
  CHECK(compiled.msl_source.find("gradientcube(tex_grad_h, tex_grad_v)") != std::string::npos);
  CHECK(compiled.msl_source.find("int3(1, -1, 2)") != std::string::npos);
  CHECK(compiled.msl_source.find("calculate_clamped_lod(") != std::string::npos);
  CHECK(compiled.msl_source.find("dfdx(") != std::string::npos);
  CHECK(compiled.msl_source.find("float depth [[depth(any)]];") != std::string::npos);
  CHECK(compiled.msl_source.find("device uint* guest_ram [[buffer(3)]]") != std::string::npos);
  CHECK(compiled.msl_source.find("memexport_addr =") != std::string::npos);
}

TEST_CASE("IR Optimizer: constant folding and dead-channel elimination", "[gpu][ucode]") {
  UcodeProgramBuilder b;

  // Slot 0: vfetch setting r1.xyzw = (x, y, 0.0, 1.0)
  VertexFetchInstruction vf{};
  vf.src_reg = 0U;
  vf.dst_reg = 1U;
  vf.dst_swiz = EncodeFetchDstSwizzle(
      {SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZero, SwizzleChannel::kOne});
  vf.format = VertexFormat::k32_32Float;
  vf.stride = 2U;
  const std::uint32_t s_vf = b.AddVFetchSlot(vf);

  // Slot 1: ADDv r2.xyzw, r1.zzzz, r1.wwww -> all-constant (0 + 1 = 1) -> folds to immediate!
  const std::uint32_t s_alu = b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kAdd,
      .vector_dest = 2U,
      .vector_write_mask = 0xFU,
      .src_reg = {1U, 1U, 0U},
      .src_swiz = {EncodeAluSwizzle({SwizzleChannel::kZ, SwizzleChannel::kZ, SwizzleChannel::kZ,
                                     SwizzleChannel::kZ}),
                   EncodeAluSwizzle({SwizzleChannel::kW, SwizzleChannel::kW, SwizzleChannel::kW,
                                     SwizzleChannel::kW}),
                   0x00U},
  });

  // Slot 2: Completely dead ALU write to r9 (never read!) -> eliminated!
  b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kMul,
      .vector_dest = 9U,
      .vector_write_mask = 0xFU,
      .src_reg = {1U, 2U, 0U},
  });

  // Slot 3: Partially live ALU write to r3.xyzw where ONLY r3.x is exported -> trims yzw!
  b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kAdd,
      .vector_dest = 3U,
      .vector_write_mask = 0xFU,
      .src_reg = {1U, 2U, 0U},
  });

  // Slot 4: Export oPos.x = r3.x
  b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kMax,
      .vector_dest = static_cast<std::uint8_t>(export_position),
      .vector_write_mask = 0x1U,
      .export_data = true,
      .src_reg = {3U, 3U, 0U},
      .src_swiz = {EncodeAluSwizzle({SwizzleChannel::kX, SwizzleChannel::kX, SwizzleChannel::kX,
                                     SwizzleChannel::kX}),
                   EncodeAluSwizzle({SwizzleChannel::kX, SwizzleChannel::kX, SwizzleChannel::kX,
                                     SwizzleChannel::kX}),
                   0x00U},
  });

  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExec,
      .address = s_vf,
      .count = 1U,
      .serialize = MakeFetchSequence(1U, true),
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kAlloc,
      .alloc_type = AllocType::kPosition,
      .alloc_size = 0U,
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExecEnd,
      .address = s_alu,
      .count = 4U,
  });

  const CompiledShader compiled = CompileUcodeToMsl4(b.Build(), ShaderType::kVertex);
  REQUIRE(compiled.ok);
  CHECK(compiled.ir_module.opt_stats.folded_constants >= 1U);
  CHECK(compiled.ir_module.opt_stats.eliminated_dead_channels >= 3U);
  CHECK(compiled.ir_module.opt_stats.removed_nops >= 1U);
  // Dead r[9] should not appear in emitted MSL!
  CHECK(compiled.msl_source.find("r[9]") == std::string::npos);

  SECTION("Direct IR constant folding across all folded opcodes, modifiers, and DCE paths") {
    ShaderModule mod{};
    mod.shader_type = ShaderType::kPixel;
    mod.ucode_hash = 0x12345678ULL;

    auto make_const_alu = [&](AluVectorOpcode opc, std::uint8_t dst,
                              const std::array<IrOperand, 3U>& ops, std::uint8_t op_cnt,
                              bool clamp = false) {
      ShaderStmt s{};
      s.kind = ShaderStmtKind::kAlu;
      s.alu.has_vector = true;
      s.alu.vector_ssa_id = mod.AllocateSsaId();
      s.alu.vector_opc = opc;
      s.alu.vector_operand_count = op_cnt;
      s.alu.vector_operands = ops;
      s.alu.vector_writes_gpr = true;
      s.alu.vector_dst_gpr = dst;
      s.alu.vector_write_mask = 0xFU;
      s.alu.vector_clamp = clamp;
      return s;
    };

    IrOperand imm_a = IrOperand::MakeImmediate(-2.25F, 0.5F, 1.75F, 3.0F);
    imm_a.swizzle.channels = {SwizzleChannel::kW, SwizzleChannel::kZ, SwizzleChannel::kY,
                              SwizzleChannel::kX};
    imm_a.abs = true;
    imm_a.negate = true;

    IrOperand imm_b = IrOperand::MakeImmediate(0.0F, 2.0F, 4.0F, -1.0F);
    imm_b.swizzle.channels = {SwizzleChannel::kZero, SwizzleChannel::kOne, SwizzleChannel::kZ,
                              SwizzleChannel::kW};

    IrOperand imm_zero = IrOperand::MakeScalarImmediate(0.0F);
    IrOperand gpr_r0{};
    gpr_r0.kind = IrOperandKind::kGpr;
    gpr_r0.index = 0U;

    // Exercise FoldImmediateModifiers + MUL/MAX/MIN/MULADD/FLOOR/TRUNC/FRAC/DOT4/DOT3 + clamp.
    mod.main_block.stmts.push_back(
        make_const_alu(AluVectorOpcode::kMul, 1U, {imm_a, imm_b, imm_zero}, 2U, true));
    mod.main_block.stmts.push_back(
        make_const_alu(AluVectorOpcode::kMax, 2U, {imm_a, imm_b, imm_zero}, 2U));
    mod.main_block.stmts.push_back(
        make_const_alu(AluVectorOpcode::kMin, 3U, {imm_a, imm_b, imm_zero}, 2U));
    mod.main_block.stmts.push_back(
        make_const_alu(AluVectorOpcode::kMulAdd, 4U, {imm_a, imm_b, imm_a}, 3U));
    mod.main_block.stmts.push_back(
        make_const_alu(AluVectorOpcode::kFloor, 5U, {imm_a, imm_zero, imm_zero}, 1U));
    mod.main_block.stmts.push_back(
        make_const_alu(AluVectorOpcode::kTrunc, 6U, {imm_a, imm_zero, imm_zero}, 1U));
    mod.main_block.stmts.push_back(
        make_const_alu(AluVectorOpcode::kFrac, 7U, {imm_a, imm_zero, imm_zero}, 1U));
    mod.main_block.stmts.push_back(
        make_const_alu(AluVectorOpcode::kDot4, 8U, {imm_a, imm_b, imm_zero}, 2U));
    mod.main_block.stmts.push_back(
        make_const_alu(AluVectorOpcode::kDot3, 9U, {imm_a, imm_b, imm_zero}, 2U));

    // Algebraic identities: MULADD(r0, c0, 0) -> MUL(r0, c0), and MUL(r0, 0) -> 0.
    IrOperand c0{};
    c0.kind = IrOperandKind::kFloatConst;
    c0.index = 0U;
    mod.main_block.stmts.push_back(
        make_const_alu(AluVectorOpcode::kMulAdd, 10U, {gpr_r0, c0, imm_zero}, 3U));
    mod.main_block.stmts.push_back(
        make_const_alu(AluVectorOpcode::kMul, 11U, {gpr_r0, imm_zero, imm_zero}, 2U));

    // Dead vfetch + dead tfetch + dead empty if + dead scalar ALU to exercise all DCE paths.
    ShaderStmt dead_vf{};
    dead_vf.kind = ShaderStmtKind::kVFetch;
    dead_vf.vfetch.ssa_id = mod.AllocateSsaId();
    dead_vf.vfetch.dst_reg = 12U;
    dead_vf.vfetch.dst_write_mask = 0xFU;
    mod.main_block.stmts.push_back(dead_vf);

    ShaderStmt dead_tf{};
    dead_tf.kind = ShaderStmtKind::kTFetch;
    dead_tf.tfetch.ssa_id = mod.AllocateSsaId();
    dead_tf.tfetch.dst_reg = 13U;
    dead_tf.tfetch.dst_write_mask = 0xFU;
    dead_tf.tfetch.dst_swizzle.channels = {SwizzleChannel::kX, SwizzleChannel::kY,
                                           SwizzleChannel::kZero, SwizzleChannel::kOne};
    mod.main_block.stmts.push_back(dead_tf);

    ShaderStmt dead_sca{};
    dead_sca.kind = ShaderStmtKind::kAlu;
    dead_sca.alu.has_scalar = true;
    dead_sca.alu.scalar_ssa_id = mod.AllocateSsaId();
    dead_sca.alu.scalar_opc = AluScalarOpcode::kAdds;
    dead_sca.alu.scalar_operand_count = 2U;
    dead_sca.alu.scalar_operands = {imm_a, imm_b};
    dead_sca.alu.scalar_writes_gpr = true;
    dead_sca.alu.scalar_dst_gpr = 14U;
    dead_sca.alu.scalar_write_mask = 0xFU;
    mod.main_block.stmts.push_back(dead_sca);

    ShaderStmt empty_if{};
    empty_if.kind = ShaderStmtKind::kIf;
    empty_if.if_stmt.bool_addr = 0U;
    mod.main_block.stmts.push_back(empty_if);

    // Export r10 so r10 stays live while r1..r9, r11..r14 are folded & eliminated!
    ShaderStmt exp_alu{};
    exp_alu.kind = ShaderStmtKind::kAlu;
    exp_alu.alu.has_vector = true;
    exp_alu.alu.vector_ssa_id = mod.AllocateSsaId();
    exp_alu.alu.vector_opc = AluVectorOpcode::kMax;
    exp_alu.alu.vector_operand_count = 2U;
    IrOperand r10{};
    r10.kind = IrOperandKind::kGpr;
    r10.index = 10U;
    exp_alu.alu.vector_operands = {r10, r10, imm_zero};
    exp_alu.alu.vector_write_mask = 0xFU;
    mod.main_block.stmts.push_back(exp_alu);

    ShaderStmt exp{};
    exp.kind = ShaderStmtKind::kExport;
    exp.export_stmt.target = IrExportTarget::kColor;
    exp.export_stmt.target_index = 0U;
    exp.export_stmt.write_mask = 0xFU;
    exp.export_stmt.source_ssa_id = exp_alu.alu.vector_ssa_id;
    mod.main_block.stmts.push_back(exp);

    const OptimizationStats stats = OptimizeShaderModule(mod);
    CHECK(stats.folded_constants >= 10U);
    CHECK(stats.eliminated_dead_channels >= 40U);
    CHECK(stats.removed_nops >= 10U);
    CHECK_FALSE(DumpShaderIr(mod).empty());
  }

  SECTION("Edge-case control flow & analyzer warning paths") {
    UcodeProgramBuilder eb;

    // Standalone vfetch_mini without vfetch_full triggers a clean warning.
    VertexFetchInstruction orphan_mini{};
    orphan_mini.is_mini_fetch = true;
    orphan_mini.dst_reg = 2U;
    orphan_mini.dst_reg_am = true;
    orphan_mini.src_reg_am = true;
    orphan_mini.pred_select = true;
    orphan_mini.pred_condition = true;
    orphan_mini.format = VertexFormat::k32Float;
    const std::uint32_t s_mini = eb.AddVFetchSlot(orphan_mini);

    // Predicated tfetch, predicated export, predicated kill, and scalar const op with const src0.
    TextureFetchInstruction pred_tf{};
    pred_tf.opcode = FetchOpcode::kTextureFetch;
    pred_tf.src_reg = 0U;
    pred_tf.dst_reg = 3U;
    pred_tf.pred_select = true;
    pred_tf.pred_condition = true;
    const std::uint32_t s_tf = eb.AddTFetchSlot(pred_tf);

    const std::uint32_t s_pred_exp = eb.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kKillEq,
        .scalar_opc = AluScalarOpcode::kMulConst0,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .scalar_dest = 0U,
        .scalar_write_mask = 0x1U,
        .export_data = true,
        .src_reg = {0U, 2U, 3U},
        .src_is_const = {true, false, true},
        .pred_select = AluPredicateSelect::kEqual,
        .pred_condition = true,
    });

    // CF[0]: NOP
    eb.AddCf(ControlFlowInstruction{.opcode = ControlFlowOpcode::kNop});
    // CF[1]: Unconditional forward jump over CF[2] -> CF[3]
    eb.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kCondJmp,
        .addressing_mode = AddressingMode::kAbsolute,
        .address = 3U,
        .is_unconditional = true,
    });
    // CF[2]: Skipped NOP
    eb.AddCf(ControlFlowInstruction{.opcode = ControlFlowOpcode::kNop});
    // CF[3]: Simple conditional jump (non-diamond if) over CF[4] -> CF[5]
    eb.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kCondJmp,
        .addressing_mode = AddressingMode::kAbsolute,
        .address = 5U,
        .bool_addr = 1U,
        .condition = true,
    });
    // CF[4]: Exec orphan mini vfetch + pred tfetch
    eb.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s_mini,
        .count = 2U,
        .serialize = MakeFetchSequence(2U, true),
    });
    // CF[5]: LoopStart using lexical LoopEnd scan (address=0)
    eb.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kLoopStart,
        .addressing_mode = AddressingMode::kAbsolute,
        .address = 0U,
        .loop_id = 1U,
    });
    // CF[6]: Conditional predicated call to out-of-range CF + conditional bool call
    eb.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kCondCall,
        .addressing_mode = AddressingMode::kAbsolute,
        .address = 999U,
        .is_predicated = true,
        .is_unconditional = false,
    });
    // CF[7]: LoopEnd
    eb.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kLoopEnd,
        .addressing_mode = AddressingMode::kAbsolute,
        .address = 6U,
        .loop_id = 1U,
    });
    // CF[8]: Backward CondJmp (lowered cleanly via structured CF state machine instead of dropped!)
    eb.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kCondJmp,
        .addressing_mode = AddressingMode::kAbsolute,
        .address = 1U,
        .bool_addr = 2U,
        .condition = true,
    });
    // CF[9]: ExecEnd predicated export + kill
    eb.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s_pred_exp,
        .count = 1U,
    });
    (void)s_tf;

    const CompiledShader edge_res =
        CompileUcodeToMsl4(eb.Build(), ShaderType::kPixel, EmitOptions{}, DecodeOptions{},
                           AnalyzeOptions{.run_optimizations = false});
    REQUIRE(edge_res.ok);
    CHECK(edge_res.warnings.size() >= 2U);
    CHECK(edge_res.msl_source.find("cf_pc") != std::string::npos);
    CHECK(edge_res.ir_module.metadata.uses_dynamic_indexing);
    CHECK(edge_res.ir_module.metadata.uses_predication);
    CHECK(edge_res.ir_module.metadata.uses_kill);
  }
}

TEST_CASE("Comprehensive ALU opcode & VertexFormat MSL 4.1 emission sweep", "[gpu][ucode]") {
  // Exercise every vector ALU opcode, every scalar ALU opcode, and every vertex format.
  SECTION("All vector and scalar ALU opcodes emit valid MSL 4.1") {
    UcodeProgramBuilder b;
    const std::array<AluVectorOpcode, 30U> all_vec = {
        AluVectorOpcode::kAdd,           AluVectorOpcode::kMul,
        AluVectorOpcode::kMax,           AluVectorOpcode::kMin,
        AluVectorOpcode::kSeq,           AluVectorOpcode::kSgt,
        AluVectorOpcode::kSge,           AluVectorOpcode::kSne,
        AluVectorOpcode::kFrac,          AluVectorOpcode::kTrunc,
        AluVectorOpcode::kFloor,         AluVectorOpcode::kMulAdd,
        AluVectorOpcode::kCndEq,         AluVectorOpcode::kCndGe,
        AluVectorOpcode::kCndGt,         AluVectorOpcode::kDot4,
        AluVectorOpcode::kDot3,          AluVectorOpcode::kDot2Add,
        AluVectorOpcode::kCube,          AluVectorOpcode::kMax4,
        AluVectorOpcode::kPredSetEqPush, AluVectorOpcode::kPredSetNePush,
        AluVectorOpcode::kPredSetGtPush, AluVectorOpcode::kPredSetGePush,
        AluVectorOpcode::kKillEq,        AluVectorOpcode::kKillGt,
        AluVectorOpcode::kKillGe,        AluVectorOpcode::kKillNe,
        AluVectorOpcode::kDst,           AluVectorOpcode::kMovA,
    };

    const std::array<AluScalarOpcode, 51U> all_sca = {
        AluScalarOpcode::kAdds,
        AluScalarOpcode::kAddPrev,
        AluScalarOpcode::kMuls,
        AluScalarOpcode::kMulPrev,
        AluScalarOpcode::kMulPrev2,
        AluScalarOpcode::kMaxs,
        AluScalarOpcode::kMins,
        AluScalarOpcode::kSeqs,
        AluScalarOpcode::kSgts,
        AluScalarOpcode::kSges,
        AluScalarOpcode::kSnes,
        AluScalarOpcode::kFracs,
        AluScalarOpcode::kTruncs,
        AluScalarOpcode::kFloors,
        AluScalarOpcode::kExpIeee,
        AluScalarOpcode::kLogClamp,
        AluScalarOpcode::kLogIeee,
        AluScalarOpcode::kRecipClamp,
        AluScalarOpcode::kRecipFf,
        AluScalarOpcode::kRecipIeee,
        AluScalarOpcode::kRecipSqClamp,
        AluScalarOpcode::kRecipSqFf,
        AluScalarOpcode::kRecipSqIeee,
        AluScalarOpcode::kMovAs,
        AluScalarOpcode::kMovAFloor,
        AluScalarOpcode::kSubs,
        AluScalarOpcode::kSubPrev,
        AluScalarOpcode::kPredSetEq,
        AluScalarOpcode::kPredSetNe,
        AluScalarOpcode::kPredSetGt,
        AluScalarOpcode::kPredSetGe,
        AluScalarOpcode::kPredSetInv,
        AluScalarOpcode::kPredSetPop,
        AluScalarOpcode::kPredSetClr,
        AluScalarOpcode::kPredSetRestore,
        AluScalarOpcode::kKillEq,
        AluScalarOpcode::kKillGt,
        AluScalarOpcode::kKillGe,
        AluScalarOpcode::kKillNe,
        AluScalarOpcode::kKillOne,
        AluScalarOpcode::kSqrtIeee,
        AluScalarOpcode::kReserved41,
        AluScalarOpcode::kMulConst0,
        AluScalarOpcode::kMulConst1,
        AluScalarOpcode::kAddConst0,
        AluScalarOpcode::kAddConst1,
        AluScalarOpcode::kSubConst0,
        AluScalarOpcode::kSubConst1,
        AluScalarOpcode::kSin,
        AluScalarOpcode::kCos,
        AluScalarOpcode::kRetainPrev,
    };

    std::uint32_t clause_start = 0U;
    std::uint8_t clause_len = 0U;
    for (std::size_t i = 0U; i < all_sca.size(); ++i) {
      AluInstruction alu{};
      alu.vector_opc = all_vec[i % all_vec.size()];
      alu.scalar_opc = all_sca[i];
      alu.vector_dest = 2U;
      alu.vector_write_mask = 0xFU;
      alu.scalar_dest = 3U;
      alu.scalar_write_mask = 0x1U;
      alu.src_reg = {0U, 1U, 2U};
      alu.src_is_const = {false, true, IsAluScalarConstOp(all_sca[i])};
      const std::uint32_t slot = b.AddAluSlot(alu);
      if (clause_len == 0U) {
        clause_start = slot;
      }
      ++clause_len;
      if (clause_len == 6U) {
        b.AddCf(ControlFlowInstruction{
            .opcode = ControlFlowOpcode::kExec,
            .address = clause_start,
            .count = clause_len,
        });
        clause_len = 0U;
      }
    }
    if (clause_len > 0U) {
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kExec,
          .address = clause_start,
          .count = clause_len,
      });
    }

    const std::uint32_t exp_slot = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {2U, 3U, 0U},
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = exp_slot,
        .count = 1U,
    });

    // Run without DCE so all 51 scalar + 30 vector opcodes emit into MSL!
    const CompiledShader compiled =
        CompileUcodeToMsl4(b.Build(), ShaderType::kPixel, EmitOptions{}, DecodeOptions{},
                           AnalyzeOptions{.run_optimizations = false});
    REQUIRE(compiled.ok);
    CHECK_FALSE(DisassembleShader(compiled.decoded).empty());
    CHECK(compiled.msl_source.find("xenos_rcpc(") != std::string::npos);
    CHECK(compiled.msl_source.find("xenos_rcpf(") != std::string::npos);
    CHECK(compiled.msl_source.find("xenos_log2c(") != std::string::npos);
    CHECK(compiled.msl_source.find("xenos_exp2(") != std::string::npos);
    CHECK(compiled.msl_source.find("sin(") != std::string::npos);
    CHECK(compiled.msl_source.find("cos(") != std::string::npos);
    CHECK(compiled.msl_source.find("sqrt(") != std::string::npos);
    CHECK(compiled.msl_source.find("a0 = clamp(") != std::string::npos);
  }

  SECTION("All VertexFormats emit exact vfetch helpers and point size export") {
    UcodeProgramBuilder b;
    const std::array<VertexFormat, 18U> fmts = {
        VertexFormat::k8,          VertexFormat::k8_8,        VertexFormat::k8_8_8_8,
        VertexFormat::k2_10_10_10, VertexFormat::k10_11_11,   VertexFormat::k11_11_10,
        VertexFormat::k16,         VertexFormat::k16_16,      VertexFormat::k16_16_16_16,
        VertexFormat::k16Float,    VertexFormat::k16_16Float, VertexFormat::k16_16_16_16Float,
        VertexFormat::k32,         VertexFormat::k32_32,      VertexFormat::k32_32_32_32,
        VertexFormat::k32Float,    VertexFormat::k32_32Float, VertexFormat::k32_32_32_32Float,
    };

    std::uint32_t clause_start = 0U;
    std::uint8_t clause_len = 0U;
    for (std::size_t i = 0U; i < fmts.size(); ++i) {
      VertexFetchInstruction vf{};
      vf.src_reg = 0U;
      vf.dst_reg = 1U;
      vf.const_index = static_cast<std::uint8_t>(i % 16U);
      vf.format = fmts[i];
      vf.is_signed = (i % 2U) == 1U;
      vf.is_normalized = (i % 3U) != 0U;
      vf.exp_adjust = (i == 0U) ? 2 : 0;
      vf.stride = 4U;
      const std::uint32_t slot = b.AddVFetchSlot(vf);
      if (clause_len == 0U) {
        clause_start = slot;
      }
      ++clause_len;
      if (clause_len == 6U) {
        b.AddCf(ControlFlowInstruction{
            .opcode = ControlFlowOpcode::kExec,
            .address = clause_start,
            .count = clause_len,
            .serialize = MakeFetchSequence(clause_len, true),
        });
        clause_len = 0U;
      }
    }

    const std::uint32_t exp_slot = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = static_cast<std::uint8_t>(export_position),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {1U, 1U, 0U},
    });
    b.AddAluSlot(AluInstruction{
        .scalar_opc = AluScalarOpcode::kAdds,
        .vector_dest = static_cast<std::uint8_t>(export_point_size),
        .vector_write_mask = 0x0U,
        .scalar_dest = static_cast<std::uint8_t>(export_point_size),
        .scalar_write_mask = 0x1U,
        .export_data = true,
        .src_reg = {0U, 0U, 1U},
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kPosition,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = exp_slot,
        .count = 2U,
    });

    const CompiledShader compiled =
        CompileUcodeToMsl4(b.Build(), ShaderType::kVertex, EmitOptions{}, DecodeOptions{},
                           AnalyzeOptions{.run_optimizations = false});
    REQUIRE(compiled.ok);
    CHECK(DisassembleShader(compiled.decoded).find("oPts") != std::string::npos);
    CHECK(compiled.ir_module.metadata.writes_point_size);
    CHECK(compiled.msl_source.find("float point_size [[point_size]];") != std::string::npos);
    CHECK(compiled.msl_source.find("xenos_vfetch_2_10_10_10(") != std::string::npos);
    CHECK(compiled.msl_source.find("xenos_vfetch_10_11_11(") != std::string::npos);
    CHECK(compiled.msl_source.find("xenos_vfetch_11_11_10(") != std::string::npos);
    CHECK(compiled.msl_source.find("xenos_vfetch_16_16_16_16_float(") != std::string::npos);
    CHECK(compiled.msl_source.find("xenos_vfetch_32_int(") != std::string::npos);
    CHECK(compiled.msl_source.find("ldexp(") != std::string::npos);
  }
}

TEST_CASE("D3D9 Xbox 360 shader container parser (0x102A1100 / 0x102A1101) & guest scanner",
          "[gpu][ucode]") {
  // Build one minimal VS and one minimal PS.
  UcodeProgramBuilder vs_b;
  const std::uint32_t vs_s = vs_b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kMax,
      .vector_dest = static_cast<std::uint8_t>(export_position),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 0U, 0U},
  });
  vs_b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kAlloc,
      .alloc_type = AllocType::kPosition,
      .alloc_size = 0U,
  });
  vs_b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExecEnd,
      .address = vs_s,
      .count = 1U,
  });
  const std::vector<std::uint32_t> vs_dwords = vs_b.Build();

  UcodeProgramBuilder ps_b;
  const std::uint32_t ps_s = ps_b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 0U, 0U},
      .src_is_const = {true, true, false},
  });
  ps_b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kAlloc,
      .alloc_type = AllocType::kInterpolators,
      .alloc_size = 0U,
  });
  ps_b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExecEnd,
      .address = ps_s,
      .count = 1U,
  });
  const std::vector<std::uint32_t> ps_dwords = ps_b.Build();

  const std::vector<std::uint8_t> vs_blob = BuildD3d9ShaderContainer(
      ShaderType::kVertex, vs_dwords, "c:\\Temp\\UPDB\\test_vs.updb", true, true);
  const std::vector<std::uint8_t> ps_blob = BuildD3d9ShaderContainer(
      ShaderType::kPixel, ps_dwords, "c:\\Temp\\UPDB\\test_ps.updb", false, false);

  // Embed both containers inside a simulated guest memory buffer surrounded by noise + fake magic.
  std::vector<std::uint8_t> guest_mem(64U, 0xAAU);
  // Insert a bogus magic header with absurd sizes to confirm false positives are rejected.
  xello::base::StoreBigEndian<std::uint32_t>(guest_mem.data() + 16U, shader_container_magic_pixel);
  xello::base::StoreBigEndian<std::uint32_t>(guest_mem.data() + 20U, 0xFFFFFFFFU);

  const std::uint32_t vs_offset = static_cast<std::uint32_t>(guest_mem.size());
  guest_mem.insert(guest_mem.end(), vs_blob.begin(), vs_blob.end());
  guest_mem.resize((guest_mem.size() + 31U) & ~std::size_t{3U}, 0x55U);

  const std::uint32_t ps_offset = static_cast<std::uint32_t>(guest_mem.size());
  guest_mem.insert(guest_mem.end(), ps_blob.begin(), ps_blob.end());

  const std::vector<ExtractedShader> found =
      ExtractXenosShadersFromGuestMemory(guest_mem, 0x82000000U);
  REQUIRE(found.size() == 2U);

  CHECK(found[0].shader_type == ShaderType::kVertex);
  CHECK(found[0].guest_address == 0x82000000U + vs_offset);
  CHECK(found[0].debug_name == "c:\\Temp\\UPDB\\test_vs.updb");
  const CompiledShader vs_compiled =
      CompileUcodeToMsl4(found[0].ucode_dwords, found[0].shader_type);
  REQUIRE(vs_compiled.ok);
  CHECK(vs_compiled.ir_module.metadata.writes_position);

  CHECK(found[1].shader_type == ShaderType::kPixel);
  CHECK(found[1].guest_address == 0x82000000U + ps_offset);
  CHECK(found[1].debug_name == "c:\\Temp\\UPDB\\test_ps.updb");
  const CompiledShader ps_compiled =
      CompileUcodeToMsl4(found[1].ucode_dwords, found[1].shader_type);
  REQUIRE(ps_compiled.ok);
  CHECK(ps_compiled.ir_module.metadata.color_target_mask == 0x1U);
}

TEST_CASE("Texture fetch dword_2 hardware bitfields & slot dimension resolution", "[gpu][ucode]") {
  // Verify exact hardware bit positions of TextureFetchInstruction dword_2 observed in retail
  // Xbox 360 shaders (e.g., Halo 4 0x83577840: 0x00004000 = 2D, 0x00008000 = 3D, 0x0000C000 = Cube,
  // 0x03FF4000 = 2D with (-0.5, -0.5) texel offsets).
  {
    const RawInstructionSlot s2d{
        .dword_0 = 0xB8080041U, .dword_1 = 0x1F1FF688U, .dword_2 = 0x4000U};
    const TextureFetchInstruction tf2d = DecodeTextureFetch(s2d);
    CHECK(tf2d.opcode == FetchOpcode::kTextureFetch);
    CHECK(tf2d.dimension == TextureDimension::k2D);
    CHECK(tf2d.offset_x == 0);
    CHECK(tf2d.offset_y == 0);
    CHECK(tf2d.offset_z == 0);
    CHECK(tf2d.use_computed_lod);
    CHECK_FALSE(tf2d.use_register_gradients);

    const RawInstructionSlot s3d{
        .dword_0 = 0x10080041U, .dword_1 = 0x1F1FF688U, .dword_2 = 0x8000U};
    CHECK(DecodeTextureFetch(s3d).dimension == TextureDimension::k3D);

    const RawInstructionSlot scube{
        .dword_0 = 0x10080041U, .dword_1 = 0x1F1FF688U, .dword_2 = 0xC000U};
    CHECK(DecodeTextureFetch(scube).dimension == TextureDimension::kCube);

    const RawInstructionSlot spcf{
        .dword_0 = 0x10080041U, .dword_1 = 0x1F1FF688U, .dword_2 = 0x03FF4000U};
    const TextureFetchInstruction tfpcf = DecodeTextureFetch(spcf);
    CHECK(tfpcf.dimension == TextureDimension::k2D);
    CHECK(tfpcf.offset_x == -1);
    CHECK(tfpcf.offset_y == -1);
    CHECK(tfpcf.offset_z == 0);

    // Verify use_reg_gradients (d2[0]), sample_location (d2[1]), lod_bias (d2[8:2]).
    const RawInstructionSlot sgrad{
        .dword_0 = 0x10080041U, .dword_1 = 0x00000688U, .dword_2 = 0x00004013U};
    const TextureFetchInstruction tfgrad = DecodeTextureFetch(sgrad);
    CHECK(tfgrad.use_register_gradients);
    CHECK(tfgrad.sample_location);
    CHECK(tfgrad.lod_bias == 4);
    CHECK(tfgrad.dimension == TextureDimension::k2D);
  }

  // Halo 4 0x83577840 regression: getGradients (dim=k1D on tf0) preceding tfetch2D (tf0),
  // plus conflicting dimensions on tf1 (getCompTexLOD k1D + tfetch1D + tfetch3D) must resolve
  // consistently between entry-point parameter declarations and emitted .sample() calls.
  UcodeProgramBuilder b;

  TextureFetchInstruction grad0{};
  grad0.opcode = FetchOpcode::kGetTextureGradients;
  grad0.src_reg = 0U;
  grad0.dst_reg = 1U;
  grad0.const_index = 0U;
  grad0.dimension = TextureDimension::k1D;
  const std::uint32_t s_start = b.AddTFetchSlot(grad0);

  TextureFetchInstruction tf0_2d{};
  tf0_2d.opcode = FetchOpcode::kTextureFetch;
  tf0_2d.src_reg = 0U;
  tf0_2d.dst_reg = 2U;
  tf0_2d.const_index = 0U;
  tf0_2d.dimension = TextureDimension::k2D;
  tf0_2d.use_computed_lod = true;
  b.AddTFetchSlot(tf0_2d);

  TextureFetchInstruction lod1_1d{};
  lod1_1d.opcode = FetchOpcode::kGetTextureComputedLod;
  lod1_1d.src_reg = 0U;
  lod1_1d.dst_reg = 3U;
  lod1_1d.const_index = 1U;
  lod1_1d.dimension = TextureDimension::k1D;
  b.AddTFetchSlot(lod1_1d);

  TextureFetchInstruction tf1_1d{};
  tf1_1d.opcode = FetchOpcode::kTextureFetch;
  tf1_1d.src_reg = 0U;
  tf1_1d.dst_reg = 4U;
  tf1_1d.const_index = 1U;
  tf1_1d.dimension = TextureDimension::k1D;
  b.AddTFetchSlot(tf1_1d);

  TextureFetchInstruction tf1_3d{};
  tf1_3d.opcode = FetchOpcode::kTextureFetch;
  tf1_3d.src_reg = 0U;
  tf1_3d.dst_reg = 5U;
  tf1_3d.const_index = 1U;
  tf1_3d.dimension = TextureDimension::k3D;
  tf1_3d.use_computed_lod = true;
  b.AddTFetchSlot(tf1_3d);

  const std::uint32_t s_alu0 = b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kAdd,
      .vector_dest = 2U,
      .vector_write_mask = 0xFU,
      .src_reg = {2U, 3U, 0U},
      .src_is_const = {false, false, false},
  });
  b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kAdd,
      .vector_dest = 5U,
      .vector_write_mask = 0xFU,
      .src_reg = {5U, 4U, 0U},
      .src_is_const = {false, false, false},
  });
  b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kAdd,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {2U, 5U, 0U},
      .src_is_const = {false, false, false},
  });

  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExec,
      .address = s_start,
      .count = 5U,
      .serialize = MakeFetchSequence(5U, true),
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kAlloc,
      .alloc_type = AllocType::kInterpolators,
      .alloc_size = 0U,
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExecEnd,
      .address = s_alu0,
      .count = 3U,
  });

  const CompiledShader compiled = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
  REQUIRE(compiled.ok);
  REQUIRE(compiled.ir_module.metadata.texture_bindings.size() == 2U);
  CHECK(compiled.ir_module.metadata.texture_bindings[0].fetch_slot == 0U);
  CHECK(compiled.ir_module.metadata.texture_bindings[0].dimension == TextureDimension::k2D);
  CHECK(compiled.ir_module.metadata.texture_bindings[1].fetch_slot == 1U);
  CHECK(compiled.ir_module.metadata.texture_bindings[1].dimension == TextureDimension::k3D);

  CHECK(compiled.msl_source.find("texture2d<float, access::sample> tex_0 [[texture(0)]]") !=
        std::string::npos);
  CHECK(compiled.msl_source.find("texture3d<float, access::sample> tex_1 [[texture(1)]]") !=
        std::string::npos);
  CHECK(compiled.msl_source.find("tex_0.sample(smp_0, float2(") != std::string::npos);
  CHECK(compiled.msl_source.find("tex_1.sample(smp_1, float3(") != std::string::npos);
  CHECK(compiled.msl_source.find("tex_1.calculate_clamped_lod(smp_1, float3(") !=
        std::string::npos);
}

TEST_CASE("Phase 5: Metal 4.1 read-only RGB texture_buffer vfetch & alignment fallback",
          "[gpu][ucode]") {
  // Build a vertex shader combining:
  //   - slot 0: tightly packed 3-component FMT_32_32_32_FLOAT (stride=3, offset=0, exp_adjust=-2,
  //             rounded index, swizzle zyx1) -> MUST use read-only texture_buffer [[texture(32)]]
  //   - slot 1: interleaved 3-component FMT_32_32_32_FLOAT (stride=6, offset=3)
  //             -> MUST use read-only texture_buffer [[texture(33)]] with elem = vidx * 2 + (1)
  //   - slot 2: 4-component FMT_32_32_32_32_FLOAT (stride=4, offset=0)
  //             -> MUST stay on raw guest_ram pull-model
  //   - slot 3: unaligned 3-component FMT_32_32_32_FLOAT (stride=5, offset=1)
  //             -> MUST cleanly fall back to raw guest_ram pull-model
  UcodeProgramBuilder b;

  VertexFetchInstruction vf0{};
  vf0.src_reg = 0U;
  vf0.dst_reg = 1U;
  vf0.const_index = 0U;
  vf0.const_index_sel = 0U;  // slot 0
  vf0.format = VertexFormat::k32_32_32Float;
  vf0.stride = 3U;
  vf0.offset = 0;
  vf0.is_index_rounded = true;
  vf0.exp_adjust = -2;
  vf0.dst_swiz = EncodeFetchDstSwizzle(
      {SwizzleChannel::kZ, SwizzleChannel::kY, SwizzleChannel::kX, SwizzleChannel::kOne});
  const std::uint32_t s_vf = b.AddVFetchSlot(vf0);

  VertexFetchInstruction vf1{};
  vf1.src_reg = 0U;
  vf1.dst_reg = 2U;
  vf1.const_index = 0U;
  vf1.const_index_sel = 1U;  // slot 1
  vf1.format = VertexFormat::k32_32_32Float;
  vf1.stride = 6U;
  vf1.offset = 3;
  b.AddVFetchSlot(vf1);

  VertexFetchInstruction vf2{};
  vf2.src_reg = 0U;
  vf2.dst_reg = 3U;
  vf2.const_index = 0U;
  vf2.const_index_sel = 2U;  // slot 2
  vf2.format = VertexFormat::k32_32_32_32Float;
  vf2.stride = 4U;
  vf2.offset = 0;
  b.AddVFetchSlot(vf2);

  VertexFetchInstruction vf3{};
  vf3.src_reg = 0U;
  vf3.dst_reg = 4U;
  vf3.const_index = 1U;
  vf3.const_index_sel = 0U;  // slot 3
  vf3.format = VertexFormat::k32_32_32Float;
  vf3.stride = 5U;
  vf3.offset = 1;
  b.AddVFetchSlot(vf3);

  const std::uint32_t s_alu = b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kAdd,
      .vector_dest = 1U,
      .vector_write_mask = 0xFU,
      .src_reg = {1U, 2U, 0U},
  });
  b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kAdd,
      .vector_dest = 3U,
      .vector_write_mask = 0xFU,
      .src_reg = {3U, 4U, 0U},
  });
  b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kAdd,
      .vector_dest = static_cast<std::uint8_t>(export_position),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 3U, 0U},
  });

  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExec,
      .address = s_vf,
      .count = 4U,
      .serialize = MakeFetchSequence(4U, true),
  });
  b.AddCf(ControlFlowInstruction{.opcode = ControlFlowOpcode::kMarkVsFetchDone});
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kAlloc,
      .alloc_type = AllocType::kPosition,
      .alloc_size = 0U,
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExecEnd,
      .address = s_alu,
      .count = 3U,
  });

  const std::vector<std::uint32_t> dwords = b.Build();

  // Mode A: use_rgb_texture_buffers_vfetch = true.
  EmitOptions rgb_opts{};
  rgb_opts.use_rgb_texture_buffers_vfetch = true;
  const CompiledShader rgb = CompileUcodeToMsl4(dwords, ShaderType::kVertex, rgb_opts);
  REQUIRE(rgb.ok);
  REQUIRE(rgb.rgb_vfetch_bindings.size() == 2U);
  CHECK(rgb.rgb_vfetch_bindings[0].fetch_slot == 0U);
  CHECK(rgb.rgb_vfetch_bindings[0].texture_index == 32U);
  CHECK(rgb.rgb_vfetch_bindings[0].stride_dwords == 3U);
  CHECK(rgb.rgb_vfetch_bindings[1].fetch_slot == 1U);
  CHECK(rgb.rgb_vfetch_bindings[1].texture_index == 33U);
  CHECK(rgb.rgb_vfetch_bindings[1].stride_dwords == 6U);
  CHECK(rgb.rgb_vfetch_bindings[1].offset_dwords == 3);

  CHECK(rgb.msl_source.find("texture_buffer<float, access::read> vfetch_rgb_0 [[texture(32)]]") !=
        std::string::npos);
  CHECK(rgb.msl_source.find("texture_buffer<float, access::read> vfetch_rgb_1 [[texture(33)]]") !=
        std::string::npos);
  CHECK(rgb.msl_source.find("vfetch_rgb_2") == std::string::npos);
  CHECK(rgb.msl_source.find("vfetch_rgb_3") == std::string::npos);
  CHECK(rgb.msl_source.find("access::write") == std::string::npos);
  CHECK(rgb.msl_source.find("vfetch_rgb_0.read(") != std::string::npos);
  CHECK(rgb.msl_source.find("vfetch_rgb_1.read(") != std::string::npos);
  CHECK(rgb.msl_source.find("* 2 + (1)") != std::string::npos);
  CHECK(rgb.msl_source.find("round(") != std::string::npos);
  CHECK(rgb.msl_source.find("ldexp(") != std::string::npos);
  CHECK(rgb.msl_source.find("xenos_vfetch_32_32_32_32_float(guest_ram") != std::string::npos);
  CHECK(rgb.msl_source.find("xenos_vfetch_32_32_32_float(guest_ram") != std::string::npos);

  // Mode B: use_rgb_texture_buffers_vfetch = false preserves 100% raw guest_ram fallback.
  const CompiledShader raw = CompileUcodeToMsl4(dwords, ShaderType::kVertex, EmitOptions{});
  REQUIRE(raw.ok);
  CHECK(raw.rgb_vfetch_bindings.empty());
  CHECK(raw.msl_source.find("texture_buffer") == std::string::npos);
  CHECK(raw.msl_source.find("xenos_vfetch_32_32_32_float(guest_ram") != std::string::npos);

  // Mode C: Pure packed 3-component stream omits raw vfetch helper boilerplate.
  UcodeProgramBuilder pure_rgb_b;
  VertexFetchInstruction pure_vf{};
  pure_vf.src_reg = 0U;
  pure_vf.dst_reg = 1U;
  pure_vf.const_index = 0U;
  pure_vf.format = VertexFormat::k32_32_32Float;
  pure_vf.stride = 3U;
  pure_vf.offset = 0;
  const std::uint32_t p_vf = pure_rgb_b.AddVFetchSlot(pure_vf);
  const std::uint32_t p_exp = pure_rgb_b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kMax,
      .vector_dest = static_cast<std::uint8_t>(export_position),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
  });
  pure_rgb_b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExec,
      .address = p_vf,
      .count = 1U,
      .serialize = MakeFetchSequence(1U, true),
  });
  pure_rgb_b.AddCf(ControlFlowInstruction{.opcode = ControlFlowOpcode::kMarkVsFetchDone});
  pure_rgb_b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kAlloc,
      .alloc_type = AllocType::kPosition,
      .alloc_size = 0U,
  });
  pure_rgb_b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExecEnd,
      .address = p_exp,
      .count = 1U,
  });
  const CompiledShader pure_res =
      CompileUcodeToMsl4(pure_rgb_b.Build(), ShaderType::kVertex, rgb_opts);
  REQUIRE(pure_res.ok);
  REQUIRE(pure_res.rgb_vfetch_bindings.size() == 1U);
  CHECK(pure_res.msl_source.find("xenos_vfetch_32_32_32_float") == std::string::npos);
  CHECK(pure_res.msl_source.find("vfetch_rgb_0.read(") != std::string::npos);
}

TEST_CASE("Phase 5: Apple Silicon Programmable Blending ([[color(n)]]) for 7e3, PWL & 16_EXPAND",
          "[gpu][ucode]") {
  // Build an MRT pixel shader writing oColor0, oColor1, oColor2, oColor3.
  UcodeProgramBuilder ps_b;
  const std::uint32_t s_exp = ps_b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kAdd,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 0U, 0U},
      .src_is_const = {false, true, false},
  });
  ps_b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kMul,
      .vector_dest = 1U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 1U, 0U},
      .src_is_const = {false, true, false},
  });
  ps_b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kAdd,
      .vector_dest = 2U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 2U, 0U},
      .src_is_const = {false, true, false},
  });
  ps_b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kMax,
      .vector_dest = 3U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 0U, 0U},
  });
  ps_b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kAlloc,
      .alloc_type = AllocType::kInterpolators,
      .alloc_size = 0U,
  });
  ps_b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExecEnd,
      .address = s_exp,
      .count = 4U,
  });

  const std::vector<std::uint32_t> ps_dwords = ps_b.Build();

  // Verify PackEdramBlendControl helper & EffectiveEdramBlendMode bounds check.
  const std::uint32_t packed_ctrl = PackEdramBlendControl(true, 6U, 0U, 7U, 1U, 0U, 0U);
  CHECK((packed_ctrl & edram_blend_control_enable_bit) != 0U);
  CHECK((packed_ctrl & 0x1FU) == 6U);
  CHECK(((packed_ctrl >> 8U) & 0x1FU) == 7U);
  CHECK(EmitOptions{}.EffectiveEdramBlendMode(4U) == EdramBlendMode::kNone);

  SECTION("7e3 clamp/quantize with programmable [[color(0)]] Tile Memory read") {
    EmitOptions opts{};
    opts.edram_blend_mode = EdramBlendMode::k7e3ClampQuantize;
    opts.edram_blend_rt_mask = 0x1U;  // RT0 only
    opts.enable_programmable_blend_read = true;
    const CompiledShader res = CompileUcodeToMsl4(ps_dwords, ShaderType::kPixel, opts);
    REQUIRE(res.ok);
    CHECK(res.programmable_blend_rt_mask == 0x1U);
    CHECK(res.msl_source.find("float4 dst_color0 [[color(0)]]") != std::string::npos);
    CHECK(res.msl_source.find("dst_color1") == std::string::npos);
    CHECK(res.msl_source.find("xenos_float32_to_7e3(") != std::string::npos);
    CHECK(res.msl_source.find("xenos_7e3_to_float32(") != std::string::npos);
    CHECK(res.msl_source.find("xenos_quantize_7e3(") != std::string::npos);
    CHECK(res.msl_source.find("xenos_programmable_blend(") != std::string::npos);
    CHECK(res.msl_source.find("out.color0 = xenos_quantize_7e3(xenos_programmable_blend(") !=
          std::string::npos);
  }

  SECTION("PWL gamma with programmable [[color(0)]] linear blend & re-encode") {
    EmitOptions opts{};
    opts.edram_blend_mode = EdramBlendMode::kPwlGamma;
    opts.edram_blend_rt_mask = 0x1U;
    opts.enable_programmable_blend_read = true;
    const CompiledShader res = CompileUcodeToMsl4(ps_dwords, ShaderType::kPixel, opts);
    REQUIRE(res.ok);
    CHECK(res.programmable_blend_rt_mask == 0x1U);
    CHECK(res.msl_source.find("float4 dst_color0 [[color(0)]]") != std::string::npos);
    CHECK(res.msl_source.find("xenos_pwl_encode(") != std::string::npos);
    CHECK(res.msl_source.find("xenos_pwl_decode(dst_color0)") != std::string::npos);
    CHECK(res.msl_source.find("xenos_programmable_blend(") != std::string::npos);
  }

  SECTION("16_EXPAND signed [-32, 32] with programmable [[color(0)]] read") {
    EmitOptions opts{};
    opts.edram_blend_mode = EdramBlendMode::k16Expand;
    opts.edram_blend_rt_mask = 0x1U;
    opts.enable_programmable_blend_read = true;
    const CompiledShader res = CompileUcodeToMsl4(ps_dwords, ShaderType::kPixel, opts);
    REQUIRE(res.ok);
    CHECK(res.programmable_blend_rt_mask == 0x1U);
    CHECK(res.msl_source.find("float4 dst_color0 [[color(0)]]") != std::string::npos);
    CHECK(res.msl_source.find("xenos_clamp_16expand(") != std::string::npos);
  }

  SECTION(
      "Mixed per-RT MRT modes (RT0=7e3, RT1=PWL, RT2=16Expand, RT3=None) with and without read") {
    EmitOptions opts{};
    opts.rt_blend_modes = {
        EdramBlendMode::k7e3ClampQuantize,
        EdramBlendMode::kPwlGamma,
        EdramBlendMode::k16Expand,
        EdramBlendMode::kNone,
    };
    opts.enable_programmable_blend_read = true;
    const CompiledShader mrt_read = CompileUcodeToMsl4(ps_dwords, ShaderType::kPixel, opts);
    REQUIRE(mrt_read.ok);
    CHECK(mrt_read.programmable_blend_rt_mask == 0x7U);
    CHECK(mrt_read.msl_source.find("float4 dst_color0 [[color(0)]]") != std::string::npos);
    CHECK(mrt_read.msl_source.find("float4 dst_color1 [[color(1)]]") != std::string::npos);
    CHECK(mrt_read.msl_source.find("float4 dst_color2 [[color(2)]]") != std::string::npos);
    CHECK(mrt_read.msl_source.find("dst_color3") == std::string::npos);

    // Output-only quantization mode (enable_programmable_blend_read = false).
    opts.enable_programmable_blend_read = false;
    const CompiledShader mrt_quant_only = CompileUcodeToMsl4(ps_dwords, ShaderType::kPixel, opts);
    REQUIRE(mrt_quant_only.ok);
    CHECK(mrt_quant_only.programmable_blend_rt_mask == 0U);
    CHECK(mrt_quant_only.msl_source.find("dst_color0") == std::string::npos);
    CHECK(mrt_quant_only.msl_source.find("xenos_programmable_blend") == std::string::npos);
    CHECK(mrt_quant_only.msl_source.find("out.color0 = xenos_quantize_7e3(out.color0);") !=
          std::string::npos);
    CHECK(mrt_quant_only.msl_source.find("out.color1 = xenos_pwl_encode(out.color1);") !=
          std::string::npos);
    CHECK(mrt_quant_only.msl_source.find("out.color2 = xenos_clamp_16expand(out.color2);") !=
          std::string::npos);
  }
}

TEST_CASE("Optional live games/ retail Xenos shader extraction & MSL 4.1 sweep",
          "[gpu][ucode][live]") {
  const char* games_dir_env = std::getenv("XELLO_LIVE_GAMES_DIR");
  if (games_dir_env == nullptr || games_dir_env[0] == '\0') {
    SUCCEED("XELLO_LIVE_GAMES_DIR not set; skipping optional live retail shader sweep.");
    return;
  }

  const std::filesystem::path games_dir(games_dir_env);
  if (!std::filesystem::exists(games_dir)) {
    SUCCEED("XELLO_LIVE_GAMES_DIR does not exist; skipping optional live retail shader sweep.");
    return;
  }

  std::size_t total_isos_probed = 0U;
  std::size_t total_shaders_extracted = 0U;
  std::size_t total_shaders_compiled = 0U;

  for (const auto& entry : std::filesystem::directory_iterator(games_dir)) {
    if (!entry.is_regular_file() || entry.path().extension() != ".iso") {
      continue;
    }
    ++total_isos_probed;

    auto disc = std::make_unique<xello::vfs::DiscImageDevice>("/Device/Cdrom0", entry.path());
    if (disc->Mount() != xello::vfs::VfsStatus::kSuccess) {
      continue;
    }

    xello::vfs::VfsEntry* xex_entry = disc->ResolvePath("default.xex");
    if (xex_entry == nullptr) {
      continue;
    }
    std::vector<std::byte> xex_bytes;
    if (xex_entry->ReadAll(&xex_bytes) != xello::vfs::VfsStatus::kSuccess) {
      continue;
    }

    xello::memory::Memory mem;
    if (!mem.Initialize()) {
      continue;
    }
    xello::kernel::XexModule xex;
    const auto load_res = xex.LoadFromBuffer("default.xex", xex_bytes, &mem);
    if (!load_res.ok()) {
      continue;
    }

    const std::uint32_t base_addr = xex.base_address();
    const std::uint32_t image_size = xex.image_size();
    const auto* host_ptr = mem.TranslateVirtual(base_addr);
    if (host_ptr == nullptr || image_size == 0U) {
      continue;
    }

    const auto extracted = ExtractXenosShadersFromGuestMemory(
        std::span<const std::uint8_t>(host_ptr, image_size), base_addr, 256U);
    total_shaders_extracted += extracted.size();

    for (const auto& sh : extracted) {
      const CompiledShader compiled = CompileUcodeToMsl4(sh.ucode_dwords, sh.shader_type);
      CHECK(compiled.ok);
      if (compiled.ok) {
        CHECK_FALSE(compiled.msl_source.empty());
        ++total_shaders_compiled;
      }
    }
    xex.Unload(mem);
  }

  CHECK(total_isos_probed > 0U);
  CHECK(total_shaders_compiled == total_shaders_extracted);
}

TEST_CASE("Phase 7: Zero-copy UMA memexport analysis, stream descriptors & MSL 4.1 lowering",
          "[gpu][ucode]") {
  SECTION("MemExportFormatDwordCount, PackMemExportStreamConstant & ComputeMemExportDirtyRange") {
    CHECK(MemExportFormatDwordCount(MemExportFormat::k_8_8_8_8) == 1U);
    CHECK(MemExportFormatDwordCount(MemExportFormat::k_2_10_10_10) == 1U);
    CHECK(MemExportFormatDwordCount(MemExportFormat::k_10_11_11) == 1U);
    CHECK(MemExportFormatDwordCount(MemExportFormat::k_11_11_10) == 1U);
    CHECK(MemExportFormatDwordCount(MemExportFormat::k_16_16) == 1U);
    CHECK(MemExportFormatDwordCount(MemExportFormat::k_16_16_FLOAT) == 1U);
    CHECK(MemExportFormatDwordCount(MemExportFormat::k_32_FLOAT) == 1U);
    CHECK(MemExportFormatDwordCount(MemExportFormat::k_16_16_16_16) == 2U);
    CHECK(MemExportFormatDwordCount(MemExportFormat::k_16_16_16_16_FLOAT) == 2U);
    CHECK(MemExportFormatDwordCount(MemExportFormat::k_32_32_FLOAT) == 2U);
    CHECK(MemExportFormatDwordCount(MemExportFormat::k_32_32_32_FLOAT) == 3U);
    CHECK(MemExportFormatDwordCount(MemExportFormat::k_32_32_32_32_FLOAT) == 4U);
    CHECK(MemExportFormatDwordCount(MemExportFormat::kUndefined) == 4U);

    const std::array<MemExportFormat, 7U> formats = {
        MemExportFormat::k_32_32_32_32_FLOAT, MemExportFormat::k_32_32_FLOAT,
        MemExportFormat::k_32_FLOAT,          MemExportFormat::k_16_16_16_16_FLOAT,
        MemExportFormat::k_8_8_8_8,           MemExportFormat::k_2_10_10_10,
        MemExportFormat::k_10_11_11,
    };
    const std::array<Endian, 4U> endians = {
        Endian::kNone,
        Endian::k8in16,
        Endian::k8in32,
        Endian::k16in32,
    };

    for (std::size_t i = 0U; i < formats.size(); ++i) {
      MemExportStreamDesc desc{};
      desc.base_address_bytes = 0x00100000U + static_cast<std::uint32_t>(i) * 0x4000U;
      desc.max_elements = 256U;
      desc.format = formats[i];
      desc.endian = endians[i % endians.size()];
      desc.is_signed = (i % 2U) == 1U;
      desc.is_normalized = (i % 3U) != 0U;
      desc.swap_rb = (formats[i] == MemExportFormat::k_8_8_8_8);
      desc.exp_adjust = -2;

      const auto packed = PackMemExportStreamConstant(desc);
      CHECK(packed[0] == (desc.base_address_bytes >> 2U));
      CHECK(packed[1] == 256U);
      CHECK((packed[2] & 0x3FU) == static_cast<std::uint32_t>(desc.format));
      CHECK(((packed[2] >> 6U) & 0x3U) == static_cast<std::uint32_t>(desc.endian));
      CHECK((((packed[2] >> 8U) & 0x1U) != 0U) == desc.is_signed);
      CHECK((((packed[2] >> 9U) & 0x1U) != 0U) == desc.is_normalized);
      CHECK((((packed[2] >> 10U) & 0x1U) != 0U) == desc.swap_rb);
      CHECK(static_cast<std::int8_t>(packed[3] & 0xFFU) == -2);

      const auto dirty = ComputeMemExportDirtyRange(packed, static_cast<std::uint8_t>(i & 3U));
      CHECK(dirty.physical_base_bytes == desc.base_address_bytes);
      CHECK(dirty.size_bytes == 256U * MemExportFormatDwordCount(formats[i]) * 4U);
    }

    // Zero max_elements disables range cleanly; near-512 MiB base clamps size to UMA limit.
    const auto disabled = PackMemExportStreamConstant(
        MemExportStreamDesc{.base_address_bytes = 0x00020000U, .max_elements = 0U});
    CHECK(ComputeMemExportDirtyRange(disabled, 0U).size_bytes == 0U);

    const auto near_end = PackMemExportStreamConstant(MemExportStreamDesc{
        .base_address_bytes = (512U * 1024U * 1024U) - 64U,
        .max_elements = 1024U,
        .format = MemExportFormat::k_32_32_32_32_FLOAT,
        .element_stride_dwords = 8U,
    });
    const auto clamped = ComputeMemExportDirtyRange(near_end, 2U);
    CHECK(clamped.stream_index == 2U);
    CHECK(clamped.size_bytes == 64U);
  }

  SECTION("Multi-stream VS memexport (eA + eM0..eM4, reversed eM-before-eA, reuse & loop commit)") {
    UcodeProgramBuilder b;

    // Stream 0 (c10): eA then eM0..eM4 (including scalar eM4).
    const std::uint32_t s0 = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = static_cast<std::uint8_t>(export_mem_addr),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 10U, 0U},
        .src_is_const = {false, true, false},
    });
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = static_cast<std::uint8_t>(export_mem_data_first + 0U),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {1U, 1U, 0U},
        .src_is_const = {true, true, false},
    });
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = static_cast<std::uint8_t>(export_mem_data_first + 1U),
        .vector_write_mask = 0x3U,
        .export_data = true,
        .src_reg = {2U, 2U, 0U},
        .src_is_const = {true, true, false},
    });
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = static_cast<std::uint8_t>(export_mem_data_first + 2U),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {3U, 3U, 0U},
        .src_is_const = {true, true, false},
    });
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = static_cast<std::uint8_t>(export_mem_data_first + 3U),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {4U, 4U, 0U},
        .src_is_const = {true, true, false},
    });
    b.AddAluSlot(AluInstruction{
        .scalar_opc = AluScalarOpcode::kAdds,
        .vector_dest = static_cast<std::uint8_t>(export_mem_data_last),
        .vector_write_mask = 0x0U,
        .scalar_dest = static_cast<std::uint8_t>(export_mem_data_last),
        .scalar_write_mask = 0x1U,
        .export_data = true,
        .src_reg = {0U, 0U, 5U},
        .src_is_const = {false, false, true},
    });

    // Stream 1 (c11): eM0 written BEFORE eA (tests backpatching + buffered flush).
    const std::uint32_t s1 = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = static_cast<std::uint8_t>(export_mem_data_first),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {6U, 6U, 0U},
        .src_is_const = {true, true, false},
    });
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = static_cast<std::uint8_t>(export_mem_addr),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 11U, 0U},
        .src_is_const = {false, true, false},
    });

    // Stream 0 reused (c10 again -> must deduplicate to stream 0).
    const std::uint32_t s0_reuse = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = static_cast<std::uint8_t>(export_mem_addr),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 10U, 0U},
        .src_is_const = {false, true, false},
    });
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = static_cast<std::uint8_t>(export_mem_data_first),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {7U, 7U, 0U},
        .src_is_const = {true, true, false},
    });

    // Stream 2 (pure GPR eA, no float const) and Stream 3 inside loop (c13).
    const std::uint32_t s2 = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = static_cast<std::uint8_t>(export_mem_addr),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = static_cast<std::uint8_t>(export_mem_data_first + 1U),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {8U, 8U, 0U},
        .src_is_const = {true, true, false},
    });

    const std::uint32_t s3 = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = static_cast<std::uint8_t>(export_mem_data_first),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 9U, 0U},
        .src_is_const = {false, true, false},
    });
    b.AddAluSlot(AluInstruction{
        .scalar_opc = AluScalarOpcode::kAdds,
        .vector_dest = static_cast<std::uint8_t>(export_mem_addr),
        .vector_write_mask = 0x0U,
        .scalar_dest = static_cast<std::uint8_t>(export_mem_addr),
        .scalar_write_mask = 0x1U,
        .export_data = true,
        .src_reg = {0U, 0U, 13U},
        .src_is_const = {false, false, true},
    });

    // Final position export.
    const std::uint32_t s_pos = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = static_cast<std::uint8_t>(export_position),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });

    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kMemory,
        .alloc_size = 4U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s0,
        .count = 6U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kMemory,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s1,
        .count = 2U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kMemory,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s0_reuse,
        .count = 2U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kMemory,
        .alloc_size = 1U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s2,
        .count = 2U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kMemory,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kLoopStart,
        .addressing_mode = AddressingMode::kAbsolute,
        .address = 12U,
        .loop_id = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s3,
        .count = 2U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kLoopEnd,
        .addressing_mode = AddressingMode::kAbsolute,
        .address = 10U,
        .loop_id = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kPosition,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s_pos,
        .count = 1U,
    });

    const std::vector<std::uint32_t> dwords = b.Build();
    const CompiledShader res = CompileUcodeToMsl4(dwords, ShaderType::kVertex);
    REQUIRE(res.ok);

    const ShaderAnalysis& meta = res.ir_module.metadata;
    CHECK(meta.uses_memexport);
    CHECK(meta.writes_memexport_addr);
    CHECK(meta.memexport_stream_mask == 0x0FU);
    CHECK(meta.memexport_data_mask == 0x1FU);
    CHECK(meta.memexport_alloc_count == 5U);
    CHECK(meta.UsesMemExportStream(0U));
    CHECK(meta.UsesMemExportStream(1U));
    CHECK(meta.UsesMemExportStream(2U));
    CHECK(meta.UsesMemExportStream(3U));
    CHECK_FALSE(meta.UsesMemExportStream(4U));
    for (std::uint32_t m = 0U; m < 5U; ++m) {
      CHECK(meta.WritesMemExportDataReg(m));
    }
    CHECK_FALSE(meta.WritesMemExportDataReg(5U));
    CHECK(meta.memexport_stream_data_masks[0] == 0x1FU);
    CHECK(meta.memexport_stream_data_masks[1] == 0x01U);
    CHECK(meta.memexport_stream_data_masks[2] == 0x02U);
    CHECK(meta.memexport_stream_data_masks[3] == 0x01U);
    CHECK(meta.memexport_stream_const_indices[0] == 10);
    CHECK(meta.memexport_stream_const_indices[1] == 11);
    CHECK(meta.memexport_stream_const_indices[2] == -1);
    CHECK(meta.memexport_stream_const_indices[3] == 13);

    const std::string ir_dump = DumpShaderIr(res.ir_module);
    CHECK(ir_dump.find("export eA[stream=0, c=10]") != std::string::npos);
    CHECK(ir_dump.find("export eM4[stream=0]") != std::string::npos);
    CHECK(ir_dump.find("export eA[stream=1, c=11]") != std::string::npos);
    CHECK(ir_dump.find("memexport_commit stream=0") != std::string::npos);

    CHECK(res.memexport_info.active);
    CHECK(res.memexport_info.requires_device_alias_barrier);
    CHECK(res.memexport_info.requires_shared_event_signal);
    CHECK(res.memexport_info.stream_mask == 0x0FU);
    CHECK(res.memexport_info.data_register_mask == 0x1FU);
    CHECK(res.memexport_info.stream_const_indices[0] == 10);
    CHECK(res.memexport_info.stream_const_indices[1] == 11);

    CHECK(res.msl_source.find("uint4 memexport_streams[4];") != std::string::npos);
    CHECK(res.msl_source.find("device uint* guest_ram [[buffer(3)]]") != std::string::npos);
    CHECK(res.msl_source.find("xenos_memexport_decode_index(") != std::string::npos);
    CHECK(res.msl_source.find("xenos_memexport_write(") != std::string::npos);
    CHECK(res.msl_source.find("xenos_memexport_flush(") != std::string::npos);
    CHECK(res.msl_source.find("if (elem_idx < elem_base || elem_idx >= max_elements)") !=
          std::string::npos);
    CHECK(res.msl_source.find("word_offset64 + ulong(dwords) > 0x08000000ul") != std::string::npos);
    CHECK(res.msl_source.find("case 0x24u:") != std::string::npos);
    CHECK(res.msl_source.find("case 0x25u:") != std::string::npos);
    CHECK(res.msl_source.find("case 0x20u:") != std::string::npos);
    CHECK(res.msl_source.find("case 0x06u:") != std::string::npos);
    CHECK(res.msl_source.find("case 0x07u:") != std::string::npos);
    CHECK(res.msl_source.find("case 0x10u:") != std::string::npos);

    // Explicitly disabling memexport keeps guest_ram read-only and suppresses scatter-writes.
    MslEmitOptions disabled_opts{};
    disabled_opts.enable_memexport = false;
    const CompiledShader suppressed =
        CompileUcodeToMsl4(dwords, ShaderType::kVertex, disabled_opts);
    REQUIRE(suppressed.ok);
    CHECK_FALSE(suppressed.memexport_info.active);
    CHECK_FALSE(suppressed.memexport_info.requires_device_alias_barrier);
    CHECK(suppressed.msl_source.find("device const uint* guest_ram [[buffer(3)]]") !=
          std::string::npos);
    CHECK(suppressed.msl_source.find("xenos_memexport_write(") == std::string::npos);

    // Compute memexport mode (rasterization-disabled vertex memexport via
    // MTL4ComputeCommandEncoder).
    MslEmitOptions cs_opts{};
    cs_opts.compute_memexport_mode = true;
    const CompiledShader cs_res = CompileUcodeToMsl4(dwords, ShaderType::kVertex, cs_opts);
    REQUIRE(cs_res.ok);
    CHECK(cs_res.is_compute_memexport);
    CHECK_FALSE(cs_res.is_rasterization_disabled_memexport);
    CHECK(cs_res.entry_point_name == "xenos_cs_memexport_main");
    CHECK(cs_res.memexport_info.active);
    CHECK(cs_res.msl_source.find("kernel void xenos_cs_memexport_main(") != std::string::npos);
    CHECK(cs_res.msl_source.find("uint vertex_id [[thread_position_in_grid]]") !=
          std::string::npos);
    CHECK(cs_res.msl_source.find("device uint* guest_ram [[buffer(3)]]") != std::string::npos);
    CHECK(cs_res.msl_source.find("[[position") == std::string::npos);

    // Rasterization-disabled render-pass VS memexport mode (Apple M6 AGX G18G
    // requires `vertex void` whenever rasterizationEnabled == NO, with zero writable-resource
    // warnings).
    MslEmitOptions void_vs_opts{};
    void_vs_opts.rasterization_disabled_memexport = true;
    const CompiledShader void_vs = CompileUcodeToMsl4(dwords, ShaderType::kVertex, void_vs_opts);
    REQUIRE(void_vs.ok);
    CHECK(void_vs.is_rasterization_disabled_memexport);
    CHECK_FALSE(void_vs.is_compute_memexport);
    CHECK(void_vs.entry_point_name == "xenos_vs_memexport_main");
    CHECK(void_vs.memexport_info.active);
    CHECK(void_vs.msl_source.find("vertex void xenos_vs_memexport_main(") != std::string::npos);
    CHECK(void_vs.msl_source.find("uint vertex_id [[vertex_id]],") != std::string::npos);
    CHECK(void_vs.msl_source.find("uint instance_id [[instance_id]],") != std::string::npos);
    CHECK(void_vs.msl_source.find("device uint* guest_ram [[buffer(3)]]") != std::string::npos);
    CHECK(void_vs.msl_source.find("[[position") == std::string::npos);
    CHECK(void_vs.msl_source.find("return out;") == std::string::npos);
  }

  SECTION("Multi-constant eA detection (mad eA, r0, cStride, cStream & add eA, cOff, cStream)") {
    UcodeProgramBuilder b;
    // Slot 0: mad eA, r0.xxxx, c[0], c[12] -> must identify trailing c[12] as stream 0 constant!
    const std::uint8_t swiz_xxxx = EncodeAluSwizzle(
        {SwizzleChannel::kX, SwizzleChannel::kX, SwizzleChannel::kX, SwizzleChannel::kX});
    CHECK(swiz_xxxx == 0x6CU);
    const std::uint32_t s_mad = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMulAdd,
        .vector_dest = static_cast<std::uint8_t>(export_mem_addr),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 12U},
        .src_is_const = {false, true, true},
        .src_swiz = {swiz_xxxx, 0x00U, 0x00U},
    });
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = static_cast<std::uint8_t>(export_mem_data_first),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {1U, 1U, 0U},
        .src_is_const = {true, true, false},
    });
    // Slot 2: add eA, c[0], c[15] (two float constants) -> must identify c[15] as stream 1!
    const std::uint32_t s_add2c = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = static_cast<std::uint8_t>(export_mem_addr),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 15U, 0U},
        .src_is_const = {true, true, false},
    });
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = static_cast<std::uint8_t>(export_mem_data_first),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {2U, 2U, 0U},
        .src_is_const = {true, true, false},
    });

    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kMemory,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s_mad,
        .count = 2U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kMemory,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s_add2c,
        .count = 2U,
    });

    const CompiledShader res = CompileUcodeToMsl4(b.Build(), ShaderType::kVertex);
    REQUIRE(res.ok);
    CHECK(res.memexport_info.active);
    CHECK(res.memexport_info.stream_mask == 0x03U);
    CHECK(res.memexport_info.stream_const_indices[0] == 12);
    CHECK(res.memexport_info.stream_const_indices[1] == 15);
    CHECK(res.msl_source.find("r[0].xxxx") != std::string::npos);
  }

  SECTION("Pixel shader memexport with subroutine call and invalid compute_memexport_mode guard") {
    UcodeProgramBuilder ps_b;
    const std::uint32_t s_color = ps_b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });
    const std::uint32_t s_sub = ps_b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = static_cast<std::uint8_t>(export_mem_addr),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 4U, 0U},
        .src_is_const = {false, true, false},
    });
    ps_b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = static_cast<std::uint8_t>(export_mem_data_first),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });

    ps_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kCondCall,
        .address = 3U,
        .is_unconditional = true,
    });
    ps_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    ps_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s_color,
        .count = 1U,
    });
    ps_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kMemory,
        .alloc_size = 0U,
    });
    ps_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s_sub,
        .count = 2U,
    });
    ps_b.AddCf(ControlFlowInstruction{.opcode = ControlFlowOpcode::kReturn});

    const std::vector<std::uint32_t> ps_dwords = ps_b.Build();
    const CompiledShader ps_res = CompileUcodeToMsl4(ps_dwords, ShaderType::kPixel);
    REQUIRE(ps_res.ok);
    CHECK(ps_res.ir_module.metadata.uses_memexport);
    CHECK(ps_res.ir_module.metadata.uses_subroutines);
    CHECK(ps_res.memexport_info.active);
    CHECK(ps_res.msl_source.find("device uint* guest_ram [[buffer(3)]]") != std::string::npos);
    CHECK(ps_res.msl_source.find("thread float4* memexport_data") != std::string::npos);
    CHECK(ps_res.msl_source.find("xenos_memexport_flush(") != std::string::npos);

    MslEmitOptions invalid_cs{};
    invalid_cs.compute_memexport_mode = true;
    const CompiledShader bad_cs = CompileUcodeToMsl4(ps_dwords, ShaderType::kPixel, invalid_cs);
    CHECK_FALSE(bad_cs.ok);
    CHECK_FALSE(bad_cs.error.empty());

    MslEmitOptions invalid_void_vs{};
    invalid_void_vs.rasterization_disabled_memexport = true;
    const CompiledShader bad_void_vs =
        CompileUcodeToMsl4(ps_dwords, ShaderType::kPixel, invalid_void_vs);
    CHECK_FALSE(bad_void_vs.ok);
    CHECK_FALSE(bad_void_vs.error.empty());
  }
}

TEST_CASE("Phase 7: Tessellation domain-evaluation mode & Tier-B ROV fragment mode",
          "[gpu][ucode]") {
  SECTION("Vertex shader lowered to tessellation domain helper (mesh & compute tess+memexport)") {
    UcodeProgramBuilder vs_b;

    VertexFetchInstruction vf{};
    vf.src_reg = 0U;
    vf.dst_reg = 1U;
    vf.const_index = 0U;
    vf.format = VertexFormat::k32_32_32Float;
    vf.stride = 3U;
    vf.offset = 0;
    const std::uint32_t s_vf = vs_b.AddVFetchSlot(vf);

    TextureFetchInstruction tf{};
    tf.opcode = FetchOpcode::kTextureFetch;
    tf.src_reg = 0U;
    tf.dst_reg = 2U;
    tf.const_index = 0U;
    tf.dimension = TextureDimension::k2D;
    vs_b.AddTFetchSlot(tf);

    const std::uint32_t s_alu = vs_b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .scalar_opc = AluScalarOpcode::kAdds,
        .vector_dest = static_cast<std::uint8_t>(export_position),
        .vector_write_mask = 0xFU,
        .scalar_dest = static_cast<std::uint8_t>(export_point_size),
        .scalar_write_mask = 0x1U,
        .export_data = true,
        .src_reg = {1U, 2U, 0U},
    });
    vs_b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,  // oInterp0
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });
    const std::uint32_t s_mem = vs_b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = static_cast<std::uint8_t>(export_mem_addr),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 2U, 0U},
        .src_is_const = {false, true, false},
    });
    vs_b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = static_cast<std::uint8_t>(export_mem_data_first),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {1U, 1U, 0U},
    });

    vs_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s_vf,
        .count = 2U,
        .serialize = MakeFetchSequence(2U, true),
    });
    vs_b.AddCf(ControlFlowInstruction{.opcode = ControlFlowOpcode::kMarkVsFetchDone});
    vs_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kPosition,
        .alloc_size = 0U,
    });
    vs_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s_alu,
        .count = 1U,
    });
    vs_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    vs_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s_alu + 1U,
        .count = 1U,
    });
    vs_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kMemory,
        .alloc_size = 0U,
    });
    vs_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s_mem,
        .count = 2U,
    });

    const std::vector<std::uint32_t> vs_dwords = vs_b.Build();

    MslEmitOptions dom_opts{};
    dom_opts.tessellation_domain_mode = true;
    dom_opts.use_rgb_texture_buffers_vfetch = true;
    const CompiledShader dom = CompileUcodeToMsl4(vs_dwords, ShaderType::kVertex, dom_opts);
    REQUIRE(dom.ok);
    CHECK(dom.is_tessellation_domain);
    CHECK_FALSE(dom.is_compute_memexport);
    CHECK(dom.entry_point_name == "xenos_domain_eval");
    CHECK(dom.memexport_info.active);
    CHECK(dom.msl_source.find("struct XelloDomainVertexOut {") != std::string::npos);
    CHECK(dom.msl_source.find("inline XelloDomainVertexOut xenos_domain_eval(") !=
          std::string::npos);
    CHECK(dom.msl_source.find("float3 domain_uvw,") != std::string::npos);
    CHECK(dom.msl_source.find("float4 domain_indices,") != std::string::npos);
    CHECK(dom.msl_source.find("r[0] = float4(domain_uvw.x, domain_uvw.y, domain_uvw.z, 0.0f);") !=
          std::string::npos);
    CHECK(dom.msl_source.find("r[1] = domain_indices;") != std::string::npos);
    CHECK(dom.msl_source.find("device uint* guest_ram,") != std::string::npos);
    CHECK(dom.msl_source.find("texture_buffer<float, access::read> vfetch_rgb_0") !=
          std::string::npos);
    CHECK(dom.msl_source.find("[[position") == std::string::npos);

    // Combined tessellation domain + compute memexport wrapper.
    MslEmitOptions dom_cs_opts = dom_opts;
    dom_cs_opts.compute_memexport_mode = true;
    dom_cs_opts.entry_point_name = "tess_memexport_kernel";
    const CompiledShader dom_cs = CompileUcodeToMsl4(vs_dwords, ShaderType::kVertex, dom_cs_opts);
    REQUIRE(dom_cs.ok);
    CHECK(dom_cs.is_tessellation_domain);
    CHECK(dom_cs.is_compute_memexport);
    CHECK(dom_cs.msl_source.find("inline XelloDomainVertexOut xenos_domain_eval(") !=
          std::string::npos);
    CHECK(dom_cs.msl_source.find("kernel void tess_memexport_kernel(") != std::string::npos);
    CHECK(dom_cs.msl_source.find("(void)xenos_domain_eval(dom_r0, dom_idx,") != std::string::npos);

    // Invalid: rov_edram_mode on vertex shader fails cleanly.
    MslEmitOptions bad_rov{};
    bad_rov.rov_edram_mode = true;
    const CompiledShader bad_rov_res = CompileUcodeToMsl4(vs_dwords, ShaderType::kVertex, bad_rov);
    CHECK_FALSE(bad_rov_res.ok);
    CHECK_FALSE(bad_rov_res.error.empty());
  }

  SECTION("Pixel shader lowered to Tier-B Bit-Exact ROV Output-Merger (MRT + depth + kill + sub)") {
    UcodeProgramBuilder ps_b;

    const std::uint32_t s_body = ps_b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 1U, 0U},
        .src_is_const = {false, true, false},
    });
    ps_b.AddAluSlot(AluInstruction{
        .scalar_opc = AluScalarOpcode::kAdds,
        .vector_dest = static_cast<std::uint8_t>(export_depth),
        .vector_write_mask = 0x0U,
        .scalar_dest = static_cast<std::uint8_t>(export_depth),
        .scalar_write_mask = 0x1U,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
        .src_is_const = {false, false, false},
    });
    ps_b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMul,
        .vector_dest = 1U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 2U, 0U},
        .src_is_const = {false, true, false},
    });
    ps_b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 2U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });
    ps_b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 3U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });

    const std::uint32_t s_kill_sub = ps_b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kKillGt,
        .src_reg = {0U, 3U, 0U},
        .src_is_const = {false, true, false},
    });

    ps_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kCondCall,
        .address = 3U,
        .is_unconditional = true,
    });
    ps_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 3U,
    });
    ps_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s_body,
        .count = 5U,
    });
    ps_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s_kill_sub,
        .count = 1U,
    });
    ps_b.AddCf(ControlFlowInstruction{.opcode = ControlFlowOpcode::kReturn});

    const std::vector<std::uint32_t> ps_dwords = ps_b.Build();

    MslEmitOptions rov_opts{};
    rov_opts.rov_edram_mode = true;
    const CompiledShader rov = CompileUcodeToMsl4(ps_dwords, ShaderType::kPixel, rov_opts);
    REQUIRE(rov.ok);
    CHECK(rov.uses_rov_edram);
    CHECK(rov.entry_point_name == "xenos_ps_rov_main");
    CHECK(rov.programmable_blend_rt_mask == 0U);
    CHECK(rov.msl_source.find("fragment void xenos_ps_rov_main(") != std::string::npos);
    CHECK(rov.msl_source.find("uint sample_mask_in [[sample_mask]],") != std::string::npos);
    CHECK(rov.msl_source.find("constant XelloRovOmParams& rov_params [[buffer(4)]],") !=
          std::string::npos);
    CHECK(
        rov.msl_source.find("device uint* edram_rov_buffer [[buffer(5), raster_order_group(0)]]") !=
        std::string::npos);
    CHECK(rov.msl_source.find("XELLO_ROV_OM_HELPER_DEFINED") != std::string::npos);
    CHECK(rov.msl_source.find("edram_rov_buffer[cw] = packed.x;") != std::string::npos);
    CHECK(rov.msl_source.find("inline uint xenos_rov_edram_om_commit(") == std::string::npos);
    CHECK(rov.msl_source.find("out.color_written_mask |= 1u;") != std::string::npos);
    CHECK(rov.msl_source.find("out.color_written_mask |= 8u;") != std::string::npos);
    CHECK(rov.msl_source.find("out.writes_depth = true;") != std::string::npos);
    CHECK(rov.msl_source.find("out.killed = true; discard_fragment(); return;") !=
          std::string::npos);
    CHECK(rov.msl_source.find("if (out.killed) { return; }") != std::string::npos);
    CHECK(rov.msl_source.find("[[color(0)]]") == std::string::npos);
    CHECK(rov.msl_source.find("[[depth(any)]]") == std::string::npos);
    // 32-bpp eDRAM layout for k_2_10_10_10_AS_16_16_16_16 (10) & k_2_10_10_10_FLOAT_AS_16_16_16_16
    // (12); only 5/7/15 are 64-bpp and double pitch_tiles.
    CHECK(rov.msl_source.find("return fmt == 5u || fmt == 7u || fmt == 15u;") != std::string::npos);
    CHECK(rov.msl_source.find("case 2u:\n    case 10u:") != std::string::npos);
    CHECK(rov.msl_source.find("case 3u:\n    case 12u:") != std::string::npos);
    CHECK(rov.msl_source.find("const uint pitch_32 = rov_params.edram_pitch_tiles & 0xFFFFu;") !=
          std::string::npos);
    CHECK(rov.msl_source.find("const uint pitch_64_raw = rov_params.edram_pitch_tiles >> 16u;") !=
          std::string::npos);

    // Invalid: tessellation_domain_mode on pixel shader fails cleanly.
    MslEmitOptions bad_dom{};
    bad_dom.tessellation_domain_mode = true;
    const CompiledShader bad_dom_res = CompileUcodeToMsl4(ps_dwords, ShaderType::kPixel, bad_dom);
    CHECK_FALSE(bad_dom_res.ok);
    CHECK_FALSE(bad_dom_res.error.empty());
  }
}

TEST_CASE("Phase 7: AAA TitleID profiles/ & patches/ database validation",
          "[gpu][ucode][runtime]") {
  const std::filesystem::path repo_root = std::filesystem::path(__FILE__)
                                              .parent_path()
                                              .parent_path()
                                              .parent_path()
                                              .parent_path()
                                              .parent_path();
  const std::filesystem::path profiles_dir = repo_root / "profiles";
  const std::filesystem::path patches_dir = repo_root / "patches";

  REQUIRE(std::filesystem::exists(profiles_dir));
  REQUIRE(std::filesystem::is_directory(profiles_dir));

  const std::array<std::uint32_t, 11U> expected_title_ids = {
      0x4D530919U,  // Halo 4
      0x4D530910U,  // Forza Motorsport 4
      0x394F07D4U,  // Diablo III: Reaper of Souls
      0x434307D4U,  // Resident Evil 5
      0x43430840U,  // Resident Evil: Revelations 2
      0x545407F8U,  // Midnight Club: Los Angeles
      0x4D5307E6U,  // Halo 3
      0x4D5307D5U,  // Gears of War
      0x4D53082DU,  // Gears of War 2
      0x5454082BU,  // Red Dead Redemption
      0x4D5307F2U,  // Viva Pinata
  };

  for (const std::uint32_t tid : expected_title_ids) {
    const auto loaded = xello::runtime::TitleProfile::LoadForTitle(profiles_dir, tid);
    INFO("Profile TitleID: " << xello::runtime::TitleProfile::FormatTitleId(tid)
                             << " error: " << loaded.error_message);
    REQUIRE(loaded.ok);
    CHECK(loaded.profile.title_id == tid);
    CHECK_FALSE(loaded.profile.title_name.empty());
    CHECK_FALSE(loaded.profile.notes.empty());
  }

  std::size_t toml_count = 0U;
  for (const auto& entry : std::filesystem::directory_iterator(profiles_dir)) {
    if (!entry.is_regular_file() || entry.path().extension() != ".toml") {
      continue;
    }
    ++toml_count;

    const auto loaded = xello::runtime::TitleProfile::LoadFromFile(entry.path());
    INFO("Validating profile file: " << entry.path().string()
                                     << " error: " << loaded.error_message);
    REQUIRE(loaded.ok);
    CHECK(loaded.profile.title_id != 0U);
    CHECK_FALSE(loaded.profile.title_name.empty());

    const auto stem_tid = xello::runtime::TitleProfile::ParseTitleId(entry.path().stem().string());
    REQUIRE(stem_tid.has_value());
    CHECK(*stem_tid == loaded.profile.title_id);
  }
  CHECK(toml_count >= expected_title_ids.size());

  // Validate patches/ directory (README.md + declarative example_homebrew.patch.toml).
  REQUIRE(std::filesystem::exists(patches_dir / "README.md"));
  xello::runtime::Patcher patcher;
  const auto patch_dir_res = patcher.LoadDirectory(patches_dir);
  REQUIRE(patch_dir_res.ok);
  CHECK(patch_dir_res.files_failed == 0U);
  CHECK(patch_dir_res.files_loaded >= 1U);
  CHECK(patch_dir_res.patches_loaded >= 1U);
  for (const auto& pf : patcher.patch_files()) {
    for (const auto& p : pf.patches) {
      CHECK_FALSE(p.is_enabled);
    }
  }
}

namespace {

// Exact C++ mirror of emitted MSL `xenos_cube(a, b)` for round-trip verification.
std::array<float, 4U> RefXenosCube(const std::array<float, 4U>& a,
                                   const std::array<float, 4U>& b) noexcept {
  const float ax = std::fabs(a[2]);
  const float ay = std::fabs(a[3]);
  const float az = std::fabs(a[0]);
  if (az >= ax && az >= ay) {
    const float face = (a[0] < 0.0F) ? 5.0F : 4.0F;
    const float sc = (a[0] < 0.0F) ? -b[1] : b[1];
    return {-b[0], sc, 2.0F * a[0], face};
  }
  if (ay >= ax) {
    const float face = (a[3] < 0.0F) ? 3.0F : 2.0F;
    const float tc = (a[3] < 0.0F) ? -b[2] : b[2];
    return {tc, b[1], 2.0F * a[3], face};
  }
  const float face = (a[2] < 0.0F) ? 1.0F : 0.0F;
  const float sc = (a[2] < 0.0F) ? b[2] : -b[2];
  return {-b[0], sc, 2.0F * a[2], face};
}

// Exact C++ mirror of emitted MSL `xenos_cube_face_uv_to_dir(s_biased, t_biased, face_id)`.
std::array<float, 3U> RefXenosCubeFaceUvToDir(float s_biased, float t_biased,
                                              float face_id) noexcept {
  const float u = (s_biased - 1.5F) * 2.0F;
  const float v = (t_biased - 1.5F) * 2.0F;
  const float safe_face = std::isfinite(face_id) ? face_id : 0.0F;
  const auto face =
      static_cast<std::uint32_t>(std::clamp(std::floor(safe_face + 0.5F), 0.0F, 5.0F));
  switch (face) {
    case 0U:
      return {1.0F, -v, -u};
    case 1U:
      return {-1.0F, -v, u};
    case 2U:
      return {u, 1.0F, v};
    case 3U:
      return {u, -1.0F, -v};
    case 4U:
      return {u, -v, 1.0F};
    default:
      return {-u, -v, -1.0F};
  }
}

// Exact C++ mirror of emitted inline ROV `xenos_rov_float32_to_20e4` / `xenos_rov_20e4_to_float32`.
std::uint32_t RefInlineRovFloat32To20e4(float x, bool round_nearest_even) noexcept {
  const float pos = (x > 0.0F) ? x : 0.0F;
  const float c = std::clamp(pos, 0.0F, std::bit_cast<float>(0x3FFFFFF8U));
  const auto bits = std::bit_cast<std::uint32_t>(c);
  if (bits < 0x38800000U) {
    const float scaled = c * std::bit_cast<float>(0x50800000U);
    return static_cast<std::uint32_t>(round_nearest_even ? std::nearbyint(scaled)
                                                         : std::trunc(scaled));
  }
  const std::uint32_t shifted = bits - 0x38000000U;
  return round_nearest_even ? ((shifted + 3U + ((shifted >> 3U) & 1U)) >> 3U) : (shifted >> 3U);
}

float RefInlineRov20e4ToFloat32(std::uint32_t bits24) noexcept {
  const std::uint32_t d24 = bits24 & 0xFFFFFFU;
  const float sub_val = static_cast<float>(d24) * std::bit_cast<float>(0x2E800000U);
  const float norm_val = std::bit_cast<float>((d24 + 0x07000000U) << 3U);
  return (d24 < 0x100000U) ? sub_val : norm_val;
}

// Exact C++ mirror of emitted inline ROV `xenos_rov_sample_word_offset`.
std::uint32_t RefInlineRovSampleWordOffset(std::uint32_t px, std::uint32_t py,
                                           std::uint32_t sample_idx, std::uint32_t edram_base,
                                           std::uint32_t pitch_tiles, std::uint32_t msaa_samples,
                                           bool is_64bpp, bool swap_depth_columns) noexcept {
  const std::uint32_t msaa = std::min(msaa_samples, 2U);
  const std::uint32_t w_shift = 2U - ((msaa == 2U) ? 1U : 0U) - (is_64bpp ? 1U : 0U);
  const std::uint32_t tile_w = 20U << w_shift;
  const std::uint32_t tile_x = (px / 20U) >> w_shift;
  const std::uint32_t local_px = px - (tile_x * tile_w);
  const std::uint32_t h_shift = (msaa == 0U) ? 4U : 3U;
  const std::uint32_t tile_y = py >> h_shift;
  const std::uint32_t local_py = py & ((1U << h_shift) - 1U);
  const std::uint32_t tile_idx = (edram_base + tile_y * pitch_tiles + tile_x) & 0x7FFU;
  const std::uint32_t msaa_x_scale = (msaa == 2U) ? 2U : 1U;
  const std::uint32_t msaa_y_scale = (msaa == 0U) ? 1U : 2U;
  const std::uint32_t sub_x = (msaa == 2U) ? ((sample_idx >> 1U) & 1U) : 0U;
  const std::uint32_t sub_y = (msaa == 0U) ? 0U : (sample_idx & 1U);
  const std::uint32_t sx = (local_px * msaa_x_scale + sub_x) * (is_64bpp ? 2U : 1U);
  const std::uint32_t sy = local_py * msaa_y_scale + sub_y;
  const std::uint32_t final_sx = swap_depth_columns ? ((sx < 40U) ? (sx + 40U) : (sx - 40U)) : sx;
  return tile_idx * 1280U + sy * 80U + final_sx;
}

}  // namespace

TEST_CASE("Sprint 1 P0-1: tfetchCube coordinate-space decode across all 6 cube faces",
          "[gpu][ucode][p0]") {
  SECTION("Exact mathematical round-trip of xenos_cube -> +1.5 bias -> xenos_cube_face_uv_to_dir") {
    constexpr std::array<float, 7U> k_uv_samples = {-0.95F, -0.5F, -0.15F, 0.0F,
                                                    0.2F,   0.65F, 0.95F};
    // Test all 6 cube faces (+X, -X, +Y, -Y, +Z, -Z) at scale factors > 1 to verify division by
    // 2*|ma|.
    for (std::uint32_t expected_face = 0U; expected_face < 6U; ++expected_face) {
      for (const float s : k_uv_samples) {
        for (const float t : k_uv_samples) {
          constexpr float k_scale = 2.5F;
          float x = 0.0F;
          float y = 0.0F;
          float z = 0.0F;
          switch (expected_face) {
            case 0U:  // +X
              x = k_scale;
              y = -t * k_scale;
              z = -s * k_scale;
              break;
            case 1U:  // -X
              x = -k_scale;
              y = -t * k_scale;
              z = s * k_scale;
              break;
            case 2U:  // +Y
              x = s * k_scale;
              y = k_scale;
              z = t * k_scale;
              break;
            case 3U:  // -Y
              x = s * k_scale;
              y = -k_scale;
              z = -t * k_scale;
              break;
            case 4U:  // +Z
              x = s * k_scale;
              y = -t * k_scale;
              z = k_scale;
              break;
            case 5U:  // -Z
              x = -s * k_scale;
              y = -t * k_scale;
              z = -k_scale;
              break;
            default:
              break;
          }

          // Standard Xenos HLSL sequence: cube r1, r0.zzxy, r0.yxzz
          const std::array<float, 4U> a = {z, z, x, y};
          const std::array<float, 4U> b = {y, x, z, z};
          const auto cube_out = RefXenosCube(a, b);
          REQUIRE(cube_out[3] == static_cast<float>(expected_face));

          const float inv_2ma = 1.0F / std::fabs(cube_out[2]);
          const float t_biased = cube_out[0] * inv_2ma + 1.5F;
          const float s_biased = cube_out[1] * inv_2ma + 1.5F;
          REQUIRE(s_biased >= 1.0F);
          REQUIRE(s_biased <= 2.0F);
          REQUIRE(t_biased >= 1.0F);
          REQUIRE(t_biased <= 2.0F);

          const auto dir = RefXenosCubeFaceUvToDir(s_biased, t_biased, cube_out[3]);
          const float ma = std::max({std::fabs(x), std::fabs(y), std::fabs(z)});
          CHECK(std::fabs(dir[0] - (x / ma)) < 1.0e-5F);
          CHECK(std::fabs(dir[1] - (y / ma)) < 1.0e-5F);
          CHECK(std::fabs(dir[2] - (z / ma)) < 1.0e-5F);

          const float norm_in = std::sqrt(x * x + y * y + z * z);
          const float norm_out = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
          const float cos_angle = (x * dir[0] + y * dir[1] + z * dir[2]) / (norm_in * norm_out);
          CHECK(cos_angle > 0.999999F);
        }
      }
    }

    // Degenerate / out-of-range / NaN face_id values clamp deterministically into [0..5].
    const auto nan_dir =
        RefXenosCubeFaceUvToDir(1.5F, 1.5F, std::numeric_limits<float>::quiet_NaN());
    CHECK(nan_dir == std::array<float, 3U>{1.0F, 0.0F, 0.0F});
    const auto neg_dir = RefXenosCubeFaceUvToDir(1.5F, 1.5F, -3.0F);
    CHECK(neg_dir == std::array<float, 3U>{1.0F, 0.0F, 0.0F});
    const auto hi_dir = RefXenosCubeFaceUvToDir(1.5F, 1.5F, 9.0F);
    CHECK(hi_dir == std::array<float, 3U>{0.0F, 0.0F, -1.0F});
  }

  SECTION(
      "Emitted MSL 4.1 routes tfetchCube through xenos_cube_face_uv_to_dir (with & without CUBE)") {
    // 1. Standard CUBE -> tfetchCube sequence with .yxw swizzle (s_biased, t_biased, face_id).
    UcodeProgramBuilder b;
    const std::uint8_t swiz_zzxy = EncodeAluSwizzle(
        {SwizzleChannel::kZ, SwizzleChannel::kZ, SwizzleChannel::kX, SwizzleChannel::kY});
    const std::uint8_t swiz_yxzz = EncodeAluSwizzle(
        {SwizzleChannel::kY, SwizzleChannel::kX, SwizzleChannel::kZ, SwizzleChannel::kZ});
    const std::uint32_t s_cube = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kCube,
        .vector_dest = 1U,
        .vector_write_mask = 0xFU,
        .src_reg = {0U, 0U, 0U},
        .src_swiz = {swiz_zzxy, swiz_yxzz, 0U},
    });
    TextureFetchInstruction tf_cube{};
    tf_cube.opcode = FetchOpcode::kTextureFetch;
    tf_cube.src_reg = 1U;
    tf_cube.src_swiz =
        EncodeTextureSrcSwizzle({SwizzleChannel::kY, SwizzleChannel::kX, SwizzleChannel::kW});
    tf_cube.dst_reg = 2U;
    tf_cube.const_index = 0U;
    tf_cube.dimension = TextureDimension::kCube;
    const std::uint32_t s_tf = b.AddTFetchSlot(tf_cube);
    const std::uint32_t s_out = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {2U, 2U, 0U},
    });

    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s_cube,
        .count = 1U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s_tf,
        .count = 1U,
        .serialize = MakeFetchSequence(1U, true),
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s_out,
        .count = 1U,
    });

    const CompiledShader res = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
    REQUIRE(res.ok);
    CHECK(res.msl_source.find("inline float4 xenos_cube(float4 a, float4 b)") != std::string::npos);
    CHECK(res.msl_source.find(
              "inline float3 xenos_cube_face_uv_to_dir(float s_biased, float t_biased, float "
              "face_id)") != std::string::npos);
    CHECK(res.msl_source.find("tex_0.sample(smp_0, xenos_cube_face_uv_to_dir(r[1].y, r[1].x, "
                              "r[1].w)") != std::string::npos);

    // 2. tfetchCube WITHOUT any CUBEv ALU op (e.g. face UV computed in VS) still emits helper!
    UcodeProgramBuilder b_no_cube;
    TextureFetchInstruction tf_only = tf_cube;
    tf_only.src_reg = 0U;
    tf_only.src_swiz =
        EncodeTextureSrcSwizzle({SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ});
    tf_only.dst_reg = 1U;
    const std::uint32_t s_tf_only = b_no_cube.AddTFetchSlot(tf_only);
    const std::uint32_t s_out_only = b_no_cube.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {1U, 1U, 0U},
    });
    b_no_cube.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s_tf_only,
        .count = 1U,
        .serialize = MakeFetchSequence(1U, true),
    });
    b_no_cube.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    b_no_cube.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s_out_only,
        .count = 1U,
    });

    const CompiledShader res_no_cube = CompileUcodeToMsl4(b_no_cube.Build(), ShaderType::kPixel);
    REQUIRE(res_no_cube.ok);
    CHECK(res_no_cube.msl_source.find("inline float4 xenos_cube(") == std::string::npos);
    CHECK(res_no_cube.msl_source.find("inline float3 xenos_cube_face_uv_to_dir(") !=
          std::string::npos);
    CHECK(res_no_cube.msl_source.find(
              "tex_0.sample(smp_0, xenos_cube_face_uv_to_dir(r[0].x, r[0].y, r[0].z)") !=
          std::string::npos);
  }
}

TEST_CASE("Sprint 1 P0-2: Inline ROV 20e4 subnormals, 4x MSAA sample order & stencil/bounds/alpha",
          "[gpu][ucode][p0]") {
  SECTION("20e4 subnormals [2^-34, 2^-14) & normals exact bit parity with edram_math.cc") {
    // Regression check for the 1024x reversed-Z subnormal bug:
    // 2^-34 (0x2E800000) -> 0x000001; 2^-24 (0x33800000) -> 0x000400 (1024, NOT 1!);
    // 2^-15 (0x38000000) -> 0x080000 (subnormal, NOT normal!); 2^-14 (0x38800000) -> 0x100000.
    CHECK(RefInlineRovFloat32To20e4(std::bit_cast<float>(0x2E800000U), false) == 0x000001U);
    CHECK(RefInlineRovFloat32To20e4(std::bit_cast<float>(0x33800000U), false) == 0x000400U);
    CHECK(RefInlineRovFloat32To20e4(std::bit_cast<float>(0x38000000U), false) == 0x080000U);
    CHECK(RefInlineRovFloat32To20e4(std::bit_cast<float>(0x38800000U), false) == 0x100000U);
    CHECK(std::bit_cast<std::uint32_t>(RefInlineRov20e4ToFloat32(0x000001U)) == 0x2E800000U);
    CHECK(std::bit_cast<std::uint32_t>(RefInlineRov20e4ToFloat32(0x000400U)) == 0x33800000U);
    CHECK(std::bit_cast<std::uint32_t>(RefInlineRov20e4ToFloat32(0x080000U)) == 0x38000000U);
    CHECK(std::bit_cast<std::uint32_t>(RefInlineRov20e4ToFloat32(0x100000U)) == 0x38800000U);

    // Edge cases: NaN, negative, zero, underflow, max subnormal, carry into normal, max 20e4, +Inf.
    const std::array<float, 16U> edge_vals = {
        std::numeric_limits<float>::quiet_NaN(),
        -1.0F,
        -0.0F,
        0.0F,
        std::bit_cast<float>(0x2DF00000U),  // < 2^-35 -> 0
        std::bit_cast<float>(0x2E000000U),  // 2^-35 (exact half step -> 0 RNE / 0 trunc)
        std::bit_cast<float>(0x2E400000U),  // 1.5 * 2^-35 -> 1 RNE / 0 trunc
        std::bit_cast<float>(0x2E800000U),  // 2^-34 (min subnormal)
        std::bit_cast<float>(0x387FFFF0U),  // max subnormal (0xFFFFF * 2^-34)
        std::bit_cast<float>(0x387FFFF8U),  // (0xFFFFF + 0.5) * 2^-34 (RNE carry -> 0x100000)
        std::bit_cast<float>(0x38800000U),  // 2^-14 (min normal)
        0.25F,
        0.5F,
        1.0F,
        std::bit_cast<float>(0x3FFFFFF8U),  // 2.0 - 2^-20 (max 20e4)
        std::numeric_limits<float>::infinity(),
    };
    for (const float v : edge_vals) {
      for (const bool rne : {false, true}) {
        const std::uint32_t got = RefInlineRovFloat32To20e4(v, rne);
        const std::uint32_t expected = xello::gpu::Float32To20e4(v, rne);
        CHECK(got == expected);
      }
    }

    // Sweep subnormals [0..0xFFFFF] & normals [0x100000..0xFFFFFF] for exact round-trip parity.
    for (std::uint32_t i = 0U; i <= 0xFFFFFU; i += 257U) {
      const float f_inline = RefInlineRov20e4ToFloat32(i);
      const float f_ref = xello::gpu::Float20e4To32(i);
      REQUIRE(std::bit_cast<std::uint32_t>(f_inline) == std::bit_cast<std::uint32_t>(f_ref));
      CHECK(RefInlineRovFloat32To20e4(f_inline, false) == i);
      CHECK(RefInlineRovFloat32To20e4(f_inline, true) == i);
    }
    for (std::uint32_t i = 0x100000U; i <= 0xFFFFFFU; i += 4093U) {
      const float f_inline = RefInlineRov20e4ToFloat32(i);
      const float f_ref = xello::gpu::Float20e4To32(i);
      REQUIRE(std::bit_cast<std::uint32_t>(f_inline) == std::bit_cast<std::uint32_t>(f_ref));
      CHECK(RefInlineRovFloat32To20e4(f_inline, false) == i);
      CHECK(RefInlineRovFloat32To20e4(f_inline, true) == i);
    }
  }

  SECTION("4x MSAA (plus 1x/2x, 32/64bpp, depth column swap) sample word index parity") {
    // Explicit 4x MSAA sub_x / sub_y order check at pixel (0, 0) in 32bpp color:
    //   sample 0: (sub_x=0, sub_y=0) -> word 0
    //   sample 1: (sub_x=0, sub_y=1) -> word 80 (row 1, col 0)
    //   sample 2: (sub_x=1, sub_y=0) -> word 1  (row 0, col 1)
    //   sample 3: (sub_x=1, sub_y=1) -> word 81 (row 1, col 1)
    CHECK(RefInlineRovSampleWordOffset(0U, 0U, 0U, 0U, 16U, 2U, false, false) == 0U);
    CHECK(RefInlineRovSampleWordOffset(0U, 0U, 1U, 0U, 16U, 2U, false, false) == 80U);
    CHECK(RefInlineRovSampleWordOffset(0U, 0U, 2U, 0U, 16U, 2U, false, false) == 1U);
    CHECK(RefInlineRovSampleWordOffset(0U, 0U, 3U, 0U, 16U, 2U, false, false) == 81U);

    constexpr std::array<std::uint32_t, 9U> k_xs = {0U, 1U, 19U, 20U, 39U, 40U, 79U, 80U, 127U};
    constexpr std::array<std::uint32_t, 7U> k_ys = {0U, 1U, 7U, 8U, 15U, 16U, 31U};
    for (const auto msaa : {MsaaSamples::k1X, MsaaSamples::k2X, MsaaSamples::k4X}) {
      const std::uint32_t msaa_u = static_cast<std::uint32_t>(msaa);
      const std::uint32_t num_samples =
          (msaa == MsaaSamples::k4X) ? 4U : ((msaa == MsaaSamples::k2X) ? 2U : 1U);
      for (const bool is_64bpp : {false, true}) {
        for (const bool is_depth : {false, true}) {
          if (is_depth && is_64bpp) {
            continue;
          }
          for (const std::uint32_t px : k_xs) {
            for (const std::uint32_t py : k_ys) {
              for (std::uint32_t s = 0U; s < num_samples; ++s) {
                const std::uint32_t inline_bytes =
                    RefInlineRovSampleWordOffset(px, py, s, 720U, 16U, msaa_u, is_64bpp, is_depth) *
                    4U;
                const std::uint32_t ref_bytes = xello::gpu::metal4::EdramSampleOffsetBytes(
                    720U, 16U, px, py, s, msaa, is_64bpp, is_depth);
                REQUIRE(inline_bytes == ref_bytes);
              }
            }
          }
        }
      }
    }
  }

  SECTION(
      "XelloRovOmParamsLayout 128 B ABI + stencil, depth-bounds, alpha-test & poly-offset MSL") {
    STATIC_REQUIRE(sizeof(XelloRovOmParamsLayout) == 128U);
    STATIC_REQUIRE(alignof(XelloRovOmParamsLayout) == 16U);
    STATIC_REQUIRE(offsetof(XelloRovOmParamsLayout, blend_constant) == 112U);

    XelloRovOmParamsLayout rov_params{};
    rov_params.SetStencilRefMask(0x00A5FF12U, 0x005A0F34U);
    rov_params.SetDepthBoundsD24(0x000001U, 0x0FFFFFU);
    CHECK((rov_params.stencil_ref_mask & 0x00FFFFFFU) == 0x00A5FF12U);
    CHECK((rov_params.stencil_ref_mask_bf & 0x00FFFFFFU) == 0x005A0F34U);
    CHECK(rov_params.DepthBoundsMinD24() == 0x000001U);
    CHECK(rov_params.DepthBoundsMaxD24() == 0x0FFFFFU);

    // Updating stencil masks must not clobber packed 24-bit depth bounds and vice versa.
    rov_params.SetStencilRefMask(0x00112233U, 0x00445566U);
    CHECK(rov_params.DepthBoundsMinD24() == 0x000001U);
    CHECK(rov_params.DepthBoundsMaxD24() == 0x0FFFFFU);
    rov_params.SetDepthBoundsD24(0x123456U, 0xFEDCBAU);
    CHECK((rov_params.stencil_ref_mask & 0x00FFFFFFU) == 0x00112233U);
    CHECK((rov_params.stencil_ref_mask_bf & 0x00FFFFFFU) == 0x00445566U);
    CHECK(rov_params.DepthBoundsMinD24() == 0x123456U);
    CHECK(rov_params.DepthBoundsMaxD24() == 0xFEDCBAU);

    rov_params.SetAlphaTest(true, 6U);  // kGreaterEqual
    CHECK((rov_params.flags & rov_om_flag_alpha_test_enable) != 0U);
    CHECK(((rov_params.flags & rov_om_flag_alpha_func_mask) >> rov_om_flag_alpha_func_shift) == 6U);

    rov_params.SetPolygonOffset(true, false, -1.5F, -0.0001F);
    CHECK((rov_params.flags & rov_om_flag_poly_offset_front_enable) != 0U);
    CHECK((rov_params.flags & rov_om_flag_poly_offset_back_enable) == 0U);
    CHECK(rov_params.poly_offset_scale == -1.5F);
    CHECK(rov_params.poly_offset_offset == -0.0001F);

    // Emit a ROV pixel shader and verify every unified helper & OM stage in MSL 4.1 output.
    UcodeProgramBuilder ps_b;
    const std::uint32_t s_col = ps_b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });
    ps_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    ps_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s_col,
        .count = 1U,
    });

    MslEmitOptions rov_opts{};
    rov_opts.rov_edram_mode = true;
    const CompiledShader rov = CompileUcodeToMsl4(ps_b.Build(), ShaderType::kPixel, rov_opts);
    REQUIRE(rov.ok);

    // 20e4 subnormal threshold (0x38800000) and 2^34 / 2^-34 scale (0x50800000 / 0x2E800000).
    CHECK(rov.msl_source.find("0x38800000u") != std::string::npos);
    CHECK(rov.msl_source.find("0x50800000u") != std::string::npos);
    CHECK(rov.msl_source.find("0x2E800000u") != std::string::npos);
    CHECK(rov.msl_source.find("16777216.0f") == std::string::npos);

    // Exact 4x MSAA sample tile ordering matching EdramSampleOffsetBytes.
    CHECK(
        rov.msl_source.find("const uint sub_x = (msaa == 2u) ? ((sample_idx >> 1u) & 1u) : 0u;") !=
        std::string::npos);
    CHECK(rov.msl_source.find("const uint sub_y = (msaa == 0u) ? 0u : (sample_idx & 1u);") !=
          std::string::npos);

    // Full front/back stencil, depth-bounds, alpha-test, and ZERO `(void)is_front_facing;`.
    CHECK(rov.msl_source.find("(void)is_front_facing;") == std::string::npos);
    CHECK(rov.msl_source.find("const bool use_bf = (!is_front_facing) && backface_en;") !=
          std::string::npos);
    CHECK(rov.msl_source.find("xenos_rov_apply_stencil_op(") != std::string::npos);
    CHECK(rov.msl_source.find("st_fail_op") != std::string::npos);
    CHECK(rov.msl_source.find("st_zfail_op") != std::string::npos);
    CHECK(rov.msl_source.find("st_zpass_op") != std::string::npos);
    CHECK(rov.msl_source.find("depth_bounds_en && (old_d24 < min_bound_d24 || old_d24 > "
                              "max_bound_d24)") != std::string::npos);
    CHECK(rov.msl_source.find("xenos_rov_compare_f32(out.color0.a, sys.alpha_test_ref, "
                              "alpha_func)") != std::string::npos);
    CHECK(rov.msl_source.find("static_assert(sizeof(XelloRovOmParams) == 128u") !=
          std::string::npos);
  }
}

TEST_CASE("Sprint 1 P0-7: Tier-B ROV decal polygon-offset & Tier-A/Tier-B native oDepth routing",
          "[gpu][ucode][p0]") {
  SECTION(
      "Pixel shader with predicated oDepth: Tier-A [[depth(any)]] & Tier-B ROV "
      "oDepth/poly-offset") {
    UcodeProgramBuilder ps_b;

    // Slot 0: set predicate p0 = (r0.w > 0.0f) and export color0 = r0.
    const std::uint32_t s_start = ps_b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .scalar_opc = AluScalarOpcode::kPredSetGt,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .scalar_dest = 0U,
        .scalar_write_mask = 0x0U,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
        .src_swiz = {0U, 0U,
                     EncodeAluSwizzle({SwizzleChannel::kW, SwizzleChannel::kW, SwizzleChannel::kW,
                                       SwizzleChannel::kW})},
    });
    // Slot 1: predicated scalar export oDepth = c[0].w + c[0].x when p0 is true.
    ps_b.AddAluSlot(AluInstruction{
        .scalar_opc = AluScalarOpcode::kAdds,
        .vector_dest = static_cast<std::uint8_t>(export_depth),
        .vector_write_mask = 0x0U,
        .scalar_dest = static_cast<std::uint8_t>(export_depth),
        .scalar_write_mask = 0x1U,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
        .src_is_const = {false, false, true},
        .pred_select = AluPredicateSelect::kEqual,
        .pred_condition = true,
    });

    ps_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    ps_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s_start,
        .count = 2U,
    });

    const std::vector<std::uint32_t> dwords = ps_b.Build();

    // 1. Tier-A Native TBDR: [[depth(any)]], default initialized to stage_in.position.z, overridden
    //    on predicated oDepth export.
    const CompiledShader tier_a = CompileUcodeToMsl4(dwords, ShaderType::kPixel);
    REQUIRE(tier_a.ok);
    CHECK(tier_a.ir_module.metadata.writes_depth);
    CHECK(tier_a.msl_source.find("float depth [[depth(any)]];") != std::string::npos);
    CHECK(tier_a.msl_source.find("out.depth = stage_in.position.z;") != std::string::npos);
    CHECK(tier_a.msl_source.find("if (p0) {\n    out.depth = s_") != std::string::npos);

    // 2. Tier-B Bit-Exact ROV: uniform-flow dfdx/dfdy before shader body, front/back polygon offset
    //    bypassed when out.writes_depth == true, and native oDepth override of stage_in.position.z.
    MslEmitOptions rov_opts{};
    rov_opts.rov_edram_mode = true;
    const CompiledShader tier_b = CompileUcodeToMsl4(dwords, ShaderType::kPixel, rov_opts);
    REQUIRE(tier_b.ok);
    CHECK(tier_b.uses_rov_edram);

    const std::size_t pos_dz =
        tier_b.msl_source.find("const float rov_dz_dx = dfdx(stage_in.position.z);");
    const std::size_t pos_dy =
        tier_b.msl_source.find("const float rov_dz_dy = dfdy(stage_in.position.z);");
    const std::size_t pos_odepth = tier_b.msl_source.find("out.writes_depth = true;");
    REQUIRE(pos_dz != std::string::npos);
    REQUIRE(pos_dy != std::string::npos);
    REQUIRE(pos_odepth != std::string::npos);
    // Derivatives MUST be evaluated in uniform quad control flow BEFORE the shader body!
    CHECK(pos_dz < pos_odepth);
    CHECK(pos_dy < pos_odepth);

    CHECK(tier_b.msl_source.find("xenos_rov_compute_poly_offset(") != std::string::npos);
    CHECK(tier_b.msl_source.find("const float max_slope = max(fabs(dz_dx), fabs(dz_dy));") !=
          std::string::npos);
    CHECK(tier_b.msl_source.find("return max_slope * scale + offset;") != std::string::npos);
    CHECK(tier_b.msl_source.find("float base_frag_z = out.writes_depth ? out.depth : "
                                 "stage_in.position.z;") != std::string::npos);
    CHECK(tier_b.msl_source.find("out.writes_depth ? 0.0f\n") != std::string::npos);
  }

  SECTION("shaders/edram/edram_rov_om.metal decal polygon-offset & ps_export_z parity") {
    const std::filesystem::path repo_root = std::filesystem::path(__FILE__)
                                                .parent_path()
                                                .parent_path()
                                                .parent_path()
                                                .parent_path()
                                                .parent_path();
    const std::filesystem::path rov_metal = repo_root / "shaders" / "edram" / "edram_rov_om.metal";
    REQUIRE(std::filesystem::exists(rov_metal));
    std::ifstream ifs(rov_metal);
    REQUIRE(ifs.good());
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string msl = ss.str();

    CHECK(msl.find("kDepthFlagPolyOffsetFrontEnable") != std::string::npos);
    CHECK(msl.find("kDepthFlagPolyOffsetBackEnable") != std::string::npos);
    CHECK(msl.find("xenos_rov_compute_poly_offset(") != std::string::npos);
    CHECK(msl.find("max(fabs(dz_dx), fabs(dz_dy))") != std::string::npos);
    CHECK(msl.find("float poly_offset_scale;") != std::string::npos);
    CHECK(msl.find("float poly_offset_offset;") != std::string::npos);
    CHECK(msl.find("ps_export_z ? 0.0f : xenos_rov_compute_poly_offset(") != std::string::npos);
    CHECK(msl.find("static_assert(sizeof(EdramRovDepthParams) == 48u") != std::string::npos);
    CHECK(msl.find("static_assert(sizeof(EdramRovDrawParams) == 256u") != std::string::npos);
  }
}

TEST_CASE("Track 4 hardening: CRIT-09 & HIGH-03 ucode IR/CFG/MSL4 correctness",
          "[gpu][ucode][hardening]") {
  SECTION("CRIT-09: FoldBlockConstants preserves all live source lanes on cross-lane ALU ops") {
    // Write r1.x = 1.0 (constant) while keeping r1.yzw live from interpolator r0.
    // Then feed r1 into kMax4, kCube, and kDp2Add; FoldBlockConstants MUST NOT fold r1 into
    // float4(1.0, 0.0, 0.0, 0.0) or drop live y/z/w lanes!
    UcodeProgramBuilder b;
    const std::uint32_t s0 = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 1U,
        .vector_write_mask = 0xEU,  // yzw from dynamic r0
        .src_reg = {0U, 0U, 0U},
    });
    (void)b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 1U,
        .vector_write_mask = 0x1U,  // constant x=1.0 via swizzle kOne while yzw stay dynamic
        .src_reg = {0U, 0U, 0U},
        .src_swiz = {EncodeAluSwizzle({SwizzleChannel::kOne, SwizzleChannel::kZero,
                                       SwizzleChannel::kZero, SwizzleChannel::kZero}),
                     EncodeAluSwizzle({SwizzleChannel::kOne, SwizzleChannel::kZero,
                                       SwizzleChannel::kZero, SwizzleChannel::kZero}),
                     0U},
    });
    // Cross-lane kMax4(r1) -> r2.x, kCube(r1, r0) -> r3, kDp2Add(r1, r0, r1) -> oC0
    (void)b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax4,
        .vector_dest = 2U,
        .vector_write_mask = 0x1U,
        .src_reg = {1U, 0U, 0U},
    });
    (void)b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kCube,
        .vector_dest = 3U,
        .vector_write_mask = 0xFU,
        .src_reg = {1U, 0U, 0U},
    });
    (void)b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kDot2Add,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {1U, 3U, 2U},
    });

    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s0,
        .count = 5U,
    });

    const CompiledShader res = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
    REQUIRE(res.ok);
    // r[1] has constant .x but dynamic .yzw, so kMax4/kCube/kDot2Add MUST still read r[1]!
    CHECK(res.msl_source.find("xenos_cube(r[1]") != std::string::npos);
    CHECK(res.msl_source.find("_m = r[1];") != std::string::npos);
    CHECK(res.msl_source.find("xenos_mul(r[1], r[3])") != std::string::npos);
  }

  SECTION("CRIT-09: Non-Clean kCondExecPred never fuses into else when predicate may mutate") {
    UcodeProgramBuilder b;
    const std::uint32_t s_then = b.AddAluSlot(AluInstruction{
        .scalar_opc = AluScalarOpcode::kPredSetGt,
        .scalar_dest = 1U,
        .scalar_write_mask = 0x1U,
        .src_reg = {0U, 0U, 0U},
    });
    const std::uint32_t s_else = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {1U, 1U, 0U},
    });

    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kCondExecPred,
        .address = s_then,
        .count = 1U,
        .condition = true,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kCondExecPredEnd,
        .address = s_else,
        .count = 1U,
        .condition = false,
    });

    const CompiledShader res = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
    REQUIRE(res.ok);
    CHECK(res.msl_source.find("if (p0) {") != std::string::npos);
    CHECK(res.msl_source.find("if (!p0) {") != std::string::npos);
    CHECK(res.msl_source.find("} else {") == std::string::npos);
  }

  SECTION("CRIT-09: kExecEnd inside branch emits shader epilogue and loop break/continue lower") {
    // 1. kExecEnd inside a conditional branch must return early instead of falling through.
    {
      UcodeProgramBuilder b;
      const std::uint32_t s_early = b.AddAluSlot(AluInstruction{
          .vector_opc = AluVectorOpcode::kMax,
          .vector_dest = 0U,
          .vector_write_mask = 0xFU,
          .export_data = true,
          .src_reg = {0U, 0U, 0U},
      });
      const std::uint32_t s_late = b.AddAluSlot(AluInstruction{
          .vector_opc = AluVectorOpcode::kAdd,
          .vector_dest = 0U,
          .vector_write_mask = 0xFU,
          .export_data = true,
          .src_reg = {0U, 0U, 0U},
      });
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kAlloc,
          .alloc_type = AllocType::kInterpolators,
          .alloc_size = 0U,
      });  // CF 0
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kCondJmp,
          .addressing_mode = AddressingMode::kAbsolute,
          .address = 3U,  // skip CF 2 when b[0] == false
          .bool_addr = 0U,
          .condition = false,
      });  // CF 1
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kExecEnd,
          .address = s_early,
          .count = 1U,
      });  // CF 2 (inside branch!)
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kExecEnd,
          .address = s_late,
          .count = 1U,
      });  // CF 3

      const CompiledShader res = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
      REQUIRE(res.ok);
      // Must emit two `return out;` statements (one inside the branch + final epilogue).
      const std::size_t first_ret = res.msl_source.find("return out;");
      REQUIRE(first_ret != std::string::npos);
      CHECK(res.msl_source.find("return out;", first_ret + 1U) != std::string::npos);
    }

    // 2. Loop break (target == loop_end + 1) and continue (target == loop_end).
    {
      UcodeProgramBuilder b;
      const std::uint32_t s_body = b.AddAluSlot(AluInstruction{
          .vector_opc = AluVectorOpcode::kAdd,
          .vector_dest = 0U,
          .vector_write_mask = 0xFU,
          .src_reg = {0U, 0U, 0U},
      });
      const std::uint32_t s_out = b.AddAluSlot(AluInstruction{
          .vector_opc = AluVectorOpcode::kMax,
          .vector_dest = 0U,
          .vector_write_mask = 0xFU,
          .export_data = true,
          .src_reg = {0U, 0U, 0U},
      });
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kAlloc,
          .alloc_type = AllocType::kInterpolators,
          .alloc_size = 0U,
      });  // CF 0
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kLoopStart,
          .addressing_mode = AddressingMode::kAbsolute,
          .address = 5U,  // matching kLoopEnd at CF 5
          .loop_id = 0U,
      });  // CF 1
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kCondJmp,
          .addressing_mode = AddressingMode::kAbsolute,
          .address = 5U,  // target == loop_end -> continue
          .bool_addr = 1U,
          .condition = true,
      });  // CF 2
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kCondJmp,
          .addressing_mode = AddressingMode::kAbsolute,
          .address = 6U,  // target == loop_end + 1 -> break
          .bool_addr = 2U,
          .condition = true,
      });  // CF 3
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kExec,
          .address = s_body,
          .count = 1U,
      });  // CF 4
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kLoopEnd,
          .addressing_mode = AddressingMode::kAbsolute,
          .address = 2U,
          .loop_id = 0U,
      });  // CF 5
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kExecEnd,
          .address = s_out,
          .count = 1U,
      });  // CF 6

      const CompiledShader res = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
      REQUIRE(res.ok);
      CHECK(res.warnings.empty());
      CHECK(res.msl_source.find("continue;") != std::string::npos);
      CHECK(res.msl_source.find("break;") != std::string::npos);
    }
  }

  SECTION("HIGH-03: setp_*_push .w consistency, use_register_lod & partial-channel interpolator") {
    UcodeProgramBuilder b;
    // Partial-channel write to r0.xy before reading r0.z -> r0 must STILL be an interpolator!
    const std::uint32_t s0 = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0x3U,  // xy only
        .src_reg = {0U, 0U, 0U},
        .src_is_const = {true, true, false},
    });
    // setp_gt_push reading r0 (including unwritten z/w) -> r1
    (void)b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kPredSetGtPush,
        .vector_dest = 1U,
        .vector_write_mask = 0xFU,
        .src_reg = {0U, 0U, 0U},
    });
    // tfetch2D with use_register_lod = true -> level(tex_reg_lod), NOT tex_reg_lod + src.w!
    (void)b.AddTFetchSlot(TextureFetchInstruction{
        .opcode = FetchOpcode::kTextureFetch,
        .src_reg = 1U,
        .dst_reg = 2U,
        .dst_swiz = 0x688U,
        .const_index = 0U,
        .dimension = TextureDimension::k2D,
        .use_register_lod = true,
    });
    (void)b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {2U, 2U, 0U},
    });

    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s0,
        .count = 4U,
        .serialize = 0x10U,  // slot 2 is tfetch
    });

    const CompiledShader res = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
    REQUIRE(res.ok);
    CHECK((res.ir_module.metadata.interpolator_mask & 0x1U) != 0U);
    CHECK(res.msl_source.find("_a.w + 1.0f") != std::string::npos);
    CHECK(res.msl_source.find("_a.x + 1.0f") == std::string::npos);
    CHECK(res.msl_source.find("level(tex_reg_lod)") != std::string::npos);
    CHECK(res.msl_source.find("tex_reg_lod + ") == std::string::npos);
  }
}

TEST_CASE("Sprint #2 D3D9 MSL 4.1 emitter gaps (GAP-02/03/05/06/07)",
          "[gpu][ucode][msl4][sprint2]") {
  SECTION("D3D9-GAP-02: VGT_INDX_OFFSET applied once in VS prologue, never doubled in vfetch") {
    UcodeProgramBuilder b;
    // Slot 0: raw UMA vfetch (4x float32) from vf0
    const std::uint32_t s_vf = b.AddVFetchSlot(VertexFetchInstruction{
        .opcode = FetchOpcode::kVertexFetch,
        .src_reg = 0U,
        .dst_reg = 1U,
        .dst_swiz = 0x688U,
        .const_index = 0U,
        .format = VertexFormat::k32_32_32_32Float,
        .stride = 4U,
        .offset = 0,
    });
    // Slot 1: RGB texture-buffer-eligible vfetch (3x float32, stride 3) from vf1
    (void)b.AddVFetchSlot(VertexFetchInstruction{
        .opcode = FetchOpcode::kVertexFetch,
        .src_reg = 0U,
        .dst_reg = 2U,
        .dst_swiz = 0x688U,
        .const_index = 1U,
        .format = VertexFormat::k32_32_32Float,
        .stride = 3U,
        .offset = 0,
    });
    // Slot 2: export oPos = r1
    (void)b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 62U,  // oPos
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {1U, 1U, 0U},
    });
    // Slot 3: export interp0 = r2
    (void)b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {2U, 2U, 0U},
    });

    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kPosition,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s_vf,
        .count = 4U,
        .serialize = 0x05U,  // slots 0 & 1 are fetch
    });

    EmitOptions opts{};
    opts.use_rgb_texture_buffers_vfetch = true;
    const CompiledShader res = CompileUcodeToMsl4(b.Build(), ShaderType::kVertex, opts);
    REQUIRE(res.ok);
    CHECK(res.msl_source.find("r[0].x = float(int(vertex_id) + sys.vfetch_base_vertex);") !=
          std::string::npos);
    // Count occurrences of sys.vfetch_base_vertex in the generated MSL: must appear ONLY ONCE
    // (in the VS prologue; never in EmitVFetchStmt for either UMA or RGB texture_buffer!).
    std::size_t count = 0U;
    std::size_t pos = 0U;
    while ((pos = res.msl_source.find("sys.vfetch_base_vertex", pos)) != std::string::npos) {
      ++count;
      pos += 22U;
    }
    CHECK(count == 1U);
    CHECK(res.msl_source.find("int vf_") != std::string::npos);
    CHECK(res.msl_source.find("+ sys.vfetch_base_vertex;\n") == std::string::npos);
  }

  SECTION(
      "D3D9-GAP-03 & GAP-06: XelloSystemConstantsLayout, PackD3D9StateFlags, VS epilogue, "
      "PS param_gen VPOS/VFACE") {
    STATIC_CHECK(sizeof(XelloSystemConstantsLayout) == 400U);
    STATIC_CHECK(offsetof(XelloSystemConstantsLayout, blend_constant) == 368U);
    STATIC_CHECK(offsetof(XelloSystemConstantsLayout, edram_blend_control) == 384U);
    STATIC_CHECK(sizeof(XelloMeshDrawParamsLayout) == 64U);

    RegisterFile regs;
    RbColorControl cc{};
    cc.set_alpha_test_enable(true);
    cc.set_alpha_func(CompareFunction::kGreaterEqual);
    regs.Write(Register::kRbColorControl, cc.raw);

    PaSuVtxCntl vtx{};
    vtx.set_pix_center(true);
    regs.Write(Register::kPaSuVtxCntl, vtx.raw);

    PaClVteCntl vte{};
    vte.set_vtx_xy_fmt(true);
    vte.set_vtx_z_fmt(true);
    vte.set_vtx_w0_fmt(false);
    regs.Write(Register::kPaClVteCntl, vte.raw);

    PaClClipCntl clip{};
    clip.set_dx_clip_space_def(true);
    regs.Write(Register::kPaClClipCntl, clip.raw);

    const std::uint32_t packed = PackD3D9StateFlags(regs, /*half_pixel_offset_enable=*/true);
    CHECK((packed & d3d9_flag_alpha_test_enable) != 0U);
    CHECK(((packed & d3d9_flag_alpha_func_mask) >> d3d9_flag_alpha_func_shift) ==
          static_cast<std::uint32_t>(CompareFunction::kGreaterEqual));
    CHECK((packed & d3d9_flag_pix_center_ogl) != 0U);
    CHECK((packed & d3d9_flag_vtx_xy_fmt) != 0U);
    CHECK((packed & d3d9_flag_vtx_z_fmt) != 0U);
    CHECK((packed & d3d9_flag_vtx_w_reciprocal) != 0U);
    CHECK((packed & d3d9_flag_dx_clip_space_def) != 0U);
    CHECK((packed & d3d9_flag_half_pixel_offset_enable) != 0U);

    // Simple VS checking folded epilogue contract.
    UcodeProgramBuilder vb;
    const std::uint32_t vs0 = vb.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 62U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });
    vb.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kPosition,
        .alloc_size = 0U,
    });
    vb.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = vs0,
        .count = 1U,
    });
    const CompiledShader vs = CompileUcodeToMsl4(vb.Build(), ShaderType::kVertex);
    REQUIRE(vs.ok);
    CHECK(vs.msl_source.find("uint d3d9_state_flags;") != std::string::npos);
    CHECK(vs.msl_source.find("float2 ndc_xy_scale;") != std::string::npos);
    CHECK(vs.msl_source.find("float2 ndc_xy_offset;") != std::string::npos);
    CHECK(vs.msl_source.find("float2 window_offset;") != std::string::npos);
    CHECK(vs.msl_source.find("if ((sys.d3d9_state_flags & 0x80u) != 0u)") != std::string::npos);
    CHECK(vs.msl_source.find("if ((sys.d3d9_state_flags & 0x20u) != 0u)") != std::string::npos);
    CHECK(vs.msl_source.find("if ((sys.d3d9_state_flags & 0x40u) != 0u)") != std::string::npos);
    CHECK(vs.msl_source.find(
              "out.position.xy = out.position.xy * sys.ndc_xy_scale + sys.ndc_xy_offset * "
              "out.position.w;") != std::string::npos);

    // PS with param_gen_enable + param_gen_pos = 17 (forces GPR array resize to 18) + sprite input.
    UcodeProgramBuilder pb;
    const std::uint32_t ps0 = pb.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {17U, 17U, 0U},
    });
    pb.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    pb.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = ps0,
        .count = 1U,
    });

    Msl4EmitOptions ps_opts{};
    ps_opts.param_gen_enable = true;
    ps_opts.param_gen_pos = 17U;
    ps_opts.ps_point_sprite_coord_input = true;
    const CompiledShader ps = CompileUcodeToMsl4(pb.Build(), ShaderType::kPixel, ps_opts);
    REQUIRE(ps.ok);
    CHECK(ps.uses_param_gen);
    CHECK(ps.msl_source.find("float4 r[18];") != std::string::npos);
    CHECK(ps.msl_source.find("float2 point_coord [[user(xello_point_coord)]];") !=
          std::string::npos);
    CHECK(ps.msl_source.find("(void)is_front_facing;") == std::string::npos);
    CHECK(ps.msl_source.find("sys.window_offset") != std::string::npos);
    CHECK(ps.msl_source.find("0x80000000u") != std::string::npos);
    CHECK(ps.msl_source.find("r[17] = float4(pg_x, pg_vpos.y, stage_in.point_coord.x, "
                             "stage_in.point_coord.y);") != std::string::npos);

    // Also verify param_gen works on Tier-B ROV pixel shaders.
    Msl4EmitOptions rov_opts = ps_opts;
    rov_opts.rov_edram_mode = true;
    rov_opts.ps_point_sprite_coord_input = false;
    const CompiledShader ps_rov = CompileUcodeToMsl4(pb.Build(), ShaderType::kPixel, rov_opts);
    REQUIRE(ps_rov.ok);
    CHECK(ps_rov.uses_param_gen);
    CHECK(ps_rov.msl_source.find("r[17] = float4(pg_x, pg_vpos.y, 0.0f, 0.0f);") !=
          std::string::npos);
  }

  SECTION("D3D9-GAP-05: Tier-A fixed-function alpha test epilogue (RT0, RT1-only, disabled)") {
    UcodeProgramBuilder pb;
    const std::uint32_t s0 = pb.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,  // oC0
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });
    pb.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    pb.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s0,
        .count = 1U,
    });

    // Default emit_alpha_test == true on Tier-A (with programmable blend to verify ordering!).
    EmitOptions blend_opts{};
    blend_opts.edram_blend_mode = EdramBlendMode::k7e3ClampQuantize;
    const CompiledShader ps = CompileUcodeToMsl4(pb.Build(), ShaderType::kPixel, blend_opts);
    REQUIRE(ps.ok);
    CHECK(ps.msl_source.find("inline bool xenos_compare(") != std::string::npos);
    const std::size_t alpha_pos =
        ps.msl_source.find("if (!xenos_compare(out.color0.a, sys.alpha_test_ref, alpha_func))");
    const std::size_t blend_pos =
        ps.msl_source.find("out.color0 = xenos_quantize_7e3(xenos_programmable_blend(");
    REQUIRE(alpha_pos != std::string::npos);
    REQUIRE(blend_pos != std::string::npos);
    CHECK(alpha_pos < blend_pos);

    // Disabled emit_alpha_test == false omits helper and check.
    EmitOptions no_alpha{};
    no_alpha.emit_alpha_test = false;
    const CompiledShader ps_off = CompileUcodeToMsl4(pb.Build(), ShaderType::kPixel, no_alpha);
    REQUIRE(ps_off.ok);
    CHECK(ps_off.msl_source.find("inline bool xenos_compare(") == std::string::npos);

    // RT1-only pixel shader (no color0 in PixelOut) must not reference non-existent out.color0.
    UcodeProgramBuilder pb1;
    const std::uint32_t s1 = pb1.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 1U,  // oC1 only
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });
    pb1.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    pb1.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s1,
        .count = 1U,
    });
    const CompiledShader ps_rt1 = CompileUcodeToMsl4(pb1.Build(), ShaderType::kPixel);
    REQUIRE(ps_rt1.ok);
    CHECK(ps_rt1.msl_source.find("out.color0.a") == std::string::npos);
    CHECK(ps_rt1.msl_source.find("if (!xenos_compare(0.0f, sys.alpha_test_ref, alpha_func))") !=
          std::string::npos);
  }

  SECTION("D3D9-GAP-07: Guest VS callable + MTL4MeshRenderPipelineDescriptor mesh entry point") {
    UcodeProgramBuilder vb;
    // Slot 0: vfetch pos from vf0 -> r1
    const std::uint32_t s0 = vb.AddVFetchSlot(VertexFetchInstruction{
        .opcode = FetchOpcode::kVertexFetch,
        .src_reg = 0U,
        .dst_reg = 1U,
        .dst_swiz = 0x688U,
        .const_index = 0U,
        .format = VertexFormat::k32_32_32_32Float,
        .stride = 4U,
        .offset = 0,
    });
    // Slot 1: vertex texture fetch from tf2 -> r2 (verifies texture/sampler forwarding into mesh)
    (void)vb.AddTFetchSlot(TextureFetchInstruction{
        .opcode = FetchOpcode::kTextureFetch,
        .src_reg = 1U,
        .dst_reg = 2U,
        .dst_swiz = 0x688U,
        .const_index = 2U,
        .dimension = TextureDimension::k2D,
    });
    // Slot 2: export oPos = r1; Slot 3: scalar export oPts = r2.x
    (void)vb.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 62U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {1U, 1U, 0U},
    });
    (void)vb.AddAluSlot(AluInstruction{
        .scalar_opc = AluScalarOpcode::kMaxs,
        .vector_dest = 63U,  // oPts
        .vector_write_mask = 0x0U,
        .scalar_dest = 63U,
        .scalar_write_mask = 0x1U,
        .export_data = true,
        .src_reg = {0U, 0U, 2U},
    });
    // Slot 4: export interp0 = r2
    (void)vb.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {2U, 2U, 0U},
    });

    vb.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kPosition,
        .alloc_size = 0U,
    });
    vb.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    vb.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s0,
        .count = 5U,
        .serialize = 0x05U,  // slots 0 & 1 are fetch
    });

    const auto dwords = vb.Build();
    EmitOptions mesh_opts{};
    mesh_opts.emit_mesh_callable_vs = true;
    const CompiledShader mesh = CompileUcodeToMsl4(dwords, ShaderType::kVertex, mesh_opts);
    REQUIRE(mesh.ok);
    CHECK(mesh.is_mesh_callable_vs);
    CHECK(mesh.entry_point_name == mesh_vs_entry_point_name);
    CHECK(mesh.msl_source.find("struct XelloVsEvalOut {") != std::string::npos);
    CHECK(mesh.msl_source.find("struct XelloMeshDrawParams {") != std::string::npos);
    CHECK(mesh.msl_source.find("using XelloMeshOutput = metal::mesh<StageInOut, void, 4, 2, "
                               "metal::topology::triangle>;") != std::string::npos);
    CHECK(mesh.msl_source.find("[[invariant]]") == std::string::npos);
    CHECK(mesh.msl_source.find("[[point_size]]") == std::string::npos);
    CHECK(mesh.msl_source.find("float4 interp15 [[user(interp15)]];") != std::string::npos);
    CHECK(mesh.msl_source.find("float2 point_coord [[user(xello_point_coord)]];") !=
          std::string::npos);
    CHECK(mesh.msl_source.find("inline XelloVsEvalOut xenos_vs_eval_vertex(") != std::string::npos);
    CHECK(mesh.msl_source.find("[[mesh]] void xenos_vs_mesh_main(") != std::string::npos);
    CHECK(mesh.msl_source.find("constant XelloMeshDrawParams& mesh_params [[buffer(6)]]") !=
          std::string::npos);
    CHECK(mesh.msl_source.find("tex_2 [[texture(2)]]") != std::string::npos);
    CHECK(mesh.msl_source.find("sampler smp_2 [[sampler(2)]]") != std::string::npos);
    CHECK(mesh.msl_source.find("xenos_mesh_extrapolate_vertex(") != std::string::npos);
    CHECK(mesh.msl_source.find("v.interp15 = (a.interp15 + b.interp15) - c.interp15;") !=
          std::string::npos);
    CHECK(mesh.msl_source.find("ev.point_size > 0.0f") != std::string::npos);
    CHECK(mesh.msl_source.find("m.set_primitive_count(0u);") != std::string::npos);
    CHECK(mesh.msl_source.find("m.set_primitive_count(2u);") != std::string::npos);

    // Invalid mode combinations must fail cleanly.
    const CompiledShader bad_ps = CompileUcodeToMsl4(dwords, ShaderType::kPixel, mesh_opts);
    CHECK_FALSE(bad_ps.ok);
    CHECK_FALSE(bad_ps.error.empty());

    EmitOptions bad_combo = mesh_opts;
    bad_combo.tessellation_domain_mode = true;
    const CompiledShader bad_dom = CompileUcodeToMsl4(dwords, ShaderType::kVertex, bad_combo);
    CHECK_FALSE(bad_dom.ok);
    CHECK_FALSE(bad_dom.error.empty());
  }
}

TEST_CASE("Audit P0/HIGH fixes: BUG-07 ALU abs/rel, BUG-08 VLIW DCE, BUG-09 gradients/pv/rel-CF",
          "[gpu][ucode]") {
  SECTION("BUG-07: R500 abs_constants vs relative addressing & active-operand const_slot_count") {
    // 1. abs_constants == 1: const_0_rel_abs / const_1_rel_abs select per-slot |c| abs,
    //    and src_rel_addr MUST remain false for both constant operands.
    {
      AluInstruction alu{};
      alu.vector_opc = AluVectorOpcode::kAdd;
      alu.vector_dest = 0U;
      alu.vector_write_mask = 0xFU;
      alu.abs_constants = true;
      alu.const_0_rel_abs = true;
      alu.const_1_rel_abs = false;
      alu.src_reg = {10U, 20U, 0U};
      alu.src_is_const = {true, true, false};
      alu.src_abs = {true, false, false};
      alu.src_rel_addr = {false, false, false};

      const RawInstructionSlot raw = EncodeAlu(alu);
      const AluInstruction dec = DecodeAlu(raw);
      CHECK(dec.abs_constants);
      CHECK(dec.const_0_rel_abs);
      CHECK_FALSE(dec.const_1_rel_abs);
      CHECK(dec.src_abs[0]);
      CHECK_FALSE(dec.src_abs[1]);
      CHECK_FALSE(dec.src_rel_addr[0]);
      CHECK_FALSE(dec.src_rel_addr[1]);
      CHECK(dec == alu);
    }

    // 2. abs_constants == 0: const_0_rel_abs / const_1_rel_abs select per-slot relative addressing,
    //    and src_abs MUST remain false for both constant operands.
    {
      AluInstruction alu{};
      alu.vector_opc = AluVectorOpcode::kAdd;
      alu.vector_dest = 0U;
      alu.vector_write_mask = 0xFU;
      alu.abs_constants = false;
      alu.const_0_rel_abs = false;
      alu.const_1_rel_abs = true;
      alu.relative_addressing = RelativeRegister::kAddressA0;
      alu.src_reg = {10U, 20U, 0U};
      alu.src_is_const = {true, true, false};
      alu.src_abs = {false, false, false};
      alu.src_rel_addr = {false, true, false};

      const RawInstructionSlot raw = EncodeAlu(alu);
      const AluInstruction dec = DecodeAlu(raw);
      CHECK_FALSE(dec.abs_constants);
      CHECK_FALSE(dec.const_0_rel_abs);
      CHECK(dec.const_1_rel_abs);
      CHECK_FALSE(dec.src_abs[0]);
      CHECK_FALSE(dec.src_abs[1]);
      CHECK_FALSE(dec.src_rel_addr[0]);
      CHECK(dec.src_rel_addr[1]);
      CHECK(dec == alu);
    }

    // 3. Active-operand gating: 1-op vector (kFrac, src1=r1, unused src2 has raw sel=0/is_const=1)
    //    paired with scalar kRecipIeee using constant src3=c5 with const_0_rel_abs=1,
    //    const_1_rel_abs=0. Unused src2 MUST NOT consume const slot 0!
    for (const bool abs_mode : {false, true}) {
      AluInstruction alu{};
      alu.vector_opc = AluVectorOpcode::kFrac;
      alu.scalar_opc = AluScalarOpcode::kRecipIeee;
      alu.vector_dest = 2U;
      alu.vector_write_mask = 0xFU;
      alu.scalar_dest = 3U;
      alu.scalar_write_mask = 0x1U;
      alu.abs_constants = abs_mode;
      alu.const_0_rel_abs = true;
      alu.const_1_rel_abs = false;
      alu.src_reg = {1U, 0U, 5U};
      alu.src_is_const = {false, true, true};  // src2 unused with raw sel == 0!
      alu.src_abs = {false, false, abs_mode};
      alu.src_rel_addr = {false, false, !abs_mode};

      const RawInstructionSlot raw = EncodeAlu(alu);
      const AluInstruction dec = DecodeAlu(raw);
      CHECK_FALSE(dec.src_abs[1]);
      CHECK_FALSE(dec.src_rel_addr[1]);
      CHECK(dec.src_abs[2] == abs_mode);
      CHECK(dec.src_rel_addr[2] == !abs_mode);
      CHECK(dec == alu);
    }

    // 4. Scalar-only ALU (vector_write_mask == 0, unused src1/src2 raw sel=0) + kMulConst0 with
    //    abs_constants == 1: LiftAluInstruction must set abs=true, is_relative=false on const op.
    {
      UcodeProgramBuilder b;
      const std::uint32_t s0 = b.AddAluSlot(AluInstruction{
          .vector_opc = AluVectorOpcode::kAdd,
          .scalar_opc = AluScalarOpcode::kMulConst0,
          .vector_write_mask = 0U,
          .scalar_dest = 1U,
          .scalar_write_mask = 0x1U,
          .abs_constants = true,
          .src_reg = {0U, 0U, 7U},
          .src_is_const = {false, true, true},
          .src_abs = {false, false, true},
          .const_0_rel_abs = true,
          .const_1_rel_abs = false,
      });
      const std::uint32_t s_exp = b.AddAluSlot(AluInstruction{
          .vector_opc = AluVectorOpcode::kMax,
          .vector_dest = 0U,
          .vector_write_mask = 0xFU,
          .export_data = true,
          .src_reg = {1U, 1U, 0U},
          .src_is_const = {false, false, false},
      });
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kAlloc,
          .alloc_type = AllocType::kInterpolators,
          .alloc_size = 0U,
      });
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kExecEnd,
          .address = s0,
          .count = 2U,
      });
      (void)s_exp;
      const CompiledShader res =
          CompileUcodeToMsl4(b.Build(), ShaderType::kPixel, EmitOptions{}, DecodeOptions{},
                             AnalyzeOptions{.run_optimizations = false});
      REQUIRE(res.ok);
      REQUIRE_FALSE(res.ir_module.main_block.stmts.empty());
      const auto& alu0 = res.ir_module.main_block.stmts[0].alu;
      REQUIRE(alu0.has_scalar);
      CHECK(alu0.scalar_operands[0].abs);
      CHECK_FALSE(alu0.scalar_operands[0].is_relative);
    }
  }

  SECTION("BUG-08: VLIW dual-issue backward DCE preserves pre-bundle scalar reads") {
    // Case 1: Pre-bundle producer computes r1.x = c0.x + c1.x.
    //         Dual-issue bundle: ADDv r1.x, r2.x, r3.x (DEAD) || MULs r4.x, r1.x, r1.x (LIVE).
    //         Export oColor0 = r4.xxxx.
    //         DCE MUST eliminate the dead vector write to r1.x while KEEPING r1.x live before
    //         the bundle so the producer of r1.x is NOT deleted!
    {
      UcodeProgramBuilder b;
      const std::uint32_t s0 = b.AddAluSlot(AluInstruction{
          .vector_opc = AluVectorOpcode::kAdd,
          .vector_dest = 1U,
          .vector_write_mask = 0x1U,
          .src_reg = {0U, 1U, 0U},
          .src_is_const = {true, true, false},
      });
      b.AddAluSlot(AluInstruction{
          .vector_opc = AluVectorOpcode::kAdd,
          .scalar_opc = AluScalarOpcode::kMuls,
          .vector_dest = 1U,
          .vector_write_mask = 0x1U,
          .scalar_dest = 4U,
          .scalar_write_mask = 0x1U,
          .src_reg = {2U, 3U, 1U},
          .src_is_const = {false, false, false},
      });
      b.AddAluSlot(AluInstruction{
          .vector_opc = AluVectorOpcode::kMax,
          .vector_dest = 0U,
          .vector_write_mask = 0xFU,
          .export_data = true,
          .src_reg = {4U, 4U, 0U},
          .src_is_const = {false, false, false},
          .src_swiz = {EncodeAluSwizzle({SwizzleChannel::kX, SwizzleChannel::kX, SwizzleChannel::kX,
                                         SwizzleChannel::kX}),
                       EncodeAluSwizzle({SwizzleChannel::kX, SwizzleChannel::kX, SwizzleChannel::kX,
                                         SwizzleChannel::kX}),
                       0x00U},
      });
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kAlloc,
          .alloc_type = AllocType::kInterpolators,
          .alloc_size = 0U,
      });
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kExecEnd,
          .address = s0,
          .count = 3U,
      });

      const CompiledShader res = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
      REQUIRE(res.ok);
      // Producer of r1.x (c0 + c1) MUST survive, and dead vector half of bundle must be pruned.
      REQUIRE(res.ir_module.main_block.stmts.size() >= 3U);
      const auto& prod = res.ir_module.main_block.stmts[0].alu;
      CHECK(prod.has_vector);
      CHECK(prod.vector_dst_gpr == 1U);
      CHECK(prod.vector_write_mask == 0x1U);
      const auto& bundle = res.ir_module.main_block.stmts[1].alu;
      CHECK_FALSE(bundle.has_vector);
      CHECK(bundle.has_scalar);
      CHECK(bundle.scalar_dst_gpr == 4U);
    }

    // Case 2: Both r1.x (vector write) and r4.x (scalar write reading pre-bundle r1.x) are LIVE
    //         after the bundle. Pre-bundle producer of r1.x MUST STILL survive!
    {
      UcodeProgramBuilder b;
      const std::uint32_t s0 = b.AddAluSlot(AluInstruction{
          .vector_opc = AluVectorOpcode::kAdd,
          .vector_dest = 1U,
          .vector_write_mask = 0x1U,
          .src_reg = {0U, 1U, 0U},
          .src_is_const = {true, true, false},
      });
      b.AddAluSlot(AluInstruction{
          .vector_opc = AluVectorOpcode::kAdd,
          .scalar_opc = AluScalarOpcode::kMuls,
          .vector_dest = 1U,
          .vector_write_mask = 0x1U,
          .scalar_dest = 4U,
          .scalar_write_mask = 0x1U,
          .src_reg = {2U, 3U, 1U},
          .src_is_const = {true, true, false},
      });
      b.AddAluSlot(AluInstruction{
          .vector_opc = AluVectorOpcode::kAdd,
          .vector_dest = 0U,
          .vector_write_mask = 0xFU,
          .export_data = true,
          .src_reg = {1U, 4U, 0U},
          .src_is_const = {false, false, false},
      });
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kAlloc,
          .alloc_type = AllocType::kInterpolators,
          .alloc_size = 0U,
      });
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kExecEnd,
          .address = s0,
          .count = 3U,
      });

      const CompiledShader res = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
      REQUIRE(res.ok);
      REQUIRE(res.ir_module.main_block.stmts.size() >= 3U);
      CHECK(res.ir_module.main_block.stmts[0].alu.has_vector);
      CHECK(res.ir_module.main_block.stmts[0].alu.vector_dst_gpr == 1U);
      CHECK(res.ir_module.main_block.stmts[1].alu.has_vector);
      CHECK(res.ir_module.main_block.stmts[1].alu.has_scalar);
    }
  }

  SECTION("BUG-09(a): kSetTextureGradientsH/V force 3 live coordinate lanes (.xyz) in DCE & meta") {
    UcodeProgramBuilder b;
    // Compute r2.xyz from c0 + r0 (interpolator r0.xyz), then pass r2 to setGradientH/V with raw
    // dimension == k1D (0), then sample 3D texture using explicit gradients.
    const std::uint32_t s_alu = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 2U,
        .vector_write_mask = 0x7U,  // .xyz
        .src_reg = {0U, 0U, 0U},
        .src_is_const = {false, true, false},
    });
    TextureFetchInstruction grad_h{};
    grad_h.opcode = FetchOpcode::kSetTextureGradientsH;
    grad_h.src_reg = 2U;
    grad_h.dimension = TextureDimension::k1D;  // Hardware encodes 0 even for 3D gradients!
    grad_h.src_swiz =
        EncodeTextureSrcSwizzle({SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ});
    const std::uint32_t s_gh = b.AddTFetchSlot(grad_h);

    TextureFetchInstruction grad_v{};
    grad_v.opcode = FetchOpcode::kSetTextureGradientsV;
    grad_v.src_reg =
        1U;  // Unwritten interpolator r1.xyz (partially written r1.x before? test .yz!)
    grad_v.dimension = TextureDimension::k1D;
    grad_v.src_swiz =
        EncodeTextureSrcSwizzle({SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ});
    b.AddTFetchSlot(grad_v);

    TextureFetchInstruction sample3d{};
    sample3d.opcode = FetchOpcode::kTextureFetch;
    sample3d.src_reg = 0U;
    sample3d.dst_reg = 3U;
    sample3d.const_index = 0U;
    sample3d.dimension = TextureDimension::k3D;
    sample3d.use_computed_lod = false;
    sample3d.src_swiz =
        EncodeTextureSrcSwizzle({SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ});
    sample3d.dst_swiz = EncodeFetchDstSwizzle(
        {SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ, SwizzleChannel::kW});
    b.AddTFetchSlot(sample3d);

    // Partial write to r1.x before grad_v reads r1.xyz -> r1.yz unread => r1 MUST be an
    // interpolator in MetadataCollector!
    const std::uint32_t s_r1x = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 1U,
        .vector_write_mask = 0x1U,
        .src_reg = {1U, 1U, 0U},
        .src_is_const = {true, true, false},
    });
    const std::uint32_t s_exp = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {3U, 3U, 0U},
        .src_is_const = {false, false, false},
    });

    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s_r1x,
        .count = 1U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s_alu,
        .count = 1U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s_gh,
        .count = 3U,
        .serialize = MakeFetchSequence(3U, true),
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s_exp,
        .count = 1U,
    });

    const CompiledShader res = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
    REQUIRE(res.ok);
    // MetadataCollector must detect r1 as an interpolator via .yz read in grad_v!
    CHECK((res.ir_module.metadata.interpolator_mask & (1U << 1U)) != 0U);
    // DCE must keep ALL 3 channels (.xyz == 0x7) of the r2 gradient producer alive!
    bool found_r2_xyz = false;
    for (const auto& stmt : res.ir_module.main_block.stmts) {
      if (stmt.kind == ShaderStmtKind::kAlu && stmt.alu.has_vector &&
          stmt.alu.vector_dst_gpr == 2U) {
        found_r2_xyz = (stmt.alu.vector_write_mask == 0x7U);
      }
    }
    CHECK(found_r2_xyz);
  }

  SECTION("BUG-09(b): FoldBlockConstants preserves all 4 lanes on folded vector temporaries (pv)") {
    // Subcase 1: r1 has all 4 lanes known (1, 2, 3, 4). Partial-mask ADDv r2.x, r1, r1 must fold
    //            to immediate (2, 4, 6, 8) (NOT (2, 0, 0, 0)!) so subsequent pv.yzw reads get
    //            (4, 6, 8)!
    {
      ShaderModule mod{};
      mod.shader_type = ShaderType::kPixel;

      ShaderStmt def_r1{};
      def_r1.kind = ShaderStmtKind::kAlu;
      def_r1.alu.has_vector = true;
      def_r1.alu.vector_ssa_id = mod.AllocateSsaId();
      def_r1.alu.vector_opc = AluVectorOpcode::kMax;
      def_r1.alu.vector_operand_count = 2U;
      def_r1.alu.vector_operands[0] = IrOperand::MakeImmediate(1.0F, 2.0F, 3.0F, 4.0F);
      def_r1.alu.vector_operands[1] = def_r1.alu.vector_operands[0];
      def_r1.alu.vector_writes_gpr = true;
      def_r1.alu.vector_dst_gpr = 1U;
      def_r1.alu.vector_write_mask = 0xFU;
      mod.main_block.stmts.push_back(def_r1);

      // ADDv r2.x, r1, r1 (only .x written to r2, but pv.xyzw == (2, 4, 6, 8)!)
      ShaderStmt add_r2x{};
      add_r2x.kind = ShaderStmtKind::kAlu;
      add_r2x.alu.has_vector = true;
      add_r2x.alu.vector_ssa_id = mod.AllocateSsaId();
      add_r2x.alu.vector_opc = AluVectorOpcode::kAdd;
      add_r2x.alu.vector_operand_count = 2U;
      IrOperand op_r1{};
      op_r1.kind = IrOperandKind::kGpr;
      op_r1.index = 1U;
      add_r2x.alu.vector_operands[0] = op_r1;
      add_r2x.alu.vector_operands[1] = op_r1;
      add_r2x.alu.vector_writes_gpr = true;
      add_r2x.alu.vector_dst_gpr = 2U;
      add_r2x.alu.vector_write_mask = 0x1U;
      mod.main_block.stmts.push_back(add_r2x);

      // Export pv directly so pv is live across add_r2x!
      ShaderStmt exp_pv{};
      exp_pv.kind = ShaderStmtKind::kAlu;
      exp_pv.alu.has_vector = true;
      exp_pv.alu.vector_ssa_id = mod.AllocateSsaId();
      exp_pv.alu.vector_opc = AluVectorOpcode::kMax;
      exp_pv.alu.vector_operand_count = 2U;
      IrOperand op_pv{};
      op_pv.kind = IrOperandKind::kPrevVector;
      exp_pv.alu.vector_operands[0] = op_pv;
      exp_pv.alu.vector_operands[1] = op_pv;
      exp_pv.alu.vector_write_mask = 0xFU;
      mod.main_block.stmts.push_back(exp_pv);

      ShaderStmt exp{};
      exp.kind = ShaderStmtKind::kExport;
      exp.export_stmt.target = IrExportTarget::kColor;
      exp.export_stmt.target_index = 0U;
      exp.export_stmt.write_mask = 0xFU;
      exp.export_stmt.source_ssa_id = exp_pv.alu.vector_ssa_id;
      mod.main_block.stmts.push_back(exp);

      (void)OptimizeShaderModule(mod);
      bool found_folded_pv = false;
      for (const auto& stmt : mod.main_block.stmts) {
        if (stmt.kind == ShaderStmtKind::kAlu && stmt.alu.has_vector &&
            stmt.alu.vector_operands[0].kind == IrOperandKind::kImmediate) {
          const auto& imm = stmt.alu.vector_operands[0].imm;
          if (imm[0] == 2.0F) {
            CHECK(imm[1] == 4.0F);
            CHECK(imm[2] == 6.0F);
            CHECK(imm[3] == 8.0F);
            found_folded_pv = true;
          }
        }
      }
      CHECK(found_folded_pv);
    }

    // Subcase 2: r1.x is known (1.0), r1.yzw are unknown runtime values. Partial-mask ADDv r2.x,
    //            r1, r1 followed by pv read MUST NOT fold r1 to (1, 0, 0, 0)!
    {
      ShaderModule mod{};
      mod.shader_type = ShaderType::kPixel;

      ShaderStmt def_r1x{};
      def_r1x.kind = ShaderStmtKind::kAlu;
      def_r1x.alu.has_vector = true;
      def_r1x.alu.vector_ssa_id = mod.AllocateSsaId();
      def_r1x.alu.vector_opc = AluVectorOpcode::kMax;
      def_r1x.alu.vector_operand_count = 2U;
      def_r1x.alu.vector_operands[0] = IrOperand::MakeScalarImmediate(1.0F);
      def_r1x.alu.vector_operands[1] = def_r1x.alu.vector_operands[0];
      def_r1x.alu.vector_writes_gpr = true;
      def_r1x.alu.vector_dst_gpr = 1U;
      def_r1x.alu.vector_write_mask = 0x1U;
      mod.main_block.stmts.push_back(def_r1x);

      ShaderStmt add_r2x{};
      add_r2x.kind = ShaderStmtKind::kAlu;
      add_r2x.alu.has_vector = true;
      add_r2x.alu.vector_ssa_id = mod.AllocateSsaId();
      add_r2x.alu.vector_opc = AluVectorOpcode::kAdd;
      add_r2x.alu.vector_operand_count = 2U;
      IrOperand op_r1{};
      op_r1.kind = IrOperandKind::kGpr;
      op_r1.index = 1U;
      add_r2x.alu.vector_operands[0] = op_r1;
      add_r2x.alu.vector_operands[1] = op_r1;
      add_r2x.alu.vector_writes_gpr = true;
      add_r2x.alu.vector_dst_gpr = 2U;
      add_r2x.alu.vector_write_mask = 0x1U;
      mod.main_block.stmts.push_back(add_r2x);

      ShaderStmt exp_pv{};
      exp_pv.kind = ShaderStmtKind::kAlu;
      exp_pv.alu.has_vector = true;
      exp_pv.alu.vector_ssa_id = mod.AllocateSsaId();
      exp_pv.alu.vector_opc = AluVectorOpcode::kMax;
      exp_pv.alu.vector_operand_count = 2U;
      IrOperand op_pv{};
      op_pv.kind = IrOperandKind::kPrevVector;
      exp_pv.alu.vector_operands[0] = op_pv;
      exp_pv.alu.vector_operands[1] = op_pv;
      exp_pv.alu.vector_write_mask = 0xFU;
      mod.main_block.stmts.push_back(exp_pv);

      ShaderStmt exp{};
      exp.kind = ShaderStmtKind::kExport;
      exp.export_stmt.target = IrExportTarget::kColor;
      exp.export_stmt.target_index = 0U;
      exp.export_stmt.write_mask = 0xFU;
      exp.export_stmt.source_ssa_id = exp_pv.alu.vector_ssa_id;
      mod.main_block.stmts.push_back(exp);

      (void)OptimizeShaderModule(mod);
      bool found_unfolded_add = false;
      for (const auto& stmt : mod.main_block.stmts) {
        if (stmt.kind == ShaderStmtKind::kAlu && stmt.alu.has_vector &&
            stmt.alu.vector_opc == AluVectorOpcode::kAdd) {
          CHECK(stmt.alu.vector_operands[0].kind == IrOperandKind::kGpr);
          CHECK(stmt.alu.vector_operands[1].kind == IrOperandKind::kGpr);
          found_unfolded_add = true;
        }
      }
      CHECK(found_unfolded_add);
    }
  }

  SECTION("BUG-09(c): AddressingMode::kRelative CF targets (forward/backward Jmp, Call, Loop)") {
    // 1. Structured relative LoopStart, diamond CondJmp (forward), and relative CondCall (forward).
    {
      UcodeProgramBuilder b;
      const std::uint32_t s_loop = b.AddAluSlot(AluInstruction{
          .vector_opc = AluVectorOpcode::kAdd,
          .vector_dest = 1U,
          .vector_write_mask = 0xFU,
          .src_reg = {1U, 0U, 0U},
          .src_is_const = {false, true, false},
      });
      const std::uint32_t s_then = b.AddAluSlot(AluInstruction{
          .vector_opc = AluVectorOpcode::kMul,
          .vector_dest = 1U,
          .vector_write_mask = 0xFU,
          .src_reg = {1U, 1U, 0U},
          .src_is_const = {false, true, false},
      });
      const std::uint32_t s_else = b.AddAluSlot(AluInstruction{
          .vector_opc = AluVectorOpcode::kAdd,
          .vector_dest = 1U,
          .vector_write_mask = 0xFU,
          .src_reg = {1U, 2U, 0U},
          .src_is_const = {false, true, false},
      });
      const std::uint32_t s_sub = b.AddAluSlot(AluInstruction{
          .vector_opc = AluVectorOpcode::kAdd,
          .vector_dest = 1U,
          .vector_write_mask = 0xFU,
          .src_reg = {1U, 3U, 0U},
          .src_is_const = {false, true, false},
      });
      const std::uint32_t s_exp = b.AddAluSlot(AluInstruction{
          .vector_opc = AluVectorOpcode::kMax,
          .vector_dest = 0U,
          .vector_write_mask = 0xFU,
          .export_data = true,
          .src_reg = {1U, 1U, 0U},
          .src_is_const = {false, false, false},
      });

      // CF[0]: NOP
      b.AddCf(ControlFlowInstruction{.opcode = ControlFlowOpcode::kNop});
      // CF[1]: Relative LoopStart (+3 -> CF[4], directly after LoopEnd at CF[3])
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kLoopStart,
          .addressing_mode = AddressingMode::kRelative,
          .address = 3U,
          .loop_id = 2U,
      });
      // CF[2]: Exec loop body
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kExec,
          .address = s_loop,
          .count = 1U,
      });
      // CF[3]: Relative LoopEnd (-1 -> CF[2])
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kLoopEnd,
          .addressing_mode = AddressingMode::kRelative,
          .address = 1U,
          .loop_id = 2U,
      });
      // CF[4]: Relative CondJmp (+3 -> CF[7] else branch)
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kCondJmp,
          .addressing_mode = AddressingMode::kRelative,
          .address = 3U,
          .bool_addr = 4U,
          .condition = false,
          .direction = false,
      });
      // CF[5]: Then branch
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kExec,
          .address = s_then,
          .count = 1U,
      });
      // CF[6]: Relative unconditional merge jump (+2 -> CF[8])
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kCondJmp,
          .addressing_mode = AddressingMode::kRelative,
          .address = 2U,
          .is_unconditional = true,
          .direction = false,
      });
      // CF[7]: Else branch
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kExec,
          .address = s_else,
          .count = 1U,
      });
      // CF[8]: Relative CondCall (+3 -> CF[11])
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kCondCall,
          .addressing_mode = AddressingMode::kRelative,
          .address = 3U,
          .is_unconditional = true,
          .direction = false,
      });
      // CF[9]: Alloc color
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kAlloc,
          .alloc_type = AllocType::kInterpolators,
          .alloc_size = 0U,
      });
      // CF[10]: ExecEnd export
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kExecEnd,
          .address = s_exp,
          .count = 1U,
      });
      // CF[11]: Subroutine body
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kExec,
          .address = s_sub,
          .count = 1U,
      });
      // CF[12]: Return
      b.AddCf(ControlFlowInstruction{.opcode = ControlFlowOpcode::kReturn});

      const CompiledShader res = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
      REQUIRE(res.ok);
      CHECK(res.warnings.empty());
      CHECK(res.msl_source.find("cf_pc") == std::string::npos);  // Fully structured!
      CHECK(res.msl_source.find("} else {") != std::string::npos);
      CHECK(res.msl_source.find("xenos_sub_11(") != std::string::npos);
    }

    // 2. Relative backward CondJmp (direction=true -> pc - address) lowers to state machine with
    //    exact resolved target_cf_index, plus relative backward CondCall.
    {
      UcodeProgramBuilder b;
      const std::uint32_t s_work = b.AddAluSlot(AluInstruction{
          .vector_opc = AluVectorOpcode::kAdd,
          .vector_dest = 1U,
          .vector_write_mask = 0xFU,
          .src_reg = {1U, 0U, 0U},
          .src_is_const = {false, true, false},
      });
      const std::uint32_t s_exp = b.AddAluSlot(AluInstruction{
          .vector_opc = AluVectorOpcode::kMax,
          .vector_dest = 0U,
          .vector_write_mask = 0xFU,
          .export_data = true,
          .src_reg = {1U, 1U, 0U},
          .src_is_const = {false, false, false},
      });

      // CF[0]: Unconditional relative forward jump (+3 -> CF[3]) over subroutine at CF[1..2]
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kCondJmp,
          .addressing_mode = AddressingMode::kRelative,
          .address = 3U,
          .is_unconditional = true,
          .direction = false,
      });
      // CF[1]: Subroutine at CF[1]
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kExec,
          .address = s_work,
          .count = 1U,
      });
      // CF[2]: Return
      b.AddCf(ControlFlowInstruction{.opcode = ControlFlowOpcode::kReturn});
      // CF[3]: Main loop entry (Exec)
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kExec,
          .address = s_work,
          .count = 1U,
      });
      // CF[4]: Relative backward CondCall (-3 -> CF[1])
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kCondCall,
          .addressing_mode = AddressingMode::kRelative,
          .address = 3U,
          .is_unconditional = true,
          .direction = true,
      });
      // CF[5]: Relative backward CondJmp (-2 -> CF[3]) when b[0] == true
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kCondJmp,
          .addressing_mode = AddressingMode::kRelative,
          .address = 2U,
          .bool_addr = 0U,
          .condition = true,
          .direction = true,
      });
      // CF[6]: Alloc + CF[7]: ExecEnd
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kAlloc,
          .alloc_type = AllocType::kInterpolators,
          .alloc_size = 0U,
      });
      b.AddCf(ControlFlowInstruction{
          .opcode = ControlFlowOpcode::kExecEnd,
          .address = s_exp,
          .count = 1U,
      });

      const CompiledShader res = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
      REQUIRE(res.ok);
      CHECK(res.warnings.empty());
      CHECK(res.msl_source.find("cf_pc = 3u;") != std::string::npos);
      CHECK(res.msl_source.find("xenos_sub_1(") != std::string::npos);
    }
  }
}

TEST_CASE("Sprint 3 Track 1: UCP, lod_bias/getBCF, BC-PWL, interpolator qualifiers & 0-mask kill",
          "[gpu][ucode]") {
  SECTION("D3D9-GAP-10: PopulateUserClipPlanes & clip_dist[6] [[clip_distance]] on VS & Mesh VS") {
    RegisterFile regs;
    regs.SetUserClipPlane(0U, {1.0F, 0.0F, 0.0F, 0.5F});
    regs.SetUserClipPlane(2U, {0.0F, 1.0F, 0.0F, -0.25F});
    regs.SetUserClipPlane(4U, {0.0F, 0.0F, 1.0F, 0.0F});

    XelloSystemConstantsLayout sys{};
    // Disabled when ucp_ena == 0.
    regs.Write(Register::kPaClClipCntl, 0U);
    PopulateUserClipPlanes(regs, &sys);
    CHECK(sys.user_clip_plane_mask == 0U);

    // Enabled for planes 0, 2, 4 (0x15).
    regs.Write(Register::kPaClClipCntl, 0x15U);
    PopulateUserClipPlanes(regs, &sys);
    CHECK((sys.user_clip_plane_mask & 0x3FU) == 0x15U);
    CHECK(sys.user_clip_planes[0][0] == 1.0F);
    CHECK(sys.user_clip_planes[0][3] == 0.5F);
    CHECK(sys.user_clip_planes[2][1] == 1.0F);
    CHECK(sys.user_clip_planes[2][3] == -0.25F);
    CHECK(sys.user_clip_planes[4][2] == 1.0F);

    // Disabled when clip_disable (bit 16) is set.
    regs.Write(Register::kPaClClipCntl, 0x15U | (1U << 16U));
    PopulateUserClipPlanes(regs, &sys);
    CHECK(sys.user_clip_plane_mask == 0U);

    // Minimal passthrough vertex shader.
    UcodeProgramBuilder b;
    const std::uint32_t s_pos = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = static_cast<std::uint8_t>(export_position),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kPosition,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s_pos,
        .count = 1U,
    });
    const auto vs_words = b.Build();

    // Default (UCP disabled): no clip_dist emitted.
    const CompiledShader vs_no_ucp = CompileUcodeToMsl4(vs_words, ShaderType::kVertex);
    REQUIRE(vs_no_ucp.ok);
    CHECK(vs_no_ucp.msl_source.find("clip_distance") == std::string::npos);

    // Standard VS with UCP enabled: clip_dist[6] evaluated in guest clip space before ndc_xy_scale.
    EmitOptions vs_ucp_opts{};
    vs_ucp_opts.emit_user_clip_planes = true;
    const CompiledShader vs_ucp = CompileUcodeToMsl4(vs_words, ShaderType::kVertex, vs_ucp_opts);
    REQUIRE(vs_ucp.ok);
    CHECK(vs_ucp.msl_source.find("float clip_dist [[clip_distance]][6];") != std::string::npos);
    const auto vte_pos = vs_ucp.msl_source.find("sys.d3d9_state_flags & 0x40u");
    const auto ucp_pos = vs_ucp.msl_source.find("sys.user_clip_planes[ucp_i]");
    const auto ndc_pos = vs_ucp.msl_source.find("sys.ndc_xy_scale");
    REQUIRE(vte_pos != std::string::npos);
    REQUIRE(ucp_pos != std::string::npos);
    REQUIRE(ndc_pos != std::string::npos);
    CHECK(vte_pos < ucp_pos);
    CHECK(ucp_pos < ndc_pos);

    // Mesh-callable VS with UCP enabled + buffer(7) immediate index path.
    EmitOptions mesh_opts{};
    mesh_opts.emit_mesh_callable_vs = true;
    mesh_opts.emit_user_clip_planes = true;
    const CompiledShader mesh_ucp = CompileUcodeToMsl4(vs_words, ShaderType::kVertex, mesh_opts);
    REQUIRE(mesh_ucp.ok);
    CHECK(mesh_ucp.msl_source.find("float clip_dist[6];") != std::string::npos);
    CHECK(mesh_ucp.msl_source.find("float clip_dist [[clip_distance]][6];") != std::string::npos);
    CHECK(mesh_ucp.msl_source.find("v.clip_dist[ci] = (a.clip_dist[ci] + b.clip_dist[ci])") !=
          std::string::npos);
    CHECK(mesh_ucp.msl_source.find("s.clip_dist[ci] = v.clip_dist[ci];") != std::string::npos);
    CHECK(mesh_ucp.msl_source.find("mesh_immediate_indices [[buffer(7)]]") != std::string::npos);
    CHECK(mesh_ucp.msl_source.find("(mp.flags & 8u) != 0u") != std::string::npos);
  }

  SECTION("D3D9-GAP-11 & D3D9-GAP-08: PackTextureFetchMetaWord, lod_bias, getBCF & BC-PWL decode") {
    // Verify PackTextureFetchMetaWord bit-exact match with MSL xenos_sampler_lod_bias decode.
    auto decode_msl_lod_bias = [](std::uint32_t meta) -> float {
      const std::int32_t signed_raw = static_cast<std::int32_t>(meta << 10U) >> 22;
      return static_cast<float>(signed_raw) * (1.0F / 32.0F);
    };
    const std::uint32_t meta_pos = PackTextureFetchMetaWord(0x60AU, 48, 6U, 7U, 2U, true);
    CHECK((meta_pos & 0xFFFU) == 0x60AU);
    CHECK(decode_msl_lod_bias(meta_pos) == 1.5F);
    CHECK(((meta_pos >> 22U) & 7U) == 6U);
    CHECK(((meta_pos >> 25U) & 7U) == 7U);
    CHECK(((meta_pos >> 28U) & 7U) == 2U);
    CHECK((meta_pos & texture_fetch_meta_pwl_gamma_bit) != 0U);

    const std::uint32_t meta_neg = PackTextureFetchMetaWord(0x688U, -32, 0U, 1U, 6U, false);
    CHECK((meta_neg & 0xFFFU) == 0x688U);
    CHECK(decode_msl_lod_bias(meta_neg) == -1.0F);
    CHECK(((meta_neg >> 28U) & 7U) == 6U);
    CHECK((meta_neg & texture_fetch_meta_pwl_gamma_bit) == 0U);

    // Pixel shader with tfetch2D (slot 5, instr lod_bias = 0 and != 0) + getBCF (slot 3, NO tex_3).
    UcodeProgramBuilder b;
    TextureFetchInstruction tf_zero{};
    tf_zero.opcode = FetchOpcode::kTextureFetch;
    tf_zero.src_reg = 0U;
    tf_zero.dst_reg = 1U;
    tf_zero.const_index = 5U;
    tf_zero.dimension = TextureDimension::k2D;
    tf_zero.use_computed_lod = true;
    tf_zero.lod_bias = 0;
    const std::uint32_t s_f0 = b.AddTFetchSlot(tf_zero);

    TextureFetchInstruction tf_biased = tf_zero;
    tf_biased.dst_reg = 2U;
    tf_biased.lod_bias = 16;  // +1.0 instruction bias
    b.AddTFetchSlot(tf_biased);

    TextureFetchInstruction tf_bcf{};
    tf_bcf.opcode = FetchOpcode::kGetTextureBorderColorFrac;
    tf_bcf.src_reg = 0U;
    tf_bcf.dst_reg = 3U;
    tf_bcf.const_index = 3U;  // Slot 3 has NO kTextureFetch -> must not reference tex_3!
    tf_bcf.dimension = TextureDimension::k2D;
    b.AddTFetchSlot(tf_bcf);

    const std::uint32_t s_comb = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 1U,
        .vector_write_mask = 0xFU,
        .src_reg = {1U, 2U, 0U},
    });
    const std::uint32_t s_exp = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {1U, 3U, 0U},
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s_f0,
        .count = 3U,
        .serialize = MakeFetchSequence(3U, true),
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s_comb,
        .count = 1U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s_exp,
        .count = 1U,
    });

    const CompiledShader ps = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
    REQUIRE(ps.ok);
    CHECK(ps.msl_source.find("inline float xenos_sampler_lod_bias(") != std::string::npos);
    CHECK(ps.msl_source.find("bias(xenos_sampler_lod_bias(fetch_consts, 5u))") !=
          std::string::npos);
    CHECK(ps.msl_source.find("bias(1.0f + xenos_sampler_lod_bias(fetch_consts, 5u))") !=
          std::string::npos);
    CHECK(ps.msl_source.find("inline float xenos_border_color_frac(") != std::string::npos);
    CHECK(ps.msl_source.find("xenos_border_color_frac(fetch_consts, 3u,") != std::string::npos);
    CHECK(ps.msl_source.find("tex_3") == std::string::npos);
    CHECK(ps.msl_source.find("inline float3 xenos_pwl_decode_rgb(") != std::string::npos);
    CHECK(ps.msl_source.find("(sys.texture_pwl_gamma_mask >> 5u) & 1u") != std::string::npos);
    CHECK(ps.msl_source.find("fetch_consts.texture_fetch[5u].w & 0x80000000u") !=
          std::string::npos);
    CHECK(ps.msl_source.find("xenos_pwl_decode_rgb(") != std::string::npos);
  }

  SECTION("Interpolator qualifiers: ComputeInterpolatorQualifierMasks & flat/centroid MSL") {
    RegisterFile regs;
    // Uninitialized SQ_INTERPOLATOR_CNTL == 0 -> all smooth/center defaults.
    auto masks = ComputeInterpolatorQualifierMasks(regs);
    CHECK(masks.flat_mask == 0U);
    CHECK(masks.centroid_mask == 0U);

    // Retail RE5 SQ_INTERPOLATOR_CNTL = 0x00010001 at 1x MSAA -> interp0 smooth, no centroid.
    regs.Write(Register::kSqInterpolatorCntl, 0x00010001U);
    masks = ComputeInterpolatorQualifierMasks(regs);
    CHECK((masks.flat_mask & 1U) == 0U);
    CHECK(masks.centroid_mask == 0U);

    // Explicit flat on interp0 & interp2 (param_shade [15:0] = ~0x5 = 0xFFFA), 4x MSAA,
    // sc_sample_cntl = 2 (kCentroidsAndCenters), sampling_pattern [31:16] = ~0x3 (bits 0 & 1
    // centroid): bit 0 is flat (flat wins over centroid), bit 1 is centroid, bit 2 is flat.
    regs.Write(Register::kRbSurfaceInfo, static_cast<std::uint32_t>(MsaaSamples::k4X) << 16U);
    SqContextMisc ctx_misc{};
    ctx_misc.set_sc_sample_cntl(2U);
    regs.Write(Register::kSqContextMisc, ctx_misc.raw);
    regs.Write(Register::kSqInterpolatorCntl, (0xFFFCU << 16U) | 0xFFFAU);
    masks = ComputeInterpolatorQualifierMasks(regs);
    CHECK(masks.flat_mask == 0x0005U);
    CHECK(masks.centroid_mask == 0x0002U);

    // sc_sample_cntl = 0 (kCentroidsOnly) at 4x MSAA: every non-flat interpolator is centroid.
    regs.Write(Register::kSqContextMisc, 0U);
    masks = ComputeInterpolatorQualifierMasks(regs);
    CHECK(masks.flat_mask == 0x0005U);
    CHECK(masks.centroid_mask == static_cast<std::uint16_t>(~0x0005U));

    // Emit pixel shader with 3 interpolators (0=flat, 1=centroid, 2=default smooth/center).
    UcodeProgramBuilder b;
    const std::uint32_t s_a = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 3U,
        .vector_write_mask = 0xFU,
        .src_reg = {0U, 1U, 0U},
    });
    const std::uint32_t s_exp = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {3U, 2U, 0U},
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s_a,
        .count = 1U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s_exp,
        .count = 1U,
    });

    EmitOptions opts{};
    opts.interpolator_flat_mask = 0x0001U;
    opts.interpolator_centroid_mask = 0x0002U;
    const CompiledShader ps = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel, opts);
    REQUIRE(ps.ok);
    CHECK(ps.msl_source.find("float4 interp0 [[user(interp0), flat]];") != std::string::npos);
    CHECK(ps.msl_source.find("float4 interp1 [[user(interp1), centroid_perspective]];") !=
          std::string::npos);
    CHECK(ps.msl_source.find("float4 interp2 [[user(interp2)]];") != std::string::npos);
  }

  SECTION("Zero-write-mask vector & scalar kill_* instructions survive DCE optimization") {
    // r1 is produced solely to feed zero-write-mask vector killgt & scalar killeq; oColor0
    // exports c0 directly without reading r1. DCE must preserve BOTH kills and r1's producer!
    UcodeProgramBuilder b;
    const std::uint32_t s_prod = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 1U,
        .vector_write_mask = 0xFU,
        .src_reg = {0U, 0U, 0U},
        .src_is_const = {false, true, false},
    });
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kKillGt,
        .scalar_opc = AluScalarOpcode::kKillEq,
        .vector_dest = 2U,
        .vector_write_mask = 0x0U,  // ZERO write mask!
        .scalar_dest = 2U,
        .scalar_write_mask = 0x0U,  // ZERO write mask!
        .export_data = false,
        .src_reg = {1U, 1U, 1U},
        .src_is_const = {false, true, false},
    });
    const std::uint32_t s_exp = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
        .src_is_const = {true, true, false},
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s_prod,
        .count = 2U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s_exp,
        .count = 1U,
    });

    const CompiledShader ps =
        CompileUcodeToMsl4(b.Build(), ShaderType::kPixel, EmitOptions{}, DecodeOptions{},
                           AnalyzeOptions{.run_optimizations = true});
    REQUIRE(ps.ok);
    const auto first_discard = ps.msl_source.find("discard_fragment();");
    REQUIRE(first_discard != std::string::npos);
    const auto second_discard = ps.msl_source.find("discard_fragment();", first_discard + 1U);
    CHECK(second_discard != std::string::npos);
    // Producer of r[1] must also remain live!
    CHECK(ps.msl_source.find("r[1] = ") != std::string::npos);
  }
}

TEST_CASE("Sprint 3 Wave 3: Xenos R500 ALU hardware invariants", "[gpu][ucode][sprint3]") {
  SECTION("RelativeRegister d1[29]: 0 = aL (loop counter), 1 = a0 (address register)") {
    static_assert(static_cast<std::uint8_t>(RelativeRegister::kLoopAL) == 0U);
    static_assert(static_cast<std::uint8_t>(RelativeRegister::kAddressA0) == 1U);

    UcodeProgramBuilder b;
    // Slot 0: maxas r1.x, r0.x (sets a0)
    const std::uint32_t s0 = b.AddAluSlot(AluInstruction{
        .scalar_opc = AluScalarOpcode::kMovAs,
        .scalar_dest = 1U,
        .scalar_write_mask = 0x1U,
        .src_reg = {0U, 0U, 0U},
        .src_swiz = {0U, 0U,
                     EncodeAluSwizzle({SwizzleChannel::kX, SwizzleChannel::kX, SwizzleChannel::kX,
                                       SwizzleChannel::kX})},
    });
    // Slot 1: add r2, c[11 + a0], c[12 + a0] (d1[29] = 1 -> kAddressA0)
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 2U,
        .vector_write_mask = 0xFU,
        .src_reg = {11U, 12U, 0U},
        .src_is_const = {true, true, false},
        .src_rel_addr = {true, true, false},
        .relative_addressing = RelativeRegister::kAddressA0,
        .const_0_rel_abs = true,
        .const_1_rel_abs = true,
    });
    // Slot 2: add oPos, r2, c[20 + aL] (d1[29] = 0 -> kLoopAL)
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = static_cast<std::uint8_t>(export_position),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {2U, 20U, 0U},
        .src_is_const = {false, true, false},
        .src_rel_addr = {false, true, false},
        .relative_addressing = RelativeRegister::kLoopAL,
        .const_0_rel_abs = true,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kPosition,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s0,
        .count = 3U,
    });

    const CompiledShader vs = CompileUcodeToMsl4(b.Build(), ShaderType::kVertex);
    REQUIRE(vs.ok);
    CHECK(vs.msl_source.find("float_consts[clamp(int(11) + a0, 0, 255)]") != std::string::npos);
    CHECK(vs.msl_source.find("float_consts[clamp(int(12) + a0, 0, 255)]") != std::string::npos);
    CHECK(vs.msl_source.find("float_consts[clamp(int(20) + aL, 0, 255)]") != std::string::npos);
  }

  SECTION("export_data unified vector_dest & 0.0f/1.0f constant lanes (Forza 4 / Halo 4 / MCLA)") {
    UcodeProgramBuilder b;
    // Slot 0: Dual-issue vector+scalar export to oPos: vm=0x2 (y=vec), sm=0x1 (x=sca),
    //         srel=0 (leaves zw untouched, matching Forza 4 VS D812C62CE571E841 slot 10).
    const std::uint32_t s0 = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .scalar_opc = AluScalarOpcode::kAdds,
        .vector_dest = static_cast<std::uint8_t>(export_position),
        .vector_write_mask = 0x2U,
        .scalar_dest = 0U,  // Ignored on export_data; must still route to oPos (62), NOT o0!
        .scalar_write_mask = 0x1U,
        .export_data = true,
        .src_reg = {0U, 1U, 0U},
        .src_is_const = {false, true, false},
    });
    // Slot 1: Constant 1.0f (vm & sm = 0x8 -> w=1.0f) + constant 0.0f (srel=1, ~(vm|sm)=0x4 ->
    //         z=0.0f) + vector xy (vm & ~sm = 0x3), matching Halo 4 / MCLA 2D UI shaders.
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .scalar_opc = AluScalarOpcode::kRetainPrev,
        .vector_dest = static_cast<std::uint8_t>(export_position),
        .vector_write_mask = 0xBU,
        .scalar_dest = 0U,
        .scalar_dest_rel = true,
        .scalar_write_mask = 0x8U,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });
    // Slot 2: Pure all-zero export to interp0 (vm=0, sm=0, srel=1 -> out.interp0 = float4(0.0f)).
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0x0U,
        .scalar_dest = 0U,
        .scalar_dest_rel = true,
        .scalar_write_mask = 0x0U,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kPosition,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s0,
        .count = 3U,
    });

    const CompiledShader vs =
        CompileUcodeToMsl4(b.Build(), ShaderType::kVertex, EmitOptions{}, DecodeOptions{},
                           AnalyzeOptions{.run_optimizations = true});
    REQUIRE(vs.ok);
    CHECK(vs.ir_module.metadata.writes_position);
    CHECK(vs.ir_module.metadata.interpolator_mask == 0x1U);
    CHECK(vs.msl_source.find("out.position.y = (v_") != std::string::npos);
    CHECK(vs.msl_source.find("out.position.x = s_") != std::string::npos);
    CHECK(vs.msl_source.find("out.position.w = 1.0f;") != std::string::npos);
    CHECK(vs.msl_source.find("out.position.z = 0.0f;") != std::string::npos);
    CHECK(vs.msl_source.find("out.interp0 = float4(0.0f);") != std::string::npos);
  }

  SECTION("Scalar-const ops (mulsc/addsc/subsc) 8-bit const, temp GPR & W/X swizzle") {
    // 1. Halo 4 pattern: addsc0 with src3_sel=1 (src_is_const[2]=false), raw const 254 (0xFE ->
    //    reg=62, rel=1, abs=1), raw_swiz=0xC1 -> temp_reg = 0 | (1<<1) | (0xC1 & 0x3C) = 2 (r2),
    //    temp_chan = X (raw & 3 = 1 -> Y), const_chan = DecodeAluSwizzle(0xC1)[3] = ((3+3)&3) = Z!
    // 2. Forza 4 pattern: subsc0 with src3_sel=0, const 255, raw_swiz=0x41 -> temp_reg=0 (r0),
    //    temp_chan = Y, const_chan = DecodeAluSwizzle(0x41)[3] = ((1+3)&3) = X -> c255.x - r0.y!
    UcodeProgramBuilder b;
    const std::uint32_t s0 = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .scalar_opc = AluScalarOpcode::kAddConst0,
        .vector_dest = 1U,
        .vector_write_mask = 0xFU,
        .scalar_dest = 3U,
        .scalar_write_mask = 0x1U,
        .src_reg = {0U, 5U, 62U},  // raw 0xFE = 62 | 0x40 (rel) | 0x80 (abs)
        .src_is_const = {false, true, false},
        .src_rel_addr = {false, false, true},
        .src_abs = {false, false, true},
        .src_swiz = {0x00U, 0x00U, 0xC1U},
    });
    b.AddAluSlot(AluInstruction{
        .scalar_opc = AluScalarOpcode::kSubConst0,
        .scalar_dest = 3U,
        .scalar_write_mask = 0x2U,
        .src_reg = {0U, 0U, 255U},
        .src_is_const = {false, false, true},
        .src_swiz = {0x00U, 0x00U, 0x41U},
    });
    // Slot 2: addsc1 with paired vector const + const_1_rel_abs=true (abs_constants=true) ->
    //         c[10] gets abs=true from const_1_rel_abs (NOT const_0_rel_abs=false!).
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMul,
        .scalar_opc = AluScalarOpcode::kAddConst1,
        .vector_dest = 4U,
        .vector_write_mask = 0xFU,
        .scalar_dest = 3U,
        .scalar_write_mask = 0x4U,
        .abs_constants = true,
        .src_reg = {1U, 2U, 10U},
        .src_is_const = {false, true, true},
        .src_swiz = {0x00U, 0x00U, 0x04U},  // temp_reg = 1 | 0 | 4 = r5, c10.w, r5.x
        .const_0_rel_abs = false,
        .const_1_rel_abs = true,
    });
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {3U, 4U, 0U},
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s0,
        .count = 4U,
    });

    const CompiledShader ps =
        CompileUcodeToMsl4(b.Build(), ShaderType::kPixel, EmitOptions{}, DecodeOptions{},
                           AnalyzeOptions{.run_optimizations = false});
    REQUIRE(ps.ok);
    // Slot 0: c[254].z + r[2].y
    CHECK(ps.msl_source.find("(float_consts[254].z + r[2].y)") != std::string::npos);
    // Slot 1: c[255].x - r[0].y
    CHECK(ps.msl_source.find("(float_consts[255].x - r[0].y)") != std::string::npos);
    // Slot 2: fabs(c[10].w) + r[5].x
    CHECK(ps.msl_source.find("(fabs(float_consts[10].w) + r[5].x)") != std::string::npos);
  }

  SECTION("Scalar 2-op & 1-op swizzle convention: operand 0 = W lane, operand 1 = X lane") {
    // Halo 4 52128CD6548D7B57 slot 28: subs r2.x, r3.y, r3.x with raw_swiz = 0xBC ([X,X,Y,Y]):
    //   a = src3_swiz[3] = Y (r3.y), b = src3_swiz[0] = X (r3.x) -> (r[3].y - r[3].x).
    // 1-op rcp r2.y, r3.z with raw_swiz = EncodeAluSwizzle({kX, kX, kX, kZ}) -> xenos_rcp(r[3].z).
    UcodeProgramBuilder b;
    const std::uint32_t s0 = b.AddAluSlot(AluInstruction{
        .scalar_opc = AluScalarOpcode::kSubs,
        .scalar_dest = 2U,
        .scalar_write_mask = 0x1U,
        .src_reg = {0U, 0U, 3U},
        .src_swiz = {0x00U, 0x00U, 0xBCU},
    });
    b.AddAluSlot(AluInstruction{
        .scalar_opc = AluScalarOpcode::kRecipIeee,
        .scalar_dest = 2U,
        .scalar_write_mask = 0x2U,
        .src_reg = {0U, 0U, 3U},
        .src_swiz = {0x00U, 0x00U,
                     EncodeAluSwizzle({SwizzleChannel::kX, SwizzleChannel::kX, SwizzleChannel::kX,
                                       SwizzleChannel::kZ})},
    });
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {2U, 2U, 0U},
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s0,
        .count = 3U,
    });

    const CompiledShader ps =
        CompileUcodeToMsl4(b.Build(), ShaderType::kPixel, EmitOptions{}, DecodeOptions{},
                           AnalyzeOptions{.run_optimizations = false});
    REQUIRE(ps.ok);
    CHECK(ps.msl_source.find("(r[3].y - r[3].x)") != std::string::npos);
    CHECK(ps.msl_source.find("xenos_rcp(r[3].z)") != std::string::npos);
  }
}

TEST_CASE(
    "Sprint 4 P1-3 & P1-1: Killed-pixel memexport guard, const0100 eA.y decode & MSAA qualifiers",
    "[gpu][ucode][sprint4]") {
  SECTION(
      "Pixel shader memexport + kill_gt (main & subroutine, Tier-A & Tier-B ROV) guards flush") {
    UcodeProgramBuilder b;
    // Subroutine at slot 0: kill_gt _, c1, r0
    const std::uint32_t sub_kill = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kKillGt,
        .vector_dest = 0U,
        .vector_write_mask = 0x0U,
        .src_reg = {1U, 0U, 0U},
        .src_is_const = {true, false, false},
    });
    // Main slot 1: mad eA, r0, c2, c0
    const std::uint32_t main_ea = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMulAdd,
        .vector_dest = static_cast<std::uint8_t>(export_mem_addr),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 2U, 0U},
        .src_is_const = {false, true, true},
    });
    // Main slot 2: max eM0, r0, r0
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });
    // Main slot 3: kill_gt _, c1, r0 (after eM0 write!)
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kKillGt,
        .vector_dest = 0U,
        .vector_write_mask = 0x0U,
        .src_reg = {1U, 0U, 0U},
        .src_is_const = {true, false, false},
    });
    // Main slot 4: export color0 = r0
    const std::uint32_t main_col = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });

    // CF 0: call subroutine at CF 5
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kCondCall,
        .address = 5U,
        .is_unconditional = true,
    });
    // CF 1..2: alloc memory + exec main_ea..kill
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kMemory,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = main_ea,
        .count = 3U,
    });
    // CF 3..4: alloc colors + exec_end main_col
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = main_col,
        .count = 1U,
    });
    // CF 5..6: subroutine body (exec sub_kill + return)
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = sub_kill,
        .count = 1U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kReturn,
    });

    const std::vector<std::uint32_t> dwords = b.Build();

    // 1. Tier-A pixel shader with memexport + alpha test:
    const CompiledShader tier_a = CompileUcodeToMsl4(dwords, ShaderType::kPixel);
    REQUIRE(tier_a.ok);
    CHECK(tier_a.memexport_info.active);
    CHECK(tier_a.msl_source.find("bool memexport_killed = false;") != std::string::npos);
    CHECK(tier_a.msl_source.find("XelloPsMemExportQueue memexport_ps_q = {};") !=
          std::string::npos);
    CHECK(tier_a.msl_source.find("thread bool& memexport_killed") != std::string::npos);
    CHECK(tier_a.msl_source.find("memexport_killed = true; memexport_ps_q.count = 0u; "
                                 "memexport_addr_valid = false; memexport_written_mask = 0u; "
                                 "discard_fragment();") != std::string::npos);
    // Mid-shader kMemExportCommit stages into memexport_ps_q instead of flushing early!
    CHECK(tier_a.msl_source.find("xenos_ps_memexport_stage(") != std::string::npos);
    // Retail const0100 eA.y index decode + dynamic stream_const fallback:
    CHECK(tier_a.msl_source.find("if ((ea_bits.y & 0xFF800000u) == 0x4B000000u)") !=
          std::string::npos);
    CHECK(tier_a.msl_source.find("(ea_bits.z >> 20u) == 0x4B0u") != std::string::npos);
    // Tier-A alpha test must run BEFORE epilogue xenos_ps_memexport_commit_all and set
    // memexport_killed:
    const std::size_t pos_alpha = tier_a.msl_source.find("sys.alpha_test_ref");
    const std::size_t pos_epilogue_flush =
        tier_a.msl_source.rfind("if (!memexport_killed) {\n    xenos_ps_memexport_commit_all(");
    REQUIRE(pos_alpha != std::string::npos);
    REQUIRE(pos_epilogue_flush != std::string::npos);
    CHECK(pos_alpha < pos_epilogue_flush);

    // 2. Tier-B ROV pixel shader with memexport ([S6-GPU-04]): memexport commits AFTER
    //    inline [[raster_order_group(0)]] eDRAM OM commit and ONLY when rov_passed_samples > 0u
    //    (never on depth/stencil rejected fragments!).
    EmitOptions rov_opts{};
    rov_opts.rov_edram_mode = true;
    const CompiledShader tier_b = CompileUcodeToMsl4(dwords, ShaderType::kPixel, rov_opts);
    REQUIRE(tier_b.ok);
    const std::size_t rov_om_write = tier_b.msl_source.find("edram_rov_buffer[cw] = packed.x;");
    const std::size_t rov_memexp_call = tier_b.msl_source.rfind("xenos_ps_memexport_commit_all(");
    REQUIRE(rov_om_write != std::string::npos);
    REQUIRE(rov_memexp_call != std::string::npos);
    CHECK(rov_om_write < rov_memexp_call);
    CHECK(tier_b.msl_source.find("if (rov_passed_samples != 0u) {") != std::string::npos);
    CHECK(tier_b.msl_source.find("if (!memexport_killed) {") != std::string::npos);
  }

  SECTION("P1-1: Fragment StageInOut [[flat]] and [[centroid_perspective]] qualifiers") {
    UcodeProgramBuilder b;
    const std::uint32_t s0 = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 1U, 0U},
    });
    (void)b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 2U, 0U},
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s0,
        .count = 2U,
    });

    EmitOptions opts{};
    opts.interpolator_flat_mask = 0x0001U;      // interp0 flat
    opts.interpolator_centroid_mask = 0x0002U;  // interp1 centroid_perspective
    const CompiledShader ps = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel, opts);
    REQUIRE(ps.ok);
    CHECK(ps.msl_source.find("float4 interp0 [[user(interp0), flat]];") != std::string::npos);
    CHECK(ps.msl_source.find("float4 interp1 [[user(interp1), centroid_perspective]];") !=
          std::string::npos);
    CHECK(ps.msl_source.find("float4 interp2 [[user(interp2)]];") != std::string::npos);
  }

  SECTION("Xenos CF bit 11 addressing_mode (0=Absolute, 1=Relative) on raw XDK hex") {
    // Anchor directly to raw XDK fxc.exe hex words from Resident Evil 5 sprite VS
    // (hash 0x5B5ABD832F364147): CF word 1 bit 11 == 0 is ADDRESS_ABSOLUTE, 1 is ADDRESS_RELATIVE.
    const auto cf_slot1 = UnpackControlFlowPair(
        RawInstructionSlot{.dword_0 = 0x00004007U, .dword_1 = 0x6011B000U, .dword_2 = 0x12000000U});
    const ControlFlowInstruction cf2 = DecodeControlFlow(cf_slot1[0]);
    CHECK(cf2.opcode == ControlFlowOpcode::kCondJmp);
    CHECK(cf2.addressing_mode == AddressingMode::kAbsolute);
    CHECK(cf2.address == 7U);
    CHECK(cf2.is_predicated);
    CHECK_FALSE(cf2.condition);

    const ControlFlowInstruction cf2_rel = DecodeControlFlow(
        RawControlFlowWord{.dword_0 = 0x00004007U, .dword_1 = static_cast<std::uint16_t>(0xB800U)});
    CHECK(cf2_rel.opcode == ControlFlowOpcode::kCondJmp);
    CHECK(cf2_rel.addressing_mode == AddressingMode::kRelative);
    CHECK(cf2_rel.address == 7U);

    const auto cf_slot3 = UnpackControlFlowPair(
        RawInstructionSlot{.dword_0 = 0x00002008U, .dword_1 = 0x201FB000U, .dword_2 = 0x12000000U});
    const ControlFlowInstruction cf6 = DecodeControlFlow(cf_slot3[0]);
    CHECK(cf6.opcode == ControlFlowOpcode::kCondJmp);
    CHECK(cf6.addressing_mode == AddressingMode::kAbsolute);
    CHECK(cf6.address == 8U);
    CHECK(cf6.is_unconditional);

    const auto cf_slot4 = UnpackControlFlowPair(
        RawInstructionSlot{.dword_0 = 0x00002021U, .dword_1 = 0x000B1200U, .dword_2 = 0xB0000000U});
    const ControlFlowInstruction cf9 = DecodeControlFlow(cf_slot4[1]);
    CHECK(cf9.opcode == ControlFlowOpcode::kCondJmp);
    CHECK(cf9.addressing_mode == AddressingMode::kAbsolute);
    CHECK(cf9.address == 11U);
    CHECK(cf9.bool_addr == 0U);
    CHECK_FALSE(cf9.condition);

    // Full 47-slot raw XDK ucode for VS_5B5ABD832F364147: with bit 11 == 0 decoded as kAbsolute,
    // CF[2]->CF[7]/CF[6]->CF[8] and CF[9]->CF[11] lower to structured if/else without cf_pc
    // state-machine fallback and execute CF[11..12] (oPos.w = 1.0f / -1.0f) on every path.
    constexpr std::array<std::uint32_t, 47U * 3U> k_re5_sprite_vs_words = {
        0xF9556009U, 0x200F1201U, 0x10000000U,  // slot 000
        0x00004007U, 0x6011B000U, 0x12000000U,  // slot 001
        0x00006017U, 0x201D1200U, 0x12000000U,  // slot 002
        0x00002008U, 0x201FB000U, 0x12000000U,  // slot 003
        0x00002021U, 0x000B1200U, 0xB0000000U,  // slot 004
        0x00004023U, 0x10271200U, 0x10000000U,  // slot 005
        0x00002028U, 0x00005600U, 0xC2000000U,  // slot 006
        0x0000202AU, 0x00001200U, 0xC4000000U,  // slot 007
        0x0000202CU, 0x00002200U, 0x00000000U,  // slot 008
        0x3DF85000U, 0x00393055U, 0x00000008U,  // slot 009
        0x05F82000U, 0x40060688U, 0x00000308U,  // slot 010
        0x05F80000U, 0x401A1217U, 0x00000408U,  // slot 011
        0x05F83000U, 0x400620CAU, 0x00000608U,  // slot 012
        0x05F81000U, 0x40062E0AU, 0x00000708U,  // slot 013
        0xC8030004U, 0x00B0B000U, 0x20000000U,  // slot 014
        0xC8010000U, 0x006C6C00U, 0x21030400U,  // slot 015
        0x740C0004U, 0x00DBAC6CU, 0x2000FF80U,  // slot 016
        0xC8030006U, 0x00C5C600U, 0xA001FC00U,  // slot 017
        0xC8060001U, 0x00BCBC16U, 0xAB03FE03U,  // slot 018
        0xC8010000U, 0x00C6B1B1U, 0x8B01FDFCU,  // slot 019
        0xAC140306U, 0x006C0000U, 0xC80000FCU,  // slot 020
        0xA81E0103U, 0x00A6CB42U, 0x8106FFFCU,  // slot 021
        0xA8810100U, 0x00B16C43U, 0x8003FDFCU,  // slot 022
        0xC42C0300U, 0x005BAC6CU, 0xA1010100U,  // slot 023
        0xC0430301U, 0x001AB16CU, 0xE1030100U,  // slot 024
        0xC8070001U, 0x006DC000U, 0xE1010300U,  // slot 025
        0xC8030003U, 0x006CC500U, 0xE1010300U,  // slot 026
        0xC8010001U, 0x026CC600U, 0xE0030100U,  // slot 027
        0xC8020001U, 0x00B1B100U, 0xE0030100U,  // slot 028
        0xC8030001U, 0x00B0C700U, 0xE0010500U,  // slot 029
        0xC8030001U, 0x00B0B0C7U, 0xEB010404U,  // slot 030
        0xC80C0000U, 0x00DB1B00U, 0xA100FD00U,  // slot 031
        0xC8030001U, 0x00B0C7C7U, 0xEB040504U,  // slot 032
        0xA8100000U, 0x000000C1U, 0xC20000FDU,  // slot 033
        0xC8070002U, 0x006CC000U, 0xE1000200U,  // slot 034
        0xC8020000U, 0x00D0A700U, 0xAF051700U,  // slot 035
        0xB8100000U, 0x01000041U, 0xC2000002U,  // slot 036
        0xAA100000U, 0x00000080U, 0xC2000002U,  // slot 037
        0xC8080002U, 0x006C1B00U, 0xE1000200U,  // slot 038
        0x70080001U, 0x006CC66CU, 0x8680FE04U,  // slot 039
        0xC8010000U, 0x181B1B00U, 0x65FE0200U,  // slot 040
        0xC8080001U, 0x186C6CB1U, 0x8C00FFFFU,  // slot 041
        0x14400100U, 0x000000B1U, 0xE2000005U,  // slot 042
        0xC80F803EU, 0x00000000U, 0xE2010100U,  // slot 043
        0xC803C001U, 0x001A1A00U, 0xE2000000U,  // slot 044
        0xC80F8000U, 0x00222200U, 0xE2020200U,  // slot 045
        0x00000000U, 0x00000000U, 0x00000000U,  // slot 046
    };
    const CompiledShader vs = CompileUcodeToMsl4(k_re5_sprite_vs_words, ShaderType::kVertex);
    REQUIRE(vs.ok);
    CHECK(vs.msl_source.find("cf_pc") == std::string::npos);
    CHECK(vs.msl_source.find("else {") != std::string::npos);
    const std::size_t pos_sge_w = vs.msl_source.find("float_consts[254].zzzz");
    const std::size_t pos_out_pos = vs.msl_source.rfind("out.position =");
    REQUIRE(pos_sge_w != std::string::npos);
    REQUIRE(pos_out_pos != std::string::npos);
    CHECK(pos_sge_w < pos_out_pos);
  }
}

TEST_CASE(
    "Sprint 5 UCODE accuracy: raw-XDK vfetch_mini r0-clobber latch, signed_rf_mode, "
    "tfetch3D LUT vol_mag_filter, and packed border_color_frac",
    "[gpu][ucode][sprint5]") {
  // 1. Raw-XDK hex: `vfetch_full r0, r0.x, vf0` (clobbering r0.x = vertex_id with position X!)
  //    followed by `vfetch_mini r1, vf0` (signed_rf_mode=1, garbage d2[7:0]=0xFF).
  //    Must read `vfetch_latched_vidx` (not clobbered r[0].x), inherit `stride = 8` and
  //    `is_index_rounded = true`, and emit Xenos `signed_rf_mode` `(2*s + 1) / 255.0f`!
  {
    // Slot 0: CF0 = Exec(addr=2, count=2, serialize=0x5 -> fetch,fetch), CF1 = Alloc(position)
    // Slot 1: CF2 = ExecEnd(addr=4, count=1, serialize=0x0 -> alu), CF3 = Nop
    // Slot 2: vfetch_full r0.xyz1, r0.x, vf0 (FMT_32_32_32_FLOAT, rounded=1, stride=8, offset=0)
    // Slot 3: vfetch_mini r1.xyzw, vf0 (FMT_8_8_8_8, signed=1, norm=1, signed_rf=1, offset=3,
    //                                   garbage stride byte 0xFF)
    // Slot 4: ALU export oPos = max(r0, r1)
    constexpr std::array<std::uint32_t, 5U * 3U> k_raw_vfetch_latch_vs = {
        0x00052002U, 0x00001000U, 0xC2000000U,  // slot 0: Exec(2, cnt=2, fetch*2) + Alloc(pos)
        0x00001004U, 0x00002000U, 0x00000000U,  // slot 1: ExecEnd(4, cnt=1, alu) + Nop
        0x00080000U, 0x0039AA88U, 0x00000008U,  // slot 2: vfetch_full r0, r0.x, vf0 (stride=8)
        0x00081000U, 0x40065688U, 0x000003FFU,  // slot 3: vfetch_mini r1, vf0 (off=3, d2_lo=0xFF)
        0xC80F803EU, 0x00000000U, 0xC2000100U,  // slot 4: export oPos = max(r0, r1)
    };

    const VertexFetchInstruction vf_full = DecodeVertexFetch(RawInstructionSlot{
        .dword_0 = k_raw_vfetch_latch_vs[6],
        .dword_1 = k_raw_vfetch_latch_vs[7],
        .dword_2 = k_raw_vfetch_latch_vs[8],
    });
    CHECK_FALSE(vf_full.is_mini_fetch);
    CHECK(vf_full.dst_reg == 0U);
    CHECK(vf_full.stride == 8U);
    CHECK(vf_full.is_index_rounded);

    const VertexFetchInstruction vf_mini = DecodeVertexFetch(RawInstructionSlot{
        .dword_0 = k_raw_vfetch_latch_vs[9],
        .dword_1 = k_raw_vfetch_latch_vs[10],
        .dword_2 = k_raw_vfetch_latch_vs[11],
    });
    CHECK(vf_mini.is_mini_fetch);
    CHECK(vf_mini.dst_reg == 1U);
    CHECK(vf_mini.is_signed);
    CHECK(vf_mini.is_normalized);
    CHECK(vf_mini.signed_rf_mode);
    CHECK(vf_mini.offset == 3);
    CHECK(vf_mini.stride == 0xFFU);  // Raw garbage low byte before analyzer inheritance

    EmitOptions opts{};
    opts.use_rgb_texture_buffers_vfetch = true;
    const CompiledShader vs = CompileUcodeToMsl4(k_raw_vfetch_latch_vs, ShaderType::kVertex, opts);
    REQUIRE(vs.ok);
    REQUIRE(vs.ir_module.metadata.vertex_bindings.size() == 2U);
    // Mini-fetch MUST inherit stride=8 from preceding vfetch_full (ignoring raw 0xFF).
    CHECK(vs.ir_module.metadata.vertex_bindings[1].stride == 8U);
    CHECK(vs.ir_module.metadata.vertex_bindings[1].offset == 3);
    CHECK(vs.ir_module.metadata.vertex_bindings[1].signed_rf_mode);

    // Must latch `vfetch_latched_vidx` BEFORE `r[0]` is overwritten and use `vfetch_latched_vidx`
    // in the mini-fetch dword offset expression `vf_2_vidx * 8 + (3)`!
    const std::size_t round_idx = vs.msl_source.find("int(round(r[0].x))");
    const std::size_t latch_assign = vs.msl_source.find("vfetch_latched_vidx = ");
    const std::size_t r0_write = vs.msl_source.find("r[0].x = ");
    const std::size_t mini_latch_read = vs.msl_source.find(
        "= vfetch_latched_vidx;", latch_assign != std::string::npos ? latch_assign + 1U : 0U);
    const std::size_t mini_use = vs.msl_source.find("_vidx * 8 + (3)");
    REQUIRE(round_idx != std::string::npos);
    REQUIRE(latch_assign != std::string::npos);
    REQUIRE(r0_write != std::string::npos);
    REQUIRE(mini_latch_read != std::string::npos);
    REQUIRE(mini_use != std::string::npos);
    CHECK(latch_assign < r0_write);
    CHECK(r0_write < mini_latch_read);
    CHECK(mini_latch_read < mini_use);
    // Signed RF mode (kNoZero) passes `true` for `signed_rf_mode` to `xenos_vfetch_8_8_8_8`
    // (`xenos_snorm8(..., signed_rf_mode)` -> `(2.0f * float(s) + 1.0f) * (1.0f / 255.0f)`).
    CHECK(vs.msl_source.find("xenos_vfetch_8_8_8_8(guest_ram, ") != std::string::npos);
    CHECK(vs.msl_source.find(", true, true, true)") != std::string::npos);
  }

  // 2. Raw-XDK hex: `vfetch_full _, r0.x, vf0` (dst_swiz=0xFFF -> dst_write_mask == 0) priming the
  //    SQ vertex latch for a subsequent `vfetch_mini r1, vf0` MUST NOT be DCE'd away!
  {
    constexpr std::array<std::uint32_t, 5U * 3U> k_latch_primer_vs = {
        0x00052002U, 0x00001000U, 0xC2000000U,  // Exec(2, cnt=2, fetch*2) + Alloc(pos)
        0x00001004U, 0x00002000U, 0x00000000U,  // ExecEnd(4, cnt=1, alu) + Nop
        0x00080000U, 0x00392FFFU, 0x00000004U,  // vfetch_full _, r0.x, vf0 (all kKeep, stride=4)
        0x00081000U, 0x40262688U, 0x00000100U,  // vfetch_mini r1.xyzw, vf0 (float4, offset=1)
        0xC80F803EU, 0x00000000U, 0xC2010100U,  // export oPos = max(r1, r1)
    };
    const CompiledShader vs = CompileUcodeToMsl4(k_latch_primer_vs, ShaderType::kVertex);
    REQUIRE(vs.ok);
    CHECK(vs.msl_source.find("vfetch_latched_vidx = int(r[0].x);") != std::string::npos);
    CHECK(vs.msl_source.find("= vfetch_latched_vidx;") != std::string::npos);
    CHECK(vs.msl_source.find("_vidx * 4 + (1)") != std::string::npos);
  }

  // 3. Raw-XDK hex: 3D color-grading LUT `tfetch3D r1, r0.xyz, tf2` (VolMagFilter=point vs
  //    UseFetchConst) and `getBCF3D` packed `width | (height << 16)` / `depth` extraction!
  {
    // Slot 0: CF0 = Exec(addr=2, count=2, serialize=0x5 -> fetch,fetch), CF1 = Alloc(colors)
    // Slot 1: CF2 = ExecEnd(addr=4, count=1, serialize=0x0 -> alu), CF3 = Nop
    // Slot 2: tfetch3D r1, r0.xyz, tf2 (Mag=linear, Min=linear, VolMag=point, VolMin=point)
    // Slot 3: getBCF3D r2, r0.xyz, tf2
    // Slot 4: export oC0 = max(r1, r2)
    constexpr std::array<std::uint32_t, 5U * 3U> k_lut3d_point_ps = {
        0x00052002U, 0x00001000U, 0xC4000000U,  // Exec(2, cnt=2, fetch*2) + Alloc(colors)
        0x00001004U, 0x00002000U, 0x00000000U,  // ExecEnd(4, cnt=1, alu) + Nop
        0x90201001U, 0x101F5688U, 0x00008000U,  // tfetch3D r1, r0.xyz, tf2 (Vol=point)
        0x90202010U, 0x101F5688U, 0x00008000U,  // getBCF3D r2, r0.xyz, tf2
        0x000F8000U, 0x00000000U, 0xC2010200U,  // export oC0 = max(r1, r2)
    };
    const CompiledShader ps_point = CompileUcodeToMsl4(k_lut3d_point_ps, ShaderType::kPixel);
    REQUIRE(ps_point.ok);
    CHECK(ps_point.msl_source.find("texture3d<float, access::sample> tex_2 [[texture(2)]]") !=
          std::string::npos);
    CHECK(ps_point.msl_source.find("tex_2.get_depth())") != std::string::npos);
    CHECK(ps_point.msl_source.find("xenos_snap_axis_point(") != std::string::npos);
    // Verify packed tf.x = width | (height << 16) and tf.y = depth | (mip_levels << 16) unpack in
    // xenos_border_color_frac:
    CHECK(ps_point.msl_source.find("((tf.x >> 16u) != 0u) ? (tf.x >> 16u) : tf.y") !=
          std::string::npos);
    CHECK(ps_point.msl_source.find("((tf.x >> 16u) != 0u) ? (tf.y & 0xFFFFu) : tf.z") !=
          std::string::npos);

    // Same 3D LUT with VolMagFilter=UseFetchConst (0x3) & VolMinFilter=UseFetchConst (0x3):
    // emits `xenos_vol_z_coord(fetch_consts, 2u, ..., tex_2.get_depth())` checking bit 16!
    constexpr std::array<std::uint32_t, 5U * 3U> k_lut3d_const_ps = {
        0x00052002U, 0x00001000U, 0xC4000000U, 0x00001004U, 0x00002000U, 0x00000000U,
        0x90201001U, 0x1F1F5688U, 0x00008000U,  // d1[27:24] = 0xF (VolMag/Min = UseFetchConst)
        0x90202010U, 0x1F1F5688U, 0x00008000U, 0x000F8000U, 0x00000000U, 0xC2010200U,
    };
    const CompiledShader ps_const = CompileUcodeToMsl4(k_lut3d_const_ps, ShaderType::kPixel);
    REQUIRE(ps_const.ok);
    CHECK(ps_const.msl_source.find("xenos_vol_z_coord(fetch_consts, 2u, ") != std::string::npos);
    CHECK(ps_const.msl_source.find("0x10000u") != std::string::npos);
  }
}

TEST_CASE(
    "Sprint 5 Wave 2: Unique ALU const slot sharing, 1D getGradients XY liveness, "
    "helper-guarded dynamic PS memexport queue, ROV discard & RGB mini-offset merge",
    "[gpu][ucode][sprint5][wave2]") {
  // 1. [GPU-NEW-04] Duplicate vector constant operand shares R500 port c0 so 3rd operand uses c1.
  {
    AluInstruction alu{};
    alu.vector_opc = AluVectorOpcode::kMulAdd;
    alu.vector_dest = 0U;
    alu.vector_write_mask = 0xFU;
    alu.relative_addressing = RelativeRegister::kAddressA0;
    alu.src_is_const = {true, true, true};
    alu.src_reg = {5U, 5U, 9U};
    alu.src_rel_addr = {true, true, false};  // c[a0 + 5], c[a0 + 5] share c0; c[9] uses abs c1!
    constexpr std::uint8_t k_xyzw_swiz = EncodeAluSwizzle(
        {SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ, SwizzleChannel::kW});
    alu.src_swiz = {k_xyzw_swiz, k_xyzw_swiz, k_xyzw_swiz};

    const RawInstructionSlot encoded = EncodeAlu(alu);
    const AluInstruction decoded = DecodeAlu(encoded);
    CHECK(decoded.const_0_rel_abs);
    CHECK_FALSE(decoded.const_1_rel_abs);
    CHECK(decoded.src_rel_addr[0]);
    CHECK(decoded.src_rel_addr[1]);
    CHECK_FALSE(decoded.src_rel_addr[2]);
    CHECK(decoded.src_reg[2] == 9U);
  }

  // 2. [GPU-NEW-04] kGetTextureGradients on k1D texture keeps both .x and .y channels live.
  {
    UcodeProgramBuilder b;
    // Write r1.xy = r0.xy; if kGetTextureGradients only marked 1D (.x) live, DCE would strip .y!
    const std::uint32_t s_mov = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 1U,
        .vector_write_mask = 0x3U,  // .xy
        .src_reg = {0U, 0U, 0U},
        .src_is_const = {false, false, false},
    });
    TextureFetchInstruction grad_tf{};
    grad_tf.opcode = FetchOpcode::kGetTextureGradients;
    grad_tf.const_index = 0U;
    grad_tf.src_reg = 1U;
    grad_tf.dst_reg = 2U;
    grad_tf.dimension = TextureDimension::k1D;
    const std::uint32_t s_grad = b.AddTFetchSlot(grad_tf);
    const std::uint32_t s_out = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {2U, 2U, 0U},
        .src_is_const = {false, false, false},
    });
    CHECK(s_mov == 0U);
    CHECK(s_grad == 1U);
    CHECK(s_out == 2U);
    (void)b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = 0U,
        .count = 2U,
        .serialize = 0x4U,  // instr 0 = ALU (0), instr 1 = Fetch (1 << 2)
    });
    (void)b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
    });
    (void)b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = 2U,
        .count = 1U,
        .serialize = 0U,
    });

    const CompiledShader ps = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
    REQUIRE(ps.ok);
    REQUIRE(!ps.ir_module.main_block.stmts.empty());
    CHECK(ps.ir_module.main_block.stmts[0].alu.vector_write_mask == 0x3U);
  }

  // 3. [GPU-NEW-03] & [GPU-NEW-06]: PS with 6 memexport stages before kill sizes queue to [6] with
  //    zero mid-shader flush, guards commit with !simd_is_helper_thread(), and ROV emits discard!
  {
    UcodeProgramBuilder ps_b;
    for (std::uint32_t k = 0U; k < 6U; ++k) {
      (void)ps_b.AddAluSlot(AluInstruction{
          .vector_opc = AluVectorOpcode::kMulAdd,
          .vector_dest = 32U,  // eA
          .vector_write_mask = 0xFU,
          .export_data = true,
          .src_reg = {0U, static_cast<std::uint8_t>(2U + k), 0U},
          .src_is_const = {false, true, true},
      });
      (void)ps_b.AddAluSlot(AluInstruction{
          .vector_opc = AluVectorOpcode::kMax,
          .vector_dest = 33U,  // eM0
          .vector_write_mask = 0xFU,
          .export_data = true,
          .src_reg = {0U, 0U, 0U},
          .src_is_const = {false, false, false},
      });
    }
    (void)ps_b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kKillGt,
        .vector_dest = 0U,
        .vector_write_mask = 0U,
        .src_reg = {1U, 0U, 0U},
        .src_is_const = {true, false, false},
    });
    (void)ps_b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
        .src_is_const = {false, false, false},
    });

    (void)ps_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kMemory,
    });
    (void)ps_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = 0U,
        .count = 6U,
    });
    (void)ps_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = 6U,
        .count = 6U,
    });
    (void)ps_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
    });
    (void)ps_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = 12U,
        .count = 2U,
    });
    const auto ucode = ps_b.Build();

    EmitOptions rov_opts{};
    rov_opts.enable_memexport = true;
    rov_opts.rov_edram_mode = true;
    const CompiledShader ps_rov = CompileUcodeToMsl4(ucode, ShaderType::kPixel, rov_opts);
    REQUIRE(ps_rov.ok);
    CHECK(ps_rov.msl_source.find("uint4 addr[6];") != std::string::npos);
    CHECK(ps_rov.msl_source.find("if (q.count < 6u)") != std::string::npos);
    CHECK(ps_rov.msl_source.find("simd_is_helper_thread()") != std::string::npos);
    // xenos_ps_memexport_stage must NEVER call xenos_memexport_flush mid-shader before kill!
    const std::size_t stage_pos = ps_rov.msl_source.find("inline void xenos_ps_memexport_stage(");
    const std::size_t commit_pos =
        ps_rov.msl_source.find("inline void xenos_ps_memexport_commit_all(");
    REQUIRE(stage_pos != std::string::npos);
    REQUIRE(commit_pos != std::string::npos);
    const std::string stage_body = ps_rov.msl_source.substr(stage_pos, commit_pos - stage_pos);
    CHECK(stage_body.find("xenos_memexport_flush(") == std::string::npos);
    // [S6-GPU-04]: Inline ROV OM tracks exact passed sample count directly on the entry point's
    // [[raster_order_group(0)]] buffer, updates [[buffer(6)]] atomic occlusion counter, and
    // preserves zfail_op != KEEP stencil writes without early discard.
    CHECK(ps_rov.msl_source.find("inline uint xenos_rov_edram_om_commit(") == std::string::npos);
    CHECK(ps_rov.msl_source.find("device atomic_uint* rov_occlusion_counter [[buffer(6)]]") !=
          std::string::npos);
    CHECK(ps_rov.msl_source.find("uint rov_passed_samples = 0u;") != std::string::npos);
    CHECK(ps_rov.msl_source.find("edram_rov_buffer[cw] = packed.x;") != std::string::npos);
    CHECK(ps_rov.msl_source.find("} else if (!rov_wrote_ds_on_fail) {") != std::string::npos);
  }

  // 4. [GPU-NEW-01] RGB32Float vfetch_full + vfetch_mini on same vf0 merges max offset_dwords, and
  //    VS memexport does NOT emit fragment-only simd_is_helper_thread().
  {
    constexpr std::array<std::uint32_t, 5U * 3U> k_rgb_mini_vs = {
        0x00052002U, 0x00001000U, 0xC2000000U,  // Exec(2, cnt=2, fetch*2) + Alloc(pos)
        0x00001004U, 0x00002000U, 0x00000000U,  // ExecEnd(4, cnt=1, alu) + Nop
        0x00001000U, 0x00392688U, 0x00000006U,  // vfetch_full r1, r0.x, vf0 (k32_32_32Float, str=6)
        0x00002000U, 0x40392688U, 0x00000300U,  // vfetch_mini r2, vf0 (k32_32_32Float, offset=3)
        0xC80F803EU, 0x00000000U, 0xC2010200U,  // export oPos = max(r1, r2)
    };
    EmitOptions vs_opts{};
    vs_opts.use_rgb_texture_buffers_vfetch = true;
    const CompiledShader vs = CompileUcodeToMsl4(k_rgb_mini_vs, ShaderType::kVertex, vs_opts);
    REQUIRE(vs.ok);
    REQUIRE(vs.rgb_vfetch_bindings.size() == 1U);
    CHECK(vs.rgb_vfetch_bindings[0].fetch_slot == 0U);
    CHECK(vs.rgb_vfetch_bindings[0].stride_dwords == 6U);
    CHECK(vs.rgb_vfetch_bindings[0].offset_dwords == 3);
    CHECK(vs.msl_source.find("simd_is_helper_thread") == std::string::npos);
  }

  // 5. Verify raw-XDK k_latch_vs (0x2004C400 AllocType::kInterpolators) & k_passthru_ps emit
  //    out.position, out.o0, vfetch_latched_vidx, and out.color0 with uses_memexport == false.
  {
    constexpr std::array<std::uint32_t, 6U * 3U> k_latch_vs = {
        0x00052002U, 0x00001000U, 0xC2000000U, 0x00000001U, 0x2004C400U, 0x20000000U,
        0x00080000U, 0x00262688U, 0x00000008U, 0x00081000U, 0x40262688U, 0x000004FFU,
        0xC80F803EU, 0x00000000U, 0xC2000000U, 0xC80F8000U, 0x00000000U, 0xC2010100U,
    };
    constexpr std::array<std::uint32_t, 2U * 3U> k_passthru_ps = {
        0x00000000U, 0x1001C400U, 0x20000000U, 0xC80F8000U, 0x00000000U, 0xC2000000U,
    };
    const CompiledShader lvs = CompileUcodeToMsl4(k_latch_vs, ShaderType::kVertex);
    const CompiledShader lps = CompileUcodeToMsl4(k_passthru_ps, ShaderType::kPixel);
    REQUIRE(lvs.ok);
    REQUIRE(lps.ok);
    CHECK_FALSE(lvs.ir_module.metadata.uses_memexport);
    CHECK(lvs.ir_module.metadata.writes_position);
    CHECK(lvs.ir_module.metadata.interpolator_mask == 0x1U);
    CHECK(lvs.msl_source.find("vfetch_latched_vidx = vf_1_vidx;") != std::string::npos);
    CHECK(lvs.msl_source.find("int vf_2_vidx = vfetch_latched_vidx;") != std::string::npos);
    CHECK(lvs.msl_source.find("vf_2_vidx * 8 + (4)") != std::string::npos);
    CHECK(lps.ir_module.metadata.interpolator_mask == 0x1U);
    CHECK(lps.ir_module.metadata.color_target_mask == 0x1U);
  }
}

TEST_CASE("Sprint 7: Raw-XDK reserved scalar clamp, addsc0 c0/c1, exp_bias, tex_ea & ROV OM",
          "[gpu][ucode]") {
  // 1. Diablo III Hero Creation VS (0x6C5797C1D193ECAB): reserved scalar_opc (51..63) with
  //    scalar_clamp = true must NEVER emit invalid `saturate()` — emits valid `saturate(0.0f)`
  //    when scalar_write_mask != 0 and elides no-op reserved scalar slots when write_mask == 0.
  {
    // Raw ALU slot with scalar_opc=55 (0x37 in d0[31:26]), scalar_clamp=1 (bit 25),
    // scalar_write_mask=0x1 (d0[23:20]), scalar_dest=2 (d0[13:8]), plus vector add oPos.
    constexpr std::uint32_t k_reserved_scalar_written_d0 =
        (55U << 26U) | (1U << 25U) | (0x1U << 20U) | (2U << 8U);
    // Raw ALU slot with scalar_opc=63 (0x3F), scalar_clamp=1, scalar_write_mask=0, vector export
    // oPos = max(r0, r2).
    constexpr std::uint32_t k_reserved_scalar_nop_d0 =
        (63U << 26U) | (1U << 25U) | (0xFU << 16U) | (1U << 15U) | 62U;
    // Raw ALU slot with reserved vector_opc=31 (0x1F in d2[28:24]), vector_clamp=1, write_mask=0xF.
    constexpr std::uint32_t k_reserved_vec_d0 =
        (static_cast<std::uint32_t>(AluScalarOpcode::kRetainPrev) << 26U) | (1U << 24U) |
        (0xFU << 16U) | 1U;
    constexpr std::uint32_t k_reserved_vec_d2 = (31U << 24U) | (1U << 31U) | (1U << 30U);

    // CF0: Alloc(pos, size=0), CF1: ExecEnd(addr=1, cnt=3, alu*3)
    constexpr std::array<std::uint32_t, 4U * 3U> k_reserved_vs = {
        0x00000000U,
        0x3001C200U,
        0x20000000U,  // Alloc(pos) + ExecEnd(1, cnt=3)
        k_reserved_scalar_written_d0,
        0x00000000U,
        0xE0000000U,  // reserved scalar_opc=55 clamp
        k_reserved_vec_d0,
        0x00000000U,
        k_reserved_vec_d2,  // reserved vector_opc=31 clamp
        k_reserved_scalar_nop_d0,
        0x00000000U,
        0xC2010200U,  // export oPos = max(r1, r2)
    };
    const AluInstruction dec_nop = DecodeAlu(RawInstructionSlot{
        .dword_0 = k_reserved_scalar_nop_d0, .dword_1 = 0x00000000U, .dword_2 = 0xC2010200U});
    CHECK_FALSE(dec_nop.has_scalar_op());
    CHECK(AluScalarOperandCount(static_cast<AluScalarOpcode>(55U)) == 0U);
    CHECK(AluVectorOperandCount(static_cast<AluVectorOpcode>(31U)) == 0U);

    const CompiledShader vs = CompileUcodeToMsl4(k_reserved_vs, ShaderType::kVertex);
    REQUIRE(vs.ok);
    CHECK(vs.msl_source.find("saturate()") == std::string::npos);
    CHECK(vs.msl_source.find("saturate(0.0f)") != std::string::npos);
    CHECK(vs.msl_source.find("saturate(float4(0.0f))") != std::string::npos);
  }

  // 2. [S6-GPU-04] Raw-XDK DecodeAlu & EncodeAlu symmetry for addsc0 + distinct vector const:
  //    addsc0 owns constant port c0 (const_0_rel_abs) regardless of src3_sel, while vector const
  //    at src2 with a distinct register index routes to port c1 (const_1_rel_abs).
  {
    AluInstruction alu{};
    alu.vector_opc = AluVectorOpcode::kAdd;
    alu.scalar_opc = AluScalarOpcode::kAddConst0;
    alu.vector_dest = 1U;
    alu.vector_write_mask = 0xFU;
    alu.scalar_dest = 2U;
    alu.scalar_write_mask = 0x1U;
    alu.abs_constants = true;
    alu.src_reg = {0U, 5U, 62U};  // src2=c5 (distinct from raw src3=0xFE), src3_sel=1 (GPR bit1)
    alu.src_is_const = {false, true, false};
    alu.src_rel_addr = {false, false, true};
    alu.src_abs = {false, true, true};  // src2 wants abs=true on c1!
    alu.src_swiz = {0x00U, 0x00U, 0xC1U};
    alu.const_0_rel_abs = false;
    alu.const_1_rel_abs = false;

    const RawInstructionSlot raw = EncodeAlu(alu);
    // Encoding src2 abs=true when addsc0 holds c0 must set const_1_rel_abs (bit 30), NOT bit 31!
    CHECK(((raw.dword_1 >> 30U) & 1U) == 1U);
    CHECK(((raw.dword_1 >> 31U) & 1U) == 0U);

    const AluInstruction decoded = DecodeAlu(raw);
    CHECK_FALSE(decoded.const_0_rel_abs);
    CHECK(decoded.const_1_rel_abs);
    CHECK(decoded.src_abs[1]);

    // Compile full shader and verify vector c[5] receives abs() while scalar addsc0 c[254] does
    // not!
    UcodeProgramBuilder b;
    const std::uint32_t s0 = b.AddAluSlot(decoded);
    (void)b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {1U, 2U, 0U},
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s0,
        .count = 2U,
    });
    const CompiledShader ps = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
    REQUIRE(ps.ok);
    CHECK(ps.msl_source.find("fabs(float_consts[5])") != std::string::npos);
    CHECK(ps.msl_source.find("fabs(float_consts[254]") == std::string::npos);
    CHECK(ps.msl_source.find("float_consts[254].z") != std::string::npos);
  }

  // 3. Diablo III HDR bloom: rt_color_exp_bias_packed (`ldexp`) in Tier-A & Tier-B ROV PS epilogues
  //    plus texture_fetch_z exp_adjust (`ldexp`) on tfetch2D, with valid C++14/MSL block syntax!
  {
    UcodeProgramBuilder b;
    TextureFetchInstruction tf{};
    tf.opcode = FetchOpcode::kTextureFetch;
    tf.dimension = TextureDimension::k2D;
    tf.src_reg = 0U;
    tf.dst_reg = 1U;
    tf.dst_swiz = 0x688U;
    tf.const_index = 0U;
    tf.src_swiz = 0x00U;
    const std::uint32_t f0 = b.AddTFetchSlot(tf);
    (void)b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {1U, 1U, 0U},
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = f0,
        .count = 2U,
        .serialize = 0x0001U,  // slot 0 = fetch, slot 1 = alu
    });
    const auto dwords = b.Build();

    const CompiledShader tier_a = CompileUcodeToMsl4(dwords, ShaderType::kPixel);
    REQUIRE(tier_a.ok);
    CHECK(tier_a.msl_source.find("int(fetch_consts.texture_fetch[0u].z << 9u) >> 26") !=
          std::string::npos);
    CHECK(tier_a.msl_source.find("ldexp(tf_") != std::string::npos);
    CHECK(tier_a.msl_source.find("sys.rt_color_exp_bias_packed") != std::string::npos);
    CHECK(tier_a.msl_source.find("ldexp(out.color0.rgb, int3(rt_eb))") != std::string::npos);
    // MSL 4.1 is C++14-based: must NOT emit C++17 if-init statements!
    CHECK(tier_a.msl_source.find("if (const int ") == std::string::npos);

    EmitOptions rov_opts{};
    rov_opts.rov_edram_mode = true;
    const CompiledShader tier_b = CompileUcodeToMsl4(dwords, ShaderType::kPixel, rov_opts);
    REQUIRE(tier_b.ok);
    CHECK(tier_b.msl_source.find("sys.rt_color_exp_bias_packed") != std::string::npos);
    CHECK(tier_b.msl_source.find("ldexp(rt_colors[rt_eb_i].rgb, int3(rt_eb))") !=
          std::string::npos);
    CHECK(tier_b.msl_source.find("((rov_params.flags & (1u << 12u)) != 0u)") != std::string::npos);
    CHECK(tier_b.msl_source.find("atomic_fetch_add_explicit(rov_occlusion_counter") !=
          std::string::npos);
  }
}

TEST_CASE("Sprint 8: FP32 HDR blend_constant ABI, Tier-A Dual-Source SRC1 & Programmable Blend MSL",
          "[gpu][ucode][msl4][sprint8]") {
  STATIC_REQUIRE(sizeof(XelloSystemConstantsLayout) == 400U);
  STATIC_REQUIRE(offsetof(XelloSystemConstantsLayout, blend_constant) == 368U);
  STATIC_REQUIRE(offsetof(XelloSystemConstantsLayout, edram_blend_control) == 384U);
  STATIC_REQUIRE(sizeof(XelloRovOmParamsLayout) == 128U);
  STATIC_REQUIRE(offsetof(XelloRovOmParamsLayout, blend_constant) == 112U);

  // Build a dual-output PS exporting oC0 = r0 and oC1 = r1.
  UcodeProgramBuilder b;
  const std::uint32_t s0 = b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kMax,
      .vector_dest = 0U,  // oC0
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 0U, 0U},
  });
  (void)b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kMax,
      .vector_dest = 1U,  // oC1 (SRC1 in dual-source mode)
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kAlloc,
      .alloc_type = AllocType::kInterpolators,
      .alloc_size = 1U,
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExecEnd,
      .address = s0,
      .count = 2U,
  });
  const auto dwords = b.Build();

  // 1. Tier-A fixed-function dual-source SRC1: [[color(0), index(0)]] + [[color(0), index(1)]].
  {
    EmitOptions opts{};
    opts.dual_source_blend_rt0 = true;
    const CompiledShader ps = CompileUcodeToMsl4(dwords, ShaderType::kPixel, opts);
    REQUIRE(ps.ok);
    CHECK(ps.msl_source.find("float4 blend_constant;") != std::string::npos);
    CHECK(ps.msl_source.find("static_assert(sizeof(XelloSystemConstants) == 400u") !=
          std::string::npos);
    CHECK(ps.msl_source.find("float4 color0 [[color(0), index(0)]];") != std::string::npos);
    CHECK(ps.msl_source.find("float4 color1 [[color(0), index(1)]];") != std::string::npos);
    CHECK(ps.msl_source.find("[[color(1)]]") == std::string::npos);
    CHECK(ps.msl_source.find("blend_constant_rgba8") == std::string::npos);
  }

  // 2. Tier-A 7e3 programmable Tile Memory blending + dual-source SRC1 + FP32 HDR blend_constant.
  {
    EmitOptions opts{};
    opts.dual_source_blend_rt0 = true;
    opts.edram_blend_mode = EdramBlendMode::k7e3ClampQuantize;
    const CompiledShader ps = CompileUcodeToMsl4(dwords, ShaderType::kPixel, opts);
    REQUIRE(ps.ok);
    CHECK(ps.programmable_blend_rt_mask == 0x1U);
    CHECK(ps.msl_source.find("float4 color0 [[color(0)]];") != std::string::npos);
    CHECK(ps.msl_source.find("index(1)") == std::string::npos);
    CHECK(ps.msl_source.find("float4 dual_src1 = float4(0.0f);") != std::string::npos);
    CHECK(ps.msl_source.find("dual_src1 =") != std::string::npos);
    CHECK(ps.msl_source.find("case 17u: return src1;") != std::string::npos);
    CHECK(ps.msl_source.find("case 18u: return float4(1.0f) - src1;") != std::string::npos);
    CHECK(ps.msl_source.find("case 19u: return float4(src1.a);") != std::string::npos);
    CHECK(ps.msl_source.find("case 20u: return float4(1.0f - src1.a);") != std::string::npos);
    CHECK(ps.msl_source.find("dual_src1, xenos_quantize_7e3(dst_color0), "
                             "sys.edram_blend_control[0], sys.blend_constant") !=
          std::string::npos);
    CHECK(ps.msl_source.find("sys.padding_0") == std::string::npos);
  }

  // 3. Tier-B ROV inline OM uses full FP32 rov_params.blend_constant + rt_colors[1] as src1.
  {
    EmitOptions opts{};
    opts.rov_edram_mode = true;
    const CompiledShader ps = CompileUcodeToMsl4(dwords, ShaderType::kPixel, opts);
    REQUIRE(ps.ok);
    CHECK(ps.msl_source.find("static_assert(sizeof(XelloRovOmParams) == 128u") !=
          std::string::npos);
    CHECK(ps.msl_source.find("rov_params.blend_constant") != std::string::npos);
    CHECK(ps.msl_source.find("xenos_programmable_blend(rt_colors[rt], rt_colors[1], dst_c,") !=
          std::string::npos);
    CHECK(ps.msl_source.find("blend_constant_rgba8") == std::string::npos);
  }

  // 5. Regression (UE3 depth-only / single-RT with stale RB_COLOR_INFO): inactive RTs masked out
  //    by edram_blend_rt_mask must NEVER emit [[color(n)]] programmable-blend attachment reads.
  {
    EmitOptions depth_only_opts{};
    depth_only_opts.edram_blend_rt_mask = 0U;
    depth_only_opts.rt_blend_modes = {
        EdramBlendMode::k7e3ClampQuantize,
        EdramBlendMode::kPwlGamma,
        EdramBlendMode::k16Expand,
        EdramBlendMode::k7e3ClampQuantize,
    };
    depth_only_opts.enable_programmable_blend_read = true;
    depth_only_opts.param_gen_enable = true;
    CHECK(depth_only_opts.EffectiveEdramBlendMode(0U) == EdramBlendMode::kNone);
    CHECK(depth_only_opts.EffectiveEdramBlendMode(1U) == EdramBlendMode::kNone);
    const CompiledShader ps_do = CompileUcodeToMsl4(dwords, ShaderType::kPixel, depth_only_opts);
    REQUIRE(ps_do.ok);
    CHECK(ps_do.programmable_blend_rt_mask == 0U);
    CHECK(ps_do.msl_source.find("dst_color0") == std::string::npos);
    CHECK(ps_do.msl_source.find("dst_color1") == std::string::npos);

    EmitOptions single_rt_opts = depth_only_opts;
    single_rt_opts.edram_blend_rt_mask = 0x1U;
    CHECK(single_rt_opts.EffectiveEdramBlendMode(0U) == EdramBlendMode::k7e3ClampQuantize);
    CHECK(single_rt_opts.EffectiveEdramBlendMode(1U) == EdramBlendMode::kNone);
    const CompiledShader ps_s0 = CompileUcodeToMsl4(dwords, ShaderType::kPixel, single_rt_opts);
    REQUIRE(ps_s0.ok);
    CHECK(ps_s0.programmable_blend_rt_mask == 0x1U);
    CHECK(ps_s0.msl_source.find("dst_color0 [[color(0)]]") != std::string::npos);
    CHECK(ps_s0.msl_source.find("dst_color1") == std::string::npos);
  }
}

TEST_CASE("S7-GPU-01: CompileUcodeToMsl4 mesh shader emits 16-bit halfword XOR & perspective rect",
          "[gpu][ucode][msl4][s7]") {
  // Minimal passthrough vertex shader exporting position = r0.
  UcodeProgramBuilder b;
  const std::uint32_t s0 = b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kMax,
      .vector_dest = 62U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 0U, 0U},
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kAlloc,
      .alloc_type = AllocType::kPosition,
      .alloc_size = 0U,
  });
  b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExecEnd,
      .address = s0,
      .count = 1U,
  });
  const auto dwords = b.Build();

  EmitOptions opts{};
  opts.emit_mesh_callable_vs = true;
  const CompiledShader vs = CompileUcodeToMsl4(dwords, ShaderType::kVertex, opts);
  REQUIRE(vs.ok);
  // 1. Halfword lane XOR (^ 2u) for Endian::k8in32 (2) and Endian::k16in32 (3) on 16-bit indices.
  CHECK(vs.msl_source.find("(e == 2u || e == 3u) ? (masked_off ^ 2u) : masked_off") !=
        std::string::npos);
  // 2. Aspect-corrected orthogonality + clip-space w-guard in xenos_mesh_resolve_rect_diag
  //    (zero longest-2D-NDC-edge fallback).
  CHECK(vs.msl_source.find("float2 viewport_scale") != std::string::npos);
  CHECK(vs.msl_source.find("max(mesh_params.viewport_size_px, float2(1.0f))") != std::string::npos);
  CHECK(vs.msl_source.find("(c1.w + c2.w - c0.w) > 1e-6f") != std::string::npos);
  CHECK(vs.msl_source.find("pos.w <= 1e-6f") != std::string::npos);
  CHECK(vs.msl_source.find("d12 >= d02") == std::string::npos);
}

TEST_CASE(
    "Sprint 9 Track 2 (RES-D3-BRIDGE): SQ_INTERPOLATOR_CNTL smooth-normal safety & "
    "kQuadList/kRectangleList provoking-vertex consistency",
    "[gpu][ucode][msl4][sprint9]") {
  // 1. SQ_INTERPOLATOR_CNTL (0x2182) hardware bit layout & param_gen exclusion:
  //    - [15:0]  param_shade      (0 = flat,     1 = smooth)
  //    - [31:16] sampling_pattern (0 = centroid, 1 = center)
  //    Retail Xbox 360 d3d9.lib initializes `param_shade` bits to 1 ONLY for active PS
  //    interpolators 0..N-1 (leaving upper bits N..15 as 0), and clears individual
  //    `sampling_pattern` bits to 0 for MSAA centroid interpolators (`0x00030007`, `0x0017001F`).
  {
    RegisterFile regs;
    // Retail-style 3-interpolator smooth shader with MSAA centroid on slot 2:
    //   param_shade [15:0] = 0x0007 (slots 0..2 smooth),
    //   sampling_pattern [31:16] = 0x0003 (slots 0..1 center, slot 2 centroid).
    regs.Write(Register::kRbSurfaceInfo, static_cast<std::uint32_t>(MsaaSamples::k2X) << 16U);
    regs.Write(Register::kSqInterpolatorCntl, 0x00030007U);
    // Enable param_gen (VPOS/VFACE) at interpolator slot 3 + sc_sample_cntl = 2 (mixed):
    regs.Write(Register::kSqProgramCntl, 1U << 18U);
    regs.Write(Register::kSqContextMisc, (3U << 8U) | (2U << 2U));

    const InterpolatorQualifierMasks mq = ComputeInterpolatorQualifierMasks(regs);
    // Slots 0..2 MUST all be smooth (NOT flat!), slot 3 (param_gen_pos) excluded, and slot 2
    // MUST receive [[centroid_perspective]]!
    CHECK((mq.flat_mask & 0x000FU) == 0x0000U);
    CHECK((mq.centroid_mask & 0x000FU) == 0x0004U);

    // Retail 5-interpolator shader (`0x0017001F`, slot 3 centroid, slots 0..4 smooth):
    regs.Write(Register::kSqProgramCntl, 0U);
    regs.Write(Register::kSqContextMisc, 2U << 2U);
    regs.Write(Register::kSqInterpolatorCntl, 0x0017001FU);
    const InterpolatorQualifierMasks mq5 = ComputeInterpolatorQualifierMasks(regs);
    CHECK((mq5.flat_mask & 0x001FU) == 0x0000U);
    CHECK((mq5.centroid_mask & 0x001FU) == 0x0008U);

    // Explicitly mark slot 1 (face lighting) flat while keeping slot 0 (vertex normal) smooth, and
    // enable PA_SU_SC_MODE_CNTL::provoking_vtx_last (bit 19 = 0x00080000U).
    regs.Write(Register::kSqProgramCntl, 1U << 18U);
    regs.Write(Register::kSqContextMisc, 3U << 8U);
    regs.Write(Register::kSqInterpolatorCntl, 0x00070005U);
    regs.Write(Register::kPaSuScModeCntl, 1U << 19U);
    const InterpolatorQualifierMasks mq_mixed = ComputeInterpolatorQualifierMasks(regs);
    CHECK((mq_mixed.flat_mask & 0x000FU) == 0x0002U);
    const std::uint32_t packed_flags = PackD3D9StateFlags(regs, false);
    CHECK((packed_flags & d3d9_flag_provoking_vtx_last) != 0U);
    CHECK((((packed_flags >> d3d9_flat_interp_shift) & 0x000FU)) == 0x0002U);
  }

  // 2. Pixel shader emitting smooth normal (r0/interp0) + flat face color (r1/interp1) with
  //    emit_all_interpolators = true and retail unmasked upper flat bits (0xFFFAU):
  //    - interp0 MUST remain smooth (NO [[flat]])
  //    - interp1 MUST emit [[flat]]
  //    - interp2..interp15 (unused compatibility slots) and param_gen_pos MUST NOT emit [[flat]]!
  {
    UcodeProgramBuilder ps_b;
    // Out color = r0 (smooth normal) + r1 (flat quad color).
    const std::uint32_t alu0 = ps_b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 1U, 0U},
    });
    ps_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    ps_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = alu0,
        .count = 1U,
    });
    const auto ps_dwords = ps_b.Build();

    EmitOptions ps_opts{};
    ps_opts.emit_all_interpolators = true;
    ps_opts.param_gen_enable = true;
    ps_opts.param_gen_pos = 3U;
    // Upper bits 2..15 set in raw ~param_shade, plus bit 1 explicitly flat, bit 0 smooth.
    ps_opts.interpolator_flat_mask = 0xFFFAU;
    ps_opts.interpolator_centroid_mask = 0xFFF8U;
    const CompiledShader ps = CompileUcodeToMsl4(ps_dwords, ShaderType::kPixel, ps_opts);
    REQUIRE(ps.ok);
    CHECK(ps.ir_module.metadata.interpolator_mask == 0x0003U);
    CHECK(ps.msl_source.find("float4 interp0 [[user(interp0)]];") != std::string::npos);
    CHECK(ps.msl_source.find("float4 interp1 [[user(interp1), flat]];") != std::string::npos);
    CHECK(ps.msl_source.find("float4 interp2 [[user(interp2)]];") != std::string::npos);
    CHECK(ps.msl_source.find("float4 interp3 [[user(interp3)]];") != std::string::npos);
    CHECK(ps.msl_source.find("interp0 [[user(interp0), flat]]") == std::string::npos);
    CHECK(ps.msl_source.find("interp2 [[user(interp2), flat]]") == std::string::npos);
    CHECK(ps.msl_source.find("interp3 [[user(interp3), flat]]") == std::string::npos);
  }

  // 3. Guest VS mesh shader (emit_mesh_callable_vs = true) exporting smooth normal (interp0) +
  //    flat color (interp1) on kQuadList & kRectangleList:
  //    - Both triangles of kQuadList share v0 ((0,1,2)+(0,2,3)) when !prov_last, and share v3
  //      ((3,0,1)+(3,1,2)) when prov_last.
  //    - All 3 kRectangleList diagonal conventions start both triangles at v2 when prov_last.
  //    - xenos_mesh_apply_flat_provoking overwrites ONLY flat_mask bits while preserving smooth
  //      per-corner vertex normals across all 4 quad corners.
  {
    UcodeProgramBuilder vs_b;
    const std::uint32_t pos_s = vs_b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 62U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });
    const std::uint32_t interp_s = vs_b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {1U, 1U, 0U},
    });
    (void)vs_b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 1U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {2U, 2U, 0U},
    });
    vs_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kPosition,
        .alloc_size = 0U,
    });
    vs_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = pos_s,
        .count = 1U,
    });
    vs_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    vs_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = interp_s,
        .count = 2U,
    });
    const auto vs_dwords = vs_b.Build();

    EmitOptions vs_opts{};
    vs_opts.emit_mesh_callable_vs = true;
    vs_opts.emit_all_interpolators = true;
    const CompiledShader vs = CompileUcodeToMsl4(vs_dwords, ShaderType::kVertex, vs_opts);
    REQUIRE(vs.ok);
    CHECK(vs.msl_source.find("xenos_mesh_apply_flat_provoking") != std::string::npos);
    CHECK(vs.msl_source.find("tg_verts[prov_last ? 3u : 0u]") != std::string::npos);
    CHECK(vs.msl_source.find("tg_verts[prov_last ? 2u : 0u]") != std::string::npos);
    // kQuadList prov_last == true cyclic rotation: (3, 0, 1) + (3, 1, 2).
    CHECK(vs.msl_source.find("m.set_index(0u, 3u);\n        m.set_index(1u, 0u);\n        "
                             "m.set_index(2u, 1u);\n        m.set_index(3u, 3u);\n        "
                             "m.set_index(4u, 1u);\n        m.set_index(5u, 2u);") !=
          std::string::npos);
    // kRectangleList diag == 2u prov_last == true rotation: (2, 0, 3) + (2, 3, 1).
    CHECK(vs.msl_source.find("m.set_index(0u, 2u);\n          m.set_index(1u, 0u);\n          "
                             "m.set_index(2u, 3u);\n          m.set_index(3u, 2u);\n          "
                             "m.set_index(4u, 3u);\n          m.set_index(5u, 1u);") !=
          std::string::npos);
  }
}

TEST_CASE("Sprint 9 GPU fixes: 7e3 full-precision src blend & inline ROV interlock provenance",
          "[gpu][ucode][sprint9]") {
  // 1. Raw retail Diablo III translucent 2x MSAA lantern halo PS (hash=ccfc522ac4aef66d, 42 words)
  //    & sky clouds PS (hash=a0310c501e131e1b, 30 words): verify inline ROV compilation keeps EVERY
  //    edram_rov_buffer load/store directly inside fragment void xenos_ps_rov_main with zero
  //    unattributed pointer pass-through stripping [[raster_order_group(0)]].
  constexpr std::array<std::uint32_t, 42U> k_d3_lantern_ps = {
      0x00504002U, 0x00001200U, 0xC4000000U, 0x00006006U, 0x100C1200U, 0x22000000U, 0xC8060201U,
      0x00BCB100U, 0x2100FF00U, 0xC8060201U, 0x00BCBCC1U, 0xAB830001U, 0x10183001U, 0x1F1FF688U,
      0x00004000U, 0x64080021U, 0x1F1FFFF8U, 0x00004000U, 0xC8020200U, 0x04B1C600U, 0x2001FF00U,
      0xC8010200U, 0x02B16C00U, 0xE0000000U, 0xC8078000U, 0x00C0C000U, 0xE1030300U, 0x4C140202U,
      0x001B1B6CU, 0xE1030200U, 0xC8020202U, 0x036C6C6CU, 0xAB020101U, 0xAA100202U, 0x00000041U,
      0xE20202FFU, 0xC8088000U, 0x00C66C00U, 0xE1020200U, 0x4E4A0000U, 0x25211DFCU, 0x75927AC0U,
  };
  constexpr std::array<std::uint32_t, 30U> k_d3_clouds_ps = {
      0x00153002U, 0x00001200U, 0xC4000000U, 0x00004005U, 0x00002200U, 0x00000000U,
      0x10181021U, 0x1F1FFFFBU, 0x00004000U, 0x10281041U, 0x1F1FF447U, 0x00004000U,
      0x10080001U, 0x1F1FFFFBU, 0x00004000U, 0xC8010303U, 0x006C1B00U, 0xE1000300U,
      0xC80E0303U, 0x0201FC00U, 0xA0010000U, 0xC8078000U, 0x00156CC0U, 0xCB030400U,
      0xC9088000U, 0x006C6C6CU, 0xD10301FFU, 0x4E4A0000U, 0x57493B19U, 0x5ADBF0C0U,
  };

  for (const auto& shader_span : {std::span<const std::uint32_t>(k_d3_lantern_ps),
                                  std::span<const std::uint32_t>(k_d3_clouds_ps)}) {
    EmitOptions rov_opts{};
    rov_opts.rov_edram_mode = true;
    const CompiledShader rov = CompileUcodeToMsl4(shader_span, ShaderType::kPixel, rov_opts);
    REQUIRE(rov.ok);
    const std::size_t entry_pos = rov.msl_source.find("fragment void xenos_ps_rov_main(");
    REQUIRE(entry_pos != std::string::npos);
    const std::string entry_body = rov.msl_source.substr(entry_pos);
    CHECK(entry_body.find("device uint* edram_rov_buffer [[buffer(5), raster_order_group(0)]]") !=
          std::string::npos);
    CHECK(entry_body.find("edram_rov_buffer[dw]") != std::string::npos);
    CHECK(entry_body.find("edram_rov_buffer[cw]") != std::string::npos);
    CHECK(entry_body.find("edram_rov_buffer[cw] = packed.x;") != std::string::npos);
    CHECK(rov.msl_source.find("xenos_rov_edram_om_commit(") == std::string::npos);
    CHECK(rov.msl_source.find("xenos_rov_read_color(") == std::string::npos);
    CHECK(rov.msl_source.find("xenos_rov_write_color(") == std::string::npos);
  }

  // 2. Tier-A 7e3 programmable blending preserves full-precision shader output (including src.a for
  //    SrcAlpha/OneMinusSrcAlpha particle blending) entering xenos_programmable_blend(); only
  //    dst_color0 and the post-blend result are quantized to 7e3 + 2-bit alpha!
  EmitOptions blend_opts{};
  blend_opts.edram_blend_mode = EdramBlendMode::k7e3ClampQuantize;
  blend_opts.edram_blend_rt_mask = 0x1U;
  blend_opts.enable_programmable_blend_read = true;
  const CompiledShader blend_ps =
      CompileUcodeToMsl4(k_d3_clouds_ps, ShaderType::kPixel, blend_opts);
  REQUIRE(blend_ps.ok);
  CHECK(blend_ps.msl_source.find("out.color0 = xenos_quantize_7e3(xenos_programmable_blend("
                                 "out.color0, float4(0.0f), xenos_quantize_7e3(dst_color0), "
                                 "sys.edram_blend_control[0], sys.blend_constant));") !=
        std::string::npos);
  CHECK(blend_ps.msl_source.find("xenos_programmable_blend(xenos_quantize_7e3(out.color0)") ==
        std::string::npos);
}

TEST_CASE("Sprint 10 GPU ucode: R500 subsc0/subsc1 src3_reg_negate & Fable II Bink 1.9 YCbCr PS",
          "[gpu][ucode][sprint10]") {
  // 1. Raw-XDK hex: Diablo III Overlook Road TERRAIN_A [066] (`subsc1 r1.x, -c29.z, r3.x`) &
  //    TERRAIN_B [072] (`subsc0 r0.x, -c28.z, r2.x`). On R500, `src3_reg_negate` flips the
  //    subtraction order of `subsc0`/`subsc1` by negating BOTH operands: `(-c_op) - (-r_op)` ==
  //    `r_op - c_op` (matching `subs`), whereas `mulsc0`/`mulsc1` negates ONLY `c_op`.
  {
    // Build a minimal pixel shader wrapping the exact raw 3-dword retail ALU slots:
    //   Slot 0 (CF): Alloc(colors) + ExecEnd(addr=1, cnt=4)
    //   Slot 1: raw TERRAIN_A [066] = 0xBC140109U, 0x056C6CC0U, 0xA1031C1DU (subsc1 -c29.z, r3.x)
    //   Slot 2: raw TERRAIN_B [072] = 0xB8120000U, 0x01BEBEC0U, 0xB007261CU (subsc0 -c28.z, r2.x)
    //   Slot 3: mulsc0 r2.x, -c10.x, r1.x (verify mulsc still negates ONLY c_op, NOT both!)
    //   Slot 4: export oC0 = max(r0, r1) + r2
    const RawInstructionSlot raw_subsc1_d3 = {
        .dword_0 = 0xBC140109U, .dword_1 = 0x056C6CC0U, .dword_2 = 0xA1031C1DU};
    const RawInstructionSlot raw_subsc0_d3 = {
        .dword_0 = 0xB8120000U, .dword_1 = 0x01BEBEC0U, .dword_2 = 0xB007261CU};
    const AluInstruction dec_subsc1 = DecodeAlu(raw_subsc1_d3);
    const AluInstruction dec_subsc0 = DecodeAlu(raw_subsc0_d3);
    REQUIRE(dec_subsc1.scalar_opc == AluScalarOpcode::kSubConst1);
    REQUIRE(dec_subsc1.src_negate[2]);
    REQUIRE(dec_subsc0.scalar_opc == AluScalarOpcode::kSubConst0);
    REQUIRE(dec_subsc0.src_negate[2]);

    const RawInstructionSlot raw_mulsc0 = EncodeAlu(AluInstruction{
        .scalar_opc = AluScalarOpcode::kMulConst0,
        .scalar_dest = 2U,
        .scalar_write_mask = 0x1U,
        .src_reg = {0U, 0U, 10U},
        .src_is_const = {false, false, true},
        .src_swiz = {0x00U, 0x00U, 0x44U},  // temp_reg=1 (r1.x), const_chan=X (c10.x)
        .src_negate = {false, false, true},
    });
    const RawInstructionSlot raw_export_oc0 = EncodeAlu(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 1U, 0U},
    });
    const RawInstructionSlot raw_keep_r2 = EncodeAlu(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 0U,
        .vector_write_mask = 0x1U,
        .src_reg = {0U, 2U, 0U},
    });

    // Pack CF0=Alloc(colors) + CF1=ExecEnd(addr=1, cnt=5) into slot 0 (3 dwords = 2x 48-bit CFs).
    UcodeProgramBuilder cf_b;
    cf_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    cf_b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = 0U,
        .count = 5U,
    });
    std::vector<std::uint32_t> words = cf_b.Build();
    REQUIRE(words.size() == 3U);
    for (const RawInstructionSlot& slot :
         {raw_subsc1_d3, raw_subsc0_d3, raw_mulsc0, raw_keep_r2, raw_export_oc0}) {
      words.push_back(slot.dword_0);
      words.push_back(slot.dword_1);
      words.push_back(slot.dword_2);
    }

    const CompiledShader ps =
        CompileUcodeToMsl4(words, ShaderType::kPixel, EmitOptions{}, DecodeOptions{},
                           AnalyzeOptions{.run_optimizations = false});
    REQUIRE(ps.ok);
    // subsc1 with src_negate[2]: (-c[29].z) - (-r[3].x) == r[3].x - c[29].z
    CHECK(ps.msl_source.find("((-float_consts[29].z) - (-r[3].x))") != std::string::npos);
    // subsc0 with src_negate[2]: (-c[28].z) - (-r[2].x) == r[2].x - c[28].z
    CHECK(ps.msl_source.find("((-float_consts[28].z) - (-r[2].x))") != std::string::npos);
    // mulsc0 with src_negate[2]: ONLY c_op is negated (raw_swiz=0x44 -> temp_reg=4, r[4].x,
    // c[10].x)
    CHECK(ps.msl_source.find("xenos_mul((-float_consts[10].x), r[4].x)") != std::string::npos);
  }

  // 2. Raw-XDK hex: Fable II Bink 1.9 YCbCr-to-RGB pixel shader (hash=0x26F193F1F6EBC226, 36
  //    dwords): locks exact tf2 (Y) / tf0 (Cb) / tf1 (Cr) sampling, BT.601 matrix arithmetic,
  //    zero kill/discard, and clean Metal 4.1 emission (verifying Bink highlight flecks do NOT
  //    originate from UCODE->MSL4 translation).
  {
    constexpr std::array<std::uint32_t, 36U> k_fable2_bink_ps = {
        0x00153002U, 0x00001200U, 0xC4000000U, 0x00006005U, 0x00002200U, 0x00000000U,
        0x10281001U, 0x1F1FFFFBU, 0x00004000U, 0x10080001U, 0x1F1FFEFFU, 0x00004000U,
        0x10180001U, 0x1F1FF7FFU, 0x00004000U, 0xC8010000U, 0x001A1A6CU, 0x9100FDFFU,
        0xC80C0000U, 0x00060600U, 0xA100FE00U, 0x00200000U, 0x000000CBU, 0xE2000000U,
        0xC8060000U, 0x006CBCC1U, 0xAB01FD00U, 0xC8060000U, 0x00C1BC00U, 0xA000FE00U,
        0x14878000U, 0x00C0C01BU, 0x81001F1FU, 0x00000000U, 0x00000000U, 0x00000000U,
    };
    CHECK(ComputeUcodeHash(k_fable2_bink_ps, ShaderType::kPixel) == 0x26F193F1F6EBC226ULL);

    const CompiledShader bink = CompileUcodeToMsl4(k_fable2_bink_ps, ShaderType::kPixel);
    REQUIRE(bink.ok);
    CHECK_FALSE(bink.ir_module.metadata.uses_kill);
    CHECK(bink.ir_module.metadata.color_target_mask == 0x1U);
    REQUIRE(bink.ir_module.metadata.texture_bindings.size() == 3U);
    CHECK(bink.ir_module.metadata.texture_bindings[0].fetch_slot == 0U);
    CHECK(bink.ir_module.metadata.texture_bindings[1].fetch_slot == 1U);
    CHECK(bink.ir_module.metadata.texture_bindings[2].fetch_slot == 2U);
    CHECK(bink.msl_source.find("tex_0 [[texture(0)]]") != std::string::npos);
    CHECK(bink.msl_source.find("tex_1 [[texture(1)]]") != std::string::npos);
    CHECK(bink.msl_source.find("tex_2 [[texture(2)]]") != std::string::npos);
    CHECK(bink.msl_source.find("float_consts[253]") != std::string::npos);
    CHECK(bink.msl_source.find("float_consts[254]") != std::string::npos);
    CHECK(bink.msl_source.find("float_consts[255]") != std::string::npos);
    CHECK(bink.msl_source.find("float_consts[31]") != std::string::npos);
    CHECK(bink.msl_source.find("tex_0.sample(") != std::string::npos);
    CHECK(bink.msl_source.find("tex_1.sample(") != std::string::npos);
    CHECK(bink.msl_source.find("tex_2.sample(") != std::string::npos);
  }

  // 3. Raw-XDK hex: Viva Pinata: Trouble in Paradise Bink 1.9 BT.709 YCbCr-to-RGB pixel shader
  //    (byte-wise FNV-1a = 0x40d5408bf2f2a312, IR hash = 0x32250DBB63E796D5, 30 dwords): locks
  //    exact tf0 (Y) / tf1 (Cb) / tf2 (Cr) sampling, BT.709 matrix arithmetic via c[254]/c[255],
  //    exact swizzles, alpha=1.0, and clean Metal 4.1 emission.
  {
    constexpr std::array<std::uint32_t, 30U> k_viva_bink_ps = {
        0x00000000U, 0x6002C400U, 0x12000095U, 0x00001008U, 0x00002200U, 0x00000000U,
        0x10081001U, 0x1F1FFFF8U, 0x00004000U, 0x10281001U, 0x1F1FFFC7U, 0x00004000U,
        0x10181001U, 0x1F1FFE3FU, 0x00004000U, 0xC8070001U, 0x00C01A00U, 0xA001FE00U,
        0xC8050000U, 0x00C4B000U, 0xA101FE00U, 0x00200000U, 0x00000066U, 0xE2000000U,
        0xC88FC000U, 0x00C1C060U, 0xAB01FF00U, 0x00000000U, 0x00000000U, 0x00000000U,
    };
    std::uint64_t byte_fnv = 0xCBF29CE484222325ULL;
    for (const std::uint32_t w : k_viva_bink_ps) {
      for (std::uint32_t b = 0U; b < 4U; ++b) {
        byte_fnv ^= (w >> (b * 8U)) & 0xFFU;
        byte_fnv *= 0x100000001B3ULL;
      }
    }
    CHECK(byte_fnv == 0x40D5408BF2F2A312ULL);
    CHECK(ComputeUcodeHash(k_viva_bink_ps, ShaderType::kPixel) == 0x32250DBB63E796D5ULL);

    const CompiledShader bink = CompileUcodeToMsl4(k_viva_bink_ps, ShaderType::kPixel);
    REQUIRE(bink.ok);
    CHECK_FALSE(bink.ir_module.metadata.uses_kill);
    CHECK(bink.ir_module.metadata.color_target_mask == 0x1U);
    REQUIRE(bink.ir_module.metadata.texture_bindings.size() == 3U);
    CHECK(bink.ir_module.metadata.texture_bindings[0].fetch_slot == 0U);
    CHECK(bink.ir_module.metadata.texture_bindings[1].fetch_slot == 1U);
    CHECK(bink.ir_module.metadata.texture_bindings[2].fetch_slot == 2U);
    CHECK(bink.msl_source.find("tex_0 [[texture(0)]]") != std::string::npos);
    CHECK(bink.msl_source.find("tex_1 [[texture(1)]]") != std::string::npos);
    CHECK(bink.msl_source.find("tex_2 [[texture(2)]]") != std::string::npos);
    CHECK(bink.msl_source.find("float_consts[254]") != std::string::npos);
    CHECK(bink.msl_source.find("float_consts[255]") != std::string::npos);
    CHECK(bink.msl_source.find("tex_0.sample(") != std::string::npos);
    CHECK(bink.msl_source.find("tex_1.sample(") != std::string::npos);
    CHECK(bink.msl_source.find("tex_2.sample(") != std::string::npos);
    CHECK(bink.msl_source.find("out.color0.w = 1.0f;") != std::string::npos);
  }
}

TEST_CASE(
    "Sprint 11: Guest Domain-Shader Hardware Tessellation MSL 4.1 emission (Object+Mesh & "
    "Compute Memexport)",
    "[gpu][ucode][tess][sprint11]") {
  UcodeProgramBuilder vs_b;
  const std::uint32_t vf_slot = vs_b.AddVFetchSlot(VertexFetchInstruction{
      .src_reg = 0U,
      .dst_reg = 1U,
      .dst_swiz = EncodeFetchDstSwizzle(
          {SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ, SwizzleChannel::kW}),
      .const_index = 0U,
      .const_index_sel = 0U,
      .format = VertexFormat::k32_32_32_32Float,
      .stride = 12U,  // 48-byte non-32B stride
      .offset = 0,
  });
  const std::uint32_t pos_slot = vs_b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kAdd,
      .vector_dest = static_cast<std::uint8_t>(export_position),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 0U, 0U},
      .src_is_const = {false, true, false},
  });
  const std::uint32_t interp12_slot = vs_b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kMax,
      .vector_dest = 12U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 0U, 0U},
  });
  const std::uint32_t mem_slot = vs_b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kAdd,
      .vector_dest = static_cast<std::uint8_t>(export_mem_addr),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 10U, 0U},
      .src_is_const = {false, true, false},
  });
  vs_b.AddAluSlot(AluInstruction{
      .vector_opc = AluVectorOpcode::kMax,
      .vector_dest = static_cast<std::uint8_t>(export_mem_data_first),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
  });

  vs_b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExec,
      .address = vf_slot,
      .count = 1U,
      .serialize = 0x1U,
  });
  vs_b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kAlloc,
      .alloc_type = AllocType::kPosition,
      .alloc_size = 0U,
  });
  vs_b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExec,
      .address = pos_slot,
      .count = 1U,
  });
  vs_b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kAlloc,
      .alloc_type = AllocType::kInterpolators,
      .alloc_size = 12U,
  });
  vs_b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExec,
      .address = interp12_slot,
      .count = 1U,
  });
  vs_b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kAlloc,
      .alloc_type = AllocType::kMemory,
      .alloc_size = 0U,
  });
  vs_b.AddCf(ControlFlowInstruction{
      .opcode = ControlFlowOpcode::kExecEnd,
      .address = mem_slot,
      .count = 2U,
  });
  const std::vector<std::uint32_t> vs_dwords = vs_b.Build();

  // 1. Graphics guest tessellation Object+Mesh library with all 16 interpolators & clip planes.
  EmitOptions tess_mesh_opts{};
  tess_mesh_opts.emit_tess_mesh_vs = true;
  tess_mesh_opts.emit_user_clip_planes = true;
  const CompiledShader tess_mesh =
      CompileUcodeToMsl4(vs_dwords, ShaderType::kVertex, tess_mesh_opts);
  REQUIRE(tess_mesh.ok);
  CHECK(tess_mesh.is_tessellation_domain);
  CHECK(tess_mesh.is_tess_mesh_vs);
  CHECK(tess_mesh.entry_point_name == tess_tri_mesh_entry_point_name);
  CHECK(tess_mesh.msl_source.find("inline XelloDomainVertexOut xenos_domain_eval(") !=
        std::string::npos);
  CHECK(tess_mesh.msl_source.find("[[object]] void xenos_tess_object_main(") != std::string::npos);
  CHECK(tess_mesh.msl_source.find("[[mesh]] void xenos_tess_tri_mesh_main(") != std::string::npos);
  CHECK(tess_mesh.msl_source.find("[[mesh]] void xenos_tess_line_mesh_main(") != std::string::npos);
  CHECK(tess_mesh.msl_source.find("float4 interp12 [[user(interp12)]];") != std::string::npos);
  CHECK(tess_mesh.msl_source.find("float4 interp15 [[user(interp15)]];") != std::string::npos);
  CHECK(tess_mesh.msl_source.find("float clip_dist [[clip_distance]][6];") != std::string::npos);
  CHECK(tess_mesh.msl_source.find("xenos_tess_read_adaptive_factors(") != std::string::npos);
  CHECK(tess_mesh.msl_source.find("[[patch(") == std::string::npos);
  CHECK(tess_mesh.msl_source.find("drawPatches") == std::string::npos);

  // 2. Compute tessellation + memexport kernel (2D grid + adaptive guest factors + return out fix).
  EmitOptions tess_cs_opts{};
  tess_cs_opts.tessellation_domain_mode = true;
  tess_cs_opts.compute_memexport_mode = true;
  const CompiledShader tess_cs = CompileUcodeToMsl4(vs_dwords, ShaderType::kVertex, tess_cs_opts);
  REQUIRE(tess_cs.ok);
  CHECK(tess_cs.is_tessellation_domain);
  CHECK(tess_cs.is_compute_memexport);
  CHECK(tess_cs.entry_point_name == tess_compute_entry_point_name);
  CHECK(tess_cs.msl_source.find("return out;") != std::string::npos);
  CHECK(tess_cs.msl_source.find("kernel void xenos_tess_memexport_main(") != std::string::npos);
  CHECK(tess_cs.msl_source.find("uint2 gid [[thread_position_in_grid]],") != std::string::npos);
  CHECK(tess_cs.msl_source.find("xenos_tess_read_adaptive_factors(") != std::string::npos);
  CHECK(tess_cs.msl_source.find("(void)xenos_domain_eval(dom_r0, dom_idx,") != std::string::npos);

  // 3. Invalid combinations rejected cleanly.
  EmitOptions bad_ps{};
  bad_ps.emit_tess_mesh_vs = true;
  CHECK_FALSE(CompileUcodeToMsl4(vs_dwords, ShaderType::kPixel, bad_ps).ok);
  EmitOptions bad_combo{};
  bad_combo.emit_tess_mesh_vs = true;
  bad_combo.compute_memexport_mode = true;
  CHECK_FALSE(CompileUcodeToMsl4(vs_dwords, ShaderType::kVertex, bad_combo).ok);
}

TEST_CASE(
    "Sprint 11: SetStreamSourceFreq computed-index vfetch tracking & native BC unsigned-biased "
    "post-sample MSL emission",
    "[gpu][ucode][sprint11]") {
  // 1. Direct r0.x vfetch (non-instanced): uses_computed_index == false.
  {
    UcodeProgramBuilder b;
    const std::uint32_t f0 = b.AddVFetchSlot(VertexFetchInstruction{
        .opcode = FetchOpcode::kVertexFetch,
        .src_reg = 0U,
        .src_swiz = 0U,
        .dst_reg = 1U,
        .dst_swiz = EncodeFetchDstSwizzle(
            {SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ, SwizzleChannel::kOne}),
        .const_index = 0U,
        .const_index_sel = 0U,
        .format = VertexFormat::k32_32_32Float,
        .stride = 3U,
        .offset = 0,
    });
    const std::uint32_t a0 = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = static_cast<std::uint8_t>(export_position),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {1U, 1U, 0U},
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec, .address = f0, .count = 1U, .serialize = 0x1U});
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc, .alloc_type = AllocType::kPosition, .alloc_size = 0U});
    b.AddCf(
        ControlFlowInstruction{.opcode = ControlFlowOpcode::kExecEnd, .address = a0, .count = 1U});
    EmitOptions rgb_opts{};
    rgb_opts.use_rgb_texture_buffers_vfetch = true;
    const CompiledShader res = CompileUcodeToMsl4(b.Build(), ShaderType::kVertex, rgb_opts);
    REQUIRE(res.ok);
    REQUIRE(res.ir_module.metadata.vertex_bindings.size() == 1U);
    CHECK_FALSE(res.ir_module.metadata.vertex_bindings[0].uses_computed_index);
    REQUIRE(res.rgb_vfetch_bindings.size() == 1U);
    CHECK_FALSE(res.rgb_vfetch_bindings[0].uses_computed_index);
  }

  // 2. SetStreamSourceFreq instanced VS: computes instance/vertex indices via ALU into r1.x/r2.x
  //    before vfetch_full on vf0 (k32_32_32Float) -> uses_computed_index == true!
  {
    UcodeProgramBuilder b;
    const std::uint32_t a_inst = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMul,
        .vector_dest = 1U,
        .vector_write_mask = 0x1U,
        .src_reg = {0U, 0U, 0U},
        .src_is_const = {false, true, false},
    });
    const std::uint32_t f_vert = b.AddVFetchSlot(VertexFetchInstruction{
        .opcode = FetchOpcode::kVertexFetch,
        .src_reg = 1U,
        .src_swiz = 0U,
        .dst_reg = 2U,
        .dst_swiz = EncodeFetchDstSwizzle(
            {SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ, SwizzleChannel::kOne}),
        .const_index = 0U,
        .const_index_sel = 0U,
        .format = VertexFormat::k32_32_32Float,
        .is_index_rounded = true,
        .stride = 3U,
        .offset = 0,
    });
    const std::uint32_t a_out = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = static_cast<std::uint8_t>(export_position),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {2U, 2U, 0U},
    });
    b.AddCf(
        ControlFlowInstruction{.opcode = ControlFlowOpcode::kExec, .address = a_inst, .count = 1U});
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec, .address = f_vert, .count = 1U, .serialize = 0x1U});
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc, .alloc_type = AllocType::kPosition, .alloc_size = 0U});
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd, .address = a_out, .count = 1U});
    EmitOptions rgb_opts{};
    rgb_opts.use_rgb_texture_buffers_vfetch = true;
    const CompiledShader res = CompileUcodeToMsl4(b.Build(), ShaderType::kVertex, rgb_opts);
    REQUIRE(res.ok);
    REQUIRE(res.ir_module.metadata.vertex_bindings.size() == 1U);
    CHECK(res.ir_module.metadata.vertex_bindings[0].uses_computed_index);
    REQUIRE(res.rgb_vfetch_bindings.size() == 1U);
    CHECK(res.rgb_vfetch_bindings[0].uses_computed_index);
    CHECK(res.msl_source.find("int(round(r[1].x))") != std::string::npos);
  }

  // 3. Textured PS emits post-sample tex_bias_mask for native BC kUnsignedBiased (DXN/BC5).
  {
    UcodeProgramBuilder b;
    const std::uint32_t tf0 = b.AddTFetchSlot(TextureFetchInstruction{
        .opcode = FetchOpcode::kTextureFetch,
        .src_reg = 0U,
        .src_swiz = 0x24U,
        .dst_reg = 1U,
        .dst_swiz = EncodeFetchDstSwizzle(
            {SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ, SwizzleChannel::kW}),
        .const_index = 1U,
        .dimension = TextureDimension::k2D,
        .use_computed_lod = true,
    });
    const std::uint32_t a0 = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {1U, 1U, 0U},
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec, .address = tf0, .count = 1U, .serialize = 0x1U});
    b.AddCf(ControlFlowInstruction{.opcode = ControlFlowOpcode::kAlloc,
                                   .alloc_type = AllocType::kInterpolators,
                                   .alloc_size = 0U});
    b.AddCf(
        ControlFlowInstruction{.opcode = ControlFlowOpcode::kExecEnd, .address = a0, .count = 1U});
    const CompiledShader ps = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
    REQUIRE(ps.ok);
    CHECK(ps.msl_source.find("tex_bias_mask = (fetch_consts.texture_fetch[1u].z >> 12u) & 0xFu;") !=
          std::string::npos);
    CHECK(ps.msl_source.find(".x * 2.0f - 1.0f;") != std::string::npos);
  }
}

TEST_CASE("Sprint #11: tfetch signed 4.1 half-texel offsets and RGB-only color_exp_bias",
          "[gpu][ucode]") {
  // 1. 3D LUT tfetch3D with signed 4.1 fixed-point (+1, +1, +1) == (+0.5, +0.5, +0.5) texels:
  //    MUST fold exact fractional half-texel offset into coordinates instead of truncating
  //    (+1/2=0).
  {
    UcodeProgramBuilder b;
    const std::uint32_t tf0 = b.AddTFetchSlot(TextureFetchInstruction{
        .opcode = FetchOpcode::kTextureFetch,
        .src_reg = 0U,
        .src_swiz = 0x24U,  // .xyz
        .dst_reg = 1U,
        .dst_swiz = EncodeFetchDstSwizzle(
            {SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ, SwizzleChannel::kW}),
        .const_index = 8U,
        .dimension = TextureDimension::k3D,
        .unnormalized_coords = false,
        .use_computed_lod = false,
        .offset_x = 1,
        .offset_y = 1,
        .offset_z = 1,
    });
    const std::uint32_t a0 = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {1U, 1U, 0U},
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec, .address = tf0, .count = 1U, .serialize = 0x1U});
    b.AddCf(ControlFlowInstruction{.opcode = ControlFlowOpcode::kAlloc,
                                   .alloc_type = AllocType::kInterpolators,
                                   .alloc_size = 0U});
    b.AddCf(
        ControlFlowInstruction{.opcode = ControlFlowOpcode::kExecEnd, .address = a0, .count = 1U});

    const auto ucode = b.Build();
    const CompiledShader ps_tier_a = CompileUcodeToMsl4(ucode, ShaderType::kPixel);
    REQUIRE(ps_tier_a.ok);
    CHECK(ps_tier_a.msl_source.find("(0.5f / max(float(tex_8.get_width()), 1.0f))") !=
          std::string::npos);
    CHECK(ps_tier_a.msl_source.find("(0.5f / max(float(tex_8.get_height()), 1.0f))") !=
          std::string::npos);
    CHECK(ps_tier_a.msl_source.find("(0.5f / max(float(tex_8.get_depth()), 1.0f))") !=
          std::string::npos);
    CHECK(ps_tier_a.msl_source.find("int3(0, 0, 0)") == std::string::npos);

    // 2. color_exp_bias MUST scale .rgb ONLY (never .a) in both Tier-A and Tier-B ROV!
    CHECK(ps_tier_a.msl_source.find("out.color0.rgb = ldexp(out.color0.rgb, int3(rt_eb));") !=
          std::string::npos);
    CHECK(ps_tier_a.msl_source.find("out.color0 = ldexp(out.color0, int4(rt_eb));") ==
          std::string::npos);

    EmitOptions rov_opts{};
    rov_opts.rov_edram_mode = true;
    const CompiledShader ps_rov = CompileUcodeToMsl4(ucode, ShaderType::kPixel, rov_opts);
    REQUIRE(ps_rov.ok);
    CHECK(ps_rov.msl_source.find("ldexp(rt_colors[rt_eb_i].rgb, int3(rt_eb))") !=
          std::string::npos);
    CHECK(ps_rov.msl_source.find("ldexp(rt_colors[rt_eb_i], int4(rt_eb))") == std::string::npos);
  }

  // 3. 2D shadow PCF tfetch2D with (-1, -1) == (-0.5, -0.5) vs even (+2, -4) == int2(1, -2):
  {
    UcodeProgramBuilder b;
    const std::uint32_t tf_half = b.AddTFetchSlot(TextureFetchInstruction{
        .opcode = FetchOpcode::kTextureFetch,
        .src_reg = 0U,
        .src_swiz = 0x24U,
        .dst_reg = 1U,
        .dst_swiz = EncodeFetchDstSwizzle(
            {SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ, SwizzleChannel::kW}),
        .const_index = 0U,
        .dimension = TextureDimension::k2D,
        .use_computed_lod = true,
        .offset_x = -1,
        .offset_y = -1,
    });
    const std::uint32_t tf_even = b.AddTFetchSlot(TextureFetchInstruction{
        .opcode = FetchOpcode::kTextureFetch,
        .src_reg = 0U,
        .src_swiz = 0x24U,
        .dst_reg = 2U,
        .dst_swiz = EncodeFetchDstSwizzle(
            {SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ, SwizzleChannel::kW}),
        .const_index = 1U,
        .dimension = TextureDimension::k2D,
        .use_computed_lod = true,
        .offset_x = 2,
        .offset_y = -4,
    });
    REQUIRE(tf_even == tf_half + 1U);
    const std::uint32_t a0 = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {1U, 2U, 0U},
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec, .address = tf_half, .count = 2U, .serialize = 0x5U});
    b.AddCf(ControlFlowInstruction{.opcode = ControlFlowOpcode::kAlloc,
                                   .alloc_type = AllocType::kInterpolators,
                                   .alloc_size = 0U});
    b.AddCf(
        ControlFlowInstruction{.opcode = ControlFlowOpcode::kExecEnd, .address = a0, .count = 1U});
    const CompiledShader ps = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
    REQUIRE(ps.ok);
    CHECK(ps.msl_source.find("(-0.5f / max(float(tex_0.get_width()), 1.0f))") != std::string::npos);
    CHECK(ps.msl_source.find("(-0.5f / max(float(tex_0.get_height()), 1.0f))") !=
          std::string::npos);
    CHECK(ps.msl_source.find("int2(1, -2)") != std::string::npos);
  }
}

TEST_CASE(
    "Sprint #13 P0-GPU-02: Authentic ATI Xenos R500 HLSL tessellation domain VS ABI "
    "(r0 BARYCENTRIC + r1 INDEX/QUADID/CP indices)",
    "[gpu][ucode][tess][sprint13]") {
  constexpr std::uint8_t k_swiz_xxxx = EncodeAluSwizzle(
      {SwizzleChannel::kX, SwizzleChannel::kX, SwizzleChannel::kX, SwizzleChannel::kX});
  constexpr std::uint8_t k_swiz_yyyy = EncodeAluSwizzle(
      {SwizzleChannel::kY, SwizzleChannel::kY, SwizzleChannel::kY, SwizzleChannel::kY});
  constexpr std::uint8_t k_swiz_zzzz = EncodeAluSwizzle(
      {SwizzleChannel::kZ, SwizzleChannel::kZ, SwizzleChannel::kZ, SwizzleChannel::kZ});
  const std::uint16_t k_vf_xyzw = EncodeFetchDstSwizzle(
      {SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ, SwizzleChannel::kW});

  // 1. Authentic retail HLSL CP-indexed TrianglePatch domain VS:
  //    float3 uvw : BARYCENTRIC (r0.xyz), int3 cp : INDEX (r1.xyz)
  //    vfetch r2, r1.x, vf0  (CP0)
  //    vfetch r3, r1.y, vf0  (CP1)
  //    vfetch r4, r1.z, vf0  (CP2)
  //    oPos = r2 * r0.xxxx + r3 * r0.yyyy + r4 * r0.zzzz
  {
    UcodeProgramBuilder b;
    const std::uint32_t vf0 = b.AddVFetchSlot(VertexFetchInstruction{
        .opcode = FetchOpcode::kVertexFetch,
        .src_reg = 1U,
        .src_swiz = 0U,  // r1.x = CP0 index
        .dst_reg = 2U,
        .dst_swiz = k_vf_xyzw,
        .const_index = 0U,
        .const_index_sel = 0U,
        .format = VertexFormat::k32_32_32_32Float,
        .stride = 4U,
        .offset = 0,
    });
    (void)b.AddVFetchSlot(VertexFetchInstruction{
        .opcode = FetchOpcode::kVertexFetch,
        .src_reg = 1U,
        .src_swiz = 1U,  // r1.y = CP1 index
        .dst_reg = 3U,
        .dst_swiz = k_vf_xyzw,
        .const_index = 0U,
        .const_index_sel = 0U,
        .format = VertexFormat::k32_32_32_32Float,
        .stride = 4U,
        .offset = 0,
    });
    (void)b.AddVFetchSlot(VertexFetchInstruction{
        .opcode = FetchOpcode::kVertexFetch,
        .src_reg = 1U,
        .src_swiz = 2U,  // r1.z = CP2 index
        .dst_reg = 4U,
        .dst_swiz = k_vf_xyzw,
        .const_index = 0U,
        .const_index_sel = 0U,
        .format = VertexFormat::k32_32_32_32Float,
        .stride = 4U,
        .offset = 0,
    });

    const std::uint32_t a0 = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMul,
        .vector_dest = 5U,
        .vector_write_mask = 0xFU,
        .src_reg = {2U, 0U, 0U},
        .src_swiz = {0x00U, k_swiz_xxxx, 0x00U},
    });
    (void)b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMulAdd,
        .vector_dest = 5U,
        .vector_write_mask = 0xFU,
        .src_reg = {3U, 0U, 5U},
        .src_swiz = {0x00U, k_swiz_yyyy, 0x00U},
    });
    (void)b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMulAdd,
        .vector_dest = static_cast<std::uint8_t>(export_position),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {4U, 0U, 5U},
        .src_swiz = {0x00U, k_swiz_zzzz, 0x00U},
    });

    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec, .address = vf0, .count = 3U, .serialize = 0x15U});
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc, .alloc_type = AllocType::kPosition, .alloc_size = 0U});
    b.AddCf(
        ControlFlowInstruction{.opcode = ControlFlowOpcode::kExecEnd, .address = a0, .count = 3U});

    EmitOptions opts{};
    opts.emit_tess_mesh_vs = true;
    const CompiledShader res = CompileUcodeToMsl4(b.Build(), ShaderType::kVertex, opts);
    REQUIRE(res.ok);
    CHECK(res.is_tessellation_domain);
    CHECK(res.is_tess_mesh_vs);
    CHECK(res.msl_source.find("r[0] = float4(domain_uvw.x, domain_uvw.y, domain_uvw.z, 0.0f);") !=
          std::string::npos);
    CHECK(res.msl_source.find("r[1] = domain_indices;") != std::string::npos);
    CHECK(res.msl_source.find("int(r[1].x)") != std::string::npos);
    CHECK(res.msl_source.find("int(r[1].y)") != std::string::npos);
    CHECK(res.msl_source.find("int(r[1].z)") != std::string::npos);
    CHECK(res.msl_source.find("kXenosTessFlagCpIndexedPatches") != std::string::npos);
    CHECK(res.msl_source.find("xenos_tess_resolve_patch_indices(") != std::string::npos);
    CHECK(res.msl_source.find("xenos_tess_build_domain_indices(") != std::string::npos);
    CHECK(res.msl_source.find("payload.cp_indices = resolved_cp_indices;") != std::string::npos);
    CHECK(res.msl_source.find("payload.is_cp_indexed = is_cp_indexed;") != std::string::npos);
  }

  // 2. Authentic retail HLSL QuadPatch domain VS consuming INDEX (r0.x), symmetric BARYCENTRIC
  //    (r0.yz in [0, 0.5]), and QUADID (r1.x) for indirect patch-record vfetch.
  {
    UcodeProgramBuilder b;
    const std::uint32_t vf0 = b.AddVFetchSlot(VertexFetchInstruction{
        .opcode = FetchOpcode::kVertexFetch,
        .src_reg = 0U,
        .src_swiz = 0U,  // r0.x = QuadPatch INDEX
        .dst_reg = 2U,
        .dst_swiz = k_vf_xyzw,
        .const_index = 0U,
        .const_index_sel = 0U,
        .format = VertexFormat::k32_32_32_32Float,
        .stride = 4U,
        .offset = 0,
    });
    const std::uint32_t a0 = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = static_cast<std::uint8_t>(export_position),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {2U, 0U, 0U},
    });
    const std::uint32_t a1 = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {1U, 1U, 0U},
        .src_swiz = {k_swiz_xxxx, k_swiz_xxxx, 0x00U},  // exports QUADID in oInterp0
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec, .address = vf0, .count = 1U, .serialize = 0x1U});
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc, .alloc_type = AllocType::kPosition, .alloc_size = 0U});
    b.AddCf(ControlFlowInstruction{.opcode = ControlFlowOpcode::kExec, .address = a0, .count = 1U});
    b.AddCf(ControlFlowInstruction{.opcode = ControlFlowOpcode::kAlloc,
                                   .alloc_type = AllocType::kInterpolators,
                                   .alloc_size = 0U});
    b.AddCf(
        ControlFlowInstruction{.opcode = ControlFlowOpcode::kExecEnd, .address = a1, .count = 1U});

    EmitOptions opts{};
    opts.emit_tess_mesh_vs = true;
    const CompiledShader res = CompileUcodeToMsl4(b.Build(), ShaderType::kVertex, opts);
    REQUIRE(res.ok);
    CHECK(res.msl_source.find("int(r[0].x)") != std::string::npos);
    CHECK(res.msl_source.find("xenos_tess_build_domain_r0(") != std::string::npos);
    CHECK(res.msl_source.find("return float3(float(patch_index), u_sym, v_sym);") !=
          std::string::npos);
    CHECK(res.msl_source.find("const uint quad_id = (domain_uvw.y > 0.5f)") != std::string::npos);
    CHECK(res.msl_source.find("return float4(float(quad_id), 0.0f, 0.0f, 0.0f);") !=
          std::string::npos);
  }
}

TEST_CASE(
    "Sprint 14 Wave 1 [P1-GPU-06/07/12/13]: tfetch basemap/explicit-lod/getWeights, "
    "per-RT edram_blend_control[4], explicit all-flat SQ_INTERPOLATOR_CNTL==0, "
    "signed vfetch offset + fc.y bounds + mesh_vs_mode invariant",
    "[gpu][ucode][msl4][sprint14]") {
  SECTION("[P1-GPU-06] MipFilter=basemap, explicit-LOD lod_bias, and 1D/3D getWeights") {
    UcodeProgramBuilder b;
    // Slot 0: setTexLOD r0.w
    TextureFetchInstruction set_lod{};
    set_lod.opcode = FetchOpcode::kSetTextureLod;
    set_lod.src_reg = 0U;
    set_lod.src_swiz =
        EncodeTextureSrcSwizzle({SwizzleChannel::kW, SwizzleChannel::kW, SwizzleChannel::kW});
    const std::uint32_t s_fetch0 = b.AddTFetchSlot(set_lod);

    // Slot 1: setGradientH r0.xyz
    TextureFetchInstruction set_gh{};
    set_gh.opcode = FetchOpcode::kSetTextureGradientsH;
    set_gh.src_reg = 0U;
    b.AddTFetchSlot(set_gh);

    // Slot 2: setGradientV r1.xyz
    TextureFetchInstruction set_gv{};
    set_gv.opcode = FetchOpcode::kSetTextureGradientsV;
    set_gv.src_reg = 1U;
    b.AddTFetchSlot(set_gv);

    // Slot 3: tfetch2D with MipFilter=basemap (Forza 4 HDR exposure / bloom / UI atlas) ->
    // must emit level(0.0f) even when use_computed_lod == true!
    TextureFetchInstruction tf_basemap{};
    tf_basemap.opcode = FetchOpcode::kTextureFetch;
    tf_basemap.src_reg = 0U;
    tf_basemap.dst_reg = 2U;
    tf_basemap.const_index = 0U;
    tf_basemap.dimension = TextureDimension::k2D;
    tf_basemap.mip_filter = TextureFilter::kBaseMap;
    tf_basemap.use_computed_lod = true;
    tf_basemap.lod_bias = 16;  // Must be ignored when MipFilter=basemap!
    b.AddTFetchSlot(tf_basemap);

    // Slot 4: tfetch2D explicit register LOD + positive instruction lod_bias (+1.5 = 24/16)
    TextureFetchInstruction tf_reglod_pos{};
    tf_reglod_pos.opcode = FetchOpcode::kTextureFetch;
    tf_reglod_pos.src_reg = 0U;
    tf_reglod_pos.dst_reg = 3U;
    tf_reglod_pos.const_index = 1U;
    tf_reglod_pos.dimension = TextureDimension::k2D;
    tf_reglod_pos.use_computed_lod = false;
    tf_reglod_pos.use_register_lod = true;
    tf_reglod_pos.lod_bias = 24;
    b.AddTFetchSlot(tf_reglod_pos);

    // Slot 5: tfetch2D explicit register LOD + negative instruction lod_bias (-0.5 = -8/16)
    TextureFetchInstruction tf_reglod_neg{};
    tf_reglod_neg.opcode = FetchOpcode::kTextureFetch;
    tf_reglod_neg.src_reg = 0U;
    tf_reglod_neg.dst_reg = 4U;
    tf_reglod_neg.const_index = 1U;
    tf_reglod_neg.dimension = TextureDimension::k2D;
    tf_reglod_neg.use_computed_lod = false;
    tf_reglod_neg.use_register_lod = true;
    tf_reglod_neg.lod_bias = -8;
    b.AddTFetchSlot(tf_reglod_neg);

    // Clause 2: explicit non-computed LOD w/ lod_bias, explicit reg gradients w/ lod_bias,
    // and 1D/3D getWeights (normalized & unnormalized).
    // Slot 6: tfetch2D UseComputedLOD=false with lod_bias = -1.0 (-16/16) -> must keep
    // signed bias + xenos_sampler_lod_bias inside level(max(0.0f, ...))!
    TextureFetchInstruction tf_expl_lod{};
    tf_expl_lod.opcode = FetchOpcode::kTextureFetch;
    tf_expl_lod.src_reg = 0U;
    tf_expl_lod.dst_reg = 5U;
    tf_expl_lod.const_index = 2U;
    tf_expl_lod.dimension = TextureDimension::k2D;
    tf_expl_lod.use_computed_lod = false;
    tf_expl_lod.use_register_lod = false;
    tf_expl_lod.lod_bias = -16;
    const std::uint32_t s_fetch1 = b.AddTFetchSlot(tf_expl_lod);

    // Slot 7: tfetch2D UseRegisterGradients=true with lod_bias = +1.0 (+16/16 => scale 2.0f)
    TextureFetchInstruction tf_grad_bias{};
    tf_grad_bias.opcode = FetchOpcode::kTextureFetch;
    tf_grad_bias.src_reg = 0U;
    tf_grad_bias.dst_reg = 6U;
    tf_grad_bias.const_index = 3U;
    tf_grad_bias.dimension = TextureDimension::k2D;
    tf_grad_bias.use_register_gradients = true;
    tf_grad_bias.lod_bias = 16;
    b.AddTFetchSlot(tf_grad_bias);

    // Slot 8: getWeights1D (normalized) on tf4
    TextureFetchInstruction tf_w1d{};
    tf_w1d.opcode = FetchOpcode::kGetTextureWeights;
    tf_w1d.src_reg = 0U;
    tf_w1d.dst_reg = 7U;
    tf_w1d.const_index = 4U;
    tf_w1d.dimension = TextureDimension::k1D;
    b.AddTFetchSlot(tf_w1d);

    // Slot 9: getWeights3D (normalized) on tf5
    TextureFetchInstruction tf_w3d{};
    tf_w3d.opcode = FetchOpcode::kGetTextureWeights;
    tf_w3d.src_reg = 0U;
    tf_w3d.dst_reg = 8U;
    tf_w3d.const_index = 5U;
    tf_w3d.dimension = TextureDimension::k3D;
    b.AddTFetchSlot(tf_w3d);

    // Slot 10: getWeights1D (unnormalized) on tf4
    TextureFetchInstruction tf_w1d_unnorm{};
    tf_w1d_unnorm.opcode = FetchOpcode::kGetTextureWeights;
    tf_w1d_unnorm.src_reg = 0U;
    tf_w1d_unnorm.dst_reg = 9U;
    tf_w1d_unnorm.const_index = 4U;
    tf_w1d_unnorm.dimension = TextureDimension::k1D;
    tf_w1d_unnorm.unnormalized_coords = true;
    b.AddTFetchSlot(tf_w1d_unnorm);

    // Slot 11: getWeights3D (unnormalized) on tf5
    TextureFetchInstruction tf_w3d_unnorm{};
    tf_w3d_unnorm.opcode = FetchOpcode::kGetTextureWeights;
    tf_w3d_unnorm.src_reg = 0U;
    tf_w3d_unnorm.dst_reg = 10U;
    tf_w3d_unnorm.const_index = 5U;
    tf_w3d_unnorm.dimension = TextureDimension::k3D;
    tf_w3d_unnorm.unnormalized_coords = true;
    b.AddTFetchSlot(tf_w3d_unnorm);

    // Combine all fetched registers into oC0 so DCE keeps every fetch alive.
    const std::uint32_t s_alu = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 11U,
        .vector_write_mask = 0xFU,
        .src_reg = {2U, 3U, 0U},
    });
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 11U,
        .vector_write_mask = 0xFU,
        .src_reg = {11U, 4U, 0U},
    });
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 11U,
        .vector_write_mask = 0xFU,
        .src_reg = {11U, 5U, 0U},
    });
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 11U,
        .vector_write_mask = 0xFU,
        .src_reg = {11U, 6U, 0U},
    });
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 11U,
        .vector_write_mask = 0xFU,
        .src_reg = {11U, 7U, 0U},
    });
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 11U,
        .vector_write_mask = 0xFU,
        .src_reg = {11U, 8U, 0U},
    });
    const std::uint32_t s_alu2 = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 11U,
        .vector_write_mask = 0xFU,
        .src_reg = {11U, 9U, 0U},
    });
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kAdd,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {11U, 10U, 0U},
    });

    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s_fetch0,
        .count = 6U,
        .serialize = MakeFetchSequence(6U, true),
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s_fetch1,
        .count = 6U,
        .serialize = MakeFetchSequence(6U, true),
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s_alu,
        .count = 6U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s_alu2,
        .count = 2U,
    });

    const CompiledShader ps = CompileUcodeToMsl4(b.Build(), ShaderType::kPixel);
    REQUIRE(ps.ok);
    // 1. MipFilter=basemap forces level(0.0f) on tex_0 (ignoring computed LOD & lod_bias).
    CHECK(ps.msl_source.find("tex_0.sample(smp_0, float2(r[0].x, r[0].y), level(0.0f));") !=
          std::string::npos);
    // 2. Explicit register LOD honors positive & negative tf.lod_bias.
    CHECK(ps.msl_source.find("level(tex_reg_lod + 1.5f)") != std::string::npos);
    CHECK(ps.msl_source.find("level(tex_reg_lod - 0.5f)") != std::string::npos);
    // 3. Explicit non-computed LOD combines signed tf.lod_bias + sampler lod_bias before clamping.
    CHECK(
        ps.msl_source.find("level(max(0.0f, -1.0f + xenos_sampler_lod_bias(fetch_consts, 2u)))") !=
        std::string::npos);
    // 4. Explicit register gradients apply tf.lod_bias via 2^bias scaling.
    CHECK(ps.msl_source.find("gradient2d(tex_grad_h.xy * 2.0f, tex_grad_v.xy * 2.0f)") !=
          std::string::npos);
    // 5. Real 1D and 3D fractional filter weights (normalized & unnormalized; never hardcoded
    // 0.0f).
    CHECK(ps.msl_source.find(
              "float4(fract(r[0].x * float(tex_4.get_width()) - 0.5f), 0.0f, 0.0f, 0.0f);") !=
          std::string::npos);
    CHECK(ps.msl_source.find(
              "float4(fract(float3(r[0].x, r[0].y, r[0].z) * float3(float(tex_5.get_width()), "
              "float(tex_5.get_height()), float(tex_5.get_depth())) - 0.5f), 0.0f);") !=
          std::string::npos);
    CHECK(ps.msl_source.find("float4(fract(r[0].x - 0.5f), 0.0f, 0.0f, 0.0f);") !=
          std::string::npos);
    CHECK(ps.msl_source.find("float4(fract(float3(r[0].x, r[0].y, r[0].z) - 0.5f), 0.0f);") !=
          std::string::npos);
  }

  SECTION("[P1-GPU-07] Per-RT edram_blend_control[4] isolates RT0=RGBA8 and RT1=7e3 MRTs") {
    STATIC_CHECK(sizeof(XelloSystemConstantsLayout) == 400U);
    STATIC_CHECK(alignof(XelloSystemConstantsLayout) == 16U);
    STATIC_CHECK(offsetof(XelloSystemConstantsLayout, edram_blend_control) == 384U);

    // Dual-MRT PS writing oC0 (RT0 = RGBA8 fixed-function) and oC1 (RT1 = 7e3 programmable).
    UcodeProgramBuilder b;
    const std::uint32_t s0 = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 0U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {0U, 0U, 0U},
    });
    b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = 1U,
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {1U, 1U, 0U},
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kInterpolators,
        .alloc_size = 1U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s0,
        .count = 2U,
    });
    const auto dwords = b.Build();

    // Case A: RT0 = RGBA8 (kNone), RT1 = 7e3 (k7e3ClampQuantize) -> ONLY RT1 reads dst_color1 and
    // indexes sys.edram_blend_control[1] (zero RT0 contamination, no sys.edram_format_flags!).
    {
      EmitOptions opts{};
      opts.edram_blend_rt_mask = 0x3U;
      opts.rt_blend_modes = {
          EdramBlendMode::kNone,
          EdramBlendMode::k7e3ClampQuantize,
          EdramBlendMode::kNone,
          EdramBlendMode::kNone,
      };
      opts.enable_programmable_blend_read = true;
      const CompiledShader ps = CompileUcodeToMsl4(dwords, ShaderType::kPixel, opts);
      REQUIRE(ps.ok);
      CHECK(ps.programmable_blend_rt_mask == 0x2U);
      CHECK(ps.msl_source.find("uint edram_blend_control[4];") != std::string::npos);
      CHECK(ps.msl_source.find("edram_format_flags") == std::string::npos);
      CHECK(ps.msl_source.find("dst_color0") == std::string::npos);
      CHECK(ps.msl_source.find("float4 dst_color1 [[color(1)]]") != std::string::npos);
      CHECK(ps.msl_source.find("sys.edram_blend_control[0]") == std::string::npos);
      CHECK(ps.msl_source.find("out.color1 = xenos_quantize_7e3(xenos_programmable_blend("
                               "out.color1, float4(0.0f), xenos_quantize_7e3(dst_color1), "
                               "sys.edram_blend_control[1], sys.blend_constant));") !=
            std::string::npos);
    }

    // Case B: RT0 = PWL + RT1 = 7e3 -> independent sys.edram_blend_control[0] vs [1].
    {
      EmitOptions opts{};
      opts.edram_blend_rt_mask = 0x3U;
      opts.rt_blend_modes = {
          EdramBlendMode::kPwlGamma,
          EdramBlendMode::k7e3ClampQuantize,
          EdramBlendMode::kNone,
          EdramBlendMode::kNone,
      };
      opts.enable_programmable_blend_read = true;
      const CompiledShader ps = CompileUcodeToMsl4(dwords, ShaderType::kPixel, opts);
      REQUIRE(ps.ok);
      CHECK(ps.programmable_blend_rt_mask == 0x3U);
      CHECK(ps.msl_source.find("sys.edram_blend_control[0], sys.blend_constant") !=
            std::string::npos);
      CHECK(ps.msl_source.find("sys.edram_blend_control[1], sys.blend_constant") !=
            std::string::npos);
    }
  }

  SECTION("[P1-GPU-12] Explicit all-flat SQ_INTERPOLATOR_CNTL == 0 honors [[flat]]") {
    RegisterFile regs;
    // 1. Fresh/uninitialized RegisterFile (never written) -> default smooth/center.
    const InterpolatorQualifierMasks uninit_masks = ComputeInterpolatorQualifierMasks(regs);
    CHECK(uninit_masks.flat_mask == 0U);
    CHECK(uninit_masks.centroid_mask == 0U);

    // 2. Explicitly programmed SQ_INTERPOLATOR_CNTL = 0x00000000 -> all 16 interpolators flat!
    regs.Write(Register::kSqInterpolatorCntl, 0x00000000U);
    const InterpolatorQualifierMasks all_flat = ComputeInterpolatorQualifierMasks(regs);
    CHECK(all_flat.flat_mask == 0xFFFFU);
    CHECK(all_flat.centroid_mask == 0U);

    // 3. Explicit all-flat with param_gen enabled on slot 3 -> slot 3 excluded from flat_mask.
    regs.Write(Register::kSqProgramCntl, 1U << 18U);
    regs.Write(Register::kSqContextMisc, 3U << 8U);
    const InterpolatorQualifierMasks flat_excl_pg = ComputeInterpolatorQualifierMasks(regs);
    CHECK(flat_excl_pg.flat_mask == static_cast<std::uint16_t>(~(1U << 3U)));
    CHECK(flat_excl_pg.centroid_mask == 0U);

    // 4. Reset() restores uninitialized default smooth behavior.
    regs.Reset();
    const InterpolatorQualifierMasks after_reset = ComputeInterpolatorQualifierMasks(regs);
    CHECK(after_reset.flat_mask == 0U);
    CHECK(after_reset.centroid_mask == 0U);
  }

  SECTION(
      "[P1-GPU-13] Negative signed vfetch offset, fc.y size_dwords bounds & mesh [[invariant]]") {
    UcodeProgramBuilder b;
    // Negative signed vfetch offset = -4 on vf0 (stride 8).
    const std::uint32_t s_vf = b.AddVFetchSlot(VertexFetchInstruction{
        .opcode = FetchOpcode::kVertexFetch,
        .src_reg = 0U,
        .dst_reg = 1U,
        .dst_swiz = 0x688U,
        .const_index = 0U,
        .const_index_sel = 0U,
        .format = VertexFormat::k32_32_32_32Float,
        .stride = 8U,
        .offset = -4,
    });
    const std::uint32_t s_pos = b.AddAluSlot(AluInstruction{
        .vector_opc = AluVectorOpcode::kMax,
        .vector_dest = static_cast<std::uint8_t>(export_position),
        .vector_write_mask = 0xFU,
        .export_data = true,
        .src_reg = {1U, 1U, 0U},
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExec,
        .address = s_vf,
        .count = 1U,
        .serialize = 0x1U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kAlloc,
        .alloc_type = AllocType::kPosition,
        .alloc_size = 0U,
    });
    b.AddCf(ControlFlowInstruction{
        .opcode = ControlFlowOpcode::kExecEnd,
        .address = s_pos,
        .count = 1U,
    });
    const auto dwords = b.Build();

    // 1. Standard VS: verify signed offset added to fc.x BEFORE bounds checking (never clamped
    //    to 0 before fc.x!) and fc.y size_dwords upper-bound check emitted cleanly.
    const CompiledShader vs = CompileUcodeToMsl4(dwords, ShaderType::kVertex);
    REQUIRE(vs.ok);
    CHECK(vs.msl_source.find("if (word_idx < 0l || ulong(word_idx) >= min(ulong(limit), "
                             "0x08000000ul)) {") != std::string::npos);
    CHECK(vs.msl_source.find("long vf_1_word = long(vf_1_fc.x >> 2u) + long(vf_1_vidx * 8 + "
                             "(-4));") != std::string::npos);
    CHECK(vs.msl_source.find("uint vf_1_size = vf_1_fc.y & 0x3FFFFFFFu;") != std::string::npos);
    CHECK(vs.msl_source.find(
              "uint vf_1_limit = (vf_1_size != 0u) ? ((vf_1_fc.x >> 2u) + vf_1_size) : 0u;") !=
          std::string::npos);
    CHECK(vs.msl_source.find("max(0, vf_1_vidx") == std::string::npos);

    // 2. mesh_vs_mode emits [[position, invariant]] by default (enable_invariant_position = true)
    //    and respects enable_invariant_position = false cleanly.
    EmitOptions mesh_inv_opts{};
    mesh_inv_opts.emit_mesh_callable_vs = true;
    mesh_inv_opts.enable_invariant_position = true;
    const CompiledShader mesh_inv = CompileUcodeToMsl4(dwords, ShaderType::kVertex, mesh_inv_opts);
    REQUIRE(mesh_inv.ok);
    CHECK(mesh_inv.msl_source.find("float4 position [[position, invariant]];") !=
          std::string::npos);

    EmitOptions mesh_no_inv_opts = mesh_inv_opts;
    mesh_no_inv_opts.enable_invariant_position = false;
    const CompiledShader mesh_no_inv =
        CompileUcodeToMsl4(dwords, ShaderType::kVertex, mesh_no_inv_opts);
    REQUIRE(mesh_no_inv.ok);
    CHECK(mesh_no_inv.msl_source.find("float4 position [[position]];") != std::string::npos);
    CHECK(mesh_no_inv.msl_source.find("[[position, invariant]]") == std::string::npos);
  }
}

TEST_CASE(
    "Sprint 15: Raw XDK QuadPatch domain VS symmetric ABI + adaptive <=0/NaN patch culling "
    "& raw XDK getGradients1D (dfdx(u), dfdy(u), dfdx(v), dfdy(v)) channel order",
    "[gpu][ucode][msl4][tess][sprint15]") {
  SECTION(
      "Raw XDK adaptive QuadPatch domain VS (0x649C07D6D147F57A) compiles with symmetric "
      "r0=(patch_index, u_sym, v_sym), r1=(QUADID) and adaptive patch culling") {
    constexpr std::array<std::uint32_t, 87U> k_retail_quadpatch_vs = {{
        0xF2556004U, 0x600A1200U, 0x10000000U, 0x00006010U, 0x10161200U, 0x12000001U, 0x00000000U,
        0x0000C400U, 0xC2000000U, 0x00005017U, 0x001C1200U, 0x22000000U, 0x1DF82000U, 0x001F3A21U,
        0x00000004U, 0x05F83000U, 0x401F3A21U, 0x00000104U, 0x05F84000U, 0x401F3A21U, 0x00000204U,
        0x05F85000U, 0x401F3A21U, 0x00000304U, 0xC8090000U, 0x02B1C100U, 0x60140000U, 0xC80F0000U,
        0x00A0CB00U, 0xE1000000U, 0xC80F0001U, 0x026C0000U, 0xA0011400U, 0x6C100A00U, 0x000000B1U,
        0xE2000001U, 0xC80F0000U, 0x18DDDD00U, 0xE2000000U, 0x6C100A00U, 0x000000C6U, 0xE2000001U,
        0xC80F0000U, 0x18777700U, 0xE2000000U, 0x6C100A00U, 0x0000001BU, 0xE2000001U, 0xC80F0000U,
        0x18AAAA00U, 0xE2000000U, 0xC80F0002U, 0x00006C00U, 0xE1020000U, 0xC80F0002U, 0x0000B100U,
        0xEB030002U, 0xC80F0002U, 0x0000C600U, 0xEB040002U, 0xC80F0002U, 0x00001B00U, 0xEB050002U,
        0xC8030000U, 0x00C46CB1U, 0x8B021515U, 0x51081001U, 0x0F1F5FF8U, 0x00004000U, 0xC8020002U,
        0x016C6CB1U, 0x8B01FFFFU, 0xC801803EU, 0x00000000U, 0xAF020000U, 0xC802803EU, 0x00000000U,
        0xAF020100U, 0xC804803EU, 0x00000000U, 0xAF020200U, 0xC808803EU, 0x00000000U, 0xAF020300U,
        0x00000000U, 0x00000000U, 0x00000000U,
    }};

    EmitOptions mesh_opts{};
    mesh_opts.emit_tess_mesh_vs = true;
    const CompiledShader mesh_vs =
        CompileUcodeToMsl4(k_retail_quadpatch_vs, ShaderType::kVertex, mesh_opts);
    REQUIRE(mesh_vs.ok);
    CHECK(mesh_vs.warnings.empty());
    CHECK(mesh_vs.msl_source.find("int(r[0].x)") != std::string::npos);
    CHECK(
        mesh_vs.msl_source.find(
            "const float u_sym = (domain_uvw.x > 0.5f) ? (1.0f - domain_uvw.x) : domain_uvw.x;") !=
        std::string::npos);
    CHECK(mesh_vs.msl_source.find("return float3(float(patch_index), u_sym, v_sym);") !=
          std::string::npos);
    CHECK(mesh_vs.msl_source.find("return float4(float(quad_id), 0.0f, 0.0f, 0.0f);") !=
          std::string::npos);
    CHECK(mesh_vs.msl_source.find("inline bool xenos_tess_adaptive_patch_culled(") !=
          std::string::npos);
    CHECK(mesh_vs.msl_source.find(
              "if (xenos_tess_adaptive_patch_culled(tess_params.patch_topology, raw_edges)) {") !=
          std::string::npos);

    EmitOptions comp_opts{};
    comp_opts.tessellation_domain_mode = true;
    comp_opts.compute_memexport_mode = true;
    const CompiledShader comp_vs =
        CompileUcodeToMsl4(k_retail_quadpatch_vs, ShaderType::kVertex, comp_opts);
    REQUIRE(comp_vs.ok);
    CHECK(comp_vs.warnings.empty());
    CHECK(comp_vs.msl_source.find("xenos_tess_build_domain_r0(") != std::string::npos);
    CHECK(comp_vs.msl_source.find(
              "if (xenos_tess_adaptive_patch_culled(tess_params.patch_topology, raw_edges)) {") !=
          std::string::npos);
  }

  SECTION(
      "Raw XDK Loop-Blinn vector-font PS (0x03103E737C1B8284) emits (dfdx(u), dfdy(u), "
      "dfdx(v), dfdy(v)) for getGradients1D") {
    constexpr std::array<std::uint32_t, 60U> k_retail_font_grad_ps = {{
        0x00103003U, 0x00001200U, 0xC4000000U, 0x00006006U, 0x600C1200U, 0x12000000U, 0x00001012U,
        0x00002200U, 0x00000000U, 0xC8080000U, 0x016C6CB1U, 0xEB000000U, 0xC8010002U, 0x001BC600U,
        0xE1000000U, 0x00080052U, 0x1F1FF3F8U, 0x00000000U, 0x4C240000U, 0x006C1BB1U, 0xA101FE01U,
        0xA0108080U, 0x0000006CU, 0xC2000000U, 0xA0208080U, 0x000000B1U, 0xC2000000U, 0xC8010000U,
        0x001818B1U, 0xD10000FEU, 0xA1220002U, 0x00C6B16CU, 0xE1000080U, 0xC8010000U, 0x04B16CC6U,
        0x8B02FFFEU, 0xA8200000U, 0x00000041U, 0xC20000FEU, 0x4C400200U, 0x000000B1U, 0xE2000000U,
        0xC8060000U, 0x00BCB600U, 0xE1020200U, 0xC9020000U, 0x04B16C6CU, 0x8B00FEFEU, 0xC8010000U,
        0x00C66C00U, 0xE1000000U, 0xA8100000U, 0x00000000U, 0xC2000000U, 0xA0488080U, 0x006CB1C6U,
        0xC1000000U, 0x00000000U, 0x00000000U, 0x00000000U,
    }};

    const CompiledShader ps = CompileUcodeToMsl4(k_retail_font_grad_ps, ShaderType::kPixel);
    REQUIRE(ps.ok);
    CHECK(ps.warnings.empty());
    CHECK(ps.msl_source.find("float2 tf_3_dx = dfdx(tf_3_uv);") != std::string::npos);
    CHECK(ps.msl_source.find("float2 tf_3_dy = dfdy(tf_3_uv);") != std::string::npos);
    CHECK(ps.msl_source.find("float4 tf_3 = float4(tf_3_dx.x, tf_3_dy.x, tf_3_dx.y, tf_3_dy.y);") !=
          std::string::npos);
    CHECK(ps.msl_source.find("r[0].x = tf_3.x;") != std::string::npos);
    CHECK(ps.msl_source.find("r[0].w = tf_3.y;") != std::string::npos);
  }

  SECTION(
      "Sprint 16: PackD3D9StateFlags suppresses stale RB_COLORCONTROL::alpha_test_enable under "
      "EdramMode::kDepthOnly and compiles retail XDK D3DDevice::Clear shaders cleanly") {
    RegisterFile regs;
    // Exact Forza 4 / XDK D3DDevice::Clear(Z|S) stale color-control word: alpha_test_enable=1,
    // alpha_func=kGreater (4).
    regs.Write(Register::kRbColorControl, 0x8700000CU);

    // Under EdramMode::kColorDepth (including cmask=0 alpha-tested depth pre-passes), alpha test
    // MUST remain active.
    RbModeControl mc{};
    mc.set_edram_mode(EdramMode::kColorDepth);
    regs.Write(Register::kRbModeControl, mc.raw);
    regs.Write(Register::kRbColorMask, 0x00000000U);
    const std::uint32_t flags_color_depth =
        PackD3D9StateFlags(regs, /*half_pixel_offset_enable=*/true);
    CHECK((flags_color_depth & d3d9_flag_alpha_test_enable) != 0U);

    // Under EdramMode::kDepthOnly (5), ATI Xenos hardware bypasses the color ROP & fixed-function
    // alpha test so D3DDevice::Clear(Z|S) with zero-alpha passthrough PS is never discarded.
    mc.set_edram_mode(EdramMode::kDepthOnly);
    regs.Write(Register::kRbModeControl, mc.raw);
    const std::uint32_t flags_depth_only =
        PackD3D9StateFlags(regs, /*half_pixel_offset_enable=*/true);
    CHECK((flags_depth_only & d3d9_flag_alpha_test_enable) == 0U);

    // Raw XDK D3DDevice::Clear VS (0xDCB0A10386B81456) + PS (0x8391FFB8F4EA66F3) compile cleanly.
    constexpr std::array<std::uint32_t, 27U> k_xdk_clear_vs = {{
        0x30052003U, 0x00001200U, 0xC4000000U, 0x00001005U, 0x00001200U, 0xC2000000U, 0x00001006U,
        0x10071200U, 0x22000000U, 0x30081000U, 0x00393A88U, 0x00000007U, 0x00080000U, 0x40263688U,
        0x00000300U, 0xC80F8000U, 0x00000000U, 0xE2000000U, 0xC80F803EU, 0x00000000U, 0xE2010100U,
        0xC8000000U, 0x00000000U, 0xE2000000U, 0x00000000U, 0x00000000U, 0x00000000U,
    }};
    constexpr std::array<std::uint32_t, 9U> k_xdk_clear_ps = {{
        0x00000000U,
        0x1001C400U,
        0x22000000U,
        0xC80F8000U,
        0x00000000U,
        0xE2000000U,
        0x00000000U,
        0x00000000U,
        0x00000000U,
    }};
    const CompiledShader vs = CompileUcodeToMsl4(k_xdk_clear_vs, ShaderType::kVertex);
    const CompiledShader ps = CompileUcodeToMsl4(k_xdk_clear_ps, ShaderType::kPixel);
    REQUIRE(vs.ok);
    REQUIRE(ps.ok);
    CHECK(vs.warnings.empty());
    CHECK(ps.warnings.empty());
  }
}

}  // namespace xello::gpu::ucode
