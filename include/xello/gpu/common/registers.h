// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/base/bit_ops.h"
#include "xello/gpu/common/xenos.h"

#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <string_view>
#include <unordered_map>

namespace xello::gpu {

// Full Xenos R500 register index space [0x0000..0x4FFF] (20,480 dwords = 80 KiB).
inline constexpr std::uint32_t register_file_size = 0x5000U;
inline constexpr std::uint32_t mmio_register_count = 0x1000U;

// Shader constant register ranges inside the unified 0x5000 register space.
inline constexpr std::uint32_t alu_const_base = 0x4000U;
inline constexpr std::uint32_t vs_const_base = 0x4000U;
inline constexpr std::uint32_t ps_const_base = 0x4400U;
inline constexpr std::uint32_t vs_float4_const_count = 256U;
inline constexpr std::uint32_t ps_float4_const_count = 256U;
inline constexpr std::uint32_t total_float4_const_count = 512U;
inline constexpr std::uint32_t alu_const_dword_count = total_float4_const_count * 4U;  // 0x800

inline constexpr std::uint32_t fetch_const_base = 0x4800U;
inline constexpr std::uint32_t texture_fetch_const_count = 32U;
inline constexpr std::uint32_t texture_fetch_const_words = 6U;
inline constexpr std::uint32_t vertex_fetch_const_count = 96U;
inline constexpr std::uint32_t vertex_fetch_const_words = 2U;
inline constexpr std::uint32_t fetch_const_dword_count =
    texture_fetch_const_count * texture_fetch_const_words;  // 192 = 0xC0

static_assert(vertex_fetch_const_count * vertex_fetch_const_words == fetch_const_dword_count,
              "Xenos vertex (96x2) and texture (32x6) fetch constant banks must alias 192 dwords.");

inline constexpr std::uint32_t bool_const_base = 0x4900U;
inline constexpr std::uint32_t bool_const_word_count = 8U;
inline constexpr std::uint32_t bool_const_bit_count = bool_const_word_count * 32U;

inline constexpr std::uint32_t loop_const_base = 0x4908U;
inline constexpr std::uint32_t loop_const_count = 32U;

inline constexpr std::uint32_t pa_cl_ucp_base = 0x2140U;
inline constexpr std::uint32_t user_clip_plane_count = 6U;

// Power-on defaults applied by RegisterFile::Reset() matching the state Direct3D 9 always
// programs on Xbox 360: all color channels writable (an explicit 0 written later is preserved
// for Z-prepass / stencil-only passes), viewport X/Y/Z scale+offset enabled with VTX_W0_FMT
// (shader exports W, not 1/W), and Direct3D [0, w] clip-space Z.
inline constexpr std::uint32_t reset_rb_color_mask = 0x0000FFFFU;
inline constexpr std::uint32_t reset_pa_cl_vte_cntl = 0x0000043FU;
inline constexpr std::uint32_t reset_pa_cl_clip_cntl = 1U << 19U;

// Canonical Xenos R500 register indices (dword indices in [0x0000..0x4FFF]).
enum class Register : std::uint16_t {
  // Command Processor (CP) & Scratch MMIO (0x0000..0x0FFF)
  kCpRbBase = 0x01C0U,
  kCpRbCntl = 0x01C1U,
  kCpRbRptrAddr = 0x01C3U,
  kCpRbRptr = 0x01C4U,
  kCpRbWptr = 0x01C5U,
  kCpRbWptrDelay = 0x01C6U,
  kCpRbRptrWr = 0x01C7U,
  // Xenos scratch-register writeback control (verified live in retail d3d9.lib PM4 streams:
  // SCRATCH_UMSK bits[7:0] = reg0..7 writeback mask, bits[17:16] = endian swap mode;
  // SCRATCH_ADDR = physical base of 8-dword writeback block for SCRATCH_REG0..7).
  kScratchUmsk = 0x01DCU,
  kScratchAddr = 0x01DDU,
  kScratchReg0 = 0x0578U,
  kScratchReg1 = 0x0579U,
  kScratchReg2 = 0x057AU,
  kScratchReg3 = 0x057BU,
  kScratchReg4 = 0x057CU,
  kScratchReg5 = 0x057DU,
  kScratchReg6 = 0x057EU,
  kScratchReg7 = 0x057FU,

  // Render Backend Surface / MRT / Scissor (0x2000..0x20FF)
  kRbSurfaceInfo = 0x2000U,
  kRbColorInfo = 0x2001U,
  kRbDepthInfo = 0x2002U,
  kRbColor1Info = 0x2003U,
  kRbColor2Info = 0x2004U,
  kRbColor3Info = 0x2005U,
  kPaScScreenScissorTl = 0x200EU,
  kPaScScreenScissorBr = 0x200FU,
  kPaScWindowOffset = 0x2080U,
  kPaScWindowScissorTl = 0x2081U,
  kPaScWindowScissorBr = 0x2082U,

  // VGT / Blend Constants / Stencil / Viewport / Shader Sequencer (0x2100..0x21FF)
  kVgtMaxVtxIndx = 0x2100U,
  kVgtMinVtxIndx = 0x2101U,
  kVgtIndxOffset = 0x2102U,
  kVgtMultiPrimIbResetIndx = 0x2103U,
  kRbColorMask = 0x2104U,
  kRbBlendRed = 0x2105U,
  kRbBlendGreen = 0x2106U,
  kRbBlendBlue = 0x2107U,
  kRbBlendAlpha = 0x2108U,
  kRbFogColor = 0x2109U,
  kRbStencilRefMaskBf = 0x210AU,
  kRbStencilRefMask = 0x210DU,
  kRbAlphaRef = 0x210EU,
  kPaClVportXScale = 0x210FU,
  kPaClVportXOffset = 0x2110U,
  kPaClVportYScale = 0x2111U,
  kPaClVportYOffset = 0x2112U,
  kPaClVportZScale = 0x2113U,
  kPaClVportZOffset = 0x2114U,
  // User clip planes PA_CL_UCP_{0..5}_{X,Y,Z,W} (6 planes x 4 IEEE FP32 components).
  kPaClUcp0X = 0x2140U,
  kPaClUcp0Y = 0x2141U,
  kPaClUcp0Z = 0x2142U,
  kPaClUcp0W = 0x2143U,
  kPaClUcp1X = 0x2144U,
  kPaClUcp1Y = 0x2145U,
  kPaClUcp1Z = 0x2146U,
  kPaClUcp1W = 0x2147U,
  kPaClUcp2X = 0x2148U,
  kPaClUcp2Y = 0x2149U,
  kPaClUcp2Z = 0x214AU,
  kPaClUcp2W = 0x214BU,
  kPaClUcp3X = 0x214CU,
  kPaClUcp3Y = 0x214DU,
  kPaClUcp3Z = 0x214EU,
  kPaClUcp3W = 0x214FU,
  kPaClUcp4X = 0x2150U,
  kPaClUcp4Y = 0x2151U,
  kPaClUcp4Z = 0x2152U,
  kPaClUcp4W = 0x2153U,
  kPaClUcp5X = 0x2154U,
  kPaClUcp5Y = 0x2155U,
  kPaClUcp5Z = 0x2156U,
  kPaClUcp5W = 0x2157U,
  kSqProgramCntl = 0x2180U,
  kSqContextMisc = 0x2181U,
  kSqInterpolatorCntl = 0x2182U,
  kSqWrapping0 = 0x2183U,
  kSqWrapping1 = 0x2184U,
  kSqPsProgram = 0x2185U,
  kSqVsProgram = 0x2186U,
  kVgtEventInitiator = 0x21F9U,
  kVgtDmaBase = 0x21FAU,
  kVgtDmaSize = 0x21FBU,
  kVgtDrawInitiator = 0x21FCU,

  // Depth / Blend / Clip / Rasterizer / Mode Control (0x2200..0x22FF)
  kRbDepthControl = 0x2200U,
  kRbBlendControl0 = 0x2201U,
  kRbColorControl = 0x2202U,
  kPaClClipCntl = 0x2204U,
  kPaSuScModeCntl = 0x2205U,
  kPaClVteCntl = 0x2206U,
  kRbModeControl = 0x2208U,
  kRbSampleCountCtl = 0x2209U,
  kRbColorDestMask = 0x220AU,
  kRbBlendControl1 = 0x220BU,
  kRbBlendControl2 = 0x220CU,
  kRbBlendControl3 = 0x220DU,
  kPaSuPointSize = 0x2280U,
  kPaSuPointMinMax = 0x2281U,
  kPaSuLineCntl = 0x2282U,
  kPaScLineStipple = 0x2283U,
  // ATI Xenos R500 hardware tessellation / HOS registers (empirically confirmed on retail
  // tessellation titles at 0x2284..0x2288: OUTPUT_PATH_CNTL + HOS_CNTL/MAX/MIN/REUSE_DEPTH).
  kVgtOutputPathCntl = 0x2284U,
  kVgtHosCntl = 0x2285U,
  kVgtHosMaxTessLevel = 0x2286U,
  kVgtHosMinTessLevel = 0x2287U,
  kVgtHosReuseDepth = 0x2288U,
  // PA_SC_VIZ_QUERY and PA_SU_VTX_CNTL are distinct registers on Xenos / Adreno 2xx:
  // PA_SC_VIZ_QUERY lives at 0x2293 while PA_SU_VTX_CNTL follows PA_SC_LINE_CNTL (0x2300) and
  // PA_SC_AA_CONFIG (0x2301) at 0x2302.
  kPaScVizQuery = 0x2293U,
  kPaScLineCntl = 0x2300U,
  kPaScAaConfig = 0x2301U,
  kPaSuVtxCntl = 0x2302U,
  kPaClGbVertClipAdj = 0x2303U,
  kPaClGbVertDiscAdj = 0x2304U,
  kPaClGbHorzClipAdj = 0x2305U,
  kPaClGbHorzDiscAdj = 0x2306U,
  kPaScAaMask = 0x2312U,

  // Render Backend Copy / Resolve, Sample Counts & Polygon Offset (0x2300..0x23FF)
  kRbCopyControl = 0x2318U,
  kRbCopyDestBase = 0x2319U,
  kRbCopyDestPitch = 0x231AU,
  kRbCopyDestInfo = 0x231BU,
  kRbCopyDestPixelOffset = 0x231CU,
  kRbDepthClearValue = 0x231DU,
  kRbClearColor = 0x231EU,
  kRbColorClearHi = 0x231FU,
  kRbSampleCountAddr = 0x2325U,
  kPaSuPolyOffsetFrontScale = 0x2380U,
  kPaSuPolyOffsetFrontOffset = 0x2381U,
  kPaSuPolyOffsetBackScale = 0x2382U,
  kPaSuPolyOffsetBackOffset = 0x2383U,

  // Shader Constant Banks (0x4000..0x4927)
  kSqAluConstBase = alu_const_base,
  kSqVsConstBase = vs_const_base,
  kSqPsConstBase = ps_const_base,
  kSqFetchConstBase = fetch_const_base,
  kSqCfBooleansBase = bool_const_base,
  kSqCfLoopBase = loop_const_base,
};

[[nodiscard]] constexpr std::uint32_t RegIndex(Register reg) noexcept {
  return static_cast<std::uint32_t>(reg);
}

// Coarse subsystem dirty flags for fast Metal 4 state-delta checks between draws.
enum class RegisterDirtyFlag : std::uint16_t {
  kNone = 0U,
  kAluConstants = 1U << 0U,
  kFetchConstants = 1U << 1U,
  kBoolConstants = 1U << 2U,
  kLoopConstants = 1U << 3U,
  kViewport = 1U << 4U,
  kScissor = 1U << 5U,
  kRasterizer = 1U << 6U,
  kDepthStencil = 1U << 7U,
  kBlend = 1U << 8U,
  kRenderTargets = 1U << 9U,
  kResolve = 1U << 10U,
  kShaderConfig = 1U << 11U,
  kDraw = 1U << 12U,
  kGeneral = 1U << 13U,
  kAll = (1U << 14U) - 1U,
};

// 4-component float vector matching Xenos ALU constant slots.
struct Float4 {
  float x = 0.0F;
  float y = 0.0F;
  float z = 0.0F;
  float w = 0.0F;

  [[nodiscard]] constexpr bool operator==(const Float4&) const noexcept = default;
};

// Blend constant RGBA color from RB_BLEND_{RED,GREEN,BLUE,ALPHA}.
struct BlendColor {
  float red = 0.0F;
  float green = 0.0F;
  float blue = 0.0F;
  float alpha = 0.0F;

  [[nodiscard]] constexpr bool operator==(const BlendColor&) const noexcept = default;
};

// Viewport transform parameters from PA_CL_VPORT_{X,Y,Z}{SCALE,OFFSET}.
struct ViewportState {
  float x_scale = 0.0F;
  float x_offset = 0.0F;
  float y_scale = 0.0F;
  float y_offset = 0.0F;
  float z_scale = 0.0F;
  float z_offset = 0.0F;

  [[nodiscard]] constexpr bool operator==(const ViewportState&) const noexcept = default;
};

// Decoded scissor rectangle (top-left inclusive, bottom-right exclusive).
struct ScissorRect {
  std::uint32_t left = 0U;
  std::uint32_t top = 0U;
  std::uint32_t right = 0U;
  std::uint32_t bottom = 0U;
  bool window_offset_disable = false;

  [[nodiscard]] constexpr bool operator==(const ScissorRect&) const noexcept = default;
};

// SQ_PROGRAM_CNTL (0x2180)
struct SqProgramCntl {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr std::uint32_t vs_regs() const noexcept {
    return xello::base::ExtractBits(raw, 0U, 6U);
  }
  constexpr void set_vs_regs(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 0U, 6U);
  }
  [[nodiscard]] constexpr std::uint32_t ps_regs() const noexcept {
    return xello::base::ExtractBits(raw, 8U, 6U);
  }
  constexpr void set_ps_regs(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 8U, 6U);
  }
  [[nodiscard]] constexpr bool vs_resource() const noexcept {
    return xello::base::ExtractBits(raw, 16U, 1U) != 0U;
  }
  constexpr void set_vs_resource(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 16U, 1U);
  }
  [[nodiscard]] constexpr bool ps_resource() const noexcept {
    return xello::base::ExtractBits(raw, 17U, 1U) != 0U;
  }
  constexpr void set_ps_resource(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 17U, 1U);
  }
  [[nodiscard]] constexpr bool param_gen() const noexcept {
    return xello::base::ExtractBits(raw, 18U, 1U) != 0U;
  }
  constexpr void set_param_gen(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 18U, 1U);
  }
  [[nodiscard]] constexpr bool gen_index_pix() const noexcept {
    return xello::base::ExtractBits(raw, 19U, 1U) != 0U;
  }
  constexpr void set_gen_index_pix(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 19U, 1U);
  }
  [[nodiscard]] constexpr std::uint32_t vs_export_count() const noexcept {
    return xello::base::ExtractBits(raw, 20U, 4U);
  }
  constexpr void set_vs_export_count(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 20U, 4U);
  }
  [[nodiscard]] constexpr std::uint32_t vs_export_mode() const noexcept {
    return xello::base::ExtractBits(raw, 24U, 3U);
  }
  constexpr void set_vs_export_mode(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 24U, 3U);
  }
  [[nodiscard]] constexpr bool ps_export_z() const noexcept {
    return xello::base::ExtractBits(raw, 27U, 1U) != 0U;
  }
  constexpr void set_ps_export_z(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 27U, 1U);
  }
  [[nodiscard]] constexpr std::uint32_t ps_export_mode() const noexcept {
    return xello::base::ExtractBits(raw, 27U, 4U);
  }
  constexpr void set_ps_export_mode(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 27U, 4U);
  }
  [[nodiscard]] constexpr bool gen_index_vtx() const noexcept {
    return xello::base::ExtractBits(raw, 31U, 1U) != 0U;
  }
  constexpr void set_gen_index_vtx(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 31U, 1U);
  }
};

// SQ_CONTEXT_MISC (0x2181)
struct SqContextMisc {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr bool inst_pred_optimize() const noexcept {
    return xello::base::ExtractBits(raw, 0U, 1U) != 0U;
  }
  constexpr void set_inst_pred_optimize(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 0U, 1U);
  }
  [[nodiscard]] constexpr bool sc_output_screen_xy() const noexcept {
    return xello::base::ExtractBits(raw, 1U, 1U) != 0U;
  }
  constexpr void set_sc_output_screen_xy(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 1U, 1U);
  }
  [[nodiscard]] constexpr std::uint32_t sc_sample_cntl() const noexcept {
    return xello::base::ExtractBits(raw, 2U, 2U);
  }
  constexpr void set_sc_sample_cntl(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 2U, 2U);
  }
  [[nodiscard]] constexpr std::uint32_t param_gen_pos() const noexcept {
    return xello::base::ExtractBits(raw, 8U, 8U);
  }
  constexpr void set_param_gen_pos(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 8U, 8U);
  }
  [[nodiscard]] constexpr bool perf_counter_ref() const noexcept {
    return xello::base::ExtractBits(raw, 16U, 1U) != 0U;
  }
  constexpr void set_perf_counter_ref(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 16U, 1U);
  }
  [[nodiscard]] constexpr bool yield_optimize() const noexcept {
    return xello::base::ExtractBits(raw, 17U, 1U) != 0U;
  }
  constexpr void set_yield_optimize(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 17U, 1U);
  }
  [[nodiscard]] constexpr bool tx_cache_sel() const noexcept {
    return xello::base::ExtractBits(raw, 18U, 1U) != 0U;
  }
  constexpr void set_tx_cache_sel(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 18U, 1U);
  }
};

// SQ_INTERPOLATOR_CNTL (0x2182)
//   bits [15:0]  param_shade: per-interpolator shading mode (0 = flat, 1 = smooth).
//   bits [31:16] sampling_pattern: per-interpolator MSAA sampling location when
//                SQ_CONTEXT_MISC::sc_sample_cntl == 2 (0 = centroid, 1 = center).
struct SqInterpolatorCntl {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr std::uint16_t param_shade() const noexcept {
    return static_cast<std::uint16_t>(xello::base::ExtractBits(raw, 0U, 16U));
  }
  constexpr void set_param_shade(std::uint16_t value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 0U, 16U);
  }
  [[nodiscard]] constexpr std::uint16_t sampling_pattern() const noexcept {
    return static_cast<std::uint16_t>(xello::base::ExtractBits(raw, 16U, 16U));
  }
  constexpr void set_sampling_pattern(std::uint16_t value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 16U, 16U);
  }
};

// VGT_DRAW_INITIATOR (0x21FC)
struct VgtDrawInitiator {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr PrimitiveType prim_type() const noexcept {
    return static_cast<PrimitiveType>(xello::base::ExtractBits(raw, 0U, 6U));
  }
  constexpr void set_prim_type(PrimitiveType value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 0U, 6U);
  }
  [[nodiscard]] constexpr IndexSource source_select() const noexcept {
    return static_cast<IndexSource>(xello::base::ExtractBits(raw, 6U, 2U));
  }
  constexpr void set_source_select(IndexSource value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 6U, 2U);
  }
  [[nodiscard]] constexpr MajorMode major_mode() const noexcept {
    return static_cast<MajorMode>(xello::base::ExtractBits(raw, 8U, 2U));
  }
  constexpr void set_major_mode(MajorMode value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 8U, 2U);
  }
  [[nodiscard]] constexpr bool not_eop() const noexcept {
    return xello::base::ExtractBits(raw, 10U, 1U) != 0U;
  }
  constexpr void set_not_eop(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 10U, 1U);
  }
  [[nodiscard]] constexpr IndexFormat index_size() const noexcept {
    return static_cast<IndexFormat>(xello::base::ExtractBits(raw, 11U, 1U));
  }
  constexpr void set_index_size(IndexFormat value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 11U, 1U);
  }
  [[nodiscard]] constexpr bool use_opaq() const noexcept {
    return xello::base::ExtractBits(raw, 12U, 1U) != 0U;
  }
  constexpr void set_use_opaq(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 12U, 1U);
  }
  [[nodiscard]] constexpr std::uint32_t num_indices() const noexcept {
    return xello::base::ExtractBits(raw, 16U, 16U);
  }
  constexpr void set_num_indices(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 16U, 16U);
  }
};

// VGT_DMA_SIZE (0x21FB): index buffer DMA word count & 32-bit/16-bit endian swap mode.
struct VgtDmaSize {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr std::uint32_t num_words() const noexcept {
    return xello::base::ExtractBits(raw, 0U, 24U);
  }
  constexpr void set_num_words(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 0U, 24U);
  }
  [[nodiscard]] constexpr Endian swap_mode() const noexcept {
    return static_cast<Endian>(xello::base::ExtractBits(raw, 30U, 2U));
  }
  constexpr void set_swap_mode(Endian value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 30U, 2U);
  }
};

// PA_SC_{SCREEN,WINDOW}_SCISSOR_{TL,BR} (0x200E, 0x200F, 0x2081, 0x2082)
struct PaScScissorCoord {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr std::uint32_t x() const noexcept {
    return xello::base::ExtractBits(raw, 0U, 15U);
  }
  constexpr void set_x(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 0U, 15U);
  }
  [[nodiscard]] constexpr std::uint32_t y() const noexcept {
    return xello::base::ExtractBits(raw, 16U, 15U);
  }
  constexpr void set_y(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 16U, 15U);
  }
  [[nodiscard]] constexpr bool window_offset_disable() const noexcept {
    return xello::base::ExtractBits(raw, 31U, 1U) != 0U;
  }
  constexpr void set_window_offset_disable(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 31U, 1U);
  }
};

// PA_SC_WINDOW_OFFSET (0x2080)
struct PaScWindowOffset {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr std::int32_t window_x_offset() const noexcept {
    return xello::base::SignExtend<15U>(xello::base::ExtractBits(raw, 0U, 15U));
  }
  constexpr void set_window_x_offset(std::int32_t value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 0U, 15U);
  }
  [[nodiscard]] constexpr std::int32_t window_y_offset() const noexcept {
    return xello::base::SignExtend<15U>(xello::base::ExtractBits(raw, 16U, 15U));
  }
  constexpr void set_window_y_offset(std::int32_t value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 16U, 15U);
  }
};

// PA_SC_VIZ_QUERY (0x2293)
struct PaScVizQuery {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr bool viz_query_ena() const noexcept {
    return xello::base::ExtractBits(raw, 0U, 1U) != 0U;
  }
  constexpr void set_viz_query_ena(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 0U, 1U);
  }
  [[nodiscard]] constexpr std::uint32_t viz_query_id() const noexcept {
    return xello::base::ExtractBits(raw, 1U, 6U);
  }
  constexpr void set_viz_query_id(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 1U, 6U);
  }
  [[nodiscard]] constexpr bool kill_pix_post_hi_z() const noexcept {
    return xello::base::ExtractBits(raw, 7U, 1U) != 0U;
  }
  constexpr void set_kill_pix_post_hi_z(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 7U, 1U);
  }
  [[nodiscard]] constexpr bool kill_pix_post_detail_z() const noexcept {
    return xello::base::ExtractBits(raw, 8U, 1U) != 0U;
  }
  constexpr void set_kill_pix_post_detail_z(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 8U, 1U);
  }
};

// PA_SU_VTX_CNTL (0x2302) — rasterizer vertex quantization & pixel-center convention.
struct PaSuVtxCntl {
  std::uint32_t raw = 0U;

  // 0 = D3D9 convention (pixel centers at integer coordinates, the host must shift geometry by
  // +0.5 px to land on Metal's half-integer pixel centers); 1 = OpenGL convention (centers at
  // +0.5, identical to Metal).
  [[nodiscard]] constexpr bool pix_center() const noexcept {
    return xello::base::ExtractBits(raw, 0U, 1U) != 0U;
  }
  constexpr void set_pix_center(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 0U, 1U);
  }
  [[nodiscard]] constexpr bool is_d3d_pixel_center() const noexcept { return !pix_center(); }
  // 0 = truncate, 1 = round, 2 = round to even, 3 = round to odd.
  [[nodiscard]] constexpr std::uint32_t round_mode() const noexcept {
    return xello::base::ExtractBits(raw, 1U, 2U);
  }
  constexpr void set_round_mode(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 1U, 2U);
  }
  // Sub-pixel quantization: 0 = 1/16, 1 = 1/8, 2 = 1/4, 3 = 1/2, 4 = 1 px, 5 = 1/256 ...
  [[nodiscard]] constexpr std::uint32_t quant_mode() const noexcept {
    return xello::base::ExtractBits(raw, 3U, 3U);
  }
  constexpr void set_quant_mode(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 3U, 3U);
  }
};

// PA_SU_POINT_SIZE (0x2280) — 12.4 fixed-point point-sprite *half* extents.
struct PaSuPointSize {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr std::uint32_t height() const noexcept {
    return xello::base::ExtractBits(raw, 0U, 16U);
  }
  constexpr void set_height(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 0U, 16U);
  }
  [[nodiscard]] constexpr std::uint32_t width() const noexcept {
    return xello::base::ExtractBits(raw, 16U, 16U);
  }
  constexpr void set_width(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 16U, 16U);
  }
  // Full sprite diameter in pixels (half-extent 12.4 fixed point * 2).
  [[nodiscard]] constexpr float width_px() const noexcept {
    return static_cast<float>(width()) * (2.0F / 16.0F);
  }
  [[nodiscard]] constexpr float height_px() const noexcept {
    return static_cast<float>(height()) * (2.0F / 16.0F);
  }
};

// PA_SU_POINT_MINMAX (0x2281) — 12.4 fixed-point point-sprite half-extent clamp range.
struct PaSuPointMinMax {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr std::uint32_t min_size() const noexcept {
    return xello::base::ExtractBits(raw, 0U, 16U);
  }
  constexpr void set_min_size(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 0U, 16U);
  }
  [[nodiscard]] constexpr std::uint32_t max_size() const noexcept {
    return xello::base::ExtractBits(raw, 16U, 16U);
  }
  constexpr void set_max_size(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 16U, 16U);
  }
  // Full sprite diameter clamp in pixels.
  [[nodiscard]] constexpr float min_size_px() const noexcept {
    return static_cast<float>(min_size()) * (2.0F / 16.0F);
  }
  [[nodiscard]] constexpr float max_size_px() const noexcept {
    return static_cast<float>(max_size()) * (2.0F / 16.0F);
  }
};

// PA_SU_SC_MODE_CNTL (0x2205)
struct PaSuScModeCntl {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr bool cull_front() const noexcept {
    return xello::base::ExtractBits(raw, 0U, 1U) != 0U;
  }
  constexpr void set_cull_front(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 0U, 1U);
  }
  [[nodiscard]] constexpr bool cull_back() const noexcept {
    return xello::base::ExtractBits(raw, 1U, 1U) != 0U;
  }
  constexpr void set_cull_back(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 1U, 1U);
  }
  [[nodiscard]] constexpr CullMode cull_mode() const noexcept {
    return static_cast<CullMode>(xello::base::ExtractBits(raw, 0U, 2U));
  }
  constexpr void set_cull_mode(CullMode mode) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(mode), 0U, 2U);
  }
  // 0 = CCW front face, 1 = CW front face.
  [[nodiscard]] constexpr bool face_cw() const noexcept {
    return xello::base::ExtractBits(raw, 2U, 1U) != 0U;
  }
  constexpr void set_face_cw(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 2U, 1U);
  }
  [[nodiscard]] constexpr std::uint32_t poly_mode() const noexcept {
    return xello::base::ExtractBits(raw, 3U, 2U);
  }
  constexpr void set_poly_mode(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 3U, 2U);
  }
  [[nodiscard]] constexpr FillMode polymode_front_ptype() const noexcept {
    return static_cast<FillMode>(xello::base::ExtractBits(raw, 5U, 3U));
  }
  constexpr void set_polymode_front_ptype(FillMode value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 5U, 3U);
  }
  [[nodiscard]] constexpr FillMode polymode_back_ptype() const noexcept {
    return static_cast<FillMode>(xello::base::ExtractBits(raw, 8U, 3U));
  }
  constexpr void set_polymode_back_ptype(FillMode value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 8U, 3U);
  }
  [[nodiscard]] constexpr bool poly_offset_front_enable() const noexcept {
    return xello::base::ExtractBits(raw, 11U, 1U) != 0U;
  }
  constexpr void set_poly_offset_front_enable(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 11U, 1U);
  }
  [[nodiscard]] constexpr bool poly_offset_back_enable() const noexcept {
    return xello::base::ExtractBits(raw, 12U, 1U) != 0U;
  }
  constexpr void set_poly_offset_back_enable(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 12U, 1U);
  }
  [[nodiscard]] constexpr bool msaa_enable() const noexcept {
    return xello::base::ExtractBits(raw, 15U, 1U) != 0U;
  }
  constexpr void set_msaa_enable(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 15U, 1U);
  }
  [[nodiscard]] constexpr bool vtx_window_offset_enable() const noexcept {
    return xello::base::ExtractBits(raw, 16U, 1U) != 0U;
  }
  constexpr void set_vtx_window_offset_enable(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 16U, 1U);
  }
  [[nodiscard]] constexpr bool provoking_vtx_last() const noexcept {
    return xello::base::ExtractBits(raw, 19U, 1U) != 0U;
  }
  constexpr void set_provoking_vtx_last(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 19U, 1U);
  }
  [[nodiscard]] constexpr bool multi_prim_ib_ena() const noexcept {
    return xello::base::ExtractBits(raw, 21U, 1U) != 0U;
  }
  constexpr void set_multi_prim_ib_ena(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 21U, 1U);
  }
};

// PA_CL_CLIP_CNTL (0x2204)
struct PaClClipCntl {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr std::uint32_t ucp_ena() const noexcept {
    return xello::base::ExtractBits(raw, 0U, 6U);
  }
  constexpr void set_ucp_ena(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 0U, 6U);
  }
  [[nodiscard]] constexpr std::uint32_t ps_ucp_mode() const noexcept {
    return xello::base::ExtractBits(raw, 14U, 2U);
  }
  constexpr void set_ps_ucp_mode(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 14U, 2U);
  }
  [[nodiscard]] constexpr bool clip_disable() const noexcept {
    return xello::base::ExtractBits(raw, 16U, 1U) != 0U;
  }
  constexpr void set_clip_disable(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 16U, 1U);
  }
  [[nodiscard]] constexpr bool ucp_cull_only_ena() const noexcept {
    return xello::base::ExtractBits(raw, 17U, 1U) != 0U;
  }
  constexpr void set_ucp_cull_only_ena(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 17U, 1U);
  }
  [[nodiscard]] constexpr bool boundary_edge_flag_ena() const noexcept {
    return xello::base::ExtractBits(raw, 18U, 1U) != 0U;
  }
  constexpr void set_boundary_edge_flag_ena(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 18U, 1U);
  }
  // 1 = Direct3D clip space (0 <= z <= w); 0 = OpenGL clip space (-w <= z <= w).
  [[nodiscard]] constexpr bool dx_clip_space_def() const noexcept {
    return xello::base::ExtractBits(raw, 19U, 1U) != 0U;
  }
  constexpr void set_dx_clip_space_def(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 19U, 1U);
  }
  [[nodiscard]] constexpr bool dis_clip_err_detect() const noexcept {
    return xello::base::ExtractBits(raw, 20U, 1U) != 0U;
  }
  constexpr void set_dis_clip_err_detect(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 20U, 1U);
  }
  [[nodiscard]] constexpr bool vtx_kill_or() const noexcept {
    return xello::base::ExtractBits(raw, 21U, 1U) != 0U;
  }
  constexpr void set_vtx_kill_or(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 21U, 1U);
  }
  [[nodiscard]] constexpr bool xy_nan_retain() const noexcept {
    return xello::base::ExtractBits(raw, 22U, 1U) != 0U;
  }
  constexpr void set_xy_nan_retain(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 22U, 1U);
  }
  [[nodiscard]] constexpr bool z_nan_retain() const noexcept {
    return xello::base::ExtractBits(raw, 23U, 1U) != 0U;
  }
  constexpr void set_z_nan_retain(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 23U, 1U);
  }
  [[nodiscard]] constexpr bool w_nan_retain() const noexcept {
    return xello::base::ExtractBits(raw, 24U, 1U) != 0U;
  }
  constexpr void set_w_nan_retain(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 24U, 1U);
  }
  // Xenos has no separate ZCLIP_NEAR/FAR_DISABLE or DX_LINEAR_ATTR_CLIP_ENA fields (bits 22..24
  // hold the NaN-retain controls instead of the later R6xx encoding); CLIP_DISABLE bypasses the
  // whole clipper, including near/far Z clipping. Map to MTLDepthClipModeClamp when false.
  [[nodiscard]] constexpr bool depth_clip_enable() const noexcept { return !clip_disable(); }
};

// PA_CL_VTE_CNTL (0x2206)
struct PaClVteCntl {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr bool vport_x_scale_ena() const noexcept {
    return xello::base::ExtractBits(raw, 0U, 1U) != 0U;
  }
  constexpr void set_vport_x_scale_ena(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 0U, 1U);
  }
  [[nodiscard]] constexpr bool vport_x_offset_ena() const noexcept {
    return xello::base::ExtractBits(raw, 1U, 1U) != 0U;
  }
  constexpr void set_vport_x_offset_ena(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 1U, 1U);
  }
  [[nodiscard]] constexpr bool vport_y_scale_ena() const noexcept {
    return xello::base::ExtractBits(raw, 2U, 1U) != 0U;
  }
  constexpr void set_vport_y_scale_ena(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 2U, 1U);
  }
  [[nodiscard]] constexpr bool vport_y_offset_ena() const noexcept {
    return xello::base::ExtractBits(raw, 3U, 1U) != 0U;
  }
  constexpr void set_vport_y_offset_ena(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 3U, 1U);
  }
  [[nodiscard]] constexpr bool vport_z_scale_ena() const noexcept {
    return xello::base::ExtractBits(raw, 4U, 1U) != 0U;
  }
  constexpr void set_vport_z_scale_ena(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 4U, 1U);
  }
  [[nodiscard]] constexpr bool vport_z_offset_ena() const noexcept {
    return xello::base::ExtractBits(raw, 5U, 1U) != 0U;
  }
  constexpr void set_vport_z_offset_ena(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 5U, 1U);
  }
  [[nodiscard]] constexpr bool vtx_xy_fmt() const noexcept {
    return xello::base::ExtractBits(raw, 8U, 1U) != 0U;
  }
  constexpr void set_vtx_xy_fmt(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 8U, 1U);
  }
  [[nodiscard]] constexpr bool vtx_z_fmt() const noexcept {
    return xello::base::ExtractBits(raw, 9U, 1U) != 0U;
  }
  constexpr void set_vtx_z_fmt(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 9U, 1U);
  }
  [[nodiscard]] constexpr bool vtx_w0_fmt() const noexcept {
    return xello::base::ExtractBits(raw, 10U, 1U) != 0U;
  }
  constexpr void set_vtx_w0_fmt(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 10U, 1U);
  }
};

// RB_MODECONTROL (0x2208)
struct RbModeControl {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr EdramMode edram_mode() const noexcept {
    return static_cast<EdramMode>(xello::base::ExtractBits(raw, 0U, 3U));
  }
  constexpr void set_edram_mode(EdramMode mode) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(mode), 0U, 3U);
  }
};

// RB_SURFACE_INFO (0x2000)
struct RbSurfaceInfo {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr std::uint32_t surface_pitch() const noexcept {
    return xello::base::ExtractBits(raw, 0U, 14U);
  }
  constexpr void set_surface_pitch(std::uint32_t pitch) noexcept {
    raw = xello::base::InsertBits(raw, pitch, 0U, 14U);
  }
  [[nodiscard]] constexpr MsaaSamples msaa_samples() const noexcept {
    return static_cast<MsaaSamples>(xello::base::ExtractBits(raw, 16U, 2U));
  }
  constexpr void set_msaa_samples(MsaaSamples samples) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(samples), 16U, 2U);
  }
  [[nodiscard]] constexpr std::uint32_t hiz_pitch() const noexcept {
    return xello::base::ExtractBits(raw, 18U, 14U);
  }
  constexpr void set_hiz_pitch(std::uint32_t pitch) noexcept {
    raw = xello::base::InsertBits(raw, pitch, 18U, 14U);
  }
};

// RB_COLOR_INFO / RB_COLOR1_INFO / RB_COLOR2_INFO / RB_COLOR3_INFO (0x2001, 0x2003..0x2005)
struct RbColorInfo {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr std::uint32_t color_base() const noexcept {
    return xello::base::ExtractBits(raw, 0U, 12U);
  }
  constexpr void set_color_base(std::uint32_t tile_base) noexcept {
    raw = xello::base::InsertBits(raw, tile_base, 0U, 12U);
  }
  [[nodiscard]] constexpr ColorRenderTargetFormat color_format() const noexcept {
    return static_cast<ColorRenderTargetFormat>(xello::base::ExtractBits(raw, 16U, 4U));
  }
  constexpr void set_color_format(ColorRenderTargetFormat format) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(format), 16U, 4U);
  }
  [[nodiscard]] constexpr std::int32_t color_exp_bias() const noexcept {
    return xello::base::SignExtend<6U>(xello::base::ExtractBits(raw, 20U, 6U));
  }
  constexpr void set_color_exp_bias(std::int32_t bias) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(bias), 20U, 6U);
  }
};

// RB_DEPTH_INFO (0x2002)
struct RbDepthInfo {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr std::uint32_t depth_base() const noexcept {
    return xello::base::ExtractBits(raw, 0U, 12U);
  }
  constexpr void set_depth_base(std::uint32_t tile_base) noexcept {
    raw = xello::base::InsertBits(raw, tile_base, 0U, 12U);
  }
  [[nodiscard]] constexpr DepthRenderTargetFormat depth_format() const noexcept {
    return static_cast<DepthRenderTargetFormat>(xello::base::ExtractBits(raw, 16U, 1U));
  }
  constexpr void set_depth_format(DepthRenderTargetFormat format) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(format), 16U, 1U);
  }
};

// RB_DEPTHCONTROL (0x2200)
struct RbDepthControl {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr bool stencil_enable() const noexcept {
    return xello::base::ExtractBits(raw, 0U, 1U) != 0U;
  }
  constexpr void set_stencil_enable(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 0U, 1U);
  }
  [[nodiscard]] constexpr bool z_enable() const noexcept {
    return xello::base::ExtractBits(raw, 1U, 1U) != 0U;
  }
  constexpr void set_z_enable(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 1U, 1U);
  }
  [[nodiscard]] constexpr bool z_write_enable() const noexcept {
    return xello::base::ExtractBits(raw, 2U, 1U) != 0U;
  }
  constexpr void set_z_write_enable(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 2U, 1U);
  }
  [[nodiscard]] constexpr bool early_z_enable() const noexcept {
    return xello::base::ExtractBits(raw, 3U, 1U) != 0U;
  }
  constexpr void set_early_z_enable(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 3U, 1U);
  }
  [[nodiscard]] constexpr CompareFunction z_func() const noexcept {
    return static_cast<CompareFunction>(xello::base::ExtractBits(raw, 4U, 3U));
  }
  constexpr void set_z_func(CompareFunction func) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(func), 4U, 3U);
  }
  [[nodiscard]] constexpr bool backface_enable() const noexcept {
    return xello::base::ExtractBits(raw, 7U, 1U) != 0U;
  }
  constexpr void set_backface_enable(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 7U, 1U);
  }
  [[nodiscard]] constexpr CompareFunction stencil_func() const noexcept {
    return static_cast<CompareFunction>(xello::base::ExtractBits(raw, 8U, 3U));
  }
  constexpr void set_stencil_func(CompareFunction func) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(func), 8U, 3U);
  }
  [[nodiscard]] constexpr StencilOp stencil_fail() const noexcept {
    return static_cast<StencilOp>(xello::base::ExtractBits(raw, 11U, 3U));
  }
  constexpr void set_stencil_fail(StencilOp op) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(op), 11U, 3U);
  }
  [[nodiscard]] constexpr StencilOp stencil_zpass() const noexcept {
    return static_cast<StencilOp>(xello::base::ExtractBits(raw, 14U, 3U));
  }
  constexpr void set_stencil_zpass(StencilOp op) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(op), 14U, 3U);
  }
  [[nodiscard]] constexpr StencilOp stencil_zfail() const noexcept {
    return static_cast<StencilOp>(xello::base::ExtractBits(raw, 17U, 3U));
  }
  constexpr void set_stencil_zfail(StencilOp op) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(op), 17U, 3U);
  }
  [[nodiscard]] constexpr CompareFunction stencil_func_bf() const noexcept {
    return static_cast<CompareFunction>(xello::base::ExtractBits(raw, 20U, 3U));
  }
  constexpr void set_stencil_func_bf(CompareFunction func) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(func), 20U, 3U);
  }
  [[nodiscard]] constexpr StencilOp stencil_fail_bf() const noexcept {
    return static_cast<StencilOp>(xello::base::ExtractBits(raw, 23U, 3U));
  }
  constexpr void set_stencil_fail_bf(StencilOp op) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(op), 23U, 3U);
  }
  [[nodiscard]] constexpr StencilOp stencil_zpass_bf() const noexcept {
    return static_cast<StencilOp>(xello::base::ExtractBits(raw, 26U, 3U));
  }
  constexpr void set_stencil_zpass_bf(StencilOp op) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(op), 26U, 3U);
  }
  [[nodiscard]] constexpr StencilOp stencil_zfail_bf() const noexcept {
    return static_cast<StencilOp>(xello::base::ExtractBits(raw, 29U, 3U));
  }
  constexpr void set_stencil_zfail_bf(StencilOp op) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(op), 29U, 3U);
  }
};

// RB_STENCILREFMASK (0x210D) / RB_STENCILREFMASK_BF (0x210A)
struct RbStencilRefMask {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr std::uint8_t stencil_ref() const noexcept {
    return static_cast<std::uint8_t>(xello::base::ExtractBits(raw, 0U, 8U));
  }
  constexpr void set_stencil_ref(std::uint8_t value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 0U, 8U);
  }
  [[nodiscard]] constexpr std::uint8_t stencil_mask() const noexcept {
    return static_cast<std::uint8_t>(xello::base::ExtractBits(raw, 8U, 8U));
  }
  constexpr void set_stencil_mask(std::uint8_t value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 8U, 8U);
  }
  [[nodiscard]] constexpr std::uint8_t stencil_write_mask() const noexcept {
    return static_cast<std::uint8_t>(xello::base::ExtractBits(raw, 16U, 8U));
  }
  constexpr void set_stencil_write_mask(std::uint8_t value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 16U, 8U);
  }
};

// RB_BLENDCONTROL0..3 (0x2201, 0x220B..0x220D)
struct RbBlendControl {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr BlendFactor color_src_blend() const noexcept {
    return static_cast<BlendFactor>(xello::base::ExtractBits(raw, 0U, 5U));
  }
  constexpr void set_color_src_blend(BlendFactor value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 0U, 5U);
  }
  [[nodiscard]] constexpr BlendOp color_comb_fcn() const noexcept {
    return static_cast<BlendOp>(xello::base::ExtractBits(raw, 5U, 3U));
  }
  constexpr void set_color_comb_fcn(BlendOp value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 5U, 3U);
  }
  [[nodiscard]] constexpr BlendFactor color_dest_blend() const noexcept {
    return static_cast<BlendFactor>(xello::base::ExtractBits(raw, 8U, 5U));
  }
  constexpr void set_color_dest_blend(BlendFactor value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 8U, 5U);
  }
  [[nodiscard]] constexpr BlendFactor alpha_src_blend() const noexcept {
    return static_cast<BlendFactor>(xello::base::ExtractBits(raw, 16U, 5U));
  }
  constexpr void set_alpha_src_blend(BlendFactor value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 16U, 5U);
  }
  [[nodiscard]] constexpr BlendOp alpha_comb_fcn() const noexcept {
    return static_cast<BlendOp>(xello::base::ExtractBits(raw, 21U, 3U));
  }
  constexpr void set_alpha_comb_fcn(BlendOp value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 21U, 3U);
  }
  [[nodiscard]] constexpr BlendFactor alpha_dest_blend() const noexcept {
    return static_cast<BlendFactor>(xello::base::ExtractBits(raw, 24U, 5U));
  }
  constexpr void set_alpha_dest_blend(BlendFactor value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 24U, 5U);
  }
  [[nodiscard]] constexpr bool IsBlendEnabled() const noexcept {
    return color_comb_fcn() != BlendOp::kAdd || color_src_blend() != BlendFactor::kOne ||
           color_dest_blend() != BlendFactor::kZero || alpha_comb_fcn() != BlendOp::kAdd ||
           alpha_src_blend() != BlendFactor::kOne || alpha_dest_blend() != BlendFactor::kZero;
  }
  [[nodiscard]] constexpr bool UsesDualSourceBlend() const noexcept {
    return IsBlendEnabled() && (IsDualSourceBlendFactor(color_src_blend()) ||
                                IsDualSourceBlendFactor(color_dest_blend()) ||
                                IsDualSourceBlendFactor(alpha_src_blend()) ||
                                IsDualSourceBlendFactor(alpha_dest_blend()));
  }
};

// RB_COLORCONTROL (0x2202)
struct RbColorControl {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr CompareFunction alpha_func() const noexcept {
    return static_cast<CompareFunction>(xello::base::ExtractBits(raw, 0U, 3U));
  }
  constexpr void set_alpha_func(CompareFunction func) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(func), 0U, 3U);
  }
  [[nodiscard]] constexpr bool alpha_test_enable() const noexcept {
    return xello::base::ExtractBits(raw, 3U, 1U) != 0U;
  }
  constexpr void set_alpha_test_enable(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 3U, 1U);
  }
  [[nodiscard]] constexpr bool alpha_to_mask_enable() const noexcept {
    return xello::base::ExtractBits(raw, 4U, 1U) != 0U;
  }
  constexpr void set_alpha_to_mask_enable(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 4U, 1U);
  }
  [[nodiscard]] constexpr std::uint32_t rop_code() const noexcept {
    return xello::base::ExtractBits(raw, 16U, 4U);
  }
  constexpr void set_rop_code(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 16U, 4U);
  }
  [[nodiscard]] constexpr std::uint32_t dither_mode() const noexcept {
    return xello::base::ExtractBits(raw, 20U, 2U);
  }
  constexpr void set_dither_mode(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 20U, 2U);
  }
  [[nodiscard]] constexpr std::uint32_t dither_type() const noexcept {
    return xello::base::ExtractBits(raw, 22U, 2U);
  }
  constexpr void set_dither_type(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 22U, 2U);
  }
};

// RB_COLOR_MASK (0x2104)
struct RbColorMask {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr std::uint8_t write_mask(std::uint32_t rt_index) const noexcept {
    if (rt_index >= 4U) {
      return 0U;
    }
    return static_cast<std::uint8_t>(xello::base::ExtractBits(raw, rt_index * 4U, 4U));
  }
  constexpr void set_write_mask(std::uint32_t rt_index, std::uint8_t mask) noexcept {
    if (rt_index < 4U) {
      raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(mask), rt_index * 4U, 4U);
    }
  }
};

// RB_COPY_CONTROL (0x2318)
struct RbCopyControl {
  std::uint32_t raw = 0U;

  // 0..3 = Color RT0..RT3, 4 = Depth/Stencil.
  [[nodiscard]] constexpr std::uint32_t copy_src_select() const noexcept {
    return xello::base::ExtractBits(raw, 0U, 3U);
  }
  constexpr void set_copy_src_select(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 0U, 3U);
  }
  [[nodiscard]] constexpr CopySampleSelect copy_sample_select() const noexcept {
    return static_cast<CopySampleSelect>(xello::base::ExtractBits(raw, 4U, 3U));
  }
  constexpr void set_copy_sample_select(CopySampleSelect value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 4U, 3U);
  }
  [[nodiscard]] constexpr bool color_clear_enable() const noexcept {
    return xello::base::ExtractBits(raw, 8U, 1U) != 0U;
  }
  constexpr void set_color_clear_enable(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 8U, 1U);
  }
  [[nodiscard]] constexpr bool depth_clear_enable() const noexcept {
    return xello::base::ExtractBits(raw, 9U, 1U) != 0U;
  }
  constexpr void set_depth_clear_enable(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 9U, 1U);
  }
  [[nodiscard]] constexpr std::uint32_t clear_mask() const noexcept {
    return xello::base::ExtractBits(raw, 16U, 4U);
  }
  constexpr void set_clear_mask(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 16U, 4U);
  }
  [[nodiscard]] constexpr CopyCommand copy_command() const noexcept {
    return static_cast<CopyCommand>(xello::base::ExtractBits(raw, 20U, 2U));
  }
  constexpr void set_copy_command(CopyCommand value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 20U, 2U);
  }
};

// RB_COPY_DEST_PITCH (0x231A)
struct RbCopyDestPitch {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr std::uint32_t copy_dest_pitch() const noexcept {
    return xello::base::ExtractBits(raw, 0U, 14U);
  }
  constexpr void set_copy_dest_pitch(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 0U, 14U);
  }
  [[nodiscard]] constexpr std::uint32_t copy_dest_height() const noexcept {
    return xello::base::ExtractBits(raw, 16U, 14U);
  }
  constexpr void set_copy_dest_height(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 16U, 14U);
  }
};

// RB_COPY_DEST_INFO (0x231B)
struct RbCopyDestInfo {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr Endian copy_dest_endian() const noexcept {
    return static_cast<Endian>(xello::base::ExtractBits(raw, 0U, 2U));
  }
  constexpr void set_copy_dest_endian(Endian value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 0U, 2U);
  }
  [[nodiscard]] constexpr bool copy_dest_array() const noexcept {
    return xello::base::ExtractBits(raw, 3U, 1U) != 0U;
  }
  constexpr void set_copy_dest_array(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 3U, 1U);
  }
  [[nodiscard]] constexpr std::uint32_t copy_dest_slice() const noexcept {
    return xello::base::ExtractBits(raw, 4U, 3U);
  }
  constexpr void set_copy_dest_slice(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 4U, 3U);
  }
  [[nodiscard]] constexpr ColorFormat copy_dest_format() const noexcept {
    return static_cast<ColorFormat>(xello::base::ExtractBits(raw, 7U, 6U));
  }
  constexpr void set_copy_dest_format(ColorFormat value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 7U, 6U);
  }
  [[nodiscard]] constexpr std::uint32_t copy_dest_number() const noexcept {
    return xello::base::ExtractBits(raw, 13U, 3U);
  }
  constexpr void set_copy_dest_number(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 13U, 3U);
  }
  [[nodiscard]] constexpr std::int32_t copy_dest_exp_bias() const noexcept {
    return xello::base::SignExtend<6U>(xello::base::ExtractBits(raw, 16U, 6U));
  }
  constexpr void set_copy_dest_exp_bias(std::int32_t value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 16U, 6U);
  }
  [[nodiscard]] constexpr bool copy_dest_swap() const noexcept {
    return xello::base::ExtractBits(raw, 24U, 1U) != 0U;
  }
  constexpr void set_copy_dest_swap(bool value) noexcept {
    raw = xello::base::InsertBits(raw, value ? 1U : 0U, 24U, 1U);
  }
};

// RB_DEPTHCLEARVALUE (0x231D)
struct RbDepthClearValue {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr std::uint8_t stencil_clear() const noexcept {
    return static_cast<std::uint8_t>(xello::base::ExtractBits(raw, 0U, 8U));
  }
  constexpr void set_stencil_clear(std::uint8_t value) noexcept {
    raw = xello::base::InsertBits(raw, static_cast<std::uint32_t>(value), 0U, 8U);
  }
  [[nodiscard]] constexpr std::uint32_t depth_clear() const noexcept {
    return xello::base::ExtractBits(raw, 8U, 24U);
  }
  constexpr void set_depth_clear(std::uint32_t value) noexcept {
    raw = xello::base::InsertBits(raw, value, 8U, 24U);
  }
};

// SQ_CF_LOOP entry (0x4908..0x4927)
struct LoopConstant {
  std::uint32_t raw = 0U;

  [[nodiscard]] constexpr std::uint32_t count() const noexcept {
    return xello::base::ExtractBits(raw, 0U, 8U);
  }
  [[nodiscard]] constexpr std::uint32_t start() const noexcept {
    return xello::base::ExtractBits(raw, 8U, 8U);
  }
  [[nodiscard]] constexpr std::int32_t step() const noexcept {
    return xello::base::SignExtend<8U>(xello::base::ExtractBits(raw, 16U, 8U));
  }
};

// Vertex fetch constant (2 dwords, 96 slots in 0x4800..0x48BF).
struct VertexFetchConstant {
  std::array<std::uint32_t, vertex_fetch_const_words> words{};

  [[nodiscard]] constexpr std::uint32_t type() const noexcept {
    return xello::base::ExtractBits(words[0], 0U, 2U);
  }
  [[nodiscard]] constexpr std::uint32_t address() const noexcept { return words[0] & ~0x3U; }
  [[nodiscard]] constexpr Endian endian() const noexcept {
    return static_cast<Endian>(xello::base::ExtractBits(words[1], 0U, 2U));
  }
  [[nodiscard]] constexpr std::uint32_t size_dwords() const noexcept {
    return xello::base::ExtractBits(words[1], 2U, 24U);
  }
  [[nodiscard]] constexpr std::uint32_t request_size() const noexcept {
    return xello::base::ExtractBits(words[1], 26U, 2U);
  }
  [[nodiscard]] constexpr std::uint32_t clamp_mode() const noexcept {
    return xello::base::ExtractBits(words[1], 28U, 2U);
  }

  [[nodiscard]] constexpr bool operator==(const VertexFetchConstant&) const noexcept = default;
};

// Per-channel sign / gamma encoding in SQ_TEX_0 (TextureFetchConstant::words[0] bits [9:2]).
enum class TextureSign : std::uint8_t {
  kUnsigned = 0U,
  kSigned = 1U,
  kUnsignedBiased = 2U,
  kGamma = 3U,
};

// Packs a 12-bit Xenos SQ_TEX swizzle word (3 bits per RGBA lane) into SQ_TEX_3 bits [12:1].
[[nodiscard]] constexpr std::uint32_t PackTextureFetchSwizzle(std::uint32_t swiz12) noexcept {
  return (swiz12 & 0xFFFU) << 1U;
}

// Texture fetch constant (6 dwords, 32 slots in 0x4800..0x48BF; ATI Xenos R500 / SQ_TEX_0..5).
struct TextureFetchConstant {
  std::array<std::uint32_t, texture_fetch_const_words> words{};

  // SQ_TEX_0 (words[0])
  [[nodiscard]] constexpr std::uint32_t type() const noexcept {
    return xello::base::ExtractBits(words[0], 0U, 2U);
  }
  [[nodiscard]] constexpr TextureSign sign_x() const noexcept {
    return static_cast<TextureSign>(xello::base::ExtractBits(words[0], 2U, 2U));
  }
  [[nodiscard]] constexpr TextureSign sign_y() const noexcept {
    return static_cast<TextureSign>(xello::base::ExtractBits(words[0], 4U, 2U));
  }
  [[nodiscard]] constexpr TextureSign sign_z() const noexcept {
    return static_cast<TextureSign>(xello::base::ExtractBits(words[0], 6U, 2U));
  }
  [[nodiscard]] constexpr TextureSign sign_w() const noexcept {
    return static_cast<TextureSign>(xello::base::ExtractBits(words[0], 8U, 2U));
  }
  [[nodiscard]] constexpr std::uint32_t clamp_x() const noexcept {
    return xello::base::ExtractBits(words[0], 10U, 3U);
  }
  [[nodiscard]] constexpr std::uint32_t clamp_y() const noexcept {
    return xello::base::ExtractBits(words[0], 13U, 3U);
  }
  [[nodiscard]] constexpr std::uint32_t clamp_z() const noexcept {
    return xello::base::ExtractBits(words[0], 16U, 3U);
  }
  [[nodiscard]] constexpr std::uint32_t pitch_tiles() const noexcept {
    return xello::base::ExtractBits(words[0], 22U, 9U);
  }
  [[nodiscard]] constexpr bool tiled() const noexcept {
    return xello::base::ExtractBits(words[0], 31U, 1U) != 0U;
  }

  // SQ_TEX_1 (words[1])
  [[nodiscard]] constexpr TextureFormat format() const noexcept {
    return static_cast<TextureFormat>(xello::base::ExtractBits(words[1], 0U, 6U));
  }
  [[nodiscard]] constexpr Endian endian() const noexcept {
    return static_cast<Endian>(xello::base::ExtractBits(words[1], 6U, 2U));
  }
  [[nodiscard]] constexpr std::uint32_t request_size() const noexcept {
    return xello::base::ExtractBits(words[1], 8U, 2U);
  }
  [[nodiscard]] constexpr bool stacked() const noexcept {
    return xello::base::ExtractBits(words[1], 10U, 1U) != 0U;
  }
  [[nodiscard]] constexpr std::uint32_t clamp_policy() const noexcept {
    return xello::base::ExtractBits(words[1], 11U, 1U);
  }
  [[nodiscard]] constexpr std::uint32_t base_address() const noexcept {
    return xello::base::ExtractBits(words[1], 12U, 20U) << 12U;
  }

  // SQ_TEX_2 (words[2]): union of 1D, 2D, 2D stacked array (size_stack), and 3D dimensions.
  [[nodiscard]] constexpr std::uint32_t width_1d() const noexcept {
    return xello::base::ExtractBits(words[2], 0U, 24U) + 1U;
  }
  [[nodiscard]] constexpr std::uint32_t width_2d() const noexcept {
    return xello::base::ExtractBits(words[2], 0U, 13U) + 1U;
  }
  [[nodiscard]] constexpr std::uint32_t height_2d() const noexcept {
    return xello::base::ExtractBits(words[2], 13U, 13U) + 1U;
  }
  [[nodiscard]] constexpr std::uint32_t width_stack() const noexcept {
    return xello::base::ExtractBits(words[2], 0U, 13U) + 1U;
  }
  [[nodiscard]] constexpr std::uint32_t height_stack() const noexcept {
    return xello::base::ExtractBits(words[2], 13U, 13U) + 1U;
  }
  [[nodiscard]] constexpr std::uint32_t depth_stack() const noexcept {
    return xello::base::ExtractBits(words[2], 26U, 6U) + 1U;
  }
  [[nodiscard]] constexpr std::uint32_t width_3d() const noexcept {
    return xello::base::ExtractBits(words[2], 0U, 11U) + 1U;
  }
  [[nodiscard]] constexpr std::uint32_t height_3d() const noexcept {
    return xello::base::ExtractBits(words[2], 11U, 11U) + 1U;
  }
  [[nodiscard]] constexpr std::uint32_t depth_3d() const noexcept {
    return xello::base::ExtractBits(words[2], 22U, 10U) + 1U;
  }

  // SQ_TEX_3 (words[3])
  [[nodiscard]] constexpr std::uint32_t num_format() const noexcept {
    return xello::base::ExtractBits(words[3], 0U, 1U);
  }
  [[nodiscard]] constexpr std::uint32_t swizzle() const noexcept {
    return xello::base::ExtractBits(words[3], 1U, 12U);
  }
  [[nodiscard]] constexpr std::int32_t exp_adjust() const noexcept {
    return xello::base::SignExtend<6U>(xello::base::ExtractBits(words[3], 13U, 6U));
  }
  [[nodiscard]] constexpr std::uint32_t mag_filter() const noexcept {
    return xello::base::ExtractBits(words[3], 19U, 2U);
  }
  [[nodiscard]] constexpr std::uint32_t min_filter() const noexcept {
    return xello::base::ExtractBits(words[3], 21U, 2U);
  }
  [[nodiscard]] constexpr std::uint32_t mip_filter() const noexcept {
    return xello::base::ExtractBits(words[3], 23U, 2U);
  }
  [[nodiscard]] constexpr std::uint32_t aniso_filter() const noexcept {
    return xello::base::ExtractBits(words[3], 25U, 3U);
  }

  // SQ_TEX_4 (words[4])
  [[nodiscard]] constexpr std::uint32_t vol_mag_filter() const noexcept {
    return xello::base::ExtractBits(words[4], 0U, 1U);
  }
  [[nodiscard]] constexpr std::uint32_t vol_min_filter() const noexcept {
    return xello::base::ExtractBits(words[4], 1U, 1U);
  }
  [[nodiscard]] constexpr std::uint32_t mip_min_level() const noexcept {
    return xello::base::ExtractBits(words[4], 2U, 4U);
  }
  [[nodiscard]] constexpr std::uint32_t mip_max_level() const noexcept {
    return xello::base::ExtractBits(words[4], 6U, 4U);
  }
  [[nodiscard]] constexpr bool mag_aniso_walk() const noexcept {
    return xello::base::ExtractBits(words[4], 10U, 1U) != 0U;
  }
  [[nodiscard]] constexpr bool min_aniso_walk() const noexcept {
    return xello::base::ExtractBits(words[4], 11U, 1U) != 0U;
  }
  [[nodiscard]] constexpr std::int32_t lod_bias_raw() const noexcept {
    return xello::base::SignExtend<10U>(xello::base::ExtractBits(words[4], 12U, 10U));
  }
  [[nodiscard]] constexpr float lod_bias() const noexcept {
    return static_cast<float>(lod_bias_raw()) / 32.0F;
  }
  [[nodiscard]] constexpr std::int32_t grad_exp_adjust_h() const noexcept {
    return xello::base::SignExtend<5U>(xello::base::ExtractBits(words[4], 22U, 5U));
  }
  [[nodiscard]] constexpr std::int32_t grad_exp_adjust_v() const noexcept {
    return xello::base::SignExtend<5U>(xello::base::ExtractBits(words[4], 27U, 5U));
  }

  // SQ_TEX_5 (words[5])
  [[nodiscard]] constexpr std::uint32_t border_color() const noexcept {
    return xello::base::ExtractBits(words[5], 0U, 2U);
  }
  [[nodiscard]] constexpr bool force_bcw_max() const noexcept {
    return xello::base::ExtractBits(words[5], 2U, 1U) != 0U;
  }
  [[nodiscard]] constexpr std::uint32_t tri_clamp() const noexcept {
    return xello::base::ExtractBits(words[5], 3U, 2U);
  }
  [[nodiscard]] constexpr std::uint32_t aniso_bias() const noexcept {
    return xello::base::ExtractBits(words[5], 5U, 4U);
  }
  [[nodiscard]] constexpr TextureDimension dimension() const noexcept {
    return static_cast<TextureDimension>(xello::base::ExtractBits(words[5], 9U, 2U));
  }
  [[nodiscard]] constexpr bool packed_mips() const noexcept {
    return xello::base::ExtractBits(words[5], 11U, 1U) != 0U;
  }
  [[nodiscard]] constexpr std::uint32_t mip_address() const noexcept {
    return xello::base::ExtractBits(words[5], 12U, 20U) << 12U;
  }

  // Convenience helpers for channel sign / gamma classification.
  [[nodiscard]] constexpr bool has_gamma_sign() const noexcept {
    return sign_x() == TextureSign::kGamma || sign_y() == TextureSign::kGamma ||
           sign_z() == TextureSign::kGamma;
  }
  [[nodiscard]] constexpr bool has_signed_channel() const noexcept {
    return sign_x() == TextureSign::kSigned || sign_y() == TextureSign::kSigned ||
           sign_z() == TextureSign::kSigned || sign_w() == TextureSign::kSigned;
  }

  [[nodiscard]] constexpr bool operator==(const TextureFetchConstant&) const noexcept = default;
};

[[nodiscard]] std::string_view RegisterName(std::uint32_t reg_index) noexcept;
[[nodiscard]] RegisterDirtyFlag ClassifyRegisterDirtyFlag(std::uint32_t reg_index) noexcept;

// Complete Xenos R500 GPU RegisterFile covering [0x0000..0x4FFF] with typed accessors,
// subsystem + per-register dirty tracking, and register write hooks.
class RegisterFile {
 public:
  using WriteHook = std::function<void(std::uint32_t reg_index, std::uint32_t old_value,
                                       std::uint32_t new_value)>;

  RegisterFile();
  RegisterFile(const RegisterFile&) = delete;
  RegisterFile& operator=(const RegisterFile&) = delete;
  RegisterFile(RegisterFile&&) = delete;
  RegisterFile& operator=(RegisterFile&&) = delete;

  void Reset() noexcept;

  // Raw 32-bit dword read/write across [0x0000..0x4FFF].
  [[nodiscard]] std::uint32_t Read(std::uint32_t reg_index) const noexcept;
  [[nodiscard]] std::uint32_t Read(Register reg) const noexcept { return Read(RegIndex(reg)); }
  [[nodiscard]] float ReadFloat(std::uint32_t reg_index) const noexcept {
    return std::bit_cast<float>(Read(reg_index));
  }
  [[nodiscard]] float ReadFloat(Register reg) const noexcept { return ReadFloat(RegIndex(reg)); }

  void Write(std::uint32_t reg_index, std::uint32_t value);
  void Write(Register reg, std::uint32_t value) { Write(RegIndex(reg), value); }
  void WriteFloat(std::uint32_t reg_index, float value) {
    Write(reg_index, std::bit_cast<std::uint32_t>(value));
  }
  void WriteFloat(Register reg, float value) { WriteFloat(RegIndex(reg), value); }

  void WriteRange(std::uint32_t base_index, std::span<const std::uint32_t> values,
                  bool single_register = false);

  template <std::size_t N>
  struct RegisterSnapshot {
    std::array<std::uint32_t, N> words{};

    [[nodiscard]] constexpr const std::uint32_t* data() const noexcept { return words.data(); }
    [[nodiscard]] constexpr std::size_t size() const noexcept { return N; }
    [[nodiscard]] constexpr std::size_t size_bytes() const noexcept {
      return N * sizeof(std::uint32_t);
    }
    [[nodiscard]] constexpr std::uint32_t operator[](std::size_t i) const noexcept {
      return words[i];
    }
    [[nodiscard]] constexpr auto begin() const noexcept { return words.begin(); }
    [[nodiscard]] constexpr auto end() const noexcept { return words.end(); }
  };

  // 512 x float4 ALU constants (0..255 VS at 0x4000..0x43FF, 256..511 PS at 0x4400..0x47FF).
  [[nodiscard]] Float4 GetFloat4Constant(std::uint32_t index) const noexcept;
  void SetFloat4Constant(std::uint32_t index, const Float4& value);
  [[nodiscard]] Float4 GetVsFloat4Constant(std::uint32_t index) const noexcept {
    return (index < vs_float4_const_count) ? GetFloat4Constant(index) : Float4{};
  }
  [[nodiscard]] Float4 GetPsFloat4Constant(std::uint32_t index) const noexcept {
    return (index < ps_float4_const_count) ? GetFloat4Constant(vs_float4_const_count + index)
                                           : Float4{};
  }
  [[nodiscard]] RegisterSnapshot<alu_const_dword_count> AluConstantsRaw() const noexcept {
    return SnapshotRange<alu_const_dword_count>(alu_const_base);
  }
  [[nodiscard]] RegisterSnapshot<vs_float4_const_count * 4U> VsConstantsRaw() const noexcept {
    return SnapshotRange<vs_float4_const_count * 4U>(vs_const_base);
  }
  [[nodiscard]] RegisterSnapshot<ps_float4_const_count * 4U> PsConstantsRaw() const noexcept {
    return SnapshotRange<ps_float4_const_count * 4U>(ps_const_base);
  }

  // 8 x uint32_t boolean constant words = 256 booleans (0x4900..0x4907).
  [[nodiscard]] std::uint32_t GetBoolWord(std::uint32_t word_index) const noexcept;
  void SetBoolWord(std::uint32_t word_index, std::uint32_t value);
  [[nodiscard]] bool GetBoolConstant(std::uint32_t bit_index) const noexcept;
  void SetBoolConstant(std::uint32_t bit_index, bool value);
  [[nodiscard]] RegisterSnapshot<bool_const_word_count> BoolWordsRaw() const noexcept {
    return SnapshotRange<bool_const_word_count>(bool_const_base);
  }

  // 32 loop constants (0x4908..0x4927).
  [[nodiscard]] LoopConstant GetLoopConstant(std::uint32_t index) const noexcept;
  void SetLoopConstant(std::uint32_t index, std::uint32_t value);
  [[nodiscard]] RegisterSnapshot<loop_const_count> LoopConstantsRaw() const noexcept {
    return SnapshotRange<loop_const_count>(loop_const_base);
  }

  // 32 texture fetch constants (6 dwords each) & 96 vertex fetch constants (2 dwords each)
  // aliasing 0x4800..0x48BF.
  [[nodiscard]] TextureFetchConstant GetTextureFetchConstant(std::uint32_t slot) const noexcept;
  void SetTextureFetchConstant(std::uint32_t slot, const TextureFetchConstant& constant);
  [[nodiscard]] VertexFetchConstant GetVertexFetchConstant(std::uint32_t slot) const noexcept;
  void SetVertexFetchConstant(std::uint32_t slot, const VertexFetchConstant& constant);
  [[nodiscard]] RegisterSnapshot<fetch_const_dword_count> FetchConstantsRaw() const noexcept {
    return SnapshotRange<fetch_const_dword_count>(fetch_const_base);
  }

  // Typed hardware register accessors.
  [[nodiscard]] SqProgramCntl sq_program_cntl() const noexcept {
    return SqProgramCntl{.raw = Read(Register::kSqProgramCntl)};
  }
  [[nodiscard]] SqContextMisc sq_context_misc() const noexcept {
    return SqContextMisc{.raw = Read(Register::kSqContextMisc)};
  }
  [[nodiscard]] SqInterpolatorCntl sq_interpolator_cntl() const noexcept {
    return SqInterpolatorCntl{.raw = Read(Register::kSqInterpolatorCntl)};
  }
  [[nodiscard]] std::uint32_t vgt_event_initiator() const noexcept {
    return Read(Register::kVgtEventInitiator);
  }
  [[nodiscard]] std::uint32_t vgt_dma_base() const noexcept { return Read(Register::kVgtDmaBase); }
  [[nodiscard]] VgtDmaSize vgt_dma_size() const noexcept {
    return VgtDmaSize{.raw = Read(Register::kVgtDmaSize)};
  }
  [[nodiscard]] VgtDrawInitiator vgt_draw_initiator() const noexcept {
    return VgtDrawInitiator{.raw = Read(Register::kVgtDrawInitiator)};
  }
  [[nodiscard]] std::int32_t vgt_indx_offset() const noexcept {
    return static_cast<std::int32_t>(Read(Register::kVgtIndxOffset));
  }
  [[nodiscard]] std::uint32_t vgt_max_vtx_indx() const noexcept {
    return Read(Register::kVgtMaxVtxIndx);
  }
  [[nodiscard]] std::uint32_t vgt_min_vtx_indx() const noexcept {
    return Read(Register::kVgtMinVtxIndx);
  }
  [[nodiscard]] ViewportState GetViewport() const noexcept;
  // 6 x float4 user clip planes PA_CL_UCP_{0..5}_{X,Y,Z,W} (0x2140..0x2157).
  [[nodiscard]] Float4 GetUserClipPlane(std::uint32_t index) const noexcept;
  void SetUserClipPlane(std::uint32_t index, const Float4& plane);
  [[nodiscard]] std::array<Float4, user_clip_plane_count> GetUserClipPlanes() const noexcept;
  [[nodiscard]] PaScWindowOffset pa_sc_window_offset() const noexcept {
    return PaScWindowOffset{.raw = Read(Register::kPaScWindowOffset)};
  }
  [[nodiscard]] PaScScissorCoord pa_sc_window_scissor_tl() const noexcept {
    return PaScScissorCoord{.raw = Read(Register::kPaScWindowScissorTl)};
  }
  [[nodiscard]] PaScScissorCoord pa_sc_window_scissor_br() const noexcept {
    return PaScScissorCoord{.raw = Read(Register::kPaScWindowScissorBr)};
  }
  [[nodiscard]] PaScScissorCoord pa_sc_screen_scissor_tl() const noexcept {
    return PaScScissorCoord{.raw = Read(Register::kPaScScreenScissorTl)};
  }
  [[nodiscard]] PaScScissorCoord pa_sc_screen_scissor_br() const noexcept {
    return PaScScissorCoord{.raw = Read(Register::kPaScScreenScissorBr)};
  }
  [[nodiscard]] ScissorRect GetWindowScissor() const noexcept;
  [[nodiscard]] ScissorRect GetScreenScissor() const noexcept;
  [[nodiscard]] PaSuScModeCntl pa_su_sc_mode_cntl() const noexcept {
    return PaSuScModeCntl{.raw = Read(Register::kPaSuScModeCntl)};
  }
  [[nodiscard]] PaClClipCntl pa_cl_clip_cntl() const noexcept {
    return PaClClipCntl{.raw = Read(Register::kPaClClipCntl)};
  }
  [[nodiscard]] PaClVteCntl pa_cl_vte_cntl() const noexcept {
    return PaClVteCntl{.raw = Read(Register::kPaClVteCntl)};
  }
  [[nodiscard]] RbModeControl rb_mode_control() const noexcept {
    return RbModeControl{.raw = Read(Register::kRbModeControl)};
  }
  [[nodiscard]] RbSurfaceInfo rb_surface_info() const noexcept {
    return RbSurfaceInfo{.raw = Read(Register::kRbSurfaceInfo)};
  }
  [[nodiscard]] RbColorInfo rb_color_info(std::uint32_t rt_index = 0U) const noexcept;
  [[nodiscard]] RbDepthInfo rb_depth_info() const noexcept {
    return RbDepthInfo{.raw = Read(Register::kRbDepthInfo)};
  }
  [[nodiscard]] RbDepthControl rb_depth_control() const noexcept {
    return RbDepthControl{.raw = Read(Register::kRbDepthControl)};
  }
  [[nodiscard]] RbStencilRefMask rb_stencil_ref_mask() const noexcept {
    return RbStencilRefMask{.raw = Read(Register::kRbStencilRefMask)};
  }
  [[nodiscard]] RbStencilRefMask rb_stencil_ref_mask_bf() const noexcept {
    return RbStencilRefMask{.raw = Read(Register::kRbStencilRefMaskBf)};
  }
  [[nodiscard]] RbBlendControl rb_blend_control(std::uint32_t rt_index) const noexcept;
  [[nodiscard]] BlendColor GetBlendColor() const noexcept;
  [[nodiscard]] RbColorControl rb_color_control() const noexcept {
    return RbColorControl{.raw = Read(Register::kRbColorControl)};
  }
  [[nodiscard]] float rb_alpha_ref() const noexcept { return ReadFloat(Register::kRbAlphaRef); }
  [[nodiscard]] RbColorMask rb_color_mask() const noexcept {
    return RbColorMask{.raw = Read(Register::kRbColorMask)};
  }
  [[nodiscard]] RbCopyControl rb_copy_control() const noexcept {
    return RbCopyControl{.raw = Read(Register::kRbCopyControl)};
  }
  [[nodiscard]] std::uint32_t rb_copy_dest_base() const noexcept {
    return Read(Register::kRbCopyDestBase);
  }
  [[nodiscard]] RbCopyDestPitch rb_copy_dest_pitch() const noexcept {
    return RbCopyDestPitch{.raw = Read(Register::kRbCopyDestPitch)};
  }
  [[nodiscard]] RbCopyDestInfo rb_copy_dest_info() const noexcept {
    return RbCopyDestInfo{.raw = Read(Register::kRbCopyDestInfo)};
  }
  [[nodiscard]] std::uint32_t rb_clear_color() const noexcept {
    return Read(Register::kRbClearColor);
  }
  [[nodiscard]] RbDepthClearValue rb_depth_clear_value() const noexcept {
    return RbDepthClearValue{.raw = Read(Register::kRbDepthClearValue)};
  }
  [[nodiscard]] std::uint32_t rb_sample_count_addr() const noexcept {
    return Read(Register::kRbSampleCountAddr);
  }
  [[nodiscard]] PaScVizQuery pa_sc_viz_query() const noexcept {
    return PaScVizQuery{.raw = Read(Register::kPaScVizQuery)};
  }
  [[nodiscard]] PaSuVtxCntl pa_su_vtx_cntl() const noexcept {
    return PaSuVtxCntl{.raw = Read(Register::kPaSuVtxCntl)};
  }
  [[nodiscard]] PaSuPointSize pa_su_point_size() const noexcept {
    return PaSuPointSize{.raw = Read(Register::kPaSuPointSize)};
  }
  [[nodiscard]] PaSuPointMinMax pa_su_point_minmax() const noexcept {
    return PaSuPointMinMax{.raw = Read(Register::kPaSuPointMinMax)};
  }
  [[nodiscard]] float pa_su_poly_offset_front_scale() const noexcept {
    return ReadFloat(Register::kPaSuPolyOffsetFrontScale);
  }
  [[nodiscard]] float pa_su_poly_offset_front_offset() const noexcept {
    return ReadFloat(Register::kPaSuPolyOffsetFrontOffset);
  }
  [[nodiscard]] float pa_su_poly_offset_back_scale() const noexcept {
    return ReadFloat(Register::kPaSuPolyOffsetBackScale);
  }
  [[nodiscard]] float pa_su_poly_offset_back_offset() const noexcept {
    return ReadFloat(Register::kPaSuPolyOffsetBackOffset);
  }

  // Dirty-state tracking (thread-safe for concurrent MMIO and CP worker access).
  [[nodiscard]] std::uint32_t dirty_flags() const noexcept {
    return dirty_flags_.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool HasDirty(RegisterDirtyFlag flag) const noexcept {
    return (dirty_flags_.load(std::memory_order_acquire) & static_cast<std::uint32_t>(flag)) != 0U;
  }
  void ClearDirtyFlags(
      std::uint32_t mask = static_cast<std::uint32_t>(RegisterDirtyFlag::kAll)) noexcept {
    dirty_flags_.fetch_and(~mask, std::memory_order_acq_rel);
  }
  [[nodiscard]] std::uint32_t ConsumeDirtyFlags() noexcept {
    return dirty_flags_.exchange(0U, std::memory_order_acq_rel);
  }
  void MarkAllDirty() noexcept {
    dirty_flags_.store(static_cast<std::uint32_t>(RegisterDirtyFlag::kAll),
                       std::memory_order_release);
  }

  [[nodiscard]] bool IsRegisterDirty(std::uint32_t reg_index) const noexcept;
  [[nodiscard]] bool IsRegisterDirty(Register reg) const noexcept {
    return IsRegisterDirty(RegIndex(reg));
  }
  void ClearRegisterDirty(std::uint32_t reg_index) noexcept;
  void ClearAllRegisterDirty() noexcept;

  // Register write hooks & global observer.
  void SetWriteHook(std::uint32_t reg_index, WriteHook hook);
  void SetWriteHook(Register reg, WriteHook hook) { SetWriteHook(RegIndex(reg), std::move(hook)); }
  void ClearWriteHook(std::uint32_t reg_index);
  void ClearAllWriteHooks();
  void SetGlobalWriteObserver(WriteHook observer);

  [[nodiscard]] std::span<const std::atomic<std::uint32_t>, register_file_size> raw_values()
      const noexcept {
    return values_;
  }

 private:
  template <std::size_t N>
  [[nodiscard]] RegisterSnapshot<N> SnapshotRange(std::uint32_t base_index) const noexcept {
    RegisterSnapshot<N> out{};
    for (std::size_t i = 0U; i < N; ++i) {
      out.words[i] = values_[base_index + i].load(std::memory_order_relaxed);
    }
    return out;
  }

  static constexpr std::size_t dirty_word_count = register_file_size / 64U;

  std::array<std::atomic<std::uint32_t>, register_file_size> values_{};
  std::array<std::atomic<std::uint64_t>, dirty_word_count> reg_dirty_bits_{};
  std::atomic<std::uint32_t> dirty_flags_{0U};
  std::atomic<bool> has_hooks_{false};
  mutable std::mutex hooks_mutex_;
  std::unordered_map<std::uint32_t, WriteHook> write_hooks_;
  WriteHook global_observer_;
};

}  // namespace xello::gpu
