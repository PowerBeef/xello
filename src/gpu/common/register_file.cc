// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/common/registers.h"

#include <utility>

namespace xello::gpu {

std::string_view RegisterName(std::uint32_t reg_index) noexcept {
  switch (static_cast<Register>(reg_index)) {
    case Register::kCpRbBase:
      return "CP_RB_BASE";
    case Register::kCpRbCntl:
      return "CP_RB_CNTL";
    case Register::kCpRbRptrAddr:
      return "CP_RB_RPTR_ADDR";
    case Register::kCpRbRptr:
      return "CP_RB_RPTR";
    case Register::kCpRbWptr:
      return "CP_RB_WPTR";
    case Register::kCpRbWptrDelay:
      return "CP_RB_WPTR_DELAY";
    case Register::kCpRbRptrWr:
      return "CP_RB_RPTR_WR";
    case Register::kScratchUmsk:
      return "SCRATCH_UMSK";
    case Register::kScratchAddr:
      return "SCRATCH_ADDR";
    case Register::kScratchReg0:
      return "SCRATCH_REG0";
    case Register::kScratchReg1:
      return "SCRATCH_REG1";
    case Register::kScratchReg2:
      return "SCRATCH_REG2";
    case Register::kScratchReg3:
      return "SCRATCH_REG3";
    case Register::kScratchReg4:
      return "SCRATCH_REG4";
    case Register::kScratchReg5:
      return "SCRATCH_REG5";
    case Register::kScratchReg6:
      return "SCRATCH_REG6";
    case Register::kScratchReg7:
      return "SCRATCH_REG7";
    case Register::kRbSurfaceInfo:
      return "RB_SURFACE_INFO";
    case Register::kRbColorInfo:
      return "RB_COLOR_INFO";
    case Register::kRbDepthInfo:
      return "RB_DEPTH_INFO";
    case Register::kRbColor1Info:
      return "RB_COLOR1_INFO";
    case Register::kRbColor2Info:
      return "RB_COLOR2_INFO";
    case Register::kRbColor3Info:
      return "RB_COLOR3_INFO";
    case Register::kPaScScreenScissorTl:
      return "PA_SC_SCREEN_SCISSOR_TL";
    case Register::kPaScScreenScissorBr:
      return "PA_SC_SCREEN_SCISSOR_BR";
    case Register::kPaScWindowOffset:
      return "PA_SC_WINDOW_OFFSET";
    case Register::kPaScWindowScissorTl:
      return "PA_SC_WINDOW_SCISSOR_TL";
    case Register::kPaScWindowScissorBr:
      return "PA_SC_WINDOW_SCISSOR_BR";
    case Register::kVgtMaxVtxIndx:
      return "VGT_MAX_VTX_INDX";
    case Register::kVgtMinVtxIndx:
      return "VGT_MIN_VTX_INDX";
    case Register::kVgtIndxOffset:
      return "VGT_INDX_OFFSET";
    case Register::kVgtMultiPrimIbResetIndx:
      return "VGT_MULTI_PRIM_IB_RESET_INDX";
    case Register::kRbColorMask:
      return "RB_COLOR_MASK";
    case Register::kRbBlendRed:
      return "RB_BLEND_RED";
    case Register::kRbBlendGreen:
      return "RB_BLEND_GREEN";
    case Register::kRbBlendBlue:
      return "RB_BLEND_BLUE";
    case Register::kRbBlendAlpha:
      return "RB_BLEND_ALPHA";
    case Register::kRbFogColor:
      return "RB_FOG_COLOR";
    case Register::kRbStencilRefMaskBf:
      return "RB_STENCILREFMASK_BF";
    case Register::kRbStencilRefMask:
      return "RB_STENCILREFMASK";
    case Register::kRbAlphaRef:
      return "RB_ALPHA_REF";
    case Register::kPaClVportXScale:
      return "PA_CL_VPORT_XSCALE";
    case Register::kPaClVportXOffset:
      return "PA_CL_VPORT_XOFFSET";
    case Register::kPaClVportYScale:
      return "PA_CL_VPORT_YSCALE";
    case Register::kPaClVportYOffset:
      return "PA_CL_VPORT_YOFFSET";
    case Register::kPaClVportZScale:
      return "PA_CL_VPORT_ZSCALE";
    case Register::kPaClVportZOffset:
      return "PA_CL_VPORT_ZOFFSET";
    case Register::kPaClUcp0X:
      return "PA_CL_UCP_0_X";
    case Register::kPaClUcp0Y:
      return "PA_CL_UCP_0_Y";
    case Register::kPaClUcp0Z:
      return "PA_CL_UCP_0_Z";
    case Register::kPaClUcp0W:
      return "PA_CL_UCP_0_W";
    case Register::kPaClUcp1X:
      return "PA_CL_UCP_1_X";
    case Register::kPaClUcp1Y:
      return "PA_CL_UCP_1_Y";
    case Register::kPaClUcp1Z:
      return "PA_CL_UCP_1_Z";
    case Register::kPaClUcp1W:
      return "PA_CL_UCP_1_W";
    case Register::kPaClUcp2X:
      return "PA_CL_UCP_2_X";
    case Register::kPaClUcp2Y:
      return "PA_CL_UCP_2_Y";
    case Register::kPaClUcp2Z:
      return "PA_CL_UCP_2_Z";
    case Register::kPaClUcp2W:
      return "PA_CL_UCP_2_W";
    case Register::kPaClUcp3X:
      return "PA_CL_UCP_3_X";
    case Register::kPaClUcp3Y:
      return "PA_CL_UCP_3_Y";
    case Register::kPaClUcp3Z:
      return "PA_CL_UCP_3_Z";
    case Register::kPaClUcp3W:
      return "PA_CL_UCP_3_W";
    case Register::kPaClUcp4X:
      return "PA_CL_UCP_4_X";
    case Register::kPaClUcp4Y:
      return "PA_CL_UCP_4_Y";
    case Register::kPaClUcp4Z:
      return "PA_CL_UCP_4_Z";
    case Register::kPaClUcp4W:
      return "PA_CL_UCP_4_W";
    case Register::kPaClUcp5X:
      return "PA_CL_UCP_5_X";
    case Register::kPaClUcp5Y:
      return "PA_CL_UCP_5_Y";
    case Register::kPaClUcp5Z:
      return "PA_CL_UCP_5_Z";
    case Register::kPaClUcp5W:
      return "PA_CL_UCP_5_W";
    case Register::kSqProgramCntl:
      return "SQ_PROGRAM_CNTL";
    case Register::kSqContextMisc:
      return "SQ_CONTEXT_MISC";
    case Register::kSqInterpolatorCntl:
      return "SQ_INTERPOLATOR_CNTL";
    case Register::kSqWrapping0:
      return "SQ_WRAPPING_0";
    case Register::kSqWrapping1:
      return "SQ_WRAPPING_1";
    case Register::kSqPsProgram:
      return "SQ_PS_PROGRAM";
    case Register::kSqVsProgram:
      return "SQ_VS_PROGRAM";
    case Register::kVgtOutputPathCntl:
      return "VGT_OUTPUT_PATH_CNTL";
    case Register::kVgtHosCntl:
      return "VGT_HOS_CNTL";
    case Register::kVgtHosMaxTessLevel:
      return "VGT_HOS_MAX_TESS_LEVEL";
    case Register::kVgtHosMinTessLevel:
      return "VGT_HOS_MIN_TESS_LEVEL";
    case Register::kVgtHosReuseDepth:
      return "VGT_HOS_REUSE_DEPTH";
    case Register::kVgtDrawInitiator:
      return "VGT_DRAW_INITIATOR";
    case Register::kRbDepthControl:
      return "RB_DEPTHCONTROL";
    case Register::kRbBlendControl0:
      return "RB_BLENDCONTROL0";
    case Register::kRbColorControl:
      return "RB_COLORCONTROL";
    case Register::kPaClClipCntl:
      return "PA_CL_CLIP_CNTL";
    case Register::kPaSuScModeCntl:
      return "PA_SU_SC_MODE_CNTL";
    case Register::kPaClVteCntl:
      return "PA_CL_VTE_CNTL";
    case Register::kRbModeControl:
      return "RB_MODECONTROL";
    case Register::kRbSampleCountCtl:
      return "RB_SAMPLE_COUNT_CTL";
    case Register::kRbColorDestMask:
      return "RB_COLOR_DEST_MASK";
    case Register::kRbBlendControl1:
      return "RB_BLENDCONTROL1";
    case Register::kRbBlendControl2:
      return "RB_BLENDCONTROL2";
    case Register::kRbBlendControl3:
      return "RB_BLENDCONTROL3";
    case Register::kPaSuPointSize:
      return "PA_SU_POINT_SIZE";
    case Register::kPaSuPointMinMax:
      return "PA_SU_POINT_MINMAX";
    case Register::kPaSuLineCntl:
      return "PA_SU_LINE_CNTL";
    case Register::kPaScLineStipple:
      return "PA_SC_LINE_STIPPLE";
    case Register::kPaScVizQuery:
      return "PA_SC_VIZ_QUERY";
    case Register::kPaScLineCntl:
      return "PA_SC_LINE_CNTL";
    case Register::kPaScAaConfig:
      return "PA_SC_AA_CONFIG";
    case Register::kPaSuVtxCntl:
      return "PA_SU_VTX_CNTL";
    case Register::kPaClGbVertClipAdj:
      return "PA_CL_GB_VERT_CLIP_ADJ";
    case Register::kPaClGbVertDiscAdj:
      return "PA_CL_GB_VERT_DISC_ADJ";
    case Register::kPaClGbHorzClipAdj:
      return "PA_CL_GB_HORZ_CLIP_ADJ";
    case Register::kPaClGbHorzDiscAdj:
      return "PA_CL_GB_HORZ_DISC_ADJ";
    case Register::kPaScAaMask:
      return "PA_SC_AA_MASK";
    case Register::kRbCopyControl:
      return "RB_COPY_CONTROL";
    case Register::kRbCopyDestBase:
      return "RB_COPY_DEST_BASE";
    case Register::kRbCopyDestPitch:
      return "RB_COPY_DEST_PITCH";
    case Register::kRbCopyDestInfo:
      return "RB_COPY_DEST_INFO";
    case Register::kRbCopyDestPixelOffset:
      return "RB_COPY_DEST_PIXEL_OFFSET";
    case Register::kRbDepthClearValue:
      return "RB_DEPTHCLEARVALUE";
    case Register::kRbClearColor:
      return "RB_CLEAR_COLOR";
    case Register::kRbColorClearHi:
      return "RB_COLORCLEARHI";
    default:
      break;
  }

  if (reg_index >= alu_const_base && reg_index < alu_const_base + alu_const_dword_count) {
    return (reg_index < ps_const_base) ? "SQ_VS_CONST" : "SQ_PS_CONST";
  }
  if (reg_index >= fetch_const_base && reg_index < fetch_const_base + fetch_const_dword_count) {
    return "SQ_FETCH_CONST";
  }
  if (reg_index >= bool_const_base && reg_index < bool_const_base + bool_const_word_count) {
    return "SQ_CF_BOOLEANS";
  }
  if (reg_index >= loop_const_base && reg_index < loop_const_base + loop_const_count) {
    return "SQ_CF_LOOP";
  }
  return "UNKNOWN";
}

RegisterDirtyFlag ClassifyRegisterDirtyFlag(std::uint32_t reg_index) noexcept {
  if (reg_index >= alu_const_base && reg_index < alu_const_base + alu_const_dword_count) {
    return RegisterDirtyFlag::kAluConstants;
  }
  if (reg_index >= fetch_const_base && reg_index < fetch_const_base + fetch_const_dword_count) {
    return RegisterDirtyFlag::kFetchConstants;
  }
  if (reg_index >= bool_const_base && reg_index < bool_const_base + bool_const_word_count) {
    return RegisterDirtyFlag::kBoolConstants;
  }
  if (reg_index >= loop_const_base && reg_index < loop_const_base + loop_const_count) {
    return RegisterDirtyFlag::kLoopConstants;
  }

  switch (static_cast<Register>(reg_index)) {
    case Register::kPaClVportXScale:
    case Register::kPaClVportXOffset:
    case Register::kPaClVportYScale:
    case Register::kPaClVportYOffset:
    case Register::kPaClVportZScale:
    case Register::kPaClVportZOffset:
    case Register::kPaClVteCntl:
      return RegisterDirtyFlag::kViewport;

    case Register::kPaScScreenScissorTl:
    case Register::kPaScScreenScissorBr:
    case Register::kPaScWindowOffset:
    case Register::kPaScWindowScissorTl:
    case Register::kPaScWindowScissorBr:
      return RegisterDirtyFlag::kScissor;

    case Register::kPaSuScModeCntl:
    case Register::kPaClClipCntl:
    case Register::kPaSuPointSize:
    case Register::kPaSuPointMinMax:
    case Register::kPaSuLineCntl:
    case Register::kPaSuVtxCntl:
    case Register::kPaScLineStipple:
    case Register::kPaScLineCntl:
    case Register::kPaScAaConfig:
    case Register::kPaScAaMask:
    case Register::kPaClGbVertClipAdj:
    case Register::kPaClGbVertDiscAdj:
    case Register::kPaClGbHorzClipAdj:
    case Register::kPaClGbHorzDiscAdj:
    case Register::kPaClUcp0X:
    case Register::kPaClUcp0Y:
    case Register::kPaClUcp0Z:
    case Register::kPaClUcp0W:
    case Register::kPaClUcp1X:
    case Register::kPaClUcp1Y:
    case Register::kPaClUcp1Z:
    case Register::kPaClUcp1W:
    case Register::kPaClUcp2X:
    case Register::kPaClUcp2Y:
    case Register::kPaClUcp2Z:
    case Register::kPaClUcp2W:
    case Register::kPaClUcp3X:
    case Register::kPaClUcp3Y:
    case Register::kPaClUcp3Z:
    case Register::kPaClUcp3W:
    case Register::kPaClUcp4X:
    case Register::kPaClUcp4Y:
    case Register::kPaClUcp4Z:
    case Register::kPaClUcp4W:
    case Register::kPaClUcp5X:
    case Register::kPaClUcp5Y:
    case Register::kPaClUcp5Z:
    case Register::kPaClUcp5W:
      return RegisterDirtyFlag::kRasterizer;

    case Register::kRbDepthControl:
    case Register::kRbStencilRefMask:
    case Register::kRbStencilRefMaskBf:
      return RegisterDirtyFlag::kDepthStencil;

    case Register::kRbBlendControl0:
    case Register::kRbBlendControl1:
    case Register::kRbBlendControl2:
    case Register::kRbBlendControl3:
    case Register::kRbBlendRed:
    case Register::kRbBlendGreen:
    case Register::kRbBlendBlue:
    case Register::kRbBlendAlpha:
    case Register::kRbColorControl:
    case Register::kRbAlphaRef:
    case Register::kRbColorMask:
      return RegisterDirtyFlag::kBlend;

    case Register::kRbSurfaceInfo:
    case Register::kRbColorInfo:
    case Register::kRbColor1Info:
    case Register::kRbColor2Info:
    case Register::kRbColor3Info:
    case Register::kRbDepthInfo:
    case Register::kRbModeControl:
      return RegisterDirtyFlag::kRenderTargets;

    case Register::kRbCopyControl:
    case Register::kRbCopyDestBase:
    case Register::kRbCopyDestPitch:
    case Register::kRbCopyDestInfo:
    case Register::kRbCopyDestPixelOffset:
    case Register::kRbClearColor:
    case Register::kRbColorClearHi:
    case Register::kRbDepthClearValue:
      return RegisterDirtyFlag::kResolve;

    case Register::kSqProgramCntl:
    case Register::kSqContextMisc:
    case Register::kSqInterpolatorCntl:
    case Register::kSqWrapping0:
    case Register::kSqWrapping1:
    case Register::kSqPsProgram:
    case Register::kSqVsProgram:
      return RegisterDirtyFlag::kShaderConfig;

    case Register::kVgtOutputPathCntl:
    case Register::kVgtHosCntl:
    case Register::kVgtHosMaxTessLevel:
    case Register::kVgtHosMinTessLevel:
    case Register::kVgtHosReuseDepth:
    case Register::kVgtDrawInitiator:
    case Register::kVgtIndxOffset:
    case Register::kVgtMaxVtxIndx:
    case Register::kVgtMinVtxIndx:
    case Register::kVgtMultiPrimIbResetIndx:
      return RegisterDirtyFlag::kDraw;

    default:
      return RegisterDirtyFlag::kGeneral;
  }
}

RegisterFile::RegisterFile() {
  Reset();
}

void RegisterFile::Reset() noexcept {
  for (auto& value : values_) {
    value.store(0U, std::memory_order_release);
  }
  // Direct3D 9 power-on state (see reset_* in registers.h). Stored directly (no hooks/dirty bits)
  // because Reset() re-marks every subsystem dirty below.
  values_[RegIndex(Register::kRbColorMask)].store(reset_rb_color_mask, std::memory_order_release);
  values_[RegIndex(Register::kPaClVteCntl)].store(reset_pa_cl_vte_cntl, std::memory_order_release);
  values_[RegIndex(Register::kPaClClipCntl)].store(reset_pa_cl_clip_cntl,
                                                   std::memory_order_release);
  for (auto& word : reg_dirty_bits_) {
    word.store(0ULL, std::memory_order_release);
  }
  dirty_flags_.store(static_cast<std::uint32_t>(RegisterDirtyFlag::kAll),
                     std::memory_order_release);
}

std::uint32_t RegisterFile::Read(std::uint32_t reg_index) const noexcept {
  if (reg_index >= register_file_size) {
    return 0U;
  }
  return values_[reg_index].load(std::memory_order_acquire);
}

void RegisterFile::Write(std::uint32_t reg_index, std::uint32_t value) {
  if (reg_index >= register_file_size) {
    return;
  }

  const std::uint32_t old_value = values_[reg_index].exchange(value, std::memory_order_acq_rel);

  const std::size_t word_idx = reg_index / 64U;
  const std::uint32_t bit_idx = reg_index % 64U;
  reg_dirty_bits_[word_idx].fetch_or(1ULL << bit_idx, std::memory_order_release);
  dirty_flags_.fetch_or(static_cast<std::uint32_t>(ClassifyRegisterDirtyFlag(reg_index)),
                        std::memory_order_release);

  if (has_hooks_.load(std::memory_order_acquire)) {
    WriteHook reg_hook;
    WriteHook observer;
    {
      std::scoped_lock lock(hooks_mutex_);
      if (const auto it = write_hooks_.find(reg_index); it != write_hooks_.end()) {
        reg_hook = it->second;
      }
      observer = global_observer_;
    }
    if (reg_hook) {
      reg_hook(reg_index, old_value, value);
    }
    if (observer) {
      observer(reg_index, old_value, value);
    }
  }
}

void RegisterFile::WriteRange(std::uint32_t base_index, std::span<const std::uint32_t> values,
                              bool single_register) {
  for (std::size_t i = 0U; i < values.size(); ++i) {
    const std::uint32_t target =
        single_register ? base_index : (base_index + static_cast<std::uint32_t>(i));
    if (target >= register_file_size) {
      break;
    }
    Write(target, values[i]);
  }
}

Float4 RegisterFile::GetFloat4Constant(std::uint32_t index) const noexcept {
  if (index >= total_float4_const_count) {
    return Float4{};
  }
  const std::uint32_t base = alu_const_base + (index * 4U);
  return Float4{
      .x = std::bit_cast<float>(values_[base + 0U].load(std::memory_order_acquire)),
      .y = std::bit_cast<float>(values_[base + 1U].load(std::memory_order_acquire)),
      .z = std::bit_cast<float>(values_[base + 2U].load(std::memory_order_acquire)),
      .w = std::bit_cast<float>(values_[base + 3U].load(std::memory_order_acquire)),
  };
}

void RegisterFile::SetFloat4Constant(std::uint32_t index, const Float4& value) {
  if (index >= total_float4_const_count) {
    return;
  }
  const std::uint32_t base = alu_const_base + (index * 4U);
  WriteFloat(base + 0U, value.x);
  WriteFloat(base + 1U, value.y);
  WriteFloat(base + 2U, value.z);
  WriteFloat(base + 3U, value.w);
}

std::uint32_t RegisterFile::GetBoolWord(std::uint32_t word_index) const noexcept {
  if (word_index >= bool_const_word_count) {
    return 0U;
  }
  return values_[bool_const_base + word_index].load(std::memory_order_acquire);
}

void RegisterFile::SetBoolWord(std::uint32_t word_index, std::uint32_t value) {
  if (word_index >= bool_const_word_count) {
    return;
  }
  Write(bool_const_base + word_index, value);
}

bool RegisterFile::GetBoolConstant(std::uint32_t bit_index) const noexcept {
  if (bit_index >= bool_const_bit_count) {
    return false;
  }
  const std::uint32_t word =
      values_[bool_const_base + (bit_index / 32U)].load(std::memory_order_acquire);
  return ((word >> (bit_index % 32U)) & 1U) != 0U;
}

void RegisterFile::SetBoolConstant(std::uint32_t bit_index, bool value) {
  if (bit_index >= bool_const_bit_count) {
    return;
  }
  const std::uint32_t word_idx = bit_index / 32U;
  const std::uint32_t mask = 1U << (bit_index % 32U);
  const std::uint32_t current = values_[bool_const_base + word_idx].load(std::memory_order_acquire);
  const std::uint32_t updated = value ? (current | mask) : (current & ~mask);
  Write(bool_const_base + word_idx, updated);
}

LoopConstant RegisterFile::GetLoopConstant(std::uint32_t index) const noexcept {
  if (index >= loop_const_count) {
    return LoopConstant{};
  }
  return LoopConstant{.raw = values_[loop_const_base + index].load(std::memory_order_acquire)};
}

void RegisterFile::SetLoopConstant(std::uint32_t index, std::uint32_t value) {
  if (index >= loop_const_count) {
    return;
  }
  Write(loop_const_base + index, value);
}

TextureFetchConstant RegisterFile::GetTextureFetchConstant(std::uint32_t slot) const noexcept {
  TextureFetchConstant constant{};
  if (slot >= texture_fetch_const_count) {
    return constant;
  }
  const std::uint32_t base = fetch_const_base + (slot * texture_fetch_const_words);
  for (std::uint32_t i = 0U; i < texture_fetch_const_words; ++i) {
    constant.words[i] = values_[base + i].load(std::memory_order_acquire);
  }
  return constant;
}

void RegisterFile::SetTextureFetchConstant(std::uint32_t slot,
                                           const TextureFetchConstant& constant) {
  if (slot >= texture_fetch_const_count) {
    return;
  }
  const std::uint32_t base = fetch_const_base + (slot * texture_fetch_const_words);
  WriteRange(base, constant.words);
}

VertexFetchConstant RegisterFile::GetVertexFetchConstant(std::uint32_t slot) const noexcept {
  VertexFetchConstant constant{};
  if (slot >= vertex_fetch_const_count) {
    return constant;
  }
  const std::uint32_t base = fetch_const_base + (slot * vertex_fetch_const_words);
  constant.words[0] = values_[base + 0U].load(std::memory_order_acquire);
  constant.words[1] = values_[base + 1U].load(std::memory_order_acquire);
  return constant;
}

void RegisterFile::SetVertexFetchConstant(std::uint32_t slot, const VertexFetchConstant& constant) {
  if (slot >= vertex_fetch_const_count) {
    return;
  }
  const std::uint32_t base = fetch_const_base + (slot * vertex_fetch_const_words);
  WriteRange(base, constant.words);
}

ViewportState RegisterFile::GetViewport() const noexcept {
  return ViewportState{
      .x_scale = ReadFloat(Register::kPaClVportXScale),
      .x_offset = ReadFloat(Register::kPaClVportXOffset),
      .y_scale = ReadFloat(Register::kPaClVportYScale),
      .y_offset = ReadFloat(Register::kPaClVportYOffset),
      .z_scale = ReadFloat(Register::kPaClVportZScale),
      .z_offset = ReadFloat(Register::kPaClVportZOffset),
  };
}

Float4 RegisterFile::GetUserClipPlane(std::uint32_t index) const noexcept {
  if (index >= user_clip_plane_count) {
    return Float4{};
  }
  const std::uint32_t base = pa_cl_ucp_base + (index * 4U);
  return Float4{
      .x = std::bit_cast<float>(values_[base + 0U].load(std::memory_order_acquire)),
      .y = std::bit_cast<float>(values_[base + 1U].load(std::memory_order_acquire)),
      .z = std::bit_cast<float>(values_[base + 2U].load(std::memory_order_acquire)),
      .w = std::bit_cast<float>(values_[base + 3U].load(std::memory_order_acquire)),
  };
}

void RegisterFile::SetUserClipPlane(std::uint32_t index, const Float4& plane) {
  if (index >= user_clip_plane_count) {
    return;
  }
  const std::uint32_t base = pa_cl_ucp_base + (index * 4U);
  WriteFloat(base + 0U, plane.x);
  WriteFloat(base + 1U, plane.y);
  WriteFloat(base + 2U, plane.z);
  WriteFloat(base + 3U, plane.w);
}

std::array<Float4, user_clip_plane_count> RegisterFile::GetUserClipPlanes() const noexcept {
  std::array<Float4, user_clip_plane_count> planes{};
  for (std::uint32_t i = 0U; i < user_clip_plane_count; ++i) {
    planes[i] = GetUserClipPlane(i);
  }
  return planes;
}

ScissorRect RegisterFile::GetWindowScissor() const noexcept {
  const PaScScissorCoord tl = pa_sc_window_scissor_tl();
  const PaScScissorCoord br = pa_sc_window_scissor_br();
  return ScissorRect{
      .left = tl.x(),
      .top = tl.y(),
      .right = br.x(),
      .bottom = br.y(),
      .window_offset_disable = tl.window_offset_disable(),
  };
}

ScissorRect RegisterFile::GetScreenScissor() const noexcept {
  const PaScScissorCoord tl = pa_sc_screen_scissor_tl();
  const PaScScissorCoord br = pa_sc_screen_scissor_br();
  return ScissorRect{
      .left = tl.x(),
      .top = tl.y(),
      .right = br.x(),
      .bottom = br.y(),
      .window_offset_disable = tl.window_offset_disable(),
  };
}

RbColorInfo RegisterFile::rb_color_info(std::uint32_t rt_index) const noexcept {
  switch (rt_index) {
    case 0U:
      return RbColorInfo{.raw = Read(Register::kRbColorInfo)};
    case 1U:
      return RbColorInfo{.raw = Read(Register::kRbColor1Info)};
    case 2U:
      return RbColorInfo{.raw = Read(Register::kRbColor2Info)};
    case 3U:
      return RbColorInfo{.raw = Read(Register::kRbColor3Info)};
    default:
      return RbColorInfo{};
  }
}

RbBlendControl RegisterFile::rb_blend_control(std::uint32_t rt_index) const noexcept {
  switch (rt_index) {
    case 0U:
      return RbBlendControl{.raw = Read(Register::kRbBlendControl0)};
    case 1U:
      return RbBlendControl{.raw = Read(Register::kRbBlendControl1)};
    case 2U:
      return RbBlendControl{.raw = Read(Register::kRbBlendControl2)};
    case 3U:
      return RbBlendControl{.raw = Read(Register::kRbBlendControl3)};
    default:
      return RbBlendControl{};
  }
}

BlendColor RegisterFile::GetBlendColor() const noexcept {
  return BlendColor{
      .red = ReadFloat(Register::kRbBlendRed),
      .green = ReadFloat(Register::kRbBlendGreen),
      .blue = ReadFloat(Register::kRbBlendBlue),
      .alpha = ReadFloat(Register::kRbBlendAlpha),
  };
}

bool RegisterFile::IsRegisterDirty(std::uint32_t reg_index) const noexcept {
  if (reg_index >= register_file_size) {
    return false;
  }
  const std::size_t word_idx = reg_index / 64U;
  const std::uint32_t bit_idx = reg_index % 64U;
  return (reg_dirty_bits_[word_idx].load(std::memory_order_acquire) & (1ULL << bit_idx)) != 0ULL;
}

void RegisterFile::ClearRegisterDirty(std::uint32_t reg_index) noexcept {
  if (reg_index >= register_file_size) {
    return;
  }
  const std::size_t word_idx = reg_index / 64U;
  const std::uint32_t bit_idx = reg_index % 64U;
  reg_dirty_bits_[word_idx].fetch_and(~(1ULL << bit_idx), std::memory_order_acq_rel);
}

void RegisterFile::ClearAllRegisterDirty() noexcept {
  for (auto& word : reg_dirty_bits_) {
    word.store(0ULL, std::memory_order_release);
  }
}

void RegisterFile::SetWriteHook(std::uint32_t reg_index, WriteHook hook) {
  if (reg_index >= register_file_size) {
    return;
  }
  std::scoped_lock lock(hooks_mutex_);
  if (!hook) {
    write_hooks_.erase(reg_index);
  } else {
    write_hooks_[reg_index] = std::move(hook);
  }
  has_hooks_.store(!write_hooks_.empty() || static_cast<bool>(global_observer_),
                   std::memory_order_release);
}

void RegisterFile::ClearWriteHook(std::uint32_t reg_index) {
  std::scoped_lock lock(hooks_mutex_);
  write_hooks_.erase(reg_index);
  has_hooks_.store(!write_hooks_.empty() || static_cast<bool>(global_observer_),
                   std::memory_order_release);
}

void RegisterFile::ClearAllWriteHooks() {
  std::scoped_lock lock(hooks_mutex_);
  write_hooks_.clear();
  has_hooks_.store(static_cast<bool>(global_observer_), std::memory_order_release);
}

void RegisterFile::SetGlobalWriteObserver(WriteHook observer) {
  std::scoped_lock lock(hooks_mutex_);
  global_observer_ = std::move(observer);
  has_hooks_.store(!write_hooks_.empty() || static_cast<bool>(global_observer_),
                   std::memory_order_release);
}

}  // namespace xello::gpu
