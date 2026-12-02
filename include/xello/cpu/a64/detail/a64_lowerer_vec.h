// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/cpu/a64/a64_hir_lowerer.h"

#include <array>
#include <cstdint>

namespace xello::cpu::a64 {

namespace detail {

// Xenon VMX128 IEEE-754 mantissa biases used by vpkd3d128 / vupkd3d128:
// - 3.0f (0x40400000): ALL integer vpkd3d128 packs and SIGNED vupkd3d128 unpack fields.
// - 1.0f (0x3F800000): UNSIGNED vupkd3d128 unpack fields (D3DCOLOR, UINT_2_10_10_10, USHORT2/4,
//   NORMPACKED32.W).
inline constexpr std::uint32_t k_xenon_d3d_bias3_bits = 0x40400000U;  // 3.0f
inline constexpr std::uint32_t k_xenon_d3d_bias1_bits = 0x3F800000U;  // 1.0f

}  // namespace detail

template <typename RelocPolicy>
bool A64HirInstructionLowerer<RelocPolicy>::EmitVecInstr(const hir::HIRInstr* instr) {
  using namespace Xbyak_aarch64;
  CodeGenerator& cg = Asm();
  const hir::Opcode op = instr->opcode;
  const hir::HIRValue* dst = instr->dest;

  switch (op) {
    case hir::Opcode::kVecLoadConst: {
      ScopedTempVec tv(*this, 0U, 0U);
      const VReg d = DestVec(dst, tv.V());
      EmitLoadVec128Const(d, instr->src1.value->ConstantVec128());
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecSplat: {
      const hir::HIRValue* src = instr->src1.value;
      const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
      const auto src_lane = static_cast<std::uint32_t>(instr->src2.imm_u64);
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg d = DestVec(dst, tv0.V());

      if (src->type == hir::TypeName::kVec128) {
        ScopedTempVec tv_src(*this, RegBit(d), 1U);
        const VReg s = LoadVec(src, tv_src.V());
        switch (lane) {
          case hir::VecLaneType::kInt8:
          case hir::VecLaneType::kUint8:
            cg.dup(d.b16, s.b[src_lane & 15U]);
            break;
          case hir::VecLaneType::kInt16:
          case hir::VecLaneType::kUint16:
            cg.dup(d.h8, s.h[src_lane & 7U]);
            break;
          case hir::VecLaneType::kInt32:
          case hir::VecLaneType::kUint32:
          case hir::VecLaneType::kFloat32:
            cg.dup(d.s4, s.s[src_lane & 3U]);
            break;
          case hir::VecLaneType::kInt64:
          case hir::VecLaneType::kUint64:
          case hir::VecLaneType::kFloat64:
            cg.dup(d.d2, s.d[src_lane & 1U]);
            break;
        }
      } else if (hir::IsFloatType(src->type)) {
        ScopedTempVec tv_src(*this, RegBit(d), 1U);
        const VReg s = LoadVec(src, tv_src.V());
        if (src->type == hir::TypeName::kFloat64) {
          cg.dup(d.d2, s.d[0]);
        } else {
          cg.dup(d.s4, s.s[0]);
        }
      } else {
        switch (lane) {
          case hir::VecLaneType::kInt8:
          case hir::VecLaneType::kUint8: {
            const WReg s = LoadGpr32(src, cg.w16);
            cg.dup(d.b16, s);
            break;
          }
          case hir::VecLaneType::kInt16:
          case hir::VecLaneType::kUint16: {
            const WReg s = LoadGpr32(src, cg.w16);
            cg.dup(d.h8, s);
            break;
          }
          case hir::VecLaneType::kInt32:
          case hir::VecLaneType::kUint32:
          case hir::VecLaneType::kFloat32: {
            const WReg s = LoadGpr32(src, cg.w16);
            cg.dup(d.s4, s);
            break;
          }
          case hir::VecLaneType::kInt64:
          case hir::VecLaneType::kUint64:
          case hir::VecLaneType::kFloat64: {
            const XReg s = LoadGpr64(src, cg.x16);
            cg.dup(d.d2, s);
            break;
          }
        }
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecExtract: {
      const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
      const auto idx = static_cast<std::uint32_t>(instr->src2.imm_u64);
      ScopedTempVec tv_src(*this, 0U, 0U);
      const VReg s = LoadVec(instr->src1.value, tv_src.V());

      switch (lane) {
        case hir::VecLaneType::kInt8:
        case hir::VecLaneType::kUint8: {
          const WReg d = DestGpr32(dst, cg.w16);
          cg.umov(d, s.b[idx & 15U]);
          CommitGpr32(dst, d);
          break;
        }
        case hir::VecLaneType::kInt16:
        case hir::VecLaneType::kUint16: {
          const WReg d = DestGpr32(dst, cg.w16);
          cg.umov(d, s.h[idx & 7U]);
          CommitGpr32(dst, d);
          break;
        }
        case hir::VecLaneType::kInt32:
        case hir::VecLaneType::kUint32: {
          const WReg d = DestGpr32(dst, cg.w16);
          cg.umov(d, s.s[idx & 3U]);
          CommitGpr32(dst, d);
          break;
        }
        case hir::VecLaneType::kInt64:
        case hir::VecLaneType::kUint64: {
          const XReg d = DestGpr64(dst, cg.x16);
          cg.umov(d, s.d[idx & 1U]);
          CommitGpr(dst, d);
          break;
        }
        case hir::VecLaneType::kFloat32: {
          ScopedTempVec tv_d(*this, RegBit(s), 1U);
          const VReg d = DestVec(dst, tv_d.V());
          cg.dup(SRegFor(d.getIdx()), s.s[idx & 3U]);
          CommitVec(dst, d);
          break;
        }
        case hir::VecLaneType::kFloat64: {
          ScopedTempVec tv_d(*this, RegBit(s), 1U);
          const VReg d = DestVec(dst, tv_d.V());
          cg.dup(DRegFor(d.getIdx()), s.d[idx & 1U]);
          CommitVec(dst, d);
          break;
        }
      }
      return true;
    }

    case hir::Opcode::kVecInsert: {
      const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
      const auto idx = static_cast<std::uint32_t>(instr->src3.imm_u64);
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s_vec = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s_vec), 1U);
      const VReg d = DestVec(dst, tv1.V());

      if (hir::IsFloatType(instr->src2.value->type)) {
        ScopedTempVec tv_sc(*this, RegBit(s_vec) | RegBit(d), 2U);
        const VReg sc = LoadVec(instr->src2.value, tv_sc.V());
        // Avoid clobbering sc if d aliases sc.
        const VReg out = (d.getIdx() == sc.getIdx()) ? tv1.V() : d;
        if (out.getIdx() != s_vec.getIdx()) {
          cg.mov(out.b16, s_vec.b16);
        }
        if (lane == hir::VecLaneType::kFloat64) {
          cg.ins(out.d[idx & 1U], sc.d[0]);
        } else {
          cg.ins(out.s[idx & 3U], sc.s[0]);
        }
        CommitVec(dst, out);
      } else {
        if (d.getIdx() != s_vec.getIdx()) {
          cg.mov(d.b16, s_vec.b16);
        }
        switch (lane) {
          case hir::VecLaneType::kInt8:
          case hir::VecLaneType::kUint8: {
            const WReg sc = LoadGpr32(instr->src2.value, cg.w16);
            cg.ins(d.b[idx & 15U], sc);
            break;
          }
          case hir::VecLaneType::kInt16:
          case hir::VecLaneType::kUint16: {
            const WReg sc = LoadGpr32(instr->src2.value, cg.w16);
            cg.ins(d.h[idx & 7U], sc);
            break;
          }
          case hir::VecLaneType::kInt32:
          case hir::VecLaneType::kUint32:
          case hir::VecLaneType::kFloat32: {
            const WReg sc = LoadGpr32(instr->src2.value, cg.w16);
            cg.ins(d.s[idx & 3U], sc);
            break;
          }
          case hir::VecLaneType::kInt64:
          case hir::VecLaneType::kUint64:
          case hir::VecLaneType::kFloat64: {
            const XReg sc = LoadGpr64(instr->src2.value, cg.x16);
            cg.ins(d.d[idx & 1U], sc);
            break;
          }
        }
        CommitVec(dst, d);
      }
      return true;
    }

    case hir::Opcode::kVecPermute: {
      // Single-instruction 2-register Apple Silicon NEON TBL:
      //   out[i] = (ctrl[i] & 0x1F) < 16 ? v1[idx] : v2[idx - 16]
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg v1 = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(v1), 1U);
      const VReg v2 = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv_ctrl(*this, RegBit(v1) | RegBit(v2), 2U);
      const VReg ctrl = LoadVec(instr->src3.value, tv_ctrl.V());
      ScopedTempVec tv_idx(*this, RegBit(v1) | RegBit(v2) | RegBit(ctrl), 3U);
      const VReg d = DestVec(dst, tv_idx.V());

      if (v1.getIdx() == v2.getIdx()) {
        cg.movi(tv_idx.V().b16, 0x0FU);
        cg.and_(tv_idx.V().b16, ctrl.b16, tv_idx.V().b16);
        cg.tbl(d.b16, v1.b16, 1U, tv_idx.V().b16);
      } else if (v2.getIdx() == v1.getIdx() + 1U) {
        cg.movi(tv_idx.V().b16, 0x1FU);
        cg.and_(tv_idx.V().b16, ctrl.b16, tv_idx.V().b16);
        cg.tbl(d.b16, VReg16BList(v1.b16, v2.b16), tv_idx.V().b16);
      } else {
        cg.movi(tv_idx.V().b16, 0x1FU);
        cg.and_(tv_idx.V().b16, ctrl.b16, tv_idx.V().b16);
        ScopedTempVecPair pair(*this, RegBit(v1) | RegBit(v2) | RegBit(tv_idx.V()) | RegBit(d));
        cg.mov(pair.First().b16, v1.b16);
        cg.mov(pair.Second().b16, v2.b16);
        cg.tbl(d.b16, VReg16BList(pair.First().b16, pair.Second().b16), tv_idx.V().b16);
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecSwizzle: {
      const auto mask = static_cast<std::uint32_t>(instr->src2.imm_u64) & 0xFFU;
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv_d(*this, RegBit(s), 1U);
      const VReg d = DestVec(dst, tv_d.V());

      // Fast 1-instruction NEON lowering for common VMX128 vpermwi128 swizzles:
      const std::uint32_t w0 = mask & 3U;
      const std::uint32_t w1 = (mask >> 2U) & 3U;
      const std::uint32_t w2 = (mask >> 4U) & 3U;
      const std::uint32_t w3 = (mask >> 6U) & 3U;
      if (mask == 0xE4U) {
        if (d.getIdx() != s.getIdx()) {
          cg.mov(d.b16, s.b16);
        }
      } else if (w0 == w1 && w0 == w2 && w0 == w3) {
        cg.dup(d.s4, s.s[w0]);
      } else if (mask == 0xB1U) {
        cg.rev64(d.s4, s.s4);
      } else if (mask == 0x4EU) {
        cg.ext(d.b16, s.b16, s.b16, 8U);
      } else {
        std::array<std::uint8_t, 16> tbl_ctrl{};
        for (std::uint32_t lane = 0U; lane < 4U; ++lane) {
          const auto src_word = static_cast<std::uint8_t>((mask >> (lane * 2U)) & 3U);
          const auto base_byte = static_cast<std::uint8_t>(src_word * 4U);
          tbl_ctrl[lane * 4U + 0U] = static_cast<std::uint8_t>(base_byte + 0U);
          tbl_ctrl[lane * 4U + 1U] = static_cast<std::uint8_t>(base_byte + 1U);
          tbl_ctrl[lane * 4U + 2U] = static_cast<std::uint8_t>(base_byte + 2U);
          tbl_ctrl[lane * 4U + 3U] = static_cast<std::uint8_t>(base_byte + 3U);
        }
        ScopedTempVec tv_ctrl(*this, RegBit(s) | RegBit(d), 2U);
        EmitLoadVec128Const(tv_ctrl.V(), hir::Vec128::FromBytes(tbl_ctrl));
        cg.tbl(d.b16, s.b16, 1U, tv_ctrl.V().b16);
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecShiftLeft:
    case hir::Opcode::kVecShiftRight:
    case hir::Opcode::kVecShiftArithRight: {
      const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
      const hir::VecShiftMode mode = hir::UnpackVecShiftMode(instr->flags);

      if (mode == hir::VecShiftMode::kByte128) {
        // CPU-OPT-9: Inline NEON TBL 128-bit byte shift (zero C++ helper, zero stack save!).
        ScopedTempVec tv_src(*this, 0U, 0U);
        const VReg s = LoadVec(instr->src1.value, tv_src.V());
        ScopedTempVec tv_idx(*this, RegBit(s), 1U);
        ScopedTempVec tv_aux(*this, RegBit(s) | RegBit(tv_idx.V()), 2U);
        ScopedTempVec tv_d(*this, RegBit(s) | RegBit(tv_idx.V()) | RegBit(tv_aux.V()), 3U);
        const VReg d = DestVec(dst, tv_d.V());

        if (instr->src2.value->type == hir::TypeName::kVec128) {
          const VReg shv = LoadVec(instr->src2.value, tv_aux.V());
          cg.umov(cg.w17, shv.b[0]);
        } else {
          const WReg shw = LoadGpr32(instr->src2.value, cg.w17);
          if (shw.getIdx() != reg_idx_scratch1) {
            cg.mov(cg.w17, shw);
          }
        }
        cg.cmp(cg.w17, 16U);
        cg.movz(cg.w16, 16U);
        cg.csel(cg.w17, cg.w17, cg.w16, LO);
        cg.dup(tv_aux.V().b16, cg.w17);

        constexpr hir::Vec128 k_byte_ramp =
            hir::Vec128::FromU64(0x0706050403020100ULL, 0x0F0E0D0C0B0A0908ULL);
        EmitLoadVec128Const(tv_idx.V(), k_byte_ramp);

        if (op == hir::Opcode::kVecShiftLeft) {
          cg.sub(tv_idx.V().b16, tv_idx.V().b16, tv_aux.V().b16);
          cg.tbl(d.b16, s.b16, 1U, tv_idx.V().b16);
        } else if (op == hir::Opcode::kVecShiftRight) {
          cg.add(tv_idx.V().b16, tv_idx.V().b16, tv_aux.V().b16);
          cg.tbl(d.b16, s.b16, 1U, tv_idx.V().b16);
        } else {
          cg.add(tv_idx.V().b16, tv_idx.V().b16, tv_aux.V().b16);
          cg.dup(tv_aux.V().b16, s.b[15]);
          cg.sshr(tv_aux.V().b16, tv_aux.V().b16, 7U);
          cg.tbl(d.b16, s.b16, 1U, tv_idx.V().b16);
          cg.shl(tv_idx.V().b16, tv_idx.V().b16, 3U);
          cg.sshr(tv_idx.V().b16, tv_idx.V().b16, 7U);
          cg.and_(tv_aux.V().b16, tv_aux.V().b16, tv_idx.V().b16);
          cg.orr(d.b16, d.b16, tv_aux.V().b16);
        }
        CommitVec(dst, d);
        return true;
      }

      if (mode == hir::VecShiftMode::kBit128) {
        // CPU-OPT-9: Branchless inline 128-bit bit shift in GPRs (zero C++ helper call!).
        ScopedTempVec tv_src(*this, 0U, 0U);
        const VReg s = LoadVec(instr->src1.value, tv_src.V());
        ScopedTempVec tv_d(*this, RegBit(s), 1U);
        const VReg d = DestVec(dst, tv_d.V());

        if (instr->src2.value->type == hir::TypeName::kVec128) {
          ScopedTempVec tv_sh(*this, RegBit(s) | RegBit(d), 2U);
          const VReg shv = LoadVec(instr->src2.value, tv_sh.V());
          cg.umov(cg.w17, shv.b[0]);
        } else {
          const WReg shw = LoadGpr32(instr->src2.value, cg.w17);
          if (shw.getIdx() != reg_idx_scratch1) {
            cg.mov(cg.w17, shw);
          }
        }

        ScopedTempGpr t_lo(*this, 0U, 0U);
        ScopedTempGpr t_hi(*this, RegBit(t_lo.X()), 1U);
        ScopedTempGpr t_a(*this, RegBit(t_lo.X()) | RegBit(t_hi.X()), 2U);
        ScopedTempGpr t_b(*this, RegBit(t_lo.X()) | RegBit(t_hi.X()) | RegBit(t_a.X()), 3U);

        cg.umov(t_lo.X(), s.d[0]);
        cg.umov(t_hi.X(), s.d[1]);

        if (op == hir::Opcode::kVecShiftLeft) {
          cg.lsl(t_a.X(), t_lo.X(), cg.x17);
          cg.lsl(t_b.X(), t_hi.X(), cg.x17);
          cg.eor(cg.w16, cg.w17, 63U);
          cg.lsr(t_lo.X(), t_lo.X(), 1U);
          cg.lsr(t_lo.X(), t_lo.X(), cg.x16);
          cg.orr(t_b.X(), t_b.X(), t_lo.X());

          cg.cmp(cg.w17, 64U);
          cg.csel(t_lo.X(), t_a.X(), cg.xzr, LO);
          cg.csel(t_hi.X(), t_b.X(), t_a.X(), LO);
          cg.cmp(cg.w17, 128U);
          cg.csel(t_hi.X(), t_hi.X(), cg.xzr, LO);
        } else {
          const bool is_arith = (op == hir::Opcode::kVecShiftArithRight);
          cg.lsr(t_a.X(), t_lo.X(), cg.x17);
          cg.eor(cg.w16, cg.w17, 63U);
          cg.lsl(t_b.X(), t_hi.X(), 1U);
          cg.lsl(t_b.X(), t_b.X(), cg.x16);
          cg.orr(t_a.X(), t_a.X(), t_b.X());

          if (is_arith) {
            cg.asr(t_b.X(), t_hi.X(), cg.x17);
            cg.asr(cg.x16, t_hi.X(), 63U);
          } else {
            cg.lsr(t_b.X(), t_hi.X(), cg.x17);
            cg.movz(cg.x16, 0U);
          }

          cg.cmp(cg.w17, 64U);
          cg.csel(t_lo.X(), t_a.X(), t_b.X(), LO);
          cg.csel(t_hi.X(), t_b.X(), cg.x16, LO);
          cg.cmp(cg.w17, 128U);
          cg.csel(t_lo.X(), t_lo.X(), cg.x16, LO);
          cg.csel(t_hi.X(), t_hi.X(), cg.x16, LO);
        }

        cg.ins(d.d[0], t_lo.X());
        cg.ins(d.d[1], t_hi.X());
        CommitVec(dst, d);
        return true;
      }

      // Per-lane shifts via NEON USHL / SSHL (positive = left, negative = right).
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv_sh(*this, RegBit(s), 1U);
      ScopedTempVec tv_mask(*this, RegBit(s) | RegBit(tv_sh.V()), 2U);
      ScopedTempVec tv_d(*this, RegBit(s) | RegBit(tv_sh.V()) | RegBit(tv_mask.V()), 3U);
      const VReg d = DestVec(dst, tv_d.V());

      if (instr->src2.value->type == hir::TypeName::kVec128) {
        const VReg sh_in = LoadVec(instr->src2.value, tv_sh.V());
        if (sh_in.getIdx() != tv_sh.Idx()) {
          cg.mov(tv_sh.V().b16, sh_in.b16);
        }
      } else {
        const WReg sh_w = LoadGpr32(instr->src2.value, cg.w16);
        switch (lane) {
          case hir::VecLaneType::kInt8:
          case hir::VecLaneType::kUint8:
            cg.dup(tv_sh.V().b16, sh_w);
            break;
          case hir::VecLaneType::kInt16:
          case hir::VecLaneType::kUint16:
            cg.dup(tv_sh.V().h8, sh_w);
            break;
          case hir::VecLaneType::kInt32:
          case hir::VecLaneType::kUint32:
          case hir::VecLaneType::kFloat32:
            cg.dup(tv_sh.V().s4, sh_w);
            break;
          case hir::VecLaneType::kInt64:
          case hir::VecLaneType::kUint64:
          case hir::VecLaneType::kFloat64:
            cg.dup(tv_sh.V().d2, XRegFor(sh_w.getIdx()));
            break;
        }
      }

      const bool is_right = (op != hir::Opcode::kVecShiftLeft);
      const bool is_arith = (op == hir::Opcode::kVecShiftArithRight);

      switch (lane) {
        case hir::VecLaneType::kInt8:
        case hir::VecLaneType::kUint8:
          cg.movi(tv_mask.V().b16, 7U);
          cg.and_(tv_sh.V().b16, tv_sh.V().b16, tv_mask.V().b16);
          if (is_right) {
            cg.neg(tv_sh.V().b16, tv_sh.V().b16);
          }
          if (is_arith) {
            cg.sshl(d.b16, s.b16, tv_sh.V().b16);
          } else {
            cg.ushl(d.b16, s.b16, tv_sh.V().b16);
          }
          break;
        case hir::VecLaneType::kInt16:
        case hir::VecLaneType::kUint16:
          cg.movi(tv_mask.V().h8, 15U);
          cg.and_(tv_sh.V().b16, tv_sh.V().b16, tv_mask.V().b16);
          if (is_right) {
            cg.neg(tv_sh.V().h8, tv_sh.V().h8);
          }
          if (is_arith) {
            cg.sshl(d.h8, s.h8, tv_sh.V().h8);
          } else {
            cg.ushl(d.h8, s.h8, tv_sh.V().h8);
          }
          break;
        case hir::VecLaneType::kInt32:
        case hir::VecLaneType::kUint32:
        case hir::VecLaneType::kFloat32:
          cg.movi(tv_mask.V().s4, 31U);
          cg.and_(tv_sh.V().b16, tv_sh.V().b16, tv_mask.V().b16);
          if (is_right) {
            cg.neg(tv_sh.V().s4, tv_sh.V().s4);
          }
          if (is_arith) {
            cg.sshl(d.s4, s.s4, tv_sh.V().s4);
          } else {
            cg.ushl(d.s4, s.s4, tv_sh.V().s4);
          }
          break;
        case hir::VecLaneType::kInt64:
        case hir::VecLaneType::kUint64:
        case hir::VecLaneType::kFloat64:
          EmitLoadVec128Const(tv_mask.V(), hir::Vec128::FromU64(63ULL, 63ULL));
          cg.and_(tv_sh.V().b16, tv_sh.V().b16, tv_mask.V().b16);
          if (is_right) {
            cg.neg(tv_sh.V().d2, tv_sh.V().d2);
          }
          if (is_arith) {
            cg.sshl(d.d2, s.d2, tv_sh.V().d2);
          } else {
            cg.ushl(d.d2, s.d2, tv_sh.V().d2);
          }
          break;
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecAdd:
    case hir::Opcode::kVecSub: {
      const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
      const hir::ArithFlags arith = hir::UnpackVecArithFlags(instr->flags);
      const bool sat = hir::HasArithFlag(arith, hir::ArithFlags::kSaturate);
      const bool is_add = (op == hir::Opcode::kVecAdd);
      const bool track_sat = sat && HasFlagConsumer(dst, hir::Opcode::kDidSaturate);

      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s1 = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s1), 1U);
      const VReg s2 = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
      const VReg d = DestVec(dst, tv2.V());

      if (track_sat) {
        EmitMrsFpsr(cg.x16);
        cg.and_(cg.x16, cg.x16, ~(1ULL << 27U));
        EmitMsrFpsr(cg.x16);
      }

      switch (lane) {
        case hir::VecLaneType::kInt8:
          if (sat) {
            is_add ? cg.sqadd(d.b16, s1.b16, s2.b16) : cg.sqsub(d.b16, s1.b16, s2.b16);
          } else {
            is_add ? cg.add(d.b16, s1.b16, s2.b16) : cg.sub(d.b16, s1.b16, s2.b16);
          }
          break;
        case hir::VecLaneType::kUint8:
          if (sat) {
            is_add ? cg.uqadd(d.b16, s1.b16, s2.b16) : cg.uqsub(d.b16, s1.b16, s2.b16);
          } else {
            is_add ? cg.add(d.b16, s1.b16, s2.b16) : cg.sub(d.b16, s1.b16, s2.b16);
          }
          break;
        case hir::VecLaneType::kInt16:
          if (sat) {
            is_add ? cg.sqadd(d.h8, s1.h8, s2.h8) : cg.sqsub(d.h8, s1.h8, s2.h8);
          } else {
            is_add ? cg.add(d.h8, s1.h8, s2.h8) : cg.sub(d.h8, s1.h8, s2.h8);
          }
          break;
        case hir::VecLaneType::kUint16:
          if (sat) {
            is_add ? cg.uqadd(d.h8, s1.h8, s2.h8) : cg.uqsub(d.h8, s1.h8, s2.h8);
          } else {
            is_add ? cg.add(d.h8, s1.h8, s2.h8) : cg.sub(d.h8, s1.h8, s2.h8);
          }
          break;
        case hir::VecLaneType::kInt32:
          if (sat) {
            is_add ? cg.sqadd(d.s4, s1.s4, s2.s4) : cg.sqsub(d.s4, s1.s4, s2.s4);
          } else {
            is_add ? cg.add(d.s4, s1.s4, s2.s4) : cg.sub(d.s4, s1.s4, s2.s4);
          }
          break;
        case hir::VecLaneType::kUint32:
          if (sat) {
            is_add ? cg.uqadd(d.s4, s1.s4, s2.s4) : cg.uqsub(d.s4, s1.s4, s2.s4);
          } else {
            is_add ? cg.add(d.s4, s1.s4, s2.s4) : cg.sub(d.s4, s1.s4, s2.s4);
          }
          break;
        case hir::VecLaneType::kInt64:
          if (sat) {
            is_add ? cg.sqadd(d.d2, s1.d2, s2.d2) : cg.sqsub(d.d2, s1.d2, s2.d2);
          } else {
            is_add ? cg.add(d.d2, s1.d2, s2.d2) : cg.sub(d.d2, s1.d2, s2.d2);
          }
          break;
        case hir::VecLaneType::kUint64:
          if (sat) {
            is_add ? cg.uqadd(d.d2, s1.d2, s2.d2) : cg.uqsub(d.d2, s1.d2, s2.d2);
          } else {
            is_add ? cg.add(d.d2, s1.d2, s2.d2) : cg.sub(d.d2, s1.d2, s2.d2);
          }
          break;
        case hir::VecLaneType::kFloat32:
          is_add ? cg.fadd(d.s4, s1.s4, s2.s4) : cg.fsub(d.s4, s1.s4, s2.s4);
          break;
        case hir::VecLaneType::kFloat64:
          is_add ? cg.fadd(d.d2, s1.d2, s2.d2) : cg.fsub(d.d2, s1.d2, s2.d2);
          break;
      }

      if (track_sat) {
        EmitMrsFpsr(cg.x16);
        cg.ubfx(cg.w16, cg.w16, 27U, 1U);
        StoreFlagSlot(dst, cg.w16);
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecMul: {
      const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s1 = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s1), 1U);
      const VReg s2 = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
      const VReg d = DestVec(dst, tv2.V());

      switch (lane) {
        case hir::VecLaneType::kInt8:
        case hir::VecLaneType::kUint8:
          cg.mul(d.b16, s1.b16, s2.b16);
          break;
        case hir::VecLaneType::kInt16:
        case hir::VecLaneType::kUint16:
          cg.mul(d.h8, s1.h8, s2.h8);
          break;
        case hir::VecLaneType::kInt32:
        case hir::VecLaneType::kUint32:
          cg.mul(d.s4, s1.s4, s2.s4);
          break;
        case hir::VecLaneType::kInt64:
        case hir::VecLaneType::kUint64: {
          cg.umov(cg.x16, s1.d[0]);
          cg.umov(cg.x17, s2.d[0]);
          cg.mul(cg.x16, cg.x16, cg.x17);
          cg.ins(d.d[0], cg.x16);
          cg.umov(cg.x16, s1.d[1]);
          cg.umov(cg.x17, s2.d[1]);
          cg.mul(cg.x16, cg.x16, cg.x17);
          cg.ins(d.d[1], cg.x16);
          break;
        }
        case hir::VecLaneType::kFloat32:
          cg.fmul(d.s4, s1.s4, s2.s4);
          break;
        case hir::VecLaneType::kFloat64:
          cg.fmul(d.d2, s1.d2, s2.d2);
          break;
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecMulAdd: {
      const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg a = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(a), 1U);
      const VReg b = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(a) | RegBit(b), 2U);
      const VReg c = LoadVec(instr->src3.value, tv2.V());
      ScopedTempVec tv_acc(*this, RegBit(a) | RegBit(b) | RegBit(c), 3U);

      const VReg d_pref = DestVec(dst, tv_acc.V());
      const VReg acc =
          (d_pref.getIdx() == a.getIdx() || d_pref.getIdx() == b.getIdx()) ? tv_acc.V() : d_pref;
      if (acc.getIdx() != c.getIdx()) {
        cg.mov(acc.b16, c.b16);
      }

      switch (lane) {
        case hir::VecLaneType::kInt8:
        case hir::VecLaneType::kUint8:
          cg.mla(acc.b16, a.b16, b.b16);
          break;
        case hir::VecLaneType::kInt16:
        case hir::VecLaneType::kUint16:
          cg.mla(acc.h8, a.h8, b.h8);
          break;
        case hir::VecLaneType::kInt32:
        case hir::VecLaneType::kUint32:
          cg.mla(acc.s4, a.s4, b.s4);
          break;
        case hir::VecLaneType::kFloat32:
          cg.fmla(acc.s4, a.s4, b.s4);
          break;
        case hir::VecLaneType::kFloat64:
          cg.fmla(acc.d2, a.d2, b.d2);
          break;
        default:
          return false;
      }
      CommitVec(dst, acc);
      return true;
    }

    case hir::Opcode::kVecNeg:
    case hir::Opcode::kVecAbs: {
      const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
      const bool is_neg = (op == hir::Opcode::kVecNeg);
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s), 1U);
      const VReg d = DestVec(dst, tv1.V());

      switch (lane) {
        case hir::VecLaneType::kInt8:
        case hir::VecLaneType::kUint8:
          is_neg ? cg.neg(d.b16, s.b16) : cg.abs(d.b16, s.b16);
          break;
        case hir::VecLaneType::kInt16:
        case hir::VecLaneType::kUint16:
          is_neg ? cg.neg(d.h8, s.h8) : cg.abs(d.h8, s.h8);
          break;
        case hir::VecLaneType::kInt32:
        case hir::VecLaneType::kUint32:
          is_neg ? cg.neg(d.s4, s.s4) : cg.abs(d.s4, s.s4);
          break;
        case hir::VecLaneType::kInt64:
        case hir::VecLaneType::kUint64:
          is_neg ? cg.neg(d.d2, s.d2) : cg.abs(d.d2, s.d2);
          break;
        case hir::VecLaneType::kFloat32:
          is_neg ? cg.fneg(d.s4, s.s4) : cg.fabs(d.s4, s.s4);
          break;
        case hir::VecLaneType::kFloat64:
          is_neg ? cg.fneg(d.d2, s.d2) : cg.fabs(d.d2, s.d2);
          break;
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecMin:
    case hir::Opcode::kVecMax: {
      const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
      const bool is_min = (op == hir::Opcode::kVecMin);
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s1 = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s1), 1U);
      const VReg s2 = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
      const VReg d = DestVec(dst, tv2.V());

      switch (lane) {
        case hir::VecLaneType::kInt8:
          is_min ? cg.smin(d.b16, s1.b16, s2.b16) : cg.smax(d.b16, s1.b16, s2.b16);
          break;
        case hir::VecLaneType::kUint8:
          is_min ? cg.umin(d.b16, s1.b16, s2.b16) : cg.umax(d.b16, s1.b16, s2.b16);
          break;
        case hir::VecLaneType::kInt16:
          is_min ? cg.smin(d.h8, s1.h8, s2.h8) : cg.smax(d.h8, s1.h8, s2.h8);
          break;
        case hir::VecLaneType::kUint16:
          is_min ? cg.umin(d.h8, s1.h8, s2.h8) : cg.umax(d.h8, s1.h8, s2.h8);
          break;
        case hir::VecLaneType::kInt32:
          is_min ? cg.smin(d.s4, s1.s4, s2.s4) : cg.smax(d.s4, s1.s4, s2.s4);
          break;
        case hir::VecLaneType::kUint32:
          is_min ? cg.umin(d.s4, s1.s4, s2.s4) : cg.umax(d.s4, s1.s4, s2.s4);
          break;
        case hir::VecLaneType::kInt64:
        case hir::VecLaneType::kUint64: {
          ScopedTempVec tv_m(*this, RegBit(s1) | RegBit(s2) | RegBit(d), 3U);
          if (lane == hir::VecLaneType::kInt64) {
            cg.cmgt(tv_m.V().d2, s1.d2, s2.d2);
          } else {
            cg.cmhi(tv_m.V().d2, s1.d2, s2.d2);
          }
          if (is_min) {
            cg.bsl(tv_m.V().b16, s2.b16, s1.b16);
          } else {
            cg.bsl(tv_m.V().b16, s1.b16, s2.b16);
          }
          if (d.getIdx() != tv_m.Idx()) {
            cg.mov(d.b16, tv_m.V().b16);
          }
          break;
        }
        case hir::VecLaneType::kFloat32:
          is_min ? cg.fminnm(d.s4, s1.s4, s2.s4) : cg.fmaxnm(d.s4, s1.s4, s2.s4);
          break;
        case hir::VecLaneType::kFloat64:
          is_min ? cg.fminnm(d.d2, s1.d2, s2.d2) : cg.fmaxnm(d.d2, s1.d2, s2.d2);
          break;
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecAnd:
    case hir::Opcode::kVecAndNot:
    case hir::Opcode::kVecOr:
    case hir::Opcode::kVecXor: {
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s1 = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s1), 1U);
      const VReg s2 = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
      const VReg d = DestVec(dst, tv2.V());

      if (op == hir::Opcode::kVecAnd) {
        cg.and_(d.b16, s1.b16, s2.b16);
      } else if (op == hir::Opcode::kVecAndNot) {
        cg.bic(d.b16, s1.b16, s2.b16);
      } else if (op == hir::Opcode::kVecOr) {
        cg.orr(d.b16, s1.b16, s2.b16);
      } else {
        cg.eor(d.b16, s1.b16, s2.b16);
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecNot: {
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s), 1U);
      const VReg d = DestVec(dst, tv1.V());
      cg.not_(d.b16, s.b16);
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecSelect: {
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg mask = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(mask), 1U);
      const VReg tval = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(mask) | RegBit(tval), 2U);
      const VReg fval = LoadVec(instr->src3.value, tv2.V());
      ScopedTempVec tv_d(*this, RegBit(mask) | RegBit(tval) | RegBit(fval), 3U);

      const VReg d_pref = DestVec(dst, tv_d.V());
      const VReg out = (d_pref.getIdx() == tval.getIdx() || d_pref.getIdx() == fval.getIdx())
                           ? tv_d.V()
                           : d_pref;
      if (out.getIdx() != mask.getIdx()) {
        cg.mov(out.b16, mask.b16);
      }
      cg.bsl(out.b16, tval.b16, fval.b16);
      CommitVec(dst, out);
      return true;
    }

    case hir::Opcode::kVecCompareEq:
    case hir::Opcode::kVecCompareGt:
    case hir::Opcode::kVecCompareGe: {
      const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s1 = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s1), 1U);
      const VReg s2 = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
      const VReg d = DestVec(dst, tv2.V());

      if (op == hir::Opcode::kVecCompareEq) {
        switch (lane) {
          case hir::VecLaneType::kInt8:
          case hir::VecLaneType::kUint8:
            cg.cmeq(d.b16, s1.b16, s2.b16);
            break;
          case hir::VecLaneType::kInt16:
          case hir::VecLaneType::kUint16:
            cg.cmeq(d.h8, s1.h8, s2.h8);
            break;
          case hir::VecLaneType::kInt32:
          case hir::VecLaneType::kUint32:
            cg.cmeq(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kInt64:
          case hir::VecLaneType::kUint64:
            cg.cmeq(d.d2, s1.d2, s2.d2);
            break;
          case hir::VecLaneType::kFloat32:
            cg.fcmeq(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kFloat64:
            cg.fcmeq(d.d2, s1.d2, s2.d2);
            break;
        }
      } else if (op == hir::Opcode::kVecCompareGt) {
        switch (lane) {
          case hir::VecLaneType::kInt8:
            cg.cmgt(d.b16, s1.b16, s2.b16);
            break;
          case hir::VecLaneType::kUint8:
            cg.cmhi(d.b16, s1.b16, s2.b16);
            break;
          case hir::VecLaneType::kInt16:
            cg.cmgt(d.h8, s1.h8, s2.h8);
            break;
          case hir::VecLaneType::kUint16:
            cg.cmhi(d.h8, s1.h8, s2.h8);
            break;
          case hir::VecLaneType::kInt32:
            cg.cmgt(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kUint32:
            cg.cmhi(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kInt64:
            cg.cmgt(d.d2, s1.d2, s2.d2);
            break;
          case hir::VecLaneType::kUint64:
            cg.cmhi(d.d2, s1.d2, s2.d2);
            break;
          case hir::VecLaneType::kFloat32:
            cg.fcmgt(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kFloat64:
            cg.fcmgt(d.d2, s1.d2, s2.d2);
            break;
        }
      } else {  // kVecCompareGe
        switch (lane) {
          case hir::VecLaneType::kInt8:
            cg.cmge(d.b16, s1.b16, s2.b16);
            break;
          case hir::VecLaneType::kUint8:
            cg.cmhs(d.b16, s1.b16, s2.b16);
            break;
          case hir::VecLaneType::kInt16:
            cg.cmge(d.h8, s1.h8, s2.h8);
            break;
          case hir::VecLaneType::kUint16:
            cg.cmhs(d.h8, s1.h8, s2.h8);
            break;
          case hir::VecLaneType::kInt32:
            cg.cmge(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kUint32:
            cg.cmhs(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kInt64:
            cg.cmge(d.d2, s1.d2, s2.d2);
            break;
          case hir::VecLaneType::kUint64:
            cg.cmhs(d.d2, s1.d2, s2.d2);
            break;
          case hir::VecLaneType::kFloat32:
            cg.fcmge(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kFloat64:
            cg.fcmge(d.d2, s1.d2, s2.d2);
            break;
        }
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecCompareCr6: {
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg m = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(m), 1U);
      const WReg d = DestGpr32(dst, cg.w17);

      cg.uminv(BReg(tv1.Idx()), m.b16);
      cg.umov(cg.w16, tv1.V().b[0]);
      cg.cmp(cg.w16, 0xFFU);
      cg.cset(d, EQ);
      cg.lsl(d, d, 3U);

      cg.umaxv(BReg(tv1.Idx()), m.b16);
      cg.umov(cg.w16, tv1.V().b[0]);
      cg.cmp(cg.w16, 0U);
      cg.cset(cg.w16, EQ);
      cg.orr(d, d, cg.w16, LSL, 1U);
      CommitGpr32(dst, d);
      return true;
    }

    case hir::Opcode::kVecDotProduct3:
    case hir::Opcode::kVecDotProduct4: {
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg a = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(a), 1U);
      const VReg b = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(a) | RegBit(b), 2U);
      const VReg d = DestVec(dst, tv2.V());

      cg.fmul(d.s4, a.s4, b.s4);
      if (op == hir::Opcode::kVecDotProduct3) {
        cg.ins(d.s[3], cg.wzr);
      }
      // Two FADDP passes broadcast (x+y)+(z+w) identically into all 4 lanes of d.s4!
      cg.faddp(d.s4, d.s4, d.s4);
      cg.faddp(d.s4, d.s4, d.s4);
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecFloor:
    case hir::Opcode::kVecCeil:
    case hir::Opcode::kVecTrunc:
    case hir::Opcode::kVecRound: {
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s), 1U);
      const VReg d = DestVec(dst, tv1.V());

      switch (op) {
        case hir::Opcode::kVecFloor:
          cg.frintm(d.s4, s.s4);
          break;
        case hir::Opcode::kVecCeil:
          cg.frintp(d.s4, s.s4);
          break;
        case hir::Opcode::kVecTrunc:
          cg.frintz(d.s4, s.s4);
          break;
        case hir::Opcode::kVecRound:
          cg.frintn(d.s4, s.s4);
          break;
        default:
          break;
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecRecip:
    case hir::Opcode::kVecRsqrt: {
      const bool is_recip = (op == hir::Opcode::kVecRecip);
      if (features_.feat_rpres && features_.feat_afp) {
        // [CPU-NEW-04]: Non-Java mode (VSCR.NJ == 1, 99.99% of titles) already has FPCR.AH=1 from
        // EmitSyncVmxFpcr -> 1-op 12-bit FRECPE/FRSQRTE with ZERO MRS/MSR FPCR! In Java mode
        // (VSCR.NJ == 0, FPCR.AH == 0), fall through into 1-step FRECPS/FRSQRTS NR refinement!
        Label done_rpres;
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(s), 1U);
        const VReg d_pref = DestVec(dst, tv1.V());
        const VReg d = (d_pref.getIdx() == s.getIdx()) ? tv1.V() : d_pref;
        ScopedTempVec tv_nr(*this, RegBit(s) | RegBit(d), 2U);
        const VReg nr_v = tv_nr.V();

        if (is_recip) {
          cg.frecpe(d.s4, s.s4);
        } else {
          cg.frsqrte(d.s4, s.s4);
        }
        cg.ldr(cg.w16, ptr(cg.x19, static_cast<std::uint32_t>(ppc::OffsetOfVscr())));
        cg.tbnz(cg.w16, 16U, done_rpres);
        if (is_recip) {
          cg.frecps(nr_v.s4, s.s4, d.s4);
          cg.fmul(d.s4, d.s4, nr_v.s4);
        } else {
          cg.fmul(nr_v.s4, d.s4, d.s4);
          cg.frsqrts(nr_v.s4, s.s4, nr_v.s4);
          cg.fmul(d.s4, d.s4, nr_v.s4);
        }
        cg.L(done_rpres);

        CommitVec(dst, d);
        return true;
      }

      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s), 1U);
      const VReg d = DestVec(dst, tv1.V());
      ScopedTempVec tv_one(*this, RegBit(s) | RegBit(d), 2U);
      EmitLoadVec128Const(tv_one.V(), hir::Vec128::SplatF32(1.0F));
      if (is_recip) {
        cg.fdiv(d.s4, tv_one.V().s4, s.s4);
      } else {
        cg.fsqrt(d.s4, s.s4);
        cg.fdiv(d.s4, tv_one.V().s4, d.s4);
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecLog2:
    case hir::Opcode::kVecExp2: {
      if (ModuleHasVmxFp()) {
        EnsureFpcrMode(FpcrMode::kScalar);
      }
      const LiveSaveState live = ComputeLiveAcross(instr, /*is_cpp_helper=*/true);
      {
        ScopedTempVec tv_src(*this, 0U, 0U);
        const VReg s = LoadVec(instr->src1.value, tv_src.V());
        EmitStoreStack128(QRegFor(s.getIdx()), helper_vec_arg_offset_);
      }
      EmitSaveLiveRegs(live);

      cg.mov(cg.x0, cg.x19);
      EmitAddImmSafe(cg.x1, cg.sp, static_cast<std::int64_t>(helper_vec_arg_offset_));
      EmitAddImmSafe(cg.x2, cg.sp, static_cast<std::int64_t>(helper_vec_arg_offset_) + 16);
      cg.mov(cg.w3, features_.feat_afp ? 1U : 0U);
      policy_.EmitLoadHelperAddr(
          *this, 16U,
          op == hir::Opcode::kVecLog2 ? LowererHelperId::kVecLog2Fn : LowererHelperId::kVecExp2Fn);
      cg.blr(cg.x16);

      EmitRestoreLiveRegs(live);
      ScopedTempVec tv_d(*this, 0U, 2U);
      const VReg d = DestVec(dst, tv_d.V());
      EmitLoadStack128(QRegFor(d.getIdx()), helper_vec_arg_offset_ + 16);
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecConvertI2F:
    case hir::Opcode::kVecConvertF2I: {
      const hir::ArithFlags arith = hir::UnpackVecArithFlags(instr->flags);
      const std::uint8_t shift = hir::UnpackVecConvertShift(instr->flags);
      const bool is_u = hir::HasArithFlag(arith, hir::ArithFlags::kUnsigned);
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s), 1U);
      const VReg d = DestVec(dst, tv1.V());

      if (op == hir::Opcode::kVecConvertI2F) {
        if (shift > 0U && shift <= 32U) {
          is_u ? cg.ucvtf(d.s4, s.s4, shift) : cg.scvtf(d.s4, s.s4, shift);
        } else {
          is_u ? cg.ucvtf(d.s4, s.s4) : cg.scvtf(d.s4, s.s4);
        }
      } else {
        if (shift > 0U && shift <= 32U) {
          is_u ? cg.fcvtzu(d.s4, s.s4, shift) : cg.fcvtzs(d.s4, s.s4, shift);
        } else {
          is_u ? cg.fcvtzu(d.s4, s.s4) : cg.fcvtzs(d.s4, s.s4);
        }
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kVecPack: {
      const auto pack_type = static_cast<hir::PackType>(instr->flags & 0xFFU);
      const bool track_sat = HasFlagConsumer(dst, hir::Opcode::kDidSaturate);

      if (pack_type == hir::PackType::kInt8Saturate || pack_type == hir::PackType::kUint8Saturate ||
          pack_type == hir::PackType::kInt16Saturate ||
          pack_type == hir::PackType::kUint16Saturate || pack_type == hir::PackType::kUint8Wrap ||
          pack_type == hir::PackType::kUint16Wrap) {
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s1 = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(s1), 1U);
        const VReg s2 = LoadVec(instr->src2.value, tv1.V());
        ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
        const VReg d_pref = DestVec(dst, tv2.V());
        const VReg d = (d_pref.getIdx() == s2.getIdx()) ? tv2.V() : d_pref;

        if (track_sat) {
          EmitMrsFpsr(cg.x16);
          cg.and_(cg.x16, cg.x16, ~(1ULL << 27U));
          EmitMsrFpsr(cg.x16);
        }

        switch (pack_type) {
          case hir::PackType::kInt8Saturate:
            cg.sqxtn(d.b8, s1.h8);
            cg.sqxtn2(d.b16, s2.h8);
            break;
          case hir::PackType::kUint8Saturate:
            cg.sqxtun(d.b8, s1.h8);
            cg.sqxtun2(d.b16, s2.h8);
            break;
          case hir::PackType::kInt16Saturate:
            cg.sqxtn(d.h4, s1.s4);
            cg.sqxtn2(d.h8, s2.s4);
            break;
          case hir::PackType::kUint16Saturate:
            cg.sqxtun(d.h4, s1.s4);
            cg.sqxtun2(d.h8, s2.s4);
            break;
          case hir::PackType::kUint8Wrap:
            cg.xtn(d.b8, s1.h8);
            cg.xtn2(d.b16, s2.h8);
            break;
          case hir::PackType::kUint16Wrap:
            cg.xtn(d.h4, s1.s4);
            cg.xtn2(d.h8, s2.s4);
            break;
          default:
            break;
        }

        if (track_sat) {
          EmitMrsFpsr(cg.x16);
          cg.ubfx(cg.w16, cg.w16, 27U, 1U);
          StoreFlagSlot(dst, cg.w16);
        }
        CommitVec(dst, d);
        return true;
      }

      // CPU-OPT-9: Inline NEON Xenon VMX128 vpkd3d128 D3D vertex packing formats!
      // Pure-integer bit-exact 3.0f-biased clamping (FPCR-independent) + ZERO C++ helper calls!
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s1 = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s1), 1U);
      const VReg s2 = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
      ScopedTempVec tv3(*this, RegBit(s1) | RegBit(s2) | RegBit(tv2.V()), 3U);

      auto emit_clamp_u32 = [&](const VReg& out_v, const VReg& in_v, const VReg& tmp_v,
                                std::uint32_t bit_width) {
        const std::uint32_t mask = (1U << bit_width) - 1U;
        EmitLoadImm32(cg.w16, detail::k_xenon_d3d_bias3_bits);
        cg.dup(tmp_v.s4, cg.w16);
        cg.sub(out_v.s4, in_v.s4, tmp_v.s4);
        EmitLoadImm32(cg.w16, 0x7F800000U - detail::k_xenon_d3d_bias3_bits);
        cg.dup(tmp_v.s4, cg.w16);
        cg.cmhs(tmp_v.s4, tmp_v.s4, out_v.s4);
        cg.and_(out_v.b16, out_v.b16, tmp_v.b16);
        EmitLoadImm32(cg.w16, mask);
        cg.dup(tmp_v.s4, cg.w16);
        cg.umin(out_v.s4, out_v.s4, tmp_v.s4);
      };

      auto emit_clamp_s32 = [&](const VReg& out_v, const VReg& in_v, const VReg& tmp_v,
                                std::uint32_t bit_width) {
        const std::uint32_t mask = (1U << bit_width) - 1U;
        const std::uint32_t half = 1U << (bit_width - 1U);
        const std::uint32_t min_u = detail::k_xenon_d3d_bias3_bits - half;
        EmitLoadImm32(cg.w16, min_u);
        cg.dup(tmp_v.s4, cg.w16);
        cg.sub(out_v.s4, in_v.s4, tmp_v.s4);
        EmitLoadImm32(cg.w16, 0x7F800000U - min_u);
        cg.dup(tmp_v.s4, cg.w16);
        cg.cmhs(tmp_v.s4, tmp_v.s4, out_v.s4);
        cg.and_(out_v.b16, out_v.b16, tmp_v.b16);
        EmitLoadImm32(cg.w16, mask);
        cg.dup(tmp_v.s4, cg.w16);
        cg.umin(out_v.s4, out_v.s4, tmp_v.s4);
        EmitLoadImm32(cg.w16, half);
        cg.dup(tmp_v.s4, cg.w16);
        cg.add(out_v.s4, out_v.s4, tmp_v.s4);
        EmitLoadImm32(cg.w16, mask);
        cg.dup(tmp_v.s4, cg.w16);
        cg.and_(out_v.b16, out_v.b16, tmp_v.b16);
      };

      switch (pack_type) {
        case hir::PackType::kFloat16_2:
        case hir::PackType::kFloat16_4: {
          cg.fcmeq(tv2.V().s4, s1.s4, s1.s4);
          cg.and_(tv2.V().b16, s1.b16, tv2.V().b16);
          EmitLoadImm32(cg.w16, 0x477FE000U);  // +65504.0f
          cg.dup(tv3.V().s4, cg.w16);
          cg.fmin(tv2.V().s4, tv2.V().s4, tv3.V().s4);
          EmitLoadImm32(cg.w16, 0xC77FE000U);  // -65504.0f
          cg.dup(tv3.V().s4, cg.w16);
          cg.fmax(tv2.V().s4, tv2.V().s4, tv3.V().s4);
          cg.fcvtn(tv2.V().h4, tv2.V().s4);
          cg.rev32(tv2.V().h4, tv2.V().h4);
          const VReg d = DestVec(dst, tv3.V());
          if (d.getIdx() != s2.getIdx()) {
            cg.mov(d.b16, s2.b16);
          }
          if (pack_type == hir::PackType::kFloat16_2) {
            cg.ins(d.s[3], tv2.V().s[0]);
          } else {
            cg.ins(d.d[1], tv2.V().d[0]);
          }
          CommitVec(dst, d);
          break;
        }
        case hir::PackType::kD3dColor: {
          emit_clamp_u32(tv2.V(), s1, tv3.V(), 8U);
          cg.umov(cg.w17, tv2.V().s[2]);  // B
          cg.umov(cg.w16, tv2.V().s[1]);  // G
          cg.bfi(cg.w17, cg.w16, 8U, 8U);
          cg.umov(cg.w16, tv2.V().s[0]);  // R
          cg.bfi(cg.w17, cg.w16, 16U, 8U);
          cg.umov(cg.w16, tv2.V().s[3]);  // A
          cg.bfi(cg.w17, cg.w16, 24U, 8U);
          const VReg d = DestVec(dst, tv3.V());
          if (d.getIdx() != s2.getIdx()) {
            cg.mov(d.b16, s2.b16);
          }
          cg.ins(d.s[3], cg.w17);
          CommitVec(dst, d);
          break;
        }
        case hir::PackType::kShort2:
        case hir::PackType::kShort4: {
          emit_clamp_s32(tv2.V(), s1, tv3.V(), 16U);
          cg.xtn(tv2.V().h4, tv2.V().s4);
          cg.rev32(tv2.V().h4, tv2.V().h4);
          const VReg d = DestVec(dst, tv3.V());
          if (d.getIdx() != s2.getIdx()) {
            cg.mov(d.b16, s2.b16);
          }
          if (pack_type == hir::PackType::kShort2) {
            cg.ins(d.s[3], tv2.V().s[0]);
          } else {
            cg.ins(d.d[1], tv2.V().d[0]);
          }
          CommitVec(dst, d);
          break;
        }
        case hir::PackType::kUShort2:
        case hir::PackType::kUShort4: {
          emit_clamp_u32(tv2.V(), s1, tv3.V(), 16U);
          cg.xtn(tv2.V().h4, tv2.V().s4);
          cg.rev32(tv2.V().h4, tv2.V().h4);
          const VReg d = DestVec(dst, tv3.V());
          if (d.getIdx() != s2.getIdx()) {
            cg.mov(d.b16, s2.b16);
          }
          if (pack_type == hir::PackType::kUShort2) {
            cg.ins(d.s[3], tv2.V().s[0]);
          } else {
            cg.ins(d.d[1], tv2.V().d[0]);
          }
          CommitVec(dst, d);
          break;
        }
        case hir::PackType::kUint2101010:
        case hir::PackType::kSint2101010: {
          if (pack_type == hir::PackType::kUint2101010) {
            emit_clamp_u32(tv2.V(), s1, tv3.V(), 10U);
          } else {
            emit_clamp_s32(tv2.V(), s1, tv3.V(), 10U);
          }
          ScopedTempGpr t_pack(*this, 0U, 0U);
          cg.umov(cg.w16, s1.s[3]);
          EmitLoadImm32(cg.w17, detail::k_xenon_d3d_bias3_bits);
          cg.sub(cg.w16, cg.w16, cg.w17);
          EmitLoadImm32(cg.w17, 0x7F800000U - detail::k_xenon_d3d_bias3_bits);
          cg.cmp(cg.w16, cg.w17);
          cg.csel(cg.w16, cg.w16, cg.wzr, LS);
          cg.cmp(cg.w16, 3U);
          cg.movz(cg.w17, 3U);
          cg.csel(t_pack.W(), cg.w16, cg.w17, LO);
          cg.lsl(t_pack.W(), t_pack.W(), 30U);

          cg.umov(cg.w16, tv2.V().s[0]);
          cg.bfi(t_pack.W(), cg.w16, 0U, 10U);
          cg.umov(cg.w16, tv2.V().s[1]);
          cg.bfi(t_pack.W(), cg.w16, 10U, 10U);
          cg.umov(cg.w16, tv2.V().s[2]);
          cg.bfi(t_pack.W(), cg.w16, 20U, 10U);

          const VReg d = DestVec(dst, tv3.V());
          if (d.getIdx() != s2.getIdx()) {
            cg.mov(d.b16, s2.b16);
          }
          cg.ins(d.s[3], t_pack.W());
          CommitVec(dst, d);
          break;
        }
        default: {
          const VReg d = DestVec(dst, tv3.V());
          if (d.getIdx() != s1.getIdx()) {
            cg.mov(d.b16, s1.b16);
          }
          CommitVec(dst, d);
          break;
        }
      }

      if (track_sat) {
        cg.movz(cg.w16, 0U);
        StoreFlagSlot(dst, cg.w16);
      }
      return true;
    }

    case hir::Opcode::kVecUnpack: {
      const auto pack_type = static_cast<hir::PackType>(instr->flags & 0xFFU);

      // CPU-OPT-9: Inline NEON lowering for ALL VMX128 & D3D vupkd3d128 unpack formats!
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s), 1U);
      ScopedTempVec tv_bias(*this, RegBit(s) | RegBit(tv1.V()), 2U);
      const VReg d = DestVec(dst, tv1.V());

      switch (pack_type) {
        case hir::PackType::kSbyteHi:
          cg.sxtl(d.h8, s.b8);
          break;
        case hir::PackType::kSbyteLo:
          cg.sxtl2(d.h8, s.b16);
          break;
        case hir::PackType::kShortHi:
          cg.sxtl(d.s4, s.h4);
          break;
        case hir::PackType::kShortLo:
          cg.sxtl2(d.s4, s.h8);
          break;
        case hir::PackType::kFloat16_4:
          cg.rev32(d.h8, s.h8);
          cg.fcvtl2(d.s4, d.h8);
          break;
        case hir::PackType::kFloat16_2:
          cg.dup(d.s4, s.s[3]);
          cg.rev32(d.h4, d.h4);
          cg.fcvtl(d.s4, d.h4);
          cg.ins(d.s[2], cg.wzr);
          EmitLoadImm32(cg.w16, detail::k_xenon_d3d_bias1_bits);
          cg.ins(d.s[3], cg.w16);
          break;
        case hir::PackType::kD3dColor:
          // Unpack ARGB8888 word 3 (LE bytes [12=B, 13=G, 14=R, 15=A]) into 1.0f-biased RGBA!
          EmitLoadVec128Const(
              tv_bias.V(), hir::Vec128::FromBytes({14, 0x80, 0x80, 0x80, 13, 0x80, 0x80, 0x80, 12,
                                                   0x80, 0x80, 0x80, 15, 0x80, 0x80, 0x80}));
          cg.tbl(d.b16, s.b16, 1U, tv_bias.V().b16);
          EmitLoadImm32(cg.w16, detail::k_xenon_d3d_bias1_bits);
          cg.dup(tv_bias.V().s4, cg.w16);
          cg.orr(d.b16, d.b16, tv_bias.V().b16);
          break;
        case hir::PackType::kUShort4:
          cg.rev32(d.h8, s.h8);
          cg.uxtl2(d.s4, d.h8);
          EmitLoadImm32(cg.w16, detail::k_xenon_d3d_bias1_bits);
          cg.dup(tv_bias.V().s4, cg.w16);
          cg.orr(d.b16, d.b16, tv_bias.V().b16);
          break;
        case hir::PackType::kUShort2:
          cg.dup(d.s4, s.s[3]);
          cg.rev32(d.h4, d.h4);
          cg.uxtl(d.s4, d.h4);
          EmitLoadImm32(cg.w16, detail::k_xenon_d3d_bias1_bits);
          cg.dup(tv_bias.V().s4, cg.w16);
          cg.orr(d.b16, d.b16, tv_bias.V().b16);
          cg.ins(d.s[2], cg.wzr);
          cg.ins(d.s[3], cg.w16);
          break;
        case hir::PackType::kShort4:
          cg.rev32(d.h8, s.h8);
          cg.sxtl2(d.s4, d.h8);
          EmitLoadImm32(cg.w16, detail::k_xenon_d3d_bias3_bits);
          cg.dup(tv_bias.V().s4, cg.w16);
          cg.add(d.s4, d.s4, tv_bias.V().s4);
          break;
        case hir::PackType::kShort2:
          cg.dup(d.s4, s.s[3]);
          cg.rev32(d.h4, d.h4);
          cg.sxtl(d.s4, d.h4);
          EmitLoadImm32(cg.w16, detail::k_xenon_d3d_bias3_bits);
          cg.dup(tv_bias.V().s4, cg.w16);
          cg.add(d.s4, d.s4, tv_bias.V().s4);
          cg.ins(d.s[2], cg.wzr);
          EmitLoadImm32(cg.w16, detail::k_xenon_d3d_bias1_bits);
          cg.ins(d.s[3], cg.w16);
          break;
        case hir::PackType::kUint2101010:
          cg.umov(cg.w17, s.s[3]);
          cg.and_(cg.w16, cg.w17, 0x3FFU);
          EmitOrrImmSafe(cg.w16, cg.w16, detail::k_xenon_d3d_bias1_bits);
          cg.ins(d.s[0], cg.w16);
          cg.ubfx(cg.w16, cg.w17, 10U, 10U);
          EmitOrrImmSafe(cg.w16, cg.w16, detail::k_xenon_d3d_bias1_bits);
          cg.ins(d.s[1], cg.w16);
          cg.ubfx(cg.w16, cg.w17, 20U, 10U);
          EmitOrrImmSafe(cg.w16, cg.w16, detail::k_xenon_d3d_bias1_bits);
          cg.ins(d.s[2], cg.w16);
          cg.lsr(cg.w16, cg.w17, 30U);
          EmitOrrImmSafe(cg.w16, cg.w16, detail::k_xenon_d3d_bias1_bits);
          cg.ins(d.s[3], cg.w16);
          break;
        case hir::PackType::kSint2101010: {
          ScopedTempGpr t_bias(*this, 0U, 0U);
          cg.umov(cg.w17, s.s[3]);
          EmitLoadImm32(t_bias.W(), detail::k_xenon_d3d_bias3_bits);
          cg.sbfx(cg.w16, cg.w17, 0U, 10U);
          cg.add(cg.w16, cg.w16, t_bias.W());
          cg.ins(d.s[0], cg.w16);
          cg.sbfx(cg.w16, cg.w17, 10U, 10U);
          cg.add(cg.w16, cg.w16, t_bias.W());
          cg.ins(d.s[1], cg.w16);
          cg.sbfx(cg.w16, cg.w17, 20U, 10U);
          cg.add(cg.w16, cg.w16, t_bias.W());
          cg.ins(d.s[2], cg.w16);
          cg.lsr(cg.w16, cg.w17, 30U);
          EmitOrrImmSafe(cg.w16, cg.w16, detail::k_xenon_d3d_bias1_bits);
          cg.ins(d.s[3], cg.w16);
          break;
        }
        default:
          if (d.getIdx() != s.getIdx()) {
            cg.mov(d.b16, s.b16);
          }
          break;
      }
      CommitVec(dst, d);
      return true;
    }

    default:
      return false;
  }
}

}  // namespace xello::cpu::a64
