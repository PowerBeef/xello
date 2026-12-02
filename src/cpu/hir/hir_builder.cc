// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/hir/hir_builder.h"

namespace xello::cpu::hir {

HIRBuilder::HIRBuilder(std::size_t arena_chunk_size)
    : owned_module_(arena_chunk_size), module_(&owned_module_) {}

HIRBuilder::HIRBuilder(HIRModule& external_module) : owned_module_(0U), module_(&external_module) {}

void HIRBuilder::Reset() noexcept {
  module_->Reset();
  current_block_ = nullptr;
  current_guest_pc_ = 0U;
}

void HIRBuilder::EnsureCurrentBlock() {
  if (current_block_ == nullptr) {
    current_block_ = module_->AllocBlock();
    current_block_->guest_pc_start = current_guest_pc_;
    current_block_->guest_pc_end = current_guest_pc_;
    module_->AppendBlock(current_block_);
  }
}

void HIRBuilder::EndCurrentBlock() noexcept {
  if (current_block_ != nullptr) {
    current_block_->guest_pc_end = current_guest_pc_;
    current_block_ = nullptr;
  }
}

HIRLabel* HIRBuilder::NewLabel(std::string_view name) {
  return module_->AllocLabel(name, current_guest_pc_);
}

void HIRBuilder::MarkLabel(HIRLabel* label) {
  if (label == nullptr) {
    return;
  }
  // Start a new basic block if the current block already contains instructions.
  if (current_block_ != nullptr && !current_block_->Empty()) {
    EndCurrentBlock();
  }
  EnsureCurrentBlock();
  current_block_->AppendLabel(label);
  if (label->guest_pc == 0U) {
    label->guest_pc = current_guest_pc_;
  }
}

void HIRBuilder::Finalize() noexcept {
  if (current_block_ != nullptr) {
    current_block_->guest_pc_end = current_guest_pc_;
  }
  module_->RenumberBlocks();
}

HIRInstr* HIRBuilder::Emit(Opcode opcode, std::uint16_t flags) {
  EnsureCurrentBlock();
  HIRInstr* instr = module_->AllocInstr(opcode, flags, current_guest_pc_);
  current_block_->AppendInstr(instr);
  current_block_->guest_pc_end = current_guest_pc_;
  return instr;
}

HIRValue* HIRBuilder::EmitUnary(Opcode opcode, TypeName dest_type, HIRValue* src,
                                std::uint16_t flags) {
  HIRInstr* instr = Emit(opcode, flags);
  HIRValue* dest = module_->AllocValue(dest_type);
  dest->def = instr;
  instr->dest = dest;
  instr->SetSrc1(src);
  return dest;
}

HIRValue* HIRBuilder::EmitBinary(Opcode opcode, TypeName dest_type, HIRValue* lhs, HIRValue* rhs,
                                 std::uint16_t flags) {
  HIRInstr* instr = Emit(opcode, flags);
  HIRValue* dest = module_->AllocValue(dest_type);
  dest->def = instr;
  instr->dest = dest;
  instr->SetSrc1(lhs);
  instr->SetSrc2(rhs);
  return dest;
}

HIRValue* HIRBuilder::EmitTernary(Opcode opcode, TypeName dest_type, HIRValue* s1, HIRValue* s2,
                                  HIRValue* s3, std::uint16_t flags) {
  HIRInstr* instr = Emit(opcode, flags);
  HIRValue* dest = module_->AllocValue(dest_type);
  dest->def = instr;
  instr->dest = dest;
  instr->SetSrc1(s1);
  instr->SetSrc2(s2);
  instr->SetSrc3(s3);
  return dest;
}

// ============================================================================
// Constants
// ============================================================================

HIRValue* HIRBuilder::LoadConstantInt8(std::int8_t v) {
  return module_->CreateConstantInt8(v);
}

HIRValue* HIRBuilder::LoadConstantUint8(std::uint8_t v) {
  return module_->CreateConstantUint8(v);
}

HIRValue* HIRBuilder::LoadConstantInt16(std::int16_t v) {
  return module_->CreateConstantInt16(v);
}

HIRValue* HIRBuilder::LoadConstantUint16(std::uint16_t v) {
  return module_->CreateConstantUint16(v);
}

HIRValue* HIRBuilder::LoadConstantInt32(std::int32_t v) {
  return module_->CreateConstantInt32(v);
}

HIRValue* HIRBuilder::LoadConstantUint32(std::uint32_t v) {
  return module_->CreateConstantUint32(v);
}

HIRValue* HIRBuilder::LoadConstantInt64(std::int64_t v) {
  return module_->CreateConstantInt64(v);
}

HIRValue* HIRBuilder::LoadConstantUint64(std::uint64_t v) {
  return module_->CreateConstantUint64(v);
}

HIRValue* HIRBuilder::LoadConstantFloat32(float v) {
  return module_->CreateConstantFloat32(v);
}

HIRValue* HIRBuilder::LoadConstantFloat64(double v) {
  return module_->CreateConstantFloat64(v);
}

HIRValue* HIRBuilder::LoadConstantVec128(const Vec128& v) {
  return module_->CreateConstantVec128(v);
}

HIRValue* HIRBuilder::LoadZero(TypeName type) {
  return module_->CreateConstantZero(type);
}

// ============================================================================
// Constants & Conversions
// ============================================================================

void HIRBuilder::Comment(std::string_view text) {
  HIRInstr* instr = Emit(Opcode::kComment);
  instr->src1.string_value = module_->Arena().CopyString(text);
}

void HIRBuilder::Nop() {
  (void)Emit(Opcode::kNop);
}

HIRValue* HIRBuilder::Assign(HIRValue* value) {
  return EmitUnary(Opcode::kAssign, value->type, value);
}

HIRValue* HIRBuilder::Cast(HIRValue* value, TypeName target_type) {
  return EmitUnary(Opcode::kCast, target_type, value);
}

HIRValue* HIRBuilder::ZeroExtend(HIRValue* value, TypeName target_type) {
  return EmitUnary(Opcode::kZeroExtend, target_type, value);
}

HIRValue* HIRBuilder::SignExtend(HIRValue* value, TypeName target_type) {
  return EmitUnary(Opcode::kSignExtend, target_type, value);
}

HIRValue* HIRBuilder::Truncate(HIRValue* value, TypeName target_type) {
  return EmitUnary(Opcode::kTruncate, target_type, value);
}

HIRValue* HIRBuilder::Convert(HIRValue* value, TypeName target_type, RoundingMode rounding,
                              ConvertFlags flags) {
  return EmitUnary(Opcode::kConvert, target_type, value, PackConvertFlags(rounding, flags));
}

HIRValue* HIRBuilder::Round(HIRValue* value, RoundingMode rounding) {
  return EmitUnary(Opcode::kRound, value->type, value, static_cast<std::uint16_t>(rounding));
}

HIRValue* HIRBuilder::ByteSwap(HIRValue* value) {
  return EmitUnary(Opcode::kByteSwap, value->type, value);
}

// ============================================================================
// Integer ALU & Bit Ops
// ============================================================================

HIRValue* HIRBuilder::Add(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kAdd, lhs->type, lhs, rhs);
}

HIRValue* HIRBuilder::AddWithCarry(HIRValue* lhs, HIRValue* rhs, HIRValue* carry_in) {
  return EmitTernary(Opcode::kAddWithCarry, lhs->type, lhs, rhs, carry_in);
}

HIRValue* HIRBuilder::Sub(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kSub, lhs->type, lhs, rhs);
}

HIRValue* HIRBuilder::Mul(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kMul, lhs->type, lhs, rhs);
}

HIRValue* HIRBuilder::MulHi(HIRValue* lhs, HIRValue* rhs, bool is_unsigned) {
  const auto flags =
      static_cast<std::uint16_t>(is_unsigned ? ArithFlags::kUnsigned : ArithFlags::kNone);
  return EmitBinary(Opcode::kMulHi, lhs->type, lhs, rhs, flags);
}

HIRValue* HIRBuilder::Div(HIRValue* lhs, HIRValue* rhs, bool is_unsigned) {
  const auto flags =
      static_cast<std::uint16_t>(is_unsigned ? ArithFlags::kUnsigned : ArithFlags::kNone);
  return EmitBinary(Opcode::kDiv, lhs->type, lhs, rhs, flags);
}

HIRValue* HIRBuilder::Neg(HIRValue* value) {
  return EmitUnary(Opcode::kNeg, value->type, value);
}

HIRValue* HIRBuilder::Abs(HIRValue* value) {
  return EmitUnary(Opcode::kAbs, value->type, value);
}

HIRValue* HIRBuilder::And(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kAnd, lhs->type, lhs, rhs);
}

HIRValue* HIRBuilder::Or(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kOr, lhs->type, lhs, rhs);
}

HIRValue* HIRBuilder::Xor(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kXor, lhs->type, lhs, rhs);
}

HIRValue* HIRBuilder::Not(HIRValue* value) {
  return EmitUnary(Opcode::kNot, value->type, value);
}

HIRValue* HIRBuilder::Shl(HIRValue* value, HIRValue* shift) {
  return EmitBinary(Opcode::kShl, value->type, value, shift);
}

HIRValue* HIRBuilder::Shr(HIRValue* value, HIRValue* shift) {
  return EmitBinary(Opcode::kShr, value->type, value, shift);
}

HIRValue* HIRBuilder::Sha(HIRValue* value, HIRValue* shift) {
  return EmitBinary(Opcode::kSha, value->type, value, shift);
}

HIRValue* HIRBuilder::RotateLeft(HIRValue* value, HIRValue* shift) {
  return EmitBinary(Opcode::kRotateLeft, value->type, value, shift);
}

HIRValue* HIRBuilder::CountLeadingZeros(HIRValue* value) {
  return EmitUnary(Opcode::kCountLeadingZeros, value->type, value);
}

HIRValue* HIRBuilder::PopCount(HIRValue* value) {
  return EmitUnary(Opcode::kPopCount, value->type, value);
}

HIRValue* HIRBuilder::Select(HIRValue* cond, HIRValue* true_val, HIRValue* false_val) {
  return EmitTernary(Opcode::kSelect, true_val->type, cond, true_val, false_val);
}

HIRValue* HIRBuilder::CompareEq(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kCompareEq, TypeName::kInt8, lhs, rhs);
}

HIRValue* HIRBuilder::CompareNe(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kCompareNe, TypeName::kInt8, lhs, rhs);
}

HIRValue* HIRBuilder::CompareSlt(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kCompareSlt, TypeName::kInt8, lhs, rhs);
}

HIRValue* HIRBuilder::CompareSle(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kCompareSle, TypeName::kInt8, lhs, rhs);
}

HIRValue* HIRBuilder::CompareSgt(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kCompareSgt, TypeName::kInt8, lhs, rhs);
}

HIRValue* HIRBuilder::CompareSge(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kCompareSge, TypeName::kInt8, lhs, rhs);
}

HIRValue* HIRBuilder::CompareUlt(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kCompareUlt, TypeName::kInt8, lhs, rhs);
}

HIRValue* HIRBuilder::CompareUle(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kCompareUle, TypeName::kInt8, lhs, rhs);
}

HIRValue* HIRBuilder::CompareUgt(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kCompareUgt, TypeName::kInt8, lhs, rhs);
}

HIRValue* HIRBuilder::CompareUge(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kCompareUge, TypeName::kInt8, lhs, rhs);
}

HIRValue* HIRBuilder::DidCarry(HIRValue* producer) {
  return EmitUnary(Opcode::kDidCarry, TypeName::kInt8, producer);
}

HIRValue* HIRBuilder::DidSaturate(HIRValue* producer) {
  return EmitUnary(Opcode::kDidSaturate, TypeName::kInt8, producer);
}

HIRValue* HIRBuilder::ExtractBit(HIRValue* value, HIRValue* bit_index) {
  return EmitBinary(Opcode::kExtractBit, TypeName::kInt8, value, bit_index);
}

HIRValue* HIRBuilder::SetBit(HIRValue* value, HIRValue* bit_index, HIRValue* bit_value) {
  return EmitTernary(Opcode::kSetBit, value->type, value, bit_index, bit_value);
}

HIRValue* HIRBuilder::BitfieldExtract(HIRValue* src, std::uint8_t src_lsb, std::uint8_t dst_lsb,
                                      std::uint8_t width) {
  HIRInstr* instr = Emit(Opcode::kBitfieldExtract);
  HIRValue* dest = module_->AllocValue(src->type);
  dest->def = instr;
  instr->dest = dest;
  instr->SetSrc1(src);
  instr->src2.imm_u64 = PackBitfieldImm(src_lsb, dst_lsb, width);
  return dest;
}

HIRValue* HIRBuilder::BitfieldInsert(HIRValue* dst_base, HIRValue* src, std::uint8_t src_lsb,
                                     std::uint8_t dst_lsb, std::uint8_t width) {
  HIRInstr* instr = Emit(Opcode::kBitfieldInsert);
  HIRValue* dest = module_->AllocValue(dst_base->type);
  dest->def = instr;
  instr->dest = dest;
  instr->SetSrc1(dst_base);
  instr->SetSrc2(src);
  instr->src3.imm_u64 = PackBitfieldImm(src_lsb, dst_lsb, width);
  return dest;
}

// ============================================================================
// Scalar FPU
// ============================================================================

HIRValue* HIRBuilder::FpAdd(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kFpAdd, lhs->type, lhs, rhs);
}

HIRValue* HIRBuilder::FpSub(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kFpSub, lhs->type, lhs, rhs);
}

HIRValue* HIRBuilder::FpMul(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kFpMul, lhs->type, lhs, rhs);
}

HIRValue* HIRBuilder::FpDiv(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kFpDiv, lhs->type, lhs, rhs);
}

HIRValue* HIRBuilder::FpMulAdd(HIRValue* a, HIRValue* b, HIRValue* c) {
  return EmitTernary(Opcode::kFpMulAdd, a->type, a, b, c);
}

HIRValue* HIRBuilder::FpMulSub(HIRValue* a, HIRValue* b, HIRValue* c) {
  return EmitTernary(Opcode::kFpMulSub, a->type, a, b, c);
}

HIRValue* HIRBuilder::FpNeg(HIRValue* value) {
  return EmitUnary(Opcode::kFpNeg, value->type, value);
}

HIRValue* HIRBuilder::FpAbs(HIRValue* value) {
  return EmitUnary(Opcode::kFpAbs, value->type, value);
}

HIRValue* HIRBuilder::FpSqrt(HIRValue* value) {
  return EmitUnary(Opcode::kFpSqrt, value->type, value);
}

HIRValue* HIRBuilder::FpRecip(HIRValue* value) {
  return EmitUnary(Opcode::kFpRecip, value->type, value);
}

HIRValue* HIRBuilder::FpRsqrt(HIRValue* value) {
  return EmitUnary(Opcode::kFpRsqrt, value->type, value);
}

HIRValue* HIRBuilder::FpMin(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kFpMin, lhs->type, lhs, rhs);
}

HIRValue* HIRBuilder::FpMax(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kFpMax, lhs->type, lhs, rhs);
}

HIRValue* HIRBuilder::FpCompareEq(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kFpCompareEq, TypeName::kInt8, lhs, rhs);
}

HIRValue* HIRBuilder::FpCompareLt(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kFpCompareLt, TypeName::kInt8, lhs, rhs);
}

HIRValue* HIRBuilder::FpCompareLe(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kFpCompareLe, TypeName::kInt8, lhs, rhs);
}

HIRValue* HIRBuilder::FpCompareGt(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kFpCompareGt, TypeName::kInt8, lhs, rhs);
}

HIRValue* HIRBuilder::FpCompareGe(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kFpCompareGe, TypeName::kInt8, lhs, rhs);
}

HIRValue* HIRBuilder::FpCompareUnordered(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kFpCompareUnordered, TypeName::kInt8, lhs, rhs);
}

HIRValue* HIRBuilder::FpSelect(HIRValue* cond, HIRValue* true_val, HIRValue* false_val) {
  return EmitTernary(Opcode::kFpSelect, true_val->type, cond, true_val, false_val);
}

HIRValue* HIRBuilder::FpIsNan(HIRValue* value) {
  return EmitUnary(Opcode::kFpIsNan, TypeName::kInt8, value);
}

// ============================================================================
// Full 128-bit SIMD (VMX128 -> NEON)
// ============================================================================

HIRValue* HIRBuilder::VecLoadConst(const Vec128& constant) {
  HIRValue* c = module_->CreateConstantVec128(constant);
  return EmitUnary(Opcode::kVecLoadConst, TypeName::kVec128, c);
}

HIRValue* HIRBuilder::VecSplat(HIRValue* scalar_or_vec, VecLaneType lane_type,
                               std::uint8_t src_lane) {
  HIRInstr* instr = Emit(Opcode::kVecSplat, PackVecFlags(lane_type));
  HIRValue* dest = module_->AllocValue(TypeName::kVec128);
  dest->def = instr;
  instr->dest = dest;
  instr->SetSrc1(scalar_or_vec);
  instr->src2.imm_u64 = src_lane;
  return dest;
}

HIRValue* HIRBuilder::VecExtract(HIRValue* vec, std::uint8_t lane_index, VecLaneType lane_type) {
  HIRInstr* instr = Emit(Opcode::kVecExtract, PackVecFlags(lane_type));
  HIRValue* dest = module_->AllocValue(VecLaneScalarType(lane_type));
  dest->def = instr;
  instr->dest = dest;
  instr->SetSrc1(vec);
  instr->src2.imm_u64 = lane_index;
  return dest;
}

HIRValue* HIRBuilder::VecInsert(HIRValue* vec, HIRValue* scalar, std::uint8_t lane_index,
                                VecLaneType lane_type) {
  HIRInstr* instr = Emit(Opcode::kVecInsert, PackVecFlags(lane_type));
  HIRValue* dest = module_->AllocValue(TypeName::kVec128);
  dest->def = instr;
  instr->dest = dest;
  instr->SetSrc1(vec);
  instr->SetSrc2(scalar);
  instr->src3.imm_u64 = lane_index;
  return dest;
}

HIRValue* HIRBuilder::VecPermute(HIRValue* v1, HIRValue* v2, HIRValue* control) {
  if (v1 != nullptr && v2 != nullptr && v1 != v2) {
    v1->SetFlag(ValueFlags::kPreferAdjacentPair);
    v2->SetFlag(ValueFlags::kPreferAdjacentPair);
    v1->adjacent_partner_ordinal = v2->ordinal;
    v2->adjacent_partner_ordinal = v1->ordinal;
  }
  return EmitTernary(Opcode::kVecPermute, TypeName::kVec128, v1, v2, control);
}

HIRValue* HIRBuilder::VecSwizzle(HIRValue* vec, std::uint8_t swizzle_mask) {
  HIRInstr* instr = Emit(Opcode::kVecSwizzle);
  HIRValue* dest = module_->AllocValue(TypeName::kVec128);
  dest->def = instr;
  instr->dest = dest;
  instr->SetSrc1(vec);
  instr->src2.imm_u64 = swizzle_mask;
  return dest;
}

HIRValue* HIRBuilder::VecShiftLeft(HIRValue* vec, HIRValue* shift, VecLaneType lane_type,
                                   VecShiftMode mode) {
  return EmitBinary(Opcode::kVecShiftLeft, TypeName::kVec128, vec, shift,
                    PackVecFlags(lane_type, ArithFlags::kNone, mode));
}

HIRValue* HIRBuilder::VecShiftRight(HIRValue* vec, HIRValue* shift, VecLaneType lane_type,
                                    VecShiftMode mode) {
  return EmitBinary(Opcode::kVecShiftRight, TypeName::kVec128, vec, shift,
                    PackVecFlags(lane_type, ArithFlags::kNone, mode));
}

HIRValue* HIRBuilder::VecShiftArithRight(HIRValue* vec, HIRValue* shift, VecLaneType lane_type,
                                         VecShiftMode mode) {
  return EmitBinary(Opcode::kVecShiftArithRight, TypeName::kVec128, vec, shift,
                    PackVecFlags(lane_type, ArithFlags::kNone, mode));
}

HIRValue* HIRBuilder::VecAdd(HIRValue* lhs, HIRValue* rhs, VecLaneType lane_type,
                             ArithFlags arith) {
  return EmitBinary(Opcode::kVecAdd, TypeName::kVec128, lhs, rhs, PackVecFlags(lane_type, arith));
}

HIRValue* HIRBuilder::VecSub(HIRValue* lhs, HIRValue* rhs, VecLaneType lane_type,
                             ArithFlags arith) {
  return EmitBinary(Opcode::kVecSub, TypeName::kVec128, lhs, rhs, PackVecFlags(lane_type, arith));
}

HIRValue* HIRBuilder::VecMul(HIRValue* lhs, HIRValue* rhs, VecLaneType lane_type,
                             ArithFlags arith) {
  return EmitBinary(Opcode::kVecMul, TypeName::kVec128, lhs, rhs, PackVecFlags(lane_type, arith));
}

HIRValue* HIRBuilder::VecMulAdd(HIRValue* a, HIRValue* b, HIRValue* c, VecLaneType lane_type,
                                ArithFlags arith) {
  return EmitTernary(Opcode::kVecMulAdd, TypeName::kVec128, a, b, c,
                     PackVecFlags(lane_type, arith));
}

HIRValue* HIRBuilder::VecNeg(HIRValue* value, VecLaneType lane_type) {
  return EmitUnary(Opcode::kVecNeg, TypeName::kVec128, value, PackVecFlags(lane_type));
}

HIRValue* HIRBuilder::VecAbs(HIRValue* value, VecLaneType lane_type) {
  return EmitUnary(Opcode::kVecAbs, TypeName::kVec128, value, PackVecFlags(lane_type));
}

HIRValue* HIRBuilder::VecMin(HIRValue* lhs, HIRValue* rhs, VecLaneType lane_type,
                             ArithFlags arith) {
  return EmitBinary(Opcode::kVecMin, TypeName::kVec128, lhs, rhs, PackVecFlags(lane_type, arith));
}

HIRValue* HIRBuilder::VecMax(HIRValue* lhs, HIRValue* rhs, VecLaneType lane_type,
                             ArithFlags arith) {
  return EmitBinary(Opcode::kVecMax, TypeName::kVec128, lhs, rhs, PackVecFlags(lane_type, arith));
}

HIRValue* HIRBuilder::VecAnd(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kVecAnd, TypeName::kVec128, lhs, rhs);
}

HIRValue* HIRBuilder::VecAndNot(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kVecAndNot, TypeName::kVec128, lhs, rhs);
}

HIRValue* HIRBuilder::VecOr(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kVecOr, TypeName::kVec128, lhs, rhs);
}

HIRValue* HIRBuilder::VecXor(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kVecXor, TypeName::kVec128, lhs, rhs);
}

HIRValue* HIRBuilder::VecNot(HIRValue* value) {
  return EmitUnary(Opcode::kVecNot, TypeName::kVec128, value);
}

HIRValue* HIRBuilder::VecSelect(HIRValue* mask, HIRValue* true_val, HIRValue* false_val) {
  return EmitTernary(Opcode::kVecSelect, TypeName::kVec128, mask, true_val, false_val);
}

HIRValue* HIRBuilder::VecCompareEq(HIRValue* lhs, HIRValue* rhs, VecLaneType lane_type,
                                   ArithFlags arith) {
  return EmitBinary(Opcode::kVecCompareEq, TypeName::kVec128, lhs, rhs,
                    PackVecFlags(lane_type, arith));
}

HIRValue* HIRBuilder::VecCompareGt(HIRValue* lhs, HIRValue* rhs, VecLaneType lane_type,
                                   ArithFlags arith) {
  return EmitBinary(Opcode::kVecCompareGt, TypeName::kVec128, lhs, rhs,
                    PackVecFlags(lane_type, arith));
}

HIRValue* HIRBuilder::VecCompareGe(HIRValue* lhs, HIRValue* rhs, VecLaneType lane_type,
                                   ArithFlags arith) {
  return EmitBinary(Opcode::kVecCompareGe, TypeName::kVec128, lhs, rhs,
                    PackVecFlags(lane_type, arith));
}

HIRValue* HIRBuilder::VecCompareCr6(HIRValue* cmp_mask, VecLaneType lane_type) {
  return EmitUnary(Opcode::kVecCompareCr6, TypeName::kInt8, cmp_mask, PackVecFlags(lane_type));
}

HIRValue* HIRBuilder::VecDotProduct3(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kVecDotProduct3, TypeName::kVec128, lhs, rhs);
}

HIRValue* HIRBuilder::VecDotProduct4(HIRValue* lhs, HIRValue* rhs) {
  return EmitBinary(Opcode::kVecDotProduct4, TypeName::kVec128, lhs, rhs);
}

HIRValue* HIRBuilder::VecFloor(HIRValue* value) {
  return EmitUnary(Opcode::kVecFloor, TypeName::kVec128, value);
}

HIRValue* HIRBuilder::VecCeil(HIRValue* value) {
  return EmitUnary(Opcode::kVecCeil, TypeName::kVec128, value);
}

HIRValue* HIRBuilder::VecTrunc(HIRValue* value) {
  return EmitUnary(Opcode::kVecTrunc, TypeName::kVec128, value);
}

HIRValue* HIRBuilder::VecRound(HIRValue* value) {
  return EmitUnary(Opcode::kVecRound, TypeName::kVec128, value);
}

HIRValue* HIRBuilder::VecRecip(HIRValue* value) {
  return EmitUnary(Opcode::kVecRecip, TypeName::kVec128, value);
}

HIRValue* HIRBuilder::VecRsqrt(HIRValue* value) {
  return EmitUnary(Opcode::kVecRsqrt, TypeName::kVec128, value);
}

HIRValue* HIRBuilder::VecLog2(HIRValue* value) {
  return EmitUnary(Opcode::kVecLog2, TypeName::kVec128, value);
}

HIRValue* HIRBuilder::VecExp2(HIRValue* value) {
  return EmitUnary(Opcode::kVecExp2, TypeName::kVec128, value);
}

HIRValue* HIRBuilder::VecConvertI2F(HIRValue* value, ArithFlags arith,
                                    std::uint8_t fixed_point_shift) {
  return EmitUnary(Opcode::kVecConvertI2F, TypeName::kVec128, value,
                   PackVecConvertFlags(arith, fixed_point_shift));
}

HIRValue* HIRBuilder::VecConvertF2I(HIRValue* value, ArithFlags arith,
                                    std::uint8_t fixed_point_shift) {
  return EmitUnary(Opcode::kVecConvertF2I, TypeName::kVec128, value,
                   PackVecConvertFlags(arith, fixed_point_shift));
}

HIRValue* HIRBuilder::VecPack(HIRValue* lhs, HIRValue* rhs, PackType pack_type) {
  return EmitBinary(Opcode::kVecPack, TypeName::kVec128, lhs, rhs,
                    static_cast<std::uint16_t>(pack_type));
}

HIRValue* HIRBuilder::VecUnpack(HIRValue* value, PackType pack_type) {
  return EmitUnary(Opcode::kVecUnpack, TypeName::kVec128, value,
                   static_cast<std::uint16_t>(pack_type));
}

// ============================================================================
// Context, Guest Memory & Synchronization
// ============================================================================

HIRValue* HIRBuilder::LoadContext(std::uint32_t byte_offset, TypeName type) {
  HIRInstr* instr = Emit(Opcode::kLoadContext);
  HIRValue* dest = module_->AllocValue(type);
  dest->def = instr;
  instr->dest = dest;
  instr->src1.offset = byte_offset;
  return dest;
}

void HIRBuilder::StoreContext(std::uint32_t byte_offset, HIRValue* value) {
  HIRInstr* instr = Emit(Opcode::kStoreContext);
  instr->src1.offset = byte_offset;
  instr->SetSrc2(value);
}

HIRValue* HIRBuilder::Load(HIRValue* guest_addr, TypeName type, MemFlags flags) {
  return EmitUnary(Opcode::kLoad, type, guest_addr, static_cast<std::uint16_t>(flags));
}

void HIRBuilder::Store(HIRValue* guest_addr, HIRValue* value, MemFlags flags) {
  HIRInstr* instr = Emit(Opcode::kStore, static_cast<std::uint16_t>(flags));
  instr->SetSrc1(guest_addr);
  instr->SetSrc2(value);
}

void HIRBuilder::MemsetZero128(HIRValue* guest_addr, MemFlags flags) {
  HIRInstr* instr = Emit(Opcode::kMemsetZero128, static_cast<std::uint16_t>(flags));
  instr->SetSrc1(guest_addr);
}

HIRValue* HIRBuilder::LoadAcquireReserve(HIRValue* guest_addr, TypeName type, MemFlags flags) {
  return EmitUnary(Opcode::kLoadAcquireReserve, type, guest_addr,
                   static_cast<std::uint16_t>(flags));
}

HIRValue* HIRBuilder::StoreReleaseConditional(HIRValue* guest_addr, HIRValue* value,
                                              MemFlags flags) {
  return EmitBinary(Opcode::kStoreReleaseConditional, TypeName::kInt8, guest_addr, value,
                    static_cast<std::uint16_t>(flags));
}

HIRValue* HIRBuilder::AtomicCompareExchange(HIRValue* guest_addr, HIRValue* expected,
                                            HIRValue* desired, MemFlags flags) {
  return EmitTernary(Opcode::kAtomicCompareExchange, expected->type, guest_addr, expected, desired,
                     static_cast<std::uint16_t>(flags));
}

HIRValue* HIRBuilder::AtomicAdd(HIRValue* guest_addr, HIRValue* delta, MemFlags flags) {
  return EmitBinary(Opcode::kAtomicAdd, delta->type, guest_addr, delta,
                    static_cast<std::uint16_t>(flags));
}

HIRValue* HIRBuilder::AtomicExchange(HIRValue* guest_addr, HIRValue* desired, MemFlags flags) {
  return EmitBinary(Opcode::kAtomicExchange, desired->type, guest_addr, desired,
                    static_cast<std::uint16_t>(flags));
}

HIRValue* HIRBuilder::AtomicOr(HIRValue* guest_addr, HIRValue* mask, MemFlags flags) {
  return EmitBinary(Opcode::kAtomicOr, mask->type, guest_addr, mask,
                    static_cast<std::uint16_t>(flags));
}

HIRValue* HIRBuilder::AtomicAnd(HIRValue* guest_addr, HIRValue* mask, MemFlags flags) {
  return EmitBinary(Opcode::kAtomicAnd, mask->type, guest_addr, mask,
                    static_cast<std::uint16_t>(flags));
}

HIRValue* HIRBuilder::AtomicXor(HIRValue* guest_addr, HIRValue* mask, MemFlags flags) {
  return EmitBinary(Opcode::kAtomicXor, mask->type, guest_addr, mask,
                    static_cast<std::uint16_t>(flags));
}

void HIRBuilder::Fence(FenceKind kind) {
  (void)Emit(Opcode::kFence, static_cast<std::uint16_t>(kind));
}

HIRValue* HIRBuilder::LoadClock() {
  HIRInstr* instr = Emit(Opcode::kLoadClock);
  HIRValue* dest = module_->AllocValue(TypeName::kInt64);
  dest->def = instr;
  instr->dest = dest;
  return dest;
}

// ============================================================================
// Control Flow
// ============================================================================

void HIRBuilder::Branch(HIRLabel* target) {
  HIRInstr* instr = Emit(Opcode::kBranch);
  instr->src1.label = target;
  EndCurrentBlock();
}

void HIRBuilder::BranchTrue(HIRValue* cond, HIRLabel* target, BranchFlags flags) {
  HIRInstr* instr = Emit(Opcode::kBranchTrue, static_cast<std::uint16_t>(flags));
  instr->SetSrc1(cond);
  instr->src2.label = target;
  EndCurrentBlock();
}

void HIRBuilder::BranchFalse(HIRValue* cond, HIRLabel* target, BranchFlags flags) {
  HIRInstr* instr = Emit(Opcode::kBranchFalse, static_cast<std::uint16_t>(flags));
  instr->SetSrc1(cond);
  instr->src2.label = target;
  EndCurrentBlock();
}

void HIRBuilder::Call(std::uint32_t guest_target, CallFlags flags) {
  HIRInstr* instr = Emit(Opcode::kCall, static_cast<std::uint16_t>(flags));
  instr->src1.offset = guest_target;
  if (HasCallFlag(flags, CallFlags::kNoReturn)) {
    EndCurrentBlock();
  }
}

void HIRBuilder::CallIndirect(HIRValue* target, CallFlags flags) {
  HIRInstr* instr = Emit(Opcode::kCallIndirect, static_cast<std::uint16_t>(flags));
  instr->SetSrc1(target);
  if (HasCallFlag(flags, CallFlags::kNoReturn)) {
    EndCurrentBlock();
  }
}

void HIRBuilder::CallExtern(std::uint64_t extern_symbol_id, CallFlags flags) {
  HIRInstr* instr = Emit(Opcode::kCallExtern, static_cast<std::uint16_t>(flags));
  instr->src1.offset = extern_symbol_id;
  if (HasCallFlag(flags, CallFlags::kNoReturn)) {
    EndCurrentBlock();
  }
}

void HIRBuilder::Return() {
  (void)Emit(Opcode::kReturn);
  EndCurrentBlock();
}

void HIRBuilder::LocalUnwindTarget(std::uint32_t return_pc) {
  HIRInstr* instr = Emit(Opcode::kLocalUnwindTarget);
  instr->src1.offset = return_pc;
}

void HIRBuilder::LocalUnwindDispatch() {
  (void)Emit(Opcode::kLocalUnwindDispatch);
  EndCurrentBlock();
}

void HIRBuilder::Trap(std::uint32_t trap_code) {
  HIRInstr* instr = Emit(Opcode::kTrap);
  instr->src1.imm_u64 = trap_code;
  EndCurrentBlock();
}

void HIRBuilder::DebugBreak() {
  (void)Emit(Opcode::kDebugBreak);
}

}  // namespace xello::cpu::hir
