// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/cpu/hir/hir_module.h"
#include "xello/cpu/hir/hir_opcodes.h"
#include "xello/cpu/hir/hir_types.h"

#include <cstdint>
#include <string_view>

namespace xello::cpu::hir {

// Arena-backed SSA HIR builder with automatic basic-block boundary management.
// Can either own an internal reusable HIRModule or emit into an external module.
class HIRBuilder {
 public:
  explicit HIRBuilder(std::size_t arena_chunk_size = HIRArena::default_chunk_size);
  explicit HIRBuilder(HIRModule& external_module);
  ~HIRBuilder() = default;

  HIRBuilder(const HIRBuilder&) = delete;
  HIRBuilder& operator=(const HIRBuilder&) = delete;

  // Resets the target module and arena in O(1) for the next function.
  void Reset() noexcept;

  [[nodiscard]] HIRModule& Module() noexcept { return *module_; }
  [[nodiscard]] const HIRModule& Module() const noexcept { return *module_; }

  void SetGuestPc(std::uint32_t guest_pc) noexcept { current_guest_pc_ = guest_pc; }
  [[nodiscard]] std::uint32_t GuestPc() const noexcept { return current_guest_pc_; }

  void SetFunctionName(std::string_view name) { module_->SetName(name); }
  void SetGuestRange(std::uint32_t start_pc, std::uint32_t end_pc) noexcept {
    module_->SetGuestRange(start_pc, end_pc);
  }

  // Block & label management
  [[nodiscard]] HIRLabel* NewLabel(std::string_view name = {});
  void MarkLabel(HIRLabel* label);
  [[nodiscard]] HIRBlock* CurrentBlock() const noexcept { return current_block_; }

  // Finalizes block numbering and metadata after emission.
  void Finalize() noexcept;

  // Constants
  [[nodiscard]] HIRValue* LoadConstantInt8(std::int8_t v);
  [[nodiscard]] HIRValue* LoadConstantUint8(std::uint8_t v);
  [[nodiscard]] HIRValue* LoadConstantInt16(std::int16_t v);
  [[nodiscard]] HIRValue* LoadConstantUint16(std::uint16_t v);
  [[nodiscard]] HIRValue* LoadConstantInt32(std::int32_t v);
  [[nodiscard]] HIRValue* LoadConstantUint32(std::uint32_t v);
  [[nodiscard]] HIRValue* LoadConstantInt64(std::int64_t v);
  [[nodiscard]] HIRValue* LoadConstantUint64(std::uint64_t v);
  [[nodiscard]] HIRValue* LoadConstantFloat32(float v);
  [[nodiscard]] HIRValue* LoadConstantFloat64(double v);
  [[nodiscard]] HIRValue* LoadConstantVec128(const Vec128& v);
  [[nodiscard]] HIRValue* LoadZero(TypeName type);

  // Constants & conversions
  void Comment(std::string_view text);
  void Nop();
  [[nodiscard]] HIRValue* Assign(HIRValue* value);
  [[nodiscard]] HIRValue* Cast(HIRValue* value, TypeName target_type);
  [[nodiscard]] HIRValue* ZeroExtend(HIRValue* value, TypeName target_type);
  [[nodiscard]] HIRValue* SignExtend(HIRValue* value, TypeName target_type);
  [[nodiscard]] HIRValue* Truncate(HIRValue* value, TypeName target_type);
  [[nodiscard]] HIRValue* Convert(HIRValue* value, TypeName target_type,
                                  RoundingMode rounding = RoundingMode::kToNearest,
                                  ConvertFlags flags = ConvertFlags::kNone);
  [[nodiscard]] HIRValue* Round(HIRValue* value, RoundingMode rounding = RoundingMode::kToNearest);
  [[nodiscard]] HIRValue* ByteSwap(HIRValue* value);

  // Integer ALU & Bit ops
  [[nodiscard]] HIRValue* Add(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* AddWithCarry(HIRValue* lhs, HIRValue* rhs, HIRValue* carry_in);
  [[nodiscard]] HIRValue* Sub(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* Mul(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* MulHi(HIRValue* lhs, HIRValue* rhs, bool is_unsigned = false);
  [[nodiscard]] HIRValue* Div(HIRValue* lhs, HIRValue* rhs, bool is_unsigned = false);
  [[nodiscard]] HIRValue* Neg(HIRValue* value);
  [[nodiscard]] HIRValue* Abs(HIRValue* value);
  [[nodiscard]] HIRValue* And(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* Or(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* Xor(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* Not(HIRValue* value);
  [[nodiscard]] HIRValue* Shl(HIRValue* value, HIRValue* shift);
  [[nodiscard]] HIRValue* Shr(HIRValue* value, HIRValue* shift);
  [[nodiscard]] HIRValue* Sha(HIRValue* value, HIRValue* shift);
  [[nodiscard]] HIRValue* RotateLeft(HIRValue* value, HIRValue* shift);
  [[nodiscard]] HIRValue* CountLeadingZeros(HIRValue* value);
  [[nodiscard]] HIRValue* PopCount(HIRValue* value);
  [[nodiscard]] HIRValue* Select(HIRValue* cond, HIRValue* true_val, HIRValue* false_val);
  [[nodiscard]] HIRValue* CompareEq(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* CompareNe(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* CompareSlt(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* CompareSle(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* CompareSgt(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* CompareSge(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* CompareUlt(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* CompareUle(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* CompareUgt(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* CompareUge(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* DidCarry(HIRValue* producer);
  [[nodiscard]] HIRValue* DidSaturate(HIRValue* producer);
  [[nodiscard]] HIRValue* ExtractBit(HIRValue* value, HIRValue* bit_index);
  [[nodiscard]] HIRValue* SetBit(HIRValue* value, HIRValue* bit_index, HIRValue* bit_value);
  [[nodiscard]] HIRValue* BitfieldExtract(HIRValue* src, std::uint8_t src_lsb, std::uint8_t dst_lsb,
                                          std::uint8_t width);
  [[nodiscard]] HIRValue* BitfieldInsert(HIRValue* dst_base, HIRValue* src, std::uint8_t src_lsb,
                                         std::uint8_t dst_lsb, std::uint8_t width);

  // Scalar FPU
  [[nodiscard]] HIRValue* FpAdd(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* FpSub(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* FpMul(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* FpDiv(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* FpMulAdd(HIRValue* a, HIRValue* b, HIRValue* c);
  [[nodiscard]] HIRValue* FpMulSub(HIRValue* a, HIRValue* b, HIRValue* c);
  [[nodiscard]] HIRValue* FpNeg(HIRValue* value);
  [[nodiscard]] HIRValue* FpAbs(HIRValue* value);
  [[nodiscard]] HIRValue* FpSqrt(HIRValue* value);
  [[nodiscard]] HIRValue* FpRecip(HIRValue* value);
  [[nodiscard]] HIRValue* FpRsqrt(HIRValue* value);
  [[nodiscard]] HIRValue* FpMin(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* FpMax(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* FpCompareEq(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* FpCompareLt(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* FpCompareLe(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* FpCompareGt(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* FpCompareGe(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* FpCompareUnordered(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* FpSelect(HIRValue* cond, HIRValue* true_val, HIRValue* false_val);
  [[nodiscard]] HIRValue* FpIsNan(HIRValue* value);

  // Full 128-bit SIMD (VMX128 -> NEON)
  [[nodiscard]] HIRValue* VecLoadConst(const Vec128& constant);
  [[nodiscard]] HIRValue* VecSplat(HIRValue* scalar_or_vec, VecLaneType lane_type,
                                   std::uint8_t src_lane = 0U);
  [[nodiscard]] HIRValue* VecExtract(HIRValue* vec, std::uint8_t lane_index, VecLaneType lane_type);
  [[nodiscard]] HIRValue* VecInsert(HIRValue* vec, HIRValue* scalar, std::uint8_t lane_index,
                                    VecLaneType lane_type);
  [[nodiscard]] HIRValue* VecPermute(HIRValue* v1, HIRValue* v2, HIRValue* control);
  [[nodiscard]] HIRValue* VecSwizzle(HIRValue* vec, std::uint8_t swizzle_mask);
  [[nodiscard]] HIRValue* VecShiftLeft(HIRValue* vec, HIRValue* shift, VecLaneType lane_type,
                                       VecShiftMode mode = VecShiftMode::kPerLane);
  [[nodiscard]] HIRValue* VecShiftRight(HIRValue* vec, HIRValue* shift, VecLaneType lane_type,
                                        VecShiftMode mode = VecShiftMode::kPerLane);
  [[nodiscard]] HIRValue* VecShiftArithRight(HIRValue* vec, HIRValue* shift, VecLaneType lane_type,
                                             VecShiftMode mode = VecShiftMode::kPerLane);
  [[nodiscard]] HIRValue* VecAdd(HIRValue* lhs, HIRValue* rhs, VecLaneType lane_type,
                                 ArithFlags arith = ArithFlags::kNone);
  [[nodiscard]] HIRValue* VecSub(HIRValue* lhs, HIRValue* rhs, VecLaneType lane_type,
                                 ArithFlags arith = ArithFlags::kNone);
  [[nodiscard]] HIRValue* VecMul(HIRValue* lhs, HIRValue* rhs, VecLaneType lane_type,
                                 ArithFlags arith = ArithFlags::kNone);
  [[nodiscard]] HIRValue* VecMulAdd(HIRValue* a, HIRValue* b, HIRValue* c,
                                    VecLaneType lane_type = VecLaneType::kFloat32,
                                    ArithFlags arith = ArithFlags::kNone);
  [[nodiscard]] HIRValue* VecNeg(HIRValue* value, VecLaneType lane_type);
  [[nodiscard]] HIRValue* VecAbs(HIRValue* value, VecLaneType lane_type);
  [[nodiscard]] HIRValue* VecMin(HIRValue* lhs, HIRValue* rhs, VecLaneType lane_type,
                                 ArithFlags arith = ArithFlags::kNone);
  [[nodiscard]] HIRValue* VecMax(HIRValue* lhs, HIRValue* rhs, VecLaneType lane_type,
                                 ArithFlags arith = ArithFlags::kNone);
  [[nodiscard]] HIRValue* VecAnd(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* VecAndNot(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* VecOr(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* VecXor(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* VecNot(HIRValue* value);
  [[nodiscard]] HIRValue* VecSelect(HIRValue* mask, HIRValue* true_val, HIRValue* false_val);
  [[nodiscard]] HIRValue* VecCompareEq(HIRValue* lhs, HIRValue* rhs, VecLaneType lane_type,
                                       ArithFlags arith = ArithFlags::kNone);
  [[nodiscard]] HIRValue* VecCompareGt(HIRValue* lhs, HIRValue* rhs, VecLaneType lane_type,
                                       ArithFlags arith = ArithFlags::kNone);
  [[nodiscard]] HIRValue* VecCompareGe(HIRValue* lhs, HIRValue* rhs, VecLaneType lane_type,
                                       ArithFlags arith = ArithFlags::kNone);
  // Computes 4-bit PPC CR6 summary (bit 3 = all lanes true, bit 1 = all lanes false)
  // from a vector comparison result mask.
  [[nodiscard]] HIRValue* VecCompareCr6(HIRValue* cmp_mask,
                                        VecLaneType lane_type = VecLaneType::kUint32);
  [[nodiscard]] HIRValue* VecDotProduct3(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* VecDotProduct4(HIRValue* lhs, HIRValue* rhs);
  [[nodiscard]] HIRValue* VecFloor(HIRValue* value);
  [[nodiscard]] HIRValue* VecCeil(HIRValue* value);
  [[nodiscard]] HIRValue* VecTrunc(HIRValue* value);
  [[nodiscard]] HIRValue* VecRound(HIRValue* value);
  [[nodiscard]] HIRValue* VecRecip(HIRValue* value);
  [[nodiscard]] HIRValue* VecRsqrt(HIRValue* value);
  [[nodiscard]] HIRValue* VecLog2(HIRValue* value);
  [[nodiscard]] HIRValue* VecExp2(HIRValue* value);
  [[nodiscard]] HIRValue* VecConvertI2F(HIRValue* value, ArithFlags arith = ArithFlags::kNone,
                                        std::uint8_t fixed_point_shift = 0U);
  [[nodiscard]] HIRValue* VecConvertF2I(HIRValue* value, ArithFlags arith = ArithFlags::kSaturate,
                                        std::uint8_t fixed_point_shift = 0U);
  [[nodiscard]] HIRValue* VecPack(HIRValue* lhs, HIRValue* rhs, PackType pack_type);
  [[nodiscard]] HIRValue* VecUnpack(HIRValue* value, PackType pack_type);

  // Context, Guest Memory & Synchronization
  [[nodiscard]] HIRValue* LoadContext(std::uint32_t byte_offset, TypeName type);
  void StoreContext(std::uint32_t byte_offset, HIRValue* value);
  [[nodiscard]] HIRValue* Load(HIRValue* guest_addr, TypeName type,
                               MemFlags flags = MemFlags::kNone);
  void Store(HIRValue* guest_addr, HIRValue* value, MemFlags flags = MemFlags::kNone);
  void MemsetZero128(HIRValue* guest_addr, MemFlags flags = MemFlags::kNone);
  [[nodiscard]] HIRValue* LoadAcquireReserve(HIRValue* guest_addr, TypeName type,
                                             MemFlags flags = MemFlags::kNone);
  [[nodiscard]] HIRValue* StoreReleaseConditional(HIRValue* guest_addr, HIRValue* value,
                                                  MemFlags flags = MemFlags::kNone);
  [[nodiscard]] HIRValue* AtomicCompareExchange(HIRValue* guest_addr, HIRValue* expected,
                                                HIRValue* desired,
                                                MemFlags flags = MemFlags::kNone);
  [[nodiscard]] HIRValue* AtomicAdd(HIRValue* guest_addr, HIRValue* delta,
                                    MemFlags flags = MemFlags::kNone);
  [[nodiscard]] HIRValue* AtomicExchange(HIRValue* guest_addr, HIRValue* desired,
                                         MemFlags flags = MemFlags::kNone);
  [[nodiscard]] HIRValue* AtomicOr(HIRValue* guest_addr, HIRValue* mask,
                                   MemFlags flags = MemFlags::kNone);
  [[nodiscard]] HIRValue* AtomicAnd(HIRValue* guest_addr, HIRValue* mask,
                                    MemFlags flags = MemFlags::kNone);
  [[nodiscard]] HIRValue* AtomicXor(HIRValue* guest_addr, HIRValue* mask,
                                    MemFlags flags = MemFlags::kNone);
  void Fence(FenceKind kind);
  [[nodiscard]] HIRValue* LoadClock();

  // Control Flow
  void Branch(HIRLabel* target);
  void BranchTrue(HIRValue* cond, HIRLabel* target, BranchFlags flags = BranchFlags::kNone);
  void BranchFalse(HIRValue* cond, HIRLabel* target, BranchFlags flags = BranchFlags::kNone);
  void Call(std::uint32_t guest_target, CallFlags flags = CallFlags::kNone);
  void CallIndirect(HIRValue* target, CallFlags flags = CallFlags::kNone);
  void CallExtern(std::uint64_t extern_symbol_id, CallFlags flags = CallFlags::kNone);
  void Return();
  void LocalUnwindTarget(std::uint32_t return_pc);
  void LocalUnwindDispatch();
  void Trap(std::uint32_t trap_code = 0U);
  void DebugBreak();

 private:
  void EnsureCurrentBlock();
  void EndCurrentBlock() noexcept;
  [[nodiscard]] HIRInstr* Emit(Opcode opcode, std::uint16_t flags = 0U);
  [[nodiscard]] HIRValue* EmitUnary(Opcode opcode, TypeName dest_type, HIRValue* src,
                                    std::uint16_t flags = 0U);
  [[nodiscard]] HIRValue* EmitBinary(Opcode opcode, TypeName dest_type, HIRValue* lhs,
                                     HIRValue* rhs, std::uint16_t flags = 0U);
  [[nodiscard]] HIRValue* EmitTernary(Opcode opcode, TypeName dest_type, HIRValue* s1, HIRValue* s2,
                                      HIRValue* s3, std::uint16_t flags = 0U);

  HIRModule owned_module_;
  HIRModule* module_ = nullptr;
  HIRBlock* current_block_ = nullptr;
  std::uint32_t current_guest_pc_ = 0U;
};

}  // namespace xello::cpu::hir
