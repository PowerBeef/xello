// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/bit_ops.h"
#include "xello/cpu/hir/hir_pass.h"

#include <bit>
#include <cmath>
#include <cstdint>

namespace xello::cpu::hir {

namespace {

[[nodiscard]] bool IsComparisonOpcode(Opcode op) noexcept {
  switch (op) {
    case Opcode::kCompareEq:
    case Opcode::kCompareNe:
    case Opcode::kCompareSlt:
    case Opcode::kCompareSle:
    case Opcode::kCompareSgt:
    case Opcode::kCompareSge:
    case Opcode::kCompareUlt:
    case Opcode::kCompareUle:
    case Opcode::kCompareUgt:
    case Opcode::kCompareUge:
    case Opcode::kFpCompareEq:
    case Opcode::kFpCompareLt:
    case Opcode::kFpCompareLe:
    case Opcode::kFpCompareGt:
    case Opcode::kFpCompareGe:
    case Opcode::kFpCompareUnordered:
    case Opcode::kFpIsNan:
    case Opcode::kDidCarry:
    case Opcode::kDidSaturate:
    case Opcode::kExtractBit:
    case Opcode::kStoreReleaseConditional:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] std::uint64_t FullTypeMask(TypeName type) noexcept {
  const std::uint32_t bits = TypeBitSize(type);
  return bits == 0U ? 0ULL : xello::base::BitMask<std::uint64_t>(bits);
}

[[nodiscard]] bool HasFlagConsumer(const HIRValue* val) noexcept {
  for (const Use* u = val->use_head; u != nullptr; u = u->next) {
    if (u->instr != nullptr &&
        (u->instr->opcode == Opcode::kDidCarry || u->instr->opcode == Opcode::kDidSaturate)) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool AllUsesAreTruncateTo(const HIRValue* val, TypeName dst_ty) noexcept {
  if (val == nullptr || !val->HasUses()) {
    return false;
  }
  for (const Use* u = val->use_head; u != nullptr; u = u->next) {
    if (u->instr == nullptr || u->instr->opcode != Opcode::kTruncate || u->instr->dest == nullptr ||
        u->instr->dest->type != dst_ty) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool CanNarrowBitwiseCone(const HIRValue* val, TypeName dst_ty, std::uint32_t depth,
                                        bool& has_extend_leaf) noexcept {
  if (val == nullptr || depth > 6U) {
    return false;
  }
  if (val->IsConstant()) {
    return IsIntegerType(val->type);
  }
  const HIRInstr* def = val->def;
  if (def == nullptr || HasFlagConsumer(val)) {
    return false;
  }
  if (def->opcode == Opcode::kZeroExtend || def->opcode == Opcode::kSignExtend) {
    const HIRValue* orig = def->src1.value;
    if (orig != nullptr && IsIntegerType(orig->type) &&
        TypeBitSize(orig->type) <= TypeBitSize(dst_ty)) {
      has_extend_leaf = true;
      return true;
    }
    return false;
  }
  if (depth == 0U ? !AllUsesAreTruncateTo(val, dst_ty) : !val->HasSingleUse()) {
    return false;
  }
  switch (def->opcode) {
    case Opcode::kNot:
      return CanNarrowBitwiseCone(def->src1.value, dst_ty, depth + 1U, has_extend_leaf);
    case Opcode::kAnd:
    case Opcode::kOr:
    case Opcode::kXor:
      return CanNarrowBitwiseCone(def->src1.value, dst_ty, depth + 1U, has_extend_leaf) &&
             CanNarrowBitwiseCone(def->src2.value, dst_ty, depth + 1U, has_extend_leaf);
    default:
      return false;
  }
}

[[nodiscard]] HIRValue* MaterializeNarrowedBitwiseCone(HIRModule& module, HIRBlock* insert_block,
                                                       HIRInstr* insert_before, HIRValue* val,
                                                       TypeName dst_ty) {
  if (val->IsConstant()) {
    return module.CreateConstantInteger(dst_ty, val->ConstantMaskedUint64());
  }
  const HIRInstr* def = val->def;
  if (def->opcode == Opcode::kZeroExtend || def->opcode == Opcode::kSignExtend) {
    HIRValue* orig = def->src1.value;
    if (orig->type == dst_ty) {
      return orig;
    }
    HIRInstr* ext = module.AllocInstr(def->opcode, 0U, def->guest_pc);
    HIRValue* ext_val = module.AllocValue(dst_ty);
    ext_val->def = ext;
    ext->dest = ext_val;
    ext->SetSrc1(orig);
    insert_block->InsertBefore(insert_before, ext);
    return ext_val;
  }
  if (def->opcode == Opcode::kNot) {
    HIRValue* n1 = MaterializeNarrowedBitwiseCone(module, insert_block, insert_before,
                                                  def->src1.value, dst_ty);
    HIRInstr* op = module.AllocInstr(Opcode::kNot, 0U, def->guest_pc);
    HIRValue* res = module.AllocValue(dst_ty);
    res->def = op;
    op->dest = res;
    op->SetSrc1(n1);
    insert_block->InsertBefore(insert_before, op);
    return res;
  }
  HIRValue* n1 =
      MaterializeNarrowedBitwiseCone(module, insert_block, insert_before, def->src1.value, dst_ty);
  HIRValue* n2 =
      MaterializeNarrowedBitwiseCone(module, insert_block, insert_before, def->src2.value, dst_ty);
  HIRInstr* op = module.AllocInstr(def->opcode, 0U, def->guest_pc);
  HIRValue* res = module.AllocValue(dst_ty);
  res->def = op;
  op->dest = res;
  op->SetSrc1(n1);
  op->SetSrc2(n2);
  insert_block->InsertBefore(insert_before, op);
  return res;
}

// CPU-OPT-10: Returns the lossless kFloat32 representation of a kFloat64 value when proven exact.
[[nodiscard]] HIRValue* UnwrapExactFloat32(HIRModule& module, HIRValue* val64) {
  while (val64 != nullptr && val64->def != nullptr && val64->def->opcode == Opcode::kAssign) {
    val64 = val64->def->src1.value;
  }
  if (val64 == nullptr || val64->type != TypeName::kFloat64) {
    return nullptr;
  }
  if (val64->IsConstant()) {
    const double d = val64->ConstantFloat64();
    if (std::isnan(d)) {
      const auto f_bits = std::bit_cast<std::uint32_t>(static_cast<float>(d)) | 0x00400000U;
      return module.CreateConstantFloat32(std::bit_cast<float>(f_bits));
    }
    const auto f = static_cast<float>(d);
    if (std::bit_cast<std::uint64_t>(static_cast<double>(f)) == std::bit_cast<std::uint64_t>(d)) {
      val64->SetFlag(ValueFlags::kKnownExactFloat32);
      return module.CreateConstantFloat32(f);
    }
    return nullptr;
  }
  if (val64->def != nullptr && val64->def->opcode == Opcode::kConvert &&
      val64->def->src1.value != nullptr && val64->def->src1.value->type == TypeName::kFloat32 &&
      UnpackConvertFlags(val64->def->flags) == ConvertFlags::kNone && !HasFlagConsumer(val64)) {
    val64->SetFlag(ValueFlags::kKnownExactFloat32);
    HIRValue* src32 = val64->def->src1.value;
    if (src32->IsConstant()) {
      const std::uint32_t bits = src32->ConstantUint32();
      if ((bits & 0x7FC00000U) == 0x7F800000U && (bits & 0x003FFFFFU) != 0U) {
        return module.CreateConstantFloat32(std::bit_cast<float>(bits | 0x00400000U));
      }
    }
    return src32;
  }
  return nullptr;
}

[[nodiscard]] HIRValue* EmitUnaryF32Before(HIRModule& module, HIRBlock* block, HIRInstr* before,
                                           Opcode op, HIRValue* s1, std::uint32_t guest_pc) {
  HIRInstr* ins = module.AllocInstr(op, 0U, guest_pc);
  HIRValue* dst = module.AllocValue(TypeName::kFloat32);
  dst->def = ins;
  ins->dest = dst;
  ins->SetSrc1(s1);
  block->InsertBefore(before, ins);
  return dst;
}

[[nodiscard]] HIRValue* EmitBinaryF32Before(HIRModule& module, HIRBlock* block, HIRInstr* before,
                                            Opcode op, HIRValue* s1, HIRValue* s2,
                                            std::uint32_t guest_pc) {
  HIRInstr* ins = module.AllocInstr(op, 0U, guest_pc);
  HIRValue* dst = module.AllocValue(TypeName::kFloat32);
  dst->def = ins;
  ins->dest = dst;
  ins->SetSrc1(s1);
  ins->SetSrc2(s2);
  block->InsertBefore(before, ins);
  return dst;
}

[[nodiscard]] HIRValue* EmitTernaryF32Before(HIRModule& module, HIRBlock* block, HIRInstr* before,
                                             Opcode op, HIRValue* s1, HIRValue* s2, HIRValue* s3,
                                             std::uint32_t guest_pc) {
  HIRInstr* ins = module.AllocInstr(op, 0U, guest_pc);
  HIRValue* dst = module.AllocValue(TypeName::kFloat32);
  dst->def = ins;
  ins->dest = dst;
  ins->SetSrc1(s1);
  ins->SetSrc2(s2);
  ins->SetSrc3(s3);
  block->InsertBefore(before, ins);
  return dst;
}

}  // namespace

bool ValueReductionPass::Run(HIRModule& module, const CompilerOptions& /*options*/) {
  bool changed = false;

  for (HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
    for (HIRInstr* instr = b->instr_head; instr != nullptr;) {
      HIRInstr* next = instr->next;
      const auto& info = instr->Info();
      if (!info.HasDest() || info.HasSideEffects() || HasFlagConsumer(instr->dest)) {
        instr = next;
        continue;
      }

      switch (instr->opcode) {
        case Opcode::kAnd: {
          HIRValue* s1 = instr->src1.value;
          HIRValue* s2 = instr->src2.value;
          if (s2->IsConstant()) {
            const std::uint64_t c2 = s2->ConstantMaskedUint64();

            // And(ZeroExtend(x), mask) where mask covers all bits of x -> ZeroExtend(x).
            if (s1->def != nullptr && s1->def->opcode == Opcode::kZeroExtend) {
              const std::uint64_t src_mask = FullTypeMask(s1->def->src1.value->type);
              if ((c2 & src_mask) == src_mask) {
                HIRInstr::ReplaceAllUsesWith(instr->dest, s1);
                instr->Remove();
                changed = true;
                break;
              }
            }

            // And(BitfieldExtract(x, bf), mask): elide redundant mask or fold disjoint mask to 0.
            if (s1->def != nullptr && s1->def->opcode == Opcode::kBitfieldExtract) {
              const BitfieldImm bf = UnpackBitfieldImm(s1->def->src2.imm_u64);
              const std::uint64_t ext_mask = xello::base::BitMask<std::uint64_t>(bf.width)
                                             << bf.dst_lsb;
              if ((c2 & ext_mask) == ext_mask) {
                HIRInstr::ReplaceAllUsesWith(instr->dest, s1);
                instr->Remove();
                changed = true;
                break;
              }
              if ((c2 & ext_mask) == 0ULL) {
                HIRInstr::ReplaceAllUsesWith(instr->dest,
                                             module.CreateConstantZero(instr->dest->type));
                instr->Remove();
                changed = true;
                break;
              }
            }

            // And(Compare*(...), 1) -> Compare*(...) (already 0 or 1).
            if (s1->def != nullptr && IsComparisonOpcode(s1->def->opcode) && (c2 & 1ULL) == 1ULL) {
              HIRInstr::ReplaceAllUsesWith(instr->dest, s1);
              instr->Remove();
              changed = true;
              break;
            }

            // And(And(x, C1), C2) -> And(x, C1 & C2).
            if (s1->def != nullptr && s1->def->opcode == Opcode::kAnd &&
                s1->def->src2.value->IsConstant()) {
              const std::uint64_t combined = s1->def->src2.value->ConstantMaskedUint64() & c2;
              instr->SetSrc1(s1->def->src1.value);
              instr->SetSrc2(module.CreateConstantInteger(instr->dest->type, combined));
              changed = true;
              break;
            }
          }
          break;
        }
        case Opcode::kOr: {
          HIRValue* s1 = instr->src1.value;
          HIRValue* s2 = instr->src2.value;
          if (s2->IsConstant() && s1->def != nullptr && s1->def->opcode == Opcode::kOr &&
              s1->def->src2.value->IsConstant()) {
            const std::uint64_t combined =
                s1->def->src2.value->ConstantMaskedUint64() | s2->ConstantMaskedUint64();
            instr->SetSrc1(s1->def->src1.value);
            instr->SetSrc2(module.CreateConstantInteger(instr->dest->type, combined));
            changed = true;
          }
          break;
        }
        case Opcode::kXor: {
          HIRValue* s1 = instr->src1.value;
          HIRValue* s2 = instr->src2.value;
          if (s2->IsConstant() && s1->def != nullptr && s1->def->opcode == Opcode::kXor &&
              s1->def->src2.value->IsConstant()) {
            const std::uint64_t combined =
                s1->def->src2.value->ConstantMaskedUint64() ^ s2->ConstantMaskedUint64();
            instr->SetSrc1(s1->def->src1.value);
            instr->SetSrc2(module.CreateConstantInteger(instr->dest->type, combined));
            changed = true;
          }
          break;
        }
        case Opcode::kAdd: {
          HIRValue* s1 = instr->src1.value;
          HIRValue* s2 = instr->src2.value;
          if (s2->IsConstant() && s1->def != nullptr && s1->def->opcode == Opcode::kAdd &&
              s1->def->src2.value->IsConstant() && !HasFlagConsumer(s1)) {
            const std::uint64_t combined =
                s1->def->src2.value->ConstantMaskedUint64() + s2->ConstantMaskedUint64();
            instr->SetSrc1(s1->def->src1.value);
            instr->SetSrc2(module.CreateConstantInteger(instr->dest->type, combined));
            changed = true;
          }
          break;
        }
        case Opcode::kShl:
        case Opcode::kShr: {
          HIRValue* s1 = instr->src1.value;
          HIRValue* s2 = instr->src2.value;
          if (s2->IsConstant() && s1->def != nullptr && s1->def->opcode == instr->opcode &&
              s1->def->src2.value->IsConstant()) {
            const std::uint64_t c1 = s1->def->src2.value->ConstantMaskedUint64();
            const std::uint64_t c2 = s2->ConstantMaskedUint64();
            const std::uint32_t bits = TypeBitSize(instr->dest->type);
            if (c1 < bits && c2 < bits && (c1 + c2) < bits) {
              instr->SetSrc1(s1->def->src1.value);
              instr->SetSrc2(module.CreateConstantInteger(s2->type, c1 + c2));
              changed = true;
            }
          }
          break;
        }
        case Opcode::kTruncate: {
          HIRValue* s1 = instr->src1.value;
          const std::uint64_t dst_mask = FullTypeMask(instr->dest->type);
          // Truncate(Truncate(x, mid), narrow) -> Truncate(x, narrow)
          if (s1->def != nullptr && s1->def->opcode == Opcode::kTruncate) {
            instr->SetSrc1(s1->def->src1.value);
            changed = true;
            break;
          }
          // Truncate(And(x, C), dst) where (C & dst_mask) == dst_mask -> Truncate(x, dst)
          if (s1->def != nullptr && s1->def->opcode == Opcode::kAnd &&
              s1->def->src2.value->IsConstant()) {
            if ((s1->def->src2.value->ConstantMaskedUint64() & dst_mask) == dst_mask) {
              instr->SetSrc1(s1->def->src1.value);
              changed = true;
              break;
            }
          }
          // Truncate(BitfieldExtract(x, bf), dst):
          //   - If dst_lsb >= dst_bits, all low dst_bits are guaranteed zero.
          //   - If src_lsb == 0 && dst_lsb == 0 && width >= dst_bits -> Truncate(x, dst).
          if (s1->def != nullptr && s1->def->opcode == Opcode::kBitfieldExtract) {
            const BitfieldImm bf = UnpackBitfieldImm(s1->def->src2.imm_u64);
            const std::uint32_t dst_bits = TypeBitSize(instr->dest->type);
            if (bf.dst_lsb >= dst_bits) {
              HIRInstr::ReplaceAllUsesWith(instr->dest,
                                           module.CreateConstantZero(instr->dest->type));
              instr->Remove();
              changed = true;
              break;
            }
            if (bf.src_lsb == 0U && bf.dst_lsb == 0U && bf.width >= dst_bits) {
              instr->SetSrc1(s1->def->src1.value);
              changed = true;
              break;
            }
          }
          // Truncate(ZeroExtend/SignExtend(x, wide), dst) where dst >= x -> Extend(x, dst) or x
          if (s1->def != nullptr &&
              (s1->def->opcode == Opcode::kZeroExtend || s1->def->opcode == Opcode::kSignExtend)) {
            HIRValue* orig = s1->def->src1.value;
            const Opcode ext_op = s1->def->opcode;
            if (orig->type == instr->dest->type) {
              HIRInstr::ReplaceAllUsesWith(instr->dest, orig);
              instr->Remove();
              changed = true;
            } else if (TypeBitSize(instr->dest->type) > TypeBitSize(orig->type)) {
              instr->ReplaceOpcode(ext_op);
              instr->SetSrc1(orig);
              changed = true;
            } else {
              instr->SetSrc1(orig);
              changed = true;
            }
            break;
          }
          // CPU-OPT-7: Narrow pure bitwise cones (And/Or/Xor/Not) over extended sub-width values
          // directly to the truncated width so PPC64 64-bit logical ops over BE 16/32-bit loads
          // collapse to native 16/32-bit ops without ZeroExtend/Truncate barriers.
          bool has_extend_leaf = false;
          if (s1->def != nullptr && s1->def->block != nullptr &&
              CanNarrowBitwiseCone(s1, instr->dest->type, 0U, has_extend_leaf) && has_extend_leaf) {
            // Materialize the narrowed cone at `s1->def` (not `instr`) so it inherits `s1->def`'s
            // exact dominance over EVERY `kTruncate` user of `s1` — including earlier truncates in
            // the same block whose narrowing was unlocked by a later fold (e.g. And(And(x,C1),C2))
            // as well as truncates in sibling blocks dominated by `s1->def`.
            HIRValue* narrowed = MaterializeNarrowedBitwiseCone(module, s1->def->block, s1->def, s1,
                                                                instr->dest->type);
            Use* u = s1->use_head;
            while (u != nullptr) {
              Use* u_next = u->next;
              HIRInstr* trunc_user = u->instr;
              if (trunc_user != nullptr && trunc_user->opcode == Opcode::kTruncate &&
                  trunc_user->dest != nullptr && trunc_user->dest->type == instr->dest->type) {
                if (trunc_user == next) {
                  next = trunc_user->next;
                }
                HIRInstr::ReplaceAllUsesWith(trunc_user->dest, narrowed);
                trunc_user->Remove();
              }
              u = u_next;
            }
            changed = true;
          }
          break;
        }
        case Opcode::kConvert: {
          HIRValue* s1 = instr->src1.value;
          const ConvertFlags cflags = UnpackConvertFlags(instr->flags);
          if (cflags != ConvertFlags::kNone) {
            break;
          }
          if (instr->dest->type == TypeName::kFloat64 && s1->type == TypeName::kFloat32) {
            instr->dest->SetFlag(ValueFlags::kKnownExactFloat32);
            break;
          }
          if (instr->dest->type != TypeName::kFloat32 || s1->type != TypeName::kFloat64) {
            break;
          }

          // CPU-OPT-10: Direct unwrap of kConvert(val_f32, kFloat64) -> kFloat32.
          if (HIRValue* direct32 = UnwrapExactFloat32(module, s1); direct32 != nullptr) {
            HIRInstr::ReplaceAllUsesWith(instr->dest, direct32);
            instr->Remove();
            changed = true;
            break;
          }

          if (s1->def == nullptr) {
            break;
          }

          // Propagate through integer-predicate Select if not yet folded.
          // [S7-CPU-05.3]: Do NOT narrow kFpSelect (`fsel`) from f64 to f32 — under FPCR.FZ=1
          // (FPSCR.NI=1), narrowing f64 condition/arms to f32 would flush valid f32 subnormals
          // (which are normal f64 numbers inside Xenon FPRs) and invert `fsel`!
          if (s1->def->opcode == Opcode::kSelect) {
            HIRValue* cond = s1->def->src1.value;
            HIRValue* t32 = UnwrapExactFloat32(module, s1->def->src2.value);
            HIRValue* f32_arm = UnwrapExactFloat32(module, s1->def->src3.value);
            if (t32 != nullptr && f32_arm != nullptr) {
              instr->ReplaceOpcode(Opcode::kSelect, 0U);
              instr->SetSrc1(cond);
              instr->SetSrc2(t32);
              instr->SetSrc3(f32_arm);
              changed = true;
              break;
            }
          }

          // CPU-OPT-10: Narrow single-use f64 scalar FPU ops whose operands are all f32-exact
          // directly to kFloat32, eliminating 2-3 redundant FCVT instructions per op across
          // contiguous single-precision chains (lfs -> fmadds -> fadds -> stfs).
          if (!s1->HasSingleUse() || HasFlagConsumer(s1)) {
            break;
          }

          HIRInstr* prod = s1->def;
          HIRValue* narrowed32 = nullptr;

          const RoundingMode rm = UnpackConvertRounding(instr->flags);
          const bool default_or_dyn_rm =
              (rm == RoundingMode::kDynamic || rm == RoundingMode::kToNearest);
          // [S6-CPU-06]: Commuting FpNeg across rounding (`round(-fma) -> -round(fma)`) is ONLY
          // valid under symmetric (non-directed) rounding modes — NEVER RP (+Inf), RM (-Inf), or
          // kDynamic (which may select RP/RM at runtime via FPSCR.RN)!
          const bool symmetric_non_directed_rm =
              (rm == RoundingMode::kToNearest || rm == RoundingMode::kToZero);

          // Sign-bit ops (fneg / fabs) are rounding-mode independent.
          if (prod->opcode == Opcode::kFpNeg || prod->opcode == Opcode::kFpAbs) {
            if (HIRValue* a32 = UnwrapExactFloat32(module, prod->src1.value); a32 != nullptr) {
              narrowed32 = EmitUnaryF32Before(module, b, instr, prod->opcode, a32, prod->guest_pc);
            } else if (prod->opcode == Opcode::kFpNeg && symmetric_non_directed_rm &&
                       prod->src1.value != nullptr && prod->src1.value->def != nullptr &&
                       prod->src1.value->HasSingleUse() && !HasFlagConsumer(prod->src1.value) &&
                       (prod->src1.value->def->opcode == Opcode::kFpMulAdd ||
                        prod->src1.value->def->opcode == Opcode::kFpMulSub)) {
              // Symmetric rounding only: RoundToSingle(FpNeg(FpMulAdd/Sub(a, c, b))).
              HIRInstr* fma_def = prod->src1.value->def;
              HIRValue* a32 = UnwrapExactFloat32(module, fma_def->src1.value);
              HIRValue* b32 = UnwrapExactFloat32(module, fma_def->src2.value);
              HIRValue* c32 = UnwrapExactFloat32(module, fma_def->src3.value);
              if (a32 != nullptr && b32 != nullptr && c32 != nullptr) {
                HIRValue* fma32 = EmitTernaryF32Before(module, b, instr, fma_def->opcode, a32, b32,
                                                       c32, fma_def->guest_pc);
                narrowed32 =
                    EmitUnaryF32Before(module, b, instr, Opcode::kFpNeg, fma32, prod->guest_pc);
              }
            }
          } else if (default_or_dyn_rm) {
            switch (prod->opcode) {
              case Opcode::kFpSqrt: {
                if (HIRValue* a32 = UnwrapExactFloat32(module, prod->src1.value); a32 != nullptr) {
                  narrowed32 =
                      EmitUnaryF32Before(module, b, instr, Opcode::kFpSqrt, a32, prod->guest_pc);
                }
                break;
              }
              case Opcode::kFpAdd:
              case Opcode::kFpSub:
              case Opcode::kFpMul:
              case Opcode::kFpDiv: {
                HIRValue* a32 = UnwrapExactFloat32(module, prod->src1.value);
                HIRValue* b32 = UnwrapExactFloat32(module, prod->src2.value);
                if (a32 != nullptr && b32 != nullptr) {
                  narrowed32 =
                      EmitBinaryF32Before(module, b, instr, prod->opcode, a32, b32, prod->guest_pc);
                }
                break;
              }
              case Opcode::kFpMulAdd:
              case Opcode::kFpMulSub: {
                HIRValue* a32 = UnwrapExactFloat32(module, prod->src1.value);
                HIRValue* b32 = UnwrapExactFloat32(module, prod->src2.value);
                HIRValue* c32 = UnwrapExactFloat32(module, prod->src3.value);
                if (a32 != nullptr && b32 != nullptr && c32 != nullptr) {
                  narrowed32 = EmitTernaryF32Before(module, b, instr, prod->opcode, a32, b32, c32,
                                                    prod->guest_pc);
                }
                break;
              }
              default:
                break;
            }
          }

          if (narrowed32 != nullptr) {
            HIRInstr::ReplaceAllUsesWith(instr->dest, narrowed32);
            instr->Remove();
            changed = true;
          }
          break;
        }
        case Opcode::kFpCompareEq:
        case Opcode::kFpCompareLt:
        case Opcode::kFpCompareLe:
        case Opcode::kFpCompareGt:
        case Opcode::kFpCompareGe:
        case Opcode::kFpCompareUnordered: {
          // [S6-CPU-06]: Do NOT narrow f64 comparisons (`fcmpu`/`fcmpo`) to f32! On Xenon PPC,
          // FPRs always hold f64 values, so an f32 subnormal (e.g. 1e-40f) is a normal f64 and
          // compares non-zero even when FPSCR.NI=1; narrowing to ARM64 `fcmp s, s` under FPCR.FZ=1
          // would flush valid f32 subnormals to 0.0f and invert comparisons!
          break;
        }
        case Opcode::kZeroExtend: {
          HIRValue* s1 = instr->src1.value;
          if (s1->def != nullptr && s1->def->opcode == Opcode::kZeroExtend) {
            instr->SetSrc1(s1->def->src1.value);
            changed = true;
          }
          break;
        }
        case Opcode::kSignExtend: {
          HIRValue* s1 = instr->src1.value;
          if (s1->def != nullptr && s1->def->opcode == Opcode::kSignExtend) {
            instr->SetSrc1(s1->def->src1.value);
            changed = true;
          }
          break;
        }
        case Opcode::kCompareEq:
        case Opcode::kCompareNe: {
          HIRValue* s1 = instr->src1.value;
          HIRValue* s2 = instr->src2.value;
          if (s2->IsConstant() && s1->def != nullptr && s1->def->opcode == Opcode::kZeroExtend) {
            HIRValue* orig = s1->def->src1.value;
            const std::uint64_t max_val = FullTypeMask(orig->type);
            const std::uint64_t cmp_val = s2->ConstantMaskedUint64();
            if (cmp_val > max_val) {
              // Zero-extended value can never exceed max_val.
              const std::uint8_t result = instr->opcode == Opcode::kCompareNe ? 1U : 0U;
              HIRInstr::ReplaceAllUsesWith(instr->dest, module.CreateConstantUint8(result));
              instr->Remove();
              changed = true;
            } else {
              // Narrow comparison directly to original width.
              instr->SetSrc1(orig);
              instr->SetSrc2(module.CreateConstantInteger(orig->type, cmp_val));
              changed = true;
            }
          }
          break;
        }
        default:
          break;
      }

      instr = next;
    }
  }

  return changed;
}

}  // namespace xello::cpu::hir
