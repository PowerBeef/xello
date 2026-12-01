// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/bit_ops.h"
#include "xello/cpu/hir/hir_pass.h"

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
          // Truncate(ZeroExtend(x, wide), dst) where dst >= x -> ZeroExtend(x, dst) or x
          if (s1->def != nullptr && s1->def->opcode == Opcode::kZeroExtend) {
            HIRValue* orig = s1->def->src1.value;
            if (orig->type == instr->dest->type) {
              HIRInstr::ReplaceAllUsesWith(instr->dest, orig);
              instr->Remove();
              changed = true;
            } else if (TypeBitSize(instr->dest->type) > TypeBitSize(orig->type)) {
              instr->ReplaceOpcode(Opcode::kZeroExtend);
              instr->SetSrc1(orig);
              changed = true;
            } else {
              instr->SetSrc1(orig);
              changed = true;
            }
          }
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
