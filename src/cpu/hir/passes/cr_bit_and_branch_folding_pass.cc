// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/hir/hir_pass.h"

#include <cstdint>
#include <utility>

namespace xello::cpu::hir {

namespace {

[[nodiscard]] bool IsIntCompareOpcode(Opcode op) noexcept {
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
      return true;
    default:
      return false;
  }
}

[[nodiscard]] Opcode InvertIntCompare(Opcode op) noexcept {
  switch (op) {
    case Opcode::kCompareEq:
      return Opcode::kCompareNe;
    case Opcode::kCompareNe:
      return Opcode::kCompareEq;
    case Opcode::kCompareSlt:
      return Opcode::kCompareSge;
    case Opcode::kCompareSle:
      return Opcode::kCompareSgt;
    case Opcode::kCompareSgt:
      return Opcode::kCompareSle;
    case Opcode::kCompareSge:
      return Opcode::kCompareSlt;
    case Opcode::kCompareUlt:
      return Opcode::kCompareUge;
    case Opcode::kCompareUle:
      return Opcode::kCompareUgt;
    case Opcode::kCompareUgt:
      return Opcode::kCompareUle;
    case Opcode::kCompareUge:
      return Opcode::kCompareUlt;
    default:
      return op;
  }
}

[[nodiscard]] bool IsKnownBooleanProducer(const HIRValue* val, const CompilerOptions& options,
                                          std::uint32_t depth = 0U) noexcept {
  if (val == nullptr || depth > 4U) {
    return false;
  }
  if (val->IsConstant()) {
    return IsIntegerType(val->type) && val->ConstantMaskedUint64() <= 1ULL;
  }
  if (val->def == nullptr) {
    return false;
  }
  const HIRInstr* def = val->def;
  switch (def->opcode) {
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
    case Opcode::kLoadContext:
      return val->type == TypeName::kInt8 &&
             options.IsKnownBooleanContextOffset(static_cast<std::uint32_t>(def->src1.offset));
    case Opcode::kAssign:
      return IsKnownBooleanProducer(def->src1.value, options, depth + 1U);
    case Opcode::kAnd: {
      if (def->src2.value != nullptr && def->src2.value->IsConstantOne()) {
        return true;
      }
      if (def->src1.value != nullptr && def->src1.value->IsConstantOne()) {
        return true;
      }
      return IsKnownBooleanProducer(def->src1.value, options, depth + 1U) &&
             IsKnownBooleanProducer(def->src2.value, options, depth + 1U);
    }
    case Opcode::kOr:
    case Opcode::kXor:
      return IsKnownBooleanProducer(def->src1.value, options, depth + 1U) &&
             IsKnownBooleanProducer(def->src2.value, options, depth + 1U);
    default:
      return false;
  }
}

struct BitTraceResult {
  bool resolved = false;
  bool is_known_zero = false;
  bool is_known_one = false;
  HIRValue* bit_value = nullptr;  // 1-bit i8 producer
};

[[nodiscard]] BitTraceResult TracePackedBit(HIRValue* val, std::uint32_t bit_pos,
                                            const CompilerOptions& options,
                                            std::uint32_t depth = 0U) noexcept {
  if (val == nullptr || depth > 8U) {
    return {};
  }
  if (val->IsConstant() && IsIntegerType(val->type)) {
    if (bit_pos >= 64U) {
      return {.resolved = true, .is_known_zero = true};
    }
    const bool is_one = ((val->ConstantMaskedUint64() >> bit_pos) & 1ULL) != 0ULL;
    return {.resolved = true, .is_known_zero = !is_one, .is_known_one = is_one};
  }
  if (val->def == nullptr) {
    return {};
  }

  const HIRInstr* def = val->def;
  switch (def->opcode) {
    case Opcode::kAssign:
      return TracePackedBit(def->src1.value, bit_pos, options, depth + 1U);

    case Opcode::kZeroExtend: {
      HIRValue* src = def->src1.value;
      if (src == nullptr) {
        return {};
      }
      if (src->type == TypeName::kInt8 && IsKnownBooleanProducer(src, options)) {
        if (bit_pos == 0U) {
          return {.resolved = true, .bit_value = src};
        }
        return {.resolved = true, .is_known_zero = true};
      }
      if (bit_pos >= TypeBitSize(src->type)) {
        return {.resolved = true, .is_known_zero = true};
      }
      return TracePackedBit(src, bit_pos, options, depth + 1U);
    }

    case Opcode::kShl: {
      HIRValue* sh_val = def->src2.value;
      if (sh_val == nullptr || !sh_val->IsConstant()) {
        return {};
      }
      const std::uint64_t sh = sh_val->ConstantMaskedUint64();
      const std::uint32_t dst_bits = TypeBitSize(val->type);
      if (sh >= dst_bits || bit_pos < sh) {
        return {.resolved = true, .is_known_zero = true};
      }
      return TracePackedBit(def->src1.value, bit_pos - static_cast<std::uint32_t>(sh), options,
                            depth + 1U);
    }

    case Opcode::kAnd: {
      HIRValue* lhs = def->src1.value;
      HIRValue* rhs = def->src2.value;
      if (lhs == nullptr || rhs == nullptr) {
        return {};
      }
      if (rhs->IsConstant() && IsIntegerType(rhs->type)) {
        if (bit_pos >= 64U || ((rhs->ConstantMaskedUint64() >> bit_pos) & 1ULL) == 0ULL) {
          return {.resolved = true, .is_known_zero = true};
        }
        return TracePackedBit(lhs, bit_pos, options, depth + 1U);
      }
      if (lhs->IsConstant() && IsIntegerType(lhs->type)) {
        if (bit_pos >= 64U || ((lhs->ConstantMaskedUint64() >> bit_pos) & 1ULL) == 0ULL) {
          return {.resolved = true, .is_known_zero = true};
        }
        return TracePackedBit(rhs, bit_pos, options, depth + 1U);
      }
      return {};
    }

    case Opcode::kOr: {
      const BitTraceResult lhs = TracePackedBit(def->src1.value, bit_pos, options, depth + 1U);
      const BitTraceResult rhs = TracePackedBit(def->src2.value, bit_pos, options, depth + 1U);
      if (lhs.is_known_one || rhs.is_known_one) {
        return {.resolved = true, .is_known_one = true};
      }
      if (!lhs.resolved || !rhs.resolved) {
        return {};
      }
      if (lhs.is_known_zero && rhs.is_known_zero) {
        return {.resolved = true, .is_known_zero = true};
      }
      if (lhs.is_known_zero && rhs.bit_value != nullptr) {
        return rhs;
      }
      if (rhs.is_known_zero && lhs.bit_value != nullptr) {
        return lhs;
      }
      if (lhs.bit_value != nullptr && lhs.bit_value == rhs.bit_value) {
        return lhs;
      }
      return {};
    }

    case Opcode::kSetBit: {
      HIRValue* idx_val = def->src2.value;
      if (idx_val == nullptr || !idx_val->IsConstant()) {
        return {};
      }
      const std::uint64_t idx = idx_val->ConstantMaskedUint64();
      if (idx == bit_pos) {
        HIRValue* bit_src = def->src3.value;
        if (bit_src == nullptr) {
          return {};
        }
        if (bit_src->IsConstant()) {
          const bool is_one = !bit_src->IsConstantZero();
          return {.resolved = true, .is_known_zero = !is_one, .is_known_one = is_one};
        }
        if (bit_src->type == TypeName::kInt8 && IsKnownBooleanProducer(bit_src, options)) {
          return {.resolved = true, .bit_value = bit_src};
        }
        return {};
      }
      return TracePackedBit(def->src1.value, bit_pos, options, depth + 1U);
    }

    case Opcode::kBitfieldExtract: {
      const BitfieldImm bf = UnpackBitfieldImm(def->src2.imm_u64);
      if (bit_pos < bf.dst_lsb || bit_pos >= static_cast<std::uint32_t>(bf.dst_lsb) + bf.width) {
        return {.resolved = true, .is_known_zero = true};
      }
      const std::uint32_t src_bit = static_cast<std::uint32_t>(bf.src_lsb) + (bit_pos - bf.dst_lsb);
      return TracePackedBit(def->src1.value, src_bit, options, depth + 1U);
    }

    default:
      return {};
  }
}

}  // namespace

bool CrBitAndBranchFoldingPass::Run(HIRModule& module, const CompilerOptions& options) {
  if (module.EntryBlock() == nullptr) {
    return false;
  }

  if (!module.IsCfgValid()) {
    ControlFlowAnalysisPass cfa;
    cfa.Run(module, options);
  }

  bool changed = false;

  for (HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
    for (HIRInstr* instr = b->instr_head; instr != nullptr;) {
      HIRInstr* next = instr->next;

      // 1. Fold ExtractBit(packed_cr, const_bit) -> originating 1-bit comparison / SC / XER bit.
      if (instr->opcode == Opcode::kExtractBit && instr->src2.value != nullptr &&
          instr->src2.value->IsConstant()) {
        const std::uint64_t raw_pos = instr->src2.value->ConstantMaskedUint64();
        const std::uint32_t bit_pos = raw_pos >= 64ULL ? 64U : static_cast<std::uint32_t>(raw_pos);
        const BitTraceResult traced = TracePackedBit(instr->src1.value, bit_pos, options);
        if (traced.resolved) {
          if (traced.is_known_zero || traced.is_known_one) {
            HIRValue* c = module.CreateConstantUint8(traced.is_known_one ? 1U : 0U);
            HIRInstr::ReplaceAllUsesWith(instr->dest, c);
            instr->Remove();
            changed = true;
            instr = next;
            continue;
          }
          if (traced.bit_value != nullptr && traced.bit_value->type == instr->dest->type &&
              (traced.bit_value->def == nullptr || traced.bit_value->def->block == nullptr ||
               traced.bit_value->def->block == b || traced.bit_value->def->block->Dominates(b))) {
            HIRInstr::ReplaceAllUsesWith(instr->dest, traced.bit_value);
            instr->Remove();
            changed = true;
            instr = next;
            continue;
          }
        }
      }

      // 2. Fold Xor(Compare*(a, b), 1) -> inverted Compare*(a, b) when single-use, and fold
      //    Xor(const, 1) created when ExtractBit above resolved to a constant bit.
      if (instr->opcode == Opcode::kXor && instr->dest != nullptr &&
          instr->dest->type == TypeName::kInt8 && instr->src1.value != nullptr &&
          instr->src2.value != nullptr) {
        HIRValue* lhs = instr->src1.value;
        HIRValue* rhs = instr->src2.value;
        if (lhs->IsConstantOne() && !rhs->IsConstant()) {
          std::swap(lhs, rhs);
        }
        if (rhs->IsConstantOne()) {
          if (lhs->IsConstant()) {
            const auto flipped =
                static_cast<std::uint8_t>((lhs->ConstantMaskedUint64() ^ 1ULL) & 0xFFULL);
            HIRInstr::ReplaceAllUsesWith(instr->dest, module.CreateConstantUint8(flipped));
            instr->Remove();
            changed = true;
            instr = next;
            continue;
          }
          if (lhs->def != nullptr && IsIntCompareOpcode(lhs->def->opcode) && lhs->HasSingleUse()) {
            lhs->def->opcode = InvertIntCompare(lhs->def->opcode);
            HIRInstr::ReplaceAllUsesWith(instr->dest, lhs);
            instr->Remove();
            changed = true;
            instr = next;
            continue;
          }
        }
      }

      // 3. Fold BranchTrue/False(Xor(bool_val, 1), lbl) -> flipped BranchFalse/True(bool_val, lbl).
      if (instr->opcode == Opcode::kBranchTrue || instr->opcode == Opcode::kBranchFalse) {
        while (instr->src1.value != nullptr && instr->src1.value->def != nullptr &&
               instr->src1.value->def->opcode == Opcode::kXor) {
          HIRInstr* xor_def = instr->src1.value->def;
          HIRValue* a = xor_def->src1.value;
          HIRValue* c = xor_def->src2.value;
          if (a == nullptr || c == nullptr) {
            break;
          }
          if (a->IsConstantOne() && !c->IsConstant()) {
            std::swap(a, c);
          }
          if (!c->IsConstantOne() || !IsKnownBooleanProducer(a, options)) {
            break;
          }
          instr->opcode =
              (instr->opcode == Opcode::kBranchTrue) ? Opcode::kBranchFalse : Opcode::kBranchTrue;
          instr->SetSrc1(a);
          changed = true;
        }
      }

      instr = next;
    }
  }

  return changed;
}

}  // namespace xello::cpu::hir
