// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/hir/hir_pass.h"

#include <bit>
#include <cmath>
#include <cstdint>

namespace xello::cpu::hir {

namespace {

[[nodiscard]] bool HasFlagConsumer(const HIRValue* val) noexcept {
  for (const Use* u = val->use_head; u != nullptr; u = u->next) {
    if (u->instr != nullptr &&
        (u->instr->opcode == Opcode::kDidCarry || u->instr->opcode == Opcode::kDidSaturate)) {
      return true;
    }
  }
  return false;
}

// CPU-OPT-10: If `val64` is a kFloat64 value proven bit-exact in IEEE-754 binary32 (either a
// kConvert(v_f32, kFloat64) or a lossless f32 constant), returns its kFloat32 representation.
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
      // Quiet signaling NaN constants so folding matches IEEE-754 FCVT semantics.
      if ((bits & 0x7FC00000U) == 0x7F800000U && (bits & 0x003FFFFFU) != 0U) {
        return module.CreateConstantFloat32(std::bit_cast<float>(bits | 0x00400000U));
      }
    }
    return src32;
  }
  return nullptr;
}

}  // namespace

bool SimplificationPass::Run(HIRModule& module, const CompilerOptions& /*options*/) {
  bool changed = false;

  for (HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
    for (HIRInstr* instr = b->instr_head; instr != nullptr;) {
      HIRInstr* next = instr->next;
      const auto& info = instr->Info();
      if (!info.HasDest() || info.HasSideEffects()) {
        instr = next;
        continue;
      }

      // Canonicalize commutative binary ops so any constant sits in src2.
      if (info.IsCommutative() && info.src1 == OperandKind::kValue &&
          info.src2 == OperandKind::kValue && instr->src1.value->IsConstant() &&
          !instr->src2.value->IsConstant()) {
        HIRValue* lhs = instr->src1.value;
        HIRValue* rhs = instr->src2.value;
        instr->SetSrc1(rhs);
        instr->SetSrc2(lhs);
        changed = true;
      }

      HIRValue* s1 = info.src1 == OperandKind::kValue ? instr->src1.value : nullptr;
      HIRValue* s2 = info.src2 == OperandKind::kValue ? instr->src2.value : nullptr;
      HIRValue* s3 = info.src3 == OperandKind::kValue ? instr->src3.value : nullptr;
      HIRValue* replacement = nullptr;

      // Do not erase ops whose carry/saturation flag is explicitly queried.
      if (HasFlagConsumer(instr->dest)) {
        instr = next;
        continue;
      }

      switch (instr->opcode) {
        case Opcode::kAdd:
          if (s2->IsConstantZero()) {
            replacement = s1;
          }
          break;
        case Opcode::kSub:
          if (s2->IsConstantZero()) {
            replacement = s1;
          } else if (s1 == s2) {
            replacement = module.CreateConstantZero(instr->dest->type);
          }
          break;
        case Opcode::kMul:
          if (s2->IsConstantZero()) {
            replacement = module.CreateConstantZero(instr->dest->type);
          } else if (s2->IsConstantOne()) {
            replacement = s1;
          } else if (s2->IsConstantAllOnes()) {
            instr->ReplaceOpcode(Opcode::kNeg);
            instr->SetSrc1(s1);
            changed = true;
          }
          break;
        case Opcode::kDiv:
          if (s2->IsConstantOne()) {
            replacement = s1;
          }
          break;
        case Opcode::kAnd:
          if (s2->IsConstantZero()) {
            replacement = module.CreateConstantZero(instr->dest->type);
          } else if (s2->IsConstantAllOnes() || s1 == s2) {
            replacement = s1;
          }
          break;
        case Opcode::kOr:
          if (s2->IsConstantZero() || s1 == s2) {
            replacement = s1;
          } else if (s2->IsConstantAllOnes()) {
            replacement = s2;
          }
          break;
        case Opcode::kXor:
          if (s2->IsConstantZero()) {
            replacement = s1;
          } else if (s1 == s2) {
            replacement = module.CreateConstantZero(instr->dest->type);
          } else if (s2->IsConstantAllOnes()) {
            instr->ReplaceOpcode(Opcode::kNot);
            instr->SetSrc1(s1);
            changed = true;
          }
          break;
        case Opcode::kShl:
        case Opcode::kShr:
        case Opcode::kSha:
        case Opcode::kRotateLeft:
          if (s2->IsConstantZero()) {
            replacement = s1;
          }
          break;
        case Opcode::kBitfieldExtract: {
          const BitfieldImm bf = UnpackBitfieldImm(instr->src2.imm_u64);
          if (bf.src_lsb == 0U && bf.dst_lsb == 0U && bf.width == TypeBitSize(instr->dest->type)) {
            replacement = s1;
          }
          break;
        }
        case Opcode::kBitfieldInsert: {
          const BitfieldImm bf = UnpackBitfieldImm(instr->src3.imm_u64);
          if (bf.src_lsb == 0U && bf.dst_lsb == 0U && bf.width == TypeBitSize(instr->dest->type)) {
            replacement = s2;
          } else if (s1 == s2 && bf.src_lsb == bf.dst_lsb) {
            replacement = s1;
          } else if (s1->IsConstantZero()) {
            const std::uint64_t imm = instr->src3.imm_u64;
            instr->ReplaceOpcode(Opcode::kBitfieldExtract);
            instr->SetSrc1(s2);
            instr->src2.imm_u64 = imm;
            changed = true;
          }
          break;
        }
        case Opcode::kNeg:
          if (s1->def != nullptr && s1->def->opcode == Opcode::kNeg) {
            replacement = s1->def->src1.value;
          }
          break;
        case Opcode::kNot:
          if (s1->def != nullptr && s1->def->opcode == Opcode::kNot) {
            replacement = s1->def->src1.value;
          }
          break;
        case Opcode::kFpNeg:
          if (s1->def != nullptr && s1->def->opcode == Opcode::kFpNeg) {
            replacement = s1->def->src1.value;
          }
          break;
        case Opcode::kFpAbs:
          if (s1->def != nullptr && s1->def->opcode == Opcode::kFpAbs) {
            replacement = s1;
          }
          break;
        case Opcode::kByteSwap:
          if (instr->dest->type == TypeName::kInt8) {
            replacement = s1;
          } else if (s1->def != nullptr && s1->def->opcode == Opcode::kByteSwap) {
            replacement = s1->def->src1.value;
          }
          break;
        case Opcode::kCast:
          if (s1->type == instr->dest->type) {
            replacement = s1;
          } else if (s1->def != nullptr && s1->def->opcode == Opcode::kCast &&
                     s1->def->src1.value->type == instr->dest->type) {
            replacement = s1->def->src1.value;
          }
          break;
        case Opcode::kZeroExtend:
        case Opcode::kSignExtend:
          if (s1->type == instr->dest->type) {
            replacement = s1;
          }
          break;
        case Opcode::kTruncate:
          if (s1->type == instr->dest->type) {
            replacement = s1;
          } else if (s1->def != nullptr &&
                     (s1->def->opcode == Opcode::kZeroExtend ||
                      s1->def->opcode == Opcode::kSignExtend) &&
                     s1->def->src1.value->type == instr->dest->type) {
            replacement = s1->def->src1.value;
          }
          break;
        case Opcode::kConvert: {
          const ConvertFlags cflags = UnpackConvertFlags(instr->flags);
          if (cflags == ConvertFlags::kNone) {
            if (s1->type == instr->dest->type) {
              replacement = s1;
            } else if (instr->dest->type == TypeName::kFloat64 && s1->type == TypeName::kFloat32) {
              instr->dest->SetFlag(ValueFlags::kKnownExactFloat32);
            } else if (instr->dest->type == TypeName::kFloat32 && s1->type == TypeName::kFloat64) {
              // CPU-OPT-10: Fold kConvert(kConvert(val_f32, kFloat64), kFloat32) -> val_f32, and
              // propagate through Select / FpSelect when arms are f32-widened.
              if (HIRValue* f32 = UnwrapExactFloat32(module, s1); f32 != nullptr) {
                replacement = f32;
              } else if (s1->def != nullptr && s1->def->opcode == Opcode::kSelect) {
                HIRValue* cond = s1->def->src1.value;
                HIRValue* t32 = UnwrapExactFloat32(module, s1->def->src2.value);
                HIRValue* f32_arm = UnwrapExactFloat32(module, s1->def->src3.value);
                if (t32 != nullptr && f32_arm != nullptr) {
                  instr->ReplaceOpcode(Opcode::kSelect, 0U);
                  instr->SetSrc1(cond);
                  instr->SetSrc2(t32);
                  instr->SetSrc3(f32_arm);
                  changed = true;
                }
              } else if (s1->def != nullptr && s1->def->opcode == Opcode::kFpSelect) {
                HIRValue* c32 = UnwrapExactFloat32(module, s1->def->src1.value);
                HIRValue* t32 = UnwrapExactFloat32(module, s1->def->src2.value);
                HIRValue* f32_arm = UnwrapExactFloat32(module, s1->def->src3.value);
                if (c32 != nullptr && t32 != nullptr && f32_arm != nullptr) {
                  instr->ReplaceOpcode(Opcode::kFpSelect, 0U);
                  instr->SetSrc1(c32);
                  instr->SetSrc2(t32);
                  instr->SetSrc3(f32_arm);
                  changed = true;
                }
              }
            }
          }
          break;
        }
        case Opcode::kSelect:
          if (s2 == s3) {
            replacement = s2;
          } else if (instr->dest->type == TypeName::kFloat64 &&
                     (!s2->IsConstant() || !s3->IsConstant())) {
            HIRValue* cond = s1;
            HIRValue* t32 = UnwrapExactFloat32(module, s2);
            HIRValue* f32_arm = UnwrapExactFloat32(module, s3);
            if (t32 != nullptr && f32_arm != nullptr) {
              HIRInstr* sel32_ins = module.AllocInstr(Opcode::kSelect, 0U, instr->guest_pc);
              HIRValue* sel32 = module.AllocValue(TypeName::kFloat32);
              sel32->def = sel32_ins;
              sel32_ins->dest = sel32;
              sel32_ins->SetSrc1(cond);
              sel32_ins->SetSrc2(t32);
              sel32_ins->SetSrc3(f32_arm);
              b->InsertBefore(instr, sel32_ins);

              instr->ReplaceOpcode(Opcode::kConvert,
                                   PackConvertFlags(RoundingMode::kToNearest, ConvertFlags::kNone));
              instr->SetSrc1(sel32);
              instr->dest->SetFlag(ValueFlags::kKnownExactFloat32);
              changed = true;
            }
          }
          break;
        case Opcode::kFpSelect:
          if (s2 == s3) {
            replacement = s2;
          } else if (instr->dest->type == TypeName::kFloat64 &&
                     (!s1->IsConstant() || !s2->IsConstant() || !s3->IsConstant())) {
            HIRValue* c32 = UnwrapExactFloat32(module, s1);
            HIRValue* t32 = UnwrapExactFloat32(module, s2);
            HIRValue* f32_arm = UnwrapExactFloat32(module, s3);
            if (c32 != nullptr && t32 != nullptr && f32_arm != nullptr) {
              HIRInstr* sel32_ins = module.AllocInstr(Opcode::kFpSelect, 0U, instr->guest_pc);
              HIRValue* sel32 = module.AllocValue(TypeName::kFloat32);
              sel32->def = sel32_ins;
              sel32_ins->dest = sel32;
              sel32_ins->SetSrc1(c32);
              sel32_ins->SetSrc2(t32);
              sel32_ins->SetSrc3(f32_arm);
              b->InsertBefore(instr, sel32_ins);

              instr->ReplaceOpcode(Opcode::kConvert,
                                   PackConvertFlags(RoundingMode::kToNearest, ConvertFlags::kNone));
              instr->SetSrc1(sel32);
              instr->dest->SetFlag(ValueFlags::kKnownExactFloat32);
              changed = true;
            }
          }
          break;
        case Opcode::kCompareEq:
        case Opcode::kCompareSle:
        case Opcode::kCompareSge:
        case Opcode::kCompareUle:
        case Opcode::kCompareUge:
          if (s1 == s2) {
            replacement = module.CreateConstantUint8(1U);
          }
          break;
        case Opcode::kCompareNe:
        case Opcode::kCompareSlt:
        case Opcode::kCompareSgt:
        case Opcode::kCompareUlt:
        case Opcode::kCompareUgt:
          if (s1 == s2) {
            replacement = module.CreateConstantUint8(0U);
          }
          break;
        case Opcode::kVecAnd:
          if (s1 == s2 || s2->IsConstantAllOnes()) {
            replacement = s1;
          } else if (s2->IsConstantZero()) {
            replacement = module.CreateConstantVec128(Vec128::Zero());
          }
          break;
        case Opcode::kVecOr:
          if (s1 == s2 || s2->IsConstantZero()) {
            replacement = s1;
          } else if (s2->IsConstantAllOnes()) {
            replacement = s2;
          }
          break;
        case Opcode::kVecXor:
          if (s2->IsConstantZero()) {
            replacement = s1;
          } else if (s1 == s2) {
            replacement = module.CreateConstantVec128(Vec128::Zero());
          }
          break;
        case Opcode::kVecNot:
          if (s1->def != nullptr && s1->def->opcode == Opcode::kVecNot) {
            replacement = s1->def->src1.value;
          }
          break;
        case Opcode::kVecSelect:
          if (s2 == s3) {
            replacement = s2;
          }
          break;
        default:
          break;
      }

      if (replacement != nullptr) {
        HIRInstr::ReplaceAllUsesWith(instr->dest, replacement);
        instr->Remove();
        changed = true;
      }

      instr = next;
    }
  }

  return changed;
}

}  // namespace xello::cpu::hir
