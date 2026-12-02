// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/bit_ops.h"
#include "xello/base/endian.h"
#include "xello/cpu/hir/hir_pass.h"

#include "passes/hir_scratch.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

namespace xello::cpu::hir {

namespace {

[[nodiscard]] std::uint64_t MaskForType(TypeName type, std::uint64_t v) noexcept {
  switch (type) {
    case TypeName::kInt8:
      return v & 0xFFULL;
    case TypeName::kInt16:
      return v & 0xFFFFULL;
    case TypeName::kInt32:
      return v & 0xFFFFFFFFULL;
    case TypeName::kInt64:
    default:
      return v;
  }
}

// IEEE-754 round-to-nearest-even independent of the active host FPCR.RMode / FE_* state (H-2).
[[nodiscard]] double RoundNearestTiesToEven(double x) noexcept {
  if (!std::isfinite(x)) {
    return x;
  }
  constexpr double k_two_to_52 = 4503599627370496.0;
  if (std::fabs(x) >= k_two_to_52) {
    return x;
  }
  const double fl = std::floor(x);
  const double frac = x - fl;
  if (frac < 0.5) {
    return (fl == 0.0) ? std::copysign(0.0, x) : fl;
  }
  if (frac > 0.5) {
    const double ce = fl + 1.0;
    return (ce == 0.0) ? std::copysign(0.0, x) : ce;
  }
  const double half = fl * 0.5;
  const double res = (std::floor(half) == half) ? fl : (fl + 1.0);
  return (res == 0.0) ? std::copysign(0.0, x) : res;
}

[[nodiscard]] double ApplyRounding(double x, RoundingMode mode) noexcept {
  switch (mode) {
    case RoundingMode::kToNearest:
      return RoundNearestTiesToEven(x);
    case RoundingMode::kToZero:
      return std::trunc(x);
    case RoundingMode::kToPosInf:
      return std::ceil(x);
    case RoundingMode::kToNegInf:
      return std::floor(x);
    case RoundingMode::kDynamic:
      return RoundNearestTiesToEven(x);
  }
  return x;
}

struct ConvertResult {
  std::uint64_t bits = 0ULL;
  bool saturated = false;
};

[[nodiscard]] std::optional<ConvertResult> FoldConvertFloatToInt(double src, TypeName dst_type,
                                                                 RoundingMode mode,
                                                                 ConvertFlags flags) noexcept {
  if (mode == RoundingMode::kDynamic) {
    return std::nullopt;
  }
  const bool is_unsigned = HasConvertFlag(flags, ConvertFlags::kUnsigned);
  const bool saturate = HasConvertFlag(flags, ConvertFlags::kSaturate);
  const double rounded = ApplyRounding(src, mode);

  ConvertResult res{};
  if (dst_type == TypeName::kInt32) {
    if (is_unsigned) {
      constexpr auto k_max = static_cast<double>(std::numeric_limits<std::uint32_t>::max());
      if (std::isnan(rounded) || rounded < 0.0) {
        if (!saturate) {
          return std::nullopt;
        }
        res.bits = 0ULL;
        res.saturated = true;
      } else if (rounded > k_max) {
        if (!saturate) {
          return std::nullopt;
        }
        res.bits = std::numeric_limits<std::uint32_t>::max();
        res.saturated = true;
      } else {
        res.bits = static_cast<std::uint32_t>(rounded);
      }
      return res;
    }
    constexpr auto k_min = static_cast<double>(std::numeric_limits<std::int32_t>::min());
    constexpr auto k_max = static_cast<double>(std::numeric_limits<std::int32_t>::max());
    if (std::isnan(rounded) || rounded < k_min) {
      if (!saturate) {
        return std::nullopt;
      }
      res.bits = static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::min());
      res.saturated = true;
    } else if (rounded > k_max) {
      if (!saturate) {
        return std::nullopt;
      }
      res.bits = static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max());
      res.saturated = true;
    } else {
      res.bits = static_cast<std::uint32_t>(static_cast<std::int32_t>(rounded));
    }
    return res;
  }

  if (dst_type == TypeName::kInt64) {
    if (is_unsigned) {
      constexpr double k_max_u64 = 18446744073709551616.0;  // 2^64
      if (std::isnan(rounded) || rounded < 0.0) {
        if (!saturate) {
          return std::nullopt;
        }
        res.bits = 0ULL;
        res.saturated = true;
      } else if (rounded >= k_max_u64) {
        if (!saturate) {
          return std::nullopt;
        }
        res.bits = std::numeric_limits<std::uint64_t>::max();
        res.saturated = true;
      } else {
        res.bits = static_cast<std::uint64_t>(rounded);
      }
      return res;
    }
    constexpr double k_min_i64 = -9223372036854775808.0;  // -2^63
    constexpr double k_max_i64 = 9223372036854775808.0;   //  2^63
    if (std::isnan(rounded) || rounded < k_min_i64) {
      if (!saturate) {
        return std::nullopt;
      }
      res.bits = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::min());
      res.saturated = true;
    } else if (rounded >= k_max_i64) {
      if (!saturate) {
        return std::nullopt;
      }
      res.bits = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
      res.saturated = true;
    } else {
      res.bits = static_cast<std::uint64_t>(static_cast<std::int64_t>(rounded));
    }
    return res;
  }

  return std::nullopt;
}

void FoldDidCarryUsers(HIRModule& module, HIRValue* producer, bool carried,
                       HIRInstr*& next_cursor) {
  Use* cur = producer->use_head;
  while (cur != nullptr) {
    Use* next = cur->next;
    if (cur->instr != nullptr && cur->instr->opcode == Opcode::kDidCarry) {
      HIRInstr* dc = cur->instr;
      if (dc == next_cursor) {
        next_cursor = dc->next;
      }
      HIRValue* c = module.CreateConstantUint8(carried ? 1U : 0U);
      HIRInstr::ReplaceAllUsesWith(dc->dest, c);
      dc->Remove();
    }
    cur = next;
  }
}

void FoldDidSaturateUsers(HIRModule& module, HIRValue* producer, bool saturated,
                          HIRInstr*& next_cursor) {
  Use* cur = producer->use_head;
  while (cur != nullptr) {
    Use* next = cur->next;
    if (cur->instr != nullptr && cur->instr->opcode == Opcode::kDidSaturate) {
      HIRInstr* ds = cur->instr;
      if (ds == next_cursor) {
        next_cursor = ds->next;
      }
      HIRValue* c = module.CreateConstantUint8(saturated ? 1U : 0U);
      HIRInstr::ReplaceAllUsesWith(ds->dest, c);
      ds->Remove();
    }
    cur = next;
  }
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

bool ConstantPropagationPass::Run(HIRModule& module, const CompilerOptions& /*options*/) {
  bool changed = false;

  // Traverse blocks in cached RPO order when valid, otherwise direct module order (zero alloc!).
  detail::SmallBuffer<HIRBlock*, 64U> order;
  if (module.IsCfgValid() && !module.RpoBlocks().empty()) {
    for (HIRBlock* b : module.RpoBlocks()) {
      order.PushBack(b);
    }
  } else {
    for (HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
      order.PushBack(b);
    }
  }

  for (HIRBlock* b : order) {
    for (HIRInstr* instr = b->instr_head; instr != nullptr;) {
      HIRInstr* next = instr->next;
      const auto& info = instr->Info();
      if (!info.HasDest() || info.HasSideEffects()) {
        instr = next;
        continue;
      }

      HIRValue* s1 = info.src1 == OperandKind::kValue ? instr->src1.value : nullptr;
      HIRValue* s2 = info.src2 == OperandKind::kValue ? instr->src2.value : nullptr;
      HIRValue* s3 = info.src3 == OperandKind::kValue ? instr->src3.value : nullptr;
      HIRValue* folded = nullptr;

      // kAssign and kVecLoadConst directly forward their source value.
      if ((instr->opcode == Opcode::kAssign && !HasFlagConsumer(instr->dest)) ||
          (instr->opcode == Opcode::kVecLoadConst && s1 != nullptr && s1->IsConstant())) {
        folded = s1;
      } else if (instr->opcode == Opcode::kSelect && s1 != nullptr && s1->IsConstant()) {
        folded = s1->IsConstantZero() ? s3 : s2;
      } else if (instr->opcode == Opcode::kFpSelect && s1 != nullptr && s1->IsConstant()) {
        const double cond = s1->type == TypeName::kFloat32
                                ? static_cast<double>(s1->ConstantFloat32())
                                : s1->ConstantFloat64();
        folded = (!std::isnan(cond) && cond >= 0.0) ? s2 : s3;
      } else if (s1 != nullptr && s1->IsConstant() &&
                 (info.src2 != OperandKind::kValue || (s2 != nullptr && s2->IsConstant())) &&
                 (info.src3 != OperandKind::kValue || (s3 != nullptr && s3->IsConstant()))) {
        const TypeName dt = instr->dest->type;
        const std::uint32_t bits = TypeBitSize(dt);

        switch (instr->opcode) {
          case Opcode::kCast: {
            if (dt == TypeName::kFloat32) {
              folded = module.CreateConstantFloat32(std::bit_cast<float>(s1->ConstantUint32()));
            } else if (dt == TypeName::kFloat64) {
              folded = module.CreateConstantFloat64(std::bit_cast<double>(s1->ConstantUint64()));
            } else if (IsIntegerType(dt)) {
              folded = module.CreateConstantInteger(dt, s1->ConstantUint64());
            }
            break;
          }
          case Opcode::kZeroExtend:
            folded = module.CreateConstantInteger(dt, s1->ConstantMaskedUint64());
            break;
          case Opcode::kSignExtend:
            folded = module.CreateConstantInteger(
                dt, static_cast<std::uint64_t>(s1->ConstantSignedInt64()));
            break;
          case Opcode::kTruncate:
            folded = module.CreateConstantInteger(dt, s1->ConstantMaskedUint64());
            break;
          case Opcode::kConvert: {
            const auto mode = UnpackConvertRounding(instr->flags);
            const auto cf = UnpackConvertFlags(instr->flags);
            if (IsFloatType(s1->type) && IsFloatType(dt)) {
              const double dv = s1->type == TypeName::kFloat32
                                    ? static_cast<double>(s1->ConstantFloat32())
                                    : s1->ConstantFloat64();
              folded = dt == TypeName::kFloat32
                           ? module.CreateConstantFloat32(static_cast<float>(dv))
                           : module.CreateConstantFloat64(dv);
            } else if (IsIntegerType(s1->type) && IsFloatType(dt)) {
              const bool is_u = HasConvertFlag(cf, ConvertFlags::kUnsigned);
              const double dv = is_u ? static_cast<double>(s1->ConstantMaskedUint64())
                                     : static_cast<double>(s1->ConstantSignedInt64());
              folded = dt == TypeName::kFloat32
                           ? module.CreateConstantFloat32(static_cast<float>(dv))
                           : module.CreateConstantFloat64(dv);
            } else if (IsFloatType(s1->type) && IsIntegerType(dt)) {
              const double dv = s1->type == TypeName::kFloat32
                                    ? static_cast<double>(s1->ConstantFloat32())
                                    : s1->ConstantFloat64();
              if (const auto cr = FoldConvertFloatToInt(dv, dt, mode, cf); cr.has_value()) {
                FoldDidSaturateUsers(module, instr->dest, cr->saturated, next);
                folded = module.CreateConstantInteger(dt, cr->bits);
              }
            }
            break;
          }
          case Opcode::kRound: {
            const auto mode = static_cast<RoundingMode>(instr->flags & 0x0FU);
            if (mode != RoundingMode::kDynamic) {
              if (dt == TypeName::kFloat32) {
                folded = module.CreateConstantFloat32(static_cast<float>(
                    ApplyRounding(static_cast<double>(s1->ConstantFloat32()), mode)));
              } else if (dt == TypeName::kFloat64) {
                folded = module.CreateConstantFloat64(ApplyRounding(s1->ConstantFloat64(), mode));
              }
            }
            break;
          }
          case Opcode::kByteSwap: {
            if (dt == TypeName::kInt8) {
              folded = module.CreateConstantUint8(s1->ConstantUint8());
            } else if (dt == TypeName::kInt16) {
              folded = module.CreateConstantUint16(xello::base::ByteSwap(s1->ConstantUint16()));
            } else if (dt == TypeName::kInt32) {
              folded = module.CreateConstantUint32(xello::base::ByteSwap(s1->ConstantUint32()));
            } else if (dt == TypeName::kInt64) {
              folded = module.CreateConstantUint64(xello::base::ByteSwap(s1->ConstantUint64()));
            } else if (dt == TypeName::kVec128) {
              const auto w = s1->ConstantVec128().AsU32();
              folded = module.CreateConstantVec128(
                  Vec128::FromU32(xello::base::ByteSwap(w[0]), xello::base::ByteSwap(w[1]),
                                  xello::base::ByteSwap(w[2]), xello::base::ByteSwap(w[3])));
            }
            break;
          }
          case Opcode::kAdd: {
            const std::uint64_t a = s1->ConstantMaskedUint64();
            const std::uint64_t rhs = s2->ConstantMaskedUint64();
            const unsigned __int128 sum =
                static_cast<unsigned __int128>(a) + static_cast<unsigned __int128>(rhs);
            const bool carry = (sum >> bits) != 0U;
            FoldDidCarryUsers(module, instr->dest, carry, next);
            folded = module.CreateConstantInteger(dt, static_cast<std::uint64_t>(sum));
            break;
          }
          case Opcode::kAddWithCarry: {
            const std::uint64_t a = s1->ConstantMaskedUint64();
            const std::uint64_t rhs = s2->ConstantMaskedUint64();
            const std::uint64_t cin = s3->IsConstantZero() ? 0ULL : 1ULL;
            const unsigned __int128 sum = static_cast<unsigned __int128>(a) +
                                          static_cast<unsigned __int128>(rhs) +
                                          static_cast<unsigned __int128>(cin);
            const bool carry = (sum >> bits) != 0U;
            FoldDidCarryUsers(module, instr->dest, carry, next);
            folded = module.CreateConstantInteger(dt, static_cast<std::uint64_t>(sum));
            break;
          }
          case Opcode::kSub: {
            const std::uint64_t a = s1->ConstantMaskedUint64();
            const std::uint64_t rhs = s2->ConstantMaskedUint64();
            const bool no_borrow = a >= rhs;
            FoldDidCarryUsers(module, instr->dest, no_borrow, next);
            folded = module.CreateConstantInteger(dt, a - rhs);
            break;
          }
          case Opcode::kMul:
            folded = module.CreateConstantInteger(
                dt, s1->ConstantMaskedUint64() * s2->ConstantMaskedUint64());
            break;
          case Opcode::kMulHi: {
            const bool is_u =
                HasArithFlag(static_cast<ArithFlags>(instr->flags), ArithFlags::kUnsigned);
            if (is_u) {
              const unsigned __int128 prod =
                  static_cast<unsigned __int128>(s1->ConstantMaskedUint64()) *
                  static_cast<unsigned __int128>(s2->ConstantMaskedUint64());
              folded = module.CreateConstantInteger(dt, static_cast<std::uint64_t>(prod >> bits));
            } else {
              const __int128 prod = static_cast<__int128>(s1->ConstantSignedInt64()) *
                                    static_cast<__int128>(s2->ConstantSignedInt64());
              folded = module.CreateConstantInteger(
                  dt, static_cast<std::uint64_t>(static_cast<unsigned __int128>(prod) >> bits));
            }
            break;
          }
          case Opcode::kDiv: {
            const bool is_u =
                HasArithFlag(static_cast<ArithFlags>(instr->flags), ArithFlags::kUnsigned);
            if (is_u) {
              const std::uint64_t denom = s2->ConstantMaskedUint64();
              if (denom != 0ULL) {
                folded = module.CreateConstantInteger(dt, s1->ConstantMaskedUint64() / denom);
              }
            } else {
              const std::int64_t num = s1->ConstantSignedInt64();
              const std::int64_t denom = s2->ConstantSignedInt64();
              const auto min_val = static_cast<std::int64_t>(~0ULL << (bits - 1U));
              if (denom != 0 && (num != min_val || denom != -1)) {
                folded = module.CreateConstantInteger(dt, static_cast<std::uint64_t>(num / denom));
              }
            }
            break;
          }
          case Opcode::kNeg:
            folded = module.CreateConstantInteger(dt, 0ULL - s1->ConstantMaskedUint64());
            break;
          case Opcode::kAbs: {
            const std::int64_t sv = s1->ConstantSignedInt64();
            const std::uint64_t uv =
                sv < 0 ? (0ULL - static_cast<std::uint64_t>(sv)) : static_cast<std::uint64_t>(sv);
            folded = module.CreateConstantInteger(dt, uv);
            break;
          }
          case Opcode::kAnd:
            folded = module.CreateConstantInteger(
                dt, s1->ConstantMaskedUint64() & s2->ConstantMaskedUint64());
            break;
          case Opcode::kOr:
            folded = module.CreateConstantInteger(
                dt, s1->ConstantMaskedUint64() | s2->ConstantMaskedUint64());
            break;
          case Opcode::kXor:
            folded = module.CreateConstantInteger(
                dt, s1->ConstantMaskedUint64() ^ s2->ConstantMaskedUint64());
            break;
          case Opcode::kNot:
            folded = module.CreateConstantInteger(dt, ~s1->ConstantMaskedUint64());
            break;
          case Opcode::kShl: {
            const std::uint64_t sh = s2->ConstantMaskedUint64();
            const std::uint64_t res = sh >= bits ? 0ULL : (s1->ConstantMaskedUint64() << sh);
            folded = module.CreateConstantInteger(dt, res);
            break;
          }
          case Opcode::kShr: {
            const std::uint64_t sh = s2->ConstantMaskedUint64();
            const std::uint64_t res = sh >= bits ? 0ULL : (s1->ConstantMaskedUint64() >> sh);
            folded = module.CreateConstantInteger(dt, res);
            break;
          }
          case Opcode::kSha: {
            const std::uint64_t sh = s2->ConstantMaskedUint64();
            const std::uint64_t uval = s1->ConstantMaskedUint64();
            const bool is_neg = (uval >> (bits - 1U)) != 0ULL;
            std::uint64_t res = 0ULL;
            if (sh >= bits) {
              res = is_neg ? ~0ULL : 0ULL;
            } else if (sh == 0ULL) {
              res = uval;
            } else {
              res = (uval >> sh) | (is_neg ? (~0ULL << (bits - sh)) : 0ULL);
            }
            folded = module.CreateConstantInteger(dt, res);
            break;
          }
          case Opcode::kRotateLeft: {
            const int sh = static_cast<int>(s2->ConstantMaskedUint64() & (bits - 1U));
            std::uint64_t res = 0ULL;
            if (dt == TypeName::kInt8) {
              res = xello::base::RotateLeft(s1->ConstantUint8(), sh);
            } else if (dt == TypeName::kInt16) {
              res = xello::base::RotateLeft(s1->ConstantUint16(), sh);
            } else if (dt == TypeName::kInt32) {
              res = xello::base::RotateLeft(s1->ConstantUint32(), sh);
            } else {
              res = xello::base::RotateLeft(s1->ConstantUint64(), sh);
            }
            folded = module.CreateConstantInteger(dt, res);
            break;
          }
          case Opcode::kCountLeadingZeros: {
            std::uint32_t clz = 0U;
            if (dt == TypeName::kInt8) {
              clz = xello::base::CountLeadingZeros(s1->ConstantUint8());
            } else if (dt == TypeName::kInt16) {
              clz = xello::base::CountLeadingZeros(s1->ConstantUint16());
            } else if (dt == TypeName::kInt32) {
              clz = xello::base::CountLeadingZeros(s1->ConstantUint32());
            } else {
              clz = xello::base::CountLeadingZeros(s1->ConstantUint64());
            }
            folded = module.CreateConstantInteger(dt, clz);
            break;
          }
          case Opcode::kPopCount:
            folded =
                module.CreateConstantInteger(dt, xello::base::PopCount(s1->ConstantMaskedUint64()));
            break;
          case Opcode::kCompareEq:
            folded = module.CreateConstantUint8(
                s1->ConstantMaskedUint64() == s2->ConstantMaskedUint64() ? 1U : 0U);
            break;
          case Opcode::kCompareNe:
            folded = module.CreateConstantUint8(
                s1->ConstantMaskedUint64() != s2->ConstantMaskedUint64() ? 1U : 0U);
            break;
          case Opcode::kCompareSlt:
            folded = module.CreateConstantUint8(
                s1->ConstantSignedInt64() < s2->ConstantSignedInt64() ? 1U : 0U);
            break;
          case Opcode::kCompareSle:
            folded = module.CreateConstantUint8(
                s1->ConstantSignedInt64() <= s2->ConstantSignedInt64() ? 1U : 0U);
            break;
          case Opcode::kCompareSgt:
            folded = module.CreateConstantUint8(
                s1->ConstantSignedInt64() > s2->ConstantSignedInt64() ? 1U : 0U);
            break;
          case Opcode::kCompareSge:
            folded = module.CreateConstantUint8(
                s1->ConstantSignedInt64() >= s2->ConstantSignedInt64() ? 1U : 0U);
            break;
          case Opcode::kCompareUlt:
            folded = module.CreateConstantUint8(
                s1->ConstantMaskedUint64() < s2->ConstantMaskedUint64() ? 1U : 0U);
            break;
          case Opcode::kCompareUle:
            folded = module.CreateConstantUint8(
                s1->ConstantMaskedUint64() <= s2->ConstantMaskedUint64() ? 1U : 0U);
            break;
          case Opcode::kCompareUgt:
            folded = module.CreateConstantUint8(
                s1->ConstantMaskedUint64() > s2->ConstantMaskedUint64() ? 1U : 0U);
            break;
          case Opcode::kCompareUge:
            folded = module.CreateConstantUint8(
                s1->ConstantMaskedUint64() >= s2->ConstantMaskedUint64() ? 1U : 0U);
            break;
          case Opcode::kExtractBit: {
            const std::uint32_t src_bits = TypeBitSize(s1->type);
            const std::uint64_t idx = s2->ConstantMaskedUint64();
            const std::uint8_t bit =
                idx < src_bits ? static_cast<std::uint8_t>((s1->ConstantMaskedUint64() >> idx) & 1U)
                               : 0U;
            folded = module.CreateConstantUint8(bit);
            break;
          }
          case Opcode::kSetBit: {
            const std::uint64_t idx = s2->ConstantMaskedUint64();
            std::uint64_t val = s1->ConstantMaskedUint64();
            if (idx < bits) {
              const std::uint64_t mask = 1ULL << idx;
              if (s3->IsConstantZero()) {
                val &= ~mask;
              } else {
                val |= mask;
              }
            }
            folded = module.CreateConstantInteger(dt, val);
            break;
          }
          case Opcode::kBitfieldExtract: {
            const BitfieldImm bf = UnpackBitfieldImm(instr->src2.imm_u64);
            const auto field_mask = xello::base::BitMask<std::uint64_t>(bf.width);
            const std::uint64_t extracted =
                ((s1->ConstantMaskedUint64() >> bf.src_lsb) & field_mask) << bf.dst_lsb;
            folded = module.CreateConstantInteger(dt, extracted);
            break;
          }
          case Opcode::kBitfieldInsert: {
            const BitfieldImm bf = UnpackBitfieldImm(instr->src3.imm_u64);
            const auto field_mask = xello::base::BitMask<std::uint64_t>(bf.width);
            const std::uint64_t dst_mask = field_mask << bf.dst_lsb;
            const std::uint64_t base_val = s1->ConstantMaskedUint64();
            const std::uint64_t src_bits = ((s2->ConstantMaskedUint64() >> bf.src_lsb) & field_mask)
                                           << bf.dst_lsb;
            folded = module.CreateConstantInteger(dt, (base_val & ~dst_mask) | src_bits);
            break;
          }
          case Opcode::kFpAdd:
            folded =
                dt == TypeName::kFloat32
                    ? module.CreateConstantFloat32(s1->ConstantFloat32() + s2->ConstantFloat32())
                    : module.CreateConstantFloat64(s1->ConstantFloat64() + s2->ConstantFloat64());
            break;
          case Opcode::kFpSub:
            folded =
                dt == TypeName::kFloat32
                    ? module.CreateConstantFloat32(s1->ConstantFloat32() - s2->ConstantFloat32())
                    : module.CreateConstantFloat64(s1->ConstantFloat64() - s2->ConstantFloat64());
            break;
          case Opcode::kFpMul:
            folded =
                dt == TypeName::kFloat32
                    ? module.CreateConstantFloat32(s1->ConstantFloat32() * s2->ConstantFloat32())
                    : module.CreateConstantFloat64(s1->ConstantFloat64() * s2->ConstantFloat64());
            break;
          case Opcode::kFpDiv:
            folded =
                dt == TypeName::kFloat32
                    ? module.CreateConstantFloat32(s1->ConstantFloat32() / s2->ConstantFloat32())
                    : module.CreateConstantFloat64(s1->ConstantFloat64() / s2->ConstantFloat64());
            break;
          case Opcode::kFpMulAdd:
            folded =
                dt == TypeName::kFloat32
                    ? module.CreateConstantFloat32(std::fma(
                          s1->ConstantFloat32(), s2->ConstantFloat32(), s3->ConstantFloat32()))
                    : module.CreateConstantFloat64(std::fma(
                          s1->ConstantFloat64(), s2->ConstantFloat64(), s3->ConstantFloat64()));
            break;
          case Opcode::kFpMulSub:
            folded =
                dt == TypeName::kFloat32
                    ? module.CreateConstantFloat32(std::fma(
                          s1->ConstantFloat32(), s2->ConstantFloat32(), -s3->ConstantFloat32()))
                    : module.CreateConstantFloat64(std::fma(
                          s1->ConstantFloat64(), s2->ConstantFloat64(), -s3->ConstantFloat64()));
            break;
          case Opcode::kFpNeg:
            folded = dt == TypeName::kFloat32
                         ? module.CreateConstantFloat32(-s1->ConstantFloat32())
                         : module.CreateConstantFloat64(-s1->ConstantFloat64());
            break;
          case Opcode::kFpAbs:
            folded = dt == TypeName::kFloat32
                         ? module.CreateConstantFloat32(std::fabs(s1->ConstantFloat32()))
                         : module.CreateConstantFloat64(std::fabs(s1->ConstantFloat64()));
            break;
          case Opcode::kFpSqrt:
            folded = dt == TypeName::kFloat32
                         ? module.CreateConstantFloat32(std::sqrt(s1->ConstantFloat32()))
                         : module.CreateConstantFloat64(std::sqrt(s1->ConstantFloat64()));
            break;
          case Opcode::kFpMin:
            folded = dt == TypeName::kFloat32 ? module.CreateConstantFloat32(std::fmin(
                                                    s1->ConstantFloat32(), s2->ConstantFloat32()))
                                              : module.CreateConstantFloat64(std::fmin(
                                                    s1->ConstantFloat64(), s2->ConstantFloat64()));
            break;
          case Opcode::kFpMax:
            folded = dt == TypeName::kFloat32 ? module.CreateConstantFloat32(std::fmax(
                                                    s1->ConstantFloat32(), s2->ConstantFloat32()))
                                              : module.CreateConstantFloat64(std::fmax(
                                                    s1->ConstantFloat64(), s2->ConstantFloat64()));
            break;
          case Opcode::kFpCompareEq:
          case Opcode::kFpCompareLt:
          case Opcode::kFpCompareLe:
          case Opcode::kFpCompareGt:
          case Opcode::kFpCompareGe:
          case Opcode::kFpCompareUnordered: {
            const double a = s1->type == TypeName::kFloat32
                                 ? static_cast<double>(s1->ConstantFloat32())
                                 : s1->ConstantFloat64();
            const double b_val = s2->type == TypeName::kFloat32
                                     ? static_cast<double>(s2->ConstantFloat32())
                                     : s2->ConstantFloat64();
            bool cmp = false;
            if (instr->opcode == Opcode::kFpCompareEq) {
              cmp = (a == b_val);
            } else if (instr->opcode == Opcode::kFpCompareLt) {
              cmp = (a < b_val);
            } else if (instr->opcode == Opcode::kFpCompareLe) {
              cmp = (a <= b_val);
            } else if (instr->opcode == Opcode::kFpCompareGt) {
              cmp = (a > b_val);
            } else if (instr->opcode == Opcode::kFpCompareGe) {
              cmp = (a >= b_val);
            } else {
              cmp = std::isnan(a) || std::isnan(b_val);
            }
            folded = module.CreateConstantUint8(cmp ? 1U : 0U);
            break;
          }
          case Opcode::kFpIsNan: {
            const bool is_nan = s1->type == TypeName::kFloat32 ? std::isnan(s1->ConstantFloat32())
                                                               : std::isnan(s1->ConstantFloat64());
            folded = module.CreateConstantUint8(is_nan ? 1U : 0U);
            break;
          }
          case Opcode::kVecAnd: {
            const auto a = s1->ConstantVec128().AsU64();
            const auto b_val = s2->ConstantVec128().AsU64();
            folded = module.CreateConstantVec128(Vec128::FromU64(a[0] & b_val[0], a[1] & b_val[1]));
            break;
          }
          case Opcode::kVecAndNot: {
            const auto a = s1->ConstantVec128().AsU64();
            const auto b_val = s2->ConstantVec128().AsU64();
            folded =
                module.CreateConstantVec128(Vec128::FromU64(a[0] & ~b_val[0], a[1] & ~b_val[1]));
            break;
          }
          case Opcode::kVecOr: {
            const auto a = s1->ConstantVec128().AsU64();
            const auto b_val = s2->ConstantVec128().AsU64();
            folded = module.CreateConstantVec128(Vec128::FromU64(a[0] | b_val[0], a[1] | b_val[1]));
            break;
          }
          case Opcode::kVecXor: {
            const auto a = s1->ConstantVec128().AsU64();
            const auto b_val = s2->ConstantVec128().AsU64();
            folded = module.CreateConstantVec128(Vec128::FromU64(a[0] ^ b_val[0], a[1] ^ b_val[1]));
            break;
          }
          case Opcode::kVecNot: {
            const auto a = s1->ConstantVec128().AsU64();
            folded = module.CreateConstantVec128(Vec128::FromU64(~a[0], ~a[1]));
            break;
          }
          case Opcode::kVecPermute: {
            const auto v1 = s1->ConstantVec128().AsU8();
            const auto v2 = s2->ConstantVec128().AsU8();
            const auto ctrl = s3->ConstantVec128().AsU8();
            std::array<std::uint8_t, 16> out{};
            for (std::size_t i = 0U; i < 16U; ++i) {
              const std::uint8_t idx = ctrl[i] & 0x1FU;
              out[i] = idx < 16U ? v1[idx] : v2[idx - 16U];
            }
            folded = module.CreateConstantVec128(Vec128::FromBytes(out));
            break;
          }
          case Opcode::kVecSwizzle: {
            const auto v = s1->ConstantVec128().AsU32();
            const auto mask = static_cast<std::uint32_t>(instr->src2.imm_u64);
            folded = module.CreateConstantVec128(Vec128::FromU32(
                v[mask & 3U], v[(mask >> 2U) & 3U], v[(mask >> 4U) & 3U], v[(mask >> 6U) & 3U]));
            break;
          }
          default:
            break;
        }
      }

      if (folded != nullptr) {
        if (folded->IsConstant() && IsIntegerType(folded->type)) {
          const std::uint64_t val = MaskForType(folded->type, folded->ConstantMaskedUint64());
          if (val < 0xA0000000ULL) {
            folded->SetFlag(ValueFlags::kKnownVirtualLow);
          } else if (val < 0xE0000000ULL) {
            folded->SetFlag(ValueFlags::kKnownPhysicalDirect);
          }
        }
        HIRInstr::ReplaceAllUsesWith(instr->dest, folded);
        instr->Remove();
        changed = true;
      }

      instr = next;
    }
  }

  return changed;
}

}  // namespace xello::cpu::hir
