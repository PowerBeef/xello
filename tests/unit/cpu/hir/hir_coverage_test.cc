// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/cpu/hir/hir_builder.h"
#include "xmetal/cpu/hir/hir_module.h"
#include "xmetal/cpu/hir/hir_pass.h"
#include "xmetal/cpu/hir/hir_types.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

using namespace xmetal::cpu::hir;

namespace {

std::unordered_map<std::uint64_t, const HIRValue*> CollectStoredContext(const HIRModule& mod) {
  std::unordered_map<std::uint64_t, const HIRValue*> out;
  for (const HIRBlock* b = mod.EntryBlock(); b != nullptr; b = b->next) {
    for (const HIRInstr* i = b->instr_head; i != nullptr; i = i->next) {
      if (i->opcode == Opcode::kStoreContext) {
        out[i->src1.offset] = i->src2.value;
      }
    }
  }
  return out;
}

std::size_t CountOp(const HIRModule& mod, Opcode op) {
  std::size_t n = 0U;
  for (const HIRBlock* b = mod.EntryBlock(); b != nullptr; b = b->next) {
    for (const HIRInstr* i = b->instr_head; i != nullptr; i = i->next) {
      if (i->opcode == op) {
        ++n;
      }
    }
  }
  return n;
}

}  // namespace

TEST_CASE("ConstantPropagationPass exhaustive opcode and edge-case folding", "[hir]") {
  HIRBuilder b;
  const double nan_d = std::numeric_limits<double>::quiet_NaN();
  const float nan_f = std::numeric_limits<float>::quiet_NaN();

  // Casts, extends, truncates, byteswaps across all widths
  b.StoreContext(0U, b.Assign(b.LoadConstantInt32(123)));
  b.StoreContext(4U, b.Cast(b.LoadConstantUint32(0x3F800000U), TypeName::kFloat32));
  b.StoreContext(8U, b.Cast(b.LoadConstantUint64(0x4000000000000000ULL), TypeName::kFloat64));
  b.StoreContext(16U, b.Cast(b.LoadConstantFloat32(1.0F), TypeName::kInt32));
  b.StoreContext(20U, b.ZeroExtend(b.LoadConstantUint8(0xF0U), TypeName::kInt32));
  b.StoreContext(24U, b.SignExtend(b.LoadConstantInt8(-16), TypeName::kInt32));
  b.StoreContext(28U, b.Truncate(b.LoadConstantUint32(0x12345678U), TypeName::kInt16));
  b.StoreContext(32U, b.ByteSwap(b.LoadConstantUint8(0xABU)));
  b.StoreContext(36U, b.ByteSwap(b.LoadConstantUint16(0x1234U)));
  b.StoreContext(40U, b.ByteSwap(b.LoadConstantUint64(0x0102030405060708ULL)));

  // Convert: float<->float, int->float, float->int across all rounding/saturate/width combos
  b.StoreContext(48U, b.Convert(b.LoadConstantFloat32(2.5F), TypeName::kFloat64));
  b.StoreContext(56U, b.Convert(b.LoadConstantFloat64(3.25), TypeName::kFloat32));
  b.StoreContext(60U, b.Convert(b.LoadConstantInt32(-7), TypeName::kFloat32));
  b.StoreContext(64U, b.Convert(b.LoadConstantUint32(9U), TypeName::kFloat64,
                                RoundingMode::kToNearest, ConvertFlags::kUnsigned));
  b.StoreContext(72U, b.Convert(b.LoadConstantFloat64(1.6), TypeName::kInt32,
                                RoundingMode::kToNearest, ConvertFlags::kSaturate));
  b.StoreContext(76U, b.Convert(b.LoadConstantFloat64(1.6), TypeName::kInt32,
                                RoundingMode::kToPosInf, ConvertFlags::kSaturate));
  b.StoreContext(80U, b.Convert(b.LoadConstantFloat64(1.6), TypeName::kInt32,
                                RoundingMode::kToNegInf, ConvertFlags::kSaturate));
  b.StoreContext(84U, b.Convert(b.LoadConstantFloat64(-1e20), TypeName::kInt32,
                                RoundingMode::kToZero, ConvertFlags::kSaturate));
  b.StoreContext(88U, b.Convert(b.LoadConstantFloat64(1e20), TypeName::kInt32,
                                RoundingMode::kToZero, ConvertFlags::kSaturate));
  b.StoreContext(92U, b.Convert(b.LoadConstantFloat64(-5.0), TypeName::kInt32,
                                RoundingMode::kToZero, ConvertFlags::kSaturateUnsigned));
  b.StoreContext(96U, b.Convert(b.LoadConstantFloat64(1e20), TypeName::kInt32,
                                RoundingMode::kToZero, ConvertFlags::kSaturateUnsigned));
  b.StoreContext(100U, b.Convert(b.LoadConstantFloat64(42.0), TypeName::kInt32,
                                 RoundingMode::kToZero, ConvertFlags::kUnsigned));
  // 64-bit float->int saturate edge cases
  b.StoreContext(104U, b.Convert(b.LoadConstantFloat64(nan_d), TypeName::kInt64,
                                 RoundingMode::kToZero, ConvertFlags::kSaturate));
  b.StoreContext(112U, b.Convert(b.LoadConstantFloat64(-1e30), TypeName::kInt64,
                                 RoundingMode::kToZero, ConvertFlags::kSaturate));
  b.StoreContext(120U, b.Convert(b.LoadConstantFloat64(1e30), TypeName::kInt64,
                                 RoundingMode::kToZero, ConvertFlags::kSaturate));
  b.StoreContext(128U, b.Convert(b.LoadConstantFloat64(-100.0), TypeName::kInt64,
                                 RoundingMode::kToZero, ConvertFlags::kSaturate));
  b.StoreContext(136U, b.Convert(b.LoadConstantFloat64(-1.0), TypeName::kInt64,
                                 RoundingMode::kToZero, ConvertFlags::kSaturateUnsigned));
  b.StoreContext(144U, b.Convert(b.LoadConstantFloat64(1e30), TypeName::kInt64,
                                 RoundingMode::kToZero, ConvertFlags::kSaturateUnsigned));
  b.StoreContext(152U, b.Convert(b.LoadConstantFloat64(500.0), TypeName::kInt64,
                                 RoundingMode::kToZero, ConvertFlags::kSaturateUnsigned));
  // Non-saturating out-of-range and dynamic rounding stay unfolded cleanly
  b.StoreContext(160U, b.Convert(b.LoadConstantFloat64(1e20), TypeName::kInt32,
                                 RoundingMode::kToZero, ConvertFlags::kNone));
  b.StoreContext(164U, b.Convert(b.LoadConstantFloat64(1.5), TypeName::kInt32,
                                 RoundingMode::kDynamic, ConvertFlags::kNone));
  // Round f32 & f64
  b.StoreContext(168U, b.Round(b.LoadConstantFloat32(2.7F), RoundingMode::kToZero));
  b.StoreContext(176U, b.Round(b.LoadConstantFloat64(2.2), RoundingMode::kToPosInf));

  // Integer ops: Sub + DidCarry, Mul, signed MulHi, Div (s/u + div0/min-1 guards), Neg, Abs,
  // bitwise, shifts (normal + overwidth), rotl/clz across all widths, all compares, bit ops, Select
  HIRValue* sub_ok = b.Sub(b.LoadConstantUint32(10U), b.LoadConstantUint32(3U));
  b.StoreContext(184U, b.DidCarry(sub_ok));
  b.StoreContext(188U, sub_ok);
  b.StoreContext(192U, b.Mul(b.LoadConstantInt32(6), b.LoadConstantInt32(7)));
  b.StoreContext(196U, b.MulHi(b.LoadConstantInt32(-1), b.LoadConstantInt32(2), false));
  b.StoreContext(200U, b.Div(b.LoadConstantInt32(-20), b.LoadConstantInt32(3), false));
  b.StoreContext(204U, b.Div(b.LoadConstantUint32(20U), b.LoadConstantUint32(3U), true));
  // Div by zero and INT_MIN / -1 must NOT crash (remain unfolded)
  b.StoreContext(208U, b.Div(b.LoadConstantUint32(20U), b.LoadConstantUint32(0U), true));
  b.StoreContext(212U, b.Div(b.LoadConstantInt32(std::numeric_limits<std::int32_t>::min()),
                             b.LoadConstantInt32(-1), false));
  b.StoreContext(216U, b.Neg(b.LoadConstantInt32(5)));
  b.StoreContext(220U, b.Abs(b.LoadConstantInt32(-9)));
  b.StoreContext(224U, b.Abs(b.LoadConstantInt32(9)));
  b.StoreContext(228U, b.And(b.LoadConstantUint32(0xFFU), b.LoadConstantUint32(0x0FU)));
  b.StoreContext(232U, b.Or(b.LoadConstantUint32(0xF0U), b.LoadConstantUint32(0x0FU)));
  b.StoreContext(236U, b.Xor(b.LoadConstantUint32(0xFFU), b.LoadConstantUint32(0x0FU)));
  b.StoreContext(240U, b.Not(b.LoadConstantUint32(0U)));
  b.StoreContext(244U, b.Shl(b.LoadConstantUint32(1U), b.LoadConstantUint8(4U)));
  b.StoreContext(248U, b.Shl(b.LoadConstantUint32(1U), b.LoadConstantUint8(40U)));
  b.StoreContext(252U, b.Shr(b.LoadConstantUint32(16U), b.LoadConstantUint8(2U)));
  b.StoreContext(256U, b.Shr(b.LoadConstantUint32(16U), b.LoadConstantUint8(40U)));
  b.StoreContext(260U, b.Sha(b.LoadConstantInt32(-16), b.LoadConstantUint8(2U)));
  b.StoreContext(264U, b.Sha(b.LoadConstantInt32(-16), b.LoadConstantUint8(40U)));
  b.StoreContext(268U, b.RotateLeft(b.LoadConstantUint8(0x81U), b.LoadConstantUint8(1U)));
  b.StoreContext(272U, b.RotateLeft(b.LoadConstantUint16(0x8001U), b.LoadConstantUint8(1U)));
  b.StoreContext(
      280U, b.RotateLeft(b.LoadConstantUint64(0x8000000000000001ULL), b.LoadConstantUint8(1U)));
  b.StoreContext(288U, b.CountLeadingZeros(b.LoadConstantUint8(0x0FU)));
  b.StoreContext(292U, b.CountLeadingZeros(b.LoadConstantUint16(0x00FFU)));
  b.StoreContext(296U, b.CountLeadingZeros(b.LoadConstantUint64(1ULL)));
  b.StoreContext(304U,
                 b.Select(b.LoadConstantUint8(0U), b.LoadConstantInt32(1), b.LoadConstantInt32(2)));
  b.StoreContext(308U, b.CompareEq(b.LoadConstantInt32(3), b.LoadConstantInt32(3)));
  b.StoreContext(310U, b.CompareNe(b.LoadConstantInt32(3), b.LoadConstantInt32(4)));
  b.StoreContext(312U, b.CompareSlt(b.LoadConstantInt32(-1), b.LoadConstantInt32(1)));
  b.StoreContext(314U, b.CompareSle(b.LoadConstantInt32(1), b.LoadConstantInt32(1)));
  b.StoreContext(316U, b.CompareSgt(b.LoadConstantInt32(2), b.LoadConstantInt32(1)));
  b.StoreContext(318U, b.CompareSge(b.LoadConstantInt32(1), b.LoadConstantInt32(1)));
  b.StoreContext(320U, b.CompareUlt(b.LoadConstantUint32(1U), b.LoadConstantUint32(0xFFFFFFFFU)));
  b.StoreContext(322U, b.CompareUle(b.LoadConstantUint32(1U), b.LoadConstantUint32(1U)));
  b.StoreContext(324U, b.CompareUgt(b.LoadConstantUint32(0xFFFFFFFFU), b.LoadConstantUint32(1U)));
  b.StoreContext(326U, b.CompareUge(b.LoadConstantUint32(1U), b.LoadConstantUint32(1U)));
  b.StoreContext(328U, b.ExtractBit(b.LoadConstantUint32(1U), b.LoadConstantUint8(99U)));
  b.StoreContext(332U, b.SetBit(b.LoadConstantUint32(0xFFU), b.LoadConstantUint8(0U),
                                b.LoadConstantUint8(0U)));

  // Scalar FPU (f32 + f64)
  b.StoreContext(336U, b.FpAdd(b.LoadConstantFloat32(1.0F), b.LoadConstantFloat32(2.0F)));
  b.StoreContext(340U, b.FpSub(b.LoadConstantFloat32(5.0F), b.LoadConstantFloat32(2.0F)));
  b.StoreContext(344U, b.FpMul(b.LoadConstantFloat32(3.0F), b.LoadConstantFloat32(4.0F)));
  b.StoreContext(348U, b.FpDiv(b.LoadConstantFloat32(12.0F), b.LoadConstantFloat32(4.0F)));
  b.StoreContext(352U, b.FpMulAdd(b.LoadConstantFloat32(2.0F), b.LoadConstantFloat32(3.0F),
                                  b.LoadConstantFloat32(1.0F)));
  b.StoreContext(356U, b.FpMulSub(b.LoadConstantFloat32(2.0F), b.LoadConstantFloat32(3.0F),
                                  b.LoadConstantFloat32(1.0F)));
  b.StoreContext(360U, b.FpNeg(b.LoadConstantFloat32(4.0F)));
  b.StoreContext(364U, b.FpAbs(b.LoadConstantFloat32(-4.0F)));
  b.StoreContext(368U, b.FpSqrt(b.LoadConstantFloat32(9.0F)));
  b.StoreContext(372U, b.FpMin(b.LoadConstantFloat32(2.0F), b.LoadConstantFloat32(5.0F)));
  b.StoreContext(376U, b.FpMax(b.LoadConstantFloat32(2.0F), b.LoadConstantFloat32(5.0F)));
  b.StoreContext(384U, b.FpAdd(b.LoadConstantFloat64(1.0), b.LoadConstantFloat64(2.0)));
  b.StoreContext(392U, b.FpSub(b.LoadConstantFloat64(5.0), b.LoadConstantFloat64(2.0)));
  b.StoreContext(400U, b.FpMul(b.LoadConstantFloat64(3.0), b.LoadConstantFloat64(4.0)));
  b.StoreContext(408U, b.FpDiv(b.LoadConstantFloat64(12.0), b.LoadConstantFloat64(4.0)));
  b.StoreContext(416U, b.FpMulSub(b.LoadConstantFloat64(2.0), b.LoadConstantFloat64(3.0),
                                  b.LoadConstantFloat64(1.0)));
  b.StoreContext(424U, b.FpNeg(b.LoadConstantFloat64(4.0)));
  b.StoreContext(432U, b.FpAbs(b.LoadConstantFloat64(-4.0)));
  b.StoreContext(440U, b.FpSqrt(b.LoadConstantFloat64(16.0)));
  b.StoreContext(448U, b.FpMin(b.LoadConstantFloat64(2.0), b.LoadConstantFloat64(5.0)));
  b.StoreContext(456U, b.FpMax(b.LoadConstantFloat64(2.0), b.LoadConstantFloat64(5.0)));
  b.StoreContext(464U, b.FpCompareEq(b.LoadConstantFloat32(1.0F), b.LoadConstantFloat32(1.0F)));
  b.StoreContext(466U, b.FpCompareLt(b.LoadConstantFloat32(1.0F), b.LoadConstantFloat32(2.0F)));
  b.StoreContext(468U, b.FpCompareLe(b.LoadConstantFloat32(2.0F), b.LoadConstantFloat32(2.0F)));
  b.StoreContext(470U, b.FpCompareGt(b.LoadConstantFloat32(3.0F), b.LoadConstantFloat32(2.0F)));
  b.StoreContext(472U, b.FpCompareGe(b.LoadConstantFloat32(2.0F), b.LoadConstantFloat32(2.0F)));
  b.StoreContext(474U,
                 b.FpCompareUnordered(b.LoadConstantFloat32(nan_f), b.LoadConstantFloat32(1.0F)));
  b.StoreContext(476U, b.FpIsNan(b.LoadConstantFloat32(nan_f)));
  b.StoreContext(480U, b.FpSelect(b.LoadConstantFloat32(0.0F), b.LoadConstantFloat32(11.0F),
                                  b.LoadConstantFloat32(22.0F)));

  // Vector bitwise + permute constant folding
  const Vec128 v1 = Vec128::FromU64(0x00FF00FF00FF00FFULL, 0x0F0F0F0F0F0F0F0FULL);
  const Vec128 v2 = Vec128::FromU64(0xFFFF0000FFFF0000ULL, 0xF0F0F0F0F0F0F0F0ULL);
  const Vec128 ctrl = Vec128::FromBytes({0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23});
  b.StoreContext(512U, b.VecAnd(b.LoadConstantVec128(v1), b.LoadConstantVec128(v2)));
  b.StoreContext(528U, b.VecAndNot(b.LoadConstantVec128(v1), b.LoadConstantVec128(v2)));
  b.StoreContext(544U, b.VecOr(b.LoadConstantVec128(v1), b.LoadConstantVec128(v2)));
  b.StoreContext(560U, b.VecNot(b.LoadConstantVec128(v1)));
  b.StoreContext(576U, b.VecPermute(b.LoadConstantVec128(v1), b.LoadConstantVec128(v2),
                                    b.LoadConstantVec128(ctrl)));

  // Physical-direct constant range annotation
  b.StoreContext(600U, b.Add(b.LoadConstantUint32(0xA0000000U), b.LoadConstantUint32(0x100U)));
  b.Return();
  b.Finalize();

  ConstantPropagationPass cp;
  DeadCodeEliminationPass dce;
  CompilerOptions opts;
  CHECK(cp.Run(b.Module(), opts));
  dce.Run(b.Module(), opts);
  CHECK(HIRValidator::Validate(b.Module()).valid);

  auto s = CollectStoredContext(b.Module());
  CHECK(s[0U]->ConstantInt32() == 123);
  CHECK(s[4U]->ConstantFloat32() == Catch::Approx(1.0F));
  CHECK(s[8U]->ConstantFloat64() == Catch::Approx(2.0));
  CHECK(s[16U]->ConstantUint32() == 0x3F800000U);
  CHECK(s[20U]->ConstantUint32() == 0xF0U);
  CHECK(s[24U]->ConstantInt32() == -16);
  CHECK(s[28U]->ConstantUint16() == 0x5678U);
  CHECK(s[36U]->ConstantUint16() == 0x3412U);
  CHECK(s[40U]->ConstantUint64() == 0x0807060504030201ULL);
  CHECK(s[72U]->ConstantInt32() == 2);
  CHECK(s[76U]->ConstantInt32() == 2);
  CHECK(s[80U]->ConstantInt32() == 1);
  CHECK(s[84U]->ConstantInt32() == std::numeric_limits<std::int32_t>::min());
  CHECK(s[88U]->ConstantInt32() == std::numeric_limits<std::int32_t>::max());
  CHECK(s[92U]->ConstantUint32() == 0U);
  CHECK(s[96U]->ConstantUint32() == std::numeric_limits<std::uint32_t>::max());
  CHECK(s[100U]->ConstantUint32() == 42U);
  CHECK(s[104U]->ConstantInt64() == std::numeric_limits<std::int64_t>::min());
  CHECK(s[112U]->ConstantInt64() == std::numeric_limits<std::int64_t>::min());
  CHECK(s[120U]->ConstantInt64() == std::numeric_limits<std::int64_t>::max());
  CHECK(s[128U]->ConstantInt64() == -100);
  CHECK(s[136U]->ConstantUint64() == 0ULL);
  CHECK(s[144U]->ConstantUint64() == std::numeric_limits<std::uint64_t>::max());
  CHECK(s[152U]->ConstantUint64() == 500ULL);
  CHECK(!s[160U]->IsConstant());
  CHECK(!s[164U]->IsConstant());
  CHECK(s[168U]->ConstantFloat32() == Catch::Approx(2.0F));
  CHECK(s[176U]->ConstantFloat64() == Catch::Approx(3.0));
  CHECK(s[184U]->ConstantUint8() == 1U);
  CHECK(s[188U]->ConstantUint32() == 7U);
  CHECK(s[192U]->ConstantInt32() == 42);
  CHECK(s[196U]->ConstantInt32() == -1);
  CHECK(s[200U]->ConstantInt32() == -6);
  CHECK(s[204U]->ConstantUint32() == 6U);
  CHECK(!s[208U]->IsConstant());
  CHECK(!s[212U]->IsConstant());
  CHECK(s[216U]->ConstantInt32() == -5);
  CHECK(s[220U]->ConstantInt32() == 9);
  CHECK(s[224U]->ConstantInt32() == 9);
  CHECK(s[260U]->ConstantInt32() == -4);
  CHECK(s[264U]->ConstantInt32() == -1);
  CHECK(s[288U]->ConstantUint8() == 4U);
  CHECK(s[292U]->ConstantUint16() == 8U);
  CHECK(s[296U]->ConstantUint64() == 63ULL);
  CHECK(s[304U]->ConstantInt32() == 2);
  CHECK(s[308U]->ConstantUint8() == 1U);
  CHECK(s[310U]->ConstantUint8() == 1U);
  CHECK(s[328U]->ConstantUint8() == 0U);
  CHECK(s[332U]->ConstantUint32() == 0xFEU);
  CHECK(s[356U]->ConstantFloat32() == Catch::Approx(5.0F));
  CHECK(s[416U]->ConstantFloat64() == Catch::Approx(5.0));
  CHECK(s[474U]->ConstantUint8() == 1U);
  CHECK(s[480U]->ConstantFloat32() == Catch::Approx(11.0F));
  CHECK(s[576U]->ConstantVec128().AsU8()[4] == v2.AsU8()[0]);
  CHECK(s[600U]->IsKnownPhysicalDirect());
}

TEST_CASE("SimplificationPass exhaustive algebraic identities", "[hir]") {
  HIRBuilder b;
  HIRValue* x = b.LoadContext(0U, TypeName::kInt32);
  HIRValue* x8 = b.LoadContext(4U, TypeName::kInt8);
  HIRValue* f = b.LoadContext(8U, TypeName::kFloat32);
  HIRValue* v = b.LoadContext(16U, TypeName::kVec128);
  HIRValue* cond = b.LoadContext(32U, TypeName::kInt8);
  HIRValue* zero32 = b.LoadConstantUint32(0U);
  HIRValue* one32 = b.LoadConstantUint32(1U);
  HIRValue* all1_32 = b.LoadConstantUint32(0xFFFFFFFFU);
  HIRValue* zero8 = b.LoadConstantUint8(0U);
  HIRValue* vzero = b.LoadConstantVec128(Vec128::Zero());
  HIRValue* vones = b.LoadConstantVec128(Vec128::SplatU8(0xFFU));

  // Commutative canonicalization + arithmetic/bitwise identities
  b.StoreContext(100U, b.Add(zero32, x));
  b.StoreContext(104U, b.Sub(x, zero32));
  b.StoreContext(108U, b.Sub(x, x));
  b.StoreContext(112U, b.Mul(x, zero32));
  b.StoreContext(116U, b.Mul(x, all1_32));  // -> Neg(x)
  b.StoreContext(120U, b.Div(x, one32));
  b.StoreContext(124U, b.And(x, zero32));
  b.StoreContext(128U, b.And(x, all1_32));
  b.StoreContext(132U, b.And(x, x));
  b.StoreContext(136U, b.Or(x, zero32));
  b.StoreContext(140U, b.Or(x, all1_32));
  b.StoreContext(144U, b.Or(x, x));
  b.StoreContext(148U, b.Xor(x, zero32));
  b.StoreContext(152U, b.Xor(x, all1_32));  // -> Not(x)
  b.StoreContext(156U, b.Shl(x, zero8));
  b.StoreContext(160U, b.Shr(x, zero8));
  b.StoreContext(164U, b.Sha(x, zero8));
  b.StoreContext(168U, b.RotateLeft(x, zero8));
  b.StoreContext(172U, b.Neg(b.Neg(x)));
  b.StoreContext(176U, b.Not(b.Not(x)));
  b.StoreContext(180U, b.FpNeg(b.FpNeg(f)));
  b.StoreContext(184U, b.FpAbs(b.FpAbs(f)));
  b.StoreContext(188U, b.ByteSwap(x8));
  b.StoreContext(192U, b.Cast(x, TypeName::kInt32));
  b.StoreContext(196U, b.Cast(b.Cast(x, TypeName::kFloat32), TypeName::kInt32));
  b.StoreContext(200U, b.ZeroExtend(x, TypeName::kInt32));
  b.StoreContext(204U, b.SignExtend(x, TypeName::kInt32));
  b.StoreContext(208U, b.Truncate(x, TypeName::kInt32));
  b.StoreContext(212U, b.Truncate(b.SignExtend(x8, TypeName::kInt32), TypeName::kInt8));
  b.StoreContext(216U, b.Select(cond, x, x));
  b.StoreContext(220U, b.CompareEq(x, x));
  b.StoreContext(222U, b.CompareNe(x, x));
  b.StoreContext(224U, b.CompareSlt(x, x));
  b.StoreContext(226U, b.CompareSle(x, x));
  b.StoreContext(228U, b.CompareSgt(x, x));
  b.StoreContext(230U, b.CompareSge(x, x));
  b.StoreContext(232U, b.CompareUlt(x, x));
  b.StoreContext(234U, b.CompareUle(x, x));
  b.StoreContext(236U, b.CompareUgt(x, x));
  b.StoreContext(238U, b.CompareUge(x, x));
  b.StoreContext(240U, b.VecAnd(v, vones));
  b.StoreContext(256U, b.VecAnd(v, vzero));
  b.StoreContext(272U, b.VecOr(v, vzero));
  b.StoreContext(288U, b.VecOr(v, vones));
  b.StoreContext(304U, b.VecXor(v, vzero));
  b.StoreContext(320U, b.VecXor(v, v));
  b.StoreContext(336U, b.VecNot(b.VecNot(v)));
  b.StoreContext(352U, b.VecSelect(v, v, v));

  // Add with DidCarry consumer must NOT be folded away by SimplificationPass
  HIRValue* kept_add = b.Add(x, zero32);
  b.StoreContext(368U, b.DidCarry(kept_add));
  b.Return();
  b.Finalize();

  SimplificationPass simp;
  DeadCodeEliminationPass dce;
  CompilerOptions opts;
  CHECK(simp.Run(b.Module(), opts));
  dce.Run(b.Module(), opts);
  CHECK(HIRValidator::Validate(b.Module()).valid);

  auto s = CollectStoredContext(b.Module());
  CHECK(s[100U] == x);
  CHECK(s[104U] == x);
  CHECK(s[108U]->IsConstantZero());
  CHECK(s[112U]->IsConstantZero());
  CHECK(s[116U]->def->opcode == Opcode::kNeg);
  CHECK(s[120U] == x);
  CHECK(s[152U]->def->opcode == Opcode::kNot);
  CHECK(s[172U] == x);
  CHECK(s[176U] == x);
  CHECK(s[180U] == f);
  CHECK(s[188U] == x8);
  CHECK(s[196U] == x);
  CHECK(s[212U] == x8);
  CHECK(s[216U] == x);
  CHECK(s[220U]->ConstantUint8() == 1U);
  CHECK(s[222U]->ConstantUint8() == 0U);
  CHECK(s[240U] == v);
  CHECK(s[256U]->IsConstantZero());
  CHECK(s[272U] == v);
  CHECK(s[288U]->IsConstantAllOnes());
  CHECK(s[304U] == v);
  CHECK(s[320U]->IsConstantZero());
  CHECK(s[336U] == v);
  CHECK(s[352U] == v);
  CHECK(CountOp(b.Module(), Opcode::kAdd) == 1U);
}

TEST_CASE("ValueReductionPass exhaustive mask, shift, extend, truncate, and compare reductions",
          "[hir]") {
  HIRBuilder b;
  HIRValue* x64 = b.LoadContext(0U, TypeName::kInt64);
  HIRValue* x32 = b.LoadContext(8U, TypeName::kInt32);
  HIRValue* x16 = b.LoadContext(12U, TypeName::kInt16);
  HIRValue* x8 = b.LoadContext(14U, TypeName::kInt8);

  // Chained masks, bitwise ops, adds, shifts
  HIRValue* cmp = b.CompareEq(x32, b.LoadConstantInt32(5));
  b.StoreContext(40U, b.And(cmp, b.LoadConstantUint8(1U)));
  b.StoreContext(44U,
                 b.And(b.And(x32, b.LoadConstantUint32(0xFF0FU)), b.LoadConstantUint32(0x0FFFU)));
  b.StoreContext(48U, b.Or(b.Or(x32, b.LoadConstantUint32(0x1U)), b.LoadConstantUint32(0x2U)));
  b.StoreContext(52U, b.Xor(b.Xor(x32, b.LoadConstantUint32(0xF0U)), b.LoadConstantUint32(0x0FU)));
  b.StoreContext(56U, b.Add(b.Add(x32, b.LoadConstantInt32(10)), b.LoadConstantInt32(20)));
  b.StoreContext(60U, b.Shl(b.Shl(x32, b.LoadConstantUint8(2U)), b.LoadConstantUint8(3U)));
  b.StoreContext(64U, b.Shr(b.Shr(x32, b.LoadConstantUint8(1U)), b.LoadConstantUint8(4U)));

  // Truncate & extend chains
  b.StoreContext(68U, b.Truncate(b.Truncate(x64, TypeName::kInt32), TypeName::kInt16));
  b.StoreContext(72U, b.Truncate(b.And(x32, b.LoadConstantUint32(0xFFFFU)), TypeName::kInt16));
  b.StoreContext(76U, b.Truncate(b.ZeroExtend(x8, TypeName::kInt64), TypeName::kInt32));
  b.StoreContext(80U, b.Truncate(b.ZeroExtend(x16, TypeName::kInt64), TypeName::kInt8));
  b.StoreContext(88U, b.ZeroExtend(b.ZeroExtend(x8, TypeName::kInt16), TypeName::kInt64));
  b.StoreContext(96U, b.SignExtend(b.SignExtend(x8, TypeName::kInt16), TypeName::kInt64));

  // Narrowable compare and impossible CompareNe
  b.StoreContext(104U, b.CompareEq(b.ZeroExtend(x8, TypeName::kInt32), b.LoadConstantUint32(42U)));
  b.StoreContext(106U, b.CompareNe(b.ZeroExtend(x8, TypeName::kInt32), b.LoadConstantUint32(999U)));
  b.Return();
  b.Finalize();

  ValueReductionPass vr;
  DeadCodeEliminationPass dce;
  CompilerOptions opts;
  CHECK(vr.Run(b.Module(), opts));
  dce.Run(b.Module(), opts);
  CHECK(HIRValidator::Validate(b.Module()).valid);

  auto s = CollectStoredContext(b.Module());
  CHECK(s[40U] == cmp);
  CHECK(s[44U]->def->src2.value->ConstantUint32() == 0x0F0FU);
  CHECK(s[48U]->def->src2.value->ConstantUint32() == 0x3U);
  CHECK(s[52U]->def->src2.value->ConstantUint32() == 0xFFU);
  CHECK(s[56U]->def->src2.value->ConstantInt32() == 30);
  CHECK(s[60U]->def->src2.value->ConstantUint8() == 5U);
  CHECK(s[64U]->def->src2.value->ConstantUint8() == 5U);
  CHECK(s[68U]->def->src1.value == x64);
  CHECK(s[72U]->def->src1.value == x32);
  CHECK(s[76U]->def->opcode == Opcode::kZeroExtend);
  CHECK(s[76U]->def->src1.value == x8);
  CHECK(s[80U]->def->opcode == Opcode::kTruncate);
  CHECK(s[80U]->def->src1.value == x16);
  CHECK(s[88U]->def->src1.value == x8);
  CHECK(s[96U]->def->src1.value == x8);
  CHECK(s[104U]->def->src1.value == x8);
  CHECK(s[106U]->ConstantUint8() == 1U);
}

TEST_CASE("CFG simplification, MemorySequenceCombination, RegAlloc, and PassManager edge cases",
          "[hir]") {
  SECTION("ControlFlowSimplification handles BranchFalse constants and fallthrough targets") {
    HIRBuilder b;
    HIRLabel* l1 = b.NewLabel("l1");
    HIRLabel* l2 = b.NewLabel("l2");
    HIRLabel* l3 = b.NewLabel("l3");

    // BranchFalse(1, l3) -> never taken (removed)
    b.BranchFalse(b.LoadConstantUint8(1U), l3);

    b.MarkLabel(l1);
    // Conditional branch to immediate next block is redundant -> removed
    HIRValue* dyn = b.LoadContext(0U, TypeName::kInt8);
    b.BranchTrue(dyn, l2);

    b.MarkLabel(l2);
    // BranchFalse(0, l3) -> unconditional jump to l3 (which is next -> removed!)
    b.BranchFalse(b.LoadConstantUint8(0U), l3);

    b.MarkLabel(l3);
    b.Return();
    b.Finalize();

    ControlFlowSimplificationPass cfs;
    CompilerOptions opts;
    CHECK(cfs.Run(b.Module(), opts));
    CHECK(HIRValidator::Validate(b.Module()).valid);
    CHECK(b.Module().BlockCount() == 1U);
  }

  SECTION(
      "MemorySequenceCombination handles Sub->AtomicAdd, CompareEq CAS with ok use, and vlow "
      "masks") {
    HIRBuilder b;
    HIRLabel* sub_loop = b.NewLabel("sub_loop");
    HIRLabel* cas_loop = b.NewLabel("cas_loop");
    HIRLabel* cas_exit = b.NewLabel("cas_exit");

    // Address provenance via Assign, Truncate, ZeroExtend, And, Sub, and commutative Add
    HIRValue* sp = b.LoadContext(8U, TypeName::kInt64);
    HIRValue* sp_a = b.Assign(sp);
    HIRValue* sp_t = b.Truncate(sp_a, TypeName::kInt32);
    HIRValue* sp_z = b.ZeroExtend(sp_t, TypeName::kInt64);
    HIRValue* sp_sub = b.Sub(sp_z, b.LoadConstantInt64(16));
    HIRValue* sp_mask = b.And(sp_sub, b.LoadConstantUint64(0xFFFFFFF0ULL));
    HIRValue* masked_const =
        b.And(b.LoadContext(16U, TypeName::kInt32), b.LoadConstantUint32(0x7FFFFFFFU));
    HIRValue* pdir_base = b.Add(b.LoadConstantUint32(0x100U), b.LoadConstantUint32(0xA0000000U));
    // Multiple ByteSwap users on a single Load + double-swap Store
    HIRValue* ld = b.Load(sp_mask, TypeName::kInt32);
    HIRValue* sw1 = b.ByteSwap(ld);
    HIRValue* sw2 = b.ByteSwap(ld);
    b.Store(masked_const, b.ByteSwap(b.Add(sw1, sw2)), MemFlags::kBigEndian);
    b.Store(pdir_base, b.LoadConstantInt32(1));

    // Sub LL/SC -> Neg + AtomicAdd
    HIRValue* delta = b.LoadContext(24U, TypeName::kInt32);
    b.MarkLabel(sub_loop);
    HIRValue* old_s = b.LoadAcquireReserve(sp_mask, TypeName::kInt32);
    HIRValue* new_s = b.Sub(old_s, delta);
    HIRValue* ok_s = b.StoreReleaseConditional(sp_mask, new_s);
    b.BranchFalse(ok_s, sub_loop);

    // 2-block CAS using CompareEq + BranchFalse AND using sc_ok after loop!
    HIRValue* expected = b.LoadContext(32U, TypeName::kInt32);
    HIRValue* desired = b.LoadContext(40U, TypeName::kInt32);
    b.MarkLabel(cas_loop);
    HIRValue* old_c = b.LoadAcquireReserve(sp_mask, TypeName::kInt32);
    HIRValue* eq = b.CompareEq(expected, old_c);
    b.BranchFalse(eq, cas_exit);

    HIRValue* ok_c = b.StoreReleaseConditional(sp_mask, desired);
    b.BranchFalse(ok_c, cas_loop);

    b.MarkLabel(cas_exit);
    b.StoreContext(48U, old_s);
    b.StoreContext(52U, old_c);
    b.StoreContext(56U, ok_c);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    opts.AddKnownVirtualLowContextOffset(8U);
    MemorySequenceCombinationPass msc;
    CHECK(msc.Run(b.Module(), opts));
    CHECK(HIRValidator::Validate(b.Module()).valid);
    CHECK(CountOp(b.Module(), Opcode::kAtomicAdd) == 1U);
    CHECK(CountOp(b.Module(), Opcode::kNeg) == 1U);
    CHECK(CountOp(b.Module(), Opcode::kAtomicCompareExchange) == 1U);
    CHECK(CountOp(b.Module(), Opcode::kByteSwap) == 0U);
  }

  SECTION("RegisterAllocationPass spill-slot recycling, eviction, and empty module") {
    HIRModule empty;
    CompilerOptions opts;
    RegisterAllocationPass ra;
    CHECK(!ra.Run(empty, opts));

    // Tight 2-GPR pool forces both eviction (active.back()->live_end > cur->live_end)
    // and spill-slot recycling across two sequential pressure waves!
    HIRBuilder b;
    opts.allocatable_gpr_mask = 0x3U;  // Only x0, x1
    opts.callee_saved_gpr_mask = 0U;

    // Wave 1: v0 lives very long, v1 medium, v2 short -> v0 gets evicted to spill slot 0
    HIRValue* v0 = b.LoadContext(0U, TypeName::kInt32);
    HIRValue* v1 = b.LoadContext(4U, TypeName::kInt32);
    HIRValue* v2 = b.LoadContext(8U, TypeName::kInt32);
    HIRValue* s1 = b.Add(v1, v2);
    b.StoreContext(12U, s1);

    // Wave 2: v3, v4, v5 overlap while v0 is still live -> tests spill recycling
    HIRValue* v3 = b.LoadContext(16U, TypeName::kInt32);
    HIRValue* v4 = b.LoadContext(20U, TypeName::kInt32);
    HIRValue* v5 = b.LoadContext(24U, TypeName::kInt32);
    b.StoreContext(28U, b.Add(v3, b.Add(v4, v5)));
    b.StoreContext(32U, v0);
    b.Return();
    b.Finalize();

    CHECK(ra.Run(b.Module(), opts));
    CHECK(b.Module().SpillSlotCount() >= 1U);
    CHECK(v0->assigned_reg.IsSpilled());
  }

  SECTION("PassManager::RunDefaultPipeline and validate_after_each_pass failure reporting") {
    HIRBuilder b;
    HIRValue* x = b.LoadContext(0U, TypeName::kInt32);
    b.StoreContext(4U, b.Add(x, b.LoadConstantInt32(0)));
    b.Return();
    b.Finalize();

    const PassRunResult ok_res = PassManager::RunDefaultPipeline(b.Module());
    CHECK(ok_res.ok);

    // Invalid module triggers validation failure inside PassManager::Run
    HIRModule bad;
    HIRBuilder bb(bad);
    HIRValue* a = bb.LoadContext(0U, TypeName::kInt32);
    (void)bb.Add(a, bb.LoadConstantInt64(1));
    bb.Return();
    bb.Finalize();

    CompilerOptions strict;
    strict.validate_after_each_pass = true;
    const PassRunResult fail_res = PassManager::RunDefaultPipeline(bad, strict);
    CHECK(!fail_res.ok);
    CHECK(!fail_res.failed_pass.empty());
    CHECK(!fail_res.validation_failure.valid);
  }
}

TEST_CASE("HIRValidator rejects every malformed typing and structural variant", "[hir]") {
  auto expect_invalid = [](auto&& build_fn) {
    HIRModule mod;
    build_fn(mod);
    const auto vr = HIRValidator::Validate(mod);
    CHECK(!vr.valid);
  };

  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.Cast(b.LoadContext(0U, TypeName::kInt32), TypeName::kInt64);
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.ZeroExtend(b.LoadContext(0U, TypeName::kInt64), TypeName::kInt32);
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.Truncate(b.LoadContext(0U, TypeName::kInt8), TypeName::kInt32);
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.Convert(b.LoadContext(0U, TypeName::kVec128), TypeName::kFloat32);
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.Round(b.LoadContext(0U, TypeName::kInt32), RoundingMode::kToZero);
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.ByteSwap(b.LoadContext(0U, TypeName::kFloat32));
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.Neg(b.LoadContext(0U, TypeName::kFloat32));
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.Shl(b.LoadContext(0U, TypeName::kInt32), b.LoadConstantFloat32(1.0F));
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.Select(b.LoadConstantFloat32(1.0F), b.LoadConstantInt32(1), b.LoadConstantInt32(2));
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.CompareEq(b.LoadConstantFloat32(1.0F), b.LoadConstantFloat32(1.0F));
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.FpAdd(b.LoadConstantInt32(1), b.LoadConstantInt32(2));
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.FpMulAdd(b.LoadConstantFloat32(1.0F), b.LoadConstantFloat64(2.0),
                     b.LoadConstantFloat32(3.0F));
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.FpNeg(b.LoadConstantInt32(1));
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.FpCompareEq(b.LoadConstantInt32(1), b.LoadConstantInt32(1));
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.FpIsNan(b.LoadConstantInt32(1));
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.VecExtract(b.LoadContext(0U, TypeName::kVec128), 9U, VecLaneType::kFloat32);
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.VecInsert(b.LoadContext(0U, TypeName::kVec128), b.LoadConstantInt64(1), 0U,
                      VecLaneType::kFloat32);
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.VecAdd(b.LoadConstantInt32(1), b.LoadConstantInt32(2), VecLaneType::kInt32);
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.VecPermute(b.LoadConstantInt32(1), b.LoadConstantVec128(Vec128::Zero()),
                       b.LoadConstantVec128(Vec128::Zero()));
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.Load(b.LoadConstantFloat32(1.0F), TypeName::kInt32);
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    b.Store(b.LoadConstantFloat32(1.0F), b.LoadConstantInt32(1));
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    b.MemsetZero128(b.LoadConstantFloat32(1.0F));
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.LoadAcquireReserve(b.LoadConstantUint32(0U), TypeName::kInt16);
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.AtomicAdd(b.LoadConstantUint32(0U), b.LoadConstantInt16(1));
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    (void)b.AtomicCompareExchange(b.LoadConstantUint32(0U), b.LoadConstantInt32(1),
                                  b.LoadConstantInt64(2));
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    HIRLabel* l = b.NewLabel("t");
    b.BranchTrue(b.LoadConstantFloat32(1.0F), l);
    b.MarkLabel(l);
    b.Return();
    b.Finalize();
  });
  expect_invalid([](HIRModule& m) {
    HIRBuilder b(m);
    b.CallIndirect(b.LoadConstantFloat32(1.0F));
    b.Return();
    b.Finalize();
  });
  // Use-before-def in same block
  expect_invalid([](HIRModule& m) {
    HIRBlock* blk = m.AllocBlock();
    m.AppendBlock(blk);
    HIRInstr* def_i = m.AllocInstr(Opcode::kLoadContext);
    HIRValue* v = m.AllocValue(TypeName::kInt32);
    v->def = def_i;
    def_i->dest = v;
    def_i->src1.offset = 0U;

    HIRInstr* use_i = m.AllocInstr(Opcode::kStoreContext);
    use_i->src1.offset = 4U;
    use_i->SetSrc2(v);

    blk->AppendInstr(use_i);  // Used BEFORE definition!
    blk->AppendInstr(def_i);
    blk->AppendInstr(m.AllocInstr(Opcode::kReturn));
    m.RenumberBlocks();
  });
}
