// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/cpu/hir/hir_builder.h"
#include "xmetal/cpu/hir/hir_module.h"
#include "xmetal/cpu/hir/hir_opcodes.h"
#include "xmetal/cpu/hir/hir_pass.h"
#include "xmetal/cpu/hir/hir_types.h"
#include "xmetal/cpu/hir/module_info.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <limits>
#include <string>

using namespace xmetal::cpu::hir;

TEST_CASE("HIR module identity and type metadata helpers", "[hir]") {
  CHECK(ModuleName() == "xmetal-cpu-hir");

  CHECK(TypeNameString(TypeName::kVoid) == "void");
  CHECK(TypeNameString(TypeName::kInt8) == "i8");
  CHECK(TypeNameString(TypeName::kInt16) == "i16");
  CHECK(TypeNameString(TypeName::kInt32) == "i32");
  CHECK(TypeNameString(TypeName::kInt64) == "i64");
  CHECK(TypeNameString(TypeName::kFloat32) == "f32");
  CHECK(TypeNameString(TypeName::kFloat64) == "f64");
  CHECK(TypeNameString(TypeName::kVec128) == "v128");

  CHECK(TypeBitSize(TypeName::kVoid) == 0U);
  CHECK(TypeBitSize(TypeName::kInt8) == 8U);
  CHECK(TypeBitSize(TypeName::kInt16) == 16U);
  CHECK(TypeBitSize(TypeName::kInt32) == 32U);
  CHECK(TypeBitSize(TypeName::kInt64) == 64U);
  CHECK(TypeBitSize(TypeName::kFloat32) == 32U);
  CHECK(TypeBitSize(TypeName::kFloat64) == 64U);
  CHECK(TypeBitSize(TypeName::kVec128) == 128U);
  CHECK(TypeByteSize(TypeName::kVec128) == 16U);

  CHECK(IsIntegerType(TypeName::kInt32));
  CHECK(!IsIntegerType(TypeName::kFloat32));
  CHECK(IsFloatType(TypeName::kFloat64));
  CHECK(IsVectorType(TypeName::kVec128));
  CHECK(IsScalarType(TypeName::kInt8));
  CHECK(IsScalarType(TypeName::kFloat32));
  CHECK(!IsScalarType(TypeName::kVec128));

  const Vec128 vz = Vec128::Zero();
  CHECK(vz.IsZero());
  CHECK(!vz.IsAllOnes());

  const Vec128 vones = Vec128::SplatU8(0xFFU);
  CHECK(vones.IsAllOnes());
  CHECK(!vones.IsZero());

  const Vec128 vf = Vec128::FromF32(1.5F, -2.25F, 3.0F, 4.5F);
  const auto f_lanes = vf.AsF32();
  CHECK(f_lanes[0] == Catch::Approx(1.5F));
  CHECK(f_lanes[1] == Catch::Approx(-2.25F));
  CHECK(f_lanes[2] == Catch::Approx(3.0F));
  CHECK(f_lanes[3] == Catch::Approx(4.5F));

  const Vec128 vu = Vec128::FromU32(0x11223344U, 0x55667788U, 0x99AABBCCU, 0xDDEEFF00U);
  CHECK(vu.AsU32()[0] == 0x11223344U);
  CHECK(vu.AsU64()[0] == 0x5566778811223344ULL);
  CHECK(vu.AsI8()[0] == 0x44);
  CHECK(vu.AsU16()[0] == 0x3344U);
  CHECK(vu.AsI16()[1] == 0x1122);
  CHECK(vu.AsI32()[0] == 0x11223344);
  CHECK(vu.AsI64()[0] == 0x5566778811223344LL);
  CHECK(Vec128::SplatU32(7U).AsU32()[3] == 7U);
  CHECK(Vec128::SplatF32(2.0F).AsF32()[2] == Catch::Approx(2.0F));
  CHECK(Vec128::FromU64(1ULL, 2ULL).AsF64().size() == 2U);

  // Flag packing helpers
  const std::uint16_t cvt =
      PackConvertFlags(RoundingMode::kToZero, ConvertFlags::kSaturate | ConvertFlags::kUnsigned);
  CHECK(UnpackConvertRounding(cvt) == RoundingMode::kToZero);
  CHECK(HasConvertFlag(UnpackConvertFlags(cvt), ConvertFlags::kSaturate));
  CHECK(HasConvertFlag(UnpackConvertFlags(cvt), ConvertFlags::kUnsigned));

  const std::uint16_t vflags =
      PackVecFlags(VecLaneType::kInt16, ArithFlags::kSaturate, VecShiftMode::kByte128);
  CHECK(UnpackVecLaneType(vflags) == VecLaneType::kInt16);
  CHECK(HasArithFlag(UnpackVecArithFlags(vflags), ArithFlags::kSaturate));
  CHECK(UnpackVecShiftMode(vflags) == VecShiftMode::kByte128);

  const std::uint16_t vcflags = PackVecConvertFlags(ArithFlags::kSaturate, 5U);
  CHECK(HasArithFlag(UnpackVecArithFlags(vcflags), ArithFlags::kSaturate));
  CHECK(UnpackVecConvertShift(vcflags) == 5U);

  // Opcode table completeness and out-of-range fallback
  for (std::size_t i = 0U; i < opcode_count; ++i) {
    const auto op = static_cast<Opcode>(i);
    const auto& info = GetOpcodeInfo(op);
    CHECK(info.opcode == op);
    CHECK(!info.name.empty());
    CHECK(OpcodeName(op) == info.name);
  }
  CHECK(GetOpcodeInfo(Opcode::kCount).opcode == Opcode::kNop);
}

TEST_CASE("HIRArena fast pool allocation, reset reuse, shrink, and move", "[hir]") {
  HIRArena arena(512U);
  CHECK(arena.ChunkCount() == 0U);
  CHECK(arena.TotalAllocatedBytes() == 0U);

  // Allocate enough to spill into multiple slabs.
  for (int i = 0; i < 64; ++i) {
    auto* v = arena.Allocate<HIRValue>();
    REQUIRE(v != nullptr);
    CHECK((reinterpret_cast<std::uintptr_t>(v) % alignof(HIRValue)) == 0U);
  }
  const std::size_t chunks_after_growth = arena.ChunkCount();
  CHECK(chunks_after_growth >= 2U);
  CHECK(arena.TotalAllocatedBytes() > 512U);

  // Reset reuses existing slabs with zero additional chunks.
  arena.Reset();
  CHECK(arena.TotalAllocatedBytes() == 0U);
  CHECK(arena.ChunkCount() == chunks_after_growth);
  for (int i = 0; i < 64; ++i) {
    auto* v = arena.Allocate<HIRValue>();
    REQUIRE(v != nullptr);
  }
  CHECK(arena.ChunkCount() == chunks_after_growth);

  // ShrinkToFit frees overflow slabs.
  arena.Reset();
  arena.ShrinkToFit();
  CHECK(arena.ChunkCount() == 1U);

  const char* s = arena.CopyString("hello-hir");
  CHECK(std::string_view(s) == "hello-hir");
  CHECK(std::string_view(arena.CopyString("")) == "");

  // Move construction and assignment.
  HIRArena moved(std::move(arena));
  CHECK(moved.ChunkCount() == 1U);
  HIRArena assigned(256U);
  assigned = std::move(moved);
  CHECK(assigned.ChunkCount() == 1U);
}

TEST_CASE("HIRBuilder emits full ISA surface, validates cleanly, and dumps text IR", "[hir]") {
  HIRBuilder b;
  b.SetFunctionName("test_full_isa");
  b.SetGuestRange(0x82001000U, 0x82001100U);
  b.SetGuestPc(0x82001000U);

  HIRLabel* entry = b.NewLabel("entry");
  HIRLabel* cont = b.NewLabel("cont");
  HIRLabel* done = b.NewLabel("done");

  b.MarkLabel(entry);
  b.Comment("Full opcode coverage");
  b.Nop();

  // Constants & conversions
  HIRValue* c8 = b.LoadConstantInt8(-5);
  HIRValue* cu8 = b.LoadConstantUint8(7U);
  HIRValue* c16 = b.LoadConstantInt16(-100);
  HIRValue* cu16 = b.LoadConstantUint16(200U);
  HIRValue* c32 = b.LoadConstantInt32(42);
  HIRValue* cu32 = b.LoadConstantUint32(0x82004000U);
  HIRValue* c64 = b.LoadConstantInt64(-123456789LL);
  HIRValue* cu64 = b.LoadConstantUint64(0x1122334455667788ULL);
  HIRValue* cf32 = b.LoadConstantFloat32(3.5F);
  HIRValue* cf64 = b.LoadConstantFloat64(6.25);
  HIRValue* cz = b.LoadZero(TypeName::kInt32);
  (void)c8;
  (void)c16;
  (void)cu16;
  (void)c64;

  HIRValue* r3 = b.LoadContext(24U, TypeName::kInt64);
  HIRValue* r4 = b.LoadContext(32U, TypeName::kInt64);
  HIRValue* asgn = b.Assign(r3);
  HIRValue* r3_f64 = b.Cast(asgn, TypeName::kFloat64);
  HIRValue* r3_lo = b.Truncate(r3, TypeName::kInt32);
  HIRValue* r3_zext = b.ZeroExtend(r3_lo, TypeName::kInt64);
  HIRValue* r3_sext = b.SignExtend(r3_lo, TypeName::kInt64);
  HIRValue* cvt_f = b.Convert(r3_lo, TypeName::kFloat32, RoundingMode::kToNearest);
  HIRValue* cvt_i =
      b.Convert(cvt_f, TypeName::kInt32, RoundingMode::kToZero, ConvertFlags::kSaturate);
  HIRValue* sat_flag = b.DidSaturate(cvt_i);
  HIRValue* rnd = b.Round(r3_f64, RoundingMode::kToNegInf);
  HIRValue* swapped = b.ByteSwap(r3_lo);

  // Integer ALU & bit ops
  HIRValue* sum = b.Add(r3_lo, c32);
  HIRValue* carry1 = b.DidCarry(sum);
  HIRValue* adc = b.AddWithCarry(sum, swapped, carry1);
  HIRValue* diff = b.Sub(adc, cz);
  HIRValue* prod = b.Mul(diff, c32);
  HIRValue* mulhi_s = b.MulHi(prod, r3_lo, false);
  HIRValue* mulhi_u = b.MulHi(prod, r3_lo, true);
  HIRValue* div_s = b.Div(mulhi_s, c32, false);
  HIRValue* div_u = b.Div(mulhi_u, c32, true);
  HIRValue* neg = b.Neg(div_s);
  HIRValue* absv = b.Abs(neg);
  HIRValue* bit_and = b.And(absv, div_u);
  HIRValue* bit_or = b.Or(bit_and, r3_lo);
  HIRValue* bit_xor = b.Xor(bit_or, c32);
  HIRValue* bit_not = b.Not(bit_xor);
  HIRValue* shl = b.Shl(bit_not, cu8);
  HIRValue* shr = b.Shr(shl, cu8);
  HIRValue* sha = b.Sha(shr, cu8);
  HIRValue* rot = b.RotateLeft(sha, cu8);
  HIRValue* clz = b.CountLeadingZeros(rot);
  HIRValue* pop = b.PopCount(clz);
  HIRValue* bit_e = b.ExtractBit(pop, cu8);
  HIRValue* bit_s = b.SetBit(pop, cu8, bit_e);
  HIRValue* sel = b.Select(sat_flag, bit_s, r3_lo);

  HIRValue* cmp_eq = b.CompareEq(sel, c32);
  HIRValue* cmp_ne = b.CompareNe(sel, c32);
  HIRValue* cmp_slt = b.CompareSlt(sel, c32);
  HIRValue* cmp_sle = b.CompareSle(sel, c32);
  HIRValue* cmp_sgt = b.CompareSgt(sel, c32);
  HIRValue* cmp_sge = b.CompareSge(sel, c32);
  HIRValue* cmp_ult = b.CompareUlt(sel, c32);
  HIRValue* cmp_ule = b.CompareUle(sel, c32);
  HIRValue* cmp_ugt = b.CompareUgt(sel, c32);
  HIRValue* cmp_uge = b.CompareUge(sel, c32);
  HIRValue* cmp_mix =
      b.Or(b.Or(b.Or(cmp_eq, cmp_ne), b.Or(cmp_slt, cmp_sle)),
           b.Or(b.Or(cmp_sgt, cmp_sge), b.Or(b.Or(cmp_ult, cmp_ule), b.Or(cmp_ugt, cmp_uge))));

  // Scalar FPU
  HIRValue* fp_a = b.FpAdd(rnd, cf64);
  HIRValue* fp_s = b.FpSub(fp_a, cf64);
  HIRValue* fp_m = b.FpMul(fp_s, cf64);
  HIRValue* fp_d = b.FpDiv(fp_m, cf64);
  HIRValue* fp_ma = b.FpMulAdd(fp_d, cf64, rnd);
  HIRValue* fp_ms = b.FpMulSub(fp_ma, cf64, rnd);
  HIRValue* fp_n = b.FpNeg(fp_ms);
  HIRValue* fp_ab = b.FpAbs(fp_n);
  HIRValue* fp_sq = b.FpSqrt(fp_ab);
  HIRValue* fp_rc = b.FpRecip(fp_sq);
  HIRValue* fp_rs = b.FpRsqrt(fp_rc);
  HIRValue* fp_mn = b.FpMin(fp_rs, cf64);
  HIRValue* fp_mx = b.FpMax(fp_mn, cf64);
  HIRValue* fp_sel = b.FpSelect(fp_mx, fp_mn, cf64);
  HIRValue* fp_nan = b.FpIsNan(fp_sel);
  HIRValue* fp_ce = b.FpCompareEq(fp_sel, cf64);
  HIRValue* fp_cl = b.FpCompareLt(fp_sel, cf64);
  HIRValue* fp_cle = b.FpCompareLe(fp_sel, cf64);
  HIRValue* fp_cg = b.FpCompareGt(fp_sel, cf64);
  HIRValue* fp_cge = b.FpCompareGe(fp_sel, cf64);
  HIRValue* fp_cu = b.FpCompareUnordered(fp_sel, cf64);
  (void)fp_nan;
  (void)fp_ce;
  (void)fp_cl;
  (void)fp_cle;
  (void)fp_cg;
  (void)fp_cge;
  (void)fp_cu;

  // Full 128-bit SIMD
  HIRValue* vc1 = b.VecLoadConst(Vec128::FromF32(1.0F, 2.0F, 3.0F, 4.0F));
  HIRValue* vc2 = b.LoadConstantVec128(Vec128::FromF32(5.0F, 6.0F, 7.0F, 8.0F));
  HIRValue* vspl = b.VecSplat(cf32, VecLaneType::kFloat32);
  HIRValue* vext = b.VecExtract(vc1, 2U, VecLaneType::kFloat32);
  HIRValue* vins = b.VecInsert(vspl, vext, 1U, VecLaneType::kFloat32);
  HIRValue* vperm = b.VecPermute(vc1, vins, vc2);
  HIRValue* vswiz = b.VecSwizzle(vperm, 0xE4U);
  HIRValue* vshl = b.VecShiftLeft(vswiz, cu8, VecLaneType::kUint32, VecShiftMode::kPerLane);
  HIRValue* vshr = b.VecShiftRight(vshl, cu8, VecLaneType::kUint8, VecShiftMode::kByte128);
  HIRValue* vsha = b.VecShiftArithRight(vshr, cu8, VecLaneType::kInt32, VecShiftMode::kBit128);
  HIRValue* vadd = b.VecAdd(vsha, vc2, VecLaneType::kInt16, ArithFlags::kSaturate);
  HIRValue* vsub = b.VecSub(vadd, vc1, VecLaneType::kFloat32);
  HIRValue* vmul = b.VecMul(vsub, vc2, VecLaneType::kFloat32);
  HIRValue* vmad = b.VecMulAdd(vmul, vc1, vc2, VecLaneType::kFloat32);
  HIRValue* vneg = b.VecNeg(vmad, VecLaneType::kFloat32);
  HIRValue* vabs = b.VecAbs(vneg, VecLaneType::kFloat32);
  HIRValue* vmin = b.VecMin(vabs, vc2, VecLaneType::kFloat32);
  HIRValue* vmax = b.VecMax(vmin, vc1, VecLaneType::kFloat32);
  HIRValue* vand = b.VecAnd(vmax, vc2);
  HIRValue* vandn = b.VecAndNot(vand, vc1);
  HIRValue* vor = b.VecOr(vandn, vc2);
  HIRValue* vxor = b.VecXor(vor, vc1);
  HIRValue* vnot = b.VecNot(vxor);
  HIRValue* vcmp_eq = b.VecCompareEq(vnot, vc1, VecLaneType::kFloat32, ArithFlags::kRecordCr6);
  HIRValue* vcmp_gt = b.VecCompareGt(vnot, vc1, VecLaneType::kInt32);
  HIRValue* vcmp_ge = b.VecCompareGe(vnot, vc1, VecLaneType::kFloat32);
  HIRValue* vcr6 = b.VecCompareCr6(vcmp_eq, VecLaneType::kUint32);
  HIRValue* vsel = b.VecSelect(vcmp_ge, vcmp_gt, vnot);
  HIRValue* vd3 = b.VecDotProduct3(vsel, vc1);
  HIRValue* vd4 = b.VecDotProduct4(vd3, vc2);
  HIRValue* vfl = b.VecFloor(vd4);
  HIRValue* vcl = b.VecCeil(vfl);
  HIRValue* vtr = b.VecTrunc(vcl);
  HIRValue* vrn = b.VecRound(vtr);
  HIRValue* vrc = b.VecRecip(vrn);
  HIRValue* vrs = b.VecRsqrt(vrc);
  HIRValue* vlg = b.VecLog2(vrs);
  HIRValue* vex = b.VecExp2(vlg);
  HIRValue* vf2i = b.VecConvertF2I(vex, ArithFlags::kSaturate, 2U);
  HIRValue* vi2f = b.VecConvertI2F(vf2i, ArithFlags::kUnsigned, 2U);
  HIRValue* vpk = b.VecPack(vi2f, vc1, PackType::kD3dColor);
  HIRValue* vup = b.VecUnpack(vpk, PackType::kFloat16_4);

  // Context, memory, atomics, barriers, clock
  HIRValue* mval = b.Load(cu32, TypeName::kInt32, MemFlags::kBigEndian | MemFlags::kVolatile);
  b.Store(cu32, mval, MemFlags::kBigEndian | MemFlags::kKnownVirtualLow);
  b.MemsetZero128(cu32, MemFlags::kKnownPhysicalDirect);
  HIRValue* ll = b.LoadAcquireReserve(cu32, TypeName::kInt32, MemFlags::kNone);
  HIRValue* sc = b.StoreReleaseConditional(cu32, ll, MemFlags::kNone);
  HIRValue* cas = b.AtomicCompareExchange(cu32, ll, c32, MemFlags::kNone);
  HIRValue* aadd = b.AtomicAdd(cu32, c32, MemFlags::kNone);
  HIRValue* axchg = b.AtomicExchange(cu32, aadd, MemFlags::kNone);
  b.Fence(FenceKind::kFull);
  b.Fence(FenceKind::kLight);
  b.Fence(FenceKind::kDevice);
  b.Fence(FenceKind::kInstruction);
  HIRValue* clk = b.LoadClock();
  b.DebugBreak();
  b.StoreContext(40U, b.Add(clk, b.Add(r3_zext, r3_sext)));
  b.StoreContext(48U, b.Add(cas, axchg));
  b.StoreContext(56U, vup);
  b.StoreContext(72U, b.Or(vcr6, sc));
  b.StoreContext(80U, fp_sel);
  b.StoreContext(88U, r4);
  b.StoreContext(96U, cu64);

  // Calls & branches
  b.Call(0x82002000U);
  b.CallIndirect(cu32);
  b.CallExtern(0x1234ULL);
  b.BranchTrue(cmp_mix, done);

  b.MarkLabel(cont);
  b.BranchFalse(cmp_eq, done);
  b.Trap(0x0F0BU);

  b.MarkLabel(done);
  b.Return();
  b.Finalize();

  const auto validation = HIRValidator::Validate(b.Module());
  INFO("Validation errors: " << (validation.errors.empty() ? "none" : validation.errors[0]));
  CHECK(validation.valid);
  CHECK(b.Module().InstructionCount() > 100U);

  const std::string dump = b.Module().Dump();
  CHECK(dump.find("function test_full_isa @0x82001000") != std::string::npos);
  CHECK(dump.find("vec_pack.d3dcolor") != std::string::npos);
  CHECK(dump.find("vec_unpack.float16_4") != std::string::npos);
  CHECK(dump.find("fence.instruction") != std::string::npos);
  CHECK(dump.find("load.be.vol") != std::string::npos);
  CHECK(dump.find("convert.rz.sat") != std::string::npos);
}

TEST_CASE("HIRValidator detects structural, typing, terminator, and SSA dominance errors",
          "[hir]") {
  SECTION("SSA dominance violation across sibling branches") {
    HIRBuilder b;
    HIRLabel* left = b.NewLabel("left");
    HIRLabel* right = b.NewLabel("right");

    HIRValue* cond = b.LoadContext(0U, TypeName::kInt8);
    b.BranchTrue(cond, right);

    b.MarkLabel(left);
    HIRValue* left_only = b.LoadContext(8U, TypeName::kInt32);
    b.Return();

    b.MarkLabel(right);
    // Illegal: `left_only` is defined in sibling block `left`, which does NOT dominate `right`.
    b.StoreContext(16U, left_only);
    b.Return();
    b.Finalize();

    const auto vr = HIRValidator::Validate(b.Module());
    CHECK(!vr.valid);
    REQUIRE(!vr.errors.empty());
    CHECK(vr.errors[0].find("dominance") != std::string::npos);
  }

  SECTION("Type mismatch caught by validator") {
    HIRModule mod;
    HIRBuilder b(mod);
    HIRValue* a = b.LoadContext(0U, TypeName::kInt32);
    HIRValue* c64 = b.LoadConstantInt64(1);
    (void)b.Add(a, c64);  // Mismatched i32 + i64
    b.Return();
    b.Finalize();

    const auto vr = HIRValidator::Validate(mod);
    CHECK(!vr.valid);
  }

  SECTION("Instruction after terminator in same block rejected") {
    HIRModule mod;
    HIRBlock* blk = mod.AllocBlock();
    mod.AppendBlock(blk);
    blk->AppendInstr(mod.AllocInstr(Opcode::kReturn));
    blk->AppendInstr(mod.AllocInstr(Opcode::kNop));
    mod.RenumberBlocks();

    const auto vr = HIRValidator::Validate(mod);
    CHECK(!vr.valid);
  }

  SECTION("Missing exit terminator enforced by default and relaxable via ValidationOptions") {
    HIRBuilder b;
    HIRValue* v = b.LoadContext(0U, TypeName::kInt32);
    b.StoreContext(4U, v);
    b.Finalize();

    CHECK(!HIRValidator::Validate(b.Module()).valid);
    ValidationOptions relaxed{};
    relaxed.require_exit_terminator = false;
    CHECK(HIRValidator::Validate(b.Module(), relaxed).valid);
  }

  SECTION("Unbound branch target label rejected") {
    HIRBuilder b;
    HIRLabel* unbound = b.NewLabel("never_marked");
    b.Branch(unbound);
    b.Finalize();

    CHECK(!HIRValidator::Validate(b.Module()).valid);
  }

  SECTION("Conditional branch in final block without fallthrough rejected") {
    HIRBuilder b;
    HIRLabel* target = b.NewLabel("self");
    b.MarkLabel(target);
    HIRValue* c = b.LoadContext(0U, TypeName::kInt8);
    b.BranchTrue(c, target);
    b.Finalize();

    CHECK(!HIRValidator::Validate(b.Module()).valid);
  }
}
