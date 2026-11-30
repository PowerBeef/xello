// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/cpu/a64/a64_backend.h"
#include "xmetal/cpu/a64/a64_code_cache.h"
#include "xmetal/cpu/a64/a64_cpu_features.h"
#include "xmetal/cpu/hir/hir_builder.h"
#include "xmetal/cpu/ppc/ppc_context.h"
#include "xmetal/cpu/ppc/ppc_frontend.h"
#include "xmetal/memory/memory.h"

#include <array>
#include <bit>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

using namespace xmetal::cpu::a64;
using namespace xmetal::cpu::hir;
using namespace xmetal::cpu::ppc;
using namespace xmetal::memory;

// Minimal PPC64 big-endian instruction encoders for end-to-end PPC -> HIR -> A64 MAP_JIT tests.
[[nodiscard]] constexpr std::uint32_t PpcAddi(std::uint32_t rt, std::uint32_t ra,
                                              std::int16_t si) noexcept {
  return (14U << 26U) | (rt << 21U) | (ra << 16U) | static_cast<std::uint16_t>(si);
}

[[nodiscard]] constexpr std::uint32_t PpcAdd(std::uint32_t rt, std::uint32_t ra,
                                             std::uint32_t rb) noexcept {
  return (31U << 26U) | (rt << 21U) | (ra << 16U) | (rb << 11U) | (266U << 1U);
}

[[nodiscard]] constexpr std::uint32_t PpcMtspr(std::uint32_t spr, std::uint32_t rs) noexcept {
  const std::uint32_t spr_enc = ((spr & 0x1FU) << 5U) | ((spr >> 5U) & 0x1FU);
  return (31U << 26U) | (rs << 21U) | (spr_enc << 11U) | (467U << 1U);
}

[[nodiscard]] constexpr std::uint32_t PpcBdnz(std::int16_t byte_disp) noexcept {
  // bc 16, 0, bd (decrement CTR, branch if CTR != 0)
  return (16U << 26U) | (16U << 21U) | (0U << 16U) |
         (static_cast<std::uint16_t>(byte_disp) & 0xFFFCU);
}

[[nodiscard]] constexpr std::uint32_t PpcLwz(std::uint32_t rt, std::uint32_t ra,
                                             std::int16_t d) noexcept {
  return (32U << 26U) | (rt << 21U) | (ra << 16U) | static_cast<std::uint16_t>(d);
}

[[nodiscard]] constexpr std::uint32_t PpcStw(std::uint32_t rs, std::uint32_t ra,
                                             std::int16_t d) noexcept {
  return (36U << 26U) | (rs << 21U) | (ra << 16U) | static_cast<std::uint16_t>(d);
}

[[nodiscard]] constexpr std::uint32_t PpcLwarx(std::uint32_t rt, std::uint32_t ra,
                                               std::uint32_t rb) noexcept {
  return (31U << 26U) | (rt << 21U) | (ra << 16U) | (rb << 11U) | (20U << 1U);
}

[[nodiscard]] constexpr std::uint32_t PpcStwcx(std::uint32_t rs, std::uint32_t ra,
                                               std::uint32_t rb) noexcept {
  return (31U << 26U) | (rs << 21U) | (ra << 16U) | (rb << 11U) | (150U << 1U) | 1U;
}

[[nodiscard]] constexpr std::uint32_t PpcBneCr0(std::int16_t byte_disp) noexcept {
  // bc 4, 2, bd (branch if CR0.EQ == 0)
  return (16U << 26U) | (4U << 21U) | (2U << 16U) |
         (static_cast<std::uint16_t>(byte_disp) & 0xFFFCU);
}

[[nodiscard]] constexpr std::uint32_t PpcLvx(std::uint32_t vd, std::uint32_t ra,
                                             std::uint32_t rb) noexcept {
  return (31U << 26U) | (vd << 21U) | (ra << 16U) | (rb << 11U) | (103U << 1U);
}

[[nodiscard]] constexpr std::uint32_t PpcStvx(std::uint32_t vs, std::uint32_t ra,
                                              std::uint32_t rb) noexcept {
  return (31U << 26U) | (vs << 21U) | (ra << 16U) | (rb << 11U) | (231U << 1U);
}

[[nodiscard]] constexpr std::uint32_t PpcVmaddfp(std::uint32_t vd, std::uint32_t va,
                                                 std::uint32_t vb, std::uint32_t vc) noexcept {
  return (4U << 26U) | (vd << 21U) | (va << 16U) | (vb << 11U) | (vc << 6U) | 46U;
}

[[nodiscard]] constexpr std::uint32_t PpcBlr() noexcept {
  return 0x4E800020U;
}

}  // namespace

TEST_CASE("A64 end-to-end Xenon PPC64 + VMX128 -> PpcFrontend -> HIR -> MAP_JIT execution",
          "[a64]") {
  Memory mem;
  REQUIRE(mem.Initialize());
  A64Backend backend;
  A64BackendConfig cfg{};
  cfg.code_cache_size = 8ULL * 1024ULL * 1024ULL;
  REQUIRE(backend.Initialize(&mem, cfg));

  // Allocate guest data arena for big-endian scalar, atomic LL/SC, and 16-byte aligned VMX128 ops.
  const std::uint32_t data_base =
      mem.AllocatePhysical(0x4000U, 0x4000U, PageAccess::kReadWrite, PhysicalMirror::kMirror64K);
  REQUIRE(data_base != 0U);
  mem.Write<std::uint32_t>(data_base + 0x00U, 100U);  // [r3 + 0] = 100
  mem.Write<std::uint32_t>(data_base + 0x04U, 50U);   // [r3 + 4] = 50 (atomic counter)

  // Write 3 big-endian float4 vectors at data_base + 0x10 / 0x20 / 0x30.
  const std::array<float, 4> va = {1.0F, 2.0F, 3.0F, 4.0F};
  const std::array<float, 4> vb = {10.0F, 20.0F, 30.0F, 40.0F};
  const std::array<float, 4> vc = {0.5F, 1.5F, 2.5F, 3.5F};
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    mem.Write<float>(data_base + 0x10U + (i * 4U), va[i]);
    mem.Write<float>(data_base + 0x20U + (i * 4U), vb[i]);
    mem.Write<float>(data_base + 0x30U + (i * 4U), vc[i]);
  }

  // Real Xenon PPC64 + VMX128 function:
  //   r3 = data_base, r4 = loop count (10)
  //   1. Sum 1..10 via CTR + bdnz into r5; add [r3 + 0] (100) -> store to [r3 + 8] (155).
  //   2. Atomic big-endian increment [r3 + 4] via lwarx / addi / stwcx. / bne- loop (50 -> 51).
  //   3. VMX128: lvx v1, [r3+0x10]; lvx v2, [r3+0x20]; lvx v3, [r3+0x30];
  //              vmaddfp v4, v1, v3, v2  (v4 = v1 * v2 + v3); stvx v4, [r3+0x40]
  //   4. blr
  const std::array<std::uint32_t, 20> ppc_program = {
      PpcMtspr(9U, 4U),        // 0x00: mtctr r4 (10)
      PpcAddi(5U, 0U, 0),      // 0x04: li r5, 0
      PpcAddi(6U, 0U, 1),      // 0x08: li r6, 1
      PpcAdd(5U, 5U, 6U),      // 0x0C: loop: add r5, r5, r6
      PpcAddi(6U, 6U, 1),      // 0x10: addi r6, r6, 1
      PpcBdnz(-8),             // 0x14: bdnz loop (-8 bytes -> 0x0C)
      PpcLwz(7U, 3U, 0),       // 0x18: lwz r7, 0(r3)
      PpcAdd(5U, 5U, 7U),      // 0x1C: add r5, r5, r7  (55 + 100 = 155)
      PpcStw(5U, 3U, 8),       // 0x20: stw r5, 8(r3)
      PpcAddi(8U, 0U, 4),      // 0x24: li r8, 4
      PpcLwarx(9U, 3U, 8U),    // 0x28: retry: lwarx r9, r3, r8
      PpcAddi(9U, 9U, 1),      // 0x2C: addi r9, r9, 1
      PpcStwcx(9U, 3U, 8U),    // 0x30: stwcx. r9, r3, r8
      PpcBneCr0(-12),          // 0x34: bne retry (-12 bytes -> 0x28)
      PpcAddi(10U, 0U, 0x10),  // 0x38: li r10, 0x10
      PpcLvx(1U, 3U, 10U),     // 0x3C: lvx v1, r3, r10
      PpcAddi(10U, 0U, 0x20),  // 0x40: li r10, 0x20
      PpcLvx(2U, 3U, 10U),     // 0x44: lvx v2, r3, r10
      PpcAddi(10U, 0U, 0x30),  // 0x48: li r10, 0x30
      PpcLvx(3U, 3U, 10U),     // 0x4C: lvx v3, r3, r10
  };
  // Append vmaddfp + stvx + blr into guest code page and translate via
  // PpcFrontend::TranslateFunction!
  constexpr std::uint32_t k_code_addr = 0x82050000U;
  REQUIRE(mem.AllocateAt(k_code_addr, 0x4000U, PageAccess::kExecuteReadWrite));
  std::uint32_t pc = k_code_addr;
  for (const std::uint32_t insn : ppc_program) {
    mem.Write<std::uint32_t>(pc, insn);
    pc += 4U;
  }
  // vmaddfp vd=4, va=1, vb=3 (addend), vc=2 (multiplier) -> v4 = v1 * v2 + v3!
  mem.Write<std::uint32_t>(pc, PpcVmaddfp(4U, 1U, 3U, 2U));
  pc += 4U;
  mem.Write<std::uint32_t>(pc, PpcAddi(10U, 0U, 0x40));
  pc += 4U;
  mem.Write<std::uint32_t>(pc, PpcStvx(4U, 3U, 10U));
  pc += 4U;
  mem.Write<std::uint32_t>(pc, PpcBlr());
  pc += 4U;

  HIRBuilder builder;
  PpcFrontendOptions fopts{};
  fopts.optimize = true;
  fopts.validate_hir = true;
  const PpcTranslateResult tr =
      PpcFrontend::TranslateFunction(mem, k_code_addr, pc, builder, fopts);
  REQUIRE(tr.ok);
  REQUIRE(tr.unimplemented_opcodes.empty());

  const A64CompileResult cr = backend.CompileHIR(builder.Module(), k_code_addr, "e2e_ppc.xex");
  REQUIRE(cr.ok);

  PPCContext ctx{};
  ctx.r[3] = data_base;
  ctx.r[4] = 10ULL;
  REQUIRE(backend.Execute(&ctx, k_code_addr));

  CHECK(ctx.r[5] == 155ULL);
  CHECK(mem.Read<std::uint32_t>(data_base + 0x08U) == 155U);
  CHECK(mem.Read<std::uint32_t>(data_base + 0x04U) == 51U);
  CHECK(mem.Read<float>(data_base + 0x40U) == Catch::Approx(10.5F));   // 1*10 + 0.5
  CHECK(mem.Read<float>(data_base + 0x44U) == Catch::Approx(41.5F));   // 2*20 + 1.5
  CHECK(mem.Read<float>(data_base + 0x48U) == Catch::Approx(92.5F));   // 3*30 + 2.5
  CHECK(mem.Read<float>(data_base + 0x4CU) == Catch::Approx(163.5F));  // 4*40 + 3.5

  const CodeAuditReport audit = backend.code_cache().AuditAllCommittedCode();
  CHECK(audit.IsClean());
}

TEST_CASE("A64 exhaustive width, lane, pack/unpack, 64-bit atomic, and trap coverage sweep",
          "[a64]") {
  Memory mem;
  REQUIRE(mem.Initialize());

  // 1. Test callback traps & exhaustive scalar/vector/memory widths
  A64Backend backend;
  A64BackendConfig cfg{};
  cfg.code_cache_size = 8ULL * 1024ULL * 1024ULL;
  REQUIRE(backend.Initialize(&mem, cfg));

  const std::uint32_t buf =
      mem.AllocatePhysical(0x4000U, 0x4000U, PageAccess::kReadWrite, PhysicalMirror::kMirror64K);
  REQUIRE(buf != 0U);
  mem.ZeroGuest(buf, 0x1000U);

  std::uint32_t last_trap = 0U;
  backend.SetTrapHandler([&](PPCContext* /*c*/, std::uint32_t code) { last_trap = code; });

  // Build function exercising i8/i16/i32/i64, f32/f64, all VecLaneTypes, all PackTypes,
  // 64-bit atomics (CASAL/LDADDAL/SWPAL/BE AtomicAdd/ldarx/stdcx.), and kDebugBreak/kTrap.
  HIRBuilder b;
  auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
  auto* x8 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt8);
  auto* x16 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), TypeName::kInt16);
  auto* f32a = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(0U)), TypeName::kFloat32);
  auto* f32b = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(1U)), TypeName::kFloat32);
  auto* va = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(0U)), TypeName::kVec128);
  auto* vb = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(1U)), TypeName::kVec128);

  // Small-width integer ops (i8/i16): Add/AddWithCarry/Sub/Mul/MulHi/Div/Neg/Abs/And/Or/Xor/Not/
  // Shl/Shr/Sha/RotateLeft/CLZ/PopCount/ByteSwap/Compare/SetBit/ExtractBit
  auto* a8 = b.Add(x8, b.LoadConstantUint8(5U));
  auto* ca8 = b.DidCarry(a8);
  auto* adc8 = b.AddWithCarry(x8, b.LoadConstantUint8(5U), ca8);
  auto* sub8 = b.Sub(adc8, b.LoadConstantUint8(3U));
  auto* mul8 = b.Mul(sub8, b.LoadConstantUint8(3U));
  auto* mhi8 = b.MulHi(mul8, b.LoadConstantUint8(7U), true);
  auto* div8 = b.Div(x8, b.LoadConstantUint8(3U), false);
  auto* abs8 = b.Abs(b.Neg(div8));
  auto* rot8 = b.RotateLeft(abs8, b.LoadConstantUint8(3U));
  mhi8 = b.Add(mhi8, rot8);
  auto* clz16 = b.CountLeadingZeros(x16);
  auto* pop16 = b.PopCount(x16);
  auto* bswap16 = b.ByteSwap(x16);
  auto* shl16 = b.Shl(bswap16, b.LoadConstantUint16(2U));
  auto* shr16 = b.Shr(shl16, b.LoadConstantUint16(1U));
  auto* sha16 = b.Sha(shr16, b.LoadConstantUint16(1U));
  auto* cmp16 = b.CompareSlt(x16, b.LoadConstantInt16(100));
  auto* sb16 = b.SetBit(sha16, b.LoadConstantUint16(4U), cmp16);
  auto* eb16 = b.ExtractBit(sb16, b.LoadConstantUint16(4U));

  // Scalar f32 full suite + Cast + Convert (int<->float, f32<->f64, unsigned saturate)
  auto* f32_add = b.FpAdd(f32a, f32b);
  auto* f32_sub = b.FpSub(f32_add, f32b);
  auto* f32_mul = b.FpMul(f32_sub, f32b);
  auto* f32_div = b.FpDiv(f32_mul, f32b);
  auto* f32_madd = b.FpMulAdd(f32a, f32b, f32_div);
  auto* f32_msub = b.FpMulSub(f32a, f32b, f32_madd);
  auto* f32_abs = b.FpAbs(b.FpNeg(f32_msub));
  auto* f32_sqrt = b.FpSqrt(f32_abs);
  auto* f32_rec = b.FpRecip(f32_sqrt);
  auto* f32_rsq = b.FpRsqrt(f32_abs);
  auto* f32_min = b.FpMin(f32_rec, f32_rsq);
  auto* f32_max = b.FpMax(f32_min, f32a);
  auto* f32_rnd = b.Round(f32_max, RoundingMode::kToNearest);
  auto* f32_bits = b.Cast(f32_rnd, TypeName::kInt32);
  auto* f64_up = b.Convert(f32_rnd, TypeName::kFloat64);
  auto* u32_sat =
      b.Convert(f64_up, TypeName::kInt32, RoundingMode::kToZero, ConvertFlags::kSaturateUnsigned);
  auto* f32_from_i =
      b.Convert(u32_sat, TypeName::kFloat32, RoundingMode::kToNearest, ConvertFlags::kUnsigned);
  auto* f32_eq = b.FpCompareEq(f32_from_i, f32_from_i);
  auto* f32_le = b.FpCompareLe(f32a, f32b);
  auto* f32_gt = b.FpCompareGt(f32b, f32a);
  auto* f32_ge = b.FpCompareGe(f32b, f32a);

  // Vector lane sweep across i8/u8/i16/u16/i32/u32/i64/u64/f32/f64 + bitwise + shifts + packs
  for (const VecLaneType lt :
       {VecLaneType::kInt8, VecLaneType::kUint8, VecLaneType::kInt16, VecLaneType::kUint16,
        VecLaneType::kInt32, VecLaneType::kUint32, VecLaneType::kInt64, VecLaneType::kUint64,
        VecLaneType::kFloat32, VecLaneType::kFloat64}) {
    auto* vsum = b.VecAdd(va, vb, lt);
    auto* vsub = b.VecSub(vsum, vb, lt);
    auto* vmul = b.VecMul(vsub, vb, lt);
    auto* vneg = b.VecNeg(vmul, lt);
    auto* vabs = b.VecAbs(vneg, lt);
    auto* vmin = b.VecMin(vabs, vb, lt);
    auto* vmax = b.VecMax(vmin, va, lt);
    auto* veq = b.VecCompareEq(vmax, va, lt);
    auto* vgt = b.VecCompareGt(vmax, va, lt);
    auto* vge = b.VecCompareGe(vmax, va, lt);
    va = b.VecXor(b.VecOr(veq, vgt), b.VecAndNot(vge, b.VecNot(vb)));
  }

  // Vector splat, extract, insert, per-lane & 128-bit bit shift, float unary, i2f/f2i w/ shift
  auto* vspl = b.VecSplat(va, VecLaneType::kInt32, 1U);
  auto* vext = b.VecExtract(vspl, 2U, VecLaneType::kInt32);
  auto* vins = b.VecInsert(vspl, vext, 0U, VecLaneType::kInt32);
  auto* vshl = b.VecShiftLeft(vins, b.LoadConstantUint8(2U), VecLaneType::kUint32);
  auto* vshr = b.VecShiftRight(vshl, b.LoadConstantUint8(1U), VecLaneType::kUint32);
  auto* vsha = b.VecShiftArithRight(vshr, b.LoadConstantUint8(1U), VecLaneType::kInt32);
  auto* vbit =
      b.VecShiftRight(vsha, b.LoadConstantUint8(3U), VecLaneType::kUint8, VecShiftMode::kBit128);
  auto* vfl = b.VecConvertI2F(vbit, ArithFlags::kNone, 2U);
  auto* vfl2 = b.VecRound(b.VecTrunc(
      b.VecCeil(b.VecFloor(b.VecRsqrt(b.VecRecip(b.VecAbs(vfl, VecLaneType::kFloat32)))))));
  auto* vfi = b.VecConvertF2I(vfl2, ArithFlags::kSaturate, 2U);

  // Pack / Unpack sweep across ALL remaining PackType formats
  for (const PackType pt :
       {PackType::kFloat16_2, PackType::kUint2101010, PackType::kSint2101010, PackType::kShort2,
        PackType::kShort4, PackType::kUShort2, PackType::kUShort4, PackType::kInt8Saturate,
        PackType::kUint8Saturate, PackType::kInt16Saturate, PackType::kUint16Saturate,
        PackType::kUint8Wrap, PackType::kUint16Wrap}) {
    auto* packed = b.VecPack(vfl, vb, pt);
    vfi = b.VecXor(vfi, b.VecUnpack(packed, pt));
  }
  for (const PackType upt :
       {PackType::kSbyteHi, PackType::kSbyteLo, PackType::kShortHi, PackType::kShortLo}) {
    vfi = b.VecXor(vfi, b.VecUnpack(vfi, upt));
  }

  // Memory load/store i8, i16, f32, f64, v128 + 64-bit atomics (BE AtomicAdd, CASAL, SWPAL,
  // ldarx/stdcx.)
  b.Store(ea, mhi8, MemFlags::kNone);
  auto* ld8 = b.Load(ea, TypeName::kInt8, MemFlags::kNone);
  b.Store(b.Add(ea, b.LoadConstantUint32(8U)), bswap16, MemFlags::kBigEndian);
  auto* ld16 = b.Load(b.Add(ea, b.LoadConstantUint32(8U)), TypeName::kInt16, MemFlags::kBigEndian);
  b.Store(b.Add(ea, b.LoadConstantUint32(16U)), f32a, MemFlags::kBigEndian);
  auto* ldf32 =
      b.Load(b.Add(ea, b.LoadConstantUint32(16U)), TypeName::kFloat32, MemFlags::kBigEndian);
  b.Store(b.Add(ea, b.LoadConstantUint32(32U)), vfi, MemFlags::kBigEndian);
  auto* ldv = b.Load(b.Add(ea, b.LoadConstantUint32(32U)), TypeName::kVec128, MemFlags::kBigEndian);

  auto* ea64 = b.Add(ea, b.LoadConstantUint32(64U));
  auto* old_add64 = b.AtomicAdd(ea64, b.LoadConstantUint64(0x100ULL), MemFlags::kBigEndian);
  auto* old_cas64 = b.AtomicCompareExchange(ea64, b.LoadConstantUint64(0x100ULL),
                                            b.LoadConstantUint64(0x200ULL), MemFlags::kBigEndian);
  auto* old_swp64 = b.AtomicExchange(ea64, b.LoadConstantUint64(0x300ULL), MemFlags::kBigEndian);
  auto* ll64 = b.LoadAcquireReserve(ea64, TypeName::kInt64, MemFlags::kBigEndian);
  auto* sc64 = b.StoreReleaseConditional(ea64, b.Add(ll64, b.LoadConstantUint64(0x55ULL)),
                                         MemFlags::kBigEndian);

  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(10U)), old_add64);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(11U)), old_cas64);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(12U)), old_swp64);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(13U)),
                 b.ZeroExtend(sc64, TypeName::kInt64));
  b.StoreContext(
      static_cast<std::uint32_t>(OffsetOfGpr(14U)),
      b.ZeroExtend(
          b.Add(b.Add(b.ZeroExtend(ld8, TypeName::kInt32), b.ZeroExtend(ld16, TypeName::kInt32)),
                b.Add(f32_bits, b.ZeroExtend(b.Add(b.Add(f32_eq, f32_le), b.Add(f32_gt, f32_ge)),
                                             TypeName::kInt32))),
          TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(15U)),
                 b.ZeroExtend(b.Add(clz16, b.Add(pop16, b.ZeroExtend(eb16, TypeName::kInt16))),
                              TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfFpr(10U)), ldf32);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(10U)), ldv);

  b.DebugBreak();
  b.Trap(0x1234U);
  b.Finalize();

  CompilerOptions opts{};
  opts.enable_constant_propagation = false;
  opts.enable_simplification = false;
  opts.enable_dead_code_elimination = false;
  REQUIRE(PassManager::RunDefaultPipeline(b.Module(), opts).ok);
  REQUIRE(backend.CompileHIR(b.Module(), 0x82060000U, "sweep.xex").ok);

  PPCContext ctx{};
  ctx.r[3] = buf;
  ctx.r[4] = 250ULL;
  ctx.r[5] = 0x0055ULL;
  float f0_v = 2.0F;
  float f1_v = 4.0F;
  std::memcpy(&ctx.f[0], &f0_v, sizeof(float));
  std::memcpy(&ctx.f[1], &f1_v, sizeof(float));
  const auto init_v = xmetal::cpu::hir::Vec128::FromU32(1U, 2U, 3U, 4U);
  std::memcpy(&ctx.v[0], &init_v, 16U);
  std::memcpy(&ctx.v[1], &init_v, 16U);

  REQUIRE(backend.Execute(&ctx, 0x82060000U));
  CHECK(ctx.r[10] == 0ULL);
  CHECK(ctx.r[11] == 0x100ULL);
  CHECK(ctx.r[12] == 0x200ULL);
  CHECK(ctx.r[13] == 1ULL);
  CHECK(mem.Read<std::uint64_t>(buf + 64U) == 0x355ULL);
  CHECK(last_trap == 0x1234U);

  // 2. Test hardware BRK trap intercepted cleanly by A64ExceptionHandler via ExecuteGuarded!
  A64Backend hw_trap_backend;
  A64BackendConfig hw_cfg{};
  hw_cfg.code_cache_size = 4ULL * 1024ULL * 1024ULL;
  hw_cfg.use_hardware_trap_instruction = true;
  REQUIRE(hw_trap_backend.Initialize(&mem, hw_cfg));

  HIRBuilder tb;
  tb.Trap(0x0042U);
  tb.Finalize();
  REQUIRE(hw_trap_backend.CompileHIR(tb.Module(), 0x82070000U, "hwtrap.xex").ok);

  PPCContext tctx{};
  GuestFaultRecord trap_fault{};
  const bool trap_ok = hw_trap_backend.ExecuteGuarded(&tctx, 0x82070000U, &trap_fault);
  CHECK(!trap_ok);
  CHECK(trap_fault.kind == GuestFaultKind::kGuestTrap);
  CHECK(trap_fault.handled);

  const CodeAuditReport audit = backend.code_cache().AuditAllCommittedCode();
  CHECK(audit.IsClean());
}

TEST_CASE("A64 exhaustive ALU, Convert/Round, Float32, and NEON lane matrix", "[a64]") {
  Memory mem;
  REQUIRE(mem.Initialize());

  A64Backend backend;
  A64BackendConfig cfg{};
  cfg.code_cache_size = 8ULL * 1024ULL * 1024ULL;
  REQUIRE(backend.Initialize(&mem, cfg));

  const std::uint32_t buf = mem.AllocateVirtual(0x2000U, 0x1000U, PageAccess::kReadWrite);
  REQUIRE(buf != 0U);

  // Part 1: Full integer ALU, compares, shifts, rotates, casts, selects, converts, rounds, f32 ops.
  {
    HIRBuilder b;
    b.Comment("exhaustive_alu_convert_f32");
    b.Nop();

    auto* a32 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    auto* b32 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt32);
    auto* a64 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), TypeName::kInt64);
    auto* b64 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(6U)), TypeName::kInt64);
    auto* sh_dyn = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(7U)), TypeName::kInt8);
    auto* f32a = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(0U)), TypeName::kFloat32);
    auto* f32b = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(1U)), TypeName::kFloat32);
    auto* f64a = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(2U)), TypeName::kFloat64);
    auto* f64b = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(3U)), TypeName::kFloat64);
    auto* v0 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(0U)), TypeName::kVec128);
    auto* v1 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(1U)), TypeName::kVec128);
    auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(8U)), TypeName::kInt32);

    // Assign (i32, i64, v128), Not (i32, i64), Cast (i32->f32, i64->f64, f64->i64, i32, i64)
    auto* as32 = b.Assign(a32);
    auto* as64 = b.Assign(a64);
    auto* asv = b.Assign(v0);
    auto* not32 = b.Not(as32);
    auto* not64 = b.Not(as64);
    auto* cf32 = b.Cast(a32, TypeName::kFloat32);
    auto* cf64 = b.Cast(a64, TypeName::kFloat64);
    auto* ci64 = b.Cast(f64a, TypeName::kInt64);
    auto* ci32 = b.Cast(a32, TypeName::kInt32);
    auto* ci64_id = b.Cast(a64, TypeName::kInt64);

    // 32-bit bitwise, mul, mulhi (s/u), div (s/u), add-with-carry
    auto* bw32 = b.Xor(b.Or(b.And(as32, b32), not32), ci32);
    auto* mulhi32_s = b.MulHi(a32, b32, false);
    auto* mulhi32_u = b.MulHi(a32, b32, true);
    auto* div32_s = b.Div(a32, b32, false);
    auto* div32_u = b.Div(a32, b32, true);
    auto* awc32 = b.AddWithCarry(a32, b32, b.LoadConstantInt8(1));
    auto* awc32_c = b.DidCarry(awc32);

    // Shifts & rotates: constant (0, valid, >= width) and dynamic, both 32-bit and 64-bit
    auto* sh32_0 = b.Shl(a32, b.LoadConstantInt8(0));
    auto* sh32_big = b.Shr(a32, b.LoadConstantInt8(40));
    auto* sha32_big = b.Sha(a32, b.LoadConstantInt8(40));
    auto* sh32_c = b.Shl(a32, b.LoadConstantInt8(3));
    auto* shr32_c = b.Shr(a32, b.LoadConstantInt8(2));
    auto* sha32_c = b.Sha(a32, b.LoadConstantInt8(2));
    auto* rot32_0 = b.RotateLeft(a32, b.LoadConstantInt8(0));
    auto* rot32_c = b.RotateLeft(a32, b.LoadConstantInt8(5));
    auto* sh32_d = b.Shl(a32, sh_dyn);
    auto* shr32_d = b.Shr(a32, sh_dyn);
    auto* sha32_d = b.Sha(a32, sh_dyn);
    auto* rot32_d = b.RotateLeft(a32, sh_dyn);

    auto* sh64_0 = b.Shl(a64, b.LoadConstantInt8(0));
    auto* sh64_big = b.Shl(a64, b.LoadConstantInt8(70));
    auto* sha64_big = b.Sha(a64, b.LoadConstantInt8(70));
    auto* sh64_c = b.Shl(a64, b.LoadConstantInt8(4));
    auto* shr64_c = b.Shr(a64, b.LoadConstantInt8(4));
    auto* sha64_c = b.Sha(a64, b.LoadConstantInt8(4));
    auto* rot64_0 = b.RotateLeft(a64, b.LoadConstantInt8(0));
    auto* rot64_c = b.RotateLeft(a64, b.LoadConstantInt8(7));
    auto* sh64_d = b.Shl(a64, sh_dyn);
    auto* shr64_d = b.Shr(a64, sh_dyn);
    auto* sha64_d = b.Sha(a64, sh_dyn);
    auto* rot64_d = b.RotateLeft(a64, sh_dyn);

    // ByteSwap for i8, i16, i32, i64, v128
    auto* bs8 = b.ByteSwap(sh_dyn);
    auto* bs32 = b.ByteSwap(a32);
    auto* bs64 = b.ByteSwap(a64);
    auto* bsv = b.ByteSwap(asv);

    // All 10 comparisons on 32-bit and 64-bit
    auto* cmp_sum = b.ZeroExtend(b.CompareEq(a32, b32), TypeName::kInt32);
    cmp_sum = b.Add(cmp_sum, b.ZeroExtend(b.CompareNe(a32, b32), TypeName::kInt32));
    cmp_sum = b.Add(cmp_sum, b.ZeroExtend(b.CompareSlt(a32, b32), TypeName::kInt32));
    cmp_sum = b.Add(cmp_sum, b.ZeroExtend(b.CompareSle(a32, b32), TypeName::kInt32));
    cmp_sum = b.Add(cmp_sum, b.ZeroExtend(b.CompareSgt(a32, b32), TypeName::kInt32));
    cmp_sum = b.Add(cmp_sum, b.ZeroExtend(b.CompareSge(a32, b32), TypeName::kInt32));
    cmp_sum = b.Add(cmp_sum, b.ZeroExtend(b.CompareUlt(a32, b32), TypeName::kInt32));
    cmp_sum = b.Add(cmp_sum, b.ZeroExtend(b.CompareUle(a32, b32), TypeName::kInt32));
    cmp_sum = b.Add(cmp_sum, b.ZeroExtend(b.CompareUgt(a32, b32), TypeName::kInt32));
    cmp_sum = b.Add(cmp_sum, b.ZeroExtend(b.CompareUge(a32, b32), TypeName::kInt32));

    // Select for i32, i64, f32, f64, v128 with both i32 and i64 conditions
    auto* sel_i32 = b.Select(a32, a32, b32);
    auto* sel_i64 = b.Select(a64, a64, b64);
    auto* sel_f32 = b.Select(a32, f32a, f32b);
    auto* sel_f64 = b.Select(a64, f64a, f64b);
    auto* sel_v = b.Select(a64, bsv, v1);

    // Convert: int -> float (s/u, 32/64 -> f32/f64) and float -> int (all rounding modes +
    // sat/unsat)
    auto* i32_f32 =
        b.Convert(a32, TypeName::kFloat32, RoundingMode::kToNearest, ConvertFlags::kNone);
    auto* u32_f32 =
        b.Convert(a32, TypeName::kFloat32, RoundingMode::kToNearest, ConvertFlags::kUnsigned);
    auto* i32_f64 =
        b.Convert(a32, TypeName::kFloat64, RoundingMode::kToNearest, ConvertFlags::kNone);
    auto* u32_f64 =
        b.Convert(a32, TypeName::kFloat64, RoundingMode::kToNearest, ConvertFlags::kUnsigned);
    auto* i64_f32 =
        b.Convert(a64, TypeName::kFloat32, RoundingMode::kToNearest, ConvertFlags::kNone);
    auto* u64_f32 =
        b.Convert(a64, TypeName::kFloat32, RoundingMode::kToNearest, ConvertFlags::kUnsigned);
    auto* i64_f64 =
        b.Convert(a64, TypeName::kFloat64, RoundingMode::kToNearest, ConvertFlags::kNone);
    auto* u64_f64 =
        b.Convert(a64, TypeName::kFloat64, RoundingMode::kToNearest, ConvertFlags::kUnsigned);

    // Float32/Float64 -> Int32/Int64 (signed & unsigned, all rounding modes, sat & non-sat)
    auto* c_s32_rn =
        b.Convert(f32a, TypeName::kInt32, RoundingMode::kToNearest, ConvertFlags::kNone);
    auto* c_s32_rz = b.Convert(f32a, TypeName::kInt32, RoundingMode::kToZero, ConvertFlags::kNone);
    auto* c_s32_rp =
        b.Convert(f32a, TypeName::kInt32, RoundingMode::kToPosInf, ConvertFlags::kNone);
    auto* c_s32_rm =
        b.Convert(f32a, TypeName::kInt32, RoundingMode::kToNegInf, ConvertFlags::kNone);
    auto* c_s32_dy = b.Convert(f32a, TypeName::kInt32, RoundingMode::kDynamic, ConvertFlags::kNone);
    auto* c_u32_rn =
        b.Convert(f32a, TypeName::kInt32, RoundingMode::kToNearest, ConvertFlags::kUnsigned);
    auto* c_u32_rz =
        b.Convert(f32a, TypeName::kInt32, RoundingMode::kToZero, ConvertFlags::kUnsigned);
    auto* c_u32_rp =
        b.Convert(f32a, TypeName::kInt32, RoundingMode::kToPosInf, ConvertFlags::kUnsigned);
    auto* c_u32_rm =
        b.Convert(f32a, TypeName::kInt32, RoundingMode::kToNegInf, ConvertFlags::kUnsigned);
    auto* c_u32_dy =
        b.Convert(f32a, TypeName::kInt32, RoundingMode::kDynamic, ConvertFlags::kUnsigned);
    auto* c_s64_rz =
        b.Convert(f32a, TypeName::kInt64, RoundingMode::kToZero, ConvertFlags::kSaturate);
    auto* c_s64_dy =
        b.Convert(f64a, TypeName::kInt64, RoundingMode::kDynamic, ConvertFlags::kSaturate);
    auto* c_s32_sat_rn =
        b.Convert(f32a, TypeName::kInt32, RoundingMode::kToNearest, ConvertFlags::kSaturate);
    auto* c_s32_sat_rz =
        b.Convert(f32a, TypeName::kInt32, RoundingMode::kToZero, ConvertFlags::kSaturate);
    auto* c_s32_sat_dy =
        b.Convert(f32a, TypeName::kInt32, RoundingMode::kDynamic, ConvertFlags::kSaturate);
    auto* c_u64_sat =
        b.Convert(f64a, TypeName::kInt64, RoundingMode::kToZero,
                  static_cast<ConvertFlags>(static_cast<std::uint16_t>(ConvertFlags::kSaturate) |
                                            static_cast<std::uint16_t>(ConvertFlags::kUnsigned)));
    auto* c_u32_sat =
        b.Convert(f32a, TypeName::kInt32, RoundingMode::kToZero,
                  static_cast<ConvertFlags>(static_cast<std::uint16_t>(ConvertFlags::kSaturate) |
                                            static_cast<std::uint16_t>(ConvertFlags::kUnsigned)));

    // Round (f32 & f64 across all rounding modes)
    auto* r32_rn = b.Round(f32a, RoundingMode::kToNearest);
    auto* r32_rz = b.Round(f32a, RoundingMode::kToZero);
    auto* r32_rp = b.Round(f32a, RoundingMode::kToPosInf);
    auto* r32_rm = b.Round(f32a, RoundingMode::kToNegInf);
    auto* r32_dy = b.Round(f32a, RoundingMode::kDynamic);
    auto* r64_rz = b.Round(f64a, RoundingMode::kToZero);
    auto* r64_rp = b.Round(f64a, RoundingMode::kToPosInf);
    auto* r64_rm = b.Round(f64a, RoundingMode::kToNegInf);
    auto* r64_dy = b.Round(f64a, RoundingMode::kDynamic);

    // Scalar Float32 binary ops + Float64 memory Load/Store (BE) + Context i8/i16
    auto* f32_ops = b.FpMax(
        b.FpMin(b.FpDiv(b.FpMul(b.FpSub(b.FpAdd(f32a, f32b), r32_rz), r32_rn), r32_rp), r32_rm),
        b.FpAdd(b.FpAdd(r32_dy, sel_f32),
                b.FpAdd(b.FpAdd(i32_f32, u32_f32), b.FpAdd(i64_f32, b.FpAdd(u64_f32, cf32)))));
    auto* f64_ops = b.FpAdd(b.FpAdd(b.FpAdd(r64_rz, r64_rp), b.FpAdd(r64_rm, r64_dy)),
                            b.FpAdd(b.FpAdd(i32_f64, u32_f64),
                                    b.FpAdd(b.FpAdd(i64_f64, u64_f64), b.FpAdd(sel_f64, cf64))));
    b.Store(ea, f64_ops, MemFlags::kBigEndian);
    auto* f64_ld = b.Load(ea, TypeName::kFloat64, MemFlags::kBigEndian);

    // Combine outputs so nothing is dead and verify key exact values
    auto* acc32 = b.Add(bw32, b.Add(mulhi32_s, b.Add(mulhi32_u, b.Add(div32_s, div32_u))));
    acc32 = b.Add(acc32, b.Add(awc32, b.ZeroExtend(awc32_c, TypeName::kInt32)));
    acc32 = b.Add(acc32, b.Add(b.Add(sh32_0, sh32_big), b.Add(sha32_big, sh32_c)));
    acc32 = b.Add(acc32, b.Add(b.Add(shr32_c, sha32_c), b.Add(rot32_0, rot32_c)));
    acc32 = b.Add(acc32, b.Add(b.Add(sh32_d, shr32_d), b.Add(sha32_d, rot32_d)));
    acc32 = b.Add(acc32, b.Add(bs32, b.Add(sel_i32, b.ZeroExtend(bs8, TypeName::kInt32))));
    acc32 = b.Add(acc32, b.Add(b.Add(c_s32_rn, c_s32_rz), b.Add(c_s32_rp, c_s32_rm)));
    acc32 = b.Add(acc32, b.Add(b.Add(c_s32_dy, c_u32_rn), b.Add(c_u32_rz, c_u32_rp)));
    acc32 = b.Add(acc32, b.Add(b.Add(c_u32_rm, c_u32_dy), b.Add(b.Add(c_s32_sat_rn, c_s32_sat_rz),
                                                                b.Add(c_s32_sat_dy, c_u32_sat))));

    auto* acc64 = b.Add(not64, b.Add(ci64, b.Add(ci64_id, b.Add(bs64, sel_i64))));
    acc64 = b.Add(acc64, b.Add(b.Add(sh64_0, sh64_big), b.Add(sha64_big, sh64_c)));
    acc64 = b.Add(acc64, b.Add(b.Add(shr64_c, sha64_c), b.Add(rot64_0, rot64_c)));
    acc64 = b.Add(acc64, b.Add(b.Add(sh64_d, shr64_d), b.Add(sha64_d, rot64_d)));
    acc64 = b.Add(acc64, b.Add(b.Add(c_s64_rz, c_s64_dy), c_u64_sat));

    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(10U)),
                   b.ZeroExtend(cmp_sum, TypeName::kInt64));
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(11U)),
                   b.ZeroExtend(acc32, TypeName::kInt64));
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(12U)), acc64);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfFpr(10U)), f32_ops);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfFpr(11U)), f64_ld);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(10U)), sel_v);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(13U)), bs8);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(14U)),
                   b.Truncate(acc32, TypeName::kInt16));
    b.Return();
    b.Finalize();

    CompilerOptions opts{};
    opts.enable_constant_propagation = false;
    opts.enable_simplification = false;
    opts.enable_dead_code_elimination = false;
    REQUIRE(PassManager::RunDefaultPipeline(b.Module(), opts).ok);
    REQUIRE(backend.CompileHIR(b.Module(), 0x82080000U, "alu_matrix.xex").ok);

    PPCContext ctx{};
    ctx.r[3] = 20ULL;
    ctx.r[4] = 7ULL;
    ctx.r[5] = 0x1122334455667788ULL;
    ctx.r[6] = 0x0000000000000003ULL;
    ctx.r[7] = 3ULL;
    ctx.r[8] = buf;
    float fa = 3.75F;
    float fb = 1.25F;
    std::memcpy(&ctx.f[0], &fa, sizeof(float));
    std::memcpy(&ctx.f[1], &fb, sizeof(float));
    ctx.f[2] = 9.5;
    ctx.f[3] = 2.5;
    const auto va =
        xmetal::cpu::hir::Vec128::FromU32(0x11223344U, 0x55667788U, 0x99AABBCCU, 0xDDEEFF00U);
    std::memcpy(&ctx.v[0], &va, 16U);
    std::memcpy(&ctx.v[1], &va, 16U);

    REQUIRE(backend.Execute(&ctx, 0x82080000U));
    // For 20 vs 7: Ne(1), Sgt(1), Sge(1), Ugt(1), Uge(1) => sum == 5.
    CHECK(ctx.r[10] == 5ULL);
    // f64_ld round-tripped cleanly through big-endian guest memory.
    CHECK(std::isfinite(ctx.f[11]));
    CHECK(mem.Read<std::uint64_t>(buf) == std::bit_cast<std::uint64_t>(ctx.f[11]));
  }

  // Part 2: Exhaustive NEON lane types (i8/i16/i32/i64/f32/f64), VecLoadConst, VecSelect,
  // VecAnd, VecSplat (vec + scalar), VecExtract/Insert, VecCompare, VecMin/Max, 128-bit shifts.
  {
    HIRBuilder b;
    auto* v0 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(0U)), TypeName::kVec128);
    auto* v1 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(1U)), TypeName::kVec128);
    auto* s8 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt8);
    auto* s16 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt16);
    auto* s32 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), TypeName::kInt32);
    auto* s64 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(6U)), TypeName::kInt64);
    auto* sf32 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(0U)), TypeName::kFloat32);
    auto* sf64 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(1U)), TypeName::kFloat64);

    auto* vc = b.VecLoadConst(
        xmetal::cpu::hir::Vec128::FromU32(0xFFFFFFFFU, 0x00000000U, 0xFFFFFFFFU, 0x00000000U));
    auto* vand = b.VecAnd(v0, vc);
    auto* vsel = b.VecSelect(vc, v0, v1);

    // VecSplat from vector & scalar for all lane types
    auto* sp_v8 = b.VecSplat(v0, VecLaneType::kInt8, 1U);
    auto* sp_v16 = b.VecSplat(v0, VecLaneType::kInt16, 2U);
    auto* sp_v64 = b.VecSplat(v0, VecLaneType::kInt64, 1U);
    auto* sp_s8 = b.VecSplat(s8, VecLaneType::kInt8);
    auto* sp_s16 = b.VecSplat(s16, VecLaneType::kInt16);
    auto* sp_s32 = b.VecSplat(s32, VecLaneType::kInt32);
    auto* sp_s64 = b.VecSplat(s64, VecLaneType::kInt64);

    // VecExtract & VecInsert across i8/i16/i32/i64/f32/f64
    auto* ex8 = b.VecExtract(sp_s8, 3U, VecLaneType::kInt8);
    auto* ex16 = b.VecExtract(sp_s16, 2U, VecLaneType::kInt16);
    auto* ex64 = b.VecExtract(sp_s64, 1U, VecLaneType::kInt64);
    auto* exf32 = b.VecExtract(v0, 0U, VecLaneType::kFloat32);
    auto* exf64 = b.VecExtract(v0, 1U, VecLaneType::kFloat64);
    auto* in8 = b.VecInsert(v0, ex8, 5U, VecLaneType::kInt8);
    auto* in16 = b.VecInsert(in8, ex16, 3U, VecLaneType::kInt16);
    auto* in64 = b.VecInsert(in16, ex64, 1U, VecLaneType::kInt64);
    auto* inf32 = b.VecInsert(in64, sf32, 0U, VecLaneType::kFloat32);
    auto* inf64 = b.VecInsert(inf32, sf64, 1U, VecLaneType::kFloat64);

    // VecMin / VecMax / VecCompareEq / Gt / Ge across i8/u8/i16/u16/i64/f64
    auto* mm8 = b.VecMax(b.VecMin(v0, v1, VecLaneType::kInt8),
                         b.VecMin(v0, v1, VecLaneType::kUint8), VecLaneType::kUint8);
    auto* mm16 = b.VecMax(b.VecMin(v0, v1, VecLaneType::kInt16),
                          b.VecMin(v0, v1, VecLaneType::kUint16), VecLaneType::kUint16);
    auto* mm32 = b.VecMax(v0, v1, VecLaneType::kInt32);
    auto* mm64 = b.VecMin(b.VecMax(v0, v1, VecLaneType::kFloat64), sp_v64, VecLaneType::kFloat64);
    auto* cmp8 = b.VecCompareGe(b.VecCompareGt(v0, v1, VecLaneType::kInt8),
                                b.VecCompareEq(v0, v1, VecLaneType::kInt8), VecLaneType::kUint8);
    auto* cmp16 = b.VecCompareGe(b.VecCompareGt(v0, v1, VecLaneType::kInt16),
                                 b.VecCompareEq(v0, v1, VecLaneType::kInt16), VecLaneType::kUint16);
    auto* cmp64 =
        b.VecCompareGe(b.VecCompareGt(v0, v1, VecLaneType::kInt64),
                       b.VecCompareEq(v0, v1, VecLaneType::kFloat64), VecLaneType::kFloat64);

    // 128-bit byte & bit shifts (left, logical right, arith right, and >= 128 edge)
    auto* sh_by_r =
        b.VecShiftRight(v0, b.LoadConstantInt8(4), VecLaneType::kUint8, VecShiftMode::kByte128);
    auto* sh_by_ar =
        b.VecShiftArithRight(v0, b.LoadConstantInt8(4), VecLaneType::kInt8, VecShiftMode::kByte128);
    auto* sh_by_ov = b.VecShiftArithRight(v0, b.LoadConstantInt8(20), VecLaneType::kInt8,
                                          VecShiftMode::kByte128);
    auto* sh_bi_l =
        b.VecShiftLeft(v0, b.LoadConstantInt8(13), VecLaneType::kUint8, VecShiftMode::kBit128);
    auto* sh_bi_r =
        b.VecShiftRight(v0, b.LoadConstantInt8(13), VecLaneType::kUint8, VecShiftMode::kBit128);
    auto* sh_bi_ar =
        b.VecShiftArithRight(v0, b.LoadConstantInt8(13), VecLaneType::kInt8, VecShiftMode::kBit128);
    auto* sh_bi_ov = b.VecShiftArithRight(v0, b.LoadConstantUint8(140U), VecLaneType::kInt8,
                                          VecShiftMode::kBit128);

    auto* mix = b.VecXor(b.VecXor(sp_v8, sp_v16), b.VecXor(sp_s32, inf64));
    mix = b.VecXor(mix, b.VecXor(b.VecXor(mm8, mm16), b.VecXor(mm32, mm64)));
    mix = b.VecXor(mix, b.VecXor(b.VecXor(cmp8, cmp16), cmp64));
    mix = b.VecXor(mix, b.VecXor(b.VecXor(sh_by_r, sh_by_ar), b.VecXor(sh_by_ov, sh_bi_l)));
    mix = b.VecXor(mix, b.VecXor(b.VecXor(sh_bi_r, sh_bi_ar), sh_bi_ov));

    b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(10U)), vsel);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(11U)), vand);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(12U)), mix);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfFpr(10U)), exf32);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfFpr(11U)), exf64);
    b.Return();
    b.Finalize();

    CompilerOptions opts{};
    opts.enable_constant_propagation = false;
    opts.enable_simplification = false;
    opts.enable_dead_code_elimination = false;
    REQUIRE(PassManager::RunDefaultPipeline(b.Module(), opts).ok);
    REQUIRE(backend.CompileHIR(b.Module(), 0x82081000U, "vec_matrix.xex").ok);

    PPCContext ctx{};
    ctx.r[3] = 0x5AU;
    ctx.r[4] = 0x1234U;
    ctx.r[5] = 0xCAFEBABEU;
    ctx.r[6] = 0x0123456789ABCDEFULL;
    float s0 = 1.5F;
    std::memcpy(&ctx.f[0], &s0, sizeof(float));
    ctx.f[1] = 2.5;
    const auto va =
        xmetal::cpu::hir::Vec128::FromU32(0x11111111U, 0x22222222U, 0x33333333U, 0x88888888U);
    const auto vb =
        xmetal::cpu::hir::Vec128::FromU32(0xAAAAAAA0U, 0xBBBBBBB0U, 0xCCCCCCC0U, 0xDDDDDDD0U);
    std::memcpy(&ctx.v[0], &va, 16U);
    std::memcpy(&ctx.v[1], &vb, 16U);

    REQUIRE(backend.Execute(&ctx, 0x82081000U));
    // Verify VecSelect(0xFFFFFFFF, 0, 0xFFFFFFFF, 0, va, vb) -> {va[0], vb[1], va[2], vb[3]}
    std::array<std::uint32_t, 4> sel_out{};
    std::array<std::uint32_t, 4> and_out{};
    std::memcpy(sel_out.data(), &ctx.v[10], 16U);
    std::memcpy(and_out.data(), &ctx.v[11], 16U);
    CHECK(sel_out[0] == 0x11111111U);
    CHECK(sel_out[1] == 0xBBBBBBB0U);
    CHECK(sel_out[2] == 0x33333333U);
    CHECK(sel_out[3] == 0xDDDDDDD0U);
    CHECK(and_out[0] == 0x11111111U);
    CHECK(and_out[1] == 0U);
    CHECK(and_out[2] == 0x33333333U);
    CHECK(and_out[3] == 0U);
  }

  const CodeAuditReport audit = backend.code_cache().AuditAllCommittedCode();
  CHECK(audit.IsClean());
}
