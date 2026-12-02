// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/clock.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/a64_cpu_features.h"
#include "xello/cpu/a64/a64_emitter.h"
#include "xello/cpu/a64/a64_exception_handler.h"
#include "xello/cpu/a64/module_info.h"
#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/cpu/ppc/ppc_fpscr.h"
#include "xello/memory/memory.h"

#include <array>
#include <bit>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using namespace xello::cpu::a64;
using namespace xello::cpu::hir;
using namespace xello::cpu::ppc;
using namespace xello::memory;

struct A64TestFixture {
  Memory mem;
  A64Backend backend;

  explicit A64TestFixture(const A64BackendConfig& cfg = {}) {
    REQUIRE(mem.Initialize());
    A64BackendConfig effective = cfg;
    if (effective.code_cache_size == default_jit_pool_bytes) {
      effective.code_cache_size = 8ULL * 1024ULL * 1024ULL;
    }
    REQUIRE(backend.Initialize(&mem, effective));
  }

  void RunBuilder(HIRBuilder& b, PPCContext& ctx, std::uint32_t guest_addr = 0x82001000U) {
    b.Finalize();
    const A64CompileResult res = backend.CompileHIR(b.Module(), guest_addr, "test.xex");
    REQUIRE(res.ok);
    REQUIRE(res.host_code != nullptr);
    REQUIRE(backend.Execute(&ctx, guest_addr));
  }
};

}  // namespace

TEST_CASE("A64 module info and Apple Silicon host feature detection", "[a64]") {
  CHECK(ModuleName() == "xello-cpu-a64");
  CHECK(!AssemblerVersion().empty());

  const A64CpuFeatures& features = A64CpuFeatures::DetectHost();
  // Hard Apple9+ (M3..M6) invariants verified on local Apple Silicon host.
  CHECK(features.feat_lse);
  CHECK(features.feat_lse2);
  CHECK(features.feat_frintts);
  CHECK(features.feat_fp16);
  CHECK(features.cache_line_bytes == 128U);
  CHECK(features.page_size_bytes == 16384U);
}

TEST_CASE("A64 executes ALU, carry, shifts, rotates, CLZ, PopCount, bitops, and compares",
          "[a64]") {
  A64TestFixture fx;
  PPCContext ctx{};
  ctx.r[3] = 0x00000000FFFF0001ULL;
  ctx.r[4] = 0x0000000000010005ULL;
  ctx.r[5] = 0x8000000000000000ULL;
  ctx.r[6] = 0x123456789ABCDEF0ULL;

  HIRBuilder b;
  b.SetGuestRange(0x82001000U, 0x82001100U);

  auto* r3_32 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
  auto* r4_32 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt32);
  auto* r5_64 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), TypeName::kInt64);
  auto* r6_64 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(6U)), TypeName::kInt64);

  // Add + DidCarry (0xFFFF0001 + 0x00010005 = 0x00000006, carry = 1)
  auto* sum32 = b.Add(r3_32, r4_32);
  auto* add_ca = b.DidCarry(sum32);
  // AddWithCarry (0xFFFF0001 + 0x00010005 + 1 = 7, carry = 1)
  auto* adc32 = b.AddWithCarry(r3_32, r4_32, add_ca);
  auto* adc_ca = b.DidCarry(adc32);
  // Sub + DidCarry (no borrow: 0xFFFF0001 >= 0x00010005 -> 1; borrow: r4 - r3 -> 0)
  auto* sub_ok = b.Sub(r3_32, r4_32);
  auto* sub_ca1 = b.DidCarry(sub_ok);
  auto* sub_borrow = b.Sub(r4_32, r3_32);
  auto* sub_ca0 = b.DidCarry(sub_borrow);

  // Mul, MulHi (signed & unsigned), Div (signed & unsigned), Neg, Abs
  auto* prod64 =
      b.Mul(b.ZeroExtend(r3_32, TypeName::kInt64), b.ZeroExtend(r4_32, TypeName::kInt64));
  auto* mulhi_u =
      b.MulHi(b.LoadConstantUint64(0x8000000000000000ULL), b.LoadConstantUint64(4ULL), true);
  auto* mulhi_s =
      b.MulHi(b.LoadConstantInt64(-4LL), b.LoadConstantInt64(0x4000000000000000LL), false);
  auto* div_s = b.Div(b.LoadConstantInt32(-100), b.LoadConstantInt32(7), false);
  auto* div_u = b.Div(b.LoadConstantUint32(100U), b.LoadConstantUint32(7U), true);
  auto* abs_neg = b.Abs(b.Neg(b.LoadConstantInt64(123456789LL)));

  // Over-shift (>= 32 / >= 64) & RotateLeft
  auto* shl_over = b.Shl(r3_32, b.LoadConstantUint32(32U));
  auto* shr_over = b.Shr(r3_32, b.LoadConstantUint32(40U));
  auto* sha_over = b.Sha(r5_64, b.LoadConstantUint64(64U));
  auto* rotl32 = b.RotateLeft(b.LoadConstantUint32(0x12345678U), b.LoadConstantUint32(8U));

  // CLZ, PopCount, ByteSwap, ExtractBit, SetBit, Select, Compares
  auto* clz64 = b.CountLeadingZeros(r6_64);
  auto* pop64 = b.PopCount(r6_64);
  auto* bswap64 = b.ByteSwap(r6_64);
  auto* bit63 = b.ExtractBit(r5_64, b.LoadConstantUint64(63U));
  auto* setbit =
      b.SetBit(b.LoadConstantUint64(0ULL), b.LoadConstantUint64(12U), b.LoadConstantUint8(1U));
  auto* cmp_ugt = b.CompareUgt(r3_32, r4_32);
  auto* sel = b.Select(cmp_ugt, b.LoadConstantUint64(0xCAFEULL), b.LoadConstantUint64(0xDEADULL));

  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(10U)),
                 b.ZeroExtend(sum32, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(11U)),
                 b.ZeroExtend(add_ca, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(12U)),
                 b.ZeroExtend(adc32, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(13U)),
                 b.ZeroExtend(adc_ca, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(14U)),
                 b.ZeroExtend(sub_ca1, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(15U)),
                 b.ZeroExtend(sub_ca0, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(16U)), prod64);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(17U)), mulhi_u);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(18U)), mulhi_s);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(19U)),
                 b.SignExtend(div_s, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(20U)),
                 b.ZeroExtend(div_u, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(21U)), abs_neg);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(22U)),
                 b.ZeroExtend(shl_over, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(23U)),
                 b.ZeroExtend(shr_over, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(24U)), sha_over);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(25U)),
                 b.ZeroExtend(rotl32, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(26U)), clz64);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(27U)), pop64);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(28U)), bswap64);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(29U)),
                 b.ZeroExtend(bit63, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(30U)), setbit);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(31U)), sel);
  b.Return();

  // Disable constant prop so every single instruction actually runs natively in MAP_JIT!
  CompilerOptions opts{};
  opts.enable_constant_propagation = false;
  opts.enable_simplification = false;
  b.Finalize();
  REQUIRE(PassManager::RunDefaultPipeline(b.Module(), opts).ok);
  const auto res = fx.backend.CompileHIR(b.Module(), 0x82001000U, "alu.xex");
  REQUIRE(res.ok);
  REQUIRE(fx.backend.Execute(&ctx, 0x82001000U));

  CHECK(ctx.r[10] == 6ULL);
  CHECK(ctx.r[11] == 1ULL);
  CHECK(ctx.r[12] == 7ULL);
  CHECK(ctx.r[13] == 1ULL);
  CHECK(ctx.r[14] == 1ULL);
  CHECK(ctx.r[15] == 0ULL);
  CHECK(ctx.r[16] == (0xFFFF0001ULL * 0x00010005ULL));
  CHECK(ctx.r[17] == 2ULL);
  CHECK(static_cast<std::int64_t>(ctx.r[18]) == -1LL);
  CHECK(static_cast<std::int64_t>(ctx.r[19]) == -14LL);
  CHECK(ctx.r[20] == 14ULL);
  CHECK(ctx.r[21] == 123456789ULL);
  CHECK(ctx.r[22] == 0ULL);
  CHECK(ctx.r[23] == 0ULL);
  CHECK(ctx.r[24] == 0xFFFFFFFFFFFFFFFFULL);
  CHECK(ctx.r[25] == 0x34567812ULL);
  CHECK(ctx.r[26] == 3ULL);   // clz(0x123456789ABCDEF0) == 3
  CHECK(ctx.r[27] == 32ULL);  // popcount(0x123456789ABCDEF0) == 32
  CHECK(ctx.r[28] == 0xF0DEBC9A78563412ULL);
  CHECK(ctx.r[29] == 1ULL);
  CHECK(ctx.r[30] == (1ULL << 12U));
  CHECK(ctx.r[31] == 0xCAFEULL);

  // Also test M3 baseline fallback (feat_cssc = false) produces identical PopCount & Abs!
  A64CpuFeatures m3_features = A64CpuFeatures::DetectHost();
  m3_features.feat_cssc = false;
  m3_features.feat_afp = false;
  A64TestFixture fx_m3(A64BackendConfig{.feature_overrides = m3_features});

  HIRBuilder b2;
  auto* v_in = b2.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(6U)), TypeName::kInt64);
  auto* p64 = b2.PopCount(v_in);
  auto* a64 = b2.Abs(b2.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(7U)), TypeName::kInt64));
  b2.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(8U)), p64);
  b2.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(9U)), a64);
  b2.Return();

  PPCContext ctx_m3{};
  ctx_m3.r[6] = 0x123456789ABCDEF0ULL;
  ctx_m3.r[7] = static_cast<std::uint64_t>(-987654321LL);
  fx_m3.RunBuilder(b2, ctx_m3, 0x82002000U);
  CHECK(ctx_m3.r[8] == 32ULL);
  CHECK(ctx_m3.r[9] == 987654321ULL);
}

TEST_CASE("A64 executes scalar FPU, fsel, IEEE NaN compares, and FEAT_FRINTTS clamping", "[a64]") {
  A64TestFixture fx;
  PPCContext ctx{};
  ctx.f[0] = 3.5;
  ctx.f[1] = 2.0;
  ctx.f[2] = 1.25;
  ctx.f[3] = std::numeric_limits<double>::quiet_NaN();
  ctx.f[4] = -0.0;
  ctx.f[5] = 1.0e20;
  ctx.f[6] = -1.0e20;
  ctx.f[7] = std::numeric_limits<double>::infinity();
  ctx.f[8] = -std::numeric_limits<double>::infinity();
  ctx.f[9] = 2147483647.6;

  HIRBuilder b;
  auto* f0 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(0U)), TypeName::kFloat64);
  auto* f1 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(1U)), TypeName::kFloat64);
  auto* f2 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(2U)), TypeName::kFloat64);
  auto* fnan = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(3U)), TypeName::kFloat64);
  auto* fneg0 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(4U)), TypeName::kFloat64);
  auto* fpos_big = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(5U)), TypeName::kFloat64);
  auto* fneg_big = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(6U)), TypeName::kFloat64);
  auto* fpinf = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(7U)), TypeName::kFloat64);
  auto* fninf = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(8U)), TypeName::kFloat64);
  auto* fedge = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(9U)), TypeName::kFloat64);

  auto* madd = b.FpMulAdd(f0, f1, f2);           // 3.5 * 2.0 + 1.25 = 8.25
  auto* msub = b.FpMulSub(f0, f1, f2);           // 3.5 * 2.0 - 1.25 = 5.75
  auto* fsel_neg0 = b.FpSelect(fneg0, f0, f1);   // -0.0 >= 0.0 -> true -> 3.5
  auto* fsel_nan = b.FpSelect(fnan, f0, f1);     // NaN -> false -> 2.0
  auto* lt_nan = b.FpCompareLt(fnan, f0);        // NaN < 3.5 -> 0 (NOT 1!)
  auto* unord = b.FpCompareUnordered(fnan, f0);  // 1
  auto* isnan_v = b.FpIsNan(fnan);               // 1

  // FEAT_FRINTTS saturating float-to-int32 / int64 conversions (PowerPC fctiwz / fctiw / fctidz):
  auto* sat_nan_32 =
      b.Convert(fnan, TypeName::kInt32, RoundingMode::kToZero, ConvertFlags::kSaturate);
  auto* sat_pos_32 =
      b.Convert(fpos_big, TypeName::kInt32, RoundingMode::kToZero, ConvertFlags::kSaturate);
  auto* sat_neg_32 =
      b.Convert(fneg_big, TypeName::kInt32, RoundingMode::kToZero, ConvertFlags::kSaturate);
  auto* sat_pinf_32 =
      b.Convert(fpinf, TypeName::kInt32, RoundingMode::kToZero, ConvertFlags::kSaturate);
  auto* sat_ninf_32 =
      b.Convert(fninf, TypeName::kInt32, RoundingMode::kToZero, ConvertFlags::kSaturate);
  auto* sat_edge_rn =
      b.Convert(fedge, TypeName::kInt32, RoundingMode::kDynamic, ConvertFlags::kSaturate);
  auto* sat_flag = b.DidSaturate(sat_pos_32);
  auto* sat_nan_64 =
      b.Convert(fnan, TypeName::kInt64, RoundingMode::kToZero, ConvertFlags::kSaturate);
  auto* sat_pos_64 =
      b.Convert(fpinf, TypeName::kInt64, RoundingMode::kToZero, ConvertFlags::kSaturate);

  b.StoreContext(static_cast<std::uint32_t>(OffsetOfFpr(10U)), madd);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfFpr(11U)), msub);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfFpr(12U)), fsel_neg0);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfFpr(13U)), fsel_nan);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(10U)),
                 b.ZeroExtend(lt_nan, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(11U)),
                 b.ZeroExtend(unord, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(12U)),
                 b.ZeroExtend(isnan_v, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(13U)),
                 b.ZeroExtend(sat_nan_32, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(14U)),
                 b.ZeroExtend(sat_pos_32, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(15U)),
                 b.ZeroExtend(sat_neg_32, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(16U)),
                 b.ZeroExtend(sat_pinf_32, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(17U)),
                 b.ZeroExtend(sat_ninf_32, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(18U)),
                 b.ZeroExtend(sat_edge_rn, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(19U)),
                 b.ZeroExtend(sat_flag, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(20U)), sat_nan_64);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(21U)), sat_pos_64);
  b.Return();

  fx.RunBuilder(b, ctx, 0x82003000U);

  CHECK(ctx.f[10] == Catch::Approx(8.25));
  CHECK(ctx.f[11] == Catch::Approx(5.75));
  CHECK(ctx.f[12] == Catch::Approx(3.5));
  CHECK(ctx.f[13] == Catch::Approx(2.0));
  CHECK(ctx.r[10] == 0ULL);
  CHECK(ctx.r[11] == 1ULL);
  CHECK(ctx.r[12] == 1ULL);
  CHECK(static_cast<std::uint32_t>(ctx.r[13]) == 0x80000000U);  // NaN -> INT32_MIN
  CHECK(static_cast<std::uint32_t>(ctx.r[14]) == 0x7FFFFFFFU);  // +1e20 -> INT32_MAX
  CHECK(static_cast<std::uint32_t>(ctx.r[15]) == 0x80000000U);  // -1e20 -> INT32_MIN
  CHECK(static_cast<std::uint32_t>(ctx.r[16]) == 0x7FFFFFFFU);  // +Inf -> INT32_MAX
  CHECK(static_cast<std::uint32_t>(ctx.r[17]) == 0x80000000U);  // -Inf -> INT32_MIN
  CHECK(static_cast<std::uint32_t>(ctx.r[18]) == 0x7FFFFFFFU);  // 2147483647.6 RN -> INT32_MAX
  CHECK(ctx.r[19] == 1ULL);                                     // DidSaturate == 1
  CHECK(ctx.r[20] == 0x8000000000000000ULL);                    // NaN -> INT64_MIN
  CHECK(ctx.r[21] == 0x7FFFFFFFFFFFFFFFULL);                    // +Inf -> INT64_MAX

  // Confirm FRINTTS instructions were emitted and code cache is 100% SME/x18 clean!
  const CodeAuditReport audit = fx.backend.code_cache().AuditAllCommittedCode();
  CHECK(audit.IsClean());
  CHECK(audit.frintts_count >= 7U);
}

TEST_CASE("A64 executes NEON VMX128 (vperm TBL, FMLA, dot3/4, CR6, D3D pack/unpack, log2/exp2)",
          "[a64]") {
  A64TestFixture fx;
  PPCContext ctx{};
  ctx.vscr = vscr_non_java_mask;

  // v0 = [1.0, 2.0, 3.0, 4.0], v1 = [5.0, 6.0, 7.0, 8.0], v2 = [0.5, 0.5, 0.5, 0.5]
  const auto v0_init = xello::cpu::hir::Vec128::FromF32(1.0F, 2.0F, 3.0F, 4.0F);
  const auto v1_init = xello::cpu::hir::Vec128::FromF32(5.0F, 6.0F, 7.0F, 8.0F);
  const auto v2_init = xello::cpu::hir::Vec128::FromF32(0.5F, 0.5F, 0.5F, 0.5F);
  std::memcpy(&ctx.v[0], &v0_init, 16U);
  std::memcpy(&ctx.v[1], &v1_init, 16U);
  std::memcpy(&ctx.v[2], &v2_init, 16U);

  // Byte vectors v3 & v4 for vperm TBL test
  std::array<std::uint8_t, 16> b3{};
  std::array<std::uint8_t, 16> b4{};
  std::array<std::uint8_t, 16> ctrl{};
  for (std::uint8_t i = 0U; i < 16U; ++i) {
    b3[i] = static_cast<std::uint8_t>(0x10U + i);
    b4[i] = static_cast<std::uint8_t>(0xA0U + i);
    ctrl[i] = static_cast<std::uint8_t>((i & 1U) == 0U ? i : (16U + i));
  }
  std::memcpy(&ctx.v[3], b3.data(), 16U);
  std::memcpy(&ctx.v[4], b4.data(), 16U);
  std::memcpy(&ctx.v[5], ctrl.data(), 16U);

  // Normalized color in v6 for D3DCOLOR pack/unpack
  // D3DCOLOR Xenon 3.0-biased input in v6: R=0xFF, G=0x80, B=0x00, A=0xFF
  const auto col_init =
      xello::cpu::hir::Vec128::FromU32(0x404000FFU, 0x40400080U, 0x40400000U, 0x404000FFU);
  std::memcpy(&ctx.v[6], &col_init, 16U);

  // Saturating u8 vectors in v7 & v8 (200 + 100 -> 255, DidSaturate = 1)
  const auto sat_a = xello::cpu::hir::Vec128::SplatU8(200U);
  const auto sat_b = xello::cpu::hir::Vec128::SplatU8(100U);
  std::memcpy(&ctx.v[7], &sat_a, 16U);
  std::memcpy(&ctx.v[8], &sat_b, 16U);

  HIRBuilder b;
  auto* v0 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(0U)), TypeName::kVec128);
  auto* v1 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(1U)), TypeName::kVec128);
  auto* v2 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(2U)), TypeName::kVec128);
  auto* v3 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(3U)), TypeName::kVec128);
  auto* v4 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(4U)), TypeName::kVec128);
  auto* v5 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(5U)), TypeName::kVec128);
  auto* v6 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(6U)), TypeName::kVec128);
  auto* v7 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(7U)), TypeName::kVec128);
  auto* v8 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(8U)), TypeName::kVec128);

  auto* vmadd = b.VecMulAdd(v0, v1, v2, VecLaneType::kFloat32);  // [5.5, 12.5, 21.5, 32.5]
  auto* dot3 = b.VecDotProduct3(v0, v1);                         // 1*5 + 2*6 + 3*7 = 38.0
  auto* dot4 = b.VecDotProduct4(v0, v1);                         // 38 + 4*8 = 70.0
  auto* vperm = b.VecPermute(v3, v4, v5);                        // 2-reg NEON TBL
  auto* swiz = b.VecSwizzle(v0, 0x1BU);                          // reverse lanes [4,3,2,1]
  auto* cmp_all = b.VecCompareGt(v1, v0, VecLaneType::kFloat32);
  auto* cr6_all = b.VecCompareCr6(cmp_all, VecLaneType::kFloat32);  // 0x8 (all true)
  auto* cmp_none = b.VecCompareGt(v0, v1, VecLaneType::kFloat32);
  auto* cr6_none = b.VecCompareCr6(cmp_none, VecLaneType::kFloat32);  // 0x2 (all false)

  auto* d3d_packed = b.VecPack(v6, b.LoadZero(TypeName::kVec128), PackType::kD3dColor);
  auto* d3d_unpacked = b.VecUnpack(d3d_packed, PackType::kD3dColor);
  auto* fp16_packed = b.VecPack(v0, v1, PackType::kFloat16_4);
  auto* fp16_unpacked = b.VecUnpack(fp16_packed, PackType::kFloat16_4);

  auto* sat_sum = b.VecAdd(v7, v8, VecLaneType::kUint8, ArithFlags::kSaturate);
  auto* sat_did = b.DidSaturate(sat_sum);

  auto* log2_v =
      b.VecLog2(b.VecLoadConst(xello::cpu::hir::Vec128::FromF32(1.0F, 2.0F, 4.0F, 8.0F)));
  auto* exp2_v = b.VecExp2(log2_v);

  auto* shl_byte =
      b.VecShiftLeft(v3, b.LoadConstantUint8(2U), VecLaneType::kUint8, VecShiftMode::kByte128);

  b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(10U)), vmadd);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(11U)), dot3);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(12U)), dot4);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(13U)), vperm);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(14U)), swiz);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfCrField(6U)),
                 b.ZeroExtend(cr6_all, TypeName::kInt32));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfCrField(7U)),
                 b.ZeroExtend(cr6_none, TypeName::kInt32));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(15U)), d3d_packed);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(16U)), d3d_unpacked);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(17U)), fp16_unpacked);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(18U)), sat_sum);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(10U)),
                 b.ZeroExtend(sat_did, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(19U)), exp2_v);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(20U)), shl_byte);
  b.Return();

  fx.RunBuilder(b, ctx, 0x82004000U);

  CHECK(ctx.v[10].f32[0] == Catch::Approx(5.5F));
  CHECK(ctx.v[10].f32[1] == Catch::Approx(12.5F));
  CHECK(ctx.v[10].f32[2] == Catch::Approx(21.5F));
  CHECK(ctx.v[10].f32[3] == Catch::Approx(32.5F));
  CHECK(ctx.v[11].f32[0] == Catch::Approx(38.0F));
  CHECK(ctx.v[11].f32[3] == Catch::Approx(38.0F));
  CHECK(ctx.v[12].f32[0] == Catch::Approx(70.0F));
  CHECK(ctx.v[12].f32[3] == Catch::Approx(70.0F));

  for (std::uint8_t i = 0U; i < 16U; ++i) {
    const std::uint8_t expected = (i & 1U) == 0U ? static_cast<std::uint8_t>(0x10U + i)
                                                 : static_cast<std::uint8_t>(0xA0U + i);
    CHECK(ctx.v[13].u8[i] == expected);
  }
  CHECK(ctx.v[14].f32[0] == Catch::Approx(4.0F));
  CHECK(ctx.v[14].f32[1] == Catch::Approx(3.0F));
  CHECK(ctx.v[14].f32[2] == Catch::Approx(2.0F));
  CHECK(ctx.v[14].f32[3] == Catch::Approx(1.0F));

  CHECK(ctx.cr_fields[6] == 0x8U);
  CHECK(ctx.cr_fields[7] == 0x2U);

  CHECK(ctx.v[15].u32[3] == 0xFFFF8000U);  // Word 3: A=255, R=255, G=128, B=0
  CHECK(ctx.v[16].u32[0] == 0x3F8000FFU);  // Xenon 1.0f-biased: 0x3F800000 | R (255)
  CHECK(ctx.v[16].u32[1] == 0x3F800080U);  // Xenon 1.0f-biased: 0x3F800000 | G (128)
  CHECK(ctx.v[16].u32[2] == 0x3F800000U);  // Xenon 1.0f-biased: 0x3F800000 | B (0)
  CHECK(ctx.v[16].u32[3] == 0x3F8000FFU);  // Xenon 1.0f-biased: 0x3F800000 | A (255)

  CHECK(ctx.v[17].f32[0] == Catch::Approx(1.0F));
  CHECK(ctx.v[17].f32[1] == Catch::Approx(2.0F));
  CHECK(ctx.v[17].f32[2] == Catch::Approx(3.0F));
  CHECK(ctx.v[17].f32[3] == Catch::Approx(4.0F));

  CHECK(ctx.v[18].u8[0] == 255U);
  CHECK(ctx.r[10] == 1ULL);

  CHECK(ctx.v[19].f32[0] == Catch::Approx(1.0F));
  CHECK(ctx.v[19].f32[1] == Catch::Approx(2.0F));
  CHECK(ctx.v[19].f32[2] == Catch::Approx(4.0F));
  CHECK(ctx.v[19].f32[3] == Catch::Approx(8.0F));

  CHECK(ctx.v[20].u8[0] == 0U);
  CHECK(ctx.v[20].u8[1] == 0U);
  CHECK(ctx.v[20].u8[2] == 0x10U);
  CHECK(ctx.v[20].u8[15] == 0x1DU);

  // Hard invariant: ZERO SME instructions anywhere in the emitted code cache!
  const CodeAuditReport audit = fx.backend.code_cache().AuditAllCommittedCode();
  CHECK(audit.IsClean());
}

TEST_CASE("A64 memory big-endian fusion, 0xE0000000 +0x1000, store-before-dirty, DC ZVA, and MMIO",
          "[a64]") {
  A64TestFixture fx;
  PPCContext ctx{};

  // Allocate a virtual-low page (< 0xA0000000) to verify virtual stores never dirty physical RAM.
  const std::uint32_t vlow_addr = fx.mem.AllocateVirtual(0x4000U, 0x4000U, PageAccess::kReadWrite);
  REQUIRE(vlow_addr != 0U);
  REQUIRE(vlow_addr < physical_mirror_64k_base);

  // Register a test MMIO window at xenos_gpu_mmio_base (0x7FC80000).
  std::uint32_t mmio_reg_val = 0x11223344U;
  REQUIRE(fx.mem.mmio_registry().RegisterRange(
      xenos_gpu_mmio_base, 0x1000U,
      [&](std::uint32_t /*addr*/) -> std::uint32_t { return mmio_reg_val; },
      [&](std::uint32_t /*addr*/, std::uint32_t v) { mmio_reg_val = v; }, "test-mmio"));

  // Pre-fill physical cache line at physical 0x00004000 (page 4) with 0xAA for dcbz128 test.
  std::memset(fx.mem.TranslatePhysical(0x00004000U), 0xAA, 256U);

  // Reset all 131,072 physical 4 KiB dirty bytes to clean (1).
  fx.mem.dirty_tracker().ResetAllClean();
  REQUIRE(!fx.mem.dirty_tracker().IsPageDirty(0U));
  REQUIRE(!fx.mem.dirty_tracker().IsPageDirty(1U));
  REQUIRE(!fx.mem.dirty_tracker().IsPageDirty(4U));

  ctx.r[1] = vlow_addr;            // Virtual-low base (r1 stack)
  ctx.r[3] = 0xE0000000U;          // 0xE0000000 mirror -> physical 0x00001000 (page 1!)
  ctx.r[4] = 0xA0004030U;          // Unaligned offset inside 128-byte line at phys 0x4000 (page 4!)
  ctx.r[5] = xenos_gpu_mmio_base;  // MMIO register

  HIRBuilder b;
  auto* ea_vlow = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(1U)), TypeName::kInt32);
  auto* ea_e000 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
  auto* ea_dcbz = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt32);
  auto* ea_mmio = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), TypeName::kInt32);

  // 1. Virtual-low store + big-endian load back (should NOT dirty physical RAM!)
  b.Store(ea_vlow, b.LoadConstantUint32(0xDEADBEEFU), MemFlags::kBigEndian);
  auto* vlow_read = b.Load(ea_vlow, TypeName::kInt32, MemFlags::kBigEndian);

  // 2. Store 64-bit big-endian to 0xE0000000 -> lands at physical 0x00001000 (page 1) & dirties
  // page 1!
  b.Store(ea_e000, b.LoadConstantUint64(0x0123456789ABCDEFULL), MemFlags::kBigEndian);
  auto* e000_read = b.Load(ea_e000, TypeName::kInt64, MemFlags::kBigEndian);

  // 3. dcbz128 (DC ZVA) on 0xA0004030 -> zeroes exact 128 B [0x4000..0x4080) & dirties page 4!
  b.MemsetZero128(ea_dcbz);

  // 4. Barriers & guest clock read
  b.Fence(FenceKind::kFull);
  b.Fence(FenceKind::kDevice);
  b.Fence(FenceKind::kInstruction);
  auto* t0 = b.LoadClock();

  // 5. MMIO read, modify, write
  auto* mmio_old = b.Load(ea_mmio, TypeName::kInt32, MemFlags::kBigEndian);
  b.Store(ea_mmio, b.LoadConstantUint32(0x55667788U), MemFlags::kBigEndian);

  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(10U)),
                 b.ZeroExtend(vlow_read, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(11U)), e000_read);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(12U)), t0);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(13U)),
                 b.ZeroExtend(mmio_old, TypeName::kInt64));
  b.Return();

  // Prime GuestClock::Global() past tick 0 so fast -O3 Release runs never read CNTVCT_EL0 within
  // the first 41.67 ns tick after lazy initialization.
  while (xello::base::QueryGuestTickCount() == 0ULL) {
  }

  fx.RunBuilder(b, ctx, 0x82005000U);

  CHECK(ctx.r[10] == 0xDEADBEEFULL);
  CHECK(ctx.r[11] == 0x0123456789ABCDEFULL);
  CHECK(ctx.r[12] > 0ULL);
  CHECK(ctx.r[13] == 0x11223344ULL);
  CHECK(mmio_reg_val == 0x55667788U);

  // Verify big-endian bytes written through 0xE0000000 landed at physical 0x00001000 (0xA0001000)!
  CHECK(fx.mem.Read<std::uint64_t>(0xA0001000U) == 0x0123456789ABCDEFULL);
  CHECK(fx.mem.Read<std::uint64_t>(0xC0001000U) == 0x0123456789ABCDEFULL);
  const std::uint8_t* phys_p1 = fx.mem.TranslatePhysical(0x00001000U);
  CHECK(phys_p1[0] == 0x01U);
  CHECK(phys_p1[7] == 0xEFU);

  // Verify strict dirty-table polarity (0 = dirty, 1 = clean) and virtual-low non-dirtying!
  CHECK(!fx.mem.dirty_tracker().IsPageDirty(0U));
  CHECK(fx.mem.dirty_tracker().IsPageDirty(1U));
  CHECK(fx.mem.dirty_tracker().RawTableData()[1] == 0U);
  CHECK(fx.mem.dirty_tracker().IsPageDirty(4U));
  CHECK(fx.mem.dirty_tracker().RawTableData()[4] == 0U);
  const std::uint32_t vlow_page_idx = (vlow_addr & physical_address_mask) >> guest_page_shift_4k;
  if (vlow_page_idx != 1U && vlow_page_idx != 4U) {
    CHECK(!fx.mem.dirty_tracker().IsPageDirty(vlow_page_idx));
  }

  // Verify DC ZVA zeroed exact 128-byte cache line [0x4000..0x4080) and preserved [0x4080..0x4100).
  const std::uint8_t* dcbz_mem = fx.mem.TranslatePhysical(0x00004000U);
  for (std::size_t i = 0U; i < 128U; ++i) {
    REQUIRE(dcbz_mem[i] == 0x00U);
  }
  for (std::size_t i = 128U; i < 256U; ++i) {
    REQUIRE(dcbz_mem[i] == 0xAAU);
  }

  const CodeAuditReport audit = fx.backend.code_cache().AuditAllCommittedCode();
  CHECK(audit.IsClean());
  CHECK(audit.dc_zva_count >= 1U);
}

TEST_CASE("A64 control flow loops, direct/indirect calls, kCallExtern FPCR re-entry, and spills",
          "[a64]") {
  A64TestFixture fx;
  PPCContext ctx{};
  ctx.fpscr = static_cast<std::uint32_t>(PpcRoundingMode::kTowardPosInf);  // RP rounding mode

  // Extern call handler intentionally clobbers host FPCR to RZ; GuestToHostThunk MUST restore RP!
  std::uint64_t seen_extern_id = 0ULL;
  fx.backend.SetExternCallHandler([&](PPCContext* c, std::uint64_t sym_id) {
    seen_extern_id = sym_id;
    c->r[3] += 1000ULL;
    PPCFPSCR::WriteHostFpcr(arm64_fpcr_rmode_rz);
  });

  // Callee at 0x82006100: adds 1..r4 in a loop -> stores sum into r3.
  {
    HIRBuilder callee;
    auto* loop_hdr = callee.NewLabel("loop");
    auto* loop_end = callee.NewLabel("done");
    callee.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)),
                        callee.LoadConstantUint64(0ULL));
    callee.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)),
                        callee.LoadConstantUint64(1ULL));
    callee.Branch(loop_hdr);

    callee.MarkLabel(loop_hdr);
    auto* i = callee.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), TypeName::kInt64);
    auto* n = callee.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt64);
    auto* done = callee.CompareUgt(i, n);
    callee.BranchTrue(done, loop_end);
    auto* acc = callee.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt64);
    callee.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), callee.Add(acc, i));
    callee.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)),
                        callee.Add(i, callee.LoadConstantUint64(1ULL)));
    callee.Branch(loop_hdr);

    callee.MarkLabel(loop_end);
    callee.Return();
    callee.Finalize();
    REQUIRE(fx.backend.CompileHIR(callee.Module(), 0x82006100U, "callee.xex").ok);
  }

  // Caller at 0x82006000: calls callee directly, calls callee indirectly via r6, calls extern,
  // and verifies FPCR was restored to RP (round(1.1) -> 2.0!).
  {
    HIRBuilder caller;
    auto* live_val =
        caller.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(7U)), TypeName::kInt64);
    caller.Call(0x82006100U);
    auto* first_sum =
        caller.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt64);
    auto* ind_target =
        caller.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(6U)), TypeName::kInt32);
    caller.CallIndirect(ind_target);
    caller.CallExtern(0x53430002ULL);
    // Test FPCR dynamic rounding (must be RP restored by GuestToHostThunk: 1.1 -> 2.0, NOT 1.0!).
    auto* f_in =
        caller.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(0U)), TypeName::kFloat64);
    auto* f_rnd = caller.Round(f_in, RoundingMode::kDynamic);
    caller.StoreContext(static_cast<std::uint32_t>(OffsetOfFpr(1U)), f_rnd);
    // Verify call-crossing live SSA values survived all 3 calls!
    caller.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(8U)),
                        caller.Add(live_val, first_sum));
    caller.Return();
    caller.Finalize();
    REQUIRE(fx.backend.CompileHIR(caller.Module(), 0x82006000U, "caller.xex").ok);
  }

  ctx.r[4] = 100ULL;         // sum(1..100) = 5050
  ctx.r[6] = 0x82006100ULL;  // indirect target
  ctx.r[7] = 42ULL;          // live across calls
  ctx.f[0] = 1.1;            // rounds to 2.0 under RP!

  REQUIRE(fx.backend.Execute(&ctx, 0x82006000U));
  CHECK(seen_extern_id == 0x53430002ULL);
  CHECK(ctx.r[3] == 6050ULL);  // 5050 + 1000 from extern
  CHECK(ctx.r[8] == 5092ULL);  // 42 + 5050 preserved across calls
  CHECK(ctx.f[1] == Catch::Approx(2.0));
  CHECK(fx.backend.stats().extern_calls == 1U);

  // High register pressure spill test (28 simultaneously live GPRs + 36 simultaneously live
  // Vec128s).
  {
    HIRBuilder sp;
    std::vector<HIRValue*> gprs;
    std::vector<HIRValue*> vecs;
    gprs.reserve(28U);
    vecs.reserve(36U);
    for (std::uint32_t i = 0U; i < 28U; ++i) {
      gprs.push_back(
          sp.Add(sp.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(0U)), TypeName::kInt64),
                 sp.LoadConstantUint64(i + 1ULL)));
    }
    for (std::uint32_t i = 0U; i < 36U; ++i) {
      vecs.push_back(
          sp.VecAdd(sp.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(0U)), TypeName::kVec128),
                    sp.VecLoadConst(xello::cpu::hir::Vec128::SplatF32(static_cast<float>(i + 1U))),
                    VecLaneType::kFloat32));
    }
    HIRValue* gsum = sp.LoadConstantUint64(0ULL);
    for (HIRValue* g : gprs) {
      gsum = sp.Add(gsum, g);
    }
    HIRValue* vsum = sp.LoadZero(TypeName::kVec128);
    for (HIRValue* v : vecs) {
      vsum = sp.VecAdd(vsum, v, VecLaneType::kFloat32);
    }
    sp.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(9U)), gsum);
    sp.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(9U)), vsum);
    sp.Return();
    sp.Finalize();
    REQUIRE(fx.backend.CompileHIR(sp.Module(), 0x82007000U, "spill.xex").ok);
    CHECK(sp.Module().SpillSlotCount() > 0U);

    PPCContext sctx{};
    sctx.r[0] = 10ULL;
    const auto base_v = xello::cpu::hir::Vec128::SplatF32(1.0F);
    std::memcpy(&sctx.v[0], &base_v, 16U);
    REQUIRE(fx.backend.Execute(&sctx, 0x82007000U));

    // Sum_{i=1..28} (10 + i) = 280 + 406 = 686
    CHECK(sctx.r[9] == 686ULL);
    // Sum_{i=1..36} (1 + i) = 36 + 666 = 702
    CHECK(sctx.v[9].f32[0] == Catch::Approx(702.0F));
  }
}

TEST_CASE("A64 tail/noreturn kCall, kCallIndirect, and kCallExtern exit via epilogue",
          "[a64][ctrl][tailcall]") {
  A64TestFixture fx;

  std::uint64_t extern_hits = 0U;
  fx.backend.SetExternCallHandler([&](PPCContext* ctx, std::uint64_t sym_id) {
    ++extern_hits;
    ctx->r[3] = sym_id;
  });

  // Helper callee at 0x82008000: sets r3 = r3 + 0x1000 and returns.
  {
    HIRBuilder helper;
    auto* cur = helper.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt64);
    helper.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)),
                        helper.Add(cur, helper.LoadConstantUint64(0x1000ULL)));
    helper.Return();
    helper.Finalize();
    REQUIRE(fx.backend.CompileHIR(helper.Module(), 0x82008000U, "tail_helper.xex").ok);
  }

  // 1. Direct kCall with kTail | kNoReturn in a non-final basic block (must NOT fall into poison).
  {
    HIRBuilder b;
    auto* poison_lbl = b.NewLabel("poison_after_tail_call");
    auto* take_poison =
        b.CompareNe(b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt64),
                    b.LoadConstantUint64(0ULL));
    b.BranchTrue(take_poison, poison_lbl);
    b.Call(0x82008000U, CallFlags::kTail | CallFlags::kNoReturn);

    b.MarkLabel(poison_lbl);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(10U)),
                   b.LoadConstantUint64(0xDEAD1111ULL));
    b.Return();
    b.Finalize();
    REQUIRE(fx.backend.CompileHIR(b.Module(), 0x82008100U, "tail_direct.xex").ok);

    PPCContext ctx{};
    ctx.r[3] = 0x111ULL;
    ctx.r[4] = 0ULL;
    ctx.r[10] = 0ULL;
    REQUIRE(fx.backend.Execute(&ctx, 0x82008100U));
    CHECK(ctx.r[3] == 0x1111ULL);
    CHECK(ctx.r[10] == 0ULL);

    // Sanity: alternate path still reaches the second block when branch is taken.
    ctx.r[4] = 1ULL;
    REQUIRE(fx.backend.Execute(&ctx, 0x82008100U));
    CHECK(ctx.r[10] == 0xDEAD1111ULL);
  }

  // 2. Indirect kCallIndirect with kTail | kNoReturn in a non-final basic block (tail bctr).
  {
    HIRBuilder b;
    auto* poison_lbl = b.NewLabel("poison_after_tail_indirect");
    auto* take_poison =
        b.CompareNe(b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt64),
                    b.LoadConstantUint64(0ULL));
    b.BranchTrue(take_poison, poison_lbl);
    auto* target = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(6U)), TypeName::kInt32);
    b.CallIndirect(target, CallFlags::kTail | CallFlags::kNoReturn);

    b.MarkLabel(poison_lbl);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(10U)),
                   b.LoadConstantUint64(0xDEAD2222ULL));
    b.Return();
    b.Finalize();
    REQUIRE(fx.backend.CompileHIR(b.Module(), 0x82008200U, "tail_indirect.xex").ok);

    PPCContext ctx{};
    ctx.r[3] = 0x222ULL;
    ctx.r[4] = 0ULL;
    ctx.r[6] = 0x82008000U;
    ctx.r[10] = 0ULL;
    REQUIRE(fx.backend.Execute(&ctx, 0x82008200U));
    CHECK(ctx.r[3] == 0x1222ULL);
    CHECK(ctx.r[10] == 0ULL);
  }

  // 3. External kCallExtern with kTail | kNoReturn in a non-final basic block.
  {
    HIRBuilder b;
    auto* poison_lbl = b.NewLabel("poison_after_tail_extern");
    auto* take_poison =
        b.CompareNe(b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt64),
                    b.LoadConstantUint64(0ULL));
    b.BranchTrue(take_poison, poison_lbl);
    b.CallExtern(0x53433333ULL, CallFlags::kTail | CallFlags::kNoReturn);

    b.MarkLabel(poison_lbl);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(10U)),
                   b.LoadConstantUint64(0xDEAD3333ULL));
    b.Return();
    b.Finalize();
    REQUIRE(fx.backend.CompileHIR(b.Module(), 0x82008300U, "tail_extern.xex").ok);

    PPCContext ctx{};
    ctx.r[4] = 0ULL;
    ctx.r[10] = 0ULL;
    REQUIRE(fx.backend.Execute(&ctx, 0x82008300U));
    CHECK(extern_hits == 1U);
    CHECK(ctx.r[3] == 0x53433333ULL);
    CHECK(ctx.r[10] == 0ULL);
  }

  CHECK(fx.backend.code_cache().AuditAllCommittedCode().IsClean());
}

// ============================================================================
// P0-11: Deterministic constinit Dispatch, Immediate Range Guards & SEH Unwind
// ============================================================================

TEST_CASE("A64Emitter P0-11: constinit dispatch table, huge immediates, and huge stack frames",
          "[cpu][a64][p0-11]") {
  // 1. Verify deterministic constinit opcode dispatch table completeness (zero SIOF).
  const auto& table = A64Emitter::OpcodeDispatchTable();
  REQUIRE(table.size() == xello::cpu::hir::opcode_count);
  for (std::size_t i = 0U; i < table.size(); ++i) {
    CHECK(table[i].emit_fn != nullptr);
  }
  CHECK(A64Emitter::OpcodeNeedsHelperSave(Opcode::kCall));
  CHECK(A64Emitter::OpcodeNeedsHelperSave(Opcode::kVecLog2));
  CHECK(!A64Emitter::OpcodeNeedsHelperSave(Opcode::kVecPack));
  CHECK(!A64Emitter::OpcodeNeedsHelperSave(Opcode::kVecUnpack));
  CHECK(!A64Emitter::OpcodeNeedsHelperSave(Opcode::kVecShiftLeft));
  CHECK(!A64Emitter::OpcodeNeedsHelperSave(Opcode::kVecShiftRight));
  CHECK(!A64Emitter::OpcodeNeedsHelperSave(Opcode::kLoad));
  CHECK(!A64Emitter::OpcodeNeedsHelperSave(Opcode::kStore));
  CHECK(!A64Emitter::OpcodeNeedsHelperSave(Opcode::kLoadClock));
  CHECK(!A64Emitter::OpcodeNeedsHelperSave(Opcode::kAdd));
  CHECK(!A64Emitter::OpcodeNeedsHelperSave(Opcode::kBranch));

  // Verify IsArm64BitmaskImm on known valid & invalid bitmask patterns.
  CHECK(A64Emitter::IsArm64BitmaskImm(0xFFULL, 32U));
  CHECK(A64Emitter::IsArm64BitmaskImm(0xFFFFULL, 32U));
  CHECK(A64Emitter::IsArm64BitmaskImm(0xFFFFFF80ULL, 32U));
  CHECK(A64Emitter::IsArm64BitmaskImm(~(1ULL << 27U), 64U));
  CHECK(A64Emitter::IsArm64BitmaskImm(0x5555555555555555ULL, 64U));
  CHECK(!A64Emitter::IsArm64BitmaskImm(0ULL, 64U));
  CHECK(!A64Emitter::IsArm64BitmaskImm(~0ULL, 64U));
  CHECK(!A64Emitter::IsArm64BitmaskImm(0x123456789ABCDEF0ULL, 64U));
  CHECK(!A64Emitter::IsArm64BitmaskImm(0x123456U, 32U));

  // 2. Direct MAP_JIT execution of EmitAddImmSafe, EmitSubImmSafe, EmitAnd/Orr/EorImmSafe,
  //    and EmitLdrOffsetSafe / EmitStrOffsetSafe with huge positive & negative immediates/offsets!
  {
    A64CodeCache cache;
    A64CodeCacheConfig cfg{};
    cfg.pool_size_bytes = 2ULL * 1024ULL * 1024ULL;
    REQUIRE(cache.Initialize(cfg));

    A64Emitter emitter(A64CpuFeatures::DetectHost(), 64U * 1024U);
    auto& cg = emitter.Asm();

    // Signature: uint64_t TestFn(uint8_t* mid_buf, uint64_t base_val)
    //   Tests +0x123456, -0x123456, INT64_MIN, non-bitmask logicals, and +/-0x20000 load/store!
    emitter.EmitBtiJc();
    cg.stp(cg.x29, cg.x30, Xbyak_aarch64::pre_ptr(cg.sp, -16));
    cg.mov(cg.x29, cg.sp);

    // ALU huge immediates (64-bit & 32-bit)
    emitter.EmitAddImmSafe(cg.x2, cg.x1, 0x123456LL);
    emitter.EmitSubImmSafe(cg.x3, cg.x2, 0x123456LL);   // restores base_val
    emitter.EmitAddImmSafe(cg.x4, cg.x3, -0x123456LL);  // negative huge add
    emitter.EmitSubImmSafe(cg.x4, cg.x4, -0x123456LL);  // negative huge sub -> restores base_val
    emitter.EmitAndImmSafe(cg.x5, cg.x4, 0x123456789ABCDEF0ULL);
    emitter.EmitOrrImmSafe(cg.x5, cg.x5, 0x0F0E0D0C0B0A0908ULL);
    emitter.EmitEorImmSafe(cg.x5, cg.x5, 0x13579BDF2468ACE0ULL);

    // Huge positive (+0x20000), huge negative (-0x20000), unaligned (+0x1003, -17) load/store!
    emitter.EmitStrOffsetSafe(cg.x5, cg.x0, 0x20000LL);
    emitter.EmitLdrOffsetSafe(cg.x6, cg.x0, 0x20000LL);
    emitter.EmitStrOffsetSafe(cg.x6, cg.x0, -0x20000LL);
    emitter.EmitLdrOffsetSafe(cg.x7, cg.x0, -0x20000LL);

    emitter.EmitAddImmSafe(cg.w8, cg.w1, 0x123456LL);
    emitter.EmitSubImmSafe(cg.w8, cg.w8, 0x123456LL);
    emitter.EmitStrOffsetSafe(cg.w8, cg.x0, 0x1003LL, 4U);
    emitter.EmitLdrOffsetSafe(cg.w9, cg.x0, 0x1003LL, 4U);
    emitter.EmitStrOffsetSafe(cg.w9, cg.x0, -17LL, 4U);
    emitter.EmitLdrOffsetSafe(cg.w10, cg.x0, -17LL, 4U);

    // Combine x7 and w10 so every single store/load & ALU step is verified!
    cg.eor(cg.x0, cg.x7, cg.x10);

    cg.ldp(cg.x29, cg.x30, Xbyak_aarch64::post_ptr(cg.sp, 16));
    cg.ret();
    cg.ready();

    const std::span<const std::uint32_t> words{
        reinterpret_cast<const std::uint32_t*>(cg.getCode()),
        cg.getSize() / sizeof(std::uint32_t),
    };
    CHECK(AuditArm64Instructions(words).IsClean());

    void* entry = cache.CommitCode(words);
    REQUIRE(entry != nullptr);

    std::vector<std::uint8_t> arena(0x50000U, 0U);
    std::uint8_t* mid = arena.data() + 0x28000U;
    using HugeImmFn = std::uint64_t (*)(std::uint8_t*, std::uint64_t);
    auto fn = reinterpret_cast<HugeImmFn>(entry);

    constexpr std::uint64_t k_input = 0xCAFEBABE11223344ULL;
    const std::uint64_t got = fn(mid, k_input);
    const std::uint64_t exp_x5 =
        ((k_input & 0x123456789ABCDEF0ULL) | 0x0F0E0D0C0B0A0908ULL) ^ 0x13579BDF2468ACE0ULL;
    const std::uint64_t exp_w10 = static_cast<std::uint32_t>(k_input);
    CHECK(got == (exp_x5 ^ exp_w10));
    cache.Shutdown();
  }

  // 3. Huge HIR function (> 4 KiB stack frame: > 260 live spilled vectors across
  // kVecPack/kVecUnpack
  //    so temp_vec_base_offset_ > 4095!) plus huge constant Add/Sub/And/Or/Xor in HIR!
  {
    A64TestFixture fx;
    HIRBuilder b;
    auto* x_in = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt64);
    auto* x_add = b.Add(x_in, b.LoadConstantUint64(0x123456ULL));
    auto* x_sub = b.Sub(x_add, b.LoadConstantUint64(0x123456ULL));
    auto* x_neg = b.Add(x_sub, b.LoadConstantUint64(static_cast<std::uint64_t>(-0x123456LL)));
    auto* x_restored = b.Sub(x_neg, b.LoadConstantUint64(static_cast<std::uint64_t>(-0x123456LL)));
    auto* x_mask = b.Xor(b.Or(b.And(x_restored, b.LoadConstantUint64(0x123456789ABCDEF0ULL)),
                              b.LoadConstantUint64(0x0F0E0D0C0B0A0908ULL)),
                         b.LoadConstantUint64(0x13579BDF2468ACE0ULL));

    // Create 280 simultaneously-live Vec128 values (> 4,480 bytes of spill slots!) so
    // temp_vec_base_offset_ strictly exceeds ARM64's 12-bit 4095 immediate limit!
    std::vector<HIRValue*> live_vecs;
    live_vecs.reserve(280U);
    auto* v_seed = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(0U)), TypeName::kVec128);
    auto* v_one = b.VecLoadConst(xello::cpu::hir::Vec128::SplatU32(1U));
    HIRValue* cur = v_seed;
    for (std::uint32_t i = 0U; i < 280U; ++i) {
      cur = b.VecAdd(cur, v_one, VecLaneType::kUint32);
      live_vecs.push_back(cur);
    }
    // Invoke helper-backed D3D pack + unpack while all 280 vectors are live (huge frame!).
    auto* biased = b.VecLoadConst(
        xello::cpu::hir::Vec128::FromU32(0x404000AAU, 0x40400055U, 0x40400033U, 0x404000FFU));
    auto* packed = b.VecPack(biased, b.LoadZero(TypeName::kVec128), PackType::kD3dColor);
    auto* unpacked = b.VecUnpack(packed, PackType::kD3dColor);

    HIRValue* acc = unpacked;
    for (HIRValue* v : live_vecs) {
      acc = b.VecXor(acc, v);
    }
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), x_mask);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(1U)), packed);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(2U)), unpacked);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(3U)), acc);
    b.Return();

    PPCContext ctx{};
    ctx.r[3] = 0xDEADBEEFCAFE1234ULL;
    ctx.v[0].u32[0] = 0x10U;
    fx.RunBuilder(b, ctx, 0x82009000U);

    const std::uint64_t expected_x =
        ((ctx.r[3] & 0x123456789ABCDEF0ULL) | 0x0F0E0D0C0B0A0908ULL) ^ 0x13579BDF2468ACE0ULL;
    CHECK(ctx.r[4] == expected_x);
    CHECK(ctx.v[1].u32[3] == 0xFFAA5533U);
    CHECK(ctx.v[2].u32[0] == 0x3F8000AAU);
    CHECK(ctx.v[2].u32[1] == 0x3F800055U);
    CHECK(ctx.v[2].u32[2] == 0x3F800033U);
    CHECK(ctx.v[2].u32[3] == 0x3F8000FFU);
    CHECK(fx.backend.code_cache().AuditAllCommittedCode().IsClean());
  }
}

TEST_CASE("A64ExceptionHandler P0-11: ComputeGuestUnwindState Darwin frame chain & guest .pdata",
          "[cpu][a64][p0-11]") {
  Memory mem;
  REQUIRE(mem.Initialize());
  A64CodeCache cache;
  A64CodeCacheConfig cfg{};
  cfg.pool_size_bytes = 2ULL * 1024ULL * 1024ULL;
  REQUIRE(cache.Initialize(cfg));
  JitSymbolTable sym_table;

  // Commit two tiny dummy NOP blocks into MAP_JIT so ContainsHostPc & JitSymbolTable resolve!
  const std::array<std::uint32_t, 4> dummy_words{0xD503201FU, 0xD503201FU, 0xD503201FU,
                                                 0xD65F03C0U};
  void* blk_a = cache.CommitCode(dummy_words);
  void* blk_b = cache.CommitCode(dummy_words);
  REQUIRE(blk_a != nullptr);
  REQUIRE(blk_b != nullptr);
  const auto pc_a = reinterpret_cast<std::uintptr_t>(blk_a);
  const auto pc_b = reinterpret_cast<std::uintptr_t>(blk_b);

  sym_table.Register(JitSymbolEntry{
      .host_pc_start = pc_a,
      .host_pc_end = pc_a + 16U,
      .guest_addr = 0x82010000U,
      .guest_size = 0x100U,
      .block_hash = 1ULL,
      .module_name = "test.xex",
  });
  sym_table.Register(JitSymbolEntry{
      .host_pc_start = pc_b,
      .host_pc_end = pc_b + 16U,
      .guest_addr = 0x82020000U,
      .guest_size = 0x200U,
      .block_hash = 2ULL,
      .module_name = "test.xex",
  });

  const std::array<GuestPdataEntry, 2> pdata{
      GuestPdataEntry{0x82010000U, 0x82010100U, 0x00000001U, 0x82090000U},
      GuestPdataEntry{0x82020000U, 0x82020200U, 0x00000002U, 0x82091000U},
  };

  // 1. Walk a synthetic 16-byte-aligned Darwin arm64 x29/x30 frame chain in host memory.
  alignas(16) std::array<std::uintptr_t, 8> host_stack{};
  // Frame 0 at &host_stack[0] -> next_fp = &host_stack[4], saved_lr = pc_b + 8 (call site pc_b + 4)
  // Frame 1 at &host_stack[4] -> next_fp = 0, saved_lr = 0 (chain terminator)
  host_stack[0] = reinterpret_cast<std::uintptr_t>(&host_stack[4]);
  host_stack[1] = pc_b + 8U;
  host_stack[4] = 0U;
  host_stack[5] = 0U;

  A64GuestUnwindRequest host_req{};
  host_req.code_cache = &cache;
  host_req.symbol_table = &sym_table;
  host_req.pdata_entries = pdata;
  host_req.start_host_pc = pc_a + 4U;
  host_req.start_host_fp = reinterpret_cast<std::uintptr_t>(&host_stack[0]);

  const A64GuestFrameUnwindResult host_res = ComputeGuestUnwindState(host_req);
  REQUIRE(host_res.valid);
  REQUIRE(host_res.frames.size() == 2U);
  CHECK(host_res.faulting_host_pc == pc_a + 4U);
  CHECK(host_res.faulting_guest_pc == 0x82010000U);
  CHECK(host_res.frames[0].in_jit_code);
  CHECK(host_res.frames[0].guest_pc == 0x82010000U);
  CHECK(host_res.frames[1].in_jit_code);
  CHECK(host_res.frames[1].guest_pc == 0x82020000U);
  CHECK(host_res.matched_pdata_begin == 0x82010000U);
  CHECK(host_res.matched_pdata_end == 0x82010100U);
  CHECK(host_res.matched_handler_addr == 0x82090000U);

  // 2. Walk a 3-frame guest PPC64 r1 backchain in guest RAM to TargetFrame + TargetIp!
  const std::uint32_t stack_region = mem.AllocateVirtual(0x4000U, 0x1000U, PageAccess::kReadWrite);
  REQUIRE(stack_region != 0U);
  const std::uint32_t sp0 = stack_region + 0x1000U;
  const std::uint32_t sp1 = stack_region + 0x1080U;
  const std::uint32_t sp2 = stack_region + 0x1100U;

  // Xbox 360 PPC ABI: [sp] = prev_sp (BE u32), [prev_sp - 8] = saved caller LR (BE u32).
  mem.Write<std::uint32_t>(sp0, sp1);
  mem.Write<std::uint32_t>(sp1 - 8U, 0x82020040U);
  mem.Write<std::uint32_t>(sp1, sp2);
  mem.Write<std::uint32_t>(sp2 - 8U, 0x82010080U);
  mem.Write<std::uint32_t>(sp2, 0U);

  PPCContext ctx{};
  ctx.r[1] = sp0;
  ctx.lr = 0x82010020U;

  A64GuestUnwindRequest guest_req{};
  guest_req.ctx = &ctx;
  guest_req.memory = &mem;
  guest_req.pdata_entries = pdata;
  guest_req.target_guest_sp = sp2;
  guest_req.target_guest_ip = 0x82010090U;

  const A64GuestFrameUnwindResult guest_res = ComputeGuestUnwindState(guest_req);
  REQUIRE(guest_res.valid);
  CHECK(guest_res.reached_target_frame);
  CHECK(guest_res.unwound_guest_sp == sp2);
  CHECK(guest_res.unwound_guest_lr == 0x82010090U);
  CHECK(guest_res.matched_pdata_begin == 0x82010000U);
  CHECK(guest_res.matched_handler_addr == 0x82090000U);
  REQUIRE(guest_res.frames.size() == 2U);
  CHECK(guest_res.frames[0].guest_sp == sp0);
  CHECK(guest_res.frames[0].guest_pc == 0x82010020U);
  CHECK(guest_res.frames[1].guest_sp == sp1);
  CHECK(guest_res.frames[1].guest_pc == 0x82020040U);
  CHECK(guest_res.frames[1].guest_func_start == 0x82020000U);

  // 3. Defensive check: corrupt/unmapped guest r1 terminates cleanly without faulting!
  ctx.r[1] = 0x00001000U;  // unmapped low virtual address
  A64GuestUnwindRequest bad_req{};
  bad_req.ctx = &ctx;
  bad_req.memory = &mem;
  bad_req.target_guest_sp = sp2;
  const A64GuestFrameUnwindResult bad_res = ComputeGuestUnwindState(bad_req);
  CHECK(!bad_res.reached_target_frame);

  cache.Shutdown();
}
