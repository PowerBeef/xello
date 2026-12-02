// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/clock.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/a64_cpu_features.h"
#include "xello/cpu/aot/aot_compiler.h"
#include "xello/cpu/aot/aot_format.h"
#include "xello/cpu/aot/aot_loader.h"
#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/cpu/ppc/ppc_frontend.h"
#include "xello/memory/memory.h"

#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace {

using namespace xello::cpu::a64;
using namespace xello::cpu::aot;
using namespace xello::cpu::hir;
using namespace xello::cpu::ppc;
using namespace xello::memory;
using HirVec128 = xello::cpu::hir::Vec128;

constexpr std::uint32_t k_code_base = 0x82000000U;
constexpr std::uint32_t k_code_size = 0x00400000U;
constexpr std::uint32_t k_ram_base = 0x70000000U;
constexpr std::uint32_t k_ram_size = 0x00080000U;

constexpr std::uint32_t GprOff(std::uint32_t idx) noexcept {
  return static_cast<std::uint32_t>(OffsetOfGpr(idx));
}
constexpr std::uint32_t FprOff(std::uint32_t idx) noexcept {
  return static_cast<std::uint32_t>(OffsetOfFpr(idx));
}
constexpr std::uint32_t VrOff(std::uint32_t idx) noexcept {
  return static_cast<std::uint32_t>(OffsetOfVr(idx));
}

// PPC mini-assembler helpers for dense switch / call / unwind parity programs.
constexpr std::uint32_t k_ppc_blr = 0x4E800020U;
constexpr std::uint32_t k_ppc_bctr = 0x4E800420U;

constexpr std::uint32_t EncD(std::uint32_t op, std::uint32_t rt, std::uint32_t ra,
                             std::int32_t imm) noexcept {
  return (op << 26U) | ((rt & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(imm) & 0xFFFFU);
}

constexpr std::uint32_t EncX(std::uint32_t op, std::uint32_t rt, std::uint32_t ra, std::uint32_t rb,
                             std::uint32_t xo, bool rc = false) noexcept {
  return (op << 26U) | ((rt & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | ((rb & 0x1FU) << 11U) |
         ((xo & 0x3FFU) << 1U) | (rc ? 1U : 0U);
}

constexpr std::uint32_t EncB(std::int32_t rel_bytes, bool lk = false) noexcept {
  return (18U << 26U) | (static_cast<std::uint32_t>(rel_bytes) & 0x03FFFFFCU) | (lk ? 1U : 0U);
}

constexpr std::uint32_t EncBc(std::uint32_t bo, std::uint32_t bi, std::int32_t rel_bytes,
                              bool lk = false) noexcept {
  return (16U << 26U) | ((bo & 0x1FU) << 21U) | ((bi & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(rel_bytes) & 0xFFFCU) | (lk ? 1U : 0U);
}

constexpr std::uint32_t EncRlwinm(std::uint32_t ra, std::uint32_t rs, std::uint32_t sh,
                                  std::uint32_t mb, std::uint32_t me) noexcept {
  return (21U << 26U) | ((rs & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | ((sh & 0x1FU) << 11U) |
         ((mb & 0x1FU) << 6U) | ((me & 0x1FU) << 1U);
}

constexpr std::uint32_t EncMtctr(std::uint32_t rs) noexcept {
  return (31U << 26U) | ((rs & 0x1FU) << 21U) | (9U << 16U) | (467U << 1U);
}

constexpr std::uint32_t EncMflr(std::uint32_t rt) noexcept {
  return (31U << 26U) | ((rt & 0x1FU) << 21U) | (8U << 16U) | (339U << 1U);
}

constexpr std::uint32_t EncMtlr(std::uint32_t rs) noexcept {
  return (31U << 26U) | ((rs & 0x1FU) << 21U) | (8U << 16U) | (467U << 1U);
}

void WriteGuestWords(Memory& mem, std::uint32_t base, std::span<const std::uint32_t> words) {
  for (std::size_t i = 0U; i < words.size(); ++i) {
    mem.Write<std::uint32_t>(base + static_cast<std::uint32_t>(i * 4U), words[i]);
  }
}

std::array<std::uint8_t, 32> MakeSha(std::uint8_t seed) {
  std::array<std::uint8_t, 32> buf{};
  for (std::size_t i = 0U; i < buf.size(); ++i) {
    buf[i] = static_cast<std::uint8_t>((seed + i * 37U) & 0xFFU);
  }
  return ComputeSha256(buf);
}

xello::cpu::ppc::Vec128 PpcVecU32(std::uint32_t a, std::uint32_t b, std::uint32_t c,
                                  std::uint32_t d) noexcept {
  xello::cpu::ppc::Vec128 v{};
  v.u32[0] = a;
  v.u32[1] = b;
  v.u32[2] = c;
  v.u32[3] = d;
  return v;
}

xello::cpu::ppc::Vec128 PpcVecF32(float a, float b, float c, float d) noexcept {
  xello::cpu::ppc::Vec128 v{};
  v.f32[0] = a;
  v.f32[1] = b;
  v.f32[2] = c;
  v.f32[3] = d;
  return v;
}

// Isolated Tier-1 or Tier-2 execution sandbox.
struct TierSandbox {
  Memory mem;
  A64Backend backend;

  explicit TierSandbox(bool install_handler = false,
                       std::optional<A64CpuFeatures> feature_overrides = std::nullopt) {
    REQUIRE(mem.Initialize());
    REQUIRE(mem.AllocateAt(k_code_base, k_code_size, PageAccess::kExecuteReadWrite));
    REQUIRE(mem.AllocateAt(k_ram_base, k_ram_size, PageAccess::kReadWrite));
    A64BackendConfig cfg{};
    cfg.code_cache_size = 16ULL * 1024ULL * 1024ULL;
    cfg.install_exception_handler = install_handler;
    cfg.feature_overrides = feature_overrides;
    REQUIRE(backend.Initialize(&mem, cfg));
  }
};

// Asserts bit-for-bit equality of ALL architectural PPCContext guest registers and flags.
void CheckContextParity(const PPCContext& t1, const PPCContext& t2) {
  for (std::uint32_t i = 0U; i < num_gprs; ++i) {
    INFO("GPR r" << i);
    CHECK(t1.r[i] == t2.r[i]);
  }
  for (std::uint32_t i = 0U; i < num_fprs; ++i) {
    INFO("FPR f" << i);
    CHECK(std::bit_cast<std::uint64_t>(t1.f[i]) == std::bit_cast<std::uint64_t>(t2.f[i]));
  }
  for (std::uint32_t i = 0U; i < num_vrs; ++i) {
    INFO("VR v" << i);
    CHECK(t1.v[i].u64[0] == t2.v[i].u64[0]);
    CHECK(t1.v[i].u64[1] == t2.v[i].u64[1]);
  }
  CHECK(t1.lr == t2.lr);
  CHECK(t1.ctr == t2.ctr);
  CHECK(t1.GetCr() == t2.GetCr());
  CHECK(t1.GetXer() == t2.GetXer());
  CHECK(t1.fpscr == t2.fpscr);
  CHECK(t1.vscr == t2.vscr);
  CHECK(t1.reserve_active == t2.reserve_active);
  CHECK(t1.reserve_addr == t2.reserve_addr);
  CHECK(t1.reserve_value == t2.reserve_value);
  CHECK(t1.reserve_size == t2.reserve_size);
}

// Compiles the same HIR builder callback through BOTH Tier-1 JIT and Tier-2 AOT (.xlaot),
// executes both on identical initial PPCContext states, and verifies bit-for-bit context parity.
struct ParityRunResult {
  PPCContext t1_ctx{};
  PPCContext t2_ctx{};
};

ParityRunResult RunHirParity(std::uint32_t guest_pc,
                             const std::function<void(HIRBuilder&)>& emit_hir,
                             const PPCContext& initial_ctx,
                             const std::function<void(Memory&)>& init_mem = nullptr,
                             const std::function<void(Memory&, Memory&)>& verify_mem = nullptr,
                             bool fastmem_mmio = false,
                             std::optional<A64CpuFeatures> feature_overrides = std::nullopt) {
  TierSandbox t1(fastmem_mmio, feature_overrides);
  TierSandbox t2(fastmem_mmio, feature_overrides);

  if (init_mem) {
    init_mem(t1.mem);
    init_mem(t2.mem);
  }

  // Compile Tier-1 JIT.
  HIRBuilder b1;
  b1.SetGuestRange(guest_pc, guest_pc + 64U);
  emit_hir(b1);
  b1.Finalize();
  const A64CompileResult r1 = t1.backend.CompileHIR(b1.Module(), guest_pc, "parity_t1");
  REQUIRE(r1.ok);

  // Compile Tier-2 AOT (.xlaot) with full Tier-2 optimizations enabled.
  HIRBuilder b2;
  b2.SetGuestRange(guest_pc, guest_pc + 64U);
  emit_hir(b2);
  b2.Finalize();
  AotCompileOptions opts{};
  opts.guest_code_base = t2.backend.code_cache().guest_code_base();
  opts.guest_code_size = t2.backend.code_cache().guest_code_size();
  opts.fastmem_mmio_enabled = fastmem_mmio;
  AotCompiler compiler(t2.backend.features(), opts);
  const AotCompileResult r2 = compiler.CompileHIR(b2.Module(), guest_pc, 64U);
  REQUIRE(r2.ok);

  AotArchive arch{};
  arch.xex_sha256 = MakeSha(0xA5U);
  arch.cpu_feature_mask = ComputeCpuFeatureMask(t2.backend.features());
  arch.functions = {r2.function};
  AotLoader loader;
  REQUIRE(loader
              .LoadArchive(arch, AotRuntimeSymbols::FromBackend(t2.backend),
                           t2.backend.code_cache(), &t2.mem.shadow_page_table(),
                           &t2.backend.symbol_table())
              .ok);

  ParityRunResult out{};
  out.t1_ctx = initial_ctx;
  out.t2_ctx = initial_ctx;

  REQUIRE(t1.backend.Execute(&out.t1_ctx, guest_pc));
  REQUIRE(t2.backend.Execute(&out.t2_ctx, guest_pc));
  CheckContextParity(out.t1_ctx, out.t2_ctx);

  if (verify_mem) {
    verify_mem(t1.mem, t2.mem);
  }
  return out;
}

}  // namespace

// ============================================================================
// 1. ALU Parity (64/32/16/8-bit, AddWithCarry/DidCarry, UBFM/BFM, CSSC, Convert)
// ============================================================================

TEST_CASE("Tier-1 vs Tier-2 Parity: ALU, Bitfields, FEAT_CSSC, and Saturating Convert",
          "[aot][a64][cpu][parity]") {
  auto run_alu_suite = [](std::optional<A64CpuFeatures> feature_overrides) {
    constexpr std::uint32_t k_fn = 0x82010000U;
    PPCContext init{};
    init.r[3] = 0x800000007FFFFFFFULL;
    init.r[4] = 0xFFFFFFFFFFFFF123ULL;
    init.r[5] = 0x0000000012345678ULL;
    init.r[6] = 0x0000000080000000ULL;
    init.r[7] = 0xFFFFFFFFFFFFFFFFULL;
    init.f[1] = 1e20;                                      // +overflow -> saturate
    init.f[2] = -1e20;                                     // -overflow -> saturate
    init.f[3] = std::numeric_limits<double>::quiet_NaN();  // NaN -> 0 + saturate
    init.f[4] = -42.75;                                    // normal negative

    const ParityRunResult res = RunHirParity(
        k_fn,
        [](HIRBuilder& b) {
          HIRValue* r3 = b.LoadContext(GprOff(3U), TypeName::kInt64);
          HIRValue* r4 = b.LoadContext(GprOff(4U), TypeName::kInt64);
          HIRValue* r5 = b.LoadContext(GprOff(5U), TypeName::kInt32);
          HIRValue* r6 = b.LoadContext(GprOff(6U), TypeName::kInt32);
          HIRValue* r7 = b.LoadContext(GprOff(7U), TypeName::kInt32);

          // 64-bit AddWithCarry + DidCarry
          HIRValue* c0 = b.AddWithCarry(r3, r4, b.LoadConstantUint8(1U));
          HIRValue* carry64 = b.ZeroExtend(b.DidCarry(c0), TypeName::kInt64);
          b.StoreContext(GprOff(10U), c0);
          b.StoreContext(GprOff(11U), carry64);

          // 32-bit AddWithCarry + DidCarry
          HIRValue* c32 = b.AddWithCarry(r5, r7, b.LoadConstantUint8(0U));
          HIRValue* carry32 = b.ZeroExtend(b.DidCarry(c32), TypeName::kInt64);
          b.StoreContext(GprOff(12U), b.ZeroExtend(c32, TypeName::kInt64));
          b.StoreContext(GprOff(13U), carry32);

          // Signed & unsigned MulHi + Div (including INT32_MIN / -1 and div-by-0 edge cases)
          HIRValue* mh_s = b.MulHi(r3, r4, false);
          HIRValue* mh_u = b.MulHi(r3, r4, true);
          HIRValue* d_min = b.Div(r6, r7, false);  // INT32_MIN / -1
          HIRValue* d_zero = b.Div(r5, b.LoadConstantUint32(0U), true);
          b.StoreContext(GprOff(14U), mh_s);
          b.StoreContext(GprOff(15U), mh_u);
          b.StoreContext(GprOff(16U), b.ZeroExtend(d_min, TypeName::kInt64));
          b.StoreContext(GprOff(17U), b.ZeroExtend(d_zero, TypeName::kInt64));

          // 8-bit and 16-bit MulHi + Div
          HIRValue* b_a = b.Truncate(r5, TypeName::kInt8);
          HIRValue* b_b = b.Truncate(r4, TypeName::kInt8);
          HIRValue* h_a = b.Truncate(r5, TypeName::kInt16);
          HIRValue* h_b = b.Truncate(r4, TypeName::kInt16);
          b.StoreContext(GprOff(18U), b.ZeroExtend(b.MulHi(b_a, b_b, false), TypeName::kInt64));
          b.StoreContext(GprOff(19U), b.ZeroExtend(b.Div(h_a, h_b, false), TypeName::kInt64));

          // UBFM / BFM bitfield extract & insert + RotateLeft
          HIRValue* ext = b.BitfieldExtract(r5, 4U, 8U, 12U);
          HIRValue* ins = b.BitfieldInsert(r6, r5, 0U, 16U, 12U);
          HIRValue* rot = b.RotateLeft(r5, b.LoadConstantUint8(13U));
          b.StoreContext(GprOff(20U), b.ZeroExtend(ext, TypeName::kInt64));
          b.StoreContext(GprOff(21U), b.ZeroExtend(ins, TypeName::kInt64));
          b.StoreContext(GprOff(22U), b.ZeroExtend(rot, TypeName::kInt64));

          // FEAT_CSSC paths: Abs, PopCount, CountLeadingZeros, Select(Compare*, a, b)
          HIRValue* smin = b.Select(b.CompareSlt(r3, r4), r3, r4);
          HIRValue* umax = b.Select(b.CompareUgt(r3, r4), r3, r4);
          HIRValue* abs_v = b.Abs(r4);
          HIRValue* pop_v = b.ZeroExtend(b.PopCount(r3), TypeName::kInt64);
          HIRValue* clz_v = b.ZeroExtend(b.CountLeadingZeros(r5), TypeName::kInt64);
          b.StoreContext(GprOff(23U), smin);
          b.StoreContext(GprOff(24U), umax);
          b.StoreContext(GprOff(25U), abs_v);
          b.StoreContext(GprOff(26U), pop_v);
          b.StoreContext(GprOff(27U), clz_v);

          // Saturating float->int Convert + DidSaturate (FEAT_FRINTTS)
          HIRValue* f1 = b.LoadContext(FprOff(1U), TypeName::kFloat64);
          HIRValue* f2 = b.LoadContext(FprOff(2U), TypeName::kFloat64);
          HIRValue* f3 = b.LoadContext(FprOff(3U), TypeName::kFloat64);
          HIRValue* f4 = b.LoadContext(FprOff(4U), TypeName::kFloat64);

          HIRValue* cvt_pos =
              b.Convert(f1, TypeName::kInt32, RoundingMode::kToZero, ConvertFlags::kSaturate);
          HIRValue* sat_pos = b.ZeroExtend(b.DidSaturate(cvt_pos), TypeName::kInt64);
          HIRValue* cvt_neg = b.Convert(f2, TypeName::kInt32, RoundingMode::kToZero,
                                        ConvertFlags::kSaturateUnsigned);
          HIRValue* sat_neg = b.ZeroExtend(b.DidSaturate(cvt_neg), TypeName::kInt64);
          HIRValue* cvt_nan =
              b.Convert(f3, TypeName::kInt32, RoundingMode::kToZero, ConvertFlags::kSaturate);
          HIRValue* cvt_ok =
              b.Convert(f4, TypeName::kInt32, RoundingMode::kToZero, ConvertFlags::kSaturate);
          HIRValue* sat_ok = b.ZeroExtend(b.DidSaturate(cvt_ok), TypeName::kInt64);

          b.StoreContext(GprOff(28U), b.ZeroExtend(cvt_pos, TypeName::kInt64));
          b.StoreContext(GprOff(29U), b.Or(sat_pos, b.Or(b.Shl(sat_neg, b.LoadConstantUint8(1U)),
                                                         b.Shl(sat_ok, b.LoadConstantUint8(2U)))));
          b.StoreContext(GprOff(30U), b.ZeroExtend(cvt_nan, TypeName::kInt64));
          b.StoreContext(GprOff(31U), b.ZeroExtend(cvt_ok, TypeName::kInt64));
          b.Return();
        },
        init, nullptr, nullptr, false, feature_overrides);

    CHECK(res.t1_ctx.r[28] == 0x7FFFFFFFULL);
    CHECK(res.t1_ctx.r[29] == 0x3ULL);  // sat_pos=1, sat_neg=1, sat_ok=0
    CHECK(res.t1_ctx.r[31] == static_cast<std::uint64_t>(static_cast<std::uint32_t>(-42)));
  };

  SECTION("Host features (FEAT_CSSC + FEAT_FRINTTS enabled)") {
    run_alu_suite(std::nullopt);
  }
  SECTION("Fallback features (FEAT_CSSC=false, FEAT_FRINTTS=false)") {
    A64CpuFeatures fallback = A64CpuFeatures::DetectHost();
    fallback.feat_cssc = false;
    fallback.feat_frintts = false;
    run_alu_suite(fallback);
  }
}

// ============================================================================
// 2. FPU Parity (f32/f64 arithmetic, FMA, FpSelect, Rounding, NaN Compares)
// ============================================================================

TEST_CASE("Tier-1 vs Tier-2 Parity: Scalar FPU, FMA, FpSelect, Rounding, and NaN Compares",
          "[aot][a64][cpu][parity]") {
  constexpr std::uint32_t k_fn = 0x82020000U;
  PPCContext init{};
  init.f[1] = 3.25;
  init.f[2] = -2.5;
  init.f[3] = 7.125;
  init.f[4] = -0.0;
  init.f[5] = +0.0;
  init.f[6] = std::numeric_limits<double>::quiet_NaN();
  init.f[7] = 16.0;

  const ParityRunResult res = RunHirParity(
      k_fn,
      [](HIRBuilder& b) {
        HIRValue* f1 = b.LoadContext(FprOff(1U), TypeName::kFloat64);
        HIRValue* f2 = b.LoadContext(FprOff(2U), TypeName::kFloat64);
        HIRValue* f3 = b.LoadContext(FprOff(3U), TypeName::kFloat64);
        HIRValue* f4 = b.LoadContext(FprOff(4U), TypeName::kFloat64);
        HIRValue* f5 = b.LoadContext(FprOff(5U), TypeName::kFloat64);
        HIRValue* f6 = b.LoadContext(FprOff(6U), TypeName::kFloat64);
        HIRValue* f7 = b.LoadContext(FprOff(7U), TypeName::kFloat64);

        b.StoreContext(FprOff(10U), b.FpAdd(f1, f2));
        b.StoreContext(FprOff(11U), b.FpSub(f1, f3));
        b.StoreContext(FprOff(12U), b.FpMulAdd(f1, f2, f3));
        b.StoreContext(FprOff(13U), b.FpMulSub(f1, f2, f3));
        b.StoreContext(FprOff(14U), b.FpDiv(f3, f2));
        b.StoreContext(FprOff(15U), b.FpSqrt(f7));
        b.StoreContext(FprOff(16U), b.FpNeg(f2));
        b.StoreContext(FprOff(17U), b.FpAbs(f2));
        b.StoreContext(FprOff(18U), b.Round(f2, RoundingMode::kToNearest));
        b.StoreContext(FprOff(19U), b.Round(f2, RoundingMode::kToZero));
        b.StoreContext(FprOff(20U), b.Round(f2, RoundingMode::kToPosInf));
        b.StoreContext(FprOff(21U), b.Round(f2, RoundingMode::kToNegInf));

        // PPC fsel semantics: >= +0.0 OR == -0.0 selects true_val; < 0 or NaN selects false_val.
        b.StoreContext(FprOff(22U), b.FpSelect(f4, f1, f3));  // -0.0 -> true_val (f1)
        b.StoreContext(FprOff(23U), b.FpSelect(f5, f1, f3));  // +0.0 -> true_val (f1)
        b.StoreContext(FprOff(24U), b.FpSelect(f2, f1, f3));  // -2.5 -> false_val (f3)
        b.StoreContext(FprOff(25U), b.FpSelect(f6, f1, f3));  // NaN  -> false_val (f3)

        // Single-precision FMA & Min/Max
        HIRValue* s1 = b.Convert(f1, TypeName::kFloat32);
        HIRValue* s2 = b.Convert(f2, TypeName::kFloat32);
        HIRValue* s3 = b.Convert(f3, TypeName::kFloat32);
        b.StoreContext(FprOff(26U), b.Convert(b.FpMulAdd(s1, s2, s3), TypeName::kFloat64));
        b.StoreContext(FprOff(27U), b.FpMin(f1, f2));
        b.StoreContext(FprOff(28U), b.FpMax(f1, f2));

        // Pack NaN / ordered compare flags into r3
        HIRValue* flags = b.LoadConstantUint64(0U);
        auto pack_bit = [&](HIRValue* bit_val, std::uint8_t shift) {
          flags = b.Or(flags,
                       b.Shl(b.ZeroExtend(bit_val, TypeName::kInt64), b.LoadConstantUint8(shift)));
        };
        pack_bit(b.FpCompareEq(f4, f5), 0U);         // -0.0 == +0.0 -> 1
        pack_bit(b.FpCompareLt(f2, f1), 1U);         // -2.5 < 3.25  -> 1
        pack_bit(b.FpCompareLe(f1, f1), 2U);         // 3.25 <= 3.25 -> 1
        pack_bit(b.FpCompareGt(f3, f1), 3U);         // 7.125 > 3.25 -> 1
        pack_bit(b.FpCompareGe(f1, f6), 4U);         // 3.25 >= NaN  -> 0
        pack_bit(b.FpCompareUnordered(f1, f6), 5U);  // unord(NaN)   -> 1
        pack_bit(b.FpIsNan(f6), 6U);                 // isnan(NaN)   -> 1
        pack_bit(b.FpIsNan(f1), 7U);                 // isnan(3.25)  -> 0
        b.StoreContext(GprOff(3U), flags);
        b.Return();
      },
      init);

  CHECK(res.t1_ctx.f[22] == 3.25);
  CHECK(res.t1_ctx.f[25] == 7.125);
  CHECK(res.t1_ctx.r[3] == 0x6FU);
}

// ============================================================================
// 3. VMX128 / NEON Parity (Swizzles, All 9 D3D Packs/Unpacks, Shifts, RPRES NJ=0/1, Log2/Exp2)
// ============================================================================

TEST_CASE("Tier-1 vs Tier-2 Parity: VMX128 Swizzles, D3D Packs/Unpacks, Shifts, RPRES, Log2/Exp2",
          "[aot][a64][cpu][parity]") {
  SECTION(
      "Swizzles, Permute, Shifts (kPerLane/kByte128/kBit128), DotProduct, VecInsert, Log2/Exp2") {
    constexpr std::uint32_t k_fn = 0x82030000U;
    PPCContext init{};
    init.v[1] = PpcVecF32(1.5F, -2.25F, 4.0F, 0.5F);
    init.v[2] = PpcVecF32(2.0F, 3.0F, 0.25F, 8.0F);
    init.v[3] = PpcVecU32(0x01020304U, 0x05060708U, 0x090A0B0CU, 0x0D0E0F10U);
    init.v[4] = PpcVecU32(0x11121314U, 0x15161718U, 0x191A1B1CU, 0x1D1E1F20U);
    init.v[5] = PpcVecU32(0x00010203U, 0x10111213U, 0x04050607U, 0x1C1D1E1FU);  // vperm ctrl
    init.v[6] = PpcVecU32(0x00000018U, 0x00000018U, 0x00000018U, 0x00000018U);  // byte shift = 3
    init.v[7] = PpcVecU32(0x00000005U, 0x00000005U, 0x00000005U, 0x00000005U);  // bit shift = 5
    init.f[1] = 99.5;

    const ParityRunResult res = RunHirParity(
        k_fn,
        [](HIRBuilder& b) {
          HIRValue* v1 = b.LoadContext(VrOff(1U), TypeName::kVec128);
          HIRValue* v2 = b.LoadContext(VrOff(2U), TypeName::kVec128);
          HIRValue* v3 = b.LoadContext(VrOff(3U), TypeName::kVec128);
          HIRValue* v4 = b.LoadContext(VrOff(4U), TypeName::kVec128);
          HIRValue* v5 = b.LoadContext(VrOff(5U), TypeName::kVec128);
          HIRValue* v6 = b.LoadContext(VrOff(6U), TypeName::kVec128);
          HIRValue* v7 = b.LoadContext(VrOff(7U), TypeName::kVec128);

          // Swizzle fast paths (0xE4 identity, 0xAA splat, 0xB1 rev64, 0x4E swap64) + general 0x93
          b.StoreContext(VrOff(10U), b.VecSwizzle(v1, 0xE4U));
          b.StoreContext(VrOff(11U), b.VecSwizzle(v1, 0xAAU));
          b.StoreContext(VrOff(12U), b.VecSwizzle(v1, 0xB1U));
          b.StoreContext(VrOff(13U), b.VecSwizzle(v1, 0x4EU));
          b.StoreContext(VrOff(14U), b.VecSwizzle(v1, 0x93U));
          b.StoreContext(VrOff(15U), b.VecPermute(v3, v4, v5));

          // Shifts: kPerLane, kByte128, kBit128 (left & right)
          b.StoreContext(VrOff(16U),
                         b.VecShiftLeft(v3, v7, VecLaneType::kUint32, VecShiftMode::kPerLane));
          b.StoreContext(VrOff(17U),
                         b.VecShiftLeft(v3, v6, VecLaneType::kUint8, VecShiftMode::kByte128));
          b.StoreContext(VrOff(18U),
                         b.VecShiftRight(v3, v6, VecLaneType::kUint8, VecShiftMode::kByte128));
          b.StoreContext(VrOff(19U),
                         b.VecShiftLeft(v3, v7, VecLaneType::kUint8, VecShiftMode::kBit128));
          b.StoreContext(VrOff(20U),
                         b.VecShiftRight(v3, v7, VecLaneType::kUint8, VecShiftMode::kBit128));

          // DotProduct3/4 + MulAdd + Floor/Ceil/Trunc/Round
          b.StoreContext(VrOff(21U), b.VecDotProduct3(v1, v2));
          b.StoreContext(VrOff(22U), b.VecDotProduct4(v1, v2));
          b.StoreContext(VrOff(23U), b.VecMulAdd(v1, v2, b.VecFloor(v1)));

          // VecInsert with float32 scalar into vector (aliasing guard check)
          HIRValue* s_ins =
              b.Convert(b.LoadContext(FprOff(1U), TypeName::kFloat64), TypeName::kFloat32);
          b.StoreContext(VrOff(24U), b.VecInsert(v1, s_ins, 2U, VecLaneType::kFloat32));

          // Relocatable C++ helper calls: VecLog2 & VecExp2 (with live v1/v2 across calls!)
          HIRValue* log_v = b.VecLog2(v2);
          HIRValue* exp_v = b.VecExp2(v1);
          b.StoreContext(VrOff(25U), log_v);
          b.StoreContext(VrOff(26U), exp_v);
          // Re-use v1 & v2 after helper calls to confirm caller-save preservation matches!
          b.StoreContext(VrOff(27U), b.VecAdd(v1, v2, VecLaneType::kFloat32));
          b.StoreContext(GprOff(3U),
                         b.ZeroExtend(b.VecCompareCr6(b.VecCompareGt(v2, v1, VecLaneType::kFloat32),
                                                      VecLaneType::kUint32),
                                      TypeName::kInt64));
          b.Return();
        },
        init);

    CHECK(res.t1_ctx.v[24].f32[2] == 99.5F);
    CHECK(res.t1_ctx.v[25].f32[0] == 1.0F);  // log2(2.0) == 1.0
    CHECK(res.t1_ctx.v[25].f32[3] == 3.0F);  // log2(8.0) == 3.0
  }

  SECTION("All 9 D3D PackType formats + Altivec integer packs/unpacks match bit-for-bit") {
    constexpr std::uint32_t k_fn = 0x82031000U;
    PPCContext init{};
    // Canonical D3D pack inputs around 3.0f bias (plus out-of-range edges) & half-float values.
    init.v[1] = PpcVecF32(3.00001526F, 3.00012207F, 3.00024414F, 3.00006104F);
    init.v[2] = PpcVecF32(0.5F, -1.25F, 65504.0F, 0.0F);
    init.v[3] = PpcVecU32(0x0080FF00U, 0x7FFF8000U, 0x12345678U, 0xFEDCBA98U);
    init.v[4] = PpcVecU32(0x00010002U, 0x00030004U, 0xFFFEFFFFU, 0x7FFF8000U);

    RunHirParity(
        k_fn,
        [](HIRBuilder& b) {
          HIRValue* v1 = b.LoadContext(VrOff(1U), TypeName::kVec128);
          HIRValue* v2 = b.LoadContext(VrOff(2U), TypeName::kVec128);
          HIRValue* v3 = b.LoadContext(VrOff(3U), TypeName::kVec128);
          HIRValue* v4 = b.LoadContext(VrOff(4U), TypeName::kVec128);
          HIRValue* zero = b.LoadZero(TypeName::kVec128);

          constexpr std::array<PackType, 9> k_d3d_types = {
              PackType::kD3dColor,    PackType::kFloat16_2,   PackType::kFloat16_4,
              PackType::kUint2101010, PackType::kSint2101010, PackType::kShort2,
              PackType::kShort4,      PackType::kUShort2,     PackType::kUShort4,
          };
          std::uint32_t out_vr = 10U;
          for (const PackType pt : k_d3d_types) {
            HIRValue* src = (pt == PackType::kFloat16_2 || pt == PackType::kFloat16_4) ? v2 : v1;
            HIRValue* packed = b.VecPack(src, zero, pt);
            HIRValue* unpacked = b.VecUnpack(packed, pt);
            b.StoreContext(VrOff(out_vr++), packed);
            b.StoreContext(VrOff(out_vr++), unpacked);
          }

          // Altivec integer pack/unpack formats
          b.StoreContext(VrOff(out_vr++), b.VecPack(v3, v4, PackType::kInt8Saturate));
          b.StoreContext(VrOff(out_vr++), b.VecPack(v3, v4, PackType::kUint8Saturate));
          b.StoreContext(VrOff(out_vr++), b.VecPack(v3, v4, PackType::kInt16Saturate));
          b.StoreContext(VrOff(out_vr++), b.VecPack(v3, v4, PackType::kUint16Saturate));
          b.StoreContext(VrOff(out_vr++), b.VecPack(v3, v4, PackType::kUint8Wrap));
          b.StoreContext(VrOff(out_vr++), b.VecPack(v3, v4, PackType::kUint16Wrap));
          b.StoreContext(VrOff(out_vr++), b.VecUnpack(v3, PackType::kSbyteHi));
          b.StoreContext(VrOff(out_vr++), b.VecUnpack(v3, PackType::kSbyteLo));
          b.StoreContext(VrOff(out_vr++), b.VecUnpack(v3, PackType::kShortHi));
          b.StoreContext(VrOff(out_vr++), b.VecUnpack(v3, PackType::kShortLo));
          b.Return();
        },
        init);
  }

  SECTION("FEAT_RPRES VecRecip & VecRsqrt parity in BOTH VSCR.NJ=1 and VSCR.NJ=0 (Java mode)") {
    constexpr std::uint32_t k_fn = 0x82032000U;
    for (const std::uint32_t vscr_val : {0x00010000U, 0x00000000U}) {  // NJ=1, NJ=0
      PPCContext init{};
      init.vscr = vscr_val;
      // Include normal, power-of-two, and a subnormal (1.0e-38F < FLT_MIN=1.175e-38F) whose
      // reciprocal (1.0e+38F < FLT_MAX=3.403e+38F) is finite in NJ=0 but +Inf in NJ=1 (FZ=1).
      init.v[1] = PpcVecF32(4.0F, 3.0F, 9.0F, 1.0e-38F);
      init.v[2] = PpcVecF32(16.0F, 2.5F, 0.25F, 100.0F);

      const ParityRunResult res = RunHirParity(
          k_fn,
          [](HIRBuilder& b) {
            HIRValue* v1 = b.LoadContext(VrOff(1U), TypeName::kVec128);
            HIRValue* v2 = b.LoadContext(VrOff(2U), TypeName::kVec128);
            b.StoreContext(VrOff(10U), b.VecRecip(v1));
            b.StoreContext(VrOff(11U), b.VecRsqrt(v2));
            b.Return();
          },
          init);

      // In NJ=1 (FZ=1), subnormal 1e-40 flushes to +0 -> 1/+0 = +Inf; in NJ=0, it stays finite!
      if (vscr_val != 0U) {
        CHECK(std::isinf(res.t1_ctx.v[10].f32[3]));
      } else {
        CHECK(std::isfinite(res.t1_ctx.v[10].f32[3]));
      }
      CHECK(std::fabs(res.t1_ctx.v[11].f32[0] - 0.25F) < 1e-3F);
    }
  }
}

// ============================================================================
// 4. Memory, 0xE0000000 Mirror, Dirty-Pages, Fastmem/Fallback MMIO, dcbz128, LL/SC, LSE
// ============================================================================

TEST_CASE(
    "Tier-1 vs Tier-2 Parity: Memory, 0xE0000000, MMIO (Fastmem & Inline), dcbz128, LL/SC, LSE",
    "[aot][a64][cpu][parity]") {
  SECTION("BE/LE Memory + 0xE0000000 +0x1000 Mirror + Dirty-Page Marks + dcbz128") {
    constexpr std::uint32_t k_fn = 0x82040000U;
    constexpr std::uint32_t k_ram_addr = 0x70010000U;
    constexpr std::uint32_t k_dcbz_addr = 0x70012040U;    // Unaligned inside 128 B line 0x70012000
    constexpr std::uint32_t k_mirror_addr = 0xE0014000U;  // Maps to phys 0x00015000 (+0x1000!)

    PPCContext init{};
    init.r[3] = k_ram_addr;
    init.r[4] = k_dcbz_addr;
    init.r[5] = k_mirror_addr;
    init.r[6] = 0x1122334455667788ULL;
    init.v[1] = PpcVecU32(0xAABBCCDDU, 0x11223344U, 0x55667788U, 0x99AABBCCU);

    RunHirParity(
        k_fn,
        [](HIRBuilder& b) {
          HIRValue* p_ram = b.LoadContext(GprOff(3U), TypeName::kInt32);
          HIRValue* p_dcbz = b.LoadContext(GprOff(4U), TypeName::kInt32);
          HIRValue* p_mir = b.LoadContext(GprOff(5U), TypeName::kInt32);
          HIRValue* val64 = b.LoadContext(GprOff(6U), TypeName::kInt64);
          HIRValue* vec = b.LoadContext(VrOff(1U), TypeName::kVec128);

          b.Store(p_ram, val64, MemFlags::kBigEndian);
          b.Store(b.Add(p_ram, b.LoadConstantUint32(16U)), vec, MemFlags::kBigEndian);
          b.Store(p_mir, b.Truncate(val64, TypeName::kInt32), MemFlags::kBigEndian);
          b.MemsetZero128(p_dcbz, MemFlags::kNone);

          b.StoreContext(GprOff(10U), b.Load(p_ram, TypeName::kInt64, MemFlags::kBigEndian));
          b.StoreContext(GprOff(11U),
                         b.ZeroExtend(b.Load(p_mir, TypeName::kInt32, MemFlags::kBigEndian),
                                      TypeName::kInt64));
          b.StoreContext(VrOff(10U), b.Load(b.Add(p_ram, b.LoadConstantUint32(16U)),
                                            TypeName::kVec128, MemFlags::kBigEndian));
          b.Return();
        },
        init,
        [](Memory& m) {
          // Pre-fill 128 B line at 0x70012000 with 0xCC so dcbz128 zeroing is observable.
          for (std::uint32_t off = 0U; off < 128U; off += 4U) {
            m.Write<std::uint32_t>(0x70012000U + off, 0xCCCCCCCCU);
          }
          m.dirty_tracker().ResetAllClean();
        },
        [](Memory& m1, Memory& m2) {
          // Verify RAM contents and dirty-page marks match identically.
          CHECK(m1.Read<std::uint64_t>(k_ram_addr) == m2.Read<std::uint64_t>(k_ram_addr));
          CHECK(m1.Read<std::uint32_t>(k_mirror_addr) == m2.Read<std::uint32_t>(k_mirror_addr));
          CHECK(m1.Read<std::uint32_t>(k_mirror_addr) == 0x55667788U);
          for (std::uint32_t off = 0U; off < 128U; off += 4U) {
            CHECK(m1.Read<std::uint32_t>(0x70012000U + off) == 0U);
            CHECK(m2.Read<std::uint32_t>(0x70012000U + off) == 0U);
          }
          CHECK(m1.dirty_tracker().IsPageDirty(0x00015000U >> 12U));
          CHECK(m2.dirty_tracker().IsPageDirty(0x00015000U >> 12U));
        });
  }

  SECTION("0x7F MMIO Read/Write parity in BOTH fastmem-enabled and inline-fallback modes") {
    constexpr std::uint32_t k_fn = 0x82041000U;
    constexpr std::uint32_t k_mmio_base = 0x7FC86000U;

    for (const bool fastmem : {false, true}) {
      INFO("fastmem_mmio=" << fastmem);
      std::vector<std::uint32_t> t1_writes;
      std::vector<std::uint32_t> t2_writes;
      std::uint32_t reg_init = 0xCAFE1234U;
      int env_idx = 0;

      PPCContext init{};
      init.r[3] = k_mmio_base;

      const ParityRunResult res = RunHirParity(
          k_fn,
          [](HIRBuilder& b) {
            HIRValue* ea = b.LoadContext(GprOff(3U), TypeName::kInt32);
            HIRValue* rd = b.Load(ea, TypeName::kInt32, MemFlags::kBigEndian);
            HIRValue* next = b.Xor(rd, b.LoadConstantUint32(0x00FF00FFU));
            b.Store(b.Add(ea, b.LoadConstantUint32(4U)), next, MemFlags::kBigEndian);
            b.StoreContext(GprOff(4U), b.ZeroExtend(rd, TypeName::kInt64));
            b.StoreContext(GprOff(5U), b.ZeroExtend(next, TypeName::kInt64));
            b.Return();
          },
          init,
          [&](Memory& m) {
            auto* log_ptr = (env_idx++ == 0) ? &t1_writes : &t2_writes;
            REQUIRE(m.mmio_registry().RegisterRange(
                k_mmio_base, 0x1000U,
                [reg_init](std::uint32_t /*addr*/) -> std::uint32_t { return reg_init; },
                [log_ptr](std::uint32_t /*addr*/, std::uint32_t val) { log_ptr->push_back(val); }));
          },
          nullptr, fastmem);

      CHECK(res.t1_ctx.r[4] == 0xCAFE1234ULL);
      CHECK(res.t1_ctx.r[5] == (0xCAFE1234ULL ^ 0x00FF00FFULL));
      CHECK(t1_writes == t2_writes);
      REQUIRE(t1_writes.size() == 1U);
      CHECK(t1_writes[0] == (0xCAFE1234U ^ 0x00FF00FFU));
    }
  }

  SECTION("128 B LL/SC (hit & invalidated miss) and BE FEAT_LSE Atomics (32-bit & 64-bit)") {
    constexpr std::uint32_t k_fn = 0x82042000U;
    constexpr std::uint32_t k_llsc_addr = 0x70020000U;
    constexpr std::uint32_t k_lse32_addr = 0xE0020100U;  // +0x1000 mirror!
    constexpr std::uint32_t k_lse64_addr = 0x70020200U;

    PPCContext init{};
    init.r[3] = k_llsc_addr;
    init.r[4] = k_lse32_addr;
    init.r[5] = k_lse64_addr;

    const ParityRunResult res = RunHirParity(
        k_fn,
        [](HIRBuilder& b) {
          HIRValue* p_llsc = b.LoadContext(GprOff(3U), TypeName::kInt32);
          HIRValue* p_lse32 = b.LoadContext(GprOff(4U), TypeName::kInt32);
          HIRValue* p_lse64 = b.LoadContext(GprOff(5U), TypeName::kInt32);

          // 1. 32-bit LL/SC success
          HIRValue* ld1 = b.LoadAcquireReserve(p_llsc, TypeName::kInt32, MemFlags::kBigEndian);
          HIRValue* ok1 = b.StoreReleaseConditional(p_llsc, b.Add(ld1, b.LoadConstantUint32(7U)),
                                                    MemFlags::kBigEndian);
          // 2. Second SC without matching LL -> MUST fail (return 0)
          HIRValue* ok2 = b.StoreReleaseConditional(p_llsc, b.LoadConstantUint32(0xDEADU),
                                                    MemFlags::kBigEndian);
          b.StoreContext(GprOff(10U), b.ZeroExtend(ld1, TypeName::kInt64));
          b.StoreContext(GprOff(11U), b.ZeroExtend(ok1, TypeName::kInt64));
          b.StoreContext(GprOff(12U), b.ZeroExtend(ok2, TypeName::kInt64));

          // 3. 32-bit BE FEAT_LSE suite on 0xE0000000 mirror
          HIRValue* cas_hit =
              b.AtomicCompareExchange(p_lse32, b.LoadConstantUint32(100U),
                                      b.LoadConstantUint32(250U), MemFlags::kBigEndian);
          HIRValue* cas_miss = b.AtomicCompareExchange(
              p_lse32, b.LoadConstantUint32(999U), b.LoadConstantUint32(1U), MemFlags::kBigEndian);
          HIRValue* add_old = b.AtomicAdd(p_lse32, b.LoadConstantUint32(50U), MemFlags::kBigEndian);
          HIRValue* or_old =
              b.AtomicOr(p_lse32, b.LoadConstantUint32(0x0F00U), MemFlags::kBigEndian);
          HIRValue* and_old =
              b.AtomicAnd(p_lse32, b.LoadConstantUint32(0x0FFFU), MemFlags::kBigEndian);
          HIRValue* xor_old =
              b.AtomicXor(p_lse32, b.LoadConstantUint32(0x00FFU), MemFlags::kBigEndian);
          HIRValue* xchg_old =
              b.AtomicExchange(p_lse32, b.LoadConstantUint32(0x13572468U), MemFlags::kBigEndian);

          b.StoreContext(GprOff(13U), b.ZeroExtend(cas_hit, TypeName::kInt64));
          b.StoreContext(GprOff(14U), b.ZeroExtend(cas_miss, TypeName::kInt64));
          b.StoreContext(GprOff(15U), b.ZeroExtend(add_old, TypeName::kInt64));
          b.StoreContext(GprOff(16U), b.ZeroExtend(or_old, TypeName::kInt64));
          b.StoreContext(GprOff(17U), b.ZeroExtend(and_old, TypeName::kInt64));
          b.StoreContext(GprOff(18U), b.ZeroExtend(xor_old, TypeName::kInt64));
          b.StoreContext(GprOff(19U), b.ZeroExtend(xchg_old, TypeName::kInt64));

          // 4. 64-bit BE FEAT_LSE CAS + Add + Exchange
          HIRValue* cas64 = b.AtomicCompareExchange(
              p_lse64, b.LoadConstantUint64(0x0102030405060708ULL),
              b.LoadConstantUint64(0x1020304050607080ULL), MemFlags::kBigEndian);
          HIRValue* add64 = b.AtomicAdd(p_lse64, b.LoadConstantUint64(0x0000000000000010ULL),
                                        MemFlags::kBigEndian);
          b.StoreContext(GprOff(20U), cas64);
          b.StoreContext(GprOff(21U), add64);
          b.Fence(FenceKind::kFull);
          b.Return();
        },
        init,
        [](Memory& m) {
          m.Write<std::uint32_t>(k_llsc_addr, 40U);
          m.Write<std::uint32_t>(k_lse32_addr, 100U);
          m.Write<std::uint64_t>(k_lse64_addr, 0x0102030405060708ULL);
        },
        [](Memory& m1, Memory& m2) {
          CHECK(m1.Read<std::uint32_t>(k_llsc_addr) == 47U);
          CHECK(m2.Read<std::uint32_t>(k_llsc_addr) == 47U);
          CHECK(m1.Read<std::uint32_t>(k_lse32_addr) == 0x13572468U);
          CHECK(m2.Read<std::uint32_t>(k_lse32_addr) == 0x13572468U);
          CHECK(m1.Read<std::uint64_t>(k_lse64_addr) == 0x1020304050607090ULL);
          CHECK(m2.Read<std::uint64_t>(k_lse64_addr) == 0x1020304050607090ULL);
        });

    CHECK(res.t1_ctx.r[11] == 1ULL);
    CHECK(res.t1_ctx.r[12] == 0ULL);
    CHECK(res.t1_ctx.r[13] == 100ULL);
    CHECK(res.t1_ctx.r[14] == 250ULL);
  }
}

// ============================================================================
// 5. Control Flow Parity (Switch Jump Table, TBZ/TBNZ, Cross-Call Promotion, mftb, Local Unwind)
// ============================================================================

TEST_CASE("Tier-1 vs Tier-2 Parity: Switch Jump Tables, TBZ/TBNZ, Direct/Tail Calls, mftb & Unwind",
          "[aot][a64][cpu][parity]") {
  SECTION("Dense 8-case PPC switch (Tier-2 O(1) jump table vs Tier-1 branches)") {
    constexpr std::uint32_t k_sw = 0x82050000U;
    constexpr std::uint32_t k_tbl = 0x82050200U;
    // PPC dense switch: cmplwi r3, 7; bgt default; rlwinm r4,r3,2,0,29; lis/ori r5, tbl;
    // lwzx r4, r5, r4; mtctr r4; bctr; followed by 8 case blocks + default block.
    constexpr std::uint32_t k_default_pc = k_sw + 32U;
    std::vector<std::uint32_t> code;
    code.push_back(EncD(10U, 0U, 3U, 7));  // +0: cmplwi cr0, r3, 7
    code.push_back(EncBc(12U, 1U, static_cast<std::int32_t>(k_default_pc - (k_sw + 4U))));  // bgt
    code.push_back(EncRlwinm(4U, 3U, 2U, 0U, 29U));  // +8: slwi r4, r3, 2
    code.push_back(EncD(15U, 5U, 0U, static_cast<std::int32_t>(k_tbl >> 16U)));     // +12: lis r5
    code.push_back(EncD(24U, 5U, 5U, static_cast<std::int32_t>(k_tbl & 0xFFFFU)));  // +16: ori r5
    code.push_back(EncX(31U, 4U, 5U, 4U, 23U));  // +20: lwzx r4, r5, r4
    code.push_back(EncMtctr(4U));                // +24: mtctr r4
    code.push_back(k_ppc_bctr);                  // +28: bctr
    // +32: default case
    code.push_back(EncD(14U, 3U, 0U, -1));  // li r3, -1
    code.push_back(k_ppc_blr);
    // +40..+100: 8 cases (each 2 insns: li r3, 100 + i*17; blr)
    std::array<std::uint32_t, 8> case_pcs{};
    for (std::uint32_t i = 0U; i < 8U; ++i) {
      case_pcs[i] = k_sw + static_cast<std::uint32_t>(code.size() * 4U);
      code.push_back(EncD(14U, 3U, 0U, static_cast<std::int32_t>(100U + i * 17U)));
      code.push_back(k_ppc_blr);
    }
    const std::uint32_t fn_end = k_sw + static_cast<std::uint32_t>(code.size() * 4U);

    TierSandbox t1;
    TierSandbox t2;
    WriteGuestWords(t1.mem, k_sw, code);
    WriteGuestWords(t2.mem, k_sw, code);
    WriteGuestWords(t1.mem, k_tbl, case_pcs);
    WriteGuestWords(t2.mem, k_tbl, case_pcs);

    // Compile Tier-1 via PPCFrontend
    PpcFrontend frontend;
    HIRBuilder b1;
    const auto tr1 = frontend.TranslateFunction(t1.mem, k_sw, fn_end, b1);
    REQUIRE(tr1.ok);
    REQUIRE(t1.backend.CompileHIR(b1.Module(), k_sw, "sw_t1").ok);

    // Compile Tier-2 via AotCompiler (triggers O(1) PC-relative jump table!)
    AotCompileOptions opts{};
    opts.guest_code_base = t2.backend.code_cache().guest_code_base();
    opts.guest_code_size = t2.backend.code_cache().guest_code_size();
    AotCompiler compiler(t2.backend.features(), opts);
    const AotCompileResult r2 = compiler.CompileGuestFunction(t2.mem, k_sw, fn_end);
    REQUIRE(r2.ok);
    CHECK(r2.optimize_stats.jump_tables_emitted >= 1U);

    AotArchive arch{};
    arch.xex_sha256 = MakeSha(0x61U);
    arch.cpu_feature_mask = ComputeCpuFeatureMask(t2.backend.features());
    arch.functions = {r2.function};
    AotLoader loader;
    REQUIRE(
        loader
            .LoadArchive(arch, AotRuntimeSymbols::FromBackend(t2.backend), t2.backend.code_cache())
            .ok);

    for (const std::uint64_t selector :
         {0ULL, 1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 6ULL, 7ULL, 8ULL, 0xFFFFFFFFULL}) {
      PPCContext c1{};
      PPCContext c2{};
      c1.r[3] = selector;
      c2.r[3] = selector;
      REQUIRE(t1.backend.Execute(&c1, k_sw));
      REQUIRE(t2.backend.Execute(&c2, k_sw));
      CheckContextParity(c1, c2);
    }
  }

  SECTION("Direct call, tail call, cross-call promotion, and dynamic mtlr; blr local unwind") {
    constexpr std::uint32_t k_callee = 0x82051000U;
    constexpr std::uint32_t k_tail = 0x82051040U;
    constexpr std::uint32_t k_caller = 0x82051080U;

    // k_callee: r3 = r3 + r4; blr  (pure leaf, touches only r3)
    const std::vector<std::uint32_t> callee_code = {
        EncX(31U, 3U, 3U, 4U, 266U),  // add r3, r3, r4
        k_ppc_blr,
    };
    // k_tail: addi r3, r3, 5; b k_callee (tail call!)
    const std::vector<std::uint32_t> tail_code = {
        EncD(14U, 3U, 3U, 5),
        EncB(static_cast<std::int32_t>(k_callee - (k_tail + 4U)), false),
    };
    // k_caller: saves LR in r21, loops calling k_tail while incrementing promoted r20, then returns
    // via mtlr r21; blr!
    const std::vector<std::uint32_t> caller_code = {
        EncMflr(21U),                                                     // +0: mflr r21
        EncD(14U, 20U, 20U, 10),                                          // +4: addi r20,r20,10
        EncB(static_cast<std::int32_t>(k_tail - (k_caller + 8U)), true),  // +8: bl k_tail
        EncD(14U, 20U, 20U, 20),                                          // +12: addi r20,r20,20
        EncX(31U, 3U, 3U, 20U, 266U),                                     // +16: add r3, r3, r20
        EncMtlr(21U),                                                     // +20: mtlr r21
        k_ppc_blr,                                                        // +24: blr
    };

    TierSandbox t1;
    TierSandbox t2;
    WriteGuestWords(t1.mem, k_callee, callee_code);
    WriteGuestWords(t1.mem, k_tail, tail_code);
    WriteGuestWords(t1.mem, k_caller, caller_code);
    WriteGuestWords(t2.mem, k_callee, callee_code);
    WriteGuestWords(t2.mem, k_tail, tail_code);
    WriteGuestWords(t2.mem, k_caller, caller_code);

    PpcFrontend frontend;
    auto compile_t1 = [&](std::uint32_t start, std::size_t words) {
      HIRBuilder b;
      const auto tr = frontend.TranslateFunction(t1.mem, start,
                                                 start + static_cast<std::uint32_t>(words * 4U), b);
      REQUIRE(tr.ok);
      REQUIRE(t1.backend.CompileHIR(b.Module(), start, "fn_t1").ok);
    };
    compile_t1(k_callee, callee_code.size());
    compile_t1(k_tail, tail_code.size());
    compile_t1(k_caller, caller_code.size());

    AotCompileOptions opts{};
    opts.guest_code_base = t2.backend.code_cache().guest_code_base();
    opts.guest_code_size = t2.backend.code_cache().guest_code_size();
    AotCompiler compiler(t2.backend.features(), opts);
    const std::array<AotBatchFunctionInput, 3> batch_inputs = {{
        {.start_addr = k_callee,
         .end_addr = k_callee + static_cast<std::uint32_t>(callee_code.size() * 4U),
         .indirect_sites = {}},
        {.start_addr = k_tail,
         .end_addr = k_tail + static_cast<std::uint32_t>(tail_code.size() * 4U),
         .indirect_sites = {}},
        {.start_addr = k_caller,
         .end_addr = k_caller + static_cast<std::uint32_t>(caller_code.size() * 4U),
         .indirect_sites = {}},
    }};
    const AotBatchCompileResult batch = compiler.CompileGuestFunctionBatch(t2.mem, batch_inputs);
    REQUIRE(batch.results.size() == 3U);
    std::vector<AotCompiledFunction> funcs;
    for (const auto& r : batch.results) {
      REQUIRE(r.ok);
      funcs.push_back(r.function);
    }
    AotArchive arch{};
    arch.xex_sha256 = MakeSha(0x62U);
    arch.cpu_feature_mask = ComputeCpuFeatureMask(t2.backend.features());
    arch.functions = std::move(funcs);
    AotLoader loader;
    REQUIRE(
        loader
            .LoadArchive(arch, AotRuntimeSymbols::FromBackend(t2.backend), t2.backend.code_cache())
            .ok);

    PPCContext c1{};
    PPCContext c2{};
    c1.r[3] = 100ULL;
    c1.r[4] = 25ULL;
    c1.r[20] = 50ULL;
    c2 = c1;
    REQUIRE(t1.backend.Execute(&c1, k_caller));
    REQUIRE(t2.backend.Execute(&c2, k_caller));
    CheckContextParity(c1, c2);
    // (100 + 5 + 25) + (50 + 10 + 20) = 130 + 80 = 210
    CHECK(c1.r[3] == 210ULL);
    CHECK(c1.r[20] == 80ULL);
  }

  SECTION("TBZ/TBNZ bit-branch fusion & LoadClock (mftb) paused/running parity") {
    struct ClockGuard {
      ~ClockGuard() {
        xello::base::SetGuestClockPaused(false);
        xello::base::SetGuestClockScale(1.0);
      }
    } guard;

    constexpr std::uint32_t k_tbz = 0x82052000U;
    PPCContext init{};
    init.r[3] = 0x8000000100008001ULL;  // bits 0, 15, 32, 63 set; bits 1, 31 clear

    const ParityRunResult res = RunHirParity(
        k_tbz,
        [](HIRBuilder& b) {
          HIRValue* v = b.LoadContext(GprOff(3U), TypeName::kInt64);
          b.StoreContext(GprOff(10U), b.LoadConstantUint64(0U));
          for (const std::uint8_t bit : {std::uint8_t{0}, std::uint8_t{1}, std::uint8_t{15},
                                         std::uint8_t{31}, std::uint8_t{32}, std::uint8_t{63}}) {
            HIRLabel* l_skip = b.NewLabel("skip");
            HIRValue* eb = b.ExtractBit(v, b.LoadConstantUint8(bit));
            b.BranchFalse(eb, l_skip);
            HIRValue* cur = b.LoadContext(GprOff(10U), TypeName::kInt64);
            b.StoreContext(GprOff(10U),
                           b.Or(cur, b.Shl(b.LoadConstantUint64(1ULL), b.LoadConstantUint8(bit))));
            b.MarkLabel(l_skip);
          }
          b.Return();
        },
        init);
    CHECK(res.t1_ctx.r[10] == 0x8000000100008001ULL);

    // LoadClock paused parity (both tiers MUST freeze on identical tick!)
    xello::base::SetGuestClockPaused(true);
    constexpr std::uint32_t k_clk = 0x82052100U;
    PPCContext clk_init{};
    const ParityRunResult clk_res = RunHirParity(
        k_clk,
        [](HIRBuilder& b) {
          HIRValue* t0 = b.LoadClock();
          HIRValue* t1 = b.LoadClock();
          b.StoreContext(GprOff(3U), t0);
          b.StoreContext(GprOff(4U), t1);
          b.Return();
        },
        clk_init);
    CHECK(clk_res.t1_ctx.r[3] == clk_res.t1_ctx.r[4]);
    CHECK(clk_res.t1_ctx.r[3] == clk_res.t2_ctx.r[3]);
  }
}

// ============================================================================
// 6. Regression: ScopedTempVec / ScopedTempVecPair Stack-Slot Aliasing under
//    Full 32-NEON-Register Pressure (XDK XMemCpy / kVecPermute / Diablo III)
// ============================================================================

TEST_CASE("Regression: ScopedTempVecPair under 32-NEON-register pressure (kVecPermute / XMemCpy)",
          "[aot][a64][cpu][parity][regression]") {
  auto ref_vperm = [](const xello::cpu::ppc::Vec128& v1, const xello::cpu::ppc::Vec128& v2,
                      const xello::cpu::ppc::Vec128& ctrl) noexcept {
    xello::cpu::ppc::Vec128 out{};
    for (std::size_t i = 0U; i < 16U; ++i) {
      const std::uint8_t idx = ctrl.u8[i] & 0x1FU;
      out.u8[i] = (idx < 16U) ? v1.u8[idx] : v2.u8[idx - 16U];
    }
    return out;
  };

  SECTION("All 32 NEON registers live across non-adjacent kVecPermute on Tier-1 & Tier-2") {
    constexpr std::uint32_t k_fn = 0x82060000U;
    PPCContext init{};
    for (std::uint32_t i = 0U; i < 32U; ++i) {
      const std::uint32_t tag = 0xA0000000U | (i << 16U);
      init.v[i] = PpcVecU32(tag | 0x0011U, tag | 0x2233U, tag | 0x4455U, tag | 0x6677U);
    }
    // Control vector mixing bytes from both v1 [0..15] and v2 [16..31].
    init.v[70] = PpcVecU32(0x13021100U, 0x17061504U, 0x1B0A1908U, 0x1F0E1D0CU);

    const ParityRunResult res = RunHirParity(
        k_fn,
        [](HIRBuilder& b) {
          // Keep ALL 32 vectors live across multiple non-adjacent kVecPermute instructions so
          // used_vec_mask_ == 0xFFFFFFFFU and every ScopedTempVec + ScopedTempVecPair spills!
          std::array<HIRValue*, 32> live{};
          for (std::uint32_t i = 0U; i < 32U; ++i) {
            live[i] = b.LoadContext(VrOff(i), TypeName::kVec128);
          }
          HIRValue* ctrl = b.LoadContext(VrOff(70U), TypeName::kVec128);

          HIRValue* p0 = b.VecPermute(live[0], live[15], ctrl);
          HIRValue* p1 = b.VecPermute(live[7], live[23], ctrl);
          HIRValue* p2 = b.VecPermute(live[2], live[31], ctrl);
          HIRValue* p3 = b.VecPermute(live[16], live[3], ctrl);

          // Store ALL 32 original live SSA values AFTER all kVecPermutes!
          for (std::uint32_t i = 0U; i < 32U; ++i) {
            b.StoreContext(VrOff(32U + i), live[i]);
          }
          b.StoreContext(VrOff(64U), p0);
          b.StoreContext(VrOff(65U), p1);
          b.StoreContext(VrOff(66U), p2);
          b.StoreContext(VrOff(67U), p3);
          b.Return();
        },
        init);

    // Every single one of the 32 live vectors MUST survive untouched on BOTH tiers!
    for (std::uint32_t i = 0U; i < 32U; ++i) {
      INFO("Live vector v" << i);
      CHECK(res.t1_ctx.v[32U + i].u64[0] == init.v[i].u64[0]);
      CHECK(res.t1_ctx.v[32U + i].u64[1] == init.v[i].u64[1]);
      CHECK(res.t2_ctx.v[32U + i].u64[0] == init.v[i].u64[0]);
      CHECK(res.t2_ctx.v[32U + i].u64[1] == init.v[i].u64[1]);
    }

    const std::array<xello::cpu::ppc::Vec128, 4> expected_perms = {
        ref_vperm(init.v[0], init.v[15], init.v[70]),
        ref_vperm(init.v[7], init.v[23], init.v[70]),
        ref_vperm(init.v[2], init.v[31], init.v[70]),
        ref_vperm(init.v[16], init.v[3], init.v[70]),
    };
    for (std::uint32_t k = 0U; k < 4U; ++k) {
      INFO("Permute result " << k);
      CHECK(res.t1_ctx.v[64U + k].u64[0] == expected_perms[k].u64[0]);
      CHECK(res.t1_ctx.v[64U + k].u64[1] == expected_perms[k].u64[1]);
    }
  }

  SECTION("Unrolled 2 KiB PPC XMemCpy (lvsl/lvx/vperm/stvx with 32 live VRs) has 0 corrupt bytes") {
    constexpr std::uint32_t k_fn = 0x82061000U;
    constexpr std::uint32_t k_src_base = 0x70030000U;
    constexpr std::uint32_t k_dst_base = 0x70032000U;
    constexpr std::uint32_t k_copy_bytes = 2048U;
    constexpr std::uint32_t k_src_unaligned = k_src_base + 4U;  // 4-byte unaligned source

    auto enc_vperm = [](std::uint32_t vd, std::uint32_t va, std::uint32_t vb,
                        std::uint32_t vc) noexcept -> std::uint32_t {
      return (4U << 26U) | ((vd & 31U) << 21U) | ((va & 31U) << 16U) | ((vb & 31U) << 11U) |
             ((vc & 31U) << 6U) | 43U;
    };

    // Unrolled 512 B/iter (32 chunks x 16 B) x 4 iterations = 2,048 B:
    // Loads v0..v30 + v31(perm_ctrl) so ALL 32 VRs are simultaneously live across vperm!
    // r3 = src (unaligned +4), r4 = dst (16-byte aligned), r5 = loop counter (4).
    std::vector<std::uint32_t> code;
    code.push_back(EncX(31U, 31U, 0U, 3U, 6U));  // lvsl v31, 0, r3
    const std::size_t loop_idx = code.size();
    // Pre-load 31 consecutive 16 B chunks into v0..v30 (keeping all 31 + v31 live simultaneously!).
    for (std::uint32_t i = 0U; i < 31U; ++i) {
      code.push_back(EncD(14U, 6U, 0U, static_cast<std::int32_t>(i * 16U)));  // li r6, i*16
      code.push_back(EncX(31U, i, 3U, 6U, 103U));                             // lvx v[i], r3, r6
    }
    // Load trailing chunk into r6=31*16 and permute every adjacent pair (v[i], v[i+1]) into dst!
    // First permute v0..v29 -> store to dst + i*16 (leaving all remaining v[i+1..30] live!).
    for (std::uint32_t i = 0U; i < 30U; ++i) {
      code.push_back(enc_vperm(i, i, i + 1U, 31U));  // vperm v[i], v[i], v[i+1], v31
      code.push_back(EncD(14U, 6U, 0U, static_cast<std::int32_t>(i * 16U)));  // li r6, i*16
      code.push_back(EncX(31U, i, 4U, 6U, 231U));                             // stvx v[i], r4, r6
    }
    // Load chunks 31 and 32 into v0 and v1 to finish bytes [480..511].
    code.push_back(EncD(14U, 6U, 0U, 31 * 16));
    code.push_back(EncX(31U, 0U, 3U, 6U, 103U));   // lvx v0, r3, 496
    code.push_back(enc_vperm(30U, 30U, 0U, 31U));  // vperm v30, v30, v0, v31
    code.push_back(EncD(14U, 6U, 0U, 30 * 16));
    code.push_back(EncX(31U, 30U, 4U, 6U, 231U));  // stvx v30, r4, 480
    code.push_back(EncD(14U, 6U, 0U, 32 * 16));
    code.push_back(EncX(31U, 1U, 3U, 6U, 103U));  // lvx v1, r3, 512
    code.push_back(enc_vperm(0U, 0U, 1U, 31U));   // vperm v0, v0, v1, v31
    code.push_back(EncD(14U, 6U, 0U, 31 * 16));
    code.push_back(EncX(31U, 0U, 4U, 6U, 231U));  // stvx v0, r4, 496

    // Advance src += 512, dst += 512, r5 -= 1, loop while r5 != 0.
    code.push_back(EncD(14U, 3U, 3U, 512));
    code.push_back(EncD(14U, 4U, 4U, 512));
    code.push_back(EncD(14U, 5U, 5U, -1));
    code.push_back(EncD(11U, 0U, 5U, 0));  // cmpwi cr0, r5, 0
    const auto rel_loop = static_cast<std::int32_t>(
        (static_cast<std::int64_t>(loop_idx) - static_cast<std::int64_t>(code.size())) * 4);
    code.push_back(EncBc(4U, 2U, rel_loop));  // bne cr0, loop
    code.push_back(k_ppc_blr);

    const std::uint32_t fn_end = k_fn + static_cast<std::uint32_t>(code.size() * 4U);

    TierSandbox t1;
    TierSandbox t2;
    auto init_buffers = [&](Memory& m) {
      WriteGuestWords(m, k_fn, code);
      // Fill 2,048 + 32 source bytes with unique non-repeating pattern.
      for (std::uint32_t off = 0U; off < k_copy_bytes + 32U; off += 4U) {
        const std::uint32_t word = 0x50000000U | (off * 0x0101U);
        m.Write<std::uint32_t>(k_src_base + off, word);
      }
      for (std::uint32_t off = 0U; off < k_copy_bytes; off += 4U) {
        m.Write<std::uint32_t>(k_dst_base + off, 0xDEADBEEFU);
      }
    };
    init_buffers(t1.mem);
    init_buffers(t2.mem);

    // Compile Tier-1 via PpcFrontend.
    PpcFrontend frontend;
    HIRBuilder b1;
    const auto tr1 = frontend.TranslateFunction(t1.mem, k_fn, fn_end, b1);
    REQUIRE(tr1.ok);
    REQUIRE(t1.backend.CompileHIR(b1.Module(), k_fn, "xmemcpy_t1").ok);

    // Compile Tier-2 via AotCompiler.
    AotCompileOptions opts{};
    opts.guest_code_base = t2.backend.code_cache().guest_code_base();
    opts.guest_code_size = t2.backend.code_cache().guest_code_size();
    AotCompiler compiler(t2.backend.features(), opts);
    const AotCompileResult r2 = compiler.CompileGuestFunction(t2.mem, k_fn, fn_end);
    REQUIRE(r2.ok);

    AotArchive arch{};
    arch.xex_sha256 = MakeSha(0x73U);
    arch.cpu_feature_mask = ComputeCpuFeatureMask(t2.backend.features());
    arch.functions = {r2.function};
    AotLoader loader;
    REQUIRE(
        loader
            .LoadArchive(arch, AotRuntimeSymbols::FromBackend(t2.backend), t2.backend.code_cache())
            .ok);

    PPCContext c1{};
    PPCContext c2{};
    c1.r[3] = k_src_unaligned;
    c1.r[4] = k_dst_base;
    c1.r[5] = k_copy_bytes / 512U;
    c2 = c1;
    REQUIRE(t1.backend.Execute(&c1, k_fn));
    REQUIRE(t2.backend.Execute(&c2, k_fn));
    CheckContextParity(c1, c2);

    // Verify EVERY SINGLE BYTE of the 2,048-byte destination buffer on BOTH Tier-1 & Tier-2!
    for (std::uint32_t off = 0U; off < k_copy_bytes; off += 4U) {
      const auto expected = t1.mem.Read<std::uint32_t>(k_src_unaligned + off);
      const auto got_t1 = t1.mem.Read<std::uint32_t>(k_dst_base + off);
      const auto got_t2 = t2.mem.Read<std::uint32_t>(k_dst_base + off);
      INFO("2 KiB XMemCpy offset=" << off);
      REQUIRE(got_t1 == expected);
      REQUIRE(got_t2 == expected);
    }
  }
}
