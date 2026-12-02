// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/hir/hir_pass.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/cpu/ppc/ppc_fpscr.h"
#include "xello/cpu/ppc/ppc_frontend.h"
#include "xello/memory/memory.h"

#include "../equivalence_classes.h"

#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace {

using namespace xello::cpu::a64;
using namespace xello::cpu::hir;
using namespace xello::cpu::oracle;
using namespace xello::cpu::ppc;
using namespace xello::memory;

// ============================================================================
// Raw PowerPC / VMX128 Big-Endian Instruction Encoders
// ============================================================================

constexpr std::uint32_t k_ppc_blr = 0x4E800020U;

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

constexpr std::uint32_t EncXo(std::uint32_t rt, std::uint32_t ra, std::uint32_t rb,
                              std::uint32_t xo, bool oe, bool rc) noexcept {
  return EncX(31U, rt, ra, rb, xo | (oe ? 512U : 0U), rc);
}

constexpr std::uint32_t EncA(std::uint32_t op, std::uint32_t frt, std::uint32_t fra,
                             std::uint32_t frb, std::uint32_t frc, std::uint32_t xo,
                             bool rc = false) noexcept {
  return (op << 26U) | ((frt & 0x1FU) << 21U) | ((fra & 0x1FU) << 16U) | ((frb & 0x1FU) << 11U) |
         ((frc & 0x1FU) << 6U) | ((xo & 0x1FU) << 1U) | (rc ? 1U : 0U);
}

constexpr std::uint32_t EncBc(std::uint32_t bo, std::uint32_t bi, std::int32_t rel_bytes) noexcept {
  return (16U << 26U) | ((bo & 0x1FU) << 21U) | ((bi & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(rel_bytes) & 0xFFFCU);
}

constexpr std::uint32_t EncVd128(std::uint32_t vd) noexcept {
  return ((vd & 0x1FU) << 21U) | ((vd & 0x60U) >> 3U);
}

constexpr std::uint32_t EncVb128(std::uint32_t vb) noexcept {
  return ((vb & 0x1FU) << 11U) | ((vb & 0x60U) >> 5U);
}

// Xenon VMX128 `vupkd3d128 vd, vb, d3d_type` (`d3d_type` in raw[20:18], VX128_3 slot 31 = 0x7F0).
constexpr std::uint32_t EncVupkd3d128(std::uint32_t vd, std::uint32_t vb,
                                      std::uint32_t d3d_type) noexcept {
  return (6U << 26U) | EncVd128(vd) | ((d3d_type & 7U) << 18U) | EncVb128(vb) | 0x7F0U;
}

// Xenon VMX128 `vpkd3d128 vd, vb, d3d_type, d3d_pack, d3d_rot` (`d3d_type` in raw[20:18],
// `d3d_pack` in raw[17:16], `d3d_rot` in raw[7:6], VX128_4 = 0x610).
constexpr std::uint32_t EncVpkd3d128(std::uint32_t vd, std::uint32_t vb, std::uint32_t d3d_type,
                                     std::uint32_t d3d_pack, std::uint32_t d3d_rot) noexcept {
  const std::uint32_t uimm = ((d3d_type & 7U) << 2U) | (d3d_pack & 3U);
  return (6U << 26U) | EncVd128(vd) | (uimm << 16U) | EncVb128(vb) | ((d3d_rot & 3U) << 6U) |
         0x610U;
}

// Appends a 4-branch CR-bit probe (`bi_base + 0..3` -> bits `8, 4, 2, 1` in `r_out`) + `blr` so
// tests verify BOTH materialized `PPCContext::cr_fields[]` AND fused conditional-branch lowering.
void AppendCrBranchMaskProbe(std::vector<std::uint32_t>& code, std::uint32_t cr_field,
                             std::uint32_t r_out) {
  const std::uint32_t bi_base = (cr_field & 7U) * 4U;
  code.push_back(EncD(14U, r_out, 0U, 0));  // li r_out, 0
  for (std::uint32_t bit = 0U; bit < 4U; ++bit) {
    const auto mask = static_cast<std::int32_t>(1U << (3U - bit));
    // bf (BO=4: branch if CR[bi] == 0) +8 bytes -> skips `ori r_out, r_out, mask`
    code.push_back(EncBc(4U, bi_base + bit, 8));
    code.push_back(EncD(24U, r_out, r_out, mask));
  }
  code.push_back(k_ppc_blr);
}

// ============================================================================
// Dual-Tier (Tier-1 `optimize=false` & Tier-2 `optimize=true`) Oracle Harness
// ============================================================================

struct DualTierEntry {
  std::uint32_t tier1_pc = 0U;
  std::uint32_t tier2_pc = 0U;
};

struct OracleFixture {
  Memory mem;
  A64Backend backend;
  std::uint32_t next_code_pc = 0x82000000U;
  std::uint32_t scratch_ram = 0x70000000U;

  OracleFixture() {
    REQUIRE(mem.Initialize());
    REQUIRE(mem.AllocateAt(0x82000000U, 0x00400000U, PageAccess::kExecuteReadWrite));
    REQUIRE(mem.AllocateAt(scratch_ram, 0x00010000U, PageAccess::kReadWrite));
    A64BackendConfig cfg{};
    cfg.code_cache_size = 16ULL * 1024ULL * 1024ULL;
    REQUIRE(backend.Initialize(&mem, cfg));
  }

  [[nodiscard]] PPCContext MakeCtx() {
    PPCContext ctx{};
    ctx.virtual_membase = mem.virtual_membase();
    ctx.physical_membase = mem.physical_ram_backing_rw();
    ctx.dirty_table_base = mem.dirty_table_base();
    return ctx;
  }

  [[nodiscard]] std::uint32_t AllocCodeAddr(std::size_t word_count) noexcept {
    const std::uint32_t pc = next_code_pc;
    const auto bytes = static_cast<std::uint32_t>((word_count == 0U ? 1U : word_count) * 4U);
    next_code_pc = (pc + bytes + 0x3FU) & ~0x3FU;
    return pc;
  }

  DualTierEntry CompilePpcBothTiers(std::span<const std::uint32_t> insns, const char* debug_name) {
    DualTierEntry out{};
    for (const bool optimize : {false, true}) {
      const std::uint32_t pc = AllocCodeAddr(insns.size());
      for (std::size_t i = 0U; i < insns.size(); ++i) {
        mem.Write<std::uint32_t>(pc + static_cast<std::uint32_t>(i * 4U), insns[i]);
      }
      HIRBuilder builder;
      PpcFrontendOptions opts{};
      opts.optimize = optimize;
      opts.validate_hir = true;
      const PpcTranslateResult tr = PpcFrontend::TranslateFunction(
          mem, pc, pc + static_cast<std::uint32_t>(insns.size() * 4U), builder, opts);
      INFO("TranslateFunction(" << debug_name << ", optimize=" << optimize << "): " << tr.error);
      REQUIRE(tr.ok);

      const A64CompileResult cr = backend.CompileHIR(builder.Module(), pc, debug_name);
      INFO("CompileHIR(" << debug_name << ", optimize=" << optimize << ")");
      REQUIRE(cr.ok);
      if (optimize) {
        out.tier2_pc = pc;
      } else {
        out.tier1_pc = pc;
      }
    }
    return out;
  }

  template <typename EmitFn>
  DualTierEntry CompileHirBothTiers(EmitFn&& emit_fn, const char* debug_name) {
    DualTierEntry out{};
    for (const bool optimize : {false, true}) {
      const std::uint32_t pc = AllocCodeAddr(8U);
      HIRBuilder builder;
      emit_fn(builder);
      builder.Finalize();
      REQUIRE(HIRValidator::Validate(builder.Module()).valid);
      if (optimize) {
        CompilerOptions copts{};
        const PassRunResult pr = PassManager::RunDefaultPipeline(builder.Module(), copts);
        REQUIRE(pr.ok);
        REQUIRE(HIRValidator::Validate(builder.Module()).valid);
      }
      REQUIRE(backend.CompileHIR(builder.Module(), pc, debug_name).ok);
      if (optimize) {
        out.tier2_pc = pc;
      } else {
        out.tier1_pc = pc;
      }
    }
    return out;
  }
};

constexpr std::array<std::uint32_t, 4> ReadVrWords(const xello::cpu::ppc::Vec128& v) noexcept {
  return {v.u32[0], v.u32[1], v.u32[2], v.u32[3]};
}

constexpr xello::cpu::ppc::Vec128 MakeVrWords(std::array<std::uint32_t, 4> w) noexcept {
  xello::cpu::ppc::Vec128 v{};
  v.u32[0] = w[0];
  v.u32[1] = w[1];
  v.u32[2] = w[2];
  v.u32[3] = w[3];
  return v;
}

}  // namespace

// ============================================================================
// 1. IEEE-754 `fsel` (`f64` and `fsel`+`frsp` `f32`) Oracle Sweep
// ============================================================================

TEST_CASE("CPU Oracle: fsel f64 and fsel+frsp f32 across all 18 IEEE classes and sNaN arms",
          "[cpu][a64][oracle]") {
  OracleFixture fx;

  // Verify reference evaluator preserves signaling NaN bit patterns in selected arms.
  CHECK(std::bit_cast<std::uint64_t>(RefPpcFsel(+0.0, std::bit_cast<double>(k_f64_pos_snan_bits),
                                                -1.0)) == k_f64_pos_snan_bits);
  CHECK(std::bit_cast<std::uint64_t>(RefPpcFsel(-0.0, std::bit_cast<double>(k_f64_pos_snan_bits),
                                                -1.0)) == k_f64_pos_snan_bits);
  CHECK(std::bit_cast<std::uint64_t>(RefPpcFsel(
            -1.0, +1.0, std::bit_cast<double>(k_f64_neg_snan_bits))) == k_f64_neg_snan_bits);

  // Program A: `fsel f4, f1, f2, f3; blr` (A-form primary 63, xo=23: fra=f1, frc=f2, frb=f3).
  const std::array<std::uint32_t, 2> fsel_f64_prog = {
      EncA(63U, 4U, 1U, 3U, 2U, 23U),
      k_ppc_blr,
  };
  const DualTierEntry fsel_f64_entry = fx.CompilePpcBothTiers(fsel_f64_prog, "oracle_fsel_f64");

  // Program B: `fsel f4, f1, f2, f3; frsp f4, f4; blr` (`fsel` + `frsp` single-precision round).
  const std::array<std::uint32_t, 3> fsel_frsp_prog = {
      EncA(63U, 4U, 1U, 3U, 2U, 23U),
      EncX(63U, 4U, 0U, 4U, 12U),  // frsp f4, f4
      k_ppc_blr,
  };
  const DualTierEntry fsel_frsp_entry = fx.CompilePpcBothTiers(fsel_frsp_prog, "oracle_fsel_frsp");

  struct ArmPair {
    const char* name;
    std::uint64_t t_bits;
    std::uint64_t f_bits;
  };
  constexpr std::uint64_t k_custom_pos_snan = 0x7FF0123456789ABCULL;
  const std::array<ArmPair, 8> arm_pairs = {{
      {.name = "finite_pos_neg",
       .t_bits = std::bit_cast<std::uint64_t>(12.5),
       .f_bits = std::bit_cast<std::uint64_t>(-34.25)},
      {.name = "neg_zero_pos_zero", .t_bits = k_f64_neg_zero_bits, .f_bits = k_f64_pos_zero_bits},
      {.name = "pos_zero_neg_zero", .t_bits = k_f64_pos_zero_bits, .f_bits = k_f64_neg_zero_bits},
      {.name = "subnormal_arms",
       .t_bits = k_f64_pos_min_subnorm_bits,
       .f_bits = k_f64_neg_max_subnorm_bits},
      {.name = "inf_arms", .t_bits = k_f64_pos_inf_bits, .f_bits = k_f64_neg_inf_bits},
      {.name = "pos_snan_in_true_arm",
       .t_bits = k_f64_pos_snan_bits,
       .f_bits = std::bit_cast<std::uint64_t>(-7.0)},
      {.name = "neg_snan_in_false_arm",
       .t_bits = std::bit_cast<std::uint64_t>(3.5),
       .f_bits = k_f64_neg_snan_bits},
      {.name = "snan_and_qnan_arms", .t_bits = k_custom_pos_snan, .f_bits = k_f64_neg_qnan_bits},
  }};

  // Include all 18 canonical IEEE-754 f32 classes widened into 64-bit FPR representation
  // (Pitfall #27 / S7-CPU-05.3 guard: f32 subnormals are normal f64 values in FPRs!) alongside
  // all 18 canonical IEEE-754 f64 classes.
  std::vector<IeeeF64ClassEntry> cond_cases(k_ieee_f64_classes.begin(), k_ieee_f64_classes.end());
  for (const auto& c32 : k_ieee_f32_classes) {
    if ((c32.bits & 0x7F800000U) != 0x7F800000U) {
      cond_cases.push_back(IeeeF64ClassEntry{
          .label = c32.label,
          .bits = std::bit_cast<std::uint64_t>(static_cast<double>(c32.Value())),
      });
    }
  }

  for (const bool tier2_opt : {false, true}) {
    const std::uint32_t pc_f64 = tier2_opt ? fsel_f64_entry.tier2_pc : fsel_f64_entry.tier1_pc;
    const std::uint32_t pc_frsp = tier2_opt ? fsel_frsp_entry.tier2_pc : fsel_frsp_entry.tier1_pc;

    for (const std::uint32_t fpscr_init : {0U, fpscr_ni_mask}) {
      for (const auto& cond_entry : cond_cases) {
        for (const auto& arms : arm_pairs) {
          INFO("tier2_opt=" << tier2_opt << " fpscr=0x" << std::hex << fpscr_init
                            << " cond=" << cond_entry.label << " arms=" << arms.name);

          // 1A. 64-bit `fsel`: exact bit preservation including unquieted sNaN payloads.
          const double expected_f64 =
              RefPpcFsel(cond_entry.Value(), std::bit_cast<double>(arms.t_bits),
                         std::bit_cast<double>(arms.f_bits));
          const auto expected_bits = std::bit_cast<std::uint64_t>(expected_f64);

          PPCContext ctx64 = fx.MakeCtx();
          ctx64.fpscr = fpscr_init;
          ctx64.f[1] = cond_entry.Value();
          ctx64.f[2] = std::bit_cast<double>(arms.t_bits);
          ctx64.f[3] = std::bit_cast<double>(arms.f_bits);
          REQUIRE(fx.backend.Execute(&ctx64, pc_f64));
          const auto got64_bits = std::bit_cast<std::uint64_t>(ctx64.f[4]);
          CHECK(got64_bits == expected_bits);
          if (IsF64SignalingNan(expected_bits)) {
            CHECK(IsF64SignalingNan(got64_bits));
          }

          // 1B. `fsel` + `frsp` (`f32` rounding): unselected sNaN MUST NOT contaminate finite
          // result; selected NaN is quieted by `frsp`.
          PPCContext ctx32 = fx.MakeCtx();
          ctx32.fpscr = fpscr_init;
          ctx32.f[1] = cond_entry.Value();
          ctx32.f[2] = std::bit_cast<double>(arms.t_bits);
          ctx32.f[3] = std::bit_cast<double>(arms.f_bits);
          REQUIRE(fx.backend.Execute(&ctx32, pc_frsp));
          const auto got_frsp_bits = std::bit_cast<std::uint64_t>(ctx32.f[4]);

          if (std::isnan(expected_f64)) {
            CHECK(IsF64QuietNan(got_frsp_bits));
            CHECK_FALSE(IsF64SignalingNan(got_frsp_bits));
          } else if (arms.t_bits != k_f64_pos_min_subnorm_bits) {
            const auto expected_frsp = static_cast<double>(static_cast<float>(expected_f64));
            CHECK(got_frsp_bits == std::bit_cast<std::uint64_t>(expected_frsp));
          } else if (fpscr_init == 0U) {
            const auto expected_frsp = static_cast<double>(static_cast<float>(expected_f64));
            CHECK(got_frsp_bits == std::bit_cast<std::uint64_t>(expected_frsp));
          }
        }
      }
    }
  }

  // Program C: End-to-end single-precision `lfs -> fsel -> frsp -> stfs` across all 18 `f32`
  // equivalence classes in guest RAM (exercises CPU-OPT-10 `ValueReductionPass` f32 unwrapping).
  // Note: Under Non-IEEE mode (`FPSCR.NI = 1`), PowerPC `lfs` flushes denormalized `f32` inputs
  // (`exp8 == 0 && mant23 != 0`) to signed zero (`±0.0f`), whereas in standard IEEE mode
  // (`FPSCR.NI = 0`) `lfs` widens `f32` subnormals losslessly to normal `f64` values.
  const std::array<std::uint32_t, 7> lfs_fsel_stfs_prog = {
      EncD(48U, 1U, 3U, 0),            // lfs f1, 0(r3)   (cond)
      EncD(48U, 2U, 3U, 4),            // lfs f2, 4(r3)   (t_val)
      EncD(48U, 3U, 3U, 8),            // lfs f3, 8(r3)   (f_val)
      EncA(63U, 4U, 1U, 3U, 2U, 23U),  // fsel f4, f1, f2, f3
      EncX(63U, 4U, 0U, 4U, 12U),      // frsp f4, f4
      EncD(52U, 4U, 3U, 12),           // stfs f4, 12(r3)
      k_ppc_blr,
  };
  const DualTierEntry lfs_entry = fx.CompilePpcBothTiers(lfs_fsel_stfs_prog, "oracle_lfs_fsel");

  for (const bool tier2_opt : {false, true}) {
    const std::uint32_t pc = tier2_opt ? lfs_entry.tier2_pc : lfs_entry.tier1_pc;
    for (const std::uint32_t fpscr_init : {0U, fpscr_ni_mask}) {
      for (const auto& c32 : k_ieee_f32_classes) {
        INFO("lfs_fsel tier2_opt=" << tier2_opt << " fpscr=0x" << std::hex << fpscr_init
                                   << " cond=" << c32.label);
        fx.mem.Write<std::uint32_t>(fx.scratch_ram + 0U, c32.bits);
        fx.mem.Write<std::uint32_t>(fx.scratch_ram + 4U, std::bit_cast<std::uint32_t>(11.25F));
        fx.mem.Write<std::uint32_t>(fx.scratch_ram + 8U, std::bit_cast<std::uint32_t>(-22.75F));
        fx.mem.Write<std::uint32_t>(fx.scratch_ram + 12U, 0xDEADBEEFU);

        PPCContext ctx = fx.MakeCtx();
        ctx.fpscr = fpscr_init;
        ctx.r[3] = fx.scratch_ram;
        REQUIRE(fx.backend.Execute(&ctx, pc));

        const bool is_f32_subnorm =
            ((c32.bits & 0x7F800000U) == 0U) && ((c32.bits & 0x007FFFFFU) != 0U);
        const std::uint32_t effective_bits =
            (fpscr_init == fpscr_ni_mask && is_f32_subnorm) ? (c32.bits & 0x80000000U) : c32.bits;
        const auto effective_cond = static_cast<double>(std::bit_cast<float>(effective_bits));
        const double expected = RefPpcFsel(effective_cond, 11.25, -22.75);
        const auto got_u32 = fx.mem.Read<std::uint32_t>(fx.scratch_ram + 12U);
        CHECK(got_u32 == std::bit_cast<std::uint32_t>(static_cast<float>(expected)));
      }
    }
  }
}

// ============================================================================
// 2. IEEE-754 `fcmpu` 18 x 18 (324) Ordered/Unordered Oracle Sweep
// ============================================================================

TEST_CASE("CPU Oracle: fcmpu across all 18x18 ordered and unordered IEEE pairs",
          "[cpu][a64][oracle]") {
  OracleFixture fx;

  // Execute `fcmpu cr0, f1, f2` + `fcmpu cr5, f1, f2` + branch-mask probe on `cr0` into `r3`.
  std::vector<std::uint32_t> fcmpu_prog = {
      EncX(63U, 0U << 2U, 1U, 2U, 0U),  // fcmpu cr0, f1, f2
      EncX(63U, 5U << 2U, 1U, 2U, 0U),  // fcmpu cr5, f1, f2
  };
  AppendCrBranchMaskProbe(fcmpu_prog, 0U, 3U);
  const DualTierEntry entry = fx.CompilePpcBothTiers(fcmpu_prog, "oracle_fcmpu_324");

  for (const bool tier2_opt : {false, true}) {
    const std::uint32_t pc = tier2_opt ? entry.tier2_pc : entry.tier1_pc;
    for (const auto& lhs : k_ieee_f64_classes) {
      for (const auto& rhs : k_ieee_f64_classes) {
        INFO("fcmpu tier2_opt=" << tier2_opt << " lhs=" << lhs.label << " rhs=" << rhs.label);
        const std::uint32_t expected_cr = RefPpcFcmpu(lhs.Value(), rhs.Value());

        PPCContext ctx = fx.MakeCtx();
        ctx.fpscr = 0U;  // Standard scalar IEEE mode (FPSCR.NI = 0)
        ctx.SetCrField(0U, 0xFU ^ expected_cr);
        ctx.SetCrField(5U, 0xFU ^ expected_cr);
        ctx.f[1] = lhs.Value();
        ctx.f[2] = rhs.Value();

        REQUIRE(fx.backend.Execute(&ctx, pc));
        CHECK(ctx.GetCrField(0U) == expected_cr);
        CHECK(ctx.GetCrField(5U) == expected_cr);
        CHECK(ctx.r[3] == expected_cr);
      }
    }
  }
}

// ============================================================================
// 3. `fabs`, `fneg`, `fnabs` Sign-Bit Manipulation & `sNaN` Payload Preservation
// ============================================================================

TEST_CASE("CPU Oracle: fabs, fneg, fnabs exact sign-bit manipulation preserving sNaN payloads",
          "[cpu][a64][oracle]") {
  OracleFixture fx;

  const std::array<std::uint32_t, 10> sign_prog = {
      EncX(63U, 4U, 0U, 1U, 264U),  // fabs  f4, f1
      EncX(63U, 5U, 0U, 1U, 40U),   // fneg  f5, f1
      EncX(63U, 6U, 0U, 1U, 136U),  // fnabs f6, f1
      EncX(63U, 7U, 0U, 1U, 40U),   // fneg  f7, f1
      EncX(63U, 7U, 0U, 7U, 40U),   // fneg  f7, f7
      EncX(63U, 8U, 0U, 1U, 264U),  // fabs  f8, f1
      EncX(63U, 8U, 0U, 8U, 264U),  // fabs  f8, f8
      EncX(63U, 9U, 0U, 1U, 136U),  // fnabs f9, f1
      EncX(63U, 9U, 0U, 9U, 40U),   // fneg  f9, f9
      k_ppc_blr,
  };
  const DualTierEntry entry = fx.CompilePpcBothTiers(sign_prog, "oracle_fp_sign_ops");

  std::vector<IeeeF64ClassEntry> inputs(k_ieee_f64_classes.begin(), k_ieee_f64_classes.end());
  inputs.push_back(IeeeF64ClassEntry{.label = "+sNaN_payload_dead", .bits = 0x7FF0DEAD12345678ULL});
  inputs.push_back(IeeeF64ClassEntry{.label = "-sNaN_payload_beef", .bits = 0xFFF7BEEFCAFE0001ULL});

  for (const bool tier2_opt : {false, true}) {
    const std::uint32_t pc = tier2_opt ? entry.tier2_pc : entry.tier1_pc;
    for (const std::uint32_t fpscr_init : {0U, fpscr_ni_mask}) {
      for (const auto& item : inputs) {
        INFO("fp_sign tier2_opt=" << tier2_opt << " fpscr=0x" << std::hex << fpscr_init
                                  << " input=" << item.label);
        PPCContext ctx = fx.MakeCtx();
        ctx.fpscr = fpscr_init;
        ctx.f[1] = item.Value();
        REQUIRE(fx.backend.Execute(&ctx, pc));

        const auto got_fabs = std::bit_cast<std::uint64_t>(ctx.f[4]);
        const auto got_fneg = std::bit_cast<std::uint64_t>(ctx.f[5]);
        const auto got_fnabs = std::bit_cast<std::uint64_t>(ctx.f[6]);
        const auto got_neg_neg = std::bit_cast<std::uint64_t>(ctx.f[7]);
        const auto got_abs_abs = std::bit_cast<std::uint64_t>(ctx.f[8]);
        const auto got_neg_fnabs = std::bit_cast<std::uint64_t>(ctx.f[9]);

        CHECK(got_fabs == RefPpcFabsBits(item.bits));
        CHECK(got_fneg == RefPpcFnegBits(item.bits));
        CHECK(got_fnabs == RefPpcFnabsBits(item.bits));
        CHECK(got_neg_neg == item.bits);
        CHECK(got_abs_abs == RefPpcFabsBits(item.bits));
        CHECK(got_neg_fnabs == RefPpcFabsBits(item.bits));

        if (IsF64SignalingNan(item.bits)) {
          CHECK(IsF64SignalingNan(got_fabs));
          CHECK(IsF64SignalingNan(got_fneg));
          CHECK(IsF64SignalingNan(got_fnabs));
          CHECK(IsF64SignalingNan(got_neg_neg));
          CHECK(IsF64SignalingNan(got_abs_abs));
          CHECK(IsF64SignalingNan(got_neg_fnabs));
        }
      }
    }
  }
}

// ============================================================================
// 4. `MSR[SF]=0` 32-Bit `CR0` + `XER.CA` + `XER.OV` Dirty-Upper-32-Bit Sweep
// ============================================================================

TEST_CASE(
    "CPU Oracle: MSR[SF]=0 32-bit CR0, XER.CA, and XER.OV across 18x18 dirty-upper-32-bit "
    "combinations",
    "[cpu][a64][oracle]") {
  OracleFixture fx;

  auto compile_alu_with_branch_probe = [&](std::uint32_t alu_insn, const char* name) {
    std::vector<std::uint32_t> code = {alu_insn};
    AppendCrBranchMaskProbe(code, 0U, 6U);
    return fx.CompilePpcBothTiers(code, name);
  };

  const DualTierEntry add_dot =
      compile_alu_with_branch_probe(EncXo(5U, 3U, 4U, 266U, false, true), "oracle_add_dot");
  const DualTierEntry addo_dot =
      compile_alu_with_branch_probe(EncXo(5U, 3U, 4U, 266U, true, true), "oracle_addo_dot");
  const DualTierEntry addc_dot =
      compile_alu_with_branch_probe(EncXo(5U, 3U, 4U, 10U, false, true), "oracle_addc_dot");
  const DualTierEntry addco_dot =
      compile_alu_with_branch_probe(EncXo(5U, 3U, 4U, 10U, true, true), "oracle_addco_dot");
  const DualTierEntry adde_dot =
      compile_alu_with_branch_probe(EncXo(5U, 3U, 4U, 138U, false, true), "oracle_adde_dot");
  const DualTierEntry addeo_dot =
      compile_alu_with_branch_probe(EncXo(5U, 3U, 4U, 138U, true, true), "oracle_addeo_dot");
  const DualTierEntry subf_dot =
      compile_alu_with_branch_probe(EncXo(5U, 3U, 4U, 40U, false, true), "oracle_subf_dot");
  const DualTierEntry subfo_dot =
      compile_alu_with_branch_probe(EncXo(5U, 3U, 4U, 40U, true, true), "oracle_subfo_dot");
  const DualTierEntry subfc_dot =
      compile_alu_with_branch_probe(EncXo(5U, 3U, 4U, 8U, false, true), "oracle_subfc_dot");
  const DualTierEntry subfco_dot =
      compile_alu_with_branch_probe(EncXo(5U, 3U, 4U, 8U, true, true), "oracle_subfco_dot");
  const DualTierEntry subfe_dot =
      compile_alu_with_branch_probe(EncXo(5U, 3U, 4U, 136U, false, true), "oracle_subfe_dot");
  const DualTierEntry subfeo_dot =
      compile_alu_with_branch_probe(EncXo(5U, 3U, 4U, 136U, true, true), "oracle_subfeo_dot");

  std::vector<std::uint32_t> cmpw_prog = {
      EncX(31U, 0U << 2U, 3U, 4U, 0U),  // cmpw cr0, r3, r4
      EncX(31U, 3U << 2U, 3U, 4U, 0U),  // cmpw cr3, r3, r4
  };
  AppendCrBranchMaskProbe(cmpw_prog, 0U, 6U);
  const DualTierEntry cmpw_entry = fx.CompilePpcBothTiers(cmpw_prog, "oracle_cmpw");

  std::vector<std::uint32_t> cmplw_prog = {
      EncX(31U, 0U << 2U, 3U, 4U, 32U),  // cmplw cr0, r3, r4
      EncX(31U, 4U << 2U, 3U, 4U, 32U),  // cmplw cr4, r3, r4
  };
  AppendCrBranchMaskProbe(cmplw_prog, 0U, 6U);
  const DualTierEntry cmplw_entry = fx.CompilePpcBothTiers(cmplw_prog, "oracle_cmplw");

  auto check_alu = [&](const DualTierEntry& entry, bool tier2_opt, std::uint64_t ra,
                       std::uint64_t rb, bool ca_in, bool ov_in, bool so_in,
                       const PpcAluRefResult& exp, const char* op_label) {
    INFO(op_label << " tier2_opt=" << tier2_opt << " ra=0x" << std::hex << ra << " rb=0x" << rb
                  << " ca_in=" << ca_in << " so_in=" << so_in);
    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = ra;
    ctx.r[4] = rb;
    ctx.xer_ca = ca_in ? 1U : 0U;
    ctx.xer_ov = ov_in ? 1U : 0U;
    ctx.xer_so = so_in ? 1U : 0U;
    ctx.SetCrField(0U, 0xFU ^ exp.cr0);

    const std::uint32_t pc = tier2_opt ? entry.tier2_pc : entry.tier1_pc;
    REQUIRE(fx.backend.Execute(&ctx, pc));
    CHECK(ctx.r[5] == exp.result);
    CHECK((ctx.xer_ca != 0U) == exp.xer_ca);
    CHECK((ctx.xer_ov != 0U) == exp.xer_ov);
    CHECK((ctx.xer_so != 0U) == exp.xer_so);
    CHECK(ctx.GetCrField(0U) == exp.cr0);
    CHECK(ctx.r[6] == exp.cr0);
  };

  for (const bool tier2_opt : {false, true}) {
    for (const std::uint64_t ra : k_msr_sf0_boundary_values) {
      for (const std::uint64_t rb : k_msr_sf0_boundary_values) {
        for (const bool so_in : {false, true}) {
          check_alu(add_dot, tier2_opt, ra, rb, /*ca_in=*/true, /*ov_in=*/false, so_in,
                    RefPpcAdd32(ra, rb, /*xer_ca_in=*/true, /*xer_ov_in=*/false, so_in), "add.");
          check_alu(addo_dot, tier2_opt, ra, rb, /*ca_in=*/false, /*ov_in=*/true, so_in,
                    RefPpcAddo32(ra, rb, /*xer_ca_in=*/false, so_in), "addo.");
          check_alu(addc_dot, tier2_opt, ra, rb, /*ca_in=*/false, /*ov_in=*/false, so_in,
                    RefPpcAddc32(ra, rb, /*oe=*/false, /*xer_ov_in=*/false, so_in), "addc.");
          check_alu(addco_dot, tier2_opt, ra, rb, /*ca_in=*/false, /*ov_in=*/true, so_in,
                    RefPpcAddc32(ra, rb, /*oe=*/true, /*xer_ov_in=*/true, so_in), "addco.");

          check_alu(subf_dot, tier2_opt, ra, rb, /*ca_in=*/true, /*ov_in=*/false, so_in,
                    RefPpcSubf32(ra, rb, /*xer_ca_in=*/true, /*xer_ov_in=*/false, so_in), "subf.");
          check_alu(subfo_dot, tier2_opt, ra, rb, /*ca_in=*/false, /*ov_in=*/true, so_in,
                    RefPpcSubfo32(ra, rb, /*xer_ca_in=*/false, so_in), "subfo.");
          check_alu(subfc_dot, tier2_opt, ra, rb, /*ca_in=*/false, /*ov_in=*/false, so_in,
                    RefPpcSubfc32(ra, rb, /*oe=*/false, /*xer_ov_in=*/false, so_in), "subfc.");
          check_alu(subfco_dot, tier2_opt, ra, rb, /*ca_in=*/false, /*ov_in=*/true, so_in,
                    RefPpcSubfc32(ra, rb, /*oe=*/true, /*xer_ov_in=*/true, so_in), "subfco.");

          for (const bool ca_in : {false, true}) {
            check_alu(adde_dot, tier2_opt, ra, rb, ca_in, /*ov_in=*/false, so_in,
                      RefPpcAdde32(ra, rb, ca_in, /*oe=*/false, /*xer_ov_in=*/false, so_in),
                      "adde.");
            check_alu(addeo_dot, tier2_opt, ra, rb, ca_in, /*ov_in=*/true, so_in,
                      RefPpcAdde32(ra, rb, ca_in, /*oe=*/true, /*xer_ov_in=*/true, so_in),
                      "addeo.");
            check_alu(subfe_dot, tier2_opt, ra, rb, ca_in, /*ov_in=*/false, so_in,
                      RefPpcSubfe32(ra, rb, ca_in, /*oe=*/false, /*xer_ov_in=*/false, so_in),
                      "subfe.");
            check_alu(subfeo_dot, tier2_opt, ra, rb, ca_in, /*ov_in=*/true, so_in,
                      RefPpcSubfe32(ra, rb, ca_in, /*oe=*/true, /*xer_ov_in=*/true, so_in),
                      "subfeo.");
          }

          // `cmpw` & `cmplw` across dirty upper 32 bits.
          {
            const std::uint32_t exp_cmpw = RefPpcCmpw32(ra, rb, so_in);
            PPCContext ctx = fx.MakeCtx();
            ctx.r[3] = ra;
            ctx.r[4] = rb;
            ctx.xer_so = so_in ? 1U : 0U;
            ctx.SetCrField(0U, 0xFU ^ exp_cmpw);
            ctx.SetCrField(3U, 0xFU ^ exp_cmpw);
            REQUIRE(
                fx.backend.Execute(&ctx, tier2_opt ? cmpw_entry.tier2_pc : cmpw_entry.tier1_pc));
            CHECK(ctx.GetCrField(0U) == exp_cmpw);
            CHECK(ctx.GetCrField(3U) == exp_cmpw);
            CHECK(ctx.r[6] == exp_cmpw);
          }
          {
            const std::uint32_t exp_cmplw = RefPpcCmplw32(ra, rb, so_in);
            PPCContext ctx = fx.MakeCtx();
            ctx.r[3] = ra;
            ctx.r[4] = rb;
            ctx.xer_so = so_in ? 1U : 0U;
            ctx.SetCrField(0U, 0xFU ^ exp_cmplw);
            ctx.SetCrField(4U, 0xFU ^ exp_cmplw);
            REQUIRE(
                fx.backend.Execute(&ctx, tier2_opt ? cmplw_entry.tier2_pc : cmplw_entry.tier1_pc));
            CHECK(ctx.GetCrField(0U) == exp_cmplw);
            CHECK(ctx.GetCrField(4U) == exp_cmplw);
            CHECK(ctx.r[6] == exp_cmplw);
          }
        }
      }
    }
  }

  // Sweep `srawi. r5, r3, SH` across ALL 32 immediate shift amounts `SH in [0..31]` x all 18
  // dirty-upper-32-bit boundary values x `xer_so_in in {false, true}` across BOTH tiers!
  for (std::uint32_t sh = 0U; sh < 32U; ++sh) {
    const DualTierEntry srawi_entry =
        compile_alu_with_branch_probe(EncX(31U, 3U, 5U, sh, 824U, /*rc=*/true), "oracle_srawi_dot");
    for (const bool tier2_opt : {false, true}) {
      for (const std::uint64_t rs : k_msr_sf0_boundary_values) {
        for (const bool so_in : {false, true}) {
          check_alu(srawi_entry, tier2_opt, rs, 0ULL, /*ca_in=*/true, /*ov_in=*/false, so_in,
                    RefPpcSrawi32(rs, sh, /*xer_ov_in=*/false, so_in), "srawi.");
        }
      }
    }
  }
}

// ============================================================================
// 5. Raw Directional `vupkd3d128` & `vpkd3d128` Oracle Sweep (Non-Roundtrip!)
// ============================================================================

TEST_CASE(
    "CPU Oracle: raw directional vupkd3d128 and vpkd3d128 across all D3D formats, biases, "
    "and word layouts",
    "[cpu][a64][oracle]") {
  OracleFixture fx;

  // Pitfall #17 guardrail: verify our encoder constants match exact raw XDK big-endian hex words
  // (`vupkd3d128 v4, v2, type` -> `raw[20:18] = type`, VX128_3 = `0x7F0`;
  //  `vpkd3d128  v4, v2, type, 0, 0` -> `raw[20:18] = type`, VX128_4 = `0x610`).
  static_assert(EncVupkd3d128(4U, 2U, 0U) == 0x188017F0U);
  static_assert(EncVupkd3d128(4U, 2U, 1U) == 0x188417F0U);
  static_assert(EncVupkd3d128(4U, 2U, 2U) == 0x188817F0U);
  static_assert(EncVupkd3d128(4U, 2U, 3U) == 0x188C17F0U);
  static_assert(EncVupkd3d128(4U, 2U, 4U) == 0x189017F0U);
  static_assert(EncVupkd3d128(4U, 2U, 5U) == 0x189417F0U);
  static_assert(EncVupkd3d128(4U, 2U, 6U) == 0x189817F0U);
  static_assert(EncVupkd3d128(4U, 2U, 7U) == 0x189C17F0U);
  static_assert(EncVpkd3d128(4U, 2U, 0U, 0U, 0U) == 0x18801610U);
  static_assert(EncVpkd3d128(4U, 2U, 6U, 0U, 0U) == 0x18981610U);

  std::array<DualTierEntry, 8> unpack_entries{};
  std::array<DualTierEntry, 8> pack_clear_entries{};
  for (std::uint32_t dt = 0U; dt < 8U; ++dt) {
    const std::array<std::uint32_t, 2> upk_prog = {
        EncVupkd3d128(104U, 98U, dt),
        k_ppc_blr,
    };
    unpack_entries[dt] = fx.CompilePpcBothTiers(upk_prog, "oracle_vupkd3d128");

    const std::array<std::uint32_t, 2> pk_prog = {
        EncVpkd3d128(104U, 98U, dt, /*d3d_pack=*/0U, /*d3d_rot=*/0U),
        k_ppc_blr,
    };
    pack_clear_entries[dt] = fx.CompilePpcBothTiers(pk_prog, "oracle_vpkd3d128_clear");
  }

  // Also compile HIR-direct `PackType::kUShort2` (`XenonD3dType::kUShort2Extended`) across both
  // unoptimized and optimized HIR -> A64 so all 9 D3D `PackType` variants in `a64_lowerer_vec.h`
  // are covered!
  const DualTierEntry ushort2_unpack_entry = fx.CompileHirBothTiers(
      [](HIRBuilder& b) {
        auto* src = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(98U)), TypeName::kVec128);
        b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(104U)),
                       b.VecUnpack(src, PackType::kUShort2));
        b.Return();
      },
      "oracle_hir_unpack_ushort2");

  const DualTierEntry ushort2_pack_entry = fx.CompileHirBothTiers(
      [](HIRBuilder& b) {
        auto* src = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(98U)), TypeName::kVec128);
        b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(104U)),
                       b.VecPack(src, b.LoadZero(TypeName::kVec128), PackType::kUShort2));
        b.Return();
      },
      "oracle_hir_pack_ushort2");

  // ---- Part A: Directional `vupkd3d128` (raw packed hex -> exact 1.0f vs 3.0f float bits) ----
  struct UnpackCase {
    const char* name;
    XenonD3dType type;
    std::array<std::uint32_t, 4> src;
    std::array<std::uint32_t, 4> explicit_expected;
  };

  constexpr std::uint32_t k_poison0 = 0xDEADBEEFU;
  constexpr std::uint32_t k_poison1 = 0xCAFEBABEU;
  constexpr std::uint32_t k_poison2 = 0xBAADF00DU;

  const std::vector<UnpackCase> unpack_cases = {
      // D3DCOLOR (`0`): w3 = 0xAARRGGBB -> {R, G, B, A} with 1.0f (0x3F800000) unsigned bias!
      {.name = "d3dcolor_zero_mid_max",
       .type = XenonD3dType::kD3dColor,
       .src = {k_poison0, k_poison1, k_poison2, 0xFF0080FEU},
       .explicit_expected = {0x3F800000U, 0x3F800080U, 0x3F8000FEU, 0x3F8000FFU}},
      {.name = "d3dcolor_all_zero",
       .type = XenonD3dType::kD3dColor,
       .src = {k_poison0, k_poison1, k_poison2, 0x00000000U},
       .explicit_expected = {0x3F800000U, 0x3F800000U, 0x3F800000U, 0x3F800000U}},

      // SHORT2 (`1`): w3 BE halfwords -> {s0, s1, 0.0f, 1.0f} with 3.0f (0x40400000) signed bias!
      {.name = "short2_min_max",
       .type = XenonD3dType::kShort2,
       .src = {k_poison0, k_poison1, k_poison2, 0x80007FFFU},
       .explicit_expected = {0x403F8000U, 0x40407FFFU, 0x00000000U, 0x3F800000U}},
      {.name = "short2_neg1_zero",
       .type = XenonD3dType::kShort2,
       .src = {k_poison0, k_poison1, k_poison2, 0xFFFF0000U},
       .explicit_expected = {0x403FFFFFU, 0x40400000U, 0x00000000U, 0x3F800000U}},
      {.name = "short2_mid_neg_pos",
       .type = XenonD3dType::kShort2,
       .src = {k_poison0, k_poison1, k_poison2, 0xC0004000U},
       .explicit_expected = {0x403FC000U, 0x40404000U, 0x00000000U, 0x3F800000U}},

      // NORMPACKED32 (`2`): XYZ signed 10-bit (3.0f bias) + W unsigned 2-bit (1.0f bias) in w3!
      {.name = "normpacked32_min_zero_max_w3",
       .type = XenonD3dType::kNormPacked32,
       .src = {k_poison0, k_poison1, k_poison2,
               (3U << 30U) | (0x1FFU << 20U) | (0U << 10U) | 0x200U},
       .explicit_expected = {0x403FFE00U, 0x40400000U, 0x404001FFU, 0x3F800003U}},
      {.name = "normpacked32_neg1_mid_w0",
       .type = XenonD3dType::kNormPacked32,
       .src = {k_poison0, k_poison1, k_poison2,
               (0U << 30U) | (0x100U << 20U) | (0x300U << 10U) | 0x3FFU},
       .explicit_expected = {0x403FFFFFU, 0x403FFF00U, 0x40400100U, 0x3F800000U}},

      // FLOAT16_2 (`3`): w3 BE fp16 halfwords -> {f0, f1, 0.0f, 1.0f}
      {.name = "float16_2_neg_max_pos_half",
       .type = XenonD3dType::kFloat16_2,
       .src = {k_poison0, k_poison1, k_poison2, 0xFBFF3800U},
       .explicit_expected = {std::bit_cast<std::uint32_t>(-65504.0F),
                             std::bit_cast<std::uint32_t>(0.5F), 0x00000000U, 0x3F800000U}},
      {.name = "float16_2_neg_zero_pos_max",
       .type = XenonD3dType::kFloat16_2,
       .src = {k_poison0, k_poison1, k_poison2, 0x80007BFFU},
       .explicit_expected = {0x80000000U, std::bit_cast<std::uint32_t>(65504.0F), 0x00000000U,
                             0x3F800000U}},

      // SHORT4 (`4`): w2..w3 BE signed halfwords with 3.0f (0x40400000) bias!
      {.name = "short4_full_range_w2_w3",
       .type = XenonD3dType::kShort4,
       .src = {k_poison0, k_poison1, 0x8000C000U, 0x00007FFFU},
       .explicit_expected = {0x403F8000U, 0x403FC000U, 0x40400000U, 0x40407FFFU}},

      // FLOAT16_4 (`5`): w2..w3 BE fp16 halfwords!
      {.name = "float16_4_w2_w3",
       .type = XenonD3dType::kFloat16_4,
       .src = {k_poison0, k_poison1, 0xBC000000U, 0x38007BFFU},
       .explicit_expected = {std::bit_cast<std::uint32_t>(-1.0F), 0x00000000U,
                             std::bit_cast<std::uint32_t>(0.5F),
                             std::bit_cast<std::uint32_t>(65504.0F)}},

      // USHORT4 (`6`): w2..w3 BE unsigned halfwords with 1.0f (0x3F800000) bias (NOT 3.0f)!
      {.name = "ushort4_zero_mid_max_w2_w3",
       .type = XenonD3dType::kUShort4,
       .src = {k_poison0, k_poison1, 0x00000001U, 0x8000FFFFU},
       .explicit_expected = {0x3F800000U, 0x3F800001U, 0x3F808000U, 0x3F80FFFFU}},

      // UINT_2_10_10_10 (`7`): w3 unsigned 10:10:10:2 with 1.0f (0x3F800000) bias!
      {.name = "uint2101010_zero_mid_max",
       .type = XenonD3dType::kUint2101010,
       .src = {k_poison0, k_poison1, k_poison2,
               (2U << 30U) | (0x3FFU << 20U) | (0x200U << 10U) | 0U},
       .explicit_expected = {0x3F800000U, 0x3F800200U, 0x3F8003FFU, 0x3F800002U}},

      // USHORT2 (`kUShort2Extended` / HIR `PackType::kUShort2`): w3 BE u16 -> {u0, u1, 0.0f, 1.0f}
      {.name = "ushort2_zero_max_w3",
       .type = XenonD3dType::kUShort2Extended,
       .src = {k_poison0, k_poison1, k_poison2, 0x0000FFFFU},
       .explicit_expected = {0x3F800000U, 0x3F80FFFFU, 0x00000000U, 0x3F800000U}},
      {.name = "ushort2_mid_lanes_w3",
       .type = XenonD3dType::kUShort2Extended,
       .src = {k_poison0, k_poison1, k_poison2, 0x80001234U},
       .explicit_expected = {0x3F808000U, 0x3F801234U, 0x00000000U, 0x3F800000U}},
  };

  for (const bool tier2_opt : {false, true}) {
    for (const std::uint32_t vscr_init : {vscr_non_java_mask, 0U}) {
      for (const auto& uc : unpack_cases) {
        const auto dt_raw = static_cast<std::uint32_t>(uc.type);
        const std::array<std::uint32_t, 4> ref_out = RefVupkd3d128(uc.src, dt_raw);
        CHECK(ref_out == uc.explicit_expected);

        const DualTierEntry& entry = (uc.type == XenonD3dType::kUShort2Extended)
                                         ? ushort2_unpack_entry
                                         : unpack_entries[dt_raw];
        const std::uint32_t pc = tier2_opt ? entry.tier2_pc : entry.tier1_pc;

        INFO("vupkd3d128 tier2_opt=" << tier2_opt << " vscr=0x" << std::hex << vscr_init
                                     << " case=" << uc.name);
        PPCContext ctx = fx.MakeCtx();
        ctx.vscr = vscr_init;
        ctx.v[98] = MakeVrWords(uc.src);
        ctx.v[104] = MakeVrWords({0x11111111U, 0x22222222U, 0x33333333U, 0x44444444U});

        REQUIRE(fx.backend.Execute(&ctx, pc));
        CHECK(ReadVrWords(ctx.v[104]) == ref_out);
      }
    }
  }

  // ---- Part B: Directional `vpkd3d128` (raw 3.0f-biased / float lanes -> exact packed hex) ----
  struct PackCase {
    const char* name;
    XenonD3dType type;
    std::array<std::uint32_t, 4> src;
    std::array<std::uint32_t, 4> explicit_expected;
  };

  const std::vector<PackCase> pack_cases = {
      // D3DCOLOR (`0`): 3.0f-biased RGBA -> ARGB8888 in w3; 1.0f-biased input clamps to 0!
      {.name = "d3dcolor_3f_bias_mid_max",
       .type = XenonD3dType::kD3dColor,
       .src = {0x40400012U, 0x40400080U, 0x404000FEU, 0x404000FFU},
       .explicit_expected = {0U, 0U, 0U, 0xFF1280FEU}},
      {.name = "d3dcolor_1f_bias_underflows_and_nan_overflow",
       .type = XenonD3dType::kD3dColor,
       .src = {0x3F8000FFU, k_f32_pos_qnan_bits, std::bit_cast<std::uint32_t>(-5.0F),
               std::bit_cast<std::uint32_t>(100.0F)},
       .explicit_expected = {0U, 0U, 0U, 0xFF000000U}},

      // SHORT2 (`1`): 3.0f-biased signed 16-bit -> BE halfwords in w3
      {.name = "short2_neg_max_in_w3",
       .type = XenonD3dType::kShort2,
       .src = {0x403F8000U, 0x40407FFFU, 0x40401234U, 0x40405678U},
       .explicit_expected = {0U, 0U, 0U, 0x80007FFFU}},
      {.name = "short2_overflow_and_snan_clamp",
       .type = XenonD3dType::kShort2,
       .src = {k_f32_pos_snan_bits, k_f32_pos_inf_bits, 0U, 0U},
       .explicit_expected = {0U, 0U, 0U, 0x80007FFFU}},

      // NORMPACKED32 (`2`): 3.0f-biased signed 10-bit XYZ + 3.0f-biased unsigned 2-bit W in w3
      {.name = "normpacked32_neg_zero_max_w2",
       .type = XenonD3dType::kNormPacked32,
       .src = {0x403FFE00U, 0x40400000U, 0x404001FFU, 0x40400002U},
       .explicit_expected = {0U, 0U, 0U, (2U << 30U) | (0x1FFU << 20U) | (0U << 10U) | 0x200U}},
      {.name = "normpacked32_clamps_under_over_nan",
       .type = XenonD3dType::kNormPacked32,
       .src = {k_f32_neg_snan_bits, k_f32_pos_inf_bits, 0x403FFFFFU, 0x3F800003U},
       .explicit_expected = {0U, 0U, 0U, (0U << 30U) | (0x3FFU << 20U) | (0x1FFU << 10U) | 0x200U}},

      // FLOAT16_2 (`3`): IEEE f32 -> Xenon saturated BE fp16 in w3 (±65504.0f, NaN -> 0)
      {.name = "float16_2_saturate_and_nan",
       .type = XenonD3dType::kFloat16_2,
       .src = {std::bit_cast<std::uint32_t>(100000.0F), k_f32_pos_qnan_bits,
               std::bit_cast<std::uint32_t>(1.0F), std::bit_cast<std::uint32_t>(2.0F)},
       .explicit_expected = {0U, 0U, 0U, 0x7BFF0000U}},

      // SHORT4 (`4`): 3.0f-biased signed 16-bit -> BE halfwords in w2..w3
      {.name = "short4_neg_zero_mid_max_w2_w3",
       .type = XenonD3dType::kShort4,
       .src = {0x403F8000U, 0x403FFFFFU, 0x40400000U, 0x40407FFFU},
       .explicit_expected = {0U, 0U, 0x8000FFFFU, 0x00007FFFU}},

      // FLOAT16_4 (`5`): IEEE f32 -> Xenon saturated BE fp16 in w2..w3
      {.name = "float16_4_saturate_neg_pos_w2_w3",
       .type = XenonD3dType::kFloat16_4,
       .src = {std::bit_cast<std::uint32_t>(-100000.0F), std::bit_cast<std::uint32_t>(-0.5F),
               std::bit_cast<std::uint32_t>(0.5F), std::bit_cast<std::uint32_t>(100000.0F)},
       .explicit_expected = {0U, 0U, 0xFBFFB800U, 0x38007BFFU}},

      // USHORT4 (`6`): 3.0f-biased unsigned 16-bit -> BE halfwords in w2..w3 (1.0f clamps to 0!)
      {.name = "ushort4_3f_bias_and_1f_underflow",
       .type = XenonD3dType::kUShort4,
       .src = {0x3F80FFFFU, 0x40400001U, 0x40408000U, 0x4040FFFFU},
       .explicit_expected = {0U, 0U, 0x00000001U, 0x8000FFFFU}},

      // UINT_2_10_10_10 (`7`): 3.0f-biased unsigned 10:10:10:2 in w3
      {.name = "uint2101010_3f_bias_and_clamps",
       .type = XenonD3dType::kUint2101010,
       .src = {0x3F8003FFU, 0x40400200U, 0x404003FFU, std::bit_cast<std::uint32_t>(10.0F)},
       .explicit_expected = {0U, 0U, 0U, (3U << 30U) | (0x3FFU << 20U) | (0x200U << 10U) | 0U}},

      // USHORT2 (`kUShort2Extended` / HIR `PackType::kUShort2`): 3.0f-biased u16 in w3
      {.name = "ushort2_3f_bias_mid_max",
       .type = XenonD3dType::kUShort2Extended,
       .src = {0x40408000U, 0x4040FFFFU, 0x40401234U, 0x40405678U},
       .explicit_expected = {0U, 0U, 0U, 0x8000FFFFU}},
      {.name = "ushort2_1f_bias_clamps_zero",
       .type = XenonD3dType::kUShort2Extended,
       .src = {0x3F80FFFFU, k_f32_neg_qnan_bits, 0U, 0U},
       .explicit_expected = {0U, 0U, 0U, 0x00000000U}},
  };

  for (const bool tier2_opt : {false, true}) {
    for (const auto& pc_case : pack_cases) {
      const auto dt_raw = static_cast<std::uint32_t>(pc_case.type);
      const std::array<std::uint32_t, 4> ref_out = RefVpkd3d128(pc_case.src, dt_raw);
      CHECK(ref_out == pc_case.explicit_expected);

      const DualTierEntry& entry = (pc_case.type == XenonD3dType::kUShort2Extended)
                                       ? ushort2_pack_entry
                                       : pack_clear_entries[dt_raw];
      const std::uint32_t pc = tier2_opt ? entry.tier2_pc : entry.tier1_pc;

      INFO("vpkd3d128 tier2_opt=" << tier2_opt << " case=" << pc_case.name);
      PPCContext ctx = fx.MakeCtx();
      ctx.vscr = vscr_non_java_mask;
      ctx.v[98] = MakeVrWords(pc_case.src);
      ctx.v[104] = MakeVrWords({0xAAAAAAAAU, 0xBBBBBBBBU, 0xCCCCCCCCU, 0xDDDDDDDDU});

      REQUIRE(fx.backend.Execute(&ctx, pc));
      CHECK(ReadVrWords(ctx.v[104]) == ref_out);
    }
  }

  // ---- Part C: `vpkd3d128` `d3d_pack` clear-vs-merge & `d3d_rot` (`0..3`) word placement ----
  constexpr std::array<std::uint32_t, 4> k_prev_vd = {0x11111111U, 0x22222222U, 0x33333333U,
                                                      0x44444444U};
  for (const XenonD3dType rot_type : {XenonD3dType::kD3dColor, XenonD3dType::kShort4}) {
    const auto dt_raw = static_cast<std::uint32_t>(rot_type);
    const std::array<std::uint32_t, 4> rot_src =
        (rot_type == XenonD3dType::kD3dColor)
            ? std::array<std::uint32_t, 4>{0x40400011U, 0x40400022U, 0x40400033U, 0x40400044U}
            : std::array<std::uint32_t, 4>{0x403F8000U, 0x403FFFFFU, 0x40400001U, 0x40407FFFU};

    for (const std::uint32_t pack_mode : {0U, 2U}) {
      for (std::uint32_t rot = 0U; rot < 4U; ++rot) {
        const std::array<std::uint32_t, 2> prog = {
            EncVpkd3d128(12U, 6U, dt_raw, pack_mode, rot),
            k_ppc_blr,
        };
        const DualTierEntry entry = fx.CompilePpcBothTiers(prog, "oracle_vpkd3d128_merge_rot");
        const std::array<std::uint32_t, 4> ref_out =
            RefVpkd3d128(rot_src, dt_raw, k_prev_vd, pack_mode, rot);

        for (const bool tier2_opt : {false, true}) {
          INFO("vpkd3d128 merge/rot tier2_opt=" << tier2_opt << " dt=" << dt_raw
                                                << " pack_mode=" << pack_mode << " rot=" << rot);
          PPCContext ctx = fx.MakeCtx();
          ctx.vscr = vscr_non_java_mask;
          ctx.v[6] = MakeVrWords(rot_src);
          ctx.v[12] = MakeVrWords(k_prev_vd);
          REQUIRE(fx.backend.Execute(&ctx, tier2_opt ? entry.tier2_pc : entry.tier1_pc));
          CHECK(ReadVrWords(ctx.v[12]) == ref_out);
        }
      }
    }
  }
}
