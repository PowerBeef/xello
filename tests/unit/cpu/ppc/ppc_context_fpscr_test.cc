// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/ppc/module_info.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/cpu/ppc/ppc_fpscr.h"

#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>

namespace xello::cpu::ppc {
namespace {

TEST_CASE("PPC module_info returns canonical name", "[ppc]") {
  REQUIRE(ModuleName() == "xello-cpu-ppc");
}

TEST_CASE("PPCContext alignment, cache-line isolation, and type-safe offsets", "[ppc][context]") {
  REQUIRE(alignof(Vec128) == 16U);
  REQUIRE(sizeof(Vec128) == 16U);
  REQUIRE(alignof(PPCContext) == 128U);

  auto ctx = std::make_unique<PPCContext>();
  REQUIRE((reinterpret_cast<std::uintptr_t>(ctx.get()) % 128U) == 0U);
  REQUIRE((reinterpret_cast<std::uintptr_t>(&ctx->reserve_addr) % 128U) == 0U);
  REQUIRE((reinterpret_cast<std::uintptr_t>(ctx->f) % 128U) == 0U);
  REQUIRE((reinterpret_cast<std::uintptr_t>(ctx->v) % 128U) == 0U);

  // Verify every constexpr offset helper matches actual member offsets.
  for (std::uint32_t i = 0U; i < num_gprs; ++i) {
    REQUIRE(OffsetOfGpr(i) == offsetof(PPCContext, r) + (i * sizeof(std::uint64_t)));
  }
  for (std::uint32_t i = 0U; i < num_fprs; ++i) {
    REQUIRE(OffsetOfFpr(i) == offsetof(PPCContext, f) + (i * sizeof(double)));
  }
  for (std::uint32_t i = 0U; i < num_vrs; ++i) {
    REQUIRE(OffsetOfVr(i) == offsetof(PPCContext, v) + (i * sizeof(Vec128)));
  }
  for (std::uint32_t i = 0U; i < num_cr_fields; ++i) {
    REQUIRE(OffsetOfCrField(i) == offsetof(PPCContext, cr_fields) + (i * sizeof(std::uint32_t)));
  }

  REQUIRE(OffsetOfLr() == offsetof(PPCContext, lr));
  REQUIRE(OffsetOfCtr() == offsetof(PPCContext, ctr));
  REQUIRE(OffsetOfXerSo() == offsetof(PPCContext, xer_so));
  REQUIRE(OffsetOfXerOv() == offsetof(PPCContext, xer_ov));
  REQUIRE(OffsetOfXerCa() == offsetof(PPCContext, xer_ca));
  REQUIRE(OffsetOfXerByteCount() == offsetof(PPCContext, xer_byte_count));
  REQUIRE(OffsetOfMsr() == offsetof(PPCContext, msr));
  REQUIRE(OffsetOfFpscr() == offsetof(PPCContext, fpscr));
  REQUIRE(OffsetOfVscr() == offsetof(PPCContext, vscr));
  REQUIRE(OffsetOfThreadId() == offsetof(PPCContext, thread_id));
  REQUIRE(OffsetOfScratchU32() == offsetof(PPCContext, scratch_u32));
  REQUIRE(OffsetOfScratchU64() == offsetof(PPCContext, scratch_u64));
  REQUIRE(OffsetOfVirtualMembase() == offsetof(PPCContext, virtual_membase));
  REQUIRE(OffsetOfPhysicalMembase() == offsetof(PPCContext, physical_membase));
  REQUIRE(OffsetOfDirtyTableBase() == offsetof(PPCContext, dirty_table_base));
  REQUIRE(OffsetOfKernelState() == offsetof(PPCContext, kernel_state));
  REQUIRE(OffsetOfThreadState() == offsetof(PPCContext, thread_state));
  REQUIRE(OffsetOfHostReturnLr() == offsetof(PPCContext, host_return_lr));
  REQUIRE(OffsetOfReserveAddr() == offsetof(PPCContext, reserve_addr));
  REQUIRE(OffsetOfReserveValue() == offsetof(PPCContext, reserve_value));
  REQUIRE(OffsetOfReserveSize() == offsetof(PPCContext, reserve_size));
  REQUIRE(OffsetOfReserveActive() == offsetof(PPCContext, reserve_active));
  REQUIRE(OffsetOfReserveGranulePtr() == offsetof(PPCContext, reserve_granule_ptr));

  // Verify Vec128 union aliasing across element widths.
  ctx->v[127].u32[0] = 0x11223344U;
  ctx->v[127].u32[1] = 0x55667788U;
  REQUIRE(ctx->v[127].u64[0] == 0x5566778811223344ULL);
  REQUIRE(ctx->v[127].u16[0] == 0x3344U);
  REQUIRE(ctx->v[127].u8[0] == 0x44U);
  ctx->v[0].f32[3] = 2.5F;
  REQUIRE(ctx->v[0].f32[3] == 2.5F);
}

TEST_CASE("PPCContext XER and CR pack/unpack helpers", "[ppc][context]") {
  PPCContext ctx{};

  // XER round-trip.
  const std::uint32_t xer_in = xer_so_bit | xer_ca_bit | 0x5AU;
  ctx.SetXer(xer_in);
  REQUIRE(ctx.xer_so == 1U);
  REQUIRE(ctx.xer_ov == 0U);
  REQUIRE(ctx.xer_ca == 1U);
  REQUIRE(ctx.xer_byte_count == 0x5AU);
  REQUIRE(ctx.GetXer() == xer_in);

  ctx.SetXer(xer_ov_bit | 0x7FU);
  REQUIRE(ctx.xer_so == 0U);
  REQUIRE(ctx.xer_ov == 1U);
  REQUIRE(ctx.xer_ca == 0U);
  REQUIRE(ctx.xer_byte_count == 0x7FU);
  REQUIRE(ctx.GetXer() == (xer_ov_bit | 0x7FU));

  // CR round-trip across all 8 fields and all 32 bits.
  ctx.SetCr(0x8421F0A5U);
  REQUIRE(ctx.GetCr() == 0x8421F0A5U);
  REQUIRE(ctx.GetCrField(0U) == 0x8U);
  REQUIRE(ctx.GetCrField(1U) == 0x4U);
  REQUIRE(ctx.GetCrField(2U) == 0x2U);
  REQUIRE(ctx.GetCrField(3U) == 0x1U);
  REQUIRE(ctx.GetCrField(4U) == 0xFU);
  REQUIRE(ctx.GetCrField(5U) == 0x0U);
  REQUIRE(ctx.GetCrField(6U) == 0xAU);
  REQUIRE(ctx.GetCrField(7U) == 0x5U);
  REQUIRE(ctx.GetCrField(8U) == 0U);  // OOB safe

  // CR0 = 0x8 (LT=1), CR1 = 0x4 (GT=1), CR2 = 0x2 (EQ=1), CR3 = 0x1 (SO=1).
  REQUIRE(ctx.GetCrBit(0U));
  REQUIRE_FALSE(ctx.GetCrBit(1U));
  REQUIRE(ctx.GetCrBit(5U));
  REQUIRE(ctx.GetCrBit(10U));
  REQUIRE(ctx.GetCrBit(15U));
  REQUIRE_FALSE(ctx.GetCrBit(32U));  // OOB safe

  ctx.SetCrBit(1U, true);
  REQUIRE(ctx.GetCrBit(1U));
  REQUIRE(ctx.GetCrField(0U) == (cr_lt_mask | cr_gt_mask));
  ctx.SetCrBit(0U, false);
  REQUIRE_FALSE(ctx.GetCrBit(0U));
  REQUIRE(ctx.GetCrField(0U) == cr_gt_mask);
  ctx.SetCrField(5U, 0xFFU);
  REQUIRE(ctx.GetCrField(5U) == 0xFU);
  ctx.SetCrField(9U, 0xFU);  // OOB no-op
  ctx.SetCrBit(99U, true);   // OOB no-op
}

TEST_CASE("PPCFPSCR rounding mapping, InitHost, and live ARM64 FPCR verification", "[ppc][fpscr]") {
  const std::uint64_t original_fpcr = PPCFPSCR::ReadHostFpcr();
  struct RestoreGuard {
    std::uint64_t fpcr;
    ~RestoreGuard() { PPCFPSCR::WriteHostFpcr(fpcr); }
  } restore_guard{original_fpcr};

  // Pure constexpr rounding mode round-trips.
  REQUIRE(PPCFPSCR::Arm64FpcrToRoundingMode(PPCFPSCR::RoundingModeToArm64Fpcr(
              PpcRoundingMode::kNearest)) == PpcRoundingMode::kNearest);
  REQUIRE(PPCFPSCR::Arm64FpcrToRoundingMode(PPCFPSCR::RoundingModeToArm64Fpcr(
              PpcRoundingMode::kTowardZero)) == PpcRoundingMode::kTowardZero);
  REQUIRE(PPCFPSCR::Arm64FpcrToRoundingMode(PPCFPSCR::RoundingModeToArm64Fpcr(
              PpcRoundingMode::kTowardPosInf)) == PpcRoundingMode::kTowardPosInf);
  REQUIRE(PPCFPSCR::Arm64FpcrToRoundingMode(PPCFPSCR::RoundingModeToArm64Fpcr(
              PpcRoundingMode::kTowardNegInf)) == PpcRoundingMode::kTowardNegInf);

  // Live hardware FPCR update across all 4 rounding modes and NI flag.
  PPCFPSCR fpscr{};
  for (const PpcRoundingMode mode :
       {PpcRoundingMode::kNearest, PpcRoundingMode::kTowardZero, PpcRoundingMode::kTowardPosInf,
        PpcRoundingMode::kTowardNegInf}) {
    fpscr.SetRoundingMode(mode);
    fpscr.SetNonIeeeMode(false);
    REQUIRE(fpscr.RoundingMode() == mode);
    REQUIRE_FALSE(fpscr.NonIeeeMode());

    fpscr.InitHost();
    const std::uint64_t live = PPCFPSCR::ReadHostFpcr();
    REQUIRE(PPCFPSCR::Arm64FpcrToRoundingMode(live) == mode);
    REQUIRE((live & arm64_fpcr_dn_bit) != 0U);
    REQUIRE((live & arm64_fpcr_fz_bit) == 0U);
    REQUIRE((live & arm64_fpcr_trap_mask) == 0U);
  }

  // Non-IEEE scalar mode enables FZ on hardware FPCR.
  fpscr.SetRoundingMode(PpcRoundingMode::kNearest);
  fpscr.SetNonIeeeMode(true);
  REQUIRE(fpscr.NonIeeeMode());
  fpscr.InitHost();
  const std::uint64_t live_ni = PPCFPSCR::ReadHostFpcr();
  REQUIRE((live_ni & arm64_fpcr_fz_bit) != 0U);
  REQUIRE((live_ni & arm64_fpcr_dn_bit) != 0U);

  // Calling InitHost again with identical state takes the no-op fast path cleanly.
  fpscr.InitHost();
  REQUIRE(PPCFPSCR::ReadHostFpcr() == live_ni);
}

TEST_CASE("ScopedVmxFpcr switches ARM64 FPCR for VMX128 and restores scalar IEEE FPCR",
          "[ppc][fpscr]") {
  const std::uint64_t original_fpcr = PPCFPSCR::ReadHostFpcr();
  struct RestoreGuard {
    std::uint64_t fpcr;
    ~RestoreGuard() { PPCFPSCR::WriteHostFpcr(fpcr); }
  } restore_guard{original_fpcr};

  // Establish scalar IEEE FPCR with RZ rounding and FZ=0.
  PPCFPSCR scalar{};
  scalar.SetRoundingMode(PpcRoundingMode::kTowardZero);
  scalar.SetNonIeeeMode(false);
  scalar.InitHost();
  const std::uint64_t scalar_fpcr = PPCFPSCR::ReadHostFpcr();
  REQUIRE(PPCFPSCR::Arm64FpcrToRoundingMode(scalar_fpcr) == PpcRoundingMode::kTowardZero);
  REQUIRE((scalar_fpcr & arm64_fpcr_fz_bit) == 0U);

  // 1. Default Non-Java VMX128 scope (uses FEAT_AFP AH/FIZ on M4/M5/M6 when available).
  {
    ScopedVmxFpcr guard(vscr_non_java_mask);
    REQUIRE(guard.saved_fpcr() == scalar_fpcr);
    REQUIRE(guard.used_feat_afp() == PPCFPSCR::HostSupportsFeatAfp());

    const std::uint64_t vmx_live = PPCFPSCR::ReadHostFpcr();
    REQUIRE(PPCFPSCR::Arm64FpcrToRoundingMode(vmx_live) == PpcRoundingMode::kNearest);
    REQUIRE((vmx_live & arm64_fpcr_fz_bit) != 0U);
    REQUIRE((vmx_live & arm64_fpcr_dn_bit) != 0U);
    if (guard.used_feat_afp()) {
      REQUIRE((vmx_live & arm64_fpcr_ah_bit) != 0U);
      REQUIRE((vmx_live & arm64_fpcr_fiz_bit) != 0U);
    }

    // Verify hardware flush-to-zero behavior on a subnormal single-precision float.
    volatile float subnormal = std::numeric_limits<float>::denorm_min();
    volatile float one = 1.0F;
    volatile float flushed = subnormal * one;
    REQUIRE(flushed == 0.0F);
  }
  REQUIRE(PPCFPSCR::ReadHostFpcr() == scalar_fpcr);

  // 2. Explicit M3 (Apple9) fallback path with FEAT_AFP disabled.
  {
    ScopedVmxFpcr guard(vscr_non_java_mask, /*force_disable_afp=*/true);
    REQUIRE_FALSE(guard.used_feat_afp());
    const std::uint64_t vmx_fallback = PPCFPSCR::ReadHostFpcr();
    REQUIRE((vmx_fallback & arm64_fpcr_fz_bit) != 0U);
    REQUIRE((vmx_fallback & arm64_fpcr_dn_bit) != 0U);
    REQUIRE((vmx_fallback & arm64_fpcr_ah_bit) == 0U);
    REQUIRE((vmx_fallback & arm64_fpcr_fiz_bit) == 0U);
  }
  REQUIRE(PPCFPSCR::ReadHostFpcr() == scalar_fpcr);

  // 3. Java (IEEE) VMX mode (VSCR.NJ == 0) keeps FZ=0, AH=0, FIZ=0, RMode=RN.
  {
    ScopedVmxFpcr guard(0U);
    REQUIRE_FALSE(guard.used_feat_afp());
    const std::uint64_t vmx_java = PPCFPSCR::ReadHostFpcr();
    REQUIRE(PPCFPSCR::Arm64FpcrToRoundingMode(vmx_java) == PpcRoundingMode::kNearest);
    REQUIRE((vmx_java & arm64_fpcr_fz_bit) == 0U);
    REQUIRE((vmx_java & arm64_fpcr_ah_bit) == 0U);
  }
  REQUIRE(PPCFPSCR::ReadHostFpcr() == scalar_fpcr);
}

}  // namespace
}  // namespace xello::cpu::ppc
