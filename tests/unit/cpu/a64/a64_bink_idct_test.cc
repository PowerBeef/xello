// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/cpu/ppc/ppc_decoder.h"
#include "xello/cpu/ppc/ppc_frontend.h"
#include "xello/memory/memory.h"

#include "../equivalence_classes.h"

#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace {

using namespace xello::cpu::a64;
using namespace xello::cpu::hir;
using namespace xello::cpu::oracle;
using namespace xello::cpu::ppc;
using namespace xello::memory;

constexpr std::uint32_t k_ppc_blr = 0x4E800020U;

// ============================================================================
// Clean-Room PowerPC / AltiVec / VMX128 Encoders
// ============================================================================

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

constexpr std::uint32_t EncBc(std::uint32_t bo, std::uint32_t bi, std::int32_t rel_bytes) noexcept {
  return (16U << 26U) | ((bo & 0x1FU) << 21U) | ((bi & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(rel_bytes) & 0xFFFCU);
}

constexpr std::uint32_t EncRlwinm(std::uint32_t ra, std::uint32_t rs, std::uint32_t sh,
                                  std::uint32_t mb, std::uint32_t me, bool rc = false) noexcept {
  return (21U << 26U) | ((rs & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | ((sh & 0x1FU) << 11U) |
         ((mb & 0x1FU) << 6U) | ((me & 0x1FU) << 1U) | (rc ? 1U : 0U);
}

constexpr std::uint32_t EncRldicl(std::uint32_t ra, std::uint32_t rs, std::uint32_t sh,
                                  std::uint32_t mb) noexcept {
  const std::uint32_t sh_lo = sh & 0x1FU;
  const std::uint32_t sh_hi = (sh >> 5U) & 1U;
  const std::uint32_t mb_enc = ((mb & 0x1FU) << 1U) | ((mb >> 5U) & 1U);
  return (30U << 26U) | ((rs & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | (sh_lo << 11U) |
         (mb_enc << 5U) | (0U << 2U) | (sh_hi << 1U);
}

constexpr std::uint32_t EncRldicr(std::uint32_t ra, std::uint32_t rs, std::uint32_t sh,
                                  std::uint32_t me) noexcept {
  const std::uint32_t sh_lo = sh & 0x1FU;
  const std::uint32_t sh_hi = (sh >> 5U) & 1U;
  const std::uint32_t me_enc = ((me & 0x1FU) << 1U) | ((me >> 5U) & 1U);
  return (30U << 26U) | ((rs & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | (sh_lo << 11U) |
         (me_enc << 5U) | (1U << 2U) | (sh_hi << 1U);
}

// AltiVec VX-form (primary 4)
constexpr std::uint32_t EncVx(std::uint32_t vd, std::uint32_t va, std::uint32_t vb,
                              std::uint32_t xo) noexcept {
  return (4U << 26U) | ((vd & 0x1FU) << 21U) | ((va & 0x1FU) << 16U) | ((vb & 0x1FU) << 11U) |
         (xo & 0x7FFU);
}

// AltiVec VA-form (primary 4)
constexpr std::uint32_t EncVa(std::uint32_t vd, std::uint32_t va, std::uint32_t vb,
                              std::uint32_t vc, std::uint32_t xo) noexcept {
  return (4U << 26U) | ((vd & 0x1FU) << 21U) | ((va & 0x1FU) << 16U) | ((vb & 0x1FU) << 11U) |
         ((vc & 0x1FU) << 6U) | (xo & 0x3FU);
}

// VMX128 register field helpers
constexpr std::uint32_t EncVd128(std::uint32_t vd) noexcept {
  return ((vd & 0x1FU) << 21U) | ((vd & 0x60U) >> 3U);
}

constexpr std::uint32_t EncVa128(std::uint32_t va) noexcept {
  return ((va & 0x1FU) << 16U) | (va & 0x20U) | ((va & 0x40U) << 4U);
}

constexpr std::uint32_t EncVb128(std::uint32_t vb) noexcept {
  return ((vb & 0x1FU) << 11U) | ((vb & 0x60U) >> 5U);
}

// VMX128 Load/Store (primary 4, slot in 0..31)
constexpr std::uint32_t EncVmx128Ls(std::uint32_t slot, std::uint32_t vd, std::uint32_t ra,
                                    std::uint32_t rb) noexcept {
  return (4U << 26U) | EncVd128(vd) | ((ra & 0x1FU) << 16U) | ((rb & 0x1FU) << 11U) |
         ((slot & 0x1FU) << 6U) | 0x03U;
}

// VMX128 Primary-5 ALU (`idx = (slot4 << 1) | bit4`)
constexpr std::uint32_t EncVmx128Op5(std::uint32_t idx5, std::uint32_t vd, std::uint32_t va,
                                     std::uint32_t vb) noexcept {
  const std::uint32_t slot4 = (idx5 >> 1U) & 0xFU;
  const std::uint32_t bit4 = idx5 & 1U;
  return (5U << 26U) | EncVd128(vd) | EncVa128(va) | EncVb128(vb) | (slot4 << 6U) | (bit4 << 4U);
}

// VMX128 Primary-6 VX128_3 (`slot` in 0..31, bits [5:4] == 0b11)
constexpr std::uint32_t EncVmx128Op6Vx3(std::uint32_t slot, std::uint32_t vd, std::uint32_t vb,
                                        std::uint32_t uimm = 0U) noexcept {
  return (6U << 26U) | EncVd128(vd) | ((uimm & 0x1FU) << 16U) | EncVb128(vb) |
         ((slot & 0x1FU) << 6U) | 0x30U;
}

// Mnemonic wrappers
constexpr std::uint32_t PpcLi(std::uint32_t rd, std::int32_t simm) noexcept {
  return EncD(14U, rd, 0U, simm);
}
constexpr std::uint32_t PpcAddi(std::uint32_t rd, std::uint32_t ra, std::int32_t simm) noexcept {
  return EncD(14U, rd, ra, simm);
}
constexpr std::uint32_t PpcAddicDot(std::uint32_t rd, std::uint32_t ra,
                                    std::int32_t simm) noexcept {
  return EncD(13U, rd, ra, simm);
}
constexpr std::uint32_t PpcAdd(std::uint32_t rd, std::uint32_t ra, std::uint32_t rb) noexcept {
  return EncX(31U, rd, ra, rb, 266U);
}
constexpr std::uint32_t PpcSubf(std::uint32_t rd, std::uint32_t ra, std::uint32_t rb) noexcept {
  return EncX(31U, rd, ra, rb, 40U);
}
constexpr std::uint32_t PpcNeg(std::uint32_t rd, std::uint32_t ra) noexcept {
  return EncX(31U, rd, ra, 0U, 104U);
}
constexpr std::uint32_t PpcMullw(std::uint32_t rd, std::uint32_t ra, std::uint32_t rb) noexcept {
  return EncX(31U, rd, ra, rb, 235U);
}
constexpr std::uint32_t PpcXor(std::uint32_t ra, std::uint32_t rs, std::uint32_t rb) noexcept {
  return EncX(31U, rs, ra, rb, 316U);
}
constexpr std::uint32_t PpcExtsh(std::uint32_t ra, std::uint32_t rs) noexcept {
  return EncX(31U, rs, ra, 0U, 922U);
}
constexpr std::uint32_t PpcSrawi(std::uint32_t ra, std::uint32_t rs, std::uint32_t sh) noexcept {
  return EncX(31U, rs, ra, sh, 824U);
}
constexpr std::uint32_t PpcLhz(std::uint32_t rd, std::int32_t disp, std::uint32_t ra) noexcept {
  return EncD(40U, rd, ra, disp);
}
constexpr std::uint32_t PpcStw(std::uint32_t rs, std::int32_t disp, std::uint32_t ra) noexcept {
  return EncD(36U, rs, ra, disp);
}
constexpr std::uint32_t PpcLbzx(std::uint32_t rd, std::uint32_t ra, std::uint32_t rb) noexcept {
  return EncX(31U, rd, ra, rb, 87U);
}
constexpr std::uint32_t PpcSthx(std::uint32_t rs, std::uint32_t ra, std::uint32_t rb) noexcept {
  return EncX(31U, rs, ra, rb, 407U);
}

constexpr std::uint32_t PpcLvx(std::uint32_t vd, std::uint32_t ra, std::uint32_t rb) noexcept {
  return EncX(31U, vd, ra, rb, 103U);
}
constexpr std::uint32_t PpcStvx(std::uint32_t vs, std::uint32_t ra, std::uint32_t rb) noexcept {
  return EncX(31U, vs, ra, rb, 231U);
}
constexpr std::uint32_t PpcStvewx(std::uint32_t vs, std::uint32_t ra, std::uint32_t rb) noexcept {
  return EncX(31U, vs, ra, rb, 199U);
}

constexpr std::uint32_t PpcVspltisb(std::uint32_t vd, std::int32_t simm5) noexcept {
  return EncVx(vd, static_cast<std::uint32_t>(simm5) & 0x1FU, 0U, 780U);
}
constexpr std::uint32_t PpcVspltish(std::uint32_t vd, std::int32_t simm5) noexcept {
  return EncVx(vd, static_cast<std::uint32_t>(simm5) & 0x1FU, 0U, 844U);
}
constexpr std::uint32_t PpcVspltisw(std::uint32_t vd, std::int32_t simm5) noexcept {
  return EncVx(vd, static_cast<std::uint32_t>(simm5) & 0x1FU, 0U, 908U);
}
constexpr std::uint32_t PpcVsplth(std::uint32_t vd, std::uint32_t vb,
                                  std::uint32_t uimm5) noexcept {
  return EncVx(vd, uimm5 & 0x1FU, vb, 588U);
}
constexpr std::uint32_t PpcVupkhsh(std::uint32_t vd, std::uint32_t vb) noexcept {
  return EncVx(vd, 0U, vb, 590U);
}
constexpr std::uint32_t PpcVupklsh(std::uint32_t vd, std::uint32_t vb) noexcept {
  return EncVx(vd, 0U, vb, 718U);
}
constexpr std::uint32_t PpcVcfsx(std::uint32_t vd, std::uint32_t vb, std::uint32_t uimm) noexcept {
  return EncVx(vd, uimm & 0x1FU, vb, 842U);
}
constexpr std::uint32_t PpcVctsxs(std::uint32_t vd, std::uint32_t vb, std::uint32_t uimm) noexcept {
  return EncVx(vd, uimm & 0x1FU, vb, 970U);
}
constexpr std::uint32_t PpcVpkswss(std::uint32_t vd, std::uint32_t va, std::uint32_t vb) noexcept {
  return EncVx(vd, va, vb, 462U);
}
constexpr std::uint32_t PpcVpkshus(std::uint32_t vd, std::uint32_t va, std::uint32_t vb) noexcept {
  return EncVx(vd, va, vb, 270U);
}
constexpr std::uint32_t PpcVaddshs(std::uint32_t vd, std::uint32_t va, std::uint32_t vb) noexcept {
  return EncVx(vd, va, vb, 832U);
}
constexpr std::uint32_t PpcVsubshs(std::uint32_t vd, std::uint32_t va, std::uint32_t vb) noexcept {
  return EncVx(vd, va, vb, 1856U);
}
constexpr std::uint32_t PpcVrlh(std::uint32_t vd, std::uint32_t va, std::uint32_t vb) noexcept {
  return EncVx(vd, va, vb, 68U);
}
constexpr std::uint32_t PpcVsrh(std::uint32_t vd, std::uint32_t va, std::uint32_t vb) noexcept {
  return EncVx(vd, va, vb, 580U);
}
constexpr std::uint32_t PpcVcmpgtuhDot(std::uint32_t vd, std::uint32_t va,
                                       std::uint32_t vb) noexcept {
  return EncVx(vd, va, vb, (1U << 10U) | 582U);
}
constexpr std::uint32_t PpcLvsl(std::uint32_t vd, std::uint32_t ra, std::uint32_t rb) noexcept {
  return EncX(31U, vd, ra, rb, 6U);
}
constexpr std::uint32_t PpcDcbz128(std::uint32_t ra, std::uint32_t rb) noexcept {
  return EncX(31U, 1U, ra, rb, 1014U);
}
constexpr std::uint32_t PpcMfocrf(std::uint32_t rd, std::uint32_t fxm) noexcept {
  return (31U << 26U) | ((rd & 0x1FU) << 21U) | (1U << 20U) | ((fxm & 0xFFU) << 12U) | (19U << 1U);
}
constexpr std::uint32_t PpcVadduhm(std::uint32_t vd, std::uint32_t va, std::uint32_t vb) noexcept {
  return EncVx(vd, va, vb, 64U);
}
constexpr std::uint32_t PpcVsubuhm(std::uint32_t vd, std::uint32_t va, std::uint32_t vb) noexcept {
  return EncVx(vd, va, vb, 1088U);
}
constexpr std::uint32_t PpcVslh(std::uint32_t vd, std::uint32_t va, std::uint32_t vb) noexcept {
  return EncVx(vd, va, vb, 324U);
}
constexpr std::uint32_t PpcVsrah(std::uint32_t vd, std::uint32_t va, std::uint32_t vb) noexcept {
  return EncVx(vd, va, vb, 836U);
}
constexpr std::uint32_t PpcVcmpequh(std::uint32_t vd, std::uint32_t va, std::uint32_t vb) noexcept {
  return EncVx(vd, va, vb, 70U);
}
constexpr std::uint32_t PpcVand(std::uint32_t vd, std::uint32_t va, std::uint32_t vb) noexcept {
  return EncVx(vd, va, vb, 1028U);
}
constexpr std::uint32_t PpcVor(std::uint32_t vd, std::uint32_t va, std::uint32_t vb) noexcept {
  return EncVx(vd, va, vb, 1156U);
}
constexpr std::uint32_t PpcVmrghb(std::uint32_t vd, std::uint32_t va, std::uint32_t vb) noexcept {
  return EncVx(vd, va, vb, 12U);
}
constexpr std::uint32_t PpcVmrglb(std::uint32_t vd, std::uint32_t va, std::uint32_t vb) noexcept {
  return EncVx(vd, va, vb, 268U);
}
constexpr std::uint32_t PpcVmrghh(std::uint32_t vd, std::uint32_t va, std::uint32_t vb) noexcept {
  return EncVx(vd, va, vb, 76U);
}
constexpr std::uint32_t PpcVmrglh(std::uint32_t vd, std::uint32_t va, std::uint32_t vb) noexcept {
  return EncVx(vd, va, vb, 332U);
}
constexpr std::uint32_t PpcVmrghw(std::uint32_t vd, std::uint32_t va, std::uint32_t vb) noexcept {
  return EncVx(vd, va, vb, 140U);
}
constexpr std::uint32_t PpcVmrglw(std::uint32_t vd, std::uint32_t va, std::uint32_t vb) noexcept {
  return EncVx(vd, va, vb, 396U);
}

constexpr std::uint32_t PpcVsel(std::uint32_t vd, std::uint32_t va, std::uint32_t vb,
                                std::uint32_t vc) noexcept {
  return EncVa(vd, va, vb, vc, 42U);
}
constexpr std::uint32_t PpcVperm(std::uint32_t vd, std::uint32_t va, std::uint32_t vb,
                                 std::uint32_t vc) noexcept {
  return EncVa(vd, va, vb, vc, 43U);
}
// AltiVec VA-form `vmaddfp vd, va, vc, vb`: `vd = va * vc + vb`
constexpr std::uint32_t PpcVmaddfp(std::uint32_t vd, std::uint32_t va, std::uint32_t vc,
                                   std::uint32_t vb) noexcept {
  return EncVa(vd, va, vb, vc, 46U);
}

constexpr std::uint32_t PpcLvx128(std::uint32_t vd, std::uint32_t ra, std::uint32_t rb) noexcept {
  return EncVmx128Ls(3U, vd, ra, rb);
}
constexpr std::uint32_t PpcStvx128(std::uint32_t vs, std::uint32_t ra, std::uint32_t rb) noexcept {
  return EncVmx128Ls(7U, vs, ra, rb);
}
constexpr std::uint32_t PpcLvlx128(std::uint32_t vd, std::uint32_t ra, std::uint32_t rb) noexcept {
  return EncVmx128Ls(16U, vd, ra, rb);
}
constexpr std::uint32_t PpcLvrx128(std::uint32_t vd, std::uint32_t ra, std::uint32_t rb) noexcept {
  return EncVmx128Ls(17U, vd, ra, rb);
}
constexpr std::uint32_t PpcStvlx128(std::uint32_t vs, std::uint32_t ra, std::uint32_t rb) noexcept {
  return EncVmx128Ls(20U, vs, ra, rb);
}
constexpr std::uint32_t PpcStvrx128(std::uint32_t vs, std::uint32_t ra, std::uint32_t rb) noexcept {
  return EncVmx128Ls(21U, vs, ra, rb);
}

constexpr std::uint32_t PpcVsubfp128(std::uint32_t vd, std::uint32_t va,
                                     std::uint32_t vb) noexcept {
  return EncVmx128Op5((1U << 1U) | 1U, vd, va, vb);
}
constexpr std::uint32_t PpcVmulfp128(std::uint32_t vd, std::uint32_t va,
                                     std::uint32_t vb) noexcept {
  return EncVmx128Op5((2U << 1U) | 1U, vd, va, vb);
}
constexpr std::uint32_t PpcVpkshus128(std::uint32_t vd, std::uint32_t va,
                                      std::uint32_t vb) noexcept {
  return EncVmx128Op5((9U << 1U) | 0U, vd, va, vb);
}
constexpr std::uint32_t PpcVpkswss128(std::uint32_t vd, std::uint32_t va,
                                      std::uint32_t vb) noexcept {
  return EncVmx128Op5((10U << 1U) | 0U, vd, va, vb);
}
constexpr std::uint32_t PpcVor128(std::uint32_t vd, std::uint32_t va, std::uint32_t vb) noexcept {
  return EncVmx128Op5((11U << 1U) | 1U, vd, va, vb);
}
constexpr std::uint32_t PpcVcfpsxws128(std::uint32_t vd, std::uint32_t vb,
                                       std::uint32_t uimm = 0U) noexcept {
  return EncVmx128Op6Vx3(8U, vd, vb, uimm);
}
constexpr std::uint32_t PpcVcsxwfp128(std::uint32_t vd, std::uint32_t vb,
                                      std::uint32_t uimm = 0U) noexcept {
  return EncVmx128Op6Vx3(10U, vd, vb, uimm);
}

// ============================================================================
// Dual-Tier (Tier-1 `optimize=false` & Tier-2 `optimize=true`) Fixture
// ============================================================================

struct DualTierEntry {
  std::uint32_t tier1_pc = 0U;
  std::uint32_t tier2_pc = 0U;
};

struct BinkCpuFixture {
  Memory mem;
  A64Backend backend;
  std::uint32_t next_code_pc = 0x82000000U;
  std::uint32_t scratch_ram = 0x70000000U;

  BinkCpuFixture() {
    REQUIRE(mem.Initialize());
    REQUIRE(mem.AllocateAt(0x82000000U, 0x00200000U, PageAccess::kExecuteReadWrite));
    REQUIRE(mem.AllocateAt(scratch_ram, 0x00040000U, PageAccess::kReadWrite));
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
    next_code_pc = (pc + bytes + 0x7FU) & ~0x7FU;
    return pc;
  }

  DualTierEntry CompileBothTiers(std::span<const std::uint32_t> insns, const char* name) {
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
      INFO("TranslateFunction(" << name << ", optimize=" << optimize << "): " << tr.error);
      REQUIRE(tr.ok);

      const A64CompileResult cr = backend.CompileHIR(builder.Module(), pc, name);
      INFO("CompileHIR(" << name << ", optimize=" << optimize << "): " << cr.error);
      REQUIRE(cr.ok);
      if (optimize) {
        out.tier2_pc = pc;
      } else {
        out.tier1_pc = pc;
      }
    }
    return out;
  }
};

// Stores a big-endian 16-byte PPC vector into PPCContext::vr[idx] (REV32 host layout).
void SetPpcVrBytes(PPCContext& ctx, std::size_t vr_idx, std::array<std::uint8_t, 16> ppc_bytes) {
  for (std::size_t i = 0U; i < 16U; ++i) {
    ctx.v[vr_idx].u8[i ^ 3U] = ppc_bytes[i];
  }
}

// ============================================================================
// Pure-C++ AltiVec / Bink 1.9 Reference Helpers
// ============================================================================

[[nodiscard]] constexpr std::int16_t SatAddI16(std::int32_t a, std::int32_t b) noexcept {
  const std::int32_t s = a + b;
  if (s > 32767) {
    return 32767;
  }
  if (s < -32768) {
    return -32768;
  }
  return static_cast<std::int16_t>(s);
}

[[nodiscard]] constexpr std::int16_t WrapSubI16(std::int16_t a, std::int16_t b) noexcept {
  return static_cast<std::int16_t>(static_cast<std::uint16_t>(a) - static_cast<std::uint16_t>(b));
}

[[nodiscard]] constexpr std::int16_t WrapAddI16(std::int16_t a, std::int16_t b) noexcept {
  return static_cast<std::int16_t>(static_cast<std::uint16_t>(a) + static_cast<std::uint16_t>(b));
}

[[nodiscard]] constexpr std::int16_t ShlI16(std::int16_t a, unsigned sh) noexcept {
  return static_cast<std::int16_t>(static_cast<std::uint32_t>(static_cast<std::uint16_t>(a))
                                   << (sh & 15U));
}

[[nodiscard]] constexpr std::int32_t SraI32(std::int32_t val, unsigned sh) noexcept {
  const unsigned s = sh & 31U;
  if (s == 0U) {
    return val;
  }
  const auto u = static_cast<std::uint32_t>(val);
  const std::uint32_t sign_fill = (val < 0) ? (~0U << (32U - s)) : 0U;
  return static_cast<std::int32_t>((u >> s) | sign_fill);
}

[[nodiscard]] constexpr std::int16_t SraI16(std::int16_t a, unsigned sh) noexcept {
  return static_cast<std::int16_t>(SraI32(static_cast<std::int32_t>(a), sh & 15U));
}

[[nodiscard]] constexpr std::uint8_t PackShUs(std::int16_t a) noexcept {
  if (a < 0) {
    return 0U;
  }
  if (a > 255) {
    return 255U;
  }
  return static_cast<std::uint8_t>(a);
}

[[nodiscard]] std::int32_t RefVctsxs0(float v) noexcept {
  if (std::isnan(v)) {
    return 0;
  }
  if (v >= 2147483648.0F) {
    return std::numeric_limits<std::int32_t>::max();
  }
  if (v < -2147483648.0F) {
    return std::numeric_limits<std::int32_t>::min();
  }
  return static_cast<std::int32_t>(std::trunc(v));
}

[[nodiscard]] constexpr std::int16_t PackSwSs(std::int32_t a) noexcept {
  if (a > 32767) {
    return 32767;
  }
  if (a < -32768) {
    return -32768;
  }
  return static_cast<std::int16_t>(a);
}

// Exact 16-bit integer 2D 8x8 IDCT butterfly matching the AltiVec Bink 1.9 / VC-1 butterfly
// (`vslh` + `vaddshs` + `vsubuhm` + `vadduhm` + `vsrah`).
void RefBink2dIdct8x8(const std::array<std::array<std::int16_t, 8>, 8>& in_rows,
                      std::array<std::array<std::int16_t, 8>, 8>& out_rows) noexcept {
  // Stage 1: Column butterfly across the 8 input rows (in_rows[0..7]), followed by >> 3.
  // Row mapping in Bink:
  //   r0 = row0, r1 = row1, r2 = row2, r3 = row3, r4 = row4, r5 = row5, r6 = row6, r7 = row7
  //   v1=r0, v5=r1, v4=r2, v8=r3, v2=r4, v7=r5, v3=r6, v6=r7
  std::array<std::array<std::int16_t, 8>, 8> stage1{};
  for (std::size_t col = 0U; col < 8U; ++col) {
    const std::int16_t x0 = in_rows[0][col];
    const std::int16_t x1 = in_rows[1][col];
    const std::int16_t x2 = in_rows[2][col];
    const std::int16_t x3 = in_rows[3][col];
    const std::int16_t x4 = in_rows[4][col];
    const std::int16_t x5 = in_rows[5][col];
    const std::int16_t x6 = in_rows[6][col];
    const std::int16_t x7 = in_rows[7][col];

    const std::int16_t v2_a = SatAddI16(ShlI16(x4, 3U), ShlI16(x4, 2U));
    const std::int16_t v1_a =
        SatAddI16(SatAddI16(ShlI16(x0, 3U), ShlI16(x0, 2U)), 4);  // +4 rounding

    const std::int16_t v12_a = SatAddI16(x1, x7);
    const std::int16_t v9_a = WrapSubI16(ShlI16(v12_a, 4U), v12_a);
    const std::int16_t v10_a = WrapSubI16(WrapSubI16(v9_a, ShlI16(x7, 4U)), ShlI16(x7, 3U));
    const std::int16_t v11_a = WrapSubI16(v9_a, SatAddI16(ShlI16(x1, 1U), ShlI16(x1, 2U)));

    const std::int16_t v9_b = ShlI16(v12_a, 2U);
    const std::int16_t v6_b = WrapSubI16(WrapSubI16(v9_b, ShlI16(x7, 4U)), ShlI16(x7, 2U));
    const std::int16_t v5_b = SatAddI16(v9_b, SatAddI16(ShlI16(x1, 2U), ShlI16(x1, 3U)));

    const std::int16_t v12_b = SatAddI16(x5, x3);
    const std::int16_t v9_c = ShlI16(v12_b, 2U);
    const std::int16_t v24_c = WrapSubI16(WrapSubI16(v9_c, ShlI16(x3, 2U)), ShlI16(x3, 4U));
    const std::int16_t v26_c = SatAddI16(v9_c, SatAddI16(ShlI16(x5, 2U), ShlI16(x5, 3U)));

    const std::int16_t v10_b = WrapSubI16(v10_a, v26_c);
    const std::int16_t v11_b = SatAddI16(v11_a, v24_c);

    const std::int16_t v9_d = WrapSubI16(ShlI16(v12_b, 4U), v12_b);
    const std::int16_t v26_d = WrapSubI16(WrapSubI16(v9_d, ShlI16(x3, 3U)), ShlI16(x3, 4U));
    const std::int16_t v24_d = WrapSubI16(v9_d, SatAddI16(ShlI16(x5, 1U), ShlI16(x5, 2U)));

    const std::int16_t v5_c = SatAddI16(v5_b, v24_d);
    const std::int16_t v6_c = SatAddI16(v6_b, v26_d);

    const std::int16_t e_plus = SatAddI16(v1_a, v2_a);
    const std::int16_t e_minus = WrapSubI16(v1_a, v2_a);

    const std::int16_t v3_c = WrapSubI16(SatAddI16(ShlI16(x2, 1U), ShlI16(x2, 2U)), ShlI16(x6, 4U));
    const std::int16_t v4_c = SatAddI16(SatAddI16(ShlI16(x6, 1U), ShlI16(x6, 2U)), ShlI16(x2, 4U));

    const std::int16_t b0 = SatAddI16(e_plus, v4_c);
    const std::int16_t b1 = WrapSubI16(e_plus, v4_c);
    const std::int16_t b2 = SatAddI16(e_minus, v3_c);
    const std::int16_t b3 = WrapSubI16(e_minus, v3_c);

    stage1[0][col] = SraI16(SatAddI16(b0, v5_c), 3U);
    stage1[1][col] = SraI16(SatAddI16(b2, v10_b), 3U);
    stage1[2][col] = SraI16(SatAddI16(b3, v11_b), 3U);
    stage1[3][col] = SraI16(SatAddI16(b1, v6_c), 3U);
    stage1[4][col] = SraI16(WrapSubI16(b1, v6_c), 3U);
    stage1[5][col] = SraI16(WrapSubI16(b3, v11_b), 3U);
    stage1[6][col] = SraI16(WrapSubI16(b2, v10_b), 3U);
    stage1[7][col] = SraI16(WrapSubI16(b0, v5_c), 3U);
  }

  // Transpose 8x8: t[col][row] = stage1[row][col]
  std::array<std::array<std::int16_t, 8>, 8> trans{};
  for (std::size_t r = 0U; r < 8U; ++r) {
    for (std::size_t c = 0U; c < 8U; ++c) {
      trans[c][r] = stage1[r][c];
    }
  }

  // Stage 2: Second 1D butterfly across transposed columns (`v1=t0, v5=t1, v4=t2, v8=t3, v2=t4,
  // v7=t5, v3=t6, v6=t7`), with +32 (`8 << 2`) rounding and `>> 6` shift.
  for (std::size_t col = 0U; col < 8U; ++col) {
    const std::int16_t x0 = trans[0][col];
    const std::int16_t x1 = trans[1][col];
    const std::int16_t x2 = trans[2][col];
    const std::int16_t x3 = trans[3][col];
    const std::int16_t x4 = trans[4][col];
    const std::int16_t x5 = trans[5][col];
    const std::int16_t x6 = trans[6][col];
    const std::int16_t x7 = trans[7][col];

    const std::int16_t v2_a = SatAddI16(ShlI16(x4, 2U), ShlI16(x4, 1U));
    const std::int16_t v1_a =
        SatAddI16(SatAddI16(ShlI16(x0, 2U), ShlI16(x0, 1U)), 32);  // +32 rounding

    const std::int16_t v13_a = SatAddI16(x1, x7);
    const std::int16_t v9_a = WrapSubI16(ShlI16(v13_a, 3U), v13_a);
    const std::int16_t v11_a = WrapSubI16(WrapSubI16(v9_a, x1), ShlI16(x1, 1U));
    const std::int16_t v10_a = WrapSubI16(WrapSubI16(v9_a, ShlI16(x7, 3U)), ShlI16(x7, 2U));

    const std::int16_t v9_b = ShlI16(v13_a, 1U);
    const std::int16_t v6_b = WrapSubI16(WrapSubI16(v9_b, ShlI16(x7, 3U)), ShlI16(x7, 1U));
    const std::int16_t v5_b = SatAddI16(v9_b, SatAddI16(ShlI16(x1, 2U), ShlI16(x1, 1U)));

    const std::int16_t v12_b = SatAddI16(x5, x3);
    const std::int16_t v9_c = ShlI16(v12_b, 1U);
    const std::int16_t v17_c = SatAddI16(v9_c, SatAddI16(ShlI16(x5, 1U), ShlI16(x5, 2U)));
    const std::int16_t v19_c = WrapSubI16(WrapSubI16(v9_c, ShlI16(x3, 1U)), ShlI16(x3, 3U));

    const std::int16_t v10_b = WrapSubI16(v10_a, v17_c);
    const std::int16_t v11_b = SatAddI16(v11_a, v19_c);

    const std::int16_t v9_d = WrapSubI16(ShlI16(v12_b, 3U), v12_b);
    const std::int16_t v17_d = WrapSubI16(v9_d, SatAddI16(ShlI16(x5, 1U), x5));
    const std::int16_t v19_d = WrapSubI16(WrapSubI16(v9_d, ShlI16(x3, 2U)), ShlI16(x3, 3U));

    const std::int16_t v23_half = SraI16(v12_b, 1U);
    const std::int16_t v22_half = SraI16(v13_a, 1U);

    const std::int16_t v5_c = SatAddI16(SatAddI16(v5_b, v17_d), v23_half);
    const std::int16_t v6_c = SatAddI16(SatAddI16(v6_b, v19_d), v23_half);
    const std::int16_t v10_c = WrapAddI16(v10_b, v22_half);
    const std::int16_t v11_c = SatAddI16(v11_b, v22_half);

    const std::int16_t e_plus = SatAddI16(v1_a, v2_a);
    const std::int16_t e_minus = WrapSubI16(v1_a, v2_a);

    const std::int16_t sum34 = ShlI16(SatAddI16(x6, x2), 3U);
    const std::int16_t v7_c = WrapSubI16(sum34, SatAddI16(ShlI16(x6, 2U), x6));
    const std::int16_t v2_c =
        WrapSubI16(WrapSubI16(WrapSubI16(sum34, ShlI16(x2, 1U)), ShlI16(x2, 3U)), x2);

    const std::int16_t b0 = SatAddI16(e_plus, v7_c);
    const std::int16_t b1 = WrapSubI16(e_plus, v7_c);
    const std::int16_t b2 = WrapSubI16(e_minus, v2_c);
    const std::int16_t b3 = SatAddI16(e_minus, v2_c);

    // Note: in Stage 2 col corresponds to output row index, and the 8 outputs of Stage 2 are the 8
    // columns of that row? Wait: Stage 2 processes all 8 columns of each transposed row in SIMD!
    // Here `col` is the lane index (which is original `row` after transpose!), so
    // `out_rows[row_out][col]`:
    out_rows[0][col] = SraI16(SatAddI16(b0, v5_c), 6U);
    out_rows[1][col] = SraI16(SatAddI16(b2, v10_c), 6U);
    out_rows[2][col] = SraI16(SatAddI16(b3, v11_c), 6U);
    out_rows[3][col] = SraI16(SatAddI16(b1, v6_c), 6U);
    out_rows[4][col] = SraI16(WrapSubI16(b1, v6_c), 6U);
    out_rows[5][col] = SraI16(WrapSubI16(b3, v11_c), 6U);
    out_rows[6][col] = SraI16(WrapSubI16(b2, v10_c), 6U);
    out_rows[7][col] = SraI16(WrapSubI16(b0, v5_c), 6U);
  }
}

// Emits the clean-room Bink 1.9 8x8 FP-dequant + 2D IDCT + predictor add + `vpkshus` + `stvewx`
// PPC instruction sequence (including 64-bit `r2` `[dst_ptr:32 | pitch:32]` packing and `v69`/`v72`
// caller-pinned transpose control vectors).
// Signature:
//   r3 = coeff_i16_ptr (128 B, 64x BE int16)
//   r4 = idct_out_i16_ptr (128 B scratch)
//   r5 = quant_tables_ptr (64 B: [0]=ac_scale_f32x4, [16]=row0_scale_f32x4, [32]=pos_dz_i16x8,
//                          [48]=neg_dz_i16x8)
//   r6 = dc_mask_ptr (16 B: [0]=0x0000, [1..7]=0xFFFF so DC deadzone is masked off)
//   r7 = dst_y_ptr (unaligned-to-16B allowed, 4B aligned: e.g. +0 or +8)
//   r8 = dst_pitch_bytes (e.g. 1280)
//   r9 = pred_row_i16_ptr (16 B: 8x BE int16 predictor added before vpkshus)
std::vector<std::uint32_t> BuildBinkDequantIdctStoreKernel() {
  std::vector<std::uint32_t> c;
  c.push_back(PpcAddi(12, 9, 0));  // mr r12, r9
  c.push_back(PpcLvx(8, 0, 5));    // v8 = ac_scale
  c.push_back(PpcLi(9, 0x10));
  c.push_back(PpcLvx(28, 0, 6));  // v28 = dc_mask
  c.push_back(PpcLi(10, 0x20));
  c.push_back(PpcLvx(0, 0, 3));  // row 0
  c.push_back(PpcLi(11, 0x30));
  c.push_back(PpcVupkhsh(10, 0));
  c.push_back(EncRldicr(2, 7, 32, 31));  // r2 = r7 << 32
  c.push_back(PpcVupklsh(0, 0));
  c.push_back(PpcLi(6, 0x50));
  c.push_back(PpcVspltish(29, -1));  // v29 = 0xFFFF (shift 15)
  c.push_back(PpcLvx(9, 9, 5));      // v9 = row0_scale
  c.push_back(PpcAdd(2, 8, 2));      // r2 = r8 + (r7 << 32)
  c.push_back(PpcLvx(18, 10, 5));    // v18 = pos_dz
  c.push_back(PpcLi(8, 0x60));
  c.push_back(PpcLvx(19, 11, 5));  // v19 = neg_dz
  c.push_back(PpcAddi(5, 12, 0));  // mr r5, r12
  c.push_back(PpcLi(12, 0x40));
  c.push_back(PpcLvx(1, 9, 3));
  c.push_back(PpcLvx(2, 10, 3));
  c.push_back(PpcVupkhsh(11, 1));
  c.push_back(PpcLvx(3, 11, 3));
  c.push_back(PpcVupkhsh(12, 2));
  c.push_back(PpcLvx(5, 6, 3));
  c.push_back(PpcVupkhsh(13, 3));
  c.push_back(PpcLvx(6, 8, 3));
  c.push_back(PpcVupkhsh(15, 5));
  c.push_back(PpcLvx(4, 12, 3));
  c.push_back(PpcVupkhsh(16, 6));
  c.push_back(PpcVupkhsh(14, 4));
  c.push_back(PpcLi(7, 0x70));
  c.push_back(PpcLvx(7, 7, 3));
  c.push_back(PpcVupkhsh(17, 7));
  c.push_back(PpcVupklsh(1, 1));
  c.push_back(PpcVupklsh(2, 2));
  c.push_back(PpcVupklsh(3, 3));
  c.push_back(PpcVupklsh(4, 4));
  c.push_back(PpcVupklsh(5, 5));
  c.push_back(PpcVupklsh(6, 6));
  c.push_back(PpcVupklsh(7, 7));

  for (std::uint32_t r = 10U; r <= 17U; ++r) {
    c.push_back(PpcVcfsx(r, r, 0U));
  }
  for (std::uint32_t r = 0U; r <= 7U; ++r) {
    c.push_back(PpcVcfsx(r, r, 0U));
  }
  c.push_back(PpcVspltish(30, 0));
  c.push_back(PpcVmulfp128(10, 10, 9));
  for (std::uint32_t r = 11U; r <= 17U; ++r) {
    c.push_back(PpcVmulfp128(r, r, 8));
  }
  for (std::uint32_t r = 0U; r <= 7U; ++r) {
    c.push_back(PpcVmulfp128(r, r, 8));
  }
  for (std::uint32_t r = 10U; r <= 17U; ++r) {
    c.push_back(PpcVctsxs(r, r, 0U));
  }
  for (std::uint32_t r = 0U; r <= 7U; ++r) {
    c.push_back(PpcVctsxs(r, r, 0U));
  }
  c.push_back(PpcVspltish(31, 4));

  // Pack 8 dequantized rows into v20..v27
  c.push_back(PpcVpkswss(20, 10, 0));
  c.push_back(PpcVpkswss(21, 11, 1));
  c.push_back(PpcVpkswss(22, 12, 2));
  c.push_back(PpcVpkswss(23, 13, 3));
  c.push_back(PpcVpkswss(24, 14, 4));
  c.push_back(PpcVpkswss(25, 15, 5));
  c.push_back(PpcVpkswss(26, 16, 6));
  c.push_back(PpcVpkswss(27, 17, 7));

  // Sign-dependent deadzone offset (`vsrah 15`, `vcmpequh 0`, `vsel`)
  for (std::uint32_t i = 0U; i < 8U; ++i) {
    c.push_back(PpcVsrah(10U + i, 20U + i, 29U));
    c.push_back(PpcVcmpequh(i, 30U, 20U + i));
    c.push_back(PpcVsel(10U + i, 18U, 19U, 10U + i));
    c.push_back(PpcVsel(10U + i, 10U + i, 30U, i));
  }
  c.push_back(PpcVand(10, 10, 28));  // Mask off DC lane deadzone

  c.push_back(PpcVspltish(29, 1));
  c.push_back(PpcVspltish(30, 2));
  c.push_back(PpcVaddshs(2, 24, 14));  // row 4
  c.push_back(PpcVaddshs(8, 23, 13));  // row 3
  c.push_back(PpcVspltish(13, 3));
  c.push_back(PpcVaddshs(5, 21, 11));  // row 1
  c.push_back(PpcVaddshs(6, 27, 17));  // row 7
  c.push_back(PpcVaddshs(1, 20, 10));  // row 0
  c.push_back(PpcVaddshs(4, 22, 12));  // row 2
  c.push_back(PpcVaddshs(7, 25, 15));  // row 5
  c.push_back(PpcVaddshs(3, 26, 16));  // row 6

  // Stage 1 1D IDCT butterfly
  c.push_back(PpcVslh(24, 2, 30));
  c.push_back(PpcVslh(2, 2, 13));
  c.push_back(PpcVaddshs(12, 5, 6));
  c.push_back(PpcVslh(25, 1, 30));
  c.push_back(PpcVaddshs(2, 2, 24));
  c.push_back(PpcVslh(1, 1, 13));
  c.push_back(PpcVslh(24, 12, 31));
  c.push_back(PpcVslh(26, 5, 29));
  c.push_back(PpcVslh(11, 5, 30));
  c.push_back(PpcVaddshs(1, 1, 25));
  c.push_back(PpcVsubuhm(9, 24, 12));
  c.push_back(PpcVslh(10, 6, 31));
  c.push_back(PpcVaddshs(11, 26, 11));
  c.push_back(PpcVslh(25, 6, 13));
  c.push_back(PpcVor128(14, 69, 69));  // caller-populated v69!
  c.push_back(PpcVsubuhm(10, 9, 10));
  c.push_back(PpcVsubuhm(11, 9, 11));
  c.push_back(PpcVor128(15, 72, 72));  // caller-populated v72!
  c.push_back(PpcVaddshs(1, 1, 31));
  c.push_back(PpcVslh(27, 5, 30));
  c.push_back(PpcVslh(24, 6, 30));
  c.push_back(PpcVslh(9, 12, 30));
  c.push_back(PpcVslh(6, 6, 31));
  c.push_back(PpcVslh(5, 5, 13));
  c.push_back(PpcVaddshs(12, 7, 8));
  c.push_back(PpcVslh(26, 7, 30));
  c.push_back(PpcVsubuhm(6, 9, 6));
  c.push_back(PpcVaddshs(5, 27, 5));
  c.push_back(PpcVslh(27, 7, 13));
  c.push_back(PpcVsubuhm(10, 10, 25));
  c.push_back(PpcVsubuhm(6, 6, 24));
  c.push_back(PpcVaddshs(5, 9, 5));
  c.push_back(PpcVslh(9, 12, 30));
  c.push_back(PpcVslh(24, 8, 30));
  c.push_back(PpcVaddshs(26, 26, 27));
  c.push_back(PpcVslh(25, 8, 31));
  c.push_back(PpcVslh(27, 8, 31));
  c.push_back(PpcVsubuhm(24, 9, 24));
  c.push_back(PpcVaddshs(26, 9, 26));
  c.push_back(PpcVsubuhm(24, 24, 25));
  c.push_back(PpcVsubuhm(10, 10, 26));
  c.push_back(PpcVslh(26, 12, 31));
  c.push_back(PpcVslh(25, 7, 30));
  c.push_back(PpcVaddshs(11, 11, 24));
  c.push_back(PpcVslh(24, 7, 29));
  c.push_back(PpcVsubuhm(9, 26, 12));
  c.push_back(PpcVslh(26, 8, 13));
  c.push_back(PpcVaddshs(24, 24, 25));
  c.push_back(PpcVslh(25, 4, 30));
  c.push_back(PpcVsubuhm(26, 9, 26));
  c.push_back(PpcVsubuhm(24, 9, 24));
  c.push_back(PpcVaddshs(9, 1, 2));
  c.push_back(PpcVsubuhm(26, 26, 27));
  c.push_back(PpcVsubuhm(1, 1, 2));
  c.push_back(PpcVor(2, 3, 3));
  c.push_back(PpcVaddshs(5, 5, 24));
  c.push_back(PpcVaddshs(6, 6, 26));
  c.push_back(PpcVslh(24, 4, 29));
  c.push_back(PpcVslh(27, 2, 30));
  c.push_back(PpcVslh(26, 2, 29));
  c.push_back(PpcVslh(4, 4, 31));
  c.push_back(PpcVaddshs(24, 24, 25));
  c.push_back(PpcVslh(3, 3, 31));
  c.push_back(PpcVaddshs(26, 26, 27));
  c.push_back(PpcVsubuhm(3, 24, 3));
  c.push_back(PpcVaddshs(4, 26, 4));
  c.push_back(PpcVaddshs(8, 9, 4));
  c.push_back(PpcVsubuhm(9, 9, 4));
  c.push_back(PpcVaddshs(4, 1, 3));
  c.push_back(PpcVsubuhm(1, 1, 3));
  c.push_back(PpcVaddshs(24, 8, 5));
  c.push_back(PpcVaddshs(27, 9, 6));
  c.push_back(PpcVaddshs(25, 4, 10));
  c.push_back(PpcVaddshs(26, 1, 11));
  c.push_back(PpcVsubuhm(29, 1, 11));
  c.push_back(PpcVsubuhm(28, 9, 6));
  c.push_back(PpcVsubuhm(30, 4, 10));
  c.push_back(PpcVsubuhm(31, 8, 5));
  for (std::uint32_t r = 24U; r <= 31U; ++r) {
    c.push_back(PpcVsrah(r, r, 13));
  }

  // 8x8 Transpose via vmrghh/vmrglh -> vmrghw/vmrglw -> vperm(v14/v15)
  c.push_back(PpcVmrglh(20, 24, 25));
  c.push_back(PpcVmrghh(16, 24, 25));
  c.push_back(PpcVmrghh(17, 26, 27));
  c.push_back(PpcVmrglh(21, 26, 27));
  c.push_back(PpcVmrghh(18, 28, 29));
  c.push_back(PpcVmrglh(22, 28, 29));
  c.push_back(PpcVmrghh(19, 30, 31));
  c.push_back(PpcVmrglh(23, 30, 31));
  c.push_back(PpcVmrghw(24, 16, 17));
  c.push_back(PpcVmrglw(25, 16, 17));
  c.push_back(PpcVmrghw(28, 18, 19));
  c.push_back(PpcVmrglw(29, 18, 19));
  c.push_back(PpcVmrghw(26, 20, 21));
  c.push_back(PpcVmrglw(27, 20, 21));
  c.push_back(PpcVmrglw(31, 22, 23));
  c.push_back(PpcVperm(5, 24, 28, 15));
  c.push_back(PpcVmrghw(30, 22, 23));
  c.push_back(PpcVperm(8, 25, 29, 15));
  c.push_back(PpcVperm(6, 27, 31, 15));
  c.push_back(PpcVperm(3, 27, 31, 14));
  c.push_back(PpcVspltish(27, 3));
  c.push_back(PpcVperm(4, 25, 29, 14));
  c.push_back(PpcVaddshs(13, 5, 6));
  c.push_back(PpcVspltish(25, 1));
  c.push_back(PpcVperm(7, 26, 30, 15));
  c.push_back(PpcVperm(2, 26, 30, 14));
  c.push_back(PpcVslh(10, 6, 27));
  c.push_back(PpcVperm(1, 24, 28, 14));
  c.push_back(PpcVspltish(26, 2));
  c.push_back(PpcVslh(9, 13, 27));
  c.push_back(PpcVspltish(17, 8));
  c.push_back(PpcVslh(20, 6, 25));
  c.push_back(PpcVslh(19, 2, 25));
  c.push_back(PpcVspltish(21, 6));
  c.push_back(PpcVslh(18, 1, 25));
  c.push_back(PpcVslh(2, 2, 26));
  c.push_back(PpcVslh(1, 1, 26));
  c.push_back(PpcVsubuhm(9, 9, 13));
  c.push_back(PpcVslh(29, 17, 26));
  c.push_back(PpcVaddshs(2, 2, 19));
  c.push_back(PpcVaddshs(1, 1, 18));
  c.push_back(PpcVsubuhm(11, 9, 5));
  c.push_back(PpcVslh(18, 5, 25));
  c.push_back(PpcVslh(19, 5, 25));
  c.push_back(PpcVsubuhm(10, 9, 10));
  c.push_back(PpcVslh(17, 6, 26));
  c.push_back(PpcVslh(5, 5, 26));
  c.push_back(PpcVslh(6, 6, 27));
  c.push_back(PpcVslh(9, 13, 25));
  c.push_back(PpcVsubuhm(10, 10, 17));
  c.push_back(PpcVaddshs(5, 5, 19));
  c.push_back(PpcVsubuhm(11, 11, 18));
  c.push_back(PpcVaddshs(12, 7, 8));
  c.push_back(PpcVslh(18, 7, 26));
  c.push_back(PpcVslh(17, 7, 25));
  c.push_back(PpcVsubuhm(6, 9, 6));
  c.push_back(PpcVaddshs(5, 9, 5));
  c.push_back(PpcVslh(9, 12, 25));
  c.push_back(PpcVaddshs(17, 17, 18));
  c.push_back(PpcVslh(19, 8, 25));
  c.push_back(PpcVsubuhm(6, 6, 20));
  c.push_back(PpcVslh(20, 8, 27));
  c.push_back(PpcVaddshs(17, 9, 17));
  c.push_back(PpcVsubuhm(19, 9, 19));
  c.push_back(PpcVslh(9, 12, 27));
  c.push_back(PpcVaddshs(1, 1, 29));
  c.push_back(PpcVsubuhm(10, 10, 17));
  c.push_back(PpcVsubuhm(19, 19, 20));
  c.push_back(PpcVslh(17, 7, 25));
  c.push_back(PpcVsubuhm(9, 9, 12));
  c.push_back(PpcVslh(20, 8, 27));
  c.push_back(PpcVaddshs(11, 11, 19));
  c.push_back(PpcVaddshs(17, 17, 7));
  c.push_back(PpcVslh(19, 8, 26));
  c.push_back(PpcVslh(7, 3, 26));
  c.push_back(PpcVsrah(23, 12, 25));
  c.push_back(PpcVsubuhm(17, 9, 17));
  c.push_back(PpcVsubuhm(19, 9, 19));
  c.push_back(PpcVaddshs(9, 1, 2));
  c.push_back(PpcVsubuhm(1, 1, 2));
  c.push_back(PpcVaddshs(2, 3, 4));
  c.push_back(PpcVaddshs(5, 5, 17));
  c.push_back(PpcVaddshs(7, 7, 3));
  c.push_back(PpcVsubuhm(19, 19, 20));
  c.push_back(PpcVslh(2, 2, 27));
  c.push_back(PpcVslh(17, 4, 25));
  c.push_back(PpcVslh(18, 4, 27));
  c.push_back(PpcVaddshs(6, 6, 19));
  c.push_back(PpcVsubuhm(7, 2, 7));
  c.push_back(PpcVsubuhm(2, 2, 17));
  c.push_back(PpcVsrah(22, 13, 25));
  c.push_back(PpcVaddshs(5, 5, 23));
  c.push_back(PpcVaddshs(8, 9, 7));
  c.push_back(PpcVaddshs(6, 6, 23));
  c.push_back(PpcVsubuhm(2, 2, 18));
  c.push_back(PpcVsubuhm(2, 2, 4));

  // Unpack 64-bit `r2` -> `r3 = dst_ptr`, `r2 = pitch`
  c.push_back(EncRldicl(3, 2, 32, 32));
  c.push_back(PpcVsubuhm(9, 9, 7));
  c.push_back(EncRldicl(2, 2, 0, 32));
  c.push_back(PpcVadduhm(10, 10, 22));
  c.push_back(PpcVaddshs(11, 11, 22));
  c.push_back(PpcVsubuhm(7, 1, 2));
  c.push_back(PpcVaddshs(1, 1, 2));
  c.push_back(PpcVaddshs(24, 8, 5));
  c.push_back(PpcVaddshs(27, 9, 6));
  c.push_back(PpcVaddshs(15, 7, 10));
  c.push_back(PpcVaddshs(26, 1, 11));
  c.push_back(PpcVsubuhm(28, 9, 6));
  c.push_back(PpcVsrah(24, 24, 21));
  c.push_back(PpcVsubuhm(29, 1, 11));
  c.push_back(PpcVsrah(15, 15, 21));
  c.push_back(PpcVsubuhm(30, 7, 10));
  c.push_back(PpcVsrah(26, 26, 21));
  c.push_back(PpcStvx(24, 0, 4));
  c.push_back(PpcVsubuhm(31, 8, 5));
  c.push_back(PpcVsrah(27, 27, 21));
  c.push_back(PpcStvx(15, 9, 4));
  c.push_back(PpcVsrah(28, 28, 21));
  c.push_back(PpcVsrah(29, 29, 21));
  c.push_back(PpcStvx(26, 10, 4));
  c.push_back(PpcVsrah(30, 30, 21));
  c.push_back(PpcVsrah(31, 31, 21));
  c.push_back(PpcStvx(27, 11, 4));
  c.push_back(PpcStvx(28, 12, 4));
  c.push_back(PpcStvx(29, 6, 4));
  c.push_back(PpcStvx(30, 8, 4));
  c.push_back(PpcStvx(31, 7, 4));

  // Add predictor, saturate `vpkshus`, and store 8x8 Y-plane block via 16 `stvewx` stores
  c.push_back(PpcAddi(4, 3, 4));
  c.push_back(PpcLvx(14, 0, 5));
  c.push_back(PpcVaddshs(24, 24, 14));
  c.push_back(PpcVaddshs(15, 15, 14));
  c.push_back(PpcVpkshus(24, 24, 24));
  c.push_back(PpcVaddshs(26, 26, 14));
  c.push_back(EncRldicr(5, 2, 1, 62));
  c.push_back(PpcVaddshs(27, 27, 14));
  c.push_back(EncRldicr(7, 2, 2, 61));
  c.push_back(PpcVaddshs(28, 28, 14));
  c.push_back(PpcAdd(6, 5, 2));
  c.push_back(PpcVpkshus(15, 15, 15));
  c.push_back(PpcVaddshs(29, 29, 14));
  c.push_back(PpcVpkshus(26, 26, 26));
  c.push_back(PpcVaddshs(30, 30, 14));
  c.push_back(PpcVpkshus(27, 27, 27));
  c.push_back(PpcVaddshs(31, 31, 14));
  c.push_back(PpcStvewx(24, 0, 3));
  c.push_back(PpcVpkshus(28, 28, 28));
  c.push_back(PpcStvewx(24, 0, 4));
  c.push_back(PpcVpkshus(29, 29, 29));
  c.push_back(PpcAdd(8, 7, 2));
  c.push_back(PpcVpkshus(30, 30, 30));
  c.push_back(PpcAdd(9, 7, 5));
  c.push_back(PpcVpkshus(31, 31, 31));
  c.push_back(PpcStvewx(15, 2, 3));
  c.push_back(PpcAdd(10, 7, 6));
  c.push_back(PpcStvewx(15, 2, 4));
  c.push_back(PpcStvewx(26, 5, 3));
  c.push_back(PpcStvewx(26, 5, 4));
  c.push_back(PpcStvewx(27, 6, 3));
  c.push_back(PpcStvewx(27, 6, 4));
  c.push_back(PpcStvewx(28, 7, 3));
  c.push_back(PpcStvewx(28, 7, 4));
  c.push_back(PpcStvewx(29, 8, 3));
  c.push_back(PpcStvewx(29, 8, 4));
  c.push_back(PpcStvewx(30, 9, 3));
  c.push_back(PpcStvewx(30, 9, 4));
  c.push_back(PpcStvewx(31, 10, 3));
  c.push_back(PpcStvewx(31, 10, 4));
  c.push_back(k_ppc_blr);
  return c;
}

}  // namespace

// ============================================================================
// 1. Bink 1.9 8x8 Dequant + 2D IDCT + `vpkshus` + `stvewx` + 64-bit `r2` Packing
// ============================================================================

TEST_CASE("A64 Bink 1.9 8x8 dequant + 2D IDCT + vpkshus + stvewx matches reference on highlights",
          "[cpu][a64][vmx128][bink][sprint9]") {
  BinkCpuFixture fix;
  const std::vector<std::uint32_t> code = BuildBinkDequantIdctStoreKernel();
  const DualTierEntry fn = fix.CompileBothTiers(code, "bink_dequant_idct_8x8");

  const std::uint32_t coeff_va = fix.scratch_ram + 0x0000U;
  const std::uint32_t idct_va = fix.scratch_ram + 0x0100U;
  const std::uint32_t qtab_va = fix.scratch_ram + 0x0200U;
  const std::uint32_t dcmask_va = fix.scratch_ram + 0x0300U;
  const std::uint32_t pred_va = fix.scratch_ram + 0x0340U;
  const std::uint32_t y_plane_t1 = fix.scratch_ram + 0x1000U;
  const std::uint32_t y_plane_t2 = fix.scratch_ram + 0x8000U;
  constexpr std::uint32_t k_pitch = 1280U;

  // Populate quant tables: ac_scale = 2.0f, row0_scale = [1.0f, 2.0f, 2.0f, 2.0f],
  // pos_dz = +1, neg_dz = -1.
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    fix.mem.Write<std::uint32_t>(qtab_va + i * 4U, std::bit_cast<std::uint32_t>(2.0F));
    fix.mem.Write<std::uint32_t>(qtab_va + 16U + i * 4U,
                                 std::bit_cast<std::uint32_t>(i == 0U ? 1.0F : 2.0F));
  }
  for (std::uint32_t i = 0U; i < 8U; ++i) {
    fix.mem.Write<std::uint16_t>(qtab_va + 32U + i * 2U, 1U);
    fix.mem.Write<std::uint16_t>(qtab_va + 48U + i * 2U, static_cast<std::uint16_t>(-1));
    fix.mem.Write<std::uint16_t>(dcmask_va + i * 2U, i == 0U ? 0x0000U : 0xFFFFU);
  }

  constexpr std::array<std::uint8_t, 16> k_v69_perm = {0,  1,  2,  3,  4,  5,  6,  7,
                                                       16, 17, 18, 19, 20, 21, 22, 23};
  constexpr std::array<std::uint8_t, 16> k_v72_perm = {8,  9,  10, 11, 12, 13, 14, 15,
                                                       24, 25, 26, 27, 28, 29, 30, 31};

  struct TestPattern {
    const char* name;
    std::int16_t dc;
    std::int16_t ac_primary;
    std::int16_t ac_secondary;
    std::int16_t pred_bias;
    std::uint32_t x_off;  // 0 (16B aligned) or 8 (+8 half-qword stvewx)
  };

  constexpr std::array<TestPattern, 14> k_patterns = {{
      {.name = "flat_mid_grey",
       .dc = 128 * 8,
       .ac_primary = 0,
       .ac_secondary = 0,
       .pred_bias = 0,
       .x_off = 0U},
      {.name = "bright_white_255_exact",
       .dc = 255 * 8,
       .ac_primary = 0,
       .ac_secondary = 0,
       .pred_bias = 0,
       .x_off = 0U},
      {.name = "bright_white_255_x8",
       .dc = 255 * 8,
       .ac_primary = 0,
       .ac_secondary = 0,
       .pred_bias = 0,
       .x_off = 8U},
      {.name = "highlight_overflow_clamp_300",
       .dc = 300 * 8,
       .ac_primary = 64,
       .ac_secondary = -64,
       .pred_bias = 0,
       .x_off = 0U},
      {.name = "highlight_overflow_clamp_4095",
       .dc = 4095,
       .ac_primary = 1024,
       .ac_secondary = -1024,
       .pred_bias = 128,
       .x_off = 8U},
      {.name = "extreme_int16_max_saturation",
       .dc = 16383,
       .ac_primary = 8192,
       .ac_secondary = 4096,
       .pred_bias = 255,
       .x_off = 0U},
      {.name = "extreme_int16_min_clamp_zero",
       .dc = -16384,
       .ac_primary = -8192,
       .ac_secondary = -4096,
       .pred_bias = 0,
       .x_off = 8U},
      {.name = "white_text_edge_ringing_pos_neg",
       .dc = 248 * 8,
       .ac_primary = 320,
       .ac_secondary = -320,
       .pred_bias = 0,
       .x_off = 0U},
      {.name = "white_text_edge_ringing_x8",
       .dc = 252 * 8,
       .ac_primary = -480,
       .ac_secondary = 480,
       .pred_bias = 0,
       .x_off = 8U},
      {.name = "inter_pred_250_plus_pos_residual",
       .dc = 64 * 8,
       .ac_primary = 96,
       .ac_secondary = -48,
       .pred_bias = 250,
       .x_off = 0U},
      {.name = "inter_pred_5_plus_neg_residual",
       .dc = -64 * 8,
       .ac_primary = -96,
       .ac_secondary = 48,
       .pred_bias = 5,
       .x_off = 8U},
      {.name = "saturated_stage1_butterfly_pos",
       .dc = 12000,
       .ac_primary = 12000,
       .ac_secondary = 12000,
       .pred_bias = 200,
       .x_off = 0U},
      {.name = "saturated_stage1_butterfly_neg",
       .dc = -12000,
       .ac_primary = -12000,
       .ac_secondary = 12000,
       .pred_bias = 50,
       .x_off = 8U},
      {.name = "alternating_checkerboard_ac",
       .dc = 180 * 8,
       .ac_primary = 900,
       .ac_secondary = -900,
       .pred_bias = 32,
       .x_off = 8U},
  }};

  for (const auto& pat : k_patterns) {
    INFO("Pattern: " << pat.name);
    std::array<std::array<std::int16_t, 8>, 8> raw_coeffs{};
    for (std::size_t r = 0U; r < 8U; ++r) {
      for (std::size_t c = 0U; c < 8U; ++c) {
        std::int16_t val = 0;
        if (r == 0U && c == 0U) {
          val = pat.dc;
        } else if ((r + c) == 1U || (r == 1U && c == 1U)) {
          val = pat.ac_primary;
        } else if (((r + c) & 1U) == 0U && r < 4U && c < 4U) {
          val = pat.ac_secondary;
        }
        raw_coeffs[r][c] = val;
        fix.mem.Write<std::uint16_t>(coeff_va + static_cast<std::uint32_t>((r * 8U + c) * 2U),
                                     static_cast<std::uint16_t>(val));
      }
    }

    for (std::uint32_t c = 0U; c < 8U; ++c) {
      fix.mem.Write<std::uint16_t>(pred_va + c * 2U, static_cast<std::uint16_t>(pat.pred_bias));
    }

    // Fill sentinel guard bytes around the 8x8 destination window in both Tier-1 and Tier-2 planes.
    for (std::uint32_t row = 0U; row < 8U; ++row) {
      for (std::uint32_t col = 0U; col < 32U; ++col) {
        const auto sentinel = static_cast<std::uint8_t>(0xA5U ^ (row * 7U + col));
        fix.mem.Write<std::uint8_t>(y_plane_t1 + row * k_pitch + col, sentinel);
        fix.mem.Write<std::uint8_t>(y_plane_t2 + row * k_pitch + col, sentinel);
      }
    }

    // Compute exact C++ reference dequant + deadzone + 2D IDCT + predictor + vpkshus.
    std::array<std::array<std::int16_t, 8>, 8> deq_rows{};
    for (std::size_t r = 0U; r < 8U; ++r) {
      for (std::size_t c = 0U; c < 8U; ++c) {
        const float scale = (r == 0U && c == 0U) ? 1.0F : 2.0F;
        const std::int32_t scaled = RefVctsxs0(static_cast<float>(raw_coeffs[r][c]) * scale);
        const std::int16_t packed = PackSwSs(scaled);
        std::int16_t dz = 0;
        if (packed != 0 && (r != 0U || c != 0U)) {
          dz = (packed < 0) ? -1 : 1;
        }
        deq_rows[r][c] = SatAddI16(packed, dz);
      }
    }

    std::array<std::array<std::int16_t, 8>, 8> idct_ref{};
    RefBink2dIdct8x8(deq_rows, idct_ref);

    auto run_tier = [&](std::uint32_t entry_pc, std::uint32_t dst_plane) {
      PPCContext ctx = fix.MakeCtx();
      SetPpcVrBytes(ctx, 69U, k_v69_perm);
      SetPpcVrBytes(ctx, 72U, k_v72_perm);
      ctx.r[3] = coeff_va;
      ctx.r[4] = idct_va;
      ctx.r[5] = qtab_va;
      ctx.r[6] = dcmask_va;
      ctx.r[7] = dst_plane + pat.x_off;
      ctx.r[8] = k_pitch;
      ctx.r[9] = pred_va;
      REQUIRE(fix.backend.Execute(&ctx, entry_pc));
    };

    run_tier(fn.tier1_pc, y_plane_t1);
    std::array<std::array<std::int16_t, 8>, 8> idct_t1{};
    for (std::size_t r = 0U; r < 8U; ++r) {
      for (std::size_t c = 0U; c < 8U; ++c) {
        idct_t1[r][c] = static_cast<std::int16_t>(
            fix.mem.Read<std::uint16_t>(idct_va + static_cast<std::uint32_t>((r * 8U + c) * 2U)));
      }
    }

    run_tier(fn.tier2_pc, y_plane_t2);
    for (std::size_t r = 0U; r < 8U; ++r) {
      for (std::size_t c = 0U; c < 8U; ++c) {
        const auto idct_t2 = static_cast<std::int16_t>(
            fix.mem.Read<std::uint16_t>(idct_va + static_cast<std::uint32_t>((r * 8U + c) * 2U)));
        INFO("row=" << r << " col=" << c);
        REQUIRE(idct_t1[r][c] == idct_ref[r][c]);
        REQUIRE(idct_t2 == idct_ref[r][c]);
      }

      for (std::uint32_t col = 0U; col < 32U; ++col) {
        const auto b1 =
            fix.mem.Read<std::uint8_t>(y_plane_t1 + static_cast<std::uint32_t>(r) * k_pitch + col);
        const auto b2 =
            fix.mem.Read<std::uint8_t>(y_plane_t2 + static_cast<std::uint32_t>(r) * k_pitch + col);
        if (col >= pat.x_off && col < pat.x_off + 8U) {
          const std::uint8_t expected =
              PackShUs(SatAddI16(idct_ref[r][col - pat.x_off], pat.pred_bias));
          INFO("pixel row=" << r << " col=" << col);
          REQUIRE(b1 == expected);
          REQUIRE(b2 == expected);
        } else {
          const auto sentinel =
              static_cast<std::uint8_t>(0xA5U ^ (static_cast<std::uint32_t>(r) * 7U + col));
          REQUIRE(b1 == sentinel);
          REQUIRE(b2 == sentinel);
        }
      }
    }
  }
}

// ============================================================================
// 2. Bink 1.9 Luma/Chroma Contrast Post-Pass (`vcfpsxws128` + `vpkswss128` + `vsrah` +
// `vpkshus128`)
// ============================================================================

TEST_CASE("A64 Bink 1.9 luma/chroma contrast pass saturates highlights without wraparound",
          "[cpu][a64][vmx128][bink][sprint9]") {
  BinkCpuFixture fix;

  // Processes 16 bytes at [r3] in-place using scale [r4] (`f32x4`), bias [r5] (`f32x4`), and
  // chroma offset [r6] (`f32x4`) via `vmrghb/vmrglb` -> `vmrghh/vmrglh` -> `vcsxwfp128` ->
  // `vsubfp128` -> `vmaddfp` -> `vcfpsxws128` -> `vpkswss128` -> `vsrah 6` -> `vpkshus128`.
  const std::vector<std::uint32_t> code = {
      PpcVspltisb(0, 0),         PpcVspltish(11, 6),
      PpcLvx128(13, 0, 4),  // v13 = scale
      PpcLvx128(12, 0, 5),  // v12 = bias
      PpcLvx128(63, 0, 6),  // v63 = sub_offset (0.0f for Y, 128.0f for Cb/Cr)
      PpcLvx128(10, 0, 3),  // v10 = 16x uint8 pixels
      PpcVmrghb(9, 0, 10),       PpcVmrglb(8, 0, 10),
      PpcVmrghh(3, 0, 9),  // pixels 0..3
      PpcVmrglh(6, 0, 9),  // pixels 4..7
      PpcVmrghh(4, 0, 8),  // pixels 8..11
      PpcVmrglh(5, 0, 8),  // pixels 12..15
      PpcVcsxwfp128(50, 3, 0),   PpcVcsxwfp128(51, 6, 0),
      PpcVcsxwfp128(52, 4, 0),   PpcVcsxwfp128(53, 5, 0),
      PpcVsubfp128(17, 50, 63),  PpcVsubfp128(19, 51, 63),
      PpcVsubfp128(21, 52, 63),  PpcVsubfp128(23, 53, 63),
      PpcVmaddfp(1, 13, 17, 12),  // v1 = v13 * v17 + v12
      PpcVmaddfp(2, 13, 19, 12), PpcVmaddfp(7, 13, 21, 12),
      PpcVmaddfp(9, 13, 23, 12), PpcVcfpsxws128(58, 1, 0),
      PpcVcfpsxws128(59, 2, 0),  PpcVcfpsxws128(60, 7, 0),
      PpcVcfpsxws128(61, 9, 0),  PpcVpkswss128(16, 58, 59),
      PpcVpkswss128(17, 60, 61), PpcVsrah(14, 16, 11),
      PpcVsrah(15, 17, 11),      PpcVpkshus128(55, 14, 15),
      PpcStvx128(55, 0, 3),      k_ppc_blr,
  };

  const DualTierEntry fn = fix.CompileBothTiers(code, "bink_contrast_pass");

  const std::uint32_t buf_t1 = fix.scratch_ram + 0x0000U;
  const std::uint32_t buf_t2 = fix.scratch_ram + 0x0040U;
  const std::uint32_t scale_va = fix.scratch_ram + 0x0080U;
  const std::uint32_t bias_va = fix.scratch_ram + 0x0090U;
  const std::uint32_t sub_va = fix.scratch_ram + 0x00A0U;

  struct ContrastCase {
    float scale;
    float bias;
    float sub_off;
  };
  constexpr std::array<ContrastCase, 6> k_cases = {{
      {.scale = 64.0F, .bias = 32.0F, .sub_off = 0.0F},
      {.scale = 96.0F, .bias = 1024.0F, .sub_off = 0.0F},
      {.scale = 192.0F, .bias = 8192.0F, .sub_off = 0.0F},
      {.scale = 64.0F, .bias = -4096.0F, .sub_off = 0.0F},
      {.scale = 80.0F, .bias = 8192.0F, .sub_off = 128.0F},
      {.scale = 256.0F, .bias = -16384.0F, .sub_off = 128.0F},
  }};

  for (const auto& cs : k_cases) {
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      fix.mem.Write<std::uint32_t>(scale_va + i * 4U, std::bit_cast<std::uint32_t>(cs.scale));
      fix.mem.Write<std::uint32_t>(bias_va + i * 4U, std::bit_cast<std::uint32_t>(cs.bias));
      fix.mem.Write<std::uint32_t>(sub_va + i * 4U, std::bit_cast<std::uint32_t>(cs.sub_off));
    }

    for (std::uint32_t base_px = 0U; base_px < 256U; base_px += 16U) {
      for (std::uint32_t i = 0U; i < 16U; ++i) {
        const auto px = static_cast<std::uint8_t>(base_px + i);
        fix.mem.Write<std::uint8_t>(buf_t1 + i, px);
        fix.mem.Write<std::uint8_t>(buf_t2 + i, px);
      }

      for (const auto [entry_pc, buf_va] :
           {std::pair{fn.tier1_pc, buf_t1}, std::pair{fn.tier2_pc, buf_t2}}) {
        PPCContext ctx = fix.MakeCtx();
        ctx.r[3] = buf_va;
        ctx.r[4] = scale_va;
        ctx.r[5] = bias_va;
        ctx.r[6] = sub_va;
        REQUIRE(fix.backend.Execute(&ctx, entry_pc));
      }

      for (std::uint32_t i = 0U; i < 16U; ++i) {
        const float x = static_cast<float>(base_px + i) - cs.sub_off;
        const float f = std::fma(cs.scale, x, cs.bias);
        const std::int16_t s16 = PackSwSs(RefVctsxs0(f));
        const std::uint8_t expected = PackShUs(SraI16(s16, 6U));
        REQUIRE(fix.mem.Read<std::uint8_t>(buf_t1 + i) == expected);
        REQUIRE(fix.mem.Read<std::uint8_t>(buf_t2 + i) == expected);
      }
    }
  }
}

// ============================================================================
// 3. Bink 1.9 Unaligned Motion-Comp (`lvlx128`/`lvrx128`) + Residual + `stvlx128`
// ============================================================================

TEST_CASE(
    "A64 Bink 1.9 lvlx128/lvrx128 motion-comp + residual + stvlx128 preserves neighbor blocks",
    "[cpu][a64][vmx128][bink][sprint9]") {
  BinkCpuFixture fix;

  // Loads 8 pixels from unaligned `[r3]` (`lvlx128` + `lvrx128` + `vor128`), unpacks `u8 -> i16`,
  // packs 8 `i32` residuals from `[r5 + 0]` & `[r5 + 16]` via `vpkswss128`, saturating-adds via
  // `vaddshs`, packs `vpkshus128 v61, sum, v0`, and stores to `[r4]` via `stvlx128`!
  const std::vector<std::uint32_t> code = {
      PpcVspltisw(0, 0),     PpcAddi(11, 3, 16),
      PpcLvlx128(63, 0, 3),  PpcLvrx128(60, 0, 11),
      PpcVor128(2, 63, 60),  PpcVmrghb(5, 0, 2),
      PpcLi(10, 16),         PpcLvx128(45, 0, 5),
      PpcLvx128(44, 5, 10),  PpcVpkswss128(7, 45, 44),
      PpcVaddshs(5, 5, 7),   PpcVpkshus128(61, 5, 0),
      PpcStvlx128(61, 0, 4), k_ppc_blr,
  };

  const DualTierEntry fn = fix.CompileBothTiers(code, "bink_mc_residual_stvlx128");

  const std::uint32_t ref_va = fix.scratch_ram + 0x0000U;
  const std::uint32_t res_va = fix.scratch_ram + 0x0100U;
  const std::uint32_t dst_t1 = fix.scratch_ram + 0x0200U;
  const std::uint32_t dst_t2 = fix.scratch_ram + 0x0300U;

  for (std::uint32_t i = 0U; i < 64U; ++i) {
    fix.mem.Write<std::uint8_t>(ref_va + i, static_cast<std::uint8_t>((i * 19U + 200U) & 0xFFU));
  }

  constexpr std::array<std::int32_t, 8> k_residuals = {
      0, 40, -40, 500, -500, 40000, -40000, 12,
  };
  for (std::uint32_t i = 0U; i < 8U; ++i) {
    fix.mem.Write<std::uint32_t>(res_va + i * 4U, static_cast<std::uint32_t>(k_residuals[i]));
  }

  for (std::uint32_t src_off = 0U; src_off < 16U; ++src_off) {
    for (std::uint32_t i = 0U; i < 48U; ++i) {
      fix.mem.Write<std::uint8_t>(dst_t1 + i, 0xCC);
      fix.mem.Write<std::uint8_t>(dst_t2 + i, 0xCC);
    }

    // Sequentially write four 8-pixel blocks left-to-right at x = 0, 8, 16, 24 (matching Bink!).
    for (std::uint32_t blk = 0U; blk < 4U; ++blk) {
      const std::uint32_t x_off = blk * 8U;
      for (const auto [entry_pc, dst_va] :
           {std::pair{fn.tier1_pc, dst_t1}, std::pair{fn.tier2_pc, dst_t2}}) {
        PPCContext ctx = fix.MakeCtx();
        ctx.r[3] = ref_va + src_off + blk * 3U;
        ctx.r[4] = dst_va + x_off;
        ctx.r[5] = res_va;
        REQUIRE(fix.backend.Execute(&ctx, entry_pc));
      }
    }

    for (std::uint32_t blk = 0U; blk < 4U; ++blk) {
      for (std::uint32_t lane = 0U; lane < 8U; ++lane) {
        const auto pred = fix.mem.Read<std::uint8_t>(ref_va + src_off + blk * 3U + lane);
        const std::int16_t res16 = PackSwSs(k_residuals[lane]);
        const std::uint8_t expected = PackShUs(SatAddI16(pred, res16));
        const std::uint32_t idx = blk * 8U + lane;
        INFO("src_off=" << src_off << " blk=" << blk << " lane=" << lane);
        REQUIRE(fix.mem.Read<std::uint8_t>(dst_t1 + idx) == expected);
        REQUIRE(fix.mem.Read<std::uint8_t>(dst_t2 + idx) == expected);
      }
    }
  }

  // Also verify paired `stvlx128` + `stvrx128` 16-byte unaligned macroblock copy across all 16
  // byte alignments (`optimize=false` unfused vs `optimize=true` MemorySequenceCombinationPass).
  const std::vector<std::uint32_t> copy16_code = {
      PpcAddi(11, 3, 16),   PpcAddi(12, 4, 16),   PpcLvlx128(63, 0, 3),  PpcLvrx128(60, 0, 11),
      PpcVor128(2, 63, 60), PpcStvlx128(2, 0, 4), PpcStvrx128(2, 0, 12), k_ppc_blr,
  };
  const DualTierEntry copy16_fn = fix.CompileBothTiers(copy16_code, "bink_mc_copy16_stvlr128");
  for (std::uint32_t src_off = 0U; src_off < 16U; ++src_off) {
    for (std::uint32_t dst_off = 1U; dst_off <= 16U; ++dst_off) {
      for (std::uint32_t i = 0U; i < 48U; ++i) {
        fix.mem.Write<std::uint8_t>(dst_t1 + i, 0x5AU);
        fix.mem.Write<std::uint8_t>(dst_t2 + i, 0x5AU);
      }
      for (const auto [entry_pc, dst_va] :
           {std::pair{copy16_fn.tier1_pc, dst_t1}, std::pair{copy16_fn.tier2_pc, dst_t2}}) {
        PPCContext ctx = fix.MakeCtx();
        ctx.r[3] = ref_va + src_off;
        ctx.r[4] = dst_va + dst_off;
        REQUIRE(fix.backend.Execute(&ctx, entry_pc));
      }
      for (std::uint32_t i = 0U; i < 48U; ++i) {
        const std::uint8_t expected =
            (i >= dst_off && i < dst_off + 16U)
                ? fix.mem.Read<std::uint8_t>(ref_va + src_off + (i - dst_off))
                : 0x5AU;
        INFO("src_off=" << src_off << " dst_off=" << dst_off << " i=" << i);
        REQUIRE(fix.mem.Read<std::uint8_t>(dst_t1 + i) == expected);
        REQUIRE(fix.mem.Read<std::uint8_t>(dst_t2 + i) == expected);
      }
    }
  }
}

// ============================================================================
// 4. Scalar Bink RLE Zig-Zag Dequantizer + DC-Only `stw -> lvx128 -> vsplth` Splat
// ============================================================================

TEST_CASE("A64 Bink scalar RLE zig-zag dequantizer and DC-only vsplth splat match reference",
          "[cpu][a64][alu][bink][sprint9]") {
  BinkCpuFixture fix;

  // Part A: DC-only block splat (`lhz` -> `extsh` -> `*3*3 + 16 >> 5` -> `stw` -> `lvx128` ->
  // `vsplth v13, v0, 1` -> `stvx128`).
  // r1 = 16B-aligned stack ptr, r3 = coeff_ptr, r4 = out_128b_ptr.
  const std::vector<std::uint32_t> dc_splat_code = {
      PpcLhz(11, 0, 3),
      PpcAddi(9, 1, -0x20),
      PpcExtsh(11, 11),
      PpcAddi(6, 11, 1),
      PpcSrawi(10, 6, 1),
      PpcAdd(11, 10, 11),
      EncRlwinm(10, 11, 1, 0, 30),
      PpcAdd(11, 11, 10),
      PpcAddi(11, 11, 16),
      PpcSrawi(11, 11, 5),
      EncRlwinm(11, 11, 0, 16, 31),
      PpcStw(11, -0x20, 1),
      PpcLvx128(0, 0, 9),
      PpcVsplth(13, 0, 1),
      PpcStvx128(13, 0, 4),
      k_ppc_blr,
  };
  const DualTierEntry dc_fn = fix.CompileBothTiers(dc_splat_code, "bink_dc_only_splat");

  const std::uint32_t stack_va = fix.scratch_ram + 0x4000U;
  const std::uint32_t in_va = fix.scratch_ram + 0x4100U;
  const std::uint32_t out_t1 = fix.scratch_ram + 0x4200U;
  const std::uint32_t out_t2 = fix.scratch_ram + 0x4300U;

  for (const std::uint64_t boundary : k_msr_sf0_boundary_values) {
    const auto dc = static_cast<std::int16_t>(boundary & 0xFFFFULL);
    fix.mem.Write<std::uint16_t>(in_va, static_cast<std::uint16_t>(dc));

    for (const auto [entry_pc, out_va] :
         {std::pair{dc_fn.tier1_pc, out_t1}, std::pair{dc_fn.tier2_pc, out_t2}}) {
      PPCContext ctx = fix.MakeCtx();
      ctx.r[1] = stack_va;
      ctx.r[3] = in_va;
      ctx.r[4] = out_va;
      REQUIRE(fix.backend.Execute(&ctx, entry_pc));
    }

    const std::int32_t s = dc;
    const std::int32_t t = SraI32(s + 1, 1U) + s;
    const auto expected =
        static_cast<std::uint16_t>(static_cast<std::uint32_t>(SraI32(t * 3 + 16, 5U)) & 0xFFFFU);
    for (std::uint32_t lane = 0U; lane < 8U; ++lane) {
      REQUIRE(fix.mem.Read<std::uint16_t>(out_t1 + lane * 2U) == expected);
      REQUIRE(fix.mem.Read<std::uint16_t>(out_t2 + lane * 2U) == expected);
    }
  }

  // Part B: Branchless RLE run/level/sign dequantizer loop (`lhz` -> `addic.` -> `rlwinm` ->
  // `mullw` -> `neg` + `xor` + `subf` -> `sthx`).
  // r3 = rle_stream_ptr, r4 = zigzag_u8_table_ptr, r5 = count (>0), r6 = quant_mul, r7 = quant_add,
  // r8 = block_i16_out_ptr.
  const std::vector<std::uint32_t> rle_code = {
      PpcLi(9, 0),
      // loop:
      PpcLhz(12, 0, 3),
      PpcAddicDot(5, 5, -1),
      PpcAddi(3, 3, 2),
      EncRlwinm(10, 12, 0, 26, 31),  // run = r12 & 0x3F
      EncRlwinm(11, 12, 24, 8, 31),  // level = r12 >> 8
      PpcAdd(9, 10, 9),
      PpcMullw(10, 11, 6),            // level * quant_mul
      PpcLbzx(11, 9, 4),              // zz = zigzag[r9]
      EncRlwinm(12, 12, 25, 31, 31),  // sign = (r12 >> 7) & 1
      PpcAdd(10, 10, 7),              // + quant_add
      PpcNeg(12, 12),                 // mask = -sign (0 or -1)
      EncRlwinm(11, 11, 1, 0, 31),    // zz_byte_off = zz * 2
      PpcXor(10, 10, 12),
      PpcSubf(10, 12, 10),  // (val ^ mask) - mask
      PpcAddi(9, 9, 1),
      PpcSthx(10, 11, 8),
      EncBc(4U, 2U, -64),  // bne loop (16 insns * 4 = -64)
      k_ppc_blr,
  };
  const DualTierEntry rle_fn = fix.CompileBothTiers(rle_code, "bink_scalar_rle_dequant");

  const std::uint32_t rle_va = fix.scratch_ram + 0x5000U;
  const std::uint32_t zz_va = fix.scratch_ram + 0x5100U;
  const std::uint32_t blk_t1 = fix.scratch_ram + 0x5200U;
  const std::uint32_t blk_t2 = fix.scratch_ram + 0x5300U;

  for (std::uint32_t i = 0U; i < 64U; ++i) {
    fix.mem.Write<std::uint8_t>(zz_va + i, static_cast<std::uint8_t>((i * 7U + 3U) & 63U));
    fix.mem.Write<std::uint16_t>(blk_t1 + i * 2U, 0U);
    fix.mem.Write<std::uint16_t>(blk_t2 + i * 2U, 0U);
  }

  struct RleSym {
    std::uint8_t run;
    std::uint8_t level;
    bool neg;
  };
  constexpr std::array<RleSym, 8> k_syms = {{
      {.run = 0U, .level = 255U, .neg = false},
      {.run = 1U, .level = 255U, .neg = true},
      {.run = 3U, .level = 1U, .neg = false},
      {.run = 0U, .level = 1U, .neg = true},
      {.run = 5U, .level = 128U, .neg = false},
      {.run = 2U, .level = 128U, .neg = true},
      {.run = 7U, .level = 200U, .neg = false},
      {.run = 4U, .level = 200U, .neg = true},
  }};
  for (std::size_t i = 0U; i < k_syms.size(); ++i) {
    const std::uint32_t packed32 = (static_cast<std::uint32_t>(k_syms[i].level) << 8U) |
                                   (k_syms[i].neg ? 0x0080U : 0x0000U) |
                                   (static_cast<std::uint32_t>(k_syms[i].run) & 0x3FU);
    const auto packed = static_cast<std::uint16_t>(packed32);
    fix.mem.Write<std::uint16_t>(rle_va + static_cast<std::uint32_t>(i * 2U), packed);
  }

  constexpr std::int32_t k_qmul = 112;
  constexpr std::int32_t k_qadd = 56;

  for (const auto [entry_pc, blk_va] :
       {std::pair{rle_fn.tier1_pc, blk_t1}, std::pair{rle_fn.tier2_pc, blk_t2}}) {
    PPCContext ctx = fix.MakeCtx();
    ctx.r[3] = rle_va;
    ctx.r[4] = zz_va;
    ctx.r[5] = k_syms.size();
    ctx.r[6] = static_cast<std::uint32_t>(k_qmul);
    ctx.r[7] = static_cast<std::uint32_t>(k_qadd);
    ctx.r[8] = blk_va;
    REQUIRE(fix.backend.Execute(&ctx, entry_pc));
  }

  std::array<std::int16_t, 64> expected_blk{};
  std::uint32_t pos = 0U;
  for (const auto& sym : k_syms) {
    pos += sym.run;
    const auto zz = fix.mem.Read<std::uint8_t>(zz_va + pos);
    std::int32_t mag = static_cast<std::int32_t>(sym.level) * k_qmul + k_qadd;
    if (sym.neg) {
      mag = -mag;
    }
    expected_blk[zz] = static_cast<std::int16_t>(mag);
    ++pos;
  }

  for (std::uint32_t i = 0U; i < 64U; ++i) {
    REQUIRE(static_cast<std::int16_t>(fix.mem.Read<std::uint16_t>(blk_t1 + i * 2U)) ==
            expected_blk[i]);
    REQUIRE(static_cast<std::int16_t>(fix.mem.Read<std::uint16_t>(blk_t2 + i * 2U)) ==
            expected_blk[i]);
  }
}

// ============================================================================
// 5. Bink/VC-1 Halfword Ops (`vsubshs`, `vrlh`, `vsrh`, `vcmpgtuh.`+`mfocrf`, `lvsl`)
//    & UMA Physical-Mirror (`0xA0000000`) Dirty-Page Marking (`dcbz128`/`stvewx`/`stvlx128`)
// ============================================================================

TEST_CASE("A64 Bink/VC-1 vsubshs, vrlh, vsrh, vcmpgtuh.+mfocrf, lvsl and UMA dirty marks",
          "[cpu][a64][vmx128][bink][sprint9]") {
  BinkCpuFixture fix;

  // Part A: `vsubshs`, `vrlh`, `vsrh`, `vcmpgtuh.` + `mfocrf r3, 0x02` (CR6).
  // r3 = in_a_va, r4 = in_b_va, r5 = out_va (48 bytes: subshs, rlh, srh); returns mfocrf CR6 in r3!
  const std::vector<std::uint32_t> hw_code = {
      PpcLvx(1, 0, 3),  PpcLvx(2, 0, 4),         PpcVsubshs(3, 1, 2), PpcVrlh(4, 1, 2),
      PpcVsrh(5, 1, 2), PpcVcmpgtuhDot(6, 1, 2), PpcMfocrf(3, 0x02U), PpcLi(6, 16),
      PpcLi(7, 32),     PpcStvx(3, 0, 5),        PpcStvx(4, 6, 5),    PpcStvx(5, 7, 5),
      k_ppc_blr,
  };
  const DualTierEntry hw_fn = fix.CompileBothTiers(hw_code, "bink_vc1_hw_ops_cr6");

  const std::uint32_t va_a = fix.scratch_ram + 0x6000U;
  const std::uint32_t va_b = fix.scratch_ram + 0x6010U;
  const std::uint32_t va_out_t1 = fix.scratch_ram + 0x6020U;
  const std::uint32_t va_out_t2 = fix.scratch_ram + 0x6060U;

  struct Vec8Case {
    std::array<std::uint16_t, 8> a;
    std::array<std::uint16_t, 8> b;
  };
  constexpr std::array<Vec8Case, 4> k_hw_cases = {{
      // Mixed: some a > b, some a <= b (CR6 = 0x00) + signed saturation extremes
      {.a = {0x8000U, 0x7FFFU, 0x0000U, 0xFFFFU, 0x1234U, 0xABCDU, 0x7F00U, 0x80FFU},
       .b = {0x0001U, 0x8000U, 0x0000U, 0x000FU, 0x0004U, 0x0013U, 0xFF00U, 0x0100U}},
      // All-True unsigned `a > b` -> CR6.LT (0x8 << 4 = 0x80)
      {.a = {1U, 2U, 0x8000U, 0xFFFFU, 255U, 1000U, 32768U, 65535U},
       .b = {0U, 1U, 0x7FFFU, 0xFFFEU, 254U, 999U, 0U, 32767U}},
      // All-False unsigned `a > b` (`a <= b`) -> CR6.EQ (0x2 << 4 = 0x20)
      {.a = {0U, 0U, 0x7FFFU, 0x8000U, 10U, 255U, 1000U, 0xFFFFU},
       .b = {0U, 1U, 0x8000U, 0x8000U, 20U, 255U, 2000U, 0xFFFFU}},
      // Shift counts 0 and 16 (modulo 16 -> 0) for vrlh / vsrh
      {.a = {0xF00FU, 0x8001U, 0x7FFEU, 0xAAAAU, 0x5555U, 0x00FFU, 0xFF00U, 0x1357U},
       .b = {0U, 16U, 1U, 7U, 8U, 15U, 31U, 32U}},
  }};

  for (std::size_t ci = 0U; ci < k_hw_cases.size(); ++ci) {
    for (std::uint32_t lane = 0U; lane < 8U; ++lane) {
      fix.mem.Write<std::uint16_t>(va_a + lane * 2U, k_hw_cases[ci].a[lane]);
      fix.mem.Write<std::uint16_t>(va_b + lane * 2U, k_hw_cases[ci].b[lane]);
    }

    std::uint64_t cr_t1 = 0U;
    std::uint64_t cr_t2 = 0U;
    {
      PPCContext ctx = fix.MakeCtx();
      ctx.r[3] = va_a;
      ctx.r[4] = va_b;
      ctx.r[5] = va_out_t1;
      REQUIRE(fix.backend.Execute(&ctx, hw_fn.tier1_pc));
      cr_t1 = ctx.r[3];
    }
    {
      PPCContext ctx = fix.MakeCtx();
      ctx.r[3] = va_a;
      ctx.r[4] = va_b;
      ctx.r[5] = va_out_t2;
      REQUIRE(fix.backend.Execute(&ctx, hw_fn.tier2_pc));
      cr_t2 = ctx.r[3];
    }

    bool all_gt = true;
    bool none_gt = true;
    for (std::uint32_t lane = 0U; lane < 8U; ++lane) {
      const std::uint16_t ua = k_hw_cases[ci].a[lane];
      const std::uint16_t ub = k_hw_cases[ci].b[lane];
      const auto sa = static_cast<std::int16_t>(ua);
      const auto sb = static_cast<std::int16_t>(ub);
      const std::int32_t diff = static_cast<std::int32_t>(sa) - static_cast<std::int32_t>(sb);
      const auto exp_sub =
          static_cast<std::uint16_t>(static_cast<std::int16_t>(std::clamp(diff, -32768, 32767)));
      const unsigned sh = static_cast<std::uint32_t>(ub) & 15U;
      const auto ua32 = static_cast<std::uint32_t>(ua);
      const auto exp_rlh =
          static_cast<std::uint16_t>(sh == 0U ? ua32 : ((ua32 << sh) | (ua32 >> (16U - sh))));
      const auto exp_srh = static_cast<std::uint16_t>(ua32 >> sh);

      if (ua > ub) {
        none_gt = false;
      } else {
        all_gt = false;
      }

      INFO("case=" << ci << " lane=" << lane);
      REQUIRE(fix.mem.Read<std::uint16_t>(va_out_t1 + lane * 2U) == exp_sub);
      REQUIRE(fix.mem.Read<std::uint16_t>(va_out_t2 + lane * 2U) == exp_sub);
      REQUIRE(fix.mem.Read<std::uint16_t>(va_out_t1 + 16U + lane * 2U) == exp_rlh);
      REQUIRE(fix.mem.Read<std::uint16_t>(va_out_t2 + 16U + lane * 2U) == exp_rlh);
      REQUIRE(fix.mem.Read<std::uint16_t>(va_out_t1 + 32U + lane * 2U) == exp_srh);
      REQUIRE(fix.mem.Read<std::uint16_t>(va_out_t2 + 32U + lane * 2U) == exp_srh);
    }

    const std::uint64_t exp_cr6 = ((all_gt ? 0x8ULL : 0ULL) | (none_gt ? 0x2ULL : 0ULL)) << 4U;
    REQUIRE(cr_t1 == exp_cr6);
    REQUIRE(cr_t2 == exp_cr6);
  }

  // Part B: `lvsl` + `vperm` unaligned load & UMA `0xA0000000` dirty-table marking for
  // `dcbz128`, `stvewx`, and `stvlx128`!
  const std::vector<std::uint32_t> uma_code = {
      PpcDcbz128(0, 3),  // zeroes 128 B at (r3 & ~0x7F) and marks dirty_table[page] = 0
      PpcLvsl(3, 0, 4),  // unaligned permute control for r4
      PpcAddi(7, 4, 15),
      PpcLvx(1, 0, 4),
      PpcLvx(2, 0, 7),
      PpcVperm(4, 1, 2, 3),
      PpcStvewx(4, 0, 5),    // 4-byte store to physical mirror page B -> dirty = 0
      PpcStvlx128(4, 0, 6),  // left vector store to physical mirror page C -> dirty = 0
      k_ppc_blr,
  };
  const DualTierEntry uma_fn = fix.CompileBothTiers(uma_code, "bink_lvsl_dcbz128_uma_dirty");

  const std::uint32_t phys_base =
      fix.mem.AllocatePhysical(0x00040000U, 0x00010000U, PageAccess::kReadWrite);
  REQUIRE(phys_base != 0U);
  const std::uint32_t k_phys_src = phys_base + 0x00000U;
  const std::uint32_t k_phys_dcbz = phys_base + 0x10000U;
  const std::uint32_t k_phys_ewx = phys_base + 0x20000U;
  const std::uint32_t k_phys_vlx = phys_base + 0x30000U;

  for (std::uint32_t i = 0U; i < 48U; ++i) {
    fix.mem.Write<std::uint8_t>(k_phys_src + i, static_cast<std::uint8_t>(0x10U + i));
  }

  for (const std::uint32_t entry_pc : {uma_fn.tier1_pc, uma_fn.tier2_pc}) {
    for (std::uint32_t i = 0U; i < 256U; ++i) {
      fix.mem.Write<std::uint8_t>(k_phys_dcbz + i, 0xFFU);
    }
    // Mark physical 4 KiB pages clean (1) before JIT execution so we prove JIT stores flip to 0!
    std::uint8_t* dirty = fix.mem.dirty_table_base();
    dirty[(k_phys_dcbz & 0x1FFFFFFFU) >> 12U] = 1U;
    dirty[(k_phys_ewx & 0x1FFFFFFFU) >> 12U] = 1U;
    dirty[(k_phys_vlx & 0x1FFFFFFFU) >> 12U] = 1U;

    PPCContext ctx = fix.MakeCtx();
    ctx.r[3] = k_phys_dcbz + 0x9CU;  // unaligned inside second 128 B cache line [0x80..0xFF]
    ctx.r[4] = k_phys_src + 5U;      // unaligned +5 load via lvsl + vperm
    ctx.r[5] = k_phys_ewx + 4U;      // word 1 of v4 -> bytes [5..8] of k_phys_src + 5
    ctx.r[6] = k_phys_vlx + 8U;      // unaligned +8 stvlx128 -> writes 8 bytes [8..15]
    REQUIRE(fix.backend.Execute(&ctx, entry_pc));

    REQUIRE(dirty[(k_phys_dcbz & 0x1FFFFFFFU) >> 12U] == 0U);
    REQUIRE(dirty[(k_phys_ewx & 0x1FFFFFFFU) >> 12U] == 0U);
    REQUIRE(dirty[(k_phys_vlx & 0x1FFFFFFFU) >> 12U] == 0U);

    for (std::uint32_t i = 0U; i < 256U; ++i) {
      const std::uint8_t expected = (i >= 0x80U && i < 0x100U) ? 0x00U : 0xFFU;
      REQUIRE(fix.mem.Read<std::uint8_t>(k_phys_dcbz + i) == expected);
    }
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      REQUIRE(fix.mem.Read<std::uint8_t>(k_phys_ewx + 4U + i) ==
              fix.mem.Read<std::uint8_t>(k_phys_src + 5U + 4U + i));
    }
    for (std::uint32_t i = 0U; i < 8U; ++i) {
      REQUIRE(fix.mem.Read<std::uint8_t>(k_phys_vlx + 8U + i) ==
              fix.mem.Read<std::uint8_t>(k_phys_src + 5U + i));
    }
  }
}

TEST_CASE(
    "Bink VMX128 Primary-6 unary unpacks: raw XDK vupkhsh128/vupklsh128 vs vupkhsb128/vupklsb128",
    "[cpu][a64][bink][vmx128]") {
  BinkCpuFixture fix;

  // Exact raw XDK encodings from Diablo III Bink vertical deblocking filter (0x82D3D710):
  //   0x19C08FE4 = vupklsh128 v46, v17  (signed halfwords [4..7] -> signed 32-bit words)
  //   0x19A08FA4 = vupkhsh128 v45, v17  (signed halfwords [0..3] -> signed 32-bit words)
  // Plus raw XDK byte-unpack encodings:
  //   0x1AA0D385 = vupkhsb128 v53, v58  (signed bytes [0..7]  -> signed 16-bit halfwords)
  //   0x1B6013C4 = vupklsb128 v59, v2   (signed bytes [8..15] -> signed 16-bit halfwords)
  constexpr std::uint32_t k_lvx128_v17_r3 = EncVmx128Ls(3U, 17U, 0U, 3U);
  constexpr std::uint32_t k_lvx128_v58_r4 = EncVmx128Ls(3U, 58U, 0U, 4U);
  constexpr std::uint32_t k_lvx128_v2_r4 = EncVmx128Ls(3U, 2U, 0U, 4U);
  constexpr std::uint32_t k_stvx128_v45_r5 = EncVmx128Ls(7U, 45U, 0U, 5U);
  constexpr std::uint32_t k_stvx128_v46_r6 = EncVmx128Ls(7U, 46U, 0U, 6U);
  constexpr std::uint32_t k_stvx128_v53_r7 = EncVmx128Ls(7U, 53U, 0U, 7U);
  constexpr std::uint32_t k_stvx128_v59_r8 = EncVmx128Ls(7U, 59U, 0U, 8U);

  const std::vector<std::uint32_t> code = {
      k_lvx128_v17_r3,
      0x19C08FE4U,  // vupklsh128 v46, v17
      0x19A08FA4U,  // vupkhsh128 v45, v17
      k_stvx128_v45_r5, k_stvx128_v46_r6, k_lvx128_v58_r4, k_lvx128_v2_r4,
      0x1AA0D385U,  // vupkhsb128 v53, v58
      0x1B6013C4U,  // vupklsb128 v59, v2
      k_stvx128_v53_r7, k_stvx128_v59_r8, k_ppc_blr,
  };
  const DualTierEntry fn = fix.CompileBothTiers(code, "bink_vmx128_primary6_unpacks");

  const std::uint32_t buf_base =
      fix.mem.AllocateVirtual(0x00010000U, 0x00010000U, PageAccess::kReadWrite);
  REQUIRE(buf_base != 0U);
  const std::uint32_t in_h_va = buf_base + 0x000U;
  const std::uint32_t in_b_va = buf_base + 0x010U;
  const std::uint32_t out_hsh_va = buf_base + 0x020U;
  const std::uint32_t out_lsh_va = buf_base + 0x030U;
  const std::uint32_t out_hsb_va = buf_base + 0x040U;
  const std::uint32_t out_lsb_va = buf_base + 0x050U;

  // Include exact -144 (0xFF70) halfword that previously sign-extended as bytes (0xFFFF0070)
  // and caused an out-of-bounds SIGBUS in Diablo III's Bink deblocking clamp-table lookup!
  const std::array<std::int16_t, 8U> in_halfwords = {
      -144, 32767, -32768, 0, -1, 144, -256, 255,
  };
  for (std::size_t i = 0U; i < 8U; ++i) {
    fix.mem.Write<std::int16_t>(in_h_va + static_cast<std::uint32_t>(i * 2U), in_halfwords[i]);
  }

  const std::array<std::int8_t, 16U> in_bytes = {
      -128, -1, 0, 1, 127, -42, 42, -16, -127, -2, 2, 16, 64, -64, 126, -126,
  };
  for (std::size_t i = 0U; i < 16U; ++i) {
    fix.mem.Write<std::int8_t>(in_b_va + static_cast<std::uint32_t>(i), in_bytes[i]);
  }

  for (const std::uint32_t entry_pc : {fn.tier1_pc, fn.tier2_pc}) {
    for (std::uint32_t off = 0x020U; off < 0x060U; off += 4U) {
      fix.mem.Write<std::uint32_t>(buf_base + off, 0xDEADBEEFU);
    }

    PPCContext ctx = fix.MakeCtx();
    ctx.r[3] = in_h_va;
    ctx.r[4] = in_b_va;
    ctx.r[5] = out_hsh_va;
    ctx.r[6] = out_lsh_va;
    ctx.r[7] = out_hsb_va;
    ctx.r[8] = out_lsb_va;
    REQUIRE(fix.backend.Execute(&ctx, entry_pc));

    // vupkhsh128: halfwords [0..3] sign-extended to 32-bit signed integers.
    for (std::size_t i = 0U; i < 4U; ++i) {
      const auto got = fix.mem.Read<std::int32_t>(out_hsh_va + static_cast<std::uint32_t>(i * 4U));
      CHECK(got == static_cast<std::int32_t>(in_halfwords[i]));
    }
    // vupklsh128: halfwords [4..7] sign-extended to 32-bit signed integers.
    for (std::size_t i = 0U; i < 4U; ++i) {
      const auto got = fix.mem.Read<std::int32_t>(out_lsh_va + static_cast<std::uint32_t>(i * 4U));
      CHECK(got == static_cast<std::int32_t>(in_halfwords[4U + i]));
    }
    // vupkhsb128: bytes [0..7] sign-extended to 16-bit signed halfwords.
    for (std::size_t i = 0U; i < 8U; ++i) {
      const auto got = fix.mem.Read<std::int16_t>(out_hsb_va + static_cast<std::uint32_t>(i * 2U));
      CHECK(got == static_cast<std::int16_t>(in_bytes[i]));
    }
    // vupklsb128: bytes [8..15] sign-extended to 16-bit signed halfwords.
    for (std::size_t i = 0U; i < 8U; ++i) {
      const auto got = fix.mem.Read<std::int16_t>(out_lsb_va + static_cast<std::uint32_t>(i * 2U));
      CHECK(got == static_cast<std::int16_t>(in_bytes[8U + i]));
    }
  }
}
