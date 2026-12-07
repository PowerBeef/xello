// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/clock.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/a64_cpu_features.h"
#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/hir/hir_pass.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/cpu/ppc/ppc_decoder.h"
#include "xello/cpu/ppc/ppc_fpscr.h"
#include "xello/cpu/ppc/ppc_frontend.h"
#include "xello/memory/memory.h"

#include "../equivalence_classes.h"

#include <array>
#include <atomic>
#include <bit>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <thread>
#include <vector>

namespace {

using namespace xello::cpu::a64;
using namespace xello::cpu::hir;
using namespace xello::cpu::ppc;
using namespace xello::memory;

// ============================================================================
// Xenon PPC64 + VMX128 Mini-Assembler (Verified Against ppc_decoder.cc)
// ============================================================================

constexpr std::uint32_t k_blr = 0x4E800020U;
constexpr std::uint32_t k_bctr = 0x4E800420U;
constexpr std::uint32_t k_bctrl = 0x4E800421U;

constexpr std::uint32_t ArithRightShift32(std::uint32_t v, std::uint32_t sh) noexcept {
  if (sh >= 32U) {
    return ((v & 0x80000000U) != 0U) ? 0xFFFFFFFFU : 0U;
  }
  if (sh == 0U) {
    return v;
  }
  const std::uint32_t fill = ((v & 0x80000000U) != 0U) ? (~0U << (32U - sh)) : 0U;
  return (v >> sh) | fill;
}

constexpr std::uint64_t ArithRightShift64(std::uint64_t v, std::uint64_t sh) noexcept {
  if (sh >= 64U) {
    return ((v & 0x8000000000000000ULL) != 0ULL) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
  }
  if (sh == 0U) {
    return v;
  }
  const std::uint64_t fill = ((v & 0x8000000000000000ULL) != 0ULL) ? (~0ULL << (64U - sh)) : 0ULL;
  return (v >> sh) | fill;
}

constexpr std::uint32_t EncD(std::uint32_t op, std::uint32_t rt, std::uint32_t ra,
                             std::int32_t imm) noexcept {
  return (op << 26U) | ((rt & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(imm) & 0xFFFFU);
}

constexpr std::uint32_t EncDs(std::uint32_t op, std::uint32_t rt, std::uint32_t ra,
                              std::int32_t disp, std::uint32_t xo2) noexcept {
  return (op << 26U) | ((rt & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(disp) & 0xFFFCU) | (xo2 & 3U);
}

constexpr std::uint32_t EncX(std::uint32_t op, std::uint32_t rt, std::uint32_t ra, std::uint32_t rb,
                             std::uint32_t xo, bool rc = false) noexcept {
  return (op << 26U) | ((rt & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | ((rb & 0x1FU) << 11U) |
         ((xo & 0x3FFU) << 1U) | (rc ? 1U : 0U);
}

constexpr std::uint32_t EncXo(std::uint32_t rt, std::uint32_t ra, std::uint32_t rb,
                              std::uint32_t xo, bool oe = false, bool rc = false) noexcept {
  return EncX(31U, rt, ra, rb, xo | (oe ? 512U : 0U), rc);
}

constexpr std::uint32_t EncA(std::uint32_t op, std::uint32_t frt, std::uint32_t fra,
                             std::uint32_t frb, std::uint32_t frc, std::uint32_t xo,
                             bool rc = false) noexcept {
  return (op << 26U) | ((frt & 0x1FU) << 21U) | ((fra & 0x1FU) << 16U) | ((frb & 0x1FU) << 11U) |
         ((frc & 0x1FU) << 6U) | ((xo & 0x1FU) << 1U) | (rc ? 1U : 0U);
}

constexpr std::uint32_t EncB(std::int32_t rel_bytes, bool aa = false, bool lk = false) noexcept {
  return (18U << 26U) | (static_cast<std::uint32_t>(rel_bytes) & 0x03FFFFFCU) | (aa ? 2U : 0U) |
         (lk ? 1U : 0U);
}

constexpr std::uint32_t EncBc(std::uint32_t bo, std::uint32_t bi, std::int32_t rel_bytes,
                              bool aa = false, bool lk = false) noexcept {
  return (16U << 26U) | ((bo & 0x1FU) << 21U) | ((bi & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(rel_bytes) & 0xFFFCU) | (aa ? 2U : 0U) | (lk ? 1U : 0U);
}

constexpr std::uint32_t EncM(std::uint32_t op, std::uint32_t rs, std::uint32_t ra,
                             std::uint32_t sh_or_rb, std::uint32_t mb, std::uint32_t me,
                             bool rc = false) noexcept {
  return (op << 26U) | ((rs & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | ((sh_or_rb & 0x1FU) << 11U) |
         ((mb & 0x1FU) << 6U) | ((me & 0x1FU) << 1U) | (rc ? 1U : 0U);
}

constexpr std::uint32_t EncMd(std::uint32_t rs, std::uint32_t ra, std::uint32_t sh, std::uint32_t m,
                              std::uint32_t md_xo, bool rc = false) noexcept {
  const std::uint32_t sh_bits = ((sh & 0x1FU) << 11U) | (((sh >> 5U) & 1U) << 1U);
  const std::uint32_t m_bits = ((m & 0x1FU) << 6U) | (m & 0x20U);
  return (30U << 26U) | ((rs & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | sh_bits | m_bits |
         ((md_xo & 7U) << 2U) | (rc ? 1U : 0U);
}

constexpr std::uint32_t EncMds(std::uint32_t rs, std::uint32_t ra, std::uint32_t rb,
                               std::uint32_t m, std::uint32_t mds_xo, bool rc = false) noexcept {
  const std::uint32_t m_bits = ((m & 0x1FU) << 6U) | (m & 0x20U);
  return (30U << 26U) | ((rs & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | ((rb & 0x1FU) << 11U) |
         m_bits | ((mds_xo & 0xFU) << 1U) | (rc ? 1U : 0U);
}

constexpr std::uint32_t EncSpr(std::uint32_t reg, std::uint32_t spr, std::uint32_t xo) noexcept {
  const std::uint32_t lo5 = spr & 0x1FU;
  const std::uint32_t hi5 = (spr >> 5U) & 0x1FU;
  return (31U << 26U) | ((reg & 0x1FU) << 21U) | (lo5 << 16U) | (hi5 << 11U) |
         ((xo & 0x3FFU) << 1U);
}

constexpr std::uint32_t EncSradi(std::uint32_t ra, std::uint32_t rs, std::uint32_t sh,
                                 bool rc = false) noexcept {
  return (31U << 26U) | ((rs & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | ((sh & 0x1FU) << 11U) |
         (413U << 2U) | (((sh >> 5U) & 1U) << 1U) | (rc ? 1U : 0U);
}

constexpr std::uint32_t EncVd128(std::uint32_t vd) noexcept {
  return ((vd & 0x1FU) << 21U) | ((vd & 0x60U) >> 3U);
}

constexpr std::uint32_t EncVa128(std::uint32_t va) noexcept {
  return ((va & 0x1FU) << 16U) | (va & 0x20U) | ((va & 0x40U) << 4U);
}

constexpr std::uint32_t EncVb128(std::uint32_t vb) noexcept {
  return ((vb & 0x1FU) << 11U) | ((vb & 0x60U) >> 5U);
}

constexpr std::uint32_t EncVx(std::uint32_t vd, std::uint32_t va, std::uint32_t vb,
                              std::uint32_t xo) noexcept {
  return (4U << 26U) | ((vd & 0x1FU) << 21U) | ((va & 0x1FU) << 16U) | ((vb & 0x1FU) << 11U) |
         (xo & 0x7FFU);
}

constexpr std::uint32_t EncVa(std::uint32_t vd, std::uint32_t va, std::uint32_t vb,
                              std::uint32_t vc_or_sh, std::uint32_t xo) noexcept {
  return (4U << 26U) | ((vd & 0x1FU) << 21U) | ((va & 0x1FU) << 16U) | ((vb & 0x1FU) << 11U) |
         ((vc_or_sh & 0x1FU) << 6U) | (xo & 0x3FU);
}

constexpr std::uint32_t EncVx128Ls(std::uint32_t vd, std::uint32_t ra, std::uint32_t rb,
                                   std::uint32_t slot) noexcept {
  return (4U << 26U) | EncVd128(vd) | ((ra & 0x1FU) << 16U) | ((rb & 0x1FU) << 11U) |
         ((slot & 0x1FU) << 6U) | 3U;
}

constexpr std::uint32_t EncVx128P5(std::uint32_t vd, std::uint32_t va, std::uint32_t vb,
                                   std::uint32_t xop) noexcept {
  return (5U << 26U) | EncVd128(vd) | EncVa128(va) | EncVb128(vb) | (xop & 0x3D0U);
}

constexpr std::uint32_t EncVperm128(std::uint32_t vd, std::uint32_t va, std::uint32_t vb,
                                    std::uint32_t vc_lo3) noexcept {
  return (5U << 26U) | EncVd128(vd) | EncVa128(va) | EncVb128(vb) | ((vc_lo3 & 7U) << 6U);
}

constexpr std::uint32_t EncVx128P6(std::uint32_t vd, std::uint32_t va, std::uint32_t vb,
                                   std::uint32_t slot) noexcept {
  return (6U << 26U) | EncVd128(vd) | EncVa128(va) | EncVb128(vb) | ((slot & 0xFU) << 6U);
}

constexpr std::uint32_t EncVx128P6Shift(std::uint32_t vd, std::uint32_t va, std::uint32_t vb,
                                        std::uint32_t xop) noexcept {
  return (6U << 26U) | EncVd128(vd) | EncVa128(va) | EncVb128(vb) | (xop & 0x3D0U);
}

constexpr std::uint32_t EncVpermwi128(std::uint32_t vd, std::uint32_t vb,
                                      std::uint8_t perm) noexcept {
  return (6U << 26U) | EncVd128(vd) | EncVb128(vb) |
         ((static_cast<std::uint32_t>(perm) & 0xE0U) << 1U) |
         ((static_cast<std::uint32_t>(perm) & 0x1FU) << 16U) | 0x210U;
}

constexpr std::uint32_t EncVpkd3d128(std::uint32_t vd, std::uint32_t vb, std::uint32_t d3d_type,
                                     std::uint32_t d3d_pack, std::uint32_t d3d_rot) noexcept {
  const std::uint32_t uimm = ((d3d_type & 7U) << 2U) | (d3d_pack & 3U);
  return (6U << 26U) | EncVd128(vd) | (uimm << 16U) | EncVb128(vb) | ((d3d_rot & 3U) << 6U) |
         0x610U;
}

constexpr std::uint32_t EncVrlimi128(std::uint32_t vd, std::uint32_t vb, std::uint32_t mask4,
                                     std::uint32_t rot) noexcept {
  return (6U << 26U) | EncVd128(vd) | ((mask4 & 0xFU) << 16U) | EncVb128(vb) | ((rot & 3U) << 6U) |
         0x710U;
}

constexpr std::uint32_t EncVx128P6Unary(std::uint32_t vd, std::uint32_t uimm5, std::uint32_t vb,
                                        std::uint32_t slot) noexcept {
  return (6U << 26U) | EncVd128(vd) | ((uimm5 & 0x1FU) << 16U) | EncVb128(vb) |
         ((slot & 0x1FU) << 6U) | 0x30U;
}

// ============================================================================
// End-to-End PPC64 -> HIR -> PassManager -> A64 MAP_JIT Execution Harness
// ============================================================================

struct PpcE2eHarness {
  Memory mem;
  A64Backend backend;
  std::uint32_t next_code_pc = 0x82000000U;
  std::uint32_t code_region_end = 0x82100000U;

  explicit PpcE2eHarness(const A64BackendConfig& cfg = {}) {
    REQUIRE(mem.Initialize());
    REQUIRE(mem.AllocateAt(0x82000000U, 0x00100000U, PageAccess::kExecuteReadWrite));
    A64BackendConfig effective = cfg;
    if (effective.code_cache_size == default_jit_pool_bytes) {
      effective.code_cache_size = 16ULL * 1024ULL * 1024ULL;
    }
    REQUIRE(backend.Initialize(&mem, effective));
  }

  std::uint32_t CompilePpc(std::span<const std::uint32_t> insns, std::uint32_t fixed_pc = 0U,
                           bool store_all_ctx = false) {
    const std::uint32_t start_pc = (fixed_pc != 0U) ? fixed_pc : next_code_pc;
    const auto byte_len = static_cast<std::uint32_t>(insns.size() * 4U);
    REQUIRE(start_pc + byte_len <= code_region_end);
    for (std::size_t i = 0U; i < insns.size(); ++i) {
      mem.Write<std::uint32_t>(start_pc + static_cast<std::uint32_t>(i * 4U), insns[i]);
    }
    if (fixed_pc == 0U) {
      next_code_pc = (start_pc + byte_len + 0x3FU) & ~0x3FU;
    }

    HIRBuilder builder;
    PpcFrontendOptions fopts{};
    fopts.optimize = true;
    fopts.validate_hir = true;
    fopts.store_all_context_values = store_all_ctx;

    const PpcTranslateResult tr =
        PpcFrontend::TranslateFunction(mem, start_pc, start_pc + byte_len, builder, fopts);
    INFO("TranslateFunction error: " << tr.error);
    REQUIRE(tr.ok);
    REQUIRE(tr.unimplemented_opcodes.empty());

    const A64CompileResult cr = backend.CompileHIR(builder.Module(), start_pc, "e2e_ppc.xex");
    INFO("CompileHIR error: " << cr.error);
    REQUIRE(cr.ok);
    REQUIRE(cr.host_code != nullptr);
    return start_pc;
  }

  void RunPpc(std::span<const std::uint32_t> insns, PPCContext& ctx, bool store_all_ctx = false) {
    const std::uint32_t pc = CompilePpc(insns, 0U, store_all_ctx);
    REQUIRE(backend.Execute(&ctx, pc));
  }
};

// Standard FIPS 180-4 SHA-256 initial state & round constants.
constexpr std::array<std::uint32_t, 8> k_sha256_init_h = {
    0x6A09E667U, 0xBB67AE85U, 0x3C6EF372U, 0xA54FF53AU,
    0x510E527FU, 0x9B05688CU, 0x1F83D9ABU, 0x5BE0CD19U,
};

constexpr std::array<std::uint32_t, 64> k_sha256_k = {
    0x428A2F98U, 0x71374491U, 0xB5C0FBCFU, 0xE9B5DBA5U, 0x3956C25BU, 0x59F111F1U, 0x923F82A4U,
    0xAB1C5ED5U, 0xD807AA98U, 0x12835B01U, 0x243185BEU, 0x550C7DC3U, 0x72BE5D74U, 0x80DEB1FEU,
    0x9BDC06A7U, 0xC19BF174U, 0xE49B69C1U, 0xEFBE4786U, 0x0FC19DC6U, 0x240CA1CCU, 0x2DE92C6FU,
    0x4A7484AAU, 0x5CB0A9DCU, 0x76F988DAU, 0x983E5152U, 0xA831C66DU, 0xB00327C8U, 0xBF597FC7U,
    0xC6E00BF3U, 0xD5A79147U, 0x06CA6351U, 0x14292967U, 0x27B70A85U, 0x2E1B2138U, 0x4D2C6DFCU,
    0x53380D13U, 0x650A7354U, 0x766A0ABBU, 0x81C2C92EU, 0x92722C85U, 0xA2BFE8A1U, 0xA81A664BU,
    0xC24B8B70U, 0xC76C51A3U, 0xD192E819U, 0xD6990624U, 0xF40E3585U, 0x106AA070U, 0x19A4C116U,
    0x1E376C08U, 0x2748774CU, 0x34B0BCB5U, 0x391C0CB3U, 0x4ED8AA4AU, 0x5B9CCA4FU, 0x682E6FF3U,
    0x748F82EEU, 0x78A5636FU, 0x84C87814U, 0x8CC70208U, 0x90BEFFFAU, 0xA4506CEBU, 0xBEF9A3F7U,
    0xC67178F2U,
};

// Builds real PPC64 FIPS 180-4 SHA-256 block compression kernel.
// Guest ABI: r3=H[8], r4=M[16], r5=K[64], r6=W[64] scratch (all big-endian u32 arrays).
std::vector<std::uint32_t> BuildPpcSha256CompressProgram() {
  std::vector<std::uint32_t> p;
  auto emit = [&](std::uint32_t w) { p.push_back(w); };
  auto cur_off = [&]() -> std::int32_t { return static_cast<std::int32_t>(p.size() * 4U); };

  // 1. Copy M[0..15] -> W[0..15]
  emit(EncD(14U, 7U, 0U, 16));  // li r7, 16
  emit(EncSpr(7U, 9U, 467U));   // mtctr r7
  emit(EncD(14U, 8U, 0U, 0));   // li r8, 0
  const std::int32_t l_copy = cur_off();
  emit(EncX(31U, 9U, 4U, 8U, 23U));   // lwzx r9, r4, r8
  emit(EncX(31U, 9U, 6U, 8U, 151U));  // stwx r9, r6, r8
  emit(EncD(14U, 8U, 8U, 4));         // addi r8, r8, 4
  emit(EncBc(16U, 0U, l_copy - cur_off()));

  // 2. Message schedule W[16..63] (r8 starts at 64)
  emit(EncD(14U, 7U, 0U, 48));  // li r7, 48
  emit(EncSpr(7U, 9U, 467U));   // mtctr r7
  const std::int32_t l_exp = cur_off();
  emit(EncD(14U, 9U, 8U, -60));             // addi r9, r8, -60
  emit(EncX(31U, 9U, 6U, 9U, 23U));         // lwzx r9, r6, r9  (w[i-15])
  emit(EncM(21U, 9U, 10U, 25U, 0U, 31U));   // rotrwi r10, r9, 7
  emit(EncM(21U, 9U, 11U, 14U, 0U, 31U));   // rotrwi r11, r9, 18
  emit(EncX(31U, 10U, 10U, 11U, 316U));     // xor r10, r10, r11
  emit(EncM(21U, 9U, 11U, 29U, 3U, 31U));   // srwi r11, r9, 3
  emit(EncX(31U, 10U, 10U, 11U, 316U));     // xor r10, r10, r11 (s0)
  emit(EncD(14U, 9U, 8U, -8));              // addi r9, r8, -8
  emit(EncX(31U, 9U, 6U, 9U, 23U));         // lwzx r9, r6, r9  (w[i-2])
  emit(EncM(21U, 9U, 11U, 15U, 0U, 31U));   // rotrwi r11, r9, 17
  emit(EncM(21U, 9U, 12U, 13U, 0U, 31U));   // rotrwi r12, r9, 19
  emit(EncX(31U, 11U, 11U, 12U, 316U));     // xor r11, r11, r12
  emit(EncM(21U, 9U, 12U, 22U, 10U, 31U));  // srwi r12, r9, 10
  emit(EncX(31U, 11U, 11U, 12U, 316U));     // xor r11, r11, r12 (s1)
  emit(EncD(14U, 9U, 8U, -64));             // addi r9, r8, -64
  emit(EncX(31U, 9U, 6U, 9U, 23U));         // lwzx r9, r6, r9  (w[i-16])
  emit(EncD(14U, 12U, 8U, -28));            // addi r12, r8, -28
  emit(EncX(31U, 12U, 6U, 12U, 23U));       // lwzx r12, r6, r12 (w[i-7])
  emit(EncXo(9U, 9U, 10U, 266U));           // add r9, r9, s0
  emit(EncXo(9U, 9U, 12U, 266U));           // add r9, r9, w[i-7]
  emit(EncXo(9U, 9U, 11U, 266U));           // add r9, r9, s1
  emit(EncX(31U, 9U, 6U, 8U, 151U));        // stwx r9, r6, r8
  emit(EncD(14U, 8U, 8U, 4));               // addi r8, r8, 4
  emit(EncBc(16U, 0U, l_exp - cur_off()));

  // 3. Load a..h into r14..r21
  for (std::uint32_t i = 0U; i < 8U; ++i) {
    emit(EncD(32U, 14U + i, 3U, static_cast<std::int32_t>(i * 4U)));
  }

  // 4. 64 compression rounds
  emit(EncD(14U, 7U, 0U, 64));  // li r7, 64
  emit(EncSpr(7U, 9U, 467U));   // mtctr r7
  emit(EncD(14U, 8U, 0U, 0));   // li r8, 0
  const std::int32_t l_round = cur_off();
  // S1 = ROTR(e,6) ^ ROTR(e,11) ^ ROTR(e,25)
  emit(EncM(21U, 18U, 9U, 26U, 0U, 31U));
  emit(EncM(21U, 18U, 10U, 21U, 0U, 31U));
  emit(EncX(31U, 9U, 9U, 10U, 316U));
  emit(EncM(21U, 18U, 10U, 7U, 0U, 31U));
  emit(EncX(31U, 9U, 9U, 10U, 316U));
  // ch = (e & f) ^ (~e & g)
  emit(EncX(31U, 18U, 10U, 19U, 28U));   // and r10, r18, r19
  emit(EncX(31U, 20U, 11U, 18U, 60U));   // andc r11, r20, r18
  emit(EncX(31U, 10U, 10U, 11U, 316U));  // xor r10, r10, r11
  // temp1 = h + S1 + ch + K[i] + W[i]
  emit(EncX(31U, 11U, 5U, 8U, 23U));  // lwzx r11, r5, r8
  emit(EncX(31U, 12U, 6U, 8U, 23U));  // lwzx r12, r6, r8
  emit(EncXo(9U, 9U, 21U, 266U));
  emit(EncXo(9U, 9U, 10U, 266U));
  emit(EncXo(9U, 9U, 11U, 266U));
  emit(EncXo(9U, 9U, 12U, 266U));
  // S0 = ROTR(a,2) ^ ROTR(a,13) ^ ROTR(a,22)
  emit(EncM(21U, 14U, 10U, 30U, 0U, 31U));
  emit(EncM(21U, 14U, 11U, 19U, 0U, 31U));
  emit(EncX(31U, 10U, 10U, 11U, 316U));
  emit(EncM(21U, 14U, 11U, 10U, 0U, 31U));
  emit(EncX(31U, 10U, 10U, 11U, 316U));
  // maj = (a & b) ^ (a & c) ^ (b & c)
  emit(EncX(31U, 14U, 11U, 15U, 28U));
  emit(EncX(31U, 14U, 12U, 16U, 28U));
  emit(EncX(31U, 11U, 11U, 12U, 316U));
  emit(EncX(31U, 15U, 12U, 16U, 28U));
  emit(EncX(31U, 11U, 11U, 12U, 316U));
  // temp2 = S0 + maj
  emit(EncXo(10U, 10U, 11U, 266U));
  // State rotate
  emit(EncX(31U, 20U, 21U, 20U, 444U));  // h = g
  emit(EncX(31U, 19U, 20U, 19U, 444U));  // g = f
  emit(EncX(31U, 18U, 19U, 18U, 444U));  // f = e
  emit(EncXo(18U, 17U, 9U, 266U));       // e = d + temp1
  emit(EncM(21U, 18U, 18U, 0U, 0U, 31U));
  emit(EncX(31U, 16U, 17U, 16U, 444U));  // d = c
  emit(EncX(31U, 15U, 16U, 15U, 444U));  // c = b
  emit(EncX(31U, 14U, 15U, 14U, 444U));  // b = a
  emit(EncXo(14U, 9U, 10U, 266U));       // a = temp1 + temp2
  emit(EncM(21U, 14U, 14U, 0U, 0U, 31U));
  emit(EncD(14U, 8U, 8U, 4));
  emit(EncBc(16U, 0U, l_round - cur_off()));

  // 5. H[i] += working[i]
  for (std::uint32_t i = 0U; i < 8U; ++i) {
    const auto disp = static_cast<std::int32_t>(i * 4U);
    emit(EncD(32U, 9U, 3U, disp));
    emit(EncXo(9U, 9U, 14U + i, 266U));
    emit(EncD(36U, 9U, 3U, disp));
  }
  emit(k_blr);
  return p;
}

// Builds real Xenon VMX128 2-bone 4x4 matrix-vector vertex skinning kernel (7-bit v64..v78).
// Guest ABI: r3=in_verts, r4=in_weights, r5=bone_mats (2x 4x4), r6=out_verts, r7=count.
std::vector<std::uint32_t> BuildVmx128SkinningProgram() {
  std::vector<std::uint32_t> p;
  auto emit = [&](std::uint32_t w) { p.push_back(w); };
  auto cur_off = [&]() -> std::int32_t { return static_cast<std::int32_t>(p.size() * 4U); };

  // Load 8 rows of bone matrices M0 (v64..v67) and M1 (v68..v71) via lvx128.
  for (std::uint32_t row = 0U; row < 8U; ++row) {
    emit(EncD(14U, 8U, 0U, static_cast<std::int32_t>(row * 16U)));
    emit(EncVx128Ls(64U + row, 5U, 8U, 3U));  // lvx128 v(64+row), r5, r8
  }

  emit(EncSpr(7U, 9U, 467U));  // mtctr r7
  emit(EncD(14U, 8U, 0U, 0));  // li r8, 0
  const std::int32_t l_loop = cur_off();
  emit(EncVx128Ls(72U, 3U, 8U, 3U));         // lvx128 v72, r3, r8 (vertex)
  emit(EncVx128Ls(73U, 4U, 8U, 3U));         // lvx128 v73, r4, r8 (weights)
  emit(EncVx128P5(74U, 64U, 72U, 464U));     // vmsum4fp128 v74, v64, v72 (x0)
  emit(EncVx128P5(75U, 65U, 72U, 464U));     // vmsum4fp128 v75, v65, v72 (y0)
  emit(EncVrlimi128(74U, 75U, 0x4U, 0U));    // insert Y
  emit(EncVx128P5(76U, 66U, 72U, 464U));     // vmsum4fp128 v76, v66, v72 (z0)
  emit(EncVrlimi128(74U, 76U, 0x2U, 0U));    // insert Z
  emit(EncVx128P5(77U, 67U, 72U, 464U));     // vmsum4fp128 v77, v67, v72 (w0)
  emit(EncVrlimi128(74U, 77U, 0x1U, 0U));    // insert W -> v74 = M0 * v
  emit(EncVx128P5(78U, 68U, 72U, 464U));     // vmsum4fp128 v78, v68, v72 (x1)
  emit(EncVx128P5(75U, 69U, 72U, 464U));     // y1
  emit(EncVrlimi128(78U, 75U, 0x4U, 0U));    // insert Y
  emit(EncVx128P5(76U, 70U, 72U, 464U));     // z1
  emit(EncVrlimi128(78U, 76U, 0x2U, 0U));    // insert Z
  emit(EncVx128P5(77U, 71U, 72U, 464U));     // w1
  emit(EncVrlimi128(78U, 77U, 0x1U, 0U));    // insert W -> v78 = M1 * v
  emit(EncVx128P6Unary(75U, 0U, 73U, 28U));  // vspltw128 v75, v73, 0 (w0)
  emit(EncVx128P6Unary(76U, 1U, 73U, 28U));  // vspltw128 v76, v73, 1 (w1)
  emit(EncVx128P5(74U, 74U, 75U, 144U));     // vmulfp128 v74, v74, v75 (p0*w0)
  emit(EncVx128P5(74U, 78U, 76U, 208U));     // vmaddfp128 v74, v78, v76 (p1*w1 + p0*w0)
  emit(EncVx128Ls(74U, 6U, 8U, 7U));         // stvx128 v74, r6, r8
  emit(EncD(14U, 8U, 8U, 16));               // addi r8, r8, 16
  emit(EncBc(16U, 0U, l_loop - cur_off()));  // bdnz l_loop
  emit(k_blr);
  return p;
}

// Builds real PPC64 lwarx/stwcx. lock-free MPSC ticket queue kernel.
// Guest ABI: r3=tail_counter_ea, r4=ring_ea, r5=thread_tag, r6=ops_per_thread.
std::vector<std::uint32_t> BuildPpcLockFreeQueueProgram() {
  std::vector<std::uint32_t> p;
  auto emit = [&](std::uint32_t w) { p.push_back(w); };
  auto cur_off = [&]() -> std::int32_t { return static_cast<std::int32_t>(p.size() * 4U); };

  emit(EncSpr(6U, 9U, 467U));  // mtctr r6
  emit(EncD(14U, 7U, 0U, 0));  // li r7, 0
  emit(EncD(14U, 11U, 0U, 1));
  const std::int32_t l_outer = cur_off();
  const std::int32_t l_retry = cur_off();
  emit(EncX(31U, 8U, 3U, 7U, 20U));                 // lwarx r8, r3, r7
  emit(EncD(14U, 9U, 8U, 1));                       // addi r9, r8, 1
  emit(EncX(31U, 9U, 3U, 7U, 150U, true));          // stwcx. r9, r3, r7
  emit(EncBc(4U, 2U, l_retry - cur_off()));         // bne cr0, l_retry
  emit((31U << 26U) | (1U << 21U) | (598U << 1U));  // lwsync
  emit(EncM(21U, 8U, 10U, 2U, 0U, 29U));            // rlwinm r10, r8, 2, 0, 29 (idx * 4)
  emit(EncX(31U, 5U, 9U, 11U, 444U));               // or r9, r5, r11
  emit(EncX(31U, 9U, 4U, 10U, 151U));               // stwx r9, r4, r10
  emit(EncD(14U, 11U, 11U, 1));                     // addi r11, r11, 1
  emit(EncBc(16U, 0U, l_outer - cur_off()));        // bdnz l_outer
  emit(k_blr);
  return p;
}

}  // namespace

// ============================================================================
// 1. Integer ALU, Carry/Overflow, Rc CR0, Mul/Div, Sign-Ext, Bitops, CR, SPR
// ============================================================================

TEST_CASE("PPC64->A64 E2E: Integer ALU, carry/overflow, Rc CR0, mul/div, bitops, CR, SPR, mftb",
          "[ppc][a64][e2e]") {
  PpcE2eHarness fx;

  // 1A. Immediate arithmetic, carry, overflow, Rc CR0
  {
    const std::vector<std::uint32_t> code = {
        EncD(14U, 3U, 0U, -100),    // li r3, -100
        EncD(15U, 4U, 0U, 0x1234),  // lis r4, 0x1234
        EncD(14U, 5U, 4U, 0x5678),  // addi r5, r4, 0x5678
        EncD(15U, 6U, 5U, -1),      // addis r6, r5, -1 -> 0x12335678
        EncD(7U, 7U, 3U, -7),       // mulli r7, r3, -7 -> 700
        EncD(12U, 8U, 10U, 5),      // addic r8, r10 (0xFFFFFFFFFFFFFFFD), 5 -> 2, CA=1
        EncD(13U, 9U, 11U, -10),    // addic. r9, r11 (10), -10 -> 0, CA=1, CR0=EQ
        EncD(8U, 12U, 13U, 100),    // subfic r12, r13 (40), 100 -> 60, CA=1
        EncD(8U, 14U, 13U, 20),     // subfic r14, r13 (40), 20 -> -20, CA=0
        k_blr,
    };
    PPCContext ctx{};
    ctx.r[10] = 0xFFFFFFFFFFFFFFFDULL;
    ctx.r[11] = 10ULL;
    ctx.r[13] = 40ULL;
    fx.RunPpc(code, ctx);
    CHECK(static_cast<std::int64_t>(ctx.r[3]) == -100LL);
    CHECK(ctx.r[4] == 0x12340000ULL);
    CHECK(ctx.r[5] == 0x12345678ULL);
    CHECK(ctx.r[6] == 0x12335678ULL);
    CHECK(ctx.r[7] == 700ULL);
    CHECK(ctx.r[8] == 2ULL);
    CHECK(ctx.r[9] == 0ULL);
    CHECK(ctx.r[12] == 60ULL);
    CHECK(static_cast<std::int64_t>(ctx.r[14]) == -20LL);
    CHECK(ctx.xer_ca == 0U);
    CHECK(ctx.cr_fields[0] == cr_eq_mask);
  }

  // 1B. Multi-precision 128-bit add/sub (addc/adde/addze/addme/subfc/subfe/subfze/subfme/neg + OE)
  {
    const std::vector<std::uint32_t> code = {
        EncXo(5U, 3U, 4U, 10U, false, false),      // addc r5, r3, r4 (lo sum, CA=1)
        EncXo(6U, 7U, 8U, 138U, false, true),      // adde. r6, r7, r8 (hi + CA)
        EncXo(9U, 10U, 0U, 202U, false, false),    // addze r9, r10 (r10 + CA)
        EncXo(11U, 12U, 0U, 234U, false, false),   // addme r11, r12 (r12 - 1 + CA)
        EncXo(13U, 14U, 15U, 8U, false, false),    // subfc r13, r14, r15 (r15 - r14)
        EncXo(16U, 17U, 18U, 136U, false, false),  // subfe r16, r17, r18 (~r17 + r18 + CA)
        EncXo(19U, 20U, 0U, 200U, false, false),   // subfze r19, r20 (~r20 + CA)
        EncXo(21U, 22U, 0U, 232U, false, false),   // subfme r21, r22 (~r22 - 1 + CA)
        EncXo(23U, 24U, 0U, 104U, true,
              true),  // nego. r23, r24 (INT64_MIN -> OV=1, SO=1, CR0=LT|SO)
        k_blr,
    };
    PPCContext ctx{};
    ctx.r[3] = 0xFFFFFFFFFFFFFFFFULL;
    ctx.r[4] = 0x0000000000000005ULL;  // addc -> 4, CA=1
    ctx.r[7] = 100ULL;
    ctx.r[8] = 200ULL;  // adde -> 301, CA=0
    ctx.r[10] = 50ULL;  // addze -> 50, CA=0
    ctx.r[12] = 10ULL;  // addme -> 9, CA=1 (10 + ~0 + 0 carries!)
    ctx.r[14] = 30ULL;
    ctx.r[15] = 100ULL;  // subfc 100 - 30 = 70, CA=1
    ctx.r[17] = 5ULL;
    ctx.r[18] = 20ULL;                  // subfe 20 - 5 = 15, CA=1
    ctx.r[20] = 0ULL;                   // subfze ~0 + 1 = 0, CA=1
    ctx.r[22] = 1ULL;                   // subfme ~1 - 1 + 1 = ~1 = -2, CA=1
    ctx.r[24] = 0xFFFFFFFF80000000ULL;  // nego. -> INT32_MIN in low32 (MSR[SF]=0), OV=1, SO=1
    fx.RunPpc(code, ctx);
    CHECK(ctx.r[5] == 4ULL);
    CHECK(ctx.r[6] == 301ULL);
    CHECK(ctx.r[9] == 50ULL);
    CHECK(ctx.r[11] == 9ULL);
    CHECK(ctx.r[13] == 70ULL);
    CHECK(ctx.r[16] == 15ULL);
    CHECK(ctx.r[19] == 0ULL);
    CHECK(static_cast<std::int64_t>(ctx.r[21]) == -2LL);
    CHECK(ctx.r[23] == 0x0000000080000000ULL);
    CHECK(ctx.xer_ov == 1U);
    CHECK(ctx.xer_so == 1U);
    CHECK(ctx.cr_fields[0] == (cr_lt_mask | cr_so_mask));
  }

  // 1C. Signed 32-bit overflow (MSR[SF]=0) on addo. / subfo. + sticky XER.SO + 32-bit CR0
  {
    const std::vector<std::uint32_t> code = {
        EncXo(5U, 3U, 4U, 266U, true, true),  // addo. r5, INT32_MAX, 1 -> OV=1, SO=1, CR0=LT|SO
        EncXo(6U, 3U, 3U, 40U, true, true),   // subfo. r6, r3, r3 -> 0, OV=0, SO stays 1!
        EncXo(7U, 8U, 9U, 40U, false, true),  // subf. r7, r8, r9 -> 0x00000000FFFFFFFF (-1 in 32b)
        k_blr,
    };
    PPCContext ctx{};
    ctx.r[3] = 0x000000007FFFFFFFULL;
    ctx.r[4] = 1ULL;
    ctx.r[8] = 0x0000000000000005ULL;
    ctx.r[9] = 0x0000000100000004ULL;
    fx.RunPpc(code, ctx);
    CHECK(ctx.r[5] == 0x0000000080000000ULL);
    CHECK(ctx.r[6] == 0ULL);
    CHECK(ctx.r[7] == 0x00000000FFFFFFFFULL);
    CHECK(ctx.xer_ov == 0U);
    CHECK(ctx.xer_so == 1U);
    CHECK(ctx.cr_fields[0] == (cr_lt_mask | cr_so_mask));
  }

  // 1D. Multiply & Divide (32-bit & 64-bit, signed/unsigned, overflow & div-by-zero safety)
  {
    const std::vector<std::uint32_t> code = {
        EncXo(10U, 3U, 4U, 235U, true, true),    // mullwo. r10, r3, r4
        EncXo(11U, 3U, 4U, 75U, false, false),   // mulhw r11, r3, r4
        EncXo(12U, 3U, 4U, 11U, false, false),   // mulhwu r12, r3, r4
        EncXo(13U, 5U, 6U, 233U, true, false),   // mulldo r13, r5, r6
        EncXo(14U, 5U, 6U, 73U, false, false),   // mulhd r14, r5, r6
        EncXo(15U, 5U, 6U, 9U, false, false),    // mulhdu r15, r5, r6
        EncXo(16U, 7U, 8U, 491U, false, false),  // divw r16, r7, r8
        EncXo(17U, 7U, 8U, 459U, false, false),  // divwu r17, r7, r8
        EncXo(18U, 5U, 8U, 489U, false, false),  // divd r18, r5, r8
        EncXo(19U, 5U, 8U, 457U, false, false),  // divdu r19, r5, r8
        EncXo(20U, 7U, 9U, 491U, true, true),    // divwo. r20, r7, 0 -> OV=1, SO=1
        EncXo(21U, 5U, 9U, 489U, true, true),    // divdo. r21, r5, 0 -> OV=1, SO=1
        k_blr,
    };
    PPCContext ctx{};
    ctx.r[3] = 0x0000000080000000ULL;  // -2147483648 as i32
    ctx.r[4] = 0x0000000000000004ULL;
    ctx.r[5] = 0x8000000000000000ULL;
    ctx.r[6] = 4ULL;
    ctx.r[7] = static_cast<std::uint64_t>(static_cast<std::uint32_t>(-100));
    ctx.r[8] = 7ULL;
    ctx.r[9] = 0ULL;
    fx.RunPpc(code, ctx);
    CHECK(static_cast<std::int64_t>(ctx.r[10]) == -8589934592LL);
    CHECK(static_cast<std::int64_t>(ctx.r[11]) == -2LL);
    CHECK(ctx.r[12] == 2ULL);
    CHECK(ctx.r[13] == 0ULL);
    CHECK(static_cast<std::int64_t>(ctx.r[14]) == -2LL);
    CHECK(ctx.r[15] == 2ULL);
    CHECK(static_cast<std::int64_t>(ctx.r[16]) == -14LL);
    CHECK(ctx.r[17] == static_cast<std::uint32_t>(-100) / 7U);
    CHECK(static_cast<std::int64_t>(ctx.r[18]) ==
          static_cast<std::int64_t>(0x8000000000000000ULL) / 7LL);
    CHECK(ctx.r[19] == 0x8000000000000000ULL / 7ULL);
    CHECK(ctx.r[20] == 0ULL);
    CHECK(ctx.r[21] == 0ULL);
    CHECK(ctx.xer_ov == 1U);
    CHECK(ctx.xer_so == 1U);
  }

  // 1E. Logical, sign-extend, cntlzw/cntlzd, popcntb, cmpb
  {
    const std::vector<std::uint32_t> code = {
        EncD(24U, 3U, 10U, 0x00F0),          // ori r10, r3, 0x00F0
        EncD(25U, 10U, 10U, 0x0F00),         // oris r10, r10, 0x0F00
        EncD(26U, 10U, 11U, 0x00FF),         // xori r11, r10, 0x00FF
        EncD(27U, 11U, 11U, 0x00FF),         // xoris r11, r11, 0x00FF
        EncD(28U, 11U, 12U, 0x00FF),         // andi. r12, r11, 0x00FF
        EncD(29U, 11U, 13U, 0x0FFF),         // andis. r13, r11, 0x0FFF
        EncX(31U, 3U, 14U, 4U, 28U),         // and r14, r3, r4
        EncX(31U, 3U, 15U, 4U, 60U),         // andc r15, r3, r4
        EncX(31U, 3U, 16U, 4U, 444U),        // or r16, r3, r4
        EncX(31U, 3U, 17U, 4U, 412U),        // orc r17, r3, r4
        EncX(31U, 3U, 18U, 4U, 316U),        // xor r18, r3, r4
        EncX(31U, 3U, 19U, 4U, 476U),        // nand r19, r3, r4
        EncX(31U, 3U, 20U, 4U, 124U),        // nor r20, r3, r4
        EncX(31U, 3U, 21U, 4U, 284U),        // eqv r21, r3, r4
        EncX(31U, 5U, 22U, 0U, 954U, true),  // extsb. r22, r5
        EncX(31U, 5U, 23U, 0U, 922U, true),  // extsh. r23, r5
        EncX(31U, 5U, 24U, 0U, 986U, true),  // extsw. r24, r5
        EncX(31U, 6U, 25U, 0U, 26U, true),   // cntlzw. r25, r6
        EncX(31U, 6U, 26U, 0U, 58U, true),   // cntlzd. r26, r6
        EncX(31U, 6U, 27U, 0U, 122U),        // popcntb r27, r6
        EncX(31U, 7U, 28U, 8U, 508U),        // cmpb r28, r7, r8
        k_blr,
    };
    PPCContext ctx{};
    ctx.r[3] = 0x000000000000000FULL;
    ctx.r[4] = 0x0000000000000033ULL;
    ctx.r[5] = 0x0000000080018080ULL;
    ctx.r[6] = 0x0103070F1F3F7FFFULL;
    ctx.r[7] = 0x1122334455667788ULL;
    ctx.r[8] = 0x11AA33BB55CC7788ULL;
    fx.RunPpc(code, ctx);
    CHECK(ctx.r[10] == 0x0F0000FFULL);
    CHECK(ctx.r[11] == 0x0FFF0000ULL);
    CHECK(ctx.r[12] == 0ULL);
    CHECK(ctx.r[13] == 0x0FFF0000ULL);
    CHECK(ctx.r[14] == (ctx.r[3] & ctx.r[4]));
    CHECK(ctx.r[15] == (ctx.r[3] & ~ctx.r[4]));
    CHECK(ctx.r[16] == (ctx.r[3] | ctx.r[4]));
    CHECK(ctx.r[17] == (ctx.r[3] | ~ctx.r[4]));
    CHECK(ctx.r[18] == (ctx.r[3] ^ ctx.r[4]));
    CHECK(ctx.r[19] == ~(ctx.r[3] & ctx.r[4]));
    CHECK(ctx.r[20] == ~(ctx.r[3] | ctx.r[4]));
    CHECK(ctx.r[21] == ~(ctx.r[3] ^ ctx.r[4]));
    CHECK(static_cast<std::int64_t>(ctx.r[22]) == -128LL);
    CHECK(static_cast<std::int64_t>(ctx.r[23]) == -32640LL);
    CHECK(static_cast<std::int64_t>(ctx.r[24]) == -2147385216LL);
    CHECK(ctx.r[25] == 3ULL);                   // 0x1F3F7FFF -> 3 leading zeros
    CHECK(ctx.r[26] == 7ULL);                   // 0x0103... -> 7 leading zeros
    CHECK(ctx.r[27] == 0x0102030405060708ULL);  // exact per-byte popcount!
    CHECK(ctx.r[28] == 0xFF00FF00FF00FFFFULL);  // exact per-byte compare!
  }

  // 1F. Compares (32/64 signed/unsigned), CR logicals, mfcr/mfocrf/mtcrf/mtocrf/mcrxr, SPR, mftb
  {
    const std::vector<std::uint32_t> code = {
        EncD(11U, (0U << 2U) | 0U, 3U, 0),        // cmpwi cr0, r3 (-5), 0 -> LT (0x8)
        EncD(11U, (1U << 2U) | 1U, 4U, 0),        // cmpdi cr1, r4 (10), 0 -> GT (0x4)
        EncD(10U, (2U << 2U) | 0U, 3U, 100),      // cmplwi cr2, r3 (0xFFFFFFFB), 100 -> GT (0x4)
        EncD(10U, (3U << 2U) | 1U, 4U, 10),       // cmpldi cr3, r4 (10), 10 -> EQ (0x2)
        EncX(31U, (4U << 2U) | 0U, 3U, 4U, 0U),   // cmpw cr4, r3, r4 -> LT (0x8)
        EncX(31U, (5U << 2U) | 1U, 3U, 4U, 32U),  // cmpld cr5, r3, r4 -> GT (0x4)
        EncX(19U, 6U << 2U, 0U << 2U, 0U, 0U),    // mcrf cr6, cr0 -> 0x8
        // CR logicals into CR7 (bits 28,29,30,31):
        EncX(19U, 28U, 0U, 5U, 257U),  // crand  28, 0(1), 5(1) -> 1
        EncX(19U, 29U, 0U, 1U, 193U),  // crxor  29, 0(1), 1(0) -> 1
        EncX(19U, 30U, 1U, 2U, 33U),   // crnor  30, 1(0), 2(0) -> 1
        EncX(19U, 31U, 0U, 5U, 225U),  // crnand 31, 0(1), 5(1) -> 0
        EncX(31U, 10U, 0U, 0U, 19U),   // mfcr r10
        (31U << 26U) | (11U << 21U) | (1U << 20U) | (0x01U << 12U) |
            (19U << 1U),                                             // mfocrf r11, 0x01 (CR7)
        (31U << 26U) | (5U << 21U) | (0xFFU << 12U) | (144U << 1U),  // mtcrf 0xFF, r5
        (31U << 26U) | (6U << 21U) | (1U << 20U) | (0x10U << 12U) |
            (144U << 1U),                   // mtocrf 0x10 (CR3), r6
        EncX(31U, 12U, 0U, 0U, 19U),        // mfcr r12
        EncSpr(7U, 1U, 467U),               // mtxer r7
        EncSpr(13U, 1U, 339U),              // mfxer r13
        EncX(31U, 7U << 2U, 0U, 0U, 512U),  // mcrxr cr7 (copies SO|OV|CA into cr7, clears them)
        EncSpr(14U, 1U, 339U),              // mfxer r14 (SO|OV|CA cleared, byte_count kept!)
        EncSpr(15U, 287U, 339U),            // mfpvr r15 (Xenon PVR 0x00710500)
        EncSpr(16U, 256U, 339U),            // mfvrsave r16 (0xFFFFFFFF)
        EncSpr(17U, 268U, 371U),            // mftb r17
        EncSpr(18U, 269U, 371U),            // mftbu r18
        EncSpr(19U, 268U, 371U),            // mftb r19 (>= r17!)
        k_blr,
    };
    PPCContext ctx{};
    ctx.r[3] = static_cast<std::uint64_t>(-5LL);
    ctx.r[4] = 10ULL;
    ctx.r[5] = 0x12345678ULL;
    ctx.r[6] = 0x000A0000ULL;
    ctx.r[7] = xer_so_bit | xer_ca_bit | 0x2AU;
    // Prime GuestClock::Global() past tick 0 (bounded up to 1 ms) so fast -O3 Release runs
    // deterministically observe CNTVCT_EL0 advancing at least 1 tick before `mftb r17`.
    const auto prime_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1);
    while (xello::base::QueryGuestTickCount() == 0ULL &&
           std::chrono::steady_clock::now() < prime_deadline) {
      std::this_thread::yield();
    }
    fx.RunPpc(code, ctx);
    CHECK(ctx.r[10] == 0x8442848EULL);  // exact packed CR0..CR7 before mtcrf!
    CHECK(ctx.r[11] == 0x0000000EULL);  // mfocrf CR7
    CHECK(ctx.r[12] == 0x123A5678ULL);  // mtcrf + mtocrf CR3
    CHECK(ctx.r[13] == (xer_so_bit | xer_ca_bit | 0x2AU));
    CHECK(ctx.cr_fields[7] == (cr_lt_mask | cr_eq_mask));  // SO=1(bit3), OV=0(bit2), CA=1(bit1)
    CHECK(ctx.r[14] == 0x2AU);
    CHECK(ctx.xer_so == 0U);
    CHECK(ctx.xer_ov == 0U);
    CHECK(ctx.xer_ca == 0U);
    CHECK(ctx.xer_byte_count == 0x2AU);
    CHECK(ctx.r[15] == 0x00710500ULL);
    CHECK(ctx.r[16] == 0xFFFFFFFFULL);
    CHECK(ctx.r[17] > 0ULL);
    CHECK(ctx.r[19] >= ctx.r[17]);
    CHECK((ctx.r[18] == (ctx.r[17] >> 32U) || ctx.r[18] == (ctx.r[19] >> 32U)));
  }

  CHECK(fx.backend.code_cache().AuditAllCommittedCode().IsClean());
}

// ============================================================================
// 2. 32-bit & 64-bit Shifts and Rotate-Masks (Including Wrapping Masks!)
// ============================================================================

TEST_CASE("PPC64->A64 E2E: 32-bit and 64-bit shifts and rotate-masks (incl. wrapping masks)",
          "[ppc][a64][e2e]") {
  PpcE2eHarness fx;

  // 2A. 32-bit rotates (rlwinm / rlwnm / rlwimi — both non-wrapping and wrapping mb > me!)
  {
    const std::vector<std::uint32_t> code = {
        EncM(21U, 3U, 10U, 8U, 0U, 31U, true),  // rlwinm. r10, r3, 8, 0, 31 (pure 32-bit rotl)
        EncM(21U, 3U, 11U, 4U, 8U, 23U, true),  // rlwinm. r11, r3, 4, 8, 23 (non-wrapping mask)
        EncM(21U, 3U, 12U, 4U, 28U, 3U, true),  // rlwinm. r12, r3, 4, 28, 3 (WRAPPING 64-bit mask!)
        EncM(23U, 3U, 13U, 4U, 0U, 31U, true),  // rlwnm.  r13, r3, r4(12), 0, 31
        EncM(23U, 3U, 14U, 4U, 24U, 7U, true),  // rlwnm.  r14, r3, r4(12), 24, 7 (wrapping!)
        EncM(20U, 3U, 15U, 8U, 8U, 15U, true),  // rlwimi. r15, r3, 8, 8, 15 (insert byte into r15)
        EncM(20U, 3U, 16U, 0U, 28U, 3U, true),  // rlwimi. r16, r3, 0, 28, 3 (wrapping insert!)
        k_blr,
    };
    PPCContext ctx{};
    ctx.r[3] = 0xDEADBEEF12345678ULL;  // low32 = 0x12345678
    ctx.r[4] = 12ULL;
    ctx.r[15] = 0xAAAAAAAAAAAAAAAAULL;
    ctx.r[16] = 0x1111111111111111ULL;
    fx.RunPpc(code, ctx);
    CHECK(ctx.r[10] == 0x0000000034567812ULL);
    // rotl32(0x12345678, 4) = 0x23456781; mask(8..23) = 0x00FFFF00 -> 0x00456700
    CHECK(ctx.r[11] == 0x0000000000456700ULL);
    // rotl32(0x12345678, 4) = 0x23456781; replicated = 0x2345678123456781;
    // MASK64(60, 35) = 0xFFFFFFFFF000000FULL -> 0x2345678120000001ULL!
    CHECK(ctx.r[12] == 0x2345678120000001ULL);
    CHECK(ctx.r[13] == 0x0000000045678123ULL);
    // rotl32(0x12345678, 12) = 0x45678123; MASK64(56, 39) = 0xFFFFFFFFFF0000FFULL
    CHECK(ctx.r[14] == 0x4567812345000023ULL);
    // rlwimi r15: mask = 0x00FF0000; rot8 = 0x34567812 -> 0x00560000 merged into 0xAAAA...
    CHECK(ctx.r[15] == 0xAAAAAAAAAA56AAAAULL);
    // rlwimi r16 wrapping: mask = 0xFFFFFFFFF000000FULL; rep(0x12345678) & mask | (r16 & ~mask)
    CHECK(ctx.r[16] == 0x1234567811111118ULL);
    CHECK(ctx.cr_fields[0] == cr_gt_mask);
  }

  // 2B. 64-bit rotates (rldicl / rldicr / rldic / rldimi / rldcl / rldcr)
  {
    const std::vector<std::uint32_t> code = {
        EncMd(3U, 10U, 16U, 48U, 0U,
              true),  // rldicl. r10, r3, 16, 48 (extract top 16 bits -> low16)
        EncMd(3U, 11U, 36U, 32U, 0U, true),  // rldicl. r11, r3, 36, 32 (sh >= 32, mb >= 32!)
        EncMd(3U, 12U, 8U, 55U, 1U, true),   // rldicr. r12, r3, 8, 55  (sldi r12, r3, 8)
        EncMd(3U, 13U, 40U, 23U, 1U, true),  // rldicr. r13, r3, 40, 23 (sh >= 32!)
        EncMd(3U, 14U, 12U, 16U, 2U, true),  // rldic.  r14, r3, 12, 16 (mask [16..51])
        EncMd(3U, 15U, 32U, 0U, 3U,
              true),  // rldimi. r15, r3, 32, 0  (insert low32 of r3 into hi32 of r15!)
        EncMds(3U, 16U, 4U, 40U, 8U, true),  // rldcl.  r16, r3, r4(24), 40
        EncMds(3U, 17U, 4U, 39U, 9U, true),  // rldcr.  r17, r3, r4(24), 39
        k_blr,
    };
    PPCContext ctx{};
    ctx.r[3] = 0x0123456789ABCDEFULL;
    ctx.r[4] = 24ULL;
    ctx.r[15] = 0x00000000CAFEBABEULL;
    fx.RunPpc(code, ctx);
    CHECK(ctx.r[10] == 0x0000000000000123ULL);
    CHECK(ctx.r[11] == (std::rotl(ctx.r[3], 36) & 0x00000000FFFFFFFFULL));
    CHECK(ctx.r[12] == (ctx.r[3] << 8U));
    CHECK(ctx.r[13] == (ctx.r[3] << 40U));
    CHECK(ctx.r[14] == (std::rotl(ctx.r[3], 12) & 0x0000FFFFFFFFF000ULL));
    CHECK(ctx.r[15] == 0x89ABCDEFCAFEBABEULL);
    CHECK(ctx.r[16] == (std::rotl(ctx.r[3], 24) & 0x0000000000FFFFFFULL));
    CHECK(ctx.r[17] == (std::rotl(ctx.r[3], 24) & 0xFFFFFFFFFF000000ULL));
  }

  // 2C. 32-bit & 64-bit shifts (slw, srw, sraw, srawi, sld, srd, srad, sradi) incl. CA & over-shift
  {
    const std::vector<std::uint32_t> code = {
        EncX(31U, 3U, 10U, 4U, 24U, true),   // slw. r10, r3, r4(8)
        EncX(31U, 3U, 11U, 5U, 24U, true),   // slw. r11, r3, r5(35) -> 0 (over-shift!)
        EncX(31U, 3U, 12U, 4U, 536U, true),  // srw. r12, r3, r4(8)
        EncX(31U, 3U, 13U, 5U, 536U, true),  // srw. r13, r3, r5(35) -> 0
        EncX(31U, 6U, 14U, 4U, 792U, true),  // sraw. r14, r6(-17), r4(2) -> -5, CA=1
        EncX(31U, 6U, 15U, 5U, 792U, true),  // sraw. r15, r6(-17), r5(35) -> -1, CA=1
        EncX(31U, 3U, 16U, 4U, 27U, true),   // sld. r16, r3, r4(8)
        EncX(31U, 3U, 17U, 7U, 27U, true),   // sld. r17, r3, r7(70) -> 0
        EncX(31U, 3U, 18U, 4U, 539U, true),  // srd. r18, r3, r4(8)
        EncX(31U, 8U, 19U, 4U, 794U,
             true),  // srad. r19, r8(-32), r4(2) -> -8, CA=0 (no 1-bits lost!)
        k_blr,
    };
    PPCContext ctx{};
    ctx.r[3] = 0x1122334455667788ULL;
    ctx.r[4] = 8ULL;
    ctx.r[5] = 35ULL;
    ctx.r[6] = static_cast<std::uint64_t>(-17LL);
    ctx.r[7] = 70ULL;
    ctx.r[8] = static_cast<std::uint64_t>(-256LL);  // -256 >> 8 == -1, low 8 bits 0 -> CA=0!
    fx.RunPpc(code, ctx);
    CHECK(ctx.r[10] == 0x0000000066778800ULL);
    CHECK(ctx.r[11] == 0ULL);
    CHECK(ctx.r[12] == 0x0000000000556677ULL);
    CHECK(ctx.r[13] == 0ULL);
    CHECK(static_cast<std::int64_t>(ctx.r[14]) == -1LL);
    CHECK(static_cast<std::int64_t>(ctx.r[15]) == -1LL);
    CHECK(ctx.r[16] == (ctx.r[3] << 8U));
    CHECK(ctx.r[17] == 0ULL);
    CHECK(ctx.r[18] == (ctx.r[3] >> 8U));
    CHECK(static_cast<std::int64_t>(ctx.r[19]) == -1LL);
    CHECK(ctx.xer_ca == 0U);
  }

  // 2D. Exact XER.CA on srawi / sradi (positive, negative exact, negative with lost 1-bits, sh=0,
  // sh=40)
  for (const auto& [val, sh, expected_ca] :
       std::array<std::tuple<std::uint64_t, std::uint32_t, std::uint8_t>, 6>{{
           {static_cast<std::uint64_t>(-16LL), 4U, 0U},
           {static_cast<std::uint64_t>(-17LL), 4U, 1U},
           {17ULL, 4U, 0U},
           {0xFFFFFFFFFFFFFFFFULL, 0U, 0U},
           {0xFFFFFF0000000000ULL, 40U, 0U},
           {0xFFFFFEFFFFFFFFFFULL, 40U, 1U},
       }}) {
    const std::array<std::uint32_t, 2> code = {EncSradi(4U, 3U, sh, true), k_blr};
    PPCContext ctx{};
    ctx.r[3] = val;
    fx.RunPpc(code, ctx);
    CHECK(ctx.r[4] == ArithRightShift64(val, sh));
    CHECK(ctx.xer_ca == expected_ca);
  }

  for (const auto& [val32, sh, expected_ca] :
       std::array<std::tuple<std::uint32_t, std::uint32_t, std::uint8_t>, 4>{{
           {static_cast<std::uint32_t>(-32), 5U, 0U},
           {static_cast<std::uint32_t>(-33), 5U, 1U},
           {33U, 5U, 0U},
           {static_cast<std::uint32_t>(-5), 0U, 0U},
       }}) {
    const std::array<std::uint32_t, 2> code = {EncX(31U, 3U, 4U, sh, 824U, true), k_blr};
    PPCContext ctx{};
    ctx.r[3] = val32;
    fx.RunPpc(code, ctx);
    const std::uint32_t exp32 = ArithRightShift32(val32, sh);
    CHECK(ctx.r[4] ==
          static_cast<std::uint64_t>(static_cast<std::int64_t>(static_cast<std::int32_t>(exp32))));
    CHECK(ctx.xer_ca == expected_ca);
  }
}

// ============================================================================
// 3. Scalar IEEE-754 FPU (NaN, Rounding Modes, fsel, frsp, FEAT_FRINTTS, CR1)
// ============================================================================

TEST_CASE("PPC64->A64 E2E: Scalar FPU, NaN, rounding modes, fsel, frsp, FEAT_FRINTTS, FPSCR/CR1",
          "[ppc][a64][e2e]") {
  PpcE2eHarness fx;

  // 3A. Double & single precision arithmetic, A-form operand order (FRA/FRC/FRB), fsel, frsp, fcfid
  {
    const std::vector<std::uint32_t> code = {
        EncA(63U, 10U, 1U, 2U, 0U, 21U, false),  // fadd f10, f1(3.5), f2(1.25) -> 4.75
        EncA(63U, 11U, 1U, 2U, 0U, 20U, false),  // fsub f11, f1, f2 -> 2.25
        EncA(63U, 12U, 1U, 0U, 3U, 25U, false),  // fmul f12, f1(3.5), f3(2.0) [FRC=3!] -> 7.0
        EncA(63U, 13U, 1U, 3U, 0U, 18U, false),  // fdiv f13, f1(3.5), f3(2.0) -> 1.75
        EncA(63U, 14U, 1U, 2U, 3U, 29U, false),  // fmadd f14, f1*f3 + f2 = 3.5*2 + 1.25 = 8.25
        EncA(63U, 15U, 1U, 2U, 3U, 28U, false),  // fmsub f15, f1*f3 - f2 = 5.75
        EncA(63U, 16U, 1U, 2U, 3U, 31U, false),  // fnmadd f16, -(f1*f3 + f2) = -8.25
        EncA(63U, 17U, 1U, 2U, 3U, 30U, false),  // fnmsub f17, -(f1*f3 - f2) = -5.75
        EncA(59U, 18U, 1U, 2U, 3U, 29U, false),  // fmadds f18 = f32(3.5*2 + 1.25) = 8.25
        EncA(63U, 19U, 0U, 4U, 0U, 22U, false),  // fsqrt f19, f4(16.0) -> 4.0
        EncA(63U, 20U, 0U, 4U, 0U, 24U, false),  // fre f20, f4(16.0) -> 0.0625
        EncA(63U, 21U, 0U, 4U, 0U, 26U, false),  // frsqrte f21, f4(16.0) -> 0.25
        EncX(63U, 22U, 0U, 1U, 40U, false),      // fneg f22, f1 -> -3.5
        EncX(63U, 23U, 0U, 22U, 264U, false),    // fabs f23, f22 -> +3.5
        EncX(63U, 24U, 0U, 1U, 136U, false),     // fnabs f24, f1 -> -3.5
        EncX(63U, 25U, 0U, 5U, 12U, false),      // frsp f25, f5 (rounds double -> single)
        EncA(63U, 26U, 6U, 2U, 1U, 23U, false),  // fsel f26, f6(-0.0), f1(3.5), f2(1.25) -> 3.5!
        EncA(63U, 27U, 7U, 2U, 1U, 23U, false),  // fsel f27, f7(NaN),  f1(3.5), f2(1.25) -> 1.25!
        EncA(63U, 28U, 8U, 2U, 1U, 23U, false),  // fsel f28, f8(-0.1), f1(3.5), f2(1.25) -> 1.25!
        EncX(63U, 29U, 0U, 9U, 846U, false),     // fcfid f29, f9 (i64 -123456789 -> double)
        k_blr,
    };
    PPCContext ctx{};
    ctx.f[1] = 3.5;
    ctx.f[2] = 1.25;
    ctx.f[3] = 2.0;
    ctx.f[4] = 16.0;
    ctx.f[5] = 1.0 + 1e-12;  // distinct from 1.0 in f64, rounds to exact 1.0 in f32 via frsp!
    ctx.f[6] = -0.0;
    ctx.f[7] = std::numeric_limits<double>::quiet_NaN();
    ctx.f[8] = -0.1;
    const std::int64_t raw_i64 = -123456789LL;
    std::memcpy(&ctx.f[9], &raw_i64, sizeof(double));
    fx.RunPpc(code, ctx);

    CHECK(ctx.f[10] == Catch::Approx(4.75));
    CHECK(ctx.f[11] == Catch::Approx(2.25));
    CHECK(ctx.f[12] == Catch::Approx(7.0));
    CHECK(ctx.f[13] == Catch::Approx(1.75));
    CHECK(ctx.f[14] == Catch::Approx(8.25));
    CHECK(ctx.f[15] == Catch::Approx(5.75));
    CHECK(ctx.f[16] == Catch::Approx(-8.25));
    CHECK(ctx.f[17] == Catch::Approx(-5.75));
    CHECK(ctx.f[18] == Catch::Approx(8.25));
    CHECK(ctx.f[19] == Catch::Approx(4.0));
    CHECK(ctx.f[20] == Catch::Approx(0.0625).epsilon(1e-3));
    CHECK(ctx.f[21] == Catch::Approx(0.25).epsilon(1e-3));
    CHECK(ctx.f[22] == Catch::Approx(-3.5));
    CHECK(ctx.f[23] == Catch::Approx(3.5));
    CHECK(ctx.f[24] == Catch::Approx(-3.5));
    CHECK(ctx.f[25] == 1.0);
    CHECK(ctx.f[26] == Catch::Approx(3.5));
    CHECK(ctx.f[27] == Catch::Approx(1.25));
    CHECK(ctx.f[28] == Catch::Approx(1.25));
    CHECK(ctx.f[29] == Catch::Approx(-123456789.0));
  }

  // 3B. FEAT_FRINTTS saturating clamping on fctiw / fctiwz / fctid / fctidz across edge inputs
  {
    const std::vector<std::uint32_t> code = {
        EncX(63U, 10U, 0U, 1U, 14U, false),   // fctiw  f10, f1 (dynamic rounding)
        EncX(63U, 11U, 0U, 1U, 15U, false),   // fctiwz f11, f1 (toward zero)
        EncX(63U, 12U, 0U, 1U, 814U, false),  // fctid  f12, f1 (64-bit dynamic)
        EncX(63U, 13U, 0U, 1U, 815U, false),  // fctidz f13, f1 (64-bit toward zero)
        k_blr,
    };
    const std::uint32_t pc = fx.CompilePpc(code);

    struct ClampVec {
      double input;
      std::uint32_t exp_iwz;
      std::uint64_t exp_idz;
    };
    const std::array<ClampVec, 8> vectors = {{
        {.input = 42.9, .exp_iwz = 42U, .exp_idz = 42ULL},
        {.input = -42.9,
         .exp_iwz = static_cast<std::uint32_t>(-42),
         .exp_idz = static_cast<std::uint64_t>(-42LL)},
        {.input = 1.0e25, .exp_iwz = 0x7FFFFFFFU, .exp_idz = 0x7FFFFFFFFFFFFFFFULL},
        {.input = -1.0e25, .exp_iwz = 0x80000000U, .exp_idz = 0x8000000000000000ULL},
        {.input = std::numeric_limits<double>::infinity(),
         .exp_iwz = 0x7FFFFFFFU,
         .exp_idz = 0x7FFFFFFFFFFFFFFFULL},
        {.input = -std::numeric_limits<double>::infinity(),
         .exp_iwz = 0x80000000U,
         .exp_idz = 0x8000000000000000ULL},
        {.input = std::numeric_limits<double>::quiet_NaN(),
         .exp_iwz = 0x80000000U,
         .exp_idz = 0x8000000000000000ULL},
        {.input = 2147483647.9, .exp_iwz = 0x7FFFFFFFU, .exp_idz = 2147483647ULL},
    }};

    for (const ClampVec& v : vectors) {
      PPCContext ctx{};
      ctx.fpscr = static_cast<std::uint32_t>(PpcRoundingMode::kNearest);
      ctx.f[1] = v.input;
      REQUIRE(fx.backend.Execute(&ctx, pc));
      const auto w11 = static_cast<std::uint32_t>(std::bit_cast<std::uint64_t>(ctx.f[11]));
      const auto d13 = std::bit_cast<std::uint64_t>(ctx.f[13]);
      CHECK(w11 == v.exp_iwz);
      CHECK(d13 == v.exp_idz);
    }

    // Verify all 4 IEEE rounding modes via ctx.fpscr + HostToGuestThunk (PPCFPSCR::InitHost) on
    // fctiw!
    const std::array<std::pair<PpcRoundingMode, std::int32_t>, 4> pos_modes = {{
        {PpcRoundingMode::kNearest, 3},       // 2.6 -> 3
        {PpcRoundingMode::kTowardZero, 2},    // 2.6 -> 2
        {PpcRoundingMode::kTowardPosInf, 3},  // 2.6 -> 3
        {PpcRoundingMode::kTowardNegInf, 2},  // 2.6 -> 2
    }};
    for (const auto& [rm, expected] : pos_modes) {
      PPCContext ctx{};
      ctx.fpscr = static_cast<std::uint32_t>(rm);
      ctx.f[1] = 2.6;
      REQUIRE(fx.backend.Execute(&ctx, pc));
      const auto got = static_cast<std::int32_t>(std::bit_cast<std::uint64_t>(ctx.f[10]));
      CHECK(got == expected);
    }
    const std::array<std::pair<PpcRoundingMode, std::int32_t>, 4> neg_modes = {{
        {PpcRoundingMode::kNearest, -2},       // -2.4 -> -2
        {PpcRoundingMode::kTowardZero, -2},    // -2.4 -> -2
        {PpcRoundingMode::kTowardPosInf, -2},  // -2.4 -> -2
        {PpcRoundingMode::kTowardNegInf, -3},  // -2.4 -> -3
    }};
    for (const auto& [rm, expected] : neg_modes) {
      PPCContext ctx{};
      ctx.fpscr = static_cast<std::uint32_t>(rm);
      ctx.f[1] = -2.4;
      REQUIRE(fx.backend.Execute(&ctx, pc));
      const auto got = static_cast<std::int32_t>(std::bit_cast<std::uint64_t>(ctx.f[10]));
      CHECK(got == expected);
    }
  }

  // 3C. fcmpu / fcmpo (incl. NaN -> FU/SO=0x1, -0.0 == +0.0) & FPSCR/CR1 ops
  {
    const std::vector<std::uint32_t> code = {
        EncX(63U, 0U << 2U, 1U, 2U, 0U),   // fcmpu cr0, f1(1.0), f2(2.0) -> LT (0x8)
        EncX(63U, 2U << 2U, 2U, 1U, 32U),  // fcmpo cr2, f2(2.0), f1(1.0) -> GT (0x4)
        EncX(63U, 3U << 2U, 3U, 4U, 0U),   // fcmpu cr3, f3(-0.0), f4(+0.0) -> EQ (0x2)
        EncX(63U, 4U << 2U, 5U, 1U, 0U),   // fcmpu cr4, f5(NaN), f1(1.0) -> FU/SO (0x1)
        (63U << 26U) | (0U << 23U) | (0xAU << 12U) | (134U << 1U) |
            1U,                               // mtfsfi. 0, 0xA -> CR1=0xA!
        EncX(63U, 31U, 0U, 0U, 38U, false),   // mtfsb1 31 (sets RN bit 0 -> 1)
        EncX(63U, 30U, 0U, 0U, 38U, false),   // mtfsb1 30 (sets RN bit 1 -> 3)
        EncX(63U, 31U, 0U, 0U, 70U, false),   // mtfsb0 31 (clears bit 0 -> 2)
        EncX(63U, 10U, 0U, 0U, 583U, false),  // mffs f10
        EncX(63U, 5U << 2U, 0U << 2U, 0U,
             64U),  // mcrfs cr5, fpscr0 (copies 0xA, clears 0x9FF80700 bits!)
        k_blr,
    };
    PPCContext ctx{};
    ctx.f[1] = 1.0;
    ctx.f[2] = 2.0;
    ctx.f[3] = -0.0;
    ctx.f[4] = +0.0;
    ctx.f[5] = std::numeric_limits<double>::quiet_NaN();
    fx.RunPpc(code, ctx);
    CHECK(ctx.cr_fields[0] == cr_lt_mask);
    CHECK(ctx.cr_fields[1] == 0xAU);
    CHECK(ctx.cr_fields[2] == cr_gt_mask);
    CHECK(ctx.cr_fields[3] == cr_eq_mask);
    CHECK(ctx.cr_fields[4] == cr_so_mask);
    CHECK(ctx.cr_fields[5] == 0xAU);
    const auto mffs_val = static_cast<std::uint32_t>(std::bit_cast<std::uint64_t>(ctx.f[10]));
    // [P2-PPC-09]: Preceding `fcmpu cr4, f5(NaN), f1(1.0)` sets FPSCR[16:19] (FPCC = FU = 0x1 ->
    // host bits [15:12] = 0x00001000) alongside field 0 = 0xA and RN = 2.
    CHECK(mffs_val == 0xA0001002U);
    CHECK((ctx.fpscr & 0xF0000000U) == 0x20000000U);  // bits 31, 28 cleared by mcrfs!
    CHECK((ctx.fpscr & 0x3U) == 2U);
  }

  const CodeAuditReport audit = fx.backend.code_cache().AuditAllCommittedCode();
  CHECK(audit.IsClean());
  CHECK(audit.frintts_count >= 4U);
}

// ============================================================================
// 4. Exhaustive VMX128 (v0..v127, Memory, Permutes, FMA/Dots, D3D, FTZ, CR6)
// ============================================================================

TEST_CASE("PPC64->A64 E2E: Exhaustive VMX128 (7-bit v0..v127, permutes, FMA, D3D, FTZ, CR6, int)",
          "[ppc][a64][e2e]") {
  PpcE2eHarness fx;
  const std::uint32_t buf =
      fx.mem.AllocatePhysical(0x4000U, 0x4000U, PageAccess::kReadWrite, PhysicalMirror::kMirror64K);
  REQUIRE(buf != 0U);
  fx.mem.ZeroGuest(buf, 0x2000U);

  // 4A. 7-bit v0..v127 loads/stores, unaligned lvlx128/lvrx128/stvlx128/stvrx128, vperm*,
  // vrlimi128, vsldoi128
  {
    for (std::uint32_t i = 0U; i < 32U; ++i) {
      fx.mem.Write<std::uint8_t>(buf + i, static_cast<std::uint8_t>(0x10U + i));
    }

    const std::vector<std::uint32_t> code = {
        // High 7-bit registers v96..v127 via lvx128 / stvx128 / lvlx128 / lvrx128
        EncD(14U, 4U, 0U, 0),
        EncVx128Ls(96U, 3U, 4U, 3U),  // lvx128 v96, r3, 0   (bytes 0x10..0x1F)
        EncD(14U, 4U, 0U, 16),
        EncVx128Ls(97U, 3U, 4U, 3U),  // lvx128 v97, r3, 16  (bytes 0x20..0x2F)
        // Unaligned load at buf + 5 via lvlx128 + lvrx128 + vor128 -> v98
        EncD(14U, 4U, 0U, 5),
        EncVx128Ls(99U, 3U, 4U, 16U),  // lvlx128 v99, r3, 5
        EncD(14U, 4U, 0U, 21),
        EncVx128Ls(100U, 3U, 4U, 17U),     // lvrx128 v100, r3, 21
        EncVx128P5(98U, 99U, 100U, 720U),  // vor128 v98, v99, v100
        // Store unaligned v98 at buf + 0x100 + 3 via stvlx128 + stvrx128
        EncD(14U, 4U, 0U, 0x103),
        EncVx128Ls(98U, 3U, 4U, 20U),  // stvlx128 v98, r3, 0x103
        EncD(14U, 4U, 0U, 0x113),
        EncVx128Ls(98U, 3U, 4U, 21U),  // stvrx128 v98, r3, 0x113
        // vsldoi128 v101, v96, v97, sh=4
        (4U << 26U) | EncVd128(101U) | EncVa128(96U) | EncVb128(97U) | (4U << 6U) | 0x10U,
        // vperm128 v102, v96, v97, v2 (2-source permute across high 7-bit regs)
        EncVperm128(102U, 96U, 97U, 2U),
        // vperm128 v103, v96, v96, v2 (identical-source single-reg TBL path!)
        EncVperm128(103U, 96U, 96U, 2U),
        // AltiVec vperm v5, v0, v1, v2
        EncVa(5U, 0U, 1U, 2U, 43U),
        // vpermwi128 v104, v96, 0xE4 (PPC big-endian [X=3,Y=2,Z=1,W=0] word reverse)
        EncVpermwi128(104U, 96U, 0xE4U),
        // vrlimi128 v105, v96, mask=0x5 (Y,W), rot=1
        EncVrlimi128(105U, 96U, 0x5U, 1U),
        // Store v104 to buf + 0x40 via stvx128
        EncD(14U, 4U, 0U, 0x40),
        EncVx128Ls(104U, 3U, 4U, 7U),
        k_blr,
    };

    PPCContext ctx{};
    ctx.r[3] = buf;
    // Control vector v2 in PPC byte layout (byte p at host p^3): pick even bytes from va, odd from
    // vb
    for (std::uint8_t p = 0U; p < 16U; ++p) {
      ctx.v[0].u8[p ^ 3U] = static_cast<std::uint8_t>(0x10U + p);
      ctx.v[1].u8[p ^ 3U] = static_cast<std::uint8_t>(0x20U + p);
      ctx.v[2].u8[p ^ 3U] = static_cast<std::uint8_t>((p & 1U) == 0U ? p : (16U + p));
    }
    ctx.v[105].u32[0] = 0xAAAAAAAAU;
    ctx.v[105].u32[1] = 0xBBBBBBBBU;
    ctx.v[105].u32[2] = 0xCCCCCCCCU;
    ctx.v[105].u32[3] = 0xDDDDDDDDU;

    fx.RunPpc(code, ctx);

    CHECK(ctx.v[96].u32[0] == 0x10111213U);
    CHECK(ctx.v[96].u32[3] == 0x1C1D1E1FU);
    CHECK(ctx.v[97].u32[0] == 0x20212223U);
    // Unaligned load at buf + 5 -> bytes 0x15..0x24
    for (std::uint8_t p = 0U; p < 16U; ++p) {
      CHECK(ctx.v[98].u8[p ^ 3U] == static_cast<std::uint8_t>(0x15U + p));
      CHECK(fx.mem.Read<std::uint8_t>(buf + 0x103U + p) == static_cast<std::uint8_t>(0x15U + p));
    }
    // Untouched bytes around unaligned store stay 0!
    CHECK(fx.mem.Read<std::uint8_t>(buf + 0x102U) == 0U);
    CHECK(fx.mem.Read<std::uint8_t>(buf + 0x113U) == 0U);
    // vsldoi128 sh=4 -> words [v96[1], v96[2], v96[3], v97[0]]
    CHECK(ctx.v[101].u32[0] == 0x14151617U);
    CHECK(ctx.v[101].u32[3] == 0x20212223U);
    // vperm128 & AltiVec vperm exact PPC byte selection
    for (std::uint8_t p = 0U; p < 16U; ++p) {
      const auto exp = static_cast<std::uint8_t>((p & 1U) == 0U ? (0x10U + p) : (0x20U + p));
      CHECK(ctx.v[102].u8[p ^ 3U] == exp);
      CHECK(ctx.v[5].u8[p ^ 3U] == exp);
      CHECK(ctx.v[103].u8[p ^ 3U] == static_cast<std::uint8_t>(0x10U + p));
    }
    // vpermwi128 0xE4 reverses words [3, 2, 1, 0]
    CHECK(ctx.v[104].u32[0] == 0x1C1D1E1FU);
    CHECK(ctx.v[104].u32[1] == 0x18191A1BU);
    CHECK(ctx.v[104].u32[2] == 0x14151617U);
    CHECK(ctx.v[104].u32[3] == 0x10111213U);
    CHECK(fx.mem.Read<std::uint32_t>(buf + 0x40U) == 0x1C1D1E1FU);
    // vrlimi128 mask=0x5 (Y=word1, W=word3), rot=1 left (rotated = [w1, w2, w3, w0])
    CHECK(ctx.v[105].u32[0] == 0xAAAAAAAAU);
    CHECK(ctx.v[105].u32[1] == 0x18191A1BU);
    CHECK(ctx.v[105].u32[2] == 0xCCCCCCCCU);
    CHECK(ctx.v[105].u32[3] == 0x10111213U);
  }

  // 4B. VMX128 FP FMA/Dot/Round/Convert/CR6 + FTZ Denormals + vpkd3d128/vupkd3d128
  {
    const std::vector<std::uint32_t> code = {
        EncVa(10U, 0U, 2U, 1U, 46U),           // vmaddfp v10 = v0 * v1 + v2
        EncVx128P5(110U, 96U, 97U, 208U),      // vmaddfp128 v110 = v96 * v97 + v110
        EncVx128P5(111U, 96U, 97U, 272U),      // vmaddcfp128 v111 = v96 * v111 + v97
        EncVx128P5(112U, 96U, 97U, 336U),      // vnmsubfp128 v112 = -(v96 * v97 - v112)
        EncVx128P5(113U, 96U, 97U, 400U),      // vmsum3fp128 v113 = dot3(v96, v97)
        EncVx128P5(114U, 96U, 97U, 464U),      // vmsum4fp128 v114 = dot4(v96, v97)
        EncVx128P6(115U, 97U, 96U, 5U),        // vcmpgtfp128. v115, v97, v96 -> ALL TRUE (CR6=0x8)
        EncVx128P6Unary(116U, 0U, 98U, 12U),   // vrfim128 (floor)
        EncVx128P6Unary(117U, 0U, 98U, 14U),   // vrfip128 (ceil)
        EncVx128P6Unary(118U, 0U, 98U, 15U),   // vrfiz128 (trunc)
        EncVx128P6Unary(119U, 0U, 99U, 8U),    // vcfpsxws128 v119, v99, uimm=0
        EncVx128P6Unary(120U, 2U, 99U, 9U),    // vcfpuxws128 v120, v99, uimm=2 (*4 -> u32)
        EncVx128P6Unary(121U, 0U, 119U, 10U),  // vcsxwfp128  v121, v119, uimm=0
        EncVx128P6Unary(122U, 2U, 120U, 11U),  // vcuxwfp128  v122, v120, uimm=2 (/4 -> f32)
        // vpkd3d128 & vupkd3d128: D3DCOLOR (type=0, pack=2 merge, rot=0 -> word 3), FLOAT16_4
        // (type=5, pack=2 merge, rot=0 -> words 2..3), D3DCOLOR rotated (type=0, pack=2 merge,
        // rot=2 -> rotates word 3 -> word 1 preserving words 0,2,3!).
        // Note: vupkd3d128 encodes d3d_type in raw[20:18] (uimm5 = d3d_type << 2).
        EncVpkd3d128(123U, 100U, 0U, 2U, 0U),
        EncVx128P6Unary(124U, 0U << 2U, 123U, 31U),  // vupkd3d128 D3DCOLOR
        EncVpkd3d128(125U, 96U, 5U, 2U, 0U),         // vpkd3d128 FLOAT16_4
        EncVx128P6Unary(126U, 5U << 2U, 125U, 31U),  // vupkd3d128 FLOAT16_4
        EncVpkd3d128(127U, 100U, 0U, 2U, 2U),        // vpkd3d128 D3DCOLOR rot=2 -> word 1!
        // Denormal FTZ test (v101 + v102 where v101 holds 1.0e-40F)
        EncVx128P5(103U, 101U, 102U, 16U),  // vaddfp128 v103, v101, v102
        k_blr,
    };

    PPCContext ctx{};
    ctx.fpscr = fpscr_ni_mask;  // Enable FTZ for denormal check!
    ctx.vscr = vscr_non_java_mask;
    const std::array<float, 4> a = {1.0F, 2.0F, 3.0F, 4.0F};
    const std::array<float, 4> b = {5.0F, 6.0F, 7.0F, 8.0F};
    const std::array<float, 4> c = {0.5F, 1.5F, 2.5F, 3.5F};
    const std::array<float, 4> r_in = {1.6F, -1.6F, 2.4F, -2.4F};
    const std::array<std::uint32_t, 4> col_biased = {0x404000FFU, 0x40400080U, 0x40400000U,
                                                     0x404000FFU};
    for (std::size_t i = 0U; i < 4U; ++i) {
      ctx.v[0].f32[i] = ctx.v[96].f32[i] = a[i];
      ctx.v[1].f32[i] = ctx.v[97].f32[i] = b[i];
      ctx.v[2].f32[i] = ctx.v[110].f32[i] = ctx.v[111].f32[i] = ctx.v[112].f32[i] = c[i];
      ctx.v[98].f32[i] = r_in[i];
      ctx.v[99].f32[i] = static_cast<float>(i + 1U) + 0.25F;
      ctx.v[100].u32[i] = col_biased[i];
      ctx.v[101].f32[i] = 1.0e-40F;  // subnormal float32
      ctx.v[102].f32[i] = 0.0F;
    }
    ctx.v[123].u32[0] = 0x00001111U;
    ctx.v[123].u32[1] = 0x11111111U;
    ctx.v[123].u32[2] = 0x22222222U;
    ctx.v[125].u32[0] = 0x44444444U;
    ctx.v[125].u32[1] = 0x55555555U;
    ctx.v[127].u32[0] = 0xAAAA0000U;
    ctx.v[127].u32[1] = 0xBBBB0000U;
    ctx.v[127].u32[2] = 0xCCCC0000U;
    ctx.v[127].u32[3] = 0xDDDD0000U;

    fx.RunPpc(code, ctx);

    for (std::size_t i = 0U; i < 4U; ++i) {
      CHECK(ctx.v[10].f32[i] == Catch::Approx(a[i] * b[i] + c[i]));
      CHECK(ctx.v[110].f32[i] == Catch::Approx(a[i] * b[i] + c[i]));
      CHECK(ctx.v[111].f32[i] == Catch::Approx(a[i] * c[i] + b[i]));
      CHECK(ctx.v[112].f32[i] == Catch::Approx(c[i] - a[i] * b[i]));
      CHECK(ctx.v[113].f32[i] == Catch::Approx(38.0F));
      CHECK(ctx.v[114].f32[i] == Catch::Approx(70.0F));
      CHECK(ctx.v[115].u32[i] == 0xFFFFFFFFU);
      CHECK(ctx.v[103].f32[i] == 0.0F);  // Denormal flushed to 0 under FTZ!
    }
    CHECK(ctx.cr_fields[6] == cr_lt_mask);  // CR6 all-true = 0x8!
    CHECK(ctx.v[116].f32[0] == 1.0F);
    CHECK(ctx.v[116].f32[1] == -2.0F);
    CHECK(ctx.v[117].f32[0] == 2.0F);
    CHECK(ctx.v[117].f32[1] == -1.0F);
    CHECK(ctx.v[118].f32[0] == 1.0F);
    CHECK(ctx.v[118].f32[1] == -1.0F);
    CHECK(ctx.v[119].s32[0] == 1);
    CHECK(ctx.v[120].u32[0] == 5U);  // 1.25 * 4 = 5
    CHECK(ctx.v[121].f32[0] == 1.0F);
    CHECK(ctx.v[122].f32[0] == 1.25F);
    // Verified Xenon vpkd3d128 (word 3 / words 2..3) + vupkd3d128 (1.0f-biased D3DCOLOR)!
    CHECK(ctx.v[123].u32[0] == 0x00001111U);
    CHECK(ctx.v[123].u32[1] == 0x11111111U);
    CHECK(ctx.v[123].u32[2] == 0x22222222U);
    CHECK(ctx.v[123].u32[3] == 0xFFFF8000U);
    CHECK(ctx.v[124].u32[0] == 0x3F8000FFU);
    CHECK(ctx.v[124].u32[1] == 0x3F800080U);
    CHECK(ctx.v[124].u32[2] == 0x3F800000U);
    CHECK(ctx.v[124].u32[3] == 0x3F8000FFU);
    CHECK(ctx.v[125].u32[0] == 0x44444444U);
    CHECK(ctx.v[125].u32[1] == 0x55555555U);
    CHECK(ctx.v[126].f32[0] == Catch::Approx(1.0F));
    CHECK(ctx.v[126].f32[1] == Catch::Approx(2.0F));
    CHECK(ctx.v[126].f32[2] == Catch::Approx(3.0F));
    CHECK(ctx.v[126].f32[3] == Catch::Approx(4.0F));
    CHECK(ctx.v[127].u32[0] == 0xAAAA0000U);
    CHECK(ctx.v[127].u32[1] == 0xFFFF8000U);
    CHECK(ctx.v[127].u32[2] == 0xCCCC0000U);
    CHECK(ctx.v[127].u32[3] == 0xDDDD0000U);
  }

  // 4C. CR6 all-false & mixed cases on vcmpeqfp128. / vcmpgefp128. / vcmpbfp128.
  {
    const std::array<std::uint32_t, 2> eq_code = {EncVx128P6(3U, 1U, 2U, 1U), k_blr};
    const std::array<std::uint32_t, 2> bf_code = {EncVx128P6(3U, 1U, 2U, 7U), k_blr};
    PPCContext ctx{};
    for (std::size_t i = 0U; i < 4U; ++i) {
      ctx.v[1].f32[i] = static_cast<float>(i);
      ctx.v[2].f32[i] = 10.0F;
    }
    fx.RunPpc(eq_code, ctx);
    CHECK(ctx.cr_fields[6] == cr_eq_mask);  // all false = 0x2!
    ctx.v[1].f32[2] = 10.0F;
    fx.RunPpc(eq_code, ctx);
    CHECK(ctx.cr_fields[6] == 0U);  // mixed = 0x0!
    // vcmpbfp128. all in-bounds [-10, 10] -> CR6 = 0x2
    ctx.v[1].f32[0] = -5.0F;
    ctx.v[1].f32[1] = 0.0F;
    ctx.v[1].f32[2] = 5.0F;
    ctx.v[1].f32[3] = 10.0F;
    fx.RunPpc(bf_code, ctx);
    CHECK(ctx.cr_fields[6] == cr_eq_mask);
    for (const std::uint32_t w : ctx.v[3].u32) {
      CHECK(w == 0U);
    }
  }

  // 4D. Integer Vector Wrap & Saturating Ops + Per-Lane Shifts/Rotates (hits uncovered NEON paths!)
  {
    const std::vector<std::uint32_t> code = {
        EncVx(10U, 0U, 1U, 0U),     // vaddubm (wrap u8)
        EncVx(11U, 0U, 1U, 512U),   // vaddubs (sat u8)
        EncVx(12U, 0U, 1U, 768U),   // vaddsbs (sat s8)
        EncVx(13U, 0U, 1U, 1536U),  // vsububs (sat u8 sub)
        EncVx(14U, 0U, 1U, 1792U),  // vsubsbs (sat s8 sub)
        EncVx(15U, 2U, 3U, 576U),   // vadduhs (sat u16)
        EncVx(16U, 2U, 3U, 832U),   // vaddshs (sat s16)
        EncVx(17U, 2U, 3U, 1600U),  // vsubuhs (sat u16 sub)
        EncVx(18U, 2U, 3U, 1856U),  // vsubshs (sat s16 sub)
        EncVx(19U, 4U, 5U, 640U),   // vadduws (sat u32)
        EncVx(20U, 4U, 5U, 896U),   // vaddsws (sat s32)
        EncVx(21U, 4U, 5U, 1664U),  // vsubuws (sat u32 sub)
        EncVx(22U, 4U, 5U, 1920U),  // vsubsws (sat s32 sub)
        // Per-lane shifts & rotates across 8/16/32 bits!
        EncVx(23U, 0U, 6U, 260U),            // vslb
        EncVx(24U, 0U, 6U, 516U),            // vsrb
        EncVx(25U, 0U, 6U, 772U),            // vsrab
        EncVx(26U, 2U, 6U, 324U),            // vslh
        EncVx(27U, 2U, 6U, 580U),            // vsrh
        EncVx(28U, 2U, 6U, 836U),            // vsrah
        EncVx128P6Shift(29U, 4U, 6U, 80U),   // vrlw128
        EncVx128P6Shift(30U, 4U, 6U, 208U),  // vslw128
        EncVx128P6Shift(31U, 4U, 6U, 336U),  // vsraw128
        EncVx128P6Shift(64U, 4U, 6U, 464U),  // vsrw128
        k_blr,
    };

    PPCContext ctx{};
    for (std::size_t i = 0U; i < 16U; ++i) {
      ctx.v[0].u8[i] = 100U;
      ctx.v[1].u8[i] = 200U;
      ctx.v[6].u8[i] = 2U;
    }
    ctx.v[0].s8[0] = 100;
    ctx.v[1].s8[0] = 100;
    ctx.v[0].s8[1] = -100;
    ctx.v[1].s8[1] = 100;
    for (std::size_t i = 0U; i < 8U; ++i) {
      ctx.v[2].u16[i] = 30000U;
      ctx.v[3].u16[i] = 40000U;
    }
    ctx.v[2].s16[0] = 30000;
    ctx.v[3].s16[0] = 10000;
    for (std::size_t i = 0U; i < 4U; ++i) {
      ctx.v[4].u32[i] = 0x80000004U;
      ctx.v[5].u32[i] = 0x80000010U;
      ctx.v[6].u32[i] = 0x02020202U;
    }

    fx.RunPpc(code, ctx);

    CHECK(ctx.v[10].u8[2] == 44U);      // (100+200) & 0xFF
    CHECK(ctx.v[11].u8[2] == 255U);     // sat u8 add
    CHECK(ctx.v[12].s8[0] == 127);      // sat s8 add (100+100->127)
    CHECK(ctx.v[13].u8[2] == 0U);       // sat u8 sub (100-200->0)
    CHECK(ctx.v[14].s8[1] == -128);     // sat s8 sub (-100-100->-128)
    CHECK(ctx.v[15].u16[1] == 65535U);  // sat u16 add
    CHECK(ctx.v[16].s16[0] == 32767);   // sat s16 add
    CHECK(ctx.v[17].u16[1] == 0U);      // sat u16 sub
    CHECK(ctx.v[18].s16[0] == 20000);   // 30000-10000
    CHECK(ctx.v[19].u32[0] == 0xFFFFFFFFU);
    CHECK(ctx.v[20].s32[0] == std::numeric_limits<std::int32_t>::min());
    CHECK(ctx.v[21].u32[0] == 0U);
    CHECK(ctx.v[22].s32[0] == -12);
    CHECK(ctx.v[23].u8[2] == static_cast<std::uint8_t>(100U << 2U));
    CHECK(ctx.v[24].u8[2] == 25U);
    CHECK(ctx.v[25].s8[1] == -25);  // -100 >> 2 = -25
    CHECK(ctx.v[29].u32[0] == std::rotl(0x80000004U, 2));
    CHECK(ctx.v[30].u32[0] == (0x80000004U << 2U));
    CHECK(ctx.v[31].u32[0] == 0xE0000001U);
    CHECK(ctx.v[64].u32[0] == 0x20000001U);
  }

  CHECK(fx.backend.code_cache().AuditAllCommittedCode().IsClean());
}

// ============================================================================
// 5. Memory Endian, 0xE0000000 +0x1000, Dirty Table, dcbz128, LL/SC, Calls, Switch
// ============================================================================

TEST_CASE(
    "PPC64->A64 E2E: Endian loads/stores, 0xE0000000 +0x1000, dirty table, dcbz128, LL/SC, "
    "bl/blr, bctr switch",
    "[ppc][a64][e2e]") {
  PpcE2eHarness fx;

  // 5A. Big-endian vs byte-reversed (*brx), 0xE0000000 +0x1000 mirror, dirty polarity, dcbz128,
  // barriers
  {
    const std::uint32_t vlow = fx.mem.AllocateVirtual(0x4000U, 0x4000U, PageAccess::kReadWrite);
    REQUIRE(vlow != 0U);
    std::memset(fx.mem.TranslatePhysical(0x00008000U), 0xEE, 256U);
    fx.mem.dirty_tracker().ResetAllClean();

    const std::vector<std::uint32_t> code = {
        // Store via r1 (virtual-low -> must NOT dirty physical RAM!)
        EncD(36U, 5U, 1U, 0),          // stw r5, 0(r1) (BE)
        EncD(32U, 10U, 1U, 0),         // lwz r10, 0(r1)
        EncD(14U, 9U, 0U, 0),          // li r9, 0
        EncX(31U, 11U, 1U, 9U, 534U),  // lwbrx r11, r1, r9 (byte-reversed -> LE!)
        EncD(14U, 9U, 0U, 8),          // li r9, 8
        EncX(31U, 5U, 1U, 9U, 662U),   // stwbrx r5, r1, r9
        EncD(32U, 12U, 1U, 8),         // lwz r12, 8(r1) (reads byte-swapped!)
        EncD(44U, 6U, 1U, 16),         // sth r6, 16(r1)
        EncD(42U, 13U, 1U, 16),        // lha r13, 16(r1) (sign-extended!)
        EncD(14U, 9U, 0U, 16),
        EncX(31U, 14U, 1U, 9U, 790U),  // lhbrx r14, r1, r9
        // Store 64-bit BE through 0xE0000000 (r3) -> physical 0x00001000 (page 1), dirties page 1!
        EncDs(62U, 7U, 3U, 0, 0U),   // std r7, 0(r3)
        EncDs(58U, 15U, 3U, 0, 0U),  // ld  r15, 0(r3)
        // Store near top of 0xE0000000 mirror (r8 = 0xFFFFE000 -> physical 0x1FFFF000, no
        // wrap-to-0!)
        EncD(36U, 5U, 8U, 0),   // stw r5, 0(r8)
        EncD(32U, 16U, 8U, 0),  // lwz r16, 0(r8)
        // dcbz128 on 0xA000803C (r4) -> zeroes exact 128 B [0x8000..0x8080) & dirties page 8!
        EncD(14U, 9U, 0U, 0x3C),
        EncX(31U, 1U, 4U, 9U, 1014U),  // dcbz128 r4, r9
        // Full barriers
        (31U << 26U) | (0U << 21U) | (598U << 1U),  // sync
        (31U << 26U) | (1U << 21U) | (598U << 1U),  // lwsync
        EncX(31U, 0U, 0U, 0U, 854U),                // eieio
        EncX(19U, 0U, 0U, 0U, 150U),                // isync
        k_blr,
    };

    PPCContext ctx{};
    ctx.r[1] = vlow;
    ctx.r[3] = 0xE0000000U;
    ctx.r[4] = 0xA0008000U;
    ctx.r[5] = 0x12345678ULL;
    ctx.r[6] = 0x8001ULL;
    ctx.r[7] = 0x0123456789ABCDEFULL;
    ctx.r[8] = 0xFFFFE000U;  // physical 0x1FFFF000 (page 131071)
    fx.RunPpc(code, ctx);

    CHECK(ctx.r[10] == 0x12345678ULL);
    CHECK(ctx.r[11] == 0x78563412ULL);
    CHECK(ctx.r[12] == 0x78563412ULL);
    CHECK(static_cast<std::int64_t>(ctx.r[13]) == -32767LL);
    CHECK(ctx.r[14] == 0x0180ULL);
    CHECK(ctx.r[15] == 0x0123456789ABCDEFULL);
    CHECK(ctx.r[16] == 0x12345678ULL);
    // 0xE0000000 landed at physical 0x1000 (page 1), NOT page 0!
    CHECK(fx.mem.Read<std::uint64_t>(0xA0001000U) == 0x0123456789ABCDEFULL);
    CHECK(fx.mem.Read<std::uint64_t>(0xC0001000U) == 0x0123456789ABCDEFULL);
    CHECK(fx.mem.Read<std::uint32_t>(0xBFFFF000U) == 0x12345678U);
    CHECK(!fx.mem.dirty_tracker().IsPageDirty(0U));
    CHECK(fx.mem.dirty_tracker().RawTableData()[0] ==
          DirtyTracker::clean_state);  // 0xFF = clean for all consumers
    CHECK(fx.mem.dirty_tracker().IsPageDirty(1U));
    CHECK(fx.mem.dirty_tracker().RawTableData()[1] ==
          DirtyTracker::dirty_state);  // 0x00 = dirty for all consumers
    CHECK(fx.mem.dirty_tracker().IsPageDirty(8U));
    CHECK(fx.mem.dirty_tracker().RawTableData()[8] == 0U);
    CHECK(fx.mem.dirty_tracker().IsPageDirty(131071U));
    CHECK(fx.mem.dirty_tracker().RawTableData()[131071] == 0U);

    // dcbz128 zeroed exact 128 bytes [0x8000..0x8080) and preserved [0x8080..0x8100)
    const std::uint8_t* p8 = fx.mem.TranslatePhysical(0x00008000U);
    for (std::size_t i = 0U; i < 128U; ++i) {
      REQUIRE(p8[i] == 0x00U);
    }
    for (std::size_t i = 128U; i < 256U; ++i) {
      REQUIRE(p8[i] == 0xEEU);
    }
  }

  // 5B. PPC64 lwarx/stwcx. (32-bit) and ldarx/stdcx. (64-bit) — success and reservation-mismatch
  // fail
  {
    const std::uint32_t buf = fx.mem.AllocatePhysical(0x4000U, 0x4000U, PageAccess::kReadWrite,
                                                      PhysicalMirror::kMirror64K);
    REQUIRE(buf != 0U);
    fx.mem.Write<std::uint32_t>(buf + 0x00U, 100U);
    fx.mem.Write<std::uint64_t>(buf + 0x80U, 0x1122334455667788ULL);

    const std::vector<std::uint32_t> code = {
        EncD(14U, 4U, 0U, 0),
        EncX(31U, 10U, 3U, 4U, 20U),            // lwarx r10, r3, 0
        EncD(14U, 10U, 10U, 23),                // addi r10, r10, 23
        EncX(31U, 10U, 3U, 4U, 150U, true),     // stwcx. r10, r3, 0 -> CR0.EQ=1
        EncX(19U, 2U << 2U, 0U << 2U, 0U, 0U),  // mcrf cr2, cr0
        // Second stwcx. without lwarx MUST fail (CR0.EQ=0)!
        EncX(31U, 10U, 3U, 4U, 150U, true),
        EncX(19U, 3U << 2U, 0U << 2U, 0U, 0U),  // mcrf cr3, cr0
        // 64-bit ldarx/stdcx. at buf + 0x80
        EncD(14U, 4U, 0U, 0x80),
        EncX(31U, 11U, 3U, 4U, 84U),         // ldarx r11, r3, 0x80
        EncD(14U, 11U, 11U, 0x10),           // addi r11, r11, 0x10
        EncX(31U, 11U, 3U, 4U, 214U, true),  // stdcx. r11, r3, 0x80 -> CR0.EQ=1
        k_blr,
    };
    PPCContext ctx{};
    ctx.r[3] = buf;
    fx.RunPpc(code, ctx);
    CHECK(ctx.cr_fields[2] == cr_eq_mask);
    CHECK(ctx.cr_fields[3] == 0U);
    CHECK(ctx.cr_fields[0] == cr_eq_mask);
    CHECK(fx.mem.Read<std::uint32_t>(buf + 0x00U) == 123U);
    CHECK(fx.mem.Read<std::uint64_t>(buf + 0x80U) == 0x1122334455667798ULL);
  }

  // 5C. Multi-function bl/blr call chain, bl .+4 PIC idiom, bctrl indirect call, and sc syscall
  {
    std::uint64_t syscall_seen = 0ULL;
    fx.backend.SetExternCallHandler([&](PPCContext* c, std::uint64_t id) {
      syscall_seen = id;
      c->r[3] += 500ULL;
    });

    // Helper B at 0x82080200: r3 = r3 * 3 + 7
    const std::array<std::uint32_t, 3> helper_b = {
        EncD(7U, 3U, 3U, 3),   // mulli r3, r3, 3
        EncD(14U, 3U, 3U, 7),  // addi r3, r3, 7
        k_blr,
    };
    (void)fx.CompilePpc(helper_b, 0x82080200U);

    // Helper A at 0x82080100: calls Helper B via bl (+0xFC), then adds 10
    const std::array<std::uint32_t, 5> helper_a = {
        EncSpr(20U, 8U, 339U),    // mflr r20
        EncB(0xFC, false, true),  // bl 0x82080200 (from 0x82080104)
        EncD(14U, 3U, 3U, 10),    // addi r3, r3, 10
        EncSpr(20U, 8U, 467U),    // mtlr r20
        k_blr,
    };
    (void)fx.CompilePpc(helper_a, 0x82080100U);

    // Caller at 0x82080000: saves entry LR in r22, bl .+4 -> read PC into r21, bl helper_a,
    // bctrl helper_b, sc 3, restores entry LR before blr (valid PPC64 ABI; otherwise blr would
    // jump back to post-bctrl PC 0x82080020 and hit [P0-CPU-01] brk #0xF001!).
    const std::array<std::uint32_t, 11> caller = {
        EncSpr(22U, 8U, 339U),           // 0x00: mflr r22 (save entry LR)
        EncB(4, false, true),            // 0x04: bl .+4 (PIC idiom)
        EncSpr(21U, 8U, 339U),           // 0x08: mflr r21 -> 0x82080008!
        EncB(0xF4, false, true),         // 0x0C: bl 0x82080100 (r3: 10 -> 10*3+7+10 = 47)
        EncD(15U, 9U, 0U, 0x8208),       // 0x10: lis r9, 0x8208
        EncD(24U, 9U, 9U, 0x0200),       // 0x14: ori r9, r9, 0x0200
        EncSpr(9U, 9U, 467U),            // 0x18: mtctr r9
        k_bctrl,                         // 0x1C: bctrl (r3: 47 -> 47*3+7 = 148)
        (17U << 26U) | (3U << 5U) | 2U,  // 0x20: sc 3 (r3: 148 -> 648)
        EncSpr(22U, 8U, 467U),           // 0x24: mtlr r22 (restore entry LR)
        k_blr,                           // 0x28: blr
    };
    (void)fx.CompilePpc(caller, 0x82080000U);

    PPCContext ctx{};
    ctx.r[3] = 10ULL;
    REQUIRE(fx.backend.Execute(&ctx, 0x82080000U));
    CHECK(ctx.r[21] == 0x82080008ULL);
    CHECK(ctx.r[3] == 648ULL);
    CHECK(syscall_seen == 0x53430003ULL);
  }

  // 5D. Real Xbox 360 MSVC bctr Switch-Table Dispatch (6 cases + default!)
  {
    constexpr std::uint32_t k_sw_pc = 0x82090000U;
    constexpr std::uint32_t k_tbl_addr = 0x82091000U;
    // Layout:
    //   0x00: cmplwi cr0, r3, 5
    //   0x04: bgt cr0, default (0x50)
    //   0x08: lis r4, 0x8209
    //   0x0C: ori r4, r4, 0x1000
    //   0x10: rlwinm r5, r3, 2, 0, 29
    //   0x14: lwzx r6, r4, r5
    //   0x18: mtctr r6
    //   0x1C: bctr
    //   0x20: case 0: li r3, 100; blr
    //   0x28: case 1: li r3, 200; blr
    //   0x30: case 2: li r3, 300; blr
    //   0x38: case 3: li r3, 400; blr
    //   0x40: case 4: li r3, 500; blr
    //   0x48: case 5: li r3, 600; blr
    //   0x50: default: li r3, -1; blr
    const std::vector<std::uint32_t> sw_code = {
        EncD(10U, 0U, 3U, 5),            // 0x00: cmplwi cr0, r3, 5
        EncBc(12U, 1U, 0x4C),            // 0x04: bgt +0x4C -> 0x50
        EncD(15U, 4U, 0U, 0x8209),       // 0x08: lis r4, 0x8209
        EncD(24U, 4U, 4U, 0x1000),       // 0x0C: ori r4, r4, 0x1000
        EncM(21U, 3U, 5U, 2U, 0U, 29U),  // 0x10: rlwinm r5, r3, 2, 0, 29
        EncX(31U, 6U, 4U, 5U, 23U),      // 0x14: lwzx r6, r4, r5
        EncSpr(6U, 9U, 467U),            // 0x18: mtctr r6
        k_bctr,                          // 0x1C: bctr
        EncD(14U, 3U, 0U, 100),
        k_blr,  // 0x20: case 0
        EncD(14U, 3U, 0U, 200),
        k_blr,  // 0x28: case 1
        EncD(14U, 3U, 0U, 300),
        k_blr,  // 0x30: case 2
        EncD(14U, 3U, 0U, 400),
        k_blr,  // 0x38: case 3
        EncD(14U, 3U, 0U, 500),
        k_blr,  // 0x40: case 4
        EncD(14U, 3U, 0U, 600),
        k_blr,  // 0x48: case 5
        EncD(14U, 3U, 0U, -1),
        k_blr,  // 0x50: default
    };
    for (std::uint32_t c = 0U; c < 6U; ++c) {
      fx.mem.Write<std::uint32_t>(k_tbl_addr + (c * 4U), k_sw_pc + 0x20U + (c * 8U));
    }
    (void)fx.CompilePpc(sw_code, k_sw_pc);

    for (std::uint32_t c = 0U; c < 6U; ++c) {
      PPCContext ctx{};
      ctx.r[3] = c;
      REQUIRE(fx.backend.Execute(&ctx, k_sw_pc));
      CHECK(ctx.r[3] == (c + 1ULL) * 100ULL);
    }
    PPCContext def_ctx{};
    def_ctx.r[3] = 42ULL;
    REQUIRE(fx.backend.Execute(&def_ctx, k_sw_pc));
    CHECK(static_cast<std::int64_t>(def_ctx.r[3]) == -1LL);
  }

  const CodeAuditReport audit = fx.backend.code_cache().AuditAllCommittedCode();
  CHECK(audit.IsClean());
  CHECK(audit.dc_zva_count >= 1U);
}

// ============================================================================
// 6. Synthetic Real-World PPC64 + VMX128 Kernels Executed Natively in MAP_JIT
// ============================================================================

TEST_CASE("PPC64->A64 E2E Kernels: VMX128 4x4 vertex skinning, PPC64 SHA-256, 6-thread LL/SC queue",
          "[ppc][a64][e2e]") {
  PpcE2eHarness fx;
  const std::uint32_t arena = fx.mem.AllocatePhysical(0x40000U, 0x4000U, PageAccess::kReadWrite,
                                                      PhysicalMirror::kMirror64K);
  REQUIRE(arena != 0U);
  fx.mem.ZeroGuest(arena, 0x40000U);

  // 6A. VMX128 4x4 Matrix-Vector 2-Bone Vertex Skinning (64 vertices)
  {
    const std::vector<std::uint32_t> prog = BuildVmx128SkinningProgram();
    const std::uint32_t skin_pc = fx.CompilePpc(prog);

    constexpr std::uint32_t k_verts = 64U;
    const std::uint32_t in_v_ea = arena + 0x0000U;
    const std::uint32_t in_w_ea = arena + 0x1000U;
    const std::uint32_t mats_ea = arena + 0x2000U;
    const std::uint32_t out_v_ea = arena + 0x3000U;

    const std::array<std::array<float, 4>, 4> m0 = {{
        {0.8660254F, -0.5F, 0.0F, 1.5F},
        {0.5F, 0.8660254F, 0.0F, -2.0F},
        {0.0F, 0.0F, 1.0F, 3.25F},
        {0.0F, 0.0F, 0.0F, 1.0F},
    }};
    const std::array<std::array<float, 4>, 4> m1 = {{
        {1.0F, 0.0F, 0.0F, -4.0F},
        {0.0F, 0.7071068F, -0.7071068F, 0.5F},
        {0.0F, 0.7071068F, 0.7071068F, 1.0F},
        {0.0F, 0.0F, 0.0F, 1.0F},
    }};
    for (std::uint32_t r = 0U; r < 4U; ++r) {
      for (std::uint32_t c = 0U; c < 4U; ++c) {
        fx.mem.Write<float>(mats_ea + (r * 16U) + (c * 4U), m0[r][c]);
        fx.mem.Write<float>(mats_ea + 64U + (r * 16U) + (c * 4U), m1[r][c]);
      }
    }
    for (std::uint32_t i = 0U; i < k_verts; ++i) {
      const float x = static_cast<float>(i) * 0.25F - 8.0F;
      const float y = static_cast<float>((i * 7U) % 19U) - 9.0F;
      const float z = static_cast<float>((i * 13U) % 23U) - 11.0F;
      const float w0 = static_cast<float>(i) / static_cast<float>(k_verts - 1U);
      const float w1 = 1.0F - w0;
      fx.mem.Write<float>(in_v_ea + (i * 16U) + 0U, x);
      fx.mem.Write<float>(in_v_ea + (i * 16U) + 4U, y);
      fx.mem.Write<float>(in_v_ea + (i * 16U) + 8U, z);
      fx.mem.Write<float>(in_v_ea + (i * 16U) + 12U, 1.0F);
      fx.mem.Write<float>(in_w_ea + (i * 16U) + 0U, w0);
      fx.mem.Write<float>(in_w_ea + (i * 16U) + 4U, w1);
    }

    PPCContext ctx{};
    ctx.r[3] = in_v_ea;
    ctx.r[4] = in_w_ea;
    ctx.r[5] = mats_ea;
    ctx.r[6] = out_v_ea;
    ctx.r[7] = k_verts;
    REQUIRE(fx.backend.Execute(&ctx, skin_pc));

    for (std::uint32_t i = 0U; i < k_verts; ++i) {
      const float x = static_cast<float>(i) * 0.25F - 8.0F;
      const float y = static_cast<float>((i * 7U) % 19U) - 9.0F;
      const float z = static_cast<float>((i * 13U) % 23U) - 11.0F;
      const float w0 = static_cast<float>(i) / static_cast<float>(k_verts - 1U);
      const float w1 = 1.0F - w0;
      for (std::uint32_t row = 0U; row < 4U; ++row) {
        const float p0 = m0[row][0] * x + m0[row][1] * y + m0[row][2] * z + m0[row][3];
        const float p1 = m1[row][0] * x + m1[row][1] * y + m1[row][2] * z + m1[row][3];
        const float expected = p0 * w0 + p1 * w1;
        const auto actual = fx.mem.Read<float>(out_v_ea + (i * 16U) + (row * 4U));
        CHECK(actual == Catch::Approx(expected).margin(1e-4F));
      }
    }
  }

  // 6B. PPC64 SHA-256 Compression verified against NIST standard test vectors ("", "abc", 2-block)
  {
    const std::vector<std::uint32_t> prog = BuildPpcSha256CompressProgram();
    const std::uint32_t sha_pc = fx.CompilePpc(prog);

    const std::uint32_t h_ea = arena + 0x4000U;
    const std::uint32_t m_ea = arena + 0x4100U;
    const std::uint32_t k_ea = arena + 0x4200U;
    const std::uint32_t w_ea = arena + 0x4400U;
    for (std::uint32_t i = 0U; i < 64U; ++i) {
      fx.mem.Write<std::uint32_t>(k_ea + (i * 4U), k_sha256_k[i]);
    }

    auto run_sha256 = [&](std::string_view msg) -> std::array<std::uint32_t, 8> {
      for (std::uint32_t i = 0U; i < 8U; ++i) {
        fx.mem.Write<std::uint32_t>(h_ea + (i * 4U), k_sha256_init_h[i]);
      }
      // FIPS 180-4 padding
      std::vector<std::uint8_t> padded(msg.begin(), msg.end());
      padded.push_back(0x80U);
      while ((padded.size() % 64U) != 56U) {
        padded.push_back(0x00U);
      }
      const std::uint64_t bit_len = static_cast<std::uint64_t>(msg.size()) * 8ULL;
      for (std::uint32_t b = 8U; b > 0U; --b) {
        padded.push_back(static_cast<std::uint8_t>((bit_len >> ((b - 1U) * 8U)) & 0xFFU));
      }
      for (std::size_t off = 0U; off < padded.size(); off += 64U) {
        for (std::uint32_t j = 0U; j < 64U; ++j) {
          fx.mem.Write<std::uint8_t>(m_ea + j, padded[off + j]);
        }
        PPCContext ctx{};
        ctx.r[3] = h_ea;
        ctx.r[4] = m_ea;
        ctx.r[5] = k_ea;
        ctx.r[6] = w_ea;
        REQUIRE(fx.backend.Execute(&ctx, sha_pc));
      }
      std::array<std::uint32_t, 8> out{};
      for (std::uint32_t i = 0U; i < 8U; ++i) {
        out[i] = fx.mem.Read<std::uint32_t>(h_ea + (i * 4U));
      }
      return out;
    };

    // Vector 1: ""
    const auto d_empty = run_sha256("");
    const std::array<std::uint32_t, 8> exp_empty = {
        0xE3B0C442U, 0x98FC1C14U, 0x9AFBF4C8U, 0x996FB924U,
        0x27AE41E4U, 0x649B934CU, 0xA495991BU, 0x7852B855U,
    };
    CHECK(d_empty == exp_empty);

    // Vector 2: "abc"
    const auto d_abc = run_sha256("abc");
    const std::array<std::uint32_t, 8> exp_abc = {
        0xBA7816BFU, 0x8F01CFEAU, 0x414140DEU, 0x5DAE2223U,
        0xB00361A3U, 0x96177A9CU, 0xB410FF61U, 0xF20015ADU,
    };
    CHECK(d_abc == exp_abc);

    // Vector 3: 2-block NIST vector
    const auto d_2blk = run_sha256("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
    const std::array<std::uint32_t, 8> exp_2blk = {
        0x248D6A61U, 0xD20638B8U, 0xE5C02693U, 0x0C3E6039U,
        0xA33CE459U, 0x64FF2167U, 0xF6ECEDD4U, 0x19DB06C1U,
    };
    CHECK(d_2blk == exp_2blk);
  }

  // 6C. 6-Thread PPC64 lwarx/stwcx. Lock-Free MPSC Ticket Queue (Native MAP_JIT!)
  {
    const std::vector<std::uint32_t> prog = BuildPpcLockFreeQueueProgram();
    const std::uint32_t q_pc = fx.CompilePpc(prog);

    constexpr std::uint32_t k_threads = 6U;
    constexpr std::uint32_t k_ops_per_thread = 4000U;
    constexpr std::uint32_t k_total_ops = k_threads * k_ops_per_thread;

    const std::uint32_t tail_ea = arena + 0x8000U;
    const std::uint32_t ring_ea = arena + 0x9000U;
    fx.mem.Write<std::uint32_t>(tail_ea, 0U);
    fx.mem.ZeroGuest(ring_ea, k_total_ops * 4U);

    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (std::uint32_t t = 0U; t < k_threads; ++t) {
      workers.emplace_back([&, t]() {
        PPCContext ctx{};
        ctx.thread_id = t;
        ctx.r[3] = tail_ea;
        ctx.r[4] = ring_ea;
        ctx.r[5] = static_cast<std::uint64_t>(t + 1U) << 24U;
        ctx.r[6] = k_ops_per_thread;
        REQUIRE(fx.backend.Execute(&ctx, q_pc));
      });
    }
    for (auto& w : workers) {
      w.join();
    }

    CHECK(fx.mem.Read<std::uint32_t>(tail_ea) == k_total_ops);
    std::array<std::uint32_t, k_threads> seen_counts{};
    std::array<std::uint64_t, k_threads> seq_sums{};
    for (std::uint32_t idx = 0U; idx < k_total_ops; ++idx) {
      const auto entry = fx.mem.Read<std::uint32_t>(ring_ea + (idx * 4U));
      const std::uint32_t tid = entry >> 24U;
      const std::uint32_t seq = entry & 0x00FFFFFFU;
      REQUIRE(tid >= 1U);
      REQUIRE(tid <= k_threads);
      ++seen_counts[tid - 1U];
      seq_sums[tid - 1U] += seq;
    }
    const std::uint64_t expected_sum =
        static_cast<std::uint64_t>(k_ops_per_thread) * (k_ops_per_thread + 1ULL) / 2ULL;
    for (std::uint32_t t = 0U; t < k_threads; ++t) {
      CHECK(seen_counts[t] == k_ops_per_thread);
      CHECK(seq_sums[t] == expected_sum);
    }
  }

  CHECK(fx.backend.code_cache().AuditAllCommittedCode().IsClean());
}

// ============================================================================
// 7. Targeted A64 Fallback & Edge-Branch Coverage Booster (M3 / Non-FRINTTS / DCZID)
// ============================================================================

TEST_CASE(
    "A64 edge branches: M3 CSSC/FRINTTS/DCZID fallbacks, VecPack sat, VecSplat f32/f64, i64 vec",
    "[ppc][a64][e2e]") {
  // Exercise Apple9 (M3) & prohibited-DCZID software fallbacks to keep src/cpu/a64/ > 85% covered!
  A64CpuFeatures fallback_feats = A64CpuFeatures::DetectHost();
  fallback_feats.feat_cssc = false;
  fallback_feats.feat_afp = false;
  fallback_feats.feat_frintts = false;
  fallback_feats.dczid_prohibited = true;

  PpcE2eHarness fx(A64BackendConfig{.feature_overrides = fallback_feats});
  const std::uint32_t buf =
      fx.mem.AllocatePhysical(0x4000U, 0x4000U, PageAccess::kReadWrite, PhysicalMirror::kMirror64K);
  REQUIRE(buf != 0U);
  std::memset(fx.mem.TranslatePhysical(buf & physical_address_mask), 0xCC, 256U);

  HIRBuilder b;
  auto* x8 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt8);
  auto* x16 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt16);
  auto* x32 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), TypeName::kInt32);
  auto* x64 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(6U)), TypeName::kInt64);
  auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(7U)), TypeName::kInt32);
  auto* f32v = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(0U)), TypeName::kFloat32);
  auto* f64v = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(1U)), TypeName::kFloat64);
  auto* f64_nan = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(2U)), TypeName::kFloat64);
  auto* va = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(0U)), TypeName::kVec128);
  auto* vb = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(1U)), TypeName::kVec128);

  // Small-int SignExtend->i32, PopCount/Abs M3 fallback, CLZ i8, i8/i16->float convert, f64->i64
  // non-FRINTTS
  auto* se8 = b.SignExtend(x8, TypeName::kInt32);
  auto* se16 = b.SignExtend(x16, TypeName::kInt32);
  auto* pop8 = b.PopCount(x8);
  auto* pop32 = b.PopCount(x32);
  auto* abs32 = b.Abs(x32);
  auto* clz8 = b.CountLeadingZeros(x8);
  auto* i8_f = b.Convert(x8, TypeName::kFloat64, RoundingMode::kToNearest, ConvertFlags::kNone);
  auto* u16_f =
      b.Convert(x16, TypeName::kFloat32, RoundingMode::kToNearest, ConvertFlags::kUnsigned);
  auto* nf_i32 =
      b.Convert(f64_nan, TypeName::kInt32, RoundingMode::kToZero, ConvertFlags::kSaturate);
  auto* nf_i64 =
      b.Convert(f64_nan, TypeName::kInt64, RoundingMode::kToNearest, ConvertFlags::kSaturate);
  auto* nf_s32 =
      b.Convert(f32v, TypeName::kInt32, RoundingMode::kToPosInf, ConvertFlags::kSaturate);
  auto* nf_s64 =
      b.Convert(f32v, TypeName::kInt64, RoundingMode::kToNegInf, ConvertFlags::kSaturate);
  auto* sat_flag_f = b.DidSaturate(nf_s64);
  auto* rnd64_rn = b.Round(f64v, RoundingMode::kToNearest);

  // VecSplat from f32/f64, VecMulAdd integer + f64, VecShift i64, VecAdd/Sub i64/u64 sat, VecPack
  // DidSaturate
  auto* spl_f32 = b.VecSplat(f32v, VecLaneType::kFloat32);
  auto* spl_f64 = b.VecSplat(f64v, VecLaneType::kFloat64);
  auto* mla8 = b.VecMulAdd(va, vb, va, VecLaneType::kInt8);
  auto* mla16 = b.VecMulAdd(va, vb, mla8, VecLaneType::kInt16);
  auto* mla32 = b.VecMulAdd(va, vb, mla16, VecLaneType::kInt32);
  auto* mla64f = b.VecMulAdd(spl_f64, spl_f64, mla32, VecLaneType::kFloat64);
  auto* sh64_l = b.VecShiftLeft(va, b.LoadConstantUint8(3U), VecLaneType::kUint64);
  auto* sh64_r = b.VecShiftRight(sh64_l, b.LoadConstantUint8(1U), VecLaneType::kUint64);
  auto* sh64_a = b.VecShiftArithRight(sh64_r, b.LoadConstantUint8(1U), VecLaneType::kInt64);
  auto* sat_i64 = b.VecSub(b.VecAdd(va, vb, VecLaneType::kInt64, ArithFlags::kSaturate), vb,
                           VecLaneType::kInt64, ArithFlags::kSaturate);
  auto* sat_u64 = b.VecSub(b.VecAdd(va, vb, VecLaneType::kUint64, ArithFlags::kSaturate), vb,
                           VecLaneType::kUint64, ArithFlags::kSaturate);
  auto* pk_sat = b.VecPack(va, vb, PackType::kInt8Saturate);
  auto* pk_did_sat = b.DidSaturate(pk_sat);
  // 3.0-biased mantissa D3D pack inputs
  const auto biased =
      xello::cpu::hir::Vec128::FromU32(0x404000AAU, 0x40400055U, 0x40400033U, 0x404000FFU);
  auto* pk_biased_col =
      b.VecPack(b.VecLoadConst(biased), b.LoadZero(TypeName::kVec128), PackType::kD3dColor);
  auto* pk_biased_u10 =
      b.VecPack(b.VecLoadConst(biased), b.LoadZero(TypeName::kVec128), PackType::kUint2101010);
  auto* pk_biased_s10 =
      b.VecPack(b.VecLoadConst(biased), b.LoadZero(TypeName::kVec128), PackType::kSint2101010);

  // DC ZVA prohibited fallback -> 8x STP XZR, XZR
  b.MemsetZero128(ea);

  auto* res32 =
      b.Add(b.Add(se8, se16), b.Add(b.ZeroExtend(pop8, TypeName::kInt32), b.Add(pop32, abs32)));
  res32 = b.Add(
      res32, b.Add(b.ZeroExtend(clz8, TypeName::kInt32),
                   b.Add(nf_s32, b.ZeroExtend(b.Add(sat_flag_f, pk_did_sat), TypeName::kInt32))));
  auto* vmix = b.VecXor(b.VecXor(spl_f32, mla64f),
                        b.VecXor(b.VecXor(sh64_a, sat_i64), b.VecXor(sat_u64, pk_sat)));
  vmix = b.VecXor(vmix, b.VecXor(pk_biased_u10, pk_biased_s10));

  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(10U)),
                 b.ZeroExtend(nf_i32, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(11U)), nf_i64);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(12U)),
                 b.ZeroExtend(res32, TypeName::kInt64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(13U)), b.Add(x64, nf_s64));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfFpr(10U)), b.FpAdd(i8_f, rnd64_rn));
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfFpr(11U)), u16_f);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(10U)), pk_biased_col);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(11U)), vmix);
  b.Return();
  b.Finalize();

  CompilerOptions copts{};
  copts.enable_constant_propagation = false;
  copts.enable_simplification = false;
  copts.enable_dead_code_elimination = false;
  REQUIRE(PassManager::RunDefaultPipeline(b.Module(), copts).ok);
  REQUIRE(fx.backend.CompileHIR(b.Module(), 0x820B0000U, "fallback.xex").ok);

  PPCContext ctx{};
  ctx.r[3] = 0xF0U;
  ctx.r[4] = 0xFF80U;
  ctx.r[5] = static_cast<std::uint64_t>(static_cast<std::uint32_t>(-42));
  ctx.r[6] = 100ULL;
  ctx.r[7] = buf;
  float f0 = 3.25F;
  std::memcpy(&ctx.f[0], &f0, sizeof(float));
  ctx.f[1] = 2.5;
  ctx.f[2] = std::numeric_limits<double>::quiet_NaN();
  for (std::size_t i = 0U; i < 8U; ++i) {
    ctx.v[0].s16[i] = 500;
    ctx.v[1].s16[i] = -500;
  }

  REQUIRE(fx.backend.Execute(&ctx, 0x820B0000U));
  CHECK(static_cast<std::uint32_t>(ctx.r[10]) == 0x80000000U);
  CHECK(ctx.r[11] == 0x8000000000000000ULL);
  CHECK(ctx.v[10].u32[3] == 0xFFAA5533U);  // 3.0-biased D3DCOLOR in word 3: A=FF, R=AA, G=55, B=33!
  const std::uint8_t* zmem = fx.mem.TranslatePhysical(buf & physical_address_mask);
  for (std::size_t i = 0U; i < 128U; ++i) {
    REQUIRE(zmem[i] == 0x00U);
  }
  CHECK(zmem[128] == 0xCCU);
  CHECK(fx.backend.code_cache().AuditAllCommittedCode().IsClean());
}

// ============================================================================
// 8. Exhaustive Opcode Matrix (Updates, Full FPU, Full VMX128, Branches, Carry)
// ============================================================================

TEST_CASE("PPC64->A64 E2E: Exhaustive opcode matrix (updates, FPU, VMX128, branches, carry)",
          "[ppc][a64][e2e]") {
  PpcE2eHarness fx;

  // 8A. Update-form integer/FP loads & stores + lhbrx/sthbrx + lmw/stmw
  {
    const std::uint32_t buf = fx.mem.AllocatePhysical(0x4000U, 0x4000U, PageAccess::kReadWrite,
                                                      PhysicalMirror::kMirror64K);
    REQUIRE(buf != 0U);
    const std::vector<std::uint32_t> code = {
        // Store with update: stbu, sthu, stwu, stdu
        EncD(39U, 10U, 3U, 1),      // stbu r10, 1(r3)  -> r3 = buf+1
        EncD(45U, 11U, 3U, 3),      // sthu r11, 3(r3)  -> r3 = buf+4
        EncD(37U, 12U, 3U, 4),      // stwu r12, 4(r3)  -> r3 = buf+8
        EncDs(62U, 13U, 3U, 8, 1),  // stdu r13, 8(r3)  -> r3 = buf+16
        // Indexed store with update: stbux, sthux, stwux, stdux
        EncX(31U, 10U, 4U, 5U, 247U),  // stbux r10, r4, r5 (r4 += 8)
        EncX(31U, 11U, 4U, 5U, 439U),  // sthux r11, r4, r5 (r4 += 8)
        EncX(31U, 12U, 4U, 5U, 183U),  // stwux r12, r4, r5 (r4 += 8)
        EncX(31U, 13U, 4U, 5U, 181U),  // stdux r13, r4, r5 (r4 += 8)
        // Byte-reversed halfword store & load: sthbrx / lhbrx
        EncX(31U, 11U, 6U, 5U, 918U),  // sthbrx r11, r6, r5 (buf+0x80+8)
        EncX(31U, 20U, 6U, 5U, 790U),  // lhbrx  r20, r6, r5
        // Load back with update: lbzu, lhzu, lhau, lwzu, ldu
        EncD(35U, 21U, 7U, 1),      // lbzu r21, 1(r7)
        EncD(41U, 22U, 7U, 3),      // lhzu r22, 3(r7)
        EncD(43U, 23U, 7U, 0),      // lhau r23, 0(r7)  (sign-extends 0x8123)
        EncD(33U, 24U, 7U, 4),      // lwzu r24, 4(r7)
        EncDs(58U, 25U, 7U, 8, 1),  // ldu  r25, 8(r7)
        // Indexed load with update: lbzux, lhzux, lhaux, lwzux, ldux
        EncX(31U, 26U, 8U, 5U, 119U),  // lbzux r26, r8, r5
        EncX(31U, 27U, 8U, 5U, 311U),  // lhzux r27, r8, r5
        EncX(31U, 28U, 8U, 5U,
             375U),  // lhaux r28, r8, r5 -> reads 0x8123 from +16? No, r8 advanced +8 each
        EncX(31U, 29U, 8U, 5U, 53U),  // ldux  r29, r8, r5
        // stmw / lmw (r30..r31 at buf + 0x100)
        EncD(47U, 30U, 9U, 0x100),  // stmw r30, 0x100(r9)
        EncD(14U, 30U, 0U, 0),      // li r30, 0
        EncD(14U, 31U, 0U, 0),      // li r31, 0
        EncD(46U, 30U, 9U, 0x100),  // lmw r30, 0x100(r9)
        // FP loads/stores with update and indexed:
        // stfs/stfsu/stfsx/lfs/lfsu/lfsx/stfd/stfdu/stfdx/lfd/lfdu/lfdx
        EncD(52U, 0U, 9U, 0x120),       // stfs  f0, 0x120(r9)
        EncD(53U, 1U, 14U, 4),          // stfsu f1, 4(r14)
        EncX(31U, 2U, 9U, 15U, 663U),   // stfsx f2, r9, r15 (offset 0x130)
        EncD(54U, 3U, 9U, 0x140),       // stfd  f3, 0x140(r9)
        EncD(55U, 4U, 16U, 8),          // stfdu f4, 8(r16)
        EncX(31U, 5U, 9U, 17U, 727U),   // stfdx f5, r9, r17 (offset 0x158)
        EncD(48U, 10U, 9U, 0x120),      // lfs   f10, 0x120(r9)
        EncD(49U, 11U, 18U, 4),         // lfsu  f11, 4(r18)
        EncX(31U, 12U, 9U, 15U, 535U),  // lfsx  f12, r9, r15
        EncD(50U, 13U, 9U, 0x140),      // lfd   f13, 0x140(r9)
        EncD(51U, 14U, 19U, 8),         // lfdu  f14, 8(r19)
        EncX(31U, 15U, 9U, 17U, 599U),  // lfdx  f15, r9, r17
        k_blr,
    };

    PPCContext ctx{};
    ctx.r[3] = buf;
    ctx.r[4] = buf + 0x40U;
    ctx.r[5] = 8U;
    ctx.r[6] = buf + 0x80U;
    ctx.r[7] = buf;
    ctx.r[8] = buf + 0x40U;
    ctx.r[9] = buf;
    ctx.r[10] = 0xABU;
    ctx.r[11] = 0x8123U;
    ctx.r[12] = 0xCAFEBABEU;
    ctx.r[13] = 0x0123456789ABCDEFULL;
    ctx.r[14] = buf + 0x120U;
    ctx.r[15] = 0x130U;
    ctx.r[16] = buf + 0x140U;
    ctx.r[17] = 0x158U;
    ctx.r[18] = buf + 0x120U;
    ctx.r[19] = buf + 0x140U;
    ctx.r[30] = 0x11223344U;
    ctx.r[31] = 0x55667788U;
    ctx.f[0] = 1.5;
    ctx.f[1] = -2.25;
    ctx.f[2] = 3.75;
    ctx.f[3] = 123.456789;
    ctx.f[4] = -987.654321;
    ctx.f[5] = 0.0625;

    fx.RunPpc(code, ctx);
    CHECK(ctx.r[3] == buf + 16U);
    CHECK(ctx.r[4] == buf + 0x60U);
    CHECK(ctx.r[7] == buf + 16U);
    CHECK(ctx.r[8] == buf + 0x60U);
    CHECK(ctx.r[14] == buf + 0x124U);
    CHECK(ctx.r[16] == buf + 0x148U);
    CHECK(ctx.r[18] == buf + 0x124U);
    CHECK(ctx.r[19] == buf + 0x148U);
    CHECK(ctx.r[20] == 0x8123U);
    CHECK(fx.mem.Read<std::uint16_t>(buf + 0x88U) == 0x2381U);
    CHECK(ctx.r[21] == 0xABU);
    CHECK(ctx.r[22] == 0x8123U);
    CHECK(ctx.r[23] == 0xFFFFFFFFFFFF8123ULL);
    CHECK(ctx.r[24] == 0xCAFEBABEU);
    CHECK(ctx.r[25] == 0x0123456789ABCDEFULL);
    CHECK(ctx.r[26] == 0xABU);
    CHECK(ctx.r[27] == 0x8123U);
    CHECK(ctx.r[28] == 0xFFFFFFFFFFFFCAFEULL);  // top halfword of 0xCAFEBABE sign-extended!
    CHECK(ctx.r[29] == 0x0123456789ABCDEFULL);
    CHECK(ctx.r[30] == 0x11223344U);
    CHECK(ctx.r[31] == 0x55667788U);
    CHECK(ctx.f[10] == 1.5);
    CHECK(ctx.f[11] == -2.25);
    CHECK(ctx.f[12] == 3.75);
    CHECK(ctx.f[13] == 123.456789);
    CHECK(ctx.f[14] == -987.654321);
    CHECK(ctx.f[15] == 0.0625);
  }

  // 8B. Exhaustive scalar FPU arithmetic, FMA, sqrt, reciprocal/rsqrt estimates, sign ops
  {
    const std::vector<std::uint32_t> code = {
        EncA(59U, 10U, 1U, 2U, 0U, 21U),     // fadds  f10, f1, f2
        EncA(59U, 11U, 1U, 2U, 0U, 20U),     // fsubs  f11, f1, f2
        EncA(59U, 12U, 1U, 0U, 2U, 25U),     // fmuls  f12, f1, f2
        EncA(59U, 13U, 1U, 2U, 0U, 18U),     // fdivs  f13, f1, f2
        EncA(63U, 14U, 0U, 3U, 0U, 22U),     // fsqrt  f14, f3 (sqrt(16.0)=4.0)
        EncA(59U, 15U, 0U, 3U, 0U, 22U),     // fsqrts f15, f3 (sqrtf(16.0)=4.0)
        EncA(59U, 16U, 0U, 4U, 0U, 24U),     // fres   f16, f4 (1/4.0 = 0.25)
        EncA(63U, 17U, 0U, 4U, 0U, 24U),     // fre    f17, f4 (1/4.0 = 0.25)
        EncA(63U, 18U, 0U, 4U, 0U, 26U),     // frsqrte  f18, f4 (1/sqrt(4.0) = 0.5)
        EncA(59U, 19U, 0U, 4U, 0U, 26U),     // frsqrtes f19, f4 (1/sqrtf(4.0) = 0.5)
        EncA(63U, 20U, 1U, 2U, 3U, 29U),     // fmadd  f20 = f1*f3 + f2 (6*16 + 2 = 98)
        EncA(59U, 21U, 1U, 2U, 3U, 29U),     // fmadds f21 = f1*f3 + f2 (98)
        EncA(63U, 22U, 1U, 2U, 3U, 28U),     // fmsub  f22 = f1*f3 - f2 (94)
        EncA(59U, 23U, 1U, 2U, 3U, 28U),     // fmsubs f23 = f1*f3 - f2 (94)
        EncA(63U, 24U, 1U, 2U, 3U, 31U),     // fnmadd  f24 = -(f1*f3 + f2) (-98)
        EncA(59U, 25U, 1U, 2U, 3U, 31U),     // fnmadds f25 = -(f1*f3 + f2) (-98)
        EncA(63U, 26U, 1U, 2U, 3U, 30U),     // fnmsub  f26 = -(f1*f3 - f2) (-94)
        EncA(59U, 27U, 1U, 2U, 3U, 30U),     // fnmsubs f27 = -(f1*f3 - f2) (-94)
        EncX(63U, 28U, 0U, 5U, 72U),         // fmr   f28, f5 (-7.5)
        EncX(63U, 29U, 0U, 5U, 40U),         // fneg  f29, f5 (+7.5)
        EncX(63U, 30U, 0U, 5U, 264U),        // fabs  f30, f5 (+7.5)
        EncX(63U, 31U, 0U, 1U, 136U, true),  // fnabs. f31, f1 (-6.0), updates CR1
        k_blr,
    };

    PPCContext ctx{};
    ctx.f[1] = 6.0;
    ctx.f[2] = 2.0;
    ctx.f[3] = 16.0;
    ctx.f[4] = 4.0;
    ctx.f[5] = -7.5;
    fx.RunPpc(code, ctx);
    CHECK(ctx.f[10] == 8.0);
    CHECK(ctx.f[11] == 4.0);
    CHECK(ctx.f[12] == 12.0);
    CHECK(ctx.f[13] == 3.0);
    CHECK(ctx.f[14] == 4.0);
    CHECK(ctx.f[15] == 4.0);
    CHECK(std::fabs(ctx.f[16] - 0.25) < 1e-4);
    CHECK(std::fabs(ctx.f[17] - 0.25) < 1e-6);
    CHECK(std::fabs(ctx.f[18] - 0.5) < 1e-4);
    CHECK(std::fabs(ctx.f[19] - 0.5) < 1e-4);
    CHECK(ctx.f[20] == 98.0);
    CHECK(ctx.f[21] == 98.0);
    CHECK(ctx.f[22] == 94.0);
    CHECK(ctx.f[23] == 94.0);
    CHECK(ctx.f[24] == -98.0);
    CHECK(ctx.f[25] == -98.0);
    CHECK(ctx.f[26] == -94.0);
    CHECK(ctx.f[27] == -94.0);
    CHECK(ctx.f[28] == -7.5);
    CHECK(ctx.f[29] == 7.5);
    CHECK(ctx.f[30] == 7.5);
    CHECK(ctx.f[31] == -6.0);
  }

  // 8C. Exhaustive VMX128 Primary-5 & Primary-6 ALU, logical, shift, convert, round, estimate,
  // splat, merge, unpack, pack, compare
  {
    const auto enc_p6_shift = [](std::uint32_t vd, std::uint32_t va, std::uint32_t vb,
                                 std::uint32_t xo) constexpr noexcept {
      return (6U << 26U) | EncVd128(vd) | EncVa128(va) | EncVb128(vb) | xo;
    };
    const std::vector<std::uint32_t> code = {
        // Primary-5 FP + bitwise + select
        EncVx128P5(40U, 0U, 1U, 16U),   // vaddfp128   v40 = v0 + v1
        EncVx128P5(41U, 0U, 1U, 80U),   // vsubfp128   v41 = v0 - v1
        EncVx128P5(42U, 0U, 1U, 144U),  // vmulfp128   v42 = v0 * v1
        EncVx128P5(43U, 2U, 3U, 528U),  // vand128     v43 = v2 & v3
        EncVx128P5(44U, 2U, 3U, 592U),  // vandc128    v44 = v2 & ~v3
        EncVx128P5(45U, 2U, 3U, 656U),  // vnor128     v45 = ~(v2 | v3)
        EncVx128P5(46U, 2U, 3U, 720U),  // vor128      v46 = v2 | v3
        EncVx128P5(47U, 2U, 3U, 784U),  // vxor128     v47 = v2 ^ v3
        EncVx128P5(48U, 2U, 3U, 848U),  // vsel128     v48 = (v2 & ~v48) | (v3 & v48)
        // Primary-5 packs (128)
        EncVx128P5(49U, 4U, 5U, 512U),  // vpkshss128
        EncVx128P5(50U, 4U, 5U, 576U),  // vpkshus128
        EncVx128P5(51U, 6U, 7U, 640U),  // vpkswss128
        EncVx128P5(52U, 6U, 7U, 704U),  // vpkswus128
        EncVx128P5(53U, 4U, 5U, 768U),  // vpkuhum128
        EncVx128P5(54U, 4U, 5U, 832U),  // vpkuhus128
        EncVx128P5(55U, 6U, 7U, 896U),  // vpkuwum128
        EncVx128P5(56U, 6U, 7U, 960U),  // vpkuwus128
        // Primary-6 compares, min/max, merge, unpack
        EncVx128P6(57U, 0U, 0U, 1U),   // vcmpeqfp128. v57, v0, v0 -> all true
        EncVx128P6(58U, 0U, 1U, 2U),   // vcmpgefp128  v58, v0, v1
        EncVx128P6(59U, 1U, 0U, 6U),   // vcmpbfp128   v59, v1, v0 (bounds check |v1|<=v0)
        EncVx128P6(60U, 2U, 2U, 9U),   // vcmpequw128. v60, v2, v2 -> all true
        EncVx128P6(61U, 0U, 1U, 10U),  // vmaxfp128    v61, v0, v1
        EncVx128P6(62U, 0U, 1U, 11U),  // vminfp128    v62, v0, v1
        EncVx128P6(63U, 2U, 3U, 12U),  // vmrghw128    v63, v2, v3
        EncVx128P6(64U, 2U, 3U, 13U),  // vmrglw128    v64, v2, v3
        EncVx128P6(65U, 0U, 8U, 14U),  // vupkhsb128   v65, v8
        EncVx128P6(66U, 0U, 8U, 15U),  // vupklsb128   v66, v8
        // Primary-6 word shifts/rotates
        enc_p6_shift(67U, 2U, 9U, 80U),   // vrlw128  v67, v2, v9
        enc_p6_shift(68U, 2U, 9U, 208U),  // vslw128  v68, v2, v9
        enc_p6_shift(69U, 2U, 9U, 336U),  // vsraw128 v69, v2, v9
        enc_p6_shift(70U, 2U, 9U, 464U),  // vsrw128  v70, v2, v9
        // Primary-6 VX128_3 unary converts, rounds, estimates, splats
        EncVx128P6Unary(71U, 0U, 10U, 8U),     // vcfpsxws128 v71, v10, 0
        EncVx128P6Unary(72U, 0U, 10U, 9U),     // vcfpuxws128 v72, v10, 0
        EncVx128P6Unary(73U, 0U, 11U, 10U),    // vcsxwfp128  v73, v11, 0
        EncVx128P6Unary(74U, 0U, 12U, 11U),    // vcuxwfp128  v74, v12, 0
        EncVx128P6Unary(75U, 0U, 13U, 12U),    // vrfim128    v75, v13 (floor)
        EncVx128P6Unary(76U, 0U, 13U, 13U),    // vrfin128    v76, v13 (round nearest)
        EncVx128P6Unary(77U, 0U, 13U, 14U),    // vrfip128    v77, v13 (ceil)
        EncVx128P6Unary(78U, 0U, 13U, 15U),    // vrfiz128    v78, v13 (trunc)
        EncVx128P6Unary(79U, 0U, 14U, 24U),    // vrefp128     v79, v14 (1/x)
        EncVx128P6Unary(80U, 0U, 14U, 25U),    // vrsqrtefp128 v80, v14 (1/sqrt(x))
        EncVx128P6Unary(81U, 0U, 15U, 26U),    // vexptefp128  v81, v15 (2^x)
        EncVx128P6Unary(82U, 0U, 14U, 27U),    // vlogefp128   v82, v14 (log2(x))
        EncVx128P6Unary(83U, 2U, 2U, 28U),     // vspltw128    v83, v2, 2
        EncVx128P6Unary(84U, 0x1DU, 0U, 29U),  // vspltisw128  v84, -3 (0x1D sign-ext = -3)
        k_blr,
    };

    const auto make_f32 = [](float x, float y, float z, float w) noexcept {
      xello::cpu::ppc::Vec128 v{};
      v.f32[0] = x;
      v.f32[1] = y;
      v.f32[2] = z;
      v.f32[3] = w;
      return v;
    };
    const auto make_u32 = [](std::uint32_t x, std::uint32_t y, std::uint32_t z,
                             std::uint32_t w) noexcept {
      xello::cpu::ppc::Vec128 v{};
      v.u32[0] = x;
      v.u32[1] = y;
      v.u32[2] = z;
      v.u32[3] = w;
      return v;
    };

    PPCContext ctx{};
    ctx.v[0] = make_f32(10.0F, 20.0F, 30.0F, 40.0F);
    ctx.v[1] = make_f32(2.0F, 25.0F, 5.0F, 40.0F);
    ctx.v[2] = make_u32(0x80000010U, 0x12345678U, 0xAABBCCDDU, 0x0F0F0F0FU);
    ctx.v[3] = make_u32(0x00FF00FFU, 0xF0F0F0F0U, 0x0000FFFFU, 0x55555555U);
    ctx.v[48] = make_u32(0xFFFF0000U, 0x0000FFFFU, 0xFFFFFFFFU, 0x00000000U);
    // Halfword inputs for packs (host h^1 -> PPC h)
    for (std::size_t h = 0U; h < 8U; ++h) {
      ctx.v[4].s16[h ^ 1U] = static_cast<std::int16_t>(h == 0U ? 500 : (h == 1U ? -500 : 10));
      ctx.v[5].s16[h ^ 1U] = static_cast<std::int16_t>(h == 0U ? 300 : -20);
    }
    ctx.v[6] = make_u32(0x00010000U, 0xFFFF0000U, 100U, 0xFFFFFFFFU);
    ctx.v[7] = make_u32(40000U, 0xFFFFFF9CU, 5U, 0U);
    for (std::uint8_t p = 0U; p < 16U; ++p) {
      ctx.v[8].u8[p ^ 3U] = static_cast<std::uint8_t>(p < 8U ? (0xF8U + p) : p);
    }
    ctx.v[9] = make_u32(4U, 8U, 4U, 1U);
    ctx.v[10] = make_f32(42.0F, -15.0F, 100.0F, 0.0F);
    ctx.v[11] = make_u32(static_cast<std::uint32_t>(-10), 25U, 0U, 1000U);
    ctx.v[12] = make_u32(1U, 2U, 3U, 4U);
    ctx.v[13] = make_f32(2.3F, -2.3F, 2.7F, -2.7F);
    ctx.v[14] = make_f32(1.0F, 4.0F, 16.0F, 64.0F);
    ctx.v[15] = make_f32(0.0F, 1.0F, 3.0F, 4.0F);

    fx.RunPpc(code, ctx);

    // FP arith (12 checks)
    CHECK(ctx.v[40].f32[0] == 12.0F);
    CHECK(ctx.v[40].f32[1] == 45.0F);
    CHECK(ctx.v[40].f32[2] == 35.0F);
    CHECK(ctx.v[40].f32[3] == 80.0F);
    CHECK(ctx.v[41].f32[0] == 8.0F);
    CHECK(ctx.v[41].f32[1] == -5.0F);
    CHECK(ctx.v[41].f32[2] == 25.0F);
    CHECK(ctx.v[41].f32[3] == 0.0F);
    CHECK(ctx.v[42].f32[0] == 20.0F);
    CHECK(ctx.v[42].f32[1] == 500.0F);
    CHECK(ctx.v[42].f32[2] == 150.0F);
    CHECK(ctx.v[42].f32[3] == 1600.0F);
    // Bitwise & select (10 checks)
    CHECK(ctx.v[43].u32[0] == (0x80000010U & 0x00FF00FFU));
    CHECK(ctx.v[43].u32[1] == (0x12345678U & 0xF0F0F0F0U));
    CHECK(ctx.v[44].u32[0] == (0x80000010U & ~0x00FF00FFU));
    CHECK(ctx.v[44].u32[2] == (0xAABBCCDDU & ~0x0000FFFFU));
    CHECK(ctx.v[45].u32[0] == ~(0x80000010U | 0x00FF00FFU));
    CHECK(ctx.v[46].u32[0] == (0x80000010U | 0x00FF00FFU));
    CHECK(ctx.v[47].u32[0] == (0x80000010U ^ 0x00FF00FFU));
    CHECK(ctx.v[48].u32[0] == 0x00FF0010U);
    CHECK(ctx.v[48].u32[1] == 0x1234F0F0U);
    CHECK(ctx.v[48].u32[2] == 0x0000FFFFU);
    CHECK(ctx.v[48].u32[3] == 0x0F0F0F0FU);
    // Packs (12 checks)
    CHECK(static_cast<std::int8_t>(ctx.v[49].u8[0U ^ 3U]) == 127);
    CHECK(static_cast<std::int8_t>(ctx.v[49].u8[1U ^ 3U]) == -128);
    CHECK(static_cast<std::int8_t>(ctx.v[49].u8[2U ^ 3U]) == 10);
    CHECK(ctx.v[50].u8[0U ^ 3U] == 255U);
    CHECK(ctx.v[50].u8[1U ^ 3U] == 0U);
    CHECK(ctx.v[50].u8[8U ^ 3U] == 255U);
    CHECK(ctx.v[50].u8[9U ^ 3U] == 0U);
    CHECK(ctx.v[51].s16[0U ^ 1U] == 32767);
    CHECK(ctx.v[51].s16[1U ^ 1U] == -32768);
    CHECK(ctx.v[51].s16[2U ^ 1U] == 100);
    CHECK(ctx.v[52].u16[0U ^ 1U] == 65535U);
    CHECK(ctx.v[52].u16[1U ^ 1U] == 0U);
    CHECK(ctx.v[53].u8[0U ^ 3U] == static_cast<std::uint8_t>(500U & 0xFFU));
    CHECK(ctx.v[54].u8[0U ^ 3U] == 255U);
    CHECK(ctx.v[55].u16[2U ^ 1U] == 100U);
    CHECK(ctx.v[56].u16[0U ^ 1U] == 65535U);
    // Compares, min/max, merge, unpack (18 checks)
    CHECK(ctx.v[57].u32[0] == 0xFFFFFFFFU);
    CHECK(ctx.v[57].u32[3] == 0xFFFFFFFFU);
    CHECK(ctx.v[58].u32[0] == 0xFFFFFFFFU);
    CHECK(ctx.v[58].u32[1] == 0x00000000U);
    CHECK(ctx.v[58].u32[2] == 0xFFFFFFFFU);
    CHECK(ctx.v[58].u32[3] == 0xFFFFFFFFU);
    CHECK(ctx.v[59].u32[0] == 0x00000000U);  // |2| <= 10 -> in bounds
    CHECK(ctx.v[59].u32[1] == 0x80000000U);  // 25 > 20 -> upper bound violated
    CHECK(ctx.v[60].u32[0] == 0xFFFFFFFFU);
    CHECK(ctx.cr_fields[6] == cr_lt_mask);  // vcmpequw128. all-true -> CR6 = 0b1000
    CHECK(ctx.v[61].f32[0] == 10.0F);
    CHECK(ctx.v[61].f32[1] == 25.0F);
    CHECK(ctx.v[62].f32[0] == 2.0F);
    CHECK(ctx.v[62].f32[1] == 20.0F);
    CHECK(ctx.v[63].u32[0] == 0x80000010U);
    CHECK(ctx.v[63].u32[1] == 0x00FF00FFU);
    CHECK(ctx.v[63].u32[2] == 0x12345678U);
    CHECK(ctx.v[63].u32[3] == 0xF0F0F0F0U);
    CHECK(ctx.v[64].u32[0] == 0xAABBCCDDU);
    CHECK(ctx.v[64].u32[1] == 0x0000FFFFU);
    CHECK(ctx.v[64].u32[2] == 0x0F0F0F0FU);
    CHECK(ctx.v[64].u32[3] == 0x55555555U);
    CHECK(ctx.v[65].s16[0U ^ 1U] == -8);
    CHECK(ctx.v[65].s16[7U ^ 1U] == -1);
    CHECK(ctx.v[66].s16[0U ^ 1U] == 8);
    CHECK(ctx.v[66].s16[7U ^ 1U] == 15);
    // Word shifts/rotates (8 checks)
    CHECK(ctx.v[67].u32[0] == std::rotl(0x80000010U, 4));
    CHECK(ctx.v[67].u32[1] == std::rotl(0x12345678U, 8));
    CHECK(ctx.v[68].u32[0] == (0x80000010U << 4U));
    CHECK(ctx.v[68].u32[1] == (0x12345678U << 8U));
    CHECK(ctx.v[69].u32[0] == ArithRightShift32(0x80000010U, 4U));
    CHECK(ctx.v[69].u32[2] == ArithRightShift32(0xAABBCCDDU, 4U));
    CHECK(ctx.v[70].u32[0] == (0x80000010U >> 4U));
    CHECK(ctx.v[70].u32[3] == (0x0F0F0F0FU >> 1U));
    // Converts, rounds, estimates, splats (28 checks)
    CHECK(ctx.v[71].s32[0] == 42);
    CHECK(ctx.v[71].s32[1] == -15);
    CHECK(ctx.v[71].s32[2] == 100);
    CHECK(ctx.v[72].u32[0] == 42U);
    CHECK(ctx.v[72].u32[1] == 0U);
    CHECK(ctx.v[72].u32[2] == 100U);
    CHECK(ctx.v[73].f32[0] == -10.0F);
    CHECK(ctx.v[73].f32[1] == 25.0F);
    CHECK(ctx.v[73].f32[3] == 1000.0F);
    CHECK(ctx.v[74].f32[0] == 1.0F);
    CHECK(ctx.v[74].f32[1] == 2.0F);
    CHECK(ctx.v[74].f32[2] == 3.0F);
    CHECK(ctx.v[74].f32[3] == 4.0F);
    CHECK(ctx.v[75].f32[0] == 2.0F);
    CHECK(ctx.v[75].f32[1] == -3.0F);
    CHECK(ctx.v[76].f32[0] == 2.0F);
    CHECK(ctx.v[76].f32[2] == 3.0F);
    CHECK(ctx.v[77].f32[0] == 3.0F);
    CHECK(ctx.v[77].f32[1] == -2.0F);
    CHECK(ctx.v[78].f32[0] == 2.0F);
    CHECK(ctx.v[78].f32[1] == -2.0F);
    CHECK(ctx.v[78].f32[2] == 2.0F);
    CHECK(ctx.v[78].f32[3] == -2.0F);
    CHECK(std::fabs(ctx.v[79].f32[1] - 0.25F) < 1e-3F);
    CHECK(std::fabs(ctx.v[80].f32[1] - 0.5F) < 1e-3F);
    CHECK(std::fabs(ctx.v[80].f32[2] - 0.25F) < 1e-3F);
    CHECK(std::fabs(ctx.v[81].f32[0] - 1.0F) < 1e-3F);
    CHECK(std::fabs(ctx.v[81].f32[2] - 8.0F) < 1e-3F);
    CHECK(std::fabs(ctx.v[81].f32[3] - 16.0F) < 1e-3F);
    CHECK(std::fabs(ctx.v[82].f32[0] - 0.0F) < 1e-3F);
    CHECK(std::fabs(ctx.v[82].f32[1] - 2.0F) < 1e-3F);
    CHECK(std::fabs(ctx.v[82].f32[2] - 4.0F) < 1e-3F);
    CHECK(std::fabs(ctx.v[82].f32[3] - 6.0F) < 1e-3F);
    CHECK(ctx.v[83].u32[0] == 0xAABBCCDDU);
    CHECK(ctx.v[83].u32[3] == 0xAABBCCDDU);
    CHECK(ctx.v[84].s32[0] == -3);
    CHECK(ctx.v[84].s32[3] == -3);
  }

  // 8D. Standard AltiVec element loads/stores + lvsl/lvsr + splats
  {
    const std::uint32_t buf = fx.mem.AllocatePhysical(0x4000U, 0x4000U, PageAccess::kReadWrite,
                                                      PhysicalMirror::kMirror64K);
    REQUIRE(buf != 0U);
    for (std::uint32_t i = 0U; i < 32U; ++i) {
      fx.mem.Write<std::uint8_t>(buf + i, static_cast<std::uint8_t>(0x30U + i));
    }
    const std::vector<std::uint32_t> code = {
        EncX(31U, 1U, 0U, 3U, 6U),    // lvsl  v1, 0, r3 (ea%16 = 3)
        EncX(31U, 2U, 0U, 3U, 38U),   // lvsr  v2, 0, r3 (ea%16 = 3)
        EncX(31U, 3U, 0U, 3U, 7U),    // lvebx v3, 0, r3 (loads byte at buf+3 into byte lane 3)
        EncX(31U, 4U, 0U, 4U, 39U),   // lvehx v4, 0, r4 (loads halfword at buf+4)
        EncX(31U, 5U, 0U, 5U, 71U),   // lvewx v5, 0, r5 (loads word at buf+8)
        EncX(31U, 3U, 0U, 6U, 135U),  // stvebx v3, 0, r6 (stores byte lane 3 -> buf+0x43)
        EncX(31U, 4U, 0U, 7U, 167U),  // stvehx v4, 0, r7 (stores halfword lane 2 -> buf+0x44)
        EncX(31U, 5U, 0U, 8U, 199U),  // stvewx v5, 0, r8 (stores word lane 2 -> buf+0x48)
        EncVx(6U, 3U, 1U, 524U),      // vspltb   v6, v1, 3
        EncVx(7U, 1U, 1U, 588U),      // vsplth   v7, v1, 1
        EncVx(8U, 2U, 5U, 652U),      // vspltw   v8, v5, 2
        EncVx(9U, 0x1FU, 0U, 780U),   // vspltisb v9, -1
        EncVx(10U, 5U, 0U, 844U),     // vspltish v10, 5
        EncVx(11U, 7U, 0U, 908U),     // vspltisw v11, 7
        k_blr,
    };

    PPCContext ctx{};
    ctx.r[3] = buf + 3U;
    ctx.r[4] = buf + 4U;
    ctx.r[5] = buf + 8U;
    ctx.r[6] = buf + 0x43U;
    ctx.r[7] = buf + 0x44U;
    ctx.r[8] = buf + 0x48U;
    fx.RunPpc(code, ctx);
    CHECK(ctx.v[1].u8[0U ^ 3U] == 3U);
    CHECK(ctx.v[1].u8[15U ^ 3U] == 18U);
    CHECK(ctx.v[2].u8[0U ^ 3U] == 13U);
    CHECK(ctx.v[2].u8[15U ^ 3U] == 28U);
    CHECK(ctx.v[3].u8[3U ^ 3U] == 0x33U);
    CHECK(ctx.v[4].u16[2U ^ 1U] == 0x3435U);
    CHECK(ctx.v[5].u32[2] == 0x38393A3BU);
    CHECK(fx.mem.Read<std::uint8_t>(buf + 0x43U) == 0x33U);
    CHECK(fx.mem.Read<std::uint16_t>(buf + 0x44U) == 0x3435U);
    CHECK(fx.mem.Read<std::uint32_t>(buf + 0x48U) == 0x38393A3BU);
    CHECK(ctx.v[6].u8[0U ^ 3U] == 6U);
    CHECK(ctx.v[6].u8[15U ^ 3U] == 6U);
    CHECK(ctx.v[7].u16[0U ^ 1U] == 0x0506U);
    CHECK(ctx.v[7].u16[7U ^ 1U] == 0x0506U);
    CHECK(ctx.v[8].u32[0] == 0x38393A3BU);
    CHECK(ctx.v[8].u32[3] == 0x38393A3BU);
    CHECK(ctx.v[9].u32[0] == 0xFFFFFFFFU);
    CHECK(ctx.v[10].s16[0U ^ 1U] == 5);
    CHECK(ctx.v[10].s16[7U ^ 1U] == 5);
    CHECK(ctx.v[11].s32[0] == 7);
    CHECK(ctx.v[11].s32[3] == 7);
  }

  // 8E. All conditional branch forms (beq/bne/blt/bge/bgt/ble/bso/bns/bdnz/bdz/blrl) + extended
  // carry ALU
  {
    const std::uint32_t helper_pc = 0x820B8000U;
    const std::vector<std::uint32_t> helper = {
        EncD(14U, 25U, 25U, 100),  // addi r25, r25, 100
        k_blr,
    };
    REQUIRE(fx.CompilePpc(helper, helper_pc) == helper_pc);

    // Sub-test 1: branch matrix accumulating bitmask in r10
    const std::vector<std::uint32_t> code = {
        EncD(14U, 10U, 0U, 0),        // 0: li r10, 0
        EncD(11U, 0U, 3U, 0),         // 1: cmpwi cr0, r3, 0 (-5 -> LT)
        EncBc(12U, 0U, 8),            // 2: blt +8 (taken -> 4)
        EncD(24U, 10U, 10U, 0x0001),  // 3: skipped
        EncD(24U, 10U, 10U, 0x0002),  // 4: r10 |= 0x2
        EncBc(4U, 1U, 8),             // 5: ble +8 (GT=0 -> taken -> 7)
        EncD(24U, 10U, 10U, 0x0004),  // 6: skipped
        EncD(24U, 10U, 10U, 0x0008),  // 7: r10 |= 0x8
        EncD(11U, 4U, 4U, 7),         // 8: cmpwi cr1, r4, 7 (7==7 -> EQ, BI=6)
        EncBc(12U, 6U, 8),            // 9: beq cr1, +8 (taken -> 11)
        EncD(24U, 10U, 10U, 0x0010),  // 10: skipped
        EncD(24U, 10U, 10U, 0x0020),  // 11: r10 |= 0x20
        EncBc(4U, 4U, 8),             // 12: bge cr1, +8 (LT=0 -> taken -> 14)
        EncD(24U, 10U, 10U, 0x0040),  // 13: skipped
        EncD(24U, 10U, 10U, 0x0080),  // 14: r10 |= 0x80
        EncD(11U, 8U, 5U, 1),         // 15: cmpwi cr2, r5, 1 (10>1 -> GT, BI=9)
        EncBc(12U, 9U, 8),            // 16: bgt cr2, +8 (taken -> 18)
        EncD(24U, 10U, 10U, 0x0100),  // 17: skipped
        EncD(24U, 10U, 10U, 0x0200),  // 18: r10 |= 0x200
        EncBc(4U, 10U, 8),            // 19: bne cr2, +8 (EQ=0 -> taken -> 21)
        EncD(24U, 10U, 10U, 0x0400),  // 20: skipped
        EncD(24U, 10U, 10U, 0x0800),  // 21: r10 |= 0x800
        EncBc(4U, 11U, 8),            // 22: bns cr2, +8 (SO=0 -> taken -> 24)
        EncD(24U, 10U, 10U, 0x1000),  // 23: skipped
        EncD(24U, 10U, 10U, 0x2000),  // 24: r10 |= 0x2000
        // bdnz loop: CTR = 5 -> adds 3 five times = 15 in r11, then bdz taken!
        EncX(31U, 6U, 9U, 0U, 467U),   // 25: mtctr r6 (5)
        EncD(14U, 11U, 0U, 0),         // 26: li r11, 0
        EncD(14U, 11U, 11U, 3),        // 27: addi r11, r11, 3
        EncBc(16U, 0U, -4),            // 28: bdnz -4 (to 27)
        EncD(14U, 12U, 0U, 1),         // 29: li r12, 1
        EncX(31U, 12U, 9U, 0U, 467U),  // 30: mtctr r12 (1)
        EncBc(18U, 0U, 8),             // 31: bdz +8 (CTR 1->0 == 0 -> taken -> 33)
        EncD(14U, 11U, 11U, 99),       // 32: skipped
        EncD(14U, 11U, 11U, 1),        // 33: r11 = 16
        // blrl indirect call via LR to helper_pc (saving/restoring caller LR in r26)
        EncX(31U, 26U, 8U, 0U, 339U),  // 34: mflr r26
        EncX(31U, 7U, 8U, 0U, 467U),   // 35: mtlr r7 (helper_pc)
        0x4E800021U,                   // 36: blrl
        EncX(31U, 26U, 8U, 0U, 467U),  // 37: mtlr r26
        // Extended carry & logical ALU chain
        EncXo(20U, 13U, 14U, 8U),        // 38: subfc r20 = r14 - r13 (sets CA)
        EncXo(21U, 15U, 16U, 136U),      // 39: subfe r21 = ~r15 + r16 + CA
        EncXo(22U, 13U, 0U, 200U),       // 40: subfze r22 = ~r13 + CA
        EncXo(23U, 13U, 0U, 232U),       // 41: subfme r23 = ~r13 + CA - 1
        EncXo(24U, 13U, 14U, 10U),       // 42: addc  r24 = r13 + r14
        EncXo(27U, 13U, 14U, 138U),      // 43: adde  r27 = r13 + r14 + CA
        EncXo(28U, 13U, 0U, 202U),       // 44: addze r28 = r13 + CA
        EncXo(29U, 13U, 0U, 234U),       // 45: addme r29 = r13 + CA - 1
        EncX(31U, 13U, 17U, 14U, 60U),   // 46: andc  r17 = r13 & ~r14
        EncX(31U, 13U, 18U, 14U, 412U),  // 47: orc   r18 = r13 | ~r14
        EncX(31U, 13U, 19U, 14U, 476U),  // 48: nand  r19 = ~(r13 & r14)
        EncX(31U, 13U, 30U, 14U, 124U),  // 49: nor   r30 = ~(r13 | r14)
        EncX(31U, 13U, 31U, 14U, 284U),  // 50: eqv   r31 = ~(r13 ^ r14)
        k_blr,
    };

    PPCContext ctx{};
    ctx.r[3] = static_cast<std::uint64_t>(-5);
    ctx.r[4] = 7ULL;
    ctx.r[5] = 10ULL;
    ctx.r[6] = 5ULL;
    ctx.r[7] = helper_pc;
    ctx.r[13] = 0xF0F0000000000005ULL;
    ctx.r[14] = 0x0FF000000000000AULL;
    ctx.r[15] = 10ULL;
    ctx.r[16] = 20ULL;
    ctx.r[25] = 7ULL;

    fx.RunPpc(code, ctx);
    CHECK(ctx.r[10] == 0x2AAAU);
    CHECK(ctx.r[11] == 16ULL);
    CHECK(ctx.r[25] == 107ULL);
    CHECK(ctx.r[20] == (ctx.r[14] - ctx.r[13]));
    // Xbox 360 MSR[SF]=0 computes XER.CA from the 32-bit low-word carry out (bit 32) while
    // retaining full 64-bit GPR results:
    // - subfc(r14 - r13): low32 10 >=u 5 -> CA=1
    // - subfe(~r15 + r16 + 1): low32 (~10u + 20u + 1u) carries -> CA=1
    // - subfze(~r13 + 1): low32 (~5u + 1u) does not carry -> CA=0
    // - addc(r13 + r14): low32 (5u + 10u) does not carry -> CA=0
    // - adde(r13 + r14 + 0): low32 (5u + 10u) does not carry -> CA=0
    // - addze(r13 + 0): low32 (5u + 0u) does not carry -> CA=0
    CHECK(ctx.r[21] == (~ctx.r[15] + ctx.r[16] + 1ULL));
    CHECK(ctx.r[22] == (~ctx.r[13] + 1ULL));
    CHECK(ctx.r[23] == (~ctx.r[13] - 1ULL));
    CHECK(ctx.r[24] == (ctx.r[13] + ctx.r[14]));
    CHECK(ctx.r[27] == (ctx.r[13] + ctx.r[14] + 0ULL));
    CHECK(ctx.r[28] == (ctx.r[13] + 0ULL));
    CHECK(ctx.r[29] == (ctx.r[13] - 1ULL));
    CHECK(ctx.r[17] == (ctx.r[13] & ~ctx.r[14]));
    CHECK(ctx.r[18] == (ctx.r[13] | ~ctx.r[14]));
    CHECK(ctx.r[19] == ~(ctx.r[13] & ctx.r[14]));
    CHECK(ctx.r[30] == ~(ctx.r[13] | ctx.r[14]));
    CHECK(ctx.r[31] == ~(ctx.r[13] ^ ctx.r[14]));
  }

  // 8E-2. Xbox 360 MSR[SF]=0 32-bit XER.CA E2E regression (Diablo III `*r25 != -1` MSVC idiom)
  {
    const std::uint32_t slot_addr =
        fx.mem.AllocateVirtual(0x1000U, 0x1000U, PageAccess::kReadWrite);
    REQUIRE(slot_addr != 0U);
    // Exact retail PPC sequence:
    //   lwz    r11, 0(r25)      ; 0xFFFFFFFF -> r11 = 0x00000000_FFFFFFFF
    //   addi   r11, r11, 1      ; r11 = 0x00000001_00000000 (low 32b == 0, bit 32 == 1)
    //   addic  r9,  r11, -1     ; r9 = 0x00000000_FFFFFFFF; 32-bit CA = 0 iff *r25 == -1!
    //   subfe. r23, r9, r11     ; r23 = ~r9 + r11 + CA = CA (0 when *r25 == -1, 1 otherwise)
    //   bne    cr0, +8          ; skips slot-alloc marker iff *r25 != -1
    //   li     r10, 1           ; reached ONLY when *r25 == -1
    //   blr
    const std::vector<std::uint32_t> d3_code = {
        EncD(32U, 11U, 25U, 0),                  // lwz    r11, 0(r25)
        EncD(14U, 11U, 11U, 1),                  // addi   r11, r11, 1
        EncD(12U, 9U, 11U, -1),                  // addic  r9, r11, -1
        EncXo(23U, 9U, 11U, 136U, false, true),  // subfe. r23, r9, r11
        EncD(14U, 10U, 0U, 0),                   // li     r10, 0
        EncBc(4U, 2U, 8),                        // bne    cr0, +8 (to blr)
        EncD(14U, 10U, 0U, 1),                   // li     r10, 1 (slot alloc path)
        k_blr,
    };

    // Case 1: *r25 == 0xFFFFFFFF (-1) -> CA=0, r23=0, CR0.EQ=1, bne NOT taken -> r10=1.
    const std::uint32_t d3_pc = fx.CompilePpc(d3_code);
    fx.mem.Write<std::uint32_t>(slot_addr, 0xFFFFFFFFU);
    PPCContext ctx_neg1{};
    ctx_neg1.r[25] = slot_addr;
    REQUIRE(fx.backend.Execute(&ctx_neg1, d3_pc));
    CHECK(ctx_neg1.r[11] == 0x0000000100000000ULL);
    CHECK(ctx_neg1.r[9] == 0x00000000FFFFFFFFULL);
    CHECK(ctx_neg1.r[23] == 0ULL);
    CHECK(ctx_neg1.r[10] == 1ULL);

    // Case 2: *r25 == 0 -> CA=1, r23=1, CR0.EQ=0, bne taken -> r10=0.
    fx.mem.Write<std::uint32_t>(slot_addr, 0U);
    PPCContext ctx_zero{};
    ctx_zero.r[25] = slot_addr;
    REQUIRE(fx.backend.Execute(&ctx_zero, d3_pc));
    CHECK(ctx_zero.r[23] == 1ULL);
    CHECK(ctx_zero.r[10] == 0ULL);

    // Case 3: *r25 == 42 -> CA=1, r23=1, bne taken -> r10=0.
    fx.mem.Write<std::uint32_t>(slot_addr, 42U);
    PPCContext ctx_42{};
    ctx_42.r[25] = slot_addr;
    REQUIRE(fx.backend.Execute(&ctx_42, d3_pc));
    CHECK(ctx_42.r[23] == 1ULL);
    CHECK(ctx_42.r[10] == 0ULL);
  }

  // 8F. Parametrized 160-vector integer/shift/FPU/VMX128 verification table
  {
    const std::vector<std::uint32_t> alu_vec = {
        EncXo(10U, 3U, 4U, 266U, false, true),  // add.   r10 = r3 + r4
        EncXo(11U, 3U, 4U, 40U, false, true),   // subf.  r11 = r4 - r3
        EncXo(12U, 3U, 4U, 233U),               // mulld  r12 = r3 * r4
        EncX(31U, 3U, 13U, 4U, 28U),            // and    r13 = r3 & r4
        EncX(31U, 3U, 14U, 4U, 444U),           // or     r14 = r3 | r4
        EncX(31U, 3U, 15U, 4U, 316U),           // xor    r15 = r3 ^ r4
        EncX(31U, 3U, 16U, 5U, 27U),            // sld    r16 = r3 << r5
        EncX(31U, 3U, 17U, 5U, 539U),           // srd    r17 = r3 >> r5
        EncX(31U, 3U, 18U, 5U, 794U),           // srad   r18 = s64(r3) >> r5
        EncX(31U, 3U, 19U, 0U, 58U),            // cntlzd r19 = clz64(r3)
        EncX(31U, 3U, 20U, 0U, 26U),            // cntlzw r20 = clz32(u32(r3))
        EncX(31U, 3U, 21U, 0U, 954U),           // extsb  r21 = s8(r3)
        EncX(31U, 3U, 22U, 0U, 922U),           // extsh  r22 = s16(r3)
        EncX(31U, 3U, 23U, 0U, 986U),           // extsw  r23 = s32(r3)
        k_blr,
    };
    const std::uint32_t pc = fx.CompilePpc(alu_vec);

    struct VecCase {
      std::uint64_t a;
      std::uint64_t b;
      std::uint64_t sh;
    };
    constexpr std::array<VecCase, 16> cases = {{
        {.a = 0x0000000000000000ULL, .b = 0x0000000000000000ULL, .sh = 0U},
        {.a = 0x0000000000000001ULL, .b = 0xFFFFFFFFFFFFFFFFULL, .sh = 1U},
        {.a = 0x8000000000000000ULL, .b = 0x7FFFFFFFFFFFFFFFULL, .sh = 7U},
        {.a = 0xDEADBEEFCAFEBABEULL, .b = 0x0123456789ABCDEFULL, .sh = 13U},
        {.a = 0x0000000000000080ULL, .b = 0x0000000000008000ULL, .sh = 31U},
        {.a = 0x0000000080000000ULL, .b = 0x000000000000007FULL, .sh = 32U},
        {.a = 0xFFFFFFFFFFFFFFFFULL, .b = 0xFFFFFFFFFFFFFFFFULL, .sh = 63U},
        {.a = 0x123456789ABCDEF0ULL, .b = 0xFEDCBA9876543210ULL, .sh = 64U},
        {.a = 0x0000000000000001ULL, .b = 0x0000000000000002ULL, .sh = 65U},
        {.a = 0x8000000000000001ULL, .b = 0x8000000000000001ULL, .sh = 64U},
        {.a = 0x00FF00FF00FF00FFULL, .b = 0xFF00FF00FF00FF00ULL, .sh = 8U},
        {.a = 0x5555555555555555ULL, .b = 0xAAAAAAAAAAAAAAAAULL, .sh = 3U},
        {.a = 0x7FFFFFFF00000001ULL, .b = 0x00000000FFFFFFFFULL, .sh = 16U},
        {.a = 0x0000000000000000ULL, .b = 0x8000000000000000ULL, .sh = 63U},
        {.a = 0x0102030405060708ULL, .b = 0x0807060504030201ULL, .sh = 24U},
        {.a = 0x8000000080008080ULL, .b = 0x7FFFFFFF7FFF7F7FULL, .sh = 4U},
    }};
    for (const auto& tc : cases) {
      PPCContext ctx{};
      ctx.r[3] = tc.a;
      ctx.r[4] = tc.b;
      ctx.r[5] = tc.sh;
      REQUIRE(fx.backend.Execute(&ctx, pc));
      CHECK(ctx.r[10] == (tc.a + tc.b));
      CHECK(ctx.r[11] == (tc.b - tc.a));
      CHECK(ctx.r[12] == (tc.a * tc.b));
      CHECK(ctx.r[13] == (tc.a & tc.b));
      CHECK(ctx.r[14] == (tc.a | tc.b));
      CHECK(ctx.r[15] == (tc.a ^ tc.b));
      const std::uint64_t sh7 = tc.sh & 0x7FU;
      CHECK(ctx.r[16] == (sh7 < 64U ? (tc.a << sh7) : 0ULL));
      CHECK(ctx.r[17] == (sh7 < 64U ? (tc.a >> sh7) : 0ULL));
      CHECK(ctx.r[18] == ArithRightShift64(tc.a, sh7));
      CHECK(ctx.r[19] == static_cast<std::uint64_t>(std::countl_zero(tc.a)));
      CHECK(ctx.r[20] ==
            static_cast<std::uint64_t>(std::countl_zero(static_cast<std::uint32_t>(tc.a))));
      CHECK(ctx.r[21] ==
            static_cast<std::uint64_t>(static_cast<std::int64_t>(static_cast<std::int8_t>(tc.a))));
      CHECK(ctx.r[22] ==
            static_cast<std::uint64_t>(static_cast<std::int64_t>(static_cast<std::int16_t>(tc.a))));
      CHECK(ctx.r[23] ==
            static_cast<std::uint64_t>(static_cast<std::int64_t>(static_cast<std::int32_t>(tc.a))));
    }
  }

  CHECK(fx.backend.code_cache().AuditAllCommittedCode().IsClean());
}

TEST_CASE("PPC b __restgprlr_N and tail bctr return cleanly without falling into next basic block",
          "[ppc][a64][tailcall]") {
  PpcE2eHarness fx;

  // Allocate guest stack in low VA so __savegprlr / __restgprlr stack ops execute authentically.
  constexpr std::uint32_t stack_base = 0x10020000U;
  REQUIRE(fx.mem.AllocateAt(0x10010000U, 0x00010000U, PageAccess::kReadWrite));

  // Synthetic Xbox 360 MSVC __restgprlr_30 at 0x82010000:
  //   ld    r30, -24(r1)
  //   ld    r31, -16(r1)
  //   lwz   r12, -8(r1)
  //   mtlr  r12
  //   blr
  constexpr std::uint32_t restgprlr_30_pc = 0x82010000U;
  const std::vector<std::uint32_t> restgprlr_30 = {
      EncDs(58U, 30U, 1U, -24, 0U),  // ld r30, -24(r1)
      EncDs(58U, 31U, 1U, -16, 0U),  // ld r31, -16(r1)
      EncD(32U, 12U, 1U, -8),        // lwz r12, -8(r1)
      EncX(31U, 12U, 8U, 0U, 467U),  // mtlr r12
      k_blr,
  };
  REQUIRE(fx.CompilePpc(restgprlr_30, restgprlr_30_pc) == restgprlr_30_pc);

  // Caller at 0x82010100 matching exact Xbox 360 MSVC non-final epilogue tail-call pattern:
  //   0x82010100: std   r30, -24(r1)
  //   0x82010104: std   r31, -16(r1)
  //   0x82010108: stwu  r1, -128(r1)
  //   0x8201010C: li    r30, 0x55
  //   0x82010110: cmpwi cr0, r3, 0
  //   0x82010114: bne   cr0, +16  (-> 0x82010124 alt block!)
  //   0x82010118: li    r3, 42
  //   0x8201011C: addi  r1, r1, 128
  //   0x82010120: b     restgprlr_30_pc  (rel = -0x120; LK=0 tail call in non-final block!)
  //   0x82010124: li    r10, 0xBAD       (NEXT BASIC BLOCK - must NOT execute after b __restgprlr!)
  //   0x82010128: addi  r1, r1, 128
  //   0x8201012C: blr
  constexpr std::uint32_t caller_pc = 0x82010100U;
  const std::vector<std::uint32_t> caller = {
      EncDs(62U, 30U, 1U, -24, 0U),                                            // std r30, -24(r1)
      EncDs(62U, 31U, 1U, -16, 0U),                                            // std r31, -16(r1)
      EncD(37U, 1U, 1U, -128),                                                 // stwu r1, -128(r1)
      EncD(14U, 30U, 0U, 0x55),                                                // li r30, 0x55
      EncD(11U, 0U, 3U, 0),                                                    // cmpwi cr0, r3, 0
      EncBc(4U, 2U, 16),                                                       // bne +16
      EncD(14U, 3U, 0U, 42),                                                   // li r3, 42
      EncD(14U, 1U, 1U, 128),                                                  // addi r1, r1, 128
      EncB(static_cast<std::int32_t>(restgprlr_30_pc - (caller_pc + 0x20U))),  // b __restgprlr_30
      EncD(14U, 10U, 0U, 0x0BAD),                                              // li r10, 0x0BAD
      EncD(14U, 1U, 1U, 128),                                                  // addi r1, r1, 128
      k_blr,
  };
  REQUIRE(fx.CompilePpc(caller, caller_pc) == caller_pc);

  // Also test tail bctr in a non-final basic block -> calls restgprlr_30_pc via CTR.
  constexpr std::uint32_t bctr_caller_pc = 0x82010200U;
  const std::vector<std::uint32_t> bctr_caller = {
      EncDs(62U, 30U, 1U, -24, 0U),  // std r30, -24(r1)
      EncDs(62U, 31U, 1U, -16, 0U),  // std r31, -16(r1)
      EncD(37U, 1U, 1U, -128),       // stwu r1, -128(r1)
      EncD(11U, 0U, 3U, 0),          // cmpwi cr0, r3, 0
      EncBc(4U, 2U, 20),             // bne +20
      EncD(14U, 3U, 0U, 77),         // li r3, 77
      EncD(14U, 1U, 1U, 128),        // addi r1, r1, 128
      EncX(31U, 7U, 9U, 0U, 467U),   // mtctr r7
      k_bctr,                        // tail bctr in non-final block!
      EncD(14U, 10U, 0U, 0x0BEE),    // li r10, 0x0BEE (poison block)
      EncD(14U, 1U, 1U, 128),        // addi r1, r1, 128
      k_blr,
  };
  REQUIRE(fx.CompilePpc(bctr_caller, bctr_caller_pc) == bctr_caller_pc);

  {
    PPCContext ctx{};
    ctx.r[1] = stack_base - 0x80U;
    ctx.r[3] = 0ULL;
    ctx.r[10] = 0ULL;
    ctx.r[30] = 0xCAFEBABEULL;
    ctx.r[31] = 0x12345678ULL;
    REQUIRE(fx.backend.Execute(&ctx, caller_pc));
    CHECK(ctx.r[3] == 42ULL);
    CHECK(ctx.r[10] == 0ULL);  // MUST NOT have fallen through to 0x82010124!
    CHECK(ctx.r[1] == stack_base - 0x80U);
    CHECK(ctx.r[30] == 0xCAFEBABEULL);
    CHECK(ctx.r[31] == 0x12345678ULL);
  }

  {
    PPCContext ctx{};
    ctx.r[1] = stack_base - 0x80U;
    ctx.r[3] = 0ULL;
    ctx.r[7] = restgprlr_30_pc;
    ctx.r[10] = 0ULL;
    ctx.r[30] = 0xABCDEF01ULL;
    ctx.r[31] = 0x23456789ULL;
    REQUIRE(fx.backend.Execute(&ctx, bctr_caller_pc));
    CHECK(ctx.r[3] == 77ULL);
    CHECK(ctx.r[10] == 0ULL);  // MUST NOT have fallen through after tail bctr!
    CHECK(ctx.r[1] == stack_base - 0x80U);
    CHECK(ctx.r[30] == 0xABCDEF01ULL);
    CHECK(ctx.r[31] == 0x23456789ULL);
  }

  CHECK(fx.backend.code_cache().AuditAllCommittedCode().IsClean());
}

// ============================================================================
// P0-4: Exhaustive Xenon VMX128 vupkd3d128 / vpkd3d128 Hardware Semantics E2E
// ============================================================================

TEST_CASE("PPC64->A64 E2E P0-4: vupkd3d128 & vpkd3d128 biases, word 3/2..3, BE halves & retail",
          "[cpu][ppc][a64][e2e][p0-4]") {
  PpcE2eHarness fx;

  // 1. Exact unpack bit-patterns (1.0f-bias unsigned, 3.0f-bias signed, word 3 / words 2..3,
  //    big-endian halfwords) & round-trip identity across ALL d3d_type 0..5!
  {
    const std::vector<std::uint32_t> code = {
        // type 0: D3DCOLOR (v1.w3 -> v10 1.0f-biased unpack; v7 3.0f-biased -> v20 pack clear)
        EncVx128P6Unary(10U, 0U << 2U, 1U, 31U),
        EncVpkd3d128(20U, 7U, 0U, 1U, 0U),
        // type 1: NORMSHORT2 (v2.w3 -> v11 3.0f-biased unpack -> v21 repack clear pack=0)
        EncVx128P6Unary(11U, 1U << 2U, 2U, 31U),
        EncVpkd3d128(21U, 11U, 1U, 0U, 0U),
        // type 2: NORMPACKED32 (v3.w3 -> v12 unpack: s10 3.0f-biased, u2 W 1.0f-biased;
        // v8 has 3.0f-biased W for repack into v22)
        EncVx128P6Unary(12U, 2U << 2U, 3U, 31U),
        EncVpkd3d128(22U, 8U, 2U, 1U, 0U),
        // type 3: FLOAT16_2 (v4.w3 -> v13 unpack -> v23 repack clear pack=1)
        EncVx128P6Unary(13U, 3U << 2U, 4U, 31U),
        EncVpkd3d128(23U, 13U, 3U, 1U, 0U),
        // type 4: NORMSHORT4 (v5.w2..3 -> v14 3.0f-biased unpack -> v24 repack clear pack=0)
        EncVx128P6Unary(14U, 4U << 2U, 5U, 31U),
        EncVpkd3d128(24U, 14U, 4U, 0U, 0U),
        // type 5: FLOAT16_4 (v6.w2..3 -> v15 unpack -> v25 repack clear pack=1)
        EncVx128P6Unary(15U, 5U << 2U, 6U, 31U),
        EncVpkd3d128(25U, 15U, 5U, 1U, 0U),
        k_blr,
    };

    PPCContext ctx{};
    // Pre-fill destinations with sentinel words to prove pack=0/1 CLEAR untouched lanes to 0!
    for (std::uint32_t r = 20U; r <= 25U; ++r) {
      ctx.v[r].u32[0] = 0xDEADBEEFU;
      ctx.v[r].u32[1] = 0xCAFEBABEU;
      ctx.v[r].u32[2] = 0x11223344U;
      ctx.v[r].u32[3] = 0x55667788U;
    }

    // D3DCOLOR in word 3: A=0xFE, R=0xAB, G=0x56, B=0x12
    ctx.v[1].u32[3] = 0xFEAB5612U;
    ctx.v[7].u32[0] = 0x404000ABU;  // 3.0f-biased pack inputs (R, G, B, A)
    ctx.v[7].u32[1] = 0x40400056U;
    ctx.v[7].u32[2] = 0x40400012U;
    ctx.v[7].u32[3] = 0x404000FEU;
    // NORMSHORT2 in word 3 (BE halfwords: hi16 = s0 = -32768, lo16 = s1 = +32767)
    ctx.v[2].u32[3] = 0x80007FFFU;
    // NORMPACKED32 in word 3: x = -512 (0x200), y = -1 (0x3FF), z = +511 (0x1FF), w = 3 (0b11)
    ctx.v[3].u32[3] = (3U << 30U) | (0x1FFU << 20U) | (0x3FFU << 10U) | 0x200U;
    ctx.v[8].u32[0] = 0x403FFE00U;  // 3.0 - 512 * 2^-22
    ctx.v[8].u32[1] = 0x403FFFFFU;  // 3.0 -   1 * 2^-22
    ctx.v[8].u32[2] = 0x404001FFU;  // 3.0 + 511 * 2^-22
    ctx.v[8].u32[3] = 0x40400003U;  // 3.0 +   3 * 2^-22
    // FLOAT16_2 in word 3 (BE halfwords: hi16 = h0 = 1.5, lo16 = h1 = -65504.0)
    ctx.v[4].u32[3] = (0x3E00U << 16U) | 0xFBFFU;
    // NORMSHORT4 in words 2..3 (BE halfwords: [-32768, -1], [0, +32767])
    ctx.v[5].u32[2] = 0x8000FFFFU;
    ctx.v[5].u32[3] = 0x00007FFFU;
    // FLOAT16_4 in words 2..3 (BE halfwords: [0.0, 1.0], [-2.5, +65504.0])
    ctx.v[6].u32[2] = (0x0000U << 16U) | 0x3C00U;
    ctx.v[6].u32[3] = (0xC100U << 16U) | 0x7BFFU;

    fx.RunPpc(code, ctx);

    // Check D3DCOLOR (type 0): 1.0f-biased unpack (0x3F800000 | byte) + 3.0f-biased pack -> word 3
    CHECK(ctx.v[10].u32[0] == 0x3F8000ABU);
    CHECK(ctx.v[10].u32[1] == 0x3F800056U);
    CHECK(ctx.v[10].u32[2] == 0x3F800012U);
    CHECK(ctx.v[10].u32[3] == 0x3F8000FEU);
    CHECK(ctx.v[20].u32[0] == 0U);
    CHECK(ctx.v[20].u32[1] == 0U);
    CHECK(ctx.v[20].u32[2] == 0U);
    CHECK(ctx.v[20].u32[3] == 0xFEAB5612U);

    // Check NORMSHORT2 (type 1): 3.0f-biased ([-32768, +32767], Z=0.0f, W=1.0f) + round-trip -> w3
    CHECK(ctx.v[11].u32[0] == 0x403F8000U);  // 3.0 - 32768 * 2^-22
    CHECK(ctx.v[11].u32[1] == 0x40407FFFU);  // 3.0 + 32767 * 2^-22
    CHECK(ctx.v[11].u32[2] == 0x00000000U);  // 0.0f
    CHECK(ctx.v[11].u32[3] == 0x3F800000U);  // 1.0f
    CHECK(ctx.v[21].u32[0] == 0U);
    CHECK(ctx.v[21].u32[1] == 0U);
    CHECK(ctx.v[21].u32[2] == 0U);
    CHECK(ctx.v[21].u32[3] == 0x80007FFFU);

    // Check NORMPACKED32 (type 2): signed 10b X/Y/Z (3.0f-bias) + unsigned 2b W (1.0f-bias!)
    CHECK(ctx.v[12].u32[0] == 0x403FFE00U);  // 3.0 - 512 * 2^-22
    CHECK(ctx.v[12].u32[1] == 0x403FFFFFU);  // 3.0 -   1 * 2^-22
    CHECK(ctx.v[12].u32[2] == 0x404001FFU);  // 3.0 + 511 * 2^-22
    CHECK(ctx.v[12].u32[3] == 0x3F800003U);  // 1.0 +   3 * 2^-23
    CHECK(ctx.v[22].u32[0] == 0U);
    CHECK(ctx.v[22].u32[1] == 0U);
    CHECK(ctx.v[22].u32[2] == 0U);
    CHECK(ctx.v[22].u32[3] == ctx.v[3].u32[3]);

    // Check FLOAT16_2 (type 3): exact float32 + Z=0.0f, W=1.0f + round-trip -> word 3
    CHECK(ctx.v[13].f32[0] == 1.5F);
    CHECK(ctx.v[13].f32[1] == -65504.0F);
    CHECK(ctx.v[13].f32[2] == 0.0F);
    CHECK(ctx.v[13].f32[3] == 1.0F);
    CHECK(ctx.v[23].u32[0] == 0U);
    CHECK(ctx.v[23].u32[1] == 0U);
    CHECK(ctx.v[23].u32[2] == 0U);
    CHECK(ctx.v[23].u32[3] == ctx.v[4].u32[3]);

    // Check NORMSHORT4 (type 4): exact 3.0f-bias bits + round-trip -> words 2..3
    CHECK(ctx.v[14].u32[0] == 0x403F8000U);
    CHECK(ctx.v[14].u32[1] == 0x403FFFFFU);
    CHECK(ctx.v[14].u32[2] == 0x40400000U);
    CHECK(ctx.v[14].u32[3] == 0x40407FFFU);
    CHECK(ctx.v[24].u32[0] == 0U);
    CHECK(ctx.v[24].u32[1] == 0U);
    CHECK(ctx.v[24].u32[2] == 0x8000FFFFU);
    CHECK(ctx.v[24].u32[3] == 0x00007FFFU);

    // Check FLOAT16_4 (type 5): exact float32 + round-trip -> words 2..3
    CHECK(ctx.v[15].f32[0] == 0.0F);
    CHECK(ctx.v[15].f32[1] == 1.0F);
    CHECK(ctx.v[15].f32[2] == -2.5F);
    CHECK(ctx.v[15].f32[3] == 65504.0F);
    CHECK(ctx.v[25].u32[0] == 0U);
    CHECK(ctx.v[25].u32[1] == 0U);
    CHECK(ctx.v[25].u32[2] == ctx.v[6].u32[2]);
    CHECK(ctx.v[25].u32[3] == ctx.v[6].u32[3]);
  }

  // 2. NaN / 0xFFFFFFFF / underflow / overflow saturation & FLOAT16 +/-65504.0 clamp!
  {
    const std::vector<std::uint32_t> code = {
        EncVpkd3d128(30U, 1U, 0U, 0U, 0U),  // D3DCOLOR: [NaN(0xFFFFFFFF), 1.0f(<3.0), 4.0f, +Inf]
        EncVpkd3d128(31U, 2U, 1U, 0U, 0U),  // NORMSHORT2: [NaN(0xFFFFFFFF), +Inf]
        EncVpkd3d128(32U, 3U, 2U, 0U, 0U),  // NORMPACKED32: [NaN, -Inf, +Inf, NaN]
        EncVpkd3d128(33U, 4U, 3U, 0U, 0U),  // FLOAT16_2: [+70000.0f, -70000.0f] -> 0x7BFF / 0xFBFF
        EncVpkd3d128(34U, 5U, 5U, 0U, 0U),  // FLOAT16_4: [+Inf, -Inf, 65520.0f, NaN]
        k_blr,
    };

    PPCContext ctx{};
    ctx.v[1].u32[0] = 0xFFFFFFFFU;                             // negative qNaN -> 0
    ctx.v[1].f32[1] = 1.0F;                                    // < 3.0f -> 0 (NOT 255!)
    ctx.v[1].f32[2] = 4.0F;                                    // > max -> 255
    ctx.v[1].f32[3] = std::numeric_limits<float>::infinity();  // +Inf -> 255

    ctx.v[2].u32[0] = 0xFFFFFFFFU;                             // NaN -> -32768 (0x8000)
    ctx.v[2].f32[1] = std::numeric_limits<float>::infinity();  // +Inf -> +32767 (0x7FFF)

    ctx.v[3].u32[0] = 0x7FC00000U;                              // qNaN -> -512 (0x200)
    ctx.v[3].f32[1] = -std::numeric_limits<float>::infinity();  // -Inf -> -512 (0x200)
    ctx.v[3].f32[2] = std::numeric_limits<float>::infinity();   // +Inf -> +511 (0x1FF)
    ctx.v[3].u32[3] = 0xFFFFFFFFU;                              // NaN -> 0 (unsigned 2-bit W)

    ctx.v[4].f32[0] = 70000.0F;
    ctx.v[4].f32[1] = -70000.0F;

    ctx.v[5].f32[0] = std::numeric_limits<float>::infinity();
    ctx.v[5].f32[1] = -std::numeric_limits<float>::infinity();
    ctx.v[5].f32[2] = 65520.0F;     // would round to +Inf without clamp; MUST clamp to 0x7BFF!
    ctx.v[5].u32[3] = 0x7FC00000U;  // NaN -> 0x0000

    fx.RunPpc(code, ctx);

    // D3DCOLOR in word 3: A=0xFF, R=0x00, G=0x00, B=0xFF -> 0xFF0000FF
    CHECK(ctx.v[30].u32[3] == 0xFF0000FFU);
    // NORMSHORT2 in word 3 (BE halves): hi16=s0=0x8000, lo16=s1=0x7FFF
    CHECK(ctx.v[31].u32[3] == 0x80007FFFU);
    // NORMPACKED32 in word 3: x=0x200, y=0x200, z=0x1FF, w=0
    CHECK(ctx.v[32].u32[3] == ((0U << 30U) | (0x1FFU << 20U) | (0x200U << 10U) | 0x200U));
    // FLOAT16_2 in word 3 (BE halves): hi16=+65504 (0x7BFF), lo16=-65504 (0xFBFF)
    CHECK(ctx.v[33].u32[3] == ((0x7BFFU << 16U) | 0xFBFFU));
    // FLOAT16_4 in words 2..3 (BE halves): [+65504, -65504], [+65504, 0]
    CHECK(ctx.v[34].u32[2] == ((0x7BFFU << 16U) | 0xFBFFU));
    CHECK(ctx.v[34].u32[3] == ((0x7BFFU << 16U) | 0x0000U));
  }

  // 3. Exhaustive d3d_pack (0/1 clear vs 2/3 merge) x d3d_rot (0..3) sweep for 32-bit & 64-bit!
  for (std::uint32_t pack = 0U; pack < 4U; ++pack) {
    for (std::uint32_t rot = 0U; rot < 4U; ++rot) {
      const std::vector<std::uint32_t> code = {
          EncVpkd3d128(40U, 1U, 0U, pack, rot),  // 32-bit D3DCOLOR (unrotated -> word 3)
          EncVpkd3d128(41U, 2U, 4U, pack, rot),  // 64-bit NORMSHORT4 (unrotated -> words 2..3)
          k_blr,
      };
      PPCContext ctx{};
      ctx.v[1].u32[0] = 0x40400011U;
      ctx.v[1].u32[1] = 0x40400022U;
      ctx.v[1].u32[2] = 0x40400033U;
      ctx.v[1].u32[3] = 0x40400044U;

      ctx.v[2].u32[0] = 0x403FFFF0U;  // -16 (0xFFF0)
      ctx.v[2].u32[1] = 0x40400020U;  // +32 (0x0020)
      ctx.v[2].u32[2] = 0x403FFF00U;  // -256 (0xFF00)
      ctx.v[2].u32[3] = 0x40400100U;  // +256 (0x0100)

      const std::array<std::uint32_t, 4> sentinel{0xAAAA0001U, 0xBBBB0002U, 0xCCCC0003U,
                                                  0xDDDD0004U};
      for (std::size_t w = 0U; w < 4U; ++w) {
        ctx.v[40].u32[w] = sentinel[w];
        ctx.v[41].u32[w] = sentinel[w];
      }

      fx.RunPpc(code, ctx);

      const bool is_merge = (pack & 2U) != 0U;
      const std::uint32_t slot32 = (3U - rot) & 3U;
      const std::uint32_t slot64_0 = (2U - rot) & 3U;
      const std::uint32_t slot64_1 = (3U - rot) & 3U;

      for (std::uint32_t w = 0U; w < 4U; ++w) {
        const std::uint32_t exp32 = (w == slot32) ? 0x44112233U : (is_merge ? sentinel[w] : 0U);
        CHECK(ctx.v[40].u32[w] == exp32);

        std::uint32_t exp64 = is_merge ? sentinel[w] : 0U;
        if (w == slot64_0) {
          exp64 = 0xFFF00020U;  // BE halves: hi16=-16 (0xFFF0), lo16=+32 (0x0020)
        } else if (w == slot64_1) {
          exp64 = 0xFF000100U;  // BE halves: hi16=-256 (0xFF00), lo16=+256 (0x0100)
        }
        CHECK(ctx.v[41].u32[w] == exp64);
      }
    }
  }

  // 4. Live retail XEX regression sequences:
  //    (a) Forza 4 D3DDevice::Clear: vupkd3d128 D3DCOLOR + (v - 1.0f) * (2^23 / 255.0f)
  //    (b) Forza 4 XMMatrixIdentity: vupkd3d128 NORMSHORT2(0) -> (3,3,0,1) + vpermwi128 0xEA..0xAB
  //    (c) XNAMath FLOAT16_2(0) -> (0,0,0,1)
  {
    const std::vector<std::uint32_t> retail_code = {
        // (a) D3DDevice::Clear unpack of 0xFF000000 (opaque black) & 0x80FF8040 in v1.w3 / v2.w3
        EncVx128P6Unary(10U, 0U << 2U, 1U, 31U),  // vupkd3d128 v10, v1, 0 (D3DCOLOR)
        EncVx128P6Unary(11U, 0U << 2U, 2U, 31U),  // vupkd3d128 v11, v2, 0 (D3DCOLOR)
        // (b) XMMatrixIdentity from v0 = {0,0,0,0}
        EncVx128P6Unary(12U, 1U << 2U, 0U, 31U),  // vupkd3d128 v12, v0, 1 (NORMSHORT2) -> (3,3,0,1)
        EncVpermwi128(13U, 12U, 0xEAU),           // (3,2,2,2) -> (1,0,0,0)
        EncVpermwi128(14U, 12U, 0xBAU),           // (2,3,2,2) -> (0,1,0,0)
        EncVpermwi128(15U, 12U, 0xAEU),           // (2,2,3,2) -> (0,0,1,0)
        EncVpermwi128(16U, 12U, 0xABU),           // (2,2,2,3) -> (0,0,0,1)
        // (c) FLOAT16_2 on zero -> (0,0,0,1)
        EncVx128P6Unary(17U, 3U << 2U, 0U, 31U),  // vupkd3d128 v17, v0, 3 (FLOAT16_2)
        k_blr,
    };

    PPCContext ctx{};
    ctx.v[1].u32[3] = 0xFF000000U;  // opaque black clear color
    ctx.v[2].u32[3] = 0x80FF8040U;  // A=128, R=255, G=128, B=64
    fx.RunPpc(retail_code, ctx);

    const auto k_d3d_clear_scale = std::bit_cast<float>(0x47008081U);  // 2^23 / 255.0f
    // Opaque black clear -> EXACT (0.0, 0.0, 0.0, 1.0), NOT (65793.01, 65793.01, 65793.01,
    // 65793.01)!
    CHECK((ctx.v[10].f32[0] - 1.0F) * k_d3d_clear_scale == 0.0F);
    CHECK((ctx.v[10].f32[1] - 1.0F) * k_d3d_clear_scale == 0.0F);
    CHECK((ctx.v[10].f32[2] - 1.0F) * k_d3d_clear_scale == 0.0F);
    CHECK((ctx.v[10].f32[3] - 1.0F) * k_d3d_clear_scale == Catch::Approx(1.0F).margin(1e-5F));
    CHECK((ctx.v[11].f32[0] - 1.0F) * k_d3d_clear_scale == Catch::Approx(1.0F).margin(1e-5F));
    CHECK((ctx.v[11].f32[1] - 1.0F) * k_d3d_clear_scale ==
          Catch::Approx(128.0F / 255.0F).margin(1e-5F));
    CHECK((ctx.v[11].f32[2] - 1.0F) * k_d3d_clear_scale ==
          Catch::Approx(64.0F / 255.0F).margin(1e-5F));
    CHECK((ctx.v[11].f32[3] - 1.0F) * k_d3d_clear_scale ==
          Catch::Approx(128.0F / 255.0F).margin(1e-5F));

    // Exact 4x4 Identity Matrix!
    for (std::size_t row = 0U; row < 4U; ++row) {
      for (std::size_t col = 0U; col < 4U; ++col) {
        CHECK(ctx.v[13U + row].f32[col] == (row == col ? 1.0F : 0.0F));
      }
    }
    // FLOAT16_2(0) -> (0, 0, 0, 1)
    CHECK(ctx.v[17].f32[0] == 0.0F);
    CHECK(ctx.v[17].f32[1] == 0.0F);
    CHECK(ctx.v[17].f32[2] == 0.0F);
    CHECK(ctx.v[17].f32[3] == 1.0F);
  }

  CHECK(fx.backend.code_cache().AuditAllCommittedCode().IsClean());
}

TEST_CASE("BUG-03: dynamic LR blr/bclr dispatches computed jumps, unwinders, and real __restgprlr",
          "[ppc][a64][bug03]") {
  PpcE2eHarness fx;

  constexpr std::uint32_t stack_base = 0x10040000U;
  REQUIRE(fx.mem.AllocateAt(0x10030000U, 0x00010000U, PageAccess::kReadWrite));

  // 1. Leaf function with NO `mtlr` must emit zero-overhead `kReturn` (no `kCallIndirect`).
  {
    const std::array<std::uint32_t, 2> leaf = {EncD(14U, 3U, 3U, 1), k_blr};
    HIRBuilder b;
    PpcFrontendOptions opts{};
    opts.optimize = true;
    opts.validate_hir = true;
    REQUIRE(PpcFrontend::TranslateInstructionSlice(leaf, 0x820E0000U, b, opts).ok);
    bool saw_call_indirect = false;
    bool saw_return = false;
    for (const HIRBlock* blk = b.Module().EntryBlock(); blk != nullptr; blk = blk->next) {
      for (const HIRInstr* ins = blk->instr_head; ins != nullptr; ins = ins->next) {
        if (ins->opcode == Opcode::kCallIndirect) {
          saw_call_indirect = true;
        }
        if (ins->opcode == Opcode::kReturn) {
          saw_return = true;
        }
      }
    }
    CHECK(saw_return);
    CHECK_FALSE(saw_call_indirect);
  }

  // 2. Computed jump thunk: `mtlr r4; blr` must tail-dispatch to target in r4!
  constexpr std::uint32_t target_pc = 0x820E1000U;
  const std::vector<std::uint32_t> target_fn = {
      EncD(14U, 3U, 3U, 55),  // addi r3, r3, 55
      k_blr,
  };
  REQUIRE(fx.CompilePpc(target_fn, target_pc) == target_pc);

  constexpr std::uint32_t thunk_pc = 0x820E1100U;
  const std::vector<std::uint32_t> thunk_fn = {
      EncX(31U, 4U, 8U, 0U, 467U),  // mtlr r4
      k_blr,                        // dynamic blr -> tail-jumps to target_pc!
  };
  REQUIRE(fx.CompilePpc(thunk_fn, thunk_pc) == thunk_pc);

  {
    PPCContext ctx{};
    ctx.r[3] = 100ULL;
    ctx.r[4] = target_pc;
    REQUIRE(fx.backend.Execute(&ctx, thunk_pc));
    CHECK(ctx.r[3] == 155ULL);
  }

  // 3. Conditional `beqlr` with dynamic `mtlr`: taken jumps to target_pc, not-taken falls through!
  constexpr std::uint32_t cond_thunk_pc = 0x820E1200U;
  const std::vector<std::uint32_t> cond_thunk_fn = {
      EncD(11U, 0U, 5U, 0),         // cmpwi cr0, r5, 0
      EncX(31U, 4U, 8U, 0U, 467U),  // mtlr r4
      0x4D820020U,                  // beqlr (bclr 12, 2) -> if r5 == 0, jump to target_pc!
      EncD(14U, 3U, 3U, 7),         // fallthrough: addi r3, r3, 7
      EncX(31U, 6U, 8U, 0U, 467U),  // mtlr r6 (restore caller LR)
      k_blr,
  };
  REQUIRE(fx.CompilePpc(cond_thunk_fn, cond_thunk_pc) == cond_thunk_pc);

  {
    PPCContext ctx{};
    ctx.r[3] = 10ULL;
    ctx.r[4] = target_pc;
    ctx.r[5] = 0ULL;  // eq -> beqlr taken -> target_pc (+55)
    ctx.r[6] = 0ULL;
    REQUIRE(fx.backend.Execute(&ctx, cond_thunk_pc));
    CHECK(ctx.r[3] == 65ULL);
  }
  {
    PPCContext ctx{};
    ctx.r[3] = 10ULL;
    ctx.r[4] = target_pc;
    ctx.r[5] = 1ULL;  // ne -> beqlr not taken -> fallthrough (+7)
    ctx.r[6] = 0ULL;  // restores entry LR (0) -> host RET!
    REQUIRE(fx.backend.Execute(&ctx, cond_thunk_pc));
    CHECK(ctx.r[3] == 17ULL);
  }

  // 4. Full Xbox 360 call chain: main -> bl func -> (save LR + bl helper + b __restgprlr_30)!
  //    Proves __restgprlr_30 sees func's caller return LR (main+8), returns via host RET, and
  //    executes main's post-call code EXACTLY ONCE (zero double execution!).
  constexpr std::uint32_t helper_pc = 0x820E2000U;
  const std::vector<std::uint32_t> helper_fn = {
      EncD(14U, 3U, 3U, 10),  // addi r3, r3, 10
      k_blr,
  };
  REQUIRE(fx.CompilePpc(helper_fn, helper_pc) == helper_pc);

  constexpr std::uint32_t restgprlr_pc = 0x820E2100U;
  const std::vector<std::uint32_t> restgprlr_fn = {
      EncDs(58U, 30U, 1U, -24, 0U),  // ld r30, -24(r1)
      EncDs(58U, 31U, 1U, -16, 0U),  // ld r31, -16(r1)
      EncD(32U, 12U, 1U, -8),        // lwz r12, -8(r1)
      EncX(31U, 12U, 8U, 0U, 467U),  // mtlr r12
      k_blr,
  };
  REQUIRE(fx.CompilePpc(restgprlr_fn, restgprlr_pc) == restgprlr_pc);

  constexpr std::uint32_t mid_pc = 0x820E2200U;
  const std::vector<std::uint32_t> mid_fn = {
      EncX(31U, 12U, 8U, 0U, 339U),  // 0x00: mflr r12
      EncD(36U, 12U, 1U, -8),        // 0x04: stw r12, -8(r1)
      EncDs(62U, 30U, 1U, -24, 0U),  // 0x08: std r30, -24(r1)
      EncDs(62U, 31U, 1U, -16, 0U),  // 0x0C: std r31, -16(r1)
      EncD(37U, 1U, 1U, -128),       // 0x10: stwu r1, -128(r1)
      EncD(14U, 30U, 0U, 0x77),      // 0x14: li r30, 0x77
      EncB(static_cast<std::int32_t>(helper_pc - (mid_pc + 0x18U)), false,
           true),              // 0x18: bl helper
      EncD(14U, 1U, 1U, 128),  // 0x1C: addi r1, r1, 128
      EncB(static_cast<std::int32_t>(restgprlr_pc - (mid_pc + 0x20U)), false,
           false),  // 0x20: b __restgprlr
  };
  REQUIRE(fx.CompilePpc(mid_fn, mid_pc) == mid_pc);

  constexpr std::uint32_t main_pc = 0x820E2300U;
  const std::vector<std::uint32_t> main_fn = {
      EncX(31U, 20U, 8U, 0U, 339U),                                              // 0x00: mflr r20
      EncB(static_cast<std::int32_t>(mid_pc - (main_pc + 0x04U)), false, true),  // 0x04: bl mid_fn
      EncD(14U, 3U, 3U, 1),          // 0x08: addi r3, r3, 1 (MUST run ONCE!)
      EncD(14U, 8U, 8U, 1),          // 0x0C: addi r8, r8, 1 (post-call counter!)
      EncX(31U, 20U, 8U, 0U, 467U),  // 0x10: mtlr r20
      k_blr,                         // 0x14: blr
  };
  REQUIRE(fx.CompilePpc(main_fn, main_pc) == main_pc);

  {
    PPCContext ctx{};
    ctx.r[1] = stack_base - 0x80U;
    ctx.r[3] = 5ULL;
    ctx.r[8] = 0ULL;
    ctx.r[30] = 0x1122334455667788ULL;
    ctx.r[31] = 0xAABBCCDDEEFF0011ULL;
    REQUIRE(fx.backend.Execute(&ctx, main_pc));
    CHECK(ctx.r[3] == 16ULL);  // 5 + 10 (helper) + 1 (main post-call ONCE!)
    CHECK(ctx.r[8] == 1ULL);   // Proves main post-call ran exactly once!
    CHECK(ctx.r[1] == stack_base - 0x80U);
    CHECK(ctx.r[30] == 0x1122334455667788ULL);
    CHECK(ctx.r[31] == 0xAABBCCDDEEFF0011ULL);
  }

  // 5. C++ unwinder / longjmp-style dynamic LR transfer from nested frame directly to handler_pc!
  constexpr std::uint32_t unwind_handler_pc = 0x820E3000U;
  const std::vector<std::uint32_t> unwind_handler_fn = {
      EncD(14U, 9U, 0U, 0x1234),  // li r9, 0x1234
      k_blr,
  };
  REQUIRE(fx.CompilePpc(unwind_handler_fn, unwind_handler_pc) == unwind_handler_pc);

  constexpr std::uint32_t unwinder_pc = 0x820E3100U;
  const std::vector<std::uint32_t> unwinder_fn = {
      EncX(31U, 4U, 8U, 0U, 467U),  // mtlr r4 (unwind_handler_pc)
      k_blr,
  };
  REQUIRE(fx.CompilePpc(unwinder_fn, unwinder_pc) == unwinder_pc);

  constexpr std::uint32_t outer_pc = 0x820E3200U;
  const std::vector<std::uint32_t> outer_fn = {
      EncX(31U, 21U, 8U, 0U, 339U),  // mflr r21
      EncB(static_cast<std::int32_t>(unwinder_pc - (outer_pc + 0x04U)), false,
           true),                    // bl unwinder
      EncD(14U, 10U, 0U, 0x0042),    // li r10, 0x42
      EncX(31U, 21U, 8U, 0U, 467U),  // mtlr r21
      k_blr,
  };
  REQUIRE(fx.CompilePpc(outer_fn, outer_pc) == outer_pc);

  {
    PPCContext ctx{};
    ctx.r[4] = unwind_handler_pc;
    ctx.r[9] = 0ULL;
    ctx.r[10] = 0ULL;
    REQUIRE(fx.backend.Execute(&ctx, outer_pc));
    CHECK(ctx.r[9] == 0x1234ULL);  // Unwind handler ran via dynamic LR tail dispatch!
    // S6-CPU-02: `unwinder` overwrote LR with `unwind_handler_pc` and unwound `outer_pc` cleanly
    // (popping `outer_pc`'s Darwin frame back to HostToGuestThunk without returning to
    // `outer_pc + 8`), so `li r10, 0x42` is skipped just as on real PowerPC hardware.
    CHECK(ctx.r[10] == 0ULL);
  }

  CHECK(fx.backend.code_cache().AuditAllCommittedCode().IsClean());
}

TEST_CASE("[P1-PPC-04] vcmpbfp[.] and vcmpbfp128[.] IEEE-754 NaN lanes report 0xC0000000 and CR6=0",
          "[cpu][ppc][a64][vmx128][sprint13]") {
  PpcE2eHarness fx;

  const std::uint32_t vcmpbfp_pc =
      fx.CompilePpc(std::array<std::uint32_t, 2>{EncVx(3U, 1U, 2U, 966U), k_blr});
  const std::uint32_t vcmpbfp_rc_pc =
      fx.CompilePpc(std::array<std::uint32_t, 2>{EncVx(3U, 1U, 2U, 966U | 1024U), k_blr});
  const std::uint32_t vcmpbfp128_pc =
      fx.CompilePpc(std::array<std::uint32_t, 2>{EncVx128P6(67U, 65U, 66U, 6U), k_blr});
  const std::uint32_t vcmpbfp128_rc_pc =
      fx.CompilePpc(std::array<std::uint32_t, 2>{EncVx128P6(67U, 65U, 66U, 7U), k_blr});

  for (const auto& tc : xello::cpu::oracle::k_vcmpbfp_equivalence_vectors) {
    INFO("vcmpbfp equivalence case: " << tc.label);
    const auto ref = xello::cpu::oracle::RefVcmpbfp(tc.va_bits, tc.vb_bits);
    const std::uint8_t expected_cr6 = ref.cr6;

    // 1. AltiVec vcmpbfp (Rc=0) and vcmpbfp. (Rc=1)
    for (const bool rc : {false, true}) {
      PPCContext ctx{};
      ctx.cr_fields[6] = 0xFU;
      for (std::size_t i = 0U; i < 4U; ++i) {
        ctx.v[1].u32[i] = tc.va_bits[i];
        ctx.v[2].u32[i] = tc.vb_bits[i];
      }
      REQUIRE(fx.backend.Execute(&ctx, rc ? vcmpbfp_rc_pc : vcmpbfp_pc));
      for (std::size_t i = 0U; i < 4U; ++i) {
        CHECK(ctx.v[3].u32[i] == ref.vd[i]);
      }
      if (rc) {
        CHECK(ctx.cr_fields[6] == expected_cr6);
      } else {
        CHECK(ctx.cr_fields[6] == 0xFU);  // Rc=0 must leave CR6 untouched
      }
    }

    // 2. VMX128 vcmpbfp128 (Rc=0) and vcmpbfp128. (Rc=1) on high registers v65..v67
    for (const bool rc : {false, true}) {
      PPCContext ctx{};
      ctx.cr_fields[6] = 0xFU;
      for (std::size_t i = 0U; i < 4U; ++i) {
        ctx.v[65].u32[i] = tc.va_bits[i];
        ctx.v[66].u32[i] = tc.vb_bits[i];
      }
      REQUIRE(fx.backend.Execute(&ctx, rc ? vcmpbfp128_rc_pc : vcmpbfp128_pc));
      for (std::size_t i = 0U; i < 4U; ++i) {
        CHECK(ctx.v[67].u32[i] == ref.vd[i]);
      }
      if (rc) {
        CHECK(ctx.cr_fields[6] == expected_cr6);
      } else {
        CHECK(ctx.cr_fields[6] == 0xFU);
      }
    }
  }
}

TEST_CASE("[P0-PPC-03] VMX128 lvrx*/stvrx*/stvlx* page-boundary guard and zero-RMW 6-thread safety",
          "[cpu][ppc][a64][vmx128][sprint13]") {
  A64BackendConfig cfg{};
  cfg.install_exception_handler = true;
  PpcE2eHarness fx(cfg);

  // Allocate a single 16 KiB host page at 0x40080000..0x40083FFF; the immediately following host
  // page 0x40084000..0x40087FFF is UNALLOCATED (VM_PROT_NONE)!
  constexpr std::uint32_t k_page_base = 0x40080000U;
  constexpr std::uint32_t k_page_end = 0x40084000U;  // Unallocated PROT_NONE boundary!
  REQUIRE(fx.mem.AllocateAt(k_page_base, 0x4000U, PageAccess::kReadWrite));

  // 1. All 16 opcodes right at the page boundary (ea == k_page_end, where (ea & 0xF) == 0):
  //    - lvrx / lvrxl / lvrx128 / lvrxl128 MUST return {0,0,0,0} with ZERO load (no fault!)
  //    - stvrx / stvrxl / stvrx128 / stvrxl128 MUST perform ZERO writes (no fault!)
  //    - Paired lvlx*(k_page_end - 16) + lvrx*(k_page_end) and stvlx*(k_page_end - 16) +
  //      stvrx*(k_page_end) MUST succeed cleanly with zero faults!
  struct PairOpcodes {
    const char* name;
    std::uint32_t lvlx_insn;
    std::uint32_t lvrx_insn;
    std::uint32_t stvlx_insn;
    std::uint32_t stvrx_insn;
    std::uint32_t vd_l;
    std::uint32_t vd_r;
    std::uint32_t vs;
  };
  const std::array<PairOpcodes, 4> k_pairs = {{
      {"AltiVec lvlx/lvrx/stvlx/stvrx", EncX(31U, 1U, 3U, 4U, 519U), EncX(31U, 2U, 3U, 5U, 551U),
       EncX(31U, 6U, 3U, 4U, 647U), EncX(31U, 6U, 3U, 5U, 679U), 1U, 2U, 6U},
      {"AltiVec lvlxl/lvrxl/stvlxl/stvrxl", EncX(31U, 1U, 3U, 4U, 775U),
       EncX(31U, 2U, 3U, 5U, 807U), EncX(31U, 6U, 3U, 4U, 903U), EncX(31U, 6U, 3U, 5U, 935U), 1U,
       2U, 6U},
      {"VMX128 lvlx128/lvrx128/stvlx128/stvrx128", EncVx128Ls(97U, 3U, 4U, 16U),
       EncVx128Ls(98U, 3U, 5U, 17U), EncVx128Ls(99U, 3U, 4U, 20U), EncVx128Ls(99U, 3U, 5U, 21U),
       97U, 98U, 99U},
      {"VMX128 lvlxl128/lvrxl128/stvlxl128/stvrxl128", EncVx128Ls(101U, 3U, 4U, 24U),
       EncVx128Ls(102U, 3U, 5U, 25U), EncVx128Ls(103U, 3U, 4U, 28U), EncVx128Ls(103U, 3U, 5U, 29U),
       101U, 102U, 103U},
  }};

  for (const auto& p : k_pairs) {
    INFO("Page-boundary pair: " << p.name);
    const std::uint32_t fn_pc = fx.CompilePpc(
        std::array<std::uint32_t, 5>{p.stvlx_insn, p.stvrx_insn, p.lvlx_insn, p.lvrx_insn, k_blr});

    PPCContext ctx{};
    ctx.r[3] = k_page_end - 16U;
    ctx.r[4] = 0ULL;   // ea_l = k_page_end - 16 (last 16B of valid page)
    ctx.r[5] = 16ULL;  // ea_r = k_page_end (FIRST BYTE OF PROT_NONE PAGE!)
    ctx.v[p.vs].u32[0] = 0x11223344U;
    ctx.v[p.vs].u32[1] = 0x55667788U;
    ctx.v[p.vs].u32[2] = 0x99AABBCCU;
    ctx.v[p.vs].u32[3] = 0xDDEEFF00U;
    // Pre-seed vd_r with non-zero sentinel to prove lvrx*(k_page_end) explicitly zeroes it!
    ctx.v[p.vd_r].u32[0] = 0xDEADBEEFU;
    ctx.v[p.vd_r].u32[1] = 0xDEADBEEFU;
    ctx.v[p.vd_r].u32[2] = 0xDEADBEEFU;
    ctx.v[p.vd_r].u32[3] = 0xDEADBEEFU;

    GuestFaultRecord fault{};
    REQUIRE(fx.backend.ExecuteGuarded(&ctx, fn_pc, &fault));
    CHECK(fault.kind == GuestFaultKind::kNone);
    // Stored bytes at k_page_end - 16 match vs in big-endian word order.
    CHECK(fx.mem.Read<std::uint32_t>(k_page_end - 16U) == 0x11223344U);
    CHECK(fx.mem.Read<std::uint32_t>(k_page_end - 12U) == 0x55667788U);
    CHECK(fx.mem.Read<std::uint32_t>(k_page_end - 8U) == 0x99AABBCCU);
    CHECK(fx.mem.Read<std::uint32_t>(k_page_end - 4U) == 0xDDEEFF00U);
    // Loaded vd_l matches vs, and vd_r == {0, 0, 0, 0}.
    for (std::size_t i = 0U; i < 4U; ++i) {
      CHECK(ctx.v[p.vd_l].u32[i] == ctx.v[p.vs].u32[i]);
      CHECK(ctx.v[p.vd_r].u32[i] == 0U);
    }
  }

  // 2. Byte-exact verification of stvlx* and stvrx* across ALL 16 alignments (0..15) for all 8
  //    store opcodes, verifying untouched prefix/suffix bytes in the 16B line are preserved!
  constexpr std::uint32_t k_line_va = k_page_base + 0x100U;
  const std::array<std::uint8_t, 16> k_src_bytes = {
      0x10U, 0x21U, 0x32U, 0x43U, 0x54U, 0x65U, 0x76U, 0x87U,
      0x98U, 0xA9U, 0xBAU, 0xCBU, 0xDCU, 0xEDU, 0xFEU, 0x0FU,
  };
  const std::array<std::uint8_t, 16> k_bg_bytes = {
      0xA0U, 0xA1U, 0xA2U, 0xA3U, 0xA4U, 0xA5U, 0xA6U, 0xA7U,
      0xA8U, 0xA9U, 0xAAU, 0xABU, 0xACU, 0xADU, 0xAEU, 0xAFU,
  };
  auto load_be_vec = [&](const std::array<std::uint8_t, 16>& bytes) {
    xello::cpu::ppc::Vec128 v{};
    for (std::size_t w = 0U; w < 4U; ++w) {
      v.u32[w] = (static_cast<std::uint32_t>(bytes[(w * 4U) + 0U]) << 24U) |
                 (static_cast<std::uint32_t>(bytes[(w * 4U) + 1U]) << 16U) |
                 (static_cast<std::uint32_t>(bytes[(w * 4U) + 2U]) << 8U) |
                 static_cast<std::uint32_t>(bytes[(w * 4U) + 3U]);
    }
    return v;
  };
  const xello::cpu::ppc::Vec128 src_vec = load_be_vec(k_src_bytes);

  for (const auto& p : k_pairs) {
    const std::uint32_t stvl_pc = fx.CompilePpc(std::array<std::uint32_t, 2>{p.stvlx_insn, k_blr});
    const std::uint32_t stvr_pc = fx.CompilePpc(std::array<std::uint32_t, 2>{p.stvrx_insn, k_blr});

    for (std::uint32_t sh = 0U; sh < 16U; ++sh) {
      // stvlx*(k_line_va + sh): writes 16 - sh bytes [k_src_bytes[0 .. 15-sh]] to [sh .. 15],
      // preserving [0 .. sh-1] untouched!
      fx.mem.CopyToGuest(k_line_va, k_bg_bytes.data(), 16U);
      PPCContext ctx_l{};
      ctx_l.r[3] = k_line_va;
      ctx_l.r[4] = sh;
      ctx_l.v[p.vs] = src_vec;
      REQUIRE(fx.backend.Execute(&ctx_l, stvl_pc));
      std::array<std::uint8_t, 16> got_l{};
      fx.mem.CopyFromGuest(got_l.data(), k_line_va, 16U);
      for (std::uint32_t i = 0U; i < 16U; ++i) {
        const std::uint8_t expected = (i < sh) ? k_bg_bytes[i] : k_src_bytes[i - sh];
        CHECK(got_l[i] == expected);
      }

      // stvrx*(k_line_va + sh): writes sh bytes [k_src_bytes[16-sh .. 15]] to [0 .. sh-1],
      // preserving [sh .. 15] untouched (and writing 0 bytes when sh == 0)!
      fx.mem.CopyToGuest(k_line_va, k_bg_bytes.data(), 16U);
      PPCContext ctx_r{};
      ctx_r.r[3] = k_line_va;
      ctx_r.r[5] = sh;
      ctx_r.v[p.vs] = src_vec;
      REQUIRE(fx.backend.Execute(&ctx_r, stvr_pc));
      std::array<std::uint8_t, 16> got_r{};
      fx.mem.CopyFromGuest(got_r.data(), k_line_va, 16U);
      for (std::uint32_t i = 0U; i < 16U; ++i) {
        const std::uint8_t expected = (i < sh) ? k_src_bytes[16U - sh + i] : k_bg_bytes[i];
        CHECK(got_r[i] == expected);
      }
    }
  }

  // 3. 6-thread concurrent stvlx*/stvrx* stress test inside the SAME 16-byte line:
  //    Under the old buggy 16B Load->VecSelect->Store RMW, concurrent threads clobbered adjacent
  //    bytes almost immediately. With exact byte-granular 8/4/2/1-byte stores, 6 threads writing
  //    disjoint slices inside the same 16B line (plus paired stvrx*/stvlx* on adjacent lines)
  //    MUST have ZERO clobbering across 6,000 iterations per thread!
  constexpr std::uint32_t k_shared_l0 = k_page_base + 0x200U;  // 6 threads share this 16B line!
  constexpr std::uint32_t k_shared_l1 = k_page_base + 0x210U;  // stvrx128 [0..6] vs stvlx [7..15]
  constexpr std::uint32_t k_shared_l2 = k_page_base + 0x220U;  // stvrxl [0..4] vs stvlxl128 [5..15]
  fx.mem.ZeroGuest(k_shared_l0, 48U);

  const std::uint32_t stvrx_pc =
      fx.CompilePpc(std::array<std::uint32_t, 2>{EncX(31U, 6U, 3U, 4U, 679U), k_blr});
  const std::uint32_t stvlx128_pc =
      fx.CompilePpc(std::array<std::uint32_t, 2>{EncVx128Ls(99U, 3U, 4U, 20U), k_blr});
  const std::uint32_t stvrx128_pc =
      fx.CompilePpc(std::array<std::uint32_t, 2>{EncVx128Ls(99U, 3U, 4U, 21U), k_blr});
  const std::uint32_t stvlx_pc =
      fx.CompilePpc(std::array<std::uint32_t, 2>{EncX(31U, 6U, 3U, 4U, 647U), k_blr});
  const std::uint32_t stvrxl_pc =
      fx.CompilePpc(std::array<std::uint32_t, 2>{EncX(31U, 6U, 3U, 4U, 935U), k_blr});
  const std::uint32_t stvlxl128_pc =
      fx.CompilePpc(std::array<std::uint32_t, 2>{EncVx128Ls(99U, 3U, 4U, 28U), k_blr});
  const std::uint32_t stb_pc =
      fx.CompilePpc(std::array<std::uint32_t, 2>{EncD(38U, 5U, 3U, 0), k_blr});
  const std::uint32_t sth_pc =
      fx.CompilePpc(std::array<std::uint32_t, 2>{EncD(44U, 5U, 3U, 0), k_blr});
  const std::uint32_t stw_pc =
      fx.CompilePpc(std::array<std::uint32_t, 2>{EncD(36U, 5U, 3U, 0), k_blr});

  constexpr std::uint32_t k_iters = 6000U;
  std::atomic<bool> go{false};
  std::atomic<std::uint32_t> clobbers{0U};

  auto fill_vec_byte = [](std::uint8_t b) {
    const std::uint32_t w = (static_cast<std::uint32_t>(b) << 24U) |
                            (static_cast<std::uint32_t>(b) << 16U) |
                            (static_cast<std::uint32_t>(b) << 8U) | static_cast<std::uint32_t>(b);
    xello::cpu::ppc::Vec128 v{};
    v.u32[0] = w;
    v.u32[1] = w;
    v.u32[2] = w;
    v.u32[3] = w;
    return v;
  };

  std::vector<std::thread> threads;
  threads.reserve(6U);

  // Thread 0: stvrx(L0 + 3) -> bytes [0..2] of L0 AND stvrx128(L1 + 7) -> bytes [0..6] of L1
  threads.emplace_back([&]() {
    PPCContext ctx{};
    while (!go.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    for (std::uint32_t i = 1U; i <= k_iters; ++i) {
      const auto tag = static_cast<std::uint8_t>((i & 0x7FU) | 0x80U);
      ctx.r[3] = k_shared_l0;
      ctx.r[4] = 3ULL;
      ctx.v[6] = fill_vec_byte(tag);
      (void)fx.backend.Execute(&ctx, stvrx_pc);

      ctx.r[3] = k_shared_l1;
      ctx.r[4] = 7ULL;
      ctx.v[99] = fill_vec_byte(tag);
      (void)fx.backend.Execute(&ctx, stvrx128_pc);
      if (fx.mem.Read<std::uint8_t>(k_shared_l0 + 0U) != tag ||
          fx.mem.Read<std::uint8_t>(k_shared_l0 + 2U) != tag ||
          fx.mem.Read<std::uint8_t>(k_shared_l1 + 0U) != tag ||
          fx.mem.Read<std::uint8_t>(k_shared_l1 + 6U) != tag) {
        clobbers.fetch_add(1U, std::memory_order_relaxed);
      }
    }
  });

  // Thread 1: stb at L0 + 3 AND stvlx(L1 + 7) -> bytes [7..15] of L1
  threads.emplace_back([&]() {
    PPCContext ctx{};
    while (!go.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    for (std::uint32_t i = 1U; i <= k_iters; ++i) {
      const auto tag = static_cast<std::uint8_t>((i & 0x7FU) | 0x01U);
      ctx.r[3] = k_shared_l0 + 3U;
      ctx.r[5] = tag;
      (void)fx.backend.Execute(&ctx, stb_pc);

      ctx.r[3] = k_shared_l1;
      ctx.r[4] = 7ULL;
      ctx.v[6] = fill_vec_byte(tag);
      (void)fx.backend.Execute(&ctx, stvlx_pc);
      if (fx.mem.Read<std::uint8_t>(k_shared_l0 + 3U) != tag ||
          fx.mem.Read<std::uint8_t>(k_shared_l1 + 7U) != tag ||
          fx.mem.Read<std::uint8_t>(k_shared_l1 + 15U) != tag) {
        clobbers.fetch_add(1U, std::memory_order_relaxed);
      }
    }
  });

  // Thread 2: stw at L0 + 4..7
  threads.emplace_back([&]() {
    PPCContext ctx{};
    while (!go.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    for (std::uint32_t i = 1U; i <= k_iters; ++i) {
      const std::uint32_t val = 0x20000000U | i;
      ctx.r[3] = k_shared_l0 + 4U;
      ctx.r[5] = val;
      (void)fx.backend.Execute(&ctx, stw_pc);
      if (fx.mem.Read<std::uint32_t>(k_shared_l0 + 4U) != val) {
        clobbers.fetch_add(1U, std::memory_order_relaxed);
      }
    }
  });

  // Thread 3: sth at L0 + 8..9 AND stvrxl(L2 + 5) -> bytes [0..4] of L2
  threads.emplace_back([&]() {
    PPCContext ctx{};
    while (!go.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    for (std::uint32_t i = 1U; i <= k_iters; ++i) {
      const auto hval = static_cast<std::uint16_t>(0x3000U | (i & 0x0FFFU));
      const auto tag = static_cast<std::uint8_t>((i & 0x7FU) | 0x80U);
      ctx.r[3] = k_shared_l0 + 8U;
      ctx.r[5] = hval;
      (void)fx.backend.Execute(&ctx, sth_pc);

      ctx.r[3] = k_shared_l2;
      ctx.r[4] = 5ULL;
      ctx.v[6] = fill_vec_byte(tag);
      (void)fx.backend.Execute(&ctx, stvrxl_pc);
      if (fx.mem.Read<std::uint16_t>(k_shared_l0 + 8U) != hval ||
          fx.mem.Read<std::uint8_t>(k_shared_l2 + 0U) != tag ||
          fx.mem.Read<std::uint8_t>(k_shared_l2 + 4U) != tag) {
        clobbers.fetch_add(1U, std::memory_order_relaxed);
      }
    }
  });

  // Thread 4: sth at L0 + 10..11 AND stvlxl128(L2 + 5) -> bytes [5..15] of L2
  threads.emplace_back([&]() {
    PPCContext ctx{};
    while (!go.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    for (std::uint32_t i = 1U; i <= k_iters; ++i) {
      const auto hval = static_cast<std::uint16_t>(0x4000U | (i & 0x0FFFU));
      const auto tag = static_cast<std::uint8_t>((i & 0x7FU) | 0x01U);
      ctx.r[3] = k_shared_l0 + 10U;
      ctx.r[5] = hval;
      (void)fx.backend.Execute(&ctx, sth_pc);

      ctx.r[3] = k_shared_l2;
      ctx.r[4] = 5ULL;
      ctx.v[99] = fill_vec_byte(tag);
      (void)fx.backend.Execute(&ctx, stvlxl128_pc);
      if (fx.mem.Read<std::uint16_t>(k_shared_l0 + 10U) != hval ||
          fx.mem.Read<std::uint8_t>(k_shared_l2 + 5U) != tag ||
          fx.mem.Read<std::uint8_t>(k_shared_l2 + 15U) != tag) {
        clobbers.fetch_add(1U, std::memory_order_relaxed);
      }
    }
  });

  // Thread 5: stvlx128(L0 + 12) -> bytes [12..15] of L0
  threads.emplace_back([&]() {
    PPCContext ctx{};
    while (!go.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    for (std::uint32_t i = 1U; i <= k_iters; ++i) {
      const auto tag = static_cast<std::uint8_t>((i & 0x7FU) | 0x80U);
      ctx.r[3] = k_shared_l0;
      ctx.r[4] = 12ULL;
      ctx.v[99] = fill_vec_byte(tag);
      (void)fx.backend.Execute(&ctx, stvlx128_pc);
      if (fx.mem.Read<std::uint8_t>(k_shared_l0 + 12U) != tag ||
          fx.mem.Read<std::uint8_t>(k_shared_l0 + 15U) != tag) {
        clobbers.fetch_add(1U, std::memory_order_relaxed);
      }
    }
  });

  go.store(true, std::memory_order_release);
  for (auto& t : threads) {
    t.join();
  }

  CHECK(clobbers.load(std::memory_order_relaxed) == 0U);
}
