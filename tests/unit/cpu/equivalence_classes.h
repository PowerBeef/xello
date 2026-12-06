// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string_view>

namespace xello::cpu::oracle {

// ============================================================================
// 1. Canonical IEEE-754 Binary64 & Binary32 Equivalence Classes (18 Classes)
// ============================================================================

struct IeeeF64ClassEntry {
  std::string_view label;
  std::uint64_t bits = 0ULL;

  [[nodiscard]] constexpr double Value() const noexcept { return std::bit_cast<double>(bits); }
};

struct IeeeF32ClassEntry {
  std::string_view label;
  std::uint32_t bits = 0U;

  [[nodiscard]] constexpr float Value() const noexcept { return std::bit_cast<float>(bits); }
};

inline constexpr std::uint64_t k_f64_pos_zero_bits = 0x0000000000000000ULL;
inline constexpr std::uint64_t k_f64_neg_zero_bits = 0x8000000000000000ULL;
inline constexpr std::uint64_t k_f64_pos_min_subnorm_bits = 0x0000000000000001ULL;
inline constexpr std::uint64_t k_f64_neg_min_subnorm_bits = 0x8000000000000001ULL;
inline constexpr std::uint64_t k_f64_pos_max_subnorm_bits = 0x000FFFFFFFFFFFFFULL;
inline constexpr std::uint64_t k_f64_neg_max_subnorm_bits = 0x800FFFFFFFFFFFFFULL;
inline constexpr std::uint64_t k_f64_pos_half_bits = 0x3FE0000000000000ULL;
inline constexpr std::uint64_t k_f64_neg_half_bits = 0xBFE0000000000000ULL;
inline constexpr std::uint64_t k_f64_pos_one_bits = 0x3FF0000000000000ULL;
inline constexpr std::uint64_t k_f64_neg_one_bits = 0xBFF0000000000000ULL;
inline constexpr std::uint64_t k_f64_pos_max_finite_bits = 0x7FEFFFFFFFFFFFFFULL;
inline constexpr std::uint64_t k_f64_neg_max_finite_bits = 0xFFEFFFFFFFFFFFFFULL;
inline constexpr std::uint64_t k_f64_pos_inf_bits = 0x7FF0000000000000ULL;
inline constexpr std::uint64_t k_f64_neg_inf_bits = 0xFFF0000000000000ULL;
inline constexpr std::uint64_t k_f64_pos_qnan_bits = 0x7FF8000000000001ULL;
inline constexpr std::uint64_t k_f64_neg_qnan_bits = 0xFFF8000000000001ULL;
inline constexpr std::uint64_t k_f64_pos_snan_bits = 0x7FF0000000000001ULL;
inline constexpr std::uint64_t k_f64_neg_snan_bits = 0xFFF0000000000001ULL;

inline constexpr std::array<IeeeF64ClassEntry, 18> k_ieee_f64_classes = {{
    {.label = "+0.0", .bits = k_f64_pos_zero_bits},
    {.label = "-0.0", .bits = k_f64_neg_zero_bits},
    {.label = "+min_subnorm", .bits = k_f64_pos_min_subnorm_bits},
    {.label = "-min_subnorm", .bits = k_f64_neg_min_subnorm_bits},
    {.label = "+max_subnorm", .bits = k_f64_pos_max_subnorm_bits},
    {.label = "-max_subnorm", .bits = k_f64_neg_max_subnorm_bits},
    {.label = "+0.5", .bits = k_f64_pos_half_bits},
    {.label = "-0.5", .bits = k_f64_neg_half_bits},
    {.label = "+1.0", .bits = k_f64_pos_one_bits},
    {.label = "-1.0", .bits = k_f64_neg_one_bits},
    {.label = "+max_finite", .bits = k_f64_pos_max_finite_bits},
    {.label = "-max_finite", .bits = k_f64_neg_max_finite_bits},
    {.label = "+Inf", .bits = k_f64_pos_inf_bits},
    {.label = "-Inf", .bits = k_f64_neg_inf_bits},
    {.label = "+qNaN", .bits = k_f64_pos_qnan_bits},
    {.label = "-qNaN", .bits = k_f64_neg_qnan_bits},
    {.label = "+sNaN", .bits = k_f64_pos_snan_bits},
    {.label = "-sNaN", .bits = k_f64_neg_snan_bits},
}};

inline constexpr std::uint32_t k_f32_pos_zero_bits = 0x00000000U;
inline constexpr std::uint32_t k_f32_neg_zero_bits = 0x80000000U;
inline constexpr std::uint32_t k_f32_pos_min_subnorm_bits = 0x00000001U;
inline constexpr std::uint32_t k_f32_neg_min_subnorm_bits = 0x80000001U;
inline constexpr std::uint32_t k_f32_pos_max_subnorm_bits = 0x007FFFFFU;
inline constexpr std::uint32_t k_f32_neg_max_subnorm_bits = 0x807FFFFFU;
inline constexpr std::uint32_t k_f32_pos_half_bits = 0x3F000000U;
inline constexpr std::uint32_t k_f32_neg_half_bits = 0xBF000000U;
inline constexpr std::uint32_t k_f32_pos_one_bits = 0x3F800000U;
inline constexpr std::uint32_t k_f32_neg_one_bits = 0xBF800000U;
inline constexpr std::uint32_t k_f32_pos_max_finite_bits = 0x7F7FFFFFU;
inline constexpr std::uint32_t k_f32_neg_max_finite_bits = 0xFF7FFFFFU;
inline constexpr std::uint32_t k_f32_pos_inf_bits = 0x7F800000U;
inline constexpr std::uint32_t k_f32_neg_inf_bits = 0xFF800000U;
inline constexpr std::uint32_t k_f32_pos_qnan_bits = 0x7FC00001U;
inline constexpr std::uint32_t k_f32_neg_qnan_bits = 0xFFC00001U;
inline constexpr std::uint32_t k_f32_pos_snan_bits = 0x7F800001U;
inline constexpr std::uint32_t k_f32_neg_snan_bits = 0xFF800001U;

inline constexpr std::array<IeeeF32ClassEntry, 18> k_ieee_f32_classes = {{
    {.label = "+0.0f", .bits = k_f32_pos_zero_bits},
    {.label = "-0.0f", .bits = k_f32_neg_zero_bits},
    {.label = "+min_subnorm_f32", .bits = k_f32_pos_min_subnorm_bits},
    {.label = "-min_subnorm_f32", .bits = k_f32_neg_min_subnorm_bits},
    {.label = "+max_subnorm_f32", .bits = k_f32_pos_max_subnorm_bits},
    {.label = "-max_subnorm_f32", .bits = k_f32_neg_max_subnorm_bits},
    {.label = "+0.5f", .bits = k_f32_pos_half_bits},
    {.label = "-0.5f", .bits = k_f32_neg_half_bits},
    {.label = "+1.0f", .bits = k_f32_pos_one_bits},
    {.label = "-1.0f", .bits = k_f32_neg_one_bits},
    {.label = "+max_finite_f32", .bits = k_f32_pos_max_finite_bits},
    {.label = "-max_finite_f32", .bits = k_f32_neg_max_finite_bits},
    {.label = "+Inf_f32", .bits = k_f32_pos_inf_bits},
    {.label = "-Inf_f32", .bits = k_f32_neg_inf_bits},
    {.label = "+qNaN_f32", .bits = k_f32_pos_qnan_bits},
    {.label = "-qNaN_f32", .bits = k_f32_neg_qnan_bits},
    {.label = "+sNaN_f32", .bits = k_f32_pos_snan_bits},
    {.label = "-sNaN_f32", .bits = k_f32_neg_snan_bits},
}};

[[nodiscard]] constexpr bool IsF64SignalingNan(std::uint64_t bits) noexcept {
  const std::uint64_t exp = (bits >> 52U) & 0x7FFULL;
  const std::uint64_t frac = bits & 0x000FFFFFFFFFFFFFULL;
  const bool is_quiet = (frac & 0x0008000000000000ULL) != 0ULL;
  return exp == 0x7FFULL && frac != 0ULL && !is_quiet;
}

[[nodiscard]] constexpr bool IsF64QuietNan(std::uint64_t bits) noexcept {
  const std::uint64_t exp = (bits >> 52U) & 0x7FFULL;
  const std::uint64_t frac = bits & 0x000FFFFFFFFFFFFFULL;
  return exp == 0x7FFULL && (frac & 0x0008000000000000ULL) != 0ULL;
}

// ============================================================================
// 2. Canonical 64-Bit / 32-Bit MSR[SF]=0 Boundary Value Table (18 Values)
// ============================================================================

inline constexpr std::array<std::uint64_t, 18> k_msr_sf0_boundary_values = {{
    0x0000000000000000ULL,
    0x0000000000000001ULL,
    0x0000000000000002ULL,
    0x0000000000007FFFULL,
    0x0000000000008000ULL,
    0x000000000000FFFFULL,
    0x000000007FFFFFFEULL,
    0x000000007FFFFFFFULL,
    0x0000000080000000ULL,
    0x0000000080000001ULL,
    0x00000000FFFFFFFEULL,
    0x00000000FFFFFFFFULL,
    0x0000000100000000ULL,
    0x0000000180000000ULL,
    0x7FFFFFFFFFFFFFFFULL,
    0x8000000000000000ULL,
    0xFFFFFFFF80000000ULL,
    0xFFFFFFFFFFFFFFFFULL,
}};

// ============================================================================
// 3. Clean-Room PowerPC Scalar FPU Reference Evaluators
// ============================================================================

inline constexpr std::uint32_t k_ppc_cr_lt = 0x8U;
inline constexpr std::uint32_t k_ppc_cr_gt = 0x4U;
inline constexpr std::uint32_t k_ppc_cr_eq = 0x2U;
inline constexpr std::uint32_t k_ppc_cr_so = 0x1U;  // Also FU (FP Unordered)

// PowerISA v2.02 Book I §4.6.8 `fsel FRT, FRA, FRC, FRB`:
// Selects `t_val` iff `cond` is not NaN and IEEE `cond >= 0.0` (true for both +0.0 and -0.0,
// +subnormal, +finite, +Inf; false for -subnormal, -finite, -Inf, and any qNaN/sNaN).
// Copies the selected 64-bit FPR bit-for-bit without quieting sNaN payloads.
[[nodiscard]] inline double RefPpcFsel(double cond, double t_val, double f_val) noexcept {
  return (!std::isnan(cond) && cond >= 0.0) ? t_val : f_val;
}

// PowerISA v2.02 Book I §4.6.7.1 `fcmpu BF, FRA, FRB` -> 4-bit CR field (LT=8, GT=4, EQ=2, FU=1).
[[nodiscard]] inline std::uint32_t RefPpcFcmpu(double a, double b) noexcept {
  if (std::isnan(a) || std::isnan(b)) {
    return k_ppc_cr_so;
  }
  if (a < b) {
    return k_ppc_cr_lt;
  }
  if (a > b) {
    return k_ppc_cr_gt;
  }
  return k_ppc_cr_eq;
}

// Non-computational PowerISA sign-bit operations (preserve sNaN payloads bit-for-bit).
[[nodiscard]] constexpr std::uint64_t RefPpcFabsBits(std::uint64_t bits) noexcept {
  return bits & 0x7FFFFFFFFFFFFFFFULL;
}

[[nodiscard]] constexpr std::uint64_t RefPpcFnegBits(std::uint64_t bits) noexcept {
  return bits ^ 0x8000000000000000ULL;
}

[[nodiscard]] constexpr std::uint64_t RefPpcFnabsBits(std::uint64_t bits) noexcept {
  return bits | 0x8000000000000000ULL;
}

// ============================================================================
// 4. Clean-Room PowerPC MSR[SF]=0 32-Bit Fixed-Point Reference Evaluators
// ============================================================================

struct PpcAluRefResult {
  std::uint64_t result = 0ULL;
  bool xer_ca = false;
  bool xer_ov = false;
  bool xer_so = false;
  std::uint32_t cr0 = 0U;
};

// PowerISA v2.02 Book I §3.3.1 `CR0` under Xenon `MSR[SF]=0` (32-bit computation mode):
// Compares signed low 32 bits `result[32:63]` against 0, ignoring upper 32 bits `result[0:31]`.
[[nodiscard]] constexpr std::uint32_t RefPpcCr0MsrSf0(std::uint64_t res64, bool xer_so) noexcept {
  const auto lo32 = static_cast<std::int32_t>(static_cast<std::uint32_t>(res64 & 0xFFFFFFFFULL));
  std::uint32_t cr = xer_so ? k_ppc_cr_so : 0U;
  if (lo32 < 0) {
    cr |= k_ppc_cr_lt;
  } else if (lo32 > 0) {
    cr |= k_ppc_cr_gt;
  } else {
    cr |= k_ppc_cr_eq;
  }
  return cr;
}

[[nodiscard]] constexpr std::uint32_t RefPpcCmpw32(std::uint64_t ra, std::uint64_t rb,
                                                   bool xer_so = false) noexcept {
  const auto a32 = static_cast<std::int32_t>(static_cast<std::uint32_t>(ra & 0xFFFFFFFFULL));
  const auto b32 = static_cast<std::int32_t>(static_cast<std::uint32_t>(rb & 0xFFFFFFFFULL));
  std::uint32_t cr = xer_so ? k_ppc_cr_so : 0U;
  if (a32 < b32) {
    cr |= k_ppc_cr_lt;
  } else if (a32 > b32) {
    cr |= k_ppc_cr_gt;
  } else {
    cr |= k_ppc_cr_eq;
  }
  return cr;
}

[[nodiscard]] constexpr std::uint32_t RefPpcCmplw32(std::uint64_t ra, std::uint64_t rb,
                                                    bool xer_so = false) noexcept {
  const auto a32 = static_cast<std::uint32_t>(ra & 0xFFFFFFFFULL);
  const auto b32 = static_cast<std::uint32_t>(rb & 0xFFFFFFFFULL);
  std::uint32_t cr = xer_so ? k_ppc_cr_so : 0U;
  if (a32 < b32) {
    cr |= k_ppc_cr_lt;
  } else if (a32 > b32) {
    cr |= k_ppc_cr_gt;
  } else {
    cr |= k_ppc_cr_eq;
  }
  return cr;
}

[[nodiscard]] constexpr PpcAluRefResult RefPpcAdd32(std::uint64_t ra, std::uint64_t rb,
                                                    bool xer_ca_in = false, bool xer_ov_in = false,
                                                    bool xer_so_in = false) noexcept {
  const std::uint64_t res = ra + rb;
  return PpcAluRefResult{
      .result = res,
      .xer_ca = xer_ca_in,
      .xer_ov = xer_ov_in,
      .xer_so = xer_so_in,
      .cr0 = RefPpcCr0MsrSf0(res, xer_so_in),
  };
}

[[nodiscard]] constexpr PpcAluRefResult RefPpcAddo32(std::uint64_t ra, std::uint64_t rb,
                                                     bool xer_ca_in = false,
                                                     bool xer_so_in = false) noexcept {
  const std::uint64_t res = ra + rb;
  const auto a32 =
      static_cast<std::int64_t>(static_cast<std::int32_t>(static_cast<std::uint32_t>(ra)));
  const auto b32 =
      static_cast<std::int64_t>(static_cast<std::int32_t>(static_cast<std::uint32_t>(rb)));
  const std::int64_t exact_sum = a32 + b32;
  const bool ov =
      (exact_sum < static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::min()) ||
       exact_sum > static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max()));
  const bool so = xer_so_in || ov;
  return PpcAluRefResult{
      .result = res,
      .xer_ca = xer_ca_in,
      .xer_ov = ov,
      .xer_so = so,
      .cr0 = RefPpcCr0MsrSf0(res, so),
  };
}

[[nodiscard]] constexpr PpcAluRefResult RefPpcAddc32(std::uint64_t ra, std::uint64_t rb,
                                                     bool oe = false, bool xer_ov_in = false,
                                                     bool xer_so_in = false) noexcept {
  const std::uint64_t res = ra + rb;
  const std::uint64_t u32_sum = (ra & 0xFFFFFFFFULL) + (rb & 0xFFFFFFFFULL);
  const bool ca = (u32_sum >> 32U) != 0ULL;

  bool ov = xer_ov_in;
  bool so = xer_so_in;
  if (oe) {
    const auto a32 =
        static_cast<std::int64_t>(static_cast<std::int32_t>(static_cast<std::uint32_t>(ra)));
    const auto b32 =
        static_cast<std::int64_t>(static_cast<std::int32_t>(static_cast<std::uint32_t>(rb)));
    const std::int64_t exact_sum = a32 + b32;
    ov = (exact_sum < static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::min()) ||
          exact_sum > static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max()));
    so = xer_so_in || ov;
  }

  return PpcAluRefResult{
      .result = res,
      .xer_ca = ca,
      .xer_ov = ov,
      .xer_so = so,
      .cr0 = RefPpcCr0MsrSf0(res, so),
  };
}

[[nodiscard]] constexpr PpcAluRefResult RefPpcAdde32(std::uint64_t ra, std::uint64_t rb,
                                                     bool xer_ca_in, bool oe = false,
                                                     bool xer_ov_in = false,
                                                     bool xer_so_in = false) noexcept {
  const std::uint64_t c = xer_ca_in ? 1ULL : 0ULL;
  const std::uint64_t res = ra + rb + c;
  const std::uint64_t u32_sum = (ra & 0xFFFFFFFFULL) + (rb & 0xFFFFFFFFULL) + c;
  const bool ca = (u32_sum >> 32U) != 0ULL;

  bool ov = xer_ov_in;
  bool so = xer_so_in;
  if (oe) {
    const auto a32 =
        static_cast<std::int64_t>(static_cast<std::int32_t>(static_cast<std::uint32_t>(ra)));
    const auto b32 =
        static_cast<std::int64_t>(static_cast<std::int32_t>(static_cast<std::uint32_t>(rb)));
    const std::int64_t exact_sum = a32 + b32 + (xer_ca_in ? 1LL : 0LL);
    ov = (exact_sum < static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::min()) ||
          exact_sum > static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max()));
    so = xer_so_in || ov;
  }

  return PpcAluRefResult{
      .result = res,
      .xer_ca = ca,
      .xer_ov = ov,
      .xer_so = so,
      .cr0 = RefPpcCr0MsrSf0(res, so),
  };
}

// PowerPC `subf RT, RA, RB`: `RT = ~RA + RB + 1 = RB - RA`.
[[nodiscard]] constexpr PpcAluRefResult RefPpcSubf32(std::uint64_t ra, std::uint64_t rb,
                                                     bool xer_ca_in = false, bool xer_ov_in = false,
                                                     bool xer_so_in = false) noexcept {
  const std::uint64_t res = rb - ra;
  return PpcAluRefResult{
      .result = res,
      .xer_ca = xer_ca_in,
      .xer_ov = xer_ov_in,
      .xer_so = xer_so_in,
      .cr0 = RefPpcCr0MsrSf0(res, xer_so_in),
  };
}

// PowerPC `subfo RT, RA, RB`: `RT = RB - RA` with 32-bit signed overflow under MSR[SF]=0.
[[nodiscard]] constexpr PpcAluRefResult RefPpcSubfo32(std::uint64_t ra, std::uint64_t rb,
                                                      bool xer_ca_in = false,
                                                      bool xer_so_in = false) noexcept {
  const std::uint64_t res = rb - ra;
  const auto a32 =
      static_cast<std::int64_t>(static_cast<std::int32_t>(static_cast<std::uint32_t>(ra)));
  const auto b32 =
      static_cast<std::int64_t>(static_cast<std::int32_t>(static_cast<std::uint32_t>(rb)));
  const std::int64_t exact_diff = b32 - a32;
  const bool ov =
      (exact_diff < static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::min()) ||
       exact_diff > static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max()));
  const bool so = xer_so_in || ov;
  return PpcAluRefResult{
      .result = res,
      .xer_ca = xer_ca_in,
      .xer_ov = ov,
      .xer_so = so,
      .cr0 = RefPpcCr0MsrSf0(res, so),
  };
}

// PowerPC `subfc RT, RA, RB`: `RT = ~RA + RB + 1`, 32-bit `CA = (~RA_32 + RB_32 + 1) >= 2^32`.
[[nodiscard]] constexpr PpcAluRefResult RefPpcSubfc32(std::uint64_t ra, std::uint64_t rb,
                                                      bool oe = false, bool xer_ov_in = false,
                                                      bool xer_so_in = false) noexcept {
  const std::uint64_t res = rb - ra;
  const std::uint64_t u32_sum = ((~ra) & 0xFFFFFFFFULL) + (rb & 0xFFFFFFFFULL) + 1ULL;
  const bool ca = (u32_sum >> 32U) != 0ULL;

  bool ov = xer_ov_in;
  bool so = xer_so_in;
  if (oe) {
    const auto a32 =
        static_cast<std::int64_t>(static_cast<std::int32_t>(static_cast<std::uint32_t>(ra)));
    const auto b32 =
        static_cast<std::int64_t>(static_cast<std::int32_t>(static_cast<std::uint32_t>(rb)));
    const std::int64_t exact_diff = b32 - a32;
    ov = (exact_diff < static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::min()) ||
          exact_diff > static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max()));
    so = xer_so_in || ov;
  }

  return PpcAluRefResult{
      .result = res,
      .xer_ca = ca,
      .xer_ov = ov,
      .xer_so = so,
      .cr0 = RefPpcCr0MsrSf0(res, so),
  };
}

// PowerPC `subfe RT, RA, RB`: `RT = ~RA + RB + CA`.
[[nodiscard]] constexpr PpcAluRefResult RefPpcSubfe32(std::uint64_t ra, std::uint64_t rb,
                                                      bool xer_ca_in, bool oe = false,
                                                      bool xer_ov_in = false,
                                                      bool xer_so_in = false) noexcept {
  const std::uint64_t c = xer_ca_in ? 1ULL : 0ULL;
  const std::uint64_t res = (~ra) + rb + c;
  const std::uint64_t u32_sum = ((~ra) & 0xFFFFFFFFULL) + (rb & 0xFFFFFFFFULL) + c;
  const bool ca = (u32_sum >> 32U) != 0ULL;

  bool ov = xer_ov_in;
  bool so = xer_so_in;
  if (oe) {
    const auto not_a32 =
        static_cast<std::int64_t>(static_cast<std::int32_t>(static_cast<std::uint32_t>(~ra)));
    const auto b32 =
        static_cast<std::int64_t>(static_cast<std::int32_t>(static_cast<std::uint32_t>(rb)));
    const std::int64_t exact_sum = not_a32 + b32 + (xer_ca_in ? 1LL : 0LL);
    ov = (exact_sum < static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::min()) ||
          exact_sum > static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max()));
    so = xer_so_in || ov;
  }

  return PpcAluRefResult{
      .result = res,
      .xer_ca = ca,
      .xer_ov = ov,
      .xer_so = so,
      .cr0 = RefPpcCr0MsrSf0(res, so),
  };
}

// PowerPC `srawi RA, RS, SH` (SH in 0..31): sign-extends `RS[32:63] >>a SH` to 64 bits and sets
// `XER.CA = 1` iff `int32_t(RS[32:63]) < 0` and any shifted-out bit is 1.
[[nodiscard]] constexpr PpcAluRefResult RefPpcSrawi32(std::uint64_t rs, std::uint32_t sh,
                                                      bool xer_ov_in = false,
                                                      bool xer_so_in = false) noexcept {
  const std::uint32_t sh_masked = sh & 31U;
  const auto u32 = static_cast<std::uint32_t>(rs & 0xFFFFFFFFULL);
  const auto s32 = static_cast<std::int32_t>(u32);
  const std::uint32_t sign_fill =
      ((sh_masked != 0U) && ((u32 & 0x80000000U) != 0U)) ? (~0U << (32U - sh_masked)) : 0U;
  const auto shifted32 =
      static_cast<std::int32_t>((sh_masked == 0U) ? u32 : ((u32 >> sh_masked) | sign_fill));
  const auto res = static_cast<std::uint64_t>(static_cast<std::int64_t>(shifted32));
  const std::uint32_t lost_mask = (sh_masked == 0U) ? 0U : ((1U << sh_masked) - 1U);
  const bool ca = (sh_masked != 0U) && (s32 < 0) && ((u32 & lost_mask) != 0U);
  return PpcAluRefResult{
      .result = res,
      .xer_ca = ca,
      .xer_ov = xer_ov_in,
      .xer_so = xer_so_in,
      .cr0 = RefPpcCr0MsrSf0(res, xer_so_in),
  };
}

// ============================================================================
// 5. Clean-Room Xenon VMX128 `vupkd3d128` & `vpkd3d128` Reference Evaluators
// ============================================================================
//
// Verified Xenon VMX128 3-bit `VD3D0` (`d3d_type` in raw instruction bits `[20:18]`,
// matching `ppc_decoder.cc:1293,1325` and `ppc_emit_vmx128.cc:490-512`):
//   0 = D3DCOLOR        (4x unsigned 8-bit ARGB8888 in w3)
//   1 = NORMSHORT2      (2x signed 16-bit BE halfwords in w3)
//   2 = NORMPACKED32    (3x signed 10-bit XYZ + 2-bit unsigned W in w3)
//   3 = FLOAT16_2       (2x IEEE binary16 BE halfwords in w3)
//   4 = NORMSHORT4      (4x signed 16-bit BE halfwords in w2..w3)
//   5 = FLOAT16_4       (4x IEEE binary16 BE halfwords in w2..w3)
//   6 = USHORT4         (4x unsigned 16-bit BE halfwords in w2..w3)
//   7 = UINT_2_10_10_10 (3x unsigned 10-bit XYZ + 2-bit unsigned W in w3)
// Plus extended HIR-only `USHORT2` (`data_type == 8`, `hir::PackType::kUShort2` = 2x u16 in w3).

enum class XenonD3dType : std::uint8_t {
  kD3dColor = 0U,
  kShort2 = 1U,
  kNormPacked32 = 2U,
  kFloat16_2 = 3U,
  kShort4 = 4U,
  kFloat16_4 = 5U,
  kUShort4 = 6U,
  kUint2101010 = 7U,
  kUShort2Extended = 8U,  // Exercises HIR PackType::kUShort2 alongside the 8 raw VD3D0 types
};

inline constexpr std::uint32_t k_xenon_bias_1f = 0x3F800000U;  // 1.0f (unsigned vupkd3d128 ONLY)
inline constexpr std::uint32_t k_xenon_bias_3f = 0x40400000U;  // 3.0f (vpkd3d128 & signed unpack)

namespace detail {

[[nodiscard]] constexpr std::int32_t RefSignExtend(std::uint32_t val, std::uint32_t bits) noexcept {
  const std::uint32_t mask = (1U << bits) - 1U;
  const std::uint32_t sign = 1U << (bits - 1U);
  const std::uint32_t v = val & mask;
  return ((v & sign) != 0U) ? static_cast<std::int32_t>(v | ~mask) : static_cast<std::int32_t>(v);
}

// Pure integer IEEE-754 binary16 -> binary32 conversion (independent of __fp16 / NEON FCVTL).
[[nodiscard]] constexpr std::uint32_t RefFp16ToFp32Bits(std::uint16_t h) noexcept {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000U) << 16U;
  const std::uint32_t exp = (static_cast<std::uint32_t>(h) >> 10U) & 0x1FU;
  std::uint32_t mant = static_cast<std::uint32_t>(h) & 0x03FFU;

  if (exp == 0U) {
    if (mant == 0U) {
      return sign;
    }
    std::uint32_t e = 127U - 14U;
    while ((mant & 0x0400U) == 0U) {
      mant <<= 1U;
      --e;
    }
    mant &= 0x03FFU;
    return sign | (e << 23U) | (mant << 13U);
  }
  if (exp == 31U) {
    if (mant == 0U) {
      return sign | 0x7F800000U;
    }
    return sign | 0x7FC00000U | (mant << 13U);
  }
  return sign | ((exp + (127U - 15U)) << 23U) | (mant << 13U);
}

// Pure integer IEEE-754 binary32 -> Xenon D3D saturated binary16 conversion:
// NaN -> 0x0000, values >= +65504.0f -> 0x7BFF, values <= -65504.0f -> 0xFBFF, else RN-even fp16.
[[nodiscard]] inline std::uint16_t RefFp32ToXenonFp16Bits(std::uint32_t f_bits) noexcept {
  const auto f = std::bit_cast<float>(f_bits);
  if (std::isnan(f)) {
    return 0x0000U;
  }
  if (f >= 65504.0F) {
    return 0x7BFFU;
  }
  if (f <= -65504.0F) {
    return 0xFBFFU;
  }

  const std::uint32_t sign = (f_bits >> 16U) & 0x8000U;
  const auto exp32 = static_cast<std::int32_t>((f_bits >> 23U) & 0xFFU) - 127;
  const std::uint32_t mant32 = f_bits & 0x007FFFFFU;

  if (exp32 < -24) {
    return static_cast<std::uint16_t>(sign);
  }
  if (exp32 < -14) {
    // Subnormal binary16 with round-to-nearest-even.
    const std::uint32_t full_mant = 0x00800000U | mant32;
    const auto shift = static_cast<std::uint32_t>(-14 - exp32 + 13);
    const std::uint32_t q = full_mant >> shift;
    const std::uint32_t rem = full_mant & ((1U << shift) - 1U);
    const std::uint32_t half = 1U << (shift - 1U);
    const std::uint32_t rounded = q + ((rem > half || (rem == half && (q & 1U) != 0U)) ? 1U : 0U);
    return static_cast<std::uint16_t>(sign | rounded);
  }

  const auto exp16 = static_cast<std::uint32_t>(exp32 + 15);
  const std::uint32_t q = mant32 >> 13U;
  const std::uint32_t rem = mant32 & 0x1FFFU;
  std::uint32_t packed = (exp16 << 10U) | q;
  if (rem > 0x1000U || (rem == 0x1000U && (q & 1U) != 0U)) {
    ++packed;
  }
  return static_cast<std::uint16_t>(sign | packed);
}

// Clamps 3.0f-biased float lane (`0x40400000 | u`) to unsigned `[0, (1<<bits)-1]`.
[[nodiscard]] inline std::uint32_t RefClampPackUnsigned3f(std::uint32_t f_bits,
                                                          std::uint32_t bits) noexcept {
  const std::uint32_t max_u = (1U << bits) - 1U;
  const auto f = std::bit_cast<float>(f_bits);
  const auto min_f = std::bit_cast<float>(k_xenon_bias_3f);
  const auto max_f = std::bit_cast<float>(k_xenon_bias_3f | max_u);
  if (std::isnan(f) || f <= min_f) {
    return 0U;
  }
  if (f >= max_f) {
    return max_u;
  }
  return f_bits & max_u;
}

// Clamps 3.0f-biased float lane (`0x40400000 + s`) to two's-complement `bits`-wide signed integer.
[[nodiscard]] inline std::uint32_t RefClampPackSigned3f(std::uint32_t f_bits,
                                                        std::uint32_t bits) noexcept {
  const std::uint32_t mask = (1U << bits) - 1U;
  const std::uint32_t half = 1U << (bits - 1U);
  const auto f = std::bit_cast<float>(f_bits);
  const auto min_f = std::bit_cast<float>(k_xenon_bias_3f - half);
  const auto max_f = std::bit_cast<float>(k_xenon_bias_3f + (half - 1U));
  if (std::isnan(f) || f <= min_f) {
    return half;  // Two's-complement INT_MIN bit pattern
  }
  if (f >= max_f) {
    return half - 1U;  // Two's-complement INT_MAX bit pattern
  }
  return (f_bits - k_xenon_bias_3f) & mask;
}

}  // namespace detail

// Clean-room reference evaluator for Xenon `vupkd3d128`:
//   - Unsigned fields (`D3DCOLOR`, `USHORT2`, `USHORT4`, `UINT_2_10_10_10`, `NORMPACKED32.W`) use
//     `1.0f` (`0x3F800000`) bias (`0x3F800000 | raw`).
//   - Signed fields (`SHORT2`, `SHORT4`, `NORMPACKED32.XYZ`) use `3.0f` (`0x40400000`) bias
//     (`0x40400000 + sign_extend(raw)`).
//   - 32-bit formats read `src[3]` (`w3`); 64-bit formats read `src[2]` (`w2`) and `src[3]` (`w3`)
//     with big-endian `(hi16, lo16)` halfword ordering.
[[nodiscard]] constexpr std::array<std::uint32_t, 4> RefVupkd3d128(
    std::array<std::uint32_t, 4> src, std::uint32_t data_type) noexcept {
  const std::uint32_t w2 = src[2];
  const std::uint32_t w3 = src[3];

  switch (static_cast<XenonD3dType>(data_type)) {
    case XenonD3dType::kD3dColor: {
      const std::uint32_t r = k_xenon_bias_1f | ((w3 >> 16U) & 0xFFU);
      const std::uint32_t g = k_xenon_bias_1f | ((w3 >> 8U) & 0xFFU);
      const std::uint32_t b = k_xenon_bias_1f | (w3 & 0xFFU);
      const std::uint32_t a = k_xenon_bias_1f | ((w3 >> 24U) & 0xFFU);
      return {r, g, b, a};
    }
    case XenonD3dType::kShort2: {
      const auto s0 =
          k_xenon_bias_3f + static_cast<std::uint32_t>(detail::RefSignExtend(w3 >> 16U, 16U));
      const auto s1 =
          k_xenon_bias_3f + static_cast<std::uint32_t>(detail::RefSignExtend(w3 & 0xFFFFU, 16U));
      return {s0, s1, 0x00000000U, k_xenon_bias_1f};
    }
    case XenonD3dType::kNormPacked32: {
      const auto x = k_xenon_bias_3f + static_cast<std::uint32_t>(detail::RefSignExtend(w3, 10U));
      const auto y =
          k_xenon_bias_3f + static_cast<std::uint32_t>(detail::RefSignExtend(w3 >> 10U, 10U));
      const auto z =
          k_xenon_bias_3f + static_cast<std::uint32_t>(detail::RefSignExtend(w3 >> 20U, 10U));
      const std::uint32_t w = k_xenon_bias_1f | ((w3 >> 30U) & 0x3U);
      return {x, y, z, w};
    }
    case XenonD3dType::kFloat16_2: {
      const std::uint32_t f0 = detail::RefFp16ToFp32Bits(static_cast<std::uint16_t>(w3 >> 16U));
      const std::uint32_t f1 = detail::RefFp16ToFp32Bits(static_cast<std::uint16_t>(w3 & 0xFFFFU));
      return {f0, f1, 0x00000000U, k_xenon_bias_1f};
    }
    case XenonD3dType::kShort4: {
      const auto s0 =
          k_xenon_bias_3f + static_cast<std::uint32_t>(detail::RefSignExtend(w2 >> 16U, 16U));
      const auto s1 =
          k_xenon_bias_3f + static_cast<std::uint32_t>(detail::RefSignExtend(w2 & 0xFFFFU, 16U));
      const auto s2 =
          k_xenon_bias_3f + static_cast<std::uint32_t>(detail::RefSignExtend(w3 >> 16U, 16U));
      const auto s3 =
          k_xenon_bias_3f + static_cast<std::uint32_t>(detail::RefSignExtend(w3 & 0xFFFFU, 16U));
      return {s0, s1, s2, s3};
    }
    case XenonD3dType::kFloat16_4: {
      const std::uint32_t f0 = detail::RefFp16ToFp32Bits(static_cast<std::uint16_t>(w2 >> 16U));
      const std::uint32_t f1 = detail::RefFp16ToFp32Bits(static_cast<std::uint16_t>(w2 & 0xFFFFU));
      const std::uint32_t f2 = detail::RefFp16ToFp32Bits(static_cast<std::uint16_t>(w3 >> 16U));
      const std::uint32_t f3 = detail::RefFp16ToFp32Bits(static_cast<std::uint16_t>(w3 & 0xFFFFU));
      return {f0, f1, f2, f3};
    }
    case XenonD3dType::kUShort4: {
      const std::uint32_t u0 = k_xenon_bias_1f | ((w2 >> 16U) & 0xFFFFU);
      const std::uint32_t u1 = k_xenon_bias_1f | (w2 & 0xFFFFU);
      const std::uint32_t u2 = k_xenon_bias_1f | ((w3 >> 16U) & 0xFFFFU);
      const std::uint32_t u3 = k_xenon_bias_1f | (w3 & 0xFFFFU);
      return {u0, u1, u2, u3};
    }
    case XenonD3dType::kUint2101010: {
      const std::uint32_t x = k_xenon_bias_1f | (w3 & 0x3FFU);
      const std::uint32_t y = k_xenon_bias_1f | ((w3 >> 10U) & 0x3FFU);
      const std::uint32_t z = k_xenon_bias_1f | ((w3 >> 20U) & 0x3FFU);
      const std::uint32_t w = k_xenon_bias_1f | ((w3 >> 30U) & 0x3U);
      return {x, y, z, w};
    }
    case XenonD3dType::kUShort2Extended: {
      const std::uint32_t u0 = k_xenon_bias_1f | ((w3 >> 16U) & 0xFFFFU);
      const std::uint32_t u1 = k_xenon_bias_1f | (w3 & 0xFFFFU);
      return {u0, u1, 0x00000000U, k_xenon_bias_1f};
    }
  }
  return src;
}

// Clean-room reference evaluator for Xenon `vpkd3d128`:
//   - ALL integer formats (`D3DCOLOR`, `SHORT2/4`, `USHORT2/4`, `NORMPACKED32`, `UINT_2_10_10_10`)
//     clamp against `3.0f` (`0x40400000`) mantissa bias!
//   - Unrotated (`rot == 0`) 32-bit formats write `out[3]`; 64-bit formats write `out[2..3]` with
//     big-endian `(hi16, lo16)` halfwords.
//   - `d3d_pack` (`0..1` = clear untouched words, `2..3` = merge into `prev_vd`) and `d3d_rot`
//     (`0..3` left word rotation) match Xenon hardware semantics.
[[nodiscard]] inline std::array<std::uint32_t, 4> RefVpkd3d128(
    std::array<std::uint32_t, 4> src, std::uint32_t data_type,
    std::array<std::uint32_t, 4> prev_vd = {0U, 0U, 0U, 0U}, std::uint32_t d3d_pack = 0U,
    std::uint32_t d3d_rot = 0U) noexcept {
  std::array<std::uint32_t, 4> unrot = {0U, 0U, 0U, 0U};
  bool is_64bit = false;

  switch (static_cast<XenonD3dType>(data_type)) {
    case XenonD3dType::kD3dColor: {
      const std::uint32_t r = detail::RefClampPackUnsigned3f(src[0], 8U);
      const std::uint32_t g = detail::RefClampPackUnsigned3f(src[1], 8U);
      const std::uint32_t b = detail::RefClampPackUnsigned3f(src[2], 8U);
      const std::uint32_t a = detail::RefClampPackUnsigned3f(src[3], 8U);
      unrot[3] = (a << 24U) | (r << 16U) | (g << 8U) | b;
      break;
    }
    case XenonD3dType::kShort2: {
      const std::uint32_t s0 = detail::RefClampPackSigned3f(src[0], 16U);
      const std::uint32_t s1 = detail::RefClampPackSigned3f(src[1], 16U);
      unrot[3] = (s0 << 16U) | s1;
      break;
    }
    case XenonD3dType::kNormPacked32: {
      const std::uint32_t x = detail::RefClampPackSigned3f(src[0], 10U);
      const std::uint32_t y = detail::RefClampPackSigned3f(src[1], 10U);
      const std::uint32_t z = detail::RefClampPackSigned3f(src[2], 10U);
      const std::uint32_t w = detail::RefClampPackUnsigned3f(src[3], 2U);
      unrot[3] = x | (y << 10U) | (z << 20U) | (w << 30U);
      break;
    }
    case XenonD3dType::kFloat16_2: {
      const std::uint32_t h0 = detail::RefFp32ToXenonFp16Bits(src[0]);
      const std::uint32_t h1 = detail::RefFp32ToXenonFp16Bits(src[1]);
      unrot[3] = (h0 << 16U) | h1;
      break;
    }
    case XenonD3dType::kShort4: {
      is_64bit = true;
      const std::uint32_t s0 = detail::RefClampPackSigned3f(src[0], 16U);
      const std::uint32_t s1 = detail::RefClampPackSigned3f(src[1], 16U);
      const std::uint32_t s2 = detail::RefClampPackSigned3f(src[2], 16U);
      const std::uint32_t s3 = detail::RefClampPackSigned3f(src[3], 16U);
      unrot[2] = (s0 << 16U) | s1;
      unrot[3] = (s2 << 16U) | s3;
      break;
    }
    case XenonD3dType::kFloat16_4: {
      is_64bit = true;
      const std::uint32_t h0 = detail::RefFp32ToXenonFp16Bits(src[0]);
      const std::uint32_t h1 = detail::RefFp32ToXenonFp16Bits(src[1]);
      const std::uint32_t h2 = detail::RefFp32ToXenonFp16Bits(src[2]);
      const std::uint32_t h3 = detail::RefFp32ToXenonFp16Bits(src[3]);
      unrot[2] = (h0 << 16U) | h1;
      unrot[3] = (h2 << 16U) | h3;
      break;
    }
    case XenonD3dType::kUShort4: {
      is_64bit = true;
      const std::uint32_t u0 = detail::RefClampPackUnsigned3f(src[0], 16U);
      const std::uint32_t u1 = detail::RefClampPackUnsigned3f(src[1], 16U);
      const std::uint32_t u2 = detail::RefClampPackUnsigned3f(src[2], 16U);
      const std::uint32_t u3 = detail::RefClampPackUnsigned3f(src[3], 16U);
      unrot[2] = (u0 << 16U) | u1;
      unrot[3] = (u2 << 16U) | u3;
      break;
    }
    case XenonD3dType::kUint2101010: {
      const std::uint32_t x = detail::RefClampPackUnsigned3f(src[0], 10U);
      const std::uint32_t y = detail::RefClampPackUnsigned3f(src[1], 10U);
      const std::uint32_t z = detail::RefClampPackUnsigned3f(src[2], 10U);
      const std::uint32_t w = detail::RefClampPackUnsigned3f(src[3], 2U);
      unrot[3] = x | (y << 10U) | (z << 20U) | (w << 30U);
      break;
    }
    case XenonD3dType::kUShort2Extended: {
      const std::uint32_t u0 = detail::RefClampPackUnsigned3f(src[0], 16U);
      const std::uint32_t u1 = detail::RefClampPackUnsigned3f(src[1], 16U);
      unrot[3] = (u0 << 16U) | u1;
      break;
    }
  }

  const std::uint32_t rot = d3d_rot & 3U;
  std::array<std::uint32_t, 4> rotated = {
      unrot[(0U + rot) & 3U],
      unrot[(1U + rot) & 3U],
      unrot[(2U + rot) & 3U],
      unrot[(3U + rot) & 3U],
  };

  if ((d3d_pack & 2U) != 0U) {
    std::array<std::uint32_t, 4> merged = prev_vd;
    merged[(3U - rot) & 3U] = rotated[(3U - rot) & 3U];
    if (is_64bit) {
      merged[(2U - rot) & 3U] = rotated[(2U - rot) & 3U];
    }
    return merged;
  }
  return rotated;
}

// ============================================================================
// 6. Clean-Room PowerISA / VMX128 `vcmpbfp[.]` & `vcmpbfp128[.]` Reference Evaluator
// ============================================================================

struct VcmpbfpRefResult {
  std::array<std::uint32_t, 4> vd{};
  std::uint32_t cr6 = 0U;  // Bit 2 (0x2) = all 4 lanes in-bounds (vd == {0,0,0,0}), else 0.
};

// PowerISA v2.02 / VMX128 `vcmpbfp[.]` & `vcmpbfp128[.]`:
//   Bit 31 (0x80000000) = !(va <= vb)  (1 if va > vb OR either operand is NaN)
//   Bit 30 (0x40000000) = !(va >= -vb) (1 if va < -vb OR either operand is NaN)
//   NaN in either operand sets BOTH bits -> 0xC0000000 (out-of-bounds) and clears CR6 bit 2!
[[nodiscard]] inline std::uint32_t RefVcmpbfpLane(std::uint32_t va_bits,
                                                  std::uint32_t vb_bits) noexcept {
  const auto va = std::bit_cast<float>(va_bits);
  const auto vb = std::bit_cast<float>(vb_bits);
  const float neg_vb = -vb;
  std::uint32_t out = 0U;
  if (!(va <= vb)) {
    out |= 0x80000000U;
  }
  if (!(va >= neg_vb)) {
    out |= 0x40000000U;
  }
  return out;
}

[[nodiscard]] inline VcmpbfpRefResult RefVcmpbfp(std::array<std::uint32_t, 4> va_bits,
                                                 std::array<std::uint32_t, 4> vb_bits) noexcept {
  VcmpbfpRefResult res{};
  bool all_in_bounds = true;
  for (std::size_t i = 0U; i < 4U; ++i) {
    res.vd[i] = RefVcmpbfpLane(va_bits[i], vb_bits[i]);
    if (res.vd[i] != 0U) {
      all_in_bounds = false;
    }
  }
  res.cr6 = all_in_bounds ? 0x2U : 0x0U;
  return res;
}

// Canonical `vcmpbfp` test vector pairs covering in-bounds, > +vb, < -vb, negative bounds,
// +/-0.0, +/-Inf, and IEEE-754 +qNaN / -qNaN / +sNaN / -sNaN in va, vb, and both operands!
struct VcmpbfpTestPair {
  std::string_view label;
  std::array<std::uint32_t, 4> va_bits;
  std::array<std::uint32_t, 4> vb_bits;
};

inline constexpr std::array<VcmpbfpTestPair, 7> k_vcmpbfp_equivalence_vectors = {{
    {.label = "all_in_bounds",
     .va_bits = {k_f32_pos_zero_bits, k_f32_neg_zero_bits, k_f32_pos_half_bits,
                 k_f32_neg_half_bits},
     .vb_bits = {k_f32_pos_zero_bits, k_f32_pos_zero_bits, k_f32_pos_one_bits, k_f32_pos_one_bits}},
    {.label = "mixed_hi_lo_neg_bound",
     .va_bits = {0x41700000U /*+15.0f*/, 0xC1700000U /*-15.0f*/, k_f32_pos_zero_bits,
                 k_f32_pos_half_bits},
     .vb_bits = {0x41200000U /*+10.0f*/, 0x41200000U /*+10.0f*/, k_f32_neg_one_bits /*-1.0f*/,
                 k_f32_pos_one_bits}},
    {.label = "va_qnan_single_lane",
     .va_bits = {k_f32_pos_zero_bits, k_f32_pos_qnan_bits, k_f32_pos_half_bits,
                 k_f32_neg_half_bits},
     .vb_bits = {k_f32_pos_one_bits, k_f32_pos_one_bits, k_f32_pos_one_bits, k_f32_pos_one_bits}},
    {.label = "vb_qnan_single_lane",
     .va_bits = {k_f32_pos_zero_bits, k_f32_pos_zero_bits, k_f32_pos_half_bits,
                 k_f32_neg_half_bits},
     .vb_bits = {k_f32_pos_one_bits, k_f32_pos_one_bits, k_f32_neg_qnan_bits, k_f32_pos_one_bits}},
    {.label = "va_snan_and_neg_qnan_lanes",
     .va_bits = {k_f32_pos_snan_bits, k_f32_neg_snan_bits, k_f32_neg_qnan_bits, k_f32_pos_one_bits},
     .vb_bits = {k_f32_pos_inf_bits, k_f32_pos_max_finite_bits, k_f32_pos_one_bits,
                 k_f32_pos_snan_bits}},
    {.label = "both_nan_all_lanes",
     .va_bits = {k_f32_pos_qnan_bits, k_f32_neg_qnan_bits, k_f32_pos_snan_bits,
                 k_f32_neg_snan_bits},
     .vb_bits = {k_f32_neg_qnan_bits, k_f32_pos_snan_bits, k_f32_neg_snan_bits,
                 k_f32_pos_qnan_bits}},
    {.label = "infinities_and_subnormals",
     .va_bits = {k_f32_pos_inf_bits, k_f32_neg_inf_bits, k_f32_pos_min_subnorm_bits,
                 k_f32_neg_max_subnorm_bits},
     .vb_bits = {k_f32_pos_inf_bits, k_f32_pos_one_bits, k_f32_pos_one_bits, k_f32_pos_one_bits}},
}};

}  // namespace xello::cpu::oracle
