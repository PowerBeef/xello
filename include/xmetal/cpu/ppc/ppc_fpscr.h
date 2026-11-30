// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>

namespace xmetal::cpu::ppc {

// PowerPC FPSCR rounding mode field (bits [30:31] in PPC MSB-0 = host bits [1:0]).
enum class PpcRoundingMode : std::uint8_t {
  kNearest = 0U,       // RN: Round to Nearest even
  kTowardZero = 1U,    // RZ: Round toward Zero
  kTowardPosInf = 2U,  // RP: Round toward +Infinity
  kTowardNegInf = 3U,  // RM: Round toward -Infinity
};

// PowerPC FPSCR bit masks (32-bit host representation).
inline constexpr std::uint32_t fpscr_rn_mask = 0x00000003U;  // Bits 30:31 (Rounding control)
inline constexpr std::uint32_t fpscr_ni_mask = 0x00000004U;  // Bit 29 (Non-IEEE FTZ/DN mode)
inline constexpr std::uint32_t fpscr_xe_mask = 0x00000008U;  // Bit 28 (Inexact exception enable)
inline constexpr std::uint32_t fpscr_ze_mask = 0x00000010U;  // Bit 27 (Zero divide enable)
inline constexpr std::uint32_t fpscr_ue_mask = 0x00000020U;  // Bit 26 (Underflow enable)
inline constexpr std::uint32_t fpscr_oe_mask = 0x00000040U;  // Bit 25 (Overflow enable)
inline constexpr std::uint32_t fpscr_ve_mask = 0x00000080U;  // Bit 24 (Invalid op enable)

// PowerPC AltiVec / VMX128 VSCR bit masks.
inline constexpr std::uint32_t vscr_sat_mask = 0x00000001U;       // Bit 31 (Saturation sticky)
inline constexpr std::uint32_t vscr_non_java_mask = 0x00010000U;  // Bit 15 (Non-Java FTZ/DN mode)

// ARM64 FPCR architectural bit positions (ARMv8 / ARMv8.7 FEAT_AFP).
inline constexpr std::uint64_t arm64_fpcr_fiz_bit = 1ULL << 0U;  // FEAT_AFP Flush Inputs to Zero
inline constexpr std::uint64_t arm64_fpcr_ah_bit = 1ULL << 1U;   // FEAT_AFP Alternate Handling
inline constexpr std::uint64_t arm64_fpcr_nep_bit = 1ULL << 2U;  // FEAT_AFP Alt scalar SIMD
inline constexpr std::uint64_t arm64_fpcr_trap_mask = 0x00009F00ULL;  // IOE/DZE/OFE/UFE/IXE/IDE
inline constexpr std::uint64_t arm64_fpcr_fz16_bit = 1ULL << 19U;     // FP16 Flush-to-Zero
inline constexpr std::uint64_t arm64_fpcr_rmode_shift = 22U;
inline constexpr std::uint64_t arm64_fpcr_rmode_mask = 3ULL << arm64_fpcr_rmode_shift;
inline constexpr std::uint64_t arm64_fpcr_rmode_rn = 0ULL << arm64_fpcr_rmode_shift;
inline constexpr std::uint64_t arm64_fpcr_rmode_rp = 1ULL << arm64_fpcr_rmode_shift;
inline constexpr std::uint64_t arm64_fpcr_rmode_rm = 2ULL << arm64_fpcr_rmode_shift;
inline constexpr std::uint64_t arm64_fpcr_rmode_rz = 3ULL << arm64_fpcr_rmode_shift;
inline constexpr std::uint64_t arm64_fpcr_fz_bit = 1ULL << 24U;  // Flush-to-Zero
inline constexpr std::uint64_t arm64_fpcr_dn_bit = 1ULL << 25U;  // Default NaN

// Xenon PowerPC FPSCR state & ARM64 host FPCR synchronization helper.
// Must call InitHost() on every guest thread start and every XHostThread callback re-entry
// so host FPCR never leaks stale rounding, denormal, or exception trap settings into guest code.
struct PPCFPSCR {
  std::uint32_t value = 0U;

  [[nodiscard]] constexpr PpcRoundingMode RoundingMode() const noexcept {
    return static_cast<PpcRoundingMode>(value & fpscr_rn_mask);
  }

  constexpr void SetRoundingMode(PpcRoundingMode mode) noexcept {
    value = (value & ~fpscr_rn_mask) | (static_cast<std::uint32_t>(mode) & fpscr_rn_mask);
  }

  [[nodiscard]] constexpr bool NonIeeeMode() const noexcept {
    return (value & fpscr_ni_mask) != 0U;
  }

  constexpr void SetNonIeeeMode(bool enabled) noexcept {
    if (enabled) {
      value |= fpscr_ni_mask;
    } else {
      value &= ~fpscr_ni_mask;
    }
  }

  // Maps PPC FPSCR[30:31] rounding mode to ARM64 FPCR.RMode[23:22]:
  //   PPC 0 (RN) -> ARM64 0 (RN)
  //   PPC 1 (RZ) -> ARM64 3 (RZ)
  //   PPC 2 (RP) -> ARM64 1 (RP)
  //   PPC 3 (RM) -> ARM64 2 (RM)
  [[nodiscard]] static constexpr std::uint64_t RoundingModeToArm64Fpcr(
      PpcRoundingMode mode) noexcept {
    switch (mode) {
      case PpcRoundingMode::kNearest:
        return arm64_fpcr_rmode_rn;
      case PpcRoundingMode::kTowardZero:
        return arm64_fpcr_rmode_rz;
      case PpcRoundingMode::kTowardPosInf:
        return arm64_fpcr_rmode_rp;
      case PpcRoundingMode::kTowardNegInf:
        return arm64_fpcr_rmode_rm;
    }
    return arm64_fpcr_rmode_rn;
  }

  // Inverse mapping from ARM64 FPCR.RMode[23:22] back to PpcRoundingMode.
  [[nodiscard]] static constexpr PpcRoundingMode Arm64FpcrToRoundingMode(
      std::uint64_t fpcr) noexcept {
    switch (fpcr & arm64_fpcr_rmode_mask) {
      case arm64_fpcr_rmode_rn:
        return PpcRoundingMode::kNearest;
      case arm64_fpcr_rmode_rz:
        return PpcRoundingMode::kTowardZero;
      case arm64_fpcr_rmode_rp:
        return PpcRoundingMode::kTowardPosInf;
      case arm64_fpcr_rmode_rm:
        return PpcRoundingMode::kTowardNegInf;
      default:
        return PpcRoundingMode::kNearest;
    }
  }

  // Computes target ARM64 FPCR configuration for scalar PPC64 execution.
  // Preserves default-NaN (DN=1) to match Xenon quiet-NaN propagation, disables FP exception traps,
  // sets RMode from FPSCR[30:31], and enables FZ only when FPSCR[NI] is set.
  [[nodiscard]] static constexpr std::uint64_t ComputeHostScalarFpcr(
      std::uint32_t ppc_fpscr, std::uint64_t current_fpcr = 0ULL) noexcept {
    constexpr std::uint64_t managed_mask = arm64_fpcr_rmode_mask | arm64_fpcr_fz_bit |
                                           arm64_fpcr_dn_bit | arm64_fpcr_trap_mask |
                                           arm64_fpcr_ah_bit | arm64_fpcr_fiz_bit;
    std::uint64_t next = current_fpcr & ~managed_mask;
    next |= RoundingModeToArm64Fpcr(static_cast<PpcRoundingMode>(ppc_fpscr & fpscr_rn_mask));
    next |= arm64_fpcr_dn_bit;
    if ((ppc_fpscr & fpscr_ni_mask) != 0U) {
      next |= arm64_fpcr_fz_bit;
    }
    return next;
  }

  // Computes target ARM64 FPCR configuration for VMX128 vector execution.
  // VMX128 always rounds to nearest even with traps disabled and default-NaN enabled.
  // When VSCR.NJ (Non-Java) is set:
  //   - Enables FZ (flush outputs to zero) and DN (default NaN).
  //   - When FEAT_AFP is supported and enabled, also sets FPCR.AH and FPCR.FIZ so denormal inputs
  //     and alternate NaN/min/max rules match VMX128 without clobbering scalar IEEE semantics.
  //   - On M3 (Apple9) without FEAT_AFP, falls back cleanly to FZ | DN.
  [[nodiscard]] static constexpr std::uint64_t ComputeHostVmxFpcr(
      std::uint32_t ppc_vscr, bool use_feat_afp, std::uint64_t current_fpcr = 0ULL) noexcept {
    constexpr std::uint64_t managed_mask = arm64_fpcr_rmode_mask | arm64_fpcr_fz_bit |
                                           arm64_fpcr_dn_bit | arm64_fpcr_trap_mask |
                                           arm64_fpcr_ah_bit | arm64_fpcr_fiz_bit;
    std::uint64_t next = current_fpcr & ~managed_mask;
    next |= arm64_fpcr_rmode_rn | arm64_fpcr_dn_bit;
    if ((ppc_vscr & vscr_non_java_mask) != 0U) {
      next |= arm64_fpcr_fz_bit;
      if (use_feat_afp) {
        next |= arm64_fpcr_ah_bit | arm64_fpcr_fiz_bit;
      }
    }
    return next;
  }

  // Direct ARM64 FPCR system register accessors (mrs/msr fpcr).
  [[nodiscard]] static std::uint64_t ReadHostFpcr() noexcept;
  static void WriteHostFpcr(std::uint64_t fpcr) noexcept;

  // Cached runtime detection of Apple Silicon FEAT_AFP (hw.optional.arm.FEAT_AFP).
  [[nodiscard]] static bool HostSupportsFeatAfp() noexcept;

  // Initializes the current thread's ARM64 FPCR for scalar PPC64 execution.
  void InitHost() const noexcept;
  static void InitHost(std::uint32_t ppc_fpscr) noexcept;
};

// RAII scope guard that enters VMX128 floating-point mode (honoring VSCR.NJ and runtime-detected
// FEAT_AFP FPCR.AH/FIZ with a clean FZ/DN fallback on M3 Apple9) and restores the previous scalar
// IEEE FPCR unconditionally on scope exit.
class ScopedVmxFpcr {
 public:
  explicit ScopedVmxFpcr(std::uint32_t vscr = vscr_non_java_mask) noexcept;
  ScopedVmxFpcr(std::uint32_t vscr, bool force_disable_afp) noexcept;
  ~ScopedVmxFpcr() noexcept;

  ScopedVmxFpcr(const ScopedVmxFpcr&) = delete;
  ScopedVmxFpcr& operator=(const ScopedVmxFpcr&) = delete;
  ScopedVmxFpcr(ScopedVmxFpcr&&) = delete;
  ScopedVmxFpcr& operator=(ScopedVmxFpcr&&) = delete;

  [[nodiscard]] std::uint64_t saved_fpcr() const noexcept { return saved_fpcr_; }
  [[nodiscard]] std::uint64_t active_fpcr() const noexcept { return active_fpcr_; }
  [[nodiscard]] bool used_feat_afp() const noexcept { return used_feat_afp_; }

 private:
  std::uint64_t saved_fpcr_ = 0U;
  std::uint64_t active_fpcr_ = 0U;
  bool used_feat_afp_ = false;
};

}  // namespace xmetal::cpu::ppc
