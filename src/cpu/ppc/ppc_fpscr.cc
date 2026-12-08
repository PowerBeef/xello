// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/ppc/ppc_fpscr.h"

#include "xello/base/host_telemetry.h"

namespace xello::cpu::ppc {

std::uint64_t PPCFPSCR::ReadHostFpcr() noexcept {
  std::uint64_t fpcr = 0U;
#if defined(__aarch64__) || defined(_M_ARM64)
  asm volatile("mrs %0, fpcr" : "=r"(fpcr));
#endif
  return fpcr;
}

void PPCFPSCR::WriteHostFpcr(std::uint64_t fpcr) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
  asm volatile("msr fpcr, %0" : : "r"(fpcr));
#else
  (void)fpcr;
#endif
}

bool PPCFPSCR::HostSupportsFeatAfp() noexcept {
  static const bool supported = xello::base::QueryHostTelemetry().has_feat_afp;
  return supported;
}

void PPCFPSCR::InitHost() const noexcept {
  InitHost(value);
}

void PPCFPSCR::InitHost(std::uint32_t ppc_fpscr) noexcept {
  const std::uint64_t current = ReadHostFpcr();
  if ((ppc_fpscr & (fpscr_rn_mask | fpscr_ni_mask)) == 0U) [[likely]] {
    constexpr std::uint64_t k_managed_mask = arm64_fpcr_rmode_mask | arm64_fpcr_fz_bit |
                                             arm64_fpcr_dn_bit | arm64_fpcr_trap_mask |
                                             arm64_fpcr_ah_bit | arm64_fpcr_fiz_bit;
    const std::uint64_t target = (current & ~k_managed_mask) | arm64_fpcr_dn_bit;
    if (target != current) {
      WriteHostFpcr(target);
    }
    return;
  }
  const std::uint64_t target = ComputeHostScalarFpcr(ppc_fpscr, current);
  if (target != current) {
    WriteHostFpcr(target);
  }
}

ScopedVmxFpcr::ScopedVmxFpcr(std::uint32_t vscr) noexcept
    : ScopedVmxFpcr(vscr, /*force_disable_afp=*/false) {}

ScopedVmxFpcr::ScopedVmxFpcr(std::uint32_t vscr, bool force_disable_afp) noexcept
    : saved_fpcr_(PPCFPSCR::ReadHostFpcr()),
      used_feat_afp_(!force_disable_afp && ((vscr & vscr_non_java_mask) != 0U) &&
                     PPCFPSCR::HostSupportsFeatAfp()) {
  active_fpcr_ = PPCFPSCR::ComputeHostVmxFpcr(vscr, used_feat_afp_, saved_fpcr_);
  if (active_fpcr_ != saved_fpcr_) {
    PPCFPSCR::WriteHostFpcr(active_fpcr_);
  }
}

ScopedVmxFpcr::~ScopedVmxFpcr() noexcept {
  if (active_fpcr_ != saved_fpcr_) {
    PPCFPSCR::WriteHostFpcr(saved_fpcr_);
  }
}

}  // namespace xello::cpu::ppc
