// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/base/endian.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace xmetal::kernel {
class KernelState;
}  // namespace xmetal::kernel

namespace xmetal::kernel::xbdm {

// Standard Xbox 360 XBDM (Xbox Debug Monitor) HRESULT codes.
// Note: XBDM_NOERR = 0x02DA0000 (facility 0x2DA, severity 0 = SUCCEEDED).
inline constexpr std::uint32_t xbdm_noerr = 0x02DA0000U;
inline constexpr std::uint32_t xbdm_undefined = 0x82DA0000U;
inline constexpr std::uint32_t xbdm_not_supported = 0x82DA000EU;
inline constexpr std::uint32_t xbdm_invalid_arg = 0x82DA0013U;

// Guest-visible big-endian DM_XBE structure populated by DmGetXbeInfo.
struct GuestDmXbeInfo {
  char launch_path[256];
  base::be<std::uint32_t> timestamp;
  base::be<std::uint32_t> checksum;
  base::be<std::uint32_t> stack_size;
};
static_assert(sizeof(GuestDmXbeInfo) == 0x10CU);
static_assert(std::is_standard_layout_v<GuestDmXbeInfo>);
static_assert(std::is_trivially_copyable_v<GuestDmXbeInfo>);

// Registers safe devkit telemetry/no-op xbdm.xex HLE ordinals on `ks`.
// Returns the number of registered xbdm.xex ordinals.
std::size_t RegisterXbdmExports(KernelState& ks);

}  // namespace xmetal::kernel::xbdm
