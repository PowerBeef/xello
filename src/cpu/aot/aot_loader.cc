// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/cpu/aot/aot_loader.h"

#include "xmetal/base/bit_ops.h"
#include "xmetal/base/clock.h"
#include "xmetal/base/logging.h"
#include "xmetal/cpu/a64/a64_reservation.h"
#include "xmetal/cpu/hir/hir_types.h"
#include "xmetal/cpu/ppc/ppc_fpscr.h"
#include "xmetal/memory/memory.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#include <queue>
#include <sys/mman.h>
#include <unordered_set>

namespace xmetal::cpu::aot {

namespace {

// ============================================================================
// Relocatable C++ Runtime Helpers (ASLR-safe via kRelocHelperAddr)
// ============================================================================

[[nodiscard]] std::uint16_t Float32ToFloat16Bits(float v) noexcept {
  const auto f = static_cast<__fp16>(v);
  return std::bit_cast<std::uint16_t>(f);
}

[[nodiscard]] float Float16BitsToFloat32(std::uint16_t h) noexcept {
  const auto f = std::bit_cast<__fp16>(h);
  return static_cast<float>(f);
}

[[nodiscard]] std::uint8_t ClampUnorm8FromFloat(float f) noexcept {
  const auto bits = std::bit_cast<std::uint32_t>(f);
  if ((bits & 0xFFC00000U) == 0x40400000U) {
    return static_cast<std::uint8_t>(bits & 0xFFU);
  }
  if (std::isnan(f) || f <= 0.0F) {
    return 0U;
  }
  if (f >= 1.0F) {
    return 255U;
  }
  return static_cast<std::uint8_t>(std::lround(f * 255.0F));
}

[[nodiscard]] std::uint32_t ClampBitsUnsigned(float f, std::uint32_t bit_width) noexcept {
  const std::uint32_t mask = (1U << bit_width) - 1U;
  const auto bits = std::bit_cast<std::uint32_t>(f);
  if ((bits & 0xFFC00000U) == 0x40400000U) {
    return bits & mask;
  }
  if (std::isnan(f) || f <= 0.0F) {
    return 0U;
  }
  const auto max_f = static_cast<float>(mask);
  if (f >= max_f) {
    return mask;
  }
  return static_cast<std::uint32_t>(std::lround(f)) & mask;
}

[[nodiscard]] std::uint32_t ClampBitsSigned(float f, std::uint32_t bit_width) noexcept {
  const std::uint32_t mask = (1U << bit_width) - 1U;
  const auto bits = std::bit_cast<std::uint32_t>(f);
  if ((bits & 0xFFC00000U) == 0x40400000U) {
    return bits & mask;
  }
  const std::uint32_t half = 1U << (bit_width - 1U);
  const auto min_v = -static_cast<std::int32_t>(half);
  const auto max_v = static_cast<std::int32_t>(half - 1U);
  if (std::isnan(f)) {
    return static_cast<std::uint32_t>(min_v) & mask;
  }
  const std::int32_t clamped =
      std::clamp<std::int32_t>(static_cast<std::int32_t>(std::lround(f)), min_v, max_v);
  return static_cast<std::uint32_t>(clamped) & mask;
}

[[nodiscard]] std::int32_t SignExtendBits(std::uint32_t raw, std::uint32_t bit_width) noexcept {
  const std::uint32_t sign_bit = 1U << (bit_width - 1U);
  const std::uint32_t mask = (1U << bit_width) - 1U;
  const std::uint32_t masked = raw & mask;
  return ((masked & sign_bit) != 0U) ? static_cast<std::int32_t>(masked | ~mask)
                                     : static_cast<std::int32_t>(masked);
}

extern "C" std::uint32_t XMetalAotMmioRead32(void* backend_ptr, std::uint32_t guest_addr) noexcept {
  auto* backend = static_cast<a64::A64Backend*>(backend_ptr);
  if (backend == nullptr || backend->memory() == nullptr) {
    return 0U;
  }
  std::uint32_t value = 0U;
  if (backend->memory()->mmio_registry().Read32(guest_addr, &value)) {
    return value;
  }
  return backend->memory()->Read<std::uint32_t>(guest_addr);
}

extern "C" void XMetalAotMmioWrite32(void* backend_ptr, std::uint32_t guest_addr,
                                     std::uint32_t host_value) noexcept {
  auto* backend = static_cast<a64::A64Backend*>(backend_ptr);
  if (backend == nullptr || backend->memory() == nullptr) {
    return;
  }
  if (backend->memory()->mmio_registry().Write32(guest_addr, host_value)) {
    return;
  }
  backend->memory()->Write<std::uint32_t>(guest_addr, host_value);
}

extern "C" void XMetalAotTrapFallback(void* /*backend_ptr*/, ppc::PPCContext* /*ctx*/,
                                      std::uint32_t /*trap_code*/) noexcept {}

extern "C" std::uint64_t XMetalAotLoadClock() noexcept {
  return base::QueryGuestTickCount();
}

extern "C" void XMetalAotVecLog2(const ppc::PPCContext* ctx, const hir::Vec128* src,
                                 hir::Vec128* dst, std::uint32_t use_afp) noexcept {
  const ppc::ScopedVmxFpcr guard(ctx->vscr, use_afp == 0U);
  const auto in = src->AsF32();
  *dst = hir::Vec128::FromF32(std::log2f(in[0]), std::log2f(in[1]), std::log2f(in[2]),
                              std::log2f(in[3]));
}

extern "C" void XMetalAotVecExp2(const ppc::PPCContext* ctx, const hir::Vec128* src,
                                 hir::Vec128* dst, std::uint32_t use_afp) noexcept {
  const ppc::ScopedVmxFpcr guard(ctx->vscr, use_afp == 0U);
  const auto in = src->AsF32();
  *dst = hir::Vec128::FromF32(std::exp2f(in[0]), std::exp2f(in[1]), std::exp2f(in[2]),
                              std::exp2f(in[3]));
}

extern "C" void XMetalAotVecShift128(const hir::Vec128* src, hir::Vec128* dst,
                                     std::uint32_t shift_amount, std::uint32_t dir,
                                     std::uint32_t is_bit_mode) noexcept {
  // Raw host u8[0..15] little-endian 128-bit order matching Tier-1 A64Emitter:
  //   dir: 0 = left, 1 = logical right, 2 = arithmetic right.
  const auto bytes = src->AsU8();
  std::array<std::uint8_t, 16> out{};
  if (is_bit_mode == 0U) {
    if (shift_amount < 16U) {
      if (dir == 0U) {
        for (std::uint32_t i = shift_amount; i < 16U; ++i) {
          out[i] = bytes[i - shift_amount];
        }
      } else {
        const std::uint8_t fill = (dir == 2U && (bytes[15] & 0x80U) != 0U) ? 0xFFU : 0x00U;
        out.fill(fill);
        for (std::uint32_t i = 0U; i < 16U - shift_amount; ++i) {
          out[i] = bytes[i + shift_amount];
        }
      }
    } else if (dir == 2U && (bytes[15] & 0x80U) != 0U) {
      out.fill(0xFFU);
    }
    *dst = hir::Vec128::FromBytes(out);
    return;
  }

  unsigned __int128 val = 0U;
  std::memcpy(&val, bytes.data(), sizeof(val));
  unsigned __int128 res = 0U;
  if (shift_amount < 128U) {
    if (dir == 0U) {
      res = val << shift_amount;
    } else if (dir == 1U) {
      res = val >> shift_amount;
    } else {
      const bool neg = (bytes[15] & 0x80U) != 0U;
      res = val >> shift_amount;
      if (neg && shift_amount > 0U) {
        const unsigned __int128 fill = (~static_cast<unsigned __int128>(0U))
                                       << (128U - shift_amount);
        res |= fill;
      }
    }
  } else if (dir == 2U && (bytes[15] & 0x80U) != 0U) {
    res = ~static_cast<unsigned __int128>(0U);
  }
  std::memcpy(out.data(), &res, sizeof(res));
  *dst = hir::Vec128::FromBytes(out);
}

extern "C" void XMetalAotVecPackD3d(const ppc::PPCContext* ctx, const hir::Vec128* src1,
                                    const hir::Vec128* /*src2*/, hir::Vec128* dst,
                                    std::uint32_t pack_type_raw, std::uint32_t use_afp) noexcept {
  const ppc::ScopedVmxFpcr guard(ctx->vscr, use_afp == 0U);
  const auto pack_type = static_cast<hir::PackType>(pack_type_raw);
  const auto in_f = src1->AsF32();
  const auto in_i = src1->AsI32();
  std::array<std::uint32_t, 4> out{};

  switch (pack_type) {
    case hir::PackType::kD3dColor: {
      const std::uint8_t r = ClampUnorm8FromFloat(in_f[0]);
      const std::uint8_t g = ClampUnorm8FromFloat(in_f[1]);
      const std::uint8_t b = ClampUnorm8FromFloat(in_f[2]);
      const std::uint8_t a = ClampUnorm8FromFloat(in_f[3]);
      out[0] = (static_cast<std::uint32_t>(a) << 24U) | (static_cast<std::uint32_t>(r) << 16U) |
               (static_cast<std::uint32_t>(g) << 8U) | static_cast<std::uint32_t>(b);
      break;
    }
    case hir::PackType::kFloat16_2: {
      const std::uint16_t h0 = Float32ToFloat16Bits(in_f[0]);
      const std::uint16_t h1 = Float32ToFloat16Bits(in_f[1]);
      out[0] = static_cast<std::uint32_t>(h0) | (static_cast<std::uint32_t>(h1) << 16U);
      break;
    }
    case hir::PackType::kUint2101010: {
      const std::uint32_t x = ClampBitsUnsigned(in_f[0], 10U);
      const std::uint32_t y = ClampBitsUnsigned(in_f[1], 10U);
      const std::uint32_t z = ClampBitsUnsigned(in_f[2], 10U);
      const std::uint32_t w = ClampBitsUnsigned(in_f[3], 2U);
      out[0] = x | (y << 10U) | (z << 20U) | (w << 30U);
      break;
    }
    case hir::PackType::kSint2101010: {
      const std::uint32_t x = ClampBitsSigned(in_f[0], 10U);
      const std::uint32_t y = ClampBitsSigned(in_f[1], 10U);
      const std::uint32_t z = ClampBitsSigned(in_f[2], 10U);
      const std::uint32_t w = ClampBitsSigned(in_f[3], 2U);
      out[0] = x | (y << 10U) | (z << 20U) | (w << 30U);
      break;
    }
    case hir::PackType::kShort2: {
      const auto s0 = static_cast<std::uint16_t>(ClampBitsSigned(in_f[0], 16U));
      const auto s1 = static_cast<std::uint16_t>(ClampBitsSigned(in_f[1], 16U));
      out[0] = static_cast<std::uint32_t>(s0) | (static_cast<std::uint32_t>(s1) << 16U);
      break;
    }
    case hir::PackType::kShort4: {
      const auto s0 = static_cast<std::uint16_t>(ClampBitsSigned(in_f[0], 16U));
      const auto s1 = static_cast<std::uint16_t>(ClampBitsSigned(in_f[1], 16U));
      const auto s2 = static_cast<std::uint16_t>(ClampBitsSigned(in_f[2], 16U));
      const auto s3 = static_cast<std::uint16_t>(ClampBitsSigned(in_f[3], 16U));
      out[0] = static_cast<std::uint32_t>(s0) | (static_cast<std::uint32_t>(s1) << 16U);
      out[1] = static_cast<std::uint32_t>(s2) | (static_cast<std::uint32_t>(s3) << 16U);
      break;
    }
    case hir::PackType::kUShort2: {
      const auto u0 = static_cast<std::uint16_t>(ClampBitsUnsigned(in_f[0], 16U));
      const auto u1 = static_cast<std::uint16_t>(ClampBitsUnsigned(in_f[1], 16U));
      out[0] = static_cast<std::uint32_t>(u0) | (static_cast<std::uint32_t>(u1) << 16U);
      break;
    }
    case hir::PackType::kUShort4: {
      const auto u0 = static_cast<std::uint16_t>(ClampBitsUnsigned(in_f[0], 16U));
      const auto u1 = static_cast<std::uint16_t>(ClampBitsUnsigned(in_f[1], 16U));
      const auto u2 = static_cast<std::uint16_t>(ClampBitsUnsigned(in_f[2], 16U));
      const auto u3 = static_cast<std::uint16_t>(ClampBitsUnsigned(in_f[3], 16U));
      out[0] = static_cast<std::uint32_t>(u0) | (static_cast<std::uint32_t>(u1) << 16U);
      out[1] = static_cast<std::uint32_t>(u2) | (static_cast<std::uint32_t>(u3) << 16U);
      break;
    }
    default: {
      out = {static_cast<std::uint32_t>(in_i[0]), static_cast<std::uint32_t>(in_i[1]),
             static_cast<std::uint32_t>(in_i[2]), static_cast<std::uint32_t>(in_i[3])};
      break;
    }
  }
  *dst = hir::Vec128::FromU32(out[0], out[1], out[2], out[3]);
}

extern "C" void XMetalAotVecUnpackD3d(const ppc::PPCContext* ctx, const hir::Vec128* src,
                                      hir::Vec128* dst, std::uint32_t pack_type_raw,
                                      std::uint32_t use_afp) noexcept {
  const ppc::ScopedVmxFpcr guard(ctx->vscr, use_afp == 0U);
  const auto pack_type = static_cast<hir::PackType>(pack_type_raw);
  const auto in_u = src->AsU32();
  const std::uint32_t w0 = in_u[0];
  const std::uint32_t w1 = in_u[1];

  switch (pack_type) {
    case hir::PackType::kD3dColor: {
      const float r = static_cast<float>((w0 >> 16U) & 0xFFU) / 255.0F;
      const float g = static_cast<float>((w0 >> 8U) & 0xFFU) / 255.0F;
      const float b = static_cast<float>(w0 & 0xFFU) / 255.0F;
      const float a = static_cast<float>((w0 >> 24U) & 0xFFU) / 255.0F;
      *dst = hir::Vec128::FromF32(r, g, b, a);
      break;
    }
    case hir::PackType::kFloat16_2: {
      const float f0 = Float16BitsToFloat32(static_cast<std::uint16_t>(w0 & 0xFFFFU));
      const float f1 = Float16BitsToFloat32(static_cast<std::uint16_t>((w0 >> 16U) & 0xFFFFU));
      *dst = hir::Vec128::FromF32(f0, f1, 0.0F, 1.0F);
      break;
    }
    case hir::PackType::kUint2101010: {
      const auto x = static_cast<float>(w0 & 0x3FFU);
      const auto y = static_cast<float>((w0 >> 10U) & 0x3FFU);
      const auto z = static_cast<float>((w0 >> 20U) & 0x3FFU);
      const auto w = static_cast<float>((w0 >> 30U) & 0x3U);
      *dst = hir::Vec128::FromF32(x, y, z, w);
      break;
    }
    case hir::PackType::kSint2101010: {
      const auto x = static_cast<float>(SignExtendBits(w0 & 0x3FFU, 10U));
      const auto y = static_cast<float>(SignExtendBits((w0 >> 10U) & 0x3FFU, 10U));
      const auto z = static_cast<float>(SignExtendBits((w0 >> 20U) & 0x3FFU, 10U));
      const auto w = static_cast<float>(SignExtendBits((w0 >> 30U) & 0x3U, 2U));
      *dst = hir::Vec128::FromF32(x, y, z, w);
      break;
    }
    case hir::PackType::kShort2: {
      const auto s0 = static_cast<float>(static_cast<std::int16_t>(w0 & 0xFFFFU));
      const auto s1 = static_cast<float>(static_cast<std::int16_t>((w0 >> 16U) & 0xFFFFU));
      *dst = hir::Vec128::FromF32(s0, s1, 0.0F, 1.0F);
      break;
    }
    case hir::PackType::kShort4: {
      const auto s0 = static_cast<float>(static_cast<std::int16_t>(w0 & 0xFFFFU));
      const auto s1 = static_cast<float>(static_cast<std::int16_t>((w0 >> 16U) & 0xFFFFU));
      const auto s2 = static_cast<float>(static_cast<std::int16_t>(w1 & 0xFFFFU));
      const auto s3 = static_cast<float>(static_cast<std::int16_t>((w1 >> 16U) & 0xFFFFU));
      *dst = hir::Vec128::FromF32(s0, s1, s2, s3);
      break;
    }
    case hir::PackType::kUShort2: {
      const auto u0 = static_cast<float>(static_cast<std::uint16_t>(w0 & 0xFFFFU));
      const auto u1 = static_cast<float>(static_cast<std::uint16_t>((w0 >> 16U) & 0xFFFFU));
      *dst = hir::Vec128::FromF32(u0, u1, 0.0F, 1.0F);
      break;
    }
    case hir::PackType::kUShort4: {
      const auto u0 = static_cast<float>(static_cast<std::uint16_t>(w0 & 0xFFFFU));
      const auto u1 = static_cast<float>(static_cast<std::uint16_t>((w0 >> 16U) & 0xFFFFU));
      const auto u2 = static_cast<float>(static_cast<std::uint16_t>(w1 & 0xFFFFU));
      const auto u3 = static_cast<float>(static_cast<std::uint16_t>((w1 >> 16U) & 0xFFFFU));
      *dst = hir::Vec128::FromF32(u0, u1, u2, u3);
      break;
    }
    default:
      *dst = *src;
      break;
  }
}

// ============================================================================
// ARM64 Relocation Patching Helpers
// ============================================================================

inline constexpr std::uint32_t k_arm64_bti_jc = 0xD50324DFU;
inline constexpr std::uint32_t k_arm64_nop = 0xD503201FU;
inline constexpr std::size_t k_veneer_words = 8U;  // 32 bytes (16-byte aligned).

void PatchMov64(std::uint32_t* words, std::uint8_t reg_idx, std::uint64_t value) noexcept {
  const std::uint32_t rd = static_cast<std::uint32_t>(reg_idx) & 0x1FU;
  const auto imm0 = static_cast<std::uint32_t>((value >> 0U) & 0xFFFFU);
  const auto imm1 = static_cast<std::uint32_t>((value >> 16U) & 0xFFFFU);
  const auto imm2 = static_cast<std::uint32_t>((value >> 32U) & 0xFFFFU);
  const auto imm3 = static_cast<std::uint32_t>((value >> 48U) & 0xFFFFU);
  words[0] = 0xD2800000U | (imm0 << 5U) | rd;  // MOVZ Xd, #imm0, LSL #0
  words[1] = 0xF2A00000U | (imm1 << 5U) | rd;  // MOVK Xd, #imm1, LSL #16
  words[2] = 0xF2C00000U | (imm2 << 5U) | rd;  // MOVK Xd, #imm2, LSL #32
  words[3] = 0xF2E00000U | (imm3 << 5U) | rd;  // MOVK Xd, #imm3, LSL #48
}

void EmitResolveVeneer(std::uint32_t* words, std::uint32_t target_guest_addr,
                       std::uintptr_t resolve_thunk_addr) noexcept {
  const std::uint32_t lo16 = target_guest_addr & 0xFFFFU;
  const std::uint32_t hi16 = (target_guest_addr >> 16U) & 0xFFFFU;
  words[0] = k_arm64_bti_jc;
  words[1] = 0x52800000U | (lo16 << 5U) | 16U;  // MOVZ W16, #lo16
  words[2] = 0x72A00000U | (hi16 << 5U) | 16U;  // MOVK W16, #hi16, LSL #16
  PatchMov64(words + 3U, 17U, static_cast<std::uint64_t>(resolve_thunk_addr));
  words[7] = 0xD61F0000U | (17U << 5U);  // BR X17 (tail into ResolveFunctionThunk)
}

}  // namespace

AotRuntimeSymbols AotRuntimeSymbols::FromBackend(a64::A64Backend& backend) noexcept {
  AotRuntimeSymbols syms{};
  syms.backend_ptr = &backend;
  syms.reservation_table = &backend.reservation_table();
  syms.guest_to_host_thunk = backend.guest_to_host_thunk();
  syms.resolve_function_thunk = backend.resolve_function_thunk();
  syms.mmio_read32_fn = &XMetalAotMmioRead32;
  syms.mmio_write32_fn = &XMetalAotMmioWrite32;
  syms.trap_dispatch_fn = &XMetalAotTrapFallback;
  return syms;
}

std::uintptr_t AotRuntimeSymbols::ResolveHelper(AotHelperId helper_id) const noexcept {
  switch (helper_id) {
    case AotHelperId::kBackendPtr:
      return reinterpret_cast<std::uintptr_t>(backend_ptr);
    case AotHelperId::kReservationTable:
      return reinterpret_cast<std::uintptr_t>(reservation_table);
    case AotHelperId::kMmioRead32Fn:
      return reinterpret_cast<std::uintptr_t>(mmio_read32_fn != nullptr ? mmio_read32_fn
                                                                        : &XMetalAotMmioRead32);
    case AotHelperId::kMmioWrite32Fn:
      return reinterpret_cast<std::uintptr_t>(mmio_write32_fn != nullptr ? mmio_write32_fn
                                                                         : &XMetalAotMmioWrite32);
    case AotHelperId::kTrapDispatchFn:
      return reinterpret_cast<std::uintptr_t>(trap_dispatch_fn != nullptr ? trap_dispatch_fn
                                                                          : &XMetalAotTrapFallback);
    case AotHelperId::kReserveLoad32Fn:
      return reinterpret_cast<std::uintptr_t>(&a64::XMetalA64ReserveLoad32);
    case AotHelperId::kReserveLoad64Fn:
      return reinterpret_cast<std::uintptr_t>(&a64::XMetalA64ReserveLoad64);
    case AotHelperId::kReserveStore32Fn:
      return reinterpret_cast<std::uintptr_t>(&a64::XMetalA64ReserveStore32);
    case AotHelperId::kReserveStore64Fn:
      return reinterpret_cast<std::uintptr_t>(&a64::XMetalA64ReserveStore64);
    case AotHelperId::kLoadClockFn:
      return reinterpret_cast<std::uintptr_t>(&XMetalAotLoadClock);
    case AotHelperId::kVecLog2Fn:
      return reinterpret_cast<std::uintptr_t>(&XMetalAotVecLog2);
    case AotHelperId::kVecExp2Fn:
      return reinterpret_cast<std::uintptr_t>(&XMetalAotVecExp2);
    case AotHelperId::kVecShift128Fn:
      return reinterpret_cast<std::uintptr_t>(&XMetalAotVecShift128);
    case AotHelperId::kVecPackD3dFn:
      return reinterpret_cast<std::uintptr_t>(&XMetalAotVecPackD3d);
    case AotHelperId::kVecUnpackD3dFn:
      return reinterpret_cast<std::uintptr_t>(&XMetalAotVecUnpackD3d);
    case AotHelperId::kCount:
      break;
  }
  return 0U;
}

AotLoader::~AotLoader() {
  Unload();
}

AotLoadResult AotLoader::LoadWarmCache(
    const std::filesystem::path& path, const std::array<std::uint8_t, 32>& expected_xex_sha256,
    std::uint64_t expected_cpu_mask, const AotRuntimeSymbols& symbols,
    a64::A64CodeCache& code_cache, memory::ShadowPageTable* shadow_table,
    a64::JitSymbolTable* symbol_table, bool verify_xex_sha256, bool verify_cpu_mask) {
  const auto t_start = std::chrono::steady_clock::now();

  AotArchive archive{};
  const AotFormatStatus status = ReadArchiveFromFile(path, expected_xex_sha256, expected_cpu_mask,
                                                     archive, verify_xex_sha256, verify_cpu_mask);
  if (status != AotFormatStatus::kOk) {
    AotLoadResult failed{};
    failed.ok = false;
    failed.format_status = status;
    failed.error = "Failed to load .xmaot archive: " + std::string(AotFormatStatusName(status));
    return failed;
  }

  AotLoadResult result = LoadArchive(archive, symbols, code_cache, shadow_table, symbol_table);
  const auto t_end = std::chrono::steady_clock::now();
  result.warm_load_ms =
      static_cast<double>(
          std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_start).count()) /
      1000.0;
  last_warm_load_ms_ = result.warm_load_ms;
  return result;
}

AotLoadResult AotLoader::LoadArchive(const AotArchive& archive, const AotRuntimeSymbols& symbols,
                                     a64::A64CodeCache& code_cache,
                                     memory::ShadowPageTable* shadow_table,
                                     a64::JitSymbolTable* symbol_table) {
  const auto t_start = std::chrono::steady_clock::now();
  AotLoadResult result{};

  if (!code_cache.IsInitialized()) {
    result.error = "A64CodeCache is not initialized";
    return result;
  }
  if (::pthread_jit_write_protect_supported_np() != 1) {
    result.error = "Apple Silicon pthread_jit_write_protect_np is required for MAP_JIT AOT";
    return result;
  }
  if (archive.functions.empty()) {
    result.ok = true;
    result.format_status = AotFormatStatus::kOk;
    result.warm_boot_wx_toggles = 0U;
    result.gameplay_wx_toggles = 0U;
    return result;
  }

  // 1. Lay out all functions (16-byte / 4-word aligned) and external-target resolve veneers in
  //    plain RAM before allocating or touching MAP_JIT.
  std::unordered_map<std::uint32_t, std::size_t> func_word_offsets;
  func_word_offsets.reserve(archive.functions.size());

  std::size_t total_words = 0U;
  for (const auto& fn : archive.functions) {
    if (fn.guest_addr == 0U || fn.code_words.empty()) {
      result.format_status = AotFormatStatus::kCorruptPayload;
      result.error = "AOT archive contains empty function or zero guest address";
      return result;
    }
    if (!func_word_offsets.emplace(fn.guest_addr, total_words).second) {
      result.format_status = AotFormatStatus::kCorruptPayload;
      result.error = "Duplicate guest function entry in AOT archive";
      return result;
    }
    total_words += base::AlignUp(fn.code_words.size(), std::size_t{4});
  }

  // Discover any direct AOT branch targets absent from this archive -> allocate 8-word veneers.
  std::unordered_map<std::uint32_t, std::size_t> veneer_word_offsets;
  for (const auto& fn : archive.functions) {
    for (const auto& reloc : fn.relocations) {
      if (reloc.kind == AotRelocKind::kRelocDirectAotTarget) {
        const auto target_addr = static_cast<std::uint32_t>(reloc.target);
        if (!func_word_offsets.contains(target_addr) &&
            !veneer_word_offsets.contains(target_addr)) {
          veneer_word_offsets.emplace(target_addr, total_words);
          total_words += k_veneer_words;
        }
      }
    }
  }

  const std::size_t total_code_bytes = total_words * sizeof(std::uint32_t);
  if (total_code_bytes > a64::max_jit_pool_bytes) {
    result.error = "AOT archive exceeds 128 MiB single MAP_JIT arena limit";
    return result;
  }

  // 2. Stage code and apply EVERY relocation in plain RAM first.
  std::vector<std::uint32_t> staged_words(total_words, k_arm64_nop);
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> direct_callers;
  std::size_t relocations_applied = 0U;

  for (const auto& fn : archive.functions) {
    const std::size_t fn_word_base = func_word_offsets.at(fn.guest_addr);
    std::memcpy(staged_words.data() + fn_word_base, fn.code_words.data(),
                fn.code_words.size() * sizeof(std::uint32_t));

    for (const auto& reloc : fn.relocations) {
      if (reloc.kind == AotRelocKind::kRelocDirectAotTarget) {
        if (reloc.code_word_offset >= fn.code_words.size()) {
          result.format_status = AotFormatStatus::kCorruptPayload;
          result.error = "Out-of-bounds direct-target relocation offset";
          return result;
        }
        const auto target_guest = static_cast<std::uint32_t>(reloc.target);
        std::size_t target_word = 0U;
        if (const auto it = func_word_offsets.find(target_guest); it != func_word_offsets.end()) {
          target_word = it->second;
          if (target_guest != fn.guest_addr) {
            direct_callers[target_guest].push_back(fn.guest_addr);
          }
        } else {
          target_word = veneer_word_offsets.at(target_guest);
        }
        const std::size_t site_word = fn_word_base + reloc.code_word_offset;
        const std::int64_t delta =
            static_cast<std::int64_t>(target_word) - static_cast<std::int64_t>(site_word);
        constexpr std::int64_t k_max_rel26_words = 33554432LL;  // +/- 2^25 words (+/- 128 MiB)
        if (delta < -k_max_rel26_words || delta >= k_max_rel26_words) {
          result.error = "Direct AOT branch target out of +/-128 MiB ARM64 BL/B range";
          return result;
        }
        const std::uint32_t opcode = (reloc.reg_index != 0U) ? 0x14000000U : 0x94000000U;
        staged_words[site_word] = opcode | (static_cast<std::uint32_t>(delta) & 0x03FFFFFFU);
        ++relocations_applied;
      } else {
        if (reloc.code_word_offset + 4U > fn.code_words.size() || reloc.reg_index >= 31U ||
            reloc.reg_index == 18U) {
          result.format_status = AotFormatStatus::kCorruptPayload;
          result.error = "Invalid MOV64 relocation offset or register";
          return result;
        }
        std::uintptr_t target_ptr = 0U;
        if (reloc.kind == AotRelocKind::kRelocCallExtern) {
          target_ptr = reinterpret_cast<std::uintptr_t>(symbols.guest_to_host_thunk);
        } else if (reloc.kind == AotRelocKind::kRelocResolveThunk) {
          target_ptr = reinterpret_cast<std::uintptr_t>(symbols.resolve_function_thunk);
        } else {
          if (reloc.target >= static_cast<std::uint64_t>(AotHelperId::kCount)) {
            result.format_status = AotFormatStatus::kCorruptPayload;
            result.error = "Unknown AotHelperId in relocation record";
            return result;
          }
          target_ptr = symbols.ResolveHelper(static_cast<AotHelperId>(reloc.target));
        }
        PatchMov64(staged_words.data() + fn_word_base + reloc.code_word_offset, reloc.reg_index,
                   static_cast<std::uint64_t>(target_ptr));
        ++relocations_applied;
      }
    }
  }

  // Emit resolve veneers for targets absent from this archive.
  const auto resolve_thunk_addr = reinterpret_cast<std::uintptr_t>(symbols.resolve_function_thunk);
  for (const auto& [target_guest, veneer_word] : veneer_word_offsets) {
    EmitResolveVeneer(staged_words.data() + veneer_word, target_guest, resolve_thunk_addr);
  }

  // 3. Audit ENTIRE relocated ARM64 image BEFORE committing into MAP_JIT (ZERO x18, ZERO SME).
  const a64::CodeAuditReport audit = a64::AuditArm64Instructions(staged_words);
  result.audit_report = audit;
  if (!audit.IsClean()) {
    result.format_status = AotFormatStatus::kCorruptPayload;
    result.error = "Relocated AOT code failed ARM64 binary audit (x18 or SME detected)";
    return result;
  }

  // 4. Allocate a fresh anonymous MAP_JIT arena (NEVER mmap(PROT_EXEC) on cache file!).
  const std::size_t aligned_arena_bytes =
      base::AlignUp(std::max<std::size_t>(total_code_bytes, memory::host_page_size_16k),
                    static_cast<std::size_t>(memory::host_page_size_16k));

  void* new_arena = ::mmap(nullptr, aligned_arena_bytes, PROT_READ | PROT_WRITE | PROT_EXEC,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
  if (new_arena == MAP_FAILED) {
    result.error = "mmap(MAP_JIT) failed for Tier-2 AOT arena";
    return result;
  }

  // 5. SINGLE-SHOT W^X WINDOW:
  //    pthread_jit_write_protect_np(0) ONCE -> memcpy -> sys_icache_invalidate -> (1) PERMANENTLY!
  ::pthread_jit_write_protect_np(0);
  std::memcpy(new_arena, staged_words.data(), total_code_bytes);
  ::sys_icache_invalidate(new_arena, total_code_bytes);
  ::pthread_jit_write_protect_np(1);

  // Swap out any previous arena cleanly.
  Unload();
  arena_base_ = static_cast<std::uint8_t*>(new_arena);
  arena_size_ = aligned_arena_bytes;
  warm_boot_wx_toggles_.store(1ULL, std::memory_order_release);
  gameplay_wx_toggles_.store(0ULL, std::memory_order_release);

  // 6. Atomically publish all cached functions into indirection table, ShadowPageTable,
  //    JitSymbolTable, and 4 KiB SMC page index.
  {
    std::unique_lock lock(state_mutex_);
    loaded_functions_.reserve(archive.functions.size());
    direct_callers_of_ = std::move(direct_callers);

    for (const auto& fn : archive.functions) {
      const std::size_t word_off = func_word_offsets.at(fn.guest_addr);
      void* host_code = arena_base_ + (word_off * sizeof(std::uint32_t));
      const std::size_t code_bytes = fn.code_words.size() * sizeof(std::uint32_t);
      const std::uint32_t eff_guest_size = fn.guest_size > 0U ? fn.guest_size : 4U;

      // Build complete sorted unique 4 KiB page set covering this function.
      std::vector<std::uint32_t> pages = fn.covered_guest_pages;
      const std::uint32_t first_page = fn.guest_addr >> memory::guest_page_shift_4k;
      const std::uint32_t last_page =
          (fn.guest_addr + eff_guest_size - 1U) >> memory::guest_page_shift_4k;
      for (std::uint32_t p = first_page; p <= last_page; ++p) {
        pages.push_back(p);
      }
      std::ranges::sort(pages);
      const auto [u_first, u_last] = std::ranges::unique(pages);
      pages.erase(u_first, u_last);

      for (const std::uint32_t p : pages) {
        page_to_functions_[p].push_back(fn.guest_addr);
      }

      loaded_functions_.emplace(fn.guest_addr, LoadedFunctionInfo{
                                                   .guest_addr = fn.guest_addr,
                                                   .guest_size = eff_guest_size,
                                                   .host_code = host_code,
                                                   .host_code_bytes = code_bytes,
                                                   .covered_pages = std::move(pages),
                                                   .active = true,
                                               });

      code_cache.RegisterGuestEntry(fn.guest_addr, eff_guest_size, host_code, shadow_table);

      if (symbol_table != nullptr) {
        symbol_table->Register(a64::JitSymbolEntry{
            .host_pc_start = reinterpret_cast<std::uintptr_t>(host_code),
            .host_pc_end = reinterpret_cast<std::uintptr_t>(host_code) + code_bytes,
            .guest_addr = fn.guest_addr,
            .guest_size = eff_guest_size,
            .block_hash = fn.block_hash,
            .module_name = "aot",
        });
      }
    }
  }

  const auto t_end = std::chrono::steady_clock::now();
  const double elapsed_ms =
      static_cast<double>(
          std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_start).count()) /
      1000.0;
  last_warm_load_ms_ = elapsed_ms;

  result.ok = true;
  result.format_status = AotFormatStatus::kOk;
  result.loaded_function_count = archive.functions.size();
  result.total_code_bytes = total_code_bytes;
  result.relocations_applied = relocations_applied;
  result.veneer_count = veneer_word_offsets.size();
  result.warm_boot_wx_toggles = 1ULL;
  result.gameplay_wx_toggles = 0ULL;
  result.warm_load_ms = elapsed_ms;

  XMETAL_LOG_INFO(base::LogCategory::kJit,
                  "Loaded Tier-2 AOT arena: {} funcs, {} bytes, {} relocs, {} veneers in {:.2f} ms "
                  "(W^X toggles: warm=1, gameplay=0)",
                  result.loaded_function_count, result.total_code_bytes, result.relocations_applied,
                  result.veneer_count, result.warm_load_ms);
  return result;
}

void AotLoader::Unload() {
  {
    std::unique_lock lock(state_mutex_);
    loaded_functions_.clear();
    page_to_functions_.clear();
    direct_callers_of_.clear();
  }
  if (arena_base_ != nullptr && arena_size_ > 0U) {
    ::munmap(arena_base_, arena_size_);
    arena_base_ = nullptr;
    arena_size_ = 0U;
  }
}

std::size_t AotLoader::InvalidateGuestRange(std::uint32_t guest_addr, std::uint32_t size,
                                            a64::A64CodeCache& code_cache,
                                            memory::ShadowPageTable* shadow_table,
                                            a64::JitSymbolTable* symbol_table) {
  if (size == 0U || arena_base_ == nullptr) {
    return 0U;
  }

  const std::uint32_t first_page = guest_addr >> memory::guest_page_shift_4k;
  const std::uint64_t end_addr =
      std::min<std::uint64_t>(static_cast<std::uint64_t>(guest_addr) + size, 0x1'0000'0000ULL);
  const auto last_page =
      static_cast<std::uint32_t>((end_addr - 1ULL) >> memory::guest_page_shift_4k);

  std::unordered_set<std::uint32_t> affected_addrs;
  std::queue<std::uint32_t> worklist;

  {
    std::unique_lock lock(state_mutex_);
    for (std::uint32_t p = first_page; p <= last_page; ++p) {
      const auto it = page_to_functions_.find(p);
      if (it == page_to_functions_.end()) {
        continue;
      }
      for (const std::uint32_t fn_addr : it->second) {
        if (affected_addrs.insert(fn_addr).second) {
          worklist.push(fn_addr);
        }
      }
      page_to_functions_.erase(it);
    }

    // Transitively invalidate any AOT caller that had a patched direct BL/B into an invalidated
    // callee so stale code in MAP_JIT can never be reached (ZERO MAP_JIT W^X toggles!).
    while (!worklist.empty()) {
      const std::uint32_t callee = worklist.front();
      worklist.pop();
      const auto cit = direct_callers_of_.find(callee);
      if (cit == direct_callers_of_.end()) {
        continue;
      }
      for (const std::uint32_t caller : cit->second) {
        if (affected_addrs.insert(caller).second) {
          worklist.push(caller);
        }
      }
      direct_callers_of_.erase(cit);
    }

    std::size_t invalidated_count = 0U;
    void* const resolve_thunk = code_cache.resolve_thunk();

    for (const std::uint32_t fn_addr : affected_addrs) {
      const auto fit = loaded_functions_.find(fn_addr);
      if (fit == loaded_functions_.end() || !fit->second.active) {
        continue;
      }
      fit->second.active = false;
      ++invalidated_count;

      // Atomically redirect ONLY this function's indirection slot back to Tier-1 resolve_thunk_
      // (leaves untouched AOT functions on any other page—or even same page if caller—accelerated
      // and performs ZERO MAP_JIT writes!).
      if (resolve_thunk != nullptr) {
        code_cache.RegisterGuestEntry(fn_addr, 4U, resolve_thunk, nullptr);
      }

      if (symbol_table != nullptr) {
        (void)symbol_table->InvalidateGuestRange(fn_addr, fit->second.guest_size);
      }
    }

    if (shadow_table != nullptr && invalidated_count > 0U) {
      const std::uint32_t aligned_base = first_page << memory::guest_page_shift_4k;
      const std::uint32_t aligned_size = (last_page - first_page + 1U)
                                         << memory::guest_page_shift_4k;
      shadow_table->ClearTranslatedCode(aligned_base, aligned_size);
    }

    if (invalidated_count > 0U) {
      smc_invalidations_.fetch_add(invalidated_count, std::memory_order_relaxed);
    }
    return invalidated_count;
  }
}

void* AotLoader::LookupAotEntry(std::uint32_t guest_addr) const {
  std::shared_lock lock(state_mutex_);
  const auto it = loaded_functions_.find(guest_addr);
  if (it != loaded_functions_.end() && it->second.active) {
    return it->second.host_code;
  }
  return nullptr;
}

std::size_t AotLoader::active_function_count() const {
  std::shared_lock lock(state_mutex_);
  std::size_t count = 0U;
  for (const auto& [_, info] : loaded_functions_) {
    if (info.active) {
      ++count;
    }
  }
  return count;
}

}  // namespace xmetal::cpu::aot
