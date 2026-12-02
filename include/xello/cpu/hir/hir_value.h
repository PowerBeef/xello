// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/cpu/hir/hir_types.h"

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>

namespace xello::cpu::hir {

struct HIRInstr;

// Intrusive use-def edge node embedded directly inside HIRInstr operands
// so building and rewriting use lists requires zero dynamic allocations.
struct Use {
  HIRInstr* instr = nullptr;
  Use* prev = nullptr;
  Use* next = nullptr;
  std::uint8_t operand_index = 0U;
};

enum class ValueFlags : std::uint8_t {
  kNone = 0U,
  kIsConstant = 1U << 0U,
  kKnownVirtualLow = 1U << 1U,      // Proven guest EA < 0xA0000000
  kKnownPhysicalDirect = 1U << 2U,  // Proven 0xA0000000 <= guest EA < 0xE0000000
  kPreferAdjacentPair = 1U << 3U,   // Hint for NEON TBL 2-register consecutive pair
  kKnownExactFloat32 = 1U << 4U,    // Proven lossless IEEE-754 f32 value stored in kFloat64
};

[[nodiscard]] constexpr ValueFlags operator|(ValueFlags lhs, ValueFlags rhs) noexcept {
  return static_cast<ValueFlags>(static_cast<std::uint8_t>(lhs) | static_cast<std::uint8_t>(rhs));
}

[[nodiscard]] constexpr bool HasValueFlag(std::uint8_t raw_flags, ValueFlags test) noexcept {
  return (raw_flags & static_cast<std::uint8_t>(test)) != 0U;
}

// Arena-allocated typed SSA value with O(1) intrusive use-def tracking and
// linear-scan liveness / register assignment slots.
struct HIRValue {
  HIRInstr* def = nullptr;
  Use* use_head = nullptr;
  std::uint32_t ordinal = 0U;
  std::uint32_t use_count = 0U;
  TypeName type = TypeName::kVoid;
  std::uint8_t flags = 0U;
  std::uint16_t reserved_pad = 0U;
  AssignedReg assigned_reg{};
  std::uint32_t live_start = 0U;
  std::uint32_t live_end = 0U;
  // Adjacent pair partner ordinal (for NEON TBL {vN, vN+1} allocation hints).
  std::uint32_t adjacent_partner_ordinal = 0xFFFFFFFFU;
  std::uint32_t reserved_pad2 = 0U;
  // Inline 16-byte constant storage (covers all scalar types and Vec128).
  alignas(16) std::array<std::uint8_t, 16> constant_bytes{};

  [[nodiscard]] bool IsConstant() const noexcept {
    return HasValueFlag(flags, ValueFlags::kIsConstant);
  }

  [[nodiscard]] bool IsKnownVirtualLow() const noexcept {
    return HasValueFlag(flags, ValueFlags::kKnownVirtualLow);
  }

  [[nodiscard]] bool IsKnownPhysicalDirect() const noexcept {
    return HasValueFlag(flags, ValueFlags::kKnownPhysicalDirect);
  }

  [[nodiscard]] bool IsKnownExactFloat32() const noexcept {
    return HasValueFlag(flags, ValueFlags::kKnownExactFloat32);
  }

  void SetFlag(ValueFlags flag) noexcept { flags |= static_cast<std::uint8_t>(flag); }

  void ClearFlag(ValueFlags flag) noexcept {
    flags &= static_cast<std::uint8_t>(~static_cast<std::uint8_t>(flag));
  }

  [[nodiscard]] bool HasUses() const noexcept { return use_head != nullptr; }
  [[nodiscard]] bool HasSingleUse() const noexcept { return use_count == 1U; }

  void AddUse(Use* use) noexcept {
    if (use == nullptr) {
      return;
    }
    use->prev = nullptr;
    use->next = use_head;
    if (use_head != nullptr) {
      use_head->prev = use;
    }
    use_head = use;
    ++use_count;
  }

  void RemoveUse(Use* use) noexcept {
    if (use == nullptr) {
      return;
    }
    if (use->prev != nullptr) {
      use->prev->next = use->next;
    } else if (use_head == use) {
      use_head = use->next;
    }
    if (use->next != nullptr) {
      use->next->prev = use->prev;
    }
    use->prev = nullptr;
    use->next = nullptr;
    if (use_count > 0U) {
      --use_count;
    }
  }

  // Constant setters
  void SetConstantInt8(std::int8_t v) noexcept { SetConstantUint64(static_cast<std::uint8_t>(v)); }
  void SetConstantUint8(std::uint8_t v) noexcept { SetConstantUint64(v); }
  void SetConstantInt16(std::int16_t v) noexcept {
    SetConstantUint64(static_cast<std::uint16_t>(v));
  }
  void SetConstantUint16(std::uint16_t v) noexcept { SetConstantUint64(v); }
  void SetConstantInt32(std::int32_t v) noexcept {
    SetConstantUint64(static_cast<std::uint32_t>(v));
  }
  void SetConstantUint32(std::uint32_t v) noexcept { SetConstantUint64(v); }
  void SetConstantInt64(std::int64_t v) noexcept {
    SetConstantUint64(static_cast<std::uint64_t>(v));
  }

  void SetConstantUint64(std::uint64_t v) noexcept {
    constant_bytes.fill(0U);
    std::memcpy(constant_bytes.data(), &v, sizeof(v));
    SetFlag(ValueFlags::kIsConstant);
  }

  void SetConstantFloat32(float v) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(v);
    SetConstantUint64(bits);
  }

  void SetConstantFloat64(double v) noexcept {
    const auto bits = std::bit_cast<std::uint64_t>(v);
    SetConstantUint64(bits);
  }

  void SetConstantVec128(const Vec128& v) noexcept {
    constant_bytes = v.bytes;
    SetFlag(ValueFlags::kIsConstant);
  }

  // Constant getters
  [[nodiscard]] std::uint64_t ConstantUint64() const noexcept {
    std::uint64_t v = 0ULL;
    std::memcpy(&v, constant_bytes.data(), sizeof(v));
    return v;
  }

  [[nodiscard]] std::int64_t ConstantInt64() const noexcept {
    return static_cast<std::int64_t>(ConstantUint64());
  }

  [[nodiscard]] std::uint32_t ConstantUint32() const noexcept {
    return static_cast<std::uint32_t>(ConstantUint64());
  }

  [[nodiscard]] std::int32_t ConstantInt32() const noexcept {
    return static_cast<std::int32_t>(ConstantUint32());
  }

  [[nodiscard]] std::uint16_t ConstantUint16() const noexcept {
    return static_cast<std::uint16_t>(ConstantUint64());
  }

  [[nodiscard]] std::int16_t ConstantInt16() const noexcept {
    return static_cast<std::int16_t>(ConstantUint16());
  }

  [[nodiscard]] std::uint8_t ConstantUint8() const noexcept {
    return static_cast<std::uint8_t>(ConstantUint64());
  }

  [[nodiscard]] std::int8_t ConstantInt8() const noexcept {
    return static_cast<std::int8_t>(ConstantUint8());
  }

  [[nodiscard]] float ConstantFloat32() const noexcept {
    return std::bit_cast<float>(ConstantUint32());
  }

  [[nodiscard]] double ConstantFloat64() const noexcept {
    return std::bit_cast<double>(ConstantUint64());
  }

  [[nodiscard]] Vec128 ConstantVec128() const noexcept { return Vec128::FromBytes(constant_bytes); }

  [[nodiscard]] std::uint64_t ConstantMaskedUint64() const noexcept {
    switch (type) {
      case TypeName::kInt8:
        return ConstantUint64() & 0xFFULL;
      case TypeName::kInt16:
        return ConstantUint64() & 0xFFFFULL;
      case TypeName::kInt32:
        return ConstantUint64() & 0xFFFFFFFFULL;
      case TypeName::kInt64:
        return ConstantUint64();
      default:
        return ConstantUint64();
    }
  }

  [[nodiscard]] std::int64_t ConstantSignedInt64() const noexcept {
    switch (type) {
      case TypeName::kInt8:
        return static_cast<std::int64_t>(ConstantInt8());
      case TypeName::kInt16:
        return static_cast<std::int64_t>(ConstantInt16());
      case TypeName::kInt32:
        return static_cast<std::int64_t>(ConstantInt32());
      case TypeName::kInt64:
        return ConstantInt64();
      default:
        return ConstantInt64();
    }
  }

  [[nodiscard]] bool IsConstantZero() const noexcept {
    if (!IsConstant()) {
      return false;
    }
    if (type == TypeName::kVec128) {
      return ConstantVec128().IsZero();
    }
    return ConstantMaskedUint64() == 0ULL;
  }

  [[nodiscard]] bool IsConstantOne() const noexcept {
    if (!IsConstant() || !IsIntegerType(type)) {
      return false;
    }
    return ConstantMaskedUint64() == 1ULL;
  }

  [[nodiscard]] bool IsConstantAllOnes() const noexcept {
    if (!IsConstant()) {
      return false;
    }
    switch (type) {
      case TypeName::kInt8:
        return ConstantUint8() == 0xFFU;
      case TypeName::kInt16:
        return ConstantUint16() == 0xFFFFU;
      case TypeName::kInt32:
        return ConstantUint32() == 0xFFFFFFFFU;
      case TypeName::kInt64:
        return ConstantUint64() == 0xFFFFFFFFFFFFFFFFULL;
      case TypeName::kVec128:
        return ConstantVec128().IsAllOnes();
      default:
        return false;
    }
  }
};

static_assert(std::is_trivially_destructible_v<HIRValue>);

}  // namespace xello::cpu::hir
