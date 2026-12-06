// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <bit>
#include <concepts>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>

namespace xello::base {

template <std::unsigned_integral T>
[[nodiscard]] constexpr bool IsPowerOfTwo(T value) noexcept {
  return std::has_single_bit(value);
}

template <std::unsigned_integral T>
[[nodiscard]] constexpr T AlignUp(T value, T alignment) noexcept {
  if (alignment <= static_cast<T>(1)) {
    return value;
  }
  if (IsPowerOfTwo(alignment)) {
    const T mask = static_cast<T>(alignment - static_cast<T>(1));
    return static_cast<T>((value + mask) & ~mask);
  }
  const T remainder = static_cast<T>(value % alignment);
  if (remainder == static_cast<T>(0)) {
    return value;
  }
  return static_cast<T>(value + (alignment - remainder));
}

// [P2-MEM-11]: Overflow-safe variant of AlignUp returning std::nullopt on alignment == 0 or if
// rounding up would wrap T.
template <std::unsigned_integral T>
[[nodiscard]] constexpr std::optional<T> TryAlignUp(T value, T alignment) noexcept {
  if (alignment == static_cast<T>(0)) {
    return std::nullopt;
  }
  if (alignment == static_cast<T>(1)) {
    return value;
  }
  const T max_val = std::numeric_limits<T>::max();
  if (IsPowerOfTwo(alignment)) {
    const T mask = static_cast<T>(alignment - static_cast<T>(1));
    if (value > static_cast<T>(max_val - mask)) {
      return std::nullopt;
    }
    return static_cast<T>((value + mask) & ~mask);
  }
  const T remainder = static_cast<T>(value % alignment);
  if (remainder == static_cast<T>(0)) {
    return value;
  }
  const T addend = static_cast<T>(alignment - remainder);
  if (value > static_cast<T>(max_val - addend)) {
    return std::nullopt;
  }
  return static_cast<T>(value + addend);
}

template <std::unsigned_integral T>
[[nodiscard]] constexpr T AlignDown(T value, T alignment) noexcept {
  if (alignment <= static_cast<T>(1)) {
    return value;
  }
  if (IsPowerOfTwo(alignment)) {
    const T mask = static_cast<T>(alignment - static_cast<T>(1));
    return static_cast<T>(value & ~mask);
  }
  return static_cast<T>((value / alignment) * alignment);
}

template <std::unsigned_integral T>
[[nodiscard]] constexpr bool IsAligned(T value, T alignment) noexcept {
  if (alignment <= static_cast<T>(1)) {
    return true;
  }
  if (IsPowerOfTwo(alignment)) {
    return (value & static_cast<T>(alignment - static_cast<T>(1))) == static_cast<T>(0);
  }
  return (value % alignment) == static_cast<T>(0);
}

template <std::unsigned_integral T>
[[nodiscard]] constexpr std::uint32_t CountLeadingZeros(T value) noexcept {
  return static_cast<std::uint32_t>(std::countl_zero(value));
}

template <std::unsigned_integral T>
[[nodiscard]] constexpr std::uint32_t CountTrailingZeros(T value) noexcept {
  return static_cast<std::uint32_t>(std::countr_zero(value));
}

template <std::unsigned_integral T>
[[nodiscard]] constexpr std::uint32_t PopCount(T value) noexcept {
  return static_cast<std::uint32_t>(std::popcount(value));
}

template <std::unsigned_integral T>
[[nodiscard]] constexpr std::uint32_t BitWidth(T value) noexcept {
  return static_cast<std::uint32_t>(std::bit_width(value));
}

template <std::unsigned_integral T>
[[nodiscard]] constexpr T RotateLeft(T value, int shift) noexcept {
  return std::rotl(value, shift);
}

template <std::unsigned_integral T>
[[nodiscard]] constexpr T RotateRight(T value, int shift) noexcept {
  return std::rotr(value, shift);
}

template <std::unsigned_integral T>
[[nodiscard]] constexpr T BitMask(std::uint32_t width) noexcept {
  constexpr std::uint32_t total_bits = static_cast<std::uint32_t>(sizeof(T) * 8U);
  if (width == 0U) {
    return static_cast<T>(0);
  }
  if (width >= total_bits) {
    return static_cast<T>(~static_cast<T>(0));
  }
  return static_cast<T>((static_cast<T>(1) << width) - static_cast<T>(1));
}

template <std::uint32_t Bits, std::unsigned_integral T>
[[nodiscard]] constexpr std::make_signed_t<T> SignExtend(T value) noexcept {
  constexpr std::uint32_t total_bits = static_cast<std::uint32_t>(sizeof(T) * 8U);
  static_assert(Bits > 0U && Bits <= total_bits, "Bit width out of range for SignExtend");
  using SignedT = std::make_signed_t<T>;
  constexpr std::uint32_t shift = total_bits - Bits;
  return static_cast<SignedT>(static_cast<T>(value << shift)) >> shift;
}

template <std::unsigned_integral T>
[[nodiscard]] constexpr T ExtractBits(T value, std::uint32_t lsb, std::uint32_t width) noexcept {
  constexpr std::uint32_t total_bits = static_cast<std::uint32_t>(sizeof(T) * 8U);
  if (width == 0U || lsb >= total_bits) {
    return static_cast<T>(0);
  }
  return static_cast<T>((value >> lsb) & BitMask<T>(width));
}

template <std::unsigned_integral T>
[[nodiscard]] constexpr T InsertBits(T target, T field_value, std::uint32_t lsb,
                                     std::uint32_t width) noexcept {
  constexpr std::uint32_t total_bits = static_cast<std::uint32_t>(sizeof(T) * 8U);
  if (width == 0U || lsb >= total_bits) {
    return target;
  }
  const T mask = BitMask<T>(width);
  const T shifted_mask = static_cast<T>(mask << lsb);
  const T shifted_value = static_cast<T>((field_value & mask) << lsb);
  return static_cast<T>((target & ~shifted_mask) | shifted_value);
}

// Zero-overhead bitfield descriptor and union-member accessor.
// Works both via static BitField<T, Offset, Width>::Extract/Insert and as a
// trivially-copyable member inside hardware register unions.
template <std::unsigned_integral StorageT, std::uint32_t Offset, std::uint32_t Width,
          typename ValueT = StorageT>
struct BitField {
  static constexpr std::uint32_t storage_bits = static_cast<std::uint32_t>(sizeof(StorageT) * 8U);
  static_assert(Width > 0U && Offset + Width <= storage_bits,
                "BitField [Offset, Offset + Width) exceeds StorageT width.");
  static_assert(!std::is_same_v<ValueT, bool> || Width == 1U,
                "Boolean BitField must have Width == 1.");

  using StorageType = StorageT;
  using ValueType = ValueT;

  static constexpr std::uint32_t offset = Offset;
  static constexpr std::uint32_t width = Width;
  static constexpr StorageT mask = BitMask<StorageT>(Width);
  static constexpr StorageT shifted_mask = static_cast<StorageT>(mask << Offset);

  StorageT storage;

  [[nodiscard]] static constexpr ValueT Extract(StorageT raw) noexcept {
    const StorageT bits = static_cast<StorageT>((raw >> Offset) & mask);
    if constexpr (std::is_same_v<ValueT, bool>) {
      return bits != static_cast<StorageT>(0);
    } else if constexpr (std::is_enum_v<ValueT>) {
      using UnderlyingT = std::underlying_type_t<ValueT>;
      if constexpr (std::is_signed_v<UnderlyingT>) {
        return static_cast<ValueT>(SignExtend<Width>(bits));
      } else {
        return static_cast<ValueT>(bits);
      }
    } else if constexpr (std::is_signed_v<ValueT>) {
      return static_cast<ValueT>(SignExtend<Width>(bits));
    } else {
      return static_cast<ValueT>(bits);
    }
  }

  [[nodiscard]] static constexpr StorageT Insert(StorageT raw, ValueT value) noexcept {
    StorageT bits = static_cast<StorageT>(0);
    if constexpr (std::is_same_v<ValueT, bool>) {
      bits = value ? static_cast<StorageT>(1) : static_cast<StorageT>(0);
    } else if constexpr (std::is_enum_v<ValueT>) {
      bits = static_cast<StorageT>(static_cast<std::underlying_type_t<ValueT>>(value)) & mask;
    } else {
      bits = static_cast<StorageT>(value) & mask;
    }
    return static_cast<StorageT>((raw & ~shifted_mask) | static_cast<StorageT>(bits << Offset));
  }

  [[nodiscard]] constexpr ValueT Value() const noexcept { return Extract(storage); }

  constexpr operator ValueT() const noexcept { return Value(); }

  constexpr BitField& operator=(ValueT value) noexcept {
    storage = Insert(storage, value);
    return *this;
  }
};

static_assert(sizeof(BitField<std::uint32_t, 4U, 8U>) == sizeof(std::uint32_t));
static_assert(std::is_trivially_copyable_v<BitField<std::uint32_t, 4U, 8U>>);
static_assert(std::is_standard_layout_v<BitField<std::uint32_t, 4U, 8U>>);

}  // namespace xello::base
