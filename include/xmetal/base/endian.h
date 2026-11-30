// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <bit>
#include <concepts>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace xmetal::base {

static_assert(std::endian::native == std::endian::little,
              "X-Metal targets little-endian Apple Silicon (arm64).");

namespace detail {

template <typename T>
struct EndianStorage;

template <>
struct EndianStorage<std::uint8_t> {
  using Type = std::uint8_t;
};

template <>
struct EndianStorage<std::int8_t> {
  using Type = std::uint8_t;
};

template <>
struct EndianStorage<std::uint16_t> {
  using Type = std::uint16_t;
};

template <>
struct EndianStorage<std::int16_t> {
  using Type = std::uint16_t;
};

template <>
struct EndianStorage<std::uint32_t> {
  using Type = std::uint32_t;
};

template <>
struct EndianStorage<std::int32_t> {
  using Type = std::uint32_t;
};

template <>
struct EndianStorage<std::uint64_t> {
  using Type = std::uint64_t;
};

template <>
struct EndianStorage<std::int64_t> {
  using Type = std::uint64_t;
};

template <>
struct EndianStorage<float> {
  using Type = std::uint32_t;
};

template <>
struct EndianStorage<double> {
  using Type = std::uint64_t;
};

template <typename T>
concept BigEndianSupported = requires { typename EndianStorage<std::remove_cv_t<T>>::Type; };

template <typename T>
using EndianStorageType = typename EndianStorage<std::remove_cv_t<T>>::Type;

}  // namespace detail

template <typename T>
concept ByteSwappable = (std::integral<T> && (sizeof(T) == 1U || sizeof(T) == 2U ||
                                              sizeof(T) == 4U || sizeof(T) == 8U)) ||
                        std::same_as<T, float> || std::same_as<T, double>;

template <ByteSwappable T>
[[nodiscard]] constexpr T ByteSwap(T value) noexcept {
  if constexpr (sizeof(T) == 1U) {
    return value;
  } else if constexpr (std::integral<T>) {
    return std::byteswap(value);
  } else if constexpr (std::same_as<T, float>) {
    return std::bit_cast<float>(std::byteswap(std::bit_cast<std::uint32_t>(value)));
  } else {
    return std::bit_cast<double>(std::byteswap(std::bit_cast<std::uint64_t>(value)));
  }
}

template <ByteSwappable T>
[[nodiscard]] inline T LoadBigEndian(const void* ptr) noexcept {
  if constexpr (std::same_as<T, float>) {
    std::uint32_t raw = 0;
    std::memcpy(&raw, ptr, sizeof(raw));
    return std::bit_cast<float>(std::byteswap(raw));
  } else if constexpr (std::same_as<T, double>) {
    std::uint64_t raw = 0;
    std::memcpy(&raw, ptr, sizeof(raw));
    return std::bit_cast<double>(std::byteswap(raw));
  } else {
    T raw{};
    std::memcpy(&raw, ptr, sizeof(raw));
    return ByteSwap(raw);
  }
}

template <ByteSwappable T>
inline void StoreBigEndian(void* ptr, T value) noexcept {
  if constexpr (std::same_as<T, float>) {
    const std::uint32_t raw = std::byteswap(std::bit_cast<std::uint32_t>(value));
    std::memcpy(ptr, &raw, sizeof(raw));
  } else if constexpr (std::same_as<T, double>) {
    const std::uint64_t raw = std::byteswap(std::bit_cast<std::uint64_t>(value));
    std::memcpy(ptr, &raw, sizeof(raw));
  } else {
    const T swapped = ByteSwap(value);
    std::memcpy(ptr, &swapped, sizeof(swapped));
  }
}

template <ByteSwappable T>
[[nodiscard]] inline T LoadLittleEndian(const void* ptr) noexcept {
  T value{};
  std::memcpy(&value, ptr, sizeof(value));
  return value;
}

template <ByteSwappable T>
inline void StoreLittleEndian(void* ptr, T value) noexcept {
  std::memcpy(ptr, &value, sizeof(value));
}

// Zero-overhead big-endian POD wrapper backed by integer storage so floating-point
// bit patterns (including signaling NaNs) are preserved verbatim in memory.
template <detail::BigEndianSupported T>
class BigEndian {
 public:
  using ValueType = T;
  using StorageType = detail::EndianStorageType<T>;

  constexpr BigEndian() noexcept = default;
  constexpr BigEndian(const BigEndian&) noexcept = default;
  constexpr BigEndian(BigEndian&&) noexcept = default;
  constexpr BigEndian& operator=(const BigEndian&) noexcept = default;
  constexpr BigEndian& operator=(BigEndian&&) noexcept = default;
  constexpr ~BigEndian() noexcept = default;

  constexpr BigEndian(T value) noexcept : raw_value_(Encode(value)) {}

  constexpr BigEndian& operator=(T value) noexcept {
    raw_value_ = Encode(value);
    return *this;
  }

  [[nodiscard]] static constexpr BigEndian FromRaw(StorageType raw) noexcept {
    BigEndian result;
    result.raw_value_ = raw;
    return result;
  }

  [[nodiscard]] constexpr T Value() const noexcept { return Decode(raw_value_); }

  [[nodiscard]] constexpr StorageType Raw() const noexcept { return raw_value_; }

  constexpr operator T() const noexcept { return Value(); }

  constexpr BigEndian& operator+=(T rhs) noexcept {
    *this = static_cast<T>(Value() + rhs);
    return *this;
  }

  constexpr BigEndian& operator-=(T rhs) noexcept {
    *this = static_cast<T>(Value() - rhs);
    return *this;
  }

  constexpr BigEndian& operator*=(T rhs) noexcept {
    *this = static_cast<T>(Value() * rhs);
    return *this;
  }

  constexpr BigEndian& operator/=(T rhs) noexcept {
    *this = static_cast<T>(Value() / rhs);
    return *this;
  }

  constexpr BigEndian& operator&=(T rhs) noexcept
    requires std::integral<T>
  {
    raw_value_ &= Encode(rhs);
    return *this;
  }

  constexpr BigEndian& operator|=(T rhs) noexcept
    requires std::integral<T>
  {
    raw_value_ |= Encode(rhs);
    return *this;
  }

  constexpr BigEndian& operator^=(T rhs) noexcept
    requires std::integral<T>
  {
    raw_value_ ^= Encode(rhs);
    return *this;
  }

  constexpr BigEndian& operator<<=(int shift) noexcept
    requires std::integral<T>
  {
    *this = static_cast<T>(Value() << shift);
    return *this;
  }

  constexpr BigEndian& operator>>=(int shift) noexcept
    requires std::integral<T>
  {
    *this = static_cast<T>(Value() >> shift);
    return *this;
  }

  constexpr BigEndian& operator++() noexcept
    requires std::integral<T>
  {
    *this = static_cast<T>(Value() + static_cast<T>(1));
    return *this;
  }

  constexpr BigEndian operator++(int) noexcept
    requires std::integral<T>
  {
    const BigEndian previous = *this;
    ++(*this);
    return previous;
  }

  constexpr BigEndian& operator--() noexcept
    requires std::integral<T>
  {
    *this = static_cast<T>(Value() - static_cast<T>(1));
    return *this;
  }

  constexpr BigEndian operator--(int) noexcept
    requires std::integral<T>
  {
    const BigEndian previous = *this;
    --(*this);
    return previous;
  }

  friend constexpr bool operator==(const BigEndian& lhs, const BigEndian& rhs) noexcept {
    if constexpr (std::floating_point<T>) {
      return lhs.Value() == rhs.Value();
    } else {
      return lhs.raw_value_ == rhs.raw_value_;
    }
  }

  friend constexpr auto operator<=>(const BigEndian& lhs, const BigEndian& rhs) noexcept {
    return lhs.Value() <=> rhs.Value();
  }

 private:
  [[nodiscard]] static constexpr StorageType Encode(T value) noexcept {
    const auto host_bits = std::bit_cast<StorageType>(value);
    if constexpr (sizeof(StorageType) == 1U) {
      return host_bits;
    } else {
      return std::byteswap(host_bits);
    }
  }

  [[nodiscard]] static constexpr T Decode(StorageType raw) noexcept {
    if constexpr (sizeof(StorageType) == 1U) {
      return std::bit_cast<T>(raw);
    } else {
      return std::bit_cast<T>(std::byteswap(raw));
    }
  }

  StorageType raw_value_;
};

template <detail::BigEndianSupported T>
using be = BigEndian<T>;

static_assert(sizeof(be<std::uint16_t>) == 2U);
static_assert(sizeof(be<std::int16_t>) == 2U);
static_assert(sizeof(be<std::uint32_t>) == 4U);
static_assert(sizeof(be<std::int32_t>) == 4U);
static_assert(sizeof(be<std::uint64_t>) == 8U);
static_assert(sizeof(be<std::int64_t>) == 8U);
static_assert(sizeof(be<float>) == 4U);
static_assert(sizeof(be<double>) == 8U);
static_assert(std::is_trivially_copyable_v<be<std::uint32_t>>);
static_assert(std::is_standard_layout_v<be<std::uint32_t>>);
static_assert(std::is_trivially_default_constructible_v<be<std::uint32_t>>);
static_assert(std::is_trivially_copyable_v<be<double>>);

}  // namespace xmetal::base
