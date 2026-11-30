// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/base/bit_ops.h"
#include "xmetal/base/crc32.h"
#include "xmetal/base/endian.h"

#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

std::uint32_t ReferenceCrc32c(const void* data, std::size_t size,
                              std::uint32_t seed = 0U) noexcept {
  constexpr std::uint32_t poly = 0x82F63B78U;
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  std::uint32_t crc = ~seed;
  for (std::size_t i = 0; i < size; ++i) {
    crc ^= bytes[i];
    for (int bit = 0; bit < 8; ++bit) {
      const std::uint32_t mask = -(crc & 1U);
      crc = (crc >> 1U) ^ (poly & mask);
    }
  }
  return ~crc;
}

enum class TestMode : std::uint8_t {
  kAlpha = 0,
  kBeta = 1,
  kGamma = 2,
  kDelta = 3,
};

union TestRegister {
  std::uint32_t raw;
  xmetal::base::BitField<std::uint32_t, 0U, 1U, bool> enable;
  xmetal::base::BitField<std::uint32_t, 1U, 2U, TestMode> mode;
  xmetal::base::BitField<std::uint32_t, 8U, 8U, std::uint32_t> count;
  xmetal::base::BitField<std::uint32_t, 16U, 6U, std::int32_t> signed_bias;
};

}  // namespace

TEST_CASE("ByteSwap and be<T> handle all integral and floating-point types", "[base][endian]") {
  using xmetal::base::be;
  using xmetal::base::ByteSwap;

  // Compile-time checks.
  static_assert(ByteSwap(std::uint16_t{0x1234U}) == 0x3412U);
  static_assert(ByteSwap(std::uint32_t{0x12345678U}) == 0x78563412U);
  static_assert(ByteSwap(std::uint64_t{0x0123456789ABCDEFULL}) == 0xEFCDAB8967452301ULL);

  // Verify exact big-endian byte layout in memory.
  {
    const be<std::uint16_t> val = 0x1234U;
    const std::array<std::uint8_t, 2> expected = {0x12U, 0x34U};
    CHECK(std::memcmp(&val, expected.data(), expected.size()) == 0);
    CHECK(static_cast<std::uint16_t>(val) == 0x1234U);
  }
  {
    const be<std::int16_t> val = static_cast<std::int16_t>(-12345);
    CHECK(val.Value() == static_cast<std::int16_t>(-12345));
    const std::uint16_t bits = std::bit_cast<std::uint16_t>(static_cast<std::int16_t>(-12345));
    CHECK(val.Raw() == ByteSwap(bits));
  }
  {
    const be<std::uint32_t> val = 0xDEADBEEFU;
    const std::array<std::uint8_t, 4> expected = {0xDEU, 0xADU, 0xBEU, 0xEFU};
    CHECK(std::memcmp(&val, expected.data(), expected.size()) == 0);
    CHECK(val.Value() == 0xDEADBEEFU);
  }
  {
    const be<std::int32_t> val = -0x12345678;
    CHECK(val.Value() == -0x12345678);
  }
  {
    const be<std::uint64_t> val = 0x0123456789ABCDEFULL;
    const std::array<std::uint8_t, 8> expected = {0x01U, 0x23U, 0x45U, 0x67U,
                                                  0x89U, 0xABU, 0xCDU, 0xEFU};
    CHECK(std::memcmp(&val, expected.data(), expected.size()) == 0);
    CHECK(val.Value() == 0x0123456789ABCDEFULL);
  }
  {
    const be<std::int64_t> val = -0x0123456789ABCDEFL;
    CHECK(val.Value() == -0x0123456789ABCDEFL);
  }
  {
    const be<float> val = 1.0F;
    const std::array<std::uint8_t, 4> expected = {0x3FU, 0x80U, 0x00U, 0x00U};
    CHECK(std::memcmp(&val, expected.data(), expected.size()) == 0);
    CHECK(val.Value() == 1.0F);
    CHECK(ByteSwap(ByteSwap(-3.25F)) == -3.25F);
  }
  {
    const be<double> val = 1.0;
    const std::array<std::uint8_t, 8> expected = {0x3FU, 0xF0U, 0x00U, 0x00U,
                                                  0x00U, 0x00U, 0x00U, 0x00U};
    CHECK(std::memcmp(&val, expected.data(), expected.size()) == 0);
    CHECK(val.Value() == 1.0);
    CHECK(ByteSwap(ByteSwap(-42.625)) == -42.625);
  }

  // Preserves exact NaN payload bits via integer storage + runtime FromRaw coverage.
  {
    volatile std::uint32_t snan_host_bits = 0x7F800001U;
    const auto be_nan = be<float>::FromRaw(ByteSwap(static_cast<std::uint32_t>(snan_host_bits)));
    CHECK(std::bit_cast<std::uint32_t>(be_nan.Value()) ==
          static_cast<std::uint32_t>(snan_host_bits));
    CHECK(std::isnan(be_nan.Value()));

    volatile std::uint32_t raw_u32 = ByteSwap(std::uint32_t{0x13572468U});
    CHECK(be<std::uint32_t>::FromRaw(raw_u32).Value() == 0x13572468U);
  }

  // Arithmetic, bitwise, increment/decrement, and ordering operators.
  {
    be<std::uint32_t> counter = 10U;
    counter += 5U;
    CHECK(counter.Value() == 15U);
    counter *= 2U;
    CHECK(counter.Value() == 30U);
    counter /= 2U;
    CHECK(counter.Value() == 15U);
    counter -= 3U;
    CHECK(counter.Value() == 12U);
    counter |= 0xF0U;
    CHECK(counter.Value() == 0xFCU);
    counter &= 0x0FU;
    CHECK(counter.Value() == 0x0CU);
    counter ^= 0xFFU;
    CHECK(counter.Value() == 0xF3U);
    counter <<= 4;
    CHECK(counter.Value() == 0xF30U);
    counter >>= 4;
    CHECK(counter.Value() == 0xF3U);
    CHECK((counter++).Value() == 0xF3U);
    CHECK(counter.Value() == 0xF4U);
    CHECK((++counter).Value() == 0xF5U);
    CHECK((--counter).Value() == 0xF4U);
    CHECK((counter--).Value() == 0xF4U);
    CHECK(counter.Value() == 0xF3U);

    const be<std::uint32_t> a = 0x00010000U;
    const be<std::uint32_t> b = 0x00020000U;
    CHECK(a < b);
    CHECK(b > a);
    CHECK(a != b);
    CHECK(a == be<std::uint32_t>(0x00010000U));
  }

  // Unaligned Load/Store helpers.
  {
    std::array<std::uint8_t, 32> buf{};
    xmetal::base::StoreBigEndian<std::uint32_t>(buf.data() + 1U, 0xCAFEBABEU);
    CHECK(xmetal::base::LoadBigEndian<std::uint32_t>(buf.data() + 1U) == 0xCAFEBABEU);
    CHECK(buf[1] == 0xCAU);
    CHECK(buf[2] == 0xFEU);
    CHECK(buf[3] == 0xBAU);
    CHECK(buf[4] == 0xBEU);

    xmetal::base::StoreBigEndian<double>(buf.data() + 3U, 3.141592653589793);
    CHECK(xmetal::base::LoadBigEndian<double>(buf.data() + 3U) == 3.141592653589793);

    xmetal::base::StoreLittleEndian<std::uint64_t>(buf.data() + 5U, 0x1122334455667788ULL);
    CHECK(xmetal::base::LoadLittleEndian<std::uint64_t>(buf.data() + 5U) == 0x1122334455667788ULL);
  }
}

TEST_CASE("Bit ops, alignment helpers, and BitField work accurately", "[base][bit_ops]") {
  using namespace xmetal::base;

  CHECK_FALSE(IsPowerOfTwo(0U));
  CHECK(IsPowerOfTwo(1U));
  CHECK(IsPowerOfTwo(2U));
  CHECK_FALSE(IsPowerOfTwo(3U));
  CHECK(IsPowerOfTwo(4096U));
  CHECK(IsPowerOfTwo(16384U));
  CHECK(IsPowerOfTwo(1ULL << 63U));
  CHECK_FALSE(IsPowerOfTwo(std::numeric_limits<std::uint64_t>::max()));

  CHECK(AlignUp(0U, 4096U) == 0U);
  CHECK(AlignUp(1U, 4096U) == 4096U);
  CHECK(AlignUp(4096U, 4096U) == 4096U);
  CHECK(AlignUp(4097U, 16384U) == 16384U);
  CHECK(AlignUp(13U, 12U) == 24U);
  CHECK(AlignUp(24U, 12U) == 24U);
  CHECK(AlignUp(42U, 0U) == 42U);

  CHECK(AlignDown(0U, 4096U) == 0U);
  CHECK(AlignDown(4095U, 4096U) == 0U);
  CHECK(AlignDown(4096U, 4096U) == 4096U);
  CHECK(AlignDown(16385U, 16384U) == 16384U);
  CHECK(AlignDown(25U, 12U) == 24U);
  CHECK(AlignDown(42U, 1U) == 42U);

  CHECK(IsAligned(16384U, 4096U));
  CHECK(IsAligned(42U, 1U));
  CHECK_FALSE(IsAligned(4096U, 16384U));
  CHECK(IsAligned(36U, 12U));
  CHECK_FALSE(IsAligned(37U, 12U));

  CHECK(CountLeadingZeros(std::uint32_t{0U}) == 32U);
  CHECK(CountLeadingZeros(std::uint32_t{1U}) == 31U);
  CHECK(CountLeadingZeros(std::uint32_t{0x80000000U}) == 0U);
  CHECK(CountLeadingZeros(std::uint64_t{0x00FF000000000000ULL}) == 8U);

  CHECK(CountTrailingZeros(std::uint32_t{0U}) == 32U);
  CHECK(CountTrailingZeros(std::uint32_t{0x10U}) == 4U);

  CHECK(PopCount(std::uint32_t{0U}) == 0U);
  CHECK(PopCount(std::uint32_t{0xA5A5A5A5U}) == 16U);
  CHECK(PopCount(std::uint64_t{0xFFFFFFFFFFFFFFFFULL}) == 64U);

  CHECK(BitWidth(std::uint32_t{0U}) == 0U);
  CHECK(BitWidth(std::uint32_t{1U}) == 1U);
  CHECK(BitWidth(std::uint32_t{0x8000U}) == 16U);
  CHECK(RotateLeft(std::uint32_t{0x12345678U}, 8) == 0x34567812U);
  CHECK(RotateRight(std::uint32_t{0x12345678U}, 8) == 0x78123456U);

  CHECK(SignExtend<16U>(std::uint32_t{0x8000U}) == -32768);
  CHECK(SignExtend<16U>(std::uint32_t{0x7FFFU}) == 32767);
  CHECK(SignExtend<6U>(std::uint32_t{0x3FU}) == -1);
  CHECK(SignExtend<6U>(std::uint32_t{0x20U}) == -32);

  CHECK(BitMask<std::uint32_t>(0U) == 0U);
  CHECK(BitMask<std::uint32_t>(8U) == 0xFFU);
  CHECK(BitMask<std::uint32_t>(32U) == 0xFFFFFFFFU);
  CHECK(ExtractBits(std::uint32_t{0x12345678U}, 8U, 16U) == 0x3456U);
  CHECK(ExtractBits(std::uint32_t{0x12345678U}, 8U, 0U) == 0U);
  CHECK(ExtractBits(std::uint32_t{0x12345678U}, 32U, 4U) == 0U);
  CHECK(InsertBits(std::uint32_t{0x12345678U}, std::uint32_t{0xABCDU}, 8U, 16U) == 0x12ABCD78U);
  CHECK(InsertBits(std::uint32_t{0x12345678U}, std::uint32_t{0xFFU}, 8U, 0U) == 0x12345678U);
  CHECK(InsertBits(std::uint32_t{0x12345678U}, std::uint32_t{0xFFU}, 32U, 4U) == 0x12345678U);

  // BitField static and union-member operations.
  using CountField = BitField<std::uint32_t, 8U, 8U>;
  CHECK(CountField::Extract(0x0000AB00U) == 0xABU);
  CHECK(CountField::Insert(0x12340056U, 0xCDU) == 0x1234CD56U);

  TestRegister reg{};
  reg.raw = 0U;
  reg.enable = true;
  reg.mode = TestMode::kGamma;
  reg.count = 0x5AU;
  reg.signed_bias = -17;

  CHECK(reg.enable.Value());
  CHECK(static_cast<TestMode>(reg.mode) == TestMode::kGamma);
  CHECK(reg.count.Value() == 0x5AU);
  CHECK(reg.signed_bias.Value() == -17);
  CHECK((reg.raw & 0x1U) == 1U);
  CHECK(((reg.raw >> 1U) & 0x3U) == 2U);
  CHECK(((reg.raw >> 8U) & 0xFFU) == 0x5AU);
}

TEST_CASE("ARM64 FEAT_CRC32 Crc32c and HashPage4K match Castagnoli specification",
          "[base][crc32]") {
  using xmetal::base::Crc32c;
  using xmetal::base::HashPage4K;

  // Standard Castagnoli CRC-32C check value for ASCII "123456789".
  constexpr std::array<char, 9> check_str = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
  CHECK(Crc32c(check_str.data(), check_str.size()) == 0xE3069283U);

  // Empty and null handling.
  CHECK(Crc32c(nullptr, 0U) == 0U);
  CHECK(Crc32c(nullptr, 64U, 0x12345678U) == 0x12345678U);
  CHECK(Crc32c(check_str.data(), 0U, 0xABCDEF01U) == 0xABCDEF01U);
  CHECK(HashPage4K(nullptr) == 0U);

  // Exhaustive comparison against bit-by-bit software oracle across tail sizes & unaligned offsets.
  std::array<std::uint8_t, 256> buffer{};
  for (std::size_t i = 0; i < buffer.size(); ++i) {
    buffer[i] = static_cast<std::uint8_t>((i * 73U + 19U) & 0xFFU);
  }
  for (std::size_t offset = 0; offset < 8U; ++offset) {
    for (std::size_t len = 0; len <= 135U; ++len) {
      const std::uint32_t hw = Crc32c(buffer.data() + offset, len);
      const std::uint32_t sw = ReferenceCrc32c(buffer.data() + offset, len);
      REQUIRE(hw == sw);
    }
  }

  // Incremental seed chaining equivalence.
  const std::uint32_t part1 = Crc32c(buffer.data(), 37U, 0U);
  const std::uint32_t chained = Crc32c(buffer.data() + 37U, 91U, part1);
  const std::uint32_t whole = Crc32c(buffer.data(), 128U, 0U);
  CHECK(chained == whole);

  // Full 4 KiB page hash equality and single-bit sensitivity.
  alignas(16) std::array<std::uint8_t, xmetal::base::guest_page_size_4k> page{};
  for (std::size_t i = 0; i < page.size(); ++i) {
    page[i] = static_cast<std::uint8_t>((i * 131U) ^ (i >> 4U));
  }
  const std::uint32_t page_hash = HashPage4K(page.data());
  CHECK(page_hash == Crc32c(page.data(), page.size(), 0U));
  CHECK(page_hash == ReferenceCrc32c(page.data(), page.size(), 0U));

  // Flip a single bit at start, middle, and end of the 4 KiB page.
  for (const std::size_t idx : {std::size_t{0U}, std::size_t{2047U}, std::size_t{4095U}}) {
    page[idx] ^= 0x04U;
    CHECK(HashPage4K(page.data()) != page_hash);
    page[idx] ^= 0x04U;
    CHECK(HashPage4K(page.data()) == page_hash);
  }
}
