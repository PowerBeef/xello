// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/bit_ops.h"
#include "xello/base/endian.h"
#include "xello/base/logging.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/memory/memory.h"

#include "xboxkrnl_internal.h"

#include <CommonCrypto/CommonCryptor.h>
#include <CommonCrypto/CommonHMAC.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <vector>

namespace xello::kernel::xboxkrnl {

namespace {

// ============================================================================
// Clean-Room FIPS 180-4 SHA-1 Operating Directly on GuestXeCryptShaState
// ============================================================================

void Sha1Transform(std::uint32_t state[5], const std::uint8_t block[64]) noexcept {
  std::uint32_t w[80]{};
  for (std::size_t i = 0U; i < 16U; ++i) {
    w[i] = base::LoadBigEndian<std::uint32_t>(block + (i * 4U));
  }
  for (std::size_t i = 16U; i < 80U; ++i) {
    w[i] = std::rotl(w[i - 3U] ^ w[i - 8U] ^ w[i - 14U] ^ w[i - 16U], 1);
  }

  std::uint32_t a = state[0];
  std::uint32_t b = state[1];
  std::uint32_t c = state[2];
  std::uint32_t d = state[3];
  std::uint32_t e = state[4];

  for (std::size_t i = 0U; i < 80U; ++i) {
    std::uint32_t f = 0U;
    std::uint32_t k = 0U;
    if (i < 20U) {
      f = (b & c) | ((~b) & d);
      k = 0x5A827999U;
    } else if (i < 40U) {
      f = b ^ c ^ d;
      k = 0x6ED9EBA1U;
    } else if (i < 60U) {
      f = (b & c) | (b & d) | (c & d);
      k = 0x8F1BBCDCU;
    } else {
      f = b ^ c ^ d;
      k = 0xCA62C1D6U;
    }
    const std::uint32_t temp = std::rotl(a, 5) + f + e + k + w[i];
    e = d;
    d = c;
    c = std::rotl(b, 30);
    b = a;
    a = temp;
  }

  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
  state[4] += e;
}

void Sha1InitGuest(GuestXeCryptShaState& s) noexcept {
  s.count = 0U;
  s.state[0] = 0x67452301U;
  s.state[1] = 0xEFCDAB89U;
  s.state[2] = 0x98BADCFEU;
  s.state[3] = 0x10325476U;
  s.state[4] = 0xC3D2E1F0U;
  std::memset(s.buffer, 0, sizeof(s.buffer));
}

void Sha1UpdateGuest(GuestXeCryptShaState& s, const std::uint8_t* data, std::size_t len) noexcept {
  if (len == 0U || data == nullptr) {
    return;
  }
  std::uint32_t h[5]{
      s.state[0].Value(), s.state[1].Value(), s.state[2].Value(),
      s.state[3].Value(), s.state[4].Value(),
  };

  const std::uint32_t prev_count = s.count.Value();
  std::size_t buf_used = prev_count & 63U;
  s.count = prev_count + static_cast<std::uint32_t>(len);

  std::size_t offset = 0U;
  if (buf_used > 0U) {
    const std::size_t fill = std::min<std::size_t>(64U - buf_used, len);
    std::memcpy(s.buffer + buf_used, data, fill);
    buf_used += fill;
    offset += fill;
    if (buf_used == 64U) {
      Sha1Transform(h, s.buffer);
      buf_used = 0U;
    }
  }

  while ((len - offset) >= 64U) {
    Sha1Transform(h, data + offset);
    offset += 64U;
  }

  if (offset < len) {
    std::memcpy(s.buffer, data + offset, len - offset);
  }

  for (std::size_t i = 0U; i < 5U; ++i) {
    s.state[i] = h[i];
  }
}

void Sha1FinalGuest(GuestXeCryptShaState& s, std::uint8_t out_digest[20]) noexcept {
  std::uint32_t h[5]{
      s.state[0].Value(), s.state[1].Value(), s.state[2].Value(),
      s.state[3].Value(), s.state[4].Value(),
  };

  const std::uint32_t total_bytes = s.count.Value();
  const std::uint64_t total_bits = static_cast<std::uint64_t>(total_bytes) * 8ULL;
  std::size_t buf_used = total_bytes & 63U;

  s.buffer[buf_used++] = 0x80U;
  if (buf_used > 56U) {
    std::memset(s.buffer + buf_used, 0, 64U - buf_used);
    Sha1Transform(h, s.buffer);
    buf_used = 0U;
  }
  std::memset(s.buffer + buf_used, 0, 56U - buf_used);
  base::StoreBigEndian<std::uint64_t>(s.buffer + 56U, total_bits);
  Sha1Transform(h, s.buffer);

  for (std::size_t i = 0U; i < 5U; ++i) {
    base::StoreBigEndian<std::uint32_t>(out_digest + (i * 4U), h[i]);
    s.state[i] = h[i];
  }
}

// ============================================================================
// Clean-Room RFC 1321 MD5 Operating Directly on GuestXeCryptMd5State
// ============================================================================

constexpr std::array<std::uint32_t, 64> k_md5_k = {
    0xD76AA478U, 0xE8C7B756U, 0x242070DBU, 0xC1BDCEEEU, 0xF57C0FAFU, 0x4787C62AU, 0xA8304613U,
    0xFD469501U, 0x698098D8U, 0x8B44F7AFU, 0xFFFF5BB1U, 0x895CD7BEU, 0x6B901122U, 0xFD987193U,
    0xA679438EU, 0x49B40821U, 0xF61E2562U, 0xC040B340U, 0x265E5A51U, 0xE9B6C7AAU, 0xD62F105DU,
    0x02441453U, 0xD8A1E681U, 0xE7D3FBC8U, 0x21E1CDE6U, 0xC33707D6U, 0xF4D50D87U, 0x455A14EDU,
    0xA9E3E905U, 0xFCEFA3F8U, 0x676F02D9U, 0x8D2A4C8AU, 0xFFFA3942U, 0x8771F681U, 0x6D9D6122U,
    0xFDE5380CU, 0xA4BEEA44U, 0x4BDECFA9U, 0xF6BB4B60U, 0xBEBFBC70U, 0x289B7EC6U, 0xEAA127FAU,
    0xD4EF3085U, 0x04881D05U, 0xD9D4D039U, 0xE6DB99E5U, 0x1FA27CF8U, 0xC4AC5665U, 0xF4292244U,
    0x432AFF97U, 0xAB9423A7U, 0xFC93A039U, 0x655B59C3U, 0x8F0CCC92U, 0xFFEFF47DU, 0x85845DD1U,
    0x6FA87E4FU, 0xFE2CE6E0U, 0xA3014314U, 0x4E0811A1U, 0xF7537E82U, 0xBD3AF235U, 0x2AD7D2BBU,
    0xEB86D391U,
};

constexpr std::array<int, 64> k_md5_s = {
    7,  12, 17, 22, 7,  12, 17, 22, 7,  12, 17, 22, 7,  12, 17, 22, 5,  9,  14, 20, 5,  9,
    14, 20, 5,  9,  14, 20, 5,  9,  14, 20, 4,  11, 16, 23, 4,  11, 16, 23, 4,  11, 16, 23,
    4,  11, 16, 23, 6,  10, 15, 21, 6,  10, 15, 21, 6,  10, 15, 21, 6,  10, 15, 21,
};

void Md5Transform(std::uint32_t state[4], const std::uint8_t block[64]) noexcept {
  std::uint32_t m[16]{};
  for (std::size_t i = 0U; i < 16U; ++i) {
    m[i] = base::LoadLittleEndian<std::uint32_t>(block + (i * 4U));
  }

  std::uint32_t a = state[0];
  std::uint32_t b = state[1];
  std::uint32_t c = state[2];
  std::uint32_t d = state[3];

  for (std::size_t i = 0U; i < 64U; ++i) {
    std::uint32_t f = 0U;
    std::size_t g = 0U;
    if (i < 16U) {
      f = (b & c) | ((~b) & d);
      g = i;
    } else if (i < 32U) {
      f = (d & b) | ((~d) & c);
      g = ((5U * i) + 1U) & 15U;
    } else if (i < 48U) {
      f = b ^ c ^ d;
      g = ((3U * i) + 5U) & 15U;
    } else {
      f = c ^ (b | (~d));
      g = (7U * i) & 15U;
    }
    const std::uint32_t next_d = d;
    d = c;
    c = b;
    b = b + std::rotl(a + f + k_md5_k[i] + m[g], k_md5_s[i]);
    a = next_d;
  }

  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
}

void Md5InitGuest(GuestXeCryptMd5State& s) noexcept {
  s.count = 0U;
  s.state[0] = 0x67452301U;
  s.state[1] = 0xEFCDAB89U;
  s.state[2] = 0x98BADCFEU;
  s.state[3] = 0x10325476U;
  std::memset(s.buffer, 0, sizeof(s.buffer));
}

void Md5UpdateGuest(GuestXeCryptMd5State& s, const std::uint8_t* data, std::size_t len) noexcept {
  if (len == 0U || data == nullptr) {
    return;
  }
  std::uint32_t h[4]{
      s.state[0].Value(),
      s.state[1].Value(),
      s.state[2].Value(),
      s.state[3].Value(),
  };

  const std::uint32_t prev_count = s.count.Value();
  std::size_t buf_used = prev_count & 63U;
  s.count = prev_count + static_cast<std::uint32_t>(len);

  std::size_t offset = 0U;
  if (buf_used > 0U) {
    const std::size_t fill = std::min<std::size_t>(64U - buf_used, len);
    std::memcpy(s.buffer + buf_used, data, fill);
    buf_used += fill;
    offset += fill;
    if (buf_used == 64U) {
      Md5Transform(h, s.buffer);
      buf_used = 0U;
    }
  }

  while ((len - offset) >= 64U) {
    Md5Transform(h, data + offset);
    offset += 64U;
  }

  if (offset < len) {
    std::memcpy(s.buffer, data + offset, len - offset);
  }

  for (std::size_t i = 0U; i < 4U; ++i) {
    s.state[i] = h[i];
  }
}

void Md5FinalGuest(GuestXeCryptMd5State& s, std::uint8_t out_digest[16]) noexcept {
  std::uint32_t h[4]{
      s.state[0].Value(),
      s.state[1].Value(),
      s.state[2].Value(),
      s.state[3].Value(),
  };

  const std::uint32_t total_bytes = s.count.Value();
  const std::uint64_t total_bits = static_cast<std::uint64_t>(total_bytes) * 8ULL;
  std::size_t buf_used = total_bytes & 63U;

  s.buffer[buf_used++] = 0x80U;
  if (buf_used > 56U) {
    std::memset(s.buffer + buf_used, 0, 64U - buf_used);
    Md5Transform(h, s.buffer);
    buf_used = 0U;
  }
  std::memset(s.buffer + buf_used, 0, 56U - buf_used);
  base::StoreLittleEndian<std::uint64_t>(s.buffer + 56U, total_bits);
  Md5Transform(h, s.buffer);

  for (std::size_t i = 0U; i < 4U; ++i) {
    base::StoreLittleEndian<std::uint32_t>(out_digest + (i * 4U), h[i]);
    s.state[i] = h[i];
  }
}

// ============================================================================
// Clean-Room FIPS 180-4 SHA-256 Operating Directly on GuestXeCryptSha256State
// ============================================================================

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

void Sha256Transform(std::uint32_t state[8], const std::uint8_t block[64]) noexcept {
  std::uint32_t w[64]{};
  for (std::size_t i = 0U; i < 16U; ++i) {
    w[i] = base::LoadBigEndian<std::uint32_t>(block + (i * 4U));
  }
  for (std::size_t i = 16U; i < 64U; ++i) {
    const std::uint32_t s0 =
        std::rotr(w[i - 15U], 7) ^ std::rotr(w[i - 15U], 18) ^ (w[i - 15U] >> 3U);
    const std::uint32_t s1 =
        std::rotr(w[i - 2U], 17) ^ std::rotr(w[i - 2U], 19) ^ (w[i - 2U] >> 10U);
    w[i] = w[i - 16U] + s0 + w[i - 7U] + s1;
  }

  std::uint32_t a = state[0];
  std::uint32_t b = state[1];
  std::uint32_t c = state[2];
  std::uint32_t d = state[3];
  std::uint32_t e = state[4];
  std::uint32_t f = state[5];
  std::uint32_t g = state[6];
  std::uint32_t h = state[7];

  for (std::size_t i = 0U; i < 64U; ++i) {
    const std::uint32_t s1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
    const std::uint32_t ch = (e & f) ^ ((~e) & g);
    const std::uint32_t temp1 = h + s1 + ch + k_sha256_k[i] + w[i];
    const std::uint32_t s0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
    const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    const std::uint32_t temp2 = s0 + maj;

    h = g;
    g = f;
    f = e;
    e = d + temp1;
    d = c;
    c = b;
    b = a;
    a = temp1 + temp2;
  }

  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
  state[4] += e;
  state[5] += f;
  state[6] += g;
  state[7] += h;
}

void Sha256InitGuest(GuestXeCryptSha256State& s) noexcept {
  s.count = 0U;
  s.state[0] = 0x6A09E667U;
  s.state[1] = 0xBB67AE85U;
  s.state[2] = 0x3C6EF372U;
  s.state[3] = 0xA54FF53AU;
  s.state[4] = 0x510E527FU;
  s.state[5] = 0x9B05688CU;
  s.state[6] = 0x1F83D9ABU;
  s.state[7] = 0x5BE0CD19U;
  std::memset(s.buffer, 0, sizeof(s.buffer));
}

void Sha256UpdateGuest(GuestXeCryptSha256State& s, const std::uint8_t* data,
                       std::size_t len) noexcept {
  if (len == 0U || data == nullptr) {
    return;
  }
  std::uint32_t h[8]{};
  for (std::size_t i = 0U; i < 8U; ++i) {
    h[i] = s.state[i].Value();
  }

  const std::uint32_t prev_count = s.count.Value();
  std::size_t buf_used = prev_count & 63U;
  s.count = prev_count + static_cast<std::uint32_t>(len);

  std::size_t offset = 0U;
  if (buf_used > 0U) {
    const std::size_t fill = std::min<std::size_t>(64U - buf_used, len);
    std::memcpy(s.buffer + buf_used, data, fill);
    buf_used += fill;
    offset += fill;
    if (buf_used == 64U) {
      Sha256Transform(h, s.buffer);
      buf_used = 0U;
    }
  }

  while ((len - offset) >= 64U) {
    Sha256Transform(h, data + offset);
    offset += 64U;
  }

  if (offset < len) {
    std::memcpy(s.buffer, data + offset, len - offset);
  }

  for (std::size_t i = 0U; i < 8U; ++i) {
    s.state[i] = h[i];
  }
}

void Sha256FinalGuest(GuestXeCryptSha256State& s, std::uint8_t out_digest[32]) noexcept {
  std::uint32_t h[8]{};
  for (std::size_t i = 0U; i < 8U; ++i) {
    h[i] = s.state[i].Value();
  }

  const std::uint32_t total_bytes = s.count.Value();
  const std::uint64_t total_bits = static_cast<std::uint64_t>(total_bytes) * 8ULL;
  std::size_t buf_used = total_bytes & 63U;

  s.buffer[buf_used++] = 0x80U;
  if (buf_used > 56U) {
    std::memset(s.buffer + buf_used, 0, 64U - buf_used);
    Sha256Transform(h, s.buffer);
    buf_used = 0U;
  }
  std::memset(s.buffer + buf_used, 0, 56U - buf_used);
  base::StoreBigEndian<std::uint64_t>(s.buffer + 56U, total_bits);
  Sha256Transform(h, s.buffer);

  for (std::size_t i = 0U; i < 8U; ++i) {
    base::StoreBigEndian<std::uint32_t>(out_digest + (i * 4U), h[i]);
    s.state[i] = h[i];
  }
}

// ============================================================================
// Clean-Room FIPS 180-4 SHA-384 & SHA-512 on GuestXeCryptSha512State
// ============================================================================

constexpr std::array<std::uint64_t, 80> k_sha512_k = {
    0x428A2F98D728AE22ULL, 0x7137449123EF65CDULL, 0xB5C0FBCFEC4D3B2FULL, 0xE9B5DBA58189DBBCULL,
    0x3956C25BF348B538ULL, 0x59F111F1B605D019ULL, 0x923F82A4AF194F9BULL, 0xAB1C5ED5DA6D8118ULL,
    0xD807AA98A3030242ULL, 0x12835B0145706FBEULL, 0x243185BE4EE4B28CULL, 0x550C7DC3D5FFB4E2ULL,
    0x72BE5D74F27B896FULL, 0x80DEB1FE3B1696B1ULL, 0x9BDC06A725C71235ULL, 0xC19BF174CF692694ULL,
    0xE49B69C19EF14AD2ULL, 0xEFBE4786384F25E3ULL, 0x0FC19DC68B8CD5B5ULL, 0x240CA1CC77AC9C65ULL,
    0x2DE92C6F592B0275ULL, 0x4A7484AA6EA6E483ULL, 0x5CB0A9DCBD41FBD4ULL, 0x76F988DA831153B5ULL,
    0x983E5152EE66DFABULL, 0xA831C66D2DB43210ULL, 0xB00327C898FB213FULL, 0xBF597FC7BEEF0EE4ULL,
    0xC6E00BF33DA88FC2ULL, 0xD5A79147930AA725ULL, 0x06CA6351E003826FULL, 0x142929670A0E6E70ULL,
    0x27B70A8546D22FFCULL, 0x2E1B21385C26C926ULL, 0x4D2C6DFC5AC42AEDULL, 0x53380D139D95B3DFULL,
    0x650A73548BAF63DEULL, 0x766A0ABB3C77B2A8ULL, 0x81C2C92E47EDAEE6ULL, 0x92722C851482353BULL,
    0xA2BFE8A14CF10364ULL, 0xA81A664BBC423001ULL, 0xC24B8B70D0F89791ULL, 0xC76C51A30654BE30ULL,
    0xD192E819D6EF5218ULL, 0xD69906245565A910ULL, 0xF40E35855771202AULL, 0x106AA07032BBD1B8ULL,
    0x19A4C116B8D2D0C8ULL, 0x1E376C085141AB53ULL, 0x2748774CDF8EEB99ULL, 0x34B0BCB5E19B48A8ULL,
    0x391C0CB3C5C95A63ULL, 0x4ED8AA4AE3418ACBULL, 0x5B9CCA4F7763E373ULL, 0x682E6FF3D6B2B8A3ULL,
    0x748F82EE5DEFB2FCULL, 0x78A5636F43172F60ULL, 0x84C87814A1F0AB72ULL, 0x8CC702081A6439ECULL,
    0x90BEFFFA23631E28ULL, 0xA4506CEBDE82BDE9ULL, 0xBEF9A3F7B2C67915ULL, 0xC67178F2E372532BULL,
    0xCA273ECEEA26619CULL, 0xD186B8C721C0C207ULL, 0xEADA7DD6CDE0EB1EULL, 0xF57D4F7FEE6ED178ULL,
    0x06F067AA72176FBAULL, 0x0A637DC5A2C898A6ULL, 0x113F9804BEF90DAEULL, 0x1B710B35131C471BULL,
    0x28DB77F523047D84ULL, 0x32CAAB7B40C72493ULL, 0x3C9EBE0A15C9BEBCULL, 0x431D67C49C100D4CULL,
    0x4CC5D4BECB3E42B6ULL, 0x597F299CFC657E2AULL, 0x5FCB6FAB3AD6FAECULL, 0x6C44198C4A475817ULL,
};

void Sha512Transform(std::uint64_t state[8], const std::uint8_t block[128]) noexcept {
  std::uint64_t w[80]{};
  for (std::size_t i = 0U; i < 16U; ++i) {
    w[i] = base::LoadBigEndian<std::uint64_t>(block + (i * 8U));
  }
  for (std::size_t i = 16U; i < 80U; ++i) {
    const std::uint64_t s0 =
        std::rotr(w[i - 15U], 1) ^ std::rotr(w[i - 15U], 8) ^ (w[i - 15U] >> 7U);
    const std::uint64_t s1 =
        std::rotr(w[i - 2U], 19) ^ std::rotr(w[i - 2U], 61) ^ (w[i - 2U] >> 6U);
    w[i] = w[i - 16U] + s0 + w[i - 7U] + s1;
  }

  std::uint64_t a = state[0];
  std::uint64_t b = state[1];
  std::uint64_t c = state[2];
  std::uint64_t d = state[3];
  std::uint64_t e = state[4];
  std::uint64_t f = state[5];
  std::uint64_t g = state[6];
  std::uint64_t h = state[7];

  for (std::size_t i = 0U; i < 80U; ++i) {
    const std::uint64_t s1 = std::rotr(e, 14) ^ std::rotr(e, 18) ^ std::rotr(e, 41);
    const std::uint64_t ch = (e & f) ^ ((~e) & g);
    const std::uint64_t temp1 = h + s1 + ch + k_sha512_k[i] + w[i];
    const std::uint64_t s0 = std::rotr(a, 28) ^ std::rotr(a, 34) ^ std::rotr(a, 39);
    const std::uint64_t maj = (a & b) ^ (a & c) ^ (b & c);
    const std::uint64_t temp2 = s0 + maj;

    h = g;
    g = f;
    f = e;
    e = d + temp1;
    d = c;
    c = b;
    b = a;
    a = temp1 + temp2;
  }

  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
  state[4] += e;
  state[5] += f;
  state[6] += g;
  state[7] += h;
}

void Sha384InitGuest(GuestXeCryptSha512State& s) noexcept {
  s.count = 0ULL;
  s.state[0] = 0xCBBB9D5DC1059ED8ULL;
  s.state[1] = 0x629A292A367CD507ULL;
  s.state[2] = 0x9159015A3070DD17ULL;
  s.state[3] = 0x152FECD8F70E5939ULL;
  s.state[4] = 0x67332667FFC00B31ULL;
  s.state[5] = 0x8EB44A8768581511ULL;
  s.state[6] = 0xDB0C2E0D64F98FA7ULL;
  s.state[7] = 0x47B5481DBEFA4FA4ULL;
  std::memset(s.buffer, 0, sizeof(s.buffer));
}

void Sha512InitGuest(GuestXeCryptSha512State& s) noexcept {
  s.count = 0ULL;
  s.state[0] = 0x6A09E667F3BCC908ULL;
  s.state[1] = 0xBB67AE8584CAA73BULL;
  s.state[2] = 0x3C6EF372FE94F82BULL;
  s.state[3] = 0xA54FF53A5F1D36F1ULL;
  s.state[4] = 0x510E527FADE682D1ULL;
  s.state[5] = 0x9B05688C2B3E6C1FULL;
  s.state[6] = 0x1F83D9ABFB41BD6BULL;
  s.state[7] = 0x5BE0CD19137E2179ULL;
  std::memset(s.buffer, 0, sizeof(s.buffer));
}

void Sha512UpdateGuest(GuestXeCryptSha512State& s, const std::uint8_t* data,
                       std::size_t len) noexcept {
  if (len == 0U || data == nullptr) {
    return;
  }
  std::uint64_t h[8]{};
  for (std::size_t i = 0U; i < 8U; ++i) {
    h[i] = s.state[i].Value();
  }

  const std::uint64_t prev_count = s.count.Value();
  auto buf_used = static_cast<std::size_t>(prev_count & 127ULL);
  s.count = prev_count + static_cast<std::uint64_t>(len);

  std::size_t offset = 0U;
  if (buf_used > 0U) {
    const std::size_t fill = std::min<std::size_t>(128U - buf_used, len);
    std::memcpy(s.buffer + buf_used, data, fill);
    buf_used += fill;
    offset += fill;
    if (buf_used == 128U) {
      Sha512Transform(h, s.buffer);
      buf_used = 0U;
    }
  }

  while ((len - offset) >= 128U) {
    Sha512Transform(h, data + offset);
    offset += 128U;
  }

  if (offset < len) {
    std::memcpy(s.buffer, data + offset, len - offset);
  }

  for (std::size_t i = 0U; i < 8U; ++i) {
    s.state[i] = h[i];
  }
}

void Sha512FinalGuest(GuestXeCryptSha512State& s, std::uint8_t* out_digest,
                      std::size_t digest_words) noexcept {
  std::uint64_t h[8]{};
  for (std::size_t i = 0U; i < 8U; ++i) {
    h[i] = s.state[i].Value();
  }

  const std::uint64_t total_bytes = s.count.Value();
  const std::uint64_t total_bits_hi = total_bytes >> 61U;
  const std::uint64_t total_bits_lo = total_bytes << 3U;
  auto buf_used = static_cast<std::size_t>(total_bytes & 127ULL);

  s.buffer[buf_used++] = 0x80U;
  if (buf_used > 112U) {
    std::memset(s.buffer + buf_used, 0, 128U - buf_used);
    Sha512Transform(h, s.buffer);
    buf_used = 0U;
  }
  std::memset(s.buffer + buf_used, 0, 112U - buf_used);
  base::StoreBigEndian<std::uint64_t>(s.buffer + 112U, total_bits_hi);
  base::StoreBigEndian<std::uint64_t>(s.buffer + 120U, total_bits_lo);
  Sha512Transform(h, s.buffer);

  for (std::size_t i = 0U; i < 8U; ++i) {
    s.state[i] = h[i];
  }
  for (std::size_t i = 0U; i < digest_words; ++i) {
    base::StoreBigEndian<std::uint64_t>(out_digest + (i * 8U), h[i]);
  }
}

}  // namespace

// ============================================================================
// XeCrypt Cryptographic Suite (SHA-1, HMAC-SHA1, RotSumSha, AES-128, RC4, CSPRNG, RSA/BigNum)
// ============================================================================

namespace {

inline constexpr std::uint32_t k_xecrypt_chunk_bytes = 64U * 1024U;
inline constexpr std::uint32_t k_max_bignum_cqw = 64U;
inline constexpr std::uint32_t k_max_bignum_bytes = k_max_bignum_cqw * 8U;

void Rc4InitState(std::array<std::uint8_t, 256>& s, const std::uint8_t* key,
                  std::size_t key_len) noexcept {
  for (std::size_t i = 0U; i < 256U; ++i) {
    s[i] = static_cast<std::uint8_t>(i);
  }
  std::uint8_t j = 0U;
  for (std::size_t i = 0U; i < 256U; ++i) {
    j = static_cast<std::uint8_t>(j + s[i] + key[i % key_len]);
    std::swap(s[i], s[j]);
  }
}

void Rc4XorBytes(std::array<std::uint8_t, 256>& s, std::uint8_t& i_state, std::uint8_t& j_state,
                 std::uint8_t* data, std::size_t len) noexcept {
  std::uint8_t i = i_state;
  std::uint8_t j = j_state;
  for (std::size_t idx = 0U; idx < len; ++idx) {
    i = static_cast<std::uint8_t>(i + 1U);
    j = static_cast<std::uint8_t>(j + s[i]);
    std::swap(s[i], s[j]);
    data[idx] ^= s[static_cast<std::uint8_t>(s[i] + s[j])];
  }
  i_state = i;
  j_state = j;
}

void RotSumUpdateQwords(std::array<std::uint64_t, 4>& state, const std::uint8_t* bytes,
                        std::size_t byte_len) noexcept {
  std::uint64_t qw1 = state[0];
  std::uint64_t qw2 = state[1];
  std::uint64_t qw3 = state[2];
  std::uint64_t qw4 = state[3];
  const std::size_t qwords = byte_len / 8U;
  for (std::size_t i = 0U; i < qwords; ++i) {
    const auto tqw = base::LoadBigEndian<std::uint64_t>(bytes + (i * 8U));
    const std::uint64_t qw2_next = qw2 + tqw;
    if (qw2_next < tqw) {
      ++qw1;
    }
    qw2 = std::rotl(qw2_next, 29);

    const std::uint64_t qw4_next = qw4 - tqw;
    if (qw4 < tqw) {
      --qw3;
    }
    qw4 = std::rotl(qw4_next, 31);
  }
  state[0] = qw1;
  state[1] = qw2;
  state[2] = qw3;
  state[3] = qw4;
}

}  // namespace

void XeCryptShaInit(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  if (mem != nullptr && mem->IsInitialized() &&
      IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptShaState))) {
    GuestXeCryptShaState s{};
    Sha1InitGuest(s);
    mem->CopyToGuest(state_ptr, &s, sizeof(s));
  }
  ReturnU32(ctx, 0U);
}

void XeCryptShaUpdate(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t inp_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() || inp_size == 0U ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptShaState)) ||
      !IsGuestRangeReadable(*mem, inp_ptr, inp_size)) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestXeCryptShaState s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < inp_size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, inp_size - offset);
    mem->CopyFromGuest(chunk.data(), inp_ptr + offset, step);
    Sha1UpdateGuest(s, chunk.data(), step);
    offset += step;
  }
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptShaFinal(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptShaState))) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 20U) : 0U;
  if (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out)) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestXeCryptShaState s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::uint8_t digest[20]{};
  Sha1FinalGuest(s, digest);
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptSha(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnU32(ctx, 0U);
    return;
  }

  const std::uint32_t inp1 = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp1_size = ArgU32(ctx, 1U);
  const std::uint32_t inp2 = ArgGuestAddr(ctx, 2U);
  const std::uint32_t inp2_size = ArgU32(ctx, 3U);
  const std::uint32_t inp3 = ArgGuestAddr(ctx, 4U);
  const std::uint32_t inp3_size = ArgU32(ctx, 5U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 6U);
  const std::uint32_t out_size = ArgU32(ctx, 7U);

  const auto valid_in = [&](std::uint32_t ptr, std::uint32_t sz) noexcept {
    return (sz == 0U || ptr == 0U) || IsGuestRangeReadable(*mem, ptr, sz);
  };
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 20U) : 0U;
  if (!valid_in(inp1, inp1_size) || !valid_in(inp2, inp2_size) || !valid_in(inp3, inp3_size) ||
      (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out))) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestXeCryptShaState s{};
  Sha1InitGuest(s);

  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  const auto feed = [&](std::uint32_t ptr, std::uint32_t size) {
    if (ptr == 0U || size == 0U) {
      return;
    }
    std::uint32_t offset = 0U;
    while (offset < size) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
      mem->CopyFromGuest(chunk.data(), ptr + offset, step);
      Sha1UpdateGuest(s, chunk.data(), step);
      offset += step;
    }
  };
  feed(inp1, inp1_size);
  feed(inp2, inp2_size);
  feed(inp3, inp3_size);

  std::uint8_t digest[20]{};
  Sha1FinalGuest(s, digest);
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptRotSumSha(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnU32(ctx, 0U);
    return;
  }

  const std::uint32_t inp1 = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp1_size = ArgU32(ctx, 1U);
  const std::uint32_t inp2 = ArgGuestAddr(ctx, 2U);
  const std::uint32_t inp2_size = ArgU32(ctx, 3U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t out_size = ArgU32(ctx, 5U);

  const auto valid_in = [&](std::uint32_t ptr, std::uint32_t sz) noexcept {
    return (sz == 0U || ptr == 0U) || IsGuestRangeReadable(*mem, ptr, sz);
  };
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 20U) : 0U;
  if (!valid_in(inp1, inp1_size) || !valid_in(inp2, inp2_size) ||
      (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out))) {
    ReturnU32(ctx, 0U);
    return;
  }

  // Pass 1: stream big-endian 64-bit qwords of inp1 then inp2 into the 4-qword rotating sum.
  std::array<std::uint64_t, 4> rot_state{};
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  const auto feed_rotsum = [&](std::uint32_t ptr, std::uint32_t size) {
    if (ptr == 0U || size < 8U) {
      return;
    }
    const std::uint32_t qword_bytes = size & ~7U;
    std::uint32_t offset = 0U;
    while (offset < qword_bytes) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, qword_bytes - offset);
      mem->CopyFromGuest(chunk.data(), ptr + offset, step);
      RotSumUpdateQwords(rot_state, chunk.data(), step);
      offset += step;
    }
  };
  feed_rotsum(inp1, inp1_size);
  feed_rotsum(inp2, inp2_size);

  std::array<std::uint8_t, 32> rot_bytes{};
  std::array<std::uint8_t, 32> comp_rot_bytes{};
  for (std::size_t i = 0U; i < 4U; ++i) {
    base::StoreBigEndian<std::uint64_t>(rot_bytes.data() + (i * 8U), rot_state[i]);
    base::StoreBigEndian<std::uint64_t>(comp_rot_bytes.data() + (i * 8U), ~rot_state[i]);
  }

  // Pass 2: authentic Xbox 360 SHA-1(rot || rot || inp1 || inp2 || ~rot || ~rot).
  GuestXeCryptShaState sha{};
  Sha1InitGuest(sha);
  Sha1UpdateGuest(sha, rot_bytes.data(), rot_bytes.size());
  Sha1UpdateGuest(sha, rot_bytes.data(), rot_bytes.size());
  const auto feed_sha = [&](std::uint32_t ptr, std::uint32_t size) {
    if (ptr == 0U || size == 0U) {
      return;
    }
    std::uint32_t offset = 0U;
    while (offset < size) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
      mem->CopyFromGuest(chunk.data(), ptr + offset, step);
      Sha1UpdateGuest(sha, chunk.data(), step);
      offset += step;
    }
  };
  feed_sha(inp1, inp1_size);
  feed_sha(inp2, inp2_size);
  Sha1UpdateGuest(sha, comp_rot_bytes.data(), comp_rot_bytes.size());
  Sha1UpdateGuest(sha, comp_rot_bytes.data(), comp_rot_bytes.size());

  std::uint8_t digest[20]{};
  Sha1FinalGuest(sha, digest);
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptAesKey(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t key_ptr = ArgGuestAddr(ctx, 1U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptAesState)) ||
      !IsGuestRangeReadable(*mem, key_ptr, 16U)) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestXeCryptAesState s{};
  mem->CopyFromGuest(s.key, key_ptr, sizeof(s.key));
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptAesEcb(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 2U);
  const bool encrypt = ArgU32(ctx, 3U) != 0U;

  if (mem == nullptr || !mem->IsInitialized() || !IsGuestRangeReadable(*mem, state_ptr, 16U) ||
      !IsGuestRangeReadable(*mem, inp_ptr, 16U) || !IsGuestRangeWritable(*mem, out_ptr, 16U)) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::uint8_t key[16]{};
  std::uint8_t inp[16]{};
  std::uint8_t out[16]{};
  mem->CopyFromGuest(key, state_ptr, sizeof(key));
  mem->CopyFromGuest(inp, inp_ptr, sizeof(inp));

  std::size_t moved = 0U;
  const CCCryptorStatus st =
      CCCrypt(encrypt ? kCCEncrypt : kCCDecrypt, kCCAlgorithmAES128, kCCOptionECBMode, key,
              kCCKeySizeAES128, nullptr, inp, sizeof(inp), out, sizeof(out), &moved);
  if (st == kCCSuccess && moved == sizeof(out)) {
    mem->CopyToGuest(out_ptr, out, sizeof(out));
  }
  ReturnU32(ctx, 0U);
}

void XeCryptAesCbc(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t inp_size = ArgU32(ctx, 2U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t feed_iv_ptr = ArgGuestAddr(ctx, 4U);
  const bool encrypt = ArgU32(ctx, 5U) != 0U;

  // Xbox 360 XeCryptAesCbc operates strictly on whole 16-byte AES blocks (truncating any
  // trailing <16-byte remainder without failing the entire call).
  const std::uint32_t whole_bytes = inp_size & ~15U;
  if (mem == nullptr || !mem->IsInitialized() || whole_bytes == 0U ||
      !IsGuestRangeReadable(*mem, state_ptr, 16U) ||
      !IsGuestRangeReadable(*mem, inp_ptr, whole_bytes) ||
      !IsGuestRangeWritable(*mem, out_ptr, whole_bytes) ||
      (feed_iv_ptr != 0U && !IsGuestRangeWritable(*mem, feed_iv_ptr, 16U))) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::array<std::uint8_t, 16> key{};
  std::array<std::uint8_t, 16> iv{};
  mem->CopyFromGuest(key.data(), state_ptr, key.size());
  if (feed_iv_ptr != 0U) {
    mem->CopyFromGuest(iv.data(), feed_iv_ptr, iv.size());
  }

  const bool forward_overlap =
      (out_ptr > inp_ptr) &&
      (static_cast<std::uint64_t>(out_ptr) < static_cast<std::uint64_t>(inp_ptr) + whole_bytes);
  bool ok = true;
  if (forward_overlap) {
    constexpr std::uint32_t k_max_overlap_staging = 64U * 1024U * 1024U;
    if (whole_bytes > k_max_overlap_staging) {
      ReturnU32(ctx, 0U);
      return;
    }
    std::vector<std::uint8_t> staging(whole_bytes);
    mem->CopyFromGuest(staging.data(), inp_ptr, whole_bytes);
    const auto all = std::span<std::uint8_t>(staging.data(), whole_bytes);
    ok = encrypt ? Aes128CbcEncrypt(key, iv, all, all) : Aes128CbcDecrypt(key, iv, all, all);
    if (ok) {
      mem->CopyToGuest(out_ptr, staging.data(), whole_bytes);
    }
  } else {
    // Stream in fixed 64 KiB chunks (an exact multiple of the 16-byte AES block size) with IV
    // chained across chunks inside `Aes128CbcEncrypt`/`Aes128CbcDecrypt` (`[S7-KRN-03]`).
    std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
    std::uint32_t offset = 0U;
    while (offset < whole_bytes) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, whole_bytes - offset);
      mem->CopyFromGuest(chunk.data(), inp_ptr + offset, step);
      const auto slice = std::span<std::uint8_t>(chunk.data(), step);
      ok = encrypt ? Aes128CbcEncrypt(key, iv, slice, slice)
                   : Aes128CbcDecrypt(key, iv, slice, slice);
      if (!ok) {
        break;
      }
      mem->CopyToGuest(out_ptr + offset, chunk.data(), step);
      offset += step;
    }
  }
  if (ok && feed_iv_ptr != 0U) {
    mem->CopyToGuest(feed_iv_ptr, iv.data(), iv.size());
  }
  ReturnU32(ctx, 0U);
}

namespace {

[[nodiscard]] bool DesOrDes3CbcCryptSpan(CCAlgorithm alg, const std::uint8_t* key,
                                         std::size_t key_len, std::array<std::uint8_t, 8>& iv,
                                         std::span<std::uint8_t> buf, bool encrypt) noexcept {
  if (buf.empty() || (buf.size() % 8U) != 0U) {
    return false;
  }
  std::array<std::uint8_t, 8> next_iv{};
  if (!encrypt) {
    std::memcpy(next_iv.data(), buf.data() + (buf.size() - 8U), 8U);
  }
  std::size_t moved = 0U;
  const CCCryptorStatus st =
      CCCrypt(encrypt ? kCCEncrypt : kCCDecrypt, alg, /*options=*/0U, key, key_len, iv.data(),
              buf.data(), buf.size(), buf.data(), buf.size(), &moved);
  if (st != kCCSuccess || moved != buf.size()) {
    return false;
  }
  if (encrypt) {
    std::memcpy(iv.data(), buf.data() + (buf.size() - 8U), 8U);
  } else {
    iv = next_iv;
  }
  return true;
}

void ExecuteDesOrDes3Cbc(memory::Memory* mem, CCAlgorithm alg, const std::uint8_t* key,
                         std::size_t key_len, std::uint32_t inp_ptr, std::uint32_t inp_size,
                         std::uint32_t out_ptr, std::uint32_t feed_iv_ptr, bool encrypt) {
  const std::uint32_t whole_bytes = inp_size & ~7U;
  if (mem == nullptr || !mem->IsInitialized() || whole_bytes == 0U ||
      !IsGuestRangeReadable(*mem, inp_ptr, whole_bytes) ||
      !IsGuestRangeWritable(*mem, out_ptr, whole_bytes) ||
      (feed_iv_ptr != 0U && !IsGuestRangeWritable(*mem, feed_iv_ptr, 8U))) {
    return;
  }

  std::array<std::uint8_t, 8> iv{};
  if (feed_iv_ptr != 0U) {
    mem->CopyFromGuest(iv.data(), feed_iv_ptr, iv.size());
  }

  const bool forward_overlap =
      (out_ptr > inp_ptr) &&
      (static_cast<std::uint64_t>(out_ptr) < static_cast<std::uint64_t>(inp_ptr) + whole_bytes);
  bool ok = true;
  if (forward_overlap) {
    constexpr std::uint32_t k_max_overlap_staging = 64U * 1024U * 1024U;
    if (whole_bytes > k_max_overlap_staging) {
      return;
    }
    std::vector<std::uint8_t> staging(whole_bytes);
    mem->CopyFromGuest(staging.data(), inp_ptr, whole_bytes);
    ok = DesOrDes3CbcCryptSpan(alg, key, key_len, iv,
                               std::span<std::uint8_t>(staging.data(), whole_bytes), encrypt);
    if (ok) {
      mem->CopyToGuest(out_ptr, staging.data(), whole_bytes);
    }
  } else {
    std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
    std::uint32_t offset = 0U;
    while (offset < whole_bytes) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, whole_bytes - offset);
      mem->CopyFromGuest(chunk.data(), inp_ptr + offset, step);
      ok = DesOrDes3CbcCryptSpan(alg, key, key_len, iv, std::span<std::uint8_t>(chunk.data(), step),
                                 encrypt);
      if (!ok) {
        break;
      }
      mem->CopyToGuest(out_ptr + offset, chunk.data(), step);
      offset += step;
    }
  }
  if (ok && feed_iv_ptr != 0U) {
    mem->CopyToGuest(feed_iv_ptr, iv.data(), iv.size());
  }
}

void PrepareHmacShaKeyBlock(const memory::Memory& mem, std::uint32_t key_ptr,
                            std::uint32_t key_size, std::array<std::uint8_t, 64>& out_k0) {
  out_k0.fill(0U);
  if (key_ptr == 0U || key_size == 0U) {
    return;
  }
  if (key_size <= out_k0.size()) {
    mem.CopyFromGuest(out_k0.data(), key_ptr, key_size);
    return;
  }
  GuestXeCryptShaState key_sha{};
  Sha1InitGuest(key_sha);
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < key_size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, key_size - offset);
    mem.CopyFromGuest(chunk.data(), key_ptr + offset, step);
    Sha1UpdateGuest(key_sha, chunk.data(), step);
    offset += step;
  }
  Sha1FinalGuest(key_sha, out_k0.data());
}

void PrepareHmacMd5KeyBlock(const memory::Memory& mem, std::uint32_t key_ptr,
                            std::uint32_t key_size, std::array<std::uint8_t, 64>& out_k0) {
  out_k0.fill(0U);
  if (key_ptr == 0U || key_size == 0U) {
    return;
  }
  if (key_size <= out_k0.size()) {
    mem.CopyFromGuest(out_k0.data(), key_ptr, key_size);
    return;
  }
  GuestXeCryptMd5State key_md5{};
  Md5InitGuest(key_md5);
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < key_size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, key_size - offset);
    mem.CopyFromGuest(chunk.data(), key_ptr + offset, step);
    Md5UpdateGuest(key_md5, chunk.data(), step);
    offset += step;
  }
  Md5FinalGuest(key_md5, out_k0.data());
}

void HmacShaInitFromKeyBlock(GuestXeCryptHmacShaState& s,
                             const std::array<std::uint8_t, 64>& k0) noexcept {
  std::array<std::uint8_t, 64> ipad{};
  std::array<std::uint8_t, 64> opad{};
  for (std::size_t i = 0U; i < 64U; ++i) {
    ipad[i] = static_cast<std::uint8_t>(k0[i] ^ 0x36U);
    opad[i] = static_cast<std::uint8_t>(k0[i] ^ 0x5CU);
  }
  Sha1InitGuest(s.sha_state[0]);
  Sha1UpdateGuest(s.sha_state[0], ipad.data(), ipad.size());
  Sha1InitGuest(s.sha_state[1]);
  Sha1UpdateGuest(s.sha_state[1], opad.data(), opad.size());
}

void HmacMd5InitFromKeyBlock(GuestXeCryptHmacMd5State& s,
                             const std::array<std::uint8_t, 64>& k0) noexcept {
  std::array<std::uint8_t, 64> ipad{};
  std::array<std::uint8_t, 64> opad{};
  for (std::size_t i = 0U; i < 64U; ++i) {
    ipad[i] = static_cast<std::uint8_t>(k0[i] ^ 0x36U);
    opad[i] = static_cast<std::uint8_t>(k0[i] ^ 0x5CU);
  }
  Md5InitGuest(s.md5_state[0]);
  Md5UpdateGuest(s.md5_state[0], ipad.data(), ipad.size());
  Md5InitGuest(s.md5_state[1]);
  Md5UpdateGuest(s.md5_state[1], opad.data(), opad.size());
}

}  // namespace

void XeCryptDesKey(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t key_ptr = ArgGuestAddr(ctx, 1U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptDesState)) ||
      !IsGuestRangeReadable(*mem, key_ptr, 8U)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptDesState s{};
  mem->CopyFromGuest(s.key, key_ptr, sizeof(s.key));
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptDesEcb(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 2U);
  const bool encrypt = ArgU32(ctx, 3U) != 0U;
  if (mem == nullptr || !mem->IsInitialized() || !IsGuestRangeReadable(*mem, state_ptr, 8U) ||
      !IsGuestRangeReadable(*mem, inp_ptr, 8U) || !IsGuestRangeWritable(*mem, out_ptr, 8U)) {
    ReturnU32(ctx, 0U);
    return;
  }
  std::uint8_t key[8]{};
  std::uint8_t inp[8]{};
  std::uint8_t out[8]{};
  mem->CopyFromGuest(key, state_ptr, sizeof(key));
  mem->CopyFromGuest(inp, inp_ptr, sizeof(inp));
  std::size_t moved = 0U;
  const CCCryptorStatus st =
      CCCrypt(encrypt ? kCCEncrypt : kCCDecrypt, kCCAlgorithmDES, kCCOptionECBMode, key,
              kCCKeySizeDES, nullptr, inp, sizeof(inp), out, sizeof(out), &moved);
  if (st == kCCSuccess && moved == sizeof(out)) {
    mem->CopyToGuest(out_ptr, out, sizeof(out));
  }
  ReturnU32(ctx, 0U);
}

void XeCryptDesCbc(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t inp_size = ArgU32(ctx, 2U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t feed_iv_ptr = ArgGuestAddr(ctx, 4U);
  const bool encrypt = ArgU32(ctx, 5U) != 0U;
  if (mem != nullptr && mem->IsInitialized() && IsGuestRangeReadable(*mem, state_ptr, 8U)) {
    std::uint8_t key[8]{};
    mem->CopyFromGuest(key, state_ptr, sizeof(key));
    ExecuteDesOrDes3Cbc(mem, kCCAlgorithmDES, key, kCCKeySizeDES, inp_ptr, inp_size, out_ptr,
                        feed_iv_ptr, encrypt);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptDes3Key(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t key_ptr = ArgGuestAddr(ctx, 1U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptDes3State)) ||
      !IsGuestRangeReadable(*mem, key_ptr, 24U)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptDes3State s{};
  std::uint8_t key24[24]{};
  mem->CopyFromGuest(key24, key_ptr, sizeof(key24));
  std::memcpy(s.des_state[0].key, key24 + 0U, 8U);
  std::memcpy(s.des_state[1].key, key24 + 8U, 8U);
  std::memcpy(s.des_state[2].key, key24 + 16U, 8U);
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptDes3Ecb(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 2U);
  const bool encrypt = ArgU32(ctx, 3U) != 0U;
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeReadable(*mem, state_ptr, sizeof(GuestXeCryptDes3State)) ||
      !IsGuestRangeReadable(*mem, inp_ptr, 8U) || !IsGuestRangeWritable(*mem, out_ptr, 8U)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptDes3State s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::uint8_t key24[24]{};
  std::memcpy(key24 + 0U, s.des_state[0].key, 8U);
  std::memcpy(key24 + 8U, s.des_state[1].key, 8U);
  std::memcpy(key24 + 16U, s.des_state[2].key, 8U);

  std::uint8_t inp[8]{};
  std::uint8_t out[8]{};
  mem->CopyFromGuest(inp, inp_ptr, sizeof(inp));
  std::size_t moved = 0U;
  const CCCryptorStatus st =
      CCCrypt(encrypt ? kCCEncrypt : kCCDecrypt, kCCAlgorithm3DES, kCCOptionECBMode, key24,
              kCCKeySize3DES, nullptr, inp, sizeof(inp), out, sizeof(out), &moved);
  if (st == kCCSuccess && moved == sizeof(out)) {
    mem->CopyToGuest(out_ptr, out, sizeof(out));
  }
  ReturnU32(ctx, 0U);
}

void XeCryptDes3Cbc(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t inp_size = ArgU32(ctx, 2U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t feed_iv_ptr = ArgGuestAddr(ctx, 4U);
  const bool encrypt = ArgU32(ctx, 5U) != 0U;
  if (mem != nullptr && mem->IsInitialized() &&
      IsGuestRangeReadable(*mem, state_ptr, sizeof(GuestXeCryptDes3State))) {
    GuestXeCryptDes3State s{};
    mem->CopyFromGuest(&s, state_ptr, sizeof(s));
    std::uint8_t key24[24]{};
    std::memcpy(key24 + 0U, s.des_state[0].key, 8U);
    std::memcpy(key24 + 8U, s.des_state[1].key, 8U);
    std::memcpy(key24 + 16U, s.des_state[2].key, 8U);
    ExecuteDesOrDes3Cbc(mem, kCCAlgorithm3DES, key24, kCCKeySize3DES, inp_ptr, inp_size, out_ptr,
                        feed_iv_ptr, encrypt);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptMd5Init(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  if (mem != nullptr && mem->IsInitialized() &&
      IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptMd5State))) {
    GuestXeCryptMd5State s{};
    Md5InitGuest(s);
    mem->CopyToGuest(state_ptr, &s, sizeof(s));
  }
  ReturnU32(ctx, 0U);
}

void XeCryptMd5Update(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t inp_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() || inp_size == 0U ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptMd5State)) ||
      !IsGuestRangeReadable(*mem, inp_ptr, inp_size)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptMd5State s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < inp_size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, inp_size - offset);
    mem->CopyFromGuest(chunk.data(), inp_ptr + offset, step);
    Md5UpdateGuest(s, chunk.data(), step);
    offset += step;
  }
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptMd5Final(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptMd5State))) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 16U) : 0U;
  if (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptMd5State s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::uint8_t digest[16]{};
  Md5FinalGuest(s, digest);
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptMd5(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t inp1 = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp1_size = ArgU32(ctx, 1U);
  const std::uint32_t inp2 = ArgGuestAddr(ctx, 2U);
  const std::uint32_t inp2_size = ArgU32(ctx, 3U);
  const std::uint32_t inp3 = ArgGuestAddr(ctx, 4U);
  const std::uint32_t inp3_size = ArgU32(ctx, 5U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 6U);
  const std::uint32_t out_size = ArgU32(ctx, 7U);

  const auto valid_in = [&](std::uint32_t ptr, std::uint32_t sz) noexcept {
    return (sz == 0U || ptr == 0U) || IsGuestRangeReadable(*mem, ptr, sz);
  };
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 16U) : 0U;
  if (!valid_in(inp1, inp1_size) || !valid_in(inp2, inp2_size) || !valid_in(inp3, inp3_size) ||
      (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out))) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestXeCryptMd5State s{};
  Md5InitGuest(s);
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  const auto feed = [&](std::uint32_t ptr, std::uint32_t size) {
    if (ptr == 0U || size == 0U) {
      return;
    }
    std::uint32_t offset = 0U;
    while (offset < size) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
      mem->CopyFromGuest(chunk.data(), ptr + offset, step);
      Md5UpdateGuest(s, chunk.data(), step);
      offset += step;
    }
  };
  feed(inp1, inp1_size);
  feed(inp2, inp2_size);
  feed(inp3, inp3_size);

  std::uint8_t digest[16]{};
  Md5FinalGuest(s, digest);
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptSha256Init(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  if (mem != nullptr && mem->IsInitialized() &&
      IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptSha256State))) {
    GuestXeCryptSha256State s{};
    Sha256InitGuest(s);
    mem->CopyToGuest(state_ptr, &s, sizeof(s));
  }
  ReturnU32(ctx, 0U);
}

void XeCryptSha256Update(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t inp_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() || inp_size == 0U ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptSha256State)) ||
      !IsGuestRangeReadable(*mem, inp_ptr, inp_size)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptSha256State s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < inp_size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, inp_size - offset);
    mem->CopyFromGuest(chunk.data(), inp_ptr + offset, step);
    Sha256UpdateGuest(s, chunk.data(), step);
    offset += step;
  }
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptSha256Final(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptSha256State))) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 32U) : 0U;
  if (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptSha256State s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::uint8_t digest[32]{};
  Sha256FinalGuest(s, digest);
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptSha256(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t inp1 = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp1_size = ArgU32(ctx, 1U);
  const std::uint32_t inp2 = ArgGuestAddr(ctx, 2U);
  const std::uint32_t inp2_size = ArgU32(ctx, 3U);
  const std::uint32_t inp3 = ArgGuestAddr(ctx, 4U);
  const std::uint32_t inp3_size = ArgU32(ctx, 5U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 6U);
  const std::uint32_t out_size = ArgU32(ctx, 7U);

  const auto valid_in = [&](std::uint32_t ptr, std::uint32_t sz) noexcept {
    return (sz == 0U || ptr == 0U) || IsGuestRangeReadable(*mem, ptr, sz);
  };
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 32U) : 0U;
  if (!valid_in(inp1, inp1_size) || !valid_in(inp2, inp2_size) || !valid_in(inp3, inp3_size) ||
      (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out))) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestXeCryptSha256State s{};
  Sha256InitGuest(s);
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  const auto feed = [&](std::uint32_t ptr, std::uint32_t size) {
    if (ptr == 0U || size == 0U) {
      return;
    }
    std::uint32_t offset = 0U;
    while (offset < size) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
      mem->CopyFromGuest(chunk.data(), ptr + offset, step);
      Sha256UpdateGuest(s, chunk.data(), step);
      offset += step;
    }
  };
  feed(inp1, inp1_size);
  feed(inp2, inp2_size);
  feed(inp3, inp3_size);

  std::uint8_t digest[32]{};
  Sha256FinalGuest(s, digest);
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptSha384Init(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  if (mem != nullptr && mem->IsInitialized() &&
      IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptSha512State))) {
    GuestXeCryptSha512State s{};
    Sha384InitGuest(s);
    mem->CopyToGuest(state_ptr, &s, sizeof(s));
  }
  ReturnU32(ctx, 0U);
}

void XeCryptSha384Update(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  XeCryptSha512Update(ks, ctx);
}

void XeCryptSha384Final(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptSha512State))) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 48U) : 0U;
  if (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptSha512State s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::uint8_t digest[48]{};
  Sha512FinalGuest(s, digest, 6U);
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptSha384(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t inp1 = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp1_size = ArgU32(ctx, 1U);
  const std::uint32_t inp2 = ArgGuestAddr(ctx, 2U);
  const std::uint32_t inp2_size = ArgU32(ctx, 3U);
  const std::uint32_t inp3 = ArgGuestAddr(ctx, 4U);
  const std::uint32_t inp3_size = ArgU32(ctx, 5U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 6U);
  const std::uint32_t out_size = ArgU32(ctx, 7U);

  const auto valid_in = [&](std::uint32_t ptr, std::uint32_t sz) noexcept {
    return (sz == 0U || ptr == 0U) || IsGuestRangeReadable(*mem, ptr, sz);
  };
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 48U) : 0U;
  if (!valid_in(inp1, inp1_size) || !valid_in(inp2, inp2_size) || !valid_in(inp3, inp3_size) ||
      (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out))) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestXeCryptSha512State s{};
  Sha384InitGuest(s);
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  const auto feed = [&](std::uint32_t ptr, std::uint32_t size) {
    if (ptr == 0U || size == 0U) {
      return;
    }
    std::uint32_t offset = 0U;
    while (offset < size) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
      mem->CopyFromGuest(chunk.data(), ptr + offset, step);
      Sha512UpdateGuest(s, chunk.data(), step);
      offset += step;
    }
  };
  feed(inp1, inp1_size);
  feed(inp2, inp2_size);
  feed(inp3, inp3_size);

  std::uint8_t digest[48]{};
  Sha512FinalGuest(s, digest, 6U);
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptSha512Init(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  if (mem != nullptr && mem->IsInitialized() &&
      IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptSha512State))) {
    GuestXeCryptSha512State s{};
    Sha512InitGuest(s);
    mem->CopyToGuest(state_ptr, &s, sizeof(s));
  }
  ReturnU32(ctx, 0U);
}

void XeCryptSha512Update(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t inp_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() || inp_size == 0U ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptSha512State)) ||
      !IsGuestRangeReadable(*mem, inp_ptr, inp_size)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptSha512State s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < inp_size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, inp_size - offset);
    mem->CopyFromGuest(chunk.data(), inp_ptr + offset, step);
    Sha512UpdateGuest(s, chunk.data(), step);
    offset += step;
  }
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptSha512Final(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptSha512State))) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 64U) : 0U;
  if (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptSha512State s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::uint8_t digest[64]{};
  Sha512FinalGuest(s, digest, 8U);
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptSha512(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t inp1 = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp1_size = ArgU32(ctx, 1U);
  const std::uint32_t inp2 = ArgGuestAddr(ctx, 2U);
  const std::uint32_t inp2_size = ArgU32(ctx, 3U);
  const std::uint32_t inp3 = ArgGuestAddr(ctx, 4U);
  const std::uint32_t inp3_size = ArgU32(ctx, 5U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 6U);
  const std::uint32_t out_size = ArgU32(ctx, 7U);

  const auto valid_in = [&](std::uint32_t ptr, std::uint32_t sz) noexcept {
    return (sz == 0U || ptr == 0U) || IsGuestRangeReadable(*mem, ptr, sz);
  };
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 64U) : 0U;
  if (!valid_in(inp1, inp1_size) || !valid_in(inp2, inp2_size) || !valid_in(inp3, inp3_size) ||
      (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out))) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestXeCryptSha512State s{};
  Sha512InitGuest(s);
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  const auto feed = [&](std::uint32_t ptr, std::uint32_t size) {
    if (ptr == 0U || size == 0U) {
      return;
    }
    std::uint32_t offset = 0U;
    while (offset < size) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
      mem->CopyFromGuest(chunk.data(), ptr + offset, step);
      Sha512UpdateGuest(s, chunk.data(), step);
      offset += step;
    }
  };
  feed(inp1, inp1_size);
  feed(inp2, inp2_size);
  feed(inp3, inp3_size);

  std::uint8_t digest[64]{};
  Sha512FinalGuest(s, digest, 8U);
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, digest, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptHmacMd5Init(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t key_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t key_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptHmacMd5State)) ||
      (key_size > 0U && key_ptr != 0U && !IsGuestRangeReadable(*mem, key_ptr, key_size))) {
    ReturnU32(ctx, 0U);
    return;
  }
  std::array<std::uint8_t, 64> k0{};
  PrepareHmacMd5KeyBlock(*mem, key_ptr, key_size, k0);
  GuestXeCryptHmacMd5State s{};
  HmacMd5InitFromKeyBlock(s, k0);
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptHmacMd5Update(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t inp_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() || inp_size == 0U ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptHmacMd5State)) ||
      !IsGuestRangeReadable(*mem, inp_ptr, inp_size)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptHmacMd5State s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < inp_size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, inp_size - offset);
    mem->CopyFromGuest(chunk.data(), inp_ptr + offset, step);
    Md5UpdateGuest(s.md5_state[0], chunk.data(), step);
    offset += step;
  }
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptHmacMd5Final(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptHmacMd5State))) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 16U) : 0U;
  if (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptHmacMd5State s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::uint8_t inner_digest[16]{};
  Md5FinalGuest(s.md5_state[0], inner_digest);
  Md5UpdateGuest(s.md5_state[1], inner_digest, sizeof(inner_digest));
  std::uint8_t mac[16]{};
  Md5FinalGuest(s.md5_state[1], mac);
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, mac, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptHmacMd5(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t key_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t key_size = ArgU32(ctx, 1U);
  const std::uint32_t inp1 = ArgGuestAddr(ctx, 2U);
  const std::uint32_t inp1_size = ArgU32(ctx, 3U);
  const std::uint32_t inp2 = ArgGuestAddr(ctx, 4U);
  const std::uint32_t inp2_size = ArgU32(ctx, 5U);
  const std::uint32_t inp3 = ArgGuestAddr(ctx, 6U);
  const std::uint32_t inp3_size = ArgU32(ctx, 7U);
  const std::uint32_t out_ptr = ArgU32(*mem, ctx, 8U);
  const std::uint32_t out_size = ArgU32(*mem, ctx, 9U);

  const auto valid_in = [&](std::uint32_t ptr, std::uint32_t sz) noexcept {
    return (sz == 0U || ptr == 0U) || IsGuestRangeReadable(*mem, ptr, sz);
  };
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 16U) : 0U;
  if (!valid_in(key_ptr, key_size) || !valid_in(inp1, inp1_size) || !valid_in(inp2, inp2_size) ||
      !valid_in(inp3, inp3_size) ||
      (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out))) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::array<std::uint8_t, 64> k0{};
  PrepareHmacMd5KeyBlock(*mem, key_ptr, key_size, k0);
  GuestXeCryptHmacMd5State s{};
  HmacMd5InitFromKeyBlock(s, k0);

  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  const auto feed = [&](std::uint32_t ptr, std::uint32_t size) {
    if (ptr == 0U || size == 0U) {
      return;
    }
    std::uint32_t offset = 0U;
    while (offset < size) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
      mem->CopyFromGuest(chunk.data(), ptr + offset, step);
      Md5UpdateGuest(s.md5_state[0], chunk.data(), step);
      offset += step;
    }
  };
  feed(inp1, inp1_size);
  feed(inp2, inp2_size);
  feed(inp3, inp3_size);

  std::uint8_t inner_digest[16]{};
  Md5FinalGuest(s.md5_state[0], inner_digest);
  Md5UpdateGuest(s.md5_state[1], inner_digest, sizeof(inner_digest));
  std::uint8_t mac[16]{};
  Md5FinalGuest(s.md5_state[1], mac);
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, mac, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptHmacShaInit(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t key_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t key_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptHmacShaState)) ||
      (key_size > 0U && key_ptr != 0U && !IsGuestRangeReadable(*mem, key_ptr, key_size))) {
    ReturnU32(ctx, 0U);
    return;
  }
  std::array<std::uint8_t, 64> k0{};
  PrepareHmacShaKeyBlock(*mem, key_ptr, key_size, k0);
  GuestXeCryptHmacShaState s{};
  HmacShaInitFromKeyBlock(s, k0);
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptHmacShaUpdate(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t inp_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t inp_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() || inp_size == 0U ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptHmacShaState)) ||
      !IsGuestRangeReadable(*mem, inp_ptr, inp_size)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptHmacShaState s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < inp_size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, inp_size - offset);
    mem->CopyFromGuest(chunk.data(), inp_ptr + offset, step);
    Sha1UpdateGuest(s.sha_state[0], chunk.data(), step);
    offset += step;
  }
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  ReturnU32(ctx, 0U);
}

void XeCryptHmacShaFinal(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_size = ArgU32(ctx, 2U);
  if (mem == nullptr || !mem->IsInitialized() ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptHmacShaState))) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 20U) : 0U;
  if (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out)) {
    ReturnU32(ctx, 0U);
    return;
  }
  GuestXeCryptHmacShaState s{};
  mem->CopyFromGuest(&s, state_ptr, sizeof(s));
  std::uint8_t inner_digest[20]{};
  Sha1FinalGuest(s.sha_state[0], inner_digest);
  Sha1UpdateGuest(s.sha_state[1], inner_digest, sizeof(inner_digest));
  std::uint8_t mac[20]{};
  Sha1FinalGuest(s.sha_state[1], mac);
  mem->CopyToGuest(state_ptr, &s, sizeof(s));
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, mac, copy_out);
  }
  ReturnU32(ctx, 0U);
}

void XeCryptHmacShaVerify(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t key_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t key_size = ArgU32(ctx, 1U);
  const std::uint32_t inp1 = ArgGuestAddr(ctx, 2U);
  const std::uint32_t inp1_size = ArgU32(ctx, 3U);
  const std::uint32_t inp2 = ArgGuestAddr(ctx, 4U);
  const std::uint32_t inp2_size = ArgU32(ctx, 5U);
  const std::uint32_t inp3 = ArgGuestAddr(ctx, 6U);
  const std::uint32_t inp3_size = ArgU32(ctx, 7U);
  const std::uint32_t ver_ptr = ArgU32(*mem, ctx, 8U);
  const std::uint32_t ver_size = ArgU32(*mem, ctx, 9U);

  const auto valid_in = [&](std::uint32_t ptr, std::uint32_t sz) noexcept {
    return (sz == 0U || ptr == 0U) || IsGuestRangeReadable(*mem, ptr, sz);
  };
  const std::uint32_t cmp_len = std::min<std::uint32_t>(ver_size, 20U);
  if (cmp_len == 0U || ver_ptr == 0U || !valid_in(key_ptr, key_size) ||
      !valid_in(inp1, inp1_size) || !valid_in(inp2, inp2_size) || !valid_in(inp3, inp3_size) ||
      !IsGuestRangeReadable(*mem, ver_ptr, cmp_len)) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::array<std::uint8_t, 64> k0{};
  PrepareHmacShaKeyBlock(*mem, key_ptr, key_size, k0);
  GuestXeCryptHmacShaState s{};
  HmacShaInitFromKeyBlock(s, k0);

  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  const auto feed = [&](std::uint32_t ptr, std::uint32_t size) {
    if (ptr == 0U || size == 0U) {
      return;
    }
    std::uint32_t offset = 0U;
    while (offset < size) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
      mem->CopyFromGuest(chunk.data(), ptr + offset, step);
      Sha1UpdateGuest(s.sha_state[0], chunk.data(), step);
      offset += step;
    }
  };
  feed(inp1, inp1_size);
  feed(inp2, inp2_size);
  feed(inp3, inp3_size);

  std::uint8_t inner_digest[20]{};
  Sha1FinalGuest(s.sha_state[0], inner_digest);
  Sha1UpdateGuest(s.sha_state[1], inner_digest, sizeof(inner_digest));
  std::uint8_t mac[20]{};
  Sha1FinalGuest(s.sha_state[1], mac);

  std::uint8_t expected[20]{};
  mem->CopyFromGuest(expected, ver_ptr, cmp_len);
  std::uint8_t diff = 0U;
  for (std::uint32_t i = 0U; i < cmp_len; ++i) {
    diff |= static_cast<std::uint8_t>(mac[i] ^ expected[i]);
  }
  ReturnU32(ctx, (diff == 0U) ? 1U : 0U);
}

void XeCryptRc4Key(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t key_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t key_size = ArgU32(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || key_size == 0U ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptRc4State)) ||
      !IsGuestRangeReadable(*mem, key_ptr, key_size)) {
    ReturnU32(ctx, 0U);
    return;
  }

  // RC4 KSA indexes `key[i % key_size]` strictly for `i in [0, 255]`, so at most 256 key bytes
  // are ever consumed.
  const std::uint32_t eff_key_len = std::min<std::uint32_t>(key_size, 256U);
  std::array<std::uint8_t, 256> key{};
  mem->CopyFromGuest(key.data(), key_ptr, eff_key_len);

  std::array<std::uint8_t, 256> s{};
  Rc4InitState(s, key.data(), eff_key_len);

  GuestXeCryptRc4State rc4{};
  std::memcpy(rc4.s, s.data(), sizeof(rc4.s));
  rc4.i = 0U;
  rc4.j = 0U;
  mem->CopyToGuest(state_ptr, &rc4, sizeof(rc4));
  ReturnU32(ctx, 0U);
}

void XeCryptRc4Ecb(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t buf_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t size = ArgU32(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || size == 0U ||
      !IsGuestRangeWritable(*mem, state_ptr, sizeof(GuestXeCryptRc4State)) ||
      !IsGuestRangeWritable(*mem, buf_ptr, size)) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestXeCryptRc4State rc4{};
  mem->CopyFromGuest(&rc4, state_ptr, sizeof(rc4));
  std::array<std::uint8_t, 256> s{};
  std::memcpy(s.data(), rc4.s, sizeof(rc4.s));

  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
    mem->CopyFromGuest(chunk.data(), buf_ptr + offset, step);
    Rc4XorBytes(s, rc4.i, rc4.j, chunk.data(), step);
    mem->CopyToGuest(buf_ptr + offset, chunk.data(), step);
    offset += step;
  }

  std::memcpy(rc4.s, s.data(), sizeof(rc4.s));
  mem->CopyToGuest(state_ptr, &rc4, sizeof(rc4));
  ReturnU32(ctx, 0U);
}

void XeCryptRc4(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t key_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t key_size = ArgU32(ctx, 1U);
  const std::uint32_t buf_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t size = ArgU32(ctx, 3U);

  if (mem == nullptr || !mem->IsInitialized() || key_size == 0U || size == 0U ||
      !IsGuestRangeReadable(*mem, key_ptr, key_size) ||
      !IsGuestRangeWritable(*mem, buf_ptr, size)) {
    ReturnU32(ctx, 0U);
    return;
  }

  const std::uint32_t eff_key_len = std::min<std::uint32_t>(key_size, 256U);
  std::array<std::uint8_t, 256> key{};
  mem->CopyFromGuest(key.data(), key_ptr, eff_key_len);

  std::array<std::uint8_t, 256> s{};
  Rc4InitState(s, key.data(), eff_key_len);
  std::uint8_t i_state = 0U;
  std::uint8_t j_state = 0U;

  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
    mem->CopyFromGuest(chunk.data(), buf_ptr + offset, step);
    Rc4XorBytes(s, i_state, j_state, chunk.data(), step);
    mem->CopyToGuest(buf_ptr + offset, chunk.data(), step);
    offset += step;
  }
  ReturnU32(ctx, 0U);
}

void XeCryptRandom(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t size = ArgU32(ctx, 1U);

  if (mem == nullptr || !mem->IsInitialized() || size == 0U ||
      !IsGuestRangeWritable(*mem, out_ptr, size)) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::uint32_t offset = 0U;
  while (offset < size) {
    const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
    ::arc4random_buf(chunk.data(), step);
    mem->CopyToGuest(out_ptr + offset, chunk.data(), step);
    offset += step;
  }
  ReturnU32(ctx, 0U);
}

void XeCryptHmacSha(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnU32(ctx, 0U);
    return;
  }

  const std::uint32_t key_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t key_size = ArgU32(ctx, 1U);
  const std::uint32_t inp1 = ArgGuestAddr(ctx, 2U);
  const std::uint32_t inp1_size = ArgU32(ctx, 3U);
  const std::uint32_t inp2 = ArgGuestAddr(ctx, 4U);
  const std::uint32_t inp2_size = ArgU32(ctx, 5U);
  const std::uint32_t inp3 = ArgGuestAddr(ctx, 6U);
  const std::uint32_t inp3_size = ArgU32(ctx, 7U);
  const std::uint32_t out_ptr = ArgU32(*mem, ctx, 8U);
  const std::uint32_t out_size = ArgU32(*mem, ctx, 9U);

  const auto valid_in = [&](std::uint32_t ptr, std::uint32_t sz) noexcept {
    return (sz == 0U || ptr == 0U) || IsGuestRangeReadable(*mem, ptr, sz);
  };
  const std::uint32_t copy_out =
      (out_ptr != 0U && out_size > 0U) ? std::min<std::uint32_t>(out_size, 20U) : 0U;
  if (!valid_in(key_ptr, key_size) || !valid_in(inp1, inp1_size) || !valid_in(inp2, inp2_size) ||
      !valid_in(inp3, inp3_size) ||
      (copy_out > 0U && !IsGuestRangeWritable(*mem, out_ptr, copy_out))) {
    ReturnU32(ctx, 0U);
    return;
  }

  // RFC 2104 bounded HMAC-SHA1 key preparation: keys > 64 bytes are hashed down to 20 bytes via
  // fixed 64 KiB chunk streaming so arbitrary guest key_size never allocates unbounded RAM.
  std::array<std::uint8_t, k_xecrypt_chunk_bytes> chunk{};
  std::array<std::uint8_t, 64> key_block{};
  std::size_t key_len = 0U;
  if (key_ptr != 0U && key_size > 0U) {
    if (key_size <= key_block.size()) {
      mem->CopyFromGuest(key_block.data(), key_ptr, key_size);
      key_len = key_size;
    } else {
      GuestXeCryptShaState key_sha{};
      Sha1InitGuest(key_sha);
      std::uint32_t offset = 0U;
      while (offset < key_size) {
        const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, key_size - offset);
        mem->CopyFromGuest(chunk.data(), key_ptr + offset, step);
        Sha1UpdateGuest(key_sha, chunk.data(), step);
        offset += step;
      }
      Sha1FinalGuest(key_sha, key_block.data());
      key_len = 20U;
    }
  }

  CCHmacContext hmac_ctx{};
  CCHmacInit(&hmac_ctx, kCCHmacAlgSHA1, key_block.data(), key_len);

  const auto feed = [&](std::uint32_t ptr, std::uint32_t size) {
    if (ptr == 0U || size == 0U) {
      return;
    }
    std::uint32_t offset = 0U;
    while (offset < size) {
      const std::uint32_t step = std::min(k_xecrypt_chunk_bytes, size - offset);
      mem->CopyFromGuest(chunk.data(), ptr + offset, step);
      CCHmacUpdate(&hmac_ctx, chunk.data(), step);
      offset += step;
    }
  };
  feed(inp1, inp1_size);
  feed(inp2, inp2_size);
  feed(inp3, inp3_size);

  std::uint8_t mac[20]{};
  CCHmacFinal(&hmac_ctx, mac);
  if (copy_out > 0U) {
    mem->CopyToGuest(out_ptr, mac, copy_out);
  }
  ReturnU32(ctx, 0U);
}

namespace {

// Standard RFC 3447 / RFC 8017 SHA-1 PKCS#1 v1.5 ASN.1 DigestInfo prefixes (big-endian byte order).
// Type 0: full DigestInfo with ASN.1 NULL AlgorithmIdentifier parameter (15 bytes).
// Type 1: compact DigestInfo omitting optional NULL parameter (13 bytes).
// Type 2: raw hash with no ASN.1 OID prefix (0 bytes).
constexpr std::array<std::uint8_t, 15> k_pkcs1_sha1_prefix_type0 = {
    0x30U, 0x21U, 0x30U, 0x09U, 0x06U, 0x05U, 0x2BU, 0x0EU,
    0x03U, 0x02U, 0x1AU, 0x05U, 0x00U, 0x04U, 0x14U};
constexpr std::array<std::uint8_t, 13> k_pkcs1_sha1_prefix_type1 = {
    0x30U, 0x1FU, 0x30U, 0x07U, 0x06U, 0x05U, 0x2BU, 0x0EU, 0x03U, 0x02U, 0x1AU, 0x04U, 0x14U};

[[nodiscard]] bool BuildPkcs1Sha1BlockLe(const std::array<std::uint8_t, 20>& hash,
                                         std::uint32_t format_type, std::uint32_t sig_bytes,
                                         std::array<std::uint8_t, k_max_bignum_bytes>& out_le) {
  std::span<const std::uint8_t> prefix{};
  if (format_type == 0U) {
    prefix = k_pkcs1_sha1_prefix_type0;
  } else if (format_type == 1U) {
    prefix = k_pkcs1_sha1_prefix_type1;
  } else if (format_type != 2U) {
    return false;
  }

  // RFC 8017 §9.2 PKCS#1 v1.5 block (big-endian):
  //   0x00 || 0x01 || PS (>= 8 bytes of 0xFF) || 0x00 || prefix || hash(20).
  const std::size_t suffix_len = prefix.size() + hash.size();
  if (sig_bytes < suffix_len + 11U || sig_bytes > k_max_bignum_bytes) {
    return false;
  }

  std::array<std::uint8_t, k_max_bignum_bytes> be{};
  std::fill_n(be.begin(), sig_bytes, static_cast<std::uint8_t>(0xFFU));
  be[0] = 0x00U;
  be[1] = 0x01U;
  const std::size_t sep_pos = sig_bytes - suffix_len - 1U;
  be[sep_pos] = 0x00U;
  if (!prefix.empty()) {
    std::ranges::copy(prefix, be.begin() + static_cast<std::ptrdiff_t>(sep_pos + 1U));
  }
  std::ranges::copy(hash, be.begin() + static_cast<std::ptrdiff_t>(sep_pos + 1U + prefix.size()));

  // XeCrypt DwLe representation stores the exact byte-reversed big-endian PKCS#1 block.
  std::reverse_copy(be.begin(), be.begin() + static_cast<std::ptrdiff_t>(sig_bytes),
                    out_le.begin());
  return true;
}

[[nodiscard]] bool BigNumGe(const std::uint64_t* a, const std::uint64_t* b,
                            std::size_t count) noexcept {
  for (std::size_t i = count; i > 0U; --i) {
    const std::size_t idx = i - 1U;
    if (a[idx] != b[idx]) {
      return a[idx] > b[idx];
    }
  }
  return true;
}

void BigNumSubInPlace(std::uint64_t* a, const std::uint64_t* b, std::size_t count) noexcept {
  std::uint64_t borrow = 0ULL;
  for (std::size_t i = 0U; i < count; ++i) {
    const auto ai = static_cast<unsigned __int128>(a[i]);
    const unsigned __int128 bi =
        static_cast<unsigned __int128>(b[i]) + static_cast<unsigned __int128>(borrow);
    a[i] = static_cast<std::uint64_t>(ai - bi);
    borrow = (ai < bi) ? 1ULL : 0ULL;
  }
}

void BigNumReduceModInPlace(std::uint64_t* a, const std::uint64_t* n, std::size_t count) noexcept {
  if (!BigNumGe(a, n, count)) {
    return;
  }
  std::array<std::uint64_t, k_max_bignum_cqw> rem{};
  const std::size_t total_bits = count * 64U;
  for (std::size_t bit_idx = total_bits; bit_idx > 0U; --bit_idx) {
    const std::size_t b = bit_idx - 1U;
    const std::uint64_t next_bit = (a[b / 64U] >> (b % 64U)) & 1ULL;
    std::uint64_t carry = next_bit;
    for (std::size_t i = 0U; i < count; ++i) {
      const std::uint64_t next_carry = rem[i] >> 63U;
      rem[i] = (rem[i] << 1U) | carry;
      carry = next_carry;
    }
    if (carry != 0ULL || BigNumGe(rem.data(), n, count)) {
      BigNumSubInPlace(rem.data(), n, count);
    }
  }
  std::copy_n(rem.data(), count, a);
}

[[nodiscard]] std::uint64_t ComputeMontgomeryN0Prime(std::uint64_t n0) noexcept {
  // Newton-Raphson modular inverse mod 2^64 for odd n0: inv * n0 == 1 (mod 2^64).
  std::uint64_t inv = 1ULL;
  for (int i = 0; i < 6; ++i) {
    inv *= (2ULL - (n0 * inv));
  }
  return 0ULL - inv;
}

// CIOS Montgomery multiplication: computes (a * b * R^-1) mod n where R = 2^(64*k), n odd.
void MontgomeryMultiplyFixed(const std::uint64_t* a, const std::uint64_t* b, const std::uint64_t* n,
                             std::size_t k, std::uint64_t n0_prime,
                             std::array<std::uint64_t, k_max_bignum_cqw + 2U>& scratch,
                             std::uint64_t* out) noexcept {
  std::fill_n(scratch.begin(), k + 2U, 0ULL);

  for (std::size_t i = 0U; i < k; ++i) {
    const auto ai = static_cast<unsigned __int128>(a[i]);
    unsigned __int128 carry = 0U;
    for (std::size_t j = 0U; j < k; ++j) {
      const unsigned __int128 sum = static_cast<unsigned __int128>(scratch[j]) +
                                    (ai * static_cast<unsigned __int128>(b[j])) + carry;
      scratch[j] = static_cast<std::uint64_t>(sum);
      carry = sum >> 64U;
    }
    const unsigned __int128 top = static_cast<unsigned __int128>(scratch[k]) + carry;
    scratch[k] = static_cast<std::uint64_t>(top);
    scratch[k + 1U] = static_cast<std::uint64_t>(top >> 64U);

    const std::uint64_t m = scratch[0] * n0_prime;
    const auto m128 = static_cast<unsigned __int128>(m);
    const unsigned __int128 sum0 =
        static_cast<unsigned __int128>(scratch[0]) + (m128 * static_cast<unsigned __int128>(n[0]));
    carry = sum0 >> 64U;
    for (std::size_t j = 1U; j < k; ++j) {
      const unsigned __int128 sum = static_cast<unsigned __int128>(scratch[j]) +
                                    (m128 * static_cast<unsigned __int128>(n[j])) + carry;
      scratch[j - 1U] = static_cast<std::uint64_t>(sum);
      carry = sum >> 64U;
    }
    const unsigned __int128 sk = static_cast<unsigned __int128>(scratch[k]) + carry;
    scratch[k - 1U] = static_cast<std::uint64_t>(sk);
    scratch[k] = scratch[k + 1U] + static_cast<std::uint64_t>(sk >> 64U);
    scratch[k + 1U] = 0ULL;
  }

  if (scratch[k] != 0ULL || BigNumGe(scratch.data(), n, k)) {
    BigNumSubInPlace(scratch.data(), n, k);
  }
  std::copy_n(scratch.data(), k, out);
}

// Fixed-buffer modular exponentiation `out = base^exp mod n` in QwNe limb order (odd n > 1,
// base < n, cqw <= 64). Zero heap allocations (`[S7-KRN-03]` / `[S7-KRN-05]`).
void ModExpMontgomeryFixed(const std::uint64_t* base_limbs, const std::uint64_t* exp_limbs,
                           std::size_t exp_count, const std::uint64_t* n_limbs, std::size_t cqw,
                           std::uint64_t* out_limbs) noexcept {
  std::fill_n(out_limbs, cqw, 0ULL);

  // Locate the highest non-zero bit of the exponent.
  std::size_t highest_bit = 0U;
  bool exp_is_zero = true;
  for (std::size_t idx = exp_count; idx > 0U; --idx) {
    const std::uint64_t word = exp_limbs[idx - 1U];
    if (word != 0ULL) {
      highest_bit = ((idx - 1U) * 64U) + (63U - static_cast<std::size_t>(std::countl_zero(word)));
      exp_is_zero = false;
      break;
    }
  }
  if (exp_is_zero) {
    out_limbs[0] = 1ULL;
    return;
  }

  const std::uint64_t n0_prime = ComputeMontgomeryN0Prime(n_limbs[0]);

  // Compute R^2 mod n = 2^(128 * cqw) mod n via repeated modular doubling.
  std::array<std::uint64_t, k_max_bignum_cqw> r2{};
  r2[0] = 1ULL;
  const std::size_t double_steps = cqw * 128U;
  for (std::size_t step = 0U; step < double_steps; ++step) {
    std::uint64_t carry = 0ULL;
    for (std::size_t i = 0U; i < cqw; ++i) {
      const std::uint64_t next_carry = r2[i] >> 63U;
      r2[i] = (r2[i] << 1U) | carry;
      carry = next_carry;
    }
    if (carry != 0ULL || BigNumGe(r2.data(), n_limbs, cqw)) {
      BigNumSubInPlace(r2.data(), n_limbs, cqw);
    }
  }

  std::array<std::uint64_t, k_max_bignum_cqw + 2U> scratch{};
  std::array<std::uint64_t, k_max_bignum_cqw> one{};
  one[0] = 1ULL;
  std::array<std::uint64_t, k_max_bignum_cqw> base_m{};
  std::array<std::uint64_t, k_max_bignum_cqw> acc_m{};
  std::array<std::uint64_t, k_max_bignum_cqw> tmp{};

  MontgomeryMultiplyFixed(base_limbs, r2.data(), n_limbs, cqw, n0_prime, scratch, base_m.data());
  MontgomeryMultiplyFixed(one.data(), r2.data(), n_limbs, cqw, n0_prime, scratch, acc_m.data());

  for (std::size_t bit = 0U; bit <= highest_bit; ++bit) {
    if (((exp_limbs[bit / 64U] >> (bit % 64U)) & 1ULL) != 0ULL) {
      MontgomeryMultiplyFixed(acc_m.data(), base_m.data(), n_limbs, cqw, n0_prime, scratch,
                              tmp.data());
      acc_m = tmp;
    }
    if (bit < highest_bit) {
      MontgomeryMultiplyFixed(base_m.data(), base_m.data(), n_limbs, cqw, n0_prime, scratch,
                              tmp.data());
      base_m = tmp;
    }
  }

  MontgomeryMultiplyFixed(acc_m.data(), one.data(), n_limbs, cqw, n0_prime, scratch, out_limbs);
}

[[nodiscard]] bool IsValidOddModulusGtOne(const std::uint64_t* n_limbs, std::size_t cqw) noexcept {
  if (cqw == 0U || (n_limbs[0] & 1ULL) == 0ULL) {
    return false;
  }
  if (n_limbs[0] > 1ULL) {
    return true;
  }
  for (std::size_t i = 1U; i < cqw; ++i) {
    if (n_limbs[i] != 0ULL) {
      return true;
    }
  }
  return false;
}

}  // namespace

void XeCryptBnDwLePkcs1Format(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t hash_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t format_type = ArgU32(ctx, 1U);
  const std::uint32_t sig_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t sig_bytes = ArgU32(ctx, 3U);

  if (mem == nullptr || !mem->IsInitialized() || sig_bytes == 0U ||
      sig_bytes > k_max_bignum_bytes || !IsGuestRangeReadable(*mem, hash_ptr, 20U) ||
      !IsGuestRangeWritable(*mem, sig_ptr, sig_bytes)) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::array<std::uint8_t, 20> hash{};
  mem->CopyFromGuest(hash.data(), hash_ptr, hash.size());

  std::array<std::uint8_t, k_max_bignum_bytes> block_le{};
  if (!BuildPkcs1Sha1BlockLe(hash, format_type, sig_bytes, block_le)) {
    ReturnU32(ctx, 0U);
    return;
  }
  mem->CopyToGuest(sig_ptr, block_le.data(), sig_bytes);
  ReturnU32(ctx, 0U);
}

void XeCryptBnDwLePkcs1Verify(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t hash_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t sig_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t sig_bytes = ArgU32(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || sig_bytes < 31U ||
      sig_bytes > k_max_bignum_bytes || !IsGuestRangeReadable(*mem, hash_ptr, 20U) ||
      !IsGuestRangeReadable(*mem, sig_ptr, sig_bytes)) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::array<std::uint8_t, 20> hash{};
  mem->CopyFromGuest(hash.data(), hash_ptr, hash.size());

  std::array<std::uint8_t, k_max_bignum_bytes> actual{};
  mem->CopyFromGuest(actual.data(), sig_ptr, sig_bytes);

  std::array<std::uint8_t, k_max_bignum_bytes> expected{};
  for (std::uint32_t format_type = 0U; format_type <= 2U; ++format_type) {
    if (!BuildPkcs1Sha1BlockLe(hash, format_type, sig_bytes, expected)) {
      continue;
    }
    std::uint8_t diff = 0U;
    for (std::uint32_t i = 0U; i < sig_bytes; ++i) {
      diff |= static_cast<std::uint8_t>(actual[i] ^ expected[i]);
    }
    if (diff == 0U) {
      ReturnU32(ctx, 1U);
      return;
    }
  }
  ReturnU32(ctx, 0U);
}

void XeCryptBnQw_SwapDwQwLeBe(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t src_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t dst_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t cqw = ArgU32(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || cqw == 0U || cqw > k_max_bignum_cqw) {
    return;
  }
  const std::uint32_t byte_len = cqw * 8U;
  if (!IsGuestRangeReadable(*mem, src_ptr, byte_len) ||
      !IsGuestRangeWritable(*mem, dst_ptr, byte_len)) {
    return;
  }

  std::array<std::uint8_t, k_max_bignum_bytes> buf{};
  mem->CopyFromGuest(buf.data(), src_ptr, byte_len);
  for (std::uint32_t i = 0U; i < cqw; ++i) {
    const std::ptrdiff_t off = static_cast<std::ptrdiff_t>(i) * 8;
    std::reverse(buf.begin() + off, buf.begin() + off + 8);
  }
  mem->CopyToGuest(dst_ptr, buf.data(), byte_len);
}

void XeCryptBnQwNeModExp(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t dst_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t base_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t exp_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t mod_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t cqw = ArgU32(ctx, 4U);

  if (mem == nullptr || !mem->IsInitialized() || cqw == 0U || cqw > k_max_bignum_cqw) {
    ReturnU32(ctx, 0U);
    return;
  }

  const std::uint32_t byte_len = cqw * 8U;
  if (!IsGuestRangeWritable(*mem, dst_ptr, byte_len) ||
      !IsGuestRangeReadable(*mem, base_ptr, byte_len) ||
      !IsGuestRangeReadable(*mem, exp_ptr, byte_len) ||
      !IsGuestRangeReadable(*mem, mod_ptr, byte_len)) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::array<std::uint64_t, k_max_bignum_cqw> b{};
  std::array<std::uint64_t, k_max_bignum_cqw> e{};
  std::array<std::uint64_t, k_max_bignum_cqw> m{};
  for (std::uint32_t i = 0U; i < cqw; ++i) {
    b[i] = mem->Read<std::uint64_t>(base_ptr + (i * 8U));
    e[i] = mem->Read<std::uint64_t>(exp_ptr + (i * 8U));
    m[i] = mem->Read<std::uint64_t>(mod_ptr + (i * 8U));
  }

  if (!IsValidOddModulusGtOne(m.data(), cqw)) {
    ReturnU32(ctx, 0U);
    return;
  }

  BigNumReduceModInPlace(b.data(), m.data(), cqw);

  std::array<std::uint64_t, k_max_bignum_cqw> result{};
  ModExpMontgomeryFixed(b.data(), e.data(), cqw, m.data(), cqw, result.data());

  for (std::uint32_t i = 0U; i < cqw; ++i) {
    mem->Write<std::uint64_t>(dst_ptr + (i * 8U), result[i]);
  }
  ReturnU32(ctx, 1U);
}

void XeCryptBnQwNeRsaPubCrypt(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t src_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t dst_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t rsa_ptr = ArgGuestAddr(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || !IsGuestRangeReadable(*mem, rsa_ptr, 16U)) {
    ReturnU32(ctx, 0U);
    return;
  }

  const auto cqw = mem->Read<std::uint32_t>(rsa_ptr + 0U);
  const auto pub_exp = mem->Read<std::uint32_t>(rsa_ptr + 4U);
  if (cqw == 0U || cqw > k_max_bignum_cqw) {
    ReturnU32(ctx, 0U);
    return;
  }

  const std::uint32_t byte_len = cqw * 8U;
  if (!IsGuestRangeReadable(*mem, src_ptr, byte_len) ||
      !IsGuestRangeWritable(*mem, dst_ptr, byte_len) ||
      !IsGuestRangeReadable(*mem, rsa_ptr + 16U, byte_len)) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::array<std::uint64_t, k_max_bignum_cqw> a{};
  std::array<std::uint64_t, k_max_bignum_cqw> n{};
  for (std::uint32_t i = 0U; i < cqw; ++i) {
    a[i] = mem->Read<std::uint64_t>(src_ptr + (i * 8U));
    n[i] = mem->Read<std::uint64_t>(rsa_ptr + 16U + (i * 8U));
  }

  // RSA modulus must be odd (> 1) and input message must satisfy 0 <= a < n.
  if (!IsValidOddModulusGtOne(n.data(), cqw) || BigNumGe(a.data(), n.data(), cqw)) {
    ReturnU32(ctx, 0U);
    return;
  }

  const auto exp_word = static_cast<std::uint64_t>(pub_exp);
  std::array<std::uint64_t, k_max_bignum_cqw> result{};
  ModExpMontgomeryFixed(a.data(), &exp_word, 1U, n.data(), cqw, result.data());

  for (std::uint32_t i = 0U; i < cqw; ++i) {
    mem->Write<std::uint64_t>(dst_ptr + (i * 8U), result[i]);
  }
  ReturnU32(ctx, 1U);
}

void XeCryptBnQwBeSigVerify(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t sig_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t hash_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t salt_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t rsa_ptr = ArgGuestAddr(ctx, 3U);

  constexpr std::uint32_t k_sig_cqw = 32U;
  constexpr std::uint32_t k_sig_bytes = k_sig_cqw * 8U;  // 256 bytes (RSA-2048 XECRYPT_SIG)

  if (mem == nullptr || !mem->IsInitialized() || !IsGuestRangeReadable(*mem, rsa_ptr, 16U)) {
    ReturnU32(ctx, 0U);
    return;
  }

  const auto cqw = mem->Read<std::uint32_t>(rsa_ptr + 0U);
  const auto pub_exp = mem->Read<std::uint32_t>(rsa_ptr + 4U);
  if (cqw != k_sig_cqw || !IsGuestRangeReadable(*mem, sig_ptr, k_sig_bytes) ||
      !IsGuestRangeReadable(*mem, hash_ptr, 20U) || !IsGuestRangeReadable(*mem, salt_ptr, 10U) ||
      !IsGuestRangeReadable(*mem, rsa_ptr + 16U, k_sig_bytes)) {
    ReturnU32(ctx, 0U);
    return;
  }

  // Convert big-endian XECRYPT_SIG (MSW first) -> QwNe limbs (LSW first) for Montgomery RSA.
  std::array<std::uint64_t, k_sig_cqw> a{};
  std::array<std::uint64_t, k_sig_cqw> n{};
  for (std::uint32_t i = 0U; i < k_sig_cqw; ++i) {
    a[k_sig_cqw - 1U - i] = mem->Read<std::uint64_t>(sig_ptr + (i * 8U));
    n[i] = mem->Read<std::uint64_t>(rsa_ptr + 16U + (i * 8U));
  }

  if (!IsValidOddModulusGtOne(n.data(), k_sig_cqw) || BigNumGe(a.data(), n.data(), k_sig_cqw)) {
    ReturnU32(ctx, 0U);
    return;
  }

  const auto exp_word = static_cast<std::uint64_t>(pub_exp);
  std::array<std::uint64_t, k_sig_cqw> decrypted{};
  ModExpMontgomeryFixed(a.data(), &exp_word, 1U, n.data(), k_sig_cqw, decrypted.data());

  // Reconstruct big-endian 256-byte decrypted XECRYPT_SIG block.
  std::array<std::uint8_t, k_sig_bytes> sig{};
  for (std::uint32_t i = 0U; i < k_sig_cqw; ++i) {
    base::StoreBigEndian<std::uint64_t>(sig.data() + (i * 8U), decrypted[k_sig_cqw - 1U - i]);
  }

  // Verify XECRYPT_SIG structure:
  //   [0x00..0xDF] = 224 zero pad bytes (after RC4 unmask + sig[0] &= 0x7F)
  //   [0xE0]       = 0x01 marker
  //   [0xE1..0xEA] = 10-byte salt
  //   [0xEB..0xFE] = 20-byte SHA-1(8 zero bytes || pbHash[20] || pbSalt[10])
  //   [0xFF]       = 0xBC trailer
  if (sig[0xFFU] != 0xBCU) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::array<std::uint8_t, 20> embedded_hash{};
  std::memcpy(embedded_hash.data(), sig.data() + 0xEBU, embedded_hash.size());

  std::array<std::uint8_t, 256> rc4_s{};
  Rc4InitState(rc4_s, embedded_hash.data(), embedded_hash.size());
  std::uint8_t rc4_i = 0U;
  std::uint8_t rc4_j = 0U;
  Rc4XorBytes(rc4_s, rc4_i, rc4_j, sig.data(), 0xEBU);
  sig[0] &= 0x7FU;

  std::array<std::uint8_t, 20> input_hash{};
  std::array<std::uint8_t, 10> input_salt{};
  mem->CopyFromGuest(input_hash.data(), hash_ptr, input_hash.size());
  mem->CopyFromGuest(input_salt.data(), salt_ptr, input_salt.size());

  std::array<std::uint8_t, 38> hash_input{};
  std::memcpy(hash_input.data() + 8U, input_hash.data(), input_hash.size());
  std::memcpy(hash_input.data() + 28U, input_salt.data(), input_salt.size());

  GuestXeCryptShaState sha{};
  Sha1InitGuest(sha);
  Sha1UpdateGuest(sha, hash_input.data(), hash_input.size());
  std::array<std::uint8_t, 20> expected_hash{};
  Sha1FinalGuest(sha, expected_hash.data());

  std::uint8_t diff = 0U;
  for (std::size_t i = 0U; i < 0xE0U; ++i) {
    diff |= sig[i];
  }
  diff |= static_cast<std::uint8_t>(sig[0xE0U] ^ 0x01U);
  for (std::size_t i = 0U; i < input_salt.size(); ++i) {
    diff |= static_cast<std::uint8_t>(sig[0xE1U + i] ^ input_salt[i]);
  }
  for (std::size_t i = 0U; i < expected_hash.size(); ++i) {
    diff |= static_cast<std::uint8_t>(embedded_hash[i] ^ expected_hash[i]);
  }
  ReturnU32(ctx, (diff == 0U) ? 1U : 0U);
}

void XeKeysGetConsoleID(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t raw_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t hex_ptr = ArgGuestAddr(ctx, 1U);
  if (mem != nullptr && mem->IsInitialized()) {
    constexpr std::array<std::uint8_t, 5> synthetic_id = {0x00U, 0x11U, 0x22U, 0x33U, 0x44U};
    if (raw_ptr != 0U) {
      mem->CopyToGuest(raw_ptr, synthetic_id.data(), synthetic_id.size());
    }
    if (hex_ptr != 0U) {
      (void)WriteGuestString(*mem, hex_ptr, "0011223344", 12U);
    }
  }
  ReturnStatus(ctx, x_status_success);
}

void XeKeysConsolePrivateKeySign(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t out_sig_ptr = ArgGuestAddr(ctx, 1U);
  if (mem != nullptr && mem->IsInitialized() && out_sig_ptr != 0U) {
    mem->ZeroGuest(out_sig_ptr, 0x100U);
  }
  ReturnBool(ctx, true);
}

void XeKeysConsoleSignatureVerification(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnBool(ctx, true);
}

}  // namespace xello::kernel::xboxkrnl
