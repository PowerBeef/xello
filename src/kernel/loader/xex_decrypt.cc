// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/base/logging.h"
#include "xmetal/kernel/xex_module.h"

#include <CommonCrypto/CommonCryptor.h>
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <toml++/toml.hpp>

namespace xmetal::kernel {

namespace {

[[nodiscard]] int HexNibble(char c) noexcept {
  if (c >= '0' && c <= '9') {
    return c - '0';
  }
  if (c >= 'a' && c <= 'f') {
    return 10 + (c - 'a');
  }
  if (c >= 'A' && c <= 'F') {
    return 10 + (c - 'A');
  }
  return -1;
}

[[nodiscard]] bool Aes128CbcCryptImpl(CCOperation op, std::span<const std::uint8_t, 16> key,
                                      std::span<std::uint8_t, 16> iv_in_out,
                                      std::span<const std::uint8_t> input,
                                      std::span<std::uint8_t> output) {
  if (input.size() != output.size()) {
    return false;
  }
  if (input.empty()) {
    return true;
  }
  if ((input.size() % kCCBlockSizeAES128) != 0U) {
    return false;
  }

  // Save final ciphertext block for CBC IV chaining before potentially overwriting in-place.
  Aes128Key next_iv{};
  if (op == kCCDecrypt) {
    std::memcpy(next_iv.data(), input.data() + input.size() - kCCBlockSizeAES128,
                kCCBlockSizeAES128);
  }

  std::size_t out_moved = 0U;
  const CCCryptorStatus status = CCCrypt(op, kCCAlgorithmAES128, /*options=*/0U, key.data(),
                                         kCCKeySizeAES128, iv_in_out.data(), input.data(),
                                         input.size(), output.data(), output.size(), &out_moved);
  if (status != kCCSuccess || out_moved != output.size()) {
    return false;
  }

  if (op == kCCEncrypt) {
    std::memcpy(next_iv.data(), output.data() + output.size() - kCCBlockSizeAES128,
                kCCBlockSizeAES128);
  }
  std::memcpy(iv_in_out.data(), next_iv.data(), kCCBlockSizeAES128);
  return true;
}

}  // namespace

void XexKeyRing::SetRetailKey(std::span<const std::uint8_t, 16> key) noexcept {
  Aes128Key copy{};
  std::memcpy(copy.data(), key.data(), copy.size());
  retail_key_ = copy;
}

bool XexKeyRing::SetRetailKeyFromHex(std::string_view hex) {
  Aes128Key parsed{};
  if (!ParseHexKey(hex, &parsed)) {
    return false;
  }
  retail_key_ = parsed;
  return true;
}

void XexKeyRing::AddCustomKey(std::string label, std::span<const std::uint8_t, 16> key) {
  CustomKeyEntry entry{};
  entry.label = std::move(label);
  std::memcpy(entry.key.data(), key.data(), entry.key.size());
  custom_keys_.push_back(std::move(entry));
}

bool XexKeyRing::ParseHexKey(std::string_view hex, Aes128Key* out_key) {
  if (out_key == nullptr) {
    return false;
  }

  std::string cleaned;
  cleaned.reserve(32U);

  std::size_t idx = 0U;
  while (idx < hex.size() && std::isspace(static_cast<unsigned char>(hex[idx])) != 0) {
    ++idx;
  }
  if ((idx + 1U) < hex.size() && hex[idx] == '0' &&
      (hex[idx + 1U] == 'x' || hex[idx + 1U] == 'X')) {
    idx += 2U;
  }

  for (; idx < hex.size(); ++idx) {
    const char ch = hex[idx];
    if (std::isspace(static_cast<unsigned char>(ch)) != 0 || ch == '-' || ch == ':' || ch == '_') {
      continue;
    }
    if (HexNibble(ch) < 0) {
      return false;
    }
    cleaned.push_back(ch);
  }

  if (cleaned.size() != 32U) {
    return false;
  }

  for (std::size_t i = 0U; i < 16U; ++i) {
    const int hi = HexNibble(cleaned[i * 2U]);
    const int lo = HexNibble(cleaned[(i * 2U) + 1U]);
    if (hi < 0 || lo < 0) {
      return false;
    }
    (*out_key)[i] =
        static_cast<std::uint8_t>((static_cast<unsigned>(hi) << 4U) | static_cast<unsigned>(lo));
  }
  return true;
}

bool XexKeyRing::LoadFromTomlFile(const std::filesystem::path& path) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec)) {
    return false;
  }

  std::ifstream file(path, std::ios::in | std::ios::binary);
  if (!file.is_open()) {
    return false;
  }

  std::ostringstream buffer;
  buffer << file.rdbuf();

  toml::table table;
  try {
    table = toml::parse(buffer.str());
  } catch (const toml::parse_error& err) {
    XMETAL_LOG_WARN(xmetal::base::LogCategory::kKernel, "Failed to parse key TOML '{}': {}",
                    path.string(), err.description());
    return false;
  }

  std::string key_hex;
  if (const auto* xex_tbl = table["xex"].as_table()) {
    if (const auto* val = (*xex_tbl)["retail_key"].as_string()) {
      key_hex = val->get();
    }
  }
  if (key_hex.empty()) {
    if (const auto* val = table["retail_key"].as_string()) {
      key_hex = val->get();
    }
  }

  if (key_hex.empty()) {
    return false;
  }
  return SetRetailKeyFromHex(key_hex);
}

bool XexKeyRing::LoadFromDefaultLocations(std::string_view explicit_hex) {
  if (!explicit_hex.empty()) {
    if (SetRetailKeyFromHex(explicit_hex)) {
      return true;
    }
    XMETAL_LOG_WARN(xmetal::base::LogCategory::kKernel,
                    "Ignoring malformed xex.retail_key (expected 32 hex characters)");
  }

  if (LoadFromTomlFile(std::filesystem::path("config") / "keys.local.toml")) {
    return true;
  }

  if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
    const std::filesystem::path app_support_keys =
        std::filesystem::path(home) / "Library" / "Application Support" / "X-Metal" / "keys.toml";
    if (LoadFromTomlFile(app_support_keys)) {
      return true;
    }
  }

  // Fallback to the standard built-in public XEX2 retail key when no override is configured.
  if (!retail_key_.has_value()) {
    retail_key_ = kDefaultRetailKey;
  }
  return HasRetailKey();
}

bool Aes128CbcDecrypt(std::span<const std::uint8_t, 16> key, std::span<std::uint8_t, 16> iv_in_out,
                      std::span<const std::uint8_t> ciphertext, std::span<std::uint8_t> plaintext) {
  return Aes128CbcCryptImpl(kCCDecrypt, key, iv_in_out, ciphertext, plaintext);
}

bool Aes128CbcEncrypt(std::span<const std::uint8_t, 16> key, std::span<std::uint8_t, 16> iv_in_out,
                      std::span<const std::uint8_t> plaintext, std::span<std::uint8_t> ciphertext) {
  return Aes128CbcCryptImpl(kCCEncrypt, key, iv_in_out, plaintext, ciphertext);
}

bool DecryptXexSessionKey(std::span<const std::uint8_t, 16> master_key,
                          std::span<const std::uint8_t, 16> encrypted_key,
                          Aes128Key* out_session_key) {
  if (out_session_key == nullptr) {
    return false;
  }
  Aes128Key zero_iv{};
  return Aes128CbcDecrypt(master_key, zero_iv, encrypted_key, *out_session_key);
}

}  // namespace xmetal::kernel
