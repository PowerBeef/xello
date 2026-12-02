// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/cvar.h"
#include "xello/net/network_system.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <string_view>

namespace xello::net {

namespace {

constexpr std::array<std::uint8_t, 6> default_offline_mac = {
    0x00U, 0x50U, 0xF2U, 0x58U, 0x4DU, 0x01U,
};

[[nodiscard]] bool EqualsIgnoreCaseAscii(std::string_view lhs, std::string_view rhs) noexcept {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (std::size_t i = 0U; i < lhs.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(lhs[i])) !=
        std::tolower(static_cast<unsigned char>(rhs[i]))) {
      return false;
    }
  }
  return true;
}

}  // namespace

void RegisterNetworkCVars() {
  auto& reg = base::CVarRegistry::Instance();
  (void)reg.Register<std::string>("net", "mode", std::string("offline"),
                                  "Network backend mode: offline, system_link, or rest");
  (void)reg.Register<std::int64_t>("net", "system_link_port",
                                   static_cast<std::int64_t>(default_system_link_port),
                                   "Default UDP port for Xbox 360 System Link LAN play");
  (void)reg.Register<bool>("net", "bonjour_enabled", true,
                           "Enable native macOS Bonjour mDNS (_xello-syslink._udp) peer discovery");
  (void)reg.Register<std::string>("net", "rest_endpoint", std::string(""),
                                  "Optional user-configured REST matchmaking API endpoint URL");
}

NetworkCVarSettings GetNetworkCVarSettings() {
  RegisterNetworkCVars();
  const auto& reg = base::CVarRegistry::Instance();
  NetworkCVarSettings out{};
  if (const auto mode_val = reg.Get<std::string>("net.mode"); mode_val.has_value()) {
    out.mode = *mode_val;
  }
  if (const auto port_val = reg.Get<std::int64_t>("net.system_link_port"); port_val.has_value()) {
    const std::int64_t clamped = std::clamp<std::int64_t>(*port_val, 1, 65535);
    out.system_link_port = static_cast<std::uint16_t>(clamped);
  }
  if (const auto bonjour_val = reg.Get<bool>("net.bonjour_enabled"); bonjour_val.has_value()) {
    out.bonjour_enabled = *bonjour_val;
  }
  if (const auto rest_val = reg.Get<std::string>("net.rest_endpoint"); rest_val.has_value()) {
    out.rest_endpoint = *rest_val;
  }
  return out;
}

NetworkMode ParseNetworkMode(std::string_view text) noexcept {
  if (EqualsIgnoreCaseAscii(text, "system_link") || EqualsIgnoreCaseAscii(text, "system-link") ||
      EqualsIgnoreCaseAscii(text, "syslink") || EqualsIgnoreCaseAscii(text, "lan")) {
    return NetworkMode::kSystemLink;
  }
  if (EqualsIgnoreCaseAscii(text, "rest") || EqualsIgnoreCaseAscii(text, "matchmaking")) {
    return NetworkMode::kRest;
  }
  return NetworkMode::kOffline;
}

std::string_view ToString(NetworkMode mode) noexcept {
  switch (mode) {
    case NetworkMode::kOffline:
      return "offline";
    case NetworkMode::kSystemLink:
      return "system_link";
    case NetworkMode::kRest:
      return "rest";
  }
  return "offline";
}

std::uint32_t ParseIpv4Address(std::string_view text) noexcept {
  if (text.empty()) {
    return inaddr_none;
  }

  std::array<std::uint32_t, 4> octets{};
  std::size_t octet_index = 0U;
  std::size_t pos = 0U;

  while (pos < text.size()) {
    if (octet_index >= 4U) {
      return inaddr_none;
    }
    const std::size_t dot = text.find('.', pos);
    const std::size_t end = (dot == std::string_view::npos) ? text.size() : dot;
    const std::size_t part_len = end - pos;
    if (part_len == 0U || part_len > 3U) {
      return inaddr_none;
    }
    std::uint32_t value = 0U;
    for (std::size_t i = pos; i < end; ++i) {
      const char ch = text[i];
      if (ch < '0' || ch > '9') {
        return inaddr_none;
      }
      value = (value * 10U) + static_cast<std::uint32_t>(ch - '0');
    }
    if (value > 255U) {
      return inaddr_none;
    }
    octets[octet_index++] = value;
    if (dot == std::string_view::npos) {
      break;
    }
    pos = dot + 1U;
    if (pos == text.size()) {
      // Trailing dot (e.g. "127.0.0.1.") is malformed.
      return inaddr_none;
    }
  }

  if (octet_index != 4U) {
    return inaddr_none;
  }
  return (octets[0] << 24U) | (octets[1] << 16U) | (octets[2] << 8U) | octets[3];
}

std::string FormatIpv4Address(std::uint32_t ipv4) {
  char buf[20];
  std::snprintf(buf, sizeof(buf), "%u.%u.%u.%u", (ipv4 >> 24U) & 0xFFU, (ipv4 >> 16U) & 0xFFU,
                (ipv4 >> 8U) & 0xFFU, ipv4 & 0xFFU);
  return {buf};
}

// ============================================================================
// NullNetworkSystem
// ============================================================================

bool NullNetworkSystem::Initialize() {
  RegisterNetworkCVars();
  last_error_.store(0, std::memory_order_release);
  xnet_ref_count_.store(0U, std::memory_order_release);
  initialized_.store(true, std::memory_order_release);
  return true;
}

void NullNetworkSystem::Shutdown() {
  initialized_.store(false, std::memory_order_release);
  xnet_ref_count_.store(0U, std::memory_order_release);
  last_error_.store(0, std::memory_order_release);
}

std::uint32_t NullNetworkSystem::Socket(std::int32_t /*af*/, std::int32_t /*type*/,
                                        std::int32_t /*protocol*/) {
  SetLastError(wsa_enetdown);
  return invalid_socket;
}

std::int32_t NullNetworkSystem::CloseSocket(std::uint32_t sock) {
  if (sock == invalid_socket) {
    SetLastError(wsa_enotsock);
    return socket_error;
  }
  SetLastError(0);
  return 0;
}

std::int32_t NullNetworkSystem::ShutdownSocket(std::uint32_t /*sock*/, std::int32_t /*how*/) {
  SetLastError(wsa_enotsock);
  return socket_error;
}

std::int32_t NullNetworkSystem::IoctlSocket(std::uint32_t /*sock*/, std::uint32_t /*cmd*/,
                                            std::uint32_t* /*arg*/) {
  SetLastError(wsa_enotsock);
  return socket_error;
}

std::int32_t NullNetworkSystem::SetSockOpt(std::uint32_t /*sock*/, std::int32_t /*level*/,
                                           std::int32_t /*optname*/,
                                           std::span<const std::uint8_t> /*optval*/) {
  SetLastError(wsa_enotsock);
  return socket_error;
}

std::int32_t NullNetworkSystem::GetSockOpt(std::uint32_t /*sock*/, std::int32_t /*level*/,
                                           std::int32_t /*optname*/,
                                           std::span<std::uint8_t> /*optval*/,
                                           std::uint32_t* /*inout_len*/) {
  SetLastError(wsa_enotsock);
  return socket_error;
}

std::int32_t NullNetworkSystem::GetSockName(std::uint32_t /*sock*/, SocketAddress* /*out_addr*/) {
  SetLastError(wsa_enotsock);
  return socket_error;
}

std::int32_t NullNetworkSystem::Bind(std::uint32_t /*sock*/, const SocketAddress& /*addr*/) {
  SetLastError(wsa_enetdown);
  return socket_error;
}

std::int32_t NullNetworkSystem::Connect(std::uint32_t /*sock*/, const SocketAddress& /*addr*/) {
  SetLastError(wsa_enetunreach);
  return socket_error;
}

std::int32_t NullNetworkSystem::Listen(std::uint32_t /*sock*/, std::int32_t /*backlog*/) {
  SetLastError(wsa_enetdown);
  return socket_error;
}

std::uint32_t NullNetworkSystem::Accept(std::uint32_t /*sock*/, SocketAddress* /*out_addr*/) {
  SetLastError(wsa_enotsock);
  return invalid_socket;
}

std::int32_t NullNetworkSystem::Select(SelectFdSet* readfds, SelectFdSet* writefds,
                                       SelectFdSet* exceptfds, std::int64_t /*timeout_us*/) {
  if (readfds != nullptr) {
    readfds->sockets.clear();
  }
  if (writefds != nullptr) {
    writefds->sockets.clear();
  }
  if (exceptfds != nullptr) {
    exceptfds->sockets.clear();
  }
  SetLastError(0);
  return 0;
}

std::int32_t NullNetworkSystem::Recv(std::uint32_t /*sock*/, std::span<std::uint8_t> /*buf*/,
                                     std::int32_t /*flags*/) {
  SetLastError(wsa_enotconn);
  return socket_error;
}

std::int32_t NullNetworkSystem::RecvFrom(std::uint32_t /*sock*/, std::span<std::uint8_t> /*buf*/,
                                         std::int32_t /*flags*/, SocketAddress* /*out_from*/) {
  SetLastError(wsa_enotconn);
  return socket_error;
}

std::int32_t NullNetworkSystem::Send(std::uint32_t /*sock*/, std::span<const std::uint8_t> /*data*/,
                                     std::int32_t /*flags*/) {
  SetLastError(wsa_enotconn);
  return socket_error;
}

std::int32_t NullNetworkSystem::SendTo(std::uint32_t /*sock*/,
                                       std::span<const std::uint8_t> /*data*/,
                                       std::int32_t /*flags*/, const SocketAddress& /*to*/) {
  SetLastError(wsa_enotconn);
  return socket_error;
}

std::int32_t NullNetworkSystem::GetLastError() const noexcept {
  return last_error_.load(std::memory_order_acquire);
}

void NullNetworkSystem::SetLastError(std::int32_t error) noexcept {
  last_error_.store(error, std::memory_order_release);
}

std::uint32_t NullNetworkSystem::XNetStartup() {
  xnet_ref_count_.fetch_add(1U, std::memory_order_acq_rel);
  SetLastError(0);
  return 0U;
}

std::uint32_t NullNetworkSystem::XNetCleanup() {
  std::uint32_t cur = xnet_ref_count_.load(std::memory_order_acquire);
  while (cur > 0U &&
         !xnet_ref_count_.compare_exchange_weak(cur, cur - 1U, std::memory_order_acq_rel)) {
  }
  SetLastError(0);
  return 0U;
}

std::uint32_t NullNetworkSystem::GetTitleXnAddr(XnAddr* out_addr) const {
  if (out_addr != nullptr) {
    XnAddr addr{};
    addr.ina = inaddr_loopback;
    addr.ina_online = 0U;
    addr.port_online = 0U;
    addr.ab_enet = default_offline_mac;
    *out_addr = addr;
  }
  return xnet_get_xnaddr_static;
}

std::uint32_t NullNetworkSystem::GetEthernetLinkStatus() const noexcept {
  return 0U;
}

std::uint32_t NullNetworkSystem::CreateKey(XnKid* out_kid, XnKey* out_key) {
  if (out_kid == nullptr || out_key == nullptr) {
    SetLastError(wsa_efault);
    return static_cast<std::uint32_t>(wsa_efault);
  }
  ::arc4random_buf(out_kid->data(), out_kid->size());
  (*out_kid)[0] = static_cast<std::uint8_t>(((*out_kid)[0] & 0x0FU) | 0x80U);
  ::arc4random_buf(out_key->data(), out_key->size());
  SetLastError(0);
  return 0U;
}

std::uint32_t NullNetworkSystem::RegisterKey(const XnKid& /*kid*/, const XnKey& /*key*/) {
  SetLastError(0);
  return 0U;
}

std::uint32_t NullNetworkSystem::UnregisterKey(const XnKid& /*kid*/) {
  SetLastError(0);
  return 0U;
}

std::uint32_t NullNetworkSystem::XnAddrToInAddr(const XnAddr& xnaddr, const XnKid& /*kid*/,
                                                std::uint32_t* out_in_addr) {
  if (out_in_addr == nullptr) {
    SetLastError(wsa_efault);
    return static_cast<std::uint32_t>(wsa_efault);
  }
  if (xnaddr.ina == inaddr_loopback) {
    *out_in_addr = inaddr_loopback;
    SetLastError(0);
    return 0U;
  }
  *out_in_addr = 0U;
  SetLastError(wsa_enetdown);
  return static_cast<std::uint32_t>(wsa_enetdown);
}

std::uint32_t NullNetworkSystem::InAddrToXnAddr(std::uint32_t in_addr, XnAddr* out_xnaddr,
                                                XnKid* out_kid) const {
  if (in_addr == inaddr_loopback) {
    if (out_xnaddr != nullptr) {
      (void)GetTitleXnAddr(out_xnaddr);
    }
    if (out_kid != nullptr) {
      out_kid->fill(0U);
    }
    last_error_.store(0, std::memory_order_release);
    return 0U;
  }
  last_error_.store(wsa_host_not_found, std::memory_order_release);
  return static_cast<std::uint32_t>(wsa_host_not_found);
}

std::uint32_t NullNetworkSystem::UnregisterInAddr(std::uint32_t /*in_addr*/) {
  SetLastError(0);
  return 0U;
}

std::uint32_t NullNetworkSystem::GetConnectStatus(std::uint32_t /*in_addr*/) const noexcept {
  return xnet_connect_status_lost;
}

std::uint32_t NullNetworkSystem::QosListen(const XnKid& /*kid*/,
                                           std::span<const std::uint8_t> /*data*/,
                                           std::uint32_t /*bits_per_sec*/,
                                           std::uint32_t /*flags*/) {
  SetLastError(0);
  return 0U;
}

std::uint32_t NullNetworkSystem::QosLookup(std::span<const XnAddr> /*targets*/,
                                           std::span<const XnKid> /*kids*/,
                                           std::span<const XnKey> /*keys*/, std::uint32_t /*flags*/,
                                           std::vector<QosProbeResult>* out_results) {
  if (out_results != nullptr) {
    out_results->clear();
  }
  SetLastError(0);
  return 0U;
}

std::vector<SystemLinkPeer> NullNetworkSystem::DiscoverSystemLinkPeers() const {
  return {};
}

bool NullNetworkSystem::PublishSystemLinkService(std::string_view /*service_name*/,
                                                 std::uint32_t /*title_id*/,
                                                 std::uint16_t /*port*/) {
  return false;
}

void NullNetworkSystem::SetRestEndpoint(std::string_view /*endpoint_url*/) {}

std::string NullNetworkSystem::RestEndpoint() const {
  return {};
}

bool NullNetworkSystem::IsRestConfigured() const noexcept {
  return false;
}

std::string_view ModuleName() noexcept {
  return "xello-net";
}

}  // namespace xello::net
