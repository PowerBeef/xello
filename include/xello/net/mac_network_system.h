// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/net/network_system.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace xello::net {

// Deterministic in-process System Link peer bus enabling multi-instance discovery, key exchange,
// broadcast fanout, bidirectional UDP/VDP/TCP traffic, and QoS probes without host network access
// (100% deterministic in sandboxed CI and local multi-instance setups).
class SystemLinkLoopbackBus {
 public:
  struct Impl;

  SystemLinkLoopbackBus();
  ~SystemLinkLoopbackBus();
  SystemLinkLoopbackBus(const SystemLinkLoopbackBus&) = delete;
  SystemLinkLoopbackBus& operator=(const SystemLinkLoopbackBus&) = delete;

  [[nodiscard]] static std::shared_ptr<SystemLinkLoopbackBus> Create();
  [[nodiscard]] std::size_t PeerCount() const noexcept;

  [[nodiscard]] Impl& impl() noexcept { return *impl_; }
  [[nodiscard]] const Impl& impl() const noexcept { return *impl_; }

 private:
  std::unique_ptr<Impl> impl_;
};

struct MacNetworkConfig {
  bool apply_cvar_overrides = true;
  NetworkMode mode = NetworkMode::kOffline;
  std::uint16_t system_link_port = default_system_link_port;
  bool bonjour_enabled = true;
  // When false, sockets and discovery operate purely over the attached SystemLinkLoopbackBus
  // (zero host sockets or mDNSResponder IPC — ideal for sandboxed unit tests).
  bool enable_host_sockets = true;
  std::string service_name;
  std::string rest_endpoint;
  std::array<std::uint8_t, 6> mac_address{};
  std::uint32_t local_virtual_ipv4 = 0U;
  // Real host LAN IPv4 advertised in Bonjour TXT `"lan"` and used for physical UDP transport.
  // When 0, resolved via getifaddrs() (active non-loopback IPv4, falling back to 127.0.0.1).
  std::uint32_t host_lan_ipv4 = 0U;
  // Optional directed subnet broadcast IPv4 (`ifa_dstaddr`) override for deterministic testing.
  // When 0, resolved automatically from the selected LAN interface in getifaddrs().
  std::uint32_t host_subnet_broadcast_ipv4 = 0U;
};

// Native macOS 27 INetworkSystem combining POSIX UDP/TCP sockets, macOS Network.framework Bonjour
// mDNS (_xello-syslink._udp) advertising & browsing, virtual System Link peer mapping (10.36.x.y),
// broadcast-to-peer fanout, QoS probe responder, optional user-configured REST matchmaking hook,
// and an in-process SystemLinkLoopbackBus for deterministic multi-instance testing.
//
// Pure C++23 PIMPL header: zero Objective-C or Network.framework headers leak to callers.
class MacNetworkSystem final : public INetworkSystem {
 public:
  struct Impl;

  explicit MacNetworkSystem(MacNetworkConfig config = {});
  ~MacNetworkSystem() override;

  MacNetworkSystem(const MacNetworkSystem&) = delete;
  MacNetworkSystem& operator=(const MacNetworkSystem&) = delete;
  MacNetworkSystem(MacNetworkSystem&&) = delete;
  MacNetworkSystem& operator=(MacNetworkSystem&&) = delete;

  // Lifecycle & config.
  bool Initialize() override;
  void Shutdown() override;
  [[nodiscard]] bool IsInitialized() const noexcept override;
  [[nodiscard]] NetworkMode mode() const noexcept override;
  [[nodiscard]] std::string_view BackendName() const noexcept override { return "macos"; }

  // Guest Winsock / UDP-TCP socket table.
  std::uint32_t Socket(std::int32_t af, std::int32_t type, std::int32_t protocol) override;
  std::int32_t CloseSocket(std::uint32_t sock) override;
  std::int32_t ShutdownSocket(std::uint32_t sock, std::int32_t how) override;
  std::int32_t IoctlSocket(std::uint32_t sock, std::uint32_t cmd, std::uint32_t* arg) override;
  std::int32_t SetSockOpt(std::uint32_t sock, std::int32_t level, std::int32_t optname,
                          std::span<const std::uint8_t> optval) override;
  std::int32_t GetSockOpt(std::uint32_t sock, std::int32_t level, std::int32_t optname,
                          std::span<std::uint8_t> optval, std::uint32_t* inout_len) override;
  std::int32_t GetSockName(std::uint32_t sock, SocketAddress* out_addr) override;
  std::int32_t Bind(std::uint32_t sock, const SocketAddress& addr) override;
  std::int32_t Connect(std::uint32_t sock, const SocketAddress& addr) override;
  std::int32_t Listen(std::uint32_t sock, std::int32_t backlog) override;
  std::uint32_t Accept(std::uint32_t sock, SocketAddress* out_addr) override;
  std::int32_t Select(SelectFdSet* readfds, SelectFdSet* writefds, SelectFdSet* exceptfds,
                      std::int64_t timeout_us) override;
  std::int32_t RegisterSocketEventCallback(std::uint32_t sock, std::uint32_t network_events,
                                           SocketEventCallback callback) override;
  std::int32_t Recv(std::uint32_t sock, std::span<std::uint8_t> buf, std::int32_t flags) override;
  std::int32_t RecvFrom(std::uint32_t sock, std::span<std::uint8_t> buf, std::int32_t flags,
                        SocketAddress* out_from) override;
  std::int32_t Send(std::uint32_t sock, std::span<const std::uint8_t> data,
                    std::int32_t flags) override;
  std::int32_t SendTo(std::uint32_t sock, std::span<const std::uint8_t> data, std::int32_t flags,
                      const SocketAddress& to) override;
  [[nodiscard]] std::int32_t GetLastError() const noexcept override;
  void SetLastError(std::int32_t error) noexcept override;

  // Xbox 360 XNet / System Link primitives.
  std::uint32_t XNetStartup() override;
  std::uint32_t XNetCleanup() override;
  std::uint32_t GetTitleXnAddr(XnAddr* out_addr) const override;
  [[nodiscard]] std::uint32_t GetEthernetLinkStatus() const noexcept override;
  std::uint32_t CreateKey(XnKid* out_kid, XnKey* out_key) override;
  std::uint32_t RegisterKey(const XnKid& kid, const XnKey& key) override;
  std::uint32_t UnregisterKey(const XnKid& kid) override;
  std::uint32_t XnAddrToInAddr(const XnAddr& xnaddr, const XnKid& kid,
                               std::uint32_t* out_in_addr) override;
  std::uint32_t InAddrToXnAddr(std::uint32_t in_addr, XnAddr* out_xnaddr,
                               XnKid* out_kid) const override;
  std::uint32_t UnregisterInAddr(std::uint32_t in_addr) override;
  [[nodiscard]] std::uint32_t GetConnectStatus(std::uint32_t in_addr) const noexcept override;
  std::uint32_t QosListen(const XnKid& kid, std::span<const std::uint8_t> data,
                          std::uint32_t bits_per_sec, std::uint32_t flags) override;
  std::uint32_t QosLookup(std::span<const XnAddr> targets, std::span<const XnKid> kids,
                          std::span<const XnKey> keys, std::uint32_t flags,
                          std::vector<QosProbeResult>* out_results) override;
  [[nodiscard]] std::vector<SystemLinkPeer> DiscoverSystemLinkPeers() const override;
  bool PublishSystemLinkService(std::string_view service_name, std::uint32_t title_id,
                                std::uint16_t port) override;

  // Optional user-configured REST matchmaking interface.
  void SetRestEndpoint(std::string_view endpoint_url) override;
  [[nodiscard]] std::string RestEndpoint() const override;
  [[nodiscard]] bool IsRestConfigured() const noexcept override;

  // Deterministic in-process System Link loopback peer bus & explicit LAN peer mapping controls.
  void AttachPeerBus(const std::shared_ptr<SystemLinkLoopbackBus>& bus);
  void DetachPeerBus();
  void RegisterSystemLinkPeer(const SystemLinkPeer& peer);
  void UnregisterSystemLinkPeer(std::string_view service_name);
  [[nodiscard]] std::uint16_t system_link_port() const noexcept;
  [[nodiscard]] std::uint16_t published_port() const noexcept;
  [[nodiscard]] std::uint16_t discovery_port() const noexcept;
  [[nodiscard]] std::uint32_t local_host_ipv4() const noexcept;
  [[nodiscard]] std::uint32_t local_subnet_broadcast_ipv4() const noexcept;
  [[nodiscard]] bool is_bonjour_active() const noexcept;

  // Creates two initialized System Link MacNetworkSystem peers joined on a shared
  // SystemLinkLoopbackBus (sandbox-safe, zero host sockets, deterministic MACs & 10.36.0.x IPs).
  [[nodiscard]] static std::pair<std::unique_ptr<MacNetworkSystem>,
                                 std::unique_ptr<MacNetworkSystem>>
  CreateLocalLoopbackPair(std::uint16_t system_link_port = default_system_link_port);

 private:
  std::shared_ptr<Impl> impl_;
};

// Pure interface-filtering & Bonjour TXT LAN IPv4 predicates exposed for deterministic unit tests.
[[nodiscard]] bool IsValidBonjourLanIpv4(std::uint32_t ipv4) noexcept;
[[nodiscard]] bool ShouldAcceptLanInterfaceForSystemLink(std::string_view if_name,
                                                         unsigned int if_flags,
                                                         std::uint32_t ipv4) noexcept;

}  // namespace xello::net
