// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/net/network_system.h"

#include "xello/base/cvar.h"
#include "xello/kernel/kernel_state.h"
#include "xello/net/mac_network_system.h"
#include "xello/runtime/emulator.h"

#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace xello::net;

struct NetCVarGuard {
  ~NetCVarGuard() {
    try {
      auto& reg = xello::base::CVarRegistry::Instance();
      (void)reg.Set<std::string>("net.mode", std::string("offline"),
                                 xello::base::CVarSource::kRuntimeOverride);
      (void)reg.Set<std::int64_t>("net.system_link_port",
                                  static_cast<std::int64_t>(default_system_link_port),
                                  xello::base::CVarSource::kRuntimeOverride);
      (void)reg.Set<bool>("net.bonjour_enabled", true, xello::base::CVarSource::kRuntimeOverride);
      (void)reg.Set<std::string>("net.rest_endpoint", std::string(""),
                                 xello::base::CVarSource::kRuntimeOverride);
    } catch (...) {
      (void)std::fputs("NetCVarGuard suppressed unexpected exception\n", stderr);
    }
  }
};

}  // namespace

TEST_CASE("ParseIpv4Address, FormatIpv4Address, and net CVars match offline defaults",
          "[net][cvar]") {
  NetCVarGuard guard;
  RegisterNetworkCVars();

  CHECK(ModuleName() == "xello-net");
  CHECK(ParseNetworkMode("offline") == NetworkMode::kOffline);
  CHECK(ParseNetworkMode("system_link") == NetworkMode::kSystemLink);
  CHECK(ParseNetworkMode("SYSTEM-LINK") == NetworkMode::kSystemLink);
  CHECK(ParseNetworkMode("rest") == NetworkMode::kRest);
  CHECK(ParseNetworkMode("unknown") == NetworkMode::kOffline);
  CHECK(ToString(NetworkMode::kOffline) == "offline");
  CHECK(ToString(NetworkMode::kSystemLink) == "system_link");
  CHECK(ToString(NetworkMode::kRest) == "rest");

  const NetworkCVarSettings settings = GetNetworkCVarSettings();
  CHECK(settings.mode == "offline");
  CHECK(settings.system_link_port == default_system_link_port);
  CHECK(settings.bonjour_enabled);
  CHECK(settings.rest_endpoint.empty());

  // IPv4 parser & formatter edge cases.
  CHECK(ParseIpv4Address("127.0.0.1") == 0x7F000001U);
  CHECK(ParseIpv4Address("0.0.0.0") == 0x00000000U);
  CHECK(ParseIpv4Address("255.255.255.255") == 0xFFFFFFFFU);
  CHECK(ParseIpv4Address("10.36.0.17") == 0x0A240011U);
  CHECK(ParseIpv4Address("192.168.1.254") == 0xC0A801FEU);

  CHECK(ParseIpv4Address("") == inaddr_none);
  CHECK(ParseIpv4Address("127.0.0") == inaddr_none);
  CHECK(ParseIpv4Address("127.0.0.1.") == inaddr_none);
  CHECK(ParseIpv4Address("127.0.0.256") == inaddr_none);
  CHECK(ParseIpv4Address("1.2.3.4.5") == inaddr_none);
  CHECK(ParseIpv4Address("127.0.0.1 ") == inaddr_none);
  CHECK(ParseIpv4Address("-1.0.0.1") == inaddr_none);
  CHECK(ParseIpv4Address("not.an.ip.addr") == inaddr_none);

  CHECK(FormatIpv4Address(0x7F000001U) == "127.0.0.1");
  CHECK(FormatIpv4Address(0x0A240011U) == "10.36.0.17");
}

TEST_CASE("NullNetworkSystem enforces deterministic offline contract", "[net][offline]") {
  NullNetworkSystem net;
  CHECK_FALSE(net.IsInitialized());
  CHECK(net.mode() == NetworkMode::kOffline);
  CHECK(net.BackendName() == "null");
  CHECK(net.backend_name() == "null");

  REQUIRE(net.Initialize());
  CHECK(net.IsInitialized());
  CHECK(net.XNetStartup() == 0U);
  CHECK(net.GetEthernetLinkStatus() == 0U);
  CHECK_FALSE(net.IsRestConfigured());
  net.SetRestEndpoint("https://example.invalid/matchmaking");
  CHECK(net.RestEndpoint().empty());
  CHECK_FALSE(net.IsRestConfigured());

  XnAddr local{};
  CHECK(net.GetTitleXnAddr(&local) == xnet_get_xnaddr_static);
  CHECK(local.ina == inaddr_loopback);
  CHECK(local.ina_online == 0U);

  // Offline socket creation fails cleanly with WSAENETDOWN.
  CHECK(net.Socket(af_inet, sock_dgram, ipproto_udp) == invalid_socket);
  CHECK(net.GetLastError() == wsa_enetdown);
  CHECK(net.CloseSocket(invalid_socket) == socket_error);
  CHECK(net.GetLastError() == wsa_enotsock);
  CHECK(net.CloseSocket(1U) == 0);
  CHECK(net.ShutdownSocket(1U, sd_both) == socket_error);
  CHECK(net.Listen(1U, 4) == socket_error);
  CHECK(net.Accept(1U, nullptr) == invalid_socket);

  std::uint32_t ioctl_arg = 1U;
  CHECK(net.IoctlSocket(1U, fionbio, &ioctl_arg) == socket_error);
  std::array<std::uint8_t, 4> opt_bytes{};
  std::uint32_t opt_len = 4U;
  CHECK(net.SetSockOpt(1U, sol_socket, so_broadcast, opt_bytes) == socket_error);
  CHECK(net.GetSockOpt(1U, sol_socket, so_broadcast, opt_bytes, &opt_len) == socket_error);
  SocketAddress sa{};
  CHECK(net.GetSockName(1U, &sa) == socket_error);
  CHECK(net.Bind(1U, sa) == socket_error);
  CHECK(net.Connect(1U, sa) == socket_error);

  SelectFdSet rfds{.sockets = {1U, 2U}};
  CHECK(net.Select(&rfds, nullptr, nullptr, 0) == 0);
  CHECK(rfds.sockets.empty());

  std::array<std::uint8_t, 8> io_buf{};
  CHECK(net.Recv(1U, io_buf, 0) == socket_error);
  CHECK(net.RecvFrom(1U, io_buf, 0, &sa) == socket_error);
  CHECK(net.Send(1U, io_buf, 0) == socket_error);
  CHECK(net.SendTo(1U, io_buf, 0, sa) == socket_error);

  // Offline XNet address resolution & key creation.
  XnKid kid{};
  XnKey key{};
  CHECK(net.CreateKey(&kid, &key) == 0U);
  CHECK((kid[0] & 0xF0U) == 0x80U);
  CHECK(net.RegisterKey(kid, key) == 0U);

  std::uint32_t resolved_in = 0U;
  CHECK(net.XnAddrToInAddr(local, kid, &resolved_in) == 0U);
  CHECK(resolved_in == inaddr_loopback);

  XnAddr remote{};
  remote.ina = 0x0A240099U;
  CHECK(net.XnAddrToInAddr(remote, kid, &resolved_in) == static_cast<std::uint32_t>(wsa_enetdown));

  XnAddr back{};
  XnKid back_kid{};
  CHECK(net.InAddrToXnAddr(inaddr_loopback, &back, &back_kid) == 0U);
  CHECK(back.ina == inaddr_loopback);
  CHECK(net.InAddrToXnAddr(0x08080808U, &back, &back_kid) ==
        static_cast<std::uint32_t>(wsa_host_not_found));
  CHECK(net.GetConnectStatus(inaddr_loopback) == xnet_connect_status_lost);
  CHECK(net.UnregisterInAddr(inaddr_loopback) == 0U);
  CHECK(net.UnregisterKey(kid) == 0U);

  std::vector<QosProbeResult> qos_res;
  CHECK(net.QosListen(kid, io_buf, 100000U, xnet_qos_listen_enable) == 0U);
  CHECK(net.QosLookup({}, {}, {}, 0U, &qos_res) == 0U);
  CHECK(qos_res.empty());
  CHECK(net.DiscoverSystemLinkPeers().empty());
  CHECK_FALSE(net.PublishSystemLinkService("Offline", 0x4D530919U, 3074U));

  CHECK(net.XNetCleanup() == 0U);
  net.Shutdown();
  CHECK_FALSE(net.IsInitialized());
}

TEST_CASE("2-instance MacNetworkSystem System Link discovery, broadcast, UDP/TCP, Select, and QoS",
          "[net][system_link]") {
  auto [peer_a, peer_b] = MacNetworkSystem::CreateLocalLoopbackPair(3074U);
  REQUIRE(peer_a != nullptr);
  REQUIRE(peer_b != nullptr);
  REQUIRE(peer_a->IsInitialized());
  REQUIRE(peer_b->IsInitialized());

  CHECK(peer_a->mode() == NetworkMode::kSystemLink);
  CHECK(peer_b->mode() == NetworkMode::kSystemLink);
  CHECK(peer_a->BackendName() == "macos");
  CHECK(peer_a->system_link_port() == 3074U);
  CHECK((peer_a->GetEthernetLinkStatus() & xnet_ethernet_link_active) != 0U);
  CHECK((peer_b->GetEthernetLinkStatus() & xnet_ethernet_link_active) != 0U);

  // Publish System Link services and verify mutual discovery without VPN.
  REQUIRE(peer_a->PublishSystemLinkService("Halo4-Host", 0x4D530919U, 3074U));
  REQUIRE(peer_b->PublishSystemLinkService("Halo4-Client", 0x4D530919U, 3074U));

  const auto peers_seen_by_a = peer_a->DiscoverSystemLinkPeers();
  const auto peers_seen_by_b = peer_b->DiscoverSystemLinkPeers();
  REQUIRE(peers_seen_by_a.size() == 1U);
  REQUIRE(peers_seen_by_b.size() == 1U);
  CHECK(peers_seen_by_a[0].service_name == "Halo4-Client");
  CHECK(peers_seen_by_a[0].title_id == 0x4D530919U);
  CHECK(peers_seen_by_a[0].port == 3074U);
  CHECK(peers_seen_by_b[0].service_name == "Halo4-Host");
  CHECK(peers_seen_by_b[0].is_local_loopback);

  // XNet key exchange & XNADDR <-> virtual 10.36.x.y translation.
  XnAddr addr_a{};
  XnAddr addr_b{};
  CHECK((peer_a->GetTitleXnAddr(&addr_a) & xnet_get_xnaddr_ethernet) != 0U);
  CHECK((peer_b->GetTitleXnAddr(&addr_b) & xnet_get_xnaddr_ethernet) != 0U);
  CHECK(addr_a.ina != addr_b.ina);
  CHECK((addr_a.ina & virtual_subnet_mask) == virtual_subnet_prefix);
  CHECK((addr_b.ina & virtual_subnet_mask) == virtual_subnet_prefix);

  XnKid session_kid{};
  XnKey session_key{};
  REQUIRE(peer_a->CreateKey(&session_kid, &session_key) == 0U);
  CHECK((session_kid[0] & 0xF0U) == 0x80U);
  REQUIRE(peer_a->RegisterKey(session_kid, session_key) == 0U);
  REQUIRE(peer_b->RegisterKey(session_kid, session_key) == 0U);

  std::uint32_t b_in_a = 0U;
  REQUIRE(peer_a->XnAddrToInAddr(addr_b, session_kid, &b_in_a) == 0U);
  CHECK(b_in_a == addr_b.ina);
  CHECK(peer_a->GetConnectStatus(b_in_a) == xnet_connect_status_connected);

  XnAddr resolved_b{};
  XnKid resolved_kid{};
  REQUIRE(peer_a->InAddrToXnAddr(b_in_a, &resolved_b, &resolved_kid) == 0U);
  CHECK(resolved_b.ab_enet == addr_b.ab_enet);
  CHECK(resolved_kid == session_kid);

  // Open UDP/VDP System Link sockets on both peers, configure options, and bind port 3074.
  const std::uint32_t sock_a = peer_a->Socket(af_inet, sock_dgram, ipproto_vdp);
  const std::uint32_t sock_b = peer_b->Socket(af_inet, sock_dgram, ipproto_udp);
  REQUIRE(sock_a != invalid_socket);
  REQUIRE(sock_b != invalid_socket);

  const std::int32_t one = 1;
  std::array<std::uint8_t, 4> one_bytes{};
  std::memcpy(one_bytes.data(), &one, sizeof(one));
  CHECK(peer_a->SetSockOpt(sock_a, sol_socket, so_broadcast, one_bytes) == 0);
  CHECK(peer_a->SetSockOpt(sock_a, sol_socket, so_insecure, one_bytes) == 0);
  CHECK(peer_b->SetSockOpt(sock_b, sol_socket, so_broadcast, one_bytes) == 0);

  std::array<std::uint8_t, 4> opt_out{};
  std::uint32_t opt_len = 4U;
  REQUIRE(peer_a->GetSockOpt(sock_a, sol_socket, so_broadcast, opt_out, &opt_len) == 0);
  std::int32_t opt_val = 0;
  std::memcpy(&opt_val, opt_out.data(), sizeof(opt_val));
  CHECK(opt_val == 1);

  std::uint32_t nonblock = 1U;
  CHECK(peer_a->IoctlSocket(sock_a, fionbio, &nonblock) == 0);
  CHECK(peer_b->IoctlSocket(sock_b, fionbio, &nonblock) == 0);

  const SocketAddress bind_any{
      .family = static_cast<std::uint16_t>(af_inet),
      .port = 3074U,
      .ipv4 = inaddr_any,
  };
  REQUIRE(peer_a->Bind(sock_a, bind_any) == 0);
  REQUIRE(peer_b->Bind(sock_b, bind_any) == 0);

  SocketAddress bound_a{};
  REQUIRE(peer_a->GetSockName(sock_a, &bound_a) == 0);
  CHECK(bound_a.port == 3074U);
  CHECK(bound_a.ipv4 == addr_a.ina);

  // 1. Broadcast LAN beacon from Peer A (255.255.255.255:3074) -> Peer B receives via Select +
  //    RecvFrom!
  const std::string beacon = "SYSLINK_BEACON_HALO4";
  const SocketAddress bcast_dst{
      .family = static_cast<std::uint16_t>(af_inet),
      .port = 3074U,
      .ipv4 = inaddr_broadcast,
  };
  const auto sent_bcast =
      peer_a->SendTo(sock_a,
                     std::span<const std::uint8_t>(
                         reinterpret_cast<const std::uint8_t*>(beacon.data()), beacon.size()),
                     0, bcast_dst);
  REQUIRE(sent_bcast == static_cast<std::int32_t>(beacon.size()));

  SelectFdSet b_read{.sockets = {sock_b}};
  CHECK(peer_b->Select(&b_read, nullptr, nullptr, 50'000) == 1);
  REQUIRE(b_read.sockets.size() == 1U);
  CHECK(b_read.sockets[0] == sock_b);

  std::uint32_t pending_bytes = 0U;
  REQUIRE(peer_b->IoctlSocket(sock_b, fionread, &pending_bytes) == 0);
  CHECK(pending_bytes == beacon.size());

  std::array<std::uint8_t, 64> rx_buf{};
  SocketAddress rx_from{};
  const std::int32_t rx_n = peer_b->RecvFrom(sock_b, rx_buf, 0, &rx_from);
  REQUIRE(rx_n == static_cast<std::int32_t>(beacon.size()));
  CHECK(std::string_view(reinterpret_cast<const char*>(rx_buf.data()),
                         static_cast<std::size_t>(rx_n)) == beacon);
  CHECK(rx_from.ipv4 == addr_a.ina);
  CHECK(rx_from.port == 3074U);

  // 2. Peer B translates Peer A's XNADDR and sends a direct unicast reply back to Peer A!
  std::uint32_t a_in_b = 0U;
  REQUIRE(peer_b->XnAddrToInAddr(addr_a, session_kid, &a_in_b) == 0U);
  const std::string reply = "SYSLINK_JOIN_ACCEPT";
  const SocketAddress unicast_to_a{
      .family = static_cast<std::uint16_t>(af_inet),
      .port = 3074U,
      .ipv4 = a_in_b,
  };
  REQUIRE(peer_b->SendTo(sock_b,
                         std::span<const std::uint8_t>(
                             reinterpret_cast<const std::uint8_t*>(reply.data()), reply.size()),
                         0, unicast_to_a) == static_cast<std::int32_t>(reply.size()));

  SelectFdSet a_read{.sockets = {sock_a}};
  CHECK(peer_a->Select(&a_read, nullptr, nullptr, 50'000) == 1);
  const std::int32_t rx_reply_n = peer_a->RecvFrom(sock_a, rx_buf, 0, &rx_from);
  REQUIRE(rx_reply_n == static_cast<std::int32_t>(reply.size()));
  CHECK(std::string_view(reinterpret_cast<const char*>(rx_buf.data()),
                         static_cast<std::size_t>(rx_reply_n)) == reply);
  CHECK(rx_from.ipv4 == addr_b.ina);

  // Non-blocking empty RecvFrom returns WSAEWOULDBLOCK cleanly.
  CHECK(peer_a->RecvFrom(sock_a, rx_buf, 0, &rx_from) == socket_error);
  CHECK(peer_a->GetLastError() == wsa_ewouldblock);

  // 3. QoS probe responder: Peer A advertises session metadata, Peer B probes Peer A via
  //    QosLookup!
  const std::string qos_payload = "MAP=HAVEN;PLAYERS=2/16";
  REQUIRE(peer_a->QosListen(
              session_kid,
              std::span<const std::uint8_t>(
                  reinterpret_cast<const std::uint8_t*>(qos_payload.data()), qos_payload.size()),
              250000U,
              xnet_qos_listen_enable | xnet_qos_listen_set_data |
                  xnet_qos_listen_set_bits_per_sec) == 0U);

  const std::array<XnAddr, 1> targets = {addr_a};
  const std::array<XnKid, 1> kids = {session_kid};
  const std::array<XnKey, 1> keys = {session_key};
  std::vector<QosProbeResult> qos_results;
  REQUIRE(peer_b->QosLookup(targets, kids, keys, 0U, &qos_results) == 0U);
  REQUIRE(qos_results.size() == 1U);
  const std::uint32_t expected_qos_flags =
      xnet_qos_flag_valid | xnet_qos_flag_available | xnet_qos_flag_data_valid;
  CHECK((static_cast<std::uint32_t>(qos_results[0].flags) & expected_qos_flags) ==
        expected_qos_flags);
  CHECK(qos_results[0].probes_recv == 4U);
  CHECK(qos_results[0].up_bits_per_sec == 250000U);
  CHECK(std::string(reinterpret_cast<const char*>(qos_results[0].data.data()),
                    qos_results[0].data.size()) == qos_payload);

  // 4. Bidirectional TCP loopback stream (Listen -> Connect -> Accept -> Send/Recv -> Shutdown).
  const std::uint32_t tcp_listen = peer_a->Socket(af_inet, sock_stream, ipproto_tcp);
  const std::uint32_t tcp_client = peer_b->Socket(af_inet, sock_stream, ipproto_tcp);
  REQUIRE(tcp_listen != invalid_socket);
  REQUIRE(tcp_client != invalid_socket);
  REQUIRE(peer_a->Bind(tcp_listen, SocketAddress{
                                       .family = static_cast<std::uint16_t>(af_inet),
                                       .port = 4000U,
                                       .ipv4 = inaddr_any,
                                   }) == 0);
  REQUIRE(peer_a->Listen(tcp_listen, 4) == 0);
  REQUIRE(peer_b->Connect(tcp_client, SocketAddress{
                                          .family = static_cast<std::uint16_t>(af_inet),
                                          .port = 4000U,
                                          .ipv4 = a_in_b,
                                      }) == 0);

  SocketAddress accepted_from{};
  const std::uint32_t tcp_server = peer_a->Accept(tcp_listen, &accepted_from);
  REQUIRE(tcp_server != invalid_socket);
  CHECK(accepted_from.ipv4 == addr_b.ina);

  const std::string tcp_msg = "TCP_LOBBY_SYNC";
  REQUIRE(peer_b->Send(tcp_client,
                       std::span<const std::uint8_t>(
                           reinterpret_cast<const std::uint8_t*>(tcp_msg.data()), tcp_msg.size()),
                       0) == static_cast<std::int32_t>(tcp_msg.size()));
  const std::int32_t tcp_rx = peer_a->Recv(tcp_server, rx_buf, 0);
  REQUIRE(tcp_rx == static_cast<std::int32_t>(tcp_msg.size()));
  CHECK(std::string_view(reinterpret_cast<const char*>(rx_buf.data()),
                         static_cast<std::size_t>(tcp_rx)) == tcp_msg);

  CHECK(peer_b->ShutdownSocket(tcp_client, sd_both) == 0);
  CHECK(peer_a->CloseSocket(tcp_server) == 0);
  CHECK(peer_a->CloseSocket(tcp_listen) == 0);
  CHECK(peer_b->CloseSocket(tcp_client) == 0);
  CHECK(peer_a->CloseSocket(sock_a) == 0);
  CHECK(peer_b->CloseSocket(sock_b) == 0);

  CHECK(peer_a->UnregisterInAddr(b_in_a) == 0U);
  CHECK(peer_a->UnregisterKey(session_kid) == 0U);
  peer_a->Shutdown();
  peer_b->Shutdown();
}

TEST_CASE("MacNetworkSystem REST hook is opt-in and native Bonjour lifecycle shuts down cleanly",
          "[net][macos]") {
  MacNetworkConfig cfg{};
  cfg.apply_cvar_overrides = false;
  cfg.mode = NetworkMode::kRest;
  cfg.bonjour_enabled = true;
  cfg.enable_host_sockets = true;
  cfg.system_link_port = 0U;

  MacNetworkSystem net(cfg);
  REQUIRE(net.Initialize());
  // REST matchmaking MUST be disabled unless explicitly configured by user!
  CHECK_FALSE(net.IsRestConfigured());
  CHECK(net.RestEndpoint().empty());

  net.SetRestEndpoint("invalid://not-http");
  CHECK_FALSE(net.IsRestConfigured());

  net.SetRestEndpoint("https://matchmaking.example.invalid/v1");
  CHECK(net.IsRestConfigured());
  CHECK(net.RestEndpoint() == "https://matchmaking.example.invalid/v1");

  XnAddr addr{};
  const std::uint32_t flags = net.GetTitleXnAddr(&addr);
  CHECK((flags & xnet_get_xnaddr_online) != 0U);

  // Publishing Bonjour mDNS service and immediately shutting down must not leak or hang even in
  // sandboxed environments without network access.
  CHECK(net.PublishSystemLinkService("Xello-LifecycleTest", 0x434307D4U, 3074U));

  net.SetRestEndpoint("");
  CHECK_FALSE(net.IsRestConfigured());

  net.Shutdown();
  CHECK_FALSE(net.IsInitialized());
  // Idempotent second shutdown.
  net.Shutdown();
}

TEST_CASE("Emulator wires INetworkSystem into SubsystemSnapshot and KernelState cleanly",
          "[net][runtime]") {
  xello::runtime::Emulator emu;
  xello::runtime::EmulatorConfig cfg{};
  cfg.enable_aot_cache = false;
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = false;
  cfg.network_backend = xello::runtime::NetworkBackendKind::kNull;

  REQUIRE(emu.Initialize(cfg));
  const auto snap = emu.AcquireSubsystemSnapshot();
  REQUIRE(snap.network_system != nullptr);
  REQUIRE(emu.network_system() != nullptr);
  REQUIRE(emu.network_system_shared() != nullptr);
  CHECK(emu.network_system()->BackendName() == "null");
  CHECK(emu.network_system()->mode() == NetworkMode::kOffline);
  REQUIRE(emu.kernel_state() != nullptr);
  CHECK(emu.kernel_state()->network_system() == emu.network_system());

  emu.Shutdown();
  CHECK(emu.network_system() == nullptr);
}

TEST_CASE(
    "S6-NET-01: Two MacNetworkSystem instances exchange real POSIX UDP datagrams without "
    "SystemLinkLoopbackBus, waking blocking RecvFrom promptly with virtual 10.36.x.y mapping",
    "[net][macos][sprint7]") {
  // Verify default host LAN resolution produces a valid non-virtual IPv4 address.
  {
    MacNetworkConfig probe_cfg{};
    probe_cfg.apply_cvar_overrides = false;
    probe_cfg.mode = NetworkMode::kSystemLink;
    probe_cfg.bonjour_enabled = false;
    probe_cfg.enable_host_sockets = true;
    MacNetworkSystem probe(probe_cfg);
    REQUIRE(probe.Initialize());
    const std::uint32_t host_ip = probe.local_host_ipv4();
    CHECK(host_ip != 0U);
    CHECK((host_ip & virtual_subnet_mask) != virtual_subnet_prefix);
    probe.Shutdown();
  }

  constexpr std::uint32_t k_vip_a = 0x0A240011U;  // 10.36.0.17
  constexpr std::uint32_t k_vip_b = 0x0A240022U;  // 10.36.0.34

  MacNetworkConfig cfg_a{};
  cfg_a.apply_cvar_overrides = false;
  cfg_a.mode = NetworkMode::kSystemLink;
  cfg_a.bonjour_enabled = false;
  cfg_a.enable_host_sockets = true;
  cfg_a.system_link_port = 0U;
  cfg_a.local_virtual_ipv4 = k_vip_a;
  cfg_a.host_lan_ipv4 = inaddr_loopback;
  cfg_a.mac_address = {0x00U, 0x50U, 0xF2U, 0xA0U, 0x01U, 0x01U};

  MacNetworkConfig cfg_b{};
  cfg_b.apply_cvar_overrides = false;
  cfg_b.mode = NetworkMode::kSystemLink;
  cfg_b.bonjour_enabled = false;
  cfg_b.enable_host_sockets = true;
  cfg_b.system_link_port = 0U;
  cfg_b.local_virtual_ipv4 = k_vip_b;
  cfg_b.host_lan_ipv4 = inaddr_loopback;
  cfg_b.mac_address = {0x00U, 0x50U, 0xF2U, 0xB0U, 0x02U, 0x02U};

  // Deliberately NO SystemLinkLoopbackBus attached — 100% real OS POSIX UDP sockets on 127.0.0.1!
  MacNetworkSystem peer_a(cfg_a);
  MacNetworkSystem peer_b(cfg_b);
  REQUIRE(peer_a.Initialize());
  REQUIRE(peer_b.Initialize());
  CHECK(peer_a.local_host_ipv4() == inaddr_loopback);
  CHECK(peer_b.local_host_ipv4() == inaddr_loopback);

  const std::uint32_t sock_a = peer_a.Socket(af_inet, sock_dgram, ipproto_udp);
  const std::uint32_t sock_b = peer_b.Socket(af_inet, sock_dgram, ipproto_udp);
  REQUIRE(sock_a != invalid_socket);
  REQUIRE(sock_b != invalid_socket);

  // Enable SO_BROADCAST on both sockets and bind ephemeral OS ports.
  const std::array<std::uint8_t, 4> one_le = {1U, 0U, 0U, 0U};
  REQUIRE(peer_a.SetSockOpt(sock_a, sol_socket, so_broadcast, one_le) == 0);
  REQUIRE(peer_b.SetSockOpt(sock_b, sol_socket, so_broadcast, one_le) == 0);

  REQUIRE(peer_a.Bind(sock_a, SocketAddress{
                                  .family = static_cast<std::uint16_t>(af_inet),
                                  .port = 0U,
                                  .ipv4 = inaddr_any,
                              }) == 0);
  REQUIRE(peer_b.Bind(sock_b, SocketAddress{
                                  .family = static_cast<std::uint16_t>(af_inet),
                                  .port = 0U,
                                  .ipv4 = inaddr_any,
                              }) == 0);

  SocketAddress bound_a{};
  SocketAddress bound_b{};
  REQUIRE(peer_a.GetSockName(sock_a, &bound_a) == 0);
  REQUIRE(peer_b.GetSockName(sock_b, &bound_b) == 0);
  REQUIRE(bound_a.port != 0U);
  REQUIRE(bound_b.port != 0U);
  CHECK(bound_a.port != bound_b.port);

  // Register each peer's real host LAN IP ("127.0.0.1") + virtual 10.36.x.y (as Bonjour TXT
  // `"lan"` + `"vip"` does across Macs on a LAN).
  XnAddr xn_a{};
  XnAddr xn_b{};
  CHECK((peer_a.GetTitleXnAddr(&xn_a) & xnet_get_xnaddr_static) != 0U);
  CHECK((peer_b.GetTitleXnAddr(&xn_b) & xnet_get_xnaddr_static) != 0U);
  peer_a.RegisterSystemLinkPeer(SystemLinkPeer{
      .service_name = "PeerB-RealUDP",
      .host_address = "127.0.0.1",
      .port = bound_b.port,
      .virtual_ipv4 = k_vip_b,
      .xnaddr = xn_b,
      .title_id = 0x4D530877U,
      .is_local_loopback = false,
  });
  peer_b.RegisterSystemLinkPeer(SystemLinkPeer{
      .service_name = "PeerA-RealUDP",
      .host_address = "127.0.0.1",
      .port = bound_a.port,
      .virtual_ipv4 = k_vip_a,
      .xnaddr = xn_a,
      .title_id = 0x4D530877U,
      .is_local_loopback = false,
  });

  // Verify WSAEventSelect-compatible callback fires on host_fd read pump arrival.
  std::atomic<std::uint32_t> read_events_fired{0U};
  REQUIRE(
      peer_b.RegisterSocketEventCallback(
          sock_b, fd_read_event, [&read_events_fired, sock_b](std::uint32_t s, std::uint32_t ev) {
            if (s == sock_b && (ev & fd_read_event) != 0U) {
              read_events_fired.fetch_add(1U, std::memory_order_acq_rel);
            }
          }) == 0);

  // Probe host AF_INET UDP loopback send permission first: restricted macOS sandboxes block
  // AF_INET sendto() with EPERM (wsa_eacces). Skip cleanly inside sandboxed ctest unless
  // XELLO_REQUIRE_HOST_NET=1 forces a hard assertion (mirroring XELLO_REQUIRE_GPU=1).
  {
    const std::array<std::uint8_t, 4> probe_pkt = {'P', 'I', 'N', 'G'};
    const std::int32_t probe_sent = peer_a.SendTo(sock_a, probe_pkt, 0,
                                                  SocketAddress{
                                                      .family = static_cast<std::uint16_t>(af_inet),
                                                      .port = bound_b.port,
                                                      .ipv4 = k_vip_b,
                                                  });
    if (probe_sent < 0 && peer_a.GetLastError() == wsa_eacces) {
      const char* req = std::getenv("XELLO_REQUIRE_HOST_NET");
      if (req != nullptr && std::string_view(req) == "1") {
        FAIL("XELLO_REQUIRE_HOST_NET=1 set, but POSIX UDP sendto(127.0.0.1) returned EPERM.");
      }
      CHECK(peer_a.CloseSocket(sock_a) == 0);
      CHECK(peer_b.CloseSocket(sock_b) == 0);
      peer_a.Shutdown();
      peer_b.Shutdown();
      return;
    }
    REQUIRE(probe_sent == static_cast<std::int32_t>(probe_pkt.size()));
    std::array<std::uint8_t, 16> drain_buf{};
    SocketAddress drain_from{};
    REQUIRE(peer_b.RecvFrom(sock_b, drain_buf, 0, &drain_from) ==
            static_cast<std::int32_t>(probe_pkt.size()));
    CHECK(drain_from.ipv4 == k_vip_a);
    CHECK(drain_from.port == bound_a.port);
    read_events_fired.store(0U, std::memory_order_release);
  }

  // Park a worker thread in BLOCKING RecvFrom on peer_b BEFORE peer_a sends.
  std::array<std::uint8_t, 128> rx_buf{};
  SocketAddress rx_from{};
  std::atomic<std::int32_t> rx_len{-1};
  std::atomic<bool> receiver_started{false};
  std::chrono::steady_clock::time_point send_time{};
  std::chrono::steady_clock::time_point wake_time{};

  std::thread rx_thread([&]() {
    receiver_started.store(true, std::memory_order_release);
    const std::int32_t n = peer_b.RecvFrom(sock_b, rx_buf, 0, &rx_from);
    wake_time = std::chrono::steady_clock::now();
    rx_len.store(n, std::memory_order_release);
  });
  struct ThreadJoinGuard {
    std::thread& t;
    MacNetworkSystem& net;
    std::uint32_t sock;
    ~ThreadJoinGuard() {
      if (t.joinable()) {
        (void)net.CloseSocket(sock);
        t.join();
      }
    }
  } rx_join_guard{.t = rx_thread, .net = peer_b, .sock = sock_b};

  while (!receiver_started.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(15));

  const std::string ping_msg = "REAL_POSIX_UDP_SYSLINK_PING";
  send_time = std::chrono::steady_clock::now();
  const std::int32_t sent =
      peer_a.SendTo(sock_a,
                    std::span<const std::uint8_t>(
                        reinterpret_cast<const std::uint8_t*>(ping_msg.data()), ping_msg.size()),
                    0,
                    SocketAddress{
                        .family = static_cast<std::uint16_t>(af_inet),
                        .port = bound_b.port,
                        .ipv4 = k_vip_b,
                    });
  REQUIRE(sent == static_cast<std::int32_t>(ping_msg.size()));

  rx_thread.join();
  const auto wakeup_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(wake_time - send_time).count();
  INFO("Blocking RecvFrom wakeup latency (ms): " << wakeup_ms);
  CHECK(wakeup_ms < 100);
  REQUIRE(rx_len.load(std::memory_order_acquire) == static_cast<std::int32_t>(ping_msg.size()));
  CHECK(std::string_view(reinterpret_cast<const char*>(rx_buf.data()), ping_msg.size()) ==
        ping_msg);
  // Real OS sender (127.0.0.1:bound_a.port) MUST reverse-map cleanly back to virtual 10.36.0.17!
  CHECK(rx_from.ipv4 == k_vip_a);
  CHECK(rx_from.port == bound_a.port);
  CHECK(read_events_fired.load(std::memory_order_acquire) >= 1U);

  // Bidirectional reply targeting reverse-mapped `rx_from` (10.36.0.17:bound_a.port).
  const std::string pong_msg = "REAL_POSIX_UDP_SYSLINK_PONG";
  REQUIRE(
      peer_b.SendTo(sock_b,
                    std::span<const std::uint8_t>(
                        reinterpret_cast<const std::uint8_t*>(pong_msg.data()), pong_msg.size()),
                    0, rx_from) == static_cast<std::int32_t>(pong_msg.size()));

  std::array<std::uint8_t, 128> reply_buf{};
  SocketAddress reply_from{};
  const std::int32_t reply_n = peer_a.RecvFrom(sock_a, reply_buf, 0, &reply_from);
  REQUIRE(reply_n == static_cast<std::int32_t>(pong_msg.size()));
  CHECK(std::string_view(reinterpret_cast<const char*>(reply_buf.data()), pong_msg.size()) ==
        pong_msg);
  CHECK(reply_from.ipv4 == k_vip_b);
  CHECK(reply_from.port == bound_b.port);

  // Real UDP broadcast fanout (255.255.255.255 -> peer_b's registered host LAN IP & port).
  const std::string bcast_msg = "REAL_POSIX_UDP_SYSLINK_BCAST";
  REQUIRE(
      peer_a.SendTo(sock_a,
                    std::span<const std::uint8_t>(
                        reinterpret_cast<const std::uint8_t*>(bcast_msg.data()), bcast_msg.size()),
                    0,
                    SocketAddress{
                        .family = static_cast<std::uint16_t>(af_inet),
                        .port = bound_b.port,
                        .ipv4 = inaddr_broadcast,
                    }) == static_cast<std::int32_t>(bcast_msg.size()));

  std::array<std::uint8_t, 128> bcast_buf{};
  SocketAddress bcast_from{};
  const std::int32_t bcast_n = peer_b.RecvFrom(sock_b, bcast_buf, 0, &bcast_from);
  REQUIRE(bcast_n == static_cast<std::int32_t>(bcast_msg.size()));
  CHECK(std::string_view(reinterpret_cast<const char*>(bcast_buf.data()), bcast_msg.size()) ==
        bcast_msg);
  CHECK(bcast_from.ipv4 == k_vip_a);

  CHECK(peer_a.CloseSocket(sock_a) == 0);
  CHECK(peer_b.CloseSocket(sock_b) == 0);
  peer_a.Shutdown();
  peer_b.Shutdown();
}

TEST_CASE("S6-NET-01: Emulator::Initialize wires live net.* CVars into MacNetworkConfig",
          "[net][runtime][sprint7]") {
  NetCVarGuard guard;
  RegisterNetworkCVars();
  auto& reg = xello::base::CVarRegistry::Instance();
  REQUIRE(reg.Set<std::string>("net.mode", std::string("system_link"),
                               xello::base::CVarSource::kRuntimeOverride));
  REQUIRE(reg.Set<std::int64_t>("net.system_link_port", 4074,
                                xello::base::CVarSource::kRuntimeOverride));
  REQUIRE(reg.Set<bool>("net.bonjour_enabled", false, xello::base::CVarSource::kRuntimeOverride));
  REQUIRE(reg.Set<std::string>("net.rest_endpoint", std::string("https://match.example.invalid/v1"),
                               xello::base::CVarSource::kRuntimeOverride));

  xello::runtime::Emulator emu;
  xello::runtime::EmulatorConfig cfg{};
  cfg.enable_aot_cache = false;
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = false;
  cfg.network_backend = xello::runtime::NetworkBackendKind::kMac;

  REQUIRE(emu.Initialize(cfg));
  REQUIRE(emu.network_system() != nullptr);
  CHECK(emu.network_system()->BackendName() == "macos");
  CHECK(emu.network_system()->mode() == NetworkMode::kSystemLink);
  CHECK(emu.network_system()->IsRestConfigured());
  CHECK(emu.network_system()->RestEndpoint() == "https://match.example.invalid/v1");
  emu.Shutdown();
}
