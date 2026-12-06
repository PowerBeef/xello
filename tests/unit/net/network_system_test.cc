// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/net/network_system.h"

#include "xello/base/cvar.h"
#include "xello/base/endian.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/kernel/export_resolver.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xam.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xevent.h"
#include "xello/memory/memory.h"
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
#include <net/if.h>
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
      reg.Register<std::string>("net", "mode", std::string("offline")).ResetToDefault();
      reg.Register<std::int64_t>("net", "system_link_port",
                                 static_cast<std::int64_t>(default_system_link_port))
          .ResetToDefault();
      reg.Register<bool>("net", "bonjour_enabled", true).ResetToDefault();
      reg.Register<std::string>("net", "rest_endpoint", std::string("")).ResetToDefault();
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

TEST_CASE(
    "Sprint 8 S7-NET-01 & S7-NET-03: NIC/Bonjour IPv4 validation, auto-Bonjour publish, "
    "directed subnet broadcast, and live Emulator net.mode swap",
    "[net][macos][sprint8]") {
  NetCVarGuard guard;
  RegisterNetworkCVars();

  // 1. NIC & Bonjour TXT IPv4 validation filters VPN/AWDL/LLW/VM/bridge/loopback cleanly.
  constexpr unsigned int k_up_bcast = IFF_UP | IFF_RUNNING | IFF_BROADCAST;
  constexpr std::uint32_t k_lan_ip = 0xC0A8012AU;  // 192.168.1.42
  CHECK(ShouldAcceptLanInterfaceForSystemLink("en0", k_up_bcast, k_lan_ip));
  CHECK(ShouldAcceptLanInterfaceForSystemLink("en5", IFF_UP | IFF_RUNNING, k_lan_ip));
  CHECK_FALSE(ShouldAcceptLanInterfaceForSystemLink("en0", IFF_UP | IFF_BROADCAST, k_lan_ip));
  CHECK_FALSE(ShouldAcceptLanInterfaceForSystemLink("lo0", IFF_UP | IFF_RUNNING | IFF_LOOPBACK,
                                                    inaddr_loopback));
  CHECK_FALSE(ShouldAcceptLanInterfaceForSystemLink("en0", IFF_UP | IFF_RUNNING | IFF_POINTOPOINT,
                                                    k_lan_ip));
  CHECK_FALSE(ShouldAcceptLanInterfaceForSystemLink("utun0", k_up_bcast, k_lan_ip));
  CHECK_FALSE(ShouldAcceptLanInterfaceForSystemLink("ipsec0", k_up_bcast, k_lan_ip));
  CHECK_FALSE(ShouldAcceptLanInterfaceForSystemLink("ppp0", k_up_bcast, k_lan_ip));
  CHECK_FALSE(ShouldAcceptLanInterfaceForSystemLink("awdl0", k_up_bcast, k_lan_ip));
  CHECK_FALSE(ShouldAcceptLanInterfaceForSystemLink("llw0", k_up_bcast, k_lan_ip));
  CHECK_FALSE(ShouldAcceptLanInterfaceForSystemLink("vmnet1", k_up_bcast, k_lan_ip));
  CHECK_FALSE(ShouldAcceptLanInterfaceForSystemLink("vmenet0", k_up_bcast, k_lan_ip));
  CHECK_FALSE(ShouldAcceptLanInterfaceForSystemLink("bridge0", k_up_bcast, k_lan_ip));
  CHECK_FALSE(ShouldAcceptLanInterfaceForSystemLink("anpi0", k_up_bcast, k_lan_ip));
  CHECK_FALSE(ShouldAcceptLanInterfaceForSystemLink("", k_up_bcast, k_lan_ip));

  CHECK(IsValidBonjourLanIpv4(k_lan_ip));
  CHECK(IsValidBonjourLanIpv4(0x0A000005U));  // 10.0.0.5
  CHECK_FALSE(IsValidBonjourLanIpv4(inaddr_any));
  CHECK_FALSE(IsValidBonjourLanIpv4(inaddr_broadcast));
  CHECK_FALSE(IsValidBonjourLanIpv4(inaddr_loopback));
  CHECK_FALSE(IsValidBonjourLanIpv4(0x7F010203U));  // 127.1.2.3

  // 2. Auto-Bonjour advertising in MacNetworkSystem::Initialize + discovery_port binding.
  {
    MacNetworkConfig auto_bj_cfg{};
    auto_bj_cfg.apply_cvar_overrides = false;
    auto_bj_cfg.mode = NetworkMode::kSystemLink;
    auto_bj_cfg.bonjour_enabled = true;
    auto_bj_cfg.enable_host_sockets = true;
    auto_bj_cfg.system_link_port = 0U;
    MacNetworkSystem auto_bj(auto_bj_cfg);
    REQUIRE(auto_bj.Initialize());
    CHECK(auto_bj.is_bonjour_active());
    CHECK(auto_bj.discovery_port() != 0U);
    auto_bj.Shutdown();
  }

  // 3. Emulator::SyncRuntimeCVarsToSubsystems dynamically activates MacNetworkSystem when net.mode
  //    changes from "offline" -> "system_link" post-Initialize (e.g. via TitleProfile).
  {
    auto& reg = xello::base::CVarRegistry::Instance();
    reg.Register<std::string>("net", "mode", std::string("offline")).ResetToDefault();
    REQUIRE(reg.Set<std::string>("net.mode", std::string("offline"),
                                 xello::base::CVarSource::kGlobalToml));
    REQUIRE(reg.Set<bool>("net.bonjour_enabled", false, xello::base::CVarSource::kRuntimeOverride));

    xello::runtime::Emulator emu;
    xello::runtime::EmulatorConfig cfg{};
    cfg.enable_aot_cache = false;
    cfg.enable_vblank_thread = false;
    cfg.enable_audio_pump = false;
    cfg.network_backend = xello::runtime::NetworkBackendKind::kNull;
    REQUIRE(emu.Initialize(cfg));
    CHECK(emu.network_system()->BackendName() == "null");

    REQUIRE(reg.Set<std::string>("net.mode", std::string("system_link"),
                                 xello::base::CVarSource::kProfileToml));
    emu.SyncRuntimeCVarsToSubsystems();
    REQUIRE(emu.network_system() != nullptr);
    CHECK(emu.network_system()->BackendName() == "macos");
    CHECK(emu.network_system()->mode() == NetworkMode::kSystemLink);
    CHECK(emu.kernel_state()->network_system() == emu.network_system());

    REQUIRE(reg.Set<std::string>("net.mode", std::string("offline"),
                                 xello::base::CVarSource::kRuntimeOverride));
    emu.SyncRuntimeCVarsToSubsystems();
    CHECK(emu.network_system()->BackendName() == "null");
    emu.Shutdown();
  }

  // 4. Directed subnet broadcast (ifa_dstaddr) delivers 255.255.255.255 BEFORE Bonjour peer
  //    discovery populates bonjour_peers, and unbound SendTo auto-binds an ephemeral port!
  {
    constexpr std::uint32_t k_vip_a = 0x0A240051U;
    constexpr std::uint32_t k_vip_b = 0x0A240052U;
    MacNetworkConfig cfg_a{};
    cfg_a.apply_cvar_overrides = false;
    cfg_a.mode = NetworkMode::kSystemLink;
    cfg_a.bonjour_enabled = false;
    cfg_a.enable_host_sockets = true;
    cfg_a.system_link_port = 0U;
    cfg_a.local_virtual_ipv4 = k_vip_a;
    cfg_a.host_lan_ipv4 = inaddr_loopback;
    cfg_a.host_subnet_broadcast_ipv4 = inaddr_loopback;

    MacNetworkConfig cfg_b = cfg_a;
    cfg_b.local_virtual_ipv4 = k_vip_b;

    MacNetworkSystem peer_a(cfg_a);
    MacNetworkSystem peer_b(cfg_b);
    REQUIRE(peer_a.Initialize());
    REQUIRE(peer_b.Initialize());
    CHECK(peer_a.DiscoverSystemLinkPeers().empty());

    const std::uint32_t sock_a = peer_a.Socket(af_inet, sock_dgram, ipproto_udp);
    const std::uint32_t sock_b = peer_b.Socket(af_inet, sock_dgram, ipproto_udp);
    REQUIRE(sock_a != invalid_socket);
    REQUIRE(sock_b != invalid_socket);

    const std::array<std::uint8_t, 4> one_le = {1U, 0U, 0U, 0U};
    REQUIRE(peer_a.SetSockOpt(sock_a, sol_socket, so_broadcast, one_le) == 0);
    REQUIRE(peer_b.Bind(sock_b, SocketAddress{
                                    .family = static_cast<std::uint16_t>(af_inet),
                                    .port = 0U,
                                    .ipv4 = inaddr_any,
                                }) == 0);
    SocketAddress bound_b{};
    REQUIRE(peer_b.GetSockName(sock_b, &bound_b) == 0);
    REQUIRE(bound_b.port != 0U);

    // Note: sock_a is deliberately UNBOUND before SendTo!
    const std::string msg = "SUBNET_DIRECTED_BCAST_NO_BONJOUR";
    const std::int32_t sent =
        peer_a.SendTo(sock_a,
                      std::span<const std::uint8_t>(
                          reinterpret_cast<const std::uint8_t*>(msg.data()), msg.size()),
                      0,
                      SocketAddress{
                          .family = static_cast<std::uint16_t>(af_inet),
                          .port = bound_b.port,
                          .ipv4 = inaddr_broadcast,
                      });
    if (sent < 0 && peer_a.GetLastError() == wsa_eacces) {
      const char* req = std::getenv("XELLO_REQUIRE_HOST_NET");
      if (req != nullptr && std::string_view(req) == "1") {
        FAIL("XELLO_REQUIRE_HOST_NET=1 set, but POSIX subnet broadcast returned EPERM.");
      }
      peer_a.Shutdown();
      peer_b.Shutdown();
      return;
    }
    REQUIRE(sent == static_cast<std::int32_t>(msg.size()));

    SocketAddress ephemeral_a{};
    REQUIRE(peer_a.GetSockName(sock_a, &ephemeral_a) == 0);
    CHECK(ephemeral_a.port != 0U);

    std::array<std::uint8_t, 64> rx_buf{};
    SocketAddress rx_from{};
    const std::int32_t rx_n = peer_b.RecvFrom(sock_b, rx_buf, 0, &rx_from);
    REQUIRE(rx_n == static_cast<std::int32_t>(msg.size()));
    CHECK(std::string_view(reinterpret_cast<const char*>(rx_buf.data()),
                           static_cast<std::size_t>(rx_n)) == msg);
    CHECK(rx_from.port == ephemeral_a.port);

    peer_a.Shutdown();
    peer_b.Shutdown();
  }
}

TEST_CASE(
    "Sprint 8 S7-NET-02 & S7-NET-03: Real POSIX SOCK_STREAM TCP, cross-host UDP QosLookup, "
    "io_queue CloseSocket safety, inaddr_table sender priority, and XAM overlapped WSA*",
    "[net][macos][xam][sprint8]") {
  constexpr std::uint32_t k_vip_a = 0x0A240061U;
  constexpr std::uint32_t k_vip_b = 0x0A240062U;

  MacNetworkConfig cfg_a{};
  cfg_a.apply_cvar_overrides = false;
  cfg_a.mode = NetworkMode::kSystemLink;
  cfg_a.bonjour_enabled = false;
  cfg_a.enable_host_sockets = true;
  cfg_a.system_link_port = 0U;
  cfg_a.local_virtual_ipv4 = k_vip_a;
  cfg_a.host_lan_ipv4 = inaddr_loopback;
  cfg_a.mac_address = {0x00U, 0x50U, 0xF2U, 0x61U, 0x01U, 0x01U};

  MacNetworkConfig cfg_b = cfg_a;
  cfg_b.local_virtual_ipv4 = k_vip_b;
  cfg_b.mac_address = {0x00U, 0x50U, 0xF2U, 0x62U, 0x02U, 0x02U};

  MacNetworkSystem peer_a(cfg_a);
  MacNetworkSystem peer_b(cfg_b);
  REQUIRE(peer_a.Initialize());
  REQUIRE(peer_b.Initialize());

  XnAddr xn_a{};
  XnAddr xn_b{};
  (void)peer_a.GetTitleXnAddr(&xn_a);
  (void)peer_b.GetTitleXnAddr(&xn_b);

  // Probe host socket permission first (sandboxed ctest skips cleanly unless
  // XELLO_REQUIRE_HOST_NET=1).
  {
    const std::uint32_t probe_s = peer_a.Socket(af_inet, sock_dgram, ipproto_udp);
    REQUIRE(probe_s != invalid_socket);
    const std::array<std::uint8_t, 1> b = {0x42U};
    const std::int32_t rc = peer_a.SendTo(probe_s, b, 0,
                                          SocketAddress{
                                              .family = static_cast<std::uint16_t>(af_inet),
                                              .port = peer_b.discovery_port(),
                                              .ipv4 = inaddr_loopback,
                                          });
    const std::int32_t err = peer_a.GetLastError();
    (void)peer_a.CloseSocket(probe_s);
    if (rc < 0 && err == wsa_eacces) {
      const char* req = std::getenv("XELLO_REQUIRE_HOST_NET");
      if (req != nullptr && std::string_view(req) == "1") {
        FAIL("XELLO_REQUIRE_HOST_NET=1 set, but POSIX socket send returned EPERM.");
      }
      peer_a.Shutdown();
      peer_b.Shutdown();
      return;
    }
  }

  // 1. [S7-NET-03] Cross-host UDP QosLookup over discovery_port() returning live RTT + payload!
  {
    const XnKid kid = {0x10U, 0x20U, 0x30U, 0x40U, 0x50U, 0x60U, 0x70U, 0x80U};
    const XnKey key{};
    const std::string qos_payload = "S8_LIVE_UDP_QOS_PAYLOAD";
    REQUIRE(peer_b.QosListen(
                kid,
                std::span<const std::uint8_t>(
                    reinterpret_cast<const std::uint8_t*>(qos_payload.data()), qos_payload.size()),
                384000U,
                xnet_qos_listen_enable | xnet_qos_listen_set_data |
                    xnet_qos_listen_set_bits_per_sec) == 0U);

    peer_a.RegisterSystemLinkPeer(SystemLinkPeer{
        .service_name = "PeerB-QoS",
        .host_address = "127.0.0.1",
        .port = peer_b.discovery_port(),
        .qos_port = peer_b.discovery_port(),
        .virtual_ipv4 = k_vip_b,
        .xnaddr = xn_b,
        .title_id = 0x4D530919U,
        .is_local_loopback = false,
    });

    std::vector<QosProbeResult> qos_out;
    const std::array<XnAddr, 1> addrs = {xn_b};
    const std::array<XnKid, 1> kids = {kid};
    const std::array<XnKey, 1> keys = {key};
    REQUIRE(peer_a.QosLookup(addrs, kids, keys, 0U, &qos_out) == 0U);
    REQUIRE(qos_out.size() == 1U);
    CHECK(qos_out[0].probes_xmit >= 1U);
    CHECK(qos_out[0].probes_recv >= 1U);
    CHECK(qos_out[0].rtt_min_ms <= qos_out[0].rtt_med_ms);
    constexpr std::uint32_t k_exp_flags = xnet_qos_flag_valid | xnet_qos_flag_available |
                                          xnet_qos_flag_data_valid | xnet_xnqosinfo_data_received;
    CHECK((static_cast<std::uint32_t>(qos_out[0].flags) & k_exp_flags) == k_exp_flags);
    CHECK(qos_out[0].up_bits_per_sec == 384000U);
    CHECK(std::string_view(reinterpret_cast<const char*>(qos_out[0].data.data()),
                           qos_out[0].data.size()) == qos_payload);
  }

  // 2. [S7-NET-02] Real POSIX SOCK_STREAM TCP: blocking Accept/Recv <100ms wakeup, VIP mapping,
  //    non-blocking Connect + Select, FIONREAD, and clean EOF!
  {
    const std::uint32_t listen_s = peer_b.Socket(af_inet, sock_stream, ipproto_tcp);
    const std::uint32_t client_s = peer_a.Socket(af_inet, sock_stream, ipproto_tcp);
    REQUIRE(listen_s != invalid_socket);
    REQUIRE(client_s != invalid_socket);

    REQUIRE(peer_b.Bind(listen_s, SocketAddress{
                                      .family = static_cast<std::uint16_t>(af_inet),
                                      .port = 0U,
                                      .ipv4 = inaddr_any,
                                  }) == 0);
    SocketAddress listen_addr{};
    REQUIRE(peer_b.GetSockName(listen_s, &listen_addr) == 0);
    REQUIRE(listen_addr.port != 0U);
    REQUIRE(peer_b.Listen(listen_s, 4) == 0);

    peer_a.RegisterSystemLinkPeer(SystemLinkPeer{
        .service_name = "PeerB-TCP",
        .host_address = "127.0.0.1",
        .port = listen_addr.port,
        .qos_port = peer_b.discovery_port(),
        .virtual_ipv4 = k_vip_b,
        .xnaddr = xn_b,
        .title_id = 0x4D530919U,
        .is_local_loopback = false,
    });
    peer_b.RegisterSystemLinkPeer(SystemLinkPeer{
        .service_name = "PeerA-TCP",
        .host_address = "127.0.0.1",
        .port = 3074U,
        .qos_port = peer_a.discovery_port(),
        .virtual_ipv4 = k_vip_a,
        .xnaddr = xn_a,
        .title_id = 0x4D530919U,
        .is_local_loopback = false,
    });

    std::atomic<bool> accept_ready{false};
    std::atomic<std::uint32_t> server_s{invalid_socket};
    SocketAddress accepted_peer{};
    std::chrono::steady_clock::time_point t_conn{};
    std::chrono::steady_clock::time_point t_acc{};

    std::thread accept_thread([&]() {
      accept_ready.store(true, std::memory_order_release);
      const std::uint32_t s = peer_b.Accept(listen_s, &accepted_peer);
      t_acc = std::chrono::steady_clock::now();
      server_s.store(s, std::memory_order_release);
    });
    while (!accept_ready.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));

    std::uint32_t nb_on = 1U;
    REQUIRE(peer_a.IoctlSocket(client_s, fionbio, &nb_on) == 0);
    t_conn = std::chrono::steady_clock::now();
    const std::int32_t c_rc =
        peer_a.Connect(client_s, SocketAddress{
                                     .family = static_cast<std::uint16_t>(af_inet),
                                     .port = listen_addr.port,
                                     .ipv4 = k_vip_b,
                                 });
    if (c_rc != 0) {
      CHECK(peer_a.GetLastError() == wsa_ewouldblock);
    }
    SelectFdSet rfds{};
    SelectFdSet wfds{.sockets = {client_s}};
    SelectFdSet efds{};
    REQUIRE(peer_a.Select(&rfds, &wfds, &efds, 1000000) >= 1);
    CHECK(wfds.sockets.size() == 1U);
    std::uint32_t nb_off = 0U;
    REQUIRE(peer_a.IoctlSocket(client_s, fionbio, &nb_off) == 0);

    accept_thread.join();
    const std::uint32_t acc_s = server_s.load(std::memory_order_acquire);
    REQUIRE(acc_s != invalid_socket);
    const auto accept_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t_acc - t_conn).count();
    CHECK(accept_ms < 250);
    CHECK(accepted_peer.ipv4 == k_vip_a);

    std::array<std::uint8_t, 128> tcp_rx{};
    std::atomic<bool> recv_ready{false};
    std::atomic<std::int32_t> recv_n{-1};
    std::chrono::steady_clock::time_point t_send{};
    std::chrono::steady_clock::time_point t_recv{};
    std::thread recv_thread([&]() {
      recv_ready.store(true, std::memory_order_release);
      const std::int32_t n = peer_b.Recv(acc_s, tcp_rx, 0);
      t_recv = std::chrono::steady_clock::now();
      recv_n.store(n, std::memory_order_release);
    });
    while (!recv_ready.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));

    const std::string payload = "S8_REAL_POSIX_TCP_STREAM_PAYLOAD";
    t_send = std::chrono::steady_clock::now();
    REQUIRE(peer_a.Send(client_s,
                        std::span<const std::uint8_t>(
                            reinterpret_cast<const std::uint8_t*>(payload.data()), payload.size()),
                        0) == static_cast<std::int32_t>(payload.size()));
    recv_thread.join();
    const auto recv_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t_recv - t_send).count();
    CHECK(recv_ms < 250);
    REQUIRE(recv_n.load(std::memory_order_acquire) == static_cast<std::int32_t>(payload.size()));
    CHECK(std::string_view(reinterpret_cast<const char*>(tcp_rx.data()), payload.size()) ==
          payload);

    const std::string reply = "S8_TCP_SERVER_ACK";
    REQUIRE(peer_b.Send(acc_s,
                        std::span<const std::uint8_t>(
                            reinterpret_cast<const std::uint8_t*>(reply.data()), reply.size()),
                        0) == static_cast<std::int32_t>(reply.size()));
    SelectFdSet client_rfds{.sockets = {client_s}};
    SelectFdSet empty_w{};
    SelectFdSet empty_e{};
    REQUIRE(peer_a.Select(&client_rfds, &empty_w, &empty_e, 1000000) == 1);
    std::uint32_t avail_bytes = 0U;
    REQUIRE(peer_a.IoctlSocket(client_s, fionread, &avail_bytes) == 0);
    CHECK(avail_bytes == reply.size());

    std::array<std::uint8_t, 64> ack_buf{};
    REQUIRE(peer_a.Recv(client_s, ack_buf, 0) == static_cast<std::int32_t>(reply.size()));
    CHECK(peer_b.ShutdownSocket(acc_s, sd_both) == 0);
    CHECK(peer_b.CloseSocket(acc_s) == 0);
    CHECK(peer_a.Recv(client_s, ack_buf, 0) == 0);

    CHECK(peer_a.CloseSocket(client_s) == 0);
    CHECK(peer_b.CloseSocket(listen_s) == 0);
  }

  // 3. [S7-NET-03] CloseSocket from inside io_queue callback (zero self-deadlock!) + inaddr_table
  //    priority over bonjour_peers when two peers share 127.0.0.1 on distinct ports!
  {
    const std::uint32_t victim_s = peer_b.Socket(af_inet, sock_dgram, ipproto_udp);
    const std::uint32_t sender_s = peer_a.Socket(af_inet, sock_dgram, ipproto_udp);
    REQUIRE(victim_s != invalid_socket);
    REQUIRE(sender_s != invalid_socket);
    REQUIRE(peer_b.Bind(victim_s, SocketAddress{
                                      .family = static_cast<std::uint16_t>(af_inet),
                                      .port = 0U,
                                      .ipv4 = inaddr_any,
                                  }) == 0);
    REQUIRE(peer_a.Bind(sender_s, SocketAddress{
                                      .family = static_cast<std::uint16_t>(af_inet),
                                      .port = 0U,
                                      .ipv4 = inaddr_any,
                                  }) == 0);
    SocketAddress victim_addr{};
    SocketAddress sender_addr{};
    REQUIRE(peer_b.GetSockName(victim_s, &victim_addr) == 0);
    REQUIRE(peer_a.GetSockName(sender_s, &sender_addr) == 0);

    XnAddr xn_nat_peer = xn_a;
    xn_nat_peer.ina = inaddr_loopback;
    xn_nat_peer.ina_online = inaddr_loopback;
    xn_nat_peer.port_online = sender_addr.port;
    xn_nat_peer.ab_enet = {0x00U, 0x50U, 0xF2U, 0x99U, 0x88U, 0x77U};
    const XnKid nat_kid = {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U};
    const XnKey nat_key{};
    REQUIRE(peer_b.RegisterKey(nat_kid, nat_key) == 0U);
    std::uint32_t mapped_nat_vip = 0U;
    REQUIRE(peer_b.XnAddrToInAddr(xn_nat_peer, nat_kid, &mapped_nat_vip) == 0U);
    CHECK(mapped_nat_vip != k_vip_a);

    const std::array<std::uint8_t, 4> pkt = {'N', 'A', 'T', '!'};
    REQUIRE(peer_a.SendTo(sender_s, pkt, 0,
                          SocketAddress{
                              .family = static_cast<std::uint16_t>(af_inet),
                              .port = victim_addr.port,
                              .ipv4 = inaddr_loopback,
                          }) == 4);
    std::array<std::uint8_t, 16> nat_rx{};
    SocketAddress nat_from{};
    REQUIRE(peer_b.RecvFrom(victim_s, nat_rx, 0, &nat_from) == 4);
    CHECK(nat_from.ipv4 == mapped_nat_vip);

    std::atomic<bool> closed_on_io_queue{false};
    REQUIRE(peer_b.RegisterSocketEventCallback(
                victim_s, fd_read_event, [&](std::uint32_t s, std::uint32_t) {
                  (void)peer_b.CloseSocket(s);
                  closed_on_io_queue.store(true, std::memory_order_release);
                }) == 0);
    REQUIRE(peer_a.SendTo(sender_s, pkt, 0,
                          SocketAddress{
                              .family = static_cast<std::uint16_t>(af_inet),
                              .port = victim_addr.port,
                              .ipv4 = inaddr_loopback,
                          }) == 4);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!closed_on_io_queue.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(closed_on_io_queue.load(std::memory_order_acquire));
    CHECK(peer_a.CloseSocket(sender_s) == 0);
  }

  // 4. [S7-NET-03] Overlapped XAM NetDll_WSAEventSelect (0x0010), NetDll_WSARecvFrom (0x0015),
  //    NetDll_WSASendTo (0x0019), and NetDll_WSAGetOverlappedResult (0x0011) end-to-end!
  {
    auto mem = std::make_shared<xello::memory::Memory>();
    REQUIRE(mem->Initialize());

    auto net_ks = std::make_shared<MacNetworkSystem>(cfg_b);
    REQUIRE(net_ks->Initialize());

    xello::kernel::KernelState ks;
    xello::kernel::KernelConfig kcfg{};
    kcfg.memory = mem.get();
    kcfg.network_system = net_ks.get();
    REQUIRE(ks.Initialize(kcfg));
    xello::kernel::xboxkrnl::RegisterXboxkrnlExports(ks);
    (void)xello::kernel::xam::RegisterXamExports(ks);

    const auto invoke_xam = [&](std::uint16_t ordinal, xello::cpu::ppc::PPCContext& ctx) {
      const auto* exp = ks.export_resolver().FindExport("xam.xex", ordinal);
      REQUIRE(exp != nullptr);
      REQUIRE(exp->implemented);
      ks.hle_dispatcher().DispatchExternCall(&ctx,
                                             xello::kernel::HleThunkDispatcher::hle_extern_id_base |
                                                 static_cast<std::uint64_t>(exp->hle_id));
    };

    const std::uint32_t scratch =
        mem->AllocateVirtual(0x10000U, 4096U, xello::memory::PageAccess::kReadWrite);
    REQUIRE(scratch != 0U);
    const std::uint32_t stack_base =
        mem->AllocateVirtual(0x10000U, 4096U, xello::memory::PageAccess::kReadWrite);
    REQUIRE(stack_base != 0U);

    xello::cpu::ppc::PPCContext ctx{};
    ctx.virtual_membase = mem->virtual_membase();
    ctx.r[1] = stack_base + 0x8000U;

    auto ev_sel = xello::kernel::MakeObject<xello::kernel::XEvent>(&ks);
    REQUIRE(ev_sel->Initialize(xello::kernel::EventType::kNotificationEvent, false));
    std::uint32_t h_ev_sel = xello::kernel::x_invalid_handle_value;
    REQUIRE(ks.object_table().AddHandle(ev_sel, &h_ev_sel) == xello::kernel::x_status_success);
    REQUIRE(h_ev_sel != xello::kernel::x_invalid_handle_value);

    auto ev_ov = xello::kernel::MakeObject<xello::kernel::XEvent>(&ks);
    REQUIRE(ev_ov->Initialize(xello::kernel::EventType::kNotificationEvent, false));
    std::uint32_t h_ev_ov = xello::kernel::x_invalid_handle_value;
    REQUIRE(ks.object_table().AddHandle(ev_ov, &h_ev_ov) == xello::kernel::x_status_success);
    REQUIRE(h_ev_ov != xello::kernel::x_invalid_handle_value);

    ctx.r[3] = 1U;
    ctx.r[4] = af_inet;
    ctx.r[5] = sock_dgram;
    ctx.r[6] = ipproto_udp;
    invoke_xam(0x0003U, ctx);
    const auto guest_sock = static_cast<std::uint32_t>(ctx.r[3]);
    REQUIRE(guest_sock != invalid_socket);

    const std::uint32_t bind_sa = scratch + 0x100U;
    mem->Write<std::uint16_t>(bind_sa + 0U, static_cast<std::uint16_t>(af_inet));
    mem->Write<std::uint16_t>(bind_sa + 2U, 0U);
    mem->Write<std::uint32_t>(bind_sa + 4U, inaddr_any);
    ctx.r[3] = 1U;
    ctx.r[4] = guest_sock;
    ctx.r[5] = bind_sa;
    ctx.r[6] = 16U;
    invoke_xam(0x000BU, ctx);
    REQUIRE(static_cast<std::int32_t>(ctx.r[3]) == 0);

    SocketAddress bound_guest{};
    REQUIRE(net_ks->GetSockName(guest_sock, &bound_guest) == 0);
    REQUIRE(bound_guest.port != 0U);

    ctx.r[3] = 1U;
    ctx.r[4] = guest_sock;
    ctx.r[5] = h_ev_sel;
    ctx.r[6] = fd_read_event;
    invoke_xam(0x0010U, ctx);
    CHECK(static_cast<std::int32_t>(ctx.r[3]) == 0);
    CHECK(ev_sel->QueryState() == 0);

    const std::uint32_t wsabuf_va = scratch + 0x200U;
    const std::uint32_t rx_data_va = scratch + 0x300U;
    const std::uint32_t nrecv_va = scratch + 0x400U;
    const std::uint32_t flags_va = scratch + 0x410U;
    const std::uint32_t from_va = scratch + 0x420U;
    const std::uint32_t fromlen_va = scratch + 0x440U;
    const std::uint32_t ov_va = scratch + 0x500U;

    mem->Write<std::uint32_t>(wsabuf_va + 0U, 64U);
    mem->Write<std::uint32_t>(wsabuf_va + 4U, rx_data_va);
    mem->Write<std::uint32_t>(flags_va, 0U);
    mem->Write<std::uint32_t>(fromlen_va, 16U);
    std::memset(mem->TranslateVirtual(ov_va), 0, 20U);
    mem->Write<std::uint32_t>(ov_va + 16U, h_ev_ov);

    const auto sp = static_cast<std::uint32_t>(ctx.r[1]);
    mem->Write<std::uint32_t>(sp + xello::kernel::ppc_stack_arg32_offset + 0U, ov_va);
    mem->Write<std::uint32_t>(sp + xello::kernel::ppc_stack_arg32_offset + 8U, 0U);

    ctx.r[3] = 1U;
    ctx.r[4] = guest_sock;
    ctx.r[5] = wsabuf_va;
    ctx.r[6] = 1U;
    ctx.r[7] = nrecv_va;
    ctx.r[8] = flags_va;
    ctx.r[9] = from_va;
    ctx.r[10] = fromlen_va;
    invoke_xam(0x0015U, ctx);
    CHECK(static_cast<std::int32_t>(ctx.r[3]) == socket_error);
    invoke_xam(0x001BU, ctx);
    CHECK(static_cast<std::int32_t>(ctx.r[3]) == wsa_io_pending);

    const std::uint32_t xfer_va = scratch + 0x600U;
    const std::uint32_t out_flags_va = scratch + 0x610U;
    ctx.r[3] = 1U;
    ctx.r[4] = guest_sock;
    ctx.r[5] = ov_va;
    ctx.r[6] = xfer_va;
    ctx.r[7] = 0U;
    ctx.r[8] = out_flags_va;
    invoke_xam(0x0011U, ctx);
    CHECK(ctx.r[3] == 0U);
    invoke_xam(0x001BU, ctx);
    CHECK(static_cast<std::int32_t>(ctx.r[3]) == wsa_io_incomplete);

    const std::uint32_t tx_s = peer_a.Socket(af_inet, sock_dgram, ipproto_udp);
    REQUIRE(tx_s != invalid_socket);
    const std::string ov_msg = "WSA_OVERLAPPED_RECVFROM_OK";
    REQUIRE(peer_a.SendTo(tx_s,
                          std::span<const std::uint8_t>(
                              reinterpret_cast<const std::uint8_t*>(ov_msg.data()), ov_msg.size()),
                          0,
                          SocketAddress{
                              .family = static_cast<std::uint16_t>(af_inet),
                              .port = bound_guest.port,
                              .ipv4 = inaddr_loopback,
                          }) == static_cast<std::int32_t>(ov_msg.size()));

    ctx.r[3] = 1U;
    ctx.r[4] = guest_sock;
    ctx.r[5] = ov_va;
    ctx.r[6] = xfer_va;
    ctx.r[7] = 1U;
    ctx.r[8] = out_flags_va;
    invoke_xam(0x0011U, ctx);
    CHECK(ctx.r[3] == 1U);
    CHECK(mem->Read<std::uint32_t>(xfer_va) == ov_msg.size());
    CHECK(ev_ov->QueryState() == 1);
    CHECK(ev_sel->QueryState() == 1);
    CHECK(std::string_view(reinterpret_cast<const char*>(mem->TranslateVirtual(rx_data_va)),
                           ov_msg.size()) == ov_msg);

    (void)ev_ov->Reset();
    const std::uint32_t tx_wsabuf_va = scratch + 0x700U;
    const std::uint32_t tx_data_va = scratch + 0x720U;
    const std::uint32_t nsent_va = scratch + 0x780U;
    const std::uint32_t to_va = scratch + 0x790U;
    const std::string tx_payload = "WSA_SENDTO_OK";
    std::memcpy(mem->TranslateVirtual(tx_data_va), tx_payload.data(), tx_payload.size());
    mem->Write<std::uint32_t>(tx_wsabuf_va + 0U, static_cast<std::uint32_t>(tx_payload.size()));
    mem->Write<std::uint32_t>(tx_wsabuf_va + 4U, tx_data_va);
    mem->Write<std::uint16_t>(to_va + 0U, static_cast<std::uint16_t>(af_inet));
    mem->Write<std::uint16_t>(to_va + 2U, bound_guest.port);
    mem->Write<std::uint32_t>(to_va + 4U, inaddr_loopback);
    std::memset(mem->TranslateVirtual(ov_va), 0, 20U);
    mem->Write<std::uint32_t>(ov_va + 16U, h_ev_ov);
    mem->Write<std::uint32_t>(sp + xello::kernel::ppc_stack_arg32_offset + 0U, ov_va);
    mem->Write<std::uint32_t>(sp + xello::kernel::ppc_stack_arg32_offset + 8U, 0U);

    ctx.r[3] = 1U;
    ctx.r[4] = guest_sock;
    ctx.r[5] = tx_wsabuf_va;
    ctx.r[6] = 1U;
    ctx.r[7] = nsent_va;
    ctx.r[8] = 0U;
    ctx.r[9] = to_va;
    ctx.r[10] = 16U;
    invoke_xam(0x0019U, ctx);
    CHECK(static_cast<std::int32_t>(ctx.r[3]) == 0);
    CHECK(mem->Read<std::uint32_t>(nsent_va) == tx_payload.size());
    CHECK(ev_ov->QueryState() == 1);

    CHECK(peer_a.CloseSocket(tx_s) == 0);
    ks.Shutdown();
    net_ks->Shutdown();
    mem->Shutdown();
  }

  peer_a.Shutdown();
  peer_b.Shutdown();
}

TEST_CASE(
    "Sprint 8 S7-NET-03: Sandbox-safe XAM NetDll_WSAEventSelect, overlapped WSARecvFrom/WSASendTo, "
    "and WSAGetOverlappedResult over SystemLinkLoopbackBus",
    "[net][xam][sprint8]") {
  auto [peer_a, peer_b] = MacNetworkSystem::CreateLocalLoopbackPair(3074U);
  REQUIRE(peer_a != nullptr);
  REQUIRE(peer_b != nullptr);

  auto mem = std::make_shared<xello::memory::Memory>();
  REQUIRE(mem->Initialize());

  xello::kernel::KernelState ks;
  xello::kernel::KernelConfig kcfg{};
  kcfg.memory = mem.get();
  kcfg.network_system = peer_b.get();
  REQUIRE(ks.Initialize(kcfg));
  xello::kernel::xboxkrnl::RegisterXboxkrnlExports(ks);
  (void)xello::kernel::xam::RegisterXamExports(ks);

  const auto invoke_xam = [&](std::uint16_t ordinal, xello::cpu::ppc::PPCContext& ctx) {
    const auto* exp = ks.export_resolver().FindExport("xam.xex", ordinal);
    REQUIRE(exp != nullptr);
    REQUIRE(exp->implemented);
    ks.hle_dispatcher().DispatchExternCall(&ctx,
                                           xello::kernel::HleThunkDispatcher::hle_extern_id_base |
                                               static_cast<std::uint64_t>(exp->hle_id));
  };

  const std::uint32_t scratch =
      mem->AllocateVirtual(0x10000U, 4096U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t stack_base =
      mem->AllocateVirtual(0x10000U, 4096U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(scratch != 0U);
  REQUIRE(stack_base != 0U);

  xello::cpu::ppc::PPCContext ctx{};
  ctx.virtual_membase = mem->virtual_membase();
  ctx.r[1] = stack_base + 0x8000U;

  auto ev_sel = xello::kernel::MakeObject<xello::kernel::XEvent>(&ks);
  REQUIRE(ev_sel->Initialize(xello::kernel::EventType::kNotificationEvent, false));
  std::uint32_t h_ev_sel = xello::kernel::x_invalid_handle_value;
  REQUIRE(ks.object_table().AddHandle(ev_sel, &h_ev_sel) == xello::kernel::x_status_success);

  auto ev_ov = xello::kernel::MakeObject<xello::kernel::XEvent>(&ks);
  REQUIRE(ev_ov->Initialize(xello::kernel::EventType::kNotificationEvent, false));
  std::uint32_t h_ev_ov = xello::kernel::x_invalid_handle_value;
  REQUIRE(ks.object_table().AddHandle(ev_ov, &h_ev_ov) == xello::kernel::x_status_success);

  ctx.r[3] = 1U;
  ctx.r[4] = af_inet;
  ctx.r[5] = sock_dgram;
  ctx.r[6] = ipproto_udp;
  invoke_xam(0x0003U, ctx);
  const auto guest_sock = static_cast<std::uint32_t>(ctx.r[3]);
  REQUIRE(guest_sock != invalid_socket);

  const std::uint32_t bind_sa = scratch + 0x100U;
  mem->Write<std::uint16_t>(bind_sa + 0U, static_cast<std::uint16_t>(af_inet));
  mem->Write<std::uint16_t>(bind_sa + 2U, 3074U);
  mem->Write<std::uint32_t>(bind_sa + 4U, inaddr_any);
  ctx.r[3] = 1U;
  ctx.r[4] = guest_sock;
  ctx.r[5] = bind_sa;
  ctx.r[6] = 16U;
  invoke_xam(0x000BU, ctx);
  REQUIRE(static_cast<std::int32_t>(ctx.r[3]) == 0);

  // Verify NetDll_XNetQosListen (0x0045) refreshes service metadata cleanly.
  const std::uint32_t kid_va = scratch + 0x140U;
  const std::uint32_t qos_va = scratch + 0x160U;
  mem->Write<std::uint64_t>(kid_va, 0x0102030405060708ULL);
  mem->Write<std::uint32_t>(qos_va, 0xCAFEBABEU);
  ctx.r[3] = 1U;
  ctx.r[4] = kid_va;
  ctx.r[5] = qos_va;
  ctx.r[6] = 4U;
  ctx.r[7] = 256000U;
  ctx.r[8] = xnet_qos_listen_enable | xnet_qos_listen_set_data | xnet_qos_listen_set_bits_per_sec;
  invoke_xam(0x0045U, ctx);
  CHECK(ctx.r[3] == 0U);

  ctx.r[3] = 1U;
  ctx.r[4] = guest_sock;
  ctx.r[5] = h_ev_sel;
  ctx.r[6] = fd_read_event;
  invoke_xam(0x0010U, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == 0);
  CHECK(ev_sel->QueryState() == 0);

  const std::uint32_t wsabuf_va = scratch + 0x200U;
  const std::uint32_t rx_data_va = scratch + 0x300U;
  const std::uint32_t nrecv_va = scratch + 0x400U;
  const std::uint32_t flags_va = scratch + 0x410U;
  const std::uint32_t from_va = scratch + 0x420U;
  const std::uint32_t fromlen_va = scratch + 0x440U;
  const std::uint32_t ov_va = scratch + 0x500U;

  mem->Write<std::uint32_t>(wsabuf_va + 0U, 64U);
  mem->Write<std::uint32_t>(wsabuf_va + 4U, rx_data_va);
  mem->Write<std::uint32_t>(flags_va, 0U);
  mem->Write<std::uint32_t>(fromlen_va, 16U);
  std::memset(mem->TranslateVirtual(ov_va), 0, 20U);
  mem->Write<std::uint32_t>(ov_va + 16U, h_ev_ov);

  const auto sp = static_cast<std::uint32_t>(ctx.r[1]);
  mem->Write<std::uint32_t>(sp + xello::kernel::ppc_stack_arg32_offset + 0U, ov_va);
  mem->Write<std::uint32_t>(sp + xello::kernel::ppc_stack_arg32_offset + 8U, 0U);

  ctx.r[3] = 1U;
  ctx.r[4] = guest_sock;
  ctx.r[5] = wsabuf_va;
  ctx.r[6] = 1U;
  ctx.r[7] = nrecv_va;
  ctx.r[8] = flags_va;
  ctx.r[9] = from_va;
  ctx.r[10] = fromlen_va;
  invoke_xam(0x0015U, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == socket_error);
  invoke_xam(0x001BU, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == wsa_io_pending);

  const std::uint32_t xfer_va = scratch + 0x600U;
  const std::uint32_t out_flags_va = scratch + 0x610U;
  ctx.r[3] = 1U;
  ctx.r[4] = guest_sock;
  ctx.r[5] = ov_va;
  ctx.r[6] = xfer_va;
  ctx.r[7] = 0U;
  ctx.r[8] = out_flags_va;
  invoke_xam(0x0011U, ctx);
  CHECK(ctx.r[3] == 0U);
  invoke_xam(0x001BU, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == wsa_io_incomplete);

  const std::uint32_t tx_s = peer_a->Socket(af_inet, sock_dgram, ipproto_udp);
  REQUIRE(tx_s != invalid_socket);
  const std::string ov_msg = "LOOPBACK_OVERLAPPED_RECVFROM_OK";
  REQUIRE(peer_a->SendTo(tx_s,
                         std::span<const std::uint8_t>(
                             reinterpret_cast<const std::uint8_t*>(ov_msg.data()), ov_msg.size()),
                         0,
                         SocketAddress{
                             .family = static_cast<std::uint16_t>(af_inet),
                             .port = 3074U,
                             .ipv4 = inaddr_broadcast,
                         }) == static_cast<std::int32_t>(ov_msg.size()));

  ctx.r[3] = 1U;
  ctx.r[4] = guest_sock;
  ctx.r[5] = ov_va;
  ctx.r[6] = xfer_va;
  ctx.r[7] = 1U;
  ctx.r[8] = out_flags_va;
  invoke_xam(0x0011U, ctx);
  CHECK(ctx.r[3] == 1U);
  CHECK(mem->Read<std::uint32_t>(xfer_va) == ov_msg.size());
  CHECK(ev_ov->QueryState() == 1);
  CHECK(ev_sel->QueryState() == 1);
  CHECK(std::string_view(reinterpret_cast<const char*>(mem->TranslateVirtual(rx_data_va)),
                         ov_msg.size()) == ov_msg);

  (void)ev_ov->Reset();
  const std::uint32_t tx_wsabuf_va = scratch + 0x700U;
  const std::uint32_t tx_data_va = scratch + 0x720U;
  const std::uint32_t nsent_va = scratch + 0x780U;
  const std::uint32_t to_va = scratch + 0x790U;
  const std::string tx_payload = "LOOPBACK_WSA_SENDTO_OK";
  std::memcpy(mem->TranslateVirtual(tx_data_va), tx_payload.data(), tx_payload.size());
  mem->Write<std::uint32_t>(tx_wsabuf_va + 0U, static_cast<std::uint32_t>(tx_payload.size()));
  mem->Write<std::uint32_t>(tx_wsabuf_va + 4U, tx_data_va);
  mem->Write<std::uint16_t>(to_va + 0U, static_cast<std::uint16_t>(af_inet));
  mem->Write<std::uint16_t>(to_va + 2U, 3074U);
  mem->Write<std::uint32_t>(to_va + 4U, inaddr_broadcast);
  std::memset(mem->TranslateVirtual(ov_va), 0, 20U);
  mem->Write<std::uint32_t>(ov_va + 16U, h_ev_ov);
  mem->Write<std::uint32_t>(sp + xello::kernel::ppc_stack_arg32_offset + 0U, ov_va);
  mem->Write<std::uint32_t>(sp + xello::kernel::ppc_stack_arg32_offset + 8U, 0U);

  ctx.r[3] = 1U;
  ctx.r[4] = guest_sock;
  ctx.r[5] = tx_wsabuf_va;
  ctx.r[6] = 1U;
  ctx.r[7] = nsent_va;
  ctx.r[8] = 0U;
  ctx.r[9] = to_va;
  ctx.r[10] = 16U;
  invoke_xam(0x0019U, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == 0);
  CHECK(mem->Read<std::uint32_t>(nsent_va) == tx_payload.size());
  CHECK(ev_ov->QueryState() == 1);

  CHECK(peer_a->CloseSocket(tx_s) == 0);
  ks.Shutdown();
  peer_a->Shutdown();
  peer_b->Shutdown();
  mem->Shutdown();
}

TEST_CASE(
    "Sprint13 [P1-NET-01..03][P2-NET-04]: Socket cap, XNetCleanup port 3074 rebind, QoS guard, "
    "peer cap, 24-bit MAC, MSG_PEEK/WSAEMSGSIZE, port pinning, key check, and Select WSAENOTSOCK",
    "[net][syslink][sprint13]") {
  // 1. [P1-NET-02] Socket cap (<= 256 -> WSAEMFILE) & XNetCleanup full reset + port 3074 rebind.
  SECTION("Socket cap enforces <= 256 (WSAEMFILE) and XNetCleanup resets all state & port 3074") {
    auto [peer_a, peer_b] = MacNetworkSystem::CreateLocalLoopbackPair(3074U);
    REQUIRE(peer_a->XNetStartup() == 0U);

    // Fill all 256 guest sockets; 257th MUST fail with WSAEMFILE.
    std::vector<std::uint32_t> handles;
    handles.reserve(256U);
    for (std::size_t i = 0U; i < 256U; ++i) {
      const std::uint32_t s = peer_a->Socket(af_inet, sock_dgram, ipproto_udp);
      REQUIRE(s != invalid_socket);
      handles.push_back(s);
    }
    CHECK(peer_a->Socket(af_inet, sock_dgram, ipproto_udp) == invalid_socket);
    CHECK(peer_a->GetLastError() == wsa_emfile);

    // Bind socket 0 to port 3074, register a key + QoS listener + peer inaddr, and park a waiter.
    REQUIRE(peer_a->Bind(handles[0], SocketAddress{
                                         .family = static_cast<std::uint16_t>(af_inet),
                                         .port = 3074U,
                                         .ipv4 = inaddr_any,
                                     }) == 0);
    XnKid kid{};
    XnKey key{};
    REQUIRE(peer_a->CreateKey(&kid, &key) == 0U);
    REQUIRE(peer_a->RegisterKey(kid, key) == 0U);
    REQUIRE(peer_a->QosListen(kid, std::span<const std::uint8_t>{}, 10000000U,
                              xnet_qos_listen_enable) == 0U);
    XnAddr addr_b{};
    (void)peer_b->GetTitleXnAddr(&addr_b);
    std::uint32_t mapped_b = 0U;
    REQUIRE(peer_a->XnAddrToInAddr(addr_b, kid, &mapped_b) == 0U);

    std::atomic<std::int32_t> waiter_rc{99};
    std::thread blocked_reader([&]() {
      std::array<std::uint8_t, 32> buf{};
      waiter_rc.store(peer_a->RecvFrom(handles[0], buf, 0, nullptr), std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));

    // XNetCleanup() drops refcount 1 -> 0: closes ALL 256 sockets, wakes waiter, clears keys/QoS!
    REQUIRE(peer_a->XNetCleanup() == 0U);
    blocked_reader.join();
    CHECK(waiter_rc.load(std::memory_order_acquire) == socket_error);

    // Old handles are gone (WSAENOTSOCK), registered key is cleared (WSAEINVAL), and title 2 can
    // immediately allocate & rebind UDP port 3074 cleanly!
    CHECK(peer_a->CloseSocket(handles[0]) == socket_error);
    CHECK(peer_a->GetLastError() == wsa_enotsock);
    CHECK(peer_a->XnAddrToInAddr(addr_b, kid, &mapped_b) == static_cast<std::uint32_t>(wsa_einval));

    REQUIRE(peer_a->XNetStartup() == 0U);
    const std::uint32_t s_relaunch = peer_a->Socket(af_inet, sock_dgram, ipproto_udp);
    REQUIRE(s_relaunch != invalid_socket);
    CHECK(peer_a->Bind(s_relaunch, SocketAddress{
                                       .family = static_cast<std::uint16_t>(af_inet),
                                       .port = 3074U,
                                       .ipv4 = inaddr_any,
                                   }) == 0);
    CHECK(peer_a->CloseSocket(s_relaunch) == 0);

    peer_a->Shutdown();
    peer_b->Shutdown();
  }

  // 2. [P1-NET-03] MSG_PEEK (TCP & UDP) and UDP WSAEMSGSIZE prefix copy.
  SECTION("UDP and TCP MSG_PEEK plus UDP WSAEMSGSIZE prefix copy") {
    auto [peer_a, peer_b] = MacNetworkSystem::CreateLocalLoopbackPair(3074U);

    // 2a. UDP MSG_PEEK + WSAEMSGSIZE.
    const std::uint32_t ua = peer_a->Socket(af_inet, sock_dgram, ipproto_udp);
    const std::uint32_t ub = peer_b->Socket(af_inet, sock_dgram, ipproto_udp);
    REQUIRE(ua != invalid_socket);
    REQUIRE(ub != invalid_socket);
    REQUIRE(peer_a->Bind(
                ua, SocketAddress{static_cast<std::uint16_t>(af_inet), 3074U, inaddr_any}) == 0);
    REQUIRE(peer_b->Bind(
                ub, SocketAddress{static_cast<std::uint16_t>(af_inet), 3074U, inaddr_any}) == 0);

    const std::string payload = "ABCDEFGHIJ";  // 10 bytes
    REQUIRE(peer_a->SendTo(
                ua,
                std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(payload.data()),
                                              payload.size()),
                0,
                SocketAddress{static_cast<std::uint16_t>(af_inet), 3074U, inaddr_broadcast}) == 10);

    // Oversized peek into 4-byte buffer: copies "ABCD", returns SOCKET_ERROR + WSAEMSGSIZE,
    // AND leaves full 10-byte datagram queued!
    std::array<std::uint8_t, 4> small_buf{};
    SocketAddress from{};
    CHECK(peer_b->RecvFrom(ub, small_buf, xello::net::msg_peek, &from) == socket_error);
    CHECK(peer_b->GetLastError() == wsa_emsgsize);
    CHECK(std::string_view(reinterpret_cast<const char*>(small_buf.data()), 4U) == "ABCD");

    // Full peek into 16-byte buffer succeeds (returns 10) AND leaves datagram queued!
    std::array<std::uint8_t, 16> full_buf{};
    CHECK(peer_b->RecvFrom(ub, full_buf, xello::net::msg_peek, &from) == 10);
    CHECK(std::string_view(reinterpret_cast<const char*>(full_buf.data()), 10U) == payload);

    // Non-peek read into 5-byte buffer copies "ABCDE", returns SOCKET_ERROR + WSAEMSGSIZE,
    // AND consumes/discards the datagram!
    std::array<std::uint8_t, 5> trunc_buf{};
    CHECK(peer_b->RecvFrom(ub, trunc_buf, 0, &from) == socket_error);
    CHECK(peer_b->GetLastError() == wsa_emsgsize);
    CHECK(std::string_view(reinterpret_cast<const char*>(trunc_buf.data()), 5U) == "ABCDE");

    // Queue is now empty (non-blocking returns WSAEWOULDBLOCK).
    std::uint32_t nb = 1U;
    REQUIRE(peer_b->IoctlSocket(ub, fionbio, &nb) == 0);
    CHECK(peer_b->RecvFrom(ub, full_buf, 0, &from) == socket_error);
    CHECK(peer_b->GetLastError() == wsa_ewouldblock);

    // 2b. TCP MSG_PEEK leaves stream bytes intact for subsequent non-peek Recv.
    const std::uint32_t srv = peer_a->Socket(af_inet, sock_stream, ipproto_tcp);
    const std::uint32_t cli = peer_b->Socket(af_inet, sock_stream, ipproto_tcp);
    REQUIRE(srv != invalid_socket);
    REQUIRE(cli != invalid_socket);
    REQUIRE(peer_a->Bind(
                srv, SocketAddress{static_cast<std::uint16_t>(af_inet), 3100U, inaddr_any}) == 0);
    REQUIRE(peer_a->Listen(srv, 4) == 0);
    XnAddr addr_a{};
    (void)peer_a->GetTitleXnAddr(&addr_a);
    REQUIRE(peer_b->Connect(
                cli, SocketAddress{static_cast<std::uint16_t>(af_inet), 3100U, addr_a.ina}) == 0);
    const std::uint32_t acc = peer_a->Accept(srv, nullptr);
    REQUIRE(acc != invalid_socket);
    const std::string tcp_msg = "HELLO_TCP";
    REQUIRE(peer_b->Send(cli,
                         std::span<const std::uint8_t>(
                             reinterpret_cast<const std::uint8_t*>(tcp_msg.data()), tcp_msg.size()),
                         0) == static_cast<std::int32_t>(tcp_msg.size()));
    std::array<std::uint8_t, 5> tcp_peek{};
    CHECK(peer_a->Recv(acc, tcp_peek, xello::net::msg_peek) == 5);
    CHECK(std::string_view(reinterpret_cast<const char*>(tcp_peek.data()), 5U) == "HELLO");
    std::array<std::uint8_t, 16> tcp_full{};
    CHECK(peer_a->Recv(acc, tcp_full, 0) == static_cast<std::int32_t>(tcp_msg.size()));
    CHECK(std::string_view(reinterpret_cast<const char*>(tcp_full.data()), tcp_msg.size()) ==
          tcp_msg);

    peer_a->Shutdown();
    peer_b->Shutdown();
  }

  // 3. [P1-NET-01][P2-NET-04] Bonjour peer cap <= 64, self-VIP rejection, 24-bit MAC entropy,
  //    published_port pinning to 3074, XnAddrToInAddr key verification, and Select WSAENOTSOCK.
  SECTION("Peer cap <= 64, self-VIP rejection, 24-bit MAC, port pinning, key check, Select error") {
    MacNetworkConfig cfg{};
    cfg.apply_cvar_overrides = false;
    cfg.mode = NetworkMode::kSystemLink;
    cfg.system_link_port = 3074U;
    cfg.bonjour_enabled = false;
    cfg.enable_host_sockets = false;
    cfg.service_name = "Xello-Sprint13-Test";
    MacNetworkSystem net(cfg);
    REQUIRE(net.Initialize());

    // Self-VIP peer MUST be rejected.
    XnAddr local_xna{};
    (void)net.GetTitleXnAddr(&local_xna);
    net.RegisterSystemLinkPeer(SystemLinkPeer{
        .service_name = "Spoofed-Self",
        .host_address = "192.168.1.99",
        .port = 3074U,
        .virtual_ipv4 = local_xna.ina,
    });
    CHECK(net.DiscoverSystemLinkPeers().empty());

    // Register 80 distinct peers -> MUST cap bonjour_peers at 64!
    for (std::uint32_t i = 1U; i <= 80U; ++i) {
      const std::uint32_t vip = virtual_subnet_prefix | (0x0200U + i);
      if (vip == local_xna.ina) {
        continue;
      }
      net.RegisterSystemLinkPeer(SystemLinkPeer{
          .service_name = "Peer-" + std::to_string(i),
          .host_address = "192.168.1." + std::to_string((i % 200U) + 10U),
          .port = 3074U,
          .virtual_ipv4 = vip,
      });
    }
    CHECK(net.DiscoverSystemLinkPeers().size() == 64U);

    // 24-bit MAC entropy: mac[3] is no longer hardcoded to 0x58 while OUI stays 00:50:F2.
    bool saw_non_0x58_byte3 = false;
    for (int i = 0; i < 16; ++i) {
      MacNetworkConfig mcfg{};
      mcfg.apply_cvar_overrides = false;
      mcfg.mode = NetworkMode::kSystemLink;
      mcfg.bonjour_enabled = false;
      mcfg.enable_host_sockets = false;
      MacNetworkSystem tmp(mcfg);
      REQUIRE(tmp.Initialize());
      XnAddr tmp_xna{};
      (void)tmp.GetTitleXnAddr(&tmp_xna);
      CHECK(tmp_xna.ab_enet[0] == 0x00U);
      CHECK(tmp_xna.ab_enet[1] == 0x50U);
      CHECK(tmp_xna.ab_enet[2] == 0xF2U);
      if (tmp_xna.ab_enet[3] != 0x58U) {
        saw_non_0x58_byte3 = true;
      }
      tmp.Shutdown();
    }
    CHECK(saw_non_0x58_byte3);

    // published_port pinning: binding 3074 pins published_port=3074; subsequent ephemeral (port 0)
    // and secondary non-preferred (port 4000) UDP binds MUST NOT overwrite 3074!
    const std::uint32_t s3074 = net.Socket(af_inet, sock_dgram, ipproto_udp);
    const std::uint32_t seph = net.Socket(af_inet, sock_dgram, ipproto_udp);
    const std::uint32_t s4000 = net.Socket(af_inet, sock_dgram, ipproto_udp);
    REQUIRE(s3074 != invalid_socket);
    REQUIRE(seph != invalid_socket);
    REQUIRE(s4000 != invalid_socket);
    REQUIRE(net.Bind(s3074,
                     SocketAddress{static_cast<std::uint16_t>(af_inet), 3074U, inaddr_any}) == 0);
    CHECK(net.published_port() == 3074U);
    REQUIRE(net.Bind(seph, SocketAddress{static_cast<std::uint16_t>(af_inet), 0U, inaddr_any}) ==
            0);
    CHECK(net.published_port() == 3074U);
    REQUIRE(net.Bind(s4000,
                     SocketAddress{static_cast<std::uint16_t>(af_inet), 4000U, inaddr_any}) == 0);
    CHECK(net.published_port() == 3074U);

    // XnAddrToInAddr MUST reject unregistered XNKID with WSAEINVAL and accept once registered.
    XnAddr remote_xna{};
    remote_xna.ina = virtual_subnet_prefix | 0x0505U;
    remote_xna.ab_enet = {0x00U, 0x50U, 0xF2U, 0x11U, 0x22U, 0x33U};
    XnKid unreg_kid = {0x81U, 0x02U, 0x03U, 0x04U, 0x05U, 0x06U, 0x07U, 0x08U};
    XnKey reg_key = {0xAAU};
    std::uint32_t resolved_vip = 0U;
    CHECK(net.XnAddrToInAddr(remote_xna, unreg_kid, &resolved_vip) ==
          static_cast<std::uint32_t>(wsa_einval));
    REQUIRE(net.RegisterKey(unreg_kid, reg_key) == 0U);
    CHECK(net.XnAddrToInAddr(remote_xna, unreg_kid, &resolved_vip) == 0U);
    CHECK(resolved_vip == remote_xna.ina);

    // Select MUST return SOCKET_ERROR + WSAENOTSOCK when any fd_set contains an invalid handle!
    SelectFdSet bad_read{};
    bad_read.sockets = {s3074, 0x123456U};
    CHECK(net.Select(&bad_read, nullptr, nullptr, 0) == socket_error);
    CHECK(net.GetLastError() == wsa_enotsock);

    REQUIRE(net.CloseSocket(s4000) == 0);
    SelectFdSet closed_write{};
    closed_write.sockets = {s4000};
    CHECK(net.Select(nullptr, &closed_write, nullptr, 0) == socket_error);
    CHECK(net.GetLastError() == wsa_enotsock);

    net.Shutdown();
  }
}
