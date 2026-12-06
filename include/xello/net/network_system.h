// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xello::net {

// ============================================================================
// Network Modes, Defaults & Xbox 360 Winsock / XNet Constants
// ============================================================================

enum class NetworkMode : std::uint8_t {
  kOffline = 0U,
  kSystemLink = 1U,
  kRest = 2U,
};

inline constexpr std::uint32_t invalid_socket = 0xFFFFFFFFU;
inline constexpr std::int32_t socket_error = -1;

// Standard IPv4 constants (canonical network/big-endian 32-bit value: A.B.C.D => 0xAABBCCDD).
inline constexpr std::uint32_t inaddr_any = 0x00000000U;
inline constexpr std::uint32_t inaddr_loopback = 0x7F000001U;
inline constexpr std::uint32_t inaddr_broadcast = 0xFFFFFFFFU;
inline constexpr std::uint32_t inaddr_none = 0xFFFFFFFFU;

// Xbox 360 System Link defaults & native macOS Bonjour mDNS service type.
inline constexpr std::uint16_t default_system_link_port = 3074U;
inline constexpr std::string_view bonjour_service_type = "_xello-syslink._udp";
inline constexpr std::uint32_t virtual_subnet_prefix = 0x0A240000U;  // 10.36.0.0/16
inline constexpr std::uint32_t virtual_subnet_mask = 0xFFFF0000U;
inline constexpr std::uint32_t virtual_subnet_broadcast = 0x0A24FFFFU;  // 10.36.255.255

// Winsock / Xbox 360 address family, socket types, protocols & options.
inline constexpr std::int32_t af_inet = 2;
inline constexpr std::int32_t sock_stream = 1;
inline constexpr std::int32_t sock_dgram = 2;
inline constexpr std::int32_t ipproto_ip = 0;
inline constexpr std::int32_t ipproto_tcp = 6;
inline constexpr std::int32_t ipproto_udp = 17;
inline constexpr std::int32_t ipproto_vdp = 254;  // Xbox 360 Voice/Data Protocol

inline constexpr std::int32_t sol_socket = 0xFFFF;
inline constexpr std::int32_t so_reuseaddr = 0x0004;
inline constexpr std::int32_t so_broadcast = 0x0020;
inline constexpr std::int32_t so_sndbuf = 0x1001;
inline constexpr std::int32_t so_rcvbuf = 0x1002;
inline constexpr std::int32_t so_sndtimeo = 0x1005;
inline constexpr std::int32_t so_rcvtimeo = 0x1006;
inline constexpr std::int32_t so_error = 0x1007;
inline constexpr std::int32_t so_type = 0x1008;
inline constexpr std::int32_t so_insecure = 0x5801;  // Xbox 360 unencrypted System Link socket
inline constexpr std::int32_t tcp_nodelay = 0x0001;

inline constexpr std::uint32_t fionbio = 0x8004667EU;
inline constexpr std::uint32_t fionread = 0x4004667FU;

inline constexpr std::int32_t sd_receive = 0;
inline constexpr std::int32_t sd_send = 1;
inline constexpr std::int32_t sd_both = 2;

inline constexpr std::int32_t msg_peek = 0x0002;

// Winsock WSAEventSelect network event bitmask constants.
inline constexpr std::uint32_t fd_read_event = 0x00000001U;
inline constexpr std::uint32_t fd_write_event = 0x00000002U;
inline constexpr std::uint32_t fd_accept_event = 0x00000008U;
inline constexpr std::uint32_t fd_connect_event = 0x00000010U;
inline constexpr std::uint32_t fd_close_event = 0x00000020U;

using SocketEventCallback = std::function<void(std::uint32_t sock, std::uint32_t network_events)>;

// Standard Winsock WSA* error codes.
inline constexpr std::int32_t wsa_io_incomplete = 996;
inline constexpr std::int32_t wsa_io_pending = 997;
inline constexpr std::int32_t wsa_eintr = 10004;
inline constexpr std::int32_t wsa_ebadf = 10009;
inline constexpr std::int32_t wsa_eacces = 10013;
inline constexpr std::int32_t wsa_efault = 10014;
inline constexpr std::int32_t wsa_einval = 10022;
inline constexpr std::int32_t wsa_emfile = 10024;
inline constexpr std::int32_t wsa_ewouldblock = 10035;
inline constexpr std::int32_t wsa_einprogress = 10036;
inline constexpr std::int32_t wsa_ealready = 10037;
inline constexpr std::int32_t wsa_enotsock = 10038;
inline constexpr std::int32_t wsa_edestaddrreq = 10039;
inline constexpr std::int32_t wsa_emsgsize = 10040;
inline constexpr std::int32_t wsa_eprototype = 10041;
inline constexpr std::int32_t wsa_enoprotoopt = 10042;
inline constexpr std::int32_t wsa_eprotonosupport = 10043;
inline constexpr std::int32_t wsa_eopnotsupp = 10045;
inline constexpr std::int32_t wsa_eafnosupport = 10047;
inline constexpr std::int32_t wsa_eaddrinuse = 10048;
inline constexpr std::int32_t wsa_eaddrnotavail = 10049;
inline constexpr std::int32_t wsa_enetdown = 10050;
inline constexpr std::int32_t wsa_enetunreach = 10051;
inline constexpr std::int32_t wsa_econnreset = 10054;
inline constexpr std::int32_t wsa_enobufs = 10055;
inline constexpr std::int32_t wsa_eisconn = 10056;
inline constexpr std::int32_t wsa_enotconn = 10057;
inline constexpr std::int32_t wsa_eshutdown = 10058;
inline constexpr std::int32_t wsa_etimedout = 10060;
inline constexpr std::int32_t wsa_econnrefused = 10061;
inline constexpr std::int32_t wsa_host_not_found = 11001;

// XNET_GET_XNADDR_* status flags.
inline constexpr std::uint32_t xnet_get_xnaddr_pending = 0x00000000U;
inline constexpr std::uint32_t xnet_get_xnaddr_none = 0x00000001U;
inline constexpr std::uint32_t xnet_get_xnaddr_ethernet = 0x00000002U;
inline constexpr std::uint32_t xnet_get_xnaddr_static = 0x00000004U;
inline constexpr std::uint32_t xnet_get_xnaddr_dhcp = 0x00000008U;
inline constexpr std::uint32_t xnet_get_xnaddr_online = 0x00000080U;

// XNET_ETHERNET_LINK_* status bits.
inline constexpr std::uint32_t xnet_ethernet_link_active = 0x00000001U;
inline constexpr std::uint32_t xnet_ethernet_link_100mbps = 0x00000002U;
inline constexpr std::uint32_t xnet_ethernet_link_10mbps = 0x00000004U;
inline constexpr std::uint32_t xnet_ethernet_link_full_duplex = 0x00000008U;

// XNET_CONNECT_STATUS_* constants.
inline constexpr std::uint32_t xnet_connect_status_idle = 0x00000000U;
inline constexpr std::uint32_t xnet_connect_status_pending = 0x00000001U;
inline constexpr std::uint32_t xnet_connect_status_connected = 0x00000002U;
inline constexpr std::uint32_t xnet_connect_status_lost = 0x00000003U;

// XNET_QOS_LISTEN_* flags.
inline constexpr std::uint32_t xnet_qos_listen_enable = 0x00000001U;
inline constexpr std::uint32_t xnet_qos_listen_disable = 0x00000002U;
inline constexpr std::uint32_t xnet_qos_listen_set_data = 0x00000004U;
inline constexpr std::uint32_t xnet_qos_listen_set_bits_per_sec = 0x00000008U;
inline constexpr std::uint32_t xnet_qos_listen_release = 0x00000010U;

// XNET_XNQOSINFO_* probe result flags.
inline constexpr std::uint32_t xnet_qos_flag_valid = 0x01U;
inline constexpr std::uint32_t xnet_qos_flag_available = 0x02U;
inline constexpr std::uint32_t xnet_qos_flag_data_valid = 0x04U;
inline constexpr std::uint32_t xnet_xnqosinfo_data_received = xnet_qos_flag_data_valid;

// ============================================================================
// Pure C++23 Network Data Structures (Zero Host OS / Framework Headers)
// ============================================================================

using XnKid = std::array<std::uint8_t, 8>;
using XnKey = std::array<std::uint8_t, 16>;

struct SocketAddress {
  std::uint16_t family = static_cast<std::uint16_t>(af_inet);
  std::uint16_t port = 0U;  // Host byte order (0..65535)
  std::uint32_t ipv4 = 0U;  // Canonical network-order numeric IPv4 (127.0.0.1 = 0x7F000001)
};

struct XnAddr {
  std::uint32_t ina = inaddr_loopback;
  std::uint32_t ina_online = 0U;
  std::uint16_t port_online = 0U;
  std::array<std::uint8_t, 6> ab_enet{};
  std::array<std::uint8_t, 20> ab_online{};
};

struct SelectFdSet {
  std::vector<std::uint32_t> sockets;
};

struct QosProbeResult {
  std::uint8_t flags = 0U;
  std::uint8_t reserved = 0U;
  std::uint16_t probes_xmit = 0U;
  std::uint16_t probes_recv = 0U;
  std::vector<std::uint8_t> data;
  std::uint16_t rtt_min_ms = 0U;
  std::uint16_t rtt_med_ms = 0U;
  std::uint32_t up_bits_per_sec = 0U;
  std::uint32_t down_bits_per_sec = 0U;
};

struct SystemLinkPeer {
  std::string service_name;
  std::string host_address;
  std::uint16_t port = default_system_link_port;
  std::uint16_t qos_port = 0U;
  std::uint32_t virtual_ipv4 = 0U;
  XnAddr xnaddr{};
  std::uint32_t title_id = 0U;
  std::uint64_t last_seen_ms = 0U;
  bool is_local_loopback = false;
};

struct NetworkCVarSettings {
  std::string mode = "offline";
  std::uint16_t system_link_port = default_system_link_port;
  bool bonjour_enabled = true;
  std::string rest_endpoint;
};

// ============================================================================
// Pure C++23 Network Subsystem Helpers & CVar Registration
// ============================================================================

void RegisterNetworkCVars();
[[nodiscard]] NetworkCVarSettings GetNetworkCVarSettings();
[[nodiscard]] NetworkMode ParseNetworkMode(std::string_view text) noexcept;
[[nodiscard]] std::string_view ToString(NetworkMode mode) noexcept;

// Parses strict dotted-quad IPv4 ("A.B.C.D") into canonical big-endian/network-order uint32
// (0xAABBCCDD), returning inaddr_none (0xFFFFFFFFU) on malformed input.
[[nodiscard]] std::uint32_t ParseIpv4Address(std::string_view text) noexcept;
[[nodiscard]] std::string FormatIpv4Address(std::uint32_t ipv4);

// ============================================================================
// Pure Abstract INetworkSystem Boundary (Zero macOS / Network.framework Headers)
// ============================================================================

class INetworkSystem {
 public:
  INetworkSystem() = default;
  virtual ~INetworkSystem() = default;
  INetworkSystem(const INetworkSystem&) = delete;
  INetworkSystem& operator=(const INetworkSystem&) = delete;
  INetworkSystem(INetworkSystem&&) = delete;
  INetworkSystem& operator=(INetworkSystem&&) = delete;

  // Lifecycle & configuration.
  virtual bool Initialize() = 0;
  virtual void Shutdown() = 0;
  [[nodiscard]] virtual bool IsInitialized() const noexcept = 0;
  [[nodiscard]] virtual NetworkMode mode() const noexcept = 0;
  [[nodiscard]] virtual std::string_view BackendName() const noexcept = 0;
  [[nodiscard]] std::string_view backend_name() const noexcept { return BackendName(); }

  // Guest Winsock / UDP-TCP socket table.
  virtual std::uint32_t Socket(std::int32_t af, std::int32_t type, std::int32_t protocol) = 0;
  virtual std::int32_t CloseSocket(std::uint32_t sock) = 0;
  virtual std::int32_t ShutdownSocket(std::uint32_t sock, std::int32_t how) = 0;
  virtual std::int32_t IoctlSocket(std::uint32_t sock, std::uint32_t cmd, std::uint32_t* arg) = 0;
  virtual std::int32_t SetSockOpt(std::uint32_t sock, std::int32_t level, std::int32_t optname,
                                  std::span<const std::uint8_t> optval) = 0;
  virtual std::int32_t GetSockOpt(std::uint32_t sock, std::int32_t level, std::int32_t optname,
                                  std::span<std::uint8_t> optval, std::uint32_t* inout_len) = 0;
  virtual std::int32_t GetSockName(std::uint32_t sock, SocketAddress* out_addr) = 0;
  virtual std::int32_t Bind(std::uint32_t sock, const SocketAddress& addr) = 0;
  virtual std::int32_t Connect(std::uint32_t sock, const SocketAddress& addr) = 0;
  virtual std::int32_t Listen(std::uint32_t sock, std::int32_t backlog) = 0;
  virtual std::uint32_t Accept(std::uint32_t sock, SocketAddress* out_addr) = 0;
  virtual std::int32_t Select(SelectFdSet* readfds, SelectFdSet* writefds, SelectFdSet* exceptfds,
                              std::int64_t timeout_us) = 0;
  // Optional WSAEventSelect-style readiness notification hook invoked outside internal locks.
  virtual std::int32_t RegisterSocketEventCallback(std::uint32_t sock, std::uint32_t network_events,
                                                   SocketEventCallback callback) {
    (void)sock;
    (void)network_events;
    (void)callback;
    return 0;
  }
  virtual std::int32_t Recv(std::uint32_t sock, std::span<std::uint8_t> buf,
                            std::int32_t flags) = 0;
  virtual std::int32_t RecvFrom(std::uint32_t sock, std::span<std::uint8_t> buf, std::int32_t flags,
                                SocketAddress* out_from) = 0;
  virtual std::int32_t Send(std::uint32_t sock, std::span<const std::uint8_t> data,
                            std::int32_t flags) = 0;
  virtual std::int32_t SendTo(std::uint32_t sock, std::span<const std::uint8_t> data,
                              std::int32_t flags, const SocketAddress& to) = 0;
  [[nodiscard]] virtual std::int32_t GetLastError() const noexcept = 0;
  virtual void SetLastError(std::int32_t error) noexcept = 0;

  // Xbox 360 XNet / System Link primitives.
  virtual std::uint32_t XNetStartup() = 0;
  virtual std::uint32_t XNetCleanup() = 0;
  virtual std::uint32_t GetTitleXnAddr(XnAddr* out_addr) const = 0;
  [[nodiscard]] virtual std::uint32_t GetEthernetLinkStatus() const noexcept = 0;
  virtual std::uint32_t CreateKey(XnKid* out_kid, XnKey* out_key) = 0;
  virtual std::uint32_t RegisterKey(const XnKid& kid, const XnKey& key) = 0;
  virtual std::uint32_t UnregisterKey(const XnKid& kid) = 0;
  virtual std::uint32_t XnAddrToInAddr(const XnAddr& xnaddr, const XnKid& kid,
                                       std::uint32_t* out_in_addr) = 0;
  virtual std::uint32_t InAddrToXnAddr(std::uint32_t in_addr, XnAddr* out_xnaddr,
                                       XnKid* out_kid) const = 0;
  virtual std::uint32_t UnregisterInAddr(std::uint32_t in_addr) = 0;
  [[nodiscard]] virtual std::uint32_t GetConnectStatus(std::uint32_t in_addr) const noexcept = 0;
  virtual std::uint32_t QosListen(const XnKid& kid, std::span<const std::uint8_t> data,
                                  std::uint32_t bits_per_sec, std::uint32_t flags) = 0;
  virtual std::uint32_t QosLookup(std::span<const XnAddr> targets, std::span<const XnKid> kids,
                                  std::span<const XnKey> keys, std::uint32_t flags,
                                  std::vector<QosProbeResult>* out_results) = 0;
  [[nodiscard]] virtual std::vector<SystemLinkPeer> DiscoverSystemLinkPeers() const = 0;
  virtual bool PublishSystemLinkService(std::string_view service_name, std::uint32_t title_id,
                                        std::uint16_t port) = 0;

  // Optional user-configured REST matchmaking interface (disabled unless explicitly configured).
  virtual void SetRestEndpoint(std::string_view endpoint_url) = 0;
  [[nodiscard]] virtual std::string RestEndpoint() const = 0;
  [[nodiscard]] virtual bool IsRestConfigured() const noexcept = 0;
};

// ============================================================================
// Deterministic Offline NullNetworkSystem (127.0.0.1, link=0, WSAENETDOWN)
// ============================================================================

class NullNetworkSystem final : public INetworkSystem {
 public:
  NullNetworkSystem() noexcept = default;
  ~NullNetworkSystem() override = default;

  bool Initialize() override;
  void Shutdown() override;
  [[nodiscard]] bool IsInitialized() const noexcept override {
    return initialized_.load(std::memory_order_acquire);
  }
  [[nodiscard]] NetworkMode mode() const noexcept override { return NetworkMode::kOffline; }
  [[nodiscard]] std::string_view BackendName() const noexcept override { return "null"; }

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
  std::int32_t Recv(std::uint32_t sock, std::span<std::uint8_t> buf, std::int32_t flags) override;
  std::int32_t RecvFrom(std::uint32_t sock, std::span<std::uint8_t> buf, std::int32_t flags,
                        SocketAddress* out_from) override;
  std::int32_t Send(std::uint32_t sock, std::span<const std::uint8_t> data,
                    std::int32_t flags) override;
  std::int32_t SendTo(std::uint32_t sock, std::span<const std::uint8_t> data, std::int32_t flags,
                      const SocketAddress& to) override;
  [[nodiscard]] std::int32_t GetLastError() const noexcept override;
  void SetLastError(std::int32_t error) noexcept override;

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

  void SetRestEndpoint(std::string_view endpoint_url) override;
  [[nodiscard]] std::string RestEndpoint() const override;
  [[nodiscard]] bool IsRestConfigured() const noexcept override;

 private:
  std::atomic<bool> initialized_{false};
  mutable std::atomic<std::int32_t> last_error_{0};
  std::atomic<std::uint32_t> xnet_ref_count_{0U};
};

[[nodiscard]] std::string_view ModuleName() noexcept;

}  // namespace xello::net
