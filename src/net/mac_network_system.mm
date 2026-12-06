// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/net/mac_network_system.h"

#include "xello/base/logging.h"

#import <Foundation/Foundation.h>
#import <Network/Network.h>

#include <arpa/inet.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xello::net {

namespace {

constexpr std::size_t max_datagram_queue = 512U;
constexpr std::size_t max_stream_buffer_bytes = 256U * 1024U;
constexpr std::size_t max_pending_accepts = 64U;
constexpr std::uint16_t ephemeral_port_base = 49152U;
constexpr std::uint16_t ephemeral_port_span = 16000U;
constexpr std::int64_t max_unbounded_wait_ms = 5000;

[[nodiscard]] std::uint64_t NowMonotonicMs() noexcept {
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
}

[[nodiscard]] bool IsZeroMac(const std::array<std::uint8_t, 6>& mac) noexcept {
  return std::ranges::all_of(mac, [](std::uint8_t b) noexcept { return b == 0U; });
}

[[nodiscard]] std::array<std::uint8_t, 6> GenerateSystemLinkMac() noexcept {
  // Preserve Microsoft Xbox OUI (00:50:F2) with full 24-bit CSPRNG NIC entropy.
  std::array<std::uint8_t, 6> mac = {0x00U, 0x50U, 0xF2U, 0x00U, 0x00U, 0x00U};
  std::array<std::uint8_t, 3> tail{};
  ::arc4random_buf(tail.data(), tail.size());
  mac[3] = tail[0];
  mac[4] = (tail[1] == 0U || tail[1] == 0xFFU) ? 0x4DU : tail[1];
  mac[5] = (tail[2] == 0U || tail[2] == 0xFFU) ? 0x02U : tail[2];
  return mac;
}

[[nodiscard]] std::uint32_t DeriveVirtualIpv4(const std::array<std::uint8_t, 6>& mac) noexcept {
  const std::uint8_t hi = (mac[4] == 0xFFU) ? 0xFEU : mac[4];
  std::uint8_t lo = mac[5];
  if (lo == 0U || lo == 0xFFU) {
    lo = 1U;
  }
  return virtual_subnet_prefix | (static_cast<std::uint32_t>(hi) << 8U) |
         static_cast<std::uint32_t>(lo);
}

[[nodiscard]] std::string FormatMacHex(const std::array<std::uint8_t, 6>& mac) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%02X%02X%02X%02X%02X%02X", mac[0], mac[1], mac[2], mac[3],
                mac[4], mac[5]);
  return {buf};
}

[[nodiscard]] bool ParseMacHex(std::string_view hex, std::array<std::uint8_t, 6>* out) noexcept {
  if (out == nullptr || hex.size() != 12U) {
    return false;
  }
  const auto nibble = [](char ch) noexcept -> int {
    if (ch >= '0' && ch <= '9') {
      return ch - '0';
    }
    if (ch >= 'a' && ch <= 'f') {
      return 10 + (ch - 'a');
    }
    if (ch >= 'A' && ch <= 'F') {
      return 10 + (ch - 'A');
    }
    return -1;
  };
  for (std::size_t i = 0U; i < 6U; ++i) {
    const int hi = nibble(hex[i * 2U]);
    const int lo = nibble(hex[(i * 2U) + 1U]);
    if (hi < 0 || lo < 0) {
      return false;
    }
    (*out)[i] =
        static_cast<std::uint8_t>((static_cast<unsigned>(hi) << 4U) | static_cast<unsigned>(lo));
  }
  return true;
}

[[nodiscard]] bool IsValidRestUrl(std::string_view url) noexcept {
  return url.starts_with("https://") || url.starts_with("http://");
}

[[nodiscard]] std::uint64_t XnKidToU64(const XnKid& kid) noexcept {
  std::uint64_t val = 0ULL;
  for (const std::uint8_t b : kid) {
    val = (val << 8U) | static_cast<std::uint64_t>(b);
  }
  return val;
}

[[nodiscard]] bool IsBroadcastIpv4(std::uint32_t ipv4) noexcept {
  return ipv4 == inaddr_broadcast || ipv4 == virtual_subnet_broadcast;
}

[[nodiscard]] bool IsVirtualSubnetIpv4(std::uint32_t ipv4) noexcept {
  return (ipv4 & virtual_subnet_mask) == virtual_subnet_prefix;
}

constexpr std::array<std::uint8_t, 8> qos_probe_magic = {'X', 'L', 'Q', 'O', 'S', '0', '1', 0U};
constexpr std::uint8_t qos_probe_op_request = 0x01U;
constexpr std::uint8_t qos_probe_op_response = 0x02U;
constexpr std::size_t qos_probe_request_bytes = 24U;
constexpr std::size_t qos_probe_min_padded_request_bytes = 512U;
constexpr std::size_t qos_probe_response_header_bytes = 28U;
constexpr std::size_t qos_probe_max_payload_bytes = 1400U;
constexpr std::size_t qos_probe_padded_request_bytes =
    qos_probe_response_header_bytes + qos_probe_max_payload_bytes;
constexpr std::size_t max_guest_sockets = 256U;
constexpr std::size_t max_bonjour_peers = 64U;
constexpr std::uint64_t qos_rate_window_ms = 1000U;
constexpr std::uint32_t max_qos_probes_per_ip_per_window = 16U;
constexpr std::uint32_t max_qos_probes_global_per_window = 64U;
constexpr std::size_t max_qos_rate_buckets = 64U;

char g_io_queue_specific_key = 0;

struct HostLanInfo {
  std::uint32_t ipv4 = inaddr_loopback;
  std::uint32_t subnet_broadcast_ipv4 = 0U;
};

[[nodiscard]] bool IsExcludedLanIfPrefix(std::string_view if_name) noexcept {
  if (if_name.empty()) {
    return true;
  }
  constexpr std::array<std::string_view, 13> excluded_prefixes = {
      "utun",   "ipsec", "ppp", "awdl", "llw",  "vmnet", "vmenet",
      "bridge", "lo",    "gif", "stf",  "anpi", "ap"};
  return std::ranges::any_of(excluded_prefixes, [if_name](std::string_view prefix) {
    return if_name.starts_with(prefix);
  });
}

// Resolves a real host LAN IPv4 address + directed subnet broadcast (`ifa_dstaddr`) via
// getifaddrs() for physical System Link UDP/TCP transport (preferring active non-loopback en*
// interfaces, skipping point-to-point/tunnel/AWDL/bridge interfaces and 127.x.x.x / 10.36.x.x,
// and falling back to 127.0.0.1 for same-host testing or offline/sandboxed environments).
[[nodiscard]] HostLanInfo ResolveLocalHostLanInfo() noexcept {
  struct ifaddrs* if_list = nullptr;
  if (::getifaddrs(&if_list) != 0 || if_list == nullptr) {
    return {};
  }

  HostLanInfo preferred_en{.ipv4 = 0U, .subnet_broadcast_ipv4 = 0U};
  HostLanInfo fallback_lan{.ipv4 = 0U, .subnet_broadcast_ipv4 = 0U};
  HostLanInfo fallback_link_local{.ipv4 = 0U, .subnet_broadcast_ipv4 = 0U};

  for (const struct ifaddrs* ifa = if_list; ifa != nullptr; ifa = ifa->ifa_next) {
    if (ifa->ifa_addr == nullptr || ifa->ifa_addr->sa_family != AF_INET ||
        ifa->ifa_name == nullptr) {
      continue;
    }
    const std::string_view if_name(ifa->ifa_name);
    const unsigned int flags = ifa->ifa_flags;
    const auto* sin = reinterpret_cast<const struct sockaddr_in*>(ifa->ifa_addr);
    const std::uint32_t ip = ntohl(sin->sin_addr.s_addr);
    if (!ShouldAcceptLanInterfaceForSystemLink(if_name, flags, ip)) {
      continue;
    }

    std::uint32_t bcast = 0U;
    if ((flags & static_cast<unsigned int>(IFF_BROADCAST)) != 0U && ifa->ifa_dstaddr != nullptr &&
        ifa->ifa_dstaddr->sa_family == AF_INET) {
      const auto* dst_sin = reinterpret_cast<const struct sockaddr_in*>(ifa->ifa_dstaddr);
      bcast = ntohl(dst_sin->sin_addr.s_addr);
    } else if (ifa->ifa_netmask != nullptr && ifa->ifa_netmask->sa_family == AF_INET) {
      const auto* mask_sin = reinterpret_cast<const struct sockaddr_in*>(ifa->ifa_netmask);
      const std::uint32_t mask = ntohl(mask_sin->sin_addr.s_addr);
      if (mask != 0U && mask != 0xFFFFFFFFU) {
        bcast = ip | (~mask);
      }
    }
    if (bcast == ip || ((bcast >> 24U) == 127U)) {
      bcast = 0U;
    }

    const bool is_link_local = ((ip & 0xFFFF0000U) == 0xA9FE0000U);  // 169.254.0.0/16
    if (is_link_local) {
      if (fallback_link_local.ipv4 == 0U) {
        fallback_link_local = HostLanInfo{.ipv4 = ip, .subnet_broadcast_ipv4 = bcast};
      }
      continue;
    }
    if (if_name.starts_with("en")) {
      if (preferred_en.ipv4 == 0U) {
        preferred_en = HostLanInfo{.ipv4 = ip, .subnet_broadcast_ipv4 = bcast};
      }
    } else if (fallback_lan.ipv4 == 0U) {
      fallback_lan = HostLanInfo{.ipv4 = ip, .subnet_broadcast_ipv4 = bcast};
    }
  }

  ::freeifaddrs(if_list);

  if (preferred_en.ipv4 != 0U) {
    return preferred_en;
  }
  if (fallback_lan.ipv4 != 0U) {
    return fallback_lan;
  }
  if (fallback_link_local.ipv4 != 0U) {
    return fallback_link_local;
  }
  return {};
}

[[nodiscard]] std::int32_t PosixErrnoToWsa(int err) noexcept {
  switch (err) {
    case 0:
      return 0;
    case EINTR:
      return wsa_eintr;
    case EBADF:
      return wsa_ebadf;
    case EPERM:
    case EACCES:
      return wsa_eacces;
    case EFAULT:
      return wsa_efault;
    case EINVAL:
      return wsa_einval;
    case EMFILE:
      return wsa_emfile;
    case EAGAIN:
      return wsa_ewouldblock;
    case EINPROGRESS:
      return wsa_einprogress;
    case EALREADY:
      return wsa_ealready;
    case ENOTSOCK:
      return wsa_enotsock;
    case EDESTADDRREQ:
      return wsa_edestaddrreq;
    case EMSGSIZE:
      return wsa_emsgsize;
    case EPROTOTYPE:
      return wsa_eprototype;
    case ENOPROTOOPT:
      return wsa_enoprotoopt;
    case EPROTONOSUPPORT:
      return wsa_eprotonosupport;
    case EOPNOTSUPP:
      return wsa_eopnotsupp;
    case EAFNOSUPPORT:
      return wsa_eafnosupport;
    case EADDRINUSE:
      return wsa_eaddrinuse;
    case EADDRNOTAVAIL:
      return wsa_eaddrnotavail;
    case ENETDOWN:
      return wsa_enetdown;
    case ENETUNREACH:
      return wsa_enetunreach;
    case ECONNRESET:
      return wsa_econnreset;
    case ENOBUFS:
      return wsa_enobufs;
    case EISCONN:
      return wsa_eisconn;
    case ENOTCONN:
      return wsa_enotconn;
    case ESHUTDOWN:
      return wsa_eshutdown;
    case ETIMEDOUT:
      return wsa_etimedout;
    case ECONNREFUSED:
      return wsa_econnrefused;
    default:
      return wsa_einval;
  }
}

[[nodiscard]] struct sockaddr_in ToHostSockAddr(const SocketAddress& addr) noexcept {
  struct sockaddr_in sin{};
  sin.sin_len = sizeof(sin);
  sin.sin_family = AF_INET;
  sin.sin_port = htons(addr.port);
  sin.sin_addr.s_addr = htonl(addr.ipv4);
  return sin;
}

[[nodiscard]] SocketAddress FromHostSockAddr(const struct sockaddr_in& sin) noexcept {
  SocketAddress addr{};
  addr.family = static_cast<std::uint16_t>(af_inet);
  addr.port = ntohs(sin.sin_port);
  addr.ipv4 = ntohl(sin.sin_addr.s_addr);
  return addr;
}

[[nodiscard]] std::string ReadTxtValue(nw_txt_record_t txt, const char* key) {
  if (txt == nil || key == nullptr) {
    return {};
  }
  __block std::string result;
  (void)nw_txt_record_access_key(
      txt, key,
      ^bool(const char* /*k*/, const nw_txt_record_find_key_t found, const uint8_t* value,
            const size_t value_len) {
        if (found == nw_txt_record_find_key_non_empty_value && value != nullptr && value_len > 0U) {
          result.assign(reinterpret_cast<const char*>(value), value_len);
          return true;
        }
        return false;
      });
  return result;
}

struct Datagram {
  SocketAddress from{};
  std::vector<std::uint8_t> payload;
};

struct QosEntry {
  bool enabled = false;
  std::vector<std::uint8_t> data;
  std::uint32_t bits_per_sec = 0U;
};

struct InAddrMapping {
  XnAddr xnaddr{};
  XnKid kid{};
};

}  // namespace

// ============================================================================
// SystemLinkLoopbackBus::Impl
// ============================================================================

struct SystemLinkLoopbackBus::Impl {
  mutable std::mutex mutex;
  std::vector<std::weak_ptr<MacNetworkSystem::Impl>> peers;

  void RegisterPeer(const std::shared_ptr<MacNetworkSystem::Impl>& peer) {
    std::scoped_lock lock(mutex);
    std::erase_if(peers, [&](const std::weak_ptr<MacNetworkSystem::Impl>& wp) {
      const auto sp = wp.lock();
      return sp == nullptr || sp.get() == peer.get();
    });
    peers.push_back(peer);
  }

  void UnregisterPeer(const MacNetworkSystem::Impl* peer) {
    std::scoped_lock lock(mutex);
    std::erase_if(peers, [&](const std::weak_ptr<MacNetworkSystem::Impl>& wp) {
      const auto sp = wp.lock();
      return sp == nullptr || sp.get() == peer;
    });
  }

  [[nodiscard]] std::vector<std::shared_ptr<MacNetworkSystem::Impl>> SnapshotPeers() const {
    std::vector<std::shared_ptr<MacNetworkSystem::Impl>> out;
    std::scoped_lock lock(mutex);
    out.reserve(peers.size());
    for (const auto& wp : peers) {
      if (auto sp = wp.lock(); sp != nullptr) {
        out.push_back(std::move(sp));
      }
    }
    return out;
  }
};

SystemLinkLoopbackBus::SystemLinkLoopbackBus() : impl_(std::make_unique<Impl>()) {}
SystemLinkLoopbackBus::~SystemLinkLoopbackBus() = default;

std::shared_ptr<SystemLinkLoopbackBus> SystemLinkLoopbackBus::Create() {
  return std::make_shared<SystemLinkLoopbackBus>();
}

std::size_t SystemLinkLoopbackBus::PeerCount() const noexcept {
  std::size_t live = 0U;
  std::scoped_lock lock(impl_->mutex);
  for (const auto& wp : impl_->peers) {
    if (!wp.expired()) {
      ++live;
    }
  }
  return live;
}

// ============================================================================
// MacNetworkSystem::Impl
// ============================================================================

struct MacNetworkSystem::Impl : public std::enable_shared_from_this<MacNetworkSystem::Impl> {
  struct PendingAccept {
    SocketAddress from{};
    std::weak_ptr<Impl> client_impl;
    std::uint32_t client_sock = invalid_socket;
    int accepted_host_fd = -1;
  };

  struct PendingEventNotification {
    SocketEventCallback callback;
    std::uint32_t sock = invalid_socket;
    std::uint32_t events = 0U;
  };

  struct SocketPumpCleanup {
    int host_fd = -1;
    dispatch_source_t read_source = nil;
    dispatch_semaphore_t read_cancel_sem = nil;
    bool read_source_suspended = false;
    dispatch_source_t write_source = nil;
    dispatch_semaphore_t write_cancel_sem = nil;
  };

  struct GuestSocket {
    std::uint32_t handle = invalid_socket;
    int host_fd = -1;
    dispatch_source_t read_source = nil;
    dispatch_semaphore_t read_cancel_sem = nil;
    bool read_source_suspended = false;
    dispatch_source_t write_source = nil;
    dispatch_semaphore_t write_cancel_sem = nil;
    std::uint32_t in_flight_io = 0U;
    bool closing = false;
    std::int32_t type = sock_dgram;
    std::int32_t protocol = ipproto_udp;
    bool bound = false;
    bool connected = false;
    bool connecting = false;
    bool listening = false;
    bool non_blocking = false;
    bool reuse_addr = false;
    bool broadcast = false;
    bool insecure = false;
    bool tcp_nodelay_flag = false;
    bool shut_rd = false;
    bool shut_wr = false;
    bool peer_closed = false;
    std::int32_t backlog = 0;
    std::int32_t send_buf_size = 65536;
    std::int32_t recv_buf_size = 65536;
    std::int32_t send_timeout_ms = 0;
    std::int32_t recv_timeout_ms = 0;
    std::int32_t pending_error = 0;
    SocketAddress local_addr{};
    SocketAddress peer_addr{};
    std::deque<Datagram> rx_datagrams;
    std::deque<std::uint8_t> rx_stream;
    std::deque<PendingAccept> pending_accepts;
    std::weak_ptr<Impl> loopback_peer_impl;
    std::uint32_t loopback_peer_sock = invalid_socket;
    std::uint32_t event_mask = 0U;
    SocketEventCallback event_callback;
  };

  MacNetworkConfig config{};
  std::atomic<bool> initialized{false};
  std::atomic<NetworkMode> active_mode{NetworkMode::kOffline};
  std::atomic<std::uint16_t> syslink_port{default_system_link_port};
  std::atomic<std::uint16_t> active_discovery_port{0U};
  std::atomic<bool> bonjour_enabled{true};
  std::atomic<bool> bonjour_active{false};
  std::atomic<std::int32_t> last_error{0};
  std::atomic<std::uint32_t> xnet_ref_count{0U};

  mutable std::mutex state_mutex;
  std::condition_variable select_cv;
  std::condition_variable io_drain_cv;

  XnAddr local_xnaddr{};
  std::uint32_t local_virtual_ipv4 = 0U;
  std::atomic<std::uint32_t> local_host_ipv4{inaddr_loopback};
  std::atomic<std::uint32_t> local_subnet_broadcast_ipv4{0U};
  std::string local_service_name;
  std::uint32_t published_title_id = 0U;
  std::uint16_t published_port = default_system_link_port;
  bool published_port_pinned = false;
  bool service_published = false;
  std::string rest_endpoint;
  std::atomic<bool> rest_configured{false};

  std::shared_ptr<SystemLinkLoopbackBus> peer_bus;
  std::unordered_map<std::uint32_t, GuestSocket> sockets;
  std::uint32_t next_socket_handle = 1U;
  std::uint16_t next_ephemeral_offset = 0U;
  std::vector<std::uint8_t> recv_scratch;

  int discovery_fd = -1;
  dispatch_source_t discovery_read_source = nil;
  dispatch_semaphore_t discovery_cancel_sem = nil;

  std::unordered_map<std::uint64_t, XnKey> registered_keys;
  std::unordered_map<std::uint32_t, InAddrMapping> inaddr_table;
  std::uint16_t next_virtual_host_id = 0x0101U;
  struct QosRateBucket {
    std::uint64_t window_start_ms = 0U;
    std::uint32_t count = 0U;
  };
  std::unordered_map<std::uint64_t, QosEntry> qos_listeners;
  std::unordered_map<std::uint32_t, QosRateBucket> qos_rate_buckets;
  QosRateBucket qos_global_rate_bucket{};
  std::unordered_map<std::string, SystemLinkPeer> bonjour_peers;

  // Native macOS GCD socket read-pump queue & Network.framework Bonjour objects (ARC-managed).
  dispatch_queue_t io_queue = nil;
  dispatch_queue_t nw_queue = nil;
  nw_browser_t nw_browser = nil;
  nw_listener_t nw_listener = nil;
  dispatch_semaphore_t browser_cancel_sem = nil;
  dispatch_semaphore_t listener_cancel_sem = nil;

  explicit Impl(MacNetworkConfig cfg) : config(std::move(cfg)) {
    active_mode.store(config.mode, std::memory_order_release);
    syslink_port.store(config.system_link_port, std::memory_order_release);
    bonjour_enabled.store(config.bonjour_enabled, std::memory_order_release);
  }

  void SetError(std::int32_t err) noexcept { last_error.store(err, std::memory_order_release); }

  static bool IsOnIoQueue() noexcept {
    return dispatch_get_specific(&g_io_queue_specific_key) == &g_io_queue_specific_key;
  }

  void EnsureIoQueueLocked() {
    if (io_queue == nil) {
      dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_autorelease_frequency(
          DISPATCH_QUEUE_SERIAL, DISPATCH_AUTORELEASE_FREQUENCY_WORK_ITEM);
      io_queue = dispatch_queue_create("com.xello.emulator.net.io", attr);
      if (io_queue != nil) {
        dispatch_queue_set_specific(io_queue, &g_io_queue_specific_key, &g_io_queue_specific_key,
                                    nullptr);
      }
    }
  }

  [[nodiscard]] int BeginHostIoLocked(GuestSocket& gs) noexcept {
    if (gs.closing || gs.host_fd < 0) {
      return -1;
    }
    ++gs.in_flight_io;
    return gs.host_fd;
  }

  void EndHostIo(std::uint32_t handle) noexcept {
    bool notify_drain = false;
    {
      std::scoped_lock lock(state_mutex);
      if (const auto it = sockets.find(handle);
          it != sockets.end() && it->second.in_flight_io > 0U) {
        --it->second.in_flight_io;
        notify_drain = (it->second.in_flight_io == 0U && it->second.closing);
      }
    }
    if (notify_drain) {
      io_drain_cv.notify_all();
    }
  }

  [[nodiscard]] std::uint16_t AllocateEphemeralPortLocked() noexcept {
    for (std::uint16_t attempt = 0U; attempt < ephemeral_port_span; ++attempt) {
      const auto candidate = static_cast<std::uint16_t>(
          ephemeral_port_base + ((next_ephemeral_offset + attempt) % ephemeral_port_span));
      bool in_use = false;
      for (const auto& [h, s] : sockets) {
        (void)h;
        if (s.bound && s.local_addr.port == candidate) {
          in_use = true;
          break;
        }
      }
      if (!in_use) {
        next_ephemeral_offset = static_cast<std::uint16_t>((next_ephemeral_offset + attempt + 1U) %
                                                           ephemeral_port_span);
        return candidate;
      }
    }
    return static_cast<std::uint16_t>(ephemeral_port_base +
                                      (next_ephemeral_offset++ % ephemeral_port_span));
  }

  static void DispatchEventNotifications(const std::vector<PendingEventNotification>& notes) {
    for (const auto& note : notes) {
      if (note.callback && note.events != 0U) {
        note.callback(note.sock, note.events);
      }
    }
  }

  static void CancelAndCloseSocketPump(SocketPumpCleanup& cleanup) noexcept {
    const bool on_io_queue = IsOnIoQueue();

    if (cleanup.write_source != nil) {
      dispatch_source_cancel(cleanup.write_source);
      if (!on_io_queue) {
        if (cleanup.write_cancel_sem != nil) {
          (void)dispatch_semaphore_wait(cleanup.write_cancel_sem, DISPATCH_TIME_FOREVER);
        }
        dispatch_source_set_event_handler(cleanup.write_source, nil);
        dispatch_source_set_cancel_handler(cleanup.write_source, nil);
      }
      cleanup.write_source = nil;
      cleanup.write_cancel_sem = nil;
    }

    if (cleanup.read_source != nil) {
      if (cleanup.read_source_suspended) {
        dispatch_resume(cleanup.read_source);
        cleanup.read_source_suspended = false;
      }
      dispatch_source_cancel(cleanup.read_source);
      if (!on_io_queue) {
        if (cleanup.read_cancel_sem != nil) {
          (void)dispatch_semaphore_wait(cleanup.read_cancel_sem, DISPATCH_TIME_FOREVER);
        }
        dispatch_source_set_event_handler(cleanup.read_source, nil);
        dispatch_source_set_cancel_handler(cleanup.read_source, nil);
      }
      cleanup.read_source = nil;
      cleanup.read_cancel_sem = nil;
      cleanup.host_fd = -1;
      return;
    }
    if (cleanup.host_fd >= 0) {
      (void)::close(cleanup.host_fd);
      cleanup.host_fd = -1;
    }
  }

  [[nodiscard]] SocketAddress MapHostSenderLocked(
      const struct sockaddr_in& from_sin) const noexcept {
    SocketAddress addr = FromHostSockAddr(from_sin);
    const std::uint32_t from_host_ip = addr.ipv4;

    // Pass 1: Explicit guest-registered XNet InAddr table takes priority over Bonjour peers so
    // incoming packets map back to the exact IN_ADDR returned by XNetXnAddrToInAddr.
    for (const auto& [vip, mapping] : inaddr_table) {
      if (mapping.xnaddr.ina == from_host_ip) {
        addr.ipv4 = vip;
        return addr;
      }
    }
    for (const auto& [name, peer] : bonjour_peers) {
      (void)name;
      if (peer.host_address.empty() || IsZeroMac(peer.xnaddr.ab_enet)) {
        continue;
      }
      if (ParseIpv4Address(peer.host_address) == from_host_ip && peer.port == addr.port) {
        for (const auto& [vip, mapping] : inaddr_table) {
          if (mapping.xnaddr.ab_enet == peer.xnaddr.ab_enet) {
            addr.ipv4 = vip;
            return addr;
          }
        }
      }
    }
    for (const auto& [name, peer] : bonjour_peers) {
      (void)name;
      if (peer.host_address.empty() || IsZeroMac(peer.xnaddr.ab_enet)) {
        continue;
      }
      if (ParseIpv4Address(peer.host_address) == from_host_ip) {
        for (const auto& [vip, mapping] : inaddr_table) {
          if (mapping.xnaddr.ab_enet == peer.xnaddr.ab_enet) {
            addr.ipv4 = vip;
            return addr;
          }
        }
      }
    }

    // Pass 2: Exact match on (host LAN IP, port) — disambiguates same-host multi-instance peers.
    for (const auto& [name, peer] : bonjour_peers) {
      (void)name;
      if (peer.virtual_ipv4 == 0U || peer.host_address.empty()) {
        continue;
      }
      if (ParseIpv4Address(peer.host_address) == from_host_ip && peer.port == addr.port) {
        addr.ipv4 = peer.virtual_ipv4;
        return addr;
      }
    }

    // Pass 3: Match on host LAN IP alone (real multi-Mac LAN where sender may use ephemeral port).
    for (const auto& [name, peer] : bonjour_peers) {
      (void)name;
      if (peer.virtual_ipv4 == 0U || peer.host_address.empty()) {
        continue;
      }
      if (ParseIpv4Address(peer.host_address) == from_host_ip) {
        addr.ipv4 = peer.virtual_ipv4;
        return addr;
      }
    }
    return addr;
  }

  [[nodiscard]] bool ResolvePeerHostEndpointLocked(const SocketAddress& target,
                                                   SocketAddress* out_host_addr) const noexcept {
    if (out_host_addr == nullptr) {
      return false;
    }
    if (!IsVirtualSubnetIpv4(target.ipv4)) {
      *out_host_addr = target;
      return target.ipv4 != inaddr_none;
    }

    std::array<std::uint8_t, 6> target_mac{};
    bool has_target_mac = false;
    if (const auto map_it = inaddr_table.find(target.ipv4); map_it != inaddr_table.end()) {
      const std::uint32_t mapped_ip = map_it->second.xnaddr.ina;
      if (mapped_ip != inaddr_any && mapped_ip != inaddr_none && !IsVirtualSubnetIpv4(mapped_ip)) {
        *out_host_addr = SocketAddress{
            .family = static_cast<std::uint16_t>(af_inet),
            .port = target.port,
            .ipv4 = mapped_ip,
        };
        return true;
      }
      if (!IsZeroMac(map_it->second.xnaddr.ab_enet)) {
        target_mac = map_it->second.xnaddr.ab_enet;
        has_target_mac = true;
      }
    }

    for (const auto& [name, peer] : bonjour_peers) {
      (void)name;
      if (peer.virtual_ipv4 == target.ipv4 ||
          (has_target_mac && peer.xnaddr.ab_enet == target_mac)) {
        const std::uint32_t host_ip = ParseIpv4Address(peer.host_address);
        if (host_ip != inaddr_any && host_ip != inaddr_none && !IsVirtualSubnetIpv4(host_ip)) {
          *out_host_addr = SocketAddress{
              .family = static_cast<std::uint16_t>(af_inet),
              .port = target.port,
              .ipv4 = host_ip,
          };
          return true;
        }
      }
    }
    return false;
  }

  struct DeferredPumpDrainer {
    std::vector<SocketPumpCleanup> pumps;
    ~DeferredPumpDrainer() noexcept {
      for (auto& pump : pumps) {
        CancelAndCloseSocketPump(pump);
      }
    }
  };

  [[nodiscard]] bool TryHandleQosProbeDatagramLocked(int reply_fd,
                                                     const struct sockaddr_in& from_sin,
                                                     std::span<const std::uint8_t> pkt) {
    if (pkt.size() < qos_probe_request_bytes ||
        !std::equal(qos_probe_magic.begin(), qos_probe_magic.end(), pkt.begin())) {
      return false;
    }
    if (pkt[8] != qos_probe_op_request || reply_fd < 0) {
      return true;
    }

    // Anti-amplification guard: drop unpadded short probes and enforce per-sender & global rate
    // limits before responding.
    if (pkt.size() < qos_probe_min_padded_request_bytes) {
      return true;
    }
    const std::uint64_t now_ms = NowMonotonicMs();
    if (now_ms >= qos_global_rate_bucket.window_start_ms + qos_rate_window_ms) {
      qos_global_rate_bucket.window_start_ms = now_ms;
      qos_global_rate_bucket.count = 0U;
    }
    if (qos_global_rate_bucket.count >= max_qos_probes_global_per_window) {
      return true;
    }
    const std::uint32_t sender_ip = ntohl(from_sin.sin_addr.s_addr);
    auto rate_it = qos_rate_buckets.find(sender_ip);
    if (rate_it == qos_rate_buckets.end()) {
      if (qos_rate_buckets.size() >= max_qos_rate_buckets) {
        auto oldest = qos_rate_buckets.begin();
        for (auto it = qos_rate_buckets.begin(); it != qos_rate_buckets.end(); ++it) {
          if (it->second.window_start_ms < oldest->second.window_start_ms) {
            oldest = it;
          }
        }
        qos_rate_buckets.erase(oldest);
      }
      rate_it =
          qos_rate_buckets.emplace(sender_ip, QosRateBucket{.window_start_ms = now_ms, .count = 0U})
              .first;
    }
    if (now_ms >= rate_it->second.window_start_ms + qos_rate_window_ms) {
      rate_it->second.window_start_ms = now_ms;
      rate_it->second.count = 0U;
    }
    if (rate_it->second.count >= max_qos_probes_per_ip_per_window) {
      return true;
    }
    ++rate_it->second.count;
    ++qos_global_rate_bucket.count;

    XnKid kid{};
    std::memcpy(kid.data(), pkt.data() + 16U, kid.size());
    const auto qit = qos_listeners.find(XnKidToU64(kid));
    const bool enabled = (qit != qos_listeners.end() && qit->second.enabled);
    // Guarantee zero amplification: response bytes never exceed incoming request bytes.
    const std::size_t max_non_amp_payload = (pkt.size() > qos_probe_response_header_bytes)
                                                ? (pkt.size() - qos_probe_response_header_bytes)
                                                : 0U;
    const std::size_t cb_data =
        enabled ? std::min<std::size_t>(
                      {qit->second.data.size(), qos_probe_max_payload_bytes, max_non_amp_payload})
                : 0U;
    const auto flags =
        static_cast<std::uint8_t>(xnet_qos_flag_valid | (enabled ? xnet_qos_flag_available : 0U) |
                                  ((enabled && cb_data > 0U) ? xnet_qos_flag_data_valid : 0U));
    const std::uint32_t bps =
        enabled ? ((qit->second.bits_per_sec != 0U) ? qit->second.bits_per_sec : 10000000U) : 0U;

    std::vector<std::uint8_t> resp(qos_probe_response_header_bytes + cb_data, 0U);
    std::memcpy(resp.data(), qos_probe_magic.data(), qos_probe_magic.size());
    resp[8] = qos_probe_op_response;
    resp[9] = flags;
    resp[10] = static_cast<std::uint8_t>((cb_data >> 8U) & 0xFFU);
    resp[11] = static_cast<std::uint8_t>(cb_data & 0xFFU);
    std::memcpy(resp.data() + 12U, pkt.data() + 12U, 4U);  // echo nonce
    std::memcpy(resp.data() + 16U, kid.data(), kid.size());
    resp[24] = static_cast<std::uint8_t>((bps >> 24U) & 0xFFU);
    resp[25] = static_cast<std::uint8_t>((bps >> 16U) & 0xFFU);
    resp[26] = static_cast<std::uint8_t>((bps >> 8U) & 0xFFU);
    resp[27] = static_cast<std::uint8_t>(bps & 0xFFU);
    if (cb_data > 0U) {
      std::memcpy(resp.data() + qos_probe_response_header_bytes, qit->second.data.data(), cb_data);
    }

    (void)::sendto(reply_fd, resp.data(), resp.size(), 0,
                   reinterpret_cast<const struct sockaddr*>(&from_sin), sizeof(from_sin));
    return true;
  }

  void DrainDiscoverySocket(int expected_fd) {
    std::scoped_lock lock(state_mutex);
    if (!initialized.load(std::memory_order_acquire) || discovery_fd != expected_fd ||
        discovery_fd < 0) {
      return;
    }
    if (recv_scratch.size() < 65536U) {
      recv_scratch.resize(65536U);
    }
    for (std::size_t iter = 0U; iter < 128U; ++iter) {
      struct sockaddr_in from_sin{};
      socklen_t from_len = sizeof(from_sin);
      const ssize_t n =
          ::recvfrom(discovery_fd, recv_scratch.data(), recv_scratch.size(), MSG_DONTWAIT,
                     reinterpret_cast<struct sockaddr*>(&from_sin), &from_len);
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        break;
      }
      (void)TryHandleQosProbeDatagramLocked(
          discovery_fd, from_sin,
          std::span<const std::uint8_t>(recv_scratch.data(), static_cast<std::size_t>(n)));
    }
  }

  void StartDiscoveryResponderLocked() {
    if (!config.enable_host_sockets ||
        active_mode.load(std::memory_order_acquire) == NetworkMode::kOffline || discovery_fd >= 0) {
      return;
    }
    const int fd = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (fd < 0) {
      return;
    }
    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0) {
      const auto nonblock_flags = static_cast<int>(static_cast<unsigned int>(flags) |
                                                   static_cast<unsigned int>(O_NONBLOCK));
      (void)::fcntl(fd, F_SETFL, nonblock_flags);
    }
    const int no_sigpipe = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, sizeof(no_sigpipe));

    const SocketAddress any_ephemeral{
        .family = static_cast<std::uint16_t>(af_inet),
        .port = 0U,
        .ipv4 = inaddr_any,
    };
    const struct sockaddr_in sin = ToHostSockAddr(any_ephemeral);
    if (::bind(fd, reinterpret_cast<const struct sockaddr*>(&sin), sizeof(sin)) != 0) {
      (void)::close(fd);
      return;
    }
    struct sockaddr_in bound_sin{};
    socklen_t bound_len = sizeof(bound_sin);
    if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&bound_sin), &bound_len) != 0) {
      (void)::close(fd);
      return;
    }
    const std::uint16_t bound_port = ntohs(bound_sin.sin_port);

    EnsureIoQueueLocked();
    if (io_queue == nil) {
      (void)::close(fd);
      return;
    }
    dispatch_source_t src =
        dispatch_source_create(DISPATCH_SOURCE_TYPE_READ, static_cast<uintptr_t>(fd), 0U, io_queue);
    if (src == nil) {
      (void)::close(fd);
      return;
    }
    dispatch_semaphore_t cancel_sem = dispatch_semaphore_create(0);
    std::weak_ptr<Impl> weak_self = weak_from_this();
    dispatch_source_set_event_handler(src, ^{
      if (auto self = weak_self.lock();
          self != nullptr && self->initialized.load(std::memory_order_acquire)) {
        self->DrainDiscoverySocket(fd);
      }
    });
    dispatch_source_set_cancel_handler(src, ^{
      (void)::close(fd);
      dispatch_semaphore_signal(cancel_sem);
    });

    discovery_fd = fd;
    discovery_read_source = src;
    discovery_cancel_sem = cancel_sem;
    active_discovery_port.store(bound_port, std::memory_order_release);
    dispatch_resume(src);
  }

  bool DrainHostDatagramsLocked(GuestSocket& gs,
                                std::vector<PendingEventNotification>* pending_events) {
    if (gs.host_fd < 0 || gs.type != sock_dgram) {
      return false;
    }
    if (recv_scratch.size() < 65536U) {
      recv_scratch.resize(65536U);
    }
    bool received_any = false;
    for (std::size_t iter = 0U; iter < 256U; ++iter) {
      struct sockaddr_in from_sin{};
      socklen_t from_len = sizeof(from_sin);
      const ssize_t n =
          ::recvfrom(gs.host_fd, recv_scratch.data(), recv_scratch.size(), MSG_DONTWAIT,
                     reinterpret_cast<struct sockaddr*>(&from_sin), &from_len);
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        break;
      }
      if (TryHandleQosProbeDatagramLocked(
              gs.host_fd, from_sin,
              std::span<const std::uint8_t>(recv_scratch.data(), static_cast<std::size_t>(n)))) {
        continue;
      }
      if (gs.shut_rd) {
        continue;
      }
      if (gs.rx_datagrams.size() >= max_datagram_queue) {
        gs.rx_datagrams.pop_front();
      }
      Datagram dg{};
      dg.from = MapHostSenderLocked(from_sin);
      dg.payload.assign(recv_scratch.begin(), recv_scratch.begin() + n);
      gs.rx_datagrams.push_back(std::move(dg));
      received_any = true;
    }
    if (received_any && pending_events != nullptr && (gs.event_mask & fd_read_event) != 0U &&
        gs.event_callback) {
      pending_events->push_back(PendingEventNotification{
          .callback = gs.event_callback,
          .sock = gs.handle,
          .events = fd_read_event,
      });
    }
    return received_any;
  }

  bool DrainHostAcceptsLocked(GuestSocket& gs,
                              std::vector<PendingEventNotification>* pending_events) {
    if (gs.host_fd < 0 || gs.type != sock_stream || !gs.listening) {
      return false;
    }
    bool accepted_any = false;
    while (gs.pending_accepts.size() < max_pending_accepts) {
      struct sockaddr_in peer_sin{};
      socklen_t peer_len = sizeof(peer_sin);
      const int client_fd =
          ::accept(gs.host_fd, reinterpret_cast<struct sockaddr*>(&peer_sin), &peer_len);
      if (client_fd < 0) {
        if (errno == EINTR) {
          continue;
        }
        break;
      }
      const int flags = ::fcntl(client_fd, F_GETFL, 0);
      if (flags >= 0) {
        const auto nonblock_flags = static_cast<int>(static_cast<unsigned int>(flags) |
                                                     static_cast<unsigned int>(O_NONBLOCK));
        (void)::fcntl(client_fd, F_SETFL, nonblock_flags);
      }
      const int no_sigpipe = 1;
      (void)::setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, sizeof(no_sigpipe));

      gs.pending_accepts.push_back(PendingAccept{
          .from = MapHostSenderLocked(peer_sin),
          .client_impl = {},
          .client_sock = invalid_socket,
          .accepted_host_fd = client_fd,
      });
      accepted_any = true;
    }
    if (accepted_any && pending_events != nullptr && (gs.event_mask & fd_accept_event) != 0U &&
        gs.event_callback) {
      pending_events->push_back(PendingEventNotification{
          .callback = gs.event_callback,
          .sock = gs.handle,
          .events = fd_accept_event,
      });
    }
    return accepted_any;
  }

  bool DrainHostStreamLocked(GuestSocket& gs,
                             std::vector<PendingEventNotification>* pending_events) {
    if (gs.host_fd < 0 || gs.type != sock_stream || !gs.connected) {
      return false;
    }
    if (recv_scratch.size() < 65536U) {
      recv_scratch.resize(65536U);
    }
    bool received_any = false;
    bool closed_now = false;
    while (gs.rx_stream.size() < max_stream_buffer_bytes && !gs.peer_closed) {
      const std::size_t room =
          std::min<std::size_t>(recv_scratch.size(), max_stream_buffer_bytes - gs.rx_stream.size());
      const ssize_t n = ::recv(gs.host_fd, recv_scratch.data(), room, MSG_DONTWAIT);
      if (n > 0) {
        if (!gs.shut_rd) {
          gs.rx_stream.insert(gs.rx_stream.end(), recv_scratch.begin(), recv_scratch.begin() + n);
          received_any = true;
        }
        continue;
      }
      if (n == 0) {
        gs.peer_closed = true;
        closed_now = true;
        break;
      }
      if (errno == EINTR) {
        continue;
      }
      if (errno == EAGAIN || errno == EWOULDBLOCK) {
        break;
      }
      gs.pending_error = PosixErrnoToWsa(errno);
      gs.peer_closed = true;
      closed_now = true;
      break;
    }

    if ((gs.peer_closed || gs.rx_stream.size() >= max_stream_buffer_bytes) &&
        gs.read_source != nil && !gs.read_source_suspended) {
      dispatch_suspend(gs.read_source);
      gs.read_source_suspended = true;
    }

    if (pending_events != nullptr && gs.event_callback) {
      std::uint32_t events = 0U;
      if (received_any && (gs.event_mask & fd_read_event) != 0U) {
        events |= fd_read_event;
      }
      if (closed_now && (gs.event_mask & fd_close_event) != 0U) {
        events |= fd_close_event;
      }
      if (events != 0U) {
        pending_events->push_back(PendingEventNotification{
            .callback = gs.event_callback,
            .sock = gs.handle,
            .events = events,
        });
      }
    }
    return received_any || closed_now;
  }

  void DrainHostPumpForSocket(std::uint32_t handle, int expected_fd) {
    bool woke_any = false;
    std::vector<PendingEventNotification> pending_events;
    {
      std::scoped_lock lock(state_mutex);
      if (!initialized.load(std::memory_order_acquire)) {
        return;
      }
      const auto it = sockets.find(handle);
      if (it == sockets.end() || it->second.host_fd != expected_fd || it->second.closing) {
        return;
      }
      if (it->second.type == sock_dgram) {
        woke_any = DrainHostDatagramsLocked(it->second, &pending_events);
      } else if (it->second.listening) {
        woke_any = DrainHostAcceptsLocked(it->second, &pending_events);
      } else if (it->second.connected) {
        woke_any = DrainHostStreamLocked(it->second, &pending_events);
      }
    }
    if (woke_any) {
      select_cv.notify_all();
      DispatchEventNotifications(pending_events);
    }
  }

  bool CheckHostConnectProgressLocked(GuestSocket& gs,
                                      std::vector<PendingEventNotification>* pending_events,
                                      std::vector<SocketPumpCleanup>* deferred_pumps = nullptr) {
    if (!gs.connecting || gs.host_fd < 0) {
      return false;
    }
    struct pollfd pfd{};
    pfd.fd = gs.host_fd;
    pfd.events = POLLOUT;
    const int prc = ::poll(&pfd, 1, 0);
    if (prc <= 0 || (static_cast<unsigned int>(pfd.revents) &
                     (static_cast<unsigned int>(POLLOUT) | static_cast<unsigned int>(POLLERR) |
                      static_cast<unsigned int>(POLLHUP))) == 0U) {
      return false;
    }
    int so_err = 0;
    socklen_t err_len = sizeof(so_err);
    if (::getsockopt(gs.host_fd, SOL_SOCKET, SO_ERROR, &so_err, &err_len) != 0) {
      so_err = errno;
    }
    gs.connecting = false;
    if (gs.write_source != nil) {
      SocketPumpCleanup write_cleanup{};
      write_cleanup.host_fd = -1;
      write_cleanup.write_source = gs.write_source;
      write_cleanup.write_cancel_sem = gs.write_cancel_sem;
      gs.write_source = nil;
      gs.write_cancel_sem = nil;
      if (deferred_pumps != nullptr) {
        deferred_pumps->push_back(std::move(write_cleanup));
      } else {
        CancelAndCloseSocketPump(write_cleanup);
      }
    }
    if (so_err == 0) {
      gs.connected = true;
      gs.pending_error = 0;
      AttachHostReadPumpLocked(gs);
    } else {
      gs.connected = false;
      gs.pending_error = PosixErrnoToWsa(so_err);
    }
    if (pending_events != nullptr && gs.event_callback) {
      std::uint32_t events = 0U;
      if ((gs.event_mask & fd_connect_event) != 0U) {
        events |= fd_connect_event;
      }
      if (so_err == 0 && (gs.event_mask & fd_write_event) != 0U) {
        events |= fd_write_event;
      }
      if (events != 0U) {
        pending_events->push_back(PendingEventNotification{
            .callback = gs.event_callback,
            .sock = gs.handle,
            .events = events,
        });
      }
    }
    return true;
  }

  void CompleteAsyncConnectForSocket(std::uint32_t handle, int expected_fd) {
    bool transitioned = false;
    std::vector<PendingEventNotification> pending_events;
    DeferredPumpDrainer deferred_pumps;
    {
      std::scoped_lock lock(state_mutex);
      if (!initialized.load(std::memory_order_acquire)) {
        return;
      }
      const auto it = sockets.find(handle);
      if (it == sockets.end() || it->second.host_fd != expected_fd || it->second.closing) {
        return;
      }
      transitioned =
          CheckHostConnectProgressLocked(it->second, &pending_events, &deferred_pumps.pumps);
    }
    if (transitioned) {
      select_cv.notify_all();
      DispatchEventNotifications(pending_events);
    }
  }

  void AttachHostConnectWritePumpLocked(GuestSocket& gs) {
    if (gs.host_fd < 0 || !gs.connecting || gs.write_source != nil) {
      return;
    }
    EnsureIoQueueLocked();
    if (io_queue == nil) {
      return;
    }
    const int fd = gs.host_fd;
    const std::uint32_t handle = gs.handle;
    dispatch_source_t src = dispatch_source_create(DISPATCH_SOURCE_TYPE_WRITE,
                                                   static_cast<uintptr_t>(fd), 0U, io_queue);
    if (src == nil) {
      return;
    }
    dispatch_semaphore_t cancel_sem = dispatch_semaphore_create(0);
    std::weak_ptr<Impl> weak_self = weak_from_this();
    dispatch_source_set_event_handler(src, ^{
      if (auto self = weak_self.lock();
          self != nullptr && self->initialized.load(std::memory_order_acquire)) {
        self->CompleteAsyncConnectForSocket(handle, fd);
      }
    });
    dispatch_source_set_cancel_handler(src, ^{
      dispatch_semaphore_signal(cancel_sem);
    });
    gs.write_source = src;
    gs.write_cancel_sem = cancel_sem;
    dispatch_resume(src);
  }

  void AttachHostReadPumpLocked(GuestSocket& gs) {
    if (gs.host_fd < 0 || gs.read_source != nil || gs.shut_rd) {
      return;
    }
    if (gs.type == sock_stream && !gs.listening && !gs.connected) {
      return;
    }
    EnsureIoQueueLocked();
    if (io_queue == nil) {
      return;
    }
    const int fd = gs.host_fd;
    const std::uint32_t handle = gs.handle;
    dispatch_source_t src =
        dispatch_source_create(DISPATCH_SOURCE_TYPE_READ, static_cast<uintptr_t>(fd), 0U, io_queue);
    if (src == nil) {
      return;
    }
    dispatch_semaphore_t cancel_sem = dispatch_semaphore_create(0);
    std::weak_ptr<Impl> weak_self = weak_from_this();

    dispatch_source_set_event_handler(src, ^{
      if (auto self = weak_self.lock();
          self != nullptr && self->initialized.load(std::memory_order_acquire)) {
        self->DrainHostPumpForSocket(handle, fd);
      }
    });
    dispatch_source_set_cancel_handler(src, ^{
      (void)::close(fd);
      dispatch_semaphore_signal(cancel_sem);
    });

    gs.read_source = src;
    gs.read_cancel_sem = cancel_sem;
    gs.read_source_suspended = false;
    dispatch_resume(src);
  }

  [[nodiscard]] bool HasLocalListeningSocketLocked(std::uint16_t listen_port) const noexcept {
    for (const auto& [h, sock] : sockets) {
      (void)h;
      if (sock.type == sock_stream && sock.listening && sock.local_addr.port == listen_port) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] SystemLinkPeer BuildLocalPeerDescriptorLocked() const {
    SystemLinkPeer peer{};
    peer.service_name = local_service_name;
    peer.host_address = FormatIpv4Address(config.enable_host_sockets
                                              ? local_host_ipv4.load(std::memory_order_acquire)
                                              : local_virtual_ipv4);
    peer.port = service_published ? published_port : syslink_port.load(std::memory_order_acquire);
    peer.qos_port = active_discovery_port.load(std::memory_order_acquire);
    peer.virtual_ipv4 = local_virtual_ipv4;
    peer.xnaddr = local_xnaddr;
    peer.title_id = published_title_id;
    peer.last_seen_ms = NowMonotonicMs();
    peer.is_local_loopback = true;
    return peer;
  }

  // Delivers a datagram onto any UDP/VDP socket bound to `dest_port` on this instance.
  bool DeliverLoopbackDatagram(std::uint16_t dest_port, const SocketAddress& from,
                               std::span<const std::uint8_t> payload) {
    bool delivered = false;
    std::vector<PendingEventNotification> pending_events;
    {
      std::scoped_lock lock(state_mutex);
      if (!initialized.load(std::memory_order_acquire)) {
        return false;
      }
      for (auto& [h, sock] : sockets) {
        (void)h;
        if (sock.type != sock_dgram || !sock.bound || sock.shut_rd) {
          continue;
        }
        if (sock.local_addr.port != dest_port) {
          continue;
        }
        if (sock.rx_datagrams.size() >= max_datagram_queue) {
          sock.rx_datagrams.pop_front();
        }
        Datagram dg{};
        dg.from = from;
        dg.payload.assign(payload.begin(), payload.end());
        sock.rx_datagrams.push_back(std::move(dg));
        delivered = true;
        if ((sock.event_mask & fd_read_event) != 0U && sock.event_callback) {
          pending_events.push_back(PendingEventNotification{
              .callback = sock.event_callback,
              .sock = sock.handle,
              .events = fd_read_event,
          });
        }
      }
    }
    if (delivered) {
      select_cv.notify_all();
      DispatchEventNotifications(pending_events);
    }
    return delivered;
  }

  // Delivers stream bytes to a specific connected loopback TCP socket on this instance.
  bool DeliverLoopbackStreamBytes(std::uint32_t target_sock, std::span<const std::uint8_t> data) {
    bool delivered = false;
    std::vector<PendingEventNotification> pending_events;
    {
      std::scoped_lock lock(state_mutex);
      const auto it = sockets.find(target_sock);
      if (it == sockets.end() || it->second.shut_rd) {
        return false;
      }
      auto& q = it->second.rx_stream;
      const std::size_t room =
          (q.size() < max_stream_buffer_bytes) ? (max_stream_buffer_bytes - q.size()) : 0U;
      const std::size_t to_copy = std::min(room, data.size());
      q.insert(q.end(), data.begin(), data.begin() + static_cast<std::ptrdiff_t>(to_copy));
      delivered = (to_copy > 0U || data.empty());
      if (delivered && (it->second.event_mask & fd_read_event) != 0U && it->second.event_callback) {
        pending_events.push_back(PendingEventNotification{
            .callback = it->second.event_callback,
            .sock = it->second.handle,
            .events = fd_read_event,
        });
      }
    }
    if (delivered) {
      select_cv.notify_all();
      DispatchEventNotifications(pending_events);
    }
    return delivered;
  }

  void NotifyLoopbackStreamClosed(std::uint32_t target_sock) {
    std::vector<PendingEventNotification> pending_events;
    {
      std::scoped_lock lock(state_mutex);
      if (const auto it = sockets.find(target_sock); it != sockets.end()) {
        it->second.peer_closed = true;
        if ((it->second.event_mask & fd_close_event) != 0U && it->second.event_callback) {
          pending_events.push_back(PendingEventNotification{
              .callback = it->second.event_callback,
              .sock = it->second.handle,
              .events = fd_close_event,
          });
        }
      }
    }
    select_cv.notify_all();
    DispatchEventNotifications(pending_events);
  }

  bool EnqueueLoopbackAccept(std::uint16_t listen_port, const SocketAddress& from,
                             const std::shared_ptr<Impl>& client_impl, std::uint32_t client_sock) {
    bool accepted = false;
    std::vector<PendingEventNotification> pending_events;
    {
      std::scoped_lock lock(state_mutex);
      for (auto& [h, sock] : sockets) {
        (void)h;
        if (sock.type != sock_stream || !sock.listening || sock.local_addr.port != listen_port) {
          continue;
        }
        if (sock.pending_accepts.size() >= max_pending_accepts) {
          break;
        }
        sock.pending_accepts.push_back(PendingAccept{
            .from = from,
            .client_impl = client_impl,
            .client_sock = client_sock,
        });
        accepted = true;
        if ((sock.event_mask & fd_accept_event) != 0U && sock.event_callback) {
          pending_events.push_back(PendingEventNotification{
              .callback = sock.event_callback,
              .sock = sock.handle,
              .events = fd_accept_event,
          });
        }
        break;
      }
    }
    if (accepted) {
      select_cv.notify_all();
      DispatchEventNotifications(pending_events);
    }
    return accepted;
  }

  void BindLoopbackAcceptedPeer(std::uint32_t client_sock, const std::shared_ptr<Impl>& server_impl,
                                std::uint32_t server_sock) {
    {
      std::scoped_lock lock(state_mutex);
      if (const auto it = sockets.find(client_sock); it != sockets.end()) {
        it->second.loopback_peer_impl = server_impl;
        it->second.loopback_peer_sock = server_sock;
        it->second.connected = true;
      }
    }
    select_cv.notify_all();
  }

  bool LookupQosListener(const XnKid& kid, QosEntry* out_entry) const {
    std::scoped_lock lock(state_mutex);
    const auto it = qos_listeners.find(XnKidToU64(kid));
    if (it == qos_listeners.end() || !it->second.enabled) {
      return false;
    }
    if (out_entry != nullptr) {
      *out_entry = it->second;
    }
    return true;
  }

  void EnsureNwQueueLocked() {
    if (nw_queue == nil) {
      dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_autorelease_frequency(
          DISPATCH_QUEUE_SERIAL, DISPATCH_AUTORELEASE_FREQUENCY_WORK_ITEM);
      nw_queue = dispatch_queue_create("com.xello.emulator.net.bonjour", attr);
    }
  }

  void StartBonjourBrowserLocked() {
    if (!config.enable_host_sockets || !bonjour_enabled.load(std::memory_order_acquire) ||
        active_mode.load(std::memory_order_acquire) == NetworkMode::kOffline) {
      return;
    }
    if (nw_browser != nil) {
      return;
    }
    @autoreleasepool {
      EnsureNwQueueLocked();
      nw_browse_descriptor_t desc =
          nw_browse_descriptor_create_bonjour_service("_xello-syslink._udp", "local.");
      if (desc == nil) {
        return;
      }
      nw_browse_descriptor_set_include_txt_record(desc, true);
      nw_parameters_t params = nw_parameters_create();
      nw_browser_t browser = nw_browser_create(desc, params);
      if (browser == nil) {
        return;
      }

      dispatch_semaphore_t cancel_sem = dispatch_semaphore_create(0);
      std::weak_ptr<Impl> weak_self = weak_from_this();

      nw_browser_set_queue(browser, nw_queue);
      nw_browser_set_state_changed_handler(
          browser, ^(nw_browser_state_t state, nw_error_t /*err*/) {
            @autoreleasepool {
              if (state == nw_browser_state_cancelled) {
                dispatch_semaphore_signal(cancel_sem);
                return;
              }
              if (auto self = weak_self.lock(); self != nullptr) {
                if (state == nw_browser_state_ready) {
                  self->bonjour_active.store(true, std::memory_order_release);
                } else if (state == nw_browser_state_failed) {
                  self->bonjour_active.store(false, std::memory_order_release);
                }
              }
            }
          });

      nw_browser_set_browse_results_changed_handler(browser, ^(nw_browse_result_t old_result,
                                                               nw_browse_result_t new_result,
                                                               bool /*batch_complete*/) {
        @autoreleasepool {
          auto self = weak_self.lock();
          if (self == nullptr || !self->initialized.load(std::memory_order_acquire)) {
            return;
          }
          const nw_browse_result_change_t changes =
              nw_browse_result_get_changes(old_result, new_result);
          if ((changes & nw_browse_result_change_result_removed) != 0U && old_result != nil) {
            nw_endpoint_t ep = nw_browse_result_copy_endpoint(old_result);
            const char* raw_name = (ep != nil) ? nw_endpoint_get_bonjour_service_name(ep) : nullptr;
            if (raw_name != nullptr) {
              std::scoped_lock lock(self->state_mutex);
              self->bonjour_peers.erase(raw_name);
            }
          }
          if (((changes & nw_browse_result_change_result_added) != 0U ||
               (changes & nw_browse_result_change_txt_record_changed) != 0U) &&
              new_result != nil) {
            nw_endpoint_t ep = nw_browse_result_copy_endpoint(new_result);
            const char* raw_name = (ep != nil) ? nw_endpoint_get_bonjour_service_name(ep) : nullptr;
            if (raw_name == nullptr) {
              return;
            }
            const std::string svc_name(raw_name);
            nw_txt_record_t txt = nw_browse_result_copy_txt_record_object(new_result);
            const std::string vip_txt = ReadTxtValue(txt, "vip");
            const std::string legacy_ip_txt = ReadTxtValue(txt, "ip");
            const std::string lan_txt = ReadTxtValue(txt, "lan");
            const std::string vip_str = !vip_txt.empty() ? vip_txt : legacy_ip_txt;
            const std::string port_str = ReadTxtValue(txt, "port");
            const std::string qport_str = ReadTxtValue(txt, "qport");
            const std::string mac_str = ReadTxtValue(txt, "mac");
            const std::string tid_str = ReadTxtValue(txt, "tid");

            std::scoped_lock lock(self->state_mutex);
            if (svc_name == self->local_service_name) {
              return;
            }
            SystemLinkPeer peer{};
            peer.service_name = svc_name;
            const std::uint32_t parsed_lan = ParseIpv4Address(lan_txt);
            if (IsValidBonjourLanIpv4(parsed_lan)) {
              peer.host_address = lan_txt;
            } else {
              const std::uint32_t parsed_legacy = ParseIpv4Address(legacy_ip_txt);
              if (IsValidBonjourLanIpv4(parsed_legacy)) {
                peer.host_address = legacy_ip_txt;
              }
            }
            if (peer.host_address.empty()) {
              self->bonjour_peers.erase(svc_name);
              return;
            }
            peer.port = self->syslink_port.load(std::memory_order_acquire);
            if (!port_str.empty()) {
              const unsigned long parsed_port = std::strtoul(port_str.c_str(), nullptr, 10);
              if (parsed_port >= 1UL && parsed_port <= 65535UL) {
                peer.port = static_cast<std::uint16_t>(parsed_port);
              }
            }
            if (!qport_str.empty()) {
              const unsigned long parsed_qport = std::strtoul(qport_str.c_str(), nullptr, 10);
              if (parsed_qport >= 1UL && parsed_qport <= 65535UL) {
                peer.qos_port = static_cast<std::uint16_t>(parsed_qport);
              }
            }
            if (!mac_str.empty()) {
              (void)ParseMacHex(mac_str, &peer.xnaddr.ab_enet);
            }
            const std::uint32_t parsed_vip = ParseIpv4Address(vip_str);
            peer.virtual_ipv4 = (parsed_vip != inaddr_none && IsVirtualSubnetIpv4(parsed_vip))
                                    ? parsed_vip
                                    : DeriveVirtualIpv4(peer.xnaddr.ab_enet);
            if (peer.virtual_ipv4 == self->local_virtual_ipv4) {
              self->bonjour_peers.erase(svc_name);
              return;
            }
            if (!self->bonjour_peers.contains(svc_name) &&
                self->bonjour_peers.size() >= max_bonjour_peers) {
              return;
            }
            peer.xnaddr.ina = peer.virtual_ipv4;
            if (!tid_str.empty()) {
              peer.title_id =
                  static_cast<std::uint32_t>(std::strtoul(tid_str.c_str(), nullptr, 16));
            }
            peer.last_seen_ms = NowMonotonicMs();
            peer.is_local_loopback = false;
            self->bonjour_peers[svc_name] = std::move(peer);
          }
        }
      });

      nw_browser = browser;
      browser_cancel_sem = cancel_sem;
      nw_browser_start(browser);
    }
  }

  void PublishBonjourServiceLocked(const std::string& svc_name, std::uint32_t title_id,
                                   std::uint16_t port) {
    if (!config.enable_host_sockets || !bonjour_enabled.load(std::memory_order_acquire) ||
        active_mode.load(std::memory_order_acquire) == NetworkMode::kOffline) {
      return;
    }
    @autoreleasepool {
      EnsureNwQueueLocked();

      nw_advertise_descriptor_t adv = nw_advertise_descriptor_create_bonjour_service(
          svc_name.c_str(), "_xello-syslink._udp", "local.");
      if (adv == nil) {
        return;
      }

      bool qos_active = false;
      std::size_t qos_bytes = 0U;
      for (const auto& [k, q] : qos_listeners) {
        (void)k;
        if (q.enabled) {
          qos_active = true;
          qos_bytes = std::max(qos_bytes, q.data.size());
        }
      }

      nw_txt_record_t txt = nw_txt_record_create_dictionary();
      const std::string vip_str = FormatIpv4Address(local_virtual_ipv4);
      const std::uint32_t lan_ip = local_host_ipv4.load(std::memory_order_acquire);
      const std::string port_str = std::to_string(port);
      const std::uint16_t qport_val = active_discovery_port.load(std::memory_order_acquire);
      const std::string qport_str = std::to_string(qport_val);
      const std::string qos_flag_str = qos_active ? "1" : "0";
      const std::string qlen_str = std::to_string(qos_bytes);
      const std::string mac_str = FormatMacHex(local_xnaddr.ab_enet);
      char tid_buf[12];
      std::snprintf(tid_buf, sizeof(tid_buf), "%08X", title_id);
      const char* ver = "1";
      (void)nw_txt_record_set_key(txt, "ver", reinterpret_cast<const uint8_t*>(ver), 1U);
      (void)nw_txt_record_set_key(txt, "vip", reinterpret_cast<const uint8_t*>(vip_str.data()),
                                  vip_str.size());
      if (IsValidBonjourLanIpv4(lan_ip)) {
        const std::string lan_str = FormatIpv4Address(lan_ip);
        (void)nw_txt_record_set_key(txt, "lan", reinterpret_cast<const uint8_t*>(lan_str.data()),
                                    lan_str.size());
      }
      (void)nw_txt_record_set_key(txt, "ip", reinterpret_cast<const uint8_t*>(vip_str.data()),
                                  vip_str.size());
      (void)nw_txt_record_set_key(txt, "port", reinterpret_cast<const uint8_t*>(port_str.data()),
                                  port_str.size());
      if (qport_val != 0U) {
        (void)nw_txt_record_set_key(
            txt, "qport", reinterpret_cast<const uint8_t*>(qport_str.data()), qport_str.size());
      }
      (void)nw_txt_record_set_key(txt, "qos", reinterpret_cast<const uint8_t*>(qos_flag_str.data()),
                                  qos_flag_str.size());
      (void)nw_txt_record_set_key(txt, "qlen", reinterpret_cast<const uint8_t*>(qlen_str.data()),
                                  qlen_str.size());
      (void)nw_txt_record_set_key(txt, "mac", reinterpret_cast<const uint8_t*>(mac_str.data()),
                                  mac_str.size());
      (void)nw_txt_record_set_key(txt, "tid", reinterpret_cast<const uint8_t*>(tid_buf),
                                  std::strlen(tid_buf));
      nw_advertise_descriptor_set_txt_record_object(adv, txt);

      if (nw_listener != nil) {
        nw_listener_set_advertise_descriptor(nw_listener, adv);
        return;
      }

      nw_parameters_t params = nw_parameters_create_secure_udp(NW_PARAMETERS_DISABLE_PROTOCOL,
                                                               NW_PARAMETERS_DEFAULT_CONFIGURATION);
      nw_listener_t listener = nw_listener_create(params);
      if (listener == nil) {
        return;
      }

      dispatch_semaphore_t cancel_sem = dispatch_semaphore_create(0);
      nw_listener_set_queue(listener, nw_queue);
      nw_listener_set_advertise_descriptor(listener, adv);
      nw_listener_set_new_connection_handler(listener, ^(nw_connection_t conn) {
        @autoreleasepool {
          nw_connection_cancel(conn);
        }
      });
      nw_listener_set_state_changed_handler(listener,
                                            ^(nw_listener_state_t state, nw_error_t /*err*/) {
                                              @autoreleasepool {
                                                if (state == nw_listener_state_cancelled) {
                                                  dispatch_semaphore_signal(cancel_sem);
                                                }
                                              }
                                            });

      nw_listener = listener;
      listener_cancel_sem = cancel_sem;
      bonjour_active.store(true, std::memory_order_release);
      nw_listener_start(listener);
    }
  }

  void StopBonjour() {
    @autoreleasepool {
      nw_browser_t browser_to_stop = nil;
      nw_listener_t listener_to_stop = nil;
      dispatch_semaphore_t browser_sem = nil;
      dispatch_semaphore_t listener_sem = nil;
      dispatch_queue_t queue_to_drain = nil;

      {
        std::scoped_lock lock(state_mutex);
        browser_to_stop = nw_browser;
        listener_to_stop = nw_listener;
        browser_sem = browser_cancel_sem;
        listener_sem = listener_cancel_sem;
        queue_to_drain = nw_queue;

        nw_browser = nil;
        nw_listener = nil;
        browser_cancel_sem = nil;
        listener_cancel_sem = nil;
        nw_queue = nil;
        bonjour_peers.clear();
      }

      bonjour_active.store(false, std::memory_order_release);

      if (browser_to_stop != nil) {
        nw_browser_cancel(browser_to_stop);
        if (browser_sem != nil) {
          (void)dispatch_semaphore_wait(
              browser_sem,
              dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(250 * NSEC_PER_MSEC)));
        }
        nw_browser_set_browse_results_changed_handler(browser_to_stop, nil);
        nw_browser_set_state_changed_handler(browser_to_stop, nil);
      }

      if (listener_to_stop != nil) {
        nw_listener_cancel(listener_to_stop);
        if (listener_sem != nil) {
          (void)dispatch_semaphore_wait(
              listener_sem,
              dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(250 * NSEC_PER_MSEC)));
        }
        nw_listener_set_advertise_descriptor(listener_to_stop, nil);
        nw_listener_set_new_connection_handler(listener_to_stop, nil);
        nw_listener_set_state_changed_handler(listener_to_stop, nil);
      }

      if (queue_to_drain != nil) {
        // Drain any already-scheduled callback block before releasing queue/objects.
        dispatch_sync(queue_to_drain, ^{
                      });
      }
    }
  }
};

// ============================================================================
// MacNetworkSystem Lifecycle & Configuration
// ============================================================================

MacNetworkSystem::MacNetworkSystem(MacNetworkConfig config)
    : impl_(std::make_shared<Impl>(std::move(config))) {}

MacNetworkSystem::~MacNetworkSystem() {
  try {
    Shutdown();
  } catch (const std::exception& err) {
    (void)std::fputs("MacNetworkSystem::~MacNetworkSystem suppressed exception: ", stderr);
    (void)std::fputs(err.what(), stderr);
    (void)std::fputc('\n', stderr);
  } catch (...) {
    (void)std::fputs("MacNetworkSystem::~MacNetworkSystem suppressed unknown exception\n", stderr);
  }
}

bool MacNetworkSystem::Initialize() {
  if (impl_->initialized.load(std::memory_order_acquire)) {
    return true;
  }

  RegisterNetworkCVars();

  NetworkMode resolved_mode = impl_->config.mode;
  std::uint16_t resolved_port = impl_->config.system_link_port;
  bool resolved_bonjour = impl_->config.bonjour_enabled;
  std::string resolved_rest = impl_->config.rest_endpoint;

  if (impl_->config.apply_cvar_overrides) {
    const NetworkCVarSettings cvar_cfg = GetNetworkCVarSettings();
    resolved_mode = ParseNetworkMode(cvar_cfg.mode);
    resolved_port = cvar_cfg.system_link_port;
    resolved_bonjour = cvar_cfg.bonjour_enabled;
    if (resolved_rest.empty()) {
      resolved_rest = cvar_cfg.rest_endpoint;
    }
  }

  impl_->active_mode.store(resolved_mode, std::memory_order_release);
  impl_->syslink_port.store(resolved_port, std::memory_order_release);
  impl_->bonjour_enabled.store(resolved_bonjour, std::memory_order_release);
  impl_->SetError(0);

  const HostLanInfo host_lan_info =
      impl_->config.enable_host_sockets ? ResolveLocalHostLanInfo() : HostLanInfo{};
  const std::uint32_t resolved_host_lan =
      (impl_->config.host_lan_ipv4 != 0U) ? impl_->config.host_lan_ipv4 : host_lan_info.ipv4;
  const std::uint32_t resolved_subnet_bcast = (impl_->config.host_subnet_broadcast_ipv4 != 0U)
                                                  ? impl_->config.host_subnet_broadcast_ipv4
                                                  : host_lan_info.subnet_broadcast_ipv4;
  impl_->local_host_ipv4.store(resolved_host_lan, std::memory_order_release);
  impl_->local_subnet_broadcast_ipv4.store(resolved_subnet_bcast, std::memory_order_release);

  std::shared_ptr<SystemLinkLoopbackBus> bus_to_join;
  {
    std::scoped_lock lock(impl_->state_mutex);
    const std::array<std::uint8_t, 6> mac =
        IsZeroMac(impl_->config.mac_address) ? GenerateSystemLinkMac() : impl_->config.mac_address;
    impl_->local_xnaddr = XnAddr{};
    impl_->local_xnaddr.ab_enet = mac;
    if (resolved_mode == NetworkMode::kOffline) {
      impl_->local_virtual_ipv4 = inaddr_loopback;
      impl_->local_xnaddr.ina = inaddr_loopback;
    } else {
      impl_->local_virtual_ipv4 = (impl_->config.local_virtual_ipv4 != 0U)
                                      ? impl_->config.local_virtual_ipv4
                                      : DeriveVirtualIpv4(mac);
      impl_->local_xnaddr.ina = impl_->local_virtual_ipv4;
    }
    impl_->local_service_name = impl_->config.service_name.empty() ? ("Xello-" + FormatMacHex(mac))
                                                                   : impl_->config.service_name;
    impl_->published_port = resolved_port;
    impl_->published_port_pinned = false;
    impl_->service_published = (resolved_mode != NetworkMode::kOffline);
    impl_->rest_endpoint = resolved_rest;
    impl_->rest_configured.store(IsValidRestUrl(resolved_rest), std::memory_order_release);
    bus_to_join = impl_->peer_bus;
    impl_->initialized.store(true, std::memory_order_release);

    if (resolved_mode != NetworkMode::kOffline && impl_->config.enable_host_sockets) {
      impl_->StartDiscoveryResponderLocked();
      if (resolved_bonjour) {
        impl_->StartBonjourBrowserLocked();
        impl_->PublishBonjourServiceLocked(impl_->local_service_name, impl_->published_title_id,
                                           impl_->published_port);
      }
    }
  }

  if (bus_to_join != nullptr && resolved_mode != NetworkMode::kOffline) {
    bus_to_join->impl().RegisterPeer(impl_);
  }

  XELLO_LOG_INFO(
      base::LogCategory::kRuntime,
      "MacNetworkSystem initialized (mode={}, vip={}, lan={}, bcast={}, port={}, qport={}, "
      "bonjour={})",
      ToString(resolved_mode), FormatIpv4Address(impl_->local_virtual_ipv4),
      FormatIpv4Address(resolved_host_lan), FormatIpv4Address(resolved_subnet_bcast), resolved_port,
      impl_->active_discovery_port.load(std::memory_order_acquire), resolved_bonjour);
  return true;
}

void MacNetworkSystem::Shutdown() {
  const bool was_init = impl_->initialized.exchange(false, std::memory_order_acq_rel);

  std::shared_ptr<SystemLinkLoopbackBus> bus;
  std::vector<Impl::SocketPumpCleanup> pumps_to_close;
  std::vector<std::pair<std::shared_ptr<Impl>, std::uint32_t>> peer_streams_to_notify;
  dispatch_queue_t io_queue_to_drain = nil;
  {
    std::unique_lock lock(impl_->state_mutex);
    bus = impl_->peer_bus;
    for (auto& [h, sock] : impl_->sockets) {
      (void)h;
      sock.closing = true;
      if (sock.in_flight_io > 0U && sock.host_fd >= 0) {
        (void)::shutdown(sock.host_fd, SHUT_RDWR);
      }
    }
    if (!Impl::IsOnIoQueue()) {
      impl_->io_drain_cv.wait(lock, [&]() {
        return std::ranges::all_of(impl_->sockets,
                                   [](const auto& kv) { return kv.second.in_flight_io == 0U; });
      });
    }
    if (impl_->discovery_fd >= 0 || impl_->discovery_read_source != nil) {
      pumps_to_close.push_back(Impl::SocketPumpCleanup{
          .host_fd = impl_->discovery_fd,
          .read_source = impl_->discovery_read_source,
          .read_cancel_sem = impl_->discovery_cancel_sem,
      });
      impl_->discovery_fd = -1;
      impl_->discovery_read_source = nil;
      impl_->discovery_cancel_sem = nil;
      impl_->active_discovery_port.store(0U, std::memory_order_release);
    }
    for (auto& [h, sock] : impl_->sockets) {
      (void)h;
      for (auto& pa : sock.pending_accepts) {
        if (pa.accepted_host_fd >= 0) {
          (void)::close(pa.accepted_host_fd);
          pa.accepted_host_fd = -1;
        }
      }
      if (sock.host_fd >= 0 || sock.read_source != nil || sock.write_source != nil) {
        pumps_to_close.push_back(Impl::SocketPumpCleanup{
            .host_fd = sock.host_fd,
            .read_source = sock.read_source,
            .read_cancel_sem = sock.read_cancel_sem,
            .read_source_suspended = sock.read_source_suspended,
            .write_source = sock.write_source,
            .write_cancel_sem = sock.write_cancel_sem,
        });
        sock.host_fd = -1;
        sock.read_source = nil;
        sock.read_cancel_sem = nil;
        sock.read_source_suspended = false;
        sock.write_source = nil;
        sock.write_cancel_sem = nil;
      }
      if (auto peer = sock.loopback_peer_impl.lock();
          peer != nullptr && sock.loopback_peer_sock != invalid_socket) {
        peer_streams_to_notify.emplace_back(std::move(peer), sock.loopback_peer_sock);
      }
    }
    impl_->sockets.clear();
    impl_->registered_keys.clear();
    impl_->inaddr_table.clear();
    impl_->qos_listeners.clear();
    impl_->qos_rate_buckets.clear();
    impl_->published_port_pinned = false;
    impl_->service_published = false;
    io_queue_to_drain = impl_->io_queue;
    impl_->io_queue = nil;
  }

  impl_->select_cv.notify_all();

  if (bus != nullptr) {
    bus->impl().UnregisterPeer(impl_.get());
  }
  for (const auto& [peer, peer_sock] : peer_streams_to_notify) {
    peer->NotifyLoopbackStreamClosed(peer_sock);
  }
  for (auto& pump : pumps_to_close) {
    Impl::CancelAndCloseSocketPump(pump);
  }
  if (io_queue_to_drain != nil && !Impl::IsOnIoQueue()) {
    dispatch_sync(io_queue_to_drain, ^{
                  });
  }

  impl_->StopBonjour();

  if (was_init) {
    impl_->xnet_ref_count.store(0U, std::memory_order_release);
    impl_->SetError(0);
  }
}

bool MacNetworkSystem::IsInitialized() const noexcept {
  return impl_->initialized.load(std::memory_order_acquire);
}

NetworkMode MacNetworkSystem::mode() const noexcept {
  return impl_->active_mode.load(std::memory_order_acquire);
}

void MacNetworkSystem::AttachPeerBus(const std::shared_ptr<SystemLinkLoopbackBus>& bus) {
  std::shared_ptr<SystemLinkLoopbackBus> prev_bus;
  bool should_register = false;
  {
    std::scoped_lock lock(impl_->state_mutex);
    prev_bus = std::move(impl_->peer_bus);
    impl_->peer_bus = bus;
    should_register = impl_->initialized.load(std::memory_order_acquire) &&
                      impl_->active_mode.load(std::memory_order_acquire) != NetworkMode::kOffline;
  }
  if (prev_bus != nullptr && prev_bus != bus) {
    prev_bus->impl().UnregisterPeer(impl_.get());
  }
  if (bus != nullptr && should_register) {
    bus->impl().RegisterPeer(impl_);
  }
}

void MacNetworkSystem::DetachPeerBus() {
  std::shared_ptr<SystemLinkLoopbackBus> prev_bus;
  {
    std::scoped_lock lock(impl_->state_mutex);
    prev_bus = std::move(impl_->peer_bus);
  }
  if (prev_bus != nullptr) {
    prev_bus->impl().UnregisterPeer(impl_.get());
  }
}

void MacNetworkSystem::RegisterSystemLinkPeer(const SystemLinkPeer& peer) {
  if (peer.service_name.empty()) {
    return;
  }
  std::scoped_lock lock(impl_->state_mutex);
  SystemLinkPeer normalized = peer;
  if (normalized.last_seen_ms == 0U) {
    normalized.last_seen_ms = NowMonotonicMs();
  }
  if (normalized.virtual_ipv4 == 0U && normalized.xnaddr.ina != 0U) {
    normalized.virtual_ipv4 = normalized.xnaddr.ina;
  }
  if (normalized.xnaddr.ina == 0U && normalized.virtual_ipv4 != 0U) {
    normalized.xnaddr.ina = normalized.virtual_ipv4;
  }
  if (normalized.virtual_ipv4 != 0U && normalized.virtual_ipv4 == impl_->local_virtual_ipv4) {
    return;
  }
  if (!impl_->bonjour_peers.contains(normalized.service_name) &&
      impl_->bonjour_peers.size() >= max_bonjour_peers) {
    return;
  }
  impl_->bonjour_peers[normalized.service_name] = std::move(normalized);
}

void MacNetworkSystem::UnregisterSystemLinkPeer(std::string_view service_name) {
  if (service_name.empty()) {
    return;
  }
  std::scoped_lock lock(impl_->state_mutex);
  impl_->bonjour_peers.erase(std::string(service_name));
}

std::uint16_t MacNetworkSystem::system_link_port() const noexcept {
  return impl_->syslink_port.load(std::memory_order_acquire);
}

std::uint16_t MacNetworkSystem::published_port() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->published_port;
}

std::uint16_t MacNetworkSystem::discovery_port() const noexcept {
  return impl_->active_discovery_port.load(std::memory_order_acquire);
}

std::uint32_t MacNetworkSystem::local_host_ipv4() const noexcept {
  return impl_->local_host_ipv4.load(std::memory_order_acquire);
}

std::uint32_t MacNetworkSystem::local_subnet_broadcast_ipv4() const noexcept {
  return impl_->local_subnet_broadcast_ipv4.load(std::memory_order_acquire);
}

bool MacNetworkSystem::is_bonjour_active() const noexcept {
  return impl_->bonjour_active.load(std::memory_order_acquire);
}

std::pair<std::unique_ptr<MacNetworkSystem>, std::unique_ptr<MacNetworkSystem>>
MacNetworkSystem::CreateLocalLoopbackPair(std::uint16_t system_link_port) {
  auto bus = SystemLinkLoopbackBus::Create();

  MacNetworkConfig cfg_a{};
  cfg_a.apply_cvar_overrides = false;
  cfg_a.mode = NetworkMode::kSystemLink;
  cfg_a.system_link_port = system_link_port;
  cfg_a.bonjour_enabled = false;
  cfg_a.enable_host_sockets = false;
  cfg_a.service_name = "Xello-PeerA";
  cfg_a.mac_address = {0x00U, 0x50U, 0xF2U, 0x58U, 0x4DU, 0x11U};
  cfg_a.local_virtual_ipv4 = 0x0A240011U;  // 10.36.0.17

  MacNetworkConfig cfg_b{};
  cfg_b.apply_cvar_overrides = false;
  cfg_b.mode = NetworkMode::kSystemLink;
  cfg_b.system_link_port = system_link_port;
  cfg_b.bonjour_enabled = false;
  cfg_b.enable_host_sockets = false;
  cfg_b.service_name = "Xello-PeerB";
  cfg_b.mac_address = {0x00U, 0x50U, 0xF2U, 0x58U, 0x4DU, 0x22U};
  cfg_b.local_virtual_ipv4 = 0x0A240022U;  // 10.36.0.34

  auto peer_a = std::make_unique<MacNetworkSystem>(std::move(cfg_a));
  auto peer_b = std::make_unique<MacNetworkSystem>(std::move(cfg_b));
  peer_a->AttachPeerBus(bus);
  peer_b->AttachPeerBus(bus);
  (void)peer_a->Initialize();
  (void)peer_b->Initialize();
  return {std::move(peer_a), std::move(peer_b)};
}

// ============================================================================
// Guest Winsock / UDP-TCP Socket Operations
// ============================================================================

std::uint32_t MacNetworkSystem::Socket(std::int32_t af, std::int32_t type, std::int32_t protocol) {
  if (!impl_->initialized.load(std::memory_order_acquire) ||
      impl_->active_mode.load(std::memory_order_acquire) == NetworkMode::kOffline) {
    impl_->SetError(wsa_enetdown);
    return invalid_socket;
  }
  if (af != af_inet) {
    impl_->SetError(wsa_eafnosupport);
    return invalid_socket;
  }

  // Xbox 360 IPPROTO_VDP (254) operates over UDP datagram sockets.
  std::int32_t resolved_type = type;
  std::int32_t resolved_proto = protocol;
  if (resolved_proto == ipproto_vdp) {
    resolved_type = sock_dgram;
  } else if (resolved_proto == ipproto_ip) {
    resolved_proto = (resolved_type == sock_stream) ? ipproto_tcp : ipproto_udp;
  }

  if (resolved_type != sock_dgram && resolved_type != sock_stream) {
    impl_->SetError(wsa_eprototype);
    return invalid_socket;
  }
  if (resolved_proto != ipproto_udp && resolved_proto != ipproto_tcp &&
      resolved_proto != ipproto_vdp) {
    impl_->SetError(wsa_eprotonosupport);
    return invalid_socket;
  }

  {
    std::scoped_lock lock(impl_->state_mutex);
    if (impl_->sockets.size() >= max_guest_sockets) {
      impl_->SetError(wsa_emfile);
      return invalid_socket;
    }
  }

  int host_fd = -1;
  if (impl_->config.enable_host_sockets) {
    const int posix_type = (resolved_type == sock_stream) ? SOCK_STREAM : SOCK_DGRAM;
    const int posix_proto = (resolved_type == sock_stream) ? IPPROTO_TCP : IPPROTO_UDP;
    host_fd = ::socket(AF_INET, posix_type, posix_proto);
    if (host_fd >= 0) {
      const int flags = ::fcntl(host_fd, F_GETFL, 0);
      if (flags >= 0) {
        const auto nonblock_flags = static_cast<int>(static_cast<unsigned int>(flags) |
                                                     static_cast<unsigned int>(O_NONBLOCK));
        (void)::fcntl(host_fd, F_SETFL, nonblock_flags);
      }
      const int no_sigpipe = 1;
      (void)::setsockopt(host_fd, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, sizeof(no_sigpipe));
    }
  }

  std::scoped_lock lock(impl_->state_mutex);
  if (impl_->sockets.size() >= max_guest_sockets) {
    if (host_fd >= 0) {
      (void)::close(host_fd);
    }
    impl_->SetError(wsa_emfile);
    return invalid_socket;
  }
  const std::uint32_t handle = impl_->next_socket_handle++;
  if (impl_->next_socket_handle == invalid_socket) {
    impl_->next_socket_handle = 1U;
  }

  Impl::GuestSocket gs{};
  gs.handle = handle;
  gs.host_fd = host_fd;
  gs.type = resolved_type;
  gs.protocol = resolved_proto;
  gs.local_addr.family = static_cast<std::uint16_t>(af_inet);
  impl_->sockets.emplace(handle, std::move(gs));
  impl_->SetError(0);
  return handle;
}

std::int32_t MacNetworkSystem::CloseSocket(std::uint32_t sock) {
  if (sock == invalid_socket) {
    impl_->SetError(wsa_enotsock);
    return socket_error;
  }
  Impl::SocketPumpCleanup pump_cleanup{};
  std::shared_ptr<Impl> peer_impl;
  std::uint32_t peer_sock = invalid_socket;
  {
    std::unique_lock lock(impl_->state_mutex);
    auto it = impl_->sockets.find(sock);
    if (it == impl_->sockets.end() || it->second.closing) {
      impl_->SetError(wsa_enotsock);
      return socket_error;
    }
    it->second.closing = true;
    if (it->second.in_flight_io > 0U) {
      if (it->second.host_fd >= 0) {
        (void)::shutdown(it->second.host_fd, SHUT_RDWR);
      }
      impl_->select_cv.notify_all();
      if (!Impl::IsOnIoQueue()) {
        impl_->io_drain_cv.wait(lock, [&]() {
          const auto cur = impl_->sockets.find(sock);
          return cur == impl_->sockets.end() || cur->second.in_flight_io == 0U;
        });
      }
      it = impl_->sockets.find(sock);
      if (it == impl_->sockets.end()) {
        impl_->SetError(0);
        return 0;
      }
    }
    for (auto& pa : it->second.pending_accepts) {
      if (pa.accepted_host_fd >= 0) {
        (void)::close(pa.accepted_host_fd);
        pa.accepted_host_fd = -1;
      }
    }
    pump_cleanup.host_fd = it->second.host_fd;
    pump_cleanup.read_source = it->second.read_source;
    pump_cleanup.read_cancel_sem = it->second.read_cancel_sem;
    pump_cleanup.read_source_suspended = it->second.read_source_suspended;
    pump_cleanup.write_source = it->second.write_source;
    pump_cleanup.write_cancel_sem = it->second.write_cancel_sem;
    peer_impl = it->second.loopback_peer_impl.lock();
    peer_sock = it->second.loopback_peer_sock;
    impl_->sockets.erase(it);
  }
  impl_->select_cv.notify_all();
  if (peer_impl != nullptr && peer_sock != invalid_socket) {
    peer_impl->NotifyLoopbackStreamClosed(peer_sock);
  }
  Impl::CancelAndCloseSocketPump(pump_cleanup);
  impl_->SetError(0);
  return 0;
}

std::int32_t MacNetworkSystem::ShutdownSocket(std::uint32_t sock, std::int32_t how) {
  int fd = -1;
  std::shared_ptr<Impl> peer_impl;
  std::uint32_t peer_sock = invalid_socket;
  {
    std::scoped_lock lock(impl_->state_mutex);
    const auto it = impl_->sockets.find(sock);
    if (it == impl_->sockets.end() || it->second.closing) {
      impl_->SetError(wsa_enotsock);
      return socket_error;
    }
    if (how == sd_receive || how == sd_both) {
      it->second.shut_rd = true;
    }
    if (how == sd_send || how == sd_both) {
      it->second.shut_wr = true;
      peer_impl = it->second.loopback_peer_impl.lock();
      peer_sock = it->second.loopback_peer_sock;
    }
    fd = it->second.host_fd;
  }
  impl_->select_cv.notify_all();
  if (peer_impl != nullptr && peer_sock != invalid_socket) {
    peer_impl->NotifyLoopbackStreamClosed(peer_sock);
  }
  if (fd >= 0) {
    const int posix_how = (how == sd_receive) ? SHUT_RD : ((how == sd_send) ? SHUT_WR : SHUT_RDWR);
    (void)::shutdown(fd, posix_how);
  }
  impl_->SetError(0);
  return 0;
}

std::int32_t MacNetworkSystem::IoctlSocket(std::uint32_t sock, std::uint32_t cmd,
                                           std::uint32_t* arg) {
  if (arg == nullptr) {
    impl_->SetError(wsa_efault);
    return socket_error;
  }
  std::scoped_lock lock(impl_->state_mutex);
  const auto it = impl_->sockets.find(sock);
  if (it == impl_->sockets.end() || it->second.closing) {
    impl_->SetError(wsa_enotsock);
    return socket_error;
  }
  if (cmd == fionbio) {
    it->second.non_blocking = (*arg != 0U);
    impl_->SetError(0);
    return 0;
  }
  if (cmd == fionread) {
    if (it->second.type == sock_dgram) {
      if (it->second.rx_datagrams.empty() && it->second.host_fd >= 0) {
        (void)impl_->DrainHostDatagramsLocked(it->second, nullptr);
      }
      if (!it->second.rx_datagrams.empty()) {
        *arg = static_cast<std::uint32_t>(it->second.rx_datagrams.front().payload.size());
      } else {
        int kernel_avail = 0;
        if (it->second.host_fd >= 0 && ::ioctl(it->second.host_fd, FIONREAD, &kernel_avail) == 0 &&
            kernel_avail > 0) {
          *arg = static_cast<std::uint32_t>(kernel_avail);
        } else {
          *arg = 0U;
        }
      }
    } else {
      std::size_t avail = it->second.rx_stream.size();
      int kernel_avail = 0;
      if (it->second.host_fd >= 0 && ::ioctl(it->second.host_fd, FIONREAD, &kernel_avail) == 0 &&
          kernel_avail > 0) {
        avail += static_cast<std::size_t>(kernel_avail);
      }
      *arg = static_cast<std::uint32_t>(std::min<std::size_t>(avail, 0xFFFFFFFFULL));
    }
    impl_->SetError(0);
    return 0;
  }
  impl_->SetError(wsa_einval);
  return socket_error;
}

std::int32_t MacNetworkSystem::SetSockOpt(std::uint32_t sock, std::int32_t level,
                                          std::int32_t optname,
                                          std::span<const std::uint8_t> optval) {
  std::scoped_lock lock(impl_->state_mutex);
  const auto it = impl_->sockets.find(sock);
  if (it == impl_->sockets.end()) {
    impl_->SetError(wsa_enotsock);
    return socket_error;
  }
  std::int32_t val32 = 0;
  if (optval.size() >= sizeof(std::int32_t)) {
    std::memcpy(&val32, optval.data(), sizeof(std::int32_t));
  } else if (!optval.empty()) {
    val32 = static_cast<std::int32_t>(optval[0]);
  }

  auto& gs = it->second;
  if (level == sol_socket) {
    switch (optname) {
      case so_reuseaddr:
        gs.reuse_addr = (val32 != 0);
        if (gs.host_fd >= 0) {
          const int opt = gs.reuse_addr ? 1 : 0;
          (void)::setsockopt(gs.host_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
          (void)::setsockopt(gs.host_fd, SOL_SOCKET, SO_REUSEPORT, &opt, sizeof(opt));
        }
        break;
      case so_broadcast:
        gs.broadcast = (val32 != 0);
        if (gs.host_fd >= 0) {
          const int opt = gs.broadcast ? 1 : 0;
          (void)::setsockopt(gs.host_fd, SOL_SOCKET, SO_BROADCAST, &opt, sizeof(opt));
        }
        break;
      case so_sndbuf:
        gs.send_buf_size = std::max<std::int32_t>(val32, 1024);
        if (gs.host_fd >= 0) {
          (void)::setsockopt(gs.host_fd, SOL_SOCKET, SO_SNDBUF, &gs.send_buf_size,
                             sizeof(gs.send_buf_size));
        }
        break;
      case so_rcvbuf:
        gs.recv_buf_size = std::max<std::int32_t>(val32, 1024);
        if (gs.host_fd >= 0) {
          (void)::setsockopt(gs.host_fd, SOL_SOCKET, SO_RCVBUF, &gs.recv_buf_size,
                             sizeof(gs.recv_buf_size));
        }
        break;
      case so_sndtimeo:
        gs.send_timeout_ms = std::max<std::int32_t>(val32, 0);
        break;
      case so_rcvtimeo:
        gs.recv_timeout_ms = std::max<std::int32_t>(val32, 0);
        break;
      case so_insecure:
        gs.insecure = (val32 != 0);
        break;
      default:
        break;
    }
    impl_->SetError(0);
    return 0;
  }

  if (level == ipproto_tcp && optname == tcp_nodelay) {
    gs.tcp_nodelay_flag = (val32 != 0);
    if (gs.host_fd >= 0) {
      const int opt = gs.tcp_nodelay_flag ? 1 : 0;
      (void)::setsockopt(gs.host_fd, IPPROTO_TCP, TCP_NODELAY, &opt, sizeof(opt));
    }
    impl_->SetError(0);
    return 0;
  }

  impl_->SetError(0);
  return 0;
}

std::int32_t MacNetworkSystem::GetSockOpt(std::uint32_t sock, std::int32_t level,
                                          std::int32_t optname, std::span<std::uint8_t> optval,
                                          std::uint32_t* inout_len) {
  if (inout_len == nullptr || optval.size() < sizeof(std::int32_t) ||
      *inout_len < sizeof(std::int32_t)) {
    impl_->SetError(wsa_efault);
    return socket_error;
  }
  Impl::DeferredPumpDrainer deferred_pumps;
  std::scoped_lock lock(impl_->state_mutex);
  const auto it = impl_->sockets.find(sock);
  if (it == impl_->sockets.end()) {
    impl_->SetError(wsa_enotsock);
    return socket_error;
  }

  auto& gs = it->second;
  if (level == sol_socket && optname == so_error) {
    (void)impl_->CheckHostConnectProgressLocked(gs, nullptr, &deferred_pumps.pumps);
  }
  std::int32_t val32 = 0;
  if (level == sol_socket) {
    switch (optname) {
      case so_reuseaddr:
        val32 = gs.reuse_addr ? 1 : 0;
        break;
      case so_broadcast:
        val32 = gs.broadcast ? 1 : 0;
        break;
      case so_sndbuf:
        val32 = gs.send_buf_size;
        break;
      case so_rcvbuf:
        val32 = gs.recv_buf_size;
        break;
      case so_sndtimeo:
        val32 = gs.send_timeout_ms;
        break;
      case so_rcvtimeo:
        val32 = gs.recv_timeout_ms;
        break;
      case so_error:
        val32 = gs.pending_error;
        break;
      case so_type:
        val32 = gs.type;
        break;
      case so_insecure:
        val32 = gs.insecure ? 1 : 0;
        break;
      default:
        impl_->SetError(wsa_enoprotoopt);
        return socket_error;
    }
  } else if (level == ipproto_tcp && optname == tcp_nodelay) {
    val32 = gs.tcp_nodelay_flag ? 1 : 0;
  } else {
    impl_->SetError(wsa_enoprotoopt);
    return socket_error;
  }

  std::memcpy(optval.data(), &val32, sizeof(std::int32_t));
  *inout_len = static_cast<std::uint32_t>(sizeof(std::int32_t));
  impl_->SetError(0);
  return 0;
}

std::int32_t MacNetworkSystem::GetSockName(std::uint32_t sock, SocketAddress* out_addr) {
  if (out_addr == nullptr) {
    impl_->SetError(wsa_efault);
    return socket_error;
  }
  std::scoped_lock lock(impl_->state_mutex);
  const auto it = impl_->sockets.find(sock);
  if (it == impl_->sockets.end()) {
    impl_->SetError(wsa_enotsock);
    return socket_error;
  }
  if (!it->second.bound) {
    impl_->SetError(wsa_einval);
    return socket_error;
  }
  *out_addr = it->second.local_addr;
  impl_->SetError(0);
  return 0;
}

std::int32_t MacNetworkSystem::Bind(std::uint32_t sock, const SocketAddress& addr) {
  std::scoped_lock lock(impl_->state_mutex);
  const auto it = impl_->sockets.find(sock);
  if (it == impl_->sockets.end()) {
    impl_->SetError(wsa_enotsock);
    return socket_error;
  }

  std::uint16_t bind_port = addr.port;
  if (bind_port == 0U) {
    bind_port = impl_->AllocateEphemeralPortLocked();
  } else if (!it->second.reuse_addr) {
    for (const auto& [h, other] : impl_->sockets) {
      if (h != sock && other.bound && other.type == it->second.type &&
          other.local_addr.port == bind_port) {
        impl_->SetError(wsa_eaddrinuse);
        return socket_error;
      }
    }
  }

  if (it->second.host_fd >= 0) {
    SocketAddress host_bind = addr;
    // Bind host socket on INADDR_ANY when guest passes virtual 10.36.x.y or 0.0.0.0.
    if ((host_bind.ipv4 & virtual_subnet_mask) == virtual_subnet_prefix) {
      host_bind.ipv4 = inaddr_any;
    }
    host_bind.port = addr.port;
    const struct sockaddr_in sin = ToHostSockAddr(host_bind);
    if (::bind(it->second.host_fd, reinterpret_cast<const struct sockaddr*>(&sin), sizeof(sin)) ==
        0) {
      struct sockaddr_in bound_sin{};
      socklen_t len = sizeof(bound_sin);
      if (::getsockname(it->second.host_fd, reinterpret_cast<struct sockaddr*>(&bound_sin), &len) ==
          0) {
        bind_port = ntohs(bound_sin.sin_port);
      }
    } else if (impl_->peer_bus == nullptr) {
      impl_->SetError(PosixErrnoToWsa(errno));
      return socket_error;
    }
  }

  it->second.local_addr.family = static_cast<std::uint16_t>(af_inet);
  it->second.local_addr.ipv4 = (addr.ipv4 == inaddr_any) ? impl_->local_virtual_ipv4 : addr.ipv4;
  it->second.local_addr.port = bind_port;
  it->second.bound = true;
  if (it->second.type != sock_stream) {
    impl_->AttachHostReadPumpLocked(it->second);
    // Pin Bonjour published_port to explicit non-ephemeral game ports (preferring 3074 /
    // configured syslink_port) so ephemeral UDP binds never overwrite the advertised game port.
    const std::uint16_t preferred_port = impl_->syslink_port.load(std::memory_order_acquire);
    const bool is_non_ephemeral =
        (addr.port != 0U) && (bind_port != 0U) && (bind_port < ephemeral_port_base);
    if (is_non_ephemeral) {
      const bool is_preferred =
          (bind_port == default_system_link_port || bind_port == preferred_port);
      if (is_preferred || !impl_->published_port_pinned) {
        impl_->published_port = bind_port;
        if (is_preferred) {
          impl_->published_port_pinned = true;
        }
        impl_->service_published = true;
        impl_->PublishBonjourServiceLocked(impl_->local_service_name, impl_->published_title_id,
                                           impl_->published_port);
      }
    }
  }
  impl_->SetError(0);
  return 0;
}

std::int32_t MacNetworkSystem::Connect(std::uint32_t sock, const SocketAddress& addr) {
  std::int32_t sock_type = sock_dgram;
  int host_fd = -1;
  bool is_non_blocking = false;
  std::int32_t send_timeout_ms = 0;
  SocketAddress local_from{};
  SocketAddress resolved_host_target{};
  bool has_resolved_host_target = false;
  bool has_local_listener = false;
  std::shared_ptr<SystemLinkLoopbackBus> bus;
  std::uint32_t local_vip = 0U;
  std::array<std::uint8_t, 6> target_mac{};
  bool has_target_mac = false;

  Impl::DeferredPumpDrainer deferred_pumps;
  {
    std::scoped_lock lock(impl_->state_mutex);
    const auto it = impl_->sockets.find(sock);
    if (it == impl_->sockets.end() || it->second.closing) {
      impl_->SetError(wsa_enotsock);
      return socket_error;
    }
    if (it->second.type == sock_stream) {
      (void)impl_->CheckHostConnectProgressLocked(it->second, nullptr, &deferred_pumps.pumps);
      if (it->second.connected) {
        impl_->SetError(wsa_eisconn);
        return socket_error;
      }
      if (it->second.connecting) {
        impl_->SetError(wsa_ealready);
        return socket_error;
      }
    }
    if (!it->second.bound) {
      it->second.local_addr.family = static_cast<std::uint16_t>(af_inet);
      it->second.local_addr.ipv4 = impl_->local_virtual_ipv4;
      it->second.local_addr.port = impl_->AllocateEphemeralPortLocked();
      it->second.bound = true;
    }
    sock_type = it->second.type;
    is_non_blocking = it->second.non_blocking;
    send_timeout_ms = it->second.send_timeout_ms;
    local_from = it->second.local_addr;
    local_vip = impl_->local_virtual_ipv4;
    bus = impl_->peer_bus;
    has_local_listener = impl_->HasLocalListeningSocketLocked(addr.port);
    if (const auto map_it = impl_->inaddr_table.find(addr.ipv4);
        map_it != impl_->inaddr_table.end()) {
      target_mac = map_it->second.xnaddr.ab_enet;
      has_target_mac = true;
    }
    if (sock_type == sock_dgram) {
      it->second.peer_addr = addr;
      it->second.connected = true;
      impl_->SetError(0);
      return 0;
    }
    has_resolved_host_target = impl_->ResolvePeerHostEndpointLocked(addr, &resolved_host_target);
    host_fd = impl_->BeginHostIoLocked(it->second);
  }

  struct HostIoGuard {
    Impl* impl = nullptr;
    std::uint32_t handle = invalid_socket;
    bool active = false;
    ~HostIoGuard() {
      if (active && impl != nullptr) {
        impl->EndHostIo(handle);
      }
    }
  } io_guard{.impl = impl_.get(), .handle = sock, .active = (host_fd >= 0)};

  // TCP connect over loopback bus or local instance.
  std::shared_ptr<Impl> target_impl;
  if ((addr.ipv4 == local_vip || addr.ipv4 == inaddr_loopback) &&
      (has_local_listener || host_fd < 0)) {
    target_impl = impl_;
  } else if (bus != nullptr) {
    for (const auto& peer : bus->impl().SnapshotPeers()) {
      std::scoped_lock plock(peer->state_mutex);
      if (peer->local_virtual_ipv4 == addr.ipv4 ||
          (has_target_mac && peer->local_xnaddr.ab_enet == target_mac)) {
        target_impl = peer;
        break;
      }
    }
  }

  if (target_impl != nullptr) {
    if (!target_impl->EnqueueLoopbackAccept(addr.port, local_from, impl_, sock)) {
      impl_->SetError(wsa_econnrefused);
      return socket_error;
    }
    std::scoped_lock lock(impl_->state_mutex);
    if (const auto it = impl_->sockets.find(sock); it != impl_->sockets.end()) {
      it->second.peer_addr = addr;
      it->second.connected = true;
    }
    impl_->SetError(0);
    return 0;
  }

  if (host_fd >= 0 && has_resolved_host_target) {
    const struct sockaddr_in sin = ToHostSockAddr(resolved_host_target);
    const int rc = ::connect(host_fd, reinterpret_cast<const struct sockaddr*>(&sin), sizeof(sin));
    const int connect_err = (rc == 0) ? 0 : errno;

    std::uint16_t bound_port = 0U;
    struct sockaddr_in local_sin{};
    socklen_t local_len = sizeof(local_sin);
    if (::getsockname(host_fd, reinterpret_cast<struct sockaddr*>(&local_sin), &local_len) == 0) {
      bound_port = ntohs(local_sin.sin_port);
    }

    if (rc == 0) {
      std::vector<Impl::PendingEventNotification> pending_events;
      {
        std::scoped_lock lock(impl_->state_mutex);
        if (const auto it = impl_->sockets.find(sock);
            it != impl_->sockets.end() && !it->second.closing) {
          if (bound_port != 0U) {
            it->second.local_addr.port = bound_port;
          }
          it->second.peer_addr = addr;
          it->second.connected = true;
          it->second.connecting = false;
          it->second.pending_error = 0;
          impl_->AttachHostReadPumpLocked(it->second);
          if (it->second.event_callback &&
              (it->second.event_mask & (fd_connect_event | fd_write_event)) != 0U) {
            pending_events.push_back(Impl::PendingEventNotification{
                .callback = it->second.event_callback,
                .sock = sock,
                .events = it->second.event_mask & (fd_connect_event | fd_write_event),
            });
          }
        }
      }
      impl_->select_cv.notify_all();
      Impl::DispatchEventNotifications(pending_events);
      impl_->SetError(0);
      return 0;
    }

    if (connect_err == EINPROGRESS) {
      if (is_non_blocking) {
        std::scoped_lock lock(impl_->state_mutex);
        if (const auto it = impl_->sockets.find(sock);
            it != impl_->sockets.end() && !it->second.closing) {
          if (bound_port != 0U) {
            it->second.local_addr.port = bound_port;
          }
          it->second.peer_addr = addr;
          it->second.connected = false;
          it->second.connecting = true;
          it->second.pending_error = 0;
          impl_->AttachHostConnectWritePumpLocked(it->second);
        }
        impl_->SetError(wsa_ewouldblock);
        return socket_error;
      }

      const std::int64_t wait_ms = (send_timeout_ms > 0) ? send_timeout_ms : max_unbounded_wait_ms;
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms);
      int prc = 0;
      while (true) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
          prc = 0;
          break;
        }
        const auto rem_ms = std::max<int>(
            1, static_cast<int>(
                   std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count()));
        struct pollfd pfd{};
        pfd.fd = host_fd;
        pfd.events = POLLOUT;
        prc = ::poll(&pfd, 1, rem_ms);
        if (prc < 0 && errno == EINTR) {
          continue;
        }
        break;
      }
      if (prc == 0) {
        impl_->SetError(wsa_etimedout);
        return socket_error;
      }
      if (prc < 0) {
        impl_->SetError(PosixErrnoToWsa(errno));
        return socket_error;
      }

      int so_err = 0;
      socklen_t err_len = sizeof(so_err);
      if (::getsockopt(host_fd, SOL_SOCKET, SO_ERROR, &so_err, &err_len) != 0) {
        so_err = errno;
      }
      if (so_err != 0) {
        const std::int32_t wsa_err = PosixErrnoToWsa(so_err);
        {
          std::scoped_lock lock(impl_->state_mutex);
          if (const auto it = impl_->sockets.find(sock); it != impl_->sockets.end()) {
            it->second.connected = false;
            it->second.connecting = false;
            it->second.pending_error = wsa_err;
          }
        }
        impl_->SetError(wsa_err);
        return socket_error;
      }

      std::vector<Impl::PendingEventNotification> pending_events;
      {
        std::scoped_lock lock(impl_->state_mutex);
        if (const auto it = impl_->sockets.find(sock);
            it != impl_->sockets.end() && !it->second.closing) {
          if (bound_port != 0U) {
            it->second.local_addr.port = bound_port;
          }
          it->second.peer_addr = addr;
          it->second.connected = true;
          it->second.connecting = false;
          it->second.pending_error = 0;
          impl_->AttachHostReadPumpLocked(it->second);
          if (it->second.event_callback &&
              (it->second.event_mask & (fd_connect_event | fd_write_event)) != 0U) {
            pending_events.push_back(Impl::PendingEventNotification{
                .callback = it->second.event_callback,
                .sock = sock,
                .events = it->second.event_mask & (fd_connect_event | fd_write_event),
            });
          }
        }
      }
      impl_->select_cv.notify_all();
      Impl::DispatchEventNotifications(pending_events);
      impl_->SetError(0);
      return 0;
    }

    impl_->SetError(PosixErrnoToWsa(connect_err));
    return socket_error;
  }

  impl_->SetError(wsa_enetunreach);
  return socket_error;
}

std::int32_t MacNetworkSystem::Listen(std::uint32_t sock, std::int32_t backlog) {
  std::scoped_lock lock(impl_->state_mutex);
  const auto it = impl_->sockets.find(sock);
  if (it == impl_->sockets.end() || it->second.closing) {
    impl_->SetError(wsa_enotsock);
    return socket_error;
  }
  if (it->second.type != sock_stream) {
    impl_->SetError(wsa_eopnotsupp);
    return socket_error;
  }
  if (!it->second.bound) {
    impl_->SetError(wsa_einval);
    return socket_error;
  }
  if (it->second.host_fd >= 0) {
    if (::listen(it->second.host_fd, std::max<std::int32_t>(backlog, 1)) != 0 &&
        impl_->peer_bus == nullptr) {
      impl_->SetError(PosixErrnoToWsa(errno));
      return socket_error;
    }
  }
  it->second.listening = true;
  it->second.backlog = std::max<std::int32_t>(backlog, 1);
  impl_->AttachHostReadPumpLocked(it->second);
  impl_->SetError(0);
  return 0;
}

std::uint32_t MacNetworkSystem::Accept(std::uint32_t sock, SocketAddress* out_addr) {
  std::unique_lock lock(impl_->state_mutex);
  auto it = impl_->sockets.find(sock);
  if (it == impl_->sockets.end() || it->second.closing) {
    impl_->SetError(wsa_enotsock);
    return invalid_socket;
  }
  if (!it->second.listening) {
    impl_->SetError(wsa_einval);
    return invalid_socket;
  }

  if (it->second.pending_accepts.empty() && it->second.host_fd >= 0) {
    (void)impl_->DrainHostAcceptsLocked(it->second, nullptr);
  }

  if (it->second.pending_accepts.empty() && !it->second.non_blocking) {
    const auto wait_ms = (it->second.recv_timeout_ms > 0)
                             ? std::chrono::milliseconds(it->second.recv_timeout_ms)
                             : std::chrono::milliseconds(max_unbounded_wait_ms);
    (void)impl_->select_cv.wait_for(lock, wait_ms, [&]() {
      if (!impl_->initialized.load(std::memory_order_acquire)) {
        return true;
      }
      const auto cur = impl_->sockets.find(sock);
      return cur == impl_->sockets.end() || cur->second.closing ||
             !cur->second.pending_accepts.empty();
    });
    it = impl_->sockets.find(sock);
    if (it == impl_->sockets.end() || it->second.closing) {
      impl_->SetError(wsa_enotsock);
      return invalid_socket;
    }
    if (it->second.pending_accepts.empty() && it->second.host_fd >= 0) {
      (void)impl_->DrainHostAcceptsLocked(it->second, nullptr);
    }
  }

  if (!it->second.pending_accepts.empty()) {
    if (impl_->sockets.size() >= max_guest_sockets) {
      impl_->SetError(wsa_emfile);
      return invalid_socket;
    }
    const Impl::PendingAccept pending = it->second.pending_accepts.front();
    it->second.pending_accepts.pop_front();
    const SocketAddress listen_addr = it->second.local_addr;

    const std::uint32_t new_handle = impl_->next_socket_handle++;
    if (impl_->next_socket_handle == invalid_socket) {
      impl_->next_socket_handle = 1U;
    }
    Impl::GuestSocket accepted{};
    accepted.handle = new_handle;
    accepted.host_fd = pending.accepted_host_fd;
    accepted.type = sock_stream;
    accepted.protocol = ipproto_tcp;
    accepted.bound = true;
    accepted.connected = true;
    accepted.local_addr = listen_addr;
    accepted.peer_addr = pending.from;
    accepted.loopback_peer_impl = pending.client_impl;
    accepted.loopback_peer_sock = pending.client_sock;
    const auto [emp_it, inserted] = impl_->sockets.emplace(new_handle, std::move(accepted));
    if (inserted && emp_it->second.host_fd >= 0) {
      impl_->AttachHostReadPumpLocked(emp_it->second);
    }
    if (out_addr != nullptr) {
      *out_addr = pending.from;
    }
    auto client_impl = pending.client_impl.lock();
    lock.unlock();
    if (client_impl != nullptr) {
      client_impl->BindLoopbackAcceptedPeer(pending.client_sock, impl_, new_handle);
    }
    impl_->SetError(0);
    return new_handle;
  }

  if (it->second.host_fd >= 0) {
    if (impl_->sockets.size() >= max_guest_sockets) {
      impl_->SetError(wsa_emfile);
      return invalid_socket;
    }
    struct sockaddr_in peer_sin{};
    socklen_t peer_len = sizeof(peer_sin);
    const int client_fd =
        ::accept(it->second.host_fd, reinterpret_cast<struct sockaddr*>(&peer_sin), &peer_len);
    if (client_fd >= 0) {
      if (impl_->sockets.size() >= max_guest_sockets) {
        (void)::close(client_fd);
        impl_->SetError(wsa_emfile);
        return invalid_socket;
      }
      const int flags = ::fcntl(client_fd, F_GETFL, 0);
      if (flags >= 0) {
        const auto nonblock_flags = static_cast<int>(static_cast<unsigned int>(flags) |
                                                     static_cast<unsigned int>(O_NONBLOCK));
        (void)::fcntl(client_fd, F_SETFL, nonblock_flags);
      }
      const int no_sigpipe = 1;
      (void)::setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, sizeof(no_sigpipe));

      const SocketAddress mapped_peer = impl_->MapHostSenderLocked(peer_sin);
      const std::uint32_t new_handle = impl_->next_socket_handle++;
      if (impl_->next_socket_handle == invalid_socket) {
        impl_->next_socket_handle = 1U;
      }
      Impl::GuestSocket accepted{};
      accepted.handle = new_handle;
      accepted.host_fd = client_fd;
      accepted.type = sock_stream;
      accepted.protocol = ipproto_tcp;
      accepted.bound = true;
      accepted.connected = true;
      accepted.local_addr = it->second.local_addr;
      accepted.peer_addr = mapped_peer;
      const auto [emp_it, inserted] = impl_->sockets.emplace(new_handle, std::move(accepted));
      if (inserted) {
        impl_->AttachHostReadPumpLocked(emp_it->second);
      }
      if (out_addr != nullptr) {
        *out_addr = mapped_peer;
      }
      impl_->SetError(0);
      return new_handle;
    }
    impl_->SetError(PosixErrnoToWsa(errno));
    return invalid_socket;
  }

  impl_->SetError(wsa_ewouldblock);
  return invalid_socket;
}

std::int32_t MacNetworkSystem::Select(SelectFdSet* readfds, SelectFdSet* writefds,
                                      SelectFdSet* exceptfds, std::int64_t timeout_us) {
  if (!impl_->initialized.load(std::memory_order_acquire) ||
      impl_->active_mode.load(std::memory_order_acquire) == NetworkMode::kOffline) {
    if (readfds != nullptr) {
      readfds->sockets.clear();
    }
    if (writefds != nullptr) {
      writefds->sockets.clear();
    }
    if (exceptfds != nullptr) {
      exceptfds->sockets.clear();
    }
    impl_->SetError(0);
    return 0;
  }

  const std::vector<std::uint32_t> req_read =
      (readfds != nullptr) ? readfds->sockets : std::vector<std::uint32_t>{};
  const std::vector<std::uint32_t> req_write =
      (writefds != nullptr) ? writefds->sockets : std::vector<std::uint32_t>{};
  const std::vector<std::uint32_t> req_except =
      (exceptfds != nullptr) ? exceptfds->sockets : std::vector<std::uint32_t>{};

  Impl::DeferredPumpDrainer deferred_pumps;

  auto check_ready_locked = [&](std::vector<std::uint32_t>* ready_r,
                                std::vector<std::uint32_t>* ready_w,
                                std::vector<std::uint32_t>* ready_e) -> std::int32_t {
    ready_r->clear();
    ready_w->clear();
    ready_e->clear();

    for (const std::uint32_t h : req_read) {
      const auto it = impl_->sockets.find(h);
      if (it == impl_->sockets.end() || it->second.closing) {
        continue;
      }
      auto& gs = it->second;
      if (gs.type == sock_dgram && gs.rx_datagrams.empty() && gs.host_fd >= 0) {
        (void)impl_->DrainHostDatagramsLocked(gs, nullptr);
      } else if (gs.type == sock_stream && gs.listening && gs.pending_accepts.empty() &&
                 gs.host_fd >= 0) {
        (void)impl_->DrainHostAcceptsLocked(gs, nullptr);
      } else if (gs.type == sock_stream && gs.connected && gs.rx_stream.empty() &&
                 !gs.peer_closed && gs.host_fd >= 0) {
        (void)impl_->DrainHostStreamLocked(gs, nullptr);
      }
      bool is_ready = !gs.rx_datagrams.empty() || !gs.rx_stream.empty() ||
                      !gs.pending_accepts.empty() || gs.peer_closed;
      if (!is_ready && gs.host_fd >= 0 && (gs.type == sock_dgram || gs.listening || gs.connected)) {
        struct pollfd pfd{};
        pfd.fd = gs.host_fd;
        pfd.events = POLLIN;
        if (::poll(&pfd, 1, 0) > 0 &&
            (static_cast<unsigned int>(pfd.revents) &
             (static_cast<unsigned int>(POLLIN) | static_cast<unsigned int>(POLLHUP))) != 0U) {
          is_ready = true;
        }
      }
      if (is_ready) {
        ready_r->push_back(h);
      }
    }

    for (const std::uint32_t h : req_write) {
      const auto it = impl_->sockets.find(h);
      if (it == impl_->sockets.end() || it->second.closing) {
        continue;
      }
      auto& gs = it->second;
      (void)impl_->CheckHostConnectProgressLocked(gs, nullptr, &deferred_pumps.pumps);
      if (gs.shut_wr) {
        continue;
      }
      if (gs.type == sock_stream) {
        if (!gs.connected) {
          continue;
        }
        if (gs.host_fd >= 0) {
          struct pollfd pfd{};
          pfd.fd = gs.host_fd;
          pfd.events = POLLOUT;
          if (::poll(&pfd, 1, 0) <= 0 ||
              (static_cast<unsigned int>(pfd.revents) & static_cast<unsigned int>(POLLOUT)) == 0U) {
            continue;
          }
        }
      }
      ready_w->push_back(h);
    }

    for (const std::uint32_t h : req_except) {
      const auto it = impl_->sockets.find(h);
      if (it == impl_->sockets.end() || it->second.closing) {
        continue;
      }
      (void)impl_->CheckHostConnectProgressLocked(it->second, nullptr, &deferred_pumps.pumps);
      if (it->second.pending_error != 0) {
        ready_e->push_back(h);
      }
    }

    return static_cast<std::int32_t>(ready_r->size() + ready_w->size() + ready_e->size());
  };

  std::vector<std::uint32_t> out_r;
  std::vector<std::uint32_t> out_w;
  std::vector<std::uint32_t> out_e;

  std::unique_lock lock(impl_->state_mutex);
  const auto has_invalid_handle = [&](const std::vector<std::uint32_t>& handles) noexcept {
    for (const std::uint32_t h : handles) {
      if (h == invalid_socket) {
        return true;
      }
      const auto it = impl_->sockets.find(h);
      if (it == impl_->sockets.end() || it->second.closing) {
        return true;
      }
    }
    return false;
  };
  if (has_invalid_handle(req_read) || has_invalid_handle(req_write) ||
      has_invalid_handle(req_except)) {
    impl_->SetError(wsa_enotsock);
    return socket_error;
  }
  std::int32_t total = check_ready_locked(&out_r, &out_w, &out_e);

  if (total == 0 && timeout_us != 0) {
    const auto wait_duration =
        (timeout_us < 0) ? std::chrono::microseconds(max_unbounded_wait_ms * 1000)
                         : std::chrono::microseconds(std::min<std::int64_t>(timeout_us, 5'000'000));
    const auto deadline = std::chrono::steady_clock::now() + wait_duration;
    while (total == 0 && impl_->initialized.load(std::memory_order_acquire)) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        break;
      }
      const auto slice = std::min<std::chrono::microseconds>(
          std::chrono::duration_cast<std::chrono::microseconds>(deadline - now),
          std::chrono::microseconds(5000));
      (void)impl_->select_cv.wait_for(lock, slice);
      total = check_ready_locked(&out_r, &out_w, &out_e);
    }
  }

  if (readfds != nullptr) {
    readfds->sockets = std::move(out_r);
  }
  if (writefds != nullptr) {
    writefds->sockets = std::move(out_w);
  }
  if (exceptfds != nullptr) {
    exceptfds->sockets = std::move(out_e);
  }
  impl_->SetError(0);
  return total;
}

std::int32_t MacNetworkSystem::RegisterSocketEventCallback(std::uint32_t sock,
                                                           std::uint32_t network_events,
                                                           SocketEventCallback callback) {
  std::uint32_t immediate_events = 0U;
  SocketEventCallback immediate_cb;
  Impl::DeferredPumpDrainer deferred_pumps;
  {
    std::scoped_lock lock(impl_->state_mutex);
    const auto it = impl_->sockets.find(sock);
    if (it == impl_->sockets.end()) {
      impl_->SetError(wsa_enotsock);
      return socket_error;
    }
    it->second.event_mask = callback ? network_events : 0U;
    it->second.event_callback = std::move(callback);
    if (it->second.event_callback && it->second.event_mask != 0U) {
      (void)impl_->CheckHostConnectProgressLocked(it->second, nullptr, &deferred_pumps.pumps);
      if (it->second.type == sock_dgram && it->second.rx_datagrams.empty() &&
          it->second.host_fd >= 0) {
        (void)impl_->DrainHostDatagramsLocked(it->second, nullptr);
      } else if (it->second.type == sock_stream && it->second.listening &&
                 it->second.pending_accepts.empty() && it->second.host_fd >= 0) {
        (void)impl_->DrainHostAcceptsLocked(it->second, nullptr);
      } else if (it->second.type == sock_stream && it->second.connected &&
                 it->second.rx_stream.empty() && !it->second.peer_closed &&
                 it->second.host_fd >= 0) {
        (void)impl_->DrainHostStreamLocked(it->second, nullptr);
      }
      if ((it->second.event_mask & fd_read_event) != 0U &&
          (!it->second.rx_datagrams.empty() || !it->second.rx_stream.empty())) {
        immediate_events |= fd_read_event;
      }
      if ((it->second.event_mask & fd_write_event) != 0U && !it->second.shut_wr &&
          (it->second.type == sock_dgram || it->second.connected)) {
        immediate_events |= fd_write_event;
      }
      if ((it->second.event_mask & fd_accept_event) != 0U && !it->second.pending_accepts.empty()) {
        immediate_events |= fd_accept_event;
      }
      if ((it->second.event_mask & fd_close_event) != 0U && it->second.peer_closed) {
        immediate_events |= fd_close_event;
      }
      if (immediate_events != 0U) {
        immediate_cb = it->second.event_callback;
      }
    }
  }
  if (immediate_cb && immediate_events != 0U) {
    immediate_cb(sock, immediate_events);
  }
  impl_->SetError(0);
  return 0;
}

std::int32_t MacNetworkSystem::Recv(std::uint32_t sock, std::span<std::uint8_t> buf,
                                    std::int32_t flags) {
  Impl::DeferredPumpDrainer deferred_pumps;
  std::unique_lock lock(impl_->state_mutex);
  auto it = impl_->sockets.find(sock);
  if (it == impl_->sockets.end() || it->second.closing) {
    impl_->SetError(wsa_enotsock);
    return socket_error;
  }
  if (it->second.type == sock_dgram) {
    lock.unlock();
    return RecvFrom(sock, buf, flags, nullptr);
  }
  if (it->second.shut_rd) {
    impl_->SetError(0);
    return 0;
  }
  (void)impl_->CheckHostConnectProgressLocked(it->second, nullptr, &deferred_pumps.pumps);
  if (!it->second.connected && it->second.rx_stream.empty() && !it->second.peer_closed) {
    impl_->SetError(it->second.connecting ? wsa_ewouldblock : wsa_enotconn);
    return socket_error;
  }

  if (it->second.rx_stream.empty() && !it->second.peer_closed && it->second.host_fd >= 0) {
    (void)impl_->DrainHostStreamLocked(it->second, nullptr);
  }

  if (it->second.rx_stream.empty() && !it->second.peer_closed && !it->second.non_blocking) {
    const auto wait_ms = (it->second.recv_timeout_ms > 0)
                             ? std::chrono::milliseconds(it->second.recv_timeout_ms)
                             : std::chrono::milliseconds(max_unbounded_wait_ms);
    (void)impl_->select_cv.wait_for(lock, wait_ms, [&]() {
      if (!impl_->initialized.load(std::memory_order_acquire)) {
        return true;
      }
      const auto cur = impl_->sockets.find(sock);
      return cur == impl_->sockets.end() || cur->second.closing || !cur->second.rx_stream.empty() ||
             cur->second.peer_closed || cur->second.shut_rd;
    });
    it = impl_->sockets.find(sock);
    if (it == impl_->sockets.end() || it->second.closing) {
      impl_->SetError(wsa_enotsock);
      return socket_error;
    }
    if (it->second.rx_stream.empty() && !it->second.peer_closed && it->second.host_fd >= 0) {
      (void)impl_->DrainHostStreamLocked(it->second, nullptr);
    }
  }

  if (!it->second.rx_stream.empty()) {
    const bool peek =
        (static_cast<std::uint32_t>(flags) & static_cast<std::uint32_t>(msg_peek)) != 0U;
    const std::size_t n = std::min(buf.size(), it->second.rx_stream.size());
    for (std::size_t i = 0U; i < n; ++i) {
      buf[i] = it->second.rx_stream[i];
    }
    if (!peek) {
      it->second.rx_stream.erase(it->second.rx_stream.begin(),
                                 it->second.rx_stream.begin() + static_cast<std::ptrdiff_t>(n));
      if (it->second.read_source != nil && it->second.read_source_suspended &&
          !it->second.peer_closed && it->second.rx_stream.size() < (max_stream_buffer_bytes / 2U)) {
        it->second.read_source_suspended = false;
        dispatch_resume(it->second.read_source);
      }
    }
    impl_->SetError(0);
    return static_cast<std::int32_t>(n);
  }
  if (it->second.peer_closed) {
    impl_->SetError(0);
    return 0;
  }

  impl_->SetError(wsa_ewouldblock);
  return socket_error;
}

std::int32_t MacNetworkSystem::RecvFrom(std::uint32_t sock, std::span<std::uint8_t> buf,
                                        std::int32_t flags, SocketAddress* out_from) {
  std::unique_lock lock(impl_->state_mutex);
  auto it = impl_->sockets.find(sock);
  if (it == impl_->sockets.end() || it->second.closing) {
    impl_->SetError(wsa_enotsock);
    return socket_error;
  }
  if (it->second.shut_rd) {
    impl_->SetError(0);
    return 0;
  }

  if (it->second.rx_datagrams.empty() && it->second.host_fd >= 0) {
    (void)impl_->DrainHostDatagramsLocked(it->second, nullptr);
  }

  if (it->second.rx_datagrams.empty() && !it->second.non_blocking) {
    const auto wait_ms = (it->second.recv_timeout_ms > 0)
                             ? std::chrono::milliseconds(it->second.recv_timeout_ms)
                             : std::chrono::milliseconds(max_unbounded_wait_ms);
    (void)impl_->select_cv.wait_for(lock, wait_ms, [&]() {
      if (!impl_->initialized.load(std::memory_order_acquire)) {
        return true;
      }
      const auto cur = impl_->sockets.find(sock);
      return cur == impl_->sockets.end() || cur->second.closing ||
             !cur->second.rx_datagrams.empty() || cur->second.shut_rd;
    });
    it = impl_->sockets.find(sock);
    if (it == impl_->sockets.end() || it->second.closing) {
      impl_->SetError(wsa_enotsock);
      return socket_error;
    }
    if (it->second.rx_datagrams.empty() && it->second.host_fd >= 0) {
      (void)impl_->DrainHostDatagramsLocked(it->second, nullptr);
    }
  }

  if (!it->second.rx_datagrams.empty()) {
    const bool peek =
        (static_cast<std::uint32_t>(flags) & static_cast<std::uint32_t>(msg_peek)) != 0U;
    const Datagram& front_dg = it->second.rx_datagrams.front();
    if (out_from != nullptr) {
      *out_from = front_dg.from;
    }
    const std::size_t total_len = front_dg.payload.size();
    const std::size_t n = std::min(buf.size(), total_len);
    if (n > 0U) {
      std::memcpy(buf.data(), front_dg.payload.data(), n);
    }
    if (!peek) {
      it->second.rx_datagrams.pop_front();
    }
    if (total_len > buf.size()) {
      // Winsock / Xbox 360 UDP semantics: prefix bytes are copied into `buf`, then SOCKET_ERROR
      // with WSAEMSGSIZE (10040) is returned (and datagram discarded unless MSG_PEEK was set).
      impl_->SetError(wsa_emsgsize);
      return socket_error;
    }
    impl_->SetError(0);
    return static_cast<std::int32_t>(n);
  }

  impl_->SetError(wsa_ewouldblock);
  return socket_error;
}

std::int32_t MacNetworkSystem::Send(std::uint32_t sock, std::span<const std::uint8_t> data,
                                    std::int32_t flags) {
  std::int32_t sock_type = sock_dgram;
  SocketAddress peer_addr{};
  std::shared_ptr<Impl> peer_impl;
  std::uint32_t peer_sock = invalid_socket;
  int host_fd = -1;
  Impl::DeferredPumpDrainer deferred_pumps;
  {
    std::scoped_lock lock(impl_->state_mutex);
    const auto it = impl_->sockets.find(sock);
    if (it == impl_->sockets.end() || it->second.closing) {
      impl_->SetError(wsa_enotsock);
      return socket_error;
    }
    if (it->second.type == sock_stream) {
      (void)impl_->CheckHostConnectProgressLocked(it->second, nullptr, &deferred_pumps.pumps);
    }
    if (it->second.shut_wr) {
      impl_->SetError(wsa_eshutdown);
      return socket_error;
    }
    if (!it->second.connected) {
      impl_->SetError(it->second.connecting ? wsa_ewouldblock : wsa_enotconn);
      return socket_error;
    }
    sock_type = it->second.type;
    peer_addr = it->second.peer_addr;
    peer_impl = it->second.loopback_peer_impl.lock();
    peer_sock = it->second.loopback_peer_sock;
    if (sock_type != sock_dgram && peer_impl == nullptr) {
      host_fd = impl_->BeginHostIoLocked(it->second);
    }
  }

  struct HostIoGuard {
    Impl* impl = nullptr;
    std::uint32_t handle = invalid_socket;
    bool active = false;
    ~HostIoGuard() {
      if (active && impl != nullptr) {
        impl->EndHostIo(handle);
      }
    }
  } io_guard{.impl = impl_.get(), .handle = sock, .active = (host_fd >= 0)};

  if (sock_type == sock_dgram) {
    return SendTo(sock, data, flags, peer_addr);
  }

  if (peer_impl != nullptr && peer_sock != invalid_socket) {
    if (!peer_impl->DeliverLoopbackStreamBytes(peer_sock, data)) {
      impl_->SetError(wsa_econnreset);
      return socket_error;
    }
    impl_->SetError(0);
    return static_cast<std::int32_t>(data.size());
  }

  if (host_fd >= 0) {
    const ssize_t n = ::send(host_fd, data.data(), data.size(), 0);
    if (n >= 0) {
      impl_->SetError(0);
      return static_cast<std::int32_t>(n);
    }
    impl_->SetError(PosixErrnoToWsa(errno));
    return socket_error;
  }

  impl_->SetError(wsa_enotconn);
  return socket_error;
}

std::int32_t MacNetworkSystem::SendTo(std::uint32_t sock, std::span<const std::uint8_t> data,
                                      std::int32_t /*flags*/, const SocketAddress& to) {
  SocketAddress from{};
  int host_fd = -1;
  bool allow_broadcast = false;
  std::uint32_t local_vip = 0U;
  std::uint32_t subnet_bcast_ip = 0U;
  std::shared_ptr<SystemLinkLoopbackBus> bus;
  std::vector<SystemLinkPeer> lan_peers;
  std::array<std::uint8_t, 6> target_mac{};
  bool has_target_mac = false;
  std::uint32_t mapped_host_ip = 0U;

  {
    std::scoped_lock lock(impl_->state_mutex);
    const auto it = impl_->sockets.find(sock);
    if (it == impl_->sockets.end() || it->second.closing) {
      impl_->SetError(wsa_enotsock);
      return socket_error;
    }
    if (it->second.shut_wr) {
      impl_->SetError(wsa_eshutdown);
      return socket_error;
    }
    if (!it->second.bound) {
      it->second.local_addr.family = static_cast<std::uint16_t>(af_inet);
      it->second.local_addr.ipv4 = impl_->local_virtual_ipv4;
      std::uint16_t bound_port = impl_->AllocateEphemeralPortLocked();
      if (it->second.host_fd >= 0) {
        const SocketAddress any_ephemeral{
            .family = static_cast<std::uint16_t>(af_inet),
            .port = 0U,
            .ipv4 = inaddr_any,
        };
        const struct sockaddr_in bind_sin = ToHostSockAddr(any_ephemeral);
        if (::bind(it->second.host_fd, reinterpret_cast<const struct sockaddr*>(&bind_sin),
                   sizeof(bind_sin)) == 0) {
          struct sockaddr_in bound_sin{};
          socklen_t len = sizeof(bound_sin);
          if (::getsockname(it->second.host_fd, reinterpret_cast<struct sockaddr*>(&bound_sin),
                            &len) == 0) {
            bound_port = ntohs(bound_sin.sin_port);
          }
        }
      }
      it->second.local_addr.port = bound_port;
      it->second.bound = true;
      if (it->second.type == sock_dgram) {
        impl_->AttachHostReadPumpLocked(it->second);
      }
    }
    from = it->second.local_addr;
    if (from.ipv4 == inaddr_any) {
      from.ipv4 = impl_->local_virtual_ipv4;
    }
    allow_broadcast =
        it->second.broadcast || it->second.insecure ||
        impl_->active_mode.load(std::memory_order_acquire) == NetworkMode::kSystemLink;
    local_vip = impl_->local_virtual_ipv4;
    subnet_bcast_ip = impl_->local_subnet_broadcast_ipv4.load(std::memory_order_acquire);
    bus = impl_->peer_bus;
    for (const auto& [name, peer] : impl_->bonjour_peers) {
      (void)name;
      lan_peers.push_back(peer);
    }
    if (const auto map_it = impl_->inaddr_table.find(to.ipv4);
        map_it != impl_->inaddr_table.end()) {
      target_mac = map_it->second.xnaddr.ab_enet;
      has_target_mac = !IsZeroMac(target_mac);
      if (map_it->second.xnaddr.ina != inaddr_any && map_it->second.xnaddr.ina != inaddr_none &&
          !IsVirtualSubnetIpv4(map_it->second.xnaddr.ina)) {
        mapped_host_ip = map_it->second.xnaddr.ina;
      }
    }
    host_fd = impl_->BeginHostIoLocked(it->second);
  }

  struct HostIoGuard {
    Impl* impl = nullptr;
    std::uint32_t handle = invalid_socket;
    bool active = false;
    ~HostIoGuard() {
      if (active && impl != nullptr) {
        impl->EndHostIo(handle);
      }
    }
  } io_guard{.impl = impl_.get(), .handle = sock, .active = (host_fd >= 0)};

  // 1. System Link broadcast fanout (`255.255.255.255` or `10.36.255.255`) -> every discovered
  //    loopback & Bonjour LAN peer PLUS directed subnet broadcast (`ifa_dstaddr`) so LAN
  //    discovery succeeds immediately even before Bonjour peer resolution completes!
  if (IsBroadcastIpv4(to.ipv4)) {
    if (!allow_broadcast) {
      impl_->SetError(wsa_eacces);
      return socket_error;
    }
    if (bus != nullptr) {
      for (const auto& peer : bus->impl().SnapshotPeers()) {
        if (peer.get() == impl_.get()) {
          continue;
        }
        (void)peer->DeliverLoopbackDatagram(to.port, from, data);
      }
    }
    if (host_fd >= 0) {
      const int bcast_on = 1;
      (void)::setsockopt(host_fd, SOL_SOCKET, SO_BROADCAST, &bcast_on, sizeof(bcast_on));
      bool any_host_target = false;
      bool any_host_sent = false;
      int last_host_errno = 0;
      const std::uint16_t default_port = impl_->syslink_port.load(std::memory_order_acquire);
      for (const SystemLinkPeer& lan_peer : lan_peers) {
        const std::uint32_t host_ip = ParseIpv4Address(lan_peer.host_address);
        if (host_ip == inaddr_none || IsVirtualSubnetIpv4(host_ip)) {
          continue;
        }
        any_host_target = true;
        const std::uint16_t dst_port =
            (lan_peer.port != 0U && to.port == default_port) ? lan_peer.port : to.port;
        const SocketAddress dst{
            .family = static_cast<std::uint16_t>(af_inet),
            .port = dst_port,
            .ipv4 = host_ip,
        };
        const struct sockaddr_in sin = ToHostSockAddr(dst);
        if (::sendto(host_fd, data.data(), data.size(), 0,
                     reinterpret_cast<const struct sockaddr*>(&sin), sizeof(sin)) >= 0) {
          any_host_sent = true;
        } else {
          last_host_errno = errno;
        }
      }
      if (subnet_bcast_ip != 0U && subnet_bcast_ip != inaddr_none) {
        any_host_target = true;
        const SocketAddress bcast_dst{
            .family = static_cast<std::uint16_t>(af_inet),
            .port = to.port,
            .ipv4 = subnet_bcast_ip,
        };
        const struct sockaddr_in bcast_sin = ToHostSockAddr(bcast_dst);
        if (::sendto(host_fd, data.data(), data.size(), 0,
                     reinterpret_cast<const struct sockaddr*>(&bcast_sin),
                     sizeof(bcast_sin)) >= 0) {
          any_host_sent = true;
        } else {
          last_host_errno = errno;
        }
      }
      {
        std::scoped_lock lock(impl_->state_mutex);
        if (const auto cur = impl_->sockets.find(sock);
            cur != impl_->sockets.end() && !cur->second.closing) {
          impl_->AttachHostReadPumpLocked(cur->second);
        }
      }
      if (bus == nullptr && any_host_target && !any_host_sent) {
        impl_->SetError(PosixErrnoToWsa(last_host_errno));
        return socket_error;
      }
    }
    impl_->SetError(0);
    return static_cast<std::int32_t>(data.size());
  }

  // 2. Local self-delivery (`127.0.0.1` or own virtual `10.36.x.y`).
  if (to.ipv4 == inaddr_loopback || to.ipv4 == local_vip) {
    if (impl_->DeliverLoopbackDatagram(to.port, from, data)) {
      impl_->SetError(0);
      return static_cast<std::int32_t>(data.size());
    }
  }

  // 3. Direct peer delivery across attached SystemLinkLoopbackBus.
  if (bus != nullptr) {
    for (const auto& peer : bus->impl().SnapshotPeers()) {
      if (peer.get() == impl_.get()) {
        continue;
      }
      bool matches = false;
      {
        std::scoped_lock plock(peer->state_mutex);
        matches = (peer->local_virtual_ipv4 == to.ipv4) ||
                  (has_target_mac && peer->local_xnaddr.ab_enet == target_mac);
      }
      if (matches) {
        (void)peer->DeliverLoopbackDatagram(to.port, from, data);
        impl_->SetError(0);
        return static_cast<std::int32_t>(data.size());
      }
    }
  }

  // 4. Host POSIX UDP unicast (resolving virtual 10.36.x.y -> real host LAN IPv4 when mapped).
  if (host_fd >= 0) {
    std::uint32_t dest_ip = (mapped_host_ip != 0U) ? mapped_host_ip : to.ipv4;
    if (IsVirtualSubnetIpv4(dest_ip)) {
      for (const SystemLinkPeer& lan_peer : lan_peers) {
        if (lan_peer.virtual_ipv4 == to.ipv4 ||
            (has_target_mac && lan_peer.xnaddr.ab_enet == target_mac)) {
          const std::uint32_t host_ip = ParseIpv4Address(lan_peer.host_address);
          if (host_ip != inaddr_none && !IsVirtualSubnetIpv4(host_ip)) {
            dest_ip = host_ip;
          }
          break;
        }
      }
    }
    if (!IsVirtualSubnetIpv4(dest_ip)) {
      const SocketAddress resolved{
          .family = static_cast<std::uint16_t>(af_inet),
          .port = to.port,
          .ipv4 = dest_ip,
      };
      const struct sockaddr_in sin = ToHostSockAddr(resolved);
      const ssize_t n = ::sendto(host_fd, data.data(), data.size(), 0,
                                 reinterpret_cast<const struct sockaddr*>(&sin), sizeof(sin));
      if (n >= 0) {
        {
          std::scoped_lock lock(impl_->state_mutex);
          if (const auto cur = impl_->sockets.find(sock);
              cur != impl_->sockets.end() && !cur->second.closing) {
            impl_->AttachHostReadPumpLocked(cur->second);
          }
        }
        impl_->SetError(0);
        return static_cast<std::int32_t>(n);
      }
      impl_->SetError(PosixErrnoToWsa(errno));
      return socket_error;
    }
  }

  // Unroutable peer in pure loopback mode still drops UDP datagram silently like real Ethernet.
  impl_->SetError(0);
  return static_cast<std::int32_t>(data.size());
}

std::int32_t MacNetworkSystem::GetLastError() const noexcept {
  return impl_->last_error.load(std::memory_order_acquire);
}

void MacNetworkSystem::SetLastError(std::int32_t error) noexcept { impl_->SetError(error); }

// ============================================================================
// Xbox 360 XNet / System Link Primitives
// ============================================================================

std::uint32_t MacNetworkSystem::XNetStartup() {
  impl_->xnet_ref_count.fetch_add(1U, std::memory_order_acq_rel);
  impl_->SetError(0);
  return 0U;
}

std::uint32_t MacNetworkSystem::XNetCleanup() {
  std::uint32_t prev = impl_->xnet_ref_count.load(std::memory_order_acquire);
  while (prev > 0U &&
         !impl_->xnet_ref_count.compare_exchange_weak(prev, prev - 1U, std::memory_order_acq_rel)) {
  }
  // When the final XNet reference drops to 0 (or on clean title relaunch @0x0257), tear down all
  // guest sockets, QoS listeners, registered keys, inaddr mappings, and wake blocked waiters so
  // UDP port 3074 is immediately released for the next title.
  if (prev <= 1U) {
    std::vector<Impl::SocketPumpCleanup> pumps_to_close;
    std::vector<std::pair<std::shared_ptr<Impl>, std::uint32_t>> peer_streams_to_notify;
    {
      std::unique_lock lock(impl_->state_mutex);
      for (auto& [h, sock] : impl_->sockets) {
        (void)h;
        sock.closing = true;
        if (sock.in_flight_io > 0U && sock.host_fd >= 0) {
          (void)::shutdown(sock.host_fd, SHUT_RDWR);
        }
      }
      impl_->select_cv.notify_all();
      if (!Impl::IsOnIoQueue()) {
        impl_->io_drain_cv.wait(lock, [&]() {
          return std::ranges::all_of(impl_->sockets,
                                     [](const auto& kv) { return kv.second.in_flight_io == 0U; });
        });
      }
      for (auto& [h, sock] : impl_->sockets) {
        (void)h;
        for (auto& pa : sock.pending_accepts) {
          if (pa.accepted_host_fd >= 0) {
            (void)::close(pa.accepted_host_fd);
            pa.accepted_host_fd = -1;
          }
        }
        if (sock.host_fd >= 0 || sock.read_source != nil || sock.write_source != nil) {
          pumps_to_close.push_back(Impl::SocketPumpCleanup{
              .host_fd = sock.host_fd,
              .read_source = sock.read_source,
              .read_cancel_sem = sock.read_cancel_sem,
              .read_source_suspended = sock.read_source_suspended,
              .write_source = sock.write_source,
              .write_cancel_sem = sock.write_cancel_sem,
          });
          sock.host_fd = -1;
          sock.read_source = nil;
          sock.read_cancel_sem = nil;
          sock.read_source_suspended = false;
          sock.write_source = nil;
          sock.write_cancel_sem = nil;
        }
        if (auto peer = sock.loopback_peer_impl.lock();
            peer != nullptr && sock.loopback_peer_sock != invalid_socket) {
          peer_streams_to_notify.emplace_back(std::move(peer), sock.loopback_peer_sock);
        }
      }
      impl_->sockets.clear();
      impl_->qos_listeners.clear();
      impl_->qos_rate_buckets.clear();
      impl_->registered_keys.clear();
      impl_->inaddr_table.clear();
      impl_->published_port = impl_->syslink_port.load(std::memory_order_acquire);
      impl_->published_port_pinned = false;
      if (impl_->bonjour_active.load(std::memory_order_acquire)) {
        impl_->PublishBonjourServiceLocked(impl_->local_service_name, impl_->published_title_id,
                                           impl_->published_port);
      }
    }
    impl_->select_cv.notify_all();
    for (const auto& [peer, peer_sock] : peer_streams_to_notify) {
      peer->NotifyLoopbackStreamClosed(peer_sock);
    }
    for (auto& pump : pumps_to_close) {
      Impl::CancelAndCloseSocketPump(pump);
    }
  }
  impl_->SetError(0);
  return 0U;
}

std::uint32_t MacNetworkSystem::GetTitleXnAddr(XnAddr* out_addr) const {
  const NetworkMode cur_mode = impl_->active_mode.load(std::memory_order_acquire);
  std::scoped_lock lock(impl_->state_mutex);
  if (out_addr != nullptr) {
    *out_addr = impl_->local_xnaddr;
  }
  if (cur_mode == NetworkMode::kOffline) {
    return xnet_get_xnaddr_static;
  }
  std::uint32_t flags = xnet_get_xnaddr_static | xnet_get_xnaddr_ethernet;
  if (cur_mode == NetworkMode::kRest && impl_->rest_configured.load(std::memory_order_acquire)) {
    flags |= xnet_get_xnaddr_online;
  }
  return flags;
}

std::uint32_t MacNetworkSystem::GetEthernetLinkStatus() const noexcept {
  if (!impl_->initialized.load(std::memory_order_acquire) ||
      impl_->active_mode.load(std::memory_order_acquire) == NetworkMode::kOffline) {
    return 0U;
  }
  return xnet_ethernet_link_active | xnet_ethernet_link_100mbps | xnet_ethernet_link_full_duplex;
}

std::uint32_t MacNetworkSystem::CreateKey(XnKid* out_kid, XnKey* out_key) {
  if (out_kid == nullptr || out_key == nullptr) {
    impl_->SetError(wsa_efault);
    return static_cast<std::uint32_t>(wsa_efault);
  }
  ::arc4random_buf(out_kid->data(), out_kid->size());
  // Top nibble 0x80 identifies an Xbox 360 System Link session key ID.
  (*out_kid)[0] = static_cast<std::uint8_t>(((*out_kid)[0] & 0x0FU) | 0x80U);
  ::arc4random_buf(out_key->data(), out_key->size());
  impl_->SetError(0);
  return 0U;
}

std::uint32_t MacNetworkSystem::RegisterKey(const XnKid& kid, const XnKey& key) {
  std::scoped_lock lock(impl_->state_mutex);
  impl_->registered_keys[XnKidToU64(kid)] = key;
  impl_->SetError(0);
  return 0U;
}

std::uint32_t MacNetworkSystem::UnregisterKey(const XnKid& kid) {
  std::scoped_lock lock(impl_->state_mutex);
  impl_->registered_keys.erase(XnKidToU64(kid));
  impl_->SetError(0);
  return 0U;
}

std::uint32_t MacNetworkSystem::XnAddrToInAddr(const XnAddr& xnaddr, const XnKid& kid,
                                               std::uint32_t* out_in_addr) {
  if (out_in_addr == nullptr) {
    impl_->SetError(wsa_efault);
    return static_cast<std::uint32_t>(wsa_efault);
  }
  if (impl_->active_mode.load(std::memory_order_acquire) == NetworkMode::kOffline) {
    if (xnaddr.ina == inaddr_loopback) {
      *out_in_addr = inaddr_loopback;
      impl_->SetError(0);
      return 0U;
    }
    *out_in_addr = 0U;
    impl_->SetError(wsa_enetdown);
    return static_cast<std::uint32_t>(wsa_enetdown);
  }

  std::scoped_lock lock(impl_->state_mutex);
  if (xnaddr.ina == impl_->local_xnaddr.ina ||
      (!IsZeroMac(xnaddr.ab_enet) && xnaddr.ab_enet == impl_->local_xnaddr.ab_enet)) {
    *out_in_addr = impl_->local_virtual_ipv4;
    impl_->SetError(0);
    return 0U;
  }

  // Xbox 360 XNetXnAddrToInAddr requires the session XNKID to be registered via XNetRegisterKey.
  if (!impl_->registered_keys.contains(XnKidToU64(kid))) {
    *out_in_addr = 0U;
    impl_->SetError(wsa_einval);
    return static_cast<std::uint32_t>(wsa_einval);
  }

  // Return existing mapping if this XNADDR (by MAC or LAN IP) is already registered.
  for (const auto& [vip, mapping] : impl_->inaddr_table) {
    if ((!IsZeroMac(xnaddr.ab_enet) && mapping.xnaddr.ab_enet == xnaddr.ab_enet) ||
        (xnaddr.ina != 0U && mapping.xnaddr.ina == xnaddr.ina)) {
      *out_in_addr = vip;
      impl_->SetError(0);
      return 0U;
    }
  }

  // Preserve valid 10.36.x.y virtual IPv4 addresses directly so loopback peers stay symmetric.
  std::uint32_t assigned_vip = 0U;
  if ((xnaddr.ina & virtual_subnet_mask) == virtual_subnet_prefix &&
      xnaddr.ina != impl_->local_virtual_ipv4 && !impl_->inaddr_table.contains(xnaddr.ina)) {
    assigned_vip = xnaddr.ina;
  } else {
    for (std::uint32_t attempt = 0U; attempt < 65000U; ++attempt) {
      const std::uint16_t host_id = impl_->next_virtual_host_id++;
      if ((host_id & 0xFFU) == 0U || (host_id & 0xFFU) == 0xFFU) {
        continue;
      }
      const std::uint32_t candidate = virtual_subnet_prefix | static_cast<std::uint32_t>(host_id);
      if (candidate != impl_->local_virtual_ipv4 && !impl_->inaddr_table.contains(candidate)) {
        assigned_vip = candidate;
        break;
      }
    }
  }

  if (assigned_vip == 0U) {
    impl_->SetError(wsa_enobufs);
    return static_cast<std::uint32_t>(wsa_enobufs);
  }

  impl_->inaddr_table[assigned_vip] = InAddrMapping{.xnaddr = xnaddr, .kid = kid};
  *out_in_addr = assigned_vip;
  impl_->SetError(0);
  return 0U;
}

std::uint32_t MacNetworkSystem::InAddrToXnAddr(std::uint32_t in_addr, XnAddr* out_xnaddr,
                                               XnKid* out_kid) const {
  std::shared_ptr<SystemLinkLoopbackBus> bus;
  {
    std::scoped_lock lock(impl_->state_mutex);
    if (in_addr == impl_->local_virtual_ipv4 || in_addr == inaddr_loopback) {
      if (out_xnaddr != nullptr) {
        *out_xnaddr = impl_->local_xnaddr;
      }
      if (out_kid != nullptr) {
        out_kid->fill(0U);
      }
      impl_->SetError(0);
      return 0U;
    }

    if (const auto it = impl_->inaddr_table.find(in_addr); it != impl_->inaddr_table.end()) {
      if (out_xnaddr != nullptr) {
        *out_xnaddr = it->second.xnaddr;
      }
      if (out_kid != nullptr) {
        *out_kid = it->second.kid;
      }
      impl_->SetError(0);
      return 0U;
    }

    for (const auto& [name, peer] : impl_->bonjour_peers) {
      (void)name;
      if (peer.virtual_ipv4 == in_addr) {
        if (out_xnaddr != nullptr) {
          *out_xnaddr = peer.xnaddr;
        }
        if (out_kid != nullptr) {
          out_kid->fill(0U);
        }
        impl_->SetError(0);
        return 0U;
      }
    }
    bus = impl_->peer_bus;
  }

  if (bus != nullptr) {
    for (const auto& peer : bus->impl().SnapshotPeers()) {
      if (peer.get() == impl_.get()) {
        continue;
      }
      std::scoped_lock plock(peer->state_mutex);
      if (peer->local_virtual_ipv4 == in_addr) {
        if (out_xnaddr != nullptr) {
          *out_xnaddr = peer->local_xnaddr;
        }
        if (out_kid != nullptr) {
          out_kid->fill(0U);
        }
        impl_->SetError(0);
        return 0U;
      }
    }
  }

  impl_->SetError(wsa_host_not_found);
  return static_cast<std::uint32_t>(wsa_host_not_found);
}

std::uint32_t MacNetworkSystem::UnregisterInAddr(std::uint32_t in_addr) {
  std::scoped_lock lock(impl_->state_mutex);
  impl_->inaddr_table.erase(in_addr);
  impl_->SetError(0);
  return 0U;
}

std::uint32_t MacNetworkSystem::GetConnectStatus(std::uint32_t in_addr) const noexcept {
  if (!impl_->initialized.load(std::memory_order_acquire) ||
      impl_->active_mode.load(std::memory_order_acquire) == NetworkMode::kOffline) {
    return xnet_connect_status_lost;
  }
  std::scoped_lock lock(impl_->state_mutex);
  if (in_addr == impl_->local_virtual_ipv4 || in_addr == inaddr_loopback ||
      impl_->inaddr_table.contains(in_addr)) {
    return xnet_connect_status_connected;
  }
  for (const auto& [name, peer] : impl_->bonjour_peers) {
    (void)name;
    if (peer.virtual_ipv4 == in_addr) {
      return xnet_connect_status_connected;
    }
  }
  return xnet_connect_status_idle;
}

std::uint32_t MacNetworkSystem::QosListen(const XnKid& kid, std::span<const std::uint8_t> data,
                                          std::uint32_t bits_per_sec, std::uint32_t flags) {
  const std::uint64_t key = XnKidToU64(kid);
  std::scoped_lock lock(impl_->state_mutex);
  if ((flags & xnet_qos_listen_release) != 0U) {
    impl_->qos_listeners.erase(key);
    if (impl_->service_published) {
      impl_->PublishBonjourServiceLocked(impl_->local_service_name, impl_->published_title_id,
                                         impl_->published_port);
    }
    impl_->SetError(0);
    return 0U;
  }
  QosEntry& entry = impl_->qos_listeners[key];
  if ((flags & xnet_qos_listen_enable) != 0U) {
    entry.enabled = true;
  }
  if ((flags & xnet_qos_listen_disable) != 0U) {
    entry.enabled = false;
  }
  if ((flags & xnet_qos_listen_set_data) != 0U) {
    entry.data.assign(data.begin(), data.end());
  }
  if ((flags & xnet_qos_listen_set_bits_per_sec) != 0U) {
    entry.bits_per_sec = bits_per_sec;
  }
  // If caller passed data with enable (common retail shortcut), also capture it when non-empty.
  if (!data.empty() && entry.data.empty() && (flags & xnet_qos_listen_enable) != 0U) {
    entry.data.assign(data.begin(), data.end());
  }
  if (bits_per_sec != 0U && entry.bits_per_sec == 0U) {
    entry.bits_per_sec = bits_per_sec;
  }
  if (impl_->service_published) {
    impl_->PublishBonjourServiceLocked(impl_->local_service_name, impl_->published_title_id,
                                       impl_->published_port);
  }
  impl_->SetError(0);
  return 0U;
}

std::uint32_t MacNetworkSystem::QosLookup(std::span<const XnAddr> targets,
                                          std::span<const XnKid> kids,
                                          std::span<const XnKey> /*keys*/, std::uint32_t /*flags*/,
                                          std::vector<QosProbeResult>* out_results) {
  if (out_results == nullptr) {
    impl_->SetError(wsa_efault);
    return static_cast<std::uint32_t>(wsa_efault);
  }
  out_results->clear();
  if (targets.empty()) {
    impl_->SetError(0);
    return 0U;
  }

  std::shared_ptr<SystemLinkLoopbackBus> bus;
  std::vector<SystemLinkPeer> lan_peers;
  std::vector<std::pair<std::uint32_t, InAddrMapping>> mapped_inaddrs;
  const bool enable_host_sockets = impl_->config.enable_host_sockets;
  const std::uint16_t default_port = impl_->syslink_port.load(std::memory_order_acquire);
  {
    std::scoped_lock lock(impl_->state_mutex);
    bus = impl_->peer_bus;
    for (const auto& [name, peer] : impl_->bonjour_peers) {
      (void)name;
      lan_peers.push_back(peer);
    }
    for (const auto& [vip, mapping] : impl_->inaddr_table) {
      mapped_inaddrs.emplace_back(vip, mapping);
    }
  }

  const auto bus_peers =
      (bus != nullptr) ? bus->impl().SnapshotPeers() : std::vector<std::shared_ptr<Impl>>{};

  out_results->reserve(targets.size());
  for (std::size_t i = 0U; i < targets.size(); ++i) {
    const XnAddr& target = targets[i];
    const XnKid kid = (i < kids.size()) ? kids[i] : XnKid{};

    QosProbeResult res{};
    res.probes_xmit = 4U;

    // 1. Check self & loopback peers on the bus for matching QoS listener.
    bool matched = false;
    QosEntry qos_data{};
    const auto check_peer = [&](const std::shared_ptr<Impl>& candidate) -> bool {
      bool addr_matches = false;
      {
        std::scoped_lock plock(candidate->state_mutex);
        addr_matches =
            (target.ina != 0U && candidate->local_virtual_ipv4 == target.ina) ||
            (!IsZeroMac(target.ab_enet) && candidate->local_xnaddr.ab_enet == target.ab_enet);
      }
      if (!addr_matches) {
        return false;
      }
      return candidate->LookupQosListener(kid, &qos_data);
    };

    if (check_peer(impl_)) {
      matched = true;
    } else {
      for (const auto& peer : bus_peers) {
        if (peer.get() != impl_.get() && check_peer(peer)) {
          matched = true;
          break;
        }
      }
    }

    if (matched) {
      res.flags =
          static_cast<std::uint8_t>(xnet_qos_flag_valid | xnet_qos_flag_available |
                                    (qos_data.data.empty() ? 0U : xnet_qos_flag_data_valid));
      res.probes_recv = 4U;
      res.data = std::move(qos_data.data);
      res.rtt_min_ms = 1U;
      res.rtt_med_ms = 1U;
      const std::uint32_t bps = (qos_data.bits_per_sec != 0U) ? qos_data.bits_per_sec : 10000000U;
      res.up_bits_per_sec = bps;
      res.down_bits_per_sec = bps;
    } else {
      // 2. Resolve LAN peer endpoint and perform lightweight cross-host UDP QoS probe.
      bool lan_found = false;
      std::uint32_t probe_host_ip = 0U;
      std::uint16_t probe_port = 0U;

      for (const SystemLinkPeer& lp : lan_peers) {
        if ((target.ina != 0U && lp.virtual_ipv4 == target.ina) ||
            (!IsZeroMac(target.ab_enet) && lp.xnaddr.ab_enet == target.ab_enet)) {
          lan_found = true;
          const std::uint32_t parsed = ParseIpv4Address(lp.host_address);
          if (parsed != inaddr_any && parsed != inaddr_none && !IsVirtualSubnetIpv4(parsed)) {
            probe_host_ip = parsed;
          }
          probe_port =
              (lp.qos_port != 0U) ? lp.qos_port : ((lp.port != 0U) ? lp.port : default_port);
          break;
        }
      }

      if (probe_host_ip == 0U) {
        for (const auto& [vip, mapping] : mapped_inaddrs) {
          if ((target.ina != 0U && vip == target.ina) ||
              (!IsZeroMac(target.ab_enet) && mapping.xnaddr.ab_enet == target.ab_enet)) {
            if (mapping.xnaddr.ina != inaddr_any && mapping.xnaddr.ina != inaddr_none &&
                !IsVirtualSubnetIpv4(mapping.xnaddr.ina)) {
              probe_host_ip = mapping.xnaddr.ina;
              probe_port = default_port;
            }
            break;
          }
        }
      }

      if (probe_host_ip == 0U && target.ina != inaddr_any && target.ina != inaddr_none &&
          !IsVirtualSubnetIpv4(target.ina) && !IsBroadcastIpv4(target.ina)) {
        probe_host_ip = target.ina;
        probe_port = default_port;
      }

      bool udp_probed = false;
      bool sandbox_blocked = false;
      if (enable_host_sockets && probe_host_ip != 0U && probe_port != 0U) {
        const int pfd = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        if (pfd >= 0) {
          const int flags = ::fcntl(pfd, F_GETFL, 0);
          if (flags >= 0) {
            const auto nb = static_cast<int>(static_cast<unsigned int>(flags) |
                                             static_cast<unsigned int>(O_NONBLOCK));
            (void)::fcntl(pfd, F_SETFL, nb);
          }
          const int no_sigpipe = 1;
          (void)::setsockopt(pfd, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, sizeof(no_sigpipe));

          std::array<std::uint8_t, qos_probe_padded_request_bytes> req{};
          std::memcpy(req.data(), qos_probe_magic.data(), qos_probe_magic.size());
          req[8] = qos_probe_op_request;
          const std::uint32_t nonce = ::arc4random();
          std::memcpy(req.data() + 12U, &nonce, sizeof(nonce));
          std::memcpy(req.data() + 16U, kid.data(), kid.size());

          const SocketAddress dst_addr{
              .family = static_cast<std::uint16_t>(af_inet),
              .port = probe_port,
              .ipv4 = probe_host_ip,
          };
          const struct sockaddr_in dst_sin = ToHostSockAddr(dst_addr);

          std::vector<std::uint8_t> rx_buf(qos_probe_response_header_bytes +
                                           qos_probe_max_payload_bytes);
          for (int attempt = 0; attempt < 2 && !udp_probed; ++attempt) {
            const auto t0 = std::chrono::steady_clock::now();
            const ssize_t sent =
                ::sendto(pfd, req.data(), req.size(), 0,
                         reinterpret_cast<const struct sockaddr*>(&dst_sin), sizeof(dst_sin));
            if (sent < 0) {
              if (errno == EPERM || errno == EACCES) {
                sandbox_blocked = true;
              }
              break;
            }

            const auto deadline = t0 + std::chrono::milliseconds(60);
            while (std::chrono::steady_clock::now() < deadline) {
              const auto rem_ms = std::max<int>(
                  1, static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                          deadline - std::chrono::steady_clock::now())
                                          .count()));
              struct pollfd wait_pfd{};
              wait_pfd.fd = pfd;
              wait_pfd.events = POLLIN;
              const int prc = ::poll(&wait_pfd, 1, rem_ms);
              if (prc < 0 && errno == EINTR) {
                continue;
              }
              if (prc <= 0) {
                break;
              }
              struct sockaddr_in rx_sin{};
              socklen_t rx_len = sizeof(rx_sin);
              const ssize_t n = ::recvfrom(pfd, rx_buf.data(), rx_buf.size(), MSG_DONTWAIT,
                                           reinterpret_cast<struct sockaddr*>(&rx_sin), &rx_len);
              if (std::cmp_less(n, qos_probe_response_header_bytes)) {
                continue;
              }
              if (ntohl(rx_sin.sin_addr.s_addr) != probe_host_ip) {
                continue;
              }
              if (!std::equal(qos_probe_magic.begin(), qos_probe_magic.end(), rx_buf.begin()) ||
                  rx_buf[8] != qos_probe_op_response) {
                continue;
              }
              std::uint32_t rx_nonce = 0U;
              std::memcpy(&rx_nonce, rx_buf.data() + 12U, sizeof(rx_nonce));
              if (rx_nonce != nonce) {
                continue;
              }
              if (std::memcmp(rx_buf.data() + 16U, kid.data(), kid.size()) != 0) {
                continue;
              }
              const auto t1 = std::chrono::steady_clock::now();
              const auto elapsed_ms =
                  std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
              const auto rtt_ms =
                  static_cast<std::uint16_t>(std::clamp<long long>(elapsed_ms, 1LL, 60000LL));
              const std::uint8_t resp_flags = rx_buf[9];
              const std::size_t cb_data = (static_cast<std::size_t>(rx_buf[10]) << 8U) |
                                          static_cast<std::size_t>(rx_buf[11]);
              const std::uint32_t bps = (static_cast<std::uint32_t>(rx_buf[24]) << 24U) |
                                        (static_cast<std::uint32_t>(rx_buf[25]) << 16U) |
                                        (static_cast<std::uint32_t>(rx_buf[26]) << 8U) |
                                        static_cast<std::uint32_t>(rx_buf[27]);
              const std::size_t avail_payload = std::min<std::size_t>(
                  cb_data, static_cast<std::size_t>(n) - qos_probe_response_header_bytes);

              res.flags = resp_flags;
              if ((resp_flags & xnet_qos_flag_available) != 0U) {
                res.probes_recv = res.probes_xmit;
                res.rtt_min_ms = rtt_ms;
                res.rtt_med_ms = rtt_ms;
                res.up_bits_per_sec = (bps != 0U) ? bps : 10000000U;
                res.down_bits_per_sec = res.up_bits_per_sec;
                if (avail_payload > 0U) {
                  res.data.assign(
                      rx_buf.begin() + static_cast<std::ptrdiff_t>(qos_probe_response_header_bytes),
                      rx_buf.begin() + static_cast<std::ptrdiff_t>(qos_probe_response_header_bytes +
                                                                   avail_payload));
                  res.flags = static_cast<std::uint8_t>(res.flags | xnet_qos_flag_data_valid);
                }
              } else {
                res.probes_recv = 0U;
              }
              udp_probed = true;
              break;
            }
          }
          (void)::close(pfd);
        } else {
          sandbox_blocked = (errno == EPERM || errno == EACCES);
        }
      }

      if (!udp_probed) {
        if (lan_found && (!enable_host_sockets || sandbox_blocked)) {
          res.flags = static_cast<std::uint8_t>(xnet_qos_flag_valid | xnet_qos_flag_available);
          res.probes_recv = 4U;
          res.rtt_min_ms = 2U;
          res.rtt_med_ms = 2U;
          res.up_bits_per_sec = 10000000U;
          res.down_bits_per_sec = 10000000U;
        } else {
          res.flags = xnet_qos_flag_valid;
          res.probes_recv = 0U;
        }
      }
    }
    out_results->push_back(std::move(res));
  }

  impl_->SetError(0);
  return 0U;
}

std::vector<SystemLinkPeer> MacNetworkSystem::DiscoverSystemLinkPeers() const {
  if (!impl_->initialized.load(std::memory_order_acquire) ||
      impl_->active_mode.load(std::memory_order_acquire) == NetworkMode::kOffline) {
    return {};
  }

  std::vector<SystemLinkPeer> out;
  std::shared_ptr<SystemLinkLoopbackBus> bus;
  {
    std::scoped_lock lock(impl_->state_mutex);
    bus = impl_->peer_bus;
    out.reserve(impl_->bonjour_peers.size() + 4U);
    for (const auto& [name, peer] : impl_->bonjour_peers) {
      (void)name;
      out.push_back(peer);
    }
  }

  if (bus != nullptr) {
    for (const auto& peer : bus->impl().SnapshotPeers()) {
      if (peer.get() == impl_.get()) {
        continue;
      }
      std::scoped_lock plock(peer->state_mutex);
      if (peer->initialized.load(std::memory_order_acquire) && peer->service_published) {
        out.push_back(peer->BuildLocalPeerDescriptorLocked());
      }
    }
  }

  std::ranges::sort(out, [](const SystemLinkPeer& a, const SystemLinkPeer& b) {
    if (a.virtual_ipv4 != b.virtual_ipv4) {
      return a.virtual_ipv4 < b.virtual_ipv4;
    }
    return a.service_name < b.service_name;
  });
  return out;
}

bool MacNetworkSystem::PublishSystemLinkService(std::string_view service_name,
                                                std::uint32_t title_id, std::uint16_t port) {
  if (!impl_->initialized.load(std::memory_order_acquire) ||
      impl_->active_mode.load(std::memory_order_acquire) == NetworkMode::kOffline) {
    return false;
  }

  std::shared_ptr<SystemLinkLoopbackBus> bus;
  {
    std::scoped_lock lock(impl_->state_mutex);
    if (!service_name.empty()) {
      impl_->local_service_name = std::string(service_name);
    }
    if (title_id != 0U || !impl_->service_published) {
      impl_->published_title_id = title_id;
    }
    if (port != 0U && port < ephemeral_port_base) {
      impl_->published_port = port;
      impl_->published_port_pinned = (port == default_system_link_port ||
                                      port == impl_->syslink_port.load(std::memory_order_acquire));
    } else if (impl_->published_port == 0U) {
      impl_->published_port = impl_->syslink_port.load(std::memory_order_acquire);
    }
    impl_->service_published = true;
    bus = impl_->peer_bus;
    if (impl_->bonjour_enabled.load(std::memory_order_acquire) &&
        impl_->config.enable_host_sockets) {
      impl_->PublishBonjourServiceLocked(impl_->local_service_name, impl_->published_title_id,
                                         impl_->published_port);
    }
  }

  if (bus != nullptr) {
    bus->impl().RegisterPeer(impl_);
  }
  return true;
}

// ============================================================================
// Optional User-Configured REST Matchmaking Hook
// ============================================================================

void MacNetworkSystem::SetRestEndpoint(std::string_view endpoint_url) {
  std::scoped_lock lock(impl_->state_mutex);
  impl_->rest_endpoint = std::string(endpoint_url);
  impl_->rest_configured.store(IsValidRestUrl(impl_->rest_endpoint), std::memory_order_release);
}

std::string MacNetworkSystem::RestEndpoint() const {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->rest_endpoint;
}

bool MacNetworkSystem::IsRestConfigured() const noexcept {
  return impl_->rest_configured.load(std::memory_order_acquire);
}

bool IsValidBonjourLanIpv4(std::uint32_t ipv4) noexcept {
  return ipv4 != inaddr_any && ipv4 != inaddr_none && ((ipv4 >> 24U) != 127U) &&
         !IsVirtualSubnetIpv4(ipv4) && !IsBroadcastIpv4(ipv4);
}

bool ShouldAcceptLanInterfaceForSystemLink(std::string_view if_name, unsigned int if_flags,
                                           std::uint32_t ipv4) noexcept {
  if ((if_flags & static_cast<unsigned int>(IFF_UP)) == 0U ||
      (if_flags & static_cast<unsigned int>(IFF_RUNNING)) == 0U ||
      (if_flags & static_cast<unsigned int>(IFF_LOOPBACK)) != 0U ||
      (if_flags & static_cast<unsigned int>(IFF_POINTOPOINT)) != 0U) {
    return false;
  }
  if (IsExcludedLanIfPrefix(if_name)) {
    return false;
  }
  return IsValidBonjourLanIpv4(ipv4);
}

}  // namespace xello::net
