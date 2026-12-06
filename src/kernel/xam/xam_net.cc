// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xam.h"
#include "xello/kernel/xevent.h"
#include "xello/net/network_system.h"

#include "xam_internal.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xello::kernel::xam {

namespace {

constexpr std::uint32_t max_guest_fd_set = 64U;
constexpr std::size_t max_guest_io_bytes = 1024U * 1024U;
constexpr std::size_t max_guest_opt_bytes = 256U;
constexpr std::uint32_t max_qos_targets = 64U;

// Xbox 360 SOCKADDR_IN (16 bytes, big-endian family/port/addr).
struct GuestSockAddrIn {
  base::be<std::uint16_t> sin_family;
  base::be<std::uint16_t> sin_port;
  base::be<std::uint32_t> sin_addr;
  std::uint8_t sin_zero[8];
};
static_assert(sizeof(GuestSockAddrIn) == 16U);
static_assert(std::is_standard_layout_v<GuestSockAddrIn>);
static_assert(std::is_trivially_copyable_v<GuestSockAddrIn>);

// Xbox 360 TIMEVAL (8 bytes).
struct GuestTimeval {
  base::be<std::int32_t> tv_sec;
  base::be<std::int32_t> tv_usec;
};
static_assert(sizeof(GuestTimeval) == 8U);

// Xbox 360 WSABUF (8 bytes).
struct GuestWsaBuf {
  base::be<std::uint32_t> len;
  base::be<std::uint32_t> buf_ptr;
};
static_assert(sizeof(GuestWsaBuf) == 8U);
static_assert(std::is_standard_layout_v<GuestWsaBuf>);
static_assert(std::is_trivially_copyable_v<GuestWsaBuf>);

// Xbox 360 WSAOVERLAPPED (20 bytes / 0x14).
struct GuestWsaOverlapped {
  base::be<std::uint32_t> internal;       // 0x00: 0 on completion, wsa_io_pending, or WSA error
  base::be<std::uint32_t> internal_high;  // 0x04: bytes transferred
  base::be<std::uint32_t> offset;         // 0x08: message flags / offset
  base::be<std::uint32_t> offset_high;    // 0x0C: reserved
  base::be<std::uint32_t> h_event;        // 0x10: optional WSAEVENT handle (low bit masked)
};
static_assert(sizeof(GuestWsaOverlapped) == 20U);
static_assert(std::is_standard_layout_v<GuestWsaOverlapped>);
static_assert(std::is_trivially_copyable_v<GuestWsaOverlapped>);

// Xbox 360 XNQOSINFO (24 bytes / 0x18).
struct GuestXnQosInfo {
  std::uint8_t flags;
  std::uint8_t reserved;
  base::be<std::uint16_t> probes_xmit;
  base::be<std::uint16_t> probes_recv;
  base::be<std::uint16_t> cb_data;
  base::be<std::uint32_t> pb_data;
  base::be<std::uint16_t> rtt_min_ms;
  base::be<std::uint16_t> rtt_med_ms;
  base::be<std::uint32_t> up_bits_per_sec;
  base::be<std::uint32_t> down_bits_per_sec;
};
static_assert(sizeof(GuestXnQosInfo) == 0x18U);
static_assert(std::is_standard_layout_v<GuestXnQosInfo>);
static_assert(std::is_trivially_copyable_v<GuestXnQosInfo>);

// Xbox 360 XNQOS fixed header (8 bytes; offline empty alloc uses 16 bytes for backward parity).
struct GuestXnQosHeader {
  base::be<std::uint32_t> probes_count;
  base::be<std::uint32_t> probes_pending;
};
static_assert(sizeof(GuestXnQosHeader) == 8U);

// Xbox 360 XNDNS (40 bytes / 0x28): DNS lookup status + up to 8 resolved IPv4 addresses.
struct GuestXnDns {
  base::be<std::int32_t> status;
  base::be<std::uint32_t> cina;
  base::be<std::uint32_t> aina[8];
};
static_assert(sizeof(GuestXnDns) == 0x28U);
static_assert(std::is_standard_layout_v<GuestXnDns>);
static_assert(std::is_trivially_copyable_v<GuestXnDns>);

void SyncLastError(KernelState& ks, std::int32_t err) noexcept {
  if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
    cur->set_wsa_last_error(err);
  }
  GetXamState(ks).set_wsa_last_error(err);
}

[[nodiscard]] GuestXnAddr ToGuestXnAddr(const net::XnAddr& src) noexcept {
  GuestXnAddr dst{};
  dst.ina = src.ina;
  dst.ina_online = src.ina_online;
  dst.port_online = src.port_online;
  std::memcpy(dst.ab_enet, src.ab_enet.data(), sizeof(dst.ab_enet));
  std::memcpy(dst.ab_online, src.ab_online.data(), sizeof(dst.ab_online));
  return dst;
}

[[nodiscard]] net::XnAddr FromGuestXnAddr(const GuestXnAddr& src) noexcept {
  net::XnAddr dst{};
  dst.ina = src.ina.Value();
  dst.ina_online = src.ina_online.Value();
  dst.port_online = src.port_online.Value();
  std::memcpy(dst.ab_enet.data(), src.ab_enet, sizeof(src.ab_enet));
  std::memcpy(dst.ab_online.data(), src.ab_online, sizeof(src.ab_online));
  return dst;
}

[[nodiscard]] GuestXnAddr MakeDefaultOfflineGuestXnAddr() noexcept {
  GuestXnAddr addr{};
  addr.ina = net::inaddr_loopback;
  addr.ina_online = 0U;
  addr.port_online = 0U;
  addr.ab_enet[0] = 0x00U;
  addr.ab_enet[1] = 0x50U;
  addr.ab_enet[2] = 0xF2U;
  addr.ab_enet[3] = 0x58U;
  addr.ab_enet[4] = 0x4DU;
  addr.ab_enet[5] = 0x01U;
  return addr;
}

[[nodiscard]] bool ReadGuestSockAddr(const memory::Memory& mem, std::uint32_t guest_ptr,
                                     std::int32_t addr_len, net::SocketAddress* out_addr) {
  if (guest_ptr == 0U || std::cmp_less(addr_len, sizeof(GuestSockAddrIn)) || out_addr == nullptr ||
      !mem.IsInitialized()) {
    return false;
  }
  GuestSockAddrIn sa{};
  mem.CopyFromGuest(&sa, guest_ptr, sizeof(sa));
  out_addr->family = sa.sin_family.Value();
  out_addr->port = sa.sin_port.Value();
  out_addr->ipv4 = sa.sin_addr.Value();
  return true;
}

void WriteGuestSockAddr(memory::Memory& mem, std::uint32_t guest_ptr, std::uint32_t len_ptr,
                        const net::SocketAddress& addr) {
  if (guest_ptr == 0U || !mem.IsInitialized()) {
    return;
  }
  std::uint32_t avail = sizeof(GuestSockAddrIn);
  if (len_ptr != 0U) {
    avail = mem.Read<std::uint32_t>(len_ptr);
    mem.Write<std::uint32_t>(len_ptr, static_cast<std::uint32_t>(sizeof(GuestSockAddrIn)));
  }
  GuestSockAddrIn sa{};
  sa.sin_family = addr.family;
  sa.sin_port = addr.port;
  sa.sin_addr = addr.ipv4;
  const std::size_t copy_bytes = std::min<std::size_t>(avail, sizeof(sa));
  if (copy_bytes > 0U) {
    mem.CopyToGuest(guest_ptr, &sa, copy_bytes);
  }
}

void ReadGuestFdSet(const memory::Memory& mem, std::uint32_t fd_set_ptr, net::SelectFdSet* out) {
  out->sockets.clear();
  if (fd_set_ptr == 0U || !mem.IsInitialized()) {
    return;
  }
  const std::uint32_t count = std::min(mem.Read<std::uint32_t>(fd_set_ptr), max_guest_fd_set);
  out->sockets.reserve(count);
  for (std::uint32_t i = 0U; i < count; ++i) {
    out->sockets.push_back(mem.Read<std::uint32_t>(fd_set_ptr + 4U + (i * 4U)));
  }
}

void WriteGuestFdSet(memory::Memory& mem, std::uint32_t fd_set_ptr, const net::SelectFdSet& set) {
  if (fd_set_ptr == 0U || !mem.IsInitialized()) {
    return;
  }
  const std::uint32_t count =
      std::min<std::uint32_t>(static_cast<std::uint32_t>(set.sockets.size()), max_guest_fd_set);
  mem.Write<std::uint32_t>(fd_set_ptr, count);
  for (std::uint32_t i = 0U; i < count; ++i) {
    mem.Write<std::uint32_t>(fd_set_ptr + 4U + (i * 4U), set.sockets[i]);
  }
}

struct GuestBufferSegment {
  std::uint32_t ptr = 0U;
  std::uint32_t len = 0U;
};

struct PendingOverlappedRecvOp {
  std::vector<GuestBufferSegment> segments;
  std::size_t total_capacity = 0U;
  std::int32_t flags = 0;
  std::uint32_t from_ptr = 0U;
  std::uint32_t fromlen_ptr = 0U;
  std::uint32_t overlapped_ptr = 0U;
  ObjectRef<XEvent> event;
};

struct PendingOverlappedSendOp {
  std::vector<std::uint8_t> payload;
  std::int32_t flags = 0;
  bool has_to = false;
  net::SocketAddress to_addr{};
  std::uint32_t overlapped_ptr = 0U;
  ObjectRef<XEvent> event;
};

struct SocketAsyncEntry {
  ObjectRef<XEvent> select_event;
  std::uint32_t select_mask = 0U;
  std::deque<PendingOverlappedRecvOp> pending_recvs;
  std::deque<PendingOverlappedSendOp> pending_sends;
};

struct WsaAsyncHubState : public std::enable_shared_from_this<WsaAsyncHubState> {
  std::mutex mutex;
  std::condition_variable cv;
  KernelState* ks = nullptr;
  bool alive = true;
  std::unordered_map<std::uint32_t, SocketAsyncEntry> sockets;

  explicit WsaAsyncHubState(KernelState* kernel_state) noexcept : ks(kernel_state) {}

  static void WriteOverlappedCompletion(memory::Memory& mem, std::uint32_t overlapped_ptr,
                                        std::uint32_t status, std::uint32_t bytes_transferred,
                                        std::uint32_t msg_flags = 0U) {
    if (overlapped_ptr == 0U ||
        !detail::IsGuestRangeAccessible(mem, overlapped_ptr, sizeof(GuestWsaOverlapped), true)) {
      return;
    }
    GuestWsaOverlapped ov{};
    mem.CopyFromGuest(&ov, overlapped_ptr, sizeof(ov));
    ov.internal = status;
    ov.internal_high = bytes_transferred;
    ov.offset = msg_flags;
    mem.CopyToGuest(overlapped_ptr, &ov, sizeof(ov));
  }

  static void ScatterToGuestBuffers(memory::Memory& mem,
                                    std::span<const GuestBufferSegment> segments,
                                    std::span<const std::uint8_t> data) {
    std::size_t copied = 0U;
    for (const GuestBufferSegment& seg : segments) {
      if (copied >= data.size()) {
        break;
      }
      if (seg.len == 0U || seg.ptr == 0U) {
        continue;
      }
      const std::size_t chunk = std::min<std::size_t>(seg.len, data.size() - copied);
      if (detail::IsGuestRangeAccessible(mem, seg.ptr, chunk, true)) {
        mem.CopyToGuest(seg.ptr, data.data() + copied, chunk);
      }
      copied += chunk;
    }
  }

  [[nodiscard]] static std::uint32_t ComputeCombinedMaskLocked(
      const SocketAsyncEntry& entry) noexcept {
    std::uint32_t mask = entry.select_mask;
    if (!entry.pending_recvs.empty()) {
      mask |= net::fd_read_event | net::fd_close_event;
    }
    if (!entry.pending_sends.empty()) {
      mask |= net::fd_write_event | net::fd_connect_event | net::fd_close_event;
    }
    return mask;
  }

  void RefreshCallbackRegistration(std::uint32_t sock) {
    net::INetworkSystem* net = nullptr;
    std::uint32_t mask = 0U;
    {
      std::scoped_lock lock(mutex);
      if (!alive || ks == nullptr || ks->IsShuttingDown()) {
        return;
      }
      net = ks->network_system();
      if (const auto it = sockets.find(sock); it != sockets.end()) {
        mask = ComputeCombinedMaskLocked(it->second);
        if (mask == 0U) {
          sockets.erase(it);
        }
      }
    }
    if (net == nullptr) {
      return;
    }
    if (mask == 0U) {
      (void)net->RegisterSocketEventCallback(sock, 0U, {});
      return;
    }
    std::weak_ptr<WsaAsyncHubState> weak_self = weak_from_this();
    (void)net->RegisterSocketEventCallback(sock, mask,
                                           [weak_self](std::uint32_t s, std::uint32_t events) {
                                             if (auto self = weak_self.lock(); self != nullptr) {
                                               self->OnSocketEvent(s, events);
                                             }
                                           });
  }

  void OnSocketEvent(std::uint32_t sock, std::uint32_t events) {
    ObjectRef<XEvent> select_to_signal;
    std::vector<ObjectRef<XEvent>> completed_events;
    bool need_rearm = false;
    {
      std::scoped_lock lock(mutex);
      if (!alive || ks == nullptr || ks->IsShuttingDown() || ks->memory() == nullptr ||
          !ks->memory()->IsInitialized() || ks->network_system() == nullptr) {
        return;
      }
      net::INetworkSystem* net = ks->network_system();
      memory::Memory& mem = *ks->memory();
      const auto it = sockets.find(sock);
      if (it == sockets.end()) {
        return;
      }
      SocketAsyncEntry& entry = it->second;
      if (entry.select_event && (events & entry.select_mask) != 0U) {
        select_to_signal = entry.select_event;
      }

      if ((events & (net::fd_read_event | net::fd_close_event)) != 0U) {
        while (!entry.pending_recvs.empty()) {
          net::SelectFdSet rset{.sockets = {sock}};
          if (net->Select(&rset, nullptr, nullptr, 0) <= 0) {
            break;
          }
          PendingOverlappedRecvOp op = std::move(entry.pending_recvs.front());
          entry.pending_recvs.pop_front();

          std::vector<std::uint8_t> rx_buf(op.total_capacity);
          net::SocketAddress from_addr{};
          const std::int32_t rc =
              net->RecvFrom(sock, rx_buf, op.flags, (op.from_ptr != 0U) ? &from_addr : nullptr);
          if (rc >= 0) {
            if (rc > 0) {
              ScatterToGuestBuffers(
                  mem, op.segments,
                  std::span<const std::uint8_t>(rx_buf.data(), static_cast<std::size_t>(rc)));
            }
            if (op.from_ptr != 0U &&
                detail::IsGuestRangeAccessible(mem, op.from_ptr, sizeof(GuestSockAddrIn), true)) {
              WriteGuestSockAddr(mem, op.from_ptr, op.fromlen_ptr, from_addr);
            }
            WriteOverlappedCompletion(mem, op.overlapped_ptr, 0U, static_cast<std::uint32_t>(rc));
          } else {
            const std::int32_t err = net->GetLastError();
            if (err == net::wsa_ewouldblock) {
              entry.pending_recvs.push_front(std::move(op));
              break;
            }
            WriteOverlappedCompletion(mem, op.overlapped_ptr,
                                      static_cast<std::uint32_t>(err != 0 ? err : net::wsa_eintr),
                                      0U);
          }
          if (op.event) {
            completed_events.push_back(std::move(op.event));
          }
          need_rearm = true;
        }
      }

      if ((events & (net::fd_write_event | net::fd_connect_event | net::fd_close_event)) != 0U) {
        while (!entry.pending_sends.empty()) {
          PendingOverlappedSendOp& front = entry.pending_sends.front();
          const std::int32_t rc = front.has_to
                                      ? net->SendTo(sock, front.payload, front.flags, front.to_addr)
                                      : net->Send(sock, front.payload, front.flags);
          if (rc >= 0) {
            WriteOverlappedCompletion(mem, front.overlapped_ptr, 0U,
                                      static_cast<std::uint32_t>(rc));
            if (front.event) {
              completed_events.push_back(std::move(front.event));
            }
            entry.pending_sends.pop_front();
            need_rearm = true;
          } else {
            const std::int32_t err = net->GetLastError();
            if (err == net::wsa_ewouldblock) {
              break;
            }
            WriteOverlappedCompletion(mem, front.overlapped_ptr,
                                      static_cast<std::uint32_t>(err != 0 ? err : net::wsa_eintr),
                                      0U);
            if (front.event) {
              completed_events.push_back(std::move(front.event));
            }
            entry.pending_sends.pop_front();
            need_rearm = true;
          }
        }
      }
    }

    if (select_to_signal) {
      (void)select_to_signal->Set();
    }
    for (const auto& ev : completed_events) {
      if (ev) {
        (void)ev->Set();
      }
    }
    if (!completed_events.empty() || need_rearm) {
      cv.notify_all();
    }
  }

  void CancelSocket(std::uint32_t sock) {
    std::vector<ObjectRef<XEvent>> events_to_signal;
    {
      std::scoped_lock lock(mutex);
      const auto it = sockets.find(sock);
      if (it == sockets.end()) {
        return;
      }
      if (alive && ks != nullptr && !ks->IsShuttingDown() && ks->memory() != nullptr &&
          ks->memory()->IsInitialized()) {
        memory::Memory& mem = *ks->memory();
        for (auto& rx : it->second.pending_recvs) {
          WriteOverlappedCompletion(mem, rx.overlapped_ptr,
                                    static_cast<std::uint32_t>(net::wsa_eintr), 0U);
          if (rx.event) {
            events_to_signal.push_back(std::move(rx.event));
          }
        }
        for (auto& tx : it->second.pending_sends) {
          WriteOverlappedCompletion(mem, tx.overlapped_ptr,
                                    static_cast<std::uint32_t>(net::wsa_eintr), 0U);
          if (tx.event) {
            events_to_signal.push_back(std::move(tx.event));
          }
        }
      }
      sockets.erase(it);
    }
    for (const auto& ev : events_to_signal) {
      if (ev) {
        (void)ev->Set();
      }
    }
    cv.notify_all();
  }

  void Shutdown() {
    {
      std::scoped_lock lock(mutex);
      alive = false;
      sockets.clear();
      ks = nullptr;
    }
    cv.notify_all();
  }
};

// Sentinel key registered in KernelState::object_table() via RegisterGuestObject (disjoint from
// xam_state_anchor_key = 0xFFFFFFFCU) so WsaAsyncHubState is automatically torn down during
// KernelState::Shutdown() without consuming a guest ObjectTable handle slot.
constexpr std::uint32_t wsa_async_hub_anchor_key = 0xFFFFFFF8U;

std::mutex& WsaAsyncHubsMutex() noexcept {
  static std::mutex m;
  return m;
}

std::unordered_map<const KernelState*, std::weak_ptr<WsaAsyncHubState>>& WsaAsyncHubs() noexcept {
  static std::unordered_map<const KernelState*, std::weak_ptr<WsaAsyncHubState>> map;
  return map;
}

class WsaAsyncLifetimeObject final : public XObject {
 public:
  static constexpr ObjectType object_type = ObjectType::kUndefined;

  WsaAsyncLifetimeObject(KernelState* ks, std::shared_ptr<WsaAsyncHubState> state) noexcept
      : XObject(ks, object_type), state_(std::move(state)) {}

  ~WsaAsyncLifetimeObject() override {
    if (state_ != nullptr) {
      state_->Shutdown();
    }
    if (kernel_state_ != nullptr) {
      std::scoped_lock lock(WsaAsyncHubsMutex());
      if (const auto it = WsaAsyncHubs().find(kernel_state_); it != WsaAsyncHubs().end()) {
        const auto existing = it->second.lock();
        if (existing == nullptr || existing == state_) {
          WsaAsyncHubs().erase(it);
        }
      }
    }
  }

  [[nodiscard]] bool IsWaitable() const noexcept override { return false; }

 protected:
  void OnAllHandlesClosed() override {
    if (state_ != nullptr) {
      state_->Shutdown();
    }
  }

 private:
  std::shared_ptr<WsaAsyncHubState> state_;
};

[[nodiscard]] std::shared_ptr<WsaAsyncHubState> FindExistingWsaAsyncHub(KernelState& ks) {
  std::scoped_lock lock(WsaAsyncHubsMutex());
  if (const auto it = WsaAsyncHubs().find(&ks); it != WsaAsyncHubs().end()) {
    if (auto existing = it->second.lock(); existing != nullptr && existing->alive) {
      return existing;
    }
  }
  return {};
}

[[nodiscard]] std::shared_ptr<WsaAsyncHubState> GetOrCreateWsaAsyncHub(KernelState& ks) {
  std::shared_ptr<WsaAsyncHubState> hub;
  {
    std::scoped_lock lock(WsaAsyncHubsMutex());
    if (const auto it = WsaAsyncHubs().find(&ks); it != WsaAsyncHubs().end()) {
      if (auto existing = it->second.lock(); existing != nullptr && existing->alive) {
        return existing;
      }
    }
    hub = std::make_shared<WsaAsyncHubState>(&ks);
    WsaAsyncHubs()[&ks] = hub;
  }
  auto lifetime_obj = MakeObject<WsaAsyncLifetimeObject>(&ks, hub);
  ks.object_table().RegisterGuestObject(wsa_async_hub_anchor_key, lifetime_obj.Get());
  return hub;
}

[[nodiscard]] bool ReadAndValidateWsaBuffers(const memory::Memory& mem, std::uint32_t buffers_ptr,
                                             std::uint32_t buffer_count, bool require_write,
                                             std::vector<GuestBufferSegment>* out_segments,
                                             std::size_t* out_total_bytes) {
  if (out_segments == nullptr || out_total_bytes == nullptr || buffers_ptr == 0U ||
      buffer_count == 0U || buffer_count > 64U) {
    return false;
  }
  const std::size_t table_bytes = static_cast<std::size_t>(buffer_count) * sizeof(GuestWsaBuf);
  if (!detail::IsGuestRangeAccessible(mem, buffers_ptr, table_bytes, /*require_write=*/false)) {
    return false;
  }
  out_segments->clear();
  out_segments->reserve(buffer_count);
  std::size_t total = 0U;
  for (std::uint32_t i = 0U; i < buffer_count; ++i) {
    GuestWsaBuf wb{};
    mem.CopyFromGuest(&wb, buffers_ptr + (i * static_cast<std::uint32_t>(sizeof(GuestWsaBuf))),
                      sizeof(wb));
    const std::uint32_t seg_len = wb.len.Value();
    const std::uint32_t seg_ptr = wb.buf_ptr.Value();
    if (seg_len > 0U) {
      if (seg_ptr == 0U || !detail::IsGuestRangeAccessible(mem, seg_ptr, seg_len, require_write)) {
        return false;
      }
    }
    const std::size_t room = (total < max_guest_io_bytes) ? (max_guest_io_bytes - total) : 0U;
    const auto clamped_len = static_cast<std::uint32_t>(std::min<std::size_t>(seg_len, room));
    out_segments->push_back(GuestBufferSegment{.ptr = seg_ptr, .len = clamped_len});
    total += clamped_len;
  }
  *out_total_bytes = total;
  return true;
}

// ============================================================================
// Winsock / BSD Socket Ordinals (0x0001..0x0020)
// ============================================================================

// Ordinal 0x0001 (1): NetDll_WSAStartup(caller, version_req, wsa_data_ptr)
void NetDll_WSAStartup_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const auto version_req = static_cast<std::uint16_t>(ArgU32(ctx, 1U) & 0xFFFFU);
  const std::uint32_t wsa_data_ptr = ArgGuestAddr(ctx, 2U);
  const net::INetworkSystem* net = ks.network_system();
  const bool online_mode = (net != nullptr && net->mode() != net::NetworkMode::kOffline);

  if (wsa_data_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    GuestWsaData data{};
    data.version = (version_req != 0U) ? version_req : 0x0202U;
    data.high_version = 0x0202U;
    const char* desc = online_mode ? "Xello System Link Winsock 2.2" : "Xello Offline Winsock 2.2";
    const char* status = online_mode ? "System Link" : "Offline";
    std::memcpy(data.description, desc, std::strlen(desc) + 1U);
    std::memcpy(data.system_status, status, std::strlen(status) + 1U);
    data.max_sockets = online_mode ? 64U : 0U;
    data.max_udp_dg = online_mode ? 1472U : 0U;
    data.vendor_info_ptr = 0U;
    ks.memory()->CopyToGuest(wsa_data_ptr, &data, sizeof(data));
  }

  XamState& xam = GetXamState(ks);
  (void)xam.IncrementWsaRefCount();
  SyncLastError(ks, 0);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0002 (2): NetDll_WSACleanup(caller)
void NetDll_WSACleanup_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  XamState& xam = GetXamState(ks);
  (void)xam.DecrementWsaRefCount();
  SyncLastError(ks, 0);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0003 (3): NetDll_socket(caller, af, type, protocol)
void NetDll_socket_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::int32_t af = ArgS32(ctx, 1U);
  const std::int32_t type = ArgS32(ctx, 2U);
  const std::int32_t protocol = ArgS32(ctx, 3U);

  if (net::INetworkSystem* net = ks.network_system(); net != nullptr) {
    const std::uint32_t sock = net->Socket(af, type, protocol);
    SyncLastError(ks, net->GetLastError());
    ReturnU32(ctx, sock);
    return;
  }
  SyncLastError(ks, net::wsa_enetdown);
  ReturnU32(ctx, net::invalid_socket);
}

// Ordinal 0x0004 (4): NetDll_closesocket(caller, sock)
void NetDll_closesocket_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t sock = ArgU32(ctx, 1U);
  if (sock != net::invalid_socket) {
    if (const auto hub = FindExistingWsaAsyncHub(ks); hub != nullptr) {
      hub->CancelSocket(sock);
    }
  }
  if (net::INetworkSystem* net = ks.network_system(); net != nullptr) {
    const std::int32_t rc = net->CloseSocket(sock);
    SyncLastError(ks, net->GetLastError());
    ReturnS32(ctx, rc);
    return;
  }
  if (sock == net::invalid_socket) {
    SyncLastError(ks, net::wsa_enotsock);
    ReturnS32(ctx, net::socket_error);
    return;
  }
  SyncLastError(ks, 0);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0005 (5): NetDll_shutdown(caller, sock, how)
void NetDll_shutdown_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t sock = ArgU32(ctx, 1U);
  const std::int32_t how = ArgS32(ctx, 2U);
  if (net::INetworkSystem* net = ks.network_system(); net != nullptr) {
    const std::int32_t rc = net->ShutdownSocket(sock, how);
    SyncLastError(ks, net->GetLastError());
    ReturnS32(ctx, rc);
    return;
  }
  SyncLastError(ks, net::wsa_enotsock);
  ReturnS32(ctx, net::socket_error);
}

// Ordinal 0x0006 (6): NetDll_ioctlsocket(caller, sock, cmd, argp)
void NetDll_ioctlsocket_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t sock = ArgU32(ctx, 1U);
  const std::uint32_t cmd = ArgU32(ctx, 2U);
  const std::uint32_t arg_ptr = ArgGuestAddr(ctx, 3U);

  if (net::INetworkSystem* net = ks.network_system();
      net != nullptr && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    if (arg_ptr == 0U) {
      SyncLastError(ks, net::wsa_efault);
      ReturnS32(ctx, net::socket_error);
      return;
    }
    auto arg_val = ks.memory()->Read<std::uint32_t>(arg_ptr);
    const std::int32_t rc = net->IoctlSocket(sock, cmd, &arg_val);
    if (rc == 0) {
      ks.memory()->Write<std::uint32_t>(arg_ptr, arg_val);
    }
    SyncLastError(ks, net->GetLastError());
    ReturnS32(ctx, rc);
    return;
  }
  SyncLastError(ks, net::wsa_enotsock);
  ReturnS32(ctx, net::socket_error);
}

// Ordinal 0x0007 (7): NetDll_setsockopt(caller, sock, level, optname, optval, optlen)
void NetDll_setsockopt_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t sock = ArgU32(ctx, 1U);
  const std::int32_t level = ArgS32(ctx, 2U);
  const std::int32_t optname = ArgS32(ctx, 3U);
  const std::uint32_t optval_ptr = ArgGuestAddr(ctx, 4U);
  const std::int32_t optlen = ArgS32(ctx, 5U);

  if (net::INetworkSystem* net = ks.network_system();
      net != nullptr && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    if (optlen < 0 || (optlen > 0 && optval_ptr == 0U)) {
      SyncLastError(ks, net::wsa_efault);
      ReturnS32(ctx, net::socket_error);
      return;
    }
    std::vector<std::uint8_t> host_opt;
    if (optlen == 4) {
      const auto host_u32 = ks.memory()->Read<std::uint32_t>(optval_ptr);
      host_opt.resize(sizeof(host_u32));
      std::memcpy(host_opt.data(), &host_u32, sizeof(host_u32));
    } else if (optlen > 0) {
      const std::size_t clamped = std::min<std::size_t>(optlen, max_guest_opt_bytes);
      host_opt.resize(clamped);
      ks.memory()->CopyFromGuest(host_opt.data(), optval_ptr, clamped);
    }
    const std::int32_t rc = net->SetSockOpt(sock, level, optname, host_opt);
    SyncLastError(ks, net->GetLastError());
    ReturnS32(ctx, rc);
    return;
  }
  SyncLastError(ks, net::wsa_enotsock);
  ReturnS32(ctx, net::socket_error);
}

// Ordinal 0x0008 (8): NetDll_getsockopt(caller, sock, level, optname, optval, optlen_ptr)
void NetDll_getsockopt_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t sock = ArgU32(ctx, 1U);
  const std::int32_t level = ArgS32(ctx, 2U);
  const std::int32_t optname = ArgS32(ctx, 3U);
  const std::uint32_t optval_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t optlen_ptr = ArgGuestAddr(ctx, 5U);

  if (net::INetworkSystem* net = ks.network_system();
      net != nullptr && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    if (optval_ptr == 0U || optlen_ptr == 0U) {
      SyncLastError(ks, net::wsa_efault);
      ReturnS32(ctx, net::socket_error);
      return;
    }
    const auto guest_len = ks.memory()->Read<std::uint32_t>(optlen_ptr);
    std::uint32_t host_len = std::min<std::uint32_t>(guest_len, max_guest_opt_bytes);
    std::vector<std::uint8_t> host_opt(host_len, 0U);
    const std::int32_t rc = net->GetSockOpt(sock, level, optname, host_opt, &host_len);
    if (rc == 0) {
      if (host_len == 4U) {
        std::uint32_t host_u32 = 0U;
        std::memcpy(&host_u32, host_opt.data(), sizeof(host_u32));
        ks.memory()->Write<std::uint32_t>(optval_ptr, host_u32);
      } else if (host_len > 0U) {
        ks.memory()->CopyToGuest(optval_ptr, host_opt.data(), host_len);
      }
      ks.memory()->Write<std::uint32_t>(optlen_ptr, host_len);
    }
    SyncLastError(ks, net->GetLastError());
    ReturnS32(ctx, rc);
    return;
  }
  SyncLastError(ks, net::wsa_enotsock);
  ReturnS32(ctx, net::socket_error);
}

// Ordinal 0x0009 (9): NetDll_getsockname(caller, sock, name_ptr, namelen_ptr)
void NetDll_getsockname_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t sock = ArgU32(ctx, 1U);
  const std::uint32_t name_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t namelen_ptr = ArgGuestAddr(ctx, 3U);

  if (net::INetworkSystem* net = ks.network_system();
      net != nullptr && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    if (name_ptr == 0U || namelen_ptr == 0U) {
      SyncLastError(ks, net::wsa_efault);
      ReturnS32(ctx, net::socket_error);
      return;
    }
    net::SocketAddress addr{};
    const std::int32_t rc = net->GetSockName(sock, &addr);
    if (rc == 0) {
      WriteGuestSockAddr(*ks.memory(), name_ptr, namelen_ptr, addr);
    }
    SyncLastError(ks, net->GetLastError());
    ReturnS32(ctx, rc);
    return;
  }
  SyncLastError(ks, net::wsa_enotsock);
  ReturnS32(ctx, net::socket_error);
}

// Ordinal 0x000B (11): NetDll_bind(caller, sock, addr, addrlen)
void NetDll_bind_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t sock = ArgU32(ctx, 1U);
  const std::uint32_t addr_ptr = ArgGuestAddr(ctx, 2U);
  const std::int32_t addr_len = ArgS32(ctx, 3U);

  if (net::INetworkSystem* net = ks.network_system();
      net != nullptr && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    net::SocketAddress addr{};
    if (!ReadGuestSockAddr(*ks.memory(), addr_ptr, addr_len, &addr)) {
      SyncLastError(ks, net::wsa_efault);
      ReturnS32(ctx, net::socket_error);
      return;
    }
    const std::int32_t rc = net->Bind(sock, addr);
    const std::int32_t bind_err = net->GetLastError();
    if (rc == 0) {
      std::int32_t sock_type = 0;
      std::uint32_t opt_len = sizeof(sock_type);
      std::span<std::uint8_t> opt_span(reinterpret_cast<std::uint8_t*>(&sock_type),
                                       sizeof(sock_type));
      if (net->GetSockOpt(sock, net::sol_socket, net::so_type, opt_span, &opt_len) == 0 &&
          sock_type == net::sock_dgram) {
        net::SocketAddress bound_addr{};
        if (net->GetSockName(sock, &bound_addr) == 0 && bound_addr.port != 0U) {
          (void)net->PublishSystemLinkService({}, ks.title_id(), bound_addr.port);
        }
      }
      net->SetLastError(bind_err);
    }
    SyncLastError(ks, bind_err);
    ReturnS32(ctx, rc);
    return;
  }
  SyncLastError(ks, net::wsa_enetdown);
  ReturnS32(ctx, net::socket_error);
}

// Ordinal 0x000C (12): NetDll_connect(caller, sock, addr, addrlen)
void NetDll_connect_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t sock = ArgU32(ctx, 1U);
  const std::uint32_t addr_ptr = ArgGuestAddr(ctx, 2U);
  const std::int32_t addr_len = ArgS32(ctx, 3U);

  if (net::INetworkSystem* net = ks.network_system();
      net != nullptr && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    net::SocketAddress addr{};
    if (!ReadGuestSockAddr(*ks.memory(), addr_ptr, addr_len, &addr)) {
      SyncLastError(ks, net::wsa_efault);
      ReturnS32(ctx, net::socket_error);
      return;
    }
    const std::int32_t rc = net->Connect(sock, addr);
    SyncLastError(ks, net->GetLastError());
    ReturnS32(ctx, rc);
    return;
  }
  SyncLastError(ks, net::wsa_enetunreach);
  ReturnS32(ctx, net::socket_error);
}

// Ordinal 0x000D (13): NetDll_listen(caller, sock, backlog)
void NetDll_listen_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t sock = ArgU32(ctx, 1U);
  const std::int32_t backlog = ArgS32(ctx, 2U);
  if (net::INetworkSystem* net = ks.network_system(); net != nullptr) {
    const std::int32_t rc = net->Listen(sock, backlog);
    SyncLastError(ks, net->GetLastError());
    ReturnS32(ctx, rc);
    return;
  }
  SyncLastError(ks, net::wsa_enetdown);
  ReturnS32(ctx, net::socket_error);
}

// Ordinal 0x000E (14): NetDll_accept(caller, sock, addr_ptr, addrlen_ptr)
void NetDll_accept_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t sock = ArgU32(ctx, 1U);
  const std::uint32_t addr_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t addrlen_ptr = ArgGuestAddr(ctx, 3U);

  if (net::INetworkSystem* net = ks.network_system(); net != nullptr) {
    net::SocketAddress peer_addr{};
    const std::uint32_t accepted = net->Accept(sock, &peer_addr);
    if (accepted != net::invalid_socket && addr_ptr != 0U && ks.memory() != nullptr &&
        ks.memory()->IsInitialized()) {
      WriteGuestSockAddr(*ks.memory(), addr_ptr, addrlen_ptr, peer_addr);
    }
    SyncLastError(ks, net->GetLastError());
    ReturnU32(ctx, accepted);
    return;
  }
  SyncLastError(ks, net::wsa_enotsock);
  ReturnU32(ctx, net::invalid_socket);
}

// Ordinal 0x000F (15): NetDll_select(caller, nfds, readfds, writefds, exceptfds, timeout)
void NetDll_select_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t readfds_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t writefds_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t exceptfds_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t timeout_ptr = ArgGuestAddr(ctx, 5U);

  if (net::INetworkSystem* net = ks.network_system();
      net != nullptr && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    net::SelectFdSet read_set{};
    net::SelectFdSet write_set{};
    net::SelectFdSet except_set{};
    if (readfds_ptr != 0U) {
      ReadGuestFdSet(*ks.memory(), readfds_ptr, &read_set);
    }
    if (writefds_ptr != 0U) {
      ReadGuestFdSet(*ks.memory(), writefds_ptr, &write_set);
    }
    if (exceptfds_ptr != 0U) {
      ReadGuestFdSet(*ks.memory(), exceptfds_ptr, &except_set);
    }

    std::int64_t timeout_us = -1;
    if (timeout_ptr != 0U) {
      GuestTimeval tv{};
      ks.memory()->CopyFromGuest(&tv, timeout_ptr, sizeof(tv));
      const std::int64_t sec = std::max<std::int64_t>(tv.tv_sec.Value(), 0);
      const std::int64_t usec = std::max<std::int64_t>(tv.tv_usec.Value(), 0);
      timeout_us = (sec * 1'000'000LL) + usec;
    }

    const std::int32_t rc = net->Select((readfds_ptr != 0U) ? &read_set : nullptr,
                                        (writefds_ptr != 0U) ? &write_set : nullptr,
                                        (exceptfds_ptr != 0U) ? &except_set : nullptr, timeout_us);
    if (readfds_ptr != 0U) {
      WriteGuestFdSet(*ks.memory(), readfds_ptr, read_set);
    }
    if (writefds_ptr != 0U) {
      WriteGuestFdSet(*ks.memory(), writefds_ptr, write_set);
    }
    if (exceptfds_ptr != 0U) {
      WriteGuestFdSet(*ks.memory(), exceptfds_ptr, except_set);
    }
    SyncLastError(ks, net->GetLastError());
    ReturnS32(ctx, rc);
    return;
  }

  if (ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    for (const std::uint32_t fd_set_ptr : {readfds_ptr, writefds_ptr, exceptfds_ptr}) {
      if (fd_set_ptr != 0U) {
        ks.memory()->Write<std::uint32_t>(fd_set_ptr, 0U);
      }
    }
  }
  SyncLastError(ks, 0);
  ReturnU32(ctx, 0U);
}

// Ordinal 0x0010 (16): NetDll_WSAEventSelect(caller, s, hEventObject, lNetworkEvents)
void NetDll_WSAEventSelect_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t sock = ArgU32(ctx, 1U);
  const std::uint32_t event_handle = ArgU32(ctx, 2U);
  const std::uint32_t network_events = ArgU32(ctx, 3U);

  net::INetworkSystem* net = ks.network_system();
  if (net == nullptr || sock == net::invalid_socket) {
    SyncLastError(ks, net::wsa_enotsock);
    ReturnS32(ctx, net::socket_error);
    return;
  }

  std::int32_t sock_type = 0;
  std::uint32_t opt_len = sizeof(sock_type);
  std::span<std::uint8_t> opt_span(reinterpret_cast<std::uint8_t*>(&sock_type), sizeof(sock_type));
  if (net->GetSockOpt(sock, net::sol_socket, net::so_type, opt_span, &opt_len) != 0) {
    SyncLastError(ks, net->GetLastError());
    ReturnS32(ctx, net::socket_error);
    return;
  }

  ObjectRef<XEvent> ev;
  if (network_events != 0U) {
    ev = ks.object_table().LookupObject<XEvent>(event_handle);
    if (!ev) {
      SyncLastError(ks, net::wsa_einval);
      ReturnS32(ctx, net::socket_error);
      return;
    }
    std::uint32_t nb = 1U;
    (void)net->IoctlSocket(sock, net::fionbio, &nb);
  }

  const auto hub = GetOrCreateWsaAsyncHub(ks);
  {
    std::scoped_lock lock(hub->mutex);
    SocketAsyncEntry& entry = hub->sockets[sock];
    entry.select_event = std::move(ev);
    entry.select_mask = network_events;
  }
  hub->RefreshCallbackRegistration(sock);
  SyncLastError(ks, 0);
  ReturnS32(ctx, 0);
}

// Ordinal 0x0011 (17): NetDll_WSAGetOverlappedResult(caller, s, lpOverlapped, lpcbTransfer, fWait,
//                                                    lpdwFlags)
void NetDll_WSAGetOverlappedResult_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t sock = ArgU32(ctx, 1U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t cb_transfer_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t f_wait = ArgU32(ctx, 4U);
  const std::uint32_t flags_ptr = ArgGuestAddr(ctx, 5U);

  if (sock == net::invalid_socket) {
    SyncLastError(ks, net::wsa_enotsock);
    ReturnBool(ctx, false);
    return;
  }
  if (ks.memory() == nullptr || !ks.memory()->IsInitialized() || overlapped_ptr == 0U ||
      cb_transfer_ptr == 0U ||
      !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestWsaOverlapped),
                                      /*require_write=*/false) ||
      !detail::IsGuestRangeAccessible(*ks.memory(), cb_transfer_ptr, sizeof(std::uint32_t),
                                      /*require_write=*/true) ||
      (flags_ptr != 0U &&
       !detail::IsGuestRangeAccessible(*ks.memory(), flags_ptr, sizeof(std::uint32_t),
                                       /*require_write=*/true))) {
    SyncLastError(ks, net::wsa_efault);
    ReturnBool(ctx, false);
    return;
  }

  memory::Memory& mem = *ks.memory();
  const auto hub = GetOrCreateWsaAsyncHub(ks);
  GuestWsaOverlapped ov{};
  mem.CopyFromGuest(&ov, overlapped_ptr, sizeof(ov));

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
  while (ov.internal.Value() == static_cast<std::uint32_t>(net::wsa_io_pending)) {
    hub->OnSocketEvent(sock, net::fd_read_event | net::fd_write_event | net::fd_connect_event |
                                 net::fd_close_event);
    mem.CopyFromGuest(&ov, overlapped_ptr, sizeof(ov));
    if (ov.internal.Value() != static_cast<std::uint32_t>(net::wsa_io_pending)) {
      break;
    }
    if (f_wait == 0U) {
      SyncLastError(ks, net::wsa_io_incomplete);
      ReturnBool(ctx, false);
      return;
    }
    if (!ks.IsInitialized() || ks.IsShuttingDown() ||
        std::chrono::steady_clock::now() >= deadline) {
      SyncLastError(ks, net::wsa_io_incomplete);
      ReturnBool(ctx, false);
      return;
    }
    const std::uint32_t ev_handle = ov.h_event.Value() & ~1U;
    if (ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(ev_handle); ev) {
      (void)ev->Wait(50ULL * 1'000'000ULL);
    } else {
      std::unique_lock lock(hub->mutex);
      (void)hub->cv.wait_for(lock, std::chrono::milliseconds(25));
    }
    mem.CopyFromGuest(&ov, overlapped_ptr, sizeof(ov));
  }

  const std::uint32_t status = ov.internal.Value();
  if (status != 0U) {
    SyncLastError(ks, static_cast<std::int32_t>(status));
    ReturnBool(ctx, false);
    return;
  }
  mem.Write<std::uint32_t>(cb_transfer_ptr, ov.internal_high.Value());
  if (flags_ptr != 0U) {
    mem.Write<std::uint32_t>(flags_ptr, ov.offset.Value());
  }
  SyncLastError(ks, 0);
  ReturnBool(ctx, true);
}

// Ordinal 0x0012 (18): NetDll_recv(caller, sock, buf, len, flags)
void NetDll_recv_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t sock = ArgU32(ctx, 1U);
  const std::uint32_t buf_ptr = ArgGuestAddr(ctx, 2U);
  const std::int32_t len = ArgS32(ctx, 3U);
  const std::int32_t flags = ArgS32(ctx, 4U);

  if (net::INetworkSystem* net = ks.network_system();
      net != nullptr && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    if (len < 0 || (len > 0 && buf_ptr == 0U)) {
      SyncLastError(ks, net::wsa_efault);
      ReturnS32(ctx, net::socket_error);
      return;
    }
    const std::size_t clamped = std::min<std::size_t>(len, max_guest_io_bytes);
    std::vector<std::uint8_t> host_buf(clamped);
    const std::int32_t rc = net->Recv(sock, host_buf, flags);
    if (rc > 0) {
      ks.memory()->CopyToGuest(buf_ptr, host_buf.data(), static_cast<std::size_t>(rc));
    }
    SyncLastError(ks, net->GetLastError());
    ReturnS32(ctx, rc);
    return;
  }
  SyncLastError(ks, net::wsa_enotconn);
  ReturnS32(ctx, net::socket_error);
}

// Ordinal 0x0014 (20): NetDll_recvfrom(caller, sock, buf, len, flags, from_ptr, fromlen_ptr)
void NetDll_recvfrom_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t sock = ArgU32(ctx, 1U);
  const std::uint32_t buf_ptr = ArgGuestAddr(ctx, 2U);
  const std::int32_t len = ArgS32(ctx, 3U);
  const std::int32_t flags = ArgS32(ctx, 4U);
  const std::uint32_t from_ptr = ArgGuestAddr(ctx, 5U);
  const std::uint32_t fromlen_ptr = ArgGuestAddr(ctx, 6U);

  if (net::INetworkSystem* net = ks.network_system();
      net != nullptr && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    if (len < 0 || (len > 0 && buf_ptr == 0U)) {
      SyncLastError(ks, net::wsa_efault);
      ReturnS32(ctx, net::socket_error);
      return;
    }
    const std::size_t clamped = std::min<std::size_t>(len, max_guest_io_bytes);
    std::vector<std::uint8_t> host_buf(clamped);
    net::SocketAddress from_addr{};
    const std::int32_t rc =
        net->RecvFrom(sock, host_buf, flags, (from_ptr != 0U) ? &from_addr : nullptr);
    if (rc >= 0) {
      if (rc > 0) {
        ks.memory()->CopyToGuest(buf_ptr, host_buf.data(), static_cast<std::size_t>(rc));
      }
      if (from_ptr != 0U) {
        WriteGuestSockAddr(*ks.memory(), from_ptr, fromlen_ptr, from_addr);
      }
    }
    SyncLastError(ks, net->GetLastError());
    ReturnS32(ctx, rc);
    return;
  }
  SyncLastError(ks, net::wsa_enotconn);
  ReturnS32(ctx, net::socket_error);
}

// Ordinal 0x0015 (21): NetDll_WSARecvFrom(caller, s, lpBuffers, dwBufferCount,
//                                         lpNumberOfBytesRecvd, lpFlags, lpFrom, lpFromlen,
//                                         lpOverlapped, lpCompletionRoutine)
void NetDll_WSARecvFrom_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t sock = ArgU32(ctx, 1U);
  const std::uint32_t buffers_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t buffer_count = ArgU32(ctx, 3U);
  const std::uint32_t bytes_recvd_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t flags_ptr = ArgGuestAddr(ctx, 5U);
  const std::uint32_t from_ptr = ArgGuestAddr(ctx, 6U);
  const std::uint32_t fromlen_ptr = ArgGuestAddr(ctx, 7U);
  const std::uint32_t overlapped_ptr =
      (ks.memory() != nullptr) ? ArgU32(*ks.memory(), ctx, 8U) : ArgU32(ctx, 8U);
  const std::uint32_t completion_routine_ptr =
      (ks.memory() != nullptr) ? ArgU32(*ks.memory(), ctx, 9U) : ArgU32(ctx, 9U);
  (void)completion_routine_ptr;

  net::INetworkSystem* net = ks.network_system();
  if (net == nullptr || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    SyncLastError(ks, net::wsa_enetdown);
    ReturnS32(ctx, net::socket_error);
    return;
  }
  memory::Memory& mem = *ks.memory();

  std::vector<GuestBufferSegment> segments;
  std::size_t total_capacity = 0U;
  if (!ReadAndValidateWsaBuffers(mem, buffers_ptr, buffer_count, /*require_write=*/true, &segments,
                                 &total_capacity) ||
      (bytes_recvd_ptr != 0U &&
       !detail::IsGuestRangeAccessible(mem, bytes_recvd_ptr, sizeof(std::uint32_t), true)) ||
      (flags_ptr != 0U &&
       !detail::IsGuestRangeAccessible(mem, flags_ptr, sizeof(std::uint32_t), true)) ||
      (from_ptr != 0U &&
       !detail::IsGuestRangeAccessible(mem, from_ptr, sizeof(GuestSockAddrIn), true)) ||
      (fromlen_ptr != 0U &&
       !detail::IsGuestRangeAccessible(mem, fromlen_ptr, sizeof(std::uint32_t), true)) ||
      (overlapped_ptr != 0U &&
       !detail::IsGuestRangeAccessible(mem, overlapped_ptr, sizeof(GuestWsaOverlapped), true))) {
    SyncLastError(ks, net::wsa_efault);
    ReturnS32(ctx, net::socket_error);
    return;
  }

  std::int32_t sock_type = 0;
  std::uint32_t opt_len = sizeof(sock_type);
  std::span<std::uint8_t> opt_span(reinterpret_cast<std::uint8_t*>(&sock_type), sizeof(sock_type));
  if (net->GetSockOpt(sock, net::sol_socket, net::so_type, opt_span, &opt_len) != 0) {
    SyncLastError(ks, net->GetLastError());
    ReturnS32(ctx, net::socket_error);
    return;
  }

  const std::int32_t flags =
      (flags_ptr != 0U) ? static_cast<std::int32_t>(mem.Read<std::uint32_t>(flags_ptr)) : 0;

  bool can_recv_now = true;
  if (overlapped_ptr != 0U) {
    net::SelectFdSet rset{.sockets = {sock}};
    can_recv_now = (net->Select(&rset, nullptr, nullptr, 0) > 0);
  }

  if (can_recv_now) {
    std::vector<std::uint8_t> rx_buf(total_capacity);
    net::SocketAddress from_addr{};
    const std::int32_t rc =
        (sock_type == net::sock_stream && from_ptr == 0U)
            ? net->Recv(sock, rx_buf, flags)
            : net->RecvFrom(sock, rx_buf, flags, (from_ptr != 0U) ? &from_addr : nullptr);
    if (rc >= 0) {
      if (rc > 0) {
        WsaAsyncHubState::ScatterToGuestBuffers(
            mem, segments,
            std::span<const std::uint8_t>(rx_buf.data(), static_cast<std::size_t>(rc)));
      }
      if (from_ptr != 0U) {
        WriteGuestSockAddr(mem, from_ptr, fromlen_ptr, from_addr);
      }
      if (bytes_recvd_ptr != 0U) {
        mem.Write<std::uint32_t>(bytes_recvd_ptr, static_cast<std::uint32_t>(rc));
      }
      if (flags_ptr != 0U) {
        mem.Write<std::uint32_t>(flags_ptr, 0U);
      }
      if (overlapped_ptr != 0U) {
        GuestWsaOverlapped ov{};
        mem.CopyFromGuest(&ov, overlapped_ptr, sizeof(ov));
        const std::uint32_t ev_handle = ov.h_event.Value() & ~1U;
        WsaAsyncHubState::WriteOverlappedCompletion(mem, overlapped_ptr, 0U,
                                                    static_cast<std::uint32_t>(rc));
        if (ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(ev_handle); ev) {
          (void)ev->Set();
        }
      }
      SyncLastError(ks, 0);
      ReturnS32(ctx, 0);
      return;
    }

    const std::int32_t err = net->GetLastError();
    if (overlapped_ptr == 0U || err != net::wsa_ewouldblock) {
      SyncLastError(ks, err);
      ReturnS32(ctx, net::socket_error);
      return;
    }
  }

  // Defer overlapped receive onto WsaAsyncHubState and signal WSA_IO_PENDING immediately.
  GuestWsaOverlapped ov{};
  mem.CopyFromGuest(&ov, overlapped_ptr, sizeof(ov));
  const std::uint32_t ev_handle = ov.h_event.Value() & ~1U;
  ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(ev_handle);
  if (ev) {
    (void)ev->Reset();
  }
  WsaAsyncHubState::WriteOverlappedCompletion(mem, overlapped_ptr,
                                              static_cast<std::uint32_t>(net::wsa_io_pending), 0U);

  const auto hub = GetOrCreateWsaAsyncHub(ks);
  {
    std::scoped_lock lock(hub->mutex);
    hub->sockets[sock].pending_recvs.push_back(PendingOverlappedRecvOp{
        .segments = std::move(segments),
        .total_capacity = total_capacity,
        .flags = flags,
        .from_ptr = from_ptr,
        .fromlen_ptr = fromlen_ptr,
        .overlapped_ptr = overlapped_ptr,
        .event = std::move(ev),
    });
  }
  hub->RefreshCallbackRegistration(sock);
  SyncLastError(ks, net::wsa_io_pending);
  ReturnS32(ctx, net::socket_error);
}

// Ordinal 0x0016 (22): NetDll_send(caller, sock, buf, len, flags)
void NetDll_send_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t sock = ArgU32(ctx, 1U);
  const std::uint32_t buf_ptr = ArgGuestAddr(ctx, 2U);
  const std::int32_t len = ArgS32(ctx, 3U);
  const std::int32_t flags = ArgS32(ctx, 4U);

  if (net::INetworkSystem* net = ks.network_system();
      net != nullptr && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    if (len < 0 || (len > 0 && buf_ptr == 0U)) {
      SyncLastError(ks, net::wsa_efault);
      ReturnS32(ctx, net::socket_error);
      return;
    }
    const std::size_t clamped = std::min<std::size_t>(len, max_guest_io_bytes);
    std::vector<std::uint8_t> host_buf(clamped);
    if (clamped > 0U) {
      ks.memory()->CopyFromGuest(host_buf.data(), buf_ptr, clamped);
    }
    const std::int32_t rc = net->Send(sock, host_buf, flags);
    SyncLastError(ks, net->GetLastError());
    ReturnS32(ctx, rc);
    return;
  }
  SyncLastError(ks, net::wsa_enotconn);
  ReturnS32(ctx, net::socket_error);
}

// Ordinal 0x0018 (24): NetDll_sendto(caller, sock, buf, len, flags, to_ptr, tolen)
void NetDll_sendto_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t sock = ArgU32(ctx, 1U);
  const std::uint32_t buf_ptr = ArgGuestAddr(ctx, 2U);
  const std::int32_t len = ArgS32(ctx, 3U);
  const std::int32_t flags = ArgS32(ctx, 4U);
  const std::uint32_t to_ptr = ArgGuestAddr(ctx, 5U);
  const std::int32_t to_len = ArgS32(ctx, 6U);

  if (net::INetworkSystem* net = ks.network_system();
      net != nullptr && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    if (len < 0 || (len > 0 && buf_ptr == 0U)) {
      SyncLastError(ks, net::wsa_efault);
      ReturnS32(ctx, net::socket_error);
      return;
    }
    net::SocketAddress to_addr{};
    if (!ReadGuestSockAddr(*ks.memory(), to_ptr, to_len, &to_addr)) {
      SyncLastError(ks, net::wsa_efault);
      ReturnS32(ctx, net::socket_error);
      return;
    }
    const std::size_t clamped = std::min<std::size_t>(len, max_guest_io_bytes);
    std::vector<std::uint8_t> host_buf(clamped);
    if (clamped > 0U) {
      ks.memory()->CopyFromGuest(host_buf.data(), buf_ptr, clamped);
    }
    const std::int32_t rc = net->SendTo(sock, host_buf, flags, to_addr);
    SyncLastError(ks, net->GetLastError());
    ReturnS32(ctx, rc);
    return;
  }
  SyncLastError(ks, net::wsa_enotconn);
  ReturnS32(ctx, net::socket_error);
}

// Ordinal 0x0019 (25): NetDll_WSASendTo(caller, s, lpBuffers, dwBufferCount,
//                                       lpNumberOfBytesSent, dwFlags, lpTo, iToLen,
//                                       lpOverlapped, lpCompletionRoutine)
void NetDll_WSASendTo_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t sock = ArgU32(ctx, 1U);
  const std::uint32_t buffers_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t buffer_count = ArgU32(ctx, 3U);
  const std::uint32_t bytes_sent_ptr = ArgGuestAddr(ctx, 4U);
  const std::int32_t flags = ArgS32(ctx, 5U);
  const std::uint32_t to_ptr = ArgGuestAddr(ctx, 6U);
  const std::int32_t to_len = ArgS32(ctx, 7U);
  const std::uint32_t overlapped_ptr =
      (ks.memory() != nullptr) ? ArgU32(*ks.memory(), ctx, 8U) : ArgU32(ctx, 8U);
  const std::uint32_t completion_routine_ptr =
      (ks.memory() != nullptr) ? ArgU32(*ks.memory(), ctx, 9U) : ArgU32(ctx, 9U);
  (void)completion_routine_ptr;

  net::INetworkSystem* net = ks.network_system();
  if (net == nullptr || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    SyncLastError(ks, net::wsa_enetdown);
    ReturnS32(ctx, net::socket_error);
    return;
  }
  memory::Memory& mem = *ks.memory();

  std::vector<GuestBufferSegment> segments;
  std::size_t total_bytes = 0U;
  if (!ReadAndValidateWsaBuffers(mem, buffers_ptr, buffer_count, /*require_write=*/false, &segments,
                                 &total_bytes) ||
      (bytes_sent_ptr != 0U &&
       !detail::IsGuestRangeAccessible(mem, bytes_sent_ptr, sizeof(std::uint32_t), true)) ||
      (overlapped_ptr != 0U &&
       !detail::IsGuestRangeAccessible(mem, overlapped_ptr, sizeof(GuestWsaOverlapped), true))) {
    SyncLastError(ks, net::wsa_efault);
    ReturnS32(ctx, net::socket_error);
    return;
  }

  net::SocketAddress to_addr{};
  const bool has_to = (to_ptr != 0U);
  if (has_to && (!detail::IsGuestRangeAccessible(mem, to_ptr, sizeof(GuestSockAddrIn), false) ||
                 !ReadGuestSockAddr(mem, to_ptr, to_len, &to_addr))) {
    SyncLastError(ks, net::wsa_efault);
    ReturnS32(ctx, net::socket_error);
    return;
  }

  std::vector<std::uint8_t> payload;
  payload.reserve(total_bytes);
  for (const GuestBufferSegment& seg : segments) {
    if (seg.len == 0U || seg.ptr == 0U) {
      continue;
    }
    const std::size_t off = payload.size();
    payload.resize(off + seg.len);
    mem.CopyFromGuest(payload.data() + off, seg.ptr, seg.len);
  }

  const std::int32_t rc =
      has_to ? net->SendTo(sock, payload, flags, to_addr) : net->Send(sock, payload, flags);
  if (rc >= 0) {
    if (bytes_sent_ptr != 0U) {
      mem.Write<std::uint32_t>(bytes_sent_ptr, static_cast<std::uint32_t>(rc));
    }
    if (overlapped_ptr != 0U) {
      GuestWsaOverlapped ov{};
      mem.CopyFromGuest(&ov, overlapped_ptr, sizeof(ov));
      const std::uint32_t ev_handle = ov.h_event.Value() & ~1U;
      WsaAsyncHubState::WriteOverlappedCompletion(mem, overlapped_ptr, 0U,
                                                  static_cast<std::uint32_t>(rc));
      if (ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(ev_handle); ev) {
        (void)ev->Set();
      }
    }
    SyncLastError(ks, 0);
    ReturnS32(ctx, 0);
    return;
  }

  const std::int32_t err = net->GetLastError();
  if (overlapped_ptr != 0U && err == net::wsa_ewouldblock) {
    GuestWsaOverlapped ov{};
    mem.CopyFromGuest(&ov, overlapped_ptr, sizeof(ov));
    const std::uint32_t ev_handle = ov.h_event.Value() & ~1U;
    ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(ev_handle);
    if (ev) {
      (void)ev->Reset();
    }
    WsaAsyncHubState::WriteOverlappedCompletion(
        mem, overlapped_ptr, static_cast<std::uint32_t>(net::wsa_io_pending), 0U);

    const auto hub = GetOrCreateWsaAsyncHub(ks);
    {
      std::scoped_lock lock(hub->mutex);
      hub->sockets[sock].pending_sends.push_back(PendingOverlappedSendOp{
          .payload = std::move(payload),
          .flags = flags,
          .has_to = has_to,
          .to_addr = to_addr,
          .overlapped_ptr = overlapped_ptr,
          .event = std::move(ev),
      });
    }
    hub->RefreshCallbackRegistration(sock);
    SyncLastError(ks, net::wsa_io_pending);
    ReturnS32(ctx, net::socket_error);
    return;
  }

  SyncLastError(ks, err);
  ReturnS32(ctx, net::socket_error);
}

// Ordinal 0x001A (26): NetDll_inet_addr(cp) — NO caller argument on Xbox 360 ABI!
void NetDll_inet_addr_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t cp_ptr = ArgGuestAddr(ctx, 0U);
  if (cp_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    ReturnU32(ctx, net::inaddr_none);
    return;
  }
  const std::string addr_str = ReadGuestString(*ks.memory(), cp_ptr, 64U);
  ReturnU32(ctx, net::ParseIpv4Address(addr_str));
}

// Ordinal 0x001B (27): NetDll_WSAGetLastError() — NO caller argument!
void NetDll_WSAGetLastError_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  if (const XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
    ReturnS32(ctx, cur->wsa_last_error());
    return;
  }
  ReturnS32(ctx, GetXamState(ks).wsa_last_error());
}

// Ordinal 0x001C (28): NetDll_WSASetLastError(error_code) — NO caller argument!
void NetDll_WSASetLastError_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::int32_t err = ArgS32(ctx, 0U);
  if (net::INetworkSystem* net = ks.network_system(); net != nullptr) {
    net->SetLastError(err);
  }
  SyncLastError(ks, err);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x001D (29): NetDll_WSACreateEvent() — NO caller argument!
void NetDll_WSACreateEvent_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  auto ev = MakeObject<XEvent>(&ks);
  if (!ev->Initialize(EventType::kNotificationEvent, /*initial_state=*/false)) {
    SyncLastError(ks, net::wsa_enobufs);
    ReturnU32(ctx, 0U);
    return;
  }
  std::uint32_t handle = x_invalid_handle_value;
  if (ks.object_table().AddHandle(ev, &handle) != x_status_success) {
    SyncLastError(ks, net::wsa_enobufs);
    ReturnU32(ctx, 0U);
    return;
  }
  SyncLastError(ks, 0);
  ReturnU32(ctx, handle);
}

// Ordinal 0x001E (30): NetDll_WSACloseEvent(hEvent) — NO caller argument!
void NetDll_WSACloseEvent_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t handle = ArgU32(ctx, 0U);
  if (handle == 0U || handle == x_invalid_handle_value) {
    SyncLastError(ks, static_cast<std::int32_t>(x_error_invalid_handle));
    ReturnBool(ctx, false);
    return;
  }
  const ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(handle);
  if (!ev || ks.object_table().RemoveHandle(handle) != x_status_success) {
    SyncLastError(ks, static_cast<std::int32_t>(x_error_invalid_handle));
    ReturnBool(ctx, false);
    return;
  }
  SyncLastError(ks, 0);
  ReturnBool(ctx, true);
}

// Ordinal 0x001F (31): NetDll_WSASetEvent(hEvent) — NO caller argument!
void NetDll_WSASetEvent_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t handle = ArgU32(ctx, 0U);
  if (ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(handle); ev) {
    (void)ev->Set();
    SyncLastError(ks, 0);
    ReturnBool(ctx, true);
    return;
  }
  SyncLastError(ks, static_cast<std::int32_t>(x_error_invalid_handle));
  ReturnBool(ctx, false);
}

// Ordinal 0x0020 (32): NetDll_WSAResetEvent(hEvent) — NO caller argument!
void NetDll_WSAResetEvent_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t handle = ArgU32(ctx, 0U);
  if (ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(handle); ev) {
    (void)ev->Reset();
    SyncLastError(ks, 0);
    ReturnBool(ctx, true);
    return;
  }
  SyncLastError(ks, static_cast<std::int32_t>(x_error_invalid_handle));
  ReturnBool(ctx, false);
}

// ============================================================================
// XNet / System Link Ordinals (0x0033..0x004B)
// ============================================================================

// Ordinal 0x0024 (36): NetDll_WSAStartupEx(caller, version_req, wsa_data_ptr, version_ex)
void NetDll_WSAStartupEx_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  NetDll_WSAStartup_Shim(ks, ctx);
}

// Ordinal 0x0033 (51): NetDll_XNetStartup(caller, params_ptr)
void NetDll_XNetStartup_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  (void)GetXamState(ks).IncrementXNetRefCount();
  if (net::INetworkSystem* net = ks.network_system(); net != nullptr) {
    const std::uint32_t rc = net->XNetStartup();
    SyncLastError(ks, net->GetLastError());
    ReturnU32(ctx, rc);
    return;
  }
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0050 (80): NetDll_XNetStartupEx(caller, params_ptr, version_ex)
void NetDll_XNetStartupEx_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  NetDll_XNetStartup_Shim(ks, ctx);
}

// Ordinal 0x0034 (52): NetDll_XNetCleanup(caller)
void NetDll_XNetCleanup_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  (void)GetXamState(ks).DecrementXNetRefCount();
  if (net::INetworkSystem* net = ks.network_system(); net != nullptr) {
    const std::uint32_t rc = net->XNetCleanup();
    SyncLastError(ks, net->GetLastError());
    ReturnU32(ctx, rc);
    return;
  }
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0035 (53): NetDll_XNetRandom(caller, buf_ptr, count)
void NetDll_XNetRandom_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t buf_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t count = ArgU32(ctx, 2U);

  if (count == 0U) {
    ReturnU32(ctx, x_error_success);
    return;
  }
  if (buf_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  const std::uint32_t clamped = std::min(count, 1024U * 1024U);
  std::vector<std::uint8_t> random_bytes(clamped);
  ::arc4random_buf(random_bytes.data(), random_bytes.size());
  ks.memory()->CopyToGuest(buf_ptr, random_bytes.data(), random_bytes.size());
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0036 (54): NetDll_XNetCreateKey(caller, pxnkid, pxnkey)
void NetDll_XNetCreateKey_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t xnkid_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t xnkey_ptr = ArgGuestAddr(ctx, 2U);

  if (xnkid_ptr == 0U || xnkey_ptr == 0U || ks.memory() == nullptr ||
      !ks.memory()->IsInitialized()) {
    SyncLastError(ks, net::wsa_efault);
    ReturnU32(ctx, static_cast<std::uint32_t>(net::wsa_efault));
    return;
  }

  net::XnKid kid{};
  net::XnKey key{};
  if (net::INetworkSystem* net = ks.network_system(); net != nullptr) {
    const std::uint32_t rc = net->CreateKey(&kid, &key);
    SyncLastError(ks, net->GetLastError());
    if (rc != 0U) {
      ReturnU32(ctx, rc);
      return;
    }
  } else {
    ::arc4random_buf(kid.data(), kid.size());
    kid[0] = static_cast<std::uint8_t>((kid[0] & 0x0FU) | 0x80U);
    ::arc4random_buf(key.data(), key.size());
    SyncLastError(ks, 0);
  }

  ks.memory()->CopyToGuest(xnkid_ptr, kid.data(), kid.size());
  ks.memory()->CopyToGuest(xnkey_ptr, key.data(), key.size());
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0037 (55): NetDll_XNetRegisterKey(caller, pxnkid, pxnkey)
void NetDll_XNetRegisterKey_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t xnkid_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t xnkey_ptr = ArgGuestAddr(ctx, 2U);

  if (xnkid_ptr == 0U || xnkey_ptr == 0U || ks.memory() == nullptr ||
      !ks.memory()->IsInitialized()) {
    SyncLastError(ks, net::wsa_efault);
    ReturnU32(ctx, static_cast<std::uint32_t>(net::wsa_efault));
    return;
  }

  net::XnKid kid{};
  net::XnKey key{};
  ks.memory()->CopyFromGuest(kid.data(), xnkid_ptr, kid.size());
  ks.memory()->CopyFromGuest(key.data(), xnkey_ptr, key.size());

  if (net::INetworkSystem* net = ks.network_system(); net != nullptr) {
    const std::uint32_t rc = net->RegisterKey(kid, key);
    SyncLastError(ks, net->GetLastError());
    ReturnU32(ctx, rc);
    return;
  }
  SyncLastError(ks, 0);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0038 (56): NetDll_XNetUnregisterKey(caller, pxnkid)
void NetDll_XNetUnregisterKey_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t xnkid_ptr = ArgGuestAddr(ctx, 1U);
  if (xnkid_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    SyncLastError(ks, net::wsa_efault);
    ReturnU32(ctx, static_cast<std::uint32_t>(net::wsa_efault));
    return;
  }

  net::XnKid kid{};
  ks.memory()->CopyFromGuest(kid.data(), xnkid_ptr, kid.size());

  if (net::INetworkSystem* net = ks.network_system(); net != nullptr) {
    const std::uint32_t rc = net->UnregisterKey(kid);
    SyncLastError(ks, net->GetLastError());
    ReturnU32(ctx, rc);
    return;
  }
  SyncLastError(ks, 0);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0039 (57): NetDll_XNetXnAddrToInAddr(caller, pxna, pxnkid, pina)
void NetDll_XNetXnAddrToInAddr_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t xna_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t xnkid_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t out_ina_ptr = ArgGuestAddr(ctx, 3U);

  if (xna_ptr == 0U || out_ina_ptr == 0U || ks.memory() == nullptr ||
      !ks.memory()->IsInitialized()) {
    SyncLastError(ks, net::wsa_efault);
    ReturnU32(ctx, static_cast<std::uint32_t>(net::wsa_efault));
    return;
  }

  GuestXnAddr guest_xna{};
  ks.memory()->CopyFromGuest(&guest_xna, xna_ptr, sizeof(guest_xna));
  net::XnKid kid{};
  if (xnkid_ptr != 0U) {
    ks.memory()->CopyFromGuest(kid.data(), xnkid_ptr, kid.size());
  }

  if (net::INetworkSystem* net = ks.network_system(); net != nullptr) {
    std::uint32_t in_addr = 0U;
    const std::uint32_t rc = net->XnAddrToInAddr(FromGuestXnAddr(guest_xna), kid, &in_addr);
    if (rc == 0U) {
      ks.memory()->Write<std::uint32_t>(out_ina_ptr, in_addr);
    }
    SyncLastError(ks, net->GetLastError());
    ReturnU32(ctx, rc);
    return;
  }

  if (guest_xna.ina.Value() == net::inaddr_loopback) {
    ks.memory()->Write<std::uint32_t>(out_ina_ptr, net::inaddr_loopback);
    SyncLastError(ks, 0);
    ReturnU32(ctx, x_error_success);
    return;
  }
  SyncLastError(ks, net::wsa_enetdown);
  ReturnU32(ctx, static_cast<std::uint32_t>(net::wsa_enetdown));
}

// Ordinal 0x003C (60): NetDll_XNetInAddrToXnAddr(caller, in_addr, out_xnaddr_ptr, out_xnkid_ptr)
void NetDll_XNetInAddrToXnAddr_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t in_addr = ArgU32(ctx, 1U);
  const std::uint32_t out_xnaddr_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t out_xnkid_ptr = ArgGuestAddr(ctx, 3U);

  if (const net::INetworkSystem* net = ks.network_system();
      net != nullptr && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    net::XnAddr xnaddr{};
    net::XnKid kid{};
    const std::uint32_t rc = net->InAddrToXnAddr(in_addr, &xnaddr, &kid);
    if (rc == 0U) {
      if (out_xnaddr_ptr != 0U) {
        const GuestXnAddr guest_addr = ToGuestXnAddr(xnaddr);
        ks.memory()->CopyToGuest(out_xnaddr_ptr, &guest_addr, sizeof(guest_addr));
      }
      if (out_xnkid_ptr != 0U) {
        ks.memory()->CopyToGuest(out_xnkid_ptr, kid.data(), kid.size());
      }
    }
    SyncLastError(ks, net->GetLastError());
    ReturnU32(ctx, rc);
    return;
  }

  if (in_addr == net::inaddr_loopback && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    if (out_xnaddr_ptr != 0U) {
      const GuestXnAddr addr = MakeDefaultOfflineGuestXnAddr();
      ks.memory()->CopyToGuest(out_xnaddr_ptr, &addr, sizeof(addr));
    }
    if (out_xnkid_ptr != 0U) {
      ks.memory()->ZeroGuest(out_xnkid_ptr, 8U);
    }
    SyncLastError(ks, 0);
    ReturnU32(ctx, x_error_success);
    return;
  }

  SyncLastError(ks, net::wsa_host_not_found);
  ReturnU32(ctx, static_cast<std::uint32_t>(net::wsa_host_not_found));
}

// Ordinal 0x003F (63): NetDll_XNetUnregisterInAddr(caller, in_addr)
void NetDll_XNetUnregisterInAddr_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t in_addr = ArgU32(ctx, 1U);
  if (net::INetworkSystem* net = ks.network_system(); net != nullptr) {
    const std::uint32_t rc = net->UnregisterInAddr(in_addr);
    SyncLastError(ks, net->GetLastError());
    ReturnU32(ctx, rc);
    return;
  }
  SyncLastError(ks, 0);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0040 (64): NetDll_XNetXnAddrToMachineId(caller, pxna, pqwMachineId)
void NetDll_XNetXnAddrToMachineId_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t xna_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_machine_id_ptr = ArgGuestAddr(ctx, 2U);

  if (xna_ptr == 0U || out_machine_id_ptr == 0U || ks.memory() == nullptr ||
      !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), xna_ptr, sizeof(GuestXnAddr),
                                      /*require_write=*/false) ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_machine_id_ptr, sizeof(std::uint64_t),
                                      /*require_write=*/true)) {
    SyncLastError(ks, net::wsa_efault);
    ReturnU32(ctx, static_cast<std::uint32_t>(net::wsa_efault));
    return;
  }

  GuestXnAddr guest_xna{};
  ks.memory()->CopyFromGuest(&guest_xna, xna_ptr, sizeof(guest_xna));

  // Derive deterministic Xbox 360 System Link / local MachineId: `0xFA00 | mac48` (high byte 0xFA
  // identifies a local/System Link console ID). Fall back to IPv4 or default local MAC if zero.
  std::uint64_t mac48 = 0ULL;
  for (std::uint8_t byte : guest_xna.ab_enet) {
    mac48 = (mac48 << 8U) | static_cast<std::uint64_t>(byte);
  }
  if (mac48 == 0ULL) {
    const std::uint32_t ipv4 = guest_xna.ina.Value();
    mac48 = (ipv4 != 0U) ? static_cast<std::uint64_t>(ipv4) : 0x0050F2584D01ULL;
  }
  const std::uint64_t machine_id = 0xFA00000000000000ULL | (mac48 & 0x0000FFFFFFFFFFFFULL);
  ks.memory()->Write<std::uint64_t>(out_machine_id_ptr, machine_id);
  SyncLastError(ks, 0);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0041 (65): NetDll_XNetConnect(caller, in_addr)
void NetDll_XNetConnect_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t in_addr = ArgU32(ctx, 1U);
  if (in_addr == 0U) {
    SyncLastError(ks, net::wsa_einval);
    ReturnU32(ctx, static_cast<std::uint32_t>(net::wsa_einval));
    return;
  }
  SyncLastError(ks, 0);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0042 (66): NetDll_XNetGetConnectStatus(caller, in_addr)
void NetDll_XNetGetConnectStatus_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t in_addr = ArgU32(ctx, 1U);
  if (const net::INetworkSystem* net = ks.network_system(); net != nullptr) {
    ReturnU32(ctx, net->GetConnectStatus(in_addr));
    return;
  }
  ReturnU32(ctx, net::xnet_connect_status_lost);
}

// Ordinal 0x0043 (67): NetDll_XNetDnsLookup(caller, pszHost, hEvent, ppxndns)
void NetDll_XNetDnsLookup_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t host_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t event_handle = ArgU32(ctx, 2U);
  const std::uint32_t out_xndns_ptr = ArgGuestAddr(ctx, 3U);

  if (host_ptr == 0U || out_xndns_ptr == 0U || ks.memory() == nullptr ||
      !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), host_ptr, 1U, /*require_write=*/false) ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_xndns_ptr, sizeof(std::uint32_t),
                                      /*require_write=*/true)) {
    SyncLastError(ks, net::wsa_efault);
    ReturnU32(ctx, static_cast<std::uint32_t>(net::wsa_efault));
    return;
  }

  const std::string host = ReadGuestString(*ks.memory(), host_ptr, 256U);
  const std::uint32_t dns_guest_addr = ks.AllocateKernelMemory(sizeof(GuestXnDns), 16U);
  if (dns_guest_addr == 0U) {
    SyncLastError(ks, net::wsa_enobufs);
    ReturnU32(ctx, static_cast<std::uint32_t>(net::wsa_enobufs));
    return;
  }

  GuestXnDns dns{};
  const std::uint32_t parsed_ip = net::ParseIpv4Address(host);
  if (parsed_ip != net::inaddr_none) {
    dns.status = 0;
    dns.cina = 1U;
    dns.aina[0] = parsed_ip;
  } else {
    dns.status = net::wsa_host_not_found;
    dns.cina = 0U;
  }
  ks.memory()->CopyToGuest(dns_guest_addr, &dns, sizeof(dns));
  ks.memory()->Write<std::uint32_t>(out_xndns_ptr, dns_guest_addr);

  const std::uint32_t clean_event = event_handle & ~1U;
  if (clean_event != 0U && event_handle != x_invalid_handle_value) {
    if (ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(clean_event); ev) {
      (void)ev->Set();
    }
  }
  SyncLastError(ks, 0);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0044 (68): NetDll_XNetDnsRelease(caller, pxndns)
void NetDll_XNetDnsRelease_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t dns_ptr = ArgGuestAddr(ctx, 1U);
  if (dns_ptr != 0U) {
    ks.FreeKernelMemory(dns_ptr);
  }
  SyncLastError(ks, 0);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0045 (69): NetDll_XNetQosListen(caller, xnkid, data, data_size, bits_per_sec, flags)
void NetDll_XNetQosListen_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t xnkid_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t data_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t data_size = ArgU32(ctx, 3U);
  const std::uint32_t bits_per_sec = ArgU32(ctx, 4U);
  const std::uint32_t flags = ArgU32(ctx, 5U);

  if (net::INetworkSystem* net = ks.network_system();
      net != nullptr && xnkid_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    net::XnKid kid{};
    ks.memory()->CopyFromGuest(kid.data(), xnkid_ptr, kid.size());
    std::vector<std::uint8_t> qos_data;
    if (data_ptr != 0U && data_size > 0U) {
      const std::size_t clamped = std::min<std::size_t>(data_size, 4096U);
      qos_data.resize(clamped);
      ks.memory()->CopyFromGuest(qos_data.data(), data_ptr, clamped);
    }
    const std::uint32_t rc = net->QosListen(kid, qos_data, bits_per_sec, flags);
    const std::int32_t qos_err = net->GetLastError();
    if (rc == 0U) {
      (void)net->PublishSystemLinkService({}, ks.title_id(), 0U);
      net->SetLastError(qos_err);
    }
    SyncLastError(ks, qos_err);
    ReturnU32(ctx, rc);
    return;
  }
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0046 (70): NetDll_XNetQosLookup(caller, cXa, apxna, apxnkid, apxnkey, cIna, aina,
//                                           adwServiceId, dwBitsPerSec, dwFlags, hEvent, pxnqos)
void NetDll_XNetQosLookup_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t cxna = ArgU32(ctx, 1U);
  const std::uint32_t apxna_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t apxnkid_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t apxnkey_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t flags =
      (ks.memory() != nullptr) ? ArgU32(*ks.memory(), ctx, 9U) : ArgU32(ctx, 9U);
  const std::uint32_t event_handle =
      (ks.memory() != nullptr) ? ArgU32(*ks.memory(), ctx, 10U) : ArgU32(ctx, 10U);
  const std::uint32_t out_qos_ptr =
      (ks.memory() != nullptr) ? ArgU32(*ks.memory(), ctx, 11U) : ArgGuestAddr(ctx, 11U);

  if (out_qos_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    std::vector<net::QosProbeResult> results;
    if (net::INetworkSystem* net = ks.network_system();
        net != nullptr && cxna > 0U && apxna_ptr != 0U) {
      const std::uint32_t clamped_count = std::min(cxna, max_qos_targets);
      std::vector<net::XnAddr> targets;
      std::vector<net::XnKid> kids;
      std::vector<net::XnKey> keys;
      targets.reserve(clamped_count);
      kids.reserve(clamped_count);
      keys.reserve(clamped_count);

      for (std::uint32_t i = 0U; i < clamped_count; ++i) {
        net::XnAddr xna{};
        const auto item_xna_ptr = ks.memory()->Read<std::uint32_t>(apxna_ptr + (i * 4U));
        if (item_xna_ptr != 0U) {
          GuestXnAddr gx{};
          ks.memory()->CopyFromGuest(&gx, item_xna_ptr, sizeof(gx));
          xna = FromGuestXnAddr(gx);
        }
        targets.push_back(xna);

        net::XnKid kid{};
        if (apxnkid_ptr != 0U) {
          const auto item_kid_ptr = ks.memory()->Read<std::uint32_t>(apxnkid_ptr + (i * 4U));
          if (item_kid_ptr != 0U) {
            ks.memory()->CopyFromGuest(kid.data(), item_kid_ptr, kid.size());
          }
        }
        kids.push_back(kid);

        net::XnKey key{};
        if (apxnkey_ptr != 0U) {
          const auto item_key_ptr = ks.memory()->Read<std::uint32_t>(apxnkey_ptr + (i * 4U));
          if (item_key_ptr != 0U) {
            ks.memory()->CopyFromGuest(key.data(), item_key_ptr, key.size());
          }
        }
        keys.push_back(key);
      }

      (void)net->QosLookup(targets, kids, keys, flags, &results);
      SyncLastError(ks, net->GetLastError());
    }

    // Pack XNQOS header + XNQOSINFO[] + trailing probe data into ONE kernel allocation so
    // NetDll_XNetQosRelease frees everything cleanly in a single FreeKernelMemory() call.
    std::size_t trailing_data_bytes = 0U;
    for (const net::QosProbeResult& r : results) {
      trailing_data_bytes += r.data.size();
    }
    const std::size_t header_and_infos =
        sizeof(GuestXnQosHeader) + (results.size() * sizeof(GuestXnQosInfo));
    const std::size_t alloc_size =
        std::max<std::size_t>(16U, header_and_infos + trailing_data_bytes);

    const std::uint32_t qos_guest_addr = ks.AllocateKernelMemory(alloc_size, 16U);
    if (qos_guest_addr != 0U) {
      GuestXnQosHeader hdr{};
      hdr.probes_count = static_cast<std::uint32_t>(results.size());
      hdr.probes_pending = 0U;
      ks.memory()->CopyToGuest(qos_guest_addr, &hdr, sizeof(hdr));

      std::uint32_t data_cursor = qos_guest_addr + static_cast<std::uint32_t>(header_and_infos);
      for (std::size_t i = 0U; i < results.size(); ++i) {
        const net::QosProbeResult& r = results[i];
        GuestXnQosInfo info{};
        info.flags = r.flags;
        info.reserved = r.reserved;
        info.probes_xmit = r.probes_xmit;
        info.probes_recv = r.probes_recv;
        info.cb_data = static_cast<std::uint16_t>(std::min<std::size_t>(r.data.size(), 65535U));
        if (!r.data.empty()) {
          info.pb_data = data_cursor;
          ks.memory()->CopyToGuest(data_cursor, r.data.data(), r.data.size());
          data_cursor += static_cast<std::uint32_t>(r.data.size());
        } else {
          info.pb_data = 0U;
        }
        info.rtt_min_ms = r.rtt_min_ms;
        info.rtt_med_ms = r.rtt_med_ms;
        info.up_bits_per_sec = r.up_bits_per_sec;
        info.down_bits_per_sec = r.down_bits_per_sec;

        const std::uint32_t info_va = qos_guest_addr +
                                      static_cast<std::uint32_t>(sizeof(GuestXnQosHeader)) +
                                      static_cast<std::uint32_t>(i * sizeof(GuestXnQosInfo));
        ks.memory()->CopyToGuest(info_va, &info, sizeof(info));
      }
    }
    ks.memory()->Write<std::uint32_t>(out_qos_ptr, qos_guest_addr);
  }

  if (event_handle != 0U && event_handle != x_invalid_handle_value) {
    if (ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(event_handle); ev) {
      (void)ev->Set();
    }
  }
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0047 (71): NetDll_XNetQosServiceLookup(caller, dwFlags, hEvent, ppxnqos)
void NetDll_XNetQosServiceLookup_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t event_handle = ArgU32(ctx, 2U);
  const std::uint32_t out_qos_ptr = ArgGuestAddr(ctx, 3U);

  if (out_qos_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_qos_ptr, sizeof(std::uint32_t),
                                      /*require_write=*/true)) {
    SyncLastError(ks, net::wsa_einval);
    ReturnU32(ctx, static_cast<std::uint32_t>(net::wsa_einval));
    return;
  }

  constexpr std::size_t alloc_size = sizeof(GuestXnQosHeader) + sizeof(GuestXnQosInfo);
  const std::uint32_t qos_guest_addr = ks.AllocateKernelMemory(alloc_size, 16U);
  if (qos_guest_addr == 0U) {
    SyncLastError(ks, net::wsa_enobufs);
    ReturnU32(ctx, static_cast<std::uint32_t>(net::wsa_enobufs));
    return;
  }

  const net::INetworkSystem* net = ks.network_system();
  const bool online_mode = (net != nullptr && net->mode() != net::NetworkMode::kOffline);

  GuestXnQosHeader hdr{};
  hdr.probes_count = 1U;
  hdr.probes_pending = 0U;
  ks.memory()->CopyToGuest(qos_guest_addr, &hdr, sizeof(hdr));

  GuestXnQosInfo info{};
  info.flags = static_cast<std::uint8_t>(
      online_mode ? (net::xnet_qos_flag_valid | net::xnet_qos_flag_available)
                  : net::xnet_qos_flag_valid);
  if (online_mode) {
    info.probes_xmit = 4U;
    info.probes_recv = 4U;
    info.rtt_min_ms = 1U;
    info.rtt_med_ms = 1U;
    info.up_bits_per_sec = 10'000'000U;
    info.down_bits_per_sec = 10'000'000U;
  }
  ks.memory()->CopyToGuest(qos_guest_addr + static_cast<std::uint32_t>(sizeof(GuestXnQosHeader)),
                           &info, sizeof(info));
  ks.memory()->Write<std::uint32_t>(out_qos_ptr, qos_guest_addr);

  const std::uint32_t clean_event = event_handle & ~1U;
  if (clean_event != 0U && event_handle != x_invalid_handle_value) {
    if (ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(clean_event); ev) {
      (void)ev->Set();
    }
  }
  SyncLastError(ks, 0);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0048 (72): NetDll_XNetQosRelease(caller, qos_ptr)
void NetDll_XNetQosRelease_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t qos_ptr = ArgGuestAddr(ctx, 1U);
  if (qos_ptr != 0U) {
    ks.FreeKernelMemory(qos_ptr);
  }
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0049 (73): NetDll_XNetGetTitleXnAddr(caller, out_xnaddr_ptr)
void NetDll_XNetGetTitleXnAddr_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t out_addr_ptr = ArgGuestAddr(ctx, 1U);
  if (const net::INetworkSystem* net = ks.network_system(); net != nullptr) {
    net::XnAddr addr{};
    const std::uint32_t flags = net->GetTitleXnAddr(&addr);
    if (out_addr_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
      const GuestXnAddr guest_addr = ToGuestXnAddr(addr);
      ks.memory()->CopyToGuest(out_addr_ptr, &guest_addr, sizeof(guest_addr));
    }
    ReturnU32(ctx, flags);
    return;
  }

  if (out_addr_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    const GuestXnAddr addr = MakeDefaultOfflineGuestXnAddr();
    ks.memory()->CopyToGuest(out_addr_ptr, &addr, sizeof(addr));
  }
  ReturnU32(ctx, net::xnet_get_xnaddr_static);
}

// Ordinal 0x004A (74): NetDll_XNetGetDebugXnAddr(caller, out_xnaddr_ptr)
void NetDll_XNetGetDebugXnAddr_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  NetDll_XNetGetTitleXnAddr_Shim(ks, ctx);
}

// Ordinal 0x004B (75): NetDll_XNetGetEthernetLinkStatus(caller)
void NetDll_XNetGetEthernetLinkStatus_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  if (const net::INetworkSystem* net = ks.network_system(); net != nullptr) {
    ReturnU32(ctx, net->GetEthernetLinkStatus());
    return;
  }
  ReturnU32(ctx, 0U);
}

// Ordinal 0x00C9 (201): BOOL NetDll_XHttpStartup(caller, reserved, reserved_ptr)
void NetDll_XHttpStartup_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnBool(ctx, true);
}

// Ordinal 0x00CA (202): void NetDll_XHttpShutdown(caller)
void NetDll_XHttpShutdown_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, 0U);
}

}  // namespace

std::size_t RegisterXamNetExports(KernelState& ks) {
  constexpr std::string_view lib = "xam.xex";
  detail::RegisterHleOrdinal(ks, lib, 0x0001U, "NetDll_WSAStartup", &NetDll_WSAStartup_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0002U, "NetDll_WSACleanup", &NetDll_WSACleanup_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0003U, "NetDll_socket", &NetDll_socket_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0004U, "NetDll_closesocket", &NetDll_closesocket_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0005U, "NetDll_shutdown", &NetDll_shutdown_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0006U, "NetDll_ioctlsocket", &NetDll_ioctlsocket_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0007U, "NetDll_setsockopt", &NetDll_setsockopt_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0008U, "NetDll_getsockopt", &NetDll_getsockopt_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0009U, "NetDll_getsockname", &NetDll_getsockname_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x000BU, "NetDll_bind", &NetDll_bind_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x000CU, "NetDll_connect", &NetDll_connect_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x000DU, "NetDll_listen", &NetDll_listen_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x000EU, "NetDll_accept", &NetDll_accept_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x000FU, "NetDll_select", &NetDll_select_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0010U, "NetDll_WSAEventSelect",
                             &NetDll_WSAEventSelect_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0011U, "NetDll_WSAGetOverlappedResult",
                             &NetDll_WSAGetOverlappedResult_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0012U, "NetDll_recv", &NetDll_recv_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0014U, "NetDll_recvfrom", &NetDll_recvfrom_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0015U, "NetDll_WSARecvFrom", &NetDll_WSARecvFrom_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0016U, "NetDll_send", &NetDll_send_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0018U, "NetDll_sendto", &NetDll_sendto_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0019U, "NetDll_WSASendTo", &NetDll_WSASendTo_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x001AU, "NetDll_inet_addr", &NetDll_inet_addr_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x001BU, "NetDll_WSAGetLastError",
                             &NetDll_WSAGetLastError_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x001CU, "NetDll_WSASetLastError",
                             &NetDll_WSASetLastError_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x001DU, "NetDll_WSACreateEvent",
                             &NetDll_WSACreateEvent_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x001EU, "NetDll_WSACloseEvent", &NetDll_WSACloseEvent_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x001FU, "NetDll_WSASetEvent", &NetDll_WSASetEvent_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0020U, "NetDll_WSAResetEvent", &NetDll_WSAResetEvent_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0024U, "NetDll_WSAStartupEx", &NetDll_WSAStartupEx_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0033U, "NetDll_XNetStartup", &NetDll_XNetStartup_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0034U, "NetDll_XNetCleanup", &NetDll_XNetCleanup_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0035U, "NetDll_XNetRandom", &NetDll_XNetRandom_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0036U, "NetDll_XNetCreateKey", &NetDll_XNetCreateKey_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0037U, "NetDll_XNetRegisterKey",
                             &NetDll_XNetRegisterKey_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0038U, "NetDll_XNetUnregisterKey",
                             &NetDll_XNetUnregisterKey_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0039U, "NetDll_XNetXnAddrToInAddr",
                             &NetDll_XNetXnAddrToInAddr_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x003CU, "NetDll_XNetInAddrToXnAddr",
                             &NetDll_XNetInAddrToXnAddr_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x003FU, "NetDll_XNetUnregisterInAddr",
                             &NetDll_XNetUnregisterInAddr_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0040U, "NetDll_XNetXnAddrToMachineId",
                             &NetDll_XNetXnAddrToMachineId_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0041U, "NetDll_XNetConnect", &NetDll_XNetConnect_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0042U, "NetDll_XNetGetConnectStatus",
                             &NetDll_XNetGetConnectStatus_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0043U, "NetDll_XNetDnsLookup", &NetDll_XNetDnsLookup_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0044U, "NetDll_XNetDnsRelease",
                             &NetDll_XNetDnsRelease_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0045U, "NetDll_XNetQosListen", &NetDll_XNetQosListen_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0046U, "NetDll_XNetQosLookup", &NetDll_XNetQosLookup_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0047U, "NetDll_XNetQosServiceLookup",
                             &NetDll_XNetQosServiceLookup_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0048U, "NetDll_XNetQosRelease",
                             &NetDll_XNetQosRelease_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0049U, "NetDll_XNetGetTitleXnAddr",
                             &NetDll_XNetGetTitleXnAddr_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x004AU, "NetDll_XNetGetDebugXnAddr",
                             &NetDll_XNetGetDebugXnAddr_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x004BU, "NetDll_XNetGetEthernetLinkStatus",
                             &NetDll_XNetGetEthernetLinkStatus_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0050U, "NetDll_XNetStartupEx", &NetDll_XNetStartupEx_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x00C9U, "NetDll_XHttpStartup", &NetDll_XHttpStartup_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x00CAU, "NetDll_XHttpShutdown", &NetDll_XHttpShutdown_Shim);
  detail::RegisterHleOrdinal(
      ks, lib, 0x0136U, "NetDll_XNetLogonGetTitleID",
      [](KernelState& state, cpu::ppc::PPCContext& ctx) { ReturnU32(ctx, state.title_id()); });
  return 55U;
}

namespace detail {

void ShutdownXamNet(KernelState& ks) {
  std::shared_ptr<WsaAsyncHubState> hub;
  {
    std::scoped_lock lock(WsaAsyncHubsMutex());
    if (const auto it = WsaAsyncHubs().find(&ks); it != WsaAsyncHubs().end()) {
      hub = it->second.lock();
      WsaAsyncHubs().erase(it);
    }
  }
  ks.object_table().UnregisterGuestObject(wsa_async_hub_anchor_key);
  if (hub != nullptr) {
    hub->Shutdown();
  }
}

}  // namespace detail

}  // namespace xello::kernel::xam
