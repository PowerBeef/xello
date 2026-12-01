// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xam.h"
#include "xello/kernel/xevent.h"

#include "xam_internal.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace xello::kernel::xam {

namespace {

// Standard Winsock / Xbox XNet error & status constants.
constexpr std::int32_t wsa_enotsock = 10038;
constexpr std::int32_t wsa_enetdown = 10050;
constexpr std::int32_t wsa_enetunreach = 10051;
constexpr std::int32_t wsa_enotconn = 10057;
constexpr std::int32_t wsa_host_not_found = 11001;
constexpr std::uint32_t invalid_socket_value = 0xFFFFFFFFU;

// XNET_GET_XNADDR_* status flags.
constexpr std::uint32_t xnet_get_xnaddr_static = 0x00000004U;
// XNET_CONNECT_STATUS_* constants (3 = LOST / offline).
constexpr std::uint32_t xnet_connect_status_lost = 0x00000003U;
// Loopback IPv4 in network byte order (127.0.0.1).
constexpr std::uint32_t offline_loopback_ipv4 = 0x7F000001U;

// Guest XNQOS header (16 bytes + 0 probe entries in offline mode).
struct GuestXnQosHeader {
  base::be<std::uint32_t> probes_count;
  base::be<std::uint32_t> probes_pending;
  base::be<std::uint32_t> reserved0;
  base::be<std::uint32_t> reserved1;
};
static_assert(sizeof(GuestXnQosHeader) == 16U);

// Ordinal 0x0001 (1): NetDll_WSAStartup(caller, version_req, wsa_data_ptr)
void NetDll_WSAStartup_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const auto version_req = static_cast<std::uint16_t>(ArgU32(ctx, 1U) & 0xFFFFU);
  const std::uint32_t wsa_data_ptr = ArgGuestAddr(ctx, 2U);

  if (wsa_data_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    GuestWsaData data{};
    data.version = (version_req != 0U) ? version_req : 0x0202U;
    data.high_version = 0x0202U;
    constexpr const char* desc = "Xello Offline Winsock 2.2";
    constexpr const char* status = "Offline";
    std::memcpy(data.description, desc, std::strlen(desc) + 1U);
    std::memcpy(data.system_status, status, std::strlen(status) + 1U);
    data.max_sockets = 0U;
    data.max_udp_dg = 0U;
    data.vendor_info_ptr = 0U;
    ks.memory()->CopyToGuest(wsa_data_ptr, &data, sizeof(data));
  }

  XamState& xam = GetXamState(ks);
  (void)xam.IncrementWsaRefCount();
  xam.set_wsa_last_error(0);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0002 (2): NetDll_WSACleanup(caller)
void NetDll_WSACleanup_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  XamState& xam = GetXamState(ks);
  (void)xam.DecrementWsaRefCount();
  xam.set_wsa_last_error(0);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0003 (3): NetDll_socket(caller, af, type, protocol)
void NetDll_socket_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  GetXamState(ks).set_wsa_last_error(wsa_enetdown);
  ReturnU32(ctx, invalid_socket_value);
}

// Ordinal 0x0004 (4): NetDll_closesocket(caller, sock)
void NetDll_closesocket_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t sock = ArgU32(ctx, 1U);
  if (sock == invalid_socket_value) {
    GetXamState(ks).set_wsa_last_error(wsa_enotsock);
    ReturnS32(ctx, -1);
    return;
  }
  GetXamState(ks).set_wsa_last_error(0);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0006 (6): NetDll_ioctlsocket(caller, sock, cmd, argp)
void NetDll_ioctlsocket_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  GetXamState(ks).set_wsa_last_error(wsa_enotsock);
  ReturnS32(ctx, -1);
}

// Ordinal 0x0007 (7): NetDll_setsockopt(caller, sock, level, optname, optval, optlen)
void NetDll_setsockopt_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  GetXamState(ks).set_wsa_last_error(wsa_enotsock);
  ReturnS32(ctx, -1);
}

// Ordinal 0x000B (11): NetDll_bind(caller, sock, addr, addrlen)
void NetDll_bind_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  GetXamState(ks).set_wsa_last_error(wsa_enetdown);
  ReturnS32(ctx, -1);
}

// Ordinal 0x000C (12): NetDll_connect(caller, sock, addr, addrlen)
void NetDll_connect_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  GetXamState(ks).set_wsa_last_error(wsa_enetunreach);
  ReturnS32(ctx, -1);
}

// Ordinal 0x000F (15): NetDll_select(caller, nfds, readfds, writefds, exceptfds, timeout)
void NetDll_select_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  if (ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    for (const std::uint32_t arg_idx : {2U, 3U, 4U}) {
      const std::uint32_t fd_set_ptr = ArgGuestAddr(ctx, arg_idx);
      if (fd_set_ptr != 0U) {
        ks.memory()->Write<std::uint32_t>(fd_set_ptr, 0U);
      }
    }
  }
  GetXamState(ks).set_wsa_last_error(0);
  ReturnU32(ctx, 0U);
}

// Ordinal 0x0012 (18): NetDll_recv(caller, sock, buf, len, flags)
void NetDll_recv_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  GetXamState(ks).set_wsa_last_error(wsa_enotconn);
  ReturnS32(ctx, -1);
}

// Ordinal 0x0016 (22): NetDll_send(caller, sock, buf, len, flags)
void NetDll_send_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  GetXamState(ks).set_wsa_last_error(wsa_enotconn);
  ReturnS32(ctx, -1);
}

// Ordinal 0x001B (27): NetDll_WSAGetLastError()
void NetDll_WSAGetLastError_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  if (const XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
    ReturnS32(ctx, cur->wsa_last_error());
    return;
  }
  ReturnS32(ctx, GetXamState(ks).wsa_last_error());
}

// Ordinal 0x001C (28): NetDll_WSASetLastError(error_code)
void NetDll_WSASetLastError_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::int32_t err = ArgS32(ctx, 0U);
  if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
    cur->set_wsa_last_error(err);
  }
  GetXamState(ks).set_wsa_last_error(err);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0033 (51): NetDll_XNetStartup(caller, params_ptr)
void NetDll_XNetStartup_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  (void)GetXamState(ks).IncrementXNetRefCount();
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0034 (52): NetDll_XNetCleanup(caller)
void NetDll_XNetCleanup_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  (void)GetXamState(ks).DecrementXNetRefCount();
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

// Ordinal 0x003C (60): NetDll_XNetInAddrToXnAddr(caller, in_addr, out_xnaddr_ptr, out_xnkid_ptr)
void NetDll_XNetInAddrToXnAddr_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t in_addr = ArgU32(ctx, 1U);
  const std::uint32_t out_xnaddr_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t out_xnkid_ptr = ArgGuestAddr(ctx, 3U);

  if (in_addr == offline_loopback_ipv4 && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    if (out_xnaddr_ptr != 0U) {
      GuestXnAddr addr{};
      addr.ina = offline_loopback_ipv4;
      addr.ina_online = 0U;
      addr.port_online = 0U;
      addr.ab_enet[0] = 0x00U;
      addr.ab_enet[1] = 0x50U;
      addr.ab_enet[2] = 0xF2U;
      addr.ab_enet[3] = 0x58U;
      addr.ab_enet[4] = 0x4DU;
      addr.ab_enet[5] = 0x01U;
      ks.memory()->CopyToGuest(out_xnaddr_ptr, &addr, sizeof(addr));
    }
    if (out_xnkid_ptr != 0U) {
      ks.memory()->ZeroGuest(out_xnkid_ptr, 8U);
    }
    ReturnU32(ctx, x_error_success);
    return;
  }

  GetXamState(ks).set_wsa_last_error(wsa_host_not_found);
  ReturnU32(ctx, static_cast<std::uint32_t>(wsa_host_not_found));
}

// Ordinal 0x0042 (66): NetDll_XNetGetConnectStatus(caller, in_addr)
void NetDll_XNetGetConnectStatus_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, xnet_connect_status_lost);
}

// Ordinal 0x0045 (69): NetDll_XNetQosListen(caller, xnkid, data, data_size, bits_per_sec, flags)
void NetDll_XNetQosListen_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0046 (70): NetDll_XNetQosLookup(caller, cXa, apxna, apxnkid, apxnkey, cIna, aina,
//                                           adwServiceId, dwBitsPerSec, dwFlags, hEvent, pxnqos)
void NetDll_XNetQosLookup_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t event_handle =
      (ks.memory() != nullptr) ? ArgU32(*ks.memory(), ctx, 10U) : ArgU32(ctx, 10U);
  const std::uint32_t out_qos_ptr =
      (ks.memory() != nullptr) ? ArgU32(*ks.memory(), ctx, 11U) : ArgGuestAddr(ctx, 11U);

  if (out_qos_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    const std::uint32_t qos_guest_addr = ks.AllocateKernelMemory(sizeof(GuestXnQosHeader), 16U);
    if (qos_guest_addr != 0U) {
      GuestXnQosHeader hdr{};
      hdr.probes_count = 0U;
      hdr.probes_pending = 0U;
      ks.memory()->CopyToGuest(qos_guest_addr, &hdr, sizeof(hdr));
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
  if (out_addr_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    GuestXnAddr addr{};
    addr.ina = offline_loopback_ipv4;
    addr.ina_online = 0U;
    addr.port_online = 0U;
    addr.ab_enet[0] = 0x00U;
    addr.ab_enet[1] = 0x50U;
    addr.ab_enet[2] = 0xF2U;
    addr.ab_enet[3] = 0x58U;
    addr.ab_enet[4] = 0x4DU;
    addr.ab_enet[5] = 0x01U;
    ks.memory()->CopyToGuest(out_addr_ptr, &addr, sizeof(addr));
  }
  ReturnU32(ctx, xnet_get_xnaddr_static);
}

// Ordinal 0x004B (75): NetDll_XNetGetEthernetLinkStatus(caller) -> offline = 0
void NetDll_XNetGetEthernetLinkStatus_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, 0U);
}

// Ordinal 0x00C9 (201): BOOL NetDll_XHttpStartup(caller, reserved, reserved_ptr)
// Initializes the offline Xbox 360 XHttp subsystem (returns TRUE on success).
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
  detail::RegisterHleOrdinal(ks, lib, 0x0006U, "NetDll_ioctlsocket", &NetDll_ioctlsocket_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0007U, "NetDll_setsockopt", &NetDll_setsockopt_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x000BU, "NetDll_bind", &NetDll_bind_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x000CU, "NetDll_connect", &NetDll_connect_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x000FU, "NetDll_select", &NetDll_select_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0012U, "NetDll_recv", &NetDll_recv_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0016U, "NetDll_send", &NetDll_send_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x001BU, "NetDll_WSAGetLastError",
                             &NetDll_WSAGetLastError_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x001CU, "NetDll_WSASetLastError",
                             &NetDll_WSASetLastError_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0033U, "NetDll_XNetStartup", &NetDll_XNetStartup_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0034U, "NetDll_XNetCleanup", &NetDll_XNetCleanup_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0035U, "NetDll_XNetRandom", &NetDll_XNetRandom_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x003CU, "NetDll_XNetInAddrToXnAddr",
                             &NetDll_XNetInAddrToXnAddr_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0042U, "NetDll_XNetGetConnectStatus",
                             &NetDll_XNetGetConnectStatus_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0045U, "NetDll_XNetQosListen", &NetDll_XNetQosListen_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0046U, "NetDll_XNetQosLookup", &NetDll_XNetQosLookup_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0048U, "NetDll_XNetQosRelease",
                             &NetDll_XNetQosRelease_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0049U, "NetDll_XNetGetTitleXnAddr",
                             &NetDll_XNetGetTitleXnAddr_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x004BU, "NetDll_XNetGetEthernetLinkStatus",
                             &NetDll_XNetGetEthernetLinkStatus_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x00C9U, "NetDll_XHttpStartup", &NetDll_XHttpStartup_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x00CAU, "NetDll_XHttpShutdown", &NetDll_XHttpShutdown_Shim);
  return 25U;
}

}  // namespace xello::kernel::xam
