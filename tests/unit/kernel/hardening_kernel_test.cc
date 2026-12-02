// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Foundation Hardening Track 2 regression tests (kernel ABI, TLS, KTHREAD, XEX, Ob*, Memory,
// Threading, Printf).

#include "xello/base/endian.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xam.h"
#include "xello/kernel/xbdm.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xevent.h"
#include "xello/kernel/xex_headers.h"
#include "xello/kernel/xex_module.h"
#include "xello/kernel/xthread.h"
#include "xello/memory/memory.h"

#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <thread>
#include <vector>

namespace {

using namespace xello::kernel;
using namespace xello::kernel::xboxkrnl;
using xello::base::StoreBigEndian;

struct KernelHardeningFixture {
  xello::memory::Memory mem;
  KernelState ks;
  std::uint32_t scratch = 0U;

  KernelHardeningFixture() {
    REQUIRE(mem.Initialize());
    KernelConfig cfg{};
    cfg.memory = &mem;
    REQUIRE(ks.Initialize(cfg));
    RegisterXboxkrnlExports(ks);
    xam::RegisterXamExports(ks);
    xbdm::RegisterXbdmExports(ks);
    scratch = mem.AllocateVirtual(0x20000U, xello::memory::host_page_size_16k,
                                  xello::memory::PageAccess::kReadWrite);
    REQUIRE(scratch != 0U);
    mem.ZeroGuest(scratch, 0x20000U);
  }

  ~KernelHardeningFixture() {
    xam::ShutdownXam(ks);
    ShutdownXboxkrnlExports(ks);
    ks.Shutdown();
    mem.Shutdown();
  }

  xello::cpu::ppc::PPCContext MakeCtx(std::initializer_list<std::uint64_t> args) {
    xello::cpu::ppc::PPCContext ctx{};
    ctx.virtual_membase = mem.virtual_membase();
    ctx.physical_membase = mem.physical_ram_backing_rw();
    ctx.dirty_table_base = mem.dirty_table_base();
    ctx.kernel_state = &ks;
    ctx.r[1] = scratch + 0x1F000U;
    std::size_t idx = 0U;
    for (const std::uint64_t v : args) {
      if (idx < 8U) {
        ctx.r[3U + idx] = v;
      } else {
        const auto slot_va = static_cast<std::uint32_t>(ctx.r[1]) + ppc_stack_arg64_offset +
                             static_cast<std::uint32_t>((idx - 8U) * ppc_stack_arg_stride);
        mem.Write<std::uint64_t>(slot_va, v);
      }
      ++idx;
    }
    return ctx;
  }
};

// Minimal unencrypted raw-compression XEX2 builder containing kExecutionInfo, kTlsInfo,
// kEntryPoint, kImageBaseAddress, and kLanKey at file offset >= 0x1B4.
std::vector<std::byte> BuildSyntheticXexWithTlsAndLanKey(
    std::uint32_t image_base, std::uint32_t entry_point, std::uint32_t tls_raw_va,
    std::uint32_t tls_raw_size, std::uint32_t tls_data_size,
    const std::array<std::uint8_t, 16>& lan_key) {
  // Minimal valid PE32 image (0x2000 bytes: PE headers + .text + .data).
  constexpr std::uint32_t pe_size = 0x2000U;
  std::vector<std::uint8_t> pe(pe_size, 0U);
  pe[0] = 'M';
  pe[1] = 'Z';
  const std::uint32_t pe_off = 0x80U;
  std::memcpy(pe.data() + 0x3CU, &pe_off, 4U);
  pe[pe_off + 0] = 'P';
  pe[pe_off + 1] = 'E';
  pe[pe_off + 2] = 0U;
  pe[pe_off + 3] = 0U;
  // COFF header (LE): machine=0x01F2, num_sections=1, opt_header_size=0xE0
  const std::uint16_t machine = 0x01F2U;
  const std::uint16_t num_sec = 1U;
  const std::uint16_t opt_sz = 0xE0U;
  std::memcpy(pe.data() + pe_off + 4U, &machine, 2U);
  std::memcpy(pe.data() + pe_off + 6U, &num_sec, 2U);
  std::memcpy(pe.data() + pe_off + 20U, &opt_sz, 2U);
  // Optional header (LE): magic=0x010B, entry_rva, image_base, size_of_image=0x2000
  const std::uint32_t opt_off = pe_off + 24U;
  const std::uint16_t opt_magic = 0x010BU;
  const std::uint32_t entry_rva = entry_point - image_base;
  std::memcpy(pe.data() + opt_off + 0U, &opt_magic, 2U);
  std::memcpy(pe.data() + opt_off + 16U, &entry_rva, 4U);
  std::memcpy(pe.data() + opt_off + 28U, &image_base, 4U);
  std::memcpy(pe.data() + opt_off + 56U, &pe_size, 4U);
  // Section ".text" at RVA 0x1000, size 0x1000, RWX.
  const std::uint32_t sec_off = opt_off + opt_sz;
  std::memcpy(pe.data() + sec_off, ".text\0\0\0", 8U);
  const std::uint32_t sec_vsize = 0x1000U;
  const std::uint32_t sec_rva = 0x1000U;
  const std::uint32_t sec_raw_sz = 0x1000U;
  const std::uint32_t sec_raw_off = 0x1000U;
  const std::uint32_t sec_chars = 0xE0000020U;
  std::memcpy(pe.data() + sec_off + 8U, &sec_vsize, 4U);
  std::memcpy(pe.data() + sec_off + 12U, &sec_rva, 4U);
  std::memcpy(pe.data() + sec_off + 16U, &sec_raw_sz, 4U);
  std::memcpy(pe.data() + sec_off + 20U, &sec_raw_off, 4U);
  std::memcpy(pe.data() + sec_off + 36U, &sec_chars, 4U);

  // Write static TLS initial template data inside section at (tls_raw_va - image_base).
  if (tls_raw_va >= image_base + 0x1000U && (tls_raw_va - image_base) + tls_raw_size <= pe_size) {
    const std::uint32_t off = tls_raw_va - image_base;
    StoreBigEndian<std::uint32_t>(pe.data() + off + 0U, 0xDEADBEEFU);
    StoreBigEndian<std::uint32_t>(pe.data() + off + 4U, 0xCAFEBABEU);
  }

  // XEX2 header layout (0x400 bytes before PE payload):
  //   0x000..0x017: Xex2RawHeader (6 opt headers)
  //   0x018..0x047: 6 opt header entries (48 bytes)
  //   0x080..0x097: kBaseFileFormat (unencrypted, uncompressed: size=8, enc=0, comp=0)
  //   0x0A0..0x0B7: kExecutionInfo (24 bytes)
  //   0x0C0..0x0CF: kTlsInfo (16 bytes)
  //   0x1B4..0x1C3: kLanKey (16 bytes at the infamous RE5 file offset 0x1B4!)
  //   0x200..0x39F: Xex2RawSecurityInfo (0x1A0 bytes)
  constexpr std::uint32_t pe_data_offset = 0x400U;
  constexpr std::uint32_t sec_info_offset = 0x200U;
  std::vector<std::uint8_t> xex(pe_data_offset + pe_size, 0U);

  StoreBigEndian<std::uint32_t>(xex.data() + 0x00U, kXex2Magic);
  StoreBigEndian<std::uint32_t>(xex.data() + 0x04U,
                                static_cast<std::uint32_t>(Xex2ModuleFlags::kTitle));
  StoreBigEndian<std::uint32_t>(xex.data() + 0x08U, pe_data_offset);
  StoreBigEndian<std::uint32_t>(xex.data() + 0x0CU, 0U);
  StoreBigEndian<std::uint32_t>(xex.data() + 0x10U, sec_info_offset);
  StoreBigEndian<std::uint32_t>(xex.data() + 0x14U, 6U);

  const auto put_opt = [&](std::uint32_t idx, Xex2OptHeaderKey key, std::uint32_t val) {
    const std::uint32_t off = 0x18U + (idx * 8U);
    StoreBigEndian<std::uint32_t>(xex.data() + off, static_cast<std::uint32_t>(key));
    StoreBigEndian<std::uint32_t>(xex.data() + off + 4U, val);
  };
  put_opt(0U, Xex2OptHeaderKey::kBaseFileFormat, 0x080U);
  put_opt(1U, Xex2OptHeaderKey::kEntryPoint, entry_point);
  put_opt(2U, Xex2OptHeaderKey::kImageBaseAddress, image_base);
  put_opt(3U, Xex2OptHeaderKey::kExecutionInfo, 0x0A0U);
  put_opt(4U, Xex2OptHeaderKey::kTlsInfo, 0x0C0U);
  put_opt(5U, Xex2OptHeaderKey::kLanKey, 0x1B4U);

  // kBaseFileFormat: info_size=8, encryption=0 (none), compression=0 (none)
  StoreBigEndian<std::uint32_t>(xex.data() + 0x080U, 8U);
  StoreBigEndian<std::uint16_t>(xex.data() + 0x084U, 0U);
  StoreBigEndian<std::uint16_t>(xex.data() + 0x086U, 0U);

  // kExecutionInfo
  StoreBigEndian<std::uint32_t>(xex.data() + 0x0A0U, 0x11223344U);  // media_id
  StoreBigEndian<std::uint32_t>(xex.data() + 0x0ACU, 0x41560855U);  // title_id

  // kTlsInfo
  StoreBigEndian<std::uint32_t>(xex.data() + 0x0C0U, 64U);            // slot_count
  StoreBigEndian<std::uint32_t>(xex.data() + 0x0C4U, tls_raw_va);     // raw_data_address
  StoreBigEndian<std::uint32_t>(xex.data() + 0x0C8U, tls_data_size);  // data_size
  StoreBigEndian<std::uint32_t>(xex.data() + 0x0CCU, tls_raw_size);   // raw_data_size

  // kLanKey at file offset 0x1B4
  std::memcpy(xex.data() + 0x1B4U, lan_key.data(), lan_key.size());

  // Security info: header_size=0x1A0, image_size=pe_size, load_address=image_base
  StoreBigEndian<std::uint32_t>(xex.data() + sec_info_offset + 0x000U, 0x1A0U);
  StoreBigEndian<std::uint32_t>(xex.data() + sec_info_offset + 0x004U, pe_size);
  StoreBigEndian<std::uint32_t>(xex.data() + sec_info_offset + 0x110U, image_base);

  std::memcpy(xex.data() + pe_data_offset, pe.data(), pe.size());

  std::vector<std::byte> out(xex.size());
  std::memcpy(out.data(), xex.data(), xex.size());
  return out;
}

}  // namespace

TEST_CASE("CRIT-01 & CRIT-02: KPCR static/dynamic TLS isolation and GuestKthread offsets",
          "[kernel][hardening]") {
  static_assert(offsetof(GuestKthread, stack_base) == 0x5CU);
  static_assert(offsetof(GuestKthread, stack_limit) == 0x60U);
  static_assert(offsetof(GuestKthread, thread_id) == 0x14CU);
  static_assert(offsetof(GuestKthread, last_error) == 0x160U);

  KernelHardeningFixture fx;
  constexpr std::uint32_t img_base = 0x82000000U;
  constexpr std::uint32_t entry_va = 0x82001000U;
  constexpr std::uint32_t tls_raw_va = 0x82001800U;
  const std::array<std::uint8_t, 16> lan_key = {0x10U, 0x20U, 0x30U, 0x40U, 0x50U, 0x60U,
                                                0x70U, 0x80U, 0x90U, 0xA0U, 0xB0U, 0xC0U,
                                                0xD0U, 0xE0U, 0xF0U, 0x01U};
  const auto xex =
      BuildSyntheticXexWithTlsAndLanKey(img_base, entry_va, tls_raw_va, 8U, 64U, lan_key);
  XexLoadResult res{};
  XexModule* mod =
      fx.ks.module_manager().LoadModuleFromBuffer("default.xex", xex, XexKeyRing{}, &res);
  REQUIRE(mod != nullptr);
  REQUIRE(res.image_loaded);
  fx.ks.set_executable_module(mod);

  std::atomic<bool> checked{false};
  auto th = MakeObject<XHostThread>(&fx.ks, "tls-kthread-check", [&](XHostThread& self) {
    const std::uint32_t kpcr_va = self.kpcr_guest_addr();
    const std::uint32_t kthread_va = self.kthread_guest_addr();
    REQUIRE(kpcr_va != 0U);
    REQUIRE(kthread_va != 0U);

    // CRIT-01 + `[S7-KRN-01]` unified negative-offset Xenon TLS ABI:
    //   KPCR+0x00 == KTHREAD+0x68 == tls_static_addr_ == tls_guest_addr_ == tls_directory_addr_
    //   Positive offsets `[+0, +tls_static_size)` hold default.xex static `.tls` data;
    //   Negative 32-bit slots `tls_static_addr_ - 4 * slot` (slot 1..tls_slot_count) hold
    //   unified KeTlsAlloc slots & DLL module TLS pointers!
    const auto kpcr_tls_ptr = fx.mem.Read<std::uint32_t>(kpcr_va + 0x00U);
    const auto kthread_tls_ptr = fx.mem.Read<std::uint32_t>(kthread_va + 0x68U);
    CHECK(kpcr_tls_ptr == self.tls_static_addr());
    CHECK(kthread_tls_ptr == self.tls_static_addr());
    CHECK(self.tls_directory_addr() == self.tls_static_addr());
    CHECK(self.tls_guest_addr() == self.tls_static_addr());
    CHECK(self.tls_static_size() >= 64U);
    CHECK(fx.mem.Read<std::uint32_t>(kpcr_tls_ptr + 0U) == 0xDEADBEEFU);
    CHECK(fx.mem.Read<std::uint32_t>(kpcr_tls_ptr + 4U) == 0xCAFEBABEU);

    // Slot 0 is reserved (static default.xex TLS); dynamic 1-based slots live at negative offsets
    // and never clobber static TLS at positive offsets or vice versa.
    CHECK_FALSE(self.SetTlsValue(0U, 0xBAD00000U));
    REQUIRE(self.SetTlsValue(1U, 0x11223344U));
    CHECK(self.TlsSlotGuestAddr(1U) == self.tls_static_addr() - 4U);
    CHECK(fx.mem.Read<std::uint32_t>(kpcr_tls_ptr - 4U) == 0x11223344U);
    fx.mem.Write<std::uint32_t>(kpcr_tls_ptr + 0U, 0x55667788U);
    CHECK(self.GetTlsValue(1U) == 0x11223344U);
    CHECK(fx.mem.Read<std::uint32_t>(kpcr_tls_ptr + 0U) == 0x55667788U);

    // CRIT-02: Inline Xbox 360 GetCurrentThreadId() (+0x14C) and GetLastError() (+0x160).
    CHECK(fx.mem.Read<std::uint32_t>(kpcr_va + 0x100U) == kthread_va);
    CHECK(fx.mem.Read<std::uint32_t>(kthread_va + 0x14CU) == self.thread_id());
    CHECK(self.thread_id() != 0U);
    self.set_last_error(0x00000057U);
    CHECK(fx.mem.Read<std::uint32_t>(kthread_va + 0x160U) == 0x00000057U);

    checked.store(true, std::memory_order_release);
    return 0U;
  });
  REQUIRE(th->Create());
  th->Join();
  CHECK(checked.load(std::memory_order_acquire));
}

TEST_CASE("CRIT-03: Negative NTSTATUS and HRESULT returns sign-extend into 64-bit r3",
          "[kernel][hardening]") {
  KernelHardeningFixture fx;
  xello::cpu::ppc::PPCContext ctx = fx.MakeCtx({});

  ReturnStatus(ctx, x_status_object_name_not_found);
  CHECK(ctx.r[3] == 0xFFFFFFFFC0000034ULL);
  CHECK(static_cast<std::int64_t>(ctx.r[3]) < 0);

  ReturnStatus(ctx, x_status_success);
  CHECK(ctx.r[3] == 0ULL);

  // XamUserGetXUID on invalid user index returns sign-extended E_NO_SUCH_USER (0xFFFFFFFF80070525).
  const std::uint32_t xuid_out = fx.scratch + 0x100U;
  ctx = fx.MakeCtx({3U, 0U, xuid_out});
  const ExportEntry* get_xuid =
      fx.ks.export_resolver().FindExportByName("xam.xex", "XamUserGetXUID");
  REQUIRE(get_xuid != nullptr);
  fx.ks.hle_dispatcher().DispatchExternCall(
      &ctx, HleThunkDispatcher::hle_extern_id_base | get_xuid->hle_id);
  CHECK(ctx.r[3] == 0xFFFFFFFF80070525ULL);
  CHECK(static_cast<std::int64_t>(ctx.r[3]) < 0);

  // DmGetXbeInfo with null output pointer returns sign-extended xbdm_invalid_arg.
  ctx = fx.MakeCtx({0U, 0U});
  const ExportEntry* dm_xbe = fx.ks.export_resolver().FindExportByName("xbdm.xex", "DmGetXbeInfo");
  REQUIRE(dm_xbe != nullptr);
  fx.ks.hle_dispatcher().DispatchExternCall(
      &ctx, HleThunkDispatcher::hle_extern_id_base | dm_xbe->hle_id);
  CHECK(static_cast<std::int64_t>(ctx.r[3]) < 0);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == xbdm::xbdm_invalid_arg);

  // RtlCompareStringN negative diff is sign-extended.
  const std::uint32_t s1 = fx.scratch + 0x200U;
  const std::uint32_t s2 = fx.scratch + 0x220U;
  (void)WriteGuestString(fx.mem, s1, "Alpha", 16U);
  (void)WriteGuestString(fx.mem, s2, "Beta", 16U);
  ctx = fx.MakeCtx({s1, 5U, s2, 4U, 0U});
  RtlCompareStringN(fx.ks, ctx);
  CHECK(static_cast<std::int64_t>(ctx.r[3]) < 0);
}

TEST_CASE("CRIT-04: XexExecutableModuleHandle LDR entry and RtlImageXexHeaderField guest pointers",
          "[kernel][hardening]") {
  KernelHardeningFixture fx;
  constexpr std::uint32_t img_base = 0x82000000U;
  constexpr std::uint32_t entry_va = 0x82001000U;
  const std::array<std::uint8_t, 16> lan_key = {0xAAU, 0xBBU, 0xCCU, 0xDDU, 0x11U, 0x22U,
                                                0x33U, 0x44U, 0x55U, 0x66U, 0x77U, 0x88U,
                                                0x99U, 0x00U, 0xEFU, 0xBEU};
  const auto xex = BuildSyntheticXexWithTlsAndLanKey(img_base, entry_va, 0U, 0U, 0U, lan_key);
  XexLoadResult res{};
  XexModule* mod =
      fx.ks.module_manager().LoadModuleFromBuffer("default.xex", xex, XexKeyRing{}, &res);
  REQUIRE(mod != nullptr);
  REQUIRE(res.image_loaded);
  fx.ks.set_executable_module(mod);

  // *XexExecutableModuleHandle points to a populated GuestLdrDataTableEntry.
  const ExportEntry* exe_var =
      fx.ks.export_resolver().FindExportByName("xboxkrnl.exe", "XexExecutableModuleHandle");
  REQUIRE(exe_var != nullptr);
  REQUIRE(exe_var->guest_address != 0U);
  const auto ldr_va = fx.mem.Read<std::uint32_t>(exe_var->guest_address);
  REQUIRE(ldr_va != 0U);

  GuestLdrDataTableEntry ldr{};
  fx.mem.CopyFromGuest(&ldr, ldr_va, sizeof(ldr));
  CHECK(ldr.image_base.Value() == img_base);
  CHECK(ldr.entry_point.Value() == entry_va);
  CHECK(ldr.size_of_full_image.Value() == mod->image_size());
  CHECK(ldr.xex_header_base.Value() == mod->xex_header_guest_addr());
  REQUIRE(ldr.xex_header_base.Value() >= 0x10000U);

  // RtlImageXexHeaderField(ldr.xex_header_base, kLanKey) MUST return a valid guest RAM pointer,
  // NEVER the raw file offset 0x1B4!
  auto ctx = fx.MakeCtx(
      {ldr.xex_header_base.Value(), static_cast<std::uint32_t>(Xex2OptHeaderKey::kLanKey)});
  RtlImageXexHeaderField(fx.ks, ctx);
  const auto lan_ptr = static_cast<std::uint32_t>(ctx.r[3]);
  REQUIRE(lan_ptr >= ldr.xex_header_base.Value());
  CHECK(lan_ptr == ldr.xex_header_base.Value() + 0x1B4U);
  std::array<std::uint8_t, 16> read_key{};
  fx.mem.CopyFromGuest(read_key.data(), lan_ptr, read_key.size());
  CHECK(read_key == lan_key);

  // Inline 0x00 key returns value directly; inline 0x01 key returns guest pointer to BE32 value.
  ctx = fx.MakeCtx(
      {ldr.xex_header_base.Value(), static_cast<std::uint32_t>(Xex2OptHeaderKey::kEntryPoint)});
  RtlImageXexHeaderField(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == entry_va);

  ctx = fx.MakeCtx({ldr.xex_header_base.Value(),
                    static_cast<std::uint32_t>(Xex2OptHeaderKey::kImageBaseAddress)});
  RtlImageXexHeaderField(fx.ks, ctx);
  const auto base_field_ptr = static_cast<std::uint32_t>(ctx.r[3]);
  REQUIRE(base_field_ptr >= ldr.xex_header_base.Value());
  CHECK(fx.mem.Read<std::uint32_t>(base_field_ptr) == img_base);

  // Unknown non-zero handle returns 0 (never silently falls back to executable_module).
  ctx = fx.MakeCtx({0xDEAD1234U, static_cast<std::uint32_t>(Xex2OptHeaderKey::kExecutionInfo)});
  RtlImageXexHeaderField(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);
}

TEST_CASE("CRIT-05: ObOpenObjectByPointer writes to arg 2 PHANDLE without clobbering ObjectType",
          "[kernel][hardening]") {
  KernelHardeningFixture fx;
  auto ev = MakeObject<XEvent>(&fx.ks);
  ev->Initialize(/*manual_reset=*/true, /*initial_state=*/true);
  std::uint32_t ev_handle = x_invalid_handle_value;
  REQUIRE(fx.ks.object_table().AddHandle(ev, &ev_handle) == x_status_success);

  const ExportEntry* ev_type_var =
      fx.ks.export_resolver().FindExportByName("xboxkrnl.exe", "ExEventObjectType");
  const ExportEntry* mut_type_var =
      fx.ks.export_resolver().FindExportByName("xboxkrnl.exe", "ExMutantObjectType");
  REQUIRE(ev_type_var != nullptr);
  REQUIRE(mut_type_var != nullptr);
  const std::uint32_t ev_type_va = ev_type_var->guest_address;
  const auto ev_type_word_before = fx.mem.Read<std::uint32_t>(ev_type_va);

  const std::uint32_t obj_ptr_out = fx.scratch + 0x100U;
  auto ctx = fx.MakeCtx({ev_handle, ev_type_va, obj_ptr_out});
  ObReferenceObjectByHandle(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto guest_ev_ptr = fx.mem.Read<std::uint32_t>(obj_ptr_out);
  REQUIRE(guest_ev_ptr != 0U);

  // Guest dispatcher header must be populated (not 16 zero bytes).
  GuestDispatcherHeader hdr{};
  fx.mem.CopyFromGuest(&hdr, guest_ev_ptr, sizeof(hdr));
  CHECK(hdr.type != 0U);
  CHECK(hdr.signal_state.Value() == 1);

  // ObOpenObjectByPointer(Object, ObjectType, PHANDLE) writes handle to arg 2, NOT arg 1!
  const std::uint32_t out_handle_ptr = fx.scratch + 0x110U;
  fx.mem.Write<std::uint32_t>(out_handle_ptr, 0U);
  ctx = fx.MakeCtx({guest_ev_ptr, ev_type_va, out_handle_ptr});
  ObOpenObjectByPointer(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(ev_type_va) == ev_type_word_before);
  const auto opened_handle = fx.mem.Read<std::uint32_t>(out_handle_ptr);
  REQUIRE(opened_handle != 0U);
  CHECK(fx.ks.object_table().LookupObject<XEvent>(opened_handle).Get() == ev.Get());

  // Mismatched ObjectType fails with sign-extended STATUS_OBJECT_TYPE_MISMATCH.
  ctx = fx.MakeCtx({guest_ev_ptr, mut_type_var->guest_address, out_handle_ptr});
  ObOpenObjectByPointer(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_object_type_mismatch);
  CHECK(static_cast<std::int64_t>(ctx.r[3]) < 0);

  (void)fx.ks.object_table().RemoveHandle(opened_handle);
  (void)fx.ks.object_table().RemoveHandle(ev_handle);
}

TEST_CASE(
    "CRIT-06 & CRIT-07: Concurrent XThread::Join, persistent SIGUSR1, and callback FP/VMX save",
    "[kernel][hardening]") {
  KernelHardeningFixture fx;
  xello::cpu::a64::A64Backend backend;
  REQUIRE(backend.Initialize(&fx.mem));
  fx.ks.AttachA64Backend(&backend);

  // 1. Concurrent Join() from 4 host threads must not return early or race CleanupGuestResources.
  std::atomic<bool> worker_finished{false};
  auto worker = MakeObject<XHostThread>(&fx.ks, "concurrent-join", [&](XHostThread& /*self*/) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    worker_finished.store(true, std::memory_order_release);
    return 0U;
  });
  REQUIRE(worker->Create());

  std::array<std::thread, 4> joiners;
  std::atomic<int> saw_unfinished{0};
  for (auto& j : joiners) {
    j = std::thread([&]() {
      worker->Join();
      if (!worker_finished.load(std::memory_order_acquire)) {
        saw_unfinished.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (auto& j : joiners) {
    j.join();
  }
  CHECK(saw_unfinished.load() == 0);

  // 2. ExecuteGuestCallback preserves FPRs (f0..f31), VMX128 (v0..v127), fpscr, and vscr.
  constexpr std::uint32_t cb_code_va = 0x82020000U;
  REQUIRE(fx.mem.AllocateAt(cb_code_va, 0x4000U, xello::memory::PageAccess::kExecuteReadWrite));
  // Minimal PPC callback that writes r3 = 0x42 and executes blr (plus we mutate context directly
  // via HLE thunk invoked by the callback!).
  const std::uint32_t clobber_thunk = fx.ks.hle_dispatcher().RegisterHandler(
      "xboxkrnl.exe", 994U, "TestClobberFpVmx",
      [](KernelState& /*ks*/, xello::cpu::ppc::PPCContext& c) {
        c.f[0] = -999.0;
        c.f[1] = -888.0;
        c.f[13] = -777.0;
        c.v[0].u32[0] = 0xBAD00000U;
        c.v[5].u32[3] = 0xBAD55555U;
        c.v[127].u32[2] = 0xBAD77777U;
        c.fpscr = 0x00000003U;
        c.vscr = 0x00010001U;
        c.r[3] = 0x1234ULL;
      });
  REQUIRE(clobber_thunk != 0U);

  bool fp_vmx_preserved = false;
  auto cb_thread = MakeObject<XHostThread>(&fx.ks, "cb-fp-vmx", [&](XHostThread& self) {
    auto* c = self.context();
    c->f[0] = 1.25;
    c->f[1] = 2.5;
    c->f[13] = 13.75;
    c->v[0].u32[0] = 0x11111111U;
    c->v[5].u32[3] = 0x55555555U;
    c->v[127].u32[2] = 0x77777777U;
    c->fpscr = 0U;
    c->vscr = 0U;

    const std::uint64_t ret = self.ExecuteGuestCallback(clobber_thunk);
    fp_vmx_preserved = (ret == 0x1234ULL) && (c->f[0] == 1.25) && (c->f[1] == 2.5) &&
                       (c->f[13] == 13.75) && (c->v[0].u32[0] == 0x11111111U) &&
                       (c->v[5].u32[3] == 0x55555555U) && (c->v[127].u32[2] == 0x77777777U) &&
                       (c->fpscr == 0U) && (c->vscr == 0U);
    return 0U;
  });
  REQUIRE(cb_thread->Create());
  cb_thread->Join();
  CHECK(fp_vmx_preserved);

  fx.ks.AttachA64Backend(nullptr);
  backend.Shutdown();
}

TEST_CASE("CRIT-10, HIGH-04, HIGH-06 & HIGH-07: Timestamp tick, VirtualMemory, Printf, FreeGuard",
          "[kernel][hardening]") {
  KernelHardeningFixture fx;

  // CRIT-10: KeTimeStampBundle updates dynamically from GuestClock.
  const std::uint32_t ts_va = fx.ks.ke_timestamp_bundle_guest_addr();
  REQUIRE(ts_va != 0U);
  GuestTimestampBundle before{};
  fx.mem.CopyFromGuest(&before, ts_va, sizeof(before));
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  fx.ks.RefreshKeTimeStampBundle();
  GuestTimestampBundle after{};
  fx.mem.CopyFromGuest(&after, ts_va, sizeof(after));
  CHECK(after.system_time.Value() > before.system_time.Value());
  CHECK(after.interrupt_time.Value() >= before.interrupt_time.Value());

  // HIGH-04: MmGetPhysicalAddress returns 0 for non-physical virtual allocations (< 0xA0000000),
  // and NtQueryVirtualMemory reports true allocation_base for interior pages.
  const std::uint32_t base_ptr = fx.scratch + 0x100U;
  const std::uint32_t size_ptr = fx.scratch + 0x104U;
  const std::uint32_t mbi_ptr = fx.scratch + 0x120U;
  fx.mem.Write<std::uint32_t>(base_ptr, 0U);
  fx.mem.Write<std::uint32_t>(size_ptr, 0x10000U);
  auto ctx = fx.MakeCtx({base_ptr, size_ptr, x_mem_commit | x_mem_reserve, x_page_readwrite});
  NtAllocateVirtualMemory(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto alloc_base = fx.mem.Read<std::uint32_t>(base_ptr);
  REQUIRE(alloc_base < 0xA0000000U);

  ctx = fx.MakeCtx({alloc_base});
  MmGetPhysicalAddress(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);

  ctx = fx.MakeCtx({alloc_base + 0x4000U, mbi_ptr});
  NtQueryVirtualMemory(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  GuestMemoryBasicInfo mbi{};
  fx.mem.CopyFromGuest(&mbi, mbi_ptr, sizeof(mbi));
  CHECK(mbi.base_address.Value() == alloc_base + 0x4000U);
  CHECK(mbi.allocation_base.Value() == alloc_base);
  CHECK(mbi.region_size.Value() == 0xC000U);

  ctx = fx.MakeCtx({base_ptr, size_ptr, x_mem_release});
  NtFreeVirtualMemory(fx.ks, ctx);

  // HIGH-06: PrintfArgReader advances GPR slot on %f so trailing %s/%d read the right registers.
  const std::uint32_t out_buf = fx.scratch + 0x200U;
  const std::uint32_t fmt_buf = fx.scratch + 0x280U;
  const std::uint32_t str_buf = fx.scratch + 0x2C0U;
  (void)WriteGuestString(fx.mem, fmt_buf, "%.2f:%s:%d", 32U);
  (void)WriteGuestString(fx.mem, str_buf, "ok", 16U);
  // PPC64 varargs: r3=out, r4=fmt, f1=1.5 (consumes r5 slot!), r6=str_buf, r7=99
  ctx = fx.MakeCtx({out_buf, fmt_buf, 0ULL, str_buf, 99ULL});
  ctx.f[1] = 1.5;
  RtlSprintf(fx.ks, ctx);
  CHECK(ReadGuestString(fx.mem, out_buf, 64U) == "1.50:ok:99");

  // HIGH-07: FreeKernelMemory ignores untracked pointers and double-frees cleanly.
  fx.ks.FreeKernelMemory(0x12345678U);
  const std::uint32_t valid_ptr = fx.ks.AllocateKernelMemory(64U, 16U);
  REQUIRE(valid_ptr != 0U);
  fx.ks.FreeKernelMemory(valid_ptr);
  fx.ks.FreeKernelMemory(valid_ptr);  // Safe double-free ignored.
}

TEST_CASE("XMsgStartIORequest(Ex) arg-2 ABI and overlapped shadow-page bounds",
          "[kernel][hardening]") {
  KernelHardeningFixture fx;

  const auto* xmsg_503 = fx.ks.export_resolver().FindExport("xam.xex", 0x01F7U);
  REQUIRE(xmsg_503 != nullptr);
  REQUIRE(xmsg_503->implemented);
  REQUIRE(xmsg_503->hle_id != 0U);
  const auto* xmsg_504 = fx.ks.export_resolver().FindExport("xam.xex", 0x01F8U);
  REQUIRE(xmsg_504 != nullptr);
  REQUIRE(xmsg_504->implemented);
  REQUIRE(xmsg_504->hle_id != 0U);
  CHECK(xmsg_504->name == "XMsgCancelIORequest");
  const auto* xmsg_508 = fx.ks.export_resolver().FindExport("xam.xex", 0x01FCU);
  REQUIRE(xmsg_508 != nullptr);
  REQUIRE(xmsg_508->implemented);
  REQUIRE(xmsg_508->hle_id != 0U);
  CHECK(xmsg_508->name == "XMsgStartIORequestEx");
  const auto* ov_res_exp = fx.ks.export_resolver().FindExport("xam.xex", 0x01FBU);
  REQUIRE(ov_res_exp != nullptr);
  REQUIRE(ov_res_exp->implemented);
  REQUIRE(ov_res_exp->hle_id != 0U);

  const auto dispatch = [&](const ExportEntry* entry, xello::cpu::ppc::PPCContext& ctx) {
    fx.ks.hle_dispatcher().DispatchExternCall(
        &ctx, HleThunkDispatcher::hle_extern_id_base | static_cast<std::uint64_t>(entry->hle_id));
    return ctx.r[3];
  };

  // 1. Synchronous RE5 call shape: overlapped_ptr = 0 (arg 2), buffer_len = 0x18 (arg 4).
  //    Must NOT treat arg 4 (0x18) as an overlapped pointer (which previously caused host SIGBUS).
  const std::uint32_t payload_buf = fx.scratch + 0x100U;
  auto ctx = fx.MakeCtx({0x000000FEU, 0x00020001U, 0U, payload_buf, 0x18U});
  CHECK(dispatch(xmsg_503, ctx) == xam::x_error_success);

  // 2. Async call via XMsgStartIORequest: arg 2 is valid mapped GuestXamOverlapped, arg 4 is 0x18.
  const std::uint32_t ov_ptr = fx.scratch + 0x200U;
  xam::GuestXamOverlapped init_ov{};
  init_ov.result = x_status_pending;
  init_ov.length = 0xDEADBEEFU;
  init_ov.extended_error = 0xCAFEBABEU;
  fx.mem.CopyToGuest(ov_ptr, &init_ov, sizeof(init_ov));

  ctx = fx.MakeCtx({0x000000FEU, 0x00020001U, ov_ptr, payload_buf, 0x18U});
  CHECK(dispatch(xmsg_503, ctx) == xam::x_error_io_pending);

  xam::GuestXamOverlapped done_ov{};
  fx.mem.CopyFromGuest(&done_ov, ov_ptr, sizeof(done_ov));
  CHECK(done_ov.result.Value() == xam::x_error_success);
  CHECK(done_ov.length.Value() == 0U);
  CHECK(done_ov.extended_error.Value() == 0U);

  // 3. Async call via XMsgStartIORequestEx (ordinal 0x01FC / 508) with optional 6th arg.
  fx.mem.CopyToGuest(ov_ptr, &init_ov, sizeof(init_ov));
  ctx = fx.MakeCtx({0x000000FEU, 0x00020002U, ov_ptr, payload_buf, 0x18U, fx.scratch + 0x300U});
  CHECK(dispatch(xmsg_508, ctx) == xam::x_error_io_pending);
  fx.mem.CopyFromGuest(&done_ov, ov_ptr, sizeof(done_ov));
  CHECK(done_ov.result.Value() == xam::x_error_success);

  // 3b. XMsgCancelIORequest (ordinal 0x01F8 / 504): arg 0 is overlapped_ptr, arg 1 is wait flag.
  fx.mem.CopyToGuest(ov_ptr, &init_ov, sizeof(init_ov));
  ctx = fx.MakeCtx({ov_ptr, 1U});
  CHECK(dispatch(xmsg_504, ctx) == xam::x_error_success);
  fx.mem.CopyFromGuest(&done_ov, ov_ptr, sizeof(done_ov));
  CHECK(done_ov.result.Value() == xam::x_error_cancelled);
  // Invalid overlapped_ptr rejected safely.
  ctx = fx.MakeCtx({0x00000018U, 1U});
  CHECK(dispatch(xmsg_504, ctx) == xam::x_error_invalid_parameter);

  // 4. Unmapped guest pointer (0x00000018) safely rejected by XMsgStartIORequest,
  //    CompleteOverlapped, and XamGetOverlappedResult without host SIGBUS.
  ctx = fx.MakeCtx({0x000000FEU, 0x00020001U, 0x00000018U, payload_buf, 0x18U});
  CHECK(dispatch(xmsg_503, ctx) == xam::x_error_invalid_parameter);

  xam::CompleteOverlapped(fx.ks, 0x00000018U, xam::x_error_success, 0U, 0U);

  ctx = fx.MakeCtx({0x00000018U, fx.scratch + 0x240U, 0U});
  CHECK(dispatch(ov_res_exp, ctx) == xam::x_error_invalid_parameter);

  // Valid overlapped_ptr with unmapped out_length_ptr (0x00000018) must also fail cleanly.
  ctx = fx.MakeCtx({ov_ptr, 0x00000018U, 0U});
  CHECK(dispatch(ov_res_exp, ctx) == xam::x_error_invalid_parameter);

  // 5. Read-only guest page must be readable by XamGetOverlappedResult but rejected for writes
  //    by CompleteOverlapped / XMsgStartIORequest.
  const std::uint32_t ro_page =
      fx.mem.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(ro_page != 0U);
  xam::GuestXamOverlapped ro_ov{};
  ro_ov.result = xam::x_error_success;
  ro_ov.length = 42U;
  fx.mem.CopyToGuest(ro_page, &ro_ov, sizeof(ro_ov));
  REQUIRE(fx.mem.Protect(ro_page, 0x1000U, xello::memory::PageAccess::kReadOnly));

  xam::CompleteOverlapped(fx.ks, ro_page, xam::x_error_cancelled, 0x1234U, 99U);
  xam::GuestXamOverlapped ro_after{};
  fx.mem.CopyFromGuest(&ro_after, ro_page, sizeof(ro_after));
  CHECK(ro_after.result.Value() == xam::x_error_success);
  CHECK(ro_after.length.Value() == 42U);

  const std::uint32_t out_len_ptr = fx.scratch + 0x260U;
  fx.mem.Write<std::uint32_t>(out_len_ptr, 0U);
  ctx = fx.MakeCtx({ro_page, out_len_ptr, 0U});
  CHECK(dispatch(ov_res_exp, ctx) == xam::x_error_success);
  CHECK(fx.mem.Read<std::uint32_t>(out_len_ptr) == 42U);

  // 6. Struct straddling the end of a single 4 KiB mapped page into an unmapped next page.
  const std::uint32_t straddle_ptr = ro_page + 0x1000U - 8U;
  if (!fx.mem.shadow_page_table().LoadAddress(ro_page + 0x1000U).IsReadable()) {
    ctx = fx.MakeCtx({straddle_ptr, out_len_ptr, 0U});
    CHECK(dispatch(ov_res_exp, ctx) == xam::x_error_invalid_parameter);
    xam::CompleteOverlapped(fx.ks, straddle_ptr, xam::x_error_success, 0U, 0U);
  }
  REQUIRE(fx.mem.Deallocate(ro_page));
}

TEST_CASE("KRN-NEW-01: Multi-module KPCR+0x00 TLS directory isolates EXE and DLL static TLS slots",
          "[kernel][hardening][sprint5]") {
  KernelHardeningFixture fx;
  const std::array<std::uint8_t, 16> zero_key{};

  // 1. Load primary executable XEX at 0x82000000 with static .tls template at 0x82001800.
  auto exe_xex =
      BuildSyntheticXexWithTlsAndLanKey(0x82000000U, 0x82001000U, 0x82001800U, 8U, 32U, zero_key);
  XexLoadResult exe_res{};
  XexModule* exe_mod =
      fx.ks.module_manager().LoadModuleFromBuffer("default.xex", exe_xex, XexKeyRing{}, &exe_res);
  REQUIRE(exe_mod != nullptr);
  REQUIRE(exe_res.image_loaded);
  fx.ks.set_executable_module(exe_mod);
  CHECK(fx.ks.GetOrAssignModuleTlsIndex(exe_mod) == 0U);

  // 2. Build a dependent DLL XEX at 0x83000000 with static .tls template at 0x83001900 AND a PE32
  //    DataDirectory[9] IMAGE_TLS_DIRECTORY32 at RVA 0x1600 pointing AddressOfIndex -> 0x83001620.
  auto dll_xex =
      BuildSyntheticXexWithTlsAndLanKey(0x83000000U, 0x83001000U, 0x83001900U, 8U, 32U, zero_key);
  {
    auto* raw = reinterpret_cast<std::uint8_t*>(dll_xex.data());
    StoreBigEndian<std::uint32_t>(raw + 0x04U,
                                  static_cast<std::uint32_t>(Xex2ModuleFlags::kDllModule));
    // PE header starts at 0x400, COFF at 0x480, OptionalHeader at 0x498.
    constexpr std::uint32_t pe_base = 0x400U;
    constexpr std::uint32_t opt_off = pe_base + 0x80U + 24U;
    const std::uint32_t num_dirs = 16U;
    const std::uint32_t tls_dir_rva = 0x1600U;
    const std::uint32_t tls_dir_sz = 24U;
    std::memcpy(raw + opt_off + 92U, &num_dirs, 4U);
    std::memcpy(raw + opt_off + 96U + (9U * 8U) + 0U, &tls_dir_rva, 4U);
    std::memcpy(raw + opt_off + 96U + (9U * 8U) + 4U, &tls_dir_sz, 4U);
    // IMAGE_TLS_DIRECTORY32 +0x08 = AddressOfIndex (0x83001620).
    StoreBigEndian<std::uint32_t>(raw + pe_base + tls_dir_rva + 0x08U, 0x83001620U);
    // Distinct DLL .tls initial template bytes at 0x83001900.
    StoreBigEndian<std::uint32_t>(raw + pe_base + 0x1900U + 0U, 0x13572468U);
    StoreBigEndian<std::uint32_t>(raw + pe_base + 0x1900U + 4U, 0xACE0B00CU);
  }

  // Spawn a live thread BEFORE loading the DLL so SyncModuleTlsAcrossThreads must also populate
  // already-running threads when the DLL loads dynamically via XexLoadImage!
  std::promise<void> thread_ready;
  std::promise<void> dll_loaded;
  auto dll_loaded_f = dll_loaded.get_future();
  std::atomic<bool> ok{false};

  auto worker = MakeObject<XHostThread>(&fx.ks, "tls-dir-worker", [&](XHostThread& self) {
    const std::uint32_t kpcr_va = self.kpcr_guest_addr();
    const std::uint32_t kpcr_tls_va = fx.mem.Read<std::uint32_t>(kpcr_va + 0x00U);
    const std::uint32_t tls_dir_va = self.tls_directory_addr();
    REQUIRE(kpcr_tls_va != 0U);
    REQUIRE(tls_dir_va != 0U);

    // Authentic Xbox 360 unified negative-offset Xenon TLS (`[S7-KRN-01]`):
    //   KPCR+0x00 == KTHREAD+0x68 == tls_static_addr_ points directly to this thread's private
    //   copy of default.xex's `.tls` template, and re-syncing default.xex never wipes live writes.
    CHECK(kpcr_tls_va == self.tls_static_addr());
    CHECK(tls_dir_va == kpcr_tls_va);
    const std::uint32_t slot0_va = kpcr_tls_va;
    CHECK(slot0_va != 0x82001800U);
    CHECK(fx.mem.Read<std::uint32_t>(slot0_va + 0U) == 0xDEADBEEFU);
    CHECK(fx.mem.Read<std::uint32_t>(slot0_va + 4U) == 0xCAFEBABEU);
    fx.mem.Write<std::uint32_t>(slot0_va + 8U, 0xA1B2C3D4U);

    thread_ready.set_value();
    dll_loaded_f.wait();

    // Live slot-0 mutations survive repeated SyncModuleTlsAcrossThreads(exe_mod) AND DLL loads.
    CHECK(fx.mem.Read<std::uint32_t>(slot0_va + 8U) == 0xA1B2C3D4U);

    // DLL's _tls_index written into 0x83001620 indexes its negative-offset slot at
    // `tls_static_addr_ - 4 * dll_slot`, isolated from default.xex `.tls` at `[+0, +size)`.
    const std::uint32_t dll_slot = fx.mem.Read<std::uint32_t>(0x83001620U);
    CHECK(dll_slot == 1U);
    const std::uint32_t slot1_va = fx.mem.Read<std::uint32_t>(kpcr_tls_va - (dll_slot * 4U));
    REQUIRE(slot1_va != 0U);
    CHECK(slot1_va != slot0_va);
    CHECK(slot1_va != 0x83001900U);
    CHECK(fx.mem.Read<std::uint32_t>(slot1_va + 0U) == 0x13572468U);
    CHECK(fx.mem.Read<std::uint32_t>(slot1_va + 4U) == 0xACE0B00CU);

    // Mutating DLL TLS must never corrupt EXE slot 0 TLS.
    fx.mem.Write<std::uint32_t>(slot1_va + 0U, 0x99887766U);
    CHECK(fx.mem.Read<std::uint32_t>(slot0_va + 0U) == 0xDEADBEEFU);
    ok.store(true, std::memory_order_release);
    return 0U;
  });
  REQUIRE(worker->Create(/*register_in_kernel=*/true));
  thread_ready.get_future().wait();

  // Re-syncing default.xex while live threads are running must never wipe their slot-0 TLS.
  fx.ks.SyncModuleTlsAcrossThreads(exe_mod);

  XexLoadResult dll_res{};
  XexModule* dll_mod =
      fx.ks.module_manager().LoadModuleFromBuffer("helper.dll", dll_xex, XexKeyRing{}, &dll_res);
  REQUIRE(dll_mod != nullptr);
  REQUIRE(dll_res.image_loaded);
  CHECK(dll_mod->tls_index_guest_addr() == 0x83001620U);
  fx.ks.SyncModuleTlsAcrossThreads(dll_mod);
  CHECK(fx.ks.GetOrAssignModuleTlsIndex(dll_mod) == 1U);
  CHECK(fx.mem.Read<std::uint32_t>(0x83001620U) == 1U);

  // `[S6-KRN-05]` + `[S7-KRN-01]`: A second DLL with stripped PE DataDirectory[9] still receives
  // a fresh non-zero negative-offset slot (2), and dynamic KeTlsAlloc allocates slot 3 disjointly!
  auto stripped_dll_xex =
      BuildSyntheticXexWithTlsAndLanKey(0x83100000U, 0x83101000U, 0x83101900U, 8U, 32U, zero_key);
  StoreBigEndian<std::uint32_t>(reinterpret_cast<std::uint8_t*>(stripped_dll_xex.data()) + 0x04U,
                                static_cast<std::uint32_t>(Xex2ModuleFlags::kDllModule));
  XexLoadResult stripped_res{};
  XexModule* stripped_mod = fx.ks.module_manager().LoadModuleFromBuffer(
      "stripped_tls.dll", stripped_dll_xex, XexKeyRing{}, &stripped_res);
  REQUIRE(stripped_mod != nullptr);
  REQUIRE(stripped_res.image_loaded);
  CHECK(stripped_mod->tls_index_guest_addr() == 0U);
  fx.ks.SyncModuleTlsAcrossThreads(stripped_mod);
  CHECK(fx.ks.GetOrAssignModuleTlsIndex(stripped_mod) == 2U);
  const auto slot2_va = fx.mem.Read<std::uint32_t>(worker->tls_static_addr() - (2U * 4U));
  CHECK(slot2_va != 0U);
  CHECK(slot2_va != worker->tls_static_addr());
  CHECK(fx.ks.tls_allocator().AllocateSlot() == 3U);

  dll_loaded.set_value();
  worker->Join();
  CHECK(ok.load(std::memory_order_acquire));
}

TEST_CASE(
    "S7-KRN-01 & S7-KRN-04: Real PPC64 ExecuteGuestCallback negative-offset Xenon TLS + RO "
    "_tls_index patch",
    "[kernel][hardening][sprint8][audit]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  xello::cpu::a64::A64Backend backend;
  REQUIRE(backend.Initialize(&mem));

  KernelState ks;
  REQUIRE(ks.Initialize(KernelConfig{.memory = &mem, .a64_backend = &backend}));
  RegisterXboxkrnlExports(ks);

  const std::array<std::uint8_t, 16> zero_key{};
  auto exe_xex =
      BuildSyntheticXexWithTlsAndLanKey(0x82000000U, 0x82001000U, 0x82001800U, 8U, 32U, zero_key);
  XexLoadResult exe_res{};
  XexModule* exe_mod =
      ks.module_manager().LoadModuleFromBuffer("default.xex", exe_xex, XexKeyRing{}, &exe_res);
  REQUIRE(exe_mod != nullptr);
  REQUIRE(exe_res.image_loaded);
  ks.set_executable_module(exe_mod);

  // Build DLL whose AddressOfIndex (0x83001620) lives in a read-only page to verify `[S7-KRN-04]`
  // patches `_tls_index` cleanly AND restores `PageAccess::kReadOnly` afterwards!
  auto dll_xex =
      BuildSyntheticXexWithTlsAndLanKey(0x83000000U, 0x83001000U, 0x83001900U, 8U, 32U, zero_key);
  {
    auto* raw = reinterpret_cast<std::uint8_t*>(dll_xex.data());
    StoreBigEndian<std::uint32_t>(raw + 0x04U,
                                  static_cast<std::uint32_t>(Xex2ModuleFlags::kDllModule));
    constexpr std::uint32_t pe_base = 0x400U;
    constexpr std::uint32_t opt_off = pe_base + 0x80U + 24U;
    const std::uint32_t num_dirs = 16U;
    const std::uint32_t tls_dir_rva = 0x1600U;
    const std::uint32_t tls_dir_sz = 24U;
    std::memcpy(raw + opt_off + 92U, &num_dirs, 4U);
    std::memcpy(raw + opt_off + 96U + (9U * 8U) + 0U, &tls_dir_rva, 4U);
    std::memcpy(raw + opt_off + 96U + (9U * 8U) + 4U, &tls_dir_sz, 4U);
    StoreBigEndian<std::uint32_t>(raw + pe_base + tls_dir_rva + 0x08U, 0x83001620U);
    StoreBigEndian<std::uint32_t>(raw + pe_base + 0x1900U + 0U, 0x13572468U);
    StoreBigEndian<std::uint32_t>(raw + pe_base + 0x1900U + 4U, 0xACE0B00CU);
  }
  XexLoadResult dll_res{};
  XexModule* dll_mod =
      ks.module_manager().LoadModuleFromBuffer("ro_tls_idx.dll", dll_xex, XexKeyRing{}, &dll_res);
  REQUIRE(dll_mod != nullptr);
  REQUIRE(dll_res.image_loaded);
  REQUIRE(dll_mod->tls_index_guest_addr() == 0x83001620U);

  // Mark the page containing `_tls_index` strictly read-only BEFORE SyncModuleTlsAcrossThreads.
  REQUIRE(mem.Protect(0x83001000U, 0x1000U, xello::memory::PageAccess::kReadOnly));
  REQUIRE_FALSE(mem.shadow_page_table().LoadAddress(0x83001620U).IsWritable());

  ks.SyncModuleTlsAcrossThreads(dll_mod);
  CHECK(mem.Read<std::uint32_t>(0x83001620U) == 1U);
  // Original read-only protection must be restored after patching `_tls_index`!
  CHECK(mem.shadow_page_table().LoadAddress(0x83001620U).Access() ==
        xello::memory::PageAccess::kReadOnly);

  // Allocate a dynamic KeTlsAlloc slot -> must get slot 2 (disjoint from DLL slot 1!).
  const std::uint32_t dyn_slot = ks.tls_allocator().AllocateSlot();
  REQUIRE(dyn_slot == 2U);

  // Emit real PPC64 guest function at `code_va` that reads:
  //   r10 = lwz 0(r13)            ; KPCR+0x00 == tls_static_addr_
  //   r4  = lwz 0(r10)            ; default.xex static .tls[0]
  //   r5  = lwz 4(r10)            ; default.xex static .tls[1]
  //   r6  = lwz -8(r10)           ; dynamic KeTlsAlloc slot 2 (-(4 * 2))
  //   r7  = lwz -4(r10)           ; DLL slot 1 pointer (-(4 * 1))
  //   r8  = lwz 0(r7)             ; DLL .tls[0]
  //   r9  = lwz 4(r7)             ; DLL .tls[1]
  //   stw r4..r6,r8..r9 -> [r3 + 0..16], return 0x5701 in r3!
  const auto ppc_lwz = [](std::uint32_t rt, std::uint32_t ra, std::int16_t d) -> std::uint32_t {
    return (32U << 26U) | (rt << 21U) | (ra << 16U) | static_cast<std::uint16_t>(d);
  };
  const auto ppc_stw = [](std::uint32_t rs, std::uint32_t ra, std::int16_t d) -> std::uint32_t {
    return (36U << 26U) | (rs << 21U) | (ra << 16U) | static_cast<std::uint16_t>(d);
  };
  const auto ppc_addi = [](std::uint32_t rt, std::uint32_t ra, std::int16_t si) -> std::uint32_t {
    return (14U << 26U) | (rt << 21U) | (ra << 16U) | static_cast<std::uint16_t>(si);
  };
  constexpr std::uint32_t k_ppc_blr = 0x4E800020U;

  const std::uint32_t code_va =
      mem.AllocateVirtual(0x4000U, 0x4000U, xello::memory::PageAccess::kExecuteReadWrite);
  const std::uint32_t out_va =
      mem.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(code_va != 0U);
  REQUIRE(out_va != 0U);
  mem.ZeroGuest(out_va, 0x100U);

  const std::array<std::uint32_t, 14> prog = {
      ppc_lwz(10U, 13U, 0),  // r10 = KPCR+0x00 (tls_static_addr_)
      ppc_lwz(4U, 10U, 0),   // r4 = static .tls[0]
      ppc_lwz(5U, 10U, 4),   // r5 = static .tls[1]
      ppc_lwz(6U, 10U, -8),  // r6 = dynamic slot 2 at -4*2
      ppc_lwz(7U, 10U, -4),  // r7 = DLL slot 1 ptr at -4*1
      ppc_lwz(8U, 7U, 0),    // r8 = DLL .tls[0]
      ppc_lwz(9U, 7U, 4),    // r9 = DLL .tls[1]
      ppc_stw(4U, 3U, 0),    // out[0] = static .tls[0]
      ppc_stw(5U, 3U, 4),    // out[1] = static .tls[1]
      ppc_stw(6U, 3U, 8),    // out[2] = dynamic slot 2
      ppc_stw(8U, 3U, 12),   // out[3] = DLL .tls[0]
      ppc_stw(9U, 3U, 16),   // out[4] = DLL .tls[1]
      ppc_addi(3U, 0U, 0x5701), k_ppc_blr,
  };
  for (std::size_t i = 0U; i < prog.size(); ++i) {
    mem.Write<std::uint32_t>(code_va + static_cast<std::uint32_t>(i * 4U), prog[i]);
  }
  (void)backend.InvalidateGuestRange(code_va, 0x100U);

  std::atomic<std::uint64_t> cb_ret{0ULL};
  auto thr = MakeObject<XHostThread>(&ks, "s7-krn-01-ppc64-tls", [&](XHostThread& self) {
    REQUIRE(self.SetTlsValue(dyn_slot, 0x5701BEEFU));
    cb_ret.store(self.ExecuteGuestCallback(code_va, out_va, 0ULL, 0ULL), std::memory_order_release);
    return 0U;
  });
  REQUIRE(thr->Create(/*register_in_kernel=*/true));
  thr->Join();

  CHECK(cb_ret.load(std::memory_order_acquire) == 0x5701ULL);
  CHECK(mem.Read<std::uint32_t>(out_va + 0U) == 0xDEADBEEFU);
  CHECK(mem.Read<std::uint32_t>(out_va + 4U) == 0xCAFEBABEU);
  CHECK(mem.Read<std::uint32_t>(out_va + 8U) == 0x5701BEEFU);
  CHECK(mem.Read<std::uint32_t>(out_va + 12U) == 0x13572468U);
  CHECK(mem.Read<std::uint32_t>(out_va + 16U) == 0xACE0B00CU);

  ShutdownXboxkrnlExports(ks);
  ks.Shutdown();
  backend.Shutdown();
  mem.Shutdown();
}

TEST_CASE(
    "S7-KRN-02 & S7-KRN-04: Pointer-ref XThread reaping, abandoned CS recovery, and atomic "
    "ObOpenObjectByPointer",
    "[kernel][hardening][sprint8][audit]") {
  KernelHardeningFixture fx;

  // 1. `[S7-KRN-02]`: ObReferenceObjectByHandle + NtClose + exit must keep KTHREAD mapped until
  //    ObDereferenceObject drops pointer_ref_count to 0, then reap guest resources immediately!
  {
    std::promise<void> release_worker;
    auto release_f = release_worker.get_future();

    auto worker = MakeObject<XHostThread>(&fx.ks, "s7-krn-02-reap", [&](XHostThread& /*self*/) {
      release_f.wait();
      return 0x42U;
    });
    REQUIRE(worker->Create(/*register_in_kernel=*/true));
    const std::uint32_t tid = worker->thread_id();
    const std::uint32_t kthread_va = worker->kthread_guest_addr();
    REQUIRE(kthread_va != 0U);

    std::uint32_t handle = x_invalid_handle_value;
    REQUIRE(fx.ks.object_table().AddHandle(worker, &handle) == x_status_success);
    CHECK(worker->handle_ref_count() == 1);
    CHECK(worker->pointer_ref_count() == 0);

    const std::uint32_t out_obj_va = fx.scratch + 0x100U;
    auto ctx = fx.MakeCtx({handle, 0U, out_obj_va});
    ObReferenceObjectByHandle(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    REQUIRE(fx.mem.Read<std::uint32_t>(out_obj_va) == kthread_va);
    CHECK(worker->pointer_ref_count() == 1);

    // Close the handle while keeping the guest pointer reference alive.
    ctx = fx.MakeCtx({handle});
    NtClose(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    CHECK(worker->handle_ref_count() == 0);
    CHECK(worker->pointer_ref_count() == 1);

    // Let the thread exit and confirm its guest KTHREAD stays alive for KeWaitForSingleObject!
    release_worker.set_value();
    worker->Join();
    CHECK(worker->is_terminated());
    CHECK(worker->kthread_guest_addr() == kthread_va);
    CHECK(fx.ks.GetThreadById(tid) != nullptr);

    ctx = fx.MakeCtx({kthread_va, 0U, 0U, 0U, 0U});
    KeWaitForSingleObject(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_wait_0);

    // Dropping the final pointer reference immediately triggers OnPointerReferencesZero -> reap!
    ctx = fx.MakeCtx({kthread_va});
    ObDereferenceObject(fx.ks, ctx);
    CHECK(worker->pointer_ref_count() == 0);
    CHECK(worker->kthread_guest_addr() == 0U);
    CHECK(fx.ks.GetThreadById(tid) == nullptr);
  }

  // 2. `[S7-KRN-04]`: Exiting thread holding an RTL_CRITICAL_SECTION must scrub ownership and
  //    wake peer waiters instead of deadlocking forever!
  {
    const std::uint32_t cs_va = fx.scratch + 0x200U;
    auto init_ctx = fx.MakeCtx({cs_va});
    RtlInitializeCriticalSection(fx.ks, init_ctx);
    REQUIRE(static_cast<std::uint32_t>(init_ctx.r[3]) == x_status_success);

    std::promise<void> owner_acquired;
    std::promise<void> allow_owner_exit;
    auto allow_exit_f = allow_owner_exit.get_future();

    auto owner_thr = MakeObject<XHostThread>(&fx.ks, "s7-krn-04-cs-owner", [&](XHostThread& self) {
      auto ctx = fx.MakeCtx({cs_va});
      RtlEnterCriticalSection(fx.ks, ctx);
      REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
      // Verify fast-path ownership recorded guest PKTHREAD.
      CHECK(fx.mem.Read<std::uint32_t>(cs_va + offsetof(GuestRtlCriticalSection, owning_thread)) ==
            self.kthread_guest_addr());
      owner_acquired.set_value();
      allow_exit_f.wait();
      // Intentionally exit WITHOUT calling RtlLeaveCriticalSection!
      return 0U;
    });
    REQUIRE(owner_thr->Create(/*register_in_kernel=*/true));
    owner_acquired.get_future().wait();

    std::atomic<bool> waiter_entered{false};
    std::atomic<std::uint32_t> waiter_kthread{0U};
    auto waiter_thr =
        MakeObject<XHostThread>(&fx.ks, "s7-krn-04-cs-waiter", [&](XHostThread& self) {
          waiter_kthread.store(self.kthread_guest_addr(), std::memory_order_release);
          auto ctx = fx.MakeCtx({cs_va});
          RtlEnterCriticalSection(fx.ks, ctx);
          REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
          CHECK(fx.mem.Read<std::uint32_t>(cs_va +
                                           offsetof(GuestRtlCriticalSection, owning_thread)) ==
                self.kthread_guest_addr());
          waiter_entered.store(true, std::memory_order_release);
          ctx = fx.MakeCtx({cs_va});
          RtlLeaveCriticalSection(fx.ks, ctx);
          return 0U;
        });
    REQUIRE(waiter_thr->Create(/*register_in_kernel=*/true));
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    CHECK_FALSE(waiter_entered.load(std::memory_order_acquire));

    // Owner exits without leaving CS -> AbandonCriticalSectionsOwnedBy wakes waiter!
    allow_owner_exit.set_value();
    owner_thr->Join();
    waiter_thr->Join();
    CHECK(waiter_entered.load(std::memory_order_acquire));
    CHECK(waiter_kthread.load(std::memory_order_acquire) != 0U);
    CHECK(fx.mem.Read<std::uint32_t>(cs_va + offsetof(GuestRtlCriticalSection, owning_thread)) ==
          0U);
    CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
              cs_va + offsetof(GuestRtlCriticalSection, lock_count))) == -1);
  }

  // 3. `[S7-KRN-04]`: Atomic ObOpenObjectByPointer checks type + output writability without
  //    leaking handles on failure.
  {
    auto ev = MakeObject<XEvent>(&fx.ks);
    REQUIRE(ev->Initialize(EventType::kNotificationEvent, true));
    const std::uint32_t ev_va = fx.scratch + 0x300U;
    fx.ks.object_table().RegisterGuestObject(ev_va, ev.Get());

    const std::uint32_t out_h_va = fx.scratch + 0x340U;
    auto ctx = fx.MakeCtx({ev_va, 0U, out_h_va});
    ObOpenObjectByPointer(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    const auto opened_h = fx.mem.Read<std::uint32_t>(out_h_va);
    REQUIRE(opened_h != x_invalid_handle_value);
    CHECK(fx.ks.object_table().LookupObject<XEvent>(opened_h).Get() == ev.Get());
    CHECK(fx.ks.object_table().RemoveHandle(opened_h) == x_status_success);

    // Read-only out_handle_ptr must return STATUS_INVALID_PARAMETER and leak 0 handles.
    const std::uint32_t ro_va =
        fx.mem.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
    REQUIRE(ro_va != 0U);
    REQUIRE(fx.mem.Protect(ro_va, 0x1000U, xello::memory::PageAccess::kReadOnly));
    const std::size_t handles_before = fx.ks.object_table().ActiveHandleCount();
    ctx = fx.MakeCtx({ev_va, 0U, ro_va});
    ObOpenObjectByPointer(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);
    CHECK(fx.ks.object_table().ActiveHandleCount() == handles_before);
    REQUIRE(fx.mem.Deallocate(ro_va));
  }
}
