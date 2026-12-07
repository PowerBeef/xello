// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/xboxkrnl.h"

#include "xello/apu/audio_system.h"
#include "xello/apu/auhal_audio_system.h"
#include "xello/apu/xma_decoder.h"
#include "xello/base/bit_ops.h"
#include "xello/base/clock.h"
#include "xello/base/endian.h"
#include "xello/base/logging.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/gpu/common/command_processor.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/gpu/common/pm4.h"
#include "xello/gpu/common/registers.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xam.h"
#include "xello/kernel/xevent.h"
#include "xello/kernel/xex_headers.h"
#include "xello/kernel/xex_module.h"
#include "xello/kernel/xfile.h"
#include "xello/kernel/xmutant.h"
#include "xello/kernel/xsemaphore.h"
#include "xello/kernel/xthread.h"
#include "xello/kernel/xtimer.h"
#include "xello/memory/memory.h"
#include "xello/memory/mmio.h"
#include "xello/vfs/host_path_device.h"
#include "xello/vfs/virtual_file_system.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <spdlog/sinks/base_sink.h>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace xello::kernel;
using namespace xello::kernel::xboxkrnl;

// Minimal PPC64 encoders for live MAP_JIT callback / thread verification.
constexpr std::uint32_t PpcAddi(std::uint32_t rd, std::uint32_t ra, std::int16_t simm) noexcept {
  return (14U << 26U) | (rd << 21U) | (ra << 16U) | static_cast<std::uint16_t>(simm);
}
constexpr std::uint32_t PpcAddis(std::uint32_t rd, std::uint32_t ra, std::int16_t simm) noexcept {
  return (15U << 26U) | (rd << 21U) | (ra << 16U) | static_cast<std::uint16_t>(simm);
}
constexpr std::uint32_t PpcOri(std::uint32_t ra, std::uint32_t rs, std::uint16_t uimm) noexcept {
  return (24U << 26U) | (rs << 21U) | (ra << 16U) | uimm;
}
constexpr std::uint32_t PpcLwz(std::uint32_t rd, std::uint32_t ra, std::int16_t d) noexcept {
  return (32U << 26U) | (rd << 21U) | (ra << 16U) | static_cast<std::uint16_t>(d);
}
constexpr std::uint32_t PpcStw(std::uint32_t rs, std::uint32_t ra, std::int16_t d) noexcept {
  return (36U << 26U) | (rs << 21U) | (ra << 16U) | static_cast<std::uint16_t>(d);
}
constexpr std::uint32_t ppc_sc = 0x44000002U;
constexpr std::uint32_t ppc_blr = 0x4E800020U;

void WriteGuestWords(xello::memory::Memory& mem, std::uint32_t base_addr,
                     std::span<const std::uint32_t> words) {
  for (std::size_t i = 0U; i < words.size(); ++i) {
    mem.Write<std::uint32_t>(base_addr + static_cast<std::uint32_t>(i * 4U), words[i]);
  }
}

struct XboxkrnlFixture {
  xello::memory::Memory mem;
  xello::vfs::VirtualFileSystem vfs;
  xello::cpu::a64::A64Backend backend;
  xello::gpu::NullGraphicsSystem gpu{xello::gpu::NullGraphicsConfig{.enable_vblank_thread = false}};
  xello::apu::NullAudioSystem apu{xello::apu::NullAudioConfig{.enable_pump_thread = false}};
  KernelState ks;
  std::uint32_t scratch = 0U;
  std::uint32_t stack_top = 0U;

  explicit XboxkrnlFixture(bool init_backend = false) {
    REQUIRE(mem.Initialize());
    REQUIRE(gpu.Initialize(&mem));
    REQUIRE(apu.Initialize(&mem));
    if (init_backend) {
      xello::cpu::a64::A64BackendConfig bcfg{};
      bcfg.code_cache_size = 8U * 1024U * 1024U;
      REQUIRE(backend.Initialize(&mem, bcfg));
    }

    KernelConfig kcfg{};
    kcfg.memory = &mem;
    kcfg.vfs = &vfs;
    kcfg.a64_backend = init_backend ? &backend : nullptr;
    kcfg.graphics_system = &gpu;
    kcfg.audio_system = &apu;
    REQUIRE(ks.Initialize(kcfg));
    RegisterXboxkrnlExports(ks);

    scratch = ks.AllocateKernelMemory(64U * 1024U, 4096U);
    REQUIRE(scratch != 0U);
    stack_top = ks.AllocateKernelMemory(4096U, 16U) + 3840U;
  }

  ~XboxkrnlFixture() {
    ShutdownXboxkrnlExports(ks);
    ks.Shutdown();
    apu.Shutdown();
    gpu.Shutdown();
    if (backend.IsInitialized()) {
      backend.Shutdown();
    }
    mem.Shutdown();
  }

  [[nodiscard]] xello::cpu::ppc::PPCContext MakeCtx(
      std::initializer_list<std::uint64_t> args = {}) {
    xello::cpu::ppc::PPCContext ctx{};
    ctx.virtual_membase = mem.virtual_membase();
    ctx.physical_membase = mem.physical_ram_backing_rw();
    ctx.dirty_table_base = mem.dirty_table_base();
    ctx.kernel_state = &ks;
    ctx.r[1] = stack_top;

    std::uint32_t idx = 0U;
    for (const std::uint64_t val : args) {
      if (idx < 8U) {
        ctx.r[3U + idx] = val;
      } else {
        const std::uint32_t slot = stack_top + ppc_stack_arg64_offset + ((idx - 8U) * 8U);
        mem.Write<std::uint64_t>(slot, val);
      }
      ++idx;
    }
    return ctx;
  }

  std::uint32_t WriteAnsiString(std::uint32_t struct_addr, std::uint32_t buf_addr,
                                std::string_view text) {
    (void)WriteGuestString(mem, buf_addr, text, text.size() + 1U);
    GuestAnsiString s{};
    s.length = static_cast<std::uint16_t>(text.size());
    s.maximum_length = static_cast<std::uint16_t>(text.size() + 1U);
    s.buffer = buf_addr;
    mem.CopyToGuest(struct_addr, &s, sizeof(s));
    return struct_addr;
  }

  std::uint32_t WriteObjectAttr(std::uint32_t attr_addr, std::uint32_t ansi_addr,
                                std::uint32_t root_dir = 0U) {
    GuestObjectAttributes attr{};
    attr.root_directory = root_dir;
    attr.object_name_ptr = ansi_addr;
    attr.attributes = 0x40U;
    mem.CopyToGuest(attr_addr, &attr, sizeof(attr));
    return attr_addr;
  }
};

class CaptureLogSink final : public spdlog::sinks::base_sink<std::mutex> {
 public:
  [[nodiscard]] std::vector<std::string> Messages() const {
    std::scoped_lock lock(msgs_mutex_);
    return messages_;
  }

 protected:
  void sink_it_(const spdlog::details::log_msg& msg) override {
    std::scoped_lock lock(msgs_mutex_);
    messages_.emplace_back(msg.payload.data(), msg.payload.size());
  }
  void flush_() override {}

 private:
  mutable std::mutex msgs_mutex_;
  std::vector<std::string> messages_;
};

std::string BytesToHex(std::span<const std::uint8_t> bytes) {
  static constexpr char hex[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2U);
  for (const std::uint8_t b : bytes) {
    const auto u = static_cast<unsigned int>(b);
    out.push_back(hex[(u >> 4U) & 0xFU]);
    out.push_back(hex[u & 0xFU]);
  }
  return out;
}

}  // namespace

// ============================================================================
// 1. Authentic Retail Ordinal Registration, Kernel Variables & Zero-Leak Cycles
// ============================================================================

TEST_CASE("xboxkrnl authentic retail NT ordinals, kernel variables, and 10x clean lifecycle",
          "[kernel][xboxkrnl][ordinals]") {
  CHECK(RegisteredXboxkrnlExportCount() >= 190U);

  XboxkrnlFixture fx;
  const ExportResolver& res = fx.ks.export_resolver();

  // Verify authentic Xbox 360 retail NT ordinals across all subsystems.
  const std::pair<std::uint16_t, std::string_view> expected_funcs[] = {
      {0x0001U, "DbgBreakPoint"},
      {0x0003U, "DbgPrint"},
      {0x0009U, "ExAllocatePool"},
      {0x000BU, "ExAllocatePoolTypeWithTag"},
      {0x000DU, "ExCreateThread"},
      {0x000FU, "ExFreePool"},
      {0x0010U, "ExGetXConfigSetting"},
      {0x0018U, "ExSetXConfigSetting"},
      {0x0019U, "ExTerminateThread"},
      {0x0028U, "HalReturnToFirmware"},
      {0x005AU, "KeDelayExecutionThread"},
      {0x006DU, "KeInitializeApc"},
      {0x006FU, "KeInitializeDpc"},
      {0x0070U, "KeInitializeEvent"},
      {0x0072U, "KeInitializeMutant"},
      {0x0074U, "KeInitializeSemaphore"},
      {0x0075U, "KeInitializeTimerEx"},
      {0x007AU, "KeInsertQueueApc"},
      {0x007BU, "KeInsertQueueDpc"},
      {0x0083U, "KeQueryPerformanceFrequency"},
      {0x0084U, "KeQuerySystemTime"},
      {0x0097U, "KeSetAffinityThread"},
      {0x009DU, "KeSetEvent"},
      {0x00AFU, "KeWaitForMultipleObjects"},
      {0x00B0U, "KeWaitForSingleObject"},
      {0x00B1U, "KfAcquireSpinLock"},
      {0x00B4U, "KfReleaseSpinLock"},
      {0x00BAU, "MmAllocatePhysicalMemoryEx"},
      {0x00BEU, "MmGetPhysicalAddress"},
      {0x00C6U, "MmQueryStatistics"},
      {0x00CCU, "NtAllocateVirtualMemory"},
      {0x00CFU, "NtClose"},
      {0x00D2U, "NtCreateFile"},
      {0x00DCU, "NtFreeVirtualMemory"},
      {0x00F0U, "NtReadFile"},
      {0x00FFU, "NtWriteFile"},
      {0x0103U, "ObCreateSymbolicLink"},
      {0x0110U, "ObReferenceObjectByHandle"},
      {0x012EU, "RtlInitializeCriticalSection"},
      {0x0152U, "KeTlsAlloc"},
      {0x0159U, "XeCryptAesKey"},
      {0x0182U, "XeCryptHmacSha"},
      {0x018FU, "XeCryptShaInit"},
      {0x0195U, "XexGetModuleHandle"},
      {0x01C2U, "VdInitializeEngines"},
      {0x01C3U, "VdInitializeRingBuffer"},
      {0x01D5U, "VdSetGraphicsInterruptCallback"},
      {0x01F3U, "XAudioRegisterRenderDriverClient"},
      {0x0224U, "XMACreateContext"},
      {0x025BU, "VdSwap"},
      {0x028AU, "NtAllocateEncryptedMemory"},
      {0x02F0U, "KeRemoveQueueApc"},
  };

  for (const auto& [ord, name] : expected_funcs) {
    const ExportEntry* exp = res.FindExport("xboxkrnl.exe", ord);
    REQUIRE(exp != nullptr);
    CHECK(exp->name == name);
    CHECK(exp->implemented);
    CHECK(exp->type == ExportType::kFunction);
    CHECK(exp->guest_address != 0U);
  }

  // Verify exported kernel variables in guest RAM.
  const ExportEntry* ver_exp = res.FindExport("xboxkrnl.exe", 0x0158U);
  REQUIRE(ver_exp != nullptr);
  CHECK(ver_exp->type == ExportType::kVariable);
  GuestXboxKrnlVersion ver{};
  fx.mem.CopyFromGuest(&ver, ver_exp->guest_address, sizeof(ver));
  CHECK(ver.major.Value() == 2U);
  CHECK(ver.minor.Value() == 0U);
  CHECK(ver.build.Value() == 17559U);
  CHECK(ver.qfe.Value() == 0U);

  const ExportEntry* hw_exp = res.FindExport("xboxkrnl.exe", 0x0156U);
  REQUIRE(hw_exp != nullptr);
  GuestXboxHardwareInfo hw{};
  fx.mem.CopyFromGuest(&hw, hw_exp->guest_address, sizeof(hw));
  CHECK(hw.number_of_processors == 6U);

  const ExportEntry* gpu_clk = res.FindExport("xboxkrnl.exe", 0x01C0U);
  REQUIRE(gpu_clk != nullptr);
  CHECK(fx.mem.Read<std::uint32_t>(gpu_clk->guest_address) == 500U);

  const ExportEntry* cmd_line = res.FindExport("xboxkrnl.exe", 0x01AEU);
  REQUIRE(cmd_line != nullptr);
  CHECK(ReadGuestString(fx.mem, cmd_line->guest_address) == "default.xex");

  const ExportEntry* img_name = res.FindExport("xboxkrnl.exe", 0x01AFU);
  REQUIRE(img_name != nullptr);
  CHECK(ReadGuestString(fx.mem, img_name->guest_address) == R"(\Device\Cdrom0\default.xex)");

  // Repeat 10 consecutive boot/register/shutdown cycles to verify zero leaked objects/handles.
  xello::memory::Memory cycle_mem;
  REQUIRE(cycle_mem.Initialize());
  KernelState cycle_ks;
  for (int i = 0; i < 10; ++i) {
    KernelConfig cfg{};
    cfg.memory = &cycle_mem;
    REQUIRE(cycle_ks.Initialize(cfg));
    RegisterXboxkrnlExports(cycle_ks);
    CHECK(cycle_ks.object_table().ActiveHandleCount() == 0U);
    CHECK(cycle_ks.object_table().ActiveObjectCount() == 0U);
    ShutdownXboxkrnlExports(cycle_ks);
    cycle_ks.Shutdown();
  }
  cycle_mem.Shutdown();
}

// ============================================================================
// 2. Memory Manager (Virtual, Physical, Statistics, Encrypted, Pool, IO)
// ============================================================================

TEST_CASE("xboxkrnl virtual, physical, encrypted, pool, and statistics memory ordinals",
          "[kernel][xboxkrnl][memory]") {
  XboxkrnlFixture fx;
  const std::uint32_t base_ptr = fx.scratch + 0x000U;
  const std::uint32_t size_ptr = fx.scratch + 0x004U;
  const std::uint32_t old_prot_ptr = fx.scratch + 0x008U;
  const std::uint32_t mbi_ptr = fx.scratch + 0x040U;
  const std::uint32_t stats_ptr = fx.scratch + 0x100U;

  // Dynamic 4 KiB virtual allocation -> protect -> query -> decommit -> release.
  fx.mem.Write<std::uint32_t>(base_ptr, 0U);
  fx.mem.Write<std::uint32_t>(size_ptr, 0x4000U);
  auto ctx = fx.MakeCtx({base_ptr, size_ptr, x_mem_commit | x_mem_reserve, x_page_readwrite});
  NtAllocateVirtualMemory(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto vaddr = fx.mem.Read<std::uint32_t>(base_ptr);
  CHECK(vaddr != 0U);
  CHECK(fx.mem.Read<std::uint32_t>(size_ptr) >= 0x4000U);

  // Write, protect to read-only, verify old_protect & NtQueryVirtualMemory.
  fx.mem.Write<std::uint32_t>(vaddr, 0xCAFEBABEU);
  ctx = fx.MakeCtx({base_ptr, size_ptr, x_page_readonly, old_prot_ptr});
  NtProtectVirtualMemory(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(old_prot_ptr) == x_page_readwrite);

  ctx = fx.MakeCtx({vaddr, mbi_ptr});
  NtQueryVirtualMemory(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  GuestMemoryBasicInfo mbi{};
  fx.mem.CopyFromGuest(&mbi, mbi_ptr, sizeof(mbi));
  CHECK(mbi.state.Value() == x_mem_commit);
  CHECK(mbi.protect.Value() == x_page_readonly);
  CHECK(mbi.region_size.Value() >= 0x4000U);

  ctx = fx.MakeCtx({vaddr});
  MmIsAddressValid(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);

  // Decommit then release.
  ctx = fx.MakeCtx({base_ptr, size_ptr, x_mem_decommit});
  NtFreeVirtualMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  ctx = fx.MakeCtx({base_ptr, size_ptr, x_mem_release});
  NtFreeVirtualMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  // Large 64 KiB top-down allocation + fixed-address commit.
  fx.mem.Write<std::uint32_t>(base_ptr, 0U);
  fx.mem.Write<std::uint32_t>(size_ptr, 0x20000U);
  ctx = fx.MakeCtx(
      {base_ptr, size_ptr, x_mem_commit | x_mem_large_pages | x_mem_top_down, x_page_readwrite});
  NtAllocateVirtualMemory(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto v64 = fx.mem.Read<std::uint32_t>(base_ptr);
  CHECK(v64 >= 0x40000000U);
  ctx = fx.MakeCtx({base_ptr, size_ptr, x_mem_commit, x_page_execute_readwrite});
  NtAllocateVirtualMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  ctx = fx.MakeCtx({base_ptr, size_ptr, x_mem_release});
  NtFreeVirtualMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  // Physical allocations across 4K (0xE0000000), 64K (0xA0000000), and 16M (0xC0000000) mirrors.
  ctx = fx.MakeCtx({0U, 0x4000U, x_page_readwrite});
  MmAllocatePhysicalMemory(fx.ks, ctx);
  const auto p4k = static_cast<std::uint32_t>(ctx.r[3]);
  REQUIRE(p4k >= 0xE0000000U);
  ctx = fx.MakeCtx({p4k});
  MmGetPhysicalAddress(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == ((p4k + 0x1000U) & 0x1FFFFFFFU));
  ctx = fx.MakeCtx({p4k});
  MmQueryAllocationSize(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) >= 0x4000U);
  ctx = fx.MakeCtx({p4k, 0x4000U, x_page_readonly});
  MmSetAddressProtect(fx.ks, ctx);
  ctx = fx.MakeCtx({p4k});
  MmQueryAddressProtect(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_page_readonly);

  ctx = fx.MakeCtx({0U, 0x10000U, x_page_readwrite | x_mem_large_pages, 0U, 0xFFFFFFFFU, 0x10000U});
  MmAllocatePhysicalMemoryEx(fx.ks, ctx);
  const auto p64k = static_cast<std::uint32_t>(ctx.r[3]);
  REQUIRE(p64k >= 0xA0000000U);
  REQUIRE(p64k < 0xC0000000U);
  ctx = fx.MakeCtx({p64k});
  MmGetPhysicalAddress(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == (p64k & 0x1FFFFFFFU));

  // MmQueryStatistics validation (mismatch vs exact 0x68).
  fx.mem.Write<std::uint32_t>(stats_ptr, 16U);
  ctx = fx.MakeCtx({stats_ptr});
  MmQueryStatistics(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_info_length_mismatch);

  fx.mem.Write<std::uint32_t>(stats_ptr, static_cast<std::uint32_t>(sizeof(GuestMmStatistics)));
  ctx = fx.MakeCtx({stats_ptr});
  MmQueryStatistics(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  GuestMmStatistics stats{};
  fx.mem.CopyFromGuest(&stats, stats_ptr, sizeof(stats));
  CHECK(stats.total_physical_pages.Value() == 131072U);
  CHECK(stats.highest_physical_page.Value() == 131071U);
  CHECK(stats.title_physical_pages.Value() >= 20U);

  ctx = fx.MakeCtx({0U, p4k});
  MmFreePhysicalMemory(fx.ks, ctx);
  ctx = fx.MakeCtx({0U, p64k});
  MmFreePhysicalMemory(fx.ks, ctx);

  // Encrypted memory round-trip.
  const std::uint32_t enc_ptr = fx.scratch + 0x200U;
  ctx = fx.MakeCtx({0U, 0x10000U, enc_ptr});
  NtAllocateEncryptedMemory(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(enc_ptr) != 0U);
  ctx = fx.MakeCtx({0U, enc_ptr});
  NtFreeEncryptedMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(enc_ptr) == 0U);

  // Kernel pool allocation (small TLSF + large virtual fallback) & IO space mapping.
  ctx = fx.MakeCtx({256U, 0x54455354U, 0U});
  ExAllocatePoolTypeWithTag(fx.ks, ctx);
  const auto pool1 = static_cast<std::uint32_t>(ctx.r[3]);
  REQUIRE(pool1 != 0U);
  ctx = fx.MakeCtx({pool1});
  ExQueryPoolBlockSize(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 256U);
  ctx = fx.MakeCtx({pool1});
  ExFreePool(fx.ks, ctx);

  ctx = fx.MakeCtx({2U * 1024U * 1024U});
  ExAllocatePool(fx.ks, ctx);
  const auto pool_big = static_cast<std::uint32_t>(ctx.r[3]);
  REQUIRE(pool_big != 0U);
  ctx = fx.MakeCtx({pool_big});
  ExFreePool(fx.ks, ctx);

  // Authentic Xbox 360 4-arg MmMapIoSpace(r3=type, r4=phys_addr, r5=num_bytes, r6=protect).
  ctx = fx.MakeCtx({2U, 0x7FEA0000U, 0x1000U, x_page_readwrite});
  MmMapIoSpace(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 0x7FEA0000U);
  ctx = fx.MakeCtx({2U, 0x00100000U, 0x1000U, x_page_readwrite});
  MmMapIoSpace(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 0xA0100000U);
  ctx = fx.MakeCtx({0xA0100000U, 0x1000U});
  MmUnmapIoSpace(fx.ks, ctx);
}

// ============================================================================
// 3. Threading, Sync, Critical Sections, Spinlocks, Timers, APC/DPC & Clock Drift
// ============================================================================

TEST_CASE("xboxkrnl threading, sync primitives, critical sections, spinlocks, timers, APC/DPC",
          "[kernel][xboxkrnl][threading]") {
  XboxkrnlFixture fx(/*init_backend=*/true);

  // 3A. Events, Mutants, Semaphores & WaitMultiple (both Ke* guest ptrs and Nt* handles).
  const std::uint32_t ke_ev = fx.scratch + 0x000U;
  const std::uint32_t ke_mut = fx.scratch + 0x040U;
  const std::uint32_t ke_sem = fx.scratch + 0x080U;
  const std::uint32_t ke_tmr = fx.scratch + 0x0C0U;
  const std::uint32_t timeout_ptr = fx.scratch + 0x100U;
  const std::uint32_t wait_arr = fx.scratch + 0x120U;

  auto ctx = fx.MakeCtx({ke_ev, 0U, 0U});  // NotificationEvent, unsignaled
  KeInitializeEvent(fx.ks, ctx);
  fx.mem.Write<std::uint64_t>(timeout_ptr, 0ULL);  // non-blocking poll
  ctx = fx.MakeCtx({ke_ev, 0U, 0U, 0U, timeout_ptr});
  KeWaitForSingleObject(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_timeout);

  ctx = fx.MakeCtx({ke_ev, 0U, 0U});
  KeSetEvent(fx.ks, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == 0);
  ctx = fx.MakeCtx({ke_ev, 0U, 0U, 0U, timeout_ptr});
  KeWaitForSingleObject(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_wait_0);
  ctx = fx.MakeCtx({ke_ev});
  KeResetEvent(fx.ks, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == 1);
  ctx = fx.MakeCtx({ke_ev, 0U, 0U});
  KePulseEvent(fx.ks, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == 0);

  // Mutant & Semaphore Ke* + WaitAll.
  ctx = fx.MakeCtx({ke_mut, 1U});
  KeInitializeMutant(fx.ks, ctx);
  ctx = fx.MakeCtx({ke_mut, 0U, 0U, 0U});
  KeReleaseMutant(fx.ks, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == 0);

  ctx = fx.MakeCtx({ke_sem, 0U, 3U});
  KeInitializeSemaphore(fx.ks, ctx);
  ctx = fx.MakeCtx({ke_sem, 0U, 2U, 0U});
  KeReleaseSemaphore(fx.ks, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == 0);

  fx.mem.Write<std::uint32_t>(wait_arr + 0U, ke_mut);
  fx.mem.Write<std::uint32_t>(wait_arr + 4U, ke_sem);
  ctx = fx.MakeCtx({2U, wait_arr, 0U, 0U, 0U, 0U, timeout_ptr, 0U});  // WaitAll
  KeWaitForMultipleObjects(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_wait_0);
  ctx = fx.MakeCtx({ke_mut, 0U, 0U, 0U});
  KeReleaseMutant(fx.ks, ctx);

  // Named NtCreateEvent + collision + NtSetEvent/NtClearEvent/NtPulseEvent/NtQueryEvent +
  // NtSignalAndWaitForSingleObjectEx.
  const std::uint32_t h1_ptr = fx.scratch + 0x160U;
  const std::uint32_t h2_ptr = fx.scratch + 0x164U;
  const std::uint32_t prev_ptr = fx.scratch + 0x168U;
  const std::uint32_t qinfo_ptr = fx.scratch + 0x170U;
  const std::uint32_t ansi_ev =
      fx.WriteAnsiString(fx.scratch + 0x190U, fx.scratch + 0x1A0U, "TestNamedEvent");
  const std::uint32_t attr_ev = fx.WriteObjectAttr(fx.scratch + 0x1C0U, ansi_ev);

  ctx = fx.MakeCtx({h1_ptr, attr_ev, 0U, 0U});
  NtCreateEvent(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto h_ev1 = fx.mem.Read<std::uint32_t>(h1_ptr);

  ctx = fx.MakeCtx({h2_ptr, attr_ev, 0U, 0U});
  NtCreateEvent(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_object_name_exists);
  const auto h_ev2 = fx.mem.Read<std::uint32_t>(h2_ptr);

  ctx = fx.MakeCtx({h_ev1, prev_ptr});
  NtSetEvent(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  ctx = fx.MakeCtx({h_ev1, qinfo_ptr});
  NtQueryEvent(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(qinfo_ptr + 4U) == 1U);
  ctx = fx.MakeCtx({h_ev1, h_ev2, 0U, 0U, timeout_ptr});
  NtSignalAndWaitForSingleObjectEx(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_wait_0);
  ctx = fx.MakeCtx({h_ev1});
  NtClearEvent(fx.ks, ctx);
  ctx = fx.MakeCtx({h_ev1, prev_ptr});
  NtPulseEvent(fx.ks, ctx);
  ctx = fx.MakeCtx({h_ev1});
  NtClose(fx.ks, ctx);
  ctx = fx.MakeCtx({h_ev2});
  NtClose(fx.ks, ctx);

  // NtCreateMutant / NtReleaseMutant / NtQueryMutant & NtCreateSemaphore / NtReleaseSemaphore /
  // NtQuerySemaphore + NtWaitForMultipleObjectsEx.
  ctx = fx.MakeCtx({h1_ptr, 0U, 1U});
  NtCreateMutant(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto h_mut = fx.mem.Read<std::uint32_t>(h1_ptr);
  ctx = fx.MakeCtx({h_mut, qinfo_ptr});
  NtQueryMutant(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint8_t>(qinfo_ptr + 4U) == 1U);  // owned_by_caller
  ctx = fx.MakeCtx({h_mut, prev_ptr});
  NtReleaseMutant(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  ctx = fx.MakeCtx({h2_ptr, 0U, 1U, 4U});
  NtCreateSemaphore(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto h_sem = fx.mem.Read<std::uint32_t>(h2_ptr);
  ctx = fx.MakeCtx({h_sem, 2U, prev_ptr});
  NtReleaseSemaphore(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  ctx = fx.MakeCtx({h_sem, qinfo_ptr});
  NtQuerySemaphore(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(qinfo_ptr) == 3U);

  fx.mem.Write<std::uint32_t>(wait_arr + 0U, h_mut);
  fx.mem.Write<std::uint32_t>(wait_arr + 4U, h_sem);
  ctx = fx.MakeCtx({2U, wait_arr, 1U, 0U, 0U, timeout_ptr});  // WaitAny
  NtWaitForMultipleObjectsEx(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_wait_0);
  ctx = fx.MakeCtx({h_mut, 0U});
  NtReleaseMutant(fx.ks, ctx);
  ctx = fx.MakeCtx({h_mut});
  NtClose(fx.ks, ctx);
  ctx = fx.MakeCtx({h_sem});
  NtClose(fx.ks, ctx);

  // 3B. Critical Sections (recursive + multi-thread contention) & Spinlocks & RW Locks & TLS.
  const std::uint32_t cs_ptr = fx.scratch + 0x200U;
  ctx = fx.MakeCtx({cs_ptr, 4000U});
  RtlInitializeCriticalSectionAndSpinCount(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  ctx = fx.MakeCtx({cs_ptr});
  RtlEnterCriticalSection(fx.ks, ctx);
  ctx = fx.MakeCtx({cs_ptr});
  RtlTryEnterCriticalSection(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);
  CHECK(fx.mem.Read<std::uint32_t>(cs_ptr + offsetof(GuestRtlCriticalSection, recursion_count)) ==
        2U);
  ctx = fx.MakeCtx({cs_ptr});
  RtlLeaveCriticalSection(fx.ks, ctx);
  ctx = fx.MakeCtx({cs_ptr});
  RtlLeaveCriticalSection(fx.ks, ctx);

  std::atomic<int> shared_counter{0};
  std::thread cs_worker([&]() {
    for (int i = 0; i < 200; ++i) {
      auto wctx = fx.MakeCtx({cs_ptr});
      RtlEnterCriticalSection(fx.ks, wctx);
      shared_counter.fetch_add(1, std::memory_order_relaxed);
      wctx = fx.MakeCtx({cs_ptr});
      RtlLeaveCriticalSection(fx.ks, wctx);
    }
  });
  for (int i = 0; i < 200; ++i) {
    ctx = fx.MakeCtx({cs_ptr});
    RtlEnterCriticalSection(fx.ks, ctx);
    shared_counter.fetch_add(1, std::memory_order_relaxed);
    ctx = fx.MakeCtx({cs_ptr});
    RtlLeaveCriticalSection(fx.ks, ctx);
  }
  cs_worker.join();
  CHECK(shared_counter.load() == 400);

  // Spinlocks, IRQL, RW Locks, Critical Region, L2 lock.
  const std::uint32_t spin_ptr = fx.scratch + 0x240U;
  fx.mem.Write<std::uint32_t>(spin_ptr, 0U);
  ctx = fx.MakeCtx({spin_ptr});
  KfAcquireSpinLock(fx.ks, ctx);
  const auto saved_irql = static_cast<std::uint32_t>(ctx.r[3]);
  ctx = fx.MakeCtx({spin_ptr});
  KeTryToAcquireSpinLockAtRaisedIrql(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);
  ctx = fx.MakeCtx({spin_ptr, saved_irql});
  KfReleaseSpinLock(fx.ks, ctx);

  ctx = fx.MakeCtx({spin_ptr});
  KeAcquireSpinLockAtRaisedIrql(fx.ks, ctx);
  ctx = fx.MakeCtx({spin_ptr});
  KeReleaseSpinLockFromRaisedIrql(fx.ks, ctx);

  ctx = fx.MakeCtx({});
  KeRaiseIrqlToDpcLevel(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);
  ctx = fx.MakeCtx({0U});
  KfLowerIrql(fx.ks, ctx);

  const std::uint32_t rw_ptr = fx.scratch + 0x260U;
  ctx = fx.MakeCtx({rw_ptr});
  ExInitializeReadWriteLock(fx.ks, ctx);
  ctx = fx.MakeCtx({rw_ptr});
  ExAcquireReadWriteLockShared(fx.ks, ctx);
  ctx = fx.MakeCtx({rw_ptr});
  ExReleaseReadWriteLock(fx.ks, ctx);
  ctx = fx.MakeCtx({rw_ptr});
  ExAcquireReadWriteLockExclusive(fx.ks, ctx);
  ctx = fx.MakeCtx({rw_ptr});
  ExReleaseReadWriteLock(fx.ks, ctx);

  ctx = fx.MakeCtx({});
  KeEnterCriticalRegion(fx.ks, ctx);
  KeLeaveCriticalRegion(fx.ks, ctx);
  KeLockL2(fx.ks, ctx);
  KeUnlockL2(fx.ks, ctx);

  // TLS round-trip.
  ctx = fx.MakeCtx({});
  KeTlsAlloc(fx.ks, ctx);
  const auto tls_slot = static_cast<std::uint32_t>(ctx.r[3]);
  REQUIRE(tls_slot != invalid_tls_slot);
  ctx = fx.MakeCtx({tls_slot, 0xDEADBEEFU});
  KeTlsSetValue(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);
  ctx = fx.MakeCtx({tls_slot});
  KeTlsGetValue(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 0xDEADBEEFU);
  ctx = fx.MakeCtx({tls_slot});
  KeTlsFree(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);

  // 3C. Live JIT PPC64 ExCreateThread + Timer + DPC + APC!
  const std::uint32_t code_va =
      fx.mem.AllocateVirtual(0x4000U, 0x4000U, xello::memory::PageAccess::kExecuteReadWrite);
  REQUIRE(code_va != 0U);
  const std::uint32_t out_marker_va = fx.scratch + 0x300U;
  fx.mem.Write<std::uint32_t>(out_marker_va, 0U);

  // Guest thread function: writes r3 (start_context) to out_marker_va and returns 0x42.
  const std::uint32_t hi = (out_marker_va >> 16U) & 0xFFFFU;
  const std::uint32_t lo = out_marker_va & 0xFFFFU;
  const std::array<std::uint32_t, 5> thread_prog = {
      PpcAddis(4U, 0U, static_cast<std::int16_t>(hi)),
      PpcOri(4U, 4U, static_cast<std::uint16_t>(lo)),
      PpcStw(3U, 4U, 0),
      PpcAddi(3U, 0U, 0x42),
      ppc_blr,
  };
  WriteGuestWords(fx.mem, code_va, thread_prog);

  const std::uint32_t th_handle_ptr = fx.scratch + 0x310U;
  const std::uint32_t th_id_ptr = fx.scratch + 0x314U;
  ctx = fx.MakeCtx({th_handle_ptr, 0x10000U, th_id_ptr, 0U, code_va, 0x13579BDFU,
                    x_create_suspended | (1U << 26U)});  // CPU 2, suspended
  ExCreateThread(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto h_thread = fx.mem.Read<std::uint32_t>(th_handle_ptr);
  const auto tid = fx.mem.Read<std::uint32_t>(th_id_ptr);
  REQUIRE(h_thread != x_invalid_handle_value);
  REQUIRE(tid != 0U);

  ObjectRef<XThread> created_thread = fx.ks.GetThreadById(tid);
  REQUIRE(created_thread != nullptr);
  CHECK(created_thread->processor_number() == 2U);

  // Exercise affinity, priority, priority class, disable boost, APC init/insert/remove.
  const std::uint32_t prev_aff_ptr = fx.scratch + 0x318U;
  ctx = fx.MakeCtx({created_thread->kthread_guest_addr(), 0x08U, prev_aff_ptr});
  KeSetAffinityThread(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(created_thread->processor_number() == 3U);

  ctx = fx.MakeCtx({created_thread->kthread_guest_addr(), 5U});
  KeSetBasePriorityThread(fx.ks, ctx);
  ctx = fx.MakeCtx({created_thread->kthread_guest_addr()});
  KeQueryBasePriorityThread(fx.ks, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == 5);
  ctx = fx.MakeCtx({created_thread->kthread_guest_addr(), 2U});
  KeSetPriorityClassThread(fx.ks, ctx);
  ctx = fx.MakeCtx({created_thread->kthread_guest_addr(), 1U});
  KeSetDisableBoostThread(fx.ks, ctx);

  const std::uint32_t apc_ptr = fx.scratch + 0x340U;
  ctx = fx.MakeCtx({apc_ptr, created_thread->kthread_guest_addr(), 0U, 0U, 0U, 1U, 0U});
  KeInitializeApc(fx.ks, ctx);
  ctx = fx.MakeCtx({apc_ptr, 11U, 22U, 0U});
  KeInsertQueueApc(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);
  ctx = fx.MakeCtx({apc_ptr});
  KeRemoveQueueApc(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);

  // Resume suspended thread and wait for completion via NtWaitForSingleObjectEx.
  ctx = fx.MakeCtx({h_thread, prev_ptr});
  NtResumeThread(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(prev_ptr) == 1U);

  fx.mem.Write<std::uint64_t>(timeout_ptr, static_cast<std::uint64_t>(-20'000'000LL));  // 2s
  ctx = fx.MakeCtx({h_thread, 0U, 0U, timeout_ptr});
  NtWaitForSingleObjectEx(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_wait_0);
  CHECK(fx.mem.Read<std::uint32_t>(out_marker_va) == 0x13579BDFU);
  ctx = fx.MakeCtx({h_thread});
  NtClose(fx.ks, ctx);

  // Timer + DPC firing (live JIT DPC routine stores r4=deferred_context to dpc_marker_va).
  const std::uint32_t dpc_marker_va = fx.scratch + 0x380U;
  fx.mem.Write<std::uint32_t>(dpc_marker_va, 0U);
  const std::uint32_t dpc_code_va = code_va + 0x100U;
  const std::uint32_t dhi = (dpc_marker_va >> 16U) & 0xFFFFU;
  const std::uint32_t dlo = dpc_marker_va & 0xFFFFU;
  const std::array<std::uint32_t, 4> dpc_prog = {
      PpcAddis(7U, 0U, static_cast<std::int16_t>(dhi)),
      PpcOri(7U, 7U, static_cast<std::uint16_t>(dlo)),
      PpcStw(4U, 7U, 0),
      ppc_blr,
  };
  WriteGuestWords(fx.mem, dpc_code_va, dpc_prog);

  const std::uint32_t dpc_ptr = fx.scratch + 0x390U;
  ctx = fx.MakeCtx({dpc_ptr, dpc_code_va, 0xABCD1234U});
  KeInitializeDpc(fx.ks, ctx);

  ctx = fx.MakeCtx({ke_tmr, 0U});
  KeInitializeTimerEx(fx.ks, ctx);
  ctx = fx.MakeCtx({ke_tmr, static_cast<std::uint64_t>(-50'000LL), 0U, dpc_ptr});  // 5 ms
  KeSetTimerEx(fx.ks, ctx);
  fx.mem.Write<std::uint64_t>(timeout_ptr, static_cast<std::uint64_t>(-10'000'000LL));  // 1s
  ctx = fx.MakeCtx({ke_tmr, 0U, 0U, 0U, timeout_ptr});
  KeWaitForSingleObject(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_wait_0);

  // Allow DPC worker a few ms to write dpc_marker_va.
  for (int retry = 0; retry < 100 && fx.mem.Read<std::uint32_t>(dpc_marker_va) == 0U; ++retry) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  CHECK(fx.mem.Read<std::uint32_t>(dpc_marker_va) == 0xABCD1234U);

  // Direct KeInsertQueueDpc + NtCreateTimer / NtSetTimerEx / NtCancelTimer / NtQueryTimer.
  fx.mem.Write<std::uint32_t>(dpc_marker_va, 0U);
  ctx = fx.MakeCtx({dpc_ptr, 1U, 2U});
  KeInsertQueueDpc(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);
  for (int retry = 0; retry < 100 && fx.mem.Read<std::uint32_t>(dpc_marker_va) == 0U; ++retry) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  CHECK(fx.mem.Read<std::uint32_t>(dpc_marker_va) == 0xABCD1234U);

  ctx = fx.MakeCtx({h1_ptr, 0U, 0U});
  NtCreateTimer(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto h_tmr = fx.mem.Read<std::uint32_t>(h1_ptr);
  fx.mem.Write<std::uint64_t>(timeout_ptr, static_cast<std::uint64_t>(-10'000'000LL));
  ctx = fx.MakeCtx({h_tmr, timeout_ptr, 0U, 0U, 0U, 0U, 0U, prev_ptr});
  NtSetTimerEx(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  ctx = fx.MakeCtx({h_tmr, qinfo_ptr});
  NtQueryTimer(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  ctx = fx.MakeCtx({h_tmr, prev_ptr});
  NtCancelTimer(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(prev_ptr) == 1U);
  ctx = fx.MakeCtx({h_tmr});
  NtClose(fx.ks, ctx);

  // KeDelayExecutionThread (2 ms) & KeBugCheckEx clean title termination flag.
  fx.mem.Write<std::uint64_t>(timeout_ptr, static_cast<std::uint64_t>(-20'000LL));
  ctx = fx.MakeCtx({0U, 0U, timeout_ptr});
  KeDelayExecutionThread(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  ctx = fx.MakeCtx({0x100U, 1U, 2U, 3U, 4U});
  KeBugCheckEx(fx.ks, ctx);
  CHECK(fx.ks.IsTitleTerminationRequested());
  CHECK(fx.ks.title_exit_code() == 0x100U);

  (void)fx.mem.Deallocate(code_va);
}

TEST_CASE("xboxkrnl KeQueryPerformanceFrequency and KeQueryPerformanceCounter drift < 0.1%",
          "[kernel][xboxkrnl][clock]") {
  XboxkrnlFixture fx;
  const std::uint32_t freq_ptr = fx.scratch + 0x000U;
  const std::uint32_t sys_time_ptr = fx.scratch + 0x008U;

  auto ctx = fx.MakeCtx({});
  KeQueryPerformanceFrequency(fx.ks, ctx);
  const std::uint64_t freq_hz = ctx.r[3];
  CHECK(freq_hz == 49'875'000ULL);

  // Measure guest counter vs host steady_clock over 250 ms; assert drift < 0.1% (1000 ppm).
  const auto host_start = std::chrono::steady_clock::now();
  ctx = fx.MakeCtx({freq_ptr});
  KeQueryPerformanceCounter(fx.ks, ctx);
  const std::uint64_t guest_start = ctx.r[3];
  CHECK(fx.mem.Read<std::uint64_t>(freq_ptr) == 49'875'000ULL);

  std::this_thread::sleep_for(std::chrono::milliseconds(250));

  ctx = fx.MakeCtx({0U});
  KeQueryPerformanceCounter(fx.ks, ctx);
  const std::uint64_t guest_end = ctx.r[3];
  const auto host_end = std::chrono::steady_clock::now();

  REQUIRE(guest_end > guest_start);
  const double host_sec = std::chrono::duration<double>(host_end - host_start).count();
  const double guest_sec =
      static_cast<double>(guest_end - guest_start) / static_cast<double>(freq_hz);
  const double rel_drift = std::abs(guest_sec - host_sec) / host_sec;
  CHECK(rel_drift < 0.001);  // Strictly < 0.1% drift!

  ctx = fx.MakeCtx({sys_time_ptr});
  KeQuerySystemTime(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint64_t>(sys_time_ptr) > xello::base::unix_to_filetime_epoch_offset);
  ctx = fx.MakeCtx({});
  KeQueryInterruptTime(fx.ks, ctx);
}

// ============================================================================
// 4. VFS File I/O & Object Manager
// ============================================================================

TEST_CASE("xboxkrnl VFS file I/O, directory enumeration, and object manager ordinals",
          "[kernel][xboxkrnl][io]") {
  XboxkrnlFixture fx;

  const std::filesystem::path tmp_root =
      std::filesystem::temp_directory_path() / "xello_xboxkrnl_io_test";
  std::error_code ec;
  std::filesystem::remove_all(tmp_root, ec);
  REQUIRE(std::filesystem::create_directories(tmp_root, ec));

  auto dev = std::make_unique<xello::vfs::HostPathDevice>(xello::vfs::kHarddiskPartition1Path,
                                                          tmp_root, /*read_only=*/false);
  REQUIRE(fx.vfs.MountDevice(std::move(dev)) == xello::vfs::VfsStatus::kSuccess);

  // ObCreateSymbolicLink / ObTranslateSymbolicLink / ObDeleteSymbolicLink.
  const std::uint32_t link_s =
      fx.WriteAnsiString(fx.scratch + 0x000U, fx.scratch + 0x020U, "work:");
  const std::uint32_t targ_s = fx.WriteAnsiString(fx.scratch + 0x010U, fx.scratch + 0x040U,
                                                  R"(\Device\Harddisk0\Partition1)");
  auto ctx = fx.MakeCtx({link_s, targ_s});
  ObCreateSymbolicLink(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  const std::uint32_t out_link_buf = fx.scratch + 0x080U;
  GuestAnsiString out_ansi{};
  out_ansi.length = 0U;
  out_ansi.maximum_length = 128U;
  out_ansi.buffer = out_link_buf;
  fx.mem.CopyToGuest(fx.scratch + 0x070U, &out_ansi, sizeof(out_ansi));
  ctx = fx.MakeCtx({link_s, fx.scratch + 0x070U});
  ObTranslateSymbolicLink(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(ReadGuestAnsiString(fx.mem, fx.scratch + 0x070U) == R"(\Device\Harddisk0\Partition1)");

  // Create file via NtCreateFile, write payload, read back, verify scatter & query/set info.
  const std::uint32_t f_ansi =
      fx.WriteAnsiString(fx.scratch + 0x100U, fx.scratch + 0x110U, R"(work:\alpha.bin)");
  const std::uint32_t f_attr = fx.WriteObjectAttr(fx.scratch + 0x140U, f_ansi);
  const std::uint32_t h_ptr = fx.scratch + 0x160U;
  const std::uint32_t iosb_ptr = fx.scratch + 0x168U;

  ctx = fx.MakeCtx({h_ptr, x_generic_read | x_generic_write, f_attr, iosb_ptr, 0U, 0x80U, 3U,
                    x_file_create, x_file_synchronous_io_nonalert | x_file_non_directory_file});
  NtCreateFile(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto fh = fx.mem.Read<std::uint32_t>(h_ptr);
  CHECK(fx.mem.Read<std::uint32_t>(iosb_ptr + 4U) == x_file_created);

  const std::string payload = "Xello Xbox 360 VFS round-trip payload 0123456789!";
  const std::uint32_t wbuf = fx.scratch + 0x200U;
  const std::uint32_t rbuf = fx.scratch + 0x300U;
  fx.mem.CopyToGuest(wbuf, payload.data(), payload.size());

  ctx =
      fx.MakeCtx({fh, 0U, 0U, 0U, iosb_ptr, wbuf, static_cast<std::uint32_t>(payload.size()), 0U});
  NtWriteFile(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(iosb_ptr + 4U) == payload.size());

  // Flush, set position back to 0 via NtSetInformationFile, read with async XEvent signal.
  ctx = fx.MakeCtx({fh, iosb_ptr});
  NtFlushBuffersFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  const std::uint32_t info_buf = fx.scratch + 0x400U;
  fx.mem.Write<std::uint64_t>(info_buf, 0ULL);
  ctx = fx.MakeCtx({fh, iosb_ptr, info_buf, 8U, x_file_position_information});
  NtSetInformationFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  const std::uint32_t ev_h_ptr = fx.scratch + 0x170U;
  ctx = fx.MakeCtx({ev_h_ptr, 0U, 0U, 0U});
  NtCreateEvent(fx.ks, ctx);
  const auto ev_h = fx.mem.Read<std::uint32_t>(ev_h_ptr);

  ctx = fx.MakeCtx(
      {fh, ev_h, 0U, 0U, iosb_ptr, rbuf, static_cast<std::uint32_t>(payload.size()), 0U});
  NtReadFile(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  std::string read_back(payload.size(), '\0');
  fx.mem.CopyFromGuest(read_back.data(), rbuf, payload.size());
  CHECK(read_back == payload);
  CHECK(fx.ks.object_table().LookupObject<XEvent>(ev_h)->IsSignaled());
  ctx = fx.MakeCtx({ev_h});
  NtClose(fx.ks, ctx);

  // NtReadFileScatter into guest segment page.
  const std::uint32_t seg_arr = fx.scratch + 0x480U;
  const std::uint32_t seg_page = fx.scratch + 0x1000U;
  const std::uint32_t off_zero = fx.scratch + 0x490U;
  fx.mem.Write<std::uint32_t>(seg_arr, seg_page);
  fx.mem.Write<std::uint32_t>(seg_arr + 4U, 0U);
  fx.mem.Write<std::uint64_t>(off_zero, 0ULL);
  ctx = fx.MakeCtx(
      {fh, 0U, 0U, 0U, iosb_ptr, seg_arr, static_cast<std::uint32_t>(payload.size()), off_zero});
  NtReadFileScatter(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  std::string scatter_back(payload.size(), '\0');
  fx.mem.CopyFromGuest(scatter_back.data(), seg_page, payload.size());
  CHECK(scatter_back == payload);

  // NtQueryInformationFile (Standard, Basic, Position, NetworkOpen, Name, All) &
  // NtQueryVolumeInformationFile (Volume, Size, Device, Attribute) & NtQueryFullAttributesFile.
  ctx = fx.MakeCtx({fh, iosb_ptr, info_buf, 24U, x_file_standard_information});
  NtQueryInformationFile(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint64_t>(info_buf + 8U) == payload.size());

  ctx = fx.MakeCtx({fh, iosb_ptr, info_buf, 40U, x_file_basic_information});
  NtQueryInformationFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  ctx = fx.MakeCtx({fh, iosb_ptr, info_buf, 56U, x_file_network_open_information});
  NtQueryInformationFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  ctx = fx.MakeCtx({fh, iosb_ptr, info_buf, 256U, x_file_all_information});
  NtQueryInformationFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  ctx = fx.MakeCtx({fh, iosb_ptr, info_buf, 24U, x_file_fs_size_information});
  NtQueryVolumeInformationFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  ctx = fx.MakeCtx({fh, iosb_ptr, info_buf, 64U, x_file_fs_attribute_information});
  NtQueryVolumeInformationFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  ctx = fx.MakeCtx({f_attr, info_buf});
  NtQueryFullAttributesFile(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  GuestFileNetworkOpenInfo full_info{};
  fx.mem.CopyFromGuest(&full_info, info_buf, sizeof(full_info));
  CHECK(full_info.end_of_file.Value() == payload.size());

  // Object reference / duplicate / type validation.
  const std::uint32_t dup_h_ptr = fx.scratch + 0x500U;
  const std::uint32_t obj_out_ptr = fx.scratch + 0x504U;
  ctx = fx.MakeCtx({fh, dup_h_ptr, 0U});
  NtDuplicateObject(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto dup_fh = fx.mem.Read<std::uint32_t>(dup_h_ptr);

  const ExportEntry* file_type = fx.ks.export_resolver().FindExport("xboxkrnl.exe", 0x003EU);
  const ExportEntry* ev_type = fx.ks.export_resolver().FindExport("xboxkrnl.exe", 0x000EU);
  REQUIRE(file_type != nullptr);
  REQUIRE(ev_type != nullptr);

  ctx = fx.MakeCtx({fh, ev_type->guest_address, obj_out_ptr});
  ObReferenceObjectByHandle(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_object_type_mismatch);

  ctx = fx.MakeCtx({fh, file_type->guest_address, obj_out_ptr});
  ObReferenceObjectByHandle(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto file_obj_ptr = fx.mem.Read<std::uint32_t>(obj_out_ptr);
  CHECK(file_obj_ptr != 0U);
  ctx = fx.MakeCtx({file_obj_ptr});
  ObIsTitleObject(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);
  ctx = fx.MakeCtx({file_obj_ptr});
  ObDereferenceObject(fx.ks, ctx);

  ctx = fx.MakeCtx({dup_fh});
  NtClose(fx.ks, ctx);
  ctx = fx.MakeCtx({fh});
  NtClose(fx.ks, ctx);

  // Create a second file and enumerate directory via NtQueryDirectoryFile with wildcard *.bin.
  const std::uint32_t f2_ansi =
      fx.WriteAnsiString(fx.scratch + 0x520U, fx.scratch + 0x530U, R"(work:\beta.txt)");
  const std::uint32_t f2_attr = fx.WriteObjectAttr(fx.scratch + 0x560U, f2_ansi);
  ctx = fx.MakeCtx({h_ptr, x_generic_write, f2_attr, iosb_ptr, 0U, 0x80U, 3U, x_file_create, 0U});
  NtCreateFile(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  ctx = fx.MakeCtx({fx.mem.Read<std::uint32_t>(h_ptr)});
  NtClose(fx.ks, ctx);

  const std::uint32_t d_ansi =
      fx.WriteAnsiString(fx.scratch + 0x580U, fx.scratch + 0x590U, R"(work:\)");
  const std::uint32_t d_attr = fx.WriteObjectAttr(fx.scratch + 0x5B0U, d_ansi);
  ctx = fx.MakeCtx({h_ptr, x_generic_read, d_attr, iosb_ptr, 3U, x_file_directory_file});
  NtOpenFile(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto dir_h = fx.mem.Read<std::uint32_t>(h_ptr);

  const std::uint32_t pat_ansi =
      fx.WriteAnsiString(fx.scratch + 0x5D0U, fx.scratch + 0x5E0U, "*.bin");
  ctx = fx.MakeCtx({dir_h, 0U, 0U, 0U, iosb_ptr, info_buf, 256U, pat_ansi, 1U});
  NtQueryDirectoryFile(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  GuestFileDirectoryInfo dir_entry{};
  fx.mem.CopyFromGuest(&dir_entry, info_buf, sizeof(dir_entry));
  std::string entry_name(dir_entry.file_name_length.Value(), '\0');
  fx.mem.CopyFromGuest(entry_name.data(),
                       info_buf + static_cast<std::uint32_t>(sizeof(GuestFileDirectoryInfo)),
                       entry_name.size());
  CHECK(entry_name == "alpha.bin");

  // Next scan returns x_status_no_more_files.
  ctx = fx.MakeCtx({dir_h, 0U, 0U, 0U, iosb_ptr, info_buf, 256U, pat_ansi, 0U});
  NtQueryDirectoryFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_no_more_files);

  ctx = fx.MakeCtx({dir_h});
  NtClose(fx.ks, ctx);
  ctx = fx.MakeCtx({link_s});
  ObDeleteSymbolicLink(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  std::filesystem::remove_all(tmp_root, ec);
}

// ============================================================================
// 5. Video Bridge (IGraphicsSystem / NullGraphicsSystem + Live VBlank DPC)
// ============================================================================

TEST_CASE("xboxkrnl video ordinals route cleanly through IGraphicsSystem and VBlank DPC",
          "[kernel][xboxkrnl][video]") {
  XboxkrnlFixture fx(/*init_backend=*/true);

  const std::uint32_t rb_base = 0xA0200000U;
  const std::uint32_t rptr_wb = fx.scratch + 0x000U;
  auto ctx = fx.MakeCtx({rb_base, 14U});
  VdInitializeRingBuffer(fx.ks, ctx);
  CHECK(fx.gpu.ring_buffer_base() == rb_base);
  CHECK(fx.gpu.ring_buffer_log2_size() == 14U);

  ctx = fx.MakeCtx({fx.scratch + 0x020U, 0U, 0U, 0U, 0U});
  VdInitializeEngines(fx.ks, ctx);
  // Xbox 360 VdInitializeEngines returns BOOL TRUE (1) on success.
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 1U);

  ctx = fx.MakeCtx({rptr_wb, 4U});
  VdEnableRingBufferRPtrWriteBack(fx.ks, ctx);
  CHECK(fx.gpu.read_pointer_writeback_ptr() == rptr_wb);

  // Retail d3d9.lib passes raw 29-bit physical RAM addresses (< 512 MiB) from MmGetPhysicalAddress
  // to VdEnableRingBufferRPtrWriteBack. Even when guest virtual heap is mapped at the same numeric
  // address (e.g., 0x00A2103C), VdEnableRingBufferRPtrWriteBack must normalize it into the 64 KiB
  // physical mirror (0xA0000000 | phys) so GPU CP_RB_RPTR writebacks target physical RAM instead
  // of corrupting guest virtual heap.
  constexpr std::uint32_t k_raw_phys_wb = 0x00A2103CU;
  const std::uint32_t heap_page = k_raw_phys_wb & ~0xFFFFU;
  REQUIRE(fx.mem.AllocateAt(heap_page, 0x10000U, xello::memory::PageAccess::kReadWrite));
  fx.mem.Write<std::uint32_t>(k_raw_phys_wb, 0xCAFEBABEU);
  ctx = fx.MakeCtx({k_raw_phys_wb, 6U});
  VdEnableRingBufferRPtrWriteBack(fx.ks, ctx);
  CHECK(fx.gpu.read_pointer_writeback_ptr() ==
        (xello::memory::physical_mirror_64k_base | k_raw_phys_wb));
  CHECK(fx.mem.Read<std::uint32_t>(k_raw_phys_wb) == 0xCAFEBABEU);

  // Restore original writeback address for subsequent checks.
  ctx = fx.MakeCtx({rptr_wb, 4U});
  VdEnableRingBufferRPtrWriteBack(fx.ks, ctx);
  CHECK(fx.gpu.read_pointer_writeback_ptr() == rptr_wb);

  const std::uint32_t cmd0_ptr = fx.scratch + 0x040U;
  const std::uint32_t cmd1_ptr = fx.scratch + 0x044U;
  ctx = fx.MakeCtx({cmd0_ptr, cmd1_ptr});
  VdGetSystemCommandBuffer(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(cmd0_ptr) != 0U);

  // Query & override display mode.
  const std::uint32_t vmode_ptr = fx.scratch + 0x100U;
  const std::uint32_t dinfo_ptr = fx.scratch + 0x180U;
  ctx = fx.MakeCtx({vmode_ptr});
  VdGetCurrentDisplayMode(fx.ks, ctx);
  GuestVideoMode vm{};
  fx.mem.CopyFromGuest(&vm, vmode_ptr, sizeof(vm));
  CHECK(vm.display_width.Value() == 1280U);
  CHECK(vm.display_height.Value() == 720U);
  CHECK(vm.is_widescreen.Value() == 1U);
  CHECK(vm.is_hi_def.Value() == 1U);

  ctx = fx.MakeCtx({dinfo_ptr});
  VdGetCurrentDisplayInformation(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint16_t>(dinfo_ptr) == 1280U);
  CHECK(fx.mem.Read<std::uint16_t>(dinfo_ptr + 2U) == 720U);

  ctx = fx.MakeCtx({});
  VdQueryVideoFlags(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 0x3U);

  ctx = fx.MakeCtx({1920U, 1080U});
  ctx.f[1] = 60.0;
  VdSetDisplayModeOverride(fx.ks, ctx);
  CHECK(fx.gpu.GetCurrentDisplayMode().width == 1920U);
  CHECK(fx.gpu.GetCurrentDisplayMode().height == 1080U);

  // VdSwap updates NullGraphicsSystem swap count & frontbuffer info.
  const std::uint32_t fb_ptr_slot = fx.scratch + 0x200U;
  fx.mem.Write<std::uint32_t>(fb_ptr_slot, 0xA0500000U);
  ctx = fx.MakeCtx({0U, 0U, 0U, 0U, 0U, fb_ptr_slot, 0U, 0U});
  VdSwap(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.gpu.swap_count() == 1U);
  CHECK(fx.gpu.LastSwapInfo().frontbuffer_ptr == 0xA0500000U);

  // VdSetGraphicsInterruptCallback -> TriggerVBlank() -> DpcDispatcher -> live PPC64 guest cb!
  const std::uint32_t cb_code_va =
      fx.mem.AllocateVirtual(0x4000U, 0x4000U, xello::memory::PageAccess::kExecuteReadWrite);
  REQUIRE(cb_code_va != 0U);
  const std::uint32_t vblank_out_va = fx.scratch + 0x240U;
  fx.mem.Write<std::uint32_t>(vblank_out_va, 0U);
  const std::array<std::uint32_t, 4> vblank_prog = {
      PpcAddis(6U, 0U, static_cast<std::int16_t>((vblank_out_va >> 16U) & 0xFFFFU)),
      PpcOri(6U, 6U, static_cast<std::uint16_t>(vblank_out_va & 0xFFFFU)),
      PpcStw(4U, 6U, 0),  // stores r4 = user_data
      ppc_blr,
  };
  WriteGuestWords(fx.mem, cb_code_va, vblank_prog);

  ctx = fx.MakeCtx({cb_code_va, 0x56424C4BU});
  VdSetGraphicsInterruptCallback(fx.ks, ctx);
  fx.gpu.TriggerVBlank();
  for (int i = 0; i < 100 && fx.mem.Read<std::uint32_t>(vblank_out_va) == 0U; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  CHECK(fx.mem.Read<std::uint32_t>(vblank_out_va) == 0x56424C4BU);

  ctx = fx.MakeCtx({});
  VdIsHSIOTrainingSucceeded(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);
  VdGetGraphicsAsicID(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) != 0U);
  VdEnableDisableClockGating(fx.ks, ctx);
  VdPersistDisplay(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);
  VdShutdownEngines(fx.ks, ctx);
  (void)fx.mem.Deallocate(cb_code_va);
}

// ============================================================================
// 6. Audio & XMA Bridge (IAudioSystem / NullAudioSystem)
// ============================================================================

TEST_CASE("xboxkrnl XAudio and XMA ordinals route cleanly through IAudioSystem",
          "[kernel][xboxkrnl][audio]") {
  XboxkrnlFixture fx(/*init_backend=*/true);

  const std::uint32_t out_u32 = fx.scratch + 0x000U;
  auto ctx = fx.MakeCtx({out_u32});
  XAudioGetSpeakerConfig(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(out_u32) == xello::apu::default_speaker_config);

  ctx = fx.MakeCtx({0U, out_u32});
  XAudioGetVoiceCategoryVolumeChangeMask(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(out_u32) == 0U);

  ctx = fx.MakeCtx({2U});
  ctx.f[1] = 0.75;
  XAudioSetVoiceCategoryVolume(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  ctx = fx.MakeCtx({2U, out_u32});
  XAudioGetVoiceCategoryVolume(fx.ks, ctx);
  CHECK(fx.mem.Read<float>(out_u32) == 0.75F);

  // Register render driver client -> PumpOnce() -> live PPC64 audio DPC -> SubmitFrame ->
  // Unregister.
  const std::uint32_t audio_code_va =
      fx.mem.AllocateVirtual(0x4000U, 0x4000U, xello::memory::PageAccess::kExecuteReadWrite);
  REQUIRE(audio_code_va != 0U);
  const std::uint32_t audio_marker_va = fx.scratch + 0x040U;
  const std::uint32_t audio_cell_ptr_va = fx.scratch + 0x044U;
  fx.mem.Write<std::uint32_t>(audio_marker_va, 0U);
  fx.mem.Write<std::uint32_t>(audio_cell_ptr_va, 0U);
  // Retail Xbox 360 XAudioRegisterRenderDriverClient passes a 4-byte guest context-cell pointer
  // in r3 whose first dword holds callback_arg (matching xaudio2.lib's `lwz r3, 0(r3)`).
  const std::array<std::uint32_t, 6> audio_prog = {
      PpcAddis(6U, 0U, static_cast<std::int16_t>((audio_marker_va >> 16U) & 0xFFFFU)),
      PpcOri(6U, 6U, static_cast<std::uint16_t>(audio_marker_va & 0xFFFFU)),
      PpcStw(3U, 6U, 4),  // stores r3 = context_cell_va at audio_cell_ptr_va
      PpcLwz(3U, 3U, 0),  // dereferences context cell to load callback_arg
      PpcStw(3U, 6U, 0),  // stores callback_arg at audio_marker_va
      ppc_blr,
  };
  WriteGuestWords(fx.mem, audio_code_va, audio_prog);

  const std::uint32_t cb_struct = fx.scratch + 0x080U;
  const std::uint32_t client_idx_ptr = fx.scratch + 0x090U;
  fx.mem.Write<std::uint32_t>(cb_struct + 0U, audio_code_va);
  fx.mem.Write<std::uint32_t>(cb_struct + 4U, 0x41554430U);

  ctx = fx.MakeCtx({cb_struct, client_idx_ptr});
  XAudioRegisterRenderDriverClient(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto client_idx = fx.mem.Read<std::uint32_t>(client_idx_ptr);

  fx.apu.PumpOnce();
  for (int i = 0; i < 100 && fx.mem.Read<std::uint32_t>(audio_marker_va) == 0U; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  const auto observed_cell_va = fx.mem.Read<std::uint32_t>(audio_cell_ptr_va);
  CHECK(observed_cell_va != 0U);
  CHECK(observed_cell_va != 0x41554430U);
  CHECK(fx.mem.Read<std::uint32_t>(audio_marker_va) == 0x41554430U);

  ctx = fx.MakeCtx({client_idx, 0xA0600000U});
  XAudioSubmitRenderDriverFrame(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.apu.frames_submitted() == 1U);

  ctx = fx.MakeCtx({client_idx});
  XAudioUnregisterRenderDriverClient(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  // XMA 320-context lifecycle.
  const std::uint32_t xma_ctx_out = fx.scratch + 0x100U;
  ctx = fx.MakeCtx({xma_ctx_out});
  XMACreateContext(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto xma_ctx = fx.mem.Read<std::uint32_t>(xma_ctx_out);
  REQUIRE(xma_ctx != 0U);

  ctx = fx.MakeCtx({xma_ctx, 0U});
  XMAInitializeContext(fx.ks, ctx);
  ctx = fx.MakeCtx({xma_ctx, 0xA0700000U, 2048U});
  XMASetInputBuffer0(fx.ks, ctx);
  ctx = fx.MakeCtx({xma_ctx});
  XMAIsInputBuffer0Valid(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);
  ctx = fx.MakeCtx({xma_ctx});
  XMAEnableContext(fx.ks, ctx);
  ctx = fx.MakeCtx({xma_ctx});
  XMAIsInputBuffer0Valid(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);  // consumed cleanly so headless polling never spins
  ctx = fx.MakeCtx({xma_ctx});
  XMASetOutputBufferValid(fx.ks, ctx);
  ctx = fx.MakeCtx({xma_ctx});
  XMAIsOutputBufferValid(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);
  ctx = fx.MakeCtx({xma_ctx, 128U});
  XMASetOutputBufferReadOffset(fx.ks, ctx);
  ctx = fx.MakeCtx({xma_ctx});
  XMAGetOutputBufferReadOffset(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 128U);
  ctx = fx.MakeCtx({xma_ctx});
  XMABlockWhileInUse(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  ctx = fx.MakeCtx({xma_ctx});
  XMADisableContext(fx.ks, ctx);
  ctx = fx.MakeCtx({xma_ctx});
  XMAReleaseContext(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  (void)fx.mem.Deallocate(audio_code_va);
}

// ============================================================================
// 7. Crypto (NIST/RFC Test Vectors), XConfig, DbgPrint, RTL & Modules
// ============================================================================

TEST_CASE("xboxkrnl XeCrypt SHA-1, HMAC-SHA1, AES-128, RC4, and Random standard vectors",
          "[kernel][xboxkrnl][crypto]") {
  XboxkrnlFixture fx;

  // 7A. SHA-1 FIPS 180-4 test vector ("abc" -> a9993e364706816aba3e25717850c26c9cd0d89d).
  const std::uint32_t sha_state = fx.scratch + 0x000U;
  const std::uint32_t inp_va = fx.scratch + 0x100U;
  const std::uint32_t out_va = fx.scratch + 0x200U;
  fx.mem.CopyToGuest(inp_va, "abc", 3U);

  auto ctx = fx.MakeCtx({sha_state});
  XeCryptShaInit(fx.ks, ctx);
  ctx = fx.MakeCtx({sha_state, inp_va, 1U});
  XeCryptShaUpdate(fx.ks, ctx);
  ctx = fx.MakeCtx({sha_state, inp_va + 1U, 2U});
  XeCryptShaUpdate(fx.ks, ctx);
  ctx = fx.MakeCtx({sha_state, out_va, 20U});
  XeCryptShaFinal(fx.ks, ctx);

  std::array<std::uint8_t, 20> sha_out{};
  fx.mem.CopyFromGuest(sha_out.data(), out_va, sha_out.size());
  CHECK(BytesToHex(sha_out) == "a9993e364706816aba3e25717850c26c9cd0d89d");

  // Multi-chunk XeCryptSha ("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq").
  constexpr std::string_view p1 = "abcdbcdecdefdefgefgh";
  constexpr std::string_view p2 = "fghighijhijkijkljklm";
  constexpr std::string_view p3 = "klmnlmnomnopnopq";
  fx.mem.CopyToGuest(inp_va + 0x00U, p1.data(), p1.size());
  fx.mem.CopyToGuest(inp_va + 0x40U, p2.data(), p2.size());
  fx.mem.CopyToGuest(inp_va + 0x80U, p3.data(), p3.size());
  ctx = fx.MakeCtx(
      {inp_va, p1.size(), inp_va + 0x40U, p2.size(), inp_va + 0x80U, p3.size(), out_va, 20U});
  XeCryptSha(fx.ks, ctx);
  fx.mem.CopyFromGuest(sha_out.data(), out_va, sha_out.size());
  CHECK(BytesToHex(sha_out) == "84983e441c3bd26ebaae4aa1f95129e5e54670f1");

  // 7B. HMAC-SHA1 RFC 2202 vector #2 ("Jefe" / "what do ya want for nothing?").
  const std::uint32_t hmac_key = fx.scratch + 0x300U;
  const std::uint32_t hmac_msg = fx.scratch + 0x320U;
  fx.mem.CopyToGuest(hmac_key, "Jefe", 4U);
  fx.mem.CopyToGuest(hmac_msg, "what do ya want for nothing?", 28U);
  ctx = fx.MakeCtx({hmac_key, 4U, hmac_msg, 28U, 0U, 0U, 0U, 0U, out_va, 20U});
  XeCryptHmacSha(fx.ks, ctx);
  fx.mem.CopyFromGuest(sha_out.data(), out_va, sha_out.size());
  CHECK(BytesToHex(sha_out) == "effcdf6ae5eb2fa2d27416d5f184df9c259a7c79");

  // 7C. AES-128 ECB (NIST FIPS 197 Appendix B) & CBC round-trip with IV chaining.
  const std::uint32_t aes_state = fx.scratch + 0x400U;
  const std::uint32_t aes_key = fx.scratch + 0x500U;
  const std::uint32_t aes_pt = fx.scratch + 0x520U;
  const std::uint32_t aes_ct = fx.scratch + 0x540U;
  const std::uint32_t aes_dec = fx.scratch + 0x560U;
  const std::uint32_t aes_iv = fx.scratch + 0x580U;

  const std::array<std::uint8_t, 16> fips_key = {0x2B, 0x7E, 0x15, 0x16, 0x28, 0xAE, 0xD2, 0xA6,
                                                 0xAB, 0xF7, 0x15, 0x88, 0x09, 0xCF, 0x4F, 0x3C};
  const std::array<std::uint8_t, 16> fips_pt = {0x32, 0x43, 0xF6, 0xA8, 0x88, 0x5A, 0x30, 0x8D,
                                                0x31, 0x31, 0x98, 0xA2, 0xE0, 0x37, 0x07, 0x34};
  fx.mem.CopyToGuest(aes_key, fips_key.data(), 16U);
  fx.mem.CopyToGuest(aes_pt, fips_pt.data(), 16U);

  ctx = fx.MakeCtx({aes_state, aes_key});
  XeCryptAesKey(fx.ks, ctx);
  ctx = fx.MakeCtx({aes_state, aes_pt, aes_ct, 1U});
  XeCryptAesEcb(fx.ks, ctx);
  std::array<std::uint8_t, 16> aes_out{};
  fx.mem.CopyFromGuest(aes_out.data(), aes_ct, 16U);
  CHECK(BytesToHex(aes_out) == "3925841d02dc09fbdc118597196a0b32");

  ctx = fx.MakeCtx({aes_state, aes_ct, aes_dec, 0U});
  XeCryptAesEcb(fx.ks, ctx);
  fx.mem.CopyFromGuest(aes_out.data(), aes_dec, 16U);
  CHECK(aes_out == fips_pt);

  // CBC 32-byte round-trip.
  const std::array<std::uint8_t, 16> init_iv = {0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
                                                0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F};
  fx.mem.CopyToGuest(aes_iv, init_iv.data(), 16U);
  ctx = fx.MakeCtx({aes_state, aes_pt, 16U, aes_ct, aes_iv, 1U});
  XeCryptAesCbc(fx.ks, ctx);
  fx.mem.CopyToGuest(aes_iv, init_iv.data(), 16U);
  ctx = fx.MakeCtx({aes_state, aes_ct, 16U, aes_dec, aes_iv, 0U});
  XeCryptAesCbc(fx.ks, ctx);
  fx.mem.CopyFromGuest(aes_out.data(), aes_dec, 16U);
  CHECK(aes_out == fips_pt);

  // 7D. RC4 standard vector ("Key" / "Plaintext" -> bbf316e8d940af0ad3).
  const std::uint32_t rc4_state = fx.scratch + 0x600U;
  const std::uint32_t rc4_key = fx.scratch + 0x720U;
  const std::uint32_t rc4_buf = fx.scratch + 0x740U;
  fx.mem.CopyToGuest(rc4_key, "Key", 3U);
  fx.mem.CopyToGuest(rc4_buf, "Plaintext", 9U);

  ctx = fx.MakeCtx({rc4_state, rc4_key, 3U});
  XeCryptRc4Key(fx.ks, ctx);
  ctx = fx.MakeCtx({rc4_state, rc4_buf, 9U});
  XeCryptRc4Ecb(fx.ks, ctx);
  std::array<std::uint8_t, 9> rc4_out{};
  fx.mem.CopyFromGuest(rc4_out.data(), rc4_buf, 9U);
  CHECK(BytesToHex(rc4_out) == "bbf316e8d940af0ad3");

  // One-shot XeCryptRc4 decrypts back to "Plaintext".
  ctx = fx.MakeCtx({rc4_key, 3U, rc4_buf, 9U});
  XeCryptRc4(fx.ks, ctx);
  std::string rc4_plain(9U, '\0');
  fx.mem.CopyFromGuest(rc4_plain.data(), rc4_buf, 9U);
  CHECK(rc4_plain == "Plaintext");

  // 7E. XeCryptRandom entropy check.
  const std::uint32_t rnd1 = fx.scratch + 0x800U;
  const std::uint32_t rnd2 = fx.scratch + 0x840U;
  ctx = fx.MakeCtx({rnd1, 32U});
  XeCryptRandom(fx.ks, ctx);
  ctx = fx.MakeCtx({rnd2, 32U});
  XeCryptRandom(fx.ks, ctx);
  std::array<std::uint8_t, 32> b1{};
  std::array<std::uint8_t, 32> b2{};
  fx.mem.CopyFromGuest(b1.data(), rnd1, 32U);
  fx.mem.CopyFromGuest(b2.data(), rnd2, 32U);
  CHECK(b1 != b2);
}

TEST_CASE("xboxkrnl XConfig, DbgPrint, RTL strings/formatting/time, and module resolution",
          "[kernel][xboxkrnl][rtl]") {
  XboxkrnlFixture fx;

  // XConfig default query + buffer-too-small + Set/Get round-trip.
  const std::uint32_t cfg_buf = fx.scratch + 0x000U;
  const std::uint32_t req_sz = fx.scratch + 0x020U;
  auto ctx = fx.MakeCtx({0x0002U, 0x0003U, cfg_buf, 2U, req_sz});  // Language (4 bytes)
  ExGetXConfigSetting(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_buffer_too_small);
  CHECK(fx.mem.Read<std::uint16_t>(req_sz) == 4U);

  ctx = fx.MakeCtx({0x0002U, 0x0003U, cfg_buf, 4U, req_sz});
  ExGetXConfigSetting(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(cfg_buf) == 1U);  // English

  fx.mem.Write<std::uint32_t>(cfg_buf, 2U);  // Japanese
  ctx = fx.MakeCtx({0x0002U, 0x0003U, cfg_buf, 4U});
  ExSetXConfigSetting(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  fx.mem.Write<std::uint32_t>(cfg_buf, 0U);
  ctx = fx.MakeCtx({0x0002U, 0x0003U, cfg_buf, 4U, req_sz});
  ExGetXConfigSetting(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(cfg_buf) == 2U);

  // DbgPrint captured via custom spdlog sink -> verifies kKernel Unified Logging routing.
  auto sink = std::make_shared<CaptureLogSink>();
  xello::base::AddLogSink(sink);
  const std::uint32_t fmt_va = fx.scratch + 0x100U;
  const std::uint32_t str_arg = fx.scratch + 0x140U;
  (void)WriteGuestString(fx.mem, fmt_va, "Hello %s #%d 0x%04X\n", 64U);
  (void)WriteGuestString(fx.mem, str_arg, "Xello", 32U);
  ctx = fx.MakeCtx({fmt_va, str_arg, 360U, 0xBEEFU});
  DbgPrint(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  xello::base::ClearExtraLogSinks();

  const std::vector<std::string> logs = sink->Messages();
  bool found_dbg = false;
  for (const std::string& line : logs) {
    if (line.find("Hello Xello #360 0xBEEF") != std::string::npos) {
      found_dbg = true;
      break;
    }
  }
  CHECK(found_dbg);

  // RtlInitAnsiString / RtlAnsiStringToUnicodeString / RtlUnicodeStringToAnsiString / RtlFree*.
  const std::uint32_t cstr_va = fx.scratch + 0x200U;
  const std::uint32_t ansi_va = fx.scratch + 0x240U;
  const std::uint32_t uni_va = fx.scratch + 0x250U;
  const std::uint32_t ansi2_va = fx.scratch + 0x260U;
  (void)WriteGuestString(fx.mem, cstr_va, "Xenon360", 32U);
  ctx = fx.MakeCtx({ansi_va, cstr_va});
  RtlInitAnsiString(fx.ks, ctx);
  CHECK(ReadGuestAnsiString(fx.mem, ansi_va) == "Xenon360");

  ctx = fx.MakeCtx({uni_va, ansi_va, 1U});
  RtlAnsiStringToUnicodeString(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(ReadGuestUnicodeString(fx.mem, uni_va) == "Xenon360");

  ctx = fx.MakeCtx({ansi2_va, uni_va, 1U});
  RtlUnicodeStringToAnsiString(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(ReadGuestAnsiString(fx.mem, ansi2_va) == "Xenon360");

  ctx = fx.MakeCtx({ansi_va, ansi2_va, 1U});
  RtlCompareString(fx.ks, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == 0);

  ctx = fx.MakeCtx({uni_va});
  RtlFreeUnicodeString(fx.ks, ctx);
  ctx = fx.MakeCtx({ansi2_va});
  RtlFreeAnsiString(fx.ks, ctx);

  // RtlFillMemoryUlong / RtlCompareMemoryUlong / RtlCompareMemory / RtlMultiByteToUnicodeN /
  // RtlUnicodeToMultiByteN.
  const std::uint32_t m1 = fx.scratch + 0x300U;
  const std::uint32_t m2 = fx.scratch + 0x340U;
  ctx = fx.MakeCtx({m1, 16U, 0x11223344U});
  RtlFillMemoryUlong(fx.ks, ctx);
  ctx = fx.MakeCtx({m2, 16U, 0x11223344U});
  RtlFillMemoryUlong(fx.ks, ctx);
  ctx = fx.MakeCtx({m1, 16U, 0x11223344U});
  RtlCompareMemoryUlong(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 16U);
  fx.mem.Write<std::uint8_t>(m2 + 10U, 0xFFU);
  ctx = fx.MakeCtx({m1, m2, 16U});
  RtlCompareMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 10U);

  const std::uint32_t mb_out = fx.scratch + 0x380U;
  const std::uint32_t uni_out = fx.scratch + 0x3A0U;
  const std::uint32_t res_len = fx.scratch + 0x3E0U;
  ctx = fx.MakeCtx({uni_out, 32U, res_len, cstr_va, 8U});
  RtlMultiByteToUnicodeN(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(res_len) == 16U);
  ctx = fx.MakeCtx({mb_out, 32U, res_len, uni_out, 16U});
  RtlUnicodeToMultiByteN(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(res_len) == 8U);

  // RtlSnprintf / RtlSprintf / RtlVsnprintf / RtlNtStatusToDosError.
  const std::uint32_t out_str = fx.scratch + 0x400U;
  const std::uint32_t sn_fmt = fx.scratch + 0x460U;
  (void)WriteGuestString(fx.mem, sn_fmt, "v=%d,%x", 32U);
  ctx = fx.MakeCtx({out_str, 32U, sn_fmt, 42U, 0xABU});
  RtlSnprintf(fx.ks, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == 7);
  CHECK(ReadGuestString(fx.mem, out_str) == "v=42,ab");

  const std::uint32_t va_buf = fx.scratch + 0x490U;
  fx.mem.Write<std::uint64_t>(va_buf + 0U, 99ULL);
  fx.mem.Write<std::uint64_t>(va_buf + 8U, 0x10ULL);
  ctx = fx.MakeCtx({out_str, 32U, sn_fmt, va_buf});
  RtlVsnprintf(fx.ks, ctx);
  CHECK(ReadGuestString(fx.mem, out_str) == "v=99,10");

  ctx = fx.MakeCtx({x_status_invalid_handle});
  RtlNtStatusToDosError(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 6U);
  ctx = fx.MakeCtx({x_status_no_such_file});
  RtlNtStatusToDosError(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 2U);

  // RtlTimeFieldsToTime / RtlTimeToTimeFields exact leap-year & Unix-epoch round-trip.
  const std::uint32_t tf_va = fx.scratch + 0x500U;
  const std::uint32_t ft_va = fx.scratch + 0x520U;
  const std::uint32_t tf2_va = fx.scratch + 0x530U;

  GuestTimeFields unix_epoch{};
  unix_epoch.year = 1970;
  unix_epoch.month = 1;
  unix_epoch.day = 1;
  unix_epoch.hour = 0;
  unix_epoch.minute = 0;
  unix_epoch.second = 0;
  unix_epoch.millisecond = 0;
  fx.mem.CopyToGuest(tf_va, &unix_epoch, sizeof(unix_epoch));
  ctx = fx.MakeCtx({tf_va, ft_va});
  RtlTimeFieldsToTime(fx.ks, ctx);
  REQUIRE(ctx.r[3] == 1ULL);
  CHECK(fx.mem.Read<std::uint64_t>(ft_va) == xello::base::unix_to_filetime_epoch_offset);

  GuestTimeFields leap_day{};
  leap_day.year = 2000;
  leap_day.month = 2;
  leap_day.day = 29;
  leap_day.hour = 13;
  leap_day.minute = 45;
  leap_day.second = 59;
  leap_day.millisecond = 250;
  fx.mem.CopyToGuest(tf_va, &leap_day, sizeof(leap_day));
  ctx = fx.MakeCtx({tf_va, ft_va});
  RtlTimeFieldsToTime(fx.ks, ctx);
  REQUIRE(ctx.r[3] == 1ULL);
  ctx = fx.MakeCtx({ft_va, tf2_va});
  RtlTimeToTimeFields(fx.ks, ctx);
  GuestTimeFields rt{};
  fx.mem.CopyFromGuest(&rt, tf2_va, sizeof(rt));
  CHECK(rt.year.Value() == 2000);
  CHECK(rt.month.Value() == 2);
  CHECK(rt.day.Value() == 29);
  CHECK(rt.hour.Value() == 13);
  CHECK(rt.minute.Value() == 45);
  CHECK(rt.second.Value() == 59);
  CHECK(rt.millisecond.Value() == 250);
  CHECK(rt.weekday.Value() == 2);  // 2000-02-29 was Tuesday

  // XexGetModuleHandle & XexGetProcedureAddress for xboxkrnl.exe!@0x0083.
  const std::uint32_t mod_name = fx.scratch + 0x560U;
  const std::uint32_t mod_h_out = fx.scratch + 0x580U;
  const std::uint32_t proc_out = fx.scratch + 0x584U;
  (void)WriteGuestString(fx.mem, mod_name, "xboxkrnl.exe", 32U);
  ctx = fx.MakeCtx({mod_name, mod_h_out});
  XexGetModuleHandle(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto krnl_h = fx.mem.Read<std::uint32_t>(mod_h_out);
  ctx = fx.MakeCtx({krnl_h, 0x0083U, proc_out});
  XexGetProcedureAddress(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(proc_out) ==
        fx.ks.hle_dispatcher().FindThunkAddress("xboxkrnl.exe", 0x0083U));

  // Notifications, SMC & HalReturnToFirmware.
  ctx = fx.MakeCtx({fx.scratch + 0x600U, 1U});
  ExRegisterTitleTerminateNotification(fx.ks, ctx);
  ExRegisterThreadNotification(fx.ks, ctx);
  const std::uint32_t smc_in = fx.scratch + 0x620U;
  const std::uint32_t smc_out = fx.scratch + 0x640U;
  fx.mem.Write<std::uint8_t>(smc_in, 0x0AU);
  ctx = fx.MakeCtx({smc_in, smc_out});
  HalSendSMCMessage(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint8_t>(smc_out + 1U) == 0x60U);

  ctx = fx.MakeCtx({5U});
  HalReturnToFirmware(fx.ks, ctx);
  CHECK(fx.ks.IsTitleTerminationRequested());
  CHECK(fx.ks.title_exit_code() == 5U);
}

namespace {

// Builds a minimal valid unencrypted uncompressed XEX2 binary for testing XexLoadImage,
// XexGetModuleSection, XexPcToFileHeader, XexCheckExecutablePrivilege, and RtlImageXexHeaderField.
std::vector<std::byte> BuildMinimalTestXex2(std::uint32_t base_addr, std::uint32_t title_id,
                                            bool with_export = false) {
  using xello::base::AlignUp;
  using xello::base::StoreBigEndian;
  using xello::base::StoreLittleEndian;

  constexpr std::uint32_t image_size = 0x4000U;
  std::vector<std::byte> pe(image_size, std::byte{0});
  auto* pe_u8 = reinterpret_cast<std::uint8_t*>(pe.data());

  StoreLittleEndian<std::uint16_t>(pe_u8 + 0x00U, 0x5A4DU);
  constexpr std::uint32_t pe_off = 0x80U;
  StoreLittleEndian<std::uint32_t>(pe_u8 + 0x3CU, pe_off);
  StoreLittleEndian<std::uint32_t>(pe_u8 + pe_off, 0x00004550U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + pe_off + 4U, 0x01F2U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + pe_off + 6U, 3U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + pe_off + 20U, 0xE0U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + pe_off + 22U, 0x0102U);

  const std::size_t opt_off = pe_off + 24U;
  StoreLittleEndian<std::uint16_t>(pe_u8 + opt_off + 0U, 0x010BU);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 16U, 0x1000U);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 28U, base_addr);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 56U, image_size);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 92U, 16U);

  const auto write_sec = [&](std::size_t idx, std::string_view name, std::uint32_t rva,
                             std::uint32_t vsize, std::uint32_t chars) {
    std::uint8_t* s = pe_u8 + opt_off + 0xE0U + (idx * 40U);
    const std::size_t n = std::min<std::size_t>(name.size(), 8U);
    for (std::size_t i = 0U; i < n; ++i) {
      s[i] = static_cast<std::uint8_t>(name[i]);
    }
    StoreLittleEndian<std::uint32_t>(s + 8U, vsize);
    StoreLittleEndian<std::uint32_t>(s + 12U, rva);
    StoreLittleEndian<std::uint32_t>(s + 16U, vsize);
    StoreLittleEndian<std::uint32_t>(s + 20U, rva);
    StoreLittleEndian<std::uint32_t>(s + 36U, chars);
  };
  write_sec(0U, ".text", 0x1000U, 0x1000U, 0x60000020U);
  write_sec(1U, ".rdata", 0x2000U, 0x1000U, 0x40000040U);
  write_sec(2U, ".data", 0x3000U, 0x1000U, 0xC0000040U);
  StoreBigEndian<std::uint32_t>(pe_u8 + 0x1000U, 0x4E800020U);

  std::uint32_t xex_export_table_va = 0U;
  if (with_export) {
    // Xex2ExportTable at RVA 0x2400 exporting ordinal 1 -> base_addr + 0x1000.
    constexpr std::uint32_t exp_rva = 0x2400U;
    xex_export_table_va = base_addr + exp_rva;
    StoreBigEndian<std::uint32_t>(pe_u8 + exp_rva + 0x20U, base_addr >> 16U);  // imagebaseaddr>>16
    StoreBigEndian<std::uint32_t>(pe_u8 + exp_rva + 0x24U, 1U);                // count
    StoreBigEndian<std::uint32_t>(pe_u8 + exp_rva + 0x28U, 1U);                // base ordinal
    StoreBigEndian<std::uint32_t>(pe_u8 + exp_rva + 0x2CU, 0x1000U);           // ord 1 RVA
  }

  std::vector<std::byte> hdr;
  const auto append_zeros = [&](std::size_t n) -> std::size_t {
    const std::size_t off = hdr.size();
    hdr.resize(off + n, std::byte{0});
    return off;
  };
  const auto align_hdr = [&](std::size_t align) {
    hdr.resize(AlignUp<std::size_t>(hdr.size(), align), std::byte{0});
  };

  constexpr std::uint32_t opt_count = 8U;
  (void)append_zeros(sizeof(Xex2RawHeader) + (opt_count * sizeof(Xex2RawOptHeader)));
  std::vector<Xex2OptHeader> opts;
  const auto add_opt = [&](Xex2OptHeaderKey k, std::uint32_t v) {
    opts.push_back(Xex2OptHeader{.key = static_cast<std::uint32_t>(k), .value = v});
  };

  align_hdr(4U);
  const auto fmt_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(8U);
  StoreBigEndian<std::uint32_t>(hdr.data() + fmt_off + 0U, 8U);
  StoreBigEndian<std::uint16_t>(hdr.data() + fmt_off + 4U,
                                static_cast<std::uint16_t>(Xex2EncryptionType::kNotEncrypted));
  StoreBigEndian<std::uint16_t>(hdr.data() + fmt_off + 6U,
                                static_cast<std::uint16_t>(Xex2CompressionType::kNone));
  add_opt(Xex2OptHeaderKey::kBaseFileFormat, fmt_off);

  add_opt(Xex2OptHeaderKey::kEntryPoint, base_addr + 0x1000U);
  add_opt(Xex2OptHeaderKey::kImageBaseAddress, base_addr);
  add_opt(Xex2OptHeaderKey::kDefaultStackSize, 0x10000U);
  add_opt(Xex2OptHeaderKey::kDefaultHeapSize, 0x20000U);
  add_opt(Xex2OptHeaderKey::kSystemFlags, 0x00000005U);

  align_hdr(4U);
  const auto exec_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(sizeof(Xex2RawExecutionInfo));
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x00U, 0x11223344U);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x04U, 0x20044970U);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x08U, 0x20044970U);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x0CU, title_id);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x14U, title_id);
  add_opt(Xex2OptHeaderKey::kExecutionInfo, exec_off);

  align_hdr(4U);
  const auto tls_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(sizeof(Xex2RawTlsInfo));
  StoreBigEndian<std::uint32_t>(hdr.data() + tls_off + 0x00U, 8U);
  StoreBigEndian<std::uint32_t>(hdr.data() + tls_off + 0x04U, base_addr + 0x3000U);
  StoreBigEndian<std::uint32_t>(hdr.data() + tls_off + 0x08U, 0x40U);
  StoreBigEndian<std::uint32_t>(hdr.data() + tls_off + 0x0CU, 0x10U);
  add_opt(Xex2OptHeaderKey::kTlsInfo, tls_off);

  align_hdr(16U);
  const auto sec_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(sizeof(Xex2RawSecurityInfo));
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x000U, sizeof(Xex2RawSecurityInfo));
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x004U, image_size);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x10CU,
                                static_cast<std::uint32_t>(Xex2ImageFlags::kPageSize4KB));
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x110U, base_addr);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x160U, xex_export_table_va);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x178U, 0xFFFFFFFFU);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x17CU, 0x000000FFU);

  align_hdr(0x100U);
  const auto pe_data_offset = static_cast<std::uint32_t>(hdr.size());
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x00U, kXex2Magic);
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x04U,
                                static_cast<std::uint32_t>(with_export ? Xex2ModuleFlags::kDllModule
                                                                       : Xex2ModuleFlags::kTitle));
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x08U, pe_data_offset);
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x10U, sec_off);
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x14U, opt_count);
  for (std::size_t i = 0U; i < opts.size(); ++i) {
    const std::size_t off = sizeof(Xex2RawHeader) + (i * sizeof(Xex2RawOptHeader));
    StoreBigEndian<std::uint32_t>(hdr.data() + off + 0U, opts[i].key);
    StoreBigEndian<std::uint32_t>(hdr.data() + off + 4U, opts[i].value);
  }
  hdr.insert(hdr.end(), pe.begin(), pe.end());
  return hdr;
}

}  // namespace

TEST_CASE("xboxkrnl memory edge cases, protections, large pools, and kernel stacks",
          "[kernel][xboxkrnl][memory]") {
  XboxkrnlFixture fx;
  const std::uint32_t base_ptr = fx.scratch + 0x000U;
  const std::uint32_t size_ptr = fx.scratch + 0x004U;
  const std::uint32_t old_prot_ptr = fx.scratch + 0x008U;
  const std::uint32_t mbi_ptr = fx.scratch + 0x020U;

  // Invalid parameter paths.
  auto ctx = fx.MakeCtx({0U, 0U, 0U, x_mem_commit, x_page_readwrite});
  NtAllocateVirtualMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);

  fx.mem.Write<std::uint32_t>(base_ptr, 0U);
  fx.mem.Write<std::uint32_t>(size_ptr, 0U);
  ctx = fx.MakeCtx({base_ptr, size_ptr, x_mem_commit, x_page_readwrite, 0U});
  NtAllocateVirtualMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);

  // 64 KiB heap reserve + commit + all PageAccess mappings + decommit + release.
  fx.mem.Write<std::uint32_t>(base_ptr, 0U);
  fx.mem.Write<std::uint32_t>(size_ptr, 0x10000U);
  ctx = fx.MakeCtx({base_ptr, size_ptr, x_mem_reserve | x_mem_large_pages, x_page_readwrite});
  NtAllocateVirtualMemory(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto va64 = fx.mem.Read<std::uint32_t>(base_ptr);
  REQUIRE(va64 != 0U);

  // Commit on already-reserved address.
  ctx = fx.MakeCtx({base_ptr, size_ptr, x_mem_commit, x_page_execute_readwrite});
  NtAllocateVirtualMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  // Cycle through all NT page protections to exercise both translation tables.
  constexpr std::array<std::uint32_t, 6> prots = {
      x_page_noaccess, x_page_readonly,     x_page_readwrite,
      x_page_execute,  x_page_execute_read, x_page_execute_readwrite,
  };
  for (const std::uint32_t p : prots) {
    ctx = fx.MakeCtx({base_ptr, size_ptr, p, old_prot_ptr});
    NtProtectVirtualMemory(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

    ctx = fx.MakeCtx({va64});
    MmQueryAddressProtect(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == p);
  }

  // Decommit then release.
  ctx = fx.MakeCtx({base_ptr, size_ptr, x_mem_decommit});
  NtFreeVirtualMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  ctx = fx.MakeCtx({base_ptr, size_ptr, x_mem_release});
  NtFreeVirtualMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  // NtQueryVirtualMemory on unmapped/free VA + invalid params.
  ctx = fx.MakeCtx({0x12340000U, mbi_ptr});
  NtQueryVirtualMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  ctx = fx.MakeCtx({0U, 0U});
  NtQueryVirtualMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);

  // Fixed-address virtual allocation (non-zero requested base).
  fx.mem.Write<std::uint32_t>(base_ptr, 0x35000000U);
  fx.mem.Write<std::uint32_t>(size_ptr, 0x2000U);
  ctx = fx.MakeCtx({base_ptr, size_ptr, x_mem_commit | x_mem_reserve, x_page_readwrite});
  NtAllocateVirtualMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  ctx = fx.MakeCtx({base_ptr, size_ptr, x_mem_release});
  NtFreeVirtualMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  // Physical memory edge cases (zero size, unmapped queries, invalid stats size).
  ctx = fx.MakeCtx({0U, 0U, x_page_readwrite, 0U, 0U, 0U});
  MmAllocatePhysicalMemoryEx(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);
  ctx = fx.MakeCtx({0U, 0U});
  MmFreePhysicalMemory(fx.ks, ctx);
  ctx = fx.MakeCtx({0U});
  MmGetPhysicalAddress(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);
  ctx = fx.MakeCtx({0x00000000U});
  MmIsAddressValid(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);
  ctx = fx.MakeCtx({0U});
  MmQueryAllocationSize(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);
  fx.mem.Write<std::uint32_t>(mbi_ptr, 16U);  // too small
  ctx = fx.MakeCtx({mbi_ptr});
  MmQueryStatistics(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_info_length_mismatch);

  // ExAllocatePoolWithTag (small & large virtual-heap pool) + ExFreePool(0) + unknown size.
  ctx = fx.MakeCtx({128U, 0x54414731U});
  ExAllocatePoolWithTag(fx.ks, ctx);
  const auto small_pool = static_cast<std::uint32_t>(ctx.r[3]);
  REQUIRE(small_pool != 0U);
  ctx = fx.MakeCtx({small_pool});
  ExFreePool(fx.ks, ctx);

  ctx = fx.MakeCtx({0x80000U, 0x42494731U});  // 512 KiB -> virtual heap fallback
  ExAllocatePoolWithTag(fx.ks, ctx);
  const auto big_pool = static_cast<std::uint32_t>(ctx.r[3]);
  REQUIRE(big_pool != 0U);
  ctx = fx.MakeCtx({big_pool});
  ExQueryPoolBlockSize(fx.ks, ctx);
  CHECK(ctx.r[3] == 0x80000ULL);
  ctx = fx.MakeCtx({big_pool});
  ExFreePool(fx.ks, ctx);
  ctx = fx.MakeCtx({0U});
  ExFreePool(fx.ks, ctx);
  ctx = fx.MakeCtx({0x12345678U});
  ExQueryPoolBlockSize(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);

  // Encrypted memory error paths.
  ctx = fx.MakeCtx({0U, 0U});
  NtAllocateEncryptedMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);
  ctx = fx.MakeCtx({0U, 0U});
  NtFreeEncryptedMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);

  // Authentic Xbox 360 4-arg MmMapIoSpace (null, MMIO range, RAM mirror) + kernel stacks.
  ctx = fx.MakeCtx({2U, 0U, 0x1000U, 0U});
  MmMapIoSpace(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);
  ctx = fx.MakeCtx({2U, 0x7FC80000U, 0x1000U, 0U});
  MmMapIoSpace(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 0x7FC80000U);
  ctx = fx.MakeCtx({2U, 0x00100000U, 0x1000U, 0U});
  MmMapIoSpace(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 0xA0100000U);

  ctx = fx.MakeCtx({0x8000U, 0U});
  MmCreateKernelStack(fx.ks, ctx);
  const auto kstack_top = static_cast<std::uint32_t>(ctx.r[3]);
  REQUIRE(kstack_top != 0U);
  ctx = fx.MakeCtx({kstack_top, kstack_top - 0x8000U});
  MmDeleteKernelStack(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  ctx = fx.MakeCtx({0U, 0U});  // default 64 KiB stack
  MmCreateKernelStack(fx.ks, ctx);
  const auto kstack2_top = static_cast<std::uint32_t>(ctx.r[3]);
  REQUIRE(kstack2_top != 0U);
  ctx = fx.MakeCtx({kstack2_top - 0x10000U, 0U});
  MmDeleteKernelStack(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
}

TEST_CASE("xboxkrnl threading lazy dispatchers, queries, SList, alerts, and caches",
          "[kernel][xboxkrnl][threading]") {
  XboxkrnlFixture fx(/*init_backend=*/true);

  // Lazy-created kernel dispatcher objects (written directly into guest RAM without KeInitialize*).
  const std::uint32_t raw_notif_ev = fx.scratch + 0x000U;
  const std::uint32_t raw_sync_ev = fx.scratch + 0x040U;
  const std::uint32_t raw_mutant = fx.scratch + 0x080U;
  const std::uint32_t raw_sem = fx.scratch + 0x0C0U;
  const std::uint32_t raw_ntimer = fx.scratch + 0x100U;
  const std::uint32_t raw_stimer = fx.scratch + 0x140U;

  auto write_hdr = [&](std::uint32_t va, std::uint8_t type, std::int32_t signal_state) {
    GuestDispatcherHeader hdr{};
    hdr.type = type;
    hdr.signal_state = signal_state;
    fx.mem.CopyToGuest(va, &hdr, sizeof(hdr));
  };
  write_hdr(raw_notif_ev, 0U, 1);
  write_hdr(raw_sync_ev, 1U, 1);
  write_hdr(raw_mutant, 2U, 1);
  write_hdr(raw_sem, 5U, 2);
  fx.mem.Write<std::int32_t>(raw_sem + 16U, 4);  // semaphore limit
  write_hdr(raw_ntimer, 8U, 0);
  write_hdr(raw_stimer, 9U, 0);

  const std::uint32_t timeout_ptr = fx.scratch + 0x180U;
  fx.mem.Write<std::uint64_t>(timeout_ptr, 0ULL);  // immediate poll
  auto ctx = fx.MakeCtx({raw_notif_ev, 0U, 0U, 0U, timeout_ptr});
  KeWaitForSingleObject(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  ctx = fx.MakeCtx({raw_sync_ev, 0U, 0U, 0U, timeout_ptr});
  KeWaitForSingleObject(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  ctx = fx.MakeCtx({raw_mutant, 0U, 0U, 0U, timeout_ptr});
  KeWaitForSingleObject(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  ctx = fx.MakeCtx({raw_mutant, 0U, 0U, 0U});
  KeReleaseMutant(fx.ks, ctx);

  ctx = fx.MakeCtx({raw_sem, 0U, 0U, 0U, timeout_ptr});
  KeWaitForSingleObject(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  ctx = fx.MakeCtx({raw_ntimer, static_cast<std::uint64_t>(-10000LL), 0U});
  KeSetTimer(fx.ks, ctx);
  ctx = fx.MakeCtx({raw_ntimer});
  KeCancelTimer(fx.ks, ctx);
  ctx = fx.MakeCtx({raw_stimer});
  KeCancelTimer(fx.ks, ctx);

  // Absolute future timeout in ReadNtTimeoutNs (positive FILETIME).
  const std::uint64_t abs_ft = xello::base::QueryGuestSystemTime() + 10'000ULL;  // +1ms
  fx.mem.Write<std::uint64_t>(timeout_ptr, abs_ft);
  ctx = fx.MakeCtx({raw_ntimer, 0U, 0U, 0U, timeout_ptr});
  KeWaitForSingleObject(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_timeout);

  // Named event/mutant/semaphore/timer + NtQuery* + duplicate-name reuse.
  const std::uint32_t out_h = fx.scratch + 0x1A0U;
  const std::uint32_t q_buf = fx.scratch + 0x1C0U;
  const std::uint32_t name_ansi =
      fx.WriteAnsiString(fx.scratch + 0x200U, fx.scratch + 0x210U, "TestNamedSync");
  const std::uint32_t name_attr = fx.WriteObjectAttr(fx.scratch + 0x240U, name_ansi);

  ctx = fx.MakeCtx({out_h, name_attr, 0U, 1U});
  NtCreateEvent(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto ev_h1 = fx.mem.Read<std::uint32_t>(out_h);
  ctx = fx.MakeCtx({out_h, name_attr, 0U, 0U});
  NtCreateEvent(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_object_name_exists);
  const auto ev_h2 = fx.mem.Read<std::uint32_t>(out_h);
  ctx = fx.MakeCtx({ev_h1, q_buf});
  NtQueryEvent(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  ctx = fx.MakeCtx({raw_notif_ev, 0U, 0U});
  KeSetEventBoostPriority(fx.ks, ctx);

  ctx = fx.MakeCtx({out_h, 0U, 0U});
  NtCreateMutant(fx.ks, ctx);
  const auto mut_h = fx.mem.Read<std::uint32_t>(out_h);
  ctx = fx.MakeCtx({mut_h, q_buf});
  NtQueryMutant(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  ctx = fx.MakeCtx({out_h, 0U, 1U, 3U});
  NtCreateSemaphore(fx.ks, ctx);
  const auto sem_h = fx.mem.Read<std::uint32_t>(out_h);
  ctx = fx.MakeCtx({sem_h, q_buf});
  NtQuerySemaphore(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  ctx = fx.MakeCtx({out_h, 0U, 0U});
  NtCreateTimer(fx.ks, ctx);
  const auto tim_h = fx.mem.Read<std::uint32_t>(out_h);
  ctx = fx.MakeCtx({tim_h, q_buf});
  NtQueryTimer(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  // Thread lifecycle: suspended thread ->
  // NtSuspendThread/KeSuspendThread/KeResumeThread/alerts/APC.
  const std::uint32_t code_va =
      fx.mem.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kExecuteReadWrite);
  REQUIRE(code_va != 0U);
  const std::array<std::uint32_t, 2> ret_zero = {PpcAddi(3U, 0U, 0), ppc_blr};
  WriteGuestWords(fx.mem, code_va, ret_zero);
  const std::uint32_t th_out = fx.scratch + 0x280U;
  const std::uint32_t tid_out = fx.scratch + 0x284U;
  const std::uint32_t prev_cnt = fx.scratch + 0x288U;

  ctx = fx.MakeCtx({th_out, 0x10000U, tid_out, 0U, code_va, 0U, 1U});  // suspended
  ExCreateThread(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto th = fx.mem.Read<std::uint32_t>(th_out);
  const auto tid = fx.mem.Read<std::uint32_t>(tid_out);
  const auto thr_ref = fx.ks.GetThreadById(tid);
  REQUIRE(thr_ref);
  const std::uint32_t kthread_va = thr_ref->kthread_guest_addr();

  ctx = fx.MakeCtx({th, prev_cnt});
  NtSuspendThread(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  ctx = fx.MakeCtx({kthread_va});
  KeSuspendThread(fx.ks, ctx);
  ctx = fx.MakeCtx({kthread_va, 2U});
  KeSetPriorityThread(fx.ks, ctx);
  ctx = fx.MakeCtx({kthread_va, 0U});
  KeAlertThread(fx.ks, ctx);
  ctx = fx.MakeCtx({kthread_va});
  KeAlertResumeThread(fx.ks, ctx);
  ctx = fx.MakeCtx({0U});
  KeTestAlertThread(fx.ks, ctx);
  ctx = fx.MakeCtx({th, code_va, 0U, 0U, 0U});
  NtQueueApcThread(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  KiApcNormalRoutineNop(fx.ks, ctx);

  // Resume until running & complete.
  for (int i = 0; i < 4; ++i) {
    ctx = fx.MakeCtx({kthread_va});
    KeResumeThread(fx.ks, ctx);
  }
  fx.mem.Write<std::uint64_t>(timeout_ptr, static_cast<std::uint64_t>(-5'000'000LL));
  ctx = fx.MakeCtx({th, 0U, 0U, timeout_ptr});
  NtWaitForSingleObjectEx(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  // Spinlock try-acquire, IRQL, cache/FPU/VMX save-restore, stall, process type, stack ptrs, SList.
  const std::uint32_t sl_va = fx.scratch + 0x2C0U;
  fx.mem.Write<std::uint32_t>(sl_va, 0U);
  ctx = fx.MakeCtx({sl_va});
  KeTryToAcquireSpinLockAtRaisedIrql(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);
  ctx = fx.MakeCtx({sl_va});
  KeTryToAcquireSpinLockAtRaisedIrql(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);
  ctx = fx.MakeCtx({sl_va});
  KeReleaseSpinLockFromRaisedIrql(fx.ks, ctx);

  ctx = fx.MakeCtx({2U});
  KfRaiseIrql(fx.ks, ctx);
  ctx = fx.MakeCtx({0U});
  KfLowerIrql(fx.ks, ctx);
  ctx = fx.MakeCtx({1U});
  KeSetCurrentProcessType(fx.ks, ctx);
  KeStallExecutionProcessor(fx.ks, ctx);
  KeEnableFpuExceptions(fx.ks, ctx);
  KeFlushCacheRange(fx.ks, ctx);
  KeSweepDcacheRange(fx.ks, ctx);
  KeSweepIcacheRange(fx.ks, ctx);
  const std::uint32_t save_va = fx.scratch + 0x300U;
  ctx = fx.MakeCtx({save_va});
  KeSaveFloatingPointState(fx.ks, ctx);
  KeRestoreFloatingPointState(fx.ks, ctx);
  KeSaveVectorUnitState(fx.ks, ctx);
  KeRestoreVectorUnitState(fx.ks, ctx);

  ctx = fx.MakeCtx({fx.stack_top - 0x40U, kthread_va, fx.stack_top - 0x2000U, fx.stack_top,
                    fx.stack_top - 0x2000U});
  KeSetCurrentStackPointers(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);

  // InterlockedPopEntrySList + InterlockedFlushSList.
  const std::uint32_t slist_hdr = fx.scratch + 0x340U;
  const std::uint32_t node1 = fx.scratch + 0x360U;
  const std::uint32_t node2 = fx.scratch + 0x370U;
  fx.mem.Write<std::uint32_t>(node1, node2);
  fx.mem.Write<std::uint32_t>(node2, 0U);
  fx.mem.Write<std::uint32_t>(slist_hdr + 0U, node1);
  fx.mem.Write<std::uint16_t>(slist_hdr + 4U, 2U);
  fx.mem.Write<std::uint16_t>(slist_hdr + 6U, 0U);

  ctx = fx.MakeCtx({slist_hdr});
  InterlockedPopEntrySList(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == node1);
  ctx = fx.MakeCtx({slist_hdr});
  InterlockedFlushSList(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == node2);
  ctx = fx.MakeCtx({slist_hdr});
  InterlockedPopEntrySList(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);

  // Contended RtlEnterCriticalSection + RtlTryEnterCriticalSection from second thread.
  const std::uint32_t cs_va = fx.scratch + 0x3A0U;
  ctx = fx.MakeCtx({cs_va});
  RtlInitializeCriticalSection(fx.ks, ctx);
  ctx = fx.MakeCtx({cs_va});
  RtlEnterCriticalSection(fx.ks, ctx);
  std::atomic<bool> try_failed{false};
  std::atomic<bool> acquired_after_release{false};
  std::thread contender([&]() {
    auto tctx = fx.MakeCtx({cs_va});
    RtlTryEnterCriticalSection(fx.ks, tctx);
    try_failed.store(tctx.r[3] == 0ULL);
    tctx = fx.MakeCtx({cs_va});
    RtlEnterCriticalSection(fx.ks, tctx);
    acquired_after_release.store(true);
    tctx = fx.MakeCtx({cs_va});
    RtlLeaveCriticalSection(fx.ks, tctx);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  ctx = fx.MakeCtx({cs_va});
  RtlLeaveCriticalSection(fx.ks, ctx);
  contender.join();
  CHECK(try_failed.load());
  CHECK(acquired_after_release.load());

  // Clocks: KeQueryInterruptTime, NtSetSystemTime, KeBugCheck, ExTerminateTitleProcess.
  ctx = fx.MakeCtx({});
  KeQueryInterruptTime(fx.ks, ctx);
  const std::uint32_t new_t_ptr = fx.scratch + 0x3E0U;
  const std::uint32_t old_t_ptr = fx.scratch + 0x3E8U;
  fx.mem.Write<std::uint64_t>(new_t_ptr, xello::base::QueryGuestSystemTime());
  ctx = fx.MakeCtx({new_t_ptr, old_t_ptr});
  NtSetSystemTime(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  // Close handles cleanly before requesting termination.
  for (const std::uint32_t h : {ev_h1, ev_h2, mut_h, sem_h, tim_h, th}) {
    ctx = fx.MakeCtx({h});
    NtClose(fx.ks, ctx);
  }
  ctx = fx.MakeCtx({0x00000042U});
  KeBugCheck(fx.ks, ctx);
  CHECK(fx.ks.IsTitleTerminationRequested());
  ctx = fx.MakeCtx({7U});
  ExTerminateTitleProcess(fx.ks, ctx);
  CHECK(fx.ks.title_exit_code() == 7U);
  (void)fx.mem.Deallocate(code_va);
}

TEST_CASE("xboxkrnl comprehensive I/O classes, gather write, IOCP, devices, and Ob* manager",
          "[kernel][xboxkrnl][io]") {
  XboxkrnlFixture fx;
  const std::filesystem::path temp_dir =
      std::filesystem::temp_directory_path() / "xello_xboxkrnl_io_full_test";
  std::error_code ec;
  std::filesystem::remove_all(temp_dir, ec);
  std::filesystem::create_directories(temp_dir, ec);
  auto dev = std::make_unique<xello::vfs::HostPathDevice>("\\Device\\FullIo", temp_dir, false);
  REQUIRE(fx.vfs.MountDevice(std::move(dev)) == xello::vfs::VfsStatus::kSuccess);
  REQUIRE(fx.vfs.RegisterSymbolicLink("fio:", "\\Device\\FullIo"));

  const std::uint32_t h_ptr = fx.scratch + 0x000U;
  const std::uint32_t iosb_ptr = fx.scratch + 0x010U;
  const std::uint32_t info_buf = fx.scratch + 0x040U;
  const std::uint32_t offset_ptr = fx.scratch + 0x300U;

  // Create subdirectory + file opened relative to RootDirectory.
  const std::uint32_t sub_ansi =
      fx.WriteAnsiString(fx.scratch + 0x320U, fx.scratch + 0x330U, R"(fio:\sub)");
  const std::uint32_t sub_attr = fx.WriteObjectAttr(fx.scratch + 0x360U, sub_ansi);
  auto ctx = fx.MakeCtx({h_ptr, x_generic_read | x_generic_write, sub_attr, iosb_ptr, 0U, 0x10U, 3U,
                         x_file_create, x_file_directory_file});
  NtCreateFile(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto sub_h = fx.mem.Read<std::uint32_t>(h_ptr);

  // Directory mismatch error: open directory with x_file_non_directory_file.
  ctx = fx.MakeCtx({h_ptr, x_generic_read, sub_attr, iosb_ptr, 0U, 0U, 3U, x_file_open,
                    x_file_non_directory_file});
  NtCreateFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_file_is_a_directory);

  // Relative file under sub_h with x_file_create, collision check, supersede, overwrite,
  // overwrite_if.
  const std::uint32_t rel_ansi =
      fx.WriteAnsiString(fx.scratch + 0x380U, fx.scratch + 0x390U, "data.dat");
  const std::uint32_t rel_attr = fx.WriteObjectAttr(fx.scratch + 0x3B0U, rel_ansi, sub_h);
  ctx = fx.MakeCtx({h_ptr, x_generic_read | x_generic_write, rel_attr, iosb_ptr, 0U, 0x80U, 3U,
                    x_file_create, x_file_synchronous_io_nonalert});
  NtCreateFile(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto fh = fx.mem.Read<std::uint32_t>(h_ptr);

  // Create collision + directory-on-file mismatch.
  ctx = fx.MakeCtx({h_ptr, x_generic_read, rel_attr, iosb_ptr, 0U, 0x80U, 3U, x_file_create, 0U});
  NtCreateFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_object_name_collision);
  ctx = fx.MakeCtx({h_ptr, x_generic_read, rel_attr, iosb_ptr, 0U, 0x80U, 3U, x_file_open,
                    x_file_directory_file});
  NtCreateFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_not_a_directory);

  // NtWriteFileGather across two 4 KiB pages + explicit offset read + async completion event.
  const std::uint32_t gbuf =
      fx.mem.AllocateVirtual(0x2000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(gbuf != 0U);
  fx.mem.FillGuest(gbuf, 0x5AU, 0x1000U);
  fx.mem.FillGuest(gbuf + 0x1000U, 0xA5U, 0x1000U);
  const std::uint32_t seg_arr = fx.scratch + 0x400U;
  fx.mem.Write<std::uint32_t>(seg_arr + 0U, gbuf);
  fx.mem.Write<std::uint32_t>(seg_arr + 4U, 0U);
  fx.mem.Write<std::uint32_t>(seg_arr + 8U, gbuf + 0x1000U);
  fx.mem.Write<std::uint32_t>(seg_arr + 12U, 0U);
  fx.mem.Write<std::uint64_t>(offset_ptr, 0ULL);

  const std::uint32_t ev_h_out = fx.scratch + 0x420U;
  ctx = fx.MakeCtx({ev_h_out, 0U, 0U, 0U});
  NtCreateEvent(fx.ks, ctx);
  const auto async_ev = fx.mem.Read<std::uint32_t>(ev_h_out);

  ctx = fx.MakeCtx({fh, async_ev, 0U, 0U, iosb_ptr, seg_arr, 0x2000U, offset_ptr});
  NtWriteFileGather(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(iosb_ptr + 4U) == 0x2000U);

  // Query ALL NtQueryInformationFile classes + invalid class + short buffer.
  constexpr std::array<std::uint32_t, 10> q_classes = {
      x_file_basic_information,        x_file_standard_information,
      x_file_internal_information,     x_file_name_information,
      x_file_position_information,     x_file_mode_information,
      x_file_alignment_information,    x_file_all_information,
      x_file_network_open_information, x_file_attribute_tag_information,
  };
  for (const std::uint32_t cls : q_classes) {
    ctx = fx.MakeCtx({fh, iosb_ptr, info_buf, 0x200U, cls});
    NtQueryInformationFile(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    // Short buffer check.
    ctx = fx.MakeCtx({fh, iosb_ptr, info_buf, 1U, cls});
    NtQueryInformationFile(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_info_length_mismatch);
  }
  ctx = fx.MakeCtx({fh, iosb_ptr, info_buf, 0x200U, 999U});
  NtQueryInformationFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_info_class);

  // Query ALL NtQueryVolumeInformationFile classes + short buffer + invalid class.
  constexpr std::array<std::uint32_t, 4> vol_classes = {
      x_file_fs_volume_information,
      x_file_fs_size_information,
      x_file_fs_device_information,
      x_file_fs_attribute_information,
  };
  for (const std::uint32_t cls : vol_classes) {
    ctx = fx.MakeCtx({fh, iosb_ptr, info_buf, 0x100U, cls});
    NtQueryVolumeInformationFile(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    ctx = fx.MakeCtx({fh, iosb_ptr, info_buf, 2U, cls});
    NtQueryVolumeInformationFile(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_info_length_mismatch);
  }
  ctx = fx.MakeCtx({fh, iosb_ptr, info_buf, 0x100U, 999U});
  NtQueryVolumeInformationFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_info_class);

  // NtSetInformationFile (Basic, Position, Allocation, EndOfFile, invalid) + NtDeviceIoControlFile.
  ctx = fx.MakeCtx({fh, iosb_ptr, info_buf, 40U, x_file_basic_information});
  NtSetInformationFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  fx.mem.Write<std::uint64_t>(info_buf, 0x1000ULL);
  ctx = fx.MakeCtx({fh, iosb_ptr, info_buf, 8U, x_file_allocation_information});
  NtSetInformationFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  ctx = fx.MakeCtx({fh, iosb_ptr, info_buf, 8U, x_file_end_of_file_information});
  NtSetInformationFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  ctx = fx.MakeCtx({fh, iosb_ptr, info_buf, 8U, 999U});
  NtSetInformationFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_info_class);
  ctx = fx.MakeCtx({fh, 0U, 0U, 0U, iosb_ptr, 0x00070000U, 0U, 0U, 0U, 0U});
  NtDeviceIoControlFile(fx.ks, ctx);

  // Supersede / overwrite_if + disposition delete + NtDeleteFile.
  ctx =
      fx.MakeCtx({h_ptr, x_generic_write, rel_attr, iosb_ptr, 0U, 0x80U, 3U, x_file_supersede, 0U});
  NtCreateFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto sup_h = fx.mem.Read<std::uint32_t>(h_ptr);
  ctx = fx.MakeCtx({sup_h});
  NtClose(fx.ks, ctx);

  fx.mem.Write<std::uint8_t>(info_buf, 1U);
  ctx = fx.MakeCtx({fh, iosb_ptr, info_buf, 1U, x_file_disposition_information});
  NtSetInformationFile(fx.ks, ctx);
  ctx = fx.MakeCtx({fh});
  NtClose(fx.ks, ctx);

  // Create & delete via NtDeleteFile.
  ctx = fx.MakeCtx(
      {h_ptr, x_generic_write, rel_attr, iosb_ptr, 0U, 0x80U, 3U, x_file_overwrite_if, 0U});
  NtCreateFile(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  ctx = fx.MakeCtx({fx.mem.Read<std::uint32_t>(h_ptr)});
  NtClose(fx.ks, ctx);
  ctx = fx.MakeCtx({rel_attr});
  NtDeleteFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  // Ob* Object Manager: TranslateSymbolicLink, ReferenceByName, OpenByName, OpenByPointer,
  // LookupThreadByThreadId, GetWaitableObject, ReferenceObject, ReferenceByHandle type check.
  const std::uint32_t link_in =
      fx.WriteAnsiString(fx.scratch + 0x450U, fx.scratch + 0x460U, "fio:");
  const std::uint32_t link_out = fx.scratch + 0x480U;
  const std::uint32_t link_out_buf = fx.scratch + 0x490U;
  GuestAnsiString dst_ansi{};
  dst_ansi.length = 0U;
  dst_ansi.maximum_length = 64U;
  dst_ansi.buffer = link_out_buf;
  fx.mem.CopyToGuest(link_out, &dst_ansi, sizeof(dst_ansi));
  ctx = fx.MakeCtx({link_in, link_out});
  ObTranslateSymbolicLink(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  const std::uint32_t named_ev_s =
      fx.WriteAnsiString(fx.scratch + 0x4E0U, fx.scratch + 0x4F0U, "ObLookupEvent");
  const std::uint32_t named_ev_attr = fx.WriteObjectAttr(fx.scratch + 0x510U, named_ev_s);
  ctx = fx.MakeCtx({h_ptr, named_ev_attr, 0U, 1U});
  NtCreateEvent(fx.ks, ctx);
  const auto ob_ev_h = fx.mem.Read<std::uint32_t>(h_ptr);

  const std::uint32_t ev_type_va =
      fx.ks.export_resolver().FindExport("xboxkrnl.exe", 0x000EU)->guest_address;
  const std::uint32_t obj_ptr_out = fx.scratch + 0x530U;
  ctx = fx.MakeCtx({named_ev_s, 0U, ev_type_va, 0U, obj_ptr_out});
  ObReferenceObjectByName(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto ob_ev_ptr = fx.mem.Read<std::uint32_t>(obj_ptr_out);
  REQUIRE(ob_ev_ptr != 0U);

  ctx = fx.MakeCtx({ob_ev_ptr});
  ObReferenceObject(fx.ks, ctx);
  ctx = fx.MakeCtx({ob_ev_ptr});
  ObDereferenceObject(fx.ks, ctx);

  const std::uint32_t waitable_out = fx.scratch + 0x534U;
  ctx = fx.MakeCtx({ob_ev_ptr, waitable_out});
  ObGetWaitableObject(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  ctx = fx.MakeCtx({named_ev_attr, ev_type_va, 0U, h_ptr});
  ObOpenObjectByName(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto ob_h_by_name = fx.mem.Read<std::uint32_t>(h_ptr);

  ctx = fx.MakeCtx({ob_ev_ptr, ev_type_va, h_ptr});
  ObOpenObjectByPointer(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto ob_h_by_ptr = fx.mem.Read<std::uint32_t>(h_ptr);

  ctx = fx.MakeCtx({0x9999U, obj_ptr_out});
  ObLookupThreadByThreadId(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_not_found);
  ctx = fx.MakeCtx({0x9999U, obj_ptr_out});
  ObLookupAnyThreadByThreadId(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_not_found);

  // NtCreateIoCompletion / NtSetIoCompletion / NtRemoveIoCompletion + Io* / Fsc* / Stfs*.
  const std::uint32_t iocp_h_out = fx.scratch + 0x540U;
  const std::uint32_t key_out = fx.scratch + 0x544U;
  const std::uint32_t apc_out = fx.scratch + 0x548U;
  ctx = fx.MakeCtx({iocp_h_out, 0U, 0U, 1U});
  NtCreateIoCompletion(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto iocp_h = fx.mem.Read<std::uint32_t>(iocp_h_out);

  ctx = fx.MakeCtx({iocp_h, 0x1111U, 0x2222U, x_status_success, 64U});
  NtSetIoCompletion(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  fx.mem.Write<std::uint64_t>(offset_ptr, 0ULL);
  ctx = fx.MakeCtx({iocp_h, key_out, apc_out, iosb_ptr, offset_ptr});
  NtRemoveIoCompletion(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(key_out) == 0x1111U);
  CHECK(fx.mem.Read<std::uint32_t>(apc_out) == 0x2222U);

  // Empty IOCP times out immediately with zero timeout.
  ctx = fx.MakeCtx({iocp_h, key_out, apc_out, iosb_ptr, offset_ptr});
  NtRemoveIoCompletion(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_timeout);

  // Fsc / Io* / Stfs* helpers.
  ctx = fx.MakeCtx({32U});
  FscSetCacheElementCount(fx.ks, ctx);
  IoCheckShareAccess(fx.ks, ctx);
  IoCompleteRequest(fx.ks, ctx);
  const std::uint32_t dev_out = fx.scratch + 0x550U;
  ctx = fx.MakeCtx({0U, 0U, 0U, 0U, 0U, 0U, dev_out});
  IoCreateDevice(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto dev_va = fx.mem.Read<std::uint32_t>(dev_out);
  REQUIRE(dev_va != 0U);
  ctx = fx.MakeCtx({dev_va});
  IoDeleteDevice(fx.ks, ctx);
  IoDismountVolume(fx.ks, ctx);
  IoDismountVolumeByFileHandle(fx.ks, ctx);
  IoInvalidDeviceRequest(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 0xC0000010U);
  IoRemoveShareAccess(fx.ks, ctx);
  IoSetShareAccess(fx.ks, ctx);
  StfsCreateDevice(fx.ks, ctx);
  StfsControlDevice(fx.ks, ctx);

  for (const std::uint32_t h : {sub_h, async_ev, ob_ev_h, ob_h_by_name, ob_h_by_ptr, iocp_h}) {
    ctx = fx.MakeCtx({h});
    NtClose(fx.ks, ctx);
  }
  (void)fx.mem.Deallocate(gbuf);
  std::filesystem::remove_all(temp_dir, ec);
}

TEST_CASE("xboxkrnl video and audio extended ordinals and ducker APIs",
          "[kernel][xboxkrnl][video][audio]") {
  XboxkrnlFixture fx;

  // Extended Vd* ordinals.
  const std::uint32_t gamma_type = fx.scratch + 0x000U;
  const std::uint32_t gamma_val = fx.scratch + 0x004U;
  const std::uint32_t ov_w = fx.scratch + 0x008U;
  const std::uint32_t ov_h = fx.scratch + 0x00CU;
  const std::uint32_t ov_r = fx.scratch + 0x010U;
  const std::uint32_t scaler_buf = fx.scratch + 0x020U;

  auto ctx = fx.MakeCtx({0xA0500000U, 0x1000U});
  VdSetSystemCommandBuffer(fx.ks, ctx);
  ctx = fx.MakeCtx({0xA0500FFCULL});
  VdSetSystemCommandBufferGpuIdentifierAddress(fx.ks, ctx);
  ctx = fx.MakeCtx({});
  VdQuerySystemCommandBuffer(fx.ks, ctx);
  CHECK(ctx.r[3] == 0xA0500000ULL);

  ctx = fx.MakeCtx({gamma_type, gamma_val});
  VdGetCurrentDisplayGamma(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(gamma_type) == 2U);

  ctx = fx.MakeCtx({0x40000000U});
  VdSetDisplayMode(fx.ks, ctx);
  CHECK(fx.gpu.GetCurrentDisplayMode().width == 1280U);
  CHECK(fx.gpu.GetCurrentDisplayMode().height == 720U);
  ctx = fx.MakeCtx({1920U, 1080U});
  ctx.f[1] = 60.0;
  VdSetDisplayModeOverride(fx.ks, ctx);

  ctx = fx.MakeCtx({ov_w, ov_h, 0U, ov_r});
  VdGetDisplayModeOverride(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(ov_w) == 1920U);
  CHECK(fx.mem.Read<std::uint32_t>(ov_h) == 1080U);

  VdInitializeScaler(fx.ks, ctx);
  ctx = fx.MakeCtx({0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, scaler_buf});
  VdInitializeScalerCommandBuffer(fx.ks, ctx);
  ctx = fx.MakeCtx({0x82001234U, 1U});
  VdRegisterGraphicsNotification(fx.ks, ctx);
  ctx = fx.MakeCtx({0x82001234U, 0U});
  VdRegisterGraphicsNotification(fx.ks, ctx);
  VdCallGraphicsNotificationRoutines(fx.ks, ctx);
  VdBlockUntilGUIIdle(fx.ks, ctx);
  VdRetrainEDRAM(fx.ks, ctx);
  VdRetrainEDRAMWorker(fx.ks, ctx);
  VdShutdownEngines(fx.ks, ctx);

  // Extended XMA + XAudio Ducker ordinals.
  const std::uint32_t xma_out = fx.scratch + 0x100U;
  ctx = fx.MakeCtx({xma_out});
  XMACreateContext(fx.ks, ctx);
  const auto xma_ctx = fx.mem.Read<std::uint32_t>(xma_out);
  REQUIRE(xma_ctx != 0U);

  ctx = fx.MakeCtx({xma_ctx});
  XMASetInputBuffer0Valid(fx.ks, ctx);
  ctx = fx.MakeCtx({xma_ctx, 0xA0710000U, 1024U});
  XMASetInputBuffer1(fx.ks, ctx);
  ctx = fx.MakeCtx({xma_ctx});
  XMAIsInputBuffer1Valid(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);
  ctx = fx.MakeCtx({xma_ctx});
  XMASetInputBuffer1Valid(fx.ks, ctx);
  ctx = fx.MakeCtx({xma_ctx});
  XMAGetOutputBufferWriteOffset(fx.ks, ctx);
  ctx = fx.MakeCtx({xma_ctx});
  XMAGetPacketMetadata(fx.ks, ctx);
  const std::uint32_t loop_va = fx.scratch + 0x120U;
  fx.mem.Write<std::uint32_t>(loop_va + 0U, 10U);
  fx.mem.Write<std::uint32_t>(loop_va + 4U, 100U);
  fx.mem.Write<std::uint8_t>(loop_va + 8U, 2U);
  ctx = fx.MakeCtx({xma_ctx, loop_va});
  XMASetLoopData(fx.ks, ctx);
  ctx = fx.MakeCtx({xma_ctx, 48U});
  XMASetInputBufferReadOffset(fx.ks, ctx);
  ctx = fx.MakeCtx({xma_ctx});
  XMAGetInputBufferReadOffset(fx.ks, ctx);
  CHECK(ctx.r[3] == 48ULL);
  ctx = fx.MakeCtx({xma_ctx});
  XMAReleaseContext(fx.ks, ctx);

  // Ducker getters/setter.
  const std::uint32_t duck_out = fx.scratch + 0x160U;
  ctx = fx.MakeCtx({1U});
  XAudioEnableDucker(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  for (const auto fn : {XAudioGetDuckerLevel, XAudioGetDuckerThreshold, XAudioGetDuckerAttackTime,
                        XAudioGetDuckerReleaseTime, XAudioGetDuckerHoldTime}) {
    ctx = fx.MakeCtx({duck_out});
    fn(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    ctx = fx.MakeCtx({0U});
    fn(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);
  }
}

TEST_CASE("xboxkrnl XEX module loader, RtlImageXexHeaderField, wide/va printf, SEH, and XeKeys",
          "[kernel][xboxkrnl][rtl][xex]") {
  XboxkrnlFixture fx;

  // Mount temp host dir containing synthetic game:\default.xex and game:\helper.xex.
  const std::filesystem::path temp_dir =
      std::filesystem::temp_directory_path() / "xello_xboxkrnl_xex_full_test";
  std::error_code ec;
  std::filesystem::remove_all(temp_dir, ec);
  std::filesystem::create_directories(temp_dir, ec);

  const std::vector<std::byte> title_xex = BuildMinimalTestXex2(0x82000000U, 0x4D530919U, false);
  const std::vector<std::byte> dll_xex = BuildMinimalTestXex2(0x82100000U, 0x4D530919U, true);
  {
    std::ofstream f1(temp_dir / "default.xex", std::ios::binary);
    f1.write(reinterpret_cast<const char*>(title_xex.data()),
             static_cast<std::streamsize>(title_xex.size()));
    std::ofstream f2(temp_dir / "helper.xex", std::ios::binary);
    f2.write(reinterpret_cast<const char*>(dll_xex.data()),
             static_cast<std::streamsize>(dll_xex.size()));
  }
  auto dev = std::make_unique<xello::vfs::HostPathDevice>("\\Device\\Cdrom0", temp_dir, true);
  REQUIRE(fx.vfs.MountDevice(std::move(dev)) == xello::vfs::VfsStatus::kSuccess);
  REQUIRE(fx.vfs.RegisterSymbolicLink("game:", "\\Device\\Cdrom0"));

  // Load main executable into KernelState.
  XexKeyRing keys;
  XexLoadResult load_res{};
  XexModule* main_mod =
      fx.ks.module_manager().LoadModuleFromVfs(R"(game:\default.xex)", fx.vfs, keys, &load_res);
  REQUIRE(main_mod != nullptr);
  REQUIRE(load_res.ok());
  fx.ks.set_executable_module(main_mod);

  // XexLoadImage (builtin modules + real VFS DLL + missing module).
  const std::uint32_t name_va = fx.scratch + 0x000U;
  const std::uint32_t h_out = fx.scratch + 0x080U;
  const std::uint32_t proc_out = fx.scratch + 0x084U;

  for (const char* builtin : {"xboxkrnl.exe", "xam.xex", "xbdm.xex"}) {
    (void)WriteGuestString(fx.mem, name_va, builtin, 64U);
    auto ctx = fx.MakeCtx({name_va, 0U, 0U, h_out});
    XexLoadImage(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    ctx = fx.MakeCtx({name_va, h_out});
    XexGetModuleHandle(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  }

  (void)WriteGuestString(fx.mem, name_va, "helper.xex", 64U);
  auto ctx = fx.MakeCtx({name_va, 0U, 0U, h_out});
  XexLoadImage(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto dll_h = fx.mem.Read<std::uint32_t>(h_out);
  REQUIRE(dll_h != 0U);

  // XexGetProcedureAddress on loaded guest DLL ordinal 1.
  ctx = fx.MakeCtx({dll_h, 1U, proc_out});
  XexGetProcedureAddress(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(proc_out) == 0x82101000U);

  // Missing DLL & XexGetModuleHandle(nullptr -> main exe).
  (void)WriteGuestString(fx.mem, name_va, "does_not_exist.xex", 64U);
  ctx = fx.MakeCtx({name_va, 0U, 0U, h_out});
  XexLoadImage(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_no_such_file);
  ctx = fx.MakeCtx({0U, h_out});
  XexGetModuleHandle(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  // XexGetModuleSection, XexPcToFileHeader, XexCheckExecutablePrivilege, XexLoadImageHeaders,
  // XexUnloadImage.
  const std::uint32_t sec_name_va = fx.scratch + 0x0A0U;
  const std::uint32_t sec_addr_out = fx.scratch + 0x0C0U;
  const std::uint32_t sec_size_out = fx.scratch + 0x0C4U;
  (void)WriteGuestString(fx.mem, sec_name_va, ".text", 16U);
  ctx = fx.MakeCtx({0U, sec_name_va, sec_addr_out, sec_size_out});
  XexGetModuleSection(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(sec_addr_out) == 0x82001000U);

  const std::uint32_t pc_out = fx.scratch + 0x0C8U;
  ctx = fx.MakeCtx({0x82001000U, pc_out});
  XexPcToFileHeader(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 0x82000000U);

  ctx = fx.MakeCtx({0U});
  XexCheckExecutablePrivilege(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);
  ctx = fx.MakeCtx({1U});
  XexCheckExecutablePrivilege(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);

  const std::uint32_t hdr_buf = fx.scratch + 0x100U;
  (void)WriteGuestString(fx.mem, name_va, R"(game:\default.xex)", 64U);
  ctx = fx.MakeCtx({name_va, hdr_buf, 64U});
  XexLoadImageHeaders(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(hdr_buf) == kXex2Magic);
  ctx = fx.MakeCtx({dll_h});
  XexUnloadImage(fx.ks, ctx);

  // RtlImageXexHeaderField across every supported XEX2 key.
  for (const Xex2OptHeaderKey key :
       {Xex2OptHeaderKey::kExecutionInfo, Xex2OptHeaderKey::kTlsInfo, Xex2OptHeaderKey::kEntryPoint,
        Xex2OptHeaderKey::kImageBaseAddress, Xex2OptHeaderKey::kDefaultStackSize,
        Xex2OptHeaderKey::kDefaultHeapSize, Xex2OptHeaderKey::kSystemFlags}) {
    ctx = fx.MakeCtx({0U, static_cast<std::uint32_t>(key)});
    RtlImageXexHeaderField(fx.ks, ctx);
    CHECK(ctx.r[3] != 0ULL);
  }

  // RtlNtStatusToDosError sweep across all mapped NTSTATUS values + default.
  constexpr std::array<std::uint32_t, 22> nt_codes = {
      x_status_success,
      x_status_pending,
      x_status_timeout,
      x_status_unsuccessful,
      x_status_not_implemented,
      x_status_invalid_handle,
      x_status_invalid_parameter,
      x_status_no_such_file,
      x_status_end_of_file,
      x_status_no_memory,
      x_status_access_denied,
      x_status_buffer_too_small,
      x_status_object_name_not_found,
      x_status_object_name_collision,
      x_status_object_path_not_found,
      x_status_access_violation,
      x_status_file_is_a_directory,
      x_status_not_a_directory,
      x_status_no_more_files,
      x_status_not_found,
      x_status_entrypoint_not_found,
      0xC0009999U,
  };
  for (const std::uint32_t code : nt_codes) {
    ctx = fx.MakeCtx({code});
    RtlNtStatusToDosError(fx.ks, ctx);
    if (code == x_status_success) {
      CHECK(ctx.r[3] == 0ULL);
    } else {
      CHECK(ctx.r[3] != 0ULL);
    }
  }

  // FormatGuestPrintf full specifier sweep via RtlSprintf, RtlVsnprintf, RtlVsprintf, RtlSnwprintf,
  // RtlVswprintf.
  const std::uint32_t out_s = fx.scratch + 0x200U;
  const std::uint32_t fmt_s = fx.scratch + 0x280U;
  const std::uint32_t arg_s = fx.scratch + 0x2E0U;
  (void)WriteGuestString(fx.mem, arg_s, "hi", 16U);
  (void)WriteGuestString(fx.mem, fmt_s, "%+d %-4s %04x %o %c %% %p", 64U);
  ctx =
      fx.MakeCtx({out_s, fmt_s, 7U, arg_s, 0x2AU, 010U, static_cast<std::uint64_t>('Z'), 0x8000U});
  RtlSprintf(fx.ks, ctx);
  CHECK(ReadGuestString(fx.mem, out_s, 128U).find("+7 hi") != std::string::npos);

  // va_list formatting (64-bit, float, string).
  const std::uint32_t va_buf = fx.scratch + 0x320U;
  fx.mem.Write<std::uint64_t>(va_buf + 0U, 0x112233445566ULL);
  fx.mem.Write<std::uint64_t>(va_buf + 8U, std::bit_cast<std::uint64_t>(3.25));
  (void)WriteGuestString(fx.mem, fmt_s, "%llx %.2f", 32U);
  ctx = fx.MakeCtx({out_s, 64U, fmt_s, va_buf});
  RtlVsnprintf(fx.ks, ctx);
  CHECK(ReadGuestString(fx.mem, out_s, 64U) == "112233445566 3.25");

  ctx = fx.MakeCtx({out_s, fmt_s, va_buf});
  RtlVsprintf(fx.ks, ctx);
  CHECK(ReadGuestString(fx.mem, out_s, 64U) == "112233445566 3.25");

  // Wide formatting: RtlSnwprintf & RtlVswprintf.
  const std::uint32_t wfmt = fx.scratch + 0x360U;
  const std::uint32_t wout = fx.scratch + 0x3A0U;
  constexpr std::string_view wsrc = "X=%u";
  for (std::size_t i = 0U; i < wsrc.size(); ++i) {
    fx.mem.Write<std::uint16_t>(wfmt + static_cast<std::uint32_t>(i * 2U),
                                static_cast<std::uint16_t>(wsrc[i]));
  }
  fx.mem.Write<std::uint16_t>(wfmt + static_cast<std::uint32_t>(wsrc.size() * 2U), 0U);
  ctx = fx.MakeCtx({wout, 32U, wfmt, 42U});
  RtlSnwprintf(fx.ks, ctx);
  CHECK(ctx.r[3] == 4ULL);
  CHECK(fx.mem.Read<std::uint16_t>(wout) == static_cast<std::uint16_t>('X'));

  ctx = fx.MakeCtx({wout, wfmt, 0U});
  RtlVswprintf(fx.ks, ctx);
  CHECK(ctx.r[3] == 4ULL);

  // RtlInitUnicodeString, RtlFreeUnicodeString, RtlCompareString, RtlCompareStringN,
  // RtlCompareUnicodeString, RtlUpcaseUnicodeChar.
  const std::uint32_t u1_va = fx.scratch + 0x400U;
  const std::uint32_t u2_va = fx.scratch + 0x410U;
  ctx = fx.MakeCtx({u1_va, wfmt});
  RtlInitUnicodeString(fx.ks, ctx);
  ctx = fx.MakeCtx({u2_va, wout});
  RtlInitUnicodeString(fx.ks, ctx);
  ctx = fx.MakeCtx({u1_va, u2_va, 1U});
  RtlCompareUnicodeString(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);

  const std::uint32_t a1_va = fx.WriteAnsiString(fx.scratch + 0x420U, fx.scratch + 0x430U, "Alpha");
  const std::uint32_t a2_va = fx.WriteAnsiString(fx.scratch + 0x440U, fx.scratch + 0x450U, "alpha");
  ctx = fx.MakeCtx({a1_va, a2_va, 1U});
  RtlCompareString(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);
  ctx = fx.MakeCtx(
      {fx.scratch + 0x430U, static_cast<std::uint64_t>(-1), fx.scratch + 0x450U, 5U, 1U});
  RtlCompareStringN(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);
  ctx = fx.MakeCtx({fx.scratch + 0x430U, 5U, fx.scratch + 0x450U, 5U, 0U});
  RtlCompareStringN(fx.ks, ctx);
  CHECK(ctx.r[3] != 0ULL);

  ctx = fx.MakeCtx({'a'});
  RtlUpcaseUnicodeChar(fx.ks, ctx);
  CHECK(ctx.r[3] == static_cast<std::uint64_t>('A'));
  ctx = fx.MakeCtx({0x00E9U});
  RtlUpcaseUnicodeChar(fx.ks, ctx);
  CHECK(ctx.r[3] == 0x00C9ULL);

  // RtlFreeUnicodeString on allocated buffer.
  const std::uint32_t dyn_u = fx.scratch + 0x470U;
  ctx = fx.MakeCtx({dyn_u, a1_va, 1U});
  RtlAnsiStringToUnicodeString(fx.ks, ctx);
  ctx = fx.MakeCtx({dyn_u});
  RtlFreeUnicodeString(fx.ks, ctx);

  // SEH + Debug + XeKeys + Notifications removal.
  const std::uint32_t cap_va = fx.scratch + 0x500U;
  ctx = fx.MakeCtx({cap_va});
  ctx.r[5] = 0xCAFEBABEULL;
  RtlCaptureContext(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint64_t>(cap_va + 0x20U + (5U * 8U)) == 0xCAFEBABEULL);

  fx.mem.Write<std::uint32_t>(cap_va, 0xC0000005U);
  ctx = fx.MakeCtx({cap_va});
  RtlRaiseException(fx.ks, ctx);
  RtlUnwind(fx.ks, ctx);
  CSpecificHandler(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);
  DbgBreakPoint(fx.ks, ctx);
  DbgBreakPointWithStatus(fx.ks, ctx);

  const std::uint32_t cid_raw = fx.scratch + 0x620U;
  const std::uint32_t cid_hex = fx.scratch + 0x630U;
  ctx = fx.MakeCtx({cid_raw, cid_hex});
  XeKeysGetConsoleID(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(ReadGuestString(fx.mem, cid_hex, 16U) == "0011223344");
  ctx = fx.MakeCtx({0U, fx.scratch + 0x640U});
  XeKeysConsolePrivateKeySign(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);
  XeKeysConsoleSignatureVerification(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);

  // Unregister notifications.
  ctx = fx.MakeCtx({fx.scratch + 0x600U, 0U});
  ExRegisterTitleTerminateNotification(fx.ks, ctx);
  ExRegisterThreadNotification(fx.ks, ctx);

  std::filesystem::remove_all(temp_dir, ec);
}

TEST_CASE(
    "xboxkrnl thorough error paths, named sync collisions, live KPCR TLS/IRQL, and multi-block SHA",
    "[kernel][xboxkrnl][coverage]") {
  XboxkrnlFixture fx(/*init_backend=*/true);

  const std::uint32_t out_h = fx.scratch + 0x000U;
  const std::uint32_t iosb = fx.scratch + 0x010U;
  const std::uint32_t buf = fx.scratch + 0x040U;
  const std::uint32_t timeout_ptr = fx.scratch + 0x080U;

  // --- Threading & Sync: named collisions + error paths + live KPCR + NtYield/ExTerminate ---
  const std::uint32_t nm_m = fx.WriteAnsiString(fx.scratch + 0x100U, fx.scratch + 0x110U, "M_Dup");
  const std::uint32_t at_m = fx.WriteObjectAttr(fx.scratch + 0x130U, nm_m);
  auto ctx = fx.MakeCtx({out_h, at_m, 1U});
  NtCreateMutant(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto m1 = fx.mem.Read<std::uint32_t>(out_h);
  ctx = fx.MakeCtx({out_h, at_m, 0U});
  NtCreateMutant(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_object_name_exists);
  const auto m2 = fx.mem.Read<std::uint32_t>(out_h);
  ctx = fx.MakeCtx({0U, 0U, 0U});
  NtCreateMutant(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);

  const std::uint32_t nm_s = fx.WriteAnsiString(fx.scratch + 0x150U, fx.scratch + 0x160U, "S_Dup");
  const std::uint32_t at_s = fx.WriteObjectAttr(fx.scratch + 0x180U, nm_s);
  ctx = fx.MakeCtx({out_h, at_s, 1U, 4U});
  NtCreateSemaphore(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto s1 = fx.mem.Read<std::uint32_t>(out_h);
  ctx = fx.MakeCtx({out_h, at_s, 1U, 4U});
  NtCreateSemaphore(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_object_name_exists);
  const auto s2 = fx.mem.Read<std::uint32_t>(out_h);
  ctx = fx.MakeCtx({out_h, 0U, 5U, 2U});  // initial > max
  NtCreateSemaphore(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);
  ctx = fx.MakeCtx({0U, 0U, 0U, 1U});
  NtCreateSemaphore(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);

  const std::uint32_t nm_t = fx.WriteAnsiString(fx.scratch + 0x1A0U, fx.scratch + 0x1B0U, "T_Dup");
  const std::uint32_t at_t = fx.WriteObjectAttr(fx.scratch + 0x1D0U, nm_t);
  ctx = fx.MakeCtx({out_h, at_t, 0U});
  NtCreateTimer(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto t1 = fx.mem.Read<std::uint32_t>(out_h);
  ctx = fx.MakeCtx({out_h, at_t, 0U});
  NtCreateTimer(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_object_name_exists);
  const auto t2 = fx.mem.Read<std::uint32_t>(out_h);
  ctx = fx.MakeCtx({0U, 0U, 0U});
  NtCreateTimer(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);

  // NtSignalAndWaitForSingleObjectEx error & timeout paths.
  fx.mem.Write<std::uint64_t>(timeout_ptr, 0ULL);
  ctx = fx.MakeCtx({0xBAD00001U, t1, 0U, 0U, timeout_ptr});
  NtSignalAndWaitForSingleObjectEx(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_handle);
  ctx = fx.MakeCtx({s1, 0xBAD00002U, 0U, 0U, timeout_ptr});
  NtSignalAndWaitForSingleObjectEx(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_handle);
  ctx = fx.MakeCtx({t1, s1, 0U, 0U, timeout_ptr});  // timer not signalable by SignalAndWait
  NtSignalAndWaitForSingleObjectEx(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_object_type_mismatch);
  ctx = fx.MakeCtx({s1, t1, 0U, 0U, timeout_ptr});  // signals sem, timer times out
  NtSignalAndWaitForSingleObjectEx(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_timeout);

  // KeSetTimer with a guest KDPC + invalid ptr.
  const std::uint32_t ktim_va = fx.scratch + 0x200U;
  const std::uint32_t kdpc_va = fx.scratch + 0x240U;
  ctx = fx.MakeCtx({ktim_va, 0U});
  KeInitializeTimerEx(fx.ks, ctx);
  ctx = fx.MakeCtx({kdpc_va, 0x82001000U, 0x1234U});
  KeInitializeDpc(fx.ks, ctx);
  ctx = fx.MakeCtx({ktim_va, static_cast<std::uint64_t>(-50000LL), kdpc_va});
  KeSetTimer(fx.ks, ctx);
  ctx = fx.MakeCtx({ktim_va});
  KeCancelTimer(fx.ks, ctx);
  ctx = fx.MakeCtx({0U, 0U, 0U});
  KeSetTimer(fx.ks, ctx);

  // KeInsertQueueApc error paths + KeDelayExecutionThread edge cases + NtYieldExecution.
  ctx = fx.MakeCtx({0U, 0U, 0U, 0U});
  KeInsertQueueApc(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);
  ctx = fx.MakeCtx({0U, 0U, 0U});
  KeDelayExecutionThread(fx.ks, ctx);
  fx.mem.Write<std::uint64_t>(timeout_ptr, 0ULL);
  ctx = fx.MakeCtx({0U, 1U, timeout_ptr});
  KeDelayExecutionThread(fx.ks, ctx);
  NtYieldExecution(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  // RtlEnterCriticalSection / RtlTryEnterCriticalSection invalid ptr + recursive TryEnter.
  ctx = fx.MakeCtx({0U});
  RtlEnterCriticalSection(fx.ks, ctx);
  ctx = fx.MakeCtx({0U});
  RtlTryEnterCriticalSection(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);
  const std::uint32_t cs_va = fx.scratch + 0x280U;
  ctx = fx.MakeCtx({cs_va});
  RtlInitializeCriticalSection(fx.ks, ctx);
  ctx = fx.MakeCtx({cs_va});
  RtlTryEnterCriticalSection(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);
  ctx = fx.MakeCtx({cs_va});
  RtlTryEnterCriticalSection(fx.ks, ctx);  // recursive re-entry
  CHECK(ctx.r[3] == 1ULL);
  ctx = fx.MakeCtx({cs_va});
  RtlLeaveCriticalSection(fx.ks, ctx);
  ctx = fx.MakeCtx({cs_va});
  RtlLeaveCriticalSection(fx.ks, ctx);

  // ExCreateThread + live KPCR TLS/IRQL + ObLookupThreadByThreadId success.
  const std::uint32_t code_va =
      fx.mem.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kExecuteReadWrite);
  REQUIRE(code_va != 0U);
  const std::array<std::uint32_t, 2> ret_zero = {PpcAddi(3U, 0U, 0), ppc_blr};
  WriteGuestWords(fx.mem, code_va, ret_zero);
  const std::uint32_t th_out = fx.scratch + 0x2C0U;
  const std::uint32_t tid_out = fx.scratch + 0x2C4U;
  ctx = fx.MakeCtx({th_out, 0x10000U, tid_out, 0U, code_va, 0U, 1U});
  ExCreateThread(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto th = fx.mem.Read<std::uint32_t>(th_out);
  const auto tid = fx.mem.Read<std::uint32_t>(tid_out);
  const auto thr_ref = fx.ks.GetThreadById(tid);
  REQUIRE(thr_ref);

  // ObLookupThreadByThreadId SUCCESS path + ObReferenceObjectByHandle type mismatch.
  ctx = fx.MakeCtx({tid, buf});
  ObLookupThreadByThreadId(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(buf) == thr_ref->kthread_guest_addr());
  ctx = fx.MakeCtx({thr_ref->kthread_guest_addr()});
  ObDereferenceObject(fx.ks, ctx);

  // Exercise KPCR-backed KeTlsSetValue / KeTlsGetValue / KfRaiseIrql / KfLowerIrql using r[13].
  ctx = fx.MakeCtx({});
  KeTlsAlloc(fx.ks, ctx);
  const auto tls_slot = static_cast<std::uint32_t>(ctx.r[3]);
  ctx = fx.MakeCtx({tls_slot, 0xDEADBEEFU});
  ctx.r[13] = thr_ref->kpcr_guest_addr();
  KeTlsSetValue(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);
  ctx = fx.MakeCtx({tls_slot});
  ctx.r[13] = thr_ref->kpcr_guest_addr();
  KeTlsGetValue(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 0xDEADBEEFU);
  ctx = fx.MakeCtx({2U});
  ctx.r[13] = thr_ref->kpcr_guest_addr();
  KfRaiseIrql(fx.ks, ctx);
  ctx = fx.MakeCtx({0U});
  ctx.r[13] = thr_ref->kpcr_guest_addr();
  KfLowerIrql(fx.ks, ctx);
  ctx = fx.MakeCtx({tls_slot});
  KeTlsFree(fx.ks, ctx);
  ctx = fx.MakeCtx({9999U});
  KeTlsGetValue(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);
  ctx = fx.MakeCtx({9999U, 1U});
  KeTlsSetValue(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);
  ctx = fx.MakeCtx({0U});
  ExTerminateThread(fx.ks, ctx);  // outside XThread -> returns success safely

  // Resume suspended thread so it exits cleanly before NtClose.
  ctx = fx.MakeCtx({th, 0U});
  NtResumeThread(fx.ks, ctx);
  fx.mem.Write<std::uint64_t>(timeout_ptr, static_cast<std::uint64_t>(-5'000'000LL));
  ctx = fx.MakeCtx({th, 0U, 0U, timeout_ptr});
  NtWaitForSingleObjectEx(fx.ks, ctx);

  // --- File I/O & Object Manager error paths, wildcard backtracking, RO device ---
  const std::filesystem::path ro_dir =
      std::filesystem::temp_directory_path() / "xello_xboxkrnl_cov_ro";
  std::error_code ec;
  std::filesystem::remove_all(ro_dir, ec);
  std::filesystem::create_directories(ro_dir, ec);
  {
    std::ofstream f(ro_dir / "sample_abc.txt");
    f << "hello world";
  }
  auto ro_dev = std::make_unique<xello::vfs::HostPathDevice>("\\Device\\RoCov", ro_dir, true);
  REQUIRE(fx.vfs.MountDevice(std::move(ro_dev)) == xello::vfs::VfsStatus::kSuccess);
  REQUIRE(fx.vfs.RegisterSymbolicLink("rocov:", "\\Device\\RoCov"));

  // CreateOrOpenFileImpl error paths: null handle, empty path, missing file, RO write denied.
  ctx = fx.MakeCtx({0U, x_generic_read, 0U, iosb, 0U, 0U, 3U, x_file_open, 0U});
  NtCreateFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);

  const std::uint32_t empty_s = fx.WriteAnsiString(fx.scratch + 0x300U, fx.scratch + 0x310U, "");
  const std::uint32_t empty_a = fx.WriteObjectAttr(fx.scratch + 0x320U, empty_s);
  ctx = fx.MakeCtx({out_h, x_generic_read, empty_a, iosb, 0U, 0U, 3U, x_file_open, 0U});
  NtCreateFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_object_name_not_found);

  const std::uint32_t miss_s =
      fx.WriteAnsiString(fx.scratch + 0x330U, fx.scratch + 0x340U, R"(rocov:\nope.txt)");
  const std::uint32_t miss_a = fx.WriteObjectAttr(fx.scratch + 0x360U, miss_s);
  ctx = fx.MakeCtx({out_h, x_generic_read, miss_a, iosb, 0U, 0U, 3U, x_file_open, 0U});
  NtCreateFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_no_such_file);
  ctx = fx.MakeCtx({out_h, x_generic_write, miss_a, iosb, 0U, 1U, 3U, x_file_create, 0U});
  NtCreateFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_access_denied);

  // Open directory on RO device -> DirectoryVfsFile::ReadSync + wildcard ?/* backtracking.
  const std::uint32_t dir_s =
      fx.WriteAnsiString(fx.scratch + 0x380U, fx.scratch + 0x390U, R"(rocov:\)");
  const std::uint32_t dir_a = fx.WriteObjectAttr(fx.scratch + 0x3B0U, dir_s);
  ctx = fx.MakeCtx({out_h, x_generic_read, dir_a, iosb, 3U, x_file_directory_file});
  NtOpenFile(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto ro_dir_h = fx.mem.Read<std::uint32_t>(out_h);

  // Reading a directory handle exercises DirectoryVfsFile::ReadSync!
  ctx = fx.MakeCtx({ro_dir_h, 0U, 0U, 0U, iosb, buf, 16U, 0U});
  NtReadFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_unsuccessful);

  const std::uint32_t pat_s =
      fx.WriteAnsiString(fx.scratch + 0x3D0U, fx.scratch + 0x3E0U, "sam*?_ab?.txt");
  ctx = fx.MakeCtx({ro_dir_h, 0U, 0U, 0U, iosb, buf, 256U, pat_s, 1U});
  NtQueryDirectoryFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  // Invalid handles & short buffers across Read/Write/Scatter/Gather/SetInfo/QueryDir/Dup/Ob*.
  ctx = fx.MakeCtx({0xBAD00009U, 0U, 0U, 0U, iosb, buf, 16U, 0U});
  NtReadFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_handle);
  NtWriteFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_handle);
  NtReadFileScatter(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_handle);
  NtWriteFileGather(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_handle);
  ctx = fx.MakeCtx({0xBAD00009U, 0U, 0U, 0U, iosb, buf, 64U, 0U, 1U});
  NtQueryDirectoryFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_handle);
  ctx = fx.MakeCtx({0U, 0U, 0U, 0U, iosb, 0U, 16U, 0U});
  NtReadFile(fx.ks, ctx);
  NtWriteFile(fx.ks, ctx);
  NtReadFileScatter(fx.ks, ctx);
  NtWriteFileGather(fx.ks, ctx);

  for (const std::uint32_t scls : {x_file_basic_information, x_file_disposition_information,
                                   x_file_position_information, x_file_end_of_file_information}) {
    ctx = fx.MakeCtx({ro_dir_h, iosb, buf, 0U, scls});
    NtSetInformationFile(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_info_length_mismatch);
  }
  ctx = fx.MakeCtx({0xBAD00009U, iosb, buf, 8U, x_file_position_information});
  NtSetInformationFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_handle);

  ctx = fx.MakeCtx({0xBAD00009U, out_h, 0U});
  NtDuplicateObject(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_handle);
  ctx = fx.MakeCtx({0xBAD00009U, buf, buf + 4U, iosb, timeout_ptr});
  NtRemoveIoCompletion(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_handle);

  // Ob* type-mismatch & not-found error paths.
  const std::uint32_t mut_type_va =
      fx.ks.export_resolver().FindExport("xboxkrnl.exe", 0x0012U)->guest_address;
  ctx = fx.MakeCtx({s1, mut_type_va, buf});
  ObReferenceObjectByHandle(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_object_type_mismatch);
  ctx = fx.MakeCtx({0xBAD00009U, 0U, buf});
  ObReferenceObjectByHandle(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_handle);
  ctx = fx.MakeCtx({nm_s, 0U, mut_type_va, 0U, buf});
  ObReferenceObjectByName(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_object_type_mismatch);
  ctx = fx.MakeCtx({miss_s, 0U, 0U, 0U, buf});
  ObReferenceObjectByName(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_object_name_not_found);
  ctx = fx.MakeCtx({miss_a, 0U, 0U, out_h});
  ObOpenObjectByName(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_object_name_not_found);
  ctx = fx.MakeCtx({0x12345678U, 0U, out_h});
  ObOpenObjectByPointer(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);

  // --- RTL, XConfig, Formatting, Multi-block SHA-1 & XEX error/lookup paths ---
  // XConfig buffer-too-small + unknown setting + ExSetXConfigSetting invalid.
  const std::uint32_t xcfg_sz = fx.scratch + 0x400U;
  ctx = fx.MakeCtx({0x0002U, 0x0003U, buf, 1U, xcfg_sz});
  ExGetXConfigSetting(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_buffer_too_small);
  ctx = fx.MakeCtx({0x00FFU, 0x00FFU, buf, 16U, xcfg_sz});
  ExGetXConfigSetting(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);
  ctx = fx.MakeCtx({0x0003U, 0x000AU, 0U, 4U});
  ExSetXConfigSetting(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);

  // RtlAnsiStringToUnicodeString & RtlUnicodeStringToAnsiString non-allocating + overflow.
  const std::uint32_t src_a =
      fx.WriteAnsiString(fx.scratch + 0x420U, fx.scratch + 0x430U, "LongEnough");
  const std::uint32_t dst_u = fx.scratch + 0x450U;
  GuestUnicodeString small_u{};
  small_u.length = 0U;
  small_u.maximum_length = 4U;
  small_u.buffer = fx.scratch + 0x460U;
  fx.mem.CopyToGuest(dst_u, &small_u, sizeof(small_u));
  ctx = fx.MakeCtx({dst_u, src_a, 0U});
  RtlAnsiStringToUnicodeString(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_buffer_overflow);

  small_u.maximum_length = 64U;
  fx.mem.CopyToGuest(dst_u, &small_u, sizeof(small_u));
  ctx = fx.MakeCtx({dst_u, src_a, 0U});
  RtlAnsiStringToUnicodeString(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  const std::uint32_t dst_a = fx.scratch + 0x4C0U;
  GuestAnsiString small_a{};
  small_a.length = 0U;
  small_a.maximum_length = 3U;
  small_a.buffer = fx.scratch + 0x4D0U;
  fx.mem.CopyToGuest(dst_a, &small_a, sizeof(small_a));
  ctx = fx.MakeCtx({dst_a, dst_u, 0U});
  RtlUnicodeStringToAnsiString(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_buffer_overflow);

  small_a.maximum_length = 32U;
  fx.mem.CopyToGuest(dst_a, &small_a, sizeof(small_a));
  ctx = fx.MakeCtx({dst_a, dst_u, 0U});
  RtlUnicodeStringToAnsiString(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  // RtlTimeFieldsToTime invalid date check.
  GuestTimeFields bad_tf{};
  bad_tf.year = 1500;
  bad_tf.month = 13;
  bad_tf.day = 40;
  fx.mem.CopyToGuest(buf, &bad_tf, sizeof(bad_tf));
  ctx = fx.MakeCtx({buf, buf + 0x20U});
  RtlTimeFieldsToTime(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);

  // FormatGuestPrintf remaining specifiers (%llu, %lld, %u, %i, %X, null %s, %*d, unknown %q).
  const std::uint32_t fmt_va = fx.scratch + 0x500U;
  const std::uint32_t out_va = fx.scratch + 0x560U;
  (void)WriteGuestString(fx.mem, fmt_va, "%llu %lld %u %i %X %s %*d %q", 64U);
  ctx = fx.MakeCtx({out_va, 128U, fmt_va, 100ULL, static_cast<std::uint64_t>(-5LL), 9U,
                    static_cast<std::uint64_t>(-3), 0xABU, 0U, 4U, 7U});
  RtlSnprintf(fx.ks, ctx);
  CHECK(ReadGuestString(fx.mem, out_va, 128U).find("(null)") != std::string::npos);

  // Multi-block streaming SHA-1 (150 bytes split 10 + 130 + 10) vs one-shot XeCryptSha.
  const std::uint32_t sha_state = fx.scratch + 0x600U;
  const std::uint32_t sha_in = fx.scratch + 0x680U;
  const std::uint32_t sha_out1 = fx.scratch + 0x740U;
  const std::uint32_t sha_out2 = fx.scratch + 0x760U;
  fx.mem.FillGuest(sha_in, 0x61U, 150U);
  ctx = fx.MakeCtx({sha_state});
  XeCryptShaInit(fx.ks, ctx);
  ctx = fx.MakeCtx({sha_state, sha_in, 10U});
  XeCryptShaUpdate(fx.ks, ctx);
  ctx = fx.MakeCtx({sha_state, sha_in + 10U, 130U});
  XeCryptShaUpdate(fx.ks, ctx);
  ctx = fx.MakeCtx({sha_state, sha_in + 140U, 10U});
  XeCryptShaUpdate(fx.ks, ctx);
  ctx = fx.MakeCtx({sha_state, sha_out1, 20U});
  XeCryptShaFinal(fx.ks, ctx);
  ctx = fx.MakeCtx({sha_in, 150U, 0U, 0U, 0U, 0U, sha_out2, 20U});
  XeCryptSha(fx.ks, ctx);
  std::array<std::uint8_t, 20> d1{};
  std::array<std::uint8_t, 20> d2{};
  fx.mem.CopyFromGuest(d1.data(), sha_out1, 20U);
  fx.mem.CopyFromGuest(d2.data(), sha_out2, 20U);
  CHECK(d1 == d2);

  // XEX error paths + ExRegisterThreadNotification duplicate/remove.
  ctx = fx.MakeCtx({fx.scratch + 0x7A0U, 1U});
  ExRegisterThreadNotification(fx.ks, ctx);
  ExRegisterThreadNotification(fx.ks, ctx);  // duplicate no-op
  ctx = fx.MakeCtx({fx.scratch + 0x7A0U, 0U});
  ExRegisterThreadNotification(fx.ks, ctx);

  (void)WriteGuestString(fx.mem, buf, "missing_mod.xex", 32U);
  ctx = fx.MakeCtx({buf, out_h});
  XexGetModuleHandle(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_not_found);
  ctx = fx.MakeCtx({0x80000100U, 0xFFFEU, out_h});
  XexGetProcedureAddress(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_entrypoint_not_found);
  ctx = fx.MakeCtx({0U, 0x10000U, out_h});
  XexGetProcedureAddress(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);
  ctx = fx.MakeCtx({buf, buf + 0x40U, 64U});
  XexLoadImageHeaders(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_no_such_file);
  ctx = fx.MakeCtx({0U, buf, out_h, out_h + 4U});
  XexGetModuleSection(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_not_found);

  for (const std::uint32_t h : {m1, m2, s1, s2, t1, t2, th, ro_dir_h}) {
    ctx = fx.MakeCtx({h});
    NtClose(fx.ks, ctx);
  }
  (void)fx.mem.Deallocate(code_va);
  std::filesystem::remove_all(ro_dir, ec);
}

TEST_CASE("xboxkrnl retail corpus import coverage audit (env-gated)",
          "[kernel][xboxkrnl][live-corpus]") {
  const char* games_dir_env = std::getenv("XELLO_LIVE_GAMES_DIR");
  const char* corpus_audit_env = std::getenv("XELLO_CORPUS_AUDIT");
  const bool corpus_audit_enabled =
      (corpus_audit_env != nullptr && corpus_audit_env[0] != '\0' && corpus_audit_env[0] != '0');
  if ((games_dir_env == nullptr || games_dir_env[0] == '\0') && !corpus_audit_enabled) {
    SKIP("Set XELLO_LIVE_GAMES_DIR or XELLO_CORPUS_AUDIT=1 to run read-only retail ordinal audit");
  }
  const std::filesystem::path games_dir(
      (games_dir_env != nullptr && games_dir_env[0] != '\0') ? games_dir_env : "./games");
  REQUIRE(std::filesystem::exists(games_dir));

  XboxkrnlFixture fx;
  (void)xello::kernel::xam::RegisterXamExports(fx.ks);
  std::vector<std::filesystem::path> isos;
  for (const auto& entry : std::filesystem::directory_iterator(games_dir)) {
    if (entry.is_regular_file() && entry.path().extension() == ".iso") {
      isos.push_back(entry.path());
    }
  }
  std::ranges::sort(isos);
  REQUIRE_FALSE(isos.empty());

  std::map<std::uint16_t, std::size_t> missing_counts;
  std::map<std::uint16_t, bool> missing_is_var;
  std::map<std::uint16_t, std::size_t> missing_xam_counts;
  std::size_t total_krnl_imports = 0U;
  std::size_t covered_krnl_imports = 0U;
  std::size_t total_xam_imports = 0U;
  std::size_t covered_xam_imports = 0U;

  for (const auto& iso_path : isos) {
    xello::vfs::VirtualFileSystem disc_vfs;
    const xello::vfs::AutoMountResult mount = disc_vfs.AutoMountPackage(
        iso_path, xello::vfs::kCdromDevicePath, /*host_dir_read_only=*/true);
    REQUIRE(mount.status == xello::vfs::VfsStatus::kSuccess);

    xello::memory::Memory disc_mem;
    REQUIRE(disc_mem.Initialize());
    XexModule mod;
    const XexLoadResult res = mod.LoadFromVfs(R"(game:\default.xex)", disc_vfs, &disc_mem);
    REQUIRE(res.ok());

    std::size_t title_total = 0U;
    std::size_t title_covered = 0U;
    std::size_t title_xam_total = 0U;
    std::size_t title_xam_covered = 0U;
    for (const XexImportEntry& imp : mod.imports()) {
      if (imp.library_name == "xam.xex") {
        ++title_xam_total;
        ++total_xam_imports;
        const ExportEntry* xam_exp = fx.ks.export_resolver().FindExport("xam.xex", imp.ordinal);
        if (xam_exp != nullptr && xam_exp->implemented) {
          ++title_xam_covered;
          ++covered_xam_imports;
        } else {
          ++missing_xam_counts[imp.ordinal];
        }
        continue;
      }
      if (imp.library_name != "xboxkrnl.exe") {
        continue;
      }
      ++title_total;
      ++total_krnl_imports;
      const ExportEntry* exp = fx.ks.export_resolver().FindExport("xboxkrnl.exe", imp.ordinal);
      const bool covered = (exp != nullptr && exp->implemented);
      if (covered) {
        ++title_covered;
        ++covered_krnl_imports;
        const bool exp_is_var = (exp->type == ExportType::kVariable);
        if (exp_is_var != imp.is_variable) {
          std::cout << "  TYPE MISMATCH xboxkrnl.exe!@0x" << std::hex << imp.ordinal << std::dec
                    << " (" << exp->name << "): xex_var=" << imp.is_variable
                    << " reg_var=" << exp_is_var << "\n";
        }
      } else {
        ++missing_counts[imp.ordinal];
        missing_is_var[imp.ordinal] = imp.is_variable;
      }
    }
    std::cout << "[xboxkrnl-audit] " << iso_path.filename().string() << ": " << title_covered << "/"
              << title_total << " xboxkrnl.exe, " << title_xam_covered << "/" << title_xam_total
              << " xam.xex imports covered\n";
  }

  std::cout << "[xboxkrnl-audit] TOTAL: " << covered_krnl_imports << "/" << total_krnl_imports
            << " ("
            << (total_krnl_imports > 0U ? (100.0 * static_cast<double>(covered_krnl_imports) /
                                           static_cast<double>(total_krnl_imports))
                                        : 0.0)
            << "%), unique missing=" << missing_counts.size() << "; xam.xex=" << covered_xam_imports
            << "/" << total_xam_imports << " (unique missing=" << missing_xam_counts.size()
            << ")\n";
  for (const auto& [ord, count] : missing_counts) {
    std::cout << "  MISSING xboxkrnl.exe!@0x" << std::hex << ord << std::dec << " (" << ord
              << ") var=" << missing_is_var[ord] << " titles=" << count << "\n";
  }
  CHECK(covered_krnl_imports > 0U);
  CHECK_FALSE(missing_counts.contains(0x021DU));
  CHECK_FALSE(missing_counts.contains(0x0222U));
  CHECK_FALSE(missing_xam_counts.contains(0x0136U));
  CHECK_FALSE(missing_xam_counts.contains(0x0218U));
  CHECK_FALSE(missing_xam_counts.contains(0x0271U));
  CHECK_FALSE(missing_xam_counts.contains(0x0279U));
  CHECK_FALSE(missing_xam_counts.contains(0x09C4U));
  xello::kernel::xam::ShutdownXam(fx.ks);
}

TEST_CASE("P0-9 KernelState mounts cache:/scratch: and preserves NtReadFile/NtWriteFile ordering",
          "[kernel][xboxkrnl][io]") {
  XboxkrnlFixture fx;

  // 1. Verify cache: (\Device\Harddisk0\Cache0) and scratch: (\Device\Harddisk0\SystemAuxPartition)
  // are automatically mounted writable and support NtCreateFile / NtWriteFile / NtFlushBuffersFile
  // / NtReadFile round-trips.
  const std::uint32_t h_ptr = fx.scratch + 0x000U;
  const std::uint32_t iosb_ptr = fx.scratch + 0x010U;
  const std::uint32_t write_buf = fx.scratch + 0x100U;
  const std::uint32_t read_buf = fx.scratch + 0x200U;
  const std::uint32_t offset_ptr = fx.scratch + 0x300U;
  const std::uint32_t ev_ptr = fx.scratch + 0x310U;

  for (const char* mount_path : {R"(cache:\shader_blob.bin)", R"(scratch:\temp_aux.dat)"}) {
    const std::uint32_t name_ansi =
        fx.WriteAnsiString(fx.scratch + 0x400U, fx.scratch + 0x420U, mount_path);
    const std::uint32_t obj_attr = fx.WriteObjectAttr(fx.scratch + 0x480U, name_ansi);

    auto ctx = fx.MakeCtx({h_ptr, x_generic_read | x_generic_write, obj_attr, iosb_ptr, 0U, 0x80U,
                           3U, x_file_overwrite_if, x_file_synchronous_io_nonalert});
    NtCreateFile(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    const auto fh = fx.mem.Read<std::uint32_t>(h_ptr);
    REQUIRE(fh != 0U);

    // Create a pre-signaled notification event to verify NtWriteFile / NtReadFile reset it on
    // entry, write IO_STATUS_BLOCK + buffer BEFORE signaling the event.
    ctx = fx.MakeCtx({ev_ptr, 0U, 0U, 1U});
    NtCreateEvent(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    const auto ev_h = fx.mem.Read<std::uint32_t>(ev_ptr);
    auto ev_obj = fx.ks.object_table().LookupObject<XEvent>(ev_h);
    REQUIRE(ev_obj);
    CHECK(ev_obj->IsSignaled());

    const std::string msg = "XELLO_P0_9_ORDERING_PAYLOAD";
    fx.mem.CopyToGuest(write_buf, msg.data(), msg.size());
    fx.mem.Write<std::uint64_t>(offset_ptr, 0ULL);
    fx.mem.Write<std::uint32_t>(iosb_ptr + 0U, 0xDEADBEEFU);
    fx.mem.Write<std::uint32_t>(iosb_ptr + 4U, 0xDEADBEEFU);

    ctx = fx.MakeCtx({fh, ev_h, 0U, 0U, iosb_ptr, write_buf, static_cast<std::uint32_t>(msg.size()),
                      offset_ptr});
    NtWriteFile(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    CHECK(ev_obj->IsSignaled());
    CHECK(fx.mem.Read<std::uint32_t>(iosb_ptr + 0U) == x_status_success);
    CHECK(fx.mem.Read<std::uint32_t>(iosb_ptr + 4U) == msg.size());

    ctx = fx.MakeCtx({fh, iosb_ptr});
    NtFlushBuffersFile(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

    // Read back with async event & check IO_STATUS_BLOCK + payload visibility.
    ev_obj->Reset();
    fx.mem.ZeroGuest(read_buf, 64U);
    fx.mem.Write<std::uint32_t>(iosb_ptr + 0U, 0xBAADF00DU);
    fx.mem.Write<std::uint32_t>(iosb_ptr + 4U, 0U);
    ctx = fx.MakeCtx(
        {fh, ev_h, 0U, 0U, iosb_ptr, read_buf, static_cast<std::uint32_t>(msg.size()), offset_ptr});
    NtReadFile(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    CHECK(ev_obj->IsSignaled());
    CHECK(fx.mem.Read<std::uint32_t>(iosb_ptr + 0U) == x_status_success);
    CHECK(fx.mem.Read<std::uint32_t>(iosb_ptr + 4U) == msg.size());
    std::string roundtrip(msg.size(), '\0');
    fx.mem.CopyFromGuest(roundtrip.data(), read_buf, msg.size());
    CHECK(roundtrip == msg);

    ctx = fx.MakeCtx({ev_h});
    NtClose(fx.ks, ctx);
    ctx = fx.MakeCtx({fh});
    NtClose(fx.ks, ctx);
  }
}

TEST_CASE("P0-11 RtlUnwind walks PPC stack frames, invokes .pdata handler, and restores GPRs",
          "[kernel][xboxkrnl][seh]") {
  XboxkrnlFixture fx(/*init_backend=*/false);

  // Build a minimal unencrypted raw PE32 XEX2 image at 0x82100000 with a real .pdata section:
  //   - Image base: 0x82100000, image size: 0x3000 (.text at RVA 0x1000, .pdata at RVA 0x2000)
  //   - Function 0 at 0x82101010..0x82101050 (prolog = 4 insns, has_exception_handler = true)
  //     with [0x82101008] = HLE unwind handler thunk, [0x8210100C] = 0x1337BEEFU handler data.
  constexpr std::uint32_t k_image_base = 0x82100000U;
  constexpr std::uint32_t k_image_size = 0x3000U;
  constexpr std::uint32_t k_fn_begin = k_image_base + 0x1010U;
  constexpr std::uint32_t k_fn_control_pc = k_fn_begin + 0x18U;
  constexpr std::uint32_t k_target_resume_ip = k_image_base + 0x1100U;
  constexpr std::uint32_t k_handler_data = 0x1337BEEFU;

  // Register a test HLE handler thunk so RtlUnwind dispatches directly into it and we can inspect
  // EXCEPTION_RECORD, EstablisherFrame, CONTEXT, and DISPATCHER_CONTEXT.
  std::atomic<std::uint32_t> unwind_handler_calls{0U};
  std::uint32_t seen_exc_flags = 0U;
  std::uint32_t seen_establisher_frame = 0U;
  std::uint32_t seen_handler_data = 0U;
  std::uint32_t seen_image_base = 0U;
  std::uint32_t seen_control_pc = 0U;

  struct UnwindTestCapture {
    std::atomic<std::uint32_t>* calls = nullptr;
    std::uint32_t* exc_flags = nullptr;
    std::uint32_t* establisher = nullptr;
    std::uint32_t* handler_data = nullptr;
    std::uint32_t* image_base = nullptr;
    std::uint32_t* control_pc = nullptr;
  };
  static UnwindTestCapture* g_capture = nullptr;
  UnwindTestCapture cap{
      .calls = &unwind_handler_calls,
      .exc_flags = &seen_exc_flags,
      .establisher = &seen_establisher_frame,
      .handler_data = &seen_handler_data,
      .image_base = &seen_image_base,
      .control_pc = &seen_control_pc,
  };
  g_capture = &cap;

  const std::uint32_t handler_thunk = fx.ks.hle_dispatcher().RegisterHandler(
      "test_seh.xex", 1U, "TestSehUnwindHandler",
      [](KernelState& ks, xello::cpu::ppc::PPCContext& hctx) {
        if (g_capture != nullptr && ks.memory() != nullptr) {
          g_capture->calls->fetch_add(1U, std::memory_order_relaxed);
          const std::uint32_t exc_ptr = ArgGuestAddr(hctx, 0U);
          *g_capture->establisher = ArgGuestAddr(hctx, 1U);
          const std::uint32_t disp_ptr = ArgGuestAddr(hctx, 3U);
          if (exc_ptr != 0U) {
            *g_capture->exc_flags = ks.memory()->Read<std::uint32_t>(exc_ptr + 0x04U);
          }
          if (disp_ptr != 0U) {
            *g_capture->control_pc = ks.memory()->Read<std::uint32_t>(disp_ptr + 0x00U);
            *g_capture->handler_data = ks.memory()->Read<std::uint32_t>(disp_ptr + 0x10U);
            *g_capture->image_base = ks.memory()->Read<std::uint32_t>(disp_ptr + 0x14U);
          }
        }
        ReturnU32(hctx, 1U);  // ExceptionContinueSearch
      });
  REQUIRE(handler_thunk != 0U);

  auto write_be32 = [](std::vector<std::byte>& buf, std::size_t off, std::uint32_t v) {
    buf[off + 0U] = static_cast<std::byte>((v >> 24U) & 0xFFU);
    buf[off + 1U] = static_cast<std::byte>((v >> 16U) & 0xFFU);
    buf[off + 2U] = static_cast<std::byte>((v >> 8U) & 0xFFU);
    buf[off + 3U] = static_cast<std::byte>(v & 0xFFU);
  };
  auto write_le16 = [](std::vector<std::byte>& buf, std::size_t off, std::uint16_t v) {
    const auto u = static_cast<std::uint32_t>(v);
    buf[off + 0U] = static_cast<std::byte>(u & 0xFFU);
    buf[off + 1U] = static_cast<std::byte>((u >> 8U) & 0xFFU);
  };
  auto write_le32 = [](std::vector<std::byte>& buf, std::size_t off, std::uint32_t v) {
    buf[off + 0U] = static_cast<std::byte>(v & 0xFFU);
    buf[off + 1U] = static_cast<std::byte>((static_cast<std::uint32_t>(v) >> 8U) & 0xFFU);
    buf[off + 2U] = static_cast<std::byte>((v >> 16U) & 0xFFU);
    buf[off + 3U] = static_cast<std::byte>((v >> 24U) & 0xFFU);
  };

  // Build minimal PE32 image (size = k_image_size).
  std::vector<std::byte> pe(k_image_size, std::byte{0});
  pe[0] = std::byte{'M'};
  pe[1] = std::byte{'Z'};
  write_le32(pe, 0x3CU, 0x80U);  // e_lfanew
  pe[0x80U] = std::byte{'P'};
  pe[0x81U] = std::byte{'E'};
  write_le16(pe, 0x84U, 0x01F2U);  // IMAGE_FILE_MACHINE_POWERPCBE
  write_le16(pe, 0x86U, 2U);       // NumberOfSections = 2 (.text, .pdata)
  write_le16(pe, 0x94U, 0xE0U);    // SizeOfOptionalHeader
  // Optional header at 0x98:
  write_le16(pe, 0x98U, 0x010BU);               // PE32 magic
  write_le32(pe, 0x98U + 0x10U, 0x1010U);       // AddressOfEntryPoint
  write_le32(pe, 0x98U + 0x1CU, k_image_base);  // ImageBase
  write_le32(pe, 0x98U + 0x38U, k_image_size);  // SizeOfImage
  write_le32(pe, 0x98U + 0x5CU, 16U);           // NumberOfRvaAndSizes
  // Exception directory (index 3 -> +0x60 + 3*8 = +0x78):
  write_le32(pe, 0x98U + 0x78U, 0x2000U);  // .pdata RVA
  write_le32(pe, 0x98U + 0x7CU, 8U);       // 1 entry = 8 bytes
  // Section 0 (.text) at 0x98 + 0xE0 = 0x178:
  std::memcpy(pe.data() + 0x178U, ".text\0\0\0", 8U);
  write_le32(pe, 0x178U + 0x08U, 0x1000U);  // VirtualSize
  write_le32(pe, 0x178U + 0x0CU, 0x1000U);  // VirtualAddress
  write_le32(pe, 0x178U + 0x10U, 0x1000U);  // SizeOfRawData
  write_le32(pe, 0x178U + 0x14U, 0x1000U);  // PointerToRawData
  write_le32(pe, 0x178U + 0x24U, 0x60000020U);
  // Section 1 (.pdata) at 0x1A0:
  std::memcpy(pe.data() + 0x1A0U, ".pdata\0\0", 8U);
  write_le32(pe, 0x1A0U + 0x08U, 0x1000U);
  write_le32(pe, 0x1A0U + 0x0CU, 0x2000U);
  write_le32(pe, 0x1A0U + 0x10U, 0x1000U);
  write_le32(pe, 0x1A0U + 0x14U, 0x2000U);
  write_le32(pe, 0x1A0U + 0x24U, 0x40000040U);

  // Place SEH handler address & data at [k_fn_begin - 8] and [k_fn_begin - 4], and PPC64 prolog at
  // k_fn_begin saving r30 at caller_sp - 16 (`std r30, -16(r1)`) and r31 at caller_sp - 8
  // (`std r31, -8(r1)`) plus `stdu r1, -0x40(r1)` + `nop`.
  write_be32(pe, 0x1008U, handler_thunk);
  write_be32(pe, 0x100CU, k_handler_data);
  // std r30, -16(r1): op=62, rs=30, ra=1, ds=-16 (0xFFF0), xo=0
  write_be32(pe, 0x1010U, (62U << 26U) | (30U << 21U) | (1U << 16U) | 0xFFF0U);
  // std r31, -8(r1): op=62, rs=31, ra=1, ds=-8 (0xFFF8), xo=0
  write_be32(pe, 0x1014U, (62U << 26U) | (31U << 21U) | (1U << 16U) | 0xFFF8U);
  // stdu r1, -0x40(r1): op=62, rs=1, ra=1, ds=-0x40 (0xFFC0), xo=1
  write_be32(pe, 0x1018U, (62U << 26U) | (1U << 21U) | (1U << 16U) | 0xFFC1U);
  write_be32(pe, 0x101CU, 0x60000000U);  // nop

  // .pdata entry at RVA 0x2000 (big-endian begin_address + packed unwind word):
  write_be32(pe, 0x2000U, k_fn_begin);
  // prolog_len=4, func_len=16, is_32bit=1, has_exception_handler=1
  const std::uint32_t pdata_word = 4U | (16U << 8U) | (1U << 30U) | (1U << 31U);
  write_be32(pe, 0x2004U, pdata_word);

  // Wrap PE inside a minimal unencrypted, uncompressed XEX2 container.
  constexpr std::uint32_t k_data_offset = 0x400U;
  constexpr std::uint32_t k_sec_offset = 0x100U;
  std::vector<std::byte> xex(k_data_offset + pe.size(), std::byte{0});
  xex[0] = std::byte{'X'};
  xex[1] = std::byte{'E'};
  xex[2] = std::byte{'X'};
  xex[3] = std::byte{'2'};
  write_be32(xex, 0x04U, 0x00000001U);    // title module
  write_be32(xex, 0x08U, k_data_offset);  // pe_data_offset
  write_be32(xex, 0x10U, k_sec_offset);   // security_info_offset
  write_be32(xex, 0x14U, 3U);  // 3 optional headers: ImageBase, EntryPoint, BaseFileFormat
  // Opt 0: kImageBaseAddress (0x00010201) -> inline value k_image_base
  write_be32(xex, 0x18U, static_cast<std::uint32_t>(Xex2OptHeaderKey::kImageBaseAddress));
  write_be32(xex, 0x1CU, k_image_base);
  // Opt 1: kEntryPoint (0x00010100) -> inline value k_fn_begin
  write_be32(xex, 0x20U, static_cast<std::uint32_t>(Xex2OptHeaderKey::kEntryPoint));
  write_be32(xex, 0x24U, k_fn_begin);
  // Opt 2: kBaseFileFormat (0x000003FF) -> offset 0x40
  write_be32(xex, 0x28U, static_cast<std::uint32_t>(Xex2OptHeaderKey::kBaseFileFormat));
  write_be32(xex, 0x2CU, 0x40U);
  // BaseFileFormat descriptor at 0x40: size=8, enc=0 (none), comp=0 (none)
  write_be32(xex, 0x40U, 8U);
  write_be32(xex, 0x44U, 0U);
  // Security info at 0x100: header_size=0x184, image_size=k_image_size
  write_be32(xex, k_sec_offset + 0x00U, 0x184U);
  write_be32(xex, k_sec_offset + 0x04U, k_image_size);
  std::memcpy(xex.data() + k_data_offset, pe.data(), pe.size());

  XexLoadResult load_res{};
  XexModule* mod =
      fx.ks.module_manager().LoadModuleFromBuffer("seh_test.xex", xex, XexKeyRing{}, &load_res);
  REQUIRE(mod != nullptr);
  REQUIRE(load_res.ok());
  REQUIRE(mod->pdata_functions().size() == 1U);
  REQUIRE(mod->pdata_functions()[0].has_exception_handler);

  // Construct 2-frame PPC64 guest stack inside scratch RAM:
  //   frame0_sp -> backchain = frame1_sp; saved r30/r31 at frame1_sp - 16 / -8
  //   frame1_sp -> backchain = frame2_sp; saved LR at frame1_sp - 8 / +8
  const std::uint32_t frame0_sp = fx.scratch + 0x500U;
  const std::uint32_t frame1_sp = frame0_sp + 0x40U;
  const std::uint32_t frame2_sp = frame1_sp + 0x40U;
  const std::uint32_t exc_rec_va = fx.scratch + 0x700U;

  fx.mem.Write<std::uint32_t>(frame0_sp, frame1_sp);
  fx.mem.Write<std::uint32_t>(frame1_sp, frame2_sp);
  fx.mem.Write<std::uint32_t>(frame2_sp, 0U);
  fx.mem.Write<std::uint64_t>(frame1_sp - 16U, 0xCAFEBABE11223344ULL);  // saved r30
  fx.mem.Write<std::uint64_t>(frame1_sp - 8U, 0xDEADBEEF55667788ULL);   // saved r31
  fx.mem.Write<std::uint32_t>(frame1_sp + 8U, k_target_resume_ip);
  fx.mem.ZeroGuest(exc_rec_va, 0x50U);
  fx.mem.Write<std::uint32_t>(exc_rec_va + 0x00U, 0xE06D7363U);  // MSVC C++ EH code

  auto ctx = fx.MakeCtx({frame1_sp, k_target_resume_ip, exc_rec_va, 0x42424242U});
  ctx.r[1] = frame0_sp;
  ctx.lr = k_fn_control_pc;
  ctx.r[30] = 0x1111111111111111ULL;
  ctx.r[31] = 0x2222222222222222ULL;

  RtlUnwind(fx.ks, ctx);

  g_capture = nullptr;
  CHECK(unwind_handler_calls.load() == 1U);
  CHECK((seen_exc_flags & 0x00000002U) != 0U);  // EXCEPTION_UNWINDING
  CHECK((seen_exc_flags & 0x00000020U) != 0U);  // EXCEPTION_TARGET_UNWIND
  CHECK(seen_establisher_frame == frame0_sp);
  CHECK(seen_control_pc == k_fn_control_pc);
  CHECK(seen_handler_data == k_handler_data);
  CHECK(seen_image_base == k_image_base);
  CHECK(ctx.r[1] == frame1_sp);
  CHECK(ctx.lr == k_target_resume_ip);
  CHECK(ctx.r[3] == 0x42424242ULL);
  CHECK(ctx.r[30] == 0xCAFEBABE11223344ULL);
  CHECK(ctx.r[31] == 0xDEADBEEF55667788ULL);
}

TEST_CASE("xboxkrnl retail bring-up: fallback GPU/XMA MMIO, physical bounds, XConfig & VdSet3d",
          "[kernel][xboxkrnl][bringup]") {
  XboxkrnlFixture fx;

  // 1. VdInitializeEngines returns 1 (TRUE) and registers fallback Xenos MMIO when no GPU backend
  // owns [0x7FC80000, 0x7FCA0000), forwarding CP_RB_WPTR (0x7FC80714) to NullGraphicsSystem.
  const std::uint32_t rptr_wb = fx.scratch + 0x040U;
  auto ctx = fx.MakeCtx({0xA0200000U, 14U});
  VdInitializeRingBuffer(fx.ks, ctx);
  ctx = fx.MakeCtx({rptr_wb, 4U});
  VdEnableRingBufferRPtrWriteBack(fx.ks, ctx);
  ctx = fx.MakeCtx({fx.scratch + 0x080U, 0U, 0U, 0U, 0U});
  VdInitializeEngines(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 1U);
  REQUIRE(fx.mem.mmio_registry().IsMmioAddress(xello::memory::xenos_gpu_mmio_base));

  // Arbitrary Xenos GPU register write/read + CP_RB_WPTR -> NullGraphicsSystem rptr advance.
  fx.mem.Write<std::uint32_t>(xello::memory::xenos_gpu_mmio_base + 0x112CU, 0x12345678U);
  CHECK(fx.mem.Read<std::uint32_t>(xello::memory::xenos_gpu_mmio_base + 0x112CU) == 0x12345678U);
  fx.mem.Write<std::uint32_t>(xello::memory::xenos_gpu_mmio_base + 0x0714U, 0x40U);
  CHECK(fx.gpu.GetReadPointer() == 0x40U);
  CHECK(fx.mem.Read<std::uint32_t>(xello::memory::xenos_gpu_mmio_base + 0x0710U) == 0x40U);

  // VdSet3dVideoFormat (ordinal 0x0369) succeeds cleanly.
  ctx = fx.MakeCtx({0U});
  VdSet3dVideoFormat(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  ctx = fx.MakeCtx({});
  VdShutdownEngines(fx.ks, ctx);
  CHECK(!fx.mem.mmio_registry().IsMmioAddress(xello::memory::xenos_gpu_mmio_base));

  // 2. XMACreateContext registers fallback XMA MMIO [0x7FEA0000, 0x7FEB0000) when no XmaDecoder
  // owns it (NullAudioSystem).
  const std::uint32_t xma_ctx_out = fx.scratch + 0x0C0U;
  ctx = fx.MakeCtx({xma_ctx_out});
  XMACreateContext(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.mmio_registry().IsMmioAddress(xello::memory::xma_mmio_base));
  fx.mem.Write<std::uint32_t>(xello::memory::xma_mmio_base + 0x1804U, 0xA5A55A5AU);
  CHECK(fx.mem.Read<std::uint32_t>(xello::memory::xma_mmio_base + 0x1804U) == 0xA5A55A5AU);

  // 3. MmAllocatePhysicalMemoryEx enforces explicit [min_addr, max_addr] bounds.
  ctx = fx.MakeCtx({0U, 0x10000U, 0x00000004U, 0x00000000U, 0x0FFFFFFFU, 0x10000U});
  MmAllocatePhysicalMemoryEx(fx.ks, ctx);
  const auto phys_va = static_cast<std::uint32_t>(ctx.r[3]);
  REQUIRE(phys_va != 0U);
  ctx = fx.MakeCtx({phys_va});
  MmGetPhysicalAddress(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) <= 0x0FFFFFFFU);
  ctx = fx.MakeCtx({0U, phys_va});
  MmFreePhysicalMemory(fx.ks, ctx);

  // Unsatisfiable range [min > max] and oversized > 508 MiB retail ceiling probes return 0.
  ctx = fx.MakeCtx({0U, 0x10000U, 0x00000004U, 0x10000000U, 0x00010000U, 0x10000U});
  MmAllocatePhysicalMemoryEx(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);

  ctx = fx.MakeCtx({0U, 0x1FC00000U, 0x20000004U, 0x00000000U, 0x1FBFFFFFU, 0x0U});
  MmAllocatePhysicalMemoryEx(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);

  // Top-down bounded physical allocation succeeds cleanly inside [0x01000000, 0x0FFFFFFF].
  ctx = fx.MakeCtx({0U, 0x20000U, 0x00100004U, 0x01000000U, 0x0FFFFFFFU, 0x10000U});
  MmAllocatePhysicalMemoryEx(fx.ks, ctx);
  const auto td_va = static_cast<std::uint32_t>(ctx.r[3]);
  REQUIRE(td_va != 0U);
  ctx = fx.MakeCtx({td_va});
  MmGetPhysicalAddress(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) >= 0x01000000U);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) <= 0x0FFFFFFFU);
  ctx = fx.MakeCtx({0U, td_va});
  MmFreePhysicalMemory(fx.ks, ctx);

  // 4. Unmapped guest dispatcher pointers (e.g. 0x38000000) fail cleanly without host SIGBUS.
  ctx = fx.MakeCtx({0x38000000U, 1U, 0U});
  KeSetEvent(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);

  // 5. XThread allocates 1024-slot TLS isolated outside TLSF kernel heap (< 0x40000000).
  auto tls_thread = MakeObject<XHostThread>(&fx.ks, "tls-iso-test", [](XHostThread& self) {
    CHECK(self.tls_guest_addr() < 0x40000000U);
    CHECK(self.SetTlsValue(512U, 0x1234ABCDU));
    CHECK(self.GetTlsValue(512U) == 0x1234ABCDU);
    return 0U;
  });
  REQUIRE(tls_thread->Create(/*register_in_kernel=*/false));
  tls_thread->Join();
  tls_thread->CleanupGuestResources();

  // 6. Authentic XConfig categories & retail byte widths:
  //    (0x0002, 0x0002) = 4-byte AV region;
  //    (0x0003, 0x0002) = 4-byte TIME_ZONE_STD_NAME;
  //    (0x0003, 0x0009) = 4-byte LANGUAGE (English = 1);
  //    (0x0003, 0x000A) = 4-byte VIDEO_FLAGS (0x00040000);
  //    (0x0003, 0x000B) = 4-byte AUDIO_FLAGS (0x00010001);
  //    (0x0003, 0x000E) = 1-byte COUNTRY (US = 103).
  const std::uint32_t cfg_buf = fx.scratch + 0x100U;
  const std::uint32_t cfg_req = fx.scratch + 0x110U;
  ctx = fx.MakeCtx({0x0002U, 0x0002U, cfg_buf, 4U, cfg_req});
  ExGetXConfigSetting(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(cfg_buf) == 0x00001000U);

  ctx = fx.MakeCtx({0x0003U, 0x0002U, cfg_buf, 4U, cfg_req});
  ExGetXConfigSetting(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint16_t>(cfg_req) == 4U);

  ctx = fx.MakeCtx({0x0003U, 0x0009U, cfg_buf, 4U, cfg_req});
  ExGetXConfigSetting(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(cfg_buf) == 1U);

  ctx = fx.MakeCtx({0x0003U, 0x000AU, cfg_buf, 4U, cfg_req});
  ExGetXConfigSetting(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(cfg_buf) == 0x00040000U);

  ctx = fx.MakeCtx({0x0003U, 0x000BU, cfg_buf, 4U, cfg_req});
  ExGetXConfigSetting(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(cfg_buf) == 0x00010001U);

  fx.mem.Write<std::uint8_t>(cfg_buf, 0U);
  ctx = fx.MakeCtx({0x0003U, 0x000EU, cfg_buf, 1U, cfg_req});
  ExGetXConfigSetting(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint16_t>(cfg_req) == 1U);
  CHECK(fx.mem.Read<std::uint8_t>(cfg_buf) == 103U);
}

TEST_CASE("Authentic ring-buffer VdSwap PM4_XE_SWAP injection, SQ_TEX parse & CP stream order",
          "[kernel][xboxkrnl][video][vdswap]") {
  using namespace xello::gpu;

  // Custom CP-backed graphics system mock simulating Metal4's async ring-buffer execution:
  // BackendName() != "null" so VdSwap injects PM4_XE_SWAP without calling synchronous SwapSurface,
  // and CommandProcessor executes Draw -> Resolve -> PM4_XE_SWAP -> PM4_INTERRUPT strictly in
  // order.
  class RecordingRingGraphicsSystem final : public IGraphicsSystem, public ICommandBackend {
   public:
    explicit RecordingRingGraphicsSystem(xello::memory::Memory* mem) : cp_(mem, this) {}

    bool InitializeRingBuffer(std::uint32_t rb_base, std::uint32_t rb_log2_size) override {
      return cp_.InitializeRingBuffer(rb_base, rb_log2_size);
    }
    void EnableReadPointerWriteBack(std::uint32_t ptr, std::uint32_t block_size_log2) override {
      cp_.EnableReadPointerWriteBack(ptr, block_size_log2);
    }
    void UpdateWritePointer(std::uint32_t wptr) override { cp_.UpdateWritePointer(wptr); }
    [[nodiscard]] std::uint32_t GetReadPointer() const noexcept override {
      return cp_.read_pointer();
    }
    SwapEventInfo Swap(std::uint32_t ptr, std::uint32_t w, std::uint32_t h) override {
      ++direct_swap_calls;
      SwapEventInfo ev{.frontbuffer_ptr = ptr,
                       .frontbuffer_width = w,
                       .frontbuffer_height = h,
                       .swap_count = direct_swap_calls};
      return ev;
    }
    SwapEventInfo SwapSurface(const SwapSurfaceInfo& info) override {
      last_direct_surface = info;
      return Swap(info.frontbuffer_ptr, info.width, info.height);
    }
    void SetInterruptCallback(VBlankCallback cb) override { interrupt_cb_ = std::move(cb); }
    [[nodiscard]] std::string_view BackendName() const noexcept override { return "metal4"; }

    void FireInterrupt(std::uint32_t source, std::uint32_t cpu = 0U) {
      if (interrupt_cb_) {
        interrupt_cb_(source, cpu);
      }
    }

    // ICommandBackend overrides.
    void OnShaderLoad(ShaderType, std::uint32_t, std::span<const std::uint32_t>) override {}
    void OnDraw(const DrawCallInfo&) override { events.emplace_back("draw"); }
    void OnResolve(const ResolveInfo&) override { events.emplace_back("resolve"); }
    void OnMemoryWrite(std::uint32_t, std::uint64_t, bool, Endian) override {}
    void OnEventWrite(std::uint32_t) override {}
    void OnSwap(std::uint32_t ptr, std::uint32_t w, std::uint32_t h) override {
      events.emplace_back("swap_legacy");
      last_cp_surface.frontbuffer_ptr = ptr;
      last_cp_surface.width = w;
      last_cp_surface.height = h;
    }
    void OnSwapSurface(const SwapSurfaceInfo& info) override {
      events.emplace_back("swap");
      last_cp_surface = info;
    }
    void OnInterrupt(std::uint32_t cpu_mask) override {
      events.emplace_back("interrupt");
      FireInterrupt(swap_interrupt_source, cpu_mask);
    }

    CommandProcessor cp_;
    VBlankCallback interrupt_cb_;
    std::vector<std::string> events;
    SwapSurfaceInfo last_cp_surface{};
    SwapSurfaceInfo last_direct_surface{};
    std::uint64_t direct_swap_calls = 0U;
  };

  XboxkrnlFixture fx(/*init_backend=*/true);
  RecordingRingGraphicsSystem ring_gpu(&fx.mem);
  fx.ks.SetGraphicsSystem(&ring_gpu);

  // 1. Initialize a 32 KiB physical ring buffer at 0xA0200000 (log2_size = 12 -> 8192 dwords).
  constexpr std::uint32_t rb_base = 0xA0200000U;
  constexpr std::uint32_t rb_log2 = 12U;
  fx.mem.ZeroGuest(rb_base, 0x8000U);
  auto ctx = fx.MakeCtx({rb_base, rb_log2});
  VdInitializeRingBuffer(fx.ks, ctx);

  // 2. Populate an authentic 1280x720 tiled 8_8_8_8 SQ_TEX frontbuffer fetch constant at scratch.
  const std::uint32_t fetch_va = fx.scratch + 0x400U;
  const std::array<std::uint32_t, 6U> retail_fetch = {
      0x8A000002U, 0xE0240006U, 0x0059E4FFU, 0x00001414U, 0x00000000U, 0x00000200U,
  };
  for (std::uint32_t i = 0U; i < retail_fetch.size(); ++i) {
    fx.mem.Write<std::uint32_t>(fetch_va + (i * 4U), retail_fetch[i]);
  }

  // 3. Emit Draw -> Resolve -> VdSwap(256-byte slot) -> PM4_INTERRUPT (0x54) into the ring buffer.
  std::uint32_t wptr = 0U;
  const auto emit = [&](std::uint32_t word) {
    fx.mem.Write<std::uint32_t>(rb_base + (wptr * 4U), word);
    ++wptr;
  };

  // Draw: RB_MODECONTROL = kColorDepth (4) + compact 1-dword PM4_DRAW_INDX_2 (3 indices, tri list).
  emit(Pm4MakeType0Header(static_cast<std::uint32_t>(Register::kRbModeControl), 1U));
  emit(static_cast<std::uint32_t>(EdramMode::kColorDepth));
  emit(Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 1U));
  emit((3U << 16U) | static_cast<std::uint32_t>(PrimitiveType::kTriangleList));

  // Resolve: RB_MODECONTROL = kCopy (6) + compact 1-dword PM4_DRAW_INDX_2.
  emit(Pm4MakeType0Header(static_cast<std::uint32_t>(Register::kRbModeControl), 1U));
  emit(static_cast<std::uint32_t>(EdramMode::kCopy));
  emit(Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 1U));
  emit((3U << 16U) | static_cast<std::uint32_t>(PrimitiveType::kRectangleList));

  // Reserve a 64-dword (256-byte) retail VdSwap slot in the ring buffer and invoke VdSwap!
  const std::uint32_t swap_slot_va = rb_base + (wptr * 4U);
  fx.mem.ZeroGuest(swap_slot_va, 64U * 4U);
  ctx = fx.MakeCtx({swap_slot_va, fetch_va, 0U, 0U, 0U, 0U, 0U, 0U});
  VdSwap(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  // Must NOT call synchronous SwapSurface on a CP-backed backend!
  CHECK(ring_gpu.direct_swap_calls == 0U);

  // Verify the exact 16-dword PM4_XE_SWAP packet + 48 trailing PM4_NOP filler dwords in guest RAM.
  const auto expected_pkt = Pm4MakeXeSwapPacket(0xE0240000U, 1280U, 720U, retail_fetch);
  for (std::uint32_t i = 0U; i < pm4_xe_swap_packet_dwords; ++i) {
    CHECK(fx.mem.Read<std::uint32_t>(swap_slot_va + (i * 4U)) == expected_pkt[i]);
  }
  for (std::uint32_t i = pm4_xe_swap_packet_dwords; i < 64U; ++i) {
    CHECK(fx.mem.Read<std::uint32_t>(swap_slot_va + (i * 4U)) == pm4_type2_nop_word);
  }
  wptr += 64U;

  // Append authentic Xenos PM4_INTERRUPT (0x54) after the swap slot.
  emit(Pm4MakeType3Header(Pm4Opcode::kInterrupt, 1U));
  emit(0x00000001U);

  // Register a live PPC64 VBlank/Swap interrupt callback recording both source=0 and source=1!
  const std::uint32_t cb_va =
      fx.mem.AllocateVirtual(0x4000U, 0x4000U, xello::memory::PageAccess::kExecuteReadWrite);
  REQUIRE(cb_va != 0U);
  const std::uint32_t log_va = fx.scratch + 0x500U;
  fx.mem.ZeroGuest(log_va, 16U);
  // PPC64 callback(r3=source, r4=user_data):
  //   base = log_va; *(uint32_t*)(base + (r3 * 4)) = r4; blr
  const std::array<std::uint32_t, 6> int_cb_prog = {
      PpcAddis(6U, 0U, static_cast<std::int16_t>((log_va >> 16U) & 0xFFFFU)),
      PpcOri(6U, 6U, static_cast<std::uint16_t>(log_va & 0xFFFFU)),
      0x5467103AU,  // rlwinm r7, r3, 2, 0, 29  (source * 4)
      0x7C86392EU,  // stwx r4, r6, r7
      ppc_blr,
      0U,
  };
  WriteGuestWords(fx.mem, cb_va, std::span<const std::uint32_t>(int_cb_prog.data(), 5U));

  ctx = fx.MakeCtx({cb_va, 0x494E5431U});
  VdSetGraphicsInterruptCallback(fx.ks, ctx);

  // 4. Advance CP wptr and process the ring buffer: must execute Draw -> Resolve -> Swap ->
  // Interrupt!
  ring_gpu.UpdateWritePointer(wptr);
  (void)ring_gpu.cp_.ProcessRingBufferOnce();
  REQUIRE(ring_gpu.events == std::vector<std::string>{"draw", "resolve", "swap", "interrupt"});
  CHECK(ring_gpu.last_cp_surface.frontbuffer_ptr == 0xE0240000U);
  CHECK(ring_gpu.last_cp_surface.width == 1280U);
  CHECK(ring_gpu.last_cp_surface.height == 720U);
  CHECK(ring_gpu.last_cp_surface.has_fetch);
  CHECK(ring_gpu.last_cp_surface.fetch_words == retail_fetch);

  // Also fire a VBlank interrupt (source=0) and verify BOTH source=0 and source=1 ran via DPC!
  ring_gpu.FireInterrupt(vblank_interrupt_source, 0U);
  for (int i = 0; i < 100 && (fx.mem.Read<std::uint32_t>(log_va + 0U) == 0U ||
                              fx.mem.Read<std::uint32_t>(log_va + 4U) == 0U);
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  CHECK(fx.mem.Read<std::uint32_t>(log_va + 0U) == 0x494E5431U);  // source=0 (VBlank)
  CHECK(fx.mem.Read<std::uint32_t>(log_va + 4U) == 0x494E5431U);  // source=1 (Swap/CP)

  // 5. Reused 64-dword (256 B) retail slot with stale non-zero prior-frame scribble in +0x40..+0xFC
  // must be unconditionally NOP-filled, while leaving the next packet at +0x100 intact!
  const std::uint32_t reused_slot_va = rb_base + 0x2000U;
  for (std::uint32_t i = 0U; i < 64U; ++i) {
    fx.mem.Write<std::uint32_t>(reused_slot_va + (i * 4U), 0xC0037B00U + i);
  }
  fx.mem.Write<std::uint32_t>(reused_slot_va + 256U, 0xC0001000U);
  const std::uint32_t w_va = fx.scratch + 0x540U;
  const std::uint32_t h_va = fx.scratch + 0x544U;
  const std::uint32_t fb_va = fx.scratch + 0x548U;
  fx.mem.Write<std::uint32_t>(w_va, 1920U);
  fx.mem.Write<std::uint32_t>(h_va, 1080U);
  fx.mem.Write<std::uint32_t>(fb_va, 0xA0500000U);
  ctx = fx.MakeCtx({reused_slot_va, 0U, 0U, 0U, 0U, fb_va, w_va, h_va});
  VdSwap(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(reused_slot_va + 8U) == 0xA0500000U);
  CHECK(fx.mem.Read<std::uint32_t>(reused_slot_va + 12U) == 1920U);
  CHECK(fx.mem.Read<std::uint32_t>(reused_slot_va + 16U) == 1080U);
  for (std::uint32_t i = 16U; i < 64U; ++i) {
    CHECK(fx.mem.Read<std::uint32_t>(reused_slot_va + (i * 4U)) == xello::gpu::pm4_type2_nop_word);
  }
  CHECK(fx.mem.Read<std::uint32_t>(reused_slot_va + 256U) == 0xC0001000U);

  // 6. Fallback when buffer_ptr == 0 calls gs->SwapSurface directly.
  ctx = fx.MakeCtx({0U, fetch_va, 0U, 0U, 0U, fb_va, 0U, 0U});
  VdSwap(fx.ks, ctx);
  CHECK(ring_gpu.direct_swap_calls == 1U);
  CHECK(ring_gpu.last_direct_surface.frontbuffer_ptr == 0xE0240000U);
  CHECK(ring_gpu.last_direct_surface.has_fetch);

  // Restore NullGraphicsSystem before fixture teardown.
  VdShutdownEngines(fx.ks, ctx);
  fx.ks.SetGraphicsSystem(&fx.gpu);
  (void)fx.mem.Deallocate(cb_va);
}

TEST_CASE("KernelState::EnsureFunctionCompiled trims dead 0x00000000 alignment padding",
          "[kernel][jit][padding]") {
  XboxkrnlFixture fx(/*init_backend=*/true);

  const std::uint32_t code_va =
      fx.mem.AllocateVirtual(0x4000U, 0x4000U, xello::memory::PageAccess::kExecuteReadWrite);
  REQUIRE(code_va != 0U);

  // Function 1: `li r3, 0x42; blr` followed by 3 words of 0x00000000 alignment padding (like
  // Xbox 360 MSVC 16-byte-aligned .pdata ranges after noreturn/tail sites).
  const std::array<std::uint32_t, 5> padded_fn = {
      0x38600042U,  // li r3, 0x42
      ppc_blr,     0x00000000U, 0x00000000U, 0x00000000U,
  };
  WriteGuestWords(fx.mem, code_va, padded_fn);

  // Function 2: `bl +8; 0x00000000` (simulates a noreturn call followed by interior zero padding).
  const std::uint32_t noreturn_va = code_va + 0x100U;
  const std::array<std::uint32_t, 5> noreturn_fn = {
      0x38600077U,  // li r3, 0x77
      0x4BFFFF01U,  // bl code_va (-0x100 from noreturn_va+4 => 0x4BFFFEFD; test simple call)
      0x00000000U,  // interior dead padding word after noreturn call
      0x00000000U, 0x00000000U,
  };
  // Compute exact relative bl from noreturn_va + 4 to code_va.
  std::array<std::uint32_t, 5> nr_words = noreturn_fn;
  const std::int32_t rel =
      static_cast<std::int32_t>(code_va) - static_cast<std::int32_t>(noreturn_va + 4U);
  nr_words[1] = 0x48000001U | (static_cast<std::uint32_t>(rel) & 0x03FFFFFCU);
  WriteGuestWords(fx.mem, noreturn_va, nr_words);

  CHECK(fx.ks.a64_backend()->LookupOrCompile(code_va) != nullptr);
  CHECK(fx.ks.a64_backend()->LookupOrCompile(noreturn_va) != nullptr);

  // A function starting directly at 0x00000000 must still fail cleanly (returns nullptr).
  const std::uint32_t zero_entry_va = code_va + 0x200U;
  fx.mem.ZeroGuest(zero_entry_va, 16U);
  CHECK(fx.ks.a64_backend()->LookupOrCompile(zero_entry_va) == nullptr);

  (void)fx.mem.Deallocate(code_va);
}

TEST_CASE("PM4_INTERRUPT cpu_mask dispatches DPC per bit with authentic KPCR->current_cpu",
          "[kernel][xboxkrnl][video][interrupt]") {
  XboxkrnlFixture fx(/*init_backend=*/true);

  class InterruptTestGpu final : public xello::gpu::IGraphicsSystem {
   public:
    [[nodiscard]] std::string_view BackendName() const noexcept override { return "int-test"; }
    void SetInterruptCallback(xello::gpu::VBlankCallback cb) override {
      std::scoped_lock lock(cb_mutex_);
      cb_ = std::move(cb);
    }
    void Fire(std::uint32_t source, std::uint32_t cpu_or_mask) {
      xello::gpu::VBlankCallback cb;
      {
        std::scoped_lock lock(cb_mutex_);
        cb = cb_;
      }
      if (cb) {
        cb(source, cpu_or_mask);
      }
    }

   private:
    std::mutex cb_mutex_;
    xello::gpu::VBlankCallback cb_;
  };

  InterruptTestGpu int_gpu;
  REQUIRE(int_gpu.Initialize(&fx.mem));
  fx.ks.SetGraphicsSystem(&int_gpu);

  const std::uint32_t code_va =
      fx.mem.AllocateVirtual(0x4000U, 0x4000U, xello::memory::PageAccess::kExecuteReadWrite);
  REQUIRE(code_va != 0U);
  const std::uint32_t mask_va = fx.scratch + 0x600U;

  // Authentic retail Xbox 360 d3d9.lib interrupt callback pattern:
  //   r3 = source, r4 = user_data (mask_va)
  //   *(uint32_t*)r4 &= ~(1u << KPCR->current_cpu);  (KPCR->current_cpu = 0x10C(r13))
  const std::array<std::uint32_t, 7> cb_ppc = {
      0x896D010CU,  // lbz  r11, 0x10C(r13)
      0x39400001U,  // li   r10, 1
      0x7D4A5830U,  // slw  r10, r10, r11
      0x81240000U,  // lwz  r9,  0(r4)
      0x7D295078U,  // andc r9,  r9, r10
      0x91240000U,  // stw  r9,  0(r4)
      ppc_blr,      // blr
  };
  WriteGuestWords(fx.mem, code_va, cb_ppc);

  auto ctx = fx.MakeCtx({code_va, mask_va});
  VdSetGraphicsInterruptCallback(fx.ks, ctx);

  // Single non-zero CPU bit: cpu_mask = 0x04 (CPU #2, matching retail d3d9.lib PM4_INTERRUPT).
  fx.mem.Write<std::uint32_t>(mask_va, 0x04U);
  int_gpu.Fire(xello::gpu::swap_interrupt_source, 0x04U);
  for (int i = 0; i < 100 && fx.mem.Read<std::uint32_t>(mask_va) != 0U; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  CHECK(fx.mem.Read<std::uint32_t>(mask_va) == 0U);

  // Multi-CPU mask: CPUs #1, #3, #5 (0x2A) must each run with their respective KPCR->current_cpu.
  fx.mem.Write<std::uint32_t>(mask_va, 0x2AU);
  int_gpu.Fire(xello::gpu::swap_interrupt_source, 0x2AU);
  for (int i = 0; i < 100 && fx.mem.Read<std::uint32_t>(mask_va) != 0U; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  CHECK(fx.mem.Read<std::uint32_t>(mask_va) == 0U);

  VdShutdownEngines(fx.ks, ctx);
  fx.ks.SetGraphicsSystem(&fx.gpu);
  (void)fx.mem.Deallocate(code_va);
}

TEST_CASE("BUG-12 & BUG-13: KPCR+0x10B IRQL, KTHREAD+0x68 TLS, VdSwap 0x01DB, snwprintf -1",
          "[kernel][xboxkrnl][hardening]") {
  XboxkrnlFixture fx(/*init_backend=*/false);

  // 1. Ordinal 0x01DB (475) is implemented alongside 0x025B for VdSwap.
  const ExportEntry* vdswap_1db = fx.ks.export_resolver().FindExport("xboxkrnl.exe", 0x01DBU);
  const ExportEntry* vdswap_25b = fx.ks.export_resolver().FindExport("xboxkrnl.exe", 0x025BU);
  REQUIRE(vdswap_1db != nullptr);
  REQUIRE(vdswap_25b != nullptr);
  CHECK(vdswap_1db->implemented);
  CHECK(vdswap_25b->implemented);

  // 2. GuestKpcr::current_irql is a 1-byte UCHAR at +0x10B; raising/lowering IRQL must never
  //    clobber KPCR->current_cpu at +0x10C!
  auto thr = MakeObject<XThread>(&fx.ks, XThreadCreateParams{
                                             .creation_flags = x_create_suspended,
                                             .hardware_thread = 3U,
                                             .name = "bug12-irql-tls-thr",
                                         });
  REQUIRE(thr->Create(/*register_in_kernel=*/false));
  const std::uint32_t kpcr_va = thr->kpcr_guest_addr();
  REQUIRE(kpcr_va != 0U);
  CHECK(fx.mem.Read<std::uint8_t>(kpcr_va + 0x10CU) == 3U);

  auto ctx = fx.MakeCtx({2U});
  ctx.r[13] = kpcr_va;
  KfRaiseIrql(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);
  CHECK(fx.mem.Read<std::uint8_t>(kpcr_va + 0x10BU) == 2U);
  CHECK(fx.mem.Read<std::uint8_t>(kpcr_va + 0x10CU) == 3U);

  ctx = fx.MakeCtx({0U});
  ctx.r[13] = kpcr_va;
  KfLowerIrql(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint8_t>(kpcr_va + 0x10BU) == 0U);
  CHECK(fx.mem.Read<std::uint8_t>(kpcr_va + 0x10CU) == 3U);

  // 3. Non-XThread KeTlsSetValue/KeTlsGetValue with r13 = kpcr_va uses unified negative-offset
  //    Xenon TLS (`KPCR+0x00 - 4 * slot`), NEVER corrupting static `.tls` data at `KPCR+0x00 + 0`!
  const std::uint32_t tls_base = thr->tls_static_addr();
  REQUIRE(tls_base != 0U);
  fx.mem.Write<std::uint32_t>(tls_base + 0U, 0xCAFEBABEU);

  ctx = fx.MakeCtx({});
  KeTlsAlloc(fx.ks, ctx);
  const auto slot = static_cast<std::uint32_t>(ctx.r[3]);
  REQUIRE(slot >= 1U);
  ctx = fx.MakeCtx({slot, 0x11223344U});
  ctx.r[13] = kpcr_va;
  KeTlsSetValue(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);
  CHECK(fx.mem.Read<std::uint32_t>(tls_base + 0U) == 0xCAFEBABEU);  // static .tls untouched!
  CHECK(fx.mem.Read<std::uint32_t>(tls_base - (slot * 4U)) == 0x11223344U);

  ctx = fx.MakeCtx({slot});
  ctx.r[13] = kpcr_va;
  KeTlsGetValue(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 0x11223344U);
  thr->Terminate(0U);
  thr->Join();

  // 4. RtlSnwprintf returns -1 (sign-extended 0xFFFFFFFFFFFFFFFF) on truncation and NUL-terminates.
  const std::uint32_t wfmt = fx.scratch + 0x700U;
  const std::uint32_t wout = fx.scratch + 0x740U;
  constexpr std::string_view src = "ABCDEF";
  for (std::size_t i = 0U; i < src.size(); ++i) {
    fx.mem.Write<std::uint16_t>(wfmt + static_cast<std::uint32_t>(i * 2U),
                                static_cast<std::uint16_t>(src[i]));
  }
  fx.mem.Write<std::uint16_t>(wfmt + static_cast<std::uint32_t>(src.size() * 2U), 0U);
  ctx = fx.MakeCtx({wout, 4U, wfmt});
  RtlSnwprintf(fx.ks, ctx);
  CHECK(static_cast<std::int64_t>(ctx.r[3]) == -1LL);
  CHECK(fx.mem.Read<std::uint16_t>(wout + 0U) == static_cast<std::uint16_t>('A'));
  CHECK(fx.mem.Read<std::uint16_t>(wout + 4U) == static_cast<std::uint16_t>('C'));
  CHECK(fx.mem.Read<std::uint16_t>(wout + 6U) == 0U);
}

TEST_CASE(
    "Sprint 3 Wave 2 kernel semantics: video ABI, SetThreadName, async overlapped I/O, syscall "
    "unwind",
    "[kernel][xboxkrnl][video][io]") {
  XboxkrnlFixture fx(/*init_backend=*/true);

  // 1. VdGetSystemCommandBuffer zeroes the entire 0x94-byte struct before writing cmd_buf at +0x00.
  {
    const std::uint32_t out0 = fx.scratch + 0x100U;
    const std::uint32_t out1 = fx.scratch + 0x1A0U;
    std::array<std::uint8_t, 0x94U> scribble{};
    scribble.fill(0xDDU);
    fx.mem.CopyToGuest(out0, scribble.data(), scribble.size());
    fx.mem.Write<std::uint32_t>(out1, 0x11223344U);

    auto ctx = fx.MakeCtx({out0, out1});
    VdGetSystemCommandBuffer(fx.ks, ctx);
    CHECK(fx.mem.Read<std::uint32_t>(out0) != 0U);
    CHECK(fx.mem.Read<std::uint32_t>(out0) != 0xDDDDDDDDU);
    for (std::uint32_t off = 4U; off < 0x94U; off += 4U) {
      CHECK(fx.mem.Read<std::uint32_t>(out0 + off) == 0U);
    }
    CHECK(fx.mem.Read<std::uint32_t>(out1) == 0U);
  }

  // 2. VdGetCurrentDisplayInformation writes width/height to authentic offsets +0x48/+0x4A/+0x56
  //    (leaving +0x44/+0x46 window_x/window_y zero), and VdSetDisplayMode(0x40000000) keeps
  //    1280x720.
  {
    auto ctx = fx.MakeCtx({0x40000000U});
    VdSetDisplayMode(fx.ks, ctx);

    const std::uint32_t disp_info = fx.scratch + 0x200U;
    fx.mem.ZeroGuest(disp_info, 0x88U);
    ctx = fx.MakeCtx({disp_info});
    VdGetCurrentDisplayInformation(fx.ks, ctx);
    CHECK(fx.mem.Read<std::uint16_t>(disp_info + 0x44U) == 0U);
    CHECK(fx.mem.Read<std::uint16_t>(disp_info + 0x46U) == 0U);
    CHECK(fx.mem.Read<std::uint16_t>(disp_info + 0x48U) == 1280U);
    CHECK(fx.mem.Read<std::uint16_t>(disp_info + 0x4AU) == 720U);
    CHECK(fx.mem.Read<std::uint16_t>(disp_info + 0x56U) == 1280U);
  }

  // 3. VdSwap retail ABI: prefers stack args 8..9, handles all-zero fetch_ptr, backfills
  //    fetch_words[1] base/format, and unconditionally NOP-fills trailing 48 dwords (+0x40..+0xFC).
  {
    const std::uint32_t ring_base =
        fx.mem.AllocatePhysical(0x4000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
    REQUIRE(ring_base != 0U);
    auto ctx = fx.MakeCtx({ring_base, 14U});  // 2^14 = 16 KiB
    VdInitializeRingBuffer(fx.ks, ctx);

    const std::uint32_t slot_va = ring_base + 0x200U;
    // Scribble the entire 64-dword slot + 1 guard dword after it with non-zero sentinel.
    for (std::uint32_t i = 0U; i < 65U; ++i) {
      fx.mem.Write<std::uint32_t>(slot_va + (i * 4U), 0xDEADBEEFU);
    }

    const std::uint32_t fetch_va = fx.scratch + 0x300U;
    fx.mem.ZeroGuest(fetch_va, 24U);  // All-zero fetch_ptr (retail title before first resolve)
    const std::uint32_t fb_ptr_ptr = fx.scratch + 0x320U;
    const std::uint32_t fmt_ptr = fx.scratch + 0x324U;
    const std::uint32_t w_ptr = fx.scratch + 0x328U;
    const std::uint32_t h_ptr = fx.scratch + 0x32CU;
    const std::uint32_t stack_va = fx.scratch + 0x400U;
    fx.mem.Write<std::uint32_t>(fb_ptr_ptr, 0xA0120000U);
    fx.mem.Write<std::uint32_t>(fmt_ptr, 6U);  // k_8_8_8_8
    fx.mem.Write<std::uint32_t>(w_ptr, 1280U);
    fx.mem.Write<std::uint32_t>(h_ptr, 720U);
    fx.mem.Write<std::uint32_t>(stack_va + 0x54U, w_ptr);  // arg 8 (width_ptr)
    fx.mem.Write<std::uint32_t>(stack_va + 0x58U, h_ptr);  // arg 9 (height_ptr)

    ctx = fx.MakeCtx({slot_va, fetch_va, 0U, 0U, 0U, fb_ptr_ptr, fmt_ptr, 0U});
    ctx.r[1] = stack_va;
    VdSwap(fx.ks, ctx);

    // Header must be PM4_XE_SWAP (Type 3, opcode 0x64):
    // [0]=header, [1]=magic, [2]=frontbuffer_ptr, [3]=width, [4]=height, [5..10]=fetch_words[0..5]
    // With all-zero fetch_ptr, VdSwap uses frontbuffer_ptr_ptr + stack args 8..9 and leaves
    // fetch_words zeroed rather than synthesizing a bogus SQ_TEX fetch constant.
    const auto pkt0 = fx.mem.Read<std::uint32_t>(slot_va);
    CHECK((pkt0 >> 30U) == 3U);
    CHECK(((pkt0 >> 8U) & 0x7FU) == static_cast<std::uint32_t>(xello::gpu::Pm4Opcode::kXeSwap));
    CHECK(fx.mem.Read<std::uint32_t>(slot_va + 8U) == 0xA0120000U);
    CHECK(fx.mem.Read<std::uint32_t>(slot_va + 12U) == 1280U);
    CHECK(fx.mem.Read<std::uint32_t>(slot_va + 16U) == 720U);
    CHECK(fx.mem.Read<std::uint32_t>(slot_va + 0x18U) == 0U);
    // Trailing 48 dwords (+0x40..+0xFC) must ALL be PM4 Type-2 NOP; guard dword at +0x100
    // untouched.
    for (std::uint32_t off = 0x40U; off < 0x100U; off += 4U) {
      CHECK(fx.mem.Read<std::uint32_t>(slot_va + off) == xello::gpu::pm4_type2_nop_word);
    }
    CHECK(fx.mem.Read<std::uint32_t>(slot_va + 0x100U) == 0xDEADBEEFU);

    // Partial SQ_TEX fetch constant (non-zero words[0]/words[2], zero words[1]) backfills base +
    // texture format into fetch_words[1] from frontbuffer_ptr_ptr (arg 5) and texture_format_ptr
    // (arg 6).
    fx.mem.Write<std::uint32_t>(fetch_va + 0U, 0x00000028U);  // pitch / type
    fx.mem.Write<std::uint32_t>(fetch_va + 4U, 0U);           // zero base + zero format
    fx.mem.Write<std::uint32_t>(fetch_va + 8U, (1279U & 0x1FFFU) | ((719U & 0x1FFFU) << 13U));
    ctx = fx.MakeCtx({slot_va, fetch_va, 0U, 0U, 0U, fb_ptr_ptr, fmt_ptr, 0U});
    ctx.r[1] = stack_va;
    VdSwap(fx.ks, ctx);
    const auto fw1 = fx.mem.Read<std::uint32_t>(slot_va + 0x18U);
    CHECK((fw1 & 0xFFFFF000U) == 0xA0120000U);
    CHECK((fw1 & 0x3FU) == 6U);
  }

  // 4. RtlRaiseException(0x406D1388) MS_VC_EXCEPTION SetThreadName names thread without
  // terminating.
  {
    auto named_thr = MakeObject<XThread>(&fx.ks, XThreadCreateParams{
                                                     .creation_flags = x_create_suspended,
                                                     .name = "initial-name",
                                                 });
    REQUIRE(named_thr->Create(/*register_in_kernel=*/true));
    const std::uint32_t tid = named_thr->thread_id();

    const std::uint32_t name_str_va = fx.scratch + 0x500U;
    const std::uint32_t exc_rec_va = fx.scratch + 0x540U;
    (void)WriteGuestString(fx.mem, name_str_va, "RenderWorkerThread", 64U);
    fx.mem.ZeroGuest(exc_rec_va, 0x50U);
    fx.mem.Write<std::uint32_t>(exc_rec_va + 0x00U, 0x406D1388U);  // MS_VC_EXCEPTION
    fx.mem.Write<std::uint32_t>(exc_rec_va + 0x10U, 4U);           // NumberParameters
    fx.mem.Write<std::uint32_t>(exc_rec_va + 0x14U, 0x1000U);      // dwType
    fx.mem.Write<std::uint32_t>(exc_rec_va + 0x18U, name_str_va);  // szName
    fx.mem.Write<std::uint32_t>(exc_rec_va + 0x1CU, tid);          // dwThreadID
    fx.mem.Write<std::uint32_t>(exc_rec_va + 0x20U, 0U);           // dwFlags

    auto ctx = fx.MakeCtx({exc_rec_va});
    RtlRaiseException(fx.ks, ctx);
    CHECK(named_thr->name() == "RenderWorkerThread");
    CHECK_FALSE(named_thr->is_terminated());

    named_thr->Terminate(0U);
    named_thr->Join();
    fx.ks.UnregisterThread(tid);
  }

  // 5. Async overlapped file I/O (!is_sync()) returns STATUS_PENDING (0x00000103), signals
  //    (event_handle & ~1U), populates IO_STATUS_BLOCK, and returns STATUS_END_OF_FILE directly on
  //    EOF.
  {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "xello_wave2_async_io_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    {
      std::ofstream f(tmp_dir / "stream.bin", std::ios::binary | std::ios::trunc);
      const std::string payload = "XELLO_ASYNC_OVERLAPPED_OK";
      f.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    }

    auto dev = std::make_unique<xello::vfs::HostPathDevice>(R"(\Device\AsyncIoTest)", tmp_dir,
                                                            /*read_only=*/false);
    REQUIRE(fx.vfs.MountDevice(std::move(dev)) == xello::vfs::VfsStatus::kSuccess);
    REQUIRE(fx.vfs.RegisterSymbolicLink("async:", R"(\Device\AsyncIoTest)"));

    const std::uint32_t path_str_va = fx.scratch + 0x600U;
    const std::uint32_t ansi_va = fx.scratch + 0x640U;
    const std::uint32_t oa_va = fx.scratch + 0x660U;
    const std::uint32_t iosb_va = fx.scratch + 0x680U;
    const std::uint32_t out_fh_va = fx.scratch + 0x690U;
    const std::uint32_t out_ev_va = fx.scratch + 0x694U;
    const std::uint32_t read_buf_va = fx.scratch + 0x6C0U;
    const std::uint32_t off_va = fx.scratch + 0x700U;

    constexpr std::string_view vfs_path = R"(async:\stream.bin)";
    (void)WriteGuestString(fx.mem, path_str_va, vfs_path, 64U);
    fx.mem.Write<std::uint16_t>(ansi_va + 0U, static_cast<std::uint16_t>(vfs_path.size()));
    fx.mem.Write<std::uint16_t>(ansi_va + 2U, static_cast<std::uint16_t>(vfs_path.size() + 1U));
    fx.mem.Write<std::uint32_t>(ansi_va + 4U, path_str_va);
    fx.mem.Write<std::uint32_t>(oa_va + 0U, 0U);
    fx.mem.Write<std::uint32_t>(oa_va + 4U, ansi_va);
    fx.mem.Write<std::uint32_t>(oa_va + 8U, 0x40U);

    // Open WITHOUT FILE_SYNCHRONOUS_IO_{ALERT,NONALERT} (overlapped async handle).
    auto ctx = fx.MakeCtx(
        {out_fh_va, x_generic_read | x_generic_write, oa_va, iosb_va, 0U, 0U, 3U, x_file_open, 0U});
    NtCreateFile(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    const auto async_fh = fx.mem.Read<std::uint32_t>(out_fh_va);

    // Create manual-reset unsignaled event.
    ctx = fx.MakeCtx({out_ev_va, 0U, 0U, 0U});
    NtCreateEvent(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    const auto ev_handle = fx.mem.Read<std::uint32_t>(out_ev_va);
    auto ev_obj = fx.ks.object_table().LookupObject<XEvent>(ev_handle);
    REQUIRE(ev_obj);
    CHECK_FALSE(ev_obj->IsSignaled());

    // Async read with low-bit tagged event handle (ev_handle | 1U) must return STATUS_PENDING
    // immediately (`[KRN-NEW-03]`), then asynchronously populate IO_STATUS_BLOCK, copy payload
    // bytes, and signal the underlying event on the kernel I/O worker.
    fx.mem.Write<std::uint64_t>(off_va, 0ULL);
    fx.mem.ZeroGuest(read_buf_va, 32U);
    ctx = fx.MakeCtx({async_fh, ev_handle | 1U, 0U, 0U, iosb_va, read_buf_va, 25U, off_va});
    NtReadFile(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_pending);
    CHECK(ev_obj->Wait(2'000'000'000ULL, /*alertable=*/false) == x_status_wait_0);
    CHECK(fx.mem.Read<std::uint32_t>(iosb_va + 0U) == x_status_success);
    CHECK(fx.mem.Read<std::uint32_t>(iosb_va + 4U) == 25U);
    CHECK(ev_obj->IsSignaled());
    CHECK(ReadGuestString(fx.mem, read_buf_va, 26U) == "XELLO_ASYNC_OVERLAPPED_OK");

    // Reading past EOF on async handle must return STATUS_END_OF_FILE directly (NOT pending).
    fx.mem.Write<std::uint64_t>(off_va, 25ULL);
    ctx = fx.MakeCtx({async_fh, ev_handle, 0U, 0U, iosb_va, read_buf_va, 16U, off_va});
    NtReadFile(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_end_of_file);

    // Async write must also return STATUS_PENDING on success and signal ev_obj on completion.
    (void)ev_obj->Reset();
    fx.mem.Write<std::uint64_t>(off_va, 0ULL);
    ctx = fx.MakeCtx({async_fh, ev_handle, 0U, 0U, iosb_va, read_buf_va, 5U, off_va});
    NtWriteFile(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_pending);
    CHECK(ev_obj->Wait(2'000'000'000ULL, /*alertable=*/false) == x_status_wait_0);

    ctx = fx.MakeCtx({async_fh});
    NtClose(fx.ks, ctx);
    ctx = fx.MakeCtx({ev_handle});
    NtClose(fx.ks, ctx);
    (void)fx.vfs.UnmountDevice(R"(\Device\AsyncIoTest)");
    std::filesystem::remove_all(tmp_dir, ec);
  }

  // 6. CompileGuestSyscallStub: patched `li r0, dispatch_id; sc; blr` guest stub executes HLE
  //    handler and unwinds cooperatively when title termination is requested.
  {
    const ExportEntry* term_exp =
        fx.ks.export_resolver().FindExport("xboxkrnl.exe", 0x001AU);  // ExTerminateTitleProcess
    REQUIRE(term_exp != nullptr);
    REQUIRE(term_exp->hle_id != 0U);

    const std::uint32_t stub_va =
        fx.mem.AllocateVirtual(0x4000U, 0x4000U, xello::memory::PageAccess::kExecuteReadWrite);
    REQUIRE(stub_va != 0U);
    const std::array<std::uint32_t, 3> syscall_stub = {
        PpcAddi(0U, 0U, static_cast<std::int16_t>(term_exp->hle_id)),
        ppc_sc,
        ppc_blr,
    };
    WriteGuestWords(fx.mem, stub_va, syscall_stub);

    void* compiled = fx.ks.ResolveAndCompileGuestFunction(stub_va);
    REQUIRE(compiled != nullptr);

    auto thr = MakeObject<XThread>(&fx.ks, XThreadCreateParams{
                                               .start_address = stub_va,
                                               .start_param = 0x77U,
                                               .name = "syscall-unwind-thr",
                                           });
    REQUIRE(thr->Create(/*register_in_kernel=*/true));
    CHECK(thr->Wait(2'000'000'000ULL, /*alertable=*/false) == x_status_success);
    thr->Join();
    CHECK(fx.ks.IsTitleTerminationRequested());
    CHECK(fx.ks.title_exit_code() == 0x77U);
    fx.ks.UnregisterThread(thr->thread_id());
  }
}

TEST_CASE(
    "P1-5 & P1-6: VdRegisterGraphicsNotification VBlank/trampoline delivery, strict IRQL + "
    "critical-region APC gating, KernelRoutine+NormalRoutine, KDPC.inserted, and 0xE0000000 "
    "MmGetPhysicalAddress round-trip",
    "[kernel][xboxkrnl][hardening]") {
  XboxkrnlFixture fx(/*init_backend=*/true);

  const std::uint32_t code_va =
      fx.mem.AllocateVirtual(0x8000U, 0x4000U, xello::memory::PageAccess::kExecuteReadWrite);
  REQUIRE(code_va != 0U);

  // 1. VdRegisterGraphicsNotification + VdCallGraphicsNotificationRoutines + VBlank delivery:
  //    Callback(r3=source, r4=context): writes r3 -> out+0, r4 -> out+4, increments *(out+8).
  {
    const std::uint32_t notif_code_va = code_va;
    const std::uint32_t out_va = fx.scratch + 0x1000U;
    fx.mem.ZeroGuest(out_va, 16U);

    const std::array<std::uint32_t, 8> notif_prog = {
        PpcAddis(7U, 0U, static_cast<std::int16_t>(out_va >> 16U)),
        PpcOri(7U, 7U, static_cast<std::uint16_t>(out_va & 0xFFFFU)),
        PpcStw(3U, 7U, 0),
        PpcStw(4U, 7U, 4),
        PpcLwz(8U, 7U, 8),
        PpcAddi(8U, 8U, 1),
        PpcStw(8U, 7U, 8),
        ppc_blr,
    };
    WriteGuestWords(fx.mem, notif_code_va, notif_prog);

    const std::uint32_t reg_ctx_va = fx.scratch + 0x1040U;
    auto ctx = fx.MakeCtx({notif_code_va, reg_ctx_va});
    VdRegisterGraphicsNotification(fx.ks, ctx);

    // (a) Non-XThread host invocation of VdCallGraphicsNotificationRoutines trampolines cleanly
    //     onto DpcDispatcher's XHostThread with authentic (source, args_ptr).
    const std::uint32_t call_args_va = fx.scratch + 0x1080U;
    ctx = fx.MakeCtx({9U, call_args_va});
    VdCallGraphicsNotificationRoutines(fx.ks, ctx);
    CHECK(fx.mem.Read<std::uint32_t>(out_va + 0U) == 9U);
    CHECK(fx.mem.Read<std::uint32_t>(out_va + 4U) == call_args_va);
    CHECK(fx.mem.Read<std::uint32_t>(out_va + 8U) == 1U);

    // (b) Live VBlank interrupt (even WITHOUT VdSetGraphicsInterruptCallback!) invokes the
    //     registered notification routine on XHostThread with (source=0, context=reg_ctx_va).
    fx.gpu.TriggerVBlank();
    for (int i = 0; i < 200 && fx.mem.Read<std::uint32_t>(out_va + 8U) < 2U; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    CHECK(fx.mem.Read<std::uint32_t>(out_va + 0U) == xello::gpu::vblank_interrupt_source);
    CHECK(fx.mem.Read<std::uint32_t>(out_va + 4U) == reg_ctx_va);
    CHECK(fx.mem.Read<std::uint32_t>(out_va + 8U) == 2U);

    // (c) Unregister (arg1 = 0) stops both VdCallGraphicsNotificationRoutines and VBlank delivery.
    ctx = fx.MakeCtx({notif_code_va, 0U});
    VdRegisterGraphicsNotification(fx.ks, ctx);
    ctx = fx.MakeCtx({1U, call_args_va});
    VdCallGraphicsNotificationRoutines(fx.ks, ctx);
    fx.gpu.TriggerVBlank();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(fx.mem.Read<std::uint32_t>(out_va + 8U) == 2U);
  }

  // 2. Strict APC gating on IRQL == 0 && critical_region_depth == 0, KernelRoutine+NormalRoutine,
  //    KernelMode vs UserMode APCs, and atomic KeRemoveQueueApc:
  {
    const std::uint32_t kernel_apc_code_va = code_va + 0x200U;
    const std::uint32_t normal_apc_code_va = code_va + 0x300U;
    const std::uint32_t apc_log_va = fx.scratch + 0x1100U;
    fx.mem.ZeroGuest(apc_log_va, 32U);

    // KernelRoutine(r3=Apc, r4=&NormalRoutine, r5=&NormalContext, r6=&SysArg1, r7=&SysArg2):
    //   Reads KPCR->current_irql (`lbz r9, 0x10B(r13)` = opcode 34) -> stores at apc_log_va + 0;
    //   Rewrites *NormalContext (`stw r10, 0(r5)`) to 0xCAFE1234 -> increments *(apc_log_va + 4).
    constexpr std::uint32_t k_lbz_r9_kpcr_irql =
        (34U << 26U) | (9U << 21U) | (13U << 16U) | 0x010BU;
    const std::array<std::uint32_t, 10> kernel_routine_prog = {
        PpcAddis(8U, 0U, static_cast<std::int16_t>(apc_log_va >> 16U)),
        PpcOri(8U, 8U, static_cast<std::uint16_t>(apc_log_va & 0xFFFFU)),
        k_lbz_r9_kpcr_irql,
        PpcStw(9U, 8U, 0),
        PpcAddis(10U, 0U, static_cast<std::int16_t>(0xCAFEU)),
        PpcOri(10U, 10U, 0x1234U),
        PpcStw(10U, 5U, 0),  // *NormalContext = 0xCAFE1234
        PpcLwz(11U, 8U, 4),
        PpcAddi(11U, 11U, 1),
        PpcStw(11U, 8U, 4),
    };
    WriteGuestWords(fx.mem, kernel_apc_code_va, kernel_routine_prog);
    fx.mem.Write<std::uint32_t>(
        kernel_apc_code_va + static_cast<std::uint32_t>(kernel_routine_prog.size() * 4U), ppc_blr);

    // NormalRoutine(r3=NormalContext, r4=SysArg1, r5=SysArg2):
    //   Reads KPCR->current_irql -> apc_log_va + 8; stores r3 -> +12, r4 -> +16, r5 -> +20.
    const std::array<std::uint32_t, 8> normal_routine_prog = {
        PpcAddis(8U, 0U, static_cast<std::int16_t>(apc_log_va >> 16U)),
        PpcOri(8U, 8U, static_cast<std::uint16_t>(apc_log_va & 0xFFFFU)),
        k_lbz_r9_kpcr_irql,
        PpcStw(9U, 8U, 8),
        PpcStw(3U, 8U, 12),
        PpcStw(4U, 8U, 16),
        PpcStw(5U, 8U, 20),
        ppc_blr,
    };
    WriteGuestWords(fx.mem, normal_apc_code_va, normal_routine_prog);

    auto apc_worker = MakeObject<XHostThread>(
        &fx.ks, "test-apc-irql-gating", [&](XHostThread& self) -> std::uint32_t {
          const std::uint32_t user_apc_va = fx.scratch + 0x1200U;
          const std::uint32_t kern_apc_va = fx.scratch + 0x1240U;

          // Initialize a UserMode KAPC (apc_mode = 1) with both KernelRoutine and NormalRoutine.
          auto ctx = fx.MakeCtx({user_apc_va, self.kthread_guest_addr(), kernel_apc_code_va, 0U,
                                 normal_apc_code_va, 1U, 0x11112222U});
          KeInitializeApc(fx.ks, ctx);
          ctx = fx.MakeCtx({user_apc_va, 0xAAAA0001U, 0xBBBB0002U, 0U});
          KeInsertQueueApc(fx.ks, ctx);
          CHECK(ctx.r[3] == 1ULL);

          // Duplicate insert while enqueued MUST fail with FALSE (0).
          ctx = fx.MakeCtx({user_apc_va, 0xDEADU, 0xBEEFU, 0U});
          KeInsertQueueApc(fx.ks, ctx);
          CHECK(ctx.r[3] == 0ULL);

          // Non-alertable DelayExecution(false, 0) at IRQL == 0 must NOT deliver a UserMode APC!
          CHECK(self.DelayExecution(/*alertable=*/false, 0) == x_status_success);
          CHECK(fx.mem.Read<std::uint32_t>(apc_log_va + 4U) == 0U);

          // Raise IRQL to DISPATCH_LEVEL (2): alertable DelayExecution MUST NOT deliver APCs!
          ctx = fx.MakeCtx({2U});
          KfRaiseIrql(fx.ks, ctx);
          CHECK(self.CurrentIrql() == 2U);
          CHECK(self.AreApcsDisabled());
          CHECK(self.DelayExecution(/*alertable=*/true, 0) == x_status_success);
          CHECK(fx.mem.Read<std::uint32_t>(apc_log_va + 4U) == 0U);

          // Lower IRQL back to PASSIVE_LEVEL (0), enter critical region: still gated!
          ctx = fx.MakeCtx({0U});
          KfLowerIrql(fx.ks, ctx);
          CHECK(self.CurrentIrql() == 0U);
          ctx = fx.MakeCtx({});
          KeEnterCriticalRegion(fx.ks, ctx);
          CHECK(self.AreApcsDisabled());
          CHECK(self.DelayExecution(/*alertable=*/true, 0) == x_status_success);
          CHECK(fx.mem.Read<std::uint32_t>(apc_log_va + 4U) == 0U);

          // Leave critical region -> UserMode APC still waits for an alertable wait!
          ctx = fx.MakeCtx({});
          KeLeaveCriticalRegion(fx.ks, ctx);
          CHECK_FALSE(self.AreApcsDisabled());
          CHECK(fx.mem.Read<std::uint32_t>(apc_log_va + 4U) == 0U);

          // Alertable wait at IRQL == 0 && critical_region_depth == 0 delivers KernelRoutine
          // (at IRQL 1, mutating *NormalContext -> 0xCAFE1234) then NormalRoutine (at IRQL 0)!
          CHECK(self.DelayExecution(/*alertable=*/true, 0) == x_status_user_apc);
          CHECK(fx.mem.Read<std::uint32_t>(apc_log_va + 0U) == 1U);  // KernelRoutine IRQL == 1
          CHECK(fx.mem.Read<std::uint32_t>(apc_log_va + 4U) == 1U);
          CHECK(fx.mem.Read<std::uint32_t>(apc_log_va + 8U) == 0U);  // NormalRoutine IRQL == 0
          CHECK(fx.mem.Read<std::uint32_t>(apc_log_va + 12U) == 0xCAFE1234U);
          CHECK(fx.mem.Read<std::uint32_t>(apc_log_va + 16U) == 0xAAAA0001U);
          CHECK(fx.mem.Read<std::uint32_t>(apc_log_va + 20U) == 0xBBBB0002U);

          // KernelMode KAPC (apc_mode = 0) queued while at IRQL == 2 is held until KfLowerIrql(0),
          // then drains automatically upon lowering IRQL to 0 without needing an alertable wait!
          ctx = fx.MakeCtx({2U});
          KfRaiseIrql(fx.ks, ctx);
          ctx = fx.MakeCtx(
              {kern_apc_va, self.kthread_guest_addr(), kernel_apc_code_va, 0U, 0U, 0U, 0U});
          KeInitializeApc(fx.ks, ctx);
          ctx = fx.MakeCtx({kern_apc_va, 1U, 2U, 0U});
          KeInsertQueueApc(fx.ks, ctx);
          CHECK(ctx.r[3] == 1ULL);
          CHECK(fx.mem.Read<std::uint32_t>(apc_log_va + 4U) == 1U);  // still gated at IRQL 2

          // Remove then re-insert while gated at IRQL 2 to verify KeRemoveQueueApc round-trip.
          ctx = fx.MakeCtx({kern_apc_va});
          KeRemoveQueueApc(fx.ks, ctx);
          CHECK(ctx.r[3] == 1ULL);
          CHECK(fx.mem.Read<std::uint8_t>(kern_apc_va + offsetof(GuestKeApc, enqueued)) == 0U);
          ctx = fx.MakeCtx({kern_apc_va, 3U, 4U, 0U});
          KeInsertQueueApc(fx.ks, ctx);
          CHECK(ctx.r[3] == 1ULL);

          // Lowering IRQL to 0 immediately drains the pending KernelMode APC!
          ctx = fx.MakeCtx({0U});
          KfLowerIrql(fx.ks, ctx);
          CHECK(fx.mem.Read<std::uint32_t>(apc_log_va + 4U) == 2U);
          CHECK(fx.mem.Read<std::uint8_t>(kern_apc_va + offsetof(GuestKeApc, enqueued)) == 0U);
          return 0U;
        });
    REQUIRE(apc_worker->Create(/*register_in_kernel=*/true));
    apc_worker->Join();
    fx.ks.UnregisterThread(apc_worker->thread_id());
  }

  // 3. MmAllocatePhysicalMemoryEx (0xE0000000 4 KiB mirror, both unconstrained and range-bounded
  //    with 64 KiB alignment) + MmGetPhysicalAddress + live JIT load/store byte-exact round-trip:
  {
    const std::uint32_t rw_code_va = code_va + 0x500U;
    // Guest function(r3=va, r4=val): `stw r4, 0(r3); lwz r3, 0(r3); blr`.
    const std::array<std::uint32_t, 3> rw_prog = {
        PpcStw(4U, 3U, 0),
        PpcLwz(3U, 3U, 0),
        ppc_blr,
    };
    WriteGuestWords(fx.mem, rw_code_va, rw_prog);

    for (const std::uint32_t max_phys : {0xFFFFFFFFU, 0x0FFFFFFFU}) {
      auto ctx =
          fx.MakeCtx({0U, 0x4000U, x_page_readwrite | x_page_writecombine, 0U, max_phys, 0x8000U});
      MmAllocatePhysicalMemoryEx(fx.ks, ctx);
      const auto va_e = static_cast<std::uint32_t>(ctx.r[3]);
      REQUIRE(va_e >= 0xE0000000U);
      CHECK((va_e & 0x7FFFU) == 0U);  // 32 KiB aligned in guest VA space!

      ctx = fx.MakeCtx({va_e});
      MmGetPhysicalAddress(fx.ks, ctx);
      const auto phys_addr = static_cast<std::uint32_t>(ctx.r[3]);
      CHECK(phys_addr == ((va_e + 0x1000U) & 0x1FFFFFFFU));

      // Write 0x5A6B7C8D through live A64 JIT `0xE0000000` translation (`+0x1000` offset) and
      // verify `physical_ram_backing_rw + phys_addr` holds the exact big-endian bytes!
      auto probe = MakeObject<XHostThread>(
          &fx.ks, "test-phys-e-mirror", [&](XHostThread& self) -> std::uint32_t {
            const std::uint64_t echoed = self.ExecuteGuestCallback(rw_code_va, va_e, 0x5A6B7C8DU);
            CHECK(static_cast<std::uint32_t>(echoed) == 0x5A6B7C8DU);
            return 0U;
          });
      REQUIRE(probe->Create(/*register_in_kernel=*/false));
      probe->Join();
      probe->CleanupGuestResources();

      const auto raw_be = *reinterpret_cast<const xello::base::be<std::uint32_t>*>(
          fx.mem.physical_ram_backing_rw() + phys_addr);
      CHECK(raw_be.Value() == 0x5A6B7C8DU);

      ctx = fx.MakeCtx({0U, va_e});
      MmFreePhysicalMemory(fx.ks, ctx);
    }
  }

  (void)fx.mem.Deallocate(code_va);
}

TEST_CASE("xboxkrnl lock-free KeEnterCriticalRegion, SpinLock contention, and CS re-init wakeup",
          "[kernel][xboxkrnl][sync]") {
  XboxkrnlFixture fx;

  // 1. Live XHostThread KeEnterCriticalRegion / KeLeaveCriticalRegion nested depth without touching
  //    global sync_mutex fallback.
  std::atomic<std::int32_t> nested_depth{-1};
  std::atomic<std::int32_t> after_one_leave{-1};
  std::atomic<std::int32_t> final_depth{-1};
  auto cr_thread = MakeObject<XHostThread>(
      &fx.ks, "test-fast-crit-region", [&](XHostThread& self) -> std::uint32_t {
        auto ctx = fx.MakeCtx({});
        KeEnterCriticalRegion(fx.ks, ctx);
        KeEnterCriticalRegion(fx.ks, ctx);
        nested_depth.store(self.kernel_apc_disable_count(), std::memory_order_release);
        KeLeaveCriticalRegion(fx.ks, ctx);
        after_one_leave.store(self.kernel_apc_disable_count(), std::memory_order_release);
        KeLeaveCriticalRegion(fx.ks, ctx);
        final_depth.store(self.kernel_apc_disable_count(), std::memory_order_release);
        return 0U;
      });
  REQUIRE(cr_thread->Create(/*register_in_kernel=*/true));
  cr_thread->Join();
  CHECK(nested_depth.load(std::memory_order_acquire) == 2);
  CHECK(after_one_leave.load(std::memory_order_acquire) == 1);
  CHECK(final_depth.load(std::memory_order_acquire) == 0);

  // 2. Contended 4-thread KeAcquireSpinLockAtRaisedIrql / KeReleaseSpinLockFromRaisedIrql directly
  //    on guest RAM.
  const std::uint32_t spin_va = fx.scratch + 0x400U;
  fx.mem.Write<std::uint32_t>(spin_va, 0U);
  std::uint64_t spin_protected = 0ULL;
  std::vector<std::thread> spin_threads;
  spin_threads.reserve(4U);
  for (int t = 0; t < 4; ++t) {
    spin_threads.emplace_back([&]() {
      auto tctx = fx.MakeCtx({spin_va});
      for (int i = 0; i < 2000; ++i) {
        tctx.r[3] = spin_va;
        KeAcquireSpinLockAtRaisedIrql(fx.ks, tctx);
        ++spin_protected;
        tctx.r[3] = spin_va;
        KeReleaseSpinLockFromRaisedIrql(fx.ks, tctx);
      }
    });
  }
  for (auto& thr : spin_threads) {
    thr.join();
  }
  CHECK(spin_protected == 8000ULL);
  CHECK(fx.mem.Read<std::uint32_t>(spin_va) == 0U);

  // 3. RtlInitializeCriticalSection on a previously contended CS wakes any active waiter cleanly
  //    via generation bump and lets it acquire the freshly re-initialized CS.
  const std::uint32_t reinit_cs_va = fx.scratch + 0x440U;
  auto ctx = fx.MakeCtx({reinit_cs_va});
  RtlInitializeCriticalSection(fx.ks, ctx);
  ctx = fx.MakeCtx({reinit_cs_va});
  RtlEnterCriticalSection(fx.ks, ctx);

  std::atomic<bool> waiter_acquired{false};
  std::thread waiter([&]() {
    auto wctx = fx.MakeCtx({reinit_cs_va});
    RtlEnterCriticalSection(fx.ks, wctx);
    waiter_acquired.store(static_cast<std::uint32_t>(wctx.r[3]) == x_status_success,
                          std::memory_order_release);
    wctx = fx.MakeCtx({reinit_cs_va});
    RtlLeaveCriticalSection(fx.ks, wctx);
  });
  for (int spin = 0; spin < 500; ++spin) {
    if (static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            reinit_cs_va + offsetof(GuestRtlCriticalSection, lock_count))) == 1) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ctx = fx.MakeCtx({reinit_cs_va});
  RtlInitializeCriticalSection(fx.ks, ctx);
  waiter.join();
  CHECK(waiter_acquired.load(std::memory_order_acquire));
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            reinit_cs_va + offsetof(GuestRtlCriticalSection, lock_count))) == -1);
}

TEST_CASE(
    "Sprint 7: KeTimeStampBundle 24B layout, XEX2 page descriptors, XexLoadImage DllMain, and "
    "XeCrypt RSA/PKCS#1 v1.5",
    "[kernel][xboxkrnl][sprint7]") {
  // 1. Authentic 24-byte KeTimeStampBundle (+0x00 interrupt_time, +0x08 system_time,
  //    +0x10 tick_count) refreshes monotonically in milliseconds.
  {
    XboxkrnlFixture fx;
    const std::uint32_t bundle_va = fx.ks.ke_timestamp_bundle_guest_addr();
    REQUIRE(bundle_va != 0U);
    static_assert(sizeof(GuestTimestampBundle) == 24U);
    static_assert(offsetof(GuestTimestampBundle, tick_count) == 0x10U);

    fx.ks.RefreshKeTimeStampBundle();
    GuestTimestampBundle b0{};
    fx.mem.CopyFromGuest(&b0, bundle_va, sizeof(b0));
    std::this_thread::sleep_for(std::chrono::milliseconds(6));
    auto ctx = fx.MakeCtx({});
    KeQueryInterruptTime(fx.ks, ctx);
    GuestTimestampBundle b1{};
    fx.mem.CopyFromGuest(&b1, bundle_va, sizeof(b1));

    CHECK(b1.interrupt_time.Value() > b0.interrupt_time.Value());
    CHECK(b1.system_time.Value() > b0.system_time.Value());
    CHECK(b1.tick_count.Value() >= b0.tick_count.Value() + 1U);
    CHECK(b1.tick_count.Value() ==
          static_cast<std::uint32_t>(b1.interrupt_time.Value() / 10000ULL));
  }

  // 2. XEX2 ApplySectionProtections honors XEX2 page_descriptors over discardable PE sections
  //    (Halo 4 `.XBLD`/`.reloc` overlapping writable data/resources).
  {
    using xello::base::AlignUp;
    using xello::base::StoreBigEndian;
    using xello::base::StoreLittleEndian;

    XboxkrnlFixture fx;
    constexpr std::uint32_t base_addr = 0x82400000U;
    constexpr std::uint32_t image_size = 0x4000U;
    std::vector<std::byte> pe(image_size, std::byte{0});
    auto* pe_u8 = reinterpret_cast<std::uint8_t*>(pe.data());

    StoreLittleEndian<std::uint16_t>(pe_u8 + 0x00U, 0x5A4DU);
    constexpr std::uint32_t pe_off = 0x80U;
    StoreLittleEndian<std::uint32_t>(pe_u8 + 0x3CU, pe_off);
    StoreLittleEndian<std::uint32_t>(pe_u8 + pe_off, 0x00004550U);
    StoreLittleEndian<std::uint16_t>(pe_u8 + pe_off + 4U, 0x01F2U);
    StoreLittleEndian<std::uint16_t>(pe_u8 + pe_off + 6U, 3U);
    StoreLittleEndian<std::uint16_t>(pe_u8 + pe_off + 20U, 0xE0U);
    StoreLittleEndian<std::uint16_t>(pe_u8 + pe_off + 22U, 0x0102U);

    const std::size_t opt_off = pe_off + 24U;
    StoreLittleEndian<std::uint16_t>(pe_u8 + opt_off + 0U, 0x010BU);
    StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 16U, 0x1000U);
    StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 28U, base_addr);
    StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 56U, image_size);
    StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 92U, 16U);

    const auto write_sec = [&](std::size_t idx, std::string_view name, std::uint32_t rva,
                               std::uint32_t vsize, std::uint32_t chars) {
      std::uint8_t* s = pe_u8 + opt_off + 0xE0U + (idx * 40U);
      for (std::size_t i = 0U; i < std::min<std::size_t>(name.size(), 8U); ++i) {
        s[i] = static_cast<std::uint8_t>(name[i]);
      }
      StoreLittleEndian<std::uint32_t>(s + 8U, vsize);
      StoreLittleEndian<std::uint32_t>(s + 12U, rva);
      StoreLittleEndian<std::uint32_t>(s + 16U, vsize);
      StoreLittleEndian<std::uint32_t>(s + 20U, rva);
      StoreLittleEndian<std::uint32_t>(s + 36U, chars);
    };
    write_sec(0U, ".text", 0x1000U, 0x1000U, 0x60000020U);
    write_sec(1U, ".rdata", 0x2000U, 0x1000U, 0x40000040U);
    // Discardable read-only PE section at RVA 0x3000 overridden by RW XEX2 page descriptor.
    write_sec(2U, ".XBLD", 0x3000U, 0x1000U, 0x42000040U);
    StoreBigEndian<std::uint32_t>(pe_u8 + 0x1000U, ppc_blr);

    std::vector<std::byte> hdr;
    const auto append_zeros = [&](std::size_t n) -> std::size_t {
      const std::size_t off = hdr.size();
      hdr.resize(off + n, std::byte{0});
      return off;
    };
    const auto align_hdr = [&](std::size_t align) {
      hdr.resize(AlignUp<std::size_t>(hdr.size(), align), std::byte{0});
    };

    constexpr std::uint32_t opt_count = 3U;
    (void)append_zeros(sizeof(Xex2RawHeader) + (opt_count * sizeof(Xex2RawOptHeader)));
    std::vector<Xex2OptHeader> opts;
    align_hdr(4U);
    const auto fmt_off = static_cast<std::uint32_t>(hdr.size());
    (void)append_zeros(8U);
    StoreBigEndian<std::uint32_t>(hdr.data() + fmt_off + 0U, 8U);
    StoreBigEndian<std::uint16_t>(hdr.data() + fmt_off + 4U,
                                  static_cast<std::uint16_t>(Xex2EncryptionType::kNotEncrypted));
    StoreBigEndian<std::uint16_t>(hdr.data() + fmt_off + 6U,
                                  static_cast<std::uint16_t>(Xex2CompressionType::kNone));
    opts.push_back(
        {.key = static_cast<std::uint32_t>(Xex2OptHeaderKey::kBaseFileFormat), .value = fmt_off});
    opts.push_back({.key = static_cast<std::uint32_t>(Xex2OptHeaderKey::kEntryPoint),
                    .value = base_addr + 0x1000U});
    opts.push_back({.key = static_cast<std::uint32_t>(Xex2OptHeaderKey::kImageBaseAddress),
                    .value = base_addr});

    align_hdr(16U);
    const auto sec_off = static_cast<std::uint32_t>(hdr.size());
    (void)append_zeros(sizeof(Xex2RawSecurityInfo) + (4U * sizeof(Xex2RawPageDescriptor)));
    StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x000U, sizeof(Xex2RawSecurityInfo));
    StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x004U, image_size);
    StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x10CU,
                                  static_cast<std::uint32_t>(Xex2ImageFlags::kPageSize4KB));
    StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x110U, base_addr);
    StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x180U, 4U);  // 4 page descriptors
    // Page 0: RO (info=3), Page 1: RX (info=1), Page 2: RO (info=3), Page 3: RW (info=2)
    const std::array<std::uint32_t, 4> pds = {(1U << 4U) | 3U, (1U << 4U) | 1U, (1U << 4U) | 3U,
                                              (1U << 4U) | 2U};
    for (std::size_t i = 0U; i < pds.size(); ++i) {
      StoreBigEndian<std::uint32_t>(
          hdr.data() + sec_off + sizeof(Xex2RawSecurityInfo) + (i * sizeof(Xex2RawPageDescriptor)),
          pds[i]);
    }

    align_hdr(0x100U);
    const auto pe_data_offset = static_cast<std::uint32_t>(hdr.size());
    StoreBigEndian<std::uint32_t>(hdr.data() + 0x00U, kXex2Magic);
    StoreBigEndian<std::uint32_t>(hdr.data() + 0x04U,
                                  static_cast<std::uint32_t>(Xex2ModuleFlags::kTitle));
    StoreBigEndian<std::uint32_t>(hdr.data() + 0x08U, pe_data_offset);
    StoreBigEndian<std::uint32_t>(hdr.data() + 0x10U, sec_off);
    StoreBigEndian<std::uint32_t>(hdr.data() + 0x14U, opt_count);
    for (std::size_t i = 0U; i < opts.size(); ++i) {
      const std::size_t off = sizeof(Xex2RawHeader) + (i * sizeof(Xex2RawOptHeader));
      StoreBigEndian<std::uint32_t>(hdr.data() + off + 0U, opts[i].key);
      StoreBigEndian<std::uint32_t>(hdr.data() + off + 4U, opts[i].value);
    }
    hdr.insert(hdr.end(), pe.begin(), pe.end());

    XexModule mod;
    const auto load_res = mod.LoadFromBuffer("pd_test.xex", hdr, &fx.mem, XexKeyRing{});
    REQUIRE(load_res.ok());
    const auto ro_entry = fx.mem.shadow_page_table().LoadAddress(base_addr + 0x2000U);
    const auto rw_entry = fx.mem.shadow_page_table().LoadAddress(base_addr + 0x3000U);
    CHECK(ro_entry.Access() != xello::memory::PageAccess::kNoAccess);
    CHECK_FALSE(ro_entry.IsWritable());
    CHECK(rw_entry.Access() != xello::memory::PageAccess::kNoAccess);
    CHECK(rw_entry.IsWritable());
    fx.mem.Write<std::uint32_t>(base_addr + 0x3000U, 0x12345678U);
    CHECK(fx.mem.Read<std::uint32_t>(base_addr + 0x3000U) == 0x12345678U);
  }

  // 3. XexLoadImage invokes DllMain(handle, DLL_PROCESS_ATTACH=1, 0) strictly once per newly
  //    loaded non-main executable XEX2 DLL (Forza Motorsport 4 XMediaFacade_default.xex fix).
  {
    using xello::base::StoreBigEndian;

    XboxkrnlFixture fx(/*init_backend=*/true);
    const std::uint32_t log_va = fx.scratch + 0x100U;
    fx.mem.ZeroGuest(log_va, 0x40U);

    constexpr std::uint32_t dll_base = 0x82600000U;
    auto dll_bytes = BuildMinimalTestXex2(dll_base, 0x4D530910U, /*with_export=*/true);
    // Locate PE offset from XEX header (+0x08) and emit DllMain at PE RVA 0x1000:
    //   r8 = log_va; stw r3, 0(r8); stw r4, 4(r8); stw r5, 8(r8);
    //   lwz r9, 12(r8); addi r9, r9, 1; stw r9, 12(r8); li r3, 1; blr
    const auto pe_off = xello::base::LoadBigEndian<std::uint32_t>(dll_bytes.data() + 8U);
    const std::array<std::uint32_t, 10> dll_main_code = {
        PpcAddis(8U, 0U, static_cast<std::int16_t>(log_va >> 16U)),
        PpcOri(8U, 8U, static_cast<std::uint16_t>(log_va & 0xFFFFU)),
        PpcStw(3U, 8U, 0),
        PpcStw(4U, 8U, 4),
        PpcStw(5U, 8U, 8),
        PpcLwz(9U, 8U, 12),
        PpcAddi(9U, 9U, 1),
        PpcStw(9U, 8U, 12),
        PpcAddi(3U, 0U, 1),
        ppc_blr,
    };
    for (std::size_t i = 0U; i < dll_main_code.size(); ++i) {
      StoreBigEndian<std::uint32_t>(dll_bytes.data() + pe_off + 0x1000U + (i * 4U),
                                    dll_main_code[i]);
    }

    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "xello_s7_dllmain_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    {
      std::ofstream out(tmp_dir / "helper_media.xex", std::ios::binary);
      out.write(reinterpret_cast<const char*>(dll_bytes.data()),
                static_cast<std::streamsize>(dll_bytes.size()));
    }
    auto dev = std::make_unique<xello::vfs::HostPathDevice>("\\Device\\Cdrom0", tmp_dir);
    REQUIRE(dev->Mount() == xello::vfs::VfsStatus::kSuccess);
    fx.vfs.MountDevice(std::move(dev));
    fx.vfs.RegisterSymbolicLink("game:", "\\Device\\Cdrom0");

    const std::uint32_t name_va = fx.scratch + 0x200U;
    const std::uint32_t handle_va = fx.scratch + 0x280U;
    (void)WriteGuestString(fx.mem, name_va, "game:\\helper_media.xex", 64U);

    std::atomic<std::uint32_t> load_handle{0U};
    auto loader_thr = MakeObject<XHostThread>(
        &fx.ks, "test-xex-dllmain", [&](XHostThread& /*self*/) -> std::uint32_t {
          auto ctx = fx.MakeCtx({name_va, 0x8U, 0U, handle_va});
          XexLoadImage(fx.ks, ctx);
          REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
          const auto h1 = fx.mem.Read<std::uint32_t>(handle_va);
          load_handle.store(h1, std::memory_order_release);

          // Second XexLoadImage on the same DLL must NOT double-invoke DllMain!
          ctx = fx.MakeCtx({name_va, 0x8U, 0U, handle_va});
          XexLoadImage(fx.ks, ctx);
          CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
          CHECK(fx.mem.Read<std::uint32_t>(handle_va) == h1);
          return 0U;
        });
    REQUIRE(loader_thr->Create(/*register_in_kernel=*/true));
    loader_thr->Join();

    CHECK(load_handle.load(std::memory_order_acquire) != 0U);
    CHECK(fx.mem.Read<std::uint32_t>(log_va + 0U) == load_handle.load(std::memory_order_acquire));
    CHECK(fx.mem.Read<std::uint32_t>(log_va + 4U) == 1U);   // DLL_PROCESS_ATTACH
    CHECK(fx.mem.Read<std::uint32_t>(log_va + 8U) == 0U);   // lpReserved
    CHECK(fx.mem.Read<std::uint32_t>(log_va + 12U) == 1U);  // Invoked strictly once!
    std::filesystem::remove_all(tmp_dir, ec);
  }

  // 4. Clean-room XeCrypt RSA-512 / PKCS#1 v1.5 suite (@354, @355, @365, @368).
  {
    XboxkrnlFixture fx;
    const std::array<std::uint8_t, 20> digest = {0x5DU, 0x2DU, 0xD6U, 0x41U, 0xCDU, 0xB0U, 0x29U,
                                                 0xF8U, 0xD1U, 0xF1U, 0x6BU, 0xDBU, 0x81U, 0x17U,
                                                 0x68U, 0xCBU, 0x60U, 0x82U, 0x1DU, 0x7EU};
    const std::array<std::uint64_t, 8> mod_qws = {
        0x94E29822779BD60DULL, 0x1700CF3C59467589ULL, 0x0E24AB940F48B1D0ULL, 0x8D1D8A6032A6CE4BULL,
        0x1A26040B6E4581BBULL, 0x3D94FB3FB21C062AULL, 0xD8D21E18A6824B11ULL, 0xAF979CA099C591D6ULL};
    const std::array<std::uint8_t, 64> sig_le = {
        0x0EU, 0x8FU, 0xA1U, 0x9BU, 0xFAU, 0x02U, 0xF8U, 0x40U, 0xDFU, 0xE3U, 0x77U, 0x3BU, 0x41U,
        0x17U, 0x98U, 0xE8U, 0xE6U, 0xB1U, 0xA8U, 0xFDU, 0x3AU, 0xD2U, 0x01U, 0x33U, 0x41U, 0xB6U,
        0x32U, 0xA7U, 0x89U, 0x52U, 0xD6U, 0x3DU, 0xCEU, 0x7AU, 0xB3U, 0x63U, 0xAFU, 0x4CU, 0x4BU,
        0x20U, 0x73U, 0x64U, 0xCDU, 0x10U, 0xE0U, 0xB0U, 0x19U, 0x0AU, 0x9EU, 0x53U, 0x7EU, 0x8DU,
        0xF9U, 0x15U, 0x02U, 0xA9U, 0xD2U, 0x0DU, 0xF9U, 0xC8U, 0x60U, 0xBCU, 0x81U, 0x66U};

    const std::uint32_t hash_va = fx.scratch + 0x400U;
    const std::uint32_t sig_va = fx.scratch + 0x440U;
    const std::uint32_t rsa_va = fx.scratch + 0x500U;
    const std::uint32_t fmt_va = fx.scratch + 0x600U;

    fx.mem.CopyToGuest(hash_va, digest.data(), digest.size());
    fx.mem.CopyToGuest(sig_va, sig_le.data(), sig_le.size());
    fx.mem.Write<std::uint32_t>(rsa_va + 0U, 8U);        // cqw = 8 (512-bit)
    fx.mem.Write<std::uint32_t>(rsa_va + 4U, 0x10001U);  // e = 65537
    fx.mem.Write<std::uint64_t>(rsa_va + 8U, 0ULL);
    for (std::uint32_t i = 0U; i < 8U; ++i) {
      fx.mem.Write<std::uint64_t>(rsa_va + 16U + (i * 8U), mod_qws[i]);
    }

    // Exact Xbox 360 verification pipeline: Swap -> RsaPubCrypt -> Swap -> Pkcs1Verify.
    auto ctx = fx.MakeCtx({sig_va, sig_va, 8U});
    XeCryptBnQw_SwapDwQwLeBe(fx.ks, ctx);
    ctx = fx.MakeCtx({sig_va, sig_va, rsa_va});
    XeCryptBnQwNeRsaPubCrypt(fx.ks, ctx);
    REQUIRE(ctx.r[3] == 1ULL);
    ctx = fx.MakeCtx({sig_va, sig_va, 8U});
    XeCryptBnQw_SwapDwQwLeBe(fx.ks, ctx);
    ctx = fx.MakeCtx({hash_va, sig_va, 64U});
    XeCryptBnDwLePkcs1Verify(fx.ks, ctx);
    CHECK(ctx.r[3] == 1ULL);

    // Flipping a single bit in the decrypted PKCS#1 block must fail verification.
    fx.mem.Write<std::uint8_t>(
        sig_va, static_cast<std::uint8_t>(fx.mem.Read<std::uint8_t>(sig_va) ^ 0x01U));
    ctx = fx.MakeCtx({hash_va, sig_va, 64U});
    XeCryptBnDwLePkcs1Verify(fx.ks, ctx);
    CHECK(ctx.r[3] == 0ULL);

    // XeCryptBnDwLePkcs1Format round-trips cleanly across types 0, 1, and 2.
    for (const std::uint32_t fmt_type : {0U, 1U, 2U}) {
      ctx = fx.MakeCtx({hash_va, fmt_type, fmt_va, 64U});
      XeCryptBnDwLePkcs1Format(fx.ks, ctx);
      ctx = fx.MakeCtx({hash_va, fmt_va, 64U});
      XeCryptBnDwLePkcs1Verify(fx.ks, ctx);
      CHECK(ctx.r[3] == 1ULL);
    }

    // Input >= modulus and even modulus must cleanly return FALSE (0).
    for (std::uint32_t i = 0U; i < 8U; ++i) {
      fx.mem.Write<std::uint64_t>(sig_va + (i * 8U), mod_qws[i]);
    }
    ctx = fx.MakeCtx({sig_va, sig_va, rsa_va});
    XeCryptBnQwNeRsaPubCrypt(fx.ks, ctx);
    CHECK(ctx.r[3] == 0ULL);

    fx.mem.Write<std::uint64_t>(rsa_va + 16U, mod_qws[0] & ~1ULL);  // even modulus
    fx.mem.Write<std::uint64_t>(sig_va, 1ULL);
    for (std::uint32_t i = 1U; i < 8U; ++i) {
      fx.mem.Write<std::uint64_t>(sig_va + (i * 8U), 0ULL);
    }
    ctx = fx.MakeCtx({sig_va, sig_va, rsa_va});
    XeCryptBnQwNeRsaPubCrypt(fx.ks, ctx);
    CHECK(ctx.r[3] == 0ULL);
  }
}

TEST_CASE(
    "Sprint 7 Audit-Fold: S6-KRN-01/02/03/05 (RO IO guards, PKTHREAD CS owner, WaitMode APC/IOCP, "
    "thread reaping) and S6-CPU-01 (live JIT RtlUnwind)",
    "[kernel][xboxkrnl][sprint7][audit]") {
  // 1. [S6-KRN-01] Read-only destination & IO_STATUS_BLOCK guards + NtReadFileScatter rejection.
  {
    XboxkrnlFixture fx;
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "xello_s7_krn01_io_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    {
      std::ofstream out(tmp_dir / "sample.bin", std::ios::binary);
      const std::string payload(4096U, 'X');
      out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    }
    auto dev = std::make_unique<xello::vfs::HostPathDevice>("\\Device\\Cdrom0", tmp_dir);
    REQUIRE(dev->Mount() == xello::vfs::VfsStatus::kSuccess);
    fx.vfs.MountDevice(std::move(dev));
    fx.vfs.RegisterSymbolicLink("game:", "\\Device\\Cdrom0");

    const std::uint32_t ro_page =
        fx.mem.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
    const std::uint32_t rw_page =
        fx.mem.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
    REQUIRE(ro_page != 0U);
    REQUIRE(rw_page != 0U);
    fx.mem.ZeroGuest(ro_page, 0x1000U);
    REQUIRE(fx.mem.Protect(ro_page, 0x1000U, xello::memory::PageAccess::kReadOnly));

    const std::uint32_t handle_va = fx.scratch + 0x00U;
    const std::uint32_t iosb_va = fx.scratch + 0x10U;
    const std::uint32_t ansi_va = fx.scratch + 0x40U;
    const std::uint32_t str_va = fx.scratch + 0x60U;
    const std::uint32_t attr_va = fx.scratch + 0x100U;
    (void)fx.WriteAnsiString(ansi_va, str_va, "game:\\sample.bin");
    (void)fx.WriteObjectAttr(attr_va, ansi_va);

    auto ctx = fx.MakeCtx({handle_va, 0x80100080U, attr_va, iosb_va, 0U, 0U, 1U, 1U, 0x20U});
    NtCreateFile(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    const auto file_h = fx.mem.Read<std::uint32_t>(handle_va);

    // NtReadFile into read-only destination must return STATUS_INVALID_PARAMETER without faulting.
    ctx = fx.MakeCtx({file_h, 0U, 0U, 0U, iosb_va, ro_page, 64U, 0U});
    NtReadFile(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);

    // NtReadFile with read-only IO_STATUS_BLOCK must not SIGBUS/fault.
    ctx = fx.MakeCtx({file_h, 0U, 0U, 0U, ro_page, rw_page, 64U, 0U});
    NtReadFile(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    CHECK(fx.mem.Read<std::uint8_t>(rw_page) == static_cast<std::uint8_t>('X'));

    // NtReadFileScatter with a read-only segment must return STATUS_INVALID_PARAMETER.
    const std::uint32_t segs_va = fx.scratch + 0x200U;
    fx.mem.Write<std::uint32_t>(segs_va + 0U, ro_page);
    fx.mem.Write<std::uint32_t>(segs_va + 4U, 0U);
    ctx = fx.MakeCtx({file_h, 0U, 0U, 0U, iosb_va, segs_va, 0x1000U, 0U});
    NtReadFileScatter(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);

    // [S6-KRN-03] IOCP: apc_context==0 suppresses packet; INVALID_HANDLE_VALUE does NOT suppress;
    // real event_handle | 1 suppresses packet!
    const std::uint32_t iocp_h_va = fx.scratch + 0x240U;
    ctx = fx.MakeCtx({iocp_h_va, 0x1F0003U, 0U, 1U});
    NtCreateIoCompletion(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    const auto iocp_h = fx.mem.Read<std::uint32_t>(iocp_h_va);

    // Associate file_h with iocp_h via FileCompletionInformation (class 30).
    const std::uint32_t comp_info_va = fx.scratch + 0x260U;
    fx.mem.Write<std::uint32_t>(comp_info_va + 0U, iocp_h);
    fx.mem.Write<std::uint32_t>(comp_info_va + 4U, 0x11223344U);  // key_context
    ctx = fx.MakeCtx({file_h, iosb_va, comp_info_va, 8U, 30U});
    NtSetInformationFile(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

    const std::uint32_t key_out = fx.scratch + 0x280U;
    const std::uint32_t apc_out = fx.scratch + 0x284U;
    const std::uint32_t zero_to = fx.scratch + 0x290U;
    fx.mem.Write<std::int64_t>(zero_to, 0LL);

    // (a) apc_context == 0 -> suppressed!
    ctx = fx.MakeCtx({file_h, 0U, 0U, 0U, iosb_va, rw_page, 32U, 0U});
    NtReadFile(fx.ks, ctx);
    ctx = fx.MakeCtx({iocp_h, key_out, apc_out, iosb_va, zero_to});
    NtRemoveIoCompletion(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_timeout);

    // (b) apc_context != 0 + event_handle == INVALID_HANDLE_VALUE (0xFFFFFFFF) -> MUST deliver!
    ctx = fx.MakeCtx({file_h, x_invalid_handle_value, 0U, 0x55667788U, iosb_va, rw_page, 32U, 0U});
    NtReadFile(fx.ks, ctx);
    ctx = fx.MakeCtx({iocp_h, key_out, apc_out, iosb_va, zero_to});
    NtRemoveIoCompletion(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    CHECK(fx.mem.Read<std::uint32_t>(key_out) == 0x11223344U);
    CHECK(fx.mem.Read<std::uint32_t>(apc_out) == 0x55667788U);

    // (c) apc_context != 0 + (real_event_handle | 1) -> suppressed!
    const std::uint32_t ev_h_va = fx.scratch + 0x2A0U;
    ctx = fx.MakeCtx({ev_h_va, 0U, 1U, 0U});
    NtCreateEvent(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    const auto ev_h = fx.mem.Read<std::uint32_t>(ev_h_va);
    ctx = fx.MakeCtx({file_h, ev_h | 1U, 0U, 0x99AABBCCU, iosb_va, rw_page, 32U, 0U});
    NtReadFile(fx.ks, ctx);
    ctx = fx.MakeCtx({iocp_h, key_out, apc_out, iosb_va, zero_to});
    NtRemoveIoCompletion(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_timeout);

    // Closing file handle cleans up cleanly; title termination aborts subsequent I/O cleanly.
    ctx = fx.MakeCtx({file_h});
    NtClose(fx.ks, ctx);
    ctx = fx.MakeCtx({ev_h});
    NtClose(fx.ks, ctx);
    ctx = fx.MakeCtx({iocp_h});
    NtClose(fx.ks, ctx);
    fx.ks.RequestTitleTermination(0U);
    (void)fx.mem.Deallocate(ro_page);
    (void)fx.mem.Deallocate(rw_page);
    std::filesystem::remove_all(tmp_dir, ec);
  }

  // 2. [S6-KRN-02] PKTHREAD OwningThread + [S6-KRN-03] WaitMode=0 UserMode APC suppression +
  //    [S6-KRN-05] detached & closed ExCreateThread guest resource reaping +
  //    [S6-CPU-01] live MAP_JIT RtlUnwind across bl chain.
  {
    XboxkrnlFixture fx(/*init_backend=*/true);
    const std::uint32_t code_va =
        fx.mem.AllocateVirtual(0x2000U, 0x1000U, xello::memory::PageAccess::kExecuteReadWrite);
    REQUIRE(code_va != 0U);

    // (A) [S6-KRN-02] & [S6-KRN-03] WaitMode APC gating + UserMode PIO_APC_ROUTINE on live
    //     XHostThread (exact MT Framework ReadFileEx + SleepEx(INFINITE, TRUE) contract).
    const std::filesystem::path apc_io_dir =
        std::filesystem::temp_directory_path() / "xello_s7_pio_apc_test";
    std::error_code apc_io_ec;
    std::filesystem::remove_all(apc_io_dir, apc_io_ec);
    std::filesystem::create_directories(apc_io_dir, apc_io_ec);
    {
      std::ofstream out(apc_io_dir / "async.bin", std::ios::binary);
      const std::string payload(256U, 'A');
      out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    }
    auto apc_io_dev = std::make_unique<xello::vfs::HostPathDevice>("\\Device\\Cdrom0", apc_io_dir);
    REQUIRE(apc_io_dev->Mount() == xello::vfs::VfsStatus::kSuccess);
    fx.vfs.MountDevice(std::move(apc_io_dev));
    fx.vfs.RegisterSymbolicLink("game:", "\\Device\\Cdrom0");

    const std::uint32_t apc_count_va = fx.scratch + 0x300U;
    fx.mem.ZeroGuest(apc_count_va, 16U);
    const std::uint32_t apc_fn_va = code_va + 0x000U;
    // Records r3 (apc_context) -> +4, r4 (io_status_ptr) -> +8, and increments counter at +0.
    const std::array<std::uint32_t, 8> apc_prog = {
        PpcAddis(8U, 0U, static_cast<std::int16_t>(apc_count_va >> 16U)),
        PpcOri(8U, 8U, static_cast<std::uint16_t>(apc_count_va & 0xFFFFU)),
        PpcStw(3U, 8U, 4),
        PpcStw(4U, 8U, 8),
        PpcLwz(9U, 8U, 0),
        PpcAddi(9U, 9U, 1),
        PpcStw(9U, 8U, 0),
        ppc_blr,
    };
    WriteGuestWords(fx.mem, apc_fn_va, apc_prog);

    auto apc_cs_thr = MakeObject<XHostThread>(
        &fx.ks, "test-krn02-krn03", [&](XHostThread& self) -> std::uint32_t {
          // [S6-KRN-02]: OwningThread == self.kthread_guest_addr() across Enter/TryEnter/Leave.
          const std::uint32_t cs_va = fx.scratch + 0x340U;
          auto ctx = fx.MakeCtx({cs_va});
          RtlInitializeCriticalSection(fx.ks, ctx);
          ctx = fx.MakeCtx({cs_va});
          RtlTryEnterCriticalSection(fx.ks, ctx);
          CHECK(ctx.r[3] == 1ULL);
          CHECK(fx.mem.Read<std::uint32_t>(cs_va +
                                           offsetof(GuestRtlCriticalSection, owning_thread)) ==
                self.kthread_guest_addr());
          ctx = fx.MakeCtx({cs_va});
          RtlEnterCriticalSection(fx.ks, ctx);
          CHECK(fx.mem.Read<std::uint32_t>(
                    cs_va + offsetof(GuestRtlCriticalSection, recursion_count)) == 2U);
          CHECK(fx.mem.Read<std::uint32_t>(cs_va +
                                           offsetof(GuestRtlCriticalSection, owning_thread)) ==
                self.kthread_guest_addr());
          ctx = fx.MakeCtx({cs_va});
          RtlLeaveCriticalSection(fx.ks, ctx);
          ctx = fx.MakeCtx({cs_va});
          RtlLeaveCriticalSection(fx.ks, ctx);
          CHECK(fx.mem.Read<std::uint32_t>(cs_va +
                                           offsetof(GuestRtlCriticalSection, owning_thread)) == 0U);

          // [S6-KRN-03]: UserMode APC (apc_mode=1) MUST be suppressed when WaitMode=0 (KernelMode)
          // even with alertable=1, and MUST fire when WaitMode=1 (UserMode) with alertable=1!
          const std::uint32_t uapc_va = fx.scratch + 0x380U;
          const std::uint32_t zero_to = fx.scratch + 0x3C0U;
          fx.mem.Write<std::int64_t>(zero_to, 0LL);

          ctx = fx.MakeCtx({uapc_va, self.kthread_guest_addr(), 0U, 0U, apc_fn_va, 1U, 0U});
          KeInitializeApc(fx.ks, ctx);
          ctx = fx.MakeCtx({uapc_va, 0U, 0U, 0U});
          KeInsertQueueApc(fx.ks, ctx);
          REQUIRE(ctx.r[3] == 1ULL);

          // KernelMode (wait_mode=0) alertable delay -> MUST NOT deliver UserMode APC.
          ctx = fx.MakeCtx({0U /*KernelMode*/, 1U /*alertable*/, zero_to});
          KeDelayExecutionThread(fx.ks, ctx);
          CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
          CHECK(fx.mem.Read<std::uint32_t>(apc_count_va) == 0U);

          // KernelMode (wait_mode=0) alertable KeWaitForSingleObject -> MUST NOT deliver.
          const std::uint32_t ev_va = fx.scratch + 0x3E0U;
          ctx = fx.MakeCtx({ev_va, 1U, 0U});
          KeInitializeEvent(fx.ks, ctx);
          ctx = fx.MakeCtx({ev_va, 0U, 0U /*KernelMode*/, 1U /*alertable*/, zero_to});
          KeWaitForSingleObject(fx.ks, ctx);
          CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_timeout);
          CHECK(fx.mem.Read<std::uint32_t>(apc_count_va) == 0U);

          // UserMode (wait_mode=1) alertable delay -> MUST deliver UserMode APC!
          ctx = fx.MakeCtx({1U /*UserMode*/, 1U /*alertable*/, zero_to});
          KeDelayExecutionThread(fx.ks, ctx);
          CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_user_apc);
          CHECK(fx.mem.Read<std::uint32_t>(apc_count_va) == 1U);

          // Authentic NT / Xbox 360 (`IopCompleteRequest`): NtReadFile `PIO_APC_ROUTINE` queues
          // as a UserMode APC (`apc_mode = 1U`) so it NEVER fires inside non-alertable or
          // KernelMode waits, and wakes `SleepEx(INFINITE, TRUE)` (`KeDelayExecutionThread(1, 1,
          // INT64_MIN)`) immediately with `STATUS_USER_APC` (`0x000000C0` = WAIT_IO_COMPLETION)!
          const std::uint32_t fh_va = fx.scratch + 0x500U;
          const std::uint32_t iosb_va = fx.scratch + 0x510U;
          const std::uint32_t ansi_va = fx.scratch + 0x520U;
          const std::uint32_t str_va = fx.scratch + 0x540U;
          const std::uint32_t attr_va = fx.scratch + 0x580U;
          const std::uint32_t read_buf_va = fx.scratch + 0x600U;
          const std::uint32_t inf_to_va = fx.scratch + 0x5C0U;
          (void)fx.WriteAnsiString(ansi_va, str_va, "game:\\async.bin");
          (void)fx.WriteObjectAttr(attr_va, ansi_va);
          fx.mem.Write<std::uint64_t>(inf_to_va, 0x8000000000000000ULL);  // INT64_MIN (INFINITE)

          // Open asynchronously (create_options = 0 -> no FILE_SYNCHRONOUS_IO_NONALERT).
          fx.mem.Write<std::uint32_t>(iosb_va + 0U, 0xFFFFFFFFU);
          fx.mem.Write<std::uint32_t>(iosb_va + 4U, 0U);
          ctx = fx.MakeCtx({fh_va, 0x80100080U, attr_va, iosb_va, 0U, 0U, 1U, 1U, 0U});
          NtCreateFile(fx.ks, ctx);
          REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
          const auto async_fh = fx.mem.Read<std::uint32_t>(fh_va);

          fx.mem.Write<std::uint32_t>(iosb_va + 0U, 0xFFFFFFFFU);
          fx.mem.Write<std::uint32_t>(iosb_va + 4U, 0U);
          constexpr std::uint32_t k_apc_ctx = 0xCAFE55AAU;
          ctx = fx.MakeCtx({async_fh, 0U, apc_fn_va, k_apc_ctx, iosb_va, read_buf_va, 64U, 0U});
          NtReadFile(fx.ks, ctx);
          CHECK((static_cast<std::uint32_t>(ctx.r[3]) == x_status_pending ||
                 static_cast<std::uint32_t>(ctx.r[3]) == x_status_success));

          // Wait until background I/O worker finishes writing IO_STATUS_BLOCK (`STATUS_SUCCESS`)
          // and completes `EnqueueApc` right after `WriteGuestIoStatus`.
          for (int spin = 0; spin < 500; ++spin) {
            if (fx.mem.Read<std::uint32_t>(iosb_va) == x_status_success &&
                fx.mem.Read<std::uint32_t>(iosb_va + 4U) == 64U) {
              break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
          CHECK(fx.mem.Read<std::uint32_t>(iosb_va) == x_status_success);
          CHECK(fx.mem.Read<std::uint32_t>(iosb_va + 4U) == 64U);
          CHECK(fx.mem.Read<std::uint8_t>(read_buf_va) == static_cast<std::uint8_t>('A'));

          // Non-alertable UserMode wait MUST NOT fire PIO_APC_ROUTINE.
          ctx = fx.MakeCtx({1U /*UserMode*/, 0U /*non-alertable*/, zero_to});
          KeDelayExecutionThread(fx.ks, ctx);
          CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
          CHECK(fx.mem.Read<std::uint32_t>(apc_count_va) == 1U);

          // Alertable KernelMode delay & wait MUST NOT fire UserMode PIO_APC_ROUTINE.
          ctx = fx.MakeCtx({0U /*KernelMode*/, 1U /*alertable*/, zero_to});
          KeDelayExecutionThread(fx.ks, ctx);
          CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
          CHECK(fx.mem.Read<std::uint32_t>(apc_count_va) == 1U);
          ctx = fx.MakeCtx({ev_va, 0U, 0U /*KernelMode*/, 1U /*alertable*/, zero_to});
          KeWaitForSingleObject(fx.ks, ctx);
          CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_timeout);
          CHECK(fx.mem.Read<std::uint32_t>(apc_count_va) == 1U);

          // Alertable UserMode SleepEx(INFINITE, TRUE) MUST wake immediately with STATUS_USER_APC!
          ctx = fx.MakeCtx({1U /*UserMode*/, 1U /*alertable*/, inf_to_va});
          KeDelayExecutionThread(fx.ks, ctx);
          CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_user_apc);
          CHECK(fx.mem.Read<std::uint32_t>(apc_count_va + 0U) == 2U);
          CHECK(fx.mem.Read<std::uint32_t>(apc_count_va + 4U) == k_apc_ctx);
          CHECK(fx.mem.Read<std::uint32_t>(apc_count_va + 8U) == iosb_va);

          ctx = fx.MakeCtx({async_fh});
          NtClose(fx.ks, ctx);
          return 0U;
        });
    REQUIRE(apc_cs_thr->Create(/*register_in_kernel=*/true));
    apc_cs_thr->Join();
    fx.ks.UnregisterThread(apc_cs_thr->thread_id());
    std::filesystem::remove_all(apc_io_dir, apc_io_ec);

    // (B) [S6-KRN-05] Detached (handle_ptr == 0) & closed-handle ExCreateThread reaping.
    const std::uint32_t exit_entry_va = code_va + 0x100U;
    const std::array<std::uint32_t, 2> exit_prog = {PpcAddi(3U, 0U, 0), ppc_blr};
    WriteGuestWords(fx.mem, exit_entry_va, exit_prog);

    const std::size_t baseline_threads = fx.ks.RegisteredThreadCount();
    const std::uint32_t handle_out_va = fx.scratch + 0x420U;
    const std::uint32_t tid_out_va = fx.scratch + 0x424U;
    for (int i = 0; i < 4; ++i) {
      // Detached spawn (handle_ptr == 0): must NOT leak a handle or guest resources.
      auto ctx = fx.MakeCtx({0U, 0x10000U, tid_out_va, 0U, exit_entry_va, 0U, 0U});
      ExCreateThread(fx.ks, ctx);
      REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

      // Handle-returned spawn immediately closed via NtClose: must reap once exited.
      ctx = fx.MakeCtx({handle_out_va, 0x10000U, tid_out_va, 0U, exit_entry_va, 0U, 0U});
      ExCreateThread(fx.ks, ctx);
      REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
      const auto th = fx.mem.Read<std::uint32_t>(handle_out_va);
      REQUIRE(th != 0U);
      ctx = fx.MakeCtx({th});
      NtClose(fx.ks, ctx);
      CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    }

    for (int spin = 0; spin < 500 && fx.ks.RegisteredThreadCount() > baseline_threads; ++spin) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(fx.ks.RegisteredThreadCount() == baseline_threads);

    // (C) [S6-CPU-01] Live MAP_JIT E2E RtlUnwind across 3-level call chain:
    //   outer -> bl middle -> bl inner -> bl RtlUnwind(target_frame=outer_sp,
    //                                                  target_ip=outer_resume, 0, 0x5E77CAFE)
    const std::uint32_t rtl_unwind_thunk =
        fx.ks.hle_dispatcher().FindThunkAddress("xboxkrnl.exe", 0x0147U);
    REQUIRE(rtl_unwind_thunk != 0U);

    constexpr auto ppc_bl = [](std::uint32_t from_pc, std::uint32_t target_pc) -> std::uint32_t {
      const auto disp = static_cast<std::int32_t>(target_pc - from_pc);
      return (18U << 26U) | (static_cast<std::uint32_t>(disp) & 0x03FFFFFCU) | 1U;
    };
    constexpr std::uint32_t ppc_mflr_r12 = 0x7D8802A6U;
    constexpr std::uint32_t ppc_mtlr_r12 = 0x7D8803A6U;
    constexpr auto ppc_stwu = [](std::uint32_t rs, std::uint32_t ra,
                                 std::int16_t d) -> std::uint32_t {
      return (37U << 26U) | (rs << 21U) | (ra << 16U) | static_cast<std::uint16_t>(d);
    };

    const std::uint32_t outer_va = code_va + 0x200U;
    const std::uint32_t middle_va = code_va + 0x280U;
    const std::uint32_t inner_va = code_va + 0x300U;
    const std::uint32_t outer_resume_pc = outer_va + (7U * 4U);

    // outer(): save lr, sp -= 0x40, r3 = r1 (target_frame), r4 = outer_resume_pc (target_ip),
    //          bl middle; <outer_resume_pc>: sp += 0x40, restore lr, blr (returns r3!)
    const std::array<std::uint32_t, 11> outer_final = {
        ppc_mflr_r12,
        PpcStw(12U, 1U, -8),
        ppc_stwu(1U, 1U, -0x40),
        PpcAddi(3U, 1U, 0),
        PpcAddis(4U, 0U, static_cast<std::int16_t>(outer_resume_pc >> 16U)),
        PpcOri(4U, 4U, static_cast<std::uint16_t>(outer_resume_pc & 0xFFFFU)),
        ppc_bl(outer_va + (6U * 4U), middle_va),
        PpcAddi(1U, 1U, 0x40),
        PpcLwz(12U, 1U, -8),
        ppc_mtlr_r12,
        ppc_blr,
    };
    WriteGuestWords(fx.mem, outer_va, outer_final);

    // middle(r3=target_frame, r4=target_ip): bl inner; li r3, 0x0BAD (must be SKIPPED!); blr
    const std::array<std::uint32_t, 9> middle_prog = {
        ppc_mflr_r12,
        PpcStw(12U, 1U, -8),
        ppc_stwu(1U, 1U, -0x40),
        ppc_bl(middle_va + (3U * 4U), inner_va),
        PpcAddi(3U, 0U, 0x0BAD),  // MUST NOT EXECUTE after RtlUnwind!
        PpcAddi(1U, 1U, 0x40),
        PpcLwz(12U, 1U, -8),
        ppc_mtlr_r12,
        ppc_blr,
    };
    WriteGuestWords(fx.mem, middle_va, middle_prog);

    // inner(r3=target_frame, r4=target_ip): r5 = 0, r6 = 0x5E77CAFE,
    //   mtctr rtl_unwind_thunk; bctrl; li r3, 0x0BEE (must be SKIPPED!)
    constexpr std::uint32_t ppc_mtctr_r12 = 0x7D8903A6U;
    constexpr std::uint32_t ppc_bctrl = 0x4E800421U;
    const std::array<std::uint32_t, 15> inner_prog = {
        ppc_mflr_r12,
        PpcStw(12U, 1U, -8),
        ppc_stwu(1U, 1U, -0x40),
        PpcAddi(5U, 0U, 0),
        PpcAddis(6U, 0U, static_cast<std::int16_t>(0x5E77U)),
        PpcOri(6U, 6U, 0xCAFEU),
        PpcAddis(12U, 0U, static_cast<std::int16_t>(rtl_unwind_thunk >> 16U)),
        PpcOri(12U, 12U, static_cast<std::uint16_t>(rtl_unwind_thunk & 0xFFFFU)),
        ppc_mtctr_r12,
        ppc_bctrl,
        PpcAddi(3U, 0U, 0x0BEE),  // MUST NOT EXECUTE after RtlUnwind!
        PpcAddi(1U, 1U, 0x40),
        PpcLwz(12U, 1U, -8),
        ppc_mtlr_r12,
        ppc_blr,
    };
    WriteGuestWords(fx.mem, inner_va, inner_prog);

    std::atomic<std::uint32_t> unwind_result{0U};
    auto unwind_thr = MakeObject<XHostThread>(
        &fx.ks, "test-s6-cpu01-unwind", [&](XHostThread& self) -> std::uint32_t {
          const std::uint64_t ret = self.ExecuteGuestCallback(outer_va);
          unwind_result.store(static_cast<std::uint32_t>(ret), std::memory_order_release);
          return 0U;
        });
    REQUIRE(unwind_thr->Create(/*register_in_kernel=*/true));
    unwind_thr->Join();
    CHECK(unwind_result.load(std::memory_order_acquire) == 0x5E77CAFEU);

    (void)fx.mem.Deallocate(code_va);
  }
}

TEST_CASE(
    "Sprint 8: FileRenameInformation, NtWriteFile EOF, NT/DOS wildcards, and >2 GiB async I/O",
    "[kernel][xboxkrnl]") {
  XboxkrnlFixture fx(/*init_backend=*/false);
  const std::filesystem::path tmp_root =
      std::filesystem::temp_directory_path() / "xello_s8_io_contract_test";
  std::error_code ec;
  std::filesystem::remove_all(tmp_root, ec);
  std::filesystem::create_directories(tmp_root / "rw" / "sub", ec);
  std::filesystem::create_directories(tmp_root / "other", ec);
  std::filesystem::create_directories(tmp_root / "ro", ec);
  std::filesystem::create_directories(tmp_root / "wild", ec);

  {
    std::ofstream f(tmp_root / "ro" / "disc.bin", std::ios::binary);
    f << "DISC_RO";
  }
  for (const char* name : {"save01", "save01.dat", "save02.sav", "a.b.txt", "slot1.sav",
                           "slot12.sav", "readme", "foo.bar"}) {
    std::ofstream f(tmp_root / "wild" / name, std::ios::binary);
    f << name;
  }

  REQUIRE(fx.vfs.MountDevice(std::make_unique<xello::vfs::HostPathDevice>(
              R"(\Device\S8Rw)", tmp_root / "rw", /*read_only=*/false)) ==
          xello::vfs::VfsStatus::kSuccess);
  REQUIRE(fx.vfs.MountDevice(std::make_unique<xello::vfs::HostPathDevice>(
              R"(\Device\S8Other)", tmp_root / "other", /*read_only=*/false)) ==
          xello::vfs::VfsStatus::kSuccess);
  REQUIRE(fx.vfs.MountDevice(std::make_unique<xello::vfs::HostPathDevice>(
              R"(\Device\S8Ro)", tmp_root / "ro", /*read_only=*/true)) ==
          xello::vfs::VfsStatus::kSuccess);
  REQUIRE(fx.vfs.MountDevice(std::make_unique<xello::vfs::HostPathDevice>(
              R"(\Device\S8Wild)", tmp_root / "wild", /*read_only=*/true)) ==
          xello::vfs::VfsStatus::kSuccess);
  REQUIRE(fx.vfs.RegisterSymbolicLink("s8rw:", R"(\Device\S8Rw)"));
  REQUIRE(fx.vfs.RegisterSymbolicLink("s8other:", R"(\Device\S8Other)"));
  REQUIRE(fx.vfs.RegisterSymbolicLink("s8ro:", R"(\Device\S8Ro)"));
  REQUIRE(fx.vfs.RegisterSymbolicLink("s8wild:", R"(\Device\S8Wild)"));

  const std::uint32_t handle_va = fx.scratch + 0x000U;
  const std::uint32_t iosb_va = fx.scratch + 0x010U;
  const std::uint32_t ansi_va = fx.scratch + 0x020U;
  const std::uint32_t str_va = fx.scratch + 0x040U;
  const std::uint32_t attr_va = fx.scratch + 0x100U;
  const std::uint32_t info_va = fx.scratch + 0x140U;
  const std::uint32_t name_buf_va = fx.scratch + 0x180U;
  const std::uint32_t data_va = fx.scratch + 0x200U;
  const std::uint32_t offset_va = fx.scratch + 0x380U;

  const auto open_file = [&](std::string_view path, std::uint32_t access, std::uint32_t disp,
                             std::uint32_t opts) -> std::uint32_t {
    (void)fx.WriteAnsiString(ansi_va, str_va, path);
    (void)fx.WriteObjectAttr(attr_va, ansi_va);
    auto ctx = fx.MakeCtx({handle_va, access, attr_va, iosb_va, 0U, 0U, 3U, disp, opts});
    NtCreateFile(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    return fx.mem.Read<std::uint32_t>(handle_va);
  };

  // 1. NtSetInformationFile(FileRenameInformation = 10) with exact 16-byte GuestFileRenameInfo.
  {
    const std::uint32_t fh = open_file(R"(s8rw:\save.tmp)", x_generic_read | x_generic_write,
                                       x_file_overwrite_if, x_file_synchronous_io_nonalert);
    const std::uint32_t existing_h =
        open_file(R"(s8rw:\existing.sav)", x_generic_read | x_generic_write, x_file_overwrite_if,
                  x_file_synchronous_io_nonalert);

    const std::string src_payload = "SAVE_TMP_BODY";
    fx.mem.CopyToGuest(data_va, src_payload.data(), src_payload.size());
    auto ctx = fx.MakeCtx(
        {fh, 0U, 0U, 0U, iosb_va, data_va, static_cast<std::uint32_t>(src_payload.size()), 0U});
    NtWriteFile(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

    const std::string old_payload = "KEEP_OLD";
    fx.mem.CopyToGuest(data_va, old_payload.data(), old_payload.size());
    ctx = fx.MakeCtx({existing_h, 0U, 0U, 0U, iosb_va, data_va,
                      static_cast<std::uint32_t>(old_payload.size()), 0U});
    NtWriteFile(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    ctx = fx.MakeCtx({existing_h});
    NtClose(fx.ks, ctx);

    const auto call_rename =
        [&](std::uint32_t h, bool replace, std::uint32_t root_h, std::string_view new_name,
            std::uint32_t len_override = sizeof(GuestFileRenameInfo)) -> std::uint32_t {
      fx.mem.CopyToGuest(name_buf_va, new_name.data(), new_name.size());
      fx.mem.Write<std::uint8_t>(name_buf_va + static_cast<std::uint32_t>(new_name.size()), 0U);
      GuestFileRenameInfo ri{};
      ri.replace_if_exists = replace ? 1U : 0U;
      ri.root_directory = root_h;
      ri.file_name.length = static_cast<std::uint16_t>(new_name.size());
      ri.file_name.maximum_length = static_cast<std::uint16_t>(new_name.size() + 1U);
      ri.file_name.buffer = name_buf_va;
      fx.mem.CopyToGuest(info_va, &ri, sizeof(ri));
      auto rctx = fx.MakeCtx({h, iosb_va, info_va, len_override, x_file_rename_information});
      NtSetInformationFile(fx.ks, rctx);
      return static_cast<std::uint32_t>(rctx.r[3]);
    };

    // Short buffer -> STATUS_INFO_LENGTH_MISMATCH.
    CHECK(call_rename(fh, false, 0U, "existing.sav", 8U) == x_status_info_length_mismatch);
    // ReplaceIfExists == 0 onto existing file -> STATUS_OBJECT_NAME_COLLISION.
    CHECK(call_rename(fh, false, 0U, "existing.sav") == x_status_object_name_collision);
    // Cross-device rename -> STATUS_NOT_SAME_DEVICE (0xC00000D4).
    CHECK(call_rename(fh, true, 0U, R"(s8other:\moved.sav)") == x_status_not_same_device);
    // ReplaceIfExists == 1 bare relative rename succeeds and rebinds the open handle.
    CHECK(call_rename(fh, true, 0U, "existing.sav") == x_status_success);
    CHECK(fx.vfs.ResolvePath(R"(s8rw:\save.tmp)") == nullptr);

    // Querying FileNameInformation on the still-open handle returns the renamed path.
    fx.mem.ZeroGuest(data_va, 128U);
    ctx = fx.MakeCtx({fh, iosb_va, data_va, 128U, x_file_name_information});
    NtQueryInformationFile(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    const auto qlen = fx.mem.Read<std::uint32_t>(data_va);
    std::string queried_name(qlen, '\0');
    fx.mem.CopyFromGuest(queried_name.data(), data_va + 4U, qlen);
    CHECK(queried_name == R"(\Device\S8Rw\existing.sav)");

    // RootDirectory handle-relative move into s8rw:\sub\final.sav.
    const std::uint32_t sub_h = open_file(R"(s8rw:\sub)", x_generic_read, x_file_open,
                                          x_file_directory_file | x_file_synchronous_io_nonalert);
    CHECK(call_rename(fh, false, sub_h, "final.sav") == x_status_success);
    std::vector<std::byte> final_bytes;
    REQUIRE(fx.vfs.ReadFileAll(R"(s8rw:\sub\final.sav)", &final_bytes) ==
            xello::vfs::VfsStatus::kSuccess);
    CHECK(std::string(reinterpret_cast<const char*>(final_bytes.data()), final_bytes.size()) ==
          src_payload);

    ctx = fx.MakeCtx({sub_h});
    NtClose(fx.ks, ctx);
    ctx = fx.MakeCtx({fh});
    NtClose(fx.ks, ctx);

    // Read-only device rename returns STATUS_ACCESS_DENIED.
    const std::uint32_t ro_h =
        open_file(R"(s8ro:\disc.bin)", x_generic_read, x_file_open, x_file_synchronous_io_nonalert);
    CHECK(call_rename(ro_h, true, 0U, "disc2.bin") == x_status_access_denied);
    ctx = fx.MakeCtx({ro_h});
    NtClose(fx.ks, ctx);
  }

  // 2. NtWriteFile FILE_WRITE_TO_END_OF_FILE (-1) vs FILE_USE_FILE_POINTER_POSITION (-2) vs -3.
  {
    const std::uint32_t fh = open_file(R"(s8rw:\eof_test.bin)", x_generic_read | x_generic_write,
                                       x_file_overwrite_if, x_file_synchronous_io_nonalert);

    // Write "HELLO" at offset 0.
    fx.mem.CopyToGuest(data_va, "HELLO", 5U);
    auto ctx = fx.MakeCtx({fh, 0U, 0U, 0U, iosb_va, data_va, 5U, 0U});
    NtWriteFile(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

    // Seek file position back to 1, then write "_END" with ByteOffset = -1 (EOF).
    fx.mem.Write<std::uint64_t>(info_va, 1ULL);
    ctx = fx.MakeCtx({fh, iosb_va, info_va, 8U, x_file_position_information});
    NtSetInformationFile(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

    fx.mem.Write<std::uint64_t>(offset_va, 0xFFFFFFFFFFFFFFFFULL);  // FILE_WRITE_TO_END_OF_FILE
    fx.mem.CopyToGuest(data_va, "_END", 4U);
    ctx = fx.MakeCtx({fh, 0U, 0U, 0U, iosb_va, data_va, 4U, offset_va});
    NtWriteFile(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

    // Seek back to 1, then write "XX" with ByteOffset = -2 (FILE_USE_FILE_POINTER_POSITION).
    fx.mem.Write<std::uint64_t>(info_va, 1ULL);
    ctx = fx.MakeCtx({fh, iosb_va, info_va, 8U, x_file_position_information});
    NtSetInformationFile(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

    fx.mem.Write<std::uint64_t>(offset_va,
                                0xFFFFFFFFFFFFFFFEULL);  // FILE_USE_FILE_POINTER_POSITION
    fx.mem.CopyToGuest(data_va, "XX", 2U);
    ctx = fx.MakeCtx({fh, 0U, 0U, 0U, iosb_va, data_va, 2U, offset_va});
    NtWriteFile(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

    // Invalid negative offset -3 -> STATUS_INVALID_PARAMETER on both write and read; -1 on read
    // too.
    fx.mem.Write<std::uint64_t>(offset_va, 0xFFFFFFFFFFFFFFFDULL);
    ctx = fx.MakeCtx({fh, 0U, 0U, 0U, iosb_va, data_va, 2U, offset_va});
    NtWriteFile(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);

    ctx = fx.MakeCtx({fh, 0U, 0U, 0U, iosb_va, data_va, 2U, offset_va});
    NtReadFile(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);

    fx.mem.Write<std::uint64_t>(offset_va, 0xFFFFFFFFFFFFFFFFULL);
    ctx = fx.MakeCtx({fh, 0U, 0U, 0U, iosb_va, data_va, 2U, offset_va});
    NtReadFile(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);

    ctx = fx.MakeCtx({fh});
    NtClose(fx.ks, ctx);

    std::vector<std::byte> got;
    REQUIRE(fx.vfs.ReadFileAll(R"(s8rw:\eof_test.bin)", &got) == xello::vfs::VfsStatus::kSuccess);
    CHECK(std::string(reinterpret_cast<const char*>(got.data()), got.size()) == "HXXLO_END");
  }

  // 3. NtQueryDirectoryFile NT/DOS wildcards (<, >, ", trailing .*) + resume/restart.
  {
    const std::uint32_t dir_h = open_file(R"(s8wild:\)", x_generic_read, x_file_open,
                                          x_file_directory_file | x_file_synchronous_io_nonalert);
    const auto collect_matches = [&](std::string_view pattern) -> std::vector<std::string> {
      std::vector<std::string> names;
      (void)fx.WriteAnsiString(ansi_va, str_va, pattern);
      bool first = true;
      for (;;) {
        fx.mem.ZeroGuest(data_va, 256U);
        auto ctx = fx.MakeCtx(
            {dir_h, 0U, 0U, 0U, iosb_va, data_va, 256U, first ? ansi_va : 0U, first ? 1U : 0U});
        NtQueryDirectoryFile(fx.ks, ctx);
        const auto st = static_cast<std::uint32_t>(ctx.r[3]);
        if (st == x_status_no_more_files) {
          break;
        }
        REQUIRE(st == x_status_success);
        GuestFileDirectoryInfo di{};
        fx.mem.CopyFromGuest(&di, data_va, sizeof(di));
        const std::uint32_t flen = di.file_name_length.Value();
        std::string fname(flen, '\0');
        fx.mem.CopyFromGuest(fname.data(), data_va + sizeof(GuestFileDirectoryInfo), flen);
        names.push_back(std::move(fname));
        first = false;
      }
      std::ranges::sort(names);
      return names;
    };

    CHECK(collect_matches(R"(<"<)").size() == 8U);
    CHECK(collect_matches("save*.*") ==
          std::vector<std::string>{"save01", "save01.dat", "save02.sav"});
    CHECK(collect_matches(R"(save<")") == std::vector<std::string>{"save01"});
    CHECK(collect_matches("<.txt") == std::vector<std::string>{"a.b.txt"});
    CHECK(collect_matches("slot>.sav") == std::vector<std::string>{"slot1.sav"});
    CHECK(collect_matches("save01>.dat") == std::vector<std::string>{"save01.dat"});

    auto ctx = fx.MakeCtx({dir_h});
    NtClose(fx.ks, ctx);
  }

  // 4. >2 GiB sparse-file NtQueryInformationFile + async overlapped NtReadFile at 64-bit offsets.
  {
    constexpr std::uint64_t k_big_off = 0x80020000ULL;  // 2 GiB + 128 KiB
    const std::string chunk_a(64U, 'A');
    const std::string chunk_b(64U, 'B');
    const std::filesystem::path big_path = tmp_root / "rw" / "stream_2gib.bin";
    {
      const int fd = ::open(big_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
      REQUIRE(fd >= 0);
      REQUIRE(::ftruncate(fd, static_cast<off_t>(k_big_off + 128U)) == 0);
      REQUIRE(::pwrite(fd, chunk_a.data(), chunk_a.size(), static_cast<off_t>(k_big_off)) ==
              static_cast<ssize_t>(chunk_a.size()));
      REQUIRE(::pwrite(fd, chunk_b.data(), chunk_b.size(), static_cast<off_t>(k_big_off + 64U)) ==
              static_cast<ssize_t>(chunk_b.size()));
      ::close(fd);
    }

    const std::uint32_t async_h =
        open_file(R"(s8rw:\stream_2gib.bin)", x_generic_read, x_file_open, /*opts=*/0U);

    // FileStandardInformation reports exact 64-bit EndOfFile > 2 GiB.
    auto ctx = fx.MakeCtx({async_h, iosb_va, data_va, 24U, x_file_standard_information});
    NtQueryInformationFile(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    CHECK(fx.mem.Read<std::uint64_t>(data_va + 8U) == k_big_off + 128U);

    // Issue two async overlapped reads with distinct XEvents at >2 GiB offsets.
    const std::uint32_t ev1_va = fx.scratch + 0x400U;
    const std::uint32_t ev2_va = fx.scratch + 0x404U;
    ctx = fx.MakeCtx({ev1_va, 0U, 0U, 0U});
    NtCreateEvent(fx.ks, ctx);
    const auto ev1_h = fx.mem.Read<std::uint32_t>(ev1_va);
    ctx = fx.MakeCtx({ev2_va, 0U, 0U, 0U});
    NtCreateEvent(fx.ks, ctx);
    const auto ev2_h = fx.mem.Read<std::uint32_t>(ev2_va);

    const std::uint32_t iosb1_va = fx.scratch + 0x410U;
    const std::uint32_t iosb2_va = fx.scratch + 0x420U;
    const std::uint32_t buf1_va = fx.scratch + 0x500U;
    const std::uint32_t buf2_va = fx.scratch + 0x600U;
    const std::uint32_t off1_va = fx.scratch + 0x430U;
    const std::uint32_t off2_va = fx.scratch + 0x438U;
    fx.mem.Write<std::uint64_t>(off1_va, k_big_off);
    fx.mem.Write<std::uint64_t>(off2_va, k_big_off + 64U);

    ctx = fx.MakeCtx({async_h, ev1_h, 0U, 0U, iosb1_va, buf1_va, 64U, off1_va});
    NtReadFile(fx.ks, ctx);
    CHECK((static_cast<std::uint32_t>(ctx.r[3]) == x_status_pending ||
           static_cast<std::uint32_t>(ctx.r[3]) == x_status_success));

    ctx = fx.MakeCtx({async_h, ev2_h, 0U, 0U, iosb2_va, buf2_va, 64U, off2_va});
    NtReadFile(fx.ks, ctx);
    CHECK((static_cast<std::uint32_t>(ctx.r[3]) == x_status_pending ||
           static_cast<std::uint32_t>(ctx.r[3]) == x_status_success));

    ctx = fx.MakeCtx({ev1_h, 0U, 0U, 0U});
    NtWaitForSingleObjectEx(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    ctx = fx.MakeCtx({ev2_h, 0U, 0U, 0U});
    NtWaitForSingleObjectEx(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

    CHECK(fx.mem.Read<std::uint32_t>(iosb1_va) == x_status_success);
    CHECK(fx.mem.Read<std::uint32_t>(iosb1_va + 4U) == 64U);
    CHECK(fx.mem.Read<std::uint32_t>(iosb2_va) == x_status_success);
    CHECK(fx.mem.Read<std::uint32_t>(iosb2_va + 4U) == 64U);

    std::string got1(64U, '\0');
    std::string got2(64U, '\0');
    fx.mem.CopyFromGuest(got1.data(), buf1_va, 64U);
    fx.mem.CopyFromGuest(got2.data(), buf2_va, 64U);
    CHECK(got1 == chunk_a);
    CHECK(got2 == chunk_b);

    ctx = fx.MakeCtx({ev1_h});
    NtClose(fx.ks, ctx);
    ctx = fx.MakeCtx({ev2_h});
    NtClose(fx.ks, ctx);
    ctx = fx.MakeCtx({async_h});
    NtClose(fx.ks, ctx);
  }

  std::filesystem::remove_all(tmp_root, ec);
}

TEST_CASE(
    "Sprint 8 Track C: S7-KRN-03/04/05 (streaming XeCrypt, PE TLS callbacks + "
    "XexLoadImageFromMemory/Unload, FILE_SEGMENT_ELEMENT, XeCryptBnQwBeSigVerify/"
    "ModExp/RotSumSha)",
    "[kernel][xboxkrnl][sprint8][audit]") {
  // 1. `[S7-KRN-03]`: >64 KiB streaming XeCryptSha, XeCryptHmacSha, XeCryptRc4, XeCryptAesCbc +
  //    guest RO/unmapped guards + cqw <= 64 cap.
  {
    XboxkrnlFixture fx;
    constexpr std::uint32_t k_big_size = 160U * 1024U;  // > 2.5x 64 KiB chunk size!
    const std::uint32_t src_va =
        fx.mem.AllocateVirtual(k_big_size, 0x1000U, xello::memory::PageAccess::kReadWrite);
    const std::uint32_t dst_va =
        fx.mem.AllocateVirtual(k_big_size, 0x1000U, xello::memory::PageAccess::kReadWrite);
    const std::uint32_t ro_va =
        fx.mem.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
    REQUIRE(src_va != 0U);
    REQUIRE(dst_va != 0U);
    REQUIRE(ro_va != 0U);

    std::vector<std::uint8_t> plain(k_big_size);
    for (std::size_t i = 0U; i < plain.size(); ++i) {
      plain[i] = static_cast<std::uint8_t>((i * 73U + 19U) & 0xFFU);
    }
    fx.mem.CopyToGuest(src_va, plain.data(), plain.size());
    fx.mem.FillGuest(ro_va, 0xCC, 0x1000U);
    REQUIRE(fx.mem.Protect(ro_va, 0x1000U, xello::memory::PageAccess::kReadOnly));

    // Streaming 160 KiB XeCryptSha matches incremental XeCryptShaInit/Update/Final bit-for-bit.
    const std::uint32_t sha_state_va = fx.scratch + 0x100U;
    const std::uint32_t out_oneshot_va = fx.scratch + 0x200U;
    const std::uint32_t out_inc_va = fx.scratch + 0x240U;
    auto ctx = fx.MakeCtx({src_va, k_big_size, 0U, 0U, 0U, 0U, out_oneshot_va, 20U});
    XeCryptSha(fx.ks, ctx);
    ctx = fx.MakeCtx({sha_state_va});
    XeCryptShaInit(fx.ks, ctx);
    ctx = fx.MakeCtx({sha_state_va, src_va, k_big_size});
    XeCryptShaUpdate(fx.ks, ctx);
    ctx = fx.MakeCtx({sha_state_va, out_inc_va, 20U});
    XeCryptShaFinal(fx.ks, ctx);
    std::array<std::uint8_t, 20> d1{};
    std::array<std::uint8_t, 20> d2{};
    fx.mem.CopyFromGuest(d1.data(), out_oneshot_va, 20U);
    fx.mem.CopyFromGuest(d2.data(), out_inc_va, 20U);
    CHECK(d1 == d2);

    // Streaming 160 KiB XeCryptHmacSha with 80-byte key (> 64 B SHA-1 block).
    const std::uint32_t key80_va = fx.scratch + 0x280U;
    std::array<std::uint8_t, 80> key80{};
    for (std::size_t i = 0U; i < key80.size(); ++i) {
      key80[i] = static_cast<std::uint8_t>(0xA0U + i);
    }
    fx.mem.CopyToGuest(key80_va, key80.data(), key80.size());
    const std::uint32_t hmac1_va = fx.scratch + 0x300U;
    const std::uint32_t hmac2_va = fx.scratch + 0x340U;
    ctx = fx.MakeCtx({key80_va, 80U, src_va, k_big_size, 0U, 0U, 0U, 0U, hmac1_va, 20U});
    XeCryptHmacSha(fx.ks, ctx);
    // Splitting across inp1 + inp2 must produce the identical HMAC!
    ctx = fx.MakeCtx({key80_va, 80U, src_va, 70000U, src_va + 70000U, k_big_size - 70000U, 0U, 0U,
                      hmac2_va, 20U});
    XeCryptHmacSha(fx.ks, ctx);
    fx.mem.CopyFromGuest(d1.data(), hmac1_va, 20U);
    fx.mem.CopyFromGuest(d2.data(), hmac2_va, 20U);
    CHECK(d1 == d2);

    // Streaming 160 KiB XeCryptRc4 round-trip.
    fx.mem.CopyToGuest(dst_va, plain.data(), plain.size());
    ctx = fx.MakeCtx({key80_va, 16U, dst_va, k_big_size});
    XeCryptRc4(fx.ks, ctx);
    CHECK(fx.mem.Read<std::uint8_t>(dst_va) != plain[0]);
    ctx = fx.MakeCtx({key80_va, 16U, dst_va, k_big_size});
    XeCryptRc4(fx.ks, ctx);
    std::vector<std::uint8_t> roundtrip(k_big_size);
    fx.mem.CopyFromGuest(roundtrip.data(), dst_va, k_big_size);
    CHECK(roundtrip == plain);

    // Streaming 160 KiB XeCryptAesCbc encrypt + decrypt round-trip (IV chaining across chunks).
    const std::uint32_t aes_state_va = fx.scratch + 0x400U;
    const std::uint32_t iv_va = fx.scratch + 0x520U;
    ctx = fx.MakeCtx({aes_state_va, key80_va});
    XeCryptAesKey(fx.ks, ctx);
    std::array<std::uint8_t, 16> iv_init = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    fx.mem.CopyToGuest(iv_va, iv_init.data(), iv_init.size());
    ctx = fx.MakeCtx({aes_state_va, src_va, k_big_size, dst_va, iv_va, 1U});
    XeCryptAesCbc(fx.ks, ctx);
    CHECK(fx.mem.Read<std::uint8_t>(dst_va) != plain[0]);
    fx.mem.CopyToGuest(iv_va, iv_init.data(), iv_init.size());
    ctx = fx.MakeCtx({aes_state_va, dst_va, k_big_size, dst_va, iv_va, 0U});
    XeCryptAesCbc(fx.ks, ctx);
    fx.mem.CopyFromGuest(roundtrip.data(), dst_va, k_big_size);
    CHECK(roundtrip == plain);

    // RO destination and unmapped pointers are rejected cleanly without crashing or mutating RO.
    ctx = fx.MakeCtx({src_va, 64U, 0U, 0U, 0U, 0U, ro_va, 20U});
    XeCryptSha(fx.ks, ctx);
    ctx = fx.MakeCtx({key80_va, 16U, ro_va, 64U});
    XeCryptRc4(fx.ks, ctx);
    ctx = fx.MakeCtx({aes_state_va, src_va, 64U, ro_va, iv_va, 1U});
    XeCryptAesCbc(fx.ks, ctx);
    ctx = fx.MakeCtx({ro_va, 64U});
    XeCryptRandom(fx.ks, ctx);
    CHECK(fx.mem.Read<std::uint8_t>(ro_va) == 0xCCU);

    // cqw > 64 rejected cleanly in XeCryptBnQw_SwapDwQwLeBe and XeCryptBnQwNeModExp.
    fx.mem.Write<std::uint64_t>(dst_va, 0x0102030405060708ULL);
    ctx = fx.MakeCtx({dst_va, dst_va, 65U});
    XeCryptBnQw_SwapDwQwLeBe(fx.ks, ctx);
    CHECK(fx.mem.Read<std::uint64_t>(dst_va) == 0x0102030405060708ULL);
    ctx = fx.MakeCtx({dst_va, src_va, src_va, src_va, 65U});
    XeCryptBnQwNeModExp(fx.ks, ctx);
    CHECK(ctx.r[3] == 0ULL);

    REQUIRE(fx.mem.Deallocate(ro_va));
    REQUIRE(fx.mem.Deallocate(dst_va));
    REQUIRE(fx.mem.Deallocate(src_va));
  }

  // 2. `[S7-KRN-05]`: Export seeds, RFC 8017 >= 8-byte PS floor, XeCryptBnQwNeModExp,
  //    2048-bit XeCryptBnQwBeSigVerify, XeCryptRotSumSha, and FILE_SEGMENT_ELEMENT fix!
  {
    XboxkrnlFixture fx;

    // Verify all seeded metadata ordinals on xboxkrnl.exe & xam.xex.
    ExportResolver resolver;
    resolver.RegisterDefaultPhase1Metadata();
    for (const std::uint16_t ord :
         {std::uint16_t{0x0162U}, std::uint16_t{0x0163U}, std::uint16_t{0x0169U},
          std::uint16_t{0x016BU}, std::uint16_t{0x016DU}, std::uint16_t{0x0170U},
          std::uint16_t{0x018EU}, std::uint16_t{0x019AU}}) {
      CHECK(resolver.FindExport("xboxkrnl.exe", ord) != nullptr);
    }
    for (const std::uint16_t ord : {std::uint16_t{0x0010U}, std::uint16_t{0x0011U},
                                    std::uint16_t{0x0015U}, std::uint16_t{0x0019U}}) {
      CHECK(resolver.FindExport("xam.xex", ord) != nullptr);
    }

    // RFC 8017 >= 8-byte 0xFF PS floor: type 0 needs 35+11=46 B; 40 B must fail!
    const std::uint32_t hash_va = fx.scratch + 0x100U;
    const std::uint32_t fmt_va = fx.scratch + 0x140U;
    const std::array<std::uint8_t, 20> test_hash = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
                                                    0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE,
                                                    0xFF, 0x10, 0x20, 0x30, 0x40, 0x50};
    fx.mem.CopyToGuest(hash_va, test_hash.data(), test_hash.size());
    fx.mem.FillGuest(fmt_va, 0xAA, 64U);
    auto ctx = fx.MakeCtx({hash_va, 0U, fmt_va, 40U});  // 40 < 15 + 20 + 11 = 46 -> rejected!
    XeCryptBnDwLePkcs1Format(fx.ks, ctx);
    CHECK(fx.mem.Read<std::uint8_t>(fmt_va) == 0xAAU);
    ctx = fx.MakeCtx({hash_va, 2U, fmt_va, 30U});  // 30 < 0 + 20 + 11 = 31 -> rejected!
    XeCryptBnDwLePkcs1Format(fx.ks, ctx);
    CHECK(fx.mem.Read<std::uint8_t>(fmt_va) == 0xAAU);
    ctx = fx.MakeCtx({hash_va, 2U, fmt_va, 31U});  // Exact minimum 31 B succeeds!
    XeCryptBnDwLePkcs1Format(fx.ks, ctx);
    ctx = fx.MakeCtx({hash_va, fmt_va, 31U});
    XeCryptBnDwLePkcs1Verify(fx.ks, ctx);
    CHECK(ctx.r[3] == 1ULL);

    // XeCryptBnQwNeModExp basic vector (including base >= modulus reduction):
    // 17^13 mod 11 == 6^13 mod 11 == 6^3 mod 11 == 216 mod 11 == 7.
    const std::uint32_t b_va = fx.scratch + 0x200U;
    const std::uint32_t e_va = fx.scratch + 0x220U;
    const std::uint32_t m_va = fx.scratch + 0x240U;
    const std::uint32_t r_va = fx.scratch + 0x260U;
    fx.mem.Write<std::uint64_t>(b_va, 17ULL);
    fx.mem.Write<std::uint64_t>(e_va, 13ULL);
    fx.mem.Write<std::uint64_t>(m_va, 11ULL);
    ctx = fx.MakeCtx({r_va, b_va, e_va, m_va, 1U});
    XeCryptBnQwNeModExp(fx.ks, ctx);
    REQUIRE(ctx.r[3] == 1ULL);
    CHECK(fx.mem.Read<std::uint64_t>(r_va) == 7ULL);

    // Full 2048-bit (cqw=32) synthetic test RSA keypair (N, e=3, d) exercising BOTH
    // XeCryptBnQwNeModExp (signing) and XeCryptBnQwBeSigVerify (verifying + tamper rejection).
    constexpr std::array<std::uint64_t, 32> k_rsa2048_n = {
        0x2D71453534BB658BULL, 0x18F349E9B0066B27ULL, 0x8D43FC809C70ABB0ULL, 0xD1F717912E09C53AULL,
        0x741BDF63E5D9B33EULL, 0xDE68EB6CAE4EA093ULL, 0x09E9C4B3BB57B0FDULL, 0x5823F9A954BBB6A7ULL,
        0xCB0B7396404F0B2EULL, 0x10096F9DDCB66457ULL, 0x1D84690B7823C773ULL, 0x2EE0441C60F60749ULL,
        0x180C9974392C5BE4ULL, 0x8AFBA7DC37A8C522ULL, 0x488EAEAFB64B4755ULL, 0xD021D79592E26D1CULL,
        0x270CF9053309D273ULL, 0x090B1ECCE13B197DULL, 0x3EC82D6F42157E0BULL, 0xB5504648A43DC4BCULL,
        0xDB30DC6FC7A82585ULL, 0xE8B582C992C33D0FULL, 0x6E689EA815A60AD9ULL, 0x8E32264982513285ULL,
        0xF446DC7FFF22B766ULL, 0xC5A1B66BD9DFB433ULL, 0x679F068C0DA79F52ULL, 0x884CF1B2E8E5CBADULL,
        0xC36CD6D28FB999D3ULL, 0xB8308C4DBD37DF8CULL, 0xC485E621E4D048C5ULL, 0xD7031062EB7B188AULL};
    constexpr std::array<std::uint64_t, 32> k_rsa2048_priv_d = {
        0x927AA76B2586270BULL, 0xEDC971CCE6026373ULL, 0xCC5392B1B8BC8F67ULL, 0xF0807109C48BA3FAULL,
        0xDDFCEAF53C35FE14ULL, 0xE81CC368878E593CULL, 0x4AF2082F4BEFEA06ULL, 0x599B37E3E552C0F6ULL,
        0xB26221E4A7B0B99EULL, 0xF021FF7B15EC17C5ULL, 0xB46CA81E04C31A00ULL, 0x711720ED4BCAB125ULL,
        0xEE60132B9ECABA13ULL, 0x304B7264BF1E3366ULL, 0x43102888863C59B9ULL, 0xFC85CDA3A4FF02D0ULL,
        0xC4B350AE22068C4BULL, 0x60769DDEB7CBBA8ULL,  0x29DAC8F4D6B8FEB2ULL, 0xCE3584306D7E8328ULL,
        0x3CCB3D9FDA701903ULL, 0x45CE57310C8228B5ULL, 0xF445BF1AB9195C91ULL, 0x5ECC198656E0CC58ULL,
        0x4D8492FFFF6C7A44ULL, 0x83C12447E69522CDULL, 0x9A6A045D5E6FBF8CULL, 0x588A121F0993273ULL,
        0x2CF339E1B526668DULL, 0x2575B2DE7E253FB3ULL, 0x8303EEC1433585D9ULL, 0x8F576041F252105CULL};

    const std::uint32_t salt_va = fx.scratch + 0x300U;
    const std::uint32_t rsa2048_va = fx.scratch + 0x400U;
    const std::uint32_t priv_d_va = fx.scratch + 0x600U;
    const std::uint32_t msg_be_va = fx.scratch + 0x800U;
    const std::uint32_t msg_qw_va = fx.scratch + 0xA00U;
    const std::uint32_t sig_qw_va = fx.scratch + 0xC00U;
    const std::uint32_t sig_be_va = fx.scratch + 0xE00U;
    const std::uint32_t sha_in_va = fx.scratch + 0x1000U;

    const std::array<std::uint8_t, 10> test_salt = {'X', 'E', 'L', 'L', 'O',
                                                    'S', 'I', 'G', '0', '1'};
    fx.mem.CopyToGuest(salt_va, test_salt.data(), test_salt.size());
    fx.mem.Write<std::uint32_t>(rsa2048_va + 0U, 32U);
    fx.mem.Write<std::uint32_t>(rsa2048_va + 4U, 3U);
    fx.mem.Write<std::uint64_t>(rsa2048_va + 8U, 0ULL);
    for (std::uint32_t i = 0U; i < 32U; ++i) {
      fx.mem.Write<std::uint64_t>(rsa2048_va + 16U + (i * 8U), k_rsa2048_n[i]);
      fx.mem.Write<std::uint64_t>(priv_d_va + (i * 8U), k_rsa2048_priv_d[i]);
    }

    // Build plaintext XECRYPT_SIG block in guest RAM, RC4-mask [0..0xEA], clear top bit, sign!
    fx.mem.ZeroGuest(msg_be_va, 256U);
    fx.mem.Write<std::uint8_t>(msg_be_va + 0xE0U, 0x01U);
    fx.mem.CopyToGuest(msg_be_va + 0xE1U, test_salt.data(), test_salt.size());
    fx.mem.ZeroGuest(sha_in_va, 8U);
    fx.mem.CopyToGuest(sha_in_va + 8U, test_hash.data(), 20U);
    fx.mem.CopyToGuest(sha_in_va + 28U, test_salt.data(), 10U);
    ctx = fx.MakeCtx({sha_in_va, 38U, 0U, 0U, 0U, 0U, msg_be_va + 0xEBU, 20U});
    XeCryptSha(fx.ks, ctx);
    fx.mem.Write<std::uint8_t>(msg_be_va + 0xFFU, 0xBCU);
    ctx = fx.MakeCtx({msg_be_va + 0xEBU, 20U, msg_be_va, 0xEBU});
    XeCryptRc4(fx.ks, ctx);
    fx.mem.Write<std::uint8_t>(msg_be_va, fx.mem.Read<std::uint8_t>(msg_be_va) & 0x7FU);

    for (std::uint32_t i = 0U; i < 32U; ++i) {
      fx.mem.Write<std::uint64_t>(msg_qw_va + ((31U - i) * 8U),
                                  fx.mem.Read<std::uint64_t>(msg_be_va + (i * 8U)));
    }
    ctx = fx.MakeCtx({sig_qw_va, msg_qw_va, priv_d_va, rsa2048_va + 16U, 32U});
    XeCryptBnQwNeModExp(fx.ks, ctx);
    REQUIRE(ctx.r[3] == 1ULL);
    for (std::uint32_t i = 0U; i < 32U; ++i) {
      fx.mem.Write<std::uint64_t>(sig_be_va + (i * 8U),
                                  fx.mem.Read<std::uint64_t>(sig_qw_va + ((31U - i) * 8U)));
    }

    ctx = fx.MakeCtx({sig_be_va, hash_va, salt_va, rsa2048_va});
    XeCryptBnQwBeSigVerify(fx.ks, ctx);
    CHECK(ctx.r[3] == 1ULL);

    // Tampering a single bit in salt or signature must cleanly fail verification!
    fx.mem.Write<std::uint8_t>(salt_va, fx.mem.Read<std::uint8_t>(salt_va) ^ 0x01U);
    ctx = fx.MakeCtx({sig_be_va, hash_va, salt_va, rsa2048_va});
    XeCryptBnQwBeSigVerify(fx.ks, ctx);
    CHECK(ctx.r[3] == 0ULL);

    // XeCryptRotSumSha deterministic consistency across identical splits & non-zero digest.
    const std::uint32_t rot_in_va = fx.scratch + 0x1200U;
    const std::uint32_t rot_out1_va = fx.scratch + 0x1400U;
    const std::uint32_t rot_out2_va = fx.scratch + 0x1420U;
    for (std::uint32_t i = 0U; i < 64U; ++i) {
      fx.mem.Write<std::uint8_t>(rot_in_va + i, static_cast<std::uint8_t>(i * 5U + 3U));
    }
    ctx = fx.MakeCtx({rot_in_va, 64U, 0U, 0U, rot_out1_va, 20U});
    XeCryptRotSumSha(fx.ks, ctx);
    ctx = fx.MakeCtx({rot_in_va, 32U, rot_in_va + 32U, 32U, rot_out2_va, 20U});
    XeCryptRotSumSha(fx.ks, ctx);
    std::array<std::uint8_t, 20> r1{};
    std::array<std::uint8_t, 20> r2{};
    fx.mem.CopyFromGuest(r1.data(), rot_out1_va, 20U);
    fx.mem.CopyFromGuest(r2.data(), rot_out2_va, 20U);
    CHECK(r1 == r2);
    CHECK(std::ranges::any_of(r1, [](std::uint8_t v) { return v != 0U; }));

    // NtReadFileScatter & NtWriteFileGather: null/sub-page FILE_SEGMENT_ELEMENT[0] terminates
    // cleanly WITHOUT falling back to +4U!
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "xello_s8_scatter_seg_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    auto dev = std::make_unique<xello::vfs::HostPathDevice>("\\Device\\S8Seg", tmp_dir);
    REQUIRE(dev->Mount() == xello::vfs::VfsStatus::kSuccess);
    fx.vfs.MountDevice(std::move(dev));
    fx.vfs.RegisterSymbolicLink("s8seg:", "\\Device\\S8Seg");

    const std::uint32_t path_va = fx.scratch + 0x1500U;
    const std::uint32_t ansi_va = fx.scratch + 0x1580U;
    const std::uint32_t attr_va = fx.scratch + 0x1590U;
    const std::uint32_t fh_va = fx.scratch + 0x15B0U;
    const std::uint32_t iosb_va = fx.scratch + 0x15C0U;
    const std::uint32_t off_va = fx.scratch + 0x15D0U;
    const std::uint32_t seg_va = fx.scratch + 0x1600U;
    (void)WriteGuestString(fx.mem, path_va, R"(s8seg:\scatter.bin)", 64U);
    fx.mem.Write<std::uint16_t>(ansi_va + 0U, 18U);
    fx.mem.Write<std::uint16_t>(ansi_va + 2U, 19U);
    fx.mem.Write<std::uint32_t>(ansi_va + 4U, path_va);
    fx.mem.ZeroGuest(attr_va, sizeof(GuestObjectAttributes));
    fx.mem.Write<std::uint32_t>(attr_va + 4U, ansi_va);
    ctx = fx.MakeCtx({fh_va, x_generic_read | x_generic_write, attr_va, iosb_va, 0U, 0U, 0U,
                      x_file_overwrite_if, x_file_synchronous_io_nonalert});
    NtCreateFile(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    const auto fh = fx.mem.Read<std::uint32_t>(fh_va);

    const std::uint32_t p0 =
        fx.mem.AllocateVirtual(0x2000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
    REQUIRE(p0 != 0U);
    const std::uint32_t p1 = p0 + 0x1000U;
    fx.mem.FillGuest(p0, 0x41, 0x1000U);
    fx.mem.FillGuest(p1, 0x42, 0x1000U);

    // Segment 0 = p0, Segment 1 = {high=0x00000000, low=p1} -> MUST stop after 0x1000 bytes!
    fx.mem.Write<std::uint32_t>(seg_va + 0U, p0);
    fx.mem.Write<std::uint32_t>(seg_va + 4U, 0U);
    fx.mem.Write<std::uint32_t>(seg_va + 8U, 0U);
    fx.mem.Write<std::uint32_t>(seg_va + 12U, p1);
    fx.mem.Write<std::uint64_t>(off_va, 0ULL);
    ctx = fx.MakeCtx({fh, 0U, 0U, 0U, iosb_va, seg_va, 0x2000U, off_va});
    NtWriteFileGather(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    CHECK(fx.mem.Read<std::uint32_t>(iosb_va + 4U) == 0x1000U);

    // Sub-page segment entry {high=0x00000ABC, low=p1} also terminates NtReadFileScatter cleanly
    // without touching p1!
    fx.mem.FillGuest(p0, 0x00, 0x1000U);
    fx.mem.FillGuest(p1, 0x99, 0x1000U);
    fx.mem.Write<std::uint32_t>(seg_va + 8U, 0x00000ABCU);
    fx.mem.Write<std::uint32_t>(seg_va + 12U, p1);
    fx.mem.Write<std::uint64_t>(off_va, 0ULL);
    ctx = fx.MakeCtx({fh, 0U, 0U, 0U, iosb_va, seg_va, 0x2000U, off_va});
    NtReadFileScatter(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    CHECK(fx.mem.Read<std::uint32_t>(iosb_va + 4U) == 0x1000U);
    CHECK(fx.mem.Read<std::uint8_t>(p0) == 0x41U);
    CHECK(fx.mem.Read<std::uint8_t>(p1) == 0x99U);

    ctx = fx.MakeCtx({fh});
    NtClose(fx.ks, ctx);
    REQUIRE(fx.mem.Deallocate(p0));
    std::filesystem::remove_all(tmp_dir, ec);
  }

  // 3. `[S7-KRN-04]`: XexLoadImageFromMemory (0x019A) + PE DataDirectory[9] TLS callbacks +
  //    DllMain attach order (TLS1 -> TLS2 -> DllMain) and XexUnloadImage detach order
  //    (DllMain -> TLS2 -> TLS1)!
  {
    using xello::base::StoreBigEndian;
    using xello::base::StoreLittleEndian;

    XboxkrnlFixture fx(/*init_backend=*/true);
    const std::uint32_t log_va = fx.scratch + 0x100U;
    fx.mem.ZeroGuest(log_va, 0x100U);

    constexpr std::uint32_t dll_base = 0x82700000U;
    auto dll_bytes = BuildMinimalTestXex2(dll_base, 0x4D530910U, /*with_export=*/true);
    auto* raw = reinterpret_cast<std::uint8_t*>(dll_bytes.data());
    const auto pe_off = xello::base::LoadBigEndian<std::uint32_t>(dll_bytes.data() + 8U);

    // Wire PE DataDirectory[9] -> RVA 0x2100 with AddressOfCallBacks -> dll_base + 0x2140.
    constexpr std::uint32_t opt_off = 0x80U + 24U;
    StoreLittleEndian<std::uint32_t>(raw + pe_off + opt_off + 96U + (9U * 8U) + 0U, 0x2100U);
    StoreLittleEndian<std::uint32_t>(raw + pe_off + opt_off + 96U + (9U * 8U) + 4U, 24U);
    StoreBigEndian<std::uint32_t>(raw + pe_off + 0x2100U + 0x0CU, dll_base + 0x2140U);
    StoreBigEndian<std::uint32_t>(raw + pe_off + 0x2140U + 0U, dll_base + 0x1100U);  // TLS cb 1
    StoreBigEndian<std::uint32_t>(raw + pe_off + 0x2140U + 4U, dll_base + 0x1200U);  // TLS cb 2
    StoreBigEndian<std::uint32_t>(raw + pe_off + 0x2140U + 8U, 0U);                  // Terminator

    // Helper emitting PPC64 logger stub appending `(tag | (reason & 0xF))` into log_va[4 + 4*cnt]:
    //   r8 = log_va; r9 = lwz 0(r8); r10 = r9 * 4 + 4; r11 = tag | r4;
    //   stwx r11, r8, r10; addi r9, r9, 1; stw r9, 0(r8); li r3, 1; blr
    const auto emit_logger = [&](std::uint32_t pe_rva, std::uint16_t tag) {
      const auto ppc_slwi = [](std::uint32_t ra, std::uint32_t rs, std::uint32_t sh) {
        return (21U << 26U) | (rs << 21U) | (ra << 16U) | (sh << 11U) | (0U << 6U) |
               ((31U - sh) << 1U);
      };
      const auto ppc_stwx = [](std::uint32_t rs, std::uint32_t ra, std::uint32_t rb) {
        return (31U << 26U) | (rs << 21U) | (ra << 16U) | (rb << 11U) | (151U << 1U);
      };
      const std::array<std::uint32_t, 11> stub = {
          PpcAddis(8U, 0U, static_cast<std::int16_t>(log_va >> 16U)),
          PpcOri(8U, 8U, static_cast<std::uint16_t>(log_va & 0xFFFFU)),
          PpcLwz(9U, 8U, 0),
          ppc_slwi(10U, 9U, 2U),
          PpcAddi(10U, 10U, 4),
          PpcOri(11U, 4U, tag),
          ppc_stwx(11U, 8U, 10U),
          PpcAddi(9U, 9U, 1),
          PpcStw(9U, 8U, 0),
          PpcAddi(3U, 0U, 1),
          ppc_blr,
      };
      for (std::size_t i = 0U; i < stub.size(); ++i) {
        StoreBigEndian<std::uint32_t>(raw + pe_off + pe_rva + (i * 4U), stub[i]);
      }
    };
    emit_logger(0x1000U, 0x30U);  // DllMain
    emit_logger(0x1100U, 0x10U);  // TLS callback 1
    emit_logger(0x1200U, 0x20U);  // TLS callback 2

    const std::uint32_t xex_buf_va =
        fx.mem.AllocateVirtual(static_cast<std::uint32_t>(dll_bytes.size()), 0x1000U,
                               xello::memory::PageAccess::kReadWrite);
    REQUIRE(xex_buf_va != 0U);
    fx.mem.CopyToGuest(xex_buf_va, dll_bytes.data(), dll_bytes.size());
    const std::uint32_t name_va = fx.scratch + 0x200U;
    const std::uint32_t handle_va = fx.scratch + 0x240U;
    (void)WriteGuestString(fx.mem, name_va, "mem_tls_dll.xex", 32U);

    auto thr = MakeObject<XHostThread>(&fx.ks, "s7-krn-04-memload", [&](XHostThread& /*self*/) {
      auto ctx = fx.MakeCtx(
          {xex_buf_va, static_cast<std::uint32_t>(dll_bytes.size()), name_va, 0x8U, 0U, handle_va});
      XexLoadImageFromMemory(fx.ks, ctx);
      REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
      const auto h = fx.mem.Read<std::uint32_t>(handle_va);
      REQUIRE(h != 0U);

      ctx = fx.MakeCtx({h});
      XexUnloadImage(fx.ks, ctx);
      CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
      return 0U;
    });
    REQUIRE(thr->Create(/*register_in_kernel=*/true));
    thr->Join();

    REQUIRE(fx.mem.Read<std::uint32_t>(log_va + 0U) == 6U);
    // Attach order: TLS1 (0x11) -> TLS2 (0x21) -> DllMain (0x31).
    CHECK(fx.mem.Read<std::uint32_t>(log_va + 4U) == 0x11U);
    CHECK(fx.mem.Read<std::uint32_t>(log_va + 8U) == 0x21U);
    CHECK(fx.mem.Read<std::uint32_t>(log_va + 12U) == 0x31U);
    // Detach order: DllMain (0x30) -> TLS2 (0x20) -> TLS1 (0x10).
    CHECK(fx.mem.Read<std::uint32_t>(log_va + 16U) == 0x30U);
    CHECK(fx.mem.Read<std::uint32_t>(log_va + 20U) == 0x20U);
    CHECK(fx.mem.Read<std::uint32_t>(log_va + 24U) == 0x10U);
    REQUIRE(fx.mem.Deallocate(xex_buf_va));
  }
}

TEST_CASE(
    "Sprint 9 XNA UserMode, XexGetProcedureAddress by name, 64K stack, APC bit-0 tag, and "
    "volume label",
    "[kernel][xboxkrnl][usermode]") {
  using xello::base::StoreBigEndian;
  using xello::base::StoreLittleEndian;

  // 1. XexGetProcedureAddress ANSI name lookup + authentic GuestLdrDataTableEntry offsets
  //    + ExCreateThread stack_size==0 honoring XEX_HEADER_DEFAULT_STACK_SIZE with 64 KiB alignment
  //    + KeGetImagePageTableEntry (0x02A4) 64 KiB page union protection bits.
  {
    XboxkrnlFixture fx(/*init_backend=*/false);
    constexpr std::uint32_t title_base = 0x82000000U;
    auto title_xex = BuildMinimalTestXex2(title_base, 0x584109C0U, /*with_export=*/false);
    // Patch XEX_HEADER_DEFAULT_STACK_SIZE (key 0x00020200) to 0x40000 (256 KiB).
    const auto opt_count = xello::base::LoadBigEndian<std::uint32_t>(title_xex.data() + 20U);
    for (std::uint32_t i = 0U; i < opt_count; ++i) {
      const std::size_t off = sizeof(Xex2RawHeader) + (i * sizeof(Xex2RawOptHeader));
      const auto key = xello::base::LoadBigEndian<std::uint32_t>(title_xex.data() + off);
      if (key == static_cast<std::uint32_t>(Xex2OptHeaderKey::kDefaultStackSize)) {
        StoreBigEndian<std::uint32_t>(title_xex.data() + off + 4U, 0x40000U);
      }
    }
    XexLoadResult title_res{};
    XexModule* title_mod = fx.ks.module_manager().LoadModuleFromBuffer("default.xex", title_xex,
                                                                       XexKeyRing{}, &title_res);
    REQUIRE(title_mod != nullptr);
    REQUIRE(title_res.ok());
    fx.ks.set_executable_module(title_mod);
    REQUIRE(title_mod->headers().default_stack_size == 0x40000U);

    // Verify authentic retail GuestLdrDataTableEntry offsets (+0x18/+0x1C/+0x38/+0x3C/+0x58).
    const std::uint32_t ldr_va = title_mod->ldr_entry_guest_addr();
    REQUIRE(ldr_va != 0U);
    CHECK(fx.mem.Read<std::uint32_t>(ldr_va + 0x18U) == title_base + 0x80U);
    CHECK(fx.mem.Read<std::uint32_t>(ldr_va + 0x1CU) == title_base);
    CHECK(fx.mem.Read<std::uint32_t>(ldr_va + 0x38U) == title_mod->image_size());
    CHECK(fx.mem.Read<std::uint32_t>(ldr_va + 0x3CU) == title_mod->entry_point());
    CHECK(fx.mem.Read<std::uint32_t>(ldr_va + 0x58U) == title_mod->xex_header_guest_addr());

    // Load a synthetic DLL XEX with an imagexex-style PE export directory exporting
    // "HostLoader_CreateInstance" -> dll_base + 0x1040 (without an overriding XEX export table).
    constexpr std::uint32_t dll_base = 0x82100000U;
    auto dll_xex = BuildMinimalTestXex2(dll_base, 0x584109C0U, /*with_export=*/false);
    const auto pe_off = xello::base::LoadBigEndian<std::uint32_t>(dll_xex.data() + 8U);
    auto* pe_u8 = reinterpret_cast<std::uint8_t*>(dll_xex.data() + pe_off);
    constexpr std::uint32_t opt_off = 0x80U + 24U;
    constexpr std::uint32_t exp_rva = 0x2600U;
    StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + 0U, exp_rva);
    StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + 4U, 0x100U);
    StoreLittleEndian<std::uint32_t>(pe_u8 + exp_rva + 16U, 1U);
    StoreLittleEndian<std::uint32_t>(pe_u8 + exp_rva + 20U, 1U);
    StoreLittleEndian<std::uint32_t>(pe_u8 + exp_rva + 24U, 1U);
    StoreLittleEndian<std::uint32_t>(pe_u8 + exp_rva + 28U, 0x28U);
    StoreLittleEndian<std::uint32_t>(pe_u8 + exp_rva + 32U, 0x2CU);
    StoreLittleEndian<std::uint32_t>(pe_u8 + exp_rva + 36U, 0x30U);
    StoreLittleEndian<std::uint32_t>(pe_u8 + exp_rva + 0x28U, 0x1040U);
    StoreLittleEndian<std::uint32_t>(pe_u8 + exp_rva + 0x2CU, 0x34U);
    StoreLittleEndian<std::uint16_t>(pe_u8 + exp_rva + 0x30U, 0U);
    const std::string exp_name = "HostLoader_CreateInstance";
    std::memcpy(pe_u8 + exp_rva + 0x34U, exp_name.c_str(), exp_name.size() + 1U);

    XexLoadResult dll_res{};
    XexModule* dll_mod = fx.ks.module_manager().LoadModuleFromBuffer("HostLoader.dll", dll_xex,
                                                                     XexKeyRing{}, &dll_res);
    REQUIRE(dll_mod != nullptr);
    REQUIRE(dll_res.ok());

    const std::uint32_t mod_name_va = fx.scratch + 0x100U;
    const std::uint32_t mod_handle_va = fx.scratch + 0x140U;
    const std::uint32_t proc_name_va = fx.scratch + 0x180U;
    const std::uint32_t proc_out_va = fx.scratch + 0x1C0U;
    (void)WriteGuestString(fx.mem, mod_name_va, "HostLoader.dll", 32U);
    auto ctx = fx.MakeCtx({mod_name_va, mod_handle_va});
    XexGetModuleHandle(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    const auto dll_handle = fx.mem.Read<std::uint32_t>(mod_handle_va);
    REQUIRE(dll_handle != 0U);

    // Lookup loaded DLL export by ANSI name string pointer.
    (void)WriteGuestString(fx.mem, proc_name_va, exp_name, 64U);
    ctx = fx.MakeCtx({dll_handle, proc_name_va, proc_out_va});
    XexGetProcedureAddress(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    CHECK(fx.mem.Read<std::uint32_t>(proc_out_va) == dll_base + 0x1040U);

    // Missing ANSI name returns STATUS_ENTRYPOINT_NOT_FOUND.
    (void)WriteGuestString(fx.mem, proc_name_va, "NoSuchExport_XNA", 64U);
    ctx = fx.MakeCtx({dll_handle, proc_name_va, proc_out_va});
    XexGetProcedureAddress(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_entrypoint_not_found);

    // Lookup builtin xboxkrnl.exe export by ANSI name string pointer.
    (void)WriteGuestString(fx.mem, mod_name_va, "xboxkrnl.exe", 32U);
    ctx = fx.MakeCtx({mod_name_va, mod_handle_va});
    XexGetModuleHandle(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    const auto krnl_handle = fx.mem.Read<std::uint32_t>(mod_handle_va);
    (void)WriteGuestString(fx.mem, proc_name_va, "KeQuerySystemTime", 64U);
    ctx = fx.MakeCtx({krnl_handle, proc_name_va, proc_out_va});
    XexGetProcedureAddress(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    CHECK(fx.mem.Read<std::uint32_t>(proc_out_va) != 0U);

    // KeGetImagePageTableEntry (0x02A4): RX (0x3) for executable 64 KiB page, RW (0x6) for RW,
    // RO (0x7) for RO, and 0 for unmapped address.
    ctx = fx.MakeCtx({title_base + 0x1000U});
    KeGetImagePageTableEntry(fx.ks, ctx);
    CHECK((static_cast<std::uint32_t>(ctx.r[3]) & 0x7U) == 0x3U);

    const std::uint32_t rw64 =
        fx.mem.AllocateVirtual(0x10000U, 0x10000U, xello::memory::PageAccess::kReadWrite);
    REQUIRE(rw64 != 0U);
    ctx = fx.MakeCtx({rw64 + 0x1234U});
    KeGetImagePageTableEntry(fx.ks, ctx);
    CHECK((static_cast<std::uint32_t>(ctx.r[3]) & 0x7U) == 0x6U);

    const std::uint32_t ro64 =
        fx.mem.AllocateVirtual(0x10000U, 0x10000U, xello::memory::PageAccess::kReadOnly);
    REQUIRE(ro64 != 0U);
    ctx = fx.MakeCtx({ro64});
    KeGetImagePageTableEntry(fx.ks, ctx);
    CHECK((static_cast<std::uint32_t>(ctx.r[3]) & 0x7U) == 0x7U);

    ctx = fx.MakeCtx({0x00000000U});
    KeGetImagePageTableEntry(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 0U);

    REQUIRE(fx.mem.Deallocate(rw64));
    REQUIRE(fx.mem.Deallocate(ro64));

    // ExCreateThread with stack_size == 0 honors XEX_HEADER_DEFAULT_STACK_SIZE (256 KiB) and
    // aligns stack_base to 64 KiB (required by XNA RuntimeHost `(sp & 0xFFFF0000) + 0x4080`).
    const std::uint32_t th_out_va = fx.scratch + 0x200U;
    const std::uint32_t tid_out_va = fx.scratch + 0x204U;
    ctx = fx.MakeCtx({th_out_va, /*stack_size=*/0U, tid_out_va, /*xapi_startup=*/0U,
                      title_mod->entry_point(), 0U, /*flags=*/0x1U /*CREATE_SUSPENDED*/});
    ExCreateThread(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    const auto th = fx.mem.Read<std::uint32_t>(th_out_va);
    REQUIRE(th != 0U);
    {
      ObjectRef<XThread> t = fx.ks.object_table().LookupObject<XThread>(th);
      REQUIRE(t);
      CHECK((t->stack_base() - t->stack_limit()) >= 0x40000U);
      CHECK((t->stack_limit() & 0xFFFFU) == 0U);
      CHECK((t->stack_base() & 0xFFFFU) == 0U);
      const auto sp = static_cast<std::uint32_t>(t->context()->r[1]);
      const std::uint32_t xna_probe_limit = (sp & 0xFFFF0000U) + 0x4080U;
      CHECK(sp > 0x4000U);
      CHECK((sp - 0x4000U) > xna_probe_limit);
      t->Terminate(0U);
    }
    ctx = fx.MakeCtx({th});
    NtClose(fx.ks, ctx);
    CHECK(fx.ks.object_table().ActiveHandleCount() == 0U);
  }

  // 2. Bit-0-tagged XAPILIB APC routine (`apc_routine | 1U`) on NtReadFile +
  //    NtQueryVolumeInformationFile ANSI volume label offset (+0x11) +
  //    lock-free DelayExecution(0) / YieldExecution / GetTlsValue / SetTlsValue.
  {
    XboxkrnlFixture fx(/*init_backend=*/true);
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "xello_s9_apc_vol_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    {
      std::ofstream f(tmp_dir / "payload.bin", std::ios::binary);
      f << "FableII-APC-Payload";
    }
    auto dev = std::make_unique<xello::vfs::HostPathDevice>("\\Device\\S9Vol", tmp_dir);
    REQUIRE(dev->Mount() == xello::vfs::VfsStatus::kSuccess);
    fx.vfs.MountDevice(std::move(dev));
    fx.vfs.RegisterSymbolicLink("s9vol:", "\\Device\\S9Vol");

    const std::uint32_t code_va =
        fx.mem.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kExecuteReadWrite);
    REQUIRE(code_va != 0U);
    const std::uint32_t marker_va = fx.scratch + 0x100U;
    fx.mem.Write<std::uint32_t>(marker_va, 0U);
    // APC callback: writes r3 (apc_context) into marker_va and returns.
    const std::array<std::uint32_t, 4> apc_stub = {
        PpcAddis(8U, 0U, static_cast<std::int16_t>(marker_va >> 16U)),
        PpcOri(8U, 8U, static_cast<std::uint16_t>(marker_va & 0xFFFFU)),
        PpcStw(3U, 8U, 0),
        ppc_blr,
    };
    WriteGuestWords(fx.mem, code_va, apc_stub);

    bool tls_set_ok = false;
    std::uint32_t tls_val = 0U;
    std::uint32_t delay0_status = 0xFFFFFFFFU;
    std::uint32_t create_status = 0xFFFFFFFFU;
    std::uint32_t vol_status = 0xFFFFFFFFU;
    std::uint32_t vol_label_len = 0U;
    std::string vol_label;
    std::uint32_t read_status = 0xFFFFFFFFU;
    std::uint32_t apc_wait_status = 0xFFFFFFFFU;

    auto thr = MakeObject<XHostThread>(&fx.ks, "s9-apc-vol-worker", [&](XHostThread& self) {
      // Lock-free TLS round-trip + YieldExecution / DelayExecution(0) fast path.
      tls_set_ok = self.SetTlsValue(3U, 0xCAFEBABEU);
      tls_val = self.GetTlsValue(3U);
      self.YieldExecution();
      delay0_status = self.DelayExecution(/*alertable=*/false, 0);

      const std::uint32_t path_va = fx.scratch + 0x200U;
      const std::uint32_t ansi_va = fx.scratch + 0x280U;
      const std::uint32_t attr_va = fx.scratch + 0x290U;
      const std::uint32_t fh_va = fx.scratch + 0x2B0U;
      const std::uint32_t iosb_va = fx.scratch + 0x2C0U;
      const std::uint32_t read_buf_va = fx.scratch + 0x300U;
      const std::uint32_t vol_buf_va = fx.scratch + 0x400U;
      const std::uint32_t off_va = fx.scratch + 0x500U;
      const std::uint32_t delay_va = fx.scratch + 0x510U;

      (void)WriteGuestString(fx.mem, path_va, R"(s9vol:\payload.bin)", 64U);
      fx.mem.Write<std::uint16_t>(ansi_va + 0U, 18U);
      fx.mem.Write<std::uint16_t>(ansi_va + 2U, 19U);
      fx.mem.Write<std::uint32_t>(ansi_va + 4U, path_va);
      fx.mem.ZeroGuest(attr_va, sizeof(GuestObjectAttributes));
      fx.mem.Write<std::uint32_t>(attr_va + 4U, ansi_va);

      // Open async (no synchronous flag) so NtReadFile queues the bit-0-tagged APC.
      auto ctx = fx.MakeCtx({fh_va, x_generic_read, attr_va, iosb_va, 0U, 0U,
                             1U /*FILE_SHARE_READ*/, x_file_open, 0U});
      NtCreateFile(fx.ks, ctx);
      create_status = static_cast<std::uint32_t>(ctx.r[3]);
      if (create_status != x_status_success) {
        return 1U;
      }
      const auto fh = fx.mem.Read<std::uint32_t>(fh_va);

      // NtQueryVolumeInformationFile(FileFsVolumeInformation=1): ANSI label at +0x11 (17 bytes).
      fx.mem.ZeroGuest(vol_buf_va, 64U);
      ctx = fx.MakeCtx({fh, iosb_va, vol_buf_va, 64U, 1U});
      NtQueryVolumeInformationFile(fx.ks, ctx);
      vol_status = static_cast<std::uint32_t>(ctx.r[3]);
      vol_label_len = fx.mem.Read<std::uint32_t>(vol_buf_va + 0x0CU);
      vol_label = ReadGuestString(fx.mem, vol_buf_va + 0x11U, 16U);

      // NtReadFile with bit-0-tagged XAPILIB APC routine (`code_va | 1U`).
      fx.mem.Write<std::uint64_t>(off_va, 0ULL);
      ctx = fx.MakeCtx({fh, 0U, code_va | 1U, 0x12345678U, iosb_va, read_buf_va, 19U, off_va});
      NtReadFile(fx.ks, ctx);
      read_status = static_cast<std::uint32_t>(ctx.r[3]);

      // Enter alertable wait so the queued UserMode APC executes at aligned `code_va`.
      fx.mem.Write<std::int64_t>(delay_va, -10000LL);
      ctx = fx.MakeCtx({1U /*UserMode*/, 1U /*Alertable*/, delay_va});
      KeDelayExecutionThread(fx.ks, ctx);
      apc_wait_status = static_cast<std::uint32_t>(ctx.r[3]);

      ctx = fx.MakeCtx({fh});
      NtClose(fx.ks, ctx);
      return 0U;
    });
    REQUIRE(thr->Create(/*register_in_kernel=*/true));
    thr->Join();

    CHECK(tls_set_ok);
    CHECK(tls_val == 0xCAFEBABEU);
    CHECK(delay0_status == x_status_success);
    REQUIRE(create_status == x_status_success);
    CHECK(vol_status == x_status_success);
    CHECK(vol_label_len == 5U);
    CHECK(vol_label == "XELLO");
    CHECK(read_status == x_status_pending);
    CHECK(apc_wait_status == x_status_user_apc);
    CHECK(fx.mem.Read<std::uint32_t>(marker_va) == 0x12345678U);
    REQUIRE(fx.mem.Deallocate(code_va));
    std::filesystem::remove_all(tmp_dir, ec);
    CHECK(fx.ks.object_table().ActiveHandleCount() == 0U);
  }

  // 3. Full Xbox 360 Kernel UserMode Subsystem (`KeCreateUserMode`, `KeFlushUserModeCurrentTb`,
  //    `KeEnterUserMode`, `KeLeaveUserMode`, `KeContextFromKframes`, `KeDeleteUserMode`,
  //    64 KiB UserMode PTE `mach_vm_remap`, multi-instruction P/Invoke `sc` thunk, and
  //    SMC-safe `lis r0, -1; sc` exit stub).
  {
    XboxkrnlFixture fx(/*init_backend=*/true);

    const ExportEntry* exp_ctx_from_kf =
        fx.ks.export_resolver().FindExport("xboxkrnl.exe", 0x0056U);
    const ExportEntry* exp_leave_um = fx.ks.export_resolver().FindExport("xboxkrnl.exe", 0x007EU);
    REQUIRE(exp_ctx_from_kf != nullptr);
    REQUIRE(exp_leave_um != nullptr);
    REQUIRE(exp_ctx_from_kf->guest_address != 0U);
    REQUIRE(exp_leave_um->guest_address != 0U);

    // Allocate 3 physical pages: 8 KiB page table chunk + 64 KiB code page + 64 KiB data page.
    const std::uint32_t pt_va =
        fx.mem.AllocatePhysical(0x2000U, 0x2000U, xello::memory::PageAccess::kReadWrite);
    const std::uint32_t um_code_phys_va =
        fx.mem.AllocatePhysical(0x10000U, 0x10000U, xello::memory::PageAccess::kReadWrite);
    const std::uint32_t um_data_phys_va =
        fx.mem.AllocatePhysical(0x10000U, 0x10000U, xello::memory::PageAccess::kReadWrite);
    REQUIRE(pt_va != 0U);
    REQUIRE(um_code_phys_va != 0U);
    REQUIRE(um_data_phys_va != 0U);

    const std::uint32_t pt_phys = xello::memory::Memory::PhysicalMirrorToPhysical(pt_va);
    const std::uint32_t code_phys =
        xello::memory::Memory::PhysicalMirrorToPhysical(um_code_phys_va);
    const std::uint32_t data_phys =
        xello::memory::Memory::PhysicalMirrorToPhysical(um_data_phys_va);
    fx.mem.ZeroGuest(pt_va, 0x2000U);
    fx.mem.ZeroGuest(um_code_phys_va, 0x10000U);
    fx.mem.ZeroGuest(um_data_phys_va, 0x10000U);

    // Build Xbox 360 UserMode 64 KiB page directory mapping:
    //   0x20000000 (dir=4, idx=0) -> code_phys | 0x3 (RX)
    //   0x20010000 (dir=4, idx=1) -> data_phys | 0x6 (RW, NX)
    const std::uint32_t page_dir_va = fx.scratch + 0x1000U;
    fx.mem.ZeroGuest(page_dir_va, 0x1000U);
    fx.mem.Write<std::uint16_t>(page_dir_va + 0x800U + (4U * 2U),
                                static_cast<std::uint16_t>(pt_phys >> 13U));
    fx.mem.Write<std::uint32_t>(pt_va + 0U, (code_phys & 0x1FFF0000U) | 0x3U);
    fx.mem.Write<std::uint32_t>(pt_va + 4U, (data_phys & 0x1FFF0000U) | 0x6U);

    // Build UserMode PPC64 program inside `code_phys` (mapped at 0x20000000):
    //   0x20000000: prologue; bl 0x20000100; lis r8, 0x2001; stw r3, 0(r8); epilogue; blr (->exit)
    //   0x20000100: 10x nop (40 bytes, testing >20B thunk scan); lis r0, 0x42; sc; addi r3, r3, 7;
    //               blr
    //   0x20000300: lis r0, -1; sc (2-word exit stub compiled by ResolveGuestFunction step 1c)
    constexpr std::uint32_t ppc_mflr_r0 = 0x7C0802A6U;
    constexpr std::uint32_t ppc_mtlr_r0 = 0x7C0803A6U;
    constexpr std::uint32_t ppc_mtctr_r12 = 0x7D8903A6U;
    constexpr std::uint32_t ppc_bctrl = 0x4E800421U;
    constexpr std::uint32_t ppc_nop = 0x60000000U;
    constexpr std::uint32_t ppc_stwu_r1_m32 = 0x9421FFE0U;
    constexpr std::uint32_t ppc_stwu_r1_m64 = 0x9421FFC0U;
    constexpr std::uint32_t ppc_cmpw_r5_r6 = 0x7C053000U;
    const auto ppc_bl = [](std::int32_t disp) noexcept {
      return (18U << 26U) | (static_cast<std::uint32_t>(disp) & 0x03FFFFFCU) | 1U;
    };
    const auto ppc_bne = [](std::int16_t disp) noexcept {
      return (16U << 26U) | (4U << 21U) | (2U << 16U) |
             (static_cast<std::uint16_t>(disp) & 0xFFFCU);
    };

    const std::array<std::uint32_t, 10> um_entry = {
        ppc_mflr_r0,
        PpcStw(0U, 1U, 8),
        ppc_stwu_r1_m32,
        ppc_bl(0xF4),  // 0x2000000C + 0xF4 = 0x20000100
        PpcAddis(8U, 0U, 0x2001),
        PpcStw(3U, 8U, 0),
        PpcAddi(1U, 1U, 0x20),
        PpcLwz(0U, 1U, 8),
        ppc_mtlr_r0,
        ppc_blr,
    };
    WriteGuestWords(fx.mem, um_code_phys_va + 0x000U, um_entry);

    std::array<std::uint32_t, 14> um_pinvoke_thunk{};
    for (std::size_t i = 0U; i < 10U; ++i) {
      um_pinvoke_thunk[i] = ppc_nop;
    }
    um_pinvoke_thunk[10] = PpcAddis(0U, 0U, 0x0042);  // lis r0, 0x42
    um_pinvoke_thunk[11] = ppc_sc;
    um_pinvoke_thunk[12] = PpcAddi(3U, 3U, 7);
    um_pinvoke_thunk[13] = ppc_blr;
    WriteGuestWords(fx.mem, um_code_phys_va + 0x100U, um_pinvoke_thunk);

    const std::array<std::uint32_t, 2> um_exit_stub = {
        0x3C00FFFFU,  // lis r0, -1
        ppc_sc,
    };
    WriteGuestWords(fx.mem, um_code_phys_va + 0x300U, um_exit_stub);

    // Build KernelMode TrapHandler (r3=0, r4=KTRAP_FRAME*):
    //   if ((uint32_t)KTRAP_FRAME.r[0] == 0x00420000):
    //     KTRAP_FRAME.r[3] += 100; return;
    //   else:
    //     KeContextFromKframes(trap_frame, out_ctx_va);
    //     KeLeaveUserMode(0x1337);
    const std::uint32_t trap_va =
        fx.mem.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kExecuteReadWrite);
    REQUIRE(trap_va != 0U);
    const std::uint32_t out_ctx_va = fx.scratch + 0x2400U;
    fx.mem.ZeroGuest(out_ctx_va, 0x200U);

    const std::uint32_t fn_ctx = exp_ctx_from_kf->guest_address;
    const std::uint32_t fn_leave = exp_leave_um->guest_address;
    const std::array<std::uint32_t, 32> trap_handler = {
        ppc_mflr_r0,
        PpcStw(0U, 1U, 8),
        ppc_stwu_r1_m64,
        PpcStw(31U, 1U, 0x38),
        PpcOri(31U, 4U, 0U),       // r31 = trap_frame_va
        PpcLwz(5U, 31U, 0x54),     // low32 of KTRAP_FRAME.r[0]
        PpcAddis(6U, 0U, 0x0042),  // 0x00420000
        ppc_cmpw_r5_r6,            // idx 7
        ppc_bne(36),               // idx 8 -> branch +36B to idx 17 (exit path)
        PpcLwz(7U, 31U, 0x6C),     // idx 9: low32 of KTRAP_FRAME.r[3]
        PpcAddi(7U, 7U, 100),      // idx 10
        PpcStw(7U, 31U, 0x6C),     // idx 11
        PpcLwz(31U, 1U, 0x38),     // idx 12
        PpcAddi(1U, 1U, 0x40),     // idx 13
        PpcLwz(0U, 1U, 8),         // idx 14
        ppc_mtlr_r0,               // idx 15
        ppc_blr,                   // idx 16
        // Exit path (idx 17):
        PpcOri(3U, 31U, 0U),  // r3 = trap_frame_va
        PpcAddis(4U, 0U, static_cast<std::int16_t>(out_ctx_va >> 16U)),
        PpcOri(4U, 4U, static_cast<std::uint16_t>(out_ctx_va & 0xFFFFU)),
        PpcAddis(12U, 0U, static_cast<std::int16_t>(fn_ctx >> 16U)),
        PpcOri(12U, 12U, static_cast<std::uint16_t>(fn_ctx & 0xFFFFU)),
        ppc_mtctr_r12,
        ppc_bctrl,  // KeContextFromKframes(trap_frame, out_ctx_va)
        PpcAddi(3U, 0U, 0x1337),
        PpcAddis(12U, 0U, static_cast<std::int16_t>(fn_leave >> 16U)),
        PpcOri(12U, 12U, static_cast<std::uint16_t>(fn_leave & 0xFFFFU)),
        ppc_mtctr_r12,
        ppc_bctrl,  // KeLeaveUserMode(0x1337)
        PpcLwz(31U, 1U, 0x38),
        PpcAddi(1U, 1U, 0x40),
        ppc_blr,
    };
    WriteGuestWords(fx.mem, trap_va, trap_handler);

    // Prepare initial UserMode CONTEXT (ContextFlags=0, Iar=0x20000000, Lr=0x20000300,
    // Sp=0x2001F000, r3=40).
    const std::uint32_t init_ctx_va = fx.scratch + 0x2000U;
    fx.mem.ZeroGuest(init_ctx_va, 0x200U);
    fx.mem.Write<std::uint32_t>(init_ctx_va + 0x008U, 0x20000000U);                // Iar
    fx.mem.Write<std::uint32_t>(init_ctx_va + 0x00CU, 0x20000300U);                // Lr (exit stub)
    fx.mem.Write<std::uint64_t>(init_ctx_va + 0x018U + (1U * 8U), 0x2001F000ULL);  // r1 (SP)
    fx.mem.Write<std::uint64_t>(init_ctx_va + 0x018U + (3U * 8U), 40ULL);          // r3

    std::uint32_t create_um_status = 0xFFFFFFFFU;
    std::uint32_t delete_um_status = 0xFFFFFFFFU;
    std::uint32_t alias_word = 0U;
    std::uint32_t run1_status = 0U;
    std::uint32_t run2_status = 0U;
    auto thr = MakeObject<XHostThread>(&fx.ks, "s9-usermode-worker", [&](XHostThread& /*self*/) {
      auto ctx = fx.MakeCtx({0U, page_dir_va});
      KeCreateUserMode(fx.ks, ctx);
      create_um_status = static_cast<std::uint32_t>(ctx.r[3]);
      if (create_um_status != x_status_success) {
        return 1U;
      }

      ctx = fx.MakeCtx({});
      KeFlushUserModeCurrentTb(fx.ks, ctx);

      // Verify zero-copy alias at 0x20000000 / 0x20010000.
      alias_word = fx.mem.Read<std::uint32_t>(0x20000300U);

      // First UserMode run.
      ctx = fx.MakeCtx({init_ctx_va, trap_va, 0U, 0U});
      KeEnterUserMode(fx.ks, ctx);
      run1_status = static_cast<std::uint32_t>(ctx.r[3]);

      // Simulate .NET CF JIT `icbi` invalidating the shared page containing the exit stub, then
      // re-enter UserMode with r3=50 to verify SMC-safe recompilation of `lis r0, -1; sc`.
      (void)fx.backend.InvalidateGuestRange(0x20000300U, 0x1000U);
      fx.mem.Write<std::uint64_t>(init_ctx_va + 0x018U + (3U * 8U), 50ULL);
      ctx = fx.MakeCtx({init_ctx_va, trap_va, 0U, 0U});
      KeEnterUserMode(fx.ks, ctx);
      run2_status = static_cast<std::uint32_t>(ctx.r[3]);

      ctx = fx.MakeCtx({0U});
      KeDeleteUserMode(fx.ks, ctx);
      delete_um_status = static_cast<std::uint32_t>(ctx.r[3]);
      return 0U;
    });
    REQUIRE(thr->Create(/*register_in_kernel=*/true));
    thr->Join();

    CHECK(create_um_status == x_status_success);
    CHECK(delete_um_status == x_status_success);
    CHECK(alias_word == 0x3C00FFFFU);
    CHECK(run1_status == 0x1337U);
    CHECK(run2_status == 0x1337U);
    // Second run stored (50 + 100 + 7) = 157 into zero-copy data page 0x20010000 (um_data_phys_va).
    CHECK(fx.mem.Read<std::uint32_t>(um_data_phys_va) == 157U);
    // KeContextFromKframes copied exit-stub Iar (0x20000308) and r3 (157) into out_ctx_va.
    CHECK(fx.mem.Read<std::uint32_t>(out_ctx_va + 0x008U) == 0x20000308U);
    CHECK(fx.mem.Read<std::uint64_t>(out_ctx_va + 0x018U + (3U * 8U)) == 157ULL);
    // KeDeleteUserMode cleared SPT for 0x20000000.
    CHECK(!fx.mem.shadow_page_table().LoadAddress(0x20000000U).IsAllocated());

    REQUIRE(fx.mem.Deallocate(trap_va));
    REQUIRE(fx.mem.Deallocate(pt_va));
    REQUIRE(fx.mem.Deallocate(um_code_phys_va));
    REQUIRE(fx.mem.Deallocate(um_data_phys_va));
    CHECK(fx.ks.object_table().ActiveHandleCount() == 0U);
  }
}

TEST_CASE("Sprint 9 Wave 3 NT self-suspend, remote PASSIVE_LEVEL suspend, and XUsbcam ordinals",
          "[kernel][xboxkrnl][sprint9]") {
  XboxkrnlFixture fx;

  const auto dispatch_krnl_by_name = [&](std::string_view name, xello::cpu::ppc::PPCContext& ctx) {
    const ExportEntry* entry = fx.ks.export_resolver().FindExportByName("xboxkrnl.exe", name);
    if (entry == nullptr || !entry->implemented || entry->hle_id == 0U) {
      return 0xFFFFFFFFU;
    }
    fx.ks.hle_dispatcher().DispatchExternCall(
        &ctx, HleThunkDispatcher::hle_extern_id_base | static_cast<std::uint64_t>(entry->hle_id));
    return static_cast<std::uint32_t>(ctx.r[3]);
  };

  // 1. NtSuspendThread(self) & KeSuspendThread(self) block the calling guest thread until resumed.
  {
    const std::uint32_t prev_ptr = fx.scratch + 0x000U;
    const std::uint32_t res_prev_ptr = fx.scratch + 0x004U;
    fx.mem.Write<std::uint32_t>(prev_ptr, 0xAAAAAAAAU);
    fx.mem.Write<std::uint32_t>(res_prev_ptr, 0xBBBBBBBBU);

    std::atomic<std::uint32_t> self_handle{0U};
    std::atomic<bool> about_to_self_suspend{false};
    std::atomic<std::uint32_t> resumed_stage{0U};
    std::uint32_t nt_suspend_ret = 0xFFFFFFFFU;
    std::uint32_t ke_suspend_ret = 0xFFFFFFFFU;

    auto worker = MakeObject<XHostThread>(&fx.ks, "s9-self-suspend", [&](XHostThread& self) {
      while (self_handle.load(std::memory_order_acquire) == 0U) {
        std::this_thread::yield();
      }
      about_to_self_suspend.store(true, std::memory_order_release);
      auto ctx = fx.MakeCtx({self_handle.load(std::memory_order_acquire), prev_ptr});
      ctx.r[13] = self.kpcr_guest_addr();
      NtSuspendThread(fx.ks, ctx);
      nt_suspend_ret = static_cast<std::uint32_t>(ctx.r[3]);
      resumed_stage.store(1U, std::memory_order_release);

      // Nested self-suspend via KeSuspendThread(kthread_guest_addr) after external Suspend() -> 2.
      (void)self.Suspend();
      ctx = fx.MakeCtx({self.kthread_guest_addr()});
      ctx.r[13] = self.kpcr_guest_addr();
      KeSuspendThread(fx.ks, ctx);
      ke_suspend_ret = static_cast<std::uint32_t>(ctx.r[3]);
      resumed_stage.store(2U, std::memory_order_release);
      return 0U;
    });
    REQUIRE(worker->Create(/*register_in_kernel=*/true));

    std::uint32_t h_worker = 0U;
    REQUIRE(fx.ks.object_table().AddHandle(worker, &h_worker) == x_status_success);
    self_handle.store(h_worker, std::memory_order_release);

    const auto wait_until = [](auto&& pred) {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
      while (!pred() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      return pred();
    };
    REQUIRE(wait_until([&]() {
      return about_to_self_suspend.load(std::memory_order_acquire) && worker->IsSuspendedFast();
    }));
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(resumed_stage.load(std::memory_order_acquire) == 0U);
    CHECK(fx.mem.Read<std::uint32_t>(prev_ptr) == 0U);

    // Resume from NtSuspendThread(self).
    auto main_ctx = fx.MakeCtx({h_worker, res_prev_ptr});
    NtResumeThread(fx.ks, main_ctx);
    CHECK(static_cast<std::uint32_t>(main_ctx.r[3]) == x_status_success);
    CHECK(fx.mem.Read<std::uint32_t>(res_prev_ptr) == 1U);

    REQUIRE(wait_until([&]() {
      return resumed_stage.load(std::memory_order_acquire) == 1U && worker->suspend_count() == 2U;
    }));
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(resumed_stage.load(std::memory_order_acquire) == 1U);

    // First KeResumeThread decrements 2 -> 1; worker must stay suspended.
    main_ctx = fx.MakeCtx({worker->kthread_guest_addr()});
    KeResumeThread(fx.ks, main_ctx);
    CHECK(static_cast<std::uint32_t>(main_ctx.r[3]) == 2U);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(resumed_stage.load(std::memory_order_acquire) == 1U);

    // Second KeResumeThread decrements 1 -> 0; worker wakes and finishes.
    main_ctx = fx.MakeCtx({worker->kthread_guest_addr()});
    KeResumeThread(fx.ks, main_ctx);
    CHECK(static_cast<std::uint32_t>(main_ctx.r[3]) == 1U);

    worker->Join();
    CHECK(nt_suspend_ret == x_status_success);
    CHECK(ke_suspend_ret == 1U);
    CHECK(resumed_stage.load(std::memory_order_acquire) == 2U);

    main_ctx = fx.MakeCtx({h_worker});
    NtClose(fx.ks, main_ctx);
    CHECK(static_cast<std::uint32_t>(main_ctx.r[3]) == x_status_success);
  }

  // 2. Remote NtSuspendThread defers while target is at DISPATCH_LEVEL (IRQL=2) and pauses
  //    immediately upon KfLowerIrql(0) at the clean PASSIVE_LEVEL HLE boundary.
  {
    std::atomic<bool> at_dispatch_level{false};
    std::atomic<bool> remote_suspend_issued{false};
    std::atomic<bool> ran_while_irql_high{false};
    std::atomic<bool> woke_after_lower_irql{false};
    std::uint32_t old_irql = 0xFFU;

    auto worker = MakeObject<XHostThread>(&fx.ks, "s9-remote-suspend", [&](XHostThread& self) {
      auto ctx = fx.MakeCtx({});
      ctx.r[13] = self.kpcr_guest_addr();
      old_irql = dispatch_krnl_by_name("KeRaiseIrqlToDpcLevel", ctx);
      at_dispatch_level.store(true, std::memory_order_release);

      while (!remote_suspend_issued.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      // Dispatch an HLE call while IRQL==2: must NOT block while holding DISPATCH_LEVEL!
      ctx = fx.MakeCtx({});
      ctx.r[13] = self.kpcr_guest_addr();
      (void)dispatch_krnl_by_name("KeGetCurrentProcessType", ctx);
      ran_while_irql_high.store(true, std::memory_order_release);

      // Lower IRQL back to PASSIVE_LEVEL (KfLowerIrql): DispatchExternCall must suspend!
      ctx = fx.MakeCtx({0U});
      ctx.r[13] = self.kpcr_guest_addr();
      (void)dispatch_krnl_by_name("KfLowerIrql", ctx);
      woke_after_lower_irql.store(true, std::memory_order_release);
      return 0U;
    });
    REQUIRE(worker->Create(/*register_in_kernel=*/true));

    std::uint32_t h_worker = 0U;
    REQUIRE(fx.ks.object_table().AddHandle(worker, &h_worker) == x_status_success);

    const auto wait_until = [](auto&& pred) {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
      while (!pred() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      return pred();
    };
    REQUIRE(wait_until([&]() { return at_dispatch_level.load(std::memory_order_acquire); }));
    CHECK(old_irql == 0U);
    CHECK(worker->CurrentIrql() == 2U);

    auto main_ctx = fx.MakeCtx({h_worker, 0U});
    NtSuspendThread(fx.ks, main_ctx);
    CHECK(static_cast<std::uint32_t>(main_ctx.r[3]) == x_status_success);
    remote_suspend_issued.store(true, std::memory_order_release);

    REQUIRE(wait_until([&]() { return ran_while_irql_high.load(std::memory_order_acquire); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    CHECK_FALSE(woke_after_lower_irql.load(std::memory_order_acquire));

    main_ctx = fx.MakeCtx({h_worker, 0U});
    NtResumeThread(fx.ks, main_ctx);
    CHECK(static_cast<std::uint32_t>(main_ctx.r[3]) == x_status_success);

    worker->Join();
    CHECK(woke_after_lower_irql.load(std::memory_order_acquire));

    main_ctx = fx.MakeCtx({h_worker});
    NtClose(fx.ks, main_ctx);
    CHECK(static_cast<std::uint32_t>(main_ctx.r[3]) == x_status_success);
  }

  // 3. Terminate() cleanly wakes a self-suspended thread with zero handle leaks.
  {
    std::atomic<std::uint32_t> self_handle{0U};
    auto worker = MakeObject<XHostThread>(&fx.ks, "s9-term-suspended", [&](XHostThread& self) {
      while (self_handle.load(std::memory_order_acquire) == 0U) {
        std::this_thread::yield();
      }
      auto ctx = fx.MakeCtx({self_handle.load(std::memory_order_acquire), 0U});
      ctx.r[13] = self.kpcr_guest_addr();
      NtSuspendThread(fx.ks, ctx);
      return self.exit_code();
    });
    REQUIRE(worker->Create(/*register_in_kernel=*/true));
    std::uint32_t h_worker = 0U;
    REQUIRE(fx.ks.object_table().AddHandle(worker, &h_worker) == x_status_success);
    self_handle.store(h_worker, std::memory_order_release);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!worker->IsSuspendedFast() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(worker->IsSuspendedFast());

    worker->Terminate(0xCAFEU);
    worker->Join();
    CHECK(worker->exit_code() == 0xCAFEU);

    auto main_ctx = fx.MakeCtx({h_worker});
    NtClose(fx.ks, main_ctx);
    CHECK(static_cast<std::uint32_t>(main_ctx.r[3]) == x_status_success);
  }

  // 4. Xbox Live Vision camera ordinals 0x021A..0x0223 (XUsbcam*).
  {
    const auto dispatch_krnl = [&](std::uint16_t ordinal, xello::cpu::ppc::PPCContext& ctx) {
      const ExportEntry* entry = fx.ks.export_resolver().FindExport("xboxkrnl.exe", ordinal);
      REQUIRE(entry != nullptr);
      REQUIRE(entry->implemented);
      REQUIRE(entry->hle_id != 0U);
      fx.ks.hle_dispatcher().DispatchExternCall(
          &ctx, HleThunkDispatcher::hle_extern_id_base | static_cast<std::uint64_t>(entry->hle_id));
      return static_cast<std::uint32_t>(ctx.r[3]);
    };
    const std::uint32_t cam_handle_ptr = fx.scratch + 0x100U;
    fx.mem.Write<std::uint32_t>(cam_handle_ptr, 0xDEADBEEFU);

    auto ctx = fx.MakeCtx({});
    CHECK(dispatch_krnl(0x021DU, ctx) == 0U);  // XUsbcamGetState -> XUSBCAM_STATE_NOT_CONNECTED

    ctx = fx.MakeCtx({fx.scratch + 0x200U, 0x4B000U, cam_handle_ptr});
    CHECK(dispatch_krnl(0x0222U, ctx) ==
          0x0000048FU);  // XUsbcamCreate -> ERROR_DEVICE_NOT_CONNECTED
    CHECK(fx.mem.Read<std::uint32_t>(cam_handle_ptr) == 0U);

    ctx = fx.MakeCtx({0U});
    CHECK(dispatch_krnl(0x0223U, ctx) == 0U);  // XUsbcamDestroy -> ERROR_SUCCESS

    for (const std::uint16_t ord :
         {std::uint16_t{0x021AU}, std::uint16_t{0x021BU}, std::uint16_t{0x021CU},
          std::uint16_t{0x021EU}, std::uint16_t{0x021FU}, std::uint16_t{0x0220U},
          std::uint16_t{0x0221U}}) {
      ctx = fx.MakeCtx({});
      CHECK(dispatch_krnl(ord, ctx) == 0x0000048FU);
    }
    CHECK(fx.ks.hle_dispatcher().UniqueUnimplementedCount() == 0U);
  }

  CHECK(fx.ks.object_table().ActiveHandleCount() == 0U);
}

TEST_CASE("Sprint10 WaitCoordinator 32-thread thundering-herd elimination & lock-free fast paths",
          "[kernel][xboxkrnl][sync][sprint10]") {
  XboxkrnlFixture fx;
  WaitCoordinator& coord = fx.ks.wait_coordinator();

  // 1. Lock-free uncontended fast paths (0 broadcasts, 0 targeted wakes).
  {
    auto ev_auto = MakeObject<XEvent>(&fx.ks);
    auto ev_manual = MakeObject<XEvent>(&fx.ks);
    auto sem = MakeObject<XSemaphore>(&fx.ks);
    auto mut = MakeObject<XMutant>(&fx.ks);
    REQUIRE(ev_auto->Initialize(EventType::kSynchronizationEvent, false));
    REQUIRE(ev_manual->Initialize(EventType::kNotificationEvent, false));
    REQUIRE(sem->Initialize(0, 16));
    REQUIRE(mut->Initialize(false));

    coord.ResetStatsForTesting();
    for (int i = 0; i < 2000; ++i) {
      CHECK(ev_auto->Wait(0ULL) == x_status_timeout);
      CHECK(ev_auto->Set() == 0);
      CHECK(ev_auto->Set() == 1);
      CHECK(ev_auto->Wait(0ULL) == x_status_wait_0);
      CHECK(ev_auto->Wait(0ULL) == x_status_timeout);

      CHECK(ev_manual->Set() == 0);
      CHECK(ev_manual->Wait(0ULL) == x_status_wait_0);
      CHECK(ev_manual->Wait(0ULL) == x_status_wait_0);
      CHECK(ev_manual->Reset() == 1);
      CHECK(ev_manual->Reset() == 0);

      std::int32_t prev = -1;
      CHECK(sem->Wait(0ULL) == x_status_timeout);
      CHECK(sem->Release(2, &prev) == x_status_success);
      CHECK(prev == 0);
      CHECK(sem->Wait(0ULL) == x_status_wait_0);
      CHECK(sem->Wait(0ULL) == x_status_wait_0);
      CHECK(sem->Wait(0ULL) == x_status_timeout);

      CHECK(mut->Wait(0ULL) == x_status_wait_0);
      CHECK(mut->Wait(0ULL) == x_status_wait_0);  // recursive
      CHECK(mut->ReleaseMutant(0U, false, false, &prev) == x_status_success);
      CHECK(prev == -1);
      CHECK(mut->ReleaseMutant(0U, false, false, &prev) == x_status_success);
      CHECK(prev == 0);
    }
    CHECK(coord.broadcast_wake_count() == 0U);
    CHECK(coord.targeted_wake_count() == 0U);
  }

  // 2. 32-thread thundering-herd test:
  //    - 30 sleeping threads each blocked on their own distinct auto-reset XEvent
  //    - 1 registered XHostThread sleeping in DelayExecution(500 ms)
  //    - 1 active worker thread ping-ponging 300 times on active_ev <-> ack_ev
  //    Verify 0 global broadcasts and strictly targeted wakeups (~600, NOT 31 * 600 = 18,600)!
  {
    constexpr std::size_t k_idle_waiters = 30U;
    std::vector<ObjectRef<XEvent>> idle_events;
    idle_events.reserve(k_idle_waiters);
    for (std::size_t i = 0U; i < k_idle_waiters; ++i) {
      auto ev = MakeObject<XEvent>(&fx.ks);
      REQUIRE(ev->Initialize(EventType::kSynchronizationEvent, false));
      idle_events.push_back(std::move(ev));
    }

    auto active_ev = MakeObject<XEvent>(&fx.ks);
    auto ack_ev = MakeObject<XEvent>(&fx.ks);
    REQUIRE(active_ev->Initialize(EventType::kSynchronizationEvent, false));
    REQUIRE(ack_ev->Initialize(EventType::kSynchronizationEvent, false));

    std::atomic<std::uint32_t> ready_count{0U};
    std::vector<std::thread> idle_threads;
    idle_threads.reserve(k_idle_waiters);
    for (std::size_t i = 0U; i < k_idle_waiters; ++i) {
      idle_threads.emplace_back([&, i]() {
        ready_count.fetch_add(1U, std::memory_order_release);
        const std::uint32_t st = idle_events[i]->Wait();
        CHECK(st == x_status_wait_0);
      });
    }

    std::atomic<bool> sleeper_entered{false};
    auto sleeper_thread = MakeObject<XHostThread>(
        &fx.ks, "s10-delay-sleeper", [&](XHostThread& self) -> std::uint32_t {
          sleeper_entered.store(true, std::memory_order_release);
          // 500 ms relative NT interval (interrupted cleanly via Terminate() at end of test).
          return self.DelayExecution(/*alertable=*/true, -5'000'000LL);
        });
    REQUIRE(sleeper_thread->Create(/*register_in_kernel=*/true));

    constexpr std::uint32_t k_ping_pongs = 300U;
    std::atomic<bool> ping_pong_ready{false};
    std::thread active_worker([&]() {
      ping_pong_ready.store(true, std::memory_order_release);
      for (std::uint32_t i = 0U; i < k_ping_pongs; ++i) {
        const std::uint32_t st = active_ev->Wait();
        REQUIRE(st == x_status_wait_0);
        (void)ack_ev->Set();
      }
    });

    while (ready_count.load(std::memory_order_acquire) < k_idle_waiters ||
           !sleeper_entered.load(std::memory_order_acquire) ||
           !ping_pong_ready.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    // Give all 31 sleeping threads a moment to park inside their WaiterParkStates.
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    coord.ResetStatsForTesting();
    for (std::uint32_t i = 0U; i < k_ping_pongs; ++i) {
      (void)active_ev->Set();
      REQUIRE(ack_ev->Wait() == x_status_wait_0);
    }

    const std::uint64_t broadcasts = coord.broadcast_wake_count();
    const std::uint64_t targeted = coord.targeted_wake_count();
    CAPTURE(broadcasts, targeted);
    CHECK(broadcasts == 0U);
    // At most 2 targeted wakes per ping-pong (1 for active_ev + 1 for ack_ev), ZERO wakes of
    // the 30 idle waiters or the DelayExecution sleeper!
    CHECK(targeted <= static_cast<std::uint64_t>(k_ping_pongs) * 2U + 4U);

    active_worker.join();
    sleeper_thread->Terminate(0U);
    sleeper_thread->Join();
    sleeper_thread->MarkDetached();
    for (auto& ev : idle_events) {
      (void)ev->Set();
    }
    for (auto& thr : idle_threads) {
      thr.join();
    }
  }

  CHECK(fx.ks.object_table().ActiveHandleCount() == 0U);
}

TEST_CASE("Sprint10 6-thread contention stress across WaitAll/WaitAny relay, Sem, Mutant, CS, RW",
          "[kernel][xboxkrnl][sync][sprint10]") {
  XboxkrnlFixture fx;
  WaitCoordinator& coord = fx.ks.wait_coordinator();
  coord.ResetStatsForTesting();

  // 1. WaitAll + WaitAny coexistence & Wake-One relay on auto-reset events (zero starvation).
  {
    auto ev_a = MakeObject<XEvent>(&fx.ks);
    auto ev_b = MakeObject<XEvent>(&fx.ks);
    REQUIRE(ev_a->Initialize(EventType::kSynchronizationEvent, false));
    REQUIRE(ev_b->Initialize(EventType::kSynchronizationEvent, false));

    std::atomic<bool> wait_all_done{false};
    std::atomic<bool> wait_any_done{false};

    // WaitAll parks FIRST on ev_a (with ev_b unsignaled), WaitAny parks SECOND on ev_a.
    std::thread t_all([&]() {
      XObject* objs[2] = {ev_a.Get(), ev_b.Get()};
      const std::uint32_t st = XObject::WaitMultiple(objs, /*wait_all=*/true, 2'000'000'000ULL);
      CHECK(st == x_status_wait_0);
      wait_all_done.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    std::thread t_any([&]() {
      const std::uint32_t st = ev_a->Wait(2'000'000'000ULL);
      CHECK(st == x_status_wait_0);
      wait_any_done.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    // Signaling ONLY ev_a must still wake t_any even though t_all sits at the head of ev_a's list!
    (void)ev_a->Set();
    const auto start = std::chrono::steady_clock::now();
    while (!wait_any_done.load(std::memory_order_acquire) &&
           (std::chrono::steady_clock::now() - start) < std::chrono::seconds(2)) {
      std::this_thread::yield();
    }
    REQUIRE(wait_any_done.load(std::memory_order_acquire));
    CHECK_FALSE(wait_all_done.load(std::memory_order_acquire));

    // Now signal BOTH ev_a and ev_b so t_all completes cleanly!
    (void)ev_a->Set();
    (void)ev_b->Set();
    t_any.join();
    t_all.join();
    REQUIRE(wait_all_done.load(std::memory_order_acquire));
  }

  // 2. 6-thread semaphore producer/consumer + mutant mutual exclusion + CS + RWLock stress.
  {
    constexpr std::uint32_t k_threads = 6U;
    constexpr std::uint32_t k_iters = 400U;

    auto sem = MakeObject<XSemaphore>(&fx.ks);
    auto mut = MakeObject<XMutant>(&fx.ks);
    REQUIRE(sem->Initialize(0, static_cast<std::int32_t>(k_threads * k_iters)));
    REQUIRE(mut->Initialize(false));

    const std::uint32_t cs_ptr = fx.scratch + 0x200U;
    const std::uint32_t rw_ptr = fx.scratch + 0x280U;
    const std::uint32_t spin_ptr = fx.scratch + 0x2C0U;
    fx.mem.Write<std::uint32_t>(spin_ptr, 0U);
    {
      auto init_cs_ctx = fx.MakeCtx({cs_ptr});
      RtlInitializeCriticalSection(fx.ks, init_cs_ctx);
      auto init_rw_ctx = fx.MakeCtx({rw_ptr});
      ExInitializeReadWriteLock(fx.ks, init_rw_ctx);
    }

    std::uint64_t mut_counter = 0ULL;
    std::uint64_t cs_counter = 0ULL;
    std::uint64_t rw_counter = 0ULL;
    std::uint64_t spin_counter = 0ULL;
    std::atomic<std::uint64_t> sem_consumed{0ULL};

    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (std::uint32_t tid = 0U; tid < k_threads; ++tid) {
      workers.emplace_back([&, tid]() {
        for (std::uint32_t i = 0U; i < k_iters; ++i) {
          // Mutant mutual exclusion + recursion.
          REQUIRE(mut->Wait() == x_status_wait_0);
          REQUIRE(mut->Wait() == x_status_wait_0);
          ++mut_counter;
          REQUIRE(mut->ReleaseMutant() == x_status_success);
          REQUIRE(mut->ReleaseMutant() == x_status_success);

          // Critical section mutual exclusion (reset r3 since Enter overwrites r3 with status).
          auto enter_cs_ctx = fx.MakeCtx({cs_ptr});
          RtlEnterCriticalSection(fx.ks, enter_cs_ctx);
          ++cs_counter;
          auto leave_cs_ctx = fx.MakeCtx({cs_ptr});
          RtlLeaveCriticalSection(fx.ks, leave_cs_ctx);

          // RW lock (writers on even tid, readers on odd tid).
          if ((tid & 1U) == 0U) {
            auto acq_rw_ctx = fx.MakeCtx({rw_ptr});
            ExAcquireReadWriteLockExclusive(fx.ks, acq_rw_ctx);
            ++rw_counter;
            auto rel_rw_ctx = fx.MakeCtx({rw_ptr});
            ExReleaseReadWriteLock(fx.ks, rel_rw_ctx);
          } else {
            auto acq_rw_ctx = fx.MakeCtx({rw_ptr});
            ExAcquireReadWriteLockShared(fx.ks, acq_rw_ctx);
            const std::uint64_t snap = rw_counter;
            (void)snap;
            auto rel_rw_ctx = fx.MakeCtx({rw_ptr});
            ExReleaseReadWriteLock(fx.ks, rel_rw_ctx);
          }

          // Adaptive guest spinlock.
          auto acq_spin_ctx = fx.MakeCtx({spin_ptr});
          KeAcquireSpinLockAtRaisedIrql(fx.ks, acq_spin_ctx);
          ++spin_counter;
          auto rel_spin_ctx = fx.MakeCtx({spin_ptr});
          KeReleaseSpinLockFromRaisedIrql(fx.ks, rel_spin_ctx);

          // Semaphore producer/consumer token conservation.
          if ((tid & 1U) == 0U) {
            REQUIRE(sem->Release(1) == x_status_success);
          } else {
            REQUIRE(sem->Wait() == x_status_wait_0);
            sem_consumed.fetch_add(1ULL, std::memory_order_relaxed);
          }
        }
      });
    }
    for (auto& w : workers) {
      w.join();
    }

    CHECK(mut_counter == static_cast<std::uint64_t>(k_threads) * k_iters);
    CHECK(cs_counter == static_cast<std::uint64_t>(k_threads) * k_iters);
    CHECK(rw_counter == static_cast<std::uint64_t>(k_threads / 2U) * k_iters);
    CHECK(spin_counter == static_cast<std::uint64_t>(k_threads) * k_iters);
    CHECK(sem_consumed.load() == static_cast<std::uint64_t>(k_threads / 2U) * k_iters);
    CHECK(sem->current_count() == 0);
    CHECK(coord.broadcast_wake_count() == 0U);
  }

  // 3. Verify Special vs Normal Kernel APC delivery on LeaveGuardedRegion, KfReleaseSpinLock,
  //    and KeLeaveCriticalRegion with HasPendingApcsFast() fast path intact (`Field Note #24` /
  //    `KRN-NEW-04`).
  {
    const std::uint32_t apc_spin_ptr = fx.scratch + 0x300U;
    const std::uint32_t kapc_ptr = fx.scratch + 0x320U;
    fx.mem.Write<std::uint32_t>(apc_spin_ptr, 0U);
    fx.mem.Write<std::uint8_t>(kapc_ptr + 1U, 1U);

    std::atomic<int> special_apc_hits{0};
    auto thr = MakeObject<XHostThread>(
        &fx.ks, "s10-apc-leave-cr", [&](XHostThread& self) -> std::uint32_t {
          auto ctx = fx.MakeCtx({});
          // Fast path when pending_apc_count == 0.
          CHECK_FALSE(self.HasPendingApcsFast());
          KeEnterCriticalRegion(fx.ks, ctx);
          KeLeaveCriticalRegion(fx.ks, ctx);

          // Special Kernel APC (routine == 0, apc_mode == 0): blocked by EnterGuardedRegion(),
          // delivered immediately by LeaveGuardedRegion().
          self.EnterGuardedRegion();
          self.EnqueueHostApc([&]() { special_apc_hits.fetch_add(1, std::memory_order_acq_rel); },
                              /*apc_mode=*/0U);
          CHECK(self.HasPendingApcsFast());
          CHECK(self.DeliverPendingApcs(/*include_user_apcs=*/false) == 0U);
          CHECK(special_apc_hits.load(std::memory_order_acquire) == 0);
          self.LeaveGuardedRegion();
          CHECK(special_apc_hits.load(std::memory_order_acquire) == 1);
          CHECK_FALSE(self.HasPendingApcsFast());

          // Special Kernel APC blocked at DISPATCH_LEVEL (IRQL 2 via KfAcquireSpinLock),
          // delivered immediately when KfReleaseSpinLock lowers IRQL back to 0.
          auto spin_ctx = fx.MakeCtx({apc_spin_ptr});
          KfAcquireSpinLock(fx.ks, spin_ctx);
          const auto old_irql = static_cast<std::uint8_t>(spin_ctx.r[3]);
          CHECK(self.CurrentIrql() == 2U);
          self.EnqueueHostApc([&]() { special_apc_hits.fetch_add(1, std::memory_order_acq_rel); },
                              /*apc_mode=*/0U);
          CHECK(self.DeliverPendingApcs(/*include_user_apcs=*/false) == 0U);
          CHECK(special_apc_hits.load(std::memory_order_acquire) == 1);
          auto rel_ctx = fx.MakeCtx({apc_spin_ptr, old_irql});
          KfReleaseSpinLock(fx.ks, rel_ctx);
          CHECK(self.CurrentIrql() == 0U);
          CHECK(special_apc_hits.load(std::memory_order_acquire) == 2);

          // Normal Kernel APC (routine != 0, apc_mode == 0): blocked by KeEnterCriticalRegion(),
          // popped & KAPC.enqueued cleared immediately by KeLeaveCriticalRegion().
          KeEnterCriticalRegion(fx.ks, ctx);
          self.EnqueueApc(/*routine=*/0x82000100U, 0U, 0U, 0U, /*kernel_routine=*/0U, kapc_ptr,
                          /*apc_mode=*/0U);
          CHECK(self.HasPendingApcsFast());
          CHECK(self.DeliverPendingApcs(/*include_user_apcs=*/false) == 0U);
          CHECK(fx.mem.Read<std::uint8_t>(kapc_ptr + 1U) == 1U);
          KeLeaveCriticalRegion(fx.ks, ctx);
          CHECK_FALSE(self.HasPendingApcsFast());
          CHECK(fx.mem.Read<std::uint8_t>(kapc_ptr + 1U) == 0U);
          return 0U;
        });
    REQUIRE(thr->Create(/*register_in_kernel=*/true));
    thr->Join();
    thr->MarkDetached();
    CHECK(special_apc_hits.load(std::memory_order_acquire) == 2);
  }

  CHECK(fx.ks.object_table().ActiveHandleCount() == 0U);
}

TEST_CASE(
    "Sprint 11: XeCrypt MD5, SHA-256/384/512, HMAC-MD5/SHA1, DES/3DES, and AES-CBC edge cases",
    "[kernel][xboxkrnl][crypto][sprint11]") {
  XboxkrnlFixture fx;

  // Verify all 37 newly added Sprint #11 retail xboxkrnl.exe ordinals are registered.
  constexpr std::pair<std::uint16_t, const char*> k_new_ordinals[] = {
      {0x00E9U, "NtQueryIoCompletion"},  {0x0139U, "_scprintf"},
      {0x013CU, "_scwprintf"},           {0x013EU, "swprintf"},
      {0x014CU, "_vscprintf"},           {0x014FU, "_vscwprintf"},
      {0x0150U, "_vsnwprintf"},          {0x0175U, "XeCryptDesKey"},
      {0x0176U, "XeCryptDesEcb"},        {0x0177U, "XeCryptDesCbc"},
      {0x0178U, "XeCryptDes3Key"},       {0x0179U, "XeCryptDes3Ecb"},
      {0x017AU, "XeCryptDes3Cbc"},       {0x017BU, "XeCryptHmacMd5Init"},
      {0x017CU, "XeCryptHmacMd5Update"}, {0x017DU, "XeCryptHmacMd5Final"},
      {0x017EU, "XeCryptHmacMd5"},       {0x017FU, "XeCryptHmacShaInit"},
      {0x0180U, "XeCryptHmacShaUpdate"}, {0x0181U, "XeCryptHmacShaFinal"},
      {0x0183U, "XeCryptHmacShaVerify"}, {0x0184U, "XeCryptMd5Init"},
      {0x0185U, "XeCryptMd5Update"},     {0x0186U, "XeCryptMd5Final"},
      {0x0187U, "XeCryptMd5"},           {0x0310U, "XeCryptSha256Init"},
      {0x0311U, "XeCryptSha256Update"},  {0x0312U, "XeCryptSha256Final"},
      {0x0313U, "XeCryptSha256"},        {0x0314U, "XeCryptSha384Init"},
      {0x0315U, "XeCryptSha384Update"},  {0x0318U, "XeCryptSha384Final"},
      {0x031EU, "XeCryptSha384"},        {0x031FU, "XeCryptSha512Init"},
      {0x0323U, "XeCryptSha512Update"},  {0x0324U, "XeCryptSha512Final"},
      {0x0325U, "XeCryptSha512"},
  };
  for (const auto& [ord, name] : k_new_ordinals) {
    const ExportEntry* exp = fx.ks.export_resolver().FindExport("xboxkrnl.exe", ord);
    REQUIRE(exp != nullptr);
    CHECK(exp->name == name);
    CHECK(exp->implemented);
    CHECK(exp->guest_address != 0U);
  }

  const auto hex_to_bytes = [](std::string_view hex) -> std::vector<std::uint8_t> {
    std::vector<std::uint8_t> out;
    out.reserve(hex.size() / 2U);
    auto nibble = [](char ch) -> std::uint8_t {
      if (ch >= '0' && ch <= '9') {
        return static_cast<std::uint8_t>(ch - '0');
      }
      if (ch >= 'a' && ch <= 'f') {
        return static_cast<std::uint8_t>(10 + (ch - 'a'));
      }
      return static_cast<std::uint8_t>(10 + (ch - 'A'));
    };
    for (std::size_t i = 0U; i + 1U < hex.size(); i += 2U) {
      const auto hi = static_cast<std::uint32_t>(nibble(hex[i]));
      const auto lo = static_cast<std::uint32_t>(nibble(hex[i + 1U]));
      out.push_back(static_cast<std::uint8_t>((hi << 4U) | lo));
    }
    return out;
  };
  const auto read_guest_bytes = [&](std::uint32_t addr,
                                    std::size_t len) -> std::vector<std::uint8_t> {
    std::vector<std::uint8_t> out(len);
    fx.mem.CopyFromGuest(out.data(), addr, len);
    return out;
  };
  const auto write_stack_args89 = [&](xello::cpu::ppc::PPCContext& ctx, std::uint32_t arg8,
                                      std::uint32_t arg9) {
    const std::uint32_t sp = fx.scratch + 0xF000U;
    ctx.r[1] = sp;
    fx.mem.Write<std::uint64_t>(sp + 0x50U, static_cast<std::uint64_t>(arg8));
    fx.mem.Write<std::uint64_t>(sp + 0x58U, static_cast<std::uint64_t>(arg9));
  };

  const std::uint32_t state_va = fx.scratch + 0x0000U;
  const std::uint32_t inp_va = fx.scratch + 0x0400U;
  const std::uint32_t out_va = fx.scratch + 0x0C00U;
  const std::uint32_t key_va = fx.scratch + 0x1000U;
  const std::uint32_t iv_va = fx.scratch + 0x1200U;

  // 1. RFC 1321 §A.5 MD5 test vectors (incremental + one-shot 3-part).
  struct HashVector {
    std::string_view msg;
    std::string_view hex;
  };
  constexpr HashVector k_md5_vectors[] = {
      {.msg = "", .hex = "d41d8cd98f00b204e9800998ecf8427e"},
      {.msg = "a", .hex = "0cc175b9c0f1b6a831c399e269772661"},
      {.msg = "abc", .hex = "900150983cd24fb0d6963f7d28e17f72"},
      {.msg = "message digest", .hex = "f96b697d7cb7938d525a2f31aaf161d0"},
      {.msg = "abcdefghijklmnopqrstuvwxyz", .hex = "c3fcd3d76192e4007dfb496cca67e13b"},
      {.msg = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
       .hex = "d174ab98d277d9f5a5611c2c9f419d9f"},
      {.msg = "12345678901234567890123456789012345678901234567890123456789012345678901234567890",
       .hex = "57edf4a22be3c955ac49da2e2107b67a"},
  };
  for (const auto& v : k_md5_vectors) {
    if (!v.msg.empty()) {
      fx.mem.CopyToGuest(inp_va, v.msg.data(), v.msg.size());
    }
    const auto expected = hex_to_bytes(v.hex);
    auto ctx = fx.MakeCtx({state_va});
    XeCryptMd5Init(fx.ks, ctx);
    if (!v.msg.empty()) {
      const auto mid = static_cast<std::uint32_t>(v.msg.size() / 2U);
      ctx = fx.MakeCtx({state_va, inp_va, mid});
      XeCryptMd5Update(fx.ks, ctx);
      ctx = fx.MakeCtx({state_va, inp_va + mid, static_cast<std::uint32_t>(v.msg.size() - mid)});
      XeCryptMd5Update(fx.ks, ctx);
    }
    ctx = fx.MakeCtx({state_va, out_va, 16U});
    XeCryptMd5Final(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va, 16U) == expected);

    fx.mem.ZeroGuest(out_va, 16U);
    const auto split = static_cast<std::uint32_t>(v.msg.size() / 3U);
    const auto rem = static_cast<std::uint32_t>(v.msg.size() - (2U * split));
    ctx =
        fx.MakeCtx({inp_va, split, inp_va + split, split, inp_va + (2U * split), rem, out_va, 16U});
    XeCryptMd5(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va, 16U) == expected);
  }

  // 2. NIST FIPS 180-4 SHA-256 test vectors (incremental + one-shot + truncated output).
  constexpr HashVector k_sha256_vectors[] = {
      {.msg = "", .hex = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
      {.msg = "abc", .hex = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
      {.msg = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
       .hex = "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
  };
  for (const auto& v : k_sha256_vectors) {
    if (!v.msg.empty()) {
      fx.mem.CopyToGuest(inp_va, v.msg.data(), v.msg.size());
    }
    const auto expected = hex_to_bytes(v.hex);
    auto ctx = fx.MakeCtx({state_va});
    XeCryptSha256Init(fx.ks, ctx);
    if (!v.msg.empty()) {
      ctx = fx.MakeCtx({state_va, inp_va, static_cast<std::uint32_t>(v.msg.size())});
      XeCryptSha256Update(fx.ks, ctx);
    }
    ctx = fx.MakeCtx({state_va, out_va, 32U});
    XeCryptSha256Final(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va, 32U) == expected);

    fx.mem.ZeroGuest(out_va, 32U);
    ctx =
        fx.MakeCtx({inp_va, static_cast<std::uint32_t>(v.msg.size()), 0U, 0U, 0U, 0U, out_va, 32U});
    XeCryptSha256(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va, 32U) == expected);
  }

  // 3. NIST FIPS 180-4 SHA-384 & SHA-512 test vectors.
  constexpr std::string_view k_896bit_msg =
      "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno"
      "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
  constexpr HashVector k_sha384_vectors[] = {
      {.msg = "",
       .hex = "38b060a751ac96384cd9327eb1b1e36a21fdb71114be07434c0cc7bf63f6e1da"
              "274edebfe76f65fbd51ad2f14898b95b"},
      {.msg = "abc",
       .hex = "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed"
              "8086072ba1e7cc2358baeca134c825a7"},
      {.msg = k_896bit_msg,
       .hex = "09330c33f71147e83d192fc782cd1b4753111b173b3b05d22fa08086e3b0f712"
              "fcc7c71a557e2db966c3e9fa91746039"},
  };
  for (const auto& v : k_sha384_vectors) {
    if (!v.msg.empty()) {
      fx.mem.CopyToGuest(inp_va, v.msg.data(), v.msg.size());
    }
    const auto expected = hex_to_bytes(v.hex);
    auto ctx = fx.MakeCtx({state_va});
    XeCryptSha384Init(fx.ks, ctx);
    if (!v.msg.empty()) {
      const auto mid = static_cast<std::uint32_t>(v.msg.size() / 2U);
      ctx = fx.MakeCtx({state_va, inp_va, mid});
      XeCryptSha384Update(fx.ks, ctx);
      ctx = fx.MakeCtx({state_va, inp_va + mid, static_cast<std::uint32_t>(v.msg.size() - mid)});
      XeCryptSha384Update(fx.ks, ctx);
    }
    ctx = fx.MakeCtx({state_va, out_va, 48U});
    XeCryptSha384Final(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va, 48U) == expected);

    fx.mem.ZeroGuest(out_va, 48U);
    ctx =
        fx.MakeCtx({inp_va, static_cast<std::uint32_t>(v.msg.size()), 0U, 0U, 0U, 0U, out_va, 48U});
    XeCryptSha384(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va, 48U) == expected);
  }

  constexpr HashVector k_sha512_vectors[] = {
      {.msg = "",
       .hex = "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce"
              "47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e"},
      {.msg = "abc",
       .hex = "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a"
              "2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"},
      {.msg = k_896bit_msg,
       .hex = "8e959b75dae313da8cf4f72814fc143f8f7779c6eb9f7fa17299aeadb6889018"
              "501d289e4900f7e4331b99dec4b5433ac7d329eeb6dd26545e96e55b874be909"},
  };
  for (const auto& v : k_sha512_vectors) {
    if (!v.msg.empty()) {
      fx.mem.CopyToGuest(inp_va, v.msg.data(), v.msg.size());
    }
    const auto expected = hex_to_bytes(v.hex);
    auto ctx = fx.MakeCtx({state_va});
    XeCryptSha512Init(fx.ks, ctx);
    if (!v.msg.empty()) {
      ctx = fx.MakeCtx({state_va, inp_va, static_cast<std::uint32_t>(v.msg.size())});
      XeCryptSha512Update(fx.ks, ctx);
    }
    ctx = fx.MakeCtx({state_va, out_va, 64U});
    XeCryptSha512Final(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va, 64U) == expected);

    fx.mem.ZeroGuest(out_va, 64U);
    ctx =
        fx.MakeCtx({inp_va, static_cast<std::uint32_t>(v.msg.size()), 0U, 0U, 0U, 0U, out_va, 64U});
    XeCryptSha512(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va, 64U) == expected);
  }

  // 4. RFC 2202 HMAC-MD5 & HMAC-SHA1 (Cases 2 & 6 including 80-byte key > 64B block size) + Verify.
  {
    constexpr std::string_view k_jefe = "Jefe";
    constexpr std::string_view k_msg2 = "what do ya want for nothing?";
    fx.mem.CopyToGuest(key_va, k_jefe.data(), k_jefe.size());
    fx.mem.CopyToGuest(inp_va, k_msg2.data(), k_msg2.size());

    const auto expect_hmac_md5_2 = hex_to_bytes("750c783e6ab0b503eaa86e310a5db738");
    const auto expect_hmac_sha_2 = hex_to_bytes("effcdf6ae5eb2fa2d27416d5f184df9c259a7c79");

    // Streaming HMAC-MD5.
    auto ctx = fx.MakeCtx({state_va, key_va, static_cast<std::uint32_t>(k_jefe.size())});
    XeCryptHmacMd5Init(fx.ks, ctx);
    ctx = fx.MakeCtx({state_va, inp_va, 10U});
    XeCryptHmacMd5Update(fx.ks, ctx);
    ctx = fx.MakeCtx({state_va, inp_va + 10U, static_cast<std::uint32_t>(k_msg2.size() - 10U)});
    XeCryptHmacMd5Update(fx.ks, ctx);
    ctx = fx.MakeCtx({state_va, out_va, 16U});
    XeCryptHmacMd5Final(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va, 16U) == expect_hmac_md5_2);

    // One-shot HMAC-MD5.
    fx.mem.ZeroGuest(out_va, 16U);
    ctx = fx.MakeCtx({key_va, static_cast<std::uint32_t>(k_jefe.size()), inp_va,
                      static_cast<std::uint32_t>(k_msg2.size()), 0U, 0U, 0U, 0U});
    write_stack_args89(ctx, out_va, 16U);
    XeCryptHmacMd5(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va, 16U) == expect_hmac_md5_2);

    // Streaming HMAC-SHA1 + Verify (pass, truncated pass, single-bit tamper reject).
    ctx = fx.MakeCtx({state_va, key_va, static_cast<std::uint32_t>(k_jefe.size())});
    XeCryptHmacShaInit(fx.ks, ctx);
    ctx = fx.MakeCtx({state_va, inp_va, 12U});
    XeCryptHmacShaUpdate(fx.ks, ctx);
    ctx = fx.MakeCtx({state_va, inp_va + 12U, static_cast<std::uint32_t>(k_msg2.size() - 12U)});
    XeCryptHmacShaUpdate(fx.ks, ctx);
    ctx = fx.MakeCtx({state_va, out_va, 20U});
    XeCryptHmacShaFinal(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va, 20U) == expect_hmac_sha_2);

    ctx = fx.MakeCtx({key_va, static_cast<std::uint32_t>(k_jefe.size()), inp_va,
                      static_cast<std::uint32_t>(k_msg2.size()), 0U, 0U, 0U, 0U});
    write_stack_args89(ctx, out_va, 20U);
    XeCryptHmacShaVerify(fx.ks, ctx);
    CHECK(ctx.r[3] == 1ULL);

    ctx = fx.MakeCtx({key_va, static_cast<std::uint32_t>(k_jefe.size()), inp_va,
                      static_cast<std::uint32_t>(k_msg2.size()), 0U, 0U, 0U, 0U});
    write_stack_args89(ctx, out_va, 12U);
    XeCryptHmacShaVerify(fx.ks, ctx);
    CHECK(ctx.r[3] == 1ULL);

    // Flip 1 bit and ensure constant-time verify fails.
    fx.mem.Write<std::uint8_t>(
        out_va + 19U, static_cast<std::uint8_t>(fx.mem.Read<std::uint8_t>(out_va + 19U) ^ 1U));
    ctx = fx.MakeCtx({key_va, static_cast<std::uint32_t>(k_jefe.size()), inp_va,
                      static_cast<std::uint32_t>(k_msg2.size()), 0U, 0U, 0U, 0U});
    write_stack_args89(ctx, out_va, 20U);
    XeCryptHmacShaVerify(fx.ks, ctx);
    CHECK(ctx.r[3] == 0ULL);

    // RFC 2202 Case 6: 80-byte key (0xAA * 80) > 64-byte hash block size.
    const std::vector<std::uint8_t> key80(80U, 0xAAU);
    constexpr std::string_view k_msg6 = "Test Using Larger Than Block-Size Key - Hash Key First";
    fx.mem.CopyToGuest(key_va, key80.data(), key80.size());
    fx.mem.CopyToGuest(inp_va, k_msg6.data(), k_msg6.size());

    ctx = fx.MakeCtx({state_va, key_va, 80U});
    XeCryptHmacMd5Init(fx.ks, ctx);
    ctx = fx.MakeCtx({state_va, inp_va, static_cast<std::uint32_t>(k_msg6.size())});
    XeCryptHmacMd5Update(fx.ks, ctx);
    ctx = fx.MakeCtx({state_va, out_va, 16U});
    XeCryptHmacMd5Final(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va, 16U) == hex_to_bytes("6b1ab7fe4bd7bf8f0b62e6ce61b9d0cd"));

    ctx = fx.MakeCtx({state_va, key_va, 80U});
    XeCryptHmacShaInit(fx.ks, ctx);
    ctx = fx.MakeCtx({state_va, inp_va, static_cast<std::uint32_t>(k_msg6.size())});
    XeCryptHmacShaUpdate(fx.ks, ctx);
    ctx = fx.MakeCtx({state_va, out_va, 20U});
    XeCryptHmacShaFinal(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va, 20U) ==
          hex_to_bytes("aa4ae5e15272d00e95705637ce8a3b55ed402112"));
  }

  // 5. NIST FIPS 46-3 / FIPS 81 DES & SP 800-67 3DES (ECB, CBC, partial block, forward overlap).
  {
    // DES ECB: key=133457799BBCDFF1, pt=0123456789ABCDEF -> ct=85E813540F0AB405.
    const auto des_key = hex_to_bytes("133457799BBCDFF1");
    const auto des_pt = hex_to_bytes("0123456789ABCDEF");
    const auto des_ct = hex_to_bytes("85E813540F0AB405");
    fx.mem.CopyToGuest(key_va, des_key.data(), 8U);
    fx.mem.CopyToGuest(inp_va, des_pt.data(), 8U);
    auto ctx = fx.MakeCtx({state_va, key_va});
    XeCryptDesKey(fx.ks, ctx);
    ctx = fx.MakeCtx({state_va, inp_va, out_va, 1U});
    XeCryptDesEcb(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va, 8U) == des_ct);
    ctx = fx.MakeCtx({state_va, out_va, out_va, 0U});  // in-place decrypt
    XeCryptDesEcb(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va, 8U) == des_pt);

    // DES CBC (NIST FIPS 81): key=0123456789ABCDEF, iv=1234567890ABCDEF, "Now is the time for all
    // ".
    const auto fips81_key = hex_to_bytes("0123456789ABCDEF");
    const auto fips81_iv = hex_to_bytes("1234567890ABCDEF");
    constexpr std::string_view fips81_msg = "Now is the time for all ";
    const auto fips81_ct = hex_to_bytes("E5C7CDDE872BF27C43E934008C389C0F683788499A7C05F6");
    fx.mem.CopyToGuest(key_va, fips81_key.data(), 8U);
    fx.mem.CopyToGuest(iv_va, fips81_iv.data(), 8U);
    fx.mem.CopyToGuest(inp_va, fips81_msg.data(), 24U);
    // Append 5 sentinel bytes and pass cbInp=29 to verify whole-block truncation.
    const std::array<std::uint8_t, 5> tail_sentinel = {0xA1U, 0xB2U, 0xC3U, 0xD4U, 0xE5U};
    fx.mem.CopyToGuest(out_va + 24U, tail_sentinel.data(), 5U);
    ctx = fx.MakeCtx({state_va, key_va});
    XeCryptDesKey(fx.ks, ctx);
    ctx = fx.MakeCtx({state_va, inp_va, 29U, out_va, iv_va, 1U});
    XeCryptDesCbc(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va, 24U) == fips81_ct);
    CHECK(read_guest_bytes(out_va + 24U, 5U) ==
          std::vector<std::uint8_t>(tail_sentinel.begin(), tail_sentinel.end()));
    // IV updated to last 8 bytes of ciphertext.
    CHECK(read_guest_bytes(iv_va, 8U) ==
          std::vector<std::uint8_t>(fips81_ct.end() - 8, fips81_ct.end()));

    // Decrypt back with original IV + forward-overlap test (`out = inp + 8`).
    fx.mem.CopyToGuest(iv_va, fips81_iv.data(), 8U);
    ctx = fx.MakeCtx({state_va, out_va, 24U, out_va + 8U, iv_va, 0U});
    XeCryptDesCbc(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va + 8U, 24U) ==
          std::vector<std::uint8_t>(fips81_msg.begin(), fips81_msg.end()));

    // 3DES EDE ECB: NIST SP 800-67 Appendix B.1 vector.
    const auto des3_key = hex_to_bytes("0123456789ABCDEF23456789ABCDEF01456789ABCDEF0123");
    const auto des3_pt = hex_to_bytes("5468652071756663");
    const auto des3_ct = hex_to_bytes("A826FD8CE53B855F");
    fx.mem.CopyToGuest(key_va, des3_key.data(), 24U);
    fx.mem.CopyToGuest(inp_va, des3_pt.data(), 8U);
    ctx = fx.MakeCtx({state_va, key_va});
    XeCryptDes3Key(fx.ks, ctx);
    ctx = fx.MakeCtx({state_va, inp_va, out_va, 1U});
    XeCryptDes3Ecb(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va, 8U) == des3_ct);
    ctx = fx.MakeCtx({state_va, out_va, out_va, 0U});
    XeCryptDes3Ecb(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va, 8U) == des3_pt);

    // 3DES CBC round-trip with null IV (all-zero IV) and multi-block chaining.
    std::array<std::uint8_t, 32> des3_cbc_pt{};
    for (std::size_t i = 0U; i < des3_cbc_pt.size(); ++i) {
      des3_cbc_pt[i] = static_cast<std::uint8_t>(0x30U + i);
    }
    fx.mem.CopyToGuest(inp_va, des3_cbc_pt.data(), des3_cbc_pt.size());
    ctx = fx.MakeCtx({state_va, inp_va, 32U, out_va, 0U, 1U});
    XeCryptDes3Cbc(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va, 32U) !=
          std::vector<std::uint8_t>(des3_cbc_pt.begin(), des3_cbc_pt.end()));
    ctx = fx.MakeCtx({state_va, out_va, 32U, out_va, 0U, 0U});
    XeCryptDes3Cbc(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va, 32U) ==
          std::vector<std::uint8_t>(des3_cbc_pt.begin(), des3_cbc_pt.end()));
  }

  // 6. XeCryptAesCbc edge cases: partial block truncation, <16B no-op, forward overlap, >64KiB.
  {
    const auto aes_key = hex_to_bytes("2b7e151628aed2a6abf7158809cf4f3c");
    const auto aes_iv = hex_to_bytes("000102030405060708090a0b0c0d0e0f");
    const auto aes_pt =
        hex_to_bytes("6bc1bee22e409f96e93d7e117393172aae2d8a571e03ac9c9eb76fac45af8e51");
    const auto aes_ct_ref =
        hex_to_bytes("7649abac8119b246cee98e9b12e9197d5086cb9b507219ee95db113a917678b2");

    fx.mem.CopyToGuest(key_va, aes_key.data(), 16U);
    auto ctx = fx.MakeCtx({state_va, key_va});
    XeCryptAesKey(fx.ks, ctx);

    // Partial non-16-aligned cbInp = 37 -> encrypts first 32 bytes, leaves bytes 32..36 untouched.
    fx.mem.CopyToGuest(inp_va, aes_pt.data(), 32U);
    fx.mem.CopyToGuest(iv_va, aes_iv.data(), 16U);
    const std::array<std::uint8_t, 5> guard = {0x5AU, 0xA5U, 0x11U, 0x22U, 0x33U};
    fx.mem.CopyToGuest(out_va + 32U, guard.data(), 5U);
    ctx = fx.MakeCtx({state_va, inp_va, 37U, out_va, iv_va, 1U});
    XeCryptAesCbc(fx.ks, ctx);
    CHECK(read_guest_bytes(out_va, 32U) == aes_ct_ref);
    CHECK(read_guest_bytes(out_va + 32U, 5U) ==
          std::vector<std::uint8_t>(guard.begin(), guard.end()));

    // Forward partial overlap (`out = inp + 16`) matches disjoint NIST reference bit-for-bit.
    fx.mem.CopyToGuest(inp_va, aes_pt.data(), 32U);
    fx.mem.CopyToGuest(iv_va, aes_iv.data(), 16U);
    ctx = fx.MakeCtx({state_va, inp_va, 32U, inp_va + 16U, iv_va, 1U});
    XeCryptAesCbc(fx.ks, ctx);
    CHECK(read_guest_bytes(inp_va + 16U, 32U) == aes_ct_ref);

    // >64 KiB (72 KiB = 73728 B) multi-chunk IV chaining round-trip.
    constexpr std::uint32_t k_big_size = 73728U;
    const std::uint32_t big_va =
        fx.mem.AllocateVirtual(k_big_size, 0x10000U, xello::memory::PageAccess::kReadWrite);
    REQUIRE(big_va != 0U);
    std::vector<std::uint8_t> big_pt(k_big_size);
    for (std::size_t i = 0U; i < big_pt.size(); ++i) {
      big_pt[i] = static_cast<std::uint8_t>((i * 37U) ^ 0x5AU);
    }
    fx.mem.CopyToGuest(big_va, big_pt.data(), k_big_size);
    fx.mem.CopyToGuest(iv_va, aes_iv.data(), 16U);
    ctx = fx.MakeCtx({state_va, big_va, k_big_size, big_va, iv_va, 1U});
    XeCryptAesCbc(fx.ks, ctx);
    CHECK(read_guest_bytes(big_va, 32U) !=
          std::vector<std::uint8_t>(big_pt.begin(), big_pt.begin() + 32));
    fx.mem.CopyToGuest(iv_va, aes_iv.data(), 16U);
    ctx = fx.MakeCtx({state_va, big_va, k_big_size, big_va, iv_va, 0U});
    XeCryptAesCbc(fx.ks, ctx);
    CHECK(read_guest_bytes(big_va, k_big_size) == big_pt);
    REQUIRE(fx.mem.Deallocate(big_va));
  }

  CHECK(fx.ks.object_table().ActiveHandleCount() == 0U);
}

TEST_CASE(
    "Sprint 11: Multi-thread IoCompletion ports, NtQueryIoCompletion, NtDuplicateObject, "
    "alertable waits, and handle cleanup",
    "[kernel][xboxkrnl][iocp][sprint11]") {
  XboxkrnlFixture fx;

  const std::uint32_t h_out = fx.scratch + 0x000U;
  const std::uint32_t dup_out = fx.scratch + 0x004U;
  const std::uint32_t ev_out = fx.scratch + 0x008U;
  const std::uint32_t info_va = fx.scratch + 0x010U;
  const std::uint32_t ret_len_va = fx.scratch + 0x018U;
  const std::uint32_t key_out = fx.scratch + 0x020U;
  const std::uint32_t apc_out = fx.scratch + 0x024U;
  const std::uint32_t iosb_va = fx.scratch + 0x028U;
  const std::uint32_t timeout_va = fx.scratch + 0x038U;

  // 1. Create IOCP + non-IOCP XEvent type-mismatch guard + NtQueryIoCompletion parity.
  auto ctx = fx.MakeCtx({h_out, 0x1F0003U, 0U, 4U});
  NtCreateIoCompletion(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto iocp_h = fx.mem.Read<std::uint32_t>(h_out);

  ctx = fx.MakeCtx({ev_out, 0U, 0U, 0U, 0U});
  NtCreateEvent(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto regular_ev_h = fx.mem.Read<std::uint32_t>(ev_out);

  // Regular XEvent handle must be rejected by IOCP syscalls with STATUS_OBJECT_TYPE_MISMATCH.
  ctx = fx.MakeCtx({regular_ev_h, 0U, info_va, 4U, ret_len_va});
  NtQueryIoCompletion(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_object_type_mismatch);
  ctx = fx.MakeCtx({regular_ev_h, 1U, 2U, x_status_success, 3U});
  NtSetIoCompletion(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_object_type_mismatch);
  ctx = fx.MakeCtx({regular_ev_h, key_out, apc_out, iosb_va, 0U});
  NtRemoveIoCompletion(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_object_type_mismatch);

  // NtQueryIoCompletion error checks & live depth tracking.
  ctx = fx.MakeCtx({iocp_h, 1U, info_va, 4U, ret_len_va});
  NtQueryIoCompletion(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_info_class);
  ctx = fx.MakeCtx({iocp_h, 0U, info_va, 2U, ret_len_va});
  NtQueryIoCompletion(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_info_length_mismatch);

  ctx = fx.MakeCtx({iocp_h, 0U, info_va, 4U, ret_len_va});
  NtQueryIoCompletion(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(info_va) == 0U);
  CHECK(fx.mem.Read<std::uint32_t>(ret_len_va) == 4U);

  // Zero timeout poll on empty port returns STATUS_TIMEOUT immediately.
  fx.mem.Write<std::uint64_t>(timeout_va, 0ULL);
  ctx = fx.MakeCtx({iocp_h, key_out, apc_out, iosb_va, timeout_va});
  NtRemoveIoCompletion(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_timeout);

  // 2. NtDuplicateObject shares the underlying IOCP queue; closing original keeps duplicate alive.
  ctx = fx.MakeCtx({iocp_h, dup_out, 0U});
  NtDuplicateObject(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto dup_h = fx.mem.Read<std::uint32_t>(dup_out);

  for (std::uint32_t seq = 1U; seq <= 3U; ++seq) {
    ctx = fx.MakeCtx({iocp_h, 0x100U + seq, 0x200U + seq, x_status_success, seq * 16U});
    NtSetIoCompletion(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  }
  ctx = fx.MakeCtx({dup_h, 0U, info_va, 4U, ret_len_va});
  NtQueryIoCompletion(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(info_va) == 3U);

  // Close original handle while duplicate remains valid.
  ctx = fx.MakeCtx({iocp_h});
  NtClose(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  // Drain all 3 packets in exact FIFO order via duplicate handle.
  for (std::uint32_t seq = 1U; seq <= 3U; ++seq) {
    ctx = fx.MakeCtx({dup_h, key_out, apc_out, iosb_va, timeout_va});
    NtRemoveIoCompletion(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    CHECK(fx.mem.Read<std::uint32_t>(key_out) == 0x100U + seq);
    CHECK(fx.mem.Read<std::uint32_t>(apc_out) == 0x200U + seq);
    CHECK(fx.mem.Read<std::uint32_t>(iosb_va + 4U) == seq * 16U);
  }

  // 3. Multi-thread FIFO producer/consumer stress (4 producers x 100 packets, 4 consumers).
  constexpr std::uint32_t k_producers = 4U;
  constexpr std::uint32_t k_per_prod = 100U;
  constexpr std::uint32_t k_total_pkts = k_producers * k_per_prod;
  std::atomic<std::uint32_t> consumed_total{0U};
  std::mutex seen_mutex;
  std::array<std::vector<std::uint32_t>, k_producers> per_prod_seqs{};
  std::vector<std::thread> consumers;
  consumers.reserve(4U);
  for (std::uint32_t c = 0U; c < 4U; ++c) {
    consumers.emplace_back([&, c]() {
      const std::uint32_t slot = fx.scratch + 0x1000U + (c * 0x40U);
      const std::uint32_t k_va = slot + 0x00U;
      const std::uint32_t a_va = slot + 0x04U;
      const std::uint32_t i_va = slot + 0x08U;
      const std::uint32_t t_va = slot + 0x10U;
      fx.mem.Write<std::uint64_t>(t_va, static_cast<std::uint64_t>(-20'000'000LL));  // 2s rel
      while (consumed_total.load(std::memory_order_acquire) < k_total_pkts) {
        auto rctx = fx.MakeCtx({dup_h, k_va, a_va, i_va, t_va});
        NtRemoveIoCompletion(fx.ks, rctx);
        const auto st = static_cast<std::uint32_t>(rctx.r[3]);
        if (st != x_status_success) {
          break;
        }
        const auto prod = fx.mem.Read<std::uint32_t>(k_va);
        const auto seq = fx.mem.Read<std::uint32_t>(a_va);
        if (prod < k_producers) {
          std::scoped_lock lk(seen_mutex);
          per_prod_seqs[prod].push_back(seq);
        }
        if (consumed_total.fetch_add(1U, std::memory_order_acq_rel) + 1U >= k_total_pkts) {
          // Post sentinel wakeups so sibling consumers don't wait for the 2s timeout.
          break;
        }
      }
    });
  }
  std::vector<std::thread> producers;
  producers.reserve(k_producers);
  for (std::uint32_t p = 0U; p < k_producers; ++p) {
    producers.emplace_back([&, p]() {
      for (std::uint32_t s = 0U; s < k_per_prod; ++s) {
        auto sctx = fx.MakeCtx({dup_h, p, s, x_status_success, s});
        NtSetIoCompletion(fx.ks, sctx);
      }
    });
  }
  for (auto& pt : producers) {
    pt.join();
  }
  // Wait for all 400 real packets to drain, then close dup_h to wake any remaining consumers
  // cleanly.
  while (consumed_total.load(std::memory_order_acquire) < k_total_pkts) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ctx = fx.MakeCtx({dup_h});
  NtClose(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  for (auto& ct : consumers) {
    ct.join();
  }
  CHECK(consumed_total.load() == k_total_pkts);
  for (std::uint32_t p = 0U; p < k_producers; ++p) {
    REQUIRE(per_prod_seqs[p].size() == k_per_prod);
    std::ranges::sort(per_prod_seqs[p]);
    for (std::uint32_t s = 0U; s < k_per_prod; ++s) {
      CHECK(per_prod_seqs[p][s] == s);
    }
  }

  // 4. Alertable wait semantics: UserMode APC wakes thread blocked in NtRemoveIoCompletion.
  ctx = fx.MakeCtx({h_out, 0x1F0003U, 0U, 1U});
  NtCreateIoCompletion(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto alert_iocp_h = fx.mem.Read<std::uint32_t>(h_out);
  std::atomic<bool> waiter_started{false};
  std::atomic<std::uint32_t> alert_wait_status{0U};
  std::atomic<int> apc_ran{0};
  auto waiter_thr = MakeObject<XHostThread>(&fx.ks, "s11-iocp-alert", [&](XHostThread& /*self*/) {
    const std::uint32_t slot = fx.scratch + 0x2000U;
    fx.mem.Write<std::uint64_t>(slot + 0x10U, static_cast<std::uint64_t>(-20'000'000LL));
    waiter_started.store(true, std::memory_order_release);
    auto rctx = fx.MakeCtx({alert_iocp_h, slot, slot + 4U, slot + 8U, slot + 0x10U});
    NtRemoveIoCompletion(fx.ks, rctx);
    alert_wait_status.store(static_cast<std::uint32_t>(rctx.r[3]), std::memory_order_release);
    return 0U;
  });
  REQUIRE(waiter_thr->Create(/*register_in_kernel=*/true));
  while (!waiter_started.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  waiter_thr->EnqueueHostApc([&]() { apc_ran.fetch_add(1, std::memory_order_acq_rel); },
                             /*apc_mode=*/1U);
  waiter_thr->Join();
  waiter_thr->MarkDetached();
  CHECK(alert_wait_status.load() == x_status_user_apc);
  CHECK(apc_ran.load() == 1);

  ctx = fx.MakeCtx({alert_iocp_h});
  NtClose(fx.ks, ctx);
  ctx = fx.MakeCtx({regular_ev_h});
  NtClose(fx.ks, ctx);
  CHECK(fx.ks.object_table().ActiveHandleCount() == 0U);
}

TEST_CASE(
    "Sprint 11: EncryptedMemory hardening, ExRegisterTitleTerminateNotification priority "
    "lifecycle, and VdQueryVideoMode/Flags PAL-50/PAL-60/4:3/16:9",
    "[kernel][xboxkrnl][sprint11]") {
  XboxkrnlFixture fx;

  // 1. EncryptedMemory hardening: alignment, zero-init, overflow reject, direct/indirect free,
  //    double-free rejection.
  const std::uint32_t enc_out = fx.scratch + 0x000U;
  auto ctx = fx.MakeCtx({0U, 0xFFFFF000U, enc_out});  // overflow size
  NtAllocateEncryptedMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);

  ctx = fx.MakeCtx({0U, 0x1000U, 0x00001000U});  // unmapped output pointer
  NtAllocateEncryptedMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);

  ctx = fx.MakeCtx({1U, 0x3000U, enc_out});  // rounds up to 64 KiB
  NtAllocateEncryptedMemory(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto enc_va = fx.mem.Read<std::uint32_t>(enc_out);
  REQUIRE(enc_va != 0U);
  CHECK((enc_va & 0xFFFFU) == 0U);
  CHECK(fx.mem.Read<std::uint32_t>(enc_va) == 0U);
  CHECK(fx.mem.Read<std::uint32_t>(enc_va + 0xFFF0U) == 0U);
  fx.mem.Write<std::uint32_t>(enc_va, 0xDEADBEEFU);

  // Direct base_addr free + double-free rejection.
  ctx = fx.MakeCtx({1U, enc_va});
  NtFreeEncryptedMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  ctx = fx.MakeCtx({1U, enc_va});
  NtFreeEncryptedMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);

  // Invalid unmapped address to NtFreeEncryptedMemory must return STATUS_INVALID_PARAMETER safely.
  ctx = fx.MakeCtx({0U, 0x00002000U});
  NtFreeEncryptedMemory(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_invalid_parameter);

  // 2. VdQueryVideoMode & VdQueryVideoFlags across 16:9 720p, 1080p, 4:3 SD, PAL-50, PAL-60.
  const std::uint32_t vm_va = fx.scratch + 0x100U;
  GuestVideoMode vm{};

  // Default 16:9 720p NTSC.
  ctx = fx.MakeCtx({vm_va});
  VdQueryVideoMode(fx.ks, ctx);
  fx.mem.CopyFromGuest(&vm, vm_va, sizeof(vm));
  CHECK(vm.display_width.Value() == 1280U);
  CHECK(vm.display_height.Value() == 720U);
  CHECK(vm.is_interlaced.Value() == 0U);
  CHECK(vm.is_widescreen.Value() == 1U);
  CHECK(vm.is_hi_def.Value() == 1U);
  CHECK(vm.refresh_rate.Value() == 60.0F);
  CHECK(vm.video_standard.Value() == 1U);
  CHECK(vm.unknown_0x8a.Value() == 0x4AU);
  CHECK(vm.unknown_0x01.Value() == 1U);
  ctx = fx.MakeCtx({});
  VdQueryVideoFlags(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 0x3U);

  // 16:9 1080p -> flags 0x7 (bit 0 widescreen | bit 1 HD | bit 2 1080p).
  ctx = fx.MakeCtx({1920U, 1080U});
  ctx.f[1] = 60.0;
  VdSetDisplayModeOverride(fx.ks, ctx);
  ctx = fx.MakeCtx({});
  VdQueryVideoFlags(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 0x7U);

  // 4:3 SD (640x480 @ 60 Hz) -> flags 0x0.
  ctx = fx.MakeCtx({640U, 480U});
  ctx.f[1] = 60.0;
  VdSetDisplayModeOverride(fx.ks, ctx);
  ctx = fx.MakeCtx({vm_va});
  VdQueryVideoMode(fx.ks, ctx);
  fx.mem.CopyFromGuest(&vm, vm_va, sizeof(vm));
  CHECK(vm.display_width.Value() == 640U);
  CHECK(vm.display_height.Value() == 480U);
  CHECK(vm.is_widescreen.Value() == 0U);
  CHECK(vm.is_hi_def.Value() == 0U);
  CHECK(vm.is_interlaced.Value() == 0U);
  CHECK(vm.refresh_rate.Value() == 60.0F);
  ctx = fx.MakeCtx({});
  VdQueryVideoFlags(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == 0x0U);

  // PAL-50 (720x576 @ 50.0 Hz) -> video_standard=3, is_interlaced=1, refresh=50.0F.
  ctx = fx.MakeCtx({720U, 576U});
  ctx.f[1] = 50.0;
  VdSetDisplayModeOverride(fx.ks, ctx);
  ctx = fx.MakeCtx({vm_va});
  VdQueryVideoMode(fx.ks, ctx);
  fx.mem.CopyFromGuest(&vm, vm_va, sizeof(vm));
  CHECK(vm.display_width.Value() == 720U);
  CHECK(vm.display_height.Value() == 576U);
  CHECK(vm.is_interlaced.Value() == 1U);
  CHECK(vm.is_widescreen.Value() == 0U);
  CHECK(vm.is_hi_def.Value() == 0U);
  CHECK(vm.refresh_rate.Value() == 50.0F);
  CHECK(vm.video_standard.Value() == 3U);

  // PAL-60 (720x576 @ 60.0 Hz) -> video_standard=3, is_interlaced=0, refresh=60.0F.
  ctx = fx.MakeCtx({720U, 576U});
  ctx.f[1] = 60.0;
  VdSetDisplayModeOverride(fx.ks, ctx);
  ctx = fx.MakeCtx({vm_va});
  VdQueryVideoMode(fx.ks, ctx);
  fx.mem.CopyFromGuest(&vm, vm_va, sizeof(vm));
  CHECK(vm.refresh_rate.Value() == 60.0F);
  CHECK(vm.video_standard.Value() == 3U);
  CHECK(vm.is_interlaced.Value() == 0U);

  // 3. ExRegisterTitleTerminateNotification: dedup, unregister, descending priority invocation,
  //    idempotency on repeated termination, and clean teardown.
  static std::vector<std::uint32_t> s_invoked_regs;
  s_invoked_regs.clear();
  const std::uint32_t cb_thunk = fx.ks.hle_dispatcher().RegisterHandler(
      "test_term_cb.xex", 0x0001U, "TestTitleTerminateCallback",
      [](KernelState& /*ks*/, xello::cpu::ppc::PPCContext& cb_ctx) {
        s_invoked_regs.push_back(static_cast<std::uint32_t>(cb_ctx.r[3]));
      });
  REQUIRE(cb_thunk != 0U);

  const std::uint32_t reg_a = fx.scratch + 0x200U;
  const std::uint32_t reg_b = fx.scratch + 0x220U;
  const std::uint32_t reg_c = fx.scratch + 0x240U;
  auto write_reg = [&](std::uint32_t addr, std::uint32_t routine, std::uint32_t prio) {
    GuestExTitleTerminateRegistration r{};
    r.notification_routine = routine;
    r.priority = prio;
    fx.mem.CopyToGuest(addr, &r, sizeof(r));
  };
  write_reg(reg_a, cb_thunk, 10U);
  write_reg(reg_b, cb_thunk, 50U);
  write_reg(reg_c, cb_thunk, 25U);

  ctx = fx.MakeCtx({reg_a, 1U});
  ExRegisterTitleTerminateNotification(fx.ks, ctx);
  ctx = fx.MakeCtx({reg_b, 1U});
  ExRegisterTitleTerminateNotification(fx.ks, ctx);
  ctx = fx.MakeCtx({reg_c, 1U});
  ExRegisterTitleTerminateNotification(fx.ks, ctx);

  // Deduplicate reg_a with updated higher priority (100) and unregister reg_c.
  write_reg(reg_a, cb_thunk, 100U);
  ctx = fx.MakeCtx({reg_a, 1U});
  ExRegisterTitleTerminateNotification(fx.ks, ctx);
  ctx = fx.MakeCtx({reg_c, 0U});
  ExRegisterTitleTerminateNotification(fx.ks, ctx);

  ctx = fx.MakeCtx({0x42U});
  ExTerminateTitleProcess(fx.ks, ctx);
  CHECK(fx.ks.IsTitleTerminationRequested());
  CHECK(fx.ks.title_exit_code() == 0x42U);
  REQUIRE(s_invoked_regs.size() == 2U);
  CHECK(s_invoked_regs[0] == reg_a);  // prio 100 first
  CHECK(s_invoked_regs[1] == reg_b);  // prio 50 second (reg_c unregistered)

  // Guest list links cleared & repeated termination is idempotent.
  CHECK(fx.mem.Read<std::uint32_t>(reg_a + 8U) == 0U);
  CHECK(fx.mem.Read<std::uint32_t>(reg_b + 8U) == 0U);
  ctx = fx.MakeCtx({0x99U});
  HalReturnToFirmware(fx.ks, ctx);
  CHECK(s_invoked_regs.size() == 2U);
  s_invoked_regs.clear();

  CHECK(fx.ks.object_table().ActiveHandleCount() == 0U);
}

TEST_CASE(
    "Sprint 11: CRT printf/wprintf count & formatting parity (_scprintf/_vscprintf/"
    "_scwprintf/_vscwprintf/_vsnwprintf/swprintf)",
    "[kernel][xboxkrnl][sprint11]") {
  XboxkrnlFixture fx;

  const std::uint32_t fmt_a = fx.scratch + 0x000U;
  const std::uint32_t fmt_w = fx.scratch + 0x100U;
  const std::uint32_t arg_w = fx.scratch + 0x200U;
  const std::uint32_t va_va = fx.scratch + 0x300U;
  const std::uint32_t dst_w = fx.scratch + 0x400U;

  const auto write_utf16 = [&](std::uint32_t addr, std::u16string_view text) {
    for (std::size_t i = 0U; i < text.size(); ++i) {
      fx.mem.Write<std::uint16_t>(addr + static_cast<std::uint32_t>(i * 2U),
                                  static_cast<std::uint16_t>(text[i]));
    }
    fx.mem.Write<std::uint16_t>(addr + static_cast<std::uint32_t>(text.size() * 2U), 0U);
  };
  const auto read_utf16 = [&](std::uint32_t addr, std::size_t max_len) -> std::u16string {
    std::u16string out;
    for (std::size_t i = 0U; i < max_len; ++i) {
      const auto ch = fx.mem.Read<std::uint16_t>(addr + static_cast<std::uint32_t>(i * 2U));
      if (ch == 0U) {
        break;
      }
      out.push_back(static_cast<char16_t>(ch));
    }
    return out;
  };

  // Narrow _scprintf & _vscprintf.
  (void)WriteGuestString(fx.mem, fmt_a, "Score=%04d Hex=%X", 64U);
  auto ctx = fx.MakeCtx({fmt_a, 42U, 0xABU});
  RtlScprintf(fx.ks, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == 17);  // "Score=0042 Hex=AB"

  fx.mem.Write<std::uint64_t>(va_va + 0U, 42ULL);
  fx.mem.Write<std::uint64_t>(va_va + 8U, 0xABULL);
  ctx = fx.MakeCtx({fmt_a, va_va});
  RtlVscprintf(fx.ks, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == 17);

  // Wide _scwprintf, _vscwprintf (Viva Pinata ordinal 0x014F!), swprintf, _vsnwprintf.
  write_utf16(fmt_w, u"Pi\u00F1ata #%d: %s");
  write_utf16(arg_w, u"Garden");
  const std::u16string expected_w = u"Pi\u00F1ata #7: Garden";

  ctx = fx.MakeCtx({fmt_w, 7U, arg_w});
  RtlScwprintf(fx.ks, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == static_cast<std::int32_t>(expected_w.size()));

  fx.mem.Write<std::uint64_t>(va_va + 0U, 7ULL);
  fx.mem.Write<std::uint64_t>(va_va + 8U, static_cast<std::uint64_t>(arg_w));
  ctx = fx.MakeCtx({fmt_w, va_va});
  RtlVscwprintf(fx.ks, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == static_cast<std::int32_t>(expected_w.size()));

  // swprintf (unbounded 2 fixed args + varargs).
  fx.mem.ZeroGuest(dst_w, 128U);
  ctx = fx.MakeCtx({dst_w, fmt_w, 7U, arg_w});
  RtlSwprintf(fx.ks, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == static_cast<std::int32_t>(expected_w.size()));
  CHECK(read_utf16(dst_w, 64U) == expected_w);

  // _vsnwprintf: exact fit succeeds; insufficient buffer returns -1 and NUL-terminates.
  fx.mem.ZeroGuest(dst_w, 128U);
  ctx = fx.MakeCtx({dst_w, static_cast<std::uint32_t>(expected_w.size() + 1U), fmt_w, va_va});
  RtlVsnwprintf(fx.ks, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == static_cast<std::int32_t>(expected_w.size()));
  CHECK(read_utf16(dst_w, 64U) == expected_w);

  fx.mem.ZeroGuest(dst_w, 128U);
  ctx = fx.MakeCtx({dst_w, 7U, fmt_w, va_va});
  RtlVsnwprintf(fx.ks, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == -1);
  CHECK(read_utf16(dst_w, 64U) == u"Pi\u00F1ata");

  CHECK(fx.ks.object_table().ActiveHandleCount() == 0U);
}

TEST_CASE(
    "Sprint 11: UserMode KeEnterUserMode/KeContextFromKframes FPR+VR preservation across "
    "UM-SC & nested re-entry",
    "[kernel][xboxkrnl][sprint11]") {
  XboxkrnlFixture fx(/*init_backend=*/true);

  const ExportEntry* exp_leave_um = fx.ks.export_resolver().FindExport("xboxkrnl.exe", 0x007EU);
  REQUIRE(exp_leave_um != nullptr);
  REQUIRE(exp_leave_um->guest_address != 0U);

  const std::uint32_t pt_va =
      fx.mem.AllocatePhysical(0x2000U, 0x2000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t um_code_phys_va =
      fx.mem.AllocatePhysical(0x10000U, 0x10000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t um_data_phys_va =
      fx.mem.AllocatePhysical(0x10000U, 0x10000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(pt_va != 0U);
  REQUIRE(um_code_phys_va != 0U);
  REQUIRE(um_data_phys_va != 0U);

  const std::uint32_t pt_phys = xello::memory::Memory::PhysicalMirrorToPhysical(pt_va);
  const std::uint32_t code_phys = xello::memory::Memory::PhysicalMirrorToPhysical(um_code_phys_va);
  const std::uint32_t data_phys = xello::memory::Memory::PhysicalMirrorToPhysical(um_data_phys_va);
  fx.mem.ZeroGuest(pt_va, 0x2000U);
  fx.mem.ZeroGuest(um_code_phys_va, 0x10000U);
  fx.mem.ZeroGuest(um_data_phys_va, 0x10000U);

  const std::uint32_t page_dir_va = fx.scratch + 0x1000U;
  fx.mem.ZeroGuest(page_dir_va, 0x1000U);
  fx.mem.Write<std::uint16_t>(page_dir_va + 0x800U + (4U * 2U),
                              static_cast<std::uint16_t>(pt_phys >> 13U));
  fx.mem.Write<std::uint32_t>(pt_va + 0U, (code_phys & 0x1FFF0000U) | 0x3U);
  fx.mem.Write<std::uint32_t>(pt_va + 4U, (data_phys & 0x1FFF0000U) | 0x6U);

  // UserMode program at 0x20000000:
  //   0x20000000: lis r0, 0xDB; sc;              // trap #1 (outer, preserves f14/f1/v14)
  //   0x20000008: lis r8, 0x2001; stfd f14, 0(r8); stfd f1, 8(r8);
  //               li r9, 0x10; stvx v14, r9, r8; // store preserved f14, f1, v14 to data page
  //               lis r0, -1; sc;                // exit trap
  // Nested UserMode helper at 0x20000100:
  //   0x20000100: lis r8, 0x2001; lfd f14, 0x80(r8); lfd f1, 0x88(r8); // clobber f14, f1
  //               lis r0, -1; sc;                // exit nested run
  constexpr std::uint32_t ppc_stfd_f14_0_r8 = (54U << 26U) | (14U << 21U) | (8U << 16U) | 0U;
  constexpr std::uint32_t ppc_stfd_f1_8_r8 = (54U << 26U) | (1U << 21U) | (8U << 16U) | 8U;
  constexpr std::uint32_t ppc_lfd_f14_80_r8 = (50U << 26U) | (14U << 21U) | (8U << 16U) | 0x80U;
  constexpr std::uint32_t ppc_lfd_f1_88_r8 = (50U << 26U) | (1U << 21U) | (8U << 16U) | 0x88U;
  // stvx v14, r9, r8 -> primary=31, vS=14, rA=9, rB=8, XO=231 (0xE7)
  constexpr std::uint32_t ppc_stvx_v14_r9_r8 =
      (31U << 26U) | (14U << 21U) | (9U << 16U) | (8U << 11U) | (231U << 1U);

  const std::array<std::uint32_t, 10> um_outer = {
      PpcAddis(0U, 0U, 0x00DB),
      ppc_sc,
      PpcAddis(8U, 0U, 0x2001),
      ppc_stfd_f14_0_r8,
      ppc_stfd_f1_8_r8,
      PpcAddi(9U, 0U, 0x10),
      ppc_stvx_v14_r9_r8,
      0x3C00FFFFU,
      ppc_sc,
      ppc_blr,
  };
  WriteGuestWords(fx.mem, um_code_phys_va + 0x000U, um_outer);

  const std::array<std::uint32_t, 6> um_nested = {
      PpcAddis(8U, 0U, 0x2001), ppc_lfd_f14_80_r8, ppc_lfd_f1_88_r8, 0x3C00FFFFU, ppc_sc, ppc_blr,
  };
  WriteGuestWords(fx.mem, um_code_phys_va + 0x100U, um_nested);

  // Poison floats for nested run to load into f14 / f1.
  fx.mem.Write<std::uint64_t>(um_data_phys_va + 0x80U, std::bit_cast<std::uint64_t>(-999.5));
  fx.mem.Write<std::uint64_t>(um_data_phys_va + 0x88U, std::bit_cast<std::uint64_t>(12345.25));

  // TrapHandler saves the KTRAP_FRAME pointer into `trap_ptr_slot` and calls KeLeaveUserMode(1) on
  // id=0xDB, or KeLeaveUserMode(0) on id=0xFFFF.
  const std::uint32_t trap_copy_va = fx.scratch + 0x2000U;
  const std::uint32_t trap_ptr_slot = fx.scratch + 0x2200U;
  const std::uint32_t trap_va =
      fx.mem.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kExecuteReadWrite);
  REQUIRE(trap_va != 0U);
  constexpr std::uint32_t ppc_mflr_r0 = 0x7C0802A6U;
  constexpr std::uint32_t ppc_mtctr_r12 = 0x7D8903A6U;
  constexpr std::uint32_t ppc_bctrl = 0x4E800421U;
  constexpr std::uint32_t ppc_stwu_r1_m64 = 0x9421FFC0U;
  constexpr std::uint32_t ppc_cmpw_r5_r6 = 0x7C053000U;
  const auto ppc_bne = [](std::int16_t disp) noexcept {
    return (16U << 26U) | (4U << 21U) | (2U << 16U) | (static_cast<std::uint16_t>(disp) & 0xFFFCU);
  };
  const std::uint32_t fn_leave = exp_leave_um->guest_address;
  const std::array<std::uint32_t, 18> trap_handler = {
      ppc_mflr_r0,
      PpcStw(0U, 1U, 8),
      ppc_stwu_r1_m64,
      PpcAddis(7U, 0U, static_cast<std::int16_t>(trap_ptr_slot >> 16U)),
      PpcOri(7U, 7U, static_cast<std::uint16_t>(trap_ptr_slot & 0xFFFFU)),
      PpcStw(4U, 7U, 0),         // *trap_ptr_slot = trap_frame_va
      PpcLwz(5U, 4U, 0x54),      // low32 of KTRAP_FRAME.r[0]
      PpcAddis(6U, 0U, 0x00DB),  // 0x00DB0000
      ppc_cmpw_r5_r6,
      PpcAddi(3U, 0U, 1),  // exit_status = 1 for id=0xDB
      ppc_bne(8),          // if != 0xDB, skip next? Wait: if !=, set r3=0!
      0x48000008U,         // b +8 (skip r3=0)
      PpcAddi(3U, 0U, 0),  // exit_status = 0
      PpcAddis(12U, 0U, static_cast<std::int16_t>(fn_leave >> 16U)),
      PpcOri(12U, 12U, static_cast<std::uint16_t>(fn_leave & 0xFFFFU)),
      ppc_mtctr_r12,
      ppc_bctrl,
      ppc_blr,
  };
  WriteGuestWords(fx.mem, trap_va, trap_handler);

  // Prepare full 0xA40 CONTEXT with explicit CONTROL|INTEGER|FLOATING_POINT|VECTOR (0x27) so
  // KeEnterUserMode loads initial FPR/VR state, and verify KeLeaveUserMode preserves live UserMode
  // FPRs (both callee-saved f14 and volatile f1) rather than clobbering them, while explicit
  // KeContextFromKframes + KeEnterUserMode(0x27) recovers the snapshotted outer FPR+VR state even
  // after an intervening nested run clobbers f14/f1.
  constexpr std::uint32_t k_ctx_full_flags = 0x00000027U;
  const std::uint32_t ctx_va = fx.scratch + 0x3000U;
  const std::uint32_t nested_ctx_va = fx.scratch + 0x4000U;
  fx.mem.ZeroGuest(ctx_va, 0xA40U);
  fx.mem.Write<std::uint32_t>(ctx_va + 0x000U, k_ctx_full_flags);
  fx.mem.Write<std::uint32_t>(ctx_va + 0x008U, 0x20000000U);                // Iar
  fx.mem.Write<std::uint64_t>(ctx_va + 0x018U + (1U * 8U), 0x2001F000ULL);  // r1 (SP)
  fx.mem.Write<std::uint64_t>(ctx_va + 0x128U + (14U * 8U),
                              std::bit_cast<std::uint64_t>(1.0));  // f14 = 1.0
  fx.mem.Write<std::uint64_t>(ctx_va + 0x128U + (1U * 8U),
                              std::bit_cast<std::uint64_t>(0.75));  // f1 = 0.75
  fx.mem.Write<std::uint32_t>(ctx_va + 0x240U + (14U * 16U) + 0U, 0x11223344U);
  fx.mem.Write<std::uint32_t>(ctx_va + 0x240U + (14U * 16U) + 4U, 0x55667788U);
  fx.mem.Write<std::uint32_t>(ctx_va + 0x240U + (14U * 16U) + 8U, 0x99AABBCCU);
  fx.mem.Write<std::uint32_t>(ctx_va + 0x240U + (14U * 16U) + 12U, 0xDDEEFF00U);

  fx.mem.ZeroGuest(nested_ctx_va, 0xA40U);
  fx.mem.Write<std::uint32_t>(nested_ctx_va + 0x008U, 0x20000100U);                // Iar
  fx.mem.Write<std::uint64_t>(nested_ctx_va + 0x018U + (1U * 8U), 0x2001E000ULL);  // distinct SP

  double live_f14_after_leave = 0.0;
  double live_f1_after_leave = 0.0;
  std::uint32_t st1 = 0xFFFFFFFFU;
  std::uint32_t st_nested = 0xFFFFFFFFU;
  std::uint32_t st2 = 0xFFFFFFFFU;

  auto thr = MakeObject<XHostThread>(&fx.ks, "s11-um-fpu-vr", [&](XHostThread& /*self*/) {
    auto ctx = fx.MakeCtx({0U, page_dir_va});
    KeCreateUserMode(fx.ks, ctx);
    ctx = fx.MakeCtx({});
    KeFlushUserModeCurrentTb(fx.ks, ctx);

    // 1. Enter outer UserMode with ContextFlags == 0x27 and distinct pre-existing kernel f14.
    ctx = fx.MakeCtx({ctx_va, trap_va, 0U, 0U});
    ctx.f[14] = 42.25;
    KeEnterUserMode(fx.ks, ctx);
    st1 = static_cast<std::uint32_t>(ctx.r[3]);
    live_f14_after_leave = ctx.f[14];
    live_f1_after_leave = ctx.f[1];

    // Copy outer KTRAP_FRAME onto local buffer (just like XNA RuntimeHost does!).
    const auto tf_va = fx.mem.Read<std::uint32_t>(trap_ptr_slot);
    std::array<std::uint8_t, 0x1C0U> tf_bytes{};
    fx.mem.CopyFromGuest(tf_bytes.data(), tf_va, tf_bytes.size());
    fx.mem.CopyToGuest(trap_copy_va, tf_bytes.data(), tf_bytes.size());

    // 2. Execute nested UserMode call that clobbers f14 & f1 with poison values!
    ctx = fx.MakeCtx({nested_ctx_va, trap_va, 0U, 0U});
    KeEnterUserMode(fx.ks, ctx);
    st_nested = static_cast<std::uint32_t>(ctx.r[3]);

    // 3. Reconstruct outer CONTEXT via KeContextFromKframes(trap_copy_va, ctx_va) with
    //    explicit full flags (0x27) after zeroing ctx_va first so values come from snapshot!
    fx.mem.ZeroGuest(ctx_va, 0xA40U);
    fx.mem.Write<std::uint32_t>(ctx_va + 0x000U, k_ctx_full_flags);
    ctx = fx.MakeCtx({trap_copy_va, ctx_va});
    KeContextFromKframes(fx.ks, ctx);

    // 4. Resume outer UserMode with ContextFlags == 0x27: it stores f14, f1, v14 to data page.
    ctx = fx.MakeCtx({ctx_va, trap_va, 0U, 0U});
    KeEnterUserMode(fx.ks, ctx);
    st2 = static_cast<std::uint32_t>(ctx.r[3]);

    ctx = fx.MakeCtx({0U});
    KeDeleteUserMode(fx.ks, ctx);
    return 0U;
  });
  REQUIRE(thr->Create(/*register_in_kernel=*/true));
  thr->Join();
  thr->MarkDetached();

  CHECK(st1 == 1U);
  CHECK(st_nested == 0U);
  CHECK(st2 == 0U);
  // Real Xbox 360 KeLeaveUserMode preserves live hardware FPRs (both callee-saved f14 and volatile
  // f1) rather than clobbering them with stale pre-entry kernel registers.
  CHECK(live_f14_after_leave == 1.0);
  CHECK(live_f1_after_leave == 0.75);

  // Verify resumed UserMode observed exact preserved f14 == 1.0, f1 == 0.75, and v14!
  CHECK(std::bit_cast<double>(fx.mem.Read<std::uint64_t>(um_data_phys_va + 0x00U)) == 1.0);
  CHECK(std::bit_cast<double>(fx.mem.Read<std::uint64_t>(um_data_phys_va + 0x08U)) == 0.75);
  CHECK(fx.mem.Read<std::uint32_t>(um_data_phys_va + 0x10U) == 0x11223344U);
  CHECK(fx.mem.Read<std::uint32_t>(um_data_phys_va + 0x14U) == 0x55667788U);
  CHECK(fx.mem.Read<std::uint32_t>(um_data_phys_va + 0x18U) == 0x99AABBCCU);
  CHECK(fx.mem.Read<std::uint32_t>(um_data_phys_va + 0x1CU) == 0xDDEEFF00U);

  REQUIRE(fx.mem.Deallocate(trap_va));
  REQUIRE(fx.mem.Deallocate(pt_va));
  REQUIRE(fx.mem.Deallocate(um_code_phys_va));
  REQUIRE(fx.mem.Deallocate(um_data_phys_va));
  CHECK(fx.ks.object_table().ActiveHandleCount() == 0U);
}

TEST_CASE(
    "Sprint11: XMACreateContext contiguous 320-slot physical table, 0x7FEA1800, and 4-arg "
    "MmMapIoSpace",
    "[kernel][xboxkrnl][audio][sprint11]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize(xello::memory::MemoryConfig{.protect_zero = true}));

  xello::apu::AuhalAudioConfig apu_cfg{};
  apu_cfg.headless_mode = true;
  apu_cfg.enable_pump_thread = false;
  apu_cfg.enable_xma_worker = false;
  apu_cfg.respect_cvars = false;
  xello::apu::AuhalAudioSystem apu(apu_cfg);
  REQUIRE(apu.Initialize(&mem));

  xello::kernel::KernelState ks;
  xello::kernel::KernelConfig kcfg{};
  kcfg.memory = &mem;
  kcfg.audio_system = &apu;
  REQUIRE(ks.Initialize(kcfg));
  xello::kernel::xboxkrnl::RegisterXboxkrnlExports(ks);

  const std::uint32_t scratch =
      mem.AllocateVirtual(0x10000U, 4096U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(scratch != 0U);

  auto make_ctx = [](std::initializer_list<std::uint64_t> args) {
    xello::cpu::ppc::PPCContext c{};
    std::size_t idx = 3U;
    for (const std::uint64_t v : args) {
      c.r[idx++] = v;
    }
    return c;
  };

  // 1. XAudioRegisterRenderDriverClient eagerly allocates the contiguous 320x64B physical XMA
  //    context table and exposes its 64 KiB-aligned 29-bit physical base via lwbrx(0x7FEA1800)
  //    BEFORE XMACreateContext is ever called (matching retail Forza 4 / RE:Rev2 xaudio2.lib).
  const std::uint32_t cb_struct = scratch + 0x000U;
  const std::uint32_t out_client_idx = scratch + 0x020U;
  mem.Write<std::uint32_t>(cb_struct + 0U, 0x82001000U);
  mem.Write<std::uint32_t>(cb_struct + 4U, 0x82002000U);
  auto ctx = make_ctx({cb_struct, out_client_idx});
  xello::kernel::xboxkrnl::XAudioRegisterRenderDriverClient(ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto client_idx = mem.Read<std::uint32_t>(out_client_idx);

  const auto table_phys_le = mem.Read<std::uint32_t>(xello::apu::xma_mmio_base_addr +
                                                     xello::apu::xma_mmio_context_array_ptr);
  const std::uint32_t table_phys = std::byteswap(table_phys_le);
  REQUIRE(table_phys != 0U);
  CHECK((table_phys & 0xFFFFU) == 0U);  // 64 KiB aligned
  CHECK(table_phys < xello::memory::physical_ram_size);

  // 2. XMACreateContext returns strictly contiguous 64-byte slots inside that physical table, and
  //    authentic 4-arg MmMapIoSpace(r3=2, r4=phys, r5=0x40, r6=0x404) maps each physical slot back
  //    to its exact 0xA0xxxxxx physical mirror address.
  constexpr std::uint32_t slot_count = 6U;
  std::array<std::uint32_t, slot_count> handles{};
  const std::uint32_t out_handle_ptr = scratch + 0x040U;
  for (std::uint32_t i = 0U; i < slot_count; ++i) {
    ctx = make_ctx({out_handle_ptr});
    xello::kernel::xboxkrnl::XMACreateContext(ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    handles[i] = mem.Read<std::uint32_t>(out_handle_ptr);
    REQUIRE(handles[i] != 0U);

    ctx = make_ctx({handles[i]});
    xello::kernel::xboxkrnl::MmGetPhysicalAddress(ks, ctx);
    const auto slot_phys = static_cast<std::uint32_t>(ctx.r[3]);
    CHECK(slot_phys == table_phys + (i * 64U));

    ctx = make_ctx({2U, slot_phys, 0x40U, 0x404U});
    xello::kernel::xboxkrnl::MmMapIoSpace(ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == handles[i]);
  }

  for (std::uint32_t i = 0U; i < slot_count; ++i) {
    ctx = make_ctx({handles[i]});
    xello::kernel::xboxkrnl::XMAReleaseContext(ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    // `[P1-KRN-05]`: XMAReleaseContext must rebind slot back to canonical table_va + i*64 (not 0).
    REQUIRE(apu.xma_decoder() != nullptr);
    REQUIRE(apu.xma_decoder()->context(i) != nullptr);
    CHECK(apu.xma_decoder()->context(i)->guest_ptr() == handles[i]);
  }

  ctx = make_ctx({client_idx});
  xello::kernel::xboxkrnl::XAudioUnregisterRenderDriverClient(ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  xello::kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
  ks.Shutdown();
  apu.Shutdown();
  REQUIRE(mem.Deallocate(scratch));
  CHECK(ks.object_table().ActiveHandleCount() == 0U);
}

TEST_CASE(
    "Sprint 13 [P0-KRN-01]: centralized guest DISPATCHER_HEADER::SignalState (+0x04) coherence",
    "[kernel][xboxkrnl][sync][sprint13]") {
  XboxkrnlFixture fx(/*init_backend=*/false);

  // 1. Auto-reset XEvent (kSynchronizationEvent) with a blocked waiter: KeSetEvent MUST write 0
  //    (post-wake consumed state) into guest +0x04, NEVER blindly overwriting +0x04 with 1.
  const std::uint32_t sync_ev_va = fx.scratch + 0x000U;
  fx.mem.ZeroGuest(sync_ev_va, 0x10U);
  auto ctx = fx.MakeCtx({sync_ev_va, 1U /*SynchronizationEvent*/, 0U});
  KeInitializeEvent(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(sync_ev_va + 0x04U) == 0U);

  ObjectRef<XObject> raw_ev = fx.ks.object_table().LookupByGuestPtr(sync_ev_va);
  REQUIRE(raw_ev != nullptr);
  auto* sync_ev = static_cast<XEvent*>(raw_ev.Get());

  // Uncontested Set -> guest +0x04 == 1; Reset -> guest +0x04 == 0.
  ctx = fx.MakeCtx({sync_ev_va, 0U, 0U});
  KeSetEvent(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(sync_ev_va + 0x04U) == 1U);
  ctx = fx.MakeCtx({sync_ev_va});
  KeResetEvent(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(sync_ev_va + 0x04U) == 0U);

  // Spawn waiter thread blocked on KeWaitForSingleObject(sync_ev_va), then call KeSetEvent.
  std::atomic<bool> waiter_entering{false};
  std::atomic<std::uint32_t> wait_status{0xFFFFFFFFU};
  std::thread waiter([&]() {
    waiter_entering.store(true, std::memory_order_release);
    auto wctx = fx.MakeCtx({sync_ev_va, 0U, 0U, 0U, 0U});
    KeWaitForSingleObject(fx.ks, wctx);
    wait_status.store(static_cast<std::uint32_t>(wctx.r[3]), std::memory_order_release);
  });
  while (!waiter_entering.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(15));

  ctx = fx.MakeCtx({sync_ev_va, 0U, 0U});
  KeSetEvent(fx.ks, ctx);
  waiter.join();
  CHECK(wait_status.load(std::memory_order_acquire) == x_status_success);
  CHECK(sync_ev->QueryState() == 0);
  CHECK(fx.mem.Read<std::uint32_t>(sync_ev_va + 0x04U) == 0U);

  // 2. XTimer::OnTimerFired (both NotificationTimer and SynchronizationTimer) mirrors +0x04.
  const std::uint32_t notif_tmr_va = fx.scratch + 0x040U;
  const std::uint32_t sync_tmr_va = fx.scratch + 0x080U;
  fx.mem.ZeroGuest(notif_tmr_va, 0x30U);
  fx.mem.ZeroGuest(sync_tmr_va, 0x30U);
  ctx = fx.MakeCtx({notif_tmr_va, 0U /*NotificationTimer*/});
  KeInitializeTimerEx(fx.ks, ctx);
  ctx = fx.MakeCtx({sync_tmr_va, 1U /*SynchronizationTimer*/});
  KeInitializeTimerEx(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(notif_tmr_va + 0x04U) == 0U);
  CHECK(fx.mem.Read<std::uint32_t>(sync_tmr_va + 0x04U) == 0U);

  // Arm both timers for 5 ms relative due time (-50,000 * 100ns).
  const auto due_5ms = static_cast<std::uint64_t>(-50000LL);
  ctx = fx.MakeCtx({notif_tmr_va, due_5ms, 0U, 0U});
  KeSetTimerEx(fx.ks, ctx);
  ctx = fx.MakeCtx({sync_tmr_va, due_5ms, 0U, 0U});
  KeSetTimerEx(fx.ks, ctx);

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
  while (std::chrono::steady_clock::now() < deadline &&
         (fx.mem.Read<std::uint32_t>(notif_tmr_va + 0x04U) == 0U ||
          fx.mem.Read<std::uint32_t>(sync_tmr_va + 0x04U) == 0U)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  CHECK(fx.mem.Read<std::uint32_t>(notif_tmr_va + 0x04U) == 1U);
  CHECK(fx.mem.Read<std::uint32_t>(sync_tmr_va + 0x04U) == 1U);

  // Waiting on SynchronizationTimer consumes it and resets guest +0x04 back to 0.
  ctx = fx.MakeCtx({sync_tmr_va, 0U, 0U, 0U, 0U});
  KeWaitForSingleObject(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(sync_tmr_va + 0x04U) == 0U);

  // Waiting on NotificationTimer leaves guest +0x04 == 1; re-arming resets guest +0x04 to 0.
  ctx = fx.MakeCtx({notif_tmr_va, 0U, 0U, 0U, 0U});
  KeWaitForSingleObject(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(notif_tmr_va + 0x04U) == 1U);
  ctx = fx.MakeCtx({notif_tmr_va, static_cast<std::uint64_t>(-50000000LL), 0U, 0U});
  KeSetTimerEx(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(notif_tmr_va + 0x04U) == 0U);
  ctx = fx.MakeCtx({notif_tmr_va});
  KeCancelTimer(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(notif_tmr_va + 0x04U) == 0U);

  // 3. XSemaphore & XMutant guest +0x04 coherence across Acquire / Release.
  const std::uint32_t sem_va = fx.scratch + 0x0C0U;
  fx.mem.ZeroGuest(sem_va, 0x20U);
  ctx = fx.MakeCtx({sem_va, 1U, 4U});
  KeInitializeSemaphore(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(sem_va + 0x04U) == 1U);
  ctx = fx.MakeCtx({sem_va, 0U, 2U, 0U});
  KeReleaseSemaphore(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(sem_va + 0x04U) == 3U);
  ctx = fx.MakeCtx({sem_va, 0U, 0U, 0U, 0U});
  KeWaitForSingleObject(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(sem_va + 0x04U) == 2U);

  const std::uint32_t mut_va = fx.scratch + 0x100U;
  fx.mem.ZeroGuest(mut_va, 0x20U);
  ctx = fx.MakeCtx({mut_va, 0U});
  KeInitializeMutant(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(mut_va + 0x04U) == 1U);
  ctx = fx.MakeCtx({mut_va, 0U, 0U, 0U, 0U});
  KeWaitForSingleObject(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(mut_va + 0x04U) == 0U);
  ctx = fx.MakeCtx({mut_va, 0U, 0U, 0U});
  KeReleaseMutant(fx.ks, ctx);
  CHECK(fx.mem.Read<std::uint32_t>(mut_va + 0x04U) == 1U);

  raw_ev.Reset();
  CHECK(fx.ks.object_table().ActiveHandleCount() == 0U);
}

TEST_CASE(
    "Sprint 13 [P0-KRN-02]: CSpecificHandler C_SCOPE_TABLE (__try/__except/__finally) & XDK "
    "millicode prolog unwind",
    "[kernel][xboxkrnl][seh][sprint13]") {
  XboxkrnlFixture fx(/*init_backend=*/false);

  constexpr std::uint32_t k_base = 0x82200000U;
  constexpr std::uint32_t k_img_size = 0x4000U;
  constexpr std::uint32_t k_outer_begin = k_base + 0x1010U;
  constexpr std::uint32_t k_outer_call_pc = k_base + 0x1030U;
  constexpr std::uint32_t k_outer_jump_target = k_base + 0x1070U;
  constexpr std::uint32_t k_inner_begin = k_base + 0x1110U;
  constexpr std::uint32_t k_inner_raise_pc = k_base + 0x1140U;
  constexpr std::uint32_t k_savegprlr_va = k_base + 0x1200U;
  constexpr std::uint32_t k_savefpr_va = k_base + 0x1240U;
  constexpr std::uint32_t k_savevmx14_va = k_base + 0x1280U;
  constexpr std::uint32_t k_savevmx64_va = k_base + 0x12C0U;
  constexpr std::uint32_t k_non_milli_va = k_base + 0x1300U;

  const ExportEntry* csh_exp = fx.ks.export_resolver().FindExport("xboxkrnl.exe", 0x01A5U);
  REQUIRE(csh_exp != nullptr);
  REQUIRE(csh_exp->guest_address != 0U);
  const std::uint32_t csh_thunk = csh_exp->guest_address;

  struct SehTrace {
    std::int32_t filter_return = 1;
    std::uint32_t filter_calls = 0U;
    std::uint32_t filter_seen_code = 0U;
    std::uint32_t filter_seen_frame = 0U;
    std::vector<std::uint32_t> finally_order;
    std::vector<std::uint32_t> finally_abnormal;
    std::vector<std::uint32_t> finally_frames;
  };
  static SehTrace* g_seh_trace = nullptr;
  SehTrace trace{};
  g_seh_trace = &trace;

  const std::uint32_t filter_thunk = fx.ks.hle_dispatcher().RegisterHandler(
      "seh_s13.xex", 10U, "FilterFunclet", [](KernelState& ks, xello::cpu::ppc::PPCContext& hctx) {
        if (g_seh_trace != nullptr && ks.memory() != nullptr) {
          ++g_seh_trace->filter_calls;
          const std::uint32_t exc_ptrs = ArgGuestAddr(hctx, 0U);
          g_seh_trace->filter_seen_frame = ArgGuestAddr(hctx, 1U);
          if (exc_ptrs != 0U) {
            const auto exc_rec = ks.memory()->Read<std::uint32_t>(exc_ptrs + 0x00U);
            if (exc_rec != 0U) {
              g_seh_trace->filter_seen_code = ks.memory()->Read<std::uint32_t>(exc_rec + 0x00U);
            }
          }
          ReturnS32(hctx, g_seh_trace->filter_return);
        } else {
          ReturnS32(hctx, 0);
        }
      });
  const std::uint32_t callee_finally_thunk = fx.ks.hle_dispatcher().RegisterHandler(
      "seh_s13.xex", 11U, "CalleeFinally",
      [](KernelState& /*ks*/, xello::cpu::ppc::PPCContext& hctx) {
        if (g_seh_trace != nullptr) {
          g_seh_trace->finally_order.push_back(1U);
          g_seh_trace->finally_abnormal.push_back(ArgU32(hctx, 0U));
          g_seh_trace->finally_frames.push_back(ArgGuestAddr(hctx, 1U));
        }
        ReturnU32(hctx, 0U);
      });
  const std::uint32_t inner_finally_thunk = fx.ks.hle_dispatcher().RegisterHandler(
      "seh_s13.xex", 12U, "InnerFinally",
      [](KernelState& /*ks*/, xello::cpu::ppc::PPCContext& hctx) {
        if (g_seh_trace != nullptr) {
          g_seh_trace->finally_order.push_back(2U);
          g_seh_trace->finally_abnormal.push_back(ArgU32(hctx, 0U));
          g_seh_trace->finally_frames.push_back(ArgGuestAddr(hctx, 1U));
        }
        ReturnU32(hctx, 0U);
      });
  const std::uint32_t outer_finally_thunk = fx.ks.hle_dispatcher().RegisterHandler(
      "seh_s13.xex", 13U, "OuterFinally",
      [](KernelState& /*ks*/, xello::cpu::ppc::PPCContext& hctx) {
        if (g_seh_trace != nullptr) {
          g_seh_trace->finally_order.push_back(3U);
          g_seh_trace->finally_abnormal.push_back(ArgU32(hctx, 0U));
          g_seh_trace->finally_frames.push_back(ArgGuestAddr(hctx, 1U));
        }
        ReturnU32(hctx, 0U);
      });

  const std::uint32_t outer_scope_va = fx.scratch + 0x200U;
  const std::uint32_t inner_scope_va = fx.scratch + 0x280U;
  fx.mem.Write<std::uint32_t>(outer_scope_va + 0x00U, 3U);
  fx.mem.Write<std::uint32_t>(outer_scope_va + 0x04U, k_base + 0x1020U);
  fx.mem.Write<std::uint32_t>(outer_scope_va + 0x08U, k_base + 0x1050U);
  fx.mem.Write<std::uint32_t>(outer_scope_va + 0x0CU, inner_finally_thunk);
  fx.mem.Write<std::uint32_t>(outer_scope_va + 0x10U, 0U);
  fx.mem.Write<std::uint32_t>(outer_scope_va + 0x14U, k_base + 0x1018U);
  fx.mem.Write<std::uint32_t>(outer_scope_va + 0x18U, k_base + 0x1060U);
  fx.mem.Write<std::uint32_t>(outer_scope_va + 0x1CU, filter_thunk);
  fx.mem.Write<std::uint32_t>(outer_scope_va + 0x20U, k_outer_jump_target);
  fx.mem.Write<std::uint32_t>(outer_scope_va + 0x24U, k_base + 0x1010U);
  fx.mem.Write<std::uint32_t>(outer_scope_va + 0x28U, k_base + 0x1088U);
  fx.mem.Write<std::uint32_t>(outer_scope_va + 0x2CU, outer_finally_thunk);
  fx.mem.Write<std::uint32_t>(outer_scope_va + 0x30U, 0U);

  fx.mem.Write<std::uint32_t>(inner_scope_va + 0x00U, 1U);
  fx.mem.Write<std::uint32_t>(inner_scope_va + 0x04U, k_base + 0x1120U);
  fx.mem.Write<std::uint32_t>(inner_scope_va + 0x08U, k_base + 0x1160U);
  fx.mem.Write<std::uint32_t>(inner_scope_va + 0x0CU, callee_finally_thunk);
  fx.mem.Write<std::uint32_t>(inner_scope_va + 0x10U, 0U);

  auto write_be32 = [](std::vector<std::byte>& buf, std::size_t off, std::uint32_t v) {
    buf[off + 0U] = static_cast<std::byte>((v >> 24U) & 0xFFU);
    buf[off + 1U] = static_cast<std::byte>((v >> 16U) & 0xFFU);
    buf[off + 2U] = static_cast<std::byte>((v >> 8U) & 0xFFU);
    buf[off + 3U] = static_cast<std::byte>(v & 0xFFU);
  };
  auto write_le16 = [](std::vector<std::byte>& buf, std::size_t off, std::uint16_t v) {
    buf[off + 0U] = static_cast<std::byte>(v & 0xFFU);
    buf[off + 1U] = static_cast<std::byte>((static_cast<std::uint32_t>(v) >> 8U) & 0xFFU);
  };
  auto write_le32 = [](std::vector<std::byte>& buf, std::size_t off, std::uint32_t v) {
    buf[off + 0U] = static_cast<std::byte>(v & 0xFFU);
    buf[off + 1U] = static_cast<std::byte>((static_cast<std::uint32_t>(v) >> 8U) & 0xFFU);
    buf[off + 2U] = static_cast<std::byte>((v >> 16U) & 0xFFU);
    buf[off + 3U] = static_cast<std::byte>((v >> 24U) & 0xFFU);
  };
  auto encode_bl = [](std::uint32_t pc, std::uint32_t target) -> std::uint32_t {
    const auto delta = static_cast<std::int32_t>(target - pc);
    return (18U << 26U) | (static_cast<std::uint32_t>(delta) & 0x03FFFFFCU) | 1U;
  };
  auto encode_stvx128 = [](std::uint32_t vs, std::uint32_t ra, std::uint32_t rb) -> std::uint32_t {
    return (4U << 26U) | ((vs & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | ((rb & 0x1FU) << 11U) |
           (7U << 6U) | (((vs >> 5U) & 0x3U) << 2U) | 0x03U;
  };

  std::vector<std::byte> pe(k_img_size, std::byte{0});
  pe[0] = std::byte{'M'};
  pe[1] = std::byte{'Z'};
  write_le32(pe, 0x3CU, 0x80U);
  pe[0x80U] = std::byte{'P'};
  pe[0x81U] = std::byte{'E'};
  write_le16(pe, 0x84U, 0x01F2U);
  write_le16(pe, 0x86U, 2U);
  write_le16(pe, 0x94U, 0xE0U);
  write_le16(pe, 0x98U, 0x010BU);
  write_le32(pe, 0x98U + 0x10U, 0x1010U);
  write_le32(pe, 0x98U + 0x1CU, k_base);
  write_le32(pe, 0x98U + 0x38U, k_img_size);
  write_le32(pe, 0x98U + 0x5CU, 16U);
  write_le32(pe, 0x98U + 0x78U, 0x3000U);
  write_le32(pe, 0x98U + 0x7CU, 16U);
  std::memcpy(pe.data() + 0x178U, ".text\0\0\0", 8U);
  write_le32(pe, 0x178U + 0x08U, 0x2000U);
  write_le32(pe, 0x178U + 0x0CU, 0x1000U);
  write_le32(pe, 0x178U + 0x10U, 0x2000U);
  write_le32(pe, 0x178U + 0x14U, 0x1000U);
  write_le32(pe, 0x178U + 0x24U, 0x60000020U);
  std::memcpy(pe.data() + 0x1A0U, ".pdata\0\0", 8U);
  write_le32(pe, 0x1A0U + 0x08U, 0x1000U);
  write_le32(pe, 0x1A0U + 0x0CU, 0x3000U);
  write_le32(pe, 0x1A0U + 0x10U, 0x1000U);
  write_le32(pe, 0x1A0U + 0x14U, 0x3000U);
  write_le32(pe, 0x1A0U + 0x24U, 0x40000040U);

  write_be32(pe, 0x1008U, csh_thunk);
  write_be32(pe, 0x100CU, outer_scope_va);
  write_be32(pe, 0x1010U, 0x60000000U);

  write_be32(pe, 0x1108U, csh_thunk);
  write_be32(pe, 0x110CU, inner_scope_va);
  write_be32(pe, 0x1110U, 0x7D8802A6U);
  write_be32(pe, 0x1114U, encode_bl(k_base + 0x1114U, k_savegprlr_va));
  write_be32(pe, 0x1118U, encode_bl(k_base + 0x1118U, k_savefpr_va));
  write_be32(pe, 0x111CU, (14U << 26U) | (11U << 21U) | (1U << 16U) | 0xFF00U);
  write_be32(pe, 0x1120U, encode_bl(k_base + 0x1120U, k_savevmx14_va));
  write_be32(pe, 0x1124U, (14U << 26U) | (11U << 21U) | (1U << 16U) | 0xFE00U);
  write_be32(pe, 0x1128U, encode_bl(k_base + 0x1128U, k_savevmx64_va));
  write_be32(pe, 0x112CU, encode_bl(k_base + 0x112CU, k_non_milli_va));
  write_be32(pe, 0x1130U, (62U << 26U) | (1U << 21U) | (1U << 16U) | 0xFC01U);

  write_be32(pe, 0x1200U, (62U << 26U) | (14U << 21U) | (1U << 16U) | 0xFFE0U);
  write_be32(pe, 0x1204U, (62U << 26U) | (29U << 21U) | (1U << 16U) | 0xFFE8U);
  write_be32(pe, 0x1208U, (36U << 26U) | (12U << 21U) | (1U << 16U) | 0xFFF8U);
  write_be32(pe, 0x120CU, 0x4E800020U);

  write_be32(pe, 0x1240U, (54U << 26U) | (14U << 21U) | (1U << 16U) | 0xFFC0U);
  write_be32(pe, 0x1244U, (54U << 26U) | (31U << 21U) | (1U << 16U) | 0xFFC8U);
  write_be32(pe, 0x1248U, 0x4E800020U);

  write_be32(pe, 0x1280U, (14U << 26U) | (12U << 21U) | (0U << 16U) | 0xFFE0U);
  write_be32(pe, 0x1284U, (31U << 26U) | (14U << 21U) | (12U << 16U) | (11U << 11U) | (231U << 1U));
  write_be32(pe, 0x1288U, (14U << 26U) | (12U << 21U) | (0U << 16U) | 0xFFF0U);
  write_be32(pe, 0x128CU, (31U << 26U) | (31U << 21U) | (12U << 16U) | (11U << 11U) | (231U << 1U));
  write_be32(pe, 0x1290U, 0x4E800020U);

  write_be32(pe, 0x12C0U, (14U << 26U) | (12U << 21U) | (0U << 16U) | 0xFFE0U);
  write_be32(pe, 0x12C4U, encode_stvx128(64U, 12U, 11U));
  write_be32(pe, 0x12C8U, (14U << 26U) | (12U << 21U) | (0U << 16U) | 0xFFF0U);
  write_be32(pe, 0x12CCU, encode_stvx128(127U, 12U, 11U));
  write_be32(pe, 0x12D0U, 0x4E800020U);

  write_be32(pe, 0x1300U, (32U << 26U) | (0U << 21U) | (1U << 16U) | 0U);
  write_be32(pe, 0x1304U, (62U << 26U) | (28U << 21U) | (1U << 16U) | 0xFFD8U);
  write_be32(pe, 0x1308U, 0x4E800020U);

  write_be32(pe, 0x3000U, k_outer_begin);
  write_be32(pe, 0x3004U, 1U | (32U << 8U) | (1U << 30U) | (1U << 31U));
  write_be32(pe, 0x3008U, k_inner_begin);
  write_be32(pe, 0x300CU, 9U | (24U << 8U) | (1U << 30U) | (1U << 31U));

  constexpr std::uint32_t k_data_off = 0x400U;
  constexpr std::uint32_t k_sec_off = 0x100U;
  std::vector<std::byte> xex(k_data_off + pe.size(), std::byte{0});
  xex[0] = std::byte{'X'};
  xex[1] = std::byte{'E'};
  xex[2] = std::byte{'X'};
  xex[3] = std::byte{'2'};
  write_be32(xex, 0x04U, 0x00000001U);
  write_be32(xex, 0x08U, k_data_off);
  write_be32(xex, 0x10U, k_sec_off);
  write_be32(xex, 0x14U, 3U);
  write_be32(xex, 0x18U, static_cast<std::uint32_t>(Xex2OptHeaderKey::kImageBaseAddress));
  write_be32(xex, 0x1CU, k_base);
  write_be32(xex, 0x20U, static_cast<std::uint32_t>(Xex2OptHeaderKey::kEntryPoint));
  write_be32(xex, 0x24U, k_outer_begin);
  write_be32(xex, 0x28U, static_cast<std::uint32_t>(Xex2OptHeaderKey::kBaseFileFormat));
  write_be32(xex, 0x2CU, 0x40U);
  write_be32(xex, 0x40U, 8U);
  write_be32(xex, 0x44U, 0U);
  write_be32(xex, k_sec_off + 0x00U, 0x184U);
  write_be32(xex, k_sec_off + 0x04U, k_img_size);
  std::memcpy(xex.data() + k_data_off, pe.data(), pe.size());

  XexLoadResult load_res{};
  XexModule* mod =
      fx.ks.module_manager().LoadModuleFromBuffer("seh_s13.xex", xex, XexKeyRing{}, &load_res);
  REQUIRE(mod != nullptr);
  REQUIRE(load_res.ok());

  const std::uint32_t inner_sp = fx.scratch + 0x400U;
  const std::uint32_t outer_sp = inner_sp + 0x400U;
  const std::uint32_t root_sp = outer_sp + 0x100U;
  const std::uint32_t exc_rec_va = fx.scratch + 0xA00U;

  fx.mem.Write<std::uint32_t>(inner_sp, outer_sp);
  fx.mem.Write<std::uint32_t>(outer_sp, root_sp);
  fx.mem.Write<std::uint32_t>(root_sp, 0U);
  fx.mem.Write<std::uint32_t>(outer_sp - 8U, k_outer_call_pc);
  fx.mem.Write<std::uint64_t>(outer_sp - 0x20U, 0x14141414AABBCCDDU);
  fx.mem.Write<std::uint64_t>(outer_sp - 0x18U, 0x29292929EEFF0011U);
  fx.mem.Write<std::uint64_t>(outer_sp - 0x28U, 0xBAD0BAD0BAD0BAD0U);
  fx.mem.Write<std::uint64_t>(outer_sp - 0x40U, std::bit_cast<std::uint64_t>(14.25));
  fx.mem.Write<std::uint64_t>(outer_sp - 0x38U, std::bit_cast<std::uint64_t>(-31.75));
  for (std::uint32_t k = 0U; k < 4U; ++k) {
    fx.mem.Write<std::uint32_t>((outer_sp - 0x120U) + (k * 4U), 0x14000000U + k);
    fx.mem.Write<std::uint32_t>((outer_sp - 0x110U) + (k * 4U), 0x31000000U + k);
    fx.mem.Write<std::uint32_t>((outer_sp - 0x220U) + (k * 4U), 0x64000000U + k);
    fx.mem.Write<std::uint32_t>((outer_sp - 0x210U) + (k * 4U), 0x7F000000U + k);
  }

  fx.mem.ZeroGuest(exc_rec_va, 0x50U);
  fx.mem.Write<std::uint32_t>(exc_rec_va + 0x00U, 0xC0000005U);

  auto ctx = fx.MakeCtx({exc_rec_va});
  ctx.r[1] = inner_sp;
  ctx.lr = k_inner_raise_pc;
  ctx.r[14] = 0ULL;
  ctx.r[28] = 0x5555555555555555ULL;
  ctx.r[29] = 0ULL;
  ctx.f[14] = 0.0;
  ctx.f[31] = 0.0;
  RtlRaiseException(fx.ks, ctx);

  CHECK(trace.filter_calls == 1U);
  CHECK(trace.filter_seen_code == 0xC0000005U);
  CHECK(trace.filter_seen_frame == outer_sp);
  REQUIRE(trace.finally_order.size() == 2U);
  CHECK(trace.finally_order[0] == 1U);
  CHECK(trace.finally_order[1] == 2U);
  CHECK(trace.finally_abnormal[0] == 1U);
  CHECK(trace.finally_abnormal[1] == 1U);
  CHECK(trace.finally_frames[0] == inner_sp);
  CHECK(trace.finally_frames[1] == outer_sp);
  CHECK(ctx.r[1] == outer_sp);
  CHECK(ctx.lr == k_outer_jump_target);
  CHECK(ctx.dynamic_blr_target_pc == k_outer_jump_target);
  CHECK(ctx.r[3] == 0xC0000005ULL);
  CHECK(ctx.r[14] == 0x14141414AABBCCDDU);
  CHECK(ctx.r[29] == 0x29292929EEFF0011U);
  CHECK(ctx.r[28] == 0x5555555555555555ULL);
  CHECK(ctx.f[14] == 14.25);
  CHECK(ctx.f[31] == -31.75);
  for (std::uint32_t k = 0U; k < 4U; ++k) {
    CHECK(ctx.v[14].u32[k] == 0x14000000U + k);
    CHECK(ctx.v[31].u32[k] == 0x31000000U + k);
    CHECK(ctx.v[64].u32[k] == 0x64000000U + k);
    CHECK(ctx.v[127].u32[k] == 0x7F000000U + k);
  }

  trace = SehTrace{};
  trace.filter_return = -1;
  fx.mem.Write<std::uint32_t>(exc_rec_va + 0x04U, 0U);
  ctx = fx.MakeCtx({exc_rec_va});
  ctx.r[1] = inner_sp;
  ctx.lr = k_inner_raise_pc;
  RtlRaiseException(fx.ks, ctx);
  CHECK(trace.filter_calls == 1U);
  CHECK(trace.finally_order.empty());
  CHECK(ctx.r[1] == inner_sp);

  trace = SehTrace{};
  fx.mem.Write<std::uint32_t>(outer_scope_va + 0x1CU, 1U);
  fx.mem.Write<std::uint32_t>(exc_rec_va + 0x04U, 0U);
  ctx = fx.MakeCtx({exc_rec_va});
  ctx.r[1] = inner_sp;
  ctx.lr = k_inner_raise_pc;
  RtlRaiseException(fx.ks, ctx);
  CHECK(trace.filter_calls == 0U);
  CHECK(trace.finally_order.size() == 2U);
  CHECK(ctx.r[1] == outer_sp);
  CHECK(ctx.lr == k_outer_jump_target);
  CHECK(ctx.r[3] == 0xC0000005ULL);

  g_seh_trace = nullptr;
  CHECK(fx.ks.object_table().ActiveHandleCount() == 0U);
}

TEST_CASE(
    "Sprint 13 [P1-KRN-04] & [P2-KRN-06..09]: guest string hardening, exact-fit snprintf, "
    "VdSetDisplayModeOverride f1, and ObjectTable::Reset handle-only drain",
    "[kernel][xboxkrnl][hardening][sprint13]") {
  XboxkrnlFixture fx(/*init_backend=*/false);

  CHECK(ReadGuestString(fx.mem, 0x30000000U, 64U).empty());
  CHECK(ReadGuestString(fx.mem, 0x7FC80000U, 64U).empty());
  CHECK(ReadGuestString(fx.mem, 0xFFFFFFFCU, 64U).empty());
  CHECK(WriteGuestString(fx.mem, 0x30000000U, "bad", 16U) == 0U);
  CHECK(WriteGuestString(fx.mem, 0x7FC80000U, "mmio", 16U) == 0U);
  CHECK(WriteGuestString(fx.mem, 0xFFFFFFFCU, "wrap", 16U) == 0U);
  CHECK(ReadGuestAnsiString(fx.mem, 0x7FC80000U).empty());
  CHECK(ReadGuestUnicodeString(fx.mem, 0x7FC80000U).empty());
  const std::uint32_t bad_ansi_va = fx.scratch + 0x000U;
  fx.mem.Write<std::uint16_t>(bad_ansi_va + 0U, 16U);
  fx.mem.Write<std::uint16_t>(bad_ansi_va + 2U, 16U);
  fx.mem.Write<std::uint32_t>(bad_ansi_va + 4U, 0x7F000000U);
  CHECK(ReadGuestAnsiString(fx.mem, bad_ansi_va).empty());
  CHECK(ReadGuestUnicodeString(fx.mem, bad_ansi_va).empty());

  const std::uint32_t fmt_a = fx.scratch + 0x040U;
  const std::uint32_t dst_a = fx.scratch + 0x080U;
  (void)WriteGuestString(fx.mem, fmt_a, "ABCD", 16U);
  fx.mem.FillGuest(dst_a, 0xEEU, 16U);
  auto ctx = fx.MakeCtx({dst_a, 4U, fmt_a});
  RtlSnprintf(fx.ks, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == 4);
  CHECK(fx.mem.Read<std::uint8_t>(dst_a + 0U) == 'A');
  CHECK(fx.mem.Read<std::uint8_t>(dst_a + 3U) == 'D');
  CHECK(fx.mem.Read<std::uint8_t>(dst_a + 4U) == 0xEEU);

  fx.mem.FillGuest(dst_a, 0xEEU, 16U);
  ctx = fx.MakeCtx({dst_a, 4U, fmt_a, 0U});
  RtlVsnprintf(fx.ks, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == 4);
  CHECK(fx.mem.Read<std::uint8_t>(dst_a + 3U) == 'D');
  CHECK(fx.mem.Read<std::uint8_t>(dst_a + 4U) == 0xEEU);

  const std::uint32_t fmt_w = fx.scratch + 0x100U;
  const std::uint32_t dst_w = fx.scratch + 0x140U;
  constexpr std::string_view k_wsrc = "WXYZ";
  for (std::size_t i = 0U; i < k_wsrc.size(); ++i) {
    fx.mem.Write<std::uint16_t>(fmt_w + static_cast<std::uint32_t>(i * 2U),
                                static_cast<std::uint16_t>(k_wsrc[i]));
  }
  fx.mem.Write<std::uint16_t>(fmt_w + 8U, 0U);
  fx.mem.FillGuest(dst_w, 0xDDU, 16U);
  ctx = fx.MakeCtx({dst_w, 4U, fmt_w});
  RtlSnwprintf(fx.ks, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == 4);
  CHECK(fx.mem.Read<std::uint16_t>(dst_w + 0U) == static_cast<std::uint16_t>('W'));
  CHECK(fx.mem.Read<std::uint16_t>(dst_w + 6U) == static_cast<std::uint16_t>('Z'));
  CHECK(fx.mem.Read<std::uint16_t>(dst_w + 8U) == 0xDDDDU);

  fx.mem.FillGuest(dst_w, 0xDDU, 16U);
  ctx = fx.MakeCtx({dst_w, 4U, fmt_w, 0U});
  RtlVsnwprintf(fx.ks, ctx);
  CHECK(static_cast<std::int32_t>(ctx.r[3]) == 4);
  CHECK(fx.mem.Read<std::uint16_t>(dst_w + 6U) == static_cast<std::uint16_t>('Z'));
  CHECK(fx.mem.Read<std::uint16_t>(dst_w + 8U) == 0xDDDDU);

  ctx = fx.MakeCtx({1280U, 720U, std::bit_cast<std::uint32_t>(50.0F)});
  ctx.f[1] = 120.0;
  VdSetDisplayModeOverride(fx.ks, ctx);
  CHECK(fx.gpu.GetCurrentDisplayMode().refresh_rate == 120.0F);

  struct TrackedHandleOnlyObject final : XObject {
    std::atomic<bool>* destroyed_flag = nullptr;
    TrackedHandleOnlyObject(KernelState* ks, std::atomic<bool>* flag)
        : XObject(ks, ObjectType::kEvent), destroyed_flag(flag) {}
    ~TrackedHandleOnlyObject() override {
      if (destroyed_flag != nullptr) {
        destroyed_flag->store(true, std::memory_order_release);
      }
    }
  };
  std::atomic<bool> destroyed{false};
  {
    ObjectTable tbl;
    auto obj = MakeObject<TrackedHandleOnlyObject>(&fx.ks, &destroyed);
    std::uint32_t h = x_invalid_handle_value;
    REQUIRE(tbl.AddHandle(obj.Get(), &h) == x_status_success);
    obj->RetainPointerReference();
    obj.Reset();
    CHECK_FALSE(destroyed.load(std::memory_order_acquire));
    tbl.Reset();
    CHECK(destroyed.load(std::memory_order_acquire));
    CHECK(tbl.ActiveHandleCount() == 0U);
  }
}

TEST_CASE(
    "Sprint 14 P1-KRN-03: ExRegisterThreadNotification, NtQueryTimer RemainingTime, "
    "and EtxProducer telemetry ordinals",
    "[kernel][xboxkrnl][sprint14]") {
  XboxkrnlFixture fx(/*init_backend=*/true);

  // 1. EtxProducerRegister (@820), EtxProducerLogEvent (@818), EtxProducerUnregister (@821).
  {
    const auto* exp818 = fx.ks.export_resolver().FindExport("xboxkrnl.exe", 0x0332U);
    const auto* exp820 = fx.ks.export_resolver().FindExport("xboxkrnl.exe", 0x0334U);
    const auto* exp821 = fx.ks.export_resolver().FindExport("xboxkrnl.exe", 0x0335U);
    REQUIRE(exp818 != nullptr);
    REQUIRE(exp820 != nullptr);
    REQUIRE(exp821 != nullptr);
    CHECK(exp818->implemented);
    CHECK(exp820->implemented);
    CHECK(exp821->implemented);

    const std::uint32_t out_reg_va = fx.scratch + 0x000U;
    fx.mem.Write<std::uint32_t>(out_reg_va, 0U);
    auto ctx = fx.MakeCtx({0x82001000U, 0U, 8U, 0U, 0x40U, out_reg_va});
    EtxProducerRegister(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    const auto reg_handle = fx.mem.Read<std::uint32_t>(out_reg_va);
    CHECK(reg_handle != 0U);

    ctx = fx.MakeCtx({reg_handle, 0U, 0U});
    EtxProducerLogEvent(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

    ctx = fx.MakeCtx({reg_handle});
    EtxProducerUnregister(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  }

  // 2. NtQueryTimer computes real decreasing RemainingTime (100-ns ticks) while armed, and 0
  //    when cancelled or fired.
  {
    const std::uint32_t h_ptr = fx.scratch + 0x040U;
    const std::uint32_t due_ptr = fx.scratch + 0x048U;
    const std::uint32_t info_ptr = fx.scratch + 0x060U;
    const std::uint32_t prev_ptr = fx.scratch + 0x080U;

    auto ctx = fx.MakeCtx({h_ptr, 0U, 0U});
    NtCreateTimer(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    const auto h_tmr = fx.mem.Read<std::uint32_t>(h_ptr);

    // Arm for 250 ms (-2,500,000 x 100 ns).
    fx.mem.Write<std::uint64_t>(due_ptr, static_cast<std::uint64_t>(-2'500'000LL));
    ctx = fx.MakeCtx({h_tmr, due_ptr, 0U, 0U, 0U, 0U, 0U, prev_ptr});
    NtSetTimerEx(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

    ctx = fx.MakeCtx({h_tmr, info_ptr});
    NtQueryTimer(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    const auto rem1 = static_cast<std::int64_t>(fx.mem.Read<std::uint64_t>(info_ptr + 0U));
    CHECK(rem1 > 0LL);
    CHECK(rem1 <= 2'500'000LL);
    CHECK(fx.mem.Read<std::uint8_t>(info_ptr + 8U) == 0U);

    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    ctx = fx.MakeCtx({h_tmr, info_ptr});
    NtQueryTimer(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    const auto rem2 = static_cast<std::int64_t>(fx.mem.Read<std::uint64_t>(info_ptr + 0U));
    CHECK(rem2 > 0LL);
    CHECK(rem2 < rem1);

    // Cancelling resets RemainingTime to 0.
    ctx = fx.MakeCtx({h_tmr, prev_ptr});
    NtCancelTimer(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    ctx = fx.MakeCtx({h_tmr, info_ptr});
    NtQueryTimer(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    CHECK(fx.mem.Read<std::uint64_t>(info_ptr + 0U) == 0ULL);

    // Short 5 ms timer expires -> RemainingTime == 0, TimerState == 1.
    fx.mem.Write<std::uint64_t>(due_ptr, static_cast<std::uint64_t>(-50'000LL));
    ctx = fx.MakeCtx({h_tmr, due_ptr, 0U, 0U, 0U, 0U, 0U, prev_ptr});
    NtSetTimerEx(fx.ks, ctx);
    REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    for (int i = 0; i < 100; ++i) {
      ctx = fx.MakeCtx({h_tmr, info_ptr});
      NtQueryTimer(fx.ks, ctx);
      if (fx.mem.Read<std::uint8_t>(info_ptr + 8U) == 1U) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    CHECK(fx.mem.Read<std::uint8_t>(info_ptr + 8U) == 1U);
    CHECK(fx.mem.Read<std::uint64_t>(info_ptr + 0U) == 0ULL);

    ctx = fx.MakeCtx({h_tmr});
    NtClose(fx.ks, ctx);
  }

  // 3. ExRegisterThreadNotification invokes registered guest callback on XThread creation
  //    (`create = 1`) and exit (`create = 0`), and stops firing once unregistered.
  {
    const std::uint32_t code_va =
        fx.mem.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kExecuteReadWrite);
    REQUIRE(code_va != 0U);
    const std::uint32_t entry_va = code_va;
    const std::uint32_t notif_cb_va = code_va + 0x100U;
    const std::uint32_t notif_reg_va = fx.scratch + 0x100U;
    const std::uint32_t log_va = fx.scratch + 0x140U;
    fx.mem.ZeroGuest(log_va, 0x40U);

    // Guest thread entry: `li r3, 0x55; blr`
    fx.mem.Write<std::uint32_t>(entry_va + 0U, 0x38600055U);  // li r3, 0x55
    fx.mem.Write<std::uint32_t>(entry_va + 4U, 0x4E800020U);  // blr

    // Guest thread notification callback(r3 = reg_ptr, r4 = create):
    //   Uses `log_va` via lis+ori into r9:
    //     r10 = *(u32*)(log_va + 0)  (count)
    //     *(u32*)(log_va + 8 + r10 * 8) = r3  (reg_ptr)
    //     *(u32*)(log_va + 12 + r10 * 8) = r4 (create)
    //     *(u32*)(log_va + 0) = r10 + 1
    //     blr
    const auto log_hi = static_cast<std::uint16_t>((log_va >> 16U) & 0xFFFFU);
    const auto log_lo = static_cast<std::uint16_t>(log_va & 0xFFFFU);
    const std::array<std::uint32_t, 9> cb_insns = {
        0x3D200000U | log_hi,  // lis r9, log_hi
        0x61290000U | log_lo,  // ori r9, r9, log_lo
        0x81490000U,           // lwz r10, 0(r9)
        0x554B1838U,           // slwi r11, r10, 3
        0x7D6B4A14U,           // add r11, r11, r9
        0x906B0008U,           // stw r3, 8(r11)
        0x908B000CU,           // stw r4, 12(r11)
        0x394A0001U,           // addi r10, r10, 1
        0x91490000U,           // stw r10, 0(r9)
    };
    for (std::size_t i = 0U; i < cb_insns.size(); ++i) {
      fx.mem.Write<std::uint32_t>(notif_cb_va + static_cast<std::uint32_t>(i * 4U), cb_insns[i]);
    }
    fx.mem.Write<std::uint32_t>(notif_cb_va + static_cast<std::uint32_t>(cb_insns.size() * 4U),
                                0x4E800020U);  // blr

    GuestExThreadNotification reg{};
    reg.routine = notif_cb_va;
    fx.mem.CopyToGuest(notif_reg_va, &reg, sizeof(reg));

    // Register notification.
    auto ctx = fx.MakeCtx({notif_reg_va, 1U});
    ExRegisterThreadNotification(fx.ks, ctx);
    CHECK(fx.mem.Read<std::uint32_t>(notif_reg_va + 0U) == notif_reg_va);

    // Spawn a guest XThread and join it.
    XThreadCreateParams tp{};
    tp.start_address = entry_va;
    tp.stack_size = 0x10000U;
    tp.name = "s14-notif-worker-1";
    auto t1 = MakeObject<XThread>(&fx.ks, tp);
    REQUIRE(t1->Create(/*register_in_kernel=*/true));
    t1->Join();
    CHECK(t1->exit_code() == 0x55U);
    t1->MarkDetached();
    t1.Reset();

    CHECK(fx.mem.Read<std::uint32_t>(log_va + 0U) == 2U);
    CHECK(fx.mem.Read<std::uint32_t>(log_va + 8U) == notif_reg_va);
    CHECK(fx.mem.Read<std::uint32_t>(log_va + 12U) == 1U);  // create = TRUE
    CHECK(fx.mem.Read<std::uint32_t>(log_va + 16U) == notif_reg_va);
    CHECK(fx.mem.Read<std::uint32_t>(log_va + 20U) == 0U);  // create = FALSE (exit)

    // Unregister and spawn a second thread -> callback count stays 2.
    ctx = fx.MakeCtx({notif_reg_va, 0U});
    ExRegisterThreadNotification(fx.ks, ctx);
    CHECK(fx.mem.Read<std::uint32_t>(notif_reg_va + 0U) == 0U);

    tp.name = "s14-notif-worker-2";
    auto t2 = MakeObject<XThread>(&fx.ks, tp);
    REQUIRE(t2->Create(/*register_in_kernel=*/true));
    t2->Join();
    CHECK(t2->exit_code() == 0x55U);
    t2->MarkDetached();
    t2.Reset();
    CHECK(fx.mem.Read<std::uint32_t>(log_va + 0U) == 2U);

    (void)fx.mem.Deallocate(code_va);
  }

  CHECK(fx.ks.object_table().ActiveHandleCount() == 0U);
}

namespace {

// Clean-room MSB-first 16-bit LE-word bitstream writer for synthetic LZX test streams.
class TestLzxBitWriter {
 public:
  void WriteBits(std::uint32_t value, unsigned int count) {
    for (unsigned int bit = count; bit > 0U; --bit) {
      const unsigned int shift = bit - 1U;
      cur_word_ = static_cast<std::uint32_t>((cur_word_ << 1U) | ((value >> shift) & 1U));
      ++bits_in_word_;
      if (bits_in_word_ == 16U) {
        FlushWord();
      }
    }
  }

  void AlignTo16Bits() {
    if (bits_in_word_ > 0U) {
      cur_word_ = (cur_word_ << (16U - bits_in_word_)) & 0xFFFFU;
      FlushWord();
    }
  }

  void PushRawBytes(std::span<const std::uint8_t> bytes) {
    bytes_.insert(bytes_.end(), bytes.begin(), bytes.end());
  }

  void PushLe32(std::uint32_t v) {
    bytes_.push_back(static_cast<std::uint8_t>(v & 0xFFU));
    bytes_.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
    bytes_.push_back(static_cast<std::uint8_t>((v >> 16U) & 0xFFU));
    bytes_.push_back(static_cast<std::uint8_t>((v >> 24U) & 0xFFU));
  }

  [[nodiscard]] std::vector<std::uint8_t> Take() {
    AlignTo16Bits();
    return std::move(bytes_);
  }

 private:
  void FlushWord() {
    bytes_.push_back(static_cast<std::uint8_t>(cur_word_ & 0xFFU));
    bytes_.push_back(static_cast<std::uint8_t>((cur_word_ >> 8U) & 0xFFU));
    cur_word_ = 0U;
    bits_in_word_ = 0U;
  }

  std::vector<std::uint8_t> bytes_;
  std::uint32_t cur_word_ = 0U;
  unsigned int bits_in_word_ = 0U;
};

// Encodes raw bytes as a valid Microsoft LZX Uncompressed Block (block type 3).
// When `emit_intel_header` is true, prefixes the 1-bit `intel_filesize = 0` stream header.
std::vector<std::uint8_t> EncodeLzxUncompressedChunk(std::span<const std::uint8_t> payload,
                                                     bool emit_intel_header) {
  TestLzxBitWriter bw;
  if (emit_intel_header) {
    bw.WriteBits(0U, 1);  // intel_filesize = 0
  }
  bw.WriteBits(3U, 3);  // LZX_BLOCKTYPE_UNCOMPRESSED
  bw.WriteBits(static_cast<std::uint32_t>(payload.size()), 24);
  bw.AlignTo16Bits();
  bw.PushLe32(1U);  // R0
  bw.PushLe32(1U);  // R1
  bw.PushLe32(1U);  // R2
  bw.PushRawBytes(payload);
  if ((payload.size() & 1U) != 0U) {
    const std::uint8_t zero = 0U;
    bw.PushRawBytes(std::span<const std::uint8_t>(&zero, 1U));
  }
  return bw.Take();
}

// Writes an LZX Huffman code-length table of `count` entries using a 4-symbol balanced pretree:
//   pretree sym 0 (delta 0 / keep)    -> 2-bit code 0b00
//   pretree sym 1 (delta 1 / len 16)  -> 2-bit code 0b01 (unused)
//   pretree sym 16 (delta 16 / len 1) -> 2-bit code 0b10  (0 - 16 + 17 = 1!)
//   pretree sym 18 (zero run >= 20)   -> 2-bit code 0b11
// Every entry in `lens` must be either 0 or 1, with `prev_lens` all 0.
void WriteSimpleLzxLengths(TestLzxBitWriter& bw, std::span<const std::uint8_t> lens) {
  // Emit 20 x 4-bit pretree lengths (syms 0, 1, 16, 18 have length 2 -> complete canonical tree).
  for (std::uint32_t sym = 0U; sym < 20U; ++sym) {
    const std::uint32_t plen = (sym == 0U || sym == 1U || sym == 16U || sym == 18U) ? 2U : 0U;
    bw.WriteBits(plen, 4);
  }
  std::size_t i = 0U;
  while (i < lens.size()) {
    if (lens[i] == 1U) {
      // Delta 16 wraps (0 - 16) + 17 = 1.
      bw.WriteBits(0b10U, 2);
      ++i;
      continue;
    }
    std::size_t run = 0U;
    while (i + run < lens.size() && lens[i + run] == 0U && run < 51U) {
      ++run;
    }
    if (run >= 20U) {
      bw.WriteBits(0b11U, 2);
      bw.WriteBits(static_cast<std::uint32_t>(run - 20U), 5);
      i += run;
    } else {
      bw.WriteBits(0b00U, 2);
      ++i;
    }
  }
}

// Encodes a genuine Huffman-coded LZX Verbatim Block (block type 1) with two 1-bit symbols:
//   code 0 -> literal `literal_byte`
//   code 1 -> LZ match of length 8 (`len_hdr=6`, no secondary length tree) at `slot=20`
//             (`position_base[20] - 2 = 1022`, `extra_bits[20] = 9`) -> offset `1024` (extra=2).
// Produces `1` literal followed by `match_repeats * 8` bytes copied from `offset = 1024` back in
// the sliding window (requiring cross-chunk dictionary history when emitted as chunk #2!).
std::vector<std::uint8_t> EncodeLzxVerbatimBackrefChunk(std::uint8_t literal_byte,
                                                        std::uint32_t match_repeats,
                                                        std::uint32_t num_offsets,
                                                        bool emit_intel_header) {
  TestLzxBitWriter bw;
  if (emit_intel_header) {
    bw.WriteBits(0U, 1);
  }
  const std::uint32_t block_len = 1U + (match_repeats * 8U);
  bw.WriteBits(1U, 3);  // LZX_BLOCKTYPE_VERBATIM
  bw.WriteBits(block_len, 24);

  // MAINTREE[0..255]: only `literal_byte` has code length 1 (code 0).
  std::vector<std::uint8_t> main_lo(256U, 0U);
  main_lo[literal_byte] = 1U;
  WriteSimpleLzxLengths(bw, main_lo);

  // MAINTREE[256..256 + num_offsets - 1]: only `(slot=20 << 3) | (len_hdr=6)` has code length 1
  // (code 1).
  std::vector<std::uint8_t> main_hi(num_offsets, 0U);
  main_hi[(20U << 3U) | 6U] = 1U;
  WriteSimpleLzxLengths(bw, main_hi);

  // LENGTH[0..248]: empty tree (all 0s; valid since len_hdr=6 < 7).
  std::vector<std::uint8_t> empty_len(249U, 0U);
  WriteSimpleLzxLengths(bw, empty_len);

  // Emit 1 literal (code 0), then `match_repeats` matches (code 1 + 9 extra bits = 2 -> offset
  // 1022 + 2 = 1024).
  bw.WriteBits(0U, 1);
  for (std::uint32_t r = 0U; r < match_repeats; ++r) {
    bw.WriteBits(1U, 1);
    bw.WriteBits(2U, 9);
  }
  bw.AlignTo16Bits();
  return bw.Take();
}

std::uint64_t DispatchXboxkrnlOrdinal(XboxkrnlFixture& fx, std::uint16_t ordinal,
                                      std::initializer_list<std::uint64_t> args) {
  const ExportEntry* exp = fx.ks.export_resolver().FindExport("xboxkrnl.exe", ordinal);
  REQUIRE(exp != nullptr);
  REQUIRE(exp->implemented);
  REQUIRE(exp->hle_id != 0U);
  auto ctx = fx.MakeCtx(args);
  fx.ks.hle_dispatcher().DispatchExternCall(
      &ctx, HleThunkDispatcher::hle_extern_id_base | static_cast<std::uint64_t>(exp->hle_id));
  return ctx.r[3];
}

}  // namespace

TEST_CASE("Sprint 14 Wave 2: xboxkrnl LDI LZX decompression suite & PsCamDeviceRequest",
          "[kernel][xboxkrnl][ldi][sprint14]") {
  XboxkrnlFixture fx;

  // 1. Verify authentic Xbox 360 retail NT ordinals and names are registered & implemented.
  const std::pair<std::uint16_t, std::string_view> expected_ordinals[] = {
      {0x00B5U, "LDIResetDecompression"}, {0x00B6U, "LDICreateDecompression"},
      {0x00B7U, "LDIDecompress"},         {0x00B8U, "LDIDestroyDecompression"},
      {0x030DU, "PsCamDeviceRequest"},
  };
  for (const auto& [ord, name] : expected_ordinals) {
    const ExportEntry* e = fx.ks.export_resolver().FindExport("xboxkrnl.exe", ord);
    REQUIRE(e != nullptr);
    CHECK(e->name == name);
    CHECK(e->implemented);
  }

  // 2. PsCamDeviceRequest (@781 / 0x030D) returns sign-extended STATUS_DEVICE_NOT_CONNECTED.
  {
    const std::uint64_t status = DispatchXboxkrnlOrdinal(fx, 0x030DU, {fx.scratch});
    CHECK(status == 0xFFFFFFFFC000009DULL);
  }

  const std::uint32_t work_va =
      fx.mem.AllocateVirtual(0x60000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(work_va != 0U);
  const std::uint32_t block_max_va = fx.scratch + 0x00U;
  const std::uint32_t cfg_va = fx.scratch + 0x08U;
  const std::uint32_t src_min_va = fx.scratch + 0x10U;
  const std::uint32_t hmd_va = fx.scratch + 0x18U;
  const std::uint32_t dst_len_va = fx.scratch + 0x20U;
  const std::uint32_t src_va = work_va;
  const std::uint32_t dst_va = work_va + 0x30000U;

  // 3. Single-chunk LDI create -> decompress (odd length) -> reset -> decompress -> destroy.
  {
    fx.mem.Write<std::uint32_t>(block_max_va, 0x8000U);
    fx.mem.Write<std::uint32_t>(cfg_va + 0U, 0x20000U);  // 128 KiB window (17 bits)
    fx.mem.Write<std::uint32_t>(cfg_va + 4U, 0U);        // fCPUtype = 0
    fx.mem.Write<std::uint32_t>(src_min_va, 0U);
    fx.mem.Write<std::uint32_t>(hmd_va, 0U);

    CHECK(DispatchXboxkrnlOrdinal(fx, 0x00B6U,
                                  {block_max_va, cfg_va, 0U, 0U, 0U, src_min_va, hmd_va}) == 0ULL);
    const auto hmd = fx.mem.Read<std::uint32_t>(hmd_va);
    CHECK(hmd != 0U);
    CHECK(fx.mem.Read<std::uint32_t>(src_min_va) >= 0x8000U);

    std::vector<std::uint8_t> payload_a(1235U);
    for (std::size_t i = 0U; i < payload_a.size(); ++i) {
      payload_a[i] = static_cast<std::uint8_t>((i * 37U + 11U) & 0xFFU);
    }
    const std::vector<std::uint8_t> comp_a =
        EncodeLzxUncompressedChunk(payload_a, /*emit_intel_header=*/true);

    fx.mem.CopyToGuest(src_va, comp_a.data(), comp_a.size());
    fx.mem.ZeroGuest(dst_va, payload_a.size());
    fx.mem.Write<std::uint32_t>(dst_len_va, static_cast<std::uint32_t>(payload_a.size()));

    CHECK(DispatchXboxkrnlOrdinal(fx, 0x00B7U, {hmd, src_va, comp_a.size(), dst_va, dst_len_va}) ==
          0ULL);
    CHECK(fx.mem.Read<std::uint32_t>(dst_len_va) == payload_a.size());
    std::vector<std::uint8_t> out_a(payload_a.size(), 0U);
    fx.mem.CopyFromGuest(out_a.data(), dst_va, out_a.size());
    CHECK(out_a == payload_a);

    // Corrupt input must return non-zero LDI error cleanly without crashing.
    const std::array<std::uint8_t, 8> bad_bytes = {0xFFU, 0xFFU, 0xFFU, 0xFFU,
                                                   0xFFU, 0xFFU, 0xFFU, 0xFFU};
    fx.mem.CopyToGuest(src_va, bad_bytes.data(), bad_bytes.size());
    fx.mem.Write<std::uint32_t>(dst_len_va, 64U);
    CHECK(DispatchXboxkrnlOrdinal(fx, 0x00B7U,
                                  {hmd, src_va, bad_bytes.size(), dst_va, dst_len_va}) != 0ULL);

    // LDIResetDecompression restores the handle so a brand-new stream succeeds byte-for-byte.
    CHECK(DispatchXboxkrnlOrdinal(fx, 0x00B5U, {hmd}) == 0ULL);

    std::vector<std::uint8_t> payload_b(2048U);
    for (std::size_t i = 0U; i < payload_b.size(); ++i) {
      payload_b[i] = static_cast<std::uint8_t>((0xA5U ^ (i * 13U)) & 0xFFU);
    }
    const std::vector<std::uint8_t> comp_b =
        EncodeLzxUncompressedChunk(payload_b, /*emit_intel_header=*/true);
    fx.mem.CopyToGuest(src_va, comp_b.data(), comp_b.size());
    fx.mem.ZeroGuest(dst_va, payload_b.size());
    fx.mem.Write<std::uint32_t>(dst_len_va, static_cast<std::uint32_t>(payload_b.size()));
    CHECK(DispatchXboxkrnlOrdinal(fx, 0x00B7U, {hmd, src_va, comp_b.size(), dst_va, dst_len_va}) ==
          0ULL);
    CHECK(fx.mem.Read<std::uint32_t>(dst_len_va) == payload_b.size());
    std::vector<std::uint8_t> out_b(payload_b.size(), 0U);
    fx.mem.CopyFromGuest(out_b.data(), dst_va, out_b.size());
    CHECK(out_b == payload_b);

    // Zero-length decompress is a safe no-op returning 0.
    fx.mem.Write<std::uint32_t>(dst_len_va, 0U);
    CHECK(DispatchXboxkrnlOrdinal(fx, 0x00B7U, {hmd, src_va, 0U, dst_va, dst_len_va}) == 0ULL);
    CHECK(fx.mem.Read<std::uint32_t>(dst_len_va) == 0U);

    // Destroy handle, then verify invalid-handle rejection across all 3 operations.
    CHECK(DispatchXboxkrnlOrdinal(fx, 0x00B8U, {hmd}) == 0ULL);
    CHECK(DispatchXboxkrnlOrdinal(fx, 0x00B8U, {hmd}) != 0ULL);
    CHECK(DispatchXboxkrnlOrdinal(fx, 0x00B5U, {hmd}) != 0ULL);
    fx.mem.Write<std::uint32_t>(dst_len_va, 16U);
    CHECK(DispatchXboxkrnlOrdinal(fx, 0x00B7U, {hmd, src_va, 16U, dst_va, dst_len_va}) != 0ULL);
  }

  // 4. Multi-call stateful LZX stream spanning 2 x 32 KiB frames + 1 Huffman Verbatim final short
  //    chunk that back-references bytes written in Frame #1 (proves sliding window persistence and
  //    exact short-tail frame handling matching Forza Motorsport 4's 512 KiB window streams!).
  {
    fx.mem.Write<std::uint32_t>(block_max_va, 0x8000U);
    fx.mem.Write<std::uint32_t>(cfg_va + 0U,
                                0x80000U);  // 512 KiB window (19 bits; num_offsets=38*8)
    fx.mem.Write<std::uint32_t>(cfg_va + 4U, 0U);
    fx.mem.Write<std::uint32_t>(hmd_va, 0U);

    REQUIRE(DispatchXboxkrnlOrdinal(
                fx, 0x00B6U, {block_max_va, cfg_va, 0U, 0U, 0U, src_min_va, hmd_va}) == 0ULL);
    const auto hmd = fx.mem.Read<std::uint32_t>(hmd_va);
    REQUIRE(hmd != 0U);

    // Frame 0 (32 KiB) & Frame 1 (32 KiB): distinct deterministic payloads.
    std::vector<std::uint8_t> frame0(0x8000U);
    std::vector<std::uint8_t> frame1(0x8000U);
    for (std::size_t i = 0U; i < 0x8000U; ++i) {
      frame0[i] = static_cast<std::uint8_t>((i * 7U + 3U) & 0xFFU);
      frame1[i] = static_cast<std::uint8_t>((i * 19U + 0x41U) & 0xFFU);
    }

    const auto c0 = EncodeLzxUncompressedChunk(frame0, /*emit_intel_header=*/true);
    fx.mem.CopyToGuest(src_va, c0.data(), c0.size());
    fx.mem.Write<std::uint32_t>(dst_len_va, 0x8000U);
    REQUIRE(DispatchXboxkrnlOrdinal(fx, 0x00B7U, {hmd, src_va, c0.size(), dst_va, dst_len_va}) ==
            0ULL);
    CHECK(fx.mem.Read<std::uint32_t>(dst_len_va) == 0x8000U);
    std::vector<std::uint8_t> got0(0x8000U, 0U);
    fx.mem.CopyFromGuest(got0.data(), dst_va, got0.size());
    CHECK(got0 == frame0);

    const auto c1 = EncodeLzxUncompressedChunk(frame1, /*emit_intel_header=*/false);
    fx.mem.CopyToGuest(src_va, c1.data(), c1.size());
    fx.mem.Write<std::uint32_t>(dst_len_va, 0x8000U);
    REQUIRE(DispatchXboxkrnlOrdinal(fx, 0x00B7U, {hmd, src_va, c1.size(), dst_va, dst_len_va}) ==
            0ULL);
    CHECK(fx.mem.Read<std::uint32_t>(dst_len_va) == 0x8000U);
    std::vector<std::uint8_t> got1(0x8000U, 0U);
    fx.mem.CopyFromGuest(got1.data(), dst_va, got1.size());
    CHECK(got1 == frame1);

    // Frame 2 (final short chunk: 1 literal 0x5A + 8 x 8-byte LZ matches = 65 bytes):
    // Each match copies 8 bytes from offset 1024 back inside `frame1`!
    // Window bits = 19 -> position_slots[19 - 15] = 38 -> num_offsets = 38 * 8 = 304.
    const std::uint32_t match_repeats = 8U;
    const std::uint32_t expected_len = 1U + (match_repeats * 8U);
    const auto c2 = EncodeLzxVerbatimBackrefChunk(/*literal_byte=*/0x5AU, match_repeats,
                                                  /*num_offsets=*/38U * 8U,
                                                  /*emit_intel_header=*/false);
    fx.mem.CopyToGuest(src_va, c2.data(), c2.size());
    fx.mem.ZeroGuest(dst_va, expected_len);
    fx.mem.Write<std::uint32_t>(dst_len_va, expected_len);
    REQUIRE(DispatchXboxkrnlOrdinal(fx, 0x00B7U, {hmd, src_va, c2.size(), dst_va, dst_len_va}) ==
            0ULL);
    CHECK(fx.mem.Read<std::uint32_t>(dst_len_va) == expected_len);

    std::vector<std::uint8_t> expected2(expected_len, 0U);
    expected2[0] = 0x5AU;
    for (std::size_t i = 1U; i < expected_len; ++i) {
      expected2[i] = frame1[0x8000U - 1024U + i];
    }
    std::vector<std::uint8_t> got2(expected_len, 0U);
    fx.mem.CopyFromGuest(got2.data(), dst_va, got2.size());
    CHECK(got2 == expected2);

    // Intentionally leave a second handle open through fixture teardown to verify leak-free
    // ShutdownXboxkrnlExports cleanup under ASan.
    CHECK(DispatchXboxkrnlOrdinal(fx, 0x00B8U, {hmd}) == 0ULL);
    fx.mem.Write<std::uint32_t>(block_max_va, 0U);
    CHECK(DispatchXboxkrnlOrdinal(fx, 0x00B6U, {block_max_va, 0U, 0U, 0U, 0U, 0U, hmd_va}) == 0ULL);
    CHECK(fx.mem.Read<std::uint32_t>(block_max_va) == 0x8000U);
    CHECK(fx.mem.Read<std::uint32_t>(hmd_va) != 0U);
  }

  // 5. Invalid parameter checks on LDICreateDecompression & LDIDecompress.
  {
    CHECK(DispatchXboxkrnlOrdinal(fx, 0x00B6U, {0U, 0U, 0U, 0U, 0U, 0U, 0U}) != 0ULL);
    CHECK(DispatchXboxkrnlOrdinal(fx, 0x00B7U, {0U, 0U, 0U, 0U, 0U}) != 0ULL);
  }

  (void)fx.mem.Deallocate(work_va);
  CHECK(fx.ks.object_table().ActiveHandleCount() == 0U);
}

TEST_CASE(
    "Sprint 15: UserMode KeEnterUserMode/KeLeaveUserMode preserves live FPR+VR across "
    "ContextFlags=0x5 (CONTROL|INTEGER) syscalls and ContextFlags=0x0 nested entries",
    "[kernel][xboxkrnl][sprint15]") {
  XboxkrnlFixture fx(/*init_backend=*/true);

  const ExportEntry* exp_leave_um = fx.ks.export_resolver().FindExport("xboxkrnl.exe", 0x007EU);
  REQUIRE(exp_leave_um != nullptr);
  REQUIRE(exp_leave_um->guest_address != 0U);

  const std::uint32_t pt_va =
      fx.mem.AllocatePhysical(0x2000U, 0x2000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t um_code_phys_va =
      fx.mem.AllocatePhysical(0x10000U, 0x10000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t um_data_phys_va =
      fx.mem.AllocatePhysical(0x10000U, 0x10000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(pt_va != 0U);
  REQUIRE(um_code_phys_va != 0U);
  REQUIRE(um_data_phys_va != 0U);

  const std::uint32_t pt_phys = xello::memory::Memory::PhysicalMirrorToPhysical(pt_va);
  const std::uint32_t code_phys = xello::memory::Memory::PhysicalMirrorToPhysical(um_code_phys_va);
  const std::uint32_t data_phys = xello::memory::Memory::PhysicalMirrorToPhysical(um_data_phys_va);
  fx.mem.ZeroGuest(pt_va, 0x2000U);
  fx.mem.ZeroGuest(um_code_phys_va, 0x10000U);
  fx.mem.ZeroGuest(um_data_phys_va, 0x10000U);

  const std::uint32_t page_dir_va = fx.scratch + 0x1000U;
  fx.mem.ZeroGuest(page_dir_va, 0x1000U);
  fx.mem.Write<std::uint16_t>(page_dir_va + 0x800U + (4U * 2U),
                              static_cast<std::uint16_t>(pt_phys >> 13U));
  fx.mem.Write<std::uint32_t>(pt_va + 0U, (code_phys & 0x1FFF0000U) | 0x3U);
  fx.mem.Write<std::uint32_t>(pt_va + 4U, (data_phys & 0x1FFF0000U) | 0x6U);

  // Seed UserMode data inputs at 0x20010080: f14=0.153, f31=-7.25, f1=0.875, v14={...}.
  fx.mem.Write<std::uint64_t>(um_data_phys_va + 0x80U, std::bit_cast<std::uint64_t>(0.153));
  fx.mem.Write<std::uint64_t>(um_data_phys_va + 0x88U, std::bit_cast<std::uint64_t>(-7.25));
  fx.mem.Write<std::uint64_t>(um_data_phys_va + 0x90U, std::bit_cast<std::uint64_t>(0.875));
  fx.mem.Write<std::uint32_t>(um_data_phys_va + 0xA0U, 0x11223344U);
  fx.mem.Write<std::uint32_t>(um_data_phys_va + 0xA4U, 0x55667788U);
  fx.mem.Write<std::uint32_t>(um_data_phys_va + 0xA8U, 0x99AABBCCU);
  fx.mem.Write<std::uint32_t>(um_data_phys_va + 0xACU, 0xDDEEFF00U);

  constexpr std::uint32_t ppc_lfd_f14_80_r8 = (50U << 26U) | (14U << 21U) | (8U << 16U) | 0x80U;
  constexpr std::uint32_t ppc_lfd_f31_88_r8 = (50U << 26U) | (31U << 21U) | (8U << 16U) | 0x88U;
  constexpr std::uint32_t ppc_lfd_f1_90_r8 = (50U << 26U) | (1U << 21U) | (8U << 16U) | 0x90U;
  constexpr std::uint32_t ppc_lvx_v14_r9_r8 =
      (31U << 26U) | (14U << 21U) | (9U << 16U) | (8U << 11U) | (103U << 1U);
  constexpr std::uint32_t ppc_stfd_f14_0_r8 = (54U << 26U) | (14U << 21U) | (8U << 16U) | 0x00U;
  constexpr std::uint32_t ppc_stfd_f31_8_r8 = (54U << 26U) | (31U << 21U) | (8U << 16U) | 0x08U;
  constexpr std::uint32_t ppc_stfd_f1_10_r8 = (54U << 26U) | (1U << 21U) | (8U << 16U) | 0x10U;
  constexpr std::uint32_t ppc_stvx_v14_r9_r8 =
      (31U << 26U) | (14U << 21U) | (9U << 16U) | (8U << 11U) | (231U << 1U);

  // Outer UserMode program at 0x20000000: loads f14, f31, f1, v14; executes `sc` (id=0xDB);
  // after resuming via ContextFlags=0x5, stores f14, f31, f1, v14 to 0x20010000..0x2001002F.
  const std::array<std::uint32_t, 17> um_outer = {
      PpcAddis(8U, 0U, 0x2001),
      ppc_lfd_f14_80_r8,
      ppc_lfd_f31_88_r8,
      ppc_lfd_f1_90_r8,
      PpcAddi(9U, 0U, 0xA0),
      ppc_lvx_v14_r9_r8,
      PpcAddis(0U, 0U, 0x00DB),
      ppc_sc,
      PpcAddis(8U, 0U, 0x2001),
      ppc_stfd_f14_0_r8,
      ppc_stfd_f31_8_r8,
      ppc_stfd_f1_10_r8,
      PpcAddi(9U, 0U, 0x20),
      ppc_stvx_v14_r9_r8,
      0x3C00FFFFU,
      ppc_sc,
      ppc_blr,
  };
  WriteGuestWords(fx.mem, um_code_phys_va + 0x000U, um_outer);

  // ABI-compliant nested UserMode helper at 0x20000100: touches only r3, returns via exit trap.
  const std::array<std::uint32_t, 4> um_nested_clean = {
      PpcAddi(3U, 0U, 99),
      0x3C00FFFFU,
      ppc_sc,
      ppc_blr,
  };
  WriteGuestWords(fx.mem, um_code_phys_va + 0x100U, um_nested_clean);

  const std::uint32_t trap_copy_va = fx.scratch + 0x2000U;
  const std::uint32_t trap_ptr_slot = fx.scratch + 0x2200U;
  const std::uint32_t trap_va =
      fx.mem.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kExecuteReadWrite);
  REQUIRE(trap_va != 0U);
  constexpr std::uint32_t ppc_mflr_r0 = 0x7C0802A6U;
  constexpr std::uint32_t ppc_mtctr_r12 = 0x7D8903A6U;
  constexpr std::uint32_t ppc_bctrl = 0x4E800421U;
  constexpr std::uint32_t ppc_stwu_r1_m64 = 0x9421FFC0U;
  constexpr std::uint32_t ppc_cmpw_r5_r6 = 0x7C053000U;
  const auto ppc_bne = [](std::int16_t disp) noexcept {
    return (16U << 26U) | (4U << 21U) | (2U << 16U) | (static_cast<std::uint16_t>(disp) & 0xFFFCU);
  };
  const std::uint32_t fn_leave = exp_leave_um->guest_address;
  const std::array<std::uint32_t, 18> trap_handler = {
      ppc_mflr_r0,
      PpcStw(0U, 1U, 8),
      ppc_stwu_r1_m64,
      PpcAddis(7U, 0U, static_cast<std::int16_t>(trap_ptr_slot >> 16U)),
      PpcOri(7U, 7U, static_cast<std::uint16_t>(trap_ptr_slot & 0xFFFFU)),
      PpcStw(4U, 7U, 0),
      PpcLwz(5U, 4U, 0x54),
      PpcAddis(6U, 0U, 0x00DB),
      ppc_cmpw_r5_r6,
      PpcAddi(3U, 0U, 1),
      ppc_bne(8),
      0x48000008U,
      PpcAddi(3U, 0U, 0),
      PpcAddis(12U, 0U, static_cast<std::int16_t>(fn_leave >> 16U)),
      PpcOri(12U, 12U, static_cast<std::uint16_t>(fn_leave & 0xFFFFU)),
      ppc_mtctr_r12,
      ppc_bctrl,
      ppc_blr,
  };
  WriteGuestWords(fx.mem, trap_va, trap_handler);

  constexpr std::uint32_t k_ctx_ctrl_int_flags = 0x00000005U;
  const std::uint32_t ctx_va = fx.scratch + 0x3000U;
  const std::uint32_t nested_ctx_va = fx.scratch + 0x4000U;
  fx.mem.ZeroGuest(ctx_va, 0xA40U);
  fx.mem.Write<std::uint32_t>(ctx_va + 0x000U, 0U);                         // initial flags == 0
  fx.mem.Write<std::uint32_t>(ctx_va + 0x008U, 0x20000000U);                // Iar
  fx.mem.Write<std::uint64_t>(ctx_va + 0x018U + (1U * 8U), 0x2001F000ULL);  // SP

  fx.mem.ZeroGuest(nested_ctx_va, 0xA40U);
  fx.mem.Write<std::uint32_t>(nested_ctx_va + 0x000U, 0U);                         // flags == 0
  fx.mem.Write<std::uint32_t>(nested_ctx_va + 0x008U, 0x20000100U);                // Iar
  fx.mem.Write<std::uint64_t>(nested_ctx_va + 0x018U + (1U * 8U), 0x2001E000ULL);  // SP

  double kernel_seen_f1 = 0.0;
  double kernel_seen_f14 = 0.0;
  double kernel_seen_f31 = 0.0;
  std::uint32_t st1 = 0xFFFFFFFFU;
  std::uint32_t st_nested = 0xFFFFFFFFU;
  std::uint32_t st2 = 0xFFFFFFFFU;

  auto thr = MakeObject<XHostThread>(&fx.ks, "s15-um-flags5-fpu", [&](XHostThread& /*self*/) {
    auto ctx = fx.MakeCtx({0U, page_dir_va});
    KeCreateUserMode(fx.ks, ctx);
    ctx = fx.MakeCtx({});
    KeFlushUserModeCurrentTb(fx.ks, ctx);

    // 1. Initial entry into outer UserMode (flags == 0); pre-entry kernel f14 is 0.0.
    ctx = fx.MakeCtx({ctx_va, trap_va, 0U, 0U});
    KeEnterUserMode(fx.ks, ctx);
    st1 = static_cast<std::uint32_t>(ctx.r[3]);
    kernel_seen_f1 = ctx.f[1];
    kernel_seen_f14 = ctx.f[14];
    kernel_seen_f31 = ctx.f[31];

    const auto tf_va = fx.mem.Read<std::uint32_t>(trap_ptr_slot);
    std::array<std::uint8_t, 0x1C0U> tf_bytes{};
    fx.mem.CopyFromGuest(tf_bytes.data(), tf_va, tf_bytes.size());
    fx.mem.CopyToGuest(trap_copy_va, tf_bytes.data(), tf_bytes.size());

    // 2. Execute nested UserMode call with ContextFlags == 0 (all-zero FPR/VR slots in CONTEXT):
    //    must NOT zero out the live outer callee-saved f14/f31/v14!
    ctx.r[3] = nested_ctx_va;
    ctx.r[4] = trap_va;
    ctx.r[5] = 0ULL;
    ctx.r[6] = 0ULL;
    KeEnterUserMode(fx.ks, ctx);
    st_nested = static_cast<std::uint32_t>(ctx.r[3]);

    // 3. Emulate KernelMode syscall handler returning a float in f1 (3.5), then calling
    //    KeContextFromKframes + KeEnterUserMode with ContextFlags == 0x5 (CONTROL | INTEGER) and
    //    zeroed CONTEXT FPR/VR slots (exact RuntimeHost.xex 0x822f3030 sequence).
    ctx.f[1] = 3.5;
    fx.mem.ZeroGuest(ctx_va, 0xA40U);
    fx.mem.Write<std::uint32_t>(ctx_va + 0x000U, k_ctx_ctrl_int_flags);
    ctx.r[3] = trap_copy_va;
    ctx.r[4] = ctx_va;
    KeContextFromKframes(fx.ks, ctx);

    ctx.r[3] = ctx_va;
    ctx.r[4] = trap_va;
    ctx.r[5] = 0ULL;
    ctx.r[6] = 0ULL;
    KeEnterUserMode(fx.ks, ctx);
    st2 = static_cast<std::uint32_t>(ctx.r[3]);

    ctx = fx.MakeCtx({0U});
    KeDeleteUserMode(fx.ks, ctx);
    return 0U;
  });
  REQUIRE(thr->Create(/*register_in_kernel=*/true));
  thr->Join();
  thr->MarkDetached();

  CHECK(st1 == 1U);
  CHECK(st_nested == 0U);
  CHECK(st2 == 0U);
  CHECK(kernel_seen_f1 == 0.875);
  CHECK(kernel_seen_f14 == 0.153);
  CHECK(kernel_seen_f31 == -7.25);

  CHECK(std::bit_cast<double>(fx.mem.Read<std::uint64_t>(um_data_phys_va + 0x00U)) == 0.153);
  CHECK(std::bit_cast<double>(fx.mem.Read<std::uint64_t>(um_data_phys_va + 0x08U)) == -7.25);
  CHECK(std::bit_cast<double>(fx.mem.Read<std::uint64_t>(um_data_phys_va + 0x10U)) == 3.5);
  CHECK(fx.mem.Read<std::uint32_t>(um_data_phys_va + 0x20U) == 0x11223344U);
  CHECK(fx.mem.Read<std::uint32_t>(um_data_phys_va + 0x24U) == 0x55667788U);
  CHECK(fx.mem.Read<std::uint32_t>(um_data_phys_va + 0x28U) == 0x99AABBCCU);
  CHECK(fx.mem.Read<std::uint32_t>(um_data_phys_va + 0x2CU) == 0xDDEEFF00U);

  REQUIRE(fx.mem.Deallocate(trap_va));
  REQUIRE(fx.mem.Deallocate(pt_va));
  REQUIRE(fx.mem.Deallocate(um_code_phys_va));
  REQUIRE(fx.mem.Deallocate(um_data_phys_va));
  CHECK(fx.ks.object_table().ActiveHandleCount() == 0U);
}

TEST_CASE("Sprint 15: XamWriteGamerTile (0x02F0) sync, overlapped, and invalid overlapped",
          "[kernel][xam][sprint15]") {
  XboxkrnlFixture fx(/*init_backend=*/false);
  REQUIRE(xello::kernel::xam::RegisterXamExports(fx.ks) > 0U);

  const ExportEntry* exp = fx.ks.export_resolver().FindExport("xam.xex", 0x02F0U);
  REQUIRE(exp != nullptr);
  REQUIRE(exp->implemented);
  REQUIRE(exp->hle_id != 0U);
  REQUIRE(std::string_view(exp->name) == "XamWriteGamerTile");

  const std::uint32_t ov_va = fx.scratch + 0x200U;
  fx.mem.ZeroGuest(ov_va, 0x20U);

  auto dispatch_xam = [&](std::initializer_list<std::uint64_t> args) {
    auto ctx = fx.MakeCtx(args);
    fx.ks.hle_dispatcher().DispatchExternCall(
        &ctx, HleThunkDispatcher::hle_extern_id_base | static_cast<std::uint64_t>(exp->hle_id));
    return static_cast<std::uint32_t>(ctx.r[3]);
  };

  // Synchronous call (overlapped == 0) returns ERROR_SUCCESS.
  CHECK(dispatch_xam({0U, 0U, 0x00020001U, 0x00010001U, 1U, 0U}) == 0U);

  // Overlapped call returns ERROR_IO_PENDING (0x3E5) and completes with ERROR_SUCCESS.
  CHECK(dispatch_xam({0U, 0U, 0x00020001U, 0x00010001U, 1U, ov_va}) == 0x000003E5U);
  CHECK(fx.mem.Read<std::uint32_t>(ov_va + 0x00U) == 0U);
  CHECK(fx.mem.Read<std::uint32_t>(ov_va + 0x04U) == 0U);
  CHECK(fx.mem.Read<std::uint32_t>(ov_va + 0x18U) == 0U);

  // Unmapped overlapped pointer returns ERROR_INVALID_PARAMETER (0x57).
  CHECK(dispatch_xam({0U, 0U, 0x00020001U, 0x00010001U, 1U, 0x12340000U}) == 0x00000057U);
  CHECK(fx.ks.object_table().ActiveHandleCount() == 0U);
}
