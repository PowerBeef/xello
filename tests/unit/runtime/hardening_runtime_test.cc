// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Foundation Hardening Track 2 regression tests (runtime):
//   CRIT-16: Strict reverse-dependency Emulator::Shutdown() order & idempotency
//   CRIT-17: Emulator lifecycle_mutex_ synchronization for concurrent telemetry/config accessors
//   HIGH-10: Worker-thread guest fault prompt abort & loop-until-empty thread drain
//   HIGH-11: PlaytestHarness RAII SwapTelemetryTracker, frame callback guard, and launch thread

#include "xello/apu/audio_system.h"
#include "xello/base/bit_ops.h"
#include "xello/base/endian.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/hid/input_system.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xex_headers.h"
#include "xello/kernel/xthread.h"
#include "xello/memory/memory.h"
#include "xello/runtime/emulator.h"
#include "xello/runtime/playtest_harness.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using xello::base::AlignUp;
using xello::base::StoreBigEndian;
using xello::base::StoreLittleEndian;
using namespace xello::kernel;
using namespace xello::runtime;

constexpr std::uint32_t k_img_base = 0x82000000U;
constexpr std::uint32_t k_img_size = 0x6000U;
constexpr std::uint32_t k_main_rva = 0x1000U;
constexpr std::uint32_t k_worker_rva = 0x1800U;
constexpr std::uint32_t k_main_va = k_img_base + k_main_rva;
constexpr std::uint32_t k_worker_va = k_img_base + k_worker_rva;
constexpr std::uint32_t k_data_va = k_img_base + 0x4000U;

[[nodiscard]] constexpr std::uint32_t PpcAddi(std::uint32_t rd, std::uint32_t ra,
                                              std::int16_t simm) noexcept {
  return (14U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(simm));
}

[[nodiscard]] constexpr std::uint32_t PpcAddis(std::uint32_t rd, std::uint32_t ra,
                                               std::int16_t simm) noexcept {
  return (15U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(simm));
}

[[nodiscard]] constexpr std::uint32_t PpcOri(std::uint32_t ra, std::uint32_t rs,
                                             std::uint16_t uimm) noexcept {
  return (24U << 26U) | ((rs & 31U) << 21U) | ((ra & 31U) << 16U) | uimm;
}

[[nodiscard]] constexpr std::uint32_t PpcLwz(std::uint32_t rd, std::uint32_t ra,
                                             std::int16_t disp) noexcept {
  return (32U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(disp));
}

[[nodiscard]] constexpr std::uint32_t PpcStd(std::uint32_t rs, std::uint32_t ra,
                                             std::int16_t disp) noexcept {
  return (62U << 26U) | ((rs & 31U) << 21U) | ((ra & 31U) << 16U) |
         (static_cast<std::uint32_t>(static_cast<std::uint16_t>(disp)) & 0xFFFCU);
}

[[nodiscard]] constexpr std::uint32_t PpcStdu(std::uint32_t rs, std::uint32_t ra,
                                              std::int16_t disp) noexcept {
  return PpcStd(rs, ra, disp) | 1U;
}

[[nodiscard]] constexpr std::uint32_t PpcMflr(std::uint32_t rd) noexcept {
  return (31U << 26U) | ((rd & 31U) << 21U) | (8U << 16U) | (339U << 1U);
}

[[nodiscard]] constexpr std::uint32_t PpcBl(std::uint32_t pc, std::uint32_t target) noexcept {
  const std::uint32_t delta = target - pc;
  return (18U << 26U) | (delta & 0x03FFFFFCU) | 1U;
}

[[nodiscard]] constexpr std::uint32_t PpcB(std::uint32_t pc, std::uint32_t target) noexcept {
  const std::uint32_t delta = target - pc;
  return (18U << 26U) | (delta & 0x03FFFFFCU);
}

constexpr std::uint32_t k_ppc_blr = 0x4E800020U;

struct PpcCodeWriter {
  std::uint32_t base_va = 0U;
  std::vector<std::uint32_t> words;

  [[nodiscard]] std::uint32_t CurrentPc() const noexcept {
    return base_va + static_cast<std::uint32_t>(words.size() * 4U);
  }

  void Emit(std::uint32_t word) { words.push_back(word); }

  void LoadU32(std::uint32_t rd, std::uint32_t val) {
    const auto hi = static_cast<std::int16_t>((val >> 16U) & 0xFFFFU);
    const auto lo = static_cast<std::uint16_t>(val & 0xFFFFU);
    Emit(PpcAddis(rd, 0U, hi));
    if (lo != 0U) {
      Emit(PpcOri(rd, rd, lo));
    }
  }

  void Call(std::uint32_t target_va) { Emit(PpcBl(CurrentPc(), target_va)); }
};

struct SyntheticImport {
  std::string library;
  std::uint16_t ordinal = 0U;
  std::uint32_t thunk_va = 0U;
};

struct PdataSpec {
  std::uint32_t begin_rva = 0U;
  std::uint32_t insn_count = 0U;
};

std::vector<std::byte> BuildSyntheticXex2(const std::vector<std::uint32_t>& main_words,
                                          const std::vector<std::uint32_t>& worker_words,
                                          std::vector<SyntheticImport>& imports) {
  std::vector<std::byte> pe(k_img_size, std::byte{0});
  auto* pe_u8 = reinterpret_cast<std::uint8_t*>(pe.data());

  for (std::size_t i = 0U; i < main_words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(pe_u8 + k_main_rva + (i * 4U), main_words[i]);
  }
  for (std::size_t i = 0U; i < worker_words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(pe_u8 + k_worker_rva + (i * 4U), worker_words[i]);
  }

  std::vector<PdataSpec> pdatas;
  if (!main_words.empty()) {
    pdatas.push_back(
        {.begin_rva = k_main_rva, .insn_count = static_cast<std::uint32_t>(main_words.size())});
  }
  if (!worker_words.empty()) {
    pdatas.push_back(
        {.begin_rva = k_worker_rva, .insn_count = static_cast<std::uint32_t>(worker_words.size())});
  }

  // DOS + PE32 headers
  StoreLittleEndian<std::uint16_t>(pe_u8 + 0x00U, 0x5A4DU);
  constexpr std::uint32_t k_pe_off = 0x80U;
  StoreLittleEndian<std::uint32_t>(pe_u8 + 0x3CU, k_pe_off);
  StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_off, 0x00004550U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 4U, 0x01F2U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 6U, 4U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 20U, 0xE0U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 22U, 0x0102U);

  const std::size_t opt_off = k_pe_off + 24U;
  StoreLittleEndian<std::uint16_t>(pe_u8 + opt_off + 0U, 0x010BU);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 16U, k_main_rva);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 28U, k_img_base);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 56U, k_img_size);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 92U, 16U);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 0U, 0x5000U);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 4U,
                                   static_cast<std::uint32_t>(pdatas.size() * 8U));

  const auto write_sec = [&](std::size_t idx, std::string_view name, std::uint32_t va,
                             std::uint32_t sz, std::uint32_t chars) {
    std::uint8_t* s = pe_u8 + opt_off + 0xE0U + (idx * 40U);
    const std::size_t copy_len = std::min<std::size_t>(name.size(), 8U);
    std::copy_n(reinterpret_cast<const std::uint8_t*>(name.data()), copy_len, s);
    StoreLittleEndian<std::uint32_t>(s + 8U, sz);
    StoreLittleEndian<std::uint32_t>(s + 12U, va);
    StoreLittleEndian<std::uint32_t>(s + 16U, sz);
    StoreLittleEndian<std::uint32_t>(s + 20U, va);
    StoreLittleEndian<std::uint32_t>(s + 36U, chars);
  };
  write_sec(0U, ".text", 0x1000U, 0x2000U, 0x60000020U);
  write_sec(1U, ".rdata", 0x3000U, 0x1000U, 0x40000040U);
  write_sec(2U, ".data", 0x4000U, 0x1000U, 0xC0000040U);
  write_sec(3U, ".pdata", 0x5000U, 0x1000U, 0x40000040U);

  for (std::size_t i = 0U; i < pdatas.size(); ++i) {
    std::uint8_t* p = pe_u8 + 0x5000U + (i * 8U);
    StoreBigEndian<std::uint32_t>(p + 0U, k_img_base + pdatas[i].begin_rva);
    const std::uint32_t packed = 1U | ((pdatas[i].insn_count & 0x3FFFFFU) << 8U) | (1U << 30U);
    StoreBigEndian<std::uint32_t>(p + 4U, packed);
  }

  std::vector<std::string> unique_libs;
  const auto get_lib_idx = [&](const std::string& lib) -> std::uint16_t {
    for (std::size_t i = 0U; i < unique_libs.size(); ++i) {
      if (unique_libs[i] == lib) {
        return static_cast<std::uint16_t>(i);
      }
    }
    unique_libs.push_back(lib);
    return static_cast<std::uint16_t>(unique_libs.size() - 1U);
  };

  std::vector<std::vector<std::uint32_t>> records_by_lib;
  std::uint32_t next_iat_rva = 0x3000U;
  std::uint32_t next_thunk_rva = 0x2000U;
  for (SyntheticImport& imp : imports) {
    const std::uint16_t lib_idx = get_lib_idx(imp.library);
    if (records_by_lib.size() <= lib_idx) {
      records_by_lib.resize(static_cast<std::size_t>(lib_idx) + 1U);
    }
    const std::uint32_t iat_va = k_img_base + next_iat_rva;
    const std::uint32_t thunk_va = k_img_base + next_thunk_rva;
    imp.thunk_va = thunk_va;
    StoreBigEndian<std::uint32_t>(
        pe_u8 + next_iat_rva,
        (0x00U << 24U) | (static_cast<std::uint32_t>(lib_idx) << 16U) | imp.ordinal);
    StoreBigEndian<std::uint32_t>(
        pe_u8 + next_thunk_rva,
        (0x01U << 24U) | (static_cast<std::uint32_t>(lib_idx) << 16U) | imp.ordinal);
    records_by_lib[lib_idx].push_back(iat_va);
    records_by_lib[lib_idx].push_back(thunk_va);
    next_iat_rva += 4U;
    next_thunk_rva += 16U;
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

  constexpr std::uint32_t k_opt_count = 7U;
  (void)append_zeros(sizeof(Xex2RawHeader) + (k_opt_count * sizeof(Xex2RawOptHeader)));
  std::vector<Xex2OptHeader> opts;
  const auto add_opt = [&](Xex2OptHeaderKey key, std::uint32_t val) {
    opts.push_back(Xex2OptHeader{.key = static_cast<std::uint32_t>(key), .value = val});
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

  add_opt(Xex2OptHeaderKey::kEntryPoint, k_main_va);
  add_opt(Xex2OptHeaderKey::kImageBaseAddress, k_img_base);
  add_opt(Xex2OptHeaderKey::kDefaultStackSize, 0x20000U);

  align_hdr(4U);
  const auto exec_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(sizeof(Xex2RawExecutionInfo));
  const std::uint32_t ver_raw = (2U << 28U) | (17559U << 8U);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x00U, 0xBEEF0002U);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x04U, ver_raw);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x08U, ver_raw);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x0CU, 0x584D0099U);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x14U, 0x584D0099U);
  add_opt(Xex2OptHeaderKey::kExecutionInfo, exec_off);

  align_hdr(4U);
  const auto pe_name_off = static_cast<std::uint32_t>(hdr.size());
  constexpr std::string_view pe_name = "xello_hardening.exe";
  const auto pe_name_sz =
      AlignUp<std::uint32_t>(static_cast<std::uint32_t>(4U + pe_name.size() + 1U), 4U);
  (void)append_zeros(pe_name_sz);
  StoreBigEndian<std::uint32_t>(hdr.data() + pe_name_off, pe_name_sz);
  std::memcpy(hdr.data() + pe_name_off + 4U, pe_name.data(), pe_name.size());
  add_opt(Xex2OptHeaderKey::kOriginalPeName, pe_name_off);

  align_hdr(4U);
  const auto imp_off = static_cast<std::uint32_t>(hdr.size());
  std::vector<std::byte> str_tbl;
  for (const std::string& lib : unique_libs) {
    const std::size_t off = str_tbl.size();
    const auto padded = AlignUp<std::size_t>(lib.size() + 1U, 4U);
    str_tbl.resize(off + padded, std::byte{0});
    std::memcpy(str_tbl.data() + off, lib.c_str(), lib.size() + 1U);
  }
  std::vector<std::byte> lib_entries;
  for (std::size_t li = 0U; li < unique_libs.size(); ++li) {
    const auto& recs = records_by_lib[li];
    const auto entry_sz = static_cast<std::uint32_t>(0x28U + (recs.size() * 4U));
    const std::size_t off = lib_entries.size();
    lib_entries.resize(off + entry_sz, std::byte{0});
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x00U, entry_sz);
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x18U, static_cast<std::uint32_t>(li));
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x1CU, ver_raw);
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x20U, ver_raw);
    StoreBigEndian<std::uint16_t>(lib_entries.data() + off + 0x24U, static_cast<std::uint16_t>(li));
    StoreBigEndian<std::uint16_t>(lib_entries.data() + off + 0x26U,
                                  static_cast<std::uint16_t>(recs.size()));
    for (std::size_t r = 0U; r < recs.size(); ++r) {
      StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x28U + (r * 4U), recs[r]);
    }
  }
  const auto imp_total = static_cast<std::uint32_t>(12U + str_tbl.size() + lib_entries.size());
  (void)append_zeros(imp_total);
  StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 0U, imp_total);
  StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 4U,
                                static_cast<std::uint32_t>(str_tbl.size()));
  StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 8U,
                                static_cast<std::uint32_t>(unique_libs.size()));
  if (!str_tbl.empty()) {
    std::memcpy(hdr.data() + imp_off + 12U, str_tbl.data(), str_tbl.size());
  }
  if (!lib_entries.empty()) {
    std::memcpy(hdr.data() + imp_off + 12U + str_tbl.size(), lib_entries.data(),
                lib_entries.size());
  }
  add_opt(Xex2OptHeaderKey::kImportLibraries, imp_off);

  align_hdr(16U);
  const auto sec_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(sizeof(Xex2RawSecurityInfo));
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x000U, sizeof(Xex2RawSecurityInfo));
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x004U, k_img_size);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x10CU,
                                static_cast<std::uint32_t>(Xex2ImageFlags::kPageSize4KB));
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x110U, k_img_base);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x128U,
                                static_cast<std::uint32_t>(unique_libs.size()));
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x178U, 0xFFFFFFFFU);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x17CU, 0x000000FFU);

  align_hdr(0x100U);
  const auto pe_data_offset = static_cast<std::uint32_t>(hdr.size());

  StoreBigEndian<std::uint32_t>(hdr.data() + 0x00U, kXex2Magic);
  StoreBigEndian<std::uint32_t>(
      hdr.data() + 0x04U,
      static_cast<std::uint32_t>(Xex2ModuleFlags::kTitle | Xex2ModuleFlags::kUserMode));
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x08U, pe_data_offset);
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x10U, sec_off);
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x14U, k_opt_count);
  for (std::size_t i = 0U; i < opts.size(); ++i) {
    const std::size_t off = sizeof(Xex2RawHeader) + (i * sizeof(Xex2RawOptHeader));
    StoreBigEndian<std::uint32_t>(hdr.data() + off + 0U, opts[i].key);
    StoreBigEndian<std::uint32_t>(hdr.data() + off + 4U, opts[i].value);
  }

  hdr.insert(hdr.end(), pe.begin(), pe.end());
  return hdr;
}

struct TeardownObservation {
  std::mutex mutex;
  std::vector<std::string> events;
  bool audio_saw_live_kernel = false;
  bool audio_saw_live_memory = false;
  bool audio_saw_no_guest_threads = false;
  bool audio_saw_dpc_stopped = false;
  bool audio_saw_timer_stopped = false;

  bool graphics_saw_live_kernel = false;
  bool graphics_saw_live_memory = false;
  bool graphics_saw_audio_already_gone = false;
  bool graphics_saw_live_a64 = false;

  bool input_saw_live_kernel = false;
  bool input_saw_live_memory = false;
  bool input_saw_audio_and_gpu_gone = false;
  bool input_saw_a64_and_aot_gone = false;
};

class SpyAudioSystem final : public xello::apu::IAudioSystem {
 public:
  SpyAudioSystem(Emulator* emu, std::shared_ptr<TeardownObservation> obs)
      : emu_(emu), obs_(std::move(obs)) {}

  [[nodiscard]] std::string_view BackendName() const noexcept override { return "SpyAudioSystem"; }

  void Shutdown() override {
    if (obs_ != nullptr && emu_ != nullptr) {
      KernelState* ks = emu_->kernel_state();
      xello::memory::Memory* mem = emu_->memory();
      const bool live_ks = (ks != nullptr && ks->IsInitialized());
      const bool live_mem = (mem != nullptr && mem->IsInitialized());
      const bool no_threads = (ks != nullptr && ks->GetAllThreads().empty());
      const bool dpc_stopped = (ks != nullptr && !ks->dpc_dispatcher().IsRunning());
      const bool timer_stopped = (ks != nullptr && !ks->timer_wheel().IsRunning());

      // Simulate an in-flight audio callback touching KernelState during teardown (CRIT-12/16).
      if (ks != nullptr) {
        ks->QueueDpc(0x82001000U, 0U, 0U, 0U, 0U);
      }

      std::scoped_lock lock(obs_->mutex);
      obs_->events.emplace_back("audio.shutdown");
      obs_->audio_saw_live_kernel = live_ks;
      obs_->audio_saw_live_memory = live_mem;
      obs_->audio_saw_no_guest_threads = no_threads;
      obs_->audio_saw_dpc_stopped = dpc_stopped;
      obs_->audio_saw_timer_stopped = timer_stopped;
    }
  }

 private:
  Emulator* emu_ = nullptr;
  std::shared_ptr<TeardownObservation> obs_;
};

class SpyGraphicsSystem final : public xello::gpu::IGraphicsSystem {
 public:
  SpyGraphicsSystem(Emulator* emu, std::shared_ptr<TeardownObservation> obs)
      : emu_(emu), obs_(std::move(obs)) {}

  [[nodiscard]] std::string_view BackendName() const noexcept override {
    return "SpyGraphicsSystem";
  }

  void Shutdown() override {
    if (obs_ != nullptr && emu_ != nullptr) {
      KernelState* ks = emu_->kernel_state();
      xello::memory::Memory* mem = emu_->memory();
      const bool live_ks = (ks != nullptr && ks->IsInitialized());
      const bool live_mem = (mem != nullptr && mem->IsInitialized());
      const bool audio_gone = (emu_->audio_system() == nullptr);
      const bool live_a64 =
          (emu_->a64_backend() != nullptr && emu_->a64_backend()->IsInitialized());

      // Simulate an in-flight VBlank callback touching KernelState during teardown (CRIT-12/16).
      if (ks != nullptr) {
        ks->QueueDpc(0x82001000U, 0U, 0U, 0U, 0U);
      }

      std::scoped_lock lock(obs_->mutex);
      obs_->events.emplace_back("graphics.shutdown");
      obs_->graphics_saw_live_kernel = live_ks;
      obs_->graphics_saw_live_memory = live_mem;
      obs_->graphics_saw_audio_already_gone = audio_gone;
      obs_->graphics_saw_live_a64 = live_a64;
    }
  }

 private:
  Emulator* emu_ = nullptr;
  std::shared_ptr<TeardownObservation> obs_;
};

class SpyInputSystem final : public xello::hid::IInputSystem {
 public:
  SpyInputSystem(Emulator* emu, std::shared_ptr<TeardownObservation> obs)
      : emu_(emu), obs_(std::move(obs)) {}

  xello::hid::InputResult GetState(std::uint32_t user_index,
                                   xello::hid::XInputState* out_state) override {
    return inner_.GetState(user_index, out_state);
  }
  xello::hid::InputResult SetState(std::uint32_t user_index,
                                   const xello::hid::XInputVibration& vibration) override {
    return inner_.SetState(user_index, vibration);
  }
  xello::hid::InputResult GetCapabilities(std::uint32_t user_index, std::uint32_t flags,
                                          xello::hid::XInputCapabilities* out_caps) override {
    return inner_.GetCapabilities(user_index, flags, out_caps);
  }
  xello::hid::InputResult GetKeystroke(std::uint32_t user_index, std::uint32_t flags,
                                       xello::hid::XInputKeystroke* out_keystroke) override {
    return inner_.GetKeystroke(user_index, flags, out_keystroke);
  }
  void SetVirtualState(std::uint32_t user_index,
                       const xello::hid::XInputGamepad& gamepad) override {
    inner_.SetVirtualState(user_index, gamepad);
  }
  [[nodiscard]] std::string_view BackendName() const noexcept override { return "SpyInputSystem"; }

  void Shutdown() override {
    inner_.Shutdown();
    if (obs_ != nullptr && emu_ != nullptr) {
      KernelState* ks = emu_->kernel_state();
      xello::memory::Memory* mem = emu_->memory();
      const bool live_ks = (ks != nullptr && ks->IsInitialized());
      const bool live_mem = (mem != nullptr && mem->IsInitialized());
      const bool audio_gpu_gone =
          (emu_->audio_system() == nullptr && emu_->graphics_system() == nullptr);
      const bool a64_aot_gone =
          (emu_->a64_backend() == nullptr && !emu_->aot_cache()->IsInitialized());

      std::scoped_lock lock(obs_->mutex);
      obs_->events.emplace_back("input.shutdown");
      obs_->input_saw_live_kernel = live_ks;
      obs_->input_saw_live_memory = live_mem;
      obs_->input_saw_audio_and_gpu_gone = audio_gpu_gone;
      obs_->input_saw_a64_and_aot_gone = a64_aot_gone;
    }
  }

 private:
  xello::hid::NullInputSystem inner_;
  Emulator* emu_ = nullptr;
  std::shared_ptr<TeardownObservation> obs_;
};

}  // namespace

TEST_CASE("Emulator Initialize -> Shutdown -> Shutdown is idempotent with null backends",
          "[runtime][hardening]") {
  EmulatorConfig cfg{};
  cfg.gpu_backend = GpuBackendKind::kNull;
  cfg.audio_backend = AudioBackendKind::kNull;
  cfg.input_backend = InputBackendKind::kNull;
  cfg.enable_aot_cache = false;
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = false;

  Emulator emu;
  // Shutdown before Initialize is a safe no-op.
  emu.Shutdown();
  CHECK_FALSE(emu.IsInitialized());

  REQUIRE(emu.Initialize(cfg));
  CHECK(emu.IsInitialized());
  CHECK(emu.memory() != nullptr);
  CHECK(emu.vfs() != nullptr);
  CHECK(emu.a64_backend() != nullptr);
  CHECK(emu.graphics_system() != nullptr);
  CHECK(emu.audio_system() != nullptr);
  CHECK(emu.input_system() != nullptr);
  CHECK(emu.kernel_state() != nullptr);

  // Re-initialize while already initialized must not self-deadlock on lifecycle_mutex_.
  REQUIRE(emu.Initialize(cfg));
  CHECK(emu.IsInitialized());

  emu.Shutdown();
  CHECK_FALSE(emu.IsInitialized());
  CHECK(emu.memory() == nullptr);
  CHECK(emu.vfs() == nullptr);
  CHECK(emu.a64_backend() == nullptr);
  CHECK(emu.graphics_system() == nullptr);
  CHECK(emu.audio_system() == nullptr);
  CHECK(emu.input_system() == nullptr);
  CHECK(emu.kernel_state() == nullptr);

  // Second Shutdown is strictly idempotent.
  emu.Shutdown();
  CHECK_FALSE(emu.IsInitialized());
}

TEST_CASE("Emulator::Shutdown obeys strict reverse-dependency teardown order (CRIT-16)",
          "[runtime][hardening]") {
  auto obs = std::make_shared<TeardownObservation>();
  Emulator emu;

  EmulatorConfig cfg{};
  cfg.enable_aot_cache = false;
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = false;
  cfg.audio_factory = [&emu, obs]() -> std::unique_ptr<xello::apu::IAudioSystem> {
    return std::make_unique<SpyAudioSystem>(&emu, obs);
  };
  cfg.graphics_factory = [&emu, obs]() -> std::unique_ptr<xello::gpu::IGraphicsSystem> {
    return std::make_unique<SpyGraphicsSystem>(&emu, obs);
  };
  cfg.input_factory = [&emu, obs]() -> std::unique_ptr<xello::hid::IInputSystem> {
    return std::make_unique<SpyInputSystem>(&emu, obs);
  };

  REQUIRE(emu.Initialize(cfg));
  REQUIRE(emu.kernel_state() != nullptr);

  // Spawn an active registered host-backed guest thread so Shutdown() must drain & join
  // GetAllThreads() to empty BEFORE shutting down audio/graphics/A64/input.
  std::atomic<bool> worker_started{false};
  auto blocker =
      MakeObject<XHostThread>(emu.kernel_state(), "hardening-teardown-blocker",
                              [&worker_started](XHostThread& self) -> std::uint32_t {
                                worker_started.store(true, std::memory_order_release);
                                while (!self.IsTerminationRequested() &&
                                       !self.kernel_state()->IsTitleTerminationRequested()) {
                                  std::this_thread::sleep_for(std::chrono::milliseconds(1));
                                }
                                return 0U;
                              });
  REQUIRE(blocker->Create(/*register_in_kernel=*/true));
  const auto wait_start = std::chrono::steady_clock::now();
  while (!worker_started.load(std::memory_order_acquire) &&
         std::chrono::steady_clock::now() - wait_start < std::chrono::seconds(2)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  REQUIRE(worker_started.load(std::memory_order_acquire));
  REQUIRE_FALSE(emu.kernel_state()->GetAllThreads().empty());
  blocker.Reset();

  emu.Shutdown();

  CHECK_FALSE(emu.IsInitialized());
  CHECK(emu.kernel_state() == nullptr);
  CHECK(emu.memory() == nullptr);
  CHECK(emu.vfs() == nullptr);

  const std::vector<std::string> expected_events = {
      "audio.shutdown",
      "graphics.shutdown",
      "input.shutdown",
  };
  CHECK(obs->events == expected_events);

  CHECK(obs->audio_saw_live_kernel);
  CHECK(obs->audio_saw_live_memory);
  CHECK(obs->audio_saw_no_guest_threads);
  CHECK(obs->audio_saw_dpc_stopped);
  CHECK(obs->audio_saw_timer_stopped);

  CHECK(obs->graphics_saw_live_kernel);
  CHECK(obs->graphics_saw_live_memory);
  CHECK(obs->graphics_saw_audio_already_gone);
  CHECK(obs->graphics_saw_live_a64);

  CHECK(obs->input_saw_live_kernel);
  CHECK(obs->input_saw_live_memory);
  CHECK(obs->input_saw_audio_and_gpu_gone);
  CHECK(obs->input_saw_a64_and_aot_gone);

  // Calling Shutdown() again must not re-fire subsystem teardown callbacks.
  emu.Shutdown();
  CHECK(obs->events == expected_events);
}

TEST_CASE("Emulator concurrent CaptureTelemetry and config accessors racing Shutdown (CRIT-17)",
          "[runtime][hardening]") {
  EmulatorConfig cfg{};
  cfg.gpu_backend = GpuBackendKind::kNull;
  cfg.audio_backend = AudioBackendKind::kNull;
  cfg.input_backend = InputBackendKind::kNull;
  cfg.enable_aot_cache = false;
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = false;

  Emulator emu;
  REQUIRE(emu.Initialize(cfg));

  std::atomic<bool> stop{false};
  std::atomic<std::uint64_t> telemetry_samples{0U};
  std::atomic<std::uint64_t> config_ops{0U};

  std::thread telemetry_poller([&]() {
    while (!stop.load(std::memory_order_acquire)) {
      const TelemetrySnapshot snap = emu.CaptureTelemetry();
      (void)snap.uptime_ms;
      telemetry_samples.fetch_add(1U, std::memory_order_relaxed);
    }
  });

  std::thread config_mutator([&]() {
    std::uint32_t iter = 0U;
    while (!stop.load(std::memory_order_acquire)) {
      const auto mode = ((iter & 1U) == 0U) ? xello::gpu::metal4::UpscalerMode::kSpatial
                                            : xello::gpu::metal4::UpscalerMode::kTemporal;
      emu.SetUpscalerMode(mode);
      (void)emu.GetUpscalerMode();
      emu.SetFrameInterpolationEnabled((iter & 1U) != 0U);
      (void)emu.IsFrameInterpolationEnabled();
      emu.SetHdrEdrEnabled((iter & 2U) == 0U);
      (void)emu.IsHdrEdrEnabled();
      emu.SetTargetFps(((iter & 1U) == 0U) ? 60U : 120U);
      (void)emu.GetTargetFps();
      (void)emu.AttachPresentationLayer(nullptr);
      (void)emu.HasAttachedPresentationLayer();
      emu.DetachPresentationLayer();
      (void)emu.InvalidateGuestCodeRange(0x82001000U, 64U);
      config_ops.fetch_add(1U, std::memory_order_relaxed);
      ++iter;
    }
  });

  for (int cycle = 0; cycle < 12; ++cycle) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    emu.Shutdown();
    emu.Shutdown();
    REQUIRE(emu.Initialize(cfg));
  }
  emu.Shutdown();

  stop.store(true, std::memory_order_release);
  telemetry_poller.join();
  config_mutator.join();

  CHECK(telemetry_samples.load(std::memory_order_acquire) > 0U);
  CHECK(config_ops.load(std::memory_order_acquire) > 0U);
  CHECK_FALSE(emu.IsInitialized());
}

TEST_CASE("ExecuteLoadedTitle aborts promptly on worker-thread fatal fault and drains threads",
          "[runtime][hardening]") {
  // Import ExCreateThread (xboxkrnl.exe @ 0x000D).
  std::vector<SyntheticImport> imports = {
      {.library = "xboxkrnl.exe", .ordinal = 0x000DU, .thunk_va = 0U},
  };
  constexpr std::uint32_t k_ex_create_thread_thunk_va = k_img_base + 0x2000U;
  constexpr std::uint32_t k_worker_handle_va = k_data_va + 0x000U;
  constexpr std::uint32_t k_worker_tid_va = k_data_va + 0x004U;

  // Main thread: spawn worker at k_worker_va, then spin forever (`b .`).
  PpcCodeWriter main{.base_va = k_main_va, .words = {}};
  main.Emit(PpcMflr(0U));
  main.Emit(PpcStd(0U, 1U, 8));
  main.Emit(PpcStdu(1U, 1U, -0x80));
  main.LoadU32(3U, k_worker_handle_va);
  main.LoadU32(4U, 0x10000U);
  main.LoadU32(5U, k_worker_tid_va);
  main.Emit(PpcAddi(6U, 0U, 0));
  main.LoadU32(7U, k_worker_va);
  main.Emit(PpcAddi(8U, 0U, 0));
  main.LoadU32(9U, 1U << 25U);
  main.Call(k_ex_create_thread_thunk_va);
  // Spin infinitely on main thread so only a worker-fault check can abort before timeout.
  main.Emit(PpcB(main.CurrentPc(), main.CurrentPc()));

  // Worker thread: immediately dereference unmapped guest null page 0x00000000.
  PpcCodeWriter worker{.base_va = k_worker_va, .words = {}};
  worker.Emit(PpcAddi(4U, 0U, 0));
  worker.Emit(PpcLwz(3U, 4U, 0));
  worker.Emit(k_ppc_blr);

  const std::vector<std::byte> xex = BuildSyntheticXex2(main.words, worker.words, imports);
  REQUIRE(imports[0].thunk_va == k_ex_create_thread_thunk_va);

  EmulatorConfig cfg{};
  cfg.gpu_backend = GpuBackendKind::kNull;
  cfg.audio_backend = AudioBackendKind::kNull;
  cfg.input_backend = InputBackendKind::kNull;
  cfg.enable_aot_cache = false;
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = false;

  Emulator emu;
  REQUIRE(emu.Initialize(cfg));

  const auto t0 = std::chrono::steady_clock::now();
  const BootReport report = emu.LaunchXexBuffer("worker_fault.xex", xex, /*run_timeout_ms=*/5000U);
  const double wall_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  CHECK(report.ok);
  CHECK(report.crashed);
  CHECK(report.stop_reason.starts_with("guest_fault"));
  CHECK(report.threads_created >= 2U);
  // Must abort promptly on the worker fault rather than spinning to the 5000 ms timeout.
  CHECK(wall_ms < 2000.0);
  REQUIRE(emu.kernel_state() != nullptr);
  CHECK(emu.kernel_state()->ActiveThreadCount() == 0U);
  CHECK(emu.kernel_state()->GetAllThreads().empty());

  emu.Shutdown();
}

TEST_CASE("Emulator concurrent Shutdown wakes running LaunchXexBuffer without deadlock",
          "[runtime][hardening]") {
  std::vector<SyntheticImport> imports;
  PpcCodeWriter main{.base_va = k_main_va, .words = {}};
  main.Emit(PpcB(main.CurrentPc(), main.CurrentPc()));
  const std::vector<std::byte> spin_xex = BuildSyntheticXex2(main.words, {}, imports);

  EmulatorConfig cfg{};
  cfg.gpu_backend = GpuBackendKind::kNull;
  cfg.audio_backend = AudioBackendKind::kNull;
  cfg.input_backend = InputBackendKind::kNull;
  cfg.enable_aot_cache = false;
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = false;

  Emulator emu;
  REQUIRE(emu.Initialize(cfg));

  std::atomic<bool> stop_polling{false};
  std::atomic<std::uint64_t> polled{0U};
  std::thread poller([&]() {
    while (!stop_polling.load(std::memory_order_acquire)) {
      (void)emu.CaptureTelemetry();
      polled.fetch_add(1U, std::memory_order_relaxed);
      std::this_thread::yield();
    }
  });

  BootReport report{};
  const auto t0 = std::chrono::steady_clock::now();
  std::thread launcher(
      [&]() { report = emu.LaunchXexBuffer("concurrent_shutdown.xex", spin_xex, 10000U); });

  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  emu.Shutdown();
  launcher.join();
  stop_polling.store(true, std::memory_order_release);
  poller.join();

  const double wall_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  CHECK(wall_ms < 2000.0);
  CHECK(polled.load(std::memory_order_acquire) > 0U);
  CHECK_FALSE(emu.IsInitialized());
}

TEST_CASE("PlaytestHarness cleanly tears down tracker and RAII launch thread (HIGH-11)",
          "[runtime][hardening]") {
  std::vector<SyntheticImport> imports;
  PpcCodeWriter main{.base_va = k_main_va, .words = {}};
  main.Emit(PpcB(main.CurrentPc(), main.CurrentPc()));
  const std::vector<std::byte> spin_xex = BuildSyntheticXex2(main.words, {}, imports);

  PlaytestScript script{};
  script.name = "hardening-raii-smoke";
  script.default_max_ms = 200U;
  script.sample_interval_ms = 10U;
  PlaytestStep step{};
  step.action = PlaytestAction::kWait;
  step.duration_ms = 40U;
  script.steps.push_back(step);

  EmulatorConfig emu_cfg{};
  emu_cfg.gpu_backend = GpuBackendKind::kNull;
  emu_cfg.audio_backend = AudioBackendKind::kNull;
  emu_cfg.input_backend = InputBackendKind::kNull;
  emu_cfg.enable_aot_cache = false;
  emu_cfg.enable_vblank_thread = false;
  emu_cfg.enable_audio_pump = false;

  PlaytestRunConfig run_cfg{};
  run_cfg.output_dir.clear();
  run_cfg.max_ms = 200U;
  run_cfg.emit_auto_issues = false;
  run_cfg.write_report_json = false;

  const PlaytestReport report =
      PlaytestHarness::RunXexBuffer("raii_smoke.xex", spin_xex, emu_cfg, script, run_cfg);
  CHECK(report.ok);
  CHECK(report.boot.ok);
  CHECK_FALSE(report.boot.crashed);
}
