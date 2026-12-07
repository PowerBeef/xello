// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/runtime/emulator.h"

#include "xello/apu/audio_system.h"
#include "xello/apu/auhal_audio_system.h"
#include "xello/base/clock.h"
#include "xello/base/cvar.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/base/version.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/module_info.h"
#include "xello/cpu/aot/aot_cache_manager.h"
#include "xello/cpu/aot/aot_format.h"
#include "xello/cpu/aot/module_info.h"
#include "xello/cpu/hir/module_info.h"
#include "xello/cpu/ppc/module_info.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/gpu/metal4/display_link.h"
#include "xello/gpu/metal4/edram_rov.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/gpu/metal4/metalfx_presenter.h"
#include "xello/gpu/metal4/pipeline_cache.h"
#include "xello/gpu/metal4/texture_cache.h"
#include "xello/gpu/ucode/module_info.h"
#include "xello/hid/gamepad_mapping.h"
#include "xello/hid/input_system.h"
#include "xello/hid/mac_input_system.h"
#include "xello/kernel/content_manager.h"
#include "xello/kernel/export_resolver.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/module_info.h"
#include "xello/kernel/xam.h"
#include "xello/kernel/xbdm.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xex_headers.h"
#include "xello/kernel/xex_module.h"
#include "xello/kernel/xthread.h"
#include "xello/memory/module_info.h"
#include "xello/net/mac_network_system.h"
#include "xello/net/network_system.h"
#include "xello/vfs/disc_image_device.h"
#include "xello/vfs/host_path_device.h"
#include "xello/vfs/module_info.h"
#include "xello/vfs/stfs_container_device.h"
#include "xello/vfs/virtual_file_system.h"
#include "xello/vfs/xcontent_device.h"
#include "xello/vfs/zarchive_device.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <mach/mach.h>
#include <pthread.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xello::runtime {

namespace {

namespace fs = std::filesystem;

[[nodiscard]] std::string ToLowerAscii(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  for (const unsigned char ch : input) {
    out.push_back(static_cast<char>(std::tolower(ch)));
  }
  return out;
}

[[nodiscard]] std::string FormatHex32(std::uint32_t value) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%08X", value);
  return {buf};
}

[[nodiscard]] bool ParseSha256Hex(std::string_view hex,
                                  std::array<std::uint8_t, 32>* out) noexcept {
  if (out == nullptr || hex.size() != 64U) {
    return false;
  }
  const auto hex_nibble = [](char ch) noexcept -> int {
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
  for (std::size_t i = 0U; i < 32U; ++i) {
    const int hi = hex_nibble(hex[i * 2U]);
    const int lo = hex_nibble(hex[(i * 2U) + 1U]);
    if (hi < 0 || lo < 0) {
      return false;
    }
    const auto hi_u = static_cast<unsigned int>(hi);
    const auto lo_u = static_cast<unsigned int>(lo);
    (*out)[i] = static_cast<std::uint8_t>((hi_u << 4U) | lo_u);
  }
  return true;
}

[[nodiscard]] std::array<std::uint8_t, 32> DeriveModuleSha256(
    const kernel::XexModule& mod) noexcept {
  std::array<std::uint8_t, 32> digest{};
  if (ParseSha256Hex(mod.headers().sha256_hex, &digest)) {
    return digest;
  }
  const std::array<std::uint32_t, 5U> fallback_words = {
      mod.title_id(), mod.media_id(), mod.entry_point(), mod.base_address(), mod.mapped_size(),
  };
  return cpu::aot::ComputeSha256(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(fallback_words.data()), sizeof(fallback_words)));
}

void AppendLe32(std::vector<std::uint8_t>& buf, std::uint32_t value) {
  buf.push_back(static_cast<std::uint8_t>(value & 0xFFU));
  buf.push_back(static_cast<std::uint8_t>((value >> 8U) & 0xFFU));
  buf.push_back(static_cast<std::uint8_t>((value >> 16U) & 0xFFU));
  buf.push_back(static_cast<std::uint8_t>((value >> 24U) & 0xFFU));
}

void AppendBeBytes(std::vector<std::uint8_t>& buf, std::uint64_t value, std::size_t width) {
  for (std::size_t i = width; i > 0U; --i) {
    buf.push_back(static_cast<std::uint8_t>((value >> ((i - 1U) * 8U)) & 0xFFU));
  }
}

void AppendCanonicalPatchEntry(std::vector<std::uint8_t>& buf, const PatchDataEntry& entry) {
  AppendLe32(buf, entry.address);
  buf.push_back(static_cast<std::uint8_t>(entry.type));
  AppendLe32(buf, static_cast<std::uint32_t>(entry.ByteSize()));
  switch (entry.type) {
    case PatchValueType::kBe8:
      buf.push_back(std::get<std::uint8_t>(entry.value));
      break;
    case PatchValueType::kBe16:
      AppendBeBytes(buf, std::get<std::uint16_t>(entry.value), 2U);
      break;
    case PatchValueType::kBe32:
      AppendBeBytes(buf, std::get<std::uint32_t>(entry.value), 4U);
      break;
    case PatchValueType::kBe64:
      AppendBeBytes(buf, std::get<std::uint64_t>(entry.value), 8U);
      break;
    case PatchValueType::kF32:
      AppendBeBytes(buf, std::bit_cast<std::uint32_t>(std::get<float>(entry.value)), 4U);
      break;
    case PatchValueType::kF64:
      AppendBeBytes(buf, std::bit_cast<std::uint64_t>(std::get<double>(entry.value)), 8U);
      break;
    case PatchValueType::kString: {
      const auto& text = std::get<std::string>(entry.value);
      buf.insert(buf.end(), reinterpret_cast<const std::uint8_t*>(text.data()),
                 reinterpret_cast<const std::uint8_t*>(text.data()) + text.size());
      break;
    }
  }
}

[[nodiscard]] bool IsOnMainThread() noexcept {
  return ::pthread_main_np() != 0;
}

[[nodiscard]] std::size_t ResolveJitCodeCacheBytesFromCVar() {
  constexpr std::uint64_t k_min_mb = 16ULL;
  constexpr std::uint64_t k_max_mb = 128ULL;
  const std::uint64_t mb =
      base::CVarRegistry::Instance().Get<std::uint64_t>("cpu.jit_code_cache_mb").value_or(k_max_mb);
  return static_cast<std::size_t>(std::clamp(mb, k_min_mb, k_max_mb)) * 1024ULL * 1024ULL;
}

void ApplyClockScaleFromCVar() {
  const auto snap = base::CVarRegistry::Instance().Find("cpu.clock_scale");
  if (!snap.has_value() || snap->type != base::CVarType::kDouble) {
    return;
  }
  const double raw_scale = std::get<double>(snap->value);
  if (!std::isfinite(raw_scale) || raw_scale <= 0.0) {
    return;
  }
  const double clamped = std::clamp(raw_scale, 0.1, 10.0);
  if (snap->source != base::CVarSource::kDefault ||
      std::abs(clamped - base::GuestClock::Global().GetScale()) > 1e-6) {
    base::GuestClock::Global().SetScale(clamped);
  }
}

void HandleGuestPpcTrap(const std::weak_ptr<memory::Memory>& weak_memory, cpu::ppc::PPCContext* ctx,
                        std::uint32_t trap_code) {
  constexpr std::uint32_t k_trap_breakpoint_print = 0x0FE00014U;
  constexpr std::uint32_t k_trap_debug_service_first = 0x0FE00015U;
  constexpr std::uint32_t k_trap_debug_service_last = 0x0FE0001BU;
  constexpr std::uint32_t k_trap_hir_debug_break = 0xF000U;

  // Xbox 360 BREAKPOINT_PRINT (twi 31, r0, 0x14; r3 = ANSI char*, r4 = byte len) emitted by
  // XDK OutputDebugStringA / DebugPrint is a non-fatal leaf debug print that returns normally.
  if (trap_code == k_trap_breakpoint_print) {
    std::string msg;
    if (ctx != nullptr) {
      const auto buf_va = static_cast<std::uint32_t>(ctx->r[3]);
      const auto len = std::min<std::uint32_t>(static_cast<std::uint32_t>(ctx->r[4]), 1024U);
      if (buf_va != 0U && len > 0U) {
        if (const auto mem = weak_memory.lock(); mem != nullptr && mem->IsInitialized()) {
          msg.reserve(len);
          for (std::uint32_t i = 0U; i < len; ++i) {
            const std::uint32_t va = buf_va + i;
            if (!mem->shadow_page_table().LoadAddress(va).IsReadable()) {
              break;
            }
            const auto ch = static_cast<char>(mem->Read<std::uint8_t>(va));
            if (ch == '\0') {
              break;
            }
            msg.push_back(ch);
          }
        }
      }
      while (!msg.empty() && (msg.back() == '\n' || msg.back() == '\r')) {
        msg.pop_back();
      }
      ctx->r[3] = 0ULL;
    }
    XELLO_LOG_DEBUG(base::LogCategory::kKernel, "Guest OutputDebugStringA: {}", msg);
    return;
  }

  // Non-fatal Xbox 360 debug-service traps (BREAKPOINT_PROMPT / BREAK / LOAD_SYMBOLS / etc.)
  // and HIR kDebugBreak return cleanly when no kernel debugger is attached.
  if ((trap_code >= k_trap_debug_service_first && trap_code <= k_trap_debug_service_last) ||
      trap_code == k_trap_hir_debug_break) {
    if (ctx != nullptr) {
      ctx->r[3] = 0ULL;
    }
    XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                    "Guest PPC debug-service trap (word=0x{:08X}) ignored (no debugger attached)",
                    trap_code);
    return;
  }

  XELLO_LOG_WARN(base::LogCategory::kKernel, "Guest PPC trap instruction executed (word=0x{:08X})",
                 trap_code);
  if (kernel::XThread* cur = kernel::XThread::GetCurrentThread(); cur != nullptr) {
    cur->Terminate(kernel::x_status_unsuccessful);
  }
}

std::atomic<std::uint64_t> g_write_probe_seq{0U};

[[nodiscard]] bool EnsureWritableDirectory(const fs::path& dir) {
  if (dir.empty()) {
    return false;
  }
  std::error_code ec;
  (void)fs::create_directories(dir, ec);
  if (ec || !fs::is_directory(dir, ec) || ec) {
    return false;
  }
  const std::uint64_t seq = g_write_probe_seq.fetch_add(1U, std::memory_order_relaxed);
  const fs::path probe =
      dir / (".xello_write_probe_" + std::to_string(::getpid()) + "_" + std::to_string(seq));
  const int fd = ::open(probe.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
  if (fd < 0) {
    return false;
  }
  (void)::close(fd);
  (void)fs::remove(probe, ec);
  return true;
}

[[nodiscard]] kernel::xam::XamConfig BuildXamConfig(const EmulatorConfig& cfg) {
  kernel::xam::XamConfig xam_cfg{};
  if (!cfg.content_root.empty()) {
    xam_cfg.content_root = cfg.content_root;
    xam_cfg.profile_root =
        cfg.profile_root.empty() ? (cfg.content_root / "profiles") : cfg.profile_root;
  } else {
    bool resolved_default = false;
    if (const char* home_env = std::getenv("HOME"); home_env != nullptr && home_env[0] != '\0') {
      const fs::path app_support = fs::path(home_env) / "Library" / "Application Support" / "Xello";
      const fs::path default_content = app_support / "content";
      const fs::path default_profiles =
          cfg.profile_root.empty() ? (app_support / "profiles") : cfg.profile_root;
      if (EnsureWritableDirectory(default_content) && EnsureWritableDirectory(default_profiles)) {
        xam_cfg.content_root = default_content;
        xam_cfg.profile_root = default_profiles;
        resolved_default = true;
      }
    }
    if (!resolved_default) {
      std::error_code ec;
      fs::path tmp_base = fs::temp_directory_path(ec);
      if (ec || tmp_base.empty()) {
        tmp_base = fs::path("/tmp");
      }
      xam_cfg.content_root = tmp_base / "xello_content";
      xam_cfg.profile_root =
          cfg.profile_root.empty() ? (xam_cfg.content_root / "profiles") : cfg.profile_root;
      (void)EnsureWritableDirectory(xam_cfg.content_root);
      (void)EnsureWritableDirectory(xam_cfg.profile_root);
    }
  }
  if (!cfg.dlc_dir.empty()) {
    std::error_code ec;
    if (fs::is_directory(cfg.dlc_dir, ec)) {
      xam_cfg.dlc_search_dirs.push_back(cfg.dlc_dir);
    }
  }
  if (!cfg.system_update_dir.empty()) {
    std::error_code ec;
    if (fs::is_directory(cfg.system_update_dir, ec)) {
      xam_cfg.optional_system_update_dir = cfg.system_update_dir;
    }
  }
  return xam_cfg;
}

[[nodiscard]] std::string FindPrimaryXexVfsPath(const vfs::VirtualFileSystem& vfs,
                                                const vfs::VfsDevice* device) {
  if (vfs.ResolvePath(R"(game:\default.xex)") != nullptr) {
    return R"(game:\default.xex)";
  }
  if (device == nullptr || device->root_entry() == nullptr) {
    return {};
  }
  for (const auto& child : device->root_entry()->children()) {
    if (!child->is_directory()) {
      const std::string lower = ToLowerAscii(child->name());
      if (lower.ends_with(".xex")) {
        return "game:\\" + child->name();
      }
    }
  }
  return {};
}

[[nodiscard]] std::string NormalizeRelativeXexPath(std::string_view raw) {
  while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.front())) != 0) {
    raw.remove_prefix(1U);
  }
  while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.back())) != 0) {
    raw.remove_suffix(1U);
  }
  if (raw.empty()) {
    return {};
  }
  std::string out;
  out.reserve(raw.size());
  for (const char ch : raw) {
    out.push_back((ch == '\\') ? '/' : ch);
  }
  const std::string lower = ToLowerAscii(out);
  if (lower.starts_with("game:/")) {
    out.erase(0U, 6U);
  } else if (lower.starts_with("game:")) {
    out.erase(0U, 5U);
  }
  while (!out.empty() && out.front() == '/') {
    out.erase(out.begin());
  }
  while (!out.empty() && out.back() == '/') {
    out.pop_back();
  }
  std::string cleaned;
  cleaned.reserve(out.size());
  std::size_t pos = 0U;
  while (pos < out.size()) {
    const std::size_t slash = out.find('/', pos);
    const std::string_view seg = (slash == std::string::npos)
                                     ? std::string_view(out).substr(pos)
                                     : std::string_view(out).substr(pos, slash - pos);
    if (seg == "..") {
      return {};
    }
    if (!seg.empty() && seg != ".") {
      if (!cleaned.empty()) {
        cleaned.push_back('/');
      }
      cleaned.append(seg);
    }
    if (slash == std::string::npos) {
      break;
    }
    pos = slash + 1U;
  }
  return cleaned;
}

[[nodiscard]] bool HasNonWhitespaceChars(std::string_view text) noexcept {
  for (const char ch : text) {
    if (std::isspace(static_cast<unsigned char>(ch)) == 0) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] std::string BuildGameVfsPath(std::string_view normalized_rel_path) {
  std::string vfs_path = "game:\\";
  vfs_path.reserve(vfs_path.size() + normalized_rel_path.size());
  for (const char ch : normalized_rel_path) {
    vfs_path.push_back((ch == '/') ? '\\' : ch);
  }
  return vfs_path;
}

// Lightweight unencrypted XEX2 header probe extracting TitleID before guest memory load so
// installed 0x000B0000 Title Update overlays mount onto `game:` prior to loading `default.xex`.
[[nodiscard]] std::uint32_t ProbeXex2TitleIdFromVfs(const vfs::VirtualFileSystem& vfs,
                                                    std::string_view vfs_path) {
  std::unique_ptr<vfs::VfsFile> file;
  if (vfs.OpenFile(vfs_path, vfs::VfsFileAccess::kReadOnly, &file) != vfs::VfsStatus::kSuccess ||
      file == nullptr) {
    return 0U;
  }

  std::array<std::byte, sizeof(kernel::Xex2RawHeader)> raw_hdr_bytes{};
  std::size_t read_bytes = 0U;
  if (file->ReadSync(raw_hdr_bytes, 0U, &read_bytes) != vfs::VfsStatus::kSuccess ||
      read_bytes < sizeof(kernel::Xex2RawHeader)) {
    return 0U;
  }

  kernel::Xex2RawHeader raw_hdr{};
  std::memcpy(&raw_hdr, raw_hdr_bytes.data(), sizeof(raw_hdr));
  if (raw_hdr.magic.Value() != kernel::kXex2Magic) {
    return 0U;
  }

  const std::uint64_t pe_offset = raw_hdr.pe_data_offset.Value();
  const std::uint64_t sec_end = static_cast<std::uint64_t>(raw_hdr.security_offset.Value()) +
                                sizeof(kernel::Xex2RawSecurityInfo);
  constexpr std::uint64_t k_max_header_probe_bytes = 8ULL * 1024ULL * 1024ULL;
  const std::uint64_t file_size = (file->entry() != nullptr) ? file->entry()->size() : 0U;
  auto probe_size = std::max<std::uint64_t>({pe_offset, sec_end, 4096ULL});
  if (file_size > 0U) {
    probe_size = std::min<std::uint64_t>(probe_size, file_size);
  }
  probe_size = std::min<std::uint64_t>(probe_size, k_max_header_probe_bytes);

  std::vector<std::byte> header_buf(static_cast<std::size_t>(probe_size));
  std::size_t header_read = 0U;
  if (file->ReadSync(header_buf, 0U, &header_read) != vfs::VfsStatus::kSuccess ||
      header_read < sizeof(kernel::Xex2RawHeader)) {
    return 0U;
  }
  header_buf.resize(header_read);

  kernel::Xex2ParsedHeaders parsed{};
  kernel::XexLoadStatus st = kernel::ParseXex2Headers(header_buf, &parsed);
  if (st == kernel::XexLoadStatus::kTruncatedHeader && file_size > header_buf.size() &&
      file_size <= (32ULL * 1024ULL * 1024ULL)) {
    std::vector<std::byte> full_buf;
    if (vfs.ReadFileAll(vfs_path, &full_buf) == vfs::VfsStatus::kSuccess) {
      st = kernel::ParseXex2Headers(full_buf, &parsed);
    }
  }
  if (st == kernel::XexLoadStatus::kSuccess && parsed.execution_info.has_value()) {
    return parsed.execution_info->title_id;
  }
  return 0U;
}

[[nodiscard]] std::uint32_t ProbeXex2TitleIdFromHostFile(const fs::path& path) {
  std::ifstream is(path, std::ios::in | std::ios::binary);
  if (!is.is_open()) {
    return 0U;
  }
  std::array<std::byte, sizeof(kernel::Xex2RawHeader)> raw_hdr_bytes{};
  if (!is.read(reinterpret_cast<char*>(raw_hdr_bytes.data()),
               static_cast<std::streamsize>(raw_hdr_bytes.size()))) {
    return 0U;
  }
  kernel::Xex2RawHeader raw_hdr{};
  std::memcpy(&raw_hdr, raw_hdr_bytes.data(), sizeof(raw_hdr));
  if (raw_hdr.magic.Value() != kernel::kXex2Magic) {
    return 0U;
  }

  std::error_code ec;
  const std::uint64_t file_size = fs::file_size(path, ec);
  const std::uint64_t pe_offset = raw_hdr.pe_data_offset.Value();
  const std::uint64_t sec_end = static_cast<std::uint64_t>(raw_hdr.security_offset.Value()) +
                                sizeof(kernel::Xex2RawSecurityInfo);
  constexpr std::uint64_t k_max_header_probe_bytes = 8ULL * 1024ULL * 1024ULL;
  auto probe_size = std::max<std::uint64_t>({pe_offset, sec_end, 4096ULL});
  if (!ec && file_size > 0U) {
    probe_size = std::min<std::uint64_t>(probe_size, file_size);
  }
  probe_size = std::min<std::uint64_t>(probe_size, k_max_header_probe_bytes);

  std::vector<std::byte> header_buf(static_cast<std::size_t>(probe_size));
  is.seekg(0, std::ios::beg);
  is.read(reinterpret_cast<char*>(header_buf.data()),
          static_cast<std::streamsize>(header_buf.size()));
  const auto got = is.gcount();
  if (std::cmp_less(got, sizeof(kernel::Xex2RawHeader))) {
    return 0U;
  }
  header_buf.resize(static_cast<std::size_t>(got));

  kernel::Xex2ParsedHeaders parsed{};
  if (kernel::ParseXex2Headers(header_buf, &parsed) == kernel::XexLoadStatus::kSuccess &&
      parsed.execution_info.has_value()) {
    return parsed.execution_info->title_id;
  }
  return 0U;
}

[[nodiscard]] std::size_t MountPreLoadTitleUpdates(kernel::KernelState* kernel_state,
                                                   std::uint32_t title_id,
                                                   std::atomic<std::uint32_t>& dlc_counter) {
  if (kernel_state == nullptr) {
    return 0U;
  }
  kernel::xam::XamState* xam_state = kernel::xam::FindXamState(*kernel_state);
  if (xam_state == nullptr) {
    return 0U;
  }
  (void)xam_state->content_manager().ScanDiscEmbeddedContent();
  dlc_counter.store(static_cast<std::uint32_t>(xam_state->content_manager().DiscoveredDlcCount()),
                    std::memory_order_release);
  if (title_id == 0U) {
    return 0U;
  }
  const std::size_t tu_count = xam_state->content_manager().MountInstalledTitleUpdates(title_id);
  if (tu_count > 0U) {
    XELLO_LOG_INFO(base::LogCategory::kRuntime,
                   "Mounted {} installed Title Update overlay(s) for {:08X} prior to XEX load",
                   tu_count, title_id);
  }
  return tu_count;
}

// Terminates, joins, cleans up guest resources, and unregisters every guest thread in a loop
// until KernelState::GetAllThreads() is empty (catching any threads spawned during teardown).
void DrainAndJoinGuestThreads(kernel::KernelState& ks, std::uint32_t exit_code) {
  while (true) {
    std::vector<kernel::ObjectRef<kernel::XThread>> batch = ks.GetAllThreads();
    if (batch.empty()) {
      break;
    }
    for (const auto& thread : batch) {
      if (thread && !thread->is_terminated()) {
        thread->Terminate(exit_code);
      }
    }
    ks.wait_coordinator().NotifyAll();
    for (const auto& thread : batch) {
      if (!thread) {
        continue;
      }
      const std::uint32_t tid = thread->thread_id();
      thread->Join();
      thread->CleanupGuestResources();
      ks.UnregisterThread(tid);
    }
  }
}

}  // namespace

void RegisterRuntimeCVars() {
  auto& reg = base::CVarRegistry::Instance();
  (void)reg.Register<std::uint64_t>("cpu", "jit_code_cache_mb", 128ULL,
                                    "ARM64 MAP_JIT code cache budget in MiB (16..128)");
  (void)reg.Register<double>("cpu", "clock_scale", 1.0,
                             "Guest Xenon timebase scale multiplier (0.1..10.0, 1.0 = real-time)");
  (void)reg.Register<std::int64_t>(
      "telemetry", "capture_frame", -1,
      "Legacy alias for gpu.capture_frame (-1 = disabled, >=0 = capture frame index)");

  cpu::a64::RegisterA64CVars();
  cpu::aot::RegisterAotCVars();
  gpu::metal4::RegisterTextureCacheCVars();
  gpu::metal4::RegisterShaderCacheCVars();
  if (!reg.Find("cpu.rpres_12bit_recip").has_value()) {
    (void)reg.Register<bool>(
        "cpu", "rpres_12bit_recip", true,
        "Enable ARMv8.7 FEAT_RPRES 12-bit FRECPE/FRSQRTE under VSCR.NJ=1 when supported by SoC");
  }
  if (!reg.Find("cpu.aot_worker_threads").has_value()) {
    (void)reg.Register<std::uint64_t>(
        "cpu", "aot_worker_threads", 2ULL,
        "Background QOS_CLASS_UTILITY Tier-2 AOT compiler worker count");
  }
  if (!reg.Find("gpu.texture_cache_budget_mib").has_value()) {
    (void)reg.Register<std::uint64_t>("gpu", "texture_cache_budget_mib", 1536ULL,
                                      "Resident GPU texture cache LRU budget in MiB");
  }
  if (!reg.Find("gpu.compiler_threads").has_value()) {
    (void)reg.Register<std::uint64_t>("gpu", "compiler_threads", 2ULL,
                                      "Background QOS_CLASS_UTILITY MTL4Compiler worker count");
  }
}

std::array<std::uint8_t, 32> Emulator::DerivePatchedModuleSha256(
    const kernel::XexModule& primary_mod, const Patcher& patcher,
    const std::filesystem::path& patch_overrides_dir,
    std::span<const std::unique_ptr<kernel::XexModule>> loaded_modules) {
  const std::array<std::uint8_t, 32> base_sha = DeriveModuleSha256(primary_mod);

  struct DepModuleDigest {
    std::string lower_name;
    std::uint32_t base_addr = 0U;
    std::uint32_t mapped_size = 0U;
    std::array<std::uint8_t, 32> sha256{};
  };
  std::vector<DepModuleDigest> dep_modules;
  for (const auto& mod : loaded_modules) {
    if (mod == nullptr || mod.get() == &primary_mod) {
      continue;
    }
    dep_modules.push_back(DepModuleDigest{
        .lower_name = ToLowerAscii(mod->name()),
        .base_addr = mod->base_address(),
        .mapped_size = mod->mapped_size(),
        .sha256 = DeriveModuleSha256(*mod),
    });
  }
  std::ranges::sort(dep_modules, [](const DepModuleDigest& a, const DepModuleDigest& b) {
    if (a.lower_name != b.lower_name) {
      return a.lower_name < b.lower_name;
    }
    if (a.base_addr != b.base_addr) {
      return a.base_addr < b.base_addr;
    }
    return a.mapped_size < b.mapped_size;
  });

  const PatchUserOverrideStore::OverrideMap user_overrides =
      (!patch_overrides_dir.empty() && primary_mod.title_id() != 0U)
          ? PatchUserOverrideStore::LoadOverrides(patch_overrides_dir, primary_mod.title_id())
          : PatchUserOverrideStore::OverrideMap{};
  std::vector<std::pair<std::string, bool>> sorted_overrides(user_overrides.begin(),
                                                             user_overrides.end());
  std::ranges::sort(sorted_overrides,
                    [](const auto& a, const auto& b) { return a.first < b.first; });

  constexpr std::string_view k_domain = "XELLO_PATCHED_AOT_V2";
  std::vector<std::uint8_t> payload;
  payload.reserve(k_domain.size() + base_sha.size() + (dep_modules.size() * 48U) + 128U);
  payload.insert(payload.end(), reinterpret_cast<const std::uint8_t*>(k_domain.data()),
                 reinterpret_cast<const std::uint8_t*>(k_domain.data()) + k_domain.size());
  payload.insert(payload.end(), base_sha.begin(), base_sha.end());

  AppendLe32(payload, static_cast<std::uint32_t>(dep_modules.size()));
  for (const DepModuleDigest& dep : dep_modules) {
    AppendLe32(payload, static_cast<std::uint32_t>(dep.lower_name.size()));
    payload.insert(
        payload.end(), reinterpret_cast<const std::uint8_t*>(dep.lower_name.data()),
        reinterpret_cast<const std::uint8_t*>(dep.lower_name.data()) + dep.lower_name.size());
    AppendLe32(payload, dep.base_addr);
    AppendLe32(payload, dep.mapped_size);
    payload.insert(payload.end(), dep.sha256.begin(), dep.sha256.end());
  }

  AppendLe32(payload, static_cast<std::uint32_t>(sorted_overrides.size()));
  for (const auto& [name, enabled] : sorted_overrides) {
    AppendLe32(payload, static_cast<std::uint32_t>(name.size()));
    payload.insert(payload.end(), reinterpret_cast<const std::uint8_t*>(name.data()),
                   reinterpret_cast<const std::uint8_t*>(name.data()) + name.size());
    payload.push_back(enabled ? 1U : 0U);
  }

  bool hashed_any_patch_entry = false;
  for (const PatchFile& pf : patcher.patch_files()) {
    bool matches_loaded = pf.MatchesTitle(primary_mod.title_id(), primary_mod.headers().sha256_hex);
    if (!matches_loaded) {
      for (const auto& mod : loaded_modules) {
        if (mod != nullptr && pf.MatchesTitle(mod->title_id(), mod->headers().sha256_hex)) {
          matches_loaded = true;
          break;
        }
      }
    }
    if (!matches_loaded) {
      continue;
    }
    for (const PatchEntry& patch : pf.patches) {
      const auto ov_it = user_overrides.find(patch.name);
      const bool eff_enabled = (ov_it != user_overrides.end()) ? ov_it->second : patch.is_enabled;
      if (!eff_enabled) {
        continue;
      }
      AppendLe32(payload, static_cast<std::uint32_t>(patch.name.size()));
      payload.insert(payload.end(), reinterpret_cast<const std::uint8_t*>(patch.name.data()),
                     reinterpret_cast<const std::uint8_t*>(patch.name.data()) + patch.name.size());
      for (const PatchDataEntry& entry : patch.entries) {
        if (entry.ByteSize() == 0U) {
          continue;
        }
        AppendCanonicalPatchEntry(payload, entry);
        hashed_any_patch_entry = true;
      }
    }
  }

  if (dep_modules.empty() && sorted_overrides.empty() && !hashed_any_patch_entry) {
    return base_sha;
  }
  return cpu::aot::ComputeSha256(payload);
}

namespace {

struct TlsSharedLifecycleSlot {
  const Emulator* emu = nullptr;
  std::uint32_t depth = 0U;
};

// Fixed zero-allocation per-thread table making SharedLifecycleLock / ScopedSharedLifecycleLock
// strictly re-entrant without calling std::shared_mutex::lock_shared() twice on the same thread.
constinit thread_local std::array<TlsSharedLifecycleSlot, 8> g_tls_shared_lifecycle_slots{};

[[nodiscard]] bool TryIncrementExistingTlsSharedLock(const Emulator* emu) noexcept {
  for (TlsSharedLifecycleSlot& slot : g_tls_shared_lifecycle_slots) {
    if (slot.emu == emu && slot.depth > 0U) {
      ++slot.depth;
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool RecordFirstTlsSharedLock(const Emulator* emu) noexcept {
  for (TlsSharedLifecycleSlot& slot : g_tls_shared_lifecycle_slots) {
    if (slot.depth == 0U) {
      slot.emu = emu;
      slot.depth = 1U;
      return true;
    }
  }
  return false;
}

void ReleaseTlsSharedLock(const Emulator* emu) noexcept {
  for (TlsSharedLifecycleSlot& slot : g_tls_shared_lifecycle_slots) {
    if (slot.emu == emu && slot.depth > 0U) {
      --slot.depth;
      if (slot.depth == 0U) {
        slot.emu = nullptr;
      }
      return;
    }
  }
}

}  // namespace

Emulator::ScopedSharedLifecycleLock::ScopedSharedLifecycleLock(const Emulator& emu) : emu_(&emu) {
  if (emu.lifecycle_owner_thread_.load(std::memory_order_acquire) == std::this_thread::get_id()) {
    return;
  }
  if (TryIncrementExistingTlsSharedLock(&emu)) {
    counted_in_tls_ = true;
    return;
  }
  {
    std::unique_lock lk(emu.lifecycle_mutex_);
    emu.lifecycle_cv_.wait(lk, [&emu]() {
      return !emu.exclusive_active_ && (!emu.exclusive_draining_ || emu.active_runs_ > 0U);
    });
    ++emu.active_observers_;
  }
  owns_observer_slot_ = true;
  counted_in_tls_ = RecordFirstTlsSharedLock(&emu);
}

Emulator::ScopedSharedLifecycleLock::~ScopedSharedLifecycleLock() {
  if (counted_in_tls_ && emu_ != nullptr) {
    ReleaseTlsSharedLock(emu_);
  }
  if (owns_observer_slot_ && emu_ != nullptr) {
    bool should_notify = false;
    {
      std::scoped_lock lk(emu_->lifecycle_mutex_);
      if (emu_->active_observers_ > 0U) {
        --emu_->active_observers_;
      }
      should_notify = (emu_->active_observers_ == 0U && emu_->exclusive_draining_);
    }
    if (should_notify) {
      emu_->lifecycle_cv_.notify_all();
    }
  }
}

class Emulator::ExclusiveLifecycleLock {
 public:
  explicit ExclusiveLifecycleLock(const Emulator& emu) : emu_(emu) {
    std::unique_lock lk(emu_.lifecycle_mutex_);
    // Wait for any in-flight title run AND any active exclusive transition to finish FIRST,
    // without blocking observers/guest threads while `active_runs_ > 0U` ([P0-RT-03]).
    emu_.lifecycle_cv_.wait(lk, [&]() {
      return emu_.active_runs_ == 0U && !emu_.exclusive_active_ && !emu_.exclusive_draining_;
    });
    emu_.exclusive_draining_ = true;
    emu_.lifecycle_cv_.wait(lk, [&]() { return emu_.active_observers_ == 0U; });
    emu_.exclusive_draining_ = false;
    emu_.exclusive_active_ = true;
    emu_.lifecycle_owner_thread_.store(std::this_thread::get_id(), std::memory_order_release);
  }
  ~ExclusiveLifecycleLock() {
    {
      std::scoped_lock lk(emu_.lifecycle_mutex_);
      emu_.lifecycle_owner_thread_.store(std::thread::id{}, std::memory_order_release);
      emu_.exclusive_active_ = false;
    }
    emu_.lifecycle_cv_.notify_all();
  }
  ExclusiveLifecycleLock(const ExclusiveLifecycleLock&) = delete;
  ExclusiveLifecycleLock& operator=(const ExclusiveLifecycleLock&) = delete;

 private:
  const Emulator& emu_;
};

class Emulator::SharedLifecycleLock {
 public:
  explicit SharedLifecycleLock(const Emulator& emu) : inner_(emu) {}
  ~SharedLifecycleLock() = default;
  SharedLifecycleLock(const SharedLifecycleLock&) = delete;
  SharedLifecycleLock& operator=(const SharedLifecycleLock&) = delete;

 private:
  ScopedSharedLifecycleLock inner_;
};

class Emulator::ScopedRunGuard {
 public:
  explicit ScopedRunGuard(Emulator& emu) : emu_(emu) {
    std::unique_lock lk(emu_.lifecycle_mutex_);
    emu_.lifecycle_cv_.wait(lk,
                            [&]() { return !emu_.exclusive_active_ && !emu_.exclusive_draining_; });
    ++emu_.active_runs_;
    if (emu_.initialized_.load(std::memory_order_acquire) &&
        !emu_.shutdown_requested_.load(std::memory_order_acquire)) {
      emu_.lifecycle_state_.store(LifecycleState::kLoading, std::memory_order_release);
    }
  }
  ~ScopedRunGuard() {
    {
      std::scoped_lock lk(emu_.lifecycle_mutex_);
      if (emu_.active_runs_ > 0U) {
        --emu_.active_runs_;
      }
      if (emu_.active_runs_ == 0U && emu_.initialized_.load(std::memory_order_acquire) &&
          !emu_.shutdown_requested_.load(std::memory_order_acquire)) {
        emu_.lifecycle_state_.store(LifecycleState::kReady, std::memory_order_release);
      }
    }
    emu_.lifecycle_cv_.notify_all();
  }
  ScopedRunGuard(const ScopedRunGuard&) = delete;
  ScopedRunGuard& operator=(const ScopedRunGuard&) = delete;

 private:
  Emulator& emu_;
};

Emulator::Emulator() noexcept : host_telemetry_(base::QueryHostTelemetry()) {}

Emulator::~Emulator() {
  try {
    Shutdown();
  } catch (...) {
    std::fputs("Emulator::~Emulator caught unexpected exception during Shutdown()\n", stderr);
  }
}

bool Emulator::Initialize(const EmulatorConfig& config) {
  ExclusiveLifecycleLock lifecycle_lock(*this);
  return InitializeLocked(config);
}

bool Emulator::InitializeLocked(const EmulatorConfig& config) {
  XELLO_SIGNPOST_SCOPE(base::LogCategory::kRuntime, "emulator_initialize");

  if (initialized_.load(std::memory_order_acquire)) {
    ShutdownLocked();
  }

  shutdown_requested_.store(false, std::memory_order_release);
  config_ = config;
  title_launched_.store(false, std::memory_order_release);
  dlc_packages_found_.store(0U, std::memory_order_release);
  resolve_calls_since_enqueue_.store(0U, std::memory_order_relaxed);
  {
    std::scoped_lock disc_lock(disc_state_mutex_);
    active_disc_path_.clear();
  }
  patcher_.Clear();
  telemetry_.Reset();

  // Register Phase 8 Tier-2 AOT, Persistent Shader Archive, eDRAM/Readback, MetalFX/VRR/EDR,
  // APU, HID, Network, Runtime, and XAM license CVars so per-TitleID profiles apply cleanly.
  RegisterRuntimeCVars();
  cpu::a64::RegisterA64CVars();
  cpu::aot::RegisterAotCVars();
  memory::RegisterMemoryCVars();
  gpu::metal4::RegisterTextureCacheCVars();
  gpu::metal4::RegisterShaderCacheCVars();
  gpu::metal4::RegisterMetalFxCVars();
  gpu::metal4::RegisterEdramModeCVar();
  gpu::metal4::RegisterReadbackModeCVar();
  (void)apu::RegisterApuCVars();
  hid::EnsureHidCVarsRegistered();
  kernel::xam::RegisterXamLicenseMaskCVar();
  net::RegisterNetworkCVars();
  (void)ApplyHostTierDefaults(base::CVarRegistry::Instance(),
                              RecommendHostTierDefaults(&base::CVarRegistry::Instance()));
  ApplyClockScaleFromCVar();

  {
    const gpu::metal4::MetalFxCVarSettings fx_cvars = gpu::metal4::GetMetalFxCVarSettings();
    const auto res_scale =
        base::CVarRegistry::Instance().Get<std::int64_t>("gpu.resolution_scale").value_or(1);
    std::scoped_lock lock(presentation_mutex_);
    upscaler_mode_ = gpu::metal4::ParseUpscalerMode(fx_cvars.upscaler);
    frame_interpolation_enabled_ = fx_cvars.frame_interpolation;
    neural_optical_flow_enabled_ = fx_cvars.neural_optical_flow;
    hdr_edr_enabled_ = fx_cvars.hdr_edr;
    target_fps_ = (fx_cvars.target_fps <= 0) ? 0U : static_cast<std::uint32_t>(fx_cvars.target_fps);
    resolution_scale_ = static_cast<std::uint32_t>(std::clamp<std::int64_t>(res_scale, 1, 3));
    hdr_edr_active_ = false;
    layer_attached_ = false;
    max_edr_headroom_ = IsOnMainThread() ? gpu::metal4::QuerySystemMaxEdrHeadroom() : 1.0F;
    attached_metal_layer_ = nullptr;
  }
  presentation_sync_pending_.store(false, std::memory_order_release);

  // 1. Initialize 512 MiB UMA guest memory + 4 GiB VA layout.
  {
    auto next_mem = std::make_shared<memory::Memory>();
    std::scoped_lock sub_lock(subsystems_mutex_);
    memory_ = std::move(next_mem);
  }
  if (!memory_->Initialize(config_.memory_config)) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator failed to initialize Memory");
    ShutdownLocked();
    return false;
  }

  // 2. Initialize VirtualFileSystem.
  {
    auto next_vfs = std::make_shared<vfs::VirtualFileSystem>();
    std::scoped_lock sub_lock(subsystems_mutex_);
    vfs_ = std::move(next_vfs);
  }

  // 3. Initialize Tier-1 ARM64 Dynamic JIT backend with active A64ExceptionHandler.
  {
    auto next_a64 = std::make_shared<cpu::a64::A64Backend>();
    std::scoped_lock sub_lock(subsystems_mutex_);
    a64_backend_ = std::move(next_a64);
  }
  cpu::a64::A64BackendConfig a64_cfg{};
  a64_cfg.code_cache_size = ResolveJitCodeCacheBytesFromCVar();
  a64_cfg.install_exception_handler = true;
  a64_cfg.run_hir_passes_if_needed = true;
  a64_cfg.use_hardware_trap_instruction = false;
  if (!a64_backend_->Initialize(memory_.get(), a64_cfg)) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator failed to initialize A64Backend");
    ShutdownLocked();
    return false;
  }

  // 3b. Initialize Tier-2 Persistent Background AOT Cache (QOS_CLASS_UTILITY Efficiency cores).
  cpu::aot::AotCacheConfig aot_cfg = cpu::aot::AotCacheConfig::FromCVars();
  if (!config_.enable_aot_cache) {
    aot_cfg.enabled = false;
  }
  if (!config_.aot_cache_dir.empty()) {
    aot_cfg.cache_dir = config_.aot_cache_dir;
  }
  if (!aot_cache_.Initialize(a64_backend_.get(), aot_cfg)) {
    XELLO_LOG_WARN(base::LogCategory::kRuntime,
                   "Emulator failed to initialize AotCacheManager; continuing with Tier-1 JIT");
  }

  a64_backend_->SetTrapHandler([weak_mem = std::weak_ptr<memory::Memory>(memory_)](
                                   cpu::ppc::PPCContext* ctx, std::uint32_t trap_code) {
    HandleGuestPpcTrap(weak_mem, ctx, trap_code);
  });

  // 4. Initialize GPU, Audio, and Input backends (pure abstract interfaces).
  std::shared_ptr<gpu::IGraphicsSystem> next_gfx;
  if (config_.graphics_factory) {
    next_gfx = config_.graphics_factory();
  } else if (config_.gpu_backend == GpuBackendKind::kMetal4) {
    const auto caps = gpu::metal4::ProbeMetal4Capabilities();
    if (!caps.has_device) {
      XELLO_LOG_WARN(base::LogCategory::kRuntime,
                     "No Metal GPU device available in current environment; falling back to "
                     "NullGraphicsSystem");
      gpu::NullGraphicsConfig gpu_cfg{};
      gpu_cfg.enable_vblank_thread = config_.enable_vblank_thread;
      next_gfx = std::make_shared<gpu::NullGraphicsSystem>(gpu_cfg);
    } else {
      gpu::metal4::Metal4GraphicsConfig metal4_cfg{};
      metal4_cfg.enable_vblank_thread = config_.enable_vblank_thread;
      metal4_cfg.shader_cache_dir = config_.shader_cache_dir;
      auto& cvars = base::CVarRegistry::Instance();
      if (const auto cap_frame = cvars.Get<std::int64_t>("gpu.capture_frame");
          cap_frame.has_value() && *cap_frame >= 0) {
        metal4_cfg.capture_frame = static_cast<std::uint64_t>(*cap_frame);
      } else if (const auto legacy_cap = cvars.Get<std::int64_t>("telemetry.capture_frame");
                 legacy_cap.has_value() && *legacy_cap >= 0) {
        metal4_cfg.capture_frame = static_cast<std::uint64_t>(*legacy_cap);
      }
      if (const auto cap_out = cvars.Get<std::string>("gpu.capture_output");
          cap_out.has_value() && !cap_out->empty()) {
        metal4_cfg.capture_output_path = *cap_out;
      }
      next_gfx = std::make_shared<gpu::metal4::Metal4GraphicsSystem>(metal4_cfg);
    }
  } else {
    gpu::NullGraphicsConfig gpu_cfg{};
    gpu_cfg.enable_vblank_thread = config_.enable_vblank_thread;
    next_gfx = std::make_shared<gpu::NullGraphicsSystem>(gpu_cfg);
  }
  {
    std::scoped_lock sub_lock(subsystems_mutex_);
    graphics_system_ = std::move(next_gfx);
  }
  if (graphics_system_ == nullptr || !graphics_system_->Initialize(memory_.get())) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator failed to initialize IGraphicsSystem");
    ShutdownLocked();
    return false;
  }

  std::shared_ptr<apu::IAudioSystem> next_audio;
  if (config_.audio_factory) {
    next_audio = config_.audio_factory();
  } else if (config_.audio_backend == AudioBackendKind::kAuhal) {
    (void)apu::RegisterApuCVars();
    apu::AuhalAudioConfig auhal_cfg{};
    auhal_cfg.enable_pump_thread = config_.enable_audio_pump;
    next_audio = std::make_shared<apu::AuhalAudioSystem>(auhal_cfg);
  } else {
    apu::NullAudioConfig audio_cfg{};
    audio_cfg.enable_pump_thread = config_.enable_audio_pump;
    next_audio = std::make_shared<apu::NullAudioSystem>(audio_cfg);
  }
  {
    std::scoped_lock sub_lock(subsystems_mutex_);
    audio_system_ = std::move(next_audio);
  }
  if (audio_system_ == nullptr || !audio_system_->Initialize(memory_.get())) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator failed to initialize IAudioSystem");
    ShutdownLocked();
    return false;
  }

  std::shared_ptr<hid::IInputSystem> next_input;
  if (config_.input_factory) {
    next_input = config_.input_factory();
  } else if (config_.input_backend == InputBackendKind::kGameController) {
    hid::EnsureHidCVarsRegistered();
    const auto& cvars = base::CVarRegistry::Instance();
    const std::string hid_backend =
        ToLowerAscii(cvars.Get<std::string>("hid.backend").value_or("gamecontroller"));
    if (hid_backend == "null" || hid_backend == "none") {
      next_input = std::make_shared<hid::NullInputSystem>();
    } else {
      hid::MacInputConfig mac_input_cfg{};
      mac_input_cfg.gc_config.enable_guide_button_capture =
          cvars.Get<bool>("hid.guide_button_enabled").value_or(true);
      if (hid_backend == "keyboard") {
        mac_input_cfg.keyboard_enabled = true;
      }
      next_input = std::make_shared<hid::MacInputSystem>(mac_input_cfg);
    }
  } else {
    next_input = std::make_shared<hid::NullInputSystem>();
  }
  {
    std::scoped_lock sub_lock(subsystems_mutex_);
    input_system_ = std::move(next_input);
  }
  if (input_system_ == nullptr || !input_system_->Initialize()) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator failed to initialize IInputSystem");
    ShutdownLocked();
    return false;
  }

  std::shared_ptr<net::INetworkSystem> next_net;
  if (config_.network_factory) {
    next_net = config_.network_factory();
  } else {
    const net::NetworkCVarSettings net_cvars = net::GetNetworkCVarSettings();
    const net::NetworkMode net_mode = net::ParseNetworkMode(net_cvars.mode);
    if (config_.network_backend == NetworkBackendKind::kMac ||
        net_mode != net::NetworkMode::kOffline) {
      net::MacNetworkConfig mac_net_cfg{};
      mac_net_cfg.apply_cvar_overrides = true;
      mac_net_cfg.mode = net_mode;
      mac_net_cfg.system_link_port = net_cvars.system_link_port;
      mac_net_cfg.bonjour_enabled = net_cvars.bonjour_enabled;
      mac_net_cfg.rest_endpoint = net_cvars.rest_endpoint;
      next_net = std::make_shared<net::MacNetworkSystem>(mac_net_cfg);
    } else {
      next_net = std::make_shared<net::NullNetworkSystem>();
    }
  }
  {
    std::scoped_lock sub_lock(subsystems_mutex_);
    network_system_ = std::move(next_net);
  }
  if (network_system_ == nullptr || !network_system_->Initialize()) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator failed to initialize INetworkSystem");
    ShutdownLocked();
    return false;
  }

  // 5. Initialize KernelState (attaches HleThunkDispatcher + lazy ResolveAndCompileGuestFunction).
  {
    auto next_ks = std::make_shared<kernel::KernelState>();
    std::scoped_lock sub_lock(subsystems_mutex_);
    kernel_state_ = std::move(next_ks);
  }
  kernel::KernelConfig kcfg{};
  kcfg.memory = memory_.get();
  kcfg.vfs = vfs_.get();
  kcfg.a64_backend = a64_backend_.get();
  kcfg.graphics_system = graphics_system_.get();
  kcfg.audio_system = audio_system_.get();
  kcfg.input_system = input_system_.get();
  kcfg.network_system = network_system_.get();
  kcfg.register_default_metadata = true;
  kcfg.install_default_resolve_callback = true;
  if (!kernel_state_->Initialize(kcfg)) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator failed to initialize KernelState");
    ShutdownLocked();
    return false;
  }

  // Wrap lazy JIT resolution to feed Tier-2 AOT CFG profiling (zero lock contention on hot path).
  InstallAotResolveCallbackLocked(aot_cache_.IsInitialized() && aot_cache_.Stats().enabled);

  // 6. Register complete HLE export suites (xboxkrnl.exe, xam.xex, xbdm.xex).
  kernel::xboxkrnl::RegisterXboxkrnlExports(*kernel_state_);

  const kernel::xam::XamConfig xam_cfg = BuildXamConfig(config_);
  (void)kernel::xam::RegisterXamExports(*kernel_state_, xam_cfg);
  (void)kernel::xbdm::RegisterXbdmExports(*kernel_state_);

  if (const kernel::xam::XamState* xam_state = kernel::xam::FindXamState(*kernel_state_);
      xam_state != nullptr) {
    dlc_packages_found_.store(
        static_cast<std::uint32_t>(xam_state->content_manager().DiscoveredDlcCount()),
        std::memory_order_release);
  }

  // 7. Load optional load-time binary patches directory (*.patch.toml) + user overrides.
  if (!config_.patches_dir.empty()) {
    std::error_code ec;
    if (fs::is_directory(config_.patches_dir, ec)) {
      const PatchDirectoryLoadResult patch_load = patcher_.LoadDirectory(config_.patches_dir);
      if (!config_.patch_overrides_dir.empty()) {
        (void)patcher_.ApplyUserOverrides(config_.patch_overrides_dir);
      }
      XELLO_LOG_INFO(base::LogCategory::kRuntime, "Loaded {} patch(es) from {} file(s) in '{}'",
                     patch_load.patches_loaded, patch_load.files_loaded,
                     config_.patches_dir.string());
    }
  }

  initialized_.store(true, std::memory_order_release);
  lifecycle_state_.store(LifecycleState::kReady, std::memory_order_release);
  return true;
}

bool Emulator::ResetForTitleRelaunchLocked(std::vector<std::uint8_t> preserved_launch_data) {
  XELLO_SIGNPOST_SCOPE(base::LogCategory::kRuntime, "emulator_relaunch_reset");

  // Clear Title A's profile CVars before relaunching Title B so profiles never bleed across
  // @0x0257 XamLoaderLaunchTitleEx transitions while preserving kGlobalToml ([P0-RT-01]).
  (void)base::CVarRegistry::Instance().ClearLayer(base::CVarSource::kProfileToml);
  ApplyClockScaleFromCVar();

  // Tear down guest threads, JIT/AOT, kernel, and guest RAM while keeping VFS mounts,
  // IInputSystem, and the owning IGraphicsSystem / IAudioSystem instances alive in-place.
  if (kernel_state_ != nullptr) {
    const std::uint32_t exit_code =
        kernel_state_->IsTitleTerminationRequested() ? kernel_state_->title_exit_code() : 0U;
    kernel_state_->RequestTitleTermination(exit_code);
    kernel_state_->timer_wheel().Shutdown();
    // Stop async I/O and XAM worker pools BEFORE joining guest threads so overlapped I/O
    // completions and XAM tasks never touch guest stack allocations being torn down.
    kernel_state_->ShutdownAsyncIoWorker();
    kernel::xam::StopXamTasks(*kernel_state_);
    DrainAndJoinGuestThreads(*kernel_state_, exit_code);
    kernel_state_->dpc_dispatcher().Shutdown();
    kernel_state_->ShutdownAsyncIoWorker();
    kernel::xam::StopXamTasks(*kernel_state_);
    DrainAndJoinGuestThreads(*kernel_state_, exit_code);
  }

  // Release any guest System Link sockets/ports (e.g. UDP 3074) across multi-XEX relaunches
  // ([P1-NET-02]) and silence rumble + drain stale keystrokes on HID ([P2-HID-04]).
  if (network_system_ != nullptr) {
    (void)network_system_->XNetCleanup();
  }
  if (input_system_ != nullptr) {
    constexpr hid::XInputVibration k_zero_vib{.left_motor_speed = 0U, .right_motor_speed = 0U};
    for (std::uint32_t slot = 0U; slot < hid::max_input_users; ++slot) {
      (void)input_system_->SetState(slot, k_zero_vib);
    }
    hid::XInputKeystroke discarded{};
    for (std::size_t drained = 0U; drained < 256U; ++drained) {
      if (input_system_->GetKeystroke(hid::user_index_any, 0U, &discarded) !=
          hid::InputResult::kSuccess) {
        break;
      }
    }
    if (auto* mac_input = dynamic_cast<hid::MacInputSystem*>(input_system_.get());
        mac_input != nullptr) {
      mac_input->ResetKeyboardState();
    }
  }

  if (audio_system_ != nullptr) {
    audio_system_->Shutdown();
    if (kernel_state_ != nullptr) {
      kernel_state_->SetAudioSystem(nullptr);
    }
  }

  if (graphics_system_ != nullptr) {
    (void)graphics_system_->FlushShaderArchiveSync();
    graphics_system_->SetActiveTitleId(0U);
    graphics_system_->Shutdown();
    if (kernel_state_ != nullptr) {
      kernel_state_->SetGraphicsSystem(nullptr);
    }
  }

  if (kernel_state_ != nullptr) {
    kernel_state_->AttachA64Backend(nullptr, /*install_resolve_callback=*/false);
    kernel_state_->SetInputSystem(nullptr);
    kernel_state_->SetNetworkSystem(nullptr);
  }
  if (a64_backend_ != nullptr && a64_backend_->IsInitialized()) {
    a64_backend_->SetResolveCallback({});
    a64_backend_->SetExternCallHandler({});
    a64_backend_->SetTrapHandler({});
  }
  {
    std::scoped_lock aot_lock(aot_session_mutex_);
    aot_cache_.Shutdown();
  }
  {
    std::shared_ptr<cpu::a64::A64Backend> old_a64;
    {
      std::scoped_lock sub_lock(subsystems_mutex_);
      old_a64 = std::move(a64_backend_);
    }
    if (old_a64 != nullptr) {
      std::scoped_lock inv_lock(code_invalidation_mutex_);
      old_a64->Shutdown();
    }
  }

  {
    std::shared_ptr<kernel::KernelState> old_ks;
    {
      std::scoped_lock sub_lock(subsystems_mutex_);
      old_ks = std::move(kernel_state_);
    }
    if (old_ks != nullptr) {
      kernel::xam::ShutdownXam(*old_ks);
      old_ks->Shutdown();
      kernel::xboxkrnl::ShutdownXboxkrnlExports(*old_ks);
    }
  }

  {
    std::shared_ptr<memory::Memory> old_mem;
    {
      std::scoped_lock sub_lock(subsystems_mutex_);
      old_mem = std::move(memory_);
    }
    if (old_mem != nullptr) {
      old_mem->Shutdown();
    }
  }

  resolve_calls_since_enqueue_.store(0U, std::memory_order_relaxed);
  telemetry_.Reset();

  // Re-initialize guest RAM, Tier-1 JIT, Tier-2 AOT, GPU/Audio on new UMA backing, and KernelState.
  {
    auto next_mem = std::make_shared<memory::Memory>();
    std::scoped_lock sub_lock(subsystems_mutex_);
    memory_ = std::move(next_mem);
  }
  if (!memory_->Initialize(config_.memory_config)) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator relaunch failed to re-init Memory");
    return false;
  }

  {
    auto next_a64 = std::make_shared<cpu::a64::A64Backend>();
    std::scoped_lock sub_lock(subsystems_mutex_);
    a64_backend_ = std::move(next_a64);
  }
  cpu::a64::A64BackendConfig a64_cfg{};
  a64_cfg.code_cache_size = ResolveJitCodeCacheBytesFromCVar();
  a64_cfg.install_exception_handler = true;
  a64_cfg.run_hir_passes_if_needed = true;
  a64_cfg.use_hardware_trap_instruction = false;
  if (!a64_backend_->Initialize(memory_.get(), a64_cfg)) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator relaunch failed to re-init A64Backend");
    return false;
  }

  cpu::aot::AotCacheConfig aot_cfg = cpu::aot::AotCacheConfig::FromCVars();
  if (!config_.enable_aot_cache) {
    aot_cfg.enabled = false;
  }
  if (!config_.aot_cache_dir.empty()) {
    aot_cfg.cache_dir = config_.aot_cache_dir;
  }
  if (!aot_cache_.Initialize(a64_backend_.get(), aot_cfg)) {
    XELLO_LOG_WARN(base::LogCategory::kRuntime,
                   "Emulator relaunch failed to re-init AotCacheManager; continuing with JIT");
  }

  a64_backend_->SetTrapHandler([weak_mem = std::weak_ptr<memory::Memory>(memory_)](
                                   cpu::ppc::PPCContext* ctx, std::uint32_t trap_code) {
    HandleGuestPpcTrap(weak_mem, ctx, trap_code);
  });

  if (graphics_system_ == nullptr || !graphics_system_->Initialize(memory_.get())) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime,
                    "Emulator relaunch failed to re-init IGraphicsSystem");
    return false;
  }
  void* saved_layer = nullptr;
  bool hdr_edr = true;
  std::uint32_t target_fps = 120U;
  {
    std::scoped_lock lock(presentation_mutex_);
    saved_layer = attached_metal_layer_;
    hdr_edr = hdr_edr_enabled_;
    target_fps = target_fps_;
  }
  if (saved_layer != nullptr) {
    if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
        metal4 != nullptr) {
      if (IsOnMainThread()) {
        metal4->SetHdrEdrEnabled(hdr_edr);
        metal4->SetTargetFps(target_fps);
        const bool ok = metal4->AttachPresentationLayer(saved_layer);
        std::scoped_lock lock(presentation_mutex_);
        layer_attached_ = ok && metal4->HasAttachedPresentationLayer();
      } else {
        // Off-main relaunch: NEVER invoke AttachPresentationLayer (or dispatch_sync(main)) while
        // holding ExclusiveLifecycleLock; PostProfileAppliedCallback re-attaches async on main.
        {
          std::scoped_lock lock(presentation_mutex_);
          layer_attached_ = false;
        }
        presentation_sync_pending_.store(true, std::memory_order_release);
      }
    }
  }

  if (audio_system_ == nullptr || !audio_system_->Initialize(memory_.get())) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime,
                    "Emulator relaunch failed to re-init IAudioSystem");
    return false;
  }

  {
    auto next_ks = std::make_shared<kernel::KernelState>();
    std::scoped_lock sub_lock(subsystems_mutex_);
    kernel_state_ = std::move(next_ks);
  }
  kernel::KernelConfig kcfg{};
  kcfg.memory = memory_.get();
  kcfg.vfs = vfs_.get();
  kcfg.a64_backend = a64_backend_.get();
  kcfg.graphics_system = graphics_system_.get();
  kcfg.audio_system = audio_system_.get();
  kcfg.input_system = input_system_.get();
  kcfg.network_system = network_system_.get();
  kcfg.register_default_metadata = true;
  kcfg.install_default_resolve_callback = true;
  if (!kernel_state_->Initialize(kcfg)) {
    XELLO_LOG_ERROR(base::LogCategory::kRuntime, "Emulator relaunch failed to re-init KernelState");
    return false;
  }

  InstallAotResolveCallbackLocked(aot_cache_.IsInitialized() && aot_cache_.Stats().enabled);

  kernel::xboxkrnl::RegisterXboxkrnlExports(*kernel_state_);
  const kernel::xam::XamConfig xam_cfg = BuildXamConfig(config_);
  (void)kernel::xam::RegisterXamExports(*kernel_state_, xam_cfg);
  (void)kernel::xbdm::RegisterXbdmExports(*kernel_state_);

  if (!preserved_launch_data.empty()) {
    kernel::xam::GetXamState(*kernel_state_).SetLaunchData(std::move(preserved_launch_data));
  }
  if (const kernel::xam::XamState* xam_state = kernel::xam::FindXamState(*kernel_state_);
      xam_state != nullptr) {
    (void)xam_state->content_manager().ScanDiscEmbeddedContent();
    dlc_packages_found_.store(
        static_cast<std::uint32_t>(xam_state->content_manager().DiscoveredDlcCount()),
        std::memory_order_release);
  }
  return true;
}

BootReport Emulator::ContinueTitleRelaunchLoop(BootReport report,
                                               std::chrono::steady_clock::time_point t_start,
                                               std::uint32_t total_timeout_ms) {
  constexpr std::uint32_t k_max_title_relaunches = 4U;

  for (std::uint32_t relaunch = 0U; relaunch < k_max_title_relaunches; ++relaunch) {
    if (shutdown_requested_.load(std::memory_order_acquire) || report.crashed ||
        report.stop_reason != "title_terminated") {
      break;
    }

    kernel::xam::LaunchTitleRequest launch_req{};
    std::vector<std::uint8_t> preserved_launch_data;
    {
      SharedLifecycleLock check_lock(*this);
      if (!initialized_.load(std::memory_order_acquire) || kernel_state_ == nullptr) {
        break;
      }
      if (kernel::xam::XamState* xam = kernel::xam::FindXamState(*kernel_state_); xam != nullptr) {
        launch_req = xam->GetLaunchTitleRequest();
        if (!launch_req.requested) {
          break;
        }
        preserved_launch_data = xam->GetLaunchData();
        xam->ClearLaunchTitleRequest();
      } else {
        break;
      }
    }

    std::uint32_t remaining_timeout_ms = 0U;
    if (total_timeout_ms > 0U) {
      const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now() - t_start)
                                  .count();
      if (std::cmp_greater_equal(elapsed_ms, total_timeout_ms)) {
        break;
      }
      remaining_timeout_ms =
          static_cast<std::uint32_t>(static_cast<std::int64_t>(total_timeout_ms) - elapsed_ms);
    }

    std::string next_xex_vfs_path;
    std::string next_package_format = report.package_format;
    {
      ExclusiveLifecycleLock excl_lock(*this);
      if (!initialized_.load(std::memory_order_acquire) ||
          shutdown_requested_.load(std::memory_order_acquire) || vfs_ == nullptr) {
        break;
      }

      if (launch_req.is_content_package) {
        std::shared_ptr<vfs::VfsEntry> pkg_entry = vfs_->ResolvePathShared(launch_req.mount_path);
        if (!pkg_entry || pkg_entry->is_directory()) {
          XELLO_LOG_WARN(base::LogCategory::kRuntime,
                         "Title relaunch content package '{}' not found in VFS",
                         launch_req.mount_path);
          break;
        }

        const std::string dev_mount = R"(\Device\ContentLaunch)" + std::to_string(relaunch + 1U);
        auto stfs_dev = std::make_unique<vfs::StfsContainerDevice>(
            dev_mount, vfs::MakeVfsEntryStfsBackingReader(std::move(pkg_entry)));
        const vfs::VfsStatus mount_st = vfs_->MountDevice(std::move(stfs_dev));
        if (mount_st != vfs::VfsStatus::kSuccess) {
          XELLO_LOG_WARN(base::LogCategory::kRuntime,
                         "Failed to mount relaunch STFS package '{}' ({})", launch_req.mount_path,
                         vfs::ToString(mount_st));
          break;
        }

        const vfs::VfsDevice* mounted_dev = vfs_->FindDevice(dev_mount);
        if (mounted_dev != nullptr) {
          next_package_format = std::string(mounted_dev->FormatName());
        }
        (void)vfs_->RegisterSymbolicLink("game:", dev_mount);
        (void)vfs_->RegisterSymbolicLink("d:", dev_mount);
        if (vfs_->FindDevice(vfs::kCdromDevicePath) != nullptr) {
          (void)vfs_->RegisterSymbolicLink("disc:", vfs::kCdromDevicePath);
        }

        std::string candidate = launch_req.target_path;
        if (!candidate.empty()) {
          if (candidate.find(':') == std::string::npos && candidate[0] != '\\' &&
              candidate[0] != '/') {
            candidate.insert(0U, "game:\\");
          }
          if (vfs_->ResolvePath(candidate) != nullptr) {
            next_xex_vfs_path = std::move(candidate);
          }
        }
        if (next_xex_vfs_path.empty()) {
          next_xex_vfs_path = FindPrimaryXexVfsPath(*vfs_, mounted_dev);
        }
      } else {
        if (launch_req.target_path.empty()) {
          // Empty target path signals clean return to dashboard.
          break;
        }
        std::string candidate = launch_req.target_path;
        if (vfs_->ResolvePath(candidate) == nullptr && candidate.find(':') == std::string::npos &&
            candidate[0] != '\\' && candidate[0] != '/') {
          candidate.insert(0U, "game:\\");
        }
        if (vfs_->ResolvePath(candidate) == nullptr) {
          break;
        }
        next_xex_vfs_path = std::move(candidate);
      }

      if (next_xex_vfs_path.empty()) {
        XELLO_LOG_WARN(
            base::LogCategory::kRuntime, "Title relaunch found no launchable XEX inside '{}'",
            launch_req.mount_path.empty() ? launch_req.target_path : launch_req.mount_path);
        break;
      }

      if (!ResetForTitleRelaunchLocked(std::move(preserved_launch_data))) {
        report.stop_reason = "relaunch_reset_failed";
        break;
      }
    }

    ScopedRunGuard run_guard(*this);
    if (!initialized_.load(std::memory_order_acquire) ||
        shutdown_requested_.load(std::memory_order_acquire)) {
      break;
    }

    const std::uint32_t probed_relaunch_tid = ProbeXex2TitleIdFromVfs(*vfs_, next_xex_vfs_path);
    std::uint32_t pre_mounted_tu_tid = 0U;
    if (probed_relaunch_tid != 0U) {
      (void)MountPreLoadTitleUpdates(kernel_state_.get(), probed_relaunch_tid, dlc_packages_found_);
      pre_mounted_tu_tid = probed_relaunch_tid;
    }

    kernel::XexKeyRing key_ring;
    (void)key_ring.LoadFromDefaultLocations(config_.retail_key_hex);
    kernel::XexLoadResult load_res{};
    kernel::XexModule* next_mod = kernel_state_->module_manager().LoadModuleFromVfs(
        next_xex_vfs_path, *vfs_, key_ring, &load_res);
    if (next_mod == nullptr || !load_res.ok() || !next_mod->is_loaded()) {
      XELLO_LOG_WARN(base::LogCategory::kRuntime, "Title relaunch failed to load '{}': {} ({})",
                     next_xex_vfs_path, kernel::ToString(load_res.status), load_res.error_detail);
      report.stop_reason =
          "relaunch_xex_load_failed:" + std::string(kernel::ToString(load_res.status));
      break;
    }

    XELLO_LOG_INFO(base::LogCategory::kRuntime,
                   "Relaunched title '{}' (TitleID={:08X}, MediaID={:08X}, Entry=0x{:08X})",
                   next_xex_vfs_path, next_mod->title_id(), next_mod->media_id(),
                   next_mod->entry_point());
    report = ExecuteLoadedTitle(next_mod, report.title_path, std::move(next_package_format),
                                remaining_timeout_ms, pre_mounted_tu_tid);
  }

  report.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
  return report;
}

void Emulator::Shutdown() {
  // Signal any in-flight ExecuteLoadedTitle() poll loop AND wake waiting guest threads BEFORE
  // waiting in ExclusiveLifecycleLock so concurrent Shutdown() drains promptly with zero deadlock
  // even while guest threads call InvalidateGuestCodeRange/CaptureTelemetry ([P0-RT-03]).
  shutdown_requested_.store(true, std::memory_order_release);
  if (const auto ks = kernel_state_shared(); ks != nullptr) {
    ks->RequestTitleTermination(0U);
  }
  ExclusiveLifecycleLock lifecycle_lock(*this);
  lifecycle_state_.store(LifecycleState::kStopping, std::memory_order_release);
  ShutdownLocked();
  lifecycle_state_.store(LifecycleState::kIdle, std::memory_order_release);
}

void Emulator::ShutdownLocked() {
  XELLO_SIGNPOST_SCOPE(base::LogCategory::kRuntime, "emulator_shutdown");

  const bool has_any_subsystem = initialized_.load(std::memory_order_acquire) ||
                                 kernel_state_ != nullptr || audio_system_ != nullptr ||
                                 graphics_system_ != nullptr || input_system_ != nullptr ||
                                 network_system_ != nullptr || aot_cache_.IsInitialized() ||
                                 a64_backend_ != nullptr || vfs_ != nullptr || memory_ != nullptr;
  if (!has_any_subsystem) {
    return;
  }

  initialized_.store(false, std::memory_order_release);

  const auto query_fp_mib = []() noexcept -> std::uint64_t {
    task_vm_info_data_t vm_info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (::task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm_info),
                    &count) == KERN_SUCCESS) {
      return static_cast<std::uint64_t>(vm_info.phys_footprint) / (1024ULL * 1024ULL);
    }
    return 0ULL;
  };
  const std::uint64_t fp_entry = query_fp_mib();

  // Deterministic strict reverse-dependency teardown guaranteeing 0 UAFs and 0 leaked threads:
  // (1) Request title termination, stop timers, drain async I/O + XAM workers BEFORE joining
  //     guest threads (so overlapped I/O never touches guest stacks being unmapped), drain/join
  //     ALL guest threads (loop until GetAllThreads() is empty), and stop DPC delivery.
  if (kernel_state_ != nullptr) {
    const std::uint32_t exit_code =
        kernel_state_->IsTitleTerminationRequested() ? kernel_state_->title_exit_code() : 0U;
    kernel_state_->RequestTitleTermination(exit_code);
    kernel_state_->timer_wheel().Shutdown();
    kernel_state_->ShutdownAsyncIoWorker();
    kernel::xam::StopXamTasks(*kernel_state_);
    DrainAndJoinGuestThreads(*kernel_state_, exit_code);
    kernel_state_->dpc_dispatcher().Shutdown();
    kernel_state_->ShutdownAsyncIoWorker();
    kernel::xam::StopXamTasks(*kernel_state_);
    // Re-drain in case a final in-flight DPC/task spawned a guest thread before shutdown completed.
    DrainAndJoinGuestThreads(*kernel_state_, exit_code);
  }
  const std::uint64_t fp_after_threads = query_fp_mib();

  // (2) Shut down Audio and Graphics (draining AUHAL/XAudio2 pump & VBlank/DisplayLink/present
  //     callbacks) BEFORE KernelState and Memory are destroyed.
  {
    std::shared_ptr<apu::IAudioSystem> old_audio;
    {
      std::scoped_lock sub_lock(subsystems_mutex_);
      old_audio = std::move(audio_system_);
    }
    if (old_audio != nullptr) {
      old_audio->Shutdown();
      if (kernel_state_ != nullptr) {
        kernel_state_->SetAudioSystem(nullptr);
      }
    }
  }
  const std::uint64_t fp_after_audio = query_fp_mib();

  {
    std::shared_ptr<gpu::IGraphicsSystem> old_gfx;
    {
      std::scoped_lock sub_lock(subsystems_mutex_);
      old_gfx = std::move(graphics_system_);
    }
    if (old_gfx != nullptr) {
      (void)old_gfx->FlushShaderArchiveSync();
      old_gfx->SetActiveTitleId(0U);
      old_gfx->Shutdown();
      if (kernel_state_ != nullptr) {
        kernel_state_->SetGraphicsSystem(nullptr);
      }
    }
  }
  const std::uint64_t fp_after_gfx = query_fp_mib();

  // (3) Shut down Tier-2 AOT cache (joins Efficiency-core worker & flushes .xlaot) and Tier-1
  //     A64Backend before KernelState and Memory are destroyed.
  if (kernel_state_ != nullptr) {
    kernel_state_->AttachA64Backend(nullptr, /*install_resolve_callback=*/false);
  }
  if (a64_backend_ != nullptr && a64_backend_->IsInitialized()) {
    a64_backend_->SetResolveCallback({});
    a64_backend_->SetExternCallHandler({});
    a64_backend_->SetTrapHandler({});
  }
  {
    std::scoped_lock aot_lock(aot_session_mutex_);
    aot_cache_.Shutdown();
  }
  const std::uint64_t fp_after_aot = query_fp_mib();
  {
    std::shared_ptr<cpu::a64::A64Backend> old_a64;
    {
      std::scoped_lock sub_lock(subsystems_mutex_);
      old_a64 = std::move(a64_backend_);
    }
    if (old_a64 != nullptr) {
      std::scoped_lock inv_lock(code_invalidation_mutex_);
      old_a64->Shutdown();
    }
  }
  const std::uint64_t fp_after_a64 = query_fp_mib();

  // (4) Shut down Input and Network backends before KernelState and Memory.
  {
    std::shared_ptr<hid::IInputSystem> old_input;
    {
      std::scoped_lock sub_lock(subsystems_mutex_);
      old_input = std::move(input_system_);
    }
    if (old_input != nullptr) {
      old_input->Shutdown();
      if (kernel_state_ != nullptr) {
        kernel_state_->SetInputSystem(nullptr);
      }
    }
  }

  {
    std::shared_ptr<net::INetworkSystem> old_net;
    {
      std::scoped_lock sub_lock(subsystems_mutex_);
      old_net = std::move(network_system_);
    }
    if (old_net != nullptr) {
      old_net->Shutdown();
      if (kernel_state_ != nullptr) {
        kernel_state_->SetNetworkSystem(nullptr);
      }
    }
  }

  // (5) Tear down XAM -> KernelState -> xboxkrnl -> VFS -> Memory last.
  {
    std::shared_ptr<kernel::KernelState> old_ks;
    {
      std::scoped_lock sub_lock(subsystems_mutex_);
      old_ks = std::move(kernel_state_);
    }
    if (old_ks != nullptr) {
      kernel::xam::ShutdownXam(*old_ks);
      old_ks->Shutdown();
      kernel::xboxkrnl::ShutdownXboxkrnlExports(*old_ks);
    }
  }
  const std::uint64_t fp_after_kernel = query_fp_mib();

  {
    std::shared_ptr<vfs::VirtualFileSystem> old_vfs;
    {
      std::scoped_lock sub_lock(subsystems_mutex_);
      old_vfs = std::move(vfs_);
    }
  }
  const std::uint64_t fp_after_vfs = query_fp_mib();

  {
    std::shared_ptr<memory::Memory> old_mem;
    {
      std::scoped_lock sub_lock(subsystems_mutex_);
      old_mem = std::move(memory_);
    }
    if (old_mem != nullptr) {
      old_mem->Shutdown();
    }
  }
  const std::uint64_t fp_after_mem = query_fp_mib();
  XELLO_LOG_INFO(base::LogCategory::kRuntime,
                 "Emulator::Shutdown phys_footprint MiB: entry={} threads={} audio={} gfx={} "
                 "aot={} a64={} kernel={} vfs={} mem={}",
                 fp_entry, fp_after_threads, fp_after_audio, fp_after_gfx, fp_after_aot,
                 fp_after_a64, fp_after_kernel, fp_after_vfs, fp_after_mem);

  {
    std::scoped_lock lock(presentation_mutex_);
    layer_attached_ = false;
    hdr_edr_active_ = false;
    attached_metal_layer_ = nullptr;
  }
  presentation_sync_pending_.store(false, std::memory_order_release);

  // Clear any active per-title profile CVars while preserving kGlobalToml ([P0-RT-01]).
  (void)base::CVarRegistry::Instance().ClearLayer(base::CVarSource::kProfileToml);
  ApplyClockScaleFromCVar();

  patcher_.Clear();
  {
    std::scoped_lock disc_lock(disc_state_mutex_);
    active_disc_path_.clear();
  }
  dlc_packages_found_.store(0U, std::memory_order_release);
  title_launched_.store(false, std::memory_order_release);
}

void Emulator::RegisterUnresolvedImportStubs() {
  if (kernel_state_ == nullptr) {
    return;
  }

  bool added_stub = false;
  kernel::ModuleManager& mod_mgr = kernel_state_->module_manager();
  kernel::HleThunkDispatcher& disp = kernel_state_->hle_dispatcher();

  for (const auto& mod : mod_mgr.modules()) {
    for (const kernel::XexImportEntry& imp : mod->imports()) {
      if (imp.resolved && (!imp.is_variable || imp.resolved_target_addr != 0U)) {
        continue;
      }
      if (!imp.is_variable) {
        (void)disp.RegisterHandler(imp.library_name, imp.ordinal, {}, nullptr);
        added_stub = true;
      } else {
        const std::uint32_t dummy_addr = kernel_state_->AllocateKernelMemory(64U, 16U);
        if (dummy_addr != 0U) {
          (void)disp.RegisterVariable(imp.library_name, imp.ordinal,
                                      "unimpl_var_" + std::to_string(imp.ordinal), dummy_addr);
          added_stub = true;
        }
      }
    }
  }

  if (added_stub) {
    kernel::XexKeyRing key_ring;
    (void)key_ring.LoadFromDefaultLocations(config_.retail_key_hex);
    for (const auto& mod : mod_mgr.modules()) {
      (void)mod_mgr.ResolveImports(*mod, vfs_.get(), &key_ring);
    }
  }
}

void Emulator::UpdateLoadedImageKernelVariables(const kernel::XexModule& mod) {
  if (kernel_state_ == nullptr || memory_ == nullptr || !memory_->IsInitialized()) {
    return;
  }

  const kernel::ExportResolver& resolver = kernel_state_->export_resolver();
  const std::string image_name = mod.name().empty() ? std::string("default.xex") : mod.name();
  std::string device_root = std::string(vfs::kCdromDevicePath);
  if (vfs_ != nullptr) {
    const std::string resolved_game = vfs_->ResolveSymbolicLinks("game:");
    if (!resolved_game.empty() && resolved_game[0] == '\\') {
      device_root = resolved_game;
    }
  }
  const std::string full_device_path = device_root + "\\" + image_name;

  if (const kernel::ExportEntry* entry = resolver.FindExport("xboxkrnl.exe", 0x01AFU);
      entry != nullptr && entry->guest_address != 0U) {
    (void)kernel::WriteGuestString(*memory_, entry->guest_address, full_device_path, 256U);
  }
  if (const kernel::ExportEntry* entry = resolver.FindExport("xboxkrnl.exe", 0x01AEU);
      entry != nullptr && entry->guest_address != 0U) {
    (void)kernel::WriteGuestString(*memory_, entry->guest_address, image_name, 512U);
  }
}

BootReport Emulator::LaunchTitle(const std::filesystem::path& path, std::uint32_t run_timeout_ms) {
  return LaunchTitle(path, std::string_view{}, run_timeout_ms);
}

BootReport Emulator::LaunchTitle(const std::filesystem::path& path,
                                 std::string_view xex_relative_path, std::uint32_t run_timeout_ms) {
  XELLO_SIGNPOST_SCOPE(base::LogCategory::kRuntime, "emulator_launch_title");

  BootReport report{};
  report.title_path = path.string();

  const std::string normalized_rel = NormalizeRelativeXexPath(xex_relative_path);
  if (!xex_relative_path.empty() && normalized_rel.empty() &&
      HasNonWhitespaceChars(xex_relative_path)) {
    report.stop_reason = "invalid_xex_path";
    return report;
  }

  bool expected_running = false;
  if (!launch_in_progress_.compare_exchange_strong(expected_running, true,
                                                   std::memory_order_acq_rel)) {
    report.stop_reason = "launch_already_in_progress";
    return report;
  }
  struct LaunchInProgressGuard {
    std::atomic<bool>& flag;
    ~LaunchInProgressGuard() { flag.store(false, std::memory_order_release); }
  } launch_guard{launch_in_progress_};

  // Lifecycle transition: acquire exclusive lock to clear any prior title's kProfileToml layer
  // (preserving kGlobalToml, [P0-RT-01]) and, if a prior title ran on this Emulator instance,
  // cleanly reinitialize all subsystems without self-deadlocking.
  {
    ExclusiveLifecycleLock excl_lock(*this);
    report.dlc_packages_found = dlc_packages_found_.load(std::memory_order_acquire);
    if (!initialized_.load(std::memory_order_acquire) ||
        shutdown_requested_.load(std::memory_order_acquire)) {
      report.stop_reason = "emulator_not_initialized";
      return report;
    }

    (void)base::CVarRegistry::Instance().ClearLayer(base::CVarSource::kProfileToml);
    ApplyClockScaleFromCVar();

    if (title_launched_.load(std::memory_order_acquire)) {
      const EmulatorConfig saved_cfg = config_;
      if (!InitializeLocked(saved_cfg)) {
        report.stop_reason = "reinitialize_failed";
        return report;
      }
      report.dlc_packages_found = dlc_packages_found_.load(std::memory_order_acquire);
    }
  }

  const auto launch_start = std::chrono::steady_clock::now();

  // Track active run without holding lifecycle_mutex_ across ExecuteLoadedTitle or
  // DrainAndJoinGuestThreads ([P0-RT-03]), eliminating writer-preferring shared_mutex deadlocks.
  {
    ScopedRunGuard run_guard(*this);
    if (!initialized_.load(std::memory_order_acquire) ||
        shutdown_requested_.load(std::memory_order_acquire)) {
      report.stop_reason = "emulator_not_initialized";
      return report;
    }

    std::error_code ec;
    if (!fs::exists(path, ec)) {
      report.stop_reason = "path_not_found";
      return report;
    }

    kernel::XexKeyRing key_ring;
    (void)key_ring.LoadFromDefaultLocations(config_.retail_key_hex);

    kernel::XexLoadResult load_res{};
    kernel::XexModule* primary_mod = nullptr;
    std::string package_format;
    std::uint32_t pre_mounted_tu_title_id = 0U;

    const bool is_direct_xex =
        fs::is_regular_file(path, ec) && ToLowerAscii(path.extension().string()) == ".xex";

    if (is_direct_xex) {
      if (!normalized_rel.empty() &&
          ToLowerAscii(normalized_rel) != ToLowerAscii(path.filename().string())) {
        report.package_format = "xex2";
        report.stop_reason = "xex_not_found";
        return report;
      }
      package_format = "xex2";
      bool mounted_parent = false;
      if (path.has_parent_path() && vfs_->ResolvePath(R"(game:\)") == nullptr) {
        const vfs::AutoMountResult parent_mount = vfs_->AutoMountPackage(
            path.parent_path(), vfs::kCdromDevicePath, /*host_dir_read_only=*/true);
        if (parent_mount.status == vfs::VfsStatus::kSuccess) {
          mounted_parent = true;
          (void)vfs_->RegisterSymbolicLink("disc:", vfs::kCdromDevicePath);
          std::scoped_lock disc_lock(disc_state_mutex_);
          active_disc_path_ = path.parent_path().string();
        }
      }
      const std::uint32_t probed_tid = ProbeXex2TitleIdFromHostFile(path);
      std::size_t tu_mounted = 0U;
      if (probed_tid != 0U) {
        tu_mounted = MountPreLoadTitleUpdates(kernel_state_.get(), probed_tid, dlc_packages_found_);
        pre_mounted_tu_title_id = probed_tid;
      }
      const std::string direct_vfs_path = "game:\\" + path.filename().string();
      if (mounted_parent && tu_mounted > 0U && vfs_->ResolvePath(direct_vfs_path) != nullptr) {
        primary_mod = kernel_state_->module_manager().LoadModuleFromVfs(direct_vfs_path, *vfs_,
                                                                        key_ring, &load_res);
      } else {
        primary_mod =
            kernel_state_->module_manager().LoadModuleFromHostFile(path, key_ring, &load_res);
      }
    } else {
      const vfs::AutoMountResult mount =
          vfs_->AutoMountPackage(path, vfs::kCdromDevicePath, /*host_dir_read_only=*/true);
      if (mount.status != vfs::VfsStatus::kSuccess || mount.device == nullptr) {
        report.stop_reason = "mount_failed:" + std::string(vfs::ToString(mount.status));
        return report;
      }
      (void)vfs_->RegisterSymbolicLink("disc:", vfs::kCdromDevicePath);
      {
        std::scoped_lock disc_lock(disc_state_mutex_);
        active_disc_path_ = path.string();
      }
      package_format = mount.format_name;
      std::string xex_vfs_path;
      if (!normalized_rel.empty()) {
        xex_vfs_path = BuildGameVfsPath(normalized_rel);
        const vfs::VfsEntry* target_entry = vfs_->ResolvePath(xex_vfs_path);
        if (target_entry == nullptr || target_entry->is_directory()) {
          report.package_format = package_format;
          report.stop_reason = "xex_not_found";
          return report;
        }
      } else {
        xex_vfs_path = FindPrimaryXexVfsPath(*vfs_, mount.device);
        if (xex_vfs_path.empty()) {
          report.package_format = package_format;
          report.stop_reason = "no_primary_xex_found";
          return report;
        }
      }

      // [P0-RT-04]: Probe TitleID from the unencrypted XEX2 header (falling back to STFS/SVOD
      // metadata) and mount installed 0x000B0000 Title Update overlays onto `game:` BEFORE
      // loading `primary_mod`, so TU `default.xex` / `default.xexp` patches apply on load!
      std::uint32_t probed_tid = ProbeXex2TitleIdFromVfs(*vfs_, xex_vfs_path);
      if (probed_tid == 0U) {
        if (const auto* stfs = dynamic_cast<const vfs::StfsContainerDevice*>(mount.device);
            stfs != nullptr) {
          probed_tid = stfs->header_info().title_id;
        } else if (const auto* svod =
                       dynamic_cast<const vfs::XContentContainerDevice*>(mount.device);
                   svod != nullptr) {
          probed_tid = svod->header_info().title_id;
        }
      }
      (void)MountPreLoadTitleUpdates(kernel_state_.get(), probed_tid, dlc_packages_found_);
      pre_mounted_tu_title_id = probed_tid;

      primary_mod = kernel_state_->module_manager().LoadModuleFromVfs(xex_vfs_path, *vfs_, key_ring,
                                                                      &load_res);
    }

    if (primary_mod == nullptr || !load_res.ok() || !primary_mod->is_loaded()) {
      report.package_format = package_format;
      report.stop_reason = "xex_load_failed:" + std::string(kernel::ToString(load_res.status));
      if (!load_res.error_detail.empty()) {
        report.stop_reason += " (" + load_res.error_detail + ")";
      }
      return report;
    }

    report = ExecuteLoadedTitle(primary_mod, path.string(), std::move(package_format),
                                run_timeout_ms, pre_mounted_tu_title_id);
  }

  return ContinueTitleRelaunchLoop(std::move(report), launch_start, run_timeout_ms);
}

BootReport Emulator::LaunchXexBuffer(std::string_view module_name,
                                     std::span<const std::byte> xex_bytes,
                                     std::uint32_t run_timeout_ms) {
  XELLO_SIGNPOST_SCOPE(base::LogCategory::kRuntime, "emulator_launch_xex_buffer");

  BootReport report{};
  report.title_path = std::string(module_name);
  report.package_format = "xex2-memory";

  bool expected_running = false;
  if (!launch_in_progress_.compare_exchange_strong(expected_running, true,
                                                   std::memory_order_acq_rel)) {
    report.stop_reason = "launch_already_in_progress";
    return report;
  }
  struct LaunchInProgressGuard {
    std::atomic<bool>& flag;
    ~LaunchInProgressGuard() { flag.store(false, std::memory_order_release); }
  } launch_guard{launch_in_progress_};

  // Clear stale kProfileToml layer ([P0-RT-01]) and reset subsystems if a prior title already ran
  // on this Emulator instance ([P2-BRG-04]), while preserving pre-mounted VFS devices on first run.
  {
    ExclusiveLifecycleLock excl_lock(*this);
    report.dlc_packages_found = dlc_packages_found_.load(std::memory_order_acquire);
    if (!initialized_.load(std::memory_order_acquire) ||
        shutdown_requested_.load(std::memory_order_acquire)) {
      report.stop_reason = "emulator_not_initialized";
      return report;
    }

    (void)base::CVarRegistry::Instance().ClearLayer(base::CVarSource::kProfileToml);
    ApplyClockScaleFromCVar();

    if (title_launched_.load(std::memory_order_acquire)) {
      const EmulatorConfig saved_cfg = config_;
      if (!InitializeLocked(saved_cfg)) {
        report.stop_reason = "reinitialize_failed";
        return report;
      }
      report.dlc_packages_found = dlc_packages_found_.load(std::memory_order_acquire);
    }
  }

  const auto launch_start = std::chrono::steady_clock::now();
  {
    ScopedRunGuard run_guard(*this);
    report.dlc_packages_found = dlc_packages_found_.load(std::memory_order_acquire);

    if (!initialized_.load(std::memory_order_acquire) ||
        shutdown_requested_.load(std::memory_order_acquire)) {
      report.stop_reason = "emulator_not_initialized";
      return report;
    }

    kernel::XexKeyRing key_ring;
    (void)key_ring.LoadFromDefaultLocations(config_.retail_key_hex);

    kernel::XexLoadResult load_res{};
    kernel::XexModule* primary_mod = kernel_state_->module_manager().LoadModuleFromBuffer(
        module_name, xex_bytes, key_ring, &load_res);
    if (primary_mod == nullptr || !load_res.ok() || !primary_mod->is_loaded()) {
      report.stop_reason = "xex_load_failed:" + std::string(kernel::ToString(load_res.status));
      if (!load_res.error_detail.empty()) {
        report.stop_reason += " (" + load_res.error_detail + ")";
      }
      return report;
    }

    report =
        ExecuteLoadedTitle(primary_mod, std::string(module_name), "xex2-memory", run_timeout_ms);
  }

  return ContinueTitleRelaunchLoop(std::move(report), launch_start, run_timeout_ms);
}

bool Emulator::SwapDisc(const std::filesystem::path& disc_path, std::string* error_out) {
  XELLO_SIGNPOST_SCOPE(base::LogCategory::kRuntime, "emulator_swap_disc");
  if (error_out != nullptr) {
    error_out->clear();
  }
  if (disc_path.empty()) {
    if (error_out != nullptr) {
      *error_out = "empty_disc_path";
    }
    return false;
  }

  // Hold SharedLifecycleLock + dedicated disc_swap_mutex_ so SwapDisc runs safely alongside
  // ExecuteLoadedTitle without blocking on Shutdown() draining active runs ([P0-RT-03]).
  SharedLifecycleLock lifecycle_lock(*this);
  std::scoped_lock swap_lock(disc_swap_mutex_);
  if (!initialized_.load(std::memory_order_acquire) ||
      shutdown_requested_.load(std::memory_order_acquire)) {
    if (error_out != nullptr) {
      *error_out = "emulator_not_initialized";
    }
    return false;
  }

  const std::shared_ptr<vfs::VirtualFileSystem> vfs = vfs_shared();
  if (vfs == nullptr) {
    if (error_out != nullptr) {
      *error_out = "vfs_unavailable";
    }
    return false;
  }

  std::error_code ec;
  if (!fs::exists(disc_path, ec)) {
    if (error_out != nullptr) {
      *error_out = "disc_not_found:" + disc_path.string();
    }
    return false;
  }

  const vfs::PackageFormat format = vfs::DetectPackageFormat(disc_path);
  std::unique_ptr<vfs::VfsDevice> new_dev;
  switch (format) {
    case vfs::PackageFormat::kHostDirectory:
      new_dev = std::make_unique<vfs::HostPathDevice>(vfs::kCdromDevicePath, disc_path,
                                                      /*read_only=*/true);
      break;
    case vfs::PackageFormat::kDiscImage:
      new_dev = std::make_unique<vfs::DiscImageDevice>(vfs::kCdromDevicePath, disc_path);
      break;
    case vfs::PackageFormat::kZArchive:
      new_dev = std::make_unique<vfs::DiscZArchiveDevice>(vfs::kCdromDevicePath, disc_path);
      break;
    case vfs::PackageFormat::kStfs:
      new_dev = std::make_unique<vfs::StfsContainerDevice>(vfs::kCdromDevicePath, disc_path);
      break;
    case vfs::PackageFormat::kSvod:
      new_dev = std::make_unique<vfs::XContentContainerDevice>(vfs::kCdromDevicePath, disc_path);
      break;
    case vfs::PackageFormat::kUnknown:
      if (error_out != nullptr) {
        *error_out = "invalid_disc_format:" + disc_path.string();
      }
      return false;
  }

  const vfs::VfsStatus swap_status = vfs->SwapDisc(std::move(new_dev));
  if (swap_status != vfs::VfsStatus::kSuccess) {
    if (error_out != nullptr) {
      *error_out = "disc_swap_failed:" + std::string(vfs::ToString(swap_status));
    }
    return false;
  }

  const std::uint64_t generation = vfs->disc_swap_generation();
  {
    std::scoped_lock disc_lock(disc_state_mutex_);
    active_disc_path_ = disc_path.string();
  }
  if (kernel_state_ != nullptr) {
    if (const kernel::xam::XamState* xam_state = kernel::xam::FindXamState(*kernel_state_);
        xam_state != nullptr) {
      (void)xam_state->content_manager().ScanDiscEmbeddedContent();
      dlc_packages_found_.store(
          static_cast<std::uint32_t>(xam_state->content_manager().DiscoveredDlcCount()),
          std::memory_order_release);
    }
  }
  XELLO_LOG_INFO(base::LogCategory::kRuntime,
                 "Swapped active disc to '{}' (format={}, generation={})", disc_path.string(),
                 vfs::ToString(format), generation);
  return true;
}

std::uint64_t Emulator::DiscSwapGeneration() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  if (!initialized_.load(std::memory_order_acquire) || vfs_ == nullptr) {
    return 0U;
  }
  return vfs_->disc_swap_generation();
}

std::string Emulator::ActiveDiscPath() const {
  std::scoped_lock disc_lock(disc_state_mutex_);
  return active_disc_path_;
}

BootReport Emulator::ExecuteLoadedTitle(kernel::XexModule* primary_module, std::string title_path,
                                        std::string package_format, std::uint32_t run_timeout_ms,
                                        std::uint32_t pre_mounted_tu_title_id) {
  const auto t_start = std::chrono::steady_clock::now();
  title_launched_.store(true, std::memory_order_release);

  BootReport report{};
  report.title_path = std::move(title_path);
  report.package_format = std::move(package_format);
  report.title_id = primary_module->title_id();
  report.media_id = primary_module->media_id();
  report.entry_point = primary_module->entry_point();
  report.dlc_packages_found = dlc_packages_found_.load(std::memory_order_acquire);

  kernel_state_->set_executable_module(primary_module);
  kernel_state_->set_title_id(primary_module->title_id());
  kernel_state_->set_media_id(primary_module->media_id());
  UpdateLoadedImageKernelVariables(*primary_module);

  if (kernel::xam::XamState* xam_state = kernel::xam::FindXamState(*kernel_state_);
      xam_state != nullptr) {
    (void)xam_state->content_manager().ScanDiscEmbeddedContent();
    dlc_packages_found_.store(
        static_cast<std::uint32_t>(xam_state->content_manager().DiscoveredDlcCount()),
        std::memory_order_release);
    report.dlc_packages_found = dlc_packages_found_.load(std::memory_order_acquire);
    if (primary_module->title_id() != 0U && primary_module->title_id() != pre_mounted_tu_title_id) {
      const std::size_t tu_count =
          xam_state->content_manager().MountInstalledTitleUpdates(primary_module->title_id());
      if (tu_count > 0U) {
        XELLO_LOG_INFO(base::LogCategory::kRuntime,
                       "Mounted {} installed Title Update overlay(s) for {:08X}", tu_count,
                       primary_module->title_id());
      }
    }
  }

  // 1. Resolve all imports (including dependent guest DLLs) & patch thunks/variables cleanly.
  kernel::XexKeyRing key_ring;
  (void)key_ring.LoadFromDefaultLocations(config_.retail_key_hex);
  (void)kernel_state_->module_manager().ResolveImports(*primary_module, vfs_.get(), &key_ring);

  // Count authentic implemented HLE imports vs unimplemented/unresolved before installing safe
  // unimplemented tracking thunks for any remaining unresolved imports.
  for (const auto& mod : kernel_state_->module_manager().modules()) {
    for (const kernel::XexImportEntry& imp : mod->imports()) {
      const kernel::ExportEntry* entry =
          kernel_state_->export_resolver().FindExport(imp.library_name, imp.ordinal);
      if (entry != nullptr && entry->implemented) {
        ++report.resolved_hle_imports;
      } else {
        ++report.unresolved_imports;
      }
    }
  }
  RegisterUnresolvedImportStubs();

  // 2. Load optional bundled per-TitleID profile (`profiles/<TITLE_ID>.toml`) first, then layer
  //    optional user overlay (`user_profiles_dir/<TITLE_ID>.toml`) on top at `kProfileToml`
  //    ([P1-APP-06]), then ALWAYS re-sync live subsystem settings so restored kGlobalToml or
  //    profile-overridden CVars take effect immediately.
  {
    bool touched_readback = false;
    bool touched_license = false;
    const auto apply_profile_dir = [&](const fs::path& dir, std::string_view label) {
      if (dir.empty() || primary_module->title_id() == 0U) {
        return;
      }
      const TitleProfileLoadResult prof =
          TitleProfile::LoadForTitle(dir, primary_module->title_id());
      if (!prof.ok) {
        return;
      }
      (void)prof.profile.ApplyTo(base::CVarRegistry::Instance());
      if (prof.profile.FindCVar("gpu.readback_mode") != nullptr) {
        touched_readback = true;
      }
      if (prof.profile.FindCVar("xam.license_mask") != nullptr) {
        touched_license = true;
      }
      XELLO_LOG_INFO(base::LogCategory::kRuntime, "Applied {} TitleProfile '{}' ({:08X})", label,
                     prof.profile.title_name, primary_module->title_id());
    };

    apply_profile_dir(config_.profiles_dir, "bundled");
    if (!config_.user_profiles_dir.empty() && config_.user_profiles_dir != config_.profiles_dir) {
      apply_profile_dir(config_.user_profiles_dir, "user overlay");
    }

    SyncRuntimeCVarsToSubsystems(/*sync_explicit_readback=*/touched_readback);
    if (touched_license && kernel_state_ != nullptr) {
      kernel::xam::GetXamState(*kernel_state_).content_manager().ResetLicenseMaskToCVar();
    }
  }

  if (network_system_ != nullptr && network_system_->mode() != net::NetworkMode::kOffline &&
      primary_module->title_id() != 0U) {
    (void)network_system_->PublishSystemLinkService({}, primary_module->title_id(), 0U);
  }

  // Notify bridge/host observers once per-TitleID profile CVars have settled so deferred
  // CAMetalLayer attachment and main-thread EDR/VRR sync run with final profile settings.
  PostProfileAppliedCallback post_profile_cb;
  {
    std::scoped_lock lock(presentation_mutex_);
    post_profile_cb = post_profile_applied_callback_;
  }
  if (post_profile_cb) {
    post_profile_cb();
  }

  const PatchApplyResult patch_res = patcher_.ApplyPatchesForTitle(
      *memory_, primary_module->title_id(), primary_module->headers().sha256_hex);
  report.applied_patches = static_cast<std::uint32_t>(patch_res.patches_applied);

  telemetry_.Reset(primary_module->title_id(), primary_module->media_id());
  telemetry_.SetAppliedPatches(patch_res.patches_applied, patch_res.bytes_written);

  // 2b. Phase 8 Tier-2 AOT Cache (.pdata registration + single-shot MAP_JIT warm-boot load) &
  //     Persistent Metal 4.1 Shader Archive open. Mix any applied load-time binary patches,
  //     PatchUserOverrideStore toggles, and dependent loaded XEX modules into the .xlaot key.
  {
    std::scoped_lock aot_lock(aot_session_mutex_);
    if (aot_cache_.IsInitialized() && aot_cache_.Stats().enabled) {
      InitializeAndLoadAotCacheForActiveModule(*primary_module, &report);
    }
  }

  if (graphics_system_ != nullptr && primary_module->title_id() != 0U) {
    graphics_system_->SetActiveTitleId(primary_module->title_id());
  }
  auto* metal4_gfx = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
  if (metal4_gfx != nullptr && primary_module->title_id() != 0U) {
    (void)metal4_gfx->OpenTitleShaderArchive(primary_module->title_id(), config_.shader_cache_dir);
    if (const gpu::metal4::PipelineCache* pcache = metal4_gfx->pipeline_cache();
        pcache != nullptr) {
      const gpu::metal4::PipelineCacheStats pstats = pcache->Stats();
      report.shader_archive_loaded = pstats.archive_loaded;
      report.shader_archive_load_ms = pstats.archive_load_ms;
    }
  }

  if (primary_module->entry_point() == 0U) {
    report.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start)
            .count();
    report.stop_reason = "no_entry_point";
    return report;
  }

  {
    std::scoped_lock aot_lock(aot_session_mutex_);
    if (aot_cache_.IsInitialized() && aot_cache_.Stats().enabled) {
      (void)aot_cache_.RecordFunctionEntry(primary_module->entry_point());
    }
  }

  // Snapshot pre-launch compiled function count (excludes pre-compiled HLE stubs).
  const std::uint64_t pre_launch_compiled = a64_backend_->stats().functions_compiled;

  // 3. Spawn primary guest XThread at entry_point on Xenon hardware thread 0.
  kernel::XThreadCreateParams main_params{};
  main_params.stack_size = (primary_module->headers().default_stack_size != 0U)
                               ? primary_module->headers().default_stack_size
                               : kernel::default_thread_stack_size;
  main_params.creation_flags = 0U;
  main_params.start_address = primary_module->entry_point();
  main_params.start_param = 0U;
  main_params.hardware_thread = 0U;
  main_params.name = "xello-main";

  auto main_thread =
      kernel::MakeObject<kernel::XThread>(kernel_state_.get(), std::move(main_params));
  if (!main_thread->Create(/*register_in_kernel=*/true)) {
    report.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start)
            .count();
    report.stop_reason = "main_thread_create_failed";
    return report;
  }
  lifecycle_state_.store(LifecycleState::kRunning, std::memory_order_release);

  // 4. Wait until clean title termination, main+worker exit, guarded guest fault, or timeout.
  const auto run_start = std::chrono::steady_clock::now();
  const bool has_timeout = (run_timeout_ms > 0U);
  const auto deadline = run_start + std::chrono::milliseconds(run_timeout_ms);
  std::uint32_t observed_peak_threads = 1U;

  while (true) {
    const auto active = static_cast<std::uint32_t>(kernel_state_->ActiveThreadCount());
    observed_peak_threads = std::max(observed_peak_threads, active);
    telemetry_.SetGuestThreadsActive(active);

    if (shutdown_requested_.load(std::memory_order_acquire)) {
      report.stop_reason = "shutdown_requested";
      kernel_state_->RequestTitleTermination(0U);
      break;
    }

    // Check fatal guest faults on EVERY poll tick so a worker-thread fault aborts promptly
    // instead of spinning until run_timeout_ms expires.
    if (kernel_state_->has_guest_fault()) {
      report.stop_reason = "guest_fault";
      kernel_state_->RequestTitleTermination(kernel::x_status_unsuccessful);
      break;
    }

    if (kernel_state_->IsTitleTerminationRequested()) {
      report.stop_reason = "title_terminated";
      break;
    }

    if (main_thread->is_terminated() && active == 0U) {
      report.stop_reason = "main_thread_exit";
      break;
    }

    if (has_timeout && std::chrono::steady_clock::now() >= deadline) {
      report.stop_reason = "timeout";
      kernel_state_->RequestTitleTermination(0U);
      break;
    }

    std::chrono::nanoseconds slice = std::chrono::milliseconds(5);
    if (has_timeout) {
      const auto remaining = deadline - std::chrono::steady_clock::now();
      if (remaining <= std::chrono::nanoseconds::zero()) {
        continue;
      }
      slice = std::min<std::chrono::nanoseconds>(slice, remaining);
    }
    if (!main_thread->is_terminated()) {
      (void)main_thread->Wait(static_cast<std::uint64_t>(slice.count()), /*alertable=*/false);
    } else {
      std::this_thread::sleep_for(
          std::min<std::chrono::nanoseconds>(slice, std::chrono::milliseconds(1)));
    }
  }

  if (kernel::HleThunkDispatcher::IsHleTraceEnabled() && memory_ != nullptr &&
      memory_->IsInitialized()) {
    const auto threads = kernel_state_->GetAllThreads();
    XELLO_LOG_INFO(base::LogCategory::kRuntime,
                   "HLE-STOP snapshot ({}): swaps={} vblanks={} audio_frames={} threads={}",
                   report.stop_reason, graphics_system_->swap_count(),
                   graphics_system_->vblank_count(), audio_system_->frames_submitted(),
                   threads.size());
    for (const auto& th : threads) {
      if (!th) {
        continue;
      }
      const cpu::ppc::PPCContext* c = th->context();
      const std::uint32_t sp = (c != nullptr) ? static_cast<std::uint32_t>(c->r[1]) : 0U;
      const std::uint32_t lr = (c != nullptr) ? static_cast<std::uint32_t>(c->lr) : 0U;
      const std::uint32_t ctr = (c != nullptr) ? static_cast<std::uint32_t>(c->ctr) : 0U;
      std::string bt;
      std::uint32_t cur_sp = sp;
      for (int depth = 0; depth < 6 && cur_sp >= 0x1000U && cur_sp <= 0xBFFF0000U; ++depth) {
        if (!memory_->shadow_page_table().LoadAddress(cur_sp).IsReadable()) {
          break;
        }
        const auto prev_sp = memory_->Read<std::uint32_t>(cur_sp);
        if (prev_sp <= cur_sp || prev_sp > cur_sp + 0x40000U ||
            !memory_->shadow_page_table().LoadAddress(prev_sp - 8U).IsReadable()) {
          break;
        }
        auto saved_lr = memory_->Read<std::uint32_t>(prev_sp - 4U);
        if (saved_lr < 0x80000000U || saved_lr >= 0xA0000000U) {
          saved_lr = memory_->Read<std::uint32_t>(prev_sp - 8U);
        }
        char buf[24];
        std::snprintf(buf, sizeof(buf), "%s0x%08X", bt.empty() ? "" : "<-", saved_lr);
        bt.append(buf);
        cur_sp = prev_sp;
      }
      XELLO_LOG_INFO(base::LogCategory::kRuntime,
                     "HLE-THREAD tid={} entry=0x{:08X} term={} lr=0x{:08X} ctr=0x{:08X} "
                     "sp=0x{:08X} r3=0x{:08X} r4=0x{:08X} bt=[{}]",
                     th->thread_id(), th->start_address(), th->is_terminated(), lr, ctr, sp,
                     (c != nullptr) ? static_cast<std::uint32_t>(c->r[3]) : 0U,
                     (c != nullptr) ? static_cast<std::uint32_t>(c->r[4]) : 0U, bt);
    }
  }

  // 5. Deterministically stop & join all guest threads in a loop until GetAllThreads() is empty
  //    before snapshotting final telemetry.
  const std::uint32_t final_exit_code = kernel_state_->IsTitleTerminationRequested()
                                            ? kernel_state_->title_exit_code()
                                            : main_thread->exit_code();

  if (kernel_state_->ActiveThreadCount() > 0U || !kernel_state_->GetAllThreads().empty()) {
    kernel_state_->RequestTitleTermination(final_exit_code);
  }

  kernel_state_->ShutdownAsyncIoWorker();
  kernel::xam::StopXamTasks(*kernel_state_);
  DrainAndJoinGuestThreads(*kernel_state_, final_exit_code);
  main_thread->Join();
  main_thread->CleanupGuestResources();
  main_thread.Reset();

  if (aot_cache_.IsInitialized() && aot_cache_.Stats().enabled) {
    (void)aot_cache_.EnqueueHotFunctions(32U);
  }
  if (metal4_gfx != nullptr) {
    (void)metal4_gfx->FlushTitleShaderArchiveAsync();
  }

  // 6. Populate BootReport & TelemetryCollector.
  const auto t_end = std::chrono::steady_clock::now();
  report.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
  report.exit_code = final_exit_code;

  const std::uint64_t post_launch_compiled = a64_backend_->stats().functions_compiled;
  report.compiled_functions = (post_launch_compiled >= pre_launch_compiled)
                                  ? (post_launch_compiled - pre_launch_compiled)
                                  : post_launch_compiled;
  report.hle_calls_total = kernel_state_->hle_dispatcher().TotalDispatchedCalls();
  report.swaps = graphics_system_->swap_count();
  report.vblanks = graphics_system_->vblank_count();
  report.audio_frames = audio_system_->frames_submitted();

  report.threads_created =
      std::max<std::uint32_t>(kernel_state_->total_threads_created(),
                              static_cast<std::uint32_t>(kernel_state_->RegisteredThreadCount()));
  report.max_concurrent_threads =
      std::max<std::uint32_t>(observed_peak_threads, kernel_state_->max_concurrent_threads());

  const std::vector<kernel::UnimplementedOrdinalHit> raw_unimpl =
      kernel_state_->hle_dispatcher().UnimplementedOrdinals();
  report.unimplemented_ordinals.reserve(raw_unimpl.size());
  for (const kernel::UnimplementedOrdinalHit& hit : raw_unimpl) {
    report.unimplemented_ordinals.push_back(UnimplementedOrdinalStat{
        .library = hit.library,
        .ordinal = hit.ordinal,
        .name = hit.name,
        .hit_count = hit.hit_count,
    });
  }
  // Sort unimplemented ordinals by frequency descending (tie-break by library, then ordinal).
  std::ranges::sort(report.unimplemented_ordinals,
                    [](const UnimplementedOrdinalStat& a, const UnimplementedOrdinalStat& b) {
                      if (a.hit_count != b.hit_count) {
                        return a.hit_count > b.hit_count;
                      }
                      if (a.library != b.library) {
                        return a.library < b.library;
                      }
                      return a.ordinal < b.ordinal;
                    });

  if (kernel_state_->has_guest_fault()) {
    const kernel::GuestFaultSummary fault = kernel_state_->guest_fault();
    report.crashed = true;
    const auto sym = a64_backend_->symbol_table().LookupHostPc(fault.host_pc);
    report.stop_reason = "guest_fault(sig=" + std::to_string(fault.signal_number) +
                         ",guest=" + FormatHex32(fault.guest_addr) +
                         ",tid=" + std::to_string(fault.thread_id);
    if (sym.has_value()) {
      report.stop_reason += ",fn=" + FormatHex32(sym->guest_addr);
    }
    report.stop_reason.push_back(')');
  }

  telemetry_.SetGuestThreadsActive(0U);
  telemetry_.SetCompiledFunctions(report.compiled_functions);
  telemetry_.SetSwapCount(report.swaps);
  telemetry_.SetVBlankCount(report.vblanks);
  telemetry_.SetAudioFrames(report.audio_frames);
  telemetry_.SetUnimplementedOrdinals(report.unimplemented_ordinals.size());

  report.ok = true;
  return report;
}

Emulator::SubsystemSnapshot Emulator::AcquireSubsystemSnapshot() const noexcept {
  std::scoped_lock sub_lock(subsystems_mutex_);
  return SubsystemSnapshot{
      .memory = memory_,
      .vfs = vfs_,
      .a64_backend = a64_backend_,
      .graphics_system = graphics_system_,
      .audio_system = audio_system_,
      .input_system = input_system_,
      .network_system = network_system_,
      .kernel_state = kernel_state_,
  };
}

std::shared_ptr<xello::memory::Memory> Emulator::memory_shared() const noexcept {
  std::scoped_lock sub_lock(subsystems_mutex_);
  return memory_;
}

std::shared_ptr<xello::vfs::VirtualFileSystem> Emulator::vfs_shared() const noexcept {
  std::scoped_lock sub_lock(subsystems_mutex_);
  return vfs_;
}

std::shared_ptr<xello::cpu::a64::A64Backend> Emulator::a64_backend_shared() const noexcept {
  std::scoped_lock sub_lock(subsystems_mutex_);
  return a64_backend_;
}

std::shared_ptr<xello::kernel::KernelState> Emulator::kernel_state_shared() const noexcept {
  std::scoped_lock sub_lock(subsystems_mutex_);
  return kernel_state_;
}

std::shared_ptr<xello::gpu::IGraphicsSystem> Emulator::graphics_system_shared() const noexcept {
  std::scoped_lock sub_lock(subsystems_mutex_);
  return graphics_system_;
}

std::shared_ptr<xello::apu::IAudioSystem> Emulator::audio_system_shared() const noexcept {
  std::scoped_lock sub_lock(subsystems_mutex_);
  return audio_system_;
}

std::shared_ptr<xello::hid::IInputSystem> Emulator::input_system_shared() const noexcept {
  std::scoped_lock sub_lock(subsystems_mutex_);
  return input_system_;
}

std::shared_ptr<xello::net::INetworkSystem> Emulator::network_system_shared() const noexcept {
  std::scoped_lock sub_lock(subsystems_mutex_);
  return network_system_;
}

xello::memory::Memory* Emulator::memory() const noexcept {
  std::scoped_lock sub_lock(subsystems_mutex_);
  return memory_.get();
}

xello::vfs::VirtualFileSystem* Emulator::vfs() const noexcept {
  std::scoped_lock sub_lock(subsystems_mutex_);
  return vfs_.get();
}

xello::cpu::a64::A64Backend* Emulator::a64_backend() const noexcept {
  std::scoped_lock sub_lock(subsystems_mutex_);
  return a64_backend_.get();
}

xello::kernel::KernelState* Emulator::kernel_state() const noexcept {
  std::scoped_lock sub_lock(subsystems_mutex_);
  return kernel_state_.get();
}

xello::gpu::IGraphicsSystem* Emulator::graphics_system() const noexcept {
  std::scoped_lock sub_lock(subsystems_mutex_);
  return graphics_system_.get();
}

xello::apu::IAudioSystem* Emulator::audio_system() const noexcept {
  std::scoped_lock sub_lock(subsystems_mutex_);
  return audio_system_.get();
}

xello::hid::IInputSystem* Emulator::input_system() const noexcept {
  std::scoped_lock sub_lock(subsystems_mutex_);
  return input_system_.get();
}

xello::net::INetworkSystem* Emulator::network_system() const noexcept {
  std::scoped_lock sub_lock(subsystems_mutex_);
  return network_system_.get();
}

std::size_t Emulator::InvalidateGuestCodeRange(std::uint32_t guest_addr, std::uint32_t size) {
  if (size == 0U) {
    return 0U;
  }
  // Never acquire lifecycle_mutex_ on SMC invalidation so guest threads NEVER deadlock with
  // Shutdown() draining guest threads ([P0-RT-03]); serialize solely against A64/AOT teardown.
  std::size_t invalidated = 0U;
  {
    std::scoped_lock aot_lock(aot_session_mutex_);
    if (aot_cache_.IsInitialized()) {
      invalidated += aot_cache_.InvalidateGuestRange(guest_addr, size);
    }
  }
  {
    std::scoped_lock inv_lock(code_invalidation_mutex_);
    if (const auto a64 = a64_backend_shared(); a64 != nullptr && a64->IsInitialized()) {
      invalidated += a64->InvalidateGuestRange(guest_addr, size);
    }
  }
  return invalidated;
}

void Emulator::InstallAotResolveCallbackLocked(bool aot_enabled) {
  if (a64_backend_ == nullptr || !a64_backend_->IsInitialized() || kernel_state_ == nullptr) {
    return;
  }
  if (aot_enabled) {
    a64_backend_->SetResolveCallback([this](std::uint32_t guest_addr) -> void* {
      if (kernel_state_ == nullptr) {
        return nullptr;
      }
      void* host_code = kernel_state_->ResolveAndCompileGuestFunction(guest_addr);
      if (host_code != nullptr && !kernel_state_->hle_dispatcher().IsThunkAddress(guest_addr)) {
        std::scoped_lock aot_lock(aot_session_mutex_);
        if (aot_cache_.IsInitialized() && aot_cache_.Stats().enabled) {
          (void)aot_cache_.RecordFunctionEntry(guest_addr);
          if ((resolve_calls_since_enqueue_.fetch_add(1U, std::memory_order_relaxed) & 15U) ==
              15U) {
            (void)aot_cache_.EnqueueHotFunctions(16U);
          }
        }
      }
      return host_code;
    });
  } else {
    a64_backend_->SetResolveCallback([this](std::uint32_t guest_addr) -> void* {
      return (kernel_state_ != nullptr) ? kernel_state_->ResolveAndCompileGuestFunction(guest_addr)
                                        : nullptr;
    });
  }
}

void Emulator::InitializeAndLoadAotCacheForActiveModule(const kernel::XexModule& primary_mod,
                                                        BootReport* out_report) {
  if (!aot_cache_.IsInitialized() || !aot_cache_.Stats().enabled || kernel_state_ == nullptr) {
    return;
  }
  const auto& loaded_mods = kernel_state_->module_manager().modules();
  std::vector<cpu::aot::PdataFunctionRange> pdata_ranges;
  for (const auto& mod : loaded_mods) {
    if (mod == nullptr) {
      continue;
    }
    pdata_ranges.reserve(pdata_ranges.size() + mod->pdata_functions().size());
    for (const kernel::PdataFunction& fn : mod->pdata_functions()) {
      if (fn.begin_address != 0U && fn.end_address > fn.begin_address) {
        pdata_ranges.push_back(cpu::aot::PdataFunctionRange{
            .start_addr = fn.begin_address,
            .end_addr = fn.end_address,
        });
      }
    }
  }
  if (!pdata_ranges.empty()) {
    aot_cache_.RegisterPdataFunctions(pdata_ranges);
  }

  const std::array<std::uint8_t, 32> xex_sha256 =
      DerivePatchedModuleSha256(primary_mod, patcher_, config_.patch_overrides_dir, loaded_mods);
  const cpu::aot::AotLoadResult warm_res = aot_cache_.TryLoadWarmCache(xex_sha256);
  if (out_report != nullptr) {
    out_report->aot_warm_cache_loaded = warm_res.ok;
    out_report->aot_warm_loaded_functions = warm_res.loaded_function_count;
    out_report->aot_warm_load_ms = warm_res.warm_load_ms;
  }
  if (primary_mod.entry_point() != 0U) {
    (void)aot_cache_.RecordFunctionEntry(primary_mod.entry_point());
  }
}

void Emulator::SyncRuntimeCVarsToSubsystems(bool sync_explicit_readback) {
  SharedLifecycleLock lifecycle_lock(*this);
  auto& cvars = base::CVarRegistry::Instance();
  const gpu::metal4::MetalFxCVarSettings fx_cvars = gpu::metal4::GetMetalFxCVarSettings();
  const gpu::metal4::UpscalerMode upscaler = gpu::metal4::ParseUpscalerMode(fx_cvars.upscaler);
  const bool frame_interp = fx_cvars.frame_interpolation;
  const bool neural_flow = fx_cvars.neural_optical_flow;
  const bool hdr_edr = fx_cvars.hdr_edr;
  const std::uint32_t target_fps =
      (fx_cvars.target_fps <= 0) ? 0U : static_cast<std::uint32_t>(fx_cvars.target_fps);
  const std::uint32_t res_scale = static_cast<std::uint32_t>(
      std::clamp<std::int64_t>(cvars.Get<std::int64_t>("gpu.resolution_scale").value_or(1), 1, 3));

  ApplyClockScaleFromCVar();

  if (memory_ != nullptr && memory_->IsInitialized()) {
    if (const auto pz = cvars.Find("memory.protect_zero");
        pz.has_value() && pz->type == base::CVarType::kBool &&
        pz->source != base::CVarSource::kDefault) {
      memory_->SetProtectZero(std::get<bool>(pz->value));
    }
    if (const auto sh = cvars.Find("memory.scribble_heap");
        sh.has_value() && sh->type == base::CVarType::kBool &&
        sh->source != base::CVarSource::kDefault) {
      memory_->SetScribbleHeap(std::get<bool>(sh->value));
    }
  }

  // Activate or reconfigure MacNetworkSystem when net.mode transitions (e.g. via TitleProfile or
  // Settings) before guest threads begin active Winsock calls.
  if (!config_.network_factory &&
      (kernel_state_ == nullptr || kernel_state_->ActiveThreadCount() == 0U)) {
    std::scoped_lock net_lock(net_reconfig_mutex_);
    const net::NetworkCVarSettings net_cvars = net::GetNetworkCVarSettings();
    const net::NetworkMode desired_net_mode = net::ParseNetworkMode(net_cvars.mode);
    const bool need_mac_backend = (config_.network_backend == NetworkBackendKind::kMac) ||
                                  (desired_net_mode != net::NetworkMode::kOffline);
    const auto cur_net = network_system_shared();
    const bool cur_is_mac = (cur_net != nullptr && cur_net->BackendName() == "macos");
    const bool mode_mismatch = (cur_net == nullptr || cur_net->mode() != desired_net_mode ||
                                (need_mac_backend && !cur_is_mac));
    if (mode_mismatch) {
      std::shared_ptr<net::INetworkSystem> replacement;
      if (need_mac_backend) {
        net::MacNetworkConfig mac_net_cfg{};
        mac_net_cfg.apply_cvar_overrides = true;
        mac_net_cfg.mode = desired_net_mode;
        mac_net_cfg.system_link_port = net_cvars.system_link_port;
        mac_net_cfg.bonjour_enabled = net_cvars.bonjour_enabled;
        mac_net_cfg.rest_endpoint = net_cvars.rest_endpoint;
        replacement = std::make_shared<net::MacNetworkSystem>(mac_net_cfg);
      } else {
        replacement = std::make_shared<net::NullNetworkSystem>();
      }
      if (replacement != nullptr && replacement->Initialize()) {
        if (kernel_state_ != nullptr) {
          kernel_state_->SetNetworkSystem(nullptr);
        }
        std::shared_ptr<net::INetworkSystem> old_net;
        {
          std::scoped_lock sub_lock(subsystems_mutex_);
          old_net = std::exchange(network_system_, replacement);
        }
        if (old_net != nullptr) {
          old_net->Shutdown();
        }
        if (kernel_state_ != nullptr) {
          kernel_state_->SetNetworkSystem(replacement.get());
          if (desired_net_mode != net::NetworkMode::kOffline && kernel_state_->title_id() != 0U) {
            (void)replacement->PublishSystemLinkService({}, kernel_state_->title_id(), 0U);
          }
        }
      }
    }
  }

  if (a64_backend_ != nullptr && a64_backend_->IsInitialized()) {
    cpu::aot::AotCacheConfig desired_aot = cpu::aot::AotCacheConfig::FromCVars();
    if (!config_.enable_aot_cache) {
      desired_aot.enabled = false;
    }
    if (!config_.aot_cache_dir.empty()) {
      desired_aot.cache_dir = config_.aot_cache_dir;
    }

    std::unique_lock aot_lock(aot_session_mutex_);
    const bool cur_initialized = aot_cache_.IsInitialized();
    const cpu::aot::AotCacheStats cur_stats = aot_cache_.Stats();

    if (!desired_aot.enabled) {
      if (cur_initialized && cur_stats.enabled) {
        aot_lock.unlock();
        InstallAotResolveCallbackLocked(false);
        aot_lock.lock();
        // S7-RT-01: Unlink AOT dispatch slots & stop worker while keeping .xlaot MAP_JIT pages
        // mapped until Shutdown() after guest threads join!
        aot_cache_.DeactivateLiveSession();
        (void)aot_cache_.Initialize(a64_backend_.get(), desired_aot);
      } else if (!cur_initialized) {
        (void)aot_cache_.Initialize(a64_backend_.get(), desired_aot);
        aot_lock.unlock();
        InstallAotResolveCallbackLocked(false);
      }
    } else if (!cur_initialized || !cur_stats.enabled) {
      if (cur_initialized) {
        aot_cache_.DeactivateLiveSession();
      }
      if (aot_cache_.Initialize(a64_backend_.get(), desired_aot)) {
        if (kernel_state_ != nullptr && kernel_state_->executable_module() != nullptr) {
          InitializeAndLoadAotCacheForActiveModule(*kernel_state_->executable_module(), nullptr);
        }
        aot_lock.unlock();
        InstallAotResolveCallbackLocked(true);
      }
    } else {
      aot_cache_.profiler().SetHotThreshold(desired_aot.hot_threshold);
    }
  }

  void* attached_layer = nullptr;
  float cached_headroom = 1.0F;
  {
    std::scoped_lock lock(presentation_mutex_);
    upscaler_mode_ = upscaler;
    frame_interpolation_enabled_ = frame_interp;
    neural_optical_flow_enabled_ = neural_flow;
    hdr_edr_enabled_ = hdr_edr;
    target_fps_ = target_fps;
    resolution_scale_ = res_scale;
    attached_layer = attached_metal_layer_;
    cached_headroom = max_edr_headroom_;
  }

  if (graphics_system_ != nullptr) {
    graphics_system_->SetResolutionScale(res_scale);
  }

  const bool on_main = IsOnMainThread();
  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    metal4->SetUpscalerMode(upscaler);
    metal4->SetFrameInterpolationEnabled(frame_interp);
    metal4->SetNeuralOpticalFlowEnabled(neural_flow);
    if (on_main) {
      metal4->SetHdrEdrEnabled(hdr_edr);
      metal4->SetTargetFps(target_fps);
      presentation_sync_pending_.store(false, std::memory_order_release);
    } else {
      // Never call SetHdrEdrEnabled/SetTargetFps off-main (which can invoke NSScreen or
      // dispatch_sync(main) while lifecycle_mutex_ is held); defer to main-thread sync.
      presentation_sync_pending_.store(true, std::memory_order_release);
    }
    if (sync_explicit_readback) {
      if (const auto rb = cvars.Get<std::string>("gpu.readback_mode"); rb.has_value()) {
        metal4->SetReadbackMode(gpu::metal4::ParseReadbackMode(*rb));
      }
    }
  } else {
    gpu::metal4::DisplayLayerConfig cfg{};
    cfg.request_hdr_edr = hdr_edr;
    cfg.display_max_edr_headroom =
        on_main ? gpu::metal4::QuerySystemMaxEdrHeadroom() : cached_headroom;
    const gpu::metal4::ResolvedDisplayLayerConfig resolved =
        (on_main && attached_layer != nullptr)
            ? gpu::metal4::ConfigureMetalLayerForPresentation(attached_layer, nullptr, cfg)
            : gpu::metal4::ResolveDisplayLayerConfig(cfg);
    if (!on_main) {
      presentation_sync_pending_.store(true, std::memory_order_release);
    } else {
      presentation_sync_pending_.store(false, std::memory_order_release);
    }
    std::scoped_lock lock(presentation_mutex_);
    hdr_edr_active_ = resolved.edr_active;
    max_edr_headroom_ = resolved.effective_max_edr_headroom;
  }

  if (audio_system_ != nullptr) {
    if (const auto muted = cvars.Get<bool>("apu.mute"); muted.has_value()) {
      audio_system_->SetMuted(*muted);
    }
    if (const auto force_stereo = cvars.Get<bool>("apu.force_stereo"); force_stereo.has_value()) {
      audio_system_->SetForceStereo(*force_stereo);
    }
  }

  if (auto* mac_hid = dynamic_cast<hid::MacInputSystem*>(input_system_.get()); mac_hid != nullptr) {
    if (const auto rumble = cvars.Get<bool>("hid.rumble"); rumble.has_value()) {
      mac_hid->SetRumbleEnabled(*rumble);
    }
    const hid::GamepadMappingConfig cvar_map = hid::GamepadMappingConfig::FromCVars();
    hid::GamepadMappingConfig gc_cfg = mac_hid->gc_driver().GetMappingConfig();
    gc_cfg.left_deadzone = cvar_map.left_deadzone;
    gc_cfg.right_deadzone = cvar_map.right_deadzone;
    gc_cfg.trigger_threshold = cvar_map.trigger_threshold;
    mac_hid->gc_driver().SetMappingConfig(gc_cfg);

    hid::GamepadMappingConfig kb_cfg = mac_hid->keyboard_driver().GetMappingConfig();
    kb_cfg.left_deadzone = cvar_map.left_deadzone;
    kb_cfg.right_deadzone = cvar_map.right_deadzone;
    kb_cfg.trigger_threshold = cvar_map.trigger_threshold;
    mac_hid->keyboard_driver().SetMappingConfig(kb_cfg);
  }
}

void Emulator::SetPostProfileAppliedCallback(PostProfileAppliedCallback callback) {
  std::scoped_lock lock(presentation_mutex_);
  post_profile_applied_callback_ = std::move(callback);
}

void Emulator::SyncPresentationSettingsOnMainThread() {
  if (!IsOnMainThread()) {
    return;
  }
  SharedLifecycleLock lifecycle_lock(*this);
  bool hdr_edr = true;
  std::uint32_t target_fps = 120U;
  void* attached_layer = nullptr;
  {
    std::scoped_lock lock(presentation_mutex_);
    hdr_edr = hdr_edr_enabled_;
    target_fps = target_fps_;
    attached_layer = attached_metal_layer_;
  }
  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    metal4->SetHdrEdrEnabled(hdr_edr);
    metal4->SetTargetFps(target_fps);
  } else {
    gpu::metal4::DisplayLayerConfig cfg{};
    cfg.request_hdr_edr = hdr_edr;
    cfg.display_max_edr_headroom = gpu::metal4::QuerySystemMaxEdrHeadroom();
    const gpu::metal4::ResolvedDisplayLayerConfig resolved =
        (attached_layer != nullptr)
            ? gpu::metal4::ConfigureMetalLayerForPresentation(attached_layer, nullptr, cfg)
            : gpu::metal4::ResolveDisplayLayerConfig(cfg);
    std::scoped_lock lock(presentation_mutex_);
    hdr_edr_active_ = resolved.edr_active;
    max_edr_headroom_ = resolved.effective_max_edr_headroom;
  }
  presentation_sync_pending_.store(false, std::memory_order_release);
}

void Emulator::SetUpscalerMode(gpu::metal4::UpscalerMode mode) {
  SharedLifecycleLock lifecycle_lock(*this);
  {
    std::scoped_lock lock(presentation_mutex_);
    upscaler_mode_ = mode;
  }
  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    metal4->SetUpscalerMode(mode);
  }
}

gpu::metal4::UpscalerMode Emulator::GetUpscalerMode() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  if (const auto* metal4 =
          dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    return metal4->GetUpscalerMode();
  }
  std::scoped_lock lock(presentation_mutex_);
  return upscaler_mode_;
}

void Emulator::SetFrameInterpolationEnabled(bool enabled) {
  SharedLifecycleLock lifecycle_lock(*this);
  {
    std::scoped_lock lock(presentation_mutex_);
    frame_interpolation_enabled_ = enabled;
  }
  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    metal4->SetFrameInterpolationEnabled(enabled);
  }
}

bool Emulator::IsFrameInterpolationEnabled() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  if (const auto* metal4 =
          dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    return metal4->IsFrameInterpolationEnabled();
  }
  std::scoped_lock lock(presentation_mutex_);
  return frame_interpolation_enabled_;
}

void Emulator::SetNeuralOpticalFlowEnabled(bool enabled) {
  SharedLifecycleLock lifecycle_lock(*this);
  {
    std::scoped_lock lock(presentation_mutex_);
    neural_optical_flow_enabled_ = enabled;
  }
  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    metal4->SetNeuralOpticalFlowEnabled(enabled);
  }
}

bool Emulator::IsNeuralOpticalFlowEnabled() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  if (const auto* metal4 =
          dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    return metal4->IsNeuralOpticalFlowEnabled();
  }
  std::scoped_lock lock(presentation_mutex_);
  return neural_optical_flow_enabled_;
}

void Emulator::SetHdrEdrEnabled(bool enabled) {
  SharedLifecycleLock lifecycle_lock(*this);
  void* attached_layer = nullptr;
  float cached_headroom = 1.0F;
  {
    std::scoped_lock lock(presentation_mutex_);
    hdr_edr_enabled_ = enabled;
    attached_layer = attached_metal_layer_;
    cached_headroom = max_edr_headroom_;
  }
  const bool on_main = IsOnMainThread();
  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    if (on_main) {
      metal4->SetHdrEdrEnabled(enabled);
    } else {
      presentation_sync_pending_.store(true, std::memory_order_release);
    }
    return;
  }
  gpu::metal4::DisplayLayerConfig cfg{};
  cfg.request_hdr_edr = enabled;
  cfg.display_max_edr_headroom =
      on_main ? gpu::metal4::QuerySystemMaxEdrHeadroom() : cached_headroom;
  const gpu::metal4::ResolvedDisplayLayerConfig resolved =
      (on_main && attached_layer != nullptr)
          ? gpu::metal4::ConfigureMetalLayerForPresentation(attached_layer, nullptr, cfg)
          : gpu::metal4::ResolveDisplayLayerConfig(cfg);
  if (!on_main) {
    presentation_sync_pending_.store(true, std::memory_order_release);
  }
  std::scoped_lock lock(presentation_mutex_);
  hdr_edr_active_ = resolved.edr_active;
  max_edr_headroom_ = resolved.effective_max_edr_headroom;
}

bool Emulator::IsHdrEdrEnabled() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  if (!presentation_sync_pending_.load(std::memory_order_acquire)) {
    if (const auto* metal4 =
            dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
        metal4 != nullptr) {
      return metal4->IsHdrEdrEnabled();
    }
  }
  std::scoped_lock lock(presentation_mutex_);
  return hdr_edr_enabled_;
}

void Emulator::SetTargetFps(std::uint32_t target_fps) {
  SharedLifecycleLock lifecycle_lock(*this);
  {
    std::scoped_lock lock(presentation_mutex_);
    target_fps_ = target_fps;
  }
  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    if (IsOnMainThread()) {
      metal4->SetTargetFps(target_fps);
    } else {
      presentation_sync_pending_.store(true, std::memory_order_release);
    }
  }
}

std::uint32_t Emulator::GetTargetFps() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  if (!presentation_sync_pending_.load(std::memory_order_acquire)) {
    if (const auto* metal4 =
            dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
        metal4 != nullptr) {
      return metal4->GetTargetFps();
    }
  }
  std::scoped_lock lock(presentation_mutex_);
  return target_fps_;
}

void Emulator::SetResolutionScale(std::uint32_t scale) {
  const std::uint32_t clamped = std::clamp<std::uint32_t>(scale, 1U, 3U);
  SharedLifecycleLock lifecycle_lock(*this);
  {
    std::scoped_lock lock(presentation_mutex_);
    resolution_scale_ = clamped;
  }
  if (graphics_system_ != nullptr) {
    graphics_system_->SetResolutionScale(clamped);
  }
}

std::uint32_t Emulator::GetResolutionScale() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  if (graphics_system_ != nullptr) {
    return graphics_system_->GetResolutionScale();
  }
  std::scoped_lock lock(presentation_mutex_);
  return resolution_scale_;
}

bool Emulator::AttachPresentationLayer(void* ca_metal_layer) {
  SharedLifecycleLock lifecycle_lock(*this);
  const bool on_main = IsOnMainThread();
  bool hdr_edr = true;
  std::uint32_t target_fps = 120U;
  float cached_headroom = 1.0F;
  {
    std::scoped_lock lock(presentation_mutex_);
    hdr_edr = hdr_edr_enabled_;
    target_fps = target_fps_;
    cached_headroom = max_edr_headroom_;
  }
  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    if (on_main) {
      metal4->SetHdrEdrEnabled(hdr_edr);
      metal4->SetTargetFps(target_fps);
      presentation_sync_pending_.store(false, std::memory_order_release);
    }
    const bool ok = metal4->AttachPresentationLayer(ca_metal_layer);
    std::scoped_lock lock(presentation_mutex_);
    attached_metal_layer_ = (ok && ca_metal_layer != nullptr) ? ca_metal_layer : nullptr;
    layer_attached_ = metal4->HasAttachedPresentationLayer();
    return ok;
  }

  gpu::metal4::DisplayLayerConfig cfg{};
  cfg.request_hdr_edr = hdr_edr;
  cfg.display_max_edr_headroom =
      on_main ? gpu::metal4::QuerySystemMaxEdrHeadroom() : cached_headroom;
  const gpu::metal4::ResolvedDisplayLayerConfig resolved =
      (on_main && ca_metal_layer != nullptr)
          ? gpu::metal4::ConfigureMetalLayerForPresentation(ca_metal_layer, nullptr, cfg)
          : gpu::metal4::ResolveDisplayLayerConfig(cfg);
  if (on_main) {
    presentation_sync_pending_.store(false, std::memory_order_release);
  } else if (ca_metal_layer != nullptr) {
    presentation_sync_pending_.store(true, std::memory_order_release);
  }
  {
    std::scoped_lock lock(presentation_mutex_);
    attached_metal_layer_ = ca_metal_layer;
    layer_attached_ = (ca_metal_layer != nullptr);
    hdr_edr_active_ = resolved.edr_active;
    max_edr_headroom_ = resolved.effective_max_edr_headroom;
  }
  return true;
}

void Emulator::DetachPresentationLayer() {
  SharedLifecycleLock lifecycle_lock(*this);
  if (auto* metal4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    metal4->DetachPresentationLayer();
  }
  std::scoped_lock lock(presentation_mutex_);
  attached_metal_layer_ = nullptr;
  layer_attached_ = false;
  hdr_edr_active_ = false;
}

bool Emulator::HasAttachedPresentationLayer() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  if (const auto* metal4 =
          dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get());
      metal4 != nullptr) {
    return metal4->HasAttachedPresentationLayer();
  }
  std::scoped_lock lock(presentation_mutex_);
  return layer_attached_;
}

TelemetrySnapshot Emulator::CaptureTelemetry() const noexcept {
  SharedLifecycleLock lifecycle_lock(*this);
  TelemetrySnapshot snap{};
  {
    std::scoped_lock aot_lock(aot_session_mutex_);
    snap = telemetry_.Capture(graphics_system_.get(), audio_system_.get(), input_system_.get(),
                              aot_cache_.IsInitialized() ? &aot_cache_ : nullptr);
  }
  if (dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(graphics_system_.get()) == nullptr) {
    std::scoped_lock lock(presentation_mutex_);
    snap.upscaler_mode = static_cast<std::uint8_t>(upscaler_mode_);
    snap.frame_interpolation_enabled = frame_interpolation_enabled_;
    snap.neural_optical_flow_enabled = neural_optical_flow_enabled_;
    snap.neural_optical_flow_active = false;
    snap.hdr_edr_enabled = hdr_edr_enabled_;
    snap.hdr_edr_active = hdr_edr_active_;
    snap.layer_attached = layer_attached_;
    snap.target_fps = target_fps_;
    snap.max_edr_headroom = max_edr_headroom_;
    snap.shader_archive_enabled = gpu::metal4::IsShaderCacheEnabled();
  } else if (presentation_sync_pending_.load(std::memory_order_acquire)) {
    std::scoped_lock lock(presentation_mutex_);
    snap.hdr_edr_enabled = hdr_edr_enabled_;
    snap.target_fps = target_fps_;
  }
  return snap;
}

std::span<const std::string_view> Emulator::LinkedModules() noexcept {
  static const std::array<std::string_view, 15> modules = {
      base::ModuleName(),        memory::ModuleName(),   cpu::hir::ModuleName(),
      cpu::ppc::ModuleName(),    cpu::a64::ModuleName(), cpu::aot::ModuleName(),
      vfs::ModuleName(),         gpu::ModuleName(),      gpu::ucode::ModuleName(),
      gpu::metal4::ModuleName(), apu::ModuleName(),      hid::ModuleName(),
      net::ModuleName(),         kernel::ModuleName(),   ModuleName(),
  };
  return modules;
}

std::size_t Emulator::LinkedModuleCount() noexcept {
  return LinkedModules().size();
}

std::string_view ModuleName() noexcept {
  return "xello-runtime";
}

}  // namespace xello::runtime
