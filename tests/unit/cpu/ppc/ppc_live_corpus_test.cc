// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/cpu/ppc/ppc_cfg.h"
#include "xmetal/cpu/ppc/ppc_decoder.h"
#include "xmetal/kernel/xex_module.h"
#include "xmetal/memory/memory.h"
#include "xmetal/vfs/virtual_file_system.h"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace xmetal::cpu::ppc {
namespace {

struct SweepStats {
  std::string label;
  std::size_t function_count = 0U;
  std::size_t block_count = 0U;
  std::uint64_t instruction_count = 0U;
  std::size_t switch_table_count = 0U;
  std::size_t unknown_count = 0U;
  std::map<std::uint32_t, std::pair<std::uint32_t, std::size_t>> unknown_samples;
};

SweepStats SweepModulePdata(const memory::Memory& mem, const kernel::XexModule& mod,
                            const std::string& label) {
  SweepStats stats{};
  stats.label = label;
  stats.function_count = mod.pdata_functions().size();

  for (const kernel::PdataFunction& fn : mod.pdata_functions()) {
    if (fn.begin_address == 0U || fn.end_address <= fn.begin_address) {
      continue;
    }
    const PpcFunctionCfg cfg = ScanFunction(mem, fn.begin_address, fn.end_address);
    stats.block_count += cfg.blocks.size();
    stats.instruction_count += cfg.instruction_count;
    stats.switch_table_count += cfg.switch_tables.size();
    stats.unknown_count += cfg.unknown_opcodes.size();
    for (const PpcUnknownOpcodeRecord& unk : cfg.unknown_opcodes) {
      auto& entry = stats.unknown_samples[unk.raw];
      if (entry.second == 0U) {
        entry.first = unk.pc;
      }
      ++entry.second;
    }
  }
  return stats;
}

void PrintSweepStats(const SweepStats& s) {
  std::cout << "[ppc-sweep] " << s.label << ": funcs=" << s.function_count
            << " blocks=" << s.block_count << " insns=" << s.instruction_count
            << " switches=" << s.switch_table_count << " unknown=" << s.unknown_count << "\n";
  if (!s.unknown_samples.empty()) {
    std::size_t printed = 0U;
    for (const auto& [raw, info] : s.unknown_samples) {
      const std::uint32_t primary = (raw >> 26U) & 0x3FU;
      const std::uint32_t xo10 = (raw >> 1U) & 0x3FFU;
      const std::uint32_t xo11 = raw & 0x7FFU;
      std::cout << "  UNKNOWN raw=0x" << std::hex << raw << " pc=0x" << info.first << std::dec
                << " count=" << info.second << " primary=" << primary << " xo10=" << xo10
                << " xo11=0x" << std::hex << xo11 << std::dec << "\n";
      if (++printed >= 40U) {
        break;
      }
    }
  }
}

TEST_CASE("PPC live read-only corpus decode and CFG sweep (env-gated)", "[ppc][live-corpus]") {
  const char* games_dir_env = std::getenv("XMETAL_LIVE_GAMES_DIR");
  const char* sysupdate_dir_env = std::getenv("XMETAL_LIVE_SYSTEM_UPDATE_DIR");
  if ((games_dir_env == nullptr || games_dir_env[0] == '\0') &&
      (sysupdate_dir_env == nullptr || sysupdate_dir_env[0] == '\0')) {
    SKIP("Set XMETAL_LIVE_GAMES_DIR / XMETAL_LIVE_SYSTEM_UPDATE_DIR to run live retail sweep");
  }

  std::uint64_t total_funcs = 0U;
  std::uint64_t total_blocks = 0U;
  std::uint64_t total_insns = 0U;
  std::uint64_t total_switches = 0U;
  std::uint64_t total_unknown = 0U;

  if (games_dir_env != nullptr && games_dir_env[0] != '\0') {
    const std::filesystem::path games_dir(games_dir_env);
    REQUIRE(std::filesystem::exists(games_dir));

    std::vector<std::filesystem::path> isos;
    for (const auto& entry : std::filesystem::directory_iterator(games_dir)) {
      if (entry.is_regular_file() && entry.path().extension() == ".iso") {
        isos.push_back(entry.path());
      }
    }
    std::ranges::sort(isos);
    REQUIRE_FALSE(isos.empty());

    for (const auto& iso_path : isos) {
      vfs::VirtualFileSystem vfs;
      const vfs::AutoMountResult mount =
          vfs.AutoMountPackage(iso_path, vfs::kCdromDevicePath, /*host_dir_read_only=*/true);
      REQUIRE(mount.status == vfs::VfsStatus::kSuccess);

      memory::Memory mem;
      REQUIRE(mem.Initialize());

      kernel::XexModule mod;
      const kernel::XexLoadResult res = mod.LoadFromVfs(R"(game:\default.xex)", vfs, &mem);
      REQUIRE(res.ok());
      REQUIRE_FALSE(mod.pdata_functions().empty());

      const SweepStats stats = SweepModulePdata(mem, mod, iso_path.filename().string());
      PrintSweepStats(stats);
      total_funcs += stats.function_count;
      total_blocks += stats.block_count;
      total_insns += stats.instruction_count;
      total_switches += stats.switch_table_count;
      total_unknown += stats.unknown_count;
    }
  }

  if (sysupdate_dir_env != nullptr && sysupdate_dir_env[0] != '\0') {
    const std::filesystem::path dash_path = std::filesystem::path(sysupdate_dir_env) / "dash.xex";
    REQUIRE(std::filesystem::exists(dash_path));

    memory::Memory mem;
    REQUIRE(mem.Initialize());

    kernel::XexModule mod;
    const kernel::XexLoadResult res = mod.LoadFromHostFile(dash_path, &mem);
    REQUIRE(res.ok());
    REQUIRE_FALSE(mod.pdata_functions().empty());

    const SweepStats stats = SweepModulePdata(mem, mod, "SystemUpdate/dash.xex");
    PrintSweepStats(stats);
    total_funcs += stats.function_count;
    total_blocks += stats.block_count;
    total_insns += stats.instruction_count;
    total_switches += stats.switch_table_count;
    total_unknown += stats.unknown_count;
  }

  std::cout << "[ppc-sweep] TOTAL: funcs=" << total_funcs << " blocks=" << total_blocks
            << " insns=" << total_insns << " switches=" << total_switches
            << " unknown=" << total_unknown << "\n";
  REQUIRE(total_unknown == 0U);
}

}  // namespace
}  // namespace xmetal::cpu::ppc
