// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/kernel/xex_headers.h"
#include "xello/kernel/xex_module.h"
#include "xello/memory/memory.h"
#include "xello/runtime/emulator.h"
#include "xello/vfs/virtual_file_system.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xello::cli {

inline constexpr std::uint32_t k_aot_bench_default_batches = 7000U;

// ============================================================================
// Pure CLI Argument Parsing & Backend Selection
// ============================================================================

struct CliParsedArgs {
  bool show_version = false;
  bool show_host_info = false;
  bool show_help = false;
  bool full_mode = false;
  bool run_cmd = false;
  bool run_ppc_cmd = false;
  std::string bench_name = "all";
  std::uint32_t bench_threads = 6U;
  std::uint32_t bench_duration_ms = 1500U;
  std::optional<std::string> benchmark_aot_mode;
  std::uint32_t benchmark_aot_batches = k_aot_bench_default_batches;
  std::string gpu_backend_arg = "null";
  bool gpu_backend_explicit = false;
  std::string audio_backend_arg = "null";
  bool audio_backend_explicit = false;
  std::string input_backend_arg = "null";
  bool input_backend_explicit = false;
  std::optional<std::int64_t> capture_frame_opt;
  std::optional<std::filesystem::path> capture_output_opt;
  std::optional<std::uint32_t> timeout_ms_opt;
  std::optional<std::filesystem::path> run_target_path;
  std::optional<std::filesystem::path> dlc_dir;
  std::optional<std::filesystem::path> profiles_dir;
  std::optional<std::filesystem::path> patches_dir;
  std::optional<std::filesystem::path> vfs_dump_path;
  std::optional<std::filesystem::path> games_dir;
  std::optional<std::filesystem::path> system_update_dir;
  std::optional<std::filesystem::path> title_path;
  std::optional<std::filesystem::path> playtest_script;
  std::vector<std::uint32_t> playtest_swap_checkpoints;
  std::optional<std::filesystem::path> playtest_ref_spec;
  std::optional<std::filesystem::path> playtest_out;
  std::optional<std::filesystem::path> playtest_golden_dir;
  std::optional<std::filesystem::path> playtest_disc2;
  std::uint32_t playtest_max_ms = 8000U;
  bool playtest_max_ms_explicit = false;
  std::string playtest_gpu_arg = "metal4";
  bool playtest_gpu_explicit = false;
  bool playtest_capture_gputrace_on_error = false;
  bool playtest_ab_tier_a = false;
  bool headless_flag = false;
  bool verify_golden = false;
  std::optional<std::filesystem::path> fixtures_dir;
  std::string verify_suite_name;
  bool json_output = false;
  std::optional<std::filesystem::path> report_json;
  std::optional<std::filesystem::path> baseline_dir;
  std::optional<std::filesystem::path> config_override;
  std::string stage;
  std::vector<std::string_view> cvar_cli_args;
};

struct CliParseResult {
  bool ok = false;
  bool print_usage_on_error = false;
  std::string error_message;
  CliParsedArgs args{};
};

[[nodiscard]] CliParseResult ParseCliArgs(std::span<const std::string_view> argv_no_prog);

[[nodiscard]] bool IsValidGpuBackendArg(std::string_view value) noexcept;
[[nodiscard]] xello::runtime::GpuBackendKind ParseGpuBackend(std::string_view value) noexcept;
[[nodiscard]] bool IsValidAudioBackendArg(std::string_view value) noexcept;
[[nodiscard]] xello::runtime::AudioBackendKind ParseAudioBackend(std::string_view value) noexcept;
[[nodiscard]] bool IsValidInputBackendArg(std::string_view value) noexcept;
[[nodiscard]] xello::runtime::InputBackendKind ParseInputBackend(std::string_view value) noexcept;

// ============================================================================
// Shared CLI Utilities (defined in cli_args.cc)
// ============================================================================

[[nodiscard]] std::string ToLowerAscii(std::string_view input);
[[nodiscard]] bool EqualsIgnoreCaseAscii(std::string_view lhs, std::string_view rhs) noexcept;
[[nodiscard]] std::string Hex32(std::uint32_t value);
[[nodiscard]] std::string Hex32Plain(std::uint32_t value);
[[nodiscard]] std::string Hex64(std::uint64_t value);
[[nodiscard]] std::string JsonEscape(std::string_view text);
void CountVfsEntries(const xello::vfs::VfsEntry* entry, std::size_t* files, std::size_t* dirs);
[[nodiscard]] std::string FindPrimaryXexVfsPath(const xello::vfs::VirtualFileSystem& vfs,
                                                const xello::vfs::VfsDevice* device);
[[nodiscard]] bool WriteTextFile(const std::filesystem::path& path, const std::string& contents);
[[nodiscard]] bool IsSupportedGameDirectory(const std::filesystem::path& dir);
[[nodiscard]] double ComputePercentileSorted(std::vector<double> samples, double pct) noexcept;
[[nodiscard]] std::filesystem::path ResolveProfilesDir(
    const std::optional<std::filesystem::path>& explicit_dir,
    const std::optional<std::filesystem::path>& games_dir);

void PrintVersion();
void PrintHostInfo();
void PrintUsage();

[[nodiscard]] bool VerifyLiveMetal4ForExplicitCliFlag(std::string_view flag_label);
[[nodiscard]] bool EnsureEmulatorHasLiveMetal4IfRequested(
    const xello::runtime::Emulator& emulator, const xello::runtime::EmulatorConfig& emu_config,
    std::string_view context_label);
[[nodiscard]] std::string SerializeBootReportJson(const xello::runtime::BootReport& report,
                                                  int indent_spaces);
void PrintBootReportSummary(std::string_view label, const xello::runtime::BootReport& report);

// ============================================================================
// Stage Runners (split across cli_corpus_smoke.cc, cli_gpu_audio_stages.cc, cli_aot_bench.cc)
// ============================================================================

[[nodiscard]] int RunVfsDump(const std::filesystem::path& target_path);
[[nodiscard]] int RunGamesDirHarness(const std::filesystem::path& games_dir, bool full_mode,
                                     const std::optional<std::filesystem::path>& report_json,
                                     const std::optional<std::filesystem::path>& baseline_dir,
                                     const xello::memory::MemoryConfig& mem_cfg,
                                     const xello::kernel::XexKeyRing& key_ring);
[[nodiscard]] int RunSystemUpdateHarness(const std::filesystem::path& update_dir, bool full_mode,
                                         const std::optional<std::filesystem::path>& report_json,
                                         const std::optional<std::filesystem::path>& baseline_dir,
                                         const xello::memory::MemoryConfig& mem_cfg,
                                         const xello::kernel::XexKeyRing& key_ring);
[[nodiscard]] int RunGamesDirPpcScan(const std::filesystem::path& games_dir, bool full_mode,
                                     const std::optional<std::filesystem::path>& report_json,
                                     const std::optional<std::filesystem::path>& baseline_dir,
                                     const xello::memory::MemoryConfig& mem_cfg,
                                     const xello::kernel::XexKeyRing& key_ring);
[[nodiscard]] int RunSystemUpdatePpcScan(const std::filesystem::path& update_dir, bool full_mode,
                                         const std::optional<std::filesystem::path>& report_json,
                                         const std::optional<std::filesystem::path>& baseline_dir,
                                         const xello::memory::MemoryConfig& mem_cfg,
                                         const xello::kernel::XexKeyRing& key_ring);
[[nodiscard]] int RunSingleTitle(const std::filesystem::path& target_path,
                                 const xello::runtime::EmulatorConfig& emu_config,
                                 std::uint32_t timeout_ms,
                                 const std::optional<std::filesystem::path>& report_json);
[[nodiscard]] int RunGamesDirKernelBoot(const std::filesystem::path& games_dir, bool full_mode,
                                        const xello::runtime::EmulatorConfig& emu_config,
                                        std::uint32_t timeout_ms,
                                        const std::optional<std::filesystem::path>& report_json,
                                        const std::optional<std::filesystem::path>& baseline_dir);

[[nodiscard]] int RunGamesDirShaderSweep(const std::filesystem::path& games_dir, bool full_mode,
                                         const std::optional<std::filesystem::path>& report_json,
                                         const std::optional<std::filesystem::path>& baseline_dir,
                                         const xello::memory::MemoryConfig& mem_cfg,
                                         const xello::kernel::XexKeyRing& key_ring);
[[nodiscard]] int RunGamesDirFrameCapture(const std::filesystem::path& games_dir, bool full_mode,
                                          const xello::runtime::EmulatorConfig& emu_config,
                                          std::uint32_t timeout_ms,
                                          const std::optional<std::filesystem::path>& report_json,
                                          const std::optional<std::filesystem::path>& baseline_dir);
[[nodiscard]] int RunGamesDirAudioSoak(const std::filesystem::path& games_dir, bool full_mode,
                                       const xello::runtime::EmulatorConfig& emu_config,
                                       std::uint32_t timeout_ms,
                                       const std::optional<std::filesystem::path>& report_json,
                                       const std::optional<std::filesystem::path>& baseline_dir);
[[nodiscard]] int RunGamesDirGpuAccuracy(const std::filesystem::path& games_dir, bool full_mode,
                                         const std::filesystem::path& profiles_dir,
                                         const std::optional<std::filesystem::path>& report_json,
                                         const std::optional<std::filesystem::path>& baseline_dir,
                                         const xello::memory::MemoryConfig& mem_cfg,
                                         const xello::kernel::XexKeyRing& key_ring);

[[nodiscard]] int RunPpcBenchmarks(const std::string& bench_name, std::uint32_t thread_count,
                                   std::uint32_t duration_ms,
                                   const xello::memory::MemoryConfig& mem_cfg);
[[nodiscard]] int RunBenchmarkAot(std::string_view mode, std::uint32_t batches,
                                  const xello::memory::MemoryConfig& mem_cfg);
[[nodiscard]] int RunGamesDirFullSoak(const std::filesystem::path& games_dir, bool full_mode,
                                      const std::optional<std::filesystem::path>& report_json,
                                      const std::optional<std::filesystem::path>& baseline_dir,
                                      const xello::memory::MemoryConfig& mem_cfg,
                                      const xello::kernel::XexKeyRing& key_ring);

}  // namespace xello::cli
