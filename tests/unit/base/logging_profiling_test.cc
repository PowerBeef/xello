// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/base/logging.h"
#include "xmetal/base/profiling.h"

#include <catch2/catch_test_macros.hpp>
#include <filesystem>
#include <fstream>
#include <memory>
#include <spdlog/sinks/ringbuffer_sink.h>
#include <sstream>
#include <string>

TEST_CASE("Log categories, level parsing, os_log handles, and sinks work end-to-end",
          "[base][logging]") {
  using namespace xmetal::base;

  // Verify all 9 canonical categories and cached os_log_t handles.
  CHECK(LogCategoryName(LogCategory::kBase) == "base");
  CHECK(LogCategoryName(LogCategory::kMemory) == "memory");
  CHECK(LogCategoryName(LogCategory::kJit) == "jit");
  CHECK(LogCategoryName(LogCategory::kKernel) == "kernel");
  CHECK(LogCategoryName(LogCategory::kGpu) == "gpu");
  CHECK(LogCategoryName(LogCategory::kApu) == "apu");
  CHECK(LogCategoryName(LogCategory::kVfs) == "vfs");
  CHECK(LogCategoryName(LogCategory::kHid) == "hid");
  CHECK(LogCategoryName(LogCategory::kRuntime) == "runtime");

  for (std::size_t i = 0; i < log_category_count; ++i) {
    const auto cat = static_cast<LogCategory>(i);
    const os_log_t h1 = GetOsLogHandle(cat);
    const os_log_t h2 = GetOsLogHandle(cat);
    REQUIRE(h1 != nullptr);
    CHECK(h1 == h2);
  }

  // Level parsing, names, and spdlog mappings across all enum values.
  CHECK(LogCategoryName(LogCategory::kCount) == "base");
  CHECK(ParseLogLevel("trace") == LogLevel::kTrace);
  CHECK(ParseLogLevel("DEBUG") == LogLevel::kDebug);
  CHECK(ParseLogLevel("Info") == LogLevel::kInfo);
  CHECK(ParseLogLevel("warn") == LogLevel::kWarn);
  CHECK(ParseLogLevel("warning") == LogLevel::kWarn);
  CHECK(ParseLogLevel("ERROR") == LogLevel::kError);
  CHECK(ParseLogLevel("err") == LogLevel::kError);
  CHECK(ParseLogLevel("off") == LogLevel::kOff);
  CHECK(ParseLogLevel("none") == LogLevel::kOff);
  CHECK_FALSE(ParseLogLevel("bogus").has_value());
  CHECK(LogLevelName(LogLevel::kTrace) == "trace");
  CHECK(LogLevelName(LogLevel::kDebug) == "debug");
  CHECK(LogLevelName(LogLevel::kInfo) == "info");
  CHECK(LogLevelName(LogLevel::kWarn) == "warn");
  CHECK(LogLevelName(LogLevel::kError) == "error");
  CHECK(LogLevelName(LogLevel::kOff) == "off");
  CHECK(ToSpdlogLevel(LogLevel::kTrace) == spdlog::level::trace);
  CHECK(ToSpdlogLevel(LogLevel::kDebug) == spdlog::level::debug);
  CHECK(ToSpdlogLevel(LogLevel::kInfo) == spdlog::level::info);
  CHECK(ToSpdlogLevel(LogLevel::kWarn) == spdlog::level::warn);
  CHECK(ToSpdlogLevel(LogLevel::kError) == spdlog::level::err);
  CHECK(ToSpdlogLevel(LogLevel::kOff) == spdlog::level::off);

  // Lazy auto-init after ShutdownLogging + AddLogSink(nullptr) guard.
  ShutdownLogging();
  AddLogSink(nullptr);
  CHECK(GetLogger(LogCategory::kBase) != nullptr);
  ShutdownLogging();
  auto early_ring = std::make_shared<spdlog::sinks::ringbuffer_sink_mt>(8U);
  AddLogSink(early_ring);
  ClearExtraLogSinks();

  // File sink + custom ringbuffer sink + per-category filtering.
  const std::filesystem::path log_file =
      std::filesystem::temp_directory_path() / "xmetal_base_logging_test.log";
  std::error_code ec;
  std::filesystem::remove(log_file, ec);

  LogConfig config{};
  config.level = LogLevel::kInfo;
  config.enable_console = false;
  config.enable_os_log = true;
  config.file_path = log_file;
  config.truncate_file = true;
  InitLogging(config);

  auto ring_sink = std::make_shared<spdlog::sinks::ringbuffer_sink_mt>(32U);
  AddLogSink(ring_sink);

  CHECK(GetLogLevel() == LogLevel::kInfo);
  CHECK(IsOsLogEnabled());

  // Trace/Debug filtered out at Info; Info/Warn/Error captured.
  XMETAL_LOG_TRACE(LogCategory::kBase, "hidden_trace {}", 1);
  XMETAL_LOG_DEBUG(LogCategory::kBase, "hidden_debug {}", 2);
  XMETAL_LOG_INFO(LogCategory::kBase, "visible_info {}", 42);
  XMETAL_LOG_WARN(LogCategory::kMemory, "visible_warn");
  XMETAL_LOG_ERROR(LogCategory::kGpu, "visible_error 0x{:X}", 0xCAFEU);

  // Per-category override enables debug for kJit only.
  SetCategoryLogLevel(LogCategory::kJit, LogLevel::kDebug);
  CHECK(GetCategoryLogLevel(LogCategory::kJit) == LogLevel::kDebug);
  CHECK(GetCategoryLogLevel(LogCategory::kBase) == LogLevel::kInfo);
  XMETAL_LOG_DEBUG(LogCategory::kJit, "jit_debug_ok");
  XMETAL_LOG_DEBUG(LogCategory::kBase, "base_debug_still_filtered");

  SetOsLogEnabled(false);
  CHECK_FALSE(IsOsLogEnabled());
  LogRaw(LogCategory::kRuntime, LogLevel::kInfo, "raw_runtime_message");
  SetOsLogEnabled(true);

  // Verify SetLogLevel updates all categories globally, emits trace logs, and respects kOff.
  SetLogLevel(LogLevel::kTrace);
  CHECK(GetLogLevel() == LogLevel::kTrace);
  CHECK(GetCategoryLogLevel(LogCategory::kVfs) == LogLevel::kTrace);
  XMETAL_LOG_TRACE(LogCategory::kVfs, "trace_now_visible {}", 7);

  SetLogLevel(LogLevel::kOff);
  CHECK_FALSE(ShouldLog(LogCategory::kBase, LogLevel::kError));
  LogMessage(LogCategory::kBase, LogLevel::kError, "suppressed_by_off");
  LogRaw(LogCategory::kBase, LogLevel::kError, "raw_suppressed_by_off");
  SetLogLevel(LogLevel::kInfo);
  FlushLogs();

  const auto messages = ring_sink->last_formatted();
  REQUIRE(messages.size() == 6U);
  CHECK(messages[0].find("visible_info 42") != std::string::npos);
  CHECK(messages[1].find("visible_warn") != std::string::npos);
  CHECK(messages[2].find("visible_error 0xCAFE") != std::string::npos);
  CHECK(messages[3].find("jit_debug_ok") != std::string::npos);
  CHECK(messages[4].find("raw_runtime_message") != std::string::npos);
  CHECK(messages[5].find("trace_now_visible 7") != std::string::npos);

  // Verify file sink persisted output.
  {
    std::ifstream in(log_file);
    REQUIRE(in.is_open());
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string contents = ss.str();
    CHECK(contents.find("visible_info 42") != std::string::npos);
    CHECK(contents.find("visible_error 0xCAFE") != std::string::npos);
  }

  // Re-init with console sink enabled (append mode) while preserving extra sinks.
  config.enable_console = true;
  config.truncate_file = false;
  config.level = LogLevel::kError;
  InitLogging(config);
  FlushLogs();

  ClearExtraLogSinks();
  ShutdownLogging();
  std::filesystem::remove(log_file, ec);
}

TEST_CASE("ScopedSignpost and XMETAL_SIGNPOST_SCOPE manage RAII intervals safely",
          "[base][profiling]") {
  using namespace xmetal::base;

  SetSignpostsEnabled(false);
  CHECK_FALSE(AreSignpostsEnabled());
  {
    ScopedSignpost disabled_scope(LogCategory::kBase, "DisabledScope");
    CHECK_FALSE(disabled_scope.IsActive());
    CHECK(disabled_scope.Id() == OS_SIGNPOST_ID_NULL);
    XMETAL_SIGNPOST_SCOPE(LogCategory::kBase, "DisabledLiteralScope");
    XMETAL_SIGNPOST_EVENT(LogCategory::kBase, "DisabledLiteralEvent");
  }

  SetSignpostsEnabled(true);
  CHECK(AreSignpostsEnabled());
  {
    ScopedSignpost scope(LogCategory::kGpu, "DirectSignpostInterval");
    const bool expected_active = os_signpost_enabled(GetOsLogHandle(LogCategory::kGpu));
    CHECK(scope.IsActive() == expected_active);
    if (expected_active) {
      CHECK(scope.Id() != OS_SIGNPOST_ID_NULL);
      CHECK(scope.Id() != OS_SIGNPOST_ID_INVALID);
    }

    // Move construction and move assignment transfer ownership cleanly.
    ScopedSignpost moved_scope(std::move(scope));
    CHECK_FALSE(scope.IsActive());
    CHECK(moved_scope.IsActive() == expected_active);

    ScopedSignpost assigned_scope(LogCategory::kBase, "ReplacedInterval");
    assigned_scope = std::move(moved_scope);
    CHECK_FALSE(moved_scope.IsActive());
    CHECK(assigned_scope.IsActive() == expected_active);

    // Explicit early end is idempotent.
    assigned_scope.End();
    CHECK_FALSE(assigned_scope.IsActive());
    assigned_scope.End();
    CHECK_FALSE(assigned_scope.IsActive());
  }

  // Macro literal-name scope and point-in-time events.
  {
    XMETAL_SIGNPOST_SCOPE(LogCategory::kBase, "LiteralSignpostScope");
    XMETAL_SIGNPOST_EVENT(LogCategory::kBase, "LiteralSignpostEventNoArgs");
    XMETAL_SIGNPOST_EVENT(LogCategory::kBase, "LiteralSignpostEventFormatted", "count=%d", 7);
  }
}
