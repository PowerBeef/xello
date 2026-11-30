// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <os/log.h>
#include <spdlog/common.h>
#include <spdlog/logger.h>
#include <spdlog/sinks/sink.h>
#include <string_view>
#include <utility>

namespace xmetal::base {

inline constexpr const char* log_subsystem = "com.xmetal.emulator";

enum class LogCategory : std::uint8_t {
  kBase = 0,
  kMemory = 1,
  kJit = 2,
  kKernel = 3,
  kGpu = 4,
  kApu = 5,
  kVfs = 6,
  kHid = 7,
  kRuntime = 8,
  kCount = 9,
};

inline constexpr std::size_t log_category_count = static_cast<std::size_t>(LogCategory::kCount);

enum class LogLevel : std::uint8_t {
  kTrace = 0,
  kDebug = 1,
  kInfo = 2,
  kWarn = 3,
  kError = 4,
  kOff = 5,
};

struct LogConfig {
  LogLevel level = LogLevel::kInfo;
  bool enable_console = true;
  bool enable_os_log = true;
  std::filesystem::path file_path{};
  bool truncate_file = false;
};

[[nodiscard]] constexpr std::string_view LogCategoryName(LogCategory category) noexcept {
  switch (category) {
    case LogCategory::kBase:
      return "base";
    case LogCategory::kMemory:
      return "memory";
    case LogCategory::kJit:
      return "jit";
    case LogCategory::kKernel:
      return "kernel";
    case LogCategory::kGpu:
      return "gpu";
    case LogCategory::kApu:
      return "apu";
    case LogCategory::kVfs:
      return "vfs";
    case LogCategory::kHid:
      return "hid";
    case LogCategory::kRuntime:
      return "runtime";
    case LogCategory::kCount:
      break;
  }
  return "base";
}

[[nodiscard]] constexpr std::string_view LogLevelName(LogLevel level) noexcept {
  switch (level) {
    case LogLevel::kTrace:
      return "trace";
    case LogLevel::kDebug:
      return "debug";
    case LogLevel::kInfo:
      return "info";
    case LogLevel::kWarn:
      return "warn";
    case LogLevel::kError:
      return "error";
    case LogLevel::kOff:
      return "off";
  }
  return "info";
}

[[nodiscard]] constexpr spdlog::level::level_enum ToSpdlogLevel(LogLevel level) noexcept {
  switch (level) {
    case LogLevel::kTrace:
      return spdlog::level::trace;
    case LogLevel::kDebug:
      return spdlog::level::debug;
    case LogLevel::kInfo:
      return spdlog::level::info;
    case LogLevel::kWarn:
      return spdlog::level::warn;
    case LogLevel::kError:
      return spdlog::level::err;
    case LogLevel::kOff:
      return spdlog::level::off;
  }
  return spdlog::level::info;
}

[[nodiscard]] std::optional<LogLevel> ParseLogLevel(std::string_view text) noexcept;

void InitLogging(const LogConfig& config = {});
void ShutdownLogging();

void SetLogLevel(LogLevel level) noexcept;
void SetCategoryLogLevel(LogCategory category, LogLevel level) noexcept;
[[nodiscard]] LogLevel GetLogLevel() noexcept;
[[nodiscard]] LogLevel GetCategoryLogLevel(LogCategory category) noexcept;
[[nodiscard]] bool ShouldLog(LogCategory category, LogLevel level) noexcept;

void SetOsLogEnabled(bool enabled) noexcept;
[[nodiscard]] bool IsOsLogEnabled() noexcept;

void AddLogSink(const spdlog::sink_ptr& sink);
void ClearExtraLogSinks();
void FlushLogs();

[[nodiscard]] os_log_t GetOsLogHandle(LogCategory category) noexcept;
[[nodiscard]] std::shared_ptr<spdlog::logger> GetLogger(LogCategory category);

void LogRaw(LogCategory category, LogLevel level, std::string_view message);

template <typename... Args>
inline void LogMessage(LogCategory category, LogLevel level, spdlog::format_string_t<Args...> fmt,
                       Args&&... args) {
  if (!ShouldLog(category, level)) {
    return;
  }
  if (auto logger = GetLogger(category)) {
    logger->log(ToSpdlogLevel(level), fmt, std::forward<Args>(args)...);
  }
}

// Runtime signpost enablement control (consumed by profiling.h).
void SetSignpostsEnabled(bool enabled) noexcept;
[[nodiscard]] bool AreSignpostsEnabled() noexcept;

}  // namespace xmetal::base

#define XMETAL_LOG_TRACE(category, ...)                                                      \
  do {                                                                                       \
    if (::xmetal::base::ShouldLog((category), ::xmetal::base::LogLevel::kTrace)) {           \
      ::xmetal::base::LogMessage((category), ::xmetal::base::LogLevel::kTrace, __VA_ARGS__); \
    }                                                                                        \
  } while (false)

#define XMETAL_LOG_DEBUG(category, ...)                                                      \
  do {                                                                                       \
    if (::xmetal::base::ShouldLog((category), ::xmetal::base::LogLevel::kDebug)) {           \
      ::xmetal::base::LogMessage((category), ::xmetal::base::LogLevel::kDebug, __VA_ARGS__); \
    }                                                                                        \
  } while (false)

#define XMETAL_LOG_INFO(category, ...)                                                      \
  do {                                                                                      \
    if (::xmetal::base::ShouldLog((category), ::xmetal::base::LogLevel::kInfo)) {           \
      ::xmetal::base::LogMessage((category), ::xmetal::base::LogLevel::kInfo, __VA_ARGS__); \
    }                                                                                       \
  } while (false)

#define XMETAL_LOG_WARN(category, ...)                                                      \
  do {                                                                                      \
    if (::xmetal::base::ShouldLog((category), ::xmetal::base::LogLevel::kWarn)) {           \
      ::xmetal::base::LogMessage((category), ::xmetal::base::LogLevel::kWarn, __VA_ARGS__); \
    }                                                                                       \
  } while (false)

#define XMETAL_LOG_ERROR(category, ...)                                                      \
  do {                                                                                       \
    if (::xmetal::base::ShouldLog((category), ::xmetal::base::LogLevel::kError)) {           \
      ::xmetal::base::LogMessage((category), ::xmetal::base::LogLevel::kError, __VA_ARGS__); \
    }                                                                                        \
  } while (false)
