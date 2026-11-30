// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/base/logging.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <mutex>
#include <spdlog/sinks/base_sink.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <string>
#include <vector>

namespace xmetal::base {

namespace {

constexpr std::size_t CategoryIndex(LogCategory category) noexcept {
  const auto index = static_cast<std::size_t>(category);
  return index < log_category_count ? index : 0U;
}

constexpr os_log_type_t ToOsLogType(spdlog::level::level_enum level) noexcept {
  switch (level) {
    case spdlog::level::trace:
    case spdlog::level::debug:
      return OS_LOG_TYPE_DEBUG;
    case spdlog::level::info:
      return OS_LOG_TYPE_INFO;
    case spdlog::level::warn:
      return OS_LOG_TYPE_DEFAULT;
    case spdlog::level::err:
      return OS_LOG_TYPE_ERROR;
    case spdlog::level::critical:
      return OS_LOG_TYPE_FAULT;
    case spdlog::level::off:
    case spdlog::level::n_levels:
      break;
  }
  return OS_LOG_TYPE_DEFAULT;
}

constexpr const char* LogCategoryCStr(LogCategory category) noexcept {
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

bool EqualsIgnoreCaseAscii(std::string_view lhs, std::string_view rhs) noexcept {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (std::size_t i = 0; i < lhs.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(lhs[i])) !=
        std::tolower(static_cast<unsigned char>(rhs[i]))) {
      return false;
    }
  }
  return true;
}

class OsLogSink final : public spdlog::sinks::base_sink<std::mutex> {
 public:
  explicit OsLogSink(LogCategory category) noexcept : category_(category) {}

 protected:
  void sink_it_(const spdlog::details::log_msg& msg) override {
    if (!IsOsLogEnabled()) {
      return;
    }
    const os_log_t handle = GetOsLogHandle(category_);
    const os_log_type_t type = ToOsLogType(msg.level);
    if (!os_log_type_enabled(handle, type)) {
      return;
    }
    const std::string payload(msg.payload.data(), msg.payload.size());
    os_log_with_type(handle, type, "%{public}s", payload.c_str());
  }

  void flush_() override {}

 private:
  LogCategory category_;
};

struct LoggingState {
  std::mutex mutex;
  bool initialized = false;
  LogConfig config{};
  std::atomic<std::uint8_t> global_level{static_cast<std::uint8_t>(LogLevel::kInfo)};
  std::array<std::atomic<std::uint8_t>, log_category_count> category_levels{};
  std::atomic<bool> os_log_enabled{true};
  std::atomic<bool> signposts_enabled{true};

  std::once_flag os_log_once;
  std::array<os_log_t, log_category_count> os_log_handles{};

  spdlog::sink_ptr console_sink;
  spdlog::sink_ptr file_sink;
  std::vector<spdlog::sink_ptr> extra_sinks;
  std::array<std::shared_ptr<spdlog::logger>, log_category_count> loggers{};

  LoggingState() {
    for (auto& lvl : category_levels) {
      lvl.store(static_cast<std::uint8_t>(LogLevel::kInfo), std::memory_order_relaxed);
    }
  }
};

LoggingState& State() noexcept {
  static LoggingState state;
  return state;
}

void EnsureOsLogHandlesInitialized(LoggingState& state) noexcept {
  std::call_once(state.os_log_once, [&state]() {
    for (std::size_t i = 0; i < log_category_count; ++i) {
      const auto category = static_cast<LogCategory>(i);
      state.os_log_handles[i] = os_log_create(log_subsystem, LogCategoryCStr(category));
    }
  });
}

void RebuildLoggersLocked(LoggingState& state) {
  EnsureOsLogHandlesInitialized(state);

  state.console_sink.reset();
  state.file_sink.reset();

  if (state.config.enable_console) {
    state.console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    state.console_sink->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%n] [%^%l%$] %v");
  }

  if (!state.config.file_path.empty()) {
    std::error_code ec;
    const auto parent = state.config.file_path.parent_path();
    if (!parent.empty()) {
      std::filesystem::create_directories(parent, ec);
    }
    state.file_sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>(
        state.config.file_path.string(), state.config.truncate_file);
    state.file_sink->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%n] [%l] %v");
  }

  for (std::size_t i = 0; i < log_category_count; ++i) {
    const auto category = static_cast<LogCategory>(i);
    std::vector<spdlog::sink_ptr> sinks;
    sinks.reserve(2U + state.extra_sinks.size() + 1U);
    if (state.console_sink) {
      sinks.push_back(state.console_sink);
    }
    if (state.file_sink) {
      sinks.push_back(state.file_sink);
    }
    sinks.push_back(std::make_shared<OsLogSink>(category));
    for (const auto& extra : state.extra_sinks) {
      if (extra) {
        sinks.push_back(extra);
      }
    }

    auto logger = std::make_shared<spdlog::logger>(std::string(LogCategoryName(category)),
                                                   sinks.begin(), sinks.end());
    const auto level =
        static_cast<LogLevel>(state.category_levels[i].load(std::memory_order_relaxed));
    logger->set_level(ToSpdlogLevel(level));
    logger->flush_on(spdlog::level::err);
    state.loggers[i] = std::move(logger);
  }

  state.initialized = true;
}

}  // namespace

std::optional<LogLevel> ParseLogLevel(std::string_view text) noexcept {
  if (EqualsIgnoreCaseAscii(text, "trace")) {
    return LogLevel::kTrace;
  }
  if (EqualsIgnoreCaseAscii(text, "debug")) {
    return LogLevel::kDebug;
  }
  if (EqualsIgnoreCaseAscii(text, "info")) {
    return LogLevel::kInfo;
  }
  if (EqualsIgnoreCaseAscii(text, "warn") || EqualsIgnoreCaseAscii(text, "warning")) {
    return LogLevel::kWarn;
  }
  if (EqualsIgnoreCaseAscii(text, "error") || EqualsIgnoreCaseAscii(text, "err")) {
    return LogLevel::kError;
  }
  if (EqualsIgnoreCaseAscii(text, "off") || EqualsIgnoreCaseAscii(text, "none")) {
    return LogLevel::kOff;
  }
  return std::nullopt;
}

void InitLogging(const LogConfig& config) {
  auto& state = State();
  std::scoped_lock lock(state.mutex);
  state.config = config;
  state.global_level.store(static_cast<std::uint8_t>(config.level), std::memory_order_relaxed);
  for (auto& lvl : state.category_levels) {
    lvl.store(static_cast<std::uint8_t>(config.level), std::memory_order_relaxed);
  }
  state.os_log_enabled.store(config.enable_os_log, std::memory_order_relaxed);
  RebuildLoggersLocked(state);
}

void ShutdownLogging() {
  auto& state = State();
  std::scoped_lock lock(state.mutex);
  for (auto& logger : state.loggers) {
    if (logger) {
      logger->flush();
      logger.reset();
    }
  }
  state.console_sink.reset();
  state.file_sink.reset();
  state.extra_sinks.clear();
  state.initialized = false;
}

void SetLogLevel(LogLevel level) noexcept {
  auto& state = State();
  std::scoped_lock lock(state.mutex);
  state.global_level.store(static_cast<std::uint8_t>(level), std::memory_order_relaxed);
  state.config.level = level;
  const auto spd_level = ToSpdlogLevel(level);
  for (std::size_t i = 0; i < log_category_count; ++i) {
    state.category_levels[i].store(static_cast<std::uint8_t>(level), std::memory_order_relaxed);
    if (state.loggers[i]) {
      state.loggers[i]->set_level(spd_level);
    }
  }
}

void SetCategoryLogLevel(LogCategory category, LogLevel level) noexcept {
  auto& state = State();
  const std::size_t idx = CategoryIndex(category);
  std::scoped_lock lock(state.mutex);
  state.category_levels[idx].store(static_cast<std::uint8_t>(level), std::memory_order_relaxed);
  if (state.loggers[idx]) {
    state.loggers[idx]->set_level(ToSpdlogLevel(level));
  }
}

LogLevel GetLogLevel() noexcept {
  return static_cast<LogLevel>(State().global_level.load(std::memory_order_relaxed));
}

LogLevel GetCategoryLogLevel(LogCategory category) noexcept {
  const std::size_t idx = CategoryIndex(category);
  return static_cast<LogLevel>(State().category_levels[idx].load(std::memory_order_relaxed));
}

bool ShouldLog(LogCategory category, LogLevel level) noexcept {
  const auto threshold = GetCategoryLogLevel(category);
  return threshold != LogLevel::kOff &&
         static_cast<std::uint8_t>(level) >= static_cast<std::uint8_t>(threshold);
}

void SetOsLogEnabled(bool enabled) noexcept {
  State().os_log_enabled.store(enabled, std::memory_order_relaxed);
}

bool IsOsLogEnabled() noexcept {
  return State().os_log_enabled.load(std::memory_order_relaxed);
}

void AddLogSink(const spdlog::sink_ptr& sink) {
  if (!sink) {
    return;
  }
  auto& state = State();
  std::scoped_lock lock(state.mutex);
  if (!state.initialized) {
    RebuildLoggersLocked(state);
  }
  state.extra_sinks.push_back(sink);
  for (auto& logger : state.loggers) {
    if (logger) {
      logger->sinks().push_back(sink);
    }
  }
}

void ClearExtraLogSinks() {
  auto& state = State();
  std::scoped_lock lock(state.mutex);
  state.extra_sinks.clear();
  if (state.initialized) {
    RebuildLoggersLocked(state);
  }
}

void FlushLogs() {
  auto& state = State();
  std::scoped_lock lock(state.mutex);
  for (auto& logger : state.loggers) {
    if (logger) {
      logger->flush();
    }
  }
}

os_log_t GetOsLogHandle(LogCategory category) noexcept {
  auto& state = State();
  EnsureOsLogHandlesInitialized(state);
  return state.os_log_handles[CategoryIndex(category)];
}

std::shared_ptr<spdlog::logger> GetLogger(LogCategory category) {
  auto& state = State();
  std::scoped_lock lock(state.mutex);
  if (!state.initialized) {
    RebuildLoggersLocked(state);
  }
  return state.loggers[CategoryIndex(category)];
}

void LogRaw(LogCategory category, LogLevel level, std::string_view message) {
  if (!ShouldLog(category, level)) {
    return;
  }
  if (auto logger = GetLogger(category)) {
    logger->log(ToSpdlogLevel(level), "{}", message);
  }
}

void SetSignpostsEnabled(bool enabled) noexcept {
  State().signposts_enabled.store(enabled, std::memory_order_relaxed);
}

bool AreSignpostsEnabled() noexcept {
  return State().signposts_enabled.load(std::memory_order_relaxed);
}

}  // namespace xmetal::base
