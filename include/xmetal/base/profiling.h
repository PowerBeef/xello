// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/base/logging.h"

#include <os/log.h>
#include <os/signpost.h>
#include <utility>

namespace xmetal::base {

// RAII os_signpost interval scope backed by os_signpost_id_generate and
// os_signpost_interval_begin / os_signpost_interval_end.
//
// Two usage modes:
//   1. Literal-named interval (preferred for Instruments tracks):
//        XMETAL_SIGNPOST_SCOPE(LogCategory::kGpu, "RenderPass");
//   2. Direct RAII object with runtime or literal name:
//        ScopedSignpost scope(LogCategory::kVfs, "MountDiscImage");
class ScopedSignpost {
 public:
  using EndCallback = void (*)(os_log_t, os_signpost_id_t) noexcept;

  explicit ScopedSignpost(LogCategory category, const char* name) noexcept : name_(name) {
    if (!AreSignpostsEnabled()) {
      return;
    }
    const os_log_t handle = GetOsLogHandle(category);
    if (!os_signpost_enabled(handle)) {
      return;
    }
    const os_signpost_id_t generated = os_signpost_id_generate(handle);
    if (generated == OS_SIGNPOST_ID_NULL || generated == OS_SIGNPOST_ID_INVALID) {
      return;
    }
    log_ = handle;
    id_ = generated;
    active_ = true;
    os_signpost_interval_begin(log_, id_, "XMetalInterval", "%{public}s",
                               name_ != nullptr ? name_ : "");
  }

  ScopedSignpost(os_log_t log, os_signpost_id_t id, EndCallback end_callback) noexcept
      : log_(log),
        id_(id),
        end_callback_(end_callback),
        active_(log != nullptr && id != OS_SIGNPOST_ID_NULL && id != OS_SIGNPOST_ID_INVALID &&
                end_callback != nullptr) {}

  ScopedSignpost(const ScopedSignpost&) = delete;
  ScopedSignpost& operator=(const ScopedSignpost&) = delete;

  ScopedSignpost(ScopedSignpost&& other) noexcept
      : log_(std::exchange(other.log_, nullptr)),
        id_(std::exchange(other.id_, OS_SIGNPOST_ID_NULL)),
        name_(std::exchange(other.name_, nullptr)),
        end_callback_(std::exchange(other.end_callback_, nullptr)),
        active_(std::exchange(other.active_, false)) {}

  ScopedSignpost& operator=(ScopedSignpost&& other) noexcept {
    if (this != &other) {
      End();
      log_ = std::exchange(other.log_, nullptr);
      id_ = std::exchange(other.id_, OS_SIGNPOST_ID_NULL);
      name_ = std::exchange(other.name_, nullptr);
      end_callback_ = std::exchange(other.end_callback_, nullptr);
      active_ = std::exchange(other.active_, false);
    }
    return *this;
  }

  ~ScopedSignpost() noexcept { End(); }

  void End() noexcept {
    if (!active_) {
      return;
    }
    if (end_callback_ != nullptr) {
      end_callback_(log_, id_);
    } else {
      os_signpost_interval_end(log_, id_, "XMetalInterval", "%{public}s",
                               name_ != nullptr ? name_ : "");
    }
    active_ = false;
    log_ = nullptr;
    id_ = OS_SIGNPOST_ID_NULL;
    end_callback_ = nullptr;
  }

  [[nodiscard]] bool IsActive() const noexcept { return active_; }
  [[nodiscard]] os_signpost_id_t Id() const noexcept { return id_; }

 private:
  os_log_t log_ = nullptr;
  os_signpost_id_t id_ = OS_SIGNPOST_ID_NULL;
  const char* name_ = nullptr;
  EndCallback end_callback_ = nullptr;
  bool active_ = false;
};

namespace detail {

using SignpostBeginCallback = void (*)(os_log_t, os_signpost_id_t) noexcept;
using SignpostEndCallback = void (*)(os_log_t, os_signpost_id_t) noexcept;

[[nodiscard]] inline ScopedSignpost MakeLiteralSignpostScope(LogCategory category,
                                                             SignpostBeginCallback begin_fn,
                                                             SignpostEndCallback end_fn) noexcept {
  if (!AreSignpostsEnabled() || begin_fn == nullptr || end_fn == nullptr) {
    return ScopedSignpost(nullptr, OS_SIGNPOST_ID_NULL, nullptr);
  }
  const os_log_t handle = GetOsLogHandle(category);
  if (!os_signpost_enabled(handle)) {
    return ScopedSignpost(nullptr, OS_SIGNPOST_ID_NULL, nullptr);
  }
  const os_signpost_id_t id = os_signpost_id_generate(handle);
  if (id == OS_SIGNPOST_ID_NULL || id == OS_SIGNPOST_ID_INVALID) {
    return ScopedSignpost(nullptr, OS_SIGNPOST_ID_NULL, nullptr);
  }
  begin_fn(handle, id);
  return ScopedSignpost(handle, id, end_fn);
}

}  // namespace detail

}  // namespace xmetal::base

#define XMETAL_DETAIL_CONCAT_IMPL(a, b) a##b
#define XMETAL_DETAIL_CONCAT(a, b) XMETAL_DETAIL_CONCAT_IMPL(a, b)

#define XMETAL_SIGNPOST_SCOPE(category, name_literal)                                            \
  const ::xmetal::base::ScopedSignpost XMETAL_DETAIL_CONCAT(_xmetal_signpost_scope_, __LINE__) = \
      ::xmetal::base::detail::MakeLiteralSignpostScope(                                          \
          (category),                                                                            \
          [](os_log_t _xmetal_log, os_signpost_id_t _xmetal_id) noexcept {                       \
            os_signpost_interval_begin(_xmetal_log, _xmetal_id, name_literal);                   \
          },                                                                                     \
          [](os_log_t _xmetal_log, os_signpost_id_t _xmetal_id) noexcept {                       \
            os_signpost_interval_end(_xmetal_log, _xmetal_id, name_literal);                     \
          })

#define XMETAL_SIGNPOST_EVENT(category, name_literal, ...)                            \
  do {                                                                                \
    if (::xmetal::base::AreSignpostsEnabled()) {                                      \
      if (const os_log_t _xmetal_sp_log = ::xmetal::base::GetOsLogHandle((category)); \
          os_signpost_enabled(_xmetal_sp_log)) {                                      \
        os_signpost_event_emit(_xmetal_sp_log, OS_SIGNPOST_ID_EXCLUSIVE,              \
                               name_literal __VA_OPT__(, ) __VA_ARGS__);              \
      }                                                                               \
    }                                                                                 \
  } while (false)
