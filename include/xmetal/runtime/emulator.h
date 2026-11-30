// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/base/host_telemetry.h"

#include <cstddef>
#include <span>
#include <string_view>

namespace xmetal::runtime {

class Emulator {
 public:
  Emulator() noexcept;
  ~Emulator() = default;
  Emulator(const Emulator&) = delete;
  Emulator& operator=(const Emulator&) = delete;
  Emulator(Emulator&&) = delete;
  Emulator& operator=(Emulator&&) = delete;

  [[nodiscard]] const xmetal::base::HostTelemetry& HostTelemetry() const noexcept {
    return host_telemetry_;
  }

  [[nodiscard]] static std::span<const std::string_view> LinkedModules() noexcept;
  [[nodiscard]] static std::size_t LinkedModuleCount() noexcept;

 private:
  xmetal::base::HostTelemetry host_telemetry_;
};

std::string_view ModuleName() noexcept;

}  // namespace xmetal::runtime
