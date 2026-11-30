// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/gpu/common/graphics_system.h"

#include <string>
#include <string_view>

namespace xmetal::gpu::metal4 {

struct Metal4HardwareCapabilities {
  bool has_device = false;
  bool supports_apple9 = false;
  bool supports_apple10 = false;
  bool supports_apple11 = false;
  bool supports_metal4 = false;
  bool supports_metalfx4 = false;
  std::string device_name;

  [[nodiscard]] bool MeetsMinimumFloor() const noexcept {
    return has_device && supports_apple9 && supports_metal4;
  }
};

class Metal4GraphicsSystem final : public xmetal::gpu::IGraphicsSystem {
 public:
  [[nodiscard]] std::string_view BackendName() const noexcept override;
};

Metal4HardwareCapabilities ProbeMetal4Capabilities() noexcept;
std::string_view ModuleName() noexcept;

}  // namespace xmetal::gpu::metal4
