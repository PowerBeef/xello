// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <string_view>

namespace xmetal::gpu {

class IGraphicsSystem {
 public:
  IGraphicsSystem() = default;
  virtual ~IGraphicsSystem() = default;
  IGraphicsSystem(const IGraphicsSystem&) = delete;
  IGraphicsSystem& operator=(const IGraphicsSystem&) = delete;
  IGraphicsSystem(IGraphicsSystem&&) = delete;
  IGraphicsSystem& operator=(IGraphicsSystem&&) = delete;

  [[nodiscard]] virtual std::string_view BackendName() const noexcept = 0;
};

class NullGraphicsSystem final : public IGraphicsSystem {
 public:
  [[nodiscard]] std::string_view BackendName() const noexcept override;
};

std::string_view ModuleName() noexcept;

}  // namespace xmetal::gpu
