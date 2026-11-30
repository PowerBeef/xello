// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <string_view>

namespace xmetal::hid {

class IInputSystem {
 public:
  IInputSystem() = default;
  virtual ~IInputSystem() = default;
  IInputSystem(const IInputSystem&) = delete;
  IInputSystem& operator=(const IInputSystem&) = delete;
  IInputSystem(IInputSystem&&) = delete;
  IInputSystem& operator=(IInputSystem&&) = delete;

  [[nodiscard]] virtual std::string_view BackendName() const noexcept = 0;
};

class NullInputSystem final : public IInputSystem {
 public:
  [[nodiscard]] std::string_view BackendName() const noexcept override;
};

std::string_view ModuleName() noexcept;

}  // namespace xmetal::hid
