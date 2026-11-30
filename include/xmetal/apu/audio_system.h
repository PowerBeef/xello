// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <string_view>

namespace xmetal::apu {

class IAudioSystem {
 public:
  IAudioSystem() = default;
  virtual ~IAudioSystem() = default;
  IAudioSystem(const IAudioSystem&) = delete;
  IAudioSystem& operator=(const IAudioSystem&) = delete;
  IAudioSystem(IAudioSystem&&) = delete;
  IAudioSystem& operator=(IAudioSystem&&) = delete;

  [[nodiscard]] virtual std::string_view BackendName() const noexcept = 0;
};

class NullAudioSystem final : public IAudioSystem {
 public:
  [[nodiscard]] std::string_view BackendName() const noexcept override;
};

std::string_view ModuleName() noexcept;

}  // namespace xmetal::apu
