// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <type_traits>
#include <vector>

namespace xmetal::cpu::hir::detail {

// Stack-first growable buffer for trivially copyable scratch arrays inside HIR passes.
// Avoids heap malloc/free completely for typical Xenon functions (<= InlineCap elements).
template <typename T, std::size_t InlineCap>
  requires std::is_trivially_copyable_v<T>
class SmallBuffer {
 public:
  SmallBuffer() = default;

  void Clear() noexcept {
    if (use_heap_) {
      heap_.clear();
    } else {
      inline_size_ = 0U;
    }
  }

  void Reserve(std::size_t n) {
    if (n > InlineCap) {
      SpillToHeap(n);
    }
  }

  void Resize(std::size_t n, T fill = T{}) {
    if (n <= InlineCap && !use_heap_) {
      for (std::size_t i = inline_size_; i < n; ++i) {
        inline_buf_[i] = fill;
      }
      inline_size_ = n;
      return;
    }
    SpillToHeap(n);
    heap_.resize(n, fill);
  }

  void PushBack(const T& value) {
    if (!use_heap_) {
      if (inline_size_ < InlineCap) {
        inline_buf_[inline_size_++] = value;
        return;
      }
      SpillToHeap(InlineCap * 2U);
    }
    heap_.push_back(value);
  }

  void PopBack() noexcept {
    if (use_heap_) {
      heap_.pop_back();
    } else if (inline_size_ > 0U) {
      --inline_size_;
    }
  }

  void InsertAt(std::size_t index, const T& value) {
    if (!use_heap_) {
      if (inline_size_ < InlineCap) {
        for (std::size_t i = inline_size_; i > index; --i) {
          inline_buf_[i] = inline_buf_[i - 1U];
        }
        inline_buf_[index] = value;
        ++inline_size_;
        return;
      }
      SpillToHeap(InlineCap * 2U);
    }
    heap_.insert(heap_.begin() + static_cast<std::ptrdiff_t>(index), value);
  }

  [[nodiscard]] T* Data() noexcept { return use_heap_ ? heap_.data() : inline_buf_.data(); }
  [[nodiscard]] const T* Data() const noexcept {
    return use_heap_ ? heap_.data() : inline_buf_.data();
  }

  [[nodiscard]] std::size_t Size() const noexcept {
    return use_heap_ ? heap_.size() : inline_size_;
  }
  [[nodiscard]] bool Empty() const noexcept { return Size() == 0U; }

  [[nodiscard]] T& operator[](std::size_t idx) noexcept { return Data()[idx]; }
  [[nodiscard]] const T& operator[](std::size_t idx) const noexcept { return Data()[idx]; }

  [[nodiscard]] T& Back() noexcept { return Data()[Size() - 1U]; }
  [[nodiscard]] const T& Back() const noexcept { return Data()[Size() - 1U]; }

  [[nodiscard]] T* begin() noexcept { return Data(); }
  [[nodiscard]] T* end() noexcept { return Data() + Size(); }
  [[nodiscard]] const T* begin() const noexcept { return Data(); }
  [[nodiscard]] const T* end() const noexcept { return Data() + Size(); }

  [[nodiscard]] std::span<T> Span() noexcept { return {Data(), Size()}; }
  [[nodiscard]] std::span<const T> Span() const noexcept { return {Data(), Size()}; }

 private:
  void SpillToHeap(std::size_t min_cap) {
    if (use_heap_) {
      if (heap_.capacity() < min_cap) {
        heap_.reserve(min_cap);
      }
      return;
    }
    heap_.reserve(min_cap);
    heap_.assign(inline_buf_.begin(),
                 inline_buf_.begin() + static_cast<std::ptrdiff_t>(inline_size_));
    use_heap_ = true;
  }

  std::array<T, InlineCap> inline_buf_{};
  std::size_t inline_size_ = 0U;
  std::vector<T> heap_;
  bool use_heap_ = false;
};

}  // namespace xmetal::cpu::hir::detail
