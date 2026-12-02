// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/cpu/hir/hir_instr.h"

#include <cstdint>

namespace xello::cpu::hir {

struct HIRBlock;

// Named or anonymous target attached to a basic block.
struct HIRLabel {
  std::uint32_t id = 0U;
  std::uint32_t guest_pc = 0U;
  HIRBlock* block = nullptr;
  HIRLabel* prev = nullptr;
  HIRLabel* next = nullptr;
  const char* name = nullptr;
};

static_assert(std::is_trivially_destructible_v<HIRLabel>);

enum class EdgeFlags : std::uint8_t {
  kNone = 0U,
  kUnconditional = 1U << 0U,
  kConditionalTrue = 1U << 1U,
  kConditionalFalse = 1U << 2U,
  kFallthrough = 1U << 3U,
  kBackEdge = 1U << 4U,
};

[[nodiscard]] constexpr EdgeFlags operator|(EdgeFlags lhs, EdgeFlags rhs) noexcept {
  return static_cast<EdgeFlags>(static_cast<std::uint8_t>(lhs) | static_cast<std::uint8_t>(rhs));
}

[[nodiscard]] constexpr bool HasEdgeFlag(std::uint8_t raw_flags, EdgeFlags test) noexcept {
  return (raw_flags & static_cast<std::uint8_t>(test)) != 0U;
}

// Arena-allocated CFG edge linking predecessor and successor basic blocks.
struct HIREdge {
  HIRBlock* src = nullptr;
  HIRBlock* dst = nullptr;
  HIREdge* src_next = nullptr;
  HIREdge* dst_next = nullptr;
  std::uint8_t flags = 0U;

  [[nodiscard]] bool IsBackEdge() const noexcept {
    return HasEdgeFlag(flags, EdgeFlags::kBackEdge);
  }
};

static_assert(std::is_trivially_destructible_v<HIREdge>);

// Basic block containing an intrusive doubly-linked list of HIRInstr nodes,
// attached labels, CFG edges, and dominance metadata.
struct HIRBlock {
  std::uint32_t ordinal = 0U;
  std::uint32_t rpo_index = 0U;
  std::uint32_t dom_tin = 0U;
  std::uint32_t dom_tout = 0U;
  std::uint32_t guest_pc_start = 0U;
  std::uint32_t guest_pc_end = 0U;
  bool reachable = true;
  bool is_loop_header = false;

  HIRBlock* prev = nullptr;
  HIRBlock* next = nullptr;
  HIRBlock* idom = nullptr;

  HIRLabel* label_head = nullptr;
  HIRLabel* label_tail = nullptr;

  HIRInstr* instr_head = nullptr;
  HIRInstr* instr_tail = nullptr;

  HIREdge* incoming_edge_head = nullptr;
  HIREdge* outgoing_edge_head = nullptr;
  std::uint32_t incoming_edge_count = 0U;
  std::uint32_t outgoing_edge_count = 0U;

  [[nodiscard]] bool Empty() const noexcept { return instr_head == nullptr; }

  [[nodiscard]] HIRInstr* Terminator() const noexcept {
    if (instr_tail != nullptr && instr_tail->Info().IsTerminator()) {
      return instr_tail;
    }
    return nullptr;
  }

  void AppendLabel(HIRLabel* label) noexcept {
    if (label == nullptr) {
      return;
    }
    label->block = this;
    label->prev = label_tail;
    label->next = nullptr;
    if (label_tail != nullptr) {
      label_tail->next = label;
    } else {
      label_head = label;
    }
    label_tail = label;
  }

  void AppendInstr(HIRInstr* instr) noexcept {
    if (instr == nullptr) {
      return;
    }
    instr->block = this;
    instr->prev = instr_tail;
    instr->next = nullptr;
    if (instr_tail != nullptr) {
      instr_tail->next = instr;
    } else {
      instr_head = instr;
    }
    instr_tail = instr;
  }

  void InsertBefore(HIRInstr* pos, HIRInstr* instr) noexcept {
    if (instr == nullptr) {
      return;
    }
    if (pos == nullptr) {
      AppendInstr(instr);
      return;
    }
    instr->block = this;
    instr->prev = pos->prev;
    instr->next = pos;
    if (pos->prev != nullptr) {
      pos->prev->next = instr;
    } else {
      instr_head = instr;
    }
    pos->prev = instr;
  }

  void InsertAfter(HIRInstr* pos, HIRInstr* instr) noexcept {
    if (instr == nullptr) {
      return;
    }
    if (pos == nullptr) {
      instr->block = this;
      instr->prev = nullptr;
      instr->next = instr_head;
      if (instr_head != nullptr) {
        instr_head->prev = instr;
      } else {
        instr_tail = instr;
      }
      instr_head = instr;
      return;
    }
    instr->block = this;
    instr->prev = pos;
    instr->next = pos->next;
    if (pos->next != nullptr) {
      pos->next->prev = instr;
    } else {
      instr_tail = instr;
    }
    pos->next = instr;
  }

  void RemoveInstr(HIRInstr* instr) noexcept {
    if (instr == nullptr || instr->block != this) {
      return;
    }
    if (instr->prev != nullptr) {
      instr->prev->next = instr->next;
    } else {
      instr_head = instr->next;
    }
    if (instr->next != nullptr) {
      instr->next->prev = instr->prev;
    } else {
      instr_tail = instr->prev;
    }
    instr->block = nullptr;
    instr->prev = nullptr;
    instr->next = nullptr;
  }

  void ClearEdges() noexcept {
    incoming_edge_head = nullptr;
    outgoing_edge_head = nullptr;
    incoming_edge_count = 0U;
    outgoing_edge_count = 0U;
  }

  // Returns true iff `this` dominates `other`. Uses O(1) dominator-tree Euler-tour timestamps
  // when populated by ControlFlowAnalysisPass, with an `idom`-chain fallback for synthetic CFGs.
  [[nodiscard]] bool Dominates(const HIRBlock* other) const noexcept {
    if (other == nullptr) {
      return false;
    }
    if (this == other) {
      return true;
    }
    if (dom_tout != 0U && other->dom_tout != 0U) {
      return dom_tin <= other->dom_tin && other->dom_tout <= dom_tout;
    }
    const HIRBlock* cur = other;
    while (cur != nullptr) {
      if (cur == this) {
        return true;
      }
      if (cur == cur->idom) {
        break;
      }
      cur = cur->idom;
    }
    return false;
  }
};

static_assert(std::is_trivially_destructible_v<HIRBlock>);

}  // namespace xello::cpu::hir
