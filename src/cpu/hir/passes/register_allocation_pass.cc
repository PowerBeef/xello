// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/cpu/hir/hir_pass.h"

#include "passes/hir_scratch.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <ranges>

namespace xmetal::cpu::hir {

namespace {

struct ActiveSpill {
  std::uint32_t live_end = 0U;
  std::int32_t spill_slot = invalid_spill_slot;
};

struct IntervalRef {
  std::uint32_t live_start = 0U;
  std::uint32_t live_end = 0U;
  std::uint32_t ordinal = 0U;
  HIRValue* val = nullptr;
};

[[nodiscard]] bool CrossesAnyCall(const HIRValue* val,
                                  std::span<const std::uint32_t> call_ordinals) noexcept {
  if (call_ordinals.empty()) {
    return false;
  }
  const auto it = std::ranges::upper_bound(call_ordinals, val->live_start);
  return it != call_ordinals.end() && *it < val->live_end;
}

[[nodiscard]] std::uint8_t PickFreeRegister(const HIRValue* cur, std::uint32_t free_mask,
                                            std::uint32_t callee_saved_mask, RegClass reg_class,
                                            bool crosses_call,
                                            std::span<HIRValue* const> value_by_ordinal) noexcept {
  // 1. Honor 2-register adjacency hint for NEON TBL {vN, vN+1} (vperm).
  if (reg_class == RegClass::kVec && HasValueFlag(cur->flags, ValueFlags::kPreferAdjacentPair) &&
      cur->adjacent_partner_ordinal < value_by_ordinal.size()) {
    const HIRValue* partner = value_by_ordinal[cur->adjacent_partner_ordinal];
    if (partner != nullptr && partner->assigned_reg.IsAllocated() &&
        partner->assigned_reg.reg_class == RegClass::kVec) {
      const std::uint8_t p_reg = partner->assigned_reg.reg_index;
      if (p_reg + 1U < 32U && ((free_mask >> (p_reg + 1U)) & 1U) != 0U) {
        return static_cast<std::uint8_t>(p_reg + 1U);
      }
      if (p_reg > 0U && ((free_mask >> (p_reg - 1U)) & 1U) != 0U) {
        return static_cast<std::uint8_t>(p_reg - 1U);
      }
    }
  }

  // 2. Call-crossing values prefer callee-saved registers; short-lived values prefer caller-saved.
  const std::uint32_t preferred_mask =
      crosses_call ? (free_mask & callee_saved_mask) : (free_mask & ~callee_saved_mask);
  const std::uint32_t mask = preferred_mask != 0U ? preferred_mask : free_mask;
  return static_cast<std::uint8_t>(std::countr_zero(mask));
}

void LinearScanPool(detail::SmallBuffer<IntervalRef, 128U>& intervals,
                    std::uint32_t allocatable_mask, std::uint32_t callee_saved_mask,
                    RegClass reg_class, std::span<const std::uint32_t> call_ordinals,
                    std::span<HIRValue* const> value_by_ordinal, std::uint32_t& next_spill_slot,
                    std::uint32_t& used_reg_mask) {
  std::ranges::sort(intervals.Span(), [](const IntervalRef& a, const IntervalRef& b) {
    if (a.live_start != b.live_start) {
      return a.live_start < b.live_start;
    }
    if (a.live_end != b.live_end) {
      return a.live_end < b.live_end;
    }
    return a.ordinal < b.ordinal;
  });

  detail::SmallBuffer<IntervalRef, 32U> active;
  detail::SmallBuffer<ActiveSpill, 32U> active_spills;
  detail::SmallBuffer<std::int32_t, 32U> free_spill_slots;

  std::uint32_t free_mask = allocatable_mask;

  auto alloc_spill_slot = [&]() -> std::int32_t {
    if (!free_spill_slots.Empty()) {
      const std::int32_t slot = free_spill_slots.Back();
      free_spill_slots.PopBack();
      return slot;
    }
    return static_cast<std::int32_t>(next_spill_slot++);
  };

  auto insert_active_sorted = [&](const IntervalRef& ref) {
    const auto span = active.Span();
    const auto it = std::ranges::lower_bound(span, ref.live_end, {}, &IntervalRef::live_end);
    const auto idx = static_cast<std::size_t>(it - span.begin());
    active.InsertAt(idx, ref);
  };

  for (const IntervalRef& ref : intervals) {
    HIRValue* cur = ref.val;

    // 1. Expire finished register intervals (strict `<` prevents input/dest overlap clobbering).
    std::size_t keep = 0U;
    for (std::size_t i = 0U; i < active.Size(); ++i) {
      if (active[i].live_end < ref.live_start) {
        free_mask |= (1U << active[i].val->assigned_reg.reg_index);
      } else {
        active[keep++] = active[i];
      }
    }
    active.Resize(keep);

    // 2. Expire finished spill slots for reuse.
    std::size_t keep_spills = 0U;
    for (std::size_t i = 0U; i < active_spills.Size(); ++i) {
      if (active_spills[i].live_end < ref.live_start) {
        free_spill_slots.PushBack(active_spills[i].spill_slot);
      } else {
        active_spills[keep_spills++] = active_spills[i];
      }
    }
    active_spills.Resize(keep_spills);

    // 3. Assign a free physical register if available.
    if (free_mask != 0U) {
      const bool crosses_call = CrossesAnyCall(cur, call_ordinals);
      const std::uint8_t reg = PickFreeRegister(cur, free_mask, callee_saved_mask, reg_class,
                                                crosses_call, value_by_ordinal);
      free_mask &= ~(1U << reg);
      used_reg_mask |= (1U << reg);
      cur->assigned_reg =
          AssignedReg{.reg_class = reg_class, .reg_index = reg, .spill_slot = invalid_spill_slot};
      insert_active_sorted(ref);
      continue;
    }

    // 4. Register pressure exceeded pool capacity: spill whichever interval ends farthest.
    const std::int32_t slot = alloc_spill_slot();
    if (!active.Empty() && active.Back().live_end > ref.live_end) {
      HIRValue* evicted = active.Back().val;
      const std::uint32_t evicted_end = active.Back().live_end;
      active.PopBack();
      const std::uint8_t stolen_reg = evicted->assigned_reg.reg_index;
      evicted->assigned_reg =
          AssignedReg{.reg_class = reg_class, .reg_index = invalid_reg_index, .spill_slot = slot};
      active_spills.PushBack(ActiveSpill{.live_end = evicted_end, .spill_slot = slot});

      cur->assigned_reg = AssignedReg{
          .reg_class = reg_class, .reg_index = stolen_reg, .spill_slot = invalid_spill_slot};
      insert_active_sorted(ref);
    } else {
      cur->assigned_reg =
          AssignedReg{.reg_class = reg_class, .reg_index = invalid_reg_index, .spill_slot = slot};
      active_spills.PushBack(ActiveSpill{.live_end = ref.live_end, .spill_slot = slot});
    }
  }
}

}  // namespace

bool RegisterAllocationPass::Run(HIRModule& module, const CompilerOptions& options) {
  if (module.EntryBlock() == nullptr) {
    module.ClearRegisterAllocationInfo();
    return false;
  }

  if (!module.IsCfgValid()) {
    ControlFlowAnalysisPass cfa;
    cfa.Run(module, options);
  }

  const std::uint32_t num_blocks = module.BlockCount();
  const auto& order = module.RpoBlocks();

  // 1. Linearize instructions and initialize per-value live intervals (stack-first zero-alloc).
  detail::SmallBuffer<std::uint32_t, 64U> block_start;
  detail::SmallBuffer<std::uint32_t, 64U> block_end;
  block_start.Resize(num_blocks, 0U);
  block_end.Resize(num_blocks, 0U);

  detail::SmallBuffer<std::uint32_t, 32U> call_ordinals;
  detail::SmallBuffer<HIRValue*, 128U> value_by_ordinal;
  value_by_ordinal.Resize(module.ValueCount(), nullptr);
  detail::SmallBuffer<HIRValue*, 128U> all_values;
  all_values.Reserve(module.ValueCount());

  std::uint32_t cur_ordinal = 0U;
  for (HIRBlock* b : order) {
    block_start[b->ordinal] = cur_ordinal;
    for (HIRInstr* instr = b->instr_head; instr != nullptr; instr = instr->next) {
      instr->ordinal = cur_ordinal++;
      if (instr->Info().IsCall()) {
        call_ordinals.PushBack(instr->ordinal);
      }
      if (instr->dest != nullptr && !instr->dest->IsConstant()) {
        HIRValue* v = instr->dest;
        v->assigned_reg = AssignedReg{};
        v->live_start = instr->ordinal;
        v->live_end = instr->ordinal;
        if (v->ordinal < value_by_ordinal.Size()) {
          value_by_ordinal[v->ordinal] = v;
        }
        all_values.PushBack(v);
      }
    }
    block_end[b->ordinal] =
        cur_ordinal > block_start[b->ordinal] ? (cur_ordinal - 1U) : cur_ordinal;
  }

  // 2. Extend intervals to cover all SSA operand uses.
  for (HIRBlock* b : order) {
    for (const HIRInstr* instr = b->instr_head; instr != nullptr; instr = instr->next) {
      const auto& info = instr->Info();
      auto touch = [&](OperandKind kind, const Operand& op) {
        if (kind == OperandKind::kValue && op.value != nullptr && !op.value->IsConstant()) {
          if (instr->ordinal > op.value->live_end) {
            op.value->live_end = instr->ordinal;
          }
        }
      };
      touch(info.src1, instr->src1);
      touch(info.src2, instr->src2);
      touch(info.src3, instr->src3);
    }
  }

  // 3. Extend intervals live across loop back-edges to cover the entire loop body.
  for (HIRBlock* b : order) {
    for (const HIREdge* e = b->outgoing_edge_head; e != nullptr; e = e->src_next) {
      if (!e->IsBackEdge() || e->dst == nullptr) {
        continue;
      }
      const std::uint32_t loop_start = block_start[e->dst->ordinal];
      const std::uint32_t loop_end = block_end[b->ordinal];
      if (loop_end < loop_start) {
        continue;
      }
      for (HIRValue* v : all_values) {
        if (v->live_start <= loop_start && v->live_end >= loop_start && v->live_end < loop_end) {
          v->live_end = loop_end;
        }
      }
    }
  }

  // 4. Partition live intervals by register class (GPR vs 32-register NEON Vec/FP).
  detail::SmallBuffer<IntervalRef, 128U> gpr_intervals;
  detail::SmallBuffer<IntervalRef, 128U> vec_intervals;
  gpr_intervals.Reserve(all_values.Size());
  vec_intervals.Reserve(all_values.Size());

  for (HIRValue* v : all_values) {
    const IntervalRef ref{
        .live_start = v->live_start, .live_end = v->live_end, .ordinal = v->ordinal, .val = v};
    if (IsIntegerType(v->type)) {
      gpr_intervals.PushBack(ref);
    } else if (IsFloatType(v->type) || IsVectorType(v->type)) {
      vec_intervals.PushBack(ref);
    }
  }

  std::uint32_t next_spill_slot = 0U;
  std::uint32_t used_gpr_mask = 0U;
  std::uint32_t used_vec_mask = 0U;

  LinearScanPool(gpr_intervals, options.allocatable_gpr_mask, options.callee_saved_gpr_mask,
                 RegClass::kGpr, call_ordinals.Span(), value_by_ordinal.Span(), next_spill_slot,
                 used_gpr_mask);
  LinearScanPool(vec_intervals, options.allocatable_vec_mask, options.callee_saved_vec_mask,
                 RegClass::kVec, call_ordinals.Span(), value_by_ordinal.Span(), next_spill_slot,
                 used_vec_mask);

  module.SetRegisterAllocationInfo(next_spill_slot, used_gpr_mask, used_vec_mask);
  return true;
}

}  // namespace xmetal::cpu::hir
