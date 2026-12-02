// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/hir/hir_pass.h"

#include "passes/hir_scratch.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <ranges>

namespace xello::cpu::hir {

namespace {

struct PoolSpillSlot {
  std::int32_t slot = invalid_spill_slot;
  // Maximum live_end across all intervals ever assigned to this slot.
  // Reusing the slot is sound iff max_end < target.live_start (strictly disjoint from every
  // prior occupant, including when an earlier-starting interval is retroactively evicted).
  std::uint32_t max_end = 0U;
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

[[nodiscard]] bool MayInvokeCppHelper(const HIRInstr* instr) noexcept {
  switch (instr->opcode) {
    case Opcode::kLoadClock:
    case Opcode::kVecLog2:
    case Opcode::kVecExp2:
    case Opcode::kLoadAcquireReserve:
    case Opcode::kStoreReleaseConditional:
    case Opcode::kVecPack:
    case Opcode::kVecUnpack:
    case Opcode::kVecShiftLeft:
    case Opcode::kVecShiftRight:
    case Opcode::kVecShiftArithRight:
      return true;
    case Opcode::kLoad: {
      const auto flags = static_cast<MemFlags>(instr->flags);
      return instr->dest != nullptr &&
             (instr->dest->type == TypeName::kInt32 || instr->dest->type == TypeName::kFloat32) &&
             !HasMemFlag(flags, MemFlags::kKnownPhysicalDirect);
    }
    case Opcode::kStore: {
      const auto flags = static_cast<MemFlags>(instr->flags);
      return instr->src2.value != nullptr &&
             (instr->src2.value->type == TypeName::kInt32 ||
              instr->src2.value->type == TypeName::kFloat32) &&
             !HasMemFlag(flags, MemFlags::kKnownPhysicalDirect);
    }
    default:
      return false;
  }
}

[[nodiscard]] std::uint8_t PickFreeRegister(const HIRValue* cur, std::uint32_t free_mask,
                                            std::uint32_t callee_saved_mask, RegClass reg_class,
                                            bool crosses_call, bool crosses_helper,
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

  // 2. Call-crossing GPRs and helper/call-crossing scalar floats (AAPCS64 callee-saved d8..d15,
  //    CPU-OPT-8) prefer callee-saved registers; 128-bit vectors keep d8..d15 free for scalars
  //    unless no caller-saved NEON register is available.
  const bool prefer_callee_saved =
      (reg_class == RegClass::kGpr) ? crosses_call
                                    : (IsFloatType(cur->type) && (crosses_call || crosses_helper));
  const std::uint32_t preferred_mask =
      prefer_callee_saved ? (free_mask & callee_saved_mask) : (free_mask & ~callee_saved_mask);
  const std::uint32_t mask = preferred_mask != 0U ? preferred_mask : free_mask;
  return static_cast<std::uint8_t>(std::countr_zero(mask));
}

void LinearScanPool(detail::SmallBuffer<IntervalRef, 128U>& intervals,
                    std::uint32_t allocatable_mask, std::uint32_t callee_saved_mask,
                    RegClass reg_class, std::span<const std::uint32_t> call_ordinals,
                    std::span<const std::uint32_t> helper_ordinals,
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
  detail::SmallBuffer<PoolSpillSlot, 32U> pool_spills;

  std::uint32_t free_mask = allocatable_mask;

  // Assigns a spill slot strictly disjoint from every interval already placed in that slot.
  // Because pool_spills[i].max_end is the maximum live_end of ALL prior occupants of that slot,
  // `max_end < target_start` proves non-overlap even when `target` is a retroactively evicted
  // interval whose live_start predates the current scan position (C-3).
  auto alloc_spill_slot_for = [&](std::uint32_t target_start,
                                  std::uint32_t target_end) -> std::int32_t {
    for (std::size_t i = 0U; i < pool_spills.Size(); ++i) {
      if (pool_spills[i].max_end < target_start) {
        pool_spills[i].max_end = target_end;
        return pool_spills[i].slot;
      }
    }
    const auto fresh_slot = static_cast<std::int32_t>(next_spill_slot++);
    pool_spills.PushBack(PoolSpillSlot{.slot = fresh_slot, .max_end = target_end});
    return fresh_slot;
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

    // 2. Assign a free physical register if available.
    if (free_mask != 0U) {
      const bool crosses_call = CrossesAnyCall(cur, call_ordinals);
      const bool crosses_helper = CrossesAnyCall(cur, helper_ordinals);
      const std::uint8_t reg = PickFreeRegister(cur, free_mask, callee_saved_mask, reg_class,
                                                crosses_call, crosses_helper, value_by_ordinal);
      free_mask &= ~(1U << reg);
      used_reg_mask |= (1U << reg);
      cur->assigned_reg =
          AssignedReg{.reg_class = reg_class, .reg_index = reg, .spill_slot = invalid_spill_slot};
      insert_active_sorted(ref);
      continue;
    }

    // 3. Register pressure exceeded pool capacity: spill whichever interval ends farthest.
    if (!active.Empty() && active.Back().live_end > ref.live_end) {
      const IntervalRef evicted_ref = active.Back();
      HIRValue* evicted = evicted_ref.val;
      active.PopBack();
      const std::uint8_t stolen_reg = evicted->assigned_reg.reg_index;
      const std::int32_t slot = alloc_spill_slot_for(evicted_ref.live_start, evicted_ref.live_end);
      evicted->assigned_reg =
          AssignedReg{.reg_class = reg_class, .reg_index = invalid_reg_index, .spill_slot = slot};

      cur->assigned_reg = AssignedReg{
          .reg_class = reg_class, .reg_index = stolen_reg, .spill_slot = invalid_spill_slot};
      insert_active_sorted(ref);
    } else {
      const std::int32_t slot = alloc_spill_slot_for(ref.live_start, ref.live_end);
      cur->assigned_reg =
          AssignedReg{.reg_class = reg_class, .reg_index = invalid_reg_index, .spill_slot = slot};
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
  detail::SmallBuffer<std::uint32_t, 32U> helper_ordinals;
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
      } else if (MayInvokeCppHelper(instr)) {
        helper_ordinals.PushBack(instr->ordinal);
      }
      if (instr->dest != nullptr && !instr->dest->IsConstant()) {
        HIRValue* v = instr->dest;
        const bool already_seen =
            (v->ordinal < value_by_ordinal.Size() && value_by_ordinal[v->ordinal] == v);
        if (!already_seen) {
          v->assigned_reg = AssignedReg{};
          v->live_start = instr->ordinal;
          v->live_end = instr->ordinal;
          if (v->ordinal < value_by_ordinal.Size()) {
            value_by_ordinal[v->ordinal] = v;
          }
          all_values.PushBack(v);
        } else {
          // [S7-CPU-05.3]: Multi-def synthetic values must widen [live_start, live_end] across
          // every definition without overwriting earlier live_start or duplicating intervals!
          if (instr->ordinal < v->live_start) {
            v->live_start = instr->ordinal;
          }
          if (instr->ordinal > v->live_end) {
            v->live_end = instr->ordinal;
          }
        }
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
          if (instr->ordinal < op.value->live_start) {
            op.value->live_start = instr->ordinal;
          }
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

  // 3. Exact sparse per-value backward CFG liveness across ALL reachable edges (handles
  //    irreducible loops, multi-entry loops, and arbitrarily nested back-edges in O(B + V) memory
  //    instead of an O(B * V) dense bitset; C-3).
  const std::size_t num_vals = all_values.Size();
  if (num_vals > 0U) {
    constexpr std::uint32_t k_no_dense_idx = 0xFFFFFFFFU;
    constexpr std::uint32_t k_no_def = 0xFFFFFFFFU;
    constexpr std::uint32_t k_multi_def = 0xFFFFFFFEU;

    detail::SmallBuffer<std::uint32_t, 128U> val_to_dense;
    val_to_dense.Resize(module.ValueCount(), k_no_dense_idx);
    for (std::size_t i = 0U; i < num_vals; ++i) {
      if (all_values[i]->ordinal < val_to_dense.Size()) {
        val_to_dense[all_values[i]->ordinal] = static_cast<std::uint32_t>(i);
      }
    }

    std::size_t reachable_count = 0U;
    while (reachable_count < order.size() && order[reachable_count]->reachable) {
      ++reachable_count;
    }

    detail::SmallBuffer<const HIRBlock*, 64U> block_by_ordinal;
    block_by_ordinal.Resize(num_blocks, nullptr);
    detail::SmallBuffer<std::uint8_t, 64U> has_unwind_target;
    has_unwind_target.Resize(num_blocks, 0U);
    detail::SmallBuffer<std::uint32_t, 8U> unwind_dispatch_blocks;
    for (std::size_t ri = 0U; ri < reachable_count; ++ri) {
      const HIRBlock* b = order[ri];
      if (b->ordinal < num_blocks) {
        block_by_ordinal[b->ordinal] = b;
        for (const HIRInstr* instr = b->instr_head; instr != nullptr; instr = instr->next) {
          if (instr->opcode == Opcode::kLocalUnwindTarget) {
            has_unwind_target[b->ordinal] = 1U;
          } else if (instr->opcode == Opcode::kLocalUnwindDispatch) {
            unwind_dispatch_blocks.PushBack(b->ordinal);
          }
        }
      }
    }

    struct ValBlockPair {
      std::uint32_t dense = 0U;
      std::uint32_t block_ord = 0U;
    };

    // Single pass over reachable blocks:
    //  - Record each value's defining block (single-def fast path; k_multi_def + fallback list if
    //    synthetic non-SSA IR defines a value in >1 reachable block).
    //  - Collect deduplicated upward-exposed (value, block) uses. Strictly block-local SSA values
    //    (>99% of values) emit zero upward-exposed entries and skip backward traversal completely.
    detail::SmallBuffer<std::uint32_t, 128U> def_block;
    detail::SmallBuffer<std::uint32_t, 128U> last_def_block;
    detail::SmallBuffer<std::uint32_t, 128U> last_use_block;
    def_block.Resize(num_vals, k_no_def);
    last_def_block.Resize(num_vals, k_no_def);
    last_use_block.Resize(num_vals, k_no_def);

    detail::SmallBuffer<ValBlockPair, 128U> upward_uses;
    detail::SmallBuffer<ValBlockPair, 16U> multi_defs;

    for (std::size_t ri = 0U; ri < reachable_count; ++ri) {
      const HIRBlock* b = order[ri];
      const std::uint32_t b_ord = b->ordinal;
      for (const HIRInstr* instr = b->instr_head; instr != nullptr; instr = instr->next) {
        const auto& info = instr->Info();
        auto record_use = [&](OperandKind kind, const Operand& op) {
          if (kind != OperandKind::kValue || op.value == nullptr || op.value->IsConstant() ||
              op.value->ordinal >= val_to_dense.Size()) {
            return;
          }
          const std::uint32_t dense = val_to_dense[op.value->ordinal];
          if (dense == k_no_dense_idx) {
            return;
          }
          if (last_def_block[dense] != b_ord && last_use_block[dense] != b_ord) {
            last_use_block[dense] = b_ord;
            upward_uses.PushBack(ValBlockPair{.dense = dense, .block_ord = b_ord});
          }
        };
        record_use(info.src1, instr->src1);
        record_use(info.src2, instr->src2);
        record_use(info.src3, instr->src3);

        if (instr->dest != nullptr && !instr->dest->IsConstant() &&
            instr->dest->ordinal < val_to_dense.Size()) {
          const std::uint32_t dense = val_to_dense[instr->dest->ordinal];
          if (dense != k_no_dense_idx && last_def_block[dense] != b_ord) {
            if (def_block[dense] == k_no_def) {
              def_block[dense] = b_ord;
            } else {
              if (def_block[dense] != k_multi_def) {
                multi_defs.PushBack(ValBlockPair{.dense = dense, .block_ord = def_block[dense]});
                def_block[dense] = k_multi_def;
              }
              multi_defs.PushBack(ValBlockPair{.dense = dense, .block_ord = b_ord});
            }
            last_def_block[dense] = b_ord;
          }
        }
      }
    }

    if (!upward_uses.Empty()) {
      // Group upward-exposed uses by dense value via 2-pass counting sort (CSR; zero hash maps).
      detail::SmallBuffer<std::uint32_t, 128U> use_offsets;
      use_offsets.Resize(num_vals + 1U, 0U);
      for (const ValBlockPair& p : upward_uses) {
        ++use_offsets[p.dense + 1U];
      }
      for (std::size_t i = 0U; i < num_vals; ++i) {
        use_offsets[i + 1U] += use_offsets[i];
      }

      detail::SmallBuffer<std::uint32_t, 128U> use_blocks;
      use_blocks.Resize(upward_uses.Size(), 0U);
      detail::SmallBuffer<std::uint32_t, 128U> cursor;
      cursor.Resize(num_vals, 0U);
      for (std::size_t i = 0U; i < num_vals; ++i) {
        cursor[i] = use_offsets[i];
      }
      for (const ValBlockPair& p : upward_uses) {
        use_blocks[cursor[p.dense]++] = p.block_ord;
      }

      // Optional CSR for rare synthetic multi-def values (empty on valid SSA IR).
      detail::SmallBuffer<std::uint32_t, 16U> mdef_offsets;
      detail::SmallBuffer<std::uint32_t, 16U> mdef_blocks;
      detail::SmallBuffer<std::uint32_t, 16U> mdef_gen;
      if (!multi_defs.Empty()) {
        mdef_offsets.Resize(num_vals + 1U, 0U);
        for (const ValBlockPair& p : multi_defs) {
          ++mdef_offsets[p.dense + 1U];
        }
        for (std::size_t i = 0U; i < num_vals; ++i) {
          mdef_offsets[i + 1U] += mdef_offsets[i];
        }
        mdef_blocks.Resize(multi_defs.Size(), 0U);
        for (std::size_t i = 0U; i < num_vals; ++i) {
          cursor[i] = mdef_offsets[i];
        }
        for (const ValBlockPair& p : multi_defs) {
          mdef_blocks[cursor[p.dense]++] = p.block_ord;
        }
        mdef_gen.Resize(num_blocks, 0U);
      }

      // Per-value generational backward CFG walk (O(B) working memory total).
      detail::SmallBuffer<std::uint32_t, 64U> in_gen;
      detail::SmallBuffer<std::uint32_t, 64U> out_gen;
      detail::SmallBuffer<std::uint32_t, 64U> worklist;
      in_gen.Resize(num_blocks, 0U);
      out_gen.Resize(num_blocks, 0U);
      worklist.Reserve(reachable_count);

      std::uint32_t gen = 0U;
      for (std::size_t d = 0U; d < num_vals; ++d) {
        const std::uint32_t u_begin = use_offsets[d];
        const std::uint32_t u_end = use_offsets[d + 1U];
        if (u_begin == u_end) {
          continue;
        }

        ++gen;
        if (gen == 0U) {
          std::ranges::fill(in_gen.Span(), 0U);
          std::ranges::fill(out_gen.Span(), 0U);
          if (!mdef_gen.Empty()) {
            std::ranges::fill(mdef_gen.Span(), 0U);
          }
          gen = 1U;
        }

        const std::uint32_t single_def = def_block[d];
        const bool is_multi_def = (single_def == k_multi_def);
        if (is_multi_def) {
          const std::uint32_t md_begin = mdef_offsets[d];
          const std::uint32_t md_end = mdef_offsets[d + 1U];
          for (std::uint32_t mi = md_begin; mi < md_end; ++mi) {
            mdef_gen[mdef_blocks[mi]] = gen;
          }
        }

        HIRValue* v = all_values[d];
        worklist.Clear();
        for (std::uint32_t ui = u_begin; ui < u_end; ++ui) {
          const std::uint32_t u_ord = use_blocks[ui];
          if (in_gen[u_ord] != gen) {
            in_gen[u_ord] = gen;
            const std::uint32_t b_start = block_start[u_ord];
            if (b_start < v->live_start) {
              v->live_start = b_start;
            }
            if (b_start > v->live_end) {
              v->live_end = b_start;
            }
            worklist.PushBack(u_ord);
          }
        }

        auto visit_pred = [&](const HIRBlock* pred) {
          if (pred == nullptr || !pred->reachable) {
            return;
          }
          const std::uint32_t p_ord = pred->ordinal;
          if (out_gen[p_ord] != gen) {
            out_gen[p_ord] = gen;
            const std::uint32_t p_end = block_end[p_ord];
            if (p_end < v->live_start) {
              v->live_start = p_end;
            }
            if (p_end > v->live_end) {
              v->live_end = p_end;
            }
          }
          const bool defined_in_pred =
              is_multi_def ? (mdef_gen[p_ord] == gen) : (p_ord == single_def);
          if (!defined_in_pred && in_gen[p_ord] != gen) {
            in_gen[p_ord] = gen;
            const std::uint32_t p_start = block_start[p_ord];
            if (p_start < v->live_start) {
              v->live_start = p_start;
            }
            if (p_start > v->live_end) {
              v->live_end = p_start;
            }
            worklist.PushBack(p_ord);
          }
        };

        while (!worklist.Empty()) {
          const std::uint32_t cur_ord = worklist.Back();
          worklist.PopBack();
          const HIRBlock* cur = block_by_ordinal[cur_ord];
          if (cur == nullptr) {
            continue;
          }
          for (const HIREdge* e = cur->incoming_edge_head; e != nullptr; e = e->dst_next) {
            visit_pred(e->src);
          }
          // [S7-CPU-01]: Every reachable kLocalUnwindDispatch hub is an implicit predecessor of
          // every kLocalUnwindTarget block, keeping SSA values live-in to unwind targets alive
          // across calls and allocated to callee-saved registers or stack spill slots!
          if (has_unwind_target[cur_ord] != 0U) {
            for (const std::uint32_t disp_ord : unwind_dispatch_blocks) {
              visit_pred(block_by_ordinal[disp_ord]);
            }
          }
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
                 RegClass::kGpr, call_ordinals.Span(), helper_ordinals.Span(),
                 value_by_ordinal.Span(), next_spill_slot, used_gpr_mask);
  LinearScanPool(vec_intervals, options.allocatable_vec_mask, options.callee_saved_vec_mask,
                 RegClass::kVec, call_ordinals.Span(), helper_ordinals.Span(),
                 value_by_ordinal.Span(), next_spill_slot, used_vec_mask);

  module.SetRegisterAllocationInfo(next_spill_slot, used_gpr_mask, used_vec_mask);
  return true;
}

}  // namespace xello::cpu::hir
