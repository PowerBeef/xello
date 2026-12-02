// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/aot/aot_compiler.h"

#include "xello/base/bit_ops.h"
#include "xello/base/clock.h"
#include "xello/base/logging.h"
#include "xello/cpu/a64/a64_emitter.h"
#include "xello/cpu/a64/a64_reservation.h"
#include "xello/cpu/a64/detail/a64_lowerer_alu.h"
#include "xello/cpu/a64/detail/a64_lowerer_ctrl.h"
#include "xello/cpu/a64/detail/a64_lowerer_fpu.h"
#include "xello/cpu/a64/detail/a64_lowerer_mem.h"
#include "xello/cpu/a64/detail/a64_lowerer_vec.h"
#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/hir/hir_pass.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/cpu/ppc/ppc_frontend.h"
#include "xello/memory/dirty_tracker.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <queue>
#include <ranges>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wall"
#pragma clang diagnostic ignored "-Wextra"
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wsign-conversion"
#pragma clang diagnostic ignored "-Wshadow"
#endif
#include <xbyak_aarch64/xbyak_aarch64.h>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

namespace xello::cpu::aot {

namespace {

using namespace Xbyak_aarch64;

[[nodiscard]] std::uint64_t ComputeCodeHash(std::uint32_t guest_addr,
                                            std::span<const std::uint32_t> words) noexcept {
  const std::uint32_t h1 = memory::DirtyTracker::HashBytes(
      words.data(), words.size() * sizeof(std::uint32_t), guest_addr);
  const std::uint32_t h2 = memory::DirtyTracker::HashBytes(
      words.data(), words.size() * sizeof(std::uint32_t), guest_addr ^ 0x9E3779B9U);
  return (static_cast<std::uint64_t>(h1) << 32U) | static_cast<std::uint64_t>(h2);
}

[[nodiscard]] std::uint32_t CountBits(std::uint32_t mask) noexcept {
  return static_cast<std::uint32_t>(std::popcount(mask));
}

[[nodiscard]] constexpr bool RangesOverlap(std::uint32_t off1, std::uint32_t sz1,
                                           std::uint32_t off2, std::uint32_t sz2) noexcept {
  return off1 < (off2 + sz2) && off2 < (off1 + sz1);
}

[[nodiscard]] constexpr bool RangeCovers(std::uint32_t outer_off, std::uint32_t outer_sz,
                                         std::uint32_t inner_off, std::uint32_t inner_sz) noexcept {
  return outer_off <= inner_off && (inner_off + inner_sz) <= (outer_off + outer_sz);
}

[[nodiscard]] bool ClobbersContext(hir::Opcode op) noexcept {
  switch (op) {
    case hir::Opcode::kCall:
    case hir::Opcode::kCallIndirect:
    case hir::Opcode::kCallExtern:
    case hir::Opcode::kLocalUnwindTarget:
    case hir::Opcode::kLocalUnwindDispatch:
    case hir::Opcode::kTrap:
    case hir::Opcode::kDebugBreak:
    case hir::Opcode::kFence:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] bool IsPromotableContextSlot(std::uint32_t offset, hir::TypeName type) noexcept {
  if (type == hir::TypeName::kInt64) {
    if (offset < ppc::num_gprs * sizeof(std::uint64_t) && (offset & 7U) == 0U) {
      return true;
    }
    return offset == static_cast<std::uint32_t>(ppc::OffsetOfLr()) ||
           offset == static_cast<std::uint32_t>(ppc::OffsetOfCtr());
  }
  if (type == hir::TypeName::kInt32) {
    const auto cr0 = static_cast<std::uint32_t>(ppc::OffsetOfCrField(0U));
    const auto cr_end = static_cast<std::uint32_t>(ppc::OffsetOfCrField(ppc::num_cr_fields));
    return offset >= cr0 && offset < cr_end && ((offset - cr0) & 3U) == 0U;
  }
  if (type == hir::TypeName::kInt8) {
    return offset == static_cast<std::uint32_t>(ppc::OffsetOfXerSo()) ||
           offset == static_cast<std::uint32_t>(ppc::OffsetOfXerOv()) ||
           offset == static_cast<std::uint32_t>(ppc::OffsetOfXerCa());
  }
  if (type == hir::TypeName::kFloat64) {
    const auto f0 = static_cast<std::uint32_t>(ppc::OffsetOfFpr(0U));
    const auto f_end = static_cast<std::uint32_t>(ppc::OffsetOfFpr(ppc::num_fprs));
    return offset >= f0 && offset < f_end && ((offset - f0) & 7U) == 0U;
  }
  if (type == hir::TypeName::kVec128) {
    const auto v0 = static_cast<std::uint32_t>(ppc::OffsetOfVr(0U));
    const auto v_end = static_cast<std::uint32_t>(ppc::OffsetOfVr(ppc::num_vrs));
    return offset >= v0 && offset < v_end && ((offset - v0) & 15U) == 0U;
  }
  return false;
}

[[nodiscard]] bool IsKnownBooleanProducer(const hir::HIRValue* val) noexcept {
  if (val == nullptr || val->def == nullptr) {
    return false;
  }
  const hir::Opcode op = val->def->opcode;
  switch (op) {
    case hir::Opcode::kCompareEq:
    case hir::Opcode::kCompareNe:
    case hir::Opcode::kCompareSlt:
    case hir::Opcode::kCompareSle:
    case hir::Opcode::kCompareSgt:
    case hir::Opcode::kCompareSge:
    case hir::Opcode::kCompareUlt:
    case hir::Opcode::kCompareUle:
    case hir::Opcode::kCompareUgt:
    case hir::Opcode::kCompareUge:
    case hir::Opcode::kFpCompareEq:
    case hir::Opcode::kFpCompareLt:
    case hir::Opcode::kFpCompareLe:
    case hir::Opcode::kFpCompareGt:
    case hir::Opcode::kFpCompareGe:
    case hir::Opcode::kFpCompareUnordered:
    case hir::Opcode::kFpIsNan:
    case hir::Opcode::kDidCarry:
    case hir::Opcode::kDidSaturate:
    case hir::Opcode::kExtractBit:
      return true;
    case hir::Opcode::kLoadContext: {
      const auto off = static_cast<std::uint32_t>(val->def->src1.offset);
      return off == static_cast<std::uint32_t>(ppc::OffsetOfXerSo()) ||
             off == static_cast<std::uint32_t>(ppc::OffsetOfXerOv()) ||
             off == static_cast<std::uint32_t>(ppc::OffsetOfXerCa());
    }
    default:
      return false;
  }
}

[[nodiscard]] bool IsIntCompareOpcode(hir::Opcode op) noexcept {
  switch (op) {
    case hir::Opcode::kCompareEq:
    case hir::Opcode::kCompareNe:
    case hir::Opcode::kCompareSlt:
    case hir::Opcode::kCompareSle:
    case hir::Opcode::kCompareSgt:
    case hir::Opcode::kCompareSge:
    case hir::Opcode::kCompareUlt:
    case hir::Opcode::kCompareUle:
    case hir::Opcode::kCompareUgt:
    case hir::Opcode::kCompareUge:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] hir::Opcode InvertIntCompare(hir::Opcode op) noexcept {
  switch (op) {
    case hir::Opcode::kCompareEq:
      return hir::Opcode::kCompareNe;
    case hir::Opcode::kCompareNe:
      return hir::Opcode::kCompareEq;
    case hir::Opcode::kCompareSlt:
      return hir::Opcode::kCompareSge;
    case hir::Opcode::kCompareSle:
      return hir::Opcode::kCompareSgt;
    case hir::Opcode::kCompareSgt:
      return hir::Opcode::kCompareSle;
    case hir::Opcode::kCompareSge:
      return hir::Opcode::kCompareSlt;
    case hir::Opcode::kCompareUlt:
      return hir::Opcode::kCompareUge;
    case hir::Opcode::kCompareUle:
      return hir::Opcode::kCompareUgt;
    case hir::Opcode::kCompareUgt:
      return hir::Opcode::kCompareUle;
    case hir::Opcode::kCompareUge:
      return hir::Opcode::kCompareUlt;
    default:
      return op;
  }
}

// ============================================================================
// Tier-2 HIR Optimization Pass 1: CR-Bit Unpacking & Boolean/Branch Folding
// ============================================================================

struct BitTraceResult {
  bool resolved = false;
  bool is_known_zero = false;
  hir::HIRValue* bit_value = nullptr;  // 1-bit i8 producer
};

[[nodiscard]] BitTraceResult TracePackedBit(hir::HIRValue* val, std::uint32_t bit_pos,
                                            std::uint32_t depth = 0U) noexcept {
  if (val == nullptr || depth > 8U) {
    return {};
  }
  if (val->IsConstant() && hir::IsIntegerType(val->type)) {
    const std::uint64_t c = val->ConstantMaskedUint64();
    if (bit_pos < 64U && ((c >> bit_pos) & 1ULL) == 0ULL) {
      return {.resolved = true, .is_known_zero = true, .bit_value = nullptr};
    }
    return {};
  }
  if (val->def == nullptr) {
    return {};
  }

  const hir::HIRInstr* def = val->def;
  switch (def->opcode) {
    case hir::Opcode::kAssign:
      return TracePackedBit(def->src1.value, bit_pos, depth + 1U);

    case hir::Opcode::kZeroExtend: {
      hir::HIRValue* src = def->src1.value;
      if (src == nullptr) {
        return {};
      }
      if (IsKnownBooleanProducer(src) && src->type == hir::TypeName::kInt8) {
        if (bit_pos == 0U) {
          return {.resolved = true, .is_known_zero = false, .bit_value = src};
        }
        return {.resolved = true, .is_known_zero = true, .bit_value = nullptr};
      }
      if (bit_pos >= hir::TypeBitSize(src->type)) {
        return {.resolved = true, .is_known_zero = true, .bit_value = nullptr};
      }
      return TracePackedBit(src, bit_pos, depth + 1U);
    }

    case hir::Opcode::kShl: {
      hir::HIRValue* sh_val = def->src2.value;
      if (sh_val == nullptr || !sh_val->IsConstant()) {
        return {};
      }
      const auto sh = static_cast<std::uint32_t>(sh_val->ConstantMaskedUint64());
      if (bit_pos < sh) {
        return {.resolved = true, .is_known_zero = true, .bit_value = nullptr};
      }
      return TracePackedBit(def->src1.value, bit_pos - sh, depth + 1U);
    }

    case hir::Opcode::kOr: {
      const BitTraceResult lhs = TracePackedBit(def->src1.value, bit_pos, depth + 1U);
      const BitTraceResult rhs = TracePackedBit(def->src2.value, bit_pos, depth + 1U);
      if (!lhs.resolved || !rhs.resolved) {
        return {};
      }
      if (lhs.is_known_zero && rhs.is_known_zero) {
        return {.resolved = true, .is_known_zero = true, .bit_value = nullptr};
      }
      if (lhs.is_known_zero && rhs.bit_value != nullptr) {
        return rhs;
      }
      if (rhs.is_known_zero && lhs.bit_value != nullptr) {
        return lhs;
      }
      return {};
    }

    default:
      return {};
  }
}

void RunCrBitAndBranchFolding(hir::HIRModule& module, AotOptimizeStats& stats) {
  for (hir::HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
    for (hir::HIRInstr* instr = b->instr_head; instr != nullptr;) {
      hir::HIRInstr* next = instr->next;

      // 1. Fold ExtractBit(packed_cr, const_bit) -> originating 1-bit comparison / XER.SO.
      if (instr->opcode == hir::Opcode::kExtractBit && instr->src2.value != nullptr &&
          instr->src2.value->IsConstant()) {
        const auto bit_pos = static_cast<std::uint32_t>(instr->src2.value->ConstantMaskedUint64());
        const BitTraceResult traced = TracePackedBit(instr->src1.value, bit_pos);
        if (traced.resolved) {
          if (traced.is_known_zero) {
            hir::HIRValue* zero = module.CreateConstantUint8(0U);
            hir::HIRInstr::ReplaceAllUsesWith(instr->dest, zero);
            instr->Remove();
            ++stats.cr_bits_folded;
            instr = next;
            continue;
          }
          if (traced.bit_value != nullptr && traced.bit_value->type == instr->dest->type &&
              (traced.bit_value->def == nullptr || traced.bit_value->def->block == nullptr ||
               traced.bit_value->def->block->Dominates(b))) {
            hir::HIRInstr::ReplaceAllUsesWith(instr->dest, traced.bit_value);
            instr->Remove();
            ++stats.cr_bits_folded;
            instr = next;
            continue;
          }
        }
      }

      // 2. Fold Xor(Compare*(a, b), 1) -> inverted Compare*(a, b) when single-use.
      if (instr->opcode == hir::Opcode::kXor && instr->dest != nullptr &&
          instr->dest->type == hir::TypeName::kInt8 && instr->src1.value != nullptr &&
          instr->src2.value != nullptr) {
        hir::HIRValue* lhs = instr->src1.value;
        hir::HIRValue* rhs = instr->src2.value;
        if (lhs->IsConstantOne() && !rhs->IsConstant()) {
          std::swap(lhs, rhs);
        }
        if (rhs->IsConstantOne() && lhs->def != nullptr && IsIntCompareOpcode(lhs->def->opcode) &&
            lhs->HasSingleUse()) {
          lhs->def->opcode = InvertIntCompare(lhs->def->opcode);
          hir::HIRInstr::ReplaceAllUsesWith(instr->dest, lhs);
          instr->Remove();
          ++stats.cr_bits_folded;
          instr = next;
          continue;
        }
      }

      // 3. Fold BranchTrue/False(Xor(bool_val, 1), lbl) -> flipped BranchFalse/True(bool_val, lbl).
      if ((instr->opcode == hir::Opcode::kBranchTrue ||
           instr->opcode == hir::Opcode::kBranchFalse) &&
          instr->src1.value != nullptr && instr->src1.value->def != nullptr &&
          instr->src1.value->def->opcode == hir::Opcode::kXor) {
        hir::HIRInstr* xor_def = instr->src1.value->def;
        hir::HIRValue* a = xor_def->src1.value;
        hir::HIRValue* c = xor_def->src2.value;
        if (a != nullptr && c != nullptr) {
          if (a->IsConstantOne() && !c->IsConstant()) {
            std::swap(a, c);
          }
          if (c->IsConstantOne() && IsKnownBooleanProducer(a)) {
            instr->opcode = (instr->opcode == hir::Opcode::kBranchTrue) ? hir::Opcode::kBranchFalse
                                                                        : hir::Opcode::kBranchTrue;
            instr->SetSrc1(a);
            ++stats.cr_bits_folded;
          }
        }
      }

      instr = next;
    }
  }
}

// ============================================================================
// Tier-2 HIR Optimization Pass 2: Global Cross-Block Context Optimization
//   - Backward CFG liveness dead kStoreContext elimination (CR0..7, XER, GPR, VR)
//   - Forward dominator kLoadContext forwarding across blocks
// ============================================================================

struct CtxRange {
  std::uint32_t offset = 0U;
  std::uint32_t size = 0U;

  friend constexpr bool operator==(const CtxRange& lhs, const CtxRange& rhs) noexcept = default;
};

struct CtxRangeSet {
  bool all_live = false;
  std::vector<CtxRange> ranges;

  void SetAll() {
    all_live = true;
    ranges.clear();
  }

  void Add(std::uint32_t off, std::uint32_t sz) {
    if (all_live) {
      return;
    }
    for (const auto& r : ranges) {
      if (RangeCovers(r.offset, r.size, off, sz)) {
        return;
      }
    }
    std::erase_if(ranges,
                  [&](const CtxRange& r) { return RangeCovers(off, sz, r.offset, r.size); });
    ranges.push_back(CtxRange{.offset = off, .size = sz});
  }

  void KillCovered(std::uint32_t off, std::uint32_t sz) {
    if (all_live) {
      return;
    }
    std::erase_if(ranges,
                  [&](const CtxRange& r) { return RangeCovers(off, sz, r.offset, r.size); });
  }

  [[nodiscard]] bool OverlapsAny(std::uint32_t off, std::uint32_t sz) const noexcept {
    if (all_live) {
      return true;
    }
    for (const auto& r : ranges) {
      if (RangesOverlap(off, sz, r.offset, r.size)) {
        return true;
      }
    }
    return false;
  }

  bool UnionWith(const CtxRangeSet& other) {
    if (all_live) {
      return false;
    }
    if (other.all_live) {
      SetAll();
      return true;
    }
    bool changed = false;
    for (const auto& r : other.ranges) {
      bool covered = false;
      for (const auto& cur : ranges) {
        if (RangeCovers(cur.offset, cur.size, r.offset, r.size)) {
          covered = true;
          break;
        }
      }
      if (!covered) {
        Add(r.offset, r.size);
        changed = true;
      }
    }
    return changed;
  }

  [[nodiscard]] bool Equals(const CtxRangeSet& other) const noexcept {
    if (all_live != other.all_live) {
      return false;
    }
    if (all_live) {
      return true;
    }
    if (ranges.size() != other.ranges.size()) {
      return false;
    }
    for (const auto& r : ranges) {
      if (std::ranges::find(other.ranges, r) == other.ranges.end()) {
        return false;
      }
    }
    return true;
  }
};

void RunGlobalContextOptimization(hir::HIRModule& module, AotOptimizeStats& stats) {
  if (!module.IsCfgValid()) {
    hir::ControlFlowAnalysisPass cfa;
    cfa.Run(module, hir::CompilerOptions{});
  }

  const std::uint32_t num_blocks = module.BlockCount();
  if (num_blocks == 0U) {
    return;
  }

  // ---- Part A: Backward CFG liveness dead kStoreContext elimination ----
  // Track all context ranges ever read or written in the module so we can also track
  // killed slots precisely even when `all_live` is initially set at function exits!
  // We materialize a universe of accessed slots (plus a sentinel bit for unknown/external slots).
  std::vector<CtxRange> universe;
  for (const hir::HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
    for (const hir::HIRInstr* instr = b->instr_head; instr != nullptr; instr = instr->next) {
      if (instr->opcode == hir::Opcode::kLoadContext) {
        const auto off = static_cast<std::uint32_t>(instr->src1.offset);
        const std::uint32_t sz = hir::TypeByteSize(instr->dest->type);
        const CtxRange r{.offset = off, .size = sz};
        if (std::ranges::find(universe, r) == universe.end()) {
          universe.push_back(r);
        }
      } else if (instr->opcode == hir::Opcode::kStoreContext) {
        const auto off = static_cast<std::uint32_t>(instr->src1.offset);
        const std::uint32_t sz = hir::TypeByteSize(instr->src2.value->type);
        const CtxRange r{.offset = off, .size = sz};
        if (std::ranges::find(universe, r) == universe.end()) {
          universe.push_back(r);
        }
      }
    }
  }

  if (!universe.empty()) {
    CtxRangeSet universe_set{};
    for (const auto& r : universe) {
      universe_set.Add(r.offset, r.size);
    }

    std::vector<CtxRangeSet> live_in(num_blocks);
    std::vector<CtxRangeSet> live_out(num_blocks);

    // Initialize exit blocks to have all universe slots live-out (exact architectural state).
    const auto& rpo = module.RpoBlocks();
    bool changed = true;
    std::uint32_t iters = 0U;
    while (changed && iters < 32U) {
      changed = false;
      ++iters;
      for (std::size_t ri = rpo.size(); ri > 0U; --ri) {
        hir::HIRBlock* b = rpo[ri - 1U];
        if (!b->reachable) {
          continue;
        }
        CtxRangeSet out_set{};
        if (b->outgoing_edge_count == 0U) {
          out_set = universe_set;
        } else {
          for (const hir::HIREdge* e = b->outgoing_edge_head; e != nullptr; e = e->src_next) {
            if (e->dst != nullptr) {
              (void)out_set.UnionWith(live_in[e->dst->ordinal]);
            }
          }
        }

        CtxRangeSet cur = out_set;
        for (const hir::HIRInstr* instr = b->instr_tail; instr != nullptr; instr = instr->prev) {
          if (ClobbersContext(instr->opcode)) {
            cur = universe_set;
          } else if (instr->opcode == hir::Opcode::kStoreContext) {
            const auto off = static_cast<std::uint32_t>(instr->src1.offset);
            const std::uint32_t sz = hir::TypeByteSize(instr->src2.value->type);
            cur.KillCovered(off, sz);
          } else if (instr->opcode == hir::Opcode::kLoadContext) {
            const auto off = static_cast<std::uint32_t>(instr->src1.offset);
            const std::uint32_t sz = hir::TypeByteSize(instr->dest->type);
            cur.Add(off, sz);
          }
        }

        if (!out_set.Equals(live_out[b->ordinal]) || !cur.Equals(live_in[b->ordinal])) {
          live_out[b->ordinal] = std::move(out_set);
          live_in[b->ordinal] = std::move(cur);
          changed = true;
        }
      }
    }

    // C-4.3: an unconverged fixed point under-approximates live_out, so deleting or sinking
    // stores based on it could drop live architectural state. Skip Part A entirely.
    const bool liveness_converged = !changed;

    // Delete dead kStoreContext instructions!
    for (hir::HIRBlock* b : rpo) {
      if (!liveness_converged) {
        break;
      }
      if (!b->reachable) {
        continue;
      }
      CtxRangeSet cur = live_out[b->ordinal];
      for (hir::HIRInstr* instr = b->instr_tail; instr != nullptr;) {
        hir::HIRInstr* prev = instr->prev;
        if (ClobbersContext(instr->opcode)) {
          cur = universe_set;
        } else if (instr->opcode == hir::Opcode::kStoreContext) {
          const auto off = static_cast<std::uint32_t>(instr->src1.offset);
          const std::uint32_t sz = hir::TypeByteSize(instr->src2.value->type);
          if (!cur.OverlapsAny(off, sz)) {
            instr->Remove();
            ++stats.dead_context_stores_eliminated;
          } else {
            cur.KillCovered(off, sz);
          }
        } else if (instr->opcode == hir::Opcode::kLoadContext) {
          const auto off = static_cast<std::uint32_t>(instr->src1.offset);
          const std::uint32_t sz = hir::TypeByteSize(instr->dest->type);
          cur.Add(off, sz);
        }
        instr = prev;
      }
    }

    // Partial Dead Store Sinking: if a block B ends in a conditional branch to (T, F),
    // and one successor `live_succ` has B as its sole predecessor while the other successor
    // `dead_succ` does NOT read context slot [off, sz) before overwriting it, sink both the
    // kStoreContext and its pure exit-only producer chain out of B into `live_succ`!
    // (Eliminates loop-carried CR0/XER packing inside hot loops while keeping 100% bit-exact
    // architectural state on loop exit!)
    for (hir::HIRBlock* b : rpo) {
      if (!liveness_converged) {
        break;
      }
      if (!b->reachable || b->outgoing_edge_count != 2U) {
        continue;
      }
      hir::HIRInstr* term = b->Terminator();
      if (term == nullptr ||
          (term->opcode != hir::Opcode::kBranchTrue && term->opcode != hir::Opcode::kBranchFalse)) {
        continue;
      }
      hir::HIRBlock* succ0 = b->outgoing_edge_head->dst;
      hir::HIRBlock* succ1 = b->outgoing_edge_head->src_next->dst;
      if (succ0 == nullptr || succ1 == nullptr || succ0 == succ1) {
        continue;
      }

      auto try_sink_into = [&](hir::HIRBlock* live_succ, hir::HIRBlock* dead_succ,
                               bool cond_value_in_live_succ) {
        if (live_succ->incoming_edge_count != 1U || live_succ == b) {
          return;
        }
        // [S7-CPU-01]: Never sink stores into a kLocalUnwindTarget block, because
        // kLocalUnwindDispatch is an implicit predecessor that skips `b`!
        for (const hir::HIRInstr* ins = live_succ->instr_head; ins != nullptr; ins = ins->next) {
          if (ins->opcode == hir::Opcode::kLocalUnwindTarget) {
            return;
          }
        }
        // Scan B backward from before terminator; collect sinkable stores.
        std::vector<CtxRange> touched_after;
        bool sunk_any = false;
        for (hir::HIRInstr* instr = term->prev; instr != nullptr;) {
          hir::HIRInstr* prev = instr->prev;
          if (ClobbersContext(instr->opcode)) {
            break;
          }
          if (instr->opcode == hir::Opcode::kLoadContext) {
            touched_after.push_back(CtxRange{
                .offset = static_cast<std::uint32_t>(instr->src1.offset),
                .size = hir::TypeByteSize(instr->dest->type),
            });
          } else if (instr->opcode == hir::Opcode::kStoreContext) {
            const auto off = static_cast<std::uint32_t>(instr->src1.offset);
            const std::uint32_t sz = hir::TypeByteSize(instr->src2.value->type);
            bool blocked = false;
            for (const auto& t : touched_after) {
              if (RangesOverlap(off, sz, t.offset, t.size)) {
                blocked = true;
                break;
              }
            }
            if (!blocked && !live_in[dead_succ->ordinal].OverlapsAny(off, sz)) {
              b->RemoveInstr(instr);
              live_succ->InsertAfter(nullptr, instr);
              ++stats.dead_context_stores_eliminated;
              sunk_any = true;
            } else {
              touched_after.push_back(CtxRange{.offset = off, .size = sz});
            }
          }
          instr = prev;
        }

        if (!sunk_any) {
          return;
        }

        // Now sink pure producer chains in B whose ONLY remaining uses are inside `live_succ`!
        std::vector<CtxRange> written_after;
        for (hir::HIRInstr* instr = term->prev; instr != nullptr;) {
          hir::HIRInstr* prev = instr->prev;
          if (ClobbersContext(instr->opcode)) {
            break;
          }
          if (instr->opcode == hir::Opcode::kStoreContext) {
            written_after.push_back(CtxRange{
                .offset = static_cast<std::uint32_t>(instr->src1.offset),
                .size = hir::TypeByteSize(instr->src2.value->type),
            });
            instr = prev;
            continue;
          }
          if (instr->dest == nullptr || !instr->dest->HasUses()) {
            instr = prev;
            continue;
          }
          bool all_uses_in_live_succ = true;
          for (const hir::Use* u = instr->dest->use_head; u != nullptr; u = u->next) {
            if (u->instr == nullptr || u->instr->block != live_succ) {
              all_uses_in_live_succ = false;
              break;
            }
          }
          if (!all_uses_in_live_succ) {
            instr = prev;
            continue;
          }

          bool can_sink = false;
          if (instr->opcode == hir::Opcode::kLoadContext) {
            const auto off = static_cast<std::uint32_t>(instr->src1.offset);
            const std::uint32_t sz = hir::TypeByteSize(instr->dest->type);
            can_sink = true;
            for (const auto& w : written_after) {
              if (RangesOverlap(off, sz, w.offset, w.size)) {
                can_sink = false;
                break;
              }
            }
          } else if (!instr->Info().HasSideEffects() && !instr->Info().IsMemory() &&
                     !instr->Info().IsTerminator() && instr->opcode != hir::Opcode::kDiv &&
                     instr->opcode != hir::Opcode::kDidCarry &&
                     instr->opcode != hir::Opcode::kDidSaturate) {
            can_sink = true;
          }

          if (can_sink) {
            b->RemoveInstr(instr);
            live_succ->InsertAfter(nullptr, instr);
            // C-4.2: the sunk load now reads its slot at the entry of `live_succ`; keep
            // live_in coherent so the symmetric try_sink_into never treats it as dead.
            if (instr->opcode == hir::Opcode::kLoadContext) {
              live_in[live_succ->ordinal].Add(static_cast<std::uint32_t>(instr->src1.offset),
                                              hir::TypeByteSize(instr->dest->type));
            }
          }
          instr = prev;
        }

        // Propagate the known boolean branch predicate constant into `live_succ` so the branch
        // comparison inside B becomes single-use (enabling cmp + b.<cc> / cbz / cbnz fusion!).
        hir::HIRValue* cond = term->src1.value;
        if (cond != nullptr && !cond->IsConstant() && IsKnownBooleanProducer(cond)) {
          hir::HIRValue* known_const =
              module.CreateConstantInteger(cond->type, cond_value_in_live_succ ? 1ULL : 0ULL);
          hir::Use* cur_use = cond->use_head;
          while (cur_use != nullptr) {
            hir::Use* next_use = cur_use->next;
            if (cur_use->instr != nullptr && cur_use->instr->block == live_succ) {
              cur_use->instr->SetSrcValue(cur_use->operand_index, known_const);
            }
            cur_use = next_use;
          }
        }
      };

      const bool s0_is_taken = (term->src2.label != nullptr && term->src2.label->block == succ0);
      const bool cond_true_on_s0 =
          (term->opcode == hir::Opcode::kBranchTrue) ? s0_is_taken : !s0_is_taken;
      try_sink_into(succ0, succ1, cond_true_on_s0);
      try_sink_into(succ1, succ0, !cond_true_on_s0);
    }
  }

  // ---- Part B: Forward dominator kLoadContext forwarding across blocks ----
  struct BlockCtxSummary {
    bool clobbers_all = false;
    std::vector<CtxRange> written_ranges;
    // Final known SSA value for each (offset, type) live at the end of this block.
    std::unordered_map<std::uint32_t, hir::HIRValue*> exit_values;
  };

  std::vector<BlockCtxSummary> summaries(num_blocks);
  for (const hir::HIRBlock* b : module.RpoBlocks()) {
    if (!b->reachable) {
      continue;
    }
    auto& sum = summaries[b->ordinal];
    for (const hir::HIRInstr* instr = b->instr_head; instr != nullptr; instr = instr->next) {
      if (ClobbersContext(instr->opcode)) {
        sum.clobbers_all = true;
        sum.exit_values.clear();
      } else if (instr->opcode == hir::Opcode::kStoreContext) {
        const auto off = static_cast<std::uint32_t>(instr->src1.offset);
        const std::uint32_t sz = hir::TypeByteSize(instr->src2.value->type);
        sum.written_ranges.push_back(CtxRange{.offset = off, .size = sz});
        for (auto it = sum.exit_values.begin(); it != sum.exit_values.end();) {
          if (RangesOverlap(off, sz, it->first, hir::TypeByteSize(it->second->type))) {
            it = sum.exit_values.erase(it);
          } else {
            ++it;
          }
        }
        sum.exit_values[off] = instr->src2.value;
      } else if (instr->opcode == hir::Opcode::kLoadContext) {
        const auto off = static_cast<std::uint32_t>(instr->src1.offset);
        const std::uint32_t sz = hir::TypeByteSize(instr->dest->type);
        bool overlaps = false;
        for (const auto& [k_off, k_val] : sum.exit_values) {
          if (RangesOverlap(off, sz, k_off, hir::TypeByteSize(k_val->type))) {
            overlaps = true;
            break;
          }
        }
        if (!overlaps) {
          sum.exit_values[off] = instr->dest;
        }
      }
    }
  }

  // Helper: check if any intermediate block strictly between dominator D and B modifies [off, sz).
  // Reuses a generational visited array and flat worklist across queries (O(B) one-time alloc).
  std::vector<std::uint32_t> path_visited_gen(num_blocks, 0U);
  std::uint32_t path_gen = 0U;
  std::vector<const hir::HIRBlock*> path_worklist;
  auto path_is_clean = [&](const hir::HIRBlock* dom, const hir::HIRBlock* target, std::uint32_t off,
                           std::uint32_t sz) -> bool {
    ++path_gen;
    if (path_gen == 0U) {
      std::ranges::fill(path_visited_gen, 0U);
      path_gen = 1U;
    }
    path_worklist.clear();
    for (const hir::HIREdge* e = target->incoming_edge_head; e != nullptr; e = e->dst_next) {
      if (e->src != nullptr && e->src != dom && path_visited_gen[e->src->ordinal] != path_gen) {
        path_visited_gen[e->src->ordinal] = path_gen;
        path_worklist.push_back(e->src);
      }
    }
    for (std::size_t head = 0U; head < path_worklist.size(); ++head) {
      const hir::HIRBlock* cur = path_worklist[head];
      const auto& s = summaries[cur->ordinal];
      if (s.clobbers_all) {
        return false;
      }
      for (const auto& wr : s.written_ranges) {
        if (RangesOverlap(off, sz, wr.offset, wr.size)) {
          return false;
        }
      }
      for (const hir::HIREdge* e = cur->incoming_edge_head; e != nullptr; e = e->dst_next) {
        if (e->src != nullptr && e->src != dom && path_visited_gen[e->src->ordinal] != path_gen) {
          path_visited_gen[e->src->ordinal] = path_gen;
          path_worklist.push_back(e->src);
        }
      }
    }
    return true;
  };

  // C-4.1: forwarded (removed) kLoadContext defs may still be cached inside other blocks'
  // exit_values; always resolve through this forwarding map before using a cached value.
  std::unordered_map<const hir::HIRValue*, hir::HIRValue*> forwarded;
  auto resolve = [&](hir::HIRValue* v) -> hir::HIRValue* {
    for (auto it = forwarded.find(v); it != forwarded.end(); it = forwarded.find(v)) {
      v = it->second;
    }
    return v;
  };

  for (hir::HIRBlock* b : module.RpoBlocks()) {
    if (!b->reachable || b->idom == nullptr || b->idom == b) {
      continue;
    }
    std::vector<CtxRange> local_writes;
    for (hir::HIRInstr* instr = b->instr_head; instr != nullptr;) {
      hir::HIRInstr* next = instr->next;
      if (ClobbersContext(instr->opcode)) {
        break;
      }
      if (instr->opcode == hir::Opcode::kStoreContext) {
        local_writes.push_back(CtxRange{
            .offset = static_cast<std::uint32_t>(instr->src1.offset),
            .size = hir::TypeByteSize(instr->src2.value->type),
        });
      } else if (instr->opcode == hir::Opcode::kLoadContext) {
        const auto off = static_cast<std::uint32_t>(instr->src1.offset);
        const std::uint32_t sz = hir::TypeByteSize(instr->dest->type);
        bool written_locally = false;
        for (const auto& lw : local_writes) {
          if (RangesOverlap(off, sz, lw.offset, lw.size)) {
            written_locally = true;
            break;
          }
        }
        if (!written_locally) {
          // Walk immediate dominator chain to find a clean dominating value.
          const hir::HIRBlock* dom = b->idom;
          while (dom != nullptr) {
            const auto& dsum = summaries[dom->ordinal];
            hir::HIRValue* replacement = nullptr;
            if (const auto it = dsum.exit_values.find(off); it != dsum.exit_values.end()) {
              replacement = resolve(it->second);
            }
            if (replacement != nullptr &&
                (replacement->IsConstant() || replacement->def != nullptr) &&
                replacement->type == instr->dest->type) {
              if (replacement != instr->dest && path_is_clean(dom, b, off, sz)) {
                hir::HIRValue* old_def = instr->dest;
                hir::HIRInstr::ReplaceAllUsesWith(old_def, replacement);
                forwarded[old_def] = replacement;
                instr->Remove();
                ++stats.cross_block_loads_forwarded;
              }
              break;
            }
            if (dsum.clobbers_all) {
              break;
            }
            bool dom_wrote = false;
            for (const auto& wr : dsum.written_ranges) {
              if (RangesOverlap(off, sz, wr.offset, wr.size)) {
                dom_wrote = true;
                break;
              }
            }
            if (dom_wrote || dom == dom->idom) {
              break;
            }
            dom = dom->idom;
          }
        }
      }
      instr = next;
    }
  }
}

// ============================================================================
// Tier-2 HIR Optimization Pass 3: Strength Reduction & Constant Reassociation
// ============================================================================

[[nodiscard]] bool HasFlagConsumer(const hir::HIRValue* val) noexcept {
  if (val == nullptr) {
    return false;
  }
  for (const hir::Use* u = val->use_head; u != nullptr; u = u->next) {
    if (u->instr != nullptr && (u->instr->opcode == hir::Opcode::kDidCarry ||
                                u->instr->opcode == hir::Opcode::kDidSaturate)) {
      return true;
    }
  }
  return false;
}

void RunAlgebraicAndStrengthReduction(hir::HIRModule& module, AotOptimizeStats& stats) {
  for (hir::HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
    for (hir::HIRInstr* instr = b->instr_head; instr != nullptr;) {
      hir::HIRInstr* next = instr->next;
      const hir::Opcode op = instr->opcode;

      // 1. Strength reduction: Mul by power-of-2 -> Shl
      if (op == hir::Opcode::kMul && instr->dest != nullptr &&
          (instr->dest->type == hir::TypeName::kInt32 ||
           instr->dest->type == hir::TypeName::kInt64)) {
        hir::HIRValue* lhs = instr->src1.value;
        hir::HIRValue* rhs = instr->src2.value;
        if (lhs != nullptr && rhs != nullptr) {
          if (lhs->IsConstant() && !rhs->IsConstant()) {
            std::swap(lhs, rhs);
          }
          if (rhs->IsConstant()) {
            const std::uint64_t c = rhs->ConstantMaskedUint64();
            if (c > 1ULL && std::has_single_bit(c)) {
              const auto sh = static_cast<std::uint8_t>(std::countr_zero(c));
              instr->ReplaceOpcode(hir::Opcode::kShl);
              instr->SetSrc1(lhs);
              instr->SetSrc2(module.CreateConstantUint8(sh));
              ++stats.algebraic_simplifications;
              instr = next;
              continue;
            }
          }
        }
      }

      // 2. Strength reduction: unsigned Div by power-of-2 -> Shr
      if (op == hir::Opcode::kDiv && instr->dest != nullptr &&
          (instr->dest->type == hir::TypeName::kInt32 ||
           instr->dest->type == hir::TypeName::kInt64) &&
          hir::HasArithFlag(static_cast<hir::ArithFlags>(instr->flags),
                            hir::ArithFlags::kUnsigned)) {
        hir::HIRValue* lhs = instr->src1.value;
        hir::HIRValue* rhs = instr->src2.value;
        if (lhs != nullptr && rhs != nullptr && rhs->IsConstant()) {
          const std::uint64_t c = rhs->ConstantMaskedUint64();
          if (c > 1ULL && std::has_single_bit(c)) {
            const auto sh = static_cast<std::uint8_t>(std::countr_zero(c));
            instr->ReplaceOpcode(hir::Opcode::kShr);
            instr->SetSrc1(lhs);
            instr->SetSrc2(module.CreateConstantUint8(sh));
            ++stats.algebraic_simplifications;
            instr = next;
            continue;
          }
        }
      }

      // 3. Constant reassociation: (x op c1) op c2 -> x op (c1 op' c2)
      if ((op == hir::Opcode::kAdd || op == hir::Opcode::kSub || op == hir::Opcode::kAnd ||
           op == hir::Opcode::kOr || op == hir::Opcode::kXor) &&
          instr->dest != nullptr && hir::IsIntegerType(instr->dest->type) &&
          !HasFlagConsumer(instr->dest) && instr->src1.value != nullptr &&
          instr->src2.value != nullptr && instr->src2.value->IsConstant()) {
        hir::HIRValue* inner_val = instr->src1.value;
        if (inner_val->def != nullptr && inner_val->def->opcode == op &&
            inner_val->def->src1.value != nullptr && inner_val->def->src2.value != nullptr &&
            inner_val->def->src2.value->IsConstant() && !HasFlagConsumer(inner_val)) {
          hir::HIRValue* x = inner_val->def->src1.value;
          const std::uint64_t c1 = inner_val->def->src2.value->ConstantMaskedUint64();
          const std::uint64_t c2 = instr->src2.value->ConstantMaskedUint64();
          std::uint64_t combined = 0ULL;
          if (op == hir::Opcode::kAdd || op == hir::Opcode::kSub) {
            combined = c1 + c2;
          } else if (op == hir::Opcode::kAnd) {
            combined = c1 & c2;
          } else if (op == hir::Opcode::kOr) {
            combined = c1 | c2;
          } else {
            combined = c1 ^ c2;
          }
          instr->SetSrc1(x);
          instr->SetSrc2(module.CreateConstantInteger(instr->dest->type, combined));
          ++stats.algebraic_simplifications;
        }
      }

      // 4. Redundant VecSwizzle elimination (identity 0xE4, or swizzle of already-splatted vector
      //    such as VecDotProduct3 / VecDotProduct4 / 32-bit VecSplat).
      if (op == hir::Opcode::kVecSwizzle && instr->src1.value != nullptr) {
        const auto mask = static_cast<std::uint32_t>(instr->src2.imm_u64) & 0xFFU;
        hir::HIRValue* src = instr->src1.value;
        bool redundant = (mask == 0xE4U);
        if (!redundant && src->def != nullptr) {
          const hir::Opcode sop = src->def->opcode;
          if (sop == hir::Opcode::kVecDotProduct3 || sop == hir::Opcode::kVecDotProduct4) {
            redundant = true;
          } else if (sop == hir::Opcode::kVecSplat) {
            const hir::VecLaneType lane = hir::UnpackVecLaneType(src->def->flags);
            if (lane == hir::VecLaneType::kFloat32 || lane == hir::VecLaneType::kInt32 ||
                lane == hir::VecLaneType::kUint32) {
              redundant = true;
            }
          }
        }
        if (redundant) {
          hir::HIRInstr::ReplaceAllUsesWith(instr->dest, src);
          instr->Remove();
          ++stats.algebraic_simplifications;
          instr = next;
          continue;
        }
      }

      instr = next;
    }
  }
}

// ============================================================================
// Tier-2 HIR Optimization Pass 4: Loop-Invariant Code Motion (LICM)
// ============================================================================

[[nodiscard]] bool IsLicmHoistableOpcode(hir::Opcode op) noexcept {
  switch (op) {
    case hir::Opcode::kAssign:
    case hir::Opcode::kCast:
    case hir::Opcode::kZeroExtend:
    case hir::Opcode::kSignExtend:
    case hir::Opcode::kTruncate:
    case hir::Opcode::kRound:
    case hir::Opcode::kByteSwap:
    case hir::Opcode::kAdd:
    case hir::Opcode::kSub:
    case hir::Opcode::kMul:
    case hir::Opcode::kMulHi:
    case hir::Opcode::kNeg:
    case hir::Opcode::kAbs:
    case hir::Opcode::kAnd:
    case hir::Opcode::kOr:
    case hir::Opcode::kXor:
    case hir::Opcode::kNot:
    case hir::Opcode::kShl:
    case hir::Opcode::kShr:
    case hir::Opcode::kSha:
    case hir::Opcode::kRotateLeft:
    case hir::Opcode::kCountLeadingZeros:
    case hir::Opcode::kPopCount:
    case hir::Opcode::kSelect:
    case hir::Opcode::kCompareEq:
    case hir::Opcode::kCompareNe:
    case hir::Opcode::kCompareSlt:
    case hir::Opcode::kCompareSle:
    case hir::Opcode::kCompareSgt:
    case hir::Opcode::kCompareSge:
    case hir::Opcode::kCompareUlt:
    case hir::Opcode::kCompareUle:
    case hir::Opcode::kCompareUgt:
    case hir::Opcode::kCompareUge:
    case hir::Opcode::kExtractBit:
    case hir::Opcode::kSetBit:
    case hir::Opcode::kBitfieldExtract:
    case hir::Opcode::kBitfieldInsert:
    case hir::Opcode::kFpAdd:
    case hir::Opcode::kFpSub:
    case hir::Opcode::kFpMul:
    case hir::Opcode::kFpNeg:
    case hir::Opcode::kFpAbs:
    case hir::Opcode::kFpMin:
    case hir::Opcode::kFpMax:
    case hir::Opcode::kFpSelect:
    case hir::Opcode::kVecLoadConst:
    case hir::Opcode::kVecSplat:
    case hir::Opcode::kVecExtract:
    case hir::Opcode::kVecInsert:
    case hir::Opcode::kVecPermute:
    case hir::Opcode::kVecSwizzle:
    case hir::Opcode::kVecAdd:
    case hir::Opcode::kVecSub:
    case hir::Opcode::kVecMul:
    case hir::Opcode::kVecMulAdd:
    case hir::Opcode::kVecNeg:
    case hir::Opcode::kVecAbs:
    case hir::Opcode::kVecMin:
    case hir::Opcode::kVecMax:
    case hir::Opcode::kVecAnd:
    case hir::Opcode::kVecAndNot:
    case hir::Opcode::kVecOr:
    case hir::Opcode::kVecXor:
    case hir::Opcode::kVecNot:
    case hir::Opcode::kVecSelect:
    case hir::Opcode::kVecCompareEq:
    case hir::Opcode::kVecCompareGt:
    case hir::Opcode::kVecCompareGe:
    case hir::Opcode::kVecCompareCr6:
    case hir::Opcode::kVecDotProduct3:
    case hir::Opcode::kVecDotProduct4:
    case hir::Opcode::kVecFloor:
    case hir::Opcode::kVecCeil:
    case hir::Opcode::kVecTrunc:
    case hir::Opcode::kVecRound:
    case hir::Opcode::kVecConvertI2F:
    case hir::Opcode::kVecConvertF2I:
      return true;
    default:
      return false;
  }
}

void RunLoopInvariantCodeMotion(hir::HIRModule& module, AotOptimizeStats& stats) {
  hir::ControlFlowAnalysisPass cfa;
  cfa.Run(module, hir::CompilerOptions{});

  const std::uint32_t num_blocks = module.BlockCount();
  if (num_blocks < 2U) {
    return;
  }

  // Group back-edges by loop header in deterministic RPO order.
  std::vector<hir::HIRBlock*> header_order;
  std::unordered_map<hir::HIRBlock*, std::vector<hir::HIRBlock*>> header_to_tails;
  for (hir::HIRBlock* b : module.RpoBlocks()) {
    if (!b->reachable) {
      continue;
    }
    for (const hir::HIREdge* e = b->outgoing_edge_head; e != nullptr; e = e->src_next) {
      if (e->IsBackEdge() && e->dst != nullptr && e->dst->reachable) {
        if (!header_to_tails.contains(e->dst)) {
          header_order.push_back(e->dst);
        }
        header_to_tails[e->dst].push_back(b);
      }
    }
  }

  for (hir::HIRBlock* header : header_order) {
    const auto& tails = header_to_tails.at(header);
    if (header == module.EntryBlock()) {
      continue;
    }

    // Collect natural loop body blocks.
    std::unordered_set<hir::HIRBlock*> loop_blocks;
    loop_blocks.insert(header);
    std::queue<hir::HIRBlock*> work;
    for (hir::HIRBlock* tail : tails) {
      if (loop_blocks.insert(tail).second) {
        work.push(tail);
      }
    }
    while (!work.empty()) {
      hir::HIRBlock* cur = work.front();
      work.pop();
      for (const hir::HIREdge* e = cur->incoming_edge_head; e != nullptr; e = e->dst_next) {
        if (e->src != nullptr && e->src->reachable && loop_blocks.insert(e->src).second) {
          work.push(e->src);
        }
      }
    }

    // Verify reducible single-entry loop and find unique dominating preheader.
    hir::HIRBlock* preheader = nullptr;
    bool valid_single_entry = true;
    for (const hir::HIREdge* e = header->incoming_edge_head; e != nullptr; e = e->dst_next) {
      if (e->src == nullptr || !e->src->reachable || loop_blocks.contains(e->src)) {
        continue;
      }
      if (preheader != nullptr && preheader != e->src) {
        valid_single_entry = false;
        break;
      }
      preheader = e->src;
    }
    if (!valid_single_entry || preheader == nullptr || !preheader->Dominates(header)) {
      continue;
    }

    // Scan loop for context writes and context clobbers (in deterministic RPO order).
    bool loop_clobbers_context = false;
    std::vector<CtxRange> loop_ctx_writes;
    for (hir::HIRBlock* lb : module.RpoBlocks()) {
      if (!loop_blocks.contains(lb)) {
        continue;
      }
      for (const hir::HIRInstr* instr = lb->instr_head; instr != nullptr; instr = instr->next) {
        if (ClobbersContext(instr->opcode)) {
          loop_clobbers_context = true;
        } else if (instr->opcode == hir::Opcode::kStoreContext) {
          loop_ctx_writes.push_back(CtxRange{
              .offset = static_cast<std::uint32_t>(instr->src1.offset),
              .size = hir::TypeByteSize(instr->src2.value->type),
          });
        }
      }
    }

    auto operand_invariant = [&](const hir::HIRValue* val) noexcept -> bool {
      if (val == nullptr || val->IsConstant()) {
        return true;
      }
      if (val->def == nullptr || val->def->block == nullptr) {
        return false;
      }
      return !loop_blocks.contains(val->def->block) && val->def->block->Dominates(preheader);
    };

    // Iteratively hoist loop-invariant instructions into `preheader` (before its terminator).
    bool progress = true;
    while (progress) {
      progress = false;
      for (hir::HIRBlock* lb : module.RpoBlocks()) {
        if (!loop_blocks.contains(lb)) {
          continue;
        }
        for (hir::HIRInstr* instr = lb->instr_head; instr != nullptr;) {
          hir::HIRInstr* next = instr->next;
          if (instr->dest == nullptr || HasFlagConsumer(instr->dest)) {
            instr = next;
            continue;
          }

          bool can_hoist = false;
          if (instr->opcode == hir::Opcode::kLoadContext) {
            if (!loop_clobbers_context) {
              const auto off = static_cast<std::uint32_t>(instr->src1.offset);
              const std::uint32_t sz = hir::TypeByteSize(instr->dest->type);
              bool written_in_loop = false;
              for (const auto& wr : loop_ctx_writes) {
                if (RangesOverlap(off, sz, wr.offset, wr.size)) {
                  written_in_loop = true;
                  break;
                }
              }
              can_hoist = !written_in_loop;
            }
          } else if (IsLicmHoistableOpcode(instr->opcode)) {
            can_hoist = operand_invariant(instr->GetSrcValue(1U)) &&
                        operand_invariant(instr->GetSrcValue(2U)) &&
                        operand_invariant(instr->GetSrcValue(3U));
          }

          if (can_hoist) {
            // Unlink from `lb` (preserving use-def links!) and insert into `preheader`.
            lb->RemoveInstr(instr);
            hir::HIRInstr* term = preheader->Terminator();
            if (term != nullptr) {
              preheader->InsertBefore(term, instr);
            } else {
              preheader->AppendInstr(instr);
            }
            ++stats.licm_hoisted_instructions;
            progress = true;
          }
          instr = next;
        }
      }
    }
  }
}

// ============================================================================
// Cross-Block Hot PPCContext Register Promotion Planner
// ============================================================================

struct PromotedSlot {
  std::uint32_t offset = 0U;
  hir::TypeName type = hir::TypeName::kInt64;
  hir::RegClass reg_class = hir::RegClass::kGpr;
  std::uint8_t host_reg = hir::invalid_reg_index;
  bool ever_read = false;
  bool ever_written = false;
  std::uint32_t score = 0U;
};

struct PromotionPlan {
  std::vector<PromotedSlot> slots;
  std::unordered_map<std::uint32_t, std::size_t> offset_to_slot;
  std::uint32_t promoted_gpr_mask = 0U;
  std::uint32_t promoted_vec_mask = 0U;
  bool is_leaf = true;

  [[nodiscard]] const PromotedSlot* Find(std::uint32_t offset, hir::TypeName type) const noexcept {
    const auto it = offset_to_slot.find(offset);
    if (it == offset_to_slot.end()) {
      return nullptr;
    }
    const PromotedSlot& slot = slots[it->second];
    return slot.type == type ? &slot : nullptr;
  }
};

[[nodiscard]] PromotionPlan BuildPromotionPlan(const hir::HIRModule& module, bool enable) {
  PromotionPlan plan{};
  if (!enable || module.EntryBlock() == nullptr) {
    return plan;
  }

  // Mark blocks participating in natural loops (weight 16x vs 1x outside loops).
  const std::uint32_t num_blocks = module.BlockCount();
  std::vector<bool> in_loop(num_blocks, false);
  for (const hir::HIRBlock* b : module.RpoBlocks()) {
    if (!b->reachable) {
      continue;
    }
    for (const hir::HIREdge* e = b->outgoing_edge_head; e != nullptr; e = e->src_next) {
      if (e->IsBackEdge() && e->dst != nullptr) {
        in_loop[e->dst->ordinal] = true;
        in_loop[b->ordinal] = true;
        std::queue<const hir::HIRBlock*> q;
        q.push(b);
        while (!q.empty()) {
          const hir::HIRBlock* cur = q.front();
          q.pop();
          if (cur == e->dst) {
            continue;
          }
          for (const hir::HIREdge* ie = cur->incoming_edge_head; ie != nullptr; ie = ie->dst_next) {
            if (ie->src != nullptr && !in_loop[ie->src->ordinal]) {
              in_loop[ie->src->ordinal] = true;
              q.push(ie->src);
            }
          }
        }
      }
    }
  }

  struct SlotCandidate {
    std::uint32_t offset = 0U;
    std::uint32_t size = 0U;
    hir::TypeName type = hir::TypeName::kVoid;
    bool conflicted = false;
    bool ever_read = false;
    bool ever_written = false;
    std::uint32_t score = 0U;
  };

  std::unordered_map<std::uint32_t, SlotCandidate> candidates;

  for (const hir::HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
    const std::uint32_t weight = (b->ordinal < num_blocks && in_loop[b->ordinal]) ? 16U : 1U;
    for (const hir::HIRInstr* instr = b->instr_head; instr != nullptr; instr = instr->next) {
      if (ClobbersContext(instr->opcode)) {
        plan.is_leaf = false;
      }
      if (instr->opcode != hir::Opcode::kLoadContext &&
          instr->opcode != hir::Opcode::kStoreContext) {
        continue;
      }
      const auto off = static_cast<std::uint32_t>(instr->src1.offset);
      const hir::TypeName ty = (instr->opcode == hir::Opcode::kLoadContext)
                                   ? instr->dest->type
                                   : instr->src2.value->type;
      const std::uint32_t sz = hir::TypeByteSize(ty);

      auto& cand = candidates[off];
      if (cand.type == hir::TypeName::kVoid) {
        cand.offset = off;
        cand.size = sz;
        cand.type = ty;
      } else if (cand.type != ty || cand.size != sz) {
        cand.conflicted = true;
      }
      if (instr->opcode == hir::Opcode::kLoadContext) {
        cand.ever_read = true;
      } else {
        cand.ever_written = true;
      }
      cand.score += weight;
    }
  }

  // Reject any pair of overlapping context ranges (safety against partial-register aliasing).
  std::vector<SlotCandidate> valid_gprs;
  std::vector<SlotCandidate> valid_vecs;
  for (auto& [off, cand] : candidates) {
    if (cand.conflicted || cand.score < 2U || !IsPromotableContextSlot(off, cand.type)) {
      continue;
    }
    bool overlaps = false;
    for (const auto& [other_off, other] : candidates) {
      if (other_off != off && RangesOverlap(off, cand.size, other_off, other.size)) {
        overlaps = true;
        break;
      }
    }
    if (overlaps) {
      continue;
    }
    if (hir::IsIntegerType(cand.type)) {
      valid_gprs.push_back(cand);
    } else if (hir::IsFloatType(cand.type) || hir::IsVectorType(cand.type)) {
      valid_vecs.push_back(cand);
    }
  }

  auto by_score_desc = [](const SlotCandidate& a, const SlotCandidate& b) {
    if (a.score != b.score) {
      return a.score > b.score;
    }
    return a.offset < b.offset;
  };
  std::ranges::sort(valid_gprs, by_score_desc);
  std::ranges::sort(valid_vecs, by_score_desc);

  // Assign ARM64 GPRs: callee-saved x24..x28 first, plus caller-saved x10..x15 in leaf functions.
  // (NEVER touch x18, pinned x19..x23, scratch x16..x17, FP x29, LR x30, SP x31!)
  constexpr std::array<std::uint8_t, 5> k_callee_gprs = {24U, 25U, 26U, 27U, 28U};
  constexpr std::array<std::uint8_t, 6> k_leaf_extra_gprs = {10U, 11U, 12U, 13U, 14U, 15U};
  std::vector<std::uint8_t> gpr_pool(k_callee_gprs.begin(), k_callee_gprs.end());
  if (plan.is_leaf) {
    gpr_pool.insert(gpr_pool.end(), k_leaf_extra_gprs.begin(), k_leaf_extra_gprs.end());
  }

  for (std::size_t i = 0U; i < valid_gprs.size() && i < gpr_pool.size(); ++i) {
    const std::uint8_t reg = gpr_pool[i];
    const auto& c = valid_gprs[i];
    plan.offset_to_slot[c.offset] = plan.slots.size();
    plan.slots.push_back(PromotedSlot{
        .offset = c.offset,
        .type = c.type,
        .reg_class = hir::RegClass::kGpr,
        .host_reg = reg,
        .ever_read = c.ever_read,
        .ever_written = c.ever_written,
        .score = c.score,
    });
    plan.promoted_gpr_mask |= (1U << reg);
  }

  // Assign NEON vector/FP registers (CPU-OPT-8):
  //   - Scalar FPRs (kFloat32/kFloat64) take AAPCS64 callee-saved d8..d15 (v8..v15) FIRST so they
  //     survive all C++ helper calls with ZERO stack spills!
  //   - 128-bit VRs (kVec128) take v16..v23 FIRST, preserving d8..d15 for scalar FPRs and SSA
  //     floats live across C++ helper calls (falling back to remaining v8..v15 only when >8 VRs).
  constexpr std::array<std::uint8_t, 16> k_scalar_first_pool = {
      8U, 9U, 10U, 11U, 12U, 13U, 14U, 15U, 16U, 17U, 18U, 19U, 20U, 21U, 22U, 23U,
  };
  constexpr std::array<std::uint8_t, 16> k_vec128_first_pool = {
      16U, 17U, 18U, 19U, 20U, 21U, 22U, 23U, 8U, 9U, 10U, 11U, 12U, 13U, 14U, 15U,
  };
  std::uint32_t used_pool_mask = 0U;
  for (const auto& c : valid_vecs) {
    const auto& pool = hir::IsFloatType(c.type) ? k_scalar_first_pool : k_vec128_first_pool;
    std::uint8_t chosen_reg = 0xFFU;
    for (const std::uint8_t reg : pool) {
      if ((used_pool_mask & (1U << reg)) == 0U) {
        chosen_reg = reg;
        break;
      }
    }
    if (chosen_reg == 0xFFU) {
      break;
    }
    used_pool_mask |= (1U << chosen_reg);
    plan.offset_to_slot[c.offset] = plan.slots.size();
    plan.slots.push_back(PromotedSlot{
        .offset = c.offset,
        .type = c.type,
        .reg_class = hir::RegClass::kVec,
        .host_reg = chosen_reg,
        .ever_read = c.ever_read,
        .ever_written = c.ever_written,
        .score = c.score,
    });
    plan.promoted_vec_mask |= (1U << chosen_reg);
  }

  return plan;
}

// ============================================================================
// Tier-2 Relocatable Optimizing ARM64 Policy & Lowerer Adapter (CPU-ARCH-NOTE)
// ============================================================================

class AotRelocPolicy {
 public:
  static constexpr bool use_load_stack_probe = true;
  static constexpr bool supports_promoted_context = true;
  static constexpr bool supports_compare_branch_fusion = true;
  static constexpr bool supports_jump_tables = true;
  static constexpr bool needs_null_reservation_guard = true;
  static constexpr bool dynamic_clock_freq_check = true;
  static constexpr std::size_t max_scratch_bytes = 32ULL * 1024ULL * 1024ULL;
  static constexpr std::size_t initial_min_scratch_bytes = 64ULL * 1024ULL;

  struct StubState {
    std::unordered_map<const hir::HIRValue*, std::uint8_t> direct_promoted_src;
    std::unordered_map<const hir::HIRValue*, std::uint8_t> direct_promoted_dst;
  };

  AotRelocPolicy(const AotCompileOptions& options, const PromotionPlan& promotion,
                 std::span<const ObservedIndirectSite> indirect_sites,
                 const std::unordered_map<std::uint32_t, AotContextSummary>* callee_summaries)
      : options_(options), promotion_(promotion), callee_summaries_(callee_summaries) {
    for (const auto& site : indirect_sites) {
      if (!site.targets.empty()) {
        indirect_targets_by_pc_[site.site_addr] = site.targets;
      }
    }
  }

  [[nodiscard]] bool CanUseFastmemMmio() const noexcept { return options_.fastmem_mmio_enabled; }
  [[nodiscard]] bool UseHardwareTrapInstruction() const noexcept {
    return options_.use_hardware_trap_instruction;
  }
  [[nodiscard]] static constexpr bool HasReservationTable() noexcept { return true; }
  [[nodiscard]] static constexpr bool HasMmioRead32() noexcept { return true; }
  [[nodiscard]] static constexpr bool HasMmioWrite32() noexcept { return true; }
  [[nodiscard]] std::uint32_t GuestCodeBase() const noexcept { return options_.guest_code_base; }
  [[nodiscard]] std::uint32_t GuestCodeSize() const noexcept { return options_.guest_code_size; }
  [[nodiscard]] bool EnableCompareBranchFusion() const noexcept {
    return options_.enable_compare_branch_fusion;
  }
  [[nodiscard]] std::uint32_t ExtraUsedGprMask() const noexcept {
    return promotion_.promoted_gpr_mask;
  }
  [[nodiscard]] std::uint32_t ExtraUsedVecMask() const noexcept {
    return promotion_.promoted_vec_mask;
  }
  [[nodiscard]] bool HasPromotedSlots() const noexcept { return !promotion_.slots.empty(); }

  void OnResetEmission() {
    relocations_.clear();
    summary_callees_used_.clear();
    block_byte_offsets_.clear();
    jump_table_labels_.clear();
    direct_promoted_src_.clear();
    direct_promoted_dst_.clear();
    has_runtime_cpp_helper_ = false;
    has_guest_call_ = false;
    stat_flushes_elided_ = 0U;
    stat_reloads_elided_ = 0U;
    stat_d8_d15_saves_elided_ = 0U;
    for (const auto& jt : active_jump_tables_) {
      jump_table_labels_.try_emplace(jt.table_index);
    }
  }

  void OnCppHelperCall() noexcept { has_runtime_cpp_helper_ = true; }
  void OnGuestCall() noexcept { has_guest_call_ = true; }
  void OnD8D15SaveElided() noexcept { ++stat_d8_d15_saves_elided_; }

  void EmitRelocMov64(a64::A64LowererBase& base, std::uint8_t reg_idx, AotRelocKind kind,
                      std::uint64_t target) {
    assert(reg_idx < 31U && reg_idx != a64::reg_idx_forbidden_x18);
    CodeGenerator& cg = base.Asm();
    const auto word_offset = static_cast<std::uint32_t>(cg.getSize() / sizeof(std::uint32_t));
    relocations_.push_back(AotRelocation{
        .code_word_offset = word_offset,
        .kind = kind,
        .reg_index = reg_idx,
        .reserved = 0U,
        .target = target,
    });
    const std::uint32_t rd = static_cast<std::uint32_t>(reg_idx) & 0x1FU;
    cg.dd(0xD2800000U | rd);  // MOVZ Xd, #0, LSL #0
    cg.dd(0xF2A00000U | rd);  // MOVK Xd, #0, LSL #16
    cg.dd(0xF2C00000U | rd);  // MOVK Xd, #0, LSL #32
    cg.dd(0xF2E00000U | rd);  // MOVK Xd, #0, LSL #48
  }

  void EmitRelocDirectCall(a64::A64LowererBase& base, std::uint32_t target_guest_addr) {
    CodeGenerator& cg = base.Asm();
    const auto word_offset = static_cast<std::uint32_t>(cg.getSize() / sizeof(std::uint32_t));
    relocations_.push_back(AotRelocation{
        .code_word_offset = word_offset,
        .kind = AotRelocKind::kRelocDirectAotTarget,
        .reg_index = 0U,  // BL
        .reserved = 0U,
        .target = target_guest_addr,
    });
    cg.dd(0x94000000U);  // Placeholder BL #0
  }

  void EmitRelocDirectTailJump(a64::A64LowererBase& base, std::uint32_t target_guest_addr) {
    CodeGenerator& cg = base.Asm();
    const auto word_offset = static_cast<std::uint32_t>(cg.getSize() / sizeof(std::uint32_t));
    relocations_.push_back(AotRelocation{
        .code_word_offset = word_offset,
        .kind = AotRelocKind::kRelocDirectAotTarget,
        .reg_index = 1U,  // B (tail branch)
        .reserved = 0U,
        .target = target_guest_addr,
    });
    cg.dd(0x14000000U);  // Placeholder B #0
  }

  void EmitLoadHelperAddr(a64::A64LowererBase& base, std::uint8_t reg_idx,
                          a64::LowererHelperId id) {
    switch (id) {
      case a64::LowererHelperId::kBackendPtr:
        EmitRelocMov64(base, reg_idx, AotRelocKind::kRelocHelperAddr,
                       static_cast<std::uint64_t>(AotHelperId::kBackendPtr));
        break;
      case a64::LowererHelperId::kReservationTable:
      case a64::LowererHelperId::kReservationLseBase:
        EmitRelocMov64(base, reg_idx, AotRelocKind::kRelocHelperAddr,
                       static_cast<std::uint64_t>(AotHelperId::kReservationTable));
        break;
      case a64::LowererHelperId::kMmioRead32Fn:
        EmitRelocMov64(base, reg_idx, AotRelocKind::kRelocHelperAddr,
                       static_cast<std::uint64_t>(AotHelperId::kMmioRead32Fn));
        break;
      case a64::LowererHelperId::kMmioWrite32Fn:
        EmitRelocMov64(base, reg_idx, AotRelocKind::kRelocHelperAddr,
                       static_cast<std::uint64_t>(AotHelperId::kMmioWrite32Fn));
        break;
      case a64::LowererHelperId::kTrapDispatchFn:
        EmitRelocMov64(base, reg_idx, AotRelocKind::kRelocHelperAddr,
                       static_cast<std::uint64_t>(AotHelperId::kTrapDispatchFn));
        break;
      case a64::LowererHelperId::kReserveLoad32Fn:
        EmitRelocMov64(base, reg_idx, AotRelocKind::kRelocHelperAddr,
                       static_cast<std::uint64_t>(AotHelperId::kReserveLoad32Fn));
        break;
      case a64::LowererHelperId::kReserveLoad64Fn:
        EmitRelocMov64(base, reg_idx, AotRelocKind::kRelocHelperAddr,
                       static_cast<std::uint64_t>(AotHelperId::kReserveLoad64Fn));
        break;
      case a64::LowererHelperId::kReserveStore32Fn:
        EmitRelocMov64(base, reg_idx, AotRelocKind::kRelocHelperAddr,
                       static_cast<std::uint64_t>(AotHelperId::kReserveStore32Fn));
        break;
      case a64::LowererHelperId::kReserveStore64Fn:
        EmitRelocMov64(base, reg_idx, AotRelocKind::kRelocHelperAddr,
                       static_cast<std::uint64_t>(AotHelperId::kReserveStore64Fn));
        break;
      case a64::LowererHelperId::kLoadClockFn:
        EmitRelocMov64(base, reg_idx, AotRelocKind::kRelocHelperAddr,
                       static_cast<std::uint64_t>(AotHelperId::kLoadClockFn));
        break;
      case a64::LowererHelperId::kVecLog2Fn:
        EmitRelocMov64(base, reg_idx, AotRelocKind::kRelocHelperAddr,
                       static_cast<std::uint64_t>(AotHelperId::kVecLog2Fn));
        break;
      case a64::LowererHelperId::kVecExp2Fn:
        EmitRelocMov64(base, reg_idx, AotRelocKind::kRelocHelperAddr,
                       static_cast<std::uint64_t>(AotHelperId::kVecExp2Fn));
        break;
      case a64::LowererHelperId::kClockFastStatePtr:
        EmitRelocMov64(base, reg_idx, AotRelocKind::kRelocHelperAddr,
                       static_cast<std::uint64_t>(AotHelperId::kClockFastStatePtr));
        break;
      case a64::LowererHelperId::kClockLastTicksPtr:
        EmitRelocMov64(base, reg_idx, AotRelocKind::kRelocHelperAddr,
                       static_cast<std::uint64_t>(AotHelperId::kClockLastTicksPtr));
        break;
      case a64::LowererHelperId::kGuestToHostThunk:
        EmitRelocMov64(base, reg_idx, AotRelocKind::kRelocCallExtern, 0ULL);
        break;
      case a64::LowererHelperId::kResolveFunctionThunk:
        EmitRelocMov64(base, reg_idx, AotRelocKind::kRelocResolveThunk, 0ULL);
        break;
    }
  }

  void AddPromotedLiveAcross(a64::A64LowererBase::LiveSaveState& state) noexcept {
    state.gpr_mask |= (promotion_.promoted_gpr_mask & 0x0000FFFFU);
    for (const auto& slot : promotion_.slots) {
      if (slot.reg_class == hir::RegClass::kVec) {
        if (slot.host_reg >= 8U && slot.host_reg <= 15U && hir::IsFloatType(slot.type)) {
          ++stat_d8_d15_saves_elided_;
          continue;
        }
        if (hir::IsFloatType(slot.type)) {
          state.vec64_mask |= (1U << slot.host_reg);
        } else {
          state.vec128_mask |= (1U << slot.host_reg);
        }
      }
    }
  }

  [[nodiscard]] std::optional<std::uint8_t> LookupDirectPromotedSrc(
      const hir::HIRValue* val) const noexcept {
    if (const auto it = direct_promoted_src_.find(val); it != direct_promoted_src_.end()) {
      return it->second;
    }
    return std::nullopt;
  }

  [[nodiscard]] std::optional<std::uint8_t> LookupDirectPromotedDst(
      const hir::HIRValue* dest) const noexcept {
    if (const auto it = direct_promoted_dst_.find(dest); it != direct_promoted_dst_.end()) {
      return it->second;
    }
    return std::nullopt;
  }

  [[nodiscard]] StubState CaptureStubState() const {
    return StubState{
        .direct_promoted_src = direct_promoted_src_,
        .direct_promoted_dst = direct_promoted_dst_,
    };
  }

  void RestoreStubState(const StubState& st) {
    direct_promoted_src_ = st.direct_promoted_src;
    direct_promoted_dst_ = st.direct_promoted_dst;
  }

  void ClearBlockAliases() noexcept {
    direct_promoted_src_.clear();
    direct_promoted_dst_.clear();
  }

  void PrepareBlock(a64::A64LowererBase& base, const hir::HIRBlock* block,
                    const a64::LowererFusedState& fused) {
    direct_promoted_src_.clear();
    direct_promoted_dst_.clear();
    block_byte_offsets_[block] = base.Asm().getSize();
    if (promotion_.slots.empty() || block == nullptr) {
      return;
    }

    // 1. Direct promoted-source forwarding: zero-mov reads of promoted PPCContext slots.
    for (const hir::HIRInstr* instr = block->instr_head; instr != nullptr; instr = instr->next) {
      if (instr->opcode != hir::Opcode::kLoadContext || instr->dest == nullptr) {
        continue;
      }
      const auto off = static_cast<std::uint32_t>(instr->src1.offset);
      const PromotedSlot* slot = promotion_.Find(off, instr->dest->type);
      if (slot == nullptr) {
        continue;
      }
      bool all_in_block = true;
      for (const hir::Use* u = instr->dest->use_head; u != nullptr; u = u->next) {
        if (u->instr == nullptr || u->instr->block != block) {
          all_in_block = false;
          break;
        }
      }
      if (!all_in_block) {
        continue;
      }

      bool safe = true;
      bool clobbered = false;
      for (const hir::HIRInstr* cur = instr->next; cur != nullptr; cur = cur->next) {
        auto uses_dst = [&](const hir::HIRInstr* check) noexcept -> bool {
          return check->GetSrcValue(1U) == instr->dest || check->GetSrcValue(2U) == instr->dest ||
                 check->GetSrcValue(3U) == instr->dest;
        };
        const bool cur_reads = uses_dst(cur);
        bool fused_reads = false;
        if (const auto fit = fused.branch_to_compare.find(cur);
            fit != fused.branch_to_compare.end()) {
          fused_reads = uses_dst(fit->second);
        }
        if (const auto fit = fused.branch_to_extract_bit.find(cur);
            fit != fused.branch_to_extract_bit.end()) {
          fused_reads = fused_reads || uses_dst(fit->second);
        }
        if ((cur_reads || fused_reads) && clobbered) {
          safe = false;
          break;
        }
        if (ClobbersContext(cur->opcode) || (cur->opcode == hir::Opcode::kStoreContext &&
                                             static_cast<std::uint32_t>(cur->src1.offset) == off)) {
          clobbered = true;
        }
      }
      if (safe) {
        direct_promoted_src_.emplace(instr->dest, slot->host_reg);
      }
    }

    // 2. Direct promoted-destination coalescing: write arithmetic results directly to promoted reg.
    for (const hir::HIRInstr* instr = block->instr_head; instr != nullptr; instr = instr->next) {
      if (instr->opcode != hir::Opcode::kStoreContext || instr->src2.value == nullptr) {
        continue;
      }
      const hir::HIRValue* val = instr->src2.value;
      if (val->IsConstant() || val->def == nullptr || val->def->block != block ||
          val->def->next != instr || !val->HasSingleUse()) {
        continue;
      }
      if (!IsCoalescableDestOpcode(val->def->opcode)) {
        continue;
      }
      const auto off = static_cast<std::uint32_t>(instr->src1.offset);
      const PromotedSlot* slot = promotion_.Find(off, val->type);
      if (slot == nullptr) {
        continue;
      }
      direct_promoted_dst_.emplace(val, slot->host_reg);
    }
  }

  template <typename Lowerer>
  bool TryEmitPromotedLoadContext(Lowerer& lowerer, const hir::HIRInstr* instr) const {
    const auto offset = static_cast<std::uint32_t>(instr->src1.offset);
    const hir::HIRValue* dst = instr->dest;
    if (direct_promoted_src_.contains(dst)) {
      return true;
    }
    if (const PromotedSlot* slot = promotion_.Find(offset, dst->type); slot != nullptr) {
      if (slot->reg_class == hir::RegClass::kGpr) {
        if (dst->type == hir::TypeName::kInt64) {
          lowerer.CommitGpr(dst, a64::A64LowererBase::XRegFor(slot->host_reg));
        } else {
          lowerer.CommitGpr32(dst, a64::A64LowererBase::WRegFor(slot->host_reg));
        }
      } else {
        lowerer.CommitVec(dst, a64::A64LowererBase::VRegFor(slot->host_reg));
      }
      return true;
    }
    return false;
  }

  template <typename Lowerer>
  bool TryEmitPromotedStoreContext(Lowerer& lowerer, const hir::HIRInstr* instr) const {
    const auto offset = static_cast<std::uint32_t>(instr->src1.offset);
    const hir::HIRValue* val = instr->src2.value;
    if (direct_promoted_dst_.contains(val)) {
      return true;
    }
    if (const PromotedSlot* slot = promotion_.Find(offset, val->type); slot != nullptr) {
      CodeGenerator& cg = lowerer.Asm();
      if (slot->reg_class == hir::RegClass::kGpr) {
        if (val->type == hir::TypeName::kInt64) {
          const XReg s = lowerer.LoadGpr64(val, a64::A64LowererBase::XRegFor(slot->host_reg));
          if (s.getIdx() != slot->host_reg) {
            cg.mov(a64::A64LowererBase::XRegFor(slot->host_reg), s);
          }
        } else {
          const WReg s = lowerer.LoadGpr32(val, a64::A64LowererBase::WRegFor(slot->host_reg));
          if (s.getIdx() != slot->host_reg) {
            cg.mov(a64::A64LowererBase::WRegFor(slot->host_reg), s);
          }
        }
      } else {
        const VReg target = a64::A64LowererBase::VRegFor(slot->host_reg);
        const VReg s = lowerer.LoadVec(val, target);
        if (s.getIdx() != slot->host_reg) {
          if (val->type == hir::TypeName::kFloat32) {
            cg.fmov(a64::A64LowererBase::SRegFor(slot->host_reg),
                    a64::A64LowererBase::SRegFor(s.getIdx()));
          } else if (val->type == hir::TypeName::kFloat64) {
            cg.fmov(a64::A64LowererBase::DRegFor(slot->host_reg),
                    a64::A64LowererBase::DRegFor(s.getIdx()));
          } else {
            cg.mov(target.b16, s.b16);
          }
        }
      }
      return true;
    }
    return false;
  }

  void EmitLoadAllPromoted(a64::A64LowererBase& base) {
    for (const auto& slot : promotion_.slots) {
      base.EmitLoadContextRaw(static_cast<std::int64_t>(slot.offset), slot.type, slot.host_reg);
    }
  }

  void EmitFlushModifiedPromoted(a64::A64LowererBase& base) {
    for (const auto& slot : promotion_.slots) {
      if (slot.ever_written) {
        base.EmitStoreContextRaw(static_cast<std::int64_t>(slot.offset), slot.type, slot.host_reg);
      }
    }
  }

  void OnDirectCallSite(a64::A64LowererBase& base, std::uint32_t target_addr) {
    const AotContextSummary* callee_sum = LookupCalleeSummary(target_addr);
    if (callee_sum == nullptr) {
      has_guest_call_ = true;
      return;
    }
    summary_callees_used_.push_back(target_addr);
    base.MarkTouchedVecMask(callee_sum->host_q_clobber_mask | callee_sum->host_d_clobber_mask);
    if (callee_sum->host_q_clobber_mask == 0xFFFFFFFFU &&
        callee_sum->host_d_clobber_mask == 0xFFFFFFFFU) {
      has_guest_call_ = true;
    } else if (callee_sum->host_q_clobber_mask == 0xFFFFFFFFU) {
      has_runtime_cpp_helper_ = true;
    }
  }

  bool TryEmitDirectCall(a64::A64LowererBase& base, std::uint32_t target_addr, bool is_tail) {
    if (!options_.devirtualize_direct_calls || target_addr == 0U) {
      return false;
    }
    if (is_tail) {
      EmitRelocDirectTailJump(base, target_addr);
    } else {
      EmitRelocDirectCall(base, target_addr);
    }
    return true;
  }

  void EmitFlushPromotedForDirectCall(a64::A64LowererBase& base, std::uint32_t target_addr) {
    const AotContextSummary* callee_sum = LookupCalleeSummary(target_addr);
    // [S7-CPU-01]: If this caller contains kLocalUnwindTarget blocks and the callee may unwind or
    // clobber context, flush ALL dirty promoted slots to PPCContext before the call so
    // kLocalUnwindDispatch's full EmitLoadAllPromoted reload never loads stale context slots!
    const bool has_local_unwind = !base.LocalUnwindPcs().empty();
    if (callee_sum == nullptr || callee_sum->may_dynamic_blr ||
        (callee_sum->reads_all && callee_sum->clobbers_all) ||
        (has_local_unwind && callee_sum->clobbers_all)) {
      EmitFlushModifiedPromoted(base);
      return;
    }
    for (const auto& slot : promotion_.slots) {
      if (!slot.ever_written) {
        continue;
      }
      const bool needed = callee_sum->ReadsOffset(slot.offset, slot.type) ||
                          callee_sum->WritesOffset(slot.offset, slot.type) ||
                          IsSlotHostRegClobberedByCallee(slot, *callee_sum);
      if (needed) {
        base.EmitStoreContextRaw(static_cast<std::int64_t>(slot.offset), slot.type, slot.host_reg);
      } else {
        ++stat_flushes_elided_;
      }
    }
  }

  void EmitReloadPromotedAfterDirectCall(a64::A64LowererBase& base, std::uint32_t target_addr) {
    const AotContextSummary* callee_sum = LookupCalleeSummary(target_addr);
    if (callee_sum == nullptr || callee_sum->may_dynamic_blr || callee_sum->clobbers_all) {
      EmitLoadAllPromoted(base);
      return;
    }
    for (const auto& slot : promotion_.slots) {
      const bool needed = callee_sum->WritesOffset(slot.offset, slot.type) ||
                          IsSlotHostRegClobberedByCallee(slot, *callee_sum);
      if (needed) {
        base.EmitLoadContextRaw(static_cast<std::int64_t>(slot.offset), slot.type, slot.host_reg);
      } else {
        ++stat_reloads_elided_;
      }
    }
  }

  bool EmitPolymorphicIndirectGuards(a64::A64LowererBase& base, std::uint32_t guest_pc,
                                     bool is_tail, Label& after_call) {
    const auto obs_it = indirect_targets_by_pc_.find(guest_pc);
    if (!options_.devirtualize_direct_calls || obs_it == indirect_targets_by_pc_.end() ||
        obs_it->second.empty()) {
      return false;
    }
    CodeGenerator& cg = base.Asm();
    const std::size_t max_guards = std::min<std::size_t>(obs_it->second.size(), 4U);
    for (std::size_t i = 0U; i < max_guards; ++i) {
      Label next_guard;
      base.EmitLoadImm32(cg.w17, obs_it->second[i]);
      cg.cmp(cg.w16, cg.w17);
      cg.b(NE, next_guard);
      if (is_tail) {
        EmitRelocDirectTailJump(base, obs_it->second[i]);
      } else {
        EmitRelocDirectCall(base, obs_it->second[i]);
        cg.b(after_call);
      }
      cg.L(next_guard);
    }
    return !is_tail;
  }

  // ---- CPU-OPT-13: O(1) PC-Relative Dense Switch Jump Tables ----
  void PlanJumpTables(const hir::HIRModule& module, bool use_long_branches, bool module_has_vmx_fp,
                      a64::LowererFusedState& fused) {
    active_jump_tables_.clear();
    elided_switch_blocks_.clear();
    jump_table_root_instrs_.clear();
    jump_table_target_blocks_.clear();

    if (use_long_branches || module_has_vmx_fp) {
      return;
    }

    std::unordered_set<const hir::HIRBlock*> live_blocks;
    for (const hir::HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
      if (b->reachable) {
        live_blocks.insert(b);
      }
    }

    auto try_register_table =
        [&](const hir::HIRInstr* root_cmp, const hir::HIRValue* sel,
            const hir::HIRBlock* default_blk,
            const std::vector<std::pair<std::uint32_t, const hir::HIRBlock*>>& raw_cases,
            const std::vector<const hir::HIRBlock*>& interior_blks) {
          if (root_cmp == nullptr || root_cmp->block == nullptr ||
              !live_blocks.contains(root_cmp->block) ||
              elided_switch_blocks_.contains(root_cmp->block) ||
              jump_table_root_instrs_.contains(root_cmp) || sel == nullptr || sel->IsConstant() ||
              sel->type != hir::TypeName::kInt32 || default_blk == nullptr ||
              !live_blocks.contains(default_blk) || raw_cases.size() < 6U) {
            return;
          }

          for (const hir::HIRInstr* cur = root_cmp->next; cur != nullptr; cur = cur->next) {
            if (cur->opcode != hir::Opcode::kBranchTrue &&
                cur->opcode != hir::Opcode::kBranchFalse && cur->opcode != hir::Opcode::kBranch &&
                cur->opcode != hir::Opcode::kComment && cur->opcode != hir::Opcode::kNop) {
              return;
            }
          }

          std::unordered_set<const hir::HIRBlock*> allowed_preds = {root_cmp->block};
          for (const hir::HIRBlock* ib : interior_blks) {
            if (ib != nullptr && live_blocks.contains(ib)) {
              allowed_preds.insert(ib);
            }
          }
          for (const hir::HIRBlock* ib : interior_blks) {
            if (ib == nullptr || !live_blocks.contains(ib)) {
              continue;
            }
            if (ib == module.EntryBlock() || ib == default_blk) {
              return;
            }
            for (const hir::HIRInstr* ins = ib->instr_head; ins != nullptr; ins = ins->next) {
              if (ins->opcode == hir::Opcode::kLocalUnwindTarget) {
                return;
              }
            }
            for (const hir::HIREdge* e = ib->incoming_edge_head; e != nullptr; e = e->dst_next) {
              if (e->src != nullptr && live_blocks.contains(e->src) &&
                  !allowed_preds.contains(e->src)) {
                return;
              }
            }
          }

          std::vector<std::pair<std::uint32_t, const hir::HIRBlock*>> sorted = raw_cases;
          std::ranges::sort(sorted, [](const auto& a, const auto& b) { return a.first < b.first; });
          std::vector<std::pair<std::uint32_t, const hir::HIRBlock*>> cases;
          cases.reserve(sorted.size());
          for (const auto& [val, blk] : sorted) {
            if ((val & 3U) != 0U || blk == nullptr || !live_blocks.contains(blk) ||
                (allowed_preds.contains(blk) && blk != root_cmp->block)) {
              return;
            }
            if (cases.empty() || cases.back().first != val) {
              cases.emplace_back(val, blk);
            }
          }
          if (cases.size() < 6U) {
            return;
          }

          const std::uint32_t min_pc = cases.front().first;
          const std::uint32_t max_pc = cases.back().first;
          const std::uint64_t byte_span =
              static_cast<std::uint64_t>(max_pc) - static_cast<std::uint64_t>(min_pc);
          const std::uint64_t span_words64 = byte_span >> 2U;
          if (span_words64 > 4ULL * cases.size() || span_words64 > 8192ULL) {
            return;
          }

          const auto span_words = static_cast<std::uint32_t>(span_words64);
          PreparedJumpTable jt{};
          jt.root_cmp = root_cmp;
          jt.selector = sel;
          jt.default_block = default_blk;
          jt.min_pc = min_pc;
          jt.span_words = span_words;
          jt.dense_targets.assign(static_cast<std::size_t>(span_words) + 1U, default_blk);
          for (const auto& [val, blk] : cases) {
            const auto idx = static_cast<std::size_t>((val - min_pc) >> 2U);
            jt.dense_targets[idx] = blk;
            jump_table_target_blocks_.insert(blk);
          }
          jump_table_target_blocks_.insert(default_blk);

          fused.fused_compare_instrs.erase(root_cmp);
          for (const hir::HIRInstr* cur = root_cmp->next; cur != nullptr; cur = cur->next) {
            fused.branch_to_compare.erase(cur);
            fused.elided_instrs.insert(cur);
          }
          for (const hir::HIRBlock* ib : interior_blks) {
            if (ib != nullptr && live_blocks.contains(ib)) {
              elided_switch_blocks_.insert(ib);
            }
          }

          const std::size_t jt_idx = active_jump_tables_.size();
          jt.table_index = jt_idx;
          active_jump_tables_.push_back(std::move(jt));
          jump_table_root_instrs_.emplace(root_cmp, jt_idx);
        };

    for (const hir::HIRSwitchTable& sw : module.SwitchTables()) {
      if (sw.root_cmp == nullptr || sw.default_label == nullptr ||
          sw.default_label->block == nullptr) {
        continue;
      }
      std::vector<std::pair<std::uint32_t, const hir::HIRBlock*>> raw_cases;
      raw_cases.reserve(sw.cases.size());
      bool labels_ok = true;
      for (const auto& c : sw.cases) {
        if (c.target_label == nullptr || c.target_label->block == nullptr) {
          labels_ok = false;
          break;
        }
        raw_cases.emplace_back(c.case_value, c.target_label->block);
      }
      if (!labels_ok) {
        continue;
      }
      std::vector<const hir::HIRBlock*> interiors(sw.interior_blocks.begin(),
                                                  sw.interior_blocks.end());
      try_register_table(sw.root_cmp, sw.root_cmp->src1.value, sw.default_label->block, raw_cases,
                         interiors);
    }

    for (const hir::HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
      if (!b->reachable || elided_switch_blocks_.contains(b)) {
        continue;
      }
      const hir::HIRInstr* term = b->instr_tail;
      if (term == nullptr || term->opcode != hir::Opcode::kBranchTrue ||
          term->src1.value == nullptr || term->src1.value->def == nullptr ||
          term->src2.label == nullptr || term->src2.label->block == nullptr) {
        continue;
      }
      const hir::HIRInstr* cmp0 = term->src1.value->def;
      if (cmp0->block != b || cmp0->next != term || cmp0->opcode != hir::Opcode::kCompareEq ||
          cmp0->src1.value == nullptr || cmp0->src2.value == nullptr ||
          !cmp0->src2.value->IsConstant() || cmp0->src1.value->IsConstant() ||
          cmp0->src1.value->type != hir::TypeName::kInt32 ||
          jump_table_root_instrs_.contains(cmp0)) {
        continue;
      }

      const hir::HIRValue* sel = cmp0->src1.value;
      std::vector<std::pair<std::uint32_t, const hir::HIRBlock*>> chain_cases;
      std::vector<const hir::HIRBlock*> chain_interiors;
      chain_cases.emplace_back(static_cast<std::uint32_t>(cmp0->src2.value->ConstantMaskedUint64()),
                               term->src2.label->block);

      const hir::HIRBlock* default_blk = nullptr;
      const hir::HIRBlock* cur_blk = b->next;
      while (cur_blk != nullptr && cur_blk->reachable && cur_blk->incoming_edge_count == 1U) {
        const hir::HIRInstr* first_real = nullptr;
        for (const hir::HIRInstr* ins = cur_blk->instr_head; ins != nullptr; ins = ins->next) {
          if (ins->opcode != hir::Opcode::kComment && ins->opcode != hir::Opcode::kNop) {
            first_real = ins;
            break;
          }
        }
        if (first_real == nullptr || first_real->opcode != hir::Opcode::kCompareEq ||
            first_real->src1.value != sel || first_real->src2.value == nullptr ||
            !first_real->src2.value->IsConstant() || first_real->next == nullptr ||
            first_real->next->opcode != hir::Opcode::kBranchTrue ||
            first_real->next->src1.value != first_real->dest ||
            first_real->next->src2.label == nullptr ||
            first_real->next->src2.label->block == nullptr) {
          default_blk = cur_blk;
          break;
        }
        const hir::HIRInstr* bt = first_real->next;
        chain_interiors.push_back(cur_blk);
        chain_cases.emplace_back(
            static_cast<std::uint32_t>(first_real->src2.value->ConstantMaskedUint64()),
            bt->src2.label->block);
        if (bt->next != nullptr) {
          if (bt->next->opcode == hir::Opcode::kBranch && bt->next->next == nullptr &&
              bt->next->src1.label != nullptr && bt->next->src1.label->block != nullptr) {
            default_blk = bt->next->src1.label->block;
          }
          break;
        }
        cur_blk = cur_blk->next;
        default_blk = cur_blk;
      }

      if (chain_cases.size() >= 6U && default_blk != nullptr) {
        try_register_table(cmp0, sel, default_blk, chain_cases, chain_interiors);
      }
    }
  }

  [[nodiscard]] bool IsElidedBlock(const hir::HIRBlock* block) const noexcept {
    return elided_switch_blocks_.contains(block);
  }

  [[nodiscard]] bool BlockNeedsBtiJc(const hir::HIRBlock* block,
                                     const hir::HIRModule& /*module*/) const noexcept {
    return jump_table_target_blocks_.contains(block);
  }

  template <typename Lowerer>
  bool TryEmitJumpTable(Lowerer& lowerer, const hir::HIRInstr* instr) {
    const auto jt_it = jump_table_root_instrs_.find(instr);
    if (jt_it == jump_table_root_instrs_.end()) {
      return false;
    }
    const auto& jt = active_jump_tables_[jt_it->second];
    CodeGenerator& cg = lowerer.Asm();
    const WReg sel_w = lowerer.LoadGpr32(jt.selector, cg.w16);
    if (jt.min_pc == 0U) {
      if (sel_w.getIdx() != a64::reg_idx_scratch0) {
        cg.mov(cg.w16, sel_w);
      }
    } else if (jt.min_pc <= 4095U) {
      cg.sub(cg.w16, sel_w, jt.min_pc);
    } else if ((jt.min_pc & 0xFFFU) == 0U && (jt.min_pc >> 12U) <= 4095U) {
      cg.sub(cg.w16, sel_w, jt.min_pc >> 12U, 12U);
    } else {
      lowerer.EmitLoadImm32(cg.w17, jt.min_pc);
      cg.sub(cg.w16, sel_w, cg.w17);
    }

    cg.ror(cg.w16, cg.w16, 2U);
    if (jt.span_words <= 4095U) {
      cg.cmp(cg.w16, jt.span_words);
    } else {
      lowerer.EmitLoadImm32(cg.w17, jt.span_words);
      cg.cmp(cg.w16, cg.w17);
    }
    cg.b(HI, lowerer.LabelForBlock(jt.default_block));
    cg.adr(cg.x17, jump_table_labels_[jt.table_index]);
    cg.ldrsw(cg.x16, ptr(cg.x17, cg.x16, LSL, 2U));
    cg.add(cg.x17, cg.x17, cg.x16);
    cg.br(cg.x17);
    return true;
  }

  void EmitPostStubPools(a64::A64LowererBase& base,
                         const std::unordered_map<const hir::HIRBlock*, Label>& /*block_labels*/) {
    CodeGenerator& cg = base.Asm();
    for (const auto& jt : active_jump_tables_) {
      const std::size_t tbl_byte_off = cg.getSize();
      cg.L(jump_table_labels_[jt.table_index]);
      for (const hir::HIRBlock* dst_blk : jt.dense_targets) {
        const std::size_t dst_byte_off = block_byte_offsets_.at(dst_blk);
        const std::int64_t diff =
            static_cast<std::int64_t>(dst_byte_off) - static_cast<std::int64_t>(tbl_byte_off);
        const auto rel32 = static_cast<std::int32_t>(diff);
        cg.dd(static_cast<std::uint32_t>(rel32));
      }
    }
  }

  // ---- Output / telemetry accessors ----
  [[nodiscard]] const std::vector<AotRelocation>& Relocations() const noexcept {
    return relocations_;
  }
  [[nodiscard]] std::vector<std::uint32_t> TakeSortedUniqueSummaryCallees() {
    std::ranges::sort(summary_callees_used_);
    const auto [first, last] = std::ranges::unique(summary_callees_used_);
    summary_callees_used_.erase(first, last);
    return std::move(summary_callees_used_);
  }
  [[nodiscard]] std::size_t FlushesElided() const noexcept { return stat_flushes_elided_; }
  [[nodiscard]] std::size_t ReloadsElided() const noexcept { return stat_reloads_elided_; }
  [[nodiscard]] std::size_t D8D15SavesElided() const noexcept { return stat_d8_d15_saves_elided_; }
  [[nodiscard]] std::size_t JumpTablesEmitted() const noexcept {
    return active_jump_tables_.size();
  }
  [[nodiscard]] bool HasGuestCall() const noexcept { return has_guest_call_; }
  [[nodiscard]] bool HasRuntimeCppHelper() const noexcept { return has_runtime_cpp_helper_; }

 private:
  struct PreparedJumpTable {
    const hir::HIRInstr* root_cmp = nullptr;
    const hir::HIRValue* selector = nullptr;
    const hir::HIRBlock* default_block = nullptr;
    std::uint32_t min_pc = 0U;
    std::uint32_t span_words = 0U;
    std::size_t table_index = 0U;
    std::vector<const hir::HIRBlock*> dense_targets;
  };

  [[nodiscard]] static bool IsCoalescableDestOpcode(hir::Opcode op) noexcept {
    switch (op) {
      case hir::Opcode::kAdd:
      case hir::Opcode::kSub:
      case hir::Opcode::kMul:
      case hir::Opcode::kAnd:
      case hir::Opcode::kOr:
      case hir::Opcode::kXor:
      case hir::Opcode::kNeg:
      case hir::Opcode::kAbs:
      case hir::Opcode::kShl:
      case hir::Opcode::kShr:
      case hir::Opcode::kSha:
      case hir::Opcode::kRotateLeft:
      case hir::Opcode::kBitfieldExtract:
      case hir::Opcode::kBitfieldInsert:
      case hir::Opcode::kSelect:
      case hir::Opcode::kFpAdd:
      case hir::Opcode::kFpSub:
      case hir::Opcode::kFpMul:
      case hir::Opcode::kFpDiv:
      case hir::Opcode::kFpNeg:
      case hir::Opcode::kFpAbs:
      case hir::Opcode::kVecAdd:
      case hir::Opcode::kVecSub:
      case hir::Opcode::kVecMul:
      case hir::Opcode::kVecMulAdd:
      case hir::Opcode::kVecDotProduct3:
      case hir::Opcode::kVecDotProduct4:
      case hir::Opcode::kVecSwizzle:
      case hir::Opcode::kVecNeg:
      case hir::Opcode::kVecAbs:
      case hir::Opcode::kVecAnd:
      case hir::Opcode::kVecOr:
      case hir::Opcode::kVecXor:
      case hir::Opcode::kVecNot:
      case hir::Opcode::kVecRecip:
      case hir::Opcode::kVecRsqrt:
        return true;
      default:
        return false;
    }
  }

  [[nodiscard]] const AotContextSummary* LookupCalleeSummary(
      std::uint32_t target_addr) const noexcept {
    if (callee_summaries_ == nullptr || !options_.devirtualize_direct_calls || target_addr == 0U) {
      return nullptr;
    }
    const auto it = callee_summaries_->find(target_addr);
    return (it != callee_summaries_->end()) ? &it->second : nullptr;
  }

  [[nodiscard]] static bool IsSlotHostRegClobberedByCallee(const PromotedSlot& slot,
                                                           const AotContextSummary& sum) noexcept {
    if (slot.reg_class == hir::RegClass::kGpr) {
      return slot.host_reg < 24U;
    }
    const std::uint32_t bit = (1U << slot.host_reg);
    return hir::IsFloatType(slot.type) ? ((sum.host_d_clobber_mask & bit) != 0U)
                                       : ((sum.host_q_clobber_mask & bit) != 0U);
  }

  AotCompileOptions options_{};
  const PromotionPlan& promotion_;
  const std::unordered_map<std::uint32_t, AotContextSummary>* callee_summaries_ = nullptr;
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> indirect_targets_by_pc_;

  std::vector<AotRelocation> relocations_;
  std::vector<std::uint32_t> summary_callees_used_;
  bool has_runtime_cpp_helper_ = false;
  bool has_guest_call_ = false;
  std::size_t stat_flushes_elided_ = 0U;
  std::size_t stat_reloads_elided_ = 0U;
  std::size_t stat_d8_d15_saves_elided_ = 0U;

  std::unordered_map<const hir::HIRValue*, std::uint8_t> direct_promoted_src_;
  std::unordered_map<const hir::HIRValue*, std::uint8_t> direct_promoted_dst_;
  std::unordered_map<const hir::HIRBlock*, std::size_t> block_byte_offsets_;
  std::unordered_map<std::size_t, Label> jump_table_labels_;
  std::vector<PreparedJumpTable> active_jump_tables_;
  std::unordered_set<const hir::HIRBlock*> elided_switch_blocks_;
  std::unordered_map<const hir::HIRInstr*, std::size_t> jump_table_root_instrs_;
  std::unordered_set<const hir::HIRBlock*> jump_table_target_blocks_;
};

class AotRelocatableEmitter {
 public:
  AotRelocatableEmitter(
      const a64::A64CpuFeatures& features, const AotCompileOptions& options,
      const PromotionPlan& promotion, std::span<const ObservedIndirectSite> indirect_sites,
      const std::unordered_map<std::uint32_t, AotContextSummary>* callee_summaries = nullptr)
      : lowerer_(features, 256U * 1024U, options, promotion, indirect_sites, callee_summaries) {}

  struct Output {
    bool ok = false;
    std::vector<std::uint32_t> words;
    std::vector<AotRelocation> relocations;
    std::vector<std::uint32_t> summary_callees;
    std::size_t cross_call_flushes_elided = 0U;
    std::size_t cross_call_reloads_elided = 0U;
    std::size_t helper_d8_d15_saves_elided = 0U;
    std::size_t jump_tables_emitted = 0U;
    std::size_t far_stubs_emitted = 0U;
    std::uint32_t host_q_clobber_mask = 0xFFFFFFFFU;
    std::uint32_t host_d_clobber_mask = 0xFFFFFFFFU;
    std::string error;
  };

  [[nodiscard]] Output EmitModule(const hir::HIRModule& module) {
    Output out{};
    const auto res = lowerer_.EmitModuleCore(module);
    if (!res.ok) {
      out.error = res.error;
      return out;
    }
    AotRelocPolicy& pol = lowerer_.Policy();
    out.words.assign(res.words.begin(), res.words.end());
    out.relocations = pol.Relocations();
    out.summary_callees = pol.TakeSortedUniqueSummaryCallees();
    out.cross_call_flushes_elided = pol.FlushesElided();
    out.cross_call_reloads_elided = pol.ReloadsElided();
    out.helper_d8_d15_saves_elided = pol.D8D15SavesElided();
    out.jump_tables_emitted = pol.JumpTablesEmitted();
    out.far_stubs_emitted = res.cold_stubs_emitted;
    const std::uint32_t touched = lowerer_.EverTouchedVecMask();
    if (pol.HasGuestCall()) {
      out.host_q_clobber_mask = 0xFFFFFFFFU;
      out.host_d_clobber_mask = 0xFFFFFFFFU;
    } else if (pol.HasRuntimeCppHelper()) {
      out.host_q_clobber_mask = 0xFFFFFFFFU;
      out.host_d_clobber_mask = 0xFFFF00FFU | touched;
    } else {
      out.host_q_clobber_mask = touched;
      out.host_d_clobber_mask = touched;
    }
    out.ok = true;
    return out;
  }

 private:
  a64::A64HirInstructionLowerer<AotRelocPolicy> lowerer_;
};

[[nodiscard]] std::vector<std::uint32_t> CollectCoveredGuestPages(const hir::HIRModule& module,
                                                                  std::uint32_t guest_addr,
                                                                  std::uint32_t guest_size) {
  std::vector<std::uint32_t> pages;
  const std::uint32_t eff_size = guest_size > 0U ? guest_size : 4U;
  const std::uint32_t first_p = guest_addr >> memory::guest_page_shift_4k;
  const std::uint64_t end_addr = std::min<std::uint64_t>(
      static_cast<std::uint64_t>(guest_addr) + static_cast<std::uint64_t>(eff_size),
      0x1'0000'0000ULL);
  const auto last_p = static_cast<std::uint32_t>((end_addr - 1ULL) >> memory::guest_page_shift_4k);
  for (std::uint32_t p = first_p; p <= last_p; ++p) {
    pages.push_back(p);
  }
  for (const hir::HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
    for (const hir::HIRInstr* instr = b->instr_head; instr != nullptr; instr = instr->next) {
      if (instr->guest_pc != 0U) {
        pages.push_back(instr->guest_pc >> memory::guest_page_shift_4k);
      }
    }
  }
  std::ranges::sort(pages);
  const auto [first, last] = std::ranges::unique(pages);
  pages.erase(first, last);
  return pages;
}

// ============================================================================
// CPU-OPT-8: Interprocedural Xbox 360 ABI PPCContext Clobber/Read Summaries
// ============================================================================

struct LocalFunctionSummaryInfo {
  AotContextSummary local{};
  std::uint32_t preserved_gpr_nv_mask = 0U;  // Xbox 360 ABI r14..r31 saved & restored on stack
  std::uint32_t preserved_vr_nv_mask = 0U;   // Xbox 360 ABI vr14..vr31 saved & restored on stack
  // [S7-CPU-02]: Subset of preserved_*_nv_mask where EVERY local pre-overwrite read of the
  // register is strictly the prologue stack spill (safe to clear from *_read_mask only if no
  // callee invoked before overwrite reads that register!).
  std::uint32_t spill_only_read_gpr_mask = 0U;
  std::uint32_t spill_only_read_vr_mask = 0U;
  // Bitmask of r14..r31 / vr14..vr31 that may still hold incoming caller values at callsites to
  // each direct callee.
  std::unordered_map<std::uint32_t, std::uint32_t> callee_pre_overwrite_gpr_mask;
  std::unordered_map<std::uint32_t, std::uint32_t> callee_pre_overwrite_vr_mask;
  bool preserves_sp = false;
  bool preserves_lr = false;
  std::vector<std::uint32_t> direct_callees;
};

void MarkContextOffsetInSummary(AotContextSummary& sum, std::uint32_t offset, std::uint32_t sz,
                                bool is_write) noexcept {
  const auto gpr_base = static_cast<std::uint32_t>(ppc::OffsetOfGpr(0U));
  const auto gpr_end = static_cast<std::uint32_t>(ppc::OffsetOfGpr(ppc::num_gprs));
  if (RangesOverlap(offset, sz, gpr_base, gpr_end - gpr_base)) {
    for (std::uint32_t r = 0U; r < ppc::num_gprs; ++r) {
      const auto roff = static_cast<std::uint32_t>(ppc::OffsetOfGpr(r));
      if (RangesOverlap(offset, sz, roff, 8U)) {
        if (is_write) {
          sum.gpr_write_mask |= (1U << r);
        } else {
          sum.gpr_read_mask |= (1U << r);
        }
      }
    }
    return;
  }

  const auto fpr_base = static_cast<std::uint32_t>(ppc::OffsetOfFpr(0U));
  const auto fpr_end = static_cast<std::uint32_t>(ppc::OffsetOfFpr(ppc::num_fprs));
  if (RangesOverlap(offset, sz, fpr_base, fpr_end - fpr_base)) {
    for (std::uint32_t f = 0U; f < ppc::num_fprs; ++f) {
      const auto foff = static_cast<std::uint32_t>(ppc::OffsetOfFpr(f));
      if (RangesOverlap(offset, sz, foff, 8U)) {
        if (is_write) {
          sum.fpr_write_mask |= (1U << f);
        } else {
          sum.fpr_read_mask |= (1U << f);
        }
      }
    }
    return;
  }

  const auto vr_base = static_cast<std::uint32_t>(ppc::OffsetOfVr(0U));
  const auto vr_end = static_cast<std::uint32_t>(ppc::OffsetOfVr(ppc::num_vrs));
  if (RangesOverlap(offset, sz, vr_base, vr_end - vr_base)) {
    for (std::uint32_t v = 0U; v < ppc::num_vrs; ++v) {
      const auto voff = static_cast<std::uint32_t>(ppc::OffsetOfVr(v));
      if (RangesOverlap(offset, sz, voff, 16U)) {
        const std::size_t word = v >> 6U;
        const std::uint64_t bit = 1ULL << (v & 63U);
        if (is_write) {
          sum.vr_write_mask[word] |= bit;
        } else {
          sum.vr_read_mask[word] |= bit;
        }
      }
    }
    return;
  }

  const auto cr_base = static_cast<std::uint32_t>(ppc::OffsetOfCrField(0U));
  const auto cr_end = static_cast<std::uint32_t>(ppc::OffsetOfCrField(ppc::num_cr_fields));
  if (RangesOverlap(offset, sz, cr_base, cr_end - cr_base)) {
    for (std::uint32_t c = 0U; c < ppc::num_cr_fields; ++c) {
      const auto coff = static_cast<std::uint32_t>(ppc::OffsetOfCrField(c));
      if (RangesOverlap(offset, sz, coff, 4U)) {
        const auto bit = static_cast<std::uint8_t>(1U << c);
        if (is_write) {
          sum.cr_write_mask |= bit;
        } else {
          sum.cr_read_mask |= bit;
        }
      }
    }
    return;
  }

  if (RangesOverlap(offset, sz, static_cast<std::uint32_t>(ppc::OffsetOfLr()), 8U)) {
    if (is_write) {
      sum.lr_write = true;
    } else {
      sum.lr_read = true;
    }
    return;
  }

  if (RangesOverlap(offset, sz, static_cast<std::uint32_t>(ppc::OffsetOfCtr()), 8U)) {
    if (is_write) {
      sum.ctr_write = true;
    } else {
      sum.ctr_read = true;
    }
    return;
  }

  if (RangesOverlap(offset, sz, static_cast<std::uint32_t>(ppc::OffsetOfXerSo()), 1U) ||
      RangesOverlap(offset, sz, static_cast<std::uint32_t>(ppc::OffsetOfXerOv()), 1U) ||
      RangesOverlap(offset, sz, static_cast<std::uint32_t>(ppc::OffsetOfXerCa()), 1U) ||
      RangesOverlap(offset, sz, static_cast<std::uint32_t>(ppc::OffsetOfXerByteCount()), 1U)) {
    if (is_write) {
      sum.xer_write = true;
    } else {
      sum.xer_read = true;
    }
  }
}

[[nodiscard]] bool TryMatchSpRelativeOffset(const hir::HIRValue* val, const hir::HIRValue* sp_init,
                                            std::int64_t post_call_sp_delta,
                                            bool allow_post_call_sp_load, std::int64_t& out_disp,
                                            std::uint32_t depth = 0U) noexcept {
  if (val == nullptr || depth > 8U) {
    return false;
  }
  if (val == sp_init) {
    out_disp = 0;
    return true;
  }
  const hir::HIRInstr* def = val->def;
  if (def == nullptr) {
    return false;
  }
  switch (def->opcode) {
    case hir::Opcode::kLoadContext:
      if (allow_post_call_sp_load &&
          static_cast<std::uint32_t>(def->src1.offset) ==
              static_cast<std::uint32_t>(ppc::OffsetOfGpr(1U)) &&
          val->type == hir::TypeName::kInt64) {
        out_disp = post_call_sp_delta;
        return true;
      }
      return false;
    case hir::Opcode::kAssign:
    case hir::Opcode::kTruncate:
    case hir::Opcode::kZeroExtend:
    case hir::Opcode::kSignExtend:
      return TryMatchSpRelativeOffset(def->src1.value, sp_init, post_call_sp_delta,
                                      allow_post_call_sp_load, out_disp, depth + 1U);
    case hir::Opcode::kAdd:
    case hir::Opcode::kSub: {
      const hir::HIRValue* s1 = def->src1.value;
      const hir::HIRValue* s2 = def->src2.value;
      if (s1 != nullptr && s2 != nullptr && s2->IsConstant() && hir::IsIntegerType(s2->type)) {
        std::int64_t base_d = 0;
        if (TryMatchSpRelativeOffset(s1, sp_init, post_call_sp_delta, allow_post_call_sp_load,
                                     base_d, depth + 1U)) {
          const std::int64_t imm =
              (s2->type == hir::TypeName::kInt32)
                  ? static_cast<std::int64_t>(static_cast<std::int32_t>(s2->ConstantUint32()))
                  : s2->ConstantSignedInt64();
          out_disp = (def->opcode == hir::Opcode::kAdd) ? (base_d + imm) : (base_d - imm);
          return true;
        }
      }
      return false;
    }
    case hir::Opcode::kAnd: {
      // VMX128 lvx/stvx aligns 16-byte stack addresses via `And(ea, ~15)`.
      const hir::HIRValue* s1 = def->src1.value;
      const hir::HIRValue* s2 = def->src2.value;
      if (s1 != nullptr && s2 != nullptr && s2->IsConstant() &&
          (s2->ConstantMaskedUint64() & 0xFFFFFFF0ULL) == 0xFFFFFFF0ULL &&
          (s2->ConstantMaskedUint64() & 0xFULL) == 0ULL) {
        std::int64_t base_d = 0;
        if (TryMatchSpRelativeOffset(s1, sp_init, post_call_sp_delta, allow_post_call_sp_load,
                                     base_d, depth + 1U) &&
            (static_cast<std::uint64_t>(base_d) & 15ULL) == 0ULL) {
          out_disp = base_d;
          return true;
        }
      }
      return false;
    }
    default:
      return false;
  }
}

[[nodiscard]] bool IsDynamicBlrTargetPcLoad(const hir::HIRValue* val,
                                            std::uint32_t depth = 0U) noexcept {
  if (val == nullptr || val->def == nullptr || depth > 4U) {
    return false;
  }
  const hir::HIRInstr* def = val->def;
  switch (def->opcode) {
    case hir::Opcode::kLoadContext:
      return static_cast<std::uint32_t>(def->src1.offset) ==
             static_cast<std::uint32_t>(ppc::OffsetOfDynamicBlrTargetPc());
    case hir::Opcode::kAssign:
    case hir::Opcode::kTruncate:
    case hir::Opcode::kZeroExtend:
    case hir::Opcode::kSignExtend:
      return IsDynamicBlrTargetPcLoad(def->src1.value, depth + 1U);
    default:
      return false;
  }
}

// Identifies the outgoing edge taken exclusively when `dynamic_blr_target_pc != 0` in
// `EmitLinkedCall`'s post-call unwind check (`BranchTrue(CompareNe(unwind_pc, 0), handle_dyn)`).
[[nodiscard]] const hir::HIRBlock* FindDynamicBlrUnwindEdgeTarget(
    const hir::HIRBlock* block) noexcept {
  if (block == nullptr) {
    return nullptr;
  }
  const hir::HIRInstr* cond_branch = nullptr;
  for (const hir::HIRInstr* ins = block->instr_head; ins != nullptr; ins = ins->next) {
    if (ins->opcode == hir::Opcode::kBranchTrue || ins->opcode == hir::Opcode::kBranchFalse) {
      if (cond_branch != nullptr) {
        return nullptr;  // Multiple conditional branches in block; stay conservative.
      }
      cond_branch = ins;
    }
  }
  if (cond_branch == nullptr || cond_branch->src1.value == nullptr ||
      cond_branch->src2.label == nullptr || cond_branch->src2.label->block == nullptr) {
    return nullptr;
  }

  const hir::HIRValue* cond = cond_branch->src1.value;
  bool true_means_nonzero = false;
  bool false_means_nonzero = false;
  if (IsDynamicBlrTargetPcLoad(cond)) {
    true_means_nonzero = true;
  } else if (cond->def != nullptr) {
    const hir::HIRInstr* cdef = cond->def;
    if (cdef->opcode == hir::Opcode::kCompareNe && cdef->src1.value != nullptr &&
        cdef->src2.value != nullptr) {
      if ((IsDynamicBlrTargetPcLoad(cdef->src1.value) && cdef->src2.value->IsConstantZero()) ||
          (IsDynamicBlrTargetPcLoad(cdef->src2.value) && cdef->src1.value->IsConstantZero())) {
        true_means_nonzero = true;
      }
    } else if (cdef->opcode == hir::Opcode::kCompareEq && cdef->src1.value != nullptr &&
               cdef->src2.value != nullptr) {
      if ((IsDynamicBlrTargetPcLoad(cdef->src1.value) && cdef->src2.value->IsConstantZero()) ||
          (IsDynamicBlrTargetPcLoad(cdef->src2.value) && cdef->src1.value->IsConstantZero())) {
        false_means_nonzero = true;
      }
    }
  }
  if (!true_means_nonzero && !false_means_nonzero) {
    return nullptr;
  }

  const hir::HIRBlock* taken_target = cond_branch->src2.label->block;
  const bool taken_is_nonzero =
      (cond_branch->opcode == hir::Opcode::kBranchTrue) ? true_means_nonzero : false_means_nonzero;
  if (taken_is_nonzero) {
    return taken_target;
  }

  const hir::HIRBlock* other_target = nullptr;
  for (const hir::HIREdge* e = block->outgoing_edge_head; e != nullptr; e = e->src_next) {
    if (e->dst != nullptr && e->dst != taken_target) {
      if (other_target != nullptr && other_target != e->dst) {
        return nullptr;
      }
      other_target = e->dst;
    }
  }
  return other_target;
}

[[nodiscard]] bool IsStoreAliasingHazardOpcode(hir::Opcode op) noexcept {
  switch (op) {
    case hir::Opcode::kMemsetZero128:
    case hir::Opcode::kStoreReleaseConditional:
    case hir::Opcode::kAtomicExchange:
    case hir::Opcode::kAtomicCompareExchange:
    case hir::Opcode::kAtomicAdd:
    case hir::Opcode::kAtomicAnd:
    case hir::Opcode::kAtomicOr:
    case hir::Opcode::kAtomicXor:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] LocalFunctionSummaryInfo ComputeLocalFunctionSummary(
    const hir::HIRModule& module, const AotCompileOptions& options) {
  LocalFunctionSummaryInfo info{};
  AotContextSummary& sum = info.local;
  sum.reads_all = false;
  sum.clobbers_all = false;
  sum.may_dynamic_blr = true;
  sum.gpr_read_mask = 0U;
  sum.gpr_write_mask = 0U;
  sum.fpr_read_mask = 0U;
  sum.fpr_write_mask = 0U;
  sum.vr_read_mask = {0ULL, 0ULL};
  sum.vr_write_mask = {0ULL, 0ULL};
  sum.cr_read_mask = 0U;
  sum.cr_write_mask = 0U;
  sum.lr_read = false;
  sum.lr_write = false;
  sum.ctr_read = false;
  sum.ctr_write = false;
  sum.xer_read = false;
  sum.xer_write = false;
  sum.host_q_clobber_mask = 0xFFFFFFFFU;
  sum.host_d_clobber_mask = 0xFFFFFFFFU;

  bool has_tail_or_nonreturn_exit = false;
  for (const hir::HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
    if (!b->reachable) {
      continue;
    }
    for (const hir::HIRInstr* instr = b->instr_head; instr != nullptr; instr = instr->next) {
      switch (instr->opcode) {
        case hir::Opcode::kLoadContext: {
          const auto off = static_cast<std::uint32_t>(instr->src1.offset);
          const std::uint32_t sz = hir::TypeByteSize(instr->dest->type);
          MarkContextOffsetInSummary(sum, off, sz, /*is_write=*/false);
          break;
        }
        case hir::Opcode::kStoreContext: {
          const auto off = static_cast<std::uint32_t>(instr->src1.offset);
          const std::uint32_t sz = hir::TypeByteSize(instr->src2.value->type);
          MarkContextOffsetInSummary(sum, off, sz, /*is_write=*/true);
          break;
        }
        case hir::Opcode::kCall: {
          const auto target = static_cast<std::uint32_t>(instr->src1.offset);
          const bool is_tail =
              hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kTail) ||
              hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags),
                               hir::CallFlags::kNoReturn);
          if (is_tail) {
            has_tail_or_nonreturn_exit = true;
          }
          if (!options.devirtualize_direct_calls || target == 0U) {
            sum.reads_all = true;
            sum.clobbers_all = true;
          } else {
            info.direct_callees.push_back(target);
          }
          break;
        }
        case hir::Opcode::kCallIndirect:
        case hir::Opcode::kTrap:
        case hir::Opcode::kDebugBreak:
          has_tail_or_nonreturn_exit = true;
          sum.reads_all = true;
          sum.clobbers_all = true;
          break;
        case hir::Opcode::kCallExtern:
          if (instr->src1.offset != ppc::ppc_internal_sync_fpcr_extern_id &&
              instr->src1.offset != ppc::ppc_internal_sync_vscr_extern_id) {
            has_tail_or_nonreturn_exit = true;
            sum.reads_all = true;
            sum.clobbers_all = true;
          }
          break;
        default:
          break;
      }
    }
  }

  std::ranges::sort(info.direct_callees);
  const auto [c_first, c_last] = std::ranges::unique(info.direct_callees);
  info.direct_callees.erase(c_first, c_last);

  // Identify normal-execution blocks by BFS from entry, excluding cold `dynamic_blr_target_pc != 0`
  // post-call unwind branches (which are dead whenever all direct callees have `!may_dynamic_blr`).
  std::vector<const hir::HIRBlock*> normal_blocks_ordered;
  std::vector<const hir::HIRBlock*> normal_return_blocks;
  if (module.EntryBlock() != nullptr && module.EntryBlock()->reachable) {
    std::unordered_set<const hir::HIRBlock*> visited_normal;
    normal_blocks_ordered.push_back(module.EntryBlock());
    visited_normal.insert(module.EntryBlock());
    for (std::size_t wi = 0U; wi < normal_blocks_ordered.size(); ++wi) {
      const hir::HIRBlock* cur = normal_blocks_ordered[wi];
      const hir::HIRBlock* unwind_skip = FindDynamicBlrUnwindEdgeTarget(cur);
      for (const hir::HIREdge* e = cur->outgoing_edge_head; e != nullptr; e = e->src_next) {
        if (e->dst != nullptr && e->dst->reachable && e->dst != unwind_skip &&
            visited_normal.insert(e->dst).second) {
          normal_blocks_ordered.push_back(e->dst);
        }
      }
    }
    for (const hir::HIRBlock* b : normal_blocks_ordered) {
      for (const hir::HIRInstr* instr = b->instr_head; instr != nullptr; instr = instr->next) {
        if (instr->opcode == hir::Opcode::kReturn) {
          normal_return_blocks.push_back(b);
          break;
        }
      }
    }
  }

  if (sum.clobbers_all || has_tail_or_nonreturn_exit || normal_return_blocks.empty() ||
      module.EntryBlock() == nullptr) {
    return info;
  }

  // Verify no normal-path instruction writes an arbitrary non-zero `dynamic_blr_target_pc`
  // (only constant 0 or `EmitBlrDispatch`'s `Select(lr == host_return_lr, 0, lr)` is permitted).
  const auto dyn_blr_off = static_cast<std::uint32_t>(ppc::OffsetOfDynamicBlrTargetPc());
  bool has_unrecognized_dyn_blr_write = false;
  for (const hir::HIRBlock* b : normal_blocks_ordered) {
    for (const hir::HIRInstr* ins = b->instr_head; ins != nullptr; ins = ins->next) {
      if (ins->opcode == hir::Opcode::kStoreContext &&
          static_cast<std::uint32_t>(ins->src1.offset) == dyn_blr_off) {
        const hir::HIRValue* v = ins->src2.value;
        if (v == nullptr) {
          has_unrecognized_dyn_blr_write = true;
          break;
        }
        if (v->IsConstantZero()) {
          continue;
        }
        if (v->def != nullptr && v->def->opcode == hir::Opcode::kSelect &&
            v->def->src2.value != nullptr && v->def->src3.value != nullptr &&
            (v->def->src2.value->IsConstantZero() || v->def->src3.value->IsConstantZero())) {
          continue;
        }
        has_unrecognized_dyn_blr_write = true;
        break;
      }
    }
    if (has_unrecognized_dyn_blr_write) {
      break;
    }
  }

  // Leaf functions that never write LR and never synthesize a dynamic BLR always return to their
  // exact caller (`LR == host_return_lr`), even if they never read r1 (`sp_init == nullptr`).
  if (!sum.lr_write && info.direct_callees.empty() && !has_unrecognized_dyn_blr_write) {
    info.preserves_lr = true;
    sum.may_dynamic_blr = false;
  }

  // Recognize Xbox 360 ABI non-volatile GPR (r14..r31), VR (vr14..vr31), and LR prologue stack
  // saves paired with epilogue restores across ALL normal return blocks!
  const hir::HIRBlock* entry = module.EntryBlock();
  const auto sp_off = static_cast<std::uint32_t>(ppc::OffsetOfGpr(1U));
  const hir::HIRValue* sp_init = nullptr;
  for (const hir::HIRInstr* ins = entry->instr_head; ins != nullptr; ins = ins->next) {
    if (ins->opcode == hir::Opcode::kLoadContext &&
        static_cast<std::uint32_t>(ins->src1.offset) == sp_off &&
        ins->dest->type == hir::TypeName::kInt64) {
      sp_init = ins->dest;
      break;
    }
    if ((ins->opcode == hir::Opcode::kStoreContext &&
         static_cast<std::uint32_t>(ins->src1.offset) == sp_off) ||
        ins->Info().IsCall()) {
      break;
    }
  }

  if ((sum.gpr_write_mask & (1U << 1U)) == 0U) {
    info.preserves_sp = true;
  }

  if (sp_init == nullptr) {
    return info;
  }

  // Determine constant stack frame delta (if r1 is adjusted before calls and restored on returns).
  // [S7-CPU-02]: Scan ALL reachable blocks for kStoreContext overlapping r1 (sp_off) so any
  // unverified mid-body r1 mutation (e.g. dynamic alloca, interior adjustment, or post-call sp
  // write) invalidates frame_delta_valid and preserves_sp!
  std::int64_t frame_delta = 0;
  bool frame_delta_valid = true;
  if ((sum.gpr_write_mask & (1U << 1U)) != 0U) {
    const hir::HIRInstr* prologue_sp_store = nullptr;
    for (const hir::HIRInstr* ins = entry->instr_head; ins != nullptr; ins = ins->next) {
      if (ins->opcode == hir::Opcode::kStoreContext &&
          RangesOverlap(static_cast<std::uint32_t>(ins->src1.offset),
                        hir::TypeByteSize(ins->src2.value->type), sp_off, 8U)) {
        if (prologue_sp_store != nullptr ||
            static_cast<std::uint32_t>(ins->src1.offset) != sp_off ||
            ins->src2.value->type != hir::TypeName::kInt64) {
          frame_delta_valid = false;
          break;
        }
        std::int64_t d = 0;
        if (!TryMatchSpRelativeOffset(ins->src2.value, sp_init, 0, false, d) || d > 0) {
          frame_delta_valid = false;
          break;
        }
        frame_delta = d;
        prologue_sp_store = ins;
      }
      if (ins->Info().IsCall()) {
        break;
      }
    }
    if (prologue_sp_store == nullptr) {
      frame_delta_valid = false;
    }

    std::unordered_set<const hir::HIRInstr*> epilogue_sp_stores;
    for (const hir::HIRBlock* rb : normal_return_blocks) {
      if (!frame_delta_valid) {
        break;
      }
      const hir::HIRInstr* last_sp_store = nullptr;
      for (const hir::HIRInstr* ins = rb->instr_head; ins != nullptr; ins = ins->next) {
        if (ins->opcode == hir::Opcode::kStoreContext &&
            RangesOverlap(static_cast<std::uint32_t>(ins->src1.offset),
                          hir::TypeByteSize(ins->src2.value->type), sp_off, 8U)) {
          if (ins != prologue_sp_store) {
            if (last_sp_store != nullptr) {
              frame_delta_valid = false;
              break;
            }
            last_sp_store = ins;
          }
        }
      }
      if (!frame_delta_valid) {
        break;
      }
      if (last_sp_store != nullptr) {
        std::int64_t end_d = -1;
        if (static_cast<std::uint32_t>(last_sp_store->src1.offset) != sp_off ||
            last_sp_store->src2.value->type != hir::TypeName::kInt64 ||
            !TryMatchSpRelativeOffset(last_sp_store->src2.value, sp_init, frame_delta, true,
                                      end_d) ||
            end_d != 0) {
          frame_delta_valid = false;
          break;
        }
        epilogue_sp_stores.insert(last_sp_store);
      } else if (frame_delta != 0) {
        frame_delta_valid = false;
        break;
      }
    }

    // Reject ANY other kStoreContext touching r1 anywhere in ANY reachable block!
    if (frame_delta_valid) {
      for (const hir::HIRBlock* b = module.EntryBlock(); b != nullptr && frame_delta_valid;
           b = b->next) {
        if (!b->reachable) {
          continue;
        }
        for (const hir::HIRInstr* ins = b->instr_head; ins != nullptr; ins = ins->next) {
          if (ins->opcode == hir::Opcode::kStoreContext &&
              RangesOverlap(static_cast<std::uint32_t>(ins->src1.offset),
                            hir::TypeByteSize(ins->src2.value->type), sp_off, 8U)) {
            if (ins != prologue_sp_store && !epilogue_sp_stores.contains(ins)) {
              frame_delta_valid = false;
              break;
            }
          }
        }
      }
    }

    if (frame_delta_valid) {
      info.preserves_sp = true;
    }
  } else {
    info.preserves_sp = true;
  }

  if (!frame_delta_valid) {
    return info;
  }

  // Returns true iff NO store/atomic/dcbz in the function (other than `save_store_mem`) can
  // alias `[save_disp, save_disp + slot_bytes)`. Strictly rejects ANY non-SP-relative kStore!
  auto stack_slot_unclobbered_locally = [&](const hir::HIRInstr* save_store_mem,
                                            std::int64_t save_disp,
                                            std::uint32_t slot_bytes) -> bool {
    for (const hir::HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
      if (!b->reachable) {
        continue;
      }
      for (const hir::HIRInstr* ins = b->instr_head; ins != nullptr; ins = ins->next) {
        if (ins == save_store_mem) {
          continue;
        }
        if (IsStoreAliasingHazardOpcode(ins->opcode)) {
          return false;
        }
        if (ins->opcode != hir::Opcode::kStore) {
          continue;
        }
        std::int64_t other_d = 0;
        if (!TryMatchSpRelativeOffset(ins->src1.value, sp_init, frame_delta, true, other_d)) {
          // [S6-CPU-05]: Indexed/indirect/escaped store may alias the saved stack slot!
          return false;
        }
        const auto other_sz = static_cast<std::int64_t>(hir::TypeByteSize(ins->src2.value->type));
        if (other_d < (save_disp + static_cast<std::int64_t>(slot_bytes)) &&
            save_disp < (other_d + other_sz)) {
          return false;
        }
      }
    }
    return true;
  };

  struct NvSlotPreservation {
    bool preserved = false;
    bool spill_only_read = false;
  };

  auto check_nv_slot_preserved = [&](std::uint32_t ctx_off,
                                     hir::TypeName slot_ty) -> NvSlotPreservation {
    const std::uint32_t slot_bytes = hir::TypeByteSize(slot_ty);
    const hir::HIRInstr* save_load_ctx = nullptr;
    const hir::HIRInstr* save_store_mem = nullptr;
    std::int64_t save_disp = 0;
    bool save_be = false;

    for (const hir::HIRInstr* ins = entry->instr_head; ins != nullptr; ins = ins->next) {
      if (ins->Info().IsCall()) {
        break;
      }
      if (ins->opcode == hir::Opcode::kStoreContext &&
          RangesOverlap(static_cast<std::uint32_t>(ins->src1.offset),
                        hir::TypeByteSize(ins->src2.value->type), ctx_off, slot_bytes)) {
        break;
      }
      if (ins->opcode == hir::Opcode::kLoadContext &&
          static_cast<std::uint32_t>(ins->src1.offset) == ctx_off && ins->dest->type == slot_ty) {
        if (save_load_ctx != nullptr) {
          break;
        }
        // Locate the prologue stack spill store among uses of the loaded value.
        for (const hir::Use* u = ins->dest->use_head; u != nullptr; u = u->next) {
          if (u->instr == nullptr || u->instr->opcode != hir::Opcode::kStore ||
              u->operand_index != 2U || u->instr->block != entry) {
            continue;
          }
          const auto sf = static_cast<hir::MemFlags>(u->instr->flags);
          if (hir::HasMemFlag(sf, hir::MemFlags::kVolatile)) {
            continue;
          }
          std::int64_t disp = 0;
          if (!TryMatchSpRelativeOffset(u->instr->src1.value, sp_init, frame_delta, false, disp)) {
            continue;
          }
          // If function calls callees, saved slot must reside at or above frame_delta so callees'
          // stack frames below `sp_init + frame_delta` cannot overwrite it!
          if (!info.direct_callees.empty() && disp < frame_delta) {
            continue;
          }
          save_load_ctx = ins;
          save_store_mem = u->instr;
          save_disp = disp;
          save_be = hir::HasMemFlag(sf, hir::MemFlags::kBigEndian);
          break;
        }
        if (save_load_ctx != nullptr) {
          break;
        }
      }
    }

    if (save_load_ctx == nullptr || save_store_mem == nullptr) {
      return {};
    }

    if (!stack_slot_unclobbered_locally(save_store_mem, save_disp, slot_bytes)) {
      return {};
    }

    // Verify EVERY normal return block ends with a StoreContext(ctx_off, Load(sp_init +
    // save_disp)).
    for (const hir::HIRBlock* rb : normal_return_blocks) {
      const hir::HIRInstr* last_ctx_write = nullptr;
      for (const hir::HIRInstr* ins = rb->instr_head; ins != nullptr; ins = ins->next) {
        if (ins->Info().IsCall() && last_ctx_write != nullptr) {
          last_ctx_write = nullptr;
        }
        if (ins->opcode == hir::Opcode::kStoreContext &&
            RangesOverlap(static_cast<std::uint32_t>(ins->src1.offset),
                          hir::TypeByteSize(ins->src2.value->type), ctx_off, slot_bytes)) {
          last_ctx_write = ins;
        }
      }
      if (last_ctx_write == nullptr ||
          static_cast<std::uint32_t>(last_ctx_write->src1.offset) != ctx_off ||
          last_ctx_write->src2.value == nullptr || last_ctx_write->src2.value->type != slot_ty ||
          last_ctx_write->src2.value->def == nullptr) {
        return {};
      }
      const hir::HIRInstr* load_mem = last_ctx_write->src2.value->def;
      if (load_mem->opcode != hir::Opcode::kLoad) {
        return {};
      }
      const auto lf = static_cast<hir::MemFlags>(load_mem->flags);
      if (hir::HasMemFlag(lf, hir::MemFlags::kVolatile) ||
          hir::HasMemFlag(lf, hir::MemFlags::kBigEndian) != save_be) {
        return {};
      }
      std::int64_t restore_disp = 0;
      if (!TryMatchSpRelativeOffset(load_mem->src1.value, sp_init, frame_delta, true,
                                    restore_disp) ||
          restore_disp != save_disp) {
        return {};
      }
    }

    // [S7-CPU-02]: Determine whether EVERY local pre-overwrite read of this slot is strictly the
    // prologue stack spill (`save_load_ctx` with sole use `save_store_mem`). If any other use or
    // pre-overwrite kLoadContext reads the incoming value, keep the slot in `*_read_mask`!
    bool spill_only = save_load_ctx->dest->HasSingleUse();
    if (spill_only) {
      bool overwritten_in_entry = false;
      for (const hir::HIRInstr* ins = entry->instr_head; ins != nullptr; ins = ins->next) {
        if (ins == save_load_ctx) {
          continue;
        }
        if (ins->opcode == hir::Opcode::kLoadContext &&
            RangesOverlap(static_cast<std::uint32_t>(ins->src1.offset),
                          hir::TypeByteSize(ins->dest->type), ctx_off, slot_bytes) &&
            !overwritten_in_entry) {
          spill_only = false;
          break;
        }
        if (ins->opcode == hir::Opcode::kStoreContext &&
            static_cast<std::uint32_t>(ins->src1.offset) == ctx_off &&
            ins->src2.value->type == slot_ty) {
          overwritten_in_entry = true;
        }
      }
      if (spill_only && !overwritten_in_entry) {
        for (const hir::HIRBlock* b = entry->next; b != nullptr && spill_only; b = b->next) {
          if (!b->reachable) {
            continue;
          }
          bool local_written = false;
          for (const hir::HIRInstr* ins = b->instr_head; ins != nullptr; ins = ins->next) {
            if (ins->opcode == hir::Opcode::kLoadContext &&
                RangesOverlap(static_cast<std::uint32_t>(ins->src1.offset),
                              hir::TypeByteSize(ins->dest->type), ctx_off, slot_bytes) &&
                !local_written) {
              spill_only = false;
              break;
            }
            if (ins->opcode == hir::Opcode::kStoreContext &&
                static_cast<std::uint32_t>(ins->src1.offset) == ctx_off &&
                ins->src2.value->type == slot_ty) {
              local_written = true;
            }
          }
        }
      }
    }

    return NvSlotPreservation{.preserved = true, .spill_only_read = spill_only};
  };

  // Recognize standard PowerPC prologue LR save (`mflr r0; stw/std r0, disp(r1)`) paired with
  // epilogue LR restore (`lwz/ld r0, disp(r1); mtlr r0; blr`) across ALL normal return blocks.
  if (!info.preserves_lr && !has_unrecognized_dyn_blr_write) {
    const auto lr_off = static_cast<std::uint32_t>(ppc::OffsetOfLr());
    const hir::HIRInstr* lr_save_store = nullptr;
    std::int64_t lr_save_disp = 0;
    std::uint32_t lr_save_bytes = 0U;
    bool lr_save_be = false;

    auto find_lr_store = [&](const hir::HIRValue* lr_val) {
      std::vector<const hir::HIRValue*> stack_vals = {lr_val};
      for (std::size_t idx = 0U; idx < stack_vals.size() && lr_save_store == nullptr; ++idx) {
        const hir::HIRValue* cur = stack_vals[idx];
        for (const hir::Use* u = cur->use_head; u != nullptr; u = u->next) {
          const hir::HIRInstr* ui = u->instr;
          if (ui == nullptr || ui->block != entry) {
            continue;
          }
          if (ui->opcode == hir::Opcode::kStore && u->operand_index == 2U &&
              (cur->type == hir::TypeName::kInt64 || cur->type == hir::TypeName::kInt32)) {
            const auto sf = static_cast<hir::MemFlags>(ui->flags);
            std::int64_t disp = 0;
            if (!hir::HasMemFlag(sf, hir::MemFlags::kVolatile) &&
                TryMatchSpRelativeOffset(ui->src1.value, sp_init, frame_delta, false, disp) &&
                (info.direct_callees.empty() || disp >= frame_delta)) {
              lr_save_store = ui;
              lr_save_disp = disp;
              lr_save_bytes = hir::TypeByteSize(cur->type);
              lr_save_be = hir::HasMemFlag(sf, hir::MemFlags::kBigEndian);
              break;
            }
          } else if ((ui->opcode == hir::Opcode::kAssign ||
                      (ui->opcode == hir::Opcode::kTruncate && ui->dest != nullptr &&
                       ui->dest->type == hir::TypeName::kInt32)) &&
                     ui->dest != nullptr && stack_vals.size() < 8U) {
            stack_vals.push_back(ui->dest);
          }
        }
      }
    };

    for (const hir::HIRInstr* ins = entry->instr_head; ins != nullptr; ins = ins->next) {
      if (ins->Info().IsCall()) {
        break;
      }
      if (ins->opcode == hir::Opcode::kStoreContext &&
          static_cast<std::uint32_t>(ins->src1.offset) == lr_off) {
        break;
      }
      if (ins->opcode == hir::Opcode::kLoadContext &&
          static_cast<std::uint32_t>(ins->src1.offset) == lr_off &&
          ins->dest->type == hir::TypeName::kInt64) {
        find_lr_store(ins->dest);
        break;
      }
    }

    if (lr_save_store != nullptr &&
        stack_slot_unclobbered_locally(lr_save_store, lr_save_disp, lr_save_bytes)) {
      bool all_returns_restore_lr = true;
      for (const hir::HIRBlock* rb : normal_return_blocks) {
        const hir::HIRInstr* last_lr_write = nullptr;
        for (const hir::HIRInstr* ins = rb->instr_head; ins != nullptr; ins = ins->next) {
          if (ins->Info().IsCall() && last_lr_write != nullptr) {
            last_lr_write = nullptr;
          }
          if (ins->opcode == hir::Opcode::kStoreContext &&
              static_cast<std::uint32_t>(ins->src1.offset) == lr_off) {
            last_lr_write = ins;
          }
        }
        if (last_lr_write == nullptr || last_lr_write->src2.value == nullptr) {
          all_returns_restore_lr = false;
          break;
        }
        const hir::HIRValue* rv = last_lr_write->src2.value;
        std::uint32_t unwrap_depth = 0U;
        while (rv != nullptr && rv->def != nullptr && unwrap_depth < 4U &&
               (rv->def->opcode == hir::Opcode::kAssign ||
                rv->def->opcode == hir::Opcode::kZeroExtend ||
                rv->def->opcode == hir::Opcode::kSignExtend)) {
          rv = rv->def->src1.value;
          ++unwrap_depth;
        }
        if (rv == nullptr || rv->def == nullptr || rv->def->opcode != hir::Opcode::kLoad ||
            hir::TypeByteSize(rv->type) != lr_save_bytes) {
          all_returns_restore_lr = false;
          break;
        }
        const auto lf = static_cast<hir::MemFlags>(rv->def->flags);
        std::int64_t restore_disp = 0;
        if (hir::HasMemFlag(lf, hir::MemFlags::kVolatile) ||
            hir::HasMemFlag(lf, hir::MemFlags::kBigEndian) != lr_save_be ||
            !TryMatchSpRelativeOffset(rv->def->src1.value, sp_init, frame_delta, true,
                                      restore_disp) ||
            restore_disp != lr_save_disp) {
          all_returns_restore_lr = false;
          break;
        }
      }
      if (all_returns_restore_lr) {
        info.preserves_lr = true;
        if (info.direct_callees.empty()) {
          sum.may_dynamic_blr = false;
        }
      }
    }
  }

  for (std::uint32_t r = 14U; r < 32U; ++r) {
    if (((sum.gpr_read_mask | sum.gpr_write_mask) & (1U << r)) != 0U) {
      const NvSlotPreservation res = check_nv_slot_preserved(
          static_cast<std::uint32_t>(ppc::OffsetOfGpr(r)), hir::TypeName::kInt64);
      if (res.preserved) {
        info.preserved_gpr_nv_mask |= (1U << r);
        if (res.spill_only_read) {
          info.spill_only_read_gpr_mask |= (1U << r);
        }
      }
    }
  }
  for (std::uint32_t v = 14U; v < 32U; ++v) {
    if (((sum.vr_read_mask[0] | sum.vr_write_mask[0]) & (1ULL << v)) != 0ULL) {
      const NvSlotPreservation res = check_nv_slot_preserved(
          static_cast<std::uint32_t>(ppc::OffsetOfVr(v)), hir::TypeName::kVec128);
      if (res.preserved) {
        info.preserved_vr_nv_mask |= (1U << v);
        if (res.spill_only_read) {
          info.spill_only_read_vr_mask |= (1U << v);
        }
      }
    }
  }

  // [S7-CPU-02]: Record, for every direct callee, which non-volatile registers (r14..r31,
  // vr14..vr31) may still hold the caller's incoming value at a callsite to that callee.
  if (!info.direct_callees.empty() &&
      (info.spill_only_read_gpr_mask != 0U || info.spill_only_read_vr_mask != 0U)) {
    constexpr std::uint32_t k_nv_mask = 0xFFFFC000U;  // bits 14..31
    auto match_nv_gpr = [](std::uint32_t off, hir::TypeName ty) noexcept -> std::uint32_t {
      if (ty != hir::TypeName::kInt64) {
        return 0U;
      }
      const auto g14 = static_cast<std::uint32_t>(ppc::OffsetOfGpr(14U));
      const auto g32 = static_cast<std::uint32_t>(ppc::OffsetOfGpr(32U));
      if (off >= g14 && off < g32 && ((off - g14) & 7U) == 0U) {
        return 1U << (14U + ((off - g14) >> 3U));
      }
      return 0U;
    };
    auto match_nv_vr = [](std::uint32_t off, hir::TypeName ty) noexcept -> std::uint32_t {
      if (ty != hir::TypeName::kVec128) {
        return 0U;
      }
      const auto v14 = static_cast<std::uint32_t>(ppc::OffsetOfVr(14U));
      const auto v32 = static_cast<std::uint32_t>(ppc::OffsetOfVr(32U));
      if (off >= v14 && off < v32 && ((off - v14) & 15U) == 0U) {
        return 1U << (14U + ((off - v14) >> 4U));
      }
      return 0U;
    };

    std::uint32_t entry_overwritten_gpr = 0U;
    std::uint32_t entry_overwritten_vr = 0U;
    for (const hir::HIRInstr* ins = entry->instr_head; ins != nullptr; ins = ins->next) {
      if (ins->opcode == hir::Opcode::kStoreContext && ins->src2.value != nullptr) {
        const auto off = static_cast<std::uint32_t>(ins->src1.offset);
        entry_overwritten_gpr |= match_nv_gpr(off, ins->src2.value->type);
        entry_overwritten_vr |= match_nv_vr(off, ins->src2.value->type);
      } else if (ins->opcode == hir::Opcode::kCall && options.devirtualize_direct_calls) {
        const auto target = static_cast<std::uint32_t>(ins->src1.offset);
        if (target != 0U) {
          info.callee_pre_overwrite_gpr_mask[target] |= (k_nv_mask & ~entry_overwritten_gpr);
          info.callee_pre_overwrite_vr_mask[target] |= (k_nv_mask & ~entry_overwritten_vr);
        }
      }
    }
    for (const hir::HIRBlock* b = entry->next; b != nullptr; b = b->next) {
      if (!b->reachable) {
        continue;
      }
      std::uint32_t local_overwritten_gpr = entry_overwritten_gpr;
      std::uint32_t local_overwritten_vr = entry_overwritten_vr;
      for (const hir::HIRInstr* ins = b->instr_head; ins != nullptr; ins = ins->next) {
        if (ins->opcode == hir::Opcode::kStoreContext && ins->src2.value != nullptr) {
          const auto off = static_cast<std::uint32_t>(ins->src1.offset);
          local_overwritten_gpr |= match_nv_gpr(off, ins->src2.value->type);
          local_overwritten_vr |= match_nv_vr(off, ins->src2.value->type);
        } else if (ins->opcode == hir::Opcode::kCall && options.devirtualize_direct_calls) {
          const auto target = static_cast<std::uint32_t>(ins->src1.offset);
          if (target != 0U) {
            info.callee_pre_overwrite_gpr_mask[target] |= (k_nv_mask & ~local_overwritten_gpr);
            info.callee_pre_overwrite_vr_mask[target] |= (k_nv_mask & ~local_overwritten_vr);
          }
        }
      }
    }
  }

  // Apply local ABI preservation immediately for leaf functions (re-applied during batch fixed
  // point for non-leaf functions once all callees are verified to preserve r1, not clobber_all,
  // and never perform dynamic BLR unwinds).
  if (info.direct_callees.empty() && !sum.may_dynamic_blr) {
    sum.gpr_read_mask &= ~info.spill_only_read_gpr_mask;
    sum.gpr_write_mask &= ~info.preserved_gpr_nv_mask;
    sum.vr_read_mask[0] &= ~static_cast<std::uint64_t>(info.spill_only_read_vr_mask);
    sum.vr_write_mask[0] &= ~static_cast<std::uint64_t>(info.preserved_vr_nv_mask);
    if (info.preserves_sp && frame_delta != 0) {
      sum.gpr_write_mask &= ~(1U << 1U);
    }
  }

  return info;
}

bool RunTier2HirOptimizationPipeline(hir::HIRModule& module, const AotCompileOptions& options,
                                     const hir::CompilerOptions& base_opts, AotOptimizeStats& stats,
                                     std::string& out_error) {
  if (options.enable_tier2_hir_passes) {
    hir::ControlFlowAnalysisPass cfa;
    hir::ContextPromotionPass ctx_prom;
    hir::ConstantPropagationPass const_prop;
    hir::SimplificationPass simp;
    hir::ValueReductionPass val_red;
    hir::DeadCodeEliminationPass dce;
    hir::ControlFlowSimplificationPass cf_simp;
    hir::MemorySequenceCombinationPass mem_comb;

    cfa.Run(module, base_opts);
    (void)cf_simp.Run(module, base_opts);
    cfa.Run(module, base_opts);

    RunGlobalContextOptimization(module, stats);
    (void)ctx_prom.Run(module, base_opts);
    RunCrBitAndBranchFolding(module, stats);
    (void)dce.Run(module, base_opts);

    RunAlgebraicAndStrengthReduction(module, stats);
    (void)const_prop.Run(module, base_opts);
    (void)simp.Run(module, base_opts);
    (void)val_red.Run(module, base_opts);
    (void)dce.Run(module, base_opts);

    RunCrBitAndBranchFolding(module, stats);
    (void)cf_simp.Run(module, base_opts);
    cfa.Run(module, base_opts);
    (void)ctx_prom.Run(module, base_opts);
    RunGlobalContextOptimization(module, stats);
    (void)dce.Run(module, base_opts);

    RunLoopInvariantCodeMotion(module, stats);

    (void)const_prop.Run(module, base_opts);
    (void)simp.Run(module, base_opts);
    (void)val_red.Run(module, base_opts);
    (void)dce.Run(module, base_opts);
    (void)mem_comb.Run(module, base_opts);
    (void)dce.Run(module, base_opts);
    cfa.Run(module, base_opts);

    for (hir::HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
      hir::HIRInstr* term = b->Terminator();
      if (term != nullptr &&
          (term->opcode == hir::Opcode::kBranchTrue || term->opcode == hir::Opcode::kBranchFalse) &&
          term->src1.value != nullptr && term->src1.value->def != nullptr) {
        hir::HIRInstr* src_def = term->src1.value->def;
        const bool is_fusible_cmp = IsIntCompareOpcode(src_def->opcode);
        const bool is_fusible_eb =
            src_def->opcode == hir::Opcode::kExtractBit && src_def->src1.value != nullptr &&
            src_def->src2.value != nullptr && src_def->src2.value->IsConstant() &&
            src_def->src2.value->ConstantMaskedUint64() <
                hir::TypeBitSize(src_def->src1.value->type);
        if ((is_fusible_cmp || is_fusible_eb) && src_def->block == b && src_def->next != term &&
            src_def->dest->HasSingleUse()) {
          b->RemoveInstr(src_def);
          b->InsertBefore(term, src_def);
        }
      }
    }
  } else {
    const hir::PassRunResult tier1_pre = hir::PassManager::RunDefaultPipeline(module, base_opts);
    if (!tier1_pre.ok) {
      out_error = "Tier-1 HIR pre-pass failed";
      return false;
    }
  }

  if (options.validate_hir) {
    const hir::ValidationResult vr = hir::HIRValidator::Validate(module);
    if (!vr.valid) {
      out_error = vr.errors.empty() ? "Post-Tier-2 HIR validation failed" : vr.errors.front();
      return false;
    }
  }
  return true;
}

[[nodiscard]] AotCompileResult EmitOptimizedHirModule(
    hir::HIRModule& module, std::uint32_t guest_addr, std::uint32_t guest_size,
    const a64::A64CpuFeatures& features, const AotCompileOptions& options,
    const hir::CompilerOptions& base_opts, std::span<const ObservedIndirectSite> indirect_sites,
    const std::unordered_map<std::uint32_t, AotContextSummary>* callee_summaries,
    AotOptimizeStats stats, std::chrono::steady_clock::time_point t_start,
    std::uint32_t* out_q_clobber = nullptr, std::uint32_t* out_d_clobber = nullptr) {
  AotCompileResult result{};
  result.optimize_stats = stats;

  const PromotionPlan promotion =
      BuildPromotionPlan(module, options.enable_context_register_promotion);
  result.optimize_stats.promoted_gpr_slots = CountBits(promotion.promoted_gpr_mask);
  result.optimize_stats.promoted_vec_slots = CountBits(promotion.promoted_vec_mask);

  hir::CompilerOptions regalloc_opts = base_opts;
  regalloc_opts.enable_register_allocation = true;
  regalloc_opts.allocatable_gpr_mask &= ~promotion.promoted_gpr_mask;
  regalloc_opts.allocatable_vec_mask &= ~promotion.promoted_vec_mask;
  regalloc_opts.allocatable_gpr_mask &= 0x1F00FFFFU;

  module.ClearRegisterAllocationInfo();
  hir::RegisterAllocationPass regalloc;
  (void)regalloc.Run(module, regalloc_opts);

  AotRelocatableEmitter emitter(features, options, promotion, indirect_sites, callee_summaries);
  AotRelocatableEmitter::Output emitted = emitter.EmitModule(module);
  if (!emitted.ok || emitted.words.empty()) {
    result.error = emitted.error.empty() ? "AotRelocatableEmitter failed" : emitted.error;
    return result;
  }

  result.audit_report = a64::AuditArm64Instructions(emitted.words);
  if (!result.audit_report.IsClean()) {
    result.error = "Tier-2 AOT emitted code failed A64 binary audit";
    return result;
  }

  result.optimize_stats.cross_call_flushes_elided = emitted.cross_call_flushes_elided;
  result.optimize_stats.cross_call_reloads_elided = emitted.cross_call_reloads_elided;
  result.optimize_stats.helper_d8_d15_saves_elided = emitted.helper_d8_d15_saves_elided;
  result.optimize_stats.jump_tables_emitted = emitted.jump_tables_emitted;
  result.optimize_stats.far_stubs_emitted = emitted.far_stubs_emitted;

  if (out_q_clobber != nullptr) {
    *out_q_clobber = emitted.host_q_clobber_mask;
  }
  if (out_d_clobber != nullptr) {
    *out_d_clobber = emitted.host_d_clobber_mask;
  }

  const std::uint32_t eff_start = module.GuestStartPc() != 0U ? module.GuestStartPc() : guest_addr;
  std::uint32_t eff_size = guest_size;
  if (eff_size == 0U) {
    eff_size = (module.GuestEndPc() > eff_start) ? (module.GuestEndPc() - eff_start) : 4U;
  }

  result.function.guest_addr = guest_addr;
  result.function.guest_size = eff_size;
  result.function.block_hash = ComputeCodeHash(guest_addr, emitted.words);
  result.function.covered_guest_pages = CollectCoveredGuestPages(module, guest_addr, eff_size);
  result.function.code_words = std::move(emitted.words);
  result.function.relocations = std::move(emitted.relocations);
  result.function.summary_callees = std::move(emitted.summary_callees);

  const auto t_end = std::chrono::steady_clock::now();
  result.compile_time_us =
      static_cast<double>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count()) /
      1000.0;
  result.ok = true;
  return result;
}

}  // namespace

bool AotContextSummary::ReadsOffset(std::uint32_t offset, hir::TypeName type) const noexcept {
  if (reads_all) {
    return true;
  }
  const std::uint32_t sz = hir::TypeByteSize(type);
  const auto gpr_base = static_cast<std::uint32_t>(ppc::OffsetOfGpr(0U));
  if (offset >= gpr_base && (offset + sz) <= static_cast<std::uint32_t>(ppc::OffsetOfGpr(32U))) {
    const std::uint32_t reg = (offset - gpr_base) >> 3U;
    return ((gpr_read_mask >> reg) & 1U) != 0U;
  }
  const auto fpr_base = static_cast<std::uint32_t>(ppc::OffsetOfFpr(0U));
  if (offset >= fpr_base && (offset + sz) <= static_cast<std::uint32_t>(ppc::OffsetOfFpr(32U))) {
    const std::uint32_t reg = (offset - fpr_base) >> 3U;
    return ((fpr_read_mask >> reg) & 1U) != 0U;
  }
  const auto vr_base = static_cast<std::uint32_t>(ppc::OffsetOfVr(0U));
  if (offset >= vr_base && (offset + sz) <= static_cast<std::uint32_t>(ppc::OffsetOfVr(128U))) {
    const std::uint32_t reg = (offset - vr_base) >> 4U;
    return ((vr_read_mask[reg >> 6U] >> (reg & 63U)) & 1ULL) != 0ULL;
  }
  const auto cr_base = static_cast<std::uint32_t>(ppc::OffsetOfCrField(0U));
  if (offset >= cr_base && (offset + sz) <= static_cast<std::uint32_t>(ppc::OffsetOfCrField(8U))) {
    const std::uint32_t field = (offset - cr_base) >> 2U;
    return ((static_cast<std::uint32_t>(cr_read_mask) >> field) & 1U) != 0U;
  }
  if (offset == static_cast<std::uint32_t>(ppc::OffsetOfLr())) {
    return lr_read;
  }
  if (offset == static_cast<std::uint32_t>(ppc::OffsetOfCtr())) {
    return ctr_read;
  }
  if (offset == static_cast<std::uint32_t>(ppc::OffsetOfXerSo()) ||
      offset == static_cast<std::uint32_t>(ppc::OffsetOfXerOv()) ||
      offset == static_cast<std::uint32_t>(ppc::OffsetOfXerCa()) ||
      offset == static_cast<std::uint32_t>(ppc::OffsetOfXerByteCount())) {
    return xer_read;
  }
  return true;
}

bool AotContextSummary::WritesOffset(std::uint32_t offset, hir::TypeName type) const noexcept {
  if (clobbers_all) {
    return true;
  }
  const std::uint32_t sz = hir::TypeByteSize(type);
  const auto gpr_base = static_cast<std::uint32_t>(ppc::OffsetOfGpr(0U));
  if (offset >= gpr_base && (offset + sz) <= static_cast<std::uint32_t>(ppc::OffsetOfGpr(32U))) {
    const std::uint32_t reg = (offset - gpr_base) >> 3U;
    return ((gpr_write_mask >> reg) & 1U) != 0U;
  }
  const auto fpr_base = static_cast<std::uint32_t>(ppc::OffsetOfFpr(0U));
  if (offset >= fpr_base && (offset + sz) <= static_cast<std::uint32_t>(ppc::OffsetOfFpr(32U))) {
    const std::uint32_t reg = (offset - fpr_base) >> 3U;
    return ((fpr_write_mask >> reg) & 1U) != 0U;
  }
  const auto vr_base = static_cast<std::uint32_t>(ppc::OffsetOfVr(0U));
  if (offset >= vr_base && (offset + sz) <= static_cast<std::uint32_t>(ppc::OffsetOfVr(128U))) {
    const std::uint32_t reg = (offset - vr_base) >> 4U;
    return ((vr_write_mask[reg >> 6U] >> (reg & 63U)) & 1ULL) != 0ULL;
  }
  const auto cr_base = static_cast<std::uint32_t>(ppc::OffsetOfCrField(0U));
  if (offset >= cr_base && (offset + sz) <= static_cast<std::uint32_t>(ppc::OffsetOfCrField(8U))) {
    const std::uint32_t field = (offset - cr_base) >> 2U;
    return ((static_cast<std::uint32_t>(cr_write_mask) >> field) & 1U) != 0U;
  }
  if (offset == static_cast<std::uint32_t>(ppc::OffsetOfLr())) {
    return lr_write;
  }
  if (offset == static_cast<std::uint32_t>(ppc::OffsetOfCtr())) {
    return ctr_write;
  }
  if (offset == static_cast<std::uint32_t>(ppc::OffsetOfXerSo()) ||
      offset == static_cast<std::uint32_t>(ppc::OffsetOfXerOv()) ||
      offset == static_cast<std::uint32_t>(ppc::OffsetOfXerCa()) ||
      offset == static_cast<std::uint32_t>(ppc::OffsetOfXerByteCount())) {
    return xer_write;
  }
  return true;
}

AotCompiler::AotCompiler(const a64::A64CpuFeatures& features, AotCompileOptions options)
    : features_(features), options_(options) {}

AotCompileResult AotCompiler::CompileHIR(
    hir::HIRModule& module, std::uint32_t guest_addr, std::uint32_t guest_size,
    std::span<const ObservedIndirectSite> indirect_sites,
    const std::unordered_map<std::uint32_t, AotContextSummary>* callee_summaries,
    AotContextSummary* out_summary) const {
  const auto t_start = std::chrono::steady_clock::now();
  AotCompileResult result{};

  if (module.EntryBlock() == nullptr || guest_addr == 0U) {
    result.error = "Invalid HIRModule or zero guest_addr";
    return result;
  }

  hir::CompilerOptions base_opts{};
  base_opts.AddKnownVirtualLowContextOffset(static_cast<std::uint32_t>(ppc::OffsetOfGpr(1U)));
  base_opts.AddKnownVirtualLowContextOffset(static_cast<std::uint32_t>(ppc::OffsetOfGpr(13U)));
  base_opts.enable_register_allocation = false;

  if (!RunTier2HirOptimizationPipeline(module, options_, base_opts, result.optimize_stats,
                                       result.error)) {
    return result;
  }

  LocalFunctionSummaryInfo local_info{};
  if (out_summary != nullptr) {
    local_info = ComputeLocalFunctionSummary(module, options_);
  }

  std::uint32_t q_clobber = 0xFFFFFFFFU;
  std::uint32_t d_clobber = 0xFFFFFFFFU;
  result = EmitOptimizedHirModule(module, guest_addr, guest_size, features_, options_, base_opts,
                                  indirect_sites, callee_summaries, result.optimize_stats, t_start,
                                  &q_clobber, &d_clobber);
  if (result.ok && out_summary != nullptr) {
    AotContextSummary eff = local_info.local;
    bool all_callees_preserve_sp = local_info.preserves_sp;
    bool any_callee_may_dynamic_blr = false;
    for (const std::uint32_t callee_addr : local_info.direct_callees) {
      if (callee_addr == guest_addr) {
        continue;
      }
      if (callee_summaries == nullptr || !callee_summaries->contains(callee_addr)) {
        eff.reads_all = true;
        eff.clobbers_all = true;
        all_callees_preserve_sp = false;
        any_callee_may_dynamic_blr = true;
        break;
      }
      const AotContextSummary& cs = callee_summaries->at(callee_addr);
      if (cs.reads_all) {
        eff.reads_all = true;
      }
      if (cs.clobbers_all) {
        eff.clobbers_all = true;
        all_callees_preserve_sp = false;
      }
      if (cs.may_dynamic_blr) {
        any_callee_may_dynamic_blr = true;
      }
      if ((cs.gpr_write_mask & (1U << 1U)) != 0U) {
        all_callees_preserve_sp = false;
      }
      eff.gpr_read_mask |= cs.gpr_read_mask;
      eff.gpr_write_mask |= cs.gpr_write_mask;
      eff.fpr_read_mask |= cs.fpr_read_mask;
      eff.fpr_write_mask |= cs.fpr_write_mask;
      eff.vr_read_mask[0] |= cs.vr_read_mask[0];
      eff.vr_read_mask[1] |= cs.vr_read_mask[1];
      eff.vr_write_mask[0] |= cs.vr_write_mask[0];
      eff.vr_write_mask[1] |= cs.vr_write_mask[1];
      eff.cr_read_mask |= cs.cr_read_mask;
      eff.cr_write_mask |= cs.cr_write_mask;
      eff.lr_read = eff.lr_read || cs.lr_read;
      eff.lr_write = eff.lr_write || cs.lr_write;
      eff.ctr_read = eff.ctr_read || cs.ctr_read;
      eff.ctr_write = eff.ctr_write || cs.ctr_write;
      eff.xer_read = eff.xer_read || cs.xer_read;
      eff.xer_write = eff.xer_write || cs.xer_write;
    }
    eff.may_dynamic_blr = !local_info.preserves_lr || eff.clobbers_all ||
                          !all_callees_preserve_sp || any_callee_may_dynamic_blr;
    if (!eff.clobbers_all && all_callees_preserve_sp && !eff.may_dynamic_blr) {
      // [S7-CPU-02]: Only clear bit r from gpr_read_mask / vr_read_mask when EVERY local
      // pre-overwrite read is strictly the prologue spill AND no callee invoked before r is
      // overwritten reads r!
      std::uint32_t callee_pre_gpr_reads = 0U;
      std::uint32_t callee_pre_vr_reads = 0U;
      for (const std::uint32_t callee_addr : local_info.direct_callees) {
        if (callee_addr == guest_addr || callee_summaries == nullptr ||
            !callee_summaries->contains(callee_addr)) {
          continue;
        }
        const AotContextSummary& cs = callee_summaries->at(callee_addr);
        if (const auto it = local_info.callee_pre_overwrite_gpr_mask.find(callee_addr);
            it != local_info.callee_pre_overwrite_gpr_mask.end()) {
          callee_pre_gpr_reads |= cs.reads_all ? it->second : (cs.gpr_read_mask & it->second);
        }
        if (const auto it = local_info.callee_pre_overwrite_vr_mask.find(callee_addr);
            it != local_info.callee_pre_overwrite_vr_mask.end()) {
          callee_pre_vr_reads |=
              cs.reads_all ? it->second
                           : (static_cast<std::uint32_t>(cs.vr_read_mask[0]) & it->second);
        }
      }
      eff.gpr_read_mask &= ~(local_info.spill_only_read_gpr_mask & ~callee_pre_gpr_reads);
      eff.gpr_write_mask &= ~local_info.preserved_gpr_nv_mask;
      eff.vr_read_mask[0] &=
          ~static_cast<std::uint64_t>(local_info.spill_only_read_vr_mask & ~callee_pre_vr_reads);
      eff.vr_write_mask[0] &= ~static_cast<std::uint64_t>(local_info.preserved_vr_nv_mask);
      eff.gpr_write_mask &= ~(1U << 1U);
    }
    eff.host_q_clobber_mask = q_clobber;
    eff.host_d_clobber_mask = d_clobber;
    *out_summary = eff;
  }
  return result;
}

AotCompileResult AotCompiler::CompileGuestFunction(
    const memory::Memory& memory, std::uint32_t start_addr, std::uint32_t end_addr,
    std::span<const ObservedIndirectSite> indirect_sites,
    const std::unordered_map<std::uint32_t, AotContextSummary>* callee_summaries,
    AotContextSummary* out_summary) const {
  hir::HIRBuilder builder;
  ppc::PpcFrontendOptions fe_opts{};
  fe_opts.optimize = false;  // Tier-2 compiler runs its own full multi-pass pipeline.
  fe_opts.validate_hir = options_.validate_hir;

  const ppc::PpcTranslateResult tr =
      ppc::PpcFrontend::TranslateFunction(memory, start_addr, end_addr, builder, fe_opts);
  if (!tr.ok) {
    AotCompileResult failed{};
    failed.error = "PpcFrontend::TranslateFunction failed: " + tr.error;
    return failed;
  }

  const std::uint32_t guest_size = (end_addr > start_addr)
                                       ? (end_addr - start_addr)
                                       : (builder.Module().GuestEndPc() > start_addr
                                              ? (builder.Module().GuestEndPc() - start_addr)
                                              : 4U);
  return CompileHIR(builder.Module(), start_addr, guest_size, indirect_sites, callee_summaries,
                    out_summary);
}

AotBatchCompileResult AotCompiler::CompileGuestFunctionBatch(
    const memory::Memory& memory, std::span<const AotBatchFunctionInput> functions) const {
  AotBatchCompileResult batch{};
  batch.results.resize(functions.size());
  if (functions.empty()) {
    return batch;
  }

  hir::CompilerOptions base_opts{};
  base_opts.AddKnownVirtualLowContextOffset(static_cast<std::uint32_t>(ppc::OffsetOfGpr(1U)));
  base_opts.AddKnownVirtualLowContextOffset(static_cast<std::uint32_t>(ppc::OffsetOfGpr(13U)));
  base_opts.enable_register_allocation = false;

  struct PreparedUnit {
    std::size_t input_idx = 0U;
    std::uint32_t guest_addr = 0U;
    std::uint32_t guest_size = 0U;
    std::chrono::steady_clock::time_point t_start{};
    std::unique_ptr<hir::HIRBuilder> builder;
    AotOptimizeStats stats{};
    LocalFunctionSummaryInfo local_info{};
    bool ok = false;
  };

  std::vector<PreparedUnit> units(functions.size());
  std::unordered_map<std::uint32_t, std::size_t> addr_to_unit;
  addr_to_unit.reserve(functions.size());

  // 1. Translate all functions in the batch & run Tier-2 HIR optimizations first so dead context
  //    stores in callees are already eliminated before computing interprocedural summaries!
  for (std::size_t i = 0U; i < functions.size(); ++i) {
    auto& u = units[i];
    u.input_idx = i;
    u.guest_addr = functions[i].start_addr;
    u.t_start = std::chrono::steady_clock::now();
    u.builder = std::make_unique<hir::HIRBuilder>();

    ppc::PpcFrontendOptions fe_opts{};
    fe_opts.optimize = false;
    fe_opts.validate_hir = options_.validate_hir;
    const ppc::PpcTranslateResult tr = ppc::PpcFrontend::TranslateFunction(
        memory, functions[i].start_addr, functions[i].end_addr, *u.builder, fe_opts);
    if (!tr.ok) {
      batch.results[i].error = "PpcFrontend::TranslateFunction failed: " + tr.error;
      continue;
    }

    u.guest_size = (functions[i].end_addr > functions[i].start_addr)
                       ? (functions[i].end_addr - functions[i].start_addr)
                       : (u.builder->Module().GuestEndPc() > functions[i].start_addr
                              ? (u.builder->Module().GuestEndPc() - functions[i].start_addr)
                              : 4U);

    if (!RunTier2HirOptimizationPipeline(u.builder->Module(), options_, base_opts, u.stats,
                                         batch.results[i].error)) {
      continue;
    }

    u.local_info = ComputeLocalFunctionSummary(u.builder->Module(), options_);
    u.ok = true;
    addr_to_unit.try_emplace(u.guest_addr, i);
  }

  // 2. [S7-CPU-05.2]: Compute strongly connected components via Tarjan's algorithm over the direct
  //    call graph. Tarjan emits SCCs in reverse topological order (callees strictly BEFORE callers)
  //    and cleanly handles arbitrary self-recursion and mutual-recursion cycles without
  //    non-monotone oscillation or stale host NEON clobber masks!
  constexpr std::uint32_t k_unvisited = 0xFFFFFFFFU;
  std::vector<std::uint32_t> tarjan_index(units.size(), k_unvisited);
  std::vector<std::uint32_t> tarjan_low(units.size(), 0U);
  std::vector<bool> on_stack(units.size(), false);
  std::vector<std::size_t> tarjan_stack;
  tarjan_stack.reserve(units.size());
  std::vector<std::vector<std::size_t>> sccs;
  std::uint32_t next_tarjan_index = 0U;

  auto strongconnect = [&](auto& self, std::size_t v) -> void {
    tarjan_index[v] = next_tarjan_index;
    tarjan_low[v] = next_tarjan_index;
    ++next_tarjan_index;
    tarjan_stack.push_back(v);
    on_stack[v] = true;

    for (const std::uint32_t callee : units[v].local_info.direct_callees) {
      const auto it = addr_to_unit.find(callee);
      if (it == addr_to_unit.end()) {
        continue;
      }
      const std::size_t w = it->second;
      if (tarjan_index[w] == k_unvisited) {
        self(self, w);
        tarjan_low[v] = std::min(tarjan_low[v], tarjan_low[w]);
      } else if (on_stack[w]) {
        tarjan_low[v] = std::min(tarjan_low[v], tarjan_index[w]);
      }
    }

    if (tarjan_low[v] == tarjan_index[v]) {
      std::vector<std::size_t> comp;
      for (;;) {
        const std::size_t w = tarjan_stack.back();
        tarjan_stack.pop_back();
        on_stack[w] = false;
        comp.push_back(w);
        if (w == v) {
          break;
        }
      }
      sccs.push_back(std::move(comp));
    }
  };

  for (std::size_t i = 0U; i < units.size(); ++i) {
    if (units[i].ok && tarjan_index[i] == k_unvisited) {
      strongconnect(strongconnect, i);
    }
  }

  auto union_callee_masks = [](AotContextSummary& dst, const AotContextSummary& src) noexcept {
    dst.reads_all = dst.reads_all || src.reads_all;
    dst.clobbers_all = dst.clobbers_all || src.clobbers_all;
    dst.gpr_read_mask |= src.gpr_read_mask;
    dst.gpr_write_mask |= src.gpr_write_mask;
    dst.fpr_read_mask |= src.fpr_read_mask;
    dst.fpr_write_mask |= src.fpr_write_mask;
    dst.vr_read_mask[0] |= src.vr_read_mask[0];
    dst.vr_read_mask[1] |= src.vr_read_mask[1];
    dst.vr_write_mask[0] |= src.vr_write_mask[0];
    dst.vr_write_mask[1] |= src.vr_write_mask[1];
    dst.cr_read_mask |= src.cr_read_mask;
    dst.cr_write_mask |= src.cr_write_mask;
    dst.lr_read = dst.lr_read || src.lr_read;
    dst.lr_write = dst.lr_write || src.lr_write;
    dst.ctr_read = dst.ctr_read || src.ctr_read;
    dst.ctr_write = dst.ctr_write || src.ctr_write;
    dst.xer_read = dst.xer_read || src.xer_read;
    dst.xer_write = dst.xer_write || src.xer_write;
  };

  auto summary_masks_equal = [](const AotContextSummary& a, const AotContextSummary& b) noexcept {
    return a.reads_all == b.reads_all && a.clobbers_all == b.clobbers_all &&
           a.gpr_read_mask == b.gpr_read_mask && a.gpr_write_mask == b.gpr_write_mask &&
           a.fpr_read_mask == b.fpr_read_mask && a.fpr_write_mask == b.fpr_write_mask &&
           a.vr_read_mask == b.vr_read_mask && a.vr_write_mask == b.vr_write_mask &&
           a.cr_read_mask == b.cr_read_mask && a.cr_write_mask == b.cr_write_mask &&
           a.lr_read == b.lr_read && a.lr_write == b.lr_write && a.ctr_read == b.ctr_read &&
           a.ctr_write == b.ctr_write && a.xer_read == b.xer_read && a.xer_write == b.xer_write;
  };

  // 3. Process each SCC in bottom-up topological order (all external callees are ALREADY finalized
  //    and emitted with exact host_q/d_clobber_mask!).
  for (const auto& comp : sccs) {
    std::unordered_set<std::uint32_t> comp_addrs;
    comp_addrs.reserve(comp.size());
    for (const std::size_t idx : comp) {
      comp_addrs.insert(units[idx].guest_addr);
    }

    bool has_self_edge = false;
    if (comp.size() == 1U) {
      const auto& u = units[comp[0U]];
      has_self_edge = std::ranges::find(u.local_info.direct_callees, u.guest_addr) !=
                      u.local_info.direct_callees.end();
    }
    const bool is_cyclic = (comp.size() > 1U) || has_self_edge;

    // 3a. Determine SCC-wide SP/LR preservation and initialize each member with local + external
    //     callees (strictly monotone base state).
    bool scc_preserves_sp_and_lr = true;
    for (const std::size_t idx : comp) {
      const auto& u = units[idx];
      AotContextSummary base = u.local_info.local;
      base.host_q_clobber_mask = 0xFFFFFFFFU;
      base.host_d_clobber_mask = 0xFFFFFFFFU;
      if (!u.local_info.preserves_sp || !u.local_info.preserves_lr || base.clobbers_all) {
        scc_preserves_sp_and_lr = false;
      }
      for (const std::uint32_t callee : u.local_info.direct_callees) {
        if (comp_addrs.contains(callee)) {
          continue;
        }
        const auto it = batch.summaries.find(callee);
        if (it == batch.summaries.end()) {
          base.reads_all = true;
          base.clobbers_all = true;
          scc_preserves_sp_and_lr = false;
          continue;
        }
        const AotContextSummary& cs = it->second;
        if (cs.clobbers_all || cs.may_dynamic_blr || (cs.gpr_write_mask & (1U << 1U)) != 0U) {
          scc_preserves_sp_and_lr = false;
        }
        union_callee_masks(base, cs);
      }
      batch.summaries.insert_or_assign(u.guest_addr, base);
    }

    // 3b. Strictly monotone union fixed-point across internal SCC edges (converges in <= |comp|
    //     passes with zero oscillation!).
    if (comp.size() > 1U) {
      bool changed = true;
      for (std::size_t iter = 0U; changed && iter <= comp.size(); ++iter) {
        changed = false;
        for (const std::size_t idx : comp) {
          const auto& u = units[idx];
          AotContextSummary next = batch.summaries.at(u.guest_addr);
          for (const std::uint32_t callee : u.local_info.direct_callees) {
            if (callee == u.guest_addr || !comp_addrs.contains(callee)) {
              continue;
            }
            union_callee_masks(next, batch.summaries.at(callee));
          }
          auto& cur = batch.summaries.at(u.guest_addr);
          if (!summary_masks_equal(cur, next)) {
            cur = next;
            changed = true;
          }
        }
      }
    }

    // 3c. Snapshot pre-cleared converged read masks inside this SCC so callee pre-overwrite read
    //     checks (`S7-CPU-02`) are never affected by iteration order across SCC members.
    std::unordered_map<std::uint32_t, AotContextSummary> scc_pre_clear;
    scc_pre_clear.reserve(comp.size());
    for (const std::size_t idx : comp) {
      const std::uint32_t addr = units[idx].guest_addr;
      scc_pre_clear.emplace(addr, batch.summaries.at(addr));
    }

    for (const std::size_t idx : comp) {
      const auto& u = units[idx];
      auto& cur = batch.summaries.at(u.guest_addr);
      cur.may_dynamic_blr = !scc_preserves_sp_and_lr || cur.clobbers_all;
      if (!cur.clobbers_all && scc_preserves_sp_and_lr && !cur.may_dynamic_blr) {
        std::uint32_t callee_pre_gpr_reads = 0U;
        std::uint32_t callee_pre_vr_reads = 0U;
        for (const std::uint32_t callee : u.local_info.direct_callees) {
          if (callee == u.guest_addr) {
            continue;
          }
          const AotContextSummary* cs = nullptr;
          if (const auto sc_it = scc_pre_clear.find(callee); sc_it != scc_pre_clear.end()) {
            cs = &sc_it->second;
          } else if (const auto b_it = batch.summaries.find(callee);
                     b_it != batch.summaries.end()) {
            cs = &b_it->second;
          }
          if (cs == nullptr) {
            continue;
          }
          if (const auto it = u.local_info.callee_pre_overwrite_gpr_mask.find(callee);
              it != u.local_info.callee_pre_overwrite_gpr_mask.end()) {
            callee_pre_gpr_reads |= cs->reads_all ? it->second : (cs->gpr_read_mask & it->second);
          }
          if (const auto it = u.local_info.callee_pre_overwrite_vr_mask.find(callee);
              it != u.local_info.callee_pre_overwrite_vr_mask.end()) {
            callee_pre_vr_reads |=
                cs->reads_all ? it->second
                              : (static_cast<std::uint32_t>(cs->vr_read_mask[0]) & it->second);
          }
        }
        cur.gpr_read_mask &= ~(u.local_info.spill_only_read_gpr_mask & ~callee_pre_gpr_reads);
        cur.gpr_write_mask &= ~u.local_info.preserved_gpr_nv_mask;
        cur.vr_read_mask[0] &= ~static_cast<std::uint64_t>(u.local_info.spill_only_read_vr_mask &
                                                           ~callee_pre_vr_reads);
        cur.vr_write_mask[0] &= ~static_cast<std::uint64_t>(u.local_info.preserved_vr_nv_mask);
        cur.gpr_write_mask &= ~(1U << 1U);
      }
      // Keep host NEON clobber masks maximally conservative until emission completes.
      cur.host_q_clobber_mask = 0xFFFFFFFFU;
      cur.host_d_clobber_mask = 0xFFFFFFFFU;
    }

    // 3d. Emit all members of this SCC. For cyclic SCCs, defer publishing host_q/d_clobber_mask
    //     until every member of the cycle has been emitted so cycle peers never see partial masks.
    std::uint32_t scc_q_union = 0U;
    std::uint32_t scc_d_union = 0U;
    for (const std::size_t idx : comp) {
      auto& u = units[idx];
      std::uint32_t q_clobber = 0xFFFFFFFFU;
      std::uint32_t d_clobber = 0xFFFFFFFFU;
      batch.results[idx] =
          EmitOptimizedHirModule(u.builder->Module(), u.guest_addr, u.guest_size, features_,
                                 options_, base_opts, functions[idx].indirect_sites,
                                 &batch.summaries, u.stats, u.t_start, &q_clobber, &d_clobber);
      if (batch.results[idx].ok) {
        if (!is_cyclic) {
          auto& sum = batch.summaries[u.guest_addr];
          sum.host_q_clobber_mask = q_clobber;
          sum.host_d_clobber_mask = d_clobber;
        } else {
          scc_q_union |= q_clobber;
          scc_d_union |= d_clobber;
        }
      } else {
        batch.summaries[u.guest_addr] = AotContextSummary{};
        scc_q_union = 0xFFFFFFFFU;
        scc_d_union = 0xFFFFFFFFU;
      }
    }
    if (is_cyclic) {
      for (const std::size_t idx : comp) {
        if (batch.results[idx].ok) {
          auto& sum = batch.summaries[units[idx].guest_addr];
          sum.host_q_clobber_mask = scc_q_union;
          sum.host_d_clobber_mask = scc_d_union;
        }
      }
    }
  }

  return batch;
}

AotCompileResult AotCompiler::CompileInstructionSlice(
    std::span<const std::uint32_t> instructions, std::uint32_t base_pc,
    std::span<const ObservedIndirectSite> indirect_sites) const {
  hir::HIRBuilder builder;
  ppc::PpcFrontendOptions fe_opts{};
  fe_opts.optimize = false;
  fe_opts.validate_hir = options_.validate_hir;

  const ppc::PpcTranslateResult tr =
      ppc::PpcFrontend::TranslateInstructionSlice(instructions, base_pc, builder, fe_opts);
  if (!tr.ok) {
    AotCompileResult failed{};
    failed.error = "PpcFrontend::TranslateInstructionSlice failed: " + tr.error;
    return failed;
  }

  const auto guest_size = static_cast<std::uint32_t>(instructions.size() * sizeof(std::uint32_t));
  return CompileHIR(builder.Module(), base_pc, guest_size, indirect_sites);
}

}  // namespace xello::cpu::aot
