// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/aot/aot_compiler.h"

#include "xello/base/bit_ops.h"
#include "xello/base/logging.h"
#include "xello/cpu/a64/a64_emitter.h"
#include "xello/cpu/a64/a64_reservation.h"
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

struct NoProtectAllocator final : public Allocator {
  [[nodiscard]] bool useProtect() const override { return false; }
};

NoProtectAllocator g_aot_no_protect_allocator;

[[nodiscard]] std::uint64_t ComputeCodeHash(std::uint32_t guest_addr,
                                            std::span<const std::uint32_t> words) noexcept {
  const std::uint32_t h1 = memory::DirtyTracker::HashBytes(
      words.data(), words.size() * sizeof(std::uint32_t), guest_addr);
  const std::uint32_t h2 = memory::DirtyTracker::HashBytes(
      words.data(), words.size() * sizeof(std::uint32_t), guest_addr ^ 0x9E3779B9U);
  return (static_cast<std::uint64_t>(h1) << 32U) | static_cast<std::uint64_t>(h2);
}

[[nodiscard]] std::uint32_t RegBit(const Reg& reg) noexcept {
  const std::uint32_t idx = reg.getIdx();
  return idx < 32U ? (1U << idx) : 0U;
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
  auto path_is_clean = [&](const hir::HIRBlock* dom, const hir::HIRBlock* target, std::uint32_t off,
                           std::uint32_t sz) -> bool {
    std::vector<bool> visited(num_blocks, false);
    std::queue<const hir::HIRBlock*> q;
    for (const hir::HIREdge* e = target->incoming_edge_head; e != nullptr; e = e->dst_next) {
      if (e->src != nullptr && e->src != dom && !visited[e->src->ordinal]) {
        visited[e->src->ordinal] = true;
        q.push(e->src);
      }
    }
    while (!q.empty()) {
      const hir::HIRBlock* cur = q.front();
      q.pop();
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
        if (e->src != nullptr && e->src != dom && !visited[e->src->ordinal]) {
          visited[e->src->ordinal] = true;
          q.push(e->src);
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

  // Assign NEON vector/FP registers: v8..v15 first, plus v16..v23 (leaves v0..v7 & v24..v31 = 16
  // full NEON registers for SSA temporaries and 2-reg TBL pairs!).
  constexpr std::array<std::uint8_t, 16> k_vec_pool = {
      8U, 9U, 10U, 11U, 12U, 13U, 14U, 15U, 16U, 17U, 18U, 19U, 20U, 21U, 22U, 23U,
  };
  for (std::size_t i = 0U; i < valid_vecs.size() && i < k_vec_pool.size(); ++i) {
    const std::uint8_t reg = k_vec_pool[i];
    const auto& c = valid_vecs[i];
    plan.offset_to_slot[c.offset] = plan.slots.size();
    plan.slots.push_back(PromotedSlot{
        .offset = c.offset,
        .type = c.type,
        .reg_class = hir::RegClass::kVec,
        .host_reg = reg,
        .ever_read = c.ever_read,
        .ever_written = c.ever_written,
        .score = c.score,
    });
    plan.promoted_vec_mask |= (1U << reg);
  }

  return plan;
}

// ============================================================================
// Tier-2 Relocatable Optimizing ARM64 Emitter
// ============================================================================

[[nodiscard]] bool InstrNeedsHelperSave(const hir::HIRInstr* instr) noexcept {
  switch (instr->opcode) {
    case hir::Opcode::kCall:
    case hir::Opcode::kCallIndirect:
    case hir::Opcode::kCallExtern:
    case hir::Opcode::kLoad:
    case hir::Opcode::kStore:
    case hir::Opcode::kLoadAcquireReserve:
    case hir::Opcode::kStoreReleaseConditional:
    case hir::Opcode::kLoadClock:
    case hir::Opcode::kVecLog2:
    case hir::Opcode::kVecExp2:
    case hir::Opcode::kVecPack:
    case hir::Opcode::kVecUnpack:
    case hir::Opcode::kVecShiftLeft:
    case hir::Opcode::kVecShiftRight:
    case hir::Opcode::kVecShiftArithRight:
    case hir::Opcode::kTrap:
    case hir::Opcode::kDebugBreak:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] Cond IntCompareToCond(hir::Opcode op) noexcept {
  switch (op) {
    case hir::Opcode::kCompareEq:
      return EQ;
    case hir::Opcode::kCompareNe:
      return NE;
    case hir::Opcode::kCompareSlt:
      return LT;
    case hir::Opcode::kCompareSle:
      return LE;
    case hir::Opcode::kCompareSgt:
      return GT;
    case hir::Opcode::kCompareSge:
      return GE;
    case hir::Opcode::kCompareUlt:
      return LO;
    case hir::Opcode::kCompareUle:
      return LS;
    case hir::Opcode::kCompareUgt:
      return HI;
    case hir::Opcode::kCompareUge:
      return HS;
    default:
      return EQ;
  }
}

[[nodiscard]] Cond FpCompareToCond(hir::Opcode op) noexcept {
  switch (op) {
    case hir::Opcode::kFpCompareEq:
      return EQ;
    case hir::Opcode::kFpCompareLt:
      return MI;
    case hir::Opcode::kFpCompareLe:
      return LS;
    case hir::Opcode::kFpCompareGt:
      return GT;
    case hir::Opcode::kFpCompareGe:
      return GE;
    case hir::Opcode::kFpCompareUnordered:
      return VS;
    default:
      return EQ;
  }
}

[[nodiscard]] bool IsSignedCompare(hir::Opcode op) noexcept {
  return op == hir::Opcode::kCompareSlt || op == hir::Opcode::kCompareSle ||
         op == hir::Opcode::kCompareSgt || op == hir::Opcode::kCompareSge;
}

class AotRelocatableEmitter {
 public:
  AotRelocatableEmitter(const a64::A64CpuFeatures& features, const AotCompileOptions& options,
                        const PromotionPlan& promotion,
                        std::span<const ObservedIndirectSite> indirect_sites)
      : features_(features), options_(options), promotion_(promotion) {
    for (const auto& site : indirect_sites) {
      if (!site.targets.empty()) {
        indirect_targets_by_pc_[site.site_addr] = site.targets;
      }
    }
    ResetScratchBuffer(256U * 1024U);
  }

  struct Output {
    bool ok = false;
    std::vector<std::uint32_t> words;
    std::vector<AotRelocation> relocations;
    std::string error;
  };

  [[nodiscard]] Output EmitModule(const hir::HIRModule& module) {
    Output out{};
    if (module.EntryBlock() == nullptr) {
      out.error = "HIRModule has no entry block";
      return out;
    }

    AnalyzeFrame(module);

    constexpr std::size_t k_max_scratch = 32ULL * 1024ULL * 1024ULL;
    constexpr std::size_t k_long_branch_threshold = 512ULL * 1024ULL;
    constexpr std::size_t k_long_tbz_branch_threshold = 24ULL * 1024ULL;
    const std::size_t raw_est_bytes = (module.InstructionCount() + 32U) * 128U;
    std::size_t est_bytes =
        std::min<std::size_t>(k_max_scratch, std::max<std::size_t>(64U * 1024U, raw_est_bytes));
    use_long_branches_ = raw_est_bytes >= k_long_branch_threshold;
    use_long_tbz_branches_ = use_long_branches_ || (raw_est_bytes >= k_long_tbz_branch_threshold);

    for (;;) {
      try {
        ResetScratchBuffer(est_bytes);
        relocations_.clear();
        block_labels_.clear();
        vmx_entry_stub_labels_.clear();
        for (const hir::HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
          block_labels_.try_emplace(b);
        }
        for (const hir::HIRBlock* hdr : fpcr_plan_.vmx_stub_headers) {
          vmx_entry_stub_labels_.try_emplace(hdr);
        }
        epilogue_label_ = Label{};
        fpcr_mode_ = a64::FpcrMode::kScalar;

        EmitPrologue();

        for (const hir::HIRBlock* block = module.EntryBlock(); block != nullptr;
             block = block->next) {
          current_block_ = block;
          if (!module_has_vmx_fp_) {
            fpcr_mode_ = a64::FpcrMode::kScalar;
          } else {
            if (block == module.EntryBlock() && fpcr_plan_.pre_switch_function_entry_to_vmx) {
              EnsureFpcrMode(a64::FpcrMode::kVmx);
            }
            const auto mode_it = fpcr_plan_.block_entry_mode.find(block);
            fpcr_mode_ = (mode_it != fpcr_plan_.block_entry_mode.end()) ? mode_it->second
                                                                        : a64::FpcrMode::kUnknown;
          }

          PrepareBlockPromotedAliases(block);
          cg_->L(block_labels_[block]);
          for (const hir::HIRInstr* instr = block->instr_head; instr != nullptr;
               instr = instr->next) {
            if (fused_compare_instrs_.contains(instr) || fused_elided_instrs_.contains(instr)) {
              continue;
            }
            if (!EmitInstr(instr)) {
              current_block_ = nullptr;
              out.error = "AotEmitter unsupported HIR opcode '" +
                          std::string(hir::OpcodeName(instr->opcode)) + "'";
              return out;
            }
          }
          if (module_has_vmx_fp_ &&
              fpcr_plan_.pre_switch_fallthrough_blocks_to_vmx.contains(block)) {
            EnsureFpcrMode(a64::FpcrMode::kVmx);
          }
        }

        current_block_ = nullptr;
        EmitEpilogue();
        for (const hir::HIRBlock* hdr : fpcr_plan_.vmx_stub_headers) {
          cg_->L(vmx_entry_stub_labels_[hdr]);
          EmitSyncVmxFpcr();
          cg_->b(block_labels_[hdr]);
        }
        cg_->ready();

        assert((cg_->getSize() % sizeof(std::uint32_t)) == 0U);
        const std::size_t word_count = cg_->getSize() / sizeof(std::uint32_t);
        const auto* raw = reinterpret_cast<const std::uint32_t*>(cg_->getCode());
        out.words.assign(raw, raw + word_count);
        out.relocations = relocations_;
        out.ok = true;
        return out;
      } catch (const Error& err) {
        current_block_ = nullptr;
        const int code = static_cast<int>(err);
        const std::size_t cap = code_buffer_.size() * sizeof(std::uint32_t);
        if (code == ERR_CODE_IS_TOO_BIG && cap < k_max_scratch) {
          est_bytes = std::min<std::size_t>(std::max(est_bytes, cap) * 2U, k_max_scratch);
          continue;
        }
        if (code == ERR_LABEL_IS_TOO_FAR) {
          if (!use_long_tbz_branches_) {
            use_long_tbz_branches_ = true;
            continue;
          }
          if (!use_long_branches_) {
            use_long_branches_ = true;
            continue;
          }
        }
        out.error = std::string("xbyak_aarch64 error: ") + err.what();
        return out;
      }
    }
  }

 private:
  static XReg XRegFor(std::uint32_t idx) noexcept {
    assert(idx != a64::reg_idx_forbidden_x18 && "x18 is forbidden");
    return XReg(idx);
  }
  static WReg WRegFor(std::uint32_t idx) noexcept {
    assert(idx != a64::reg_idx_forbidden_x18 && "x18 is forbidden");
    return WReg(idx);
  }
  static VReg VRegFor(std::uint32_t idx) noexcept { return VReg(idx); }
  static SReg SRegFor(std::uint32_t idx) noexcept { return SReg(idx); }
  static DReg DRegFor(std::uint32_t idx) noexcept { return DReg(idx); }
  static QReg QRegFor(std::uint32_t idx) noexcept { return QReg(idx); }

  void ResetScratchBuffer(std::size_t min_bytes) {
    const std::size_t aligned = base::AlignUp(min_bytes, std::size_t{4096});
    const std::size_t words = aligned / sizeof(std::uint32_t);
    if (code_buffer_.size() < words || cg_ == nullptr) {
      code_buffer_.resize(words);
      cg_ = std::make_unique<CodeGenerator>(code_buffer_.size() * sizeof(std::uint32_t),
                                            code_buffer_.data(), &g_aot_no_protect_allocator);
    } else {
      cg_->reset();
    }
  }

  // ---- Relocatable instruction emitters (ZERO raw ASLR pointers!) ----
  void EmitRelocMov64(std::uint8_t reg_idx, AotRelocKind kind, std::uint64_t target) {
    assert(reg_idx < 31U && reg_idx != a64::reg_idx_forbidden_x18);
    const auto word_offset = static_cast<std::uint32_t>(cg_->getSize() / sizeof(std::uint32_t));
    relocations_.push_back(AotRelocation{
        .code_word_offset = word_offset,
        .kind = kind,
        .reg_index = reg_idx,
        .reserved = 0U,
        .target = target,
    });
    const std::uint32_t rd = static_cast<std::uint32_t>(reg_idx) & 0x1FU;
    cg_->dd(0xD2800000U | rd);  // MOVZ Xd, #0, LSL #0
    cg_->dd(0xF2A00000U | rd);  // MOVK Xd, #0, LSL #16
    cg_->dd(0xF2C00000U | rd);  // MOVK Xd, #0, LSL #32
    cg_->dd(0xF2E00000U | rd);  // MOVK Xd, #0, LSL #48
  }

  void EmitRelocDirectCall(std::uint32_t target_guest_addr) {
    const auto word_offset = static_cast<std::uint32_t>(cg_->getSize() / sizeof(std::uint32_t));
    relocations_.push_back(AotRelocation{
        .code_word_offset = word_offset,
        .kind = AotRelocKind::kRelocDirectAotTarget,
        .reg_index = 0U,  // BL
        .reserved = 0U,
        .target = target_guest_addr,
    });
    cg_->dd(0x94000000U);  // Placeholder BL #0
  }

  void EmitRelocDirectTailJump(std::uint32_t target_guest_addr) {
    const auto word_offset = static_cast<std::uint32_t>(cg_->getSize() / sizeof(std::uint32_t));
    relocations_.push_back(AotRelocation{
        .code_word_offset = word_offset,
        .kind = AotRelocKind::kRelocDirectAotTarget,
        .reg_index = 1U,  // B (tail branch)
        .reserved = 0U,
        .target = target_guest_addr,
    });
    cg_->dd(0x14000000U);  // Placeholder B #0
  }

  // ---- Verified Apple Silicon ISA helpers ----
  void EmitBtiJc() { cg_->dd(0xD50324DFU); }
  void EmitDcZva(const XReg& rt) {
    assert(rt.getIdx() != a64::reg_idx_forbidden_x18);
    cg_->dd(0xD50B7420U | (rt.getIdx() & 0x1FU));
  }
  void EmitFrint32z(const SReg& rd, const SReg& rn) {
    cg_->dd(0x1E284000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
  }
  void EmitFrint32z(const DReg& rd, const DReg& rn) {
    cg_->dd(0x1E684000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
  }
  void EmitFrint32x(const SReg& rd, const SReg& rn) {
    cg_->dd(0x1E28C000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
  }
  void EmitFrint32x(const DReg& rd, const DReg& rn) {
    cg_->dd(0x1E68C000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
  }
  void EmitFrint64z(const SReg& rd, const SReg& rn) {
    cg_->dd(0x1E294000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
  }
  void EmitFrint64z(const DReg& rd, const DReg& rn) {
    cg_->dd(0x1E694000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
  }
  void EmitFrint64x(const SReg& rd, const SReg& rn) {
    cg_->dd(0x1E29C000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
  }
  void EmitFrint64x(const DReg& rd, const DReg& rn) {
    cg_->dd(0x1E69C000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
  }
  void EmitCsscCnt(const WReg& rd, const WReg& rn) {
    cg_->dd(0x5AC01C00U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
  }
  void EmitCsscCnt(const XReg& rd, const XReg& rn) {
    cg_->dd(0xDAC01C00U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
  }
  void EmitCsscAbs(const WReg& rd, const WReg& rn) {
    cg_->dd(0x5AC02000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
  }
  void EmitCsscAbs(const XReg& rd, const XReg& rn) {
    assert(rd.getIdx() != a64::reg_idx_forbidden_x18 && rn.getIdx() != a64::reg_idx_forbidden_x18);
    cg_->dd(0xDAC02000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
  }
  void EmitCsscSmax(const WReg& rd, const WReg& rn, const WReg& rm) {
    assert(rd.getIdx() != a64::reg_idx_forbidden_x18 && rn.getIdx() != a64::reg_idx_forbidden_x18 &&
           rm.getIdx() != a64::reg_idx_forbidden_x18);
    cg_->dd(0x1AC06000U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
            (rd.getIdx() & 0x1FU));
  }
  void EmitCsscSmax(const XReg& rd, const XReg& rn, const XReg& rm) {
    assert(rd.getIdx() != a64::reg_idx_forbidden_x18 && rn.getIdx() != a64::reg_idx_forbidden_x18 &&
           rm.getIdx() != a64::reg_idx_forbidden_x18);
    cg_->dd(0x9AC06000U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
            (rd.getIdx() & 0x1FU));
  }
  void EmitCsscUmax(const WReg& rd, const WReg& rn, const WReg& rm) {
    assert(rd.getIdx() != a64::reg_idx_forbidden_x18 && rn.getIdx() != a64::reg_idx_forbidden_x18 &&
           rm.getIdx() != a64::reg_idx_forbidden_x18);
    cg_->dd(0x1AC06400U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
            (rd.getIdx() & 0x1FU));
  }
  void EmitCsscUmax(const XReg& rd, const XReg& rn, const XReg& rm) {
    assert(rd.getIdx() != a64::reg_idx_forbidden_x18 && rn.getIdx() != a64::reg_idx_forbidden_x18 &&
           rm.getIdx() != a64::reg_idx_forbidden_x18);
    cg_->dd(0x9AC06400U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
            (rd.getIdx() & 0x1FU));
  }
  void EmitCsscSmin(const WReg& rd, const WReg& rn, const WReg& rm) {
    assert(rd.getIdx() != a64::reg_idx_forbidden_x18 && rn.getIdx() != a64::reg_idx_forbidden_x18 &&
           rm.getIdx() != a64::reg_idx_forbidden_x18);
    cg_->dd(0x1AC06800U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
            (rd.getIdx() & 0x1FU));
  }
  void EmitCsscSmin(const XReg& rd, const XReg& rn, const XReg& rm) {
    assert(rd.getIdx() != a64::reg_idx_forbidden_x18 && rn.getIdx() != a64::reg_idx_forbidden_x18 &&
           rm.getIdx() != a64::reg_idx_forbidden_x18);
    cg_->dd(0x9AC06800U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
            (rd.getIdx() & 0x1FU));
  }
  void EmitCsscUmin(const WReg& rd, const WReg& rn, const WReg& rm) {
    assert(rd.getIdx() != a64::reg_idx_forbidden_x18 && rn.getIdx() != a64::reg_idx_forbidden_x18 &&
           rm.getIdx() != a64::reg_idx_forbidden_x18);
    cg_->dd(0x1AC06C00U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
            (rd.getIdx() & 0x1FU));
  }
  void EmitCsscUmin(const XReg& rd, const XReg& rn, const XReg& rm) {
    assert(rd.getIdx() != a64::reg_idx_forbidden_x18 && rn.getIdx() != a64::reg_idx_forbidden_x18 &&
           rm.getIdx() != a64::reg_idx_forbidden_x18);
    cg_->dd(0x9AC06C00U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
            (rd.getIdx() & 0x1FU));
  }
  void EmitMrsFpsr(const XReg& rt) { cg_->dd(0xD53B4420U | (rt.getIdx() & 0x1FU)); }
  void EmitMsrFpsr(const XReg& rt) { cg_->dd(0xD51B4420U | (rt.getIdx() & 0x1FU)); }
  void EmitMrsFpcr(const XReg& rt) {
    assert(rt.getIdx() != a64::reg_idx_forbidden_x18);
    cg_->dd(0xD53B4400U | (rt.getIdx() & 0x1FU));
  }
  void EmitMsrFpcr(const XReg& rt) {
    assert(rt.getIdx() != a64::reg_idx_forbidden_x18);
    cg_->dd(0xD51B4400U | (rt.getIdx() & 0x1FU));
  }

  // ---- Lazy Scalar <-> VMX128 FPCR mode tracking (BUG-05) ----
  void EmitSyncScalarFpcr() {
    CodeGenerator& cg = *cg_;
    Label non_default_fpscr;
    Label apply_fpcr;
    Label done;

    EmitMrsFpcr(cg.x16);
    cg.ldr(cg.w17, ptr(cg.x19, static_cast<std::uint32_t>(ppc::OffsetOfFpscr())));
    cg.tst(cg.w17, 7U);
    cg.b(NE, non_default_fpscr);

    cg.and_(cg.x17, cg.x16, ~0x03C00000ULL);
    cg.and_(cg.x17, cg.x17, ~0x00000003ULL);
    cg.orr(cg.x17, cg.x17, 0x02000000ULL);
    cg.b(apply_fpcr);

    cg.L(non_default_fpscr);
    cg.eor(cg.w16, cg.w17, cg.w17, LSR, 1U);
    cg.and_(cg.w16, cg.w16, 1U);
    cg.bfi(cg.w16, cg.w17, 1U, 1U);
    cg.lsr(cg.w17, cg.w17, 2U);
    cg.bfi(cg.w16, cg.w17, 2U, 1U);
    cg.lsl(cg.x16, cg.x16, 22U);
    cg.orr(cg.x16, cg.x16, 0x02000000ULL);

    EmitMrsFpcr(cg.x17);
    cg.and_(cg.x17, cg.x17, ~0x03C00000ULL);
    cg.and_(cg.x17, cg.x17, ~0x00000003ULL);
    cg.orr(cg.x17, cg.x17, cg.x16);
    EmitMrsFpcr(cg.x16);

    cg.L(apply_fpcr);
    cg.cmp(cg.x16, cg.x17);
    cg.b(EQ, done);
    EmitMsrFpcr(cg.x17);
    cg.L(done);
  }

  void EmitSyncVmxFpcr() {
    CodeGenerator& cg = *cg_;
    Label java_mode;
    Label apply_fpcr;
    Label done;

    EmitMrsFpcr(cg.x16);
    cg.ldr(cg.w17, ptr(cg.x19, static_cast<std::uint32_t>(ppc::OffsetOfVscr())));
    cg.tbz(cg.w17, 16U, java_mode);

    cg.and_(cg.x17, cg.x16, ~0x03C00000ULL);
    cg.orr(cg.x17, cg.x17, 0x03000000ULL);
    if (features_.feat_afp) {
      cg.orr(cg.x17, cg.x17, 0x00000003ULL);
    } else {
      cg.and_(cg.x17, cg.x17, ~0x00000003ULL);
    }
    cg.b(apply_fpcr);

    cg.L(java_mode);
    cg.and_(cg.x17, cg.x16, ~0x03C00000ULL);
    cg.and_(cg.x17, cg.x17, ~0x00000003ULL);
    cg.orr(cg.x17, cg.x17, 0x02000000ULL);
    if (features_.feat_afp && features_.feat_rpres) {
      // Keep FZ=0, FIZ=0 (exact subnormals in Java mode) while enabling AH(1)=1 so
      // FEAT_RPRES 12-bit FRECPE/FRSQRTE precision holds in both NJ=1 and NJ=0 modes.
      cg.orr(cg.x17, cg.x17, 0x00000002ULL);
    }

    cg.L(apply_fpcr);
    cg.cmp(cg.x16, cg.x17);
    cg.b(EQ, done);
    EmitMsrFpcr(cg.x17);
    cg.L(done);
  }

  void EnsureFpcrMode(a64::FpcrMode required) {
    if (required == a64::FpcrMode::kUnknown || fpcr_mode_ == required) {
      return;
    }
    if (required == a64::FpcrMode::kScalar) {
      EmitSyncScalarFpcr();
    } else {
      EmitSyncVmxFpcr();
    }
    fpcr_mode_ = required;
  }

  void OnContextStoreFpcrCheck(std::uint32_t offset) noexcept {
    if (offset == static_cast<std::uint32_t>(ppc::OffsetOfVscr())) {
      if (fpcr_mode_ == a64::FpcrMode::kVmx) {
        fpcr_mode_ = a64::FpcrMode::kUnknown;
      }
    } else if (offset == static_cast<std::uint32_t>(ppc::OffsetOfFpscr())) {
      if (fpcr_mode_ == a64::FpcrMode::kScalar) {
        fpcr_mode_ = a64::FpcrMode::kUnknown;
      }
    }
  }

  // ---- Stack, immediate, and operand helpers ----
  void EmitLoadImm64(const XReg& dst, std::uint64_t imm) {
    assert(dst.getIdx() != a64::reg_idx_forbidden_x18);
    cg_->mov_imm(dst, imm);
  }
  void EmitLoadImm32(const WReg& dst, std::uint32_t imm) {
    assert(dst.getIdx() != a64::reg_idx_forbidden_x18);
    cg_->mov_imm(dst, imm);
  }
  void EmitAddSpOffsetSafe(const XReg& dst, std::int32_t sp_offset) {
    assert(sp_offset >= 0);
    assert(dst.getIdx() < 31U && dst.getIdx() != a64::reg_idx_forbidden_x18);
    if (sp_offset == 0) {
      cg_->mov(dst, cg_->sp);
    } else if (sp_offset <= 4095) {
      cg_->add(dst, cg_->sp, static_cast<std::uint32_t>(sp_offset));
    } else {
      EmitLoadImm64(dst, static_cast<std::uint64_t>(sp_offset));
      cg_->add(dst, cg_->sp, dst, UXTX);
    }
  }
  void EmitLoadStack64(const XReg& dst, std::int32_t sp_offset) {
    assert(dst.getIdx() < 31U && dst.getIdx() != a64::reg_idx_forbidden_x18);
    if (sp_offset <= 32760) {
      cg_->ldr(dst, ptr(cg_->sp, static_cast<std::uint32_t>(sp_offset)));
    } else {
      // Use `dst` itself as the base register so neither x16 nor x17 is clobbered.
      EmitLoadImm64(dst, static_cast<std::uint64_t>(sp_offset));
      cg_->add(dst, cg_->sp, dst, UXTX);
      cg_->ldr(dst, ptr(dst));
    }
  }
  void EmitStoreStack64(const XReg& src, std::int32_t sp_offset) {
    if (sp_offset <= 32760) {
      cg_->str(src, ptr(cg_->sp, static_cast<std::uint32_t>(sp_offset)));
    } else {
      const XReg addr = (src.getIdx() == a64::reg_idx_scratch0) ? cg_->x17 : cg_->x16;
      EmitLoadImm64(addr, static_cast<std::uint64_t>(sp_offset));
      cg_->add(addr, cg_->sp, addr, UXTX);
      cg_->str(src, ptr(addr));
    }
  }
  void EmitLoadStack128(const QReg& dst, std::int32_t sp_offset) {
    if (sp_offset <= 65520) {
      cg_->ldr(dst, ptr(cg_->sp, static_cast<std::uint32_t>(sp_offset)));
    } else {
      EmitLoadImm64(cg_->x16, static_cast<std::uint64_t>(sp_offset));
      cg_->add(cg_->x16, cg_->sp, cg_->x16, UXTX);
      cg_->ldr(dst, ptr(cg_->x16));
    }
  }
  void EmitStoreStack128(const QReg& src, std::int32_t sp_offset) {
    if (sp_offset <= 65520) {
      cg_->str(src, ptr(cg_->sp, static_cast<std::uint32_t>(sp_offset)));
    } else {
      EmitLoadImm64(cg_->x16, static_cast<std::uint64_t>(sp_offset));
      cg_->add(cg_->x16, cg_->sp, cg_->x16, UXTX);
      cg_->str(src, ptr(cg_->x16));
    }
  }

  void EmitLoadVec128Const(const VReg& dst, const hir::Vec128& constant) {
    if (constant.IsZero()) {
      cg_->movi(dst.b16, 0U);
      return;
    }
    if (constant.IsAllOnes()) {
      cg_->movi(dst.b16, 0xFFU);
      return;
    }
    const auto bytes = constant.AsU8();
    bool same = true;
    for (std::size_t i = 1U; i < 16U; ++i) {
      if (bytes[i] != bytes[0]) {
        same = false;
        break;
      }
    }
    if (same) {
      cg_->movi(dst.b16, bytes[0]);
      return;
    }
    const auto u64 = constant.AsU64();
    EmitLoadImm64(cg_->x16, u64[0]);
    cg_->ins(dst.d[0], cg_->x16);
    if (u64[1] == u64[0]) {
      cg_->ins(dst.d[1], cg_->x16);
    } else {
      EmitLoadImm64(cg_->x16, u64[1]);
      cg_->ins(dst.d[1], cg_->x16);
    }
  }

  [[nodiscard]] std::int32_t SpillSlotOffset(std::int32_t slot) const noexcept {
    return spill_base_offset_ + (slot * 16);
  }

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

  void PrepareBlockPromotedAliases(const hir::HIRBlock* block) {
    direct_promoted_src_.clear();
    direct_promoted_dst_.clear();
    if (promotion_.slots.empty() || block == nullptr) {
      return;
    }

    // 1. Direct promoted-source forwarding: if a promoted kLoadContext(off)'s uses are all
    //    inside `block` and strictly before any kStoreContext(off) or context clobber, read
    //    the pinned promoted ARM64 register directly with ZERO mov instructions!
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
        if (const auto fit = fused_branch_to_compare_.find(cur);
            fit != fused_branch_to_compare_.end()) {
          fused_reads = uses_dst(fit->second);
        }
        if (const auto fit = fused_branch_to_extract_bit_.find(cur);
            fit != fused_branch_to_extract_bit_.end()) {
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

    // 2. Direct promoted-destination coalescing: if an instruction's sole use is the immediately
    //    following kStoreContext to a promoted slot, target the pinned promoted register directly!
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

  [[nodiscard]] XReg LoadGpr64(const hir::HIRValue* val, const XReg& scratch) {
    if (val->IsConstant()) {
      EmitLoadImm64(scratch, val->ConstantMaskedUint64());
      return scratch;
    }
    if (const auto it = direct_promoted_src_.find(val); it != direct_promoted_src_.end()) {
      return XRegFor(it->second);
    }
    if (val->assigned_reg.IsAllocated() && val->assigned_reg.reg_class == hir::RegClass::kGpr) {
      return XRegFor(val->assigned_reg.reg_index);
    }
    EmitLoadStack64(scratch, SpillSlotOffset(val->assigned_reg.spill_slot));
    return scratch;
  }

  [[nodiscard]] WReg LoadGpr32(const hir::HIRValue* val, const WReg& scratch) {
    if (val->IsConstant()) {
      EmitLoadImm32(scratch, static_cast<std::uint32_t>(val->ConstantMaskedUint64()));
      return scratch;
    }
    if (const auto it = direct_promoted_src_.find(val); it != direct_promoted_src_.end()) {
      return WRegFor(it->second);
    }
    if (val->assigned_reg.IsAllocated() && val->assigned_reg.reg_class == hir::RegClass::kGpr) {
      return WRegFor(val->assigned_reg.reg_index);
    }
    EmitLoadStack64(XRegFor(scratch.getIdx()), SpillSlotOffset(val->assigned_reg.spill_slot));
    return scratch;
  }

  [[nodiscard]] XReg DestGpr64(const hir::HIRValue* dest, const XReg& fallback) const noexcept {
    if (dest != nullptr) {
      if (const auto it = direct_promoted_dst_.find(dest); it != direct_promoted_dst_.end()) {
        return XRegFor(it->second);
      }
      if (dest->assigned_reg.IsAllocated() && dest->assigned_reg.reg_class == hir::RegClass::kGpr) {
        return XRegFor(dest->assigned_reg.reg_index);
      }
    }
    return fallback;
  }

  [[nodiscard]] WReg DestGpr32(const hir::HIRValue* dest, const WReg& fallback) const noexcept {
    if (dest != nullptr) {
      if (const auto it = direct_promoted_dst_.find(dest); it != direct_promoted_dst_.end()) {
        return WRegFor(it->second);
      }
      if (dest->assigned_reg.IsAllocated() && dest->assigned_reg.reg_class == hir::RegClass::kGpr) {
        return WRegFor(dest->assigned_reg.reg_index);
      }
    }
    return fallback;
  }

  void CommitGpr(const hir::HIRValue* dest, const XReg& reg) {
    if (dest == nullptr) {
      return;
    }
    if (const auto it = direct_promoted_dst_.find(dest); it != direct_promoted_dst_.end()) {
      const XReg target = XRegFor(it->second);
      if (target.getIdx() != reg.getIdx()) {
        cg_->mov(target, reg);
      }
      return;
    }
    if (dest->assigned_reg.IsAllocated() && dest->assigned_reg.reg_class == hir::RegClass::kGpr) {
      const XReg target = XRegFor(dest->assigned_reg.reg_index);
      if (target.getIdx() != reg.getIdx()) {
        cg_->mov(target, reg);
      }
      return;
    }
    if (dest->assigned_reg.IsSpilled()) {
      EmitStoreStack64(reg, SpillSlotOffset(dest->assigned_reg.spill_slot));
    }
  }

  void CommitGpr32(const hir::HIRValue* dest, const WReg& reg) {
    if (dest == nullptr) {
      return;
    }
    if (const auto it = direct_promoted_dst_.find(dest); it != direct_promoted_dst_.end()) {
      const WReg target = WRegFor(it->second);
      if (target.getIdx() != reg.getIdx()) {
        cg_->mov(target, reg);
      }
      return;
    }
    if (dest->assigned_reg.IsAllocated() && dest->assigned_reg.reg_class == hir::RegClass::kGpr) {
      const WReg target = WRegFor(dest->assigned_reg.reg_index);
      if (target.getIdx() != reg.getIdx()) {
        cg_->mov(target, reg);
      }
      return;
    }
    if (dest->assigned_reg.IsSpilled()) {
      EmitStoreStack64(XRegFor(reg.getIdx()), SpillSlotOffset(dest->assigned_reg.spill_slot));
    }
  }

  [[nodiscard]] VReg LoadVec(const hir::HIRValue* val, const VReg& scratch) {
    if (val->IsConstant()) {
      if (val->type == hir::TypeName::kVec128) {
        EmitLoadVec128Const(scratch, val->ConstantVec128());
      } else if (val->type == hir::TypeName::kFloat32) {
        const std::uint32_t bits = val->ConstantUint32();
        if (bits == 0U) {
          cg_->fmov(SRegFor(scratch.getIdx()), cg_->wzr);
        } else {
          EmitLoadImm32(cg_->w16, bits);
          cg_->fmov(SRegFor(scratch.getIdx()), cg_->w16);
        }
      } else if (val->type == hir::TypeName::kFloat64) {
        const std::uint64_t bits = val->ConstantUint64();
        if (bits == 0ULL) {
          cg_->fmov(DRegFor(scratch.getIdx()), cg_->xzr);
        } else {
          EmitLoadImm64(cg_->x16, bits);
          cg_->fmov(DRegFor(scratch.getIdx()), cg_->x16);
        }
      }
      return scratch;
    }
    if (const auto it = direct_promoted_src_.find(val); it != direct_promoted_src_.end()) {
      return VRegFor(it->second);
    }
    if (val->assigned_reg.IsAllocated() && val->assigned_reg.reg_class == hir::RegClass::kVec) {
      return VRegFor(val->assigned_reg.reg_index);
    }
    EmitLoadStack128(QRegFor(scratch.getIdx()), SpillSlotOffset(val->assigned_reg.spill_slot));
    return scratch;
  }

  [[nodiscard]] VReg DestVec(const hir::HIRValue* dest, const VReg& fallback) const noexcept {
    if (dest != nullptr) {
      if (const auto it = direct_promoted_dst_.find(dest); it != direct_promoted_dst_.end()) {
        return VRegFor(it->second);
      }
      if (dest->assigned_reg.IsAllocated() && dest->assigned_reg.reg_class == hir::RegClass::kVec) {
        return VRegFor(dest->assigned_reg.reg_index);
      }
    }
    return fallback;
  }

  void CommitVec(const hir::HIRValue* dest, const VReg& reg) {
    if (dest == nullptr) {
      return;
    }
    if (const auto it = direct_promoted_dst_.find(dest); it != direct_promoted_dst_.end()) {
      const VReg target = VRegFor(it->second);
      if (target.getIdx() != reg.getIdx()) {
        if (dest->type == hir::TypeName::kFloat32) {
          cg_->fmov(SRegFor(target.getIdx()), SRegFor(reg.getIdx()));
        } else if (dest->type == hir::TypeName::kFloat64) {
          cg_->fmov(DRegFor(target.getIdx()), DRegFor(reg.getIdx()));
        } else {
          cg_->mov(target.b16, reg.b16);
        }
      }
      return;
    }
    if (dest->assigned_reg.IsAllocated() && dest->assigned_reg.reg_class == hir::RegClass::kVec) {
      const VReg target = VRegFor(dest->assigned_reg.reg_index);
      if (target.getIdx() != reg.getIdx()) {
        if (dest->type == hir::TypeName::kFloat32) {
          cg_->fmov(SRegFor(target.getIdx()), SRegFor(reg.getIdx()));
        } else if (dest->type == hir::TypeName::kFloat64) {
          cg_->fmov(DRegFor(target.getIdx()), DRegFor(reg.getIdx()));
        } else {
          cg_->mov(target.b16, reg.b16);
        }
      }
      return;
    }
    if (dest->assigned_reg.IsSpilled()) {
      EmitStoreStack128(QRegFor(reg.getIdx()), SpillSlotOffset(dest->assigned_reg.spill_slot));
    }
  }

  // ---- Scoped temporary pools strictly avoiding promoted PPCContext registers & x18 ----
  class ScopedTempGpr {
   public:
    ScopedTempGpr(AotRelocatableEmitter& em, std::uint32_t avoid, std::uint32_t slot) : em_(em) {
      constexpr std::uint32_t k_pool = 0x0000FFFFU;
      const std::uint32_t eff_avoid =
          avoid | em_.current_avoid_gpr_ | em_.active_temp_gpr_ | em_.promotion_.promoted_gpr_mask;
      const std::uint32_t free_unused = k_pool & ~em_.used_gpr_mask_ & ~eff_avoid;
      if (free_unused != 0U) {
        idx_ = static_cast<std::uint32_t>(31 - std::countl_zero(free_unused));
        em_.active_temp_gpr_ |= (1U << idx_);
        return;
      }
      const std::uint32_t cands = k_pool & ~eff_avoid;
      idx_ = cands != 0U ? static_cast<std::uint32_t>(31 - std::countl_zero(cands)) : 9U;
      em_.active_temp_gpr_ |= (1U << idx_);
      save_off_ = em_.temp_gpr_base_ + static_cast<std::int32_t>((slot & 3U) * 8U);
      em_.EmitStoreStack64(XRegFor(idx_), save_off_);
    }
    ~ScopedTempGpr() {
      if (save_off_ >= 0) {
        em_.EmitLoadStack64(XRegFor(idx_), save_off_);
      }
      em_.active_temp_gpr_ &= ~(1U << idx_);
    }
    [[nodiscard]] XReg X() const noexcept { return XRegFor(idx_); }
    [[nodiscard]] WReg W() const noexcept { return WRegFor(idx_); }
    [[nodiscard]] std::uint32_t Idx() const noexcept { return idx_; }

   private:
    AotRelocatableEmitter& em_;
    std::uint32_t idx_ = 9U;
    std::int32_t save_off_ = -1;
  };

  class ScopedTempVec {
   public:
    ScopedTempVec(AotRelocatableEmitter& em, std::uint32_t avoid, std::uint32_t slot) : em_(em) {
      const std::uint32_t eff_avoid =
          avoid | em_.current_avoid_vec_ | em_.active_temp_vec_ | em_.promotion_.promoted_vec_mask;
      const std::uint32_t free_unused = (~em_.used_vec_mask_) & (~eff_avoid);
      if (free_unused != 0U) {
        idx_ = static_cast<std::uint32_t>(31 - std::countl_zero(free_unused));
        em_.active_temp_vec_ |= (1U << idx_);
        return;
      }
      const std::uint32_t cands = ~eff_avoid;
      idx_ = cands != 0U ? static_cast<std::uint32_t>(31 - std::countl_zero(cands)) : 31U;
      em_.active_temp_vec_ |= (1U << idx_);
      save_off_ = em_.temp_vec_base_ + static_cast<std::int32_t>((slot & 3U) * 16U);
      em_.EmitStoreStack128(QRegFor(idx_), save_off_);
    }
    ~ScopedTempVec() {
      if (save_off_ >= 0) {
        em_.EmitLoadStack128(QRegFor(idx_), save_off_);
      }
      em_.active_temp_vec_ &= ~(1U << idx_);
    }
    [[nodiscard]] VReg V() const noexcept { return VRegFor(idx_); }
    [[nodiscard]] SReg S() const noexcept { return SRegFor(idx_); }
    [[nodiscard]] DReg D() const noexcept { return DRegFor(idx_); }
    [[nodiscard]] QReg Q() const noexcept { return QRegFor(idx_); }
    [[nodiscard]] std::uint32_t Idx() const noexcept { return idx_; }

   private:
    AotRelocatableEmitter& em_;
    std::uint32_t idx_ = 31U;
    std::int32_t save_off_ = -1;
  };

  class ScopedTempVecPair {
   public:
    ScopedTempVecPair(AotRelocatableEmitter& em, std::uint32_t avoid) : em_(em) {
      const std::uint32_t eff_avoid =
          avoid | em_.current_avoid_vec_ | em_.active_temp_vec_ | em_.promotion_.promoted_vec_mask;
      const std::uint32_t unused = ~em_.used_vec_mask_;
      for (std::uint32_t idx = 30U; idx > 0U; --idx) {
        const std::uint32_t pm = (3U << idx);
        if ((unused & pm) == pm && (eff_avoid & pm) == 0U) {
          first_ = idx;
          em_.active_temp_vec_ |= pm;
          return;
        }
      }
      first_ = 28U;
      for (std::uint32_t idx = 30U; idx > 0U; --idx) {
        const std::uint32_t pm = (3U << idx);
        if ((eff_avoid & pm) == 0U) {
          first_ = idx;
          break;
        }
      }
      em_.active_temp_vec_ |= (3U << first_);
      off0_ = em_.temp_vec_base_ + 32;
      off1_ = em_.temp_vec_base_ + 48;
      em_.EmitStoreStack128(QRegFor(first_), off0_);
      em_.EmitStoreStack128(QRegFor(first_ + 1U), off1_);
    }
    ~ScopedTempVecPair() {
      if (off0_ >= 0) {
        em_.EmitLoadStack128(QRegFor(first_), off0_);
      }
      if (off1_ >= 0) {
        em_.EmitLoadStack128(QRegFor(first_ + 1U), off1_);
      }
      em_.active_temp_vec_ &= ~(3U << first_);
    }
    [[nodiscard]] VReg First() const noexcept { return VRegFor(first_); }
    [[nodiscard]] VReg Second() const noexcept { return VRegFor(first_ + 1U); }

   private:
    AotRelocatableEmitter& em_;
    std::uint32_t first_ = 28U;
    std::int32_t off0_ = -1;
    std::int32_t off1_ = -1;
  };

  struct LiveSaveState {
    std::uint32_t gpr_mask = 0U;
    std::uint32_t vec_mask = 0U;
  };

  [[nodiscard]] LiveSaveState ComputeLiveAcross(const hir::HIRInstr* instr,
                                                bool include_promoted_caller_saved) const noexcept {
    LiveSaveState state{};
    if (instr == nullptr) {
      return state;
    }
    const std::uint32_t ord = instr->ordinal;
    for (const hir::HIRValue* val : all_values_) {
      if (val == nullptr || val == instr->dest || !val->assigned_reg.IsAllocated()) {
        continue;
      }
      if (val->live_start < ord && val->live_end > ord) {
        if (val->assigned_reg.reg_class == hir::RegClass::kGpr) {
          if (val->assigned_reg.reg_index < 16U) {
            state.gpr_mask |= (1U << val->assigned_reg.reg_index);
          }
        } else if (val->assigned_reg.reg_class == hir::RegClass::kVec) {
          state.vec_mask |= (1U << val->assigned_reg.reg_index);
        }
      }
    }
    if (include_promoted_caller_saved) {
      state.gpr_mask |= (promotion_.promoted_gpr_mask & 0x0000FFFFU);
      state.vec_mask |= promotion_.promoted_vec_mask;
    }
    return state;
  }

  void EmitSaveLiveRegs(const LiveSaveState& state) {
    std::int32_t off = helper_save_base_;
    std::uint32_t g = state.gpr_mask;
    while (g != 0U) {
      const auto idx = static_cast<std::uint32_t>(std::countr_zero(g));
      g &= (g - 1U);
      EmitStoreStack64(XRegFor(idx), off);
      off += 8;
    }
    off = static_cast<std::int32_t>(base::AlignUp(static_cast<std::size_t>(off), std::size_t{16}));
    std::uint32_t v = state.vec_mask;
    while (v != 0U) {
      const auto idx = static_cast<std::uint32_t>(std::countr_zero(v));
      v &= (v - 1U);
      EmitStoreStack128(QRegFor(idx), off);
      off += 16;
    }
  }

  void EmitRestoreLiveRegs(const LiveSaveState& state) {
    std::int32_t off = helper_save_base_;
    std::uint32_t g = state.gpr_mask;
    while (g != 0U) {
      const auto idx = static_cast<std::uint32_t>(std::countr_zero(g));
      g &= (g - 1U);
      EmitLoadStack64(XRegFor(idx), off);
      off += 8;
    }
    off = static_cast<std::int32_t>(base::AlignUp(static_cast<std::size_t>(off), std::size_t{16}));
    std::uint32_t v = state.vec_mask;
    while (v != 0U) {
      const auto idx = static_cast<std::uint32_t>(std::countr_zero(v));
      v &= (v - 1U);
      EmitLoadStack128(QRegFor(idx), off);
      off += 16;
    }
  }

  // ---- Promoted PPCContext Load / Flush Helpers ----
  void EmitLoadContextRaw(std::uint32_t offset, hir::TypeName type, std::uint8_t host_reg) {
    auto addr_for = [&](std::uint32_t scale) -> std::pair<XReg, std::uint32_t> {
      const std::uint32_t max_imm = 4095U * scale;
      if (offset <= max_imm && (offset & (scale - 1U)) == 0U) {
        return {cg_->x19, offset};
      }
      EmitLoadImm64(cg_->x16, offset);
      cg_->add(cg_->x16, cg_->x19, cg_->x16);
      return {cg_->x16, 0U};
    };
    switch (type) {
      case hir::TypeName::kInt8: {
        const auto [base, imm] = addr_for(1U);
        cg_->ldrb(WRegFor(host_reg), ptr(base, imm));
        break;
      }
      case hir::TypeName::kInt16: {
        const auto [base, imm] = addr_for(2U);
        cg_->ldrh(WRegFor(host_reg), ptr(base, imm));
        break;
      }
      case hir::TypeName::kInt32: {
        const auto [base, imm] = addr_for(4U);
        cg_->ldr(WRegFor(host_reg), ptr(base, imm));
        break;
      }
      case hir::TypeName::kInt64: {
        const auto [base, imm] = addr_for(8U);
        cg_->ldr(XRegFor(host_reg), ptr(base, imm));
        break;
      }
      case hir::TypeName::kFloat32: {
        const auto [base, imm] = addr_for(4U);
        cg_->ldr(SRegFor(host_reg), ptr(base, imm));
        break;
      }
      case hir::TypeName::kFloat64: {
        const auto [base, imm] = addr_for(8U);
        cg_->ldr(DRegFor(host_reg), ptr(base, imm));
        break;
      }
      case hir::TypeName::kVec128: {
        const auto [base, imm] = addr_for(16U);
        cg_->ldr(QRegFor(host_reg), ptr(base, imm));
        break;
      }
      default:
        break;
    }
  }

  void EmitStoreContextRaw(std::uint32_t offset, hir::TypeName type, std::uint8_t host_reg) {
    auto addr_for = [&](std::uint32_t scale) -> std::pair<XReg, std::uint32_t> {
      const std::uint32_t max_imm = 4095U * scale;
      if (offset <= max_imm && (offset & (scale - 1U)) == 0U) {
        return {cg_->x19, offset};
      }
      EmitLoadImm64(cg_->x17, offset);
      cg_->add(cg_->x17, cg_->x19, cg_->x17);
      return {cg_->x17, 0U};
    };
    switch (type) {
      case hir::TypeName::kInt8: {
        const auto [base, imm] = addr_for(1U);
        cg_->strb(WRegFor(host_reg), ptr(base, imm));
        break;
      }
      case hir::TypeName::kInt16: {
        const auto [base, imm] = addr_for(2U);
        cg_->strh(WRegFor(host_reg), ptr(base, imm));
        break;
      }
      case hir::TypeName::kInt32: {
        const auto [base, imm] = addr_for(4U);
        cg_->str(WRegFor(host_reg), ptr(base, imm));
        break;
      }
      case hir::TypeName::kInt64: {
        const auto [base, imm] = addr_for(8U);
        cg_->str(XRegFor(host_reg), ptr(base, imm));
        break;
      }
      case hir::TypeName::kFloat32: {
        const auto [base, imm] = addr_for(4U);
        cg_->str(SRegFor(host_reg), ptr(base, imm));
        break;
      }
      case hir::TypeName::kFloat64: {
        const auto [base, imm] = addr_for(8U);
        cg_->str(DRegFor(host_reg), ptr(base, imm));
        break;
      }
      case hir::TypeName::kVec128: {
        const auto [base, imm] = addr_for(16U);
        cg_->str(QRegFor(host_reg), ptr(base, imm));
        break;
      }
      default:
        break;
    }
  }

  void EmitLoadAllPromoted() {
    for (const auto& slot : promotion_.slots) {
      EmitLoadContextRaw(slot.offset, slot.type, slot.host_reg);
    }
  }

  void EmitFlushModifiedPromoted() {
    for (const auto& slot : promotion_.slots) {
      if (slot.ever_written) {
        EmitStoreContextRaw(slot.offset, slot.type, slot.host_reg);
      }
    }
  }

  [[nodiscard]] bool HasFlagConsumerOp(const hir::HIRValue* val,
                                       hir::Opcode consumer) const noexcept {
    if (val == nullptr) {
      return false;
    }
    for (const hir::Use* u = val->use_head; u != nullptr; u = u->next) {
      if (u->instr != nullptr && u->instr->opcode == consumer) {
        return true;
      }
    }
    return false;
  }

  void StoreFlagSlot(const hir::HIRValue* producer, const WReg& flag_reg) {
    if (const auto it = flag_slots_.find(producer); it != flag_slots_.end()) {
      EmitStoreStack64(XRegFor(flag_reg.getIdx()), it->second);
    }
  }

  void LoadFlagSlot(const hir::HIRValue* producer, const WReg& dst_reg) {
    if (const auto it = flag_slots_.find(producer); it != flag_slots_.end()) {
      EmitLoadStack64(XRegFor(dst_reg.getIdx()), it->second);
    } else {
      cg_->movz(dst_reg, 0U);
    }
  }

  // ---- Frame Analysis, Prologue & Epilogue ----
  void AnalyzeFrame(const hir::HIRModule& module) {
    used_gpr_mask_ = (module.UsedGprMask() | promotion_.promoted_gpr_mask) & 0x1F00FFFFU;
    used_vec_mask_ = module.UsedVecMask() | promotion_.promoted_vec_mask;
    callee_save_gpr_mask_ = used_gpr_mask_ & 0x1F000000U;  // x24..x28
    spill_slot_count_ = module.SpillSlotCount();

    all_values_.clear();
    flag_slots_.clear();
    fused_compare_instrs_.clear();
    fused_elided_instrs_.clear();
    fused_branch_to_compare_.clear();
    fused_branch_to_extract_bit_.clear();
    vmx_entry_stub_labels_.clear();
    fpcr_plan_ = a64::ModuleFpcrPlan{};
    needs_helper_save_ = false;
    module_has_vmx_fp_ = false;
    fpcr_mode_ = a64::FpcrMode::kScalar;

    std::uint32_t flag_count = 0U;
    for (const hir::HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
      for (const hir::HIRInstr* instr = b->instr_head; instr != nullptr; instr = instr->next) {
        if (a64::A64Emitter::InstrUsesVmxFpcrSync(instr)) {
          module_has_vmx_fp_ = true;
        }
        if (InstrNeedsHelperSave(instr)) {
          needs_helper_save_ = true;
        }
        if (instr->dest != nullptr && !instr->dest->IsConstant()) {
          all_values_.push_back(instr->dest);
        }
        if (instr->opcode == hir::Opcode::kDidCarry || instr->opcode == hir::Opcode::kDidSaturate) {
          const hir::HIRValue* prod = instr->src1.value;
          if (prod != nullptr && !flag_slots_.contains(prod)) {
            flag_slots_.emplace(prod, static_cast<std::int32_t>(flag_count++));
          }
        }
        // CPU-OPT-11: Elide single-use Compare* consumed only by FEAT_CSSC SMIN/SMAX/UMIN/UMAX.
        if (features_.feat_cssc && instr->opcode == hir::Opcode::kSelect) {
          const a64::A64Emitter::SelectMinMaxMatch mm = a64::A64Emitter::MatchSelectMinMax(instr);
          if (mm.kind != a64::A64Emitter::SelectMinMaxKind::kNone && mm.cmp_instr != nullptr &&
              mm.cmp_instr->block == b && mm.cmp_instr->dest != nullptr &&
              mm.cmp_instr->dest->HasSingleUse()) {
            fused_elided_instrs_.insert(mm.cmp_instr);
          }
        }
        // Detect adjacent single-use Compare* -> BranchTrue/BranchFalse for direct cmp + b.<cc>,
        // and adjacent single-use constant kExtractBit -> BranchTrue/BranchFalse for TBNZ/TBZ!
        if (options_.enable_compare_branch_fusion &&
            (instr->opcode == hir::Opcode::kBranchTrue ||
             instr->opcode == hir::Opcode::kBranchFalse) &&
            instr->src1.value != nullptr && instr->src1.value->def != nullptr) {
          const hir::HIRInstr* src_def = instr->src1.value->def;
          if (IsIntCompareOpcode(src_def->opcode) && src_def->block == b &&
              src_def->next == instr && src_def->dest->HasSingleUse()) {
            fused_compare_instrs_.insert(src_def);
            fused_branch_to_compare_.emplace(instr, src_def);
          } else if (src_def->opcode == hir::Opcode::kExtractBit && src_def->block == b &&
                     src_def->next == instr && src_def->dest->HasSingleUse() &&
                     src_def->src1.value != nullptr && src_def->src2.value != nullptr &&
                     src_def->src2.value->IsConstant() &&
                     src_def->src2.value->ConstantMaskedUint64() <
                         hir::TypeBitSize(src_def->src1.value->type)) {
            fused_elided_instrs_.insert(src_def);
            fused_branch_to_extract_bit_.emplace(instr, src_def);
          }
        }
      }
    }

    std::int32_t cursor = 16;  // [sp + 0..15] = x29, x30
    callee_save_offset_ = cursor;
    cursor += static_cast<std::int32_t>(base::AlignUp(
        static_cast<std::size_t>(CountBits(callee_save_gpr_mask_)) * 8U, std::size_t{16}));

    // Keep helper argument staging and scoped-temp save slots at low fixed offsets (< 256 B from
    // SP), completely disjoint from each other and unaffected by spill_slot_count_ frame growth.
    helper_vec_arg_base_ = cursor;
    cursor += 48;  // 3 x 16 B Vec128 helper in/out staging slots
    helper_scalar_arg_base_ = cursor;
    cursor += 16;  // 2 x 8 B scalar helper arg/return staging slots (immune to large-frame saves)
    temp_gpr_base_ = cursor;
    cursor += 32;  // 4 x 8 B ScopedTempGpr save slots
    temp_vec_base_ = cursor;
    cursor += 64;  // 4 x 16 B ScopedTempVec / ScopedTempVecPair save slots

    spill_base_offset_ = cursor;
    cursor += static_cast<std::int32_t>(spill_slot_count_ * 16U);

    flag_slot_base_ = cursor;
    for (auto& [_, slot_idx] : flag_slots_) {
      slot_idx = flag_slot_base_ + (slot_idx * 8);
    }
    cursor += static_cast<std::int32_t>(
        base::AlignUp(static_cast<std::size_t>(flag_count) * 8U, std::size_t{16}));

    helper_save_base_ = cursor;
    if (needs_helper_save_) {
      cursor += 656;
    }

    frame_size_ =
        static_cast<std::int32_t>(base::AlignUp(static_cast<std::size_t>(cursor), std::size_t{16}));

    if (module_has_vmx_fp_) {
      fpcr_plan_ = a64::A64Emitter::ComputeModuleFpcrPlan(module);
    }
  }

  void EmitPrologue() {
    EmitBtiJc();
    if (frame_size_ <= 504) {
      cg_->stp(cg_->x29, cg_->x30, pre_ptr(cg_->sp, -frame_size_));
    } else if (frame_size_ <= 4095) {
      cg_->sub(cg_->sp, cg_->sp, static_cast<std::uint32_t>(frame_size_));
      cg_->stp(cg_->x29, cg_->x30, ptr(cg_->sp));
    } else if (frame_size_ < 16384) {
      EmitLoadImm64(cg_->x16, static_cast<std::uint64_t>(frame_size_));
      cg_->sub(cg_->sp, cg_->sp, cg_->x16, UXTX);
      cg_->stp(cg_->x29, cg_->x30, ptr(cg_->sp));
    } else {
      // C-13: Darwin 16 KiB stack probe loop so large frames never leap past the guard page.
      constexpr std::uint32_t k_probe_page_bytes = 16384U;
      const auto total = static_cast<std::uint32_t>(frame_size_);
      const std::uint32_t full_pages = total / k_probe_page_bytes;
      const std::uint32_t rem = total % k_probe_page_bytes;
      EmitLoadImm32(cg_->w16, full_pages);
      Label probe_loop;
      cg_->L(probe_loop);
      cg_->sub(cg_->sp, cg_->sp, 4U, 12U);  // sp -= 16384
      cg_->ldr(cg_->xzr, ptr(cg_->sp));     // probe current 16 KiB stack page
      cg_->subs(cg_->w16, cg_->w16, 1U);
      cg_->b(NE, probe_loop);
      if (rem > 0U) {
        if (rem <= 4095U) {
          cg_->sub(cg_->sp, cg_->sp, rem);
        } else {
          EmitLoadImm64(cg_->x16, static_cast<std::uint64_t>(rem));
          cg_->sub(cg_->sp, cg_->sp, cg_->x16, UXTX);
        }
      }
      cg_->stp(cg_->x29, cg_->x30, ptr(cg_->sp));
    }
    cg_->mov(cg_->x29, cg_->sp);

    std::int32_t off = callee_save_offset_;
    std::uint32_t mask = callee_save_gpr_mask_;
    while (mask != 0U) {
      const auto idx = static_cast<std::uint32_t>(std::countr_zero(mask));
      mask &= (mask - 1U);
      EmitStoreStack64(XRegFor(idx), off);
      off += 8;
    }

    // Load promoted hot PPCContext slots ONCE into dedicated ARM64 registers!
    EmitLoadAllPromoted();
  }

  // Restores callee-saved x24..x28, x29/x30, and pops frame_size_ from SP WITHOUT touching
  // x0, x16, or x17 (so tail-call targets / guest PCs / extern IDs remain intact!).
  void EmitFrameTeardown() {
    std::int32_t off = callee_save_offset_;
    std::uint32_t mask = callee_save_gpr_mask_;
    while (mask != 0U) {
      const auto idx = static_cast<std::uint32_t>(std::countr_zero(mask));
      mask &= (mask - 1U);
      EmitLoadStack64(XRegFor(idx), off);
      off += 8;
    }

    if (frame_size_ <= 504) {
      cg_->ldp(cg_->x29, cg_->x30, post_ptr(cg_->sp, frame_size_));
    } else if (frame_size_ <= 4095) {
      cg_->ldp(cg_->x29, cg_->x30, ptr(cg_->sp));
      cg_->add(cg_->sp, cg_->sp, static_cast<std::uint32_t>(frame_size_));
    } else {
      cg_->ldp(cg_->x29, cg_->x30, ptr(cg_->sp));
      // Use caller-saved x9 (never x0, x16, x17, x18) so tail-call registers survive teardown.
      EmitLoadImm64(cg_->x9, static_cast<std::uint64_t>(frame_size_));
      cg_->add(cg_->sp, cg_->sp, cg_->x9, UXTX);
    }
  }

  void EmitEpilogue() {
    cg_->L(epilogue_label_);

    // Flush modified promoted PPCContext slots ONCE back to PPCContext!
    EmitFlushModifiedPromoted();

    EmitFrameTeardown();
    cg_->ret();
  }

  // ---- Memory EA translation & strict store-before-dirty helpers ----
  void EmitTranslateEaToX17(const WReg& ea_w, hir::MemFlags flags) {
    if (ea_w.getIdx() != a64::reg_idx_scratch1) {
      cg_->mov(cg_->w17, ea_w);
    } else {
      cg_->mov(cg_->w17, cg_->w17);
    }
    if (hir::HasMemFlag(flags, hir::MemFlags::kKnownVirtualLow) ||
        hir::HasMemFlag(flags, hir::MemFlags::kKnownPhysicalDirect)) {
      return;
    }
    cg_->lsr(cg_->w16, cg_->w17, 29U);
    cg_->cmp(cg_->w16, 7U);
    cg_->add(cg_->x16, cg_->x17, 1U, 12U);
    cg_->csel(cg_->x17, cg_->x16, cg_->x17, EQ);
  }

  void EmitDirtyMarkAfterStore(hir::MemFlags flags, std::uint32_t access_bytes,
                               bool single_page_guaranteed = false) {
    if (hir::HasMemFlag(flags, hir::MemFlags::kKnownVirtualLow)) {
      return;
    }
    // CPU-OPT-12: Single STLRB dirty mark when store cannot cross a 4 KiB page boundary!
    const bool multi_page = !single_page_guaranteed && (access_bytes > 1U);
    Label skip_dirty;
    if (!hir::HasMemFlag(flags, hir::MemFlags::kKnownPhysicalDirect)) {
      if (multi_page) {
        cg_->add(cg_->x16, cg_->x17, access_bytes - 1U);
        cg_->lsr(cg_->x16, cg_->x16, 29U);
      } else {
        cg_->lsr(cg_->x16, cg_->x17, 29U);
      }
      cg_->cmp(cg_->x16, 5U);
      cg_->b(LO, skip_dirty);
    }
    // C-6: Store-release STLRB ensures the preceding guest store is globally visible before
    // any GPU/consumer thread observes dirty == 0 via SWPALB.
    cg_->ubfx(cg_->x16, cg_->x17, 12U, 17U);
    cg_->add(cg_->x16, cg_->x22, cg_->x16);
    cg_->stlrb(cg_->wzr, ptr(cg_->x16));
    if (multi_page) {
      cg_->add(cg_->x16, cg_->x17, access_bytes - 1U);
      cg_->ubfx(cg_->x16, cg_->x16, 12U, 17U);
      cg_->add(cg_->x16, cg_->x22, cg_->x16);
      cg_->stlrb(cg_->wzr, ptr(cg_->x16));
    }
    if (!hir::HasMemFlag(flags, hir::MemFlags::kKnownPhysicalDirect)) {
      cg_->L(skip_dirty);
    }
  }

  // C-12: Bump the 128-byte reservation granule epoch after any inline FEAT_LSE atomic so
  // concurrent lwarx/ldarx + stwcx./stdcx. threads cannot suffer ABA or stale cross-offset commits.
  // Expects x17 = 64-bit translated guest offset (including +0x1000 for >= 0xE0000000).
  // Clobbers x16, x17.
  void EmitBumpReservationEpochFromX17() {
    static_assert(sizeof(a64::ReservationGranule) == 128U);
    static_assert(offsetof(a64::ReservationGranule, epoch) == 8U);
    CodeGenerator& cg = *cg_;
    Label skip_epoch;
    EmitRelocMov64(16U, AotRelocKind::kRelocHelperAddr,
                   static_cast<std::uint64_t>(AotHelperId::kReservationTable));
    cg.cbz(cg.x16, skip_epoch);
    cg.ubfx(cg.x17, cg.x17, 7U, 12U);
    cg.add(cg.x17, cg.x16, cg.x17, LSL, 7U);
    cg.add(cg.x17, cg.x17, static_cast<std::uint32_t>(offsetof(a64::ReservationGranule, epoch)));
    cg.movz(cg.x16, 1U);
    cg.staddl(cg.x16, ptr(cg.x17));
    cg.L(skip_epoch);
  }

  static void MaskSmallInt(CodeGenerator& cg, hir::TypeName type, const WReg& reg) {
    if (type == hir::TypeName::kInt8) {
      cg.and_(reg, reg, 0xFFU);
    } else if (type == hir::TypeName::kInt16) {
      cg.and_(reg, reg, 0xFFFFU);
    }
  }

  static void SignExtendSmallIntTo32(CodeGenerator& cg, hir::TypeName type, const WReg& dst,
                                     const WReg& src) {
    if (type == hir::TypeName::kInt8) {
      cg.sxtb(dst, src);
    } else if (type == hir::TypeName::kInt16) {
      cg.sxth(dst, src);
    } else if (dst.getIdx() != src.getIdx()) {
      cg.mov(dst, src);
    }
  }

  static void ZeroExtendSmallIntTo32(CodeGenerator& cg, hir::TypeName type, const WReg& dst,
                                     const WReg& src) {
    if (type == hir::TypeName::kInt8) {
      cg.uxtb(dst, src);
    } else if (type == hir::TypeName::kInt16) {
      cg.uxth(dst, src);
    } else if (dst.getIdx() != src.getIdx()) {
      cg.mov(dst, src);
    }
  }

  // ---- Main Per-Instruction Dispatch ----
  bool EmitInstr(const hir::HIRInstr* instr) {
    current_avoid_gpr_ = 0U;
    current_avoid_vec_ = 0U;
    active_temp_gpr_ = 0U;
    active_temp_vec_ = 0U;

    auto mark = [&](const hir::HIRValue* v) noexcept {
      if (v != nullptr && v->assigned_reg.IsAllocated()) {
        if (v->assigned_reg.reg_class == hir::RegClass::kGpr) {
          current_avoid_gpr_ |= (1U << v->assigned_reg.reg_index);
        } else if (v->assigned_reg.reg_class == hir::RegClass::kVec) {
          current_avoid_vec_ |= (1U << v->assigned_reg.reg_index);
        }
      }
    };
    mark(instr->dest);
    mark(instr->GetSrcValue(1U));
    mark(instr->GetSrcValue(2U));
    mark(instr->GetSrcValue(3U));

    if (module_has_vmx_fp_) {
      if (a64::A64Emitter::InstrRequiresScalarFpcr(instr)) {
        EnsureFpcrMode(a64::FpcrMode::kScalar);
      } else if (a64::A64Emitter::InstrRequiresVmxFpcr(instr)) {
        EnsureFpcrMode(a64::FpcrMode::kVmx);
      }
    }

    const auto raw = static_cast<std::uint16_t>(instr->opcode);
    if (raw <= static_cast<std::uint16_t>(hir::Opcode::kBitfieldInsert)) {
      return EmitAlu(instr);
    }
    if (raw <= static_cast<std::uint16_t>(hir::Opcode::kFpIsNan)) {
      return EmitFpu(instr);
    }
    if (raw <= static_cast<std::uint16_t>(hir::Opcode::kVecUnpack)) {
      return EmitVec(instr);
    }
    if (raw <= static_cast<std::uint16_t>(hir::Opcode::kLoadClock)) {
      return EmitMem(instr);
    }
    return EmitCtrl(instr);
  }

  // ---- ALU & Conversion Lowering (Immediate Fast Paths + FEAT_FRINTTS + FEAT_CSSC) ----
  bool EmitAlu(const hir::HIRInstr* instr) {
    CodeGenerator& cg = *cg_;
    const hir::Opcode op = instr->opcode;
    const hir::HIRValue* dst = instr->dest;

    switch (op) {
      case hir::Opcode::kComment:
      case hir::Opcode::kNop:
        return true;

      case hir::Opcode::kAssign: {
        const hir::HIRValue* src = instr->src1.value;
        if (hir::IsIntegerType(dst->type)) {
          if (dst->type == hir::TypeName::kInt64) {
            CommitGpr(dst, LoadGpr64(src, cg.x16));
          } else {
            CommitGpr32(dst, LoadGpr32(src, cg.w16));
          }
        } else {
          ScopedTempVec tv(*this, 0U, 0U);
          CommitVec(dst, LoadVec(src, tv.V()));
        }
        return true;
      }

      case hir::Opcode::kCast: {
        const hir::HIRValue* src = instr->src1.value;
        if (hir::IsIntegerType(src->type) && hir::IsFloatType(dst->type)) {
          ScopedTempVec tv(*this, 0U, 0U);
          const VReg d = DestVec(dst, tv.V());
          if (dst->type == hir::TypeName::kFloat32) {
            cg.fmov(SRegFor(d.getIdx()), LoadGpr32(src, cg.w16));
          } else {
            cg.fmov(DRegFor(d.getIdx()), LoadGpr64(src, cg.x16));
          }
          CommitVec(dst, d);
        } else if (hir::IsFloatType(src->type) && hir::IsIntegerType(dst->type)) {
          ScopedTempVec tv(*this, 0U, 0U);
          const VReg s = LoadVec(src, tv.V());
          if (src->type == hir::TypeName::kFloat32) {
            const WReg d = DestGpr32(dst, cg.w16);
            cg.fmov(d, SRegFor(s.getIdx()));
            MaskSmallInt(cg, dst->type, d);
            CommitGpr32(dst, d);
          } else {
            const XReg d = DestGpr64(dst, cg.x16);
            cg.fmov(d, DRegFor(s.getIdx()));
            CommitGpr(dst, d);
          }
        } else if (hir::IsIntegerType(src->type) && hir::IsIntegerType(dst->type)) {
          if (dst->type == hir::TypeName::kInt64) {
            CommitGpr(dst, LoadGpr64(src, cg.x16));
          } else {
            const WReg s = LoadGpr32(src, cg.w16);
            const WReg d = DestGpr32(dst, cg.w16);
            if (d.getIdx() != s.getIdx()) {
              cg.mov(d, s);
            }
            MaskSmallInt(cg, dst->type, d);
            CommitGpr32(dst, d);
          }
        } else {
          ScopedTempVec tv(*this, 0U, 0U);
          CommitVec(dst, LoadVec(src, tv.V()));
        }
        return true;
      }

      case hir::Opcode::kZeroExtend: {
        const hir::HIRValue* src = instr->src1.value;
        const WReg s = LoadGpr32(src, cg.w16);
        const WReg d32 = DestGpr32(dst, cg.w16);
        switch (src->type) {
          case hir::TypeName::kInt8:
            cg.uxtb(d32, s);
            break;
          case hir::TypeName::kInt16:
            cg.uxth(d32, s);
            break;
          default:
            cg.mov(d32, s);  // Writing Wd automatically zero-extends Xd!
            break;
        }
        if (dst->type == hir::TypeName::kInt64) {
          CommitGpr(dst, XRegFor(d32.getIdx()));
        } else {
          CommitGpr32(dst, d32);
        }
        return true;
      }

      case hir::Opcode::kSignExtend: {
        const hir::HIRValue* src = instr->src1.value;
        const WReg s = LoadGpr32(src, cg.w16);
        if (dst->type == hir::TypeName::kInt64) {
          const XReg d = DestGpr64(dst, cg.x16);
          if (src->type == hir::TypeName::kInt8) {
            cg.sxtb(d, s);
          } else if (src->type == hir::TypeName::kInt16) {
            cg.sxth(d, s);
          } else {
            cg.sxtw(d, s);
          }
          CommitGpr(dst, d);
        } else {
          const WReg d = DestGpr32(dst, cg.w16);
          SignExtendSmallIntTo32(cg, src->type, d, s);
          MaskSmallInt(cg, dst->type, d);
          CommitGpr32(dst, d);
        }
        return true;
      }

      case hir::Opcode::kTruncate: {
        const hir::HIRValue* src = instr->src1.value;
        if (dst->type == hir::TypeName::kInt64) {
          CommitGpr(dst, LoadGpr64(src, cg.x16));
        } else {
          const WReg s = LoadGpr32(src, cg.w16);
          const WReg d = DestGpr32(dst, cg.w16);
          if (dst->type == hir::TypeName::kInt8) {
            cg.uxtb(d, s);
          } else if (dst->type == hir::TypeName::kInt16) {
            cg.uxth(d, s);
          } else if (d.getIdx() != s.getIdx()) {
            cg.mov(d, s);
          }
          CommitGpr32(dst, d);
        }
        return true;
      }

      case hir::Opcode::kConvert: {
        const hir::HIRValue* src = instr->src1.value;
        const hir::RoundingMode rmode = hir::UnpackConvertRounding(instr->flags);
        const hir::ConvertFlags cflags = hir::UnpackConvertFlags(instr->flags);
        const bool is_u = hir::HasConvertFlag(cflags, hir::ConvertFlags::kUnsigned);
        const bool is_sat = hir::HasConvertFlag(cflags, hir::ConvertFlags::kSaturate);

        if (hir::IsFloatType(src->type) && hir::IsFloatType(dst->type)) {
          ScopedTempVec tv0(*this, 0U, 0U);
          const VReg s = LoadVec(src, tv0.V());
          ScopedTempVec tv1(*this, RegBit(s), 1U);
          const VReg d = DestVec(dst, tv1.V());
          if (src->type == hir::TypeName::kFloat64 && dst->type == hir::TypeName::kFloat32) {
            cg.fcvt(SRegFor(d.getIdx()), DRegFor(s.getIdx()));
          } else if (src->type == hir::TypeName::kFloat32 && dst->type == hir::TypeName::kFloat64) {
            cg.fcvt(DRegFor(d.getIdx()), SRegFor(s.getIdx()));
          } else {
            CommitVec(dst, s);
            return true;
          }
          CommitVec(dst, d);
          return true;
        }
        if (hir::IsIntegerType(src->type) && hir::IsFloatType(dst->type)) {
          ScopedTempVec tv0(*this, 0U, 0U);
          const VReg d = DestVec(dst, tv0.V());
          if (src->type == hir::TypeName::kInt64) {
            const XReg s = LoadGpr64(src, cg.x16);
            if (dst->type == hir::TypeName::kFloat64) {
              is_u ? cg.ucvtf(DRegFor(d.getIdx()), s) : cg.scvtf(DRegFor(d.getIdx()), s);
            } else {
              is_u ? cg.ucvtf(SRegFor(d.getIdx()), s) : cg.scvtf(SRegFor(d.getIdx()), s);
            }
          } else {
            const WReg s = LoadGpr32(src, cg.w16);
            if (is_u) {
              ZeroExtendSmallIntTo32(cg, src->type, cg.w16, s);
              dst->type == hir::TypeName::kFloat64 ? cg.ucvtf(DRegFor(d.getIdx()), cg.w16)
                                                   : cg.ucvtf(SRegFor(d.getIdx()), cg.w16);
            } else {
              SignExtendSmallIntTo32(cg, src->type, cg.w16, s);
              dst->type == hir::TypeName::kFloat64 ? cg.scvtf(DRegFor(d.getIdx()), cg.w16)
                                                   : cg.scvtf(SRegFor(d.getIdx()), cg.w16);
            }
          }
          CommitVec(dst, d);
          return true;
        }
        if (hir::IsFloatType(src->type) && hir::IsIntegerType(dst->type)) {
          const bool src_f64 = (src->type == hir::TypeName::kFloat64);
          const bool dst_i64 = (dst->type == hir::TypeName::kInt64);
          ScopedTempVec tv0(*this, 0U, 0U);
          const VReg s = LoadVec(src, tv0.V());
          ScopedTempVec tv_tmp(*this, RegBit(s), 1U);
          const XReg d64 = DestGpr64(dst, cg.x16);
          const WReg d32 = DestGpr32(dst, cg.w16);

          auto round_fp = [&]() {
            if (src_f64) {
              const DReg sn = DRegFor(s.getIdx());
              switch (rmode) {
                case hir::RoundingMode::kToNearest:
                  cg.frintn(tv_tmp.D(), sn);
                  break;
                case hir::RoundingMode::kToZero:
                  cg.frintz(tv_tmp.D(), sn);
                  break;
                case hir::RoundingMode::kToPosInf:
                  cg.frintp(tv_tmp.D(), sn);
                  break;
                case hir::RoundingMode::kToNegInf:
                  cg.frintm(tv_tmp.D(), sn);
                  break;
                case hir::RoundingMode::kDynamic:
                  cg.frinti(tv_tmp.D(), sn);
                  break;
              }
            } else {
              const SReg sn = SRegFor(s.getIdx());
              switch (rmode) {
                case hir::RoundingMode::kToNearest:
                  cg.frintn(tv_tmp.S(), sn);
                  break;
                case hir::RoundingMode::kToZero:
                  cg.frintz(tv_tmp.S(), sn);
                  break;
                case hir::RoundingMode::kToPosInf:
                  cg.frintp(tv_tmp.S(), sn);
                  break;
                case hir::RoundingMode::kToNegInf:
                  cg.frintm(tv_tmp.S(), sn);
                  break;
                case hir::RoundingMode::kDynamic:
                  cg.frinti(tv_tmp.S(), sn);
                  break;
              }
            }
          };

          if (features_.feat_frintts && !is_u && is_sat) {
            // C-8: Verified FEAT_FRINTTS saturating PowerPC float-to-int lowering:
            //   1. FRINT{32,64}{Z,X} maps NaN, < INT_MIN, and > INT_MAX -> -2^{31,63}.
            //      Restrict FRINT{32,64}X strictly to kDynamic; explicit rounding modes round
            //      first with FRINTN/P/M then range-saturate with FRINT{32,64}Z.
            //   2. FCVTZS converts exact in-range values and maps -2^{31,63} -> INT_MIN.
            //   3. Positive overflow (src > 0.0 && dst < 0) clamps to INT_MAX using x17/w17
            //      (never clobbering spilled d64/d32 in x16/w16!).
            if (src_f64) {
              const DReg sn = DRegFor(s.getIdx());
              const DReg tn = tv_tmp.D();
              if (rmode == hir::RoundingMode::kToZero) {
                dst_i64 ? EmitFrint64z(tn, sn) : EmitFrint32z(tn, sn);
              } else if (rmode == hir::RoundingMode::kDynamic) {
                dst_i64 ? EmitFrint64x(tn, sn) : EmitFrint32x(tn, sn);
              } else {
                round_fp();
                dst_i64 ? EmitFrint64z(tn, tn) : EmitFrint32z(tn, tn);
              }
              if (dst_i64) {
                cg.fcvtzs(d64, tn);
                cg.fcmp(sn, 0.0);
                cg.ccmp(d64, 0U, 0U, GT);
                EmitLoadImm64(cg.x17, 0x7FFFFFFFFFFFFFFFULL);
                cg.csel(d64, cg.x17, d64, LT);
              } else {
                cg.fcvtzs(d32, tn);
                cg.fcmp(sn, 0.0);
                cg.ccmp(d32, 0U, 0U, GT);
                EmitLoadImm32(cg.w17, 0x7FFFFFFFU);
                cg.csel(d32, cg.w17, d32, LT);
              }
            } else {
              const SReg sn = SRegFor(s.getIdx());
              const SReg tn = tv_tmp.S();
              if (rmode == hir::RoundingMode::kToZero) {
                dst_i64 ? EmitFrint64z(tn, sn) : EmitFrint32z(tn, sn);
              } else if (rmode == hir::RoundingMode::kDynamic) {
                dst_i64 ? EmitFrint64x(tn, sn) : EmitFrint32x(tn, sn);
              } else {
                round_fp();
                dst_i64 ? EmitFrint64z(tn, tn) : EmitFrint32z(tn, tn);
              }
              if (dst_i64) {
                cg.fcvtzs(d64, tn);
                cg.fcmp(sn, 0.0);
                cg.ccmp(d64, 0U, 0U, GT);
                EmitLoadImm64(cg.x17, 0x7FFFFFFFFFFFFFFFULL);
                cg.csel(d64, cg.x17, d64, LT);
              } else {
                cg.fcvtzs(d32, tn);
                cg.fcmp(sn, 0.0);
                cg.ccmp(d32, 0U, 0U, GT);
                EmitLoadImm32(cg.w17, 0x7FFFFFFFU);
                cg.csel(d32, cg.w17, d32, LT);
              }
            }
          } else {
            round_fp();
            if (src_f64) {
              if (is_u) {
                dst_i64 ? cg.fcvtzu(d64, tv_tmp.D()) : cg.fcvtzu(d32, tv_tmp.D());
              } else {
                dst_i64 ? cg.fcvtzs(d64, tv_tmp.D()) : cg.fcvtzs(d32, tv_tmp.D());
              }
            } else {
              if (is_u) {
                dst_i64 ? cg.fcvtzu(d64, tv_tmp.S()) : cg.fcvtzu(d32, tv_tmp.S());
              } else {
                dst_i64 ? cg.fcvtzs(d64, tv_tmp.S()) : cg.fcvtzs(d32, tv_tmp.S());
              }
            }
            if (!is_u && is_sat) {
              if (src_f64) {
                cg.fcmp(DRegFor(s.getIdx()), DRegFor(s.getIdx()));
              } else {
                cg.fcmp(SRegFor(s.getIdx()), SRegFor(s.getIdx()));
              }
              if (dst_i64) {
                EmitLoadImm64(cg.x17, 0x8000000000000000ULL);
                cg.csel(d64, cg.x17, d64, VS);
              } else {
                EmitLoadImm32(cg.w17, 0x80000000U);
                cg.csel(d32, cg.w17, d32, VS);
              }
            }
          }
          if (dst_i64) {
            CommitGpr(dst, d64);
          } else {
            MaskSmallInt(cg, dst->type, d32);
            CommitGpr32(dst, d32);
          }
          return true;
        }
        return false;
      }

      case hir::Opcode::kRound: {
        const auto rmode = static_cast<hir::RoundingMode>(instr->flags & 0x0FU);
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(s), 1U);
        const VReg d = DestVec(dst, tv1.V());
        if (dst->type == hir::TypeName::kFloat64) {
          const DReg dn = DRegFor(d.getIdx());
          const DReg sn = DRegFor(s.getIdx());
          switch (rmode) {
            case hir::RoundingMode::kToNearest:
              cg.frintn(dn, sn);
              break;
            case hir::RoundingMode::kToZero:
              cg.frintz(dn, sn);
              break;
            case hir::RoundingMode::kToPosInf:
              cg.frintp(dn, sn);
              break;
            case hir::RoundingMode::kToNegInf:
              cg.frintm(dn, sn);
              break;
            case hir::RoundingMode::kDynamic:
              cg.frinti(dn, sn);
              break;
          }
        } else {
          const SReg dn = SRegFor(d.getIdx());
          const SReg sn = SRegFor(s.getIdx());
          switch (rmode) {
            case hir::RoundingMode::kToNearest:
              cg.frintn(dn, sn);
              break;
            case hir::RoundingMode::kToZero:
              cg.frintz(dn, sn);
              break;
            case hir::RoundingMode::kToPosInf:
              cg.frintp(dn, sn);
              break;
            case hir::RoundingMode::kToNegInf:
              cg.frintm(dn, sn);
              break;
            case hir::RoundingMode::kDynamic:
              cg.frinti(dn, sn);
              break;
          }
        }
        CommitVec(dst, d);
        return true;
      }

      case hir::Opcode::kByteSwap: {
        const hir::HIRValue* src = instr->src1.value;
        switch (dst->type) {
          case hir::TypeName::kInt8:
            CommitGpr32(dst, LoadGpr32(src, cg.w16));
            break;
          case hir::TypeName::kInt16: {
            const WReg s = LoadGpr32(src, cg.w16);
            const WReg d = DestGpr32(dst, cg.w16);
            cg.rev16(d, s);
            cg.uxth(d, d);
            CommitGpr32(dst, d);
            break;
          }
          case hir::TypeName::kInt32: {
            const WReg s = LoadGpr32(src, cg.w16);
            const WReg d = DestGpr32(dst, cg.w16);
            cg.rev(d, s);
            CommitGpr32(dst, d);
            break;
          }
          case hir::TypeName::kInt64: {
            const XReg s = LoadGpr64(src, cg.x16);
            const XReg d = DestGpr64(dst, cg.x16);
            cg.rev(d, s);
            CommitGpr(dst, d);
            break;
          }
          case hir::TypeName::kVec128: {
            ScopedTempVec tv0(*this, 0U, 0U);
            const VReg s = LoadVec(src, tv0.V());
            ScopedTempVec tv1(*this, RegBit(s), 1U);
            const VReg d = DestVec(dst, tv1.V());
            cg.rev32(d.b16, s.b16);
            CommitVec(dst, d);
            break;
          }
          default:
            return false;
        }
        return true;
      }

      case hir::Opcode::kAdd:
      case hir::Opcode::kSub: {
        const bool is_add = (op == hir::Opcode::kAdd);
        const bool track_carry = HasFlagConsumerOp(dst, hir::Opcode::kDidCarry);
        const hir::HIRValue* lhs = instr->src1.value;
        const hir::HIRValue* rhs = instr->src2.value;

        if (dst->type == hir::TypeName::kInt64) {
          const XReg s1 = LoadGpr64(lhs, cg.x16);
          const XReg d = DestGpr64(dst, cg.x16);
          if (!track_carry && rhs->IsConstant()) {
            const std::int64_t sc = rhs->ConstantInt64();
            if (sc >= 0 && sc <= 4095) {
              is_add ? cg.add(d, s1, static_cast<std::uint32_t>(sc))
                     : cg.sub(d, s1, static_cast<std::uint32_t>(sc));
              CommitGpr(dst, d);
              return true;
            }
            if (sc < 0 && sc >= -4095) {
              is_add ? cg.sub(d, s1, static_cast<std::uint32_t>(-sc))
                     : cg.add(d, s1, static_cast<std::uint32_t>(-sc));
              CommitGpr(dst, d);
              return true;
            }
          }
          const XReg s2 = LoadGpr64(rhs, cg.x17);
          if (track_carry) {
            // C-7: Commit `d` BEFORE cset(w17, CS) / StoreFlagSlot so spilled `d == x16` is
            // never clobbered (CommitGpr preserves NZCV flags!).
            is_add ? cg.adds(d, s1, s2) : cg.subs(d, s1, s2);
            CommitGpr(dst, d);
            cg.cset(cg.w17, CS);
            StoreFlagSlot(dst, cg.w17);
          } else {
            is_add ? cg.add(d, s1, s2) : cg.sub(d, s1, s2);
            CommitGpr(dst, d);
          }
        } else if (dst->type == hir::TypeName::kInt32) {
          const WReg s1 = LoadGpr32(lhs, cg.w16);
          const WReg d = DestGpr32(dst, cg.w16);
          if (!track_carry && rhs->IsConstant()) {
            const std::int32_t sc = rhs->ConstantInt32();
            if (sc >= 0 && sc <= 4095) {
              is_add ? cg.add(d, s1, static_cast<std::uint32_t>(sc))
                     : cg.sub(d, s1, static_cast<std::uint32_t>(sc));
              CommitGpr32(dst, d);
              return true;
            }
            if (sc < 0 && sc >= -4095) {
              is_add ? cg.sub(d, s1, static_cast<std::uint32_t>(-sc))
                     : cg.add(d, s1, static_cast<std::uint32_t>(-sc));
              CommitGpr32(dst, d);
              return true;
            }
          }
          const WReg s2 = LoadGpr32(rhs, cg.w17);
          if (track_carry) {
            is_add ? cg.adds(d, s1, s2) : cg.subs(d, s1, s2);
            CommitGpr32(dst, d);
            cg.cset(cg.w17, CS);
            StoreFlagSlot(dst, cg.w17);
          } else {
            is_add ? cg.add(d, s1, s2) : cg.sub(d, s1, s2);
            CommitGpr32(dst, d);
          }
        } else {
          const WReg s1 = LoadGpr32(lhs, cg.w16);
          const WReg s2 = LoadGpr32(rhs, cg.w17);
          ZeroExtendSmallIntTo32(cg, dst->type, cg.w16, s1);
          ZeroExtendSmallIntTo32(cg, dst->type, cg.w17, s2);
          const WReg d = DestGpr32(dst, cg.w16);
          if (is_add) {
            cg.add(d, cg.w16, cg.w17);
            if (track_carry) {
              cg.lsr(cg.w17, d, hir::TypeBitSize(dst->type));
              cg.and_(cg.w17, cg.w17, 1U);
              EmitStoreStack64(cg.x17, helper_scalar_arg_base_);
            }
            MaskSmallInt(cg, dst->type, d);
            CommitGpr32(dst, d);
            if (track_carry) {
              EmitLoadStack64(cg.x17, helper_scalar_arg_base_);
              StoreFlagSlot(dst, cg.w17);
            }
          } else {
            cg.subs(d, cg.w16, cg.w17);
            MaskSmallInt(cg, dst->type, d);
            CommitGpr32(dst, d);
            if (track_carry) {
              cg.cset(cg.w17, CS);
              StoreFlagSlot(dst, cg.w17);
            }
          }
        }
        return true;
      }

      case hir::Opcode::kAddWithCarry: {
        const bool track_carry = HasFlagConsumerOp(dst, hir::Opcode::kDidCarry);
        if (dst->type == hir::TypeName::kInt64) {
          const XReg s1 = LoadGpr64(instr->src1.value, cg.x16);
          const XReg s2 = LoadGpr64(instr->src2.value, cg.x17);
          ScopedTempGpr tc(*this, RegBit(s1) | RegBit(s2), 0U);
          const WReg cin = LoadGpr32(instr->src3.value, tc.W());
          cg.cmp(cin, 1U);  // Sets C=1 iff cin >= 1
          const XReg d = DestGpr64(dst, cg.x16);
          if (track_carry) {
            cg.adcs(d, s1, s2);
            CommitGpr(dst, d);
            cg.cset(cg.w17, CS);
            StoreFlagSlot(dst, cg.w17);
          } else {
            cg.adc(d, s1, s2);
            CommitGpr(dst, d);
          }
        } else if (dst->type == hir::TypeName::kInt32) {
          const WReg s1 = LoadGpr32(instr->src1.value, cg.w16);
          const WReg s2 = LoadGpr32(instr->src2.value, cg.w17);
          ScopedTempGpr tc(*this, RegBit(s1) | RegBit(s2), 0U);
          const WReg cin = LoadGpr32(instr->src3.value, tc.W());
          cg.cmp(cin, 1U);
          const WReg d = DestGpr32(dst, cg.w16);
          if (track_carry) {
            cg.adcs(d, s1, s2);
            CommitGpr32(dst, d);
            cg.cset(cg.w17, CS);
            StoreFlagSlot(dst, cg.w17);
          } else {
            cg.adc(d, s1, s2);
            CommitGpr32(dst, d);
          }
        } else {
          const WReg s1 = LoadGpr32(instr->src1.value, cg.w16);
          const WReg s2 = LoadGpr32(instr->src2.value, cg.w17);
          ZeroExtendSmallIntTo32(cg, dst->type, cg.w16, s1);
          ZeroExtendSmallIntTo32(cg, dst->type, cg.w17, s2);
          ScopedTempGpr tc(*this, 0U, 0U);
          const WReg cin = LoadGpr32(instr->src3.value, tc.W());
          cg.cmp(cin, 0U);
          cg.cset(tc.W(), NE);
          const WReg d = DestGpr32(dst, cg.w16);
          cg.add(d, cg.w16, cg.w17);
          cg.add(d, d, tc.W());
          if (track_carry) {
            cg.lsr(cg.w17, d, hir::TypeBitSize(dst->type));
            cg.and_(cg.w17, cg.w17, 1U);
            EmitStoreStack64(cg.x17, helper_scalar_arg_base_);
          }
          MaskSmallInt(cg, dst->type, d);
          CommitGpr32(dst, d);
          if (track_carry) {
            EmitLoadStack64(cg.x17, helper_scalar_arg_base_);
            StoreFlagSlot(dst, cg.w17);
          }
        }
        return true;
      }

      case hir::Opcode::kMul: {
        if (dst->type == hir::TypeName::kInt64) {
          const XReg s1 = LoadGpr64(instr->src1.value, cg.x16);
          const XReg s2 = LoadGpr64(instr->src2.value, cg.x17);
          const XReg d = DestGpr64(dst, cg.x16);
          cg.mul(d, s1, s2);
          CommitGpr(dst, d);
        } else {
          const WReg s1 = LoadGpr32(instr->src1.value, cg.w16);
          const WReg s2 = LoadGpr32(instr->src2.value, cg.w17);
          const WReg d = DestGpr32(dst, cg.w16);
          cg.mul(d, s1, s2);
          MaskSmallInt(cg, dst->type, d);
          CommitGpr32(dst, d);
        }
        return true;
      }

      case hir::Opcode::kMulHi: {
        const bool is_u = hir::HasArithFlag(static_cast<hir::ArithFlags>(instr->flags),
                                            hir::ArithFlags::kUnsigned);
        if (dst->type == hir::TypeName::kInt64) {
          const XReg s1 = LoadGpr64(instr->src1.value, cg.x16);
          const XReg s2 = LoadGpr64(instr->src2.value, cg.x17);
          const XReg d = DestGpr64(dst, cg.x16);
          is_u ? cg.umulh(d, s1, s2) : cg.smulh(d, s1, s2);
          CommitGpr(dst, d);
        } else {
          const WReg s1 = LoadGpr32(instr->src1.value, cg.w16);
          const WReg s2 = LoadGpr32(instr->src2.value, cg.w17);
          const WReg d = DestGpr32(dst, cg.w16);
          const XReg dx = XRegFor(d.getIdx());
          is_u ? cg.umull(dx, s1, s2) : cg.smull(dx, s1, s2);
          cg.lsr(dx, dx, 32U);
          CommitGpr32(dst, d);
        }
        return true;
      }

      case hir::Opcode::kDiv: {
        const bool is_u = hir::HasArithFlag(static_cast<hir::ArithFlags>(instr->flags),
                                            hir::ArithFlags::kUnsigned);
        if (dst->type == hir::TypeName::kInt64) {
          const XReg s1 = LoadGpr64(instr->src1.value, cg.x16);
          const XReg s2 = LoadGpr64(instr->src2.value, cg.x17);
          const XReg d = DestGpr64(dst, cg.x16);
          is_u ? cg.udiv(d, s1, s2) : cg.sdiv(d, s1, s2);
          CommitGpr(dst, d);
        } else {
          const WReg s1 = LoadGpr32(instr->src1.value, cg.w16);
          const WReg s2 = LoadGpr32(instr->src2.value, cg.w17);
          const WReg d = DestGpr32(dst, cg.w16);
          is_u ? cg.udiv(d, s1, s2) : cg.sdiv(d, s1, s2);
          MaskSmallInt(cg, dst->type, d);
          CommitGpr32(dst, d);
        }
        return true;
      }

      case hir::Opcode::kNeg: {
        if (dst->type == hir::TypeName::kInt64) {
          const XReg s = LoadGpr64(instr->src1.value, cg.x16);
          const XReg d = DestGpr64(dst, cg.x16);
          cg.neg(d, s);
          CommitGpr(dst, d);
        } else {
          const WReg s = LoadGpr32(instr->src1.value, cg.w16);
          const WReg d = DestGpr32(dst, cg.w16);
          cg.neg(d, s);
          MaskSmallInt(cg, dst->type, d);
          CommitGpr32(dst, d);
        }
        return true;
      }

      case hir::Opcode::kAbs: {
        if (dst->type == hir::TypeName::kInt64) {
          const XReg s = LoadGpr64(instr->src1.value, cg.x16);
          const XReg d = DestGpr64(dst, cg.x16);
          if (features_.feat_cssc) {
            EmitCsscAbs(d, s);
          } else {
            cg.cmp(s, 0U);
            cg.cneg(d, s, LT);
          }
          CommitGpr(dst, d);
        } else {
          const WReg s = LoadGpr32(instr->src1.value, cg.w16);
          const WReg d = DestGpr32(dst, cg.w16);
          SignExtendSmallIntTo32(cg, dst->type, cg.w17, s);
          if (features_.feat_cssc) {
            EmitCsscAbs(d, cg.w17);
          } else {
            cg.cmp(cg.w17, 0U);
            cg.cneg(d, cg.w17, LT);
          }
          MaskSmallInt(cg, dst->type, d);
          CommitGpr32(dst, d);
        }
        return true;
      }

      case hir::Opcode::kAnd:
      case hir::Opcode::kOr:
      case hir::Opcode::kXor: {
        if (dst->type == hir::TypeName::kInt64) {
          const XReg s1 = LoadGpr64(instr->src1.value, cg.x16);
          const XReg s2 = LoadGpr64(instr->src2.value, cg.x17);
          const XReg d = DestGpr64(dst, cg.x16);
          if (op == hir::Opcode::kAnd) {
            cg.and_(d, s1, s2);
          } else if (op == hir::Opcode::kOr) {
            cg.orr(d, s1, s2);
          } else {
            cg.eor(d, s1, s2);
          }
          CommitGpr(dst, d);
        } else {
          const WReg s1 = LoadGpr32(instr->src1.value, cg.w16);
          const WReg s2 = LoadGpr32(instr->src2.value, cg.w17);
          const WReg d = DestGpr32(dst, cg.w16);
          if (op == hir::Opcode::kAnd) {
            cg.and_(d, s1, s2);
          } else if (op == hir::Opcode::kOr) {
            cg.orr(d, s1, s2);
          } else {
            cg.eor(d, s1, s2);
          }
          MaskSmallInt(cg, dst->type, d);
          CommitGpr32(dst, d);
        }
        return true;
      }

      case hir::Opcode::kNot: {
        if (dst->type == hir::TypeName::kInt64) {
          const XReg s = LoadGpr64(instr->src1.value, cg.x16);
          const XReg d = DestGpr64(dst, cg.x16);
          cg.mvn(d, s);
          CommitGpr(dst, d);
        } else {
          const WReg s = LoadGpr32(instr->src1.value, cg.w16);
          const WReg d = DestGpr32(dst, cg.w16);
          cg.mvn(d, s);
          MaskSmallInt(cg, dst->type, d);
          CommitGpr32(dst, d);
        }
        return true;
      }

      case hir::Opcode::kShl:
      case hir::Opcode::kShr:
      case hir::Opcode::kSha: {
        const hir::HIRValue* lhs = instr->src1.value;
        const hir::HIRValue* rhs = instr->src2.value;
        const std::uint32_t bits = hir::TypeBitSize(dst->type);

        if (dst->type == hir::TypeName::kInt64) {
          const XReg s1 = LoadGpr64(lhs, cg.x16);
          const XReg d = DestGpr64(dst, cg.x16);
          if (rhs->IsConstant()) {
            const std::uint64_t sh = rhs->ConstantMaskedUint64();
            if (sh == 0ULL) {
              CommitGpr(dst, s1);
            } else if (sh >= 64ULL) {
              if (op == hir::Opcode::kSha) {
                cg.asr(d, s1, 63U);
              } else {
                cg.movz(d, 0U);
              }
              CommitGpr(dst, d);
            } else {
              const auto sh32 = static_cast<std::uint32_t>(sh);
              if (op == hir::Opcode::kShl) {
                cg.lsl(d, s1, sh32);
              } else if (op == hir::Opcode::kShr) {
                cg.lsr(d, s1, sh32);
              } else {
                cg.asr(d, s1, sh32);
              }
              CommitGpr(dst, d);
            }
            return true;
          }
          const XReg s2 = LoadGpr64(rhs, cg.x17);
          ScopedTempGpr tg(*this, RegBit(s1) | RegBit(s2) | RegBit(d), 0U);
          if (op == hir::Opcode::kShl) {
            cg.lslv(tg.X(), s1, s2);
            cg.cmp(s2, 64U);
            cg.csel(d, cg.xzr, tg.X(), HS);
          } else if (op == hir::Opcode::kShr) {
            cg.lsrv(tg.X(), s1, s2);
            cg.cmp(s2, 64U);
            cg.csel(d, cg.xzr, tg.X(), HS);
          } else {
            cg.asrv(tg.X(), s1, s2);
            cg.asr(cg.x16, s1, 63U);
            cg.cmp(s2, 64U);
            cg.csel(d, cg.x16, tg.X(), HS);
          }
          CommitGpr(dst, d);
        } else {
          const WReg s1 = LoadGpr32(lhs, cg.w16);
          const WReg d = DestGpr32(dst, cg.w16);
          if (dst->type == hir::TypeName::kInt32 && rhs->IsConstant()) {
            const std::uint64_t sh = rhs->ConstantMaskedUint64();
            if (sh == 0ULL) {
              CommitGpr32(dst, s1);
            } else if (sh >= 32ULL) {
              if (op == hir::Opcode::kSha) {
                cg.asr(d, s1, 31U);
              } else {
                cg.movz(d, 0U);
              }
              CommitGpr32(dst, d);
            } else {
              const auto sh32 = static_cast<std::uint32_t>(sh);
              if (op == hir::Opcode::kShl) {
                cg.lsl(d, s1, sh32);
              } else if (op == hir::Opcode::kShr) {
                cg.lsr(d, s1, sh32);
              } else {
                cg.asr(d, s1, sh32);
              }
              CommitGpr32(dst, d);
            }
            return true;
          }
          const WReg s2 = LoadGpr32(rhs, cg.w17);
          ScopedTempGpr tg(*this, RegBit(s1) | RegBit(s2) | RegBit(d), 0U);
          if (op == hir::Opcode::kShl) {
            cg.lslv(tg.W(), s1, s2);
            cg.cmp(s2, bits);
            cg.csel(d, cg.wzr, tg.W(), HS);
          } else if (op == hir::Opcode::kShr) {
            ZeroExtendSmallIntTo32(cg, dst->type, cg.w16, s1);
            cg.lsrv(tg.W(), cg.w16, s2);
            cg.cmp(s2, bits);
            cg.csel(d, cg.wzr, tg.W(), HS);
          } else {
            SignExtendSmallIntTo32(cg, dst->type, cg.w16, s1);
            cg.asrv(tg.W(), cg.w16, s2);
            cg.asr(cg.w16, cg.w16, 31U);
            cg.cmp(s2, bits);
            cg.csel(d, cg.w16, tg.W(), HS);
          }
          MaskSmallInt(cg, dst->type, d);
          CommitGpr32(dst, d);
        }
        return true;
      }

      case hir::Opcode::kRotateLeft: {
        const hir::HIRValue* lhs = instr->src1.value;
        const hir::HIRValue* rhs = instr->src2.value;
        if (dst->type == hir::TypeName::kInt64) {
          const XReg s1 = LoadGpr64(lhs, cg.x16);
          const XReg d = DestGpr64(dst, cg.x16);
          if (rhs->IsConstant()) {
            const auto sh = static_cast<std::uint32_t>(rhs->ConstantMaskedUint64() & 63ULL);
            if (sh == 0U) {
              CommitGpr(dst, s1);
            } else {
              cg.ror(d, s1, 64U - sh);
              CommitGpr(dst, d);
            }
          } else {
            const XReg s2 = LoadGpr64(rhs, cg.x17);
            cg.neg(cg.x17, s2);
            cg.rorv(d, s1, cg.x17);
            CommitGpr(dst, d);
          }
        } else if (dst->type == hir::TypeName::kInt32) {
          const WReg s1 = LoadGpr32(lhs, cg.w16);
          const WReg d = DestGpr32(dst, cg.w16);
          if (rhs->IsConstant()) {
            const auto sh = static_cast<std::uint32_t>(rhs->ConstantMaskedUint64() & 31ULL);
            if (sh == 0U) {
              CommitGpr32(dst, s1);
            } else {
              cg.ror(d, s1, 32U - sh);
              CommitGpr32(dst, d);
            }
          } else {
            const WReg s2 = LoadGpr32(rhs, cg.w17);
            cg.neg(cg.w17, s2);
            cg.rorv(d, s1, cg.w17);
            CommitGpr32(dst, d);
          }
        } else {
          // C-7: Width-masked 8/16-bit rotate left (safe when dst is spilled to w16).
          const std::uint32_t bits = hir::TypeBitSize(dst->type);
          const WReg s1 = LoadGpr32(lhs, cg.w16);
          ZeroExtendSmallIntTo32(cg, dst->type, cg.w16, s1);
          if (rhs->IsConstant()) {
            const auto sh = static_cast<std::uint32_t>(rhs->ConstantMaskedUint64() & (bits - 1U));
            const WReg d = DestGpr32(dst, cg.w16);
            if (sh == 0U) {
              if (d.getIdx() != a64::reg_idx_scratch0) {
                cg.mov(d, cg.w16);
              }
            } else {
              cg.lsl(cg.w17, cg.w16, sh);
              cg.lsr(cg.w16, cg.w16, bits - sh);
              cg.orr(d, cg.w17, cg.w16);
              MaskSmallInt(cg, dst->type, d);
            }
            CommitGpr32(dst, d);
          } else {
            ScopedTempGpr tg_val(*this, 0U, 0U);
            ScopedTempGpr tg_sh(*this, RegBit(tg_val.X()), 1U);
            cg.mov(tg_val.W(), cg.w16);
            const WReg s2 = LoadGpr32(rhs, cg.w17);
            cg.and_(tg_sh.W(), s2, bits - 1U);
            cg.lslv(cg.w16, tg_val.W(), tg_sh.W());
            cg.mov(cg.w17, bits);
            cg.sub(cg.w17, cg.w17, tg_sh.W());
            cg.lsrv(cg.w17, tg_val.W(), cg.w17);
            const WReg d = DestGpr32(dst, cg.w16);
            cg.orr(d, cg.w16, cg.w17);
            MaskSmallInt(cg, dst->type, d);
            CommitGpr32(dst, d);
          }
        }
        return true;
      }

      case hir::Opcode::kCountLeadingZeros: {
        const hir::HIRValue* src = instr->src1.value;
        const WReg d = DestGpr32(dst, cg.w16);
        if (src->type == hir::TypeName::kInt64) {
          const XReg s = LoadGpr64(src, cg.x16);
          cg.clz(XRegFor(d.getIdx()), s);
        } else {
          const WReg s = LoadGpr32(src, cg.w16);
          cg.clz(d, s);
          if (src->type == hir::TypeName::kInt8) {
            cg.sub(d, d, 24U);
          } else if (src->type == hir::TypeName::kInt16) {
            cg.sub(d, d, 16U);
          }
        }
        CommitGpr32(dst, d);
        return true;
      }

      case hir::Opcode::kPopCount: {
        const hir::HIRValue* src = instr->src1.value;
        const WReg d = DestGpr32(dst, cg.w16);
        if (features_.feat_cssc) {
          if (src->type == hir::TypeName::kInt64) {
            EmitCsscCnt(XRegFor(d.getIdx()), LoadGpr64(src, cg.x16));
          } else {
            ZeroExtendSmallIntTo32(cg, src->type, cg.w16, LoadGpr32(src, cg.w16));
            EmitCsscCnt(d, cg.w16);
          }
        } else {
          ScopedTempVec tv(*this, 0U, 0U);
          if (src->type == hir::TypeName::kInt64) {
            cg.fmov(tv.D(), LoadGpr64(src, cg.x16));
            cg.cnt(tv.V().b8, tv.V().b8);
            cg.addv(BReg(tv.Idx()), tv.V().b8);
            cg.umov(d, tv.V().b[0]);
          } else {
            ZeroExtendSmallIntTo32(cg, src->type, cg.w16, LoadGpr32(src, cg.w16));
            cg.fmov(tv.S(), cg.w16);
            cg.cnt(tv.V().b8, tv.V().b8);
            cg.addv(BReg(tv.Idx()), tv.V().b8);
            cg.umov(d, tv.V().b[0]);
          }
        }
        CommitGpr32(dst, d);
        return true;
      }

      case hir::Opcode::kSelect: {
        const hir::HIRValue* cond = instr->src1.value;
        const hir::HIRValue* tval = instr->src2.value;
        const hir::HIRValue* fval = instr->src3.value;
        if (hir::IsIntegerType(dst->type)) {
          // CPU-OPT-11: Lower integer min/max Select(Compare*, a, b) to single-cycle FEAT_CSSC
          // SMIN/SMAX/UMIN/UMAX (0 flags, 0 temp GPRs, elides single-use Compare*!).
          if (features_.feat_cssc) {
            const a64::A64Emitter::SelectMinMaxMatch mm = a64::A64Emitter::MatchSelectMinMax(instr);
            if (mm.kind != a64::A64Emitter::SelectMinMaxKind::kNone) {
              if (dst->type == hir::TypeName::kInt64) {
                const XReg vt = LoadGpr64(tval, cg.x16);
                const XReg vf = LoadGpr64(fval, cg.x17);
                const XReg d = DestGpr64(dst, cg.x16);
                switch (mm.kind) {
                  case a64::A64Emitter::SelectMinMaxKind::kSmin:
                    EmitCsscSmin(d, vt, vf);
                    break;
                  case a64::A64Emitter::SelectMinMaxKind::kSmax:
                    EmitCsscSmax(d, vt, vf);
                    break;
                  case a64::A64Emitter::SelectMinMaxKind::kUmin:
                    EmitCsscUmin(d, vt, vf);
                    break;
                  case a64::A64Emitter::SelectMinMaxKind::kUmax:
                    EmitCsscUmax(d, vt, vf);
                    break;
                  case a64::A64Emitter::SelectMinMaxKind::kNone:
                    break;
                }
                CommitGpr(dst, d);
                return true;
              }
              WReg vt = LoadGpr32(tval, cg.w16);
              WReg vf = LoadGpr32(fval, cg.w17);
              if (dst->type == hir::TypeName::kInt8 || dst->type == hir::TypeName::kInt16) {
                const bool is_signed = (mm.kind == a64::A64Emitter::SelectMinMaxKind::kSmin ||
                                        mm.kind == a64::A64Emitter::SelectMinMaxKind::kSmax);
                if (is_signed) {
                  SignExtendSmallIntTo32(cg, dst->type, cg.w16, vt);
                  SignExtendSmallIntTo32(cg, dst->type, cg.w17, vf);
                } else {
                  ZeroExtendSmallIntTo32(cg, dst->type, cg.w16, vt);
                  ZeroExtendSmallIntTo32(cg, dst->type, cg.w17, vf);
                }
                vt = cg.w16;
                vf = cg.w17;
              }
              const WReg d = DestGpr32(dst, cg.w16);
              switch (mm.kind) {
                case a64::A64Emitter::SelectMinMaxKind::kSmin:
                  EmitCsscSmin(d, vt, vf);
                  break;
                case a64::A64Emitter::SelectMinMaxKind::kSmax:
                  EmitCsscSmax(d, vt, vf);
                  break;
                case a64::A64Emitter::SelectMinMaxKind::kUmin:
                  EmitCsscUmin(d, vt, vf);
                  break;
                case a64::A64Emitter::SelectMinMaxKind::kUmax:
                  EmitCsscUmax(d, vt, vf);
                  break;
                case a64::A64Emitter::SelectMinMaxKind::kNone:
                  break;
              }
              MaskSmallInt(cg, dst->type, d);
              CommitGpr32(dst, d);
              return true;
            }
          }
          ScopedTempGpr tc(*this, 0U, 0U);
          if (cond->type == hir::TypeName::kInt64) {
            const XReg c = LoadGpr64(cond, tc.X());
            if (dst->type == hir::TypeName::kInt64) {
              const XReg vt = LoadGpr64(tval, cg.x16);
              const XReg vf = LoadGpr64(fval, cg.x17);
              const XReg d = DestGpr64(dst, cg.x16);
              cg.cmp(c, 0U);
              cg.csel(d, vt, vf, NE);
              CommitGpr(dst, d);
            } else {
              const WReg vt = LoadGpr32(tval, cg.w16);
              const WReg vf = LoadGpr32(fval, cg.w17);
              const WReg d = DestGpr32(dst, cg.w16);
              cg.cmp(c, 0U);
              cg.csel(d, vt, vf, NE);
              CommitGpr32(dst, d);
            }
          } else {
            const WReg c = LoadGpr32(cond, tc.W());
            if (dst->type == hir::TypeName::kInt64) {
              const XReg vt = LoadGpr64(tval, cg.x16);
              const XReg vf = LoadGpr64(fval, cg.x17);
              const XReg d = DestGpr64(dst, cg.x16);
              cg.cmp(c, 0U);
              cg.csel(d, vt, vf, NE);
              CommitGpr(dst, d);
            } else {
              const WReg vt = LoadGpr32(tval, cg.w16);
              const WReg vf = LoadGpr32(fval, cg.w17);
              const WReg d = DestGpr32(dst, cg.w16);
              cg.cmp(c, 0U);
              cg.csel(d, vt, vf, NE);
              CommitGpr32(dst, d);
            }
          }
        } else if (hir::IsFloatType(dst->type)) {
          ScopedTempVec tv0(*this, 0U, 0U);
          const VReg vt = LoadVec(tval, tv0.V());
          ScopedTempVec tv1(*this, RegBit(vt), 1U);
          const VReg vf = LoadVec(fval, tv1.V());
          ScopedTempVec tv2(*this, RegBit(vt) | RegBit(vf), 2U);
          const VReg d = DestVec(dst, tv2.V());
          if (cond->type == hir::TypeName::kInt64) {
            cg.cmp(LoadGpr64(cond, cg.x16), 0U);
          } else {
            cg.cmp(LoadGpr32(cond, cg.w16), 0U);
          }
          if (dst->type == hir::TypeName::kFloat64) {
            cg.fcsel(DRegFor(d.getIdx()), DRegFor(vt.getIdx()), DRegFor(vf.getIdx()), NE);
          } else {
            cg.fcsel(SRegFor(d.getIdx()), SRegFor(vt.getIdx()), SRegFor(vf.getIdx()), NE);
          }
          CommitVec(dst, d);
        } else {
          ScopedTempVec tv0(*this, 0U, 0U);
          const VReg vt = LoadVec(tval, tv0.V());
          ScopedTempVec tv1(*this, RegBit(vt), 1U);
          const VReg vf = LoadVec(fval, tv1.V());
          ScopedTempVec tvm(*this, RegBit(vt) | RegBit(vf), 2U);
          if (cond->type == hir::TypeName::kInt64) {
            cg.cmp(LoadGpr64(cond, cg.x16), 0U);
          } else {
            cg.cmp(LoadGpr32(cond, cg.w16), 0U);
          }
          cg.csetm(cg.w16, NE);
          cg.dup(tvm.V().s4, cg.w16);
          cg.bsl(tvm.V().b16, vt.b16, vf.b16);
          CommitVec(dst, tvm.V());
        }
        return true;
      }

      case hir::Opcode::kCompareEq:
      case hir::Opcode::kCompareNe:
      case hir::Opcode::kCompareSlt:
      case hir::Opcode::kCompareSle:
      case hir::Opcode::kCompareSgt:
      case hir::Opcode::kCompareSge:
      case hir::Opcode::kCompareUlt:
      case hir::Opcode::kCompareUle:
      case hir::Opcode::kCompareUgt:
      case hir::Opcode::kCompareUge: {
        EmitIntCmpFlags(instr);
        const WReg d = DestGpr32(dst, cg.w16);
        cg.cset(d, IntCompareToCond(op));
        CommitGpr32(dst, d);
        return true;
      }

      case hir::Opcode::kDidCarry:
      case hir::Opcode::kDidSaturate: {
        const WReg d = DestGpr32(dst, cg.w16);
        LoadFlagSlot(instr->src1.value, d);
        CommitGpr32(dst, d);
        return true;
      }

      case hir::Opcode::kExtractBit: {
        const hir::HIRValue* val = instr->src1.value;
        const hir::HIRValue* idx = instr->src2.value;
        const std::uint32_t src_bits = hir::TypeBitSize(val->type);
        const WReg d = DestGpr32(dst, cg.w16);
        if (idx->IsConstant()) {
          const std::uint64_t b = idx->ConstantMaskedUint64();
          if (b >= src_bits) {
            cg.movz(d, 0U);
          } else if (val->type == hir::TypeName::kInt64) {
            cg.ubfx(XRegFor(d.getIdx()), LoadGpr64(val, cg.x16), static_cast<std::uint32_t>(b), 1U);
          } else {
            cg.ubfx(d, LoadGpr32(val, cg.w16), static_cast<std::uint32_t>(b), 1U);
          }
          CommitGpr32(dst, d);
          return true;
        }
        if (val->type == hir::TypeName::kInt64) {
          const XReg s1 = LoadGpr64(val, cg.x16);
          const XReg s2 = LoadGpr64(idx, cg.x17);
          ScopedTempGpr tg(*this, RegBit(s1) | RegBit(s2) | RegBit(d), 0U);
          cg.lsrv(tg.X(), s1, s2);
          cg.and_(tg.W(), tg.W(), 1U);
          cg.cmp(s2, src_bits);
          cg.csel(d, cg.wzr, tg.W(), HS);
        } else {
          const WReg s1 = LoadGpr32(val, cg.w16);
          const WReg s2 = LoadGpr32(idx, cg.w17);
          ScopedTempGpr tg(*this, RegBit(s1) | RegBit(s2) | RegBit(d), 0U);
          cg.lsrv(tg.W(), s1, s2);
          cg.and_(tg.W(), tg.W(), 1U);
          cg.cmp(s2, src_bits);
          cg.csel(d, cg.wzr, tg.W(), HS);
        }
        CommitGpr32(dst, d);
        return true;
      }

      case hir::Opcode::kSetBit: {
        const hir::HIRValue* val = instr->src1.value;
        const hir::HIRValue* idx = instr->src2.value;
        const hir::HIRValue* bit = instr->src3.value;
        const std::uint32_t bits = hir::TypeBitSize(dst->type);
        if (dst->type == hir::TypeName::kInt64) {
          const XReg s1 = LoadGpr64(val, cg.x16);
          const XReg s2 = LoadGpr64(idx, cg.x17);
          ScopedTempGpr tb(*this, RegBit(s1) | RegBit(s2), 0U);
          ScopedTempGpr tm(*this, RegBit(s1) | RegBit(s2) | RegBit(tb.X()), 1U);
          const WReg br = LoadGpr32(bit, tb.W());
          const XReg d = DestGpr64(dst, cg.x16);
          cg.mov(tm.X(), 1U);
          cg.lslv(tm.X(), tm.X(), s2);
          cg.cmp(s2, 64U);
          cg.csel(tm.X(), cg.xzr, tm.X(), HS);
          cg.bic(cg.x16, s1, tm.X());
          cg.orr(cg.x17, s1, tm.X());
          cg.cmp(br, 0U);
          cg.csel(d, cg.x17, cg.x16, NE);
          CommitGpr(dst, d);
        } else {
          const WReg s1 = LoadGpr32(val, cg.w16);
          const WReg s2 = LoadGpr32(idx, cg.w17);
          ScopedTempGpr tb(*this, RegBit(s1) | RegBit(s2), 0U);
          ScopedTempGpr tm(*this, RegBit(s1) | RegBit(s2) | RegBit(tb.W()), 1U);
          const WReg br = LoadGpr32(bit, tb.W());
          const WReg d = DestGpr32(dst, cg.w16);
          cg.mov(tm.W(), 1U);
          cg.lslv(tm.W(), tm.W(), s2);
          cg.cmp(s2, bits);
          cg.csel(tm.W(), cg.wzr, tm.W(), HS);
          cg.bic(cg.w16, s1, tm.W());
          cg.orr(cg.w17, s1, tm.W());
          cg.cmp(br, 0U);
          cg.csel(d, cg.w17, cg.w16, NE);
          MaskSmallInt(cg, dst->type, d);
          CommitGpr32(dst, d);
        }
        return true;
      }

      case hir::Opcode::kBitfieldExtract: {
        // CPU-OPT-1: Single-instruction ARM64 UBFM (UBFX / UBFIZ / LSL / LSR)!
        const hir::HIRValue* src = instr->src1.value;
        const hir::BitfieldImm bf = hir::UnpackBitfieldImm(instr->src2.imm_u64);
        const std::uint32_t width_bits = hir::TypeBitSize(dst->type);
        if (dst->type == hir::TypeName::kInt64) {
          const XReg s = LoadGpr64(src, cg.x16);
          const XReg d = DestGpr64(dst, cg.x16);
          if (bf.src_lsb == 0U && bf.dst_lsb == 0U && bf.width == width_bits) {
            if (d.getIdx() != s.getIdx()) {
              cg.mov(d, s);
            }
          } else if (bf.dst_lsb == 0U) {
            cg.ubfx(d, s, bf.src_lsb, bf.width);
          } else if (bf.src_lsb == 0U) {
            cg.ubfiz(d, s, bf.dst_lsb, bf.width);
          } else {
            cg.ubfx(d, s, bf.src_lsb, bf.width);
            cg.lsl(d, d, bf.dst_lsb);
          }
          CommitGpr(dst, d);
        } else {
          const WReg s = LoadGpr32(src, cg.w16);
          const WReg d = DestGpr32(dst, cg.w16);
          if (bf.src_lsb == 0U && bf.dst_lsb == 0U && bf.width == width_bits) {
            if (d.getIdx() != s.getIdx()) {
              cg.mov(d, s);
            }
          } else if (bf.dst_lsb == 0U) {
            cg.ubfx(d, s, bf.src_lsb, bf.width);
          } else if (bf.src_lsb == 0U) {
            cg.ubfiz(d, s, bf.dst_lsb, bf.width);
          } else {
            cg.ubfx(d, s, bf.src_lsb, bf.width);
            cg.lsl(d, d, bf.dst_lsb);
          }
          CommitGpr32(dst, d);
        }
        return true;
      }

      case hir::Opcode::kBitfieldInsert: {
        // CPU-OPT-1: Single-instruction ARM64 BFM (BFI / BFXIL) preserving untouched dst_base bits!
        const hir::HIRValue* base_val = instr->src1.value;
        const hir::HIRValue* src_val = instr->src2.value;
        const hir::BitfieldImm bf = hir::UnpackBitfieldImm(instr->src3.imm_u64);
        const std::uint32_t width_bits = hir::TypeBitSize(dst->type);
        if (dst->type == hir::TypeName::kInt64) {
          const XReg base = LoadGpr64(base_val, cg.x16);
          XReg src = LoadGpr64(src_val, cg.x17);
          const XReg d = DestGpr64(dst, cg.x16);
          if (bf.src_lsb == 0U && bf.dst_lsb == 0U && bf.width == width_bits) {
            if (d.getIdx() != src.getIdx()) {
              cg.mov(d, src);
            }
          } else {
            // Guard d == src aliasing (including promoted destination aliasing src!).
            if (d.getIdx() == src.getIdx() && d.getIdx() != base.getIdx()) {
              cg.mov(cg.x17, src);
              src = cg.x17;
            }
            if (d.getIdx() != base.getIdx()) {
              cg.mov(d, base);
            }
            if (bf.dst_lsb == 0U) {
              cg.bfxil(d, src, bf.src_lsb, bf.width);
            } else if (bf.src_lsb == 0U) {
              cg.bfi(d, src, bf.dst_lsb, bf.width);
            } else {
              cg.ubfx(cg.x17, src, bf.src_lsb, bf.width);
              cg.bfi(d, cg.x17, bf.dst_lsb, bf.width);
            }
          }
          CommitGpr(dst, d);
        } else {
          const WReg base = LoadGpr32(base_val, cg.w16);
          WReg src = LoadGpr32(src_val, cg.w17);
          const WReg d = DestGpr32(dst, cg.w16);
          if (bf.src_lsb == 0U && bf.dst_lsb == 0U && bf.width == width_bits) {
            if (d.getIdx() != src.getIdx()) {
              cg.mov(d, src);
            }
          } else {
            if (d.getIdx() == src.getIdx() && d.getIdx() != base.getIdx()) {
              cg.mov(cg.w17, src);
              src = cg.w17;
            }
            if (d.getIdx() != base.getIdx()) {
              cg.mov(d, base);
            }
            if (bf.dst_lsb == 0U) {
              cg.bfxil(d, src, bf.src_lsb, bf.width);
            } else if (bf.src_lsb == 0U) {
              cg.bfi(d, src, bf.dst_lsb, bf.width);
            } else {
              cg.ubfx(cg.w17, src, bf.src_lsb, bf.width);
              cg.bfi(d, cg.w17, bf.dst_lsb, bf.width);
            }
          }
          CommitGpr32(dst, d);
        }
        return true;
      }

      default:
        return false;
    }
  }

  void EmitIntCmpFlags(const hir::HIRInstr* cmp_instr) {
    CodeGenerator& cg = *cg_;
    const hir::HIRValue* lhs = cmp_instr->src1.value;
    const hir::HIRValue* rhs = cmp_instr->src2.value;
    if (lhs->type == hir::TypeName::kInt64) {
      const XReg s1 = LoadGpr64(lhs, cg.x16);
      if (rhs->IsConstant()) {
        const std::uint64_t u = rhs->ConstantUint64();
        if (u <= 4095ULL) {
          cg.cmp(s1, static_cast<std::uint32_t>(u));
          return;
        }
      }
      cg.cmp(s1, LoadGpr64(rhs, cg.x17));
    } else if (lhs->type == hir::TypeName::kInt32) {
      const WReg s1 = LoadGpr32(lhs, cg.w16);
      if (rhs->IsConstant()) {
        const std::uint32_t u = rhs->ConstantUint32();
        if (u <= 4095U) {
          cg.cmp(s1, u);
          return;
        }
      }
      cg.cmp(s1, LoadGpr32(rhs, cg.w17));
    } else {
      const WReg s1 = LoadGpr32(lhs, cg.w16);
      const WReg s2 = LoadGpr32(rhs, cg.w17);
      if (IsSignedCompare(cmp_instr->opcode)) {
        SignExtendSmallIntTo32(cg, lhs->type, cg.w16, s1);
        SignExtendSmallIntTo32(cg, rhs->type, cg.w17, s2);
      } else {
        ZeroExtendSmallIntTo32(cg, lhs->type, cg.w16, s1);
        ZeroExtendSmallIntTo32(cg, rhs->type, cg.w17, s2);
      }
      cg.cmp(cg.w16, cg.w17);
    }
  }

  // ---- Scalar FPU Lowering ----
  bool EmitFpu(const hir::HIRInstr* instr) {
    CodeGenerator& cg = *cg_;
    const hir::Opcode op = instr->opcode;
    const hir::HIRValue* dst = instr->dest;

    switch (op) {
      case hir::Opcode::kFpAdd:
      case hir::Opcode::kFpSub:
      case hir::Opcode::kFpMul:
      case hir::Opcode::kFpDiv:
      case hir::Opcode::kFpMin:
      case hir::Opcode::kFpMax: {
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s1 = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(s1), 1U);
        const VReg s2 = LoadVec(instr->src2.value, tv1.V());
        ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
        const VReg d = DestVec(dst, tv2.V());
        if (dst->type == hir::TypeName::kFloat64) {
          const DReg dn = DRegFor(d.getIdx());
          const DReg a = DRegFor(s1.getIdx());
          const DReg b = DRegFor(s2.getIdx());
          switch (op) {
            case hir::Opcode::kFpAdd:
              cg.fadd(dn, a, b);
              break;
            case hir::Opcode::kFpSub:
              cg.fsub(dn, a, b);
              break;
            case hir::Opcode::kFpMul:
              cg.fmul(dn, a, b);
              break;
            case hir::Opcode::kFpDiv:
              cg.fdiv(dn, a, b);
              break;
            case hir::Opcode::kFpMin:
              cg.fminnm(dn, a, b);
              break;
            case hir::Opcode::kFpMax:
              cg.fmaxnm(dn, a, b);
              break;
            default:
              break;
          }
        } else {
          const SReg dn = SRegFor(d.getIdx());
          const SReg a = SRegFor(s1.getIdx());
          const SReg b = SRegFor(s2.getIdx());
          switch (op) {
            case hir::Opcode::kFpAdd:
              cg.fadd(dn, a, b);
              break;
            case hir::Opcode::kFpSub:
              cg.fsub(dn, a, b);
              break;
            case hir::Opcode::kFpMul:
              cg.fmul(dn, a, b);
              break;
            case hir::Opcode::kFpDiv:
              cg.fdiv(dn, a, b);
              break;
            case hir::Opcode::kFpMin:
              cg.fminnm(dn, a, b);
              break;
            case hir::Opcode::kFpMax:
              cg.fmaxnm(dn, a, b);
              break;
            default:
              break;
          }
        }
        CommitVec(dst, d);
        return true;
      }

      case hir::Opcode::kFpMulAdd:
      case hir::Opcode::kFpMulSub: {
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s1 = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(s1), 1U);
        const VReg s2 = LoadVec(instr->src2.value, tv1.V());
        ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
        const VReg s3 = LoadVec(instr->src3.value, tv2.V());
        ScopedTempVec tv3(*this, RegBit(s1) | RegBit(s2) | RegBit(s3), 3U);
        const VReg d = DestVec(dst, tv3.V());
        if (dst->type == hir::TypeName::kFloat64) {
          if (op == hir::Opcode::kFpMulAdd) {
            cg.fmadd(DRegFor(d.getIdx()), DRegFor(s1.getIdx()), DRegFor(s2.getIdx()),
                     DRegFor(s3.getIdx()));
          } else {
            cg.fnmsub(DRegFor(d.getIdx()), DRegFor(s1.getIdx()), DRegFor(s2.getIdx()),
                      DRegFor(s3.getIdx()));
          }
        } else {
          if (op == hir::Opcode::kFpMulAdd) {
            cg.fmadd(SRegFor(d.getIdx()), SRegFor(s1.getIdx()), SRegFor(s2.getIdx()),
                     SRegFor(s3.getIdx()));
          } else {
            cg.fnmsub(SRegFor(d.getIdx()), SRegFor(s1.getIdx()), SRegFor(s2.getIdx()),
                      SRegFor(s3.getIdx()));
          }
        }
        CommitVec(dst, d);
        return true;
      }

      case hir::Opcode::kFpNeg:
      case hir::Opcode::kFpAbs:
      case hir::Opcode::kFpSqrt:
      case hir::Opcode::kFpRecip:
      case hir::Opcode::kFpRsqrt: {
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(s), 1U);
        const VReg d = DestVec(dst, tv1.V());
        const bool is_f64 = (dst->type == hir::TypeName::kFloat64);
        if (op == hir::Opcode::kFpNeg) {
          is_f64 ? cg.fneg(DRegFor(d.getIdx()), DRegFor(s.getIdx()))
                 : cg.fneg(SRegFor(d.getIdx()), SRegFor(s.getIdx()));
        } else if (op == hir::Opcode::kFpAbs) {
          is_f64 ? cg.fabs(DRegFor(d.getIdx()), DRegFor(s.getIdx()))
                 : cg.fabs(SRegFor(d.getIdx()), SRegFor(s.getIdx()));
        } else if (op == hir::Opcode::kFpSqrt) {
          is_f64 ? cg.fsqrt(DRegFor(d.getIdx()), DRegFor(s.getIdx()))
                 : cg.fsqrt(SRegFor(d.getIdx()), SRegFor(s.getIdx()));
        } else if (op == hir::Opcode::kFpRecip) {
          ScopedTempVec tv_one(*this, RegBit(s) | RegBit(d), 2U);
          if (is_f64) {
            cg.fmov(tv_one.D(), 1.0);
            cg.fdiv(DRegFor(d.getIdx()), tv_one.D(), DRegFor(s.getIdx()));
          } else {
            cg.fmov(tv_one.S(), 1.0);
            cg.fdiv(SRegFor(d.getIdx()), tv_one.S(), SRegFor(s.getIdx()));
          }
        } else {
          ScopedTempVec tv_one(*this, RegBit(s) | RegBit(d), 2U);
          if (is_f64) {
            cg.fsqrt(DRegFor(d.getIdx()), DRegFor(s.getIdx()));
            cg.fmov(tv_one.D(), 1.0);
            cg.fdiv(DRegFor(d.getIdx()), tv_one.D(), DRegFor(d.getIdx()));
          } else {
            cg.fsqrt(SRegFor(d.getIdx()), SRegFor(s.getIdx()));
            cg.fmov(tv_one.S(), 1.0);
            cg.fdiv(SRegFor(d.getIdx()), tv_one.S(), SRegFor(d.getIdx()));
          }
        }
        CommitVec(dst, d);
        return true;
      }

      case hir::Opcode::kFpCompareEq:
      case hir::Opcode::kFpCompareLt:
      case hir::Opcode::kFpCompareLe:
      case hir::Opcode::kFpCompareGt:
      case hir::Opcode::kFpCompareGe:
      case hir::Opcode::kFpCompareUnordered: {
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s1 = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(s1), 1U);
        const VReg s2 = LoadVec(instr->src2.value, tv1.V());
        const WReg d = DestGpr32(dst, cg.w16);
        if (instr->src1.value->type == hir::TypeName::kFloat64) {
          cg.fcmp(DRegFor(s1.getIdx()), DRegFor(s2.getIdx()));
        } else {
          cg.fcmp(SRegFor(s1.getIdx()), SRegFor(s2.getIdx()));
        }
        cg.cset(d, FpCompareToCond(op));
        CommitGpr32(dst, d);
        return true;
      }

      case hir::Opcode::kFpSelect: {
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg vc = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(vc), 1U);
        const VReg vt = LoadVec(instr->src2.value, tv1.V());
        ScopedTempVec tv2(*this, RegBit(vc) | RegBit(vt), 2U);
        const VReg vf = LoadVec(instr->src3.value, tv2.V());
        ScopedTempVec tv3(*this, RegBit(vc) | RegBit(vt) | RegBit(vf), 3U);
        const VReg d = DestVec(dst, tv3.V());
        if (instr->src1.value->type == hir::TypeName::kFloat64) {
          cg.fcmp(DRegFor(vc.getIdx()), 0.0);
        } else {
          cg.fcmp(SRegFor(vc.getIdx()), 0.0);
        }
        if (dst->type == hir::TypeName::kFloat64) {
          cg.fcsel(DRegFor(d.getIdx()), DRegFor(vt.getIdx()), DRegFor(vf.getIdx()), GE);
        } else {
          cg.fcsel(SRegFor(d.getIdx()), SRegFor(vt.getIdx()), SRegFor(vf.getIdx()), GE);
        }
        CommitVec(dst, d);
        return true;
      }

      case hir::Opcode::kFpIsNan: {
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s = LoadVec(instr->src1.value, tv0.V());
        const WReg d = DestGpr32(dst, cg.w16);
        if (instr->src1.value->type == hir::TypeName::kFloat64) {
          cg.fcmp(DRegFor(s.getIdx()), DRegFor(s.getIdx()));
        } else {
          cg.fcmp(SRegFor(s.getIdx()), SRegFor(s.getIdx()));
        }
        cg.cset(d, VS);
        CommitGpr32(dst, d);
        return true;
      }

      default:
        return false;
    }
  }

  // ---- Optimal NEON VMX128 Lowering ----
  bool EmitVec(const hir::HIRInstr* instr) {
    CodeGenerator& cg = *cg_;
    const hir::Opcode op = instr->opcode;
    const hir::HIRValue* dst = instr->dest;

    switch (op) {
      case hir::Opcode::kVecLoadConst: {
        ScopedTempVec tv(*this, 0U, 0U);
        const VReg d = DestVec(dst, tv.V());
        EmitLoadVec128Const(d, instr->src1.value->ConstantVec128());
        CommitVec(dst, d);
        return true;
      }

      case hir::Opcode::kVecSplat: {
        const hir::HIRValue* src = instr->src1.value;
        const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
        const auto src_lane = static_cast<std::uint32_t>(instr->src2.imm_u64);
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg d = DestVec(dst, tv0.V());
        if (src->type == hir::TypeName::kVec128) {
          ScopedTempVec tv_s(*this, RegBit(d), 1U);
          const VReg s = LoadVec(src, tv_s.V());
          switch (lane) {
            case hir::VecLaneType::kInt8:
            case hir::VecLaneType::kUint8:
              cg.dup(d.b16, s.b[src_lane & 15U]);
              break;
            case hir::VecLaneType::kInt16:
            case hir::VecLaneType::kUint16:
              cg.dup(d.h8, s.h[src_lane & 7U]);
              break;
            case hir::VecLaneType::kInt32:
            case hir::VecLaneType::kUint32:
            case hir::VecLaneType::kFloat32:
              cg.dup(d.s4, s.s[src_lane & 3U]);
              break;
            case hir::VecLaneType::kInt64:
            case hir::VecLaneType::kUint64:
            case hir::VecLaneType::kFloat64:
              cg.dup(d.d2, s.d[src_lane & 1U]);
              break;
          }
        } else if (hir::IsFloatType(src->type)) {
          ScopedTempVec tv_s(*this, RegBit(d), 1U);
          const VReg s = LoadVec(src, tv_s.V());
          src->type == hir::TypeName::kFloat64 ? cg.dup(d.d2, s.d[0]) : cg.dup(d.s4, s.s[0]);
        } else {
          switch (lane) {
            case hir::VecLaneType::kInt8:
            case hir::VecLaneType::kUint8:
              cg.dup(d.b16, LoadGpr32(src, cg.w16));
              break;
            case hir::VecLaneType::kInt16:
            case hir::VecLaneType::kUint16:
              cg.dup(d.h8, LoadGpr32(src, cg.w16));
              break;
            case hir::VecLaneType::kInt32:
            case hir::VecLaneType::kUint32:
            case hir::VecLaneType::kFloat32:
              cg.dup(d.s4, LoadGpr32(src, cg.w16));
              break;
            case hir::VecLaneType::kInt64:
            case hir::VecLaneType::kUint64:
            case hir::VecLaneType::kFloat64:
              cg.dup(d.d2, LoadGpr64(src, cg.x16));
              break;
          }
        }
        CommitVec(dst, d);
        return true;
      }

      case hir::Opcode::kVecExtract: {
        const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
        const auto idx = static_cast<std::uint32_t>(instr->src2.imm_u64);
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s = LoadVec(instr->src1.value, tv0.V());
        switch (lane) {
          case hir::VecLaneType::kInt8:
          case hir::VecLaneType::kUint8: {
            const WReg d = DestGpr32(dst, cg.w16);
            cg.umov(d, s.b[idx & 15U]);
            CommitGpr32(dst, d);
            break;
          }
          case hir::VecLaneType::kInt16:
          case hir::VecLaneType::kUint16: {
            const WReg d = DestGpr32(dst, cg.w16);
            cg.umov(d, s.h[idx & 7U]);
            CommitGpr32(dst, d);
            break;
          }
          case hir::VecLaneType::kInt32:
          case hir::VecLaneType::kUint32: {
            const WReg d = DestGpr32(dst, cg.w16);
            cg.umov(d, s.s[idx & 3U]);
            CommitGpr32(dst, d);
            break;
          }
          case hir::VecLaneType::kInt64:
          case hir::VecLaneType::kUint64: {
            const XReg d = DestGpr64(dst, cg.x16);
            cg.umov(d, s.d[idx & 1U]);
            CommitGpr(dst, d);
            break;
          }
          case hir::VecLaneType::kFloat32: {
            ScopedTempVec tvd(*this, RegBit(s), 1U);
            const VReg d = DestVec(dst, tvd.V());
            cg.dup(SRegFor(d.getIdx()), s.s[idx & 3U]);
            CommitVec(dst, d);
            break;
          }
          case hir::VecLaneType::kFloat64: {
            ScopedTempVec tvd(*this, RegBit(s), 1U);
            const VReg d = DestVec(dst, tvd.V());
            cg.dup(DRegFor(d.getIdx()), s.d[idx & 1U]);
            CommitVec(dst, d);
            break;
          }
        }
        return true;
      }

      case hir::Opcode::kVecInsert: {
        const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
        const auto idx = static_cast<std::uint32_t>(instr->src3.imm_u64);
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg sv = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(sv), 1U);
        const VReg d = DestVec(dst, tv1.V());
        if (d.getIdx() != sv.getIdx()) {
          cg.mov(d.b16, sv.b16);
        }
        if (hir::IsFloatType(instr->src2.value->type)) {
          ScopedTempVec tv2(*this, RegBit(sv) | RegBit(d), 2U);
          const VReg sc = LoadVec(instr->src2.value, tv2.V());
          if (instr->src2.value->type == hir::TypeName::kFloat64) {
            cg.ins(d.d[idx & 1U], sc.d[0]);
          } else {
            cg.ins(d.s[idx & 3U], sc.s[0]);
          }
        } else {
          switch (lane) {
            case hir::VecLaneType::kInt8:
            case hir::VecLaneType::kUint8:
              cg.ins(d.b[idx & 15U], LoadGpr32(instr->src2.value, cg.w16));
              break;
            case hir::VecLaneType::kInt16:
            case hir::VecLaneType::kUint16:
              cg.ins(d.h[idx & 7U], LoadGpr32(instr->src2.value, cg.w16));
              break;
            case hir::VecLaneType::kInt32:
            case hir::VecLaneType::kUint32:
            case hir::VecLaneType::kFloat32:
              cg.ins(d.s[idx & 3U], LoadGpr32(instr->src2.value, cg.w16));
              break;
            case hir::VecLaneType::kInt64:
            case hir::VecLaneType::kUint64:
            case hir::VecLaneType::kFloat64:
              cg.ins(d.d[idx & 1U], LoadGpr64(instr->src2.value, cg.x16));
              break;
          }
        }
        CommitVec(dst, d);
        return true;
      }

      case hir::Opcode::kVecPermute: {
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg v1 = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(v1), 1U);
        const VReg v2 = LoadVec(instr->src2.value, tv1.V());
        ScopedTempVec tvc(*this, RegBit(v1) | RegBit(v2), 2U);
        const VReg ctrl = LoadVec(instr->src3.value, tvc.V());
        ScopedTempVec tvi(*this, RegBit(v1) | RegBit(v2) | RegBit(ctrl), 3U);
        const VReg d = DestVec(dst, tvi.V());

        if (v1.getIdx() == v2.getIdx()) {
          cg.movi(tvi.V().b16, 0x0FU);
          cg.and_(tvi.V().b16, ctrl.b16, tvi.V().b16);
          cg.tbl(d.b16, v1.b16, 1U, tvi.V().b16);
        } else if (v2.getIdx() == v1.getIdx() + 1U) {
          cg.movi(tvi.V().b16, 0x1FU);
          cg.and_(tvi.V().b16, ctrl.b16, tvi.V().b16);
          cg.tbl(d.b16, VReg16BList(v1.b16, v2.b16), tvi.V().b16);
        } else {
          cg.movi(tvi.V().b16, 0x1FU);
          cg.and_(tvi.V().b16, ctrl.b16, tvi.V().b16);
          ScopedTempVecPair pair(*this, RegBit(v1) | RegBit(v2) | RegBit(tvi.V()) | RegBit(d));
          cg.mov(pair.First().b16, v1.b16);
          cg.mov(pair.Second().b16, v2.b16);
          cg.tbl(d.b16, VReg16BList(pair.First().b16, pair.Second().b16), tvi.V().b16);
        }
        CommitVec(dst, d);
        return true;
      }

      case hir::Opcode::kVecSwizzle: {
        const auto mask = static_cast<std::uint32_t>(instr->src2.imm_u64) & 0xFFU;
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tvd(*this, RegBit(s), 1U);
        const VReg d = DestVec(dst, tvd.V());

        // Single-instruction NEON fast paths for common Xbox 360 VMX128 swizzles!
        if (mask == 0xE4U) {
          if (d.getIdx() != s.getIdx()) {
            cg.mov(d.b16, s.b16);
          }
        } else if (mask == 0x00U || mask == 0x55U || mask == 0xAAU || mask == 0xFFU) {
          cg.dup(d.s4, s.s[mask & 3U]);
        } else if (mask == 0xB1U) {
          cg.rev64(d.s4, s.s4);
        } else {
          std::array<std::uint8_t, 16> tbl_ctrl{};
          for (std::uint32_t lane = 0U; lane < 4U; ++lane) {
            const auto src_word = static_cast<std::uint8_t>((mask >> (lane * 2U)) & 3U);
            const auto base_byte = static_cast<std::uint8_t>(src_word * 4U);
            tbl_ctrl[lane * 4U + 0U] = base_byte;
            tbl_ctrl[lane * 4U + 1U] = static_cast<std::uint8_t>(base_byte + 1U);
            tbl_ctrl[lane * 4U + 2U] = static_cast<std::uint8_t>(base_byte + 2U);
            tbl_ctrl[lane * 4U + 3U] = static_cast<std::uint8_t>(base_byte + 3U);
          }
          ScopedTempVec tvc(*this, RegBit(s) | RegBit(d), 2U);
          EmitLoadVec128Const(tvc.V(), hir::Vec128::FromBytes(tbl_ctrl));
          cg.tbl(d.b16, s.b16, 1U, tvc.V().b16);
        }
        CommitVec(dst, d);
        return true;
      }

      case hir::Opcode::kVecShiftLeft:
      case hir::Opcode::kVecShiftRight:
      case hir::Opcode::kVecShiftArithRight: {
        const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
        const hir::VecShiftMode mode = hir::UnpackVecShiftMode(instr->flags);

        if (mode == hir::VecShiftMode::kByte128 || mode == hir::VecShiftMode::kBit128) {
          if (module_has_vmx_fp_) {
            EnsureFpcrMode(a64::FpcrMode::kScalar);
          }
          const LiveSaveState live = ComputeLiveAcross(instr, true);
          {
            ScopedTempVec tv0(*this, 0U, 0U);
            const VReg s = LoadVec(instr->src1.value, tv0.V());
            EmitStoreStack128(QRegFor(s.getIdx()), helper_vec_arg_base_);
            if (instr->src2.value->type == hir::TypeName::kVec128) {
              ScopedTempVec tv1(*this, RegBit(s), 1U);
              cg.umov(cg.w17, LoadVec(instr->src2.value, tv1.V()).b[0]);
            } else {
              const WReg sh = LoadGpr32(instr->src2.value, cg.w17);
              if (sh.getIdx() != a64::reg_idx_scratch1) {
                cg.mov(cg.w17, sh);
              }
            }
            EmitStoreStack64(cg.x17, helper_scalar_arg_base_);
          }
          EmitSaveLiveRegs(live);

          EmitAddSpOffsetSafe(cg.x0, helper_vec_arg_base_);
          EmitAddSpOffsetSafe(cg.x1, helper_vec_arg_base_ + 16);
          EmitLoadStack64(cg.x2, helper_scalar_arg_base_);
          const std::uint32_t dir = (op == hir::Opcode::kVecShiftLeft)
                                        ? 0U
                                        : (op == hir::Opcode::kVecShiftRight ? 1U : 2U);
          cg.mov(cg.w3, dir);
          cg.mov(cg.w4, mode == hir::VecShiftMode::kBit128 ? 1U : 0U);
          EmitRelocMov64(16U, AotRelocKind::kRelocHelperAddr,
                         static_cast<std::uint64_t>(AotHelperId::kVecShift128Fn));
          cg.blr(cg.x16);

          EmitRestoreLiveRegs(live);
          {
            ScopedTempVec tvd(*this, 0U, 0U);
            const VReg d = DestVec(dst, tvd.V());
            EmitLoadStack128(QRegFor(d.getIdx()), helper_vec_arg_base_ + 16);
            CommitVec(dst, d);
          }
          return true;
        }

        // Per-lane shifts via NEON SSHL / USHL (with negated shift vector for right shifts).
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s1 = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(s1), 1U);
        VReg shv = tv1.V();
        if (instr->src2.value->type == hir::TypeName::kVec128) {
          const VReg raw_sh = LoadVec(instr->src2.value, tv1.V());
          if (raw_sh.getIdx() != tv1.Idx()) {
            cg.mov(tv1.V().b16, raw_sh.b16);
          }
        } else {
          const WReg shw = LoadGpr32(instr->src2.value, cg.w16);
          switch (lane) {
            case hir::VecLaneType::kInt8:
            case hir::VecLaneType::kUint8:
              cg.dup(shv.b16, shw);
              break;
            case hir::VecLaneType::kInt16:
            case hir::VecLaneType::kUint16:
              cg.dup(shv.h8, shw);
              break;
            case hir::VecLaneType::kInt32:
            case hir::VecLaneType::kUint32:
            case hir::VecLaneType::kFloat32:
              cg.dup(shv.s4, shw);
              break;
            case hir::VecLaneType::kInt64:
            case hir::VecLaneType::kUint64:
            case hir::VecLaneType::kFloat64:
              cg.dup(shv.d2, XRegFor(shw.getIdx()));
              break;
          }
        }
        ScopedTempVec tvd(*this, RegBit(s1) | RegBit(shv), 2U);
        const VReg d = DestVec(dst, tvd.V());
        const bool is_right = (op != hir::Opcode::kVecShiftLeft);
        const bool is_arith = (op == hir::Opcode::kVecShiftArithRight);

        auto mask_and_neg = [&](std::uint8_t lane_mask) {
          ScopedTempVec tvm(*this, RegBit(s1) | RegBit(shv) | RegBit(d), 3U);
          cg.movi(tvm.V().b16, lane_mask);
          cg.and_(shv.b16, shv.b16, tvm.V().b16);
          if (is_right) {
            if (lane_mask == 7U) {
              cg.neg(shv.b16, shv.b16);
            } else if (lane_mask == 15U) {
              cg.neg(shv.h8, shv.h8);
            } else if (lane_mask == 31U) {
              cg.neg(shv.s4, shv.s4);
            } else {
              cg.neg(shv.d2, shv.d2);
            }
          }
        };

        switch (lane) {
          case hir::VecLaneType::kInt8:
          case hir::VecLaneType::kUint8:
            mask_and_neg(7U);
            is_arith ? cg.sshl(d.b16, s1.b16, shv.b16) : cg.ushl(d.b16, s1.b16, shv.b16);
            break;
          case hir::VecLaneType::kInt16:
          case hir::VecLaneType::kUint16:
            mask_and_neg(15U);
            is_arith ? cg.sshl(d.h8, s1.h8, shv.h8) : cg.ushl(d.h8, s1.h8, shv.h8);
            break;
          case hir::VecLaneType::kInt32:
          case hir::VecLaneType::kUint32:
          case hir::VecLaneType::kFloat32:
            mask_and_neg(31U);
            is_arith ? cg.sshl(d.s4, s1.s4, shv.s4) : cg.ushl(d.s4, s1.s4, shv.s4);
            break;
          case hir::VecLaneType::kInt64:
          case hir::VecLaneType::kUint64:
          case hir::VecLaneType::kFloat64:
            mask_and_neg(63U);
            is_arith ? cg.sshl(d.d2, s1.d2, shv.d2) : cg.ushl(d.d2, s1.d2, shv.d2);
            break;
        }
        CommitVec(dst, d);
        return true;
      }

      case hir::Opcode::kVecAdd:
      case hir::Opcode::kVecSub: {
        const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
        const bool sat =
            hir::HasArithFlag(hir::UnpackVecArithFlags(instr->flags), hir::ArithFlags::kSaturate);
        const bool is_add = (op == hir::Opcode::kVecAdd);
        const bool track_sat = HasFlagConsumerOp(dst, hir::Opcode::kDidSaturate);
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s1 = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(s1), 1U);
        const VReg s2 = LoadVec(instr->src2.value, tv1.V());
        ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
        const VReg d = DestVec(dst, tv2.V());

        if (track_sat) {
          EmitMrsFpsr(cg.x16);
          cg.and_(cg.x16, cg.x16, ~(1ULL << 27U));
          EmitMsrFpsr(cg.x16);
        }
        switch (lane) {
          case hir::VecLaneType::kInt8:
            sat ? (is_add ? cg.sqadd(d.b16, s1.b16, s2.b16) : cg.sqsub(d.b16, s1.b16, s2.b16))
                : (is_add ? cg.add(d.b16, s1.b16, s2.b16) : cg.sub(d.b16, s1.b16, s2.b16));
            break;
          case hir::VecLaneType::kUint8:
            sat ? (is_add ? cg.uqadd(d.b16, s1.b16, s2.b16) : cg.uqsub(d.b16, s1.b16, s2.b16))
                : (is_add ? cg.add(d.b16, s1.b16, s2.b16) : cg.sub(d.b16, s1.b16, s2.b16));
            break;
          case hir::VecLaneType::kInt16:
            sat ? (is_add ? cg.sqadd(d.h8, s1.h8, s2.h8) : cg.sqsub(d.h8, s1.h8, s2.h8))
                : (is_add ? cg.add(d.h8, s1.h8, s2.h8) : cg.sub(d.h8, s1.h8, s2.h8));
            break;
          case hir::VecLaneType::kUint16:
            sat ? (is_add ? cg.uqadd(d.h8, s1.h8, s2.h8) : cg.uqsub(d.h8, s1.h8, s2.h8))
                : (is_add ? cg.add(d.h8, s1.h8, s2.h8) : cg.sub(d.h8, s1.h8, s2.h8));
            break;
          case hir::VecLaneType::kInt32:
            sat ? (is_add ? cg.sqadd(d.s4, s1.s4, s2.s4) : cg.sqsub(d.s4, s1.s4, s2.s4))
                : (is_add ? cg.add(d.s4, s1.s4, s2.s4) : cg.sub(d.s4, s1.s4, s2.s4));
            break;
          case hir::VecLaneType::kUint32:
            sat ? (is_add ? cg.uqadd(d.s4, s1.s4, s2.s4) : cg.uqsub(d.s4, s1.s4, s2.s4))
                : (is_add ? cg.add(d.s4, s1.s4, s2.s4) : cg.sub(d.s4, s1.s4, s2.s4));
            break;
          case hir::VecLaneType::kInt64:
            sat ? (is_add ? cg.sqadd(d.d2, s1.d2, s2.d2) : cg.sqsub(d.d2, s1.d2, s2.d2))
                : (is_add ? cg.add(d.d2, s1.d2, s2.d2) : cg.sub(d.d2, s1.d2, s2.d2));
            break;
          case hir::VecLaneType::kUint64:
            sat ? (is_add ? cg.uqadd(d.d2, s1.d2, s2.d2) : cg.uqsub(d.d2, s1.d2, s2.d2))
                : (is_add ? cg.add(d.d2, s1.d2, s2.d2) : cg.sub(d.d2, s1.d2, s2.d2));
            break;
          case hir::VecLaneType::kFloat32:
            is_add ? cg.fadd(d.s4, s1.s4, s2.s4) : cg.fsub(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kFloat64:
            is_add ? cg.fadd(d.d2, s1.d2, s2.d2) : cg.fsub(d.d2, s1.d2, s2.d2);
            break;
        }
        if (track_sat) {
          EmitMrsFpsr(cg.x16);
          cg.ubfx(cg.w16, cg.w16, 27U, 1U);
          StoreFlagSlot(dst, cg.w16);
        }
        CommitVec(dst, d);
        return true;
      }

      case hir::Opcode::kVecMul: {
        const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s1 = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(s1), 1U);
        const VReg s2 = LoadVec(instr->src2.value, tv1.V());
        ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
        const VReg d = DestVec(dst, tv2.V());
        switch (lane) {
          case hir::VecLaneType::kInt8:
          case hir::VecLaneType::kUint8:
            cg.mul(d.b16, s1.b16, s2.b16);
            break;
          case hir::VecLaneType::kInt16:
          case hir::VecLaneType::kUint16:
            cg.mul(d.h8, s1.h8, s2.h8);
            break;
          case hir::VecLaneType::kInt32:
          case hir::VecLaneType::kUint32:
            cg.mul(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kInt64:
          case hir::VecLaneType::kUint64:
            cg.umov(cg.x16, s1.d[0]);
            cg.umov(cg.x17, s2.d[0]);
            cg.mul(cg.x16, cg.x16, cg.x17);
            cg.ins(d.d[0], cg.x16);
            cg.umov(cg.x16, s1.d[1]);
            cg.umov(cg.x17, s2.d[1]);
            cg.mul(cg.x16, cg.x16, cg.x17);
            cg.ins(d.d[1], cg.x16);
            break;
          case hir::VecLaneType::kFloat32:
            cg.fmul(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kFloat64:
            cg.fmul(d.d2, s1.d2, s2.d2);
            break;
        }
        CommitVec(dst, d);
        return true;
      }

      case hir::Opcode::kVecMulAdd: {
        const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg a = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(a), 1U);
        const VReg b = LoadVec(instr->src2.value, tv1.V());
        ScopedTempVec tv2(*this, RegBit(a) | RegBit(b), 2U);
        const VReg c = LoadVec(instr->src3.value, tv2.V());
        ScopedTempVec tv_acc(*this, RegBit(a) | RegBit(b) | RegBit(c), 3U);
        const VReg d_pref = DestVec(dst, tv_acc.V());
        const VReg acc =
            (d_pref.getIdx() == a.getIdx() || d_pref.getIdx() == b.getIdx()) ? tv_acc.V() : d_pref;
        if (acc.getIdx() != c.getIdx()) {
          cg.mov(acc.b16, c.b16);
        }
        switch (lane) {
          case hir::VecLaneType::kInt8:
          case hir::VecLaneType::kUint8:
            cg.mla(acc.b16, a.b16, b.b16);
            break;
          case hir::VecLaneType::kInt16:
          case hir::VecLaneType::kUint16:
            cg.mla(acc.h8, a.h8, b.h8);
            break;
          case hir::VecLaneType::kInt32:
          case hir::VecLaneType::kUint32:
            cg.mla(acc.s4, a.s4, b.s4);
            break;
          case hir::VecLaneType::kFloat32:
            cg.fmla(acc.s4, a.s4, b.s4);
            break;
          case hir::VecLaneType::kFloat64:
            cg.fmla(acc.d2, a.d2, b.d2);
            break;
          default:
            return false;
        }
        CommitVec(dst, acc);
        return true;
      }

      case hir::Opcode::kVecNeg:
      case hir::Opcode::kVecAbs: {
        const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
        const bool is_neg = (op == hir::Opcode::kVecNeg);
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(s), 1U);
        const VReg d = DestVec(dst, tv1.V());
        switch (lane) {
          case hir::VecLaneType::kInt8:
          case hir::VecLaneType::kUint8:
            is_neg ? cg.neg(d.b16, s.b16) : cg.abs(d.b16, s.b16);
            break;
          case hir::VecLaneType::kInt16:
          case hir::VecLaneType::kUint16:
            is_neg ? cg.neg(d.h8, s.h8) : cg.abs(d.h8, s.h8);
            break;
          case hir::VecLaneType::kInt32:
          case hir::VecLaneType::kUint32:
            is_neg ? cg.neg(d.s4, s.s4) : cg.abs(d.s4, s.s4);
            break;
          case hir::VecLaneType::kInt64:
          case hir::VecLaneType::kUint64:
            is_neg ? cg.neg(d.d2, s.d2) : cg.abs(d.d2, s.d2);
            break;
          case hir::VecLaneType::kFloat32:
            is_neg ? cg.fneg(d.s4, s.s4) : cg.fabs(d.s4, s.s4);
            break;
          case hir::VecLaneType::kFloat64:
            is_neg ? cg.fneg(d.d2, s.d2) : cg.fabs(d.d2, s.d2);
            break;
        }
        CommitVec(dst, d);
        return true;
      }

      case hir::Opcode::kVecMin:
      case hir::Opcode::kVecMax: {
        const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
        const bool is_min = (op == hir::Opcode::kVecMin);
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s1 = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(s1), 1U);
        const VReg s2 = LoadVec(instr->src2.value, tv1.V());
        ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
        const VReg d = DestVec(dst, tv2.V());
        switch (lane) {
          case hir::VecLaneType::kInt8:
            is_min ? cg.smin(d.b16, s1.b16, s2.b16) : cg.smax(d.b16, s1.b16, s2.b16);
            break;
          case hir::VecLaneType::kUint8:
            is_min ? cg.umin(d.b16, s1.b16, s2.b16) : cg.umax(d.b16, s1.b16, s2.b16);
            break;
          case hir::VecLaneType::kInt16:
            is_min ? cg.smin(d.h8, s1.h8, s2.h8) : cg.smax(d.h8, s1.h8, s2.h8);
            break;
          case hir::VecLaneType::kUint16:
            is_min ? cg.umin(d.h8, s1.h8, s2.h8) : cg.umax(d.h8, s1.h8, s2.h8);
            break;
          case hir::VecLaneType::kInt32:
            is_min ? cg.smin(d.s4, s1.s4, s2.s4) : cg.smax(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kUint32:
            is_min ? cg.umin(d.s4, s1.s4, s2.s4) : cg.umax(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kInt64:
          case hir::VecLaneType::kUint64: {
            ScopedTempVec tvm(*this, RegBit(s1) | RegBit(s2) | RegBit(d), 3U);
            lane == hir::VecLaneType::kInt64 ? cg.cmgt(tvm.V().d2, s1.d2, s2.d2)
                                             : cg.cmhi(tvm.V().d2, s1.d2, s2.d2);
            is_min ? cg.bsl(tvm.V().b16, s2.b16, s1.b16) : cg.bsl(tvm.V().b16, s1.b16, s2.b16);
            if (d.getIdx() != tvm.Idx()) {
              cg.mov(d.b16, tvm.V().b16);
            }
            break;
          }
          case hir::VecLaneType::kFloat32:
            is_min ? cg.fminnm(d.s4, s1.s4, s2.s4) : cg.fmaxnm(d.s4, s1.s4, s2.s4);
            break;
          case hir::VecLaneType::kFloat64:
            is_min ? cg.fminnm(d.d2, s1.d2, s2.d2) : cg.fmaxnm(d.d2, s1.d2, s2.d2);
            break;
        }
        CommitVec(dst, d);
        return true;
      }

      case hir::Opcode::kVecAnd:
      case hir::Opcode::kVecAndNot:
      case hir::Opcode::kVecOr:
      case hir::Opcode::kVecXor: {
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s1 = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(s1), 1U);
        const VReg s2 = LoadVec(instr->src2.value, tv1.V());
        ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
        const VReg d = DestVec(dst, tv2.V());
        if (op == hir::Opcode::kVecAnd) {
          cg.and_(d.b16, s1.b16, s2.b16);
        } else if (op == hir::Opcode::kVecAndNot) {
          cg.bic(d.b16, s1.b16, s2.b16);
        } else if (op == hir::Opcode::kVecOr) {
          cg.orr(d.b16, s1.b16, s2.b16);
        } else {
          cg.eor(d.b16, s1.b16, s2.b16);
        }
        CommitVec(dst, d);
        return true;
      }

      case hir::Opcode::kVecNot: {
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(s), 1U);
        const VReg d = DestVec(dst, tv1.V());
        cg.not_(d.b16, s.b16);
        CommitVec(dst, d);
        return true;
      }

      case hir::Opcode::kVecSelect: {
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg mask = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(mask), 1U);
        const VReg tval = LoadVec(instr->src2.value, tv1.V());
        ScopedTempVec tv2(*this, RegBit(mask) | RegBit(tval), 2U);
        const VReg fval = LoadVec(instr->src3.value, tv2.V());
        ScopedTempVec tvd(*this, RegBit(mask) | RegBit(tval) | RegBit(fval), 3U);
        const VReg dp = DestVec(dst, tvd.V());
        const VReg out =
            (dp.getIdx() == tval.getIdx() || dp.getIdx() == fval.getIdx()) ? tvd.V() : dp;
        if (out.getIdx() != mask.getIdx()) {
          cg.mov(out.b16, mask.b16);
        }
        cg.bsl(out.b16, tval.b16, fval.b16);
        CommitVec(dst, out);
        return true;
      }

      case hir::Opcode::kVecCompareEq:
      case hir::Opcode::kVecCompareGt:
      case hir::Opcode::kVecCompareGe: {
        const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s1 = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(s1), 1U);
        const VReg s2 = LoadVec(instr->src2.value, tv1.V());
        ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
        const VReg d = DestVec(dst, tv2.V());
        if (op == hir::Opcode::kVecCompareEq) {
          switch (lane) {
            case hir::VecLaneType::kInt8:
            case hir::VecLaneType::kUint8:
              cg.cmeq(d.b16, s1.b16, s2.b16);
              break;
            case hir::VecLaneType::kInt16:
            case hir::VecLaneType::kUint16:
              cg.cmeq(d.h8, s1.h8, s2.h8);
              break;
            case hir::VecLaneType::kInt32:
            case hir::VecLaneType::kUint32:
              cg.cmeq(d.s4, s1.s4, s2.s4);
              break;
            case hir::VecLaneType::kInt64:
            case hir::VecLaneType::kUint64:
              cg.cmeq(d.d2, s1.d2, s2.d2);
              break;
            case hir::VecLaneType::kFloat32:
              cg.fcmeq(d.s4, s1.s4, s2.s4);
              break;
            case hir::VecLaneType::kFloat64:
              cg.fcmeq(d.d2, s1.d2, s2.d2);
              break;
          }
        } else if (op == hir::Opcode::kVecCompareGt) {
          switch (lane) {
            case hir::VecLaneType::kInt8:
              cg.cmgt(d.b16, s1.b16, s2.b16);
              break;
            case hir::VecLaneType::kUint8:
              cg.cmhi(d.b16, s1.b16, s2.b16);
              break;
            case hir::VecLaneType::kInt16:
              cg.cmgt(d.h8, s1.h8, s2.h8);
              break;
            case hir::VecLaneType::kUint16:
              cg.cmhi(d.h8, s1.h8, s2.h8);
              break;
            case hir::VecLaneType::kInt32:
              cg.cmgt(d.s4, s1.s4, s2.s4);
              break;
            case hir::VecLaneType::kUint32:
              cg.cmhi(d.s4, s1.s4, s2.s4);
              break;
            case hir::VecLaneType::kInt64:
              cg.cmgt(d.d2, s1.d2, s2.d2);
              break;
            case hir::VecLaneType::kUint64:
              cg.cmhi(d.d2, s1.d2, s2.d2);
              break;
            case hir::VecLaneType::kFloat32:
              cg.fcmgt(d.s4, s1.s4, s2.s4);
              break;
            case hir::VecLaneType::kFloat64:
              cg.fcmgt(d.d2, s1.d2, s2.d2);
              break;
          }
        } else {
          switch (lane) {
            case hir::VecLaneType::kInt8:
              cg.cmge(d.b16, s1.b16, s2.b16);
              break;
            case hir::VecLaneType::kUint8:
              cg.cmhs(d.b16, s1.b16, s2.b16);
              break;
            case hir::VecLaneType::kInt16:
              cg.cmge(d.h8, s1.h8, s2.h8);
              break;
            case hir::VecLaneType::kUint16:
              cg.cmhs(d.h8, s1.h8, s2.h8);
              break;
            case hir::VecLaneType::kInt32:
              cg.cmge(d.s4, s1.s4, s2.s4);
              break;
            case hir::VecLaneType::kUint32:
              cg.cmhs(d.s4, s1.s4, s2.s4);
              break;
            case hir::VecLaneType::kInt64:
              cg.cmge(d.d2, s1.d2, s2.d2);
              break;
            case hir::VecLaneType::kUint64:
              cg.cmhs(d.d2, s1.d2, s2.d2);
              break;
            case hir::VecLaneType::kFloat32:
              cg.fcmge(d.s4, s1.s4, s2.s4);
              break;
            case hir::VecLaneType::kFloat64:
              cg.fcmge(d.d2, s1.d2, s2.d2);
              break;
          }
        }
        CommitVec(dst, d);
        return true;
      }

      case hir::Opcode::kVecCompareCr6: {
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg m = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(m), 1U);
        const WReg d = DestGpr32(dst, cg.w17);
        cg.uminv(BReg(tv1.Idx()), m.b16);
        cg.umov(cg.w16, tv1.V().b[0]);
        cg.cmp(cg.w16, 0xFFU);
        cg.cset(d, EQ);
        cg.lsl(d, d, 3U);
        cg.umaxv(BReg(tv1.Idx()), m.b16);
        cg.umov(cg.w16, tv1.V().b[0]);
        cg.cmp(cg.w16, 0U);
        cg.cset(cg.w16, EQ);
        cg.orr(d, d, cg.w16, LSL, 1U);
        CommitGpr32(dst, d);
        return true;
      }

      case hir::Opcode::kVecDotProduct3:
      case hir::Opcode::kVecDotProduct4: {
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg a = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(a), 1U);
        const VReg b = LoadVec(instr->src2.value, tv1.V());
        ScopedTempVec tv2(*this, RegBit(a) | RegBit(b), 2U);
        const VReg d = DestVec(dst, tv2.V());
        cg.fmul(d.s4, a.s4, b.s4);
        if (op == hir::Opcode::kVecDotProduct3) {
          cg.ins(d.s[3], cg.wzr);
        }
        // Two pairwise faddp instructions already broadcast (p0+p1)+(p2+p3) to all 4 lanes:
        //   after 1st faddp: [p0+p1, p2+p3, p0+p1, p2+p3]
        //   after 2nd faddp: [sum,   sum,   sum,   sum  ]  (eliminates redundant dup!)
        cg.faddp(d.s4, d.s4, d.s4);
        cg.faddp(d.s4, d.s4, d.s4);
        CommitVec(dst, d);
        return true;
      }

      case hir::Opcode::kVecFloor:
      case hir::Opcode::kVecCeil:
      case hir::Opcode::kVecTrunc:
      case hir::Opcode::kVecRound:
      case hir::Opcode::kVecRecip:
      case hir::Opcode::kVecRsqrt: {
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(s), 1U);
        const VReg d = DestVec(dst, tv1.V());
        switch (op) {
          case hir::Opcode::kVecFloor:
            cg.frintm(d.s4, s.s4);
            break;
          case hir::Opcode::kVecCeil:
            cg.frintp(d.s4, s.s4);
            break;
          case hir::Opcode::kVecTrunc:
            cg.frintz(d.s4, s.s4);
            break;
          case hir::Opcode::kVecRound:
            cg.frintn(d.s4, s.s4);
            break;
          case hir::Opcode::kVecRecip: {
            if (features_.feat_rpres && features_.feat_afp) {
              // Apple Silicon M4..M6 FEAT_RPRES (with FPCR.AH=1 set by EmitSyncVmxFpcr) upgrades
              // NEON FRECPE to 12-bit mantissa precision, matching Xenon VMX128 vrefp in 1 insn!
              cg.frecpe(d.s4, s.s4);
            } else {
              ScopedTempVec tv_one(*this, RegBit(s) | RegBit(d), 2U);
              EmitLoadVec128Const(tv_one.V(), hir::Vec128::SplatF32(1.0F));
              cg.fdiv(d.s4, tv_one.V().s4, s.s4);
            }
            break;
          }
          case hir::Opcode::kVecRsqrt: {
            if (features_.feat_rpres && features_.feat_afp) {
              // Apple Silicon M4..M6 FEAT_RPRES (with FPCR.AH=1) upgrades NEON FRSQRTE to 12-bit
              // mantissa precision, matching Xenon VMX128 vrsqrtefp in 1 instruction!
              cg.frsqrte(d.s4, s.s4);
            } else {
              ScopedTempVec tv_one(*this, RegBit(s) | RegBit(d), 2U);
              EmitLoadVec128Const(tv_one.V(), hir::Vec128::SplatF32(1.0F));
              cg.fsqrt(d.s4, s.s4);
              cg.fdiv(d.s4, tv_one.V().s4, d.s4);
            }
            break;
          }
          default:
            break;
        }
        CommitVec(dst, d);
        return true;
      }

      case hir::Opcode::kVecLog2:
      case hir::Opcode::kVecExp2: {
        if (module_has_vmx_fp_) {
          EnsureFpcrMode(a64::FpcrMode::kScalar);
        }
        const LiveSaveState live = ComputeLiveAcross(instr, true);
        {
          ScopedTempVec tv0(*this, 0U, 0U);
          EmitStoreStack128(QRegFor(LoadVec(instr->src1.value, tv0.V()).getIdx()),
                            helper_vec_arg_base_);
        }
        EmitSaveLiveRegs(live);
        cg.mov(cg.x0, cg.x19);
        EmitAddSpOffsetSafe(cg.x1, helper_vec_arg_base_);
        EmitAddSpOffsetSafe(cg.x2, helper_vec_arg_base_ + 16);
        cg.mov(cg.w3, features_.feat_afp ? 1U : 0U);
        EmitRelocMov64(
            16U, AotRelocKind::kRelocHelperAddr,
            static_cast<std::uint64_t>(op == hir::Opcode::kVecLog2 ? AotHelperId::kVecLog2Fn
                                                                   : AotHelperId::kVecExp2Fn));
        cg.blr(cg.x16);
        EmitRestoreLiveRegs(live);
        {
          ScopedTempVec tvd(*this, 0U, 0U);
          const VReg d = DestVec(dst, tvd.V());
          EmitLoadStack128(QRegFor(d.getIdx()), helper_vec_arg_base_ + 16);
          CommitVec(dst, d);
        }
        return true;
      }

      case hir::Opcode::kVecConvertI2F:
      case hir::Opcode::kVecConvertF2I: {
        const hir::ArithFlags arith = hir::UnpackVecArithFlags(instr->flags);
        const std::uint8_t shift = hir::UnpackVecConvertShift(instr->flags);
        const bool is_u = hir::HasArithFlag(arith, hir::ArithFlags::kUnsigned);
        ScopedTempVec tv0(*this, 0U, 0U);
        const VReg s = LoadVec(instr->src1.value, tv0.V());
        ScopedTempVec tv1(*this, RegBit(s), 1U);
        const VReg d = DestVec(dst, tv1.V());
        if (op == hir::Opcode::kVecConvertI2F) {
          if (shift > 0U && shift <= 32U) {
            is_u ? cg.ucvtf(d.s4, s.s4, shift) : cg.scvtf(d.s4, s.s4, shift);
          } else {
            is_u ? cg.ucvtf(d.s4, s.s4) : cg.scvtf(d.s4, s.s4);
          }
        } else {
          if (shift > 0U && shift <= 32U) {
            is_u ? cg.fcvtzu(d.s4, s.s4, shift) : cg.fcvtzs(d.s4, s.s4, shift);
          } else {
            is_u ? cg.fcvtzu(d.s4, s.s4) : cg.fcvtzs(d.s4, s.s4);
          }
        }
        CommitVec(dst, d);
        return true;
      }

      case hir::Opcode::kVecPack: {
        const auto pack_type = static_cast<hir::PackType>(instr->flags & 0xFFU);
        const bool track_sat = HasFlagConsumerOp(dst, hir::Opcode::kDidSaturate);
        if (pack_type == hir::PackType::kInt8Saturate ||
            pack_type == hir::PackType::kUint8Saturate ||
            pack_type == hir::PackType::kInt16Saturate ||
            pack_type == hir::PackType::kUint16Saturate || pack_type == hir::PackType::kUint8Wrap ||
            pack_type == hir::PackType::kUint16Wrap) {
          ScopedTempVec tv0(*this, 0U, 0U);
          const VReg s1 = LoadVec(instr->src1.value, tv0.V());
          ScopedTempVec tv1(*this, RegBit(s1), 1U);
          const VReg s2 = LoadVec(instr->src2.value, tv1.V());
          ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
          const VReg dp = DestVec(dst, tv2.V());
          const VReg d = (dp.getIdx() == s2.getIdx()) ? tv2.V() : dp;
          if (track_sat) {
            EmitMrsFpsr(cg.x16);
            cg.and_(cg.x16, cg.x16, ~(1ULL << 27U));
            EmitMsrFpsr(cg.x16);
          }
          switch (pack_type) {
            case hir::PackType::kInt8Saturate:
              cg.sqxtn(d.b8, s1.h8);
              cg.sqxtn2(d.b16, s2.h8);
              break;
            case hir::PackType::kUint8Saturate:
              cg.sqxtun(d.b8, s1.h8);
              cg.sqxtun2(d.b16, s2.h8);
              break;
            case hir::PackType::kInt16Saturate:
              cg.sqxtn(d.h4, s1.s4);
              cg.sqxtn2(d.h8, s2.s4);
              break;
            case hir::PackType::kUint16Saturate:
              cg.sqxtun(d.h4, s1.s4);
              cg.sqxtun2(d.h8, s2.s4);
              break;
            case hir::PackType::kUint8Wrap:
              cg.xtn(d.b8, s1.h8);
              cg.xtn2(d.b16, s2.h8);
              break;
            case hir::PackType::kUint16Wrap:
              cg.xtn(d.h4, s1.s4);
              cg.xtn2(d.h8, s2.s4);
              break;
            default:
              break;
          }
          if (track_sat) {
            EmitMrsFpsr(cg.x16);
            cg.ubfx(cg.w16, cg.w16, 27U, 1U);
            StoreFlagSlot(dst, cg.w16);
          }
          CommitVec(dst, d);
          return true;
        }
        if (module_has_vmx_fp_) {
          EnsureFpcrMode(a64::FpcrMode::kScalar);
        }
        const LiveSaveState live = ComputeLiveAcross(instr, true);
        {
          ScopedTempVec tv0(*this, 0U, 0U);
          const VReg s1 = LoadVec(instr->src1.value, tv0.V());
          ScopedTempVec tv1(*this, RegBit(s1), 1U);
          const VReg s2 = LoadVec(instr->src2.value, tv1.V());
          EmitStoreStack128(QRegFor(s1.getIdx()), helper_vec_arg_base_);
          EmitStoreStack128(QRegFor(s2.getIdx()), helper_vec_arg_base_ + 16);
        }
        EmitSaveLiveRegs(live);
        cg.mov(cg.x0, cg.x19);
        EmitAddSpOffsetSafe(cg.x1, helper_vec_arg_base_);
        EmitAddSpOffsetSafe(cg.x2, helper_vec_arg_base_ + 16);
        EmitAddSpOffsetSafe(cg.x3, helper_vec_arg_base_ + 32);
        cg.mov(cg.w4, static_cast<std::uint32_t>(pack_type));
        cg.mov(cg.w5, features_.feat_afp ? 1U : 0U);
        EmitRelocMov64(16U, AotRelocKind::kRelocHelperAddr,
                       static_cast<std::uint64_t>(AotHelperId::kVecPackD3dFn));
        cg.blr(cg.x16);
        EmitRestoreLiveRegs(live);
        if (track_sat) {
          cg.movz(cg.w16, 0U);
          StoreFlagSlot(dst, cg.w16);
        }
        {
          ScopedTempVec tvd(*this, 0U, 0U);
          const VReg d = DestVec(dst, tvd.V());
          EmitLoadStack128(QRegFor(d.getIdx()), helper_vec_arg_base_ + 32);
          CommitVec(dst, d);
        }
        return true;
      }

      case hir::Opcode::kVecUnpack: {
        const auto pack_type = static_cast<hir::PackType>(instr->flags & 0xFFU);
        if (pack_type == hir::PackType::kSbyteHi || pack_type == hir::PackType::kSbyteLo ||
            pack_type == hir::PackType::kShortHi || pack_type == hir::PackType::kShortLo ||
            pack_type == hir::PackType::kFloat16_4) {
          ScopedTempVec tv0(*this, 0U, 0U);
          const VReg s = LoadVec(instr->src1.value, tv0.V());
          ScopedTempVec tv1(*this, RegBit(s), 1U);
          const VReg d = DestVec(dst, tv1.V());
          switch (pack_type) {
            case hir::PackType::kSbyteHi:
              cg.sxtl(d.h8, s.b8);
              break;
            case hir::PackType::kSbyteLo:
              cg.sxtl2(d.h8, s.b16);
              break;
            case hir::PackType::kShortHi:
              cg.sxtl(d.s4, s.h4);
              break;
            case hir::PackType::kShortLo:
              cg.sxtl2(d.s4, s.h8);
              break;
            case hir::PackType::kFloat16_4:
              // Xenon FLOAT16_4 lives in PPC words 2..3 with big-endian halfwords (hi16, lo16).
              cg.rev32(d.h8, s.h8);
              cg.fcvtl2(d.s4, d.h8);
              break;
            default:
              break;
          }
          CommitVec(dst, d);
          return true;
        }
        if (module_has_vmx_fp_) {
          EnsureFpcrMode(a64::FpcrMode::kScalar);
        }
        const LiveSaveState live = ComputeLiveAcross(instr, true);
        {
          ScopedTempVec tv0(*this, 0U, 0U);
          EmitStoreStack128(QRegFor(LoadVec(instr->src1.value, tv0.V()).getIdx()),
                            helper_vec_arg_base_);
        }
        EmitSaveLiveRegs(live);
        cg.mov(cg.x0, cg.x19);
        EmitAddSpOffsetSafe(cg.x1, helper_vec_arg_base_);
        EmitAddSpOffsetSafe(cg.x2, helper_vec_arg_base_ + 16);
        cg.mov(cg.w3, static_cast<std::uint32_t>(pack_type));
        cg.mov(cg.w4, features_.feat_afp ? 1U : 0U);
        EmitRelocMov64(16U, AotRelocKind::kRelocHelperAddr,
                       static_cast<std::uint64_t>(AotHelperId::kVecUnpackD3dFn));
        cg.blr(cg.x16);
        EmitRestoreLiveRegs(live);
        {
          ScopedTempVec tvd(*this, 0U, 0U);
          const VReg d = DestVec(dst, tvd.V());
          EmitLoadStack128(QRegFor(d.getIdx()), helper_vec_arg_base_ + 16);
          CommitVec(dst, d);
        }
        return true;
      }

      default:
        return false;
    }
  }

  // ---- Context (Promoted Zero-Memory Fast Path!), Guest Memory & Sync ----
  bool EmitMem(const hir::HIRInstr* instr) {
    CodeGenerator& cg = *cg_;
    const hir::Opcode op = instr->opcode;

    switch (op) {
      case hir::Opcode::kLoadContext: {
        const auto offset = static_cast<std::uint32_t>(instr->src1.offset);
        const hir::HIRValue* dst = instr->dest;

        // Tier-2 Zero-Instruction Direct Promoted Source Forwarding!
        if (direct_promoted_src_.contains(dst)) {
          return true;
        }

        // Tier-2 Promoted Context Fast Path: ZERO memory load!
        if (const PromotedSlot* slot = promotion_.Find(offset, dst->type); slot != nullptr) {
          if (slot->reg_class == hir::RegClass::kGpr) {
            if (dst->type == hir::TypeName::kInt64) {
              CommitGpr(dst, XRegFor(slot->host_reg));
            } else {
              CommitGpr32(dst, WRegFor(slot->host_reg));
            }
          } else {
            CommitVec(dst, VRegFor(slot->host_reg));
          }
          return true;
        }

        // Unpromoted fallback: direct LDR from [x19, #offset].
        if (hir::IsIntegerType(dst->type)) {
          if (dst->type == hir::TypeName::kInt64) {
            const XReg d = DestGpr64(dst, cg.x16);
            EmitLoadContextRaw(offset, dst->type, static_cast<std::uint8_t>(d.getIdx()));
            CommitGpr(dst, d);
          } else {
            const WReg d = DestGpr32(dst, cg.w16);
            EmitLoadContextRaw(offset, dst->type, static_cast<std::uint8_t>(d.getIdx()));
            CommitGpr32(dst, d);
          }
        } else {
          ScopedTempVec tv(*this, 0U, 0U);
          const VReg d = DestVec(dst, tv.V());
          EmitLoadContextRaw(offset, dst->type, static_cast<std::uint8_t>(d.getIdx()));
          CommitVec(dst, d);
        }
        return true;
      }

      case hir::Opcode::kStoreContext: {
        const auto offset = static_cast<std::uint32_t>(instr->src1.offset);
        const hir::HIRValue* val = instr->src2.value;

        // Tier-2 Zero-Instruction Direct Promoted Destination Coalescing!
        if (direct_promoted_dst_.contains(val)) {
          return true;
        }

        // Tier-2 Promoted Context Fast Path: ZERO memory store!
        if (const PromotedSlot* slot = promotion_.Find(offset, val->type); slot != nullptr) {
          if (slot->reg_class == hir::RegClass::kGpr) {
            if (val->type == hir::TypeName::kInt64) {
              const XReg s = LoadGpr64(val, XRegFor(slot->host_reg));
              if (s.getIdx() != slot->host_reg) {
                cg.mov(XRegFor(slot->host_reg), s);
              }
            } else {
              const WReg s = LoadGpr32(val, WRegFor(slot->host_reg));
              if (s.getIdx() != slot->host_reg) {
                cg.mov(WRegFor(slot->host_reg), s);
              }
            }
          } else {
            const VReg target = VRegFor(slot->host_reg);
            const VReg s = LoadVec(val, target);
            if (s.getIdx() != slot->host_reg) {
              if (val->type == hir::TypeName::kFloat32) {
                cg.fmov(SRegFor(slot->host_reg), SRegFor(s.getIdx()));
              } else if (val->type == hir::TypeName::kFloat64) {
                cg.fmov(DRegFor(slot->host_reg), DRegFor(s.getIdx()));
              } else {
                cg.mov(target.b16, s.b16);
              }
            }
          }
          return true;
        }

        // Unpromoted fallback: direct STR to [x19, #offset].
        if (hir::IsIntegerType(val->type)) {
          if (val->type == hir::TypeName::kInt64) {
            const XReg s = LoadGpr64(val, cg.x16);
            EmitStoreContextRaw(offset, val->type, static_cast<std::uint8_t>(s.getIdx()));
          } else {
            const WReg s = LoadGpr32(val, cg.w16);
            EmitStoreContextRaw(offset, val->type, static_cast<std::uint8_t>(s.getIdx()));
          }
        } else {
          ScopedTempVec tv(*this, 0U, 0U);
          const VReg s = LoadVec(val, tv.V());
          EmitStoreContextRaw(offset, val->type, static_cast<std::uint8_t>(s.getIdx()));
        }
        OnContextStoreFpcrCheck(offset);
        return true;
      }

      case hir::Opcode::kLoad: {
        const hir::HIRValue* ea_val = instr->src1.value;
        const hir::HIRValue* dst = instr->dest;
        const auto flags = static_cast<hir::MemFlags>(instr->flags);
        const bool be = hir::HasMemFlag(flags, hir::MemFlags::kBigEndian);
        const bool check_mmio =
            (dst->type == hir::TypeName::kInt32 || dst->type == hir::TypeName::kFloat32) &&
            !hir::HasMemFlag(flags, hir::MemFlags::kKnownPhysicalDirect);

        const WReg ea_w = LoadGpr32(ea_val, cg.w17);
        Label mmio_slow;
        Label done_lbl;

        if (check_mmio) {
          cg.lsr(cg.w16, ea_w, 24U);
          cg.cmp(cg.w16, 0x7FU);
          cg.b(EQ, mmio_slow);
        }

        EmitTranslateEaToX17(ea_w, flags);

        switch (dst->type) {
          case hir::TypeName::kInt8: {
            const WReg d = DestGpr32(dst, cg.w16);
            cg.ldrb(d, ptr(cg.x20, cg.x17));
            CommitGpr32(dst, d);
            break;
          }
          case hir::TypeName::kInt16: {
            const WReg d = DestGpr32(dst, cg.w16);
            cg.ldrh(d, ptr(cg.x20, cg.x17));
            if (be) {
              cg.rev16(d, d);
              cg.uxth(d, d);
            }
            CommitGpr32(dst, d);
            break;
          }
          case hir::TypeName::kInt32: {
            const WReg d = DestGpr32(dst, cg.w16);
            cg.ldr(d, ptr(cg.x20, cg.x17));
            if (be) {
              cg.rev(d, d);
            }
            CommitGpr32(dst, d);
            break;
          }
          case hir::TypeName::kInt64: {
            const XReg d = DestGpr64(dst, cg.x16);
            cg.ldr(d, ptr(cg.x20, cg.x17));
            if (be) {
              cg.rev(d, d);
            }
            CommitGpr(dst, d);
            break;
          }
          case hir::TypeName::kFloat32: {
            ScopedTempVec tv(*this, 0U, 0U);
            const VReg d = DestVec(dst, tv.V());
            if (be) {
              cg.ldr(cg.w16, ptr(cg.x20, cg.x17));
              cg.rev(cg.w16, cg.w16);
              cg.fmov(SRegFor(d.getIdx()), cg.w16);
            } else {
              cg.ldr(SRegFor(d.getIdx()), ptr(cg.x20, cg.x17));
            }
            CommitVec(dst, d);
            break;
          }
          case hir::TypeName::kFloat64: {
            ScopedTempVec tv(*this, 0U, 0U);
            const VReg d = DestVec(dst, tv.V());
            if (be) {
              cg.ldr(cg.x16, ptr(cg.x20, cg.x17));
              cg.rev(cg.x16, cg.x16);
              cg.fmov(DRegFor(d.getIdx()), cg.x16);
            } else {
              cg.ldr(DRegFor(d.getIdx()), ptr(cg.x20, cg.x17));
            }
            CommitVec(dst, d);
            break;
          }
          case hir::TypeName::kVec128: {
            ScopedTempVec tv(*this, 0U, 0U);
            const VReg d = DestVec(dst, tv.V());
            cg.ldr(QRegFor(d.getIdx()), ptr(cg.x20, cg.x17));
            if (be) {
              cg.rev32(d.b16, d.b16);
            }
            CommitVec(dst, d);
            break;
          }
          default:
            return false;
        }

        if (check_mmio) {
          cg.b(done_lbl);
          cg.L(mmio_slow);
          const bool restore_fpcr_on_mmio =
              module_has_vmx_fp_ && fpcr_mode_ != a64::FpcrMode::kScalar;
          const LiveSaveState live = ComputeLiveAcross(instr, true);
          if (ea_w.getIdx() != a64::reg_idx_scratch1) {
            cg.mov(cg.w17, ea_w);
          }
          EmitStoreStack64(cg.x17, helper_scalar_arg_base_);
          EmitSaveLiveRegs(live);
          if (restore_fpcr_on_mmio) {
            EmitSyncScalarFpcr();
          }
          EmitRelocMov64(0U, AotRelocKind::kRelocHelperAddr,
                         static_cast<std::uint64_t>(AotHelperId::kBackendPtr));
          EmitLoadStack64(cg.x1, helper_scalar_arg_base_);
          EmitRelocMov64(16U, AotRelocKind::kRelocHelperAddr,
                         static_cast<std::uint64_t>(AotHelperId::kMmioRead32Fn));
          cg.blr(cg.x16);
          if (!be) {
            cg.rev(cg.w0, cg.w0);
          }
          EmitStoreStack64(cg.x0, helper_scalar_arg_base_);
          EmitRestoreLiveRegs(live);
          if (restore_fpcr_on_mmio && fpcr_mode_ == a64::FpcrMode::kVmx) {
            EmitSyncVmxFpcr();
          }
          EmitLoadStack64(cg.x16, helper_scalar_arg_base_);
          if (dst->type == hir::TypeName::kFloat32) {
            ScopedTempVec tv(*this, 0U, 0U);
            const VReg d = DestVec(dst, tv.V());
            cg.fmov(SRegFor(d.getIdx()), cg.w16);
            CommitVec(dst, d);
          } else {
            CommitGpr32(dst, cg.w16);
          }
          cg.L(done_lbl);
        }
        return true;
      }

      case hir::Opcode::kStore: {
        const hir::HIRValue* ea_val = instr->src1.value;
        const hir::HIRValue* val = instr->src2.value;
        const auto flags = static_cast<hir::MemFlags>(instr->flags);
        const bool be = hir::HasMemFlag(flags, hir::MemFlags::kBigEndian);
        const bool check_mmio =
            (val->type == hir::TypeName::kInt32 || val->type == hir::TypeName::kFloat32) &&
            !hir::HasMemFlag(flags, hir::MemFlags::kKnownPhysicalDirect);

        const WReg ea_w = LoadGpr32(ea_val, cg.w17);
        Label mmio_slow;
        Label done_lbl;

        if (check_mmio) {
          cg.lsr(cg.w16, ea_w, 24U);
          cg.cmp(cg.w16, 0x7FU);
          cg.b(EQ, mmio_slow);
        }

        EmitTranslateEaToX17(ea_w, flags);

        const std::uint32_t access_bytes = hir::TypeByteSize(val->type);
        switch (val->type) {
          case hir::TypeName::kInt8:
            cg.strb(LoadGpr32(val, cg.w16), ptr(cg.x20, cg.x17));
            break;
          case hir::TypeName::kInt16: {
            const WReg s = LoadGpr32(val, cg.w16);
            if (be) {
              cg.rev16(cg.w16, s);
              cg.strh(cg.w16, ptr(cg.x20, cg.x17));
            } else {
              cg.strh(s, ptr(cg.x20, cg.x17));
            }
            break;
          }
          case hir::TypeName::kInt32: {
            const WReg s = LoadGpr32(val, cg.w16);
            if (be) {
              cg.rev(cg.w16, s);
              cg.str(cg.w16, ptr(cg.x20, cg.x17));
            } else {
              cg.str(s, ptr(cg.x20, cg.x17));
            }
            break;
          }
          case hir::TypeName::kInt64: {
            const XReg s = LoadGpr64(val, cg.x16);
            if (be) {
              cg.rev(cg.x16, s);
              cg.str(cg.x16, ptr(cg.x20, cg.x17));
            } else {
              cg.str(s, ptr(cg.x20, cg.x17));
            }
            break;
          }
          case hir::TypeName::kFloat32: {
            ScopedTempVec tv(*this, 0U, 0U);
            const VReg s = LoadVec(val, tv.V());
            if (be) {
              cg.fmov(cg.w16, SRegFor(s.getIdx()));
              cg.rev(cg.w16, cg.w16);
              cg.str(cg.w16, ptr(cg.x20, cg.x17));
            } else {
              cg.str(SRegFor(s.getIdx()), ptr(cg.x20, cg.x17));
            }
            break;
          }
          case hir::TypeName::kFloat64: {
            ScopedTempVec tv(*this, 0U, 0U);
            const VReg s = LoadVec(val, tv.V());
            if (be) {
              cg.fmov(cg.x16, DRegFor(s.getIdx()));
              cg.rev(cg.x16, cg.x16);
              cg.str(cg.x16, ptr(cg.x20, cg.x17));
            } else {
              cg.str(DRegFor(s.getIdx()), ptr(cg.x20, cg.x17));
            }
            break;
          }
          case hir::TypeName::kVec128: {
            ScopedTempVec tv0(*this, 0U, 0U);
            const VReg s = LoadVec(val, tv0.V());
            if (be) {
              ScopedTempVec tv1(*this, RegBit(s), 1U);
              cg.rev32(tv1.V().b16, s.b16);
              cg.str(tv1.Q(), ptr(cg.x20, cg.x17));
            } else {
              cg.str(QRegFor(s.getIdx()), ptr(cg.x20, cg.x17));
            }
            break;
          }
          default:
            return false;
        }

        EmitDirtyMarkAfterStore(
            flags, access_bytes,
            a64::A64Emitter::IsGuaranteedSinglePageAccess(ea_val, access_bytes));

        if (check_mmio) {
          cg.b(done_lbl);
          cg.L(mmio_slow);
          const LiveSaveState live = ComputeLiveAcross(instr, true);
          if (ea_w.getIdx() != a64::reg_idx_scratch1) {
            cg.mov(cg.w17, ea_w);
          }
          EmitStoreStack64(cg.x17, helper_scalar_arg_base_);
          if (val->type == hir::TypeName::kFloat32) {
            ScopedTempVec tv(*this, 0U, 0U);
            cg.fmov(cg.w16, SRegFor(LoadVec(val, tv.V()).getIdx()));
          } else {
            const WReg s = LoadGpr32(val, cg.w16);
            if (s.getIdx() != a64::reg_idx_scratch0) {
              cg.mov(cg.w16, s);
            }
          }
          if (!be) {
            cg.rev(cg.w16, cg.w16);
          }
          EmitStoreStack64(cg.x16, helper_scalar_arg_base_ + 8);
          EmitSaveLiveRegs(live);
          const bool restore_fpcr_on_mmio =
              module_has_vmx_fp_ && fpcr_mode_ != a64::FpcrMode::kScalar;
          if (restore_fpcr_on_mmio) {
            EmitSyncScalarFpcr();
          }
          EmitRelocMov64(0U, AotRelocKind::kRelocHelperAddr,
                         static_cast<std::uint64_t>(AotHelperId::kBackendPtr));
          EmitLoadStack64(cg.x1, helper_scalar_arg_base_);
          EmitLoadStack64(cg.x2, helper_scalar_arg_base_ + 8);
          EmitRelocMov64(16U, AotRelocKind::kRelocHelperAddr,
                         static_cast<std::uint64_t>(AotHelperId::kMmioWrite32Fn));
          cg.blr(cg.x16);
          EmitRestoreLiveRegs(live);
          if (restore_fpcr_on_mmio && fpcr_mode_ == a64::FpcrMode::kVmx) {
            EmitSyncVmxFpcr();
          }
          cg.L(done_lbl);
        }
        return true;
      }

      case hir::Opcode::kMemsetZero128: {
        const auto flags = static_cast<hir::MemFlags>(instr->flags);
        const WReg ea_w = LoadGpr32(instr->src1.value, cg.w17);
        cg.and_(cg.w17, ea_w, ~0x7FU);
        EmitTranslateEaToX17(cg.w17, flags);
        cg.add(cg.x16, cg.x20, cg.x17);
        const std::uint32_t zva_block = features_.dczid_block_bytes;
        if (!features_.dczid_prohibited && zva_block > 0U && zva_block <= 128U &&
            (128U % zva_block) == 0U) {
          const std::uint32_t count = 128U / zva_block;
          for (std::uint32_t i = 0U; i < count; ++i) {
            if (i > 0U) {
              cg.add(cg.x16, cg.x16, zva_block);
            }
            EmitDcZva(cg.x16);
          }
        } else {
          for (std::uint32_t off = 0U; off < 128U; off += 16U) {
            cg.stp(cg.xzr, cg.xzr, ptr(cg.x16, static_cast<std::int32_t>(off)));
          }
        }
        // EA was explicitly masked & ~0x7FU (128 B aligned), which can never cross a 4 KiB page.
        EmitDirtyMarkAfterStore(flags, 128U, /*single_page_guaranteed=*/true);
        return true;
      }

      case hir::Opcode::kLoadAcquireReserve: {
        if (module_has_vmx_fp_) {
          EnsureFpcrMode(a64::FpcrMode::kScalar);
        }
        const auto flags = static_cast<hir::MemFlags>(instr->flags);
        const bool be = hir::HasMemFlag(flags, hir::MemFlags::kBigEndian);
        const bool is_64 = (instr->dest->type == hir::TypeName::kInt64);
        const LiveSaveState live = ComputeLiveAcross(instr, true);
        const WReg ea_w = LoadGpr32(instr->src1.value, cg.w17);
        if (ea_w.getIdx() != a64::reg_idx_scratch1) {
          cg.mov(cg.w17, ea_w);
        }
        EmitStoreStack64(cg.x17, helper_scalar_arg_base_);
        EmitSaveLiveRegs(live);
        EmitRelocMov64(0U, AotRelocKind::kRelocHelperAddr,
                       static_cast<std::uint64_t>(AotHelperId::kReservationTable));
        cg.mov(cg.x1, cg.x19);
        EmitLoadStack64(cg.x2, helper_scalar_arg_base_);
        cg.mov(cg.w3, be ? 1U : 0U);
        EmitRelocMov64(16U, AotRelocKind::kRelocHelperAddr,
                       static_cast<std::uint64_t>(is_64 ? AotHelperId::kReserveLoad64Fn
                                                        : AotHelperId::kReserveLoad32Fn));
        cg.blr(cg.x16);
        EmitStoreStack64(cg.x0, helper_scalar_arg_base_);
        EmitRestoreLiveRegs(live);
        EmitLoadStack64(cg.x16, helper_scalar_arg_base_);
        is_64 ? CommitGpr(instr->dest, cg.x16) : CommitGpr32(instr->dest, cg.w16);
        return true;
      }

      case hir::Opcode::kStoreReleaseConditional: {
        if (module_has_vmx_fp_) {
          EnsureFpcrMode(a64::FpcrMode::kScalar);
        }
        const auto flags = static_cast<hir::MemFlags>(instr->flags);
        const bool be = hir::HasMemFlag(flags, hir::MemFlags::kBigEndian);
        const bool is_64 = (instr->src2.value->type == hir::TypeName::kInt64);
        const LiveSaveState live = ComputeLiveAcross(instr, true);
        const WReg ea_w = LoadGpr32(instr->src1.value, cg.w17);
        if (ea_w.getIdx() != a64::reg_idx_scratch1) {
          cg.mov(cg.w17, ea_w);
        }
        EmitStoreStack64(cg.x17, helper_scalar_arg_base_);
        if (is_64) {
          const XReg v = LoadGpr64(instr->src2.value, cg.x16);
          if (v.getIdx() != a64::reg_idx_scratch0) {
            cg.mov(cg.x16, v);
          }
        } else {
          const WReg v = LoadGpr32(instr->src2.value, cg.w16);
          if (v.getIdx() != a64::reg_idx_scratch0) {
            cg.mov(cg.w16, v);
          }
        }
        EmitStoreStack64(cg.x16, helper_scalar_arg_base_ + 8);
        EmitSaveLiveRegs(live);
        EmitRelocMov64(0U, AotRelocKind::kRelocHelperAddr,
                       static_cast<std::uint64_t>(AotHelperId::kReservationTable));
        cg.mov(cg.x1, cg.x19);
        EmitLoadStack64(cg.x2, helper_scalar_arg_base_);
        EmitLoadStack64(cg.x3, helper_scalar_arg_base_ + 8);
        cg.mov(cg.w4, be ? 1U : 0U);
        EmitRelocMov64(16U, AotRelocKind::kRelocHelperAddr,
                       static_cast<std::uint64_t>(is_64 ? AotHelperId::kReserveStore64Fn
                                                        : AotHelperId::kReserveStore32Fn));
        cg.blr(cg.x16);
        EmitStoreStack64(cg.x0, helper_scalar_arg_base_);
        EmitRestoreLiveRegs(live);
        EmitLoadStack64(cg.x16, helper_scalar_arg_base_);
        CommitGpr32(instr->dest, cg.w16);
        return true;
      }

      case hir::Opcode::kAtomicCompareExchange: {
        const auto flags = static_cast<hir::MemFlags>(instr->flags);
        const bool be = hir::HasMemFlag(flags, hir::MemFlags::kBigEndian);
        const bool is_64 = (instr->dest->type == hir::TypeName::kInt64);
        const std::uint32_t access_bytes = is_64 ? 8U : 4U;
        const bool single_page =
            a64::A64Emitter::IsGuaranteedSinglePageAccess(instr->src1.value, access_bytes);
        const WReg ea_w = LoadGpr32(instr->src1.value, cg.w17);
        EmitTranslateEaToX17(ea_w, flags);
        ScopedTempGpr t_ptr(*this, 0U, 0U);
        ScopedTempGpr t_exp(*this, RegBit(t_ptr.X()), 1U);
        ScopedTempGpr t_des(*this, RegBit(t_ptr.X()) | RegBit(t_exp.X()), 2U);
        cg.add(t_ptr.X(), cg.x20, cg.x17);
        if (is_64) {
          const XReg e = LoadGpr64(instr->src2.value, t_exp.X());
          if (e.getIdx() != t_exp.Idx()) {
            cg.mov(t_exp.X(), e);
          }
          const XReg d = LoadGpr64(instr->src3.value, t_des.X());
          if (d.getIdx() != t_des.Idx()) {
            cg.mov(t_des.X(), d);
          }
          if (be) {
            cg.rev(t_exp.X(), t_exp.X());
            cg.rev(t_des.X(), t_des.X());
          }
          cg.casal(t_exp.X(), t_des.X(), ptr(t_ptr.X()));
          if (be) {
            cg.rev(t_exp.X(), t_exp.X());
          }
          EmitDirtyMarkAfterStore(flags, 8U, single_page);
          EmitBumpReservationEpochFromX17();
          CommitGpr(instr->dest, t_exp.X());
        } else {
          const WReg e = LoadGpr32(instr->src2.value, t_exp.W());
          if (e.getIdx() != t_exp.Idx()) {
            cg.mov(t_exp.W(), e);
          }
          const WReg d = LoadGpr32(instr->src3.value, t_des.W());
          if (d.getIdx() != t_des.Idx()) {
            cg.mov(t_des.W(), d);
          }
          if (be) {
            cg.rev(t_exp.W(), t_exp.W());
            cg.rev(t_des.W(), t_des.W());
          }
          cg.casal(t_exp.W(), t_des.W(), ptr(t_ptr.X()));
          if (be) {
            cg.rev(t_exp.W(), t_exp.W());
          }
          EmitDirtyMarkAfterStore(flags, 4U, single_page);
          EmitBumpReservationEpochFromX17();
          CommitGpr32(instr->dest, t_exp.W());
        }
        return true;
      }

      case hir::Opcode::kAtomicAdd: {
        const auto flags = static_cast<hir::MemFlags>(instr->flags);
        const bool be = hir::HasMemFlag(flags, hir::MemFlags::kBigEndian);
        const bool is_64 = (instr->dest->type == hir::TypeName::kInt64);
        const std::uint32_t access_bytes = is_64 ? 8U : 4U;
        const bool single_page =
            a64::A64Emitter::IsGuaranteedSinglePageAccess(instr->src1.value, access_bytes);
        const WReg ea_w = LoadGpr32(instr->src1.value, cg.w17);
        EmitTranslateEaToX17(ea_w, flags);
        ScopedTempGpr t_ptr(*this, 0U, 0U);
        ScopedTempGpr t_old(*this, RegBit(t_ptr.X()), 1U);
        ScopedTempGpr t_delta(*this, RegBit(t_ptr.X()) | RegBit(t_old.X()), 2U);
        cg.add(t_ptr.X(), cg.x20, cg.x17);
        if (!be) {
          if (is_64) {
            cg.ldaddal(LoadGpr64(instr->src2.value, t_delta.X()), t_old.X(), ptr(t_ptr.X()));
            EmitDirtyMarkAfterStore(flags, 8U, single_page);
            EmitBumpReservationEpochFromX17();
            CommitGpr(instr->dest, t_old.X());
          } else {
            cg.ldaddal(LoadGpr32(instr->src2.value, t_delta.W()), t_old.W(), ptr(t_ptr.X()));
            EmitDirtyMarkAfterStore(flags, 4U, single_page);
            EmitBumpReservationEpochFromX17();
            CommitGpr32(instr->dest, t_old.W());
          }
        } else {
          ScopedTempGpr t_new(*this, RegBit(t_ptr.X()) | RegBit(t_old.X()) | RegBit(t_delta.X()),
                              3U);
          Label retry;
          if (is_64) {
            const XReg delta = LoadGpr64(instr->src2.value, t_delta.X());
            cg.ldr(t_old.X(), ptr(t_ptr.X()));
            cg.L(retry);
            cg.rev(cg.x16, t_old.X());
            cg.add(t_new.X(), cg.x16, delta);
            cg.rev(t_new.X(), t_new.X());
            cg.mov(cg.x16, t_old.X());
            cg.casal(t_old.X(), t_new.X(), ptr(t_ptr.X()));
            cg.cmp(t_old.X(), cg.x16);
            cg.b(NE, retry);
            cg.rev(t_old.X(), t_old.X());
            EmitDirtyMarkAfterStore(flags, 8U, single_page);
            EmitBumpReservationEpochFromX17();
            CommitGpr(instr->dest, t_old.X());
          } else {
            const WReg delta = LoadGpr32(instr->src2.value, t_delta.W());
            cg.ldr(t_old.W(), ptr(t_ptr.X()));
            cg.L(retry);
            cg.rev(cg.w16, t_old.W());
            cg.add(t_new.W(), cg.w16, delta);
            cg.rev(t_new.W(), t_new.W());
            cg.mov(cg.w16, t_old.W());
            cg.casal(t_old.W(), t_new.W(), ptr(t_ptr.X()));
            cg.cmp(t_old.W(), cg.w16);
            cg.b(NE, retry);
            cg.rev(t_old.W(), t_old.W());
            EmitDirtyMarkAfterStore(flags, 4U, single_page);
            EmitBumpReservationEpochFromX17();
            CommitGpr32(instr->dest, t_old.W());
          }
        }
        return true;
      }

      case hir::Opcode::kAtomicExchange: {
        const auto flags = static_cast<hir::MemFlags>(instr->flags);
        const bool be = hir::HasMemFlag(flags, hir::MemFlags::kBigEndian);
        const bool is_64 = (instr->dest->type == hir::TypeName::kInt64);
        const std::uint32_t access_bytes = is_64 ? 8U : 4U;
        const bool single_page =
            a64::A64Emitter::IsGuaranteedSinglePageAccess(instr->src1.value, access_bytes);
        const WReg ea_w = LoadGpr32(instr->src1.value, cg.w17);
        EmitTranslateEaToX17(ea_w, flags);
        ScopedTempGpr t_ptr(*this, 0U, 0U);
        ScopedTempGpr t_old(*this, RegBit(t_ptr.X()), 1U);
        ScopedTempGpr t_des(*this, RegBit(t_ptr.X()) | RegBit(t_old.X()), 2U);
        cg.add(t_ptr.X(), cg.x20, cg.x17);
        if (is_64) {
          const XReg d = LoadGpr64(instr->src2.value, t_des.X());
          if (d.getIdx() != t_des.Idx()) {
            cg.mov(t_des.X(), d);
          }
          if (be) {
            cg.rev(t_des.X(), t_des.X());
          }
          cg.swpal(t_des.X(), t_old.X(), ptr(t_ptr.X()));
          if (be) {
            cg.rev(t_old.X(), t_old.X());
          }
          EmitDirtyMarkAfterStore(flags, 8U, single_page);
          EmitBumpReservationEpochFromX17();
          CommitGpr(instr->dest, t_old.X());
        } else {
          const WReg d = LoadGpr32(instr->src2.value, t_des.W());
          if (d.getIdx() != t_des.Idx()) {
            cg.mov(t_des.W(), d);
          }
          if (be) {
            cg.rev(t_des.W(), t_des.W());
          }
          cg.swpal(t_des.W(), t_old.W(), ptr(t_ptr.X()));
          if (be) {
            cg.rev(t_old.W(), t_old.W());
          }
          EmitDirtyMarkAfterStore(flags, 4U, single_page);
          EmitBumpReservationEpochFromX17();
          CommitGpr32(instr->dest, t_old.W());
        }
        return true;
      }

      case hir::Opcode::kAtomicOr:
      case hir::Opcode::kAtomicAnd:
      case hir::Opcode::kAtomicXor: {
        // CPU-OPT-2: Single-instruction lock-free ARM64 FEAT_LSE LDSETAL / LDCLRAL / LDEORAL!
        // Note: kAtomicAnd takes positive AND mask (*ptr &= mask), so LDCLRAL clears (~mask).
        const auto flags = static_cast<hir::MemFlags>(instr->flags);
        const bool be = hir::HasMemFlag(flags, hir::MemFlags::kBigEndian);
        const bool is_64 = (instr->dest->type == hir::TypeName::kInt64);
        const std::uint32_t access_bytes = is_64 ? 8U : 4U;
        const bool single_page =
            a64::A64Emitter::IsGuaranteedSinglePageAccess(instr->src1.value, access_bytes);
        const WReg ea_w = LoadGpr32(instr->src1.value, cg.w17);
        EmitTranslateEaToX17(ea_w, flags);
        ScopedTempGpr t_ptr(*this, 0U, 0U);
        ScopedTempGpr t_old(*this, RegBit(t_ptr.X()), 1U);
        ScopedTempGpr t_mask(*this, RegBit(t_ptr.X()) | RegBit(t_old.X()), 2U);
        cg.add(t_ptr.X(), cg.x20, cg.x17);
        if (is_64) {
          const XReg m_in = LoadGpr64(instr->src2.value, t_mask.X());
          if (op == hir::Opcode::kAtomicAnd) {
            cg.mvn(t_mask.X(), m_in);
          } else if (m_in.getIdx() != t_mask.Idx()) {
            cg.mov(t_mask.X(), m_in);
          }
          if (be) {
            cg.rev(t_mask.X(), t_mask.X());
          }
          if (op == hir::Opcode::kAtomicOr) {
            cg.ldsetal(t_mask.X(), t_old.X(), ptr(t_ptr.X()));
          } else if (op == hir::Opcode::kAtomicAnd) {
            cg.ldclral(t_mask.X(), t_old.X(), ptr(t_ptr.X()));
          } else {
            cg.ldeoral(t_mask.X(), t_old.X(), ptr(t_ptr.X()));
          }
          if (be) {
            cg.rev(t_old.X(), t_old.X());
          }
          EmitDirtyMarkAfterStore(flags, 8U, single_page);
          EmitBumpReservationEpochFromX17();
          CommitGpr(instr->dest, t_old.X());
        } else {
          const WReg m_in = LoadGpr32(instr->src2.value, t_mask.W());
          if (op == hir::Opcode::kAtomicAnd) {
            cg.mvn(t_mask.W(), m_in);
          } else if (m_in.getIdx() != t_mask.Idx()) {
            cg.mov(t_mask.W(), m_in);
          }
          if (be) {
            cg.rev(t_mask.W(), t_mask.W());
          }
          if (op == hir::Opcode::kAtomicOr) {
            cg.ldsetal(t_mask.W(), t_old.W(), ptr(t_ptr.X()));
          } else if (op == hir::Opcode::kAtomicAnd) {
            cg.ldclral(t_mask.W(), t_old.W(), ptr(t_ptr.X()));
          } else {
            cg.ldeoral(t_mask.W(), t_old.W(), ptr(t_ptr.X()));
          }
          if (be) {
            cg.rev(t_old.W(), t_old.W());
          }
          EmitDirtyMarkAfterStore(flags, 4U, single_page);
          EmitBumpReservationEpochFromX17();
          CommitGpr32(instr->dest, t_old.W());
        }
        return true;
      }

      case hir::Opcode::kFence: {
        EmitFlushModifiedPromoted();
        const auto kind = static_cast<hir::FenceKind>(instr->flags & 0xFFU);
        if (kind == hir::FenceKind::kDevice) {
          cg.dmb(ISHST);
        } else if (kind == hir::FenceKind::kInstruction) {
          cg.isb(SY);
          cg.dmb(ISHLD);
        } else {
          cg.dmb(ISH);
        }
        EmitLoadAllPromoted();
        return true;
      }

      case hir::Opcode::kLoadClock: {
        if (module_has_vmx_fp_) {
          EnsureFpcrMode(a64::FpcrMode::kScalar);
        }
        const LiveSaveState live = ComputeLiveAcross(instr, true);
        EmitSaveLiveRegs(live);
        EmitRelocMov64(16U, AotRelocKind::kRelocHelperAddr,
                       static_cast<std::uint64_t>(AotHelperId::kLoadClockFn));
        cg.blr(cg.x16);
        EmitStoreStack64(cg.x0, helper_scalar_arg_base_);
        EmitRestoreLiveRegs(live);
        EmitLoadStack64(cg.x16, helper_scalar_arg_base_);
        CommitGpr(instr->dest, cg.x16);
        return true;
      }

      default:
        return false;
    }
  }

  // ---- Control Flow (Compare+Branch Fusion + Direct AOT BL + Inline Indirect Cache) ----
  bool EmitCtrl(const hir::HIRInstr* instr) {
    CodeGenerator& cg = *cg_;
    const hir::Opcode op = instr->opcode;

    switch (op) {
      case hir::Opcode::kBranch: {
        const hir::HIRLabel* target = instr->src1.label;
        if (target == nullptr || target->block == nullptr) {
          return false;
        }
        if (module_has_vmx_fp_ && fpcr_plan_.pre_switch_uncond_branches_to_vmx.contains(instr)) {
          EnsureFpcrMode(a64::FpcrMode::kVmx);
        }
        if (current_block_ != nullptr && target->block == current_block_->next) {
          return true;
        }
        cg.b(block_labels_[target->block]);
        return true;
      }

      case hir::Opcode::kBranchTrue:
      case hir::Opcode::kBranchFalse: {
        const hir::HIRLabel* target = instr->src2.label;
        if (target == nullptr || target->block == nullptr) {
          return false;
        }
        Label& dst_label =
            (module_has_vmx_fp_ && fpcr_plan_.redirect_cond_branches_to_vmx_stub.contains(instr))
                ? vmx_entry_stub_labels_[target->block]
                : block_labels_[target->block];

        // CPU-OPT-5: Single-instruction TBNZ / TBZ for fused single-use constant kExtractBit!
        if (const auto fit = fused_branch_to_extract_bit_.find(instr);
            fit != fused_branch_to_extract_bit_.end()) {
          const hir::HIRInstr* eb = fit->second;
          const hir::HIRValue* src = eb->src1.value;
          const auto bit = static_cast<std::uint32_t>(eb->src2.value->ConstantMaskedUint64());
          if (src->type == hir::TypeName::kInt64) {
            const XReg s = LoadGpr64(src, cg.x16);
            if (use_long_tbz_branches_) {
              Label skip;
              (op == hir::Opcode::kBranchTrue) ? cg.tbz(s, bit, skip) : cg.tbnz(s, bit, skip);
              cg.b(dst_label);
              cg.L(skip);
            } else {
              (op == hir::Opcode::kBranchTrue) ? cg.tbnz(s, bit, dst_label)
                                               : cg.tbz(s, bit, dst_label);
            }
          } else {
            const WReg s = LoadGpr32(src, cg.w16);
            if (use_long_tbz_branches_) {
              Label skip;
              (op == hir::Opcode::kBranchTrue) ? cg.tbz(s, bit, skip) : cg.tbnz(s, bit, skip);
              cg.b(dst_label);
              cg.L(skip);
            } else {
              (op == hir::Opcode::kBranchTrue) ? cg.tbnz(s, bit, dst_label)
                                               : cg.tbz(s, bit, dst_label);
            }
          }
          return true;
        }

        // Tier-2 Fused Compare + Branch fast path (cmp + b.<cc> or single cbz/cbnz!).
        if (const auto fit = fused_branch_to_compare_.find(instr);
            fit != fused_branch_to_compare_.end()) {
          const hir::HIRInstr* cmp = fit->second;
          const hir::Opcode eff_cmp =
              (op == hir::Opcode::kBranchTrue) ? cmp->opcode : InvertIntCompare(cmp->opcode);

          // Single-instruction CBZ / CBNZ when comparing against 0 for Eq / Ne!
          if (!use_long_branches_ &&
              (eff_cmp == hir::Opcode::kCompareEq || eff_cmp == hir::Opcode::kCompareNe) &&
              cmp->src2.value->IsConstantZero() &&
              (cmp->src1.value->type == hir::TypeName::kInt64 ||
               cmp->src1.value->type == hir::TypeName::kInt32)) {
            if (cmp->src1.value->type == hir::TypeName::kInt64) {
              const XReg s = LoadGpr64(cmp->src1.value, cg.x16);
              (eff_cmp == hir::Opcode::kCompareEq) ? cg.cbz(s, dst_label) : cg.cbnz(s, dst_label);
            } else {
              const WReg s = LoadGpr32(cmp->src1.value, cg.w16);
              (eff_cmp == hir::Opcode::kCompareEq) ? cg.cbz(s, dst_label) : cg.cbnz(s, dst_label);
            }
            return true;
          }

          EmitIntCmpFlags(cmp);
          const Cond cc = IntCompareToCond(eff_cmp);
          if (use_long_branches_) {
            Label skip;
            cg.b(IntCompareToCond(InvertIntCompare(eff_cmp)), skip);
            cg.b(dst_label);
            cg.L(skip);
          } else {
            cg.b(cc, dst_label);
          }
          return true;
        }

        const hir::HIRValue* cond = instr->src1.value;
        if (cond->type == hir::TypeName::kInt64) {
          const XReg c = LoadGpr64(cond, cg.x16);
          if (use_long_branches_) {
            Label skip;
            (op == hir::Opcode::kBranchTrue) ? cg.cbz(c, skip) : cg.cbnz(c, skip);
            cg.b(dst_label);
            cg.L(skip);
          } else {
            (op == hir::Opcode::kBranchTrue) ? cg.cbnz(c, dst_label) : cg.cbz(c, dst_label);
          }
        } else {
          const WReg c = LoadGpr32(cond, cg.w16);
          if (use_long_branches_) {
            Label skip;
            (op == hir::Opcode::kBranchTrue) ? cg.cbz(c, skip) : cg.cbnz(c, skip);
            cg.b(dst_label);
            cg.L(skip);
          } else {
            (op == hir::Opcode::kBranchTrue) ? cg.cbnz(c, dst_label) : cg.cbz(c, dst_label);
          }
        }
        return true;
      }

      case hir::Opcode::kCall: {
        if (module_has_vmx_fp_) {
          EnsureFpcrMode(a64::FpcrMode::kScalar);
        }
        const auto target_addr = static_cast<std::uint32_t>(instr->src1.offset);
        const bool is_tail_or_noreturn =
            hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kTail) ||
            hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kNoReturn);

        EmitFlushModifiedPromoted();
        if (is_tail_or_noreturn) {
          // C-1 / C-2: Flush modified promoted regs ONCE, tear down the frame, and emit a true
          // tail branch (relocated direct B or indirect BR x17). Never BL then EmitEpilogue!
          EmitFrameTeardown();
          if (options_.devirtualize_direct_calls && target_addr != 0U) {
            EmitRelocDirectTailJump(target_addr);
          } else {
            EmitDirectTableDispatch(target_addr, /*is_tail=*/true);
          }
          return true;
        }

        const LiveSaveState live = ComputeLiveAcross(instr, false);
        EmitSaveLiveRegs(live);

        if (options_.devirtualize_direct_calls && target_addr != 0U) {
          // Single-instruction devirtualized relocatable BL!
          // Patched to direct AOT target (or resolve veneer if target absent from archive).
          EmitRelocDirectCall(target_addr);
        } else {
          EmitDirectTableDispatch(target_addr, /*is_tail=*/false);
        }

        EmitRestoreLiveRegs(live);
        EmitLoadAllPromoted();
        return true;
      }

      case hir::Opcode::kCallIndirect: {
        if (module_has_vmx_fp_) {
          EnsureFpcrMode(a64::FpcrMode::kScalar);
        }
        const bool is_tail_or_noreturn =
            hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kTail) ||
            hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kNoReturn);

        const WReg target_w = LoadGpr32(instr->src1.value, cg.w16);
        if (target_w.getIdx() != a64::reg_idx_scratch0) {
          cg.mov(cg.w16, target_w);
        }

        EmitFlushModifiedPromoted();
        if (is_tail_or_noreturn) {
          // C-1 / C-2: Tear down frame (preserving w16!) then true tail branch (B or BR x17).
          EmitFrameTeardown();
          const auto obs_it = indirect_targets_by_pc_.find(instr->guest_pc);
          if (options_.devirtualize_direct_calls && obs_it != indirect_targets_by_pc_.end() &&
              !obs_it->second.empty()) {
            const std::size_t max_guards = std::min<std::size_t>(obs_it->second.size(), 4U);
            for (std::size_t i = 0U; i < max_guards; ++i) {
              Label next_guard;
              EmitLoadImm32(cg.w17, obs_it->second[i]);
              cg.cmp(cg.w16, cg.w17);
              cg.b(NE, next_guard);
              EmitRelocDirectTailJump(obs_it->second[i]);
              cg.L(next_guard);
            }
          }
          EmitIndirectTableDispatch(/*is_tail=*/true);
          return true;
        }

        const LiveSaveState live = ComputeLiveAcross(instr, false);
        EmitStoreStack64(cg.x16, helper_scalar_arg_base_);
        EmitSaveLiveRegs(live);
        EmitLoadStack64(cg.x16, helper_scalar_arg_base_);

        // Inline polymorphic devirtualization using CfgProfiler observed indirect targets!
        const auto obs_it = indirect_targets_by_pc_.find(instr->guest_pc);
        if (options_.devirtualize_direct_calls && obs_it != indirect_targets_by_pc_.end() &&
            !obs_it->second.empty()) {
          Label after_call;
          const std::size_t max_guards = std::min<std::size_t>(obs_it->second.size(), 4U);
          for (std::size_t i = 0U; i < max_guards; ++i) {
            Label next_guard;
            EmitLoadImm32(cg.w17, obs_it->second[i]);
            cg.cmp(cg.w16, cg.w17);
            cg.b(NE, next_guard);
            EmitRelocDirectCall(obs_it->second[i]);
            cg.b(after_call);
            cg.L(next_guard);
          }
          EmitIndirectTableDispatch(/*is_tail=*/false);
          cg.L(after_call);
        } else {
          EmitIndirectTableDispatch(/*is_tail=*/false);
        }

        EmitRestoreLiveRegs(live);
        EmitLoadAllPromoted();
        return true;
      }

      case hir::Opcode::kCallExtern: {
        if (instr->src1.offset == ppc::ppc_internal_sync_vscr_extern_id) {
          EmitSyncVmxFpcr();
          fpcr_mode_ = a64::FpcrMode::kVmx;
          return true;
        }
        if (instr->src1.offset == ppc::ppc_internal_sync_fpcr_extern_id) {
          EmitSyncScalarFpcr();
          fpcr_mode_ = a64::FpcrMode::kScalar;
          return true;
        }
        if (module_has_vmx_fp_) {
          EnsureFpcrMode(a64::FpcrMode::kScalar);
        }
        const bool is_tail_or_noreturn =
            hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kTail) ||
            hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kNoReturn);

        EmitFlushModifiedPromoted();
        if (is_tail_or_noreturn) {
          // C-1 / C-2: Flush promoted regs ONCE, tear down frame, tail-branch to GuestToHostThunk.
          EmitFrameTeardown();
          EmitLoadImm64(cg.x0, instr->src1.offset);
          EmitRelocMov64(17U, AotRelocKind::kRelocCallExtern, 0ULL);
          cg.br(cg.x17);
          return true;
        }

        const LiveSaveState live = ComputeLiveAcross(instr, false);
        EmitSaveLiveRegs(live);
        EmitLoadImm64(cg.x0, instr->src1.offset);
        EmitRelocMov64(16U, AotRelocKind::kRelocCallExtern, 0ULL);
        cg.blr(cg.x16);

        EmitRestoreLiveRegs(live);
        EmitLoadAllPromoted();
        return true;
      }

      case hir::Opcode::kReturn: {
        if (module_has_vmx_fp_) {
          EnsureFpcrMode(a64::FpcrMode::kScalar);
        }
        if (current_block_ != nullptr && current_block_->next == nullptr &&
            instr->next == nullptr) {
          return true;
        }
        cg.b(epilogue_label_);
        return true;
      }

      case hir::Opcode::kTrap: {
        if (module_has_vmx_fp_) {
          EnsureFpcrMode(a64::FpcrMode::kScalar);
        }
        const auto trap_code = static_cast<std::uint32_t>(instr->src1.imm_u64);
        EmitFlushModifiedPromoted();
        if (options_.use_hardware_trap_instruction) {
          cg.brk(trap_code & 0xFFFFU);
        } else {
          const LiveSaveState live = ComputeLiveAcross(instr, false);
          EmitSaveLiveRegs(live);
          EmitRelocMov64(0U, AotRelocKind::kRelocHelperAddr,
                         static_cast<std::uint64_t>(AotHelperId::kBackendPtr));
          cg.mov(cg.x1, cg.x19);
          EmitLoadImm32(cg.w2, trap_code);
          EmitRelocMov64(16U, AotRelocKind::kRelocHelperAddr,
                         static_cast<std::uint64_t>(AotHelperId::kTrapDispatchFn));
          cg.blr(cg.x16);
          EmitRestoreLiveRegs(live);
          EmitLoadAllPromoted();
          cg.b(epilogue_label_);
        }
        return true;
      }

      case hir::Opcode::kDebugBreak: {
        if (module_has_vmx_fp_) {
          EnsureFpcrMode(a64::FpcrMode::kScalar);
        }
        EmitFlushModifiedPromoted();
        if (options_.use_hardware_trap_instruction) {
          cg.brk(0xF000U);
        } else {
          const LiveSaveState live = ComputeLiveAcross(instr, false);
          EmitSaveLiveRegs(live);
          EmitRelocMov64(0U, AotRelocKind::kRelocHelperAddr,
                         static_cast<std::uint64_t>(AotHelperId::kBackendPtr));
          cg.mov(cg.x1, cg.x19);
          EmitLoadImm32(cg.w2, 0xF000U);
          EmitRelocMov64(16U, AotRelocKind::kRelocHelperAddr,
                         static_cast<std::uint64_t>(AotHelperId::kTrapDispatchFn));
          cg.blr(cg.x16);
          EmitRestoreLiveRegs(live);
          EmitLoadAllPromoted();
        }
        return true;
      }

      default:
        return false;
    }
  }

  // CPU-OPT-3: Streamlined constant-target indirection-table dispatch (avoids runtime alignment
  // and bounds checks when target_addr is statically inside [guest_code_base, +guest_code_size)).
  void EmitDirectTableDispatch(std::uint32_t target_addr, bool is_tail = false) {
    CodeGenerator& cg = *cg_;
    EmitLoadImm32(cg.w16, target_addr);
    const bool in_indir = (options_.guest_code_size > 0U && (target_addr & 3U) == 0U &&
                           target_addr >= options_.guest_code_base &&
                           (target_addr - options_.guest_code_base) < options_.guest_code_size);
    if (in_indir) {
      Label call_target;
      const std::uint64_t slot_byte_offset =
          static_cast<std::uint64_t>(target_addr - options_.guest_code_base) * 2ULL;
      if (slot_byte_offset <= 32760ULL) {
        cg.ldr(cg.x17, ptr(cg.x23, static_cast<std::uint32_t>(slot_byte_offset)));
      } else {
        EmitLoadImm64(cg.x17, slot_byte_offset);
        cg.ldr(cg.x17, ptr(cg.x23, cg.x17));
      }
      cg.cbnz(cg.x17, call_target);
      EmitRelocMov64(17U, AotRelocKind::kRelocResolveThunk, 0ULL);
      cg.L(call_target);
    } else {
      EmitRelocMov64(17U, AotRelocKind::kRelocResolveThunk, 0ULL);
    }
    if (is_tail) {
      cg.br(cg.x17);
    } else {
      cg.blr(cg.x17);
    }
  }

  // Fast indirection-table dispatch via pinned x23 with relocatable ResolveFunctionThunk fallback.
  // Expects w16 = 32-bit guest target address.
  void EmitIndirectTableDispatch(bool is_tail = false) {
    CodeGenerator& cg = *cg_;
    Label slow_resolve;
    Label call_target;

    if (options_.guest_code_size > 0U) {
      cg.tst(cg.w16, 3U);
      cg.b(NE, slow_resolve);
      EmitLoadImm32(cg.w17, options_.guest_code_base);
      cg.sub(cg.w17, cg.w16, cg.w17);
      EmitLoadImm32(cg.w0, options_.guest_code_size);
      cg.cmp(cg.w17, cg.w0);
      cg.b(HS, slow_resolve);
      cg.lsr(cg.w17, cg.w17, 2U);
      cg.ldr(cg.x17, ptr(cg.x23, cg.x17, LSL, 3U));
      cg.cbnz(cg.x17, call_target);
    }

    cg.L(slow_resolve);
    EmitRelocMov64(17U, AotRelocKind::kRelocResolveThunk, 0ULL);

    cg.L(call_target);
    if (is_tail) {
      cg.br(cg.x17);
    } else {
      cg.blr(cg.x17);
    }
  }

  a64::A64CpuFeatures features_{};
  AotCompileOptions options_{};
  const PromotionPlan& promotion_;
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> indirect_targets_by_pc_;

  std::vector<std::uint32_t> code_buffer_;
  std::unique_ptr<CodeGenerator> cg_;
  std::vector<AotRelocation> relocations_;

  std::uint32_t used_gpr_mask_ = 0U;
  std::uint32_t used_vec_mask_ = 0U;
  std::uint32_t callee_save_gpr_mask_ = 0U;
  std::uint32_t spill_slot_count_ = 0U;
  bool needs_helper_save_ = false;
  bool use_long_branches_ = false;
  bool use_long_tbz_branches_ = false;

  std::uint32_t current_avoid_gpr_ = 0U;
  std::uint32_t current_avoid_vec_ = 0U;
  std::uint32_t active_temp_gpr_ = 0U;
  std::uint32_t active_temp_vec_ = 0U;

  std::int32_t frame_size_ = 16;
  std::int32_t callee_save_offset_ = 16;
  std::int32_t helper_vec_arg_base_ = 16;
  std::int32_t helper_scalar_arg_base_ = 16;
  std::int32_t spill_base_offset_ = 16;
  std::int32_t flag_slot_base_ = 16;
  std::int32_t temp_gpr_base_ = 16;
  std::int32_t temp_vec_base_ = 16;
  std::int32_t helper_save_base_ = 16;

  std::vector<const hir::HIRValue*> all_values_;
  std::unordered_map<const hir::HIRValue*, std::int32_t> flag_slots_;
  std::unordered_set<const hir::HIRInstr*> fused_compare_instrs_;
  std::unordered_set<const hir::HIRInstr*> fused_elided_instrs_;
  std::unordered_map<const hir::HIRInstr*, const hir::HIRInstr*> fused_branch_to_compare_;
  std::unordered_map<const hir::HIRInstr*, const hir::HIRInstr*> fused_branch_to_extract_bit_;
  std::unordered_map<const hir::HIRValue*, std::uint8_t> direct_promoted_src_;
  std::unordered_map<const hir::HIRValue*, std::uint8_t> direct_promoted_dst_;
  std::unordered_map<const hir::HIRBlock*, Label> block_labels_;
  std::unordered_map<const hir::HIRBlock*, Label> vmx_entry_stub_labels_;
  a64::ModuleFpcrPlan fpcr_plan_{};
  Label epilogue_label_{};
  const hir::HIRBlock* current_block_ = nullptr;
  bool module_has_vmx_fp_ = false;
  a64::FpcrMode fpcr_mode_ = a64::FpcrMode::kScalar;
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

}  // namespace

AotCompiler::AotCompiler(const a64::A64CpuFeatures& features, AotCompileOptions options)
    : features_(features), options_(options) {}

AotCompileResult AotCompiler::CompileHIR(
    hir::HIRModule& module, std::uint32_t guest_addr, std::uint32_t guest_size,
    std::span<const ObservedIndirectSite> indirect_sites) const {
  const auto t_start = std::chrono::steady_clock::now();
  AotCompileResult result{};

  if (module.EntryBlock() == nullptr || guest_addr == 0U) {
    result.error = "Invalid HIRModule or zero guest_addr";
    return result;
  }

  hir::CompilerOptions base_opts{};
  // Register canonical PPCContext virtual-low base offsets (r1 SP, r13 KPCR/TLS; never r2; BUG-02).
  base_opts.AddKnownVirtualLowContextOffset(static_cast<std::uint32_t>(ppc::OffsetOfGpr(1U)));
  base_opts.AddKnownVirtualLowContextOffset(static_cast<std::uint32_t>(ppc::OffsetOfGpr(13U)));
  base_opts.enable_register_allocation = false;

  // 1. Run Tier-2 multi-pass HIR optimizations (or Tier-1 baseline if Tier-2 passes disabled).
  if (options_.enable_tier2_hir_passes) {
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

    // Global backward dead context-store elimination + cross-block load forwarding FIRST so
    // dead CR0..CR7/XER stores across & within blocks are eliminated and counted before DCE!
    RunGlobalContextOptimization(module, result.optimize_stats);
    (void)ctx_prom.Run(module, base_opts);
    RunCrBitAndBranchFolding(module, result.optimize_stats);
    (void)dce.Run(module, base_opts);

    RunAlgebraicAndStrengthReduction(module, result.optimize_stats);
    (void)const_prop.Run(module, base_opts);
    (void)simp.Run(module, base_opts);
    (void)val_red.Run(module, base_opts);
    (void)dce.Run(module, base_opts);

    // Second pass catches branches & dead context stores exposed by constant folding / CR folding.
    RunCrBitAndBranchFolding(module, result.optimize_stats);
    (void)cf_simp.Run(module, base_opts);
    cfa.Run(module, base_opts);
    (void)ctx_prom.Run(module, base_opts);
    RunGlobalContextOptimization(module, result.optimize_stats);
    (void)dce.Run(module, base_opts);

    // Loop-Invariant Code Motion (hoists read-only context loads & invariant ALU/Vec ops).
    RunLoopInvariantCodeMotion(module, result.optimize_stats);

    // Final fixed-point cleanup + late memory sequence combination.
    (void)const_prop.Run(module, base_opts);
    (void)simp.Run(module, base_opts);
    (void)val_red.Run(module, base_opts);
    (void)mem_comb.Run(module, base_opts);
    (void)dce.Run(module, base_opts);
    cfa.Run(module, base_opts);

    // Schedule single-use integer Compare* or constant-bit kExtractBit immediately before its
    // BranchTrue/BranchFalse so RegisterAllocationPass keeps operands live to the branch and
    // AotEmitter fuses cmp + b.<cc> / cbz / cbnz / tbz / tbnz!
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
      result.error = "Tier-1 HIR pre-pass failed";
      return result;
    }
  }

  if (options_.validate_hir) {
    const hir::ValidationResult vr = hir::HIRValidator::Validate(module);
    if (!vr.valid) {
      result.error = vr.errors.empty() ? "Post-Tier-2 HIR validation failed" : vr.errors.front();
      return result;
    }
  }

  // 3. Plan cross-block hot PPCContext register promotion and run linear-scan regalloc on
  //    the remaining non-promoted register pools (zero interference!).
  const PromotionPlan promotion =
      BuildPromotionPlan(module, options_.enable_context_register_promotion);
  result.optimize_stats.promoted_gpr_slots = CountBits(promotion.promoted_gpr_mask);
  result.optimize_stats.promoted_vec_slots = CountBits(promotion.promoted_vec_mask);

  hir::CompilerOptions regalloc_opts = base_opts;
  regalloc_opts.enable_register_allocation = true;
  regalloc_opts.allocatable_gpr_mask &= ~promotion.promoted_gpr_mask;
  regalloc_opts.allocatable_vec_mask &= ~promotion.promoted_vec_mask;
  // Never allocate x18 or pinned x19..x23.
  regalloc_opts.allocatable_gpr_mask &= 0x1F00FFFFU;

  module.ClearRegisterAllocationInfo();
  hir::RegisterAllocationPass regalloc;
  (void)regalloc.Run(module, regalloc_opts);

  // 4. Emit relocatable ARM64 machine code with explicit relocations.
  AotRelocatableEmitter emitter(features_, options_, promotion, indirect_sites);
  AotRelocatableEmitter::Output emitted = emitter.EmitModule(module);
  if (!emitted.ok || emitted.words.empty()) {
    result.error = emitted.error.empty() ? "AotRelocatableEmitter failed" : emitted.error;
    return result;
  }

  // 5. Mandatory binary audit (ZERO x18, ZERO SME SMSTART/SMSTOP).
  result.audit_report = a64::AuditArm64Instructions(emitted.words);
  if (!result.audit_report.IsClean()) {
    result.error = "Tier-2 AOT emitted code failed A64 binary audit";
    return result;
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

  const auto t_end = std::chrono::steady_clock::now();
  result.compile_time_us =
      static_cast<double>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count()) /
      1000.0;
  result.ok = true;
  return result;
}

AotCompileResult AotCompiler::CompileGuestFunction(
    const memory::Memory& memory, std::uint32_t start_addr, std::uint32_t end_addr,
    std::span<const ObservedIndirectSite> indirect_sites) const {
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
  return CompileHIR(builder.Module(), start_addr, guest_size, indirect_sites);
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
