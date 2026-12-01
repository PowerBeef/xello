// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/hir/hir_pass.h"

#include "passes/hir_scratch.h"

#include <algorithm>
#include <cstdint>

namespace xello::cpu::hir {

namespace {

inline constexpr std::uint64_t k_abi_vlow_min = 0x00010000ULL;  // 64 KiB above 0
inline constexpr std::uint64_t k_abi_vlow_max = 0x9FFEFFFFULL;  // 64 KiB below 0xA0000000
inline constexpr std::uint64_t k_physical_mirror_start = 0xA0000000ULL;
inline constexpr std::uint64_t k_e000_mirror_start = 0xE0000000ULL;
inline constexpr std::uint64_t k_u32_max = 0xFFFFFFFFULL;

struct AddrInterval {
  std::uint64_t lo = 0ULL;
  std::uint64_t hi = k_u32_max;
  bool known = false;
};

[[nodiscard]] bool AllUsesAreByteSwap(const HIRValue* val) noexcept {
  if (!val->HasUses()) {
    return false;
  }
  for (const Use* u = val->use_head; u != nullptr; u = u->next) {
    if (u->instr == nullptr || u->instr->opcode != Opcode::kByteSwap) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool IsMemoryAddrOpcode(Opcode op) noexcept {
  switch (op) {
    case Opcode::kLoad:
    case Opcode::kStore:
    case Opcode::kMemsetZero128:
    case Opcode::kLoadAcquireReserve:
    case Opcode::kStoreReleaseConditional:
    case Opcode::kAtomicCompareExchange:
    case Opcode::kAtomicAdd:
    case Opcode::kAtomicExchange:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] std::uint64_t MemoryAccessBytes(const HIRInstr* instr) noexcept {
  switch (instr->opcode) {
    case Opcode::kMemsetZero128:
      return 128ULL;
    case Opcode::kStore:
    case Opcode::kStoreReleaseConditional:
      if (instr->src2.value != nullptr) {
        const std::uint32_t sz = TypeByteSize(instr->src2.value->type);
        return sz > 0U ? static_cast<std::uint64_t>(sz) : 16ULL;
      }
      return 16ULL;
    case Opcode::kLoad:
    case Opcode::kLoadAcquireReserve:
    case Opcode::kAtomicCompareExchange:
    case Opcode::kAtomicAdd:
    case Opcode::kAtomicExchange:
      if (instr->dest != nullptr) {
        const std::uint32_t sz = TypeByteSize(instr->dest->type);
        return sz > 0U ? static_cast<std::uint64_t>(sz) : 16ULL;
      }
      return 16ULL;
    default:
      return 16ULL;
  }
}

[[nodiscard]] bool IsLoopInvariantForBlock(const HIRValue* val,
                                           const HIRBlock* loop_block) noexcept {
  if (val == nullptr) {
    return false;
  }
  if (val->IsConstant()) {
    return true;
  }
  if (val->def == nullptr || val->def->block == nullptr) {
    return false;
  }
  return val->def->block != loop_block && val->def->block->Dominates(loop_block);
}

[[nodiscard]] bool HasSideEffectsBetween(const HIRInstr* first_excl,
                                         const HIRInstr* last_excl) noexcept {
  for (const HIRInstr* cur = first_excl->next; cur != nullptr && cur != last_excl;
       cur = cur->next) {
    if (cur->opcode == Opcode::kComment || cur->opcode == Opcode::kNop) {
      continue;
    }
    if (cur->Info().HasSideEffects() || cur->Info().IsMemory()) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] HIRInstr* FirstRealInstr(HIRBlock* block) noexcept {
  for (HIRInstr* i = block->instr_head; i != nullptr; i = i->next) {
    if (i->opcode != Opcode::kComment && i->opcode != Opcode::kNop) {
      return i;
    }
  }
  return nullptr;
}

// Stage 1: Fuse ByteSwap + Load / Store into kBigEndian flags (eliding double swaps).
bool FuseEndianSwaps(HIRModule& module) {
  bool changed = false;

  for (HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
    for (HIRInstr* instr = b->instr_head; instr != nullptr;) {
      HIRInstr* next = instr->next;

      // ByteSwap(Load(ea)) -> Load(ea, flags ^ kBigEndian)
      if (instr->opcode == Opcode::kByteSwap && instr->dest->type != TypeName::kInt8) {
        HIRValue* src = instr->src1.value;
        if (src->def != nullptr &&
            (src->def->opcode == Opcode::kLoad ||
             src->def->opcode == Opcode::kLoadAcquireReserve) &&
            AllUsesAreByteSwap(src)) {
          src->def->flags ^= static_cast<std::uint16_t>(MemFlags::kBigEndian);
          Use* u = src->use_head;
          while (u != nullptr) {
            Use* u_next = u->next;
            HIRInstr* swap_instr = u->instr;
            if (swap_instr == next) {
              next = swap_instr->next;
            }
            HIRInstr::ReplaceAllUsesWith(swap_instr->dest, src);
            swap_instr->Remove();
            u = u_next;
          }
          changed = true;
          instr = next;
          continue;
        }
      }

      // Store(ea, ByteSwap(v)) -> Store(ea, v, flags ^ kBigEndian)
      if (instr->opcode == Opcode::kStore || instr->opcode == Opcode::kStoreReleaseConditional) {
        while (instr->src2.value != nullptr && instr->src2.value->type != TypeName::kInt8 &&
               instr->src2.value->def != nullptr &&
               instr->src2.value->def->opcode == Opcode::kByteSwap) {
          HIRValue* swapped = instr->src2.value;
          HIRInstr* swap_def = swapped->def;
          HIRValue* orig = swap_def->src1.value;
          instr->flags ^= static_cast<std::uint16_t>(MemFlags::kBigEndian);
          instr->SetSrc2(orig);
          if (!swapped->HasUses()) {
            if (swap_def == next) {
              next = swap_def->next;
            }
            swap_def->Remove();
          }
          changed = true;
        }
      }

      instr = next;
    }
  }

  return changed;
}

// Stage 2: Sound modular 32-bit [lo, hi] address interval analysis for kKnownVirtualLow /
// kKnownPhysicalDirect. Rejects any kAdd/kSub that can cross 0xA0000000, cross 0xE0000000, or
// wrap modulo 2^32 (C-5).
bool AnnotateAddressRanges(HIRModule& module, const CompilerOptions& options) {
  bool changed = false;

  detail::SmallBuffer<HIRBlock*, 64U> order;
  if (module.IsCfgValid() && !module.RpoBlocks().empty()) {
    for (HIRBlock* b : module.RpoBlocks()) {
      order.PushBack(b);
    }
  } else {
    for (HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
      order.PushBack(b);
    }
  }

  detail::SmallBuffer<AddrInterval, 128U> intervals;
  intervals.Resize(module.ValueCount(), AddrInterval{});

  auto interval_of = [&](const HIRValue* v) noexcept -> AddrInterval {
    if (v == nullptr || !IsIntegerType(v->type)) {
      return AddrInterval{};
    }
    if (v->IsConstant()) {
      const std::uint64_t c = v->ConstantMaskedUint64() & k_u32_max;
      return AddrInterval{.lo = c, .hi = c, .known = true};
    }
    if (v->ordinal < intervals.Size() && intervals[v->ordinal].known) {
      return intervals[v->ordinal];
    }
    if (v->IsKnownVirtualLow()) {
      return AddrInterval{.lo = 0ULL, .hi = k_physical_mirror_start - 1ULL, .known = true};
    }
    if (v->IsKnownPhysicalDirect()) {
      return AddrInterval{
          .lo = k_physical_mirror_start, .hi = k_e000_mirror_start - 1ULL, .known = true};
    }
    return AddrInterval{};
  };

  // Exact modulo-2^32 constant addition without wraparound: either positive unsigned addition
  // stays <= 0xFFFFFFFF, or negative signed displacement (>= 0x80000000) stays >= 0.
  auto add_const_u32 = [](const AddrInterval& base, std::uint64_t u32) noexcept -> AddrInterval {
    if (!base.known) {
      return AddrInterval{};
    }
    if (u32 == 0ULL) {
      return base;
    }
    if (base.hi + u32 <= k_u32_max) {
      return AddrInterval{.lo = base.lo + u32, .hi = base.hi + u32, .known = true};
    }
    if (u32 >= 0x80000000ULL) {
      const std::uint64_t neg = 0x1'0000'0000ULL - u32;
      if (base.lo >= neg) {
        return AddrInterval{.lo = base.lo - neg, .hi = base.hi - neg, .known = true};
      }
    }
    return AddrInterval{};
  };

  auto type_max_u32 = [](TypeName t) noexcept -> std::uint64_t {
    if (t == TypeName::kInt8) {
      return 0xFFULL;
    }
    if (t == TypeName::kInt16) {
      return 0xFFFFULL;
    }
    return k_u32_max;
  };

  for (HIRBlock* b : order) {
    for (HIRInstr* instr = b->instr_head; instr != nullptr; instr = instr->next) {
      if (instr->dest != nullptr && IsIntegerType(instr->dest->type)) {
        AddrInterval res{};
        switch (instr->opcode) {
          case Opcode::kLoadContext: {
            const auto off = static_cast<std::uint32_t>(instr->src1.offset);
            if (options.IsKnownVirtualLowContextOffset(off)) {
              res = AddrInterval{.lo = k_abi_vlow_min, .hi = k_abi_vlow_max, .known = true};
            }
            break;
          }
          case Opcode::kAssign: {
            res = interval_of(instr->src1.value);
            break;
          }
          case Opcode::kTruncate: {
            const AddrInterval src_iv = interval_of(instr->src1.value);
            const std::uint64_t cap = type_max_u32(instr->dest->type);
            if (src_iv.known && src_iv.hi <= cap) {
              res = src_iv;
            } else if (cap < k_u32_max) {
              res = AddrInterval{.lo = 0ULL, .hi = cap, .known = true};
            }
            break;
          }
          case Opcode::kZeroExtend: {
            const AddrInterval src_iv = interval_of(instr->src1.value);
            const std::uint64_t src_cap = type_max_u32(instr->src1.value->type);
            if (src_iv.known) {
              res =
                  AddrInterval{.lo = src_iv.lo, .hi = std::min(src_iv.hi, src_cap), .known = true};
            } else if (src_cap < k_u32_max) {
              res = AddrInterval{.lo = 0ULL, .hi = src_cap, .known = true};
            }
            break;
          }
          case Opcode::kAdd:
          case Opcode::kSub: {
            HIRValue* lhs = instr->src1.value;
            HIRValue* rhs = instr->src2.value;
            if (rhs->IsConstant()) {
              const std::uint64_t raw = rhs->ConstantMaskedUint64() & k_u32_max;
              const std::uint64_t u32 =
                  (instr->opcode == Opcode::kSub) ? ((0ULL - raw) & k_u32_max) : raw;
              res = add_const_u32(interval_of(lhs), u32);
            } else if (instr->opcode == Opcode::kAdd && lhs->IsConstant()) {
              const std::uint64_t u32 = lhs->ConstantMaskedUint64() & k_u32_max;
              res = add_const_u32(interval_of(rhs), u32);
            }
            break;
          }
          case Opcode::kAnd: {
            HIRValue* lhs = instr->src1.value;
            HIRValue* rhs = instr->src2.value;
            const HIRValue* mask_val = nullptr;
            const HIRValue* other_val = nullptr;
            if (rhs->IsConstant()) {
              mask_val = rhs;
              other_val = lhs;
            } else if (lhs->IsConstant()) {
              mask_val = lhs;
              other_val = rhs;
            }
            if (mask_val != nullptr) {
              const std::uint64_t m = mask_val->ConstantMaskedUint64() & k_u32_max;
              const AddrInterval other_iv = interval_of(other_val);
              const std::uint64_t hi = other_iv.known ? std::min(other_iv.hi, m) : m;
              res = AddrInterval{.lo = 0ULL, .hi = hi, .known = true};
            }
            break;
          }
          default:
            break;
        }

        if (res.known && instr->dest->ordinal < intervals.Size()) {
          intervals[instr->dest->ordinal] = res;
          if (res.hi < k_physical_mirror_start) {
            instr->dest->SetFlag(ValueFlags::kKnownVirtualLow);
          } else if (res.lo >= k_physical_mirror_start && res.hi < k_e000_mirror_start) {
            instr->dest->SetFlag(ValueFlags::kKnownPhysicalDirect);
          }
        }
      }

      if (IsMemoryAddrOpcode(instr->opcode)) {
        const AddrInterval ea_iv = interval_of(instr->src1.value);
        const std::uint64_t access_bytes = MemoryAccessBytes(instr);
        const auto cur_flags = static_cast<MemFlags>(instr->flags);
        // Require the ENTIRE [ea, ea + access_bytes) span to lie strictly below the boundary so
        // unaligned 4-16 B accesses at 0x9FFFFFFC / 0xDFFFFFFC (or 128 B dcbz) never elide dirty
        // marks or +0x1000 physical-mirror shifts (BUG-06).
        if (ea_iv.known && access_bytes <= k_physical_mirror_start &&
            ea_iv.hi <= k_physical_mirror_start - access_bytes &&
            !HasMemFlag(cur_flags, MemFlags::kKnownVirtualLow)) {
          instr->flags |= static_cast<std::uint16_t>(MemFlags::kKnownVirtualLow);
          changed = true;
        } else if (ea_iv.known && ea_iv.lo >= k_physical_mirror_start &&
                   access_bytes <= k_e000_mirror_start &&
                   ea_iv.hi <= k_e000_mirror_start - access_bytes &&
                   !HasMemFlag(cur_flags, MemFlags::kKnownPhysicalDirect)) {
          instr->flags |= static_cast<std::uint16_t>(MemFlags::kKnownPhysicalDirect);
          changed = true;
        }
      }
    }
  }

  return changed;
}

// Stage 3: Detect canonical short lwarx/ldarx + RMW + stwcx./stdcx. loops
// and lower them to kAtomicAdd / kAtomicExchange / kAtomicCompareExchange
// for ARM64 FEAT_LSE (LDADDAL / SWPAL / CASAL) fast paths.
bool FuseLlScIdioms(HIRModule& module) {
  bool changed = false;

  for (HIRBlock* b = module.EntryBlock(); b != nullptr;) {
    HIRBlock* next_block = b->next;
    HIRInstr* first = FirstRealInstr(b);
    if (first == nullptr || first->opcode != Opcode::kLoadAcquireReserve) {
      b = next_block;
      continue;
    }

    HIRInstr* ll = first;
    HIRValue* ea = ll->src1.value;
    HIRValue* v_old = ll->dest;
    const auto ll_flags = static_cast<MemFlags>(ll->flags);
    const bool ll_be = HasMemFlag(ll_flags, MemFlags::kBigEndian);

    // Pattern A & C: Single-block LL/SC retry loop (AtomicAdd / AtomicExchange).
    HIRInstr* term = b->instr_tail;
    if (term != nullptr && term->opcode == Opcode::kBranchFalse && term->src2.label != nullptr &&
        term->src2.label->block == b && term->src1.value != nullptr &&
        term->src1.value->def != nullptr &&
        term->src1.value->def->opcode == Opcode::kStoreReleaseConditional &&
        term->src1.value->def->block == b) {
      HIRInstr* sc = term->src1.value->def;
      const auto sc_flags = static_cast<MemFlags>(sc->flags);
      const bool sc_be = HasMemFlag(sc_flags, MemFlags::kBigEndian);

      if (sc->src1.value == ea && sc->src2.value->type == v_old->type && ll_be == sc_be &&
          !HasSideEffectsBetween(ll, sc) && !HasSideEffectsBetween(sc, term)) {
        HIRValue* stored_val = sc->src2.value;
        const auto merged_flags = static_cast<std::uint16_t>(ll_flags | sc_flags);

        // Pattern A: v_new = Add(v_old, delta) or Sub(v_old, delta) -> kAtomicAdd
        // (LE lowers to FEAT_LSE LDADDAL; BE lowers to FEAT_LSE CASAL retry loop — H-10).
        if (stored_val->def != nullptr && stored_val->def->block == b &&
            (stored_val->def->opcode == Opcode::kAdd || stored_val->def->opcode == Opcode::kSub)) {
          HIRInstr* rmw = stored_val->def;
          HIRValue* delta = nullptr;
          bool negate_delta = false;
          if (rmw->src1.value == v_old && IsLoopInvariantForBlock(rmw->src2.value, b)) {
            delta = rmw->src2.value;
            negate_delta = (rmw->opcode == Opcode::kSub);
          } else if (rmw->opcode == Opcode::kAdd && rmw->src2.value == v_old &&
                     IsLoopInvariantForBlock(rmw->src1.value, b)) {
            delta = rmw->src1.value;
          }

          if (delta != nullptr) {
            HIRValue* atomic_delta = delta;
            if (negate_delta) {
              HIRInstr* neg_instr = module.AllocInstr(Opcode::kNeg, 0U, rmw->guest_pc);
              HIRValue* neg_val = module.AllocValue(delta->type);
              neg_val->def = neg_instr;
              neg_instr->dest = neg_val;
              neg_instr->SetSrc1(delta);
              b->InsertBefore(ll, neg_instr);
              atomic_delta = neg_val;
            }

            HIRInstr* atomic_add =
                module.AllocInstr(Opcode::kAtomicAdd, merged_flags, ll->guest_pc);
            HIRValue* res_old = module.AllocValue(v_old->type);
            res_old->def = atomic_add;
            atomic_add->dest = res_old;
            atomic_add->SetSrc1(ea);
            atomic_add->SetSrc2(atomic_delta);
            b->InsertBefore(ll, atomic_add);

            HIRInstr::ReplaceAllUsesWith(v_old, res_old);
            HIRInstr::ReplaceAllUsesWith(sc->dest, module.CreateConstantUint8(1U));
            term->Remove();
            sc->Remove();
            ll->Remove();
            module.InvalidateCfg();
            changed = true;
            b = next_block;
            continue;
          }
        }

        // Pattern C: stored_val is loop-invariant -> kAtomicExchange (both LE and BE safe!).
        if (IsLoopInvariantForBlock(stored_val, b)) {
          HIRInstr* atomic_xchg =
              module.AllocInstr(Opcode::kAtomicExchange, merged_flags, ll->guest_pc);
          HIRValue* res_old = module.AllocValue(v_old->type);
          res_old->def = atomic_xchg;
          atomic_xchg->dest = res_old;
          atomic_xchg->SetSrc1(ea);
          atomic_xchg->SetSrc2(stored_val);
          b->InsertBefore(ll, atomic_xchg);

          HIRInstr::ReplaceAllUsesWith(v_old, res_old);
          HIRInstr::ReplaceAllUsesWith(sc->dest, module.CreateConstantUint8(1U));
          term->Remove();
          sc->Remove();
          ll->Remove();
          module.InvalidateCfg();
          changed = true;
          b = next_block;
          continue;
        }
      }
    }

    // Pattern B: Canonical 2-block LL/SC Compare-Exchange loop (CASAL, both LE and BE safe!).
    if (term != nullptr &&
        (term->opcode == Opcode::kBranchTrue || term->opcode == Opcode::kBranchFalse) &&
        term->src1.value != nullptr && term->src1.value->def != nullptr &&
        term->src1.value->def->block == b && term->src2.label != nullptr &&
        term->src2.label->block != nullptr && b->next != nullptr) {
      HIRInstr* cmp = term->src1.value->def;
      const bool mismatch_branches_out =
          (term->opcode == Opcode::kBranchTrue && cmp->opcode == Opcode::kCompareNe) ||
          (term->opcode == Opcode::kBranchFalse && cmp->opcode == Opcode::kCompareEq);

      HIRBlock* b2 = b->next;
      HIRLabel* exit_label = term->src2.label;
      if (mismatch_branches_out && b2->incoming_edge_count == 1U && b2->next == exit_label->block &&
          !HasSideEffectsBetween(ll, term)) {
        HIRValue* expected = nullptr;
        if (cmp->src1.value == v_old && IsLoopInvariantForBlock(cmp->src2.value, b)) {
          expected = cmp->src2.value;
        } else if (cmp->src2.value == v_old && IsLoopInvariantForBlock(cmp->src1.value, b)) {
          expected = cmp->src1.value;
        }

        HIRInstr* b2_first = FirstRealInstr(b2);
        HIRInstr* b2_term = b2->instr_tail;
        if (expected != nullptr && b2_first != nullptr &&
            b2_first->opcode == Opcode::kStoreReleaseConditional && b2_term != nullptr &&
            b2_term->opcode == Opcode::kBranchFalse && b2_term->src1.value == b2_first->dest &&
            b2_term->src2.label != nullptr && b2_term->src2.label->block == b &&
            !HasSideEffectsBetween(b2_first, b2_term)) {
          HIRInstr* sc = b2_first;
          HIRValue* desired = sc->src2.value;
          const auto sc_flags = static_cast<MemFlags>(sc->flags);
          const bool sc_be = HasMemFlag(sc_flags, MemFlags::kBigEndian);

          bool b2_has_external_live_defs = false;
          for (const HIRInstr* cur = b2->instr_head; cur != nullptr; cur = cur->next) {
            if (cur == sc || cur == b2_term || cur->dest == nullptr) {
              continue;
            }
            for (const Use* u = cur->dest->use_head; u != nullptr; u = u->next) {
              if (u->instr == nullptr || u->instr->block != b2) {
                b2_has_external_live_defs = true;
                break;
              }
            }
            if (b2_has_external_live_defs) {
              break;
            }
          }

          if (!b2_has_external_live_defs && sc->src1.value == ea && desired->type == v_old->type &&
              ll_be == sc_be && IsLoopInvariantForBlock(desired, b) &&
              IsLoopInvariantForBlock(desired, b2)) {
            const auto merged_flags = static_cast<std::uint16_t>(ll_flags | sc_flags);

            HIRInstr* cas =
                module.AllocInstr(Opcode::kAtomicCompareExchange, merged_flags, ll->guest_pc);
            HIRValue* cas_old = module.AllocValue(v_old->type);
            cas_old->def = cas;
            cas->dest = cas_old;
            cas->SetSrc1(ea);
            cas->SetSrc2(expected);
            cas->SetSrc3(desired);
            b->InsertBefore(ll, cas);

            b2_term->Remove();
            if (sc->dest->HasUses()) {
              HIRInstr* eq_instr = module.AllocInstr(Opcode::kCompareEq, 0U, sc->guest_pc);
              HIRValue* eq_val = module.AllocValue(TypeName::kInt8);
              eq_val->def = eq_instr;
              eq_instr->dest = eq_val;
              eq_instr->SetSrc1(cas_old);
              eq_instr->SetSrc2(expected);
              b->InsertAfter(cas, eq_instr);
              HIRInstr::ReplaceAllUsesWith(sc->dest, eq_val);
            }

            HIRInstr::ReplaceAllUsesWith(v_old, cas_old);
            term->ReplaceOpcode(Opcode::kBranch);
            term->src1.label = exit_label;
            ll->Remove();

            next_block = b2->next;
            module.RemoveBlock(b2);
            changed = true;
            b = next_block;
            continue;
          }
        }
      }
    }

    b = next_block;
  }

  return changed;
}

}  // namespace

bool MemorySequenceCombinationPass::Run(HIRModule& module, const CompilerOptions& options) {
  if (module.EntryBlock() == nullptr) {
    return false;
  }

  ControlFlowAnalysisPass cfa;
  if (!module.IsCfgValid()) {
    cfa.Run(module, options);
  }

  bool changed = false;
  if (FuseEndianSwaps(module)) {
    changed = true;
  }
  if (AnnotateAddressRanges(module, options)) {
    changed = true;
  }
  if (FuseLlScIdioms(module)) {
    changed = true;
    cfa.Run(module, options);
  }
  return changed;
}

}  // namespace xello::cpu::hir
