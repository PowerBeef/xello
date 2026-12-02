// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/bit_ops.h"
#include "xello/base/endian.h"
#include "xello/cpu/hir/hir_pass.h"

#include "passes/hir_scratch.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <ranges>
#include <utility>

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

struct CtxByteRange {
  std::uint32_t offset = 0U;
  std::uint32_t size = 0U;
};

[[nodiscard]] constexpr bool CtxRangesOverlap(std::uint32_t off1, std::uint32_t sz1,
                                              std::uint32_t off2, std::uint32_t sz2) noexcept {
  return off1 < (off2 + sz2) && off2 < (off1 + sz1);
}

[[nodiscard]] bool OverlapsAnyCtxRange(std::uint32_t offset, std::uint32_t size,
                                       std::span<const CtxByteRange> ranges) noexcept {
  for (const auto& r : ranges) {
    if (CtxRangesOverlap(offset, size, r.offset, r.size)) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool HasFlagConsumer(const HIRValue* val) noexcept {
  if (val == nullptr) {
    return false;
  }
  for (const Use* u = val->use_head; u != nullptr; u = u->next) {
    if (u->instr != nullptr &&
        (u->instr->opcode == Opcode::kDidCarry || u->instr->opcode == Opcode::kDidSaturate)) {
      return true;
    }
  }
  return false;
}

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
    case Opcode::kAtomicOr:
    case Opcode::kAtomicAnd:
    case Opcode::kAtomicXor:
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
    case Opcode::kAtomicOr:
    case Opcode::kAtomicAnd:
    case Opcode::kAtomicXor:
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
          case Opcode::kBitfieldExtract: {
            const BitfieldImm bf = UnpackBitfieldImm(instr->src2.imm_u64);
            const std::uint64_t ext_mask =
                (xello::base::BitMask<std::uint64_t>(bf.width) << bf.dst_lsb) & k_u32_max;
            res = AddrInterval{.lo = 0ULL, .hi = ext_mask, .known = true};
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

[[nodiscard]] bool AppearsBeforeInBlock(const HIRInstr* earlier, const HIRInstr* later) noexcept {
  if (earlier == nullptr || later == nullptr || earlier->block != later->block) {
    return false;
  }
  for (const HIRInstr* cur = earlier->next; cur != nullptr; cur = cur->next) {
    if (cur == later) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool HasDisallowedSideEffectsBetween(const HIRInstr* first_excl,
                                                   const HIRInstr* last_excl,
                                                   bool allow_store_context) noexcept {
  for (const HIRInstr* cur = first_excl->next; cur != nullptr && cur != last_excl;
       cur = cur->next) {
    if (cur->opcode == Opcode::kComment || cur->opcode == Opcode::kNop) {
      continue;
    }
    if (allow_store_context && cur->opcode == Opcode::kStoreContext) {
      continue;
    }
    if (cur->Info().HasSideEffects() || cur->Info().IsMemory()) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool HasFlagOpBetween(const HIRInstr* first_excl,
                                    const HIRInstr* last_excl) noexcept {
  for (const HIRInstr* cur = first_excl->next; cur != nullptr && cur != last_excl;
       cur = cur->next) {
    if (cur->opcode == Opcode::kDidCarry || cur->opcode == Opcode::kDidSaturate) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool ValuesEquivalent(const HIRValue* a, const HIRValue* b,
                                    std::span<const CtxByteRange> stored_ctx,
                                    std::uint32_t depth = 0U) noexcept {
  if (a == b) {
    return true;
  }
  if (a == nullptr || b == nullptr || a->type != b->type) {
    return false;
  }
  if (a->IsConstant() && b->IsConstant()) {
    return IsIntegerType(a->type) && a->ConstantMaskedUint64() == b->ConstantMaskedUint64();
  }
  if (depth >= 4U || a->def == nullptr || b->def == nullptr) {
    return false;
  }
  const HIRInstr* da = a->def;
  const HIRInstr* db = b->def;
  if (da->opcode != db->opcode || da->flags != db->flags) {
    return false;
  }
  switch (da->opcode) {
    case Opcode::kLoadContext: {
      if (da->src1.offset != db->src1.offset) {
        return false;
      }
      const auto off = static_cast<std::uint32_t>(da->src1.offset);
      const std::uint32_t sz = TypeByteSize(a->type);
      return da->block == db->block && !OverlapsAnyCtxRange(off, sz, stored_ctx);
    }
    case Opcode::kAssign:
    case Opcode::kTruncate:
    case Opcode::kZeroExtend:
    case Opcode::kSignExtend:
    case Opcode::kNot:
    case Opcode::kNeg:
      return ValuesEquivalent(da->src1.value, db->src1.value, stored_ctx, depth + 1U);
    case Opcode::kBitfieldExtract:
      return da->src2.imm_u64 == db->src2.imm_u64 &&
             ValuesEquivalent(da->src1.value, db->src1.value, stored_ctx, depth + 1U);
    case Opcode::kAdd:
    case Opcode::kAnd:
    case Opcode::kOr:
    case Opcode::kXor:
      return (ValuesEquivalent(da->src1.value, db->src1.value, stored_ctx, depth + 1U) &&
              ValuesEquivalent(da->src2.value, db->src2.value, stored_ctx, depth + 1U)) ||
             (ValuesEquivalent(da->src1.value, db->src2.value, stored_ctx, depth + 1U) &&
              ValuesEquivalent(da->src2.value, db->src1.value, stored_ctx, depth + 1U));
    case Opcode::kSub:
      return ValuesEquivalent(da->src1.value, db->src1.value, stored_ctx, depth + 1U) &&
             ValuesEquivalent(da->src2.value, db->src2.value, stored_ctx, depth + 1U);
    default:
      return false;
  }
}

[[nodiscard]] bool IsPureLoopInvariantExpr(const HIRValue* val, const HIRBlock* loop_block,
                                           std::span<const CtxByteRange> stored_ctx,
                                           std::uint32_t depth = 0U) noexcept {
  if (val == nullptr) {
    return false;
  }
  if (IsLoopInvariantForBlock(val, loop_block)) {
    return true;
  }
  if (depth >= 4U || val->def == nullptr || val->def->block != loop_block || HasFlagConsumer(val)) {
    return false;
  }
  const HIRInstr* d = val->def;
  switch (d->opcode) {
    case Opcode::kLoadContext: {
      const auto off = static_cast<std::uint32_t>(d->src1.offset);
      const std::uint32_t sz = TypeByteSize(val->type);
      return !OverlapsAnyCtxRange(off, sz, stored_ctx);
    }
    case Opcode::kAssign:
    case Opcode::kTruncate:
    case Opcode::kZeroExtend:
    case Opcode::kSignExtend:
    case Opcode::kNot:
    case Opcode::kNeg:
    case Opcode::kBitfieldExtract:
      return IsPureLoopInvariantExpr(d->src1.value, loop_block, stored_ctx, depth + 1U);
    case Opcode::kAdd:
    case Opcode::kSub:
    case Opcode::kAnd:
    case Opcode::kOr:
    case Opcode::kXor:
      return IsPureLoopInvariantExpr(d->src1.value, loop_block, stored_ctx, depth + 1U) &&
             IsPureLoopInvariantExpr(d->src2.value, loop_block, stored_ctx, depth + 1U);
    default:
      return false;
  }
}

void HoistPureExprBefore(HIRBlock* b, HIRInstr* anchor, HIRValue* val,
                         std::uint32_t depth = 0U) noexcept {
  if (val == nullptr || val->IsConstant() || val->def == nullptr || val->def->block != b ||
      depth >= 4U) {
    return;
  }
  HIRInstr* d = val->def;
  if (d == anchor || AppearsBeforeInBlock(d, anchor)) {
    return;
  }
  const auto& info = d->Info();
  if (info.src1 == OperandKind::kValue) {
    HoistPureExprBefore(b, anchor, d->src1.value, depth + 1U);
  }
  if (info.src2 == OperandKind::kValue) {
    HoistPureExprBefore(b, anchor, d->src2.value, depth + 1U);
  }
  if (info.src3 == OperandKind::kValue) {
    HoistPureExprBefore(b, anchor, d->src3.value, depth + 1U);
  }
  b->RemoveInstr(d);
  b->InsertBefore(anchor, d);
}

// Stage 3: Detect canonical short lwarx/ldarx + RMW + stwcx./stdcx. loops
// and lower them to kAtomicAdd / kAtomicOr / kAtomicAnd / kAtomicXor / kAtomicExchange /
// kAtomicCompareExchange for ARM64 FEAT_LSE (LDADDAL / LDSETAL / LDCLRAL / LDEORAL / SWPAL /
// CASAL) fast paths.
bool FuseLlScIdioms(HIRModule& module) {
  bool changed = false;

  for (HIRBlock* b = module.EntryBlock(); b != nullptr;) {
    HIRBlock* next_block = b->next;

    // Locate the first kLoadAcquireReserve in `b`, ensuring no side-effecting or guest memory
    // instruction precedes it (allowing pure address computation such as LoadContext + Truncate).
    HIRInstr* ll = nullptr;
    for (HIRInstr* cur = b->instr_head; cur != nullptr; cur = cur->next) {
      if (cur->opcode == Opcode::kComment || cur->opcode == Opcode::kNop) {
        continue;
      }
      if (cur->opcode == Opcode::kLoadAcquireReserve) {
        ll = cur;
        break;
      }
      if (cur->Info().HasSideEffects() || cur->Info().IsMemory()) {
        break;
      }
    }
    if (ll == nullptr) {
      b = next_block;
      continue;
    }

    HIRValue* ea = ll->src1.value;
    HIRValue* v_old = ll->dest;
    const auto ll_flags = static_cast<MemFlags>(ll->flags);
    const bool ll_be = HasMemFlag(ll_flags, MemFlags::kBigEndian);

    // Collect context stores in `b` and prove zero loop-carried context dependencies
    // (no kStoreContext in `b` may overlap any kLoadContext in `b`).
    detail::SmallBuffer<CtxByteRange, 16U> stored_ctx;
    for (const HIRInstr* cur = b->instr_head; cur != nullptr; cur = cur->next) {
      if (cur->opcode == Opcode::kStoreContext && cur->src2.value != nullptr) {
        stored_ctx.PushBack(CtxByteRange{.offset = static_cast<std::uint32_t>(cur->src1.offset),
                                         .size = TypeByteSize(cur->src2.value->type)});
      }
    }
    bool has_ctx_loop_carry = false;
    for (const HIRInstr* cur = b->instr_head; cur != nullptr; cur = cur->next) {
      if (cur->opcode == Opcode::kLoadContext && cur->dest != nullptr) {
        if (OverlapsAnyCtxRange(static_cast<std::uint32_t>(cur->src1.offset),
                                TypeByteSize(cur->dest->type), stored_ctx.Span())) {
          has_ctx_loop_carry = true;
          break;
        }
      }
    }

    // Pattern A & C: Single-block LL/SC retry loop (AtomicAdd / Or / And / Xor / Exchange).
    HIRInstr* term = b->instr_tail;
    if (!has_ctx_loop_carry && term != nullptr && term->opcode == Opcode::kBranchFalse &&
        term->src2.label != nullptr && term->src2.label->block == b &&
        term->src1.value != nullptr && term->src1.value->def != nullptr &&
        term->src1.value->def->opcode == Opcode::kStoreReleaseConditional &&
        term->src1.value->def->block == b) {
      HIRInstr* sc = term->src1.value->def;
      const auto sc_flags = static_cast<MemFlags>(sc->flags);
      const bool sc_be = HasMemFlag(sc_flags, MemFlags::kBigEndian);

      if (ValuesEquivalent(sc->src1.value, ea, stored_ctx.Span()) &&
          sc->src2.value->type == v_old->type && ll_be == sc_be &&
          !HasDisallowedSideEffectsBetween(ll, sc, /*allow_store_context=*/true) &&
          !HasDisallowedSideEffectsBetween(sc, term, /*allow_store_context=*/true)) {
        HIRValue* stored_val = sc->src2.value;
        const auto merged_flags = static_cast<std::uint16_t>(ll_flags | sc_flags);

        // Unwrap either direct RMW `Op(v_old, rhs)` or PPC64 widened 32-bit RMW
        // `Truncate(Op(ZeroExtend(v_old, i64), rhs64), i32)`.
        HIRInstr* rmw = nullptr;
        HIRValue* rmw_old_view = v_old;
        bool widened_32_rmw = false;
        if (stored_val->def != nullptr && stored_val->def->block == b) {
          const Opcode sop = stored_val->def->opcode;
          if (sop == Opcode::kAdd || sop == Opcode::kSub || sop == Opcode::kOr ||
              sop == Opcode::kAnd || sop == Opcode::kXor) {
            rmw = stored_val->def;
          } else if (v_old->type == TypeName::kInt32 && sop == Opcode::kTruncate &&
                     stored_val->def->src1.value != nullptr &&
                     stored_val->def->src1.value->type == TypeName::kInt64 &&
                     stored_val->def->src1.value->def != nullptr &&
                     stored_val->def->src1.value->def->block == b) {
            HIRInstr* wide = stored_val->def->src1.value->def;
            const Opcode wop = wide->opcode;
            if (wop == Opcode::kAdd || wop == Opcode::kSub || wop == Opcode::kOr ||
                wop == Opcode::kAnd || wop == Opcode::kXor) {
              auto is_zext_of_old = [&](const HIRValue* v) noexcept {
                return v != nullptr && v->def != nullptr && v->def->opcode == Opcode::kZeroExtend &&
                       v->def->src1.value == v_old;
              };
              if (is_zext_of_old(wide->src1.value)) {
                rmw = wide;
                rmw_old_view = wide->src1.value;
                widened_32_rmw = true;
              } else if (wop != Opcode::kSub && is_zext_of_old(wide->src2.value)) {
                rmw = wide;
                rmw_old_view = wide->src2.value;
                widened_32_rmw = true;
              }
            }
          }
        }

        // Pattern A: RMW arithmetic/bitwise loop -> kAtomicAdd / kAtomicOr / kAtomicAnd /
        // kAtomicXor (both LE and BE supported; verify no kDidCarry/kDidSaturate consumer!).
        if (rmw != nullptr && !HasFlagConsumer(stored_val) && !HasFlagConsumer(rmw->dest) &&
            !HasFlagOpBetween(ll, sc)) {
          HIRValue* rhs_operand = nullptr;
          bool negate_rhs = false;
          if (rmw->src1.value == rmw_old_view &&
              IsPureLoopInvariantExpr(rmw->src2.value, b, stored_ctx.Span())) {
            rhs_operand = rmw->src2.value;
            negate_rhs = (rmw->opcode == Opcode::kSub);
          } else if (rmw->opcode != Opcode::kSub && rmw->src2.value == rmw_old_view &&
                     IsPureLoopInvariantExpr(rmw->src1.value, b, stored_ctx.Span())) {
            rhs_operand = rmw->src1.value;
          }

          if (rhs_operand != nullptr) {
            HoistPureExprBefore(b, ll, rhs_operand);
            HIRValue* atomic_rhs = rhs_operand;
            if (widened_32_rmw && atomic_rhs->type != v_old->type) {
              if (atomic_rhs->IsConstant()) {
                atomic_rhs =
                    module.CreateConstantInteger(v_old->type, atomic_rhs->ConstantMaskedUint64());
              } else {
                HIRInstr* trunc_instr = module.AllocInstr(Opcode::kTruncate, 0U, rmw->guest_pc);
                HIRValue* trunc_val = module.AllocValue(v_old->type);
                trunc_val->def = trunc_instr;
                trunc_instr->dest = trunc_val;
                trunc_instr->SetSrc1(atomic_rhs);
                b->InsertBefore(ll, trunc_instr);
                atomic_rhs = trunc_val;
              }
            }
            if (negate_rhs) {
              HIRInstr* neg_instr = module.AllocInstr(Opcode::kNeg, 0U, rmw->guest_pc);
              HIRValue* neg_val = module.AllocValue(atomic_rhs->type);
              neg_val->def = neg_instr;
              neg_instr->dest = neg_val;
              neg_instr->SetSrc1(atomic_rhs);
              b->InsertBefore(ll, neg_instr);
              atomic_rhs = neg_val;
            }

            Opcode atomic_opcode = Opcode::kAtomicAdd;
            switch (rmw->opcode) {
              case Opcode::kAdd:
              case Opcode::kSub:
                atomic_opcode = Opcode::kAtomicAdd;
                break;
              case Opcode::kOr:
                atomic_opcode = Opcode::kAtomicOr;
                break;
              case Opcode::kAnd:
                atomic_opcode = Opcode::kAtomicAnd;
                break;
              case Opcode::kXor:
                atomic_opcode = Opcode::kAtomicXor;
                break;
              default:
                break;
            }

            HIRInstr* atomic_op = module.AllocInstr(atomic_opcode, merged_flags, ll->guest_pc);
            HIRValue* res_old = module.AllocValue(v_old->type);
            res_old->def = atomic_op;
            atomic_op->dest = res_old;
            atomic_op->SetSrc1(ea);
            atomic_op->SetSrc2(atomic_rhs);
            b->InsertBefore(ll, atomic_op);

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
        if (IsPureLoopInvariantExpr(stored_val, b, stored_ctx.Span())) {
          HoistPureExprBefore(b, ll, stored_val);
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
    if (ll == FirstRealInstr(b) && term != nullptr &&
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

          if (!b2_has_external_live_defs &&
              ValuesEquivalent(sc->src1.value, ea, stored_ctx.Span()) &&
              desired->type == v_old->type && ll_be == sc_be &&
              IsLoopInvariantForBlock(desired, b) && IsLoopInvariantForBlock(desired, b2)) {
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

// ============================================================================
// Stage 4 (CPU-OPT-7): Rosetta-1 Register-Resident Big-Endian Swap Elimination
// & Natural-Loop REV Hoisting
// ============================================================================

enum class SwapDomain : std::uint8_t {
  kNone = 0U,
  kSwap16 = 1U,
  kSwap32 = 2U,
  kSwap64 = 3U,
  kSwapVec128 = 4U,
};

[[nodiscard]] constexpr SwapDomain DomainOfType(TypeName ty) noexcept {
  switch (ty) {
    case TypeName::kInt16:
      return SwapDomain::kSwap16;
    case TypeName::kInt32:
    case TypeName::kFloat32:
      return SwapDomain::kSwap32;
    case TypeName::kInt64:
    case TypeName::kFloat64:
      return SwapDomain::kSwap64;
    case TypeName::kVec128:
      return SwapDomain::kSwapVec128;
    default:
      return SwapDomain::kNone;
  }
}

[[nodiscard]] HIRValue* ByteSwapConstant(HIRModule& module, HIRValue* c) {
  if (c == nullptr || !c->IsConstant()) {
    return nullptr;
  }
  switch (c->type) {
    case TypeName::kInt16:
      return module.CreateConstantUint16(xello::base::ByteSwap(c->ConstantUint16()));
    case TypeName::kInt32:
      return module.CreateConstantUint32(xello::base::ByteSwap(c->ConstantUint32()));
    case TypeName::kInt64:
      return module.CreateConstantUint64(xello::base::ByteSwap(c->ConstantUint64()));
    case TypeName::kFloat32:
      return module.CreateConstantFloat32(
          std::bit_cast<float>(xello::base::ByteSwap(c->ConstantUint32())));
    case TypeName::kFloat64:
      return module.CreateConstantFloat64(
          std::bit_cast<double>(xello::base::ByteSwap(c->ConstantUint64())));
    case TypeName::kVec128: {
      const auto w = c->ConstantVec128().AsU32();
      return module.CreateConstantVec128(
          Vec128::FromU32(xello::base::ByteSwap(w[0]), xello::base::ByteSwap(w[1]),
                          xello::base::ByteSwap(w[2]), xello::base::ByteSwap(w[3])));
    }
    default:
      return nullptr;
  }
}

bool EliminateRedundantBigEndianSwaps(HIRModule& module) {
  bool changed = false;

  // 1. Fold standalone constant kBigEndian stores at compile time:
  //    Store(ea, C, kBigEndian) -> Store(ea, bswap(C), flags & ~kBigEndian).
  for (HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
    for (HIRInstr* instr = b->instr_head; instr != nullptr; instr = instr->next) {
      if (instr->opcode != Opcode::kStore) {
        continue;
      }
      const auto flags = static_cast<MemFlags>(instr->flags);
      if (!HasMemFlag(flags, MemFlags::kBigEndian) || HasMemFlag(flags, MemFlags::kVolatile)) {
        continue;
      }
      HIRValue* val = instr->src2.value;
      if (val != nullptr && val->IsConstant() && TypeByteSize(val->type) > 1U) {
        if (HIRValue* swapped = ByteSwapConstant(module, val); swapped != nullptr) {
          instr->SetSrc2(swapped);
          instr->flags &=
              static_cast<std::uint16_t>(~static_cast<std::uint16_t>(MemFlags::kBigEndian));
          changed = true;
        }
      }
    }
  }

  // 2. Connected-component analysis over register-resident lane-preserving BE value graphs:
  //    - Raw copies (lwz->stw, lhz->sth, ld->std, lfs->stfs, lfd->stfd, lvx->stvx)
  //    - Equality / inequality comparisons (CompareEq / CompareNe against constants or BE peers)
  //    - Bitwise & lane-preserving DAGs (And/Or/Xor/Not, Select, VecAnd/Or/Xor/Not/AndNot/Select)
  const std::uint32_t value_bound = module.ValueCount();
  if (value_bound == 0U) {
    return changed;
  }

  detail::SmallBuffer<std::uint8_t, 512U> visited;
  visited.Resize(value_bound, 0U);

  detail::SmallBuffer<HIRValue*, 64U> comp_values;
  detail::SmallBuffer<HIRInstr*, 32U> comp_stores;
  detail::SmallBuffer<HIRInstr*, 16U> comp_cmps;

  auto push_unique_instr = [](auto& buf, HIRInstr* ins) {
    for (HIRInstr* existing : buf) {
      if (existing == ins) {
        return;
      }
    }
    buf.PushBack(ins);
  };

  for (HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
    for (HIRInstr* seed_instr = b->instr_head; seed_instr != nullptr;
         seed_instr = seed_instr->next) {
      if (seed_instr->opcode != Opcode::kLoad || seed_instr->dest == nullptr) {
        continue;
      }
      const auto seed_flags = static_cast<MemFlags>(seed_instr->flags);
      if (!HasMemFlag(seed_flags, MemFlags::kBigEndian) ||
          HasMemFlag(seed_flags, MemFlags::kVolatile)) {
        continue;
      }
      HIRValue* seed_val = seed_instr->dest;
      const SwapDomain dom = DomainOfType(seed_val->type);
      if (dom == SwapDomain::kNone || seed_val->ordinal >= value_bound ||
          visited[seed_val->ordinal] != 0U) {
        continue;
      }

      comp_values.Clear();
      comp_stores.Clear();
      comp_cmps.Clear();

      auto enqueue = [&](HIRValue* v) {
        if (v != nullptr && !v->IsConstant() && v->ordinal < value_bound &&
            visited[v->ordinal] == 0U) {
          visited[v->ordinal] = 1U;
          comp_values.PushBack(v);
        }
      };

      enqueue(seed_val);
      bool valid = true;
      bool has_load = false;

      for (std::size_t q_idx = 0U; q_idx < comp_values.Size(); ++q_idx) {
        HIRValue* v = comp_values[q_idx];
        if (v->def == nullptr || DomainOfType(v->type) != dom || HasFlagConsumer(v) ||
            !v->HasUses()) {
          valid = false;
          continue;
        }

        HIRInstr* def = v->def;
        switch (def->opcode) {
          case Opcode::kLoad: {
            const auto lf = static_cast<MemFlags>(def->flags);
            if (!HasMemFlag(lf, MemFlags::kBigEndian) || HasMemFlag(lf, MemFlags::kVolatile)) {
              valid = false;
            } else {
              has_load = true;
            }
            break;
          }
          case Opcode::kAssign:
          case Opcode::kCast: {
            HIRValue* s1 = def->src1.value;
            if (s1 == nullptr || DomainOfType(s1->type) != dom) {
              valid = false;
            } else if (!s1->IsConstant()) {
              enqueue(s1);
            }
            break;
          }
          case Opcode::kNot: {
            HIRValue* s1 = def->src1.value;
            if (!IsIntegerType(v->type) || s1 == nullptr || DomainOfType(s1->type) != dom) {
              valid = false;
            } else if (!s1->IsConstant()) {
              enqueue(s1);
            }
            break;
          }
          case Opcode::kAnd:
          case Opcode::kOr:
          case Opcode::kXor: {
            HIRValue* s1 = def->src1.value;
            HIRValue* s2 = def->src2.value;
            if (!IsIntegerType(v->type) || s1 == nullptr || s2 == nullptr ||
                DomainOfType(s1->type) != dom || DomainOfType(s2->type) != dom) {
              valid = false;
            } else {
              if (!s1->IsConstant()) {
                enqueue(s1);
              }
              if (!s2->IsConstant()) {
                enqueue(s2);
              }
            }
            break;
          }
          case Opcode::kSelect: {
            HIRValue* s2 = def->src2.value;
            HIRValue* s3 = def->src3.value;
            if (s2 == nullptr || s3 == nullptr || DomainOfType(s2->type) != dom ||
                DomainOfType(s3->type) != dom) {
              valid = false;
            } else {
              if (!s2->IsConstant()) {
                enqueue(s2);
              }
              if (!s3->IsConstant()) {
                enqueue(s3);
              }
            }
            break;
          }
          case Opcode::kVecNot: {
            HIRValue* s1 = def->src1.value;
            if (dom != SwapDomain::kSwapVec128 || s1 == nullptr || DomainOfType(s1->type) != dom) {
              valid = false;
            } else if (!s1->IsConstant()) {
              enqueue(s1);
            }
            break;
          }
          case Opcode::kVecAnd:
          case Opcode::kVecAndNot:
          case Opcode::kVecOr:
          case Opcode::kVecXor: {
            HIRValue* s1 = def->src1.value;
            HIRValue* s2 = def->src2.value;
            if (dom != SwapDomain::kSwapVec128 || s1 == nullptr || s2 == nullptr ||
                DomainOfType(s1->type) != dom || DomainOfType(s2->type) != dom) {
              valid = false;
            } else {
              if (!s1->IsConstant()) {
                enqueue(s1);
              }
              if (!s2->IsConstant()) {
                enqueue(s2);
              }
            }
            break;
          }
          case Opcode::kVecSelect: {
            HIRValue* s1 = def->src1.value;
            HIRValue* s2 = def->src2.value;
            HIRValue* s3 = def->src3.value;
            if (dom != SwapDomain::kSwapVec128 || s1 == nullptr || s2 == nullptr || s3 == nullptr ||
                DomainOfType(s1->type) != dom || DomainOfType(s2->type) != dom ||
                DomainOfType(s3->type) != dom) {
              valid = false;
            } else {
              if (!s1->IsConstant()) {
                enqueue(s1);
              }
              if (!s2->IsConstant()) {
                enqueue(s2);
              }
              if (!s3->IsConstant()) {
                enqueue(s3);
              }
            }
            break;
          }
          default:
            valid = false;
            break;
        }

        // Inspect all uses of `v`.
        for (const Use* u = v->use_head; u != nullptr; u = u->next) {
          HIRInstr* user = u->instr;
          if (user == nullptr) {
            valid = false;
            continue;
          }
          switch (user->opcode) {
            case Opcode::kStore: {
              const auto sf = static_cast<MemFlags>(user->flags);
              if (u->operand_index != 2U || !HasMemFlag(sf, MemFlags::kBigEndian) ||
                  HasMemFlag(sf, MemFlags::kVolatile)) {
                valid = false;
              } else {
                push_unique_instr(comp_stores, user);
              }
              break;
            }
            case Opcode::kCompareEq:
            case Opcode::kCompareNe: {
              if (!IsIntegerType(v->type) || (u->operand_index != 1U && u->operand_index != 2U) ||
                  HasFlagConsumer(user->dest)) {
                valid = false;
                break;
              }
              HIRValue* peer = (u->operand_index == 1U) ? user->src2.value : user->src1.value;
              if (peer == nullptr || DomainOfType(peer->type) != dom) {
                valid = false;
                break;
              }
              if (!peer->IsConstant()) {
                enqueue(peer);
              }
              push_unique_instr(comp_cmps, user);
              break;
            }
            case Opcode::kAssign:
            case Opcode::kCast:
              if (u->operand_index == 1U && user->dest != nullptr &&
                  DomainOfType(user->dest->type) == dom) {
                enqueue(user->dest);
              } else {
                valid = false;
              }
              break;
            case Opcode::kNot:
              if (u->operand_index == 1U && user->dest != nullptr &&
                  IsIntegerType(user->dest->type) && DomainOfType(user->dest->type) == dom) {
                enqueue(user->dest);
              } else {
                valid = false;
              }
              break;
            case Opcode::kAnd:
            case Opcode::kOr:
            case Opcode::kXor:
              if ((u->operand_index == 1U || u->operand_index == 2U) && user->dest != nullptr &&
                  IsIntegerType(user->dest->type) && DomainOfType(user->dest->type) == dom) {
                enqueue(user->dest);
              } else {
                valid = false;
              }
              break;
            case Opcode::kSelect:
              if ((u->operand_index == 2U || u->operand_index == 3U) && user->dest != nullptr &&
                  DomainOfType(user->dest->type) == dom) {
                enqueue(user->dest);
              } else {
                valid = false;
              }
              break;
            case Opcode::kVecNot:
              if (u->operand_index == 1U && dom == SwapDomain::kSwapVec128 &&
                  user->dest != nullptr) {
                enqueue(user->dest);
              } else {
                valid = false;
              }
              break;
            case Opcode::kVecAnd:
            case Opcode::kVecAndNot:
            case Opcode::kVecOr:
            case Opcode::kVecXor:
              if ((u->operand_index == 1U || u->operand_index == 2U) &&
                  dom == SwapDomain::kSwapVec128 && user->dest != nullptr) {
                enqueue(user->dest);
              } else {
                valid = false;
              }
              break;
            case Opcode::kVecSelect:
              if (u->operand_index >= 1U && u->operand_index <= 3U &&
                  dom == SwapDomain::kSwapVec128 && user->dest != nullptr) {
                enqueue(user->dest);
              } else {
                valid = false;
              }
              break;
            default:
              valid = false;
              break;
          }
        }
      }

      if (!valid || !has_load) {
        continue;
      }

      // Valid lane-preserving BE component! Clear kBigEndian on boundary loads/stores and
      // byte-swap all participating constants at compile time.
      constexpr auto k_clear_be =
          static_cast<std::uint16_t>(~static_cast<std::uint16_t>(MemFlags::kBigEndian));

      auto swap_src_if_const = [&](HIRInstr* ins, std::uint8_t op_idx) {
        HIRValue* cur = ins->GetSrcValue(op_idx);
        if (cur != nullptr && cur->IsConstant()) {
          if (HIRValue* swapped = ByteSwapConstant(module, cur); swapped != nullptr) {
            ins->SetSrcValue(op_idx, swapped);
          }
        }
      };

      for (HIRValue* v : comp_values) {
        HIRInstr* def = v->def;
        switch (def->opcode) {
          case Opcode::kLoad:
            def->flags &= k_clear_be;
            break;
          case Opcode::kAssign:
          case Opcode::kCast:
          case Opcode::kNot:
          case Opcode::kVecNot:
            swap_src_if_const(def, 1U);
            break;
          case Opcode::kAnd:
          case Opcode::kOr:
          case Opcode::kXor:
          case Opcode::kVecAnd:
          case Opcode::kVecAndNot:
          case Opcode::kVecOr:
          case Opcode::kVecXor:
            swap_src_if_const(def, 1U);
            swap_src_if_const(def, 2U);
            break;
          case Opcode::kSelect:
            swap_src_if_const(def, 2U);
            swap_src_if_const(def, 3U);
            break;
          case Opcode::kVecSelect:
            swap_src_if_const(def, 1U);
            swap_src_if_const(def, 2U);
            swap_src_if_const(def, 3U);
            break;
          default:
            break;
        }
      }

      for (HIRInstr* st : comp_stores) {
        st->flags &= k_clear_be;
      }
      for (HIRInstr* cmp : comp_cmps) {
        swap_src_if_const(cmp, 1U);
        swap_src_if_const(cmp, 2U);
      }

      changed = true;
    }
  }

  return changed;
}

[[nodiscard]] HIRInstr* FirstBranchOrTerminator(HIRBlock* block) noexcept {
  for (HIRInstr* i = block->instr_head; i != nullptr; i = i->next) {
    const auto& info = i->Info();
    const bool no_ret_call =
        info.IsCall() && HasCallFlag(static_cast<CallFlags>(i->flags), CallFlags::kNoReturn);
    if (info.IsBranch() || info.IsTerminator() || no_ret_call) {
      return i;
    }
  }
  return nullptr;
}

struct HoistedSwapEntry {
  HIRValue* orig = nullptr;
  HIRValue* swapped = nullptr;
};

bool HoistLoopInvariantBigEndianSwaps(HIRModule& module) {
  if (!module.IsCfgValid() || module.BlockCount() < 2U) {
    return false;
  }

  // Find maximum block ordinal + 1 for flat O(1) bitsets.
  std::uint32_t max_ord = 0U;
  for (const HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
    max_ord = std::max(max_ord, b->ordinal + 1U);
  }

  detail::SmallBuffer<HIRBlock*, 32U> headers;
  detail::SmallBuffer<std::uint8_t, 128U> seen_header;
  seen_header.Resize(max_ord, 0U);

  for (HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
    if (!b->reachable) {
      continue;
    }
    for (const HIREdge* e = b->outgoing_edge_head; e != nullptr; e = e->src_next) {
      HIRBlock* dst = e->dst;
      if (dst != nullptr && dst->reachable && dst->Dominates(b) &&
          seen_header[dst->ordinal] == 0U) {
        seen_header[dst->ordinal] = 1U;
        headers.PushBack(dst);
      }
    }
  }

  if (headers.Empty()) {
    return false;
  }

  // Process innermost loops first (descending RPO index) so hoisted swaps bubble all the way out
  // of nested loops into the outermost preheader.
  std::ranges::sort(
      headers, [](const HIRBlock* a, const HIRBlock* b) { return a->rpo_index > b->rpo_index; });

  bool changed = false;
  detail::SmallBuffer<std::uint8_t, 128U> in_loop;
  detail::SmallBuffer<HIRBlock*, 64U> loop_blocks;
  detail::SmallBuffer<HoistedSwapEntry, 16U> hoisted_store_swaps;

  for (HIRBlock* header : headers) {
    in_loop.Clear();
    in_loop.Resize(max_ord, 0U);
    loop_blocks.Clear();

    in_loop[header->ordinal] = 1U;
    loop_blocks.PushBack(header);

    // Reverse-DFS from backedge latches to collect all blocks in the natural loop.
    for (const HIREdge* e = header->incoming_edge_head; e != nullptr; e = e->dst_next) {
      HIRBlock* latch = e->src;
      if (latch != nullptr && latch->reachable && header->Dominates(latch) &&
          in_loop[latch->ordinal] == 0U) {
        in_loop[latch->ordinal] = 1U;
        loop_blocks.PushBack(latch);
      }
    }

    bool reducible = true;
    for (std::size_t q_idx = 1U; q_idx < loop_blocks.Size(); ++q_idx) {
      HIRBlock* cur = loop_blocks[q_idx];
      if (!header->Dominates(cur)) {
        reducible = false;
        break;
      }
      for (const HIREdge* e = cur->incoming_edge_head; e != nullptr; e = e->dst_next) {
        HIRBlock* pred = e->src;
        if (pred != nullptr && pred->reachable && in_loop[pred->ordinal] == 0U) {
          in_loop[pred->ordinal] = 1U;
          loop_blocks.PushBack(pred);
        }
      }
    }
    if (!reducible) {
      continue;
    }

    // Require a unique reachable outside predecessor `preheader` dominating `header`.
    HIRBlock* preheader = nullptr;
    std::uint32_t outside_preds = 0U;
    for (const HIREdge* e = header->incoming_edge_head; e != nullptr; e = e->dst_next) {
      HIRBlock* pred = e->src;
      if (pred == nullptr || !pred->reachable || in_loop[pred->ordinal] != 0U) {
        continue;
      }
      if (preheader != pred) {
        preheader = pred;
        ++outside_preds;
      }
    }
    if (outside_preds != 1U || preheader == nullptr || !preheader->Dominates(header)) {
      continue;
    }

    // Order loop_blocks in forward RPO so chained invariant Cast -> ByteSwap pairs hoist together.
    std::ranges::sort(loop_blocks, [](const HIRBlock* a, const HIRBlock* b) {
      return a->rpo_index < b->rpo_index;
    });

    auto is_invariant = [&](const HIRValue* val) noexcept -> bool {
      if (val == nullptr) {
        return false;
      }
      if (val->IsConstant()) {
        return true;
      }
      if (val->def == nullptr || val->def->block == nullptr) {
        return false;
      }
      HIRBlock* def_blk = val->def->block;
      return def_blk->ordinal < max_ord && in_loop[def_blk->ordinal] == 0U &&
             def_blk->Dominates(preheader);
    };

    HIRInstr* insert_pt = FirstBranchOrTerminator(preheader);

    // 1. Hoist explicit loop-invariant kCast / kByteSwap instructions into `preheader`.
    for (HIRBlock* blk : loop_blocks) {
      for (HIRInstr* instr = blk->instr_head; instr != nullptr;) {
        HIRInstr* next = instr->next;
        if ((instr->opcode == Opcode::kByteSwap || instr->opcode == Opcode::kCast) &&
            instr->dest != nullptr && !HasFlagConsumer(instr->dest) &&
            is_invariant(instr->src1.value)) {
          // Only hoist kCast when it feeds a kByteSwap or is already loop-invariant pure bitcast.
          bool should_hoist = (instr->opcode == Opcode::kByteSwap);
          if (!should_hoist) {
            for (const Use* u = instr->dest->use_head; u != nullptr; u = u->next) {
              if (u->instr != nullptr && u->instr->opcode == Opcode::kByteSwap) {
                should_hoist = true;
                break;
              }
            }
          }
          if (should_hoist) {
            blk->RemoveInstr(instr);
            preheader->InsertBefore(insert_pt, instr);
            changed = true;
          }
        }
        instr = next;
      }
    }

    // 2. Hoist loop-invariant kBigEndian store value byte-swaps into `preheader` and clear
    //    kBigEndian on the in-loop kStore!
    hoisted_store_swaps.Clear();
    for (HIRBlock* blk : loop_blocks) {
      for (HIRInstr* instr = blk->instr_head; instr != nullptr; instr = instr->next) {
        if (instr->opcode != Opcode::kStore) {
          continue;
        }
        const auto flags = static_cast<MemFlags>(instr->flags);
        if (!HasMemFlag(flags, MemFlags::kBigEndian) || HasMemFlag(flags, MemFlags::kVolatile)) {
          continue;
        }
        HIRValue* val = instr->src2.value;
        if (val == nullptr || val->IsConstant() || TypeByteSize(val->type) <= 1U ||
            !is_invariant(val)) {
          continue;
        }

        HIRValue* swapped_val = nullptr;
        for (const auto& entry : hoisted_store_swaps) {
          if (entry.orig == val) {
            swapped_val = entry.swapped;
            break;
          }
        }

        if (swapped_val == nullptr) {
          HIRValue* swap_src = val;
          TypeName swap_ty = val->type;
          if (IsFloatType(val->type)) {
            swap_ty = (val->type == TypeName::kFloat32) ? TypeName::kInt32 : TypeName::kInt64;
            HIRInstr* cast_ins = module.AllocInstr(Opcode::kCast, 0U, instr->guest_pc);
            HIRValue* cast_val = module.AllocValue(swap_ty);
            cast_val->def = cast_ins;
            cast_ins->dest = cast_val;
            cast_ins->SetSrc1(val);
            preheader->InsertBefore(insert_pt, cast_ins);
            swap_src = cast_val;
          }
          HIRInstr* swap_ins = module.AllocInstr(Opcode::kByteSwap, 0U, instr->guest_pc);
          swapped_val = module.AllocValue(swap_ty);
          swapped_val->def = swap_ins;
          swap_ins->dest = swapped_val;
          swap_ins->SetSrc1(swap_src);
          preheader->InsertBefore(insert_pt, swap_ins);
          hoisted_store_swaps.PushBack(HoistedSwapEntry{.orig = val, .swapped = swapped_val});
        }

        instr->SetSrc2(swapped_val);
        instr->flags &=
            static_cast<std::uint16_t>(~static_cast<std::uint16_t>(MemFlags::kBigEndian));
        changed = true;
      }
    }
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
  if (EliminateRedundantBigEndianSwaps(module)) {
    changed = true;
  }
  if (HoistLoopInvariantBigEndianSwaps(module)) {
    changed = true;
  }
  if (!module.IsCfgValid()) {
    cfa.Run(module, options);
  }
  return changed;
}

}  // namespace xello::cpu::hir
