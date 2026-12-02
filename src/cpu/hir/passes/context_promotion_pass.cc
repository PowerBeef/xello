// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/hir/hir_pass.h"

#include "passes/hir_scratch.h"

#include <cstdint>

namespace xello::cpu::hir {

namespace {

struct ContextSlot {
  std::uint32_t offset = 0U;
  std::uint32_t size = 0U;
  HIRValue* value = nullptr;
  HIRInstr* last_store = nullptr;
};

[[nodiscard]] constexpr bool RangesOverlap(std::uint32_t off1, std::uint32_t sz1,
                                           std::uint32_t off2, std::uint32_t sz2) noexcept {
  return off1 < (off2 + sz2) && off2 < (off1 + sz1);
}

[[nodiscard]] constexpr bool RangeCovers(std::uint32_t outer_off, std::uint32_t outer_sz,
                                         std::uint32_t inner_off, std::uint32_t inner_sz) noexcept {
  return outer_off <= inner_off && (inner_off + inner_sz) <= (outer_off + outer_sz);
}

[[nodiscard]] bool ClobbersContext(Opcode op) noexcept {
  switch (op) {
    case Opcode::kCall:
    case Opcode::kCallIndirect:
    case Opcode::kCallExtern:
    case Opcode::kLocalUnwindTarget:
    case Opcode::kLocalUnwindDispatch:
    case Opcode::kTrap:
    case Opcode::kDebugBreak:
    case Opcode::kFence:
      return true;
    default:
      return false;
  }
}

}  // namespace

bool ContextPromotionPass::Run(HIRModule& module, const CompilerOptions& options) {
  if (options.store_all_context_values) {
    return false;
  }

  bool changed = false;
  detail::SmallBuffer<ContextSlot, 32U> slots;

  for (HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
    slots.Clear();

    for (HIRInstr* instr = b->instr_head; instr != nullptr;) {
      HIRInstr* next = instr->next;

      if (ClobbersContext(instr->opcode)) {
        slots.Clear();
        instr = next;
        continue;
      }

      if (instr->opcode == Opcode::kLoadContext) {
        const auto off = static_cast<std::uint32_t>(instr->src1.offset);
        const std::uint32_t sz = TypeByteSize(instr->dest->type);
        bool promoted = false;
        bool has_overlap = false;

        for (const auto& slot : slots) {
          if (slot.offset == off && slot.size == sz) {
            if (slot.value->type == instr->dest->type) {
              HIRInstr::ReplaceAllUsesWith(instr->dest, slot.value);
              instr->Remove();
              changed = true;
              promoted = true;
            } else {
              instr->ReplaceOpcode(Opcode::kCast);
              instr->SetSrc1(slot.value);
              changed = true;
              promoted = true;
            }
            break;
          }
          if (RangesOverlap(off, sz, slot.offset, slot.size)) {
            has_overlap = true;
          }
        }

        if (!promoted && !has_overlap) {
          slots.PushBack(
              ContextSlot{.offset = off, .size = sz, .value = instr->dest, .last_store = nullptr});
        }
      } else if (instr->opcode == Opcode::kStoreContext) {
        const auto off = static_cast<std::uint32_t>(instr->src1.offset);
        HIRValue* val = instr->src2.value;
        const std::uint32_t sz = TypeByteSize(val->type);

        for (std::size_t i = 0U; i < slots.Size();) {
          if (RangesOverlap(off, sz, slots[i].offset, slots[i].size)) {
            if (slots[i].last_store != nullptr &&
                RangeCovers(off, sz, slots[i].offset, slots[i].size)) {
              slots[i].last_store->Remove();
              changed = true;
            }
            slots[i] = slots.Back();
            slots.PopBack();
          } else {
            ++i;
          }
        }

        slots.PushBack(ContextSlot{.offset = off, .size = sz, .value = val, .last_store = instr});
      }

      instr = next;
    }
  }

  return changed;
}

}  // namespace xello::cpu::hir
