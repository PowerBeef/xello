// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/cpu/hir/hir_pass.h"

#include "passes/hir_scratch.h"

#include <cstdint>

namespace xmetal::cpu::hir {

namespace {

struct DfsFrame {
  HIRBlock* block = nullptr;
  HIREdge* next_edge = nullptr;
};

bool IsNoReturnCall(const HIRInstr* instr) noexcept {
  return instr != nullptr && instr->Info().IsCall() &&
         HasCallFlag(static_cast<CallFlags>(instr->flags), CallFlags::kNoReturn);
}

}  // namespace

bool ControlFlowAnalysisPass::Run(HIRModule& module, const CompilerOptions& /*options*/) {
  module.RenumberBlocks();
  module.ClearAllEdges();

  const std::uint32_t n = module.BlockCount();
  auto& rpo_blocks = module.MutableRpoBlocks();
  rpo_blocks.clear();
  if (n == 0U) {
    module.MarkCfgValid();
    return false;
  }

  detail::SmallBuffer<HIRBlock*, 64U> blocks;
  blocks.Reserve(n);
  for (HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
    b->reachable = false;
    b->rpo_index = n;
    b->idom = nullptr;
    b->is_loop_header = false;
    blocks.PushBack(b);
  }

  // 1. Build explicit CFG outgoing/incoming edges.
  for (HIRBlock* b : blocks) {
    const HIRInstr* term = b->instr_tail;
    if (term != nullptr && term->opcode == Opcode::kBranch) {
      if (term->src1.label != nullptr && term->src1.label->block != nullptr) {
        (void)module.AddEdge(b, term->src1.label->block, EdgeFlags::kUnconditional);
      }
    } else if (term != nullptr &&
               (term->opcode == Opcode::kBranchTrue || term->opcode == Opcode::kBranchFalse)) {
      if (b->next != nullptr) {
        const EdgeFlags fallthrough_flag =
            term->opcode == Opcode::kBranchTrue
                ? (EdgeFlags::kConditionalFalse | EdgeFlags::kFallthrough)
                : (EdgeFlags::kConditionalTrue | EdgeFlags::kFallthrough);
        (void)module.AddEdge(b, b->next, fallthrough_flag);
      }
      if (term->src2.label != nullptr && term->src2.label->block != nullptr) {
        const EdgeFlags taken_flag = term->opcode == Opcode::kBranchTrue
                                         ? EdgeFlags::kConditionalTrue
                                         : EdgeFlags::kConditionalFalse;
        (void)module.AddEdge(b, term->src2.label->block, taken_flag);
      }
    } else if (term != nullptr && (term->opcode == Opcode::kReturn ||
                                   term->opcode == Opcode::kTrap || IsNoReturnCall(term))) {
      // Exit block — no outgoing edges.
    } else if (b->next != nullptr) {
      (void)module.AddEdge(b, b->next, EdgeFlags::kFallthrough);
    }
  }

  // 2. Iterative DFS from entry block to compute reachability and post-order.
  detail::SmallBuffer<std::uint32_t, 64U> postorder;
  postorder.Reserve(n);
  {
    detail::SmallBuffer<DfsFrame, 64U> stack;
    stack.Reserve(n);
    HIRBlock* entry = blocks[0U];
    entry->reachable = true;
    stack.PushBack(DfsFrame{.block = entry, .next_edge = entry->outgoing_edge_head});

    while (!stack.Empty()) {
      auto& frame = stack.Back();
      if (frame.next_edge != nullptr) {
        HIRBlock* dst = frame.next_edge->dst;
        frame.next_edge = frame.next_edge->src_next;
        if (dst != nullptr && !dst->reachable) {
          dst->reachable = true;
          stack.PushBack(DfsFrame{.block = dst, .next_edge = dst->outgoing_edge_head});
        }
      } else {
        postorder.PushBack(frame.block->ordinal);
        stack.PopBack();
      }
    }
  }

  // 3. Assign reverse post-order indices and publish cached RPO block order on module.
  const auto reachable_count = static_cast<std::uint32_t>(postorder.Size());
  detail::SmallBuffer<std::uint32_t, 64U> rpo;
  rpo.Resize(reachable_count);
  rpo_blocks.reserve(n);
  for (std::uint32_t i = 0U; i < reachable_count; ++i) {
    const std::uint32_t blk_ord = postorder[reachable_count - 1U - i];
    rpo[i] = blk_ord;
    blocks[blk_ord]->rpo_index = i;
    rpo_blocks.push_back(blocks[blk_ord]);
  }
  for (HIRBlock* b : blocks) {
    if (!b->reachable) {
      rpo_blocks.push_back(b);
    }
  }

  // 4. Compute immediate dominators (Cooper-Harvey-Kennedy iterative algorithm).
  constexpr std::uint32_t k_unassigned = 0xFFFFFFFFU;
  detail::SmallBuffer<std::uint32_t, 64U> idom;
  idom.Resize(n, k_unassigned);
  idom[0U] = 0U;

  auto intersect = [&](std::uint32_t b1, std::uint32_t b2) {
    while (b1 != b2) {
      while (blocks[b1]->rpo_index > blocks[b2]->rpo_index) {
        b1 = idom[b1];
      }
      while (blocks[b2]->rpo_index > blocks[b1]->rpo_index) {
        b2 = idom[b2];
      }
    }
    return b1;
  };

  bool changed = true;
  while (changed) {
    changed = false;
    for (std::uint32_t i = 1U; i < reachable_count; ++i) {
      const std::uint32_t b_ord = rpo[i];
      std::uint32_t new_idom = k_unassigned;
      for (const HIREdge* e = blocks[b_ord]->incoming_edge_head; e != nullptr; e = e->dst_next) {
        const std::uint32_t p_ord = e->src->ordinal;
        if (idom[p_ord] != k_unassigned) {
          new_idom = new_idom == k_unassigned ? p_ord : intersect(p_ord, new_idom);
        }
      }
      if (new_idom != k_unassigned && idom[b_ord] != new_idom) {
        idom[b_ord] = new_idom;
        changed = true;
      }
    }
  }

  for (std::uint32_t i = 0U; i < reachable_count; ++i) {
    const std::uint32_t b_ord = rpo[i];
    if (idom[b_ord] != k_unassigned) {
      blocks[b_ord]->idom = blocks[idom[b_ord]];
    }
  }

  // 5. Mark loop back-edges and loop headers.
  for (std::uint32_t i = 0U; i < reachable_count; ++i) {
    HIRBlock* src = blocks[rpo[i]];
    for (HIREdge* e = src->outgoing_edge_head; e != nullptr; e = e->src_next) {
      if (e->dst != nullptr && e->dst->reachable && e->dst->Dominates(src)) {
        e->flags |= static_cast<std::uint8_t>(EdgeFlags::kBackEdge);
        e->dst->is_loop_header = true;
      }
    }
  }

  module.MarkCfgValid();
  return false;
}

}  // namespace xmetal::cpu::hir
