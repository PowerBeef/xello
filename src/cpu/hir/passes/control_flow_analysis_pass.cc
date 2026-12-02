// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/hir/hir_pass.h"

#include "passes/hir_scratch.h"

#include <cstdint>

namespace xello::cpu::hir {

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
    b->dom_tin = 0U;
    b->dom_tout = 0U;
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
    } else if (term != nullptr &&
               (term->opcode == Opcode::kReturn || term->opcode == Opcode::kLocalUnwindDispatch ||
                term->opcode == Opcode::kTrap || IsNoReturnCall(term))) {
      // Exit block — no outgoing edges.
    } else if (b->next != nullptr) {
      (void)module.AddEdge(b, b->next, EdgeFlags::kFallthrough);
    }
  }

  // 2. Iterative DFS from entry block to compute reachability and post-order.
  detail::SmallBuffer<std::uint32_t, 64U> postorder;
  postorder.Reserve(n);
  detail::SmallBuffer<std::uint8_t, 64U> is_unwind_root;
  is_unwind_root.Resize(n, 0U);
  {
    detail::SmallBuffer<DfsFrame, 64U> stack;
    stack.Reserve(n);
    auto dfs_from = [&](HIRBlock* root) {
      root->reachable = true;
      stack.PushBack(DfsFrame{.block = root, .next_edge = root->outgoing_edge_head});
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
    };

    HIRBlock* entry = blocks[0U];
    dfs_from(entry);

    // [S7-CPU-01 / S7-CPU-04]: If any reachable block executes kLocalUnwindDispatch, keep every
    // out-of-line kLocalUnwindTarget block (e.g., .pdata SEH catch handlers) reachable so
    // ControlFlowSimplificationPass never prunes them and dominator/liveness stay valid!
    bool has_reachable_unwind_dispatch = false;
    for (HIRBlock* b : blocks) {
      if (!b->reachable) {
        continue;
      }
      for (const HIRInstr* instr = b->instr_head; instr != nullptr; instr = instr->next) {
        if (instr->opcode == Opcode::kLocalUnwindDispatch) {
          has_reachable_unwind_dispatch = true;
          break;
        }
      }
      if (has_reachable_unwind_dispatch) {
        break;
      }
    }

    if (has_reachable_unwind_dispatch && !postorder.Empty() && postorder.Back() == 0U) {
      // Keep entry (0) last in postorder so rpo[0] == 0 unconditionally.
      postorder.PopBack();
      for (HIRBlock* b : blocks) {
        if (b->reachable) {
          continue;
        }
        bool has_target = false;
        for (const HIRInstr* instr = b->instr_head; instr != nullptr; instr = instr->next) {
          if (instr->opcode == Opcode::kLocalUnwindTarget) {
            has_target = true;
            break;
          }
        }
        if (has_target) {
          is_unwind_root[b->ordinal] = 1U;
          dfs_from(b);
        }
      }
      postorder.PushBack(0U);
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
  for (std::uint32_t i = 1U; i < reachable_count; ++i) {
    const std::uint32_t b_ord = rpo[i];
    if (is_unwind_root[b_ord] != 0U) {
      idom[b_ord] = 0U;
    }
  }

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
      std::uint32_t new_idom = (is_unwind_root[b_ord] != 0U) ? 0U : k_unassigned;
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

  // 4b. Compute O(1) dominator-tree Euler-tour timestamps [dom_tin, dom_tout] via iterative DFS
  //     (eliminates O(B^2) idom-chain walks on deep linear CFGs like Halo 4's static constructors).
  if (reachable_count > 0U) {
    constexpr std::uint32_t k_no_child = 0xFFFFFFFFU;
    detail::SmallBuffer<std::uint32_t, 64U> first_child;
    detail::SmallBuffer<std::uint32_t, 64U> next_sibling;
    first_child.Resize(n, k_no_child);
    next_sibling.Resize(n, k_no_child);

    for (std::uint32_t i = 1U; i < reachable_count; ++i) {
      const std::uint32_t b_ord = rpo[i];
      const std::uint32_t parent = idom[b_ord];
      if (parent != k_unassigned && parent != b_ord) {
        next_sibling[b_ord] = first_child[parent];
        first_child[parent] = b_ord;
      }
    }

    struct DomDfsFrame {
      std::uint32_t node = 0U;
      std::uint32_t next_child = k_no_child;
    };
    detail::SmallBuffer<DomDfsFrame, 64U> dom_stack;
    dom_stack.Reserve(reachable_count);
    std::uint32_t timer = 0U;
    blocks[0U]->dom_tin = ++timer;
    dom_stack.PushBack(DomDfsFrame{.node = 0U, .next_child = first_child[0U]});
    while (!dom_stack.Empty()) {
      auto& frame = dom_stack.Back();
      if (frame.next_child != k_no_child) {
        const std::uint32_t child = frame.next_child;
        frame.next_child = next_sibling[child];
        blocks[child]->dom_tin = ++timer;
        dom_stack.PushBack(DomDfsFrame{.node = child, .next_child = first_child[child]});
      } else {
        blocks[frame.node]->dom_tout = timer;
        dom_stack.PopBack();
      }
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

}  // namespace xello::cpu::hir
