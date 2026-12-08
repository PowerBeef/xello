// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_emitter.h"

#include "xello/base/bit_ops.h"
#include "xello/base/clock.h"
#include "xello/base/logging.h"
#include "xello/cpu/a64/a64_exception_handler.h"
#include "xello/cpu/ppc/ppc_fpscr.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstring>
#include <exception>
#include <limits>
#include <utility>

namespace xello::cpu::a64 {

namespace {

using namespace Xbyak_aarch64;

// Custom xbyak_aarch64 allocator disabling mprotect on our plain-RAM scratch buffer.
// W^X protection and sys_icache_invalidate are managed exclusively by A64CodeCache::CommitCode.
struct NoProtectAllocator final : public Allocator {
  [[nodiscard]] bool useProtect() const override { return false; }
};

[[nodiscard]] NoProtectAllocator& GetNoProtectAllocator() noexcept {
  static NoProtectAllocator allocator;
  return allocator;
}

consteval bool ValidateTier1DispatchTable() noexcept {
  const auto& table = A64HirInstructionLowerer<Tier1RelocPolicy>::k_dispatch_table;
  for (const auto& entry : table) {
    if (entry.emit_fn == nullptr) {
      return false;
    }
  }
  return true;
}

static_assert(ValidateTier1DispatchTable(),
              "Every hir::Opcode must have a deterministic constinit A64Lowerer handler");

[[nodiscard]] constexpr std::uint32_t EncodeLogicalImmWord(std::uint32_t sf, std::uint32_t opc,
                                                           std::uint32_t rd_idx,
                                                           std::uint32_t rn_idx,
                                                           std::uint32_t n_immr_imms) noexcept {
  return (sf << 31U) | (opc << 29U) | (0x24U << 23U) | (n_immr_imms << 10U) |
         ((rn_idx & 0x1FU) << 5U) | (rd_idx & 0x1FU);
}

[[nodiscard]] std::uint32_t CountBits(std::uint32_t mask) noexcept {
  return static_cast<std::uint32_t>(std::popcount(mask));
}

[[nodiscard]] bool SameIntHirValue(const hir::HIRValue* a, const hir::HIRValue* b) noexcept {
  if (a == b) {
    return a != nullptr;
  }
  if (a == nullptr || b == nullptr) {
    return false;
  }
  return a->IsConstant() && b->IsConstant() && a->type == b->type && hir::IsIntegerType(a->type) &&
         a->ConstantMaskedUint64() == b->ConstantMaskedUint64();
}

[[nodiscard]] bool IsKnownPowerOfTwoAligned(const hir::HIRValue* val, std::uint32_t align_bytes,
                                            std::uint32_t depth = 0U) noexcept {
  if (val == nullptr || depth > 6U) {
    return false;
  }
  const std::uint64_t align_mask = static_cast<std::uint64_t>(align_bytes) - 1ULL;
  if (val->IsConstant()) {
    return hir::IsIntegerType(val->type) && (val->ConstantMaskedUint64() & align_mask) == 0ULL;
  }
  const hir::HIRInstr* def = val->def;
  if (def == nullptr) {
    return false;
  }
  switch (def->opcode) {
    case hir::Opcode::kAssign:
    case hir::Opcode::kZeroExtend:
    case hir::Opcode::kSignExtend:
    case hir::Opcode::kTruncate:
    case hir::Opcode::kCast: {
      const hir::HIRValue* src = def->src1.value;
      if (src == nullptr || !hir::IsIntegerType(src->type) || !hir::IsIntegerType(val->type)) {
        return false;
      }
      const auto min_bits = static_cast<std::uint32_t>(std::countr_zero(align_bytes));
      if (hir::TypeBitSize(val->type) < min_bits || hir::TypeBitSize(src->type) < min_bits) {
        return false;
      }
      return IsKnownPowerOfTwoAligned(src, align_bytes, depth + 1U);
    }
    case hir::Opcode::kAnd: {
      const hir::HIRValue* s1 = def->src1.value;
      const hir::HIRValue* s2 = def->src2.value;
      if (s1 != nullptr && s1->IsConstant() && (s1->ConstantMaskedUint64() & align_mask) == 0ULL) {
        return true;
      }
      if (s2 != nullptr && s2->IsConstant() && (s2->ConstantMaskedUint64() & align_mask) == 0ULL) {
        return true;
      }
      return IsKnownPowerOfTwoAligned(s1, align_bytes, depth + 1U) ||
             IsKnownPowerOfTwoAligned(s2, align_bytes, depth + 1U);
    }
    case hir::Opcode::kOr:
    case hir::Opcode::kXor:
    case hir::Opcode::kAdd:
    case hir::Opcode::kSub:
      return IsKnownPowerOfTwoAligned(def->src1.value, align_bytes, depth + 1U) &&
             IsKnownPowerOfTwoAligned(def->src2.value, align_bytes, depth + 1U);
    case hir::Opcode::kShl: {
      const hir::HIRValue* sh = def->src2.value;
      return sh != nullptr && sh->IsConstant() &&
             sh->ConstantMaskedUint64() >=
                 static_cast<std::uint64_t>(std::countr_zero(align_bytes));
    }
    case hir::Opcode::kBitfieldExtract: {
      const hir::BitfieldImm bf = hir::UnpackBitfieldImm(def->src2.imm_u64);
      if (bf.dst_lsb >= static_cast<std::uint8_t>(std::countr_zero(align_bytes))) {
        return true;
      }
      return bf.src_lsb == 0U && bf.dst_lsb == 0U &&
             IsKnownPowerOfTwoAligned(def->src1.value, align_bytes, depth + 1U);
    }
    default:
      return false;
  }
}

}  // namespace

// ============================================================================
// A64LowererBase — Non-Template Shared ARM64 Codegen Core
// ============================================================================

A64LowererBase::A64LowererBase(const A64CpuFeatures& features, std::size_t initial_buffer_bytes)
    : features_(features) {
  ResetScratchBuffer(initial_buffer_bytes);
}

A64LowererBase::~A64LowererBase() {
  // Detach all member Labels in O(1) before C++ runs ~Label() on block_labels_vec_ /
  // cold_labels_ / maps, avoiding O(N) individual LabelManager hash-table erasures on teardown.
  if (cg_ != nullptr) {
    cg_->reset();
  }
}

void A64LowererBase::ResetScratchBuffer(std::size_t min_bytes) {
  const std::size_t aligned_bytes = base::AlignUp(min_bytes, std::size_t{4096});
  const std::size_t words = aligned_bytes / sizeof(std::uint32_t);
  if (code_buffer_words_ < words) {
    if (cg_ != nullptr) {
      cg_->reset();
    }
    code_buffer_ = std::make_unique_for_overwrite<std::uint32_t[]>(words);
    code_buffer_words_ = words;
    cg_ = std::make_unique<CodeGenerator>(code_buffer_words_ * sizeof(std::uint32_t),
                                          code_buffer_.get(), &GetNoProtectAllocator());
  } else if (cg_ == nullptr) {
    cg_ = std::make_unique<CodeGenerator>(code_buffer_words_ * sizeof(std::uint32_t),
                                          code_buffer_.get(), &GetNoProtectAllocator());
  } else {
    cg_->reset();
  }
}

void A64LowererBase::BuildLiveRangeIndex() {
  const std::size_t n = live_ranges_.size();
  if (n <= k_live_linear_threshold) {
    live_index_built_ = false;
    live_tree_base_ = 0U;
    return;
  }

  bool already_sorted = true;
  for (std::size_t i = 1U; i < n; ++i) {
    if (live_ranges_[i].live_start < live_ranges_[i - 1U].live_start) {
      already_sorted = false;
      break;
    }
  }
  if (!already_sorted) {
    std::ranges::sort(live_ranges_, [](const LiveRangeEntry& a, const LiveRangeEntry& b) noexcept {
      return a.live_start < b.live_start;
    });
  }

  const std::size_t num_chunks = (n + k_live_chunk_size - 1U) / k_live_chunk_size;
  live_chunk_min_start_.resize(num_chunks);

  const auto tree_base = static_cast<std::uint32_t>(std::bit_ceil(num_chunks));
  live_tree_base_ = tree_base;
  live_tree_max_end_.assign(static_cast<std::size_t>(tree_base) * 2U, 0U);

  for (std::size_t c = 0U; c < num_chunks; ++c) {
    const std::size_t begin = c * k_live_chunk_size;
    const std::size_t end = std::min(begin + k_live_chunk_size, n);
    live_chunk_min_start_[c] = live_ranges_[begin].live_start;
    std::uint32_t max_end = 0U;
    for (std::size_t i = begin; i < end; ++i) {
      if (live_ranges_[i].live_end > max_end) {
        max_end = live_ranges_[i].live_end;
      }
    }
    live_tree_max_end_[tree_base + c] = max_end;
  }

  for (std::uint32_t node = tree_base - 1U; node >= 1U; --node) {
    live_tree_max_end_[node] =
        std::max(live_tree_max_end_[node << 1U], live_tree_max_end_[(node << 1U) | 1U]);
  }
  live_index_built_ = true;
}

bool A64LowererBase::OpcodeNeedsHelperSave(hir::Opcode opcode) noexcept {
  const auto idx = static_cast<std::size_t>(opcode);
  const auto& table = A64HirInstructionLowerer<Tier1RelocPolicy>::k_dispatch_table;
  return (idx < table.size()) && table[idx].needs_helper_save;
}

XReg A64LowererBase::XRegFor(std::uint32_t idx) noexcept {
  assert(idx != reg_idx_forbidden_x18 && "Apple Darwin platform register x18 is forbidden");
  return XReg(idx);
}

WReg A64LowererBase::WRegFor(std::uint32_t idx) noexcept {
  assert(idx != reg_idx_forbidden_x18 && "Apple Darwin platform register x18 is forbidden");
  return WReg(idx);
}

VReg A64LowererBase::VRegFor(std::uint32_t idx) noexcept {
  return VReg(idx);
}

SReg A64LowererBase::SRegFor(std::uint32_t idx) noexcept {
  return SReg(idx);
}

DReg A64LowererBase::DRegFor(std::uint32_t idx) noexcept {
  return DReg(idx);
}

QReg A64LowererBase::QRegFor(std::uint32_t idx) noexcept {
  return QReg(idx);
}

// ---- Verified Apple Silicon ARM64 ISA Instruction Encodings ----

void A64LowererBase::EmitBtiJc() {
  cg_->dd(0xD50324DFU);
}

void A64LowererBase::EmitDcZva(const XReg& rt) {
  assert(rt.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0xD50B7420U | (rt.getIdx() & 0x1FU));
}

void A64LowererBase::EmitFrint32z(const SReg& rd, const SReg& rn) {
  cg_->dd(0x1E284000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64LowererBase::EmitFrint32z(const DReg& rd, const DReg& rn) {
  cg_->dd(0x1E684000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64LowererBase::EmitFrint32x(const SReg& rd, const SReg& rn) {
  cg_->dd(0x1E28C000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64LowererBase::EmitFrint32x(const DReg& rd, const DReg& rn) {
  cg_->dd(0x1E68C000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64LowererBase::EmitFrint64z(const SReg& rd, const SReg& rn) {
  cg_->dd(0x1E294000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64LowererBase::EmitFrint64z(const DReg& rd, const DReg& rn) {
  cg_->dd(0x1E694000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64LowererBase::EmitFrint64x(const SReg& rd, const SReg& rn) {
  cg_->dd(0x1E29C000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64LowererBase::EmitFrint64x(const DReg& rd, const DReg& rn) {
  cg_->dd(0x1E69C000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64LowererBase::EmitCsscCnt(const WReg& rd, const WReg& rn) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0x5AC01C00U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64LowererBase::EmitCsscCnt(const XReg& rd, const XReg& rn) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0xDAC01C00U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64LowererBase::EmitCsscAbs(const WReg& rd, const WReg& rn) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0x5AC02000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64LowererBase::EmitCsscAbs(const XReg& rd, const XReg& rn) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0xDAC02000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64LowererBase::EmitCsscSmax(const WReg& rd, const WReg& rn, const WReg& rm) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18 &&
         rm.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0x1AC06000U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
          (rd.getIdx() & 0x1FU));
}

void A64LowererBase::EmitCsscSmax(const XReg& rd, const XReg& rn, const XReg& rm) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18 &&
         rm.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0x9AC06000U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
          (rd.getIdx() & 0x1FU));
}

void A64LowererBase::EmitCsscUmax(const WReg& rd, const WReg& rn, const WReg& rm) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18 &&
         rm.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0x1AC06400U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
          (rd.getIdx() & 0x1FU));
}

void A64LowererBase::EmitCsscUmax(const XReg& rd, const XReg& rn, const XReg& rm) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18 &&
         rm.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0x9AC06400U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
          (rd.getIdx() & 0x1FU));
}

void A64LowererBase::EmitCsscSmin(const WReg& rd, const WReg& rn, const WReg& rm) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18 &&
         rm.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0x1AC06800U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
          (rd.getIdx() & 0x1FU));
}

void A64LowererBase::EmitCsscSmin(const XReg& rd, const XReg& rn, const XReg& rm) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18 &&
         rm.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0x9AC06800U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
          (rd.getIdx() & 0x1FU));
}

void A64LowererBase::EmitCsscUmin(const WReg& rd, const WReg& rn, const WReg& rm) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18 &&
         rm.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0x1AC06C00U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
          (rd.getIdx() & 0x1FU));
}

void A64LowererBase::EmitCsscUmin(const XReg& rd, const XReg& rn, const XReg& rm) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18 &&
         rm.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0x9AC06C00U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
          (rd.getIdx() & 0x1FU));
}

void A64LowererBase::EmitMrsFpsr(const XReg& rt) {
  assert(rt.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0xD53B4420U | (rt.getIdx() & 0x1FU));
}

void A64LowererBase::EmitMsrFpsr(const XReg& rt) {
  assert(rt.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0xD51B4420U | (rt.getIdx() & 0x1FU));
}

void A64LowererBase::EmitMrsFpcr(const XReg& rt) {
  assert(rt.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0xD53B4400U | (rt.getIdx() & 0x1FU));
}

void A64LowererBase::EmitMsrFpcr(const XReg& rt) {
  assert(rt.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0xD51B4400U | (rt.getIdx() & 0x1FU));
}

void A64LowererBase::EmitMrsCntvct(const XReg& rt) {
  assert(rt.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0xD53BE040U | (rt.getIdx() & 0x1FU));
}

void A64LowererBase::EmitMrsCntfrq(const XReg& rt) {
  assert(rt.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0xD53BE000U | (rt.getIdx() & 0x1FU));
}

// ============================================================================
// Immediate-Range-Guarded ARM64 ALU & Load/Store Helpers (x18-Free!)
// ============================================================================

void A64LowererBase::EmitAddImmSafe(const XReg& dst, const XReg& src, std::int64_t imm) {
  assert(dst.getIdx() != reg_idx_forbidden_x18 && src.getIdx() != reg_idx_forbidden_x18);
  if (imm == 0) {
    if (dst.getIdx() != src.getIdx()) {
      cg_->mov(dst, src);
    }
    return;
  }
  const bool is_neg = imm < 0;
  const std::uint64_t mag =
      is_neg ? (0ULL - static_cast<std::uint64_t>(imm)) : static_cast<std::uint64_t>(imm);
  if (mag <= 0xFFFULL) {
    if (is_neg) {
      cg_->sub(dst, src, static_cast<std::uint32_t>(mag));
    } else {
      cg_->add(dst, src, static_cast<std::uint32_t>(mag));
    }
    return;
  }
  if ((mag & 0xFFFULL) == 0ULL && (mag >> 12U) <= 0xFFFULL) {
    if (is_neg) {
      cg_->sub(dst, src, static_cast<std::uint32_t>(mag >> 12U), 12U);
    } else {
      cg_->add(dst, src, static_cast<std::uint32_t>(mag >> 12U), 12U);
    }
    return;
  }
  const XReg scratch = (src.getIdx() == reg_idx_scratch0) ? cg_->x17 : cg_->x16;
  EmitLoadImm64(scratch, mag);
  const bool uses_sp = (dst.getIdx() == 31U || src.getIdx() == 31U);
  if (is_neg) {
    if (uses_sp) {
      cg_->sub(dst, src, scratch, Xbyak_aarch64::UXTX);
    } else {
      cg_->sub(dst, src, scratch);
    }
  } else {
    if (uses_sp) {
      cg_->add(dst, src, scratch, Xbyak_aarch64::UXTX);
    } else {
      cg_->add(dst, src, scratch);
    }
  }
}

void A64LowererBase::EmitAddImmSafe(const WReg& dst, const WReg& src, std::int64_t imm) {
  assert(dst.getIdx() != reg_idx_forbidden_x18 && src.getIdx() != reg_idx_forbidden_x18);
  const auto imm32 = static_cast<std::int32_t>(static_cast<std::uint32_t>(imm));
  if (imm32 == 0) {
    if (dst.getIdx() != src.getIdx()) {
      cg_->mov(dst, src);
    }
    return;
  }
  const bool is_neg = imm32 < 0;
  const std::uint32_t mag =
      is_neg ? (0U - static_cast<std::uint32_t>(imm32)) : static_cast<std::uint32_t>(imm32);
  if (mag <= 0xFFFU) {
    if (is_neg) {
      cg_->sub(dst, src, mag);
    } else {
      cg_->add(dst, src, mag);
    }
    return;
  }
  if ((mag & 0xFFFU) == 0U && (mag >> 12U) <= 0xFFFU) {
    if (is_neg) {
      cg_->sub(dst, src, mag >> 12U, 12U);
    } else {
      cg_->add(dst, src, mag >> 12U, 12U);
    }
    return;
  }
  const WReg scratch = (src.getIdx() == reg_idx_scratch0) ? cg_->w17 : cg_->w16;
  EmitLoadImm32(scratch, mag);
  const bool uses_sp = (dst.getIdx() == 31U || src.getIdx() == 31U);
  if (is_neg) {
    if (uses_sp) {
      cg_->sub(dst, src, scratch, Xbyak_aarch64::UXTW);
    } else {
      cg_->sub(dst, src, scratch);
    }
  } else {
    if (uses_sp) {
      cg_->add(dst, src, scratch, Xbyak_aarch64::UXTW);
    } else {
      cg_->add(dst, src, scratch);
    }
  }
}

void A64LowererBase::EmitSubImmSafe(const XReg& dst, const XReg& src, std::int64_t imm) {
  assert(dst.getIdx() != reg_idx_forbidden_x18 && src.getIdx() != reg_idx_forbidden_x18);
  if (imm == std::numeric_limits<std::int64_t>::min()) {
    const XReg scratch = (src.getIdx() == reg_idx_scratch0) ? cg_->x17 : cg_->x16;
    EmitLoadImm64(scratch, 0x8000000000000000ULL);
    if (dst.getIdx() == 31U || src.getIdx() == 31U) {
      cg_->add(dst, src, scratch, Xbyak_aarch64::UXTX);
    } else {
      cg_->add(dst, src, scratch);
    }
    return;
  }
  EmitAddImmSafe(dst, src, -imm);
}

void A64LowererBase::EmitSubImmSafe(const WReg& dst, const WReg& src, std::int64_t imm) {
  assert(dst.getIdx() != reg_idx_forbidden_x18 && src.getIdx() != reg_idx_forbidden_x18);
  const auto neg_u32 = 0U - static_cast<std::uint32_t>(imm);
  EmitAddImmSafe(dst, src, static_cast<std::int64_t>(static_cast<std::int32_t>(neg_u32)));
}

void A64LowererBase::EmitAndImmSafe(const XReg& dst, const XReg& src, std::uint64_t imm) {
  assert(dst.getIdx() != reg_idx_forbidden_x18 && src.getIdx() != reg_idx_forbidden_x18);
  if (imm == 0ULL) {
    cg_->movz(dst, 0U);
    return;
  }
  if (imm == ~0ULL) {
    if (dst.getIdx() != src.getIdx()) {
      cg_->mov(dst, src);
    }
    return;
  }
  if (const auto enc = EncodeArm64BitmaskImm(imm, 64U); enc.has_value()) {
    cg_->dd(EncodeLogicalImmWord(1U, 0U, dst.getIdx(), src.getIdx(), *enc));
    return;
  }
  const XReg scratch = (src.getIdx() == reg_idx_scratch0) ? cg_->x17 : cg_->x16;
  EmitLoadImm64(scratch, imm);
  cg_->and_(dst, src, scratch);
}

void A64LowererBase::EmitAndImmSafe(const WReg& dst, const WReg& src, std::uint32_t imm) {
  assert(dst.getIdx() != reg_idx_forbidden_x18 && src.getIdx() != reg_idx_forbidden_x18);
  if (imm == 0U) {
    cg_->movz(dst, 0U);
    return;
  }
  if (imm == 0xFFFFFFFFU) {
    if (dst.getIdx() != src.getIdx()) {
      cg_->mov(dst, src);
    }
    return;
  }
  if (const auto enc = EncodeArm64BitmaskImm(imm, 32U); enc.has_value()) {
    cg_->dd(EncodeLogicalImmWord(0U, 0U, dst.getIdx(), src.getIdx(), *enc));
    return;
  }
  const WReg scratch = (src.getIdx() == reg_idx_scratch0) ? cg_->w17 : cg_->w16;
  EmitLoadImm32(scratch, imm);
  cg_->and_(dst, src, scratch);
}

void A64LowererBase::EmitOrrImmSafe(const XReg& dst, const XReg& src, std::uint64_t imm) {
  assert(dst.getIdx() != reg_idx_forbidden_x18 && src.getIdx() != reg_idx_forbidden_x18);
  if (imm == 0ULL) {
    if (dst.getIdx() != src.getIdx()) {
      cg_->mov(dst, src);
    }
    return;
  }
  if (imm == ~0ULL) {
    EmitLoadImm64(dst, ~0ULL);
    return;
  }
  if (const auto enc = EncodeArm64BitmaskImm(imm, 64U); enc.has_value()) {
    cg_->dd(EncodeLogicalImmWord(1U, 1U, dst.getIdx(), src.getIdx(), *enc));
    return;
  }
  const XReg scratch = (src.getIdx() == reg_idx_scratch0) ? cg_->x17 : cg_->x16;
  EmitLoadImm64(scratch, imm);
  cg_->orr(dst, src, scratch);
}

void A64LowererBase::EmitOrrImmSafe(const WReg& dst, const WReg& src, std::uint32_t imm) {
  assert(dst.getIdx() != reg_idx_forbidden_x18 && src.getIdx() != reg_idx_forbidden_x18);
  if (imm == 0U) {
    if (dst.getIdx() != src.getIdx()) {
      cg_->mov(dst, src);
    }
    return;
  }
  if (imm == 0xFFFFFFFFU) {
    EmitLoadImm32(dst, 0xFFFFFFFFU);
    return;
  }
  if (const auto enc = EncodeArm64BitmaskImm(imm, 32U); enc.has_value()) {
    cg_->dd(EncodeLogicalImmWord(0U, 1U, dst.getIdx(), src.getIdx(), *enc));
    return;
  }
  const WReg scratch = (src.getIdx() == reg_idx_scratch0) ? cg_->w17 : cg_->w16;
  EmitLoadImm32(scratch, imm);
  cg_->orr(dst, src, scratch);
}

void A64LowererBase::EmitEorImmSafe(const XReg& dst, const XReg& src, std::uint64_t imm) {
  assert(dst.getIdx() != reg_idx_forbidden_x18 && src.getIdx() != reg_idx_forbidden_x18);
  if (imm == 0ULL) {
    if (dst.getIdx() != src.getIdx()) {
      cg_->mov(dst, src);
    }
    return;
  }
  if (imm == ~0ULL) {
    cg_->mvn(dst, src);
    return;
  }
  if (const auto enc = EncodeArm64BitmaskImm(imm, 64U); enc.has_value()) {
    cg_->dd(EncodeLogicalImmWord(1U, 2U, dst.getIdx(), src.getIdx(), *enc));
    return;
  }
  const XReg scratch = (src.getIdx() == reg_idx_scratch0) ? cg_->x17 : cg_->x16;
  EmitLoadImm64(scratch, imm);
  cg_->eor(dst, src, scratch);
}

void A64LowererBase::EmitEorImmSafe(const WReg& dst, const WReg& src, std::uint32_t imm) {
  assert(dst.getIdx() != reg_idx_forbidden_x18 && src.getIdx() != reg_idx_forbidden_x18);
  if (imm == 0U) {
    if (dst.getIdx() != src.getIdx()) {
      cg_->mov(dst, src);
    }
    return;
  }
  if (imm == 0xFFFFFFFFU) {
    cg_->mvn(dst, src);
    return;
  }
  if (const auto enc = EncodeArm64BitmaskImm(imm, 32U); enc.has_value()) {
    cg_->dd(EncodeLogicalImmWord(0U, 2U, dst.getIdx(), src.getIdx(), *enc));
    return;
  }
  const WReg scratch = (src.getIdx() == reg_idx_scratch0) ? cg_->w17 : cg_->w16;
  EmitLoadImm32(scratch, imm);
  cg_->eor(dst, src, scratch);
}

void A64LowererBase::EmitTstImmSafe(const XReg& src, std::uint64_t imm) {
  assert(src.getIdx() != reg_idx_forbidden_x18);
  if (const auto enc = EncodeArm64BitmaskImm(imm, 64U); enc.has_value()) {
    cg_->dd(EncodeLogicalImmWord(1U, 3U, 31U, src.getIdx(), *enc));
    return;
  }
  const XReg scratch = (src.getIdx() == reg_idx_scratch0) ? cg_->x17 : cg_->x16;
  EmitLoadImm64(scratch, imm);
  cg_->tst(src, scratch);
}

void A64LowererBase::EmitTstImmSafe(const WReg& src, std::uint32_t imm) {
  assert(src.getIdx() != reg_idx_forbidden_x18);
  if (const auto enc = EncodeArm64BitmaskImm(imm, 32U); enc.has_value()) {
    cg_->dd(EncodeLogicalImmWord(0U, 3U, 31U, src.getIdx(), *enc));
    return;
  }
  const WReg scratch = (src.getIdx() == reg_idx_scratch0) ? cg_->w17 : cg_->w16;
  EmitLoadImm32(scratch, imm);
  cg_->tst(src, scratch);
}

void A64LowererBase::EmitLdrOffsetSafe(const WReg& dst, const XReg& base, std::int64_t offset,
                                       std::uint32_t byte_width) {
  assert(dst.getIdx() != reg_idx_forbidden_x18 && base.getIdx() != reg_idx_forbidden_x18);
  assert(byte_width == 1U || byte_width == 2U || byte_width == 4U);
  const auto max_scaled = std::int64_t{4095} * static_cast<std::int64_t>(byte_width);
  const auto align_mask = static_cast<std::uint64_t>(byte_width) - 1ULL;
  if (offset >= 0 && offset <= max_scaled &&
      (static_cast<std::uint64_t>(offset) & align_mask) == 0ULL) {
    const auto imm = static_cast<std::uint32_t>(offset);
    if (byte_width == 1U) {
      cg_->ldrb(dst, ptr(base, imm));
    } else if (byte_width == 2U) {
      cg_->ldrh(dst, ptr(base, imm));
    } else {
      cg_->ldr(dst, ptr(base, imm));
    }
    return;
  }
  if (offset >= -256 && offset <= 255) {
    const auto imm = static_cast<std::int32_t>(offset);
    if (byte_width == 1U) {
      cg_->ldurb(dst, ptr(base, imm));
    } else if (byte_width == 2U) {
      cg_->ldurh(dst, ptr(base, imm));
    } else {
      cg_->ldur(dst, ptr(base, imm));
    }
    return;
  }
  const XReg addr = (base.getIdx() == reg_idx_scratch0) ? cg_->x17 : cg_->x16;
  EmitAddImmSafe(addr, base, offset);
  if (byte_width == 1U) {
    cg_->ldrb(dst, ptr(addr));
  } else if (byte_width == 2U) {
    cg_->ldrh(dst, ptr(addr));
  } else {
    cg_->ldr(dst, ptr(addr));
  }
}

void A64LowererBase::EmitLdrOffsetSafe(const XReg& dst, const XReg& base, std::int64_t offset) {
  assert(dst.getIdx() != reg_idx_forbidden_x18 && base.getIdx() != reg_idx_forbidden_x18);
  if (offset >= 0 && offset <= 32760 && (static_cast<std::uint64_t>(offset) & 7ULL) == 0ULL) {
    cg_->ldr(dst, ptr(base, static_cast<std::uint32_t>(offset)));
    return;
  }
  if (offset >= -256 && offset <= 255) {
    cg_->ldur(dst, ptr(base, static_cast<std::int32_t>(offset)));
    return;
  }
  const XReg addr = (base.getIdx() == reg_idx_scratch0) ? cg_->x17 : cg_->x16;
  EmitAddImmSafe(addr, base, offset);
  cg_->ldr(dst, ptr(addr));
}

void A64LowererBase::EmitLdrOffsetSafe(const SReg& dst, const XReg& base, std::int64_t offset) {
  assert(base.getIdx() != reg_idx_forbidden_x18);
  if (offset >= 0 && offset <= 16380 && (static_cast<std::uint64_t>(offset) & 3ULL) == 0ULL) {
    cg_->ldr(dst, ptr(base, static_cast<std::uint32_t>(offset)));
    return;
  }
  if (offset >= -256 && offset <= 255) {
    cg_->ldur(dst, ptr(base, static_cast<std::int32_t>(offset)));
    return;
  }
  const XReg addr = (base.getIdx() == reg_idx_scratch0) ? cg_->x17 : cg_->x16;
  EmitAddImmSafe(addr, base, offset);
  cg_->ldr(dst, ptr(addr));
}

void A64LowererBase::EmitLdrOffsetSafe(const DReg& dst, const XReg& base, std::int64_t offset) {
  assert(base.getIdx() != reg_idx_forbidden_x18);
  if (offset >= 0 && offset <= 32760 && (static_cast<std::uint64_t>(offset) & 7ULL) == 0ULL) {
    cg_->ldr(dst, ptr(base, static_cast<std::uint32_t>(offset)));
    return;
  }
  if (offset >= -256 && offset <= 255) {
    cg_->ldur(dst, ptr(base, static_cast<std::int32_t>(offset)));
    return;
  }
  const XReg addr = (base.getIdx() == reg_idx_scratch0) ? cg_->x17 : cg_->x16;
  EmitAddImmSafe(addr, base, offset);
  cg_->ldr(dst, ptr(addr));
}

void A64LowererBase::EmitLdrOffsetSafe(const QReg& dst, const XReg& base, std::int64_t offset) {
  assert(base.getIdx() != reg_idx_forbidden_x18);
  if (offset >= 0 && offset <= 65520 && (static_cast<std::uint64_t>(offset) & 15ULL) == 0ULL) {
    cg_->ldr(dst, ptr(base, static_cast<std::uint32_t>(offset)));
    return;
  }
  if (offset >= -256 && offset <= 255) {
    cg_->ldur(dst, ptr(base, static_cast<std::int32_t>(offset)));
    return;
  }
  const XReg addr = (base.getIdx() == reg_idx_scratch0) ? cg_->x17 : cg_->x16;
  EmitAddImmSafe(addr, base, offset);
  cg_->ldr(dst, ptr(addr));
}

void A64LowererBase::EmitStrOffsetSafe(const WReg& src, const XReg& base, std::int64_t offset,
                                       std::uint32_t byte_width) {
  assert(src.getIdx() != reg_idx_forbidden_x18 && base.getIdx() != reg_idx_forbidden_x18);
  assert(byte_width == 1U || byte_width == 2U || byte_width == 4U);
  const auto max_scaled = std::int64_t{4095} * static_cast<std::int64_t>(byte_width);
  const auto align_mask = static_cast<std::uint64_t>(byte_width) - 1ULL;
  if (offset >= 0 && offset <= max_scaled &&
      (static_cast<std::uint64_t>(offset) & align_mask) == 0ULL) {
    const auto imm = static_cast<std::uint32_t>(offset);
    if (byte_width == 1U) {
      cg_->strb(src, ptr(base, imm));
    } else if (byte_width == 2U) {
      cg_->strh(src, ptr(base, imm));
    } else {
      cg_->str(src, ptr(base, imm));
    }
    return;
  }
  if (offset >= -256 && offset <= 255) {
    const auto imm = static_cast<std::int32_t>(offset);
    if (byte_width == 1U) {
      cg_->sturb(src, ptr(base, imm));
    } else if (byte_width == 2U) {
      cg_->sturh(src, ptr(base, imm));
    } else {
      cg_->stur(src, ptr(base, imm));
    }
    return;
  }
  auto store_at = [&](const XReg& addr) {
    if (byte_width == 1U) {
      cg_->strb(src, ptr(addr));
    } else if (byte_width == 2U) {
      cg_->strh(src, ptr(addr));
    } else {
      cg_->str(src, ptr(addr));
    }
  };
  auto add_base_offset = [&](const XReg& addr) {
    const bool is_neg = offset < 0;
    const std::uint64_t mag =
        is_neg ? (0ULL - static_cast<std::uint64_t>(offset)) : static_cast<std::uint64_t>(offset);
    EmitLoadImm64(addr, mag);
    const bool uses_sp = (base.getIdx() == 31U);
    if (is_neg) {
      if (uses_sp) {
        cg_->sub(addr, base, addr, Xbyak_aarch64::UXTX);
      } else {
        cg_->sub(addr, base, addr);
      }
    } else {
      if (uses_sp) {
        cg_->add(addr, base, addr, Xbyak_aarch64::UXTX);
      } else {
        cg_->add(addr, base, addr);
      }
    }
  };
  if (src.getIdx() != reg_idx_scratch0 && base.getIdx() != reg_idx_scratch0) {
    add_base_offset(cg_->x16);
    store_at(cg_->x16);
  } else if (src.getIdx() != reg_idx_scratch1 && base.getIdx() != reg_idx_scratch1) {
    add_base_offset(cg_->x17);
    store_at(cg_->x17);
  } else {
    ScopedTempGpr tg(*this, 0U, 0U);
    add_base_offset(tg.X());
    store_at(tg.X());
  }
}

void A64LowererBase::EmitStrOffsetSafe(const XReg& src, const XReg& base, std::int64_t offset) {
  assert(src.getIdx() != reg_idx_forbidden_x18 && base.getIdx() != reg_idx_forbidden_x18);
  if (offset >= 0 && offset <= 32760 && (static_cast<std::uint64_t>(offset) & 7ULL) == 0ULL) {
    cg_->str(src, ptr(base, static_cast<std::uint32_t>(offset)));
    return;
  }
  if (offset >= -256 && offset <= 255) {
    cg_->stur(src, ptr(base, static_cast<std::int32_t>(offset)));
    return;
  }
  auto add_base_offset = [&](const XReg& addr) {
    const bool is_neg = offset < 0;
    const std::uint64_t mag =
        is_neg ? (0ULL - static_cast<std::uint64_t>(offset)) : static_cast<std::uint64_t>(offset);
    EmitLoadImm64(addr, mag);
    const bool uses_sp = (base.getIdx() == 31U);
    if (is_neg) {
      if (uses_sp) {
        cg_->sub(addr, base, addr, Xbyak_aarch64::UXTX);
      } else {
        cg_->sub(addr, base, addr);
      }
    } else {
      if (uses_sp) {
        cg_->add(addr, base, addr, Xbyak_aarch64::UXTX);
      } else {
        cg_->add(addr, base, addr);
      }
    }
  };
  if (src.getIdx() != reg_idx_scratch0 && base.getIdx() != reg_idx_scratch0) {
    add_base_offset(cg_->x16);
    cg_->str(src, ptr(cg_->x16));
  } else if (src.getIdx() != reg_idx_scratch1 && base.getIdx() != reg_idx_scratch1) {
    add_base_offset(cg_->x17);
    cg_->str(src, ptr(cg_->x17));
  } else {
    ScopedTempGpr tg(*this, 0U, 0U);
    add_base_offset(tg.X());
    cg_->str(src, ptr(tg.X()));
  }
}

void A64LowererBase::EmitStrOffsetSafe(const SReg& src, const XReg& base, std::int64_t offset) {
  assert(base.getIdx() != reg_idx_forbidden_x18);
  if (offset >= 0 && offset <= 16380 && (static_cast<std::uint64_t>(offset) & 3ULL) == 0ULL) {
    cg_->str(src, ptr(base, static_cast<std::uint32_t>(offset)));
    return;
  }
  if (offset >= -256 && offset <= 255) {
    cg_->stur(src, ptr(base, static_cast<std::int32_t>(offset)));
    return;
  }
  const XReg addr = (base.getIdx() == reg_idx_scratch0) ? cg_->x17 : cg_->x16;
  EmitAddImmSafe(addr, base, offset);
  cg_->str(src, ptr(addr));
}

void A64LowererBase::EmitStrOffsetSafe(const DReg& src, const XReg& base, std::int64_t offset) {
  assert(base.getIdx() != reg_idx_forbidden_x18);
  if (offset >= 0 && offset <= 32760 && (static_cast<std::uint64_t>(offset) & 7ULL) == 0ULL) {
    cg_->str(src, ptr(base, static_cast<std::uint32_t>(offset)));
    return;
  }
  if (offset >= -256 && offset <= 255) {
    cg_->stur(src, ptr(base, static_cast<std::int32_t>(offset)));
    return;
  }
  const XReg addr = (base.getIdx() == reg_idx_scratch0) ? cg_->x17 : cg_->x16;
  EmitAddImmSafe(addr, base, offset);
  cg_->str(src, ptr(addr));
}

void A64LowererBase::EmitStrOffsetSafe(const QReg& src, const XReg& base, std::int64_t offset) {
  assert(base.getIdx() != reg_idx_forbidden_x18);
  if (offset >= 0 && offset <= 65520 && (static_cast<std::uint64_t>(offset) & 15ULL) == 0ULL) {
    cg_->str(src, ptr(base, static_cast<std::uint32_t>(offset)));
    return;
  }
  if (offset >= -256 && offset <= 255) {
    cg_->stur(src, ptr(base, static_cast<std::int32_t>(offset)));
    return;
  }
  const XReg addr = (base.getIdx() == reg_idx_scratch0) ? cg_->x17 : cg_->x16;
  EmitAddImmSafe(addr, base, offset);
  cg_->str(src, ptr(addr));
}

// ============================================================================
// Stack, PPCContext & Constant Materialization Helpers
// ============================================================================

void A64LowererBase::EmitLoadStack64(const XReg& dst, std::int32_t sp_offset) {
  assert(dst.getIdx() < 31U && dst.getIdx() != reg_idx_forbidden_x18);
  assert(sp_offset >= 0 && (static_cast<std::uint32_t>(sp_offset) & 7U) == 0U);
  if (sp_offset <= 32760) {
    cg_->ldr(dst, ptr(cg_->sp, static_cast<std::uint32_t>(sp_offset)));
  } else {
    // Use `dst` itself as base register so NEITHER x16 NOR x17 is clobbered on >32 KiB frames!
    EmitLoadImm64(dst, static_cast<std::uint64_t>(sp_offset));
    cg_->add(dst, cg_->sp, dst, UXTX);
    cg_->ldr(dst, ptr(dst));
  }
}

void A64LowererBase::EmitStoreStack64(const XReg& src, std::int32_t sp_offset) {
  assert(sp_offset >= 0 && (static_cast<std::uint32_t>(sp_offset) & 7U) == 0U);
  EmitStrOffsetSafe(src, cg_->sp, static_cast<std::int64_t>(sp_offset));
}

void A64LowererBase::EmitLoadStack64(const DReg& dst, std::int32_t sp_offset) {
  assert(sp_offset >= 0 && (static_cast<std::uint32_t>(sp_offset) & 7U) == 0U);
  EmitLdrOffsetSafe(dst, cg_->sp, static_cast<std::int64_t>(sp_offset));
}

void A64LowererBase::EmitStoreStack64(const DReg& src, std::int32_t sp_offset) {
  assert(sp_offset >= 0 && (static_cast<std::uint32_t>(sp_offset) & 7U) == 0U);
  EmitStrOffsetSafe(src, cg_->sp, static_cast<std::int64_t>(sp_offset));
}

void A64LowererBase::EmitLoadStack128(const QReg& dst, std::int32_t sp_offset) {
  assert(sp_offset >= 0 && (static_cast<std::uint32_t>(sp_offset) & 15U) == 0U);
  EmitLdrOffsetSafe(dst, cg_->sp, static_cast<std::int64_t>(sp_offset));
}

void A64LowererBase::EmitStoreStack128(const QReg& src, std::int32_t sp_offset) {
  assert(sp_offset >= 0 && (static_cast<std::uint32_t>(sp_offset) & 15U) == 0U);
  EmitStrOffsetSafe(src, cg_->sp, static_cast<std::int64_t>(sp_offset));
}

void A64LowererBase::EmitLoadImm64(const XReg& dst, std::uint64_t imm) {
  assert(dst.getIdx() != reg_idx_forbidden_x18);
  // Zero-allocation MOVZ / MOVN / ORR(bitmask) / MOVK materialization (avoids xbyak_aarch64
  // MvImm -> getPtnSize -> checkPtn std::vector heap allocations on every 64-bit constant).
  if (imm == 0ULL) {
    cg_->movz(dst, 0U, 0U);
    return;
  }
  if (imm == ~0ULL) {
    cg_->movn(dst, 0U, 0U);
    return;
  }
  std::uint32_t nonzero_chunks = 0U;
  std::uint32_t last_nonzero_hw = 0U;
  std::uint32_t non_ffff_chunks = 0U;
  std::uint32_t last_non_ffff_hw = 0U;
  for (std::uint32_t hw = 0U; hw < 4U; ++hw) {
    const auto chunk = static_cast<std::uint32_t>((imm >> (hw * 16U)) & 0xFFFFULL);
    if (chunk != 0U) {
      ++nonzero_chunks;
      last_nonzero_hw = hw;
    }
    if (chunk != 0xFFFFU) {
      ++non_ffff_chunks;
      last_non_ffff_hw = hw;
    }
  }
  if (nonzero_chunks == 1U) {
    const auto chunk = static_cast<std::uint32_t>((imm >> (last_nonzero_hw * 16U)) & 0xFFFFULL);
    cg_->movz(dst, chunk, last_nonzero_hw * 16U);
    return;
  }
  if (non_ffff_chunks == 1U) {
    const auto inv_chunk =
        static_cast<std::uint32_t>((~imm >> (last_non_ffff_hw * 16U)) & 0xFFFFULL);
    cg_->movn(dst, inv_chunk, last_non_ffff_hw * 16U);
    return;
  }
  if (const auto enc = EncodeArm64BitmaskImm(imm, 64U); enc.has_value()) {
    cg_->dd(EncodeLogicalImmWord(1U, 1U, dst.getIdx(), 31U, *enc));
    return;
  }
  if (non_ffff_chunks < nonzero_chunks) {
    bool first = true;
    for (std::uint32_t hw = 0U; hw < 4U; ++hw) {
      const auto chunk = static_cast<std::uint32_t>((imm >> (hw * 16U)) & 0xFFFFULL);
      if (chunk == 0xFFFFU) {
        continue;
      }
      if (first) {
        cg_->movn(dst, (~chunk) & 0xFFFFU, hw * 16U);
        first = false;
      } else {
        cg_->movk(dst, chunk, hw * 16U);
      }
    }
    return;
  }
  bool first = true;
  for (std::uint32_t hw = 0U; hw < 4U; ++hw) {
    const auto chunk = static_cast<std::uint32_t>((imm >> (hw * 16U)) & 0xFFFFULL);
    if (chunk == 0U) {
      continue;
    }
    if (first) {
      cg_->movz(dst, chunk, hw * 16U);
      first = false;
    } else {
      cg_->movk(dst, chunk, hw * 16U);
    }
  }
}

void A64LowererBase::EmitLoadImm32(const WReg& dst, std::uint32_t imm) {
  assert(dst.getIdx() != reg_idx_forbidden_x18);
  if (imm == 0U) {
    cg_->movz(dst, 0U, 0U);
    return;
  }
  if (imm == 0xFFFFFFFFU) {
    cg_->movn(dst, 0U, 0U);
    return;
  }
  const std::uint32_t lo = imm & 0xFFFFU;
  const std::uint32_t hi = (imm >> 16U) & 0xFFFFU;
  if (hi == 0U) {
    cg_->movz(dst, lo, 0U);
    return;
  }
  if (lo == 0U) {
    cg_->movz(dst, hi, 16U);
    return;
  }
  if (hi == 0xFFFFU) {
    cg_->movn(dst, (~lo) & 0xFFFFU, 0U);
    return;
  }
  if (lo == 0xFFFFU) {
    cg_->movn(dst, (~hi) & 0xFFFFU, 16U);
    return;
  }
  if (const auto enc = EncodeArm64BitmaskImm(imm, 32U); enc.has_value()) {
    cg_->dd(EncodeLogicalImmWord(0U, 1U, dst.getIdx(), 31U, *enc));
    return;
  }
  cg_->movz(dst, lo, 0U);
  cg_->movk(dst, hi, 16U);
}

void A64LowererBase::EmitLoadVec128Const(const VReg& dst, const hir::Vec128& constant) {
  if (constant.IsZero()) {
    cg_->movi(dst.b16, 0U);
    return;
  }
  if (constant.IsAllOnes()) {
    cg_->movi(dst.b16, 0xFFU);
    return;
  }
  const auto bytes = constant.AsU8();
  bool all_same_byte = true;
  for (std::size_t i = 1U; i < 16U; ++i) {
    if (bytes[i] != bytes[0]) {
      all_same_byte = false;
      break;
    }
  }
  if (all_same_byte) {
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

void A64LowererBase::EmitLoadContextRaw(std::int64_t offset, hir::TypeName type,
                                        std::uint8_t host_reg) {
  switch (type) {
    case hir::TypeName::kInt8:
      EmitLdrOffsetSafe(WRegFor(host_reg), cg_->x19, offset, 1U);
      break;
    case hir::TypeName::kInt16:
      EmitLdrOffsetSafe(WRegFor(host_reg), cg_->x19, offset, 2U);
      break;
    case hir::TypeName::kInt32:
      EmitLdrOffsetSafe(WRegFor(host_reg), cg_->x19, offset, 4U);
      break;
    case hir::TypeName::kInt64:
      EmitLdrOffsetSafe(XRegFor(host_reg), cg_->x19, offset);
      break;
    case hir::TypeName::kFloat32:
      EmitLdrOffsetSafe(SRegFor(host_reg), cg_->x19, offset);
      break;
    case hir::TypeName::kFloat64:
      EmitLdrOffsetSafe(DRegFor(host_reg), cg_->x19, offset);
      break;
    case hir::TypeName::kVec128:
      EmitLdrOffsetSafe(QRegFor(host_reg), cg_->x19, offset);
      break;
    default:
      break;
  }
}

void A64LowererBase::EmitStoreContextRaw(std::int64_t offset, hir::TypeName type,
                                         std::uint8_t host_reg) {
  switch (type) {
    case hir::TypeName::kInt8:
      EmitStrOffsetSafe(WRegFor(host_reg), cg_->x19, offset, 1U);
      break;
    case hir::TypeName::kInt16:
      EmitStrOffsetSafe(WRegFor(host_reg), cg_->x19, offset, 2U);
      break;
    case hir::TypeName::kInt32:
      EmitStrOffsetSafe(WRegFor(host_reg), cg_->x19, offset, 4U);
      break;
    case hir::TypeName::kInt64:
      EmitStrOffsetSafe(XRegFor(host_reg), cg_->x19, offset);
      break;
    case hir::TypeName::kFloat32:
      EmitStrOffsetSafe(SRegFor(host_reg), cg_->x19, offset);
      break;
    case hir::TypeName::kFloat64:
      EmitStrOffsetSafe(DRegFor(host_reg), cg_->x19, offset);
      break;
    case hir::TypeName::kVec128:
      EmitStrOffsetSafe(QRegFor(host_reg), cg_->x19, offset);
      break;
    default:
      break;
  }
}

std::int32_t A64LowererBase::SpillSlotOffset(std::int32_t slot) const noexcept {
  assert(slot >= 0);
  return spill_base_offset_ + (slot * 16);
}

// ============================================================================
// Scoped Temporary Register Pools (x18-Free, Promoted-Safe, Spill-Safe)
// ============================================================================

A64LowererBase::ScopedTempGpr::ScopedTempGpr(A64LowererBase& lowerer, std::uint32_t avoid_mask,
                                             std::uint32_t /*slot_hint*/)
    : lowerer_(lowerer) {
  constexpr std::uint32_t k_pool_mask = 0x0000FFFFU;
  const std::uint32_t hard_avoid =
      avoid_mask | lowerer_.current_instr_avoid_gpr_mask_ | lowerer_.active_temp_gpr_mask_;
  const std::uint32_t effective_avoid = hard_avoid | lowerer_.promoted_avoid_gpr_mask_;
  const std::uint32_t free_unused = k_pool_mask & ~lowerer_.used_gpr_mask_ & ~effective_avoid;
  if (free_unused != 0U) {
    reg_idx_ = static_cast<std::uint32_t>(31 - std::countl_zero(free_unused));
    lowerer_.active_temp_gpr_mask_ |= (1U << reg_idx_);
    return;
  }
  std::uint32_t candidates = k_pool_mask & ~effective_avoid;
  if (candidates == 0U) {
    candidates = k_pool_mask & ~hard_avoid;
  }
  assert(candidates != 0U && "No available GPR register for ScopedTempGpr");
  reg_idx_ = static_cast<std::uint32_t>(31 - std::countl_zero(candidates));
  lowerer_.active_temp_gpr_mask_ |= (1U << reg_idx_);

  constexpr std::uint32_t k_all_slots = (1U << A64LowererBase::temp_gpr_slot_count) - 1U;
  const std::uint32_t free_slots = k_all_slots & ~lowerer_.active_temp_gpr_slot_mask_;
  assert(free_slots != 0U && "Exhausted ScopedTempGpr emergency stack slots");
  slot_idx_ = static_cast<std::int32_t>(std::countr_zero(free_slots));
  lowerer_.active_temp_gpr_slot_mask_ |= (1U << static_cast<std::uint32_t>(slot_idx_));
  save_offset_ = lowerer_.temp_gpr_base_offset_ + (slot_idx_ * 8);
  lowerer_.EmitStoreStack64(XRegFor(reg_idx_), save_offset_);
}

A64LowererBase::ScopedTempGpr::~ScopedTempGpr() {
  if (save_offset_ >= 0) {
    if (std::uncaught_exceptions() == 0) {
      try {
        lowerer_.EmitLoadStack64(XRegFor(reg_idx_), save_offset_);
      } catch (...) {
        lowerer_.dtor_emit_error_ = true;
      }
    }
    lowerer_.active_temp_gpr_slot_mask_ &= ~(1U << static_cast<std::uint32_t>(slot_idx_));
  }
  lowerer_.active_temp_gpr_mask_ &= ~(1U << reg_idx_);
}

A64LowererBase::ScopedTempVec::ScopedTempVec(A64LowererBase& lowerer, std::uint32_t avoid_mask,
                                             std::uint32_t /*slot_hint*/)
    : lowerer_(lowerer) {
  const std::uint32_t hard_avoid =
      avoid_mask | lowerer_.current_instr_avoid_vec_mask_ | lowerer_.active_temp_vec_mask_;
  const std::uint32_t effective_avoid = hard_avoid | lowerer_.promoted_avoid_vec_mask_;
  const std::uint32_t free_unused = (~lowerer_.used_vec_mask_) & (~effective_avoid);
  if (free_unused != 0U) {
    reg_idx_ = static_cast<std::uint32_t>(31 - std::countl_zero(free_unused));
    lowerer_.active_temp_vec_mask_ |= (1U << reg_idx_);
    lowerer_.ever_touched_vec_mask_ |= (1U << reg_idx_);
    return;
  }
  std::uint32_t candidates = ~effective_avoid;
  if (candidates == 0U) {
    candidates = ~hard_avoid;
  }
  assert(candidates != 0U && "No available NEON register for ScopedTempVec");
  reg_idx_ = static_cast<std::uint32_t>(31 - std::countl_zero(candidates));
  lowerer_.active_temp_vec_mask_ |= (1U << reg_idx_);

  constexpr std::uint32_t k_all_slots = (1U << A64LowererBase::temp_vec_slot_count) - 1U;
  const std::uint32_t free_slots = k_all_slots & ~lowerer_.active_temp_vec_slot_mask_;
  assert(free_slots != 0U && "Exhausted ScopedTempVec emergency stack slots");
  slot_idx_ = static_cast<std::int32_t>(std::countr_zero(free_slots));
  lowerer_.active_temp_vec_slot_mask_ |= (1U << static_cast<std::uint32_t>(slot_idx_));
  save_offset_ = lowerer_.temp_vec_base_offset_ + (slot_idx_ * 16);
  lowerer_.EmitStoreStack128(QRegFor(reg_idx_), save_offset_);
}

A64LowererBase::ScopedTempVec::~ScopedTempVec() {
  if (save_offset_ >= 0) {
    if (std::uncaught_exceptions() == 0) {
      try {
        lowerer_.EmitLoadStack128(QRegFor(reg_idx_), save_offset_);
      } catch (...) {
        lowerer_.dtor_emit_error_ = true;
      }
    }
    lowerer_.active_temp_vec_slot_mask_ &= ~(1U << static_cast<std::uint32_t>(slot_idx_));
  }
  lowerer_.active_temp_vec_mask_ &= ~(1U << reg_idx_);
}

A64LowererBase::ScopedTempVecPair::ScopedTempVecPair(A64LowererBase& lowerer,
                                                     std::uint32_t avoid_mask)
    : lowerer_(lowerer) {
  const std::uint32_t hard_avoid =
      avoid_mask | lowerer_.current_instr_avoid_vec_mask_ | lowerer_.active_temp_vec_mask_;
  const std::uint32_t effective_avoid = hard_avoid | lowerer_.promoted_avoid_vec_mask_;
  const std::uint32_t unused = ~lowerer_.used_vec_mask_;
  for (std::int32_t idx = 30; idx >= 0; --idx) {
    const std::uint32_t pair_mask = (3U << static_cast<std::uint32_t>(idx));
    if ((unused & pair_mask) == pair_mask && (effective_avoid & pair_mask) == 0U) {
      first_idx_ = static_cast<std::uint32_t>(idx);
      lowerer_.active_temp_vec_mask_ |= pair_mask;
      lowerer_.ever_touched_vec_mask_ |= pair_mask;
      return;
    }
  }
  bool found = false;
  for (std::int32_t idx = 30; idx >= 0; --idx) {
    const std::uint32_t pair_mask = (3U << static_cast<std::uint32_t>(idx));
    if ((effective_avoid & pair_mask) == 0U) {
      first_idx_ = static_cast<std::uint32_t>(idx);
      found = true;
      break;
    }
  }
  if (!found) {
    for (std::int32_t idx = 30; idx >= 0; --idx) {
      const std::uint32_t pair_mask = (3U << static_cast<std::uint32_t>(idx));
      if ((hard_avoid & pair_mask) == 0U) {
        first_idx_ = static_cast<std::uint32_t>(idx);
        found = true;
        break;
      }
    }
  }
  assert(found && "No available consecutive NEON register pair for ScopedTempVecPair");
  lowerer_.active_temp_vec_mask_ |= (3U << first_idx_);

  constexpr std::uint32_t k_all_slots = (1U << A64LowererBase::temp_vec_slot_count) - 1U;
  const std::uint32_t free_slots0 = k_all_slots & ~lowerer_.active_temp_vec_slot_mask_;
  assert(free_slots0 != 0U && "Exhausted ScopedTempVec emergency stack slot 0 for pair");
  slot0_ = static_cast<std::int32_t>(std::countr_zero(free_slots0));
  lowerer_.active_temp_vec_slot_mask_ |= (1U << static_cast<std::uint32_t>(slot0_));

  const std::uint32_t free_slots1 = k_all_slots & ~lowerer_.active_temp_vec_slot_mask_;
  assert(free_slots1 != 0U && "Exhausted ScopedTempVec emergency stack slot 1 for pair");
  slot1_ = static_cast<std::int32_t>(std::countr_zero(free_slots1));
  lowerer_.active_temp_vec_slot_mask_ |= (1U << static_cast<std::uint32_t>(slot1_));

  save_off0_ = lowerer_.temp_vec_base_offset_ + (slot0_ * 16);
  save_off1_ = lowerer_.temp_vec_base_offset_ + (slot1_ * 16);
  lowerer_.EmitStoreStack128(QRegFor(first_idx_), save_off0_);
  lowerer_.EmitStoreStack128(QRegFor(first_idx_ + 1U), save_off1_);
}

A64LowererBase::ScopedTempVecPair::~ScopedTempVecPair() {
  if (save_off0_ >= 0) {
    if (std::uncaught_exceptions() == 0) {
      try {
        lowerer_.EmitLoadStack128(QRegFor(first_idx_), save_off0_);
      } catch (...) {
        lowerer_.dtor_emit_error_ = true;
      }
    }
    lowerer_.active_temp_vec_slot_mask_ &= ~(1U << static_cast<std::uint32_t>(slot0_));
  }
  if (save_off1_ >= 0) {
    if (std::uncaught_exceptions() == 0) {
      try {
        lowerer_.EmitLoadStack128(QRegFor(first_idx_ + 1U), save_off1_);
      } catch (...) {
        lowerer_.dtor_emit_error_ = true;
      }
    }
    lowerer_.active_temp_vec_slot_mask_ &= ~(1U << static_cast<std::uint32_t>(slot1_));
  }
  lowerer_.active_temp_vec_mask_ &= ~(3U << first_idx_);
}

// ============================================================================
// Live Register Save/Restore, Cold Labels & Flag Slot Helpers
// ============================================================================

void A64LowererBase::EmitSaveLiveRegs(const LiveSaveState& state) {
  std::int32_t off = helper_save_base_offset_;
  std::uint32_t g = state.gpr_mask;
  while (g != 0U) {
    const auto idx = static_cast<std::uint32_t>(std::countr_zero(g));
    g &= (g - 1U);
    EmitStoreStack64(XRegFor(idx), off);
    off += 8;
  }
  std::uint32_t v64 = state.vec64_mask;
  while (v64 != 0U) {
    const auto idx = static_cast<std::uint32_t>(std::countr_zero(v64));
    v64 &= (v64 - 1U);
    EmitStoreStack64(DRegFor(idx), off);
    off += 8;
  }
  if (state.vec128_mask != 0U) {
    off = static_cast<std::int32_t>(base::AlignUp(static_cast<std::size_t>(off), std::size_t{16}));
    std::uint32_t v128 = state.vec128_mask;
    while (v128 != 0U) {
      const auto idx = static_cast<std::uint32_t>(std::countr_zero(v128));
      v128 &= (v128 - 1U);
      EmitStoreStack128(QRegFor(idx), off);
      off += 16;
    }
  }
}

void A64LowererBase::EmitRestoreLiveRegs(const LiveSaveState& state) {
  std::int32_t off = helper_save_base_offset_;
  std::uint32_t g = state.gpr_mask;
  while (g != 0U) {
    const auto idx = static_cast<std::uint32_t>(std::countr_zero(g));
    g &= (g - 1U);
    EmitLoadStack64(XRegFor(idx), off);
    off += 8;
  }
  std::uint32_t v64 = state.vec64_mask;
  while (v64 != 0U) {
    const auto idx = static_cast<std::uint32_t>(std::countr_zero(v64));
    v64 &= (v64 - 1U);
    EmitLoadStack64(DRegFor(idx), off);
    off += 8;
  }
  if (state.vec128_mask != 0U) {
    off = static_cast<std::int32_t>(base::AlignUp(static_cast<std::size_t>(off), std::size_t{16}));
    std::uint32_t v128 = state.vec128_mask;
    while (v128 != 0U) {
      const auto idx = static_cast<std::uint32_t>(std::countr_zero(v128));
      v128 &= (v128 - 1U);
      EmitLoadStack128(QRegFor(idx), off);
      off += 16;
    }
  }
}

std::int32_t A64LowererBase::ComputeLiveSaveBytes(const LiveSaveState& state) noexcept {
  std::size_t off =
      static_cast<std::size_t>(CountBits(state.gpr_mask) + CountBits(state.vec64_mask)) * 8U;
  if (state.vec128_mask != 0U) {
    off = base::AlignUp(off, std::size_t{16}) +
          static_cast<std::size_t>(CountBits(state.vec128_mask)) * 16U;
  }
  return static_cast<std::int32_t>(base::AlignUp(off, std::size_t{16}));
}

void A64LowererBase::EmitPushLiveRegs(const LiveSaveState& state) {
  const std::int32_t save_bytes = ComputeLiveSaveBytes(state);
  if (save_bytes <= 0) {
    return;
  }
  EmitSubImmSafe(cg_->sp, cg_->sp, static_cast<std::int64_t>(save_bytes));
  std::int32_t off = 0;
  std::uint32_t g = state.gpr_mask;
  while (g != 0U) {
    const auto idx = static_cast<std::uint32_t>(std::countr_zero(g));
    g &= (g - 1U);
    EmitStoreStack64(XRegFor(idx), off);
    off += 8;
  }
  std::uint32_t v64 = state.vec64_mask;
  while (v64 != 0U) {
    const auto idx = static_cast<std::uint32_t>(std::countr_zero(v64));
    v64 &= (v64 - 1U);
    EmitStoreStack64(DRegFor(idx), off);
    off += 8;
  }
  if (state.vec128_mask != 0U) {
    off = static_cast<std::int32_t>(base::AlignUp(static_cast<std::size_t>(off), std::size_t{16}));
    std::uint32_t v128 = state.vec128_mask;
    while (v128 != 0U) {
      const auto idx = static_cast<std::uint32_t>(std::countr_zero(v128));
      v128 &= (v128 - 1U);
      EmitStoreStack128(QRegFor(idx), off);
      off += 16;
    }
  }
}

void A64LowererBase::EmitPopLiveRegs(const LiveSaveState& state) {
  const std::int32_t save_bytes = ComputeLiveSaveBytes(state);
  if (save_bytes <= 0) {
    return;
  }
  std::int32_t off = 0;
  std::uint32_t g = state.gpr_mask;
  while (g != 0U) {
    const auto idx = static_cast<std::uint32_t>(std::countr_zero(g));
    g &= (g - 1U);
    EmitLoadStack64(XRegFor(idx), off);
    off += 8;
  }
  std::uint32_t v64 = state.vec64_mask;
  while (v64 != 0U) {
    const auto idx = static_cast<std::uint32_t>(std::countr_zero(v64));
    v64 &= (v64 - 1U);
    EmitLoadStack64(DRegFor(idx), off);
    off += 8;
  }
  if (state.vec128_mask != 0U) {
    off = static_cast<std::int32_t>(base::AlignUp(static_cast<std::size_t>(off), std::size_t{16}));
    std::uint32_t v128 = state.vec128_mask;
    while (v128 != 0U) {
      const auto idx = static_cast<std::uint32_t>(std::countr_zero(v128));
      v128 &= (v128 - 1U);
      EmitLoadStack128(QRegFor(idx), off);
      off += 16;
    }
  }
  EmitAddImmSafe(cg_->sp, cg_->sp, static_cast<std::int64_t>(save_bytes));
}

void A64LowererBase::ResetFastLabels(std::size_t prealloc_labels, std::size_t reserve_labels,
                                     std::size_t reserve_branches) {
  if (fast_label_word_offsets_.capacity() < reserve_labels) {
    fast_label_word_offsets_.reserve(reserve_labels);
  }
  if (fast_label_patch_heads_.capacity() < reserve_labels) {
    fast_label_patch_heads_.reserve(reserve_labels);
  }
  if (pending_fast_branches_.capacity() < reserve_branches) {
    pending_fast_branches_.reserve(reserve_branches);
  }
  fast_label_word_offsets_.assign(prealloc_labels, k_invalid_fast_label);
  fast_label_patch_heads_.assign(prealloc_labels, k_invalid_fast_label);
  pending_fast_branches_.clear();
  unresolved_fast_branch_count_ = 0U;
}

A64LowererBase::FastLabelId A64LowererBase::AllocFastLabel() {
  const auto id = static_cast<FastLabelId>(fast_label_word_offsets_.size());
  fast_label_word_offsets_.push_back(k_invalid_fast_label);
  fast_label_patch_heads_.push_back(k_invalid_fast_label);
  return id;
}

std::uint32_t A64LowererBase::EncodeFastBranchWord(std::uint32_t base_encoding, FastBranchKind kind,
                                                   std::int64_t diff_words) {
  switch (kind) {
    case FastBranchKind::kB: {
      constexpr std::int64_t k_min = -static_cast<std::int64_t>(1ULL << 25U);
      constexpr auto k_max = static_cast<std::int64_t>((1ULL << 25U) - 1ULL);
      if (diff_words < k_min || diff_words > k_max) {
        throw Xbyak_aarch64::Error(Xbyak_aarch64::ERR_LABEL_IS_TOO_FAR);
      }
      return base_encoding | (static_cast<std::uint32_t>(diff_words) & 0x03FFFFFFU);
    }
    case FastBranchKind::kBCond:
    case FastBranchKind::kCbz: {
      constexpr std::int64_t k_min = -static_cast<std::int64_t>(1ULL << 18U);
      constexpr auto k_max = static_cast<std::int64_t>((1ULL << 18U) - 1ULL);
      if (diff_words < k_min || diff_words > k_max) {
        throw Xbyak_aarch64::Error(Xbyak_aarch64::ERR_LABEL_IS_TOO_FAR);
      }
      return base_encoding | ((static_cast<std::uint32_t>(diff_words) & 0x7FFFFU) << 5U);
    }
    case FastBranchKind::kTbz: {
      constexpr std::int64_t k_min = -static_cast<std::int64_t>(1ULL << 13U);
      constexpr auto k_max = static_cast<std::int64_t>((1ULL << 13U) - 1ULL);
      if (diff_words < k_min || diff_words > k_max) {
        throw Xbyak_aarch64::Error(Xbyak_aarch64::ERR_LABEL_IS_TOO_FAR);
      }
      return base_encoding | ((static_cast<std::uint32_t>(diff_words) & 0x3FFFU) << 5U);
    }
  }
  throw Xbyak_aarch64::Error(Xbyak_aarch64::ERR_INTERNAL);
}

void A64LowererBase::EmitFastBranch(std::uint32_t base_encoding, FastBranchKind kind,
                                    FastLabelId target) {
  assert(target < fast_label_word_offsets_.size());
  const auto cur_word = static_cast<std::uint32_t>(cg_->getSize() / sizeof(std::uint32_t));
  const std::uint32_t target_word = fast_label_word_offsets_[target];
  if (target_word != k_invalid_fast_label) {
    const std::int64_t diff_words =
        static_cast<std::int64_t>(target_word) - static_cast<std::int64_t>(cur_word);
    cg_->dd(EncodeFastBranchWord(base_encoding, kind, diff_words));
    return;
  }
  cg_->dd(base_encoding);
  const auto patch_idx = static_cast<std::uint32_t>(pending_fast_branches_.size());
  pending_fast_branches_.push_back(PendingFastBranch{
      .branch_word = cur_word,
      .base_encoding = base_encoding,
      .next_patch = fast_label_patch_heads_[target],
      .kind = kind,
  });
  fast_label_patch_heads_[target] = patch_idx;
  ++unresolved_fast_branch_count_;
}

void A64LowererBase::BindFastLabel(FastLabelId label) {
  assert(label < fast_label_word_offsets_.size());
  if (fast_label_word_offsets_[label] != k_invalid_fast_label) {
    throw Xbyak_aarch64::Error(Xbyak_aarch64::ERR_LABEL_IS_REDEFINED);
  }
  const auto target_word = static_cast<std::uint32_t>(cg_->getSize() / sizeof(std::uint32_t));
  fast_label_word_offsets_[label] = target_word;

  std::uint32_t idx = fast_label_patch_heads_[label];
  fast_label_patch_heads_[label] = k_invalid_fast_label;
  while (idx != k_invalid_fast_label) {
    const PendingFastBranch& pb = pending_fast_branches_[idx];
    const std::int64_t diff_words =
        static_cast<std::int64_t>(target_word) - static_cast<std::int64_t>(pb.branch_word);
    cg_->rewrite(pb.branch_word, EncodeFastBranchWord(pb.base_encoding, pb.kind, diff_words));
    --unresolved_fast_branch_count_;
    idx = pb.next_patch;
  }
}

void A64LowererBase::EmitFastB(FastLabelId target) {
  EmitFastBranch(0x14000000U, FastBranchKind::kB, target);
}

void A64LowererBase::EmitFastBCond(Cond cond, FastLabelId target) {
  const std::uint32_t base = 0x54000000U | (static_cast<std::uint32_t>(cond) & 0xFU);
  EmitFastBranch(base, FastBranchKind::kBCond, target);
}

void A64LowererBase::EmitFastCbz(const XReg& reg, FastLabelId target) {
  const std::uint32_t base = 0xB4000000U | (reg.getIdx() & 0x1FU);
  EmitFastBranch(base, FastBranchKind::kCbz, target);
}

void A64LowererBase::EmitFastCbnz(const XReg& reg, FastLabelId target) {
  const std::uint32_t base = 0xB5000000U | (reg.getIdx() & 0x1FU);
  EmitFastBranch(base, FastBranchKind::kCbz, target);
}

void A64LowererBase::EmitFastCbz(const WReg& reg, FastLabelId target) {
  const std::uint32_t base = 0x34000000U | (reg.getIdx() & 0x1FU);
  EmitFastBranch(base, FastBranchKind::kCbz, target);
}

void A64LowererBase::EmitFastCbnz(const WReg& reg, FastLabelId target) {
  const std::uint32_t base = 0x35000000U | (reg.getIdx() & 0x1FU);
  EmitFastBranch(base, FastBranchKind::kCbz, target);
}

void A64LowererBase::EmitFastTbz(const XReg& reg, std::uint32_t bit, FastLabelId target) {
  assert(bit < 64U);
  const std::uint32_t base =
      (((bit >> 5U) & 1U) << 31U) | 0x36000000U | ((bit & 0x1FU) << 19U) | (reg.getIdx() & 0x1FU);
  EmitFastBranch(base, FastBranchKind::kTbz, target);
}

void A64LowererBase::EmitFastTbnz(const XReg& reg, std::uint32_t bit, FastLabelId target) {
  assert(bit < 64U);
  const std::uint32_t base =
      (((bit >> 5U) & 1U) << 31U) | 0x37000000U | ((bit & 0x1FU) << 19U) | (reg.getIdx() & 0x1FU);
  EmitFastBranch(base, FastBranchKind::kTbz, target);
}

void A64LowererBase::EmitFastTbz(const WReg& reg, std::uint32_t bit, FastLabelId target) {
  assert(bit < 32U);
  const std::uint32_t base = 0x36000000U | ((bit & 0x1FU) << 19U) | (reg.getIdx() & 0x1FU);
  EmitFastBranch(base, FastBranchKind::kTbz, target);
}

void A64LowererBase::EmitFastTbnz(const WReg& reg, std::uint32_t bit, FastLabelId target) {
  assert(bit < 32U);
  const std::uint32_t base = 0x37000000U | ((bit & 0x1FU) << 19U) | (reg.getIdx() & 0x1FU);
  EmitFastBranch(base, FastBranchKind::kTbz, target);
}

void A64LowererBase::EmitCondBranch(Cond cond, FastLabelId target) {
  if (!use_long_branches_) {
    EmitFastBCond(cond, target);
    return;
  }
  const auto inv = static_cast<Cond>(static_cast<std::uint32_t>(cond) ^ 1U);
  cg_->b(inv, 8);
  EmitFastB(target);
}

void A64LowererBase::EmitCbzBranch(const XReg& reg, FastLabelId target) {
  if (!use_long_branches_) {
    EmitFastCbz(reg, target);
    return;
  }
  cg_->cbnz(reg, 8);
  EmitFastB(target);
}

bool A64LowererBase::HasFlagConsumer(const hir::HIRValue* val,
                                     hir::Opcode consumer_op) const noexcept {
  if (val == nullptr) {
    return false;
  }
  for (const hir::Use* u = val->use_head; u != nullptr; u = u->next) {
    if (u->instr != nullptr && u->instr->opcode == consumer_op) {
      return true;
    }
  }
  return false;
}

void A64LowererBase::StoreFlagSlot(const hir::HIRValue* producer, const WReg& flag_reg) {
  const auto it = flag_slots_.find(producer);
  if (it != flag_slots_.end()) {
    EmitStoreStack64(XRegFor(flag_reg.getIdx()), it->second);
  }
}

void A64LowererBase::LoadFlagSlot(const hir::HIRValue* producer, const WReg& dst_reg) {
  const auto it = flag_slots_.find(producer);
  if (it != flag_slots_.end()) {
    EmitLoadStack64(XRegFor(dst_reg.getIdx()), it->second);
  } else {
    cg_->movz(dst_reg, 0U);
  }
}

A64LowererBase::FastLabelId A64LowererBase::FastLabelForBlock(const hir::HIRBlock* block) const {
  if (block_ordinals_dense_) {
    assert(block != nullptr && block->ordinal < module_block_count_);
    return block->ordinal;
  }
  return block_fast_labels_.at(block);
}

A64LowererBase::FastLabelId A64LowererBase::TargetLabelForCondBranch(
    const hir::HIRInstr* branch_instr, const hir::HIRBlock* dst_block) const {
  if (module_has_vmx_fp_ && !fpcr_plan_.redirect_cond_branches_to_vmx_stub.empty() &&
      fpcr_plan_.redirect_cond_branches_to_vmx_stub.contains(branch_instr)) {
    return vmx_entry_stub_fast_labels_.at(dst_block);
  }
  return FastLabelForBlock(dst_block);
}

// ============================================================================
// Shared Optimization Pattern & Compare Classification Helpers
// ============================================================================

bool A64LowererBase::IsGuaranteedSinglePageAccess(const hir::HIRValue* ea_val,
                                                  std::uint32_t access_bytes) noexcept {
  if (access_bytes <= 1U) {
    return true;
  }
  if (ea_val == nullptr) {
    return false;
  }
  if (ea_val->IsConstant() && hir::IsIntegerType(ea_val->type)) {
    const auto addr32 = static_cast<std::uint32_t>(ea_val->ConstantMaskedUint64());
    return ((addr32 & 0xFFFU) + access_bytes) <= 4096U;
  }
  if (access_bytes > 4096U || !std::has_single_bit(access_bytes)) {
    return false;
  }
  return IsKnownPowerOfTwoAligned(ea_val, access_bytes, 0U);
}

A64LowererBase::SelectMinMaxMatch A64LowererBase::MatchSelectMinMax(
    const hir::HIRInstr* select_instr) noexcept {
  if (select_instr == nullptr || select_instr->opcode != hir::Opcode::kSelect ||
      select_instr->dest == nullptr || !hir::IsIntegerType(select_instr->dest->type)) {
    return {};
  }
  const hir::HIRValue* cond = select_instr->src1.value;
  const hir::HIRValue* tval = select_instr->src2.value;
  const hir::HIRValue* fval = select_instr->src3.value;
  if (cond == nullptr || cond->def == nullptr || tval == nullptr || fval == nullptr) {
    return {};
  }
  const hir::HIRInstr* cmp = cond->def;
  const hir::HIRValue* lhs = cmp->src1.value;
  const hir::HIRValue* rhs = cmp->src2.value;
  const hir::TypeName dst_ty = select_instr->dest->type;
  if (lhs == nullptr || rhs == nullptr || lhs->type != dst_ty || rhs->type != dst_ty ||
      tval->type != dst_ty || fval->type != dst_ty) {
    return {};
  }

  const bool direct = SameIntHirValue(tval, lhs) && SameIntHirValue(fval, rhs);
  const bool swapped = !direct && SameIntHirValue(tval, rhs) && SameIntHirValue(fval, lhs);
  if (!direct && !swapped) {
    return {};
  }

  SelectMinMaxKind kind = SelectMinMaxKind::kNone;
  switch (cmp->opcode) {
    case hir::Opcode::kCompareSlt:
    case hir::Opcode::kCompareSle:
      kind = direct ? SelectMinMaxKind::kSmin : SelectMinMaxKind::kSmax;
      break;
    case hir::Opcode::kCompareSgt:
    case hir::Opcode::kCompareSge:
      kind = direct ? SelectMinMaxKind::kSmax : SelectMinMaxKind::kSmin;
      break;
    case hir::Opcode::kCompareUlt:
    case hir::Opcode::kCompareUle:
      kind = direct ? SelectMinMaxKind::kUmin : SelectMinMaxKind::kUmax;
      break;
    case hir::Opcode::kCompareUgt:
    case hir::Opcode::kCompareUge:
      kind = direct ? SelectMinMaxKind::kUmax : SelectMinMaxKind::kUmin;
      break;
    default:
      return {};
  }
  return SelectMinMaxMatch{.kind = kind, .cmp_instr = cmp};
}

bool A64LowererBase::IsIntCompareOpcode(hir::Opcode op) noexcept {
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

hir::Opcode A64LowererBase::InvertIntCompare(hir::Opcode op) noexcept {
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

Cond A64LowererBase::CompareOpcodeToCond(hir::Opcode op) noexcept {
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

bool A64LowererBase::IsSignedCompare(hir::Opcode op) noexcept {
  return op == hir::Opcode::kCompareSlt || op == hir::Opcode::kCompareSle ||
         op == hir::Opcode::kCompareSgt || op == hir::Opcode::kCompareSge;
}

// ============================================================================
// Shared Frame Prologue & Zero-Scratch Teardown (C-2, C-13)
// ============================================================================

void A64LowererBase::EmitPrologueFrame(bool use_load_stack_probe) {
  EmitBtiJc();

  if (frame_size_ <= 504) {
    cg_->stp(cg_->x29, cg_->x30, pre_ptr(cg_->sp, -frame_size_));
  } else if (frame_size_ < 16384) {
    EmitSubImmSafe(cg_->sp, cg_->sp, static_cast<std::int64_t>(frame_size_));
    cg_->stp(cg_->x29, cg_->x30, ptr(cg_->sp));
  } else {
    // Darwin ARM64 16 KiB stack guard probe (C-13): step sp down one 16 KiB host page at a time
    // and touch [sp] so large frames never leap over the thread's stack guard page.
    constexpr std::int32_t k_darwin_page = 16384;
    const std::int32_t full_pages = frame_size_ / k_darwin_page;
    const std::int32_t rem = frame_size_ % k_darwin_page;
    auto emit_probe_touch = [&]() {
      if (use_load_stack_probe) {
        cg_->ldr(cg_->xzr, ptr(cg_->sp));
      } else {
        cg_->str(cg_->xzr, ptr(cg_->sp));
      }
    };
    if (full_pages <= 4) {
      for (std::int32_t p = 0; p < full_pages; ++p) {
        cg_->sub(cg_->sp, cg_->sp, 4U, 12U);  // sub sp, sp, #16384
        emit_probe_touch();
      }
    } else {
      Label probe_loop;
      EmitLoadImm32(cg_->w16, static_cast<std::uint32_t>(full_pages));
      cg_->L(probe_loop);
      cg_->sub(cg_->sp, cg_->sp, 4U, 12U);  // sub sp, sp, #16384
      emit_probe_touch();
      cg_->subs(cg_->w16, cg_->w16, 1U);
      cg_->b(NE, probe_loop);
    }
    if (rem > 0) {
      EmitSubImmSafe(cg_->sp, cg_->sp, static_cast<std::int64_t>(rem));
    }
    cg_->stp(cg_->x29, cg_->x30, ptr(cg_->sp));
  }
  cg_->mov(cg_->x29, cg_->sp);

  // Save any callee-saved GPRs x24..x28 used by this function (callee_save_offset_ <= 64).
  std::int32_t off = callee_save_offset_;
  std::uint32_t mask = callee_save_gpr_mask_;
  while (mask != 0U) {
    const auto idx = static_cast<std::uint32_t>(std::countr_zero(mask));
    mask &= (mask - 1U);
    EmitStoreStack64(XRegFor(idx), off);
    off += 8;
  }
}

void A64LowererBase::EmitFrameTeardownNoScratch() {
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
  } else {
    cg_->ldp(cg_->x29, cg_->x30, ptr(cg_->sp));
    auto rem = static_cast<std::uint64_t>(frame_size_);
    while (rem >= 0x1000ULL) {
      const auto pages = static_cast<std::uint32_t>(std::min<std::uint64_t>(rem >> 12U, 0xFFFULL));
      cg_->add(cg_->sp, cg_->sp, pages, 12U);
      rem -= static_cast<std::uint64_t>(pages) << 12U;
    }
    if (rem > 0ULL) {
      cg_->add(cg_->sp, cg_->sp, static_cast<std::uint32_t>(rem));
    }
  }
}

// ============================================================================
// Lazy Scalar <-> VMX128 FPCR Mode Tracking (BUG-05 & CPU-OPT-4)
// ============================================================================

bool A64LowererBase::InstrRequiresScalarFpcr(const hir::HIRInstr* instr) noexcept {
  if (instr == nullptr) {
    return false;
  }
  const hir::Opcode op = instr->opcode;
  if (op == hir::Opcode::kRound) {
    return true;
  }
  if (op == hir::Opcode::kConvert) {
    const bool src_fp = instr->src1.value != nullptr && hir::IsFloatType(instr->src1.value->type);
    const bool dst_fp = instr->dest != nullptr && hir::IsFloatType(instr->dest->type);
    return src_fp || dst_fp;
  }
  const auto raw = static_cast<std::uint16_t>(op);
  return raw >= static_cast<std::uint16_t>(hir::Opcode::kFpAdd) &&
         raw <= static_cast<std::uint16_t>(hir::Opcode::kFpIsNan);
}

bool A64LowererBase::InstrRequiresVmxFpcr(const hir::HIRInstr* instr) noexcept {
  if (instr == nullptr) {
    return false;
  }
  switch (instr->opcode) {
    case hir::Opcode::kVecAdd:
    case hir::Opcode::kVecSub:
    case hir::Opcode::kVecMul:
    case hir::Opcode::kVecMulAdd:
    case hir::Opcode::kVecNeg:
    case hir::Opcode::kVecAbs:
    case hir::Opcode::kVecMin:
    case hir::Opcode::kVecMax:
    case hir::Opcode::kVecCompareEq:
    case hir::Opcode::kVecCompareGt:
    case hir::Opcode::kVecCompareGe: {
      const hir::VecLaneType lane = hir::UnpackVecLaneType(instr->flags);
      return lane == hir::VecLaneType::kFloat32 || lane == hir::VecLaneType::kFloat64;
    }
    case hir::Opcode::kVecDotProduct3:
    case hir::Opcode::kVecDotProduct4:
    case hir::Opcode::kVecFloor:
    case hir::Opcode::kVecCeil:
    case hir::Opcode::kVecTrunc:
    case hir::Opcode::kVecRound:
    case hir::Opcode::kVecRecip:
    case hir::Opcode::kVecRsqrt:
    case hir::Opcode::kVecConvertI2F:
    case hir::Opcode::kVecConvertF2I:
      return true;
    case hir::Opcode::kVecPack:
    case hir::Opcode::kVecUnpack: {
      const auto pack_type = static_cast<hir::PackType>(instr->flags & 0xFFU);
      return pack_type == hir::PackType::kFloat16_2 || pack_type == hir::PackType::kFloat16_4;
    }
    default:
      return false;
  }
}

bool A64LowererBase::InstrUsesVmxFpcrSync(const hir::HIRInstr* instr) noexcept {
  if (instr == nullptr) {
    return false;
  }
  if (InstrRequiresVmxFpcr(instr)) {
    return true;
  }
  return instr->opcode == hir::Opcode::kCallExtern &&
         instr->src1.offset == ppc::ppc_internal_sync_vscr_extern_id;
}

void A64LowererBase::EmitSyncScalarFpcr() {
  CodeGenerator& cg = *cg_;

  EmitMrsFpcr(cg.x16);
  cg.ldr(cg.w17, ptr(cg.x19, static_cast<std::uint32_t>(ppc::OffsetOfFpscr())));
  EmitTstImmSafe(cg.w17, 7U);
  const std::size_t br_non_default = cg.getSize() / sizeof(std::uint32_t);
  cg.dd(0U);

  EmitAndImmSafe(cg.x17, cg.x16, ~0x03C00000ULL);
  EmitAndImmSafe(cg.x17, cg.x17, ~0x00000003ULL);
  EmitOrrImmSafe(cg.x17, cg.x17, 0x02000000ULL);
  const std::size_t br_apply = cg.getSize() / sizeof(std::uint32_t);
  cg.dd(0U);

  const std::size_t non_default_pos = cg.getSize() / sizeof(std::uint32_t);
  cg.rewrite(br_non_default,
             0x54000000U |
                 ((static_cast<std::uint32_t>(non_default_pos - br_non_default) & 0x7FFFFU) << 5U) |
                 static_cast<std::uint32_t>(NE));

  cg.eor(cg.w16, cg.w17, cg.w17, LSR, 1U);
  EmitAndImmSafe(cg.w16, cg.w16, 1U);
  cg.bfi(cg.w16, cg.w17, 1U, 1U);
  cg.lsr(cg.w17, cg.w17, 2U);
  cg.bfi(cg.w16, cg.w17, 2U, 1U);
  cg.lsl(cg.x16, cg.x16, 22U);
  EmitOrrImmSafe(cg.x16, cg.x16, 0x02000000ULL);

  EmitMrsFpcr(cg.x17);
  EmitAndImmSafe(cg.x17, cg.x17, ~0x03C00000ULL);
  EmitAndImmSafe(cg.x17, cg.x17, ~0x00000003ULL);
  cg.orr(cg.x17, cg.x17, cg.x16);
  EmitMrsFpcr(cg.x16);

  const std::size_t apply_pos = cg.getSize() / sizeof(std::uint32_t);
  cg.rewrite(br_apply,
             0x14000000U | (static_cast<std::uint32_t>(apply_pos - br_apply) & 0x03FFFFFFU));

  cg.cmp(cg.x16, cg.x17);
  cg.b(EQ, 8);
  EmitMsrFpcr(cg.x17);
}

void A64LowererBase::EmitSyncVmxFpcr() {
  CodeGenerator& cg = *cg_;

  EmitMrsFpcr(cg.x16);
  cg.ldr(cg.w17, ptr(cg.x19, static_cast<std::uint32_t>(ppc::OffsetOfVscr())));
  const std::size_t br_java = cg.getSize() / sizeof(std::uint32_t);
  cg.dd(0U);

  EmitAndImmSafe(cg.x17, cg.x16, ~0x03C00000ULL);
  EmitOrrImmSafe(cg.x17, cg.x17, 0x03000000ULL);
  if (features_.feat_afp) {
    EmitOrrImmSafe(cg.x17, cg.x17, 0x00000003ULL);
  } else {
    EmitAndImmSafe(cg.x17, cg.x17, ~0x00000003ULL);
  }
  const std::size_t br_apply = cg.getSize() / sizeof(std::uint32_t);
  cg.dd(0U);

  const std::size_t java_pos = cg.getSize() / sizeof(std::uint32_t);
  // TBZ w17, #16, +(java_pos - br_java) words (imm14 in [18:5], b5=0, op=0, b40=16, rt=17).
  cg.rewrite(br_java, 0x36800000U |
                          ((static_cast<std::uint32_t>(java_pos - br_java) & 0x3FFFU) << 5U) | 17U);

  EmitAndImmSafe(cg.x17, cg.x16, ~0x03C00000ULL);
  EmitAndImmSafe(cg.x17, cg.x17, ~0x00000003ULL);
  EmitOrrImmSafe(cg.x17, cg.x17, 0x02000000ULL);

  const std::size_t apply_pos = cg.getSize() / sizeof(std::uint32_t);
  cg.rewrite(br_apply,
             0x14000000U | (static_cast<std::uint32_t>(apply_pos - br_apply) & 0x03FFFFFFU));

  cg.cmp(cg.x16, cg.x17);
  cg.b(EQ, 8);
  EmitMsrFpcr(cg.x17);
}

void A64LowererBase::EnsureFpcrMode(FpcrMode required) {
  if (required == FpcrMode::kUnknown || fpcr_mode_ == required) {
    return;
  }
  if (required == FpcrMode::kScalar) {
    EmitSyncScalarFpcr();
  } else {
    EmitSyncVmxFpcr();
  }
  fpcr_mode_ = required;
}

void A64LowererBase::OnContextStoreFpcrCheck(std::int64_t offset) noexcept {
  // All PPC control-bit mutators (mtfsfi/mtfsf/mtfsb0/mtfsb1/mtvscr) emit an explicit inline
  // ppc_internal_sync_{fpcr,vscr}_extern_id barrier immediately after StoreContext. Status-only
  // writes (fcmpu/fcmpo FPCC, mcrfs clear, VSCR.SAT latch) never alter RN/NI/NJ control bits, so
  // keep fpcr_mode_ intact to avoid spurious MRS/MSR FPCR syncs in hot mixed FP/VMX loops.
  (void)offset;
}

FpcrMode A64LowererBase::StepInstrFpcrMode(const hir::HIRInstr* instr, FpcrMode cur_mode) noexcept {
  if (instr == nullptr) {
    return cur_mode;
  }
  if (InstrRequiresScalarFpcr(instr)) {
    return FpcrMode::kScalar;
  }
  if (InstrRequiresVmxFpcr(instr)) {
    return FpcrMode::kVmx;
  }

  switch (instr->opcode) {
    case hir::Opcode::kVecShiftLeft:
    case hir::Opcode::kVecShiftRight:
    case hir::Opcode::kVecShiftArithRight:
    case hir::Opcode::kLoadClock:
      return cur_mode;
    case hir::Opcode::kVecLog2:
    case hir::Opcode::kVecExp2:
    case hir::Opcode::kLoadAcquireReserve:
    case hir::Opcode::kStoreReleaseConditional:
    case hir::Opcode::kCall:
    case hir::Opcode::kCallIndirect:
    case hir::Opcode::kReturn:
    case hir::Opcode::kTrap:
    case hir::Opcode::kDebugBreak:
      return FpcrMode::kScalar;
    case hir::Opcode::kLocalUnwindTarget:
    case hir::Opcode::kLocalUnwindDispatch:
      return FpcrMode::kUnknown;
    case hir::Opcode::kVecPack:
    case hir::Opcode::kVecUnpack: {
      const auto pack_type = static_cast<hir::PackType>(instr->flags & 0xFFU);
      if (pack_type == hir::PackType::kFloat16_2 || pack_type == hir::PackType::kFloat16_4) {
        return FpcrMode::kVmx;
      }
      return cur_mode;
    }
    case hir::Opcode::kCallExtern:
      if (instr->src1.offset == ppc::ppc_internal_sync_vscr_extern_id) {
        return FpcrMode::kVmx;
      }
      if (instr->src1.offset == ppc::ppc_internal_fold_vscr_sat_extern_id) {
        return cur_mode;
      }
      return FpcrMode::kScalar;
    case hir::Opcode::kStoreContext: {
      // Status-only FPSCR/VSCR stores (FPCC / VSCR.SAT / mcrfs) preserve active FPCR mode;
      // control-bit mutators (mtfs*/mtvscr) always emit ppc_internal_sync_{fpcr,vscr}_extern_id.
      return cur_mode;
    }
    default:
      return cur_mode;
  }
}

ModuleFpcrPlan A64LowererBase::ComputeModuleFpcrPlan(const hir::HIRModule& module) {
  ModuleFpcrPlan plan{};
  if (module.EntryBlock() == nullptr) {
    return plan;
  }

  constexpr std::uint32_t k_invalid_idx = 0xFFFFFFFFU;
  std::vector<const hir::HIRBlock*> blocks;
  blocks.reserve(module.BlockCount());
  bool ordinals_dense = true;
  for (const hir::HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
    const auto idx = static_cast<std::uint32_t>(blocks.size());
    if (b->ordinal != idx) {
      ordinals_dense = false;
    }
    blocks.push_back(b);
  }
  const auto num_blocks = static_cast<std::uint32_t>(blocks.size());

  std::unordered_map<const hir::HIRBlock*, std::uint32_t> block_to_idx;
  if (!ordinals_dense) {
    block_to_idx.reserve(num_blocks);
    for (std::uint32_t u = 0U; u < num_blocks; ++u) {
      block_to_idx.emplace(blocks[u], u);
    }
  }

  auto find_block_idx = [&](const hir::HIRBlock* b) noexcept -> std::uint32_t {
    if (b == nullptr) {
      return k_invalid_idx;
    }
    if (ordinals_dense) {
      return (b->ordinal < num_blocks && blocks[b->ordinal] == b) ? b->ordinal : k_invalid_idx;
    }
    const auto it = block_to_idx.find(b);
    return (it != block_to_idx.end()) ? it->second : k_invalid_idx;
  };

  // O(1) dominance queries via HIRBlock Euler-tour [dom_tin, dom_tout] (computed in O(B) locally
  // only when cfg_valid is set on a synthetic CFG whose dom_tout was not populated by CFA).
  const bool cfg_valid = module.IsCfgValid();
  const bool use_hir_dom_tour = cfg_valid && blocks[0U]->dom_tout != 0U;
  std::vector<std::uint32_t> local_dom_tin;
  std::vector<std::uint32_t> local_dom_tout;
  if (cfg_valid && !use_hir_dom_tour) {
    local_dom_tin.assign(num_blocks, 0U);
    local_dom_tout.assign(num_blocks, 0U);
    std::vector<std::uint32_t> first_child(num_blocks, k_invalid_idx);
    std::vector<std::uint32_t> next_sibling(num_blocks, k_invalid_idx);
    std::vector<std::uint8_t> is_root(num_blocks, 0U);

    for (std::uint32_t u = 0U; u < num_blocks; ++u) {
      const hir::HIRBlock* idom_blk = blocks[u]->idom;
      if (idom_blk == nullptr || idom_blk == blocks[u]) {
        is_root[u] = 1U;
      } else {
        const std::uint32_t parent = find_block_idx(idom_blk);
        if (parent != k_invalid_idx && parent != u) {
          next_sibling[u] = first_child[parent];
          first_child[parent] = u;
        } else {
          is_root[u] = 1U;
        }
      }
    }

    struct DomDfsFrame {
      std::uint32_t node = 0U;
      std::uint32_t next_child = k_invalid_idx;
    };
    std::vector<DomDfsFrame> dom_stack;
    dom_stack.reserve(num_blocks);
    std::uint32_t timer = 0U;
    for (std::uint32_t root = 0U; root < num_blocks; ++root) {
      if (is_root[root] == 0U || local_dom_tout[root] != 0U) {
        continue;
      }
      local_dom_tin[root] = ++timer;
      dom_stack.push_back(DomDfsFrame{.node = root, .next_child = first_child[root]});
      while (!dom_stack.empty()) {
        auto& frame = dom_stack.back();
        if (frame.next_child != k_invalid_idx) {
          const std::uint32_t child = frame.next_child;
          frame.next_child = next_sibling[child];
          if (local_dom_tin[child] == 0U) {
            local_dom_tin[child] = ++timer;
            dom_stack.push_back(DomDfsFrame{.node = child, .next_child = first_child[child]});
          }
        } else {
          local_dom_tout[frame.node] = timer;
          dom_stack.pop_back();
        }
      }
    }
  }

  auto dominates_idx = [&](std::uint32_t dom_idx, std::uint32_t node_idx) noexcept -> bool {
    if (dom_idx == node_idx) {
      return true;
    }
    if (use_hir_dom_tour) {
      const hir::HIRBlock* d = blocks[dom_idx];
      const hir::HIRBlock* n = blocks[node_idx];
      return d->dom_tout != 0U && n->dom_tout != 0U && d->dom_tin <= n->dom_tin &&
             n->dom_tout <= d->dom_tout;
    }
    return local_dom_tout[dom_idx] != 0U && local_dom_tout[node_idx] != 0U &&
           local_dom_tin[dom_idx] <= local_dom_tin[node_idx] &&
           local_dom_tout[node_idx] <= local_dom_tout[dom_idx];
  };

  auto is_uncond_stop = [](const hir::HIRInstr* instr) noexcept -> bool {
    switch (instr->opcode) {
      case hir::Opcode::kBranch:
      case hir::Opcode::kReturn:
      case hir::Opcode::kLocalUnwindDispatch:
      case hir::Opcode::kTrap:
        return true;
      case hir::Opcode::kCall:
      case hir::Opcode::kCallIndirect:
      case hir::Opcode::kCallExtern: {
        const auto flags = static_cast<hir::CallFlags>(instr->flags);
        return hir::HasCallFlag(flags, hir::CallFlags::kTail) ||
               hir::HasCallFlag(flags, hir::CallFlags::kNoReturn);
      }
      default:
        return false;
    }
  };

  // Compact CSR outgoing edge descriptor with precomputed 3-state FPCR transfer outputs so every
  // HIRInstr in the module is scanned EXACTLY ONCE across loop check, dataflow, and edge passes.
  struct OutSite {
    std::uint32_t dst_idx = 0U;
    std::uint8_t mode_from_scalar : 2 = 0U;
    std::uint8_t mode_from_vmx : 2 = 0U;
    std::uint8_t mode_from_unknown : 2 = 0U;
    std::uint8_t is_conditional : 1 = 0U;
    std::uint8_t vmx_pure_from_vmx : 1 = 0U;
    const hir::HIRInstr* branch_instr = nullptr;

    [[nodiscard]] FpcrMode OutModeFor(FpcrMode entry_mode) const noexcept {
      if (entry_mode == FpcrMode::kScalar) {
        return static_cast<FpcrMode>(mode_from_scalar);
      }
      if (entry_mode == FpcrMode::kVmx) {
        return static_cast<FpcrMode>(mode_from_vmx);
      }
      return static_cast<FpcrMode>(mode_from_unknown);
    }
  };

  struct BackEdgeRecord {
    std::uint32_t src_idx = 0U;
    std::uint32_t hdr_idx = 0U;
    std::uint8_t vmx_pure_from_vmx = 0U;
  };

  std::vector<std::uint32_t> out_site_begin(num_blocks + 1U, 0U);
  std::vector<OutSite> flat_out_sites;
  flat_out_sites.reserve(static_cast<std::size_t>(num_blocks) * 2U);
  std::vector<std::uint32_t> in_pred_count(num_blocks, 0U);
  std::vector<std::uint32_t> back_edge_count(num_blocks, 0U);
  std::vector<BackEdgeRecord> raw_back_edges;
  std::vector<std::uint8_t> block_uses_vmx(num_blocks, 0U);
  std::vector<std::uint8_t> has_unwind_target(num_blocks, 0U);
  bool has_unwind_dispatch = false;

  for (std::uint32_t u = 0U; u < num_blocks; ++u) {
    out_site_begin[u] = static_cast<std::uint32_t>(flat_out_sites.size());
    const hir::HIRBlock* blk = blocks[u];
    FpcrMode cur_s = FpcrMode::kScalar;
    FpcrMode cur_v = FpcrMode::kVmx;
    FpcrMode cur_u = FpcrMode::kUnknown;
    bool left_vmx_so_far = false;
    bool stopped = false;

    auto emit_out_site = [&](std::uint32_t v, const hir::HIRInstr* branch_instr,
                             bool is_conditional, bool is_back_edge) {
      const std::uint8_t vmx_pure = (cur_v == FpcrMode::kVmx && !left_vmx_so_far) ? 1U : 0U;
      flat_out_sites.push_back(OutSite{
          .dst_idx = v,
          .mode_from_scalar = static_cast<std::uint8_t>(cur_s),
          .mode_from_vmx = static_cast<std::uint8_t>(cur_v),
          .mode_from_unknown = static_cast<std::uint8_t>(cur_u),
          .is_conditional = is_conditional ? std::uint8_t{1U} : std::uint8_t{0U},
          .vmx_pure_from_vmx = vmx_pure,
          .branch_instr = branch_instr,
      });
      ++in_pred_count[v];
      if (is_back_edge) {
        ++back_edge_count[v];
        raw_back_edges.push_back(BackEdgeRecord{
            .src_idx = u,
            .hdr_idx = v,
            .vmx_pure_from_vmx = vmx_pure,
        });
      }
    };

    for (const hir::HIRInstr* instr = blk->instr_head; instr != nullptr; instr = instr->next) {
      if (instr->opcode == hir::Opcode::kLocalUnwindTarget) {
        has_unwind_target[u] = 1U;
      } else if (instr->opcode == hir::Opcode::kLocalUnwindDispatch) {
        has_unwind_dispatch = true;
      }
      if (stopped) {
        continue;
      }
      if (InstrUsesVmxFpcrSync(instr)) {
        block_uses_vmx[u] = 1U;
      }
      cur_s = StepInstrFpcrMode(instr, cur_s);
      cur_v = StepInstrFpcrMode(instr, cur_v);
      cur_u = StepInstrFpcrMode(instr, cur_u);
      if (cur_v != FpcrMode::kVmx) {
        left_vmx_so_far = true;
      }

      if (instr->opcode == hir::Opcode::kBranchTrue || instr->opcode == hir::Opcode::kBranchFalse) {
        if (instr->src2.label != nullptr && instr->src2.label->block != nullptr) {
          const std::uint32_t v = find_block_idx(instr->src2.label->block);
          if (v != k_invalid_idx) {
            const bool back = cfg_valid ? dominates_idx(v, u) : (v <= u);
            emit_out_site(v, instr, /*is_conditional=*/true, back);
          }
        }
      } else if (instr->opcode == hir::Opcode::kBranch) {
        if (instr->src1.label != nullptr && instr->src1.label->block != nullptr) {
          const std::uint32_t v = find_block_idx(instr->src1.label->block);
          if (v != k_invalid_idx) {
            const bool back = cfg_valid ? dominates_idx(v, u) : (v <= u);
            emit_out_site(v, instr, /*is_conditional=*/false, back);
          }
        }
        stopped = true;
      } else if (is_uncond_stop(instr)) {
        stopped = true;
      }
    }
    if (!stopped && blk->next != nullptr && (u + 1U) < num_blocks) {
      emit_out_site(u + 1U, nullptr, /*is_conditional=*/false, /*is_back_edge=*/false);
    }
  }
  out_site_begin[num_blocks] = static_cast<std::uint32_t>(flat_out_sites.size());

  // Build flat CSR incoming predecessor lists in O(B + E) (zero per-block heap allocations).
  std::vector<std::uint32_t> in_pred_begin(num_blocks + 1U, 0U);
  for (std::uint32_t v = 0U; v < num_blocks; ++v) {
    in_pred_begin[v + 1U] = in_pred_begin[v] + in_pred_count[v];
  }
  std::vector<std::uint32_t> flat_in_preds(in_pred_begin[num_blocks]);
  {
    std::vector<std::uint32_t> write_cursor = in_pred_begin;
    for (std::uint32_t u = 0U; u < num_blocks; ++u) {
      for (std::uint32_t ei = out_site_begin[u]; ei < out_site_begin[u + 1U]; ++ei) {
        const std::uint32_t v = flat_out_sites[ei].dst_idx;
        flat_in_preds[write_cursor[v]++] = u;
      }
    }
  }

  // Build flat CSR back-edge lists grouped by loop header.
  std::vector<std::uint32_t> back_begin(num_blocks + 1U, 0U);
  for (std::uint32_t v = 0U; v < num_blocks; ++v) {
    back_begin[v + 1U] = back_begin[v] + back_edge_count[v];
  }
  struct BackSrcEntry {
    std::uint32_t src_idx = 0U;
    std::uint8_t vmx_pure_from_vmx = 0U;
  };
  std::vector<BackSrcEntry> flat_back_srcs(back_begin[num_blocks]);
  {
    std::vector<std::uint32_t> write_cursor = back_begin;
    for (const BackEdgeRecord& rec : raw_back_edges) {
      flat_back_srcs[write_cursor[rec.hdr_idx]++] = BackSrcEntry{
          .src_idx = rec.src_idx,
          .vmx_pure_from_vmx = rec.vmx_pure_from_vmx,
      };
    }
  }

  // Reachability DFS from entry (plus local unwind roots when kLocalUnwindDispatch is present).
  std::vector<std::uint8_t> reachable(num_blocks, 0U);
  {
    std::vector<std::uint32_t> stack;
    stack.reserve(num_blocks);
    reachable[0U] = 1U;
    stack.push_back(0U);
    if (has_unwind_dispatch) {
      for (std::uint32_t u = 1U; u < num_blocks; ++u) {
        if (has_unwind_target[u] != 0U && reachable[u] == 0U) {
          reachable[u] = 1U;
          stack.push_back(u);
        }
      }
    }
    while (!stack.empty()) {
      const std::uint32_t u = stack.back();
      stack.pop_back();
      for (std::uint32_t ei = out_site_begin[u]; ei < out_site_begin[u + 1U]; ++ei) {
        const std::uint32_t v = flat_out_sites[ei].dst_idx;
        if (reachable[v] == 0U) {
          reachable[v] = 1U;
          stack.push_back(v);
        }
      }
    }
  }

  // Natural-loop detection & pure-VMX128 loop promotion (zero HIRInstr rescans!).
  std::vector<std::uint8_t> promoted_vmx_header(num_blocks, 0U);
  struct PromotedLoopSpan {
    std::uint32_t begin = 0U;
    std::uint32_t end = 0U;
  };
  std::vector<std::uint32_t> promoted_member_pool;
  std::unordered_map<std::uint32_t, PromotedLoopSpan> promoted_loop_spans;
  std::vector<std::uint32_t> loop_gen(num_blocks, 0U);
  std::vector<std::uint32_t> loop_members;
  std::vector<std::uint32_t> rev_stack;
  std::uint32_t cur_loop_gen = 0U;

  const auto block_in_promoted_loop = [&](std::uint32_t hdr, std::uint32_t blk) noexcept -> bool {
    const auto it = promoted_loop_spans.find(hdr);
    if (it == promoted_loop_spans.end()) {
      return false;
    }
    const auto first = promoted_member_pool.begin() + static_cast<std::ptrdiff_t>(it->second.begin);
    const auto last = promoted_member_pool.begin() + static_cast<std::ptrdiff_t>(it->second.end);
    return std::binary_search(first, last, blk);
  };

  for (std::uint32_t h = 0U; h < num_blocks; ++h) {
    const std::uint32_t b_start = back_begin[h];
    const std::uint32_t b_end = back_begin[h + 1U];
    if (reachable[h] == 0U || b_start == b_end) {
      continue;
    }

    // Fast O(1) sound reject: if any reachable back-edge src -> h already leaves FpcrMode::kVmx,
    // the cycle cannot be pure-VMX so skip reverse BFS completely.
    bool any_reachable_back = false;
    bool back_edge_impure = false;
    bool hit_entry_outside_header = false;
    for (std::uint32_t bi = b_start; bi < b_end; ++bi) {
      const BackSrcEntry& be = flat_back_srcs[bi];
      if (reachable[be.src_idx] == 0U) {
        continue;
      }
      any_reachable_back = true;
      if (be.vmx_pure_from_vmx == 0U) {
        back_edge_impure = true;
        break;
      }
      if (h != 0U && be.src_idx == 0U) {
        hit_entry_outside_header = true;
        break;
      }
    }
    if (!any_reachable_back || back_edge_impure || hit_entry_outside_header) {
      continue;
    }

    ++cur_loop_gen;
    if (cur_loop_gen == 0U) {
      std::ranges::fill(loop_gen, 0U);
      cur_loop_gen = 1U;
    }
    loop_members.clear();
    rev_stack.clear();

    loop_gen[h] = cur_loop_gen;
    loop_members.push_back(h);
    for (std::uint32_t bi = b_start; bi < b_end; ++bi) {
      const std::uint32_t src = flat_back_srcs[bi].src_idx;
      if (reachable[src] == 0U) {
        continue;
      }
      if (loop_gen[src] != cur_loop_gen) {
        loop_gen[src] = cur_loop_gen;
        loop_members.push_back(src);
        rev_stack.push_back(src);
      }
    }

    while (!rev_stack.empty() && !hit_entry_outside_header) {
      const std::uint32_t x = rev_stack.back();
      rev_stack.pop_back();
      for (std::uint32_t pi = in_pred_begin[x]; pi < in_pred_begin[x + 1U]; ++pi) {
        const std::uint32_t p = flat_in_preds[pi];
        if (reachable[p] != 0U && loop_gen[p] != cur_loop_gen) {
          if (h != 0U && p == 0U) {
            hit_entry_outside_header = true;
            break;
          }
          loop_gen[p] = cur_loop_gen;
          loop_members.push_back(p);
          rev_stack.push_back(p);
        }
      }
    }

    if (hit_entry_outside_header) {
      continue;
    }
    bool reducible = true;
    for (const std::uint32_t x : loop_members) {
      if (x == h) {
        continue;
      }
      for (std::uint32_t pi = in_pred_begin[x]; pi < in_pred_begin[x + 1U]; ++pi) {
        const std::uint32_t p = flat_in_preds[pi];
        if (reachable[p] != 0U && loop_gen[p] != cur_loop_gen) {
          reducible = false;
          break;
        }
      }
      if (!reducible) {
        break;
      }
    }
    if (!reducible) {
      continue;
    }

    bool loop_uses_vmx = false;
    bool pure_vmx_cycles = true;
    for (const std::uint32_t x : loop_members) {
      if (block_uses_vmx[x] != 0U) {
        loop_uses_vmx = true;
      }
      for (std::uint32_t ei = out_site_begin[x]; ei < out_site_begin[x + 1U]; ++ei) {
        const OutSite& s = flat_out_sites[ei];
        if (loop_gen[s.dst_idx] == cur_loop_gen && s.vmx_pure_from_vmx == 0U) {
          pure_vmx_cycles = false;
          break;
        }
      }
      if (!pure_vmx_cycles) {
        break;
      }
    }

    if (loop_uses_vmx && pure_vmx_cycles) {
      promoted_vmx_header[h] = 1U;
      std::ranges::sort(loop_members);
      const auto span_begin = static_cast<std::uint32_t>(promoted_member_pool.size());
      promoted_member_pool.insert(promoted_member_pool.end(), loop_members.begin(),
                                  loop_members.end());
      const auto span_end = static_cast<std::uint32_t>(promoted_member_pool.size());
      promoted_loop_spans.emplace(h, PromotedLoopSpan{.begin = span_begin, .end = span_end});
    }
  }

  constexpr std::uint8_t k_unvisited = 3U;
  auto meet_mode = [](std::uint8_t lhs, FpcrMode rhs) noexcept -> std::uint8_t {
    const auto r = static_cast<std::uint8_t>(rhs);
    if (lhs == k_unvisited) {
      return r;
    }
    if (lhs == r) {
      return lhs;
    }
    return static_cast<std::uint8_t>(FpcrMode::kUnknown);
  };

  std::vector<std::uint8_t> entry_state(num_blocks, k_unvisited);
  std::vector<std::uint8_t> in_worklist(num_blocks, 0U);
  std::vector<std::uint32_t> worklist;
  worklist.reserve(num_blocks);

  entry_state[0U] =
      static_cast<std::uint8_t>(promoted_vmx_header[0U] != 0U ? FpcrMode::kVmx : FpcrMode::kScalar);
  worklist.push_back(0U);
  in_worklist[0U] = 1U;
  if (has_unwind_dispatch) {
    // [S7-CPU-01]: Every kLocalUnwindTarget block can be entered directly from
    // kLocalUnwindDispatch, so seed its entry FPCR mode to kUnknown!
    for (std::uint32_t u = 0U; u < num_blocks; ++u) {
      if (has_unwind_target[u] != 0U) {
        entry_state[u] = static_cast<std::uint8_t>(FpcrMode::kUnknown);
        if (in_worklist[u] == 0U) {
          in_worklist[u] = 1U;
          worklist.push_back(u);
        }
      }
    }
  }

  std::size_t wl_head = 0U;
  while (wl_head < worklist.size()) {
    const std::uint32_t u = worklist[wl_head++];
    in_worklist[u] = 0U;
    const auto entry_mode = static_cast<FpcrMode>(entry_state[u]);

    for (std::uint32_t ei = out_site_begin[u]; ei < out_site_begin[u + 1U]; ++ei) {
      const OutSite& s = flat_out_sites[ei];
      const std::uint32_t v = s.dst_idx;
      const FpcrMode raw_mode = s.OutModeFor(entry_mode);
      const FpcrMode eff_mode = (promoted_vmx_header[v] != 0U && !block_in_promoted_loop(v, u))
                                    ? FpcrMode::kVmx
                                    : raw_mode;
      const std::uint8_t next_state = meet_mode(entry_state[v], eff_mode);
      if (next_state != entry_state[v]) {
        entry_state[v] = next_state;
        if (in_worklist[v] == 0U) {
          in_worklist[v] = 1U;
          worklist.push_back(v);
        }
      }
    }
  }

  if (ordinals_dense) {
    plan.block_entry_modes_dense.resize(num_blocks, FpcrMode::kUnknown);
    for (std::uint32_t u = 0U; u < num_blocks; ++u) {
      plan.block_entry_modes_dense[u] = (reachable[u] == 0U || entry_state[u] == k_unvisited)
                                            ? FpcrMode::kUnknown
                                            : static_cast<FpcrMode>(entry_state[u]);
    }
  } else {
    plan.block_entry_mode.reserve(num_blocks);
    for (std::uint32_t u = 0U; u < num_blocks; ++u) {
      const FpcrMode resolved = (reachable[u] == 0U || entry_state[u] == k_unvisited)
                                    ? FpcrMode::kUnknown
                                    : static_cast<FpcrMode>(entry_state[u]);
      plan.block_entry_mode.emplace(blocks[u], resolved);
    }
  }

  plan.pre_switch_function_entry_to_vmx = (promoted_vmx_header[0U] != 0U);

  if (!promoted_loop_spans.empty()) {
    std::vector<std::uint8_t> stub_needed(num_blocks, 0U);
    for (std::uint32_t u = 0U; u < num_blocks; ++u) {
      if (reachable[u] == 0U) {
        continue;
      }
      const FpcrMode entry_mode = (entry_state[u] == k_unvisited)
                                      ? FpcrMode::kUnknown
                                      : static_cast<FpcrMode>(entry_state[u]);
      for (std::uint32_t ei = out_site_begin[u]; ei < out_site_begin[u + 1U]; ++ei) {
        const OutSite& s = flat_out_sites[ei];
        const std::uint32_t v = s.dst_idx;
        if (promoted_vmx_header[v] == 0U || block_in_promoted_loop(v, u)) {
          continue;
        }
        const FpcrMode raw_mode = s.OutModeFor(entry_mode);
        if (raw_mode == FpcrMode::kVmx) {
          continue;
        }
        if (s.branch_instr == nullptr) {
          plan.pre_switch_fallthrough_blocks_to_vmx.insert(blocks[u]);
        } else if (s.is_conditional == 0U) {
          plan.pre_switch_uncond_branches_to_vmx.insert(s.branch_instr);
        } else {
          plan.redirect_cond_branches_to_vmx_stub.insert(s.branch_instr);
          stub_needed[v] = 1U;
        }
      }
    }

    for (std::uint32_t v = 0U; v < num_blocks; ++v) {
      if (stub_needed[v] != 0U) {
        plan.vmx_stub_headers.push_back(blocks[v]);
      }
    }
  }

  return plan;
}

// ============================================================================
// Tier1RelocPolicy
// ============================================================================

void Tier1RelocPolicy::SetRuntimeEnv(const A64RuntimeEnv& env) noexcept {
  env_ = env;
  if (env_.reservation_table != nullptr) {
    A64ExceptionHandler::RegisterReservationTable(env_.reservation_table);
  }
  if (env_.code_cache != nullptr || env_.mmio_read32_fn != nullptr ||
      env_.mmio_write32_fn != nullptr) {
    A64ExceptionHandler::RegisterMmioCallbacks(env_.code_cache, env_.backend_ptr,
                                               env_.mmio_read32_fn, env_.mmio_write32_fn);
  }
}

bool Tier1RelocPolicy::CanUseFastmemMmio() const noexcept {
  if (env_.fastmem_mmio_enabled) {
    return true;
  }
  return env_.memory != nullptr && env_.memory->IsFastmemMmioGuardActive() &&
         A64ExceptionHandler::IsInstalledProcessWide();
}

void Tier1RelocPolicy::EmitLoadHelperAddr(A64LowererBase& base, std::uint8_t reg_idx,
                                          LowererHelperId id) const {
  std::uintptr_t addr = 0U;
  switch (id) {
    case LowererHelperId::kBackendPtr:
      addr = reinterpret_cast<std::uintptr_t>(env_.backend_ptr);
      break;
    case LowererHelperId::kReservationTable:
      addr = reinterpret_cast<std::uintptr_t>(env_.reservation_table);
      break;
    case LowererHelperId::kReservationLseBase:
      addr = env_.reservation_table != nullptr
                 ? reinterpret_cast<std::uintptr_t>(env_.reservation_table->granules_raw()) +
                       ReservationGranule::OffsetOfLseInFlight()
                 : 0U;
      break;
    case LowererHelperId::kMmioRead32Fn:
      addr = reinterpret_cast<std::uintptr_t>(env_.mmio_read32_fn);
      break;
    case LowererHelperId::kMmioWrite32Fn:
      addr = reinterpret_cast<std::uintptr_t>(env_.mmio_write32_fn);
      break;
    case LowererHelperId::kTrapDispatchFn:
      addr = reinterpret_cast<std::uintptr_t>(env_.trap_dispatch_fn);
      break;
    case LowererHelperId::kReserveLoad32Fn:
      addr = reinterpret_cast<std::uintptr_t>(&XelloA64ReserveLoad32);
      break;
    case LowererHelperId::kReserveLoad64Fn:
      addr = reinterpret_cast<std::uintptr_t>(&XelloA64ReserveLoad64);
      break;
    case LowererHelperId::kReserveStore32Fn:
      addr = reinterpret_cast<std::uintptr_t>(&XelloA64ReserveStore32);
      break;
    case LowererHelperId::kReserveStore64Fn:
      addr = reinterpret_cast<std::uintptr_t>(&XelloA64ReserveStore64);
      break;
    case LowererHelperId::kLoadClockFn:
      addr = reinterpret_cast<std::uintptr_t>(&XelloA64LoadClockHelper);
      break;
    case LowererHelperId::kVecLog2Fn:
      addr = reinterpret_cast<std::uintptr_t>(&XelloA64VecLog2Helper);
      break;
    case LowererHelperId::kVecExp2Fn:
      addr = reinterpret_cast<std::uintptr_t>(&XelloA64VecExp2Helper);
      break;
    case LowererHelperId::kClockFastStatePtr:
      addr = reinterpret_cast<std::uintptr_t>(base::GuestClock::Global().fast_inline_state());
      break;
    case LowererHelperId::kClockLastTicksPtr:
      addr = reinterpret_cast<std::uintptr_t>(base::GuestClock::Global().last_guest_ticks_atomic());
      break;
    case LowererHelperId::kGuestToHostThunk:
      addr = reinterpret_cast<std::uintptr_t>(env_.guest_to_host_thunk);
      break;
    case LowererHelperId::kResolveFunctionThunk:
      addr = reinterpret_cast<std::uintptr_t>(env_.resolve_function_thunk);
      break;
  }
  base.EmitLoadImm64(A64LowererBase::XRegFor(reg_idx), addr);
}

// ============================================================================
// A64Emitter — Tier-1 Public Facade & Calling Thunks
// ============================================================================

A64Emitter::A64Emitter(const A64CpuFeatures& features, std::size_t initial_buffer_bytes)
    : A64HirInstructionLowerer<Tier1RelocPolicy>(features, initial_buffer_bytes) {}

void A64Emitter::SetRuntimeEnv(const A64RuntimeEnv& env) noexcept {
  Policy().SetRuntimeEnv(env);
}

void* A64Emitter::EmitHostToGuestThunk(A64CodeCache& cache) {
  ResetScratchBuffer(4096U);
  const A64RuntimeEnv& env = Policy().RuntimeEnv();

  EmitBtiJc();

  cg_->stp(cg_->x29, cg_->x30, pre_ptr(cg_->sp, -176));
  cg_->mov(cg_->x29, cg_->sp);
  cg_->stp(cg_->x19, cg_->x20, ptr(cg_->sp, 16));
  cg_->stp(cg_->x21, cg_->x22, ptr(cg_->sp, 32));
  cg_->stp(cg_->x23, cg_->x24, ptr(cg_->sp, 48));
  cg_->stp(cg_->x25, cg_->x26, ptr(cg_->sp, 64));
  cg_->stp(cg_->x27, cg_->x28, ptr(cg_->sp, 80));
  cg_->stp(cg_->d8, cg_->d9, ptr(cg_->sp, 96));
  cg_->stp(cg_->d10, cg_->d11, ptr(cg_->sp, 112));
  cg_->stp(cg_->d12, cg_->d13, ptr(cg_->sp, 128));
  cg_->stp(cg_->d14, cg_->d15, ptr(cg_->sp, 144));
  EmitMrsFpcr(cg_->x16);
  cg_->str(cg_->x16, ptr(cg_->sp, 160));

  cg_->mov(cg_->x19, cg_->x0);
  cg_->mov(cg_->x24, cg_->x1);
  cg_->ldr(cg_->x20, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfVirtualMembase())));
  cg_->ldr(cg_->x21, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfPhysicalMembase())));
  cg_->ldr(cg_->x22, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfDirtyTableBase())));
  EmitLoadImm64(cg_->x23, reinterpret_cast<std::uintptr_t>(cache.indirection_table_raw()));

  // Managed host FPCR masks verified at compile time against PPCFPSCR::ComputeHostScalarFpcr.
  constexpr std::uint64_t k_scalar_restore_fpcr_mask =
      ppc::arm64_fpcr_rmode_mask | ppc::arm64_fpcr_fz_bit | ppc::arm64_fpcr_dn_bit |
      ppc::arm64_fpcr_trap_mask | ppc::arm64_fpcr_ah_bit | ppc::arm64_fpcr_fiz_bit;
  static_assert(k_scalar_restore_fpcr_mask == 0x03C09F03ULL);
  static_assert(ppc::PPCFPSCR::ComputeHostScalarFpcr(0U, 0ULL) == ppc::arm64_fpcr_dn_bit);
  static_assert(ppc::PPCFPSCR::ComputeHostScalarFpcr(0U, k_scalar_restore_fpcr_mask) ==
                ppc::arm64_fpcr_dn_bit);
  static_assert((ppc::fpscr_rn_mask | ppc::fpscr_ni_mask) == 7U);

  if (env.init_host_fpcr_fn != nullptr) {
    // Fast-path inline equivalent of PPCFPSCR::InitHost(ctx->fpscr) for default IEEE scalar mode
    // (RN=0, NI=0): skips BLR InitHostFpcrTrampoline and skips MSR FPCR if already equal.
    Label slow_init_fpcr;
    Label done_init_fpcr;
    cg_->ldr(cg_->w0, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfFpscr())));
    EmitTstImmSafe(cg_->w0, ppc::fpscr_rn_mask | ppc::fpscr_ni_mask);
    cg_->b(NE, slow_init_fpcr);
    EmitMrsFpcr(cg_->x16);
    cg_->movz(cg_->x17, static_cast<std::uint32_t>(k_scalar_restore_fpcr_mask & 0xFFFFULL), 0U);
    cg_->movk(cg_->x17, static_cast<std::uint32_t>((k_scalar_restore_fpcr_mask >> 16U) & 0xFFFFULL),
              16U);
    cg_->bic(cg_->x17, cg_->x16, cg_->x17);
    EmitOrrImmSafe(cg_->x17, cg_->x17, ppc::arm64_fpcr_dn_bit);
    cg_->cmp(cg_->x16, cg_->x17);
    cg_->b(EQ, done_init_fpcr);
    EmitMsrFpcr(cg_->x17);
    cg_->b(done_init_fpcr);
    cg_->L(slow_init_fpcr);
    EmitLoadImm64(cg_->x16, reinterpret_cast<std::uintptr_t>(env.init_host_fpcr_fn));
    cg_->blr(cg_->x16);
    cg_->L(done_init_fpcr);
  }

  cg_->ldr(cg_->x25, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfHostReturnLr())));
  cg_->ldr(cg_->w26, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfDynamicBlrTargetPc())));
  cg_->ldr(cg_->x16, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfLr())));
  cg_->str(cg_->x16, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfHostReturnLr())));
  cg_->str(cg_->wzr, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfDynamicBlrTargetPc())));
  // [S7-CPU-04]: Remember aligned initial root LR in callee-saved w27 so an unwind/RtlUnwind
  // re-dispatch chain that eventually returns to the root caller LR (e.g. 0xDEADBEEF /
  // k_thread_exit_lr) exits HostToGuestThunk cleanly without trying to JIT the sentinel!
  cg_->and_(cg_->w27, cg_->w16, ~3U);

  Label dispatch_loop;
  Label use_resolve_thunk;
  Label exit_thunk;

  cg_->L(dispatch_loop);
  cg_->blr(cg_->x24);

  cg_->ldr(cg_->w16, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfDynamicBlrTargetPc())));
  cg_->cbz(cg_->w16, exit_thunk);

  cg_->str(cg_->wzr, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfDynamicBlrTargetPc())));
  cg_->cmp(cg_->w16, cg_->w27);
  cg_->b(EQ, exit_thunk);
  cg_->ldr(cg_->x17, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfLr())));
  cg_->str(cg_->x17, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfHostReturnLr())));

  if (cache.guest_code_size() > 0U) {
    cg_->tst(cg_->w16, 3U);
    cg_->b(NE, use_resolve_thunk);
    EmitLoadImm32(cg_->w17, cache.guest_code_base());
    cg_->sub(cg_->w17, cg_->w16, cg_->w17);
    EmitLoadImm32(cg_->w0, cache.guest_code_size());
    cg_->cmp(cg_->w17, cg_->w0);
    cg_->b(HS, use_resolve_thunk);
    cg_->lsr(cg_->w17, cg_->w17, 2U);
    cg_->ldr(cg_->x24, ptr(cg_->x23, cg_->x17, LSL, 3U));
    cg_->cbnz(cg_->x24, dispatch_loop);
  }

  cg_->L(use_resolve_thunk);
  EmitLoadImm64(cg_->x24, reinterpret_cast<std::uintptr_t>(env.resolve_function_thunk));
  cg_->cbnz(cg_->x24, dispatch_loop);

  cg_->L(exit_thunk);
  cg_->str(cg_->x25, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfHostReturnLr())));
  cg_->str(cg_->w26, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfDynamicBlrTargetPc())));

  {
    Label skip_restore_fpcr;
    cg_->ldr(cg_->x16, ptr(cg_->sp, 160));
    EmitMrsFpcr(cg_->x17);
    cg_->cmp(cg_->x16, cg_->x17);
    cg_->b(EQ, skip_restore_fpcr);
    EmitMsrFpcr(cg_->x16);
    cg_->L(skip_restore_fpcr);
  }
  cg_->ldp(cg_->d14, cg_->d15, ptr(cg_->sp, 144));
  cg_->ldp(cg_->d12, cg_->d13, ptr(cg_->sp, 128));
  cg_->ldp(cg_->d10, cg_->d11, ptr(cg_->sp, 112));
  cg_->ldp(cg_->d8, cg_->d9, ptr(cg_->sp, 96));
  cg_->ldp(cg_->x27, cg_->x28, ptr(cg_->sp, 80));
  cg_->ldp(cg_->x25, cg_->x26, ptr(cg_->sp, 64));
  cg_->ldp(cg_->x23, cg_->x24, ptr(cg_->sp, 48));
  cg_->ldp(cg_->x21, cg_->x22, ptr(cg_->sp, 32));
  cg_->ldp(cg_->x19, cg_->x20, ptr(cg_->sp, 16));
  cg_->ldp(cg_->x29, cg_->x30, post_ptr(cg_->sp, 176));
  cg_->ret();

  cg_->ready();
  assert((cg_->getSize() % sizeof(std::uint32_t)) == 0U);
  const auto* words = reinterpret_cast<const std::uint32_t*>(cg_->getCode());
  return cache.CommitCode(std::span{words, cg_->getSize() / sizeof(std::uint32_t)});
}

void* A64Emitter::EmitGuestToHostThunk(A64CodeCache& cache) {
  ResetScratchBuffer(4096U);
  const A64RuntimeEnv& env = Policy().RuntimeEnv();

  EmitBtiJc();
  cg_->stp(cg_->x29, cg_->x30, pre_ptr(cg_->sp, -16));
  cg_->mov(cg_->x29, cg_->sp);

  constexpr std::uint64_t k_host_clear_fpcr_mask =
      ppc::arm64_fpcr_rmode_mask | ppc::arm64_fpcr_fz_bit | ppc::arm64_fpcr_dn_bit |
      ppc::arm64_fpcr_trap_mask | ppc::arm64_fpcr_nep_bit | ppc::arm64_fpcr_ah_bit |
      ppc::arm64_fpcr_fiz_bit;
  constexpr std::uint64_t k_scalar_restore_fpcr_mask =
      ppc::arm64_fpcr_rmode_mask | ppc::arm64_fpcr_fz_bit | ppc::arm64_fpcr_dn_bit |
      ppc::arm64_fpcr_trap_mask | ppc::arm64_fpcr_ah_bit | ppc::arm64_fpcr_fiz_bit;
  static_assert(k_host_clear_fpcr_mask == 0x03C09F07ULL);
  static_assert(k_scalar_restore_fpcr_mask == 0x03C09F03ULL);

  // [P2-PPC-09] Fold guest ARM64 FPSR.QC into PPCContext::vscr.SAT BEFORE clearing FPCR so MRS
  // FPSR never stalls behind a serializing MSR FPCR, and skip MRS FPSR completely once sticky
  // VSCR.SAT (bit 0) is already latched!
  {
    Label skip_qc_fold;
    cg_->ldr(cg_->w16, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfVscr())));
    cg_->tbnz(cg_->w16, 0U, skip_qc_fold);
    EmitMrsFpsr(cg_->x17);
    cg_->tbz(cg_->w17, 27U, skip_qc_fold);
    EmitOrrImmSafe(cg_->w16, cg_->w16, ppc::vscr_sat_mask);
    cg_->str(cg_->w16, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfVscr())));
    cg_->L(skip_qc_fold);
  }

  // Clear guest managed FPCR bits before entering C++ HLE (H-2 invariant), skipping serializing
  // MSR FPCR when no managed bit is set.
  {
    Label skip_fpcr_clear;
    EmitMrsFpcr(cg_->x16);
    cg_->movz(cg_->x17, static_cast<std::uint32_t>(k_host_clear_fpcr_mask & 0xFFFFULL), 0U);
    cg_->movk(cg_->x17, static_cast<std::uint32_t>((k_host_clear_fpcr_mask >> 16U) & 0xFFFFULL),
              16U);
    cg_->tst(cg_->x16, cg_->x17);
    cg_->b(EQ, skip_fpcr_clear);
    cg_->bic(cg_->x16, cg_->x16, cg_->x17);
    EmitMsrFpcr(cg_->x16);
    cg_->L(skip_fpcr_clear);
  }

  if (env.dispatch_extern_fn != nullptr) {
    cg_->mov(cg_->x2, cg_->x0);
    cg_->mov(cg_->x1, cg_->x19);
    EmitLoadImm64(cg_->x0, reinterpret_cast<std::uintptr_t>(env.backend_ptr));
    EmitLoadImm64(cg_->x16, reinterpret_cast<std::uintptr_t>(env.dispatch_extern_fn));
    cg_->blr(cg_->x16);
  }

  // [P2-PPC-09] Prevent host NEON FPSR.QC from leaking into guest VSCR.SAT on return. Executed
  // BEFORE restoring guest FPCR and skipped completely when sticky ctx->vscr.SAT is already 1.
  // If HLE reset ctx->vscr.SAT to 0 (SetContext / KeEnterUserMode / recursive mtvscr), bit 0 is 0
  // so host FPSR.QC is checked and cleared cleanly.
  {
    Label skip_qc_clear;
    cg_->ldr(cg_->w16, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfVscr())));
    cg_->tbnz(cg_->w16, 0U, skip_qc_clear);
    EmitMrsFpsr(cg_->x16);
    cg_->tbz(cg_->w16, 27U, skip_qc_clear);
    EmitAndImmSafe(cg_->x16, cg_->x16, ~(1ULL << 27U));
    EmitMsrFpsr(cg_->x16);
    cg_->L(skip_qc_clear);
  }

  if (env.init_host_fpcr_fn != nullptr) {
    // Fast-path inline equivalent of PPCFPSCR::InitHost(ctx->fpscr) for default IEEE scalar mode
    // (RN=0, NI=0): avoids BLR InitHostFpcrTrampoline -> PPCFPSCR::InitHost and skips MSR FPCR if
    // current FPCR already matches ComputeHostScalarFpcr(0, current). Falls back to
    // env.init_host_fpcr_fn for any non-default RN/NI (incl. HLE-modified ctx->fpscr).
    Label slow_init_fpcr;
    Label done_init_fpcr;
    cg_->ldr(cg_->w0, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfFpscr())));
    EmitTstImmSafe(cg_->w0, ppc::fpscr_rn_mask | ppc::fpscr_ni_mask);
    cg_->b(NE, slow_init_fpcr);
    EmitMrsFpcr(cg_->x16);
    cg_->movz(cg_->x17, static_cast<std::uint32_t>(k_scalar_restore_fpcr_mask & 0xFFFFULL), 0U);
    cg_->movk(cg_->x17, static_cast<std::uint32_t>((k_scalar_restore_fpcr_mask >> 16U) & 0xFFFFULL),
              16U);
    cg_->bic(cg_->x17, cg_->x16, cg_->x17);
    EmitOrrImmSafe(cg_->x17, cg_->x17, ppc::arm64_fpcr_dn_bit);
    cg_->cmp(cg_->x16, cg_->x17);
    cg_->b(EQ, done_init_fpcr);
    EmitMsrFpcr(cg_->x17);
    cg_->b(done_init_fpcr);
    cg_->L(slow_init_fpcr);
    EmitLoadImm64(cg_->x16, reinterpret_cast<std::uintptr_t>(env.init_host_fpcr_fn));
    cg_->blr(cg_->x16);
    cg_->L(done_init_fpcr);
  }

  cg_->ldp(cg_->x29, cg_->x30, post_ptr(cg_->sp, 16));
  cg_->ret();

  cg_->ready();
  assert((cg_->getSize() % sizeof(std::uint32_t)) == 0U);
  const auto* words = reinterpret_cast<const std::uint32_t*>(cg_->getCode());
  return cache.CommitCode(std::span{words, cg_->getSize() / sizeof(std::uint32_t)});
}

void* A64Emitter::EmitResolveFunctionThunk(A64CodeCache& cache) {
  ResetScratchBuffer(4096U);
  const A64RuntimeEnv& env = Policy().RuntimeEnv();

  EmitBtiJc();
  cg_->stp(cg_->x29, cg_->x30, pre_ptr(cg_->sp, -32));
  cg_->mov(cg_->x29, cg_->sp);

  constexpr std::uint64_t k_host_clear_fpcr_mask =
      ppc::arm64_fpcr_rmode_mask | ppc::arm64_fpcr_fz_bit | ppc::arm64_fpcr_dn_bit |
      ppc::arm64_fpcr_trap_mask | ppc::arm64_fpcr_nep_bit | ppc::arm64_fpcr_ah_bit |
      ppc::arm64_fpcr_fiz_bit;
  constexpr std::uint64_t k_scalar_restore_fpcr_mask =
      ppc::arm64_fpcr_rmode_mask | ppc::arm64_fpcr_fz_bit | ppc::arm64_fpcr_dn_bit |
      ppc::arm64_fpcr_trap_mask | ppc::arm64_fpcr_ah_bit | ppc::arm64_fpcr_fiz_bit;

  if (env.resolve_function_fn != nullptr) {
    cg_->mov(cg_->w2, cg_->w16);
    cg_->mov(cg_->x1, cg_->x19);
    EmitLoadImm64(cg_->x0, reinterpret_cast<std::uintptr_t>(env.backend_ptr));

    // [P2-PPC-09] Fold guest FPSR.QC into ctx->vscr.SAT before clearing FPCR (0 MRS if SAT==1).
    {
      Label skip_qc_fold;
      cg_->ldr(cg_->w16, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfVscr())));
      cg_->tbnz(cg_->w16, 0U, skip_qc_fold);
      EmitMrsFpsr(cg_->x17);
      cg_->tbz(cg_->w17, 27U, skip_qc_fold);
      EmitOrrImmSafe(cg_->w16, cg_->w16, ppc::vscr_sat_mask);
      cg_->str(cg_->w16, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfVscr())));
      cg_->L(skip_qc_fold);
    }

    // Clear managed FPCR bits before entering C++ JIT compiler, skipping MSR if already clean.
    {
      Label skip_fpcr_clear;
      EmitMrsFpcr(cg_->x16);
      cg_->movz(cg_->x17, static_cast<std::uint32_t>(k_host_clear_fpcr_mask & 0xFFFFULL), 0U);
      cg_->movk(cg_->x17, static_cast<std::uint32_t>((k_host_clear_fpcr_mask >> 16U) & 0xFFFFULL),
                16U);
      cg_->tst(cg_->x16, cg_->x17);
      cg_->b(EQ, skip_fpcr_clear);
      cg_->bic(cg_->x16, cg_->x16, cg_->x17);
      EmitMsrFpcr(cg_->x16);
      cg_->L(skip_fpcr_clear);
    }

    EmitLoadImm64(cg_->x17, reinterpret_cast<std::uintptr_t>(env.resolve_function_fn));
    cg_->blr(cg_->x17);

    // [P2-PPC-09] Clear host FPSR.QC before re-entering guest if sticky SAT is 0 (preserves x0).
    {
      Label skip_qc_clear;
      cg_->ldr(cg_->w16, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfVscr())));
      cg_->tbnz(cg_->w16, 0U, skip_qc_clear);
      EmitMrsFpsr(cg_->x16);
      cg_->tbz(cg_->w16, 27U, skip_qc_clear);
      EmitAndImmSafe(cg_->x16, cg_->x16, ~(1ULL << 27U));
      EmitMsrFpsr(cg_->x16);
      cg_->L(skip_qc_clear);
    }
  } else {
    cg_->movz(cg_->x0, 0U);
  }

  if (env.init_host_fpcr_fn != nullptr) {
    // Fast-path inline scalar FPCR restore preserving x0 without spilling on default IEEE mode.
    Label slow_init_fpcr;
    Label done_init_fpcr;
    cg_->ldr(cg_->w1, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfFpscr())));
    EmitTstImmSafe(cg_->w1, ppc::fpscr_rn_mask | ppc::fpscr_ni_mask);
    cg_->b(NE, slow_init_fpcr);
    EmitMrsFpcr(cg_->x16);
    cg_->movz(cg_->x17, static_cast<std::uint32_t>(k_scalar_restore_fpcr_mask & 0xFFFFULL), 0U);
    cg_->movk(cg_->x17, static_cast<std::uint32_t>((k_scalar_restore_fpcr_mask >> 16U) & 0xFFFFULL),
              16U);
    cg_->bic(cg_->x17, cg_->x16, cg_->x17);
    EmitOrrImmSafe(cg_->x17, cg_->x17, ppc::arm64_fpcr_dn_bit);
    cg_->cmp(cg_->x16, cg_->x17);
    cg_->b(EQ, done_init_fpcr);
    EmitMsrFpcr(cg_->x17);
    cg_->b(done_init_fpcr);
    cg_->L(slow_init_fpcr);
    cg_->str(cg_->x0, ptr(cg_->sp, 16));
    cg_->mov(cg_->w0, cg_->w1);
    EmitLoadImm64(cg_->x16, reinterpret_cast<std::uintptr_t>(env.init_host_fpcr_fn));
    cg_->blr(cg_->x16);
    cg_->ldr(cg_->x0, ptr(cg_->sp, 16));
    cg_->L(done_init_fpcr);
  }

  cg_->ldp(cg_->x29, cg_->x30, post_ptr(cg_->sp, 32));

  Label unresolved;
  cg_->cbz(cg_->x0, unresolved);
  cg_->br(cg_->x0);

  // [P0-CPU-01]: Never silently `ret` with garbage guest state when an uncompiled guest call
  // fails resolution; emit a deterministic trap (`brk #0xF001`) instead.
  cg_->L(unresolved);
  cg_->brk(0xF001U);

  cg_->ready();
  assert((cg_->getSize() % sizeof(std::uint32_t)) == 0U);
  const auto* words = reinterpret_cast<const std::uint32_t*>(cg_->getCode());
  return cache.CommitCode(std::span{words, cg_->getSize() / sizeof(std::uint32_t)});
}

A64EmitOutput A64Emitter::EmitModule(const hir::HIRModule& module) {
  const LowerResult res = EmitModuleCore(module);
  if (!res.ok) {
    if (!res.error.empty()) {
      XELLO_LOG_ERROR(base::LogCategory::kJit, "A64Emitter: {} (for {} HIR instrs)", res.error,
                      module.InstructionCount());
    }
    return A64EmitOutput{};
  }
  return A64EmitOutput{
      .ok = true,
      .words = res.words,
  };
}

}  // namespace xello::cpu::a64
