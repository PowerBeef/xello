// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_emitter.h"

#include "xello/base/bit_ops.h"
#include "xello/base/clock.h"
#include "xello/base/logging.h"
#include "xello/cpu/a64/a64_exception_handler.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstring>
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

void A64LowererBase::ResetScratchBuffer(std::size_t min_bytes) {
  const std::size_t aligned_bytes = base::AlignUp(min_bytes, std::size_t{4096});
  const std::size_t words = aligned_bytes / sizeof(std::uint32_t);
  if (code_buffer_.size() < words) {
    code_buffer_.resize(words);
    cg_ = std::make_unique<CodeGenerator>(code_buffer_.size() * sizeof(std::uint32_t),
                                          code_buffer_.data(), &GetNoProtectAllocator());
  } else if (cg_ == nullptr) {
    cg_ = std::make_unique<CodeGenerator>(code_buffer_.size() * sizeof(std::uint32_t),
                                          code_buffer_.data(), &GetNoProtectAllocator());
  } else {
    cg_->reset();
  }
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
  if (IsArm64BitmaskImm(imm, 64U)) {
    cg_->and_(dst, src, imm);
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
  if (IsArm64BitmaskImm(imm, 32U)) {
    cg_->and_(dst, src, imm);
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
  if (IsArm64BitmaskImm(imm, 64U)) {
    cg_->orr(dst, src, imm);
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
  if (IsArm64BitmaskImm(imm, 32U)) {
    cg_->orr(dst, src, imm);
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
  if (IsArm64BitmaskImm(imm, 64U)) {
    cg_->eor(dst, src, imm);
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
  if (IsArm64BitmaskImm(imm, 32U)) {
    cg_->eor(dst, src, imm);
    return;
  }
  const WReg scratch = (src.getIdx() == reg_idx_scratch0) ? cg_->w17 : cg_->w16;
  EmitLoadImm32(scratch, imm);
  cg_->eor(dst, src, scratch);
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
  cg_->mov_imm(dst, imm);
}

void A64LowererBase::EmitLoadImm32(const WReg& dst, std::uint32_t imm) {
  assert(dst.getIdx() != reg_idx_forbidden_x18);
  cg_->mov_imm(dst, imm);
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
    lowerer_.EmitLoadStack64(XRegFor(reg_idx_), save_offset_);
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
    lowerer_.EmitLoadStack128(QRegFor(reg_idx_), save_offset_);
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
    lowerer_.EmitLoadStack128(QRegFor(first_idx_), save_off0_);
    lowerer_.active_temp_vec_slot_mask_ &= ~(1U << static_cast<std::uint32_t>(slot0_));
  }
  if (save_off1_ >= 0) {
    lowerer_.EmitLoadStack128(QRegFor(first_idx_ + 1U), save_off1_);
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

Label& A64LowererBase::NewColdLabel() {
  return cold_labels_.emplace_back();
}

void A64LowererBase::EmitCondBranch(Cond cond, Label& target) {
  if (!use_long_branches_) {
    cg_->b(cond, target);
    return;
  }
  Label skip;
  const auto inv = static_cast<Cond>(static_cast<std::uint32_t>(cond) ^ 1U);
  cg_->b(inv, skip);
  cg_->b(target);
  cg_->L(skip);
}

void A64LowererBase::EmitCbzBranch(const XReg& reg, Label& target) {
  if (!use_long_branches_) {
    cg_->cbz(reg, target);
    return;
  }
  Label skip;
  cg_->cbnz(reg, skip);
  cg_->b(target);
  cg_->L(skip);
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

Label& A64LowererBase::LabelForBlock(const hir::HIRBlock* block) {
  return block_labels_[block];
}

Label& A64LowererBase::TargetLabelForCondBranch(const hir::HIRInstr* branch_instr,
                                                const hir::HIRBlock* dst_block) {
  if (module_has_vmx_fp_ && fpcr_plan_.redirect_cond_branches_to_vmx_stub.contains(branch_instr)) {
    return vmx_entry_stub_labels_[dst_block];
  }
  return block_labels_[dst_block];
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

void A64LowererBase::EmitSyncVmxFpcr() {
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

  cg.L(apply_fpcr);
  cg.cmp(cg.x16, cg.x17);
  cg.b(EQ, done);
  EmitMsrFpcr(cg.x17);
  cg.L(done);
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
  if (std::cmp_equal(offset, ppc::OffsetOfVscr())) {
    if (fpcr_mode_ == FpcrMode::kVmx) {
      fpcr_mode_ = FpcrMode::kUnknown;
    }
  } else if (std::cmp_equal(offset, ppc::OffsetOfFpscr())) {
    if (fpcr_mode_ == FpcrMode::kScalar) {
      fpcr_mode_ = FpcrMode::kUnknown;
    }
  }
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
      return FpcrMode::kScalar;
    case hir::Opcode::kStoreContext: {
      const std::int64_t offset = instr->src1.offset;
      if (std::cmp_equal(offset, ppc::OffsetOfVscr())) {
        return (cur_mode == FpcrMode::kVmx) ? FpcrMode::kUnknown : cur_mode;
      }
      if (std::cmp_equal(offset, ppc::OffsetOfFpscr())) {
        return (cur_mode == FpcrMode::kScalar) ? FpcrMode::kUnknown : cur_mode;
      }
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

  std::vector<const hir::HIRBlock*> blocks;
  std::unordered_map<const hir::HIRBlock*, std::uint32_t> block_to_idx;
  for (const hir::HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
    const auto idx = static_cast<std::uint32_t>(blocks.size());
    blocks.push_back(b);
    block_to_idx.emplace(b, idx);
  }
  const auto num_blocks = static_cast<std::uint32_t>(blocks.size());

  auto dominates = [&](const hir::HIRBlock* dom, const hir::HIRBlock* node) noexcept -> bool {
    const hir::HIRBlock* cur = node;
    for (std::uint32_t steps = 0U; cur != nullptr && steps <= num_blocks; ++steps) {
      if (cur == dom) {
        return true;
      }
      if (cur == cur->idom) {
        break;
      }
      cur = cur->idom;
    }
    return false;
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

  struct OutSite {
    std::uint32_t src_idx = 0U;
    std::uint32_t dst_idx = 0U;
    const hir::HIRInstr* branch_instr = nullptr;
    bool is_conditional = false;
    bool is_back_edge = false;
  };

  std::vector<std::vector<OutSite>> out_sites(num_blocks);
  std::vector<std::vector<std::uint32_t>> in_preds(num_blocks);
  std::vector<std::vector<std::uint32_t>> back_edge_sources(num_blocks);

  const bool cfg_valid = module.IsCfgValid();
  for (std::uint32_t u = 0U; u < num_blocks; ++u) {
    const hir::HIRBlock* blk = blocks[u];
    bool stopped = false;
    for (const hir::HIRInstr* instr = blk->instr_head; instr != nullptr; instr = instr->next) {
      if (instr->opcode == hir::Opcode::kBranchTrue || instr->opcode == hir::Opcode::kBranchFalse) {
        if (instr->src2.label != nullptr && instr->src2.label->block != nullptr) {
          if (const auto it = block_to_idx.find(instr->src2.label->block);
              it != block_to_idx.end()) {
            const std::uint32_t v = it->second;
            const bool back = cfg_valid ? dominates(blocks[v], blk) : (v <= u);
            out_sites[u].push_back(OutSite{
                .src_idx = u,
                .dst_idx = v,
                .branch_instr = instr,
                .is_conditional = true,
                .is_back_edge = back,
            });
            in_preds[v].push_back(u);
            if (back) {
              back_edge_sources[v].push_back(u);
            }
          }
        }
      } else if (instr->opcode == hir::Opcode::kBranch) {
        if (instr->src1.label != nullptr && instr->src1.label->block != nullptr) {
          if (const auto it = block_to_idx.find(instr->src1.label->block);
              it != block_to_idx.end()) {
            const std::uint32_t v = it->second;
            const bool back = cfg_valid ? dominates(blocks[v], blk) : (v <= u);
            out_sites[u].push_back(OutSite{
                .src_idx = u,
                .dst_idx = v,
                .branch_instr = instr,
                .is_conditional = false,
                .is_back_edge = back,
            });
            in_preds[v].push_back(u);
            if (back) {
              back_edge_sources[v].push_back(u);
            }
          }
        }
        stopped = true;
        break;
      } else if (is_uncond_stop(instr)) {
        stopped = true;
        break;
      }
    }
    if (!stopped && blk->next != nullptr && (u + 1U) < num_blocks) {
      const std::uint32_t v = u + 1U;
      out_sites[u].push_back(OutSite{
          .src_idx = u,
          .dst_idx = v,
          .branch_instr = nullptr,
          .is_conditional = false,
          .is_back_edge = false,
      });
      in_preds[v].push_back(u);
    }
  }

  std::vector<bool> reachable(num_blocks, false);
  std::vector<bool> has_unwind_target(num_blocks, false);
  bool has_unwind_dispatch = false;
  for (std::uint32_t u = 0U; u < num_blocks; ++u) {
    for (const hir::HIRInstr* instr = blocks[u]->instr_head; instr != nullptr;
         instr = instr->next) {
      if (instr->opcode == hir::Opcode::kLocalUnwindTarget) {
        has_unwind_target[u] = true;
      } else if (instr->opcode == hir::Opcode::kLocalUnwindDispatch) {
        has_unwind_dispatch = true;
      }
    }
  }
  {
    std::vector<std::uint32_t> stack;
    reachable[0U] = true;
    stack.push_back(0U);
    if (has_unwind_dispatch) {
      for (std::uint32_t u = 1U; u < num_blocks; ++u) {
        if (has_unwind_target[u] && !reachable[u]) {
          reachable[u] = true;
          stack.push_back(u);
        }
      }
    }
    while (!stack.empty()) {
      const std::uint32_t u = stack.back();
      stack.pop_back();
      for (const OutSite& s : out_sites[u]) {
        if (!reachable[s.dst_idx]) {
          reachable[s.dst_idx] = true;
          stack.push_back(s.dst_idx);
        }
      }
    }
  }

  std::vector<bool> promoted_vmx_header(num_blocks, false);
  std::vector<std::vector<std::uint32_t>> in_loop_members(num_blocks);
  std::vector<std::uint32_t> loop_gen(num_blocks, 0U);
  std::vector<std::uint32_t> loop_members;
  std::vector<std::uint32_t> rev_stack;
  std::uint32_t cur_loop_gen = 0U;

  const auto block_in_promoted_loop = [&](std::uint32_t hdr, std::uint32_t blk) noexcept -> bool {
    const auto& members = in_loop_members[hdr];
    return std::ranges::binary_search(members, blk);
  };

  for (std::uint32_t h = 0U; h < num_blocks; ++h) {
    if (!reachable[h] || back_edge_sources[h].empty()) {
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
    bool any_reachable_back = false;
    bool hit_entry_outside_header = false;
    for (const std::uint32_t src : back_edge_sources[h]) {
      if (!reachable[src]) {
        continue;
      }
      any_reachable_back = true;
      if (h != 0U && src == 0U) {
        hit_entry_outside_header = true;
        break;
      }
      if (loop_gen[src] != cur_loop_gen) {
        loop_gen[src] = cur_loop_gen;
        loop_members.push_back(src);
        rev_stack.push_back(src);
      }
    }
    if (!any_reachable_back || hit_entry_outside_header) {
      continue;
    }

    while (!rev_stack.empty() && !hit_entry_outside_header) {
      const std::uint32_t x = rev_stack.back();
      rev_stack.pop_back();
      for (const std::uint32_t p : in_preds[x]) {
        if (reachable[p] && loop_gen[p] != cur_loop_gen) {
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
      for (const std::uint32_t p : in_preds[x]) {
        if (reachable[p] && loop_gen[p] != cur_loop_gen) {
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
      if (!pure_vmx_cycles) {
        break;
      }
      FpcrMode cur = FpcrMode::kVmx;
      std::size_t site_cursor = 0U;
      bool left_vmx_so_far = false;
      for (const hir::HIRInstr* instr = blocks[x]->instr_head; instr != nullptr;
           instr = instr->next) {
        if (InstrUsesVmxFpcrSync(instr)) {
          loop_uses_vmx = true;
        }
        cur = StepInstrFpcrMode(instr, cur);
        if (cur != FpcrMode::kVmx) {
          left_vmx_so_far = true;
        }
        while (site_cursor < out_sites[x].size() &&
               out_sites[x][site_cursor].branch_instr == instr) {
          const OutSite& s = out_sites[x][site_cursor];
          if (loop_gen[s.dst_idx] == cur_loop_gen && (cur != FpcrMode::kVmx || left_vmx_so_far)) {
            pure_vmx_cycles = false;
            break;
          }
          ++site_cursor;
        }
        if (!pure_vmx_cycles || is_uncond_stop(instr)) {
          break;
        }
      }
      while (pure_vmx_cycles && site_cursor < out_sites[x].size()) {
        const OutSite& s = out_sites[x][site_cursor];
        if (loop_gen[s.dst_idx] == cur_loop_gen && (cur != FpcrMode::kVmx || left_vmx_so_far)) {
          pure_vmx_cycles = false;
          break;
        }
        ++site_cursor;
      }
    }

    if (loop_uses_vmx && pure_vmx_cycles) {
      promoted_vmx_header[h] = true;
      std::ranges::sort(loop_members);
      in_loop_members[h] = loop_members;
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
  std::vector<bool> in_worklist(num_blocks, false);
  std::vector<std::uint32_t> worklist;

  entry_state[0U] =
      static_cast<std::uint8_t>(promoted_vmx_header[0U] ? FpcrMode::kVmx : FpcrMode::kScalar);
  worklist.push_back(0U);
  in_worklist[0U] = true;
  if (has_unwind_dispatch) {
    // [S7-CPU-01]: Every kLocalUnwindTarget block can be entered directly from
    // kLocalUnwindDispatch, so seed its entry FPCR mode to kUnknown!
    for (std::uint32_t u = 0U; u < num_blocks; ++u) {
      if (has_unwind_target[u]) {
        entry_state[u] = static_cast<std::uint8_t>(FpcrMode::kUnknown);
        if (!in_worklist[u]) {
          in_worklist[u] = true;
          worklist.push_back(u);
        }
      }
    }
  }

  std::size_t wl_head = 0U;
  while (wl_head < worklist.size()) {
    const std::uint32_t u = worklist[wl_head++];
    in_worklist[u] = false;

    auto cur = static_cast<FpcrMode>(entry_state[u]);
    std::size_t site_cursor = 0U;

    auto propagate_site = [&](const OutSite& s, FpcrMode raw_mode) {
      const std::uint32_t v = s.dst_idx;
      const FpcrMode eff_mode =
          (promoted_vmx_header[v] && !block_in_promoted_loop(v, u)) ? FpcrMode::kVmx : raw_mode;
      const std::uint8_t next_state = meet_mode(entry_state[v], eff_mode);
      if (next_state != entry_state[v]) {
        entry_state[v] = next_state;
        if (!in_worklist[v]) {
          in_worklist[v] = true;
          worklist.push_back(v);
        }
      }
    };

    for (const hir::HIRInstr* instr = blocks[u]->instr_head; instr != nullptr;
         instr = instr->next) {
      cur = StepInstrFpcrMode(instr, cur);
      while (site_cursor < out_sites[u].size() && out_sites[u][site_cursor].branch_instr == instr) {
        propagate_site(out_sites[u][site_cursor], cur);
        ++site_cursor;
      }
      if (is_uncond_stop(instr)) {
        break;
      }
    }
    while (site_cursor < out_sites[u].size()) {
      propagate_site(out_sites[u][site_cursor], cur);
      ++site_cursor;
    }
  }

  plan.block_entry_mode.reserve(num_blocks);
  for (std::uint32_t u = 0U; u < num_blocks; ++u) {
    const FpcrMode resolved = (!reachable[u] || entry_state[u] == k_unvisited)
                                  ? FpcrMode::kUnknown
                                  : static_cast<FpcrMode>(entry_state[u]);
    plan.block_entry_mode.emplace(blocks[u], resolved);
  }

  plan.pre_switch_function_entry_to_vmx = promoted_vmx_header[0U];

  std::vector<bool> stub_needed(num_blocks, false);
  for (std::uint32_t u = 0U; u < num_blocks; ++u) {
    if (!reachable[u]) {
      continue;
    }
    FpcrMode cur = plan.block_entry_mode[blocks[u]];
    std::size_t site_cursor = 0U;

    auto record_edge_transition = [&](const OutSite& s, FpcrMode raw_mode) {
      const std::uint32_t v = s.dst_idx;
      if (!promoted_vmx_header[v] || block_in_promoted_loop(v, u) || raw_mode == FpcrMode::kVmx) {
        return;
      }
      if (s.branch_instr == nullptr) {
        plan.pre_switch_fallthrough_blocks_to_vmx.insert(blocks[u]);
      } else if (!s.is_conditional) {
        plan.pre_switch_uncond_branches_to_vmx.insert(s.branch_instr);
      } else {
        plan.redirect_cond_branches_to_vmx_stub.insert(s.branch_instr);
        stub_needed[v] = true;
      }
    };

    for (const hir::HIRInstr* instr = blocks[u]->instr_head; instr != nullptr;
         instr = instr->next) {
      cur = StepInstrFpcrMode(instr, cur);
      while (site_cursor < out_sites[u].size() && out_sites[u][site_cursor].branch_instr == instr) {
        record_edge_transition(out_sites[u][site_cursor], cur);
        ++site_cursor;
      }
      if (is_uncond_stop(instr)) {
        break;
      }
    }
    while (site_cursor < out_sites[u].size()) {
      record_edge_transition(out_sites[u][site_cursor], cur);
      ++site_cursor;
    }
  }

  for (std::uint32_t v = 0U; v < num_blocks; ++v) {
    if (stub_needed[v]) {
      plan.vmx_stub_headers.push_back(blocks[v]);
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

  if (env.init_host_fpcr_fn != nullptr) {
    cg_->ldr(cg_->w0, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfFpscr())));
    EmitLoadImm64(cg_->x16, reinterpret_cast<std::uintptr_t>(env.init_host_fpcr_fn));
    cg_->blr(cg_->x16);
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

  cg_->ldr(cg_->x16, ptr(cg_->sp, 160));
  EmitMsrFpcr(cg_->x16);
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

  constexpr std::uint64_t k_managed_fpcr_mask = 0x03C09F07ULL;
  EmitMrsFpcr(cg_->x16);
  EmitAndImmSafe(cg_->x16, cg_->x16, ~k_managed_fpcr_mask);
  EmitMsrFpcr(cg_->x16);

  if (env.dispatch_extern_fn != nullptr) {
    cg_->mov(cg_->x2, cg_->x0);
    cg_->mov(cg_->x1, cg_->x19);
    EmitLoadImm64(cg_->x0, reinterpret_cast<std::uintptr_t>(env.backend_ptr));
    EmitLoadImm64(cg_->x16, reinterpret_cast<std::uintptr_t>(env.dispatch_extern_fn));
    cg_->blr(cg_->x16);
  }

  if (env.init_host_fpcr_fn != nullptr) {
    cg_->ldr(cg_->w0, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfFpscr())));
    EmitLoadImm64(cg_->x16, reinterpret_cast<std::uintptr_t>(env.init_host_fpcr_fn));
    cg_->blr(cg_->x16);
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

  if (env.resolve_function_fn != nullptr) {
    cg_->mov(cg_->w2, cg_->w16);
    cg_->mov(cg_->x1, cg_->x19);
    EmitLoadImm64(cg_->x0, reinterpret_cast<std::uintptr_t>(env.backend_ptr));

    constexpr std::uint64_t k_managed_fpcr_mask = 0x03C09F07ULL;
    EmitMrsFpcr(cg_->x16);
    EmitAndImmSafe(cg_->x16, cg_->x16, ~k_managed_fpcr_mask);
    EmitMsrFpcr(cg_->x16);

    EmitLoadImm64(cg_->x17, reinterpret_cast<std::uintptr_t>(env.resolve_function_fn));
    cg_->blr(cg_->x17);
  } else {
    cg_->movz(cg_->x0, 0U);
  }

  if (env.init_host_fpcr_fn != nullptr) {
    cg_->str(cg_->x0, ptr(cg_->sp, 16));
    cg_->ldr(cg_->w0, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfFpscr())));
    EmitLoadImm64(cg_->x16, reinterpret_cast<std::uintptr_t>(env.init_host_fpcr_fn));
    cg_->blr(cg_->x16);
    cg_->ldr(cg_->x0, ptr(cg_->sp, 16));
  }

  cg_->ldp(cg_->x29, cg_->x30, post_ptr(cg_->sp, 32));

  Label unresolved;
  cg_->cbz(cg_->x0, unresolved);
  cg_->br(cg_->x0);

  cg_->L(unresolved);
  cg_->ret();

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
