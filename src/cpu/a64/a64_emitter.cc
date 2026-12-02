// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_emitter.h"

#include "xello/base/bit_ops.h"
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
// Accessed via function-local static to eliminate any global static initialization order fiasco.
struct NoProtectAllocator final : public Allocator {
  [[nodiscard]] bool useProtect() const override { return false; }
};

[[nodiscard]] NoProtectAllocator& GetNoProtectAllocator() noexcept {
  static NoProtectAllocator allocator;
  return allocator;
}

// Compile-time consteval builder for the deterministic constinit opcode dispatch table.
// Every hir::Opcode [0 .. hir::opcode_count - 1] is explicitly bound and validated via
// static_assert so enum additions/reorders can NEVER misroute or depend on global ctors.
consteval std::array<A64Emitter::OpcodeDispatchEntry, hir::opcode_count>
BuildOpcodeDispatchTable() noexcept {
  std::array<A64Emitter::OpcodeDispatchEntry, hir::opcode_count> table{};

  auto bind = [&](hir::Opcode op, A64Emitter::OpcodeEmitFn fn,
                  bool needs_helper_save = false) constexpr noexcept {
    table[static_cast<std::size_t>(op)] = A64Emitter::OpcodeDispatchEntry{
        .emit_fn = fn,
        .needs_helper_save = needs_helper_save,
    };
  };

  // ---- Constants, Conversions & Integer ALU (a64_seq_alu.cc) ----
  bind(hir::Opcode::kComment, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kNop, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kAssign, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kCast, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kZeroExtend, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kSignExtend, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kTruncate, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kConvert, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kRound, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kByteSwap, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kAdd, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kAddWithCarry, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kSub, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kMul, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kMulHi, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kDiv, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kNeg, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kAbs, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kAnd, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kOr, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kXor, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kNot, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kShl, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kShr, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kSha, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kRotateLeft, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kCountLeadingZeros, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kPopCount, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kSelect, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kCompareEq, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kCompareNe, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kCompareSlt, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kCompareSle, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kCompareSgt, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kCompareSge, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kCompareUlt, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kCompareUle, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kCompareUgt, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kCompareUge, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kDidCarry, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kDidSaturate, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kExtractBit, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kSetBit, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kBitfieldExtract, &A64Emitter::EmitAluInstr);
  bind(hir::Opcode::kBitfieldInsert, &A64Emitter::EmitAluInstr);

  // ---- Scalar FPU (a64_seq_fpu.cc) ----
  bind(hir::Opcode::kFpAdd, &A64Emitter::EmitFpuInstr);
  bind(hir::Opcode::kFpSub, &A64Emitter::EmitFpuInstr);
  bind(hir::Opcode::kFpMul, &A64Emitter::EmitFpuInstr);
  bind(hir::Opcode::kFpDiv, &A64Emitter::EmitFpuInstr);
  bind(hir::Opcode::kFpMulAdd, &A64Emitter::EmitFpuInstr);
  bind(hir::Opcode::kFpMulSub, &A64Emitter::EmitFpuInstr);
  bind(hir::Opcode::kFpNeg, &A64Emitter::EmitFpuInstr);
  bind(hir::Opcode::kFpAbs, &A64Emitter::EmitFpuInstr);
  bind(hir::Opcode::kFpSqrt, &A64Emitter::EmitFpuInstr);
  bind(hir::Opcode::kFpRecip, &A64Emitter::EmitFpuInstr);
  bind(hir::Opcode::kFpRsqrt, &A64Emitter::EmitFpuInstr);
  bind(hir::Opcode::kFpMin, &A64Emitter::EmitFpuInstr);
  bind(hir::Opcode::kFpMax, &A64Emitter::EmitFpuInstr);
  bind(hir::Opcode::kFpCompareEq, &A64Emitter::EmitFpuInstr);
  bind(hir::Opcode::kFpCompareLt, &A64Emitter::EmitFpuInstr);
  bind(hir::Opcode::kFpCompareLe, &A64Emitter::EmitFpuInstr);
  bind(hir::Opcode::kFpCompareGt, &A64Emitter::EmitFpuInstr);
  bind(hir::Opcode::kFpCompareGe, &A64Emitter::EmitFpuInstr);
  bind(hir::Opcode::kFpCompareUnordered, &A64Emitter::EmitFpuInstr);
  bind(hir::Opcode::kFpSelect, &A64Emitter::EmitFpuInstr);
  bind(hir::Opcode::kFpIsNan, &A64Emitter::EmitFpuInstr);

  // ---- 128-bit SIMD / VMX128 (a64_seq_vec.cc) ----
  bind(hir::Opcode::kVecLoadConst, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecSplat, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecExtract, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecInsert, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecPermute, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecSwizzle, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecShiftLeft, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecShiftRight, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecShiftArithRight, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecAdd, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecSub, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecMul, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecMulAdd, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecNeg, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecAbs, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecMin, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecMax, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecAnd, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecAndNot, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecOr, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecXor, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecNot, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecSelect, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecCompareEq, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecCompareGt, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecCompareGe, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecCompareCr6, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecDotProduct3, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecDotProduct4, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecFloor, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecCeil, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecTrunc, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecRound, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecRecip, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecRsqrt, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecLog2, &A64Emitter::EmitVecInstr, true);
  bind(hir::Opcode::kVecExp2, &A64Emitter::EmitVecInstr, true);
  bind(hir::Opcode::kVecConvertI2F, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecConvertF2I, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecPack, &A64Emitter::EmitVecInstr);
  bind(hir::Opcode::kVecUnpack, &A64Emitter::EmitVecInstr);

  // ---- Context, Guest Memory & Synchronization (a64_seq_mem.cc) ----
  bind(hir::Opcode::kLoadContext, &A64Emitter::EmitMemInstr);
  bind(hir::Opcode::kStoreContext, &A64Emitter::EmitMemInstr);
  bind(hir::Opcode::kLoad, &A64Emitter::EmitMemInstr);
  bind(hir::Opcode::kStore, &A64Emitter::EmitMemInstr);
  bind(hir::Opcode::kMemsetZero128, &A64Emitter::EmitMemInstr);
  bind(hir::Opcode::kLoadAcquireReserve, &A64Emitter::EmitMemInstr, true);
  bind(hir::Opcode::kStoreReleaseConditional, &A64Emitter::EmitMemInstr, true);
  bind(hir::Opcode::kAtomicCompareExchange, &A64Emitter::EmitMemInstr);
  bind(hir::Opcode::kAtomicAdd, &A64Emitter::EmitMemInstr);
  bind(hir::Opcode::kAtomicExchange, &A64Emitter::EmitMemInstr);
  bind(hir::Opcode::kAtomicOr, &A64Emitter::EmitMemInstr);
  bind(hir::Opcode::kAtomicAnd, &A64Emitter::EmitMemInstr);
  bind(hir::Opcode::kAtomicXor, &A64Emitter::EmitMemInstr);
  bind(hir::Opcode::kFence, &A64Emitter::EmitMemInstr);
  bind(hir::Opcode::kLoadClock, &A64Emitter::EmitMemInstr);

  // ---- Control Flow (a64_seq_ctrl.cc) ----
  bind(hir::Opcode::kBranch, &A64Emitter::EmitCtrlInstr);
  bind(hir::Opcode::kBranchTrue, &A64Emitter::EmitCtrlInstr);
  bind(hir::Opcode::kBranchFalse, &A64Emitter::EmitCtrlInstr);
  bind(hir::Opcode::kCall, &A64Emitter::EmitCtrlInstr, true);
  bind(hir::Opcode::kCallIndirect, &A64Emitter::EmitCtrlInstr, true);
  bind(hir::Opcode::kCallExtern, &A64Emitter::EmitCtrlInstr, true);
  bind(hir::Opcode::kReturn, &A64Emitter::EmitCtrlInstr);
  bind(hir::Opcode::kLocalUnwindTarget, &A64Emitter::EmitCtrlInstr);
  bind(hir::Opcode::kLocalUnwindDispatch, &A64Emitter::EmitCtrlInstr);
  bind(hir::Opcode::kTrap, &A64Emitter::EmitCtrlInstr);
  bind(hir::Opcode::kDebugBreak, &A64Emitter::EmitCtrlInstr);

  return table;
}

consteval bool ValidateOpcodeDispatchTable(
    const std::array<A64Emitter::OpcodeDispatchEntry, hir::opcode_count>& table) noexcept {
  for (const auto& entry : table) {
    if (entry.emit_fn == nullptr) {
      return false;
    }
  }
  return true;
}

constinit const std::array<A64Emitter::OpcodeDispatchEntry, hir::opcode_count>
    k_opcode_dispatch_table = BuildOpcodeDispatchTable();

static_assert(ValidateOpcodeDispatchTable(BuildOpcodeDispatchTable()),
              "Every hir::Opcode must have a deterministic constinit A64Emitter handler");

[[nodiscard]] std::uint32_t CountBits(std::uint32_t mask) noexcept {
  return static_cast<std::uint32_t>(std::popcount(mask));
}

}  // namespace

const std::array<A64Emitter::OpcodeDispatchEntry, hir::opcode_count>&
A64Emitter::OpcodeDispatchTable() noexcept {
  return k_opcode_dispatch_table;
}

bool A64Emitter::OpcodeNeedsHelperSave(hir::Opcode opcode) noexcept {
  const auto idx = static_cast<std::size_t>(opcode);
  return (idx < k_opcode_dispatch_table.size()) && k_opcode_dispatch_table[idx].needs_helper_save;
}

A64Emitter::A64Emitter(const A64CpuFeatures& features, std::size_t initial_buffer_bytes)
    : features_(features) {
  ResetScratchBuffer(initial_buffer_bytes);
}

void A64Emitter::SetRuntimeEnv(const A64RuntimeEnv& env) noexcept {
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

bool A64Emitter::CanUseFastmemMmio() const noexcept {
  if (env_.fastmem_mmio_enabled) {
    return true;
  }
  return env_.memory != nullptr && env_.memory->IsFastmemMmioGuardActive() &&
         A64ExceptionHandler::IsInstalledProcessWide();
}

void A64Emitter::ResetScratchBuffer(std::size_t min_bytes) {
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

XReg A64Emitter::XRegFor(std::uint32_t idx) noexcept {
  assert(idx != reg_idx_forbidden_x18 && "Apple Darwin platform register x18 is forbidden");
  return XReg(idx);
}

WReg A64Emitter::WRegFor(std::uint32_t idx) noexcept {
  assert(idx != reg_idx_forbidden_x18 && "Apple Darwin platform register x18 is forbidden");
  return WReg(idx);
}

VReg A64Emitter::VRegFor(std::uint32_t idx) noexcept {
  return VReg(idx);
}

SReg A64Emitter::SRegFor(std::uint32_t idx) noexcept {
  return SReg(idx);
}

DReg A64Emitter::DRegFor(std::uint32_t idx) noexcept {
  return DReg(idx);
}

QReg A64Emitter::QRegFor(std::uint32_t idx) noexcept {
  return QReg(idx);
}

// ============================================================================
// Verified Apple Silicon ARM64 ISA Instruction Encodings
// ============================================================================

void A64Emitter::EmitBtiJc() {
  // BTI jc (HINT #38) — verified 0xD50324DF via Apple Clang 21
  cg_->dd(0xD50324DFU);
}

void A64Emitter::EmitDcZva(const XReg& rt) {
  assert(rt.getIdx() != reg_idx_forbidden_x18);
  // DC ZVA, Xt (SYS #3, C7, C4, #1, Xt) — verified 0xD50B7420 | Rt
  cg_->dd(0xD50B7420U | (rt.getIdx() & 0x1FU));
}

void A64Emitter::EmitFrint32z(const SReg& rd, const SReg& rn) {
  cg_->dd(0x1E284000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64Emitter::EmitFrint32z(const DReg& rd, const DReg& rn) {
  cg_->dd(0x1E684000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64Emitter::EmitFrint32x(const SReg& rd, const SReg& rn) {
  cg_->dd(0x1E28C000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64Emitter::EmitFrint32x(const DReg& rd, const DReg& rn) {
  cg_->dd(0x1E68C000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64Emitter::EmitFrint64z(const SReg& rd, const SReg& rn) {
  cg_->dd(0x1E294000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64Emitter::EmitFrint64z(const DReg& rd, const DReg& rn) {
  cg_->dd(0x1E694000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64Emitter::EmitFrint64x(const SReg& rd, const SReg& rn) {
  cg_->dd(0x1E29C000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64Emitter::EmitFrint64x(const DReg& rd, const DReg& rn) {
  cg_->dd(0x1E69C000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64Emitter::EmitCsscCnt(const WReg& rd, const WReg& rn) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0x5AC01C00U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64Emitter::EmitCsscCnt(const XReg& rd, const XReg& rn) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0xDAC01C00U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64Emitter::EmitCsscAbs(const WReg& rd, const WReg& rn) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0x5AC02000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64Emitter::EmitCsscAbs(const XReg& rd, const XReg& rn) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0xDAC02000U | ((rn.getIdx() & 0x1FU) << 5U) | (rd.getIdx() & 0x1FU));
}

void A64Emitter::EmitCsscSmax(const WReg& rd, const WReg& rn, const WReg& rm) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18 &&
         rm.getIdx() != reg_idx_forbidden_x18);
  // FEAT_CSSC SMAX Wd, Wn, Wm — verified 0x1AC06000 via Apple Clang 21
  cg_->dd(0x1AC06000U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
          (rd.getIdx() & 0x1FU));
}

void A64Emitter::EmitCsscSmax(const XReg& rd, const XReg& rn, const XReg& rm) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18 &&
         rm.getIdx() != reg_idx_forbidden_x18);
  // FEAT_CSSC SMAX Xd, Xn, Xm — verified 0x9AC06000 via Apple Clang 21
  cg_->dd(0x9AC06000U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
          (rd.getIdx() & 0x1FU));
}

void A64Emitter::EmitCsscUmax(const WReg& rd, const WReg& rn, const WReg& rm) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18 &&
         rm.getIdx() != reg_idx_forbidden_x18);
  // FEAT_CSSC UMAX Wd, Wn, Wm — verified 0x1AC06400 via Apple Clang 21
  cg_->dd(0x1AC06400U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
          (rd.getIdx() & 0x1FU));
}

void A64Emitter::EmitCsscUmax(const XReg& rd, const XReg& rn, const XReg& rm) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18 &&
         rm.getIdx() != reg_idx_forbidden_x18);
  // FEAT_CSSC UMAX Xd, Xn, Xm — verified 0x9AC06400 via Apple Clang 21
  cg_->dd(0x9AC06400U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
          (rd.getIdx() & 0x1FU));
}

void A64Emitter::EmitCsscSmin(const WReg& rd, const WReg& rn, const WReg& rm) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18 &&
         rm.getIdx() != reg_idx_forbidden_x18);
  // FEAT_CSSC SMIN Wd, Wn, Wm — verified 0x1AC06800 via Apple Clang 21
  cg_->dd(0x1AC06800U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
          (rd.getIdx() & 0x1FU));
}

void A64Emitter::EmitCsscSmin(const XReg& rd, const XReg& rn, const XReg& rm) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18 &&
         rm.getIdx() != reg_idx_forbidden_x18);
  // FEAT_CSSC SMIN Xd, Xn, Xm — verified 0x9AC06800 via Apple Clang 21
  cg_->dd(0x9AC06800U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
          (rd.getIdx() & 0x1FU));
}

void A64Emitter::EmitCsscUmin(const WReg& rd, const WReg& rn, const WReg& rm) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18 &&
         rm.getIdx() != reg_idx_forbidden_x18);
  // FEAT_CSSC UMIN Wd, Wn, Wm — verified 0x1AC06C00 via Apple Clang 21
  cg_->dd(0x1AC06C00U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
          (rd.getIdx() & 0x1FU));
}

void A64Emitter::EmitCsscUmin(const XReg& rd, const XReg& rn, const XReg& rm) {
  assert(rd.getIdx() != reg_idx_forbidden_x18 && rn.getIdx() != reg_idx_forbidden_x18 &&
         rm.getIdx() != reg_idx_forbidden_x18);
  // FEAT_CSSC UMIN Xd, Xn, Xm — verified 0x9AC06C00 via Apple Clang 21
  cg_->dd(0x9AC06C00U | ((rm.getIdx() & 0x1FU) << 16U) | ((rn.getIdx() & 0x1FU) << 5U) |
          (rd.getIdx() & 0x1FU));
}

void A64Emitter::EmitMrsFpsr(const XReg& rt) {
  assert(rt.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0xD53B4420U | (rt.getIdx() & 0x1FU));
}

void A64Emitter::EmitMsrFpsr(const XReg& rt) {
  assert(rt.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0xD51B4420U | (rt.getIdx() & 0x1FU));
}

void A64Emitter::EmitMrsFpcr(const XReg& rt) {
  assert(rt.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0xD53B4400U | (rt.getIdx() & 0x1FU));
}

void A64Emitter::EmitMsrFpcr(const XReg& rt) {
  assert(rt.getIdx() != reg_idx_forbidden_x18);
  cg_->dd(0xD51B4400U | (rt.getIdx() & 0x1FU));
}

void A64Emitter::EmitMrsCntvct(const XReg& rt) {
  assert(rt.getIdx() != reg_idx_forbidden_x18);
  // MRS Xt, CNTVCT_EL0 (S3_3_C14_C0_2) — verified 0xD53BE040 | Rt
  cg_->dd(0xD53BE040U | (rt.getIdx() & 0x1FU));
}

// ============================================================================
// Immediate-Range-Guarded ARM64 ALU & Load/Store Helpers (x18-Free!)
// ============================================================================

void A64Emitter::EmitAddImmSafe(const XReg& dst, const XReg& src, std::int64_t imm) {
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

void A64Emitter::EmitAddImmSafe(const WReg& dst, const WReg& src, std::int64_t imm) {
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

void A64Emitter::EmitSubImmSafe(const XReg& dst, const XReg& src, std::int64_t imm) {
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

void A64Emitter::EmitSubImmSafe(const WReg& dst, const WReg& src, std::int64_t imm) {
  assert(dst.getIdx() != reg_idx_forbidden_x18 && src.getIdx() != reg_idx_forbidden_x18);
  const auto neg_u32 = 0U - static_cast<std::uint32_t>(imm);
  EmitAddImmSafe(dst, src, static_cast<std::int64_t>(static_cast<std::int32_t>(neg_u32)));
}

void A64Emitter::EmitAndImmSafe(const XReg& dst, const XReg& src, std::uint64_t imm) {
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

void A64Emitter::EmitAndImmSafe(const WReg& dst, const WReg& src, std::uint32_t imm) {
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

void A64Emitter::EmitOrrImmSafe(const XReg& dst, const XReg& src, std::uint64_t imm) {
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

void A64Emitter::EmitOrrImmSafe(const WReg& dst, const WReg& src, std::uint32_t imm) {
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

void A64Emitter::EmitEorImmSafe(const XReg& dst, const XReg& src, std::uint64_t imm) {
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

void A64Emitter::EmitEorImmSafe(const WReg& dst, const WReg& src, std::uint32_t imm) {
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

void A64Emitter::EmitLdrOffsetSafe(const WReg& dst, const XReg& base, std::int64_t offset,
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

void A64Emitter::EmitLdrOffsetSafe(const XReg& dst, const XReg& base, std::int64_t offset) {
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

void A64Emitter::EmitLdrOffsetSafe(const SReg& dst, const XReg& base, std::int64_t offset) {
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

void A64Emitter::EmitLdrOffsetSafe(const DReg& dst, const XReg& base, std::int64_t offset) {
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

void A64Emitter::EmitLdrOffsetSafe(const QReg& dst, const XReg& base, std::int64_t offset) {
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

void A64Emitter::EmitStrOffsetSafe(const WReg& src, const XReg& base, std::int64_t offset,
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

void A64Emitter::EmitStrOffsetSafe(const XReg& src, const XReg& base, std::int64_t offset) {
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

void A64Emitter::EmitStrOffsetSafe(const SReg& src, const XReg& base, std::int64_t offset) {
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

void A64Emitter::EmitStrOffsetSafe(const DReg& src, const XReg& base, std::int64_t offset) {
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

void A64Emitter::EmitStrOffsetSafe(const QReg& src, const XReg& base, std::int64_t offset) {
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
// Stack & Operand Materialization Helpers
// ============================================================================

void A64Emitter::EmitLoadStack64(const XReg& dst, std::int32_t sp_offset) {
  assert(sp_offset >= 0 && (static_cast<std::uint32_t>(sp_offset) & 7U) == 0U);
  EmitLdrOffsetSafe(dst, cg_->sp, static_cast<std::int64_t>(sp_offset));
}

void A64Emitter::EmitStoreStack64(const XReg& src, std::int32_t sp_offset) {
  assert(sp_offset >= 0 && (static_cast<std::uint32_t>(sp_offset) & 7U) == 0U);
  EmitStrOffsetSafe(src, cg_->sp, static_cast<std::int64_t>(sp_offset));
}

void A64Emitter::EmitLoadStack64(const DReg& dst, std::int32_t sp_offset) {
  assert(sp_offset >= 0 && (static_cast<std::uint32_t>(sp_offset) & 7U) == 0U);
  EmitLdrOffsetSafe(dst, cg_->sp, static_cast<std::int64_t>(sp_offset));
}

void A64Emitter::EmitStoreStack64(const DReg& src, std::int32_t sp_offset) {
  assert(sp_offset >= 0 && (static_cast<std::uint32_t>(sp_offset) & 7U) == 0U);
  EmitStrOffsetSafe(src, cg_->sp, static_cast<std::int64_t>(sp_offset));
}

void A64Emitter::EmitLoadStack128(const QReg& dst, std::int32_t sp_offset) {
  assert(sp_offset >= 0 && (static_cast<std::uint32_t>(sp_offset) & 15U) == 0U);
  EmitLdrOffsetSafe(dst, cg_->sp, static_cast<std::int64_t>(sp_offset));
}

void A64Emitter::EmitStoreStack128(const QReg& src, std::int32_t sp_offset) {
  assert(sp_offset >= 0 && (static_cast<std::uint32_t>(sp_offset) & 15U) == 0U);
  EmitStrOffsetSafe(src, cg_->sp, static_cast<std::int64_t>(sp_offset));
}

void A64Emitter::EmitLoadImm64(const XReg& dst, std::uint64_t imm) {
  assert(dst.getIdx() != reg_idx_forbidden_x18);
  cg_->mov_imm(dst, imm);
}

void A64Emitter::EmitLoadImm32(const WReg& dst, std::uint32_t imm) {
  assert(dst.getIdx() != reg_idx_forbidden_x18);
  cg_->mov_imm(dst, imm);
}

void A64Emitter::EmitLoadVec128Const(const VReg& dst, const hir::Vec128& constant) {
  if (constant.IsZero()) {
    cg_->movi(dst.b16, 0U);
    return;
  }
  if (constant.IsAllOnes()) {
    cg_->movi(dst.b16, 0xFFU);
    return;
  }
  // Check for single-byte splat pattern (avoids scratch GPR traffic via MOVI).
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

std::int32_t A64Emitter::SpillSlotOffset(std::int32_t slot) const noexcept {
  assert(slot >= 0);
  return spill_base_offset_ + (slot * 16);
}

XReg A64Emitter::LoadGpr64(const hir::HIRValue* val, const XReg& scratch) {
  assert(val != nullptr);
  if (val->IsConstant()) {
    EmitLoadImm64(scratch, val->ConstantMaskedUint64());
    return scratch;
  }
  if (val->assigned_reg.IsAllocated() && val->assigned_reg.reg_class == hir::RegClass::kGpr) {
    return XRegFor(val->assigned_reg.reg_index);
  }
  EmitLoadStack64(scratch, SpillSlotOffset(val->assigned_reg.spill_slot));
  return scratch;
}

WReg A64Emitter::LoadGpr32(const hir::HIRValue* val, const WReg& scratch) {
  assert(val != nullptr);
  if (val->IsConstant()) {
    EmitLoadImm32(scratch, static_cast<std::uint32_t>(val->ConstantMaskedUint64()));
    return scratch;
  }
  if (val->assigned_reg.IsAllocated() && val->assigned_reg.reg_class == hir::RegClass::kGpr) {
    return WRegFor(val->assigned_reg.reg_index);
  }
  EmitLoadStack64(XRegFor(scratch.getIdx()), SpillSlotOffset(val->assigned_reg.spill_slot));
  return scratch;
}

XReg A64Emitter::DestGpr64(const hir::HIRValue* dest, const XReg& fallback) const noexcept {
  if (dest != nullptr && dest->assigned_reg.IsAllocated() &&
      dest->assigned_reg.reg_class == hir::RegClass::kGpr) {
    return XRegFor(dest->assigned_reg.reg_index);
  }
  return fallback;
}

WReg A64Emitter::DestGpr32(const hir::HIRValue* dest, const WReg& fallback) const noexcept {
  if (dest != nullptr && dest->assigned_reg.IsAllocated() &&
      dest->assigned_reg.reg_class == hir::RegClass::kGpr) {
    return WRegFor(dest->assigned_reg.reg_index);
  }
  return fallback;
}

void A64Emitter::CommitGpr(const hir::HIRValue* dest, const XReg& reg) {
  if (dest == nullptr) {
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

void A64Emitter::CommitGpr32(const hir::HIRValue* dest, const WReg& reg) {
  if (dest == nullptr) {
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
    // 32-bit writes zero-extend upper 32 bits of the X register.
    EmitStoreStack64(XRegFor(reg.getIdx()), SpillSlotOffset(dest->assigned_reg.spill_slot));
  }
}

VReg A64Emitter::LoadVec(const hir::HIRValue* val, const VReg& scratch) {
  assert(val != nullptr);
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
  if (val->assigned_reg.IsAllocated() && val->assigned_reg.reg_class == hir::RegClass::kVec) {
    return VRegFor(val->assigned_reg.reg_index);
  }
  EmitLoadStack128(QRegFor(scratch.getIdx()), SpillSlotOffset(val->assigned_reg.spill_slot));
  return scratch;
}

VReg A64Emitter::DestVec(const hir::HIRValue* dest, const VReg& fallback) const noexcept {
  if (dest != nullptr && dest->assigned_reg.IsAllocated() &&
      dest->assigned_reg.reg_class == hir::RegClass::kVec) {
    return VRegFor(dest->assigned_reg.reg_index);
  }
  return fallback;
}

void A64Emitter::CommitVec(const hir::HIRValue* dest, const VReg& reg) {
  if (dest == nullptr) {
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

// ============================================================================
// Scoped Temporary Register Pools (x18-Free, Spill-Safe Under Full 32-Reg Use)
// ============================================================================

A64Emitter::ScopedTempGpr::ScopedTempGpr(A64Emitter& emitter, std::uint32_t avoid_mask,
                                         std::uint32_t slot_index)
    : emitter_(emitter) {
  // Allocatable caller-saved pool is x0..x15 (never x16..x23, never x18!).
  constexpr std::uint32_t k_pool_mask = 0x0000FFFFU;
  const std::uint32_t effective_avoid =
      avoid_mask | emitter_.current_instr_avoid_gpr_mask_ | emitter_.active_temp_gpr_mask_;
  const std::uint32_t free_unused = k_pool_mask & ~emitter_.used_gpr_mask_ & ~effective_avoid;
  if (free_unused != 0U) {
    reg_idx_ = static_cast<std::uint32_t>(31 - std::countl_zero(free_unused));
    emitter_.active_temp_gpr_mask_ |= (1U << reg_idx_);
    return;
  }
  // All caller-saved GPRs are used somewhere in the function: pick a non-conflicting GPR and
  // save/restore it in the dedicated temp GPR slot.
  const std::uint32_t candidates = k_pool_mask & ~effective_avoid;
  reg_idx_ = candidates != 0U ? static_cast<std::uint32_t>(31 - std::countl_zero(candidates)) : 15U;
  emitter_.active_temp_gpr_mask_ |= (1U << reg_idx_);
  save_offset_ = emitter_.temp_gpr_base_offset_ + static_cast<std::int32_t>((slot_index & 3U) * 8U);
  emitter_.EmitStoreStack64(XRegFor(reg_idx_), save_offset_);
}

A64Emitter::ScopedTempGpr::~ScopedTempGpr() {
  if (save_offset_ >= 0) {
    emitter_.EmitLoadStack64(XRegFor(reg_idx_), save_offset_);
  }
  emitter_.active_temp_gpr_mask_ &= ~(1U << reg_idx_);
}

A64Emitter::ScopedTempVec::ScopedTempVec(A64Emitter& emitter, std::uint32_t avoid_mask,
                                         std::uint32_t slot_index)
    : emitter_(emitter) {
  const std::uint32_t effective_avoid =
      avoid_mask | emitter_.current_instr_avoid_vec_mask_ | emitter_.active_temp_vec_mask_;
  const std::uint32_t free_unused = (~emitter_.used_vec_mask_) & (~effective_avoid);
  if (free_unused != 0U) {
    reg_idx_ = static_cast<std::uint32_t>(31 - std::countl_zero(free_unused));
    emitter_.active_temp_vec_mask_ |= (1U << reg_idx_);
    return;
  }
  const std::uint32_t candidates = ~effective_avoid;
  reg_idx_ = candidates != 0U ? static_cast<std::uint32_t>(31 - std::countl_zero(candidates)) : 31U;
  emitter_.active_temp_vec_mask_ |= (1U << reg_idx_);
  save_offset_ =
      emitter_.temp_vec_base_offset_ + static_cast<std::int32_t>((slot_index & 3U) * 16U);
  emitter_.EmitStoreStack128(QRegFor(reg_idx_), save_offset_);
}

A64Emitter::ScopedTempVec::~ScopedTempVec() {
  if (save_offset_ >= 0) {
    emitter_.EmitLoadStack128(QRegFor(reg_idx_), save_offset_);
  }
  emitter_.active_temp_vec_mask_ &= ~(1U << reg_idx_);
}

A64Emitter::ScopedTempVecPair::ScopedTempVecPair(A64Emitter& emitter, std::uint32_t avoid_mask)
    : emitter_(emitter) {
  const std::uint32_t effective_avoid =
      avoid_mask | emitter_.current_instr_avoid_vec_mask_ | emitter_.active_temp_vec_mask_;
  // Prefer a genuinely unused consecutive pair {vN, vN+1} (zero spill cost).
  const std::uint32_t unused = ~emitter_.used_vec_mask_;
  for (std::uint32_t idx = 30U; idx > 0U; --idx) {
    const std::uint32_t pair_mask = (3U << idx);
    if ((unused & pair_mask) == pair_mask && (effective_avoid & pair_mask) == 0U) {
      first_idx_ = idx;
      emitter_.active_temp_vec_mask_ |= pair_mask;
      return;
    }
  }
  // Fallback: pick any non-avoided consecutive pair and save/restore to temp vec slots 2 & 3.
  first_idx_ = 28U;
  for (std::uint32_t idx = 30U; idx > 0U; --idx) {
    const std::uint32_t pair_mask = (3U << idx);
    if ((effective_avoid & pair_mask) == 0U) {
      first_idx_ = idx;
      break;
    }
  }
  emitter_.active_temp_vec_mask_ |= (3U << first_idx_);
  save_off0_ = emitter_.temp_vec_base_offset_ + 32;
  save_off1_ = emitter_.temp_vec_base_offset_ + 48;
  emitter_.EmitStoreStack128(QRegFor(first_idx_), save_off0_);
  emitter_.EmitStoreStack128(QRegFor(first_idx_ + 1U), save_off1_);
}

A64Emitter::ScopedTempVecPair::~ScopedTempVecPair() {
  if (save_off0_ >= 0) {
    emitter_.EmitLoadStack128(QRegFor(first_idx_), save_off0_);
  }
  if (save_off1_ >= 0) {
    emitter_.EmitLoadStack128(QRegFor(first_idx_ + 1U), save_off1_);
  }
  emitter_.active_temp_vec_mask_ &= ~(3U << first_idx_);
}

// ============================================================================
// Live Register Save/Restore & Flag Slot Tracking
// ============================================================================

A64Emitter::LiveSaveState A64Emitter::ComputeLiveAcross(const hir::HIRInstr* instr,
                                                        bool is_cpp_helper) const noexcept {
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
        // Only caller-saved x0..x15 need saving across AAPCS64 / guest calls (x24..x28 are
        // callee-saved by both C++ helpers and guest functions).
        if (val->assigned_reg.reg_index < 16U) {
          state.gpr_mask |= (1U << val->assigned_reg.reg_index);
        }
      } else if (val->assigned_reg.reg_class == hir::RegClass::kVec) {
        const std::uint32_t r = val->assigned_reg.reg_index;
        const bool is_scalar_fp =
            (val->type == hir::TypeName::kFloat32 || val->type == hir::TypeName::kFloat64);
        if (is_scalar_fp) {
          // CPU-OPT-8: AAPCS64 guarantees C++ helpers preserve low 64-bit d8..d15!
          // Across guest-to-guest calls (is_cpp_helper == false) or caller-saved v0..v7/v16..v31,
          // save scalar f32/f64 values using narrow 8-byte DReg stores instead of 16-byte QReg.
          if (is_cpp_helper && r >= 8U && r <= 15U) {
            continue;
          }
          state.vec64_mask |= (1U << r);
        } else {
          // Full 128-bit VMX128 values require 16-byte QReg saves.
          state.vec128_mask |= (1U << r);
        }
      }
    }
  }
  state.vec64_mask &= ~state.vec128_mask;
  return state;
}

void A64Emitter::EmitSaveLiveRegs(const LiveSaveState& state) {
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

void A64Emitter::EmitRestoreLiveRegs(const LiveSaveState& state) {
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

std::int32_t A64Emitter::ComputeLiveSaveBytes(const LiveSaveState& state) noexcept {
  std::size_t off =
      static_cast<std::size_t>(CountBits(state.gpr_mask) + CountBits(state.vec64_mask)) * 8U;
  if (state.vec128_mask != 0U) {
    off = base::AlignUp(off, std::size_t{16}) +
          static_cast<std::size_t>(CountBits(state.vec128_mask)) * 16U;
  }
  return static_cast<std::int32_t>(base::AlignUp(off, std::size_t{16}));
}

void A64Emitter::EmitPushLiveRegs(const LiveSaveState& state) {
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

void A64Emitter::EmitPopLiveRegs(const LiveSaveState& state) {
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

Label& A64Emitter::NewColdLabel() {
  return cold_labels_.emplace_back();
}

void A64Emitter::DeferColdStub(std::function<void()> emit_fn) {
  const std::uint32_t saved_avoid_gpr = current_instr_avoid_gpr_mask_;
  const std::uint32_t saved_avoid_vec = current_instr_avoid_vec_mask_;
  const FpcrMode saved_fpcr = fpcr_mode_;
  deferred_cold_stubs_.emplace_back(
      [this, fn = std::move(emit_fn), saved_avoid_gpr, saved_avoid_vec, saved_fpcr]() {
        current_instr_avoid_gpr_mask_ = saved_avoid_gpr;
        current_instr_avoid_vec_mask_ = saved_avoid_vec;
        active_temp_gpr_mask_ = 0U;
        active_temp_vec_mask_ = 0U;
        fpcr_mode_ = saved_fpcr;
        fn();
      });
}

void A64Emitter::EmitCondBranch(Cond cond, Label& target) {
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

bool A64Emitter::HasFlagConsumer(const hir::HIRValue* val, hir::Opcode consumer_op) const noexcept {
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

void A64Emitter::StoreFlagSlot(const hir::HIRValue* producer, const WReg& flag_reg) {
  const auto it = flag_slots_.find(producer);
  if (it != flag_slots_.end()) {
    EmitStoreStack64(XRegFor(flag_reg.getIdx()), it->second);
  }
}

void A64Emitter::LoadFlagSlot(const hir::HIRValue* producer, const WReg& dst_reg) {
  const auto it = flag_slots_.find(producer);
  if (it != flag_slots_.end()) {
    EmitLoadStack64(XRegFor(dst_reg.getIdx()), it->second);
  } else {
    cg_->movz(dst_reg, 0U);
  }
}

Label& A64Emitter::LabelForBlock(const hir::HIRBlock* block) {
  return block_labels_[block];
}

Label& A64Emitter::TargetLabelForCondBranch(const hir::HIRInstr* branch_instr,
                                            const hir::HIRBlock* dst_block) {
  if (module_has_vmx_fp_ && fpcr_plan_.redirect_cond_branches_to_vmx_stub.contains(branch_instr)) {
    return vmx_entry_stub_labels_[dst_block];
  }
  return block_labels_[dst_block];
}

// ============================================================================
// Canonical Calling Thunks (Darwin Frame Chain + Pinned x19..x23 + Zero x18)
// ============================================================================

void* A64Emitter::EmitHostToGuestThunk(A64CodeCache& cache) {
  ResetScratchBuffer(4096U);

  // Signature: void HostToGuestThunk(PPCContext* x0, void* target_host_code x1)
  EmitBtiJc();

  // Save FP/LR + callee-saved x19..x28 + callee-saved d8..d15 + caller host FPCR (176 B, 16 B
  // aligned). Restoring caller host FPCR on exit ensures guest FPCR never leaks into C++ (H-2).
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

  // Pin canonical Xello registers from PPCContext (x0) and A64CodeCache.
  cg_->mov(cg_->x19, cg_->x0);
  cg_->mov(cg_->x24, cg_->x1);  // Target host block survives InitHost() call.
  cg_->ldr(cg_->x20, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfVirtualMembase())));
  cg_->ldr(cg_->x21, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfPhysicalMembase())));
  cg_->ldr(cg_->x22, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfDirtyTableBase())));
  EmitLoadImm64(cg_->x23, reinterpret_cast<std::uintptr_t>(cache.indirection_table_raw()));

  // Initialize host ARM64 FPCR from guest FPSCR (mandatory ReXGlue / Xenon invariant).
  if (env_.init_host_fpcr_fn != nullptr) {
    cg_->ldr(cg_->w0, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfFpscr())));
    EmitLoadImm64(cg_->x16, reinterpret_cast<std::uintptr_t>(env_.init_host_fpcr_fn));
    cg_->blr(cg_->x16);
  }

  // [CPU-NEW-01]: Save outer host_return_lr (x25) & dynamic_blr_target_pc (w26) so nested
  // ExecuteGuestCallback invocations restore outer caller state cleanly. Bind host_return_lr =
  // ctx->lr and clear dynamic_blr_target_pc = 0 on entry; when a guest `blr` / `bclr` unwinds via
  // host `RET` with a non-zero `dynamic_blr_target_pc` (`w16`), re-bind `host_return_lr = ctx->lr`,
  // resolve `w16` via indirection_table / resolve_function_thunk, and loop in O(1) Darwin stack!
  cg_->ldr(cg_->x25, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfHostReturnLr())));
  cg_->ldr(cg_->w26, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfDynamicBlrTargetPc())));
  cg_->ldr(cg_->x16, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfLr())));
  cg_->str(cg_->x16, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfHostReturnLr())));
  cg_->str(cg_->wzr, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfDynamicBlrTargetPc())));

  Label dispatch_loop;
  Label use_resolve_thunk;
  Label exit_thunk;

  cg_->L(dispatch_loop);
  cg_->blr(cg_->x24);

  cg_->ldr(cg_->w16, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfDynamicBlrTargetPc())));
  cg_->cbz(cg_->w16, exit_thunk);

  cg_->str(cg_->wzr, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfDynamicBlrTargetPc())));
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
  EmitLoadImm64(cg_->x24, reinterpret_cast<std::uintptr_t>(env_.resolve_function_thunk));
  cg_->cbnz(cg_->x24, dispatch_loop);

  cg_->L(exit_thunk);
  // Restore outer host_return_lr & dynamic_blr_target_pc before exiting to C++ host.
  cg_->str(cg_->x25, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfHostReturnLr())));
  cg_->str(cg_->w26, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfDynamicBlrTargetPc())));

  // Restore host FPCR, callee-saved state, and Darwin frame chain (H-2).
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

  // Input: x0 = extern_symbol_id, x19 = PPCContext* (pinned; x19..x23 callee-saved by AAPCS64).
  EmitBtiJc();
  cg_->stp(cg_->x29, cg_->x30, pre_ptr(cg_->sp, -16));
  cg_->mov(cg_->x29, cg_->sp);

  // Restore standard IEEE-754 RN/non-FTZ/non-DN host FPCR before entering C++ host code (H-2).
  constexpr std::uint64_t k_managed_fpcr_mask = 0x03C09F07ULL;
  EmitMrsFpcr(cg_->x16);
  EmitAndImmSafe(cg_->x16, cg_->x16, ~k_managed_fpcr_mask);
  EmitMsrFpcr(cg_->x16);

  if (env_.dispatch_extern_fn != nullptr) {
    // dispatch_extern_fn(backend_ptr, ctx, extern_symbol_id)
    cg_->mov(cg_->x2, cg_->x0);
    cg_->mov(cg_->x1, cg_->x19);
    EmitLoadImm64(cg_->x0, reinterpret_cast<std::uintptr_t>(env_.backend_ptr));
    EmitLoadImm64(cg_->x16, reinterpret_cast<std::uintptr_t>(env_.dispatch_extern_fn));
    cg_->blr(cg_->x16);
  }

  // Re-initialize host ARM64 FPCR on host-to-guest re-entry so host callbacks never leak FPCR
  // and guest mtfsf*/mtfsfi/mtfsb*/mtvscr updates take effect immediately (H-1, H-2).
  if (env_.init_host_fpcr_fn != nullptr) {
    cg_->ldr(cg_->w0, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfFpscr())));
    EmitLoadImm64(cg_->x16, reinterpret_cast<std::uintptr_t>(env_.init_host_fpcr_fn));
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

  // Input: w16 = target 32-bit guest_addr, x19 = PPCContext*.
  // Resolves / lazily JIT-compiles guest_addr and tail-branches directly to compiled host code.
  EmitBtiJc();
  cg_->stp(cg_->x29, cg_->x30, pre_ptr(cg_->sp, -32));
  cg_->mov(cg_->x29, cg_->sp);

  if (env_.resolve_function_fn != nullptr) {
    // Copy w16 (guest_addr) into w2 BEFORE resetting FPCR so EmitAndImmSafe scratch regs
    // (x16/x17) never clobber guest_addr!
    cg_->mov(cg_->w2, cg_->w16);
    cg_->mov(cg_->x1, cg_->x19);
    EmitLoadImm64(cg_->x0, reinterpret_cast<std::uintptr_t>(env_.backend_ptr));

    // Restore standard IEEE-754 host FPCR before calling C++ JIT compilation (H-2).
    constexpr std::uint64_t k_managed_fpcr_mask = 0x03C09F07ULL;
    EmitMrsFpcr(cg_->x16);
    EmitAndImmSafe(cg_->x16, cg_->x16, ~k_managed_fpcr_mask);
    EmitMsrFpcr(cg_->x16);

    EmitLoadImm64(cg_->x17, reinterpret_cast<std::uintptr_t>(env_.resolve_function_fn));
    cg_->blr(cg_->x17);
  } else {
    cg_->movz(cg_->x0, 0U);
  }

  // Re-sync guest FPCR before branching into the resolved target (H-2).
  if (env_.init_host_fpcr_fn != nullptr) {
    cg_->str(cg_->x0, ptr(cg_->sp, 16));
    cg_->ldr(cg_->w0, ptr(cg_->x19, static_cast<std::uint32_t>(ppc::OffsetOfFpscr())));
    EmitLoadImm64(cg_->x16, reinterpret_cast<std::uintptr_t>(env_.init_host_fpcr_fn));
    cg_->blr(cg_->x16);
    cg_->ldr(cg_->x0, ptr(cg_->sp, 16));
  }

  cg_->ldp(cg_->x29, cg_->x30, post_ptr(cg_->sp, 32));

  Label unresolved;
  cg_->cbz(cg_->x0, unresolved);
  cg_->br(cg_->x0);  // Tail-branch directly into target block (lands on BTI jc).

  cg_->L(unresolved);
  cg_->ret();

  cg_->ready();
  assert((cg_->getSize() % sizeof(std::uint32_t)) == 0U);
  const auto* words = reinterpret_cast<const std::uint32_t*>(cg_->getCode());
  return cache.CommitCode(std::span{words, cg_->getSize() / sizeof(std::uint32_t)});
}

// ============================================================================
// Shared Optimization Pattern Helpers (CPU-OPT-5, CPU-OPT-11, CPU-OPT-12)
// ============================================================================

namespace {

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

bool A64Emitter::IsGuaranteedSinglePageAccess(const hir::HIRValue* ea_val,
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

A64Emitter::SelectMinMaxMatch A64Emitter::MatchSelectMinMax(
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

const hir::HIRInstr* A64Emitter::FindFusedExtractBit(
    const hir::HIRInstr* branch_instr) const noexcept {
  const auto it = fused_branch_to_extract_bit_.find(branch_instr);
  return (it != fused_branch_to_extract_bit_.end()) ? it->second : nullptr;
}

// ============================================================================
// Module Frame Analysis, Prologue/Epilogue & Emission Loop
// ============================================================================

void A64Emitter::AnalyzeFrame(const hir::HIRModule& module) {
  used_gpr_mask_ = module.UsedGprMask();
  used_vec_mask_ = module.UsedVecMask();
  // Never allow x18 or pinned x19..x23 to be treated as allocatable GPRs.
  used_gpr_mask_ &= 0x1F00FFFFU;
  callee_save_gpr_mask_ = used_gpr_mask_ & 0x1F000000U;  // x24..x28
  spill_slot_count_ = module.SpillSlotCount();

  all_values_.clear();
  flag_slots_.clear();
  fused_elided_instrs_.clear();
  fused_branch_to_extract_bit_.clear();
  block_labels_.clear();
  vmx_entry_stub_labels_.clear();
  local_unwind_pcs_.clear();
  local_unwind_labels_.clear();
  fpcr_plan_ = ModuleFpcrPlan{};
  needs_helper_save_area_ = false;
  module_has_vmx_fp_ = false;
  fpcr_mode_ = FpcrMode::kScalar;

  std::uint32_t flag_slot_count = 0U;

  for (const hir::HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
    block_labels_.try_emplace(b);
    for (const hir::HIRInstr* instr = b->instr_head; instr != nullptr; instr = instr->next) {
      if (InstrUsesVmxFpcrSync(instr)) {
        module_has_vmx_fp_ = true;
      }
      if (OpcodeNeedsHelperSave(instr->opcode)) {
        needs_helper_save_area_ = true;
      }
      if (instr->dest != nullptr && !instr->dest->IsConstant()) {
        all_values_.push_back(instr->dest);
      }
      if (instr->opcode == hir::Opcode::kLocalUnwindTarget) {
        const auto ret_pc = static_cast<std::uint32_t>(instr->src1.offset);
        if (local_unwind_labels_.try_emplace(ret_pc).second) {
          local_unwind_pcs_.push_back(ret_pc);
        }
      }
      if (instr->opcode == hir::Opcode::kDidCarry || instr->opcode == hir::Opcode::kDidSaturate) {
        const hir::HIRValue* producer = instr->src1.value;
        if (producer != nullptr && !flag_slots_.contains(producer)) {
          flag_slots_.emplace(producer, static_cast<std::int32_t>(flag_slot_count));
          ++flag_slot_count;
        }
      }
      // CPU-OPT-11: Elide single-use Compare* consumed only by FEAT_CSSC SMIN/SMAX/UMIN/UMAX.
      if (features_.feat_cssc && instr->opcode == hir::Opcode::kSelect) {
        const SelectMinMaxMatch mm = MatchSelectMinMax(instr);
        if (mm.kind != SelectMinMaxKind::kNone && mm.cmp_instr != nullptr &&
            mm.cmp_instr->block == b && mm.cmp_instr->dest != nullptr &&
            mm.cmp_instr->dest->HasSingleUse()) {
          fused_elided_instrs_.insert(mm.cmp_instr);
        }
      }
      // CPU-OPT-5: Fuse single-use constant-bit kExtractBit -> kBranchTrue/kBranchFalse into
      // single-instruction ARM64 TBNZ/TBZ when source value remains live through the branch.
      if ((instr->opcode == hir::Opcode::kBranchTrue ||
           instr->opcode == hir::Opcode::kBranchFalse) &&
          instr->src1.value != nullptr && instr->src1.value->def != nullptr &&
          instr->src1.value->HasSingleUse()) {
        const hir::HIRInstr* eb = instr->src1.value->def;
        if (eb->opcode == hir::Opcode::kExtractBit && eb->block == b && eb->src1.value != nullptr &&
            eb->src2.value != nullptr && eb->src2.value->IsConstant() &&
            eb->src2.value->ConstantMaskedUint64() < hir::TypeBitSize(eb->src1.value->type)) {
          const hir::HIRValue* src = eb->src1.value;
          const bool src_safe_at_branch =
              (eb->next == instr) || src->IsConstant() || (src->live_end >= instr->ordinal);
          if (src_safe_at_branch) {
            fused_elided_instrs_.insert(eb);
            fused_branch_to_extract_bit_.emplace(instr, eb);
          }
        }
      }
    }
  }

  // Lay out stack frame offsets (all 16-byte aligned).
  // Place ALL fixed-size hot regions (callee-saves, emergency temps, helper vec I/O, and live
  // caller-save area) BEFORE variable-size flag/spill areas so they ALWAYS reside at small
  // offsets (< 1024 B from sp) and NEVER touch x16/x17 even on > 32 KiB frames (C-7).
  std::int32_t cursor = 16;  // [sp + 0..15] = saved x29, x30

  callee_save_offset_ = cursor;
  const std::uint32_t callee_save_count = CountBits(callee_save_gpr_mask_);
  cursor += static_cast<std::int32_t>(
      base::AlignUp(static_cast<std::size_t>(callee_save_count) * std::size_t{8}, std::size_t{16}));

  // Reserve emergency scratch slots for temp GPRs (32 B) and temp Vec128s (64 B).
  temp_gpr_base_offset_ = cursor;
  cursor += 32;
  temp_vec_base_offset_ = cursor;
  cursor += 64;

  // Dedicated 48 B (3x16 B) Vec128 helper argument/output staging buffer disjoint from
  // ScopedTempVec save slots so full 32-NEON-register pressure never aliases helper I/O!
  helper_vec_arg_offset_ = cursor;
  if (needs_helper_save_area_) {
    cursor += 48;
  }

  helper_save_base_offset_ = cursor;
  if (needs_helper_save_area_) {
    // Worst-case live caller-saved save space: 16 GPRs (128 B) + align pad (8 B) + 32 QRegs (512
    // B). Total offset remains < 1024 B so EmitSaveLiveRegs/EmitRestoreLiveRegs never clobber
    // x16/x17.
    cursor += 656;
  }

  flag_slot_base_offset_ = cursor;
  for (auto& [_, slot_idx] : flag_slots_) {
    slot_idx = flag_slot_base_offset_ + (slot_idx * 8);
  }
  cursor += static_cast<std::int32_t>(
      base::AlignUp(static_cast<std::size_t>(flag_slot_count) * std::size_t{8}, std::size_t{16}));

  spill_base_offset_ = cursor;
  cursor += static_cast<std::int32_t>(spill_slot_count_ * 16U);

  frame_size_ =
      static_cast<std::int32_t>(base::AlignUp(static_cast<std::size_t>(cursor), std::size_t{16}));

  if (module_has_vmx_fp_) {
    fpcr_plan_ = ComputeModuleFpcrPlan(module);
  }
}

void A64Emitter::EmitPrologue() {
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
    if (full_pages <= 4) {
      for (std::int32_t p = 0; p < full_pages; ++p) {
        cg_->sub(cg_->sp, cg_->sp, 4U, 12U);  // sub sp, sp, #16384
        cg_->str(cg_->xzr, ptr(cg_->sp));
      }
    } else {
      Label probe_loop;
      EmitLoadImm32(cg_->w16, static_cast<std::uint32_t>(full_pages));
      cg_->L(probe_loop);
      cg_->sub(cg_->sp, cg_->sp, 4U, 12U);  // sub sp, sp, #16384
      cg_->str(cg_->xzr, ptr(cg_->sp));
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

void A64Emitter::EmitFrameTeardownNoScratch() {
  // Restore callee-saved x24..x28 (callee_save_offset_ <= 64 -> immediate LDR, never touches
  // x16/x17/x0!).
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
    // Pop frame_size_ using zero-scratch shifted/unshifted ADD imm steps so w16 (guest_addr for
    // ResolveFunctionThunk), x17 (tail-branch target), and x0 (tail extern id) remain intact!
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

void A64Emitter::EmitEpilogue() {
  cg_->L(epilogue_label_);
  EmitFrameTeardownNoScratch();
  cg_->ret();
}

// ============================================================================
// Lazy Scalar <-> VMX128 FPCR Mode Tracking (BUG-05)
// ============================================================================

bool A64Emitter::InstrRequiresScalarFpcr(const hir::HIRInstr* instr) noexcept {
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

bool A64Emitter::InstrRequiresVmxFpcr(const hir::HIRInstr* instr) noexcept {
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

bool A64Emitter::InstrUsesVmxFpcrSync(const hir::HIRInstr* instr) noexcept {
  if (instr == nullptr) {
    return false;
  }
  if (InstrRequiresVmxFpcr(instr)) {
    return true;
  }
  return instr->opcode == hir::Opcode::kCallExtern &&
         instr->src1.offset == ppc::ppc_internal_sync_vscr_extern_id;
}

void A64Emitter::EmitSyncScalarFpcr() {
  // Synchronizes ARM64 host FPCR to PPCFPSCR::ComputeHostScalarFpcr(ctx->fpscr).
  // Clobbers only x16, x17, and NZCV; skips `msr fpcr` whenever target == current.
  CodeGenerator& cg = *cg_;
  Label non_default_fpscr;
  Label apply_fpcr;
  Label done;

  EmitMrsFpcr(cg.x16);
  cg.ldr(cg.w17, ptr(cg.x19, static_cast<std::uint32_t>(ppc::OffsetOfFpscr())));
  cg.tst(cg.w17, 7U);  // bits [2:0] = NI | RN[1:0]
  cg.b(NE, non_default_fpscr);

  // Common fast path (fpscr[2:0] == 0: RN, IEEE, DN=1, FZ=0, AH=0, FIZ=0).
  cg.and_(cg.x17, cg.x16, ~0x03C00000ULL);
  cg.and_(cg.x17, cg.x17, ~0x00000003ULL);
  cg.orr(cg.x17, cg.x17, 0x02000000ULL);
  cg.b(apply_fpcr);

  // General path: map PPC RN[1:0] -> ARM64 RMode[23:22] ({b0, b0^b1}) and NI -> FZ(24).
  cg.L(non_default_fpscr);
  cg.eor(cg.w16, cg.w17, cg.w17, LSR, 1U);  // w16[0] = b0 ^ b1 (ARM64 RMode[0])
  cg.and_(cg.w16, cg.w16, 1U);
  cg.bfi(cg.w16, cg.w17, 1U, 1U);         // w16[1] = b0 (ARM64 RMode[1])
  cg.lsr(cg.w17, cg.w17, 2U);             // w17[0] = NI
  cg.bfi(cg.w16, cg.w17, 2U, 1U);         // w16[2] = FZ
  cg.lsl(cg.x16, cg.x16, 22U);            // x16[24:22] = {FZ, RMode[1:0]}
  cg.orr(cg.x16, cg.x16, 0x02000000ULL);  // DN(25) = 1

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

void A64Emitter::EmitSyncVmxFpcr() {
  // Synchronizes ARM64 host FPCR to PPCFPSCR::ComputeHostVmxFpcr(ctx->vscr, features_.feat_afp).
  // Clobbers only x16, x17, and NZCV; skips `msr fpcr` whenever target == current.
  CodeGenerator& cg = *cg_;
  Label java_mode;
  Label apply_fpcr;
  Label done;

  EmitMrsFpcr(cg.x16);
  cg.ldr(cg.w17, ptr(cg.x19, static_cast<std::uint32_t>(ppc::OffsetOfVscr())));
  cg.tbz(cg.w17, 16U, java_mode);  // bit 16 = vscr_non_java_mask (0x00010000)

  // Non-Java mode (VSCR.NJ == 1): RMode=RN(0), DN=1, FZ=1 [+ AH|FIZ when FEAT_AFP supported].
  cg.and_(cg.x17, cg.x16, ~0x03C00000ULL);
  cg.orr(cg.x17, cg.x17, 0x03000000ULL);  // DN(25) | FZ(24), RMode=RN(0)
  if (features_.feat_afp) {
    cg.orr(cg.x17, cg.x17, 0x00000003ULL);  // AH(1) | FIZ(0)
  } else {
    cg.and_(cg.x17, cg.x17, ~0x00000003ULL);
  }
  cg.b(apply_fpcr);

  // Java / IEEE mode (VSCR.NJ == 0): RMode=RN(0), DN=1, FZ=0, AH=0, FIZ=0 ([CPU-NEW-04]).
  // Keeps FPCR.AH = 0 (~0x00000003ULL) matching PPCFPSCR::ComputeHostVmxFpcr so Java-mode
  // FMINNM/FMAXNM/NaN sign/subnormals stay 100% IEEE-exact; kVecRecip/kVecRsqrt toggle AH=1
  // locally around FRECPE/FRSQRTE only when NJ == 0.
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

void A64Emitter::EnsureFpcrMode(FpcrMode required) {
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

void A64Emitter::OnContextStoreFpcrCheck(std::int64_t offset) noexcept {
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

FpcrMode A64Emitter::StepInstrFpcrMode(const hir::HIRInstr* instr, FpcrMode cur_mode) noexcept {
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
      // CPU-OPT-9: All per-lane, kByte128 (TBL), and kBit128 shifts are inline NEON/GPR with
      // zero FPCR sensitivity!
      return cur_mode;
    case hir::Opcode::kVecLog2:
    case hir::Opcode::kVecExp2:
      return FpcrMode::kScalar;
    case hir::Opcode::kVecPack:
    case hir::Opcode::kVecUnpack: {
      // CPU-OPT-9: kFloat16_2 / kFloat16_4 require FpcrMode::kVmx (handled above by
      // InstrRequiresVmxFpcr); all integer/D3D packs & unpacks use pure integer bit-ops!
      const auto pack_type = static_cast<hir::PackType>(instr->flags & 0xFFU);
      if (pack_type == hir::PackType::kFloat16_2 || pack_type == hir::PackType::kFloat16_4) {
        return FpcrMode::kVmx;
      }
      return cur_mode;
    }
    case hir::Opcode::kLoadAcquireReserve:
    case hir::Opcode::kStoreReleaseConditional:
    case hir::Opcode::kCall:
    case hir::Opcode::kCallIndirect:
    case hir::Opcode::kReturn:
    case hir::Opcode::kLocalUnwindDispatch:
    case hir::Opcode::kTrap:
    case hir::Opcode::kDebugBreak:
      return FpcrMode::kScalar;
    case hir::Opcode::kLoadClock:
      // CPU-OPT-9: Inline ISB + MRS CNTVCT_EL0 fast path touches zero FP state; the cold
      // pause/scale fallback restores/re-syncs FpcrMode internally!
      return cur_mode;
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

ModuleFpcrPlan A64Emitter::ComputeModuleFpcrPlan(const hir::HIRModule& module) {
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
    const hir::HIRInstr* branch_instr = nullptr;  // nullptr == sequential fallthrough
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

  // Forward reachability from EntryBlock (0).
  std::vector<bool> reachable(num_blocks, false);
  {
    std::vector<std::uint32_t> stack;
    reachable[0U] = true;
    stack.push_back(0U);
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

  // Natural-loop discovery & pure-VMX128 loop-header qualification.
  std::vector<bool> promoted_vmx_header(num_blocks, false);
  std::vector<std::vector<bool>> in_loop_of(num_blocks);

  for (std::uint32_t h = 0U; h < num_blocks; ++h) {
    if (!reachable[h] || back_edge_sources[h].empty()) {
      continue;
    }

    std::vector<bool> in_loop(num_blocks, false);
    in_loop[h] = true;
    std::vector<std::uint32_t> rev_stack;
    bool any_reachable_back = false;
    for (const std::uint32_t src : back_edge_sources[h]) {
      if (!reachable[src]) {
        continue;
      }
      any_reachable_back = true;
      if (!in_loop[src]) {
        in_loop[src] = true;
        rev_stack.push_back(src);
      }
    }
    if (!any_reachable_back) {
      continue;
    }

    while (!rev_stack.empty()) {
      const std::uint32_t x = rev_stack.back();
      rev_stack.pop_back();
      for (const std::uint32_t p : in_preds[x]) {
        if (reachable[p] && !in_loop[p]) {
          in_loop[p] = true;
          rev_stack.push_back(p);
        }
      }
    }

    // Verify single-entry reducible natural loop rooted at `h`.
    if (h != 0U && in_loop[0U]) {
      continue;
    }
    bool reducible = true;
    for (std::uint32_t x = 0U; x < num_blocks; ++x) {
      if (!in_loop[x] || x == h) {
        continue;
      }
      for (const std::uint32_t p : in_preds[x]) {
        if (reachable[p] && !in_loop[p]) {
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

    // Check that all internal loop paths from `h` (when entering `h` in kVmx) stay in kVmx across
    // every intra-loop edge (including back-edges to `h`) and actually execute >= 1 VMX FP op.
    bool loop_uses_vmx = false;
    bool pure_vmx_cycles = true;
    for (std::uint32_t x = 0U; x < num_blocks && pure_vmx_cycles; ++x) {
      if (!in_loop[x]) {
        continue;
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
          if (in_loop[s.dst_idx] && (cur != FpcrMode::kVmx || left_vmx_so_far)) {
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
        if (in_loop[s.dst_idx] && (cur != FpcrMode::kVmx || left_vmx_so_far)) {
          pure_vmx_cycles = false;
          break;
        }
        ++site_cursor;
      }
    }

    if (loop_uses_vmx && pure_vmx_cycles) {
      promoted_vmx_header[h] = true;
      in_loop_of[h] = std::move(in_loop);
    }
  }

  // Optimistic greatest-fixed-point dataflow over {kUnvisited(3) > {kScalar(0), kVmx(1)} >
  // kUnknown(2)}.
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

  std::size_t wl_head = 0U;
  while (wl_head < worklist.size()) {
    const std::uint32_t u = worklist[wl_head++];
    in_worklist[u] = false;

    auto cur = static_cast<FpcrMode>(entry_state[u]);
    std::size_t site_cursor = 0U;

    auto propagate_site = [&](const OutSite& s, FpcrMode raw_mode) {
      const std::uint32_t v = s.dst_idx;
      const FpcrMode eff_mode =
          (promoted_vmx_header[v] && !in_loop_of[v][u]) ? FpcrMode::kVmx : raw_mode;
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
      if (!promoted_vmx_header[v] || in_loop_of[v][u] || raw_mode == FpcrMode::kVmx) {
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

A64EmitOutput A64Emitter::EmitModule(const hir::HIRModule& module) {
  if (module.EntryBlock() == nullptr) {
    return A64EmitOutput{};
  }

  constexpr std::size_t max_scratch_bytes = 64ULL * 1024ULL * 1024ULL;
  constexpr std::size_t long_branch_threshold_bytes = 512ULL * 1024ULL;
  constexpr std::size_t long_tbz_branch_threshold_bytes = 24ULL * 1024ULL;

  AnalyzeFrame(module);

  // Estimate required code buffer size generously (~128 bytes per HIR instruction, min 256 KiB)
  // and dynamically double on ERR_CODE_IS_TOO_BIG for huge unrolled retail functions.
  // Use the unclamped estimate for branch-range thresholds: TBZ/TBNZ has a +/-32 KiB 14-bit range
  // (vs +/-1 MiB for CBZ/CBNZ/B.cond), so widen TBZ/TBNZ proactively at 24 KiB to avoid throwing
  // Xbyak::Error(ERR_LABEL_IS_TOO_FAR) to stderr while preserving short CBZ/CBNZ/B.cond up to 512
  // KiB.
  const std::size_t raw_est_bytes = (module.InstructionCount() + 32U) * 128U;
  std::size_t est_bytes = std::min<std::size_t>(
      max_scratch_bytes, std::max<std::size_t>(default_buffer_bytes, raw_est_bytes));
  use_long_branches_ = raw_est_bytes >= long_branch_threshold_bytes;
  use_long_tbz_branches_ = use_long_branches_ || (raw_est_bytes >= long_tbz_branch_threshold_bytes);

  for (;;) {
    try {
      ResetScratchBuffer(est_bytes);

      block_labels_.clear();
      vmx_entry_stub_labels_.clear();
      cold_labels_.clear();
      deferred_cold_stubs_.clear();
      for (const hir::HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
        block_labels_.try_emplace(b);
      }
      for (const hir::HIRBlock* hdr : fpcr_plan_.vmx_stub_headers) {
        vmx_entry_stub_labels_.try_emplace(hdr);
      }
      epilogue_label_ = Label{};
      fpcr_mode_ = FpcrMode::kScalar;

      EmitPrologue();

      for (const hir::HIRBlock* block = module.EntryBlock(); block != nullptr;
           block = block->next) {
        current_block_ = block;
        if (!module_has_vmx_fp_) {
          fpcr_mode_ = FpcrMode::kScalar;
        } else {
          if (block == module.EntryBlock() && fpcr_plan_.pre_switch_function_entry_to_vmx) {
            EnsureFpcrMode(FpcrMode::kVmx);
          }
          const auto mode_it = fpcr_plan_.block_entry_mode.find(block);
          fpcr_mode_ =
              (mode_it != fpcr_plan_.block_entry_mode.end()) ? mode_it->second : FpcrMode::kUnknown;
        }

        cg_->L(block_labels_[block]);
        if (block != module.EntryBlock() && block->incoming_edge_count > 0U) {
          EmitBtiJc();
        }

        for (const hir::HIRInstr* instr = block->instr_head; instr != nullptr;
             instr = instr->next) {
          if (fused_elided_instrs_.contains(instr)) {
            continue;
          }
          if (!EmitInstr(instr)) {
            current_block_ = nullptr;
            XELLO_LOG_ERROR(base::LogCategory::kJit, "A64Emitter: unsupported HIR opcode '{}' ({})",
                            hir::OpcodeName(instr->opcode),
                            static_cast<std::uint32_t>(instr->opcode));
            return A64EmitOutput{};
          }
        }
        if (module_has_vmx_fp_ && fpcr_plan_.pre_switch_fallthrough_blocks_to_vmx.contains(block)) {
          EnsureFpcrMode(FpcrMode::kVmx);
        }
      }

      current_block_ = nullptr;
      EmitEpilogue();
      for (const hir::HIRBlock* hdr : fpcr_plan_.vmx_stub_headers) {
        cg_->L(vmx_entry_stub_labels_[hdr]);
        EmitSyncVmxFpcr();
        cg_->b(block_labels_[hdr]);
      }
      // CPU-OPT-6: Emit deferred cold slow-path stubs strictly AFTER EmitEpilogue() so hot basic
      // blocks remain tightly packed in L1 I-cache.
      for (const auto& stub : deferred_cold_stubs_) {
        stub();
      }
      cg_->ready();

      assert((cg_->getSize() % sizeof(std::uint32_t)) == 0U);
      const auto* words = reinterpret_cast<const std::uint32_t*>(cg_->getCode());
      return A64EmitOutput{
          .ok = true,
          .words = std::span{words, cg_->getSize() / sizeof(std::uint32_t)},
      };
    } catch (const Error& err) {
      current_block_ = nullptr;
      const int code = static_cast<int>(err);
      const std::size_t current_cap = code_buffer_.size() * sizeof(std::uint32_t);
      if (code == ERR_CODE_IS_TOO_BIG && current_cap < max_scratch_bytes) {
        est_bytes = std::min<std::size_t>(std::max(est_bytes, current_cap) * 2U, max_scratch_bytes);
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
      XELLO_LOG_ERROR(base::LogCategory::kJit,
                      "A64Emitter: xbyak_aarch64 emission error ({}: {}) for {} HIR instrs", code,
                      err.what(), module.InstructionCount());
      return A64EmitOutput{};
    }
  }
}

bool A64Emitter::EmitInstr(const hir::HIRInstr* instr) {
  // Compute registers owned by this instruction's destination & operands so ScopedTemp*
  // allocators NEVER pick and restore over a live operand or destination register.
  current_instr_avoid_gpr_mask_ = 0U;
  current_instr_avoid_vec_mask_ = 0U;
  active_temp_gpr_mask_ = 0U;
  active_temp_vec_mask_ = 0U;

  auto mark_val = [&](const hir::HIRValue* val) noexcept {
    if (val != nullptr && val->assigned_reg.IsAllocated()) {
      if (val->assigned_reg.reg_class == hir::RegClass::kGpr) {
        current_instr_avoid_gpr_mask_ |= (1U << val->assigned_reg.reg_index);
      } else if (val->assigned_reg.reg_class == hir::RegClass::kVec) {
        current_instr_avoid_vec_mask_ |= (1U << val->assigned_reg.reg_index);
      }
    }
  };
  mark_val(instr->dest);
  mark_val(instr->GetSrcValue(1U));
  mark_val(instr->GetSrcValue(2U));
  mark_val(instr->GetSrcValue(3U));

  if (module_has_vmx_fp_) {
    if (InstrRequiresScalarFpcr(instr)) {
      EnsureFpcrMode(FpcrMode::kScalar);
    } else if (InstrRequiresVmxFpcr(instr)) {
      EnsureFpcrMode(FpcrMode::kVmx);
    }
  }

  const auto idx = static_cast<std::size_t>(instr->opcode);
  if (idx >= k_opcode_dispatch_table.size()) {
    return false;
  }
  const OpcodeEmitFn emit_fn = k_opcode_dispatch_table[idx].emit_fn;
  return (emit_fn != nullptr) && (this->*emit_fn)(instr);
}

}  // namespace xello::cpu::a64
