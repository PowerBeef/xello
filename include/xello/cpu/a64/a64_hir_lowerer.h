// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/base/bit_ops.h"
#include "xello/base/logging.h"
#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/a64_cpu_features.h"
#include "xello/cpu/a64/a64_reservation.h"
#include "xello/cpu/hir/hir_module.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/memory/memory.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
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

namespace xello::cpu::a64 {

// Canonical Xello ARM64 pinned register indices (strictly excluding x18!).
inline constexpr std::uint32_t reg_idx_ctx = 19U;          // x19 = PPCContext*
inline constexpr std::uint32_t reg_idx_virt_base = 20U;    // x20 = virtual_membase
inline constexpr std::uint32_t reg_idx_phys_base = 21U;    // x21 = physical_ram_backing_rw
inline constexpr std::uint32_t reg_idx_dirty_table = 22U;  // x22 = 128 KiB dirty_pages[]
inline constexpr std::uint32_t reg_idx_indir_table = 23U;  // x23 = indirection_table_base
inline constexpr std::uint32_t reg_idx_scratch0 = 16U;     // x16 = IP0 scratch
inline constexpr std::uint32_t reg_idx_scratch1 = 17U;     // x17 = IP1 scratch
inline constexpr std::uint32_t reg_idx_forbidden_x18 = 18U;

// Host-to-guest entry point signature emitted by A64Emitter::EmitHostToGuestThunk.
using HostToGuestFn = void (*)(ppc::PPCContext* ctx, void* target_host_code);

// Runtime thunk & helper pointers injected by A64Backend.
struct A64RuntimeEnv {
  void* backend_ptr = nullptr;
  ReservationTable* reservation_table = nullptr;
  A64CodeCache* code_cache = nullptr;
  memory::Memory* memory = nullptr;

  void* host_to_guest_thunk = nullptr;
  void* guest_to_host_thunk = nullptr;
  void* resolve_function_thunk = nullptr;

  void (*init_host_fpcr_fn)(std::uint32_t ppc_fpscr) noexcept = nullptr;
  void (*dispatch_extern_fn)(void* backend, ppc::PPCContext* ctx,
                             std::uint64_t extern_symbol_id) noexcept = nullptr;
  void* (*resolve_function_fn)(void* backend, ppc::PPCContext* ctx,
                               std::uint32_t guest_addr) noexcept = nullptr;
  std::uint32_t (*mmio_read32_fn)(void* backend, std::uint32_t guest_addr) noexcept = nullptr;
  void (*mmio_write32_fn)(void* backend, std::uint32_t guest_addr,
                          std::uint32_t host_value) noexcept = nullptr;
  void (*trap_dispatch_fn)(void* backend, ppc::PPCContext* ctx,
                           std::uint32_t trap_code) noexcept = nullptr;
  bool use_hardware_trap_instruction = false;
  bool fastmem_mmio_enabled = false;
};

struct A64EmitOutput {
  bool ok = false;
  std::span<const std::uint32_t> words{};
};

// Lazy ARM64 host FPCR mode tracked across basic blocks (BUG-05):
//   - kScalar:  host FPCR matches PPCContext::fpscr (IEEE unless FPSCR.NI=1, DN=1, RMode=fpscr)
//   - kVmx:     host FPCR matches PPCContext::vscr (RMode=RN, DN=1, FZ [+ AH|FIZ if AFP] if NJ=1)
//   - kUnknown: mixed/merged control-flow predecessor or modified FPSCR/VSCR; sync on next FP op.
enum class FpcrMode : std::uint8_t {
  kScalar = 0U,
  kVmx = 1U,
  kUnknown = 2U,
};

// Precomputed CFG- & loop-aware FPCR mode plan for a HIRModule (CPU-OPT-4 / P1-2).
// Classifies each block's entry FpcrMode across back-edges and identifies pure-VMX128 natural
// loops whose outside entry edges pre-switch to FpcrMode::kVmx once so loop bodies execute zero
// serializing MRS/MSR FPCR instructions.
struct ModuleFpcrPlan {
  std::unordered_map<const hir::HIRBlock*, FpcrMode> block_entry_mode;
  bool pre_switch_function_entry_to_vmx = false;
  std::unordered_set<const hir::HIRInstr*> pre_switch_uncond_branches_to_vmx;
  std::unordered_set<const hir::HIRBlock*> pre_switch_fallthrough_blocks_to_vmx;
  std::unordered_set<const hir::HIRInstr*> redirect_cond_branches_to_vmx_stub;
  std::vector<const hir::HIRBlock*> vmx_stub_headers;
};

// Canonical runtime symbol IDs materialized by RelocPolicy::EmitLoadHelperAddr.
enum class LowererHelperId : std::uint8_t {
  kBackendPtr = 0U,
  kReservationTable = 1U,
  kReservationLseBase = 2U,  // Tier-1 fast-path: granules_raw() + OffsetOfLseInFlight()
  kMmioRead32Fn = 3U,
  kMmioWrite32Fn = 4U,
  kTrapDispatchFn = 5U,
  kReserveLoad32Fn = 6U,
  kReserveLoad64Fn = 7U,
  kReserveStore32Fn = 8U,
  kReserveStore64Fn = 9U,
  kLoadClockFn = 10U,
  kVecLog2Fn = 11U,
  kVecExp2Fn = 12U,
  kClockFastStatePtr = 13U,
  kClockLastTicksPtr = 14U,
  kGuestToHostThunk = 15U,
  kResolveFunctionThunk = 16U,
};

// Fusion & elision maps computed during AnalyzeFrame and optionally refined by jump-table planning.
struct LowererFusedState {
  std::unordered_set<const hir::HIRInstr*> elided_instrs;
  std::unordered_set<const hir::HIRInstr*> fused_compare_instrs;
  std::unordered_map<const hir::HIRInstr*, const hir::HIRInstr*> branch_to_compare;
  std::unordered_map<const hir::HIRInstr*, const hir::HIRInstr*> branch_to_extract_bit;

  void Clear() noexcept {
    elided_instrs.clear();
    fused_compare_instrs.clear();
    branch_to_compare.clear();
    branch_to_extract_bit.clear();
  }
};

// Shared C-linkage runtime helpers defined in src/cpu/a64/a64_seq_{mem,vec}.cc.
extern "C" {
std::uint64_t XelloA64LoadClockHelper() noexcept;
void XelloA64VecLog2Helper(const ppc::PPCContext* ctx, const hir::Vec128* src, hir::Vec128* dst,
                           std::uint32_t use_afp) noexcept;
void XelloA64VecExp2Helper(const ppc::PPCContext* ctx, const hir::Vec128* src, hir::Vec128* dst,
                           std::uint32_t use_afp) noexcept;
}

// Non-template base shared by both Tier-1 JIT (A64Emitter) and Tier-2 AOT (AotCompiler).
// Owns the xbyak_aarch64 scratch buffer, Apple Silicon ISA encoders, range-guarded ALU/memory
// helpers, scoped temporary pools, live-register save/restore, EA translation & dirty-page
// marking, FPCR mode tracking, and frame prologue/teardown (compiled once in cpu-a64).
class A64LowererBase {
 public:
  static constexpr std::size_t default_buffer_bytes = 256U * 1024U;  // 64K ARM64 instructions
  static constexpr std::uint32_t temp_gpr_slot_count = 6U;           // 6 x 8 B = 48 B
  static constexpr std::uint32_t temp_vec_slot_count = 6U;           // 6 x 16 B = 96 B

  explicit A64LowererBase(const A64CpuFeatures& features = A64CpuFeatures::DetectHost(),
                          std::size_t initial_buffer_bytes = default_buffer_bytes);
  ~A64LowererBase() = default;

  A64LowererBase(const A64LowererBase&) = delete;
  A64LowererBase& operator=(const A64LowererBase&) = delete;

  [[nodiscard]] const A64CpuFeatures& Features() const noexcept { return features_; }
  [[nodiscard]] Xbyak_aarch64::CodeGenerator& Asm() noexcept { return *cg_; }
  [[nodiscard]] const Xbyak_aarch64::CodeGenerator& Asm() const noexcept { return *cg_; }

  // ---- Register helpers (asserting x18 is NEVER touched) ----
  [[nodiscard]] static Xbyak_aarch64::XReg XRegFor(std::uint32_t idx) noexcept;
  [[nodiscard]] static Xbyak_aarch64::WReg WRegFor(std::uint32_t idx) noexcept;
  [[nodiscard]] static Xbyak_aarch64::VReg VRegFor(std::uint32_t idx) noexcept;
  [[nodiscard]] static Xbyak_aarch64::SReg SRegFor(std::uint32_t idx) noexcept;
  [[nodiscard]] static Xbyak_aarch64::DReg DRegFor(std::uint32_t idx) noexcept;
  [[nodiscard]] static Xbyak_aarch64::QReg QRegFor(std::uint32_t idx) noexcept;
  [[nodiscard]] static constexpr std::uint32_t RegBit(const Xbyak_aarch64::Reg& reg) noexcept {
    const std::uint32_t idx = reg.getIdx();
    return idx < 32U ? (1U << idx) : 0U;
  }

  // ---- Verified Apple Silicon ISA instruction helpers ----
  void EmitBtiJc();
  void EmitDcZva(const Xbyak_aarch64::XReg& rt);
  void EmitFrint32z(const Xbyak_aarch64::SReg& rd, const Xbyak_aarch64::SReg& rn);
  void EmitFrint32z(const Xbyak_aarch64::DReg& rd, const Xbyak_aarch64::DReg& rn);
  void EmitFrint32x(const Xbyak_aarch64::SReg& rd, const Xbyak_aarch64::SReg& rn);
  void EmitFrint32x(const Xbyak_aarch64::DReg& rd, const Xbyak_aarch64::DReg& rn);
  void EmitFrint64z(const Xbyak_aarch64::SReg& rd, const Xbyak_aarch64::SReg& rn);
  void EmitFrint64z(const Xbyak_aarch64::DReg& rd, const Xbyak_aarch64::DReg& rn);
  void EmitFrint64x(const Xbyak_aarch64::SReg& rd, const Xbyak_aarch64::SReg& rn);
  void EmitFrint64x(const Xbyak_aarch64::DReg& rd, const Xbyak_aarch64::DReg& rn);
  void EmitCsscCnt(const Xbyak_aarch64::WReg& rd, const Xbyak_aarch64::WReg& rn);
  void EmitCsscCnt(const Xbyak_aarch64::XReg& rd, const Xbyak_aarch64::XReg& rn);
  void EmitCsscAbs(const Xbyak_aarch64::WReg& rd, const Xbyak_aarch64::WReg& rn);
  void EmitCsscAbs(const Xbyak_aarch64::XReg& rd, const Xbyak_aarch64::XReg& rn);
  void EmitCsscSmax(const Xbyak_aarch64::WReg& rd, const Xbyak_aarch64::WReg& rn,
                    const Xbyak_aarch64::WReg& rm);
  void EmitCsscSmax(const Xbyak_aarch64::XReg& rd, const Xbyak_aarch64::XReg& rn,
                    const Xbyak_aarch64::XReg& rm);
  void EmitCsscUmax(const Xbyak_aarch64::WReg& rd, const Xbyak_aarch64::WReg& rn,
                    const Xbyak_aarch64::WReg& rm);
  void EmitCsscUmax(const Xbyak_aarch64::XReg& rd, const Xbyak_aarch64::XReg& rn,
                    const Xbyak_aarch64::XReg& rm);
  void EmitCsscSmin(const Xbyak_aarch64::WReg& rd, const Xbyak_aarch64::WReg& rn,
                    const Xbyak_aarch64::WReg& rm);
  void EmitCsscSmin(const Xbyak_aarch64::XReg& rd, const Xbyak_aarch64::XReg& rn,
                    const Xbyak_aarch64::XReg& rm);
  void EmitCsscUmin(const Xbyak_aarch64::WReg& rd, const Xbyak_aarch64::WReg& rn,
                    const Xbyak_aarch64::WReg& rm);
  void EmitCsscUmin(const Xbyak_aarch64::XReg& rd, const Xbyak_aarch64::XReg& rn,
                    const Xbyak_aarch64::XReg& rm);
  void EmitMrsFpsr(const Xbyak_aarch64::XReg& rt);
  void EmitMsrFpsr(const Xbyak_aarch64::XReg& rt);
  void EmitMrsFpcr(const Xbyak_aarch64::XReg& rt);
  void EmitMsrFpcr(const Xbyak_aarch64::XReg& rt);
  void EmitMrsCntvct(const Xbyak_aarch64::XReg& rt);
  void EmitMrsCntfrq(const Xbyak_aarch64::XReg& rt);

  [[nodiscard]] static bool OpcodeNeedsHelperSave(hir::Opcode opcode) noexcept;

  // Returns true iff `value` is a valid ARM64 N:immr:imms logical bitmask immediate for
  // `reg_bits` (32 or 64) so AND/ORR/EOR immediate forms never throw in xbyak_aarch64.
  [[nodiscard]] static constexpr bool IsArm64BitmaskImm(std::uint64_t value,
                                                        std::uint32_t reg_bits) noexcept {
    if (reg_bits != 32U && reg_bits != 64U) {
      return false;
    }
    if (reg_bits == 32U) {
      value &= 0xFFFFFFFFULL;
      if (value == 0ULL || value == 0xFFFFFFFFULL) {
        return false;
      }
      value |= (value << 32U);
    } else if (value == 0ULL || value == ~0ULL) {
      return false;
    }
    std::uint32_t size = 64U;
    for (const std::uint32_t cand : {2U, 4U, 8U, 16U, 32U}) {
      if (value == std::rotl(value, static_cast<int>(cand))) {
        size = cand;
        break;
      }
    }
    const std::uint64_t elem_mask = (size == 64U) ? ~0ULL : ((1ULL << size) - 1ULL);
    const std::uint64_t elem = value & elem_mask;
    const std::uint64_t rot = ((elem >> 1U) | ((elem & 1ULL) << (size - 1U))) & elem_mask;
    return std::popcount(elem ^ rot) == 2;
  }

  // ---- Immediate-range-guarded ARM64 ALU & load/store helpers (NEVER touch x18!) ----
  void EmitAddImmSafe(const Xbyak_aarch64::XReg& dst, const Xbyak_aarch64::XReg& src,
                      std::int64_t imm);
  void EmitAddImmSafe(const Xbyak_aarch64::WReg& dst, const Xbyak_aarch64::WReg& src,
                      std::int64_t imm);
  void EmitSubImmSafe(const Xbyak_aarch64::XReg& dst, const Xbyak_aarch64::XReg& src,
                      std::int64_t imm);
  void EmitSubImmSafe(const Xbyak_aarch64::WReg& dst, const Xbyak_aarch64::WReg& src,
                      std::int64_t imm);

  void EmitAndImmSafe(const Xbyak_aarch64::XReg& dst, const Xbyak_aarch64::XReg& src,
                      std::uint64_t imm);
  void EmitAndImmSafe(const Xbyak_aarch64::WReg& dst, const Xbyak_aarch64::WReg& src,
                      std::uint32_t imm);
  void EmitOrrImmSafe(const Xbyak_aarch64::XReg& dst, const Xbyak_aarch64::XReg& src,
                      std::uint64_t imm);
  void EmitOrrImmSafe(const Xbyak_aarch64::WReg& dst, const Xbyak_aarch64::WReg& src,
                      std::uint32_t imm);
  void EmitEorImmSafe(const Xbyak_aarch64::XReg& dst, const Xbyak_aarch64::XReg& src,
                      std::uint64_t imm);
  void EmitEorImmSafe(const Xbyak_aarch64::WReg& dst, const Xbyak_aarch64::WReg& src,
                      std::uint32_t imm);

  void EmitLdrOffsetSafe(const Xbyak_aarch64::WReg& dst, const Xbyak_aarch64::XReg& base,
                         std::int64_t offset, std::uint32_t byte_width = 4U);
  void EmitLdrOffsetSafe(const Xbyak_aarch64::XReg& dst, const Xbyak_aarch64::XReg& base,
                         std::int64_t offset);
  void EmitLdrOffsetSafe(const Xbyak_aarch64::SReg& dst, const Xbyak_aarch64::XReg& base,
                         std::int64_t offset);
  void EmitLdrOffsetSafe(const Xbyak_aarch64::DReg& dst, const Xbyak_aarch64::XReg& base,
                         std::int64_t offset);
  void EmitLdrOffsetSafe(const Xbyak_aarch64::QReg& dst, const Xbyak_aarch64::XReg& base,
                         std::int64_t offset);

  void EmitStrOffsetSafe(const Xbyak_aarch64::WReg& src, const Xbyak_aarch64::XReg& base,
                         std::int64_t offset, std::uint32_t byte_width = 4U);
  void EmitStrOffsetSafe(const Xbyak_aarch64::XReg& src, const Xbyak_aarch64::XReg& base,
                         std::int64_t offset);
  void EmitStrOffsetSafe(const Xbyak_aarch64::SReg& src, const Xbyak_aarch64::XReg& base,
                         std::int64_t offset);
  void EmitStrOffsetSafe(const Xbyak_aarch64::DReg& src, const Xbyak_aarch64::XReg& base,
                         std::int64_t offset);
  void EmitStrOffsetSafe(const Xbyak_aarch64::QReg& src, const Xbyak_aarch64::XReg& base,
                         std::int64_t offset);

  // ---- Stack, PPCContext & constant materialization helpers ----
  void EmitLoadStack64(const Xbyak_aarch64::XReg& dst, std::int32_t sp_offset);
  void EmitStoreStack64(const Xbyak_aarch64::XReg& src, std::int32_t sp_offset);
  void EmitLoadStack64(const Xbyak_aarch64::DReg& dst, std::int32_t sp_offset);
  void EmitStoreStack64(const Xbyak_aarch64::DReg& src, std::int32_t sp_offset);
  void EmitLoadStack128(const Xbyak_aarch64::QReg& dst, std::int32_t sp_offset);
  void EmitStoreStack128(const Xbyak_aarch64::QReg& src, std::int32_t sp_offset);
  void EmitLoadImm64(const Xbyak_aarch64::XReg& dst, std::uint64_t imm);
  void EmitLoadImm32(const Xbyak_aarch64::WReg& dst, std::uint32_t imm);
  void EmitLoadVec128Const(const Xbyak_aarch64::VReg& dst, const hir::Vec128& constant);

  // Raw [x19 + offset] PPCContext load/store helpers (preserve x17 on load; use x16/x17 safely).
  void EmitLoadContextRaw(std::int64_t offset, hir::TypeName type, std::uint8_t host_reg);
  void EmitStoreContextRaw(std::int64_t offset, hir::TypeName type, std::uint8_t host_reg);

  [[nodiscard]] std::int32_t SpillSlotOffset(std::int32_t slot) const noexcept;

  // Picks a safe temporary GPR/VReg (saving/restoring to stack if all pool registers are live).
  class ScopedTempGpr {
   public:
    ScopedTempGpr(A64LowererBase& lowerer, std::uint32_t avoid_mask, std::uint32_t slot_hint = 0U);
    ~ScopedTempGpr();

    ScopedTempGpr(const ScopedTempGpr&) = delete;
    ScopedTempGpr& operator=(const ScopedTempGpr&) = delete;

    [[nodiscard]] Xbyak_aarch64::XReg X() const noexcept { return XRegFor(reg_idx_); }
    [[nodiscard]] Xbyak_aarch64::WReg W() const noexcept { return WRegFor(reg_idx_); }
    [[nodiscard]] std::uint32_t Idx() const noexcept { return reg_idx_; }

   private:
    A64LowererBase& lowerer_;
    std::uint32_t reg_idx_ = 15U;
    std::int32_t slot_idx_ = -1;
    std::int32_t save_offset_ = -1;
  };

  class ScopedTempVec {
   public:
    ScopedTempVec(A64LowererBase& lowerer, std::uint32_t avoid_mask, std::uint32_t slot_hint = 0U);
    ~ScopedTempVec();

    ScopedTempVec(const ScopedTempVec&) = delete;
    ScopedTempVec& operator=(const ScopedTempVec&) = delete;

    [[nodiscard]] Xbyak_aarch64::VReg V() const noexcept { return VRegFor(reg_idx_); }
    [[nodiscard]] Xbyak_aarch64::SReg S() const noexcept { return SRegFor(reg_idx_); }
    [[nodiscard]] Xbyak_aarch64::DReg D() const noexcept { return DRegFor(reg_idx_); }
    [[nodiscard]] Xbyak_aarch64::QReg Q() const noexcept { return QRegFor(reg_idx_); }
    [[nodiscard]] std::uint32_t Idx() const noexcept { return reg_idx_; }

   private:
    A64LowererBase& lowerer_;
    std::uint32_t reg_idx_ = 31U;
    std::int32_t slot_idx_ = -1;
    std::int32_t save_offset_ = -1;
  };

  // RAII pair of consecutive NEON registers {vN, vN+1} for 2-register NEON TBL (vperm).
  class ScopedTempVecPair {
   public:
    ScopedTempVecPair(A64LowererBase& lowerer, std::uint32_t avoid_mask);
    ~ScopedTempVecPair();

    ScopedTempVecPair(const ScopedTempVecPair&) = delete;
    ScopedTempVecPair& operator=(const ScopedTempVecPair&) = delete;

    [[nodiscard]] Xbyak_aarch64::VReg First() const noexcept { return VRegFor(first_idx_); }
    [[nodiscard]] Xbyak_aarch64::VReg Second() const noexcept { return VRegFor(first_idx_ + 1U); }

   private:
    A64LowererBase& lowerer_;
    std::uint32_t first_idx_ = 28U;
    std::int32_t slot0_ = -1;
    std::int32_t slot1_ = -1;
    std::int32_t save_off0_ = -1;
    std::int32_t save_off1_ = -1;
  };

  // Live-register save/restore across guest calls and C++ runtime helpers (CPU-OPT-8).
  struct LiveSaveState {
    std::uint32_t gpr_mask = 0U;
    std::uint32_t vec64_mask = 0U;
    std::uint32_t vec128_mask = 0U;
  };

  void EmitSaveLiveRegs(const LiveSaveState& state);
  void EmitRestoreLiveRegs(const LiveSaveState& state);

  [[nodiscard]] static std::int32_t ComputeLiveSaveBytes(const LiveSaveState& state) noexcept;
  void EmitPushLiveRegs(const LiveSaveState& state);
  void EmitPopLiveRegs(const LiveSaveState& state);

  [[nodiscard]] Xbyak_aarch64::Label& NewColdLabel();
  void EmitCondBranch(Xbyak_aarch64::Cond cond, Xbyak_aarch64::Label& target);
  void EmitCbzBranch(const Xbyak_aarch64::XReg& reg, Xbyak_aarch64::Label& target);

  [[nodiscard]] bool HasFlagConsumer(const hir::HIRValue* val,
                                     hir::Opcode consumer_op) const noexcept;
  void StoreFlagSlot(const hir::HIRValue* producer, const Xbyak_aarch64::WReg& flag_reg);
  void LoadFlagSlot(const hir::HIRValue* producer, const Xbyak_aarch64::WReg& dst_reg);

  [[nodiscard]] Xbyak_aarch64::Label& LabelForBlock(const hir::HIRBlock* block);
  [[nodiscard]] Xbyak_aarch64::Label& EpilogueLabel() noexcept { return epilogue_label_; }
  [[nodiscard]] Xbyak_aarch64::Label& LocalUnwindLabel(std::uint32_t return_pc) {
    return local_unwind_labels_[return_pc];
  }
  [[nodiscard]] const std::vector<std::uint32_t>& LocalUnwindPcs() const noexcept {
    return local_unwind_pcs_;
  }
  [[nodiscard]] const hir::HIRBlock* CurrentBlock() const noexcept { return current_block_; }
  [[nodiscard]] std::uint32_t EverTouchedVecMask() const noexcept { return ever_touched_vec_mask_; }
  void MarkTouchedVecMask(std::uint32_t mask) noexcept { ever_touched_vec_mask_ |= mask; }

  // ---- Memory EA translation & strict store-before-dirty helpers (defined in a64_seq_mem.cc) ----
  void EmitTranslateEaToX17(const Xbyak_aarch64::WReg& ea_w, hir::MemFlags flags);
  void EmitDirtyMarkAfterStore(const Xbyak_aarch64::WReg& ea_w, hir::MemFlags flags,
                               std::uint32_t access_bytes, bool single_page_guaranteed = false);

  [[nodiscard]] static bool IsGuaranteedSinglePageAccess(const hir::HIRValue* ea_val,
                                                         std::uint32_t access_bytes) noexcept;

  enum class SelectMinMaxKind : std::uint8_t {
    kNone = 0U,
    kSmin = 1U,
    kSmax = 2U,
    kUmin = 3U,
    kUmax = 4U,
  };

  struct SelectMinMaxMatch {
    SelectMinMaxKind kind = SelectMinMaxKind::kNone;
    const hir::HIRInstr* cmp_instr = nullptr;
  };

  [[nodiscard]] static SelectMinMaxMatch MatchSelectMinMax(
      const hir::HIRInstr* select_instr) noexcept;

  [[nodiscard]] static bool IsIntCompareOpcode(hir::Opcode op) noexcept;
  [[nodiscard]] static hir::Opcode InvertIntCompare(hir::Opcode op) noexcept;
  [[nodiscard]] static Xbyak_aarch64::Cond CompareOpcodeToCond(hir::Opcode op) noexcept;
  [[nodiscard]] static bool IsSignedCompare(hir::Opcode op) noexcept;

  // Frame prologue & zero-scratch teardown (C-2, C-13).
  void EmitPrologueFrame(bool use_load_stack_probe);
  void EmitFrameTeardownNoScratch();

  // ---- Lazy Scalar <-> VMX128 FPCR mode tracking helpers (BUG-05 & CPU-OPT-4) ----
  [[nodiscard]] static bool InstrRequiresScalarFpcr(const hir::HIRInstr* instr) noexcept;
  [[nodiscard]] static bool InstrRequiresVmxFpcr(const hir::HIRInstr* instr) noexcept;
  [[nodiscard]] static bool InstrUsesVmxFpcrSync(const hir::HIRInstr* instr) noexcept;
  [[nodiscard]] static FpcrMode StepInstrFpcrMode(const hir::HIRInstr* instr,
                                                  FpcrMode cur_mode) noexcept;
  [[nodiscard]] static ModuleFpcrPlan ComputeModuleFpcrPlan(const hir::HIRModule& module);

  [[nodiscard]] bool ModuleHasVmxFp() const noexcept { return module_has_vmx_fp_; }
  [[nodiscard]] FpcrMode CurrentFpcrMode() const noexcept { return fpcr_mode_; }
  void SetCurrentFpcrMode(FpcrMode mode) noexcept { fpcr_mode_ = mode; }
  void EmitSyncScalarFpcr();
  void EmitSyncVmxFpcr();
  void EnsureFpcrMode(FpcrMode required);
  void OnContextStoreFpcrCheck(std::int64_t offset) noexcept;
  [[nodiscard]] bool ShouldPreSwitchBranchToVmx(const hir::HIRInstr* branch_instr) const noexcept {
    return fpcr_plan_.pre_switch_uncond_branches_to_vmx.contains(branch_instr);
  }
  [[nodiscard]] Xbyak_aarch64::Label& TargetLabelForCondBranch(const hir::HIRInstr* branch_instr,
                                                               const hir::HIRBlock* dst_block);

 protected:
  void ResetScratchBuffer(std::size_t min_bytes);

  A64CpuFeatures features_{};

  std::vector<std::uint32_t> code_buffer_;
  std::unique_ptr<Xbyak_aarch64::CodeGenerator> cg_;

  // Per-function compilation state (reset on every EmitModuleCore call).
  std::uint32_t used_gpr_mask_ = 0U;
  std::uint32_t used_vec_mask_ = 0U;
  std::uint32_t ever_touched_vec_mask_ = 0U;
  std::uint32_t promoted_avoid_gpr_mask_ = 0U;
  std::uint32_t promoted_avoid_vec_mask_ = 0U;
  std::uint32_t callee_save_gpr_mask_ = 0U;
  std::uint32_t spill_slot_count_ = 0U;
  bool needs_helper_save_area_ = false;
  bool use_long_branches_ = false;
  bool use_long_tbz_branches_ = false;
  std::uint32_t current_instr_avoid_gpr_mask_ = 0U;
  std::uint32_t current_instr_avoid_vec_mask_ = 0U;
  std::uint32_t active_temp_gpr_mask_ = 0U;
  std::uint32_t active_temp_vec_mask_ = 0U;
  std::uint32_t active_temp_gpr_slot_mask_ = 0U;
  std::uint32_t active_temp_vec_slot_mask_ = 0U;

  std::int32_t frame_size_ = 16;
  std::int32_t callee_save_offset_ = 16;
  std::int32_t spill_base_offset_ = 16;
  std::int32_t flag_slot_base_offset_ = 16;
  std::int32_t temp_gpr_base_offset_ = 16;
  std::int32_t temp_vec_base_offset_ = 16;
  std::int32_t helper_vec_arg_offset_ = 16;
  std::int32_t helper_save_base_offset_ = 16;

  std::vector<const hir::HIRValue*> all_values_;
  std::unordered_map<const hir::HIRValue*, std::int32_t> flag_slots_;
  std::unordered_map<const hir::HIRBlock*, Xbyak_aarch64::Label> block_labels_;
  std::unordered_map<const hir::HIRBlock*, Xbyak_aarch64::Label> vmx_entry_stub_labels_;
  std::vector<std::uint32_t> local_unwind_pcs_;
  std::unordered_map<std::uint32_t, Xbyak_aarch64::Label> local_unwind_labels_;
  std::deque<Xbyak_aarch64::Label> cold_labels_;
  ModuleFpcrPlan fpcr_plan_{};
  Xbyak_aarch64::Label epilogue_label_{};
  const hir::HIRBlock* current_block_ = nullptr;
  bool module_has_vmx_fp_ = false;
  FpcrMode fpcr_mode_ = FpcrMode::kScalar;
};

// ============================================================================
// Policy-Parameterized Unified ARM64 HIR Instruction Lowerer (CPU-ARCH-NOTE)
// ============================================================================
// Instantiated for:
//   - Tier1RelocPolicy (src/cpu/a64/a64_emitter.cc + a64_seq_*.cc): zero-overhead direct JIT
//   - AotRelocPolicy   (src/cpu/aot/aot_compiler.cc): relocatable .xlaot with cross-call promoted
//                      PPCContext slots, AotContextSummary, polymorphic devirtualization & O(1)
//                      PC-relative jump tables.
template <typename RelocPolicy>
class A64HirInstructionLowerer : public A64LowererBase {
 public:
  using OpcodeEmitFn = bool (A64HirInstructionLowerer::*)(const hir::HIRInstr*);

  struct OpcodeDispatchEntry {
    OpcodeEmitFn emit_fn = nullptr;
    bool needs_helper_save = false;
  };

  struct LowerResult {
    bool ok = false;
    std::span<const std::uint32_t> words{};
    std::size_t cold_stubs_emitted = 0U;
    std::string error;
  };

  template <typename... PolicyArgs>
  explicit A64HirInstructionLowerer(const A64CpuFeatures& features,
                                    std::size_t initial_buffer_bytes, PolicyArgs&&... policy_args)
      : A64LowererBase(features, initial_buffer_bytes),
        policy_(std::forward<PolicyArgs>(policy_args)...) {}

  [[nodiscard]] RelocPolicy& Policy() noexcept { return policy_; }
  [[nodiscard]] const RelocPolicy& Policy() const noexcept { return policy_; }

  // Deterministic compile-time HIR opcode dispatch table (zero SIOF).
  [[nodiscard]] static consteval std::array<OpcodeDispatchEntry, hir::opcode_count>
  BuildOpcodeDispatchTable() noexcept {
    std::array<OpcodeDispatchEntry, hir::opcode_count> table{};

    auto bind = [&](hir::Opcode op, OpcodeEmitFn fn,
                    bool needs_helper_save = false) constexpr noexcept {
      table[static_cast<std::size_t>(op)] = OpcodeDispatchEntry{
          .emit_fn = fn,
          .needs_helper_save = needs_helper_save,
      };
    };

    // ---- Constants, Conversions & Integer ALU ----
    bind(hir::Opcode::kComment, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kNop, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kAssign, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kCast, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kZeroExtend, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kSignExtend, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kTruncate, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kConvert, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kRound, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kByteSwap, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kAdd, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kAddWithCarry, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kSub, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kMul, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kMulHi, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kDiv, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kNeg, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kAbs, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kAnd, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kOr, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kXor, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kNot, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kShl, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kShr, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kSha, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kRotateLeft, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kCountLeadingZeros, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kPopCount, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kSelect, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kCompareEq, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kCompareNe, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kCompareSlt, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kCompareSle, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kCompareSgt, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kCompareSge, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kCompareUlt, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kCompareUle, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kCompareUgt, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kCompareUge, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kDidCarry, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kDidSaturate, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kExtractBit, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kSetBit, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kBitfieldExtract, &A64HirInstructionLowerer::EmitAluInstr);
    bind(hir::Opcode::kBitfieldInsert, &A64HirInstructionLowerer::EmitAluInstr);

    // ---- Scalar FPU ----
    bind(hir::Opcode::kFpAdd, &A64HirInstructionLowerer::EmitFpuInstr);
    bind(hir::Opcode::kFpSub, &A64HirInstructionLowerer::EmitFpuInstr);
    bind(hir::Opcode::kFpMul, &A64HirInstructionLowerer::EmitFpuInstr);
    bind(hir::Opcode::kFpDiv, &A64HirInstructionLowerer::EmitFpuInstr);
    bind(hir::Opcode::kFpMulAdd, &A64HirInstructionLowerer::EmitFpuInstr);
    bind(hir::Opcode::kFpMulSub, &A64HirInstructionLowerer::EmitFpuInstr);
    bind(hir::Opcode::kFpNeg, &A64HirInstructionLowerer::EmitFpuInstr);
    bind(hir::Opcode::kFpAbs, &A64HirInstructionLowerer::EmitFpuInstr);
    bind(hir::Opcode::kFpSqrt, &A64HirInstructionLowerer::EmitFpuInstr);
    bind(hir::Opcode::kFpRecip, &A64HirInstructionLowerer::EmitFpuInstr);
    bind(hir::Opcode::kFpRsqrt, &A64HirInstructionLowerer::EmitFpuInstr);
    bind(hir::Opcode::kFpMin, &A64HirInstructionLowerer::EmitFpuInstr);
    bind(hir::Opcode::kFpMax, &A64HirInstructionLowerer::EmitFpuInstr);
    bind(hir::Opcode::kFpCompareEq, &A64HirInstructionLowerer::EmitFpuInstr);
    bind(hir::Opcode::kFpCompareLt, &A64HirInstructionLowerer::EmitFpuInstr);
    bind(hir::Opcode::kFpCompareLe, &A64HirInstructionLowerer::EmitFpuInstr);
    bind(hir::Opcode::kFpCompareGt, &A64HirInstructionLowerer::EmitFpuInstr);
    bind(hir::Opcode::kFpCompareGe, &A64HirInstructionLowerer::EmitFpuInstr);
    bind(hir::Opcode::kFpCompareUnordered, &A64HirInstructionLowerer::EmitFpuInstr);
    bind(hir::Opcode::kFpSelect, &A64HirInstructionLowerer::EmitFpuInstr);
    bind(hir::Opcode::kFpIsNan, &A64HirInstructionLowerer::EmitFpuInstr);

    // ---- 128-bit SIMD / VMX128 ----
    bind(hir::Opcode::kVecLoadConst, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecSplat, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecExtract, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecInsert, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecPermute, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecSwizzle, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecShiftLeft, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecShiftRight, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecShiftArithRight, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecAdd, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecSub, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecMul, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecMulAdd, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecNeg, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecAbs, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecMin, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecMax, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecAnd, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecAndNot, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecOr, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecXor, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecNot, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecSelect, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecCompareEq, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecCompareGt, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecCompareGe, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecCompareCr6, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecDotProduct3, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecDotProduct4, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecFloor, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecCeil, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecTrunc, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecRound, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecRecip, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecRsqrt, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecLog2, &A64HirInstructionLowerer::EmitVecInstr, true);
    bind(hir::Opcode::kVecExp2, &A64HirInstructionLowerer::EmitVecInstr, true);
    bind(hir::Opcode::kVecConvertI2F, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecConvertF2I, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecPack, &A64HirInstructionLowerer::EmitVecInstr);
    bind(hir::Opcode::kVecUnpack, &A64HirInstructionLowerer::EmitVecInstr);

    // ---- Context, Guest Memory & Synchronization ----
    bind(hir::Opcode::kLoadContext, &A64HirInstructionLowerer::EmitMemInstr);
    bind(hir::Opcode::kStoreContext, &A64HirInstructionLowerer::EmitMemInstr);
    bind(hir::Opcode::kLoad, &A64HirInstructionLowerer::EmitMemInstr);
    bind(hir::Opcode::kStore, &A64HirInstructionLowerer::EmitMemInstr);
    bind(hir::Opcode::kMemsetZero128, &A64HirInstructionLowerer::EmitMemInstr);
    bind(hir::Opcode::kLoadAcquireReserve, &A64HirInstructionLowerer::EmitMemInstr, true);
    bind(hir::Opcode::kStoreReleaseConditional, &A64HirInstructionLowerer::EmitMemInstr, true);
    bind(hir::Opcode::kAtomicCompareExchange, &A64HirInstructionLowerer::EmitMemInstr);
    bind(hir::Opcode::kAtomicAdd, &A64HirInstructionLowerer::EmitMemInstr);
    bind(hir::Opcode::kAtomicExchange, &A64HirInstructionLowerer::EmitMemInstr);
    bind(hir::Opcode::kAtomicOr, &A64HirInstructionLowerer::EmitMemInstr);
    bind(hir::Opcode::kAtomicAnd, &A64HirInstructionLowerer::EmitMemInstr);
    bind(hir::Opcode::kAtomicXor, &A64HirInstructionLowerer::EmitMemInstr);
    bind(hir::Opcode::kFence, &A64HirInstructionLowerer::EmitMemInstr);
    bind(hir::Opcode::kLoadClock, &A64HirInstructionLowerer::EmitMemInstr);

    // ---- Control Flow ----
    bind(hir::Opcode::kBranch, &A64HirInstructionLowerer::EmitCtrlInstr);
    bind(hir::Opcode::kBranchTrue, &A64HirInstructionLowerer::EmitCtrlInstr);
    bind(hir::Opcode::kBranchFalse, &A64HirInstructionLowerer::EmitCtrlInstr);
    bind(hir::Opcode::kCall, &A64HirInstructionLowerer::EmitCtrlInstr, true);
    bind(hir::Opcode::kCallIndirect, &A64HirInstructionLowerer::EmitCtrlInstr, true);
    bind(hir::Opcode::kCallExtern, &A64HirInstructionLowerer::EmitCtrlInstr, true);
    bind(hir::Opcode::kReturn, &A64HirInstructionLowerer::EmitCtrlInstr);
    bind(hir::Opcode::kLocalUnwindTarget, &A64HirInstructionLowerer::EmitCtrlInstr);
    bind(hir::Opcode::kLocalUnwindDispatch, &A64HirInstructionLowerer::EmitCtrlInstr);
    bind(hir::Opcode::kTrap, &A64HirInstructionLowerer::EmitCtrlInstr);
    bind(hir::Opcode::kDebugBreak, &A64HirInstructionLowerer::EmitCtrlInstr);

    return table;
  }

  static constexpr std::array<OpcodeDispatchEntry, hir::opcode_count> k_dispatch_table =
      BuildOpcodeDispatchTable();

  [[nodiscard]] static const std::array<OpcodeDispatchEntry, hir::opcode_count>&
  OpcodeDispatchTable() noexcept {
    return k_dispatch_table;
  }

  // ---- Operand materialization (zero-overhead promoted-context forwarding in Tier-2) ----
  [[nodiscard]] Xbyak_aarch64::XReg LoadGpr64(const hir::HIRValue* val,
                                              const Xbyak_aarch64::XReg& scratch) {
    assert(val != nullptr);
    if (val->IsConstant()) {
      EmitLoadImm64(scratch, val->ConstantMaskedUint64());
      return scratch;
    }
    if constexpr (RelocPolicy::supports_promoted_context) {
      if (const std::optional<std::uint8_t> reg = policy_.LookupDirectPromotedSrc(val);
          reg.has_value()) {
        return XRegFor(*reg);
      }
    }
    if (val->assigned_reg.IsAllocated() && val->assigned_reg.reg_class == hir::RegClass::kGpr) {
      return XRegFor(val->assigned_reg.reg_index);
    }
    EmitLoadStack64(scratch, SpillSlotOffset(val->assigned_reg.spill_slot));
    return scratch;
  }

  [[nodiscard]] Xbyak_aarch64::WReg LoadGpr32(const hir::HIRValue* val,
                                              const Xbyak_aarch64::WReg& scratch) {
    assert(val != nullptr);
    if (val->IsConstant()) {
      EmitLoadImm32(scratch, static_cast<std::uint32_t>(val->ConstantMaskedUint64()));
      return scratch;
    }
    if constexpr (RelocPolicy::supports_promoted_context) {
      if (const std::optional<std::uint8_t> reg = policy_.LookupDirectPromotedSrc(val);
          reg.has_value()) {
        return WRegFor(*reg);
      }
    }
    if (val->assigned_reg.IsAllocated() && val->assigned_reg.reg_class == hir::RegClass::kGpr) {
      return WRegFor(val->assigned_reg.reg_index);
    }
    EmitLoadStack64(XRegFor(scratch.getIdx()), SpillSlotOffset(val->assigned_reg.spill_slot));
    return scratch;
  }

  [[nodiscard]] Xbyak_aarch64::XReg DestGpr64(const hir::HIRValue* dest,
                                              const Xbyak_aarch64::XReg& fallback) const noexcept {
    if (dest != nullptr) {
      if constexpr (RelocPolicy::supports_promoted_context) {
        if (const std::optional<std::uint8_t> reg = policy_.LookupDirectPromotedDst(dest);
            reg.has_value()) {
          return XRegFor(*reg);
        }
      }
      if (dest->assigned_reg.IsAllocated() && dest->assigned_reg.reg_class == hir::RegClass::kGpr) {
        return XRegFor(dest->assigned_reg.reg_index);
      }
    }
    return fallback;
  }

  [[nodiscard]] Xbyak_aarch64::WReg DestGpr32(const hir::HIRValue* dest,
                                              const Xbyak_aarch64::WReg& fallback) const noexcept {
    if (dest != nullptr) {
      if constexpr (RelocPolicy::supports_promoted_context) {
        if (const std::optional<std::uint8_t> reg = policy_.LookupDirectPromotedDst(dest);
            reg.has_value()) {
          return WRegFor(*reg);
        }
      }
      if (dest->assigned_reg.IsAllocated() && dest->assigned_reg.reg_class == hir::RegClass::kGpr) {
        return WRegFor(dest->assigned_reg.reg_index);
      }
    }
    return fallback;
  }

  void CommitGpr(const hir::HIRValue* dest, const Xbyak_aarch64::XReg& reg) {
    if (dest == nullptr) {
      return;
    }
    if constexpr (RelocPolicy::supports_promoted_context) {
      if (const std::optional<std::uint8_t> target_idx = policy_.LookupDirectPromotedDst(dest);
          target_idx.has_value()) {
        const Xbyak_aarch64::XReg target = XRegFor(*target_idx);
        if (target.getIdx() != reg.getIdx()) {
          cg_->mov(target, reg);
        }
        return;
      }
    }
    if (dest->assigned_reg.IsAllocated() && dest->assigned_reg.reg_class == hir::RegClass::kGpr) {
      const Xbyak_aarch64::XReg target = XRegFor(dest->assigned_reg.reg_index);
      if (target.getIdx() != reg.getIdx()) {
        cg_->mov(target, reg);
      }
      return;
    }
    if (dest->assigned_reg.IsSpilled()) {
      EmitStoreStack64(reg, SpillSlotOffset(dest->assigned_reg.spill_slot));
    }
  }

  void CommitGpr32(const hir::HIRValue* dest, const Xbyak_aarch64::WReg& reg) {
    if (dest == nullptr) {
      return;
    }
    if constexpr (RelocPolicy::supports_promoted_context) {
      if (const std::optional<std::uint8_t> target_idx = policy_.LookupDirectPromotedDst(dest);
          target_idx.has_value()) {
        const Xbyak_aarch64::WReg target = WRegFor(*target_idx);
        if (target.getIdx() != reg.getIdx()) {
          cg_->mov(target, reg);
        }
        return;
      }
    }
    if (dest->assigned_reg.IsAllocated() && dest->assigned_reg.reg_class == hir::RegClass::kGpr) {
      const Xbyak_aarch64::WReg target = WRegFor(dest->assigned_reg.reg_index);
      if (target.getIdx() != reg.getIdx()) {
        cg_->mov(target, reg);
      }
      return;
    }
    if (dest->assigned_reg.IsSpilled()) {
      EmitStoreStack64(XRegFor(reg.getIdx()), SpillSlotOffset(dest->assigned_reg.spill_slot));
    }
  }

  [[nodiscard]] Xbyak_aarch64::VReg LoadVec(const hir::HIRValue* val,
                                            const Xbyak_aarch64::VReg& scratch) {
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
    if constexpr (RelocPolicy::supports_promoted_context) {
      if (const std::optional<std::uint8_t> reg = policy_.LookupDirectPromotedSrc(val);
          reg.has_value()) {
        return VRegFor(*reg);
      }
    }
    if (val->assigned_reg.IsAllocated() && val->assigned_reg.reg_class == hir::RegClass::kVec) {
      return VRegFor(val->assigned_reg.reg_index);
    }
    EmitLoadStack128(QRegFor(scratch.getIdx()), SpillSlotOffset(val->assigned_reg.spill_slot));
    return scratch;
  }

  [[nodiscard]] Xbyak_aarch64::VReg DestVec(const hir::HIRValue* dest,
                                            const Xbyak_aarch64::VReg& fallback) const noexcept {
    if (dest != nullptr) {
      if constexpr (RelocPolicy::supports_promoted_context) {
        if (const std::optional<std::uint8_t> reg = policy_.LookupDirectPromotedDst(dest);
            reg.has_value()) {
          return VRegFor(*reg);
        }
      }
      if (dest->assigned_reg.IsAllocated() && dest->assigned_reg.reg_class == hir::RegClass::kVec) {
        return VRegFor(dest->assigned_reg.reg_index);
      }
    }
    return fallback;
  }

  void CommitVec(const hir::HIRValue* dest, const Xbyak_aarch64::VReg& reg) {
    if (dest == nullptr) {
      return;
    }
    if constexpr (RelocPolicy::supports_promoted_context) {
      if (const std::optional<std::uint8_t> target_idx = policy_.LookupDirectPromotedDst(dest);
          target_idx.has_value()) {
        const Xbyak_aarch64::VReg target = VRegFor(*target_idx);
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
    }
    if (dest->assigned_reg.IsAllocated() && dest->assigned_reg.reg_class == hir::RegClass::kVec) {
      const Xbyak_aarch64::VReg target = VRegFor(dest->assigned_reg.reg_index);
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

  // ---- Live-register calculation across calls and C++ helpers (CPU-OPT-8) ----
  [[nodiscard]] LiveSaveState ComputeLiveAcross(const hir::HIRInstr* instr,
                                                bool is_cpp_helper = true) noexcept {
    LiveSaveState state{};
    if (instr == nullptr) {
      return state;
    }
    if (is_cpp_helper) {
      policy_.OnCppHelperCall();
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
          const std::uint32_t r = val->assigned_reg.reg_index;
          const bool is_scalar_fp = hir::IsFloatType(val->type);
          if (is_scalar_fp) {
            if (is_cpp_helper && r >= 8U && r <= 15U) {
              policy_.OnD8D15SaveElided();
              continue;
            }
            state.vec64_mask |= (1U << r);
          } else {
            state.vec128_mask |= (1U << r);
          }
        }
      }
    }
    if constexpr (RelocPolicy::supports_promoted_context) {
      if (is_cpp_helper) {
        policy_.AddPromotedLiveAcross(state);
      }
    }
    state.vec64_mask &= ~state.vec128_mask;
    return state;
  }

  void DeferColdStub(std::function<void()> emit_fn) {
    const std::uint32_t saved_avoid_gpr = current_instr_avoid_gpr_mask_;
    const std::uint32_t saved_avoid_vec = current_instr_avoid_vec_mask_;
    const FpcrMode saved_fpcr = fpcr_mode_;
    if constexpr (RelocPolicy::supports_promoted_context) {
      auto saved_policy_state = policy_.CaptureStubState();
      deferred_cold_stubs_.emplace_back([this, fn = std::move(emit_fn), saved_avoid_gpr,
                                         saved_avoid_vec, saved_fpcr,
                                         saved_policy_state = std::move(saved_policy_state)]() {
        current_instr_avoid_gpr_mask_ = saved_avoid_gpr;
        current_instr_avoid_vec_mask_ = saved_avoid_vec;
        active_temp_gpr_mask_ = 0U;
        active_temp_vec_mask_ = 0U;
        active_temp_gpr_slot_mask_ = 0U;
        active_temp_vec_slot_mask_ = 0U;
        fpcr_mode_ = saved_fpcr;
        policy_.RestoreStubState(saved_policy_state);
        fn();
      });
    } else {
      deferred_cold_stubs_.emplace_back(
          [this, fn = std::move(emit_fn), saved_avoid_gpr, saved_avoid_vec, saved_fpcr]() {
            current_instr_avoid_gpr_mask_ = saved_avoid_gpr;
            current_instr_avoid_vec_mask_ = saved_avoid_vec;
            active_temp_gpr_mask_ = 0U;
            active_temp_vec_mask_ = 0U;
            active_temp_gpr_slot_mask_ = 0U;
            active_temp_vec_slot_mask_ = 0U;
            fpcr_mode_ = saved_fpcr;
            fn();
          });
    }
  }

  [[nodiscard]] const hir::HIRInstr* FindFusedExtractBit(
      const hir::HIRInstr* branch_instr) const noexcept {
    const auto it = fused_.branch_to_extract_bit.find(branch_instr);
    return (it != fused_.branch_to_extract_bit.end()) ? it->second : nullptr;
  }

  [[nodiscard]] const hir::HIRInstr* FindFusedCompare(
      const hir::HIRInstr* branch_instr) const noexcept {
    const auto it = fused_.branch_to_compare.find(branch_instr);
    return (it != fused_.branch_to_compare.end()) ? it->second : nullptr;
  }

  // ---- Per-family HIR instruction emitters (defined in detail/a64_lowerer_*.h) ----
  bool EmitAluInstr(const hir::HIRInstr* instr);
  void EmitIntCmpFlags(const hir::HIRInstr* cmp);
  bool EmitFpuInstr(const hir::HIRInstr* instr);
  bool EmitVecInstr(const hir::HIRInstr* instr);
  bool EmitMemInstr(const hir::HIRInstr* instr);
  void EmitBeginLseInFlight(const Xbyak_aarch64::XReg& scratch_ptr);
  void EmitEndLseInFlight(const Xbyak_aarch64::XReg& scratch_ptr, bool bump_epoch);
  bool EmitCtrlInstr(const hir::HIRInstr* instr);
  void EmitDirectTableDispatch(std::uint32_t target_addr, bool is_tail = false);
  void EmitIndirectTableDispatch(bool is_tail = false);

  bool EmitInstr(const hir::HIRInstr* instr) {
    if constexpr (RelocPolicy::supports_jump_tables) {
      if (policy_.TryEmitJumpTable(*this, instr)) {
        return true;
      }
    }

    current_instr_avoid_gpr_mask_ = 0U;
    current_instr_avoid_vec_mask_ = 0U;
    active_temp_gpr_mask_ = 0U;
    active_temp_vec_mask_ = 0U;
    active_temp_gpr_slot_mask_ = 0U;
    active_temp_vec_slot_mask_ = 0U;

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
    if (idx >= k_dispatch_table.size()) {
      return false;
    }
    const OpcodeEmitFn emit_fn = k_dispatch_table[idx].emit_fn;
    return (emit_fn != nullptr) && (this->*emit_fn)(instr);
  }

  void AnalyzeFrame(const hir::HIRModule& module) {
    promoted_avoid_gpr_mask_ = policy_.ExtraUsedGprMask();
    promoted_avoid_vec_mask_ = policy_.ExtraUsedVecMask();
    used_gpr_mask_ = (module.UsedGprMask() | promoted_avoid_gpr_mask_) & 0x1F00FFFFU;
    used_vec_mask_ = module.UsedVecMask() | promoted_avoid_vec_mask_;
    callee_save_gpr_mask_ = used_gpr_mask_ & 0x1F000000U;  // x24..x28
    spill_slot_count_ = module.SpillSlotCount();

    all_values_.clear();
    flag_slots_.clear();
    fused_.Clear();
    block_labels_.clear();
    vmx_entry_stub_labels_.clear();
    local_unwind_pcs_.clear();
    local_unwind_labels_.clear();
    fpcr_plan_ = ModuleFpcrPlan{};
    needs_helper_save_area_ = false;
    module_has_vmx_fp_ = false;
    fpcr_mode_ = FpcrMode::kScalar;

    std::uint32_t flag_slot_count = 0U;
    const bool enable_cmp_fusion = policy_.EnableCompareBranchFusion();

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
            fused_.elided_instrs.insert(mm.cmp_instr);
          }
        }
        // CPU-OPT-5 & Tier-2 compare+branch fusion.
        if ((instr->opcode == hir::Opcode::kBranchTrue ||
             instr->opcode == hir::Opcode::kBranchFalse) &&
            instr->src1.value != nullptr && instr->src1.value->def != nullptr &&
            instr->src1.value->HasSingleUse()) {
          const hir::HIRInstr* src_def = instr->src1.value->def;
          if constexpr (RelocPolicy::supports_compare_branch_fusion) {
            if (enable_cmp_fusion && IsIntCompareOpcode(src_def->opcode) && src_def->block == b &&
                src_def->next == instr) {
              fused_.fused_compare_instrs.insert(src_def);
              fused_.branch_to_compare.emplace(instr, src_def);
              continue;
            }
          }
          if (src_def->opcode == hir::Opcode::kExtractBit && src_def->block == b &&
              src_def->src1.value != nullptr && src_def->src2.value != nullptr &&
              src_def->src2.value->IsConstant() &&
              src_def->src2.value->ConstantMaskedUint64() <
                  hir::TypeBitSize(src_def->src1.value->type)) {
            const hir::HIRValue* src = src_def->src1.value;
            const bool src_safe_at_branch =
                (src_def->next == instr) || src->IsConstant() || (src->live_end >= instr->ordinal);
            if (src_safe_at_branch) {
              fused_.elided_instrs.insert(src_def);
              fused_.branch_to_extract_bit.emplace(instr, src_def);
            }
          }
        }
      }
    }

    // Place ALL fixed-size hot regions BEFORE variable-size flag/spill areas so they ALWAYS
    // reside at small offsets (< 1024 B from SP) and NEVER touch x16/x17 on >32 KiB frames (C-7).
    std::int32_t cursor = 16;  // [sp + 0..15] = saved x29, x30

    callee_save_offset_ = cursor;
    const auto callee_save_count = static_cast<std::uint32_t>(std::popcount(callee_save_gpr_mask_));
    cursor += static_cast<std::int32_t>(base::AlignUp(
        static_cast<std::size_t>(callee_save_count) * std::size_t{8}, std::size_t{16}));

    temp_gpr_base_offset_ = cursor;
    cursor += static_cast<std::int32_t>(temp_gpr_slot_count * 8U);  // 6 x 8 B = 48 B
    temp_vec_base_offset_ = cursor;
    cursor += static_cast<std::int32_t>(temp_vec_slot_count * 16U);  // 6 x 16 B = 96 B

    helper_vec_arg_offset_ = cursor;
    if (needs_helper_save_area_) {
      cursor += 48;  // 3 x 16 B Vec128 helper in/out staging slots
    }

    helper_save_base_offset_ = cursor;
    if (needs_helper_save_area_) {
      cursor += 656;  // Worst-case live caller-saved save space (< 1024 B from SP!)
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

  [[nodiscard]] LowerResult EmitModuleCore(const hir::HIRModule& module) {
    LowerResult result{};
    if (module.EntryBlock() == nullptr) {
      result.error = "HIRModule has no entry block";
      return result;
    }

    constexpr std::size_t max_scratch_bytes = RelocPolicy::max_scratch_bytes;
    constexpr std::size_t min_scratch_bytes = RelocPolicy::initial_min_scratch_bytes;
    constexpr std::size_t long_branch_threshold_bytes = 512ULL * 1024ULL;
    constexpr std::size_t long_tbz_branch_threshold_bytes = 24ULL * 1024ULL;

    const std::size_t raw_est_bytes = (module.InstructionCount() + 32U) * 128U;
    std::size_t est_bytes = std::min<std::size_t>(
        max_scratch_bytes, std::max<std::size_t>(min_scratch_bytes, raw_est_bytes));
    use_long_branches_ = raw_est_bytes >= long_branch_threshold_bytes;
    use_long_tbz_branches_ =
        use_long_branches_ || (raw_est_bytes >= long_tbz_branch_threshold_bytes);

    AnalyzeFrame(module);
    LowererFusedState base_fused;
    if constexpr (RelocPolicy::supports_jump_tables) {
      base_fused = fused_;
    }

    for (;;) {
      try {
        ResetScratchBuffer(est_bytes);

        block_labels_.clear();
        vmx_entry_stub_labels_.clear();
        cold_labels_.clear();
        deferred_cold_stubs_.clear();
        ever_touched_vec_mask_ = used_vec_mask_;

        if constexpr (RelocPolicy::supports_jump_tables) {
          fused_ = base_fused;
          policy_.PlanJumpTables(module, use_long_branches_, module_has_vmx_fp_, fused_);
        }
        policy_.OnResetEmission();

        for (const hir::HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
          block_labels_.try_emplace(b);
        }
        for (const hir::HIRBlock* hdr : fpcr_plan_.vmx_stub_headers) {
          vmx_entry_stub_labels_.try_emplace(hdr);
        }
        epilogue_label_ = Xbyak_aarch64::Label{};
        fpcr_mode_ = FpcrMode::kScalar;

        EmitPrologueFrame(RelocPolicy::use_load_stack_probe);
        if constexpr (RelocPolicy::supports_promoted_context) {
          policy_.EmitLoadAllPromoted(*this);
        }

        for (const hir::HIRBlock* block = module.EntryBlock(); block != nullptr;
             block = block->next) {
          if constexpr (RelocPolicy::supports_jump_tables) {
            if (policy_.IsElidedBlock(block)) {
              continue;
            }
          }
          current_block_ = block;
          if (!module_has_vmx_fp_) {
            fpcr_mode_ = FpcrMode::kScalar;
          } else {
            if (block == module.EntryBlock() && fpcr_plan_.pre_switch_function_entry_to_vmx) {
              EnsureFpcrMode(FpcrMode::kVmx);
            }
            const auto mode_it = fpcr_plan_.block_entry_mode.find(block);
            fpcr_mode_ = (mode_it != fpcr_plan_.block_entry_mode.end()) ? mode_it->second
                                                                        : FpcrMode::kUnknown;
          }

          policy_.PrepareBlock(*this, block, fused_);
          cg_->L(block_labels_[block]);
          if (policy_.BlockNeedsBtiJc(block, module)) {
            EmitBtiJc();
          }

          for (const hir::HIRInstr* instr = block->instr_head; instr != nullptr;
               instr = instr->next) {
            if (fused_.elided_instrs.contains(instr) ||
                fused_.fused_compare_instrs.contains(instr)) {
              continue;
            }
            if (!EmitInstr(instr)) {
              current_block_ = nullptr;
              policy_.ClearBlockAliases();
              result.error =
                  "Unsupported HIR opcode '" + std::string(hir::OpcodeName(instr->opcode)) + "'";
              return result;
            }
          }
          if (module_has_vmx_fp_ &&
              fpcr_plan_.pre_switch_fallthrough_blocks_to_vmx.contains(block)) {
            EnsureFpcrMode(FpcrMode::kVmx);
          }
        }

        current_block_ = nullptr;
        policy_.ClearBlockAliases();

        cg_->L(epilogue_label_);
        if constexpr (RelocPolicy::supports_promoted_context) {
          policy_.EmitFlushModifiedPromoted(*this);
        }
        EmitFrameTeardownNoScratch();
        cg_->ret();

        for (const hir::HIRBlock* hdr : fpcr_plan_.vmx_stub_headers) {
          cg_->L(vmx_entry_stub_labels_[hdr]);
          EmitSyncVmxFpcr();
          cg_->b(block_labels_[hdr]);
        }

        // CPU-OPT-6: Emit deferred cold slow-path stubs strictly AFTER Epilogue.
        auto stubs = std::move(deferred_cold_stubs_);
        deferred_cold_stubs_.clear();
        const std::size_t emitted_cold_stubs = stubs.size();
        for (const auto& stub : stubs) {
          stub();
        }
        policy_.ClearBlockAliases();
        current_instr_avoid_gpr_mask_ = 0U;
        current_instr_avoid_vec_mask_ = 0U;

        if constexpr (RelocPolicy::supports_jump_tables) {
          policy_.EmitPostStubPools(*this, block_labels_);
        }

        cg_->ready();

        assert((cg_->getSize() % sizeof(std::uint32_t)) == 0U);
        const auto* words = reinterpret_cast<const std::uint32_t*>(cg_->getCode());
        result.ok = true;
        result.words = std::span{words, cg_->getSize() / sizeof(std::uint32_t)};
        result.cold_stubs_emitted = emitted_cold_stubs;
        return result;
      } catch (const Xbyak_aarch64::Error& err) {
        current_block_ = nullptr;
        policy_.ClearBlockAliases();
        const int code = static_cast<int>(err);
        const std::size_t current_cap = code_buffer_.size() * sizeof(std::uint32_t);
        if (code == Xbyak_aarch64::ERR_CODE_IS_TOO_BIG && current_cap < max_scratch_bytes) {
          est_bytes =
              std::min<std::size_t>(std::max(est_bytes, current_cap) * 2U, max_scratch_bytes);
          continue;
        }
        if (code == Xbyak_aarch64::ERR_LABEL_IS_TOO_FAR) {
          if (!use_long_tbz_branches_) {
            use_long_tbz_branches_ = true;
            continue;
          }
          if (!use_long_branches_) {
            use_long_branches_ = true;
            continue;
          }
        }
        result.error =
            std::string("xbyak_aarch64 error (") + std::to_string(code) + "): " + err.what();
        return result;
      }
    }
  }

 private:
  RelocPolicy policy_;
  LowererFusedState fused_{};
  std::vector<std::function<void()>> deferred_cold_stubs_;
};

// ============================================================================
// Tier-1 JIT Relocation Policy (Zero-Overhead Direct Immediate Addresses)
// ============================================================================
class Tier1RelocPolicy {
 public:
  static constexpr bool use_load_stack_probe = false;
  static constexpr bool supports_promoted_context = false;
  static constexpr bool supports_compare_branch_fusion = false;
  static constexpr bool supports_jump_tables = false;
  static constexpr bool needs_null_reservation_guard = false;
  static constexpr bool dynamic_clock_freq_check = false;
  static constexpr std::size_t max_scratch_bytes = 64ULL * 1024ULL * 1024ULL;
  static constexpr std::size_t initial_min_scratch_bytes = A64LowererBase::default_buffer_bytes;

  void SetRuntimeEnv(const A64RuntimeEnv& env) noexcept;
  [[nodiscard]] const A64RuntimeEnv& RuntimeEnv() const noexcept { return env_; }
  [[nodiscard]] bool CanUseFastmemMmio() const noexcept;
  [[nodiscard]] bool UseHardwareTrapInstruction() const noexcept {
    return env_.use_hardware_trap_instruction || env_.trap_dispatch_fn == nullptr;
  }
  [[nodiscard]] bool HasReservationTable() const noexcept {
    return env_.reservation_table != nullptr;
  }
  [[nodiscard]] bool HasMmioRead32() const noexcept { return env_.mmio_read32_fn != nullptr; }
  [[nodiscard]] bool HasMmioWrite32() const noexcept { return env_.mmio_write32_fn != nullptr; }
  [[nodiscard]] std::uint32_t GuestCodeBase() const noexcept {
    return env_.code_cache != nullptr ? env_.code_cache->guest_code_base() : 0U;
  }
  [[nodiscard]] std::uint32_t GuestCodeSize() const noexcept {
    return env_.code_cache != nullptr ? env_.code_cache->guest_code_size() : 0U;
  }
  [[nodiscard]] static constexpr bool EnableCompareBranchFusion() noexcept { return false; }
  [[nodiscard]] static constexpr std::uint32_t ExtraUsedGprMask() noexcept { return 0U; }
  [[nodiscard]] static constexpr std::uint32_t ExtraUsedVecMask() noexcept { return 0U; }

  void EmitLoadHelperAddr(A64LowererBase& base, std::uint8_t reg_idx, LowererHelperId id) const;

  static constexpr void OnResetEmission() noexcept {}
  static constexpr void OnCppHelperCall() noexcept {}
  static constexpr void OnGuestCall() noexcept {}
  static constexpr void OnD8D15SaveElided() noexcept {}
  static constexpr void PrepareBlock(A64LowererBase& /*base*/, const hir::HIRBlock* /*block*/,
                                     const LowererFusedState& /*fused*/) noexcept {}
  static constexpr void ClearBlockAliases() noexcept {}
  [[nodiscard]] static bool BlockNeedsBtiJc(const hir::HIRBlock* block,
                                            const hir::HIRModule& module) noexcept {
    return block != module.EntryBlock() && block->incoming_edge_count > 0U;
  }

  // Zero-cost no-op stubs for direct/indirect devirtualization (Tier-2 only).
  [[nodiscard]] static constexpr bool TryEmitDirectCall(A64LowererBase& /*base*/,
                                                        std::uint32_t /*target_addr*/,
                                                        bool /*is_tail*/) noexcept {
    return false;
  }
  static constexpr void OnDirectCallSite(A64LowererBase& /*base*/,
                                         std::uint32_t /*target_addr*/) noexcept {}
  static constexpr void EmitFlushPromotedForDirectCall(A64LowererBase& /*base*/,
                                                       std::uint32_t /*target_addr*/) noexcept {}
  static constexpr void EmitReloadPromotedAfterDirectCall(A64LowererBase& /*base*/,
                                                          std::uint32_t /*target_addr*/) noexcept {}
  [[nodiscard]] static constexpr bool EmitPolymorphicIndirectGuards(
      A64LowererBase& /*base*/, std::uint32_t /*guest_pc*/, bool /*is_tail*/,
      Xbyak_aarch64::Label& /*after_call*/) noexcept {
    return false;
  }

 private:
  A64RuntimeEnv env_{};
};

extern template bool A64HirInstructionLowerer<Tier1RelocPolicy>::EmitAluInstr(const hir::HIRInstr*);
extern template void A64HirInstructionLowerer<Tier1RelocPolicy>::EmitIntCmpFlags(
    const hir::HIRInstr*);
extern template bool A64HirInstructionLowerer<Tier1RelocPolicy>::EmitFpuInstr(const hir::HIRInstr*);
extern template bool A64HirInstructionLowerer<Tier1RelocPolicy>::EmitVecInstr(const hir::HIRInstr*);
extern template bool A64HirInstructionLowerer<Tier1RelocPolicy>::EmitMemInstr(const hir::HIRInstr*);
extern template void A64HirInstructionLowerer<Tier1RelocPolicy>::EmitBeginLseInFlight(
    const Xbyak_aarch64::XReg&);
extern template void A64HirInstructionLowerer<Tier1RelocPolicy>::EmitEndLseInFlight(
    const Xbyak_aarch64::XReg&, bool);
extern template bool A64HirInstructionLowerer<Tier1RelocPolicy>::EmitCtrlInstr(
    const hir::HIRInstr*);
extern template void A64HirInstructionLowerer<Tier1RelocPolicy>::EmitDirectTableDispatch(
    std::uint32_t, bool);
extern template void A64HirInstructionLowerer<Tier1RelocPolicy>::EmitIndirectTableDispatch(bool);

}  // namespace xello::cpu::a64
