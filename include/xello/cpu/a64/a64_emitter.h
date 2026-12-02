// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/a64_cpu_features.h"
#include "xello/cpu/a64/a64_reservation.h"
#include "xello/cpu/hir/hir_module.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/memory/memory.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <span>
#include <unordered_map>
#include <unordered_set>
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

// Reusable Apple Silicon Tier-1 ARM64 JIT emitter built over xbyak_aarch64 writing into a
// pre-allocated scratch code buffer (zero per-function mmap/mprotect syscalls) prior to
// batched MAP_JIT commit.
class A64Emitter {
 public:
  static constexpr std::size_t default_buffer_bytes = 256U * 1024U;  // 64K ARM64 instructions

  explicit A64Emitter(const A64CpuFeatures& features = A64CpuFeatures::DetectHost(),
                      std::size_t initial_buffer_bytes = default_buffer_bytes);
  ~A64Emitter() = default;

  A64Emitter(const A64Emitter&) = delete;
  A64Emitter& operator=(const A64Emitter&) = delete;

  void SetRuntimeEnv(const A64RuntimeEnv& env) noexcept;
  [[nodiscard]] const A64RuntimeEnv& RuntimeEnv() const noexcept { return env_; }
  [[nodiscard]] bool CanUseFastmemMmio() const noexcept;
  [[nodiscard]] const A64CpuFeatures& Features() const noexcept { return features_; }

  // Thunk generators (each emits into scratch buffer and commits into code_cache).
  [[nodiscard]] void* EmitHostToGuestThunk(A64CodeCache& cache);
  [[nodiscard]] void* EmitGuestToHostThunk(A64CodeCache& cache);
  [[nodiscard]] void* EmitResolveFunctionThunk(A64CodeCache& cache);

  // Lowers an entire HIRModule (with register allocation already populated) into ARM64 machine
  // words in the emitter's scratch buffer.
  [[nodiscard]] A64EmitOutput EmitModule(const hir::HIRModule& module);

  // ---- Register helpers (asserting x18 is NEVER touched) ----
  [[nodiscard]] static Xbyak_aarch64::XReg XRegFor(std::uint32_t idx) noexcept;
  [[nodiscard]] static Xbyak_aarch64::WReg WRegFor(std::uint32_t idx) noexcept;
  [[nodiscard]] static Xbyak_aarch64::VReg VRegFor(std::uint32_t idx) noexcept;
  [[nodiscard]] static Xbyak_aarch64::SReg SRegFor(std::uint32_t idx) noexcept;
  [[nodiscard]] static Xbyak_aarch64::DReg DRegFor(std::uint32_t idx) noexcept;
  [[nodiscard]] static Xbyak_aarch64::QReg QRegFor(std::uint32_t idx) noexcept;

  // ---- Custom Apple Silicon ISA instruction helpers ----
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

  // ---- Deterministic compile-time HIR opcode dispatch table (zero SIOF) ----
  using OpcodeEmitFn = bool (A64Emitter::*)(const hir::HIRInstr*);

  struct OpcodeDispatchEntry {
    OpcodeEmitFn emit_fn = nullptr;
    bool needs_helper_save = false;
  };

  [[nodiscard]] static const std::array<OpcodeDispatchEntry, hir::opcode_count>&
  OpcodeDispatchTable() noexcept;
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
    // Find smallest repeating element size in {2, 4, 8, 16, 32, 64}.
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

  // ---- Stack & operand materialization helpers used by a64_seq_*.cc ----
  void EmitLoadStack64(const Xbyak_aarch64::XReg& dst, std::int32_t sp_offset);
  void EmitStoreStack64(const Xbyak_aarch64::XReg& src, std::int32_t sp_offset);
  void EmitLoadStack64(const Xbyak_aarch64::DReg& dst, std::int32_t sp_offset);
  void EmitStoreStack64(const Xbyak_aarch64::DReg& src, std::int32_t sp_offset);
  void EmitLoadStack128(const Xbyak_aarch64::QReg& dst, std::int32_t sp_offset);
  void EmitStoreStack128(const Xbyak_aarch64::QReg& src, std::int32_t sp_offset);
  void EmitLoadImm64(const Xbyak_aarch64::XReg& dst, std::uint64_t imm);
  void EmitLoadImm32(const Xbyak_aarch64::WReg& dst, std::uint32_t imm);
  void EmitLoadVec128Const(const Xbyak_aarch64::VReg& dst, const hir::Vec128& constant);

  [[nodiscard]] std::int32_t SpillSlotOffset(std::int32_t slot) const noexcept;
  [[nodiscard]] Xbyak_aarch64::XReg LoadGpr64(const hir::HIRValue* val,
                                              const Xbyak_aarch64::XReg& scratch);
  [[nodiscard]] Xbyak_aarch64::WReg LoadGpr32(const hir::HIRValue* val,
                                              const Xbyak_aarch64::WReg& scratch);
  [[nodiscard]] Xbyak_aarch64::XReg DestGpr64(const hir::HIRValue* dest,
                                              const Xbyak_aarch64::XReg& fallback) const noexcept;
  [[nodiscard]] Xbyak_aarch64::WReg DestGpr32(const hir::HIRValue* dest,
                                              const Xbyak_aarch64::WReg& fallback) const noexcept;
  void CommitGpr(const hir::HIRValue* dest, const Xbyak_aarch64::XReg& reg);
  void CommitGpr32(const hir::HIRValue* dest, const Xbyak_aarch64::WReg& reg);

  [[nodiscard]] Xbyak_aarch64::VReg LoadVec(const hir::HIRValue* val,
                                            const Xbyak_aarch64::VReg& scratch);
  [[nodiscard]] Xbyak_aarch64::VReg DestVec(const hir::HIRValue* dest,
                                            const Xbyak_aarch64::VReg& fallback) const noexcept;
  void CommitVec(const hir::HIRValue* dest, const Xbyak_aarch64::VReg& reg);

  // Picks a safe temporary GPR/VReg (saving/restoring to stack if all pool registers are live).
  class ScopedTempGpr {
   public:
    ScopedTempGpr(A64Emitter& emitter, std::uint32_t avoid_mask, std::uint32_t slot_index);
    ~ScopedTempGpr();

    ScopedTempGpr(const ScopedTempGpr&) = delete;
    ScopedTempGpr& operator=(const ScopedTempGpr&) = delete;

    [[nodiscard]] Xbyak_aarch64::XReg X() const noexcept { return XRegFor(reg_idx_); }
    [[nodiscard]] Xbyak_aarch64::WReg W() const noexcept { return WRegFor(reg_idx_); }
    [[nodiscard]] std::uint32_t Idx() const noexcept { return reg_idx_; }

   private:
    A64Emitter& emitter_;
    std::uint32_t reg_idx_ = 15U;
    std::int32_t save_offset_ = -1;
  };

  class ScopedTempVec {
   public:
    ScopedTempVec(A64Emitter& emitter, std::uint32_t avoid_mask, std::uint32_t slot_index);
    ~ScopedTempVec();

    ScopedTempVec(const ScopedTempVec&) = delete;
    ScopedTempVec& operator=(const ScopedTempVec&) = delete;

    [[nodiscard]] Xbyak_aarch64::VReg V() const noexcept { return VRegFor(reg_idx_); }
    [[nodiscard]] Xbyak_aarch64::SReg S() const noexcept { return SRegFor(reg_idx_); }
    [[nodiscard]] Xbyak_aarch64::DReg D() const noexcept { return DRegFor(reg_idx_); }
    [[nodiscard]] Xbyak_aarch64::QReg Q() const noexcept { return QRegFor(reg_idx_); }
    [[nodiscard]] std::uint32_t Idx() const noexcept { return reg_idx_; }

   private:
    A64Emitter& emitter_;
    std::uint32_t reg_idx_ = 31U;
    std::int32_t save_offset_ = -1;
  };

  // RAII pair of consecutive NEON registers {vN, vN+1} for 2-register NEON TBL (vperm).
  class ScopedTempVecPair {
   public:
    ScopedTempVecPair(A64Emitter& emitter, std::uint32_t avoid_mask);
    ~ScopedTempVecPair();

    ScopedTempVecPair(const ScopedTempVecPair&) = delete;
    ScopedTempVecPair& operator=(const ScopedTempVecPair&) = delete;

    [[nodiscard]] Xbyak_aarch64::VReg First() const noexcept { return VRegFor(first_idx_); }
    [[nodiscard]] Xbyak_aarch64::VReg Second() const noexcept { return VRegFor(first_idx_ + 1U); }

   private:
    A64Emitter& emitter_;
    std::uint32_t first_idx_ = 28U;
    std::int32_t save_off0_ = -1;
    std::int32_t save_off1_ = -1;
  };

  // Live-register save/restore across guest calls and C++ runtime helpers (CPU-OPT-8).
  // Separates 64-bit scalar FP saves (vec64_mask -> DReg, 8 B) from 128-bit VMX saves
  // (vec128_mask -> QReg, 16 B) and omits AAPCS64 callee-saved d8..d15 across C++ helpers
  // whenever live values are scalar kFloat32 / kFloat64.
  struct LiveSaveState {
    std::uint32_t gpr_mask = 0U;
    std::uint32_t vec64_mask = 0U;
    std::uint32_t vec128_mask = 0U;
  };

  [[nodiscard]] LiveSaveState ComputeLiveAcross(const hir::HIRInstr* instr,
                                                bool is_cpp_helper = true) const noexcept;
  void EmitSaveLiveRegs(const LiveSaveState& state);
  void EmitRestoreLiveRegs(const LiveSaveState& state);

  // Self-contained temporary stack save/restore used inside post-epilogue cold stubs (CPU-OPT-6 /
  // CPU-OPT-9) so cold slow paths never force a +704 B helper_save_area_ on the hot function!
  [[nodiscard]] static std::int32_t ComputeLiveSaveBytes(const LiveSaveState& state) noexcept;
  void EmitPushLiveRegs(const LiveSaveState& state);
  void EmitPopLiveRegs(const LiveSaveState& state);

  // Near/far-code splitting helpers (CPU-OPT-6): allocate stable labels and queue cold slow-path
  // stubs to emit strictly AFTER EmitEpilogue() so hot basic blocks stay contiguous in L1 I-cache.
  [[nodiscard]] Xbyak_aarch64::Label& NewColdLabel();
  void DeferColdStub(std::function<void()> emit_fn);
  void EmitCondBranch(Xbyak_aarch64::Cond cond, Xbyak_aarch64::Label& target);

  // Flag-slot storage for kDidCarry / kDidSaturate consumers.
  [[nodiscard]] bool HasFlagConsumer(const hir::HIRValue* val,
                                     hir::Opcode consumer_op) const noexcept;
  void StoreFlagSlot(const hir::HIRValue* producer, const Xbyak_aarch64::WReg& flag_reg);
  void LoadFlagSlot(const hir::HIRValue* producer, const Xbyak_aarch64::WReg& dst_reg);

  // Block label lookup & epilogue target.
  [[nodiscard]] Xbyak_aarch64::Label& LabelForBlock(const hir::HIRBlock* block);
  [[nodiscard]] Xbyak_aarch64::Label& EpilogueLabel() noexcept { return epilogue_label_; }
  [[nodiscard]] Xbyak_aarch64::Label& LocalUnwindLabel(std::uint32_t return_pc) {
    return local_unwind_labels_[return_pc];
  }
  [[nodiscard]] const std::vector<std::uint32_t>& LocalUnwindPcs() const noexcept {
    return local_unwind_pcs_;
  }

  // Direct access to the underlying xbyak_aarch64 CodeGenerator.
  [[nodiscard]] Xbyak_aarch64::CodeGenerator& Asm() noexcept { return *cg_; }

  // Current block pointer (used for fallthrough branch elision).
  [[nodiscard]] const hir::HIRBlock* CurrentBlock() const noexcept { return current_block_; }

  // ---- Per-family HIR instruction emitters (implemented in a64_seq_*.cc) ----
  bool EmitInstr(const hir::HIRInstr* instr);
  bool EmitAluInstr(const hir::HIRInstr* instr);
  bool EmitFpuInstr(const hir::HIRInstr* instr);
  bool EmitVecInstr(const hir::HIRInstr* instr);
  bool EmitMemInstr(const hir::HIRInstr* instr);
  bool EmitCtrlInstr(const hir::HIRInstr* instr);

  // ---- Memory helpers shared across a64_seq_mem.cc ----
  // Translates 32-bit guest EA (in ea_w) to 64-bit host offset in x17 (applying branchless
  // +0x1000 when ea >= 0xE0000000 unless kKnownVirtualLow or kKnownPhysicalDirect is set).
  // Leaves w16 = ea >> 29 when unproven (so store dirty guard can reuse w16 directly!).
  void EmitTranslateEaToX17(const Xbyak_aarch64::WReg& ea_w, hir::MemFlags flags);

  // Emits strict store-before-dirty 4 KiB physical page dirty mark (polarity 0 = dirty) AFTER
  // a guest store has executed using STLRB store-release ordering (C-6). Uses x17 (translated
  // 64-bit guest offset) and w16/x16. When `single_page_guaranteed` is true (e.g. 1-byte stores,
  // 128 B aligned dcbz128, 16 B aligned stvx, or statically proven aligned/in-page stores),
  // emits only 1 STLRB dirty mark instead of 2 (CPU-OPT-12).
  void EmitDirtyMarkAfterStore(const Xbyak_aarch64::WReg& ea_w, hir::MemFlags flags,
                               std::uint32_t access_bytes, bool single_page_guaranteed = false);

  // Returns true iff a store of `access_bytes` starting at guest EA `ea_val` is statically
  // guaranteed not to cross any 4 KiB page boundary (CPU-OPT-12).
  [[nodiscard]] static bool IsGuaranteedSinglePageAccess(const hir::HIRValue* ea_val,
                                                         std::uint32_t access_bytes) noexcept;

  // Pattern-matching helper for FEAT_CSSC SMIN/SMAX/UMIN/UMAX lowering of Select(Compare*, a, b).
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

  // Returns the fused single-use constant-bit kExtractBit producer for a kBranchTrue/kBranchFalse
  // instruction (CPU-OPT-5 TBZ/TBNZ fusion), or nullptr if unfused.
  [[nodiscard]] const hir::HIRInstr* FindFusedExtractBit(
      const hir::HIRInstr* branch_instr) const noexcept;

  // Brackets inline FEAT_LSE RMWs with ReservationGranule::lse_in_flight (+1 before RMW via
  // LDADDAL, -1 after epoch bump via STADDL) for 100% linearizability against cross-offset 128 B
  // LL/SC (`[CPU-NEW-03]`). Preserves x17 across both helpers; clobbers scratch_ptr & x16.
  void EmitBeginLseInFlight(const Xbyak_aarch64::XReg& scratch_ptr);
  void EmitEndLseInFlight(const Xbyak_aarch64::XReg& scratch_ptr, bool bump_epoch);
  void EmitBumpReservationEpochAfterLse(const Xbyak_aarch64::XReg& scratch_ptr);

  // Restores callee-saved x24..x28, x29/x30, and pops frame_size_ from sp WITHOUT touching
  // x16, x17, or x0 (used by both EmitEpilogue and true tail-call BR teardown; C-2).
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

 private:
  void ResetScratchBuffer(std::size_t min_bytes);
  void AnalyzeFrame(const hir::HIRModule& module);
  void EmitPrologue();
  void EmitEpilogue();

  A64CpuFeatures features_{};
  A64RuntimeEnv env_{};

  std::vector<std::uint32_t> code_buffer_;
  std::unique_ptr<Xbyak_aarch64::CodeGenerator> cg_;

  // Per-function compilation state (reset on every EmitModule call).
  std::uint32_t used_gpr_mask_ = 0U;
  std::uint32_t used_vec_mask_ = 0U;
  std::uint32_t callee_save_gpr_mask_ = 0U;
  std::uint32_t spill_slot_count_ = 0U;
  bool needs_helper_save_area_ = false;
  bool use_long_branches_ = false;
  bool use_long_tbz_branches_ = false;
  std::uint32_t current_instr_avoid_gpr_mask_ = 0U;
  std::uint32_t current_instr_avoid_vec_mask_ = 0U;
  std::uint32_t active_temp_gpr_mask_ = 0U;
  std::uint32_t active_temp_vec_mask_ = 0U;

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
  std::unordered_set<const hir::HIRInstr*> fused_elided_instrs_;
  std::unordered_map<const hir::HIRInstr*, const hir::HIRInstr*> fused_branch_to_extract_bit_;
  std::unordered_map<const hir::HIRBlock*, Xbyak_aarch64::Label> block_labels_;
  std::unordered_map<const hir::HIRBlock*, Xbyak_aarch64::Label> vmx_entry_stub_labels_;
  std::vector<std::uint32_t> local_unwind_pcs_;
  std::unordered_map<std::uint32_t, Xbyak_aarch64::Label> local_unwind_labels_;
  std::deque<Xbyak_aarch64::Label> cold_labels_;
  std::vector<std::function<void()>> deferred_cold_stubs_;
  ModuleFpcrPlan fpcr_plan_{};
  Xbyak_aarch64::Label epilogue_label_{};
  const hir::HIRBlock* current_block_ = nullptr;
  bool module_has_vmx_fp_ = false;
  FpcrMode fpcr_mode_ = FpcrMode::kScalar;
};

}  // namespace xello::cpu::a64
