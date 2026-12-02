// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/ppc/ppc_cfg.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/cpu/ppc/ppc_decoder.h"

#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xello::cpu::ppc::detail {

// Internal shared emission context passed across the 5 modular PPC -> HIR emitters.
class PpcEmitContext {
 public:
  PpcEmitContext(hir::HIRBuilder& builder,
                 const std::unordered_map<std::uint32_t, hir::HIRLabel*>& block_labels,
                 const std::unordered_map<std::uint32_t, const PpcSwitchTable*>& switch_tables,
                 bool slice_mode) noexcept
      : builder_(builder),
        block_labels_(block_labels),
        switch_tables_(switch_tables),
        slice_mode_(slice_mode) {}

  [[nodiscard]] hir::HIRBuilder& Builder() noexcept { return builder_; }
  [[nodiscard]] bool IsSliceMode() const noexcept { return slice_mode_; }

  [[nodiscard]] hir::HIRLabel* FindBlockLabel(std::uint32_t guest_addr) const noexcept {
    const auto it = block_labels_.find(guest_addr);
    return it != block_labels_.end() ? it->second : nullptr;
  }

  [[nodiscard]] const PpcSwitchTable* FindSwitchTable(std::uint32_t bctr_addr) const noexcept {
    const auto it = switch_tables_.find(bctr_addr);
    return it != switch_tables_.end() ? it->second : nullptr;
  }

  // Records a local post-`bl`/`bcl`/`bclrl`/`bcctrl` return PC -> `done_call` label so
  // intra-frame `setjmp`/`longjmp` resumes directly inside this function without a phantom
  [[nodiscard]] hir::HIRLabel* GetOrCreateUnwindPopLabel() {
    if (unwind_pop_label_ == nullptr) {
      unwind_pop_label_ = builder_.NewLabel("fn_unwind_pop");
    }
    return unwind_pop_label_;
  }

  [[nodiscard]] hir::HIRLabel* UnwindPopLabel() const noexcept { return unwind_pop_label_; }

  [[nodiscard]] hir::HIRLabel* GetOrCreateClearAndRetLabel() {
    if (clear_and_ret_label_ == nullptr) {
      clear_and_ret_label_ = builder_.NewLabel("fn_clear_ret");
    }
    return clear_and_ret_label_;
  }

  [[nodiscard]] hir::HIRLabel* ClearAndRetLabel() const noexcept { return clear_and_ret_label_; }

  [[nodiscard]] hir::HIRLabel* GetOrCreateLocalUnwindDispatchLabel() {
    if (local_unwind_dispatch_label_ == nullptr) {
      local_unwind_dispatch_label_ = builder_.NewLabel("fn_local_unwind");
    }
    return local_unwind_dispatch_label_;
  }

  [[nodiscard]] hir::HIRLabel* LocalUnwindDispatchLabel() const noexcept {
    return local_unwind_dispatch_label_;
  }

  // Emits at most one kLocalUnwindTarget per guest PC (prevents duplicate label redefinition when
  // a post-`bl` next_pc coincides with a CFG basic-block start or .pdata extra unwind target).
  void EmitLocalUnwindTarget(std::uint32_t guest_pc) {
    if (emitted_unwind_target_pcs_.insert(guest_pc).second) {
      builder_.LocalUnwindTarget(guest_pc);
    }
  }

  // ---- Typed context register accessors ----

  [[nodiscard]] hir::HIRValue* LoadGpr(std::uint32_t reg) {
    return builder_.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(reg)),
                                hir::TypeName::kInt64);
  }

  [[nodiscard]] hir::HIRValue* LoadGprOrZero(std::uint32_t reg) {
    if (reg == 0U) {
      return builder_.LoadConstantUint64(0ULL);
    }
    return LoadGpr(reg);
  }

  void StoreGpr(std::uint32_t reg, hir::HIRValue* value) {
    builder_.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(reg)), value);
  }

  [[nodiscard]] hir::HIRValue* LoadFpr(std::uint32_t reg) {
    return builder_.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(reg)),
                                hir::TypeName::kFloat64);
  }

  void StoreFpr(std::uint32_t reg, hir::HIRValue* value) {
    builder_.StoreContext(static_cast<std::uint32_t>(OffsetOfFpr(reg)), value);
  }

  [[nodiscard]] hir::HIRValue* LoadVr(std::uint32_t reg) {
    return builder_.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(reg)),
                                hir::TypeName::kVec128);
  }

  void StoreVr(std::uint32_t reg, hir::HIRValue* value) {
    builder_.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(reg)), value);
  }

  [[nodiscard]] hir::HIRValue* LoadLr() {
    return builder_.LoadContext(static_cast<std::uint32_t>(OffsetOfLr()), hir::TypeName::kInt64);
  }

  void StoreLr(hir::HIRValue* value) {
    builder_.StoreContext(static_cast<std::uint32_t>(OffsetOfLr()), value);
  }

  [[nodiscard]] hir::HIRValue* LoadHostReturnLr() {
    return builder_.LoadContext(static_cast<std::uint32_t>(OffsetOfHostReturnLr()),
                                hir::TypeName::kInt64);
  }

  void StoreHostReturnLr(hir::HIRValue* value) {
    builder_.StoreContext(static_cast<std::uint32_t>(OffsetOfHostReturnLr()), value);
  }

  [[nodiscard]] hir::HIRValue* LoadDynamicBlrTargetPc() {
    return builder_.LoadContext(static_cast<std::uint32_t>(OffsetOfDynamicBlrTargetPc()),
                                hir::TypeName::kInt32);
  }

  void StoreDynamicBlrTargetPc(hir::HIRValue* value) {
    builder_.StoreContext(static_cast<std::uint32_t>(OffsetOfDynamicBlrTargetPc()), value);
  }

  [[nodiscard]] hir::HIRValue* LoadCtr() {
    return builder_.LoadContext(static_cast<std::uint32_t>(OffsetOfCtr()), hir::TypeName::kInt64);
  }

  void StoreCtr(hir::HIRValue* value) {
    builder_.StoreContext(static_cast<std::uint32_t>(OffsetOfCtr()), value);
  }

  [[nodiscard]] hir::HIRValue* LoadCrField(std::uint32_t field) {
    return builder_.LoadContext(static_cast<std::uint32_t>(OffsetOfCrField(field)),
                                hir::TypeName::kInt32);
  }

  void StoreCrField(std::uint32_t field, hir::HIRValue* value) {
    builder_.StoreContext(static_cast<std::uint32_t>(OffsetOfCrField(field)), value);
  }

  [[nodiscard]] hir::HIRValue* LoadXerSo() {
    return builder_.LoadContext(static_cast<std::uint32_t>(OffsetOfXerSo()), hir::TypeName::kInt8);
  }

  void StoreXerSo(hir::HIRValue* value) {
    builder_.StoreContext(static_cast<std::uint32_t>(OffsetOfXerSo()), value);
  }

  [[nodiscard]] hir::HIRValue* LoadXerOv() {
    return builder_.LoadContext(static_cast<std::uint32_t>(OffsetOfXerOv()), hir::TypeName::kInt8);
  }

  void StoreXerOv(hir::HIRValue* value) {
    builder_.StoreContext(static_cast<std::uint32_t>(OffsetOfXerOv()), value);
  }

  [[nodiscard]] hir::HIRValue* LoadXerCa() {
    return builder_.LoadContext(static_cast<std::uint32_t>(OffsetOfXerCa()), hir::TypeName::kInt8);
  }

  void StoreXerCa(hir::HIRValue* value) {
    builder_.StoreContext(static_cast<std::uint32_t>(OffsetOfXerCa()), value);
  }

  [[nodiscard]] hir::HIRValue* LoadXerByteCount() {
    return builder_.LoadContext(static_cast<std::uint32_t>(OffsetOfXerByteCount()),
                                hir::TypeName::kInt8);
  }

  void StoreXerByteCount(hir::HIRValue* value) {
    builder_.StoreContext(static_cast<std::uint32_t>(OffsetOfXerByteCount()), value);
  }

  [[nodiscard]] hir::HIRValue* LoadFpscr() {
    return builder_.LoadContext(static_cast<std::uint32_t>(OffsetOfFpscr()), hir::TypeName::kInt32);
  }

  void StoreFpscr(hir::HIRValue* value) {
    builder_.StoreContext(static_cast<std::uint32_t>(OffsetOfFpscr()), value);
  }

  [[nodiscard]] hir::HIRValue* LoadVscr() {
    return builder_.LoadContext(static_cast<std::uint32_t>(OffsetOfVscr()), hir::TypeName::kInt32);
  }

  void StoreVscr(hir::HIRValue* value) {
    builder_.StoreContext(static_cast<std::uint32_t>(OffsetOfVscr()), value);
  }

  [[nodiscard]] hir::HIRValue* LoadMsr() {
    return builder_.LoadContext(static_cast<std::uint32_t>(OffsetOfMsr()), hir::TypeName::kInt32);
  }

  void StoreMsr(hir::HIRValue* value) {
    builder_.StoreContext(static_cast<std::uint32_t>(OffsetOfMsr()), value);
  }

  // ---- Shared CR / XER / EA helpers ----

  // Packs 4 i8 predicates (lt, gt, eq, so) into cr_fields[field] (bits [3:0] = LT|GT|EQ|SO).
  void StoreCrBits(std::uint32_t field, hir::HIRValue* lt, hir::HIRValue* gt, hir::HIRValue* eq,
                   hir::HIRValue* so) {
    hir::HIRValue* lt32 = builder_.Shl(builder_.ZeroExtend(lt, hir::TypeName::kInt32),
                                       builder_.LoadConstantUint8(3U));
    hir::HIRValue* gt32 = builder_.Shl(builder_.ZeroExtend(gt, hir::TypeName::kInt32),
                                       builder_.LoadConstantUint8(2U));
    hir::HIRValue* eq32 = builder_.Shl(builder_.ZeroExtend(eq, hir::TypeName::kInt32),
                                       builder_.LoadConstantUint8(1U));
    hir::HIRValue* so32 = builder_.ZeroExtend(so, hir::TypeName::kInt32);
    hir::HIRValue* packed = builder_.Or(builder_.Or(lt32, gt32), builder_.Or(eq32, so32));
    StoreCrField(field, packed);
  }

  // Updates CR0 per PowerPC 2.02 MSR[SF]=0 (Xbox 360 32-bit computation mode): compares the
  // signed low-order 32 bits `result[32:63]` against 0 plus XER.SO, while preserving full 64-bit
  // GPR values written by instructions.
  void UpdateCr0(hir::HIRValue* val64) {
    hir::HIRValue* val32 = (val64->type == hir::TypeName::kInt32)
                               ? val64
                               : builder_.Truncate(val64, hir::TypeName::kInt32);
    hir::HIRValue* zero = builder_.LoadConstantInt32(0);
    hir::HIRValue* lt = builder_.CompareSlt(val32, zero);
    hir::HIRValue* gt = builder_.CompareSgt(val32, zero);
    hir::HIRValue* eq = builder_.CompareEq(val32, zero);
    hir::HIRValue* so = LoadXerSo();
    StoreCrBits(0U, lt, gt, eq, so);
  }

  // Updates CR1 from FPSCR[0:3] (bits 31..28).
  void UpdateCr1FromFpscr() {
    hir::HIRValue* fpscr = LoadFpscr();
    hir::HIRValue* top4 = builder_.And(builder_.Shr(fpscr, builder_.LoadConstantUint8(28U)),
                                       builder_.LoadConstantUint32(0xFU));
    StoreCrField(1U, top4);
  }

  // Updates XER.OV and latches XER.SO |= ov.
  void UpdateXerOv(hir::HIRValue* ov_i8) {
    StoreXerOv(ov_i8);
    hir::HIRValue* old_so = LoadXerSo();
    StoreXerSo(builder_.Or(old_so, ov_i8));
  }

  // Extracts a single PPC CR bit `bi` (0..31) as i8 (0 or 1).
  [[nodiscard]] hir::HIRValue* ExtractCrBit(std::uint32_t bi) {
    const std::uint32_t field = (bi >> 2U) & 7U;
    const auto bit_pos = static_cast<std::uint8_t>(3U - (bi & 3U));
    return builder_.ExtractBit(LoadCrField(field), builder_.LoadConstantUint8(bit_pos));
  }

  // Writes a single PPC CR bit `bi` (0..31) from i8 (0 or 1).
  void InsertCrBit(std::uint32_t bi, hir::HIRValue* bit_i8) {
    const std::uint32_t field = (bi >> 2U) & 7U;
    const auto bit_pos = static_cast<std::uint8_t>(3U - (bi & 3U));
    hir::HIRValue* cur = LoadCrField(field);
    hir::HIRValue* updated = builder_.SetBit(cur, builder_.LoadConstantUint8(bit_pos), bit_i8);
    StoreCrField(field, updated);
  }

  // Computes 64-bit effective address `(ra == 0 ? 0 : r[ra]) + simm` (for D/DS-form).
  [[nodiscard]] hir::HIRValue* ComputeEaD64(std::uint32_t ra, std::int32_t simm) {
    if (ra == 0U) {
      return builder_.LoadConstantInt64(simm);
    }
    hir::HIRValue* base = LoadGpr(ra);
    if (simm == 0) {
      return base;
    }
    return builder_.Add(base, builder_.LoadConstantInt64(simm));
  }

  // Computes 32-bit effective address for D/DS-form memory access.
  [[nodiscard]] hir::HIRValue* ComputeEaD32(std::uint32_t ra, std::int32_t simm) {
    if (ra == 0U) {
      return builder_.LoadConstantUint32(static_cast<std::uint32_t>(simm));
    }
    return builder_.Truncate(ComputeEaD64(ra, simm), hir::TypeName::kInt32);
  }

  // Computes 64-bit effective address `(ra == 0 ? 0 : r[ra]) + r[rb]` (for X-form).
  [[nodiscard]] hir::HIRValue* ComputeEaX64(std::uint32_t ra, std::uint32_t rb) {
    hir::HIRValue* idx = LoadGpr(rb);
    if (ra == 0U) {
      return idx;
    }
    return builder_.Add(LoadGpr(ra), idx);
  }

  // Computes 32-bit effective address for X-form memory access.
  [[nodiscard]] hir::HIRValue* ComputeEaX32(std::uint32_t ra, std::uint32_t rb) {
    return builder_.Truncate(ComputeEaX64(ra, rb), hir::TypeName::kInt32);
  }

 private:
  hir::HIRBuilder& builder_;
  const std::unordered_map<std::uint32_t, hir::HIRLabel*>& block_labels_;
  const std::unordered_map<std::uint32_t, const PpcSwitchTable*>& switch_tables_;
  bool slice_mode_ = false;
  hir::HIRLabel* unwind_pop_label_ = nullptr;
  hir::HIRLabel* clear_and_ret_label_ = nullptr;
  hir::HIRLabel* local_unwind_dispatch_label_ = nullptr;
  std::unordered_set<std::uint32_t> emitted_unwind_target_pcs_;
};

// Modular instruction emitter entry points (return true if `instr` was emitted).
[[nodiscard]] bool EmitAluInstruction(PpcEmitContext& ctx, const DecodedInstr& instr);
[[nodiscard]] bool EmitFpuInstruction(PpcEmitContext& ctx, const DecodedInstr& instr);
[[nodiscard]] bool EmitVmx128Instruction(PpcEmitContext& ctx, const DecodedInstr& instr);
[[nodiscard]] bool EmitMemoryInstruction(PpcEmitContext& ctx, const DecodedInstr& instr);
[[nodiscard]] bool EmitControlInstruction(PpcEmitContext& ctx, const DecodedInstr& instr);
void EmitLocalUnwindDispatch(PpcEmitContext& ctx);

}  // namespace xello::cpu::ppc::detail
