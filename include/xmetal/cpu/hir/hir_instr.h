// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/cpu/hir/hir_opcodes.h"
#include "xmetal/cpu/hir/hir_types.h"
#include "xmetal/cpu/hir/hir_value.h"

#include <cstdint>

namespace xmetal::cpu::hir {

struct HIRBlock;
struct HIRLabel;

// Compact 8-byte instruction operand slot.
struct Operand {
  union {
    HIRValue* value;
    HIRLabel* label;
    const char* string_value;
    std::uint64_t offset;
    std::uint64_t imm_u64;
    std::int64_t imm_i64;
    std::uint32_t imm_u32;
    std::uint16_t imm_u16;
    std::uint8_t imm_u8;
  };

  constexpr Operand() noexcept : imm_u64(0ULL) {}
};

static_assert(sizeof(Operand) == 8U);

// Arena-allocated SSA HIR instruction with embedded use-def edges and intrusive
// doubly-linked block membership.
struct HIRInstr {
  HIRBlock* block = nullptr;
  HIRInstr* prev = nullptr;
  HIRInstr* next = nullptr;
  HIRValue* dest = nullptr;

  Opcode opcode = Opcode::kNop;
  std::uint16_t flags = 0U;
  std::uint32_t ordinal = 0U;
  std::uint32_t guest_pc = 0U;
  std::uint32_t reserved_pad = 0U;

  Operand src1{};
  Operand src2{};
  Operand src3{};

  Use src1_use{};
  Use src2_use{};
  Use src3_use{};

  [[nodiscard]] const OpcodeInfo& Info() const noexcept { return GetOpcodeInfo(opcode); }

  void SetSrc1(HIRValue* val) noexcept {
    if (src1_use.instr == this && src1.value != nullptr) {
      src1.value->RemoveUse(&src1_use);
    }
    src1.value = val;
    if (val != nullptr) {
      src1_use.instr = this;
      src1_use.operand_index = 1U;
      val->AddUse(&src1_use);
    } else {
      src1_use.instr = nullptr;
    }
  }

  void SetSrc2(HIRValue* val) noexcept {
    if (src2_use.instr == this && src2.value != nullptr) {
      src2.value->RemoveUse(&src2_use);
    }
    src2.value = val;
    if (val != nullptr) {
      src2_use.instr = this;
      src2_use.operand_index = 2U;
      val->AddUse(&src2_use);
    } else {
      src2_use.instr = nullptr;
    }
  }

  void SetSrc3(HIRValue* val) noexcept {
    if (src3_use.instr == this && src3.value != nullptr) {
      src3.value->RemoveUse(&src3_use);
    }
    src3.value = val;
    if (val != nullptr) {
      src3_use.instr = this;
      src3_use.operand_index = 3U;
      val->AddUse(&src3_use);
    } else {
      src3_use.instr = nullptr;
    }
  }

  void SetSrcValue(std::uint8_t operand_index, HIRValue* val) noexcept {
    switch (operand_index) {
      case 1U:
        SetSrc1(val);
        break;
      case 2U:
        SetSrc2(val);
        break;
      case 3U:
        SetSrc3(val);
        break;
      default:
        break;
    }
  }

  [[nodiscard]] HIRValue* GetSrcValue(std::uint8_t operand_index) const noexcept {
    const auto& info = Info();
    switch (operand_index) {
      case 1U:
        return info.src1 == OperandKind::kValue ? src1.value : nullptr;
      case 2U:
        return info.src2 == OperandKind::kValue ? src2.value : nullptr;
      case 3U:
        return info.src3 == OperandKind::kValue ? src3.value : nullptr;
      default:
        return nullptr;
    }
  }

  void ClearUses() noexcept {
    if (src1_use.instr == this && src1.value != nullptr) {
      src1.value->RemoveUse(&src1_use);
      src1_use.instr = nullptr;
    }
    if (src2_use.instr == this && src2.value != nullptr) {
      src2.value->RemoveUse(&src2_use);
      src2_use.instr = nullptr;
    }
    if (src3_use.instr == this && src3.value != nullptr) {
      src3.value->RemoveUse(&src3_use);
      src3_use.instr = nullptr;
    }
  }

  void ReplaceOpcode(Opcode new_opcode, std::uint16_t new_flags = 0U) noexcept {
    ClearUses();
    opcode = new_opcode;
    flags = new_flags;
    src1.imm_u64 = 0ULL;
    src2.imm_u64 = 0ULL;
    src3.imm_u64 = 0ULL;
  }

  // Unlinks this instruction from its owning block and clears all operand uses.
  void Remove() noexcept;

  // Replaces all uses of `dest` across the module with `replacement`.
  static void ReplaceAllUsesWith(HIRValue* target, HIRValue* replacement) noexcept {
    if (target == nullptr || replacement == nullptr || target == replacement) {
      return;
    }
    Use* cur = target->use_head;
    while (cur != nullptr) {
      Use* next = cur->next;
      if (cur->instr != nullptr) {
        cur->instr->SetSrcValue(cur->operand_index, replacement);
      }
      cur = next;
    }
  }
};

static_assert(std::is_trivially_destructible_v<HIRInstr>);

}  // namespace xmetal::cpu::hir
