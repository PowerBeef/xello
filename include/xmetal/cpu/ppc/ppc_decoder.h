// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/cpu/ppc/ppc_opcode.h"

#include <cstdint>
#include <string>

namespace xmetal::cpu::ppc {

// Decoded Xenon PowerPC 64-bit / AltiVec / VMX128 instruction POD.
// Produced in O(1) by DecodeInstruction(raw, pc) using table-driven dispatch.
struct DecodedInstr {
  PpcOpcode opcode = PpcOpcode::kUnknown;
  std::uint32_t raw = 0U;
  std::uint32_t pc = 0U;
  std::uint32_t branch_target = 0U;

  std::int32_t simm = 0;    // Signed immediate or displacement (D/DS/I/B/vspltis*).
  std::uint32_t uimm = 0U;  // Unsigned immediate (logical/cmpli/shift/splat/D3D/etc.).

  std::uint16_t spr = 0U;  // Decoded 10-bit SPR or TBR index (mfspr/mtspr/mftb).

  // Scalar GPR / FPR / CR operands (5-bit 0..31; CR field bf/bfa 0..7).
  std::uint8_t rd = 0U;  // Destination RT / FRT / BT / BF (for compare/mcrf/mtfsfi).
  std::uint8_t rs = 0U;  // Source RS / FRS.
  std::uint8_t ra = 0U;  // Source/base RA / FRA / BA / BFA (for mcrf/mcrfs).
  std::uint8_t rb = 0U;  // Source/index RB / FRB / BB.
  std::uint8_t rc = 0U;  // Third FP source FRC (A-form fmadd/fsel/fmul).

  // Vector register operands (5-bit 0..31 for AltiVec, full 7-bit 0..127 for VMX128).
  std::uint8_t vd = 0U;
  std::uint8_t va = 0U;
  std::uint8_t vb = 0U;
  std::uint8_t vc = 0U;

  // Shift, rotate, mask, branch, CR mask, and VMX128 permute/D3D sub-fields.
  std::uint8_t sh = 0U;    // Shift/rotate amount (5-bit or 6-bit for rld*/sradi; SHB for vsldoi*).
  std::uint8_t mb = 0U;    // Mask begin (5-bit or 6-bit for rld*).
  std::uint8_t me = 0U;    // Mask end (5-bit or 6-bit for rldicr/rldcr).
  std::uint8_t bo = 0U;    // Branch options (bc/bclr/bcctr) or TO (tw/td/twi/tdi).
  std::uint8_t bi = 0U;    // Branch CR bit index (0..31).
  std::uint8_t crm = 0U;   // 8-bit CR field mask (mtcrf/mtocrf/mfocrf/mtfsf FM).
  std::uint8_t perm = 0U;  // 8-bit immediate permute mask (vpermwi128).
  std::uint8_t d3d_type = 0U;  // vpkd3d128 VD3D0 (3-bit type) or vupkd3d128 type.
  std::uint8_t d3d_pack = 0U;  // vpkd3d128 VD3D1 (2-bit input/pack mode).
  std::uint8_t d3d_rot = 0U;   // vpkd3d128 / vrlimi128 VD3D2 (2-bit rotate/shift).
  std::uint8_t l_bit = 0U;     // Compare L bit (0=32-bit, 1=64-bit), sync L, or dcbt TH/bh.

  bool rc_bit = false;         // Record bit (sets CR0 / CR1 / CR6).
  bool oe_bit = false;         // Overflow enable bit (XO-form).
  bool lk_bit = false;         // Link bit (updates LR on branch).
  bool aa_bit = false;         // Absolute address bit (b/bc).
  bool is_branch = false;      // Any branch instruction (b, bc, bclr, bcctr, with/without LK).
  bool is_terminator = false;  // Terminates a basic block (excludes normal returning bl/bctrl).

  [[nodiscard]] constexpr bool IsValid() const noexcept { return opcode != PpcOpcode::kUnknown; }

  // True if this branch instruction is unconditionally taken (b, blr, bctr, or bc with BO=1x1xx).
  [[nodiscard]] constexpr bool IsUnconditionalBranch() const noexcept {
    if (opcode == PpcOpcode::kB) {
      return true;
    }
    if (opcode == PpcOpcode::kBc || opcode == PpcOpcode::kBclr || opcode == PpcOpcode::kBcctr) {
      return (bo & 0x14U) == 0x14U;
    }
    return false;
  }

  // True if this instruction is a call (branch with LK=1).
  [[nodiscard]] constexpr bool IsCall() const noexcept { return is_branch && lk_bit; }
};

// Table-driven 32-bit Xenon PPC64 + AltiVec + VMX128 instruction decoder.
[[nodiscard]] DecodedInstr DecodeInstruction(std::uint32_t raw, std::uint32_t pc = 0U) noexcept;

// Formats a decoded instruction into canonical PowerPC/VMX128 assembly mnemonic & operands.
[[nodiscard]] std::string Disassemble(const DecodedInstr& instr);

// Convenience overload decoding and formatting a raw 32-bit big-endian host-order word.
[[nodiscard]] std::string Disassemble(std::uint32_t raw, std::uint32_t pc = 0U);

}  // namespace xmetal::cpu::ppc
