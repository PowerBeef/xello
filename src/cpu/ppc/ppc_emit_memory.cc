// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/hir/hir_types.h"
#include "xello/cpu/ppc/ppc_opcode.h"

#include "ppc_emit_internal.h"

#include <cstdint>

namespace xello::cpu::ppc::detail {

namespace {

void EmitIntLoad(PpcEmitContext& ctx, const DecodedInstr& instr, hir::TypeName load_type,
                 hir::MemFlags mem_flags, bool sign_extend, bool indexed, bool update) {
  auto& b = ctx.Builder();
  hir::HIRValue* ea64 =
      indexed ? ctx.ComputeEaX64(instr.ra, instr.rb) : ctx.ComputeEaD64(instr.ra, instr.simm);
  hir::HIRValue* ea32 = b.Truncate(ea64, hir::TypeName::kInt32);
  hir::HIRValue* raw = b.Load(ea32, load_type, mem_flags);

  hir::HIRValue* extended = raw;
  if (load_type != hir::TypeName::kInt64) {
    extended = sign_extend ? b.SignExtend(raw, hir::TypeName::kInt64)
                           : b.ZeroExtend(raw, hir::TypeName::kInt64);
  }
  ctx.StoreGpr(instr.rd, extended);
  if (update) {
    ctx.StoreGpr(instr.ra, ea64);
  }
}

void EmitIntStore(PpcEmitContext& ctx, const DecodedInstr& instr, hir::TypeName store_type,
                  hir::MemFlags mem_flags, bool indexed, bool update) {
  auto& b = ctx.Builder();
  hir::HIRValue* ea64 =
      indexed ? ctx.ComputeEaX64(instr.ra, instr.rb) : ctx.ComputeEaD64(instr.ra, instr.simm);
  hir::HIRValue* ea32 = b.Truncate(ea64, hir::TypeName::kInt32);
  hir::HIRValue* val = ctx.LoadGpr(instr.rs);
  if (store_type != hir::TypeName::kInt64) {
    val = b.Truncate(val, store_type);
  }
  b.Store(ea32, val, mem_flags);
  if (update) {
    ctx.StoreGpr(instr.ra, ea64);
  }
}

void EmitFpLoad(PpcEmitContext& ctx, const DecodedInstr& instr, bool is_single, bool indexed,
                bool update) {
  auto& b = ctx.Builder();
  hir::HIRValue* ea64 =
      indexed ? ctx.ComputeEaX64(instr.ra, instr.rb) : ctx.ComputeEaD64(instr.ra, instr.simm);
  hir::HIRValue* ea32 = b.Truncate(ea64, hir::TypeName::kInt32);
  if (is_single) {
    hir::HIRValue* raw32 = b.Load(ea32, hir::TypeName::kInt32, hir::MemFlags::kBigEndian);
    hir::HIRValue* f32 = b.Cast(raw32, hir::TypeName::kFloat32);
    hir::HIRValue* widened = b.Convert(f32, hir::TypeName::kFloat64);
    widened->SetFlag(hir::ValueFlags::kKnownExactFloat32);
    ctx.StoreFpr(instr.rd, widened);
  } else {
    hir::HIRValue* raw64 = b.Load(ea32, hir::TypeName::kInt64, hir::MemFlags::kBigEndian);
    ctx.StoreFpr(instr.rd, b.Cast(raw64, hir::TypeName::kFloat64));
  }
  if (update) {
    ctx.StoreGpr(instr.ra, ea64);
  }
}

void EmitFpStore(PpcEmitContext& ctx, const DecodedInstr& instr, bool is_single, bool indexed,
                 bool update) {
  auto& b = ctx.Builder();
  hir::HIRValue* ea64 =
      indexed ? ctx.ComputeEaX64(instr.ra, instr.rb) : ctx.ComputeEaD64(instr.ra, instr.simm);
  hir::HIRValue* ea32 = b.Truncate(ea64, hir::TypeName::kInt32);
  hir::HIRValue* f64 = ctx.LoadFpr(instr.rs);
  if (is_single) {
    hir::HIRValue* f32 = b.Convert(f64, hir::TypeName::kFloat32);
    b.Store(ea32, b.Cast(f32, hir::TypeName::kInt32), hir::MemFlags::kBigEndian);
  } else {
    b.Store(ea32, b.Cast(f64, hir::TypeName::kInt64), hir::MemFlags::kBigEndian);
  }
  if (update) {
    ctx.StoreGpr(instr.ra, ea64);
  }
}

void EmitLswi(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  hir::HIRValue* base = ctx.ComputeEaD32(instr.ra, 0);
  const std::uint32_t nb = (instr.uimm == 0U) ? 32U : instr.uimm;

  std::uint32_t reg = instr.rd;
  std::uint32_t offset = 0U;
  while (offset < nb) {
    hir::HIRValue* word = b.LoadConstantUint32(0U);
    for (std::uint32_t byte_in_word = 0U; byte_in_word < 4U && offset < nb;
         ++byte_in_word, ++offset) {
      hir::HIRValue* addr = (offset == 0U) ? base : b.Add(base, b.LoadConstantUint32(offset));
      hir::HIRValue* byte_val = b.ZeroExtend(
          b.Load(addr, hir::TypeName::kInt8, hir::MemFlags::kNone), hir::TypeName::kInt32);
      const auto shift = static_cast<std::uint8_t>((3U - byte_in_word) * 8U);
      hir::HIRValue* placed =
          (shift == 0U) ? byte_val : b.Shl(byte_val, b.LoadConstantUint8(shift));
      word = b.Or(word, placed);
    }
    ctx.StoreGpr(reg, b.ZeroExtend(word, hir::TypeName::kInt64));
    reg = (reg + 1U) & 31U;
  }
}

void EmitStswi(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  hir::HIRValue* base = ctx.ComputeEaD32(instr.ra, 0);
  const std::uint32_t nb = (instr.uimm == 0U) ? 32U : instr.uimm;

  std::uint32_t reg = instr.rs;
  std::uint32_t offset = 0U;
  while (offset < nb) {
    hir::HIRValue* word = b.Truncate(ctx.LoadGpr(reg), hir::TypeName::kInt32);
    for (std::uint32_t byte_in_word = 0U; byte_in_word < 4U && offset < nb;
         ++byte_in_word, ++offset) {
      hir::HIRValue* addr = (offset == 0U) ? base : b.Add(base, b.LoadConstantUint32(offset));
      const auto shift = static_cast<std::uint8_t>((3U - byte_in_word) * 8U);
      hir::HIRValue* shifted = (shift == 0U) ? word : b.Shr(word, b.LoadConstantUint8(shift));
      b.Store(addr, b.Truncate(shifted, hir::TypeName::kInt8), hir::MemFlags::kNone);
    }
    reg = (reg + 1U) & 31U;
  }
}

void EmitLswx(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  hir::HIRValue* base = ctx.ComputeEaX32(instr.ra, instr.rb);
  hir::HIRValue* count = b.And(b.ZeroExtend(ctx.LoadXerByteCount(), hir::TypeName::kInt32),
                               b.LoadConstantUint32(xer_byte_count_mask));
  hir::HIRLabel* done = b.NewLabel("lswx_done");

  // Maximum XER byte count is 127 bytes (<= 32 GPRs). Unroll per register with early exit so
  // all destination context offsets remain static SSA.
  for (std::uint32_t word_idx = 0U; word_idx < 32U; ++word_idx) {
    const std::uint32_t base_off = word_idx * 4U;
    hir::HIRValue* has_more = b.CompareUgt(count, b.LoadConstantUint32(base_off));
    b.BranchFalse(has_more, done);

    for (std::uint32_t byte_i = 0U; byte_i < 4U; ++byte_i) {
      const std::uint32_t off = base_off + byte_i;
      if (off >= 127U) {
        break;
      }
      hir::HIRLabel* skip_byte = b.NewLabel("lswx_skip");
      hir::HIRValue* in_bounds = b.CompareUgt(count, b.LoadConstantUint32(off));
      b.BranchFalse(in_bounds, skip_byte);

      hir::HIRValue* addr = (off == 0U) ? base : b.Add(base, b.LoadConstantUint32(off));
      hir::HIRValue* byte_val = b.ZeroExtend(
          b.Load(addr, hir::TypeName::kInt8, hir::MemFlags::kNone), hir::TypeName::kInt32);
      const auto shift = static_cast<std::uint8_t>((3U - byte_i) * 8U);
      hir::HIRValue* placed =
          (shift == 0U) ? byte_val : b.Shl(byte_val, b.LoadConstantUint8(shift));
      hir::HIRValue* merged = placed;
      if (byte_i != 0U) {
        hir::HIRValue* prev =
            b.LoadContext(static_cast<std::uint32_t>(OffsetOfScratchU32()), hir::TypeName::kInt32);
        merged = b.Or(prev, placed);
      }
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfScratchU32()), merged);
      b.Branch(skip_byte);
      b.MarkLabel(skip_byte);
    }

    hir::HIRValue* acc =
        b.LoadContext(static_cast<std::uint32_t>(OffsetOfScratchU32()), hir::TypeName::kInt32);
    const std::uint32_t target_reg = (instr.rd + word_idx) & 31U;
    ctx.StoreGpr(target_reg, b.ZeroExtend(acc, hir::TypeName::kInt64));
  }

  b.Branch(done);
  b.MarkLabel(done);
}

void EmitStswx(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  hir::HIRValue* base = ctx.ComputeEaX32(instr.ra, instr.rb);
  hir::HIRValue* count = b.And(b.ZeroExtend(ctx.LoadXerByteCount(), hir::TypeName::kInt32),
                               b.LoadConstantUint32(xer_byte_count_mask));
  hir::HIRLabel* done = b.NewLabel("stswx_done");

  for (std::uint32_t word_idx = 0U; word_idx < 32U; ++word_idx) {
    const std::uint32_t base_off = word_idx * 4U;
    hir::HIRValue* has_more = b.CompareUgt(count, b.LoadConstantUint32(base_off));
    b.BranchFalse(has_more, done);

    const std::uint32_t src_reg = (instr.rs + word_idx) & 31U;
    hir::HIRValue* word = b.Truncate(ctx.LoadGpr(src_reg), hir::TypeName::kInt32);
    for (std::uint32_t byte_i = 0U; byte_i < 4U; ++byte_i) {
      const std::uint32_t off = base_off + byte_i;
      if (off >= 127U) {
        break;
      }
      hir::HIRValue* in_bounds = b.CompareUgt(count, b.LoadConstantUint32(off));
      b.BranchFalse(in_bounds, done);
      hir::HIRValue* addr = (off == 0U) ? base : b.Add(base, b.LoadConstantUint32(off));
      const auto shift = static_cast<std::uint8_t>((3U - byte_i) * 8U);
      hir::HIRValue* shifted = (shift == 0U) ? word : b.Shr(word, b.LoadConstantUint8(shift));
      b.Store(addr, b.Truncate(shifted, hir::TypeName::kInt8), hir::MemFlags::kNone);
    }
  }

  b.Branch(done);
  b.MarkLabel(done);
}

}  // namespace

bool EmitMemoryInstruction(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();

  switch (instr.opcode) {
    // ---- Integer Loads ----
    case PpcOpcode::kLbz:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt8, hir::MemFlags::kNone, false, false, false);
      return true;
    case PpcOpcode::kLbzu:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt8, hir::MemFlags::kNone, false, false, true);
      return true;
    case PpcOpcode::kLbzx:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt8, hir::MemFlags::kNone, false, true, false);
      return true;
    case PpcOpcode::kLbzux:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt8, hir::MemFlags::kNone, false, true, true);
      return true;

    case PpcOpcode::kLhz:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt16, hir::MemFlags::kBigEndian, false, false,
                  false);
      return true;
    case PpcOpcode::kLhzu:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt16, hir::MemFlags::kBigEndian, false, false, true);
      return true;
    case PpcOpcode::kLhzx:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt16, hir::MemFlags::kBigEndian, false, true, false);
      return true;
    case PpcOpcode::kLhzux:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt16, hir::MemFlags::kBigEndian, false, true, true);
      return true;

    case PpcOpcode::kLha:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt16, hir::MemFlags::kBigEndian, true, false, false);
      return true;
    case PpcOpcode::kLhau:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt16, hir::MemFlags::kBigEndian, true, false, true);
      return true;
    case PpcOpcode::kLhax:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt16, hir::MemFlags::kBigEndian, true, true, false);
      return true;
    case PpcOpcode::kLhaux:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt16, hir::MemFlags::kBigEndian, true, true, true);
      return true;

    case PpcOpcode::kLwz:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt32, hir::MemFlags::kBigEndian, false, false,
                  false);
      return true;
    case PpcOpcode::kLwzu:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt32, hir::MemFlags::kBigEndian, false, false, true);
      return true;
    case PpcOpcode::kLwzx:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt32, hir::MemFlags::kBigEndian, false, true, false);
      return true;
    case PpcOpcode::kLwzux:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt32, hir::MemFlags::kBigEndian, false, true, true);
      return true;

    case PpcOpcode::kLwa:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt32, hir::MemFlags::kBigEndian, true, false, false);
      return true;
    case PpcOpcode::kLwax:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt32, hir::MemFlags::kBigEndian, true, true, false);
      return true;
    case PpcOpcode::kLwaux:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt32, hir::MemFlags::kBigEndian, true, true, true);
      return true;

    case PpcOpcode::kLd:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt64, hir::MemFlags::kBigEndian, false, false,
                  false);
      return true;
    case PpcOpcode::kLdu:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt64, hir::MemFlags::kBigEndian, false, false, true);
      return true;
    case PpcOpcode::kLdx:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt64, hir::MemFlags::kBigEndian, false, true, false);
      return true;
    case PpcOpcode::kLdux:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt64, hir::MemFlags::kBigEndian, false, true, true);
      return true;

    // ---- Byte-Reversed Loads (Little-Endian) ----
    case PpcOpcode::kLhbrx:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt16, hir::MemFlags::kNone, false, true, false);
      return true;
    case PpcOpcode::kLwbrx:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt32, hir::MemFlags::kNone, false, true, false);
      return true;
    case PpcOpcode::kLdbrx:
      EmitIntLoad(ctx, instr, hir::TypeName::kInt64, hir::MemFlags::kNone, false, true, false);
      return true;

    // ---- Integer Stores ----
    case PpcOpcode::kStb:
      EmitIntStore(ctx, instr, hir::TypeName::kInt8, hir::MemFlags::kNone, false, false);
      return true;
    case PpcOpcode::kStbu:
      EmitIntStore(ctx, instr, hir::TypeName::kInt8, hir::MemFlags::kNone, false, true);
      return true;
    case PpcOpcode::kStbx:
      EmitIntStore(ctx, instr, hir::TypeName::kInt8, hir::MemFlags::kNone, true, false);
      return true;
    case PpcOpcode::kStbux:
      EmitIntStore(ctx, instr, hir::TypeName::kInt8, hir::MemFlags::kNone, true, true);
      return true;

    case PpcOpcode::kSth:
      EmitIntStore(ctx, instr, hir::TypeName::kInt16, hir::MemFlags::kBigEndian, false, false);
      return true;
    case PpcOpcode::kSthu:
      EmitIntStore(ctx, instr, hir::TypeName::kInt16, hir::MemFlags::kBigEndian, false, true);
      return true;
    case PpcOpcode::kSthx:
      EmitIntStore(ctx, instr, hir::TypeName::kInt16, hir::MemFlags::kBigEndian, true, false);
      return true;
    case PpcOpcode::kSthux:
      EmitIntStore(ctx, instr, hir::TypeName::kInt16, hir::MemFlags::kBigEndian, true, true);
      return true;

    case PpcOpcode::kStw:
      EmitIntStore(ctx, instr, hir::TypeName::kInt32, hir::MemFlags::kBigEndian, false, false);
      return true;
    case PpcOpcode::kStwu:
      EmitIntStore(ctx, instr, hir::TypeName::kInt32, hir::MemFlags::kBigEndian, false, true);
      return true;
    case PpcOpcode::kStwx:
      EmitIntStore(ctx, instr, hir::TypeName::kInt32, hir::MemFlags::kBigEndian, true, false);
      return true;
    case PpcOpcode::kStwux:
      EmitIntStore(ctx, instr, hir::TypeName::kInt32, hir::MemFlags::kBigEndian, true, true);
      return true;

    case PpcOpcode::kStd:
      EmitIntStore(ctx, instr, hir::TypeName::kInt64, hir::MemFlags::kBigEndian, false, false);
      return true;
    case PpcOpcode::kStdu:
      EmitIntStore(ctx, instr, hir::TypeName::kInt64, hir::MemFlags::kBigEndian, false, true);
      return true;
    case PpcOpcode::kStdx:
      EmitIntStore(ctx, instr, hir::TypeName::kInt64, hir::MemFlags::kBigEndian, true, false);
      return true;
    case PpcOpcode::kStdux:
      EmitIntStore(ctx, instr, hir::TypeName::kInt64, hir::MemFlags::kBigEndian, true, true);
      return true;

    // ---- Byte-Reversed Stores (Little-Endian) ----
    case PpcOpcode::kSthbrx:
      EmitIntStore(ctx, instr, hir::TypeName::kInt16, hir::MemFlags::kNone, true, false);
      return true;
    case PpcOpcode::kStwbrx:
      EmitIntStore(ctx, instr, hir::TypeName::kInt32, hir::MemFlags::kNone, true, false);
      return true;
    case PpcOpcode::kStdbrx:
      EmitIntStore(ctx, instr, hir::TypeName::kInt64, hir::MemFlags::kNone, true, false);
      return true;

    // ---- Load/Store Multiple & String ----
    case PpcOpcode::kLmw: {
      hir::HIRValue* base = ctx.ComputeEaD32(instr.ra, instr.simm);
      for (std::uint32_t r = instr.rd; r < num_gprs; ++r) {
        const std::uint32_t disp = (r - instr.rd) * 4U;
        hir::HIRValue* addr = (disp == 0U) ? base : b.Add(base, b.LoadConstantUint32(disp));
        hir::HIRValue* word = b.Load(addr, hir::TypeName::kInt32, hir::MemFlags::kBigEndian);
        ctx.StoreGpr(r, b.ZeroExtend(word, hir::TypeName::kInt64));
      }
      return true;
    }
    case PpcOpcode::kStmw: {
      hir::HIRValue* base = ctx.ComputeEaD32(instr.ra, instr.simm);
      for (std::uint32_t r = instr.rs; r < num_gprs; ++r) {
        const std::uint32_t disp = (r - instr.rs) * 4U;
        hir::HIRValue* addr = (disp == 0U) ? base : b.Add(base, b.LoadConstantUint32(disp));
        b.Store(addr, b.Truncate(ctx.LoadGpr(r), hir::TypeName::kInt32), hir::MemFlags::kBigEndian);
      }
      return true;
    }
    case PpcOpcode::kLswi:
      EmitLswi(ctx, instr);
      return true;
    case PpcOpcode::kStswi:
      EmitStswi(ctx, instr);
      return true;
    case PpcOpcode::kLswx:
      EmitLswx(ctx, instr);
      return true;
    case PpcOpcode::kStswx:
      EmitStswx(ctx, instr);
      return true;

    // ---- Floating-Point Loads & Stores ----
    case PpcOpcode::kLfs:
      EmitFpLoad(ctx, instr, true, false, false);
      return true;
    case PpcOpcode::kLfsu:
      EmitFpLoad(ctx, instr, true, false, true);
      return true;
    case PpcOpcode::kLfsx:
      EmitFpLoad(ctx, instr, true, true, false);
      return true;
    case PpcOpcode::kLfsux:
      EmitFpLoad(ctx, instr, true, true, true);
      return true;

    case PpcOpcode::kLfd:
      EmitFpLoad(ctx, instr, false, false, false);
      return true;
    case PpcOpcode::kLfdu:
      EmitFpLoad(ctx, instr, false, false, true);
      return true;
    case PpcOpcode::kLfdx:
      EmitFpLoad(ctx, instr, false, true, false);
      return true;
    case PpcOpcode::kLfdux:
      EmitFpLoad(ctx, instr, false, true, true);
      return true;

    case PpcOpcode::kStfs:
      EmitFpStore(ctx, instr, true, false, false);
      return true;
    case PpcOpcode::kStfsu:
      EmitFpStore(ctx, instr, true, false, true);
      return true;
    case PpcOpcode::kStfsx:
      EmitFpStore(ctx, instr, true, true, false);
      return true;
    case PpcOpcode::kStfsux:
      EmitFpStore(ctx, instr, true, true, true);
      return true;

    case PpcOpcode::kStfd:
      EmitFpStore(ctx, instr, false, false, false);
      return true;
    case PpcOpcode::kStfdu:
      EmitFpStore(ctx, instr, false, false, true);
      return true;
    case PpcOpcode::kStfdx:
      EmitFpStore(ctx, instr, false, true, false);
      return true;
    case PpcOpcode::kStfdux:
      EmitFpStore(ctx, instr, false, true, true);
      return true;

    case PpcOpcode::kStfiwx: {
      hir::HIRValue* ea32 = ctx.ComputeEaX32(instr.ra, instr.rb);
      hir::HIRValue* bits64 = b.Cast(ctx.LoadFpr(instr.rs), hir::TypeName::kInt64);
      b.Store(ea32, b.Truncate(bits64, hir::TypeName::kInt32), hir::MemFlags::kBigEndian);
      return true;
    }

    // ---- Atomics (LL/SC) ----
    case PpcOpcode::kLwarx: {
      hir::HIRValue* ea32 = ctx.ComputeEaX32(instr.ra, instr.rb);
      hir::HIRValue* val32 =
          b.LoadAcquireReserve(ea32, hir::TypeName::kInt32, hir::MemFlags::kBigEndian);
      ctx.StoreGpr(instr.rd, b.ZeroExtend(val32, hir::TypeName::kInt64));
      return true;
    }
    case PpcOpcode::kLdarx: {
      hir::HIRValue* ea32 = ctx.ComputeEaX32(instr.ra, instr.rb);
      hir::HIRValue* val64 =
          b.LoadAcquireReserve(ea32, hir::TypeName::kInt64, hir::MemFlags::kBigEndian);
      ctx.StoreGpr(instr.rd, val64);
      return true;
    }
    case PpcOpcode::kStwcxDot: {
      hir::HIRValue* ea32 = ctx.ComputeEaX32(instr.ra, instr.rb);
      hir::HIRValue* val32 = b.Truncate(ctx.LoadGpr(instr.rs), hir::TypeName::kInt32);
      hir::HIRValue* ok = b.StoreReleaseConditional(ea32, val32, hir::MemFlags::kBigEndian);
      hir::HIRValue* zero8 = b.LoadConstantUint8(0U);
      ctx.StoreCrBits(0U, zero8, zero8, ok, ctx.LoadXerSo());
      return true;
    }
    case PpcOpcode::kStdcxDot: {
      hir::HIRValue* ea32 = ctx.ComputeEaX32(instr.ra, instr.rb);
      hir::HIRValue* val64 = ctx.LoadGpr(instr.rs);
      hir::HIRValue* ok = b.StoreReleaseConditional(ea32, val64, hir::MemFlags::kBigEndian);
      hir::HIRValue* zero8 = b.LoadConstantUint8(0U);
      ctx.StoreCrBits(0U, zero8, zero8, ok, ctx.LoadXerSo());
      return true;
    }

    // ---- Barriers & Cache Control ----
    case PpcOpcode::kSync:
    case PpcOpcode::kPtesync:
      b.Fence(hir::FenceKind::kFull);
      return true;
    case PpcOpcode::kLwsync:
      b.Fence(hir::FenceKind::kLight);
      return true;
    case PpcOpcode::kEieio:
      b.Fence(hir::FenceKind::kDevice);
      return true;
    case PpcOpcode::kIsync:
      b.Fence(hir::FenceKind::kInstruction);
      return true;
    case PpcOpcode::kDcbz:
    case PpcOpcode::kDcbz128: {
      hir::HIRValue* ea32 = ctx.ComputeEaX32(instr.ra, instr.rb);
      hir::HIRValue* aligned128 = b.And(ea32, b.LoadConstantUint32(~127U));
      b.MemsetZero128(aligned128, hir::MemFlags::kNone);
      return true;
    }
    case PpcOpcode::kIcbi: {
      // Guest icbi rA, rB flushes the 128-byte instruction cache line covering EA; trigger
      // fast shadow-page-guarded SMC invalidation (H-5).
      hir::HIRValue* ea32 = ctx.ComputeEaX32(instr.ra, instr.rb);
      hir::HIRValue* aligned128 = b.And(ea32, b.LoadConstantUint32(~127U));
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfScratchU32()), aligned128);
      b.CallExtern(ppc_internal_icbi_extern_id, hir::CallFlags::kNone);
      return true;
    }
    case PpcOpcode::kDcbf:
    case PpcOpcode::kDcbst:
    case PpcOpcode::kDcbt:
    case PpcOpcode::kDcbtst:
    case PpcOpcode::kDcbi:
    case PpcOpcode::kDst:
    case PpcOpcode::kDstst:
    case PpcOpcode::kDss:
      b.Nop();
      return true;

    default:
      return false;
  }
}

}  // namespace xello::cpu::ppc::detail
