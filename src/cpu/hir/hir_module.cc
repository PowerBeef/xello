// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/hir/hir_module.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <new>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xello::cpu::hir {

// ============================================================================
// HIRArena
// ============================================================================

HIRArena::HIRArena(std::size_t initial_chunk_size)
    : default_size_(initial_chunk_size == 0U ? default_chunk_size : initial_chunk_size) {}

HIRArena::~HIRArena() {
  FreeAllChunks();
}

HIRArena::HIRArena(HIRArena&& other) noexcept
    : default_size_(other.default_size_),
      current_chunk_(other.current_chunk_),
      total_allocated_(other.total_allocated_),
      chunks_(std::move(other.chunks_)) {
  other.current_chunk_ = 0U;
  other.total_allocated_ = 0U;
}

HIRArena& HIRArena::operator=(HIRArena&& other) noexcept {
  if (this != &other) {
    FreeAllChunks();
    default_size_ = other.default_size_;
    current_chunk_ = other.current_chunk_;
    total_allocated_ = other.total_allocated_;
    chunks_ = std::move(other.chunks_);
    other.current_chunk_ = 0U;
    other.total_allocated_ = 0U;
  }
  return *this;
}

void HIRArena::Reset() noexcept {
  for (auto& chunk : chunks_) {
    chunk.used = 0U;
  }
  current_chunk_ = 0U;
  total_allocated_ = 0U;
}

void HIRArena::ShrinkToFit() noexcept {
  while (chunks_.size() > 1U) {
    const auto& back = chunks_.back();
    ::operator delete(back.data, std::align_val_t{back.alignment});
    chunks_.pop_back();
  }
  if (current_chunk_ >= chunks_.size()) {
    current_chunk_ = 0U;
  }
}

void* HIRArena::AllocateSlow(std::size_t bytes, std::size_t alignment) {
  // First try any pre-allocated subsequent chunk left over from prior Reset().
  for (std::size_t next_idx = current_chunk_ + 1U; next_idx < chunks_.size(); ++next_idx) {
    auto& chunk = chunks_[next_idx];
    const std::size_t aligned_offset = xello::base::AlignUp(chunk.used, alignment);
    if (aligned_offset + bytes <= chunk.capacity) {
      current_chunk_ = next_idx;
      chunk.used = aligned_offset + bytes;
      total_allocated_ += bytes;
      return chunk.data + aligned_offset;
    }
  }

  std::size_t new_capacity = default_size_;
  if (!chunks_.empty()) {
    new_capacity = std::max(default_size_, chunks_.back().capacity * 2U);
  }
  const std::size_t needed = bytes + alignment;
  if (new_capacity < needed) {
    new_capacity = xello::base::AlignUp(needed, static_cast<std::size_t>(4096U));
  }

  constexpr std::size_t min_chunk_align = 64U;
  const std::size_t alloc_align = std::max(alignment, min_chunk_align);
  auto* mem = static_cast<std::byte*>(::operator new(new_capacity, std::align_val_t{alloc_align}));
  Chunk new_chunk{};
  new_chunk.data = mem;
  new_chunk.capacity = new_capacity;
  new_chunk.used = bytes;
  new_chunk.alignment = alloc_align;
  chunks_.push_back(new_chunk);
  current_chunk_ = chunks_.size() - 1U;
  total_allocated_ += bytes;
  return mem;
}

void HIRArena::FreeAllChunks() noexcept {
  for (const auto& chunk : chunks_) {
    if (chunk.data != nullptr) {
      ::operator delete(chunk.data, std::align_val_t{chunk.alignment});
    }
  }
  chunks_.clear();
  current_chunk_ = 0U;
  total_allocated_ = 0U;
}

// ============================================================================
// HIRInstr::Remove
// ============================================================================

void HIRInstr::Remove() noexcept {
  ClearUses();
  if (dest != nullptr && dest->def == this) {
    dest->def = nullptr;
  }
  if (block != nullptr) {
    block->RemoveInstr(this);
  }
}

// ============================================================================
// HIRModule
// ============================================================================

HIRModule::HIRModule(std::size_t arena_chunk_size) : arena_(arena_chunk_size) {}

void HIRModule::Reset() noexcept {
  arena_.Reset();
  name_ = nullptr;
  guest_start_pc_ = 0U;
  guest_end_pc_ = 0U;
  block_head_ = nullptr;
  block_tail_ = nullptr;
  block_count_ = 0U;
  next_value_ordinal_ = 0U;
  next_label_id_ = 0U;
  cfg_valid_ = false;
  rpo_blocks_.clear();
  switch_tables_.clear();
  ClearRegisterAllocationInfo();
}

HIRBlock* HIRModule::AllocBlock() {
  auto* block = arena_.Allocate<HIRBlock>();
  block->ordinal = block_count_;
  return block;
}

HIRLabel* HIRModule::AllocLabel(std::string_view name, std::uint32_t guest_pc) {
  auto* label = arena_.Allocate<HIRLabel>();
  label->id = next_label_id_++;
  label->guest_pc = guest_pc;
  if (!name.empty()) {
    label->name = arena_.CopyString(name);
  }
  return label;
}

HIRValue* HIRModule::AllocValue(TypeName type) {
  auto* value = arena_.Allocate<HIRValue>();
  value->ordinal = next_value_ordinal_++;
  value->type = type;
  return value;
}

HIRInstr* HIRModule::AllocInstr(Opcode opcode, std::uint16_t flags, std::uint32_t guest_pc) {
  auto* instr = arena_.Allocate<HIRInstr>();
  instr->opcode = opcode;
  instr->flags = flags;
  instr->guest_pc = guest_pc;
  return instr;
}

HIREdge* HIRModule::AddEdge(HIRBlock* src, HIRBlock* dst, EdgeFlags flags) {
  if (src == nullptr || dst == nullptr) {
    return nullptr;
  }
  auto* edge = arena_.Allocate<HIREdge>();
  edge->src = src;
  edge->dst = dst;
  edge->flags = static_cast<std::uint8_t>(flags);

  edge->src_next = src->outgoing_edge_head;
  src->outgoing_edge_head = edge;
  ++src->outgoing_edge_count;

  edge->dst_next = dst->incoming_edge_head;
  dst->incoming_edge_head = edge;
  ++dst->incoming_edge_count;
  return edge;
}

HIRValue* HIRModule::CreateConstantInt8(std::int8_t v) {
  auto* val = AllocValue(TypeName::kInt8);
  val->SetConstantInt8(v);
  return val;
}

HIRValue* HIRModule::CreateConstantUint8(std::uint8_t v) {
  auto* val = AllocValue(TypeName::kInt8);
  val->SetConstantUint8(v);
  return val;
}

HIRValue* HIRModule::CreateConstantInt16(std::int16_t v) {
  auto* val = AllocValue(TypeName::kInt16);
  val->SetConstantInt16(v);
  return val;
}

HIRValue* HIRModule::CreateConstantUint16(std::uint16_t v) {
  auto* val = AllocValue(TypeName::kInt16);
  val->SetConstantUint16(v);
  return val;
}

HIRValue* HIRModule::CreateConstantInt32(std::int32_t v) {
  auto* val = AllocValue(TypeName::kInt32);
  val->SetConstantInt32(v);
  return val;
}

HIRValue* HIRModule::CreateConstantUint32(std::uint32_t v) {
  auto* val = AllocValue(TypeName::kInt32);
  val->SetConstantUint32(v);
  return val;
}

HIRValue* HIRModule::CreateConstantInt64(std::int64_t v) {
  auto* val = AllocValue(TypeName::kInt64);
  val->SetConstantInt64(v);
  return val;
}

HIRValue* HIRModule::CreateConstantUint64(std::uint64_t v) {
  auto* val = AllocValue(TypeName::kInt64);
  val->SetConstantUint64(v);
  return val;
}

HIRValue* HIRModule::CreateConstantFloat32(float v) {
  auto* val = AllocValue(TypeName::kFloat32);
  val->SetConstantFloat32(v);
  return val;
}

HIRValue* HIRModule::CreateConstantFloat64(double v) {
  auto* val = AllocValue(TypeName::kFloat64);
  val->SetConstantFloat64(v);
  return val;
}

HIRValue* HIRModule::CreateConstantVec128(const Vec128& v) {
  auto* val = AllocValue(TypeName::kVec128);
  val->SetConstantVec128(v);
  return val;
}

HIRValue* HIRModule::CreateConstantZero(TypeName type) {
  auto* val = AllocValue(type);
  if (type == TypeName::kVec128) {
    val->SetConstantVec128(Vec128::Zero());
  } else {
    val->SetConstantUint64(0ULL);
  }
  return val;
}

HIRValue* HIRModule::CreateConstantInteger(TypeName type, std::uint64_t bits) {
  auto* val = AllocValue(type);
  switch (type) {
    case TypeName::kInt8:
      val->SetConstantUint8(static_cast<std::uint8_t>(bits));
      break;
    case TypeName::kInt16:
      val->SetConstantUint16(static_cast<std::uint16_t>(bits));
      break;
    case TypeName::kInt32:
      val->SetConstantUint32(static_cast<std::uint32_t>(bits));
      break;
    case TypeName::kInt64:
    default:
      val->SetConstantUint64(bits);
      break;
  }
  return val;
}

void HIRModule::AppendBlock(HIRBlock* block) noexcept {
  if (block == nullptr) {
    return;
  }
  block->prev = block_tail_;
  block->next = nullptr;
  if (block_tail_ != nullptr) {
    block_tail_->next = block;
  } else {
    block_head_ = block;
  }
  block_tail_ = block;
  block->ordinal = block_count_++;
  cfg_valid_ = false;
}

void HIRModule::RemoveBlock(HIRBlock* block) noexcept {
  if (block == nullptr) {
    return;
  }
  HIRInstr* cur = block->instr_head;
  while (cur != nullptr) {
    HIRInstr* next = cur->next;
    cur->Remove();
    cur = next;
  }
  HIRLabel* lbl = block->label_head;
  while (lbl != nullptr) {
    HIRLabel* next = lbl->next;
    lbl->block = nullptr;
    lbl->prev = nullptr;
    lbl->next = nullptr;
    lbl = next;
  }
  block->label_head = nullptr;
  block->label_tail = nullptr;

  if (block->prev != nullptr) {
    block->prev->next = block->next;
  } else if (block_head_ == block) {
    block_head_ = block->next;
  }
  if (block->next != nullptr) {
    block->next->prev = block->prev;
  } else if (block_tail_ == block) {
    block_tail_ = block->prev;
  }
  block->prev = nullptr;
  block->next = nullptr;
  block->ClearEdges();
  if (block_count_ > 0U) {
    --block_count_;
  }
  cfg_valid_ = false;
}

void HIRModule::RenumberBlocks() noexcept {
  std::uint32_t idx = 0U;
  for (HIRBlock* b = block_head_; b != nullptr; b = b->next) {
    b->ordinal = idx++;
  }
  block_count_ = idx;
}

void HIRModule::ClearAllEdges() noexcept {
  for (HIRBlock* b = block_head_; b != nullptr; b = b->next) {
    b->ClearEdges();
    b->idom = nullptr;
    b->is_loop_header = false;
  }
}

std::size_t HIRModule::InstructionCount() const noexcept {
  std::size_t count = 0U;
  for (const HIRBlock* b = block_head_; b != nullptr; b = b->next) {
    for (const HIRInstr* i = b->instr_head; i != nullptr; i = i->next) {
      ++count;
    }
  }
  return count;
}

// ============================================================================
// Human-Readable IR Dumper
// ============================================================================

namespace {

std::string FormatValue(const HIRValue* val, bool show_reg) {
  if (val == nullptr) {
    return "<null>";
  }
  char buf[128];
  if (val->IsConstant()) {
    switch (val->type) {
      case TypeName::kInt8:
        std::snprintf(buf, sizeof(buf), "0x%02x.i8", static_cast<unsigned>(val->ConstantUint8()));
        return buf;
      case TypeName::kInt16:
        std::snprintf(buf, sizeof(buf), "0x%04x.i16", static_cast<unsigned>(val->ConstantUint16()));
        return buf;
      case TypeName::kInt32:
        std::snprintf(buf, sizeof(buf), "0x%x.i32", val->ConstantUint32());
        return buf;
      case TypeName::kInt64:
        std::snprintf(buf, sizeof(buf), "0x%llx.i64",
                      static_cast<unsigned long long>(val->ConstantUint64()));
        return buf;
      case TypeName::kFloat32:
        std::snprintf(buf, sizeof(buf), "%g.f32", static_cast<double>(val->ConstantFloat32()));
        return buf;
      case TypeName::kFloat64:
        std::snprintf(buf, sizeof(buf), "%g.f64", val->ConstantFloat64());
        return buf;
      case TypeName::kVec128: {
        const auto w = val->ConstantVec128().AsU32();
        std::snprintf(buf, sizeof(buf), "<0x%08x, 0x%08x, 0x%08x, 0x%08x>.v128", w[0], w[1], w[2],
                      w[3]);
        return buf;
      }
      case TypeName::kVoid:
        return "void";
    }
  }

  const std::string_view type_str = TypeNameString(val->type);
  std::snprintf(buf, sizeof(buf), "v%u.%.*s", val->ordinal, static_cast<int>(type_str.size()),
                type_str.data());
  std::string out(buf);
  if (show_reg && val->assigned_reg.IsValid()) {
    if (val->assigned_reg.IsAllocated()) {
      const char prefix = val->assigned_reg.reg_class == RegClass::kGpr ? 'x' : 'v';
      std::snprintf(buf, sizeof(buf), "[%c%u]", prefix,
                    static_cast<unsigned>(val->assigned_reg.reg_index));
      out += buf;
    } else if (val->assigned_reg.IsSpilled()) {
      std::snprintf(buf, sizeof(buf), "[spill#%d]", val->assigned_reg.spill_slot);
      out += buf;
    }
  }
  return out;
}

std::string FormatLabel(const HIRLabel* label) {
  if (label == nullptr) {
    return "<null-label>";
  }
  char buf[96];
  if (label->name != nullptr && label->name[0] != '\0') {
    std::snprintf(buf, sizeof(buf), "L%u:%s", label->id, label->name);
  } else {
    std::snprintf(buf, sizeof(buf), "L%u", label->id);
  }
  return buf;
}

std::string FormatOperand(OperandKind kind, const Operand& op, bool show_reg) {
  char buf[64];
  switch (kind) {
    case OperandKind::kNone:
      return {};
    case OperandKind::kValue:
      return FormatValue(op.value, show_reg);
    case OperandKind::kOffset:
      std::snprintf(buf, sizeof(buf), "+0x%llx", static_cast<unsigned long long>(op.offset));
      return buf;
    case OperandKind::kLabel:
      return FormatLabel(op.label);
    case OperandKind::kImmediate:
      std::snprintf(buf, sizeof(buf), "#0x%llx", static_cast<unsigned long long>(op.imm_u64));
      return buf;
    case OperandKind::kSymbol:
      std::snprintf(buf, sizeof(buf), "@0x%llx", static_cast<unsigned long long>(op.offset));
      return buf;
    case OperandKind::kString:
      return op.string_value != nullptr ? std::string("\"") + op.string_value + "\"" : "\"\"";
  }
  return {};
}

std::string FormatOpcodeModifiers(const HIRInstr* instr) {
  std::string mod;
  switch (instr->opcode) {
    case Opcode::kConvert: {
      mod += '.';
      mod += RoundingModeName(UnpackConvertRounding(instr->flags));
      const auto cf = UnpackConvertFlags(instr->flags);
      if (HasConvertFlag(cf, ConvertFlags::kUnsigned)) {
        mod += ".u";
      }
      if (HasConvertFlag(cf, ConvertFlags::kSaturate)) {
        mod += ".sat";
      }
      break;
    }
    case Opcode::kRound:
      mod += '.';
      mod += RoundingModeName(static_cast<RoundingMode>(instr->flags & 0x0FU));
      break;
    case Opcode::kMulHi:
    case Opcode::kDiv:
      if (HasArithFlag(static_cast<ArithFlags>(instr->flags), ArithFlags::kUnsigned)) {
        mod += ".u";
      } else {
        mod += ".s";
      }
      break;
    case Opcode::kBitfieldExtract:
    case Opcode::kBitfieldInsert: {
      const std::uint64_t raw =
          instr->opcode == Opcode::kBitfieldExtract ? instr->src2.imm_u64 : instr->src3.imm_u64;
      const BitfieldImm bf = UnpackBitfieldImm(raw);
      mod += ".s" + std::to_string(bf.src_lsb) + ".d" + std::to_string(bf.dst_lsb) + ".w" +
             std::to_string(bf.width);
      break;
    }
    case Opcode::kLoad:
    case Opcode::kStore:
    case Opcode::kMemsetZero128:
    case Opcode::kLoadAcquireReserve:
    case Opcode::kStoreReleaseConditional:
    case Opcode::kAtomicCompareExchange:
    case Opcode::kAtomicAdd:
    case Opcode::kAtomicExchange:
    case Opcode::kAtomicOr:
    case Opcode::kAtomicAnd:
    case Opcode::kAtomicXor: {
      const auto mf = static_cast<MemFlags>(instr->flags);
      if (HasMemFlag(mf, MemFlags::kBigEndian)) {
        mod += ".be";
      }
      if (HasMemFlag(mf, MemFlags::kKnownVirtualLow)) {
        mod += ".vlow";
      }
      if (HasMemFlag(mf, MemFlags::kKnownPhysicalDirect)) {
        mod += ".pdir";
      }
      if (HasMemFlag(mf, MemFlags::kVolatile)) {
        mod += ".vol";
      }
      if (HasMemFlag(mf, MemFlags::kUnaligned)) {
        mod += ".unaligned";
      }
      break;
    }
    case Opcode::kFence:
      mod += '.';
      mod += FenceKindName(static_cast<FenceKind>(instr->flags));
      break;
    case Opcode::kVecPack:
    case Opcode::kVecUnpack:
      mod += '.';
      mod += PackTypeName(static_cast<PackType>(instr->flags));
      break;
    case Opcode::kVecSplat:
    case Opcode::kVecExtract:
    case Opcode::kVecInsert:
    case Opcode::kVecAdd:
    case Opcode::kVecSub:
    case Opcode::kVecMul:
    case Opcode::kVecMulAdd:
    case Opcode::kVecNeg:
    case Opcode::kVecAbs:
    case Opcode::kVecMin:
    case Opcode::kVecMax:
    case Opcode::kVecCompareEq:
    case Opcode::kVecCompareGt:
    case Opcode::kVecCompareGe:
    case Opcode::kVecCompareCr6:
    case Opcode::kVecShiftLeft:
    case Opcode::kVecShiftRight:
    case Opcode::kVecShiftArithRight: {
      mod += '.';
      mod += VecLaneTypeName(UnpackVecLaneType(instr->flags));
      const auto af = UnpackVecArithFlags(instr->flags);
      if (HasArithFlag(af, ArithFlags::kSaturate)) {
        mod += ".sat";
      }
      if (HasArithFlag(af, ArithFlags::kRecordCr6)) {
        mod += ".cr6";
      }
      const auto sm = UnpackVecShiftMode(instr->flags);
      if (sm == VecShiftMode::kByte128) {
        mod += ".b128";
      } else if (sm == VecShiftMode::kBit128) {
        mod += ".bit128";
      }
      break;
    }
    case Opcode::kVecConvertI2F:
    case Opcode::kVecConvertF2I: {
      const auto af = UnpackVecArithFlags(instr->flags);
      if (HasArithFlag(af, ArithFlags::kUnsigned)) {
        mod += ".u";
      }
      if (HasArithFlag(af, ArithFlags::kSaturate)) {
        mod += ".sat";
      }
      const std::uint8_t shift = UnpackVecConvertShift(instr->flags);
      if (shift != 0U) {
        mod += ".sh" + std::to_string(shift);
      }
      break;
    }
    default:
      break;
  }
  return mod;
}

}  // namespace

std::string HIRModule::Dump() const {
  std::string out;
  char header[192];
  const std::string_view fn_name = Name();
  if (!fn_name.empty()) {
    std::snprintf(header, sizeof(header), "function %.*s @0x%08x (blocks=%u, values=%u",
                  static_cast<int>(fn_name.size()), fn_name.data(), guest_start_pc_, block_count_,
                  next_value_ordinal_);
  } else {
    std::snprintf(header, sizeof(header), "function @0x%08x (blocks=%u, values=%u", guest_start_pc_,
                  block_count_, next_value_ordinal_);
  }
  out += header;
  if (has_regalloc_) {
    std::snprintf(header, sizeof(header), ", spills=%u, gpr=0x%08x, vec=0x%08x", spill_slot_count_,
                  used_gpr_mask_, used_vec_mask_);
    out += header;
  }
  out += "):\n";

  for (const HIRBlock* b = block_head_; b != nullptr; b = b->next) {
    char bbuf[128];
    std::snprintf(bbuf, sizeof(bbuf), "block b%u", b->ordinal);
    out += bbuf;
    if (b->label_head != nullptr) {
      out += " [";
      for (const HIRLabel* l = b->label_head; l != nullptr; l = l->next) {
        if (l != b->label_head) {
          out += ", ";
        }
        out += FormatLabel(l);
      }
      out += ']';
    }
    if (b->is_loop_header) {
      out += " <loop>";
    }
    if (!b->reachable) {
      out += " <unreachable>";
    }
    if (b->incoming_edge_head != nullptr || b->outgoing_edge_head != nullptr) {
      out += " (preds=";
      bool first = true;
      for (const HIREdge* e = b->incoming_edge_head; e != nullptr; e = e->dst_next) {
        if (!first) {
          out += ',';
        }
        first = false;
        out += "b" + std::to_string(e->src->ordinal);
      }
      out += ", succs=";
      first = true;
      for (const HIREdge* e = b->outgoing_edge_head; e != nullptr; e = e->src_next) {
        if (!first) {
          out += ',';
        }
        first = false;
        out += "b" + std::to_string(e->dst->ordinal);
      }
      out += ')';
    }
    out += ":\n";

    for (const HIRInstr* instr = b->instr_head; instr != nullptr; instr = instr->next) {
      const auto& info = instr->Info();
      out += "  ";
      if (instr->dest != nullptr) {
        out += FormatValue(instr->dest, has_regalloc_);
        out += " = ";
      }
      out += info.name;
      out += FormatOpcodeModifiers(instr);

      bool has_op = false;
      const auto append_op = [&](OperandKind kind, const Operand& op) {
        if (kind == OperandKind::kNone) {
          return;
        }
        out += has_op ? ", " : " ";
        has_op = true;
        out += FormatOperand(kind, op, has_regalloc_);
      };
      append_op(info.src1, instr->src1);
      append_op(info.src2, instr->src2);
      append_op(info.src3, instr->src3);
      out += '\n';
    }
  }
  return out;
}

// ============================================================================
// HIRValidator
// ============================================================================

namespace {

bool IsNoReturnCall(const HIRInstr* instr) noexcept {
  return instr != nullptr && instr->Info().IsCall() &&
         HasCallFlag(static_cast<CallFlags>(instr->flags), CallFlags::kNoReturn);
}

bool IsEffectiveTerminator(const HIRInstr* instr) noexcept {
  return instr != nullptr && (instr->Info().IsTerminator() || IsNoReturnCall(instr));
}

bool VerifyInstructionTypes(const HIRInstr* instr, ValidationResult& result) {
  const auto& info = instr->Info();
  const HIRValue* dest = instr->dest;
  const HIRValue* s1 = info.src1 == OperandKind::kValue ? instr->src1.value : nullptr;
  const HIRValue* s2 = info.src2 == OperandKind::kValue ? instr->src2.value : nullptr;
  const HIRValue* s3 = info.src3 == OperandKind::kValue ? instr->src3.value : nullptr;

  auto err = [&](const std::string& msg) {
    result.AddError("Opcode '" + std::string(info.name) + "': " + msg);
    return false;
  };

  switch (instr->opcode) {
    case Opcode::kComment:
    case Opcode::kNop:
    case Opcode::kFence:
    case Opcode::kReturn:
    case Opcode::kLocalUnwindTarget:
    case Opcode::kLocalUnwindDispatch:
    case Opcode::kTrap:
    case Opcode::kDebugBreak:
    case Opcode::kBranch:
    case Opcode::kCall:
    case Opcode::kCallExtern:
      return true;
    case Opcode::kAssign:
      return dest->type == s1->type ? true : err("assign src/dest type mismatch");
    case Opcode::kCast:
      return TypeBitSize(dest->type) == TypeBitSize(s1->type) ? true
                                                              : err("cast bit size mismatch");
    case Opcode::kZeroExtend:
    case Opcode::kSignExtend:
      if (!IsIntegerType(dest->type) || !IsIntegerType(s1->type) ||
          TypeBitSize(dest->type) < TypeBitSize(s1->type)) {
        return err("extend requires integer types with dest width >= src width");
      }
      return true;
    case Opcode::kTruncate:
      if (!IsIntegerType(dest->type) || !IsIntegerType(s1->type) ||
          TypeBitSize(dest->type) > TypeBitSize(s1->type)) {
        return err("truncate requires integer types with dest width <= src width");
      }
      return true;
    case Opcode::kConvert:
      if (!IsScalarType(dest->type) || !IsScalarType(s1->type)) {
        return err("convert requires scalar source and destination");
      }
      return true;
    case Opcode::kRound:
      if (!IsFloatType(dest->type) || dest->type != s1->type) {
        return err("round requires matching float types");
      }
      return true;
    case Opcode::kByteSwap:
      if ((!IsIntegerType(dest->type) && dest->type != TypeName::kVec128) ||
          dest->type != s1->type) {
        return err("byte_swap requires matching integer or vec128 types");
      }
      return true;
    case Opcode::kAdd:
    case Opcode::kSub:
    case Opcode::kMul:
    case Opcode::kMulHi:
    case Opcode::kDiv:
    case Opcode::kAnd:
    case Opcode::kOr:
    case Opcode::kXor:
      if (!IsIntegerType(dest->type) || dest->type != s1->type || dest->type != s2->type) {
        return err("integer binary op type mismatch");
      }
      return true;
    case Opcode::kAddWithCarry:
      if (!IsIntegerType(dest->type) || dest->type != s1->type || dest->type != s2->type ||
          !IsIntegerType(s3->type)) {
        return err("add_carry operand/dest type mismatch");
      }
      return true;
    case Opcode::kNeg:
    case Opcode::kAbs:
    case Opcode::kNot:
    case Opcode::kCountLeadingZeros:
    case Opcode::kPopCount:
      if (!IsIntegerType(dest->type) || dest->type != s1->type) {
        return err("integer unary op type mismatch");
      }
      return true;
    case Opcode::kShl:
    case Opcode::kShr:
    case Opcode::kSha:
    case Opcode::kRotateLeft:
      if (!IsIntegerType(dest->type) || dest->type != s1->type || !IsIntegerType(s2->type)) {
        return err("shift/rotate operand type mismatch");
      }
      return true;
    case Opcode::kSelect:
      if (!IsIntegerType(s1->type) || dest->type != s2->type || dest->type != s3->type) {
        return err("select operand/dest type mismatch");
      }
      return true;
    case Opcode::kCompareEq:
    case Opcode::kCompareNe:
    case Opcode::kCompareSlt:
    case Opcode::kCompareSle:
    case Opcode::kCompareSgt:
    case Opcode::kCompareSge:
    case Opcode::kCompareUlt:
    case Opcode::kCompareUle:
    case Opcode::kCompareUgt:
    case Opcode::kCompareUge:
      if (dest->type != TypeName::kInt8 || !IsIntegerType(s1->type) || s1->type != s2->type) {
        return err("integer compare requires matching integer operands and i8 dest");
      }
      return true;
    case Opcode::kDidCarry:
    case Opcode::kDidSaturate:
      if (dest->type != TypeName::kInt8) {
        return err("did_carry/did_saturate must produce i8");
      }
      return true;
    case Opcode::kExtractBit:
      if (dest->type != TypeName::kInt8 || !IsIntegerType(s1->type) || !IsIntegerType(s2->type)) {
        return err("extract_bit requires integer operands and i8 dest");
      }
      return true;
    case Opcode::kSetBit:
      if (!IsIntegerType(dest->type) || dest->type != s1->type || !IsIntegerType(s2->type) ||
          !IsIntegerType(s3->type)) {
        return err("set_bit operand/dest type mismatch");
      }
      return true;
    case Opcode::kBitfieldExtract: {
      if ((dest->type != TypeName::kInt32 && dest->type != TypeName::kInt64) ||
          dest->type != s1->type) {
        return err("bf_extract requires matching i32/i64 src and dest");
      }
      if ((instr->src2.imm_u64 >> 24U) != 0ULL) {
        return err("bf_extract immediate has non-zero reserved bits");
      }
      const BitfieldImm bf = UnpackBitfieldImm(instr->src2.imm_u64);
      const std::uint32_t bits = TypeBitSize(dest->type);
      if (bf.width == 0U || bf.width > bits ||
          static_cast<std::uint32_t>(bf.src_lsb) + bf.width > bits ||
          static_cast<std::uint32_t>(bf.dst_lsb) + bf.width > bits ||
          (bf.src_lsb != 0U && bf.dst_lsb != 0U)) {
        return err("bf_extract immediate out of range or violates src_lsb==0 || dst_lsb==0");
      }
      return true;
    }
    case Opcode::kBitfieldInsert: {
      if ((dest->type != TypeName::kInt32 && dest->type != TypeName::kInt64) ||
          dest->type != s1->type || dest->type != s2->type) {
        return err("bf_insert requires matching i32/i64 dst_base, src, and dest");
      }
      if ((instr->src3.imm_u64 >> 24U) != 0ULL) {
        return err("bf_insert immediate has non-zero reserved bits");
      }
      const BitfieldImm bf = UnpackBitfieldImm(instr->src3.imm_u64);
      const std::uint32_t bits = TypeBitSize(dest->type);
      if (bf.width == 0U || bf.width > bits ||
          static_cast<std::uint32_t>(bf.src_lsb) + bf.width > bits ||
          static_cast<std::uint32_t>(bf.dst_lsb) + bf.width > bits ||
          (bf.src_lsb != 0U && bf.dst_lsb != 0U)) {
        return err("bf_insert immediate out of range or violates src_lsb==0 || dst_lsb==0");
      }
      return true;
    }
    case Opcode::kFpAdd:
    case Opcode::kFpSub:
    case Opcode::kFpMul:
    case Opcode::kFpDiv:
    case Opcode::kFpMin:
    case Opcode::kFpMax:
      if (!IsFloatType(dest->type) || dest->type != s1->type || dest->type != s2->type) {
        return err("fp binary op type mismatch");
      }
      return true;
    case Opcode::kFpMulAdd:
    case Opcode::kFpMulSub:
    case Opcode::kFpSelect:
      if (!IsFloatType(dest->type) || dest->type != s1->type || dest->type != s2->type ||
          dest->type != s3->type) {
        return err("fp ternary op type mismatch");
      }
      return true;
    case Opcode::kFpNeg:
    case Opcode::kFpAbs:
    case Opcode::kFpSqrt:
    case Opcode::kFpRecip:
    case Opcode::kFpRsqrt:
      if (!IsFloatType(dest->type) || dest->type != s1->type) {
        return err("fp unary op type mismatch");
      }
      return true;
    case Opcode::kFpCompareEq:
    case Opcode::kFpCompareLt:
    case Opcode::kFpCompareLe:
    case Opcode::kFpCompareGt:
    case Opcode::kFpCompareGe:
    case Opcode::kFpCompareUnordered:
      if (dest->type != TypeName::kInt8 || !IsFloatType(s1->type) || s1->type != s2->type) {
        return err("fp compare requires matching float operands and i8 dest");
      }
      return true;
    case Opcode::kFpIsNan:
      if (dest->type != TypeName::kInt8 || !IsFloatType(s1->type)) {
        return err("fp_is_nan requires float operand and i8 dest");
      }
      return true;
    case Opcode::kVecLoadConst:
      if (dest->type != TypeName::kVec128 || s1->type != TypeName::kVec128 || !s1->IsConstant()) {
        return err("vec_load_const requires constant v128 operand and v128 dest");
      }
      return true;
    case Opcode::kVecSplat: {
      const TypeName expected = VecLaneScalarType(UnpackVecLaneType(instr->flags));
      if (dest->type != TypeName::kVec128 ||
          (s1->type != expected && s1->type != TypeName::kVec128)) {
        return err("vec_splat requires v128 or matching lane scalar");
      }
      return true;
    }
    case Opcode::kVecExtract: {
      const auto lane = UnpackVecLaneType(instr->flags);
      if (s1->type != TypeName::kVec128 || dest->type != VecLaneScalarType(lane) ||
          instr->src2.imm_u64 >= VecLaneCount(lane)) {
        return err("vec_extract type or lane index invalid");
      }
      return true;
    }
    case Opcode::kVecInsert: {
      const auto lane = UnpackVecLaneType(instr->flags);
      if (dest->type != TypeName::kVec128 || s1->type != TypeName::kVec128 ||
          s2->type != VecLaneScalarType(lane) || instr->src3.imm_u64 >= VecLaneCount(lane)) {
        return err("vec_insert type or lane index invalid");
      }
      return true;
    }
    case Opcode::kVecCompareCr6:
      if (dest->type != TypeName::kInt8 || s1->type != TypeName::kVec128) {
        return err("vec_cmp_cr6 requires v128 operand and i8 dest");
      }
      return true;
    case Opcode::kVecSwizzle:
    case Opcode::kVecNeg:
    case Opcode::kVecAbs:
    case Opcode::kVecNot:
    case Opcode::kVecFloor:
    case Opcode::kVecCeil:
    case Opcode::kVecTrunc:
    case Opcode::kVecRound:
    case Opcode::kVecRecip:
    case Opcode::kVecRsqrt:
    case Opcode::kVecLog2:
    case Opcode::kVecExp2:
    case Opcode::kVecConvertI2F:
    case Opcode::kVecConvertF2I:
    case Opcode::kVecUnpack:
      if (dest->type != TypeName::kVec128 || s1->type != TypeName::kVec128) {
        return err("vector unary op requires v128");
      }
      return true;
    case Opcode::kVecShiftLeft:
    case Opcode::kVecShiftRight:
    case Opcode::kVecShiftArithRight:
      if (dest->type != TypeName::kVec128 || s1->type != TypeName::kVec128 ||
          (s2->type != TypeName::kVec128 && !IsIntegerType(s2->type))) {
        return err("vector shift requires v128 and v128/integer shift");
      }
      return true;
    case Opcode::kVecAdd:
    case Opcode::kVecSub:
    case Opcode::kVecMul:
    case Opcode::kVecMin:
    case Opcode::kVecMax:
    case Opcode::kVecAnd:
    case Opcode::kVecAndNot:
    case Opcode::kVecOr:
    case Opcode::kVecXor:
    case Opcode::kVecCompareEq:
    case Opcode::kVecCompareGt:
    case Opcode::kVecCompareGe:
    case Opcode::kVecDotProduct3:
    case Opcode::kVecDotProduct4:
    case Opcode::kVecPack:
      if (dest->type != TypeName::kVec128 || s1->type != TypeName::kVec128 ||
          s2->type != TypeName::kVec128) {
        return err("vector binary op requires v128");
      }
      return true;
    case Opcode::kVecPermute:
    case Opcode::kVecMulAdd:
    case Opcode::kVecSelect:
      if (dest->type != TypeName::kVec128 || s1->type != TypeName::kVec128 ||
          s2->type != TypeName::kVec128 || s3->type != TypeName::kVec128) {
        return err("vector ternary op requires v128");
      }
      return true;
    case Opcode::kLoadContext:
      return dest->type != TypeName::kVoid ? true : err("load_context dest cannot be void");
    case Opcode::kStoreContext:
      return s2->type != TypeName::kVoid ? true : err("store_context value cannot be void");
    case Opcode::kLoad:
      if ((s1->type != TypeName::kInt32 && s1->type != TypeName::kInt64) ||
          dest->type == TypeName::kVoid) {
        return err("load requires i32/i64 address and non-void dest");
      }
      return true;
    case Opcode::kStore:
      if ((s1->type != TypeName::kInt32 && s1->type != TypeName::kInt64) ||
          s2->type == TypeName::kVoid) {
        return err("store requires i32/i64 address and non-void value");
      }
      return true;
    case Opcode::kMemsetZero128:
      if (s1->type != TypeName::kInt32 && s1->type != TypeName::kInt64) {
        return err("memset_zero_128 requires i32/i64 address");
      }
      return true;
    case Opcode::kLoadAcquireReserve:
      if ((s1->type != TypeName::kInt32 && s1->type != TypeName::kInt64) ||
          (dest->type != TypeName::kInt32 && dest->type != TypeName::kInt64)) {
        return err("load_acq_reserve requires i32/i64 address and i32/i64 dest");
      }
      return true;
    case Opcode::kStoreReleaseConditional:
      if ((s1->type != TypeName::kInt32 && s1->type != TypeName::kInt64) ||
          (s2->type != TypeName::kInt32 && s2->type != TypeName::kInt64) ||
          dest->type != TypeName::kInt8) {
        return err("store_rel_cond requires i32/i64 address/value and i8 dest");
      }
      return true;
    case Opcode::kAtomicCompareExchange:
      if ((s1->type != TypeName::kInt32 && s1->type != TypeName::kInt64) ||
          (dest->type != TypeName::kInt32 && dest->type != TypeName::kInt64) ||
          dest->type != s2->type || dest->type != s3->type) {
        return err("atomic_cmpxchg requires i32/i64 address and matching i32/i64 values");
      }
      return true;
    case Opcode::kAtomicAdd:
    case Opcode::kAtomicExchange:
    case Opcode::kAtomicOr:
    case Opcode::kAtomicAnd:
    case Opcode::kAtomicXor:
      if ((s1->type != TypeName::kInt32 && s1->type != TypeName::kInt64) ||
          (dest->type != TypeName::kInt32 && dest->type != TypeName::kInt64) ||
          dest->type != s2->type) {
        return err("atomic rmw op requires i32/i64 address and matching i32/i64 value");
      }
      return true;
    case Opcode::kLoadClock:
      return dest->type == TypeName::kInt64 ? true : err("load_clock must produce i64");
    case Opcode::kBranchTrue:
    case Opcode::kBranchFalse:
      return IsIntegerType(s1->type) ? true : err("conditional branch requires integer condition");
    case Opcode::kCallIndirect:
      if (s1->type != TypeName::kInt32 && s1->type != TypeName::kInt64) {
        return err("call_indirect requires i32/i64 target");
      }
      return true;
    case Opcode::kCount:
      return err("invalid opcode kCount");
  }
  return true;
}

}  // namespace

ValidationResult HIRValidator::Validate(const HIRModule& module, const ValidationOptions& options) {
  ValidationResult result;

  std::vector<const HIRBlock*> blocks;
  std::unordered_map<const HIRBlock*, std::size_t> block_to_index;
  std::unordered_set<const HIRInstr*> live_instrs;

  // 1. Verify block list integrity.
  const HIRBlock* prev_block = nullptr;
  for (const HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
    if (b->prev != prev_block) {
      result.AddError("Block prev pointer mismatch at block b" + std::to_string(b->ordinal));
      return result;
    }
    if (!block_to_index.emplace(b, blocks.size()).second) {
      result.AddError("Cycle detected in module block list");
      return result;
    }
    blocks.push_back(b);
    prev_block = b;
  }
  if (prev_block != module.LastBlock()) {
    result.AddError("Module block_tail pointer does not match last traversed block");
  }
  if (blocks.size() != module.BlockCount()) {
    result.AddError("Module block_count mismatch");
  }
  if (blocks.empty()) {
    return result;
  }

  // 2. Verify labels, instructions, terminators, and collect live instructions.
  std::unordered_map<const HIRInstr*, std::size_t> instr_order_in_block;
  for (const HIRBlock* b : blocks) {
    const HIRLabel* prev_lbl = nullptr;
    for (const HIRLabel* l = b->label_head; l != nullptr; l = l->next) {
      if (l->prev != prev_lbl || l->block != b) {
        result.AddError("Corrupt label list in block b" + std::to_string(b->ordinal));
        break;
      }
      prev_lbl = l;
    }
    if (prev_lbl != b->label_tail) {
      result.AddError("Block label_tail mismatch in block b" + std::to_string(b->ordinal));
    }

    const HIRInstr* prev_instr = nullptr;
    std::size_t pos = 0U;
    for (const HIRInstr* instr = b->instr_head; instr != nullptr; instr = instr->next) {
      if (instr->prev != prev_instr || instr->block != b) {
        result.AddError("Corrupt instruction list in block b" + std::to_string(b->ordinal));
        break;
      }
      if (static_cast<std::size_t>(instr->opcode) >= opcode_count) {
        result.AddError("Invalid opcode in block b" + std::to_string(b->ordinal));
        prev_instr = instr;
        continue;
      }
      live_instrs.insert(instr);
      instr_order_in_block[instr] = pos++;

      const auto& info = instr->Info();
      if (info.HasDest()) {
        if (instr->dest == nullptr) {
          result.AddError("Instruction '" + std::string(info.name) + "' missing dest value");
        } else {
          if (instr->dest->def != instr) {
            result.AddError("Dest value def pointer mismatch for v" +
                            std::to_string(instr->dest->ordinal));
          }
          if (instr->dest->IsConstant()) {
            result.AddError("Instruction defines a constant value v" +
                            std::to_string(instr->dest->ordinal));
          }
          if (instr->dest->type == TypeName::kVoid) {
            result.AddError("Instruction defines void-typed value");
          }
        }
      } else if (instr->dest != nullptr) {
        result.AddError("Void instruction '" + std::string(info.name) + "' has non-null dest");
      }

      bool operands_present = true;
      auto check_op = [&](OperandKind kind, const Operand& op, const Use& use_node,
                          std::uint8_t op_idx) {
        if (kind == OperandKind::kValue) {
          if (op.value == nullptr) {
            result.AddError("Null value operand #" + std::to_string(op_idx) + " on '" +
                            std::string(info.name) + "'");
            operands_present = false;
          } else {
            if (use_node.instr != instr || use_node.operand_index != op_idx) {
              result.AddError("Use-def node mismatch on '" + std::string(info.name) + "'");
            }
          }
        } else if (kind == OperandKind::kLabel) {
          if (op.label == nullptr || op.label->block == nullptr ||
              block_to_index.find(op.label->block) == block_to_index.end()) {
            result.AddError("Branch target label unbound or outside module on '" +
                            std::string(info.name) + "'");
            operands_present = false;
          }
        }
      };

      check_op(info.src1, instr->src1, instr->src1_use, 1U);
      check_op(info.src2, instr->src2, instr->src2_use, 2U);
      check_op(info.src3, instr->src3, instr->src3_use, 3U);

      if (operands_present && (!info.HasDest() || instr->dest != nullptr)) {
        VerifyInstructionTypes(instr, result);
      }

      if (IsEffectiveTerminator(instr) && instr->next != nullptr) {
        result.AddError("Terminator '" + std::string(info.name) + "' is not last in block b" +
                        std::to_string(b->ordinal));
      }

      prev_instr = instr;
    }
    if (prev_instr != b->instr_tail) {
      result.AddError("Block instr_tail mismatch in block b" + std::to_string(b->ordinal));
    }
  }

  // 3. Build local CFG + compute reachability and immediate dominators (Cooper-Harvey-Kennedy).
  const std::size_t n = blocks.size();
  std::vector<std::vector<std::size_t>> succs(n);
  std::vector<std::vector<std::size_t>> preds(n);

  for (std::size_t bi = 0U; bi < n; ++bi) {
    const HIRBlock* b = blocks[bi];
    const HIRInstr* term = b->instr_tail;
    auto add_edge = [&](std::size_t dst) {
      succs[bi].push_back(dst);
      preds[dst].push_back(bi);
    };

    if (term != nullptr && term->opcode == Opcode::kBranch) {
      if (term->src1.label != nullptr && term->src1.label->block != nullptr) {
        auto it = block_to_index.find(term->src1.label->block);
        if (it != block_to_index.end()) {
          add_edge(it->second);
        }
      }
    } else if (term != nullptr &&
               (term->opcode == Opcode::kBranchTrue || term->opcode == Opcode::kBranchFalse)) {
      if (term->src2.label != nullptr && term->src2.label->block != nullptr) {
        auto it = block_to_index.find(term->src2.label->block);
        if (it != block_to_index.end()) {
          add_edge(it->second);
        }
      }
      if (b->next != nullptr) {
        add_edge(bi + 1U);
      } else {
        result.AddError("Conditional branch in last block b" + std::to_string(b->ordinal) +
                        " has no fallthrough block");
      }
    } else if (term != nullptr &&
               (term->opcode == Opcode::kReturn || term->opcode == Opcode::kLocalUnwindDispatch ||
                term->opcode == Opcode::kTrap || IsNoReturnCall(term))) {
      // No outgoing edges.
    } else {
      if (b->next != nullptr) {
        add_edge(bi + 1U);
      }
    }
  }

  // Iterative DFS for post-order & reachability from block 0.
  std::vector<bool> visited(n, false);
  std::vector<std::size_t> postorder;
  postorder.reserve(n);
  {
    std::vector<std::pair<std::size_t, std::size_t>> stack;
    stack.emplace_back(0U, 0U);
    visited[0U] = true;
    while (!stack.empty()) {
      auto& [u, next_child] = stack.back();
      if (next_child < succs[u].size()) {
        const std::size_t v = succs[u][next_child++];
        if (!visited[v]) {
          visited[v] = true;
          stack.emplace_back(v, 0U);
        }
      } else {
        postorder.push_back(u);
        stack.pop_back();
      }
    }
  }

  std::vector<std::size_t> rpo(postorder.rbegin(), postorder.rend());
  const auto k_unassigned = static_cast<std::size_t>(-1);
  std::vector<std::size_t> rpo_pos(n, k_unassigned);
  for (std::size_t i = 0U; i < rpo.size(); ++i) {
    rpo_pos[rpo[i]] = i;
  }

  std::vector<std::size_t> idom(n, k_unassigned);
  idom[0U] = 0U;

  auto intersect = [&](std::size_t b1, std::size_t b2) {
    while (b1 != b2) {
      while (rpo_pos[b1] > rpo_pos[b2]) {
        b1 = idom[b1];
      }
      while (rpo_pos[b2] > rpo_pos[b1]) {
        b2 = idom[b2];
      }
    }
    return b1;
  };

  bool dom_changed = true;
  while (dom_changed) {
    dom_changed = false;
    for (std::size_t i = 1U; i < rpo.size(); ++i) {
      const std::size_t b = rpo[i];
      std::size_t new_idom = k_unassigned;
      for (const std::size_t p : preds[b]) {
        if (idom[p] != k_unassigned) {
          new_idom = new_idom == k_unassigned ? p : intersect(p, new_idom);
        }
      }
      if (new_idom != k_unassigned && idom[b] != new_idom) {
        idom[b] = new_idom;
        dom_changed = true;
      }
    }
  }

  auto dominates = [&](std::size_t dom, std::size_t node) {
    if (idom[node] == k_unassigned) {
      return false;
    }
    std::size_t cur = node;
    while (cur != dom) {
      if (cur == idom[cur]) {
        return false;
      }
      cur = idom[cur];
    }
    return true;
  };

  // 4. Verify exit terminators, SSA dominance, and use-def list integrity.
  std::unordered_set<const HIRValue*> checked_values;
  for (std::size_t bi = 0U; bi < n; ++bi) {
    const HIRBlock* b = blocks[bi];
    if (options.require_exit_terminator && visited[bi] && succs[bi].empty() &&
        !IsEffectiveTerminator(b->instr_tail)) {
      result.AddError("Reachable exit block b" + std::to_string(b->ordinal) +
                      " does not end with a terminator");
    }

    for (const HIRInstr* instr = b->instr_head; instr != nullptr; instr = instr->next) {
      if (static_cast<std::size_t>(instr->opcode) >= opcode_count) {
        continue;
      }
      const auto& info = instr->Info();
      auto verify_val = [&](OperandKind kind, const Operand& op, const Use& use_node) {
        if (kind != OperandKind::kValue || op.value == nullptr) {
          return;
        }
        const HIRValue* val = op.value;

        // Verify use node is present in val's use list.
        if (checked_values.insert(val).second) {
          std::uint32_t walked = 0U;
          const Use* prev_u = nullptr;
          for (const Use* u = val->use_head; u != nullptr; u = u->next) {
            if (u->prev != prev_u) {
              result.AddError("Corrupt use-list prev pointer on v" + std::to_string(val->ordinal));
              break;
            }
            if (u->instr == nullptr || live_instrs.find(u->instr) == live_instrs.end()) {
              result.AddError("Use list of v" + std::to_string(val->ordinal) +
                              " references dead instruction");
              break;
            }
            prev_u = u;
            ++walked;
          }
          if (walked != val->use_count) {
            result.AddError("Use count mismatch on v" + std::to_string(val->ordinal));
          }
        }
        bool found_use = false;
        for (const Use* u = val->use_head; u != nullptr; u = u->next) {
          if (u == &use_node) {
            found_use = true;
            break;
          }
        }
        if (!found_use) {
          result.AddError("Operand v" + std::to_string(val->ordinal) + " missing from use list");
        }

        if (val->IsConstant()) {
          return;
        }
        if (val->def == nullptr || live_instrs.find(val->def) == live_instrs.end()) {
          result.AddError("Non-constant value v" + std::to_string(val->ordinal) +
                          " has null or dead defining instruction");
          return;
        }
        if (!visited[bi]) {
          return;
        }
        const HIRBlock* def_block = val->def->block;
        auto def_it = block_to_index.find(def_block);
        if (def_it == block_to_index.end()) {
          result.AddError("Defining block for v" + std::to_string(val->ordinal) +
                          " is not in module");
          return;
        }
        const std::size_t def_bi = def_it->second;
        if (def_bi == bi) {
          if (instr_order_in_block[val->def] >= instr_order_in_block[instr]) {
            result.AddError("SSA dominance violation: v" + std::to_string(val->ordinal) +
                            " used before definition in block b" + std::to_string(b->ordinal));
          }
        } else if (!dominates(def_bi, bi)) {
          result.AddError("SSA dominance violation: v" + std::to_string(val->ordinal) +
                          " defined in b" + std::to_string(def_block->ordinal) +
                          " does not dominate use in b" + std::to_string(b->ordinal));
        }
      };

      verify_val(info.src1, instr->src1, instr->src1_use);
      verify_val(info.src2, instr->src2, instr->src2_use);
      verify_val(info.src3, instr->src3, instr->src3_use);
    }
  }

  return result;
}

}  // namespace xello::cpu::hir
