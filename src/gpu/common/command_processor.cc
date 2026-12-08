// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/common/command_processor.h"

#include "xello/base/logging.h"
#include "xello/base/threading.h"
#include "xello/memory/dirty_tracker.h"
#include "xello/memory/heap.h"
#include "xello/memory/memory.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <system_error>

namespace xello::gpu {

namespace {

constexpr std::uint32_t wait_poll_sleep_us = 100U;
constexpr std::uint32_t wait_spin_iterations = 32U;

thread_local bool g_in_cp_pm4_reg_write = false;

struct ScopedCpPm4RegWrite {
  bool prev = false;
  ScopedCpPm4RegWrite() noexcept : prev(g_in_cp_pm4_reg_write) { g_in_cp_pm4_reg_write = true; }
  ~ScopedCpPm4RegWrite() noexcept { g_in_cp_pm4_reg_write = prev; }
  ScopedCpPm4RegWrite(const ScopedCpPm4RegWrite&) = delete;
  ScopedCpPm4RegWrite& operator=(const ScopedCpPm4RegWrite&) = delete;
};

[[nodiscard]] constexpr Endian ResolveConditionEndian(std::uint32_t addr_word) noexcept {
  const std::uint32_t raw_endian = addr_word & 0x3U;
  return (raw_endian != 0U) ? static_cast<Endian>(raw_endian) : Endian::k8in32;
}

[[nodiscard]] constexpr std::uint32_t ExtractCondExecSkipCount(
    std::span<const std::uint32_t> payload) noexcept {
  if (payload.size() == 2U) {
    return payload[1];
  }
  if (payload.size() == 3U) {
    return payload[2];
  }
  if (payload.size() >= 4U) {
    return payload[3];
  }
  return 0U;
}

bool ResolveWriteBackAddress(const xello::memory::Memory& memory, std::uint32_t guest_addr,
                             std::uint32_t* out_virtual_addr, bool* out_is_raw_physical) noexcept {
  if (!memory.IsInitialized() || guest_addr == 0U || guest_addr > 0xFFFFFFFCU) {
    return false;
  }

  if (xello::memory::Memory::IsPhysicalMirrorAddress(guest_addr)) {
    *out_virtual_addr = guest_addr;
    *out_is_raw_physical = false;
    return true;
  }

  const auto& shadow = memory.shadow_page_table();
  const auto first_entry = shadow.LoadAddress(guest_addr);
  const auto last_entry = shadow.LoadAddress(guest_addr + 3U);
  if (first_entry.IsAllocated() && first_entry.IsWritable() && !first_entry.IsGuard() &&
      last_entry.IsAllocated() && last_entry.IsWritable() && !last_entry.IsGuard()) {
    *out_virtual_addr = guest_addr;
    *out_is_raw_physical = false;
    return true;
  }

  if (guest_addr <= (static_cast<std::uint32_t>(xello::memory::physical_ram_size) - 4U)) {
    *out_virtual_addr = guest_addr;
    *out_is_raw_physical = true;
    return true;
  }

  return false;
}

[[nodiscard]] constexpr bool IsExecControlFlowOpcode(std::uint32_t opc) noexcept {
  return (opc >= 1U && opc <= 6U) || opc == 13U || opc == 14U;
}

[[nodiscard]] constexpr bool IsEndControlFlowOpcode(std::uint32_t opc) noexcept {
  return opc == 2U || opc == 4U || opc == 6U || opc == 14U;
}

// Lightweight R500 CF header check (zero dependency on gpu-ucode) to distinguish a self-contained
// relocated shader chunk loaded at start_dwords > 0 from an appended multi-packet split IM chunk.
[[nodiscard]] bool IsSelfContainedXenosShaderChunk(std::span<const std::uint32_t> dwords) noexcept {
  if (dwords.size() < 6U || (dwords.size() % 3U) != 0U) {
    return false;
  }
  const auto total_slots = static_cast<std::uint32_t>(dwords.size() / 3U);
  std::uint32_t min_clause_slot = total_slots;
  bool found_exec = false;
  bool found_end = false;
  for (std::uint32_t slot = 0U; slot < min_clause_slot; ++slot) {
    const std::uint32_t d0 = dwords[slot * 3U];
    const std::uint32_t d1 = dwords[slot * 3U + 1U];
    const std::uint32_t d2 = dwords[slot * 3U + 2U];
    const std::array<std::pair<std::uint32_t, std::uint32_t>, 2U> pair = {{
        {d0, d1 & 0xFFFFU},
        {(d1 >> 16U) | (d2 << 16U), d2 >> 16U},
    }};
    for (const auto& [w0, w1] : pair) {
      const std::uint32_t opc = (w1 >> 12U) & 0xFU;
      if (!IsExecControlFlowOpcode(opc)) {
        continue;
      }
      const std::uint32_t addr = w0 & 0xFFFU;
      const std::uint32_t count = (w0 >> 12U) & 0x7U;
      if (count > 6U || (count > 0U && (addr == 0U || addr + count > total_slots))) {
        return false;
      }
      if (addr > 0U) {
        min_clause_slot = std::min(min_clause_slot, addr);
      }
      found_exec = true;
      if (IsEndControlFlowOpcode(opc)) {
        found_end = true;
      }
    }
  }
  return found_exec && found_end;
}

// Normalizes authentic ATI Xenos R500 `VGT_DRAW_INITIATOR::prim_type` codes under
// `MajorMode::kImplicit` (`0x10..0x12` = line/triangle/quad patch), preserving
// `MajorMode::kExplicit` `k2DCopyRectListV0..V2` (`0x10..0x12`) and synthetic patch codes
// (`0x17..0x19`).
[[nodiscard]] constexpr PrimitiveType NormalizeDrawPrimitiveType(PrimitiveType prim,
                                                                 MajorMode major_mode) noexcept {
  if (major_mode == MajorMode::kImplicit) {
    switch (static_cast<std::uint32_t>(prim)) {
      case 0x10U:
        return PrimitiveType::kLinePatch;
      case 0x11U:
        return PrimitiveType::kTrianglePatch;
      case 0x12U:
        return PrimitiveType::kQuadPatch;
      default:
        break;
    }
  }
  return prim;
}

struct ParsedPassthroughResolveVFetch {
  bool valid = false;
  std::uint8_t vf_slot = 0U;
  std::uint8_t stride_dwords = 2U;
  std::int32_t offset_dwords = 0;
};

// Lightweight R500 vertex-shader inspector (zero dependency on gpu-ucode) that identifies
// pass-through screen-space resolve vertex shaders (single `vfetch_full` float32 XY -> `max oPos`)
// and returns the exact fetch constant slot, stride, and offset.
[[nodiscard]] ParsedPassthroughResolveVFetch ExtractPassthroughResolveVFetch(
    std::span<const std::uint32_t> dwords) noexcept {
  ParsedPassthroughResolveVFetch out{};
  if (dwords.size() < 6U || (dwords.size() % 3U) != 0U) {
    return out;
  }
  const auto total_slots = static_cast<std::uint32_t>(dwords.size() / 3U);
  std::uint32_t min_clause_slot = total_slots;
  bool has_vfetch = false;
  std::uint8_t vf_dst_reg = 0U;
  bool has_pos_export = false;

  for (std::uint32_t slot = 0U; slot < min_clause_slot; ++slot) {
    const std::uint32_t d0 = dwords[slot * 3U];
    const std::uint32_t d1 = dwords[slot * 3U + 1U];
    const std::uint32_t d2 = dwords[slot * 3U + 2U];
    const std::array<std::pair<std::uint32_t, std::uint32_t>, 2U> pair = {{
        {d0, d1 & 0xFFFFU},
        {(d1 >> 16U) | (d2 << 16U), d2 >> 16U},
    }};
    for (const auto& [w0, w1] : pair) {
      const std::uint32_t opc = (w1 >> 12U) & 0xFU;
      if (!IsExecControlFlowOpcode(opc)) {
        continue;
      }
      const std::uint32_t addr = w0 & 0xFFFU;
      const std::uint32_t count = (w0 >> 12U) & 0x7U;
      const std::uint32_t serialize = (w0 >> 16U) & 0xFFFU;
      if (count > 6U || (count > 0U && (addr == 0U || addr + count > total_slots))) {
        return {};
      }
      if (addr > 0U) {
        min_clause_slot = std::min(min_clause_slot, addr);
      }
      for (std::uint32_t i = 0U; i < count; ++i) {
        const std::uint32_t s = addr + i;
        const std::uint32_t sd0 = dwords[s * 3U];
        const std::uint32_t sd1 = dwords[s * 3U + 1U];
        const std::uint32_t sd2 = dwords[s * 3U + 2U];
        const bool is_fetch = ((serialize >> (i * 2U)) & 1U) != 0U;
        if (is_fetch) {
          if (has_vfetch) {
            return {};
          }
          const std::uint32_t fetch_opc = sd0 & 0x1FU;
          const bool must_be_one = ((sd0 >> 19U) & 1U) != 0U;
          const bool is_mini = (((sd1 >> 30U) & 1U) != 0U) || !must_be_one;
          if (fetch_opc != 0U || is_mini) {
            return {};
          }
          // Require float32 XY format: FMT_32_32_FLOAT (0x25), FMT_32_32_32_FLOAT (0x39), or
          // FMT_32_32_32_32_FLOAT (0x26), with identity XY destination swizzle (ch0=0, ch1=1).
          const std::uint32_t fmt = (sd1 >> 16U) & 0x3FU;
          if (fmt != 0x25U && fmt != 0x39U && fmt != 0x26U) {
            return {};
          }
          const std::uint32_t dst_swiz = sd1 & 0xFFFU;
          if ((dst_swiz & 0x7U) != 0U || ((dst_swiz >> 3U) & 0x7U) != 1U) {
            return {};
          }
          const std::uint32_t const_index = (sd0 >> 20U) & 0x1FU;
          const std::uint32_t const_index_sel = (sd0 >> 25U) & 0x3U;
          const std::uint32_t vf_slot = (const_index * 3U) + const_index_sel;
          const std::uint32_t stride = sd2 & 0xFFU;
          if (vf_slot >= 96U || stride < 2U) {
            return {};
          }
          const std::uint32_t raw_off = (sd2 >> 8U) & 0x7FFFFFU;
          const auto offset = static_cast<std::int32_t>(
              (raw_off & 0x400000U) != 0U ? (raw_off | 0xFF800000U) : raw_off);
          has_vfetch = true;
          vf_dst_reg = static_cast<std::uint8_t>((sd0 >> 12U) & 0x3FU);
          out.vf_slot = static_cast<std::uint8_t>(vf_slot);
          out.stride_dwords = static_cast<std::uint8_t>(stride);
          out.offset_dwords = offset;
        } else {
          const std::uint32_t vec_wmask = (sd0 >> 16U) & 0xFU;
          const std::uint32_t sca_wmask = (sd0 >> 20U) & 0xFU;
          if (vec_wmask == 0U && sca_wmask == 0U) {
            continue;  // Pure alu_nop
          }
          const bool export_data = ((sd0 >> 15U) & 1U) != 0U;
          const std::uint32_t vec_dest = sd0 & 0x3FU;
          const std::uint32_t vec_opc = (sd2 >> 24U) & 0x1FU;
          const bool src0_gpr = ((sd2 >> 31U) & 1U) != 0U;
          const bool src1_gpr = ((sd2 >> 30U) & 1U) != 0U;
          const std::uint32_t src0_reg = (sd2 >> 16U) & 0x3FU;
          const std::uint32_t src1_reg = (sd2 >> 8U) & 0x3FU;
          const bool src0_neg = ((sd1 >> 26U) & 1U) != 0U;
          const bool src1_neg = ((sd1 >> 25U) & 1U) != 0U;
          const std::uint32_t src0_swiz = (sd1 >> 16U) & 0xFFU;
          const std::uint32_t src1_swiz = (sd1 >> 8U) & 0xFFU;
          // Accept direct pass-through `max oPos, r_dst, r_dst` (vec_opc == 2 == kMax, no negate,
          // identity .xy swizzle). Any transforming ALU op disqualifies CPU-side rect extraction.
          if (!has_vfetch || has_pos_export || !export_data || vec_dest != 62U ||
              (vec_wmask & 0x3U) != 0x3U || vec_opc != 2U || !src0_gpr || !src1_gpr ||
              src0_reg != vf_dst_reg || src1_reg != vf_dst_reg || src0_neg || src1_neg ||
              (src0_swiz & 0xFU) != 0U || (src1_swiz & 0xFU) != 0U) {
            return {};
          }
          has_pos_export = true;
        }
      }
      if (IsEndControlFlowOpcode(opc)) {
        break;
      }
    }
  }

  out.valid = has_vfetch && has_pos_export;
  return out;
}

// Resolves PM4_SET_CONSTANT / PM4_SET_CONSTANT2 / PM4_LOAD_ALU_CONSTANT target register base &
// bank ceiling across both bank-relative indices and full 0x4xxx / 0x2xxx register indices.
[[nodiscard]] constexpr bool ResolveConstantPacketRange(std::uint32_t offset_type,
                                                        bool allow_untyped_4xxx,
                                                        std::uint32_t* out_base_reg,
                                                        std::uint32_t* out_limit_reg) noexcept {
  const std::uint32_t type_raw = (offset_type >> 16U) & 0xFFU;
  const std::uint32_t low16 = offset_type & 0xFFFFU;
  const std::uint32_t sub12 = offset_type & 0xFFFU;

  switch (static_cast<Pm4SetConstantType>(type_raw)) {
    case Pm4SetConstantType::kAlu: {
      if (allow_untyped_4xxx) {
        if (sub12 < alu_const_dword_count) {
          *out_base_reg = alu_const_base + sub12;
          *out_limit_reg = alu_const_base + alu_const_dword_count;
          return true;
        }
        if (sub12 >= 0x800U && sub12 < (0x800U + fetch_const_dword_count)) {
          *out_base_reg = fetch_const_base + (sub12 - 0x800U);
          *out_limit_reg = fetch_const_base + fetch_const_dword_count;
          return true;
        }
        if (sub12 >= 0x900U && sub12 < (0x900U + bool_const_word_count + loop_const_count)) {
          *out_base_reg = bool_const_base + (sub12 - 0x900U);
          *out_limit_reg = loop_const_base + loop_const_count;
          return true;
        }
        return false;
      }
      *out_base_reg = alu_const_base + (offset_type & 0x7FFU);
      *out_limit_reg = alu_const_base + alu_const_dword_count;
      return true;
    }
    case Pm4SetConstantType::kFetch: {
      const std::uint32_t sub = (sub12 >= 0x800U) ? (sub12 - 0x800U) : (offset_type & 0xFFU);
      if (sub >= fetch_const_dword_count) {
        return false;
      }
      *out_base_reg = fetch_const_base + sub;
      *out_limit_reg = fetch_const_base + fetch_const_dword_count;
      return true;
    }
    case Pm4SetConstantType::kBool: {
      const std::uint32_t sub = (sub12 >= 0x900U) ? (sub12 - 0x900U) : (offset_type & 0x7U);
      if (sub >= (bool_const_word_count + loop_const_count)) {
        return false;
      }
      *out_base_reg = bool_const_base + sub;
      *out_limit_reg = loop_const_base + loop_const_count;
      return true;
    }
    case Pm4SetConstantType::kLoop: {
      // Note: loop_const_base (0x4908) is NOT 32-aligned (0x4908 & 0x1F == 8), so full 0x4908+i
      // or 0x908+i indices must subtract 0x908 before applying the 32-entry mask!
      const std::uint32_t sub = (sub12 >= 0x908U) ? (sub12 - 0x908U) : (offset_type & 0x1FU);
      if (sub >= loop_const_count) {
        return false;
      }
      *out_base_reg = loop_const_base + sub;
      *out_limit_reg = loop_const_base + loop_const_count;
      return true;
    }
    case Pm4SetConstantType::kRegister: {
      *out_base_reg = (low16 >= 0x2000U && low16 < 0x3000U) ? low16 : (0x2000U + sub12);
      *out_limit_reg = static_cast<std::uint32_t>(register_file_size);
      return true;
    }
  }
  return false;
}

}  // namespace

CommandProcessor::CommandProcessor(xello::memory::Memory* memory, ICommandBackend* backend)
    : memory_(memory), backend_(backend) {
  packet_scratch_.reserve(256U);
  shader_scratch_.reserve(max_instruction_memory_dwords);
  bin_draw_scratch_.reserve(256U);
  ib_scratch_[0].reserve(default_ib_depth0_reserve_words);
  for (std::uint32_t depth = 1U; depth < max_indirect_buffer_depth; ++depth) {
    ib_scratch_[depth].reserve(default_ib_nested_reserve_words);
  }
  constexpr std::uint32_t k_scratch_base = RegIndex(Register::kScratchReg0);
  for (std::uint32_t i = 0U; i < 8U; ++i) {
    register_file_.SetWriteHook(
        k_scratch_base + i,
        [this](std::uint32_t reg_index, std::uint32_t /*old_value*/, std::uint32_t new_value) {
          if (!g_in_cp_pm4_reg_write) {
            MaybeWriteBackScratchRegister(reg_index, new_value, /*notify_backend=*/false);
          }
        });
  }
}

void CommandProcessor::WriteRegister(std::uint32_t reg_index, std::uint32_t value) {
  register_file_.Write(reg_index, value);
}

CommandProcessor::~CommandProcessor() {
  StopWorkerThread();
}

void CommandProcessor::SetBackend(ICommandBackend* backend) noexcept {
  backend_.store(backend, std::memory_order_release);
}

bool CommandProcessor::NormalizePhysicalAddress(std::uint32_t guest_or_phys_addr,
                                                std::uint32_t* out_phys_addr) noexcept {
  if (out_phys_addr == nullptr) {
    return false;
  }
  if (xello::memory::Memory::IsPhysicalMirrorAddress(guest_or_phys_addr)) {
    *out_phys_addr = xello::memory::Memory::PhysicalMirrorToPhysical(guest_or_phys_addr);
    return true;
  }
  if (guest_or_phys_addr < static_cast<std::uint32_t>(xello::memory::physical_ram_size)) {
    *out_phys_addr = guest_or_phys_addr;
    return true;
  }
  return false;
}

bool CommandProcessor::InitializeRingBuffer(std::uint32_t rb_base, std::uint32_t rb_log2_size) {
  if (rb_log2_size > max_ring_buffer_log2_size) {
    XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                    "CommandProcessor: invalid ring buffer log2 size {} (max {})", rb_log2_size,
                    max_ring_buffer_log2_size);
    return false;
  }

  std::uint32_t phys_base = 0U;
  if (!NormalizePhysicalAddress(rb_base, &phys_base)) {
    XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                    "CommandProcessor: non-physical ring buffer base 0x{:08X}", rb_base);
    return false;
  }

  const std::uint64_t size_bytes = 1ULL << (rb_log2_size + 3U);
  if (static_cast<std::uint64_t>(phys_base) + size_bytes > xello::memory::physical_ram_size) {
    XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                    "CommandProcessor: ring buffer [0x{:08X}, +{} B) exceeds 512 MiB physical RAM",
                    phys_base, size_bytes);
    return false;
  }

  const std::uint32_t size_dwords = 1U << (rb_log2_size + 1U);
  {
    std::scoped_lock lock(ring_mutex_);
    rb_base_raw_ = rb_base;
    rb_base_phys_ = phys_base;
    rb_log2_size_ = rb_log2_size;
    rb_size_dwords_ = size_dwords;
    rb_initialized_.store(true, std::memory_order_release);
    rb_generation_.fetch_add(1U, std::memory_order_acq_rel);
    read_pointer_.store(0U, std::memory_order_release);
    write_pointer_.store(0U, std::memory_order_release);
    bin_mask_.store(0xFFFFFFFFFFFFFFFFULL, std::memory_order_release);
    bin_select_.store(0xFFFFFFFFFFFFFFFFULL, std::memory_order_release);
    predication_state_.store(0U, std::memory_order_release);
    active_viz_query_id_ = 0U;
    viz_query_active_ = false;
    event_write_shd_counter_ = 0U;
    zpd_fallback_sample_count_ = 0U;
    im_loaded_end_.fill(0U);
    im_has_base_chunk_.fill(false);
    register_file_.Write(Register::kCpRbBase, phys_base);
    register_file_.Write(Register::kCpRbCntl, rb_log2_size);
    register_file_.Write(Register::kCpRbRptr, 0U);
    register_file_.Write(Register::kCpRbWptr, 0U);
    WriteBackReadPointerLocked(0U);
  }
  idle_cv_.notify_all();
  return true;
}

void CommandProcessor::EnableReadPointerWriteBack(std::uint32_t ptr,
                                                  std::uint32_t block_size_log2) {
  std::scoped_lock lock(ring_mutex_);
  rptr_writeback_ptr_ = ptr;
  rptr_writeback_block_log2_ = block_size_log2;
  WriteBackReadPointerLocked(read_pointer_.load(std::memory_order_acquire));
}

void CommandProcessor::UpdateWritePointer(std::uint32_t wptr) {
  {
    std::scoped_lock lock(ring_mutex_);
    const std::uint32_t masked_wptr =
        (rb_size_dwords_ > 0U) ? (wptr & (rb_size_dwords_ - 1U)) : wptr;
    write_pointer_.store(masked_wptr, std::memory_order_release);
  }
  ring_cv_.notify_all();
}

void CommandProcessor::StartWorkerThread() {
  std::scoped_lock lock(worker_mutex_);
  if (worker_running_) {
    return;
  }
  stop_requested_.store(false, std::memory_order_release);
  worker_running_ = true;
  worker_thread_ = xello::base::SpawnThread(xello::base::ThreadRole::kGpuCommand, "xello-gpu-cp",
                                            [this]() { WorkerThreadMain(); });
}

void CommandProcessor::StopWorkerThread() noexcept {
  std::thread thread_to_join;
  {
    std::scoped_lock lock(worker_mutex_);
    stop_requested_.store(true, std::memory_order_release);
    if (!worker_running_ && !worker_thread_.joinable()) {
      ring_cv_.notify_all();
      idle_cv_.notify_all();
      return;
    }
    thread_to_join = std::move(worker_thread_);
    worker_running_ = false;
  }
  ring_cv_.notify_all();
  idle_cv_.notify_all();

  if (thread_to_join.joinable()) {
    try {
      thread_to_join.join();
    } catch (const std::system_error& err) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "CommandProcessor: failed to join worker thread: {}", err.what());
    }
  }
}

void CommandProcessor::RequestStop() noexcept {
  stop_requested_.store(true, std::memory_order_release);
  ring_cv_.notify_all();
  idle_cv_.notify_all();
}

void CommandProcessor::ClearStopRequest() noexcept {
  stop_requested_.store(false, std::memory_order_release);
}

bool CommandProcessor::IsWorkerRunning() const noexcept {
  std::scoped_lock lock(worker_mutex_);
  return worker_running_;
}

bool CommandProcessor::WaitUntilIdle(std::uint64_t timeout_ms) {
  const bool on_worker =
      (std::this_thread::get_id() == worker_tid_.load(std::memory_order_acquire));
  std::unique_lock lock(ring_mutex_);
  return idle_cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [this, on_worker]() {
    return stop_requested_.load(std::memory_order_acquire) ||
           ((on_worker || !worker_busy_) && (read_pointer_.load(std::memory_order_acquire) ==
                                             write_pointer_.load(std::memory_order_acquire)));
  });
}

std::uint32_t CommandProcessor::ring_buffer_base() const noexcept {
  std::scoped_lock lock(ring_mutex_);
  return rb_base_raw_;
}

std::uint32_t CommandProcessor::ring_buffer_log2_size() const noexcept {
  std::scoped_lock lock(ring_mutex_);
  return rb_log2_size_;
}

std::uint32_t CommandProcessor::ring_buffer_size_dwords() const noexcept {
  std::scoped_lock lock(ring_mutex_);
  return rb_size_dwords_;
}

std::uint32_t CommandProcessor::read_pointer_writeback_ptr() const noexcept {
  std::scoped_lock lock(ring_mutex_);
  return rptr_writeback_ptr_;
}

CommandProcessorStats CommandProcessor::Stats() const noexcept {
  CommandProcessorStats snapshot{};
  snapshot.packets_processed = stats_.packets_processed.load(std::memory_order_relaxed);
  snapshot.indirect_buffers_executed =
      stats_.indirect_buffers_executed.load(std::memory_order_relaxed);
  snapshot.draws_dispatched = stats_.draws_dispatched.load(std::memory_order_relaxed);
  snapshot.resolves_dispatched = stats_.resolves_dispatched.load(std::memory_order_relaxed);
  snapshot.shaders_loaded = stats_.shaders_loaded.load(std::memory_order_relaxed);
  snapshot.swaps_executed = stats_.swaps_executed.load(std::memory_order_relaxed);
  snapshot.unknown_packets = stats_.unknown_packets.load(std::memory_order_relaxed);
  snapshot.predicated_packets_skipped =
      stats_.predicated_packets_skipped.load(std::memory_order_relaxed);
  snapshot.cond_exec_skipped = stats_.cond_exec_skipped.load(std::memory_order_relaxed);
  snapshot.bin_predicated_draws_skipped =
      stats_.bin_predicated_draws_skipped.load(std::memory_order_relaxed);
  snapshot.viz_queries_executed = stats_.viz_queries_executed.load(std::memory_order_relaxed);
  snapshot.zpd_events_written = stats_.zpd_events_written.load(std::memory_order_relaxed);
  snapshot.indirect_buffer_scratch_reallocs =
      stats_.indirect_buffer_scratch_reallocs.load(std::memory_order_relaxed);
  return snapshot;
}

void CommandProcessor::ResetStats() noexcept {
  stats_.packets_processed.store(0U, std::memory_order_relaxed);
  stats_.indirect_buffers_executed.store(0U, std::memory_order_relaxed);
  stats_.draws_dispatched.store(0U, std::memory_order_relaxed);
  stats_.resolves_dispatched.store(0U, std::memory_order_relaxed);
  stats_.shaders_loaded.store(0U, std::memory_order_relaxed);
  stats_.swaps_executed.store(0U, std::memory_order_relaxed);
  stats_.unknown_packets.store(0U, std::memory_order_relaxed);
  stats_.predicated_packets_skipped.store(0U, std::memory_order_relaxed);
  stats_.cond_exec_skipped.store(0U, std::memory_order_relaxed);
  stats_.bin_predicated_draws_skipped.store(0U, std::memory_order_relaxed);
  stats_.viz_queries_executed.store(0U, std::memory_order_relaxed);
  stats_.zpd_events_written.store(0U, std::memory_order_relaxed);
  stats_.indirect_buffer_scratch_reallocs.store(0U, std::memory_order_relaxed);
}

std::size_t CommandProcessor::IndirectBufferScratchCapacity(std::uint32_t depth) const noexcept {
  if (depth >= max_indirect_buffer_depth) {
    return 0U;
  }
  return ib_scratch_[depth].capacity();
}

const std::uint32_t* CommandProcessor::IndirectBufferScratchData(
    std::uint32_t depth) const noexcept {
  if (depth >= max_indirect_buffer_depth) {
    return nullptr;
  }
  return ib_scratch_[depth].data();
}

std::uint64_t CommandProcessor::bin_mask() const noexcept {
  return bin_mask_.load(std::memory_order_acquire);
}

std::uint64_t CommandProcessor::bin_select() const noexcept {
  return bin_select_.load(std::memory_order_acquire);
}

bool CommandProcessor::predication_active() const noexcept {
  return (predication_state_.load(std::memory_order_acquire) & k_predication_active_bit) != 0U;
}

bool CommandProcessor::predication_skip() const noexcept {
  return (predication_state_.load(std::memory_order_acquire) & k_predication_skip_bit) != 0U;
}

bool CommandProcessor::IsPredicatePassing() const noexcept {
  return (bin_mask_.load(std::memory_order_relaxed) &
          bin_select_.load(std::memory_order_relaxed)) != 0U;
}

void CommandProcessor::Reset() noexcept {
  {
    std::scoped_lock lock(ring_mutex_);
    rb_base_raw_ = 0U;
    rb_base_phys_ = 0U;
    rb_log2_size_ = 0U;
    rb_size_dwords_ = 0U;
    rb_initialized_.store(false, std::memory_order_release);
    rb_generation_.fetch_add(1U, std::memory_order_acq_rel);
    rptr_writeback_ptr_ = 0U;
    rptr_writeback_block_log2_ = 0U;
    read_pointer_.store(0U, std::memory_order_release);
    write_pointer_.store(0U, std::memory_order_release);
    bin_mask_.store(0xFFFFFFFFFFFFFFFFULL, std::memory_order_release);
    bin_select_.store(0xFFFFFFFFFFFFFFFFULL, std::memory_order_release);
    predication_state_.store(0U, std::memory_order_release);
    active_viz_query_id_ = 0U;
    viz_query_active_ = false;
    event_write_shd_counter_ = 0U;
    zpd_fallback_sample_count_ = 0U;
    im_loaded_end_.fill(0U);
    im_has_base_chunk_.fill(false);
    vs_resolve_vfetch_ = ResolveVsFetchDesc{};
    register_file_.Reset();
  }
  ResetStats();
  idle_cv_.notify_all();
}

void CommandProcessor::WorkerThreadMain() {
  worker_tid_.store(std::this_thread::get_id(), std::memory_order_release);
  for (;;) {
    {
      std::unique_lock lock(ring_mutex_);
      ring_cv_.wait(lock, [this]() {
        if (stop_requested_.load(std::memory_order_acquire)) {
          return true;
        }
        return rb_initialized_.load(std::memory_order_acquire) &&
               (read_pointer_.load(std::memory_order_acquire) !=
                write_pointer_.load(std::memory_order_acquire));
      });
      if (stop_requested_.load(std::memory_order_acquire)) {
        worker_busy_ = false;
        idle_cv_.notify_all();
        worker_tid_.store(std::thread::id{}, std::memory_order_release);
        return;
      }
      worker_busy_ = true;
    }

    const std::size_t executed = ProcessRingBufferOnce();
    if (!stop_requested_.load(std::memory_order_acquire) &&
        read_pointer_.load(std::memory_order_acquire) ==
            write_pointer_.load(std::memory_order_acquire)) {
      if (ICommandBackend* backend = backend_.load(std::memory_order_acquire); backend != nullptr) {
        backend->OnRingIdle();
      }
    }
    {
      std::scoped_lock lock(ring_mutex_);
      worker_busy_ = false;
    }
    idle_cv_.notify_all();
    if (executed == 0U && !stop_requested_.load(std::memory_order_acquire)) {
      // Partial packet waiting for guest to finish advancing wptr: avoid tight spin.
      std::unique_lock lock(ring_mutex_);
      const std::uint32_t observed_wptr = write_pointer_.load(std::memory_order_acquire);
      ring_cv_.wait_for(lock, std::chrono::microseconds(wait_poll_sleep_us),
                        [this, observed_wptr]() {
                          return stop_requested_.load(std::memory_order_acquire) ||
                                 write_pointer_.load(std::memory_order_acquire) != observed_wptr;
                        });
    }
  }
}

bool CommandProcessor::ReadPhysicalWord(std::uint32_t phys_addr, Endian endian,
                                        std::uint32_t* out_value) const noexcept {
  if (memory_ == nullptr || !memory_->IsInitialized() || out_value == nullptr ||
      phys_addr > (static_cast<std::uint32_t>(xello::memory::physical_ram_size) - 4U)) {
    return false;
  }

  std::uint8_t* ptr = memory_->TranslatePhysical(phys_addr);
  std::uint32_t raw = 0U;
  if ((phys_addr & 3U) == 0U) {
    // Atomic acquire load for 4-byte-aligned words avoids C++ data races with concurrent guest
    // stores (e.g., PM4_WAIT_REG_MEM polling a guest fence word).
    auto* aligned_ptr = reinterpret_cast<std::uint32_t*>(ptr);
    raw = std::atomic_ref<std::uint32_t>(*aligned_ptr).load(std::memory_order_acquire);
  } else {
    std::memcpy(&raw, ptr, sizeof(raw));
  }
  *out_value = GpuEndianSwap32(raw, endian);
  return true;
}

bool CommandProcessor::WritePhysicalWord(std::uint32_t phys_addr, std::uint32_t value,
                                         Endian endian) noexcept {
  if (memory_ == nullptr || !memory_->IsInitialized() ||
      phys_addr > (static_cast<std::uint32_t>(xello::memory::physical_ram_size) - 4U)) {
    return false;
  }

  const std::uint32_t encoded = GpuEndianSwap32(value, endian);
  std::uint8_t* ptr = memory_->TranslatePhysical(phys_addr);
  if ((phys_addr & 3U) == 0U) {
    auto* aligned_ptr = reinterpret_cast<std::uint32_t*>(ptr);
    std::atomic_ref<std::uint32_t>(*aligned_ptr).store(encoded, std::memory_order_release);
  } else {
    std::memcpy(ptr, &encoded, sizeof(encoded));
  }
  memory_->dirty_tracker().MarkRangeDirty(phys_addr, sizeof(encoded));
  return true;
}

void CommandProcessor::WriteBackReadPointer(std::uint32_t rptr) noexcept {
  std::scoped_lock lock(ring_mutex_);
  WriteBackReadPointerLocked(rptr);
}

void CommandProcessor::WriteBackReadPointerLocked(std::uint32_t rptr) noexcept {
  const std::uint32_t wb_ptr = rptr_writeback_ptr_;
  if (memory_ == nullptr || wb_ptr == 0U) {
    return;
  }

  std::uint32_t resolved_addr = 0U;
  bool is_raw_physical = false;
  if (!ResolveWriteBackAddress(*memory_, wb_ptr, &resolved_addr, &is_raw_physical)) {
    return;
  }

  if (is_raw_physical) {
    (void)WritePhysicalWord(resolved_addr, rptr, Endian::k8in32);
  } else {
    memory_->Write<std::uint32_t>(resolved_addr, rptr);
  }
}

void CommandProcessor::MaybeWriteBackScratchRegister(std::uint32_t reg_index, std::uint32_t value,
                                                     bool notify_backend) noexcept {
  constexpr std::uint32_t k_scratch_base = RegIndex(Register::kScratchReg0);
  if (reg_index < k_scratch_base || reg_index >= k_scratch_base + 8U) {
    return;
  }
  const std::uint32_t idx = reg_index - k_scratch_base;
  const std::uint32_t umsk = register_file_.Read(Register::kScratchUmsk);
  if ((umsk & (1U << idx)) == 0U) {
    return;
  }
  const std::uint32_t scratch_addr_raw = register_file_.Read(Register::kScratchAddr);
  if (scratch_addr_raw == 0U) {
    return;
  }
  std::uint32_t phys_base = 0U;
  if (!NormalizePhysicalAddress(scratch_addr_raw & ~0x3U, &phys_base)) {
    return;
  }
  const auto endian = static_cast<Endian>((umsk >> 16U) & 0x3U);
  const std::uint32_t target_phys = phys_base + (idx * 4U);
  if (notify_backend) {
    if (ICommandBackend* backend = backend_.load(std::memory_order_acquire); backend != nullptr) {
      backend->OnMemoryWrite(target_phys, value, false, endian);
    }
  }
  if (WritePhysicalWord(target_phys, value, endian)) {
    ring_cv_.notify_all();
  }
}

std::size_t CommandProcessor::ProcessRingBufferOnce() {
  std::uint32_t rb_base_phys = 0U;
  std::uint32_t rb_size_dwords = 0U;
  bool rb_ready = false;
  std::uint64_t observed_gen = 0U;
  {
    std::scoped_lock lock(ring_mutex_);
    rb_base_phys = rb_base_phys_;
    rb_size_dwords = rb_size_dwords_;
    rb_ready = rb_initialized_.load(std::memory_order_acquire);
    observed_gen = rb_generation_.load(std::memory_order_acquire);
  }

  if (!rb_ready || rb_size_dwords == 0U || memory_ == nullptr || !memory_->IsInitialized()) {
    return 0U;
  }

  auto try_advance_read_pointer = [this, observed_gen](std::uint32_t next_rptr) -> bool {
    std::scoped_lock lock(ring_mutex_);
    if (!rb_initialized_.load(std::memory_order_acquire) ||
        rb_generation_.load(std::memory_order_acquire) != observed_gen) {
      return false;
    }
    register_file_.Write(Register::kCpRbRptr, next_rptr);
    WriteBackReadPointerLocked(next_rptr);
    read_pointer_.store(next_rptr, std::memory_order_release);
    return true;
  };

  const std::uint32_t mask = rb_size_dwords - 1U;
  std::size_t packets_in_batch = 0U;

  while (!stop_requested_.load(std::memory_order_acquire)) {
    if (!rb_initialized_.load(std::memory_order_acquire) ||
        rb_generation_.load(std::memory_order_acquire) != observed_gen) {
      break;
    }
    const std::uint32_t rptr = read_pointer_.load(std::memory_order_acquire) & mask;
    const std::uint32_t wptr = write_pointer_.load(std::memory_order_acquire) & mask;
    if (rptr == wptr) {
      break;
    }

    const std::uint32_t available = (wptr - rptr) & mask;
    std::uint32_t header = 0U;
    if (!ReadPhysicalWord(rb_base_phys + (rptr * 4U), Endian::k8in32, &header)) {
      break;
    }

    const Pm4PacketType packet_type = Pm4GetPacketType(header);
    std::uint32_t payload_words = 0U;
    if (packet_type == Pm4PacketType::kType2) {
      payload_words = 0U;
    } else if (packet_type == Pm4PacketType::kType0) {
      payload_words = Pm4GetType0Count(header);
    } else if (packet_type == Pm4PacketType::kType3) {
      payload_words = Pm4GetType3Count(header);
    } else {
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "CommandProcessor: unexpected PM4 Type-1 word 0x{:08X} at rptr {}", header,
                     rptr);
      stats_.unknown_packets.fetch_add(1U, std::memory_order_relaxed);
      const std::uint32_t next_rptr = (rptr + 1U) & mask;
      if (!try_advance_read_pointer(next_rptr)) {
        break;
      }
      continue;
    }

    const std::uint32_t total_words = 1U + payload_words;
    if (total_words >= rb_size_dwords) {
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "CommandProcessor: packet header 0x{:08X} length {} exceeds ring size {}",
                     header, total_words, rb_size_dwords);
      stats_.unknown_packets.fetch_add(1U, std::memory_order_relaxed);
      const std::uint32_t next_rptr = (rptr + 1U) & mask;
      if (!try_advance_read_pointer(next_rptr)) {
        break;
      }
      continue;
    }

    if (available < total_words) {
      // Wait for guest CPU to finish advancing wptr across the complete packet.
      break;
    }

    packet_scratch_.resize(payload_words);
    for (std::uint32_t i = 0U; i < payload_words; ++i) {
      const std::uint32_t word_idx = (rptr + 1U + i) & mask;
      std::uint32_t word = 0U;
      (void)ReadPhysicalWord(rb_base_phys + (word_idx * 4U), Endian::k8in32, &word);
      packet_scratch_[i] = word;
    }

    const std::uint32_t skip_words = ExecutePacket(
        header, std::span<const std::uint32_t>(packet_scratch_.data(), payload_words), 0U);

    const std::uint32_t remaining_after_packet = available - total_words;
    std::uint32_t clamped_skip = skip_words;
    if (clamped_skip > remaining_after_packet) {
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "CommandProcessor: PM4_COND_EXEC skip {} exceeds remaining ring dwords {} "
                     "(clamping)",
                     skip_words, remaining_after_packet);
      clamped_skip = remaining_after_packet;
    }

    const std::uint32_t next_rptr = (rptr + total_words + clamped_skip) & mask;
    if (!try_advance_read_pointer(next_rptr)) {
      break;
    }
    ++packets_in_batch;
  }

  if (read_pointer_.load(std::memory_order_acquire) ==
      write_pointer_.load(std::memory_order_acquire)) {
    idle_cv_.notify_all();
  }
  return packets_in_batch;
}

bool CommandProcessor::ExecuteIndirectBuffer(std::uint32_t ib_addr, std::uint32_t ib_size_words) {
  return ExecuteIndirectBufferInternal(ib_addr, ib_size_words, 0U);
}

bool CommandProcessor::ExecuteIndirectBufferInternal(std::uint32_t ib_addr,
                                                     std::uint32_t ib_size_words,
                                                     std::uint32_t depth) {
  if (ib_size_words == 0U) {
    return true;
  }
  if (depth >= max_indirect_buffer_depth) {
    XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                    "CommandProcessor: PM4_INDIRECT_BUFFER exceeded max nesting depth {} at "
                    "0x{:08X}",
                    max_indirect_buffer_depth, ib_addr);
    return false;
  }
  if (memory_ == nullptr || !memory_->IsInitialized()) {
    return false;
  }

  std::uint32_t phys_base = 0U;
  if (!NormalizePhysicalAddress(ib_addr & ~0x3U, &phys_base)) {
    XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                    "CommandProcessor: invalid PM4_INDIRECT_BUFFER address 0x{:08X}", ib_addr);
    return false;
  }

  const std::uint64_t byte_size = static_cast<std::uint64_t>(ib_size_words) * 4ULL;
  if (static_cast<std::uint64_t>(phys_base) + byte_size > xello::memory::physical_ram_size) {
    XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                    "CommandProcessor: PM4_INDIRECT_BUFFER [0x{:08X}, +{} B) exceeds 512 MiB RAM",
                    phys_base, byte_size);
    return false;
  }

  stats_.indirect_buffers_executed.fetch_add(1U, std::memory_order_relaxed);

  std::vector<std::uint32_t>& words = ib_scratch_[depth];
  if (ib_size_words > words.capacity()) {
    words.reserve(std::bit_ceil(static_cast<std::size_t>(ib_size_words)));
    stats_.indirect_buffer_scratch_reallocs.fetch_add(1U, std::memory_order_relaxed);
  }
  words.resize(ib_size_words);
  const auto* src_words =
      reinterpret_cast<const std::uint32_t*>(memory_->TranslatePhysical(phys_base));
  for (std::uint32_t i = 0U; i < ib_size_words; ++i) {
    const std::uint32_t raw = __atomic_load_n(&src_words[i], __ATOMIC_ACQUIRE);
    words[i] = std::byteswap(raw);
  }

  std::uint32_t cursor = 0U;
  while (cursor < ib_size_words && !stop_requested_.load(std::memory_order_acquire)) {
    const std::uint32_t header = words[cursor];
    const Pm4PacketType packet_type = Pm4GetPacketType(header);
    std::uint32_t payload_words = 0U;
    if (packet_type == Pm4PacketType::kType2) {
      payload_words = 0U;
    } else if (packet_type == Pm4PacketType::kType0) {
      payload_words = Pm4GetType0Count(header);
    } else if (packet_type == Pm4PacketType::kType3) {
      payload_words = Pm4GetType3Count(header);
    } else {
      stats_.unknown_packets.fetch_add(1U, std::memory_order_relaxed);
      ++cursor;
      continue;
    }

    const std::uint32_t total_words = 1U + payload_words;
    if (cursor + total_words > ib_size_words) {
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "CommandProcessor: truncated packet 0x{:08X} in IB 0x{:08X} (need {}, left "
                     "{})",
                     header, ib_addr, total_words, ib_size_words - cursor);
      stats_.unknown_packets.fetch_add(1U, std::memory_order_relaxed);
      break;
    }

    const auto payload = std::span<const std::uint32_t>(words.data() + cursor + 1U, payload_words);
    const std::uint32_t skip_words = ExecutePacket(header, payload, depth + 1U);
    const std::uint32_t remaining_after_packet = ib_size_words - (cursor + total_words);
    std::uint32_t clamped_skip = skip_words;
    if (clamped_skip > remaining_after_packet) {
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "CommandProcessor: PM4_COND_EXEC skip {} exceeds remaining IB dwords {} at "
                     "0x{:08X} (clamping)",
                     skip_words, remaining_after_packet, ib_addr);
      clamped_skip = remaining_after_packet;
    }
    cursor += total_words + clamped_skip;
  }
  return true;
}

std::uint32_t CommandProcessor::ExecutePacket(std::uint32_t header,
                                              std::span<const std::uint32_t> payload,
                                              std::uint32_t depth) {
  stats_.packets_processed.fetch_add(1U, std::memory_order_relaxed);

  switch (Pm4GetPacketType(header)) {
    case Pm4PacketType::kType0:
      ExecutePacketType0(header, payload);
      return 0U;
    case Pm4PacketType::kType2:
      return 0U;
    case Pm4PacketType::kType3:
      return ExecutePacketType3(header, payload, depth);
    case Pm4PacketType::kType1:
      return 0U;
  }
  return 0U;
}

void CommandProcessor::ExecutePacketType0(std::uint32_t header,
                                          std::span<const std::uint32_t> payload) {
  const std::uint32_t base_index = Pm4GetType0BaseIndex(header);
  const bool one_reg_write = Pm4GetType0OneRegWrite(header);
  {
    const ScopedCpPm4RegWrite guard;
    register_file_.WriteRange(base_index, payload, one_reg_write);
  }
  for (std::size_t i = 0U; i < payload.size(); ++i) {
    const std::uint32_t target =
        one_reg_write ? base_index : (base_index + static_cast<std::uint32_t>(i));
    if (target >= register_file_size) {
      break;
    }
    MaybeWriteBackScratchRegister(target, payload[i], /*notify_backend=*/true);
  }
}

std::uint32_t CommandProcessor::ExecutePacketType3(std::uint32_t header,
                                                   std::span<const std::uint32_t> payload,
                                                   std::uint32_t depth) {
  const Pm4Opcode opcode = Pm4GetType3Opcode(header);
  const bool predicate = Pm4GetType3Predicate(header);
  if (predicate && !IsPredicatePassing()) {
    stats_.predicated_packets_skipped.fetch_add(1U, std::memory_order_relaxed);
    if (opcode == Pm4Opcode::kDrawIndx || opcode == Pm4Opcode::kDrawIndx2 ||
        opcode == Pm4Opcode::kDrawIndxBin || opcode == Pm4Opcode::kDrawIndx2Bin) {
      stats_.bin_predicated_draws_skipped.fetch_add(1U, std::memory_order_relaxed);
    } else if (opcode == Pm4Opcode::kCondExec) {
      stats_.cond_exec_skipped.fetch_add(1U, std::memory_order_relaxed);
    }
    if (opcode == Pm4Opcode::kCondExec) {
      return ExtractCondExecSkipCount(payload);
    }
    return 0U;
  }

  switch (opcode) {
    case Pm4Opcode::kNop:
    case Pm4Opcode::kMeInit:
    case Pm4Opcode::kContextUpdate:
    case Pm4Opcode::kSetProtectedMode:
      break;

    case Pm4Opcode::kSetPredication:
      ExecuteSetPredication(payload);
      break;

    case Pm4Opcode::kVizQuery:
      ExecuteVizQuery(payload);
      break;

    case Pm4Opcode::kCondExec:
      return ExecuteCondExec(payload);

    case Pm4Opcode::kWaitForIdle: {
      if (ICommandBackend* backend = backend_.load(std::memory_order_acquire); backend != nullptr) {
        backend->OnFlushPendingWork();
      }
      break;
    }

    case Pm4Opcode::kInterrupt: {
      if (!payload.empty()) {
        if (ICommandBackend* backend = backend_.load(std::memory_order_acquire);
            backend != nullptr) {
          backend->OnInterrupt(payload[0]);
        }
      }
      break;
    }

    case Pm4Opcode::kInvalidateState: {
      if (!payload.empty()) {
        register_file_.MarkAllDirty();
        if (ICommandBackend* backend = backend_.load(std::memory_order_acquire);
            backend != nullptr) {
          backend->OnInvalidateState(payload[0]);
        }
      }
      break;
    }

    case Pm4Opcode::kIndirectBuffer:
    case Pm4Opcode::kIndirectBufferPfd: {
      if (payload.size() >= 2U) {
        const std::uint32_t ib_addr = payload[0];
        const std::uint32_t ib_size = payload[1] & 0x000FFFFFU;
        (void)ExecuteIndirectBufferInternal(ib_addr, ib_size, depth);
      }
      break;
    }

    case Pm4Opcode::kSetConstant:
      ExecuteSetConstant(payload);
      break;

    case Pm4Opcode::kSetConstant2:
    case Pm4Opcode::kSetShaderConstants:
      ExecuteSetConstant2(payload);
      break;

    case Pm4Opcode::kLoadAluConstant:
      ExecuteLoadAluConstant(payload);
      break;

    case Pm4Opcode::kRegRmw:
      ExecuteRegRmw(payload);
      break;

    case Pm4Opcode::kCondWrite:
      ExecuteCondWrite(payload);
      break;

    case Pm4Opcode::kWaitRegMem:
      ExecuteWaitRegMem(payload);
      break;

    case Pm4Opcode::kMemWrite:
      ExecuteMemWrite(payload);
      break;

    case Pm4Opcode::kRegToMem:
      ExecuteRegToMem(payload);
      break;

    case Pm4Opcode::kEventWrite:
    case Pm4Opcode::kEventWriteCfl:
      ExecuteEventWrite(payload);
      break;

    case Pm4Opcode::kEventWriteShd:
      ExecuteEventWriteShd(payload);
      break;

    case Pm4Opcode::kEventWriteExt:
      ExecuteEventWriteExt(payload);
      break;

    case Pm4Opcode::kEventWriteZpd:
      ExecuteEventWriteZpd(payload);
      break;

    case Pm4Opcode::kImLoad:
      ExecuteImLoad(payload);
      break;

    case Pm4Opcode::kImLoadImmediate:
      ExecuteImLoadImmediate(payload);
      break;

    case Pm4Opcode::kDrawIndx:
      ExecuteDrawIndx(payload, predicate);
      break;

    case Pm4Opcode::kDrawIndx2:
      ExecuteDrawIndx2(payload, predicate);
      break;

    case Pm4Opcode::kDrawIndxBin:
      ExecuteDrawIndxBin(payload, predicate);
      break;

    case Pm4Opcode::kDrawIndx2Bin:
      ExecuteDrawIndx2Bin(payload, predicate);
      break;

    case Pm4Opcode::kSetBinMask:
      if (payload.size() >= 2U) {
        // Xenos PM4_SET_BIN_MASK (0x50): word 0 = LO, word 1 = HI (matches DRAW_INDX_BIN &
        // SET_BIN_MASK_LO/HI).
        const std::uint64_t val = static_cast<std::uint64_t>(payload[0]) |
                                  (static_cast<std::uint64_t>(payload[1]) << 32U);
        bin_mask_.store(val, std::memory_order_release);
      }
      break;

    case Pm4Opcode::kSetBinSelect:
      if (payload.size() >= 2U) {
        // Xenos PM4_SET_BIN_SELECT (0x51): word 0 = LO, word 1 = HI.
        const std::uint64_t val = static_cast<std::uint64_t>(payload[0]) |
                                  (static_cast<std::uint64_t>(payload[1]) << 32U);
        bin_select_.store(val, std::memory_order_release);
      }
      break;

    case Pm4Opcode::kSetBinMaskLo:
      if (!payload.empty()) {
        const std::uint64_t cur = bin_mask_.load(std::memory_order_relaxed);
        bin_mask_.store((cur & 0xFFFFFFFF00000000ULL) | static_cast<std::uint64_t>(payload[0]),
                        std::memory_order_release);
      }
      break;

    case Pm4Opcode::kSetBinMaskHi:
      if (!payload.empty()) {
        const std::uint64_t cur = bin_mask_.load(std::memory_order_relaxed);
        bin_mask_.store(
            (cur & 0x00000000FFFFFFFFULL) | (static_cast<std::uint64_t>(payload[0]) << 32U),
            std::memory_order_release);
      }
      break;

    case Pm4Opcode::kSetBinSelectLo:
      if (!payload.empty()) {
        const std::uint64_t cur = bin_select_.load(std::memory_order_relaxed);
        bin_select_.store((cur & 0xFFFFFFFF00000000ULL) | static_cast<std::uint64_t>(payload[0]),
                          std::memory_order_release);
      }
      break;

    case Pm4Opcode::kSetBinSelectHi:
      if (!payload.empty()) {
        const std::uint64_t cur = bin_select_.load(std::memory_order_relaxed);
        bin_select_.store(
            (cur & 0x00000000FFFFFFFFULL) | (static_cast<std::uint64_t>(payload[0]) << 32U),
            std::memory_order_release);
      }
      break;

    case Pm4Opcode::kXeSwap:
      ExecuteXeSwap(payload);
      break;

    default:
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "CommandProcessor: unhandled PM4 Type-3 opcode 0x{:02X} (count={})",
                     static_cast<std::uint32_t>(opcode), payload.size());
      stats_.unknown_packets.fetch_add(1U, std::memory_order_relaxed);
      break;
  }
  return 0U;
}

void CommandProcessor::ExecuteSetPredication(std::span<const std::uint32_t> payload) {
  if (payload.empty()) {
    return;
  }
  auto clear_predication = [this]() noexcept {
    predication_state_.store(0U, std::memory_order_release);
  };
  if (payload.size() == 1U) {
    if (payload[0] == 0U) {
      clear_predication();
    }
    return;
  }

  const std::uint32_t addr_word = payload[0];
  const std::uint32_t control = payload[1];
  const Pm4PredicationOp op = Pm4GetPredicationOp(control);
  const bool continue_pred = Pm4GetPredicationContinue(control);

  if (op == Pm4PredicationOp::kClear || (addr_word == 0U && !continue_pred)) {
    clear_predication();
    return;
  }

  const Endian endian = ResolveConditionEndian(addr_word);
  std::uint32_t phys_addr = 0U;
  std::uint32_t query_word = 0U;
  if (!NormalizePhysicalAddress(addr_word & ~0x3U, &phys_addr)) {
    XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                   "CommandProcessor: PM4_SET_PREDICATION invalid memory address 0x{:08X}",
                   addr_word);
    clear_predication();
    return;
  }
  if (ICommandBackend* backend = backend_.load(std::memory_order_acquire); backend != nullptr) {
    backend->OnFlushPendingWork();
  }
  if (!ReadPhysicalWord(phys_addr, endian, &query_word)) {
    XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                   "CommandProcessor: PM4_SET_PREDICATION invalid memory address 0x{:08X}",
                   addr_word);
    clear_predication();
    return;
  }

  bool visible = (query_word != 0U) && (query_word != pm4_viz_query_done_bit) &&
                 (query_word != pm4_zpd_sentinel) &&
                 (std::byteswap(query_word) != pm4_zpd_sentinel);
  if (!visible && op == Pm4PredicationOp::kZPass && query_word == 0U &&
      phys_addr <= (static_cast<std::uint32_t>(xello::memory::physical_ram_size) - 24U)) {
    std::uint32_t zpass_a = 0U;
    std::uint32_t zpass_b = 0U;
    if (ReadPhysicalWord(phys_addr + 16U, Endian::kNone, &zpass_a) &&
        ReadPhysicalWord(phys_addr + 20U, Endian::kNone, &zpass_b)) {
      const bool still_sentinel = (std::byteswap(zpass_a) == pm4_zpd_sentinel) &&
                                  (std::byteswap(zpass_b) == pm4_zpd_sentinel);
      if (!still_sentinel) {
        visible = (zpass_a != 0U) || (zpass_b != 0U);
      }
    }
  }
  const bool draw_visible = Pm4GetPredicationDrawVisible(control);
  const bool skip = draw_visible ? !visible : visible;

  const std::uint8_t prev = predication_state_.load(std::memory_order_relaxed);
  const bool prev_active = (prev & k_predication_active_bit) != 0U;
  const bool prev_skip = (prev & k_predication_skip_bit) != 0U;
  const bool next_skip = (continue_pred && prev_active) ? (prev_skip && skip) : skip;
  const auto next_state = static_cast<std::uint8_t>(k_predication_active_bit |
                                                    (next_skip ? k_predication_skip_bit : 0U));
  predication_state_.store(next_state, std::memory_order_release);
}

void CommandProcessor::ExecuteVizQuery(std::span<const std::uint32_t> payload) {
  if (payload.empty()) {
    return;
  }

  const std::uint32_t word0 = payload[0];
  const std::uint32_t query_id = Pm4GetVizQueryId(word0);
  const bool is_end = Pm4GetVizQueryEnd(word0);

  const std::uint32_t raw_addr = (payload.size() >= 2U && payload[1] != 0U)
                                     ? payload[1]
                                     : register_file_.rb_sample_count_addr();
  const Endian endian = ResolveConditionEndian(raw_addr);
  const std::uint32_t guest_addr = raw_addr & ~0x3U;

  std::uint32_t phys_addr = 0U;
  const bool has_valid_addr =
      (guest_addr != 0U) && NormalizePhysicalAddress(guest_addr, &phys_addr) &&
      (phys_addr <= (static_cast<std::uint32_t>(xello::memory::physical_ram_size) - 4U));

  {
    std::scoped_lock lock(ring_mutex_);
    active_viz_query_id_ = query_id;
    viz_query_active_ = !is_end;
  }
  stats_.viz_queries_executed.fetch_add(1U, std::memory_order_relaxed);

  const VizQueryInfo info{
      .query_id = query_id,
      .is_end = is_end,
      .raw_word0 = word0,
      .guest_addr = guest_addr,
      .endian = endian,
      .default_sample_count = 1U,
  };

  std::uint32_t before_word = 0U;
  const bool have_before =
      is_end && has_valid_addr && ReadPhysicalWord(phys_addr, endian, &before_word);

  if (ICommandBackend* backend = backend_.load(std::memory_order_acquire); backend != nullptr) {
    backend->OnVizQuery(info);
  }

  if (is_end && has_valid_addr) {
    std::uint32_t after_word = 0U;
    const bool have_after = ReadPhysicalWord(phys_addr, endian, &after_word);
    const bool backend_wrote = have_before && have_after && (after_word != before_word);
    if (!backend_wrote) {
      const std::uint32_t fallback_result = pm4_viz_query_done_bit | info.default_sample_count;
      (void)WritePhysicalWord(phys_addr, fallback_result, endian);
    }
  }
}

std::uint32_t CommandProcessor::ExecuteCondExec(std::span<const std::uint32_t> payload) {
  if (payload.size() < 2U) {
    return 0U;
  }

  const std::uint32_t addr_word = payload[0];
  std::uint32_t mask = 0xFFFFFFFFU;
  const std::uint32_t skip_count = ExtractCondExecSkipCount(payload);
  // 3-word synthetic form encodes [addr, mask, skip_count]. The authentic 4-word Xenos/a2xx form
  // encodes [bool_addr, update_addr, command_id, exec_count], where payload[2] is the command ID
  // (e.g., 1 = conditional execute on *bool_addr != 0), NOT a bitmask on *bool_addr.
  if (payload.size() == 3U) {
    mask = payload[1];
  }

  const Endian endian = ResolveConditionEndian(addr_word);
  std::uint32_t phys_addr = 0U;
  if (!NormalizePhysicalAddress(addr_word & ~0x3U, &phys_addr)) {
    XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                   "CommandProcessor: PM4_COND_EXEC invalid condition address 0x{:08X}", addr_word);
    return 0U;
  }

  if (ICommandBackend* backend = backend_.load(std::memory_order_acquire); backend != nullptr) {
    backend->OnFlushPendingWork();
  }
  std::uint32_t cond_value = 0U;
  if (!ReadPhysicalWord(phys_addr, endian, &cond_value)) {
    XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                   "CommandProcessor: PM4_COND_EXEC failed reading condition word at 0x{:08X}",
                   phys_addr);
    return 0U;
  }

  if ((cond_value & mask) != 0U) {
    return 0U;
  }

  stats_.cond_exec_skipped.fetch_add(1U, std::memory_order_relaxed);
  return skip_count;
}

void CommandProcessor::ExecuteSetConstant(std::span<const std::uint32_t> payload) {
  if (payload.size() < 2U) {
    return;
  }
  const std::uint32_t offset_type = payload[0];
  std::uint32_t base_reg = 0U;
  std::uint32_t limit_reg = 0U;
  if (!ResolveConstantPacketRange(offset_type, /*allow_untyped_4xxx=*/false, &base_reg,
                                  &limit_reg)) {
    XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                   "CommandProcessor: invalid PM4_SET_CONSTANT offset_type 0x{:08X}", offset_type);
    return;
  }
  if (base_reg >= limit_reg) {
    return;
  }
  const auto max_count = static_cast<std::size_t>(limit_reg - base_reg);
  const auto values = payload.subspan(1U, std::min(payload.size() - 1U, max_count));
  const bool is_register_bank = (static_cast<Pm4SetConstantType>((offset_type >> 16U) & 0xFFU) ==
                                 Pm4SetConstantType::kRegister);
  if (is_register_bank) {
    const ScopedCpPm4RegWrite guard;
    register_file_.WriteRange(base_reg, values, false);
    for (std::size_t i = 0U; i < values.size(); ++i) {
      MaybeWriteBackScratchRegister(base_reg + static_cast<std::uint32_t>(i), values[i],
                                    /*notify_backend=*/true);
    }
  } else {
    register_file_.WriteRange(base_reg, values, false);
  }
}

void CommandProcessor::ExecuteSetConstant2(std::span<const std::uint32_t> payload) {
  if (payload.size() < 2U) {
    return;
  }
  const std::uint32_t offset_type = payload[0];
  std::uint32_t base_reg = offset_type & 0xFFFFU;
  auto limit_reg = static_cast<std::uint32_t>(register_file_size);
  if (((offset_type >> 16U) & 0xFFU) != 0U) {
    if (!ResolveConstantPacketRange(offset_type, /*allow_untyped_4xxx=*/false, &base_reg,
                                    &limit_reg)) {
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "CommandProcessor: invalid PM4_SET_CONSTANT2 offset_type 0x{:08X}",
                     offset_type);
      return;
    }
  }
  if (base_reg >= limit_reg) {
    return;
  }
  const auto max_count = static_cast<std::size_t>(limit_reg - base_reg);
  const auto values = payload.subspan(1U, std::min(payload.size() - 1U, max_count));
  {
    const ScopedCpPm4RegWrite guard;
    register_file_.WriteRange(base_reg, values, false);
  }
  for (std::size_t i = 0U; i < values.size(); ++i) {
    const std::uint32_t target = base_reg + static_cast<std::uint32_t>(i);
    if (target >= register_file_size) {
      break;
    }
    MaybeWriteBackScratchRegister(target, values[i], /*notify_backend=*/true);
  }
}

void CommandProcessor::ExecuteLoadAluConstant(std::span<const std::uint32_t> payload) {
  if (payload.size() < 3U) {
    return;
  }
  std::uint32_t phys_addr = 0U;
  if (!NormalizePhysicalAddress(payload[0] & ~0x3U, &phys_addr)) {
    return;
  }
  const Endian endian = ResolveConditionEndian(payload[0]);
  std::uint32_t base_reg = 0U;
  std::uint32_t limit_reg = 0U;
  if (!ResolveConstantPacketRange(payload[1], /*allow_untyped_4xxx=*/true, &base_reg, &limit_reg)) {
    return;
  }
  const std::uint32_t count = payload[2] & 0xFFFU;
  const bool is_register_bank = (base_reg < alu_const_base);

  for (std::uint32_t i = 0U; i < count; ++i) {
    const std::uint32_t reg_idx = base_reg + i;
    if (reg_idx >= limit_reg) {
      break;
    }
    std::uint32_t word = 0U;
    if (!ReadPhysicalWord(phys_addr + (i * 4U), endian, &word)) {
      break;
    }
    if (is_register_bank) {
      {
        const ScopedCpPm4RegWrite guard;
        register_file_.Write(reg_idx, word);
      }
      MaybeWriteBackScratchRegister(reg_idx, word, /*notify_backend=*/true);
    } else {
      register_file_.Write(reg_idx, word);
    }
  }
}

void CommandProcessor::ExecuteRegRmw(std::span<const std::uint32_t> payload) {
  if (payload.size() < 3U) {
    return;
  }
  const std::uint32_t rmw_info = payload[0];
  const std::uint32_t reg_index = rmw_info & 0x7FFFU;
  const std::uint32_t rol_val = (rmw_info >> 24U) & 0x1FU;
  const bool add_enable = ((rmw_info >> 29U) & 0x1U) != 0U;
  const bool or_is_reg = ((rmw_info >> 30U) & 0x1U) != 0U;
  const bool and_is_reg = ((rmw_info >> 31U) & 0x1U) != 0U;

  const std::uint32_t old_val = register_file_.Read(reg_index);
  const std::uint32_t and_val = and_is_reg ? register_file_.Read(payload[1] & 0x7FFFU) : payload[1];
  const std::uint32_t or_val = or_is_reg ? register_file_.Read(payload[2] & 0x7FFFU) : payload[2];

  std::uint32_t new_val = std::rotl(old_val & and_val, static_cast<int>(rol_val));
  if (add_enable) {
    new_val += or_val;
  } else {
    new_val |= or_val;
  }
  {
    const ScopedCpPm4RegWrite guard;
    register_file_.Write(reg_index, new_val);
  }
  MaybeWriteBackScratchRegister(reg_index, new_val, /*notify_backend=*/true);
}

void CommandProcessor::ExecuteCondWrite(std::span<const std::uint32_t> payload) {
  if (payload.size() < 6U) {
    return;
  }
  const std::uint32_t cond_info = payload[0];
  const auto func = static_cast<Pm4WaitCompareFunc>(cond_info & 0x7U);
  const bool poll_memory = ((cond_info >> 4U) & 0x1U) != 0U;
  const bool write_memory = ((cond_info >> 8U) & 0x1U) != 0U;

  std::uint32_t polled_val = 0U;
  if (poll_memory) {
    const Endian endian = ResolveConditionEndian(payload[1]);
    std::uint32_t phys_addr = 0U;
    if (!NormalizePhysicalAddress(payload[1] & ~0x3U, &phys_addr)) {
      return;
    }
    if (ICommandBackend* backend = backend_.load(std::memory_order_acquire); backend != nullptr) {
      backend->OnFlushPendingWork();
    }
    if (!ReadPhysicalWord(phys_addr, endian, &polled_val)) {
      return;
    }
  } else {
    polled_val = register_file_.Read(payload[1] & 0xFFFFU);
  }

  const std::uint32_t reference = payload[2];
  const std::uint32_t mask = payload[3];
  const std::uint32_t masked_reference = reference & mask;
  if (!Pm4EvaluateCompare(func, polled_val & mask, masked_reference)) {
    return;
  }

  const std::uint32_t write_data = payload[5];
  if (write_memory) {
    const Endian endian = ResolveConditionEndian(payload[4]);
    std::uint32_t phys_addr = 0U;
    if (NormalizePhysicalAddress(payload[4] & ~0x3U, &phys_addr)) {
      if (ICommandBackend* backend = backend_.load(std::memory_order_acquire); backend != nullptr) {
        backend->OnMemoryWrite(phys_addr, write_data, false, endian);
      }
      (void)WritePhysicalWord(phys_addr, write_data, endian);
    }
  } else {
    const std::uint32_t reg_index = payload[4] & 0xFFFFU;
    {
      const ScopedCpPm4RegWrite guard;
      register_file_.Write(reg_index, write_data);
    }
    MaybeWriteBackScratchRegister(reg_index, write_data, /*notify_backend=*/true);
  }
}

void CommandProcessor::ExecuteWaitRegMem(std::span<const std::uint32_t> payload) {
  if (payload.size() < 5U) {
    return;
  }
  const std::uint32_t wait_info = payload[0];
  const auto func = static_cast<Pm4WaitCompareFunc>(wait_info & 0x7U);
  const bool poll_memory = ((wait_info >> 4U) & 0x1U) != 0U;
  const std::uint32_t reference = payload[2];
  const std::uint32_t mask = payload[3];
  const std::uint32_t masked_reference = reference & mask;

  std::uint32_t poll_phys_addr = 0U;
  Endian poll_endian = Endian::k8in32;
  const std::uint32_t poll_reg = payload[1] & 0xFFFFU;
  if (poll_memory) {
    poll_endian = ResolveConditionEndian(payload[1]);
    if (!NormalizePhysicalAddress(payload[1] & ~0x3U, &poll_phys_addr)) {
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "CommandProcessor: PM4_WAIT_REG_MEM invalid memory address 0x{:08X}",
                     payload[1]);
      return;
    }
  }

  bool flushed_pending_gpu_work = false;
  {
    std::uint32_t initial_value = 0U;
    if (poll_memory) {
      if (!ReadPhysicalWord(poll_phys_addr, poll_endian, &initial_value)) {
        return;
      }
    } else {
      initial_value = register_file_.Read(poll_reg);
    }
    if (Pm4EvaluateCompare(func, initial_value & mask, masked_reference)) {
      return;
    }
    // Flush pending GPU work for both WAIT_MEM and WAIT_REG before entering the poll loop
    // (invoked without holding ring_mutex_ to avoid lock-order inversions with the backend).
    if (ICommandBackend* backend = backend_.load(std::memory_order_acquire); backend != nullptr) {
      backend->OnFlushPendingWork();
      flushed_pending_gpu_work = true;
    }
  }

  const std::uint64_t timeout_ms = wait_reg_mem_timeout_ms_.load(std::memory_order_acquire);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

  std::uint32_t spin_count = 0U;
  std::uint32_t last_value = 0U;
  while (!stop_requested_.load(std::memory_order_acquire)) {
    std::uint32_t value = 0U;
    if (poll_memory) {
      if (!ReadPhysicalWord(poll_phys_addr, poll_endian, &value)) {
        return;
      }
    } else {
      value = register_file_.Read(poll_reg);
    }
    last_value = value;

    if (Pm4EvaluateCompare(func, value & mask, masked_reference)) {
      return;
    }

    if (timeout_ms > 0U && std::chrono::steady_clock::now() >= deadline) {
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "CommandProcessor: PM4_WAIT_REG_MEM timed out after {} ms ({} 0x{:08X}, "
                     "observed=0x{:08X}, mask=0x{:08X}, ref=0x{:08X}, func={}, flushed_gpu={})",
                     timeout_ms, poll_memory ? "phys" : "reg",
                     poll_memory ? poll_phys_addr : poll_reg, last_value, mask, reference,
                     static_cast<std::uint32_t>(func), flushed_pending_gpu_work);
      return;
    }

    if (spin_count < wait_spin_iterations) {
      ++spin_count;
      std::this_thread::yield();
    } else {
      std::unique_lock lock(ring_mutex_);
      ring_cv_.wait_for(lock, std::chrono::microseconds(wait_poll_sleep_us),
                        [this]() { return stop_requested_.load(std::memory_order_acquire); });
    }
  }
}

void CommandProcessor::ExecuteMemWrite(std::span<const std::uint32_t> payload) {
  if (payload.size() < 2U) {
    return;
  }
  const auto endian = static_cast<Endian>(payload[0] & 0x3U);
  std::uint32_t phys_addr = 0U;
  if (!NormalizePhysicalAddress(payload[0] & ~0x3U, &phys_addr)) {
    return;
  }

  const auto words = payload.subspan(1U);
  ICommandBackend* backend = backend_.load(std::memory_order_acquire);
  if (backend != nullptr && backend->OnDeferredMemoryWrite(phys_addr, words, endian)) {
    return;
  }

  const bool is_64bit = payload.size() >= 3U;
  const std::uint64_t value = is_64bit ? (static_cast<std::uint64_t>(payload[1]) |
                                          (static_cast<std::uint64_t>(payload[2]) << 32U))
                                       : static_cast<std::uint64_t>(payload[1]);

  if (backend != nullptr) {
    backend->OnMemoryWrite(phys_addr, value, is_64bit, endian);
  }

  for (std::size_t i = 1U; i < payload.size(); ++i) {
    const std::uint32_t word_addr = phys_addr + static_cast<std::uint32_t>((i - 1U) * 4U);
    if (!WritePhysicalWord(word_addr, payload[i], endian)) {
      break;
    }
  }
}

void CommandProcessor::ExecuteRegToMem(std::span<const std::uint32_t> payload) {
  if (payload.size() < 2U) {
    return;
  }
  const std::uint32_t reg_info = payload[0];
  const std::uint32_t reg_index = reg_info & 0xFFFFU;
  const std::uint32_t raw_loop_count = (reg_info >> 16U) & 0x3FFFU;
  const bool is_64bit = ((reg_info >> 30U) & 0x1U) != 0U;
  const bool accum = ((reg_info >> 31U) & 0x1U) != 0U;
  const auto endian = static_cast<Endian>(payload[1] & 0x3U);
  std::uint32_t phys_addr = 0U;
  if (!NormalizePhysicalAddress(payload[1] & ~0x3U, &phys_addr)) {
    return;
  }

  const std::uint32_t pair_count =
      is_64bit ? ((raw_loop_count <= 2U) ? 1U : ((raw_loop_count + 1U) / 2U)) : 0U;
  std::uint32_t dword_count =
      is_64bit ? (pair_count * 2U) : std::max<std::uint32_t>(1U, raw_loop_count);
  const std::uint32_t max_ram_dwords =
      (phys_addr < xello::memory::physical_ram_size)
          ? static_cast<std::uint32_t>((xello::memory::physical_ram_size - phys_addr) / 4U)
          : 0U;
  dword_count = std::min<std::uint32_t>({dword_count, max_ram_dwords, 4096U});
  if (is_64bit) {
    dword_count &= ~1U;
  }
  if (dword_count == 0U) {
    return;
  }

  ICommandBackend* backend = backend_.load(std::memory_order_acquire);

  if (accum) {
    // Flush any pending GPU deferred memory writes before read-modify-write accumulation.
    if (backend != nullptr) {
      backend->OnFlushPendingWork();
    }
    if (is_64bit) {
      for (std::uint32_t i = 0U; i < dword_count; i += 2U) {
        const std::uint32_t addr = phys_addr + (i * 4U);
        std::uint32_t old_lo = 0U;
        std::uint32_t old_hi = 0U;
        if (!ReadPhysicalWord(addr, endian, &old_lo) ||
            !ReadPhysicalWord(addr + 4U, endian, &old_hi)) {
          break;
        }
        const std::uint64_t old64 =
            static_cast<std::uint64_t>(old_lo) | (static_cast<std::uint64_t>(old_hi) << 32U);
        const std::uint64_t reg64 =
            static_cast<std::uint64_t>(register_file_.Read((reg_index + i) & 0xFFFFU)) |
            (static_cast<std::uint64_t>(register_file_.Read((reg_index + i + 1U) & 0xFFFFU))
             << 32U);
        const std::uint64_t sum64 = old64 + reg64;
        if (backend != nullptr) {
          backend->OnMemoryWrite(addr, sum64, true, endian);
        }
        (void)WritePhysicalWord(addr, static_cast<std::uint32_t>(sum64 & 0xFFFFFFFFULL), endian);
        (void)WritePhysicalWord(addr + 4U, static_cast<std::uint32_t>(sum64 >> 32U), endian);
      }
    } else {
      for (std::uint32_t i = 0U; i < dword_count; ++i) {
        const std::uint32_t addr = phys_addr + (i * 4U);
        std::uint32_t old_val = 0U;
        if (!ReadPhysicalWord(addr, endian, &old_val)) {
          break;
        }
        const std::uint32_t sum = old_val + register_file_.Read((reg_index + i) & 0xFFFFU);
        if (backend != nullptr) {
          backend->OnMemoryWrite(addr, sum, false, endian);
        }
        (void)WritePhysicalWord(addr, sum, endian);
      }
    }
    return;
  }

  std::array<std::uint32_t, 16U> stack_words{};
  std::vector<std::uint32_t> heap_words;
  std::span<std::uint32_t> words{};
  if (dword_count <= stack_words.size()) {
    words = std::span<std::uint32_t>(stack_words.data(), dword_count);
  } else {
    heap_words.resize(dword_count);
    words = heap_words;
  }
  for (std::uint32_t i = 0U; i < dword_count; ++i) {
    words[i] = register_file_.Read((reg_index + i) & 0xFFFFU);
  }

  // Preserve strict GPU-timeline ordering alongside deferred PM4_MEM_WRITE / PM4_EVENT_WRITE_EXT.
  if (backend != nullptr && backend->OnDeferredMemoryWrite(phys_addr, words, endian)) {
    return;
  }

  if (is_64bit) {
    for (std::uint32_t i = 0U; i < dword_count; i += 2U) {
      const std::uint32_t addr = phys_addr + (i * 4U);
      const std::uint64_t val64 =
          static_cast<std::uint64_t>(words[i]) | (static_cast<std::uint64_t>(words[i + 1U]) << 32U);
      if (backend != nullptr) {
        backend->OnMemoryWrite(addr, val64, true, endian);
      }
      if (!WritePhysicalWord(addr, words[i], endian) ||
          !WritePhysicalWord(addr + 4U, words[i + 1U], endian)) {
        break;
      }
    }
  } else {
    for (std::uint32_t i = 0U; i < dword_count; ++i) {
      const std::uint32_t addr = phys_addr + (i * 4U);
      if (backend != nullptr) {
        backend->OnMemoryWrite(addr, words[i], false, endian);
      }
      if (!WritePhysicalWord(addr, words[i], endian)) {
        break;
      }
    }
  }
}

void CommandProcessor::ExecuteEventWrite(std::span<const std::uint32_t> payload) {
  if (payload.empty()) {
    return;
  }
  const std::uint32_t event_type = payload[0] & 0x3FU;
  // Xenos VGT_EVENT_INITIATOR::ZPASS_DONE (0x15 = 21): if guest issues PM4_EVENT_WRITE (0x46) with
  // RB_SAMPLE_COUNT_ADDR configured instead of PM4_EVENT_WRITE_ZPD (0x5B), fulfill ZPD writeback.
  if (event_type == 0x15U && register_file_.rb_sample_count_addr() != 0U) {
    ExecuteEventWriteZpd(payload);
    return;
  }
  if (ICommandBackend* backend = backend_.load(std::memory_order_acquire); backend != nullptr) {
    backend->OnEventWrite(event_type);
  }
}

void CommandProcessor::ExecuteEventWriteShd(std::span<const std::uint32_t> payload) {
  if (payload.size() < 3U) {
    return;
  }
  const std::uint32_t event_type = payload[0] & 0x3FU;
  // Bit 31 (write_counter): Xenos writes a monotonic non-zero GPU completion counter instead of
  // payload[2] (retail d3d9.lib places 0xDEADBEEF in payload[2] as a stale-write sentinel).
  const bool write_counter = ((payload[0] >> 31U) & 0x1U) != 0U;
  const Endian endian = ResolveConditionEndian(payload[1]);
  std::uint32_t value = payload[2];
  if (write_counter) {
    std::scoped_lock lock(ring_mutex_);
    ++event_write_shd_counter_;
    if (event_write_shd_counter_ == 0U) {
      event_write_shd_counter_ = 1U;
    }
    value = event_write_shd_counter_;
  }

  ICommandBackend* backend = backend_.load(std::memory_order_acquire);
  if (backend != nullptr) {
    backend->OnEventWrite(event_type);
  }

  std::uint32_t phys_addr = 0U;
  if (NormalizePhysicalAddress(payload[1] & ~0x3U, &phys_addr)) {
    const std::array<std::uint32_t, 1U> words = {value};
    if (backend != nullptr && backend->OnDeferredMemoryWrite(phys_addr, words, endian)) {
      return;
    }
    if (backend != nullptr) {
      backend->OnMemoryWrite(phys_addr, value, false, endian);
    }
    (void)WritePhysicalWord(phys_addr, value, endian);
  }
}

void CommandProcessor::ExecuteEventWriteExt(std::span<const std::uint32_t> payload) {
  if (payload.size() == 2U) {
    // Authentic Xenos 2-word PM4_EVENT_WRITE_EXT (0x5A): [VGT_EVENT_INITIATOR, phys_addr | endian].
    // ONLY event 0x1A (SCREEN_EXTENT_REPORT) writes the unclipped screen-space bounding box
    // [min_x, min_y, max_x, max_y] (4 x uint16_t, typically endian = k8in16) back to guest RAM
    // for D3D9 Predicated Tiling automatic bin-mask patching. Non-0x1A events MUST NOT clobber
    // guest memory at payload[1].
    constexpr std::uint32_t k_event_screen_extent_report = 0x1AU;
    const std::uint32_t event_type = payload[0] & 0x3FU;
    register_file_.Write(Register::kVgtEventInitiator, event_type);
    const auto endian = static_cast<Endian>(payload[1] & 0x3U);
    ICommandBackend* backend = backend_.load(std::memory_order_acquire);
    if (backend != nullptr) {
      backend->OnEventWrite(event_type);
    }
    if (event_type != k_event_screen_extent_report) {
      return;
    }

    std::uint32_t phys_addr = 0U;
    if (NormalizePhysicalAddress(payload[1] & ~0x3U, &phys_addr)) {
      const PaClVteCntl vte = register_file_.pa_cl_vte_cntl();
      // Pre-transformed screen-space draws (`VTX_XY_FMT=1`, `VPORT_{X,Y}_SCALE_ENA=0`) bypass
      // viewport scaling in Xenos hardware, so viewport regs may be stale from an earlier pass.
      const bool viewport_bypassed =
          vte.vtx_xy_fmt() && !vte.vport_x_scale_ena() && !vte.vport_y_scale_ena();
      const ViewportState vp = register_file_.GetViewport();
      std::uint32_t min_x = 0U;
      std::uint32_t min_y = 0U;
      std::uint32_t max_x = 2048U;
      std::uint32_t max_y = 2048U;
      if (!viewport_bypassed && std::isfinite(vp.x_offset) && std::isfinite(vp.x_scale) &&
          std::isfinite(vp.y_offset) && std::isfinite(vp.y_scale) && std::abs(vp.x_scale) >= 1.0F &&
          std::abs(vp.y_scale) >= 1.0F) {
        const float x0 = vp.x_offset - std::abs(vp.x_scale);
        const float x1 = vp.x_offset + std::abs(vp.x_scale);
        const float y0 = vp.y_offset - std::abs(vp.y_scale);
        const float y1 = vp.y_offset + std::abs(vp.y_scale);
        if (x1 > x0 && y1 > y0) {
          min_x = static_cast<std::uint32_t>(std::clamp(std::floor(x0), 0.0F, 8191.0F));
          min_y = static_cast<std::uint32_t>(std::clamp(std::floor(y0), 0.0F, 8191.0F));
          max_x = static_cast<std::uint32_t>(std::clamp(std::ceil(x1), 1.0F, 8191.0F));
          max_y = static_cast<std::uint32_t>(std::clamp(std::ceil(y1), 1.0F, 8191.0F));
        }
      } else if (viewport_bypassed) {
        const ScissorRect wsc = register_file_.GetWindowScissor();
        if (wsc.right > wsc.left && wsc.bottom > wsc.top) {
          min_x = std::min<std::uint32_t>(wsc.left, 8191U);
          min_y = std::min<std::uint32_t>(wsc.top, 8191U);
          max_x = std::min<std::uint32_t>(wsc.right, 8191U);
          max_y = std::min<std::uint32_t>(wsc.bottom, 8191U);
        }
      }
      const std::array<std::uint32_t, 2U> words = {
          (max_x << 16U) | (min_x & 0xFFFFU),
          (max_y << 16U) | (min_y & 0xFFFFU),
      };
      if (backend != nullptr && backend->OnDeferredMemoryWrite(phys_addr, words, endian)) {
        return;
      }
      (void)WritePhysicalWord(phys_addr + 0U, words[0], endian);
      (void)WritePhysicalWord(phys_addr + 4U, words[1], endian);
    }
    return;
  }
  if (payload.size() < 3U) {
    return;
  }
  const std::uint32_t event_type = payload[0] & 0x3FU;
  const auto endian = static_cast<Endian>(payload[1] & 0x3U);
  const bool is_64bit = payload.size() >= 4U;
  const std::uint64_t value = is_64bit ? (static_cast<std::uint64_t>(payload[2]) |
                                          (static_cast<std::uint64_t>(payload[3]) << 32U))
                                       : static_cast<std::uint64_t>(payload[2]);

  ICommandBackend* backend = backend_.load(std::memory_order_acquire);
  if (backend != nullptr) {
    backend->OnEventWrite(event_type);
  }

  std::uint32_t phys_addr = 0U;
  if (NormalizePhysicalAddress(payload[1] & ~0x3U, &phys_addr)) {
    const std::span<const std::uint32_t> words =
        is_64bit ? payload.subspan(2U, 2U) : payload.subspan(2U, 1U);
    if (backend != nullptr && backend->OnDeferredMemoryWrite(phys_addr, words, endian)) {
      return;
    }
    if (backend != nullptr) {
      backend->OnMemoryWrite(phys_addr, value, is_64bit, endian);
    }
    (void)WritePhysicalWord(phys_addr, payload[2], endian);
    if (is_64bit) {
      (void)WritePhysicalWord(phys_addr + 4U, payload[3], endian);
    }
  }
}

void CommandProcessor::ExecuteEventWriteZpd(std::span<const std::uint32_t> payload) {
  if (payload.empty()) {
    return;
  }

  const std::uint32_t event_type = payload[0] & 0x3FU;
  register_file_.Write(Register::kVgtEventInitiator, event_type);

  const std::uint32_t raw_addr = (payload.size() >= 2U && payload[1] != 0U)
                                     ? payload[1]
                                     : register_file_.rb_sample_count_addr();
  const std::uint32_t guest_addr = raw_addr & ~0x3U;

  std::uint32_t phys_addr = 0U;
  const bool has_valid_addr =
      (guest_addr != 0U) && NormalizePhysicalAddress(guest_addr, &phys_addr) &&
      (phys_addr <= (static_cast<std::uint32_t>(xello::memory::physical_ram_size) - 4U));
  const bool has_full_block =
      has_valid_addr &&
      (phys_addr <= (static_cast<std::uint32_t>(xello::memory::physical_ram_size) - 32U));

  std::uint32_t before_word0 = 0U;
  std::uint32_t before_zpass = 0U;
  const bool have_before_word0 =
      has_valid_addr && ReadPhysicalWord(phys_addr, Endian::kNone, &before_word0);
  const bool have_before_zpass =
      has_full_block && ReadPhysicalWord(phys_addr + 16U, Endian::kNone, &before_zpass);

  ICommandBackend* backend = backend_.load(std::memory_order_acquire);
  if (backend != nullptr) {
    backend->OnEventWriteZpd(event_type, guest_addr);
  }

  if (!has_valid_addr) {
    return;
  }

  std::uint32_t after_word0 = 0U;
  std::uint32_t after_zpass = 0U;
  const bool have_after_word0 = ReadPhysicalWord(phys_addr, Endian::kNone, &after_word0);
  const bool have_after_zpass =
      has_full_block && ReadPhysicalWord(phys_addr + 16U, Endian::kNone, &after_zpass);
  const bool backend_wrote =
      (backend != nullptr && backend->HandlesEventWriteZpd()) ||
      (have_before_word0 && have_after_word0 && after_word0 != before_word0) ||
      (have_before_zpass && have_after_zpass && after_zpass != before_zpass);

  if (!backend_wrote) {
    std::uint32_t sample_count = 1U;
    {
      std::scoped_lock lock(ring_mutex_);
      ++zpd_fallback_sample_count_;
      if (zpd_fallback_sample_count_ == 0U) {
        zpd_fallback_sample_count_ = 1U;
      }
      sample_count = zpd_fallback_sample_count_;
    }
    // Authentic Xenos PM4_EVENT_WRITE_ZPD writes an 8-dword (32-byte) depth sample count structure
    // in LITTLE-ENDIAN (`Endian::kNone`): ZPass_A at +0x10 (dword 4), ZPass_B at +0x14 (dword 5),
    // and 0 in non-ZPass slots (never overwriting dword 0 with 0x80000000|count, while clearing
    // any big-endian 0xFFFFFEED sentinels pre-filled by D3DQuery::Issue).
    if (has_full_block) {
      for (std::uint32_t dword_idx = 0U; dword_idx < 8U; ++dword_idx) {
        const std::uint32_t val = (dword_idx == 4U) ? sample_count : 0U;
        (void)WritePhysicalWord(phys_addr + (dword_idx * 4U), val, Endian::kNone);
      }
    } else {
      (void)WritePhysicalWord(phys_addr, sample_count, Endian::kNone);
    }
  }

  stats_.zpd_events_written.fetch_add(1U, std::memory_order_relaxed);
}

void CommandProcessor::CommitInstructionMemoryLoad(ShaderType shader_type, std::uint32_t guest_addr,
                                                   std::uint32_t start_dwords,
                                                   std::span<const std::uint32_t> loaded_words) {
  if (loaded_words.empty()) {
    return;
  }

  const std::size_t stage_idx = (shader_type == ShaderType::kPixel) ? 1U : 0U;
  std::span<const std::uint32_t> delivery_span = loaded_words;

  if (start_dwords < max_instruction_memory_dwords) {
    const std::size_t max_copy =
        std::min<std::size_t>(loaded_words.size(), max_instruction_memory_dwords - start_dwords);
    std::memcpy(im_store_[stage_idx].data() + start_dwords, loaded_words.data(),
                max_copy * sizeof(std::uint32_t));
    const auto chunk_end = static_cast<std::uint32_t>(start_dwords + max_copy);

    if (start_dwords == 0U) {
      im_has_base_chunk_[stage_idx] = true;
      im_loaded_end_[stage_idx] = chunk_end;
      if (loaded_words.size() <= max_instruction_memory_dwords) {
        delivery_span = std::span<const std::uint32_t>(im_store_[stage_idx].data(), max_copy);
      }
    } else {
      const std::uint32_t combined_end = std::max(im_loaded_end_[stage_idx], chunk_end);
      im_loaded_end_[stage_idx] = combined_end;
      const auto chunk_span =
          std::span<const std::uint32_t>(im_store_[stage_idx].data() + start_dwords, max_copy);
      const auto combined_span =
          std::span<const std::uint32_t>(im_store_[stage_idx].data(), combined_end);

      // If this non-zero start_dwords chunk is not a self-contained relocated shader on its own,
      // and an earlier start_dwords == 0 chunk provided the CF header, deliver the assembled IM!
      if (!IsSelfContainedXenosShaderChunk(chunk_span) && im_has_base_chunk_[stage_idx] &&
          IsSelfContainedXenosShaderChunk(combined_span)) {
        delivery_span = combined_span;
      } else if (loaded_words.size() <= max_copy) {
        delivery_span = chunk_span;
      }
    }
  }

  if (shader_type == ShaderType::kVertex) {
    const ParsedPassthroughResolveVFetch parsed = ExtractPassthroughResolveVFetch(delivery_span);
    vs_resolve_vfetch_ = ResolveVsFetchDesc{
        .valid = parsed.valid,
        .vf_slot = parsed.vf_slot,
        .stride_dwords = parsed.stride_dwords,
        .offset_dwords = parsed.offset_dwords,
    };
  }

  stats_.shaders_loaded.fetch_add(1U, std::memory_order_relaxed);
  if (ICommandBackend* backend = backend_.load(std::memory_order_acquire); backend != nullptr) {
    backend->OnShaderLoad(shader_type, guest_addr, delivery_span);
  }
}

void CommandProcessor::ExecuteImLoad(std::span<const std::uint32_t> payload) {
  if (payload.size() < 2U) {
    return;
  }
  const std::uint32_t raw_type = payload[0] & 0x3U;
  if (raw_type > 1U) {
    XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                   "CommandProcessor: PM4_IM_LOAD invalid shader_type {}", raw_type);
    return;
  }
  const auto shader_type = static_cast<ShaderType>(raw_type);
  const std::uint32_t guest_addr = payload[0] & ~0x3U;
  const std::uint32_t start_dwords = (payload[1] >> 16U) & 0xFFFFU;
  const std::uint32_t size_dwords = payload[1] & 0xFFFFU;
  if (size_dwords == 0U) {
    return;
  }

  std::uint32_t phys_addr = 0U;
  if (!NormalizePhysicalAddress(guest_addr, &phys_addr)) {
    XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                   "CommandProcessor: PM4_IM_LOAD invalid address 0x{:08X}", guest_addr);
    return;
  }

  const std::uint64_t byte_size = static_cast<std::uint64_t>(size_dwords) * 4ULL;
  if (static_cast<std::uint64_t>(phys_addr) + byte_size > xello::memory::physical_ram_size) {
    XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                   "CommandProcessor: PM4_IM_LOAD [0x{:08X}, +{} B) out of bounds", phys_addr,
                   byte_size);
    return;
  }

  shader_scratch_.resize(size_dwords);
  for (std::uint32_t i = 0U; i < size_dwords; ++i) {
    (void)ReadPhysicalWord(phys_addr + (i * 4U), Endian::k8in32, &shader_scratch_[i]);
  }

  CommitInstructionMemoryLoad(shader_type, guest_addr, start_dwords,
                              std::span<const std::uint32_t>(shader_scratch_.data(), size_dwords));
}

void CommandProcessor::ExecuteImLoadImmediate(std::span<const std::uint32_t> payload) {
  if (payload.size() < 2U) {
    return;
  }
  const std::uint32_t raw_type = payload[0] & 0x3U;
  if (raw_type > 1U) {
    XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                   "CommandProcessor: PM4_IM_LOAD_IMMEDIATE invalid shader_type {}", raw_type);
    return;
  }
  const auto shader_type = static_cast<ShaderType>(raw_type);
  const std::uint32_t start_dwords = (payload[1] >> 16U) & 0xFFFFU;
  const std::uint32_t declared_words = payload[1] & 0xFFFFU;
  const std::size_t available_words = payload.size() - 2U;
  const std::size_t word_count =
      (declared_words > 0U && declared_words <= available_words) ? declared_words : available_words;
  if (word_count == 0U) {
    return;
  }

  CommitInstructionMemoryLoad(shader_type, 0U, start_dwords, payload.subspan(2U, word_count));
}

void CommandProcessor::ExecuteDrawIndx(std::span<const std::uint32_t> payload, bool predicated) {
  if (payload.size() < 2U) {
    return;
  }
  const std::uint32_t viz_query_info = payload[0];
  const std::uint32_t initiator_raw = payload[1];
  const VgtDrawInitiator initiator{.raw = initiator_raw};

  // Authentic Xenos PM4_DRAW_INDX packs the 16-bit index count into VGT_DRAW_INITIATOR[31:16]
  // (2 dwords for kAutoIndex, 4 dwords for kDma [viz, init, base, size]); 3/5-dword packets carry
  // an explicit 32-bit index_count at payload[2]. Ignore degenerate 2-word zero packets.
  if (payload.size() == 2U && initiator.prim_type() == PrimitiveType::kNone &&
      initiator.num_indices() == 0U) {
    return;
  }

  register_file_.Write(Register::kVgtDrawInitiator, initiator_raw);

  DrawCallInfo info{};
  info.primitive_type = NormalizeDrawPrimitiveType(initiator.prim_type(), initiator.major_mode());
  info.major_mode = initiator.major_mode();
  info.index_source = initiator.source_select();
  info.index_format = initiator.index_size();
  info.base_vertex = register_file_.vgt_indx_offset();
  info.min_vertex_index = register_file_.vgt_min_vtx_indx();
  info.max_vertex_index = register_file_.vgt_max_vtx_indx();
  info.viz_query_info = viz_query_info;

  if (payload.size() == 2U) {
    info.index_count = initiator.num_indices();
    if (initiator.source_select() == IndexSource::kDma) {
      const std::uint32_t reg_dma_base = register_file_.vgt_dma_base();
      const VgtDmaSize reg_dma_size = register_file_.vgt_dma_size();
      std::uint32_t phys_addr = 0U;
      if (!NormalizePhysicalAddress(reg_dma_base, &phys_addr)) {
        XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                       "CommandProcessor: PM4_DRAW_INDX invalid VGT_DMA_BASE 0x{:08X}",
                       reg_dma_base);
        return;
      }
      info.index_buffer_phys_addr = phys_addr;
      info.index_buffer_size_words = reg_dma_size.num_words();
      info.index_endian = reg_dma_size.swap_mode();
    }
  } else if (initiator.source_select() == IndexSource::kDma) {
    const std::size_t dma_idx = (payload.size() >= 5U) ? 3U : 2U;
    if (payload.size() == 4U) {
      info.index_count =
          (initiator.num_indices() != 0U) ? initiator.num_indices() : (payload[3] & 0x00FFFFFFU);
    } else {
      info.index_count = (payload[2] != 0U) ? payload[2] : initiator.num_indices();
    }
    if (payload.size() >= 4U) {
      register_file_.Write(Register::kVgtDmaBase, payload[dma_idx]);
      register_file_.Write(Register::kVgtDmaSize, payload[dma_idx + 1U]);
      std::uint32_t phys_addr = 0U;
      if (!NormalizePhysicalAddress(payload[dma_idx], &phys_addr)) {
        XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                       "CommandProcessor: PM4_DRAW_INDX invalid DMA index buffer address 0x{:08X}",
                       payload[dma_idx]);
        return;
      }
      info.index_buffer_phys_addr = phys_addr;
      info.index_buffer_size_words = payload[dma_idx + 1U] & 0x00FFFFFFU;
      info.index_endian = static_cast<Endian>((payload[dma_idx + 1U] >> 30U) & 0x3U);
    } else {
      const std::uint32_t reg_dma_base = register_file_.vgt_dma_base();
      const VgtDmaSize reg_dma_size = register_file_.vgt_dma_size();
      std::uint32_t phys_addr = 0U;
      if (!NormalizePhysicalAddress(reg_dma_base, &phys_addr)) {
        XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                       "CommandProcessor: PM4_DRAW_INDX invalid VGT_DMA_BASE 0x{:08X}",
                       reg_dma_base);
        return;
      }
      info.index_buffer_phys_addr = phys_addr;
      info.index_buffer_size_words = reg_dma_size.num_words();
      info.index_endian = reg_dma_size.swap_mode();
    }
  } else if (initiator.source_select() == IndexSource::kImmediate) {
    if (initiator.num_indices() != 0U) {
      info.index_count = initiator.num_indices();
      info.inline_indices = payload.subspan(2U);
    } else {
      info.index_count = payload[2];
      if (payload.size() > 3U) {
        info.inline_indices = payload.subspan(3U);
      }
    }
  } else {
    info.index_count = (payload[2] != 0U) ? payload[2] : initiator.num_indices();
  }

  DispatchDrawOrResolve(info, predicated);
}

void CommandProcessor::ExecuteDrawIndx2(std::span<const std::uint32_t> payload, bool predicated) {
  if (payload.empty()) {
    return;
  }
  const std::uint32_t initiator_raw = payload[0];
  const VgtDrawInitiator initiator{.raw = initiator_raw};

  // Authentic Xenos PM4_DRAW_INDX_2 emits 1 dword [initiator] for kAutoIndex / resolves and
  // [initiator, inline_indices...] for kImmediate with num_indices in bits[31:16]. Legacy 2+
  // dword synthetic packets set initiator.num_indices() == 0 and pass index_count in payload[1].
  if (payload.size() == 1U && initiator.prim_type() == PrimitiveType::kNone &&
      initiator.num_indices() == 0U) {
    return;
  }

  register_file_.Write(Register::kVgtDrawInitiator, initiator_raw);

  DrawCallInfo info{};
  info.primitive_type = NormalizeDrawPrimitiveType(initiator.prim_type(), initiator.major_mode());
  info.major_mode = initiator.major_mode();
  info.index_source = initiator.source_select();
  info.index_format = initiator.index_size();
  info.base_vertex = register_file_.vgt_indx_offset();
  info.min_vertex_index = register_file_.vgt_min_vtx_indx();
  info.max_vertex_index = register_file_.vgt_max_vtx_indx();

  if (payload.size() == 1U) {
    info.index_count = initiator.num_indices();
  } else if (initiator.num_indices() != 0U) {
    info.index_count = initiator.num_indices();
    if (initiator.source_select() == IndexSource::kImmediate) {
      info.inline_indices = payload.subspan(1U);
    }
  } else {
    info.index_count = payload[1];
    if (payload.size() > 2U) {
      info.inline_indices = payload.subspan(2U);
    }
  }

  if (initiator.source_select() == IndexSource::kDma) {
    const std::uint32_t reg_dma_base = register_file_.vgt_dma_base();
    const VgtDmaSize reg_dma_size = register_file_.vgt_dma_size();
    std::uint32_t phys_addr = 0U;
    if (!NormalizePhysicalAddress(reg_dma_base, &phys_addr)) {
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "CommandProcessor: PM4_DRAW_INDX_2 invalid VGT_DMA_BASE 0x{:08X}",
                     reg_dma_base);
      return;
    }
    info.index_buffer_phys_addr = phys_addr;
    info.index_buffer_size_words = reg_dma_size.num_words();
    info.index_endian = reg_dma_size.swap_mode();
  }

  DispatchDrawOrResolve(info, predicated);
}

void CommandProcessor::ExecuteDrawIndxBin(std::span<const std::uint32_t> payload, bool predicated) {
  // Xenos PM4_DRAW_INDX_BIN (0x34):
  //   [0] viz_query_info
  //   [1] draw_initiator
  //   [2] bin_mask_lo
  //   [3] bin_mask_hi
  //   [4..] optional index_count / DMA base & size / inline indices
  if (payload.size() < 4U) {
    return;
  }
  const std::uint64_t pkt_bin_mask =
      static_cast<std::uint64_t>(payload[2]) | (static_cast<std::uint64_t>(payload[3]) << 32U);
  const std::uint64_t current_bin_select = bin_select_.load(std::memory_order_relaxed);
  if ((pkt_bin_mask & current_bin_select) == 0U) {
    stats_.predicated_packets_skipped.fetch_add(1U, std::memory_order_relaxed);
    stats_.bin_predicated_draws_skipped.fetch_add(1U, std::memory_order_relaxed);
    return;
  }

  bin_draw_scratch_.clear();
  bin_draw_scratch_.reserve(payload.size() - 2U);
  bin_draw_scratch_.push_back(payload[0]);
  bin_draw_scratch_.push_back(payload[1]);
  for (std::size_t i = 4U; i < payload.size(); ++i) {
    bin_draw_scratch_.push_back(payload[i]);
  }
  ExecuteDrawIndx(bin_draw_scratch_, predicated);
}

void CommandProcessor::ExecuteDrawIndx2Bin(std::span<const std::uint32_t> payload,
                                           bool predicated) {
  // Xenos PM4_DRAW_INDX_2_BIN (0x35):
  //   [0] draw_initiator
  //   [1] bin_mask_lo
  //   [2] bin_mask_hi
  //   [3..] optional index_count / inline indices
  if (payload.size() < 3U) {
    return;
  }
  const std::uint64_t pkt_bin_mask =
      static_cast<std::uint64_t>(payload[1]) | (static_cast<std::uint64_t>(payload[2]) << 32U);
  const std::uint64_t current_bin_select = bin_select_.load(std::memory_order_relaxed);
  if ((pkt_bin_mask & current_bin_select) == 0U) {
    stats_.predicated_packets_skipped.fetch_add(1U, std::memory_order_relaxed);
    stats_.bin_predicated_draws_skipped.fetch_add(1U, std::memory_order_relaxed);
    return;
  }

  bin_draw_scratch_.clear();
  bin_draw_scratch_.reserve(payload.size() - 2U);
  bin_draw_scratch_.push_back(payload[0]);
  for (std::size_t i = 3U; i < payload.size(); ++i) {
    bin_draw_scratch_.push_back(payload[i]);
  }
  ExecuteDrawIndx2(bin_draw_scratch_, predicated);
}

void CommandProcessor::ExecuteXeSwap(std::span<const std::uint32_t> payload) {
  SwapSurfaceInfo surface{};

  if (payload.size() >= pm4_xe_swap_payload_dwords && payload[0] == pm4_xe_swap_magic) {
    // Canonical VdSwap packet: 'SWAP', frontbuffer, width, height, SQ_TEX fetch[0..5].
    surface.frontbuffer_ptr = payload[1];
    surface.width = payload[2];
    surface.height = payload[3];
    for (std::uint32_t i = 0U; i < pm4_xe_swap_fetch_words; ++i) {
      surface.fetch_words[i] = payload[4U + i];
    }
    surface.has_fetch = true;
  } else if (payload.size() >= 4U && payload[0] == pm4_xe_swap_magic) {
    surface.frontbuffer_ptr = payload[1];
    surface.width = payload[2];
    surface.height = payload[3];
  } else if (payload.size() >= 3U) {
    surface.frontbuffer_ptr = payload[0];
    surface.width = payload[1];
    surface.height = payload[2];
  } else if (!payload.empty()) {
    surface.frontbuffer_ptr = payload[0];
  }

  stats_.swaps_executed.fetch_add(1U, std::memory_order_relaxed);
  if (ICommandBackend* backend = backend_.load(std::memory_order_acquire); backend != nullptr) {
    backend->OnSwapSurface(surface);
  }
}

void CommandProcessor::DispatchDrawOrResolve(const DrawCallInfo& draw_info, bool predicated) {
  if (predicated) {
    const std::uint32_t pstate = predication_state_.load(std::memory_order_relaxed);
    constexpr std::uint32_t k_active_and_skip =
        static_cast<std::uint32_t>(k_predication_active_bit) |
        static_cast<std::uint32_t>(k_predication_skip_bit);
    if ((pstate & k_active_and_skip) == k_active_and_skip) {
      stats_.predicated_packets_skipped.fetch_add(1U, std::memory_order_relaxed);
      stats_.bin_predicated_draws_skipped.fetch_add(1U, std::memory_order_relaxed);
      return;
    }
  }

  const EdramMode mode = register_file_.rb_mode_control().edram_mode();
  ICommandBackend* backend = backend_.load(std::memory_order_acquire);

  if (mode == EdramMode::kCopy) {
    ResolveInfo resolve = BuildResolveInfo();
    if (!ClipResolveToDrawRect(draw_info, &resolve)) {
      return;
    }
    stats_.resolves_dispatched.fetch_add(1U, std::memory_order_relaxed);
    if (backend != nullptr) {
      backend->OnResolve(resolve);
    }
    return;
  }

  stats_.draws_dispatched.fetch_add(1U, std::memory_order_relaxed);
  if (backend != nullptr) {
    backend->OnDraw(draw_info);
  }
}

bool CommandProcessor::ClipResolveToDrawRect(const DrawCallInfo& draw_info,
                                             ResolveInfo* resolve) const noexcept {
  if (resolve == nullptr || memory_ == nullptr || !memory_->IsInitialized()) {
    return true;
  }
  if (draw_info.primitive_type != PrimitiveType::kRectangleList ||
      draw_info.index_source != IndexSource::kAutoIndex || draw_info.index_count < 3U) {
    return true;
  }

  // Only extract screen-space coordinates when VTE bypasses viewport XY scaling (`VTX_XY_FMT=1`,
  // `VPORT_{X,Y}_SCALE_ENA=0`, standard `PA_CL_VTE_CNTL = 0x300` for XDK D3D9 `Resolve()`).
  // Synthetic golden streams leave `PA_CL_VTE_CNTL = 0x43F` (NDC) and pass through untouched.
  const PaClVteCntl vte = register_file_.pa_cl_vte_cntl();
  if (!vte.vtx_xy_fmt() || vte.vport_x_scale_ena() || vte.vport_y_scale_ena()) {
    return true;
  }

  ResolveVsFetchDesc vf_desc{};
  if (im_loaded_end_[0] > 0U) {
    if (!vs_resolve_vfetch_.valid) {
      return true;
    }
    vf_desc = vs_resolve_vfetch_;
  } else {
    vf_desc = ResolveVsFetchDesc{
        .valid = true,
        .vf_slot = 0U,
        .stride_dwords = 2U,
        .offset_dwords = 0,
    };
  }

  const VertexFetchConstant vfc = register_file_.GetVertexFetchConstant(vf_desc.vf_slot);
  if (vfc.type() != 3U || vf_desc.stride_dwords < 2U || vfc.size_dwords() < 6U) {
    return true;
  }

  std::uint32_t vb_phys = 0U;
  if (!NormalizePhysicalAddress(vfc.address(), &vb_phys)) {
    return true;
  }

  constexpr std::uint32_t k_max_resolve_rect_verts = 3072U;
  const std::uint32_t rect_verts = (draw_info.index_count / 3U) * 3U;
  if (rect_verts > k_max_resolve_rect_verts) {
    // Avoid truncating multi-rect bounding boxes (under-clipping vertices beyond the cap).
    return true;
  }
  float min_x = std::numeric_limits<float>::infinity();
  float max_x = -std::numeric_limits<float>::infinity();
  float min_y = std::numeric_limits<float>::infinity();
  float max_y = -std::numeric_limits<float>::infinity();

  for (std::uint32_t v = 0U; v < rect_verts; ++v) {
    const std::int64_t dw_idx =
        (static_cast<std::int64_t>(draw_info.base_vertex) + static_cast<std::int64_t>(v)) *
            static_cast<std::int64_t>(vf_desc.stride_dwords) +
        static_cast<std::int64_t>(vf_desc.offset_dwords);
    if (dw_idx < 0 || static_cast<std::uint64_t>(dw_idx) + 2ULL > vfc.size_dwords()) {
      return true;
    }
    const std::uint64_t byte_off = static_cast<std::uint64_t>(vb_phys) +
                                   static_cast<std::uint64_t>(dw_idx) * sizeof(std::uint32_t);
    if (byte_off + 8ULL > xello::memory::physical_ram_size) {
      return true;
    }
    std::uint32_t xw = 0U;
    std::uint32_t yw = 0U;
    if (!ReadPhysicalWord(static_cast<std::uint32_t>(byte_off), vfc.endian(), &xw) ||
        !ReadPhysicalWord(static_cast<std::uint32_t>(byte_off + 4ULL), vfc.endian(), &yw)) {
      return true;
    }
    const auto vx = std::bit_cast<float>(xw);
    const auto vy = std::bit_cast<float>(yw);
    if (!std::isfinite(vx) || !std::isfinite(vy)) {
      return true;
    }
    min_x = std::min(min_x, vx);
    max_x = std::max(max_x, vx);
    min_y = std::min(min_y, vy);
    max_y = std::max(max_y, vy);
  }

  if (min_x >= max_x || min_y >= max_y) {
    return false;
  }

  // Exact top-left pixel coverage for PA_SU_VTX_CNTL::pix_center (0 = D3D center at i,
  // 1 = OGL center at i + 0.5): pixel i is covered iff min <= i + half < max.
  const double half = register_file_.pa_su_vtx_cntl().pix_center() ? 0.5 : 0.0;
  const auto rect_l = static_cast<std::int64_t>(std::ceil(static_cast<double>(min_x) - half));
  const auto rect_t = static_cast<std::int64_t>(std::ceil(static_cast<double>(min_y) - half));
  const auto rect_r = static_cast<std::int64_t>(std::ceil(static_cast<double>(max_x) - half));
  const auto rect_b = static_cast<std::int64_t>(std::ceil(static_cast<double>(max_y) - half));
  if (rect_l >= rect_r || rect_t >= rect_b) {
    return false;
  }

  // Convert both vertex rectangle and window scissor into eDRAM screen coordinates.
  const std::int64_t wx = resolve->window_offset.window_x_offset();
  const std::int64_t wy = resolve->window_offset.window_y_offset();
  const bool vtx_woff = register_file_.pa_su_sc_mode_cntl().vtx_window_offset_enable();
  std::int64_t scr_l = rect_l + (vtx_woff ? wx : 0);
  std::int64_t scr_t = rect_t + (vtx_woff ? wy : 0);
  std::int64_t scr_r = rect_r + (vtx_woff ? wx : 0);
  std::int64_t scr_b = rect_b + (vtx_woff ? wy : 0);

  if (resolve->window_scissor.right > resolve->window_scissor.left &&
      resolve->window_scissor.bottom > resolve->window_scissor.top) {
    const std::int64_t w_ox = resolve->window_scissor.window_offset_disable ? 0 : wx;
    const std::int64_t w_oy = resolve->window_scissor.window_offset_disable ? 0 : wy;
    scr_l = std::max(scr_l, static_cast<std::int64_t>(resolve->window_scissor.left) + w_ox);
    scr_t = std::max(scr_t, static_cast<std::int64_t>(resolve->window_scissor.top) + w_oy);
    scr_r = std::min(scr_r, static_cast<std::int64_t>(resolve->window_scissor.right) + w_ox);
    scr_b = std::min(scr_b, static_cast<std::int64_t>(resolve->window_scissor.bottom) + w_oy);
  }

  if (resolve->screen_scissor.right > resolve->screen_scissor.left &&
      resolve->screen_scissor.bottom > resolve->screen_scissor.top) {
    scr_l = std::max(scr_l, static_cast<std::int64_t>(resolve->screen_scissor.left));
    scr_t = std::max(scr_t, static_cast<std::int64_t>(resolve->screen_scissor.top));
    scr_r = std::min(scr_r, static_cast<std::int64_t>(resolve->screen_scissor.right));
    scr_b = std::min(scr_b, static_cast<std::int64_t>(resolve->screen_scissor.bottom));
  }

  scr_l = std::max<std::int64_t>(scr_l, 0);
  scr_t = std::max<std::int64_t>(scr_t, 0);
  if (scr_l >= scr_r || scr_t >= scr_b) {
    return false;
  }

  resolve->window_scissor.left = static_cast<std::uint16_t>(std::min<std::int64_t>(scr_l, 0x3FFF));
  resolve->window_scissor.top = static_cast<std::uint16_t>(std::min<std::int64_t>(scr_t, 0x3FFF));
  resolve->window_scissor.right = static_cast<std::uint16_t>(std::min<std::int64_t>(scr_r, 0x3FFF));
  resolve->window_scissor.bottom =
      static_cast<std::uint16_t>(std::min<std::int64_t>(scr_b, 0x3FFF));
  resolve->window_scissor.window_offset_disable = true;
  return true;
}

ResolveInfo CommandProcessor::BuildResolveInfo() const noexcept {
  ResolveInfo info{};
  info.copy_control = register_file_.rb_copy_control();
  std::uint32_t dest_phys = 0U;
  if (NormalizePhysicalAddress(register_file_.rb_copy_dest_base(), &dest_phys)) {
    info.copy_dest_base_phys = dest_phys;
  } else {
    info.copy_dest_base_phys = register_file_.rb_copy_dest_base();
  }
  info.copy_dest_pitch = register_file_.rb_copy_dest_pitch();
  info.copy_dest_info = register_file_.rb_copy_dest_info();
  info.copy_dest_pixel_offset = register_file_.Read(Register::kRbCopyDestPixelOffset);
  info.surface_info = register_file_.rb_surface_info();
  const std::uint32_t src_select = info.copy_control.copy_src_select();
  if (src_select < 4U) {
    info.source_color_info = register_file_.rb_color_info(src_select);
  }
  info.source_depth_info = register_file_.rb_depth_info();
  info.clear_color = register_file_.rb_clear_color();
  info.clear_color_hi = register_file_.Read(Register::kRbColorClearHi);
  info.depth_clear_value = register_file_.rb_depth_clear_value();
  info.window_scissor = register_file_.GetWindowScissor();
  info.screen_scissor = register_file_.GetScreenScissor();
  info.window_offset = register_file_.pa_sc_window_offset();
  return info;
}

}  // namespace xello::gpu
