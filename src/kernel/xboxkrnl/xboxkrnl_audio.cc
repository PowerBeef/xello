// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/audio_system.h"
#include "xello/apu/xma_context.h"
#include "xello/apu/xma_decoder.h"
#include "xello/base/logging.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/memory/memory.h"
#include "xello/memory/mmio.h"

#include "xboxkrnl_internal.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>

namespace xello::kernel::xboxkrnl {

namespace {

// Strict subsystem boundary: xboxkrnl_audio.cc interacts with the APU exclusively via pure C++23
// headers (IAudioSystem / XmaDecoder / XmaContextData — zero CoreAudio / AudioToolbox / Obj-C).

inline constexpr std::uint32_t xma_guest_context_bytes = 64U;

[[nodiscard]] apu::XmaDecoder* GetLiveXmaDecoder(KernelState& ks) noexcept {
  apu::IAudioSystem* apu = ks.audio_system();
  return (apu != nullptr) ? apu->xma_decoder() : nullptr;
}

[[nodiscard]] XmaContextRecord* FindXmaContextLocked(XboxkrnlState& state,
                                                     std::uint32_t context_ptr) noexcept {
  const auto it = state.xma_ptr_to_index.find(context_ptr);
  if (it == state.xma_ptr_to_index.end() || it->second >= xma_context_count) {
    return nullptr;
  }
  XmaContextRecord& rec = state.xma_contexts[it->second];
  return rec.allocated ? &rec : nullptr;
}

[[nodiscard]] std::optional<std::uint32_t> FindLiveXmaContextIndexLocked(
    const XboxkrnlState& state, const apu::XmaDecoder& decoder,
    std::uint32_t context_ptr) noexcept {
  if (context_ptr == 0U) {
    return std::nullopt;
  }
  const auto it = state.xma_ptr_to_index.find(context_ptr);
  if (it != state.xma_ptr_to_index.end() && it->second < xma_context_count &&
      state.xma_contexts[it->second].allocated) {
    return it->second;
  }
  const std::uint32_t table_base = decoder.context_array_ptr();
  if (table_base != 0U && context_ptr >= table_base) {
    const std::uint32_t delta = context_ptr - table_base;
    if ((delta % xma_guest_context_bytes) == 0U) {
      const std::uint32_t idx = delta / xma_guest_context_bytes;
      if (idx < xma_context_count) {
        return idx;
      }
    }
  }
  return std::nullopt;
}

[[nodiscard]] std::uint8_t NormalizeXmaSampleRateCode(std::uint32_t raw_rate) noexcept {
  if (raw_rate <= 3U) {
    return static_cast<std::uint8_t>(raw_rate);
  }
  if (raw_rate <= 28000U) {
    return 0U;  // 24 kHz
  }
  if (raw_rate <= 38000U) {
    return 1U;  // 32 kHz
  }
  if (raw_rate <= 46000U) {
    return 2U;  // 44.1 kHz
  }
  return 3U;  // 48 kHz
}

template <typename MutateFn>
void MutateLiveXmaContextDataLocked(memory::Memory& mem, apu::XmaDecoder& decoder,
                                    std::uint32_t idx, std::uint32_t context_ptr,
                                    MutateFn&& mutate) {
  apu::XmaContext* xma_ctx = decoder.context(idx);
  const bool was_enabled = (xma_ctx != nullptr) && xma_ctx->is_enabled();
  if (was_enabled) {
    // Synchronize with any in-flight XmaContext::Work() pass before mutating guest RAM.
    (void)decoder.DisableContext(idx);
  }
  apu::XmaContextData data = apu::XmaContextData::LoadFromGuest(mem, context_ptr);
  mutate(data);
  data.StoreToGuest(mem, context_ptr);
  if (was_enabled) {
    (void)decoder.EnableContext(idx);
  }
}

void EnsureFallbackXmaMmioRegisteredLocked(KernelState& ks, XboxkrnlState& state) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized() || state.fallback_xma_mmio_registered) {
    return;
  }
  if (mem->mmio_registry().IsMmioAddress(memory::xma_mmio_base)) {
    return;
  }
  auto regs = std::make_shared<FallbackXmaMmioRegs>();
  const bool ok = mem->mmio_registry().RegisterRange(
      memory::xma_mmio_base, memory::xma_mmio_size,
      [regs](std::uint32_t guest_addr) -> std::uint32_t {
        const std::uint32_t reg_idx = (guest_addr - memory::xma_mmio_base) >> 2U;
        return (reg_idx < regs->words.size()) ? regs->words[reg_idx].load(std::memory_order_relaxed)
                                              : 0U;
      },
      [regs](std::uint32_t guest_addr, std::uint32_t value) {
        const std::uint32_t reg_idx = (guest_addr - memory::xma_mmio_base) >> 2U;
        if (reg_idx < regs->words.size()) {
          regs->words[reg_idx].store(value, std::memory_order_relaxed);
        }
      },
      "xma-mmio-fallback");
  if (ok) {
    if (state.xma_context_table_va != 0U &&
        memory::Memory::IsPhysicalMirrorAddress(state.xma_context_table_va)) {
      const std::uint32_t phys =
          memory::Memory::PhysicalMirrorToPhysical(state.xma_context_table_va);
      regs->words[apu::xma_mmio_context_array_ptr >> 2U].store(std::byteswap(phys),
                                                               std::memory_order_relaxed);
    }
    state.fallback_xma_mmio_regs = std::move(regs);
    state.fallback_xma_mmio_registered = true;
  }
}

bool EnsureXmaContextTableAllocatedLocked(KernelState& ks, XboxkrnlState& state,
                                          apu::XmaDecoder* decoder) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    return false;
  }
  if (state.xma_context_table_va != 0U) {
    if (decoder != nullptr && decoder->context_array_ptr() == 0U) {
      decoder->SetContextArrayPtr(state.xma_context_table_va);
    }
    return true;
  }
  if (decoder != nullptr && decoder->context_array_ptr() != 0U) {
    state.xma_context_table_va = decoder->context_array_ptr();
    state.owns_xma_context_table = false;
    return true;
  }

  // Authentic Xbox 360 hardware stores all 320 x 64-byte XMA contexts in a single contiguous
  // 64 KiB-aligned physical RAM table exposed through MMIO 0x7FEA1800 (`ContextArrayAddress`)
  // so retail `xaudio2.lib` can derive `hw_ctx_id = (MmGetPhysicalAddress(ctx) - base) / 64`.
  const auto table_bytes = static_cast<std::uint32_t>(xma_context_count * xma_guest_context_bytes);
  const std::uint32_t table_va = mem->AllocatePhysical(
      table_bytes, memory::guest_page_size_64k, memory::PageAccess::kReadWrite,
      memory::PhysicalMirror::kMirror64K, memory::AllocationFlags{.zero_initialize = true});
  if (table_va == 0U) {
    return false;
  }

  state.xma_context_table_va = table_va;
  state.owns_xma_context_table = true;
  if (decoder != nullptr) {
    decoder->SetContextArrayPtr(table_va);
  } else if (state.fallback_xma_mmio_regs != nullptr) {
    const std::uint32_t phys = memory::Memory::PhysicalMirrorToPhysical(table_va);
    state.fallback_xma_mmio_regs->words[apu::xma_mmio_context_array_ptr >> 2U].store(
        std::byteswap(phys), std::memory_order_relaxed);
  }
  return true;
}

}  // namespace

void UnregisterFallbackXmaMmio(KernelState& ks, const std::shared_ptr<XboxkrnlState>& state) {
  if (!state) {
    return;
  }
  bool should_unregister = false;
  std::uint32_t table_va_to_free = 0U;
  {
    std::scoped_lock lock(state->audio_mutex);
    should_unregister = state->fallback_xma_mmio_registered;
    state->fallback_xma_mmio_registered = false;
    state->fallback_xma_mmio_regs.reset();
    if (state->owns_xma_context_table && state->xma_context_table_va != 0U) {
      table_va_to_free = state->xma_context_table_va;
      state->xma_context_table_va = 0U;
      state->owns_xma_context_table = false;
    }
  }
  if (table_va_to_free != 0U) {
    // Unbind all 320 hardware context pointers BEFORE deallocating the backing physical pages so
    // an active XmaDecoder worker thread can never race teardown.
    if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks);
        decoder != nullptr && decoder->context_array_ptr() == table_va_to_free) {
      decoder->SetContextArrayPtr(0U);
    }
    if (memory::Memory* mem = ks.memory(); mem != nullptr && mem->IsInitialized()) {
      (void)mem->Deallocate(table_va_to_free);
    }
  }
  if (should_unregister) {
    if (memory::Memory* mem = ks.memory(); mem != nullptr && mem->IsInitialized()) {
      (void)mem->mmio_registry().UnregisterRange(memory::xma_mmio_base);
    }
  }
}

// ============================================================================
// XAudio Render Driver & Volume Ordinals
// ============================================================================

void XAudioGetVoiceCategoryVolumeChangeMask(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t out_mask_ptr = ArgGuestAddr(ctx, 1U);
  if (mem == nullptr || !mem->IsInitialized() || out_mask_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  mem->Write<std::uint32_t>(out_mask_ptr, 0U);
  ReturnStatus(ctx, x_status_success);
}

void XAudioGetVoiceCategoryVolume(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t category = ArgU32(ctx, 0U);
  const std::uint32_t out_volume_ptr = ArgGuestAddr(ctx, 1U);
  if (mem == nullptr || !mem->IsInitialized() || out_volume_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const auto state = GetXboxkrnlState(ks);
  float volume = 1.0F;
  {
    std::scoped_lock lock(state->audio_mutex);
    volume = state->voice_category_volumes[category % xaudio_voice_category_count];
  }
  mem->Write<float>(out_volume_ptr, volume);
  ReturnStatus(ctx, x_status_success);
}

void XAudioSetVoiceCategoryVolume(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t category = ArgU32(ctx, 0U);
  const float volume = std::clamp(ArgF32(ctx, 0U), 0.0F, 1.0F);
  const auto state = GetXboxkrnlState(ks);
  {
    std::scoped_lock lock(state->audio_mutex);
    state->voice_category_volumes[category % xaudio_voice_category_count] = volume;
  }
  ReturnStatus(ctx, x_status_success);
}

void XAudioRegisterRenderDriverClient(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t callback_struct_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_index_ptr = ArgGuestAddr(ctx, 1U);

  if (mem == nullptr || !mem->IsInitialized() || callback_struct_ptr == 0U || out_index_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  apu::IAudioSystem* apu = ks.audio_system();
  if (apu == nullptr) {
    ReturnStatus(ctx, x_status_unsuccessful);
    return;
  }

  const auto callback_routine = mem->Read<std::uint32_t>(callback_struct_ptr + 0U);
  const auto callback_arg = mem->Read<std::uint32_t>(callback_struct_ptr + 4U);

  // On Xbox 360 hardware, XAudioRegisterRenderDriverClient stores callback_arg in a persistent
  // 4-byte guest context cell and passes the guest pointer to that cell (r3 = &callback_arg) to
  // callback_routine(void* pContext). Retail XAudio2 callbacks immediately dereference r3 via
  // `lwz r3, 0(r3)` to recover the CEngine* / mastering voice instance pointer.
  const std::uint32_t context_cell_va = ks.AllocateKernelMemory(sizeof(std::uint32_t), 4U);
  if (context_cell_va == 0U) {
    ReturnStatus(ctx, x_status_no_memory);
    return;
  }
  mem->Write<std::uint32_t>(context_cell_va, callback_arg);

  const auto state = GetXboxkrnlState(ks);
  KernelState* ks_ptr = &ks;
  std::weak_ptr<XboxkrnlState> weak_state = state;

  apu::AudioClientCallback host_cb;
  if (callback_routine != 0U) {
    host_cb = [ks_ptr, weak_state = std::move(weak_state),
               callback_routine](std::uint32_t context_ptr) {
      const auto strong_state = weak_state.lock();
      if (!strong_state || !ks_ptr->IsInitialized() || ks_ptr->IsShuttingDown()) {
        return;
      }
      ks_ptr->QueueDpc(callback_routine, context_ptr);
    };
  }

  std::uint32_t client_index = 0U;
  if (!apu->RegisterClient(std::move(host_cb), context_cell_va, &client_index)) {
    ks.FreeKernelMemory(context_cell_va);
    ReturnStatus(ctx, x_status_no_memory);
    return;
  }

  {
    std::scoped_lock lock(state->audio_mutex);
    state->audio_client_context_cells.insert_or_assign(client_index, context_cell_va);
    EnsureFallbackXmaMmioRegisteredLocked(ks, *state);
    if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks); decoder != nullptr) {
      (void)EnsureXmaContextTableAllocatedLocked(ks, *state, decoder);
    }
  }

  mem->Write<std::uint32_t>(out_index_ptr, client_index);
  ReturnStatus(ctx, x_status_success);
}

void XAudioUnregisterRenderDriverClient(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t client_index = ArgU32(ctx, 0U);
  apu::IAudioSystem* apu = ks.audio_system();
  if (apu == nullptr) {
    ReturnStatus(ctx, x_status_unsuccessful);
    return;
  }
  if (!apu->UnregisterClient(client_index)) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  std::uint32_t cell_va = 0U;
  {
    const auto state = GetXboxkrnlState(ks);
    std::scoped_lock lock(state->audio_mutex);
    if (const auto it = state->audio_client_context_cells.find(client_index);
        it != state->audio_client_context_cells.end()) {
      cell_va = it->second;
      state->audio_client_context_cells.erase(it);
    }
  }
  if (cell_va != 0U) {
    ks.FreeKernelMemory(cell_va);
  }
  ReturnStatus(ctx, x_status_success);
}

void XAudioSubmitRenderDriverFrame(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t client_index = ArgU32(ctx, 0U);
  const std::uint32_t samples_ptr = ArgGuestAddr(ctx, 1U);
  apu::IAudioSystem* apu = ks.audio_system();
  if (apu == nullptr) {
    ReturnStatus(ctx, x_status_unsuccessful);
    return;
  }
  ReturnStatus(ctx, apu->SubmitFrame(client_index, samples_ptr) ? x_status_success
                                                                : x_status_invalid_parameter);
}

void XAudioGetSpeakerConfig(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t out_config_ptr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || out_config_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  const std::uint32_t config = (ks.audio_system() != nullptr)
                                   ? ks.audio_system()->GetSpeakerConfig()
                                   : apu::default_speaker_config;
  mem->Write<std::uint32_t>(out_config_ptr, config);
  ReturnStatus(ctx, x_status_success);
}

// ============================================================================
// XMA Hardware Context Ordinals (Live XmaDecoder + Phase 3 NullAudioSystem Fallback)
// ============================================================================

void XMACreateContext(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t out_context_ptr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || out_context_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  EnsureFallbackXmaMmioRegisteredLocked(ks, *state);
  const bool have_physical_table = EnsureXmaContextTableAllocatedLocked(ks, *state, decoder);
  for (std::uint32_t idx = 0U; idx < xma_context_count; ++idx) {
    XmaContextRecord& rec = state->xma_contexts[idx];
    if (!rec.allocated) {
      std::uint32_t guest_ptr = 0U;
      if (have_physical_table) {
        guest_ptr = state->xma_context_table_va + (idx * xma_guest_context_bytes);
        mem->ZeroGuest(guest_ptr, xma_guest_context_bytes);
      } else if (rec.guest_context_ptr != 0U) {
        guest_ptr = rec.guest_context_ptr;
        mem->ZeroGuest(guest_ptr, xma_guest_context_bytes);
      } else {
        guest_ptr = ks.AllocateKernelMemory(xma_guest_context_bytes, 64U);
        if (guest_ptr == 0U) {
          ReturnStatus(ctx, x_status_no_memory);
          return;
        }
      }
      rec = XmaContextRecord{};
      rec.allocated = true;
      rec.guest_context_ptr = guest_ptr;
      state->xma_ptr_to_index[guest_ptr] = idx;
      if (decoder != nullptr) {
        (void)decoder->BindContextGuestPtr(idx, guest_ptr);
        (void)decoder->ClearContext(idx);
      }
      mem->Write<std::uint32_t>(out_context_ptr, guest_ptr);
      ReturnStatus(ctx, x_status_success);
      return;
    }
  }

  ReturnStatus(ctx, x_status_no_memory);
}

void XMAInitializeContext(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t init_ptr = ArgGuestAddr(ctx, 1U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);

  if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks); decoder != nullptr) {
    if (mem == nullptr || !mem->IsInitialized()) {
      ReturnStatus(ctx, x_status_invalid_parameter);
      return;
    }
    const auto idx = FindLiveXmaContextIndexLocked(*state, *decoder, context_ptr);
    if (!idx.has_value()) {
      ReturnStatus(ctx, x_status_invalid_parameter);
      return;
    }
    (void)decoder->ClearContext(*idx);
    apu::XmaContextData data{};
    if (init_ptr != 0U && mem->QueryProtect(init_ptr) != memory::PageAccess::kNoAccess &&
        mem->QueryProtect(init_ptr + 0x28U) != memory::PageAccess::kNoAccess) {
      data.input_buffer_0_ptr = mem->Read<std::uint32_t>(init_ptr + 0x00U);
      data.input_buffer_0_packet_count =
          static_cast<std::uint16_t>(mem->Read<std::uint32_t>(init_ptr + 0x04U) & 0x0FFFU);
      data.input_buffer_1_ptr = mem->Read<std::uint32_t>(init_ptr + 0x08U);
      data.input_buffer_1_packet_count =
          static_cast<std::uint16_t>(mem->Read<std::uint32_t>(init_ptr + 0x0CU) & 0x0FFFU);
      data.input_buffer_read_offset = mem->Read<std::uint32_t>(init_ptr + 0x10U) & 0x03FFFFFFU;
      data.output_buffer_ptr = mem->Read<std::uint32_t>(init_ptr + 0x14U);
      data.output_buffer_block_count =
          static_cast<std::uint8_t>(mem->Read<std::uint32_t>(init_ptr + 0x18U) & 0x1FU);
      data.subframe_decode_count =
          static_cast<std::uint8_t>(mem->Read<std::uint32_t>(init_ptr + 0x20U) & 0x0FU);
      data.is_stereo = (mem->Read<std::uint32_t>(init_ptr + 0x24U) >= 2U);
      data.sample_rate = NormalizeXmaSampleRateCode(mem->Read<std::uint32_t>(init_ptr + 0x28U));
      if (mem->QueryProtect(init_ptr + 0x37U) != memory::PageAccess::kNoAccess) {
        data.loop_start = mem->Read<std::uint32_t>(init_ptr + 0x2CU) & 0x03FFFFFFU;
        data.loop_end = mem->Read<std::uint32_t>(init_ptr + 0x30U) & 0x03FFFFFFU;
        data.loop_count = mem->Read<std::uint8_t>(init_ptr + 0x34U);
        data.loop_subframe_end =
            static_cast<std::uint8_t>(mem->Read<std::uint8_t>(init_ptr + 0x35U) & 0x03U);
        data.loop_subframe_start =
            static_cast<std::uint8_t>(mem->Read<std::uint8_t>(init_ptr + 0x36U) & 0x07U);
      }
      data.StoreToGuest(*mem, context_ptr);
    }
    if (XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr); rec != nullptr) {
      rec->enabled = false;
      rec->input_buf0_valid = false;
      rec->input_buf1_valid = false;
      rec->output_buf_valid = false;
      rec->input_read_offset = data.input_buffer_read_offset;
      rec->output_read_offset = 0U;
      rec->output_write_offset = 0U;
      rec->loop_start = data.loop_start;
      rec->loop_end = data.loop_end;
      rec->loop_count = data.loop_count;
      rec->loop_subframe_end = data.loop_subframe_end;
      rec->loop_subframe_skip = data.loop_subframe_start;
    }
    ReturnStatus(ctx, x_status_success);
    return;
  }

  XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr);
  if (rec == nullptr) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  rec->enabled = false;
  rec->input_buf0_valid = false;
  rec->input_buf1_valid = false;
  rec->output_buf_valid = false;
  rec->input_read_offset = 0U;
  rec->output_read_offset = 0U;
  rec->output_write_offset = 0U;
  ReturnStatus(ctx, x_status_success);
}

void XMAReleaseContext(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);

  if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks); decoder != nullptr) {
    const auto idx = FindLiveXmaContextIndexLocked(*state, *decoder, context_ptr);
    if (!idx.has_value()) {
      ReturnStatus(ctx, x_status_invalid_parameter);
      return;
    }
    (void)decoder->ClearContext(*idx);
    // Rebind slot `*idx` back to its canonical guest context-table address so subsequent
    // XMAEnableContext/XMAIsInputBuffer* lookups via context array offsets remain valid.
    const std::uint32_t rebound_va =
        (state->xma_context_table_va != 0U)
            ? (state->xma_context_table_va + (*idx * xma_guest_context_bytes))
            : 0U;
    (void)decoder->BindContextGuestPtr(*idx, rebound_va);
    if (XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr); rec != nullptr) {
      rec->allocated = false;
      rec->enabled = false;
      rec->input_buf0_valid = false;
      rec->input_buf1_valid = false;
      rec->output_buf_valid = false;
    }
    ReturnStatus(ctx, x_status_success);
    return;
  }

  XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr);
  if (rec == nullptr) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  rec->allocated = false;
  rec->enabled = false;
  rec->input_buf0_valid = false;
  rec->input_buf1_valid = false;
  rec->output_buf_valid = false;
  ReturnStatus(ctx, x_status_success);
}

void XMAEnableContext(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);

  if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks); decoder != nullptr) {
    const auto idx = FindLiveXmaContextIndexLocked(*state, *decoder, context_ptr);
    if (!idx.has_value()) {
      ReturnStatus(ctx, x_status_invalid_parameter);
      return;
    }
    (void)decoder->EnableContext(*idx);
    if (XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr); rec != nullptr) {
      rec->enabled = true;
    }
    ReturnStatus(ctx, x_status_success);
    return;
  }

  XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr);
  if (rec == nullptr) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  rec->enabled = true;
  // Headless Phase 3 stub marks pending input buffers consumed immediately so polling titles
  // never hang waiting on hardware XMA decoding (NullAudioSystem fallback).
  rec->input_buf0_valid = false;
  rec->input_buf1_valid = false;
  ReturnStatus(ctx, x_status_success);
}

void XMADisableContext(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);

  if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks); decoder != nullptr) {
    const auto idx = FindLiveXmaContextIndexLocked(*state, *decoder, context_ptr);
    if (!idx.has_value()) {
      ReturnStatus(ctx, x_status_invalid_parameter);
      return;
    }
    (void)decoder->DisableContext(*idx);
    if (XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr); rec != nullptr) {
      rec->enabled = false;
    }
    ReturnStatus(ctx, x_status_success);
    return;
  }

  XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr);
  if (rec == nullptr) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  rec->enabled = false;
  ReturnStatus(ctx, x_status_success);
}

void XMAGetOutputBufferWriteOffset(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);

  if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks); decoder != nullptr) {
    memory::Memory* mem = ks.memory();
    if (mem != nullptr && mem->IsInitialized() &&
        FindLiveXmaContextIndexLocked(*state, *decoder, context_ptr).has_value()) {
      const apu::XmaContextData data = apu::XmaContextData::LoadFromGuest(*mem, context_ptr);
      ReturnU32(ctx, data.output_buffer_write_offset);
      return;
    }
    ReturnU32(ctx, 0U);
    return;
  }

  const XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr);
  ReturnU32(ctx, (rec != nullptr) ? rec->output_write_offset : 0U);
}

void XMASetOutputBufferReadOffset(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t offset = ArgU32(ctx, 1U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);

  if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks); decoder != nullptr) {
    memory::Memory* mem = ks.memory();
    if (mem != nullptr && mem->IsInitialized()) {
      if (const auto idx = FindLiveXmaContextIndexLocked(*state, *decoder, context_ptr);
          idx.has_value()) {
        MutateLiveXmaContextDataLocked(
            *mem, *decoder, *idx, context_ptr, [offset](apu::XmaContextData& data) {
              data.output_buffer_read_offset = static_cast<std::uint8_t>(offset & 0x1FU);
            });
      }
    }
    ReturnStatus(ctx, x_status_success);
    return;
  }

  if (XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr); rec != nullptr) {
    rec->output_read_offset = offset;
  }
  ReturnStatus(ctx, x_status_success);
}

void XMAGetOutputBufferReadOffset(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);

  if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks); decoder != nullptr) {
    memory::Memory* mem = ks.memory();
    if (mem != nullptr && mem->IsInitialized() &&
        FindLiveXmaContextIndexLocked(*state, *decoder, context_ptr).has_value()) {
      const apu::XmaContextData data = apu::XmaContextData::LoadFromGuest(*mem, context_ptr);
      ReturnU32(ctx, data.output_buffer_read_offset);
      return;
    }
    ReturnU32(ctx, 0U);
    return;
  }

  const XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr);
  ReturnU32(ctx, (rec != nullptr) ? rec->output_read_offset : 0U);
}

void XMASetOutputBufferValid(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);

  if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks); decoder != nullptr) {
    memory::Memory* mem = ks.memory();
    if (mem != nullptr && mem->IsInitialized()) {
      if (const auto idx = FindLiveXmaContextIndexLocked(*state, *decoder, context_ptr);
          idx.has_value()) {
        MutateLiveXmaContextDataLocked(
            *mem, *decoder, *idx, context_ptr,
            [](apu::XmaContextData& data) { data.output_buffer_valid = true; });
      }
    }
    ReturnStatus(ctx, x_status_success);
    return;
  }

  if (XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr); rec != nullptr) {
    rec->output_buf_valid = true;
  }
  ReturnStatus(ctx, x_status_success);
}

void XMAIsOutputBufferValid(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);

  if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks); decoder != nullptr) {
    memory::Memory* mem = ks.memory();
    if (mem != nullptr && mem->IsInitialized() &&
        FindLiveXmaContextIndexLocked(*state, *decoder, context_ptr).has_value()) {
      const apu::XmaContextData data = apu::XmaContextData::LoadFromGuest(*mem, context_ptr);
      ReturnBool(ctx, data.output_buffer_valid);
      return;
    }
    ReturnBool(ctx, false);
    return;
  }

  const XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr);
  ReturnBool(ctx, (rec != nullptr) && rec->output_buf_valid);
}

void XMASetInputBuffer0Valid(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);

  if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks); decoder != nullptr) {
    memory::Memory* mem = ks.memory();
    if (mem != nullptr && mem->IsInitialized()) {
      if (const auto idx = FindLiveXmaContextIndexLocked(*state, *decoder, context_ptr);
          idx.has_value()) {
        MutateLiveXmaContextDataLocked(
            *mem, *decoder, *idx, context_ptr,
            [](apu::XmaContextData& data) { data.input_buffer_0_valid = true; });
      }
    }
    ReturnStatus(ctx, x_status_success);
    return;
  }

  if (XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr); rec != nullptr) {
    rec->input_buf0_valid = !rec->enabled;
  }
  ReturnStatus(ctx, x_status_success);
}

void XMAIsInputBuffer0Valid(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);

  if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks); decoder != nullptr) {
    memory::Memory* mem = ks.memory();
    if (mem != nullptr && mem->IsInitialized() &&
        FindLiveXmaContextIndexLocked(*state, *decoder, context_ptr).has_value()) {
      const apu::XmaContextData data = apu::XmaContextData::LoadFromGuest(*mem, context_ptr);
      ReturnBool(ctx, data.input_buffer_0_valid);
      return;
    }
    ReturnBool(ctx, false);
    return;
  }

  const XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr);
  ReturnBool(ctx, (rec != nullptr) && rec->input_buf0_valid);
}

void XMASetInputBuffer1Valid(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);

  if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks); decoder != nullptr) {
    memory::Memory* mem = ks.memory();
    if (mem != nullptr && mem->IsInitialized()) {
      if (const auto idx = FindLiveXmaContextIndexLocked(*state, *decoder, context_ptr);
          idx.has_value()) {
        MutateLiveXmaContextDataLocked(
            *mem, *decoder, *idx, context_ptr,
            [](apu::XmaContextData& data) { data.input_buffer_1_valid = true; });
      }
    }
    ReturnStatus(ctx, x_status_success);
    return;
  }

  if (XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr); rec != nullptr) {
    rec->input_buf1_valid = !rec->enabled;
  }
  ReturnStatus(ctx, x_status_success);
}

void XMAIsInputBuffer1Valid(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);

  if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks); decoder != nullptr) {
    memory::Memory* mem = ks.memory();
    if (mem != nullptr && mem->IsInitialized() &&
        FindLiveXmaContextIndexLocked(*state, *decoder, context_ptr).has_value()) {
      const apu::XmaContextData data = apu::XmaContextData::LoadFromGuest(*mem, context_ptr);
      ReturnBool(ctx, data.input_buffer_1_valid);
      return;
    }
    ReturnBool(ctx, false);
    return;
  }

  const XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr);
  ReturnBool(ctx, (rec != nullptr) && rec->input_buf1_valid);
}

void XMASetInputBuffer0(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t buffer_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t packet_count = ArgU32(ctx, 2U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);

  if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks); decoder != nullptr) {
    memory::Memory* mem = ks.memory();
    if (mem != nullptr && mem->IsInitialized()) {
      if (const auto idx = FindLiveXmaContextIndexLocked(*state, *decoder, context_ptr);
          idx.has_value()) {
        MutateLiveXmaContextDataLocked(
            *mem, *decoder, *idx, context_ptr, [buffer_ptr, packet_count](apu::XmaContextData& d) {
              d.input_buffer_0_ptr = buffer_ptr;
              d.input_buffer_0_packet_count = static_cast<std::uint16_t>(packet_count & 0x0FFFU);
              d.input_buffer_0_valid = true;
            });
      }
    }
    ReturnStatus(ctx, x_status_success);
    return;
  }

  if (XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr); rec != nullptr) {
    rec->input_buf0_ptr = buffer_ptr;
    rec->input_buf0_size = packet_count;
    rec->input_buf0_valid = !rec->enabled;
  }
  ReturnStatus(ctx, x_status_success);
}

void XMASetInputBuffer1(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t buffer_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t packet_count = ArgU32(ctx, 2U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);

  if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks); decoder != nullptr) {
    memory::Memory* mem = ks.memory();
    if (mem != nullptr && mem->IsInitialized()) {
      if (const auto idx = FindLiveXmaContextIndexLocked(*state, *decoder, context_ptr);
          idx.has_value()) {
        MutateLiveXmaContextDataLocked(
            *mem, *decoder, *idx, context_ptr, [buffer_ptr, packet_count](apu::XmaContextData& d) {
              d.input_buffer_1_ptr = buffer_ptr;
              d.input_buffer_1_packet_count = static_cast<std::uint16_t>(packet_count & 0x0FFFU);
              d.input_buffer_1_valid = true;
            });
      }
    }
    ReturnStatus(ctx, x_status_success);
    return;
  }

  if (XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr); rec != nullptr) {
    rec->input_buf1_ptr = buffer_ptr;
    rec->input_buf1_size = packet_count;
    rec->input_buf1_valid = !rec->enabled;
  }
  ReturnStatus(ctx, x_status_success);
}

void XMAGetPacketMetadata(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks); decoder != nullptr) {
    memory::Memory* mem = ks.memory();
    const auto state = GetXboxkrnlState(ks);
    std::scoped_lock lock(state->audio_mutex);
    if (mem != nullptr && mem->IsInitialized() &&
        FindLiveXmaContextIndexLocked(*state, *decoder, context_ptr).has_value()) {
      const apu::XmaContextData data = apu::XmaContextData::LoadFromGuest(*mem, context_ptr);
      const std::uint32_t raw_buf_ptr =
          (data.current_buffer == 0U) ? data.input_buffer_0_ptr : data.input_buffer_1_ptr;
      const std::uint32_t buf_ptr =
          (raw_buf_ptr != 0U && raw_buf_ptr < memory::physical_ram_size &&
           !mem->shadow_page_table().LoadAddress(raw_buf_ptr).IsAllocated())
              ? memory::Memory::PhysicalToVirtualMirror(raw_buf_ptr,
                                                        memory::PhysicalMirror::kMirror64K)
              : raw_buf_ptr;
      const std::uint32_t pkt_cnt = (data.current_buffer == 0U) ? data.input_buffer_0_packet_count
                                                                : data.input_buffer_1_packet_count;
      const std::uint32_t pkt_idx = data.input_buffer_read_offset / apu::xma_packet_size_bits;
      if (buf_ptr != 0U && pkt_idx < pkt_cnt) {
        const std::uint32_t pkt_addr = buf_ptr + (pkt_idx * apu::xma_packet_size_bytes);
        if (mem->QueryProtect(pkt_addr) != memory::PageAccess::kNoAccess) {
          const apu::XmaPacketHeader hdr =
              apu::ParseXmaPacketHeader(mem->Read<std::uint32_t>(pkt_addr));
          ReturnU32(ctx, hdr.packet_metadata);
          return;
        }
      }
    }
  }
  ReturnU32(ctx, 0U);
}

void XMABlockWhileInUse(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks); decoder != nullptr) {
    const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
    const auto state = GetXboxkrnlState(ks);
    std::optional<std::uint32_t> idx;
    {
      std::scoped_lock lock(state->audio_mutex);
      idx = FindLiveXmaContextIndexLocked(*state, *decoder, context_ptr);
    }
    if (idx.has_value()) {
      if (const apu::XmaContext* xma_ctx = decoder->context(*idx); xma_ctx != nullptr) {
        // Acquiring and releasing the context mutex synchronizes with any in-flight Work() pass.
        (void)xma_ctx->is_enabled();
      }
    }
  }
  ReturnStatus(ctx, x_status_success);
}

void XMASetLoopData(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t loop_data_ptr = ArgGuestAddr(ctx, 1U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);

  if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks); decoder != nullptr) {
    if (mem != nullptr && mem->IsInitialized() && loop_data_ptr != 0U &&
        mem->QueryProtect(loop_data_ptr) != memory::PageAccess::kNoAccess) {
      if (const auto idx = FindLiveXmaContextIndexLocked(*state, *decoder, context_ptr);
          idx.has_value()) {
        const auto loop_start = mem->Read<std::uint32_t>(loop_data_ptr + 0U);
        const auto loop_end = mem->Read<std::uint32_t>(loop_data_ptr + 4U);
        const auto loop_count = mem->Read<std::uint8_t>(loop_data_ptr + 8U);
        const auto loop_subframe_end = mem->Read<std::uint8_t>(loop_data_ptr + 9U);
        const auto loop_subframe_skip = mem->Read<std::uint8_t>(loop_data_ptr + 10U);
        MutateLiveXmaContextDataLocked(
            *mem, *decoder, *idx, context_ptr, [&](apu::XmaContextData& data) {
              data.loop_start = loop_start & 0x03FFFFFFU;
              data.loop_end = loop_end & 0x03FFFFFFU;
              data.loop_count = loop_count;
              data.loop_subframe_end = static_cast<std::uint8_t>(loop_subframe_end & 0x03U);
              data.loop_subframe_start = static_cast<std::uint8_t>(loop_subframe_skip & 0x07U);
            });
      }
    }
    ReturnStatus(ctx, x_status_success);
    return;
  }

  if (XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr);
      rec != nullptr && loop_data_ptr != 0U && mem != nullptr && mem->IsInitialized()) {
    rec->loop_start = mem->Read<std::uint32_t>(loop_data_ptr + 0U);
    rec->loop_end = mem->Read<std::uint32_t>(loop_data_ptr + 4U);
    rec->loop_count = mem->Read<std::uint8_t>(loop_data_ptr + 8U);
    rec->loop_subframe_end = mem->Read<std::uint8_t>(loop_data_ptr + 9U);
    rec->loop_subframe_skip = mem->Read<std::uint8_t>(loop_data_ptr + 10U);
  }
  ReturnStatus(ctx, x_status_success);
}

void XMASetInputBufferReadOffset(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t bit_offset = ArgU32(ctx, 1U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);

  if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks); decoder != nullptr) {
    memory::Memory* mem = ks.memory();
    if (mem != nullptr && mem->IsInitialized()) {
      if (const auto idx = FindLiveXmaContextIndexLocked(*state, *decoder, context_ptr);
          idx.has_value()) {
        MutateLiveXmaContextDataLocked(*mem, *decoder, *idx, context_ptr,
                                       [bit_offset](apu::XmaContextData& data) {
                                         data.input_buffer_read_offset = bit_offset & 0x03FFFFFFU;
                                       });
      }
    }
    ReturnStatus(ctx, x_status_success);
    return;
  }

  if (XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr); rec != nullptr) {
    rec->input_read_offset = bit_offset;
  }
  ReturnStatus(ctx, x_status_success);
}

void XMAGetInputBufferReadOffset(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);

  if (apu::XmaDecoder* decoder = GetLiveXmaDecoder(ks); decoder != nullptr) {
    memory::Memory* mem = ks.memory();
    if (mem != nullptr && mem->IsInitialized() &&
        FindLiveXmaContextIndexLocked(*state, *decoder, context_ptr).has_value()) {
      const apu::XmaContextData data = apu::XmaContextData::LoadFromGuest(*mem, context_ptr);
      ReturnU32(ctx, data.input_buffer_read_offset);
      return;
    }
    ReturnU32(ctx, 0U);
    return;
  }

  const XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr);
  ReturnU32(ctx, (rec != nullptr) ? rec->input_read_offset : 0U);
}

void XAudioEnableDucker(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const bool enable = ArgU32(ctx, 0U) != 0U;
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  state->audio_ducker_enabled = enable;
  ReturnStatus(ctx, x_status_success);
}

void XAudioGetDuckerLevel(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || out_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  mem->Write<std::uint32_t>(out_ptr, std::bit_cast<std::uint32_t>(state->audio_ducker_level));
  ReturnStatus(ctx, x_status_success);
}

void XAudioGetDuckerThreshold(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || out_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  mem->Write<std::uint32_t>(out_ptr, std::bit_cast<std::uint32_t>(state->audio_ducker_threshold));
  ReturnStatus(ctx, x_status_success);
}

void XAudioGetDuckerAttackTime(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || out_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  mem->Write<std::uint16_t>(out_ptr, state->audio_ducker_attack_time_ms);
  ReturnStatus(ctx, x_status_success);
}

void XAudioGetDuckerReleaseTime(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || out_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  mem->Write<std::uint16_t>(out_ptr, state->audio_ducker_release_time_ms);
  ReturnStatus(ctx, x_status_success);
}

void XAudioGetDuckerHoldTime(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || out_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  mem->Write<std::uint16_t>(out_ptr, state->audio_ducker_hold_time_ms);
  ReturnStatus(ctx, x_status_success);
}

}  // namespace xello::kernel::xboxkrnl
