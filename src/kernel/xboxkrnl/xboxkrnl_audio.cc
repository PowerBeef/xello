// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/apu/audio_system.h"
#include "xmetal/base/logging.h"
#include "xmetal/kernel/hle_abi.h"
#include "xmetal/kernel/xboxkrnl.h"
#include "xmetal/memory/memory.h"

#include "xboxkrnl_internal.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>

namespace xmetal::kernel::xboxkrnl {

namespace {

// Strict subsystem boundary: xboxkrnl_audio.cc interacts with the APU exclusively via
// xmetal::apu::IAudioSystem (zero CoreAudio / AudioToolbox / Obj-C headers).

inline constexpr std::uint32_t xma_guest_context_bytes = 64U;

[[nodiscard]] XmaContextRecord* FindXmaContextLocked(XboxkrnlState& state,
                                                     std::uint32_t context_ptr) noexcept {
  const auto it = state.xma_ptr_to_index.find(context_ptr);
  if (it == state.xma_ptr_to_index.end() || it->second >= xma_context_count) {
    return nullptr;
  }
  XmaContextRecord& rec = state.xma_contexts[it->second];
  return rec.allocated ? &rec : nullptr;
}

}  // namespace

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

  const auto state = GetXboxkrnlState(ks);
  KernelState* ks_ptr = &ks;
  std::weak_ptr<XboxkrnlState> weak_state = state;

  apu::AudioClientCallback host_cb;
  if (callback_routine != 0U) {
    host_cb = [ks_ptr, weak_state = std::move(weak_state),
               callback_routine](std::uint32_t context_ptr) {
      if (weak_state.expired() || !ks_ptr->IsInitialized() || ks_ptr->IsShuttingDown()) {
        return;
      }
      ks_ptr->QueueDpc(callback_routine, context_ptr);
    };
  }

  std::uint32_t client_index = 0U;
  if (!apu->RegisterClient(std::move(host_cb), callback_arg, &client_index)) {
    ReturnStatus(ctx, x_status_no_memory);
    return;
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
  ReturnStatus(ctx,
               apu->UnregisterClient(client_index) ? x_status_success : x_status_invalid_parameter);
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
// XMA Hardware Context Stubs (320-Context Clean-Room State Machine for Phase 3)
// ============================================================================

void XMACreateContext(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t out_context_ptr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || out_context_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  for (std::uint32_t idx = 0U; idx < xma_context_count; ++idx) {
    XmaContextRecord& rec = state->xma_contexts[idx];
    if (!rec.allocated) {
      if (rec.guest_context_ptr == 0U) {
        rec.guest_context_ptr = ks.AllocateKernelMemory(xma_guest_context_bytes, 64U);
        if (rec.guest_context_ptr == 0U) {
          ReturnStatus(ctx, x_status_no_memory);
          return;
        }
      } else {
        mem->ZeroGuest(rec.guest_context_ptr, xma_guest_context_bytes);
      }
      const std::uint32_t guest_ptr = rec.guest_context_ptr;
      rec = XmaContextRecord{};
      rec.allocated = true;
      rec.guest_context_ptr = guest_ptr;
      state->xma_ptr_to_index[guest_ptr] = idx;
      mem->Write<std::uint32_t>(out_context_ptr, guest_ptr);
      ReturnStatus(ctx, x_status_success);
      return;
    }
  }

  ReturnStatus(ctx, x_status_no_memory);
}

void XMAInitializeContext(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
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
  XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr);
  if (rec == nullptr) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  rec->enabled = true;
  // Headless Phase 3 stub marks pending input buffers consumed immediately so polling titles
  // never hang waiting on hardware XMA decoding (Phase 6 wires ffmpeg-xma).
  rec->input_buf0_valid = false;
  rec->input_buf1_valid = false;
  ReturnStatus(ctx, x_status_success);
}

void XMADisableContext(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  XmaContextRecord* rec = FindXmaContextLocked(*state, context_ptr);
  if (rec == nullptr) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  rec->enabled = false;
  ReturnStatus(ctx, x_status_success);
}

void XMAGetOutputBufferWriteOffset(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  const XmaContextRecord* rec = FindXmaContextLocked(*state, ArgGuestAddr(ctx, 0U));
  ReturnU32(ctx, (rec != nullptr) ? rec->output_write_offset : 0U);
}

void XMASetOutputBufferReadOffset(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  if (XmaContextRecord* rec = FindXmaContextLocked(*state, ArgGuestAddr(ctx, 0U)); rec != nullptr) {
    rec->output_read_offset = ArgU32(ctx, 1U);
  }
  ReturnStatus(ctx, x_status_success);
}

void XMAGetOutputBufferReadOffset(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  const XmaContextRecord* rec = FindXmaContextLocked(*state, ArgGuestAddr(ctx, 0U));
  ReturnU32(ctx, (rec != nullptr) ? rec->output_read_offset : 0U);
}

void XMASetOutputBufferValid(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  if (XmaContextRecord* rec = FindXmaContextLocked(*state, ArgGuestAddr(ctx, 0U)); rec != nullptr) {
    rec->output_buf_valid = true;
  }
  ReturnStatus(ctx, x_status_success);
}

void XMAIsOutputBufferValid(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  const XmaContextRecord* rec = FindXmaContextLocked(*state, ArgGuestAddr(ctx, 0U));
  ReturnBool(ctx, (rec != nullptr) && rec->output_buf_valid);
}

void XMASetInputBuffer0Valid(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  if (XmaContextRecord* rec = FindXmaContextLocked(*state, ArgGuestAddr(ctx, 0U)); rec != nullptr) {
    rec->input_buf0_valid = !rec->enabled;
  }
  ReturnStatus(ctx, x_status_success);
}

void XMAIsInputBuffer0Valid(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  const XmaContextRecord* rec = FindXmaContextLocked(*state, ArgGuestAddr(ctx, 0U));
  ReturnBool(ctx, (rec != nullptr) && rec->input_buf0_valid);
}

void XMASetInputBuffer1Valid(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  if (XmaContextRecord* rec = FindXmaContextLocked(*state, ArgGuestAddr(ctx, 0U)); rec != nullptr) {
    rec->input_buf1_valid = !rec->enabled;
  }
  ReturnStatus(ctx, x_status_success);
}

void XMAIsInputBuffer1Valid(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  const XmaContextRecord* rec = FindXmaContextLocked(*state, ArgGuestAddr(ctx, 0U));
  ReturnBool(ctx, (rec != nullptr) && rec->input_buf1_valid);
}

void XMASetInputBuffer0(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  if (XmaContextRecord* rec = FindXmaContextLocked(*state, ArgGuestAddr(ctx, 0U)); rec != nullptr) {
    rec->input_buf0_ptr = ArgGuestAddr(ctx, 1U);
    rec->input_buf0_size = ArgU32(ctx, 2U);
    rec->input_buf0_valid = !rec->enabled;
  }
  ReturnStatus(ctx, x_status_success);
}

void XMASetInputBuffer1(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  if (XmaContextRecord* rec = FindXmaContextLocked(*state, ArgGuestAddr(ctx, 0U)); rec != nullptr) {
    rec->input_buf1_ptr = ArgGuestAddr(ctx, 1U);
    rec->input_buf1_size = ArgU32(ctx, 2U);
    rec->input_buf1_valid = !rec->enabled;
  }
  ReturnStatus(ctx, x_status_success);
}

void XMAGetPacketMetadata(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, 0U);
}

void XMABlockWhileInUse(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnStatus(ctx, x_status_success);
}

void XMASetLoopData(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t context_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t loop_data_ptr = ArgGuestAddr(ctx, 1U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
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
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  if (XmaContextRecord* rec = FindXmaContextLocked(*state, ArgGuestAddr(ctx, 0U)); rec != nullptr) {
    rec->input_read_offset = ArgU32(ctx, 1U);
  }
  ReturnStatus(ctx, x_status_success);
}

void XMAGetInputBufferReadOffset(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->audio_mutex);
  const XmaContextRecord* rec = FindXmaContextLocked(*state, ArgGuestAddr(ctx, 0U));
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

}  // namespace xmetal::kernel::xboxkrnl
