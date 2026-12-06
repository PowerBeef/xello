// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/hle_abi.h"

#include "xello/base/logging.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/a64_exception_handler.h"
#include "xello/cpu/a64/a64_reservation.h"
#include "xello/cpu/hir/hir_builder.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xthread.h"

#include <algorithm>
#include <array>
#include <csetjmp>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>

namespace xello::kernel {

extern "C" void XelloCooperativeJitUnwind() noexcept {
  cpu::a64::ActiveGuestThreadState* state = cpu::a64::A64ExceptionHandler::CurrentThreadState();
  if (state != nullptr && state->has_recovery_jmp && state->recovery_jmp != nullptr) {
    state->unwinding_for_termination = true;
    if (state->ctx != nullptr) {
      state->ctx->scratch_u32 = 0U;
      (void)cpu::a64::ReleaseActiveReservation(state->ctx);
    }
    state->last_fault = cpu::a64::GuestFaultRecord{};
    ::siglongjmp(*state->recovery_jmp, 1);
  }
}

namespace {

[[nodiscard]] std::string MakeOrdinalKey(std::string_view norm_lib, std::uint16_t ordinal) {
  std::string key;
  key.reserve(norm_lib.size() + 8U);
  key.append(norm_lib);
  key.push_back('#');
  key.append(std::to_string(ordinal));
  return key;
}

}  // namespace

// Opt-in bring-up diagnostics: `XELLO_HLE_TRACE=1` logs every dispatched HLE call (guest thread,
// LR, r3..r8 in, r3 out); `XELLO_HLE_TRACE=2` logs non-noisy HLE calls (filtering inner-loop
// critical section / TLS / IRQL / 5.33 ms audio pump calls for multi-second retail traces).
// Read once per process; zero cost on the hot path when unset.
namespace {
[[nodiscard]] int GetHleTraceMode() noexcept {
  static const int mode = []() noexcept {
    const char* env = std::getenv("XELLO_HLE_TRACE");
    if (env == nullptr || env[0] == '\0' || env[0] == '0') {
      return 0;
    }
    return (env[0] == '2') ? 2 : 1;
  }();
  return mode;
}

[[nodiscard]] bool IsHighFrequencyNoisyHleCall(std::string_view name) noexcept {
  return name == "RtlEnterCriticalSection" || name == "RtlLeaveCriticalSection" ||
         name == "RtlTryEnterCriticalSection" || name == "KeGetCurrentProcessType" ||
         name == "KeTlsGetValue" || name == "KeQueryPerformanceFrequency" ||
         name == "KeRaiseIrqlToDpcLevel" || name == "KfLowerIrql" ||
         name == "KeAcquireSpinLockAtRaisedIrql" || name == "KeReleaseSpinLockFromRaisedIrql" ||
         name == "RtlUnicodeToMultiByteN" || name == "RtlMultiByteToUnicodeN" ||
         name == "XAudioSubmitRenderDriverFrame" || name == "XAudioGetVoiceCategoryVolume";
}
}  // namespace

bool HleThunkDispatcher::IsHleTraceEnabled() noexcept {
  return GetHleTraceMode() != 0;
}

void HleThunkDispatcher::TraceHleCall(std::uint32_t hle_id, cpu::ppc::PPCContext& ctx) {
  HleHandler handler = nullptr;
  std::string lib;
  std::string name;
  {
    std::shared_lock lock(dispatch_mutex_);
    if (hle_id < records_by_hle_id_.size()) {
      const HandlerRecord& rec = records_by_hle_id_[hle_id];
      handler = rec.handler;
      lib = rec.library;
      name = rec.name;
    }
  }
  if (handler == nullptr || kernel_state_ == nullptr) {
    return;
  }
  if (GetHleTraceMode() == 2 && IsHighFrequencyNoisyHleCall(name)) {
    handler(*kernel_state_, ctx);
    return;
  }
  const XThread* thread = XThread::GetCurrentThread();
  const std::uint32_t tid = (thread != nullptr) ? thread->thread_id() : 0U;
  const auto lr = static_cast<std::uint32_t>(ctx.lr);
  const std::array<std::uint32_t, 6> args = {
      static_cast<std::uint32_t>(ctx.r[3]), static_cast<std::uint32_t>(ctx.r[4]),
      static_cast<std::uint32_t>(ctx.r[5]), static_cast<std::uint32_t>(ctx.r[6]),
      static_cast<std::uint32_t>(ctx.r[7]), static_cast<std::uint32_t>(ctx.r[8])};
  XELLO_LOG_INFO(base::LogCategory::kKernel,
                 "HLE> tid={} lr=0x{:08X} {}!{}(0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, "
                 "0x{:08X})",
                 tid, lr, lib, name, args[0], args[1], args[2], args[3], args[4], args[5]);
  handler(*kernel_state_, ctx);
  XELLO_LOG_INFO(base::LogCategory::kKernel,
                 "HLE< tid={} lr=0x{:08X} {}!{}(0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, 0x{:08X}, "
                 "0x{:08X}) -> 0x{:08X}",
                 tid, lr, lib, name, args[0], args[1], args[2], args[3], args[4], args[5],
                 static_cast<std::uint32_t>(ctx.r[3]));
}

// ============================================================================
// Guest String Helpers
// ============================================================================

namespace {

[[nodiscard]] bool IsRangeAccessible(const memory::Memory& memory, std::uint32_t guest_addr,
                                     std::size_t byte_size, bool require_write) noexcept {
  if (!memory.IsInitialized() || guest_addr == 0U || byte_size == 0U) {
    return false;
  }
  const std::uint64_t end =
      static_cast<std::uint64_t>(guest_addr) + static_cast<std::uint64_t>(byte_size);
  if (end > 0x100000000ULL || memory::Memory::OverlapsMmioWindow(guest_addr, byte_size)) {
    return false;
  }
  constexpr std::uint64_t k_page_size = memory::guest_page_size_4k;
  constexpr std::uint64_t k_page_mask = ~(k_page_size - 1ULL);
  const std::uint64_t first_page = static_cast<std::uint64_t>(guest_addr) & k_page_mask;
  const std::uint64_t last_page = (end - 1ULL) & k_page_mask;
  const auto& spt = memory.shadow_page_table();
  for (std::uint64_t page = first_page; page <= last_page; page += k_page_size) {
    const auto entry = spt.LoadAddress(static_cast<std::uint32_t>(page));
    if (!entry.IsReadable()) {
      return false;
    }
    if (require_write && !entry.IsWritable()) {
      return false;
    }
  }
  return true;
}

}  // namespace

std::string ReadGuestString(const memory::Memory& memory, std::uint32_t guest_addr,
                            std::size_t max_len) {
  if (guest_addr == 0U || !memory.IsInitialized() || max_len == 0U) {
    return {};
  }
  constexpr std::uint64_t k_page_mask =
      ~(static_cast<std::uint64_t>(memory::guest_page_size_4k) - 1ULL);
  std::uint64_t validated_page = ~0ULL;
  std::string out;
  for (std::size_t i = 0U; i < max_len; ++i) {
    const std::uint64_t addr64 =
        static_cast<std::uint64_t>(guest_addr) + static_cast<std::uint64_t>(i);
    if (addr64 >= 0x100000000ULL) {
      break;
    }
    const std::uint64_t page = addr64 & k_page_mask;
    if (page != validated_page) {
      if (!IsRangeAccessible(memory, static_cast<std::uint32_t>(addr64), 1U,
                             /*require_write=*/false)) {
        break;
      }
      validated_page = page;
    }
    const auto ch =
        static_cast<char>(memory.Read<std::uint8_t>(static_cast<std::uint32_t>(addr64)));
    if (ch == '\0') {
      break;
    }
    out.push_back(ch);
  }
  return out;
}

std::string ReadGuestAnsiString(const memory::Memory& memory, std::uint32_t ansi_string_guest_ptr) {
  if (ansi_string_guest_ptr == 0U || !memory.IsInitialized() ||
      !IsRangeAccessible(memory, ansi_string_guest_ptr, 8U, /*require_write=*/false)) {
    return {};
  }
  // X_ANSI_STRING: be<uint16_t> length, be<uint16_t> maximum_length, be<uint32_t> buffer
  const auto length = memory.Read<std::uint16_t>(ansi_string_guest_ptr + 0U);
  const auto buffer_ptr = memory.Read<std::uint32_t>(ansi_string_guest_ptr + 4U);
  if (length == 0U || buffer_ptr == 0U) {
    return {};
  }
  if (IsRangeAccessible(memory, buffer_ptr, length, /*require_write=*/false)) {
    std::string out(length, '\0');
    memory.CopyFromGuest(out.data(), buffer_ptr, length);
    return out;
  }
  // Safely read accessible prefix page-by-page without faulting on unmapped/MMIO tail pages.
  std::string out;
  out.reserve(length);
  for (std::size_t i = 0U; i < length; ++i) {
    const std::uint64_t addr64 =
        static_cast<std::uint64_t>(buffer_ptr) + static_cast<std::uint64_t>(i);
    if (addr64 >= 0x100000000ULL ||
        !IsRangeAccessible(memory, static_cast<std::uint32_t>(addr64), 1U,
                           /*require_write=*/false)) {
      break;
    }
    out.push_back(static_cast<char>(memory.Read<std::uint8_t>(static_cast<std::uint32_t>(addr64))));
  }
  return out;
}

std::string ReadGuestUnicodeString(const memory::Memory& memory,
                                   std::uint32_t unicode_string_guest_ptr) {
  if (unicode_string_guest_ptr == 0U || !memory.IsInitialized() ||
      !IsRangeAccessible(memory, unicode_string_guest_ptr, 8U, /*require_write=*/false)) {
    return {};
  }
  // X_UNICODE_STRING: be<uint16_t> length_bytes, be<uint16_t> max_bytes, be<uint32_t> buffer
  const auto length_bytes = memory.Read<std::uint16_t>(unicode_string_guest_ptr + 0U);
  const auto buffer_ptr = memory.Read<std::uint32_t>(unicode_string_guest_ptr + 4U);
  if (length_bytes < 2U || buffer_ptr == 0U) {
    return {};
  }

  constexpr std::uint64_t k_page_mask =
      ~(static_cast<std::uint64_t>(memory::guest_page_size_4k) - 1ULL);
  std::uint64_t validated_page = ~0ULL;
  const std::size_t code_units = length_bytes / 2U;
  std::string out;
  out.reserve(code_units);
  for (std::size_t i = 0U; i < code_units; ++i) {
    const std::uint64_t addr64 =
        static_cast<std::uint64_t>(buffer_ptr) + static_cast<std::uint64_t>(i * 2U);
    if (addr64 + 2ULL > 0x100000000ULL) {
      break;
    }
    const std::uint64_t first_page = addr64 & k_page_mask;
    const std::uint64_t last_page = (addr64 + 1ULL) & k_page_mask;
    if (first_page != validated_page || last_page != validated_page) {
      if (!IsRangeAccessible(memory, static_cast<std::uint32_t>(addr64), 2U,
                             /*require_write=*/false)) {
        break;
      }
      validated_page = last_page;
    }
    const auto cu =
        static_cast<std::uint32_t>(memory.Read<std::uint16_t>(static_cast<std::uint32_t>(addr64)));
    if (cu == 0U) {
      break;
    }
    if (cu < 0x80U) {
      out.push_back(static_cast<char>(cu));
    } else if (cu < 0x800U) {
      out.push_back(static_cast<char>(0xC0U | (cu >> 6U)));
      out.push_back(static_cast<char>(0x80U | (cu & 0x3FU)));
    } else {
      out.push_back(static_cast<char>(0xE0U | (cu >> 12U)));
      out.push_back(static_cast<char>(0x80U | ((cu >> 6U) & 0x3FU)));
      out.push_back(static_cast<char>(0x80U | (cu & 0x3FU)));
    }
  }
  return out;
}

std::size_t WriteGuestString(memory::Memory& memory, std::uint32_t guest_addr,
                             std::string_view text, std::size_t max_bytes) {
  if (guest_addr == 0U || !memory.IsInitialized() || max_bytes == 0U) {
    return 0U;
  }
  const std::size_t copy_len = std::min(text.size(), max_bytes - 1U);
  if (IsRangeAccessible(memory, guest_addr, copy_len + 1U, /*require_write=*/true)) {
    if (copy_len > 0U) {
      memory.CopyToGuest(guest_addr, text.data(), copy_len);
    }
    memory.Write<std::uint8_t>(guest_addr + static_cast<std::uint32_t>(copy_len), 0U);
    return copy_len;
  }
  if (!IsRangeAccessible(memory, guest_addr, 1U, /*require_write=*/true)) {
    return 0U;
  }
  // Write only into contiguous writable pages, reserving the final writable byte for NUL.
  std::size_t writable_bytes = 0U;
  constexpr std::uint64_t k_page_size = memory::guest_page_size_4k;
  while (writable_bytes < copy_len + 1U) {
    const std::uint64_t addr64 =
        static_cast<std::uint64_t>(guest_addr) + static_cast<std::uint64_t>(writable_bytes);
    if (addr64 >= 0x100000000ULL ||
        !IsRangeAccessible(memory, static_cast<std::uint32_t>(addr64), 1U,
                           /*require_write=*/true)) {
      break;
    }
    const std::uint64_t page_rem = k_page_size - (addr64 & (k_page_size - 1ULL));
    const std::size_t step =
        std::min<std::size_t>((copy_len + 1U) - writable_bytes, static_cast<std::size_t>(page_rem));
    writable_bytes += step;
  }
  if (writable_bytes == 0U) {
    return 0U;
  }
  const std::size_t safe_copy = std::min(copy_len, writable_bytes - 1U);
  if (safe_copy > 0U) {
    memory.CopyToGuest(guest_addr, text.data(), safe_copy);
  }
  memory.Write<std::uint8_t>(guest_addr + static_cast<std::uint32_t>(safe_copy), 0U);
  return safe_copy;
}

// ============================================================================
// HleThunkDispatcher
// ============================================================================

HleThunkDispatcher::~HleThunkDispatcher() {
  Shutdown();
}

bool HleThunkDispatcher::Initialize(KernelState* kernel_state, memory::Memory* memory,
                                    ExportResolver* resolver, cpu::a64::A64Backend* backend) {
  if (initialized_) {
    Shutdown();
  }

  kernel_state_ = kernel_state;
  memory_ = memory;
  resolver_ = resolver;
  backend_ = nullptr;
  next_thunk_slot_ = 0U;

  {
    std::unique_lock lock(dispatch_mutex_);
    records_by_hle_id_.clear();
    records_by_hle_id_.emplace_back();  // slot 0 sentinel
    thunk_addr_to_hle_id_.clear();
  }
  {
    std::scoped_lock lock(unimpl_mutex_);
    unimplemented_hits_.clear();
  }
  total_unimplemented_hits_.store(0U, std::memory_order_release);
  total_dispatched_calls_.store(0U, std::memory_order_release);

  if (memory_ != nullptr && memory_->IsInitialized()) {
    if (!memory_->AllocateAt(thunk_region_base, thunk_region_size,
                             memory::PageAccess::kExecuteReadWrite)) {
      XELLO_LOG_ERROR(base::LogCategory::kKernel,
                      "HleThunkDispatcher failed to allocate kernel thunk region 0x{:08X}",
                      thunk_region_base);
      return false;
    }
    thunk_region_allocated_ = true;
  }

  initialized_ = true;
  SeedMetadataFromResolver();

  if (backend != nullptr) {
    AttachBackend(backend);
  }
  return true;
}

void HleThunkDispatcher::Shutdown() {
  if (!initialized_ && !thunk_region_allocated_) {
    return;
  }

  if (backend_ != nullptr && backend_->IsInitialized()) {
    backend_->SetExternCallHandler({});
    (void)backend_->InvalidateGuestRange(thunk_region_base, thunk_region_size);
  }
  backend_ = nullptr;
  terminate_unwind_host_code_ = nullptr;

  if (thunk_region_allocated_ && memory_ != nullptr && memory_->IsInitialized()) {
    (void)memory_->Deallocate(thunk_region_base);
  }
  thunk_region_allocated_ = false;

  {
    std::unique_lock lock(dispatch_mutex_);
    for (auto& slot : fast_handlers_) {
      slot.store(nullptr, std::memory_order_release);
    }
    records_by_hle_id_.clear();
    thunk_addr_to_hle_id_.clear();
    next_thunk_slot_ = 0U;
  }
  {
    std::scoped_lock lock(unimpl_mutex_);
    unimplemented_hits_.clear();
  }

  kernel_state_ = nullptr;
  memory_ = nullptr;
  resolver_ = nullptr;
  initialized_ = false;
}

void HleThunkDispatcher::SeedMetadataFromResolver() {
  if (resolver_ == nullptr) {
    return;
  }

  constexpr std::uint16_t max_builtin_ordinal = 4096U;
  for (const std::string& lib : resolver_->KnownLibraries()) {
    if (!ExportResolver::IsBuiltinHleLibrary(lib)) {
      continue;
    }
    for (std::uint16_t ord = 1U; ord <= max_builtin_ordinal; ++ord) {
      const ExportEntry* existing = resolver_->FindExport(lib, ord);
      if (existing == nullptr || existing->type != ExportType::kFunction ||
          existing->origin == ExportOrigin::kGuestDll) {
        continue;
      }

      const std::uint32_t hle_id = existing->hle_id;
      if (hle_id == 0U) {
        continue;
      }

      std::uint32_t thunk_addr = existing->guest_address;
      {
        std::unique_lock lock(dispatch_mutex_);
        if (thunk_addr == 0U && next_thunk_slot_ < max_thunks) {
          thunk_addr = thunk_region_base + (next_thunk_slot_ * thunk_stride);
          ++next_thunk_slot_;
        }
        if (records_by_hle_id_.size() <= hle_id) {
          records_by_hle_id_.resize(static_cast<std::size_t>(hle_id) + 1U);
        }
        HandlerRecord& rec = records_by_hle_id_[hle_id];
        rec.hle_id = hle_id;
        rec.library = existing->library_name;
        rec.ordinal = existing->ordinal;
        rec.name = existing->name;
        rec.thunk_guest_addr = thunk_addr;
        if (thunk_addr != 0U) {
          thunk_addr_to_hle_id_[thunk_addr] = hle_id;
        }
      }

      if (thunk_addr != 0U) {
        WriteGuestThunkStub(thunk_addr, hle_id);
        ExportEntry updated = *existing;
        updated.guest_address = thunk_addr;
        (void)resolver_->RegisterExport(std::move(updated));
      }
    }
  }
}

void HleThunkDispatcher::WriteGuestThunkStub(std::uint32_t thunk_guest_addr, std::uint32_t hle_id) {
  if (!thunk_region_allocated_ || memory_ == nullptr || !memory_->IsInitialized()) {
    return;
  }
  // Standard 16-byte PPC64 HLE syscall stub:
  //   li   r0, (hle_id & 0xFFFF)  (0x38000000 | id16)
  //   sc                          (0x44000002)
  //   blr                         (0x4E800020)
  //   nop                         (0x60000000)
  memory_->Write<std::uint32_t>(thunk_guest_addr + 0U, 0x38000000U | (hle_id & 0xFFFFU));
  memory_->Write<std::uint32_t>(thunk_guest_addr + 4U, 0x44000002U);
  memory_->Write<std::uint32_t>(thunk_guest_addr + 8U, 0x4E800020U);
  memory_->Write<std::uint32_t>(thunk_guest_addr + 12U, 0x60000000U);
}

void HleThunkDispatcher::EnsureTerminateUnwindStubLocked() {
  if (backend_ == nullptr || !backend_->IsInitialized()) {
    terminate_unwind_host_code_ = nullptr;
    return;
  }
  if (void* existing = backend_->code_cache().LookupCompiledEntry(terminate_unwind_guest_addr);
      existing != nullptr) {
    terminate_unwind_host_code_ = existing;
    return;
  }
  const auto target = reinterpret_cast<std::uintptr_t>(&XelloCooperativeJitUnwind);
  const auto imm0 = static_cast<std::uint32_t>((target >> 0U) & 0xFFFFU);
  const auto imm1 = static_cast<std::uint32_t>((target >> 16U) & 0xFFFFU);
  const auto imm2 = static_cast<std::uint32_t>((target >> 32U) & 0xFFFFU);
  const auto imm3 = static_cast<std::uint32_t>((target >> 48U) & 0xFFFFU);
  // Minimal leaf ARM64 stub in MAP_JIT: BTI jc; MOVZ/MOVK x16, #&XelloCooperativeJitUnwind; BR x16.
  // Entered via tail-branch from compiled HLE thunks strictly after DispatchExternTrampoline has
  // returned and destroyed all C++ frames.
  const std::array<std::uint32_t, 6> stub_words = {
      0xD50324DFU,                 // bti jc
      0xD2800010U | (imm0 << 5U),  // movz x16, #imm0
      0xF2A00010U | (imm1 << 5U),  // movk x16, #imm1, lsl #16
      0xF2C00010U | (imm2 << 5U),  // movk x16, #imm2, lsl #32
      0xF2E00010U | (imm3 << 5U),  // movk x16, #imm3, lsl #48
      0xD61F0200U,                 // br x16
  };
  void* host_stub = backend_->code_cache().CommitCode(stub_words);
  if (host_stub != nullptr) {
    memory::ShadowPageTable* spt =
        (memory_ != nullptr && memory_->IsInitialized()) ? &memory_->shadow_page_table() : nullptr;
    backend_->code_cache().RegisterGuestEntry(terminate_unwind_guest_addr, thunk_stride, host_stub,
                                              spt);
    terminate_unwind_host_code_ = host_stub;
  }
}

void* HleThunkDispatcher::CompileThunkIntoBackendLocked(const HandlerRecord& record) {
  if (backend_ == nullptr || !backend_->IsInitialized() || record.thunk_guest_addr == 0U ||
      record.hle_id == 0U) {
    return nullptr;
  }

  EnsureTerminateUnwindStubLocked();

  cpu::hir::HIRBuilder builder;
  builder.SetFunctionName(record.name.empty() ? ("hle_" + std::to_string(record.hle_id))
                                              : record.name);
  builder.SetGuestRange(record.thunk_guest_addr, record.thunk_guest_addr + thunk_stride);
  builder.SetGuestPc(record.thunk_guest_addr);
  builder.CallExtern(hle_extern_id_base | static_cast<std::uint64_t>(record.hle_id),
                     cpu::hir::CallFlags::kNone);
  if (terminate_unwind_host_code_ != nullptr) {
    // Cooperative termination check back at the clean MAP_JIT boundary (0 C++ frames on stack):
    // DispatchExternCall sets PPCContext::scratch_u32 = hle_terminate_sentinel and returns
    // cleanly through DispatchExternTrampoline; only here in pure JIT do we tail-branch into
    // XelloCooperativeJitUnwind!
    cpu::hir::HIRLabel* continue_label = builder.NewLabel();
    cpu::hir::HIRValue* term_flag = builder.LoadContext(
        static_cast<std::uint32_t>(cpu::ppc::OffsetOfScratchU32()), cpu::hir::TypeName::kInt32);
    cpu::hir::HIRValue* is_terminating =
        builder.CompareEq(term_flag, builder.LoadConstantUint32(hle_terminate_sentinel));
    builder.BranchFalse(is_terminating, continue_label);
    builder.StoreContext(static_cast<std::uint32_t>(cpu::ppc::OffsetOfScratchU32()),
                         builder.LoadConstantUint32(0U));
    builder.Call(terminate_unwind_guest_addr,
                 cpu::hir::CallFlags::kTail | cpu::hir::CallFlags::kNoReturn);
    builder.MarkLabel(continue_label);
  }
  builder.Return();
  builder.Finalize();

  const cpu::a64::A64CompileResult compiled =
      backend_->CompileHIR(builder.Module(), record.thunk_guest_addr, record.library);
  if (!compiled.ok) {
    XELLO_LOG_ERROR(base::LogCategory::kKernel, "Failed to compile HLE thunk {}!@{} (0x{:08X}): {}",
                    record.library, record.ordinal, record.thunk_guest_addr, compiled.error);
    return nullptr;
  }
  return compiled.host_code;
}

void HleThunkDispatcher::AttachBackend(cpu::a64::A64Backend* backend) {
  std::unique_lock lock(dispatch_mutex_);
  backend_ = backend;
  terminate_unwind_host_code_ = nullptr;
  if (backend_ == nullptr || !backend_->IsInitialized()) {
    return;
  }

  EnsureTerminateUnwindStubLocked();
  backend_->SetExternCallHandler([this](cpu::ppc::PPCContext* ctx, std::uint64_t extern_symbol_id) {
    DispatchExternCall(ctx, extern_symbol_id);
  });

  // Pre-compile all implemented HLE handlers into MAP_JIT so guest calls hit x23 in O(1).
  for (const HandlerRecord& rec : records_by_hle_id_) {
    if (rec.hle_id != 0U && rec.handler != nullptr && rec.thunk_guest_addr != 0U) {
      (void)CompileThunkIntoBackendLocked(rec);
    }
  }
}

std::uint32_t HleThunkDispatcher::RegisterHandler(std::string_view library, std::uint16_t ordinal,
                                                  std::string_view name, HleHandler handler) {
  const std::string norm_lib = ExportResolver::NormalizeLibraryName(library);
  std::string resolved_name(name);

  std::uint32_t hle_id = 0U;
  std::uint32_t thunk_addr = 0U;

  if (resolver_ != nullptr) {
    if (const ExportEntry* existing = resolver_->FindExport(norm_lib, ordinal);
        existing != nullptr) {
      hle_id = existing->hle_id;
      thunk_addr = existing->guest_address;
      if (resolved_name.empty()) {
        resolved_name = existing->name;
      }
    }
  }
  if (resolved_name.empty()) {
    resolved_name = "ord_" + std::to_string(ordinal);
  }

  {
    std::unique_lock lock(dispatch_mutex_);
    if (thunk_addr == 0U) {
      if (next_thunk_slot_ >= max_thunks) {
        XELLO_LOG_ERROR(base::LogCategory::kKernel,
                        "HleThunkDispatcher exhausted {} kernel thunk slots", max_thunks);
        return 0U;
      }
      thunk_addr = thunk_region_base + (next_thunk_slot_ * thunk_stride);
      ++next_thunk_slot_;
    }

    if (resolver_ != nullptr) {
      hle_id = resolver_->RegisterExport(ExportEntry{
          .library_name = norm_lib,
          .ordinal = ordinal,
          .name = resolved_name,
          .type = ExportType::kFunction,
          .origin = (handler != nullptr) ? ExportOrigin::kHleImplemented : ExportOrigin::kHleStub,
          .guest_address = thunk_addr,
          .hle_id = hle_id,
          .implemented = (handler != nullptr),
      });
    } else if (hle_id == 0U) {
      hle_id = static_cast<std::uint32_t>(records_by_hle_id_.size());
    }

    if (records_by_hle_id_.size() <= hle_id) {
      records_by_hle_id_.resize(static_cast<std::size_t>(hle_id) + 1U);
    }

    HandlerRecord& rec = records_by_hle_id_[hle_id];
    rec.hle_id = hle_id;
    rec.library = norm_lib;
    rec.ordinal = ordinal;
    rec.name = resolved_name;
    rec.thunk_guest_addr = thunk_addr;
    rec.handler = handler;
    if (hle_id < fast_dispatch_slots) {
      fast_handlers_[hle_id].store(handler, std::memory_order_release);
    }
    thunk_addr_to_hle_id_[thunk_addr] = hle_id;

    WriteGuestThunkStub(thunk_addr, hle_id);
    if (backend_ != nullptr && backend_->IsInitialized()) {
      (void)CompileThunkIntoBackendLocked(rec);
    }
  }

  return thunk_addr;
}

std::uint32_t HleThunkDispatcher::RegisterVariable(std::string_view library, std::uint16_t ordinal,
                                                   std::string_view name,
                                                   std::uint32_t guest_address) {
  if (resolver_ == nullptr) {
    return guest_address;
  }
  const std::string norm_lib = ExportResolver::NormalizeLibraryName(library);
  std::uint32_t existing_hle_id = 0U;
  std::string resolved_name(name);
  if (const ExportEntry* existing = resolver_->FindExport(norm_lib, ordinal); existing != nullptr) {
    existing_hle_id = existing->hle_id;
    if (resolved_name.empty()) {
      resolved_name = existing->name;
    }
  }
  (void)resolver_->RegisterExport(ExportEntry{
      .library_name = norm_lib,
      .ordinal = ordinal,
      .name = resolved_name,
      .type = ExportType::kVariable,
      .origin = ExportOrigin::kHleImplemented,
      .guest_address = guest_address,
      .hle_id = existing_hle_id,
      .implemented = true,
  });
  return guest_address;
}

std::uint32_t HleThunkDispatcher::FindThunkAddress(std::string_view library,
                                                   std::uint16_t ordinal) const {
  if (resolver_ != nullptr) {
    if (const ExportEntry* entry = resolver_->FindExport(library, ordinal); entry != nullptr) {
      return entry->guest_address;
    }
  }
  const std::string norm_lib = ExportResolver::NormalizeLibraryName(library);
  std::shared_lock lock(dispatch_mutex_);
  for (const HandlerRecord& rec : records_by_hle_id_) {
    if (rec.hle_id != 0U && rec.ordinal == ordinal && rec.library == norm_lib) {
      return rec.thunk_guest_addr;
    }
  }
  return 0U;
}

std::uint32_t HleThunkDispatcher::FindThunkAddressByName(std::string_view library,
                                                         std::string_view name) const {
  if (resolver_ != nullptr) {
    if (const ExportEntry* entry = resolver_->FindExportByName(library, name); entry != nullptr) {
      return entry->guest_address;
    }
  }
  return 0U;
}

void* HleThunkDispatcher::EnsureThunkCompiled(std::uint32_t thunk_guest_addr) {
  std::unique_lock lock(dispatch_mutex_);
  if (backend_ == nullptr || !backend_->IsInitialized()) {
    return nullptr;
  }
  if (void* existing = backend_->code_cache().LookupCompiledEntry(thunk_guest_addr);
      existing != nullptr) {
    return existing;
  }
  const auto it = thunk_addr_to_hle_id_.find(thunk_guest_addr);
  if (it == thunk_addr_to_hle_id_.end()) {
    return nullptr;
  }
  const std::uint32_t hle_id = it->second;
  if (hle_id == 0U || hle_id >= records_by_hle_id_.size()) {
    return nullptr;
  }
  return CompileThunkIntoBackendLocked(records_by_hle_id_[hle_id]);
}

void* HleThunkDispatcher::CompileGuestSyscallStub(std::uint32_t guest_addr,
                                                  std::uint32_t dispatch_id) {
  std::unique_lock lock(dispatch_mutex_);
  if (backend_ == nullptr || !backend_->IsInitialized() || guest_addr == 0U || dispatch_id == 0U) {
    return nullptr;
  }
  if (void* existing = backend_->code_cache().LookupCompiledEntry(guest_addr);
      existing != nullptr) {
    return existing;
  }

  EnsureTerminateUnwindStubLocked();

  const bool is_known_hle = (dispatch_id & 0x4000U) == 0U &&
                            dispatch_id < records_by_hle_id_.size() &&
                            records_by_hle_id_[dispatch_id].hle_id == dispatch_id;

  cpu::hir::HIRBuilder builder;
  std::string fn_name;
  std::string lib_name = "hle";
  if (is_known_hle) {
    const HandlerRecord& rec = records_by_hle_id_[dispatch_id];
    fn_name = rec.name.empty() ? ("hle_" + std::to_string(dispatch_id)) : rec.name;
    lib_name = rec.library.empty() ? std::string("hle") : rec.library;
  } else {
    fn_name = "unimpl_ord_" + std::to_string(dispatch_id & 0x3FFFU);
  }
  builder.SetFunctionName(fn_name);
  builder.SetGuestRange(guest_addr, guest_addr + thunk_stride);
  builder.SetGuestPc(guest_addr);

  if (is_known_hle) {
    builder.CallExtern(hle_extern_id_base | static_cast<std::uint64_t>(dispatch_id),
                       cpu::hir::CallFlags::kNone);
  } else {
    builder.StoreContext(static_cast<std::uint32_t>(cpu::ppc::OffsetOfGpr(0U)),
                         builder.LoadConstantUint64(dispatch_id));
    builder.CallExtern(ppc_syscall_extern_base, cpu::hir::CallFlags::kNone);
  }

  if (terminate_unwind_host_code_ != nullptr) {
    cpu::hir::HIRLabel* continue_label = builder.NewLabel();
    cpu::hir::HIRValue* term_flag = builder.LoadContext(
        static_cast<std::uint32_t>(cpu::ppc::OffsetOfScratchU32()), cpu::hir::TypeName::kInt32);
    cpu::hir::HIRValue* is_terminating =
        builder.CompareEq(term_flag, builder.LoadConstantUint32(hle_terminate_sentinel));
    builder.BranchFalse(is_terminating, continue_label);
    builder.StoreContext(static_cast<std::uint32_t>(cpu::ppc::OffsetOfScratchU32()),
                         builder.LoadConstantUint32(0U));
    builder.Call(terminate_unwind_guest_addr,
                 cpu::hir::CallFlags::kTail | cpu::hir::CallFlags::kNoReturn);
    builder.MarkLabel(continue_label);
  }
  builder.Return();
  builder.Finalize();

  const cpu::a64::A64CompileResult compiled =
      backend_->CompileHIR(builder.Module(), guest_addr, lib_name);
  if (!compiled.ok) {
    XELLO_LOG_ERROR(base::LogCategory::kKernel,
                    "Failed to compile guest HLE syscall stub at 0x{:08X} (id=0x{:X}): {}",
                    guest_addr, dispatch_id, compiled.error);
    return nullptr;
  }
  return compiled.host_code;
}

void HleThunkDispatcher::DispatchExternCallImpl(cpu::ppc::PPCContext* ctx,
                                                std::uint64_t extern_symbol_id) {
  std::uint32_t hle_id = 0U;
  if ((extern_symbol_id & hle_extern_id_mask) == hle_extern_id_base) {
    hle_id = static_cast<std::uint32_t>(extern_symbol_id & 0xFFFFFFFFULL);
  } else if ((extern_symbol_id & ppc_syscall_extern_mask) == ppc_syscall_extern_base) {
    if (kernel_state_ != nullptr && xboxkrnl::DispatchUserModeSyscall(*kernel_state_, *ctx)) {
      return;
    }
    hle_id = static_cast<std::uint32_t>(ctx->r[0] & 0xFFFFU);
  } else {
    RecordUnimplementedOrdinal("extern", static_cast<std::uint16_t>(extern_symbol_id & 0xFFFFU),
                               "unknown_extern");
    ReturnStatus(*ctx, unimplemented_default_status_.load(std::memory_order_acquire));
    return;
  }

  // Lock-free fast path for implemented HLE ordinals (eliminates cross-core shared_mutex
  // contention under high-frequency CriticalSection / TLS / Sleep(0) workloads).
  if (hle_id > 0U && hle_id < fast_dispatch_slots && kernel_state_ != nullptr) [[likely]] {
    if (const HleHandler fast_handler = fast_handlers_[hle_id].load(std::memory_order_acquire);
        fast_handler != nullptr) [[likely]] {
      const std::uint64_t call_num =
          total_dispatched_calls_.fetch_add(1U, std::memory_order_relaxed);
      if ((call_num & 63ULL) == 0ULL) {
        kernel_state_->RefreshKeTimeStampBundle();
      }
      if (IsHleTraceEnabled()) [[unlikely]] {
        TraceHleCall(hle_id, *ctx);
        return;
      }
      fast_handler(*kernel_state_, *ctx);
      return;
    }
  }

  HleHandler handler = nullptr;
  std::string lib;
  std::uint16_t ordinal = 0U;
  std::string name;
  bool found = false;

  {
    std::shared_lock lock(dispatch_mutex_);
    if (hle_id > 0U && hle_id < records_by_hle_id_.size() &&
        records_by_hle_id_[hle_id].hle_id == hle_id) {
      const HandlerRecord& rec = records_by_hle_id_[hle_id];
      found = true;
      handler = rec.handler;
      if (handler == nullptr) {
        lib = rec.library;
        ordinal = rec.ordinal;
        name = rec.name;
      }
    }
  }

  if (found && handler != nullptr && kernel_state_ != nullptr) {
    const std::uint64_t call_num = total_dispatched_calls_.fetch_add(1U, std::memory_order_relaxed);
    if ((call_num & 63ULL) == 0ULL) {
      kernel_state_->RefreshKeTimeStampBundle();
    }
    if (IsHleTraceEnabled()) [[unlikely]] {
      TraceHleCall(hle_id, *ctx);
      return;
    }
    handler(*kernel_state_, *ctx);
    return;
  }

  if (found) {
    RecordUnimplementedOrdinal(lib, ordinal, name);
  } else {
    RecordUnimplementedOrdinal("unknown", static_cast<std::uint16_t>(hle_id & 0xFFFFU),
                               "unresolved_hle_" + std::to_string(hle_id));
  }
  ReturnStatus(*ctx, unimplemented_default_status_.load(std::memory_order_acquire));
}

void HleThunkDispatcher::DispatchExternCall(cpu::ppc::PPCContext* ctx,
                                            std::uint64_t extern_symbol_id) {
  if (ctx == nullptr) {
    return;
  }

  XThread* current_thread = XThread::GetCurrentThread();
  cpu::a64::ActiveGuestThreadState* guest_state =
      cpu::a64::A64ExceptionHandler::CurrentThreadState();
  if (current_thread != nullptr && guest_state != nullptr) {
    current_thread->BindActiveGuestState(guest_state);
  }

  const std::uint64_t entry_lr = ctx->lr;
  DispatchExternCallImpl(ctx, extern_symbol_id);

  // Honor remote NtSuspendThread / KeSuspendThread requests at clean PASSIVE_LEVEL HLE boundaries
  // where no host mutexes or guest spinlocks (DISPATCH_LEVEL / GuardedRegion) are held.
  if (current_thread != nullptr && current_thread->IsSuspendedFast() &&
      !current_thread->AreSpecialKernelApcsDisabled()) [[unlikely]] {
    const bool stopping_before_suspend =
        current_thread->IsTerminationRequested() ||
        (guest_state != nullptr &&
         (guest_state->termination_requested.load(std::memory_order_acquire) ||
          guest_state->unwinding_for_termination)) ||
        (kernel_state_ != nullptr &&
         (kernel_state_->IsTitleTerminationRequested() || kernel_state_->IsShuttingDown()));
    if (!stopping_before_suspend) {
      current_thread->WaitIfSuspended();
    }
  }

  // Never siglongjmp across C++ frames (A64Backend::DispatchExternTrampoline holds an
  // ExternCallHandler std::function + try/catch frame!). Instead, signal cooperative termination
  // via ActiveGuestThreadState + PPCContext::scratch_u32 so we return cleanly through C++ and
  // unwind strictly at the clean boundary (`CheckCooperativeTerminationUnwind` / MAP_JIT thunk).
  const bool thread_terminating =
      (current_thread != nullptr && current_thread->IsTerminationRequested()) ||
      (guest_state != nullptr &&
       (guest_state->termination_requested.load(std::memory_order_acquire) ||
        guest_state->unwinding_for_termination));
  const bool title_terminating =
      (kernel_state_ != nullptr &&
       (kernel_state_->IsTitleTerminationRequested() || kernel_state_->IsShuttingDown()));
  if (!thread_terminating && !title_terminating) {
    ctx->scratch_u32 = 0U;
    // `[S6-CPU-01]`: If an HLE handler (e.g. `RtlUnwind`) mutated `ctx->lr` away from entry LR,
    // or a tail-called thunk carries `lr != host_return_lr`, publish the target PC into
    // `dynamic_blr_target_pc` so `EmitLinkedCall` / `HostToGuestThunk` unwinds cleanly instead of
    // resuming sequentially after the HLE `bl` callsite.
    if (ctx->dynamic_blr_target_pc == 0U &&
        (ctx->lr != entry_lr || (ctx->host_return_lr != 0U && ctx->lr != ctx->host_return_lr))) {
      ctx->dynamic_blr_target_pc = static_cast<std::uint32_t>(ctx->lr) & ~3U;
    }
    return;
  }

  (void)cpu::a64::ReleaseActiveReservation(ctx);
  if (guest_state != nullptr) {
    guest_state->termination_requested.store(true, std::memory_order_release);
    guest_state->unwinding_for_termination = true;
  }
  ctx->scratch_u32 = hle_terminate_sentinel;
}

void HleThunkDispatcher::RecordUnimplementedOrdinal(std::string_view library, std::uint16_t ordinal,
                                                    std::string_view name) {
  const std::string norm_lib =
      library.empty() ? std::string("unknown") : ExportResolver::NormalizeLibraryName(library);
  const std::string key = MakeOrdinalKey(norm_lib, ordinal);

  bool first_hit = false;
  std::string logged_name;
  {
    std::scoped_lock lock(unimpl_mutex_);
    auto it = unimplemented_hits_.find(key);
    if (it == unimplemented_hits_.end()) {
      logged_name = name.empty() ? ("ord_" + std::to_string(ordinal)) : std::string(name);
      unimplemented_hits_.emplace(key, UnimplementedOrdinalHit{
                                           .library = norm_lib,
                                           .ordinal = ordinal,
                                           .name = logged_name,
                                           .hit_count = 1U,
                                       });
      first_hit = true;
    } else {
      ++it->second.hit_count;
      if (it->second.name.empty() && !name.empty()) {
        it->second.name = std::string(name);
      }
    }
  }

  total_unimplemented_hits_.fetch_add(1U, std::memory_order_relaxed);
  if (first_hit) {
    XELLO_LOG_WARN(base::LogCategory::kKernel, "Unimplemented HLE ordinal: {}!@{} ({})", norm_lib,
                   ordinal, logged_name);
  }
}

std::vector<UnimplementedOrdinalHit> HleThunkDispatcher::UnimplementedOrdinals() const {
  std::vector<UnimplementedOrdinalHit> result;
  {
    std::scoped_lock lock(unimpl_mutex_);
    result.reserve(unimplemented_hits_.size());
    for (const auto& [key, hit] : unimplemented_hits_) {
      (void)key;
      result.push_back(hit);
    }
  }
  std::ranges::sort(result, [](const UnimplementedOrdinalHit& a, const UnimplementedOrdinalHit& b) {
    if (a.library != b.library) {
      return a.library < b.library;
    }
    return a.ordinal < b.ordinal;
  });
  return result;
}

std::size_t HleThunkDispatcher::UniqueUnimplementedCount() const noexcept {
  std::scoped_lock lock(unimpl_mutex_);
  return unimplemented_hits_.size();
}

std::size_t HleThunkDispatcher::RegisteredHandlerCount() const noexcept {
  std::shared_lock lock(dispatch_mutex_);
  std::size_t count = 0U;
  for (const HandlerRecord& rec : records_by_hle_id_) {
    if (rec.hle_id != 0U && rec.handler != nullptr) {
      ++count;
    }
  }
  return count;
}

std::size_t HleThunkDispatcher::AllocatedThunkCount() const noexcept {
  std::shared_lock lock(dispatch_mutex_);
  return next_thunk_slot_;
}

}  // namespace xello::kernel
