// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/base/endian.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/kernel/export_resolver.h"
#include "xello/kernel/xobject.h"
#include "xello/memory/memory.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace xello::cpu::a64 {
class A64Backend;
}  // namespace xello::cpu::a64

namespace xello::kernel {

class KernelState;

// Clean zero-C++-frame unwind entry invoked strictly from MAP_JIT (either from a compiled HLE
// thunk tail-branch after DispatchExternTrampoline has returned, or via SIGUSR1 ucontext PC
// redirection after sigreturn). Never called with live C++ frames between ExecuteGuarded's
// sigsetjmp and here.
extern "C" void XelloCooperativeJitUnwind() noexcept;

// Canonical HLE kernel ordinal shim signature (zero templates, C++23).
using HleHandler = void (*)(KernelState& ks, cpu::ppc::PPCContext& ctx);

// ============================================================================
// Xbox 360 PowerPC64 HLE Calling Convention Helpers (r3..r10 + stack r1+0x54)
// ============================================================================
//
// Xbox 360 PPC64 stack parameter layout (r1 is 16-byte aligned):
//   [r1 + 0x00 .. 0x0F] : 16-byte linkage area
//   [r1 + 0x10 .. 0x4F] : 8 x 8-byte register homing slots (r3..r10)
//   [r1 + 0x50 + (i-8)*8] : 64-bit big-endian stack parameter i (i >= 8)
//   [r1 + 0x54 + (i-8)*8] : low 32-bit big-endian value of stack parameter i (i >= 8)

inline constexpr std::uint32_t ppc_stack_arg64_offset = 0x50U;
inline constexpr std::uint32_t ppc_stack_arg32_offset = 0x54U;
inline constexpr std::uint32_t ppc_stack_arg_stride = 8U;

[[nodiscard]] inline bool IsGuestStackSlotReadable(const memory::Memory& memory,
                                                   std::uint32_t slot_va,
                                                   std::uint32_t byte_size) noexcept {
  if (!memory.IsInitialized() || slot_va < 0x10000U || byte_size == 0U) {
    return false;
  }
  const std::uint64_t end = static_cast<std::uint64_t>(slot_va) + byte_size;
  if (end > 0x100000000ULL) {
    return false;
  }
  const auto first = memory.shadow_page_table().LoadAddress(slot_va);
  if (first.Access() == memory::PageAccess::kNoAccess) {
    return false;
  }
  const auto last = memory.shadow_page_table().LoadAddress(static_cast<std::uint32_t>(end - 1ULL));
  return last.Access() != memory::PageAccess::kNoAccess;
}

[[nodiscard]] inline std::uint64_t ArgU64(const cpu::ppc::PPCContext& ctx,
                                          std::uint32_t index) noexcept {
  if (index < 8U) {
    return ctx.r[3U + index];
  }
  if (ctx.virtual_membase == nullptr) {
    return 0ULL;
  }
  const auto sp = static_cast<std::uint32_t>(ctx.r[1]);
  if (sp < 0x10000U) {
    return 0ULL;
  }
  const std::uint32_t slot_va = sp + ppc_stack_arg64_offset + ((index - 8U) * ppc_stack_arg_stride);
  if (slot_va < sp) {
    return 0ULL;
  }
  return base::LoadBigEndian<std::uint64_t>(ctx.virtual_membase +
                                            memory::Memory::TranslateVirtualOffset(slot_va));
}

[[nodiscard]] inline std::uint64_t ArgU64(const memory::Memory& memory,
                                          const cpu::ppc::PPCContext& ctx,
                                          std::uint32_t index) noexcept {
  if (index < 8U) {
    return ctx.r[3U + index];
  }
  const auto sp = static_cast<std::uint32_t>(ctx.r[1]);
  const std::uint32_t slot_va = sp + ppc_stack_arg64_offset + ((index - 8U) * ppc_stack_arg_stride);
  if (slot_va < sp || !IsGuestStackSlotReadable(memory, slot_va, sizeof(std::uint64_t))) {
    return 0ULL;
  }
  return memory.Read<std::uint64_t>(slot_va);
}

[[nodiscard]] inline std::uint32_t ArgU32(const cpu::ppc::PPCContext& ctx,
                                          std::uint32_t index) noexcept {
  if (index < 8U) {
    return static_cast<std::uint32_t>(ctx.r[3U + index]);
  }
  if (ctx.virtual_membase == nullptr) {
    return 0U;
  }
  const auto sp = static_cast<std::uint32_t>(ctx.r[1]);
  if (sp < 0x10000U) {
    return 0U;
  }
  const std::uint32_t slot_va = sp + ppc_stack_arg32_offset + ((index - 8U) * ppc_stack_arg_stride);
  if (slot_va < sp) {
    return 0U;
  }
  return base::LoadBigEndian<std::uint32_t>(ctx.virtual_membase +
                                            memory::Memory::TranslateVirtualOffset(slot_va));
}

[[nodiscard]] inline std::uint32_t ArgU32(const memory::Memory& memory,
                                          const cpu::ppc::PPCContext& ctx,
                                          std::uint32_t index) noexcept {
  if (index < 8U) {
    return static_cast<std::uint32_t>(ctx.r[3U + index]);
  }
  const auto sp = static_cast<std::uint32_t>(ctx.r[1]);
  const std::uint32_t slot_va = sp + ppc_stack_arg32_offset + ((index - 8U) * ppc_stack_arg_stride);
  if (slot_va < sp || !IsGuestStackSlotReadable(memory, slot_va, sizeof(std::uint32_t))) {
    return 0U;
  }
  return memory.Read<std::uint32_t>(slot_va);
}

[[nodiscard]] inline std::int32_t ArgS32(const cpu::ppc::PPCContext& ctx,
                                         std::uint32_t index) noexcept {
  return static_cast<std::int32_t>(ArgU32(ctx, index));
}

[[nodiscard]] inline std::int64_t ArgS64(const cpu::ppc::PPCContext& ctx,
                                         std::uint32_t index) noexcept {
  return static_cast<std::int64_t>(ArgU64(ctx, index));
}

[[nodiscard]] inline std::uint32_t ArgGuestAddr(const cpu::ppc::PPCContext& ctx,
                                                std::uint32_t index) noexcept {
  return ArgU32(ctx, index);
}

[[nodiscard]] inline double ArgF64(const cpu::ppc::PPCContext& ctx,
                                   std::uint32_t fp_index) noexcept {
  if (fp_index >= 13U) {
    return 0.0;
  }
  return ctx.f[1U + fp_index];
}

[[nodiscard]] inline float ArgF32(const cpu::ppc::PPCContext& ctx,
                                  std::uint32_t fp_index) noexcept {
  return static_cast<float>(ArgF64(ctx, fp_index));
}

template <typename T>
[[nodiscard]] inline T* ArgPtr(const cpu::ppc::PPCContext& ctx, std::uint32_t index) noexcept {
  const std::uint32_t guest_addr = ArgU32(ctx, index);
  if (guest_addr == 0U || ctx.virtual_membase == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<T*>(ctx.virtual_membase +
                              memory::Memory::TranslateVirtualOffset(guest_addr));
}

template <typename T>
[[nodiscard]] inline T* ArgPtr(const memory::Memory& memory, const cpu::ppc::PPCContext& ctx,
                               std::uint32_t index) noexcept {
  const std::uint32_t guest_addr = ArgU32(memory, ctx, index);
  if (guest_addr == 0U || !memory.IsInitialized()) {
    return nullptr;
  }
  return reinterpret_cast<T*>(memory.TranslateVirtual(guest_addr));
}

inline void ReturnU32(cpu::ppc::PPCContext& ctx, std::uint32_t value) noexcept {
  ctx.r[3] = static_cast<std::uint64_t>(value);
}

inline void ReturnS32(cpu::ppc::PPCContext& ctx, std::int32_t value) noexcept {
  ctx.r[3] = static_cast<std::uint64_t>(static_cast<std::int64_t>(value));
}

inline void ReturnU64(cpu::ppc::PPCContext& ctx, std::uint64_t value) noexcept {
  ctx.r[3] = value;
}

// Sign-extends a 32-bit value into the full 64-bit GPR, matching what genuine Xenon
// kernel code produces (`lis r3, 0xC000` sign-extends), so failure codes stay negative
// for 64-bit signed compares (`cmpdi r3, 0; blt`).
[[nodiscard]] constexpr std::uint64_t SignExtendStatus(std::uint32_t status) noexcept {
  return static_cast<std::uint64_t>(static_cast<std::int64_t>(static_cast<std::int32_t>(status)));
}

inline void ReturnStatus(cpu::ppc::PPCContext& ctx, std::uint32_t nt_status) noexcept {
  ctx.r[3] = SignExtendStatus(nt_status);
}

// HRESULT returns (0x8007xxxx, 0x82DAxxxx, ...) are 32-bit signed LONG values.
inline void ReturnHResult(cpu::ppc::PPCContext& ctx, std::uint32_t hresult) noexcept {
  ctx.r[3] = SignExtendStatus(hresult);
}

inline void ReturnBool(cpu::ppc::PPCContext& ctx, bool value) noexcept {
  ctx.r[3] = value ? 1ULL : 0ULL;
}

inline void ReturnF64(cpu::ppc::PPCContext& ctx, double value) noexcept {
  ctx.f[1] = value;
}

// Guest string read/write utilities (for NT ANSI_STRING, UNICODE_STRING, and C strings).
[[nodiscard]] std::string ReadGuestString(const memory::Memory& memory, std::uint32_t guest_addr,
                                          std::size_t max_len = 4096U);
[[nodiscard]] std::string ReadGuestAnsiString(const memory::Memory& memory,
                                              std::uint32_t ansi_string_guest_ptr);
[[nodiscard]] std::string ReadGuestUnicodeString(const memory::Memory& memory,
                                                 std::uint32_t unicode_string_guest_ptr);
std::size_t WriteGuestString(memory::Memory& memory, std::uint32_t guest_addr,
                             std::string_view text, std::size_t max_bytes);

// ============================================================================
// HleThunkDispatcher: Ordinal Registry, Guest Thunk Region & A64 Extern Wiring
// ============================================================================

struct UnimplementedOrdinalHit {
  std::string library;
  std::uint16_t ordinal = 0U;
  std::string name;
  std::uint64_t hit_count = 0U;
};

class HleThunkDispatcher {
 public:
  // Dedicated kernel thunk region inside [0x80000000, 0x82000000) (covered by A64CodeCache's
  // flat indirection table and below standard title XEX2 load address 0x82000000).
  static constexpr std::uint32_t thunk_region_base = 0x80001000U;
  static constexpr std::uint32_t thunk_region_size = 0x00040000U;  // 256 KiB = 16,384 thunks
  static constexpr std::uint32_t thunk_stride = 16U;
  static constexpr std::uint32_t max_thunks = (thunk_region_size / thunk_stride) - 1U;
  // Last 16-byte slot in the kernel thunk region reserved for the pure-JIT cooperative unwind stub.
  static constexpr std::uint32_t terminate_unwind_guest_addr =
      thunk_region_base + (max_thunks * thunk_stride);
  // Sentinel written into PPCContext::scratch_u32 by DispatchExternCall when the current thread or
  // title is terminating so the compiled JIT thunk unwinds AFTER C++ frames have returned.
  static constexpr std::uint32_t hle_terminate_sentinel = 0x58455854U;

  // Extern call ID namespaces handled by DispatchExternCall:
  //   1. Direct compiled HLE stubs: hle_extern_id_base | hle_id
  //   2. Guest PPC `li r0, hle_id; sc; blr` import stubs: ppc_syscall_extern_base | lev
  static constexpr std::uint64_t hle_extern_id_mask = 0xFFFFFFFF00000000ULL;
  static constexpr std::uint64_t hle_extern_id_base = 0x484C450000000000ULL;
  static constexpr std::uint64_t ppc_syscall_extern_mask = 0xFFFFFFFFFFFF0000ULL;
  static constexpr std::uint64_t ppc_syscall_extern_base = 0x0000000053430000ULL;

  HleThunkDispatcher() = default;
  ~HleThunkDispatcher();

  HleThunkDispatcher(const HleThunkDispatcher&) = delete;
  HleThunkDispatcher& operator=(const HleThunkDispatcher&) = delete;
  HleThunkDispatcher(HleThunkDispatcher&&) = delete;
  HleThunkDispatcher& operator=(HleThunkDispatcher&&) = delete;

  [[nodiscard]] bool Initialize(KernelState* kernel_state, memory::Memory* memory,
                                ExportResolver* resolver, cpu::a64::A64Backend* backend = nullptr);
  void Shutdown();

  // Binds (or re-binds) an A64Backend, installing ExternCallHandler and compiling registered HLE
  // thunks directly into MAP_JIT for O(1) indirection-table dispatch.
  void AttachBackend(cpu::a64::A64Backend* backend);

  // Registers an HLE function handler for `(library, ordinal)`.
  // Updates ExportResolver, writes a 16-byte PPC64 thunk stub into the dedicated kernel thunk
  // region (0x80001000+), compiles the fast HIR extern-call stub into A64Backend if attached,
  // and returns the assigned guest thunk address.
  std::uint32_t RegisterHandler(std::string_view library, std::uint16_t ordinal,
                                std::string_view name, HleHandler handler);

  // Registers an exported kernel variable at `guest_address` in ExportResolver.
  std::uint32_t RegisterVariable(std::string_view library, std::uint16_t ordinal,
                                 std::string_view name, std::uint32_t guest_address);

  [[nodiscard]] std::uint32_t FindThunkAddress(std::string_view library,
                                               std::uint16_t ordinal) const;
  [[nodiscard]] std::uint32_t FindThunkAddressByName(std::string_view library,
                                                     std::string_view name) const;

  [[nodiscard]] bool IsThunkAddress(std::uint32_t guest_addr) const noexcept {
    return guest_addr >= thunk_region_base &&
           guest_addr < (thunk_region_base + thunk_region_size) &&
           ((guest_addr - thunk_region_base) % thunk_stride) == 0U;
  }

  // Ensures the HLE thunk at `thunk_guest_addr` is compiled into A64Backend (used by lazy resolve).
  [[nodiscard]] void* EnsureThunkCompiled(std::uint32_t thunk_guest_addr);

  // Compiles an in-module patched PPC64 syscall import stub (`li r0, dispatch_id; sc; blr`)
  // directly into a fast HIR extern call + cooperative termination unwind check at `guest_addr`.
  [[nodiscard]] void* CompileGuestSyscallStub(std::uint32_t guest_addr, std::uint32_t dispatch_id);

  // Central A64Backend::ExternCallHandler target invoked from MAP_JIT guest code.
  void DispatchExternCall(cpu::ppc::PPCContext* ctx, std::uint64_t extern_symbol_id);

  // Records an unimplemented ordinal hit in structured telemetry and emits ONE warning log per
  // unique `(library, ordinal)` without crashing.
  void RecordUnimplementedOrdinal(std::string_view library, std::uint16_t ordinal,
                                  std::string_view name = {});

  void SetUnimplementedDefaultStatus(std::uint32_t status) noexcept {
    unimplemented_default_status_.store(status, std::memory_order_release);
  }
  [[nodiscard]] std::uint32_t unimplemented_default_status() const noexcept {
    return unimplemented_default_status_.load(std::memory_order_acquire);
  }

  [[nodiscard]] std::vector<UnimplementedOrdinalHit> UnimplementedOrdinals() const;
  [[nodiscard]] std::size_t UniqueUnimplementedCount() const noexcept;
  [[nodiscard]] std::uint64_t TotalUnimplementedHits() const noexcept {
    return total_unimplemented_hits_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint64_t TotalDispatchedCalls() const noexcept {
    return total_dispatched_calls_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::size_t RegisteredHandlerCount() const noexcept;
  [[nodiscard]] std::size_t AllocatedThunkCount() const noexcept;
  [[nodiscard]] static bool IsHleTraceEnabled() noexcept;

 private:
  struct HandlerRecord {
    std::uint32_t hle_id = 0U;
    std::string library;
    std::uint16_t ordinal = 0U;
    std::string name;
    std::uint32_t thunk_guest_addr = 0U;
    HleHandler handler = nullptr;
  };

  void SeedMetadataFromResolver();
  void WriteGuestThunkStub(std::uint32_t thunk_guest_addr, std::uint32_t hle_id);
  void EnsureTerminateUnwindStubLocked();
  [[nodiscard]] void* CompileThunkIntoBackendLocked(const HandlerRecord& record);
  void DispatchExternCallImpl(cpu::ppc::PPCContext* ctx, std::uint64_t extern_symbol_id);
  void TraceHleCall(std::uint32_t hle_id, cpu::ppc::PPCContext& ctx);

  KernelState* kernel_state_ = nullptr;
  memory::Memory* memory_ = nullptr;
  ExportResolver* resolver_ = nullptr;
  cpu::a64::A64Backend* backend_ = nullptr;
  void* terminate_unwind_host_code_ = nullptr;
  bool thunk_region_allocated_ = false;
  bool initialized_ = false;

  static constexpr std::size_t fast_dispatch_slots = 4096U;

  mutable std::shared_mutex dispatch_mutex_;
  std::array<std::atomic<HleHandler>, fast_dispatch_slots> fast_handlers_{};
  std::vector<HandlerRecord> records_by_hle_id_;  // 1-indexed by hle_id (slot 0 unused)
  std::unordered_map<std::uint32_t, std::uint32_t> thunk_addr_to_hle_id_;
  std::uint32_t next_thunk_slot_ = 0U;

  mutable std::mutex unimpl_mutex_;
  std::unordered_map<std::string, UnimplementedOrdinalHit> unimplemented_hits_;
  std::atomic<std::uint64_t> total_unimplemented_hits_{0U};
  std::atomic<std::uint64_t> total_dispatched_calls_{0U};
  std::atomic<std::uint32_t> unimplemented_default_status_{x_status_success};
};

}  // namespace xello::kernel
