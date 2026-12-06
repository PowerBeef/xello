// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/memory/dirty_tracker.h"
#include "xello/memory/heap.h"
#include "xello/memory/mmio.h"

#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

namespace xello::memory {

// Registers canonical memory subsystem CVars (`memory.protect_zero`, `memory.scribble_heap`) in
// CVarRegistry::Instance() (idempotent; safe after CVarRegistry::ResetForTesting()).
void RegisterMemoryCVars();

// Configuration passed to Memory::Initialize.
struct MemoryConfig {
  bool protect_zero = true;
  bool scribble_heap = false;

  [[nodiscard]] static MemoryConfig FromCVars();
  [[nodiscard]] static MemoryConfig FromCVars(const MemoryConfig& fallback);
};

namespace detail {

template <typename T>
  requires(std::integral<T> || std::floating_point<T>)
[[nodiscard]] inline T ByteSwapBigEndian(T value) noexcept {
  if constexpr (sizeof(T) == 1U) {
    return value;
  } else if constexpr (std::integral<T>) {
    return std::byteswap(value);
  } else if constexpr (sizeof(T) == 4U) {
    return std::bit_cast<T>(std::byteswap(std::bit_cast<std::uint32_t>(value)));
  } else if constexpr (sizeof(T) == 8U) {
    return std::bit_cast<T>(std::byteswap(std::bit_cast<std::uint64_t>(value)));
  }
}

}  // namespace detail

// Complete Xbox 360 4 GiB guest virtual address space backed by one dedicated permanently-RW,
// 16 KiB-aligned 512 MiB physical RAM arena for zero-copy Apple Silicon UMA Metal 4.1 access.
class Memory {
 public:
  Memory();
  ~Memory();

  Memory(const Memory&) = delete;
  Memory& operator=(const Memory&) = delete;
  Memory(Memory&&) = delete;
  Memory& operator=(Memory&&) = delete;

  [[nodiscard]] bool Initialize();
  [[nodiscard]] bool Initialize(const MemoryConfig& config);
  void Shutdown();

  [[nodiscard]] bool IsInitialized() const noexcept { return initialized_; }
  [[nodiscard]] bool IsFastmemMmioGuardActive() const noexcept {
    return initialized_ && fastmem_mmio_guard_active_;
  }
  [[nodiscard]] const MemoryConfig& Config() const noexcept { return config_; }

  // Runtime CVar sync helpers (S6-APP-01): update zero-page guard and heap scribble flags cleanly
  // post-initialization (e.g. after applying per-title profiles).
  void SetProtectZero(bool enabled);
  void SetScribbleHeap(bool enabled);

  // Contiguous 4 GiB + 16 KiB guest virtual reservation base (ARM64 JIT pinned x20).
  [[nodiscard]] std::uint8_t* virtual_membase() const noexcept { return virtual_membase_; }

  // Dedicated permanently PROT_READ|PROT_WRITE 16 KiB-aligned 512 MiB physical RAM backing
  // (ARM64 JIT pinned x21 & Metal 4.1 zero-copy newBufferWithBytesNoCopy: backing).
  // NON-NEGOTIABLE INVARIANT: mprotect / mach_vm_protect is NEVER called on this region.
  [[nodiscard]] std::uint8_t* physical_ram_backing_rw() const noexcept {
    return physical_ram_backing_rw_;
  }

  // 128-byte aligned 128 KiB byte-per-page dirty table (ARM64 JIT pinned x22).
  [[nodiscard]] std::uint8_t* dirty_table_base() noexcept {
    return dirty_tracker_ ? dirty_tracker_->RawTableData() : nullptr;
  }

  [[nodiscard]] const std::uint8_t* dirty_table_base() const noexcept {
    return dirty_tracker_ ? dirty_tracker_->RawTableData() : nullptr;
  }

  // Exact branchless 64-bit translation offset matching the ARM64 JIT sequence:
  //   0x00000000..0xDFFFFFFF -> ea
  //   0xE0000000..0xFFFFFFFF -> ea + 0x1000 (0xFFFFF000 wraps cleanly into the 16 KiB remapped
  //   tail)
  [[nodiscard]] static constexpr std::uint64_t TranslateVirtualOffset(
      std::uint32_t guest_addr) noexcept {
    const std::uint64_t ea = guest_addr;
    return (guest_addr >= physical_mirror_4k_base) ? (ea + physical_mirror_4k_offset) : ea;
  }

  [[nodiscard]] inline std::uint8_t* TranslateVirtual(std::uint32_t guest_addr) const noexcept {
    return virtual_membase_ + TranslateVirtualOffset(guest_addr);
  }

  // Returns nullptr for addresses inside the unbacked VM_PROT_NONE [0x7F000000, 0x7FFFFFFF]
  // fastmem MMIO guard window so C++ callers probing host pointers can avoid faulting.
  [[nodiscard]] inline std::uint8_t* TranslateVirtualSafe(std::uint32_t guest_addr) const noexcept {
    if (!initialized_ || IsMmioWindowAddress(guest_addr)) {
      return nullptr;
    }
    return TranslateVirtual(guest_addr);
  }

  [[nodiscard]] inline std::uint8_t* TranslatePhysical(std::uint32_t phys_addr) const noexcept {
    return physical_ram_backing_rw_ + (phys_addr & physical_address_mask);
  }

  [[nodiscard]] static constexpr bool IsMmioWindowAddress(std::uint32_t guest_addr) noexcept {
    return guest_addr >= mmio_region_base &&
           guest_addr <= (mmio_region_base + mmio_region_size - 1U);
  }

  [[nodiscard]] static constexpr bool OverlapsMmioWindow(std::uint32_t guest_addr,
                                                         std::size_t size) noexcept {
    if (size == 0U) {
      return false;
    }
    const std::uint64_t start = guest_addr;
    const std::uint64_t end = start + size;
    return start < (static_cast<std::uint64_t>(mmio_region_base) + mmio_region_size) &&
           end > mmio_region_base;
  }

  [[nodiscard]] static constexpr bool IsPhysicalMirrorAddress(std::uint32_t guest_addr) noexcept {
    return guest_addr >= physical_mirror_64k_base;
  }

  [[nodiscard]] static constexpr std::uint32_t PhysicalMirrorToPhysical(
      std::uint32_t guest_addr) noexcept {
    return PhysicalHeap::MirrorAddressToPhysical(guest_addr);
  }

  [[nodiscard]] static constexpr std::uint32_t PhysicalToVirtualMirror(
      std::uint32_t phys_addr, PhysicalMirror mirror) noexcept {
    return PhysicalHeap::PhysicalToMirrorAddress(phys_addr, mirror);
  }

  // Typed big-endian guest memory loads and stores.
  // Reads/writes touching the VM_PROT_NONE [0x7F000000, 0x7FFFFFFF] fastmem MMIO guard window
  // route cleanly through MmioRegistry without faulting host C++ callers.
  // Physical-mirror writes enforce strict store-before-dirty ordering in DirtyTracker.
  template <typename T>
    requires(std::integral<T> || std::floating_point<T>)
  [[nodiscard]] T Read(std::uint32_t guest_addr) const {
    if (guest_addr >= mmio_region_base && guest_addr <= (mmio_region_base + mmio_region_size -
                                                         static_cast<std::uint32_t>(sizeof(T)))) {
      if constexpr (sizeof(T) == 1U) {
        std::uint8_t mmio_value = 0U;
        (void)mmio_registry_.Read8(guest_addr, &mmio_value);
        return std::bit_cast<T>(mmio_value);
      } else if constexpr (sizeof(T) == 2U) {
        std::uint16_t mmio_value = 0U;
        (void)mmio_registry_.Read16(guest_addr, &mmio_value);
        return std::bit_cast<T>(mmio_value);
      } else if constexpr (sizeof(T) == 4U) {
        std::uint32_t mmio_value = 0U;
        (void)mmio_registry_.Read32(guest_addr, &mmio_value);
        return std::bit_cast<T>(mmio_value);
      } else if constexpr (sizeof(T) == 8U) {
        std::uint64_t mmio_value = 0ULL;
        (void)mmio_registry_.Read64(guest_addr, &mmio_value);
        return std::bit_cast<T>(mmio_value);
      }
    }
    if (OverlapsMmioWindow(guest_addr, sizeof(T))) {
      T raw_mmio{};
      CopyFromGuest(&raw_mmio, guest_addr, sizeof(T));
      return detail::ByteSwapBigEndian(raw_mmio);
    }
    T raw{};
    if constexpr (sizeof(T) > 1U) {
      const std::uint64_t end = static_cast<std::uint64_t>(guest_addr) + sizeof(T);
      if (guest_addr < physical_mirror_4k_base && end > physical_mirror_4k_base) {
        const auto first_part = static_cast<std::size_t>(physical_mirror_4k_base - guest_addr);
        auto* raw_bytes = reinterpret_cast<std::uint8_t*>(&raw);
        std::memcpy(raw_bytes, TranslateVirtual(guest_addr), first_part);
        std::memcpy(raw_bytes + first_part, TranslateVirtual(physical_mirror_4k_base),
                    sizeof(T) - first_part);
        return detail::ByteSwapBigEndian(raw);
      }
    }
    if (guest_addr < physical_mirror_64k_base) {
      const ShadowPageEntry sp0 = shadow_page_table_.LoadAddress(guest_addr);
      const ShadowPageEntry sp1 = (sizeof(T) > 1U)
                                      ? shadow_page_table_.LoadAddress(
                                            guest_addr + static_cast<std::uint32_t>(sizeof(T) - 1U))
                                      : sp0;
      if ((sp0.IsMixedHostPage() || sp0.IsGuard() || sp1.IsMixedHostPage() || sp1.IsGuard()) &&
          ReadGuardedVirtualBytes(guest_addr, &raw, sizeof(T))) {
        return detail::ByteSwapBigEndian(raw);
      }
    }
    std::memcpy(&raw, TranslateVirtual(guest_addr), sizeof(T));
    return detail::ByteSwapBigEndian(raw);
  }

  template <typename T>
    requires(std::integral<T> || std::floating_point<T>)
  void Write(std::uint32_t guest_addr, T value) {
    if (guest_addr >= mmio_region_base && guest_addr <= (mmio_region_base + mmio_region_size -
                                                         static_cast<std::uint32_t>(sizeof(T)))) {
      if constexpr (sizeof(T) == 1U) {
        (void)mmio_registry_.Write8(guest_addr, std::bit_cast<std::uint8_t>(value));
        return;
      } else if constexpr (sizeof(T) == 2U) {
        (void)mmio_registry_.Write16(guest_addr, std::bit_cast<std::uint16_t>(value));
        return;
      } else if constexpr (sizeof(T) == 4U) {
        (void)mmio_registry_.Write32(guest_addr, std::bit_cast<std::uint32_t>(value));
        return;
      } else if constexpr (sizeof(T) == 8U) {
        (void)mmio_registry_.Write64(guest_addr, std::bit_cast<std::uint64_t>(value));
        return;
      }
    }
    const T encoded = detail::ByteSwapBigEndian(value);
    if (OverlapsMmioWindow(guest_addr, sizeof(T))) {
      CopyToGuest(guest_addr, &encoded, sizeof(T));
      return;
    }
    const std::uint64_t end = static_cast<std::uint64_t>(guest_addr) + sizeof(T);
    if (guest_addr < physical_mirror_64k_base && end <= physical_mirror_64k_base) {
      const ShadowPageEntry sp0 = shadow_page_table_.LoadAddress(guest_addr);
      const ShadowPageEntry sp1 = (sizeof(T) > 1U)
                                      ? shadow_page_table_.LoadAddress(
                                            guest_addr + static_cast<std::uint32_t>(sizeof(T) - 1U))
                                      : sp0;
      if ((sp0.IsMixedHostPage() || sp0.IsGuard() || sp1.IsMixedHostPage() || sp1.IsGuard()) &&
          WriteGuardedVirtualBytes(guest_addr, &encoded, sizeof(T))) {
        return;
      }
    }
    if constexpr (sizeof(T) > 1U) {
      if (guest_addr < physical_mirror_4k_base && end > physical_mirror_4k_base) {
        const auto first_part = static_cast<std::size_t>(physical_mirror_4k_base - guest_addr);
        const auto* enc_bytes = reinterpret_cast<const std::uint8_t*>(&encoded);
        std::memcpy(TranslateVirtual(guest_addr), enc_bytes, first_part);
        std::memcpy(TranslateVirtual(physical_mirror_4k_base), enc_bytes + first_part,
                    sizeof(T) - first_part);
      } else {
        std::memcpy(TranslateVirtual(guest_addr), &encoded, sizeof(T));
      }
    } else {
      std::memcpy(TranslateVirtual(guest_addr), &encoded, sizeof(T));
    }
    if (end > physical_mirror_64k_base && dirty_tracker_) {
      if (IsPhysicalMirrorAddress(guest_addr)) {
        dirty_tracker_->MarkPhysicalAddressDirty(PhysicalMirrorToPhysical(guest_addr));
      }
      if constexpr (sizeof(T) > 1U) {
        const auto last_guest = static_cast<std::uint32_t>(end - 1ULL);
        if (IsPhysicalMirrorAddress(last_guest)) {
          dirty_tracker_->MarkPhysicalAddressDirty(PhysicalMirrorToPhysical(last_guest));
        }
      }
    }
  }

  void CopyToGuest(std::uint32_t guest_addr, const void* src, std::size_t size);
  void CopyFromGuest(void* dst, std::uint32_t guest_addr, std::size_t size) const;
  void FillGuest(std::uint32_t guest_addr, std::uint8_t value, std::size_t size);
  void ZeroGuest(std::uint32_t guest_addr, std::size_t size);

  // Heap region accessors.
  [[nodiscard]] VirtualHeap& virtual_heap_4k() noexcept { return *virtual_heap_4k_; }
  [[nodiscard]] const VirtualHeap& virtual_heap_4k() const noexcept { return *virtual_heap_4k_; }

  [[nodiscard]] VirtualHeap& virtual_heap_64k() noexcept { return *virtual_heap_64k_; }
  [[nodiscard]] const VirtualHeap& virtual_heap_64k() const noexcept { return *virtual_heap_64k_; }

  [[nodiscard]] VirtualHeap& title_heap() noexcept { return *title_heap_; }
  [[nodiscard]] const VirtualHeap& title_heap() const noexcept { return *title_heap_; }

  [[nodiscard]] PhysicalHeap& physical_heap() noexcept { return *physical_heap_; }
  [[nodiscard]] const PhysicalHeap& physical_heap() const noexcept { return *physical_heap_; }

  [[nodiscard]] Heap* LookupHeap(std::uint32_t guest_addr) noexcept;
  [[nodiscard]] const Heap* LookupHeap(std::uint32_t guest_addr) const noexcept;

  // High-level convenience heap dispatchers.
  [[nodiscard]] std::uint32_t AllocateVirtual(std::uint32_t size, std::uint32_t alignment,
                                              PageAccess access, bool use_64k_heap = false,
                                              AllocationFlags flags = {});
  [[nodiscard]] std::uint32_t AllocatePhysical(std::uint32_t size, std::uint32_t alignment,
                                               PageAccess access,
                                               PhysicalMirror mirror = PhysicalMirror::kMirror64K,
                                               AllocationFlags flags = {});
  [[nodiscard]] bool AllocateAt(std::uint32_t guest_addr, std::uint32_t size, PageAccess access);
  bool Deallocate(std::uint32_t guest_addr, std::uint32_t* out_size = nullptr);
  bool Protect(std::uint32_t guest_addr, std::uint32_t size, PageAccess new_access,
               PageAccess* out_old_access = nullptr);
  // [P1-MEM-06]: Sets/clears 4 KiB PAGE_GUARD on virtual heap pages and consumes one-shot guard.
  bool SetGuardPage(std::uint32_t guest_addr, std::uint32_t size, bool guard);
  bool ConsumeGuardPage(std::uint32_t guest_addr);
  [[nodiscard]] bool ReadGuardedVirtualBytes(std::uint32_t guest_addr, void* dst,
                                             std::size_t size) const noexcept;
  [[nodiscard]] bool WriteGuardedVirtualBytes(std::uint32_t guest_addr, const void* src,
                                              std::size_t size) noexcept;
  [[nodiscard]] bool FillGuardedVirtualBytes(std::uint32_t guest_addr, std::uint8_t value,
                                             std::size_t size) noexcept;
  [[nodiscard]] std::uint32_t QuerySize(std::uint32_t guest_addr) const;
  [[nodiscard]] PageAccess QueryProtect(std::uint32_t guest_addr) const;

  // Subsystem accessors.
  [[nodiscard]] ShadowPageTable& shadow_page_table() noexcept { return shadow_page_table_; }
  [[nodiscard]] const ShadowPageTable& shadow_page_table() const noexcept {
    return shadow_page_table_;
  }

  [[nodiscard]] DirtyTracker& dirty_tracker() noexcept { return *dirty_tracker_; }
  [[nodiscard]] const DirtyTracker& dirty_tracker() const noexcept { return *dirty_tracker_; }

  [[nodiscard]] MmioRegistry& mmio_registry() noexcept { return mmio_registry_; }
  [[nodiscard]] const MmioRegistry& mmio_registry() const noexcept { return mmio_registry_; }

  // Total metadata footprint outside the 512 MiB physical backing (KPI: <= 8 MiB).
  [[nodiscard]] std::size_t TotalMetadataBytes() const noexcept;

 private:
  bool MapPhysicalMirror(std::uint64_t virtual_offset, std::uint64_t physical_offset,
                         std::uint64_t size);

  bool initialized_ = false;
  bool fastmem_mmio_guard_active_ = false;
  MemoryConfig config_{};
  std::uint8_t* physical_ram_backing_rw_ = nullptr;
  std::uint8_t* virtual_membase_ = nullptr;

  ShadowPageTable shadow_page_table_;
  std::unique_ptr<DirtyTracker> dirty_tracker_;
  MmioRegistry mmio_registry_;

  std::unique_ptr<VirtualHeap> virtual_heap_4k_;
  std::unique_ptr<VirtualHeap> virtual_heap_64k_;
  std::unique_ptr<VirtualHeap> title_heap_;
  std::unique_ptr<PhysicalHeap> physical_heap_;
};

}  // namespace xello::memory
