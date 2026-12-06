// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/memory/heap.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <mach/vm_prot.h>
#include <sys/mman.h>

namespace xello::memory {

namespace {

[[nodiscard]] constexpr std::uint32_t AlignUpPageCount(std::uint64_t bytes, std::uint32_t page_size,
                                                       std::uint32_t page_shift) noexcept {
  const std::uint64_t rounded = (bytes + static_cast<std::uint64_t>(page_size) - 1ULL);
  return static_cast<std::uint32_t>(rounded >> page_shift);
}

[[nodiscard]] constexpr std::uint32_t RoundUpAlignment(std::uint32_t requested,
                                                       std::uint32_t minimum) noexcept {
  if (requested <= minimum) {
    return minimum;
  }
  if (std::has_single_bit(requested)) {
    return requested;
  }
  if (requested > 0x80000000U) {
    return 0x80000000U;
  }
  return std::bit_ceil(requested);
}

[[nodiscard]] constexpr vm_prot_t ToHostVmProt(PageAccess access) noexcept {
  // Guest virtual RAM NEVER receives VM_PROT_EXECUTE (guest code runs from MAP_JIT).
  auto prot = static_cast<unsigned>(VM_PROT_NONE);
  if (HasReadAccess(access)) {
    prot |= static_cast<unsigned>(VM_PROT_READ);
  }
  if (HasWriteAccess(access)) {
    prot |= static_cast<unsigned>(VM_PROT_WRITE);
  }
  return static_cast<vm_prot_t>(prot);
}

[[nodiscard]] bool BitmapTest(const std::vector<std::uint64_t>& bitmap,
                              std::uint32_t page) noexcept {
  const auto word_index = static_cast<std::size_t>(page >> 6U);
  const std::uint64_t mask = 1ULL << (page & 63U);
  return (bitmap[word_index] & mask) != 0ULL;
}

void BitmapSetRange(std::vector<std::uint64_t>& bitmap, std::uint32_t first_page,
                    std::uint32_t page_count, bool value) noexcept {
  std::uint32_t page = first_page;
  const std::uint32_t end = first_page + page_count;

  while (page < end) {
    const auto word_index = static_cast<std::size_t>(page >> 6U);
    const std::uint32_t bit_offset = page & 63U;
    const std::uint32_t remaining = end - page;
    const std::uint32_t bits_in_word = std::min<std::uint32_t>(64U - bit_offset, remaining);
    const std::uint64_t mask =
        (bits_in_word == 64U) ? ~0ULL : (((1ULL << bits_in_word) - 1ULL) << bit_offset);
    if (value) {
      bitmap[word_index] |= mask;
    } else {
      bitmap[word_index] &= ~mask;
    }
    page += bits_in_word;
  }
}

[[nodiscard]] bool BitmapIsRangeFree(const std::vector<std::uint64_t>& bitmap,
                                     std::uint32_t first_page, std::uint32_t page_count) noexcept {
  std::uint32_t page = first_page;
  const std::uint32_t end = first_page + page_count;

  while (page < end) {
    const auto word_index = static_cast<std::size_t>(page >> 6U);
    const std::uint32_t bit_offset = page & 63U;
    const std::uint32_t remaining = end - page;
    const std::uint32_t bits_in_word = std::min<std::uint32_t>(64U - bit_offset, remaining);
    const std::uint64_t mask =
        (bits_in_word == 64U) ? ~0ULL : (((1ULL << bits_in_word) - 1ULL) << bit_offset);
    if ((bitmap[word_index] & mask) != 0ULL) {
      return false;
    }
    page += bits_in_word;
  }
  return true;
}

}  // namespace

// =============================================================================
// VirtualHeap
// =============================================================================

VirtualHeap::VirtualHeap(std::uint32_t heap_base, std::uint32_t heap_size, std::uint32_t page_size,
                         std::uint8_t* virtual_membase, ShadowPageTable* shadow_table,
                         bool scribble_heap, bool protect_zero)
    : heap_base_(heap_base),
      heap_size_(heap_size),
      page_size_(page_size),
      page_shift_(static_cast<std::uint32_t>(std::countr_zero(page_size))),
      total_pages_(heap_size >> page_shift_),
      virtual_membase_(virtual_membase),
      shadow_table_(shadow_table),
      scribble_heap_(scribble_heap),
      protect_zero_(protect_zero && heap_base == 0U),
      allocated_bitmap_((total_pages_ + 63U) / 64U, 0ULL) {
  if (heap_base_ == 0U && total_pages_ > 0U) {
    // Reserve guest page 0 (0x0000..0x0FFF) so dynamic Allocate() never returns 0.
    // When protect_zero_ == true, page 0 is logically guarded (kNoAccess) in ShadowPageEntry
    // while leaving sibling 4 KiB pages 0x1000..0x3FFF freely allocatable without host faults.
    MarkBitmapRangeLocked(0U, 1U, true);
    allocated_pages_ = 1U;
    next_search_page_ = std::max<std::uint32_t>(1U, host_page_size_16k >> page_shift_);

    ShadowPageEntry zero_entry{};
    zero_entry.SetAllocated(true);
    if (protect_zero_) {
      zero_entry.SetGuard(true);
      zero_entry.SetAccess(PageAccess::kNoAccess);
    } else {
      zero_entry.SetGuard(false);
      zero_entry.SetAccess(PageAccess::kReadWrite);
    }

    const std::uint32_t sub_pages = page_size_ >> guest_page_shift_4k;
    shadow_table_->SetRange(0U, sub_pages, zero_entry);

    if (!protect_zero_) {
      SyncHostProtectionRangeLocked(0U, page_size_);
      std::memset(virtual_membase_, 0, page_size_);
    } else {
      SyncHostProtectionRangeLocked(0U, page_size_);
    }
  }
}

VirtualHeap::~VirtualHeap() {
  std::scoped_lock lock(mutex_);
  for (const auto& [_, alias_ptr] : guarded_host_aliases_) {
    if (alias_ptr != nullptr) {
      (void)::mach_vm_deallocate(mach_task_self(), reinterpret_cast<mach_vm_address_t>(alias_ptr),
                                 host_page_size_16k);
    }
  }
  guarded_host_aliases_.clear();
}

std::uint32_t VirtualHeap::AllocatedPageCount() const noexcept {
  std::scoped_lock lock(mutex_);
  return allocated_pages_;
}

std::size_t VirtualHeap::MetadataBytes() const noexcept {
  std::scoped_lock lock(mutex_);
  // Approximate per-node overhead of std::map (3 pointers + color + value).
  constexpr std::size_t map_node_estimate =
      sizeof(std::pair<const std::uint32_t, AllocationRecord>) + (4U * sizeof(void*));
  constexpr std::size_t alias_node_estimate =
      sizeof(std::pair<const std::uint32_t, std::uint8_t*>) + (2U * sizeof(void*));
  return sizeof(VirtualHeap) + (allocated_bitmap_.capacity() * sizeof(std::uint64_t)) +
         (allocations_.size() * map_node_estimate) +
         (guarded_host_aliases_.size() * alias_node_estimate);
}

bool VirtualHeap::ContainsAddress(std::uint32_t guest_address) const noexcept {
  const std::uint64_t addr = guest_address;
  const std::uint64_t base = heap_base_;
  return addr >= base && addr < (base + heap_size_);
}

std::uint32_t VirtualHeap::Allocate(std::uint32_t size, std::uint32_t alignment, PageAccess access,
                                    AllocationFlags flags) {
  if (size == 0U || size > heap_size_) {
    return 0U;
  }

  const std::uint32_t page_count = AlignUpPageCount(size, page_size_, page_shift_);
  if (page_count == 0U || page_count > total_pages_) {
    return 0U;
  }

  std::uint32_t effective_align = RoundUpAlignment(alignment, page_size_);
  if (flags.align_to_host_16k && effective_align < host_page_size_16k) {
    effective_align = host_page_size_16k;
  }
  const std::uint32_t page_alignment = std::max<std::uint32_t>(1U, effective_align >> page_shift_);

  std::scoped_lock lock(mutex_);
  std::uint32_t first_page = 0U;
  if (!FindFreeRangeLocked(page_count, page_alignment, flags.top_down, &first_page)) {
    return 0U;
  }

  CommitAllocationLocked(first_page, page_count, access, flags.zero_initialize);
  if (!flags.top_down) {
    next_search_page_ = std::min(total_pages_, first_page + page_count);
  }
  return heap_base_ + (first_page << page_shift_);
}

bool VirtualHeap::AllocateAt(std::uint32_t guest_address, std::uint32_t size, PageAccess access) {
  if (size == 0U || !ContainsAddress(guest_address)) {
    return false;
  }

  const std::uint64_t aligned_start =
      static_cast<std::uint64_t>(guest_address) & ~static_cast<std::uint64_t>(page_size_ - 1U);
  const std::uint64_t raw_end = static_cast<std::uint64_t>(guest_address) + size;
  const std::uint64_t aligned_end =
      (raw_end + page_size_ - 1ULL) & ~static_cast<std::uint64_t>(page_size_ - 1U);
  const std::uint64_t heap_end = static_cast<std::uint64_t>(heap_base_) + heap_size_;
  if (aligned_start < heap_base_ || aligned_end > heap_end || aligned_end <= aligned_start) {
    return false;
  }

  const auto first_page = static_cast<std::uint32_t>((aligned_start - heap_base_) >> page_shift_);
  const auto page_count = static_cast<std::uint32_t>((aligned_end - aligned_start) >> page_shift_);

  std::scoped_lock lock(mutex_);
  if (!IsRangeFreeLocked(first_page, page_count)) {
    return false;
  }

  CommitAllocationLocked(first_page, page_count, access, true);
  return true;
}

bool VirtualHeap::Deallocate(std::uint32_t guest_address, std::uint32_t* out_size) {
  if (!ContainsAddress(guest_address)) {
    return false;
  }

  std::scoped_lock lock(mutex_);
  const auto it = allocations_.find(guest_address);
  if (it == allocations_.end()) {
    return false;
  }

  const AllocationRecord record = it->second;
  allocations_.erase(it);

  const std::uint32_t byte_size = record.page_count << page_shift_;
  MarkBitmapRangeLocked(record.first_page, record.page_count, false);
  allocated_pages_ -= record.page_count;
  next_search_page_ = std::min(next_search_page_, record.first_page);

  const std::uint32_t first_4k = guest_address >> guest_page_shift_4k;
  const std::uint32_t count_4k = byte_size >> guest_page_shift_4k;
  shadow_table_->SetRange(first_4k, count_4k, ShadowPageEntry{});

  // [S7-CPU-06]: Reclaim physical backing for completely unallocated 16 KiB host pages via
  // MADV_FREE before SyncHostProtectionRangeLocked sets VM_PROT_NONE (XNU requires writable
  // host protection on MADV_FREE; never discard a 16 KiB host page with live 4 KiB siblings!).
  if (virtual_membase_ != nullptr) {
    const std::uint64_t host_start = static_cast<std::uint64_t>(guest_address) &
                                     ~static_cast<std::uint64_t>(host_page_size_16k - 1U);
    const std::uint64_t host_end =
        (static_cast<std::uint64_t>(guest_address) + byte_size + host_page_size_16k - 1ULL) &
        ~static_cast<std::uint64_t>(host_page_size_16k - 1U);
    constexpr std::uint32_t k_sub_pages_per_16k = host_page_size_16k >> guest_page_shift_4k;
    auto is_host_page_completely_free = [&](std::uint64_t host_off) noexcept -> bool {
      const auto base_4k = static_cast<std::uint32_t>(host_off >> guest_page_shift_4k);
      for (std::uint32_t sp = 0U; sp < k_sub_pages_per_16k; ++sp) {
        if (shadow_table_->Load(base_4k + sp).IsAllocated()) {
          return false;
        }
      }
      return true;
    };

    std::uint64_t run_start = 0ULL;
    std::uint64_t run_bytes = 0ULL;
    auto flush_madvise_run = [&]() noexcept {
      if (run_bytes == 0ULL) {
        return;
      }
      void* const host_ptr = virtual_membase_ + run_start;
      (void)::mach_vm_protect(mach_task_self(), reinterpret_cast<mach_vm_address_t>(host_ptr),
                              static_cast<mach_vm_size_t>(run_bytes), FALSE,
                              VM_PROT_READ | VM_PROT_WRITE);
      (void)::madvise(host_ptr, static_cast<std::size_t>(run_bytes), MADV_FREE);
      run_bytes = 0ULL;
    };
    for (std::uint64_t off = host_start; off < host_end; off += host_page_size_16k) {
      if (is_host_page_completely_free(off)) {
        if (run_bytes == 0ULL) {
          run_start = off;
        }
        run_bytes += host_page_size_16k;
      } else {
        flush_madvise_run();
      }
    }
    flush_madvise_run();
  }

  SyncHostProtectionRangeLocked(guest_address, byte_size);

  if (out_size != nullptr) {
    *out_size = byte_size;
  }
  return true;
}

bool VirtualHeap::Protect(std::uint32_t guest_address, std::uint32_t size, PageAccess new_access,
                          PageAccess* out_old_access) {
  if (size == 0U || !ContainsAddress(guest_address)) {
    return false;
  }

  const std::uint64_t start_4k = static_cast<std::uint64_t>(guest_address) &
                                 ~static_cast<std::uint64_t>(guest_page_size_4k - 1U);
  const std::uint64_t raw_end = static_cast<std::uint64_t>(guest_address) + size;
  const std::uint64_t end_4k =
      (raw_end + guest_page_size_4k - 1ULL) & ~static_cast<std::uint64_t>(guest_page_size_4k - 1U);
  const std::uint64_t heap_end = static_cast<std::uint64_t>(heap_base_) + heap_size_;
  if (start_4k < heap_base_ || end_4k > heap_end || end_4k <= start_4k) {
    return false;
  }

  const auto first_4k_page = static_cast<std::uint32_t>(start_4k >> guest_page_shift_4k);
  const auto page_count_4k = static_cast<std::uint32_t>((end_4k - start_4k) >> guest_page_shift_4k);

  std::scoped_lock lock(mutex_);
  for (std::uint32_t i = 0U; i < page_count_4k; ++i) {
    if (!shadow_table_->Load(first_4k_page + i).IsAllocated()) {
      return false;
    }
  }

  for (std::uint32_t i = 0U; i < page_count_4k; ++i) {
    const std::uint32_t page = first_4k_page + i;
    if (heap_base_ == 0U && page == 0U) {
      page_zero_explicitly_protected_ = true;
    }
    const ShadowPageEntry old_entry =
        shadow_table_->UpdateEntry(page, [this, page, new_access](ShadowPageEntry& entry) noexcept {
          entry.SetAccess(new_access);
          if (heap_base_ == 0U && page == 0U) {
            entry.SetGuard(new_access == PageAccess::kNoAccess);
          }
        });
    if (i == 0U && out_old_access != nullptr) {
      *out_old_access = old_entry.Access();
    }
  }

  SyncHostProtectionRangeLocked(static_cast<std::uint32_t>(start_4k),
                                static_cast<std::uint32_t>(end_4k - start_4k));
  return true;
}

std::uint32_t VirtualHeap::QuerySize(std::uint32_t guest_address) const {
  if (!ContainsAddress(guest_address)) {
    return 0U;
  }
  const std::uint32_t query_page = (guest_address - heap_base_) >> page_shift_;
  std::scoped_lock lock(mutex_);
  auto it = allocations_.upper_bound(guest_address);
  if (it == allocations_.begin()) {
    return 0U;
  }
  --it;
  const std::uint32_t end_page = it->second.first_page + it->second.page_count;
  if (query_page >= it->second.first_page && query_page < end_page) {
    return (end_page - query_page) << page_shift_;
  }
  return 0U;
}

PageAccess VirtualHeap::QueryProtect(std::uint32_t guest_address) const {
  if (!ContainsAddress(guest_address)) {
    return PageAccess::kNoAccess;
  }
  return shadow_table_->LoadAddress(guest_address).Access();
}

bool VirtualHeap::IsZeroPageProtected() const noexcept {
  std::scoped_lock lock(mutex_);
  return protect_zero_;
}

void VirtualHeap::SetProtectZero(bool enabled) noexcept {
  if (heap_base_ != 0U || total_pages_ == 0U || shadow_table_ == nullptr ||
      virtual_membase_ == nullptr) {
    return;
  }
  std::scoped_lock lock(mutex_);
  const bool was_protected = protect_zero_;
  protect_zero_ = enabled;

  // [S7-CPU-06]: Never clobber guest page 0 if it is owned by an explicit allocation, was
  // explicitly re-protected by guest code via Protect(0, ...), carries translated code, or if
  // the requested protect_zero state is already active!
  if (enabled == was_protected || allocations_.contains(0U) || page_zero_explicitly_protected_) {
    return;
  }
  const ShadowPageEntry cur0 = shadow_table_->Load(0U);
  if (cur0.HasTranslatedCode()) {
    return;
  }

  const bool should_zero_clear =
      was_protected && !protect_zero_ && cur0.IsGuard() && cur0.Access() == PageAccess::kNoAccess;
  const std::uint32_t sub_pages = page_size_ >> guest_page_shift_4k;
  for (std::uint32_t p = 0U; p < sub_pages; ++p) {
    (void)shadow_table_->UpdateEntry(p, [this](ShadowPageEntry& entry) noexcept {
      entry.SetAllocated(true);
      if (protect_zero_) {
        entry.SetGuard(true);
        entry.SetAccess(PageAccess::kNoAccess);
      } else {
        entry.SetGuard(false);
        entry.SetAccess(PageAccess::kReadWrite);
      }
    });
  }
  SyncHostProtectionRangeLocked(0U, page_size_);
  if (should_zero_clear) {
    std::memset(virtual_membase_, 0, page_size_);
  }
}

void VirtualHeap::SetScribbleHeap(bool enabled) noexcept {
  std::scoped_lock lock(mutex_);
  scribble_heap_ = enabled;
}

bool VirtualHeap::IsScribbleHeapEnabled() const noexcept {
  std::scoped_lock lock(mutex_);
  return scribble_heap_;
}

bool VirtualHeap::SetGuardPage(std::uint32_t guest_address, std::uint32_t size, bool guard) {
  if (size == 0U || !ContainsAddress(guest_address) || shadow_table_ == nullptr) {
    return false;
  }
  const std::uint64_t start_4k = static_cast<std::uint64_t>(guest_address) &
                                 ~static_cast<std::uint64_t>(guest_page_size_4k - 1U);
  const std::uint64_t raw_end = static_cast<std::uint64_t>(guest_address) + size;
  const std::uint64_t end_4k =
      (raw_end + guest_page_size_4k - 1ULL) & ~static_cast<std::uint64_t>(guest_page_size_4k - 1U);
  const std::uint64_t heap_end = static_cast<std::uint64_t>(heap_base_) + heap_size_;
  if (start_4k < heap_base_ || end_4k > heap_end || end_4k <= start_4k) {
    return false;
  }

  const auto first_4k = static_cast<std::uint32_t>(start_4k >> guest_page_shift_4k);
  const auto count_4k = static_cast<std::uint32_t>((end_4k - start_4k) >> guest_page_shift_4k);

  std::scoped_lock lock(mutex_);
  for (std::uint32_t i = 0U; i < count_4k; ++i) {
    if (!shadow_table_->Load(first_4k + i).IsAllocated()) {
      return false;
    }
  }
  for (std::uint32_t i = 0U; i < count_4k; ++i) {
    (void)shadow_table_->UpdateEntry(
        first_4k + i, [guard](ShadowPageEntry& entry) noexcept { entry.SetGuard(guard); });
  }
  SyncHostProtectionRangeLocked(static_cast<std::uint32_t>(start_4k),
                                static_cast<std::uint32_t>(end_4k - start_4k));
  return true;
}

bool VirtualHeap::ConsumeGuardPage(std::uint32_t guest_address) {
  if (!ContainsAddress(guest_address) || shadow_table_ == nullptr) {
    return false;
  }
  const std::uint32_t page = guest_address >> guest_page_shift_4k;
  std::scoped_lock lock(mutex_);
  const ShadowPageEntry cur = shadow_table_->Load(page);
  if (!cur.IsGuard()) {
    return false;
  }
  // Permanent null-page guard (`protect_zero = true`, page 0 with kNoAccess) is NOT one-shot.
  if (heap_base_ == 0U && page == 0U && protect_zero_ && cur.Access() == PageAccess::kNoAccess) {
    return false;
  }
  (void)shadow_table_->UpdateEntry(page,
                                   [](ShadowPageEntry& entry) noexcept { entry.SetGuard(false); });
  SyncHostProtectionRangeLocked(page << guest_page_shift_4k, guest_page_size_4k);
  return true;
}

bool VirtualHeap::ReadGuardedBytes(std::uint32_t guest_address, void* dst,
                                   std::size_t size) const noexcept {
  if (size == 0U || dst == nullptr || virtual_membase_ == nullptr ||
      !ContainsAddress(guest_address)) {
    return false;
  }
  const std::uint64_t heap_end = static_cast<std::uint64_t>(heap_base_) + heap_size_;
  if (static_cast<std::uint64_t>(guest_address) + size > heap_end) {
    return false;
  }
  auto* out = static_cast<std::uint8_t*>(dst);
  std::uint64_t cur = guest_address;
  std::size_t rem = size;

  std::scoped_lock lock(mutex_);
  while (rem > 0U) {
    const auto host_page_idx = static_cast<std::uint32_t>(cur >> host_page_shift_16k);
    const auto host_page_off = static_cast<std::size_t>(cur & (host_page_size_16k - 1U));
    const std::size_t chunk =
        std::min(rem, static_cast<std::size_t>(host_page_size_16k) - host_page_off);
    if (const auto it = guarded_host_aliases_.find(host_page_idx);
        it != guarded_host_aliases_.end() && it->second != nullptr) {
      std::memcpy(out, it->second + host_page_off, chunk);
    } else {
      std::memcpy(out, virtual_membase_ + cur, chunk);
    }
    out += chunk;
    cur += chunk;
    rem -= chunk;
  }
  return true;
}

bool VirtualHeap::WriteGuardedBytes(std::uint32_t guest_address, const void* src,
                                    std::size_t size) noexcept {
  if (size == 0U || src == nullptr || virtual_membase_ == nullptr ||
      !ContainsAddress(guest_address)) {
    return false;
  }
  const std::uint64_t heap_end = static_cast<std::uint64_t>(heap_base_) + heap_size_;
  if (static_cast<std::uint64_t>(guest_address) + size > heap_end) {
    return false;
  }
  const auto* in = static_cast<const std::uint8_t*>(src);
  std::uint64_t cur = guest_address;
  std::size_t rem = size;

  std::scoped_lock lock(mutex_);
  while (rem > 0U) {
    const auto host_page_idx = static_cast<std::uint32_t>(cur >> host_page_shift_16k);
    const auto host_page_off = static_cast<std::size_t>(cur & (host_page_size_16k - 1U));
    const std::size_t chunk =
        std::min(rem, static_cast<std::size_t>(host_page_size_16k) - host_page_off);
    if (const auto it = guarded_host_aliases_.find(host_page_idx);
        it != guarded_host_aliases_.end() && it->second != nullptr) {
      std::memcpy(it->second + host_page_off, in, chunk);
    } else {
      std::memcpy(virtual_membase_ + cur, in, chunk);
    }
    in += chunk;
    cur += chunk;
    rem -= chunk;
  }
  return true;
}

bool VirtualHeap::FillGuardedBytes(std::uint32_t guest_address, std::uint8_t value,
                                   std::size_t size) noexcept {
  if (size == 0U || virtual_membase_ == nullptr || !ContainsAddress(guest_address)) {
    return false;
  }
  const std::uint64_t heap_end = static_cast<std::uint64_t>(heap_base_) + heap_size_;
  if (static_cast<std::uint64_t>(guest_address) + size > heap_end) {
    return false;
  }
  std::uint64_t cur = guest_address;
  std::size_t rem = size;

  std::scoped_lock lock(mutex_);
  while (rem > 0U) {
    const auto host_page_idx = static_cast<std::uint32_t>(cur >> host_page_shift_16k);
    const auto host_page_off = static_cast<std::size_t>(cur & (host_page_size_16k - 1U));
    const std::size_t chunk =
        std::min(rem, static_cast<std::size_t>(host_page_size_16k) - host_page_off);
    if (const auto it = guarded_host_aliases_.find(host_page_idx);
        it != guarded_host_aliases_.end() && it->second != nullptr) {
      std::memset(it->second + host_page_off, value, chunk);
    } else {
      std::memset(virtual_membase_ + cur, value, chunk);
    }
    cur += chunk;
    rem -= chunk;
  }
  return true;
}

bool VirtualHeap::IsRangeFreeLocked(std::uint32_t first_page,
                                    std::uint32_t page_count) const noexcept {
  if (page_count == 0U || first_page > total_pages_ || page_count > (total_pages_ - first_page)) {
    return false;
  }
  return BitmapIsRangeFree(allocated_bitmap_, first_page, page_count);
}

void VirtualHeap::MarkBitmapRangeLocked(std::uint32_t first_page, std::uint32_t page_count,
                                        bool allocated) noexcept {
  BitmapSetRange(allocated_bitmap_, first_page, page_count, allocated);
}

bool VirtualHeap::FindFreeRangeLocked(std::uint32_t page_count, std::uint32_t page_alignment,
                                      bool top_down, std::uint32_t* out_first_page) const noexcept {
  if (page_count == 0U || page_count > total_pages_) {
    return false;
  }

  const std::uint32_t min_page = (heap_base_ == 0U) ? 1U : 0U;
  const std::uint32_t max_start = total_pages_ - page_count;

  auto align_up = [page_alignment](std::uint32_t value) noexcept -> std::uint32_t {
    const std::uint32_t rem = value % page_alignment;
    return rem == 0U ? value : (value + (page_alignment - rem));
  };

  if (top_down) {
    std::uint32_t candidate = max_start - (max_start % page_alignment);
    while (candidate >= min_page) {
      if (IsRangeFreeLocked(candidate, page_count)) {
        *out_first_page = candidate;
        return true;
      }
      if (candidate < page_alignment) {
        break;
      }
      candidate -= page_alignment;
    }
    return false;
  }

  auto scan_forward = [&](std::uint32_t start_page, std::uint32_t limit_page) noexcept -> bool {
    std::uint32_t candidate = align_up(start_page);
    while (candidate <= limit_page) {
      // Fast-skip fully occupied 64-page bitmap words when aligned.
      const auto word_index = static_cast<std::size_t>(candidate >> 6U);
      if (allocated_bitmap_[word_index] == ~0ULL) {
        const auto next_word_page = static_cast<std::uint32_t>((word_index + 1U) << 6U);
        if (next_word_page > limit_page) {
          break;
        }
        candidate = align_up(next_word_page);
        continue;
      }
      if (!BitmapTest(allocated_bitmap_, candidate) && IsRangeFreeLocked(candidate, page_count)) {
        *out_first_page = candidate;
        return true;
      }
      if (limit_page < page_alignment || candidate > limit_page - page_alignment) {
        break;
      }
      candidate += page_alignment;
    }
    return false;
  };

  const std::uint32_t hint = std::max(min_page, next_search_page_);
  if (hint <= max_start && scan_forward(hint, max_start)) {
    return true;
  }
  if (hint > min_page) {
    const std::uint32_t wrap_limit = std::min(max_start, hint - 1U);
    if (scan_forward(min_page, wrap_limit)) {
      return true;
    }
  }
  return false;
}

void VirtualHeap::CommitAllocationLocked(std::uint32_t first_page, std::uint32_t page_count,
                                         PageAccess access, bool zero_or_scribble) {
  const std::uint32_t guest_start = heap_base_ + (first_page << page_shift_);
  const std::uint32_t byte_size = page_count << page_shift_;

  MarkBitmapRangeLocked(first_page, page_count, true);
  allocations_.emplace(guest_start, AllocationRecord{
                                        .first_page = first_page,
                                        .page_count = page_count,
                                    });
  allocated_pages_ += page_count;

  ShadowPageEntry entry{};
  entry.SetAllocated(true);
  entry.SetAccess(access);
  entry.SetGuard(false);

  const std::uint32_t first_4k = guest_start >> guest_page_shift_4k;
  const std::uint32_t count_4k = byte_size >> guest_page_shift_4k;
  shadow_table_->SetRange(first_4k, count_4k, entry);

  // Temporarily grant host RW across unguarded 16 KiB host pages so we can zero or 0xCD-scribble
  // newly allocated pages regardless of final guest ReadOnly perms. For any 16 KiB host page
  // containing a guarded 4 KiB sibling sub-page (e.g. protect_zero or PAGE_GUARD), write through
  // its permanently-RW Mach VM alias so virtual_membase_ NEVER drops VM_PROT_NONE!
  if (scribble_heap_ || zero_or_scribble) {
    const int fill_byte = scribble_heap_ ? static_cast<int>(scribble_byte) : 0;
    std::uint32_t cur = guest_start;
    std::uint32_t rem = byte_size;
    while (rem > 0U) {
      const std::uint32_t host_page_off = cur & (host_page_size_16k - 1U);
      const std::uint32_t chunk = std::min(rem, host_page_size_16k - host_page_off);
      const std::uint32_t host_page_base = cur & ~(host_page_size_16k - 1U);
      const std::uint32_t host_page_idx = host_page_base >> host_page_shift_16k;
      if (shadow_table_->HasGuardedSubPageInHostPage16K(host_page_base)) {
        if (std::uint8_t* alias = EnsureGuardedHostAliasLocked(host_page_idx); alias != nullptr) {
          std::memset(alias + host_page_off, fill_byte, chunk);
        }
      } else {
        const auto host_addr =
            reinterpret_cast<mach_vm_address_t>(virtual_membase_ + host_page_base);
        (void)::mach_vm_protect(mach_task_self(), host_addr, host_page_size_16k, FALSE,
                                VM_PROT_READ | VM_PROT_WRITE);
        std::memset(virtual_membase_ + cur, fill_byte, chunk);
      }
      cur += chunk;
      rem -= chunk;
    }
  }

  SyncHostProtectionRangeLocked(guest_start, byte_size);
}

std::uint8_t* VirtualHeap::EnsureGuardedHostAliasLocked(
    std::uint32_t host_page_16k_index) noexcept {
  if (const auto it = guarded_host_aliases_.find(host_page_16k_index);
      it != guarded_host_aliases_.end()) {
    return it->second;
  }
  if (virtual_membase_ == nullptr) {
    return nullptr;
  }
  const std::uint64_t offset = static_cast<std::uint64_t>(host_page_16k_index)
                               << host_page_shift_16k;
  const auto src_addr = reinterpret_cast<mach_vm_address_t>(virtual_membase_ + offset);
  mach_vm_address_t alias = 0U;
  vm_prot_t cur_prot = VM_PROT_NONE;
  vm_prot_t max_prot = VM_PROT_NONE;
  kern_return_t kr =
      ::mach_vm_remap(mach_task_self(), &alias, host_page_size_16k, 0U, VM_FLAGS_ANYWHERE,
                      mach_task_self(), src_addr, FALSE, &cur_prot, &max_prot, VM_INHERIT_NONE);
  if (kr != KERN_SUCCESS || alias == 0U) {
    return nullptr;
  }
  kr = ::mach_vm_protect(mach_task_self(), alias, host_page_size_16k, FALSE,
                         VM_PROT_READ | VM_PROT_WRITE);
  if (kr != KERN_SUCCESS) {
    (void)::mach_vm_deallocate(mach_task_self(), alias, host_page_size_16k);
    return nullptr;
  }
  auto* const alias_ptr =
      reinterpret_cast<std::uint8_t*>(alias);  // NOLINT(performance-no-int-to-ptr)
  try {
    guarded_host_aliases_.emplace(host_page_16k_index, alias_ptr);
  } catch (...) {
    (void)::mach_vm_deallocate(mach_task_self(), alias, host_page_size_16k);
    return nullptr;
  }
  return alias_ptr;
}

void VirtualHeap::ReleaseGuardedHostAliasLocked(std::uint32_t host_page_16k_index) noexcept {
  if (const auto it = guarded_host_aliases_.find(host_page_16k_index);
      it != guarded_host_aliases_.end()) {
    if (it->second != nullptr) {
      (void)::mach_vm_deallocate(mach_task_self(), reinterpret_cast<mach_vm_address_t>(it->second),
                                 host_page_size_16k);
    }
    guarded_host_aliases_.erase(it);
  }
}

void VirtualHeap::SyncHostProtectionRangeLocked(std::uint32_t guest_start,
                                                std::uint32_t byte_size) noexcept {
  if (byte_size == 0U || virtual_membase_ == nullptr || shadow_table_ == nullptr) {
    return;
  }

  const std::uint64_t host_start = static_cast<std::uint64_t>(guest_start) &
                                   ~static_cast<std::uint64_t>(host_page_size_16k - 1U);
  const std::uint64_t host_end =
      (static_cast<std::uint64_t>(guest_start) + byte_size + host_page_size_16k - 1ULL) &
      ~static_cast<std::uint64_t>(host_page_size_16k - 1U);

  for (std::uint64_t offset = host_start; offset < host_end; offset += host_page_size_16k) {
    const auto guest_host_page = static_cast<std::uint32_t>(offset);
    const std::uint32_t host_page_idx = guest_host_page >> host_page_shift_16k;
    shadow_table_->UpdateHostPage16KMixedFlags(guest_host_page);
    const bool has_guard = shadow_table_->HasGuardedSubPageInHostPage16K(guest_host_page);
    if (has_guard) {
      (void)EnsureGuardedHostAliasLocked(host_page_idx);
    }
    const PageAccess union_access = shadow_table_->ComputeHostPage16KUnion(guest_host_page);
    const vm_prot_t prot = ToHostVmProt(union_access);
    const auto host_addr = reinterpret_cast<mach_vm_address_t>(virtual_membase_ + offset);
    (void)::mach_vm_protect(mach_task_self(), host_addr, host_page_size_16k, FALSE, prot);
    if (!has_guard) {
      ReleaseGuardedHostAliasLocked(host_page_idx);
    }
  }
}

// =============================================================================
// PhysicalHeap
// =============================================================================

PhysicalHeap::PhysicalHeap(std::uint8_t* physical_ram_backing_rw, ShadowPageTable* shadow_table,
                           DirtyTracker* dirty_tracker, bool scribble_heap)
    : physical_ram_backing_rw_(physical_ram_backing_rw),
      shadow_table_(shadow_table),
      dirty_tracker_(dirty_tracker),
      scribble_heap_(scribble_heap),
      allocated_bitmap_((physical_page_count_4k + 63U) / 64U, 0ULL) {}

std::uint32_t PhysicalHeap::AllocatedPageCount() const noexcept {
  std::scoped_lock lock(mutex_);
  return allocated_pages_;
}

std::size_t PhysicalHeap::MetadataBytes() const noexcept {
  std::scoped_lock lock(mutex_);
  constexpr std::size_t map_node_estimate =
      sizeof(std::pair<const std::uint32_t, PhysicalAllocationRecord>) + (4U * sizeof(void*));
  return sizeof(PhysicalHeap) + (allocated_bitmap_.capacity() * sizeof(std::uint64_t)) +
         (allocations_.size() * map_node_estimate);
}

bool PhysicalHeap::ContainsAddress(std::uint32_t guest_address) const noexcept {
  return guest_address >= physical_mirror_64k_base;
}

std::uint32_t PhysicalHeap::Allocate(std::uint32_t size, std::uint32_t alignment, PageAccess access,
                                     AllocationFlags flags) {
  return AllocateInMirror(PhysicalMirror::kMirror64K, size, alignment, access, flags);
}

std::uint32_t PhysicalHeap::AllocateInMirror(PhysicalMirror mirror, std::uint32_t size,
                                             std::uint32_t alignment, PageAccess access,
                                             AllocationFlags flags) {
  if (size == 0U || size > physical_ram_size) {
    return 0U;
  }

  const std::uint32_t page_count = AlignUpPageCount(size, guest_page_size_4k, guest_page_shift_4k);
  if (page_count == 0U || page_count > physical_page_count_4k) {
    return 0U;
  }

  std::uint32_t default_align = guest_page_size_4k;
  if (alignment == 0U) {
    switch (mirror) {
      case PhysicalMirror::kMirror64K:
      case PhysicalMirror::kMirror16M:
        default_align = guest_page_size_64k;
        break;
      case PhysicalMirror::kMirror4K:
        default_align = flags.align_to_host_16k ? host_page_size_16k : guest_page_size_4k;
        break;
    }
  }
  std::uint32_t effective_align = RoundUpAlignment(alignment, default_align);
  if (flags.align_to_host_16k && effective_align < host_page_size_16k) {
    effective_align = host_page_size_16k;
  }
  const std::uint32_t page_alignment =
      std::max<std::uint32_t>(1U, effective_align >> guest_page_shift_4k);

  // For the 0xE0000000 (+0x1000 offset) mirror, guest_va is aligned to effective_align when
  // (phys_page - 1) is a multiple of page_alignment.
  const std::uint32_t phase_offset =
      (mirror == PhysicalMirror::kMirror4K && page_alignment > 1U) ? 1U : 0U;

  std::scoped_lock lock(mutex_);
  std::uint32_t first_phys_page = 0U;
  const std::uint32_t min_non_fixed_page = 16U;  // Avoid page 0 (0xFFFFF000 wrap) on dynamic allocs
  const std::uint32_t search_start = min_non_fixed_page;

  // Find a free physical run matching the mirror alignment congruence.
  auto align_up_phase = [page_alignment, phase_offset](std::uint32_t p) noexcept -> std::uint32_t {
    if (p <= phase_offset) {
      return phase_offset;
    }
    const std::uint32_t shifted = p - phase_offset;
    const std::uint32_t rem = shifted % page_alignment;
    return rem == 0U ? p : (p + (page_alignment - rem));
  };

  bool found = false;
  const std::uint32_t max_start = physical_page_count_4k - page_count;
  if (flags.top_down) {
    if (max_start >= phase_offset) {
      std::uint32_t candidate =
          phase_offset + (((max_start - phase_offset) / page_alignment) * page_alignment);
      while (candidate >= search_start) {
        if (IsRangeFreeLocked(candidate, page_count)) {
          first_phys_page = candidate;
          found = true;
          break;
        }
        if (candidate < page_alignment) {
          break;
        }
        candidate -= page_alignment;
      }
    }
  } else {
    auto scan = [&](std::uint32_t start, std::uint32_t limit) noexcept -> bool {
      std::uint32_t candidate = align_up_phase(start);
      while (candidate <= limit) {
        if (!BitmapTest(allocated_bitmap_, candidate) && IsRangeFreeLocked(candidate, page_count)) {
          first_phys_page = candidate;
          return true;
        }
        if (limit < page_alignment || candidate > limit - page_alignment) {
          break;
        }
        candidate += page_alignment;
      }
      return false;
    };

    const std::uint32_t hint = std::max(search_start, next_search_page_);
    if (hint <= max_start && scan(hint, max_start)) {
      found = true;
    } else if (hint > search_start) {
      found = scan(search_start, std::min(max_start, hint - 1U));
    }
  }

  if (!found) {
    return 0U;
  }

  MarkBitmapRangeLocked(first_phys_page, page_count, true);
  allocations_.emplace(first_phys_page, PhysicalAllocationRecord{
                                            .first_phys_page = first_phys_page,
                                            .page_count = page_count,
                                            .mirror = mirror,
                                        });
  allocated_pages_ += page_count;
  if (!flags.top_down) {
    next_search_page_ = std::min(physical_page_count_4k, first_phys_page + page_count);
  }

  ShadowPageEntry entry{};
  entry.SetAllocated(true);
  entry.SetAccess(access);
  entry.SetGuard(false);
  UpdateShadowMirrorsLocked(first_phys_page, page_count, entry);

  // INVARIANT: Never mprotect physical_ram_backing_rw_! Write directly and mark dirty AFTER store.
  const std::uint32_t phys_offset = first_phys_page << guest_page_shift_4k;
  const std::uint32_t byte_size = page_count << guest_page_shift_4k;
  if (scribble_heap_ || flags.zero_initialize) {
    const int fill_byte = scribble_heap_ ? static_cast<int>(scribble_byte) : 0;
    std::memset(physical_ram_backing_rw_ + phys_offset, fill_byte, byte_size);
    if (dirty_tracker_ != nullptr) {
      dirty_tracker_->MarkRangeDirty(phys_offset, byte_size);
    }
  }

  return PhysicalToMirrorAddress(phys_offset, mirror);
}

bool PhysicalHeap::AllocateAt(std::uint32_t guest_address, std::uint32_t size, PageAccess access) {
  if (size == 0U || !ContainsAddress(guest_address)) {
    return false;
  }

  const std::uint32_t aligned_guest = guest_address & ~(guest_page_size_4k - 1U);
  const std::uint64_t offset_in_page = guest_address - aligned_guest;
  const std::uint32_t page_count =
      AlignUpPageCount(offset_in_page + size, guest_page_size_4k, guest_page_shift_4k);
  if (page_count == 0U || page_count > physical_page_count_4k) {
    return false;
  }

  const std::uint32_t first_phys_page =
      MirrorAddressToPhysical(aligned_guest) >> guest_page_shift_4k;
  if (first_phys_page > physical_page_count_4k - page_count) {
    return false;
  }

  std::scoped_lock lock(mutex_);
  if (!IsRangeFreeLocked(first_phys_page, page_count)) {
    return false;
  }

  MarkBitmapRangeLocked(first_phys_page, page_count, true);
  allocations_.emplace(first_phys_page, PhysicalAllocationRecord{
                                            .first_phys_page = first_phys_page,
                                            .page_count = page_count,
                                            .mirror = MirrorForAddress(guest_address),
                                        });
  allocated_pages_ += page_count;

  ShadowPageEntry entry{};
  entry.SetAllocated(true);
  entry.SetAccess(access);
  entry.SetGuard(false);
  UpdateShadowMirrorsLocked(first_phys_page, page_count, entry);

  const std::uint32_t phys_offset = first_phys_page << guest_page_shift_4k;
  const std::uint32_t byte_size = page_count << guest_page_shift_4k;
  const int fill_byte = scribble_heap_ ? static_cast<int>(scribble_byte) : 0;
  std::memset(physical_ram_backing_rw_ + phys_offset, fill_byte, byte_size);
  if (dirty_tracker_ != nullptr) {
    dirty_tracker_->MarkRangeDirty(phys_offset, byte_size);
  }
  return true;
}

bool PhysicalHeap::Deallocate(std::uint32_t guest_address, std::uint32_t* out_size) {
  if (!ContainsAddress(guest_address)) {
    return false;
  }
  const std::uint32_t first_phys_page =
      MirrorAddressToPhysical(guest_address) >> guest_page_shift_4k;

  std::scoped_lock lock(mutex_);
  const auto it = allocations_.find(first_phys_page);
  if (it == allocations_.end()) {
    return false;
  }

  const PhysicalAllocationRecord record = it->second;
  allocations_.erase(it);

  MarkBitmapRangeLocked(record.first_phys_page, record.page_count, false);
  allocated_pages_ -= record.page_count;
  if (record.first_phys_page >= 16U) {
    next_search_page_ = std::min(next_search_page_, record.first_phys_page);
  }

  UpdateShadowMirrorsLocked(record.first_phys_page, record.page_count, ShadowPageEntry{});

  if (out_size != nullptr) {
    *out_size = record.page_count << guest_page_shift_4k;
  }
  return true;
}

bool PhysicalHeap::Protect(std::uint32_t guest_address, std::uint32_t size, PageAccess new_access,
                           PageAccess* out_old_access) {
  if (size == 0U || !ContainsAddress(guest_address)) {
    return false;
  }

  const std::uint32_t aligned_guest = guest_address & ~(guest_page_size_4k - 1U);
  const std::uint64_t offset_in_page = guest_address - aligned_guest;
  const std::uint32_t page_count =
      AlignUpPageCount(offset_in_page + size, guest_page_size_4k, guest_page_shift_4k);
  const std::uint32_t first_phys_page =
      MirrorAddressToPhysical(aligned_guest) >> guest_page_shift_4k;
  if (page_count == 0U || first_phys_page > physical_page_count_4k - page_count) {
    return false;
  }

  std::scoped_lock lock(mutex_);
  const std::uint32_t first_mirror_a_page =
      (physical_mirror_64k_base >> guest_page_shift_4k) + first_phys_page;
  for (std::uint32_t i = 0U; i < page_count; ++i) {
    if (!shadow_table_->Load(first_mirror_a_page + i).IsAllocated()) {
      return false;
    }
  }

  // Atomically update logical permissions in ShadowPageTable across all 3 mirrors via CAS;
  // NEVER mprotect physical RAM!
  const std::uint32_t mirror_a_base = physical_mirror_64k_base >> guest_page_shift_4k;
  const std::uint32_t mirror_c_base = physical_mirror_16m_base >> guest_page_shift_4k;
  const std::uint32_t mirror_e_base = physical_mirror_4k_base >> guest_page_shift_4k;
  const auto set_access = [new_access](ShadowPageEntry& entry) noexcept {
    entry.SetAccess(new_access);
  };
  for (std::uint32_t i = 0U; i < page_count; ++i) {
    const std::uint32_t phys_page = first_phys_page + i;
    const std::uint32_t e_offset_page = (phys_page - 1U) & (physical_page_count_4k - 1U);
    const ShadowPageEntry old_a = shadow_table_->UpdateEntry(mirror_a_base + phys_page, set_access);
    (void)shadow_table_->UpdateEntry(mirror_c_base + phys_page, set_access);
    (void)shadow_table_->UpdateEntry(mirror_e_base + e_offset_page, set_access);
    if (i == 0U && out_old_access != nullptr) {
      *out_old_access = old_a.Access();
    }
  }
  return true;
}

std::uint32_t PhysicalHeap::QuerySize(std::uint32_t guest_address) const {
  if (!ContainsAddress(guest_address)) {
    return 0U;
  }
  const std::uint32_t phys_page = MirrorAddressToPhysical(guest_address) >> guest_page_shift_4k;
  std::scoped_lock lock(mutex_);
  auto it = allocations_.upper_bound(phys_page);
  if (it == allocations_.begin()) {
    return 0U;
  }
  --it;
  const auto& record = it->second;
  const std::uint32_t end_phys_page = record.first_phys_page + record.page_count;
  if (phys_page >= record.first_phys_page && phys_page < end_phys_page) {
    return (end_phys_page - phys_page) << guest_page_shift_4k;
  }
  return 0U;
}

PageAccess PhysicalHeap::QueryProtect(std::uint32_t guest_address) const {
  if (!ContainsAddress(guest_address)) {
    return PageAccess::kNoAccess;
  }
  return shadow_table_->LoadAddress(guest_address).Access();
}

void PhysicalHeap::SetScribbleHeap(bool enabled) noexcept {
  std::scoped_lock lock(mutex_);
  scribble_heap_ = enabled;
}

bool PhysicalHeap::IsScribbleHeapEnabled() const noexcept {
  std::scoped_lock lock(mutex_);
  return scribble_heap_;
}

bool PhysicalHeap::IsRangeFreeLocked(std::uint32_t first_page,
                                     std::uint32_t page_count) const noexcept {
  if (page_count == 0U || first_page > physical_page_count_4k ||
      page_count > (physical_page_count_4k - first_page)) {
    return false;
  }
  return BitmapIsRangeFree(allocated_bitmap_, first_page, page_count);
}

void PhysicalHeap::MarkBitmapRangeLocked(std::uint32_t first_page, std::uint32_t page_count,
                                         bool allocated) noexcept {
  BitmapSetRange(allocated_bitmap_, first_page, page_count, allocated);
}

void PhysicalHeap::UpdateShadowMirrorsLocked(std::uint32_t first_phys_page,
                                             std::uint32_t page_count,
                                             ShadowPageEntry entry) noexcept {
  if (shadow_table_ == nullptr || page_count == 0U) {
    return;
  }
  const std::uint32_t mirror_a_base = physical_mirror_64k_base >> guest_page_shift_4k;
  const std::uint32_t mirror_c_base = physical_mirror_16m_base >> guest_page_shift_4k;
  const std::uint32_t mirror_e_base = physical_mirror_4k_base >> guest_page_shift_4k;

  shadow_table_->SetRange(mirror_a_base + first_phys_page, page_count, entry);
  shadow_table_->SetRange(mirror_c_base + first_phys_page, page_count, entry);

  for (std::uint32_t i = 0U; i < page_count; ++i) {
    const std::uint32_t phys_page = first_phys_page + i;
    const std::uint32_t e_offset_page = (phys_page - 1U) & (physical_page_count_4k - 1U);
    shadow_table_->Store(mirror_e_base + e_offset_page, entry);
  }
}

}  // namespace xello::memory
