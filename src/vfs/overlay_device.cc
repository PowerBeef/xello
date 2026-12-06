// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/vfs/overlay_device.h"

#include "vfs_util.h"

#include <cstddef>
#include <memory>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xello::vfs {

namespace {

constexpr std::size_t k_max_overlay_depth = 64U;

class OverlayEntry;

class OverlayFile final : public VfsFile {
 public:
  OverlayFile(OverlayEntry* overlay_entry, std::shared_ptr<VfsEntry> overlay_entry_owner,
              std::shared_ptr<VfsDevice> overlay_device_owner, std::unique_ptr<VfsFile> inner_file,
              VfsFileAccess access) noexcept;

  ~OverlayFile() override { Close(); }

  VfsStatus ReadSync(std::span<std::byte> buffer, std::uint64_t byte_offset,
                     std::size_t* out_bytes_read) override {
    if (out_bytes_read != nullptr) {
      *out_bytes_read = 0U;
    }
    if (!is_open() || inner_file_ == nullptr) {
      return VfsStatus::kClosed;
    }
    return inner_file_->ReadSync(buffer, byte_offset, out_bytes_read);
  }

  void Close() noexcept override {
    if (inner_file_ != nullptr) {
      inner_file_->Close();
      inner_file_.reset();
    }
    MarkClosed();
  }

 private:
  std::unique_ptr<VfsFile> inner_file_;
};

class OverlayEntry final : public VfsEntry {
 public:
  // Merged directory constructor (`layer_dirs` ordered highest-priority -> lowest-priority).
  OverlayEntry(OverlayDevice* device, VfsEntry* parent, std::string path,
               std::vector<std::shared_ptr<VfsEntry>> layer_dirs)
      : VfsEntry(device, parent, std::move(path)), layer_dirs_(std::move(layer_dirs)) {
    set_attributes(VfsAttributes::kDirectory | VfsAttributes::kReadOnly);
    set_size(0ULL);
    set_allocation_size(0ULL);
    if (!layer_dirs_.empty() && layer_dirs_.front() != nullptr) {
      set_timestamps(layer_dirs_.front()->timestamps());
    }
    layer_devices_.reserve(layer_dirs_.size());
    for (const auto& dir : layer_dirs_) {
      if (dir != nullptr) {
        if (std::shared_ptr<VfsDevice> dev = dir->device_shared()) {
          layer_devices_.push_back(std::move(dev));
        }
      }
    }
  }

  // Leaf file constructor delegating reads to `target_entry`.
  OverlayEntry(OverlayDevice* device, VfsEntry* parent, std::string path,
               std::shared_ptr<VfsEntry> target_entry)
      : VfsEntry(device, parent, std::move(path)),
        target_device_(target_entry != nullptr ? target_entry->device_shared() : nullptr),
        target_entry_(std::move(target_entry)) {
    if (target_entry_ != nullptr) {
      const auto raw_attrs = static_cast<std::uint32_t>(target_entry_->attributes()) &
                             ~static_cast<std::uint32_t>(VfsAttributes::kDirectory);
      VfsAttributes attrs = static_cast<VfsAttributes>(raw_attrs) | VfsAttributes::kReadOnly;
      if (raw_attrs == 0U) {
        attrs |= VfsAttributes::kNormal;
      }
      set_attributes(attrs);
      set_size(target_entry_->size());
      set_allocation_size(target_entry_->allocation_size());
      set_timestamps(target_entry_->timestamps());
    } else {
      set_attributes(VfsAttributes::kNormal | VfsAttributes::kReadOnly);
    }
  }

  ~OverlayEntry() override = default;

  [[nodiscard]] std::uint64_t size() const noexcept override {
    if (target_entry_ != nullptr) {
      return target_entry_->size();
    }
    return VfsEntry::size();
  }

  [[nodiscard]] std::uint64_t allocation_size() const noexcept override {
    if (target_entry_ != nullptr) {
      return target_entry_->allocation_size();
    }
    return VfsEntry::allocation_size();
  }

  [[nodiscard]] VfsTimestamps timestamps() const noexcept override {
    if (target_entry_ != nullptr) {
      return target_entry_->timestamps();
    }
    if (!layer_dirs_.empty() && layer_dirs_.front() != nullptr) {
      return layer_dirs_.front()->timestamps();
    }
    return VfsEntry::timestamps();
  }

  void PopulateMergedChildren(std::size_t depth = 0U) {
    if (!is_directory() || depth > k_max_overlay_depth || layer_dirs_.empty()) {
      return;
    }
    const LockedVfsDevice dev_lock = LockDevice();
    if (!dev_lock) {
      return;
    }
    auto* overlay_dev = static_cast<OverlayDevice*>(dev_lock.raw);

    struct MergedChildSpec {
      std::string display_name;
      bool is_dir = false;
      std::shared_ptr<VfsEntry> winning_entry;
      std::vector<std::shared_ptr<VfsEntry>> dir_layers;
    };

    std::unordered_map<std::string, MergedChildSpec> specs_by_key;
    std::vector<std::vector<std::shared_ptr<VfsEntry>>> snapshots;
    snapshots.reserve(layer_dirs_.size());

    // Pass 1: Walk from highest priority (0) to lowest priority (back) so upper TU layers override
    // lower layers while directory entries collect matching subdirectories across all layers.
    for (const auto& layer_dir : layer_dirs_) {
      if (layer_dir == nullptr) {
        snapshots.emplace_back();
        continue;
      }
      std::vector<std::shared_ptr<VfsEntry>> snap = layer_dir->children();
      for (const auto& child : snap) {
        if (child == nullptr || child->name().empty()) {
          continue;
        }
        const std::string key = detail::ToLowerAscii(child->name());
        auto [it, inserted] = specs_by_key.try_emplace(key);
        if (inserted) {
          it->second.display_name = child->name();
          it->second.is_dir = child->is_directory();
          it->second.winning_entry = child;
          if (it->second.is_dir) {
            it->second.dir_layers.push_back(child);
          }
        } else if (it->second.is_dir && child->is_directory()) {
          it->second.dir_layers.push_back(child);
        }
      }
      snapshots.push_back(std::move(snap));
    }

    // Pass 2: Emit entries preserving base-layer ordering first (with overrides substituted in
    // place), followed by overlay-added entries in priority order, with zero duplicates.
    std::unordered_set<std::string> emitted;
    emitted.reserve(specs_by_key.size());
    std::vector<std::shared_ptr<OverlayEntry>> subdirs_to_populate;

    const auto emit_from_snapshot = [&](const std::vector<std::shared_ptr<VfsEntry>>& snap) {
      for (const auto& raw_child : snap) {
        if (raw_child == nullptr || raw_child->name().empty()) {
          continue;
        }
        const std::string key = detail::ToLowerAscii(raw_child->name());
        if (!emitted.insert(key).second) {
          continue;
        }
        const auto spec_it = specs_by_key.find(key);
        if (spec_it == specs_by_key.end()) {
          continue;
        }
        MergedChildSpec& spec = spec_it->second;
        std::string child_rel = detail::JoinRelativePath(path(), spec.display_name);
        if (spec.is_dir) {
          auto merged_dir = std::make_shared<OverlayEntry>(overlay_dev, this, std::move(child_rel),
                                                           std::move(spec.dir_layers));
          AddChild(merged_dir);
          subdirs_to_populate.push_back(std::move(merged_dir));
        } else {
          auto merged_file = std::make_shared<OverlayEntry>(overlay_dev, this, std::move(child_rel),
                                                            std::move(spec.winning_entry));
          AddChild(std::move(merged_file));
        }
      }
    };

    if (!snapshots.empty()) {
      emit_from_snapshot(snapshots.back());
      for (std::size_t i = 0U; i + 1U < snapshots.size(); ++i) {
        emit_from_snapshot(snapshots[i]);
      }
    }

    for (const auto& subdir : subdirs_to_populate) {
      subdir->PopulateMergedChildren(depth + 1U);
    }
  }

  std::shared_ptr<VfsEntry> GetChildShared(std::string_view name) override {
    if (std::shared_ptr<VfsEntry> cached = VfsEntry::GetChildShared(name)) {
      return cached;
    }
    if (!is_directory() || name.empty() || layer_dirs_.empty()) {
      return nullptr;
    }
    const LockedVfsDevice dev_lock = LockDevice();
    if (!dev_lock) {
      return nullptr;
    }
    auto* overlay_dev = static_cast<OverlayDevice*>(dev_lock.raw);

    // Dynamic fallback for entries added on a HostPathDevice layer after initial Mount().
    std::shared_ptr<VfsEntry> winning;
    std::size_t winning_idx = 0U;
    for (std::size_t i = 0U; i < layer_dirs_.size(); ++i) {
      if (layer_dirs_[i] == nullptr) {
        continue;
      }
      if (std::shared_ptr<VfsEntry> found = layer_dirs_[i]->GetChildShared(name)) {
        winning = std::move(found);
        winning_idx = i;
        break;
      }
    }
    if (!winning) {
      return nullptr;
    }

    std::string child_rel = detail::JoinRelativePath(path(), winning->name());
    if (winning->is_directory()) {
      std::vector<std::shared_ptr<VfsEntry>> dir_layers;
      dir_layers.push_back(winning);
      for (std::size_t i = winning_idx + 1U; i < layer_dirs_.size(); ++i) {
        if (layer_dirs_[i] == nullptr) {
          continue;
        }
        if (std::shared_ptr<VfsEntry> sub = layer_dirs_[i]->GetChildShared(name);
            sub != nullptr && sub->is_directory()) {
          dir_layers.push_back(std::move(sub));
        }
      }
      auto merged_dir = std::make_shared<OverlayEntry>(overlay_dev, this, std::move(child_rel),
                                                       std::move(dir_layers));
      bool inserted = false;
      std::shared_ptr<VfsEntry> stored = AddChildIfMissing(merged_dir, &inserted);
      if (inserted && stored != nullptr) {
        std::static_pointer_cast<OverlayEntry>(stored)->PopulateMergedChildren(1U);
      }
      return stored;
    }

    auto merged_file =
        std::make_shared<OverlayEntry>(overlay_dev, this, std::move(child_rel), std::move(winning));
    return AddChildIfMissing(std::move(merged_file));
  }

  std::shared_ptr<const VfsEntry> GetChildShared(std::string_view name) const override {
    return VfsEntry::GetChildShared(name);
  }

  VfsEntry* GetChild(std::string_view name) override { return GetChildShared(name).get(); }

  const VfsEntry* GetChild(std::string_view name) const override {
    return GetChildShared(name).get();
  }

  VfsStatus Open(VfsFileAccess access, std::unique_ptr<VfsFile>* out_file) override {
    if (out_file != nullptr) {
      out_file->reset();
    }
    if (is_directory()) {
      return VfsStatus::kIsADirectory;
    }
    if (HasWriteAccess(access)) {
      return VfsStatus::kReadOnly;
    }
    const LockedVfsDevice dev_lock = LockDevice();
    if (!dev_lock) {
      return VfsStatus::kNotMounted;
    }
    if (target_entry_ == nullptr) {
      return VfsStatus::kNotFound;
    }

    std::unique_ptr<VfsFile> inner;
    const VfsStatus status = target_entry_->Open(access, &inner);
    if (status != VfsStatus::kSuccess || inner == nullptr) {
      return status;
    }

    // Refresh size/timestamps in case the backing entry updated metadata on Open().
    set_size(target_entry_->size());
    set_allocation_size(target_entry_->allocation_size());
    set_timestamps(target_entry_->timestamps());

    if (out_file != nullptr) {
      *out_file = std::make_unique<OverlayFile>(this, shared_self(), dev_lock.owner,
                                                std::move(inner), access);
    } else {
      inner->Close();
    }
    return VfsStatus::kSuccess;
  }

 private:
  std::vector<std::shared_ptr<VfsDevice>> layer_devices_;
  std::vector<std::shared_ptr<VfsEntry>> layer_dirs_;
  std::shared_ptr<VfsDevice> target_device_;
  std::shared_ptr<VfsEntry> target_entry_;
};

OverlayFile::OverlayFile(OverlayEntry* overlay_entry, std::shared_ptr<VfsEntry> overlay_entry_owner,
                         std::shared_ptr<VfsDevice> overlay_device_owner,
                         std::unique_ptr<VfsFile> inner_file, VfsFileAccess access) noexcept
    : VfsFile(overlay_entry, std::move(overlay_entry_owner), std::move(overlay_device_owner),
              access),
      inner_file_(std::move(inner_file)) {}

}  // namespace

OverlayDevice::OverlayDevice(std::string_view mount_path,
                             std::vector<std::shared_ptr<VfsDevice>> layers)
    : VfsDevice(mount_path), layers_(std::move(layers)) {}

OverlayDevice::~OverlayDevice() = default;

VfsStatus OverlayDevice::Mount() {
  set_mounted(false);
  set_root_entry(nullptr);

  std::vector<std::shared_ptr<VfsEntry>> root_dirs;
  root_dirs.reserve(layers_.size());
  for (const auto& layer : layers_) {
    if (layer == nullptr || !layer->is_mounted()) {
      continue;
    }
    if (std::shared_ptr<VfsEntry> layer_root = layer->root_entry_shared();
        layer_root != nullptr && layer_root->is_directory()) {
      root_dirs.push_back(std::move(layer_root));
    }
  }
  if (root_dirs.empty()) {
    return VfsStatus::kNotMounted;
  }

  auto root = std::make_shared<OverlayEntry>(this, nullptr, "", std::move(root_dirs));
  set_root_entry(root);
  set_mounted(true);
  root->PopulateMergedChildren(0U);
  return VfsStatus::kSuccess;
}

std::uint32_t OverlayDevice::total_allocation_units() const noexcept {
  for (const auto& layer : std::views::reverse(layers_)) {
    if (layer != nullptr && layer->total_allocation_units() > 0U) {
      return layer->total_allocation_units();
    }
  }
  return 0U;
}

std::uint32_t OverlayDevice::available_allocation_units() const noexcept {
  for (const auto& layer : std::views::reverse(layers_)) {
    if (layer != nullptr) {
      return layer->available_allocation_units();
    }
  }
  return 0U;
}

std::uint32_t OverlayDevice::sectors_per_allocation_unit() const noexcept {
  for (const auto& layer : std::views::reverse(layers_)) {
    if (layer != nullptr) {
      return layer->sectors_per_allocation_unit();
    }
  }
  return 1U;
}

std::uint32_t OverlayDevice::bytes_per_sector() const noexcept {
  for (const auto& layer : std::views::reverse(layers_)) {
    if (layer != nullptr) {
      return layer->bytes_per_sector();
    }
  }
  return 2048U;
}

}  // namespace xello::vfs
