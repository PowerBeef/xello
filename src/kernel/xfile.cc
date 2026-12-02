// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/xfile.h"

#include <algorithm>
#include <utility>

namespace xello::kernel {

std::uint32_t VfsStatusToNtStatus(vfs::VfsStatus status) noexcept {
  switch (status) {
    case vfs::VfsStatus::kSuccess:
      return x_status_success;
    case vfs::VfsStatus::kNotFound:
      return x_status_no_such_file;
    case vfs::VfsStatus::kInvalidPath:
    case vfs::VfsStatus::kInvalidFormat:
      return x_status_invalid_parameter;
    case vfs::VfsStatus::kAccessDenied:
    case vfs::VfsStatus::kReadOnly:
      return x_status_access_denied;
    case vfs::VfsStatus::kAlreadyExists:
      return x_status_object_name_collision;
    case vfs::VfsStatus::kOutOfRange:
      return x_status_end_of_file;
    case vfs::VfsStatus::kNotSupported:
      return x_status_not_implemented;
    case vfs::VfsStatus::kClosed:
      return x_status_invalid_handle;
    case vfs::VfsStatus::kNotADirectory:
    case vfs::VfsStatus::kIsADirectory:
    case vfs::VfsStatus::kIoError:
    case vfs::VfsStatus::kNotMounted:
      return x_status_unsuccessful;
  }
  return x_status_unsuccessful;
}

XFile::XFile(KernelState* kernel_state) noexcept : XObject(kernel_state, ObjectType::kFile) {}

XFile::~XFile() {
  Close();
}

bool XFile::Initialize(std::unique_ptr<vfs::VfsFile> file, std::uint32_t access,
                       std::uint32_t share_access, bool is_sync) {
  if (!file) {
    return false;
  }
  std::scoped_lock lock(io_mutex_);
  vfs_file_ = std::move(file);
  position_ = 0U;
  access_ = access;
  share_access_ = share_access;
  is_sync_ = is_sync;
  io_completion_binding_.store(0ULL, std::memory_order_release);
  directory_enum_index_ = 0U;
  if (vfs_file_->entry() != nullptr) {
    set_name(vfs_file_->entry()->absolute_path());
  }
  return true;
}

std::uint32_t XFile::Read(std::span<std::byte> buffer, std::optional<std::uint64_t> byte_offset,
                          std::size_t* out_bytes_read) {
  if (out_bytes_read != nullptr) {
    *out_bytes_read = 0U;
  }

  std::scoped_lock lock(io_mutex_);
  if (!vfs_file_ || !vfs_file_->is_open()) {
    return x_status_invalid_handle;
  }

  const std::uint64_t effective_offset = byte_offset.value_or(position_);
  std::size_t bytes_read = 0U;
  const vfs::VfsStatus vfs_status = vfs_file_->ReadSync(buffer, effective_offset, &bytes_read);
  if (out_bytes_read != nullptr) {
    *out_bytes_read = bytes_read;
  }

  if (vfs_status != vfs::VfsStatus::kSuccess) {
    return VfsStatusToNtStatus(vfs_status);
  }
  if (!buffer.empty() && bytes_read == 0U) {
    return x_status_end_of_file;
  }

  if (is_sync_ || !byte_offset.has_value()) {
    position_ = effective_offset + bytes_read;
  }
  return x_status_success;
}

std::uint32_t XFile::Write(std::span<const std::byte> buffer,
                           std::optional<std::uint64_t> byte_offset,
                           std::size_t* out_bytes_written) {
  if (out_bytes_written != nullptr) {
    *out_bytes_written = 0U;
  }

  std::scoped_lock lock(io_mutex_);
  if (!vfs_file_ || !vfs_file_->is_open()) {
    return x_status_invalid_handle;
  }

  const std::uint64_t effective_offset = byte_offset.value_or(position_);
  std::size_t bytes_written = 0U;
  const vfs::VfsStatus vfs_status = vfs_file_->WriteSync(buffer, effective_offset, &bytes_written);
  if (out_bytes_written != nullptr) {
    *out_bytes_written = bytes_written;
  }

  if (vfs_status != vfs::VfsStatus::kSuccess) {
    return VfsStatusToNtStatus(vfs_status);
  }

  if (is_sync_ || !byte_offset.has_value()) {
    position_ = effective_offset + bytes_written;
  }
  return x_status_success;
}

std::uint32_t XFile::PrepareIoRange(std::optional<std::uint64_t> explicit_offset,
                                    std::size_t byte_length, bool is_write,
                                    std::uint64_t* out_effective_offset,
                                    std::uint64_t* out_file_size, bool* out_is_directory,
                                    bool append_to_eof) {
  std::scoped_lock lock(io_mutex_);
  if (!vfs_file_ || !vfs_file_->is_open()) {
    return x_status_invalid_handle;
  }
  const vfs::VfsEntry* ent = vfs_file_->entry();
  const bool is_dir = (ent != nullptr) && ent->is_directory();
  const std::uint64_t cur_size = (ent != nullptr) ? ent->size() : 0ULL;
  if (out_is_directory != nullptr) {
    *out_is_directory = is_dir;
  }
  if (out_file_size != nullptr) {
    *out_file_size = cur_size;
  }
  if (is_dir) {
    return x_status_unsuccessful;
  }

  const bool use_eof = is_write && append_to_eof;
  const std::uint64_t effective = use_eof ? cur_size : explicit_offset.value_or(position_);
  if (out_effective_offset != nullptr) {
    *out_effective_offset = effective;
  }
  if (!is_write && byte_length > 0U && effective >= cur_size) {
    return x_status_end_of_file;
  }

  if (use_eof) {
    position_ = effective + byte_length;
  } else if (!explicit_offset.has_value()) {
    if (is_write) {
      position_ = effective + byte_length;
    } else {
      const std::uint64_t avail = (cur_size > effective) ? (cur_size - effective) : 0ULL;
      position_ = effective + std::min<std::uint64_t>(byte_length, avail);
    }
  }
  return x_status_success;
}

std::uint32_t XFile::ReadAtOffset(std::span<std::byte> buffer, std::uint64_t offset,
                                  bool update_position, std::size_t* out_bytes_read) {
  if (out_bytes_read != nullptr) {
    *out_bytes_read = 0U;
  }
  std::scoped_lock lock(io_mutex_);
  if (!vfs_file_ || !vfs_file_->is_open()) {
    return x_status_invalid_handle;
  }
  std::size_t bytes_read = 0U;
  const vfs::VfsStatus vfs_status = vfs_file_->ReadSync(buffer, offset, &bytes_read);
  if (out_bytes_read != nullptr) {
    *out_bytes_read = bytes_read;
  }
  if (vfs_status != vfs::VfsStatus::kSuccess) {
    return VfsStatusToNtStatus(vfs_status);
  }
  if (!buffer.empty() && bytes_read == 0U) {
    return x_status_end_of_file;
  }
  if (update_position) {
    position_ = offset + bytes_read;
  }
  return x_status_success;
}

std::uint32_t XFile::WriteAtOffset(std::span<const std::byte> buffer, std::uint64_t offset,
                                   bool update_position, std::size_t* out_bytes_written) {
  if (out_bytes_written != nullptr) {
    *out_bytes_written = 0U;
  }
  std::scoped_lock lock(io_mutex_);
  if (!vfs_file_ || !vfs_file_->is_open()) {
    return x_status_invalid_handle;
  }
  std::size_t bytes_written = 0U;
  const vfs::VfsStatus vfs_status = vfs_file_->WriteSync(buffer, offset, &bytes_written);
  if (out_bytes_written != nullptr) {
    *out_bytes_written = bytes_written;
  }
  if (vfs_status != vfs::VfsStatus::kSuccess) {
    return VfsStatusToNtStatus(vfs_status);
  }
  if (update_position) {
    position_ = offset + bytes_written;
  }
  return x_status_success;
}

void XFile::ResetIoEvent() noexcept {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  io_signaled_ = false;
}

void XFile::SignalIoEvent() noexcept {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  io_signaled_ = true;
  coord.NotifyAllLocked();
}

void XFile::SetIoCompletion(std::uint32_t port_handle, std::uint32_t key_context) noexcept {
  const std::uint64_t packed =
      (static_cast<std::uint64_t>(port_handle) << 32U) | static_cast<std::uint64_t>(key_context);
  io_completion_binding_.store(packed, std::memory_order_release);
}

void XFile::GetIoCompletion(std::uint32_t* out_port_handle,
                            std::uint32_t* out_key_context) const noexcept {
  const std::uint64_t packed = io_completion_binding_.load(std::memory_order_acquire);
  if (out_port_handle != nullptr) {
    *out_port_handle = static_cast<std::uint32_t>(packed >> 32U);
  }
  if (out_key_context != nullptr) {
    *out_key_context = static_cast<std::uint32_t>(packed & 0xFFFFFFFFULL);
  }
}

std::uint32_t XFile::SetPosition(std::uint64_t new_position) {
  std::scoped_lock lock(io_mutex_);
  if (!vfs_file_ || !vfs_file_->is_open()) {
    return x_status_invalid_handle;
  }
  position_ = new_position;
  return x_status_success;
}

std::uint32_t XFile::SetLength(std::uint64_t new_length) {
  std::scoped_lock lock(io_mutex_);
  if (!vfs_file_ || !vfs_file_->is_open()) {
    return x_status_invalid_handle;
  }
  const vfs::VfsStatus status = vfs_file_->SetLength(new_length);
  if (status == vfs::VfsStatus::kSuccess && position_ > new_length) {
    position_ = new_length;
  }
  return VfsStatusToNtStatus(status);
}

std::uint32_t XFile::Flush() {
  std::scoped_lock lock(io_mutex_);
  if (!vfs_file_ || !vfs_file_->is_open()) {
    return x_status_invalid_handle;
  }
  return VfsStatusToNtStatus(vfs_file_->Flush());
}

std::uint32_t XFile::CommitAtomic() {
  std::scoped_lock lock(io_mutex_);
  if (!vfs_file_ || !vfs_file_->is_open()) {
    return x_status_invalid_handle;
  }
  return VfsStatusToNtStatus(vfs_file_->CommitAtomic());
}

std::uint32_t XFile::QueryInfo(FileInfo* out_info) const {
  if (out_info == nullptr) {
    return x_status_invalid_parameter;
  }
  std::scoped_lock lock(io_mutex_);
  if (!vfs_file_) {
    return x_status_invalid_handle;
  }
  const vfs::VfsEntry* ent = vfs_file_->entry();
  if (ent == nullptr) {
    return x_status_unsuccessful;
  }

  out_info->size = ent->size();
  out_info->allocation_size = ent->allocation_size();
  out_info->position = position_;
  out_info->create_time = ent->timestamps().create_timestamp;
  out_info->access_time = ent->timestamps().access_timestamp;
  out_info->write_time = ent->timestamps().write_timestamp;
  out_info->attributes = ent->attributes();
  out_info->is_directory = ent->is_directory();
  out_info->path = ent->absolute_path();
  out_info->name = ent->name();
  return x_status_success;
}

void XFile::RebindAfterRename(std::unique_ptr<vfs::VfsFile> new_file, std::string new_name) {
  std::unique_ptr<vfs::VfsFile> old_file;
  {
    std::scoped_lock lock(io_mutex_);
    if (new_file != nullptr) {
      old_file = std::move(vfs_file_);
      vfs_file_ = std::move(new_file);
    }
  }
  if (!new_name.empty()) {
    set_name(std::move(new_name));
  }
  if (old_file != nullptr) {
    old_file->Close();
  }
}

void XFile::Close() {
  std::scoped_lock lock(io_mutex_);
  if (vfs_file_ != nullptr) {
    vfs_file_->Close();
    vfs_file_.reset();
  }
}

std::uint64_t XFile::position() const noexcept {
  std::scoped_lock lock(io_mutex_);
  return position_;
}

bool XFile::is_open() const noexcept {
  std::scoped_lock lock(io_mutex_);
  return vfs_file_ != nullptr && vfs_file_->is_open();
}

vfs::VfsFileAccess XFile::vfs_access() const noexcept {
  std::scoped_lock lock(io_mutex_);
  return (vfs_file_ != nullptr) ? vfs_file_->access() : vfs::VfsFileAccess::kReadOnly;
}

std::size_t XFile::directory_enum_index() const noexcept {
  std::scoped_lock lock(io_mutex_);
  return directory_enum_index_;
}

void XFile::set_directory_enum_index(std::size_t index) noexcept {
  std::scoped_lock lock(io_mutex_);
  directory_enum_index_ = index;
}

std::string XFile::directory_enum_pattern() const {
  std::scoped_lock lock(io_mutex_);
  return directory_enum_pattern_;
}

void XFile::set_directory_enum_pattern(std::string pattern) {
  std::scoped_lock lock(io_mutex_);
  directory_enum_pattern_ = std::move(pattern);
}

void XFile::OnAllHandlesClosed() {
  // `[S6-KRN-03]`: Keep `vfs_file_` open until `~XFile()` runs when the final `ObjectRef<XFile>`
  // drops so in-flight overlapped async IRPs holding a pointer reference complete cleanly even if
  // the guest closes the file handle immediately after issuing `NtReadFile` / `NtWriteFile`.
}

bool XFile::IsSignaledLocked(std::uint32_t /*waiter_thread_id*/, bool /*entered_wait*/,
                             std::uint64_t /*wait_start_pulse_epoch*/) const noexcept {
  return io_signaled_;
}

WaitAcquireResult XFile::TryAcquireLocked(std::uint32_t /*waiter_thread_id*/, bool /*entered_wait*/,
                                          std::uint64_t /*wait_start_pulse_epoch*/) noexcept {
  return io_signaled_ ? WaitAcquireResult::kAcquired : WaitAcquireResult::kNotSignaled;
}

}  // namespace xello::kernel
