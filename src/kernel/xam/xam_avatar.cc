// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/endian.h"
#include "xello/base/logging.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xam.h"

#include "xam_internal.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace xello::kernel::xam {

namespace {

constexpr std::uint32_t x_e_invalid_arg = 0x80070057U;
constexpr std::uint32_t x_e_no_such_user = 0x80070525U;
constexpr std::uint32_t x_e_file_not_found = 0x80070002U;
constexpr std::uint32_t x_e_no_more_files = 0x80070012U;

constexpr std::size_t avatar_metadata_size = XamState::avatar_metadata_bytes;
constexpr std::uint32_t avatar_assets_result_bytes = 0x1000U;
constexpr std::uint32_t avatar_max_batch_count = 32U;
constexpr std::uint32_t avatar_body_type_male = 1U;
constexpr std::uint32_t avatar_body_type_female = 2U;

[[nodiscard]] constexpr std::uint32_t ToOverlappedExtendedError(std::uint32_t err) noexcept {
  if (err == x_error_success) {
    return 0U;
  }
  if ((err & 0x80000000U) != 0U) {
    return err;
  }
  return 0x80070000U | (err & 0xFFFFU);
}

// Populates a clean-room deterministic 1000-byte XAVATAR_METADATA block seeded by `seed` and
// `body_type_mask` (1 = male, 2 = female, 3 = either) so titles inspecting metadata headers see
// consistent, non-zero, deterministic offline avatar attributes without proprietary assets.
void FillDeterministicAvatarMetadata(std::array<std::uint8_t, avatar_metadata_size>* out,
                                     std::uint64_t seed, std::uint32_t body_type_mask) noexcept {
  if (out == nullptr) {
    return;
  }
  out->fill(0U);

  const std::uint32_t body_type =
      ((body_type_mask & avatar_body_type_female) != 0U &&
       (body_type_mask & avatar_body_type_male) == 0U)
          ? avatar_body_type_female
          : ((body_type_mask == 3U && (seed & 1ULL) != 0ULL) ? avatar_body_type_female
                                                             : avatar_body_type_male);

  // Clean-room metadata header fields (big-endian): body type, version, deterministic skin/hair
  // palette indices, and seed fingerprint.
  base::StoreBigEndian<std::uint32_t>(out->data() + 0x00U, body_type);
  base::StoreBigEndian<std::uint32_t>(out->data() + 0x04U, 1U);  // metadata version
  base::StoreBigEndian<std::uint64_t>(out->data() + 0x08U, seed);
  base::StoreBigEndian<std::uint32_t>(out->data() + 0x10U,
                                      static_cast<std::uint32_t>((seed ^ 0x5A3C961FULL) & 0xFFFFU));
}

[[nodiscard]] std::uint32_t ResolveAvatarUserSlot(const ProfileManager& pm,
                                                  std::uint32_t user_index) {
  if (user_index == user_index_any) {
    for (std::uint32_t i = 0U; i < max_user_slots; ++i) {
      if (pm.IsSignedIn(i)) {
        return i;
      }
    }
    return max_user_slots;
  }
  return user_index;
}

class XAvatarAssetEnumerator final : public detail::XEnumerator {
 public:
  XAvatarAssetEnumerator(KernelState* ks, std::uint32_t max_items)
      : XEnumerator(ks, Kind::kAvatarAssets, std::max(1U, max_items), 64U) {}

  std::uint32_t WriteNextBatch(memory::Memory& /*memory*/, std::uint32_t /*buffer_ptr*/,
                               std::uint32_t /*buffer_size*/, std::uint32_t* out_count) override {
    if (out_count != nullptr) {
      *out_count = 0U;
    }
    return x_error_no_more_files;
  }
};

void FinishAvatarCall(KernelState& ks, cpu::ppc::PPCContext& ctx, std::uint32_t overlapped_ptr,
                      std::uint32_t status, std::uint32_t bytes_transferred = 0U) {
  if (overlapped_ptr != 0U) {
    if (ks.memory() == nullptr ||
        !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                        /*require_write=*/true)) {
      ReturnHResult(ctx, x_e_invalid_arg);
      return;
    }
    CompleteOverlapped(ks, overlapped_ptr, status, ToOverlappedExtendedError(status),
                       (status == x_error_success) ? bytes_transferred : 0U);
    ReturnU32(ctx, x_error_io_pending);
    return;
  }
  ReturnHResult(ctx, status);
}

// Ordinal 0x05DC (1500):
//   HRESULT XamAvatarInitialize(coordinate_system, flags, hw_thread, joints_buf_count, d3d_device)
void XamAvatarInitialize_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t coordinate_system = ArgU32(ctx, 0U);
  const std::uint32_t flags = ArgU32(ctx, 1U);
  GetXamState(ks).InitializeAvatar(coordinate_system, flags);
  XELLO_LOG_DEBUG(base::LogCategory::kKernel, "XamAvatarInitialize(coord={}, flags=0x{:X}) -> S_OK",
                  coordinate_system, flags);
  ReturnHResult(ctx, x_error_success);
}

// Ordinal 0x05DD (1501): HRESULT XamAvatarShutdown()
void XamAvatarShutdown_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  GetXamState(ks).ShutdownAvatar();
  XELLO_LOG_DEBUG(base::LogCategory::kKernel, "XamAvatarShutdown() -> S_OK");
  ReturnHResult(ctx, x_error_success);
}

// Ordinal 0x05DE (1502):
//   HRESULT XamAvatarGetManifestLocalUser(user_index, out_manifest_ptr, overlapped_ptr)
void XamAvatarGetManifestLocalUser_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t out_manifest_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 2U);

  if (out_manifest_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_manifest_ptr, avatar_metadata_size,
                                      /*require_write=*/true)) {
    FinishAvatarCall(ks, ctx, overlapped_ptr, x_e_invalid_arg);
    return;
  }

  XamState& xam = GetXamState(ks);
  const std::uint32_t slot = ResolveAvatarUserSlot(xam.profile_manager(), user_index);
  if (slot >= max_user_slots || !xam.profile_manager().IsSignedIn(slot)) {
    FinishAvatarCall(ks, ctx, overlapped_ptr, x_e_no_such_user);
    return;
  }

  std::array<std::uint8_t, avatar_metadata_size> manifest{};
  if (!xam.TryGetAvatarManifest(slot, &manifest)) {
    const auto prof = xam.profile_manager().GetProfile(slot);
    const std::uint64_t seed = prof.has_value()
                                   ? prof->xuid
                                   : (default_offline_xuid_base + static_cast<std::uint64_t>(slot));
    FillDeterministicAvatarMetadata(&manifest, seed, avatar_body_type_male);
  }
  ks.memory()->CopyToGuest(out_manifest_ptr, manifest.data(), manifest.size());
  FinishAvatarCall(ks, ctx, overlapped_ptr, x_error_success,
                   static_cast<std::uint32_t>(manifest.size()));
}

// Ordinal 0x05DF (1503):
//   HRESULT XamAvatarGetManifestsByXuid(user_index, xuid_count, xuids_ptr, out_manifests_ptr,
//                                       overlapped_ptr)
void XamAvatarGetManifestsByXuid_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t xuid_count = ArgU32(ctx, 1U);
  const std::uint32_t xuids_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t out_manifests_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 4U);

  if (xuid_count == 0U || xuid_count > avatar_max_batch_count || xuids_ptr == 0U ||
      out_manifests_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    FinishAvatarCall(ks, ctx, overlapped_ptr, x_e_invalid_arg);
    return;
  }

  const std::size_t xuids_bytes = static_cast<std::size_t>(xuid_count) * sizeof(std::uint64_t);
  const std::size_t out_bytes = static_cast<std::size_t>(xuid_count) * avatar_metadata_size;
  if (!detail::IsGuestRangeAccessible(*ks.memory(), xuids_ptr, xuids_bytes,
                                      /*require_write=*/false) ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_manifests_ptr, out_bytes,
                                      /*require_write=*/true)) {
    FinishAvatarCall(ks, ctx, overlapped_ptr, x_e_invalid_arg);
    return;
  }

  XamState& xam = GetXamState(ks);
  for (std::uint32_t i = 0U; i < xuid_count; ++i) {
    const auto xuid = ks.memory()->Read<std::uint64_t>(
        xuids_ptr + (i * static_cast<std::uint32_t>(sizeof(std::uint64_t))));
    std::array<std::uint8_t, avatar_metadata_size> manifest{};
    bool loaded_local = false;
    if (const auto slot = xam.profile_manager().FindUserIndexByXuid(xuid); slot.has_value()) {
      loaded_local = xam.TryGetAvatarManifest(*slot, &manifest);
    }
    if (!loaded_local) {
      FillDeterministicAvatarMetadata(
          &manifest, xuid != 0ULL ? xuid : (default_offline_xuid_base + i), avatar_body_type_male);
    }
    ks.memory()->CopyToGuest(
        out_manifests_ptr + (i * static_cast<std::uint32_t>(avatar_metadata_size)), manifest.data(),
        manifest.size());
  }

  FinishAvatarCall(ks, ctx, overlapped_ptr, x_error_success, static_cast<std::uint32_t>(out_bytes));
}

// Ordinal 0x05E0 (1504):
//   HRESULT XamAvatarGetAssetsResultSize(component_mask, out_size_ptr)
// Also tolerates the 3-argument variant `(metadata_ptr, component_mask, out_size_ptr)`.
void XamAvatarGetAssetsResultSize_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t arg1_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t arg2_ptr = ArgGuestAddr(ctx, 2U);

  if (ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    ReturnHResult(ctx, x_e_invalid_arg);
    return;
  }

  std::uint32_t out_size_ptr = 0U;
  if (arg1_ptr != 0U &&
      detail::IsGuestRangeAccessible(*ks.memory(), arg1_ptr, sizeof(std::uint32_t),
                                     /*require_write=*/true)) {
    out_size_ptr = arg1_ptr;
  } else if (arg2_ptr != 0U &&
             detail::IsGuestRangeAccessible(*ks.memory(), arg2_ptr, sizeof(std::uint32_t),
                                            /*require_write=*/true)) {
    out_size_ptr = arg2_ptr;
  }

  if (out_size_ptr == 0U) {
    ReturnHResult(ctx, x_e_invalid_arg);
    return;
  }

  ks.memory()->Write<std::uint32_t>(out_size_ptr, avatar_assets_result_bytes);
  ReturnHResult(ctx, x_error_success);
}

// Ordinal 0x05E1 (1505):
//   HRESULT XamAvatarGetAssets(metadata_ptr, component_mask, flags, result_buf_size,
//                              out_result_ptr, overlapped_ptr)
void XamAvatarGetAssets_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t metadata_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t component_mask = ArgU32(ctx, 1U);
  const std::uint32_t result_buf_size = ArgU32(ctx, 3U);
  const std::uint32_t out_result_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 5U);

  if (metadata_ptr == 0U || out_result_ptr == 0U || result_buf_size < 0x10U ||
      ks.memory() == nullptr || !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), metadata_ptr, 0x10U,
                                      /*require_write=*/false) ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_result_ptr, result_buf_size,
                                      /*require_write=*/true)) {
    FinishAvatarCall(ks, ctx, overlapped_ptr, x_e_invalid_arg);
    return;
  }

  // Zero-initialize the guest asset result buffer and write a clean empty-component header.
  const std::uint32_t clear_bytes = std::min(result_buf_size, avatar_assets_result_bytes);
  ks.memory()->ZeroGuest(out_result_ptr, clear_bytes);
  ks.memory()->Write<std::uint32_t>(out_result_ptr + 0x00U, clear_bytes);
  ks.memory()->Write<std::uint32_t>(out_result_ptr + 0x04U, component_mask);
  ks.memory()->Write<std::uint32_t>(out_result_ptr + 0x08U, 0U);  // 0 loaded mesh components

  FinishAvatarCall(ks, ctx, overlapped_ptr, x_error_success, clear_bytes);
}

// Ordinal 0x05E2 (1506): HRESULT XamAvatarGenerateMipMaps(src_tex, dst_tex, flags)
void XamAvatarGenerateMipMaps_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t src_tex = ArgGuestAddr(ctx, 0U);
  const std::uint32_t dst_tex = ArgGuestAddr(ctx, 1U);
  if (src_tex == 0U || dst_tex == 0U) {
    ReturnHResult(ctx, x_e_invalid_arg);
    return;
  }
  ReturnHResult(ctx, x_error_success);
}

// Ordinal 0x05E3 (1507): HRESULT XamAvatarSetCustomAsset(asset_type, buffer_size, buffer_ptr)
void XamAvatarSetCustomAsset_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t buffer_size = ArgU32(ctx, 1U);
  const std::uint32_t buffer_ptr = ArgGuestAddr(ctx, 2U);
  if (buffer_size > 0U && (buffer_ptr == 0U || ks.memory() == nullptr ||
                           !detail::IsGuestRangeAccessible(*ks.memory(), buffer_ptr, buffer_size,
                                                           /*require_write=*/false))) {
    ReturnHResult(ctx, x_e_invalid_arg);
    return;
  }
  (void)GetXamState(ks).IncrementAvatarCustomAssetCount();
  ReturnHResult(ctx, x_error_success);
}

// Ordinal 0x05E4 (1508): HRESULT XamAvatarSetManifest(user_index, manifest_ptr, overlapped_ptr)
void XamAvatarSetManifest_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t manifest_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 2U);

  if (manifest_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), manifest_ptr, avatar_metadata_size,
                                      /*require_write=*/false)) {
    FinishAvatarCall(ks, ctx, overlapped_ptr, x_e_invalid_arg);
    return;
  }

  XamState& xam = GetXamState(ks);
  const std::uint32_t slot = ResolveAvatarUserSlot(xam.profile_manager(), user_index);
  if (slot >= max_user_slots) {
    FinishAvatarCall(ks, ctx, overlapped_ptr, x_e_no_such_user);
    return;
  }

  std::array<std::uint8_t, avatar_metadata_size> manifest{};
  ks.memory()->CopyFromGuest(manifest.data(), manifest_ptr, manifest.size());
  xam.SetAvatarManifest(slot, manifest);
  FinishAvatarCall(ks, ctx, overlapped_ptr, x_error_success,
                   static_cast<std::uint32_t>(manifest.size()));
}

// Ordinal 0x05E7 (1511):
//   HRESULT XamAvatarLoadAnimation(animation_id, flags, out_anim_ptr, overlapped_ptr)
void XamAvatarLoadAnimation_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t out_anim_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 3U);

  if (out_anim_ptr != 0U && ks.memory() != nullptr &&
      detail::IsGuestRangeAccessible(*ks.memory(), out_anim_ptr, sizeof(std::uint32_t),
                                     /*require_write=*/true)) {
    ks.memory()->Write<std::uint32_t>(out_anim_ptr, 0U);
  }
  // Clean-room offline host ships zero proprietary Xbox 360 Avatar animation packs.
  FinishAvatarCall(ks, ctx, overlapped_ptr, x_e_file_not_found);
}

// Ordinal 0x05E8 (1512): HRESULT XamAvatarBeginEnumAssets(flags, out_handle_ptr)
void XamAvatarBeginEnumAssets_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t flags = ArgU32(ctx, 0U);
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 1U);

  if (out_handle_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_handle_ptr, sizeof(std::uint32_t),
                                      /*require_write=*/true)) {
    ReturnHResult(ctx, x_e_invalid_arg);
    return;
  }

  auto enumerator = MakeObject<XAvatarAssetEnumerator>(&ks, 16U);
  enumerator->SetHeaderMetadata(detail::xam_app_id_xam, detail::xam_msg_avatar_enumerate,
                                detail::xam_msg_avatar_close, 0U, flags);
  std::uint32_t handle = x_invalid_handle_value;
  if (ks.object_table().AddHandle(enumerator, &handle) != x_status_success) {
    ReturnU32(ctx, x_error_not_enough_memory);
    return;
  }
  enumerator->SetHandle(handle);

  ks.memory()->Write<std::uint32_t>(out_handle_ptr, handle);
  ReturnHResult(ctx, x_error_success);
}

// Ordinal 0x05E9 (1513): HRESULT XamAvatarEndEnumAssets(handle)
void XamAvatarEndEnumAssets_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t handle = ArgU32(ctx, 0U);
  ObjectRef<XObject> obj = ks.object_table().LookupObject(handle);
  if (dynamic_cast<XAvatarAssetEnumerator*>(obj.Get()) == nullptr) {
    ReturnU32(ctx, x_error_invalid_handle);
    return;
  }
  if (ks.object_table().RemoveHandle(handle) != x_status_success) {
    ReturnU32(ctx, x_error_invalid_handle);
    return;
  }
  ReturnHResult(ctx, x_error_success);
}

// Ordinal 0x05EA (1514):
//   HRESULT XamAvatarEnumAssets(handle, out_buf_ptr, buf_size, out_count_ptr, overlapped_ptr)
void XamAvatarEnumAssets_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t out_buf_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t buf_size = ArgU32(ctx, 2U);
  const std::uint32_t out_count_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 4U);

  ObjectRef<XObject> obj = ks.object_table().LookupObject(handle);
  auto* enumerator = dynamic_cast<detail::XEnumerator*>(obj.Get());
  if (enumerator == nullptr || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    FinishAvatarCall(ks, ctx, overlapped_ptr, x_error_invalid_handle);
    return;
  }

  std::uint32_t written = 0U;
  const std::uint32_t err =
      enumerator->WriteNextBatch(*ks.memory(), out_buf_ptr, buf_size, &written);
  if (out_count_ptr != 0U &&
      detail::IsGuestRangeAccessible(*ks.memory(), out_count_ptr, sizeof(std::uint32_t),
                                     /*require_write=*/true)) {
    ks.memory()->Write<std::uint32_t>(out_count_ptr, written);
  }
  const std::uint32_t hr = (err == x_error_no_more_files) ? x_e_no_more_files : err;
  FinishAvatarCall(ks, ctx, overlapped_ptr, hr, written);
}

// Ordinal 0x05EB (1515):
//   HRESULT XamAvatarGetMetadataRandom(body_type_mask, count, out_metadata_ptr, overlapped_ptr)
void XamAvatarGetMetadataRandom_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t body_type_mask = ArgU32(ctx, 0U);
  const std::uint32_t count = ArgU32(ctx, 1U);
  const std::uint32_t out_metadata_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 3U);

  if (count == 0U || count > avatar_max_batch_count || out_metadata_ptr == 0U ||
      ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    FinishAvatarCall(ks, ctx, overlapped_ptr, x_e_invalid_arg);
    return;
  }

  const std::size_t total_bytes = static_cast<std::size_t>(count) * avatar_metadata_size;
  if (!detail::IsGuestRangeAccessible(*ks.memory(), out_metadata_ptr, total_bytes,
                                      /*require_write=*/true)) {
    FinishAvatarCall(ks, ctx, overlapped_ptr, x_e_invalid_arg);
    return;
  }

  XamState& xam = GetXamState(ks);
  for (std::uint32_t i = 0U; i < count; ++i) {
    const std::uint32_t seq = xam.NextAvatarRandomSequence();
    const std::uint64_t seed =
        0x58454C4C4F415600ULL ^ (static_cast<std::uint64_t>(seq) * 0x9E3779B97F4A7C15ULL);
    std::array<std::uint8_t, avatar_metadata_size> metadata{};
    FillDeterministicAvatarMetadata(&metadata, seed, body_type_mask);
    ks.memory()->CopyToGuest(
        out_metadata_ptr + (i * static_cast<std::uint32_t>(avatar_metadata_size)), metadata.data(),
        metadata.size());
  }

  FinishAvatarCall(ks, ctx, overlapped_ptr, x_error_success,
                   static_cast<std::uint32_t>(total_bytes));
}

// Ordinal 0x05EE (1518): HRESULT XamAvatarGetMetadataSignedOutProfileCount(out_count_ptr)
void XamAvatarGetMetadataSignedOutProfileCount_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t out_count_ptr = ArgGuestAddr(ctx, 0U);
  if (out_count_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_count_ptr, sizeof(std::uint32_t),
                                      /*require_write=*/true)) {
    ReturnHResult(ctx, x_e_invalid_arg);
    return;
  }
  ks.memory()->Write<std::uint32_t>(out_count_ptr, 0U);
  ReturnHResult(ctx, x_error_success);
}

// Ordinal 0x05EF (1519):
//   HRESULT XamAvatarGetMetadataSignedOutProfile(profile_index, out_metadata_ptr)
void XamAvatarGetMetadataSignedOutProfile_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t out_metadata_ptr = ArgGuestAddr(ctx, 1U);
  if (out_metadata_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_metadata_ptr, avatar_metadata_size,
                                      /*require_write=*/true)) {
    ReturnHResult(ctx, x_e_invalid_arg);
    return;
  }
  // Signed-out preset count is 0 on clean-room offline host.
  ReturnHResult(ctx, x_e_invalid_arg);
}

// Ordinal 0x05F7 (1527):
//   HRESULT XamAvatarGetInstalledAssetPackageDescription(package_index, out_desc_ptr,
//                                                        inout_size_ptr)
void XamAvatarGetInstalledAssetPackageDescription_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t out_desc_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t inout_size_ptr = ArgGuestAddr(ctx, 2U);

  if (ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    ReturnHResult(ctx, x_e_invalid_arg);
    return;
  }
  if (inout_size_ptr != 0U) {
    if (!detail::IsGuestRangeAccessible(*ks.memory(), inout_size_ptr, sizeof(std::uint32_t),
                                        /*require_write=*/true)) {
      ReturnHResult(ctx, x_e_invalid_arg);
      return;
    }
    ks.memory()->Write<std::uint32_t>(inout_size_ptr, 0U);
  }
  if (out_desc_ptr != 0U &&
      detail::IsGuestRangeAccessible(*ks.memory(), out_desc_ptr, sizeof(std::uint32_t),
                                     /*require_write=*/true)) {
    ks.memory()->Write<std::uint32_t>(out_desc_ptr, 0U);
  }
  // Clean-room offline host ships zero proprietary Xbox 360 AvatarAssetPack files.
  ReturnHResult(ctx, x_e_file_not_found);
}

}  // namespace

std::size_t RegisterXamAvatarExports(KernelState& ks) {
  constexpr std::string_view lib = "xam.xex";
  detail::RegisterHleOrdinal(ks, lib, 0x05DCU, "XamAvatarInitialize", &XamAvatarInitialize_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x05DDU, "XamAvatarShutdown", &XamAvatarShutdown_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x05DEU, "XamAvatarGetManifestLocalUser",
                             &XamAvatarGetManifestLocalUser_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x05DFU, "XamAvatarGetManifestsByXuid",
                             &XamAvatarGetManifestsByXuid_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x05E0U, "XamAvatarGetAssetsResultSize",
                             &XamAvatarGetAssetsResultSize_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x05E1U, "XamAvatarGetAssets", &XamAvatarGetAssets_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x05E2U, "XamAvatarGenerateMipMaps",
                             &XamAvatarGenerateMipMaps_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x05E3U, "XamAvatarSetCustomAsset",
                             &XamAvatarSetCustomAsset_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x05E4U, "XamAvatarSetManifest", &XamAvatarSetManifest_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x05E7U, "XamAvatarLoadAnimation",
                             &XamAvatarLoadAnimation_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x05E8U, "XamAvatarBeginEnumAssets",
                             &XamAvatarBeginEnumAssets_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x05E9U, "XamAvatarEndEnumAssets",
                             &XamAvatarEndEnumAssets_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x05EAU, "XamAvatarEnumAssets", &XamAvatarEnumAssets_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x05EBU, "XamAvatarGetMetadataRandom",
                             &XamAvatarGetMetadataRandom_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x05EEU, "XamAvatarGetMetadataSignedOutProfileCount",
                             &XamAvatarGetMetadataSignedOutProfileCount_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x05EFU, "XamAvatarGetMetadataSignedOutProfile",
                             &XamAvatarGetMetadataSignedOutProfile_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x05F7U, "XamAvatarGetInstalledAssetPackageDescription",
                             &XamAvatarGetInstalledAssetPackageDescription_Shim);
  return 17U;
}

}  // namespace xello::kernel::xam
