// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/clock.h"
#include "xello/base/endian.h"
#include "xello/base/logging.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/ppc/ppc_fpscr.h"
#include "xello/kernel/export_resolver.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xex_headers.h"
#include "xello/kernel/xex_module.h"
#include "xello/kernel/xthread.h"
#include "xello/memory/memory.h"

#include "xboxkrnl_internal.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <future>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xello::kernel::xboxkrnl {

namespace {

[[nodiscard]] bool EqualsIgnoreCaseAscii(std::string_view lhs, std::string_view rhs) noexcept {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (std::size_t i = 0U; i < lhs.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(lhs[i])) !=
        std::tolower(static_cast<unsigned char>(rhs[i]))) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] std::uint32_t MakeXConfigKey(std::uint16_t category, std::uint16_t setting) noexcept {
  return (static_cast<std::uint32_t>(category) << 16U) | static_cast<std::uint32_t>(setting);
}

[[nodiscard]] XexModule* ResolveModuleByHandle(KernelState& ks, std::uint32_t module_handle) {
  if (module_handle == 0U) {
    return ks.executable_module();
  }
  const auto state = GetXboxkrnlState(ks);
  if (module_handle == state->vars.xex_executable_module_handle) {
    return ks.executable_module();
  }
  if (state->vars.xex_executable_module_handle != 0U && ks.memory() != nullptr &&
      ks.memory()->IsInitialized()) {
    const auto ldr_ptr = ks.memory()->Read<std::uint32_t>(state->vars.xex_executable_module_handle);
    if (ldr_ptr != 0U && module_handle == ldr_ptr) {
      return ks.executable_module();
    }
  }
  if (XexModule* exe = ks.executable_module();
      exe != nullptr &&
      (module_handle == exe->base_address() ||
       (exe->xex_header_guest_addr() != 0U && module_handle == exe->xex_header_guest_addr()) ||
       (exe->ldr_entry_guest_addr() != 0U && module_handle == exe->ldr_entry_guest_addr()))) {
    return exe;
  }

  std::string mod_name;
  {
    std::scoped_lock lock(state->misc_mutex);
    if (const auto it = state->module_handle_to_name.find(module_handle);
        it != state->module_handle_to_name.end()) {
      mod_name = it->second;
    }
  }
  if (!mod_name.empty()) {
    return ks.module_manager().FindModule(mod_name);
  }
  for (XexModule* mod : ks.module_manager().SnapshotModules()) {
    if (mod != nullptr &&
        (mod->base_address() == module_handle ||
         (mod->xex_header_guest_addr() != 0U && mod->xex_header_guest_addr() == module_handle) ||
         (mod->ldr_entry_guest_addr() != 0U && mod->ldr_entry_guest_addr() == module_handle))) {
      return mod;
    }
  }
  return nullptr;
}

// Reads an optional header field directly from a mapped guest XEX2 header ("XEX2" magic at
// `header_base`). Follows authentic retail Xbox 360 RtlImageXexHeaderField semantics:
//   - (key & 0xFF) == 0x00: returns inline 32-bit value `opt.value`
//   - (key & 0xFF) == 0x01: returns guest VA of the 4-byte BE inline value (`header_base + 24 + i*8
//   + 4`)
//   - (key & 0xFF) >= 0x02: returns guest VA `header_base + opt.value` (bounds-checked)
[[nodiscard]] std::optional<std::uint32_t> ReadMappedXexHeaderField(const memory::Memory& mem,
                                                                    std::uint32_t header_base,
                                                                    std::uint32_t field_key) {
  if (header_base == 0U || !IsGuestRangeMapped(mem, header_base, sizeof(Xex2RawHeader))) {
    return std::nullopt;
  }
  if (mem.Read<std::uint32_t>(header_base) != kXex2Magic) {
    return std::nullopt;
  }
  const auto pe_data_offset = mem.Read<std::uint32_t>(header_base + 8U);
  const auto opt_count = mem.Read<std::uint32_t>(header_base + 20U);
  if (opt_count > 1024U) {
    return 0U;
  }
  const std::uint32_t table_bytes = opt_count * 8U;
  if (!IsGuestRangeMapped(mem, header_base + 24U, table_bytes)) {
    return 0U;
  }

  for (std::uint32_t i = 0U; i < opt_count; ++i) {
    const std::uint32_t entry_va = header_base + 24U + (i * 8U);
    const auto key = mem.Read<std::uint32_t>(entry_va);
    if (key != field_key) {
      continue;
    }
    const auto value = mem.Read<std::uint32_t>(entry_va + 4U);
    const std::uint32_t size_tag = field_key & 0xFFU;
    if (size_tag == 0U) {
      return value;
    }
    if (size_tag == 1U) {
      return entry_va + 4U;
    }
    if (value == 0U || (pe_data_offset != 0U && value >= pe_data_offset)) {
      return 0U;
    }
    const std::uint32_t field_va = header_base + value;
    if (field_va < header_base || !IsGuestRangeMapped(mem, field_va, 4U)) {
      return 0U;
    }
    return field_va;
  }
  return 0U;
}

// Invokes PE TLS callbacks (`AddressOfCallBacks`) followed by `DllMain(handle, 1, 0)` once for a
// newly loaded executable DLL module (`[S7-KRN-04]`).
void InvokeDllAttachCallbacks(KernelState& ks, XexModule* mod, std::uint32_t handle,
                              std::uint32_t module_flags) {
  constexpr std::uint32_t k_xex_load_flag_dll_no_init = 0x00000040U;
  if (mod == nullptr || mod == ks.executable_module() || mod->is_resource_only() ||
      (module_flags & k_xex_load_flag_dll_no_init) != 0U) {
    return;
  }
  const bool has_entry = (mod->entry_point() != 0U);
  const bool has_tls_callbacks = !mod->tls_callbacks().empty();
  if (!has_entry && !has_tls_callbacks) {
    return;
  }

  bool should_invoke = false;
  {
    const std::shared_ptr<XboxkrnlState> state = GetXboxkrnlState(ks);
    std::scoped_lock lock(state->misc_mutex);
    should_invoke = state->dll_main_initialized_modules.insert(mod).second;
  }
  if (!should_invoke) {
    return;
  }

  XELLO_LOG_INFO(base::LogCategory::kKernel,
                 "XexLoadImage('{}') -> handle=0x{:08X} base=0x{:08X} entry=0x{:08X} tls_cbs={} "
                 "(DLL_PROCESS_ATTACH)",
                 mod->name(), handle, mod->base_address(), mod->entry_point(),
                 mod->tls_callbacks().size());
  XThread* cur = XThread::GetCurrentThread();
  if (cur == nullptr || ks.a64_backend() == nullptr || !ks.a64_backend()->IsInitialized()) {
    return;
  }

  constexpr std::uint64_t k_dll_process_attach = 1ULL;
  // Windows/Xbox 360 PE loader invokes IMAGE_TLS_DIRECTORY32 callbacks before DllMain.
  for (const std::uint32_t cb_va : mod->tls_callbacks()) {
    if (cb_va == 0U || ks.IsTitleTerminationRequested() || ks.IsShuttingDown()) {
      break;
    }
    (void)cur->ExecuteGuestCallback(cb_va, mod->base_address(), k_dll_process_attach, 0ULL);
  }
  if (has_entry && !ks.IsTitleTerminationRequested() && !ks.IsShuttingDown()) {
    const std::uint64_t dll_ok =
        cur->ExecuteGuestCallback(mod->entry_point(), handle, k_dll_process_attach, 0ULL);
    if (dll_ok == 0ULL && !ks.IsTitleTerminationRequested() && !ks.IsShuttingDown()) {
      XELLO_LOG_WARN(base::LogCategory::kKernel,
                     "XexLoadImage('{}'): DllMain(0x{:08X}) returned FALSE", mod->name(),
                     mod->entry_point());
    }
  }
}

void InvokeDllDetachCallbacks(KernelState& ks, XexModule* mod, std::uint32_t handle) {
  if (mod == nullptr || mod == ks.executable_module() || mod->is_resource_only()) {
    return;
  }
  XThread* cur = XThread::GetCurrentThread();
  if (cur == nullptr || ks.a64_backend() == nullptr || !ks.a64_backend()->IsInitialized()) {
    return;
  }

  constexpr std::uint64_t k_dll_process_detach = 0ULL;
  if (mod->entry_point() != 0U && !ks.IsTitleTerminationRequested() && !ks.IsShuttingDown()) {
    (void)cur->ExecuteGuestCallback(mod->entry_point(), handle, k_dll_process_detach, 0ULL);
  }
  // Tear down PE TLS callbacks in reverse registration order after DllMain detaches.
  for (auto it = mod->tls_callbacks().rbegin(); it != mod->tls_callbacks().rend(); ++it) {
    if (*it == 0U || ks.IsTitleTerminationRequested() || ks.IsShuttingDown()) {
      break;
    }
    (void)cur->ExecuteGuestCallback(*it, mod->base_address(), k_dll_process_detach, 0ULL);
  }
}

}  // namespace

// ============================================================================
// Modules, XConfig, Notifications, HAL & Debug
// ============================================================================

void XexLoadImage(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t name_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t module_flags = ArgU32(ctx, 1U);
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 3U);

  if (mem == nullptr || !mem->IsInitialized() || name_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  if (out_handle_ptr != 0U && !IsGuestRangeWritable(*mem, out_handle_ptr, sizeof(std::uint32_t))) {
    ReturnStatus(ctx, x_status_access_violation);
    return;
  }

  const std::string name = ReadGuestString(*mem, name_ptr, 512U);
  const std::string norm = ExportResolver::NormalizeLibraryName(name);

  if (norm == "xboxkrnl.exe" || norm == "xam.xex" || norm == "xbdm.xex") {
    std::uint32_t h = hle_module_handle_xboxkrnl;
    if (norm == "xam.xex") {
      h = hle_module_handle_xam;
    } else if (norm == "xbdm.xex") {
      h = hle_module_handle_xbdm;
    }
    if (out_handle_ptr != 0U) {
      mem->Write<std::uint32_t>(out_handle_ptr, h);
    }
    ReturnStatus(ctx, x_status_success);
    return;
  }

  XexModule* mod = ks.module_manager().FindModule(name);
  std::vector<std::string> newly_loaded_deps;
  XexLoadResult res{};
  bool load_attempted = false;
  if (mod == nullptr && ks.vfs() != nullptr) {
    XexKeyRing keys;
    std::string vfs_path = name;
    if (ks.vfs()->ResolvePath(vfs_path) == nullptr) {
      vfs_path = "game:\\" + name;
    }
    load_attempted = (ks.vfs()->ResolvePath(vfs_path) != nullptr);
    mod = ks.module_manager().LoadModuleFromVfs(vfs_path, *ks.vfs(), keys, &res);
    if (mod != nullptr && mod->is_loaded()) {
      const ImportResolutionReport imp_report =
          ks.module_manager().ResolveImports(*mod, ks.vfs(), &keys);
      newly_loaded_deps = imp_report.loaded_dependent_modules;
    }
  }

  if (mod == nullptr || !mod->is_loaded()) {
    if (out_handle_ptr != 0U) {
      mem->Write<std::uint32_t>(out_handle_ptr, 0U);
    }
    if (load_attempted) {
      if (res.status == XexLoadStatus::kMemoryAllocationFailed) {
        ReturnStatus(ctx, x_status_conflicting_addresses);
        return;
      }
      if (res.status != XexLoadStatus::kIoError) {
        ReturnStatus(ctx, x_status_invalid_image_format);
        return;
      }
    }
    ReturnStatus(ctx, x_status_no_such_file);
    return;
  }

  // Initialize LDR entries, unique negative-offset static TLS slots, and DllMain/TLS callbacks
  // for any transitively loaded dependent DLLs (deepest dependency first) before `mod` attaches.
  for (const auto& dep_name : std::views::reverse(newly_loaded_deps)) {
    if (XexModule* dep = ks.module_manager().FindModule(dep_name);
        dep != nullptr && dep != mod && dep->is_loaded()) {
      const std::uint32_t dep_handle = EnsureModuleLdrEntry(ks, dep);
      InvokeDllAttachCallbacks(ks, dep, dep_handle, module_flags);
    }
  }

  const std::uint32_t handle = EnsureModuleLdrEntry(ks, mod);
  if (out_handle_ptr != 0U) {
    mem->Write<std::uint32_t>(out_handle_ptr, handle);
  }

  InvokeDllAttachCallbacks(ks, mod, handle, module_flags);
  ReturnStatus(ctx, x_status_success);
}

void XexLoadImageFromMemory(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t buf_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t buf_size = ArgU32(ctx, 1U);
  const std::uint32_t name_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t module_flags = ArgU32(ctx, 3U);
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 5U);

  constexpr std::uint32_t k_max_memory_xex_bytes = 128U * 1024U * 1024U;
  if (mem == nullptr || !mem->IsInitialized() || buf_ptr == 0U || buf_size == 0U ||
      buf_size > k_max_memory_xex_bytes) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  if (!IsGuestRangeReadable(*mem, buf_ptr, buf_size) ||
      (out_handle_ptr != 0U &&
       !IsGuestRangeWritable(*mem, out_handle_ptr, sizeof(std::uint32_t)))) {
    ReturnStatus(ctx, x_status_access_violation);
    return;
  }

  std::string name;
  if (name_ptr != 0U && IsGuestRangeReadable(*mem, name_ptr, 1U)) {
    name = ReadGuestString(*mem, name_ptr, 512U);
  }
  if (name.empty()) {
    name = "memory_module.xex";
  }

  XexModule* mod = ks.module_manager().FindModule(name);
  std::vector<std::string> newly_loaded_deps;
  XexLoadResult res{};
  if (mod == nullptr || !mod->is_loaded()) {
    std::vector<std::byte> xex_bytes(buf_size);
    mem->CopyFromGuest(xex_bytes.data(), buf_ptr, buf_size);
    XexKeyRing keys;
    mod = ks.module_manager().LoadModuleFromBuffer(name, xex_bytes, keys, &res);
    if (mod != nullptr && mod->is_loaded()) {
      const ImportResolutionReport imp_report =
          ks.module_manager().ResolveImports(*mod, ks.vfs(), &keys);
      newly_loaded_deps = imp_report.loaded_dependent_modules;
    }
  }

  if (mod == nullptr || !mod->is_loaded()) {
    if (out_handle_ptr != 0U) {
      mem->Write<std::uint32_t>(out_handle_ptr, 0U);
    }
    ReturnStatus(ctx, (res.status == XexLoadStatus::kMemoryAllocationFailed)
                          ? x_status_conflicting_addresses
                          : x_status_invalid_image_format);
    return;
  }

  for (const auto& dep_name : std::views::reverse(newly_loaded_deps)) {
    if (XexModule* dep = ks.module_manager().FindModule(dep_name);
        dep != nullptr && dep != mod && dep->is_loaded()) {
      const std::uint32_t dep_handle = EnsureModuleLdrEntry(ks, dep);
      InvokeDllAttachCallbacks(ks, dep, dep_handle, module_flags);
    }
  }

  const std::uint32_t handle = EnsureModuleLdrEntry(ks, mod);
  if (out_handle_ptr != 0U) {
    mem->Write<std::uint32_t>(out_handle_ptr, handle);
  }

  InvokeDllAttachCallbacks(ks, mod, handle, module_flags);
  ReturnStatus(ctx, x_status_success);
}

void XexUnloadImage(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t module_handle = ArgU32(ctx, 0U);
  if (module_handle == 0U || module_handle == hle_module_handle_xboxkrnl ||
      module_handle == hle_module_handle_xam || module_handle == hle_module_handle_xbdm) {
    ReturnStatus(ctx, x_status_success);
    return;
  }

  XexModule* mod = ResolveModuleByHandle(ks, module_handle);
  if (mod != nullptr && mod != ks.executable_module()) {
    bool was_initialized = false;
    {
      const std::shared_ptr<XboxkrnlState> state = GetXboxkrnlState(ks);
      std::scoped_lock lock(state->misc_mutex);
      was_initialized = (state->dll_main_initialized_modules.erase(mod) > 0U);
    }
    if (was_initialized) {
      const std::uint32_t handle = EnsureModuleLdrEntry(ks, mod);
      InvokeDllDetachCallbacks(ks, mod, handle);
    }
  }
  ReturnStatus(ctx, x_status_success);
}

void XexGetModuleHandle(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t name_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 1U);

  if (mem == nullptr || !mem->IsInitialized() || out_handle_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const auto state = GetXboxkrnlState(ks);
  if (name_ptr == 0U) {
    std::uint32_t exe_handle = 0U;
    if (ks.executable_module() != nullptr) {
      exe_handle = EnsureModuleLdrEntry(ks, ks.executable_module());
    }
    if (exe_handle == 0U && state->vars.xex_executable_module_handle != 0U) {
      exe_handle = mem->Read<std::uint32_t>(state->vars.xex_executable_module_handle);
    }
    mem->Write<std::uint32_t>(out_handle_ptr, exe_handle);
    ReturnStatus(ctx, x_status_success);
    return;
  }

  const std::string name = ReadGuestString(*mem, name_ptr, 256U);
  const std::string norm = ExportResolver::NormalizeLibraryName(name);
  if (norm == "xboxkrnl.exe") {
    mem->Write<std::uint32_t>(out_handle_ptr, hle_module_handle_xboxkrnl);
    ReturnStatus(ctx, x_status_success);
    return;
  }
  if (norm == "xam.xex") {
    mem->Write<std::uint32_t>(out_handle_ptr, hle_module_handle_xam);
    ReturnStatus(ctx, x_status_success);
    return;
  }
  if (norm == "xbdm.xex") {
    mem->Write<std::uint32_t>(out_handle_ptr, hle_module_handle_xbdm);
    ReturnStatus(ctx, x_status_success);
    return;
  }

  XexModule* mod = ks.module_manager().FindModule(name);
  if (mod == nullptr && ks.executable_module() != nullptr &&
      ExportResolver::NormalizeLibraryName(ks.executable_module()->name()) == norm) {
    mod = ks.executable_module();
  }
  if (mod == nullptr) {
    mem->Write<std::uint32_t>(out_handle_ptr, 0U);
    ReturnStatus(ctx, x_status_not_found);
    return;
  }

  const std::uint32_t handle = EnsureModuleLdrEntry(ks, mod);
  mem->Write<std::uint32_t>(out_handle_ptr, handle);
  ReturnStatus(ctx, x_status_success);
}

void XexGetProcedureAddress(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t module_handle = ArgU32(ctx, 0U);
  const std::uint32_t ordinal_or_name = ArgU32(ctx, 1U);
  const std::uint32_t out_addr_ptr = ArgGuestAddr(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || out_addr_ptr == 0U ||
      !IsGuestRangeWritable(*mem, out_addr_ptr, sizeof(std::uint32_t))) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  // Authentic Xbox 360 ABI (mirrors Win32 GetProcAddress): values <= 0xFFFF are 16-bit ordinals;
  // values > 0xFFFF (`(arg & 0xFFFF0000U) != 0U`) are guest ANSI export name pointers (used by XNA
  // titles to resolve `HostLoader_CreateInstance` from `game:\HostLoader.dll`).
  const bool lookup_by_name = (ordinal_or_name & 0xFFFF0000U) != 0U;
  std::string export_name;
  if (lookup_by_name) {
    if (!IsGuestRangeReadable(*mem, ordinal_or_name, 1U)) {
      mem->Write<std::uint32_t>(out_addr_ptr, 0U);
      ReturnStatus(ctx, x_status_invalid_parameter);
      return;
    }
    export_name = ReadGuestString(*mem, ordinal_or_name, 256U);
    if (export_name.empty()) {
      mem->Write<std::uint32_t>(out_addr_ptr, 0U);
      ReturnStatus(ctx, x_status_invalid_parameter);
      return;
    }
  }

  std::string_view builtin_lib;
  if (module_handle == hle_module_handle_xboxkrnl) {
    builtin_lib = "xboxkrnl.exe";
  } else if (module_handle == hle_module_handle_xam) {
    builtin_lib = "xam.xex";
  } else if (module_handle == hle_module_handle_xbdm) {
    builtin_lib = "xbdm.xex";
  }

  if (!builtin_lib.empty()) {
    const ExportEntry* exp = lookup_by_name
                                 ? ks.export_resolver().FindExportByName(builtin_lib, export_name)
                                 : ks.export_resolver().FindExport(
                                       builtin_lib, static_cast<std::uint16_t>(ordinal_or_name));
    if (exp == nullptr || exp->guest_address == 0U) {
      mem->Write<std::uint32_t>(out_addr_ptr, 0U);
      ReturnStatus(ctx, x_status_entrypoint_not_found);
      return;
    }
    mem->Write<std::uint32_t>(out_addr_ptr, exp->guest_address);
    ReturnStatus(ctx, x_status_success);
    return;
  }

  XexModule* mod = ResolveModuleByHandle(ks, module_handle);
  if (mod != nullptr) {
    const XexExportEntry* exp =
        lookup_by_name ? mod->FindExportByName(export_name)
                       : mod->FindExportByOrdinal(static_cast<std::uint16_t>(ordinal_or_name));
    if (exp != nullptr && exp->guest_address != 0U) {
      mem->Write<std::uint32_t>(out_addr_ptr, exp->guest_address);
      ReturnStatus(ctx, x_status_success);
      return;
    }
  }

  mem->Write<std::uint32_t>(out_addr_ptr, 0U);
  ReturnStatus(ctx, x_status_entrypoint_not_found);
}

void XexCheckExecutablePrivilege(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t privilege = ArgU32(ctx, 0U);
  if (privilege >= 32U) {
    ReturnBool(ctx, false);
    return;
  }
  const XexModule* exe = ks.executable_module();
  if (exe != nullptr) {
    ReturnBool(ctx, (exe->headers().system_flags & (1U << privilege)) != 0U);
    return;
  }
  ReturnBool(ctx, false);
}

void XexGetModuleSection(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t module_handle = ArgU32(ctx, 0U);
  const std::uint32_t section_name_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_data_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t out_size_ptr = ArgGuestAddr(ctx, 3U);

  if (mem == nullptr || !mem->IsInitialized() || section_name_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::string target_name = ReadGuestString(*mem, section_name_ptr, 64U);
  XexModule* mod = ResolveModuleByHandle(ks, module_handle);
  if (mod == nullptr) {
    ReturnStatus(ctx, x_status_not_found);
    return;
  }

  for (const Xex2ResourceEntry& res : mod->headers().resources) {
    if (EqualsIgnoreCaseAscii(res.name, target_name)) {
      if (out_data_ptr != 0U) {
        mem->Write<std::uint32_t>(out_data_ptr, res.address);
      }
      if (out_size_ptr != 0U) {
        mem->Write<std::uint32_t>(out_size_ptr, res.size);
      }
      ReturnStatus(ctx, x_status_success);
      return;
    }
  }

  for (const PeSectionInfo& sec : mod->sections()) {
    if (EqualsIgnoreCaseAscii(sec.name, target_name)) {
      if (out_data_ptr != 0U) {
        mem->Write<std::uint32_t>(out_data_ptr, sec.guest_address);
      }
      if (out_size_ptr != 0U) {
        mem->Write<std::uint32_t>(out_size_ptr, sec.virtual_size);
      }
      ReturnStatus(ctx, x_status_success);
      return;
    }
  }

  ReturnStatus(ctx, x_status_not_found);
}

void XexPcToFileHeader(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t pc = ArgU32(ctx, 0U);
  const std::uint32_t out_header_ptr = ArgGuestAddr(ctx, 1U);

  std::uint32_t base = 0U;
  if (XexModule* mod = ks.module_manager().FindModuleContainingAddress(pc); mod != nullptr) {
    base = mod->base_address();
  }
  if (base == 0U && ks.executable_module() != nullptr &&
      ks.executable_module()->ContainsGuestAddress(pc)) {
    base = ks.executable_module()->base_address();
  }
  if (out_header_ptr != 0U && mem != nullptr && mem->IsInitialized()) {
    mem->Write<std::uint32_t>(out_header_ptr, base);
  }
  ReturnU32(ctx, base);
}

void ExGetXConfigSetting(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const auto category = static_cast<std::uint16_t>(ArgU32(ctx, 0U) & 0xFFFFU);
  const auto setting = static_cast<std::uint16_t>(ArgU32(ctx, 1U) & 0xFFFFU);
  const std::uint32_t buffer_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t buffer_size = ArgU32(ctx, 3U);
  const std::uint32_t required_size_ptr = ArgGuestAddr(ctx, 4U);

  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const auto state = GetXboxkrnlState(ks);
  std::vector<std::uint8_t> value;
  {
    std::scoped_lock lock(state->misc_mutex);
    const auto it = state->xconfig_settings.find(MakeXConfigKey(category, setting));
    if (it == state->xconfig_settings.end()) {
      ReturnStatus(ctx, x_status_invalid_parameter);
      return;
    }
    value = it->second;
  }

  const auto required_size = static_cast<std::uint16_t>(value.size());
  if (required_size_ptr != 0U) {
    mem->Write<std::uint16_t>(required_size_ptr, required_size);
  }

  if (buffer_size < value.size()) {
    ReturnStatus(ctx, x_status_buffer_too_small);
    return;
  }
  if (buffer_ptr != 0U && !value.empty()) {
    mem->CopyToGuest(buffer_ptr, value.data(), value.size());
  }
  ReturnStatus(ctx, x_status_success);
}

void ExSetXConfigSetting(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const auto category = static_cast<std::uint16_t>(ArgU32(ctx, 0U) & 0xFFFFU);
  const auto setting = static_cast<std::uint16_t>(ArgU32(ctx, 1U) & 0xFFFFU);
  const std::uint32_t buffer_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t buffer_size = ArgU32(ctx, 3U);

  if (mem == nullptr || !mem->IsInitialized() || buffer_ptr == 0U || buffer_size == 0U ||
      buffer_size > 256U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  std::vector<std::uint8_t> value(buffer_size);
  mem->CopyFromGuest(value.data(), buffer_ptr, buffer_size);

  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->misc_mutex);
  state->xconfig_settings[MakeXConfigKey(category, setting)] = std::move(value);
  ReturnStatus(ctx, x_status_success);
}

namespace {

[[nodiscard]] bool IsGuestTitleTerminateCallable(const KernelState& ks, const memory::Memory& mem,
                                                 std::uint32_t addr) noexcept {
  if (addr == 0U || (addr & 3U) != 0U) {
    return false;
  }
  if (ks.hle_dispatcher().IsThunkAddress(addr)) {
    return true;
  }
  if (!IsGuestRangeReadable(mem, addr, sizeof(std::uint32_t))) {
    return false;
  }
  if (mem.shadow_page_table().LoadAddress(addr).IsExecutable()) {
    return true;
  }
  if (ks.module_manager().FindModuleContainingAddress(addr) != nullptr) {
    return true;
  }
  if (const XexModule* exe = ks.executable_module();
      exe != nullptr && exe->ContainsGuestAddress(addr)) {
    return true;
  }
  return false;
}

}  // namespace

void InvokeTitleTerminateNotifications(KernelState& ks) {
  memory::Memory* mem = ks.memory();
  const auto state = GetXboxkrnlState(ks);

  std::vector<TitleTerminateNotificationEntry> callbacks;
  {
    std::scoped_lock lock(state->misc_mutex);
    if (state->title_terminate_invoked || state->title_terminate_notifs.empty()) {
      return;
    }
    state->title_terminate_invoked = true;
    callbacks = std::move(state->title_terminate_notifs);
    state->title_terminate_notifs.clear();
  }

  if (mem == nullptr || !mem->IsInitialized()) {
    return;
  }

  // Authentic Xbox 360 ExRegisterTitleTerminateNotification executes higher-priority
  // registrations first, preserving FIFO registration order on equal priorities.
  std::ranges::stable_sort(callbacks, [](const TitleTerminateNotificationEntry& a,
                                         const TitleTerminateNotificationEntry& b) noexcept {
    return a.priority > b.priority;
  });

  for (const auto& entry : callbacks) {
    if (entry.registration_ptr != 0U &&
        IsGuestRangeWritable(*mem, entry.registration_ptr,
                             sizeof(GuestExTitleTerminateRegistration))) {
      mem->Write<std::uint32_t>(
          entry.registration_ptr + offsetof(GuestExTitleTerminateRegistration, list_flink), 0U);
      mem->Write<std::uint32_t>(
          entry.registration_ptr + offsetof(GuestExTitleTerminateRegistration, list_blink), 0U);
    }
  }

  if (XThread* cur_thread = XThread::GetCurrentThread();
      cur_thread != nullptr && ks.a64_backend() != nullptr && ks.a64_backend()->IsInitialized()) {
    for (const auto& entry : callbacks) {
      if (IsGuestTitleTerminateCallable(ks, *mem, entry.routine)) {
        (void)cur_thread->ExecuteGuestCallback(entry.routine, entry.registration_ptr);
      }
    }
    return;
  }

  if (ks.dpc_dispatcher().IsRunning() && ks.a64_backend() != nullptr &&
      ks.a64_backend()->IsInitialized() && !ks.IsShuttingDown()) {
    auto done = std::make_shared<std::promise<void>>();
    std::future<void> done_f = done->get_future();
    ks.QueueHostDpc([&ks, callbacks = std::move(callbacks), done]() {
      memory::Memory* m = ks.memory();
      XThread* dpc_thread = XThread::GetCurrentThread();
      if (m != nullptr && m->IsInitialized() && dpc_thread != nullptr && !ks.IsShuttingDown()) {
        for (const auto& entry : callbacks) {
          if (IsGuestTitleTerminateCallable(ks, *m, entry.routine)) {
            (void)dpc_thread->ExecuteGuestCallback(entry.routine, entry.registration_ptr);
          }
        }
      }
      done->set_value();
    });
    done_f.wait();
    return;
  }

  // Lightweight HLE thunk fallback when A64Backend is not initialized in unit tests.
  for (const auto& entry : callbacks) {
    if (ks.hle_dispatcher().IsThunkAddress(entry.routine) &&
        IsGuestRangeReadable(*mem, entry.routine, sizeof(std::uint32_t))) {
      const auto w0 = mem->Read<std::uint32_t>(entry.routine);
      if ((w0 & 0xFFFF0000U) == 0x38000000U) {
        const std::uint32_t hle_id = w0 & 0xFFFFU;
        cpu::ppc::PPCContext cb_ctx{};
        cb_ctx.r[3] = entry.registration_ptr;
        cb_ctx.virtual_membase = mem->virtual_membase();
        cb_ctx.physical_membase = mem->physical_ram_backing_rw();
        cb_ctx.dirty_table_base = mem->dirty_table_base();
        cb_ctx.kernel_state = &ks;
        cpu::ppc::PPCFPSCR::InitHost(cb_ctx.fpscr);
        ks.hle_dispatcher().DispatchExternCall(
            &cb_ctx, HleThunkDispatcher::hle_extern_id_base | static_cast<std::uint64_t>(hle_id));
      }
    }
  }
}

void ExRegisterTitleTerminateNotification(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t notif_ptr = ArgGuestAddr(ctx, 0U);
  const bool create = ArgU32(ctx, 1U) != 0U;
  if (notif_ptr != 0U) {
    std::uint32_t routine = 0U;
    std::uint32_t priority = 0U;
    if (create && mem != nullptr && mem->IsInitialized()) {
      if (IsGuestTitleTerminateCallable(ks, *mem, notif_ptr)) {
        routine = notif_ptr;
      } else if (IsGuestRangeReadable(*mem, notif_ptr, sizeof(GuestExTitleTerminateRegistration))) {
        GuestExTitleTerminateRegistration reg{};
        mem->CopyFromGuest(&reg, notif_ptr, sizeof(reg));
        routine = reg.notification_routine.Value();
        priority = reg.priority.Value();
      }
    }

    const auto state = GetXboxkrnlState(ks);
    std::scoped_lock lock(state->misc_mutex);
    if (create) {
      const auto it = std::ranges::find_if(state->title_terminate_notifs,
                                           [notif_ptr](const TitleTerminateNotificationEntry& e) {
                                             return e.registration_ptr == notif_ptr;
                                           });
      if (it != state->title_terminate_notifs.end()) {
        it->routine = routine;
        it->priority = priority;
      } else {
        state->title_terminate_notifs.push_back(TitleTerminateNotificationEntry{
            .registration_ptr = notif_ptr,
            .routine = routine,
            .priority = priority,
        });
      }
      if (mem != nullptr && mem->IsInitialized() &&
          !IsGuestTitleTerminateCallable(ks, *mem, notif_ptr) &&
          IsGuestRangeWritable(*mem, notif_ptr, sizeof(GuestExTitleTerminateRegistration))) {
        mem->Write<std::uint32_t>(
            notif_ptr + offsetof(GuestExTitleTerminateRegistration, list_flink), notif_ptr);
        mem->Write<std::uint32_t>(
            notif_ptr + offsetof(GuestExTitleTerminateRegistration, list_blink), notif_ptr);
      }
    } else {
      std::erase_if(state->title_terminate_notifs,
                    [notif_ptr](const TitleTerminateNotificationEntry& e) noexcept {
                      return e.registration_ptr == notif_ptr;
                    });
      if (mem != nullptr && mem->IsInitialized() &&
          !IsGuestTitleTerminateCallable(ks, *mem, notif_ptr) &&
          IsGuestRangeWritable(*mem, notif_ptr, sizeof(GuestExTitleTerminateRegistration))) {
        mem->Write<std::uint32_t>(
            notif_ptr + offsetof(GuestExTitleTerminateRegistration, list_flink), 0U);
        mem->Write<std::uint32_t>(
            notif_ptr + offsetof(GuestExTitleTerminateRegistration, list_blink), 0U);
      }
    }
  }
  ReturnU32(ctx, 0U);
}

void InvokeThreadNotifications(KernelState& ks, XThread& thread, bool create) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized() || ks.IsShuttingDown() ||
      ks.IsTitleTerminationRequested()) {
    return;
  }

  std::vector<ThreadNotificationEntry> callbacks;
  {
    const auto state = GetXboxkrnlState(ks);
    std::scoped_lock lock(state->misc_mutex);
    if (state->thread_notifs.empty()) {
      return;
    }
    callbacks = state->thread_notifs;
  }

  const std::uint64_t create_arg = create ? 1ULL : 0ULL;
  if (ks.a64_backend() != nullptr && ks.a64_backend()->IsInitialized()) {
    for (const auto& entry : callbacks) {
      if (ks.IsShuttingDown() || ks.IsTitleTerminationRequested()) {
        break;
      }
      if (IsGuestTitleTerminateCallable(ks, *mem, entry.routine)) {
        (void)thread.ExecuteGuestCallback(entry.routine, entry.registration_ptr, create_arg);
      }
    }
    return;
  }

  // Lightweight HLE thunk fallback when A64Backend is not initialized in unit tests.
  for (const auto& entry : callbacks) {
    if (ks.hle_dispatcher().IsThunkAddress(entry.routine) &&
        IsGuestRangeReadable(*mem, entry.routine, sizeof(std::uint32_t))) {
      const auto w0 = mem->Read<std::uint32_t>(entry.routine);
      if ((w0 & 0xFFFF0000U) == 0x38000000U) {
        const std::uint32_t hle_id = w0 & 0xFFFFU;
        cpu::ppc::PPCContext cb_ctx{};
        cb_ctx.r[3] = entry.registration_ptr;
        cb_ctx.r[4] = create_arg;
        cb_ctx.virtual_membase = mem->virtual_membase();
        cb_ctx.physical_membase = mem->physical_ram_backing_rw();
        cb_ctx.dirty_table_base = mem->dirty_table_base();
        cb_ctx.kernel_state = &ks;
        cpu::ppc::PPCFPSCR::InitHost(cb_ctx.fpscr);
        ks.hle_dispatcher().DispatchExternCall(
            &cb_ctx, HleThunkDispatcher::hle_extern_id_base | static_cast<std::uint64_t>(hle_id));
      }
    }
  }
}

void ExRegisterThreadNotification(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t notif_ptr = ArgGuestAddr(ctx, 0U);
  const bool create = ArgU32(ctx, 1U) != 0U;
  if (notif_ptr != 0U) {
    std::uint32_t routine = 0U;
    bool direct_callable = false;
    if (mem != nullptr && mem->IsInitialized()) {
      direct_callable = IsGuestTitleTerminateCallable(ks, *mem, notif_ptr);
      if (create) {
        if (direct_callable) {
          routine = notif_ptr;
        } else if (IsGuestRangeReadable(*mem, notif_ptr, sizeof(GuestExThreadNotification))) {
          GuestExThreadNotification reg{};
          mem->CopyFromGuest(&reg, notif_ptr, sizeof(reg));
          routine = reg.routine.Value();
        }
      }
    }

    const auto state = GetXboxkrnlState(ks);
    std::scoped_lock lock(state->misc_mutex);
    if (create) {
      const auto it = std::ranges::find_if(state->thread_notifs,
                                           [notif_ptr](const ThreadNotificationEntry& e) noexcept {
                                             return e.registration_ptr == notif_ptr;
                                           });
      if (it != state->thread_notifs.end()) {
        it->routine = routine;
      } else {
        state->thread_notifs.push_back(ThreadNotificationEntry{
            .registration_ptr = notif_ptr,
            .routine = routine,
        });
      }
      if (mem != nullptr && mem->IsInitialized() && !direct_callable &&
          IsGuestRangeWritable(*mem, notif_ptr, sizeof(GuestExThreadNotification))) {
        mem->Write<std::uint32_t>(notif_ptr + offsetof(GuestExThreadNotification, list_flink),
                                  notif_ptr);
        mem->Write<std::uint32_t>(notif_ptr + offsetof(GuestExThreadNotification, list_blink),
                                  notif_ptr);
      }
    } else {
      std::erase_if(state->thread_notifs, [notif_ptr](const ThreadNotificationEntry& e) noexcept {
        return e.registration_ptr == notif_ptr;
      });
      if (mem != nullptr && mem->IsInitialized() && !direct_callable &&
          IsGuestRangeWritable(*mem, notif_ptr, sizeof(GuestExThreadNotification))) {
        mem->Write<std::uint32_t>(notif_ptr + offsetof(GuestExThreadNotification, list_flink), 0U);
        mem->Write<std::uint32_t>(notif_ptr + offsetof(GuestExThreadNotification, list_blink), 0U);
      }
    }
  }
  ReturnU32(ctx, 0U);
}

// ============================================================================
// Event Tracing (ETX / ETW Telemetry Producers — ordinals 0x0332/0x0334/0x0335)
// ============================================================================

void EtxProducerLogEvent(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnStatus(ctx, x_status_success);
}

void EtxProducerRegister(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  // EtxProducerRegister(provider_ptr, callback_ptr, ..., out_reg_handle_ptr [r8 / arg 5])
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 5U);
  if (out_handle_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized() &&
      IsGuestRangeWritable(*ks.memory(), out_handle_ptr, sizeof(std::uint32_t))) {
    const auto state = GetXboxkrnlState(ks);
    std::uint32_t handle = 0U;
    {
      std::scoped_lock lock(state->misc_mutex);
      handle = state->next_etx_reg_handle++;
      if (handle == 0U) {
        handle = state->next_etx_reg_handle++;
      }
    }
    ks.memory()->Write<std::uint32_t>(out_handle_ptr, handle);
  }
  ReturnStatus(ctx, x_status_success);
}

void EtxProducerUnregister(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnStatus(ctx, x_status_success);
}

void HalReturnToFirmware(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t routine = ArgU32(ctx, 0U);
  XELLO_LOG_INFO(base::LogCategory::kKernel, "Guest HalReturnToFirmware(routine={})", routine);
  InvokeTitleTerminateNotifications(ks);
  ks.RequestTitleTermination(routine);
  ReturnU32(ctx, 0U);
}

void HalSendSMCMessage(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t input_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t output_ptr = ArgGuestAddr(ctx, 1U);
  if (mem != nullptr && mem->IsInitialized() && input_ptr != 0U && output_ptr != 0U) {
    std::uint8_t cmd[16]{};
    std::uint8_t resp[16]{};
    mem->CopyFromGuest(cmd, input_ptr, sizeof(cmd));
    resp[0] = cmd[0];
    if (cmd[0] == 0x0AU) {
      // Query tray state: 0x60 = closed with disc.
      resp[1] = 0x60U;
    } else if (cmd[0] == 0x0FU) {
      // Query AV pack: 0x1F = HDMI.
      resp[1] = 0x1FU;
    }
    mem->CopyToGuest(output_ptr, resp, sizeof(resp));
  }
  ReturnU32(ctx, 0U);
}

void DbgPrint(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t fmt_ptr = ArgGuestAddr(ctx, 0U);
  if (mem != nullptr && mem->IsInitialized() && fmt_ptr != 0U) {
    std::string formatted = FormatGuestPrintf(*mem, ctx, fmt_ptr, /*first_vararg_index=*/1U);
    while (!formatted.empty() && (formatted.back() == '\n' || formatted.back() == '\r')) {
      formatted.pop_back();
    }
    XELLO_LOG_INFO(base::LogCategory::kKernel, "[Guest DbgPrint] {}", formatted);
  }
  ReturnStatus(ctx, x_status_success);
}

void DbgBreakPoint(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  XELLO_LOG_WARN(base::LogCategory::kKernel, "Guest DbgBreakPoint() triggered");
  ReturnU32(ctx, 0U);
}

void DbgBreakPointWithStatus(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t status = ArgU32(ctx, 0U);
  XELLO_LOG_WARN(base::LogCategory::kKernel, "Guest DbgBreakPointWithStatus(0x{:08X}) triggered",
                 status);
  ReturnU32(ctx, 0U);
}

void RtlImageXexHeaderField(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t header_base = ArgGuestAddr(ctx, 0U);
  const std::uint32_t field_key = ArgU32(ctx, 1U);

  // 1. Direct XEX2 header pointer in guest RAM (authentic Xbox 360 call pattern from
  //    X_LDR_DATA_TABLE_ENTRY::XexHeaderBase or XexLoadImageHeaders buffer).
  if (header_base != 0U && mem != nullptr && mem->IsInitialized()) {
    if (const std::optional<std::uint32_t> direct =
            ReadMappedXexHeaderField(*mem, header_base, field_key);
        direct.has_value()) {
      ReturnU32(ctx, *direct);
      return;
    }
  }

  // 2. Resolve module handle / LDR entry / image base (no fallback for unknown handles!).
  const XexModule* mod = ResolveModuleByHandle(ks, header_base);
  if (mod == nullptr) {
    ReturnU32(ctx, 0U);
    return;
  }

  if (mem != nullptr && mem->IsInitialized() && mod->xex_header_guest_addr() != 0U) {
    if (const std::optional<std::uint32_t> mapped =
            ReadMappedXexHeaderField(*mem, mod->xex_header_guest_addr(), field_key);
        mapped.has_value()) {
      ReturnU32(ctx, *mapped);
      return;
    }
  }

  // 3. Fallback when raw XEX2 header was not mapped into guest RAM: serve cached kernel-heap
  //    copies for known structs and inline values ONLY (never return raw file offsets as
  //    pointers!).
  const Xex2ParsedHeaders& hdrs = mod->headers();
  const auto key_enum = static_cast<Xex2OptHeaderKey>(field_key);

  if (key_enum == Xex2OptHeaderKey::kExecutionInfo && hdrs.execution_info.has_value() &&
      mem != nullptr && mem->IsInitialized()) {
    const auto state = GetXboxkrnlState(ks);
    std::uint32_t ptr = 0U;
    {
      std::scoped_lock lock(state->misc_mutex);
      std::uint32_t& cached = state->cached_xex_exec_info_ptrs[mod];
      if (cached == 0U) {
        cached = ks.AllocateKernelMemory(sizeof(Xex2RawExecutionInfo), 16U);
      }
      ptr = cached;
    }
    if (ptr != 0U) {
      Xex2RawExecutionInfo raw{};
      raw.media_id = hdrs.execution_info->media_id;
      raw.version = hdrs.execution_info->version.raw;
      raw.base_version = hdrs.execution_info->base_version.raw;
      raw.title_id = hdrs.execution_info->title_id;
      raw.platform = hdrs.execution_info->platform;
      raw.executable_type = hdrs.execution_info->executable_type;
      raw.disc_number = hdrs.execution_info->disc_number;
      raw.disc_count = hdrs.execution_info->disc_count;
      raw.savegame_id = hdrs.execution_info->savegame_id;
      mem->CopyToGuest(ptr, &raw, sizeof(raw));
    }
    ReturnU32(ctx, ptr);
    return;
  }

  if (key_enum == Xex2OptHeaderKey::kTlsInfo && hdrs.tls_info.has_value() && mem != nullptr &&
      mem->IsInitialized()) {
    const auto state = GetXboxkrnlState(ks);
    std::uint32_t ptr = 0U;
    {
      std::scoped_lock lock(state->misc_mutex);
      std::uint32_t& cached = state->cached_xex_tls_info_ptrs[mod];
      if (cached == 0U) {
        cached = ks.AllocateKernelMemory(sizeof(Xex2RawTlsInfo), 16U);
      }
      ptr = cached;
    }
    if (ptr != 0U) {
      Xex2RawTlsInfo raw{};
      raw.slot_count = hdrs.tls_info->slot_count;
      raw.raw_data_address = hdrs.tls_info->raw_data_address;
      raw.data_size = hdrs.tls_info->data_size;
      raw.raw_data_size = hdrs.tls_info->raw_data_size;
      mem->CopyToGuest(ptr, &raw, sizeof(raw));
    }
    ReturnU32(ctx, ptr);
    return;
  }

  for (const Xex2OptHeader& opt : hdrs.opt_headers) {
    if (opt.key == field_key) {
      if ((field_key & 0xFFU) == 0U) {
        ReturnU32(ctx, opt.value);
      } else {
        ReturnU32(ctx, 0U);
      }
      return;
    }
  }
  ReturnU32(ctx, 0U);
}

void XexLoadImageHeaders(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  vfs::VirtualFileSystem* vfs = ks.vfs();
  const std::uint32_t path_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_size = ArgU32(ctx, 2U);

  constexpr std::uint32_t k_max_xex_header_read = 16U * 1024U * 1024U;
  if (mem == nullptr || !mem->IsInitialized() || vfs == nullptr || path_ptr == 0U ||
      out_ptr == 0U || out_size == 0U || out_size > k_max_xex_header_read ||
      !IsGuestRangeMapped(*mem, out_ptr, out_size)) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  const std::string path = vfs::VirtualFileSystem::NormalizePath(ReadGuestString(*mem, path_ptr));
  vfs::VfsEntry* entry = vfs->ResolvePath(path);
  if (entry == nullptr || entry->is_directory()) {
    ReturnStatus(ctx, x_status_no_such_file);
    return;
  }
  std::unique_ptr<vfs::VfsFile> file;
  if (entry->Open(vfs::VfsFileAccess::kReadOnly, &file) != vfs::VfsStatus::kSuccess || !file) {
    ReturnStatus(ctx, x_status_unsuccessful);
    return;
  }
  constexpr std::uint32_t k_chunk_bytes = 64U * 1024U;
  std::array<std::byte, k_chunk_bytes> chunk{};
  std::uint32_t total_copied = 0U;
  while (total_copied < out_size) {
    const std::uint32_t step = std::min(k_chunk_bytes, out_size - total_copied);
    std::size_t read_bytes = 0U;
    const vfs::VfsStatus st =
        file->ReadSync(std::span<std::byte>(chunk.data(), step), total_copied, &read_bytes);
    if (st != vfs::VfsStatus::kSuccess) {
      ReturnStatus(ctx, x_status_unsuccessful);
      return;
    }
    if (read_bytes == 0U) {
      break;
    }
    mem->CopyToGuest(out_ptr + total_copied, chunk.data(), read_bytes);
    total_copied += static_cast<std::uint32_t>(read_bytes);
    if (read_bytes < step) {
      break;
    }
  }
  ReturnStatus(ctx, x_status_success);
}

// ============================================================================
// Xbox Live Vision USB Camera (XUsbcam* — Ordinals 0x021A..0x0223)
// ============================================================================

namespace {
inline constexpr std::uint32_t k_xusbcam_error_device_not_connected = 0x0000048FU;
inline constexpr std::uint32_t k_xusbcam_state_not_connected = 0U;
}  // namespace

void XUsbcamSetCaptureMode(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, k_xusbcam_error_device_not_connected);
}

void XUsbcamGetConfig(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, k_xusbcam_error_device_not_connected);
}

void XUsbcamSetConfig(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, k_xusbcam_error_device_not_connected);
}

void XUsbcamGetState(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, k_xusbcam_state_not_connected);
}

void XUsbcamReadFrame(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, k_xusbcam_error_device_not_connected);
}

void XUsbcamSnapshot(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, k_xusbcam_error_device_not_connected);
}

void XUsbcamSetView(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, k_xusbcam_error_device_not_connected);
}

void XUsbcamGetView(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, k_xusbcam_error_device_not_connected);
}

void XUsbcamCreate(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 2U);
  if (mem != nullptr && mem->IsInitialized() && out_handle_ptr != 0U &&
      IsGuestRangeWritable(*mem, out_handle_ptr, sizeof(std::uint32_t))) {
    mem->Write<std::uint32_t>(out_handle_ptr, 0U);
  }
  ReturnU32(ctx, k_xusbcam_error_device_not_connected);
}

void XUsbcamDestroy(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, 0U);
}

}  // namespace xello::kernel::xboxkrnl
