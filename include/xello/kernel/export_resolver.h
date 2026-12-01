// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/kernel/xex_module.h"
#include "xello/memory/memory.h"
#include "xello/vfs/virtual_file_system.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xello::kernel {

enum class ExportType : std::uint8_t {
  kFunction = 0U,
  kVariable = 1U,
};

enum class ExportOrigin : std::uint8_t {
  kHleStub = 0U,
  kHleImplemented = 1U,
  kGuestDll = 2U,
};

struct ExportEntry {
  std::string library_name;
  std::uint16_t ordinal = 0U;
  std::string name;
  ExportType type = ExportType::kFunction;
  ExportOrigin origin = ExportOrigin::kHleStub;
  std::uint32_t guest_address = 0U;
  std::uint32_t hle_id = 0U;
  bool implemented = false;
};

// Registry mapping (library_name, ordinal) -> ExportEntry across HLE OS modules
// (xboxkrnl.exe, xam.xex, xbdm.xex) and loaded guest DLL XEX2 modules.
class ExportResolver {
 public:
  ExportResolver() = default;

  // Populates clean-room Phase-1 metadata tables of standard xboxkrnl.exe, xam.xex,
  // and xbdm.xex core ordinal names and types for import telemetry and thunk linking.
  void RegisterDefaultPhase1Metadata();

  // Registers or updates a single export entry. Returns the assigned hle_id (if HLE) or 0.
  std::uint32_t RegisterExport(ExportEntry entry);

  // Registers all ordinal exports exposed by a loaded guest DLL XEX2 module.
  std::size_t RegisterModuleExports(const XexModule& module);

  // Clears all registered exports and resets the HLE ID counter.
  void Reset();

  [[nodiscard]] const ExportEntry* FindExport(std::string_view library_name,
                                              std::uint16_t ordinal) const;
  [[nodiscard]] const ExportEntry* FindExportByName(std::string_view library_name,
                                                    std::string_view name) const;
  [[nodiscard]] std::optional<ExportEntry> FindExportCopy(std::string_view library_name,
                                                          std::uint16_t ordinal) const;
  [[nodiscard]] std::optional<ExportEntry> FindExportByNameCopy(std::string_view library_name,
                                                                std::string_view name) const;

  [[nodiscard]] std::size_t ExportCount(std::string_view library_name = {}) const;
  [[nodiscard]] std::vector<std::string> KnownLibraries() const;

  [[nodiscard]] static std::string NormalizeLibraryName(std::string_view library_name);
  [[nodiscard]] static bool IsBuiltinHleLibrary(std::string_view library_name);

 private:
  struct LibraryTable {
    std::unordered_map<std::uint16_t, ExportEntry> by_ordinal;
  };

  mutable std::shared_mutex mutex_;
  std::unordered_map<std::string, LibraryTable> libraries_;
  std::uint32_t next_hle_id_ = 1U;
};

struct ImportResolutionReport {
  std::size_t total_imports = 0U;
  std::size_t resolved_hle = 0U;
  std::size_t resolved_guest_dll = 0U;
  std::size_t unresolved = 0U;
  std::vector<std::string> loaded_dependent_modules;
  std::vector<std::string> missing_libraries;
  std::vector<std::pair<std::string, std::uint16_t>> unresolved_ordinals;
};

// Coordinates primary title XEX2 loading, dependent guest DLL XEX2 loading, export registration,
// and guest RAM import thunk / IAT patching.
class ModuleManager {
 public:
  ModuleManager(xello::memory::Memory* memory, ExportResolver* resolver) noexcept;

  XexModule* LoadModuleFromBuffer(std::string_view name, std::span<const std::byte> data,
                                  const XexKeyRing& key_ring, XexLoadResult* out_result = nullptr);

  XexModule* LoadModuleFromVfs(std::string_view vfs_path, const xello::vfs::VirtualFileSystem& vfs,
                               const XexKeyRing& key_ring, XexLoadResult* out_result = nullptr);

  XexModule* LoadModuleFromHostFile(const std::filesystem::path& path, const XexKeyRing& key_ring,
                                    XexLoadResult* out_result = nullptr);

  [[nodiscard]] XexModule* FindModule(std::string_view name) const;
  [[nodiscard]] XexModule* FindModuleContainingAddress(std::uint32_t guest_addr) const;
  [[nodiscard]] std::vector<XexModule*> SnapshotModules() const;
  [[nodiscard]] const std::vector<std::unique_ptr<XexModule>>& modules() const noexcept {
    return modules_;
  }

  // Resolves all imports for `module`. If `vfs` is provided, automatically attempts to load
  // dependent user DLL XEX2s from `game:\<dll_name>` (case-insensitive) and recursively resolves
  // their imports with cycle protection.
  ImportResolutionReport ResolveImports(XexModule& module,
                                        const xello::vfs::VirtualFileSystem* vfs = nullptr,
                                        const XexKeyRing* key_ring = nullptr);

  void UnloadAll();

 private:
  void ResolveImportsInternal(XexModule& module, const xello::vfs::VirtualFileSystem* vfs,
                              const XexKeyRing* key_ring,
                              std::unordered_set<std::string>& resolving_set,
                              ImportResolutionReport* report);

  void PatchGuestImportSlot(const XexImportEntry& import_entry, const ExportEntry* resolved_export);

  xello::memory::Memory* memory_ = nullptr;
  ExportResolver* resolver_ = nullptr;
  mutable std::shared_mutex mutex_;
  std::vector<std::unique_ptr<XexModule>> modules_;
};

}  // namespace xello::kernel
