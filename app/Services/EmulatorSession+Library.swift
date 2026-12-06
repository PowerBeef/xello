// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import AppKit
import Foundation
import UniformTypeIdentifiers
import XelloBridge

extension EmulatorSession {
  // MARK: - Live Settings Mutators ([P0-BRG-02]: Session-Scoped Mid-Game Tweaks)

  func updateUpscalerMode(_ mode: UpscalerMode) {
    let isRuntime = sessionState.isActive
    if isRuntime {
      runtimeOverrides.upscalerMode = mode
    } else {
      preferences.upscalerMode = mode
      runtimeOverrides.upscalerMode = nil
    }
    _ = engineBox?.withHandle { $0.setUpscalerMode(mode, isRuntimeOverride: isRuntime) }
    refreshTelemetry()
  }

  func updateFrameInterpolation(_ enabled: Bool) {
    let isRuntime = sessionState.isActive
    if isRuntime {
      runtimeOverrides.frameInterpolationEnabled = enabled
    } else {
      preferences.frameInterpolationEnabled = enabled
      runtimeOverrides.frameInterpolationEnabled = nil
    }
    _ = engineBox?.withHandle { $0.setFrameInterpolation(enabled, isRuntimeOverride: isRuntime) }
    refreshTelemetry()
  }

  func updateHdrEdr(_ enabled: Bool) {
    let isRuntime = sessionState.isActive
    if isRuntime {
      runtimeOverrides.hdrEdrEnabled = enabled
    } else {
      preferences.hdrEdrEnabled = enabled
      runtimeOverrides.hdrEdrEnabled = nil
    }
    _ = engineBox?.withHandle { $0.setHdrEdr(enabled, isRuntimeOverride: isRuntime) }
    refreshTelemetry()
  }

  func updateTargetFps(_ option: TargetFpsOption) {
    let isRuntime = sessionState.isActive
    if isRuntime {
      runtimeOverrides.targetFps = option
    } else {
      preferences.targetFps = option
      runtimeOverrides.targetFps = nil
    }
    _ = engineBox?.withHandle { $0.setTargetFps(option.rawValue, isRuntimeOverride: isRuntime) }
    refreshTelemetry()
  }

  func updateEdramMode(_ mode: EdramMode) {
    let isRuntime = sessionState.isActive
    if isRuntime {
      runtimeOverrides.edramMode = mode
    } else {
      preferences.edramMode = mode
      runtimeOverrides.edramMode = nil
    }
    _ = engineBox?.withHandle { $0.setEdramMode(mode, isRuntimeOverride: isRuntime) }
    refreshTelemetry()
  }

  func updateReadbackMode(_ mode: ReadbackMode) {
    let isRuntime = sessionState.isActive
    if isRuntime {
      runtimeOverrides.readbackMode = mode
    } else {
      preferences.readbackMode = mode
      runtimeOverrides.readbackMode = nil
    }
    _ = engineBox?.withHandle { $0.setReadbackMode(mode, isRuntimeOverride: isRuntime) }
    refreshTelemetry()
  }

  func updateLicenseMask(_ option: LicenseMaskOption) {
    let isRuntime = sessionState.isActive
    if isRuntime {
      runtimeOverrides.licenseMask = option
    } else {
      preferences.licenseMask = option
      runtimeOverrides.licenseMask = nil
    }
    _ = engineBox?.withHandle { $0.setLicenseMask(option.rawValue, isRuntimeOverride: isRuntime) }
    refreshTelemetry()
  }

  func updateNetworkMode(_ mode: NetworkModeOption) {
    let isRuntime = sessionState.isActive
    if isRuntime {
      runtimeOverrides.networkMode = mode
    } else {
      preferences.networkMode = mode
      runtimeOverrides.networkMode = nil
    }
    _ = engineBox?.withHandle { $0.setNetworkMode(mode, isRuntimeOverride: isRuntime) }
    refreshTelemetry()
  }

  @concurrent
  nonisolated static func discoverExecutables(
    at containerPath: String
  ) async -> [PackageExecutableEntry] {
    XelloEngineHandle.inspectPackageExecutables(at: containerPath)
  }

  @concurrent
  nonisolated static func inspectPackageMetadata(
    at path: String,
    userProfilesDir: String?,
    bundledProfilesDir: String?
  ) async -> GamePackageMetadata? {
    XelloEngineHandle.inspectGamePackage(
      path: path,
      userProfilesDir: userProfilesDir,
      bundledProfilesDir: bundledProfilesDir
    )
  }

  func updateResolutionScale(_ scale: ResolutionScaleOption) {
    let isRuntime = sessionState.isActive
    if isRuntime {
      runtimeOverrides.resolutionScale = scale
    } else {
      preferences.resolutionScale = scale
      runtimeOverrides.resolutionScale = nil
    }
    _ = engineBox?.withHandle { $0.setResolutionScale(scale, isRuntimeOverride: isRuntime) }
    refreshTelemetry()
  }

  func updateAudioForceStereo(_ forceStereo: Bool) {
    let isRuntime = sessionState.isActive
    if isRuntime {
      runtimeOverrides.audioForceStereo = forceStereo
    } else {
      preferences.audioForceStereo = forceStereo
      runtimeOverrides.audioForceStereo = nil
    }
    _ = engineBox?.withHandle { $0.setAudioForceStereo(forceStereo, isRuntimeOverride: isRuntime) }
    refreshTelemetry()
  }

  func updateAudioMuted(_ muted: Bool) {
    let isRuntime = sessionState.isActive
    if isRuntime {
      runtimeOverrides.audioMuted = muted
    } else {
      preferences.audioMuted = muted
      runtimeOverrides.audioMuted = nil
    }
    _ = engineBox?.withHandle { $0.setAudioMuted(muted, isRuntimeOverride: isRuntime) }
    refreshTelemetry()
  }

  func updateRumbleEnabled(_ enabled: Bool) {
    let isRuntime = sessionState.isActive
    if isRuntime {
      runtimeOverrides.rumbleEnabled = enabled
    } else {
      preferences.rumbleEnabled = enabled
      runtimeOverrides.rumbleEnabled = nil
    }
    _ = engineBox?.withHandle { $0.setRumbleEnabled(enabled, isRuntimeOverride: isRuntime) }
    refreshTelemetry()
  }

  func updateLeftDeadzonePercent(_ percent: Int) {
    let clamped = AppPreferences.clampDeadzonePercent(percent)
    let isRuntime = sessionState.isActive
    if isRuntime {
      runtimeOverrides.leftDeadzonePercent = clamped
    } else {
      preferences.leftDeadzonePercent = clamped
      runtimeOverrides.leftDeadzonePercent = nil
    }
    let raw = AppPreferences.stickRawThreshold(forPercent: clamped)
    _ = engineBox?.withHandle { $0.setLeftDeadzone(raw, isRuntimeOverride: isRuntime) }
    refreshTelemetry()
  }

  func updateRightDeadzonePercent(_ percent: Int) {
    let clamped = AppPreferences.clampDeadzonePercent(percent)
    let isRuntime = sessionState.isActive
    if isRuntime {
      runtimeOverrides.rightDeadzonePercent = clamped
    } else {
      preferences.rightDeadzonePercent = clamped
      runtimeOverrides.rightDeadzonePercent = nil
    }
    let raw = AppPreferences.stickRawThreshold(forPercent: clamped)
    _ = engineBox?.withHandle { $0.setRightDeadzone(raw, isRuntimeOverride: isRuntime) }
    refreshTelemetry()
  }

  func updateTriggerThresholdPercent(_ percent: Int) {
    let clamped = AppPreferences.clampDeadzonePercent(percent)
    let isRuntime = sessionState.isActive
    if isRuntime {
      runtimeOverrides.triggerThresholdPercent = clamped
    } else {
      preferences.triggerThresholdPercent = clamped
      runtimeOverrides.triggerThresholdPercent = nil
    }
    let raw = AppPreferences.triggerRawThreshold(forPercent: clamped)
    _ = engineBox?.withHandle { $0.setTriggerThreshold(raw, isRuntimeOverride: isRuntime) }
    refreshTelemetry()
  }

  func updateAotCacheEnabled(_ enabled: Bool) {
    let isRuntime = sessionState.isActive
    if isRuntime {
      runtimeOverrides.aotCacheEnabled = enabled
    } else {
      preferences.aotCacheEnabled = enabled
      runtimeOverrides.aotCacheEnabled = nil
    }
    _ = engineBox?.withHandle { $0.setAotCacheEnabled(enabled, isRuntimeOverride: isRuntime) }
    refreshTelemetry()
  }

  func updateShaderCacheEnabled(_ enabled: Bool) {
    let isRuntime = sessionState.isActive
    if isRuntime {
      runtimeOverrides.shaderCacheEnabled = enabled
    } else {
      preferences.shaderCacheEnabled = enabled
      runtimeOverrides.shaderCacheEnabled = nil
    }
    _ = engineBox?.withHandle { $0.setShaderCacheEnabled(enabled, isRuntimeOverride: isRuntime) }
    refreshTelemetry()
  }

  func openGuideButtonSettings() {
    guideSettingsFeedback = nil
    guard let result = engineBox?.withHandle({ $0.openGuideButtonSettings() }) else {
      guideSettingsFeedback = "Xello engine is not ready. Try again after launch."
      return
    }
    switch result {
    case .success:
      guideSettingsFeedback = nil
    case .failure(let error):
      guideSettingsFeedback = error.localizedDescription
    }
    refreshTelemetry()
  }

  /// Offloads AOT/shader cache draining & disk deletion off @MainActor (CRIT-1).
  func clearCaches(aot: Bool, shaders: Bool) {
    guard let box = engineBox else {
      cacheStatusMessage = "Unable to clear selected caches while engine is unavailable."
      return
    }
    if !aot && !shaders {
      return
    }
    cacheStatusMessage = "Clearing selected caches…"
    clearCacheTask?.cancel()
    clearCacheTask = Task { [weak self] in
      let cleared = await box.runLifecycle { $0.clearCaches(aot: aot, shaders: shaders) } ?? false
      guard !Task.isCancelled, let self else { return }
      self.clearCacheTask = nil
      if cleared {
        if aot && shaders {
          self.cacheStatusMessage = "Cleared Tier-2 AOT and Metal 4.1 shader caches."
        } else if aot {
          self.cacheStatusMessage = "Cleared Tier-2 AOT (.xlaot) cache."
        } else if shaders {
          self.cacheStatusMessage = "Cleared Metal 4.1 shader archive cache."
        }
      } else {
        self.cacheStatusMessage = "Unable to clear selected caches while engine is busy."
      }
      self.refreshTelemetry()
      self.refreshCacheFootprintAsync()
    }
  }

  // MARK: - Library Management & Read-Only File Panels

  func presentAddFolderPanel() {
    let panel = NSOpenPanel()
    panel.title = "Add Read-Only Xbox 360 Games Folder"
    panel.message =
      "Xello mounts game folders strictly read-only and never modifies files inside them."
    panel.prompt = "Add Folder"
    panel.canChooseDirectories = true
    panel.canChooseFiles = false
    panel.allowsMultipleSelection = true

    guard panel.runModal() == .OK else { return }
    for url in panel.urls {
      addLibraryFolder(url.standardizedFileURL.path)
    }
  }

  func presentOpenGamePanel() {
    let panel = NSOpenPanel()
    panel.title = "Open Xbox 360 Title"
    panel.message = "Choose an .iso, .zar, .xex, STFS/GOD file, or extracted title folder."
    panel.prompt = "Open"
    panel.canChooseFiles = true
    panel.canChooseDirectories = true
    panel.allowsMultipleSelection = false
    var allowedTypes: [UTType] = [.folder, .data]
    if let isoType = UTType(filenameExtension: "iso") { allowedTypes.append(isoType) }
    if let zarType = UTType(filenameExtension: "zar") { allowedTypes.append(zarType) }
    if let xexType = UTType(filenameExtension: "xex") { allowedTypes.append(xexType) }
    panel.allowedContentTypes = allowedTypes

    guard panel.runModal() == .OK, let selectedURL = panel.url else { return }
    launchPackage(at: selectedURL.standardizedFileURL.path)
  }

  func addLibraryFolder(_ path: String) {
    let normalized = URL(fileURLWithPath: path).standardizedFileURL.path
    guard !preferences.libraryFolderPaths.contains(normalized) else {
      rescanLibrary()
      return
    }
    preferences.libraryFolderPaths.append(normalized)
    rescanLibrary()
  }

  func removeLibraryFolder(_ path: String) {
    preferences.libraryFolderPaths.removeAll { $0 == path }
    if case .folder(let activePath) = selectedCollection, activePath == path {
      selectedCollection = .allGames
    }
    rescanLibrary()
  }

  func rescanLibrary() {
    scanTask?.cancel()
    let folders = preferences.libraryFolderPaths
    guard !folders.isEmpty else {
      games = []
      scanErrors = []
      isScanningLibrary = false
      selectedGameID = nil
      return
    }

    isScanningLibrary = true
    let bundled = bundledProfilesDir
    let userDir = userProfilesDir
    let recentDates = preferences.recentlyPlayedDates
    let localScanner = scanner

    scanTask = Task { [weak self] in
      let result = await localScanner.scanFolders(
        folders,
        bundledProfilesDir: bundled,
        userProfilesDir: userDir,
        lastPlayedDates: recentDates
      )
      guard !Task.isCancelled, let self else { return }
      self.games = result.games
      self.scanErrors = result.errors
      self.isScanningLibrary = false
      if let selected = self.selectedGameID, !result.games.contains(where: { $0.id == selected }) {
        self.selectedGameID = result.games.first?.id
      }
    }
  }

  func dismissScanError(_ error: LibraryScanError) {
    scanErrors.removeAll { $0.id == error.id }
  }

  func handleOpenURL(_ url: URL) {
    guard url.isFileURL else { return }
    launchPackage(at: url.standardizedFileURL.path)
  }

  func handleCommandLineArguments(_ arguments: [String] = ProcessInfo.processInfo.arguments) {
    guard let openIndex = arguments.firstIndex(of: "--open"), openIndex + 1 < arguments.count
    else {
      return
    }
    let candidate = arguments[openIndex + 1]
    guard !candidate.isEmpty else { return }
    launchPackage(at: URL(fileURLWithPath: candidate).standardizedFileURL.path)
  }

  /// Inspects package metadata off `@MainActor` on direct opens (`Cmd+O`, URL, `--open`) where
  /// `initialTitleID` is absent so active title metadata populates cleanly while keeping BOTH
  /// bundled `profiles/` and user `Application Support/Xello/profiles/` layered (`[P1-APP-06]`).
  func inspectLaunchMetadataIfNeeded(
    path: String,
    initialTitleID: UInt32?,
    fallbackTitle: String?,
    expectedGeneration: UInt64
  ) async {
    guard initialTitleID == nil || initialTitleID == 0 else { return }
    let inspected = await Self.inspectPackageMetadata(
      at: path,
      userProfilesDir: userProfilesDir,
      bundledProfilesDir: bundledProfilesDir
    )
    guard !Task.isCancelled, sessionGeneration == expectedGeneration else { return }
    if let resolvedID = inspected?.titleID, resolvedID != 0 {
      activeTitleID = resolvedID
      activeTitleIDHex = String(format: "%08X", resolvedID)
    }
    if let titleName = inspected?.titleName, !titleName.isEmpty, fallbackTitle == nil {
      activeGameTitle = titleName
    }
  }

  /// Returns both bundled base profiles directory and user overlay directory so user overrides
  /// layer on top of bundled fixes without shadowing newly shipped bundled keys (`[P1-APP-06]`).
  nonisolated static func resolveLayeredProfileDirectories(
    bundledProfilesDir: String?,
    userProfilesDir: String
  ) -> (bundled: String?, userOverlay: String?) {
    let cleanBundled = bundledProfilesDir.flatMap { $0.isEmpty ? nil : $0 }
    let cleanUser = userProfilesDir.isEmpty ? nil : userProfilesDir
    return (cleanBundled, cleanUser)
  }

  // MARK: - Per-Title Load-Time Patch Overrides

  func loadTitlePatches(forTitleID titleID: UInt32) -> [TitlePatchInfo] {
    XelloEngineHandle.listTitlePatches(
      patchesDir: bundledPatchesDir,
      overridesDir: userPatchOverridesDir,
      titleID: titleID
    )
  }

  @discardableResult
  func setTitlePatchEnabled(titleID: UInt32, patchName: String, enabled: Bool) -> Bool {
    XelloEngineHandle.setTitlePatchEnabled(
      overridesDir: userPatchOverridesDir,
      titleID: titleID,
      patchName: patchName,
      enabled: enabled
    )
  }

  @discardableResult
  func resetTitlePatchOverrides(forTitleID titleID: UInt32) -> Bool {
    XelloEngineHandle.resetTitlePatchOverrides(
      overridesDir: userPatchOverridesDir,
      titleID: titleID
    )
  }
}

nonisolated extension XelloEngineHandle {
  static func listTitlePatches(
    patchesDir: String?,
    overridesDir: String?,
    titleID: UInt32,
    maxItems: Int = 128
  ) -> [TitlePatchInfo] {
    guard let patchesDir, !patchesDir.isEmpty, titleID != 0, maxItems > 0 else {
      return []
    }
    var rawItems = [XelloTitlePatchInfo](repeating: XelloTitlePatchInfo(), count: maxItems)
    var count: UInt32 = 0
    let status: Int32 = patchesDir.withCString { patchesPtr in
      Self.withOptionalCString(overridesDir) { overridesPtr in
        rawItems.withUnsafeMutableBufferPointer { bufPtr in
          guard let base = bufPtr.baseAddress else { return -1 }
          return xello_patches_list_for_title(
            patchesPtr,
            overridesPtr,
            titleID,
            base,
            UInt32(bufPtr.count),
            &count
          )
        }
      }
    }
    guard status == 0, count > 0 else { return [] }
    let validCount = min(Int(count), rawItems.count)
    return (0..<validCount).map { idx in
      let item = rawItems[idx]
      return TitlePatchInfo(
        name: Self.extractCString(from: item.name),
        desc: Self.extractCString(from: item.desc),
        author: Self.extractCString(from: item.author),
        sourceFile: Self.extractCString(from: item.source_file),
        entryCount: item.entry_count,
        defaultEnabled: item.default_enabled,
        isEnabled: item.is_enabled,
        hasUserOverride: item.has_user_override
      )
    }
  }

  @discardableResult
  static func setTitlePatchEnabled(
    overridesDir: String,
    titleID: UInt32,
    patchName: String,
    enabled: Bool
  ) -> Bool {
    guard !overridesDir.isEmpty, titleID != 0, !patchName.isEmpty else { return false }
    let status = overridesDir.withCString { dirPtr in
      patchName.withCString { namePtr in
        xello_patches_set_enabled(dirPtr, titleID, namePtr, enabled)
      }
    }
    return status == 0
  }

  @discardableResult
  static func resetTitlePatchOverrides(overridesDir: String, titleID: UInt32) -> Bool {
    guard !overridesDir.isEmpty, titleID != 0 else { return false }
    return overridesDir.withCString { dirPtr in
      xello_patches_reset_overrides(dirPtr, titleID) == 0
    }
  }
}
