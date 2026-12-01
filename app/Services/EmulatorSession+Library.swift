// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import AppKit
import Foundation
import UniformTypeIdentifiers

extension EmulatorSession {
  // MARK: - Live Settings Mutators

  func updateUpscalerMode(_ mode: UpscalerMode) {
    preferences.upscalerMode = mode
    _ = engine?.setUpscalerMode(mode)
    refreshTelemetry()
  }

  func updateFrameInterpolation(_ enabled: Bool) {
    preferences.frameInterpolationEnabled = enabled
    _ = engine?.setFrameInterpolation(enabled)
    refreshTelemetry()
  }

  func updateHdrEdr(_ enabled: Bool) {
    preferences.hdrEdrEnabled = enabled
    _ = engine?.setHdrEdr(enabled)
    refreshTelemetry()
  }

  func updateTargetFps(_ option: TargetFpsOption) {
    preferences.targetFps = option
    _ = engine?.setTargetFps(option.rawValue)
    refreshTelemetry()
  }

  func updateEdramMode(_ mode: EdramMode) {
    preferences.edramMode = mode
    _ = engine?.setEdramMode(mode)
    refreshTelemetry()
  }

  func updateReadbackMode(_ mode: ReadbackMode) {
    preferences.readbackMode = mode
    _ = engine?.setReadbackMode(mode)
    refreshTelemetry()
  }

  func updateLicenseMask(_ option: LicenseMaskOption) {
    preferences.licenseMask = option
    _ = engine?.setLicenseMask(option.rawValue)
    refreshTelemetry()
  }

  @concurrent
  nonisolated static func discoverExecutables(
    at containerPath: String
  ) async -> [PackageExecutableEntry] {
    XelloEngineHandle.inspectPackageExecutables(at: containerPath)
  }

  func updateResolutionScale(_ scale: ResolutionScaleOption) {
    preferences.resolutionScale = scale
  }

  func updateAudioForceStereo(_ forceStereo: Bool) {
    preferences.audioForceStereo = forceStereo
    _ = engine?.setAudioForceStereo(forceStereo)
    refreshTelemetry()
  }

  func updateAudioMuted(_ muted: Bool) {
    preferences.audioMuted = muted
    _ = engine?.setAudioMuted(muted)
    refreshTelemetry()
  }

  func updateRumbleEnabled(_ enabled: Bool) {
    preferences.rumbleEnabled = enabled
  }

  func openGuideButtonSettings() {
    guideSettingsFeedback = nil
    guard let result = engine?.openGuideButtonSettings() else {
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

  func clearCaches(aot: Bool, shaders: Bool) {
    let cleared = engine?.clearCaches(aot: aot, shaders: shaders) ?? false
    if cleared {
      if aot && shaders {
        cacheStatusMessage = "Cleared Tier-2 AOT and Metal 4.1 shader caches."
      } else if aot {
        cacheStatusMessage = "Cleared Tier-2 AOT (.xlaot) cache."
      } else if shaders {
        cacheStatusMessage = "Cleared Metal 4.1 shader archive cache."
      }
    } else {
      cacheStatusMessage = "Unable to clear selected caches while engine is busy."
    }
    refreshTelemetry()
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

  func resolveEffectiveProfilesDirectory(forTitleID titleID: UInt32?) -> String? {
    if let titleID, titleID != 0 {
      let hex = String(format: "%08X", titleID)
      let userCandidate = URL(fileURLWithPath: userProfilesDir)
        .appendingPathComponent("\(hex).toml")
        .path
      if FileManager.default.fileExists(atPath: userCandidate) {
        return userProfilesDir
      }
    }
    return bundledProfilesDir ?? userProfilesDir
  }
}
