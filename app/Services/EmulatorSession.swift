// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation
import Observation
import QuartzCore

/// Central @MainActor observable coordinator owning the ~Copyable XelloEngineHandle,
/// library state, live telemetry polling, and strict Operate vs. Experience transitions.
@Observable
final class EmulatorSession {
  // MARK: - Non-Observed Native Engine Ownership
  @ObservationIgnored var engine: XelloEngineHandle?
  @ObservationIgnored let callbackBridge = EngineCallbackBridge()
  @ObservationIgnored let scanner = GameLibraryScanner()
  @ObservationIgnored var telemetryTask: Task<Void, Never>?
  @ObservationIgnored var scanTask: Task<Void, Never>?
  @ObservationIgnored var frameTimesRing: InlineArray<120, Double> = InlineArray(repeating: 0.0)
  @ObservationIgnored var validFrameTimeCount = 0

  let preferences: AppPreferences
  let hardwareCapabilities: HardwareCapabilities?
  let hardwareFloorError: HardwareFloorError?
  let bundledProfilesDir: String?
  let bundledPatchesDir: String?
  let userProfilesDir: String

  // MARK: - Emulation Session & Strict Overlay Mount State
  var sessionState: SessionState = .idle
  var activeGameTitle = ""
  var activeTitleIDHex = "00000000"
  var activePackagePath: String?
  var activeXexRelativePath: String?
  var pausedAtDate: Date?

  /// Strictly true ONLY when emulation is paused; false in idle and active unpaused gameplay.
  var isPausedOverlayMounted = false

  /// Hidden and completely unmounted by default per docs/DESIGN.md.
  var isPerfHudMounted = false

  // MARK: - Navigation & Chrome State (Operate Mode)
  var selectedCollection: LibraryCollection = .allGames
  var selectedGameID: String?
  var searchQuery = ""
  var isInspectorPresented = false
  var isDiagnosticsPresented = false
  var errorBannerMessage: String?
  var guideSettingsFeedback: String?
  var cacheStatusMessage: String?

  // MARK: - Library State
  var games: [LibraryGameItem] = []
  var scanErrors: [LibraryScanError] = []
  var isScanningLibrary = false

  // MARK: - Live Telemetry Snapshots (Zero-Allocation 4-Player InlineArray)
  var runtimeSnapshot = RuntimeTelemetrySnapshot()
  var performanceTelemetry = PerformanceTelemetrySnapshot()
  var audioTelemetry = AudioTelemetrySnapshot()
  var inputTelemetry = InputTelemetrySnapshot()
  var controllerSlots: InlineArray<4, ControllerSlotInfo> = [
    ControllerSlotInfo.empty(slot: 0),
    ControllerSlotInfo.empty(slot: 1),
    ControllerSlotInfo.empty(slot: 2),
    ControllerSlotInfo.empty(slot: 3),
  ]
  var guideButtonAction: GuideButtonActionState = .unknown
  var frameTimingSummary = FrameTimingSummary()
  var aotCacheBytesOnDisk: UInt64 = 0
  var shaderCacheBytesOnDisk: UInt64 = 0

  // MARK: - Derived State

  var hasActiveSession: Bool {
    sessionState.isActiveSession
  }

  var isInExperienceMode: Bool {
    hasActiveSession
  }

  var isHardwareSupported: Bool {
    hardwareCapabilities != nil && hardwareFloorError == nil
  }

  var selectedGame: LibraryGameItem? {
    guard let selectedGameID else { return nil }
    return games.first { $0.id == selectedGameID }
  }

  var filteredGames: [LibraryGameItem] {
    let base: [LibraryGameItem]
    switch selectedCollection {
    case .allGames:
      base = games
    case .recentlyPlayed:
      base =
        games
        .filter { $0.lastPlayedDate != nil }
        .sorted { ($0.lastPlayedDate ?? .distantPast) > ($1.lastPlayedDate ?? .distantPast) }
    case .multiDisc:
      base = games.filter(\.isMultiDisc)
    case .customOverrides:
      base = games.filter(\.hasUserOverride)
    case .folder(let path):
      base = games.filter { $0.sourceFolderPath == path }
    }

    let trimmed = searchQuery.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { return base }
    let lowered = trimmed.lowercased()
    return base.filter { game in
      game.titleName.lowercased().contains(lowered)
        || game.titleIDHex.lowercased().contains(lowered)
        || game.shortFormatTag.lowercased().contains(lowered)
    }
  }

  // MARK: - Lifecycle

  init(
    probeResult: Result<HardwareCapabilities, HardwareFloorError>,
    preferences: AppPreferences = AppPreferences(),
    bundledProfilesDir: String? = XelloStoragePaths.resolveBundledProfilesDirectory(),
    bundledPatchesDir: String? = XelloStoragePaths.resolveBundledPatchesDirectory(),
    userProfilesDir: String = XelloStoragePaths.userProfilesDirectory.path,
    autoStartTelemetry: Bool = true
  ) {
    self.preferences = preferences
    self.bundledProfilesDir = bundledProfilesDir
    self.bundledPatchesDir = bundledPatchesDir
    self.userProfilesDir = userProfilesDir

    switch probeResult {
    case .success(let caps):
      hardwareCapabilities = caps
      hardwareFloorError = nil
    case .failure(let err):
      hardwareCapabilities = nil
      hardwareFloorError = err
    }

    if isHardwareSupported {
      initializeEngine()
      if autoStartTelemetry {
        startTelemetryPolling()
      }
      if !preferences.libraryFolderPaths.isEmpty {
        rescanLibrary()
      }
    }
  }

  deinit {
    telemetryTask?.cancel()
    scanTask?.cancel()
    callbackBridge.clearHandlers()
  }

  /// Explicit synchronous teardown safe for tests and clean app termination.
  func shutdown() {
    telemetryTask?.cancel()
    telemetryTask = nil
    scanTask?.cancel()
    scanTask = nil
    isPausedOverlayMounted = false
    isPerfHudMounted = false
    callbackBridge.clearHandlers()
    engine?.clearCallbacks()
    engine?.detachMetalLayer()
    engine?.stop()
    engine = nil
    sessionState = .idle
  }

  func initializeEngine() {
    guard let handle = XelloEngineHandle() else {
      errorBannerMessage = "Failed to initialize Xello C++23 emulation core."
      return
    }
    engine = consume handle

    callbackBridge.setHandlers(
      onGuideButton: { [weak self] _, pressed in
        guard pressed else { return }
        Task { @MainActor [weak self] in
          self?.handleGuideButtonPressed()
        }
      },
      onStateChange: { [weak self] newState in
        Task { @MainActor [weak self] in
          self?.applyEngineStateTransition(newState)
        }
      }
    )

    engine?.registerCallbacks(bridge: callbackBridge)
    applyPreferencesToEngine()
    refreshTelemetry()
  }

  func applyPreferencesToEngine() {
    engine?.setUpscalerMode(preferences.upscalerMode)
    engine?.setFrameInterpolation(preferences.frameInterpolationEnabled)
    engine?.setHdrEdr(preferences.hdrEdrEnabled)
    engine?.setTargetFps(preferences.targetFps.rawValue)
    engine?.setEdramMode(preferences.edramMode)
    engine?.setReadbackMode(preferences.readbackMode)
    engine?.setLicenseMask(preferences.licenseMask.rawValue)
    engine?.setAudioForceStereo(preferences.audioForceStereo)
    engine?.setAudioMuted(preferences.audioMuted)
  }

  // MARK: - Emulation Session Controls

  func launch(game: LibraryGameItem, xexRelativePath: String? = nil) {
    activeGameTitle = game.titleName
    activeTitleIDHex = game.titleIDHex
    preferences.recordPlay(key: game.titleIDHex)
    launchPackage(
      at: game.primaryPath,
      xexRelativePath: xexRelativePath,
      fallbackTitle: game.titleName
    )
  }

  func launchPackage(
    at path: String,
    xexRelativePath: String? = nil,
    fallbackTitle: String? = nil
  ) {
    guard isHardwareSupported else { return }
    if engine == nil {
      initializeEngine()
    }
    errorBannerMessage = nil
    activePackagePath = path
    activeXexRelativePath = xexRelativePath
    if let fallbackTitle, !fallbackTitle.isEmpty {
      activeGameTitle = fallbackTitle
    } else if activeGameTitle.isEmpty {
      activeGameTitle = URL(fileURLWithPath: path).deletingPathExtension().lastPathComponent
    }
    isPausedOverlayMounted = false
    pausedAtDate = nil

    let profilesDir = resolveEffectiveProfilesDirectory(forTitleID: nil)
    let started: Bool
    if let xexRelativePath, !xexRelativePath.isEmpty {
      started =
        engine?.launchExecutableAsync(
          containerPath: path,
          xexRelativePath: xexRelativePath,
          profilesDir: profilesDir,
          patchesDir: bundledPatchesDir
        ) ?? false
    } else {
      started =
        engine?.launchTitleAsync(
          path: path,
          profilesDir: profilesDir,
          patchesDir: bundledPatchesDir
        ) ?? false
    }
    if !started {
      let name = URL(fileURLWithPath: path).lastPathComponent
      errorBannerMessage =
        "Could not boot '\(name)' — verify the package exists and is readable."
      sessionState = .idle
      activePackagePath = nil
      activeXexRelativePath = nil
      return
    }
    sessionState = .loading
    refreshTelemetry()
  }

  func togglePauseResume() {
    guard hasActiveSession else { return }
    if sessionState == .paused || isPausedOverlayMounted {
      resume()
    } else {
      pause()
    }
  }

  func pause() {
    guard hasActiveSession else { return }
    if sessionState == .running {
      _ = engine?.pause()
    }
    sessionState = .paused
    pausedAtDate = Date()
    isPausedOverlayMounted = true
    refreshTelemetry()
  }

  func resume() {
    guard hasActiveSession else { return }
    isPausedOverlayMounted = false
    pausedAtDate = nil
    _ = engine?.resume()
    if let actualState = engine?.sessionState, actualState.isActiveSession {
      sessionState = actualState
    } else {
      sessionState = .running
    }
    refreshTelemetry()
  }

  func reset() {
    guard hasActiveSession else { return }
    isPausedOverlayMounted = false
    pausedAtDate = nil
    let resetOK = engine?.reset() ?? false
    if !resetOK, let activePackagePath {
      launchPackage(
        at: activePackagePath,
        xexRelativePath: activeXexRelativePath,
        fallbackTitle: activeGameTitle
      )
      return
    }
    refreshTelemetry()
  }

  func stop() {
    isPausedOverlayMounted = false
    isPerfHudMounted = false
    pausedAtDate = nil
    engine?.detachMetalLayer()
    _ = engine?.stop()
    sessionState = .idle
    activePackagePath = nil
    activeXexRelativePath = nil
    refreshTelemetry()
  }

  func togglePerfHud() {
    guard hasActiveSession else { return }
    isPerfHudMounted.toggle()
  }

  func handleGuideButtonPressed() {
    guard hasActiveSession else { return }
    togglePauseResume()
  }

  func applyEngineStateTransition(_ newState: SessionState) {
    sessionState = newState
    switch newState {
    case .paused:
      pausedAtDate = pausedAtDate ?? Date()
      isPausedOverlayMounted = true
    case .running, .loading, .stopping:
      isPausedOverlayMounted = false
      pausedAtDate = nil
    case .idle, .faulted:
      isPausedOverlayMounted = false
      isPerfHudMounted = false
      pausedAtDate = nil
    }
  }

  // MARK: - Metal Layer & Keyboard Input Bridge

  func attachMetalLayer(_ layer: CAMetalLayer) {
    _ = engine?.attachMetalLayer(layer)
  }

  func detachMetalLayer() {
    _ = engine?.detachMetalLayer()
  }

  func forwardKeyEvent(macKeyCode: UInt16, pressed: Bool) {
    // macOS virtual key code 0x35 (53) is Escape — toggles Quick Pause HUD in Experience mode.
    if macKeyCode == 0x35, pressed, hasActiveSession {
      togglePauseResume()
      return
    }
    _ = engine?.setKeyboardKey(macKeyCode: macKeyCode, pressed: pressed)
  }
}
