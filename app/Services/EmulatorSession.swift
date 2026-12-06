// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation
import Observation
import QuartzCore

/// Central @MainActor observable coordinator owning `EngineSessionBox`, library state,
/// live telemetry polling, and strict Operate vs. Experience transitions without blocking UI.
@Observable
final class EmulatorSession {
  // MARK: - Non-Observed Native Engine Ownership
  @ObservationIgnored var engineBox: EngineSessionBox?
  @ObservationIgnored let scanner = GameLibraryScanner()
  @ObservationIgnored var telemetryTask: Task<Void, Never>?
  @ObservationIgnored var scanTask: Task<Void, Never>?
  @ObservationIgnored var lifecycleTask: Task<Void, Never>?
  @ObservationIgnored var cacheFootprintTask: Task<Void, Never>?
  @ObservationIgnored var clearCacheTask: Task<Void, Never>?
  @ObservationIgnored var compatMatrixTask: Task<Void, Never>?
  @ObservationIgnored var sessionGeneration: UInt64 = 0
  @ObservationIgnored var autoStartTelemetryEnabled = true
  @ObservationIgnored var isPreparingLaunch = false
  @ObservationIgnored var isStoppingSession = false
  @ObservationIgnored var hasSurfacedFaultForCurrentSession = false
  @ObservationIgnored var isSettingsPresented = false
  @ObservationIgnored weak var activeMetalLayer: CAMetalLayer?
  @ObservationIgnored var frameTimesRing: InlineArray<120, Double> = InlineArray(repeating: 0.0)
  @ObservationIgnored var validFrameTimeCount = 0

  let preferences: AppPreferences
  let hardwareCapabilities: HardwareCapabilities?
  let hardwareFloorError: HardwareFloorError?
  let bundledProfilesDir: String?
  let bundledPatchesDir: String?
  let userProfilesDir: String
  let userPatchOverridesDir: String

  // MARK: - Emulation Session & Strict Overlay Mount State
  var sessionState: SessionState = .idle
  var activeGameTitle = ""
  var activeTitleIDHex = "00000000"
  var activePackagePath: String?
  var activeDiscPath: String?
  var activeXexRelativePath: String?
  var activeTitleID: UInt32 = 0
  var launchedGame: LibraryGameItem?
  var observedDiscSwapGeneration: UInt64 = 0
  var pausedAtDate: Date?
  var runtimeOverrides = SessionSettingOverrides()

  /// Strictly true ONLY when emulation is paused; false in idle and active unpaused gameplay.
  var isPausedOverlayMounted = false

  /// Hidden and completely unmounted by default per docs/DESIGN.md.
  var isPerfHudMounted = false

  /// Monotonic focus signals for deterministic keyboard focus recovery (HIGH-1, HIGH-8).
  var viewportFocusRequestNonce: UInt64 = 0
  var searchFocusRequestNonce: UInt64 = 0

  // MARK: - Navigation & Chrome State (Operate Mode)
  var selectedCollection: LibraryCollection = .allGames
  var selectedGameID: String?
  var selectedXexByGameID: [String: String] = [:]
  var searchQuery = ""
  var isInspectorPresented = false
  var isDiagnosticsPresented = false
  var errorBannerMessage: String?
  var guideSettingsFeedback: String?
  var rumbleTestFeedback: String?
  var cacheStatusMessage: String?

  // MARK: - Library & Compatibility Matrix State
  var games: [LibraryGameItem] = []
  var scanErrors: [LibraryScanError] = []
  var isScanningLibrary = false
  var compatibilityMatrix = CompatibilityMatrixSnapshot.empty

  // MARK: - Live Telemetry Snapshots (Zero-Allocation 4-Player InlineArray)
  var runtimeSnapshot = RuntimeTelemetrySnapshot()
  var performanceTelemetry = PerformanceTelemetrySnapshot()
  var audioTelemetry = AudioTelemetrySnapshot()
  var inputTelemetry = InputTelemetrySnapshot()
  var networkTelemetry = NetworkTelemetrySnapshot()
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

  var hasActiveSession: Bool { sessionState.isActiveSession }
  var isInExperienceMode: Bool { hasActiveSession }
  var isHardwareSupported: Bool { hardwareCapabilities != nil && hardwareFloorError == nil }

  var supportsNeuralAccelerators: Bool {
    performanceTelemetry.supportsNeuralAccelerators
      || (hardwareCapabilities?.supportsApple10 ?? false)
      || (hardwareCapabilities?.supportsApple11 ?? false)
  }

  var activeGame: LibraryGameItem? {
    if let launchedGame {
      return launchedGame
    }
    if activeTitleID != 0, let matchByID = games.first(where: { $0.titleID == activeTitleID }) {
      return matchByID
    }
    if let path = activePackagePath {
      return games.first { game in
        game.primaryPath == path || game.discs.contains { $0.path == path }
      }
    }
    return nil
  }

  var activeDiscNumber: UInt32 {
    guard let game = activeGame else { return 1 }
    let currentPath = activeDiscPath ?? activePackagePath ?? game.primaryPath
    if let match = game.discs.first(where: { $0.path == currentPath }) {
      if match.discNumber > 0 { return match.discNumber }
    }
    if let idx = game.discs.firstIndex(where: { $0.path == currentPath }) {
      return UInt32(idx + 1)
    }
    return max(game.discs.first?.discNumber ?? 1, 1)
  }

  var selectedGame: LibraryGameItem? {
    guard let selectedGameID else { return nil }
    return games.first { $0.id == selectedGameID }
  }

  func compatibilityEntry(for game: LibraryGameItem) -> CompatibilityMatrixEntry? {
    compatibilityMatrix.entry(forTitleIDHex: game.titleIDHex)
  }

  func compatibilityStatus(for game: LibraryGameItem) -> CompatibilityStatus {
    compatibilityMatrix.status(forTitleIDHex: game.titleIDHex)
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
    case .compatibility(let status):
      base = games.filter { compatibilityStatus(for: $0) == status }
    case .folder(let path):
      base = games.filter { $0.sourceFolderPath == path }
    }

    let trimmed = searchQuery.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { return base }
    let lowered = trimmed.lowercased()
    return base.filter { game in
      let compatLabel = compatibilityStatus(for: game).displayLabel.lowercased()
      return game.titleName.lowercased().contains(lowered)
        || game.titleIDHex.lowercased().contains(lowered)
        || game.shortFormatTag.lowercased().contains(lowered)
        || compatLabel.contains(lowered)
    }
  }

  // MARK: - Lifecycle

  init(
    probeResult: Result<HardwareCapabilities, HardwareFloorError>,
    preferences: AppPreferences = AppPreferences(),
    bundledProfilesDir: String? = XelloStoragePaths.resolveBundledProfilesDirectory(),
    bundledPatchesDir: String? = XelloStoragePaths.resolveBundledPatchesDirectory(),
    userProfilesDir: String = XelloStoragePaths.userProfilesDirectory.path,
    userPatchOverridesDir: String = XelloStoragePaths.userPatchOverridesDirectory.path,
    autoStartTelemetry: Bool = true
  ) {
    self.preferences = preferences
    self.bundledProfilesDir = bundledProfilesDir
    self.bundledPatchesDir = bundledPatchesDir
    self.userProfilesDir = userProfilesDir
    self.userPatchOverridesDir = userPatchOverridesDir
    self.autoStartTelemetryEnabled = autoStartTelemetry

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
      loadCompatibilityMatrixAsync()
      updateTelemetryPollingState()
      if !preferences.libraryFolderPaths.isEmpty {
        rescanLibrary()
      }
    }
  }

  deinit {
    telemetryTask?.cancel()
    scanTask?.cancel()
    lifecycleTask?.cancel()
    cacheFootprintTask?.cancel()
    clearCacheTask?.cancel()
    compatMatrixTask?.cancel()
    engineBox?.callbackBridge.clearHandlers()
  }

  private func detachAndTakeEngineBoxForTeardown() -> EngineSessionBox? {
    telemetryTask?.cancel()
    telemetryTask = nil
    scanTask?.cancel()
    scanTask = nil
    lifecycleTask?.cancel()
    lifecycleTask = nil
    cacheFootprintTask?.cancel()
    cacheFootprintTask = nil
    clearCacheTask?.cancel()
    clearCacheTask = nil
    compatMatrixTask?.cancel()
    compatMatrixTask = nil
    sessionGeneration &+= 1
    isPreparingLaunch = false
    isStoppingSession = false
    hasSurfacedFaultForCurrentSession = false
    runtimeOverrides = SessionSettingOverrides()
    isPausedOverlayMounted = false
    isPerfHudMounted = false
    activeDiscPath = nil
    launchedGame = nil
    observedDiscSwapGeneration = 0
    activeMetalLayer = nil
    sessionState = .idle
    guard let box = engineBox else { return nil }
    engineBox = nil
    box.callbackBridge.clearHandlers()
    _ = box.withHandle { $0.detachMetalLayer() }
    return box
  }

  /// Non-blocking @MainActor teardown: detaches CAMetalLayer strictly on main thread, clears
  /// callbacks, and destroys the engine box off @MainActor so UI never stalls (CRIT-1, CRIT-2, CRIT-3).
  func shutdown() {
    guard let box = detachAndTakeEngineBoxForTeardown() else { return }
    Task.detached(priority: .utility) { box.teardownSync() }
  }

  /// Synchronous cooperative teardown for `NSApplicationDelegate.applicationWillTerminate` (HIGH-3).
  func shutdownSynchronously() {
    guard let box = detachAndTakeEngineBoxForTeardown() else { return }
    box.teardownSync()
  }

  func initializeEngine() {
    guard let box = EngineSessionBox() else {
      errorBannerMessage = "Failed to initialize Xello C++23 emulation core."
      return
    }
    engineBox = box

    box.callbackBridge.setHandlers(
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

    _ = box.withHandle { $0.registerCallbacks(bridge: box.callbackBridge) }
    applyPreferencesToEngine()
  }

  func applyPreferencesToEngine() {
    let isRuntime = sessionState.isActive
    engineBox?.withHandle { handle in
      preferences.applyGraphicsOverrides(to: handle, isRuntime: isRuntime)
      preferences.applySystemOverrides(to: handle, isRuntime: isRuntime)
      handle.setUserProfilesDir(userProfilesDir)
      handle.setPatchOverridesDir(userPatchOverridesDir)
    }
  }
}

extension EmulatorSession {
  // MARK: - Emulation Session Controls (Zero @MainActor Blocking — CRIT-1)

  func launch(game: LibraryGameItem, xexRelativePath: String? = nil) {
    let chosenXex = xexRelativePath ?? selectedXexByGameID[game.id]
    launchedGame = game
    observedDiscSwapGeneration = 0
    activeGameTitle = game.titleName
    activeTitleIDHex = game.titleIDHex
    activeTitleID = game.titleID
    preferences.recordPlay(key: game.titleIDHex)
    launchPackage(
      at: game.primaryPath,
      xexRelativePath: chosenXex,
      titleID: game.titleID,
      fallbackTitle: game.titleName
    )
  }

  func launchPackage(
    at path: String,
    xexRelativePath: String? = nil,
    titleID: UInt32? = nil,
    fallbackTitle: String? = nil
  ) {
    guard isHardwareSupported else { return }
    if engineBox == nil { initializeEngine() }
    guard let box = engineBox else { return }
    prepareForLaunch(path: path, xexRelativePath: xexRelativePath, titleID: titleID, fallbackTitle: fallbackTitle)

    sessionGeneration &+= 1
    let gen = sessionGeneration
    let bundledDir = bundledProfilesDir
    let userDir = userProfilesDir
    let patchesDir = bundledPatchesDir

    lifecycleTask?.cancel()
    lifecycleTask = Task { [weak self] in
      guard let self else { return }
      await self.inspectLaunchMetadataIfNeeded(
        path: path,
        initialTitleID: titleID,
        fallbackTitle: fallbackTitle,
        expectedGeneration: gen
      )
      guard !Task.isCancelled, self.sessionGeneration == gen else { return }

      let started =
        await box.runLifecycle { handle in
          handle.setUserProfilesDir(userDir)
          if let xexRelativePath, !xexRelativePath.isEmpty {
            return handle.launchExecutableAsync(
              containerPath: path,
              xexRelativePath: xexRelativePath,
              profilesDir: bundledDir,
              patchesDir: patchesDir
            )
          }
          return handle.launchTitleAsync(path: path, profilesDir: bundledDir, patchesDir: patchesDir)
        } ?? false

      guard !Task.isCancelled, self.sessionGeneration == gen else { return }
      self.isPreparingLaunch = false
      self.completeLaunchAttempt(started: started, path: path)
    }
  }

  private func prepareForLaunch(
    path: String,
    xexRelativePath: String?,
    titleID: UInt32?,
    fallbackTitle: String?
  ) {
    errorBannerMessage = nil
    isPreparingLaunch = true
    isStoppingSession = false
    hasSurfacedFaultForCurrentSession = false
    runtimeOverrides = SessionSettingOverrides()
    activePackagePath = path
    activeDiscPath = path
    activeXexRelativePath = xexRelativePath
    if let titleID, titleID != 0 {
      activeTitleID = titleID
      activeTitleIDHex = String(format: "%08X", titleID)
    }
    if let fallbackTitle, !fallbackTitle.isEmpty {
      activeGameTitle = fallbackTitle
    } else if activeGameTitle.isEmpty {
      activeGameTitle = URL(fileURLWithPath: path).deletingPathExtension().lastPathComponent
    }
    isPausedOverlayMounted = false
    pausedAtDate = nil
    sessionState = .loading
    updateTelemetryPollingState()
  }

  private func completeLaunchAttempt(started: Bool, path: String) {
    if !started {
      let name = URL(fileURLWithPath: path).lastPathComponent
      errorBannerMessage =
        "Could not boot '\(name)' — verify the package exists and is readable."
      sessionState = .idle
      activePackagePath = nil
      activeDiscPath = nil
      activeXexRelativePath = nil
      updateTelemetryPollingState()
      return
    }
    requestViewportFocus()
    refreshTelemetry()
    updateTelemetryPollingState()
  }

  func togglePauseResume() {
    guard hasActiveSession else { return }
    if sessionState == .paused || isPausedOverlayMounted {
      resume()
    } else if sessionState == .running {
      pause()
    }
  }

  func pause() {
    // HIGH-4: Only pause when actually running so pause state cannot evaporate during .loading.
    guard sessionState == .running else { return }
    _ = engineBox?.withHandle { $0.resetKeyboardState() }
    guard engineBox?.withHandle({ $0.pause() }) == true else { return }
    sessionState = .paused
    pausedAtDate = Date()
    isPausedOverlayMounted = true
    refreshTelemetry()
  }

  func resume() {
    guard hasActiveSession else { return }
    isPausedOverlayMounted = false
    pausedAtDate = nil
    _ = engineBox?.withHandle { $0.resume() }
    if let actualState = engineBox?.withHandle({ $0.sessionState }), actualState.isActiveSession {
      sessionState = actualState
    } else {
      sessionState = .running
    }
    requestViewportFocus()
    refreshTelemetry()
  }

  func reset() {
    guard hasActiveSession, let box = engineBox else { return }
    isPausedOverlayMounted = false
    pausedAtDate = nil
    hasSurfacedFaultForCurrentSession = false
    sessionState = .loading
    sessionGeneration &+= 1
    let gen = sessionGeneration
    let fallbackPath = activePackagePath
    let fallbackXex = activeXexRelativePath
    let fallbackTitleID = activeTitleID != 0 ? activeTitleID : nil
    let fallbackTitle = activeGameTitle

    lifecycleTask?.cancel()
    lifecycleTask = Task { [weak self] in
      let resetOK = await box.runLifecycle { $0.reset() } ?? false
      guard let self, self.sessionGeneration == gen else { return }
      if !resetOK, let fallbackPath {
        self.launchPackage(
          at: fallbackPath,
          xexRelativePath: fallbackXex,
          titleID: fallbackTitleID,
          fallbackTitle: fallbackTitle
        )
        return
      }
      self.requestViewportFocus()
      self.refreshTelemetry()
    }
  }

  func stop() {
    isPausedOverlayMounted = false
    isPerfHudMounted = false
    pausedAtDate = nil
    isPreparingLaunch = false
    isStoppingSession = true
    hasSurfacedFaultForCurrentSession = false
    runtimeOverrides = SessionSettingOverrides()
    sessionState = .idle
    activePackagePath = nil
    activeDiscPath = nil
    activeXexRelativePath = nil
    activeTitleID = 0
    launchedGame = nil
    observedDiscSwapGeneration = 0
    sessionGeneration &+= 1
    let gen = sessionGeneration
    updateTelemetryPollingState()

    // CRIT-3: Detach CAMetalLayer strictly on @MainActor BEFORE offloading session_thread.join().
    // [P0-BRG-02]: Return live runtime overrides back to global config so subsequent titles
    // respect their per-title kProfileToml overrides cleanly.
    _ = engineBox?.withHandle { handle in
      handle.resetKeyboardState()
      handle.detachMetalLayer()
    }
    applyPreferencesToEngine()
    activeMetalLayer = nil

    guard let box = engineBox else {
      isStoppingSession = false
      return
    }
    lifecycleTask?.cancel()
    lifecycleTask = Task { [weak self] in
      _ = await box.runLifecycle { $0.stop() }
      guard !Task.isCancelled, let self, self.sessionGeneration == gen else { return }
      self.isStoppingSession = false
      self.refreshTelemetry()
      self.refreshCacheFootprintAsync()
      self.updateTelemetryPollingState()
    }
  }

  func togglePerfHud() {
    guard hasActiveSession else { return }
    isPerfHudMounted.toggle()
    if isPerfHudMounted {
      refreshTelemetry()
    }
  }

  func handleGuideButtonPressed() {
    guard hasActiveSession else { return }
    togglePauseResume()
  }

  func requestViewportFocus() {
    viewportFocusRequestNonce &+= 1
  }

  func requestLibrarySearchFocus() {
    guard !isInExperienceMode else { return }
    searchFocusRequestNonce &+= 1
  }

  func applyEngineStateTransition(_ newState: SessionState) {
    guard let liveState = engineBox?.withHandle({ $0.sessionState }), liveState == newState else {
      return
    }
    let suppressTransient =
      (isPreparingLaunch && !newState.isActiveSession)
      || (isStoppingSession && newState.isActiveSession)
    if suppressTransient {
      return
    }
    let previousState = sessionState
    if sessionState != newState {
      sessionState = newState
    }
    switch newState {
    case .paused:
      pausedAtDate = pausedAtDate ?? Date()
      if !isPausedOverlayMounted { isPausedOverlayMounted = true }
    case .running:
      clearTransientOverlayState(clearHud: false, clearOverrides: false)
      requestViewportFocus()
    case .loading, .stopping:
      clearTransientOverlayState(clearHud: false, clearOverrides: false)
    case .idle:
      clearTransientOverlayState(clearHud: true, clearOverrides: true)
    case .faulted:
      clearTransientOverlayState(clearHud: true, clearOverrides: true)
      surfaceFaultBannerIfNeeded(previousState: previousState)
    }
    updateTelemetryPollingState()
  }

  private func clearTransientOverlayState(clearHud: Bool, clearOverrides: Bool) {
    if isPausedOverlayMounted { isPausedOverlayMounted = false }
    if clearHud && isPerfHudMounted { isPerfHudMounted = false }
    pausedAtDate = nil
    if clearOverrides && runtimeOverrides != SessionSettingOverrides() {
      runtimeOverrides = SessionSettingOverrides()
    }
  }
}
