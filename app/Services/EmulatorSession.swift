// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import AppKit
import Foundation
import Observation
import QuartzCore
import UniformTypeIdentifiers
import XelloBridge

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
  @ObservationIgnored var sessionGeneration: UInt64 = 0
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
  var pausedAtDate: Date?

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

  var hasActiveSession: Bool { sessionState.isActiveSession }
  var isInExperienceMode: Bool { hasActiveSession }
  var isHardwareSupported: Bool { hardwareCapabilities != nil && hardwareFloorError == nil }

  var selectedGame: LibraryGameItem? {
    guard let selectedGameID else { return nil }
    return games.first { $0.id == selectedGameID }
  }

  var filteredGames: [LibraryGameItem] {
    let base: [LibraryGameItem]
    switch selectedCollection {
    case .allGames: base = games
    case .recentlyPlayed:
      base =
        games
        .filter { $0.lastPlayedDate != nil }
        .sorted { ($0.lastPlayedDate ?? .distantPast) > ($1.lastPlayedDate ?? .distantPast) }
    case .multiDisc: base = games.filter(\.isMultiDisc)
    case .customOverrides: base = games.filter(\.hasUserOverride)
    case .folder(let path): base = games.filter { $0.sourceFolderPath == path }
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

  // MARK: - Live Bridge Readback Accessors

  var bridgeEdramMode: EdramMode { engineBox?.withHandle { $0.edramMode } ?? .auto }
  var bridgeReadbackMode: ReadbackMode { engineBox?.withHandle { $0.readbackMode } ?? .auto }
  var bridgeLicenseMask: UInt32 {
    engineBox?.withHandle { $0.licenseMask } ?? LicenseMaskOption.fullRetail.rawValue
  }
  var bridgeResolutionScale: ResolutionScaleOption {
    engineBox?.withHandle { $0.resolutionScale } ?? .scale1x
  }
  var bridgeRumbleEnabled: Bool { engineBox?.withHandle { $0.rumbleEnabled } ?? true }
  var bridgeAotCacheEnabled: Bool { engineBox?.withHandle { $0.aotCacheEnabled } ?? true }
  var bridgeShaderCacheEnabled: Bool { engineBox?.withHandle { $0.shaderCacheEnabled } ?? true }
  var bridgeNetworkMode: NetworkModeOption { engineBox?.withHandle { $0.networkMode } ?? .offline }
  var discSwapGeneration: UInt64 { engineBox?.withHandle { $0.discSwapGeneration } ?? 0 }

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
    lifecycleTask?.cancel()
    cacheFootprintTask?.cancel()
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
    sessionGeneration &+= 1
    isPausedOverlayMounted = false
    isPerfHudMounted = false
    activeDiscPath = nil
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
      handle.setPatchOverridesDir(userPatchOverridesDir)
    }
  }
}

extension EmulatorSession {
  // MARK: - Emulation Session Controls (Zero @MainActor Blocking — CRIT-1)

  func launch(game: LibraryGameItem, xexRelativePath: String? = nil) {
    let chosenXex = xexRelativePath ?? selectedXexByGameID[game.id]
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
    let patchesDir = bundledPatchesDir

    lifecycleTask?.cancel()
    lifecycleTask = Task { [weak self] in
      guard let self else { return }
      let profilesDir = await self.resolveLaunchProfilesDirectory(
        path: path,
        initialTitleID: titleID,
        fallbackTitle: fallbackTitle,
        expectedGeneration: gen
      )
      guard self.sessionGeneration == gen else { return }

      let started =
        await box.runLifecycle { handle in
          if let xexRelativePath, !xexRelativePath.isEmpty {
            return handle.launchExecutableAsync(
              containerPath: path,
              xexRelativePath: xexRelativePath,
              profilesDir: profilesDir,
              patchesDir: patchesDir
            )
          }
          return handle.launchTitleAsync(path: path, profilesDir: profilesDir, patchesDir: patchesDir)
        } ?? false

      guard self.sessionGeneration == gen else { return }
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
      return
    }
    requestViewportFocus()
    refreshTelemetry()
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
    sessionState = .idle
    activePackagePath = nil
    activeDiscPath = nil
    activeXexRelativePath = nil
    activeTitleID = 0
    sessionGeneration &+= 1

    // CRIT-3: Detach CAMetalLayer strictly on @MainActor BEFORE offloading session_thread.join().
    // BUG-15 / APP-NEW-04: Return ALL live runtime overrides back to global config so subsequent
    // titles respect their per-title kProfileToml overrides cleanly.
    _ = engineBox?.withHandle { handle in
      handle.resetKeyboardState()
      handle.detachMetalLayer()
    }
    applyPreferencesToEngine()
    activeMetalLayer = nil

    guard let box = engineBox else { return }
    lifecycleTask?.cancel()
    lifecycleTask = Task { [weak self] in
      _ = await box.runLifecycle { $0.stop() }
      guard let self else { return }
      self.refreshTelemetry()
      self.refreshCacheFootprintAsync()
    }
  }

  @MainActor
  func swapDisc(url: URL) {
    guard hasActiveSession, let box = engineBox else {
      errorBannerMessage = "Cannot swap disc when no game session is active."
      return
    }
    let resolvedPath = url.standardizedFileURL.path
    let outcome: Result<Void, EngineBridgeError>? = box.withHandle { handle in
      do {
        try handle.swapDisc(path: resolvedPath)
        return .success(())
      } catch let bridgeError as EngineBridgeError {
        return .failure(bridgeError)
      } catch {
        return .failure(.bridgeCallFailed(operation: "Swap Disc", message: error.localizedDescription))
      }
    }
    guard let outcome else {
      errorBannerMessage = EngineBridgeError.engineUnavailable.localizedDescription
      return
    }
    switch outcome {
    case .success:
      errorBannerMessage = nil
      activeDiscPath = resolvedPath
      if !isPausedOverlayMounted {
        requestViewportFocus()
      }
      refreshTelemetry()
    case .failure(let error):
      errorBannerMessage = error.localizedDescription
    }
  }

  func promptAndSwapDisc() {
    guard hasActiveSession else { return }
    let panel = NSOpenPanel()
    panel.title = "Swap Xbox 360 Disc"
    panel.message =
      "Choose replacement disc (.iso, .zar, STFS/GOD file, or extracted disc folder). Mounted read-only."
    panel.prompt = "Swap Disc"
    panel.canChooseFiles = true
    panel.canChooseDirectories = true
    panel.allowsMultipleSelection = false
    if let currentPath = activeDiscPath ?? activePackagePath {
      panel.directoryURL = URL(fileURLWithPath: currentPath).deletingLastPathComponent()
    }
    var allowedTypes: [UTType] = [.folder, .data]
    if let isoType = UTType(filenameExtension: "iso") { allowedTypes.append(isoType) }
    if let xisoType = UTType(filenameExtension: "xiso") { allowedTypes.append(xisoType) }
    if let zarType = UTType(filenameExtension: "zar") { allowedTypes.append(zarType) }
    panel.allowedContentTypes = allowedTypes
    // Standard modal NSOpenPanel; ZERO NSGlassEffectView / .glassEffect() mounted onto gameplay viewport.
    guard panel.runModal() == .OK, let selectedURL = panel.url else { return }
    swapDisc(url: selectedURL)
  }

  func togglePerfHud() {
    guard hasActiveSession else { return }
    isPerfHudMounted.toggle()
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
    sessionState = newState
    switch newState {
    case .paused:
      pausedAtDate = pausedAtDate ?? Date()
      isPausedOverlayMounted = true
    case .running:
      isPausedOverlayMounted = false
      pausedAtDate = nil
      requestViewportFocus()
    case .loading, .stopping:
      isPausedOverlayMounted = false
      pausedAtDate = nil
    case .idle, .faulted:
      isPausedOverlayMounted = false
      isPerfHudMounted = false
      pausedAtDate = nil
    }
  }

  // MARK: - Metal Layer, Keyboard & Playtest Bridge

  func attachMetalLayer(_ layer: CAMetalLayer) {
    activeMetalLayer = layer
    _ = engineBox?.withHandle { $0.attachMetalLayer(layer) }
  }

  func detachMetalLayer() {
    activeMetalLayer = nil
    _ = engineBox?.withHandle { $0.detachMetalLayer() }
  }

  func reconfigureMetalLayer(maxEdrHeadroom: Float) {
    _ = engineBox?.withHandle { $0.reconfigureMetalLayer(maxEdrHeadroom: maxEdrHeadroom) }
  }

  func forwardKeyEvent(macKeyCode: UInt16, pressed: Bool) {
    // macOS virtual key code 0x35 (53) is Escape — toggles Quick Pause HUD in Experience mode.
    if macKeyCode == 0x35, pressed, hasActiveSession {
      togglePauseResume()
      return
    }
    _ = engineBox?.withHandle { $0.setKeyboardKey(macKeyCode: macKeyCode, pressed: pressed) }
  }

  func resetKeyboardState() {
    _ = engineBox?.withHandle { $0.resetKeyboardState() }
  }

  @discardableResult
  func setVirtualGamepad(userIndex: UInt32, gamepad: XelloVirtualGamepad) -> Bool {
    engineBox?.withHandle { $0.setVirtualGamepad(userIndex: userIndex, gamepad: gamepad) } ?? false
  }

  @discardableResult
  func clearVirtualGamepad(userIndex: UInt32) -> Bool {
    engineBox?.withHandle { $0.clearVirtualGamepad(userIndex: userIndex) } ?? false
  }

  @discardableResult
  func captureFramePng(to path: String) -> Bool {
    engineBox?.withHandle { $0.captureFramePng(to: path) } ?? false
  }

  @discardableResult
  func requestGpuTrace(to path: String) -> Bool {
    engineBox?.withHandle { $0.requestGpuTrace(to: path) } ?? false
  }
}
