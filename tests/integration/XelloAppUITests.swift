// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import AppKit
import Foundation
import Metal
import QuartzCore
import XCTest
import XelloBridge

@testable import XelloApp

nonisolated final class XelloAppUITests: XCTestCase {
  private var tempDirectoryURL: URL?

  override func tearDownWithError() throws {
    if let tempDirectoryURL {
      try? FileManager.default.removeItem(at: tempDirectoryURL)
      self.tempDirectoryURL = nil
    }
    try super.tearDownWithError()
  }

  private func makeTempDirectory(name: String) throws -> URL {
    let dir = FileManager.default.temporaryDirectory
      .appendingPathComponent("xello-ui-tests-\(name)-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    tempDirectoryURL = dir
    return dir
  }

  @MainActor
  private func makeIsolatedPreferences() -> AppPreferences {
    let suiteName = "com.xello.tests.\(UUID().uuidString)"
    let defaults = UserDefaults(suiteName: suiteName) ?? .standard
    defaults.removePersistentDomain(forName: suiteName)
    return AppPreferences(defaults: defaults)
  }

  // MARK: - 1. ~Copyable RAII Engine Lifecycle & 0-Retain-Cycle Verification

  func testEngineHandleFiveConsecutiveLifecycleCycles() throws {
    for _ in 0..<5 {
      guard let handle = XelloEngineHandle() else {
        XCTFail("Expected XelloEngineHandle() to initialize cleanly.")
        return
      }
      XCTAssertEqual(handle.sessionState, .idle)

      let bridge = EngineCallbackBridge()
      XCTAssertTrue(handle.registerCallbacks(bridge: bridge))

      let snapshot = try XCTUnwrap(handle.runtimeSnapshot())
      XCTAssertEqual(snapshot.state, .idle)
      XCTAssertGreaterThan(snapshot.residentMemoryBytes, 0)

      // Idle pause/resume cleanly return false without faulting; stop returns true.
      XCTAssertFalse(handle.pause())
      XCTAssertFalse(handle.resume())
      XCTAssertTrue(handle.stop())

      handle.clearCallbacks()
      bridge.clearHandlers()
      _ = consume handle
    }
  }

  @MainActor
  func testEmulatorSessionDeinitZeroRetainCycles() throws {
    let capabilities = try HardwareCheck.probe()
    weak var weakSession: EmulatorSession?

    autoreleasepool {
      let prefs = makeIsolatedPreferences()
      let session = EmulatorSession(
        probeResult: .success(capabilities),
        preferences: prefs,
        autoStartTelemetry: true
      )
      weakSession = session

      session.refreshTelemetry()
      session.updateUpscalerMode(.temporal)
      session.updateHdrEdr(false)
      session.updateAudioMuted(true)
      session.shutdown()
    }

    XCTAssertNil(
      weakSession,
      "EmulatorSession must deallocate cleanly with zero retain cycles across @c callbacks and telemetry Tasks."
    )
  }

  // MARK: - 2. Swift 6.4.2 InlineArray & Span Zero-Allocation Interop

  func testInlineArrayAndSpanBridgeInterop() throws {
    guard let handle = XelloEngineHandle() else {
      XCTFail("Expected XelloEngineHandle() to initialize cleanly.")
      return
    }

    let slots: InlineArray<4, ControllerSlotInfo> = handle.allControllerSlots()
    XCTAssertEqual(slots.count, 4)
    XCTAssertEqual(slots[0].userIndex, 0)
    XCTAssertEqual(slots[1].userIndex, 1)
    XCTAssertEqual(slots[2].userIndex, 2)
    XCTAssertEqual(slots[3].userIndex, 3)
    XCTAssertTrue(slots[0].connected)

    var frameRing: InlineArray<120, Double> = InlineArray(repeating: 0.0)
    let copied = handle.copyFrameTimes(into: &frameRing)
    XCTAssertGreaterThanOrEqual(copied, 0)
    XCTAssertLessThanOrEqual(copied, 120)

    // Populate synthetic frame times via MutableSpan and verify Span summarization.
    var mutableSpan: MutableSpan<Double> = frameRing.mutableSpan
    mutableSpan.withUnsafeMutableBufferPointer { buffer in
      guard let base = buffer.baseAddress else { return }
      base[0] = 16.5
      base[1] = 16.7
      base[2] = 17.2
      base[3] = 16.6
    }

    let summary = XelloEngineHandle.summarizeFrameTimes(from: frameRing, validCount: 4)
    XCTAssertEqual(summary.sampleCount, 4)
    XCTAssertEqual(summary.latestMs, 16.6, accuracy: 0.001)
    XCTAssertEqual(summary.averageMs, 16.75, accuracy: 0.001)
    XCTAssertEqual(summary.p99Ms, 17.2, accuracy: 0.001)

    _ = consume handle
  }

  // MARK: - 3. @concurrent Read-Only GameLibraryScanner & TOML Profile Validation

  func testConcurrentReadOnlyScannerPreservesFilesAndReportsErrors() async throws {
    let dir = try makeTempDirectory(name: "scanner")
    let corruptISO = dir.appendingPathComponent("corrupt_disc.iso")
    let corruptZAR = dir.appendingPathComponent("broken_archive.zar")
    let corruptXEX = dir.appendingPathComponent("invalid_game.xex")

    let isoPayload = Data("NOT_A_VALID_GDFX_IMAGE".utf8)
    let zarPayload = Data("NOT_A_VALID_ZARCHIVE".utf8)
    let xexPayload = Data("BADX".utf8)
    try isoPayload.write(to: corruptISO)
    try zarPayload.write(to: corruptZAR)
    try xexPayload.write(to: corruptXEX)

    let beforeIsoAttrs = try FileManager.default.attributesOfItem(atPath: corruptISO.path)
    let beforeModDate = beforeIsoAttrs[.modificationDate] as? Date

    let scanner = GameLibraryScanner()
    let userProfilesDir = dir.appendingPathComponent("user_profiles", isDirectory: true).path
    let result = await scanner.scanFolders(
      [dir.path],
      bundledProfilesDir: nil,
      userProfilesDir: userProfilesDir,
      lastPlayedDates: [:]
    )

    XCTAssertTrue(result.games.isEmpty)
    XCTAssertEqual(result.errors.count, 3)
    XCTAssertTrue(result.errors.contains { $0.fileName == "corrupt_disc.iso" })
    XCTAssertTrue(result.errors.contains { $0.fileName == "broken_archive.zar" })
    XCTAssertTrue(result.errors.contains { $0.fileName == "invalid_game.xex" })

    // Strict read-only invariant: scanned files must not be modified or deleted.
    XCTAssertEqual(try Data(contentsOf: corruptISO), isoPayload)
    XCTAssertEqual(try Data(contentsOf: corruptZAR), zarPayload)
    XCTAssertEqual(try Data(contentsOf: corruptXEX), xexPayload)
    let afterIsoAttrs = try FileManager.default.attributesOfItem(atPath: corruptISO.path)
    XCTAssertEqual(afterIsoAttrs[.modificationDate] as? Date, beforeModDate)
  }

  func testProfileTomlSyntaxValidation() {
    let titleID: UInt32 = 0x4D53_0919

    let invalidToml = """
      title_id = "4D530919"
      [cvars.gpu
      edram_mode = "auto"
      """
    let syntaxIssue = ProfileTomlService.validateSyntax(invalidToml, expectedTitleID: titleID)
    XCTAssertNotNil(syntaxIssue)
    XCTAssertEqual(syntaxIssue?.lineNumber, 2)

    let mismatchedTitleID = """
      title_id = "DEADBEEF"
      [cvars.gpu]
      edram_mode = "auto"
      """
    XCTAssertNotNil(ProfileTomlService.validateSyntax(mismatchedTitleID, expectedTitleID: titleID))
  }

  func testProfileTomlSaveLoadResetRoundTrip() throws {
    let dir = try makeTempDirectory(name: "profiles")
    let profilesPath = dir.path
    let titleID: UInt32 = 0x4D53_0919

    let validToml = """
      title_name = "Halo 4"
      title_id = "4D530919"
      notes = \"\"\"Synthetic profile round-trip verification.\"\"\"

      [cvars.gpu]
      edram_mode = "tier_a"
      hdr_edr = true
      """
    XCTAssertNil(ProfileTomlService.validateSyntax(validToml, expectedTitleID: titleID))
    let saveResult = ProfileTomlService.saveUserProfile(
      titleID: titleID,
      toml: validToml,
      userProfilesDir: profilesPath
    )
    if case .failure(let issue) = saveResult {
      XCTFail("Expected valid TOML save to succeed, got: \(issue.message)")
    }

    let loaded = ProfileTomlService.loadProfile(
      titleID: titleID,
      userProfilesDir: profilesPath,
      bundledProfilesDir: nil
    )
    XCTAssertTrue(loaded.isUserOverride)
    XCTAssertTrue(loaded.content.contains("tier_a"))
    XCTAssertEqual(
      ProfileTomlService.extractNotes(from: loaded.content),
      "Synthetic profile round-trip verification."
    )

    ProfileTomlService.removeUserOverride(titleID: titleID, userProfilesDir: profilesPath)
    let afterReset = ProfileTomlService.loadProfile(
      titleID: titleID,
      userProfilesDir: profilesPath,
      bundledProfilesDir: nil
    )
    XCTAssertFalse(afterReset.isUserOverride)
  }

  // MARK: - 4. Strict Zero-Gameplay-Glass Mount/Unmount Verification (AppKit & State)

  @MainActor
  func testMetalViewportZeroGameplayGlassInvariant() {
    let viewport = MetalViewportNSView(frame: NSRect(x: 0, y: 0, width: 1280, height: 720))
    var attachCount = 0
    var detachCount = 0
    viewport.onAttachLayer = { _ in attachCount += 1 }
    viewport.onDetachLayer = { detachCount += 1 }

    // Idle state: 0 glass views mounted.
    XCTAssertNotNil(viewport.metalLayer)
    XCTAssertEqual(viewport.activeGlassOverlayCount, 0)
    XCTAssertEqual(viewport.accessibilityIdentifier(), AccessibilityID.viewportMetalHost)

    // Active unpaused gameplay: 0 glass views mounted.
    viewport.attachLayerIfNeeded()
    XCTAssertEqual(attachCount, 1)
    viewport.setPausedOverlayMounted(false, title: "Test Title")
    XCTAssertEqual(viewport.activeGlassOverlayCount, 0)

    // Paused state: AppKit NSGlassEffectContainerView + NSGlassEffectView mounted unless Reduce Transparency is active.
    viewport.setPausedOverlayMounted(true, title: "Test Title")
    if !NSWorkspace.shared.accessibilityDisplayShouldReduceTransparency {
      XCTAssertGreaterThan(
        viewport.activeGlassOverlayCount,
        0,
        "Expected NSGlassEffectContainerView + NSGlassEffectView to mount when paused."
      )
      let container = viewport.subviews.first { $0 is NSGlassEffectContainerView }
      XCTAssertNotNil(container)
      if let glassContainer = container as? NSGlassEffectContainerView {
        if let glassView = glassContainer.contentView?.subviews.first as? NSGlassEffectView {
          XCTAssertFalse(glassView.effectIsInteractive)
          XCTAssertNotNil(glassView.contentView)
        }
      }
    } else {
      XCTAssertEqual(viewport.activeGlassOverlayCount, 0)
    }

    // Resumed state: glass container completely removed from superview (0 glass views!).
    viewport.setPausedOverlayMounted(false, title: "Test Title")
    XCTAssertEqual(
      viewport.activeGlassOverlayCount,
      0,
      "Active unpaused gameplay MUST have 0 mounted NSGlassEffectView / NSGlassEffectContainerView instances."
    )

    // Teardown: layer detached cleanly and 0 glass views remain.
    viewport.tearDown()
    XCTAssertEqual(detachCount, 1)
    XCTAssertEqual(viewport.activeGlassOverlayCount, 0)
  }

  // MARK: - 5. Settings, Bridge Round-Trips & Mandatory Accessibility Contract

  @MainActor
  func testSettingsAndBridgeRoundTrips() throws {
    let capabilities = try HardwareCheck.probe()
    let prefs = makeIsolatedPreferences()
    let session = EmulatorSession(
      probeResult: .success(capabilities),
      preferences: prefs,
      autoStartTelemetry: false
    )
    defer { session.shutdown() }

    XCTAssertTrue(session.isHardwareSupported)
    XCTAssertFalse(session.isPausedOverlayMounted)
    XCTAssertFalse(session.isPerfHudMounted)

    session.updateUpscalerMode(.off)
    XCTAssertEqual(session.performanceTelemetry.upscalerMode, .off)
    session.updateUpscalerMode(.spatial)
    XCTAssertEqual(session.performanceTelemetry.upscalerMode, .spatial)

    session.updateFrameInterpolation(true)
    XCTAssertTrue(session.performanceTelemetry.frameInterpolationEnabled)
    session.updateFrameInterpolation(false)
    XCTAssertFalse(session.performanceTelemetry.frameInterpolationEnabled)

    session.updateHdrEdr(false)
    XCTAssertFalse(session.performanceTelemetry.hdrEdrEnabled)
    session.updateHdrEdr(true)
    XCTAssertTrue(session.performanceTelemetry.hdrEdrEnabled)

    session.updateTargetFps(.fps60)
    XCTAssertEqual(session.performanceTelemetry.targetFps, 60)
    session.updateTargetFps(.fps120)
    XCTAssertEqual(session.performanceTelemetry.targetFps, 120)

    session.updateEdramMode(.tierB)
    XCTAssertEqual(session.preferences.edramMode, .tierB)
    XCTAssertEqual(session.bridgeEdramMode, .tierB)
    session.updateEdramMode(.auto)
    XCTAssertEqual(session.preferences.edramMode, .auto)
    XCTAssertEqual(session.bridgeEdramMode, .auto)

    session.updateAudioForceStereo(true)
    XCTAssertTrue(session.audioTelemetry.forceStereo)
    session.updateAudioForceStereo(false)
    XCTAssertFalse(session.audioTelemetry.forceStereo)

    session.updateAudioMuted(true)
    XCTAssertTrue(session.audioTelemetry.muted)
    session.updateAudioMuted(false)
    XCTAssertFalse(session.audioTelemetry.muted)

    let validGuideStates: [GuideButtonActionState] = [
      .unknown,
      .systemDefault,
      .deferToApp,
      .disabled,
    ]
    XCTAssertTrue(validGuideStates.contains(session.guideButtonAction))
  }

  @MainActor
  func testHardeningSettingsAndPlaytestBridgeRoundTrips() throws {
    let capabilities = try HardwareCheck.probe()
    let prefs = makeIsolatedPreferences()
    let session = EmulatorSession(
      probeResult: .success(capabilities),
      preferences: prefs,
      autoStartTelemetry: false
    )
    defer { session.shutdownSynchronously() }

    session.updateResolutionScale(.scale2x)
    XCTAssertEqual(session.preferences.resolutionScale, .scale2x)
    XCTAssertEqual(session.bridgeResolutionScale, .scale2x)
    session.updateResolutionScale(.scale1x)
    XCTAssertEqual(session.bridgeResolutionScale, .scale1x)

    session.updateRumbleEnabled(false)
    XCTAssertFalse(session.preferences.rumbleEnabled)
    XCTAssertFalse(session.bridgeRumbleEnabled)
    XCTAssertFalse(session.inputTelemetry.rumbleEnabled)
    session.updateRumbleEnabled(true)
    XCTAssertTrue(session.bridgeRumbleEnabled)

    session.updateAotCacheEnabled(false)
    XCTAssertFalse(session.preferences.aotCacheEnabled)
    XCTAssertFalse(session.bridgeAotCacheEnabled)
    session.updateAotCacheEnabled(true)
    XCTAssertTrue(session.bridgeAotCacheEnabled)

    session.updateShaderCacheEnabled(false)
    XCTAssertFalse(session.preferences.shaderCacheEnabled)
    XCTAssertFalse(session.bridgeShaderCacheEnabled)
    session.updateShaderCacheEnabled(true)
    XCTAssertTrue(session.bridgeShaderCacheEnabled)

    session.forwardKeyEvent(macKeyCode: 0x06, pressed: true)
    session.forwardKeyEvent(macKeyCode: 0x06, pressed: false)
    session.resetKeyboardState()
    var pad = XelloVirtualGamepad()
    pad.buttons = 0x1000
    XCTAssertTrue(session.setVirtualGamepad(userIndex: 0, gamepad: pad))
    XCTAssertTrue(session.clearVirtualGamepad(userIndex: 0))
    session.clearCaches(aot: false, shaders: false)
  }

  @MainActor
  func testSprint1ReadbackModeAndLicenseMaskRoundTrips() throws {
    let capabilities = try HardwareCheck.probe()
    let prefs = makeIsolatedPreferences()
    let session = EmulatorSession(
      probeResult: .success(capabilities),
      preferences: prefs,
      autoStartTelemetry: false
    )
    defer { session.shutdownSynchronously() }

    for mode in [ReadbackMode.none, .fast, .full, .auto] {
      session.updateReadbackMode(mode)
      XCTAssertEqual(session.preferences.readbackMode, mode)
      XCTAssertEqual(session.bridgeReadbackMode, mode)
    }

    session.updateLicenseMask(.trial)
    XCTAssertEqual(session.preferences.licenseMask, .trial)
    XCTAssertEqual(session.bridgeLicenseMask, LicenseMaskOption.trial.rawValue)
    session.updateLicenseMask(.fullRetail)
    XCTAssertEqual(session.preferences.licenseMask, .fullRetail)
    XCTAssertEqual(session.bridgeLicenseMask, LicenseMaskOption.fullRetail.rawValue)

    session.selectedXexByGameID["584D0009"] = "modes/coop.xex"
    XCTAssertEqual(session.selectedXexByGameID["584D0009"], "modes/coop.xex")

    let empty = XelloEngineHandle.inspectPackageExecutables(at: "/nonexistent/package")
    XCTAssertTrue(empty.isEmpty)
  }

  func testMandatoryAccessibilityIdentifierContractCompleteness() {
    XCTAssertEqual(AccessibilityID.allMandatory.count, 20)
    XCTAssertEqual(Set(AccessibilityID.allMandatory).count, 20)
    for identifier in AccessibilityID.allMandatory {
      XCTAssertFalse(identifier.isEmpty)
    }
    XCTAssertEqual(AccessibilityID.settingsReadbackModePicker, "settings.readbackModePicker")
    XCTAssertEqual(AccessibilityID.settingsLicenseMaskPicker, "settings.licenseMaskPicker")
    XCTAssertEqual(AccessibilityID.libraryXexPicker, "library.xexPicker")
    XCTAssertEqual(AccessibilityID.settingsPaneGraphics, "settings.pane.graphics")
    XCTAssertEqual(AccessibilityID.settingsPaneAudio, "settings.pane.audio")
    XCTAssertEqual(AccessibilityID.settingsPaneInput, "settings.pane.input")
    XCTAssertEqual(AccessibilityID.settingsPaneSystem, "settings.pane.system")
  }
}

extension XelloAppUITests {
  @MainActor
  func testEmulatorSessionRawArcDeinitWithoutShutdownHasZeroRetainCycles() throws {
    let capabilities = try HardwareCheck.probe()
    weak var weakSession: EmulatorSession?
    autoreleasepool {
      let prefs = makeIsolatedPreferences()
      let session = EmulatorSession(
        probeResult: .success(capabilities),
        preferences: prefs,
        autoStartTelemetry: false
      )
      weakSession = session
      session.updateRumbleEnabled(false)
      session.updateRumbleEnabled(true)
    }
    XCTAssertNil(weakSession, "Raw ARC deinit must tear down cleanly with zero UAF or cycles.")
  }

  func testScannerDeduplicatesOverlappingFoldersAndSymlinks() async throws {
    let root = try makeTempDirectory(name: "dedup")
    let sub = root.appendingPathComponent("Sub", isDirectory: true)
    try FileManager.default.createDirectory(at: sub, withIntermediateDirectories: true)
    let corrupt = sub.appendingPathComponent("dup_disc.iso")
    try Data("INVALID_ISO".utf8).write(to: corrupt)
    let symlinkLoop = sub.appendingPathComponent("loop_to_root")
    try? FileManager.default.createSymbolicLink(at: symlinkLoop, withDestinationURL: root)

    let scanner = GameLibraryScanner()
    let result = await scanner.scanFolders(
      [root.path, sub.path],
      bundledProfilesDir: nil,
      userProfilesDir: root.appendingPathComponent("profiles").path,
      lastPlayedDates: [:]
    )
    XCTAssertEqual(
      result.errors.count,
      1,
      "Overlapping folders and symlink cycles must deduplicate identical files to 1 candidate."
    )
  }

  @MainActor
  func testBug16RightModifierKeysForwardRightKeyCodes() throws {
    let viewport = MetalViewportNSView(frame: NSRect(x: 0, y: 0, width: 640, height: 360))
    var recorded: [(keyCode: UInt16, pressed: Bool)] = []
    viewport.onKeyEvent = { keyCode, pressed in recorded.append((keyCode, pressed)) }

    let cases: [(keyCode: UInt16, flag: NSEvent.ModifierFlags)] = [
      (0x38, .shift),
      (0x3C, .shift),
      (0x3B, .control),
      (0x3E, .control),
      (0x3A, .option),
      (0x3D, .option),
    ]

    for (idx, testCase) in cases.enumerated() {
      let down = try XCTUnwrap(
        NSEvent.keyEvent(
          with: .flagsChanged,
          location: .zero,
          modifierFlags: testCase.flag,
          timestamp: 0,
          windowNumber: 0,
          context: nil,
          characters: "",
          charactersIgnoringModifiers: "",
          isARepeat: false,
          keyCode: testCase.keyCode
        )
      )
      let up = try XCTUnwrap(
        NSEvent.keyEvent(
          with: .flagsChanged,
          location: .zero,
          modifierFlags: [],
          timestamp: 0,
          windowNumber: 0,
          context: nil,
          characters: "",
          charactersIgnoringModifiers: "",
          isARepeat: false,
          keyCode: testCase.keyCode
        )
      )
      viewport.flagsChanged(with: down)
      viewport.flagsChanged(with: up)
      XCTAssertEqual(recorded[idx * 2].keyCode, testCase.keyCode)
      XCTAssertTrue(recorded[idx * 2].pressed)
      XCTAssertEqual(recorded[idx * 2 + 1].keyCode, testCase.keyCode)
      XCTAssertFalse(recorded[idx * 2 + 1].pressed)
    }
    XCTAssertEqual(recorded.count, 12)
  }

  @MainActor
  func testSprint8TriStateBlankProfileAndNetworkModeBridgeRoundTrip() throws {
    let blank = ProfileTomlService.loadProfile(
      titleID: 0x584D_0001,
      userProfilesDir: "/nonexistent/user_profiles",
      bundledProfilesDir: nil
    )
    XCTAssertFalse(blank.isUserOverride)
    XCTAssertEqual(
      ProfileTomlService.extractQuickOverrides(from: blank.content),
      ProfileQuickOverrides()
    )

    let capabilities = try HardwareCheck.probe()
    let prefs = makeIsolatedPreferences()
    let session = EmulatorSession(
      probeResult: .success(capabilities),
      preferences: prefs,
      autoStartTelemetry: false
    )
    defer { session.shutdownSynchronously() }

    XCTAssertEqual(session.preferences.networkMode, .offline)
    XCTAssertEqual(session.bridgeNetworkMode, .offline)
    session.updateNetworkMode(.systemLink)
    XCTAssertEqual(session.preferences.networkMode, .systemLink)
    XCTAssertEqual(session.bridgeNetworkMode, .systemLink)
    session.updateNetworkMode(.offline)
    XCTAssertEqual(session.preferences.networkMode, .offline)
    XCTAssertEqual(session.bridgeNetworkMode, .offline)
  }
}
