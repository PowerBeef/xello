// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation
import XCTest
import XelloBridge

@testable import XelloApp

/// Sprint #13 Wave 2 integration regression tests covering `[P1-APP-03..07]`, `[P0-BRG-02]`,
/// `[P2-APP-01..02]`, `[P1-HID-01]`, `[P3-SPEC-01]`, and `[P1-MAT-01]`.
nonisolated final class Sprint13AppHardeningTests: XCTestCase {
  private var tempDir: URL?

  override func tearDownWithError() throws {
    if let tempDir {
      try? FileManager.default.removeItem(at: tempDir)
      self.tempDir = nil
    }
    try super.tearDownWithError()
  }

  private func makeTempDir(tag: String) throws -> URL {
    let dir = FileManager.default.temporaryDirectory
      .appendingPathComponent("xello-s13-\(tag)-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    tempDir = dir
    return dir
  }

  @MainActor
  private func makeIsolatedSession(autoStartTelemetry: Bool = false) throws -> EmulatorSession {
    let capabilities = try HardwareCheck.probe()
    let suite = "com.xello.tests.s13.\(UUID().uuidString)"
    let defaults = UserDefaults(suiteName: suite) ?? .standard
    defaults.removePersistentDomain(forName: suite)
    let prefs = AppPreferences(defaults: defaults)
    return EmulatorSession(
      probeResult: .success(capabilities),
      preferences: prefs,
      bundledProfilesDir: nil,
      userProfilesDir: FileManager.default.temporaryDirectory.path,
      autoStartTelemetry: autoStartTelemetry
    )
  }

  private static func makeStfsHeaderBytes(
    magic: String = "LIVE",
    contentType: UInt32 = 0x0000_0002,
    titleID: UInt32 = 0x4D53_0910,
    descriptorSize: UInt8 = 0x24,
    volumeType: UInt32 = 0,
    displayName: String = "Test Package"
  ) -> Data {
    var bytes = [UInt8](repeating: 0, count: 0x520)
    for (idx, byte) in Array(magic.utf8).prefix(4).enumerated() {
      bytes[idx] = byte
    }
    Self.storeBE32(&bytes, at: 0x344, contentType)
    Self.storeBE32(&bytes, at: 0x360, titleID)
    bytes[0x379] = descriptorSize
    Self.storeBE32(&bytes, at: 0x3A9, volumeType)
    var nameOff = 0x411
    for unit in displayName.utf16 where nameOff + 1 < 0x491 {
      bytes[nameOff] = UInt8(truncatingIfNeeded: unit >> 8)
      bytes[nameOff + 1] = UInt8(truncatingIfNeeded: unit)
      nameOff += 2
    }
    return Data(bytes)
  }

  private static func storeBE32(_ bytes: inout [UInt8], at offset: Int, _ value: UInt32) {
    bytes[offset] = UInt8(truncatingIfNeeded: value >> 24)
    bytes[offset + 1] = UInt8(truncatingIfNeeded: value >> 16)
    bytes[offset + 2] = UInt8(truncatingIfNeeded: value >> 8)
    bytes[offset + 3] = UInt8(truncatingIfNeeded: value)
  }

  // MARK: - 1. [P3-SPEC-01] FEAT_RPRES Telemetry & 16-Module Parity

  func testHostTelemetryFeatRpresAndIsaSummary() throws {
    var raw = XelloHostTelemetry()
    XCTAssertEqual(xello_query_host_telemetry(&raw), 0)
    XCTAssertTrue(raw.has_feat_rpres == 0 || raw.has_feat_rpres == 1)

    let telemetry = try HardwareCheck.queryBridgeTelemetry()
    XCTAssertEqual(telemetry.moduleCount, 16)
    XCTAssertEqual(telemetry.hasFeatRPRES, raw.has_feat_rpres != 0)

    let withRpres = HostBridgeTelemetry(
      version: "0.1.0",
      buildConfig: "Debug",
      moduleCount: 16,
      cpuBrand: "Apple Silicon",
      pageSizeBytes: 16_384,
      cacheLineBytes: 128,
      perfLevelCount: 3,
      physicalCPUCount: 12,
      memorySizeBytes: 16 * 1024 * 1024 * 1024,
      hasFeatLSE: true,
      hasFeatLSE2: true,
      hasFeatCRC32: true,
      hasFeatFRINTTS: true,
      hasFeatAFP: true,
      hasFeatCSSC: true,
      hasFeatRPRES: true,
      jitWriteProtectSupported: true
    )
    let withoutRpres = HostBridgeTelemetry(
      version: "0.1.0",
      buildConfig: "Debug",
      moduleCount: 16,
      cpuBrand: "Apple Silicon",
      pageSizeBytes: 16_384,
      cacheLineBytes: 128,
      perfLevelCount: 2,
      physicalCPUCount: 8,
      memorySizeBytes: 16 * 1024 * 1024 * 1024,
      hasFeatLSE: true,
      hasFeatLSE2: true,
      hasFeatCRC32: true,
      hasFeatFRINTTS: true,
      hasFeatAFP: false,
      hasFeatCSSC: false,
      hasFeatRPRES: false,
      jitWriteProtectSupported: true
    )
    XCTAssertTrue(HardwareDiagnosticsView.isaSummary(for: withRpres).contains("FEAT_RPRES"))
    XCTAssertFalse(HardwareDiagnosticsView.isaSummary(for: withoutRpres).contains("FEAT_RPRES"))
  }

  // MARK: - 2. [P1-HID-01] 0%–25% Anti-Drift Deadzones & C99 Bridge Setters

  func testDeadzoneC99BridgeSettersAndBounds() throws {
    let rawEngine = try XCTUnwrap(xello_engine_create())
    defer { xello_engine_destroy(rawEngine) }

    XCTAssertEqual(xello_engine_get_left_deadzone(rawEngine), 0)
    XCTAssertEqual(xello_engine_get_right_deadzone(rawEngine), 0)
    XCTAssertEqual(xello_engine_get_trigger_threshold(rawEngine), 0)

    XCTAssertEqual(
      xello_engine_set_left_deadzone_with_source(rawEngine, 3277, XELLO_CVAR_SOURCE_GLOBAL_CONFIG),
      0
    )
    XCTAssertEqual(
      xello_engine_set_right_deadzone_with_source(rawEngine, 4915, XELLO_CVAR_SOURCE_GLOBAL_CONFIG),
      0
    )
    XCTAssertEqual(
      xello_engine_set_trigger_threshold_with_source(rawEngine, 26, XELLO_CVAR_SOURCE_GLOBAL_CONFIG),
      0
    )
    XCTAssertEqual(xello_engine_get_left_deadzone(rawEngine), 3277)
    XCTAssertEqual(xello_engine_get_right_deadzone(rawEngine), 4915)
    XCTAssertEqual(xello_engine_get_trigger_threshold(rawEngine), 26)

    XCTAssertNotEqual(xello_engine_set_left_deadzone(nil, 0), 0)
    XCTAssertNotEqual(xello_engine_set_left_deadzone(rawEngine, 32_767), 0)
    XCTAssertNotEqual(xello_engine_set_right_deadzone(rawEngine, 32_767), 0)
    XCTAssertNotEqual(xello_engine_set_trigger_threshold(rawEngine, 256), 0)

    XCTAssertEqual(xello_engine_set_left_deadzone(rawEngine, 0), 0)
    XCTAssertEqual(xello_engine_set_right_deadzone(rawEngine, 0), 0)
    XCTAssertEqual(xello_engine_set_trigger_threshold(rawEngine, 0), 0)
  }

  @MainActor
  func testDeadzonePreferencesAndSessionScoping() async throws {
    let discDir = FileManager.default.temporaryDirectory
      .appendingPathComponent("xello-s13-dz-\(UUID().uuidString)", isDirectory: true)
    try SyntheticDiscFixtureBuilder.writeLoopingDisc(to: discDir)
    defer { try? FileManager.default.removeItem(at: discDir) }

    let session = try makeIsolatedSession()
    defer { session.shutdownSynchronously() }
    XCTAssertEqual(session.preferences.leftDeadzonePercent, 0)
    XCTAssertEqual(session.preferences.rightDeadzonePercent, 0)
    XCTAssertEqual(session.preferences.triggerThresholdPercent, 0)
    XCTAssertEqual(AppPreferences.stickRawThreshold(forPercent: 25), 8192)
    XCTAssertEqual(AppPreferences.triggerRawThreshold(forPercent: 25), 64)

    session.updateLeftDeadzonePercent(12)
    session.updateRightDeadzonePercent(99)
    session.updateTriggerThresholdPercent(-5)
    XCTAssertEqual(session.preferences.leftDeadzonePercent, 12)
    XCTAssertEqual(session.preferences.rightDeadzonePercent, 25)
    XCTAssertEqual(session.preferences.triggerThresholdPercent, 0)
    XCTAssertEqual(session.bridgeLeftDeadzone, AppPreferences.stickRawThreshold(forPercent: 12))
    XCTAssertEqual(session.bridgeRightDeadzone, AppPreferences.stickRawThreshold(forPercent: 25))
    XCTAssertEqual(session.bridgeTriggerThreshold, 0)

    session.launchPackage(at: discDir.path, titleID: 0x584D_0099, fallbackTitle: "Deadzone")
    try await SyntheticDiscFixtureBuilder.waitForRunning(session)
    XCTAssertEqual(session.sessionState, .running)
    session.updateLeftDeadzonePercent(20)
    session.updateTriggerThresholdPercent(15)
    XCTAssertEqual(session.effectiveLeftDeadzonePercent, 20)
    XCTAssertEqual(session.effectiveTriggerThresholdPercent, 15)
    XCTAssertEqual(session.preferences.leftDeadzonePercent, 12)
    XCTAssertEqual(session.preferences.triggerThresholdPercent, 0)
    XCTAssertEqual(session.bridgeLeftDeadzone, AppPreferences.stickRawThreshold(forPercent: 20))
    XCTAssertEqual(session.bridgeTriggerThreshold, AppPreferences.triggerRawThreshold(forPercent: 15))

    session.stop()
    try await SyntheticDiscFixtureBuilder.waitForStopped(session)
    XCTAssertEqual(session.effectiveLeftDeadzonePercent, 12)
    XCTAssertEqual(session.effectiveTriggerThresholdPercent, 0)
    XCTAssertEqual(session.bridgeLeftDeadzone, AppPreferences.stickRawThreshold(forPercent: 12))
    XCTAssertEqual(session.bridgeTriggerThreshold, 0)
    XCTAssertEqual(AccessibilityID.settingsLeftDeadzoneSlider, "settings.leftDeadzoneSlider")
    XCTAssertEqual(AccessibilityID.settingsRightDeadzoneSlider, "settings.rightDeadzoneSlider")
    XCTAssertEqual(
      AccessibilityID.settingsTriggerThresholdSlider,
      "settings.triggerThresholdSlider"
    )
  }

  // MARK: - 3. [P1-APP-03/04/06] & [P2-APP-01] Lifecycle Guards, Fault Banner & Polling

  @MainActor
  func testLaunchGuardFaultBannerDismissalAndIdleTelemetryPause() throws {
    let session = try makeIsolatedSession(autoStartTelemetry: true)
    defer { session.shutdownSynchronously() }

    // Idle with Settings & Diagnostics closed pauses 4 Hz polling ([P2-APP-01]).
    XCTAssertEqual(session.sessionState, .idle)
    XCTAssertFalse(session.shouldPollTelemetry)
    XCTAssertNil(session.telemetryTask)

    session.setSettingsPresented(true)
    XCTAssertTrue(session.shouldPollTelemetry)
    XCTAssertNotNil(session.telemetryTask)
    session.setSettingsPresented(false)
    XCTAssertFalse(session.shouldPollTelemetry)
    XCTAssertNil(session.telemetryTask)

    // Pre-launch inspection guard prevents telemetry from overwriting .loading with .idle ([P1-APP-03]).
    session.isPreparingLaunch = true
    session.sessionState = .loading
    session.refreshTelemetry()
    XCTAssertEqual(session.sessionState, .loading)
    session.isPreparingLaunch = false
    session.refreshTelemetry()
    XCTAssertEqual(session.sessionState, .idle)

    // Dismissed fault banner stays dismissed across telemetry ticks ([P1-APP-04]).
    session.hasSurfacedFaultForCurrentSession = true
    session.errorBannerMessage = nil
    session.refreshTelemetry()
    XCTAssertNil(session.errorBannerMessage)

    // User profiles overlay bridge API + null guard ([P1-APP-06]).
    let rawEngine = try XCTUnwrap(xello_engine_create())
    defer { xello_engine_destroy(rawEngine) }
    XCTAssertEqual(
      FileManager.default.temporaryDirectory.path.withCString {
        xello_engine_set_user_profiles_dir(rawEngine, $0)
      },
      0
    )
    XCTAssertEqual(xello_engine_set_user_profiles_dir(rawEngine, nil), 0)
    XCTAssertNotEqual(xello_engine_set_user_profiles_dir(nil, nil), 0)
  }

  // MARK: - 4. [P1-APP-07] Canonical 00000001 Save Path & Strict STFS Validation

  func testCanonical00000001SavePathTakesPriorityOverLegacySavesFolder() throws {
    let root = try makeTempDir(tag: "canonical-saves")
    let legacyRoot = root.appendingPathComponent("saves", isDirectory: true)
    let contentRoot = root.appendingPathComponent("content", isDirectory: true)
    let titleID = "4D5307F1"

    // Pre-existing empty legacy saves/<TitleID>/ must NEVER hijack preferredRevealURL.
    let legacyDir = legacyRoot.appendingPathComponent(titleID, isDirectory: true)
    try FileManager.default.createDirectory(at: legacyDir, withIntermediateDirectories: true)

    let beforeXam = SaveAndContentService.inspectSaveData(
      titleIDHex: titleID,
      savesRoot: legacyRoot,
      contentRoot: contentRoot
    )
    XCTAssertTrue(beforeXam.preferredRevealURL.path.hasSuffix("/0009000000000001/\(titleID)/00000001"))

    // Once real XAM saves exist under a profile XUID, preferredRevealURL resolves directly there.
    let xamSaveDir =
      contentRoot
      .appendingPathComponent("E0000123456789AB/\(titleID)/00000001", isDirectory: true)
    try FileManager.default.createDirectory(at: xamSaveDir, withIntermediateDirectories: true)
    try Data(repeating: 0xAB, count: 512).write(to: xamSaveDir.appendingPathComponent("hero.sav"))

    let afterXam = SaveAndContentService.inspectSaveData(
      titleIDHex: titleID,
      savesRoot: legacyRoot,
      contentRoot: contentRoot
    )
    XCTAssertTrue(afterXam.hasSaveData)
    XCTAssertEqual(afterXam.fileCount, 1)
    XCTAssertEqual(afterXam.preferredRevealURL.standardizedFileURL, xamSaveDir.standardizedFileURL)
  }

  func testStfsValidationRejectsSvodBadDescriptorTitleMismatchAndRoutesExactContentType() throws {
    let root = try makeTempDir(tag: "stfs-strict")
    let srcDir = root.appendingPathComponent("src", isDirectory: true)
    let contentRoot = root.appendingPathComponent("content", isDirectory: true)
    try FileManager.default.createDirectory(at: srcDir, withIntermediateDirectories: true)

    // 1. SVOD/GOD package (volume_type = 1 at 0x3A9) MUST be rejected.
    let svodURL = srcDir.appendingPathComponent("GOD_CONTAINER")
    try Self.makeStfsHeaderBytes(volumeType: 1).write(to: svodURL)
    XCTAssertThrowsError(try SaveAndContentService.inspectStfsHeader(at: svodURL)) { error in
      XCTAssertEqual(error as? SaveAndContentError, .unsupportedSvodPackage("GOD_CONTAINER"))
    }

    // 2. Bad descriptor_size != 0x24 at 0x379 MUST be rejected.
    let badDescURL = srcDir.appendingPathComponent("BAD_DESC")
    try Self.makeStfsHeaderBytes(descriptorSize: 0x20).write(to: badDescURL)
    XCTAssertThrowsError(try SaveAndContentService.inspectStfsHeader(at: badDescURL)) { error in
      XCTAssertEqual(error as? SaveAndContentError, .invalidStfsHeader("BAD_DESC"))
    }

    // 3. Mismatched TitleID MUST be rejected on install.
    let wrongTitleURL = srcDir.appendingPathComponent("OTHER_GAME_DLC")
    try Self.makeStfsHeaderBytes(titleID: 0x4D53_0919).write(to: wrongTitleURL)
    XCTAssertThrowsError(
      try SaveAndContentService.installStfsPackage(
        from: wrongTitleURL,
        titleIDHex: "4D530910",
        contentRoot: contentRoot
      )
    ) { error in
      XCTAssertEqual(
        error as? SaveAndContentError,
        .titleIDMismatch(packageTitleID: "4D530919", expectedTitleID: "4D530910")
      )
    }

    // 4. Non-000B0000 / non-00000002 contentType routes into its exact hex directory (never coerced to 00000002).
    let videoPackURL = srcDir.appendingPathComponent("BONUS_VIDEO")
    let videoBlob = Self.makeStfsHeaderBytes(
      contentType: 0x0009_0000,
      titleID: 0x4D53_0910,
      displayName: "Bonus Documentary"
    )
    try videoBlob.write(to: videoPackURL)
    let installed = try SaveAndContentService.installStfsPackage(
      from: videoPackURL,
      titleIDHex: "4D530910",
      contentRoot: contentRoot
    )
    XCTAssertEqual(installed.kind, .other)
    XCTAssertEqual(installed.contentTypeHex, "00090000")
    XCTAssertTrue(installed.path.path.contains("/0000000000000000/4D530910/00090000/"))
    XCTAssertFalse(installed.path.path.contains("/00000002/"))
  }

  // MARK: - 5. [P1-MAT-01] CompatibilityMatrixStore Alias Lookup

  func testCompatibilityMatrixStoreAliasLookup() {
    let toml = """
      [meta]
      schema_version = 1
      total_titles = 1
      target_playable_count = 1

      [[titles]]
      title_id = "43430840"
      alias_title_ids = ["5841144C"]
      name = "Resident Evil: Revelations 2"
      engine = "MT Framework 2.x"
      genre = "action_adventure"
      local_anchor = true
      status = "menus"
      stressors = ["pirs_stfs_relaunch"]
      """
    let snap = CompatibilityMatrixStore.parse(toml: toml)
    XCTAssertEqual(snap.entriesByTitleID.count, 1)
    XCTAssertEqual(snap.entry(forTitleIDHex: "43430840")?.name, "Resident Evil: Revelations 2")
    XCTAssertEqual(snap.entry(forTitleIDHex: "5841144C")?.titleIDHex, "43430840")
    XCTAssertEqual(snap.status(forTitleIDHex: "5841144c"), .menus)
  }
}
