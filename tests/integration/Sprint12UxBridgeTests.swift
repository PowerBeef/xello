// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import AppKit
import Foundation
import XCTest
import XelloBridge

@testable import XelloApp

nonisolated final class Sprint12UxBridgeTests: XCTestCase {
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
      .appendingPathComponent("xello-s12-\(tag)-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    tempDir = dir
    return dir
  }

  @MainActor
  private func makeIsolatedPreferences() -> AppPreferences {
    let suiteName = "com.xello.tests.s12.\(UUID().uuidString)"
    let defaults = UserDefaults(suiteName: suiteName) ?? .standard
    defaults.removePersistentDomain(forName: suiteName)
    return AppPreferences(defaults: defaults)
  }

  private static func makeSyntheticStfsBlob(
    magic: String,
    contentType: UInt32,
    titleID: UInt32,
    displayName: String
  ) -> Data {
    var bytes = [UInt8](repeating: 0, count: 0x520)
    let magicBytes = Array(magic.utf8)
    for (idx, byte) in magicBytes.prefix(4).enumerated() {
      bytes[idx] = byte
    }
    Self.storeBE32(&bytes, at: 0x344, contentType)
    Self.storeBE32(&bytes, at: 0x360, titleID)
    bytes[0x379] = 0x24  // Authentic STFS volume descriptor size (0x24); volume_type at 0x3A9 == 0
    var nameOffset = 0x411
    for unit in displayName.utf16 where nameOffset + 1 < 0x491 {
      bytes[nameOffset] = UInt8(truncatingIfNeeded: unit >> 8)
      bytes[nameOffset + 1] = UInt8(truncatingIfNeeded: unit)
      nameOffset += 2
    }
    return Data(bytes)
  }

  private static func storeBE32(_ bytes: inout [UInt8], at offset: Int, _ value: UInt32) {
    bytes[offset] = UInt8(truncatingIfNeeded: value >> 24)
    bytes[offset + 1] = UInt8(truncatingIfNeeded: value >> 16)
    bytes[offset + 2] = UInt8(truncatingIfNeeded: value >> 8)
    bytes[offset + 3] = UInt8(truncatingIfNeeded: value)
  }

  // MARK: - 1. CompatibilityMatrixStore Bundled TOML Parsing & Filtering

  func testCompatibilityMatrixStoreParsesBundledMatrixOffMain() async throws {
    let url = try XCTUnwrap(
      CompatibilityMatrixStore.resolveBundledMatrixURL(),
      "Expected COMPATIBILITY_MATRIX.toml in bundle or docs/."
    )
    let snapshot = await CompatibilityMatrixStore.load(from: url)

    XCTAssertEqual(snapshot.schemaVersion, 1)
    XCTAssertEqual(snapshot.totalTitles, 50)
    XCTAssertEqual(snapshot.targetPlayableCount, 40)
    XCTAssertEqual(snapshot.entriesByTitleID.count, 50)

    let halo4 = try XCTUnwrap(snapshot.entry(forTitleIDHex: "4D530919"))
    XCTAssertEqual(halo4.name, "Halo 4")
    XCTAssertEqual(halo4.engine, "Blam!")
    XCTAssertTrue(halo4.localAnchor)
    XCTAssertTrue(halo4.stressors.contains("multi_disc"))
    XCTAssertTrue(halo4.status.showsOnLibraryGrid)

    let diablo = try XCTUnwrap(snapshot.entry(forTitleIDHex: "394F07D4"))
    XCTAssertEqual(diablo.engine, "Blizzard Console")
    XCTAssertEqual(diablo.status, .inGame)
    XCTAssertTrue(diablo.status.showsOnLibraryGrid)

    let fez = try XCTUnwrap(snapshot.entry(forTitleIDHex: "584109C0"))
    XCTAssertEqual(fez.status, .inGame)
    XCTAssertTrue(fez.status.showsOnLibraryGrid)
    XCTAssertEqual(snapshot.entry(forTitleIDHex: "4D5307F1")?.status, .inGame)
    XCTAssertEqual(snapshot.entry(forTitleIDHex: "545407F8")?.status, .inGame)
    XCTAssertEqual(snapshot.entry(forTitleIDHex: "4D53085F")?.status, .menus)
    XCTAssertEqual(snapshot.entry(forTitleIDHex: "5841144C")?.titleIDHex, "43430840")

    let halo3 = try XCTUnwrap(snapshot.entry(forTitleIDHex: "4D5307E6"))
    XCTAssertEqual(halo3.status, .untested)
    XCTAssertFalse(halo3.status.showsOnLibraryGrid)
    XCTAssertEqual(snapshot.status(forTitleIDHex: "DEADBEEF"), .untested)
  }

  private static func makeLibraryItem(
    titleID: UInt32,
    titleIDHex: String,
    name: String,
    engine: String,
    discPaths: [String]
  ) -> LibraryGameItem {
    let discs = discPaths.enumerated().map { idx, path in
      GameDiscEntry(
        id: path,
        path: path,
        discNumber: UInt32(idx + 1),
        packageFormat: "xgd3",
        fileSizeBytes: 8_000_000_000
      )
    }
    return LibraryGameItem(
      id: titleIDHex,
      titleID: titleID,
      titleIDHex: titleIDHex,
      mediaIDHex: "11111111",
      titleName: name,
      primaryPath: discPaths[0],
      packageFormat: "xgd3",
      engineFamily: engine,
      defaultEdramMode: "auto",
      hasProfile: true,
      hasUserOverride: false,
      pdataFunctionCount: 100,
      totalSizeBytes: UInt64(discPaths.count) * 8_000_000_000,
      discs: discs,
      sourceFolderPath: "/tmp",
      lastPlayedDate: nil
    )
  }

  private static let sampleMatrixToml = """
    [meta]
    schema_version = 1
    total_titles = 2
    target_playable_count = 1

    [[titles]]
    title_id = "4D530919"
    name = "Halo 4"
    engine = "Blam!"
    genre = "shooter"
    local_anchor = true
    status = "playable"
    stressors = ["multi_disc"]

    [[titles]]
    title_id = "394F07D4"
    name = "Diablo III"
    engine = "Blizzard Console"
    genre = "rpg"
    local_anchor = true
    status = "in_game"
    stressors = ["6_thread_sync"]
    """

  @MainActor
  func testEmulatorSessionSidebarCompatibilityFiltering() throws {
    let capabilities = try HardwareCheck.probe()
    let session = EmulatorSession(
      probeResult: .success(capabilities),
      preferences: makeIsolatedPreferences(),
      autoStartTelemetry: false
    )
    defer { session.shutdownSynchronously() }
    session.compatibilityMatrix = CompatibilityMatrixStore.parse(toml: Self.sampleMatrixToml)

    let haloItem = Self.makeLibraryItem(
      titleID: 0x4D53_0919,
      titleIDHex: "4D530919",
      name: "Halo 4",
      engine: "Blam!",
      discPaths: ["/tmp/halo4_d1.iso", "/tmp/halo4_d2.iso"]
    )
    let diabloItem = Self.makeLibraryItem(
      titleID: 0x394F_07D4,
      titleIDHex: "394F07D4",
      name: "Diablo III",
      engine: "Blizzard Console",
      discPaths: ["/tmp/d3.iso"]
    )
    session.games = [haloItem, diabloItem]

    session.selectedCollection = .compatibility(.playable)
    XCTAssertEqual(session.filteredGames.map(\.titleIDHex), ["4D530919"])
    session.selectedCollection = .compatibility(.inGame)
    XCTAssertEqual(session.filteredGames.map(\.titleIDHex), ["394F07D4"])
    session.selectedCollection = .compatibility(.booting)
    XCTAssertTrue(session.filteredGames.isEmpty)

    session.launchedGame = haloItem
    session.activeDiscPath = "/tmp/halo4_d2.iso"
    XCTAssertEqual(session.activeGame?.isMultiDisc, true)
    XCTAssertEqual(session.activeDiscNumber, 2)
    XCTAssertFalse(session.isPausedOverlayMounted)
  }

  // MARK: - 2. SaveAndContentService (Temp Dirs Only, Zero Mutation of Source / games/)

  func testSaveDataInspectionAndAtomicZipBackup() throws {
    let root = try makeTempDir(tag: "saves")
    let savesRoot = root.appendingPathComponent("saves", isDirectory: true)
    let contentRoot = root.appendingPathComponent("content", isDirectory: true)
    let titleID = "4D530919"

    let empty = SaveAndContentService.inspectSaveData(
      titleIDHex: titleID,
      savesRoot: savesRoot,
      contentRoot: contentRoot
    )
    XCTAssertFalse(empty.hasSaveData)
    XCTAssertEqual(empty.fileCount, 0)
    XCTAssertEqual(empty.totalBytes, 0)

    let titleSaveDir = try SaveAndContentService.canonicalSaveDirectoryURL(
      titleIDHex: titleID, contentRoot: contentRoot
    )
    try FileManager.default.createDirectory(at: titleSaveDir, withIntermediateDirectories: true)
    let saveFile = titleSaveDir.appendingPathComponent("campaign_slot0.sav")
    let payload = Data(repeating: 0x5A, count: 4096)
    try payload.write(to: saveFile)

    let populated = SaveAndContentService.inspectSaveData(
      titleIDHex: titleID, savesRoot: savesRoot, contentRoot: contentRoot
    )
    XCTAssertTrue(populated.hasSaveData)
    XCTAssertEqual(populated.preferredRevealURL.standardizedFileURL, titleSaveDir.standardizedFileURL)
    XCTAssertEqual(populated.fileCount, 1)
    XCTAssertEqual(populated.totalBytes, 4096)
    XCTAssertNotNil(populated.lastModified)

    let backupZip = root.appendingPathComponent("exports/halo4_backup.zip")
    try SaveAndContentService.exportSaveBackup(summary: populated, to: backupZip)
    XCTAssertTrue(FileManager.default.fileExists(atPath: backupZip.path))
    let zipData = try Data(contentsOf: backupZip)
    XCTAssertGreaterThan(zipData.count, 32)
    XCTAssertEqual(zipData[0], 0x50)  // 'P'
    XCTAssertEqual(zipData[1], 0x4B)  // 'K'
    // Original save file remains untouched.
    XCTAssertEqual(try Data(contentsOf: saveFile), payload)
  }

  private struct SyntheticDlcSources {
    let dlcURL: URL
    let dlcBlob: Data
    let tuURL: URL
    let tuBlob: Data
    let bogusURL: URL
  }

  private func writeSyntheticDlcSources(
    in sourceDir: URL,
    titleID: UInt32
  ) throws -> SyntheticDlcSources {
    let dlcURL = sourceDir.appendingPathComponent("CARPACK_01")
    let dlcBlob = Self.makeSyntheticStfsBlob(
      magic: "LIVE",
      contentType: 0x0000_0002,
      titleID: titleID,
      displayName: "Motorsport Track Pack"
    )
    try dlcBlob.write(to: dlcURL)

    let tuURL = sourceDir.appendingPathComponent("TU_00000001")
    let tuBlob = Self.makeSyntheticStfsBlob(
      magic: "PIRS",
      contentType: 0x000B_0000,
      titleID: titleID,
      displayName: "Title Update 4"
    )
    try tuBlob.write(to: tuURL)

    let bogusURL = sourceDir.appendingPathComponent("not_stfs.bin")
    try Data("INVALID_MAGIC_BYTES".utf8).write(to: bogusURL)
    return SyntheticDlcSources(
      dlcURL: dlcURL,
      dlcBlob: dlcBlob,
      tuURL: tuURL,
      tuBlob: tuBlob,
      bogusURL: bogusURL
    )
  }

  private func writeDiscEmbeddedDlc(
    in discDir: URL,
    titleIDHex: String,
    titleID: UInt32
  ) throws {
    let discDlcDir =
      discDir
      .appendingPathComponent("Content/0000000000000000/\(titleIDHex)/00000002", isDirectory: true)
    try FileManager.default.createDirectory(at: discDlcDir, withIntermediateDirectories: true)
    let discBonus = Self.makeSyntheticStfsBlob(
      magic: "CON ",
      contentType: 0x0000_0002,
      titleID: titleID,
      displayName: "Disc 2 Bonus Cars"
    )
    try discBonus.write(to: discDlcDir.appendingPathComponent("BONUS_DISC2"))
  }

  func testStfsValidationDlcAndTitleUpdateInstallPreservesSource() throws {
    let root = try makeTempDir(tag: "dlc")
    let sourceDir = root.appendingPathComponent("readonly_source", isDirectory: true)
    let contentRoot = root.appendingPathComponent("app_support_content", isDirectory: true)
    let discDir = root.appendingPathComponent("extracted_disc", isDirectory: true)
    try FileManager.default.createDirectory(at: sourceDir, withIntermediateDirectories: true)

    let titleIDHex = "4D530910"
    let titleID: UInt32 = 0x4D53_0910
    let sources = try writeSyntheticDlcSources(in: sourceDir, titleID: titleID)

    XCTAssertThrowsError(
      try SaveAndContentService.installStfsPackage(
        from: sources.bogusURL,
        titleIDHex: titleIDHex,
        contentRoot: contentRoot
      )
    ) { error in
      XCTAssertEqual(error as? SaveAndContentError, .invalidStfsHeader("not_stfs.bin"))
    }

    let installedDlc = try SaveAndContentService.installStfsPackage(
      from: sources.dlcURL,
      titleIDHex: titleIDHex,
      contentRoot: contentRoot
    )
    XCTAssertEqual(installedDlc.kind, .dlc)
    XCTAssertEqual(installedDlc.magicTag, "LIVE")
    XCTAssertEqual(installedDlc.displayName, "Motorsport Track Pack")
    XCTAssertTrue(installedDlc.path.path.contains("/0000000000000000/\(titleIDHex)/00000002/"))

    let installedTu = try SaveAndContentService.installStfsPackage(
      from: sources.tuURL,
      titleIDHex: titleIDHex,
      contentRoot: contentRoot
    )
    XCTAssertEqual(installedTu.kind, .titleUpdate)
    XCTAssertEqual(installedTu.magicTag, "PIRS")
    XCTAssertEqual(installedTu.displayName, "Title Update 4")
    XCTAssertTrue(installedTu.path.path.contains("/0000000000000000/\(titleIDHex)/000B0000/"))

    XCTAssertEqual(try Data(contentsOf: sources.dlcURL), sources.dlcBlob)
    XCTAssertEqual(try Data(contentsOf: sources.tuURL), sources.tuBlob)

    try writeDiscEmbeddedDlc(in: discDir, titleIDHex: titleIDHex, titleID: titleID)
    let summary = SaveAndContentService.inspectInstalledContent(
      titleIDHex: titleIDHex,
      discPaths: [discDir.path],
      contentRoot: contentRoot
    )
    XCTAssertEqual(summary.dlcPackages.count, 1)
    XCTAssertEqual(summary.titleUpdatePackages.count, 1)
    XCTAssertEqual(summary.discEmbeddedDlcCount, 1)
    XCTAssertEqual(summary.totalInstalledCount, 2)
  }

  // MARK: - 3. XelloNetworkTelemetry, NeuralOpticalFlow & Rumble Test Bridge Round-Trips

  @MainActor
  func testNetworkTelemetryNeuralOpticalFlowAndRumbleBridge() throws {
    let capabilities = try HardwareCheck.probe()
    let prefs = makeIsolatedPreferences()
    let session = EmulatorSession(
      probeResult: .success(capabilities),
      preferences: prefs,
      autoStartTelemetry: false
    )
    defer { session.shutdownSynchronously() }

    // Network telemetry round-trip (Offline -> System Link -> Offline).
    session.updateNetworkMode(.offline)
    XCTAssertEqual(session.networkTelemetry.mode, .offline)
    XCTAssertEqual(session.networkTelemetry.serviceType, "_xello-syslink._udp")
    XCTAssertEqual(session.networkTelemetry.localIPv4Text, "127.0.0.1")

    session.updateNetworkMode(.systemLink)
    XCTAssertEqual(session.networkTelemetry.mode, .systemLink)
    XCTAssertEqual(session.networkTelemetry.systemLinkPort, 3074)
    XCTAssertEqual(session.networkTelemetry.serviceType, "_xello-syslink._udp")
    session.updateNetworkMode(.offline)

    // Neural Optical Flow opt-in default, toggle, and bridge readback.
    XCTAssertFalse(session.preferences.neuralOpticalFlowEnabled)
    session.updateNeuralOpticalFlow(true)
    XCTAssertTrue(session.preferences.neuralOpticalFlowEnabled)
    XCTAssertTrue(session.bridgeNeuralOpticalFlowEnabled)
    XCTAssertTrue(session.performanceTelemetry.neuralOpticalFlowEnabled)

    session.updateNeuralOpticalFlow(false)
    XCTAssertFalse(session.preferences.neuralOpticalFlowEnabled)
    XCTAssertFalse(session.bridgeNeuralOpticalFlowEnabled)
    XCTAssertFalse(session.performanceTelemetry.neuralOpticalFlowEnabled)

    // Controller rumble test pulse on Slot 0 succeeds and tears down cleanly.
    XCTAssertTrue(session.testControllerRumble(userIndex: 0))
    XCTAssertNotNil(session.rumbleTestFeedback)
    XCTAssertFalse(session.testControllerRumble(userIndex: 9))

    // Null guards on raw C99 functions.
    var rawNet = XelloNetworkTelemetry()
    XCTAssertNotEqual(xello_engine_get_network_telemetry(nil, &rawNet), 0)
    XCTAssertNotEqual(xello_engine_set_neural_optical_flow(nil, 1), 0)
    XCTAssertEqual(xello_engine_get_neural_optical_flow(nil), 0)
    XCTAssertNotEqual(xello_engine_test_controller_rumble(nil, 0), 0)
  }

  // MARK: - 4. Sprint #12 Exact Accessibility Identifier Contract

  func testSprint12AccessibilityIdentifierContract() {
    // All 20 mandatory core identifiers remain intact.
    XCTAssertEqual(AccessibilityID.allMandatory.count, 20)
    XCTAssertEqual(Set(AccessibilityID.allMandatory).count, 20)

    // All 7 new Sprint #12 accessibility identifiers match the exact agreed contract.
    XCTAssertEqual(AccessibilityID.settingsNeuralOpticalFlowToggle, "settings.neuralOpticalFlowToggle")
    XCTAssertEqual(AccessibilityID.settingsSystemLinkStatus, "settings.systemLinkStatus")
    XCTAssertEqual(AccessibilityID.settingsTestRumbleButton, "settings.testRumbleButton")
    XCTAssertEqual(AccessibilityID.hudSwapDiscButton, "hud.swapDiscButton")
    XCTAssertEqual(AccessibilityID.inspectorSaveDataSection, "inspector.saveDataSection")
    XCTAssertEqual(AccessibilityID.inspectorDlcUpdatesSection, "inspector.dlcUpdatesSection")
    XCTAssertEqual(AccessibilityID.libraryCompatBadge, "library.compatBadge")
    XCTAssertEqual(AccessibilityID.libraryCompatBadge(titleIDHex: "4d530919"), "library.compatBadge.4D530919")
  }
}

extension Sprint12UxBridgeTests {
  // MARK: - 5. Sprint #12 Wave 2 Security, Accessibility & Concurrency Hardening

  func testTitleIDPathTraversalRejectedAcrossSaveAndContentService() throws {
    let root = try makeTempDir(tag: "sec-traversal")
    let savesRoot = root.appendingPathComponent("saves", isDirectory: true)
    let contentRoot = root.appendingPathComponent("content", isDirectory: true)
    let sourceDir = root.appendingPathComponent("source", isDirectory: true)
    try FileManager.default.createDirectory(at: sourceDir, withIntermediateDirectories: true)

    let validStfsURL = sourceDir.appendingPathComponent("VALID_DLC")
    let validBlob = Self.makeSyntheticStfsBlob(
      magic: "LIVE",
      contentType: 0x0000_0002,
      titleID: 0x4D53_0910,
      displayName: "Valid Pack"
    )
    try validBlob.write(to: validStfsURL)

    for badID in ["../../AB", "../4D530", "00000000", "4D53091G", "SHORT", ""] {
      assertInvalidTitleID(badID, content: contentRoot, validStfs: validStfsURL)
    }

    let craftedSummary = TitleSaveDataSummary(
      titleIDHex: "../../AB",
      saveDirectory: sourceDir,
      xamSaveDirectories: [],
      fileCount: 1,
      totalBytes: 128,
      lastModified: Date()
    )
    let outZip = root.appendingPathComponent("traversal.zip")
    XCTAssertThrowsError(
      try SaveAndContentService.exportSaveBackup(summary: craftedSummary, to: outZip)
    ) { XCTAssertEqual($0 as? SaveAndContentError, .invalidTitleID) }

    let safeInspect = SaveAndContentService.inspectSaveData(
      titleIDHex: "../../AB",
      savesRoot: savesRoot,
      contentRoot: contentRoot
    )
    XCTAssertFalse(safeInspect.hasSaveData)
    XCTAssertEqual(safeInspect.titleIDHex, "00000000")
  }

  private func assertInvalidTitleID(
    _ badID: String,
    content: URL,
    validStfs: URL
  ) {
    let checks: [() throws -> Void] = [
      { _ = try SaveAndContentService.validateTitleIDHex(badID) },
      { _ = try SaveAndContentService.saveDirectoryURL(titleIDHex: badID, contentRoot: content) },
      {
        _ = try SaveAndContentService.installedContentDirectoryURL(
          titleIDHex: badID,
          kind: .dlc,
          contentRoot: content
        )
      },
      {
        _ = try SaveAndContentService.installStfsPackage(
          from: validStfs,
          titleIDHex: badID,
          contentRoot: content
        )
      },
    ]
    for check in checks {
      XCTAssertThrowsError(try check()) {
        XCTAssertEqual($0 as? SaveAndContentError, .invalidTitleID)
      }
    }
  }

  func testSymlinkSourceAndTruncatedStfsHeaderRejected() throws {
    let root = try makeTempDir(tag: "sec-stfs")
    let sourceDir = root.appendingPathComponent("source", isDirectory: true)
    let contentRoot = root.appendingPathComponent("content", isDirectory: true)
    try FileManager.default.createDirectory(at: sourceDir, withIntermediateDirectories: true)

    let realDlcURL = sourceDir.appendingPathComponent("REAL_DLC")
    let realBlob = Self.makeSyntheticStfsBlob(
      magic: "LIVE",
      contentType: 0x0000_0002,
      titleID: 0x4D53_0910,
      displayName: "Real Pack"
    )
    try realBlob.write(to: realDlcURL)

    let symlinkURL = sourceDir.appendingPathComponent("SYMLINK_DLC")
    try FileManager.default.createSymbolicLink(at: symlinkURL, withDestinationURL: realDlcURL)
    XCTAssertThrowsError(
      try SaveAndContentService.installStfsPackage(
        from: symlinkURL,
        titleIDHex: "4D530910",
        contentRoot: contentRoot
      )
    ) { XCTAssertEqual($0 as? SaveAndContentError, .sourceNotReadable("SYMLINK_DLC")) }
    XCTAssertThrowsError(try SaveAndContentService.inspectStfsHeader(at: symlinkURL)) {
      XCTAssertEqual($0 as? SaveAndContentError, .sourceNotReadable("SYMLINK_DLC"))
    }
    XCTAssertFalse(FileManager.default.fileExists(atPath: contentRoot.path))

    let tiny4URL = sourceDir.appendingPathComponent("TINY_4B")
    try Data("LIVE".utf8).write(to: tiny4URL)
    XCTAssertThrowsError(try SaveAndContentService.inspectStfsHeader(at: tiny4URL)) {
      XCTAssertEqual($0 as? SaveAndContentError, .invalidStfsHeader("TINY_4B"))
    }
    XCTAssertThrowsError(
      try SaveAndContentService.installStfsPackage(
        from: tiny4URL,
        titleIDHex: "4D530910",
        contentRoot: contentRoot
      )
    ) { XCTAssertEqual($0 as? SaveAndContentError, .invalidStfsHeader("TINY_4B")) }

    var shortBytes: [UInt8] = [0x43, 0x4F, 0x4E, 0x20]
    shortBytes.append(contentsOf: repeatElement(0, count: 0x35F))
    let boundaryURL = sourceDir.appendingPathComponent("TRUNC_363")
    try Data(shortBytes).write(to: boundaryURL)
    XCTAssertThrowsError(try SaveAndContentService.inspectStfsHeader(at: boundaryURL)) {
      XCTAssertEqual($0 as? SaveAndContentError, .invalidStfsHeader("TRUNC_363"))
    }
  }

  @MainActor
  func testViewportAccessibilityPrivacyManifestAndStaleCallbackGuard() throws {
    let viewport = MetalViewportNSView(frame: NSRect(x: 0, y: 0, width: 640, height: 360))
    XCTAssertTrue(viewport.isAccessibilityElement())
    XCTAssertEqual(viewport.accessibilityIdentifier(), AccessibilityID.viewportMetalHost)
    XCTAssertEqual(viewport.accessibilityRole(), .group)

    let capabilities = try HardwareCheck.probe()
    let session = EmulatorSession(
      probeResult: .success(capabilities),
      preferences: makeIsolatedPreferences(),
      autoStartTelemetry: false
    )
    defer { session.shutdownSynchronously() }
    XCTAssertEqual(session.sessionState, .idle)
    session.applyEngineStateTransition(.running)
    XCTAssertEqual(session.sessionState, .idle)
    XCTAssertFalse(session.isPausedOverlayMounted)

    let repoRoot = URL(fileURLWithPath: #filePath)
      .deletingLastPathComponent()
      .deletingLastPathComponent()
      .deletingLastPathComponent()
    let privacyURL = repoRoot.appendingPathComponent("app/PrivacyInfo.xcprivacy")
    let rawPlist = try Data(contentsOf: privacyURL)
    let parsed = try XCTUnwrap(
      try PropertyListSerialization.propertyList(from: rawPlist, options: 0, format: nil)
        as? [String: Any]
    )
    XCTAssertEqual(parsed["NSPrivacyTracking"] as? Bool, false)
    let apiTypes = try XCTUnwrap(parsed["NSPrivacyAccessedAPITypes"] as? [[String: Any]])
    XCTAssertEqual(apiTypes.count, 3)
  }
}
