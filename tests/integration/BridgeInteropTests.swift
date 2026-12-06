// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation
import Metal
import XCTest
import XelloBridge

@testable import XelloApp

nonisolated final class BridgeInteropTests: XCTestCase {
  func testBridgeVersionAndModuleCount() {
    let version = xello_version_string().map(String.init(cString:))
    let buildConfig = xello_build_config_string().map(String.init(cString:))

    XCTAssertNotNil(version)
    XCTAssertFalse(version?.isEmpty ?? true)
    XCTAssertNotNil(buildConfig)
    XCTAssertFalse(buildConfig?.isEmpty ?? true)
    XCTAssertEqual(xello_module_count(), 16)
  }

  func testBridgeEngineLifecycle() {
    let rawEngine = xello_engine_create()
    XCTAssertNotNil(rawEngine)
    xello_engine_destroy(rawEngine)

    guard let handle = XelloEngineHandle() else {
      XCTFail("Expected XelloEngineHandle() to create a valid XelloEngine instance.")
      return
    }
    _ = consume handle
  }

  func testHostTelemetryAppleSiliconInvariants() {
    var raw = XelloHostTelemetry()
    let status = xello_query_host_telemetry(&raw)
    XCTAssertEqual(status, 0)
    XCTAssertEqual(raw.page_size_bytes, 16_384)
    XCTAssertEqual(raw.cache_line_bytes, 128)
    XCTAssertGreaterThanOrEqual(raw.perf_level_count, 2)
    XCTAssertGreaterThanOrEqual(raw.physical_cpu_count, 1)
    XCTAssertGreaterThan(raw.memory_size_bytes, 0)
    XCTAssertEqual(raw.has_feat_lse, 1)
    XCTAssertEqual(raw.has_feat_crc32, 1)
    XCTAssertEqual(raw.has_feat_frintts, 1)
    XCTAssertEqual(raw.jit_write_protect_supported, 1)

    let cpuBrand = withUnsafeBytes(of: raw.cpu_brand) { buffer -> String in
      if buffer.contains(0), let base = buffer.baseAddress {
        return String(cString: base.assumingMemoryBound(to: CChar.self))
      }
      return ""
    }
    XCTAssertFalse(cpuBrand.isEmpty)
  }

  func testMetal41HardwareFloorAndShaderLibrary() throws {
    let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
    XCTAssertTrue(
      device.supportsFamily(.apple9),
      "Host GPU must satisfy hard minimum MTLGPUFamilyApple9 (M3+)."
    )
    XCTAssertTrue(
      device.supportsFamily(.metal4),
      "Host GPU must satisfy hard minimum MTLGPUFamilyMetal4."
    )

    let capabilities = try HardwareCheck.probe(device: device, bundle: .main)
    XCTAssertTrue(capabilities.meetsMinimumFloor)
    XCTAssertTrue(capabilities.shaderLibraryLoaded)
    XCTAssertTrue(capabilities.hasPresentBlitVertex)
    XCTAssertTrue(capabilities.hasPresentBlitFragment)
    XCTAssertEqual(capabilities.telemetry.moduleCount, 16)
    XCTAssertTrue(capabilities.telemetry.jitWriteProtectSupported)

    let summary =
      "Verified \(capabilities.deviceName) | tier=\(capabilities.gpuTierDescription) "
      + "| apple10=\(capabilities.supportsApple10) apple11=\(capabilities.supportsApple11) "
      + "| afp=\(capabilities.telemetry.hasFeatAFP) cssc=\(capabilities.telemetry.hasFeatCSSC) "
      + "| rpres=\(capabilities.telemetry.hasFeatRPRES) "
      + "| topology=\(capabilities.telemetry.coreTopologyDescription)"
    XCTAssertFalse(summary.isEmpty)
  }

  func testPhase6AudioBridgeAPIs() throws {
    let engine = try XCTUnwrap(xello_engine_create())
    defer { xello_engine_destroy(engine) }

    var audioTelem = XelloAudioTelemetry()
    XCTAssertEqual(xello_engine_get_audio_telemetry(engine, &audioTelem), 0)
    XCTAssertEqual(audioTelem.xma_muted_contexts, 0)
    XCTAssertLessThanOrEqual(audioTelem.latency_ms, 10.67)
    XCTAssertGreaterThan(audioTelem.hardware_buffer_frames, 0)

    XCTAssertEqual(xello_engine_set_audio_muted(engine, 1), 0)
    XCTAssertEqual(xello_engine_get_audio_telemetry(engine, &audioTelem), 0)
    XCTAssertEqual(audioTelem.muted, 1)

    XCTAssertEqual(xello_engine_set_audio_muted(engine, 0), 0)
    XCTAssertEqual(xello_engine_set_audio_force_stereo(engine, 1), 0)
    XCTAssertEqual(xello_engine_get_audio_telemetry(engine, &audioTelem), 0)
    XCTAssertEqual(audioTelem.muted, 0)
    XCTAssertEqual(audioTelem.force_stereo, 1)
    XCTAssertEqual(xello_engine_set_audio_force_stereo(engine, 0), 0)

    XCTAssertNotEqual(xello_engine_get_audio_telemetry(nil, &audioTelem), 0)
    XCTAssertNotEqual(xello_engine_set_audio_muted(nil, 1), 0)
    XCTAssertNotEqual(xello_engine_set_audio_force_stereo(nil, 1), 0)
  }

  func testPhase6InputAndGuideButtonBridgeAPIs() throws {
    let engine = try XCTUnwrap(xello_engine_create())
    defer { xello_engine_destroy(engine) }

    var inputTelem = XelloInputTelemetry()
    XCTAssertEqual(xello_engine_get_input_telemetry(engine, &inputTelem), 0)
    XCTAssertGreaterThanOrEqual(inputTelem.connected_controllers, 1)
    XCTAssertEqual(inputTelem.keyboard_fallback_enabled, 1)
    XCTAssertLessThan(inputTelem.poll_max_us, 4_000.0)

    var ctrlInfo = XelloControllerInfo()
    XCTAssertEqual(xello_engine_get_controller_info(engine, 0, &ctrlInfo), 0)
    XCTAssertEqual(ctrlInfo.user_index, 0)
    XCTAssertEqual(ctrlInfo.connected, 1)
    let vendorName = withUnsafeBytes(of: ctrlInfo.vendor_name) { buffer -> String in
      if buffer.contains(0), let base = buffer.baseAddress {
        return String(cString: base.assumingMemoryBound(to: CChar.self))
      }
      return ""
    }
    XCTAssertFalse(vendorName.isEmpty)
    XCTAssertNotEqual(xello_engine_get_controller_info(engine, 99, &ctrlInfo), 0)

    let guideAction = xello_engine_query_guide_button_action(engine)
    let validActions: [UInt32] = [
      XELLO_GUIDE_BUTTON_ACTION_UNKNOWN.rawValue,
      XELLO_GUIDE_BUTTON_ACTION_SYSTEM_DEFAULT.rawValue,
      XELLO_GUIDE_BUTTON_ACTION_DEFER_TO_APP.rawValue,
      XELLO_GUIDE_BUTTON_ACTION_DISABLED.rawValue,
    ]
    XCTAssertTrue(validActions.contains(guideAction.rawValue))
    XCTAssertNotEqual(xello_engine_get_input_telemetry(nil, &inputTelem), 0)
    XCTAssertEqual(
      xello_engine_query_guide_button_action(nil).rawValue,
      XELLO_GUIDE_BUTTON_ACTION_UNKNOWN.rawValue
    )
  }

  func testPhase6GuideButtonCallbackAndNullGuards() throws {
    let engine = try XCTUnwrap(xello_engine_create())
    defer { xello_engine_destroy(engine) }

    var ctrlInfo = XelloControllerInfo()
    XCTAssertEqual(xello_engine_get_controller_info(engine, 0, &ctrlInfo), 0)

    final class GuideEventTracker: @unchecked Sendable {
      var pressCount: Int32 = 0
      var releaseCount: Int32 = 0
      var lastUserIndex: UInt32 = 99
    }
    let tracker = GuideEventTracker()
    let rawContext = Unmanaged.passUnretained(tracker).toOpaque()
    let guideCallback: XelloGuideButtonCallback = { userIndex, pressed, userData in
      guard let ptr = userData else { return }
      let box = Unmanaged<GuideEventTracker>.fromOpaque(ptr).takeUnretainedValue()
      box.lastUserIndex = userIndex
      if pressed != 0 {
        box.pressCount += 1
      } else {
        box.releaseCount += 1
      }
    }

    XCTAssertEqual(xello_engine_set_guide_button_callback(engine, guideCallback, rawContext), 0)
    XCTAssertEqual(xello_engine_set_keyboard_key(engine, 0x06, 1), 0)
    XCTAssertEqual(xello_engine_set_keyboard_key(engine, 0x06, 0), 0)
    XCTAssertEqual(xello_engine_set_keyboard_key(engine, 0x35, 1), 0)
    XCTAssertEqual(xello_engine_set_keyboard_key(engine, 0x35, 0), 0)
    if ctrlInfo.controller_kind == 6 {
      XCTAssertEqual(tracker.lastUserIndex, 0)
      XCTAssertEqual(tracker.pressCount, 1)
      XCTAssertEqual(tracker.releaseCount, 1)
    }

    XCTAssertEqual(xello_engine_set_guide_button_callback(engine, nil, nil), 0)
    var errBuf = [CChar](repeating: 0, count: 128)
    XCTAssertNotEqual(
      xello_engine_open_guide_button_settings(nil, &errBuf, UInt32(errBuf.count)),
      0
    )
    XCTAssertNotEqual(xello_engine_set_keyboard_key(nil, 0x06, 1), 0)
    XCTAssertNotEqual(xello_engine_set_guide_button_callback(nil, nil, nil), 0)
  }

  func testPhase8PerformanceBridgeAPIs() throws {
    let engine = try XCTUnwrap(xello_engine_create())
    defer { xello_engine_destroy(engine) }

    var perf = XelloPerformanceTelemetry()
    XCTAssertEqual(xello_engine_get_performance_telemetry(engine, &perf), 0)
    XCTAssertEqual(perf.aot_enabled, 1)
    XCTAssertEqual(perf.aot_gameplay_wx_toggles, 0)

    XCTAssertEqual(xello_engine_set_upscaler_mode(engine, XELLO_UPSCALER_MODE_NONE), 0)
    XCTAssertEqual(xello_engine_set_frame_interpolation(engine, 1), 0)
    XCTAssertEqual(xello_engine_set_hdr_edr(engine, 0), 0)
    XCTAssertEqual(xello_engine_set_target_fps(engine, 60), 0)
    XCTAssertEqual(xello_engine_get_performance_telemetry(engine, &perf), 0)
    XCTAssertEqual(perf.upscaler_mode, UInt8(XELLO_UPSCALER_MODE_NONE.rawValue))
    XCTAssertEqual(perf.frame_interpolation_enabled, 1)
    XCTAssertEqual(perf.hdr_edr_enabled, 0)
    XCTAssertEqual(perf.target_fps, 60)

    XCTAssertNotEqual(xello_engine_get_performance_telemetry(nil, &perf), 0)
    XCTAssertNotEqual(xello_engine_set_target_fps(engine, 999), 0)
    XCTAssertNotEqual(xello_engine_attach_metal_layer(nil, nil), 0)
    XCTAssertNotEqual(xello_engine_detach_metal_layer(nil), 0)
  }

  func testBug16LazyEngineCreateIsLightweightAndIdleSafe() throws {
    let start = CFAbsoluteTimeGetCurrent()
    let engine = try XCTUnwrap(xello_engine_create())
    let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1_000.0
    defer { xello_engine_destroy(engine) }

    XCTAssertLessThan(
      elapsedMs,
      50.0,
      "xello_engine_create() must defer heavy 512 MiB UMA + Metal + AUHAL init off @MainActor."
    )
    XCTAssertEqual(xello_engine_get_session_state(engine), XELLO_SESSION_IDLE)

    XCTAssertEqual(
      xello_engine_set_readback_mode_with_source(
        engine,
        XELLO_READBACK_MODE_FAST,
        XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE
      ),
      0
    )
    XCTAssertEqual(xello_engine_get_readback_mode(engine), XELLO_READBACK_MODE_FAST)
    XCTAssertEqual(
      xello_engine_set_readback_mode_with_source(
        engine,
        XELLO_READBACK_MODE_AUTO,
        XELLO_CVAR_SOURCE_GLOBAL_CONFIG
      ),
      0
    )
  }

  private static let sampleMultiSectionToml = """
    title_name = "Halo 4"
    title_id = "4D530919"
    notes = \"\"\"Blam! Engine:
    - Multi-disc test\"\"\"

    [engine]
    family = "Blam!"
    developer = "343 Industries"

    [multi_disc]
    disc_count = 2
    pairing_mode = "install_content_disc"

    [cvars.gpu]
    edram_mode = "auto"
    readback_mode = "fast"
    metalfx_mode = "spatial"
    edr_enabled = true

    [cvars.memory]
    protect_zero = true
    scribble_heap = true

    [cvars.xam]
    license_mask = -1

    [cvars.apu]
    force_stereo = false
    """

  func testBug15NonDestructiveQuickOverridesPreserveSectionsAndCanonicalKeys() {
    let extracted = ProfileTomlService.extractQuickOverrides(from: Self.sampleMultiSectionToml)
    XCTAssertEqual(
      extracted,
      ProfileQuickOverrides(
        edramMode: "auto", upscaler: "spatial", hdrEdr: "true", protectZero: "true", forceStereo: "false"
      )
    )

    let updated = ProfileQuickOverrides(
      edramMode: "tier_b", upscaler: "temporal", hdrEdr: "false", protectZero: "false", forceStereo: "true"
    )
    let merged = ProfileTomlService.mergingQuickOverrides(
      updated, into: Self.sampleMultiSectionToml, titleName: "Halo 4", titleIDHex: "4D530919", engineFamily: "Blam!"
    )
    XCTAssertNil(ProfileTomlService.validateSyntax(merged, expectedTitleID: 0x4D53_0919))
    for expected in [
      "edram_mode = \"tier_b\"", "upscaler = \"temporal\"", "hdr_edr = false",
      "protect_zero = false", "force_stereo = true", "[multi_disc]", "disc_count = 2",
      "developer = \"343 Industries\"", "readback_mode = \"fast\"", "scribble_heap = true",
      "[cvars.xam]", "license_mask = -1",
    ] {
      XCTAssertTrue(merged.contains(expected), "Expected preserved/merged line '\(expected)'")
    }
    XCTAssertFalse(merged.contains("metalfx_mode"))
    XCTAssertFalse(merged.contains("edr_enabled"))
    XCTAssertEqual(ProfileTomlService.extractNotes(from: merged), "Blam! Engine:\n- Multi-disc test")

    let cleared = ProfileTomlService.mergingQuickOverrides(
      ProfileQuickOverrides(), into: merged, titleName: "Halo 4", titleIDHex: "4D530919", engineFamily: "Blam!"
    )
    XCTAssertNil(ProfileTomlService.validateSyntax(cleared, expectedTitleID: 0x4D53_0919))
    for omitted in ["hdr_edr", "protect_zero", "force_stereo"] {
      XCTAssertFalse(cleared.contains(omitted))
    }
    XCTAssertTrue(cleared.contains("readback_mode = \"fast\""))
  }

  @MainActor
  func testBug15ActiveSessionRuntimeOverrideAndDirectOpenProfileResolution() async throws {
    let dir = FileManager.default.temporaryDirectory
      .appendingPathComponent("xello-bug15-\(UUID().uuidString)", isDirectory: true)
    let userDir = dir.appendingPathComponent("user_profiles", isDirectory: true)
    let bundledDir = dir.appendingPathComponent("bundled_profiles", isDirectory: true)
    let discDir = dir.appendingPathComponent("disc", isDirectory: true)
    try FileManager.default.createDirectory(at: userDir, withIntermediateDirectories: true)
    try FileManager.default.createDirectory(at: bundledDir, withIntermediateDirectories: true)
    try SyntheticDiscFixtureBuilder.writeLoopingDisc(to: discDir)
    defer { try? FileManager.default.removeItem(at: dir) }

    try "title_id = \"4D530919\"\n[cvars.gpu]\nhdr_edr = true\n".write(
      to: userDir.appendingPathComponent("4D530919.toml"),
      atomically: true,
      encoding: .utf8
    )
    let layered = EmulatorSession.resolveLayeredProfileDirectories(
      bundledProfilesDir: bundledDir.path,
      userProfilesDir: userDir.path
    )
    XCTAssertEqual(layered.bundled, bundledDir.path)
    XCTAssertEqual(layered.userOverlay, userDir.path)
    XCTAssertFalse(SessionState.idle.isActive)
    XCTAssertTrue(SessionState.running.isActive)

    let capabilities = try HardwareCheck.probe()
    let suite = "com.xello.tests.bug15.\(UUID().uuidString)"
    let prefs = AppPreferences(defaults: UserDefaults(suiteName: suite) ?? .standard)
    let session = EmulatorSession(
      probeResult: .success(capabilities),
      preferences: prefs,
      bundledProfilesDir: bundledDir.path,
      userProfilesDir: userDir.path,
      autoStartTelemetry: false
    )
    defer { session.shutdownSynchronously() }

    session.launchPackage(at: discDir.path, titleID: 0x584D_0099, fallbackTitle: "Bug15")
    try await SyntheticDiscFixtureBuilder.waitForRunning(session)
    XCTAssertEqual(session.sessionState, .running)
    session.updateReadbackMode(.fast)
    XCTAssertEqual(session.effectiveReadbackMode, .fast)
    XCTAssertEqual(session.bridgeReadbackMode, .fast)
    XCTAssertEqual(session.preferences.readbackMode, .auto)
    XCTAssertFalse(session.preferences.hasExplicitReadbackMode)

    session.stop()
    try await SyntheticDiscFixtureBuilder.waitForStopped(session)
    XCTAssertEqual(session.effectiveReadbackMode, .auto)
    session.updateReadbackMode(.auto)
    XCTAssertEqual(session.bridgeReadbackMode, .auto)
    XCTAssertTrue(session.preferences.hasExplicitReadbackMode)
  }

  func testSprint5BridgeRuntimeOverrideAndStopReset() throws {
    let engine = try XCTUnwrap(xello_engine_create())
    defer { xello_engine_destroy(engine) }

    XCTAssertEqual(xello_engine_set_upscaler_mode_ex(engine, XELLO_UPSCALER_MODE_NONE, 1), 0)
    XCTAssertEqual(xello_engine_set_frame_interpolation_ex(engine, 1, 1), 0)
    XCTAssertEqual(xello_engine_set_hdr_edr_ex(engine, 0, 1), 0)
    XCTAssertEqual(xello_engine_set_target_fps_ex(engine, 60, 1), 0)
    XCTAssertEqual(xello_engine_set_resolution_scale_ex(engine, 2, 1), 0)
    XCTAssertEqual(xello_engine_set_audio_muted_ex(engine, 1, 1), 0)
    XCTAssertEqual(xello_engine_set_audio_force_stereo_ex(engine, 1, 1), 0)
    XCTAssertEqual(xello_engine_set_rumble_enabled_ex(engine, 0, 1), 0)
    XCTAssertEqual(xello_engine_set_aot_cache_enabled_ex(engine, 0, 1), 0)
    XCTAssertEqual(xello_engine_set_shader_cache_enabled_ex(engine, 0, 1), 0)
    XCTAssertEqual(xello_engine_set_edram_mode_ex(engine, XELLO_EDRAM_MODE_TIER_B, 1), 0)
    XCTAssertEqual(xello_engine_set_readback_mode_ex(engine, XELLO_READBACK_MODE_FULL, 1), 0)
    XCTAssertEqual(xello_engine_set_license_mask_ex(engine, 0, 1), 0)

    XCTAssertEqual(xello_engine_get_resolution_scale(engine), 2)
    XCTAssertEqual(xello_engine_get_aot_cache_enabled(engine), 0)
    XCTAssertEqual(xello_engine_get_shader_cache_enabled(engine), 0)
    XCTAssertEqual(xello_engine_get_edram_mode(engine), XELLO_EDRAM_MODE_TIER_B)
    XCTAssertEqual(xello_engine_get_readback_mode(engine), XELLO_READBACK_MODE_FULL)
    XCTAssertEqual(xello_engine_get_license_mask(engine), 0)

    XCTAssertEqual(xello_engine_set_resolution_scale_ex(engine, 1, 0), 0)
    XCTAssertEqual(xello_engine_set_aot_cache_enabled_ex(engine, 1, 0), 0)
    XCTAssertEqual(xello_engine_set_shader_cache_enabled_ex(engine, 1, 0), 0)
    XCTAssertEqual(xello_engine_set_edram_mode_ex(engine, XELLO_EDRAM_MODE_AUTO, 0), 0)
    XCTAssertEqual(xello_engine_set_readback_mode_ex(engine, XELLO_READBACK_MODE_AUTO, 0), 0)
    XCTAssertEqual(xello_engine_set_license_mask_ex(engine, 0xFFFF_FFFF, 0), 0)
    XCTAssertEqual(xello_engine_set_hdr_edr_ex(engine, 1, 0), 0)
    XCTAssertEqual(xello_engine_set_target_fps_ex(engine, 120, 0), 0)
    XCTAssertEqual(xello_engine_set_upscaler_mode_ex(engine, XELLO_UPSCALER_MODE_SPATIAL, 0), 0)
    XCTAssertEqual(xello_engine_set_frame_interpolation_ex(engine, 0, 0), 0)
    XCTAssertEqual(xello_engine_set_audio_muted_ex(engine, 0, 0), 0)
    XCTAssertEqual(xello_engine_set_audio_force_stereo_ex(engine, 0, 0), 0)
    XCTAssertEqual(xello_engine_set_rumble_enabled_ex(engine, 1, 0), 0)
    XCTAssertEqual(xello_engine_stop(engine), 0)
  }

  @MainActor
  func testSprint5SessionRuntimeOverrideAndStopReset() throws {
    let capabilities = try HardwareCheck.probe()
    let suite = "com.xello.tests.sprint5.\(UUID().uuidString)"
    let prefs = AppPreferences(defaults: UserDefaults(suiteName: suite) ?? .standard)
    let session = EmulatorSession(
      probeResult: .success(capabilities),
      preferences: prefs,
      bundledProfilesDir: nil,
      userProfilesDir: FileManager.default.temporaryDirectory.path,
      autoStartTelemetry: false
    )
    defer { session.shutdownSynchronously() }

    session.sessionState = .running
    session.updateHdrEdr(false)
    session.updateTargetFps(.fps60)
    session.updateResolutionScale(.scale2x)
    session.stop()
    XCTAssertEqual(session.sessionState, .idle)
  }
}

nonisolated extension BridgeInteropTests {
  private static let samplePatchToml = """
    title_name = "Synthetic Homebrew Patch Suite"
    title_id = "584D0001"
    hash = ["0123456789ABCDEF"]

    [[patch]]
    name = "60 FPS Uncap"
    desc = "Raises frame interval target from 30 to 60."
    author = "Xello Contributors"
    is_enabled = false

    [[patch.be32]]
    address = 0x82001000
    value = 0x60000000

    [[patch]]
    name = "Default On Fix"
    desc = "Starts enabled in bundled manifest."
    author = "Xello QA"
    is_enabled = true

    [[patch.be16]]
    address = 0x82001004
    value = 0x003C
    """

  private struct SyntheticPatchFixture {
    let root: URL
    let patchesDir: URL
    let overridesDir: URL
    let patchFileURL: URL
    let titleID: UInt32 = 0x584D_0001

    func list() -> [TitlePatchInfo] {
      XelloEngineHandle.listTitlePatches(
        patchesDir: patchesDir.path,
        overridesDir: overridesDir.path,
        titleID: titleID
      )
    }
  }

  private func makeSyntheticPatchFixture() throws -> SyntheticPatchFixture {
    let tempRoot = FileManager.default.temporaryDirectory
      .appendingPathComponent("xello-s6-patches-\(UUID().uuidString)", isDirectory: true)
    let patchesDir = tempRoot.appendingPathComponent("patches", isDirectory: true)
    let overridesDir = tempRoot.appendingPathComponent("patch_overrides", isDirectory: true)
    try FileManager.default.createDirectory(at: patchesDir, withIntermediateDirectories: true)
    let patchFileURL = patchesDir.appendingPathComponent("584D0001 - Synthetic Test.patch.toml")
    try Self.samplePatchToml.write(to: patchFileURL, atomically: true, encoding: .utf8)
    return SyntheticPatchFixture(
      root: tempRoot,
      patchesDir: patchesDir,
      overridesDir: overridesDir,
      patchFileURL: patchFileURL
    )
  }

  func testSprint6TitlePatchListTogglePersistAndReset() throws {
    let fx = try makeSyntheticPatchFixture()
    defer { try? FileManager.default.removeItem(at: fx.root) }
    let originalBytes = try Data(contentsOf: fx.patchFileURL)

    var rawCount: UInt32 = 0
    let status = fx.patchesDir.path.withCString { patchesPtr in
      fx.overridesDir.path.withCString { overridesPtr in
        xello_patches_list_for_title(patchesPtr, overridesPtr, fx.titleID, nil, 0, &rawCount)
      }
    }
    XCTAssertEqual(status, 0)
    XCTAssertEqual(rawCount, 2)
    assertDefaultTitlePatches(fx.list())

    XCTAssertTrue(
      XelloEngineHandle.setTitlePatchEnabled(
        overridesDir: fx.overridesDir.path, titleID: fx.titleID, patchName: "60 FPS Uncap", enabled: true
      )
    )
    XCTAssertTrue(
      XelloEngineHandle.setTitlePatchEnabled(
        overridesDir: fx.overridesDir.path, titleID: fx.titleID, patchName: "Default On Fix", enabled: false
      )
    )
    assertOverriddenTitlePatches(fx.list())
    XCTAssertEqual(try Data(contentsOf: fx.patchFileURL), originalBytes)

    XCTAssertTrue(
      XelloEngineHandle.resetTitlePatchOverrides(overridesDir: fx.overridesDir.path, titleID: fx.titleID)
    )
    assertDefaultTitlePatches(fx.list())
  }

  private func assertDefaultTitlePatches(_ items: [TitlePatchInfo]) {
    XCTAssertEqual(items.count, 2)
    guard items.count == 2 else { return }
    XCTAssertEqual(items[0].name, "60 FPS Uncap")
    XCTAssertEqual(items[0].author, "Xello Contributors")
    XCTAssertEqual(items[0].sourceFile, "584D0001 - Synthetic Test.patch.toml")
    XCTAssertEqual(items[0].entryCount, 1)
    XCTAssertFalse(items[0].defaultEnabled)
    XCTAssertFalse(items[0].isEnabled)
    XCTAssertFalse(items[0].hasUserOverride)
    XCTAssertTrue(items[1].defaultEnabled)
    XCTAssertTrue(items[1].isEnabled)
    XCTAssertFalse(items[1].hasUserOverride)
  }

  private func assertOverriddenTitlePatches(_ items: [TitlePatchInfo]) {
    XCTAssertEqual(items.count, 2)
    guard items.count == 2 else { return }
    XCTAssertFalse(items[0].defaultEnabled)
    XCTAssertTrue(items[0].isEnabled)
    XCTAssertTrue(items[0].hasUserOverride)
    XCTAssertTrue(items[1].defaultEnabled)
    XCTAssertFalse(items[1].isEnabled)
    XCTAssertTrue(items[1].hasUserOverride)
  }

  func testSprint6PatchBridgeGuardsAndAccessibilityIdentifiers() throws {
    let engine = try XCTUnwrap(xello_engine_create())
    defer { xello_engine_destroy(engine) }
    let tmpDir = FileManager.default.temporaryDirectory.path
    XCTAssertEqual(tmpDir.withCString { xello_engine_set_patch_overrides_dir(engine, $0) }, 0)
    XCTAssertEqual(xello_engine_set_patch_overrides_dir(engine, nil), 0)
    XCTAssertNotEqual(xello_engine_set_patch_overrides_dir(nil, nil), 0)

    var rawCount: UInt32 = 0
    XCTAssertNotEqual(xello_patches_list_for_title(nil, nil, 0x584D_0001, nil, 0, &rawCount), 0)
    XCTAssertNotEqual(xello_patches_set_enabled(nil, 0x584D_0001, "60 FPS Uncap", true), 0)
    XCTAssertNotEqual(xello_patches_reset_overrides(nil, 0x584D_0001), 0)

    XCTAssertEqual(AccessibilityID.libraryInspectorPatches, "library.inspector.patches")
    XCTAssertEqual(
      AccessibilityID.libraryInspectorPatchesResetButton,
      "library.inspector.patches.resetButton"
    )
    XCTAssertEqual(
      AccessibilityID.libraryInspectorPatchToggle(name: "60 FPS Uncap"),
      "library.inspector.patch.60 FPS Uncap"
    )
  }
}
