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
    XCTAssertEqual(xello_module_count(), 15)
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
    XCTAssertEqual(capabilities.telemetry.moduleCount, 15)
    XCTAssertTrue(capabilities.telemetry.jitWriteProtectSupported)

    let summary =
      "Verified \(capabilities.deviceName) | tier=\(capabilities.gpuTierDescription) "
      + "| apple10=\(capabilities.supportsApple10) apple11=\(capabilities.supportsApple11) "
      + "| afp=\(capabilities.telemetry.hasFeatAFP) cssc=\(capabilities.telemetry.hasFeatCSSC) "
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
}
