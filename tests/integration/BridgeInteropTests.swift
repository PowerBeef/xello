// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation
import Metal
import XCTest
import XMetalBridge
@testable import XMetalApp

nonisolated final class BridgeInteropTests: XCTestCase {
  func testBridgeVersionAndModuleCount() {
    let version = xmetal_version_string().map(String.init(cString:))
    let buildConfig = xmetal_build_config_string().map(String.init(cString:))

    XCTAssertNotNil(version)
    XCTAssertFalse(version?.isEmpty ?? true)
    XCTAssertNotNil(buildConfig)
    XCTAssertFalse(buildConfig?.isEmpty ?? true)
    XCTAssertEqual(xmetal_module_count(), 15)
  }

  func testBridgeEngineLifecycle() {
    let rawEngine = xmetal_engine_create()
    XCTAssertNotNil(rawEngine)
    xmetal_engine_destroy(rawEngine)

    guard let handle = EngineHandle() else {
      XCTFail("Expected EngineHandle() to create a valid XMetalEngine instance.")
      return
    }
    _ = consume handle
  }

  func testHostTelemetryAppleSiliconInvariants() {
    var raw = XMetalHostTelemetry()
    let status = xmetal_query_host_telemetry(&raw)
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
      let bytes = buffer.prefix { $0 != 0 }
      return String(bytes: bytes, encoding: .utf8) ?? ""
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
}
