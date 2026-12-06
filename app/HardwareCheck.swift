// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation
import Metal
import XelloBridge

nonisolated enum HardwareFloorError: Error, LocalizedError, Equatable, Sendable {
  case missingMetalDevice
  case unsupportedHardwareFloor(deviceName: String, supportsApple9: Bool, supportsMetal4: Bool)
  case telemetryQueryFailed(status: Int32)
  case shaderLibraryNotFound(resourceName: String)
  case shaderLibraryLoadFailed(description: String)

  var errorDescription: String? {
    switch self {
    case .missingMetalDevice:
      return "No system default Metal GPU device is available."
    case .unsupportedHardwareFloor(let deviceName, let supportsApple9, let supportsMetal4):
      return
        "Xello requires Apple Silicon M3+ (MTLGPUFamilyApple9) and Metal 4.1 "
        + "(MTLGPUFamilyMetal4) on macOS 27.0+. Device '\(deviceName)' reported "
        + "apple9=\(supportsApple9), metal4=\(supportsMetal4)."
    case .telemetryQueryFailed(let status):
      return "XelloBridge host telemetry query failed with status \(status)."
    case .shaderLibraryNotFound(let resourceName):
      return "Required Metal 4.1 shader library '\(resourceName).metallib' was not found in bundle."
    case .shaderLibraryLoadFailed(let description):
      return "Failed to load XelloShaders.metallib: \(description)"
    }
  }
}

nonisolated struct HostBridgeTelemetry: Equatable, Sendable {
  let version: String
  let buildConfig: String
  let moduleCount: UInt32
  let cpuBrand: String
  let pageSizeBytes: UInt32
  let cacheLineBytes: UInt32
  let perfLevelCount: UInt32
  let physicalCPUCount: UInt32
  let memorySizeBytes: UInt64
  let hasFeatLSE: Bool
  let hasFeatLSE2: Bool
  let hasFeatCRC32: Bool
  let hasFeatFRINTTS: Bool
  let hasFeatAFP: Bool
  let hasFeatCSSC: Bool
  let hasFeatRPRES: Bool
  let jitWriteProtectSupported: Bool

  var memorySizeGiB: Double {
    Double(memorySizeBytes) / 1_073_741_824.0
  }

  var coreTopologyDescription: String {
    switch perfLevelCount {
    case 3:
      return "3-tier (Super + Performance + Efficiency)"
    case 2:
      return "2-tier (Performance + Efficiency)"
    default:
      return "\(perfLevelCount)-tier"
    }
  }
}

nonisolated struct HardwareCapabilities: Equatable, Sendable {
  let deviceName: String
  let supportsApple9: Bool
  let supportsApple10: Bool
  let supportsApple11: Bool
  let supportsMetal4: Bool
  let supportsBCTextureCompression: Bool
  let shaderLibraryLoaded: Bool
  let hasPresentBlitVertex: Bool
  let hasPresentBlitFragment: Bool
  let telemetry: HostBridgeTelemetry

  var meetsMinimumFloor: Bool {
    supportsApple9 && supportsMetal4
  }

  var gpuTierDescription: String {
    if supportsApple11 {
      return "Apple11 (M6-class, Neural Accelerators FP8/FP4)"
    }
    if supportsApple10 {
      return "Apple10 (M5-class, Neural Accelerators FP8/FP4)"
    }
    if supportsApple9 {
      return "Apple9 (M3/M4-class, Dynamic Caching + Mesh Shaders)"
    }
    return "Unsupported (< Apple9)"
  }
}

nonisolated enum HardwareCheck {
  static let shaderLibraryBaseName = "XelloShaders"
  static let presentBlitVertexName = "present_blit_vertex"
  static let presentBlitFragmentName = "present_blit_fragment"

  static func queryBridgeTelemetry() throws -> HostBridgeTelemetry {
    var raw = XelloHostTelemetry()
    let status = xello_query_host_telemetry(&raw)
    guard status == 0 else {
      throw HardwareFloorError.telemetryQueryFailed(status: status)
    }

    let version = xello_version_string().map(String.init(cString:)) ?? "unknown"
    let buildConfig = xello_build_config_string().map(String.init(cString:)) ?? "unknown"
    let cpuBrand = withUnsafeBytes(of: raw.cpu_brand) { buffer -> String in
      if buffer.contains(0), let base = buffer.baseAddress {
        return String(cString: base.assumingMemoryBound(to: CChar.self))
      }
      var terminated = Array(buffer)
      terminated.append(0)
      return terminated.withUnsafeBufferPointer { ptr in
        guard let base = ptr.baseAddress else { return "" }
        return String(cString: base)
      }
    }

    return HostBridgeTelemetry(
      version: version,
      buildConfig: buildConfig,
      moduleCount: xello_module_count(),
      cpuBrand: cpuBrand,
      pageSizeBytes: raw.page_size_bytes,
      cacheLineBytes: raw.cache_line_bytes,
      perfLevelCount: raw.perf_level_count,
      physicalCPUCount: raw.physical_cpu_count,
      memorySizeBytes: raw.memory_size_bytes,
      hasFeatLSE: raw.has_feat_lse != 0,
      hasFeatLSE2: raw.has_feat_lse2 != 0,
      hasFeatCRC32: raw.has_feat_crc32 != 0,
      hasFeatFRINTTS: raw.has_feat_frintts != 0,
      hasFeatAFP: raw.has_feat_afp != 0,
      hasFeatCSSC: raw.has_feat_cssc != 0,
      hasFeatRPRES: raw.has_feat_rpres != 0,
      jitWriteProtectSupported: raw.jit_write_protect_supported != 0
    )
  }

  static func probe(
    device: (any MTLDevice)? = MTLCreateSystemDefaultDevice(),
    bundle: Bundle = .main
  ) throws -> HardwareCapabilities {
    guard let metalDevice = device else {
      throw HardwareFloorError.missingMetalDevice
    }

    let supportsApple9 = metalDevice.supportsFamily(.apple9)
    let supportsApple10 = metalDevice.supportsFamily(.apple10)
    let supportsApple11 = metalDevice.supportsFamily(.apple11)
    let supportsMetal4 = metalDevice.supportsFamily(.metal4)

    guard supportsApple9 && supportsMetal4 else {
      throw HardwareFloorError.unsupportedHardwareFloor(
        deviceName: metalDevice.name,
        supportsApple9: supportsApple9,
        supportsMetal4: supportsMetal4
      )
    }

    let telemetry = try queryBridgeTelemetry()

    guard
      let libraryURL = bundle.url(
        forResource: shaderLibraryBaseName,
        withExtension: "metallib"
      )
    else {
      throw HardwareFloorError.shaderLibraryNotFound(resourceName: shaderLibraryBaseName)
    }

    let library: any MTLLibrary
    do {
      library = try metalDevice.makeLibrary(URL: libraryURL)
    } catch {
      throw HardwareFloorError.shaderLibraryLoadFailed(description: error.localizedDescription)
    }

    let hasVertex = library.makeFunction(name: presentBlitVertexName) != nil
    let hasFragment = library.makeFunction(name: presentBlitFragmentName) != nil
    guard hasVertex && hasFragment else {
      throw HardwareFloorError.shaderLibraryLoadFailed(
        description:
          "Missing required presentation functions (\(presentBlitVertexName)/\(presentBlitFragmentName))."
      )
    }

    return HardwareCapabilities(
      deviceName: metalDevice.name,
      supportsApple9: supportsApple9,
      supportsApple10: supportsApple10,
      supportsApple11: supportsApple11,
      supportsMetal4: supportsMetal4,
      supportsBCTextureCompression: metalDevice.supportsBCTextureCompression,
      shaderLibraryLoaded: true,
      hasPresentBlitVertex: hasVertex,
      hasPresentBlitFragment: hasFragment,
      telemetry: telemetry
    )
  }

  static func enforceMinimumFloor(device: (any MTLDevice)? = MTLCreateSystemDefaultDevice()) {
    guard let metalDevice = device else {
      preconditionFailure("Xello requires a Metal 4.1 capable Apple Silicon GPU.")
    }
    precondition(
      metalDevice.supportsFamily(.apple9) && metalDevice.supportsFamily(.metal4),
      "Xello requires Apple Silicon M3+ (MTLGPUFamilyApple9) and Metal 4.1 (MTLGPUFamilyMetal4)."
    )
  }
}
