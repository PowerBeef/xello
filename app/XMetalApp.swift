// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

import SwiftUI

@main
struct XMetalApp: App {
  private let probeResult: Result<HardwareCapabilities, HardwareFloorError>

  init() {
    HardwareCheck.enforceMinimumFloor()
    do {
      probeResult = .success(try HardwareCheck.probe())
    } catch let error as HardwareFloorError {
      probeResult = .failure(error)
    } catch {
      probeResult = .failure(.shaderLibraryLoadFailed(description: error.localizedDescription))
    }
  }

  var body: some Scene {
    WindowGroup("X-Metal") {
      HardwareStatusView(probeResult: probeResult)
        .frame(minWidth: 640, minHeight: 480)
    }
    .defaultSize(width: 720, height: 560)
  }
}

private struct HardwareStatusView: View {
  let probeResult: Result<HardwareCapabilities, HardwareFloorError>

  var body: some View {
    switch probeResult {
    case .success(let capabilities):
      Form {
        Section("X-Metal Runtime & Bridge") {
          LabeledContent("Version", value: capabilities.telemetry.version)
          LabeledContent("Build Configuration", value: capabilities.telemetry.buildConfig)
          LabeledContent("Core C++23 Modules") {
            Text("\(capabilities.telemetry.moduleCount)")
              .monospacedDigit()
          }
          LabeledContent(
            "MAP_JIT W^X Support",
            value: capabilities.telemetry.jitWriteProtectSupported ? "Verified" : "Unavailable"
          )
        }

        Section("Metal 4.1 & GPU Tier") {
          LabeledContent("GPU Device", value: capabilities.deviceName)
          LabeledContent("Detected Tier", value: capabilities.gpuTierDescription)
          LabeledContent(
            "Minimum Floor (Apple9 + Metal 4)",
            value: capabilities.meetsMinimumFloor ? "Pass" : "Fail"
          )
          LabeledContent(
            "XMetalShaders.metallib",
            value: capabilities.shaderLibraryLoaded
              && capabilities.hasPresentBlitVertex
              && capabilities.hasPresentBlitFragment
              ? "Loaded (present_blit_vertex / present_blit_fragment)"
              : "Incomplete"
          )
          LabeledContent(
            "Hardware BC1-BC7 Compression",
            value: capabilities.supportsBCTextureCompression ? "Supported" : "Unsupported"
          )
        }

        Section("Apple Silicon Host Telemetry") {
          LabeledContent("CPU", value: capabilities.telemetry.cpuBrand)
          LabeledContent("Core Topology", value: capabilities.telemetry.coreTopologyDescription)
          LabeledContent("Physical Cores") {
            Text("\(capabilities.telemetry.physicalCPUCount)")
              .monospacedDigit()
          }
          LabeledContent("Unified Memory") {
            Text(String(format: "%.1f GiB", capabilities.telemetry.memorySizeGiB))
              .monospacedDigit()
          }
          LabeledContent("Host Page / Cache Line") {
            Text(
              "\(capabilities.telemetry.pageSizeBytes) B / \(capabilities.telemetry.cacheLineBytes) B"
            )
            .monospacedDigit()
          }
          LabeledContent("ARM64 ISA Features", value: isaSummary(for: capabilities.telemetry))
        }
      }
      .formStyle(.grouped)
      .navigationTitle("X-Metal — Phase 0 Diagnostics")

    case .failure(let error):
      ContentUnavailableView(
        "Unsupported Hardware or Configuration",
        systemImage: "exclamationmark.triangle",
        description: Text(error.localizedDescription)
      )
      .padding()
    }
  }

  private func isaSummary(for telemetry: HostBridgeTelemetry) -> String {
    let flags: [(String, Bool)] = [
      ("LSE", telemetry.hasFeatLSE),
      ("LSE2", telemetry.hasFeatLSE2),
      ("CRC32", telemetry.hasFeatCRC32),
      ("FRINTTS", telemetry.hasFeatFRINTTS),
      ("AFP", telemetry.hasFeatAFP),
      ("CSSC", telemetry.hasFeatCSSC),
    ]
    return flags.filter(\.1).map(\.0).joined(separator: ", ")
  }
}
