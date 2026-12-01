// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

import AppKit
import SwiftUI

/// Native Hardware Diagnostics sheet (`diagnostics.sheet`, summoned via `View > Show Hardware Diagnostics`).
struct HardwareDiagnosticsView: View {
  let capabilities: HardwareCapabilities
  let performanceTelemetry: PerformanceTelemetrySnapshot
  let onClose: () -> Void

  @Environment(\.colorScheme) private var colorScheme

  var body: some View {
    VStack(spacing: 0) {
      HStack {
        Text("Hardware Diagnostics")
          .font(.title2.weight(.semibold))
        Spacer()
        Button("Done", action: onClose)
          .keyboardShortcut(.cancelAction)
          .accessibilityIdentifier(AccessibilityID.diagnosticsCloseButton)
      }
      .padding(.horizontal, 20)
      .padding(.vertical, 14)

      Divider()

      Form {
        Section("X-Metal Runtime & Bridge") {
          LabeledContent("Version", value: capabilities.telemetry.version)
          LabeledContent("Build Configuration", value: capabilities.telemetry.buildConfig)
          LabeledContent("Core C++23 Modules") {
            Text("\(capabilities.telemetry.moduleCount)")
              .font(DesignTokens.monoTelemetryFont)
              .monospacedDigit()
          }
          LabeledContent("MAP_JIT W^X Support") {
            Text(capabilities.telemetry.jitWriteProtectSupported ? "Verified" : "Unavailable")
              .foregroundStyle(
                capabilities.telemetry.jitWriteProtectSupported
                  ? DesignTokens.statusSuccess(for: colorScheme)
                  : DesignTokens.statusError(for: colorScheme)
              )
          }
        }

        Section("Metal 4.1 & GPU Tier") {
          LabeledContent("GPU Device", value: capabilities.deviceName)
          LabeledContent("Detected Tier", value: capabilities.gpuTierDescription)
          LabeledContent("Minimum Floor (Apple9 + Metal 4)") {
            Text(capabilities.meetsMinimumFloor ? "Pass" : "Fail")
              .foregroundStyle(
                capabilities.meetsMinimumFloor
                  ? DesignTokens.statusSuccess(for: colorScheme)
                  : DesignTokens.statusError(for: colorScheme)
              )
          }
          LabeledContent("Neural Accelerators (FP8/FP4)") {
            let hasNeural =
              capabilities.supportsApple10
              || capabilities.supportsApple11
              || performanceTelemetry.supportsNeuralAccelerators
            Text(hasNeural ? "Available" : "Not Present (Apple9 Tier)")
              .foregroundStyle(
                hasNeural ? DesignTokens.statusInfo(for: colorScheme) : .secondary
              )
          }
          LabeledContent("XMetalShaders.metallib") {
            let complete =
              capabilities.shaderLibraryLoaded
              && capabilities.hasPresentBlitVertex
              && capabilities.hasPresentBlitFragment
            Text(complete ? "Verified (present_blit_vertex / fragment)" : "Incomplete")
              .foregroundStyle(
                complete
                  ? DesignTokens.statusSuccess(for: colorScheme)
                  : DesignTokens.statusError(for: colorScheme)
              )
          }
          LabeledContent(
            "Hardware BC1–BC7 Compression",
            value: capabilities.supportsBCTextureCompression ? "Supported" : "Unsupported"
          )
          LabeledContent("Live EDR Headroom") {
            Text(String(format: "%.2f× XDR", max(performanceTelemetry.maxEdrHeadroom, 1.0)))
              .font(DesignTokens.monoTelemetryFont)
              .monospacedDigit()
          }
        }

        Section("Apple Silicon Host Telemetry") {
          LabeledContent("CPU", value: capabilities.telemetry.cpuBrand)
          LabeledContent("Core Topology", value: capabilities.telemetry.coreTopologyDescription)
          LabeledContent("Physical Cores") {
            Text("\(capabilities.telemetry.physicalCPUCount)")
              .font(DesignTokens.monoTelemetryFont)
              .monospacedDigit()
          }
          LabeledContent("Unified Memory") {
            Text(String(format: "%.1f GiB", capabilities.telemetry.memorySizeGiB))
              .font(DesignTokens.monoTelemetryFont)
              .monospacedDigit()
          }
          LabeledContent("Host Page / Cache Line") {
            Text(
              "\(capabilities.telemetry.pageSizeBytes) B / \(capabilities.telemetry.cacheLineBytes) B"
            )
            .font(DesignTokens.monoTelemetryFont)
            .monospacedDigit()
          }
          LabeledContent("ARM64 ISA Features") {
            Text(isaSummary(for: capabilities.telemetry))
              .font(DesignTokens.monoTelemetryFont)
          }
        }
      }
      .formStyle(.grouped)
    }
    .frame(width: 560, height: 540)
    .accessibilityIdentifier(AccessibilityID.diagnosticsSheet)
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
    let active = flags.filter(\.1).map(\.0)
    return active.isEmpty ? "None" : active.joined(separator: ", ")
  }
}

/// Blocking screen shown when HardwareCheck.probe() fails (`hardware.unsupportedView`).
struct UnsupportedHardwareView: View {
  let error: HardwareFloorError

  var body: some View {
    ContentUnavailableView {
      Label("Unsupported Hardware or Configuration", systemImage: "exclamationmark.triangle")
    } description: {
      VStack(spacing: DesignTokens.Spacing.sm) {
        Text(
          "X-Metal requires Apple Silicon M3 or newer (MTLGPUFamilyApple9+) "
            + "with Metal 4.1 (MTLGPUFamilyMetal4) on macOS 27.0+."
        )
        Text(error.localizedDescription)
          .font(DesignTokens.monoTelemetryFont)
          .foregroundStyle(.secondary)
      }
      .frame(maxWidth: 480)
    } actions: {
      Button("Quit X-Metal") {
        NSApplication.shared.terminate(nil)
      }
      .buttonStyle(.borderedProminent)
      .controlSize(.large)
    }
    .padding(DesignTokens.Spacing.xxl)
    .frame(minWidth: 640, minHeight: 420)
    .accessibilityIdentifier(AccessibilityID.hardwareUnsupportedView)
  }
}
