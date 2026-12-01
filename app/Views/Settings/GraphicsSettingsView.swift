// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

import SwiftUI

/// Settings > Graphics (`settings.tab.graphics`) bound directly to Metal 4.1 / MetalFX 4.1 bridge APIs.
struct GraphicsSettingsView: View {
  let session: EmulatorSession

  @Environment(\.colorScheme) private var colorScheme

  var body: some View {
    Form {
      Section("MetalFX 4.1 Upscaling & Frame Pacing") {
        Picker(
          "MetalFX 4.1 Upscaler",
          selection: Binding(
            get: { session.preferences.upscalerMode },
            set: { session.updateUpscalerMode($0) }
          )
        ) {
          ForEach(UpscalerMode.allCases) { mode in
            Text(mode.displayLabel).tag(mode)
          }
        }
        .accessibilityIdentifier(AccessibilityID.settingsUpscalerPicker)
        .accessibilityValue(session.preferences.upscalerMode.displayLabel)

        VStack(alignment: .leading, spacing: DesignTokens.Spacing.xs) {
          Toggle(
            "MetalFX Frame Interpolation",
            isOn: Binding(
              get: { session.preferences.frameInterpolationEnabled },
              set: { session.updateFrameInterpolation($0) }
            )
          )
          .accessibilityIdentifier(AccessibilityID.settingsFrameInterpToggle)

          Text(
            "Opt-in optical frame interpolation. Titles without per-object motion vectors "
              + "can exhibit ghosting on HUD elements or fast foreground motion."
          )
          .font(.caption)
          .foregroundStyle(DesignTokens.statusWarning(for: colorScheme))
        }

        Picker(
          "Target Frame Rate (ProMotion VRR)",
          selection: Binding(
            get: { session.preferences.targetFps },
            set: { session.updateTargetFps($0) }
          )
        ) {
          ForEach(TargetFpsOption.allCases) { option in
            Text(option.displayLabel).tag(option)
          }
        }
        .accessibilityIdentifier(AccessibilityID.settingsTargetFpsPicker)
      }

      Section("Display & HDR") {
        Toggle(
          "Native EDR / HDR Output",
          isOn: Binding(
            get: { session.preferences.hdrEdrEnabled },
            set: { session.updateHdrEdr($0) }
          )
        )
        .accessibilityIdentifier(AccessibilityID.settingsHdrToggle)

        LabeledContent("Display EDR Headroom") {
          Text(String(format: "%.2f× XDR", max(session.performanceTelemetry.maxEdrHeadroom, 1.0)))
            .font(DesignTokens.monoTelemetryFont)
            .monospacedDigit()
            .foregroundStyle(
              session.performanceTelemetry.hdrEdrActive
                ? DesignTokens.statusSuccess(for: colorScheme)
                : .secondary
            )
        }

        Picker(
          "Internal Resolution Scale",
          selection: Binding(
            get: { session.preferences.resolutionScale },
            set: { session.updateResolutionScale($0) }
          )
        ) {
          ForEach(ResolutionScaleOption.allCases) { scale in
            Text(scale.displayLabel).tag(scale)
          }
        }
        .accessibilityIdentifier(AccessibilityID.settingsResolutionScalePicker)
      }

      Section("Xenos R500 10 MiB eDRAM") {
        Picker(
          "10 MiB eDRAM Mode",
          selection: Binding(
            get: { session.preferences.edramMode },
            set: { session.updateEdramMode($0) }
          )
        ) {
          ForEach(EdramMode.allCases) { mode in
            Text(mode.displayLabel).tag(mode)
          }
        }
        .accessibilityIdentifier(AccessibilityID.settingsEdramModePicker)
        .accessibilityValue(session.preferences.edramMode.displayLabel)

        Text(
          "Auto runs memoryless Apple Silicon TBDR by default and escalates individual "
            + "render passes to bit-exact raster order groups when eDRAM aliasing is detected."
        )
        .font(.caption)
        .foregroundStyle(.secondary)
      }
    }
    .formStyle(.grouped)
    .accessibilityIdentifier(AccessibilityID.settingsTabGraphics)
  }
}
