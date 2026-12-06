// Copyright (c) 2026 Xello Contributors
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

        neuralOpticalFlowRow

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

      Section("Apple Silicon UMA GPU Readback") {
        Picker(
          "GPU Readback Mode",
          selection: Binding(
            get: { session.preferences.readbackMode },
            set: { session.updateReadbackMode($0) }
          )
        ) {
          ForEach(ReadbackMode.allCases) { mode in
            Text(mode.displayLabel).tag(mode)
          }
        }
        .accessibilityIdentifier(AccessibilityID.settingsReadbackModePicker)
        .accessibilityValue(session.preferences.readbackMode.displayLabel)

        Text(
          "Controls GPU-to-CPU synchronization over zero-copy Apple Silicon unified memory. "
            + "Fast resolves directly into shared guest RAM with zero CPU stall; Full waits "
            + "immediately for CPU readback accuracy; None skips CPU sync for maximum speed."
        )
        .font(.caption)
        .foregroundStyle(.secondary)
      }
    }
    .formStyle(.grouped)
    .accessibilityIdentifier(AccessibilityID.settingsPaneGraphics)
  }

  private var neuralOpticalFlowRow: some View {
    let supported = session.supportsNeuralAccelerators
    let perf = session.performanceTelemetry
    return VStack(alignment: .leading, spacing: DesignTokens.Spacing.xs) {
      Toggle(
        "Apple M5/M6 Neural Optical Flow",
        isOn: Binding(
          get: { supported && session.preferences.neuralOpticalFlowEnabled },
          set: { session.updateNeuralOpticalFlow($0) }
        )
      )
      .disabled(!supported)
      .accessibilityIdentifier(AccessibilityID.settingsNeuralOpticalFlowToggle)

      if !supported {
        Text("Requires Apple M5 or newer (Apple10+)")
          .font(.caption)
          .foregroundStyle(.secondary)
      } else {
        HStack(spacing: DesignTokens.Spacing.sm) {
          Text("Opt-in Apple10+/Apple11 FP8/FP4 MTLTensor optical flow for dense motion vectors.")
            .font(.caption)
            .foregroundStyle(.secondary)
          Spacer(minLength: DesignTokens.Spacing.xs)
          Text(
            String(
              format: "%.2f ms · %llu passes",
              perf.metalfxLastOpticalFlowGpuMs,
              perf.metalfxOpticalFlowPasses
            )
          )
          .font(DesignTokens.monoTelemetryFont)
          .monospacedDigit()
          .foregroundStyle(
            perf.neuralOpticalFlowActive
              ? DesignTokens.statusSuccess(for: colorScheme)
              : .secondary
          )
        }
      }
    }
  }
}
