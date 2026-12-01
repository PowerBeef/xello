// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import SwiftUI

/// Summonable Liquid Glass Quick Pause / Xbox Guide overlay (`viewport.pauseHud`).
///
/// Strictly mounted inside `if session.isPausedOverlayMounted` so active unpaused gameplay
/// incurs 0% WindowServer Liquid Glass compositing overhead. Uses `GlassEffectContainer(spacing: 16)`,
/// `@Namespace`, `.glassEffectID(_:in:)`, `.glassEffectUnion(id:namespace:)`, `.glassEffectTransition(_:)`,
/// `.buttonStyle(.glassProminent)`, and `.buttonStyle(.glass)` with full Reduce Transparency and
/// Reduce Motion fallbacks.
struct QuickPauseOverlay: View {
  let session: EmulatorSession

  @Namespace private var pauseHudNamespace
  @Environment(\.colorScheme) private var colorScheme
  @Environment(\.colorSchemeContrast) private var colorSchemeContrast
  @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
  @Environment(\.accessibilityReduceMotion) private var reduceMotion
  @Environment(\.openSettings) private var openSettings

  var body: some View {
    ZStack {
      Color.black.opacity(reduceTransparency ? 0.58 : 0.34)
        .ignoresSafeArea()

      // HIGH-1: Hidden cancel-action bridge guarantees Esc always dismisses Quick Pause Overlay
      // regardless of SwiftUI focus state, without adding a duplicate AX element.
      Button("") {
        session.resume()
      }
      .keyboardShortcut(.cancelAction)
      .opacity(0)
      .frame(width: 0, height: 0)
      .accessibilityHidden(true)

      GlassEffectContainer(spacing: 16) {
        VStack(spacing: DesignTokens.Spacing.lg) {
          headerAndTelemetryPanel
            .glassEffect(
              reduceTransparency ? Glass.identity : Glass.regular.interactive(),
              in: .rect(cornerRadius: DesignTokens.Radius.lg)
            )
            .glassEffectID("pauseInfoPanel", in: pauseHudNamespace)
            .glassEffectTransition(reduceMotion ? .identity : .matchedGeometry)

          actionButtonCluster
            .glassEffectTransition(reduceMotion ? .identity : .matchedGeometry)
        }
        .frame(maxWidth: 480)
      }
      .padding(DesignTokens.Spacing.xl)
    }
    .onExitCommand {
      session.resume()
    }
    .accessibilityElement(children: .contain)
    .accessibilityIdentifier(AccessibilityID.viewportPauseHud)
    .accessibilityLabel("Quick Pause Overlay")
  }

  private var headerAndTelemetryPanel: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.md) {
      HStack(alignment: .firstTextBaseline, spacing: DesignTokens.Spacing.sm) {
        Text(session.activeGameTitle.isEmpty ? "Active Title" : session.activeGameTitle)
          .font(.title2.weight(.semibold))
          .foregroundStyle(.primary)
          .lineLimit(1)

        Spacer(minLength: DesignTokens.Spacing.sm)

        Text(session.activeTitleIDHex)
          .font(DesignTokens.monoTelemetryFont)
          .monospacedDigit()
          .foregroundStyle(.secondary)

        if let pausedAt = session.pausedAtDate {
          Text(pausedAt, format: .dateTime.hour().minute().second())
            .font(DesignTokens.monoTelemetryFont)
            .monospacedDigit()
            .foregroundStyle(.secondary)
        }
      }

      Divider()

      // Strictly <= 4 tabular telemetry readouts per docs/DESIGN.md
      HStack(spacing: DesignTokens.Spacing.lg) {
        telemetryMetric(
          label: "FPS",
          value: String(format: "%.1f fps", session.runtimeSnapshot.fps)
        )
        telemetryMetric(
          label: "Frametime",
          value: String(format: "%.2f ms", session.runtimeSnapshot.frameTimeMs)
        )
        telemetryMetric(
          label: "eDRAM",
          value: session.runtimeSnapshot.activeEdramTierSummary
        )
        telemetryMetric(
          label: "Audio",
          value: String(
            format: "%.1f ms · %llu drops",
            session.audioTelemetry.latencyMs,
            session.audioTelemetry.underruns
          )
        )
      }
    }
    .padding(20)
    .background {
      if reduceTransparency {
        RoundedRectangle(cornerRadius: DesignTokens.Radius.lg, style: .continuous)
          .fill(DesignTokens.opaqueOverlaySurface(for: colorScheme))
          .overlay(
            RoundedRectangle(cornerRadius: DesignTokens.Radius.lg, style: .continuous)
              .strokeBorder(
                DesignTokens.borderSubtle(for: colorScheme, contrast: colorSchemeContrast),
                lineWidth: 1.0
              )
          )
      }
    }
  }

  @ViewBuilder
  private var actionButtonCluster: some View {
    if reduceTransparency {
      opaqueActionButtons
    } else {
      glassActionButtons
    }
  }

  private var glassActionButtons: some View {
    HStack(spacing: DesignTokens.Spacing.md) {
      Button {
        session.resume()
      } label: {
        Label("Resume", systemImage: "play.fill")
          .padding(.horizontal, 6)
      }
      .buttonStyle(.glassProminent)
      .tint(DesignTokens.accentTintGlass)
      .controlSize(.large)
      .keyboardShortcut(.defaultAction)
      .glassEffectID("hudResume", in: pauseHudNamespace)
      .glassEffectUnion(id: "hudPrimaryActions", namespace: pauseHudNamespace)
      .accessibilityIdentifier(AccessibilityID.hudResumeButton)

      Button {
        session.reset()
      } label: {
        Label("Reset", systemImage: "arrow.counterclockwise")
      }
      .buttonStyle(.glass)
      .controlSize(.large)
      .glassEffectID("hudReset", in: pauseHudNamespace)
      .glassEffectUnion(id: "hudPrimaryActions", namespace: pauseHudNamespace)
      .accessibilityIdentifier(AccessibilityID.hudResetButton)

      Button {
        openSettings()
      } label: {
        Label("Settings…", systemImage: "gearshape")
      }
      .buttonStyle(.glass)
      .controlSize(.large)
      .glassEffectID("hudSettings", in: pauseHudNamespace)
      .glassEffectUnion(id: "hudPrimaryActions", namespace: pauseHudNamespace)
      .accessibilityIdentifier(AccessibilityID.hudSettingsButton)

      Button(role: .destructive) {
        session.stop()
      } label: {
        Label("Stop", systemImage: "stop.fill")
      }
      .buttonStyle(.glass)
      .controlSize(.large)
      .glassEffectID("hudStop", in: pauseHudNamespace)
      .glassEffectUnion(id: "hudPrimaryActions", namespace: pauseHudNamespace)
      .accessibilityIdentifier(AccessibilityID.hudStopButton)
    }
  }

  private var opaqueActionButtons: some View {
    HStack(spacing: DesignTokens.Spacing.md) {
      Button {
        session.resume()
      } label: {
        Label("Resume", systemImage: "play.fill")
          .padding(.horizontal, 6)
      }
      .buttonStyle(.borderedProminent)
      .tint(DesignTokens.accentTintGlass)
      .controlSize(.large)
      .keyboardShortcut(.defaultAction)
      .accessibilityIdentifier(AccessibilityID.hudResumeButton)

      Button {
        session.reset()
      } label: {
        Label("Reset", systemImage: "arrow.counterclockwise")
      }
      .buttonStyle(.bordered)
      .controlSize(.large)
      .accessibilityIdentifier(AccessibilityID.hudResetButton)

      Button {
        openSettings()
      } label: {
        Label("Settings…", systemImage: "gearshape")
      }
      .buttonStyle(.bordered)
      .controlSize(.large)
      .accessibilityIdentifier(AccessibilityID.hudSettingsButton)

      Button(role: .destructive) {
        session.stop()
      } label: {
        Label("Stop", systemImage: "stop.fill")
      }
      .buttonStyle(.bordered)
      .controlSize(.large)
      .accessibilityIdentifier(AccessibilityID.hudStopButton)
    }
    .padding(8)
    .background {
      Capsule()
        .fill(DesignTokens.opaqueOverlaySurface(for: colorScheme))
        .overlay(
          Capsule()
            .strokeBorder(
              DesignTokens.borderSubtle(for: colorScheme, contrast: colorSchemeContrast),
              lineWidth: 1.0
            )
        )
    }
  }

  private func telemetryMetric(label: String, value: String) -> some View {
    VStack(alignment: .leading, spacing: 2) {
      Text(label)
        .font(.caption2.weight(.medium))
        .foregroundStyle(.secondary)
      Text(value)
        .font(DesignTokens.monoTelemetryFont)
        .monospacedDigit()
        .foregroundStyle(.primary)
        .lineLimit(1)
    }
    .frame(maxWidth: .infinity, alignment: .leading)
  }
}
