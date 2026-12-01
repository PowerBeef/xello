// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

import SwiftUI

/// Compact opt-in top-trailing floating telemetry capsule (`viewport.perfHud`).
/// Hidden and completely unmounted by default (`session.isPerfHudMounted == false`),
/// toggled via `Emulation > Toggle Performance HUD` (`⌥⌘H`), and strictly non-interactive
/// (`.allowsHitTesting(false)`).
struct PerformanceHudOverlay: View {
  let session: EmulatorSession

  @Environment(\.colorScheme) private var colorScheme
  @Environment(\.colorSchemeContrast) private var colorSchemeContrast
  @Environment(\.accessibilityReduceTransparency) private var reduceTransparency

  var body: some View {
    VStack {
      HStack {
        Spacer()
        Text(telemetryLine)
          .font(DesignTokens.monoTelemetryFont)
          .monospacedDigit()
          .foregroundStyle(.primary)
          .padding(.horizontal, 12)
          .padding(.vertical, 6)
          .background {
            if reduceTransparency {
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
          .glassEffect(
            reduceTransparency ? Glass.identity : Glass.regular,
            in: .capsule
          )
          .accessibilityIdentifier(AccessibilityID.viewportPerfHud)
          .accessibilityLabel("Performance HUD")
          .accessibilityValue(telemetryLine)
      }
      Spacer()
    }
    .padding(DesignTokens.Spacing.lg)
    .allowsHitTesting(false)
  }

  private var telemetryLine: String {
    let fps = String(format: "%.1f FPS", session.runtimeSnapshot.fps)
    let frameMs = String(format: "%.1f ms", session.runtimeSnapshot.frameTimeMs)
    let edram = session.runtimeSnapshot.activeEdramTierSummary
    let upscaler = session.preferences.upscalerMode.shortLabel
    let rss = String(format: "%.1f GiB", session.runtimeSnapshot.residentMemoryGiB)
    return "\(fps) · \(frameMs) · \(edram) · \(upscaler) · \(rss)"
  }
}
