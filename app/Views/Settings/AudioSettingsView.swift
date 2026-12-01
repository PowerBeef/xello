// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

import SwiftUI

/// Settings > Audio (`settings.tab.audio`) exposing pure C++23 AUHAL telemetry and mix controls.
struct AudioSettingsView: View {
  let session: EmulatorSession

  @Environment(\.colorScheme) private var colorScheme

  var body: some View {
    Form {
      Section("Output Mixing") {
        Toggle(
          "Force Stereo Downmix (5.1 → 2.0 via vDSP)",
          isOn: Binding(
            get: { session.preferences.audioForceStereo },
            set: { session.updateAudioForceStereo($0) }
          )
        )
        .accessibilityIdentifier(AccessibilityID.settingsAudioForceStereoToggle)

        Toggle(
          "Mute Audio Output",
          isOn: Binding(
            get: { session.preferences.audioMuted },
            set: { session.updateAudioMuted($0) }
          )
        )
        .accessibilityIdentifier(AccessibilityID.settingsAudioMuteToggle)
      }

      Section("AUHAL Real-Time Output Status") {
        LabeledContent("Output Latency") {
          Text(String(format: "%.2f ms", session.audioTelemetry.latencyMs))
            .font(DesignTokens.monoTelemetryFont)
            .monospacedDigit()
        }

        LabeledContent("Hardware Buffer") {
          Text("\(session.audioTelemetry.hardwareBufferFrames) frames @ 48 kHz")
            .font(DesignTokens.monoTelemetryFont)
            .monospacedDigit()
        }

        LabeledContent("Audio Workgroup") {
          Text(session.audioTelemetry.workgroupJoined ? "Joined" : "Standby")
            .foregroundStyle(
              session.audioTelemetry.workgroupJoined
                ? DesignTokens.statusSuccess(for: colorScheme)
                : .secondary
            )
        }

        LabeledContent("Audio Work Interval") {
          Text(session.audioTelemetry.workIntervalActive ? "Active" : "Standby")
            .foregroundStyle(
              session.audioTelemetry.workIntervalActive
                ? DesignTokens.statusSuccess(for: colorScheme)
                : .secondary
            )
        }

        LabeledContent("Active XMA2 Contexts") {
          Text("\(session.audioTelemetry.xmaContextsActive) / 320")
            .font(DesignTokens.monoTelemetryFont)
            .monospacedDigit()
        }

        LabeledContent("Buffer Underruns") {
          Text("\(session.audioTelemetry.underruns)")
            .font(DesignTokens.monoTelemetryFont)
            .monospacedDigit()
            .foregroundStyle(
              session.audioTelemetry.underruns == 0
                ? DesignTokens.statusSuccess(for: colorScheme)
                : DesignTokens.statusWarning(for: colorScheme)
            )
        }
      }
    }
    .formStyle(.grouped)
    .accessibilityIdentifier(AccessibilityID.settingsTabAudio)
  }
}
