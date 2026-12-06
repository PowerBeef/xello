// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import SwiftUI

/// Settings > Input (`settings.tab.input`) featuring a heap-free `InlineArray<4, ControllerSlotInfo>`
/// 4-player Xbox 360 grid, rumble toggle, and macOS 27 Guide button settings integration.
struct InputSettingsView: View {
  let session: EmulatorSession

  @Environment(\.colorScheme) private var colorScheme

  var body: some View {
    Form {
      Section("Connected Controllers (Slots 1–4)") {
        LazyVGrid(
          columns: [
            GridItem(.flexible(), spacing: DesignTokens.Spacing.md),
            GridItem(.flexible(), spacing: DesignTokens.Spacing.md),
          ],
          spacing: DesignTokens.Spacing.md
        ) {
          ForEach(0..<4, id: \.self) { index in
            ControllerSlotCardView(
              slot: session.controllerSlots[index],
              index: index,
              isPrimaryRumbleSlot: index == firstConnectedSlotIndex,
              rumbleEnabled: session.effectiveRumbleEnabled,
              onTestRumble: {
                _ = session.testControllerRumble(userIndex: UInt32(index))
              }
            )
          }
        }
        .padding(.vertical, DesignTokens.Spacing.xs)
      }

      Section("Haptics & Rumble") {
        Toggle(
          "Dual-Motor Controller Rumble (CoreHaptics)",
          isOn: Binding(
            get: { session.effectiveRumbleEnabled },
            set: { session.updateRumbleEnabled($0) }
          )
        )
        .accessibilityIdentifier(AccessibilityID.settingsRumbleToggle)

        if let rumbleFeedback = session.rumbleTestFeedback, !rumbleFeedback.isEmpty {
          Label(rumbleFeedback, systemImage: "waveform.path")
            .font(.caption)
            .foregroundStyle(DesignTokens.statusInfo(for: colorScheme))
            .fixedSize(horizontal: false, vertical: true)
        }
      }

      Section("Anti-Drift Deadzones (Optional)") {
        deadzoneSliderRow(
          title: "Left Stick Deadzone",
          percent: Binding(
            get: { Double(session.effectiveLeftDeadzonePercent) },
            set: { session.updateLeftDeadzonePercent(Int($0.rounded())) }
          ),
          accessibilityID: AccessibilityID.settingsLeftDeadzoneSlider
        )

        deadzoneSliderRow(
          title: "Right Stick Deadzone",
          percent: Binding(
            get: { Double(session.effectiveRightDeadzonePercent) },
            set: { session.updateRightDeadzonePercent(Int($0.rounded())) }
          ),
          accessibilityID: AccessibilityID.settingsRightDeadzoneSlider
        )

        deadzoneSliderRow(
          title: "Trigger Threshold",
          percent: Binding(
            get: { Double(session.effectiveTriggerThresholdPercent) },
            set: { session.updateTriggerThresholdPercent(Int($0.rounded())) }
          ),
          accessibilityID: AccessibilityID.settingsTriggerThresholdSlider
        )

        Text(
          "Xbox 360 titles apply their own internal stick deadzones. Keep at 0% for authentic "
            + "1:1 hardware precision; increase up to 25% only to suppress physical stick drift."
        )
        .font(.caption)
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
      }

      Section("macOS 27 Xbox Guide Button") {
        LabeledContent("Guide Button Routing") {
          HStack(spacing: DesignTokens.Spacing.xs) {
            Circle()
              .fill(guideStatusColor)
              .frame(width: 8, height: 8)
            Text(session.guideButtonAction.displayLabel)
              .font(.callout.weight(.medium))
              .foregroundStyle(guideStatusColor)
          }
        }

        Text(session.guideButtonAction.guidanceText)
          .font(.caption)
          .foregroundStyle(.secondary)
          .fixedSize(horizontal: false, vertical: true)

        HStack {
          Button {
            session.openGuideButtonSettings()
          } label: {
            Label("Open Controller Settings", systemImage: "gearshape")
          }
          .buttonStyle(.bordered)
          .accessibilityIdentifier(AccessibilityID.settingsGuideButtonSettings)
          .accessibilityHint(
            "Opens macOS 27 Controller Home Button Settings to configure Defer to App"
          )

          Spacer()

          Button("Refresh") {
            session.refreshTelemetry()
          }
          .buttonStyle(.borderless)
          .font(.caption)
        }

        if let feedback = session.guideSettingsFeedback, !feedback.isEmpty {
          Label(feedback, systemImage: "exclamationmark.triangle.fill")
            .font(.caption)
            .foregroundStyle(DesignTokens.statusError(for: colorScheme))
        }
      }
    }
    .formStyle(.grouped)
    .accessibilityIdentifier(AccessibilityID.settingsPaneInput)
  }

  private var firstConnectedSlotIndex: Int {
    for idx in 0..<4 where session.controllerSlots[idx].connected {
      return idx
    }
    return 0
  }

  private func deadzoneSliderRow(
    title: String,
    percent: Binding<Double>,
    accessibilityID: String
  ) -> some View {
    let wholePercent = Int(percent.wrappedValue.rounded())
    let valueLabel = wholePercent == 0 ? "0% (Raw)" : "\(wholePercent)%"
    return LabeledContent(title) {
      HStack(spacing: DesignTokens.Spacing.sm) {
        Slider(value: percent, in: 0...Double(AppPreferences.maxDeadzonePercent), step: 1)
          .frame(width: 160)
          .accessibilityIdentifier(accessibilityID)
          .accessibilityLabel(title)
          .accessibilityValue(valueLabel)
        Text(valueLabel)
          .font(DesignTokens.monoTelemetryFont)
          .monospacedDigit()
          .foregroundStyle(wholePercent == 0 ? .secondary : .primary)
          .frame(width: 68, alignment: .trailing)
      }
    }
  }

  private var guideStatusColor: Color {
    switch session.guideButtonAction {
    case .deferToApp:
      return DesignTokens.statusSuccess(for: colorScheme)
    case .systemDefault:
      return DesignTokens.statusWarning(for: colorScheme)
    case .disabled, .unknown:
      return .secondary
    }
  }
}

private struct ControllerSlotCardView: View {
  let slot: ControllerSlotInfo
  let index: Int
  let isPrimaryRumbleSlot: Bool
  let rumbleEnabled: Bool
  let onTestRumble: () -> Void

  @Environment(\.colorScheme) private var colorScheme
  @Environment(\.colorSchemeContrast) private var colorSchemeContrast

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.xs) {
      VStack(alignment: .leading, spacing: DesignTokens.Spacing.xs) {
        headerRow
        Text(slot.displayTitle)
          .font(.callout)
          .foregroundStyle(slot.connected ? .primary : .secondary)
          .lineLimit(1)
        capabilityRow
      }
      .accessibilityElement(children: .combine)
      .accessibilityIdentifier(AccessibilityID.settingsControllerSlot(index))
      .accessibilityLabel("Controller Slot \(index + 1)")
      .accessibilityValue(slot.accessibilitySummary)

      if slot.connected {
        HStack {
          Spacer()
          Button("Test Rumble", action: onTestRumble)
            .buttonStyle(.bordered)
            .controlSize(.mini)
            .disabled(!rumbleEnabled)
            .accessibilityIdentifier(
              isPrimaryRumbleSlot
                ? AccessibilityID.settingsTestRumbleButton
                : AccessibilityID.settingsTestRumbleButton(slot: index)
            )
            .accessibilityLabel("Test Rumble Player \(index + 1)")
            .accessibilityHint("Sends a 250 millisecond dual-motor rumble test pulse")
        }
        .padding(.top, 2)
      }
    }
    .padding(10)
    .frame(maxWidth: .infinity, alignment: .leading)
    .background(
      RoundedRectangle(cornerRadius: DesignTokens.Radius.sm, style: .continuous)
        .fill(DesignTokens.surfaceElevated(for: colorScheme))
    )
    .overlay(
      RoundedRectangle(cornerRadius: DesignTokens.Radius.sm, style: .continuous)
        .strokeBorder(
          DesignTokens.borderSubtle(for: colorScheme, contrast: colorSchemeContrast),
          lineWidth: 0.75
        )
    )
  }

  private var headerRow: some View {
    HStack(spacing: DesignTokens.Spacing.xs) {
      Image(systemName: slot.kind.symbolName)
        .foregroundStyle(
          slot.connected ? DesignTokens.statusSuccess(for: colorScheme) : .secondary
        )
      Text("Player \(index + 1)")
        .font(.subheadline.weight(.semibold))
      Spacer()
      if let battery = slot.batteryPercentageText {
        Text(battery)
          .font(DesignTokens.monoTelemetryFont)
          .monospacedDigit()
          .foregroundStyle(.secondary)
      }
    }
  }

  @ViewBuilder
  private var capabilityRow: some View {
    if slot.connected {
      HStack(spacing: DesignTokens.Spacing.xs) {
        capabilityTag(slot.kind.displayName)
        if slot.hasDualHandleHaptics {
          capabilityTag("Dual Haptics")
        } else if slot.hasHaptics {
          capabilityTag("Haptics")
        }
        if slot.hasImpulseTriggers {
          capabilityTag("Impulse")
        } else if slot.hasAdaptiveTriggers {
          capabilityTag("Adaptive")
        }
      }
    } else {
      Text("Awaiting GameController")
        .font(.caption2)
        .foregroundStyle(.tertiary)
    }
  }

  private func capabilityTag(_ text: String) -> some View {
    Text(text)
      .font(.system(size: 10, weight: .medium))
      .foregroundStyle(.secondary)
      .padding(.horizontal, 6)
      .padding(.vertical, 2)
      .background(
        RoundedRectangle(cornerRadius: DesignTokens.Radius.xs, style: .continuous)
          .fill(DesignTokens.surfaceSidebar)
      )
  }
}
