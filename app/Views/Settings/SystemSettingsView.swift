// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import AppKit
import SwiftUI

/// Settings > System & Caches (`settings.tab.system`) managing Tier-2 `.xlaot` AOT cache,
/// `MTL4Archive` shader archive footprint, and clean-room storage locations.
struct SystemSettingsView: View {
  let session: EmulatorSession

  @Environment(\.colorScheme) private var colorScheme
  @State private var confirmClearAot = false
  @State private var confirmClearShaders = false

  var body: some View {
    Form {
      Section("Tier-2 AOT Cache (.xlaot)") {
        Toggle(
          "Enable Background Efficiency-Core AOT Cache",
          isOn: Binding(
            get: { session.preferences.aotCacheEnabled },
            set: { session.updateAotCacheEnabled($0) }
          )
        )
        .accessibilityIdentifier(AccessibilityID.settingsAotCacheToggle)

        LabeledContent("Warm-Boot Load Time") {
          Text(String(format: "%.1f ms", session.performanceTelemetry.aotWarmLoadMs))
            .font(DesignTokens.monoTelemetryFont)
            .monospacedDigit()
        }

        LabeledContent("Cached Functions / Gameplay W^X Toggles") {
          let activeFuncs = session.performanceTelemetry.aotActiveFunctions
          let wxToggles = session.performanceTelemetry.aotGameplayWxToggles
          Text("\(activeFuncs) funcs · \(wxToggles) W^X")
            .font(DesignTokens.monoTelemetryFont)
            .monospacedDigit()
        }

        LabeledContent("On-Disk Footprint") {
          HStack(spacing: DesignTokens.Spacing.md) {
            Text(
              ByteCountFormatter.string(
                fromByteCount: Int64(session.aotCacheBytesOnDisk),
                countStyle: .file
              )
            )
            .font(DesignTokens.monoTelemetryFont)
            .monospacedDigit()

            Button("Clear AOT Cache", role: .destructive) {
              confirmClearAot = true
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .accessibilityIdentifier(AccessibilityID.settingsClearAotCacheButton)
          }
        }
      }

      Section("Metal 4.1 Shader Archive (MTL4Archive)") {
        Toggle(
          "Enable Persistent Metal 4.1 Shader Cache",
          isOn: Binding(
            get: { session.preferences.shaderCacheEnabled },
            set: { session.updateShaderCacheEnabled($0) }
          )
        )
        .accessibilityIdentifier(AccessibilityID.settingsShaderCacheToggle)

        LabeledContent("Archive Load Time") {
          Text(String(format: "%.1f ms", session.performanceTelemetry.shaderArchiveLoadMs))
            .font(DesignTokens.monoTelemetryFont)
            .monospacedDigit()
        }

        LabeledContent("On-Disk Footprint") {
          HStack(spacing: DesignTokens.Spacing.md) {
            Text(
              ByteCountFormatter.string(
                fromByteCount: Int64(session.shaderCacheBytesOnDisk),
                countStyle: .file
              )
            )
            .font(DesignTokens.monoTelemetryFont)
            .monospacedDigit()

            Button("Clear Shader Cache", role: .destructive) {
              confirmClearShaders = true
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .accessibilityIdentifier(AccessibilityID.settingsClearShaderCacheButton)
          }
        }
      }

      Section("Content & DLC Licensing") {
        Picker(
          "Content & DLC License Mask",
          selection: Binding(
            get: { session.preferences.licenseMask },
            set: { session.updateLicenseMask($0) }
          )
        ) {
          ForEach(LicenseMaskOption.allCases) { option in
            Text(option.displayLabel).tag(option)
          }
        }
        .accessibilityIdentifier(AccessibilityID.settingsLicenseMaskPicker)
        .accessibilityValue(session.preferences.licenseMask.displayLabel)

        Text(
          "Sets the offline Xbox 360 XAM license bitmask (xam.license_mask). "
            + "Full Retail (-1) unlocks full titles and local DLC; Trial (0) emulates "
            + "unlicensed trial mode."
        )
        .font(.caption)
        .foregroundStyle(.secondary)
      }

      Section("System Link Networking") {
        Picker(
          "Network Mode",
          selection: Binding(
            get: { session.preferences.networkMode },
            set: { session.updateNetworkMode($0) }
          )
        ) {
          ForEach(NetworkModeOption.allCases) { option in
            Text(option.displayLabel).tag(option)
          }
        }
        .accessibilityIdentifier(AccessibilityID.settingsNetworkModePicker)
        .accessibilityValue(session.preferences.networkMode.displayLabel)

        systemLinkStatusRow

        Text(
          "Configures Xbox 360 System Link networking (net.mode). Offline isolates sockets locally; "
            + "System Link (LAN) advertises Bonjour (_xello-syslink._udp) and bridges LAN UDP/TCP."
        )
        .font(.caption)
        .foregroundStyle(.secondary)
      }

      Section("Clean-Room & Local Storage") {
        LabeledContent("Core HLE Kernel Status") {
          Label("Clean-Room BSD-3-Clause (Zero Firmware Required)", systemImage: "checkmark.shield")
            .font(.caption)
            .foregroundStyle(DesignTokens.statusSuccess(for: colorScheme))
        }

        LabeledContent("Application Support") {
          Button("Reveal in Finder") {
            let dir = XelloStoragePaths.applicationSupportDirectory
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            NSWorkspace.shared.activateFileViewerSelecting([dir])
          }
          .buttonStyle(.bordered)
          .controlSize(.small)
        }

        LabeledContent("Local Caches") {
          Button("Reveal in Finder") {
            let dir = XelloStoragePaths.cachesDirectory
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            NSWorkspace.shared.activateFileViewerSelecting([dir])
          }
          .buttonStyle(.bordered)
          .controlSize(.small)
        }

        if let status = session.cacheStatusMessage {
          Text(status)
            .font(.caption)
            .foregroundStyle(DesignTokens.statusInfo(for: colorScheme))
        }
      }
    }
    .formStyle(.grouped)
    .accessibilityIdentifier(AccessibilityID.settingsPaneSystem)
    .onAppear {
      session.refreshCacheFootprintAsync()
    }
    .confirmationDialog(
      "Clear Tier-2 AOT Cache?",
      isPresented: $confirmClearAot,
      titleVisibility: .visible
    ) {
      Button("Clear AOT Cache", role: .destructive) {
        session.clearCaches(aot: true, shaders: false)
      }
      Button("Cancel", role: .cancel) {}
    } message: {
      Text(
        "Removes compiled .xlaot cache files. Games remain untouched and will regenerate "
          + "AOT caches in the background on next boot."
      )
    }
    .confirmationDialog(
      "Clear Metal 4.1 Shader Cache?",
      isPresented: $confirmClearShaders,
      titleVisibility: .visible
    ) {
      Button("Clear Shader Cache", role: .destructive) {
        session.clearCaches(aot: false, shaders: true)
      }
      Button("Cancel", role: .cancel) {}
    } message: {
      Text(
        "Removes cached MTL4Archive shader binaries. Pipelines will recompile "
          + "asynchronously via MTL4Compiler on next launch."
      )
    }
  }

  private var systemLinkStatusRow: some View {
    let net = session.networkTelemetry
    let statusTint: Color = {
      if net.mode == .offline { return .secondary }
      return net.bonjourActive
        ? DesignTokens.statusSuccess(for: colorScheme)
        : DesignTokens.statusInfo(for: colorScheme)
    }()

    return LabeledContent("System Link LAN Status") {
      VStack(alignment: .trailing, spacing: 2) {
        HStack(spacing: 6) {
          Circle()
            .fill(statusTint)
            .frame(width: 7, height: 7)
          Text(net.statusLabel)
            .font(.callout.weight(.medium))
            .foregroundStyle(statusTint)
          Text("·")
            .foregroundStyle(.secondary)
          Text(net.peerCountLabel)
            .font(DesignTokens.monoTelemetryFont)
            .monospacedDigit()
            .foregroundStyle(.primary)
        }
        Text("\(net.serviceType) · \(net.formattedAddress):\(net.systemLinkPort)")
          .font(DesignTokens.monoTelemetryFont)
          .monospacedDigit()
          .foregroundStyle(.secondary)
      }
    }
    .accessibilityElement(children: .combine)
    .accessibilityIdentifier(AccessibilityID.settingsSystemLinkStatus)
    .accessibilityLabel("System Link LAN Status")
    .accessibilityValue("\(net.compactSummary), service \(net.serviceType)")
  }
}
