// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import SwiftUI

/// Trailing Per-Game Inspector & inline TOML override workbench (`library.inspector`).
struct GameInspectorView: View {
  let game: LibraryGameItem
  let session: EmulatorSession

  @Environment(\.colorScheme) private var colorScheme
  @Environment(\.colorSchemeContrast) private var colorSchemeContrast

  @State private var tomlSource = ""
  @State private var isUserOverride = false
  @State private var isEditorExpanded = false
  @State private var validationIssue: TomlValidationIssue?
  @State private var saveConfirmation: String?
  @State private var discoveredExecutables: [PackageExecutableEntry] = []
  @State private var selectedXexRelativePath = ""

  // Scoped quick override pickers synchronized to TOML source
  @State private var quickEdramMode = "inherit"
  @State private var quickUpscaler = "inherit"
  @State private var quickEdrEnabled = true
  @State private var quickProtectZero = true
  @State private var quickForceStereo = false

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: DesignTokens.Spacing.lg) {
        headerSection
        Divider()
        metadataSection
        Divider()
        compatibilityNotesSection
        Divider()
        quickOverridesSection
        Divider()
        tomlEditorSection
      }
      .padding(DesignTokens.Spacing.lg)
    }
    .background(DesignTokens.surfaceSidebar)
    .accessibilityIdentifier(AccessibilityID.libraryInspector)
    .onAppear {
      loadProfileState()
    }
    .onChange(of: game.id) {
      loadProfileState()
    }
    .task(id: game.id) {
      let entries = await EmulatorSession.discoverExecutables(at: game.primaryPath)
      guard !Task.isCancelled else { return }
      discoveredExecutables = entries
      let saved = session.selectedXexByGameID[game.id]
      if let saved, entries.contains(where: { $0.relativePath == saved }) {
        selectedXexRelativePath = saved
      } else {
        selectedXexRelativePath = entries.first?.relativePath ?? ""
      }
    }
    .onChange(of: selectedXexRelativePath) {
      if discoveredExecutables.count > 1 && !selectedXexRelativePath.isEmpty {
        session.selectedXexByGameID[game.id] = selectedXexRelativePath
      } else {
        session.selectedXexByGameID.removeValue(forKey: game.id)
      }
    }
  }

  private var headerSection: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.md) {
      HStack(alignment: .top, spacing: DesignTokens.Spacing.md) {
        RoundedRectangle(cornerRadius: DesignTokens.Radius.sm, style: .continuous)
          .fill(DesignTokens.accentTintGlass)
          .frame(width: 52, height: 72)
          .overlay {
            Text(game.monogramLetters)
              .font(.headline.weight(.semibold))
              .foregroundStyle(.white)
          }

        VStack(alignment: .leading, spacing: DesignTokens.Spacing.xs) {
          Text(game.titleName)
            .font(.headline)
            .foregroundStyle(.primary)
            .fixedSize(horizontal: false, vertical: true)

          Text(game.titleIDHex)
            .font(DesignTokens.monoTelemetryFont)
            .monospacedDigit()
            .foregroundStyle(.secondary)

          Text(
            isUserOverride
              ? "Precedence: User Profile Override"
              : (game.hasProfile
                ? "Precedence: Bundled Title Profile"
                : "Precedence: Global Default")
          )
          .font(.caption)
          .foregroundStyle(
            isUserOverride
              ? DesignTokens.statusInfo(for: colorScheme)
              : .secondary
          )
        }
      }

      if discoveredExecutables.count > 1 {
        VStack(alignment: .leading, spacing: DesignTokens.Spacing.xs) {
          Text("Executable (.xex)")
            .font(.caption)
            .foregroundStyle(.secondary)
          Picker("Executable (.xex)", selection: $selectedXexRelativePath) {
            ForEach(discoveredExecutables) { entry in
              Text(entry.displayLabel).tag(entry.relativePath)
            }
          }
          .labelsHidden()
          .frame(maxWidth: .infinity)
          .accessibilityIdentifier(AccessibilityID.libraryXexPicker)
        }
      }

      Button {
        let chosenXex =
          discoveredExecutables.count > 1 && !selectedXexRelativePath.isEmpty
          ? selectedXexRelativePath
          : nil
        session.launch(game: game, xexRelativePath: chosenXex)
      } label: {
        Label("Play Title", systemImage: "play.fill")
          .frame(maxWidth: .infinity)
      }
      .buttonStyle(.borderedProminent)
      .tint(DesignTokens.accentTintGlass)
      .controlSize(.large)
      .accessibilityLabel("Play \(game.titleName)")
    }
  }

  private var metadataSection: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      Text("Package Metadata")
        .font(.headline)

      Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 6) {
        metadataRow("Format", value: game.packageFormat)
        metadataRow("Title ID", value: game.titleIDHex, monospaced: true)
        metadataRow("Media ID", value: game.mediaIDHex, monospaced: true)
        metadataRow("Size", value: game.formattedSize, monospaced: true)
        metadataRow("PDATA Functions", value: "\(game.pdataFunctionCount)", monospaced: true)
        if !game.engineFamily.isEmpty {
          metadataRow("Engine", value: game.engineFamily)
        }
      }

      if game.isMultiDisc {
        VStack(alignment: .leading, spacing: DesignTokens.Spacing.xs) {
          Text("Disc Pairing (\(game.discs.count) Discs)")
            .font(.subheadline.weight(.medium))
            .padding(.top, DesignTokens.Spacing.xs)
          ForEach(game.discs) { disc in
            HStack {
              Label(disc.displayLabel, systemImage: "opticaldisc")
                .font(.caption)
              Spacer()
              Text(
                ByteCountFormatter.string(
                  fromByteCount: Int64(disc.fileSizeBytes),
                  countStyle: .file
                )
              )
              .font(DesignTokens.monoTelemetryFont)
              .monospacedDigit()
              .foregroundStyle(.secondary)
            }
          }
        }
      }
    }
  }

  private var compatibilityNotesSection: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      Text("Compatibility Profile")
        .font(.headline)

      if let notes = ProfileTomlService.extractNotes(from: tomlSource), !notes.isEmpty {
        Text(notes)
          .font(.callout)
          .foregroundStyle(.secondary)
          .fixedSize(horizontal: false, vertical: true)
      } else {
        Text(
          "No custom compatibility notes for \(game.titleIDHex). "
            + "Standard clean-room Xbox 360 HLE and Metal 4.1 defaults apply."
        )
        .font(.callout)
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
      }
    }
  }

  private var quickOverridesSection: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      Text("Quick Overrides")
        .font(.headline)

      LabeledContent("eDRAM Mode") {
        Picker("eDRAM Mode", selection: $quickEdramMode) {
          Text("Inherit Global").tag("inherit")
          Text("Auto").tag("auto")
          Text("Tier-A").tag("tier_a")
          Text("Tier-B").tag("tier_b")
        }
        .labelsHidden()
        .frame(width: 140)
      }

      LabeledContent("MetalFX Mode") {
        Picker("MetalFX Mode", selection: $quickUpscaler) {
          Text("Inherit Global").tag("inherit")
          Text("Off").tag("none")
          Text("Spatial").tag("spatial")
          Text("Temporal").tag("temporal")
        }
        .labelsHidden()
        .frame(width: 140)
      }

      Toggle("Native EDR / HDR", isOn: $quickEdrEnabled)
      Toggle("Protect Zero Page", isOn: $quickProtectZero)
      Toggle("Force Stereo (5.1 → 2.0)", isOn: $quickForceStereo)

      Button("Apply Quick Overrides to TOML") {
        applyQuickOverridesToToml()
      }
      .buttonStyle(.bordered)
      .controlSize(.small)
    }
  }

  private var tomlEditorSection: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      DisclosureGroup("TOML Override Source", isExpanded: $isEditorExpanded) {
        VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
          TextEditor(text: $tomlSource)
            .font(DesignTokens.monoCodeFont)
            .frame(minHeight: 160, maxHeight: 240)
            .padding(DesignTokens.Spacing.sm)
            .background(
              RoundedRectangle(cornerRadius: DesignTokens.Radius.sm, style: .continuous)
                .fill(DesignTokens.surfaceElevated(for: colorScheme))
            )
            .overlay(
              RoundedRectangle(cornerRadius: DesignTokens.Radius.sm, style: .continuous)
                .strokeBorder(
                  validationIssue != nil
                    ? DesignTokens.statusError(for: colorScheme)
                    : DesignTokens.borderSubtle(for: colorScheme, contrast: colorSchemeContrast),
                  lineWidth: validationIssue != nil ? 1.5 : 0.75
                )
            )
            .accessibilityIdentifier(AccessibilityID.libraryTomlEditor)
            .accessibilityLabel("Per-Title TOML Override Editor")
            .onChange(of: tomlSource) {
              validationIssue = ProfileTomlService.validateSyntax(
                tomlSource,
                expectedTitleID: game.titleID
              )
              saveConfirmation = nil
            }

          if let issue = validationIssue {
            Label(issue.message, systemImage: "exclamationmark.triangle.fill")
              .font(.caption)
              .foregroundStyle(DesignTokens.statusError(for: colorScheme))
          } else if let confirmation = saveConfirmation {
            Label(confirmation, systemImage: "checkmark.circle.fill")
              .font(.caption)
              .foregroundStyle(DesignTokens.statusSuccess(for: colorScheme))
          }

          HStack {
            Button("Save Override") {
              saveProfile()
            }
            .buttonStyle(.borderedProminent)
            .tint(DesignTokens.accentTintGlass)
            .disabled(validationIssue != nil || game.titleID == 0)

            Button("Reset to Default Profile") {
              resetProfileToDefault()
            }
            .buttonStyle(.bordered)
            .disabled(!isUserOverride)
          }
          .controlSize(.small)
        }
        .padding(.top, DesignTokens.Spacing.sm)
      }
      .font(.headline)
    }
  }

  private func metadataRow(
    _ label: String,
    value: String,
    monospaced: Bool = false
  ) -> some View {
    GridRow {
      Text(label)
        .font(.caption)
        .foregroundStyle(.secondary)
      if monospaced {
        Text(value)
          .font(DesignTokens.monoTelemetryFont)
          .monospacedDigit()
          .foregroundStyle(.primary)
          .textSelection(.enabled)
      } else {
        Text(value)
          .font(.callout)
          .foregroundStyle(.primary)
      }
    }
  }

  private func loadProfileState() {
    let loaded = ProfileTomlService.loadProfile(
      titleID: game.titleID,
      userProfilesDir: session.userProfilesDir,
      bundledProfilesDir: session.bundledProfilesDir
    )
    tomlSource = loaded.content
    isUserOverride = loaded.isUserOverride
    validationIssue = ProfileTomlService.validateSyntax(
      loaded.content,
      expectedTitleID: game.titleID
    )
    saveConfirmation = nil
    quickEdramMode = game.defaultEdramMode.isEmpty ? "inherit" : game.defaultEdramMode
    quickUpscaler = "inherit"
    quickEdrEnabled = !loaded.content.contains("edr_enabled = false")
    quickProtectZero = !loaded.content.contains("protect_zero = false")
    quickForceStereo = loaded.content.contains("force_stereo = true")
  }

  private func applyQuickOverridesToToml() {
    let escapedName =
      game.titleName
      .replacingOccurrences(of: "\\", with: "\\\\")
      .replacingOccurrences(of: "\"", with: "\\\"")
    var lines = [
      "# Per-TitleID CVar overrides for \(game.titleIDHex)",
      "title_name = \"\(escapedName)\"",
      "title_id = \"\(game.titleIDHex)\"",
    ]
    let existingNotes = ProfileTomlService.extractNotes(from: tomlSource)
    if let existingNotes, !existingNotes.isEmpty {
      let safeNotes = existingNotes.replacingOccurrences(of: "\"\"\"", with: "\\\"\\\"\\\"")
      lines.append("notes = \"\"\"\(safeNotes)\"\"\"")
    }
    if !game.engineFamily.isEmpty {
      let escapedFamily =
        game.engineFamily
        .replacingOccurrences(of: "\\", with: "\\\\")
        .replacingOccurrences(of: "\"", with: "\\\"")
      lines.append("")
      lines.append("[engine]")
      lines.append("family = \"\(escapedFamily)\"")
    }
    lines.append("")
    lines.append("[cvars.gpu]")
    if quickEdramMode != "inherit" {
      lines.append("edram_mode = \"\(quickEdramMode)\"")
    }
    if quickUpscaler != "inherit" {
      lines.append("metalfx_mode = \"\(quickUpscaler)\"")
    }
    lines.append("edr_enabled = \(quickEdrEnabled ? "true" : "false")")
    lines.append("")
    lines.append("[cvars.memory]")
    lines.append("protect_zero = \(quickProtectZero ? "true" : "false")")
    lines.append("")
    lines.append("[cvars.apu]")
    lines.append("force_stereo = \(quickForceStereo ? "true" : "false")")

    tomlSource = lines.joined(separator: "\n")
    isEditorExpanded = true
    saveProfile()
  }

  private func saveProfile() {
    let result = ProfileTomlService.saveUserProfile(
      titleID: game.titleID,
      toml: tomlSource,
      userProfilesDir: session.userProfilesDir
    )
    switch result {
    case .success:
      isUserOverride = true
      validationIssue = nil
      saveConfirmation = "Saved override for \(game.titleIDHex)."
      session.rescanLibrary()
    case .failure(let issue):
      validationIssue = issue
      saveConfirmation = nil
    }
  }

  private func resetProfileToDefault() {
    ProfileTomlService.removeUserOverride(
      titleID: game.titleID,
      userProfilesDir: session.userProfilesDir
    )
    loadProfileState()
    saveConfirmation = "Restored default compatibility profile."
    session.rescanLibrary()
  }
}
