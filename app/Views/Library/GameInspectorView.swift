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
  @State private var titlePatches: [TitlePatchInfo] = []
  @State private var patchStatusMessage: String?
  @State private var saveSummary: TitleSaveDataSummary?
  @State private var contentSummary: TitleContentSummary?
  @State private var contentRefreshNonce = 0

  // Scoped quick override pickers synchronized to TOML source
  @State private var quickEdramMode = "inherit"
  @State private var quickUpscaler = "inherit"
  @State private var quickEdrEnabled = "inherit"
  @State private var quickProtectZero = "inherit"
  @State private var quickForceStereo = "inherit"

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: DesignTokens.Spacing.lg) {
        headerSection
        Divider()
        metadataSection
        Divider()
        compatibilityNotesSection
        Divider()
        GameInspectorSaveDataSection(
          titleIDHex: game.titleIDHex,
          titleName: game.titleName,
          summary: saveSummary,
          onRefresh: { contentRefreshNonce += 1 }
        )
        Divider()
        GameInspectorDlcUpdatesSection(
          titleIDHex: game.titleIDHex,
          titleName: game.titleName,
          summary: contentSummary,
          onRefresh: { contentRefreshNonce += 1 }
        )
        Divider()
        GameInspectorPatchesSection(
          titleIDHex: game.titleIDHex,
          patches: titlePatches,
          statusMessage: patchStatusMessage,
          onToggle: { patch, enabled in
            togglePatch(patch, enabled: enabled)
          },
          onReset: {
            resetPatchOverrides()
          }
        )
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
    .task(id: "\(game.id)-\(contentRefreshNonce)") {
      let discPaths = game.discs.map(\.path)
      async let saves = SaveAndContentService.inspectSaveDataAsync(titleIDHex: game.titleIDHex)
      async let content = SaveAndContentService.inspectInstalledContentAsync(
        titleIDHex: game.titleIDHex,
        discPaths: discPaths
      )
      let loadedSaves = await saves
      let loadedContent = await content
      guard !Task.isCancelled else { return }
      saveSummary = loadedSaves
      contentSummary = loadedContent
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

          CompatibilityStatusBadge(
            status: session.compatibilityStatus(for: game),
            compact: false,
            accessibilityID: AccessibilityID.libraryCompatBadge
          )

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
              Text(disc.formattedSize)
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
    let matrixEntry = session.compatibilityEntry(for: game)
    return VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      HStack(alignment: .firstTextBaseline) {
        Text("Compatibility Profile")
          .font(.headline)
        Spacer()
        if let entry = matrixEntry, !entry.engine.isEmpty {
          Text(entry.engine)
            .font(.caption)
            .foregroundStyle(.secondary)
        }
      }

      if let entry = matrixEntry, !entry.stressors.isEmpty {
        Text("Stressors: \(entry.stressors.joined(separator: ", "))")
          .font(DesignTokens.monoTelemetryFont)
          .foregroundStyle(.secondary)
          .fixedSize(horizontal: false, vertical: true)
      }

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

      triStateBoolRow("Native EDR / HDR", selection: $quickEdrEnabled)
      triStateBoolRow("Protect Zero Page", selection: $quickProtectZero)
      triStateBoolRow("Force Stereo (5.1 → 2.0)", selection: $quickForceStereo)

      Button("Apply Quick Overrides to TOML") {
        applyQuickOverridesToToml()
      }
      .buttonStyle(.bordered)
      .controlSize(.small)
    }
  }

  private func triStateBoolRow(_ label: String, selection: Binding<String>) -> some View {
    LabeledContent(label) {
      Picker(label, selection: selection) {
        Text("Inherit Global").tag("inherit")
        Text("Enabled").tag("true")
        Text("Disabled").tag("false")
      }
      .labelsHidden()
      .frame(width: 140)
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
}

extension GameInspectorView {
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
    let parsed = ProfileTomlService.extractQuickOverrides(
      from: loaded.content,
      fallbackEdramMode: game.defaultEdramMode
    )
    quickEdramMode = parsed.edramMode
    quickUpscaler = parsed.upscaler
    quickEdrEnabled = parsed.hdrEdr
    quickProtectZero = parsed.protectZero
    quickForceStereo = parsed.forceStereo
    titlePatches = session.loadTitlePatches(forTitleID: game.titleID)
    patchStatusMessage = nil
  }

  private func togglePatch(_ patch: TitlePatchInfo, enabled: Bool) {
    guard session.setTitlePatchEnabled(titleID: game.titleID, patchName: patch.name, enabled: enabled)
    else {
      patchStatusMessage = "Could not save patch override for \(patch.name)."
      return
    }
    titlePatches = session.loadTitlePatches(forTitleID: game.titleID)
    let stateLabel = enabled ? "Enabled" : "Disabled"
    patchStatusMessage = "\(stateLabel) \"\(patch.name)\" for next launch."
  }

  private func resetPatchOverrides() {
    guard session.resetTitlePatchOverrides(forTitleID: game.titleID) else {
      patchStatusMessage = "Could not reset patch overrides for \(game.titleIDHex)."
      return
    }
    titlePatches = session.loadTitlePatches(forTitleID: game.titleID)
    patchStatusMessage = "Restored default patch states for \(game.titleIDHex)."
  }

  private func applyQuickOverridesToToml() {
    let overrides = ProfileQuickOverrides(
      edramMode: quickEdramMode,
      upscaler: quickUpscaler,
      hdrEdr: quickEdrEnabled,
      protectZero: quickProtectZero,
      forceStereo: quickForceStereo
    )
    tomlSource = ProfileTomlService.mergingQuickOverrides(
      overrides,
      into: tomlSource,
      titleName: game.titleName,
      titleIDHex: game.titleIDHex,
      engineFamily: game.engineFamily
    )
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
