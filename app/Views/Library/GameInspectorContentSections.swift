// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// Semantic compatibility badge adhering to WCAG AA >= 4.5:1 and Zero-Gray-on-Tint rules.
struct CompatibilityStatusBadge: View {
  let status: CompatibilityStatus
  var compact = false
  var accessibilityID: String?

  @Environment(\.colorScheme) private var colorScheme
  @Environment(\.colorSchemeContrast) private var colorSchemeContrast

  var body: some View {
    HStack(spacing: 4) {
      Circle()
        .fill(foregroundTint)
        .frame(width: compact ? 6 : 7, height: compact ? 6 : 7)
      Text(status.displayLabel)
        .font(compact ? .caption2.weight(.semibold) : .caption.weight(.semibold))
        .foregroundStyle(foregroundTint)
        .lineLimit(1)
        .fixedSize(horizontal: true, vertical: false)
    }
    .padding(.horizontal, compact ? 6 : 8)
    .padding(.vertical, compact ? 2 : 3)
    .background {
      ZStack {
        Capsule()
          .fill(DesignTokens.statusPillBase(for: colorScheme))
        if tintOverlayOpacity > 0 {
          Capsule()
            .fill(foregroundTint.opacity(tintOverlayOpacity))
        }
      }
    }
    .overlay(
      Capsule()
        .strokeBorder(borderStroke, lineWidth: colorSchemeContrast == .increased ? 1.0 : 0.6)
    )
    .accessibilityElement(children: .ignore)
    .accessibilityLabel("Compatibility Status")
    .accessibilityValue(status.displayLabel)
    .modifier(OptionalAccessibilityIDModifier(identifier: accessibilityID))
  }

  private var foregroundTint: Color {
    switch status {
    case .playable:
      return DesignTokens.statusSuccess(for: colorScheme, contrast: colorSchemeContrast)
    case .inGame:
      return DesignTokens.statusInfo(for: colorScheme, contrast: colorSchemeContrast)
    case .menus:
      return DesignTokens.statusWarning(for: colorScheme, contrast: colorSchemeContrast)
    case .booting, .none, .untested:
      return colorSchemeContrast == .increased ? .primary : .secondary
    }
  }

  private var tintOverlayOpacity: Double {
    switch status {
    case .playable, .inGame, .menus:
      return DesignTokens.statusPillTintOpacity(for: colorScheme, contrast: colorSchemeContrast)
    case .booting, .none, .untested:
      return 0.0
    }
  }

  private var borderStroke: Color {
    switch status {
    case .playable, .inGame, .menus:
      return foregroundTint.opacity(colorSchemeContrast == .increased ? 0.85 : 0.35)
    case .booting, .none, .untested:
      return DesignTokens.borderSubtle(for: colorScheme, contrast: colorSchemeContrast)
    }
  }
}

private struct OptionalAccessibilityIDModifier: ViewModifier {
  let identifier: String?

  func body(content: Content) -> some View {
    if let identifier, !identifier.isEmpty {
      content.accessibilityIdentifier(identifier)
    } else {
      content
    }
  }
}

/// Per-title Save Data management panel (`inspector.saveDataSection`) inspecting
/// `~/Library/Application Support/Xello/saves/<TitleID>/` with Finder reveal & atomic `.zip` export.
struct GameInspectorSaveDataSection: View {
  let titleIDHex: String
  let titleName: String
  let summary: TitleSaveDataSummary?
  let onRefresh: () -> Void

  @Environment(\.colorScheme) private var colorScheme
  @State private var feedbackMessage: String?
  @State private var feedbackIsError = false
  @State private var isExporting = false
  @State private var activeTask: Task<Void, Never>?

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      Text("Save Data")
        .font(.headline)

      if let summary {
        Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 6) {
          GridRow {
            Text("Files")
              .font(.caption)
              .foregroundStyle(.secondary)
            Text(summary.hasSaveData ? "\(summary.fileCount)" : "None")
              .font(DesignTokens.monoTelemetryFont)
              .monospacedDigit()
              .foregroundStyle(summary.hasSaveData ? .primary : .secondary)
          }
          GridRow {
            Text("Size")
              .font(.caption)
              .foregroundStyle(.secondary)
            Text(summary.formattedSize)
              .font(DesignTokens.monoTelemetryFont)
              .monospacedDigit()
              .foregroundStyle(.primary)
          }
          GridRow {
            Text("Last Modified")
              .font(.caption)
              .foregroundStyle(.secondary)
            if let modified = summary.lastModified {
              Text(modified, format: .dateTime.year().month().day().hour().minute())
                .font(DesignTokens.monoTelemetryFont)
                .monospacedDigit()
                .foregroundStyle(.primary)
            } else {
              Text("No saves yet")
                .font(.caption)
                .foregroundStyle(.secondary)
            }
          }
        }

        HStack(spacing: DesignTokens.Spacing.sm) {
          Button("Reveal Saves in Finder") {
            revealSavesInFinder(summary: summary)
          }
          .buttonStyle(.bordered)
          .controlSize(.small)

          Button("Export Save Backup…") {
            exportBackup(summary: summary)
          }
          .buttonStyle(.bordered)
          .controlSize(.small)
          .disabled(!summary.hasSaveData || isExporting)
        }
      } else {
        Text("Inspecting local save directory…")
          .font(.caption)
          .foregroundStyle(.secondary)
      }

      if let feedbackMessage {
        Label(
          feedbackMessage,
          systemImage: feedbackIsError ? "exclamationmark.triangle.fill" : "checkmark.circle.fill"
        )
        .font(.caption)
        .foregroundStyle(
          feedbackIsError
            ? DesignTokens.statusError(for: colorScheme)
            : DesignTokens.statusSuccess(for: colorScheme)
        )
        .fixedSize(horizontal: false, vertical: true)
      }
    }
    .accessibilityElement(children: .contain)
    .accessibilityIdentifier(AccessibilityID.inspectorSaveDataSection)
    .accessibilityLabel("Save Data for \(titleName)")
    .onChange(of: titleIDHex) {
      activeTask?.cancel()
      activeTask = nil
      isExporting = false
      feedbackMessage = nil
      feedbackIsError = false
    }
    .onDisappear {
      activeTask?.cancel()
      activeTask = nil
      isExporting = false
    }
  }

  private func revealSavesInFinder(summary: TitleSaveDataSummary) {
    let targetURL = summary.preferredRevealURL
    try? FileManager.default.createDirectory(at: targetURL, withIntermediateDirectories: true)
    NSWorkspace.shared.activateFileViewerSelecting([targetURL])
    onRefresh()
  }

  private func exportBackup(summary: TitleSaveDataSummary) {
    feedbackMessage = nil
    feedbackIsError = false
    let panel = NSSavePanel()
    panel.title = "Export Save Data Backup"
    panel.message = "Creates a read-only ZIP archive of saves for \(titleName) (\(titleIDHex))."
    panel.prompt = "Export Backup"
    panel.nameFieldStringValue = "Xello_\(titleIDHex)_Saves.zip"
    panel.allowedContentTypes = [.zip]
    panel.canCreateDirectories = true
    guard panel.runModal() == .OK, let destinationURL = panel.url else { return }

    activeTask?.cancel()
    isExporting = true
    let capturedTitleIDHex = titleIDHex
    activeTask = Task {
      do {
        try await SaveAndContentService.exportSaveBackupAsync(
          summary: summary,
          to: destinationURL
        )
        guard !Task.isCancelled, titleIDHex == capturedTitleIDHex else { return }
        isExporting = false
        activeTask = nil
        feedbackIsError = false
        feedbackMessage = "Exported backup to \(destinationURL.lastPathComponent)."
      } catch {
        guard !Task.isCancelled, titleIDHex == capturedTitleIDHex else { return }
        isExporting = false
        activeTask = nil
        feedbackIsError = true
        feedbackMessage = error.localizedDescription
      }
    }
  }
}

/// Per-title Installed DLC (`00000002/`) & Title Updates (`000B0000/`) panel (`inspector.dlcUpdatesSection`).
struct GameInspectorDlcUpdatesSection: View {
  let titleIDHex: String
  let titleName: String
  let summary: TitleContentSummary?
  let onRefresh: () -> Void

  @Environment(\.colorScheme) private var colorScheme
  @Environment(\.colorSchemeContrast) private var colorSchemeContrast
  @State private var feedbackMessage: String?
  @State private var feedbackIsError = false
  @State private var isInstalling = false
  @State private var activeTask: Task<Void, Never>?

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      HStack(alignment: .firstTextBaseline) {
        Text("DLC & Title Updates")
          .font(.headline)
        Spacer()
        if let summary, summary.totalInstalledCount > 0 {
          Text("\(summary.totalInstalledCount) Installed")
            .font(DesignTokens.monoTelemetryFont)
            .monospacedDigit()
            .foregroundStyle(.secondary)
        }
      }

      if let summary {
        summaryBody(summary)
      } else {
        Text("Inspecting installed STFS content packs…")
          .font(.caption)
          .foregroundStyle(.secondary)
      }

      HStack(spacing: DesignTokens.Spacing.sm) {
        Button("Install DLC / Title Update…") {
          installStfsPackage()
        }
        .buttonStyle(.bordered)
        .controlSize(.small)
        .disabled(titleIDHex == "00000000" || isInstalling)
      }

      if let feedbackMessage {
        Label(
          feedbackMessage,
          systemImage: feedbackIsError ? "exclamationmark.triangle.fill" : "checkmark.circle.fill"
        )
        .font(.caption)
        .foregroundStyle(
          feedbackIsError
            ? DesignTokens.statusError(for: colorScheme)
            : DesignTokens.statusSuccess(for: colorScheme)
        )
        .fixedSize(horizontal: false, vertical: true)
      }
    }
    .accessibilityElement(children: .contain)
    .accessibilityIdentifier(AccessibilityID.inspectorDlcUpdatesSection)
    .accessibilityLabel("Installed DLC and Title Updates for \(titleName)")
    .onChange(of: titleIDHex) {
      activeTask?.cancel()
      activeTask = nil
      isInstalling = false
      feedbackMessage = nil
      feedbackIsError = false
    }
    .onDisappear {
      activeTask?.cancel()
      activeTask = nil
      isInstalling = false
    }
  }

  @ViewBuilder
  private func summaryBody(_ summary: TitleContentSummary) -> some View {
    if summary.discEmbeddedDlcCount > 0 {
      LabeledContent("Disc-Embedded DLC") {
        Text("\(summary.discEmbeddedDlcCount) packs (read-only)")
          .font(DesignTokens.monoTelemetryFont)
          .monospacedDigit()
          .foregroundStyle(DesignTokens.statusInfo(for: colorScheme))
      }
    }

    if summary.dlcPackages.isEmpty && summary.titleUpdatePackages.isEmpty {
      Text(
        "No installed DLC (00000002) or Title Updates (000B0000) in Application Support. "
          + "Install STFS CON/PIRS/LIVE packages without modifying your read-only game folders."
      )
      .font(.callout)
      .foregroundStyle(.secondary)
      .fixedSize(horizontal: false, vertical: true)
    } else {
      VStack(alignment: .leading, spacing: DesignTokens.Spacing.xs) {
        ForEach(summary.titleUpdatePackages) { pack in
          packageRow(pack)
        }
        ForEach(summary.dlcPackages) { pack in
          packageRow(pack)
        }
      }
    }
  }

  private func packageRow(_ pack: InstalledContentPackage) -> some View {
    HStack(spacing: DesignTokens.Spacing.sm) {
      VStack(alignment: .leading, spacing: 2) {
        Text(pack.displayName)
          .font(.caption.weight(.medium))
          .foregroundStyle(.primary)
          .lineLimit(1)
        HStack(spacing: 6) {
          Text(pack.kind.displayLabel)
            .font(.caption2.weight(.semibold))
            .foregroundStyle(
              pack.kind == .titleUpdate
                ? DesignTokens.statusInfo(for: colorScheme)
                : DesignTokens.statusSuccess(for: colorScheme)
            )
          Text(pack.magicTag)
            .font(.system(size: 10, weight: .medium, design: .monospaced))
            .foregroundStyle(.secondary)
        }
      }
      Spacer(minLength: DesignTokens.Spacing.xs)
      Text(pack.formattedSize)
        .font(DesignTokens.monoTelemetryFont)
        .monospacedDigit()
        .foregroundStyle(.secondary)
    }
    .padding(DesignTokens.Spacing.sm)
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

  private func installStfsPackage() {
    feedbackMessage = nil
    feedbackIsError = false
    let panel = NSOpenPanel()
    panel.title = "Install STFS DLC or Title Update"
    panel.message =
      "Select an Xbox 360 STFS package (CON, PIRS, or LIVE). Xello copies it into "
      + "Application Support and never modifies the source folder."
    panel.prompt = "Install"
    panel.canChooseFiles = true
    panel.canChooseDirectories = false
    panel.allowsMultipleSelection = false
    panel.allowedContentTypes = [.data]
    guard panel.runModal() == .OK, let sourceURL = panel.url else { return }

    activeTask?.cancel()
    isInstalling = true
    let capturedTitleIDHex = titleIDHex
    activeTask = Task {
      do {
        let installed = try await SaveAndContentService.installStfsPackageAsync(
          from: sourceURL,
          titleIDHex: capturedTitleIDHex
        )
        guard !Task.isCancelled, titleIDHex == capturedTitleIDHex else { return }
        isInstalling = false
        activeTask = nil
        feedbackIsError = false
        feedbackMessage =
          "Installed \(installed.kind.displayLabel) \"\(installed.displayName)\" (\(installed.magicTag))."
        onRefresh()
      } catch {
        guard !Task.isCancelled, titleIDHex == capturedTitleIDHex else { return }
        isInstalling = false
        activeTask = nil
        feedbackIsError = true
        feedbackMessage = error.localizedDescription
      }
    }
  }
}

/// Per-title Load-Time Patches section inside GameInspectorView.
struct GameInspectorPatchesSection: View {
  let titleIDHex: String
  let patches: [TitlePatchInfo]
  let statusMessage: String?
  let onToggle: (TitlePatchInfo, Bool) -> Void
  let onReset: () -> Void

  @Environment(\.colorScheme) private var colorScheme
  @Environment(\.colorSchemeContrast) private var colorSchemeContrast

  private var overrideCount: Int {
    patches.filter(\.hasUserOverride).count
  }

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      HStack(alignment: .firstTextBaseline) {
        Text("Load-Time Patches")
          .font(.headline)
        Spacer()
        if overrideCount > 0 {
          overridePill(
            text: "\(overrideCount) Overridden", horizontalPadding: DesignTokens.Spacing.sm, verticalPadding: 2)
        }
      }

      if patches.isEmpty {
        Text(
          "No community patches loaded for \(titleIDHex) — running unpatched hardware-accurate defaults."
        )
        .font(.callout)
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
      } else {
        Text("Applies on next launch; bundled patch files are never modified.")
          .font(.caption)
          .foregroundStyle(.secondary)

        VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
          ForEach(patches) { patch in
            patchRow(patch)
          }
        }

        if let statusMessage {
          Label(statusMessage, systemImage: "checkmark.circle.fill")
            .font(.caption)
            .foregroundStyle(DesignTokens.statusSuccess(for: colorScheme))
            .fixedSize(horizontal: false, vertical: true)
        }

        Button("Reset Patch Overrides") {
          onReset()
        }
        .buttonStyle(.bordered)
        .controlSize(.small)
        .disabled(overrideCount == 0)
        .accessibilityIdentifier(AccessibilityID.libraryInspectorPatchesResetButton)
      }
    }
    .accessibilityIdentifier(AccessibilityID.libraryInspectorPatches)
  }

  private func patchRow(_ patch: TitlePatchInfo) -> some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.xs) {
      patchRowHeader(patch)
      patchRowMetadata(patch)
    }
    .padding(DesignTokens.Spacing.sm)
    .background(
      RoundedRectangle(cornerRadius: DesignTokens.Radius.sm, style: .continuous)
        .fill(DesignTokens.surfaceElevated(for: colorScheme))
    )
    .overlay(
      RoundedRectangle(cornerRadius: DesignTokens.Radius.sm, style: .continuous)
        .strokeBorder(
          patch.hasUserOverride
            ? DesignTokens.statusInfo(for: colorScheme).opacity(0.45)
            : DesignTokens.borderSubtle(for: colorScheme, contrast: colorSchemeContrast),
          lineWidth: patch.hasUserOverride ? 1.0 : 0.75
        )
    )
  }

  private func patchRowHeader(_ patch: TitlePatchInfo) -> some View {
    HStack(alignment: .center, spacing: DesignTokens.Spacing.sm) {
      VStack(alignment: .leading, spacing: 2) {
        HStack(spacing: DesignTokens.Spacing.xs) {
          Text(patch.name)
            .font(.subheadline.weight(.medium))
            .foregroundStyle(.primary)
            .fixedSize(horizontal: false, vertical: true)
          if patch.hasUserOverride {
            overridePill(text: "Override", horizontalPadding: 6, verticalPadding: 1)
          }
        }
        if !patch.desc.isEmpty {
          Text(patch.desc)
            .font(.caption)
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
        }
      }
      Spacer(minLength: DesignTokens.Spacing.sm)
      Toggle(
        patch.name,
        isOn: Binding(
          get: { patch.isEnabled },
          set: { onToggle(patch, $0) }
        )
      )
      .labelsHidden()
      .toggleStyle(.switch)
      .controlSize(.small)
      .accessibilityLabel("Enable patch \(patch.name)")
      .accessibilityIdentifier(AccessibilityID.libraryInspectorPatchToggle(name: patch.name))
    }
  }

  private func patchRowMetadata(_ patch: TitlePatchInfo) -> some View {
    HStack(spacing: DesignTokens.Spacing.sm) {
      if !patch.author.isEmpty { Text("By \(patch.author)") }
      Text(patch.entryCount == 1 ? "1 entry" : "\(patch.entryCount) entries").monospacedDigit()
      Text("Default: \(patch.defaultEnabled ? "On" : "Off")")
    }
    .font(.caption2)
    .foregroundStyle(.secondary)
  }

  private func overridePill(
    text: String,
    horizontalPadding: CGFloat,
    verticalPadding: CGFloat
  ) -> some View {
    let tint = DesignTokens.statusInfo(for: colorScheme, contrast: colorSchemeContrast)
    let tintOpacity = DesignTokens.statusPillTintOpacity(
      for: colorScheme,
      contrast: colorSchemeContrast
    )
    return Text(text)
      .font(.caption2.weight(.semibold))
      .monospacedDigit()
      .foregroundStyle(tint)
      .padding(.horizontal, horizontalPadding)
      .padding(.vertical, verticalPadding)
      .background {
        ZStack {
          Capsule()
            .fill(DesignTokens.statusPillBase(for: colorScheme))
          if tintOpacity > 0 {
            Capsule()
              .fill(tint.opacity(tintOpacity))
          }
        }
      }
      .overlay(
        Capsule()
          .strokeBorder(
            tint.opacity(colorSchemeContrast == .increased ? 0.85 : 0.35),
            lineWidth: colorSchemeContrast == .increased ? 1.0 : 0.6
          )
      )
  }
}
