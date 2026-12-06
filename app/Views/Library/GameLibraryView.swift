// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import AppKit
import SwiftUI

/// Primary `Operate` mode Library workspace built with native macOS 27 `NavigationSplitView`,
/// `.backgroundExtensionEffect()`, `.scrollEdgeEffectStyle(.soft, for: .top)`, and `ToolbarSpacer`.
struct GameLibraryView: View {
  @Bindable var session: EmulatorSession

  @Environment(\.colorScheme) private var colorScheme
  @Environment(\.colorSchemeContrast) private var colorSchemeContrast

  private let gridColumns = [
    GridItem(.adaptive(minimum: 168, maximum: 210), spacing: DesignTokens.Spacing.lg)
  ]

  var body: some View {
    NavigationSplitView {
      sidebarView
    } detail: {
      detailCanvas
        .background {
          DesignTokens.surfaceWindow
            .ignoresSafeArea()
        }
        .backgroundExtensionEffect()
    }
    .navigationSplitViewStyle(.balanced)
    .inspector(isPresented: $session.isInspectorPresented) {
      Group {
        if let selected = session.selectedGame {
          GameInspectorView(game: selected, session: session)
        } else {
          ContentUnavailableView(
            "No Title Selected",
            systemImage: "sidebar.right",
            description: Text(
              "Select a game from your library to inspect metadata and TOML overrides."
            )
          )
          .accessibilityIdentifier(AccessibilityID.libraryInspector)
        }
      }
      .inspectorColumnWidth(min: 280, ideal: 320, max: 400)
    }
    .toolbar {
      ToolbarItem(placement: .primaryAction) {
        Button {
          session.presentAddFolderPanel()
        } label: {
          Label("Add Games Folder", systemImage: "folder.badge.plus")
        }
        .help("Add a read-only Xbox 360 games folder (⇧⌘O)")
        .accessibilityIdentifier(AccessibilityID.libraryAddFolderButton)
      }

      ToolbarItem(placement: .primaryAction) {
        Button {
          if let selected = session.selectedGame {
            session.launch(game: selected)
          }
        } label: {
          Label("Play", systemImage: "play.fill")
        }
        .disabled(session.selectedGame == nil)
        .help("Launch selected title")
        .accessibilityIdentifier(AccessibilityID.libraryLaunchButton)
        .accessibilityLabel("Play Selected Game")
      }

      ToolbarSpacer(.flexible)

      ToolbarItem(placement: .automatic) {
        ToolbarSearchField(
          text: $session.searchQuery,
          focusRequestNonce: session.searchFocusRequestNonce
        )
        .frame(width: 220)
      }

      ToolbarSpacer(.fixed)

      ToolbarItem(placement: .automatic) {
        Button {
          session.isInspectorPresented.toggle()
        } label: {
          Label("Inspector", systemImage: "sidebar.right")
        }
        .help("Toggle Per-Game Inspector & TOML Editor")
      }

      ToolbarItem(placement: .automatic) {
        Button {
          session.isDiagnosticsPresented = true
        } label: {
          Label("Hardware Diagnostics", systemImage: "cpu")
        }
        .help("Show Hardware Diagnostics (⌥⌘D)")
      }
    }
  }

  // MARK: - Sidebar

  private var sidebarView: some View {
    List(selection: $session.selectedCollection) {
      Section("Library") {
        sidebarRow(.allGames, count: session.games.count)
        sidebarRow(
          .recentlyPlayed,
          count: session.games.filter { $0.lastPlayedDate != nil }.count
        )
        sidebarRow(
          .multiDisc,
          count: session.games.filter(\.isMultiDisc).count
        )
        sidebarRow(
          .customOverrides,
          count: session.games.filter(\.hasUserOverride).count
        )
      }

      Section("Compatibility") {
        ForEach(CompatibilityStatus.sidebarFilterCases) { status in
          compatibilitySidebarRow(
            status,
            count: session.games.filter { session.compatibilityStatus(for: $0) == status }.count
          )
        }
      }

      Section("Folders (Read-Only)") {
        if session.preferences.libraryFolderPaths.isEmpty {
          Button {
            session.presentAddFolderPanel()
          } label: {
            Label("Add Games Folder…", systemImage: "folder.badge.plus")
              .foregroundStyle(.secondary)
          }
          .buttonStyle(.plain)
        } else {
          ForEach(session.preferences.libraryFolderPaths, id: \.self) { folderPath in
            Label(
              URL(fileURLWithPath: folderPath).lastPathComponent,
              systemImage: "folder"
            )
            .tag(LibraryCollection.folder(folderPath))
            .help(folderPath)
            .contextMenu {
              Button("Reveal in Finder") {
                NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: folderPath)])
              }
              Button("Rescan Folder") {
                session.rescanLibrary()
              }
              Divider()
              Button("Remove from Library", role: .destructive) {
                session.removeLibraryFolder(folderPath)
              }
            }
          }
        }
      }
    }
    .listStyle(.sidebar)
    .navigationSplitViewColumnWidth(min: 200, ideal: 224, max: 280)
    .safeAreaInset(edge: .bottom) {
      hardwareFooterBadge
    }
  }

  private func sidebarRow(_ collection: LibraryCollection, count: Int) -> some View {
    HStack {
      Label(collection.title, systemImage: collection.symbolName)
      Spacer()
      if count > 0 {
        Text("\(count)")
          .font(DesignTokens.monoTelemetryFont)
          .monospacedDigit()
          .foregroundStyle(.secondary)
      }
    }
    .tag(collection)
  }

  private func compatibilitySidebarRow(_ status: CompatibilityStatus, count: Int) -> some View {
    HStack(spacing: DesignTokens.Spacing.sm) {
      Circle()
        .fill(compatibilityDotColor(for: status))
        .frame(width: 8, height: 8)
      Text(status.displayLabel)
      Spacer()
      if count > 0 {
        Text("\(count)")
          .font(DesignTokens.monoTelemetryFont)
          .monospacedDigit()
          .foregroundStyle(.secondary)
      }
    }
    .tag(LibraryCollection.compatibility(status))
  }

  private func compatibilityDotColor(for status: CompatibilityStatus) -> Color {
    switch status {
    case .playable:
      return DesignTokens.statusSuccess(for: colorScheme)
    case .inGame:
      return DesignTokens.statusInfo(for: colorScheme)
    case .menus:
      return DesignTokens.statusWarning(for: colorScheme)
    case .booting, .none, .untested:
      return .secondary
    }
  }

  private var hardwareFooterBadge: some View {
    Button {
      session.isDiagnosticsPresented = true
    } label: {
      HStack(spacing: DesignTokens.Spacing.sm) {
        Circle()
          .fill(DesignTokens.statusSuccess(for: colorScheme))
          .frame(width: 8, height: 8)
        Text(hardwareBadgeText)
          .font(DesignTokens.monoTelemetryFont)
          .monospacedDigit()
          .foregroundStyle(.secondary)
          .lineLimit(1)
        Spacer()
        Image(systemName: "chevron.right")
          .font(.caption2)
          .foregroundStyle(.tertiary)
      }
      .padding(.horizontal, DesignTokens.Spacing.md)
      .padding(.vertical, 10)
      .contentShape(Rectangle())
    }
    .buttonStyle(.plain)
    .overlay(alignment: .top) {
      Divider()
    }
    .accessibilityLabel("Hardware tier status: \(hardwareBadgeText)")
    .accessibilityHint("Opens Hardware Diagnostics")
  }

  private var hardwareBadgeText: String {
    guard let caps = session.hardwareCapabilities else {
      return "Metal 4.1"
    }
    if caps.supportsApple11 {
      return "Apple11 · Metal 4.1"
    }
    if caps.supportsApple10 {
      return "Apple10 · Metal 4.1"
    }
    return "Apple9 · Metal 4.1"
  }

  // MARK: - Detail Canvas & Complete States

  private var detailCanvas: some View {
    VStack(spacing: 0) {
      if let banner = session.errorBannerMessage {
        inlineErrorBanner(message: banner) {
          session.errorBannerMessage = nil
        }
      }

      ForEach(session.scanErrors.prefix(2)) { scanError in
        inlineErrorBanner(message: scanError.detail) {
          session.dismissScanError(scanError)
        }
      }

      if session.isScanningLibrary && session.games.isEmpty {
        scanningSkeletonView
      } else if session.games.isEmpty {
        emptyLibraryView
      } else {
        let filtered = session.filteredGames
        if filtered.isEmpty {
          searchNoMatchView
        } else {
          populatedGridView(filtered)
        }
      }

      if session.isScanningLibrary {
        HStack(spacing: DesignTokens.Spacing.sm) {
          ProgressView()
            .controlSize(.small)
          Text("Indexing read-only library folders…")
            .font(.caption)
            .foregroundStyle(.secondary)
          Spacer()
        }
        .padding(.horizontal, DesignTokens.Spacing.lg)
        .padding(.vertical, DesignTokens.Spacing.sm)
        .background(DesignTokens.surfaceSidebar)
        .overlay(alignment: .top) { Divider() }
      }
    }
  }

  private func populatedGridView(_ games: [LibraryGameItem]) -> some View {
    ScrollView {
      LazyVGrid(columns: gridColumns, spacing: DesignTokens.Spacing.lg) {
        ForEach(games) { game in
          LibraryTileView(
            game: game,
            compatibilityStatus: session.compatibilityStatus(for: game),
            isSelected: session.selectedGameID == game.id,
            onSelect: {
              session.selectedGameID = game.id
            },
            onLaunch: {
              session.launch(game: game)
            }
          )
        }
      }
      .padding(20)
    }
    .scrollEdgeEffectStyle(.soft, for: .top)
    .onKeyPress(.leftArrow) {
      moveGameSelection(by: -1)
      return .handled
    }
    .onKeyPress(.rightArrow) {
      moveGameSelection(by: 1)
      return .handled
    }
    .accessibilityIdentifier(AccessibilityID.libraryGrid)
  }
}

extension GameLibraryView {
  private func moveGameSelection(by delta: Int) {
    let list = session.filteredGames
    guard !list.isEmpty else { return }
    guard let currentID = session.selectedGameID,
      let currentIdx = list.firstIndex(where: { $0.id == currentID })
    else {
      session.selectedGameID = list.first?.id
      return
    }
    let nextIdx = min(max(currentIdx + delta, 0), list.count - 1)
    session.selectedGameID = list[nextIdx].id
  }

  private var scanningSkeletonView: some View {
    ScrollView {
      LazyVGrid(columns: gridColumns, spacing: DesignTokens.Spacing.lg) {
        ForEach(0..<8, id: \.self) { _ in
          LibrarySkeletonTileView()
        }
      }
      .padding(20)
    }
    .scrollEdgeEffectStyle(.soft, for: .top)
  }

  private var emptyLibraryView: some View {
    ContentUnavailableView {
      Label("No Xbox 360 Titles Yet", systemImage: "opticaldisc")
    } description: {
      Text(
        "Add a games folder mounted strictly read-only or open a single container "
          + "(.iso, .zar, STFS, GOD, or extracted default.xex). "
          + "Xello never modifies your game files."
      )
      .frame(maxWidth: 460)
    } actions: {
      HStack(spacing: DesignTokens.Spacing.md) {
        Button {
          session.presentAddFolderPanel()
        } label: {
          Label("Add Games Folder…", systemImage: "folder.badge.plus")
        }
        .buttonStyle(.borderedProminent)
        .tint(DesignTokens.accentTintGlass)
        .controlSize(.large)

        Button {
          session.presentOpenGamePanel()
        } label: {
          Label("Open Game…", systemImage: "doc.badge.plus")
        }
        .buttonStyle(.bordered)
        .controlSize(.large)
      }
    }
    .frame(maxWidth: .infinity, maxHeight: .infinity)
    .accessibilityIdentifier(AccessibilityID.libraryEmptyState)
  }

  private var searchNoMatchView: some View {
    Group {
      if !session.searchQuery.isEmpty {
        ContentUnavailableView.search(text: session.searchQuery)
          .overlay(alignment: .bottom) {
            Button("Clear Search") {
              session.searchQuery = ""
            }
            .buttonStyle(.bordered)
            .padding(.bottom, 48)
          }
      } else {
        ContentUnavailableView(
          "No Titles in \(session.selectedCollection.title)",
          systemImage: session.selectedCollection.symbolName,
          description: Text(
            "Switch to All Games or add another read-only folder to see titles here."
          )
        )
      }
    }
    .frame(maxWidth: .infinity, maxHeight: .infinity)
  }

  private func inlineErrorBanner(message: String, onDismiss: @escaping () -> Void) -> some View {
    HStack(spacing: DesignTokens.Spacing.sm) {
      Image(systemName: "exclamationmark.triangle.fill")
        .foregroundStyle(DesignTokens.statusError(for: colorScheme))
      Text(message)
        .font(.callout)
        .foregroundStyle(.primary)
        .lineLimit(2)
      Spacer()
      Button("Dismiss", action: onDismiss)
        .buttonStyle(.borderless)
        .font(.caption.weight(.medium))
    }
    .padding(.horizontal, DesignTokens.Spacing.lg)
    .padding(.vertical, 10)
    .background(DesignTokens.statusError(for: colorScheme).opacity(0.10))
    .overlay(alignment: .bottom) {
      Rectangle()
        .fill(DesignTokens.borderSubtle(for: colorScheme, contrast: colorSchemeContrast))
        .frame(height: 0.5)
    }
  }
}
