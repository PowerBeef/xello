// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import SwiftUI

/// Cover-art tile matching Xbox 360 2:2.82 box-art aspect ratio with geometric typographic
/// monogram fallback, monospace TitleID, container format chip, and hover/selection states.
struct LibraryTileView: View {
  let game: LibraryGameItem
  var compatibilityStatus: CompatibilityStatus = .untested
  let isSelected: Bool
  let onSelect: () -> Void
  let onLaunch: () -> Void

  @Environment(\.colorScheme) private var colorScheme
  @Environment(\.colorSchemeContrast) private var colorSchemeContrast
  @Environment(\.accessibilityReduceMotion) private var reduceMotion
  @FocusState private var isFocused: Bool
  @State private var isHovered = false

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      coverArtwork
        .aspectRatio(2.0 / 2.82, contentMode: .fit)
        .clipShape(RoundedRectangle(cornerRadius: DesignTokens.Radius.md, style: .continuous))
        .overlay(
          RoundedRectangle(cornerRadius: DesignTokens.Radius.md, style: .continuous)
            .strokeBorder(
              isSelected || isFocused
                ? DesignTokens.consoleEmerald(for: colorScheme)
                : DesignTokens.borderSubtle(for: colorScheme, contrast: colorSchemeContrast),
              lineWidth: (isSelected || isFocused) ? 2.0 : 0.75
            )
        )
        .shadow(
          color: isHovered ? Color.black.opacity(0.18) : .clear,
          radius: isHovered ? 16 : 0,
          x: 0,
          y: isHovered ? 6 : 0
        )

      VStack(alignment: .leading, spacing: DesignTokens.Spacing.xs) {
        Text(game.titleName)
          .font(.headline)
          .foregroundStyle(.primary)
          .lineLimit(2)
          .multilineTextAlignment(.leading)

        HStack(spacing: DesignTokens.Spacing.xs) {
          Text(game.titleIDHex)
            .font(DesignTokens.monoTelemetryFont)
            .monospacedDigit()
            .foregroundStyle(.secondary)

          Spacer(minLength: DesignTokens.Spacing.xs)

          formatChip(game.shortFormatTag)
        }
      }
      .padding(.horizontal, DesignTokens.Spacing.xs)
    }
    .padding(10)
    .background(
      RoundedRectangle(cornerRadius: DesignTokens.Radius.md, style: .continuous)
        .fill(
          isSelected
            ? DesignTokens.consoleEmerald(for: colorScheme).opacity(
              colorScheme == .dark ? 0.14 : 0.08
            )
            : DesignTokens.surfaceElevated(for: colorScheme).opacity(0.65)
        )
    )
    .scaleEffect(isHovered && !reduceMotion ? 1.015 : 1.0)
    .animation(reduceMotion ? nil : .easeOut(duration: 0.15), value: isHovered)
    .onHover { hovering in
      isHovered = hovering
    }
    .contentShape(RoundedRectangle(cornerRadius: DesignTokens.Radius.md, style: .continuous))
    .focusable()
    .focused($isFocused)
    .onChange(of: isFocused) {
      if isFocused {
        onSelect()
      }
    }
    .onKeyPress(.return) {
      onSelect()
      onLaunch()
      return .handled
    }
    .onKeyPress(.space) {
      onSelect()
      return .handled
    }
    .onTapGesture(count: 2) {
      onSelect()
      onLaunch()
    }
    .onTapGesture {
      onSelect()
    }
    .accessibilityElement(children: .contain)
    .accessibilityIdentifier(AccessibilityID.libraryItem(titleIDHex: game.titleIDHex))
    .accessibilityLabel(game.titleName)
    .accessibilityValue(
      "Title ID \(game.titleIDHex), Compatibility \(compatibilityStatus.displayLabel), "
        + "\(game.shortFormatTag), \(game.formattedSize)"
    )
    .accessibilityHint("Press Return or double-click to launch title")
    .accessibilityAddTraits(isSelected ? [.isButton, .isSelected] : [.isButton])
    .accessibilityAction(named: "Launch") {
      onSelect()
      onLaunch()
    }
  }

  private var coverArtwork: some View {
    ZStack {
      LinearGradient(
        colors: artworkPalette,
        startPoint: .topLeading,
        endPoint: .bottomTrailing
      )

      // Subtle architectural grid watermark for typographic cover fallback
      VStack(spacing: 0) {
        HStack(spacing: 6) {
          if compatibilityStatus.showsOnLibraryGrid {
            CompatibilityStatusBadge(
              status: compatibilityStatus,
              compact: true,
              accessibilityID: AccessibilityID.libraryCompatBadge(titleIDHex: game.titleIDHex)
            )
          }
          if game.isMultiDisc {
            Label("\(game.discs.count) Discs", systemImage: "opticaldisc")
              .font(.caption2.weight(.semibold))
              .monospacedDigit()
              .foregroundStyle(.white)
              .padding(.horizontal, 8)
              .padding(.vertical, 4)
              .background(
                Capsule().fill(Color.black.opacity(0.45))
              )
          }
          Spacer()
          if game.hasUserOverride {
            Image(systemName: "slider.horizontal.3")
              .font(.caption2.weight(.semibold))
              .foregroundStyle(.white)
              .padding(6)
              .background(Circle().fill(Color.black.opacity(0.45)))
              .help("Custom TOML profile override active")
              .accessibilityHidden(true)
          }
        }
        .padding(10)

        Spacer()

        Text(game.monogramLetters)
          .font(.system(size: 42, weight: .semibold, design: .default))
          .tracking(-0.02)
          .foregroundStyle(.white.opacity(0.92))
          .accessibilityHidden(true)

        if !game.engineFamily.isEmpty {
          Text(game.engineFamily)
            .font(.caption.weight(.medium))
            .foregroundStyle(.white.opacity(0.76))
            .padding(.top, 2)
        }

        Spacer()

        HStack {
          Text(game.formattedSize)
            .font(DesignTokens.monoTelemetryFont)
            .monospacedDigit()
            .foregroundStyle(.white.opacity(0.84))
          Spacer()
          if isHovered || isSelected {
            Button(action: onLaunch) {
              Image(systemName: "play.fill")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.white)
                .frame(width: 28, height: 28)
                .background(
                  Circle().fill(DesignTokens.accentTintGlass)
                )
            }
            .buttonStyle(.plain)
            .help("Launch \(game.titleName)")
            .accessibilityLabel("Launch \(game.titleName)")
          }
        }
        .padding(10)
      }
    }
  }

  private func formatChip(_ label: String) -> some View {
    Text(label)
      .font(.system(size: 10, weight: .semibold, design: .monospaced))
      .foregroundStyle(.secondary)
      .padding(.horizontal, 6)
      .padding(.vertical, 2)
      .background(
        RoundedRectangle(cornerRadius: DesignTokens.Radius.xs, style: .continuous)
          .fill(DesignTokens.surfaceSidebar)
      )
      .overlay(
        RoundedRectangle(cornerRadius: DesignTokens.Radius.xs, style: .continuous)
          .strokeBorder(
            DesignTokens.borderSubtle(for: colorScheme, contrast: colorSchemeContrast),
            lineWidth: 0.5
          )
      )
  }

  /// Deterministic muted hardware-instrument palette derived from TitleID.
  private var artworkPalette: [Color] {
    let palettes: [(Color, Color)] = [
      (Color(red: 0.10, green: 0.24, blue: 0.16), Color(red: 0.06, green: 0.12, blue: 0.09)),
      (Color(red: 0.14, green: 0.18, blue: 0.26), Color(red: 0.08, green: 0.10, blue: 0.15)),
      (Color(red: 0.22, green: 0.16, blue: 0.13), Color(red: 0.12, green: 0.09, blue: 0.08)),
      (Color(red: 0.16, green: 0.21, blue: 0.22), Color(red: 0.09, green: 0.12, blue: 0.13)),
      (Color(red: 0.18, green: 0.16, blue: 0.24), Color(red: 0.10, green: 0.09, blue: 0.14)),
    ]
    let index = Int(game.titleID % UInt32(palettes.count))
    let pair = palettes[index]
    return [pair.0, pair.1]
  }
}

/// Structured box-art skeleton placeholder used while @concurrent library scanning runs.
struct LibrarySkeletonTileView: View {
  @Environment(\.colorScheme) private var colorScheme
  @Environment(\.accessibilityReduceMotion) private var reduceMotion
  @State private var pulse = false

  var body: some View {
    VStack(alignment: .leading, spacing: DesignTokens.Spacing.sm) {
      RoundedRectangle(cornerRadius: DesignTokens.Radius.md, style: .continuous)
        .fill(DesignTokens.surfaceElevated(for: colorScheme))
        .aspectRatio(2.0 / 2.82, contentMode: .fit)

      RoundedRectangle(cornerRadius: DesignTokens.Radius.xs, style: .continuous)
        .fill(DesignTokens.surfaceElevated(for: colorScheme))
        .frame(height: 14)

      RoundedRectangle(cornerRadius: DesignTokens.Radius.xs, style: .continuous)
        .fill(DesignTokens.surfaceElevated(for: colorScheme))
        .frame(width: 96, height: 11)
    }
    .padding(10)
    .opacity(reduceMotion ? 0.65 : (pulse ? 0.45 : 0.85))
    .onAppear {
      guard !reduceMotion else { return }
      withAnimation(.easeInOut(duration: 0.9).repeatForever(autoreverses: true)) {
        pulse = true
      }
    }
    .accessibilityHidden(true)
  }
}
