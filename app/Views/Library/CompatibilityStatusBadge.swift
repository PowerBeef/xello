// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import SwiftUI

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
