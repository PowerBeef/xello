// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import AppKit
import SwiftUI

/// Normative accessibility identifiers shared between XelloApp (Wave 9B) and automated GUI QA (Wave 9C).
/// Every string here is verbatim from docs/DESIGN.md.
nonisolated enum AccessibilityID {
  // MARK: - 20 Mandatory Core Identifiers
  static let librarySearch = "library.search"
  static let libraryAddFolderButton = "library.addFolderButton"
  static let libraryGrid = "library.grid"
  static let libraryEmptyState = "library.emptyState"
  static let libraryLaunchButton = "library.launchButton"
  static let viewportMetalHost = "viewport.metalHost"
  static let viewportPauseHud = "viewport.pauseHud"
  static let hudResumeButton = "hud.resumeButton"
  static let hudResetButton = "hud.resetButton"
  static let hudStopButton = "hud.stopButton"
  static let hudSettingsButton = "hud.settingsButton"
  static let settingsTabGraphics = "settings.tab.graphics"
  static let settingsTabAudio = "settings.tab.audio"
  static let settingsTabInput = "settings.tab.input"
  static let settingsTabSystem = "settings.tab.system"
  static let settingsGuideButtonSettings = "settings.guideButtonSettings"
  static let settingsUpscalerPicker = "settings.upscalerPicker"
  static let settingsEdramModePicker = "settings.edramModePicker"
  static let settingsHdrToggle = "settings.hdrToggle"
  static let diagnosticsSheet = "diagnostics.sheet"

  // MARK: - Extended Identifiers
  static func libraryItem(titleIDHex: String) -> String {
    "library.item.\(titleIDHex.uppercased())"
  }

  static let libraryInspector = "library.inspector"
  static let libraryInspectorPatches = "library.inspector.patches"
  static let libraryInspectorPatchesResetButton = "library.inspector.patches.resetButton"
  static let libraryTomlEditor = "library.tomlEditor"
  static let libraryXexPicker = "library.xexPicker"

  static func libraryInspectorPatchToggle(name: String) -> String {
    "library.inspector.patch.\(name)"
  }
  static let viewportPerfHud = "viewport.perfHud"
  static let settingsFrameInterpToggle = "settings.frameInterpToggle"
  static let settingsTargetFpsPicker = "settings.targetFpsPicker"
  static let settingsResolutionScalePicker = "settings.resolutionScalePicker"
  static let settingsReadbackModePicker = "settings.readbackModePicker"
  static let settingsLicenseMaskPicker = "settings.licenseMaskPicker"
  static let settingsNetworkModePicker = "settings.networkModePicker"
  static let settingsAudioForceStereoToggle = "settings.audioForceStereoToggle"
  static let settingsAudioMuteToggle = "settings.audioMuteToggle"
  static let settingsRumbleToggle = "settings.rumbleToggle"

  static func settingsControllerSlot(_ slot: Int) -> String {
    "settings.controllerSlot.\(slot)"
  }

  static let settingsAotCacheToggle = "settings.aotCacheToggle"
  static let settingsClearAotCacheButton = "settings.clearAotCacheButton"
  static let settingsShaderCacheToggle = "settings.shaderCacheToggle"
  static let settingsClearShaderCacheButton = "settings.clearShaderCacheButton"
  static let settingsPaneGraphics = "settings.pane.graphics"
  static let settingsPaneAudio = "settings.pane.audio"
  static let settingsPaneInput = "settings.pane.input"
  static let settingsPaneSystem = "settings.pane.system"
  static let diagnosticsCloseButton = "diagnostics.closeButton"
  static let hardwareUnsupportedView = "hardware.unsupportedView"

  /// Complete ordered set of the 20 mandatory identifiers for contract tests.
  static let allMandatory: [String] = [
    librarySearch,
    libraryAddFolderButton,
    libraryGrid,
    libraryEmptyState,
    libraryLaunchButton,
    viewportMetalHost,
    viewportPauseHud,
    hudResumeButton,
    hudResetButton,
    hudStopButton,
    hudSettingsButton,
    settingsTabGraphics,
    settingsTabAudio,
    settingsTabInput,
    settingsTabSystem,
    settingsGuideButtonSettings,
    settingsUpscalerPicker,
    settingsEdramModePicker,
    settingsHdrToggle,
    diagnosticsSheet,
  ]
}

/// Normative design tokens from docs/DESIGN.md ("The Precision Console Instrument").
enum DesignTokens {
  // MARK: - Console Emerald Accent & Liquid Glass Interactive Tint
  static let accentPrimaryLight = Color(red: 0x10 / 255.0, green: 0x7C / 255.0, blue: 0x10 / 255.0)
  static let accentPrimaryDark = Color(red: 0x34 / 255.0, green: 0xB3 / 255.0, blue: 0x4C / 255.0)
  static let accentTintGlass = Color(red: 0x19 / 255.0, green: 0x6C / 255.0, blue: 0x2E / 255.0)

  static func consoleEmerald(for colorScheme: ColorScheme) -> Color {
    colorScheme == .dark ? accentPrimaryDark : accentPrimaryLight
  }

  static var accentTintNSColor: NSColor {
    NSColor(srgbRed: 0x19 / 255.0, green: 0x6C / 255.0, blue: 0x2E / 255.0, alpha: 0.38)
  }

  // MARK: - Semantic Status Colors (WCAG AA >= 4.5:1 across Light & Dark)
  static func statusSuccess(for colorScheme: ColorScheme) -> Color {
    if colorScheme == .dark {
      return Color(red: 0x3F / 255.0, green: 0xB9 / 255.0, blue: 0x50 / 255.0)
    }
    return Color(red: 0x14 / 255.0, green: 0x7A / 255.0, blue: 0x31 / 255.0)
  }

  static func statusWarning(for colorScheme: ColorScheme) -> Color {
    if colorScheme == .dark {
      return Color(red: 0xD2 / 255.0, green: 0x99 / 255.0, blue: 0x22 / 255.0)
    }
    return Color(red: 0x94 / 255.0, green: 0x56 / 255.0, blue: 0x00 / 255.0)
  }

  static func statusError(for colorScheme: ColorScheme) -> Color {
    if colorScheme == .dark {
      return Color(red: 0xFF / 255.0, green: 0x6B / 255.0, blue: 0x63 / 255.0)
    }
    return Color(red: 0xC4 / 255.0, green: 0x1E / 255.0, blue: 0x2A / 255.0)
  }

  static func statusInfo(for colorScheme: ColorScheme) -> Color {
    if colorScheme == .dark {
      return Color(red: 0x58 / 255.0, green: 0xA6 / 255.0, blue: 0xFF / 255.0)
    }
    return Color(red: 0x08 / 255.0, green: 0x5E / 255.0, blue: 0xC4 / 255.0)
  }

  // MARK: - Semantic Neutral Surfaces
  static let surfaceWindow = Color(nsColor: .windowBackgroundColor)
  static let surfaceSidebar = Color(nsColor: .controlBackgroundColor)
  static let surfaceViewport = Color.black

  static func surfaceElevated(for colorScheme: ColorScheme) -> Color {
    if colorScheme == .dark {
      return Color(red: 0x24 / 255.0, green: 0x27 / 255.0, blue: 0x2E / 255.0)
    }
    return Color.white
  }

  static func opaqueOverlaySurface(for colorScheme: ColorScheme) -> Color {
    if colorScheme == .dark {
      return Color(red: 0x1D / 255.0, green: 0x1F / 255.0, blue: 0x24 / 255.0).opacity(0.98)
    }
    return Color(red: 0xEB / 255.0, green: 0xEC / 255.0, blue: 0xEF / 255.0).opacity(0.98)
  }

  static func borderSubtle(
    for colorScheme: ColorScheme,
    contrast: ColorSchemeContrast = .standard
  ) -> Color {
    if contrast == .increased {
      return colorScheme == .dark ? Color.white.opacity(0.42) : Color.black.opacity(0.38)
    }
    if colorScheme == .dark {
      return Color(red: 0x32 / 255.0, green: 0x37 / 255.0, blue: 0x43 / 255.0)
    }
    return Color(red: 0xD5 / 255.0, green: 0xD9 / 255.0, blue: 0xE2 / 255.0)
  }

  // MARK: - Corner Radii (Concentric Geometry)
  enum Radius {
    static let xs: CGFloat = 6
    static let sm: CGFloat = 10
    static let md: CGFloat = 14
    static let lg: CGFloat = 18
  }

  // MARK: - 4pt Spacing Rhythm
  enum Spacing {
    static let xs: CGFloat = 4
    static let sm: CGFloat = 8
    static let md: CGFloat = 12
    static let lg: CGFloat = 16
    static let xl: CGFloat = 24
    static let xxl: CGFloat = 32
  }

  // MARK: - Typography Helpers
  static let monoTelemetryFont = Font.system(.caption, design: .monospaced).weight(.medium)
  static let monoCodeFont = Font.system(size: 12, weight: .regular, design: .monospaced)
}
