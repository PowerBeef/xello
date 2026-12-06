// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import SwiftUI

enum SettingsTab: String, Hashable {
  case graphics
  case audio
  case input
  case system
}

/// Native macOS 27 Settings scene (`⌘,`) with four grouped TabView panes.
struct SettingsRootView: View {
  let session: EmulatorSession
  @State private var selectedTab: SettingsTab = .graphics

  var body: some View {
    TabView(selection: $selectedTab) {
      Tab(value: SettingsTab.graphics) {
        GraphicsSettingsView(session: session)
      } label: {
        Label("Graphics", systemImage: "display")
          .accessibilityIdentifier(AccessibilityID.settingsTabGraphics)
      }

      Tab(value: SettingsTab.audio) {
        AudioSettingsView(session: session)
      } label: {
        Label("Audio", systemImage: "speaker.wave.2")
          .accessibilityIdentifier(AccessibilityID.settingsTabAudio)
      }

      Tab(value: SettingsTab.input) {
        InputSettingsView(session: session)
      } label: {
        Label("Input", systemImage: "gamecontroller")
          .accessibilityIdentifier(AccessibilityID.settingsTabInput)
      }

      Tab(value: SettingsTab.system) {
        SystemSettingsView(session: session)
      } label: {
        Label("System & Caches", systemImage: "internaldrive")
          .accessibilityIdentifier(AccessibilityID.settingsTabSystem)
      }
    }
    .frame(width: 560, height: 540)
    .onAppear {
      session.setSettingsPresented(true)
    }
    .onDisappear {
      session.setSettingsPresented(false)
      if session.isInExperienceMode && !session.isPausedOverlayMounted {
        session.requestViewportFocus()
      }
    }
  }
}
