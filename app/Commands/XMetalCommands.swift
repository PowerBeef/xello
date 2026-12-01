// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

import SwiftUI

/// Exact normative macOS Menu-Bar Contract shared between Wave 9B and Wave 9C (`docs/DESIGN.md`).
///
/// Menu paths (case- and punctuation-sensitive):
/// - `["File", "Open Game..."]` (`⌘O`)
/// - `["File", "Add Games Folder..."]` (`⇧⌘O`)
/// - `["Emulation", "Pause / Resume"]` (`⌘P`, literal title regardless of state)
/// - `["Emulation", "Reset"]` (`⌘R`)
/// - `["Emulation", "Stop"]` (`⌘.`)
/// - `["Emulation", "Toggle Performance HUD"]` (`⌥⌘H`)
/// - `["View", "Show Hardware Diagnostics"]` (`⌥⌘D`)
struct XMetalCommands: Commands {
  let session: EmulatorSession

  var body: some Commands {
    CommandGroup(replacing: .newItem) {
      Button("Open Game...") {
        session.presentOpenGamePanel()
      }
      .keyboardShortcut("o", modifiers: .command)

      Button("Add Games Folder...") {
        session.presentAddFolderPanel()
      }
      .keyboardShortcut("o", modifiers: [.shift, .command])
    }

    CommandMenu("Emulation") {
      Button("Pause / Resume") {
        session.togglePauseResume()
      }
      .keyboardShortcut("p", modifiers: .command)
      .disabled(!session.hasActiveSession)

      Button("Reset") {
        session.reset()
      }
      .keyboardShortcut("r", modifiers: .command)
      .disabled(!session.hasActiveSession)

      Button("Stop") {
        session.stop()
      }
      .keyboardShortcut(".", modifiers: .command)
      .disabled(!session.hasActiveSession)

      Divider()

      Button("Toggle Performance HUD") {
        session.togglePerfHud()
      }
      .keyboardShortcut("h", modifiers: [.option, .command])
      .disabled(!session.hasActiveSession)
    }

    CommandGroup(after: .toolbar) {
      Divider()

      Button("Show Hardware Diagnostics") {
        session.isDiagnosticsPresented = true
      }
      .keyboardShortcut("d", modifiers: [.option, .command])
    }
  }
}
