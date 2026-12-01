// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import AppKit
import SwiftUI

/// Native AppKit NSSearchField wrapper guaranteeing exact `library.search` AXIdentifier
/// and macOS 27 toolbar glass styling, Esc-to-clear, and Cmd+F focus support (HIGH-8).
struct ToolbarSearchField: NSViewRepresentable {
  @Binding var text: String
  var placeholder = "Search titles or TitleID"
  var focusRequestNonce: UInt64 = 0

  func makeCoordinator() -> Coordinator {
    Coordinator(text: $text)
  }

  func makeNSView(context: Context) -> NSSearchField {
    let field = NSSearchField(frame: NSRect(x: 0, y: 0, width: 220, height: 28))
    field.placeholderString = placeholder
    field.sendsSearchStringImmediately = true
    field.sendsWholeSearchString = false
    field.delegate = context.coordinator
    field.stringValue = text
    field.setAccessibilityIdentifier(AccessibilityID.librarySearch)
    field.setAccessibilityLabel("Search Library")
    field.setAccessibilityHelp("Filter games by title name, TitleID hex, or disc format")
    field.controlSize = .regular
    context.coordinator.lastHandledFocusNonce = focusRequestNonce
    return field
  }

  func updateNSView(_ nsView: NSSearchField, context: Context) {
    if nsView.stringValue != text {
      nsView.stringValue = text
    }
    nsView.placeholderString = placeholder
    nsView.setAccessibilityIdentifier(AccessibilityID.librarySearch)
    if focusRequestNonce != context.coordinator.lastHandledFocusNonce {
      context.coordinator.lastHandledFocusNonce = focusRequestNonce
      DispatchQueue.main.async {
        nsView.window?.makeFirstResponder(nsView)
        nsView.selectText(nil)
      }
    }
  }

  final class Coordinator: NSObject, NSSearchFieldDelegate {
    private var text: Binding<String>
    var lastHandledFocusNonce: UInt64 = 0

    init(text: Binding<String>) {
      self.text = text
    }

    func controlTextDidChange(_ obj: Notification) {
      guard let field = obj.object as? NSSearchField else { return }
      text.wrappedValue = field.stringValue
    }

    func control(
      _ control: NSControl,
      textView: NSTextView,
      doCommandBy commandSelector: Selector
    ) -> Bool {
      if commandSelector == #selector(NSResponder.cancelOperation(_:)) {
        if let field = control as? NSSearchField, !field.stringValue.isEmpty {
          field.stringValue = ""
          text.wrappedValue = ""
          return true
        }
      }
      return false
    }
  }
}
