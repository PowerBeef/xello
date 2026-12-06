// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import AppKit
import Foundation
import XCTest

@testable import XelloApp

/// Live off-screen AppKit NSWindow lifecycle tests covering MetalViewportNSView mount,
/// CAMetalLayer / CAMetalDisplayLink EDR reconfiguration, Zero-Gameplay-Glass pause/resume,
/// and deterministic detach teardown.
nonisolated final class MetalViewportWindowLifecycleTests: XCTestCase {
  @MainActor
  private func makeIsolatedPreferences() -> AppPreferences {
    let suiteName = "com.xello.tests.viewport-lifecycle.\(UUID().uuidString)"
    let defaults = UserDefaults(suiteName: suiteName) ?? .standard
    defaults.removePersistentDomain(forName: suiteName)
    return AppPreferences(defaults: defaults)
  }

  @MainActor
  func testLiveOffscreenWindowMetalViewportAttachReconfigureAndPauseLifecycle() throws {
    let capabilities = try HardwareCheck.probe()
    let session = EmulatorSession(
      probeResult: .success(capabilities),
      preferences: makeIsolatedPreferences(),
      autoStartTelemetry: false
    )
    defer { session.shutdownSynchronously() }

    let window = NSWindow(
      contentRect: NSRect(x: -4000, y: -4000, width: 640, height: 360),
      styleMask: [.titled],
      backing: .buffered,
      defer: false
    )
    window.isReleasedWhenClosed = false
    defer { window.close() }

    var attachCount = 0
    var detachCount = 0
    var reconfigureHeadrooms: [Float] = []

    let viewport = MetalViewportNSView(frame: NSRect(x: 0, y: 0, width: 640, height: 360))
    viewport.onAttachLayer = { layer in
      attachCount += 1
      session.attachMetalLayer(layer)
    }
    viewport.onDetachLayer = {
      detachCount += 1
      session.detachMetalLayer()
    }
    viewport.onBackingPropertiesChanged = { headroom in
      reconfigureHeadrooms.append(headroom)
      session.reconfigureMetalLayer(maxEdrHeadroom: headroom)
    }

    // Mount into live NSWindow: exercises viewDidMoveToWindow -> attachLayerIfNeeded ->
    // notifyBackingPropertiesChanged -> xello_engine_reconfigure_metal_layer without throwing.
    window.contentView?.addSubview(viewport)
    XCTAssertNotNil(viewport.metalLayer)
    XCTAssertEqual(attachCount, 1)
    XCTAssertGreaterThanOrEqual(reconfigureHeadrooms.count, 1)

    // Simulate display/EDR reconfiguration while mounted (SDR -> EDR -> SDR).
    viewport.viewDidChangeBackingProperties()
    session.reconfigureMetalLayer(maxEdrHeadroom: 2.0)
    session.reconfigureMetalLayer(maxEdrHeadroom: 1.0)

    assertPausedViewportDoesNotStealFocus(viewport: viewport, in: window)

    // Unmount cleanly and confirm detach fires exactly once.
    viewport.removeFromSuperview()
    XCTAssertEqual(detachCount, 1)
  }

  @MainActor
  private func assertPausedViewportDoesNotStealFocus(
    viewport: MetalViewportNSView,
    in window: NSWindow
  ) {
    XCTAssertEqual(viewport.activeGlassOverlayCount, 0)
    XCTAssertFalse(viewport.isSessionPaused)
    XCTAssertTrue(viewport.acceptsFirstResponder)

    let dummyControl = NSTextField(frame: NSRect(x: 0, y: 0, width: 120, height: 24))
    window.contentView?.addSubview(dummyControl)
    viewport.setSessionPaused(true)
    XCTAssertTrue(viewport.isSessionPaused)
    XCTAssertFalse(viewport.acceptsFirstResponder)
    XCTAssertEqual(viewport.activeGlassOverlayCount, 0)
    XCTAssertTrue(window.makeFirstResponder(dummyControl))
    NotificationCenter.default.post(name: NSWindow.didBecomeKeyNotification, object: window)
    RunLoop.main.run(until: Date(timeIntervalSinceNow: 0.05))
    XCTAssertFalse(
      window.firstResponder === viewport,
      "MetalViewportNSView must NEVER steal first responder from QuickPauseOverlay while paused."
    )

    viewport.setSessionPaused(false)
    XCTAssertFalse(viewport.isSessionPaused)
    XCTAssertTrue(viewport.acceptsFirstResponder)
    XCTAssertEqual(viewport.activeGlassOverlayCount, 0)
  }
}
