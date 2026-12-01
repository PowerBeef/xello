// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

import AppKit
import QuartzCore
import SwiftUI

/// Native AppKit host for the Metal 4.1 `CAMetalLayer` viewport and summonable AppKit Liquid Glass
/// pause badge (`NSGlassEffectContainerView` + `NSGlassEffectView`).
///
/// Enforces the hard Zero-Gameplay-Glass invariant: `NSGlassEffectContainerView` is inserted via
/// `addSubview(_:)` ONLY while paused and is completely removed via `removeFromSuperview()`
/// (`activeGlassOverlayCount == 0`) during idle and active unpaused gameplay.
final class MetalViewportNSView: NSView {
  var onAttachLayer: ((CAMetalLayer) -> Void)?
  var onDetachLayer: (() -> Void)?
  var onKeyEvent: ((UInt16, Bool) -> Void)?

  private var isLayerAttached = false
  private var glassOverlayContainer: NSGlassEffectContainerView?
  private var pauseBadgeGlassView: NSGlassEffectView?

  override init(frame frameRect: NSRect) {
    super.init(frame: frameRect)
    configureMetalBacking()
  }

  required init?(coder: NSCoder) {
    super.init(coder: coder)
    configureMetalBacking()
  }

  deinit {
    MainActor.assumeIsolated {
      tearDown()
    }
  }

  override var acceptsFirstResponder: Bool {
    true
  }

  override func makeBackingLayer() -> CALayer {
    let metalLayer = CAMetalLayer()
    metalLayer.framebufferOnly = false
    metalLayer.wantsExtendedDynamicRangeContent = true
    metalLayer.backgroundColor = NSColor.black.cgColor
    let defaultScale = NSScreen.main?.backingScaleFactor ?? 2.0
    metalLayer.contentsScale = window?.backingScaleFactor ?? defaultScale
    return metalLayer
  }

  private func configureMetalBacking() {
    wantsLayer = true
    layerContentsRedrawPolicy = .duringViewResize
    setAccessibilityIdentifier(AccessibilityID.viewportMetalHost)
    setAccessibilityLabel("Metal 4.1 Emulation Viewport")
    setAccessibilityRole(.group)
  }

  var metalLayer: CAMetalLayer? {
    layer as? CAMetalLayer
  }

  /// Dynamically walks the live AppKit subview hierarchy to count mounted Liquid Glass views.
  /// Guaranteed `0` during active unpaused gameplay and after stop/resume.
  var activeGlassOverlayCount: Int {
    Self.countGlassViews(in: self)
  }

  override func viewDidMoveToWindow() {
    super.viewDidMoveToWindow()
    if let window {
      metalLayer?.contentsScale = window.backingScaleFactor
      attachLayerIfNeeded()
      window.makeFirstResponder(self)
    } else {
      detachLayerIfNeeded()
    }
  }

  override func layout() {
    super.layout()
    guard let metalLayer else { return }
    let scale = window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2.0
    metalLayer.contentsScale = scale
    metalLayer.drawableSize = CGSize(
      width: max(bounds.width * scale, 1.0),
      height: max(bounds.height * scale, 1.0)
    )
  }

  func attachLayerIfNeeded() {
    guard !isLayerAttached, let metalLayer else { return }
    isLayerAttached = true
    onAttachLayer?(metalLayer)
  }

  func detachLayerIfNeeded() {
    guard isLayerAttached else { return }
    isLayerAttached = false
    onDetachLayer?()
  }

  func tearDown() {
    removeAppKitGlassOverlay()
    detachLayerIfNeeded()
  }

  /// Mounts or completely removes the AppKit `NSGlassEffectContainerView` + `NSGlassEffectView`.
  /// Positioned top-leading so it never overlaps or nests with the centered SwiftUI Quick Pause HUD.
  func setPausedOverlayMounted(_ mounted: Bool, title: String) {
    guard mounted else {
      removeAppKitGlassOverlay()
      return
    }
    if NSWorkspace.shared.accessibilityDisplayShouldReduceTransparency {
      removeAppKitGlassOverlay()
      return
    }
    if glassOverlayContainer == nil {
      mountAppKitGlassOverlay(title: title)
    } else if let label = pauseBadgeGlassView?.contentView as? NSTextField {
      label.stringValue = Self.badgeText(for: title)
    }
  }

  private func mountAppKitGlassOverlay(title: String) {
    let container = NSGlassEffectContainerView(frame: .zero)
    container.translatesAutoresizingMaskIntoConstraints = false
    container.spacing = 16.0

    let containerContent = NSView(frame: .zero)
    containerContent.translatesAutoresizingMaskIntoConstraints = false
    container.contentView = containerContent

    let glassView = NSGlassEffectView(frame: .zero)
    glassView.translatesAutoresizingMaskIntoConstraints = false
    glassView.cornerRadius = 12.0
    glassView.style = .regular
    glassView.tintColor = DesignTokens.accentTintNSColor
    glassView.effectIsInteractive = true

    // AppKit Liquid Glass invariant: place content strictly inside `glassView.contentView`.
    let label = NSTextField(labelWithString: Self.badgeText(for: title))
    label.translatesAutoresizingMaskIntoConstraints = false
    label.font = NSFont.monospacedDigitSystemFont(ofSize: 12, weight: .semibold)
    label.textColor = .labelColor
    label.alignment = .center
    glassView.contentView = label

    containerContent.addSubview(glassView)
    addSubview(container)

    NSLayoutConstraint.activate([
      container.topAnchor.constraint(equalTo: topAnchor, constant: 16),
      container.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 16),

      containerContent.topAnchor.constraint(equalTo: container.topAnchor),
      containerContent.leadingAnchor.constraint(equalTo: container.leadingAnchor),
      containerContent.trailingAnchor.constraint(equalTo: container.trailingAnchor),
      containerContent.bottomAnchor.constraint(equalTo: container.bottomAnchor),

      glassView.topAnchor.constraint(equalTo: containerContent.topAnchor),
      glassView.leadingAnchor.constraint(equalTo: containerContent.leadingAnchor),
      glassView.trailingAnchor.constraint(equalTo: containerContent.trailingAnchor),
      glassView.bottomAnchor.constraint(equalTo: containerContent.bottomAnchor),
      glassView.heightAnchor.constraint(equalToConstant: 32),
      glassView.widthAnchor.constraint(greaterThanOrEqualToConstant: 148),
    ])

    glassOverlayContainer = container
    pauseBadgeGlassView = glassView
  }

  private func removeAppKitGlassOverlay() {
    glassOverlayContainer?.removeFromSuperview()
    glassOverlayContainer = nil
    pauseBadgeGlassView = nil
  }

  private static func badgeText(for title: String) -> String {
    let shortTitle = title.isEmpty ? "Session" : String(title.prefix(24))
    return "  PAUSED · \(shortTitle)  "
  }

  private static func countGlassViews(in root: NSView) -> Int {
    var total = 0
    for child in root.subviews {
      if child is NSGlassEffectContainerView || child is NSGlassEffectView {
        total += 1
      }
      total += countGlassViews(in: child)
    }
    return total
  }

  // MARK: - Keyboard Event Forwarding

  override func keyDown(with event: NSEvent) {
    onKeyEvent?(event.keyCode, true)
  }

  override func keyUp(with event: NSEvent) {
    onKeyEvent?(event.keyCode, false)
  }
}

/// SwiftUI `NSViewRepresentable` bridging `MetalViewportNSView` (`viewport.metalHost`).
struct MetalViewportRepresentable: NSViewRepresentable {
  let session: EmulatorSession

  func makeNSView(context: Context) -> MetalViewportNSView {
    let view = MetalViewportNSView(frame: .zero)
    view.onAttachLayer = { [weak session] metalLayer in
      session?.attachMetalLayer(metalLayer)
    }
    view.onDetachLayer = { [weak session] in
      session?.detachMetalLayer()
    }
    view.onKeyEvent = { [weak session] keyCode, pressed in
      session?.forwardKeyEvent(macKeyCode: keyCode, pressed: pressed)
    }
    view.setPausedOverlayMounted(
      session.isPausedOverlayMounted,
      title: session.activeGameTitle
    )
    return view
  }

  func updateNSView(_ nsView: MetalViewportNSView, context: Context) {
    nsView.setPausedOverlayMounted(
      session.isPausedOverlayMounted,
      title: session.activeGameTitle
    )
  }

  static func dismantleNSView(_ nsView: MetalViewportNSView, coordinator: ()) {
    nsView.tearDown()
  }
}

/// Edge-to-edge `Experience` mode root container.
/// Guarantees zero Liquid Glass views remain mounted during active unpaused gameplay.
struct EmulationViewportContainer: View {
  let session: EmulatorSession

  var body: some View {
    ZStack {
      DesignTokens.surfaceViewport
        .ignoresSafeArea()

      MetalViewportRepresentable(session: session)
        .ignoresSafeArea()
        .accessibilityIdentifier(AccessibilityID.viewportMetalHost)

      if session.isPerfHudMounted {
        PerformanceHudOverlay(session: session)
      }

      if session.isPausedOverlayMounted {
        QuickPauseOverlay(session: session)
      }
    }
    .frame(maxWidth: .infinity, maxHeight: .infinity)
    .background(DesignTokens.surfaceViewport)
  }
}
