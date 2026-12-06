// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import AppKit
import QuartzCore
import SwiftUI

/// Native AppKit host for the Metal 4.1 `CAMetalLayer` viewport (`viewport.metalHost`).
///
/// Enforces the hard Zero-Gameplay-Glass invariant (`activeGlassOverlayCount == 0`) while
/// SwiftUI's `QuickPauseOverlay` owns the sole Liquid Glass container during Pause, and tracks
/// `isSessionPaused` independently so `didBecomeKeyNotification` never steals keyboard focus
/// from `QuickPauseOverlay` buttons (`[P2-APP-02]`).
final class MetalViewportNSView: NSView {
  private enum ModifierKeyCode {
    static let leftShift: UInt16 = 0x38
    static let rightShift: UInt16 = 0x3C
    static let leftControl: UInt16 = 0x3B
    static let rightControl: UInt16 = 0x3E
    static let leftOption: UInt16 = 0x3A
    static let rightOption: UInt16 = 0x3D
  }

  var onAttachLayer: ((CAMetalLayer) -> Void)?
  var onDetachLayer: (() -> Void)?
  var onKeyEvent: ((UInt16, Bool) -> Void)?
  var onResetKeyboard: (() -> Void)?
  var onBackingPropertiesChanged: ((Float) -> Void)?

  private var isLayerAttached = false
  private(set) var isSessionPaused = false
  private var lastHandledFocusNonce: UInt64 = 0
  private var shiftDown = false
  private var controlDown = false
  private var optionDown = false
  private var windowObservers: [any NSObjectProtocol] = []

  override init(frame frameRect: NSRect) {
    super.init(frame: frameRect)
    configureMetalBacking()
  }

  required init?(coder: NSCoder) {
    super.init(coder: coder)
    configureMetalBacking()
  }

  isolated deinit {
    removeWindowObservers()
    tearDown()
  }

  override var acceptsFirstResponder: Bool {
    !isSessionPaused
  }

  override func makeBackingLayer() -> CALayer {
    let metalLayer = CAMetalLayer()
    metalLayer.framebufferOnly = false
    metalLayer.wantsExtendedDynamicRangeContent = false
    metalLayer.backgroundColor = NSColor.black.cgColor
    let defaultScale = NSScreen.main?.backingScaleFactor ?? 2.0
    metalLayer.contentsScale = window?.backingScaleFactor ?? defaultScale
    return metalLayer
  }

  private func configureMetalBacking() {
    wantsLayer = true
    layerContentsRedrawPolicy = .duringViewResize
    setAccessibilityElement(true)
    setAccessibilityIdentifier(AccessibilityID.viewportMetalHost)
    setAccessibilityLabel("Metal 4.1 Emulation Viewport")
    setAccessibilityRole(.group)
  }

  var metalLayer: CAMetalLayer? {
    layer as? CAMetalLayer
  }

  /// Dynamically walks the live AppKit subview hierarchy to verify zero Liquid Glass views are
  /// mounted onto the Metal viewport host (0% WindowServer glass overhead during gameplay).
  var activeGlassOverlayCount: Int {
    Self.countGlassViews(in: self)
  }

  override func viewWillMove(toWindow newWindow: NSWindow?) {
    super.viewWillMove(toWindow: newWindow)
    if newWindow == nil {
      removeWindowObservers()
      resetModifierState()
      onResetKeyboard?()
      detachLayerIfNeeded()
    }
  }

  override func viewDidMoveToWindow() {
    super.viewDidMoveToWindow()
    if let window {
      installWindowObservers(for: window)
      updateMetalLayerGeometry()
      attachLayerIfNeeded()
      notifyBackingPropertiesChanged()
      requestFirstResponderDeferred()
    } else {
      removeWindowObservers()
      detachLayerIfNeeded()
    }
  }

  override func viewDidChangeBackingProperties() {
    super.viewDidChangeBackingProperties()
    updateMetalLayerGeometry()
    notifyBackingPropertiesChanged()
  }

  override func layout() {
    super.layout()
    updateMetalLayerGeometry()
  }

  override func resignFirstResponder() -> Bool {
    resetModifierState()
    onResetKeyboard?()
    return super.resignFirstResponder()
  }

  func updateMetalLayerGeometry() {
    guard let metalLayer else { return }
    let scale = window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2.0
    metalLayer.contentsScale = scale
    metalLayer.drawableSize = CGSize(
      width: max(bounds.width * scale, 1.0),
      height: max(bounds.height * scale, 1.0)
    )
  }

  func requestFirstResponderDeferred() {
    guard !isSessionPaused else { return }
    DispatchQueue.main.async { [weak self] in
      guard let self, !self.isSessionPaused, let window = self.window else { return }
      if window.firstResponder !== self {
        window.makeFirstResponder(self)
      }
    }
  }

  func syncFocusIfNeeded(focusNonce: UInt64) {
    guard !isSessionPaused, focusNonce != lastHandledFocusNonce else { return }
    lastHandledFocusNonce = focusNonce
    requestFirstResponderDeferred()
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
    removeWindowObservers()
    resetModifierState()
    detachLayerIfNeeded()
  }

  /// Tracks paused state independently so `didBecomeKeyNotification` never steals keyboard focus
  /// away from `QuickPauseOverlay` buttons (`[P2-APP-02]`).
  func setSessionPaused(_ paused: Bool) {
    let wasPaused = isSessionPaused
    isSessionPaused = paused
    if paused {
      resetModifierState()
      onResetKeyboard?()
    } else if wasPaused {
      requestFirstResponderDeferred()
    }
  }

  private func installWindowObservers(for window: NSWindow) {
    removeWindowObservers()
    let center = NotificationCenter.default
    let becameKey = center.addObserver(
      forName: NSWindow.didBecomeKeyNotification,
      object: window,
      queue: .main
    ) { [weak self] _ in
      MainActor.assumeIsolated {
        guard let self, !self.isSessionPaused else { return }
        self.requestFirstResponderDeferred()
      }
    }
    let resignedKey = center.addObserver(
      forName: NSWindow.didResignKeyNotification,
      object: window,
      queue: .main
    ) { [weak self] _ in
      MainActor.assumeIsolated {
        self?.resetModifierState()
        self?.onResetKeyboard?()
      }
    }
    let changedScreen = center.addObserver(
      forName: NSWindow.didChangeScreenNotification,
      object: window,
      queue: .main
    ) { [weak self] _ in
      MainActor.assumeIsolated {
        self?.updateMetalLayerGeometry()
        self?.notifyBackingPropertiesChanged()
      }
    }
    windowObservers = [becameKey, resignedKey, changedScreen]
  }

  private func removeWindowObservers() {
    let center = NotificationCenter.default
    for observer in windowObservers {
      center.removeObserver(observer)
    }
    windowObservers.removeAll()
  }

  private func notifyBackingPropertiesChanged() {
    let screen = window?.screen ?? NSScreen.main
    let headroom = Float(screen?.maximumExtendedDynamicRangeColorComponentValue ?? 1.0)
    onBackingPropertiesChanged?(max(headroom, 1.0))
  }

  private func resetModifierState() {
    shiftDown = false
    controlDown = false
    optionDown = false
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

  // MARK: - Keyboard & Modifier Event Forwarding (HIGH-1)

  override func keyDown(with event: NSEvent) {
    if event.modifierFlags.contains(.command) {
      super.keyDown(with: event)
      return
    }
    guard !isSessionPaused || event.keyCode == 0x35 else {
      super.keyDown(with: event)
      return
    }
    guard !event.isARepeat else { return }
    onKeyEvent?(event.keyCode, true)
  }

  override func keyUp(with event: NSEvent) {
    if event.modifierFlags.contains(.command) {
      super.keyUp(with: event)
      return
    }
    guard !isSessionPaused else {
      super.keyUp(with: event)
      return
    }
    onKeyEvent?(event.keyCode, false)
  }

  override func flagsChanged(with event: NSEvent) {
    guard !isSessionPaused else {
      resetModifierState()
      super.flagsChanged(with: event)
      return
    }
    let flags = event.modifierFlags
    let keyCode = event.keyCode
    let nextShift = flags.contains(.shift)
    let nextControl = flags.contains(.control)
    let nextOption = flags.contains(.option)

    if nextShift != shiftDown {
      shiftDown = nextShift
      let mapped =
        (keyCode == ModifierKeyCode.rightShift)
        ? ModifierKeyCode.rightShift
        : ModifierKeyCode.leftShift
      onKeyEvent?(mapped, nextShift)
    }
    if nextControl != controlDown {
      controlDown = nextControl
      let mapped =
        (keyCode == ModifierKeyCode.rightControl)
        ? ModifierKeyCode.rightControl
        : ModifierKeyCode.leftControl
      onKeyEvent?(mapped, nextControl)
    }
    if nextOption != optionDown {
      optionDown = nextOption
      let mapped =
        (keyCode == ModifierKeyCode.rightOption)
        ? ModifierKeyCode.rightOption
        : ModifierKeyCode.leftOption
      onKeyEvent?(mapped, nextOption)
    }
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
    view.onResetKeyboard = { [weak session] in
      session?.resetKeyboardState()
    }
    view.onBackingPropertiesChanged = { [weak session] headroom in
      session?.reconfigureMetalLayer(maxEdrHeadroom: headroom)
    }
    view.setSessionPaused(session.isPausedOverlayMounted)
    view.syncFocusIfNeeded(focusNonce: session.viewportFocusRequestNonce)
    return view
  }

  func updateNSView(_ nsView: MetalViewportNSView, context: Context) {
    // Only observe pause + focus nonce so 4 Hz telemetry never invalidates the viewport representable.
    let paused = session.isPausedOverlayMounted
    nsView.setSessionPaused(paused)
    if !paused {
      nsView.syncFocusIfNeeded(focusNonce: session.viewportFocusRequestNonce)
    }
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

      // HIGH-7: AX identifier lives solely on MetalViewportNSView (zero duplicate AX nodes).
      MetalViewportRepresentable(session: session)
        .ignoresSafeArea()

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
