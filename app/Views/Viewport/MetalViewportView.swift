// Copyright (c) 2026 Xello Contributors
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
  private var isPausedOverlayActive = false
  private var lastPauseTitle = ""
  private var lastHandledFocusNonce: UInt64 = 0
  private var shiftDown = false
  private var controlDown = false
  private var optionDown = false
  private var glassOverlayContainer: NSGlassEffectContainerView?
  private var pauseBadgeGlassView: NSGlassEffectView?
  private var windowObservers: [any NSObjectProtocol] = []
  private var accessibilityObserver: (any NSObjectProtocol)?

  override init(frame frameRect: NSRect) {
    super.init(frame: frameRect)
    configureMetalBacking()
    installAccessibilityObserver()
  }

  required init?(coder: NSCoder) {
    super.init(coder: coder)
    configureMetalBacking()
    installAccessibilityObserver()
  }

  isolated deinit {
    removeWindowObservers()
    if let accessibilityObserver {
      NSWorkspace.shared.notificationCenter.removeObserver(accessibilityObserver)
    }
    tearDown()
  }

  override var acceptsFirstResponder: Bool {
    true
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

  /// Dynamically walks the live AppKit subview hierarchy to count mounted Liquid Glass views.
  /// Guaranteed `0` during active unpaused gameplay and after stop/resume.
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
    guard !isPausedOverlayActive else { return }
    DispatchQueue.main.async { [weak self] in
      guard let self, !self.isPausedOverlayActive, let window = self.window else { return }
      if window.firstResponder !== self {
        window.makeFirstResponder(self)
      }
    }
  }

  func syncFocusIfNeeded(focusNonce: UInt64) {
    guard focusNonce != lastHandledFocusNonce else { return }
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
    removeAppKitGlassOverlay()
    detachLayerIfNeeded()
  }

  /// Mounts or completely removes the AppKit `NSGlassEffectContainerView` + `NSGlassEffectView`.
  /// Positioned top-leading so it never overlaps or nests with the centered SwiftUI Quick Pause HUD.
  func setPausedOverlayMounted(_ mounted: Bool, title: String) {
    let wasPaused = isPausedOverlayActive
    isPausedOverlayActive = mounted
    lastPauseTitle = title

    guard mounted else {
      removeAppKitGlassOverlay()
      if wasPaused {
        requestFirstResponderDeferred()
      }
      return
    }
    resetModifierState()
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

  private func installWindowObservers(for window: NSWindow) {
    removeWindowObservers()
    let center = NotificationCenter.default
    let becameKey = center.addObserver(
      forName: NSWindow.didBecomeKeyNotification,
      object: window,
      queue: .main
    ) { [weak self] _ in
      MainActor.assumeIsolated {
        self?.requestFirstResponderDeferred()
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

  private func installAccessibilityObserver() {
    accessibilityObserver = NSWorkspace.shared.notificationCenter.addObserver(
      forName: NSWorkspace.accessibilityDisplayOptionsDidChangeNotification,
      object: nil,
      queue: .main
    ) { [weak self] _ in
      MainActor.assumeIsolated {
        guard let self else { return }
        self.setPausedOverlayMounted(self.isPausedOverlayActive, title: self.lastPauseTitle)
      }
    }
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
    glassView.effectIsInteractive = false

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

  // MARK: - Keyboard & Modifier Event Forwarding (HIGH-1)

  override func keyDown(with event: NSEvent) {
    if event.modifierFlags.contains(.command) {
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
    onKeyEvent?(event.keyCode, false)
  }

  override func flagsChanged(with event: NSEvent) {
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
    view.setPausedOverlayMounted(false, title: session.activeGameTitle)
    view.syncFocusIfNeeded(focusNonce: session.viewportFocusRequestNonce)
    return view
  }

  func updateNSView(_ nsView: MetalViewportNSView, context: Context) {
    // Keep single Liquid Glass container during Pause (SwiftUI QuickPauseOverlay owns the glass
    // container; AppKit badge stays unmounted in SwiftUI Experience mode per MED-1).
    nsView.setPausedOverlayMounted(false, title: session.activeGameTitle)
    if !session.isPausedOverlayMounted {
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
