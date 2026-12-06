// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation
import QuartzCore
import XelloBridge
import os

/// Thread-safe weak trampoline bridging C99 callbacks back into @MainActor without retain cycles.
nonisolated final class EngineCallbackBridge: @unchecked Sendable {
  private struct Handlers {
    var onGuideButton: (@Sendable (UInt32, Bool) -> Void)?
    var onStateChange: (@Sendable (SessionState) -> Void)?
  }

  private let lock = OSAllocatedUnfairLock(initialState: Handlers())

  func setHandlers(
    onGuideButton: (@Sendable (UInt32, Bool) -> Void)?,
    onStateChange: (@Sendable (SessionState) -> Void)?
  ) {
    lock.withLock { state in
      state.onGuideButton = onGuideButton
      state.onStateChange = onStateChange
    }
  }

  func clearHandlers() {
    lock.withLock { state in
      state.onGuideButton = nil
      state.onStateChange = nil
    }
  }

  func dispatchGuideButton(userIndex: UInt32, pressed: Bool) {
    let handler = lock.withLock { $0.onGuideButton }
    handler?(userIndex, pressed)
  }

  func dispatchStateChange(_ newState: SessionState) {
    let handler = lock.withLock { $0.onStateChange }
    handler?(newState)
  }
}

@c
nonisolated func xelloBridgeGuideButtonTrampoline(
  _ userIndex: UInt32,
  _ pressed: UInt8,
  _ userData: UnsafeMutableRawPointer?
) {
  guard let userData else { return }
  let bridge = Unmanaged<EngineCallbackBridge>.fromOpaque(userData).takeUnretainedValue()
  bridge.dispatchGuideButton(userIndex: userIndex, pressed: pressed != 0)
}

@c
nonisolated func xelloBridgeStateChangeTrampoline(
  _ newState: XelloSessionState,
  _ userData: UnsafeMutableRawPointer?
) {
  guard let userData else { return }
  let bridge = Unmanaged<EngineCallbackBridge>.fromOpaque(userData).takeUnretainedValue()
  bridge.dispatchStateChange(SessionState(rawState: newState))
}

/// Single-owner box wrapping `~Copyable XelloEngineHandle` so `RetainedEngineHandle` can
/// deterministically run `xello_engine_destroy` before `callbackBridge` is released without
/// triggering Swift 6 optional-`~Copyable` consumption diagnostics.
nonisolated private final class OwnedHandleBox: @unchecked Sendable {
  let handle: XelloEngineHandle

  init(handle: consuming XelloEngineHandle) {
    self.handle = consume handle
  }
}

/// Reference-counted lifetime wrapper around `~Copyable XelloEngineHandle` so active telemetry or
/// lifecycle calls never hold a reader lock across blocking `stop`/`launch`/`join` waits while
/// guaranteeing `callbackBridge` strictly outlives `xello_engine_destroy` (`[P1-APP-03]`, CRIT-2).
nonisolated private final class RetainedEngineHandle: @unchecked Sendable {
  let callbackBridge: EngineCallbackBridge
  private var handleBox: OwnedHandleBox?

  init(handle: consuming XelloEngineHandle, callbackBridge: EngineCallbackBridge) {
    self.callbackBridge = callbackBridge
    self.handleBox = OwnedHandleBox(handle: consume handle)
  }

  deinit {
    clearCallbacks()
    handleBox = nil
    callbackBridge.clearHandlers()
  }

  func clearCallbacks() {
    handleBox?.handle.clearCallbacks()
  }

  func withHandle<R>(_ body: (borrowing XelloEngineHandle) -> R) -> R? {
    guard let handleBox else { return nil }
    return body(handleBox.handle)
  }

  func withHandleFlat<R>(_ body: (borrowing XelloEngineHandle) -> R?) -> R? {
    guard let handleBox else { return nil }
    return body(handleBox.handle)
  }
}

/// Thread-safe owner pairing `~Copyable XelloEngineHandle` with `EngineCallbackBridge` so:
/// 1. `callbackBridge` strictly outlives `xello_engine_destroy` even on raw ARC deinit (CRIT-2).
/// 2. Blocking lifecycle operations (`launch`, `reset`, `stop`, `clearCaches`, `teardown`) run off
///    `@MainActor` on a dedicated serial queue without holding any lock across waits (`[P1-APP-03]`).
nonisolated final class EngineSessionBox: @unchecked Sendable {
  private static let lifecycleQueueKey = DispatchSpecificKey<Bool>()

  let callbackBridge: EngineCallbackBridge
  private let retainedLock: OSAllocatedUnfairLock<RetainedEngineHandle?>
  private let lifecycleQueue = DispatchQueue(
    label: "com.xello.engine.lifecycle",
    qos: .userInitiated
  )

  init?() {
    guard let created = XelloEngineHandle() else {
      return nil
    }
    let bridge = EngineCallbackBridge()
    callbackBridge = bridge
    retainedLock = OSAllocatedUnfairLock(
      initialState: RetainedEngineHandle(handle: consume created, callbackBridge: bridge)
    )
    lifecycleQueue.setSpecific(key: Self.lifecycleQueueKey, value: true)
  }

  deinit {
    teardownSync()
  }

  private func acquireRetained() -> RetainedEngineHandle? {
    retainedLock.withLock { $0 }
  }

  func withHandle<R>(_ body: (borrowing XelloEngineHandle) -> R) -> R? {
    guard let retained = acquireRetained() else { return nil }
    return retained.withHandle(body)
  }

  func withHandleFlat<R>(_ body: (borrowing XelloEngineHandle) -> R?) -> R? {
    guard let retained = acquireRetained() else { return nil }
    return retained.withHandleFlat(body)
  }

  func runLifecycle<R: Sendable>(
    _ work: @escaping @Sendable (borrowing XelloEngineHandle) -> R
  ) async -> R? {
    await withCheckedContinuation { continuation in
      lifecycleQueue.async { [self] in
        guard let retained = self.acquireRetained() else {
          continuation.resume(returning: nil)
          return
        }
        let result = retained.withHandle(work)
        continuation.resume(returning: result)
      }
    }
  }

  func teardownSync() {
    callbackBridge.clearHandlers()
    let detached: RetainedEngineHandle? = retainedLock.withLock { state in
      let current = state
      state = nil
      return current
    }
    detached?.clearCallbacks()
    if DispatchQueue.getSpecific(key: Self.lifecycleQueueKey) != true {
      lifecycleQueue.sync {}
    }
    _ = detached
  }
}

extension EmulatorSession {
  var shouldPollTelemetry: Bool {
    sessionState != .idle || isSettingsPresented || isDiagnosticsPresented
  }

  func updateTelemetryPollingState() {
    guard autoStartTelemetryEnabled else { return }
    if shouldPollTelemetry {
      if telemetryTask == nil {
        startTelemetryPolling()
      }
    } else {
      telemetryTask?.cancel()
      telemetryTask = nil
    }
  }

  func startTelemetryPolling() {
    telemetryTask?.cancel()
    telemetryTask = Task { [weak self] in
      while !Task.isCancelled {
        guard let self else { break }
        if !self.shouldPollTelemetry {
          self.telemetryTask = nil
          break
        }
        self.refreshTelemetry(fullSnapshot: self.needsDetailedTelemetry)
        try? await Task.sleep(for: .milliseconds(250))
      }
    }
  }

  private var needsDetailedTelemetry: Bool {
    isPerfHudMounted || isPausedOverlayMounted || isSettingsPresented || isDiagnosticsPresented
      || sessionState != .running
  }

  func refreshTelemetry(fullSnapshot: Bool = true) {
    guard let rawState = engineBox?.withHandle({ $0.sessionState }) else { return }
    if !isPreparingLaunch && rawState != sessionState {
      applyEngineStateTransition(rawState)
    }
    if fullSnapshot || needsDetailedTelemetry {
      refreshRuntimeAndHardwareSnapshots()
      refreshPeripheralSnapshots()
      refreshFrameTimes()
    }
    ensureMetalLayerAttachedOnMainIfNeeded()
  }

  func surfaceFaultBannerIfNeeded(previousState: SessionState) {
    if let runtime = engineBox?.withHandleFlat({ $0.runtimeSnapshot() }) {
      if runtimeSnapshot != runtime {
        runtimeSnapshot = runtime
      }
      guard previousState != .faulted || !hasSurfacedFaultForCurrentSession else { return }
      hasSurfacedFaultForCurrentSession = true
      if !runtime.lastError.isEmpty {
        errorBannerMessage = "Session stopped unexpectedly: \(runtime.lastError)"
      } else if errorBannerMessage == nil {
        errorBannerMessage = "Session stopped unexpectedly."
      }
      return
    }
    if previousState != .faulted || !hasSurfacedFaultForCurrentSession {
      hasSurfacedFaultForCurrentSession = true
      if errorBannerMessage == nil {
        errorBannerMessage = "Session stopped unexpectedly."
      }
    }
  }

  private func refreshRuntimeAndHardwareSnapshots() {
    if let runtime = engineBox?.withHandleFlat({ $0.runtimeSnapshot() }) {
      if runtimeSnapshot != runtime {
        runtimeSnapshot = runtime
      }
      if !runtime.activeTitleName.isEmpty && activeGameTitle != runtime.activeTitleName {
        activeGameTitle = runtime.activeTitleName
      }
      if runtime.activeTitleID != 0 && activeTitleIDHex != runtime.activeTitleIDHex {
        activeTitleIDHex = runtime.activeTitleIDHex
      }
      if runtime.state == .faulted && !hasSurfacedFaultForCurrentSession && !runtime.lastError.isEmpty {
        hasSurfacedFaultForCurrentSession = true
        errorBannerMessage = "Session stopped unexpectedly: \(runtime.lastError)"
      }
    }
    if let perf = engineBox?.withHandleFlat({ $0.performanceTelemetry() }) {
      if performanceTelemetry != perf { performanceTelemetry = perf }
    }
    if let audio = engineBox?.withHandleFlat({ $0.audioTelemetry() }) {
      if audioTelemetry != audio { audioTelemetry = audio }
    }
  }

  private func refreshPeripheralSnapshots() {
    if let input = engineBox?.withHandleFlat({ $0.inputTelemetry() }) {
      if inputTelemetry != input { inputTelemetry = input }
    }
    if let slots = engineBox?.withHandle({ $0.allControllerSlots() }) {
      if !Self.controllerSlotsEqual(controllerSlots, slots) { controllerSlots = slots }
    }
    if let action = engineBox?.withHandle({ $0.queryGuideButtonAction() }) {
      if guideButtonAction != action { guideButtonAction = action }
    }
    if let net = engineBox?.withHandleFlat({ $0.networkTelemetry() }) {
      if networkTelemetry != net { networkTelemetry = net }
    }
    if let swapGen = engineBox?.withHandle({ $0.discSwapGeneration }) {
      if observedDiscSwapGeneration != swapGen { observedDiscSwapGeneration = swapGen }
    }
  }

  private func refreshFrameTimes() {
    if let box = engineBox {
      validFrameTimeCount = box.withHandle { $0.copyFrameTimes(into: &frameTimesRing) } ?? 0
      let summary = XelloEngineHandle.summarizeFrameTimes(
        from: frameTimesRing,
        validCount: validFrameTimeCount
      )
      if frameTimingSummary != summary {
        frameTimingSummary = summary
      }
    }
  }

  private func ensureMetalLayerAttachedOnMainIfNeeded() {
    guard sessionState == .running || sessionState == .paused,
      let layer = activeMetalLayer
    else {
      return
    }
    let attached =
      engineBox?.withHandleFlat({ $0.performanceTelemetry()?.layerAttached })
      ?? performanceTelemetry.layerAttached
    if !attached {
      _ = engineBox?.withHandle { $0.attachMetalLayer(layer) }
    }
  }

  /// Off-main @concurrent cache footprint scan — never invoked on the 250 ms gameplay tick (CRIT-1).
  func refreshCacheFootprintAsync() {
    cacheFootprintTask?.cancel()
    cacheFootprintTask = Task { [weak self] in
      let snapshot = await XelloStoragePaths.computeCacheFootprints()
      guard !Task.isCancelled, let self else { return }
      if self.aotCacheBytesOnDisk != snapshot.aotBytes {
        self.aotCacheBytesOnDisk = snapshot.aotBytes
      }
      let nextShaderBytes = max(
        self.performanceTelemetry.shaderArchiveBytesOnDisk,
        snapshot.shaderBytes
      )
      if self.shaderCacheBytesOnDisk != nextShaderBytes {
        self.shaderCacheBytesOnDisk = nextShaderBytes
      }
    }
  }

  func copyLatestFrameTimes() -> [Double] {
    guard validFrameTimeCount > 0 else { return [] }
    let span: Span<Double> = frameTimesRing.span
    var out: [Double] = []
    out.reserveCapacity(validFrameTimeCount)
    for idx in 0..<validFrameTimeCount {
      out.append(span[idx])
    }
    return out
  }

  private static func controllerSlotsEqual(
    _ lhs: borrowing InlineArray<4, ControllerSlotInfo>,
    _ rhs: borrowing InlineArray<4, ControllerSlotInfo>
  ) -> Bool {
    for idx in 0..<4 where lhs[idx] != rhs[idx] {
      return false
    }
    return true
  }
}
