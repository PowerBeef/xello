// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Darwin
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

/// POSIX read-write lock keeping fast @MainActor telemetry/input reads lock-free against each other
/// while serializing teardown cleanly against background lifecycle operations (CRIT-1, CRIT-2).
nonisolated final class EngineReadWriteLock: @unchecked Sendable {
  private var rwlock = pthread_rwlock_t()

  init() {
    pthread_rwlock_init(&rwlock, nil)
  }

  deinit {
    pthread_rwlock_destroy(&rwlock)
  }

  func withReadLock<R>(_ body: () -> R) -> R {
    pthread_rwlock_rdlock(&rwlock)
    defer { pthread_rwlock_unlock(&rwlock) }
    return body()
  }

  func withWriteLock<R>(_ body: () -> R) -> R {
    pthread_rwlock_wrlock(&rwlock)
    defer { pthread_rwlock_unlock(&rwlock) }
    return body()
  }
}

/// Thread-safe owner pairing `~Copyable XelloEngineHandle` with `EngineCallbackBridge` so:
/// 1. `callbackBridge` strictly outlives `xello_engine_destroy` even on raw ARC deinit (CRIT-2).
/// 2. Blocking lifecycle operations (`launch`, `reset`, `stop`, `clearCaches`, `teardown`) run off
///    `@MainActor` on a dedicated serial queue (CRIT-1).
nonisolated final class EngineSessionBox: @unchecked Sendable {
  let callbackBridge = EngineCallbackBridge()
  private let rwLock = EngineReadWriteLock()
  private let lifecycleQueue = DispatchQueue(
    label: "com.xello.engine.lifecycle",
    qos: .userInitiated
  )
  private var handle: XelloEngineHandle?

  init?() {
    guard let created = XelloEngineHandle() else {
      return nil
    }
    handle = consume created
  }

  deinit {
    teardownSync()
  }

  func withHandle<R>(_ body: (borrowing XelloEngineHandle) -> R) -> R? {
    rwLock.withReadLock {
      switch handle {
      case .some(let borrowed):
        return body(borrowed)
      case .none:
        return nil
      }
    }
  }

  func withHandleFlat<R>(_ body: (borrowing XelloEngineHandle) -> R?) -> R? {
    rwLock.withReadLock {
      switch handle {
      case .some(let borrowed):
        return body(borrowed)
      case .none:
        return nil
      }
    }
  }

  func runLifecycle<R: Sendable>(
    _ work: @escaping @Sendable (borrowing XelloEngineHandle) -> R
  ) async -> R? {
    await withCheckedContinuation { continuation in
      lifecycleQueue.async { [self] in
        let result = self.withHandle(work)
        continuation.resume(returning: result)
      }
    }
  }

  func teardownSync() {
    callbackBridge.clearHandlers()
    rwLock.withReadLock {
      handle?.clearCallbacks()
    }
    rwLock.withWriteLock {
      handle = nil
    }
  }
}

extension EmulatorSession {
  func startTelemetryPolling() {
    telemetryTask?.cancel()
    telemetryTask = Task { [weak self] in
      while !Task.isCancelled {
        guard let self else { break }
        self.refreshTelemetry()
        try? await Task.sleep(for: .milliseconds(250))
      }
    }
  }

  func refreshTelemetry() {
    guard let rawState = engineBox?.withHandle({ $0.sessionState }) else { return }
    if rawState != sessionState {
      applyEngineStateTransition(rawState)
    }
    refreshRuntimeAndHardwareSnapshots()
    refreshPeripheralSnapshots()
    refreshFrameTimes()
    ensureMetalLayerAttachedOnMainIfNeeded()
  }

  private func refreshRuntimeAndHardwareSnapshots() {
    if let runtime = engineBox?.withHandleFlat({ $0.runtimeSnapshot() }) {
      runtimeSnapshot = runtime
      if !runtime.activeTitleName.isEmpty {
        activeGameTitle = runtime.activeTitleName
      }
      if runtime.activeTitleID != 0 {
        activeTitleIDHex = runtime.activeTitleIDHex
      }
      if runtime.state == .faulted, !runtime.lastError.isEmpty {
        errorBannerMessage = "Session stopped unexpectedly: \(runtime.lastError)"
      }
    }
    if let perf = engineBox?.withHandleFlat({ $0.performanceTelemetry() }) {
      performanceTelemetry = perf
    }
    if let audio = engineBox?.withHandleFlat({ $0.audioTelemetry() }) {
      audioTelemetry = audio
    }
  }

  private func refreshPeripheralSnapshots() {
    if let input = engineBox?.withHandleFlat({ $0.inputTelemetry() }) {
      inputTelemetry = input
    }
    if let slots = engineBox?.withHandle({ $0.allControllerSlots() }) {
      controllerSlots = slots
    }
    if let action = engineBox?.withHandle({ $0.queryGuideButtonAction() }) {
      guideButtonAction = action
    }
    if let net = engineBox?.withHandleFlat({ $0.networkTelemetry() }) {
      networkTelemetry = net
    }
    if let swapGen = engineBox?.withHandle({ $0.discSwapGeneration }) {
      observedDiscSwapGeneration = swapGen
    }
  }

  private func refreshFrameTimes() {
    if let box = engineBox {
      validFrameTimeCount = box.withHandle { $0.copyFrameTimes(into: &frameTimesRing) } ?? 0
      frameTimingSummary = XelloEngineHandle.summarizeFrameTimes(
        from: frameTimesRing,
        validCount: validFrameTimeCount
      )
    }
  }

  private func ensureMetalLayerAttachedOnMainIfNeeded() {
    guard sessionState == .running || sessionState == .paused,
      let layer = activeMetalLayer,
      !performanceTelemetry.layerAttached
    else {
      return
    }
    _ = engineBox?.withHandle { $0.attachMetalLayer(layer) }
  }

  /// Off-main @concurrent cache footprint scan — never invoked on the 250 ms gameplay tick (CRIT-1).
  func refreshCacheFootprintAsync() {
    cacheFootprintTask?.cancel()
    cacheFootprintTask = Task { [weak self] in
      let snapshot = await XelloStoragePaths.computeCacheFootprints()
      guard !Task.isCancelled, let self else { return }
      self.aotCacheBytesOnDisk = snapshot.aotBytes
      self.shaderCacheBytesOnDisk = max(
        self.performanceTelemetry.shaderArchiveBytesOnDisk,
        snapshot.shaderBytes
      )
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
}
