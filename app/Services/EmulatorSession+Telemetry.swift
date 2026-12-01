// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation

extension EmulatorSession {
  func startTelemetryPolling() {
    telemetryTask?.cancel()
    telemetryTask = Task { [weak self] in
      while !Task.isCancelled {
        try? await Task.sleep(for: .milliseconds(250))
        guard !Task.isCancelled, let self else { break }
        self.refreshTelemetry()
      }
    }
  }

  func refreshTelemetry() {
    guard let rawState = engine?.sessionState else { return }
    if rawState != sessionState {
      applyEngineStateTransition(rawState)
    }
    refreshRuntimeAndHardwareSnapshots()
    refreshPeripheralSnapshots()
    refreshFrameTimesAndCaches()
  }

  private func refreshRuntimeAndHardwareSnapshots() {
    if let runtime = engine?.runtimeSnapshot() {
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
    if let perf = engine?.performanceTelemetry() {
      performanceTelemetry = perf
    }
    if let audio = engine?.audioTelemetry() {
      audioTelemetry = audio
    }
  }

  private func refreshPeripheralSnapshots() {
    if let input = engine?.inputTelemetry() {
      inputTelemetry = input
    }
    if let slots = engine?.allControllerSlots() {
      controllerSlots = slots
    }
    if let action = engine?.queryGuideButtonAction() {
      guideButtonAction = action
    }
  }

  private func refreshFrameTimesAndCaches() {
    if engine != nil {
      validFrameTimeCount = engine?.copyFrameTimes(into: &frameTimesRing) ?? 0
      frameTimingSummary = XMetalEngineHandle.summarizeFrameTimes(
        from: frameTimesRing,
        validCount: validFrameTimeCount
      )
    }
    refreshCacheFootprint()
  }

  func refreshCacheFootprint() {
    aotCacheBytesOnDisk = XMetalStoragePaths.directorySizeBytes(
      at: XMetalStoragePaths.aotCacheDirectory
    )
    let perfShaderBytes = performanceTelemetry.shaderArchiveBytesOnDisk
    let dirShaderBytes = XMetalStoragePaths.directorySizeBytes(
      at: XMetalStoragePaths.shaderCacheDirectory
    )
    shaderCacheBytesOnDisk = max(perfShaderBytes, dirShaderBytes)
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
