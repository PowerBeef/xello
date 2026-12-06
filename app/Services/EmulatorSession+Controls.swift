// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import AppKit
import Foundation
import QuartzCore
import UniformTypeIdentifiers
import XelloBridge

extension EmulatorSession {
  // MARK: - Live Bridge Readback & Effective Session-Scoped Settings Accessors

  var bridgeEdramMode: EdramMode { engineBox?.withHandle { $0.edramMode } ?? .auto }
  var bridgeReadbackMode: ReadbackMode { engineBox?.withHandle { $0.readbackMode } ?? .auto }
  var bridgeLicenseMask: UInt32 {
    engineBox?.withHandle { $0.licenseMask } ?? LicenseMaskOption.fullRetail.rawValue
  }
  var bridgeResolutionScale: ResolutionScaleOption {
    engineBox?.withHandle { $0.resolutionScale } ?? .scale1x
  }
  var bridgeRumbleEnabled: Bool { engineBox?.withHandle { $0.rumbleEnabled } ?? true }
  var bridgeLeftDeadzone: UInt32 { engineBox?.withHandle { $0.leftDeadzone } ?? 0 }
  var bridgeRightDeadzone: UInt32 { engineBox?.withHandle { $0.rightDeadzone } ?? 0 }
  var bridgeTriggerThreshold: UInt32 { engineBox?.withHandle { $0.triggerThreshold } ?? 0 }
  var bridgeAotCacheEnabled: Bool { engineBox?.withHandle { $0.aotCacheEnabled } ?? true }
  var bridgeShaderCacheEnabled: Bool { engineBox?.withHandle { $0.shaderCacheEnabled } ?? true }
  var bridgeNetworkMode: NetworkModeOption { engineBox?.withHandle { $0.networkMode } ?? .offline }
  var bridgeNeuralOpticalFlowEnabled: Bool {
    engineBox?.withHandle { $0.neuralOpticalFlowEnabled } ?? false
  }
  var discSwapGeneration: UInt64 { engineBox?.withHandle { $0.discSwapGeneration } ?? 0 }

  var effectiveUpscalerMode: UpscalerMode {
    runtimeOverrides.upscalerMode ?? preferences.upscalerMode
  }
  var effectiveFrameInterpolationEnabled: Bool {
    runtimeOverrides.frameInterpolationEnabled ?? preferences.frameInterpolationEnabled
  }
  var effectiveNeuralOpticalFlowEnabled: Bool {
    runtimeOverrides.neuralOpticalFlowEnabled ?? preferences.neuralOpticalFlowEnabled
  }
  var effectiveHdrEdrEnabled: Bool {
    runtimeOverrides.hdrEdrEnabled ?? preferences.hdrEdrEnabled
  }
  var effectiveTargetFps: TargetFpsOption {
    runtimeOverrides.targetFps ?? preferences.targetFps
  }
  var effectiveEdramMode: EdramMode {
    runtimeOverrides.edramMode ?? preferences.edramMode
  }
  var effectiveReadbackMode: ReadbackMode {
    runtimeOverrides.readbackMode ?? preferences.readbackMode
  }
  var effectiveResolutionScale: ResolutionScaleOption {
    runtimeOverrides.resolutionScale ?? preferences.resolutionScale
  }
  var effectiveAudioForceStereo: Bool {
    runtimeOverrides.audioForceStereo ?? preferences.audioForceStereo
  }
  var effectiveAudioMuted: Bool {
    runtimeOverrides.audioMuted ?? preferences.audioMuted
  }
  var effectiveRumbleEnabled: Bool {
    runtimeOverrides.rumbleEnabled ?? preferences.rumbleEnabled
  }
  var effectiveLeftDeadzonePercent: Int {
    runtimeOverrides.leftDeadzonePercent ?? preferences.leftDeadzonePercent
  }
  var effectiveRightDeadzonePercent: Int {
    runtimeOverrides.rightDeadzonePercent ?? preferences.rightDeadzonePercent
  }
  var effectiveTriggerThresholdPercent: Int {
    runtimeOverrides.triggerThresholdPercent ?? preferences.triggerThresholdPercent
  }
  var effectiveAotCacheEnabled: Bool {
    runtimeOverrides.aotCacheEnabled ?? preferences.aotCacheEnabled
  }
  var effectiveShaderCacheEnabled: Bool {
    runtimeOverrides.shaderCacheEnabled ?? preferences.shaderCacheEnabled
  }
  var effectiveLicenseMask: LicenseMaskOption {
    runtimeOverrides.licenseMask ?? preferences.licenseMask
  }
  var effectiveNetworkMode: NetworkModeOption {
    runtimeOverrides.networkMode ?? preferences.networkMode
  }

  func setSettingsPresented(_ presented: Bool) {
    isSettingsPresented = presented
    updateTelemetryPollingState()
    if presented {
      refreshTelemetry()
      refreshCacheFootprintAsync()
    }
  }

  // MARK: - Compatibility Matrix, Neural Optical Flow & Rumble Test

  func loadCompatibilityMatrixAsync(bundle: Bundle = .main) {
    compatMatrixTask?.cancel()
    compatMatrixTask = Task { [weak self] in
      let loaded = await CompatibilityMatrixStore.loadBundled(bundle: bundle)
      guard !Task.isCancelled, let self else { return }
      self.compatibilityMatrix = loaded
    }
  }

  func updateNeuralOpticalFlow(_ enabled: Bool) {
    let isRuntime = sessionState.isActive
    if isRuntime {
      runtimeOverrides.neuralOpticalFlowEnabled = enabled
    } else {
      preferences.neuralOpticalFlowEnabled = enabled
      runtimeOverrides.neuralOpticalFlowEnabled = nil
    }
    _ = engineBox?.withHandle { $0.setNeuralOpticalFlow(enabled, isRuntimeOverride: isRuntime) }
    refreshTelemetry()
  }

  @discardableResult
  func testControllerRumble(userIndex: UInt32) -> Bool {
    rumbleTestFeedback = nil
    guard effectiveRumbleEnabled else {
      rumbleTestFeedback = "Enable Dual-Motor Controller Rumble above to test haptics."
      return false
    }
    let ok = engineBox?.withHandle { $0.testControllerRumble(userIndex: userIndex) } ?? false
    let slotNumber = Int(userIndex) + 1
    if ok {
      let slot = Int(userIndex) < controllerSlots.count ? controllerSlots[Int(userIndex)] : nil
      if let slot, slot.hasHaptics {
        rumbleTestFeedback = "Sent 250 ms dual-motor rumble pulse to Player \(slotNumber)."
      } else {
        rumbleTestFeedback =
          "Sent 250 ms test pulse to Slot \(slotNumber) (no physical haptics motor detected)."
      }
    } else {
      rumbleTestFeedback = "Slot \(slotNumber) is not connected."
    }
    return ok
  }

  // MARK: - Multi-Disc Swap

  @MainActor
  func swapDisc(url: URL) {
    guard hasActiveSession, let box = engineBox else {
      errorBannerMessage = "Cannot swap disc when no game session is active."
      return
    }
    let resolvedPath = url.standardizedFileURL.path
    let outcome: Result<Void, EngineBridgeError>? = box.withHandle { handle in
      do {
        try handle.swapDisc(path: resolvedPath)
        return .success(())
      } catch let bridgeError as EngineBridgeError {
        return .failure(bridgeError)
      } catch {
        return .failure(.bridgeCallFailed(operation: "Swap Disc", message: error.localizedDescription))
      }
    }
    guard let outcome else {
      errorBannerMessage = EngineBridgeError.engineUnavailable.localizedDescription
      return
    }
    switch outcome {
    case .success:
      errorBannerMessage = nil
      activeDiscPath = resolvedPath
      observedDiscSwapGeneration = box.withHandle { $0.discSwapGeneration } ?? observedDiscSwapGeneration
      if !isPausedOverlayMounted {
        requestViewportFocus()
      }
      refreshTelemetry()
    case .failure(let error):
      errorBannerMessage = error.localizedDescription
    }
  }

  func promptAndSwapDisc() {
    guard hasActiveSession else { return }
    let panel = NSOpenPanel()
    panel.title = "Swap Xbox 360 Disc"
    panel.message =
      "Choose replacement disc (.iso, .zar, STFS/GOD file, or extracted disc folder). Mounted read-only."
    panel.prompt = "Swap Disc"
    panel.canChooseFiles = true
    panel.canChooseDirectories = true
    panel.allowsMultipleSelection = false
    if let currentPath = activeDiscPath ?? activePackagePath {
      panel.directoryURL = URL(fileURLWithPath: currentPath).deletingLastPathComponent()
    }
    var allowedTypes: [UTType] = [.folder, .data]
    if let isoType = UTType(filenameExtension: "iso") { allowedTypes.append(isoType) }
    if let xisoType = UTType(filenameExtension: "xiso") { allowedTypes.append(xisoType) }
    if let zarType = UTType(filenameExtension: "zar") { allowedTypes.append(zarType) }
    panel.allowedContentTypes = allowedTypes
    // Standard modal NSOpenPanel; ZERO NSGlassEffectView / .glassEffect() mounted onto gameplay viewport.
    guard panel.runModal() == .OK, let selectedURL = panel.url else { return }
    swapDisc(url: selectedURL)
  }

  // MARK: - Metal Layer, Keyboard & Playtest Bridge

  func attachMetalLayer(_ layer: CAMetalLayer) {
    activeMetalLayer = layer
    _ = engineBox?.withHandle { $0.attachMetalLayer(layer) }
  }

  func detachMetalLayer() {
    activeMetalLayer = nil
    _ = engineBox?.withHandle { $0.detachMetalLayer() }
  }

  func reconfigureMetalLayer(maxEdrHeadroom: Float) {
    _ = engineBox?.withHandle { $0.reconfigureMetalLayer(maxEdrHeadroom: maxEdrHeadroom) }
  }

  func forwardKeyEvent(macKeyCode: UInt16, pressed: Bool) {
    // macOS virtual key code 0x35 (53) is Escape — toggles Quick Pause HUD in Experience mode.
    if macKeyCode == 0x35, pressed, hasActiveSession {
      togglePauseResume()
      return
    }
    guard sessionState == .running && !isPausedOverlayMounted else { return }
    _ = engineBox?.withHandle { $0.setKeyboardKey(macKeyCode: macKeyCode, pressed: pressed) }
  }

  func resetKeyboardState() {
    _ = engineBox?.withHandle { $0.resetKeyboardState() }
  }

  @discardableResult
  func setVirtualGamepad(userIndex: UInt32, gamepad: XelloVirtualGamepad) -> Bool {
    engineBox?.withHandle { $0.setVirtualGamepad(userIndex: userIndex, gamepad: gamepad) } ?? false
  }

  @discardableResult
  func clearVirtualGamepad(userIndex: UInt32) -> Bool {
    engineBox?.withHandle { $0.clearVirtualGamepad(userIndex: userIndex) } ?? false
  }

  @discardableResult
  func captureFramePng(to path: String) -> Bool {
    engineBox?.withHandle { $0.captureFramePng(to: path) } ?? false
  }

  @discardableResult
  func requestGpuTrace(to path: String) -> Bool {
    engineBox?.withHandle { $0.requestGpuTrace(to: path) } ?? false
  }
}
