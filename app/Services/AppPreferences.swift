// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation
import Observation

/// Persistent global user preferences backed by UserDefaults (never writing to user game folders).
@Observable
final class AppPreferences {
  private enum Key {
    static let upscalerMode = "xello.graphics.upscalerMode"
    static let frameInterpolation = "xello.graphics.frameInterpolation"
    static let neuralOpticalFlow = "xello.graphics.neuralOpticalFlow"
    static let hdrEdr = "xello.graphics.hdrEdr"
    static let targetFps = "xello.graphics.targetFps"
    static let edramMode = "xello.graphics.edramMode"
    static let readbackMode = "xello.graphics.readbackMode"
    static let resolutionScale = "xello.graphics.resolutionScale"
    static let audioForceStereo = "xello.audio.forceStereo"
    static let audioMuted = "xello.audio.muted"
    static let rumbleEnabled = "xello.input.rumbleEnabled"
    static let aotCacheEnabled = "xello.system.aotCacheEnabled"
    static let shaderCacheEnabled = "xello.system.shaderCacheEnabled"
    static let licenseMask = "xello.system.licenseMask"
    static let networkMode = "xello.net.mode"
    static let libraryFolders = "xello.library.folderPaths"
    static let recentPlayDates = "xello.library.recentPlayDates"
  }

  @ObservationIgnored private let defaults: UserDefaults

  var upscalerMode: UpscalerMode {
    didSet { defaults.set(upscalerMode.rawValue, forKey: Key.upscalerMode) }
  }

  var frameInterpolationEnabled: Bool {
    didSet { defaults.set(frameInterpolationEnabled, forKey: Key.frameInterpolation) }
  }

  var neuralOpticalFlowEnabled: Bool {
    didSet { defaults.set(neuralOpticalFlowEnabled, forKey: Key.neuralOpticalFlow) }
  }

  var hdrEdrEnabled: Bool {
    didSet { defaults.set(hdrEdrEnabled, forKey: Key.hdrEdr) }
  }

  var targetFps: TargetFpsOption {
    didSet { defaults.set(Int(targetFps.rawValue), forKey: Key.targetFps) }
  }

  var edramMode: EdramMode {
    didSet { defaults.set(edramMode.rawValue, forKey: Key.edramMode) }
  }

  var readbackMode: ReadbackMode {
    didSet { defaults.set(readbackMode.rawValue, forKey: Key.readbackMode) }
  }

  var resolutionScale: ResolutionScaleOption {
    didSet { defaults.set(resolutionScale.rawValue, forKey: Key.resolutionScale) }
  }

  var audioForceStereo: Bool {
    didSet { defaults.set(audioForceStereo, forKey: Key.audioForceStereo) }
  }

  var audioMuted: Bool {
    didSet { defaults.set(audioMuted, forKey: Key.audioMuted) }
  }

  var rumbleEnabled: Bool {
    didSet { defaults.set(rumbleEnabled, forKey: Key.rumbleEnabled) }
  }

  var aotCacheEnabled: Bool {
    didSet { defaults.set(aotCacheEnabled, forKey: Key.aotCacheEnabled) }
  }

  var shaderCacheEnabled: Bool {
    didSet { defaults.set(shaderCacheEnabled, forKey: Key.shaderCacheEnabled) }
  }

  var licenseMask: LicenseMaskOption {
    didSet {
      defaults.set(Int(Int32(bitPattern: licenseMask.rawValue)), forKey: Key.licenseMask)
    }
  }

  var networkMode: NetworkModeOption {
    didSet {
      defaults.set(networkMode.rawValue, forKey: Key.networkMode)
    }
  }

  var libraryFolderPaths: [String] {
    didSet { defaults.set(libraryFolderPaths, forKey: Key.libraryFolders) }
  }

  var recentlyPlayedDates: [String: Date] {
    didSet {
      let encoded = recentlyPlayedDates.mapValues { $0.timeIntervalSince1970 }
      defaults.set(encoded, forKey: Key.recentPlayDates)
    }
  }

  init(defaults: UserDefaults = .standard) {
    self.defaults = defaults
    upscalerMode =
      defaults.string(forKey: Key.upscalerMode).flatMap(UpscalerMode.init(rawValue:)) ?? .spatial
    frameInterpolationEnabled = defaults.bool(forKey: Key.frameInterpolation)
    neuralOpticalFlowEnabled = defaults.bool(forKey: Key.neuralOpticalFlow)
    hdrEdrEnabled = defaults.object(forKey: Key.hdrEdr) as? Bool ?? true
    let rawFps = defaults.object(forKey: Key.targetFps) as? Int
    targetFps =
      rawFps.flatMap { TargetFpsOption(rawValue: UInt32(max($0, 0))) } ?? .fps120
    edramMode =
      defaults.string(forKey: Key.edramMode).flatMap(EdramMode.init(rawValue:)) ?? .auto
    readbackMode =
      defaults.string(forKey: Key.readbackMode).flatMap(ReadbackMode.init(rawValue:)) ?? .auto
    let rawScale = defaults.object(forKey: Key.resolutionScale) as? Int
    resolutionScale = rawScale.flatMap(ResolutionScaleOption.init(rawValue:)) ?? .scale1x
    audioForceStereo = defaults.bool(forKey: Key.audioForceStereo)
    audioMuted = defaults.bool(forKey: Key.audioMuted)
    rumbleEnabled = defaults.object(forKey: Key.rumbleEnabled) as? Bool ?? true
    aotCacheEnabled = defaults.object(forKey: Key.aotCacheEnabled) as? Bool ?? true
    shaderCacheEnabled = defaults.object(forKey: Key.shaderCacheEnabled) as? Bool ?? true
    if let rawMask = defaults.object(forKey: Key.licenseMask) as? Int {
      licenseMask = LicenseMaskOption(mask: UInt32(bitPattern: Int32(truncatingIfNeeded: rawMask)))
    } else {
      licenseMask = .fullRetail
    }
    networkMode =
      defaults.string(forKey: Key.networkMode).flatMap(NetworkModeOption.init(rawValue:)) ?? .offline
    libraryFolderPaths = defaults.stringArray(forKey: Key.libraryFolders) ?? []

    if let rawDates = defaults.dictionary(forKey: Key.recentPlayDates) as? [String: Double] {
      recentlyPlayedDates = rawDates.mapValues { Date(timeIntervalSince1970: $0) }
    } else {
      recentlyPlayedDates = [:]
    }
  }

  func recordPlay(key: String, at date: Date = Date()) {
    recentlyPlayedDates[key] = date
  }

  // MARK: - Explicit Override Tracking (preserves Apple Silicon HostTierDefaults for unedited keys)

  var hasExplicitUpscalerMode: Bool { defaults.object(forKey: Key.upscalerMode) != nil }
  var hasExplicitFrameInterpolation: Bool { defaults.object(forKey: Key.frameInterpolation) != nil }
  var hasExplicitNeuralOpticalFlow: Bool { defaults.object(forKey: Key.neuralOpticalFlow) != nil }
  var hasExplicitHdrEdr: Bool { defaults.object(forKey: Key.hdrEdr) != nil }
  var hasExplicitTargetFps: Bool { defaults.object(forKey: Key.targetFps) != nil }
  var hasExplicitEdramMode: Bool { defaults.object(forKey: Key.edramMode) != nil }
  var hasExplicitReadbackMode: Bool { defaults.object(forKey: Key.readbackMode) != nil }
  var hasExplicitResolutionScale: Bool { defaults.object(forKey: Key.resolutionScale) != nil }
  var hasExplicitAudioForceStereo: Bool { defaults.object(forKey: Key.audioForceStereo) != nil }
  var hasExplicitAudioMuted: Bool { defaults.object(forKey: Key.audioMuted) != nil }
  var hasExplicitRumbleEnabled: Bool { defaults.object(forKey: Key.rumbleEnabled) != nil }
  var hasExplicitAotCacheEnabled: Bool { defaults.object(forKey: Key.aotCacheEnabled) != nil }
  var hasExplicitShaderCacheEnabled: Bool { defaults.object(forKey: Key.shaderCacheEnabled) != nil }
  var hasExplicitLicenseMask: Bool { defaults.object(forKey: Key.licenseMask) != nil }
  var hasExplicitNetworkMode: Bool { defaults.object(forKey: Key.networkMode) != nil }

  func applyGraphicsOverrides(to handle: borrowing XelloEngineHandle, isRuntime: Bool) {
    if hasExplicitUpscalerMode {
      handle.setUpscalerMode(upscalerMode, isRuntimeOverride: isRuntime)
    }
    if hasExplicitFrameInterpolation {
      handle.setFrameInterpolation(frameInterpolationEnabled, isRuntimeOverride: isRuntime)
    }
    if hasExplicitNeuralOpticalFlow {
      handle.setNeuralOpticalFlow(neuralOpticalFlowEnabled, isRuntimeOverride: isRuntime)
    }
    if hasExplicitHdrEdr {
      handle.setHdrEdr(hdrEdrEnabled, isRuntimeOverride: isRuntime)
    }
    if hasExplicitTargetFps {
      handle.setTargetFps(targetFps.rawValue, isRuntimeOverride: isRuntime)
    }
    if hasExplicitResolutionScale {
      handle.setResolutionScale(resolutionScale, isRuntimeOverride: isRuntime)
    }
    if hasExplicitEdramMode {
      handle.setEdramMode(edramMode, isRuntimeOverride: isRuntime)
    }
    if hasExplicitReadbackMode {
      handle.setReadbackMode(readbackMode, isRuntimeOverride: isRuntime)
    }
  }

  func applySystemOverrides(to handle: borrowing XelloEngineHandle, isRuntime: Bool) {
    if hasExplicitLicenseMask {
      handle.setLicenseMask(licenseMask.rawValue, isRuntimeOverride: isRuntime)
    }
    if hasExplicitAudioForceStereo {
      handle.setAudioForceStereo(audioForceStereo, isRuntimeOverride: isRuntime)
    }
    if hasExplicitAudioMuted {
      handle.setAudioMuted(audioMuted, isRuntimeOverride: isRuntime)
    }
    if hasExplicitRumbleEnabled {
      handle.setRumbleEnabled(rumbleEnabled, isRuntimeOverride: isRuntime)
    }
    if hasExplicitAotCacheEnabled {
      handle.setAotCacheEnabled(aotCacheEnabled, isRuntimeOverride: isRuntime)
    }
    if hasExplicitShaderCacheEnabled {
      handle.setShaderCacheEnabled(shaderCacheEnabled, isRuntimeOverride: isRuntime)
    }
    if hasExplicitNetworkMode {
      handle.setNetworkMode(networkMode, isRuntimeOverride: isRuntime)
    }
  }
}
