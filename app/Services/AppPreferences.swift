// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation
import Observation

/// Persistent global user preferences backed by UserDefaults (never writing to user game folders).
@Observable
final class AppPreferences {
  private enum Key {
    static let upscalerMode = "xmetal.graphics.upscalerMode"
    static let frameInterpolation = "xmetal.graphics.frameInterpolation"
    static let hdrEdr = "xmetal.graphics.hdrEdr"
    static let targetFps = "xmetal.graphics.targetFps"
    static let edramMode = "xmetal.graphics.edramMode"
    static let resolutionScale = "xmetal.graphics.resolutionScale"
    static let audioForceStereo = "xmetal.audio.forceStereo"
    static let audioMuted = "xmetal.audio.muted"
    static let rumbleEnabled = "xmetal.input.rumbleEnabled"
    static let aotCacheEnabled = "xmetal.system.aotCacheEnabled"
    static let shaderCacheEnabled = "xmetal.system.shaderCacheEnabled"
    static let libraryFolders = "xmetal.library.folderPaths"
    static let recentPlayDates = "xmetal.library.recentPlayDates"
  }

  @ObservationIgnored private let defaults: UserDefaults

  var upscalerMode: UpscalerMode {
    didSet { defaults.set(upscalerMode.rawValue, forKey: Key.upscalerMode) }
  }

  var frameInterpolationEnabled: Bool {
    didSet { defaults.set(frameInterpolationEnabled, forKey: Key.frameInterpolation) }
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
    hdrEdrEnabled = defaults.object(forKey: Key.hdrEdr) as? Bool ?? true
    let rawFps = defaults.object(forKey: Key.targetFps) as? Int
    targetFps =
      rawFps.flatMap { TargetFpsOption(rawValue: UInt32(max($0, 0))) } ?? .fps120
    edramMode =
      defaults.string(forKey: Key.edramMode).flatMap(EdramMode.init(rawValue:)) ?? .auto
    let rawScale = defaults.object(forKey: Key.resolutionScale) as? Int
    resolutionScale = rawScale.flatMap(ResolutionScaleOption.init(rawValue:)) ?? .scale1x
    audioForceStereo = defaults.bool(forKey: Key.audioForceStereo)
    audioMuted = defaults.bool(forKey: Key.audioMuted)
    rumbleEnabled = defaults.object(forKey: Key.rumbleEnabled) as? Bool ?? true
    aotCacheEnabled = defaults.object(forKey: Key.aotCacheEnabled) as? Bool ?? true
    shaderCacheEnabled = defaults.object(forKey: Key.shaderCacheEnabled) as? Bool ?? true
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
}
