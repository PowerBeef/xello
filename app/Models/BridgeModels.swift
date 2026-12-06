// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation
import XelloBridge

nonisolated enum SessionState: Int, Equatable, Hashable, Sendable {
  case idle = 0
  case loading = 1
  case running = 2
  case paused = 3
  case faulted = 4
  case stopping = 5

  init(rawState: XelloSessionState) {
    switch rawState {
    case XELLO_SESSION_IDLE:
      self = .idle
    case XELLO_SESSION_LOADING:
      self = .loading
    case XELLO_SESSION_RUNNING:
      self = .running
    case XELLO_SESSION_PAUSED:
      self = .paused
    case XELLO_SESSION_FAULTED:
      self = .faulted
    case XELLO_SESSION_STOPPING:
      self = .stopping
    default:
      self = .idle
    }
  }

  var isActiveSession: Bool {
    switch self {
    case .loading, .running, .paused, .stopping:
      return true
    case .idle, .faulted:
      return false
    }
  }

  var isActive: Bool {
    isActiveSession
  }

  var displayLabel: String {
    switch self {
    case .idle:
      return "Idle"
    case .loading:
      return "Loading"
    case .running:
      return "Running"
    case .paused:
      return "Paused"
    case .faulted:
      return "Faulted"
    case .stopping:
      return "Stopping"
    }
  }
}

nonisolated enum EdramMode: String, CaseIterable, Identifiable, Equatable, Sendable {
  case auto = "auto"
  case tierA = "tier_a"
  case tierB = "tier_b"

  var id: String { rawValue }

  init(bridgeValue: XelloEdramMode) {
    switch bridgeValue {
    case XELLO_EDRAM_MODE_TIER_A:
      self = .tierA
    case XELLO_EDRAM_MODE_TIER_B:
      self = .tierB
    default:
      self = .auto
    }
  }

  var bridgeValue: XelloEdramMode {
    switch self {
    case .auto:
      return XELLO_EDRAM_MODE_AUTO
    case .tierA:
      return XELLO_EDRAM_MODE_TIER_A
    case .tierB:
      return XELLO_EDRAM_MODE_TIER_B
    }
  }

  var displayLabel: String {
    switch self {
    case .auto:
      return "Auto (TBDR + ROV Escalation)"
    case .tierA:
      return "Tier-A (Native TBDR)"
    case .tierB:
      return "Tier-B (Bit-Exact ROV)"
    }
  }

  var shortLabel: String {
    switch self {
    case .auto:
      return "Auto"
    case .tierA:
      return "Tier-A"
    case .tierB:
      return "Tier-B"
    }
  }
}

nonisolated enum ReadbackMode: String, CaseIterable, Identifiable, Equatable, Sendable {
  case auto
  case none
  case fast
  case full

  var id: String { rawValue }

  init(bridgeValue: XelloReadbackMode) {
    switch bridgeValue {
    case XELLO_READBACK_MODE_NONE:
      self = .none
    case XELLO_READBACK_MODE_FAST:
      self = .fast
    case XELLO_READBACK_MODE_FULL:
      self = .full
    default:
      self = .auto
    }
  }

  var bridgeValue: XelloReadbackMode {
    switch self {
    case .auto:
      return XELLO_READBACK_MODE_AUTO
    case .none:
      return XELLO_READBACK_MODE_NONE
    case .fast:
      return XELLO_READBACK_MODE_FAST
    case .full:
      return XELLO_READBACK_MODE_FULL
    }
  }

  var displayLabel: String {
    switch self {
    case .auto:
      return "Auto (Per-Title)"
    case .none:
      return "None (Fastest)"
    case .fast:
      return "Fast (Zero-Stall UMA)"
    case .full:
      return "Full (Immediate CPU Sync)"
    }
  }
}

nonisolated enum NetworkModeOption: String, CaseIterable, Identifiable, Equatable, Sendable {
  case offline = "offline"
  case systemLink = "system_link"

  var id: String { rawValue }

  init(bridgeValue: XelloNetworkMode) {
    self = (bridgeValue == XELLO_NETWORK_MODE_SYSTEM_LINK) ? .systemLink : .offline
  }

  var bridgeValue: XelloNetworkMode {
    self == .systemLink ? XELLO_NETWORK_MODE_SYSTEM_LINK : XELLO_NETWORK_MODE_OFFLINE
  }

  var displayLabel: String {
    self == .systemLink ? "System Link (LAN & Bonjour)" : "Offline (Deterministic Local)"
  }
}

nonisolated enum LicenseMaskOption: UInt32, CaseIterable, Identifiable, Equatable, Sendable {
  case fullRetail = 0xFFFF_FFFF
  case trial = 0

  var id: UInt32 { rawValue }

  init(mask: UInt32) {
    self = (mask == 0) ? .trial : .fullRetail
  }

  var displayLabel: String {
    switch self {
    case .fullRetail:
      return "Full Retail / All DLC (-1)"
    case .trial:
      return "Trial / Unlicensed (0)"
    }
  }
}

nonisolated enum UpscalerMode: String, CaseIterable, Identifiable, Equatable, Sendable {
  case off = "none"
  case spatial = "spatial"
  case temporal = "temporal"

  var id: String { rawValue }

  init(rawBridgeByte: UInt8) {
    switch rawBridgeByte {
    case UInt8(XELLO_UPSCALER_MODE_NONE.rawValue):
      self = .off
    case UInt8(XELLO_UPSCALER_MODE_TEMPORAL.rawValue):
      self = .temporal
    default:
      self = .spatial
    }
  }

  var bridgeValue: XelloUpscalerMode {
    switch self {
    case .off:
      return XELLO_UPSCALER_MODE_NONE
    case .spatial:
      return XELLO_UPSCALER_MODE_SPATIAL
    case .temporal:
      return XELLO_UPSCALER_MODE_TEMPORAL
    }
  }

  var displayLabel: String {
    switch self {
    case .off:
      return "Off"
    case .spatial:
      return "Spatial (Recommended)"
    case .temporal:
      return "Temporal"
    }
  }

  var shortLabel: String {
    switch self {
    case .off:
      return "Off"
    case .spatial:
      return "MetalFX Spatial"
    case .temporal:
      return "MetalFX Temporal"
    }
  }
}

nonisolated enum TargetFpsOption: UInt32, CaseIterable, Identifiable, Equatable, Sendable {
  case fps30 = 30
  case fps60 = 60
  case fps120 = 120
  case uncapped = 0

  var id: UInt32 { rawValue }

  var displayLabel: String {
    switch self {
    case .fps30:
      return "30 Hz"
    case .fps60:
      return "60 Hz"
    case .fps120:
      return "120 Hz (ProMotion VRR)"
    case .uncapped:
      return "Uncapped"
    }
  }
}

nonisolated enum ResolutionScaleOption: Int, CaseIterable, Identifiable, Equatable, Sendable {
  case scale1x = 1
  case scale2x = 2
  case scale3x = 3

  var id: Int { rawValue }

  var displayLabel: String {
    switch self {
    case .scale1x:
      return "1× (720p)"
    case .scale2x:
      return "2× (1440p)"
    case .scale3x:
      return "3× (2160p)"
    }
  }
}

nonisolated enum GuideButtonActionState: Int, Equatable, Sendable {
  case unknown = 0
  case systemDefault = 1
  case deferToApp = 2
  case disabled = 3

  init(bridgeValue: XelloGuideButtonAction) {
    switch bridgeValue {
    case XELLO_GUIDE_BUTTON_ACTION_SYSTEM_DEFAULT:
      self = .systemDefault
    case XELLO_GUIDE_BUTTON_ACTION_DEFER_TO_APP:
      self = .deferToApp
    case XELLO_GUIDE_BUTTON_ACTION_DISABLED:
      self = .disabled
    default:
      self = .unknown
    }
  }

  var displayLabel: String {
    switch self {
    case .deferToApp:
      return "Defer to App"
    case .systemDefault:
      return "System Default"
    case .disabled:
      return "Disabled"
    case .unknown:
      return "Unavailable / No Controller"
    }
  }

  var guidanceText: String {
    switch self {
    case .deferToApp:
      return "Pressing the Xbox Guide button summons Xello's Quick Pause overlay directly."
    case .systemDefault:
      return
        "macOS currently intercepts the Guide button. "
        + "Open Controller Settings and choose Defer to App."
    case .disabled:
      return "System Guide actions are disabled; Xello receives Guide button presses directly."
    case .unknown:
      return "Connect a game controller to customize Guide button routing in System Settings."
    }
  }
}

nonisolated enum ControllerKind: UInt8, Equatable, Sendable {
  case unknown = 0
  case xbox = 1
  case dualSense = 2
  case dualShock4 = 3
  case switchPro = 4
  case mfi = 5
  case keyboard = 6

  var displayName: String {
    switch self {
    case .xbox:
      return "Xbox Wireless"
    case .dualSense:
      return "DualSense"
    case .dualShock4:
      return "DualShock 4"
    case .switchPro:
      return "Switch Pro"
    case .mfi:
      return "MFi Controller"
    case .keyboard:
      return "Keyboard Fallback"
    case .unknown:
      return "Unassigned"
    }
  }

  var symbolName: String {
    switch self {
    case .keyboard:
      return "keyboard"
    case .unknown:
      return "gamecontroller"
    default:
      return "gamecontroller.fill"
    }
  }
}

nonisolated enum ControllerBatteryState: UInt8, Equatable, Sendable {
  case unknown = 0
  case discharging = 1
  case charging = 2
  case full = 3

  var label: String {
    switch self {
    case .unknown:
      return "Wired / Unknown"
    case .discharging:
      return "Battery"
    case .charging:
      return "Charging"
    case .full:
      return "Full"
    }
  }
}

nonisolated struct ControllerSlotInfo: Equatable, Sendable {
  let userIndex: UInt32
  let connected: Bool
  let kind: ControllerKind
  let vendorName: String
  let productCategory: String
  let hasHaptics: Bool
  let hasDualHandleHaptics: Bool
  let hasImpulseTriggers: Bool
  let hasAdaptiveTriggers: Bool
  let hasHomeButton: Bool
  let hasElitePaddles: Bool
  let batteryLevel: Float
  let batteryState: ControllerBatteryState

  static func empty(slot: UInt32) -> Self {
    Self(
      userIndex: slot,
      connected: false,
      kind: .unknown,
      vendorName: "",
      productCategory: "",
      hasHaptics: false,
      hasDualHandleHaptics: false,
      hasImpulseTriggers: false,
      hasAdaptiveTriggers: false,
      hasHomeButton: false,
      hasElitePaddles: false,
      batteryLevel: -1.0,
      batteryState: .unknown
    )
  }

  var batteryPercentageText: String? {
    guard batteryLevel >= 0.0 else { return nil }
    let pct = Int((min(max(batteryLevel, 0.0), 1.0) * 100.0).rounded())
    return "\(pct)%"
  }

  var displayTitle: String {
    if !connected {
      return "Not Connected"
    }
    if !vendorName.isEmpty {
      return vendorName
    }
    return kind.displayName
  }

  var accessibilitySummary: String {
    guard connected else { return "Disconnected" }
    var parts = [displayTitle]
    if let battery = batteryPercentageText {
      parts.append("\(battery) battery")
    }
    return parts.joined(separator: ", ")
  }
}

nonisolated struct GamePackageMetadata: Equatable, Sendable {
  let titleID: UInt32
  let mediaID: UInt32
  let pdataFunctionCount: UInt32
  let discNumber: UInt32
  let fileSizeBytes: UInt64
  let valid: Bool
  let hasProfile: Bool
  let packageFormat: String
  let titleName: String
  let engineFamily: String
  let defaultEdramMode: String

  var titleIDHex: String {
    String(format: "%08X", titleID)
  }

  var mediaIDHex: String {
    String(format: "%08X", mediaID)
  }
}

nonisolated struct RuntimeTelemetrySnapshot: Equatable, Sendable {
  var state: SessionState = .idle
  var activeTitleID: UInt32 = 0
  var activeMediaID: UInt32 = 0
  var activeThreads: UInt32 = 0
  var fps: Double = 0.0
  var frameTimeMs: Double = 0.0
  var compiledFunctions: UInt64 = 0
  var hleCallsTotal: UInt64 = 0
  var gpuDraws: UInt64 = 0
  var tierAPasses: UInt64 = 0
  var tierBPasses: UInt64 = 0
  var memexportDraws: UInt64 = 0
  var residentMemoryBytes: UInt64 = 0
  var frameCount: UInt64 = 0
  var activeTitleName: String = ""
  var lastError: String = ""

  var activeTitleIDHex: String {
    String(format: "%08X", activeTitleID)
  }

  var residentMemoryGiB: Double {
    Double(residentMemoryBytes) / 1_073_741_824.0
  }

  var activeEdramTierSummary: String {
    if tierBPasses > 0 {
      return "Tier-B"
    }
    return "Tier-A"
  }
}

nonisolated struct PerformanceTelemetrySnapshot: Equatable, Sendable {
  var aotWarmLoadMs: Double = 0.0
  var shaderArchiveLoadMs: Double = 0.0
  var metalfxLastSpatialGpuMs: Double = 0.0
  var metalfxLastTemporalGpuMs: Double = 0.0
  var metalfxLastInterpolationGpuMs: Double = 0.0
  var metalfxLastOpticalFlowGpuMs: Double = 0.0
  var displayLinkFrameIntervalMs: Double = 0.0
  var aotWarmLoadedFunctions: UInt64 = 0
  var aotActiveFunctions: UInt64 = 0
  var aotBackgroundCompiledFunctions: UInt64 = 0
  var aotWarmBootWxToggles: UInt64 = 0
  var aotGameplayWxToggles: UInt64 = 0
  var aotSmcInvalidations: UInt64 = 0
  var shaderArchiveLookupCompiles: UInt64 = 0
  var shaderArchiveFlushCount: UInt64 = 0
  var shaderArchiveBytesOnDisk: UInt64 = 0
  var shaderArchiveCorruptRecoveries: UInt64 = 0
  var metalfxSpatialPasses: UInt64 = 0
  var metalfxTemporalPasses: UInt64 = 0
  var metalfxInterpolationPasses: UInt64 = 0
  var metalfxOpticalFlowPasses: UInt64 = 0
  var displayLinkCallbacks: UInt64 = 0
  var displayLinkFramesPresented: UInt64 = 0
  var targetFps: UInt32 = 120
  var maxEdrHeadroom: Float = 1.0
  var aotEnabled: Bool = true
  var aotWarmCacheLoaded: Bool = false
  var shaderArchiveEnabled: Bool = true
  var shaderArchiveLoaded: Bool = false
  var upscalerMode: UpscalerMode = .spatial
  var frameInterpolationEnabled: Bool = false
  var hdrEdrEnabled: Bool = true
  var hdrEdrActive: Bool = false
  var supportsNeuralAccelerators: Bool = false
  var layerAttached: Bool = false
  var neuralOpticalFlowEnabled: Bool = false
  var neuralOpticalFlowActive: Bool = false
}

nonisolated struct AudioTelemetrySnapshot: Equatable, Sendable {
  var latencyMs: Double = 0.0
  var resampleRatio: Double = 1.0
  var underruns: UInt64 = 0
  var overruns: UInt64 = 0
  var framesRendered: UInt64 = 0
  var framesSubmitted: UInt64 = 0
  var xmaPacketsDecoded: UInt64 = 0
  var xmaFramesDecoded: UInt64 = 0
  var xmaContextsActive: UInt32 = 0
  var xmaMutedContexts: UInt32 = 0
  var hardwareBufferFrames: UInt32 = 0
  var queuedFrames: UInt32 = 0
  var workgroupJoined: Bool = false
  var workIntervalActive: Bool = false
  var headlessFallback: Bool = false
  var muted: Bool = false
  var forceStereo: Bool = false
}

nonisolated struct InputTelemetrySnapshot: Equatable, Sendable {
  var pollAvgUs: Double = 0.0
  var pollMaxUs: Double = 0.0
  var totalPolls: UInt64 = 0
  var lastEventToPollLatencyNs: UInt64 = 0
  var connectedControllers: UInt32 = 0
  var guideButtonAction: GuideButtonActionState = .unknown
  var keyboardFallbackEnabled: Bool = true
  var rumbleEnabled: Bool = true
}

nonisolated struct FrameTimingSummary: Equatable, Sendable {
  var sampleCount: Int = 0
  var latestMs: Double = 0.0
  var averageMs: Double = 0.0
  var p99Ms: Double = 0.0
}
