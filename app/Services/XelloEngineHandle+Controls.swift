// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation
import XelloBridge

/// Extended C99 bridge controls on `XelloEngineHandle` (executables, CVar setters, disc swap,
/// System Link telemetry, neural optical flow, and controller rumble test).
nonisolated extension XelloEngineHandle {
  static func inspectPackageExecutables(
    at containerPath: String,
    maxEntries: Int = 32
  ) -> [PackageExecutableEntry] {
    guard !containerPath.isEmpty, maxEntries > 0 else { return [] }
    var rawEntries = [XelloExecutableEntry](
      repeating: XelloExecutableEntry(),
      count: maxEntries
    )
    var count: UInt32 = 0
    let status: Int32 = containerPath.withCString { pathPtr in
      rawEntries.withUnsafeMutableBufferPointer { bufPtr in
        guard let base = bufPtr.baseAddress else { return -1 }
        return xello_inspect_package_executables(pathPtr, base, UInt32(bufPtr.count), &count)
      }
    }
    guard status == 0, count > 0 else { return [] }
    let validCount = min(Int(count), rawEntries.count)
    return (0..<validCount).map { idx in
      let entry = rawEntries[idx]
      let relPath = Self.extractCString(from: entry.relative_path)
      return PackageExecutableEntry(
        relativePath: relPath,
        titleID: entry.title_id,
        isDefault: entry.is_default != 0
      )
    }
  }

  func launchExecutableAsync(
    containerPath: String,
    xexRelativePath: String?,
    profilesDir: String?,
    patchesDir: String?
  ) -> Bool {
    withRawPointer { rawPtr in
      let status: Int32 = containerPath.withCString { pathPtr in
        Self.withOptionalCString(xexRelativePath) { xexPtr in
          Self.withOptionalCString(profilesDir) { profPtr in
            Self.withOptionalCString(patchesDir) { patchPtr in
              xello_engine_launch_executable_async(rawPtr, pathPtr, xexPtr, profPtr, patchPtr)
            }
          }
        }
      }
      return status == 0
    }
  }

  @discardableResult
  func setUpscalerMode(_ mode: UpscalerMode, isRuntimeOverride: Bool = false) -> Bool {
    withRawPointer {
      xello_engine_set_upscaler_mode_with_source(
        $0,
        mode.bridgeValue,
        Self.cvarSource(isRuntimeOverride)
      ) == 0
    }
  }

  @discardableResult
  func setFrameInterpolation(_ enabled: Bool, isRuntimeOverride: Bool = false) -> Bool {
    withRawPointer {
      xello_engine_set_frame_interpolation_with_source(
        $0,
        enabled ? 1 : 0,
        Self.cvarSource(isRuntimeOverride)
      ) == 0
    }
  }

  var neuralOpticalFlowEnabled: Bool {
    withRawPointer { xello_engine_get_neural_optical_flow($0) != 0 }
  }

  @discardableResult
  func setNeuralOpticalFlow(_ enabled: Bool, isRuntimeOverride: Bool = false) -> Bool {
    withRawPointer {
      xello_engine_set_neural_optical_flow_with_source(
        $0,
        enabled ? 1 : 0,
        Self.cvarSource(isRuntimeOverride)
      ) == 0
    }
  }

  @discardableResult
  func setHdrEdr(_ enabled: Bool, isRuntimeOverride: Bool = false) -> Bool {
    withRawPointer {
      xello_engine_set_hdr_edr_with_source(
        $0,
        enabled ? 1 : 0,
        Self.cvarSource(isRuntimeOverride)
      ) == 0
    }
  }

  @discardableResult
  func setTargetFps(_ fps: UInt32, isRuntimeOverride: Bool = false) -> Bool {
    withRawPointer {
      xello_engine_set_target_fps_with_source($0, fps, Self.cvarSource(isRuntimeOverride)) == 0
    }
  }

  @discardableResult
  func setAudioMuted(_ muted: Bool, isRuntimeOverride: Bool = false) -> Bool {
    withRawPointer {
      xello_engine_set_audio_muted_with_source(
        $0,
        muted ? 1 : 0,
        Self.cvarSource(isRuntimeOverride)
      ) == 0
    }
  }

  @discardableResult
  func setAudioForceStereo(_ forceStereo: Bool, isRuntimeOverride: Bool = false) -> Bool {
    withRawPointer {
      xello_engine_set_audio_force_stereo_with_source(
        $0,
        forceStereo ? 1 : 0,
        Self.cvarSource(isRuntimeOverride)
      ) == 0
    }
  }

  var readbackMode: ReadbackMode {
    withRawPointer { ReadbackMode(bridgeValue: xello_engine_get_readback_mode($0)) }
  }

  var licenseMask: UInt32 {
    withRawPointer { xello_engine_get_license_mask($0) }
  }

  var rumbleEnabled: Bool {
    withRawPointer { xello_engine_get_rumble_enabled($0) != 0 }
  }

  var leftDeadzone: UInt32 {
    withRawPointer { xello_engine_get_left_deadzone($0) }
  }

  var rightDeadzone: UInt32 {
    withRawPointer { xello_engine_get_right_deadzone($0) }
  }

  var triggerThreshold: UInt32 {
    withRawPointer { xello_engine_get_trigger_threshold($0) }
  }

  var aotCacheEnabled: Bool {
    withRawPointer { xello_engine_get_aot_cache_enabled($0) != 0 }
  }

  var shaderCacheEnabled: Bool {
    withRawPointer { xello_engine_get_shader_cache_enabled($0) != 0 }
  }

  var networkMode: NetworkModeOption {
    withRawPointer { NetworkModeOption(bridgeValue: xello_engine_get_network_mode($0)) }
  }

  var resolutionScale: ResolutionScaleOption {
    let rawScale = withRawPointer { Int(xello_engine_get_resolution_scale($0)) }
    return ResolutionScaleOption(rawValue: rawScale) ?? .scale1x
  }

  func networkTelemetry() -> NetworkTelemetrySnapshot? {
    var raw = XelloNetworkTelemetry()
    let status = withRawPointer { xello_engine_get_network_telemetry($0, &raw) }
    guard status == 0 else { return nil }
    return NetworkTelemetrySnapshot(
      mode: NetworkModeOption(bridgeValue: raw.mode),
      initialized: raw.initialized != 0,
      bonjourActive: raw.bonjour_active != 0,
      systemLinkPort: raw.system_link_port,
      localVirtualIPv4: raw.local_virtual_ipv4,
      discoveredPeerCount: raw.discovered_peer_count,
      activeSocketCount: raw.active_socket_count,
      localIPv4Text: Self.extractCString(from: raw.local_ipv4_text),
      serviceType: Self.extractCString(from: raw.service_type)
    )
  }

  @discardableResult
  func testControllerRumble(userIndex: UInt32) -> Bool {
    withRawPointer { xello_engine_test_controller_rumble($0, userIndex) == 0 }
  }

  @discardableResult
  func setReadbackMode(_ mode: ReadbackMode, isRuntimeOverride: Bool = false) -> Bool {
    withRawPointer {
      xello_engine_set_readback_mode_with_source(
        $0,
        mode.bridgeValue,
        Self.cvarSource(isRuntimeOverride)
      ) == 0
    }
  }

  @discardableResult
  func setLicenseMask(_ mask: UInt32, isRuntimeOverride: Bool = false) -> Bool {
    withRawPointer {
      xello_engine_set_license_mask_with_source($0, mask, Self.cvarSource(isRuntimeOverride)) == 0
    }
  }

  @discardableResult
  func setResolutionScale(_ scale: ResolutionScaleOption, isRuntimeOverride: Bool = false) -> Bool {
    withRawPointer {
      xello_engine_set_resolution_scale_with_source(
        $0,
        UInt32(scale.rawValue),
        Self.cvarSource(isRuntimeOverride)
      ) == 0
    }
  }

  @discardableResult
  func setRumbleEnabled(_ enabled: Bool, isRuntimeOverride: Bool = false) -> Bool {
    withRawPointer {
      xello_engine_set_rumble_enabled_with_source(
        $0,
        enabled ? 1 : 0,
        Self.cvarSource(isRuntimeOverride)
      ) == 0
    }
  }

  @discardableResult
  func setLeftDeadzone(_ deadzone: UInt32, isRuntimeOverride: Bool = false) -> Bool {
    withRawPointer {
      xello_engine_set_left_deadzone_with_source(
        $0,
        deadzone,
        Self.cvarSource(isRuntimeOverride)
      ) == 0
    }
  }

  @discardableResult
  func setRightDeadzone(_ deadzone: UInt32, isRuntimeOverride: Bool = false) -> Bool {
    withRawPointer {
      xello_engine_set_right_deadzone_with_source(
        $0,
        deadzone,
        Self.cvarSource(isRuntimeOverride)
      ) == 0
    }
  }

  @discardableResult
  func setTriggerThreshold(_ threshold: UInt32, isRuntimeOverride: Bool = false) -> Bool {
    withRawPointer {
      xello_engine_set_trigger_threshold_with_source(
        $0,
        threshold,
        Self.cvarSource(isRuntimeOverride)
      ) == 0
    }
  }

  @discardableResult
  func setAotCacheEnabled(_ enabled: Bool, isRuntimeOverride: Bool = false) -> Bool {
    withRawPointer {
      xello_engine_set_aot_cache_enabled_with_source(
        $0,
        enabled ? 1 : 0,
        Self.cvarSource(isRuntimeOverride)
      ) == 0
    }
  }

  @discardableResult
  func setShaderCacheEnabled(_ enabled: Bool, isRuntimeOverride: Bool = false) -> Bool {
    withRawPointer {
      xello_engine_set_shader_cache_enabled_with_source(
        $0,
        enabled ? 1 : 0,
        Self.cvarSource(isRuntimeOverride)
      ) == 0
    }
  }

  @discardableResult
  func setNetworkMode(_ mode: NetworkModeOption, isRuntimeOverride: Bool = false) -> Bool {
    withRawPointer {
      xello_engine_set_network_mode_with_source(
        $0,
        mode.bridgeValue,
        Self.cvarSource(isRuntimeOverride)
      ) == 0
    }
  }

  @discardableResult
  func setVirtualGamepad(userIndex: UInt32, gamepad: XelloVirtualGamepad) -> Bool {
    var localPad = gamepad
    return withRawPointer { xello_engine_set_virtual_gamepad($0, userIndex, &localPad) == 0 }
  }

  @discardableResult
  func clearVirtualGamepad(userIndex: UInt32) -> Bool {
    withRawPointer { xello_engine_clear_virtual_gamepad($0, userIndex) == 0 }
  }

  @discardableResult
  func captureFramePng(to path: String) -> Bool {
    guard !path.isEmpty else { return false }
    return withRawPointer { rawPtr in
      path.withCString { xello_engine_capture_frame_png(rawPtr, $0) == 0 }
    }
  }

  var discSwapGeneration: UInt64 {
    withRawPointer { xello_engine_get_disc_swap_generation($0) }
  }

  func swapDisc(path: String) throws {
    guard !path.isEmpty else {
      throw EngineBridgeError.bridgeCallFailed(
        operation: "Swap Disc",
        message: "Replacement disc path must not be empty."
      )
    }
    let status = withRawPointer { rawPtr in
      path.withCString { xello_engine_swap_disc(rawPtr, $0) }
    }
    guard status == 0 else {
      let detail = runtimeSnapshot()?.lastError ?? ""
      let message = detail.isEmpty ? "Unable to mount replacement disc at '\(path)'." : detail
      throw EngineBridgeError.bridgeCallFailed(operation: "Swap Disc", message: message)
    }
  }

  @discardableResult
  func requestGpuTrace(to path: String) -> Bool {
    guard !path.isEmpty else { return false }
    return withRawPointer { rawPtr in
      path.withCString { xello_engine_request_gpu_trace(rawPtr, $0) == 0 }
    }
  }
}
