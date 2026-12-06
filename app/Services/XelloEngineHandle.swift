// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation
import QuartzCore
import XelloBridge

/// Non-copyable Swift 6.4.2 RAII owner of `XelloEngine*` wrapping all Phase 0-9 C99 bridge APIs.
nonisolated struct XelloEngineHandle: ~Copyable {
  private let rawPointer: OpaquePointer

  init?() {
    guard let pointer = xello_engine_create() else {
      return nil
    }
    rawPointer = pointer
  }

  deinit {
    _ = xello_engine_set_guide_button_callback(rawPointer, nil, nil)
    _ = xello_engine_set_state_change_callback(rawPointer, nil, nil)
    xello_engine_destroy(rawPointer)
  }

  // MARK: - Static Inspection & Profile TOML APIs

  static func inspectGamePackage(path: String, profilesDir: String?) -> GamePackageMetadata? {
    inspectGamePackage(path: path, userProfilesDir: profilesDir, bundledProfilesDir: nil)
  }

  static func inspectGamePackage(
    path: String,
    userProfilesDir: String?,
    bundledProfilesDir: String?
  ) -> GamePackageMetadata? {
    var raw = XelloGameMetadata()
    let status: Int32 = path.withCString { pathPtr in
      Self.withOptionalCString(userProfilesDir) { userPtr in
        Self.withOptionalCString(bundledProfilesDir) { bundledPtr in
          xello_inspect_game_package_with_fallback(pathPtr, userPtr, bundledPtr, &raw)
        }
      }
    }
    guard status == 0, raw.valid != 0 else {
      return nil
    }

    return GamePackageMetadata(
      titleID: raw.title_id,
      mediaID: raw.media_id,
      pdataFunctionCount: raw.pdata_function_count,
      discNumber: raw.disc_number,
      fileSizeBytes: raw.file_size_bytes,
      valid: raw.valid != 0,
      hasProfile: raw.has_profile != 0,
      packageFormat: Self.extractCString(from: raw.package_format),
      titleName: Self.extractCString(from: raw.title_name),
      engineFamily: Self.extractCString(from: raw.engine_family),
      defaultEdramMode: Self.extractCString(from: raw.default_edram_mode)
    )
  }

  static func readProfileToml(profilesDir: String, titleID: UInt32) -> String? {
    guard !profilesDir.isEmpty, titleID != 0 else { return nil }
    var buffer = [CChar](repeating: 0, count: 65_536)
    let status = profilesDir.withCString { dirPtr in
      buffer.withUnsafeMutableBufferPointer { bufPtr -> Int32 in
        guard let base = bufPtr.baseAddress else { return -1 }
        return xello_engine_read_profile_toml(dirPtr, titleID, base, UInt32(bufPtr.count))
      }
    }
    guard status == 0 else { return nil }
    return buffer.withUnsafeBufferPointer { ptr in
      guard let base = ptr.baseAddress else { return nil }
      return String(cString: base)
    }
  }

  static func writeProfileToml(profilesDir: String, titleID: UInt32, toml: String) -> Bool {
    guard !profilesDir.isEmpty, titleID != 0 else { return false }
    let status = profilesDir.withCString { dirPtr in
      toml.withCString { tomlPtr in
        xello_engine_write_profile_toml(dirPtr, titleID, tomlPtr)
      }
    }
    return status == 0
  }

  // MARK: - Session Lifecycle

  func launchTitleAsync(path: String, profilesDir: String?, patchesDir: String?) -> Bool {
    let status: Int32 = path.withCString { pathPtr in
      Self.withOptionalCString(profilesDir) { profPtr in
        Self.withOptionalCString(patchesDir) { patchPtr in
          xello_engine_launch_title_async(rawPointer, pathPtr, profPtr, patchPtr)
        }
      }
    }
    return status == 0
  }

  @discardableResult
  func pause() -> Bool {
    xello_engine_pause(rawPointer) == 0
  }

  @discardableResult
  func resume() -> Bool {
    xello_engine_resume(rawPointer) == 0
  }

  @discardableResult
  func reset() -> Bool {
    xello_engine_reset(rawPointer) == 0
  }

  @discardableResult
  func stop() -> Bool {
    xello_engine_stop(rawPointer) == 0
  }

  var sessionState: SessionState {
    SessionState(rawState: xello_engine_get_session_state(rawPointer))
  }

  // MARK: - Telemetry & Zero-Allocation InlineArray / Span Readers

  func runtimeSnapshot() -> RuntimeTelemetrySnapshot? {
    var raw = XelloRuntimeSnapshot()
    guard xello_engine_get_runtime_snapshot(rawPointer, &raw) == 0 else {
      return nil
    }
    return RuntimeTelemetrySnapshot(
      state: SessionState(rawState: raw.state),
      activeTitleID: raw.active_title_id,
      activeMediaID: raw.active_media_id,
      activeThreads: raw.active_threads,
      fps: raw.fps,
      frameTimeMs: raw.frame_time_ms,
      compiledFunctions: raw.compiled_functions,
      hleCallsTotal: raw.hle_calls_total,
      gpuDraws: raw.gpu_draws,
      tierAPasses: raw.tier_a_passes,
      tierBPasses: raw.tier_b_passes,
      memexportDraws: raw.memexport_draws,
      residentMemoryBytes: raw.resident_memory_bytes,
      frameCount: raw.frame_count,
      activeTitleName: Self.extractCString(from: raw.active_title_name),
      lastError: Self.extractCString(from: raw.last_error)
    )
  }

  func performanceTelemetry() -> PerformanceTelemetrySnapshot? {
    var raw = XelloPerformanceTelemetry()
    guard xello_engine_get_performance_telemetry(rawPointer, &raw) == 0 else {
      return nil
    }
    return PerformanceTelemetrySnapshot(
      aotWarmLoadMs: raw.aot_warm_load_ms,
      shaderArchiveLoadMs: raw.shader_archive_load_ms,
      metalfxLastSpatialGpuMs: raw.metalfx_last_spatial_gpu_ms,
      metalfxLastTemporalGpuMs: raw.metalfx_last_temporal_gpu_ms,
      metalfxLastInterpolationGpuMs: raw.metalfx_last_interpolation_gpu_ms,
      metalfxLastOpticalFlowGpuMs: raw.metalfx_last_optical_flow_gpu_ms,
      displayLinkFrameIntervalMs: raw.display_link_frame_interval_ms,
      aotWarmLoadedFunctions: raw.aot_warm_loaded_functions,
      aotActiveFunctions: raw.aot_active_functions,
      aotBackgroundCompiledFunctions: raw.aot_background_compiled_functions,
      aotWarmBootWxToggles: raw.aot_warm_boot_wx_toggles,
      aotGameplayWxToggles: raw.aot_gameplay_wx_toggles,
      aotSmcInvalidations: raw.aot_smc_invalidations,
      shaderArchiveLookupCompiles: raw.shader_archive_lookup_compiles,
      shaderArchiveFlushCount: raw.shader_archive_flush_count,
      shaderArchiveBytesOnDisk: raw.shader_archive_bytes_on_disk,
      shaderArchiveCorruptRecoveries: raw.shader_archive_corrupt_recoveries,
      metalfxSpatialPasses: raw.metalfx_spatial_passes,
      metalfxTemporalPasses: raw.metalfx_temporal_passes,
      metalfxInterpolationPasses: raw.metalfx_interpolation_passes,
      metalfxOpticalFlowPasses: raw.metalfx_optical_flow_passes,
      displayLinkCallbacks: raw.display_link_callbacks,
      displayLinkFramesPresented: raw.display_link_frames_presented,
      targetFps: raw.target_fps,
      maxEdrHeadroom: raw.max_edr_headroom,
      aotEnabled: raw.aot_enabled != 0,
      aotWarmCacheLoaded: raw.aot_warm_cache_loaded != 0,
      shaderArchiveEnabled: raw.shader_archive_enabled != 0,
      shaderArchiveLoaded: raw.shader_archive_loaded != 0,
      upscalerMode: UpscalerMode(rawBridgeByte: raw.upscaler_mode),
      frameInterpolationEnabled: raw.frame_interpolation_enabled != 0,
      hdrEdrEnabled: raw.hdr_edr_enabled != 0,
      hdrEdrActive: raw.hdr_edr_active != 0,
      supportsNeuralAccelerators: raw.supports_neural_accelerators != 0,
      layerAttached: raw.layer_attached != 0,
      neuralOpticalFlowEnabled: raw.neural_optical_flow_enabled != 0,
      neuralOpticalFlowActive: raw.neural_optical_flow_active != 0
    )
  }

  func audioTelemetry() -> AudioTelemetrySnapshot? {
    var raw = XelloAudioTelemetry()
    guard xello_engine_get_audio_telemetry(rawPointer, &raw) == 0 else {
      return nil
    }
    return AudioTelemetrySnapshot(
      latencyMs: raw.latency_ms,
      resampleRatio: raw.resample_ratio,
      underruns: raw.underruns,
      overruns: raw.overruns,
      framesRendered: raw.frames_rendered,
      framesSubmitted: raw.frames_submitted,
      xmaPacketsDecoded: raw.xma_packets_decoded,
      xmaFramesDecoded: raw.xma_frames_decoded,
      xmaContextsActive: raw.xma_contexts_active,
      xmaMutedContexts: raw.xma_muted_contexts,
      hardwareBufferFrames: raw.hardware_buffer_frames,
      queuedFrames: raw.queued_frames,
      workgroupJoined: raw.workgroup_joined != 0,
      workIntervalActive: raw.work_interval_active != 0,
      headlessFallback: raw.headless_fallback != 0,
      muted: raw.muted != 0,
      forceStereo: raw.force_stereo != 0
    )
  }

  func inputTelemetry() -> InputTelemetrySnapshot? {
    var raw = XelloInputTelemetry()
    guard xello_engine_get_input_telemetry(rawPointer, &raw) == 0 else {
      return nil
    }
    let guideAction = XelloGuideButtonAction(rawValue: raw.guide_button_action)
    return InputTelemetrySnapshot(
      pollAvgUs: raw.poll_avg_us,
      pollMaxUs: raw.poll_max_us,
      totalPolls: raw.total_polls,
      lastEventToPollLatencyNs: raw.last_event_to_poll_latency_ns,
      connectedControllers: raw.connected_controllers,
      guideButtonAction: GuideButtonActionState(bridgeValue: guideAction),
      keyboardFallbackEnabled: raw.keyboard_fallback_enabled != 0,
      rumbleEnabled: raw.rumble_enabled != 0
    )
  }

  func controllerInfo(slot: UInt32) -> ControllerSlotInfo {
    var raw = XelloControllerInfo()
    guard xello_engine_get_controller_info(rawPointer, slot, &raw) == 0 else {
      return ControllerSlotInfo.empty(slot: slot)
    }
    return ControllerSlotInfo(
      userIndex: raw.user_index,
      connected: raw.connected != 0,
      kind: ControllerKind(rawValue: raw.controller_kind) ?? .unknown,
      vendorName: Self.extractCString(from: raw.vendor_name),
      productCategory: Self.extractCString(from: raw.product_category),
      hasHaptics: raw.has_haptics != 0,
      hasDualHandleHaptics: raw.has_dual_handle_haptics != 0,
      hasImpulseTriggers: raw.has_impulse_triggers != 0,
      hasAdaptiveTriggers: raw.has_adaptive_triggers != 0,
      hasHomeButton: raw.has_home_button != 0,
      hasElitePaddles: raw.has_elite_paddles != 0,
      batteryLevel: raw.battery_level,
      batteryState: ControllerBatteryState(rawValue: raw.battery_state) ?? .unknown
    )
  }

  /// Zero-allocation fixed 4-player Xbox 360 controller grid snapshot via Swift 6.4.2 InlineArray.
  func allControllerSlots() -> InlineArray<4, ControllerSlotInfo> {
    var slots: InlineArray<4, ControllerSlotInfo> = [
      ControllerSlotInfo.empty(slot: 0),
      ControllerSlotInfo.empty(slot: 1),
      ControllerSlotInfo.empty(slot: 2),
      ControllerSlotInfo.empty(slot: 3),
    ]
    for idx in slots.indices {
      slots[idx] = controllerInfo(slot: UInt32(idx))
    }
    return slots
  }

  /// Zero-allocation 120-frame timing ring copy via Swift 6.4.2 InlineArray + MutableSpan.
  func copyFrameTimes(into ring: inout InlineArray<120, Double>) -> Int {
    var written: UInt32 = 0
    var mutableSpan: MutableSpan<Double> = ring.mutableSpan
    let status: Int32 = mutableSpan.withUnsafeMutableBufferPointer { buffer in
      guard let baseAddress = buffer.baseAddress else { return -1 }
      return xello_engine_copy_frame_times(rawPointer, baseAddress, UInt32(buffer.count), &written)
    }
    guard status == 0 else { return 0 }
    return min(Int(written), ring.count)
  }

  /// Computes frame-time summary directly over a non-escapable Span<Double> with zero-heap stack sort.
  static func summarizeFrameTimes(
    from ring: borrowing InlineArray<120, Double>,
    validCount: Int
  ) -> FrameTimingSummary {
    let clamped = min(max(validCount, 0), ring.count)
    guard clamped > 0 else {
      return FrameTimingSummary()
    }
    let roSpan: Span<Double> = ring.span
    var sum = 0.0
    var sorted: InlineArray<120, Double> = InlineArray(repeating: 0.0)
    for idx in 0..<clamped {
      let sample = roSpan[idx]
      sum += sample
      var pos = idx
      while pos > 0 && sorted[pos - 1] > sample {
        sorted[pos] = sorted[pos - 1]
        pos -= 1
      }
      sorted[pos] = sample
    }
    let p99Index = min(clamped - 1, max(0, Int(ceil(0.99 * Double(clamped))) - 1))
    return FrameTimingSummary(
      sampleCount: clamped,
      latestMs: roSpan[clamped - 1],
      averageMs: sum / Double(clamped),
      p99Ms: sorted[p99Index]
    )
  }

  // MARK: - Graphics, Audio, Input, Layer & Cache Controls

  var edramMode: EdramMode {
    EdramMode(bridgeValue: xello_engine_get_edram_mode(rawPointer))
  }

  @discardableResult
  func setEdramMode(_ mode: EdramMode, isRuntimeOverride: Bool = false) -> Bool {
    xello_engine_set_edram_mode_with_source(
      rawPointer,
      mode.bridgeValue,
      Self.cvarSource(isRuntimeOverride)
    ) == 0
  }

  func queryGuideButtonAction() -> GuideButtonActionState {
    GuideButtonActionState(bridgeValue: xello_engine_query_guide_button_action(rawPointer))
  }

  func openGuideButtonSettings() -> Result<Void, EngineBridgeError> {
    var errorBuffer = [CChar](repeating: 0, count: 256)
    let status = errorBuffer.withUnsafeMutableBufferPointer { bufPtr -> Int32 in
      guard let base = bufPtr.baseAddress else { return -1 }
      return xello_engine_open_guide_button_settings(rawPointer, base, UInt32(bufPtr.count))
    }
    if status == 0 {
      return .success(())
    }
    let decoded = errorBuffer.withUnsafeBufferPointer { ptr -> String in
      guard let base = ptr.baseAddress else { return "" }
      return String(cString: base)
    }
    let message = decoded.isEmpty ? "Unable to open Controller Settings." : decoded
    return .failure(.bridgeCallFailed(operation: "Open Controller Settings", message: message))
  }

  @discardableResult
  func setKeyboardKey(macKeyCode: UInt16, pressed: Bool) -> Bool {
    xello_engine_set_keyboard_key(rawPointer, macKeyCode, pressed ? 1 : 0) == 0
  }

  @discardableResult
  func resetKeyboardState() -> Bool {
    xello_engine_reset_keyboard_state(rawPointer) == 0
  }

  @discardableResult
  func attachMetalLayer(_ layer: CAMetalLayer) -> Bool {
    let rawLayer = Unmanaged.passUnretained(layer).toOpaque()
    return xello_engine_attach_metal_layer(rawPointer, rawLayer) == 0
  }

  @discardableResult
  func detachMetalLayer() -> Bool {
    xello_engine_detach_metal_layer(rawPointer) == 0
  }

  @discardableResult
  func reconfigureMetalLayer(maxEdrHeadroom: Float) -> Bool {
    xello_engine_reconfigure_metal_layer(rawPointer, maxEdrHeadroom) == 0
  }

  @discardableResult
  func clearCaches(aot: Bool, shaders: Bool) -> Bool {
    xello_engine_clear_caches(rawPointer, aot ? 1 : 0, shaders ? 1 : 0) == 0
  }

  // MARK: - @c Callback Registration

  @discardableResult
  func registerCallbacks(bridge: EngineCallbackBridge) -> Bool {
    let rawContext = Unmanaged.passUnretained(bridge).toOpaque()
    let guideOK =
      xello_engine_set_guide_button_callback(rawPointer, xelloBridgeGuideButtonTrampoline, rawContext) == 0
    let stateOK =
      xello_engine_set_state_change_callback(rawPointer, xelloBridgeStateChangeTrampoline, rawContext) == 0
    return guideOK && stateOK
  }

  func clearCallbacks() {
    _ = xello_engine_set_guide_button_callback(rawPointer, nil, nil)
    _ = xello_engine_set_state_change_callback(rawPointer, nil, nil)
  }

  // MARK: - Helpers

  static func extractCString<T>(from tuple: T) -> String {
    withUnsafeBytes(of: tuple) { buffer in
      if buffer.contains(0), let base = buffer.baseAddress {
        return String(cString: base.assumingMemoryBound(to: CChar.self))
      }
      var terminated = Array(buffer)
      terminated.append(0)
      return terminated.withUnsafeBufferPointer { ptr in
        guard let base = ptr.baseAddress else { return "" }
        return String(cString: base)
      }
    }
  }

  static func withOptionalCString<Result>(
    _ string: String?,
    body: (UnsafePointer<CChar>?) -> Result
  ) -> Result {
    guard let string, !string.isEmpty else {
      return body(nil)
    }
    return string.withCString { body($0) }
  }

  @discardableResult
  func setUserProfilesDir(_ dir: String?) -> Bool {
    Self.withOptionalCString(dir) { xello_engine_set_user_profiles_dir(rawPointer, $0) == 0 }
  }

  @discardableResult
  func setPatchOverridesDir(_ dir: String?) -> Bool {
    Self.withOptionalCString(dir) { xello_engine_set_patch_overrides_dir(rawPointer, $0) == 0 }
  }

  func withRawPointer<R>(_ body: (OpaquePointer) -> R) -> R {
    body(rawPointer)
  }

  static func cvarSource(_ isRuntimeOverride: Bool) -> XelloCVarSource {
    isRuntimeOverride ? XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE : XELLO_CVAR_SOURCE_GLOBAL_CONFIG
  }
}
