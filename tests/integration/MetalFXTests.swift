// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import CoreGraphics
import Foundation
import Metal
import MetalFX
import QuartzCore
import XCTest
import XelloBridge
import simd

@testable import XelloApp

nonisolated private struct PresentBlitParamsSwift {
  var outputMode: UInt32 = 3
  var flags: UInt32 = 1
  var exposure: Float = 1.0
  var edrHeadroom: Float = 4.0
  var whiteMaxPaperReinhard = SIMD4<Float>(100.0, 1_000.0, 1.0, 4.0)
  var uvOffsetScale = SIMD4<Float>(0.0, 0.0, 1.0, 1.0)
  var srcDstDims = SIMD4<UInt32>(16, 16, 16, 16)
}

nonisolated private final class CommitDurationBox: @unchecked Sendable {
  private let lock = NSLock()
  private var durationMs = 0.0
  private var commitError: (any Error)?

  func record(start: CFTimeInterval, end: CFTimeInterval, error: (any Error)?) {
    lock.withLock {
      durationMs = max(0.0, (end - start) * 1_000.0)
      commitError = error
    }
  }

  func snapshot() -> (durationMs: Double, error: (any Error)?) {
    lock.withLock { (durationMs, commitError) }
  }
}

nonisolated private struct Metal4TestHarness {
  let device: any MTLDevice
  let queue: any MTL4CommandQueue
  let allocator: any MTL4CommandAllocator
  let compiler: any MTL4Compiler

  init() throws {
    let dev = try XCTUnwrap(MTLCreateSystemDefaultDevice())
    XCTAssertTrue(dev.supportsFamily(.apple9), "Requires Apple Silicon M3+ (apple9).")
    XCTAssertTrue(dev.supportsFamily(.metal4), "Requires Metal 4.1 (metal4).")
    device = dev
    queue = try XCTUnwrap(dev.makeMTL4CommandQueue())
    allocator = try XCTUnwrap(dev.makeCommandAllocator())
    compiler = try dev.makeCompiler(descriptor: MTL4CompilerDescriptor())
  }

  func makeResidencySet(allocations: [any MTLAllocation]) throws -> any MTLResidencySet {
    let desc = MTLResidencySetDescriptor()
    desc.initialCapacity = max(allocations.count, 4)
    let residency = try device.makeResidencySet(descriptor: desc)
    residency.addAllocations(allocations)
    residency.commit()
    return residency
  }

  func makeTex(
    _ format: MTLPixelFormat,
    _ width: Int,
    _ height: Int,
    _ usage: MTLTextureUsage
  ) throws -> any MTLTexture {
    let desc = MTLTextureDescriptor.texture2DDescriptor(
      pixelFormat: format,
      width: width,
      height: height,
      mipmapped: false
    )
    desc.storageMode = .private
    desc.hazardTrackingMode = .untracked
    desc.usage = usage
    return try XCTUnwrap(device.makeTexture(descriptor: desc))
  }

  func commitAndMeasureMs(commandBuffer: any MTL4CommandBuffer) throws -> Double {
    let box = CommitDurationBox()
    let semaphore = DispatchSemaphore(value: 0)
    let options = MTL4CommitOptions()
    options.addFeedbackHandler { feedback in
      box.record(start: feedback.gpuStartTime, end: feedback.gpuEndTime, error: feedback.error)
      semaphore.signal()
    }
    queue.commit([commandBuffer], options: options)
    XCTAssertEqual(semaphore.wait(timeout: .now() + .seconds(5)), .success)
    let result = box.snapshot()
    if let err = result.error {
      throw err
    }
    return result.durationMs
  }

  func runEncoder(
    _ allocations: [any MTLAllocation],
    body: (any MTL4CommandBuffer) throws -> Void
  ) throws -> Double {
    let residency = try makeResidencySet(allocations: allocations)
    queue.addResidencySet(residency)
    defer { queue.removeResidencySet(residency) }
    allocator.reset()
    let cmdBuf = try XCTUnwrap(device.makeCommandBuffer())
    cmdBuf.beginCommandBuffer(allocator: allocator)
    cmdBuf.useResidencySet(residency)
    try body(cmdBuf)
    cmdBuf.endCommandBuffer()
    return try commitAndMeasureMs(commandBuffer: cmdBuf)
  }

  func uploadHalf4(texture: any MTLTexture, rgba: SIMD4<Float>) throws {
    let rowBytes = texture.width * 8
    let totalBytes = rowBytes * texture.height
    let staging = try XCTUnwrap(
      device.makeBuffer(
        length: totalBytes,
        options: [.storageModeShared, .hazardTrackingModeUntracked]
      )
    )
    let dst = staging.contents().bindMemory(to: UInt16.self, capacity: totalBytes / 2)
    let half: [UInt16] = [
      Float16(rgba.x).bitPattern, Float16(rgba.y).bitPattern,
      Float16(rgba.z).bitPattern, Float16(rgba.w).bitPattern,
    ]
    for idx in 0..<(texture.width * texture.height) {
      for ch in 0..<4 { dst[idx * 4 + ch] = half[ch] }
    }
    _ = try runEncoder([staging, texture]) { cmdBuf in
      let enc = try XCTUnwrap(cmdBuf.makeComputeCommandEncoder())
      let size = MTLSize(width: texture.width, height: texture.height, depth: 1)
      enc.copy(
        sourceBuffer: staging,
        sourceOffset: 0,
        sourceBytesPerRow: rowBytes,
        sourceBytesPerImage: totalBytes,
        sourceSize: size,
        destinationTexture: texture,
        destinationSlice: 0,
        destinationLevel: 0,
        destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
      )
      enc.endEncoding()
    }
  }

  func readHalf4Pixel(texture: any MTLTexture, x: Int, y: Int) throws -> SIMD4<Float> {
    let readback = try XCTUnwrap(
      device.makeBuffer(length: 64, options: [.storageModeShared, .hazardTrackingModeUntracked])
    )
    _ = try runEncoder([texture, readback]) { cmdBuf in
      let enc = try XCTUnwrap(cmdBuf.makeComputeCommandEncoder())
      enc.copy(
        sourceTexture: texture,
        sourceSlice: 0,
        sourceLevel: 0,
        sourceOrigin: MTLOrigin(x: x, y: y, z: 0),
        sourceSize: MTLSize(width: 1, height: 1, depth: 1),
        destinationBuffer: readback,
        destinationOffset: 0,
        destinationBytesPerRow: 16,
        destinationBytesPerImage: 16
      )
      enc.endEncoding()
    }
    let ptr = readback.contents().bindMemory(to: UInt16.self, capacity: 4)
    return SIMD4<Float>(
      Float(Float16(bitPattern: ptr[0])),
      Float(Float16(bitPattern: ptr[1])),
      Float(Float16(bitPattern: ptr[2])),
      Float(Float16(bitPattern: ptr[3]))
    )
  }
}

nonisolated private enum MetalFXTestBuilders {
  static func makeSpatialScaler(harness: Metal4TestHarness) throws -> any MTL4FXSpatialScaler {
    let desc = MTLFXSpatialScalerDescriptor()
    desc.inputWidth = 1_280
    desc.inputHeight = 720
    desc.outputWidth = 3_840
    desc.outputHeight = 2_160
    desc.colorTextureFormat = .rgba16Float
    desc.outputTextureFormat = .rgba16Float
    desc.colorProcessingMode = .hdr
    return try XCTUnwrap(desc.makeSpatialScaler(device: harness.device, compiler: harness.compiler))
  }

  static func makeTemporalScaler(harness: Metal4TestHarness) throws -> any MTL4FXTemporalScaler {
    let desc = MTLFXTemporalScalerDescriptor()
    desc.inputWidth = 640
    desc.inputHeight = 360
    desc.outputWidth = 1_280
    desc.outputHeight = 720
    desc.colorTextureFormat = .rgba16Float
    desc.depthTextureFormat = .depth32Float
    desc.motionTextureFormat = .rg16Float
    desc.outputTextureFormat = .rgba16Float
    desc.isAutoExposureEnabled = true
    desc.isInputContentPropertiesEnabled = true
    desc.inputContentMinScale = 1.0
    desc.inputContentMaxScale = 3.0
    desc.isOutputResolutionMotionVectorsEnabled = true
    desc.isJitteredMotionVectorsEnabled = true
    desc.isReactiveMaskTextureEnabled = true
    desc.reactiveMaskTextureFormat = .r8Unorm
    return try XCTUnwrap(
      desc.makeTemporalScaler(device: harness.device, compiler: harness.compiler)
    )
  }

  static func makeFrameInterpolator(
    harness: Metal4TestHarness
  ) throws -> any MTL4FXFrameInterpolator {
    let desc = MTLFXFrameInterpolatorDescriptor()
    desc.inputWidth = 640
    desc.inputHeight = 360
    desc.outputWidth = 640
    desc.outputHeight = 360
    desc.colorTextureFormat = .rgba16Float
    desc.outputTextureFormat = .rgba16Float
    desc.depthTextureFormat = .depth32Float
    desc.motionTextureFormat = .rg16Float
    desc.uiTextureFormat = .rgba8Unorm
    desc.requiresPrevColorTexture = false
    return try XCTUnwrap(
      desc.makeFrameInterpolator(device: harness.device, compiler: harness.compiler)
    )
  }

  static func makeArchiveTestLibraryDescriptor() -> MTL4LibraryDescriptor {
    let libDesc = MTL4LibraryDescriptor()
    libDesc.name = "Xello-ArchiveTestLib"
    libDesc.source = """
      #include <metal_stdlib>
      using namespace metal;
      struct VOut { float4 pos [[position]]; float4 col; };
      vertex VOut archive_vs(uint vid [[vertex_id]]) {
        return VOut{float4(vid == 1 ? 1.0f : -1.0f, vid == 2 ? 1.0f : -1.0f, 0.0f, 1.0f),
                    float4(0.2f, 0.6f, 0.9f, 1.0f)};
      }
      fragment float4 archive_ps(VOut in [[stage_in]]) { return in.col; }
      """
    let opts = MTLCompileOptions()
    opts.languageVersion = .version4_1
    opts.mathMode = .safe
    libDesc.options = opts
    return libDesc
  }

  static func makeRenderPsoDesc(
    library: any MTLLibrary,
    vsName: String,
    fsName: String,
    label: String
  ) -> MTL4RenderPipelineDescriptor {
    let vsDesc = MTL4LibraryFunctionDescriptor()
    (vsDesc.library, vsDesc.name) = (library, vsName)
    let fsDesc = MTL4LibraryFunctionDescriptor()
    (fsDesc.library, fsDesc.name) = (library, fsName)
    let psoDesc = MTL4RenderPipelineDescriptor()
    psoDesc.label = label
    psoDesc.vertexFunctionDescriptor = vsDesc
    psoDesc.fragmentFunctionDescriptor = fsDesc
    psoDesc.colorAttachments[0].pixelFormat = .rgba16Float
    return psoDesc
  }
}

nonisolated final class MetalFXTests: XCTestCase {
  func testMetalFX41SpatialScaler720pTo4KUnder1Point2Ms() throws {
    let harness = try Metal4TestHarness()
    XCTAssertTrue(MTLFXSpatialScalerDescriptor.supportsMetal4FX(harness.device))

    let scaler = try MetalFXTestBuilders.makeSpatialScaler(harness: harness)
    let srcTex = try harness.makeTex(
      .rgba16Float, 1_280, 720, scaler.colorTextureUsage.union(.shaderRead))
    let dstTex = try harness.makeTex(
      .rgba16Float,
      3_840,
      2_160,
      scaler.outputTextureUsage.union([.renderTarget, .shaderRead])
    )
    try harness.uploadHalf4(texture: srcTex, rgba: SIMD4<Float>(0.75, 1.50, 0.50, 1.0))
    scaler.colorTexture = srcTex
    scaler.outputTexture = dstTex
    scaler.inputContentWidth = 1_280
    scaler.inputContentHeight = 720

    // Run 2 warm-up batches so Apple M6 DVFS reaches active gaming P-state, then time batched
    // encodes inside a single MTL4CommandBuffer (amortizing per-commit wakeup latency cleanly).
    let encodesPerBatch = 8
    for _ in 0..<2 {
      _ = try harness.runEncoder([srcTex, dstTex]) { cmdBuf in
        for _ in 0..<encodesPerBatch { scaler.encode(commandBuffer: cmdBuf) }
      }
    }
    var perEncodeDurations: [Double] = []
    for _ in 0..<8 {
      let batchGpuMs = try harness.runEncoder([srcTex, dstTex]) { cmdBuf in
        for _ in 0..<encodesPerBatch { scaler.encode(commandBuffer: cmdBuf) }
      }
      perEncodeDurations.append(batchGpuMs / Double(encodesPerBatch))
    }
    perEncodeDurations.sort()
    let medianMs = perEncodeDurations[perEncodeDurations.count / 2]
    XCTAssertGreaterThan(medianMs, 0.0, "720p->4K Spatial median GPU time must be > 0 ms.")
    if ProcessInfo.processInfo.environment["MTL_SHADER_VALIDATION"] != "1" {
      XCTAssertLessThan(medianMs, 1.2, "720p->4K Spatial median \(medianMs) ms must be < 1.2 ms.")
    }

    let center = try harness.readHalf4Pixel(texture: dstTex, x: 1_920, y: 1_080)
    XCTAssertGreaterThan(center.y, 1.0, "HDR spatial upscale must preserve bright green > 1.0.")
  }

  func testMetalFX41TemporalScalerWithSubrectangleOffsets() throws {
    let harness = try Metal4TestHarness()
    XCTAssertTrue(MTLFXTemporalScalerDescriptor.supportsMetal4FX(harness.device))

    let scaler = try MetalFXTestBuilders.makeTemporalScaler(harness: harness)
    let textures = try makeTemporalTextures(harness: harness, scaler: scaler)
    configureTemporalScaler(scaler, textures: textures)
    for frame in 0..<2 {
      let gpuMs = try harness.runEncoder(textures) { cmdBuf in
        scaler.reset = (frame == 0)
        scaler.jitterOffsetX = (frame == 0) ? 0.25 : -0.25
        scaler.jitterOffsetY = (frame == 0) ? -0.25 : 0.25
        scaler.encode(commandBuffer: cmdBuf)
      }
      XCTAssertGreaterThanOrEqual(gpuMs, 0.0)
    }
  }

  func testMetalFX41FrameInterpolatorNoPrevColorAndCameraMatrices() throws {
    let harness = try Metal4TestHarness()
    XCTAssertTrue(MTLFXFrameInterpolatorDescriptor.supportsMetal4FX(harness.device))

    let interp = try MetalFXTestBuilders.makeFrameInterpolator(harness: harness)
    let textures = try makeInterpolatorTextures(harness: harness, interp: interp)
    configureFrameInterpolator(interp, textures: textures)
    for frame in 0..<2 {
      let gpuMs = try harness.runEncoder(textures) { cmdBuf in
        interp.shouldResetHistory = (frame == 0)
        interp.encode(commandBuffer: cmdBuf)
      }
      XCTAssertGreaterThanOrEqual(gpuMs, 0.0)
    }
  }

  func testMTL4ArchiveRoundTripSerializationAndWarmLookupUnder500Ms() throws {
    let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
    let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent(
      "xello_mtl4archive_\(UUID().uuidString)",
      isDirectory: true
    )
    try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tempDir) }
    let archiveURL = tempDir.appendingPathComponent("4D530919_apple11.mtl4archive")

    let serDesc = MTL4PipelineDataSetSerializerDescriptor()
    serDesc.configuration = .captureBinaries
    let serializer = try XCTUnwrap(device.makePipelineDataSetSerializer(descriptor: serDesc))

    let coldDesc = MTL4CompilerDescriptor()
    coldDesc.pipelineDataSetSerializer = serializer
    let coldCompiler = try device.makeCompiler(descriptor: coldDesc)
    let libDesc = MetalFXTestBuilders.makeArchiveTestLibraryDescriptor()
    let coldLib = try coldCompiler.makeLibrary(descriptor: libDesc)
    let psoLabel = "Xello-ArchiveRoundTrip-PSO"
    let coldPso = MetalFXTestBuilders.makeRenderPsoDesc(
      library: coldLib,
      vsName: "archive_vs",
      fsName: "archive_ps",
      label: psoLabel
    )
    _ = try coldCompiler.makeRenderPipelineState(descriptor: coldPso)
    try serializer.serializeAsArchiveAndFlush(url: archiveURL)

    let attrs = try FileManager.default.attributesOfItem(atPath: archiveURL.path)
    XCTAssertGreaterThan((attrs[.size] as? NSNumber)?.uint64Value ?? 0, 0)
    guard ProcessInfo.processInfo.environment["MTL_SHADER_VALIDATION"] != "1" else { return }

    let warmStart = CFAbsoluteTimeGetCurrent()
    let archive = try device.makeArchive(url: archiveURL)
    let warmCompiler = try device.makeCompiler(descriptor: MTL4CompilerDescriptor())
    let warmLib = try warmCompiler.makeLibrary(descriptor: libDesc)
    let warmPso = MetalFXTestBuilders.makeRenderPsoDesc(
      library: warmLib,
      vsName: "archive_vs",
      fsName: "archive_ps",
      label: psoLabel
    )
    let taskOpts = MTL4CompilerTaskOptions()
    taskOpts.lookupArchives = [archive]
    _ = try warmCompiler.makeRenderPipelineState(descriptor: warmPso, compilerTaskOptions: taskOpts)
    let warmMs = (CFAbsoluteTimeGetCurrent() - warmStart) * 1_000.0
    XCTAssertLessThan(warmMs, 500.0, "Warm MTL4Archive lookup took \(warmMs) ms (KPI < 500 ms).")
  }

  func testNativeEdrHdrPresentBlitAndPhase8BridgeTelemetry() throws {
    let harness = try Metal4TestHarness()
    let peakR = try renderEdrPresent7e3Peak(harness: harness)
    XCTAssertGreaterThan(peakR, 1.0, "Native EDR present_edr_fragment must preserve peak > 1.0.")
    XCTAssertEqual(peakR, 3.5, accuracy: 0.05)

    let layer = CAMetalLayer()
    layer.device = harness.device
    layer.pixelFormat = .rgba16Float
    layer.wantsExtendedDynamicRangeContent = true
    layer.colorspace = try XCTUnwrap(CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3))
    if CAEDRMetadata.isAvailable {
      layer.edrMetadata = CAEDRMetadata.hdr10(
        minLuminance: 0.005,
        maxLuminance: 1_000.0,
        opticalOutputScale: 100.0
      )
    }
    XCTAssertTrue(layer.wantsExtendedDynamicRangeContent)
    XCTAssertEqual(layer.pixelFormat, .rgba16Float)
    try verifyPhase8BridgeRoundTrip(device: harness.device, layer: layer)
  }

  private func makeTemporalTextures(
    harness: Metal4TestHarness,
    scaler: any MTL4FXTemporalScaler
  ) throws -> [any MTLTexture] {
    let outUse = scaler.outputTextureUsage.union([.renderTarget, .shaderRead])
    return [
      try harness.makeTex(.rgba16Float, 640, 360, scaler.colorTextureUsage.union(.shaderRead)),
      try harness.makeTex(.depth32Float, 640, 360, scaler.depthTextureUsage.union(.shaderRead)),
      try harness.makeTex(.rg16Float, 1_344, 752, scaler.motionTextureUsage.union(.shaderRead)),
      try harness.makeTex(.r8Unorm, 640, 360, scaler.reactiveMaskTextureUsage.union(.shaderRead)),
      try harness.makeTex(.rgba16Float, 1_344, 752, outUse),
    ]
  }

  private func configureTemporalScaler(
    _ scaler: any MTL4FXTemporalScaler,
    textures: [any MTLTexture]
  ) {
    scaler.colorTexture = textures[0]
    scaler.depthTexture = textures[1]
    scaler.motionTexture = textures[2]
    scaler.reactiveMaskTexture = textures[3]
    scaler.outputTexture = textures[4]
    (scaler.inputContentWidth, scaler.inputContentHeight) = (576, 320)
    (scaler.colorContentOffsetX, scaler.colorContentOffsetY) = (32, 16)
    (scaler.depthContentOffsetX, scaler.depthContentOffsetY) = (32, 16)
    (scaler.motionContentOffsetX, scaler.motionContentOffsetY) = (64, 32)
    (scaler.reactiveMaskContentOffsetX, scaler.reactiveMaskContentOffsetY) = (32, 16)
    (scaler.outputOffsetX, scaler.outputOffsetY) = (64, 32)
    scaler.isDepthReversed = true
  }

  private func makeInterpolatorTextures(
    harness: Metal4TestHarness,
    interp: any MTL4FXFrameInterpolator
  ) throws -> [any MTLTexture] {
    let outUse = interp.outputTextureUsage.union([.renderTarget, .shaderRead])
    return [
      try harness.makeTex(.rgba16Float, 640, 360, interp.colorTextureUsage.union(.shaderRead)),
      try harness.makeTex(.depth32Float, 672, 376, interp.depthTextureUsage.union(.shaderRead)),
      try harness.makeTex(.rg16Float, 672, 376, interp.motionTextureUsage.union(.shaderRead)),
      try harness.makeTex(.rgba8Unorm, 640, 360, interp.uiTextureUsage.union(.shaderRead)),
      try harness.makeTex(.rgba16Float, 672, 376, outUse),
    ]
  }

  private func configureFrameInterpolator(
    _ interp: any MTL4FXFrameInterpolator,
    textures: [any MTLTexture]
  ) {
    interp.colorTexture = textures[0]
    interp.prevColorTexture = nil
    interp.depthTexture = textures[1]
    interp.motionTexture = textures[2]
    interp.uiTexture = textures[3]
    interp.isUITextureComposited = false
    interp.outputTexture = textures[4]
    interp.contentWidth = 576
    interp.contentHeight = 320
    interp.depthContentOffsetX = 32
    interp.depthContentOffsetY = 16
    interp.motionContentOffsetX = 32
    interp.motionContentOffsetY = 16
    interp.outputOffsetX = 32
    interp.outputOffsetY = 16
    interp.deltaTime = 1.0 / 30.0
    interp.nearPlane = 0.1
    interp.farPlane = 1_000.0
    interp.fieldOfView = 60.0
    interp.aspectRatio = 16.0 / 9.0
    interp.isDepthReversed = true
    interp.worldToViewMatrix = simd_float4x4(
      SIMD4<Float>(1, 0, 0, 0),
      SIMD4<Float>(0, 1, 0, 0),
      SIMD4<Float>(0, 0, 1, 0),
      SIMD4<Float>(0, 0, -5, 1)
    )
    interp.viewToClipMatrix = simd_float4x4(
      SIMD4<Float>(1.299, 0, 0, 0),
      SIMD4<Float>(0, 1.732, 0, 0),
      SIMD4<Float>(0, 0, 0.001, -1),
      SIMD4<Float>(0, 0, 0.1, 0)
    )
  }

  private func makeEdrArgumentTable(
    device: any MTLDevice,
    paramBuf: any MTLBuffer,
    srcTex: any MTLTexture
  ) throws -> any MTL4ArgumentTable {
    let smpDesc = MTLSamplerDescriptor()
    smpDesc.supportArgumentBuffers = true
    let sampler = try XCTUnwrap(device.makeSamplerState(descriptor: smpDesc))
    let argDesc = MTL4ArgumentTableDescriptor()
    (argDesc.maxBufferBindCount, argDesc.maxTextureBindCount, argDesc.maxSamplerStateBindCount) =
      (2, 2, 2)
    let table = try device.makeArgumentTable(descriptor: argDesc)
    table.setAddress(paramBuf.gpuAddress, index: 0)
    table.setTexture(srcTex.gpuResourceID, index: 0)
    table.setSamplerState(sampler.gpuResourceID, index: 0)
    return table
  }

  private func renderEdrPresent7e3Peak(harness: Metal4TestHarness) throws -> Float {
    let libURL = try XCTUnwrap(
      Bundle.main.url(forResource: HardwareCheck.shaderLibraryBaseName, withExtension: "metallib")
    )
    let library = try harness.device.makeLibrary(URL: libURL)
    let psoDesc = MetalFXTestBuilders.makeRenderPsoDesc(
      library: library,
      vsName: "present_edr_vertex",
      fsName: "present_edr_fragment",
      label: "Xello-PresentEDR-Test"
    )
    let pso = try harness.compiler.makeRenderPipelineState(descriptor: psoDesc)
    let srcTex = try harness.makeTex(.rgba16Float, 16, 16, .shaderRead)
    let dstTex = try harness.makeTex(.rgba16Float, 16, 16, [.renderTarget, .shaderRead])
    let code35 = Float(608.0 / 1_023.0)
    try harness.uploadHalf4(texture: srcTex, rgba: SIMD4<Float>(code35, code35, code35, 1.0))

    var params = PresentBlitParamsSwift()
    let paramBuf = try XCTUnwrap(
      harness.device.makeBuffer(
        bytes: &params,
        length: MemoryLayout<PresentBlitParamsSwift>.size,
        options: [.storageModeShared, .hazardTrackingModeUntracked]
      )
    )
    let argTable = try makeEdrArgumentTable(
      device: harness.device, paramBuf: paramBuf, srcTex: srcTex)
    let rpd = MTL4RenderPassDescriptor()
    rpd.colorAttachments[0].texture = dstTex
    rpd.colorAttachments[0].loadAction = .clear
    rpd.colorAttachments[0].storeAction = .store
    _ = try harness.runEncoder([srcTex, dstTex, paramBuf]) { cmdBuf in
      let enc = try XCTUnwrap(cmdBuf.makeRenderCommandEncoder(descriptor: rpd, options: []))
      enc.setRenderPipelineState(pso)
      enc.setArgumentTable(argTable, stages: [.vertex, .fragment])
      enc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 3)
      enc.endEncoding()
    }
    return try harness.readHalf4Pixel(texture: dstTex, x: 8, y: 8).x
  }

  private func verifyPhase8BridgeRoundTrip(device: any MTLDevice, layer: CAMetalLayer) throws {
    let engine = try XCTUnwrap(xello_engine_create())
    defer { xello_engine_destroy(engine) }

    var perf = XelloPerformanceTelemetry()
    XCTAssertEqual(xello_engine_get_performance_telemetry(engine, &perf), 0)
    XCTAssertEqual(perf.aot_enabled, 1)
    XCTAssertEqual(perf.aot_gameplay_wx_toggles, 0)
    if device.supportsFamily(.apple10) {
      XCTAssertEqual(perf.supports_neural_accelerators, 1)
    }

    XCTAssertEqual(xello_engine_set_upscaler_mode(engine, XELLO_UPSCALER_MODE_TEMPORAL), 0)
    XCTAssertEqual(xello_engine_set_frame_interpolation(engine, 1), 0)
    XCTAssertEqual(xello_engine_set_hdr_edr(engine, 1), 0)
    XCTAssertEqual(xello_engine_set_target_fps(engine, 120), 0)
    let rawLayer = Unmanaged.passUnretained(layer).toOpaque()
    XCTAssertEqual(xello_engine_attach_metal_layer(engine, rawLayer), 0)
    XCTAssertEqual(xello_engine_get_performance_telemetry(engine, &perf), 0)
    XCTAssertEqual(perf.upscaler_mode, UInt8(XELLO_UPSCALER_MODE_TEMPORAL.rawValue))
    XCTAssertEqual(perf.frame_interpolation_enabled, 1)
    XCTAssertEqual(perf.hdr_edr_enabled, 1)
    XCTAssertEqual(perf.target_fps, 120)
    XCTAssertEqual(perf.layer_attached, 1)
    XCTAssertEqual(xello_engine_detach_metal_layer(engine), 0)
  }
}
