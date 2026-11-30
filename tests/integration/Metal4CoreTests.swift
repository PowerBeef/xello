// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation
import Metal
import XCTest
import XMetalBridge

@testable import XMetalApp

nonisolated private struct GuestVertex {
  var px: UInt32
  var py: UInt32
  var pz: UInt32
  var pw: UInt32
  var cr: UInt32
  var cg: UInt32
  var cb: UInt32
  var ca: UInt32

  static func bigEndian(position: SIMD4<Float>, color: SIMD4<Float>) -> Self {
    Self(
      px: position.x.bitPattern.bigEndian,
      py: position.y.bitPattern.bigEndian,
      pz: position.z.bitPattern.bigEndian,
      pw: position.w.bitPattern.bigEndian,
      cr: color.x.bitPattern.bigEndian,
      cg: color.y.bitPattern.bigEndian,
      cb: color.z.bitPattern.bigEndian,
      ca: color.w.bitPattern.bigEndian
    )
  }
}

nonisolated private struct RgbaPixel {
  let red: UInt8
  let green: UInt8
  let blue: UInt8
  let alpha: UInt8
}

nonisolated private struct OffscreenRenderTargets {
  let color: any MTLTexture
  let depthStencil: any MTLTexture
  let readback: any MTLBuffer
  let bytesPerRow: Int
}

nonisolated private struct TriangleDrawContext {
  let device: any MTLDevice
  let queue: any MTL4CommandQueue
  let pso: any MTLRenderPipelineState
  let argTable: any MTL4ArgumentTable
  let guestIndexAddress: UInt64
  let targets: OffscreenRenderTargets
  let width: Int
  let height: Int
}

nonisolated private let kTriangleMsl41Source = """
  #include <metal_stdlib>
  using namespace metal;

  struct XMetalVertexOut {
    float4 position [[position]];
    float4 color [[user(interp0)]];
  };

  inline float xmetal_be_float(uint raw) {
    uint swapped = ((raw & 0x000000FFu) << 24u) |
                   ((raw & 0x0000FF00u) << 8u)  |
                   ((raw & 0x00FF0000u) >> 8u)  |
                   ((raw & 0xFF000000u) >> 24u);
    return as_type<float>(swapped);
  }

  vertex XMetalVertexOut xmetal_tri_vs(
      uint vid [[vertex_id]],
      const device uint* guest_ram [[buffer(3)]]) {
    uint base = vid * 8u;
    XMetalVertexOut out;
    out.position = float4(
      xmetal_be_float(guest_ram[base + 0u]),
      xmetal_be_float(guest_ram[base + 1u]),
      xmetal_be_float(guest_ram[base + 2u]),
      xmetal_be_float(guest_ram[base + 3u]));
    out.color = float4(
      xmetal_be_float(guest_ram[base + 4u]),
      xmetal_be_float(guest_ram[base + 5u]),
      xmetal_be_float(guest_ram[base + 6u]),
      xmetal_be_float(guest_ram[base + 7u]));
    return out;
  }

  fragment float4 xmetal_tri_ps(XMetalVertexOut in [[stage_in]]) {
    return in.color;
  }
  """

nonisolated private enum Metal4TestFixtures {
  static func makeCompileOptions() -> MTLCompileOptions {
    let options = MTLCompileOptions()
    options.languageVersion = .version4_1
    options.mathMode = .safe
    options.floatingPointConversionRoundingMode = .toNearestEven
    options.preserveInvariance = true
    return options
  }

  static func allocatePageAligned(size: Int) throws -> UnsafeMutableRawPointer {
    var rawMemory: UnsafeMutableRawPointer?
    XCTAssertEqual(posix_memalign(&rawMemory, 16_384, size), 0)
    let pointer = try XCTUnwrap(rawMemory)
    memset(pointer, 0, size)
    return pointer
  }

  static func makeFunctionDescriptors(
    library: any MTLLibrary
  ) -> (MTL4LibraryFunctionDescriptor, MTL4LibraryFunctionDescriptor) {
    let vsDesc = MTL4LibraryFunctionDescriptor()
    vsDesc.library = library
    vsDesc.name = "xmetal_tri_vs"
    let psDesc = MTL4LibraryFunctionDescriptor()
    psDesc.library = library
    psDesc.name = "xmetal_tri_ps"
    return (vsDesc, psDesc)
  }

  static func makeUnspecializedTrianglePipeline(
    compiler: any MTL4Compiler
  ) throws -> (any MTLRenderPipelineState, any MTLLibrary) {
    let libDesc = MTL4LibraryDescriptor()
    libDesc.source = kTriangleMsl41Source
    libDesc.options = makeCompileOptions()
    let library = try compiler.makeLibrary(descriptor: libDesc)
    let (vsDesc, psDesc) = makeFunctionDescriptors(library: library)

    let psoDesc = MTL4RenderPipelineDescriptor()
    psoDesc.vertexFunctionDescriptor = vsDesc
    psoDesc.fragmentFunctionDescriptor = psDesc
    psoDesc.colorAttachmentMappingState = .inherited
    psoDesc.colorAttachments[0].pixelFormat = .rgba8Unorm
    psoDesc.colorAttachments[0].blendingState = .unspecialized
    let pso = try compiler.makeRenderPipelineState(descriptor: psoDesc)
    return (pso, library)
  }

  static func makeOffscreenTargets(
    device: any MTLDevice,
    width: Int,
    height: Int
  ) throws -> OffscreenRenderTargets {
    let colorDesc = MTLTextureDescriptor.texture2DDescriptor(
      pixelFormat: .rgba8Unorm,
      width: width,
      height: height,
      mipmapped: false
    )
    colorDesc.storageMode = .private
    colorDesc.hazardTrackingMode = .untracked
    colorDesc.usage = [.renderTarget, .shaderRead]
    let colorTex = try XCTUnwrap(device.makeTexture(descriptor: colorDesc))

    let depthDesc = MTLTextureDescriptor.texture2DDescriptor(
      pixelFormat: .depth32Float_stencil8,
      width: width,
      height: height,
      mipmapped: false
    )
    depthDesc.storageMode = .memoryless
    depthDesc.hazardTrackingMode = .untracked
    depthDesc.usage = .renderTarget
    let depthTex = try XCTUnwrap(device.makeTexture(descriptor: depthDesc))

    let bytesPerRow = 256
    let sharedUntracked: MTLResourceOptions = [.storageModeShared, .hazardTrackingModeUntracked]
    let readback = try XCTUnwrap(
      device.makeBuffer(length: bytesPerRow * height, options: sharedUntracked)
    )
    return OffscreenRenderTargets(
      color: colorTex,
      depthStencil: depthTex,
      readback: readback,
      bytesPerRow: bytesPerRow
    )
  }

  static func populateTriangle(into pointer: UnsafeMutableRawPointer, indexOffset: Int) {
    let vertices = [
      GuestVertex.bigEndian(
        position: SIMD4<Float>(-0.75, -0.75, 0.5, 1.0),
        color: SIMD4<Float>(1.0, 0.0, 0.0, 1.0)
      ),
      GuestVertex.bigEndian(
        position: SIMD4<Float>(0.75, -0.75, 0.5, 1.0),
        color: SIMD4<Float>(0.0, 1.0, 0.0, 1.0)
      ),
      GuestVertex.bigEndian(
        position: SIMD4<Float>(0.0, 0.75, 0.5, 1.0),
        color: SIMD4<Float>(0.0, 0.0, 1.0, 1.0)
      ),
    ]
    vertices.withUnsafeBytes { bytes in
      if let base = bytes.baseAddress { memcpy(pointer, base, bytes.count) }
    }
    let indices: [UInt16] = [0, 1, 2]
    indices.withUnsafeBytes { bytes in
      if let base = bytes.baseAddress {
        memcpy(pointer.advanced(by: indexOffset), base, bytes.count)
      }
    }
  }

  static func makeRenderPassDescriptor(
    targets: OffscreenRenderTargets,
    width: Int,
    height: Int
  ) -> MTL4RenderPassDescriptor {
    let passDesc = MTL4RenderPassDescriptor()
    passDesc.supportColorAttachmentMapping = true
    passDesc.colorAttachments[0].texture = targets.color
    passDesc.colorAttachments[0].loadAction = .clear
    passDesc.colorAttachments[0].storeAction = .store
    passDesc.colorAttachments[0].clearColor = MTLClearColorMake(
      Double(0x20) / 255.0,
      Double(0x30) / 255.0,
      Double(0x40) / 255.0,
      1.0
    )
    passDesc.depthAttachment.texture = targets.depthStencil
    passDesc.depthAttachment.loadAction = .clear
    passDesc.depthAttachment.storeAction = .dontCare
    passDesc.depthAttachment.clearDepth = 1.0
    passDesc.stencilAttachment.texture = targets.depthStencil
    passDesc.stencilAttachment.loadAction = .clear
    passDesc.stencilAttachment.storeAction = .dontCare
    passDesc.renderTargetWidth = width
    passDesc.renderTargetHeight = height
    return passDesc
  }

  static func readPixel(
    from buffer: any MTLBuffer,
    bytesPerRow: Int,
    x: Int,
    y: Int
  ) -> RgbaPixel {
    let bytes = buffer.contents().bindMemory(to: UInt8.self, capacity: bytesPerRow * (y + 1))
    let off = (y * bytesPerRow) + (x * 4)
    return RgbaPixel(
      red: bytes[off],
      green: bytes[off + 1],
      blue: bytes[off + 2],
      alpha: bytes[off + 3]
    )
  }

  static func encodeRenderPass(
    cmdBuf: any MTL4CommandBuffer,
    context: TriangleDrawContext
  ) throws {
    let passDesc = makeRenderPassDescriptor(
      targets: context.targets,
      width: context.width,
      height: context.height
    )
    let colorMap = MTLLogicalToPhysicalColorAttachmentMap()
    colorMap[0] = 0

    let renderEnc = try XCTUnwrap(cmdBuf.makeRenderCommandEncoder(descriptor: passDesc))
    renderEnc.setColorAttachmentMap(colorMap)
    renderEnc.setArgumentTable(context.argTable, stages: [.vertex, .fragment])
    renderEnc.setRenderPipelineState(context.pso)
    renderEnc.setViewport(
      MTLViewport(
        originX: 0,
        originY: 0,
        width: Double(context.width),
        height: Double(context.height),
        znear: 0,
        zfar: 1
      )
    )
    renderEnc.drawIndexedPrimitives(
      primitiveType: .triangle,
      indexCount: 3,
      indexType: .uint16,
      indexBuffer: context.guestIndexAddress,
      indexBufferLength: 6
    )
    renderEnc.endEncoding()
  }

  static func encodeBarrierAndReadback(
    cmdBuf: any MTL4CommandBuffer,
    context: TriangleDrawContext
  ) throws {
    let computeEnc = try XCTUnwrap(cmdBuf.makeComputeCommandEncoder())
    computeEnc.barrier(afterQueueStages: .fragment, beforeStages: .blit, visibilityOptions: .device)
    computeEnc.copy(
      sourceTexture: context.targets.color,
      sourceSlice: 0,
      sourceLevel: 0,
      sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
      sourceSize: MTLSize(width: context.width, height: context.height, depth: 1),
      destinationBuffer: context.targets.readback,
      destinationOffset: 0,
      destinationBytesPerRow: context.targets.bytesPerRow,
      destinationBytesPerImage: 0
    )
    computeEnc.endEncoding()
  }
}

nonisolated final class Metal4CoreTests: XCTestCase {
  private func requireMetal4Device() throws -> any MTLDevice {
    guard let device = MTLCreateSystemDefaultDevice() else {
      throw XCTSkip("Metal GPU device unavailable in restricted sandbox.")
    }
    XCTAssertTrue(device.supportsFamily(.apple9), "Host GPU must satisfy MTLGPUFamilyApple9.")
    XCTAssertTrue(device.supportsFamily(.metal4), "Host GPU must satisfy MTLGPUFamilyMetal4.")
    device.shouldMaximizeConcurrentCompilation = true
    return device
  }

  func testZeroCopyGuestRamBridgeAndTextureViewPool() throws {
    let device = try requireMetal4Device()
    let telemetry = try HardwareCheck.queryBridgeTelemetry()
    XCTAssertEqual(telemetry.pageSizeBytes, 16_384)
    XCTAssertEqual(telemetry.cacheLineBytes, 128)
    XCTAssertEqual(telemetry.moduleCount, 15)

    let bufferLength = 65_536
    let guestBacking = try Metal4TestFixtures.allocatePageAligned(size: bufferLength)
    defer { free(guestBacking) }

    let sharedUntracked: MTLResourceOptions = [.storageModeShared, .hazardTrackingModeUntracked]
    let guestRamBuffer = try XCTUnwrap(
      device.makeBuffer(
        bytesNoCopy: guestBacking,
        length: bufferLength,
        options: sharedUntracked,
        deallocator: nil
      )
    )
    XCTAssertEqual(guestRamBuffer.contents(), guestBacking)
    XCTAssertNotEqual(guestRamBuffer.gpuAddress, 0)

    let sampleFloat: Float = -3.75
    guestBacking.storeBytes(of: sampleFloat.bitPattern.bigEndian, as: UInt32.self)
    let observedRaw = guestRamBuffer.contents().load(as: UInt32.self)
    XCTAssertEqual(Float(bitPattern: UInt32(bigEndian: observedRaw)), sampleFloat)

    let poolDesc = MTLResourceViewPoolDescriptor()
    poolDesc.resourceViewCount = 16
    let viewPool = try device.makeTextureViewPool(descriptor: poolDesc)
    XCTAssertEqual(viewPool.resourceViewCount, 16)

    let rgbBufTexDesc = MTLTextureDescriptor()
    rgbBufTexDesc.textureType = .typeTextureBuffer
    rgbBufTexDesc.pixelFormat = .rgb32Float
    rgbBufTexDesc.width = 64
    rgbBufTexDesc.usage = .shaderRead
    rgbBufTexDesc.storageMode = .shared
    let rgbViewId = viewPool.setTextureView(
      buffer: guestRamBuffer,
      descriptor: rgbBufTexDesc,
      offset: 0,
      bytesPerRow: 64 * 12,
      index: 0
    )
    XCTAssertNotEqual(rgbViewId._impl, 0)
  }

  func testMetal4ArgumentTableMinLodAndResidencySet() throws {
    let device = try requireMetal4Device()
    let poolDesc = MTLResourceViewPoolDescriptor()
    poolDesc.resourceViewCount = 8
    let viewPool = try device.makeTextureViewPool(descriptor: poolDesc)

    let mipTexDesc = MTLTextureDescriptor.texture2DDescriptor(
      pixelFormat: .rgba8Unorm,
      width: 32,
      height: 32,
      mipmapped: true
    )
    mipTexDesc.storageMode = .private
    mipTexDesc.hazardTrackingMode = .untracked
    mipTexDesc.usage = .shaderRead
    let mipTex = try XCTUnwrap(device.makeTexture(descriptor: mipTexDesc))

    let viewDesc = MTLTextureViewDescriptor()
    viewDesc.pixelFormat = .rgba8Unorm
    viewDesc.textureType = .type2D
    viewDesc.levelRange = 0..<mipTex.mipmapLevelCount
    viewDesc.sliceRange = 0..<1
    viewDesc.minLOD = 1.0
    let lodViewId = viewPool.setTextureView(texture: mipTex, descriptor: viewDesc, index: 0)
    XCTAssertNotEqual(lodViewId._impl, 0)

    let argDesc = MTL4ArgumentTableDescriptor()
    argDesc.maxBufferBindCount = 31
    argDesc.maxTextureBindCount = 128
    argDesc.maxSamplerStateBindCount = 16
    argDesc.initializeBindings = true
    let argTable = try device.makeArgumentTable(descriptor: argDesc)
    argTable.setTexture(lodViewId, index: 0)

    let residencySet = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
    residencySet.addAllocation(mipTex)
    residencySet.commit()
    residencySet.requestResidency()
    XCTAssertEqual(residencySet.allocationCount, 1)

    let queue = try device.makeMTL4CommandQueue(descriptor: MTL4CommandQueueDescriptor())
    queue.addResidencySet(residencySet)
    residencySet.endResidency()
  }

  func testMtl4CompilerUnspecializedSpecializationAndBinaryArchive() throws {
    let device = try requireMetal4Device()
    let serializerDesc = MTL4PipelineDataSetSerializerDescriptor()
    serializerDesc.configuration = .captureBinaries
    let serializer = device.makePipelineDataSetSerializer(descriptor: serializerDesc)

    let compilerDesc = MTL4CompilerDescriptor()
    compilerDesc.pipelineDataSetSerializer = serializer
    let compiler = try device.makeCompiler(descriptor: compilerDesc)

    let (unspecPso, library) = try Metal4TestFixtures.makeUnspecializedTrianglePipeline(
      compiler: compiler
    )
    let (vsDesc, psDesc) = Metal4TestFixtures.makeFunctionDescriptors(library: library)

    let specDesc = MTL4RenderPipelineDescriptor()
    specDesc.vertexFunctionDescriptor = vsDesc
    specDesc.fragmentFunctionDescriptor = psDesc
    specDesc.colorAttachmentMappingState = .inherited
    specDesc.colorAttachments[0].pixelFormat = .rgba8Unorm
    specDesc.colorAttachments[0].blendingState = .enabled
    specDesc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
    specDesc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
    let specPso = try compiler.makeRenderPipelineStateBySpecialization(
      descriptor: specDesc,
      pipeline: unspecPso
    )
    XCTAssertNotNil(specPso)

    let archiveUrl = FileManager.default.temporaryDirectory
      .appendingPathComponent("xmetal_swift_test_\(UUID().uuidString).mtl4a")
    defer { try? FileManager.default.removeItem(at: archiveUrl) }

    try serializer.serializeAsArchiveAndFlush(url: archiveUrl)
    XCTAssertTrue(FileManager.default.fileExists(atPath: archiveUrl.path))
    if ProcessInfo.processInfo.environment["MTL_SHADER_VALIDATION"] != "1" {
      let archive = try device.makeArchive(url: archiveUrl)
      XCTAssertNotNil(archive)
    }
  }

  func testIndexedGpuAddressDrawExplicitBarrierAndReadback() throws {
    let device = try requireMetal4Device()
    let width = 64
    let height = 64
    let indexOffset = 256
    let guestPtr = try Metal4TestFixtures.allocatePageAligned(size: 16_384)
    defer { free(guestPtr) }
    Metal4TestFixtures.populateTriangle(into: guestPtr, indexOffset: indexOffset)

    let sharedUntracked: MTLResourceOptions = [.storageModeShared, .hazardTrackingModeUntracked]
    let guestRam = try XCTUnwrap(
      device.makeBuffer(
        bytesNoCopy: guestPtr,
        length: 16_384,
        options: sharedUntracked,
        deallocator: nil
      )
    )
    let targets = try Metal4TestFixtures.makeOffscreenTargets(
      device: device,
      width: width,
      height: height
    )

    let residencySet = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
    residencySet.addAllocation(guestRam)
    residencySet.addAllocation(targets.color)
    residencySet.addAllocation(targets.readback)
    residencySet.commit()
    residencySet.requestResidency()
    defer { residencySet.endResidency() }

    let queue = try device.makeMTL4CommandQueue(descriptor: MTL4CommandQueueDescriptor())
    queue.addResidencySet(residencySet)

    let compiler = try device.makeCompiler(descriptor: MTL4CompilerDescriptor())
    let (pso, _) = try Metal4TestFixtures.makeUnspecializedTrianglePipeline(compiler: compiler)

    let argDesc = MTL4ArgumentTableDescriptor()
    argDesc.maxBufferBindCount = 8
    argDesc.initializeBindings = true
    let argTable = try device.makeArgumentTable(descriptor: argDesc)
    argTable.setAddress(guestRam.gpuAddress, index: 3)

    let context = TriangleDrawContext(
      device: device,
      queue: queue,
      pso: pso,
      argTable: argTable,
      guestIndexAddress: guestRam.gpuAddress + UInt64(indexOffset),
      targets: targets,
      width: width,
      height: height
    )
    try submitAndVerifyTriangle(context)
  }

  private func submitAndVerifyTriangle(_ context: TriangleDrawContext) throws {
    let allocator = try context.device.makeCommandAllocator(
      descriptor: MTL4CommandAllocatorDescriptor()
    )
    let cmdBuf = try XCTUnwrap(context.device.makeCommandBuffer())
    let sharedEvent = try XCTUnwrap(context.device.makeSharedEvent())

    cmdBuf.beginCommandBuffer(allocator: allocator)
    try Metal4TestFixtures.encodeRenderPass(cmdBuf: cmdBuf, context: context)
    try Metal4TestFixtures.encodeBarrierAndReadback(cmdBuf: cmdBuf, context: context)
    cmdBuf.endCommandBuffer()

    context.queue.commit([cmdBuf])
    context.queue.signalEvent(sharedEvent, value: 1)
    XCTAssertTrue(sharedEvent.wait(untilSignaledValue: 1, timeoutMS: 5_000))
    allocator.reset()

    let corner = Metal4TestFixtures.readPixel(
      from: context.targets.readback,
      bytesPerRow: context.targets.bytesPerRow,
      x: 1,
      y: 1
    )
    XCTAssertEqual(corner.red, 0x20)
    XCTAssertEqual(corner.green, 0x30)
    XCTAssertEqual(corner.blue, 0x40)
    XCTAssertEqual(corner.alpha, 0xFF)

    let center = Metal4TestFixtures.readPixel(
      from: context.targets.readback,
      bytesPerRow: context.targets.bytesPerRow,
      x: 32,
      y: 32
    )
    XCTAssertGreaterThanOrEqual(center.red, 50)
    XCTAssertLessThanOrEqual(center.red, 80)
    XCTAssertGreaterThanOrEqual(center.green, 50)
    XCTAssertLessThanOrEqual(center.green, 80)
    XCTAssertGreaterThanOrEqual(center.blue, 115)
    XCTAssertLessThanOrEqual(center.blue, 145)
    XCTAssertEqual(center.alpha, 0xFF)
  }
}
