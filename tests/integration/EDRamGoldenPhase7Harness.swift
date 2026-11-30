// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation
import Metal
import XCTest

@testable import XMetalApp

// MARK: - Phase 7 Host Parameter Mirrors (matching shaders/edram & shaders/primitives)

nonisolated struct RovRtParams {
  var w0 = SIMD4<UInt32>(0, 1, 0, 0xF)  // base, pitchTiles, fmt, writeMask
  var w1 = SIMD4<UInt32>.zero  // blendControl, expBias, subOffX, subOffY
}

nonisolated struct RovDepthParams {
  var w0 = SIMD4<UInt32>.zero  // base, pitchTiles, depthFmt, depthControl
  var w1 = SIMD4<UInt32>.zero  // stencilRefMask, stencilRefMaskBf, subOffX, subOffY
  var boundsMin: Float = 0
  var boundsMax: Float = 1
  var flags: UInt32 = 0
  var reserved: UInt32 = 0
}

nonisolated struct RovDrawParams {
  var w0 = SIMD4<UInt32>(1, 0, 80, 16)  // rtMask, msaa, width, height
  var colorControl: UInt32 = 0
  var alphaRef: Float = 0
  var alphaToMaskOffsets: UInt32 = 0xE4
  var drawFlags: UInt32 = 0
  var blendConstant = SIMD4<Float>.zero
  var w3 = SIMD4<UInt32>.zero  // winOffX, winOffY, scLeft, scTop
  var w4 = SIMD4<UInt32>.zero  // scRight, scBottom, r0, r1
  var rt0 = RovRtParams()
  var rt1 = RovRtParams()
  var rt2 = RovRtParams()
  var rt3 = RovRtParams()
  var depth = RovDepthParams()
}

nonisolated struct RovVertex {
  var position = SIMD4<Float>(0, 0, 0.5, 1)
  var color0 = SIMD4<Float>(0, 0, 0, 1)
  var color1 = SIMD4<Float>(0, 0, 0, 1)
  var color2 = SIMD4<Float>(0, 0, 0, 1)
  var color3 = SIMD4<Float>(0, 0, 0, 1)
}

nonisolated struct RovClearParams {
  var w0 = SIMD4<UInt32>(0, 0, 80, 16)  // rectX, rectY, rectW, rectH
  var w1 = SIMD4<UInt32>.zero  // msaa, flags, colorBase, colorPitch
  var w2 = SIMD4<UInt32>(0, 0xF, 0, 0)  // colorFmt, colorWriteMask, rawLo, rawHi
  var w3 = SIMD4<UInt32>.zero  // depthBase, depthPitch, depthFmt, depthRawWord
  var w4 = SIMD4<UInt32>.zero  // cSubX, cSubY, dSubX, dSubY
  var clearColor = SIMD4<Float>.zero
}

nonisolated struct PrimRectQuadHostParams {
  var w0 = SIMD4<UInt32>.zero  // vbBase, vbStride, vbEndian, ibBase
  var w1 = SIMD4<UInt32>.zero  // ibEndian, indexCount, primCount, baseVertex
  var w2 = SIMD4<UInt32>.zero  // resetIdx, topology, diagConv, flags
  var w3 = SIMD4<UInt32>(0, 16, 32, 48)  // posOff, colOff, uvOff, extraOff
  var vpWidth: Float = 64
  var vpHeight: Float = 64
  var reserved0: UInt32 = 0
  var reserved1: UInt32 = 0
  var defaultColor = SIMD4<Float>(1, 1, 1, 1)
}

nonisolated struct PrimPointSpriteHostParams {
  var w0 = SIMD4<UInt32>.zero  // vbBase, vbStride, vbEndian, ibBase
  var w1 = SIMD4<UInt32>.zero  // ibEndian, pointCount, baseVertex, resetIdx
  var w2 = SIMD4<UInt32>(0, 16, 32, 0)  // posOff, colOff, psizeOff, flags
  var ptSize = SIMD4<Float>(16, 16, 1, 256)  // widthPx, heightPx, minPx, maxPx
  var vpWidth: Float = 64
  var vpHeight: Float = 64
  var reserved0: UInt32 = 0
  var reserved1: UInt32 = 0
  var defaultColor = SIMD4<Float>(1, 1, 1, 1)
}

nonisolated struct TessPatchHostParams {
  var w0 = SIMD4<UInt32>.zero  // vbBase, vbStride, vbEndian, ibBase
  var w1 = SIMD4<UInt32>.zero  // ibEndian, patchCount, cpPerPatch, baseVertex
  var w2 = SIMD4<UInt32>.zero  // patchTopo, tessMode, evalMode, flags
  var w3 = SIMD4<UInt32>(0, 16, 32, 16)  // posOff, normOff, uvOff, colOff
  var levels = SIMD4<Float>(1, 16, 1, 0.75)  // min, max, uniform, phongAlpha
  var edgeFactors = SIMD4<Float>(1, 1, 1, 1)
  var insideU: Float = 1
  var insideV: Float = 1
  var adaptiveBase: UInt32 = 0
  var adaptiveEndian: UInt32 = 0
  var memexport = SIMD4<UInt32>.zero  // base, stride, endian, maxVerts
  var defaultColor = SIMD4<Float>(1, 1, 1, 1)
}

nonisolated struct MemExportHostUniforms {
  var baseDwords: UInt32
  var maxElements: UInt32
  var boneCount: UInt32
  var reserved: UInt32 = 0
  var row0: SIMD4<Float>
  var row1: SIMD4<Float>
  var row2: SIMD4<Float>
  var row3: SIMD4<Float>
  var delta: SIMD4<Float>
}

// MARK: - Phase 7 Bit-Exact CPU Reference Math

nonisolated enum Phase7GoldenMath {
  static func edramSampleOffsetBytes(
    baseTile: UInt32,
    pitchTiles: UInt32,
    px: UInt32,
    py: UInt32,
    isDepth: Bool
  ) -> Int {
    let tileX = px / 80
    let tileY = py / 16
    let localX = px - tileX * 80
    let localY = py - tileY * 16
    let tileIdx = (baseTile + tileY * pitchTiles + tileX) & 2047
    let col = isDepth ? (localX < 40 ? localX + 40 : localX - 40) : localX
    return Int(tileIdx * 5120 + (localY * 80 + col) * 4)
  }

  static func linearToPwlGamma(_ value: Float) -> Float {
    let clamped = min(max(value, 0), 1)
    if clamped < 0.0625 {
      return clamped * 4.0
    }
    if clamped < 0.125 {
      return 0.25 + (clamped - 0.0625) * 2.0
    }
    if clamped < 0.5 {
      return 0.375 + (clamped - 0.125)
    }
    return 0.75 + (clamped - 0.5) * 0.5
  }

  static func packUnorm8(_ rgba: SIMD4<Float>) -> UInt32 {
    func quant(_ value: Float) -> UInt32 {
      UInt32(min(max(value, 0), 1) * 255.0 + 0.5) & 0xFF
    }
    return quant(rgba.x) | (quant(rgba.y) << 8) | (quant(rgba.z) << 16) | (quant(rgba.w) << 24)
  }

  static func packPwlRgba8(_ rgba: SIMD4<Float>) -> UInt32 {
    packUnorm8(
      SIMD4(
        linearToPwlGamma(rgba.x),
        linearToPwlGamma(rgba.y),
        linearToPwlGamma(rgba.z),
        rgba.w
      )
    )
  }

  static func pack7e3(_ rgba: SIMD4<Float>) -> UInt32 {
    let rBits = GoldenMath.to7e3(rgba.x)
    let gBits = GoldenMath.to7e3(rgba.y)
    let bBits = GoldenMath.to7e3(rgba.z)
    let aBits = UInt32(min(max(rgba.w, 0), 1) * 3.0 + 0.5) & 3
    return rBits | (gBits << 10) | (bBits << 20) | (aBits << 30)
  }

  static func packD24FS8(depth: Float, stencil: UInt8) -> UInt32 {
    (GoldenMath.to20e4(depth) << 8) | UInt32(stencil)
  }
}

// MARK: - Inline Metal 4.1 Zero-Copy UMA memexport Test Shader

nonisolated private let kPhase7MemExportMsl41 = """
  #include <metal_stdlib>
  using namespace metal;
  struct MemExpUniforms {
    uint base_dwords;
    uint max_elements;
    uint bone_count;
    uint reserved;
    float4 row0;
    float4 row1;
    float4 row2;
    float4 row3;
    float4 delta;
  };
  inline uint p7_bswap32(uint v) {
    return ((v & 0x000000FFu) << 24u) | ((v & 0x0000FF00u) << 8u) |
           ((v & 0x00FF0000u) >> 8u) | ((v & 0xFF000000u) >> 24u);
  }
  inline void p7_write_be4(device uint* guest_ram, uint base_dwords, uint elem_idx, float4 v) {
    uint off = base_dwords + elem_idx * 4u;
    uint4 bits = as_type<uint4>(v);
    guest_ram[off + 0u] = p7_bswap32(bits.x);
    guest_ram[off + 1u] = p7_bswap32(bits.y);
    guest_ram[off + 2u] = p7_bswap32(bits.z);
    guest_ram[off + 3u] = p7_bswap32(bits.w);
  }
  vertex void p7_memexport_vs(
      uint vid [[vertex_id]],
      constant MemExpUniforms& u [[buffer(0)]],
      device uint* guest_ram [[buffer(3)]]) {
    if (vid < u.bone_count && (vid * 4u + 3u) < u.max_elements) {
      float f = float(vid);
      p7_write_be4(guest_ram, u.base_dwords, vid * 4u + 0u, u.row0 + f * u.delta);
      p7_write_be4(guest_ram, u.base_dwords, vid * 4u + 1u, u.row1 + f * u.delta);
      p7_write_be4(guest_ram, u.base_dwords, vid * 4u + 2u, u.row2 + f * u.delta);
      p7_write_be4(guest_ram, u.base_dwords, vid * 4u + 3u, u.row3 + f * u.delta);
    }
  }
  kernel void p7_memexport_cs(
      uint tid [[thread_position_in_grid]],
      constant MemExpUniforms& u [[buffer(0)]],
      device uint* guest_ram [[buffer(3)]]) {
    if (tid < u.bone_count && (tid * 4u + 3u) < u.max_elements) {
      float f = float(tid);
      p7_write_be4(guest_ram, u.base_dwords, tid * 4u + 0u, u.row0 + f * u.delta);
      p7_write_be4(guest_ram, u.base_dwords, tid * 4u + 1u, u.row1 + f * u.delta);
      p7_write_be4(guest_ram, u.base_dwords, tid * 4u + 2u, u.row2 + f * u.delta);
      p7_write_be4(guest_ram, u.base_dwords, tid * 4u + 3u, u.row3 + f * u.delta);
    }
  }
  """

// MARK: - Phase 7 Harness Extensions on Phase5Harness

nonisolated extension Phase5Harness {
  func makeTex2DCustom(
    width: Int,
    height: Int,
    format: MTLPixelFormat,
    storage: MTLStorageMode,
    usage: MTLTextureUsage
  ) throws -> any MTLTexture {
    let desc = MTLTextureDescriptor()
    desc.textureType = .type2D
    desc.pixelFormat = format
    desc.width = width
    desc.height = height
    desc.sampleCount = 1
    desc.mipmapLevelCount = 1
    desc.storageMode = storage
    desc.hazardTrackingMode = .untracked
    desc.usage = usage
    if storage == .private && format != .depth32Float_stencil8 {
      desc.compressionType = .lossless
    }
    let tex = try XCTUnwrap(device.makeTexture(descriptor: desc))
    if storage != .memoryless {
      residencySet.addAllocation(tex)
      residencySet.commit()
    }
    return tex
  }

  func makeMemExportLibrary() throws -> any MTLLibrary {
    let opts = MTLCompileOptions()
    opts.languageVersion = .version4_1
    opts.mathMode = .safe
    opts.floatingPointConversionRoundingMode = .toNearestEven
    opts.preserveInvariance = true
    let desc = MTL4LibraryDescriptor()
    desc.source = kPhase7MemExportMsl41
    desc.options = opts
    return try compiler.makeLibrary(descriptor: desc)
  }

  func rovDirectPso() throws -> any MTLRenderPipelineState {
    let vsFn = MTL4LibraryFunctionDescriptor()
    vsFn.library = bundledLib
    vsFn.name = "edram_rov_passthrough_vs"
    let fsFn = MTL4LibraryFunctionDescriptor()
    fsFn.library = bundledLib
    fsFn.name = "edram_rov_om_fragment"
    let desc = MTL4RenderPipelineDescriptor()
    desc.vertexFunctionDescriptor = vsFn
    desc.fragmentFunctionDescriptor = fsFn
    desc.isRasterizationEnabled = true
    desc.rasterSampleCount = 1
    desc.colorAttachmentMappingState = .identity
    return try compiler.makeRenderPipelineState(descriptor: desc)
  }

  func rovImageblock1xSpecPso(constants: [UInt32]) throws -> any MTLRenderPipelineState {
    let vsFn = MTL4LibraryFunctionDescriptor()
    vsFn.library = bundledLib
    vsFn.name = "edram_rov_passthrough_vs"
    let baseFsFn = MTL4LibraryFunctionDescriptor()
    baseFsFn.library = bundledLib
    baseFsFn.name = "edram_rov_om_imageblock_1x_spec_fragment"
    let fcValues = MTLFunctionConstantValues()
    constants.withUnsafeBytes { raw in
      if let base = raw.baseAddress {
        fcValues.setConstantValues(base, type: .uint, range: 0..<constants.count)
      }
    }
    let specFsFn = MTL4SpecializedFunctionDescriptor()
    specFsFn.functionDescriptor = baseFsFn
    specFsFn.constantValues = fcValues
    let desc = MTL4RenderPipelineDescriptor()
    desc.vertexFunctionDescriptor = vsFn
    desc.fragmentFunctionDescriptor = specFsFn
    desc.isRasterizationEnabled = true
    desc.rasterSampleCount = 1
    desc.colorAttachmentMappingState = .identity
    return try compiler.makeRenderPipelineState(descriptor: desc)
  }

  func rovTilePso(isStore: Bool, singleSample: Bool = false) throws -> any MTLRenderPipelineState {
    let fn = MTL4LibraryFunctionDescriptor()
    fn.library = bundledLib
    if singleSample {
      fn.name = isStore ? "edram_rov_tile_store_1x" : "edram_rov_tile_load_1x"
    } else {
      fn.name = isStore ? "edram_rov_tile_store" : "edram_rov_tile_load"
    }
    let desc = MTL4TileRenderPipelineDescriptor()
    desc.tileFunctionDescriptor = fn
    desc.rasterSampleCount = 1
    desc.threadgroupSizeMatchesTileSize = true
    return try compiler.makeRenderPipelineState(descriptor: desc)
  }
}

nonisolated struct MeshPsoSpec {
  let object: String
  let mesh: String
  let fragment: String
  let payloadLength: Int
  let maxObjectThreads: Int
  let maxMeshThreads: Int
  let maxMeshGrid: Int
}

nonisolated extension Phase5Harness {
  func meshPso(_ spec: MeshPsoSpec) throws -> any MTLRenderPipelineState {
    let objFn = MTL4LibraryFunctionDescriptor()
    objFn.library = bundledLib
    objFn.name = spec.object
    let meshFn = MTL4LibraryFunctionDescriptor()
    meshFn.library = bundledLib
    meshFn.name = spec.mesh
    let fragFn = MTL4LibraryFunctionDescriptor()
    fragFn.library = bundledLib
    fragFn.name = spec.fragment

    let desc = MTL4MeshRenderPipelineDescriptor()
    desc.objectFunctionDescriptor = objFn
    desc.meshFunctionDescriptor = meshFn
    desc.fragmentFunctionDescriptor = fragFn
    desc.maxTotalThreadsPerObjectThreadgroup = spec.maxObjectThreads
    desc.maxTotalThreadsPerMeshThreadgroup = spec.maxMeshThreads
    desc.payloadMemoryLength = spec.payloadLength
    desc.maxTotalThreadgroupsPerMeshGrid = spec.maxMeshGrid
    desc.rasterSampleCount = 1
    desc.isRasterizationEnabled = true
    desc.colorAttachmentMappingState = .inherited
    desc.colorAttachments[0].pixelFormat = .rgba8Unorm
    desc.colorAttachments[0].blendingState = .disabled
    return try compiler.makeRenderPipelineState(descriptor: desc)
  }

  func makeMemExportPsos() throws -> (
    vs: any MTLRenderPipelineState, cs: any MTLComputePipelineState
  ) {
    let memLib = try makeMemExportLibrary()
    let vsFn = MTL4LibraryFunctionDescriptor()
    vsFn.library = memLib
    vsFn.name = "p7_memexport_vs"
    let vsDesc = MTL4RenderPipelineDescriptor()
    vsDesc.vertexFunctionDescriptor = vsFn
    vsDesc.isRasterizationEnabled = false
    vsDesc.rasterSampleCount = 1
    vsDesc.colorAttachmentMappingState = .identity
    let vsPso = try compiler.makeRenderPipelineState(descriptor: vsDesc)

    let csFn = MTL4LibraryFunctionDescriptor()
    csFn.library = memLib
    csFn.name = "p7_memexport_cs"
    let csDesc = MTL4ComputePipelineDescriptor()
    csDesc.computeFunctionDescriptor = csFn
    let csPso = try compiler.makeComputePipelineState(descriptor: csDesc)
    return (vsPso, csPso)
  }

  func beginTierABenchPass(
    _ cmd: any MTL4CommandBuffer,
    color: any MTLTexture,
    depth: any MTLTexture,
    tileDim: Int = 32
  ) throws -> any MTL4RenderCommandEncoder {
    let rp = MTL4RenderPassDescriptor()
    rp.renderTargetWidth = color.width
    rp.renderTargetHeight = color.height
    rp.tileWidth = tileDim
    rp.tileHeight = tileDim
    rp.supportColorAttachmentMapping = true
    rp.colorAttachments[0].texture = color
    rp.colorAttachments[0].loadAction = .clear
    rp.colorAttachments[0].storeAction = .store
    rp.depthAttachment.texture = depth
    rp.depthAttachment.loadAction = .clear
    rp.depthAttachment.storeAction = .store
    rp.stencilAttachment.texture = depth
    rp.stencilAttachment.loadAction = .clear
    rp.stencilAttachment.storeAction = .store
    let enc = try XCTUnwrap(cmd.makeRenderCommandEncoder(descriptor: rp))
    let map = MTLLogicalToPhysicalColorAttachmentMap()
    map[0] = 0
    enc.setColorAttachmentMap(map)
    return enc
  }

  private func makeAlwaysWriteDepthState() throws -> any MTLDepthStencilState {
    let dsDesc = MTLDepthStencilDescriptor()
    dsDesc.depthCompareFunction = .always
    dsDesc.isDepthWriteEnabled = true
    return try XCTUnwrap(device.makeDepthStencilState(descriptor: dsDesc))
  }

  private func writeBenchResolveParams(width: Int, height: Int) -> UInt64 {
    let resolveP = TileResolveParams(
      w0: SIMD4(0, UInt32(width), 0, 0),
      w1: SIMD4(UInt32(width), UInt32(height), 0, 0),
      w2: SIMD4(0x3F, 2, 0, 0),
      w3: SIMD4(1, 0, 0xF, 0),
      clearColor: .zero
    )
    return write(resolveP, offset: 512)
  }

  private func makeTierABenchRunner(
    width: Int,
    height: Int,
    drawsPerFrame: Int
  ) throws -> () throws -> Double {
    let tierAColor = try makeTex2DCustom(
      width: width, height: height, format: .rgba16Float, storage: .private, usage: .renderTarget)
    let tierADepth = try makeTex2DCustom(
      width: width,
      height: height,
      format: .depth32Float_stencil8,
      storage: .private,
      usage: .renderTarget
    )
    let tierAPso = try renderPso(
      vs: "p5_quad_vs", ps: "p5_7e3_add_ps", format: .rgba16Float, samples: 1)
    let depthState = try makeAlwaysWriteDepthState()
    let resolvePso = try tilePso(format: .rgba16Float, samples: 1)
    let tileDim = resolvePso.maxTotalThreadsPerThreadgroup >= 1024 ? 32 : 16
    let resolveBufBytes = ((width + 31) & ~31) * ((height + 31) & ~31) * 4 + 65_536
    let resolveBuf = try makeBuf(resolveBufBytes, shared: false)
    let resolveAddr = writeBenchResolveParams(width: width, height: height)
    let quadAddr = writeArray(
      GoldenMath.quad(bounds: SIMD4(-1, -1, 1, 1), zVal: 0.5, color: SIMD4(0.25, 0.5, 0.75, 0.5)),
      offset: 0
    )
    return {
      let start = CFAbsoluteTimeGetCurrent()
      try self.run { cmd in
        let enc = try self.beginTierABenchPass(
          cmd, color: tierAColor, depth: tierADepth, tileDim: tileDim)
        enc.setDepthStencilState(depthState)
        self.argTable.setAddress(quadAddr, index: 0)
        enc.setArgumentTable(self.argTable, stages: [.vertex, .fragment])
        enc.setRenderPipelineState(tierAPso)
        for _ in 0..<drawsPerFrame {
          enc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 6)
        }
        self.argTable.setAddress(resolveAddr, index: 0)
        self.argTable.setAddress(resolveBuf.gpuAddress, index: 1)
        enc.setArgumentTable(self.argTable, stages: .tile)
        enc.setRenderPipelineState(resolvePso)
        enc.dispatchThreadsPerTile(MTLSize(width: enc.tileWidth, height: enc.tileHeight, depth: 1))
        enc.endEncoding()
      }
      return (CFAbsoluteTimeGetCurrent() - start) * 1000.0
    }
  }

  private func makeTierBBenchRunner(
    width: Int,
    height: Int,
    drawsPerFrame: Int
  ) throws -> () throws -> Double {
    let edramPriv = try makeBuf(10 * 1024 * 1024, shared: false)
    let rovImgPso = try rovImageblock1xSpecPso(constants: [3, 0xFF, 0x8706, 0xF, 1, 0x76, 0, 0])
    let tileLoadPso = try rovTilePso(isStore: false, singleSample: true)
    let tileStorePso = try rovTilePso(isStore: true, singleSample: true)
    let tileDim =
      (tileLoadPso.maxTotalThreadsPerThreadgroup >= 1024
        && tileStorePso.maxTotalThreadsPerThreadgroup >= 1024) ? 32 : 16
    var rovP = RovDrawParams()
    rovP.w0 = SIMD4(1, 0, UInt32(width), UInt32(height))
    rovP.drawFlags = 0x15
    rovP.rt0 = RovRtParams(w0: SIMD4(0, 16, 3, 0xF), w1: SIMD4(0x8706, 0, 0, 0))
    rovP.depth = RovDepthParams(w0: SIMD4(720, 16, 1, 0x76), w1: .zero)
    let rovPAddr = write(rovP, offset: 1024)
    let rovVert = RovVertex(position: SIMD4(0, 0, 0.5, 1), color0: SIMD4(0.25, 0.5, 0.75, 0.5))
    let rovVbAddr = writeArray([rovVert, rovVert, rovVert], offset: 2048)
    return {
      let start = CFAbsoluteTimeGetCurrent()
      try self.run { cmd in
        let ibLen = max(16, rovImgPso.imageblockSampleLength)
        let enc = try self.beginRovPass(
          cmd, width: width, height: height, imageblockSampleLength: ibLen, tileDim: tileDim)
        self.argTable.setAddress(rovPAddr, index: 0)
        self.argTable.setAddress(edramPriv.gpuAddress, index: 1)
        self.argTable.setAddress(rovVbAddr, index: 2)
        enc.setArgumentTable(self.argTable, stages: [.tile, .vertex, .fragment])
        let tileSize = MTLSize(width: enc.tileWidth, height: enc.tileHeight, depth: 1)
        enc.setRenderPipelineState(tileLoadPso)
        enc.dispatchThreadsPerTile(tileSize)
        enc.setRenderPipelineState(rovImgPso)
        for _ in 0..<drawsPerFrame {
          enc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 3)
        }
        enc.setRenderPipelineState(tileStorePso)
        enc.dispatchThreadsPerTile(tileSize)
        enc.endEncoding()
      }
      return (CFAbsoluteTimeGetCurrent() - start) * 1000.0
    }
  }

  func measureTierBVsTierARatio(
    width: Int,
    height: Int,
    drawsPerFrame: Int
  ) throws -> (medianA: Double, medianB: Double) {
    let runTierA = try makeTierABenchRunner(
      width: width, height: height, drawsPerFrame: drawsPerFrame)
    let runTierB = try makeTierBBenchRunner(
      width: width, height: height, drawsPerFrame: drawsPerFrame)
    for _ in 0..<5 {
      _ = try runTierA()
      _ = try runTierB()
    }
    var timesA: [Double] = []
    var timesB: [Double] = []
    for _ in 0..<25 {
      timesA.append(try runTierA())
      timesB.append(try runTierB())
    }
    timesA.sort()
    timesB.sort()
    return (timesA[timesA.count / 2], timesB[timesB.count / 2])
  }
}

nonisolated extension Phase5Harness {

  func beginRovPass(
    _ cmd: any MTL4CommandBuffer,
    width: Int,
    height: Int,
    imageblockSampleLength: Int = 0,
    tileDim: Int = 16
  ) throws -> any MTL4RenderCommandEncoder {
    let rp = MTL4RenderPassDescriptor()
    rp.renderTargetWidth = width
    rp.renderTargetHeight = height
    rp.defaultRasterSampleCount = 1
    rp.supportColorAttachmentMapping = false
    if imageblockSampleLength > 0 {
      rp.tileWidth = tileDim
      rp.tileHeight = tileDim
      rp.imageblockSampleLength = imageblockSampleLength
    }
    let enc = try XCTUnwrap(cmd.makeRenderCommandEncoder(descriptor: rp))
    enc.setViewport(
      MTLViewport(
        originX: 0,
        originY: 0,
        width: Double(width),
        height: Double(height),
        znear: 0,
        zfar: 1
      )
    )
    return enc
  }

  func writeGuestBeFloat4(offset: Int, values: SIMD4<Float>) {
    let dst = guestBacking.advanced(by: offset)
    dst.storeBytes(of: values.x.bitPattern.byteSwapped, toByteOffset: 0, as: UInt32.self)
    dst.storeBytes(of: values.y.bitPattern.byteSwapped, toByteOffset: 4, as: UInt32.self)
    dst.storeBytes(of: values.z.bitPattern.byteSwapped, toByteOffset: 8, as: UInt32.self)
    dst.storeBytes(of: values.w.bitPattern.byteSwapped, toByteOffset: 12, as: UInt32.self)
  }

  func readGuestBeFloat(offset: Int) -> Float {
    let raw = guestBacking.load(fromByteOffset: offset, as: UInt32.self).byteSwapped
    return Float(bitPattern: raw)
  }
}
