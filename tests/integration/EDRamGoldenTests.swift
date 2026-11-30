// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation
import Metal
import XCTest

@testable import XMetalApp

nonisolated private struct DepthPassConfig {
  let depthTex: any MTLTexture
  let dStage: any MTLBuffer
  let sStage: any MTLBuffer
}

nonisolated private struct SamplePassConfig {
  let pso: any MTLRenderPipelineState
  let sampler: any MTLSamplerState
  let rtTex: any MTLTexture
  let rbBuf: any MTLBuffer
  let uvAddr: UInt64
}

// MARK: - Phase 5 Golden SSIM XCTest Suite (SSIM >= 0.998 across all 5 targets)

nonisolated final class EDRamGoldenTests: XCTestCase {
  func testBundledXMetalShadersMetallibContainsAllPhase5Kernels() throws {
    let gpu = try Phase5Harness()
    let names = Set(gpu.bundledLib.functionNames)
    for fnName in [
      "edram_tile_resolve_color", "edram_tile_resolve_color_rt1", "edram_tile_resolve_color_rt2",
      "edram_tile_resolve_color_rt3", "edram_resolve_depth_compute",
      "edram_resolve_depth_msaa_compute",
      "edram_resolve_depth_buffer_compute", "edram_upload_depth_compute",
      "tex_untile_blocks_to_buffer",
      "tex_untile_uncompressed_2d", "tex_untile_uncompressed_3d", "tex_decode_ctx1",
      "tex_decode_dxt3a", "tex_decode_dxt3a_as_1_1_1_1",
    ] {
      XCTAssertTrue(names.contains(fnName), "Missing \(fnName) in XMetalShaders.metallib")
    }
  }

  func testGolden1_7e3HdrProgrammableBlendAnd4xMsaaMemorylessTileResolve() throws {
    let gpu = try Phase5Harness()
    let dim = Phase5Harness.dim
    let colorTex = try gpu.makeTex2D(
      format: .rgba16Float, storage: .memoryless, usage: .renderTarget, samples: 4)
    let depthTex = try gpu.makeTex2D(
      format: .depth32Float_stencil8, storage: .memoryless, usage: .renderTarget, samples: 4)
    XCTAssertEqual(colorTex.allocatedSize, 0)
    XCTAssertEqual(depthTex.allocatedSize, 0)

    let basePso = try gpu.renderPso(
      vs: "p5_quad_vs", ps: "p5_pass_ps", format: .rgba16Float, samples: 4)
    let blendPso = try gpu.renderPso(
      vs: "p5_quad_vs", ps: "p5_7e3_add_ps", format: .rgba16Float, samples: 4)
    let tilePso = try gpu.tilePso(format: .rgba16Float, samples: 4)
    let baseVb = gpu.writeArray(
      GoldenMath.quad(bounds: SIMD4(-1, -1, 1, 1), zVal: 0.5, color: SIMD4(4, 2, 1, 1)),
      offset: 0)
    let overVb = gpu.writeArray(
      GoldenMath.quad(
        bounds: SIMD4(-0.5, -0.5, 0.5, 0.5), zVal: 0.5, color: SIMD4(12.5, 6.25, 3.5, 0.6667)),
      offset: 1024)
    let tileP = TileResolveParams(
      w0: SIMD4(0x10000, UInt32(dim), 0, 0),
      w1: SIMD4(UInt32(dim), UInt32(dim), 0, 0),
      w2: SIMD4(0x3F, 2, 6, 0),
      w3: SIMD4(1, 0, 0xF, 0)
    )
    let pAddr = gpu.write(tileP, offset: 2048)

    try gpu.run { cmd in
      let enc = try gpu.beginPass(cmd, color: colorTex, depth: depthTex)
      gpu.argTable.setAddress(baseVb, index: 0)
      enc.setArgumentTable(gpu.argTable, stages: [.vertex, .fragment])
      enc.setRenderPipelineState(basePso)
      enc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 6)
      gpu.argTable.setAddress(overVb, index: 0)
      enc.setRenderPipelineState(blendPso)
      enc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 6)
      gpu.argTable.setAddress(pAddr, index: 0)
      gpu.argTable.setAddress(gpu.guestRam.gpuAddress, index: 1)
      enc.setArgumentTable(gpu.argTable, stages: .tile)
      enc.setRenderPipelineState(tilePso)
      enc.dispatchThreadsPerTile(MTLSize(width: enc.tileWidth, height: enc.tileHeight, depth: 1))
      enc.endEncoding()
    }
    XCTAssertGreaterThanOrEqual(
      GoldenMath.eval7e3Ssim(guestBacking: gpu.guestBacking, dim: dim), 0.998)
  }

  func testGolden2_D24FS8ReversedZDepthBoundsAndComputeResolve() throws {
    let gpu = try Phase5Harness()
    let dim = Phase5Harness.dim
    let depthCfg = DepthPassConfig(
      depthTex: try gpu.makeTex2D(
        format: .depth32Float_stencil8,
        storage: .private,
        usage: [.renderTarget, .shaderRead]
      ),
      dStage: try gpu.makeBuf(dim * dim * 4),
      sStage: try gpu.makeBuf(dim * dim)
    )
    let colorTex = try gpu.makeTex2D(
      format: .rgba8Unorm, storage: .private, usage: [.renderTarget, .shaderRead])
    let rbBuf = try gpu.makeBuf(dim * 256, shared: true)

    let (refDepth, refStencil) = GoldenMath.seed20e4Depth(guestBacking: gpu.guestBacking, dim: dim)
    let upPso = try gpu.computePso("edram_upload_depth_compute")
    let resPso = try gpu.computePso("edram_resolve_depth_buffer_compute")
    let drawPso = try gpu.renderPso(vs: "p5_quad_vs", ps: "p5_pass_ps", format: .rgba8Unorm)
    let upAddr = gpu.writeDepthParams(base: 0x20000, offset: 0)
    let resAddr = gpu.writeDepthParams(base: 0x30000, offset: 256)
    let vbAddr = gpu.writeArray(
      GoldenMath.quad(bounds: SIMD4(-1, -1, 1, 1), zVal: 0.85, color: SIMD4(0.2, 0.9, 0.4, 1)),
      offset: 1024
    )
    let dsDesc = MTLDepthStencilDescriptor()
    dsDesc.depthCompareFunction = .greaterEqual
    dsDesc.isDepthWriteEnabled = false
    let dss = try XCTUnwrap(gpu.device.makeDepthStencilState(descriptor: dsDesc))

    try gpu.run { cmd in
      try encodeDepthUpload(cmd, gpu: gpu, pso: upPso, pAddr: upAddr, cfg: depthCfg)
      let enc = try gpu.beginPass(
        cmd,
        color: colorTex,
        depth: depthCfg.depthTex,
        clearColor: MTLClearColorMake(0.9, 0.1, 0.1, 1),
        loadDepth: true
      )
      enc.barrier(
        afterQueueStages: .blit, beforeStages: [.vertex, .fragment], visibilityOptions: .device)
      enc.setDepthStencilState(dss)
      enc.setDepthTestBounds(0.25...0.75)
      gpu.argTable.setAddress(vbAddr, index: 0)
      enc.setArgumentTable(gpu.argTable, stages: [.vertex, .fragment])
      enc.setRenderPipelineState(drawPso)
      enc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 6)
      enc.endEncoding()
      try gpu.readback(cmd, tex: colorTex, buf: rbBuf)
      try encodeDepthResolve(cmd, gpu: gpu, pso: resPso, pAddr: resAddr, cfg: depthCfg)
    }
    verifyDepthAndBounds(gpu: gpu, rbBuf: rbBuf, refDepth: refDepth, refStencil: refStencil)
  }

  func testGolden3_4xMsaaCustomXenosSamplePositions() throws {
    let gpu = try Phase5Harness()
    let dim = Phase5Harness.dim
    let colorTex = try gpu.makeTex2D(
      format: .rgba8Unorm, storage: .memoryless, usage: .renderTarget, samples: 4)
    XCTAssertEqual(colorTex.allocatedSize, 0)

    let drawPso = try gpu.renderPso(
      vs: "p5_quad_vs", ps: "p5_pass_ps", format: .rgba8Unorm, samples: 4)
    let tilePso = try gpu.tilePso(format: .rgba8Unorm, samples: 4)
    let edgeX = (32.5 / Float(dim)) * 2.0 - 1.0
    let vbAddr = gpu.writeArray(
      GoldenMath.quad(bounds: SIMD4(-1, -1, edgeX, 1), zVal: 0.5, color: SIMD4(1, 1, 1, 1)),
      offset: 0
    )
    let specs = [(0x40000, 6, 1024), (0x50000, 0, 1280), (0x60000, 2, 1536)]
    let pAddrs = specs.map { base, sel, off in
      gpu.write(
        TileResolveParams(
          w0: SIMD4(UInt32(base), UInt32(dim), 0, 0),
          w1: SIMD4(UInt32(dim), UInt32(dim), 0, 0),
          w2: SIMD4(0x06, 0, UInt32(sel), 0)
        ),
        offset: off
      )
    }

    try gpu.run { cmd in
      let enc = try gpu.beginPass(cmd, color: colorTex)
      gpu.argTable.setAddress(vbAddr, index: 0)
      enc.setArgumentTable(gpu.argTable, stages: [.vertex, .fragment])
      enc.setRenderPipelineState(drawPso)
      enc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 6)
      enc.setRenderPipelineState(tilePso)
      for addr in pAddrs {
        gpu.argTable.setAddress(addr, index: 0)
        gpu.argTable.setAddress(gpu.guestRam.gpuAddress, index: 1)
        enc.setArgumentTable(gpu.argTable, stages: .tile)
        enc.dispatchThreadsPerTile(MTLSize(width: enc.tileWidth, height: enc.tileHeight, depth: 1))
      }
      enc.endEncoding()
    }
    verifyMsaaPositions(gpu: gpu, dim: dim)
  }

  func testGolden4_Ctx1Dxt3aBc5ComputeUntileAndMinLod() throws {
    let gpu = try Phase5Harness()
    let dim = Phase5Harness.dim
    let refs = seedTiledTextures(gpu: gpu, dim: dim)
    let ctx1Tex = try gpu.makeTex2D(
      format: .rgba8Unorm, storage: .private, usage: [.shaderRead, .shaderWrite])
    let dxt3aTex = try gpu.makeTex2D(
      format: .r8Unorm, storage: .private, usage: [.shaderRead, .shaderWrite])
    let bc5Tex = try gpu.makeTex2D(format: .bc5_rgUnorm, storage: .private, usage: .shaderRead)
    let ctx1View = gpu.viewPool.setTextureView(texture: ctx1Tex, index: 0)
    let dxt3aWrite = gpu.viewPool.setTextureView(texture: dxt3aTex, index: 1)
    let dxt3aRead = gpu.makeSwizzleView(
      tex: dxt3aTex,
      swizzle: MTLTextureSwizzleChannels(red: .red, green: .red, blue: .red, alpha: .red),
      slot: 2
    )
    let bc5Read = gpu.makeSwizzleView(
      tex: bc5Tex,
      swizzle: MTLTextureSwizzleChannels(red: .red, green: .green, blue: .zero, alpha: .one),
      slot: 3
    )
    try runTextureUntileKernels(
      gpu: gpu, ctx1View: ctx1View, dxt3aWrite: dxt3aWrite, bc5Tex: bc5Tex)

    let smpDesc = MTLSamplerDescriptor()
    smpDesc.supportArgumentBuffers = true
    let cfg = SamplePassConfig(
      pso: try gpu.renderPso(vs: "p5_quad_vs", ps: "p5_tex_ps", format: .rgba8Unorm),
      sampler: try XCTUnwrap(gpu.device.makeSamplerState(descriptor: smpDesc)),
      rtTex: try gpu.makeTex2D(
        format: .rgba8Unorm, storage: .private, usage: [.renderTarget, .shaderRead]),
      rbBuf: try gpu.makeBuf(dim * 256, shared: true),
      uvAddr: gpu.writeArray(
        [
          SIMD4<Float>(-1, -1, 0.5, 1), SIMD4(0, 1, 0, 1), SIMD4(1, -1, 0.5, 1), SIMD4(1, 1, 0, 1),
          SIMD4(1, 1, 0.5, 1), SIMD4(1, 0, 0, 1), SIMD4(-1, -1, 0.5, 1), SIMD4(0, 1, 0, 1),
          SIMD4(1, 1, 0.5, 1), SIMD4(1, 0, 0, 1), SIMD4(-1, 1, 0.5, 1), SIMD4(0, 0, 0, 1),
        ],
        offset: 0
      )
    )
    for (view, ref) in [(ctx1View, refs.ctx1), (dxt3aRead, refs.dxt3a), (bc5Read, refs.bc5)] {
      let got = try sampleQuad(gpu: gpu, view: view, cfg: cfg)
      XCTAssertGreaterThanOrEqual(GoldenMath.ssim(got, ref, dim: dim, channels: 4), 0.998)
    }
    try verifyMinLod(gpu: gpu, cfg: cfg)
  }

  func testGolden5_ReadOnlyRgb32FloatTextureBufferVFetch() throws {
    let gpu = try Phase5Harness()
    let dim = Phase5Harness.dim
    let drawPso = try gpu.renderPso(
      vs: "p5_rgb32f_vfetch_vs", ps: "p5_pass_ps", format: .rgba8Unorm)
    let rtTex = try gpu.makeTex2D(
      format: .rgba8Unorm, storage: .private, usage: [.renderTarget, .shaderRead])
    let rbBuf = try gpu.makeBuf(dim * 256, shared: true)

    let packed: [Float] = [
      -0.75, -0.75, 0.5, 1, 0, 0, 0.75, -0.75, 0.5, 0, 1, 0, 0.75, 0.75, 0.5, 0, 0, 1,
      -0.75, -0.75, 0.5, 1, 0, 0, 0.75, 0.75, 0.5, 0, 0, 1, -0.75, 0.75, 0.5, 1, 1, 0,
    ]
    packed.withUnsafeBytes { raw in
      if let base = raw.baseAddress {
        memcpy(gpu.guestBacking.advanced(by: 0xA0000), base, raw.count)
      }
    }
    let tbDesc = MTLTextureDescriptor()
    tbDesc.textureType = .typeTextureBuffer
    tbDesc.pixelFormat = .rgb32Float
    tbDesc.width = 12
    tbDesc.storageMode = .shared
    tbDesc.hazardTrackingMode = .untracked
    tbDesc.usage = .shaderRead
    let align = max(gpu.device.minimumLinearTextureAlignment(for: .rgb32Float), 16)
    let rgbView = gpu.viewPool.setTextureView(
      buffer: gpu.guestRam,
      descriptor: tbDesc,
      offset: 0xA0000,
      bytesPerRow: ((12 * 12) + align - 1) & ~(align - 1),
      index: 20
    )

    try gpu.run { cmd in
      let enc = try gpu.beginPass(
        cmd, color: rtTex, clearColor: MTLClearColorMake(0.1, 0.1, 0.2, 1))
      gpu.argTable.setTexture(rgbView, index: 32)
      enc.setArgumentTable(gpu.argTable, stages: [.vertex, .fragment])
      enc.setRenderPipelineState(drawPso)
      enc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 6)
      enc.endEncoding()
      try gpu.readback(cmd, tex: rtTex, buf: rbBuf)
    }
    XCTAssertGreaterThanOrEqual(
      GoldenMath.evalRgbVfetchSsim(got: gpu.readRgba(rbBuf), dim: dim), 0.998)
  }
}

// MARK: - Private Golden Reference & Dispatch Helpers

nonisolated extension EDRamGoldenTests {
  private func encodeDepthUpload(
    _ cmd: any MTL4CommandBuffer,
    gpu: Phase5Harness,
    pso: any MTLComputePipelineState,
    pAddr: UInt64,
    cfg: DepthPassConfig
  ) throws {
    let dim = Phase5Harness.dim
    let grid = MTLSize(width: dim, height: dim, depth: 1)
    let origin = MTLOrigin(x: 0, y: 0, z: 0)
    let comp = try XCTUnwrap(cmd.makeComputeCommandEncoder())
    gpu.argTable.setAddress(pAddr, index: 0)
    gpu.argTable.setAddress(gpu.guestRam.gpuAddress, index: 1)
    gpu.argTable.setAddress(cfg.dStage.gpuAddress, index: 2)
    gpu.argTable.setAddress(cfg.sStage.gpuAddress, index: 3)
    comp.setArgumentTable(gpu.argTable)
    comp.setComputePipelineState(pso)
    comp.dispatchThreads(
      threadsPerGrid: grid, threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
    comp.barrier(
      afterEncoderStages: .dispatch, beforeEncoderStages: .blit, visibilityOptions: .device)
    comp.copy(
      sourceBuffer: cfg.dStage,
      sourceOffset: 0,
      sourceBytesPerRow: dim * 4,
      sourceBytesPerImage: 0,
      sourceSize: grid,
      destinationTexture: cfg.depthTex,
      destinationSlice: 0,
      destinationLevel: 0,
      destinationOrigin: origin,
      options: .depthFromDepthStencil
    )
    comp.copy(
      sourceBuffer: cfg.sStage,
      sourceOffset: 0,
      sourceBytesPerRow: dim,
      sourceBytesPerImage: 0,
      sourceSize: grid,
      destinationTexture: cfg.depthTex,
      destinationSlice: 0,
      destinationLevel: 0,
      destinationOrigin: origin,
      options: .stencilFromDepthStencil
    )
    comp.endEncoding()
  }

  private func encodeDepthResolve(
    _ cmd: any MTL4CommandBuffer,
    gpu: Phase5Harness,
    pso: any MTLComputePipelineState,
    pAddr: UInt64,
    cfg: DepthPassConfig
  ) throws {
    let dim = Phase5Harness.dim
    let grid = MTLSize(width: dim, height: dim, depth: 1)
    let origin = MTLOrigin(x: 0, y: 0, z: 0)
    let comp = try XCTUnwrap(cmd.makeComputeCommandEncoder())
    comp.copy(
      sourceTexture: cfg.depthTex,
      sourceSlice: 0,
      sourceLevel: 0,
      sourceOrigin: origin,
      sourceSize: grid,
      destinationBuffer: cfg.dStage,
      destinationOffset: 0,
      destinationBytesPerRow: dim * 4,
      destinationBytesPerImage: 0,
      options: .depthFromDepthStencil
    )
    comp.copy(
      sourceTexture: cfg.depthTex,
      sourceSlice: 0,
      sourceLevel: 0,
      sourceOrigin: origin,
      sourceSize: grid,
      destinationBuffer: cfg.sStage,
      destinationOffset: 0,
      destinationBytesPerRow: dim,
      destinationBytesPerImage: 0,
      options: .stencilFromDepthStencil
    )
    comp.barrier(
      afterEncoderStages: .blit, beforeEncoderStages: .dispatch, visibilityOptions: .device)
    gpu.argTable.setAddress(pAddr, index: 0)
    gpu.argTable.setAddress(cfg.dStage.gpuAddress, index: 1)
    gpu.argTable.setAddress(cfg.sStage.gpuAddress, index: 2)
    gpu.argTable.setAddress(gpu.guestRam.gpuAddress, index: 3)
    comp.setArgumentTable(gpu.argTable)
    comp.setComputePipelineState(pso)
    comp.dispatchThreads(
      threadsPerGrid: grid, threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
    comp.endEncoding()
  }

  private func verifyDepthAndBounds(
    gpu: Phase5Harness,
    rbBuf: any MTLBuffer,
    refDepth: [Float],
    refStencil: [UInt8]
  ) {
    let dim = Phase5Harness.dim
    var gotDepth = [Float](repeating: 0, count: dim * dim)
    var refColor = [Float](repeating: 0, count: dim * dim * 4)
    var exactStencil = 0
    for py in 0..<dim {
      for px in 0..<dim {
        let off = GoldenMath.tiledOffset2D(
          x: UInt32(px), y: UInt32(py), widthBlocks: UInt32(dim), bpb: 4)
        let raw = gpu.guestBacking.advanced(by: 0x30000).load(fromByteOffset: off, as: UInt32.self)
        let word = GoldenMath.swap32(raw, endian: 2)
        gotDepth[py * dim + px] = GoldenMath.from20e4(word >> 8)
        if UInt8(word & 0xFF) == refStencil[py * dim + px] { exactStencil += 1 }
        let pass = refDepth[py * dim + px] >= 0.25 && refDepth[py * dim + px] <= 0.75
        let idx = (py * dim + px) * 4
        let rgb: SIMD4<Float> = pass ? SIMD4(0.2, 0.9, 0.4, 1) : SIMD4(0.9, 0.1, 0.1, 1)
        (refColor[idx], refColor[idx + 1], refColor[idx + 2], refColor[idx + 3]) = (
          rgb.x, rgb.y, rgb.z, rgb.w
        )
      }
    }
    XCTAssertEqual(exactStencil, dim * dim)
    XCTAssertGreaterThanOrEqual(GoldenMath.ssim(gotDepth, refDepth, dim: dim, channels: 1), 0.9999)
    XCTAssertGreaterThanOrEqual(
      GoldenMath.ssim(gpu.readRgba(rbBuf), refColor, dim: dim, channels: 4), 0.998)
  }

  private func verifyMsaaPositions(gpu: Phase5Harness, dim: Int) {
    let edgeOff = (32 * dim + 32) * 4
    let byteAt: (Int) -> UInt8 = {
      gpu.guestBacking.advanced(by: $0).load(fromByteOffset: edgeOff, as: UInt8.self)
    }
    XCTAssertEqual(byteAt(0x50000), 255)
    XCTAssertEqual(byteAt(0x60000), 0)
    XCTAssertTrue((126...129).contains(byteAt(0x40000)))

    let avgPtr = gpu.guestBacking.advanced(by: 0x40000).bindMemory(
      to: UInt8.self, capacity: dim * dim * 4)
    var gpuImg = [Float](repeating: 0, count: dim * dim * 4)
    var refImg = [Float](repeating: 0, count: dim * dim * 4)
    for py in 0..<dim {
      for px in 0..<dim {
        let idx = (py * dim + px) * 4
        for ch in 0..<4 { gpuImg[idx + ch] = Float(avgPtr[idx + ch]) / 255.0 }
        let cov: Float = px < 32 ? 1.0 : (px == 32 ? 0.5 : 0.0)
        (refImg[idx], refImg[idx + 1], refImg[idx + 2], refImg[idx + 3]) = (cov, cov, cov, 1.0)
      }
    }
    XCTAssertGreaterThanOrEqual(GoldenMath.ssim(gpuImg, refImg, dim: dim, channels: 4), 0.998)
  }

  private func writeBePair(_ ptr: UnsafeMutableRawPointer, off: Int, w0: UInt32, w1: UInt32) {
    ptr.storeBytes(of: GoldenMath.swap32(w0, endian: 1), toByteOffset: off, as: UInt32.self)
    ptr.storeBytes(of: GoldenMath.swap32(w1, endian: 1), toByteOffset: off + 4, as: UInt32.self)
  }

  private func seedTiledTextures(gpu: Phase5Harness, dim: Int) -> TextureGoldenRefs {
    let bw = dim / 4
    var refs = (
      ctx1: [Float](repeating: 0, count: dim * dim * 4),
      dxt3a: [Float](repeating: 0, count: dim * dim * 4),
      bc5: [Float](repeating: 0, count: dim * dim * 4)
    )
    for by in 0..<bw {
      for bx in 0..<bw {
        let w0 =
          UInt32(20 + bx * 14) | (UInt32(30 + by * 12) << 8)
          | (UInt32(240 - bx * 10) << 16) | (UInt32(220 - by * 10) << 24)
        let w1 = 0xE4B1_D239 ^ (UInt32(bx + by * 17) &* 0x0101_0101)
        let off8 = GoldenMath.tiledOffset2D(
          x: UInt32(bx), y: UInt32(by), widthBlocks: UInt32(bw), bpb: 8)
        writeBePair(gpu.guestBacking.advanced(by: 0x70000), off: off8, w0: w0, w1: w1)
        let rBlk = UInt64(240 - bx * 4) | (UInt64(16 + by * 4) << 8) | (0x0000_FAC6_8812_3456 << 16)
        let gBlk = UInt64(232 - by * 4) | (UInt64(24 + bx * 4) << 8) | (0x0000_1234_56FA_C688 << 16)
        var dxtWords = SIMD2<UInt32>.zero
        for ly in 0..<4 {
          for lx in 0..<4 {
            let idx = ((by * 4 + ly) * dim + (bx * 4 + lx)) * 4
            let rg = GoldenMath.decodeCtx1(w0, w1, lx: UInt32(lx), ly: UInt32(ly))
            (refs.ctx1[idx], refs.ctx1[idx + 1], refs.ctx1[idx + 3]) = (rg.x, rg.y, 1)
            let nib = UInt32((bx + lx + by * 2 + ly) & 0xF)
            dxtWords[ly >> 1] |= nib << ((ly & 1) * 16 + lx * 4)
            for ch in 0..<4 { refs.dxt3a[idx + ch] = Float(nib) / 15.0 }
            refs.bc5[idx] = GoldenMath.decodeBc4(rBlk, lx: UInt32(lx), ly: UInt32(ly))
            refs.bc5[idx + 1] = GoldenMath.decodeBc4(gBlk, lx: UInt32(lx), ly: UInt32(ly))
            refs.bc5[idx + 3] = 1
          }
        }
        writeBePair(
          gpu.guestBacking.advanced(by: 0x80000), off: off8, w0: dxtWords.x, w1: dxtWords.y)
        let off16 = GoldenMath.tiledOffset2D(
          x: UInt32(bx), y: UInt32(by), widthBlocks: UInt32(bw), bpb: 16)
        let bc5Ptr = gpu.guestBacking.advanced(by: 0x90000)
        writeBePair(
          bc5Ptr, off: off16, w0: UInt32(truncatingIfNeeded: rBlk), w1: UInt32(rBlk >> 32))
        writeBePair(
          bc5Ptr, off: off16 + 8, w0: UInt32(truncatingIfNeeded: gBlk), w1: UInt32(gBlk >> 32))
      }
    }
    return TextureGoldenRefs(ctx1: refs.ctx1, dxt3a: refs.dxt3a, bc5: refs.bc5)
  }

  private func runTextureUntileKernels(
    gpu: Phase5Harness,
    ctx1View: MTLResourceID,
    dxt3aWrite: MTLResourceID,
    bc5Tex: any MTLTexture
  ) throws {
    let dim = Phase5Harness.dim
    let bw = dim / 4
    let bcStage = try gpu.makeBuf(bw * bw * 16)
    let ctx1Pso = try gpu.computePso("tex_decode_ctx1")
    let dxt3aPso = try gpu.computePso("tex_decode_dxt3a")
    let bcPso = try gpu.computePso("tex_untile_blocks_to_buffer")
    let dW1 = SIMD4<UInt32>(UInt32(dim), 1, 1, 1)
    let c1Addr = gpu.write(
      TexDecodeParams(w0: SIMD4(0x70000, 32, 32, UInt32(dim)), w1: dW1), offset: 1024)
    let d3Addr = gpu.write(
      TexDecodeParams(w0: SIMD4(0x80000, 32, 32, UInt32(dim)), w1: dW1), offset: 1280)
    let bcP = TexUntileParams(
      w0: SIMD4(0x90000, 32, 32, UInt32(bw)),
      w1: SIMD4(UInt32(bw), 1, 16, 4),
      w2: SIMD4(0, 1, UInt32(bw * 16), UInt32(bw * bw * 16)),
      w3: SIMD4(1, 0, 0, 0)
    )
    let bcAddr = gpu.write(bcP, offset: 1536)

    try gpu.run { cmd in
      let comp = try XCTUnwrap(cmd.makeComputeCommandEncoder())
      let grid = MTLSize(width: bw, height: bw, depth: 1)
      let tg = MTLSize(width: 8, height: 8, depth: 1)
      gpu.argTable.setAddress(c1Addr, index: 0)
      gpu.argTable.setAddress(gpu.guestRam.gpuAddress, index: 1)
      gpu.argTable.setTexture(ctx1View, index: 0)
      comp.setArgumentTable(gpu.argTable)
      comp.setComputePipelineState(ctx1Pso)
      comp.dispatchThreads(threadsPerGrid: grid, threadsPerThreadgroup: tg)
      gpu.argTable.setAddress(d3Addr, index: 0)
      gpu.argTable.setTexture(dxt3aWrite, index: 0)
      comp.setComputePipelineState(dxt3aPso)
      comp.dispatchThreads(threadsPerGrid: grid, threadsPerThreadgroup: tg)
      gpu.argTable.setAddress(bcAddr, index: 0)
      gpu.argTable.setAddress(bcStage.gpuAddress, index: 2)
      comp.setComputePipelineState(bcPso)
      comp.dispatchThreads(threadsPerGrid: grid, threadsPerThreadgroup: tg)
      comp.barrier(
        afterEncoderStages: .dispatch,
        beforeEncoderStages: .blit,
        visibilityOptions: .device
      )
      gpu.copyBufToTex(comp, buf: bcStage, offset: 0, rowBytes: bw * 16, tex: bc5Tex)
      comp.endEncoding()
    }
  }

  private func sampleQuad(
    gpu: Phase5Harness,
    view: MTLResourceID,
    cfg: SamplePassConfig
  ) throws -> [Float] {
    try gpu.run { cmd in
      let enc = try gpu.beginPass(cmd, color: cfg.rtTex)
      gpu.argTable.setAddress(cfg.uvAddr, index: 0)
      gpu.argTable.setTexture(view, index: 0)
      gpu.argTable.setSamplerState(cfg.sampler.gpuResourceID, index: 0)
      enc.setArgumentTable(gpu.argTable, stages: [.vertex, .fragment])
      enc.setRenderPipelineState(cfg.pso)
      enc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 6)
      enc.endEncoding()
      try gpu.readback(cmd, tex: cfg.rtTex, buf: cfg.rbBuf)
    }
    return gpu.readRgba(cfg.rbBuf)
  }

  private func verifyMinLod(gpu: Phase5Harness, cfg: SamplePassConfig) throws {
    let dim = Phase5Harness.dim
    let mipTex = try gpu.makeTex2D(
      format: .rgba8Unorm, storage: .private, usage: .shaderRead, mips: true)
    let colors: [UInt32] = [0xFF00_00FF, 0xFF00_FF00, 0xFFFF_0000]
    try gpu.run { cmd in
      let comp = try XCTUnwrap(cmd.makeComputeCommandEncoder())
      var bufOff = 2048
      for level in 0..<3 {
        let side = dim >> level
        _ = gpu.writeArray([UInt32](repeating: colors[level], count: side * side), offset: bufOff)
        gpu.copyBufToTex(
          comp, buf: gpu.scratchBuf, offset: bufOff, rowBytes: side * 4, tex: mipTex, level: level)
        bufOff += ((side * side * 4) + 255) & ~255
      }
      comp.endEncoding()
    }
    for lod in 0..<3 {
      let vd = MTLTextureViewDescriptor()
      vd.pixelFormat = .rgba8Unorm
      vd.textureType = .type2D
      vd.levelRange = 0..<mipTex.mipmapLevelCount
      vd.sliceRange = 0..<1
      vd.minLOD = Float(lod)
      let lodView = gpu.viewPool.setTextureView(texture: mipTex, descriptor: vd, index: 10 + lod)
      let sampled = try sampleQuad(gpu: gpu, view: lodView, cfg: cfg)
      XCTAssertEqual(sampled[(32 * dim + 32) * 4 + lod], 1.0, accuracy: 0.01)
    }
  }
}
