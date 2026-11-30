// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation
import Metal
import XCTest

@testable import XMetalApp

// MARK: - Phase 7 Live Metal 4.1 Golden Tests (ROV, Mesh/Tess, memexport, M6 Perf KPI)

nonisolated private struct TessGoldenCase {
  let topo: UInt32
  let mode: UInt32
  let cpCount: UInt32
  let edges: SIMD4<Float>
}

nonisolated private struct MemExportCase {
  let vsPso: any MTLRenderPipelineState
  let csPso: any MTLComputePipelineState
  let vsUAddr: UInt64
  let csUAddr: UInt64
  let boneCount: Int
}

nonisolated private struct TessRunContext {
  let gpu: Phase5Harness
  let tessPso: any MTLRenderPipelineState
  let tessOff: Int
  let rtTex: any MTLTexture
  let rbBuf: any MTLBuffer
  let dim: Int
}

nonisolated private struct RectQuadGoldenCase {
  let paramAddr: UInt64
  let insideX: Int
  let insideY: Int
  let expectedR: Float
  let expectedG: Float
}

nonisolated extension EDRamGoldenTests {
  func testPhase7BundledMetallibContainsAllRovAndMeshKernels() throws {
    let gpu = try Phase5Harness()
    let names = Set(gpu.bundledLib.functionNames)
    let required = [
      "edram_rov_passthrough_vs",
      "edram_rov_om_fragment",
      "edram_rov_tile_load",
      "edram_rov_tile_load_1x",
      "edram_rov_om_imageblock_1x_fragment",
      "edram_rov_om_imageblock_1x_spec_fragment",
      "edram_rov_om_imageblock_msaa_fragment",
      "edram_rov_om_imageblock_msaa_spec_fragment",
      "edram_rov_tile_store",
      "edram_rov_tile_store_1x",
      "edram_rov_clear_compute",
      "edram_rov_resolve_color_compute",
      "edram_rov_resolve_depth_compute",
      "edram_rov_upload_depth_compute",
      "edram_rov_upload_color_compute",
      "prim_rect_quad_object",
      "prim_rect_quad_mesh",
      "prim_rect_quad_fragment",
      "prim_point_sprite_object",
      "prim_point_sprite_mesh",
      "prim_point_sprite_fragment",
      "tess_patch_object",
      "tess_patch_tri_mesh",
      "tess_patch_line_mesh",
      "tess_patch_fragment",
      "tess_memexport_kernel",
    ]
    for fnName in required {
      XCTAssertTrue(names.contains(fnName), "Missing Phase 7 kernel \(fnName) in XMetalShaders")
    }
  }

  func testPhase7Golden1TierBRovBitExactDepthAlias7e3D24FS8AndPwl() throws {
    let gpu = try Phase5Harness()
    let edramBuf = try gpu.makeBuf(10 * 1024 * 1024, shared: true)
    memset(edramBuf.contents(), 0, 10 * 1024 * 1024)

    let hdrColor = SIMD4<Float>(12.5, 4.25, 1.5, 2.0 / 3.0)
    let pwlLinear = SIMD4<Float>(0.25, 0.0625, 0.75, 1.0)
    try executeRovBitExactPass(
      gpu: gpu, edramBuf: edramBuf, hdrColor: hdrColor, pwlLinear: pwlLinear)

    let bitDiffs = countRovBitDiffs(
      rawEdram: edramBuf.contents(),
      expectedDepth: Phase7GoldenMath.packD24FS8(depth: 0.75, stencil: 0x2A),
      expected7e3: Phase7GoldenMath.pack7e3(hdrColor),
      expectedPwl: Phase7GoldenMath.packPwlRgba8(pwlLinear)
    )
    XCTAssertEqual(bitDiffs, 0, "Tier-B ROV 20e4/depth-swap/7e3/PWL must have 0 bit diffs")
  }

  func testPhase7Golden2Metal41MeshShadersRectQuadPointSpriteAndTessellation() throws {
    let gpu = try Phase5Harness()
    let dim = Phase5Harness.dim
    let rtTex = try gpu.makeTex2D(
      format: .rgba8Unorm, storage: .private, usage: [.renderTarget, .shaderRead])
    let rbBuf = try gpu.makeBuf(dim * 256, shared: true)

    try verifyRectAndQuadMeshGolden(gpu: gpu, rtTex: rtTex, rbBuf: rbBuf, dim: dim)
    try verifyPointSpriteMeshGolden(gpu: gpu, rtTex: rtTex, rbBuf: rbBuf, dim: dim)
    try verifyTessellationMeshGolden(gpu: gpu, rtTex: rtTex, rbBuf: rbBuf, dim: dim)
  }

  func testPhase7Golden3ZeroCopyUmaMemExportGpuSharedEventCpuRoundTrip() throws {
    let gpu = try Phase5Harness()
    let (vsPso, csPso) = try gpu.makeMemExportPsos()
    let boneCount = 8
    let (vsOutOff, csOutOff) = (0x80000, 0x90000)
    memset(gpu.guestBacking.advanced(by: vsOutOff), 0, boneCount * 64)
    memset(gpu.guestBacking.advanced(by: csOutOff), 0, boneCount * 64)

    let rows: [SIMD4<Float>] = [
      SIMD4(1, 0, 0, 10),
      SIMD4(0, 2, 0, 20),
      SIMD4(0, 0, 3, 30),
      SIMD4(0, 0, 0, 1),
    ]
    let delta = SIMD4<Float>(0.5, -0.25, 1.25, 0)
    let vsU = MemExportHostUniforms(
      baseDwords: UInt32(vsOutOff >> 2),
      maxElements: UInt32(boneCount * 4),
      boneCount: UInt32(boneCount),
      row0: rows[0],
      row1: rows[1],
      row2: rows[2],
      row3: rows[3],
      delta: delta
    )
    var csU = vsU
    csU.baseDwords = UInt32(csOutOff >> 2)
    let runCase = MemExportCase(
      vsPso: vsPso,
      csPso: csPso,
      vsUAddr: gpu.write(vsU, offset: 0),
      csUAddr: gpu.write(csU, offset: 256),
      boneCount: boneCount
    )
    try executeMemExportRoundTrip(gpu: gpu, runCase: runCase)

    // Zero staging buffer / zero blit: read exact big-endian floats straight out of guestBacking!
    for baseOff in [vsOutOff, csOutOff] {
      verifyMemExportMatrices(
        gpu: gpu, baseOff: baseOff, boneCount: boneCount, rows: rows, delta: delta)
    }
  }

  func testPhase7Golden4TierBRovVsTierATbdrAppleM6PerfRatio() throws {
    let gpu = try Phase5Harness()
    let (medianA, medianB) = try gpu.measureTierBVsTierARatio(
      width: 1280, height: 720, drawsPerFrame: 8)
    let ratio = medianA > 0 ? medianB / medianA : 1.0
    XCTAssertGreaterThan(medianB, 0)
    XCTAssertLessThanOrEqual(
      ratio,
      1.35,
      "Tier-B Imageblock ROV (\(medianB)ms) exceeded 1.35x Tier-A TBDR (\(medianA)ms): \(ratio)x"
    )
  }
}

// MARK: - Private Phase 7 ROV, memexport & Perf Helpers

nonisolated extension EDRamGoldenTests {
  private func executeRovBitExactPass(
    gpu: Phase5Harness,
    edramBuf: any MTLBuffer,
    hdrColor: SIMD4<Float>,
    pwlLinear: SIMD4<Float>
  ) throws {
    let clearPso = try gpu.computePso("edram_rov_clear_compute")
    let rovPso = try gpu.rovDirectPso()
    let (surfW, surfH) = (80, 16)

    let clearDepth = RovClearParams(
      w0: SIMD4(0, 0, UInt32(surfW), UInt32(surfH)),
      w1: SIMD4(0, 0x16, 0, 1),
      w2: SIMD4(0, 0xF, 0, 0),
      w3: SIMD4(0, 1, 1, Phase7GoldenMath.packD24FS8(depth: 0.5, stencil: 0x2A)),
      w4: .zero,
      clearColor: .zero
    )
    let clearDepthAddr = gpu.write(clearDepth, offset: 0)

    var drawP = RovDrawParams()
    drawP.w0 = SIMD4(0x3, 0, UInt32(surfW), UInt32(surfH))
    drawP.drawFlags = 0x5
    drawP.rt0 = RovRtParams(w0: SIMD4(8, 1, 3, 0xF), w1: .zero)
    drawP.rt1 = RovRtParams(w0: SIMD4(16, 1, 1, 0xF), w1: .zero)
    drawP.depth = RovDepthParams(w0: SIMD4(0, 1, 1, 0x46), w1: .zero)
    let drawAddr = gpu.write(drawP, offset: 512)
    let vert = RovVertex(position: SIMD4(0, 0, 0.75, 1), color0: hdrColor, color1: pwlLinear)
    let vbAddr = gpu.writeArray([vert, vert, vert], offset: 1024)

    try gpu.run { cmd in
      let comp = try XCTUnwrap(cmd.makeComputeCommandEncoder())
      gpu.argTable.setAddress(clearDepthAddr, index: 0)
      gpu.argTable.setAddress(edramBuf.gpuAddress, index: 1)
      comp.setArgumentTable(gpu.argTable)
      comp.setComputePipelineState(clearPso)
      comp.dispatchThreads(
        threadsPerGrid: MTLSize(width: surfW, height: surfH, depth: 1),
        threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1)
      )
      comp.endEncoding()

      let enc = try gpu.beginRovPass(cmd, width: surfW, height: surfH)
      enc.barrier(
        afterQueueStages: .dispatch,
        beforeStages: .fragment,
        visibilityOptions: [.device, .resourceAlias]
      )
      gpu.argTable.setAddress(drawAddr, index: 0)
      gpu.argTable.setAddress(edramBuf.gpuAddress, index: 1)
      gpu.argTable.setAddress(vbAddr, index: 2)
      enc.setArgumentTable(gpu.argTable, stages: [.vertex, .fragment])
      enc.setRenderPipelineState(rovPso)
      enc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 3)
      enc.endEncoding()
    }
  }

  private func countRovBitDiffs(
    rawEdram: UnsafeMutableRawPointer,
    expectedDepth: UInt32,
    expected7e3: UInt32,
    expectedPwl: UInt32
  ) -> Int {
    var bitDiffs = 0
    for py in 0..<UInt32(16) {
      for px in 0..<UInt32(80) {
        let depthOff = Phase7GoldenMath.edramSampleOffsetBytes(
          baseTile: 0, pitchTiles: 1, px: px, py: py, isDepth: true)
        let peerX = px < 40 ? px + 40 : px - 40
        let aliasColorOff = Phase7GoldenMath.edramSampleOffsetBytes(
          baseTile: 0, pitchTiles: 1, px: peerX, py: py, isDepth: false)
        XCTAssertEqual(depthOff, aliasColorOff)
        if rawEdram.load(fromByteOffset: aliasColorOff, as: UInt32.self) != expectedDepth {
          bitDiffs += 1
        }
        let off7e3 = Phase7GoldenMath.edramSampleOffsetBytes(
          baseTile: 8, pitchTiles: 1, px: px, py: py, isDepth: false)
        if rawEdram.load(fromByteOffset: off7e3, as: UInt32.self) != expected7e3 {
          bitDiffs += 1
        }
        let offPwl = Phase7GoldenMath.edramSampleOffsetBytes(
          baseTile: 16, pitchTiles: 1, px: px, py: py, isDepth: false)
        if rawEdram.load(fromByteOffset: offPwl, as: UInt32.self) != expectedPwl {
          bitDiffs += 1
        }
      }
    }
    return bitDiffs
  }

  private func executeMemExportRoundTrip(gpu: Phase5Harness, runCase: MemExportCase) throws {
    try gpu.run { cmd in
      let enc = try gpu.beginRovPass(cmd, width: 16, height: 16)
      gpu.argTable.setAddress(runCase.vsUAddr, index: 0)
      gpu.argTable.setAddress(gpu.guestRam.gpuAddress, index: 3)
      enc.setArgumentTable(gpu.argTable, stages: .vertex)
      enc.setRenderPipelineState(runCase.vsPso)
      enc.drawPrimitives(primitiveType: .point, vertexStart: 0, vertexCount: runCase.boneCount)
      enc.barrier(
        afterStages: .vertex,
        beforeQueueStages: .dispatch,
        visibilityOptions: [.device, .resourceAlias]
      )
      enc.endEncoding()

      let comp = try XCTUnwrap(cmd.makeComputeCommandEncoder())
      gpu.argTable.setAddress(runCase.csUAddr, index: 0)
      gpu.argTable.setAddress(gpu.guestRam.gpuAddress, index: 3)
      comp.setArgumentTable(gpu.argTable)
      comp.setComputePipelineState(runCase.csPso)
      comp.dispatchThreads(
        threadsPerGrid: MTLSize(width: runCase.boneCount, height: 1, depth: 1),
        threadsPerThreadgroup: MTLSize(width: runCase.boneCount, height: 1, depth: 1)
      )
      comp.barrier(
        afterStages: .dispatch,
        beforeQueueStages: .vertex,
        visibilityOptions: [.device, .resourceAlias]
      )
      comp.endEncoding()
    }
  }

  private func verifyMemExportMatrices(
    gpu: Phase5Harness,
    baseOff: Int,
    boneCount: Int,
    rows: [SIMD4<Float>],
    delta: SIMD4<Float>
  ) {
    for bone in 0..<boneCount {
      for row in 0..<4 {
        let expected = rows[row] + Float(bone) * delta
        let rowOff = baseOff + (bone * 16 + row * 4) * 4
        XCTAssertEqual(gpu.readGuestBeFloat(offset: rowOff + 0).bitPattern, expected.x.bitPattern)
        XCTAssertEqual(gpu.readGuestBeFloat(offset: rowOff + 4).bitPattern, expected.y.bitPattern)
        XCTAssertEqual(gpu.readGuestBeFloat(offset: rowOff + 8).bitPattern, expected.z.bitPattern)
        XCTAssertEqual(gpu.readGuestBeFloat(offset: rowOff + 12).bitPattern, expected.w.bitPattern)
      }
    }
  }

}

// MARK: - Private Phase 7 Mesh & Tessellation Golden Verification Helpers

nonisolated extension EDRamGoldenTests {
  private func seedRectQuadVertices(gpu: Phase5Harness) -> (UInt64, UInt64) {
    let rectOff = 0x10000
    let rectVerts: [(SIMD4<Float>, SIMD4<Float>)] = [
      (SIMD4(-1, 1, 0.5, 1), SIMD4(1, 0, 0, 1)),
      (SIMD4(0, 1, 0.5, 1), SIMD4(1, 0, 0, 1)),
      (SIMD4(-1, 0, 0.5, 1), SIMD4(1, 0, 0, 1)),
    ]
    for (idx, vert) in rectVerts.enumerated() {
      gpu.writeGuestBeFloat4(offset: rectOff + idx * 32 + 0, values: vert.0)
      gpu.writeGuestBeFloat4(offset: rectOff + idx * 32 + 16, values: vert.1)
    }

    let quadOff = 0x12000
    let quadVerts: [(SIMD4<Float>, SIMD4<Float>)] = [
      (SIMD4(-0.5, -0.5, 0.5, 1), SIMD4(0, 1, 0, 1)),
      (SIMD4(0.5, -0.5, 0.5, 1), SIMD4(0, 1, 0, 1)),
      (SIMD4(0.5, 0.5, 0.5, 1), SIMD4(0, 1, 0, 1)),
      (SIMD4(-0.5, 0.5, 0.5, 1), SIMD4(0, 1, 0, 1)),
    ]
    for (idx, vert) in quadVerts.enumerated() {
      gpu.writeGuestBeFloat4(offset: quadOff + idx * 32 + 0, values: vert.0)
      gpu.writeGuestBeFloat4(offset: quadOff + idx * 32 + 16, values: vert.1)
    }

    let rectParams = PrimRectQuadHostParams(
      w0: SIMD4(UInt32(rectOff), 32, 2, 0), w1: SIMD4(0, 3, 1, 0), w2: SIMD4(0xFFFF, 0, 0, 0x8))
    let quadParams = PrimRectQuadHostParams(
      w0: SIMD4(UInt32(quadOff), 32, 2, 0), w1: SIMD4(0, 4, 1, 0), w2: SIMD4(0xFFFF, 1, 0, 0x8))
    return (gpu.write(rectParams, offset: 0), gpu.write(quadParams, offset: 256))
  }

  private func verifyRectAndQuadMeshGolden(
    gpu: Phase5Harness,
    rtTex: any MTLTexture,
    rbBuf: any MTLBuffer,
    dim: Int
  ) throws {
    let rectPso = try gpu.meshPso(
      MeshPsoSpec(
        object: "prim_rect_quad_object",
        mesh: "prim_rect_quad_mesh",
        fragment: "prim_rect_quad_fragment",
        payloadLength: 528,
        maxObjectThreads: 32,
        maxMeshThreads: 32,
        maxMeshGrid: 2
      )
    )
    let (rectPAddr, quadPAddr) = seedRectQuadVertices(gpu: gpu)
    let cases = [
      RectQuadGoldenCase(
        paramAddr: rectPAddr, insideX: 24, insideY: 24, expectedR: 1, expectedG: 0),
      RectQuadGoldenCase(
        paramAddr: quadPAddr, insideX: 32, insideY: 32, expectedR: 0, expectedG: 1),
    ]
    for testCase in cases {
      try gpu.run { cmd in
        let enc = try gpu.beginPass(cmd, color: rtTex)
        gpu.argTable.setAddress(testCase.paramAddr, index: 0)
        gpu.argTable.setAddress(gpu.guestRam.gpuAddress, index: 1)
        enc.setArgumentTable(gpu.argTable, stages: [.object, .mesh, .fragment])
        enc.setRenderPipelineState(rectPso)
        enc.drawMeshThreadgroups(
          threadgroupsPerGrid: MTLSize(width: 1, height: 1, depth: 1),
          threadsPerObjectThreadgroup: MTLSize(width: 32, height: 1, depth: 1),
          threadsPerMeshThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
        enc.endEncoding()
        try gpu.readback(cmd, tex: rtTex, buf: rbBuf)
      }
      let img = gpu.readRgba(rbBuf)
      let idx = (testCase.insideY * dim + testCase.insideX) * 4
      XCTAssertEqual(img[idx + 0], testCase.expectedR, accuracy: 0.02)
      XCTAssertEqual(img[idx + 1], testCase.expectedG, accuracy: 0.02)
      let cornerIdx = (60 * dim + 60) * 4
      XCTAssertEqual(img[cornerIdx + 0], 0.0, accuracy: 0.02)
      XCTAssertEqual(img[cornerIdx + 1], 0.0, accuracy: 0.02)
    }
  }

  private func verifyPointSpriteMeshGolden(
    gpu: Phase5Harness,
    rtTex: any MTLTexture,
    rbBuf: any MTLBuffer,
    dim: Int
  ) throws {
    let ptPso = try gpu.meshPso(
      MeshPsoSpec(
        object: "prim_point_sprite_object",
        mesh: "prim_point_sprite_mesh",
        fragment: "prim_point_sprite_fragment",
        payloadLength: 400,
        maxObjectThreads: 32,
        maxMeshThreads: 32,
        maxMeshGrid: 2
      )
    )
    let ptOff = 0x14000
    gpu.writeGuestBeFloat4(offset: ptOff + 0, values: SIMD4(0, 0, 0.5, 1))
    gpu.writeGuestBeFloat4(offset: ptOff + 16, values: SIMD4(0, 0, 1, 1))

    let ptParams = PrimPointSpriteHostParams(
      w0: SIMD4(UInt32(ptOff), 32, 2, 0),
      w1: SIMD4(0, 1, 0, 0xFFFF),
      w2: SIMD4(0, 16, 32, 0x108),
      ptSize: SIMD4(16, 16, 1, 256),
      vpWidth: Float(dim),
      vpHeight: Float(dim)
    )
    let ptAddr = gpu.write(ptParams, offset: 512)

    try gpu.run { cmd in
      let enc = try gpu.beginPass(cmd, color: rtTex)
      gpu.argTable.setAddress(ptAddr, index: 0)
      gpu.argTable.setAddress(gpu.guestRam.gpuAddress, index: 1)
      enc.setArgumentTable(gpu.argTable, stages: [.object, .mesh, .fragment])
      enc.setRenderPipelineState(ptPso)
      enc.drawMeshThreadgroups(
        threadgroupsPerGrid: MTLSize(width: 1, height: 1, depth: 1),
        threadsPerObjectThreadgroup: MTLSize(width: 32, height: 1, depth: 1),
        threadsPerMeshThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
      )
      enc.endEncoding()
      try gpu.readback(cmd, tex: rtTex, buf: rbBuf)
    }
    let img = gpu.readRgba(rbBuf)
    let centerIdx = (32 * dim + 32) * 4
    XCTAssertEqual(img[centerIdx + 0], 0.5, accuracy: 0.08)
    XCTAssertEqual(img[centerIdx + 1], 0.5, accuracy: 0.08)
    let outsideIdx = (4 * dim + 4) * 4
    XCTAssertEqual(img[outsideIdx + 0], 0.0, accuracy: 0.02)
  }

  private func verifyTessellationMeshGolden(
    gpu: Phase5Harness,
    rtTex: any MTLTexture,
    rbBuf: any MTLBuffer,
    dim: Int
  ) throws {
    let tessPso = try gpu.meshPso(
      MeshPsoSpec(
        object: "tess_patch_object",
        mesh: "tess_patch_tri_mesh",
        fragment: "tess_patch_fragment",
        payloadLength: 160,
        maxObjectThreads: 32,
        maxMeshThreads: 64,
        maxMeshGrid: 16
      )
    )

    let tessOff = 0x16000
    let cps: [SIMD4<Float>] = [
      SIMD4(-0.75, -0.75, 0.5, 1),
      SIMD4(0.75, -0.75, 0.5, 1),
      SIMD4(0.75, 0.75, 0.5, 1),
      SIMD4(-0.75, 0.75, 0.5, 1),
    ]
    for (idx, pos) in cps.enumerated() {
      gpu.writeGuestBeFloat4(offset: tessOff + idx * 32 + 0, values: pos)
      gpu.writeGuestBeFloat4(offset: tessOff + idx * 32 + 16, values: SIMD4(1, 1, 0, 1))
    }

    let cases = [
      TessGoldenCase(topo: 0, mode: 0, cpCount: 3, edges: SIMD4(4, 4, 4, 4)),
      TessGoldenCase(topo: 1, mode: 1, cpCount: 4, edges: SIMD4(3.5, 3.5, 3.5, 3.5)),
      TessGoldenCase(topo: 1, mode: 2, cpCount: 4, edges: SIMD4(2, 4, 6, 8)),
    ]
    let ctx = TessRunContext(
      gpu: gpu, tessPso: tessPso, tessOff: tessOff, rtTex: rtTex, rbBuf: rbBuf, dim: dim)
    for testCase in cases {
      try runSingleTessGoldenCase(ctx: ctx, testCase: testCase)
    }
  }

  private func runSingleTessGoldenCase(ctx: TessRunContext, testCase: TessGoldenCase) throws {
    var params = TessPatchHostParams()
    params.w0 = SIMD4(UInt32(ctx.tessOff), 32, 2, 0)
    params.w1 = SIMD4(0, 1, testCase.cpCount, 0)
    params.w2 = SIMD4(testCase.topo, testCase.mode, 0, 0x20)
    params.levels = SIMD4(1, 16, 4, 0.75)
    params.edgeFactors = testCase.edges
    params.insideU = 4
    params.insideV = 4
    let pAddr = ctx.gpu.write(params, offset: 1024)

    try ctx.gpu.run { cmd in
      let enc = try ctx.gpu.beginPass(cmd, color: ctx.rtTex)
      ctx.gpu.argTable.setAddress(pAddr, index: 0)
      ctx.gpu.argTable.setAddress(ctx.gpu.guestRam.gpuAddress, index: 1)
      ctx.gpu.argTable.setAddress(ctx.gpu.scratchBuf.gpuAddress, index: 2)
      enc.setArgumentTable(ctx.gpu.argTable, stages: [.object, .mesh, .fragment])
      enc.setRenderPipelineState(ctx.tessPso)
      enc.drawMeshThreadgroups(
        threadgroupsPerGrid: MTLSize(width: 1, height: 1, depth: 1),
        threadsPerObjectThreadgroup: MTLSize(width: 32, height: 1, depth: 1),
        threadsPerMeshThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
      )
      enc.endEncoding()
      try ctx.gpu.readback(cmd, tex: ctx.rtTex, buf: ctx.rbBuf)
    }
    let img = ctx.gpu.readRgba(ctx.rbBuf)
    let sampleY = testCase.topo == 0 ? 40 : 32
    let idx = (sampleY * ctx.dim + 32) * 4
    XCTAssertEqual(img[idx + 0], 1.0, accuracy: 0.05)
    XCTAssertEqual(img[idx + 1], 1.0, accuracy: 0.05)
    XCTAssertEqual(img[idx + 2], 0.0, accuracy: 0.05)
  }
}
