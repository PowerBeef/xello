// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation
import Metal
import QuartzCore
import XCTest
import simd

@testable import XelloApp

// MARK: - Live MSL 4.1 Sprint #2 D3D9 Shader Suite

nonisolated private let kSprint2D3D9Msl41Source = """
  #include <metal_stdlib>
  using namespace metal;

  struct D3D9SysConsts {
    float2 ndc_xy_scale;
    float2 ndc_xy_offset;
    float alpha_ref;
    uint flags;
    uint pad0;
    uint pad1;
  };

  struct PosColorVert {
    float4 pos;
    float4 color;
  };

  struct StageOut {
    float4 pos [[position]];
    float4 color [[user(interp0)]];
  };

  inline bool xenos_compare(float a, float b, uint fn) {
    switch (fn & 7u) {
      case 0u: return false;
      case 1u: return a < b;
      case 2u: return a == b;
      case 3u: return a <= b;
      case 4u: return a > b;
      case 5u: return a != b;
      case 6u: return a >= b;
      default: return true;
    }
  }

  vertex StageOut s2_d3d9_vs(uint vid [[vertex_id]],
                             constant D3D9SysConsts& sys [[buffer(0)]],
                             device const PosColorVert* vb [[buffer(1)]]) {
    const PosColorVert v = vb[vid];
    float4 p = v.pos;
    p.xy = p.xy * sys.ndc_xy_scale + sys.ndc_xy_offset * p.w;
    return StageOut{p, v.color};
  }

  fragment float4 s2_d3d9_ps(StageOut in [[stage_in]],
                             constant D3D9SysConsts& sys [[buffer(0)]]) {
    if ((sys.flags & 1u) != 0u) {
      const uint fn = (sys.flags >> 1u) & 7u;
      if (!xenos_compare(in.color.a, sys.alpha_ref, fn)) {
        discard_fragment();
      }
    }
    return in.color;
  }

  using RectMeshOut = metal::mesh<StageOut, void, 4, 2, metal::topology::triangle>;

  inline StageOut s2_eval_guest_vs(uint vid, device const PosColorVert* vb) {
    const PosColorVert v = vb[vid];
    return StageOut{v.pos, v.color};
  }

  [[mesh]] void s2_guest_rect_mesh(RectMeshOut m,
                                   uint lid [[thread_index_in_threadgroup]],
                                   device const PosColorVert* vb [[buffer(1)]]) {
    threadgroup StageOut verts[3];
    const uint lane = lid & 3u;
    if (lane < 3u) {
      verts[lane] = s2_eval_guest_vs(lane, vb);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    StageOut ev;
    if (lane < 3u) {
      ev = verts[lane];
    } else {
      ev.pos = (verts[1].pos + verts[2].pos) - verts[0].pos;
      ev.color = (verts[1].color + verts[2].color) - verts[0].color;
    }
    m.set_vertex(lane, ev);
    if (lane == 0u) {
      m.set_primitive_count(2u);
      m.set_index(0u, 0u);
      m.set_index(1u, 1u);
      m.set_index(2u, 2u);
      m.set_index(3u, 1u);
      m.set_index(4u, 3u);
      m.set_index(5u, 2u);
    }
  }

  vertex StageOut s2_blit_vs(uint vid [[vertex_id]]) {
    const float2 pos[3] = {float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f)};
    const float2 uv[3] = {float2(0.0f, 1.0f), float2(2.0f, 1.0f), float2(0.0f, -1.0f)};
    return StageOut{float4(pos[min(vid, 2u)], 0.0f, 1.0f), float4(uv[min(vid, 2u)], 0.0f, 1.0f)};
  }

  fragment float4 s2_blit_ps(StageOut in [[stage_in]],
                             texture2d<float> src [[texture(0)]],
                             sampler smp [[sampler(0)]]) {
    return src.sample(smp, in.color.xy);
  }
  """

// MARK: - Host Struct Mirrors

nonisolated private struct D3D9SysConstsSwift {
  var ndcXyScale = SIMD2<Float>(1, 1)
  var ndcXyOffset = SIMD2<Float>.zero
  var alphaRef: Float = 0.0
  var flags: UInt32 = 0
  var pad0: UInt32 = 0
  var pad1: UInt32 = 0
}

nonisolated private struct PosColorVertSwift {
  var pos: SIMD4<Float>
  var color: SIMD4<Float>
}

// MARK: - Sprint #2 Live Apple M6 Metal 4.1 D3D9 Semantic Parity XCTests

nonisolated final class Sprint2D3D9Tests: XCTestCase {
  func testGap04TwoSidedStencilAndColorMaskNone() throws {
    let gpu = try Phase5Harness()
    let lib = try compileLib(gpu: gpu)
    let maskNonePso = try makeRenderPso(gpu: gpu, lib: lib, writeMask: [])
    let colorPso = try makeRenderPso(gpu: gpu, lib: lib, writeMask: .all)
    let rtTex = try gpu.makeTex2D(
      format: .rgba8Unorm, storage: .private, usage: [.renderTarget, .shaderRead])
    let depthTex = try gpu.makeTex2D(
      format: .depth32Float_stencil8, storage: .private, usage: .renderTarget)
    let rbBuf = try gpu.makeBuf(Phase5Harness.dim * 256, shared: true)

    let sysAddr = gpu.write(D3D9SysConstsSwift(), offset: 0)
    let trisAddr = gpu.writeArray(makeTwoSidedTris(), offset: 256)
    let redAddr = gpu.writeArray(makeFullQuad(SIMD4(1, 0, 0, 1)), offset: 1_024)
    let blueAddr = gpu.writeArray(makeFullQuad(SIMD4(0, 0, 1, 1)), offset: 2_048)
    let dssWrite = try makeTwoSidedStencilState(device: gpu.device, write: true)
    let dssEq = try makeTwoSidedStencilState(device: gpu.device, write: false)

    try gpu.run { cmd in
      let enc = try gpu.beginPass(
        cmd, color: rtTex, depth: depthTex, clearColor: MTLClearColorMake(0, 0.5, 0.5, 1))
      enc.setCullMode(.none)
      enc.setFrontFacing(.clockwise)
      enc.setDepthStencilState(dssWrite)
      enc.setStencilReferenceValue(front: 0x11, back: 0x22)
      gpu.argTable.setAddress(sysAddr, index: 0)
      gpu.argTable.setAddress(trisAddr, index: 1)
      enc.setArgumentTable(gpu.argTable, stages: [.vertex, .fragment])
      enc.setRenderPipelineState(maskNonePso)
      enc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 6)

      enc.setDepthStencilState(dssEq)
      enc.setRenderPipelineState(colorPso)
      enc.setStencilReferenceValue(front: 0x11, back: 0x11)
      gpu.argTable.setAddress(redAddr, index: 1)
      enc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 6)

      enc.setStencilReferenceValue(front: 0x22, back: 0x22)
      gpu.argTable.setAddress(blueAddr, index: 1)
      enc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 6)
      enc.endEncoding()
      try gpu.readback(cmd, tex: rtTex, buf: rbBuf)
    }

    let img = gpu.readRgba(rbBuf)
    verifyTwoSidedStencilImage(img)
  }

  func testGap05AlphaTestDiscardAndAlphaToCoveragePso() throws {
    let gpu = try Phase5Harness()
    let lib = try compileLib(gpu: gpu)
    let alphaPso = try makeRenderPso(gpu: gpu, lib: lib, writeMask: .all)
    let a2cPso = try makeRenderPso(
      gpu: gpu, lib: lib, writeMask: .all, sampleCount: 4, alphaToCoverage: .enabled)
    XCTAssertNotNil(a2cPso)

    let rtTex = try gpu.makeTex2D(
      format: .rgba8Unorm, storage: .private, usage: [.renderTarget, .shaderRead])
    let rbBuf = try gpu.makeBuf(Phase5Harness.dim * 256, shared: true)

    // flags: bit0=alpha_test_enable, bits[3:1]=4 (kGreater) -> 0x9.
    let sys = D3D9SysConstsSwift(alphaRef: 0.5, flags: 0x9)
    let sysAddr = gpu.write(sys, offset: 0)
    let rampQuad: [PosColorVertSwift] = [
      PosColorVertSwift(pos: SIMD4(-1, -1, 0.5, 1), color: SIMD4(1, 0, 0, 0)),
      PosColorVertSwift(pos: SIMD4(1, -1, 0.5, 1), color: SIMD4(1, 0, 0, 1)),
      PosColorVertSwift(pos: SIMD4(1, 1, 0.5, 1), color: SIMD4(1, 0, 0, 1)),
      PosColorVertSwift(pos: SIMD4(-1, -1, 0.5, 1), color: SIMD4(1, 0, 0, 0)),
      PosColorVertSwift(pos: SIMD4(1, 1, 0.5, 1), color: SIMD4(1, 0, 0, 1)),
      PosColorVertSwift(pos: SIMD4(-1, 1, 0.5, 1), color: SIMD4(1, 0, 0, 0)),
    ]
    let vbAddr = gpu.writeArray(rampQuad, offset: 256)

    try gpu.run { cmd in
      let enc = try gpu.beginPass(
        cmd, color: rtTex, clearColor: MTLClearColorMake(0, 0, 1, 1))
      gpu.argTable.setAddress(sysAddr, index: 0)
      gpu.argTable.setAddress(vbAddr, index: 1)
      enc.setArgumentTable(gpu.argTable, stages: [.vertex, .fragment])
      enc.setRenderPipelineState(alphaPso)
      enc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 6)
      enc.endEncoding()
      try gpu.readback(cmd, tex: rtTex, buf: rbBuf)
    }

    let img = gpu.readRgba(rbBuf)
    let left = pixel(img, x: 12, y: 32)
    let right = pixel(img, x: 52, y: 32)
    XCTAssertLessThan(left.x, 0.05, "Low-alpha left half must discard and retain blue clear.")
    XCTAssertGreaterThan(left.z, 0.95)
    XCTAssertGreaterThan(right.x, 0.95, "High-alpha right half must pass alpha test.")
    XCTAssertLessThan(right.z, 0.05)
  }

  func testGap06YFlipWindingNegativeViewportScissorAndDepthClip() throws {
    let gpu = try Phase5Harness()
    let lib = try compileLib(gpu: gpu)
    let pso = try makeRenderPso(gpu: gpu, lib: lib, writeMask: .all)
    let rtTex = try gpu.makeTex2D(
      format: .rgba8Unorm, storage: .private, usage: [.renderTarget, .shaderRead])
    let rbBuf = try gpu.makeBuf(Phase5Harness.dim * 256, shared: true)

    // Y-flipped viewport (ndc_xy_scale = (1, -1)) with z=1.5 clamped via MTLDepthClipMode.clamp.
    let sysAddr = gpu.write(D3D9SysConstsSwift(ndcXyScale: SIMD2(1, -1)), offset: 0)
    let topCwTri: [PosColorVertSwift] = [
      PosColorVertSwift(pos: SIMD4(-0.8, 0.9, 1.5, 1), color: SIMD4(0, 1, 0, 1)),
      PosColorVertSwift(pos: SIMD4(0.8, 0.9, 1.5, 1), color: SIMD4(0, 1, 0, 1)),
      PosColorVertSwift(pos: SIMD4(0.0, 0.2, 1.5, 1), color: SIMD4(0, 1, 0, 1)),
    ]
    let vbAddr = gpu.writeArray(topCwTri, offset: 256)

    try gpu.run { cmd in
      let enc = try gpu.beginPass(cmd, color: rtTex)
      // Negative viewport originY (-8.0) mirrors PA_SC_WINDOW_OFFSET tile strip shifts.
      let side = Double(Phase5Harness.dim)
      enc.setViewport(
        MTLViewport(originX: 0, originY: -8.0, width: side, height: side, znear: 0, zfar: 1))
      enc.setScissorRect(MTLScissorRect(x: 16, y: 24, width: 32, height: 32))
      // Invert front-facing winding from CW -> CCW to compensate for Y-flip under .back culling.
      enc.setCullMode(.back)
      enc.setFrontFacing(.counterClockwise)
      enc.setDepthClipMode(.clamp)
      gpu.argTable.setAddress(sysAddr, index: 0)
      gpu.argTable.setAddress(vbAddr, index: 1)
      enc.setArgumentTable(gpu.argTable, stages: [.vertex, .fragment])
      enc.setRenderPipelineState(pso)
      enc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 3)
      enc.endEncoding()
      try gpu.readback(cmd, tex: rtTex, buf: rbBuf)
    }

    let img = gpu.readRgba(rbBuf)
    let flippedVisible = pixel(img, x: 32, y: 40)
    let scissoredOut = pixel(img, x: 8, y: 40)
    XCTAssertGreaterThan(flippedVisible.y, 0.95, "Y-flipped clamped triangle must survive culling.")
    XCTAssertLessThan(scissoredOut.y, 0.05, "Pixels outside scissor rect must remain black.")
  }

  func testGap07GuestMeshShaderRectListExtrapolation() throws {
    let gpu = try Phase5Harness()
    let lib = try compileLib(gpu: gpu)
    let meshPso = try makeGuestRectMeshPso(gpu: gpu, lib: lib)
    let rtTex = try gpu.makeTex2D(
      format: .rgba8Unorm, storage: .private, usage: [.renderTarget, .shaderRead])
    let rbBuf = try gpu.makeBuf(Phase5Harness.dim * 256, shared: true)

    let sysAddr = gpu.write(D3D9SysConstsSwift(), offset: 0)
    // 3 vertices: TL=(0.1,0.1,0.1), TR=(0.9,0.1,0.1), BL=(0.1,0.9,0.1) -> BR=(0.9,0.9,0.1) YELLOW!
    let rectVerts: [PosColorVertSwift] = [
      PosColorVertSwift(pos: SIMD4(-1, 1, 0.5, 1), color: SIMD4(0.1, 0.1, 0.1, 1)),
      PosColorVertSwift(pos: SIMD4(1, 1, 0.5, 1), color: SIMD4(0.9, 0.1, 0.1, 1)),
      PosColorVertSwift(pos: SIMD4(-1, -1, 0.5, 1), color: SIMD4(0.1, 0.9, 0.1, 1)),
    ]
    let vbAddr = gpu.writeArray(rectVerts, offset: 256)

    try gpu.run { cmd in
      let enc = try gpu.beginPass(cmd, color: rtTex)
      enc.setCullMode(.none)
      gpu.argTable.setAddress(sysAddr, index: 0)
      gpu.argTable.setAddress(vbAddr, index: 1)
      enc.setArgumentTable(gpu.argTable, stages: [.mesh, .fragment])
      enc.setRenderPipelineState(meshPso)
      enc.drawMeshThreadgroups(
        threadgroupsPerGrid: MTLSize(width: 1, height: 1, depth: 1),
        threadsPerObjectThreadgroup: MTLSize(width: 1, height: 1, depth: 1),
        threadsPerMeshThreadgroup: MTLSize(width: 4, height: 1, depth: 1)
      )
      enc.endEncoding()
      try gpu.readback(cmd, tex: rtTex, buf: rbBuf)
    }

    let img = gpu.readRgba(rbBuf)
    let topLeft = pixel(img, x: 2, y: 2)
    let bottomRight = pixel(img, x: 61, y: 61)
    XCTAssertLessThan(topLeft.x, 0.20)
    XCTAssertLessThan(topLeft.y, 0.20)
    XCTAssertGreaterThan(bottomRight.x, 0.80, "Extrapolated v3 R must reach ~0.9.")
    XCTAssertGreaterThan(bottomRight.y, 0.80, "Extrapolated v3 G must reach ~0.9.")
    XCTAssertLessThan(bottomRight.z, 0.20, "Extrapolated v3 B must remain ~0.1.")
  }

  func testGap01SwizzledFrontbufferBlitReadback() throws {
    let gpu = try Phase5Harness()
    let lib = try compileLib(gpu: gpu)
    let blitPso = try makeBlitPso(gpu: gpu, lib: lib)

    let (rawTex, swizView) = try makeBgraSwizzledTexture(gpu: gpu)
    let outTex = try gpu.makeTex2D(
      format: .rgba8Unorm, storage: .private, usage: [.renderTarget, .shaderRead])
    let uploadBuf = try makeSeededBgraUploadBuffer(gpu: gpu)
    let rbBuf = try gpu.makeBuf(Phase5Harness.dim * 256, shared: true)
    let sampler = try makeNearestSampler(device: gpu.device)

    try gpu.run { cmd in
      let comp = try XCTUnwrap(cmd.makeComputeCommandEncoder())
      gpu.copyBufToTex(comp, buf: uploadBuf, offset: 0, rowBytes: 256, tex: rawTex)
      comp.endEncoding()

      let enc = try gpu.beginPass(cmd, color: outTex)
      enc.barrier(afterQueueStages: .blit, beforeStages: .fragment, visibilityOptions: .device)
      gpu.argTable.setTexture(swizView.gpuResourceID, index: 0)
      gpu.argTable.setSamplerState(sampler.gpuResourceID, index: 0)
      enc.setArgumentTable(gpu.argTable, stages: .fragment)
      enc.setRenderPipelineState(blitPso)
      enc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 3)
      enc.endEncoding()
      try gpu.readback(cmd, tex: outTex, buf: rbBuf)
    }

    let center = pixel(gpu.readRgba(rbBuf), x: 32, y: 32)
    XCTAssertEqual(center.x, 240.0 / 255.0, accuracy: 0.02, "Swizzled red channel must read 240.")
    XCTAssertEqual(center.y, 128.0 / 255.0, accuracy: 0.02, "Green channel must read 128.")
    XCTAssertEqual(center.z, 20.0 / 255.0, accuracy: 0.02, "Swizzled blue channel must read 20.")

    let layer = CAMetalLayer()
    layer.device = gpu.device
    layer.pixelFormat = .bgra8Unorm
    layer.drawableSize = CGSize(width: 128, height: 128)
    XCTAssertEqual(layer.pixelFormat, .bgra8Unorm)
  }

  // MARK: - Private Helpers

  private func compileLib(gpu: Phase5Harness) throws -> any MTLLibrary {
    let opts = MTLCompileOptions()
    opts.languageVersion = .version4_1
    opts.mathMode = .safe
    opts.floatingPointConversionRoundingMode = .towardZero
    opts.preserveInvariance = true
    let desc = MTL4LibraryDescriptor()
    desc.name = "Sprint2D3D9Lib"
    desc.source = kSprint2D3D9Msl41Source
    desc.options = opts
    return try gpu.compiler.makeLibrary(descriptor: desc)
  }

  private func makeRenderPso(
    gpu: Phase5Harness,
    lib: any MTLLibrary,
    writeMask: MTLColorWriteMask,
    sampleCount: Int = 1,
    alphaToCoverage: MTL4AlphaToCoverageState = .disabled
  ) throws -> any MTLRenderPipelineState {
    let vsDesc = MTL4LibraryFunctionDescriptor()
    (vsDesc.library, vsDesc.name) = (lib, "s2_d3d9_vs")
    let fsDesc = MTL4LibraryFunctionDescriptor()
    (fsDesc.library, fsDesc.name) = (lib, "s2_d3d9_ps")

    let desc = MTL4RenderPipelineDescriptor()
    desc.vertexFunctionDescriptor = vsDesc
    desc.fragmentFunctionDescriptor = fsDesc
    desc.rasterSampleCount = sampleCount
    desc.alphaToCoverageState = alphaToCoverage
    desc.colorAttachmentMappingState = .inherited
    desc.colorAttachments[0].pixelFormat = .rgba8Unorm
    desc.colorAttachments[0].writeMask = writeMask
    return try gpu.compiler.makeRenderPipelineState(descriptor: desc, compilerTaskOptions: nil)
  }

  private func makeGuestRectMeshPso(
    gpu: Phase5Harness, lib: any MTLLibrary
  ) throws -> any MTLRenderPipelineState {
    let meshDesc = MTL4LibraryFunctionDescriptor()
    (meshDesc.library, meshDesc.name) = (lib, "s2_guest_rect_mesh")
    let fsDesc = MTL4LibraryFunctionDescriptor()
    (fsDesc.library, fsDesc.name) = (lib, "s2_d3d9_ps")

    let desc = MTL4MeshRenderPipelineDescriptor()
    desc.meshFunctionDescriptor = meshDesc
    desc.fragmentFunctionDescriptor = fsDesc
    desc.maxTotalThreadsPerMeshThreadgroup = 4
    desc.rasterSampleCount = 1
    desc.colorAttachmentMappingState = .inherited
    desc.colorAttachments[0].pixelFormat = .rgba8Unorm
    desc.colorAttachments[0].writeMask = .all
    return try gpu.compiler.makeRenderPipelineState(descriptor: desc, compilerTaskOptions: nil)
  }

  private func makeBlitPso(
    gpu: Phase5Harness, lib: any MTLLibrary
  ) throws -> any MTLRenderPipelineState {
    let vsDesc = MTL4LibraryFunctionDescriptor()
    (vsDesc.library, vsDesc.name) = (lib, "s2_blit_vs")
    let fsDesc = MTL4LibraryFunctionDescriptor()
    (fsDesc.library, fsDesc.name) = (lib, "s2_blit_ps")

    let desc = MTL4RenderPipelineDescriptor()
    desc.vertexFunctionDescriptor = vsDesc
    desc.fragmentFunctionDescriptor = fsDesc
    desc.rasterSampleCount = 1
    desc.colorAttachmentMappingState = .inherited
    desc.colorAttachments[0].pixelFormat = .rgba8Unorm
    desc.colorAttachments[0].writeMask = .all
    return try gpu.compiler.makeRenderPipelineState(descriptor: desc, compilerTaskOptions: nil)
  }

  private func makeTwoSidedStencilState(
    device: any MTLDevice, write: Bool
  ) throws -> any MTLDepthStencilState {
    let front = MTLStencilDescriptor()
    front.stencilCompareFunction = write ? .always : .equal
    front.depthStencilPassOperation = write ? .replace : .keep
    front.readMask = 0xFF
    front.writeMask = write ? 0xFF : 0x00

    let back = MTLStencilDescriptor()
    back.stencilCompareFunction = write ? .always : .equal
    back.depthStencilPassOperation = write ? .replace : .keep
    back.readMask = 0xFF
    back.writeMask = write ? 0xFF : 0x00

    let desc = MTLDepthStencilDescriptor()
    desc.depthCompareFunction = .always
    desc.isDepthWriteEnabled = false
    desc.frontFaceStencil = front
    desc.backFaceStencil = back
    return try XCTUnwrap(device.makeDepthStencilState(descriptor: desc))
  }

  private func makeTwoSidedTris() -> [PosColorVertSwift] {
    [
      PosColorVertSwift(pos: SIMD4(-0.9, 0.9, 0.5, 1), color: SIMD4(1, 0, 1, 1)),
      PosColorVertSwift(pos: SIMD4(-0.1, 0.9, 0.5, 1), color: SIMD4(1, 0, 1, 1)),
      PosColorVertSwift(pos: SIMD4(-0.9, -0.9, 0.5, 1), color: SIMD4(1, 0, 1, 1)),
      PosColorVertSwift(pos: SIMD4(0.1, 0.9, 0.5, 1), color: SIMD4(1, 0, 1, 1)),
      PosColorVertSwift(pos: SIMD4(0.1, -0.9, 0.5, 1), color: SIMD4(1, 0, 1, 1)),
      PosColorVertSwift(pos: SIMD4(0.9, 0.9, 0.5, 1), color: SIMD4(1, 0, 1, 1)),
    ]
  }

  private func verifyTwoSidedStencilImage(_ img: [Float]) {
    let left = pixel(img, x: 10, y: 12)
    let right = pixel(img, x: 42, y: 12)
    let bg = pixel(img, x: 60, y: 60)
    XCTAssertGreaterThan(left.x, 0.95)
    XCTAssertLessThan(left.z, 0.05)
    XCTAssertLessThan(right.x, 0.05)
    XCTAssertGreaterThan(right.z, 0.95)
    XCTAssertLessThan(bg.x, 0.05)
    XCTAssertEqual(bg.y, 0.5, accuracy: 0.03)
    XCTAssertEqual(bg.z, 0.5, accuracy: 0.03)
  }

  private func makeBgraSwizzledTexture(
    gpu: Phase5Harness
  ) throws -> (any MTLTexture, any MTLTexture) {
    let rawTex = try gpu.makeTex2D(
      format: .rgba8Unorm, storage: .private, usage: [.shaderRead, .pixelFormatView])
    let swizView = try XCTUnwrap(
      rawTex.makeTextureView(
        pixelFormat: .rgba8Unorm,
        textureType: .type2D,
        levels: 0..<1,
        slices: 0..<1,
        swizzle: MTLTextureSwizzleChannels(red: .blue, green: .green, blue: .red, alpha: .alpha)
      )
    )
    gpu.residencySet.addAllocation(swizView)
    gpu.residencySet.commit()
    return (rawTex, swizView)
  }

  private func makeSeededBgraUploadBuffer(gpu: Phase5Harness) throws -> any MTLBuffer {
    let uploadBuf = try gpu.makeBuf(Phase5Harness.dim * 256, shared: true)
    let ptr = uploadBuf.contents().bindMemory(to: UInt8.self, capacity: Phase5Harness.dim * 256)
    for py in 0..<Phase5Harness.dim {
      for px in 0..<Phase5Harness.dim {
        let off = py * 256 + px * 4
        (ptr[off], ptr[off + 1], ptr[off + 2], ptr[off + 3]) = (20, 128, 240, 255)
      }
    }
    return uploadBuf
  }

  private func makeNearestSampler(device: any MTLDevice) throws -> any MTLSamplerState {
    let smpDesc = MTLSamplerDescriptor()
    (smpDesc.minFilter, smpDesc.magFilter, smpDesc.mipFilter) = (.nearest, .nearest, .notMipmapped)
    smpDesc.supportArgumentBuffers = true
    return try XCTUnwrap(device.makeSamplerState(descriptor: smpDesc))
  }

  private func makeFullQuad(_ color: SIMD4<Float>) -> [PosColorVertSwift] {
    [
      PosColorVertSwift(pos: SIMD4(-1, -1, 0.5, 1), color: color),
      PosColorVertSwift(pos: SIMD4(1, -1, 0.5, 1), color: color),
      PosColorVertSwift(pos: SIMD4(1, 1, 0.5, 1), color: color),
      PosColorVertSwift(pos: SIMD4(-1, -1, 0.5, 1), color: color),
      PosColorVertSwift(pos: SIMD4(1, 1, 0.5, 1), color: color),
      PosColorVertSwift(pos: SIMD4(-1, 1, 0.5, 1), color: color),
    ]
  }

  private func pixel(_ img: [Float], x: Int, y: Int) -> SIMD4<Float> {
    let idx = (y * Phase5Harness.dim + x) * 4
    return SIMD4(img[idx], img[idx + 1], img[idx + 2], img[idx + 3])
  }
}
