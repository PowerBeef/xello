// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation
import Metal
import XCTest
import simd

@testable import XelloApp

// MARK: - Live MSL 4.1 Test Shaders (Mirrored from msl4_emitter.cc & edram_rov_om.metal)

nonisolated private let kSprint1Msl41Source = """
  #include <metal_stdlib>
  using namespace metal;
  inline float4 xenos_cube(float4 a, float4 b) {
    float ax = fabs(a.z), ay = fabs(a.w), az = fabs(a.x);
    if (az >= ax && az >= ay) {
      return float4(-b.x, (a.x < 0.0f) ? -b.y : b.y, 2.0f * a.x, (a.x < 0.0f) ? 5.0f : 4.0f);
    } else if (ay >= ax) {
      return float4((a.w < 0.0f) ? -b.z : b.z, b.y, 2.0f * a.w, (a.w < 0.0f) ? 3.0f : 2.0f);
    }
    return float4(-b.x, (a.z < 0.0f) ? b.z : -b.z, 2.0f * a.z, (a.z < 0.0f) ? 1.0f : 0.0f);
  }
  inline float3 xenos_cube_face_uv_to_dir(float s_b, float t_b, float face_id) {
    const float u = (s_b - 1.5f) * 2.0f, v = (t_b - 1.5f) * 2.0f;
    const uint face = uint(clamp(floor((isfinite(face_id) ? face_id : 0.0f) + 0.5f), 0.0f, 5.0f));
    switch (face) {
      case 0u: return float3(1.0f, -v, -u); case 1u: return float3(-1.0f, -v, u);
      case 2u: return float3(u, 1.0f, v);   case 3u: return float3(u, -1.0f, -v);
      case 4u: return float3(u, -v, 1.0f);  default: return float3(-u, -v, -1.0f);
    }
  }
  inline uint xenos_rov_float32_to_20e4(float x, bool rne) {
    const float c = clamp(select(0.0f, x, x > 0.0f), 0.0f, as_type<float>(0x3FFFFFF8u));
    const uint bits = as_type<uint>(c), sh = bits - 0x38000000u;
    const float scaled = c * as_type<float>(0x50800000u);
    const uint sub = rne ? uint(rint(scaled)) : uint(trunc(scaled));
    const uint nrm = rne ? ((sh + 3u + ((sh >> 3u) & 1u)) >> 3u) : (sh >> 3u);
    return select(nrm, sub, bits < 0x38800000u);
  }
  inline float xenos_rov_20e4_to_float32(uint bits24) {
    const uint d24 = bits24 & 0xFFFFFFu;
    return select(as_type<float>((d24 + 0x07000000u) << 3u),
                  float(d24) * as_type<float>(0x2E800000u), d24 < 0x100000u);
  }
  inline float2 xenos_rov_msaa_sample_offset(uint msaa, uint s) {
    if (msaa == 1u) { return (s == 0u) ? float2(0.25f, -0.25f) : float2(-0.25f, 0.25f); }
    if (msaa == 2u) { return float2(((s & 2u) != 0u) ? 0.25f : -0.25f, ((s & 1u) != 0u) ? 0.25f : -0.25f); }
    return float2(0.0f);
  }
  inline uint xenos_rov_sample_word_index(uint base, uint pitch, uint px, uint py,
                                          uint s, uint msaa, bool is_64bpp, bool is_depth) {
    const uint ws = 2u - ((msaa == 2u) ? 1u : 0u) - (is_64bpp ? 1u : 0u), tx = (px / 20u) >> ws;
    const uint lpx = px - tx * (20u << ws), hs = (msaa == 0u) ? 4u : 3u;
    const uint tidx = (base + (py >> hs) * pitch + tx) & 2047u;
    const uint sx = (lpx * ((msaa == 2u) ? 2u : 1u) + ((msaa == 2u) ? ((s >> 1u) & 1u) : 0u)) * (is_64bpp ? 2u : 1u);
    const uint sy = (py & ((1u << hs) - 1u)) * ((msaa == 0u) ? 1u : 2u) + ((msaa == 0u) ? 0u : (s & 1u));
    return tidx * 1280u + sy * 80u + (is_depth ? ((sx < 40u) ? (sx + 40u) : (sx - 40u)) : sx);
  }
  struct CubeVOut { float4 pos [[position]]; };
  vertex CubeVOut p01_cube_vs(uint vid [[vertex_id]]) {
    const float2 p[3] = { float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f) };
    return CubeVOut{float4(p[min(vid, 2u)], 0.0f, 1.0f)};
  }
  fragment float4 p01_cube_fs(CubeVOut in [[stage_in]], device const float4* dirs [[buffer(0)]],
                              texturecube<float> cube_tex [[texture(0)]], sampler smp [[sampler(0)]]) {
    const float3 d = dirs[min(uint(in.pos.x) / 10u, 5u)].xyz;
    const float4 r = xenos_cube(d.zzxy, d.yxzz);
    const float im = 1.0f / fabs(r.z);
    return cube_tex.sample(smp, xenos_cube_face_uv_to_dir(r.y * im + 1.5f, r.x * im + 1.5f, r.w));
  }
  struct Depth20e4Result { uint et; uint er; float dt; float dr; };
  struct MsaaSampleResult { float2 off; float sz; uint d24; uint widx; uint pad; };
  kernel void p02_20e4_roundtrip_cs(uint tid [[thread_position_in_grid]],
                                    device const float* inp [[buffer(0)]], device Depth20e4Result* out [[buffer(1)]]) {
    const uint et = xenos_rov_float32_to_20e4(inp[tid], false), er = xenos_rov_float32_to_20e4(inp[tid], true);
    out[tid] = Depth20e4Result{et, er, xenos_rov_20e4_to_float32(et), xenos_rov_20e4_to_float32(er)};
  }
  kernel void p02_4x_msaa_depth_cs(uint tid [[thread_position_in_grid]],
                                   constant float4& p [[buffer(0)]], device MsaaSampleResult* out [[buffer(1)]]) {
    const float2 off = xenos_rov_msaa_sample_offset(2u, tid);
    const float sz = p.x + p.y * off.x + p.z * off.y;
    out[tid] = MsaaSampleResult{off, sz, xenos_rov_float32_to_20e4(sz, false),
                                xenos_rov_sample_word_index(0u, 2u, 10u, 5u, tid, 2u, false, true), 0u};
  }
  struct InvUniforms { float4x4 mvp; float4 tint; };
  struct InvVertex { float4 pos; float4 color; float2 uv; float2 pad; };
  struct ZPreOut { float4 pos [[position, invariant]]; };
  struct ShadeOut { float4 pos [[position, invariant]]; float4 color; float2 uv; };
  kernel void p08_toward_zero_cs(uint tid [[thread_position_in_grid]],
                                 device const float* inp [[buffer(0)]], device ushort* out [[buffer(1)]]) {
    out[tid] = as_type<ushort>(half(inp[tid]));
  }
  vertex ZPreOut p08_zprepass_vs(uint vid [[vertex_id]], constant InvUniforms& u [[buffer(0)]],
                                 device const InvVertex* v [[buffer(1)]]) { return ZPreOut{u.mvp * v[vid].pos}; }
  vertex ShadeOut p08_shade_vs(uint vid [[vertex_id]], constant InvUniforms& u [[buffer(0)]],
                               device const InvVertex* v [[buffer(1)]]) {
    return ShadeOut{u.mvp * v[vid].pos, v[vid].color * u.tint, v[vid].uv * 2.0f + float2(0.125f, -0.25f)};
  }
  fragment float4 p08_shade_ps(ShadeOut in [[stage_in]]) {
    return float4(0.0f, saturate(in.color.g + 1.0f), 0.0f, 1.0f);
  }
  """

// MARK: - Host Struct Mirrors

nonisolated private struct Depth20e4ResultSwift {
  var encodedTrunc: UInt32 = 0
  var encodedRne: UInt32 = 0
  var decodedTrunc: Float = 0
  var decodedRne: Float = 0
}
nonisolated private struct MsaaSampleResultSwift {
  var offset = SIMD2<Float>.zero
  var sampleZ: Float = 0
  var encoded20e4: UInt32 = 0
  var depthWordIdx: UInt32 = 0
  var pad: UInt32 = 0
}
nonisolated private struct InvarianceUniformsSwift {
  var mvp: simd_float4x4
  var tint: SIMD4<Float>
}
nonisolated private struct InvarianceVertexSwift {
  var pos: SIMD4<Float>
  var color: SIMD4<Float>
  var uv: SIMD2<Float>
  var pad = SIMD2<Float>.zero
}
nonisolated private struct RovDecalDrawConfig {
  let color: SIMD4<Float>
  let depthControl: UInt32
  let depthFlags: UInt32
  let polyScale: Float
  let polyOffset: Float
  init(_ color: SIMD4<Float>, dc: UInt32, flags: UInt32, scale: Float = -2, off: Float = -0.01) {
    (self.color, depthControl, depthFlags, polyScale, polyOffset) = (color, dc, flags, scale, off)
  }
}
nonisolated private struct ComputeJob1D {
  let pso: any MTLComputePipelineState
  let inAddr: UInt64
  let outBuf: any MTLBuffer
  let count: Int
}
nonisolated private struct InvariancePassContext {
  let zPrePso: any MTLRenderPipelineState
  let shadePso: any MTLRenderPipelineState
  let tzJob: ComputeJob1D
  let uAddr: UInt64
  let vAddr: UInt64
  let depthTex: any MTLTexture
  let eqTex: any MTLTexture
  let refTex: any MTLTexture
  let eqRbBuf: any MTLBuffer
  let refRbBuf: any MTLBuffer
}

// MARK: - Sprint #1 Live Apple M6 Metal 4.1 P0 Integration XCTests

nonisolated final class Sprint1P0Tests: XCTestCase {
  func testP01CubemapAll6FacesRoundTrip() throws {
    let gpu = try Phase5Harness()
    let lib = try compileMsl41(gpu: gpu, source: kSprint1Msl41Source, name: "Sprint1-P01-Cube")
    let pso = try makeRenderPso(
      gpu: gpu, lib: lib, vs: "p01_cube_vs", fs: "p01_cube_fs", format: .rgba8Unorm)
    let faceColors: [SIMD4<UInt8>] = [
      SIMD4(255, 0, 0, 255), SIMD4(0, 255, 0, 255), SIMD4(0, 0, 255, 255),
      SIMD4(255, 255, 0, 255), SIMD4(0, 255, 255, 255), SIMD4(255, 0, 255, 255),
    ]
    let testDirs: [SIMD4<Float>] = [
      SIMD4(1.0, 0.2, -0.3, 0.0), SIMD4(-1.0, 0.2, 0.3, 0.0), SIMD4(0.2, 1.0, 0.3, 0.0),
      SIMD4(0.2, -1.0, -0.3, 0.0), SIMD4(0.2, 0.3, 1.0, 0.0), SIMD4(-0.2, 0.3, -1.0, 0.0),
    ]
    let (cubeTex, stageBuf) = try makeSeededCubemap(gpu: gpu, faceColors: faceColors, size: 8)
    let sampler = try makeNearestClampSampler(device: gpu.device)
    let dirsAddr = gpu.writeArray(testDirs, offset: 0)
    let rtTex = try gpu.makeTex2D(
      format: .rgba8Unorm, storage: .private, usage: [.renderTarget, .shaderRead])
    let rbBuf = try gpu.makeBuf(Phase5Harness.dim * 256, shared: true)

    try gpu.run { cmd in
      try encodeCubemapUpload(cmd: cmd, stageBuf: stageBuf, cubeTex: cubeTex, size: 8)
      let enc = try gpu.beginPass(cmd, color: rtTex)
      enc.barrier(afterQueueStages: .blit, beforeStages: .fragment, visibilityOptions: .device)
      gpu.argTable.setAddress(dirsAddr, index: 0)
      gpu.argTable.setTexture(cubeTex.gpuResourceID, index: 0)
      gpu.argTable.setSamplerState(sampler.gpuResourceID, index: 0)
      enc.setArgumentTable(gpu.argTable, stages: [.vertex, .fragment])
      enc.setRenderPipelineState(pso)
      enc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 3)
      enc.endEncoding()
      try gpu.readback(cmd, tex: rtTex, buf: rbBuf)
    }
    let img = gpu.readRgba(rbBuf)
    for face in 0..<6 {
      let idx = (32 * Phase5Harness.dim + face * 10 + 5) * 4
      let exp = faceColors[face]
      for ch in 0..<4 {
        XCTAssertEqual(img[idx + ch], Float(exp[ch]) / 255.0, accuracy: 0.01, "Face \(face) c\(ch)")
      }
    }
  }

  func testP02InlineRov20e4SubnormalsAnd4xMsaa() throws {
    let gpu = try Phase5Harness()
    let lib = try compileMsl41(gpu: gpu, source: kSprint1Msl41Source, name: "Sprint1-P02-20e4")
    let depthPso = try makeComputePso(gpu: gpu, lib: lib, name: "p02_20e4_roundtrip_cs")
    let msaaPso = try makeComputePso(gpu: gpu, lib: lib, name: "p02_4x_msaa_depth_cs")
    let pow2Neg34 = Float(bitPattern: 0x2E80_0000)
    let cases: [(input: Float, code: UInt32)] = [
      (0.0, 0x000000), (pow2Neg34, 0x000001), (pow2Neg34 * 3.0, 0x000003),
      (Float(bitPattern: 0x3380_0000), 0x000400), (Float(bitPattern: 0x3580_0000), 0x004000),
      (Float(bitPattern: 0x3800_0000), 0x080000), (Float(0xF_FFFF) * pow2Neg34, 0x0F_FFFF),
      (Float(bitPattern: 0x3880_0000), 0x10_0000), (0.25, 0xD0_0000),
      (0.5, 0xE0_0000), (0.75, 0xE8_0000), (1.0, 0xF0_0000),
    ]
    let outBuf = try gpu.makeBuf(
      cases.count * MemoryLayout<Depth20e4ResultSwift>.stride, shared: true)
    let msaaBuf = try gpu.makeBuf(4 * MemoryLayout<MsaaSampleResultSwift>.stride, shared: true)
    let inAddr = gpu.writeArray(cases.map(\.input), offset: 0)
    let planeAddr = gpu.write(SIMD4<Float>(0.5, 0.04, -0.02, 0.0), offset: 256)
    let depthJob = ComputeJob1D(pso: depthPso, inAddr: inAddr, outBuf: outBuf, count: cases.count)
    let msaaJob = ComputeJob1D(pso: msaaPso, inAddr: planeAddr, outBuf: msaaBuf, count: 4)
    try gpu.run { cmd in
      let comp = try XCTUnwrap(cmd.makeComputeCommandEncoder())
      dispatch1D(comp, gpu: gpu, job: depthJob)
      dispatch1D(comp, gpu: gpu, job: msaaJob)
      comp.endEncoding()
    }
    verify20e4Results(outBuf: outBuf, cases: cases)
    verifyMsaa4xDepthResults(msaaOutBuf: msaaBuf)
  }

  func testP07RovPolygonOffsetDecalAndODepth() throws {
    let gpu = try Phase5Harness()
    let rovLib = try loadOrCompileEdramRovLibrary(gpu: gpu)
    let rovPso = try makeRenderPso(
      gpu: gpu, lib: rovLib, vs: "edram_rov_passthrough_vs", fs: "edram_rov_om_fragment")
    let edramBuf = try gpu.makeBuf(10 * 1024 * 1024, shared: true)
    memset(edramBuf.contents(), 0, 10 * 1024 * 1024)

    let dOff = Phase7GoldenMath.edramSampleOffsetBytes(
      baseTile: 0, pitchTiles: 1, px: 40, py: 8, isDepth: true)
    let cOff = Phase7GoldenMath.edramSampleOffsetBytes(
      baseTile: 8, pitchTiles: 1, px: 40, py: 8, isDepth: false)
    let (blueWord, greenWord): (UInt32, UInt32) = (0xFFFF_0000, 0xFF00_FF00)
    let baseCfg = RovDecalDrawConfig(SIMD4(0, 0, 1, 1), dc: 0x76, flags: 0, scale: 0, off: 0)
    try runRovSlopedDecalPass(gpu: gpu, rovPso: rovPso, edramBuf: edramBuf, config: baseCfg)
    let baseDepth = edramBuf.contents().load(fromByteOffset: dOff, as: UInt32.self)
    let baseDepthF = GoldenMath.from20e4(baseDepth >> 8)
    XCTAssertEqual(edramBuf.contents().load(fromByteOffset: cOff, as: UInt32.self), blueWord)
    XCTAssertEqual(baseDepthF, 0.50125, accuracy: 0.002)
    // Pass 2A (disabled) & 2B (oDepth kDepthFlagPsExportZ): strict kLess fails without bias.
    for cfg in [
      RovDecalDrawConfig(SIMD4(1, 0, 0, 1), dc: 0x16, flags: 0),
      RovDecalDrawConfig(SIMD4(1, 1, 0, 1), dc: 0x16, flags: 0xC),
    ] {
      try runRovSlopedDecalPass(gpu: gpu, rovPso: rovPso, edramBuf: edramBuf, config: cfg)
      XCTAssertEqual(edramBuf.contents().load(fromByteOffset: cOff, as: UInt32.self), blueWord)
      XCTAssertEqual(edramBuf.contents().load(fromByteOffset: dOff, as: UInt32.self), baseDepth)
    }
    // Pass 2C: kDepthFlagPolyOffsetFrontEnable -> -0.015 bias wins every pixel cleanly.
    let enabledCfg = RovDecalDrawConfig(SIMD4(0, 1, 0, 1), dc: 0x16, flags: 0x8)
    try runRovSlopedDecalPass(gpu: gpu, rovPso: rovPso, edramBuf: edramBuf, config: enabledCfg)
    verifyDecalSurfaceWon(
      edramBuf: edramBuf, expectedColor: greenWord, depthOff: dOff, baseDepthF: baseDepthF)
  }

  func testP08Metal41TowardZeroAndPreserveInvariance() throws {
    let gpu = try Phase5Harness()
    let lib = try compileMsl41(gpu: gpu, source: kSprint1Msl41Source, name: "Sprint1-P08-TZ")
    let ctx = try buildInvarianceContext(gpu: gpu, lib: lib)
    try executeInvariancePasses(gpu: gpu, ctx: ctx)
    verifyTowardZeroAndInvariance(gpu: gpu, ctx: ctx)
  }
}

// MARK: - Private Metal 4.1 Compilation, Dispatch & Verification Helpers

nonisolated extension Sprint1P0Tests {
  private func compileMsl41(
    gpu: Phase5Harness, source: String, name: String
  ) throws -> any MTLLibrary {
    let opts = MTLCompileOptions()
    (opts.languageVersion, opts.mathMode) = (.version4_1, .safe)
    (opts.floatingPointConversionRoundingMode, opts.preserveInvariance) = (.towardZero, true)
    let desc = MTL4LibraryDescriptor()
    (desc.name, desc.source, desc.options) = (name, source, opts)
    return try gpu.compiler.makeLibrary(descriptor: desc)
  }

  private func loadOrCompileEdramRovLibrary(gpu: Phase5Harness) throws -> any MTLLibrary {
    let repoRoot = URL(fileURLWithPath: #filePath)
      .deletingLastPathComponent()
      .deletingLastPathComponent()
      .deletingLastPathComponent()
    let shaderURL = repoRoot.appendingPathComponent("shaders/edram/edram_rov_om.metal")
    guard FileManager.default.fileExists(atPath: shaderURL.path) else { return gpu.bundledLib }
    let source = try String(contentsOf: shaderURL, encoding: .utf8)
    return try compileMsl41(gpu: gpu, source: source, name: "Sprint1-P07-EdramRovLive")
  }

  private func makeComputePso(
    gpu: Phase5Harness, lib: any MTLLibrary, name: String
  ) throws -> any MTLComputePipelineState {
    let (fn, desc) = (MTL4LibraryFunctionDescriptor(), MTL4ComputePipelineDescriptor())
    (fn.library, fn.name, desc.computeFunctionDescriptor) = (lib, name, fn)
    return try gpu.compiler.makeComputePipelineState(descriptor: desc)
  }
  private func makeRenderPso(
    gpu: Phase5Harness,
    lib: any MTLLibrary,
    vs: String,
    fs: String? = nil,
    format: MTLPixelFormat? = nil
  ) throws -> any MTLRenderPipelineState {
    let (vsFn, desc) = (MTL4LibraryFunctionDescriptor(), MTL4RenderPipelineDescriptor())
    (vsFn.library, vsFn.name, desc.vertexFunctionDescriptor) = (lib, vs, vsFn)
    if let fs {
      let fsFn = MTL4LibraryFunctionDescriptor()
      (fsFn.library, fsFn.name, desc.fragmentFunctionDescriptor) = (lib, fs, fsFn)
    }
    (desc.isRasterizationEnabled, desc.rasterSampleCount) = (true, 1)
    if let format {
      desc.colorAttachmentMappingState = .inherited
      desc.colorAttachments[0].pixelFormat = format
      desc.colorAttachments[0].blendingState = .disabled
    } else {
      desc.colorAttachmentMappingState = .identity
    }
    return try gpu.compiler.makeRenderPipelineState(descriptor: desc)
  }
  private func makeDepthState(
    gpu: Phase5Harness, compare: MTLCompareFunction, write: Bool
  ) throws -> any MTLDepthStencilState {
    let desc = MTLDepthStencilDescriptor()
    (desc.depthCompareFunction, desc.isDepthWriteEnabled) = (compare, write)
    return try XCTUnwrap(gpu.device.makeDepthStencilState(descriptor: desc))
  }

  private func makeSeededCubemap(
    gpu: Phase5Harness, faceColors: [SIMD4<UInt8>], size: Int
  ) throws -> (any MTLTexture, any MTLBuffer) {
    let cubeDesc = MTLTextureDescriptor.textureCubeDescriptor(
      pixelFormat: .rgba8Unorm, size: size, mipmapped: false)
    (cubeDesc.storageMode, cubeDesc.hazardTrackingMode, cubeDesc.usage) = (
      .private, .untracked, .shaderRead
    )
    let cubeTex = try XCTUnwrap(gpu.device.makeTexture(descriptor: cubeDesc))
    gpu.residencySet.addAllocation(cubeTex)
    gpu.residencySet.commit()
    let faceBytes = size * size * 4
    let stageBuf = try gpu.makeBuf(faceBytes * 6, shared: true)
    let ptr = stageBuf.contents().bindMemory(to: UInt8.self, capacity: faceBytes * 6)
    for face in 0..<6 {
      let col = faceColors[face]
      for px in 0..<(size * size) {
        let off = face * faceBytes + px * 4
        (ptr[off], ptr[off + 1], ptr[off + 2], ptr[off + 3]) = (col.x, col.y, col.z, col.w)
      }
    }
    return (cubeTex, stageBuf)
  }

  private func makeNearestClampSampler(device: any MTLDevice) throws -> any MTLSamplerState {
    let desc = MTLSamplerDescriptor()
    (desc.minFilter, desc.magFilter, desc.mipFilter) = (.nearest, .nearest, .notMipmapped)
    desc.sAddressMode = .clampToEdge
    desc.tAddressMode = .clampToEdge
    desc.rAddressMode = .clampToEdge
    desc.supportArgumentBuffers = true
    return try XCTUnwrap(device.makeSamplerState(descriptor: desc))
  }

  private func encodeCubemapUpload(
    cmd: any MTL4CommandBuffer, stageBuf: any MTLBuffer, cubeTex: any MTLTexture, size: Int
  ) throws {
    let comp = try XCTUnwrap(cmd.makeComputeCommandEncoder())
    let (faceBytes, sliceSize) = (size * size * 4, MTLSize(width: size, height: size, depth: 1))
    let origin = MTLOrigin(x: 0, y: 0, z: 0)
    for face in 0..<6 {
      comp.copy(
        sourceBuffer: stageBuf,
        sourceOffset: face * faceBytes,
        sourceBytesPerRow: size * 4,
        sourceBytesPerImage: faceBytes,
        sourceSize: sliceSize,
        destinationTexture: cubeTex,
        destinationSlice: face,
        destinationLevel: 0,
        destinationOrigin: origin
      )
    }
    comp.endEncoding()
  }

  private func dispatch1D(
    _ comp: any MTL4ComputeCommandEncoder, gpu: Phase5Harness, job: ComputeJob1D
  ) {
    gpu.argTable.setAddress(job.inAddr, index: 0)
    gpu.argTable.setAddress(job.outBuf.gpuAddress, index: 1)
    comp.setArgumentTable(gpu.argTable)
    comp.setComputePipelineState(job.pso)
    let size = MTLSize(width: job.count, height: 1, depth: 1)
    comp.dispatchThreads(threadsPerGrid: size, threadsPerThreadgroup: size)
  }

  private func verify20e4Results(outBuf: any MTLBuffer, cases: [(input: Float, code: UInt32)]) {
    let results = outBuf.contents().bindMemory(to: Depth20e4ResultSwift.self, capacity: cases.count)
    for (idx, item) in cases.enumerated() {
      let res = results[idx]
      XCTAssertEqual(res.encodedTrunc, item.code, "Trunc 20e4 mismatch at index \(idx)")
      XCTAssertEqual(res.encodedRne, item.code, "RNE 20e4 mismatch at index \(idx)")
      XCTAssertEqual(res.decodedTrunc.bitPattern, item.input.bitPattern, "Trunc decode \(idx)")
      XCTAssertEqual(res.decodedRne.bitPattern, item.input.bitPattern, "RNE decode \(idx)")
    }
  }

  private func verifyMsaa4xDepthResults(msaaOutBuf: any MTLBuffer) {
    let ptr = msaaOutBuf.contents().bindMemory(to: MsaaSampleResultSwift.self, capacity: 4)
    let expectedOffsets: [SIMD2<Float>] = [
      SIMD2(-0.25, -0.25), SIMD2(-0.25, 0.25), SIMD2(0.25, -0.25), SIMD2(0.25, 0.25),
    ]
    var seenWords = Set<UInt32>()
    for sampleIdx in 0..<4 {
      let (res, expOff) = (ptr[sampleIdx], expectedOffsets[sampleIdx])
      XCTAssertEqual(res.offset.x, expOff.x, accuracy: 1e-6)
      XCTAssertEqual(res.offset.y, expOff.y, accuracy: 1e-6)
      let expZ = 0.5 + 0.04 * expOff.x - 0.02 * expOff.y
      XCTAssertEqual(res.sampleZ, expZ, accuracy: 1e-6)
      XCTAssertEqual(res.encoded20e4, GoldenMath.to20e4(expZ))
      XCTAssertTrue(seenWords.insert(res.depthWordIdx).inserted, "4x MSAA words must be unique")
      XCTAssertGreaterThanOrEqual(res.depthWordIdx % 80, 40, "Depth column swap 0..39 -> 40..79")
    }
  }

  private func runRovSlopedDecalPass(
    gpu: Phase5Harness,
    rovPso: any MTLRenderPipelineState,
    edramBuf: any MTLBuffer,
    config: RovDecalDrawConfig
  ) throws {
    XCTAssertEqual(MemoryLayout<RovDrawParams>.size, 256)
    var drawP = RovDrawParams()
    (drawP.w0, drawP.drawFlags) = (SIMD4(0x1, 0, 80, 16), 0x1)
    drawP.w4 = SIMD4(0, 0, config.polyScale.bitPattern, config.polyOffset.bitPattern)
    drawP.rt0 = RovRtParams(w0: SIMD4(8, 1, 0, 0xF), w1: .zero)
    (drawP.depth.w0, drawP.depth.flags) = (SIMD4(0, 1, 1, config.depthControl), config.depthFlags)
    let drawAddr = gpu.write(drawP, offset: 0)
    let verts = [
      RovVertex(position: SIMD4(-1, 1, 0.40, 1), color0: config.color),
      RovVertex(position: SIMD4(3, 1, 0.80, 1), color0: config.color),
      RovVertex(position: SIMD4(-1, -3, 0.40, 1), color0: config.color),
    ]
    let vbAddr = gpu.writeArray(verts, offset: 512)
    try gpu.run { cmd in
      let enc = try gpu.beginRovPass(cmd, width: 80, height: 16)
      enc.setFrontFacing(.clockwise)
      gpu.argTable.setAddress(drawAddr, index: 0)
      gpu.argTable.setAddress(edramBuf.gpuAddress, index: 1)
      gpu.argTable.setAddress(vbAddr, index: 2)
      enc.setArgumentTable(gpu.argTable, stages: [.vertex, .fragment])
      enc.setRenderPipelineState(rovPso)
      enc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 3)
      enc.endEncoding()
    }
  }

  private func verifyDecalSurfaceWon(
    edramBuf: any MTLBuffer, expectedColor: UInt32, depthOff: Int, baseDepthF: Float
  ) {
    for py in 0..<UInt32(16) {
      for px in 0..<UInt32(80) {
        let off = Phase7GoldenMath.edramSampleOffsetBytes(
          baseTile: 8, pitchTiles: 1, px: px, py: py, isDepth: false)
        let got = edramBuf.contents().load(fromByteOffset: off, as: UInt32.self)
        XCTAssertEqual(got, expectedColor, "Decal Z-fighting hole at (\(px), \(py))")
      }
    }
    let shiftedWord = edramBuf.contents().load(fromByteOffset: depthOff, as: UInt32.self)
    XCTAssertEqual(baseDepthF - GoldenMath.from20e4(shiftedWord >> 8), 0.015, accuracy: 0.0005)
  }

  private func buildInvarianceContext(
    gpu: Phase5Harness, lib: any MTLLibrary
  ) throws -> InvariancePassContext {
    let narrowInputs: [Float] = [1.000732421875, -1.000732421875, 2.00146484375, -2.00146484375]
    let mvp = simd_float4x4(
      SIMD4(1.17, 0.13, -0.09, 0.05),
      SIMD4(-0.11, 1.23, 0.07, -0.04),
      SIMD4(0.06, -0.08, 0.52, 0.15),
      SIMD4(0.03, -0.02, 0.35, 1.11)
    )
    let uniforms = InvarianceUniformsSwift(mvp: mvp, tint: SIMD4(0.5, 1.0, 0.25, 1.0))
    let verts = [
      InvarianceVertexSwift(
        pos: SIMD4(-0.83, -0.77, 0.37, 1), color: SIMD4(0, 1, 0, 1), uv: SIMD2(0, 0)),
      InvarianceVertexSwift(
        pos: SIMD4(0.91, -0.69, 0.73, 1), color: SIMD4(0, 1, 0, 1), uv: SIMD2(1, 0)),
      InvarianceVertexSwift(
        pos: SIMD4(0.11, 0.89, 0.21, 1), color: SIMD4(0, 1, 0, 1), uv: SIMD2(0.5, 1)),
    ]
    let tzOutBuf = try gpu.makeBuf(narrowInputs.count * MemoryLayout<UInt16>.stride, shared: true)
    let tzPso = try makeComputePso(gpu: gpu, lib: lib, name: "p08_toward_zero_cs")
    let tzAddr = gpu.writeArray(narrowInputs, offset: 0)
    let tzJob = ComputeJob1D(pso: tzPso, inAddr: tzAddr, outBuf: tzOutBuf, count: 4)
    let rtUsage: MTLTextureUsage = [.renderTarget, .shaderRead]
    return InvariancePassContext(
      zPrePso: try makeRenderPso(gpu: gpu, lib: lib, vs: "p08_zprepass_vs"),
      shadePso: try makeRenderPso(
        gpu: gpu, lib: lib, vs: "p08_shade_vs", fs: "p08_shade_ps", format: .rgba8Unorm),
      tzJob: tzJob,
      uAddr: gpu.write(uniforms, offset: 256),
      vAddr: gpu.writeArray(verts, offset: 512),
      depthTex: try gpu.makeTex2D(
        format: .depth32Float_stencil8, storage: .private, usage: .renderTarget),
      eqTex: try gpu.makeTex2D(format: .rgba8Unorm, storage: .private, usage: rtUsage),
      refTex: try gpu.makeTex2D(format: .rgba8Unorm, storage: .private, usage: rtUsage),
      eqRbBuf: try gpu.makeBuf(Phase5Harness.dim * 256, shared: true),
      refRbBuf: try gpu.makeBuf(Phase5Harness.dim * 256, shared: true)
    )
  }

  private func beginDepthOnlyPass(
    cmd: any MTL4CommandBuffer, depthTex: any MTLTexture
  ) throws -> any MTL4RenderCommandEncoder {
    let rp = MTL4RenderPassDescriptor()
    (rp.renderTargetWidth, rp.renderTargetHeight) = (Phase5Harness.dim, Phase5Harness.dim)
    (rp.defaultRasterSampleCount, rp.supportColorAttachmentMapping) = (1, false)
    (rp.depthAttachment.texture, rp.depthAttachment.loadAction) = (depthTex, .clear)
    (rp.depthAttachment.clearDepth, rp.depthAttachment.storeAction) = (1.0, .store)
    (rp.stencilAttachment.texture, rp.stencilAttachment.loadAction) = (depthTex, .clear)
    rp.stencilAttachment.storeAction = .store
    let enc = try XCTUnwrap(cmd.makeRenderCommandEncoder(descriptor: rp))
    let side = Double(Phase5Harness.dim)
    enc.setViewport(
      MTLViewport(originX: 0, originY: 0, width: side, height: side, znear: 0, zfar: 1))
    return enc
  }

  private func executeInvariancePasses(gpu: Phase5Harness, ctx: InvariancePassContext) throws {
    let dssWrite = try makeDepthState(gpu: gpu, compare: .less, write: true)
    let dssEqual = try makeDepthState(gpu: gpu, compare: .equal, write: false)
    let dssAlways = try makeDepthState(gpu: gpu, compare: .always, write: false)
    let redClear = MTLClearColorMake(1, 0, 0, 1)
    try gpu.run { cmd in
      let comp = try XCTUnwrap(cmd.makeComputeCommandEncoder())
      dispatch1D(comp, gpu: gpu, job: ctx.tzJob)
      comp.endEncoding()
      let zEnc = try beginDepthOnlyPass(cmd: cmd, depthTex: ctx.depthTex)
      zEnc.setDepthStencilState(dssWrite)
      gpu.argTable.setAddress(ctx.uAddr, index: 0)
      gpu.argTable.setAddress(ctx.vAddr, index: 1)
      zEnc.setArgumentTable(gpu.argTable, stages: .vertex)
      zEnc.setRenderPipelineState(ctx.zPrePso)
      zEnc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 3)
      zEnc.endEncoding()
      for (tex, rb, dss, needBar) in [
        (ctx.eqTex, ctx.eqRbBuf, dssEqual, true), (ctx.refTex, ctx.refRbBuf, dssAlways, false),
      ] {
        let enc = try gpu.beginPass(
          cmd, color: tex, depth: ctx.depthTex, clearColor: redClear, loadDepth: true)
        if needBar {
          enc.barrier(
            afterQueueStages: .fragment, beforeStages: .fragment, visibilityOptions: .device)
        }
        enc.setDepthStencilState(dss)
        enc.setArgumentTable(gpu.argTable, stages: [.vertex, .fragment])
        enc.setRenderPipelineState(ctx.shadePso)
        enc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
        try gpu.readback(cmd, tex: tex, buf: rb)
      }
    }
  }

  private func verifyTowardZeroAndInvariance(gpu: Phase5Harness, ctx: InvariancePassContext) {
    let halfBits = ctx.tzJob.outBuf.contents().bindMemory(
      to: UInt16.self, capacity: ctx.tzJob.count)
    XCTAssertEqual(halfBits[0], 0x3C00)
    XCTAssertEqual(halfBits[1], 0xBC00)
    XCTAssertEqual(halfBits[2], 0x4000)
    XCTAssertEqual(halfBits[3], 0xC000)
    let (eqImg, refImg) = (gpu.readRgba(ctx.eqRbBuf), gpu.readRgba(ctx.refRbBuf))
    var (greenPixels, mismatched) = (0, 0)
    for pixel in 0..<(Phase5Harness.dim * Phase5Harness.dim) {
      let base = pixel * 4
      if eqImg[base + 1] > 0.9 && eqImg[base + 0] < 0.1 { greenPixels += 1 }
      let dR = abs(eqImg[base + 0] - refImg[base + 0])
      let dG = abs(eqImg[base + 1] - refImg[base + 1])
      if max(dR, dG) > 0.01 { mismatched += 1 }
    }
    XCTAssertGreaterThan(greenPixels, 500, "Shading pass must cover triangle interior.")
    XCTAssertEqual(mismatched, 0, "Strict .equal pass had \(mismatched) Z-fighting holes.")
  }
}
