// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

import Foundation
import Metal
import XCTest

@testable import XMetalApp

// MARK: - Host Parameter Mirrors (matching shaders/edram & shaders/texture)

nonisolated struct TileResolveParams {
  var w0 = SIMD4<UInt32>.zero  // destBase, destPitch, rectX, rectY
  var w1 = SIMD4<UInt32>.zero  // rectW, rectH, dstOffX, dstOffY
  var w2 = SIMD4<UInt32>.zero  // destFmt, endian, sampleSel, expBias
  var w3 = SIMD4<UInt32>(0, 0, 0xF, 0)  // flags, srcFmt, clearMask, reserved
  var clearColor = SIMD4<Float>.zero
}

nonisolated struct DepthTransferParams {
  var w0 = SIMD4<UInt32>.zero  // guestBase, guestPitch, rectX, rectY
  var w1 = SIMD4<UInt32>.zero  // rectW, rectH, offX, offY
  var w2 = SIMD4<UInt32>.zero  // isD24fs8, endian, sampleSel, flags
  var w3 = SIMD4<UInt32>.zero  // bufPitch, 0, 0, 0
}

nonisolated struct TexUntileParams {
  var w0 = SIMD4<UInt32>.zero  // base, pitchBlk, heightBlk, widthBlk
  var w1 = SIMD4<UInt32>.zero  // heightBlk, depth, bpb, log2Bpb
  var w2 = SIMD4<UInt32>.zero  // fmt, endian, dstRowBytes, dstSliceBytes
  var w3 = SIMD4<UInt32>.zero  // flags, packX, packY, packZ
}

nonisolated struct TexDecodeParams {
  var w0 = SIMD4<UInt32>.zero  // base, pitchBlk, heightBlk, widthTexels
  var w1 = SIMD4<UInt32>.zero  // heightTexels, depth, endian, flags
  var w2 = SIMD4<UInt32>.zero  // packX, packY, packZ, 0
}

nonisolated struct TextureGoldenRefs {
  let ctx1: [Float]
  let dxt3a: [Float]
  let bc5: [Float]
}

// MARK: - Bit-Exact Xenos CPU Reference Math & Wang et al. SSIM

nonisolated enum GoldenMath {
  static func swap32(_ value: UInt32, endian: UInt32) -> UInt32 {
    switch endian & 3 {
    case 1: return ((value & 0x00FF_00FF) << 8) | ((value >> 8) & 0x00FF_00FF)
    case 2: return value.byteSwapped
    case 3: return (value << 16) | (value >> 16)
    default: return value
    }
  }

  static func tiledOffset2D(x: UInt32, y: UInt32, widthBlocks: UInt32, bpb: UInt32) -> Int {
    let shift = UInt32(bpb.trailingZeroBitCount)
    let alignedW = (widthBlocks + 31) & ~UInt32(31)
    let macro = ((y >> 5) * (alignedW >> 5) + (x >> 5)) << (shift + 7)
    let micro = ((x & 7) + ((y & 6) << 2)) << shift
    let off =
      macro + ((micro & ~UInt32(15)) << 1) + (micro & 15)
      + ((y & 8) << (3 + shift)) + ((y & 1) << 4)
    let bank = ((((y & 8) >> 2) + (x >> 3)) & 3) << 6
    let res =
      ((off & ~UInt32(511)) << 3) + ((off & 448) << 2)
      + (off & 63) + ((y & 16) << 7) + bank
    return Int(res)
  }

  static func to7e3(_ val: Float) -> UInt32 {
    guard val > 0 else { return 0 }
    if val >= 31.875 { return 0x3FF }
    if val.bitPattern < 0x3E80_0000 { return UInt32((val * 512.0).rounded(.toNearestOrEven)) }
    let shifted = val.bitPattern - 0x3E00_0000
    return min((shifted + 0x7FFF + ((shifted >> 16) & 1)) >> 16, 0x3FF)
  }

  static func from7e3(_ raw: UInt32) -> Float {
    let exp = (raw >> 7) & 7
    let mant = raw & 0x7F
    return exp == 0 ? Float(mant) / 512.0 : Float(bitPattern: ((exp + 124) << 23) | (mant << 16))
  }

  static func to20e4(_ val: Float) -> UInt32 {
    guard val > 0 else { return 0 }
    if val >= 1.0 { return 0x00FF_FFFF }
    if val.bitPattern < 0x3880_0000 {
      return min(UInt32((val * Float(1 << 20) * Float(1 << 14)).rounded(.toNearestOrEven)), 0xFFFFF)
    }
    return (min((val.bitPattern >> 23) - 112, 15) << 20) | ((val.bitPattern >> 3) & 0xF_FFFF)
  }

  static func from20e4(_ raw: UInt32) -> Float {
    let exp = (raw >> 20) & 0xF
    let mant = raw & 0xF_FFFF
    return exp == 0
      ? Float(mant) / (Float(1 << 20) * Float(1 << 14))
      : Float(bitPattern: ((exp + 112) << 23) | (mant << 3))
  }

  static func decodeCtx1(_ w0: UInt32, _ w1: UInt32, lx: UInt32, ly: UInt32) -> SIMD2<Float> {
    let c0 = SIMD2<Float>(Float(w0 & 0xFF), Float((w0 >> 8) & 0xFF)) / 255.0
    let c1 = SIMD2<Float>(Float((w0 >> 16) & 0xFF), Float((w0 >> 24) & 0xFF)) / 255.0
    switch (w1 >> ((ly * 4 + lx) * 2)) & 3 {
    case 0: return c0
    case 1: return c1
    case 2: return (2.0 * c0 + c1) / 3.0
    default: return (c0 + 2.0 * c1) / 3.0
    }
  }

  static func decodeBc4(_ blk: UInt64, lx: UInt32, ly: UInt32) -> Float {
    let e0 = Float(blk & 0xFF) / 255.0
    let e1 = Float((blk >> 8) & 0xFF) / 255.0
    let code = UInt32((blk >> (16 + (ly * 4 + lx) * 3)) & 7)
    if code == 0 { return e0 }
    if code == 1 { return e1 }
    let blend = Float(code - 1) / 7.0
    return e0 * (1.0 - blend) + e1 * blend
  }

  static func ssim(_ imgA: [Float], _ imgB: [Float], dim: Int, channels: Int) -> Double {
    let win = min(8, dim)
    var total = 0.0
    var windows = 0
    for ch in 0..<channels {
      for y0 in stride(from: 0, to: dim, by: win) {
        for x0 in stride(from: 0, to: dim, by: win) {
          let xs = x0..<min(x0 + win, dim)
          let ys = y0..<min(y0 + win, dim)
          let count = Double(xs.count * ys.count)
          var sumA = 0.0
          var sumB = 0.0
          for py in ys {
            for px in xs {
              let idx = (py * dim + px) * channels + ch
              sumA += Double(imgA[idx])
              sumB += Double(imgB[idx])
            }
          }
          let meanA = sumA / count
          let meanB = sumB / count
          var varA = 0.0
          var varB = 0.0
          var cov = 0.0
          for py in ys {
            for px in xs {
              let idx = (py * dim + px) * channels + ch
              let da = Double(imgA[idx]) - meanA
              let db = Double(imgB[idx]) - meanB
              varA += da * da
              varB += db * db
              cov += da * db
            }
          }
          let denN = max(1.0, count - 1.0)
          let num = (2.0 * meanA * meanB + 0.0001) * (2.0 * (cov / denN) + 0.0009)
          let den = (meanA * meanA + meanB * meanB + 0.0001) * ((varA + varB) / denN + 0.0009)
          total += num / den
          windows += 1
        }
      }
    }
    return windows > 0 ? total / Double(windows) : 0.0
  }

  static func quad(bounds: SIMD4<Float>, zVal: Float, color: SIMD4<Float>) -> [SIMD4<Float>] {
    let (x0, y0, x1, y1) = (bounds.x, bounds.y, bounds.z, bounds.w)
    return [
      SIMD4(x0, y0, zVal, 1), color, SIMD4(x1, y0, zVal, 1), color, SIMD4(x1, y1, zVal, 1), color,
      SIMD4(x0, y0, zVal, 1), color, SIMD4(x1, y1, zVal, 1), color, SIMD4(x0, y1, zVal, 1), color,
    ]
  }

  static func eval7e3Ssim(guestBacking: UnsafeMutableRawPointer, dim: Int) -> Double {
    var gpuImg = [Float](repeating: 0, count: dim * dim * 4)
    var refImg = [Float](repeating: 0, count: dim * dim * 4)
    let outPtr = guestBacking.advanced(by: 0x10000)
    for py in 0..<dim {
      for px in 0..<dim {
        let off = tiledOffset2D(x: UInt32(px), y: UInt32(py), widthBlocks: UInt32(dim), bpb: 4)
        let word = swap32(outPtr.load(fromByteOffset: off, as: UInt32.self), endian: 2)
        let idx = (py * dim + px) * 4
        gpuImg[idx + 0] = from7e3(word & 0x3FF) / 31.875
        gpuImg[idx + 1] = from7e3((word >> 10) & 0x3FF) / 31.875
        gpuImg[idx + 2] = from7e3((word >> 20) & 0x3FF) / 31.875
        gpuImg[idx + 3] = Float((word >> 30) & 3) / 3.0
        let exp: SIMD4<Float> =
          (px >= 16 && px < 48 && py >= 16 && py < 48)
          ? SIMD4(16.5, 8.25, 4.5, 2.0 / 3.0) : SIMD4(4, 2, 1, 1)
        refImg[idx + 0] = from7e3(to7e3(exp.x)) / 31.875
        refImg[idx + 1] = from7e3(to7e3(exp.y)) / 31.875
        refImg[idx + 2] = from7e3(to7e3(exp.z)) / 31.875
        refImg[idx + 3] = exp.w
      }
    }
    return ssim(gpuImg, refImg, dim: dim, channels: 4)
  }

  static func seed20e4Depth(guestBacking: UnsafeMutableRawPointer, dim: Int) -> ([Float], [UInt8]) {
    var refDepth = [Float](repeating: 0, count: dim * dim)
    var refStencil = [UInt8](repeating: 0, count: dim * dim)
    for py in 0..<dim {
      for px in 0..<dim {
        let d20 = to20e4(0.05 + 0.90 * (Float(px) + 0.5) / Float(dim))
        let st = UInt8((px * 3 + py * 5) & 0xFF)
        refDepth[py * dim + px] = from20e4(d20)
        refStencil[py * dim + px] = st
        let off = tiledOffset2D(x: UInt32(px), y: UInt32(py), widthBlocks: UInt32(dim), bpb: 4)
        guestBacking.advanced(by: 0x20000).storeBytes(
          of: swap32((d20 << 8) | UInt32(st), endian: 2),
          toByteOffset: off,
          as: UInt32.self
        )
      }
    }
    return (refDepth, refStencil)
  }

  static func evalRgbVfetchSsim(got: [Float], dim: Int) -> Double {
    var refImg = [Float](repeating: 0, count: dim * dim * 4)
    for py in 0..<dim {
      for px in 0..<dim {
        let idx = (py * dim + px) * 4
        let nx = ((Float(px) + 0.5) / Float(dim)) * 2.0 - 1.0
        let ny = 1.0 - ((Float(py) + 0.5) / Float(dim)) * 2.0
        if abs(nx) <= 0.75 && abs(ny) <= 0.75 {
          let (uVal, vVal) = ((nx + 0.75) / 1.5, (ny + 0.75) / 1.5)
          (refImg[idx], refImg[idx + 1], refImg[idx + 2], refImg[idx + 3]) = (
            1.0 - uVal, abs(uVal - vVal), min(uVal, vVal), 1.0
          )
        } else {
          (refImg[idx], refImg[idx + 1], refImg[idx + 2], refImg[idx + 3]) = (0.1, 0.1, 0.2, 1.0)
        }
      }
    }
    return ssim(got, refImg, dim: dim, channels: 4)
  }
}

// MARK: - Inline Metal 4.1 Test Shaders & Reusable Harness

nonisolated private let kPhase5Msl41Source = """
  #include <metal_stdlib>
  using namespace metal;
  struct VOut { float4 pos [[position]]; float4 col [[user(interp0)]]; };
  struct QuadV { float4 pos; float4 col; };
  vertex VOut p5_quad_vs(uint vid [[vertex_id]], device const QuadV* v [[buffer(0)]]) {
    return VOut{v[vid].pos, v[vid].col};
  }
  fragment float4 p5_pass_ps(VOut in [[stage_in]]) { return in.col; }
  inline uint p5_f32_to_7e3(float x) {
    if (!(x > 0.0f)) { return 0u; }
    if (x >= 31.875f) { return 0x3FFu; }
    uint b = as_type<uint>(x);
    if (b < 0x3E800000u) { return uint(rint(x * 512.0f)); }
    uint s = b - 0x3E000000u;
    return min((s + 0x7FFFu + ((s >> 16u) & 1u)) >> 16u, 0x3FFu);
  }
  inline float p5_7e3_to_f32(uint c) {
    uint e = (c >> 7u) & 7u, m = c & 0x7Fu;
    return (e == 0u) ? (float(m) / 512.0f) : as_type<float>(((e + 124u) << 23u) | (m << 16u));
  }
  fragment float4 p5_7e3_add_ps(VOut in [[stage_in]], float4 dst [[color(0)]]) {
    float4 s = float4(in.col.rgb + dst.rgb, in.col.a);
    return float4(p5_7e3_to_f32(p5_f32_to_7e3(s.r)), p5_7e3_to_f32(p5_f32_to_7e3(s.g)),
                  p5_7e3_to_f32(p5_f32_to_7e3(s.b)), rint(saturate(s.a) * 3.0f) / 3.0f);
  }
  fragment float4 p5_tex_ps(
      VOut in [[stage_in]], texture2d<float> tex [[texture(0)]], sampler smp [[sampler(0)]]) {
    return tex.sample(smp, in.col.xy);
  }
  vertex VOut p5_rgb32f_vfetch_vs(
      uint vid [[vertex_id]], texture_buffer<float, access::read> vb [[texture(32)]]) {
    return VOut{float4(vb.read(vid * 2u).xyz, 1.0f), float4(vb.read(vid * 2u + 1u).xyz, 1.0f)};
  }
  """

nonisolated final class Phase5Harness {
  static let dim = 64
  static let xenos4x = [
    MTLSamplePosition(x: 0.25, y: 0.25),
    MTLSamplePosition(x: 0.25, y: 0.75),
    MTLSamplePosition(x: 0.75, y: 0.25),
    MTLSamplePosition(x: 0.75, y: 0.75),
  ]

  let device: any MTLDevice
  let queue: any MTL4CommandQueue
  let compiler: any MTL4Compiler
  let allocator: any MTL4CommandAllocator
  let bundledLib: any MTLLibrary
  let testLib: any MTLLibrary
  let guestBacking: UnsafeMutableRawPointer
  let guestRam: any MTLBuffer
  let scratchBuf: any MTLBuffer
  let viewPool: any MTLTextureViewPool
  let residencySet: any MTLResidencySet
  let argTable: any MTL4ArgumentTable
  let event: any MTLSharedEvent
  var nextFence: UInt64 = 1

  init() throws {
    guard let dev = MTLCreateSystemDefaultDevice() else {
      throw XCTSkip("Metal GPU unavailable in restricted sandbox.")
    }
    XCTAssertTrue(dev.supportsFamily(.apple9))
    XCTAssertTrue(dev.supportsFamily(.metal4))
    device = dev
    queue = try dev.makeMTL4CommandQueue(descriptor: MTL4CommandQueueDescriptor())
    compiler = try dev.makeCompiler(descriptor: MTL4CompilerDescriptor())
    allocator = try XCTUnwrap(dev.makeCommandAllocator())

    let url = try XCTUnwrap(
      Bundle.main.url(forResource: "XMetalShaders", withExtension: "metallib"))
    bundledLib = try dev.makeLibrary(URL: url)
    testLib = try Self.makeTestLib(compiler: compiler)

    var rawPtr: UnsafeMutableRawPointer?
    XCTAssertEqual(posix_memalign(&rawPtr, 16_384, 2 * 1024 * 1024), 0)
    guestBacking = try XCTUnwrap(rawPtr)
    memset(guestBacking, 0, 2 * 1024 * 1024)

    let shared: MTLResourceOptions = [.storageModeShared, .hazardTrackingModeUntracked]
    guestRam = try XCTUnwrap(
      dev.makeBuffer(
        bytesNoCopy: guestBacking, length: 2 * 1024 * 1024, options: shared, deallocator: nil)
    )
    scratchBuf = try XCTUnwrap(dev.makeBuffer(length: 256 * 1024, options: shared))

    let poolDesc = MTLResourceViewPoolDescriptor()
    poolDesc.resourceViewCount = 64
    viewPool = try dev.makeTextureViewPool(descriptor: poolDesc)

    let argDesc = MTL4ArgumentTableDescriptor()
    argDesc.maxBufferBindCount = 8
    argDesc.maxTextureBindCount = 64
    argDesc.maxSamplerStateBindCount = 8
    argDesc.initializeBindings = true
    argTable = try dev.makeArgumentTable(descriptor: argDesc)

    residencySet = try dev.makeResidencySet(descriptor: MTLResidencySetDescriptor())
    residencySet.addAllocation(guestRam)
    residencySet.addAllocation(scratchBuf)
    residencySet.commit()
    residencySet.requestResidency()
    queue.addResidencySet(residencySet)
    event = try XCTUnwrap(dev.makeSharedEvent())
  }

  private static func makeTestLib(compiler: any MTL4Compiler) throws -> any MTLLibrary {
    let opts = MTLCompileOptions()
    opts.languageVersion = .version4_1
    opts.mathMode = .safe
    opts.floatingPointConversionRoundingMode = .toNearestEven
    opts.preserveInvariance = true
    let libDesc = MTL4LibraryDescriptor()
    libDesc.source = kPhase5Msl41Source
    libDesc.options = opts
    return try compiler.makeLibrary(descriptor: libDesc)
  }

  deinit {
    residencySet.endResidency()
    free(guestBacking)
  }

  func makeTex2D(
    format: MTLPixelFormat,
    storage: MTLStorageMode,
    usage: MTLTextureUsage,
    samples: Int = 1,
    mips: Bool = false
  ) throws -> any MTLTexture {
    let desc = MTLTextureDescriptor()
    desc.textureType = samples > 1 ? .type2DMultisample : .type2D
    desc.pixelFormat = format
    desc.width = Self.dim
    desc.height = Self.dim
    desc.sampleCount = samples
    desc.mipmapLevelCount = mips ? 7 : 1
    desc.storageMode = storage
    desc.hazardTrackingMode = .untracked
    desc.usage = usage
    if storage == .private && format != .depth32Float_stencil8 { desc.compressionType = .lossless }
    let tex = try XCTUnwrap(device.makeTexture(descriptor: desc))
    if storage != .memoryless {
      residencySet.addAllocation(tex)
      residencySet.commit()
    }
    return tex
  }

  func makeBuf(_ len: Int, shared: Bool = false) throws -> any MTLBuffer {
    let opts: MTLResourceOptions =
      shared
      ? [.storageModeShared, .hazardTrackingModeUntracked]
      : [.storageModePrivate, .hazardTrackingModeUntracked]
    let buf = try XCTUnwrap(device.makeBuffer(length: len, options: opts))
    residencySet.addAllocation(buf)
    residencySet.commit()
    return buf
  }

  func write<T>(_ value: T, offset: Int) -> UInt64 {
    withUnsafeBytes(of: value) { raw in
      if let base = raw.baseAddress {
        memcpy(scratchBuf.contents().advanced(by: offset), base, raw.count)
      }
    }
    return scratchBuf.gpuAddress + UInt64(offset)
  }

  func writeArray<T>(_ values: [T], offset: Int) -> UInt64 {
    values.withUnsafeBytes { raw in
      if let base = raw.baseAddress {
        memcpy(scratchBuf.contents().advanced(by: offset), base, raw.count)
      }
    }
    return scratchBuf.gpuAddress + UInt64(offset)
  }

  func writeDepthParams(base: UInt32, offset: Int) -> UInt64 {
    let dim = UInt32(Self.dim)
    return write(
      DepthTransferParams(
        w0: SIMD4(base, dim, 0, 0),
        w1: SIMD4(dim, dim, 0, 0),
        w2: SIMD4(1, 2, 0, 3),
        w3: SIMD4(dim, 0, 0, 0)
      ),
      offset: offset
    )
  }

  func renderPso(
    vs: String,
    ps: String,
    format: MTLPixelFormat,
    samples: Int = 1
  ) throws -> any MTLRenderPipelineState {
    let vsFn = MTL4LibraryFunctionDescriptor()
    vsFn.library = testLib
    vsFn.name = vs
    let psFn = MTL4LibraryFunctionDescriptor()
    psFn.library = testLib
    psFn.name = ps
    let desc = MTL4RenderPipelineDescriptor()
    desc.vertexFunctionDescriptor = vsFn
    desc.fragmentFunctionDescriptor = psFn
    desc.rasterSampleCount = samples
    desc.colorAttachmentMappingState = .inherited
    desc.colorAttachments[0].pixelFormat = format
    desc.colorAttachments[0].blendingState = .disabled
    return try compiler.makeRenderPipelineState(descriptor: desc)
  }

  func tilePso(format: MTLPixelFormat, samples: Int) throws -> any MTLRenderPipelineState {
    let fn = MTL4LibraryFunctionDescriptor()
    fn.library = bundledLib
    fn.name = "edram_tile_resolve_color"
    let desc = MTL4TileRenderPipelineDescriptor()
    desc.tileFunctionDescriptor = fn
    desc.rasterSampleCount = samples
    desc.threadgroupSizeMatchesTileSize = true
    desc.colorAttachments[0].pixelFormat = format
    return try compiler.makeRenderPipelineState(descriptor: desc)
  }

  func computePso(_ name: String) throws -> any MTLComputePipelineState {
    let fn = MTL4LibraryFunctionDescriptor()
    fn.library = bundledLib
    fn.name = name
    let desc = MTL4ComputePipelineDescriptor()
    desc.computeFunctionDescriptor = fn
    return try compiler.makeComputePipelineState(descriptor: desc)
  }

  func makeSwizzleView(
    tex: any MTLTexture,
    swizzle: MTLTextureSwizzleChannels,
    slot: Int
  ) -> MTLResourceID {
    let vd = MTLTextureViewDescriptor()
    vd.pixelFormat = tex.pixelFormat
    vd.textureType = .type2D
    vd.levelRange = 0..<1
    vd.sliceRange = 0..<1
    vd.swizzle = swizzle
    return viewPool.setTextureView(texture: tex, descriptor: vd, index: slot)
  }

  func beginPass(
    _ cmd: any MTL4CommandBuffer,
    color: any MTLTexture,
    depth: (any MTLTexture)? = nil,
    clearColor: MTLClearColor = MTLClearColorMake(0, 0, 0, 1),
    loadDepth: Bool = false
  ) throws -> any MTL4RenderCommandEncoder {
    let rp = MTL4RenderPassDescriptor()
    rp.renderTargetWidth = Self.dim
    rp.renderTargetHeight = Self.dim
    rp.tileWidth = 16
    rp.tileHeight = 16
    rp.supportColorAttachmentMapping = true
    rp.colorAttachments[0].texture = color
    rp.colorAttachments[0].loadAction = .clear
    rp.colorAttachments[0].storeAction = color.storageMode == .memoryless ? .dontCare : .store
    rp.colorAttachments[0].clearColor = clearColor
    if let depth {
      rp.depthAttachment.texture = depth
      rp.depthAttachment.loadAction = loadDepth ? .load : .clear
      rp.depthAttachment.storeAction = depth.storageMode == .memoryless ? .dontCare : .store
      rp.stencilAttachment.texture = depth
      rp.stencilAttachment.loadAction = loadDepth ? .load : .clear
      rp.stencilAttachment.storeAction = depth.storageMode == .memoryless ? .dontCare : .store
    }
    if color.sampleCount == 4 { rp.samplePositions = Self.xenos4x }
    let enc = try XCTUnwrap(cmd.makeRenderCommandEncoder(descriptor: rp))
    let map = MTLLogicalToPhysicalColorAttachmentMap()
    map[0] = 0
    enc.setColorAttachmentMap(map)
    let full = Double(Self.dim)
    enc.setViewport(
      MTLViewport(originX: 0, originY: 0, width: full, height: full, znear: 0, zfar: 1))
    return enc
  }

  func copyBufToTex(
    _ comp: any MTL4ComputeCommandEncoder,
    buf: any MTLBuffer,
    offset: Int,
    rowBytes: Int,
    tex: any MTLTexture,
    level: Int = 0
  ) {
    let side = Self.dim >> level
    comp.copy(
      sourceBuffer: buf,
      sourceOffset: offset,
      sourceBytesPerRow: rowBytes,
      sourceBytesPerImage: 0,
      sourceSize: MTLSize(width: side, height: side, depth: 1),
      destinationTexture: tex,
      destinationSlice: 0,
      destinationLevel: level,
      destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
    )
  }

  func readback(_ cmd: any MTL4CommandBuffer, tex: any MTLTexture, buf: any MTLBuffer) throws {
    let comp = try XCTUnwrap(cmd.makeComputeCommandEncoder())
    comp.barrier(afterQueueStages: .fragment, beforeStages: .blit, visibilityOptions: .device)
    comp.copy(
      sourceTexture: tex,
      sourceSlice: 0,
      sourceLevel: 0,
      sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
      sourceSize: MTLSize(width: Self.dim, height: Self.dim, depth: 1),
      destinationBuffer: buf,
      destinationOffset: 0,
      destinationBytesPerRow: 256,
      destinationBytesPerImage: 0
    )
    comp.endEncoding()
  }

  func readRgba(_ buf: any MTLBuffer) -> [Float] {
    let ptr = buf.contents().bindMemory(to: UInt8.self, capacity: Self.dim * 256)
    var out = [Float](repeating: 0, count: Self.dim * Self.dim * 4)
    for py in 0..<Self.dim {
      for px in 0..<Self.dim {
        for ch in 0..<4 {
          out[(py * Self.dim + px) * 4 + ch] = Float(ptr[py * 256 + px * 4 + ch]) / 255.0
        }
      }
    }
    return out
  }

  func run(_ encode: (any MTL4CommandBuffer) throws -> Void) throws {
    allocator.reset()
    let cmd = try XCTUnwrap(device.makeCommandBuffer())
    cmd.beginCommandBuffer(allocator: allocator)
    try encode(cmd)
    cmd.endCommandBuffer()
    let fence = nextFence
    nextFence += 1
    queue.commit([cmd])
    queue.signalEvent(event, value: fence)
    XCTAssertTrue(event.wait(untilSignaledValue: fence, timeoutMS: 5_000))
  }
}
