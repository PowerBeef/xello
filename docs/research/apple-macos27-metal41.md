# Apple Silicon, macOS 27 & Metal 4.1 Ground-Truth Platform Architecture for X-Metal

**Target System:** Ground-up Xbox 360 Emulator ("X-Metal") for Apple Silicon Macs  
**Target Platform Baseline:** macOS 27.x (Apple Silicon only), Xcode 27.2, Metal 4.1 (`MTLLanguageVersion4_1`), Swift 6.4.2 + C++23  
**Verification Date:** November 29, 2026  

---

## 0. Verification Provenance & Local Host Baseline

### Verification Methodology & Tooling Transparency
Every API, class, protocol, enum, struct, entitlement, and hardware capability in this report is tagged with its verification provenance:
- **`[SDK]`** — Verified directly from the installed `MacOSX27.2.sdk` headers under `/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/`.
- **`[Xcode Docs]`** — Verified directly from Xcode 27.2 bundled documentation under `/Applications/Xcode.app/Contents/PlugIns/IDEIntelligenceChat.framework/Versions/A/Resources/AdditionalDocumentation/`.
- **`[Host]`** — Verified directly on the local Apple Silicon machine via `sw_vers`, `uname`, `sysctl`, `xcodebuild`, and `xcrun`.
- **`[Web/Apple Docs]`** — Cross-verified via web search against `developer.apple.com`, WWDC 2025/2026 disclosures, and Swift.org documentation.

> **MCP Note:** The `sosumi` and `axiom` MCP tool invocations were not exposed in this worker's tool environment; instead, all macOS 27 / Metal 4.1 / MetalFX / GameController / CoreAudio / pthread / SwiftUI APIs were verified directly against the **authoritative local `MacOSX27.2.sdk` headers and Xcode 27.2 bundled documentation**, eliminating SDK mismatch or hallucination risk, and cross-checked with web searches for WWDC 2025/2026, Hardened Runtime, Game Mode, `libmetalirconverter`, and Apple Silicon TSO details.

### Local Development Host Ground Truth `[Host]`

| Property | Measured Value | Architectural Significance for X-Metal |
| :--- | :--- | :--- |
| **OS Version** | `macOS 27.2.1` (Build `26B131`, Darwin `27.2.0`, `RELEASE_ARM64_T8152`) | Native macOS 27 target matches local host — zero SDK gap. |
| **SoC / CPU** | **Apple M6** (`12` physical cores, `3` performance tiers) | Tier 0 (`Super`): 2 cores (192 KB L1I, 128 KB L1D, 20 MB shared L2)<br>Tier 1 (`Performance`): 4 cores (128 KB L1I, 64 KB L1D, 20 MB L2)<br>Tier 2 (`Efficiency`): 6 cores (160 KB L1I, 96 KB L1D, 8 MB shared L2) |
| **Unified Memory** | `17,179,869,184` bytes (**16 GB UMA**) | 512 MB Xbox 360 guest RAM represents just 3.1% of system RAM. |
| **Hardware Page Size** | `hw.pagesize = 16384` (**16 KB**) | Core emulation design constraint vs. Xbox 360 4 KB / 64 KB / 16 MB guest pages. |
| **Cache Line Size** | `hw.cachelinesize = 128` (**128 bytes**) | Exact 1:1 match with Xenon PPC64's 128-byte cache line (`dcbz128` / reservation granule)! |
| **Xcode & SDK** | **Xcode 27.2** (`27B52`), `MacOSX27.2.sdk` | Ships full Metal 4.1, MetalFX 4, Swift 6.4.2, and Clang 21.0.0 headers. |
| **C++ Compiler** | `Apple clang 21.0.0` (`clang-2100.4.1.1`), target `arm64-apple-darwin27.2.0` | Full C++23 support + Swift/C++ direct interoperability. |
| **Swift Compiler** | `Apple Swift 6.4.2` (`swiftlang-6.4.2.1.9`), target `arm64-apple-macosx27.2.0` | Strict concurrency, `Span`, `InlineArray`, `~Copyable`, `@c`, direct C++23 interop. |
| **Kernel GPU Sysctls** | `debug.iogpu.metal4_disable_async_mapping = 0`, `iogpu.dynamic_lwm = 1` | Confirms Metal 4 async mapping & dynamic wired memory management active in kernel. |

> **Local Host / Sandbox Toolchain Note (`[Host]`):** Under the standard terminal sandbox, `xcrun metal --version` exits with `cannot execute tool 'metal' due to missing Metal Toolchain; use: xcodebuild -downloadComponent MetalToolchain` (note: on macOS 27, Xcode's Metal Toolchain Cryptex lookup can also fail with sandbox `EPERM`, so Phase 2 builds should verify `xcrun metal --version` unsandboxed and install the Metal Toolchain component if genuinely absent). Runtime shader compilation via `MTL4Compiler` uses the OS framework compiler.

### macOS 27 Apple Silicon-Only Platform Cutoff `[SDK]`
Inspection of `MacOSX27.2.sdk` confirms that **macOS 27 formally deprecates Intel/discrete-GPU Metal paths** (`API_DEPRECATED(..., macos(..., 27.0))`):
- `MTLGPUFamilyMac2`, `MTLGPUFamilyCommon1/2/3` (replaced by `MTLGPUFamilyApple*`)
- `MTLStorageModeManaged`, `MTLResourceStorageModeManaged`, `MTLBuffer/didModifyRange:`, `MTLBlitCommandEncoder/synchronizeResource:` ("Managed storage has no effect on Apple Silicon, use Shared storage instead")
- `MTLPixelFormatDepth24Unorm_Stencil8`, `MTLPixelFormatX24_Stencil8`, `MTLDevice/isDepth24Stencil8PixelFormatSupported` ("Never supported on Apple Silicon — Use `MTLPixelFormatDepth32Float_Stencil8` instead")
- `MTLStoreActionOptions` ("Store action options have no effect on Apple Silicon")
- `MTLDeviceWasAddedNotification` / `MTLDeviceWasRemovedNotification`, `MTLCommandBufferErrorDeviceRemoved`, `MTL4CommandQueueErrorDeviceRemoved`, `remoteStorageBuffer/Texture`, `peerGroupID`, `isLowPower`, `isHeadless`, `isRemovable`
- New GPU families declared in `MTLDevice.h`: `MTLGPUFamilyApple10 = 1010` (M5/A19) and `MTLGPUFamilyApple11 = 1011` (M6/A20), alongside `MTLGPUFamilyMetal4 = 5002` (`macos(26.0)`).

**Implication for X-Metal:** X-Metal can adopt an **Apple Silicon-only, UMA-native, TBDR-first, Metal 4.1-only** graphics architecture with zero Intel/discrete-GPU/Managed-storage dead code.

---

## 1. Metal 4.0 & Metal 4.1 Architecture for the Xenos R500 GPU

### 1.1 Metal 4.0 Foundation (`macos(26.0)`) — Explicit Low-Overhead Command & Resource Model `[SDK]`

Metal 4 introduces a parallel `MTL4*` API surface engineered for explicit, multi-threaded, low-CPU-overhead submission that maps closely to how a console GPU command processor (Xenos PM4 ring buffer) drives hardware:

| Metal 4 Protocol / Class | Verified Key Methods & Properties `[SDK]` | Mapping to X-Metal (Xenos R500 Emulation) |
| :--- | :--- | :--- |
| **`MTL4CommandAllocator`** (`MTL4CommandAllocator.h`) | `device.newCommandAllocator()`, `allocatedSize`, `reset()` | Pre-allocated per-frame-in-flight command memory pool (e.g., triple-buffered ring of allocators). Zero per-frame heap churn when decoding PM4 command streams; `reset()` once GPU signals frame completion via `MTLSharedEvent`. |
| **`MTL4CommandBuffer`** (`MTL4CommandBuffer.h`) | `device.newCommandBuffer()`, `beginCommandBufferWithAllocator:options:`, `endCommandBuffer()`, `useResidencySet:`, `renderCommandEncoderWithDescriptor:options:`, `computeCommandEncoder()`, `machineLearningCommandEncoder()`, `writeTimestampIntoHeap:atIndex:`, `resolveCounterHeap:withRange:intoBuffer:waitFence:updateFence:` | Decoupled from `MTL4CommandQueue` and reusable across frames. One allocator services one active command buffer at a time; multiple allocators enable parallel multi-threaded PM4 / suspending-resuming render pass encoding. |
| **`MTL4CommandQueue`** (`MTL4CommandQueue.h`) | `device.newMTL4CommandQueueWithDescriptor:error:`, `commit:count:options:` (`MTL4CommitOptions` + `MTL4CommitFeedback` GPU timestamps/errors), `signalEvent:value:`, `waitForEvent:value:`, `signalDrawable:`, `waitForDrawable:`, `addResidencySet:` (up to **32 unique residency sets** per queue), `updateTextureMappings:`, `updateBufferMappings:` | Batched array submission (`commit:count:`) with explicit synchronization (`MTLEvent`/`MTLSharedEvent` for Xenos PM4 `EVENT_WRITE_EXT` / GPU fence wait-back to PPC CPU!) and explicit drawable acquire/release (`waitForDrawable:` / `signalDrawable:`). |
| **`MTL4RenderCommandEncoder`** (`MTL4RenderCommandEncoder.h`) | `setArgumentTable:atStages:`, `setColorAttachmentMap:` (`MTLLogicalToPhysicalColorAttachmentMap`), `drawPrimitives:`, `drawIndexedPrimitives:` taking raw `MTLGPUAddress`, `drawMeshThreadgroups:...`, `dispatchThreadsPerTile:`, `executeCommandsInBuffer:`, `setDepthTestMinBound:maxBound:`, `writeTimestampWithGranularity:afterStage:intoHeap:atIndex:` | Supports **suspending/resuming parallel render passes** (`MTL4RenderEncoderOptionSuspending` / `MTL4RenderEncoderOptionResuming`), raw 64-bit `MTLGPUAddress` index/indirect buffers (pointing directly into guest RAM!), and native **depth bounds testing** (`setDepthTestMinBound:maxBound:`). **Critical:** Legacy hardware tessellation (`drawPatches:`) is **absent** from `MTL4RenderCommandEncoder`. |
| **`MTL4ComputeCommandEncoder`** (`MTL4ComputeCommandEncoder.h`) | Unified **compute + blit + acceleration structure + tensor copy** encoder (`stages` bitmask tracks `MTLStageDispatch`, `MTLStageBlit`, `MTLStageAccelerationStructure`): `dispatchThreads:`, `copyFromBuffer:toTexture:`, `copyFromTexture:toBuffer:`, `fillBuffer:`, `generateMipmapsForTexture:`, `copyFromTensor:...`, `setImageblockWidth:height:`, `setArgumentTable:` | Massive win for Xenos emulation: texture untiling compute shaders, `memexport` buffer fills, eDRAM resolve copies, and depth/stencil blits (`MTLBlitOptionDepthFromDepthStencil` / `StencilFromDepthStencil`) execute inside **one unified encoder** without breaking passes or paying blit-encoder creation overhead. |
| **`MTL4ArgumentTable`** (`MTL4ArgumentTable.h`) | `MTL4ArgumentTableDescriptor`: `maxBufferBindCount` (max **31**), `maxTextureBindCount` (max **128**), `maxSamplerStateBindCount` (max **16**), `supportAttributeStrides`. Methods: `setAddress:atIndex:`, `setAddress:attributeStride:atIndex:`, `setResource:atBufferIndex:`, `setTexture:atIndex:`, `setSamplerState:atIndex:` | Replaces per-draw `setVertexBuffer:` / `setFragmentTexture:` Obj-C call storms. Metal snapshots the argument table at draw/dispatch time, allowing X-Metal to mutate only dirty Xenos fetch constants / vertex buffer GPU addresses / texture `MTLResourceID`s between draws. |
| **`MTLResidencySet`** (`MTLResidencySet.h`, `CAMetalLayer.h`) | `addAllocation:`, `addAllocations:count:`, `removeAllocation:`, `commit()`, `requestResidency()`, `endResidency()`; `CAMetalLayer.residencySet` (`macos(26.0)`) | Bulk explicit residency replaces per-encoder `useResource:` overhead. X-Metal maintains a persistent residency set for guest RAM (`MTLBuffer`), eDRAM backing textures, texture cache heaps, and attaches `CAMetalLayer.residencySet` directly to the queue. |
| **`MTLTextureViewPool`** (`MTLTextureViewPool.h`, `MTLResourceViewPool.h`) | `MTLResourceViewPoolDescriptor(resourceViewCount:)`, `baseResourceID`, `setTextureView:atIndex:`, `setTextureView:descriptor:atIndex:`, `setTextureViewFromBuffer:descriptor:offset:bytesPerRow:atIndex:` -> returns `MTLResourceID` | Eliminates Obj-C `MTLTexture` view allocation churn! Xenos games constantly alias texture formats, swizzles, mip ranges, and raw buffer views (`vfetch`/`tfetch`). `MTLTextureViewPool` stamps lightweight hardware descriptors directly into a pre-allocated table slot. |
| **`MTL4Compiler` & Caching** (`MTL4Compiler.h`, `MTL4Archive.h`, `MTL4PipelineDataSetSerializer.h`, `MTL4LinkingDescriptor.h`) | Sync & async (`MTL4CompilerTask`) compilation of libraries, render/mesh/tile/compute/ML PSOs, `MTL4BinaryFunction` (`MTL4BinaryFunctionOptionPipelineIndependent`), `MTL4StitchedFunctionDescriptor`, `MTL4CompilerTaskOptions.lookupArchives`, `MTL4PipelineDataSetSerializer` (`serializeAsArchiveAndFlushToURL:error:`, `serializeAsPipelinesScriptWithError:`), **unspecialized pipeline specialization** (`newRenderPipelineStateBySpecializationWithDescriptor:pipeline:error:`) | Decouples shader compilation from `MTLDevice`, supports on-disk binary archive persistence (`MTL4Archive`) per Xbox 360 Title ID, and eliminates PSO combinatorial stutters via unspecialized render pipelines + parallel background compilation. |

#### Explicit Barrier, Pass & Hazard Model (`MTL4CommandEncoder.h`) `[SDK]`
Metal 4 removes implicit per-resource hazard tracking overhead on command buffers and replaces it with three explicit stage-to-stage barriers plus `MTLFence`:
1. **Consumer Barrier** — `barrierAfterQueueStages:beforeStages:visibilityOptions:`: waits for specified stages from *prior encoders* on the same queue before executing `beforeStages` in the current encoder. (Place as late as possible near the consuming draw/dispatch so the GPU can overlap independent work.)
2. **Producer Barrier** — `barrierAfterStages:beforeQueueStages:visibilityOptions:`: ensures work in the current encoder completes before specified stages in *subsequent encoders* begin.
3. **Intra-Pass Barrier** — `barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:`: synchronizes commands within the *same* encoder (e.g., compute texture untile -> compute resolve or `MTLStageBlit` -> `MTLStageDispatch` inside a unified `MTL4ComputeCommandEncoder`).
4. **Visibility / Cache Coherence (`MTL4VisibilityOptions`)**:
   - `MTL4VisibilityOptionNone`: execution barrier only (no cache flush).
   - `MTL4VisibilityOptionDevice`: flushes caches to GPU device memory coherence point (standard write-to-read hazards: e.g., `memexport` or compute untile -> vertex/fragment read).
   - `MTL4VisibilityOptionResourceAlias`: flushes caches to maintain consistency across **aliased virtual addresses / placement sparse / heap-aliased resources** (essential when Xenos aliases eDRAM tiles or reinterprets guest RAM between `memexport` buffer writes and texture views!).

---

### 1.2 What Is Newly Introduced in Metal 4.1 (`macos(27.0)`) `[SDK]` `[Web/Apple Docs]`

Diffing every `API_AVAILABLE(macos(27.0))` declaration across `Metal.framework` and `MetalFX.framework` in `MacOSX27.2.sdk` (corroborated by WWDC 2026 disclosures) establishes the exact **Metal 4.1** feature set:

| Metal 4.1 Addition | Exact Verified Symbols `[SDK]` | Direct Impact on X-Metal |
| :--- | :--- | :--- |
| **MSL 4.1** | `MTLLanguageVersion4_1` (`MTLLibrary.h`) | Target shader standard for X-Metal's UCODE -> MSL compiler; unlocks Metal 4.1 narrowing rounding controls, persistent kernel attributes, and tensor ops. |
| **Narrowing FP Rounding Mode** | `MTLCompileOptions.floatingPointConversionRoundingMode` (`MTLFloatingPointConversionRoundingModeToNearestEven`, `MTLFloatingPointConversionRoundingModeTowardZero`) (`MTLLibrary.h`) | Gives explicit control over float32 -> float16/narrowing conversions in translated Xenos shaders, reducing precision divergence against R500 ALU behavior. |
| **3-Component Packed RGB Texture Buffers** | `MTLPixelFormatRGB8Unorm/Snorm/Uint/Sint`, `MTLPixelFormatRGB16Unorm/Snorm/Uint/Sint/Float`, `MTLPixelFormatRGB32Uint/Sint/Float` (`MTLPixelFormat.h`) — *explicitly restricted to read-only `MTLTextureTypeTextureBuffer` (no `MTLTextureUsageShaderWrite`)* | **Direct Xenos `vfetch` win!** Xbox 360 games frequently pack 3-component vertex streams (`FMT_32_32_32_FLOAT`, `FMT_16_16_16_*`, `FMT_8_8_8_*` at 12/6/3-byte stride). Combined with `MTLTextureViewPool/setTextureViewFromBuffer:`, Metal 4.1 reads 3-component vertices natively from guest RAM without 4-channel padding or manual scalar unpacking! |
| **Per-View Texture `minLOD` Clamping** | `MTLTextureViewDescriptor.minLOD`, `MTLTexture.minLOD` (`MTLTexture.h`) | Maps Xenos `tfetch` per-descriptor `MIN_MIP_LEVEL` clamping directly onto lightweight `MTLTextureViewPool` views (applied after sampler LOD clamping and `levelRange` offset) — zero mip-chain recreation! |
| **Persistent Compute Kernels & Forward Progress** | `MTL4ComputePipelineDescriptor` & `MTLComputePipelineDescriptor`: `forwardProgressUsage` (`MTLForwardProgressUsageAutomatic`, `Weak`, `SIMDGroupParallel`), `contentionRelief` (`MTLContentionReliefAutomatic`, `None`), `optimizeForPersistentKernel`; `MTLComputePipelineState/recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:` (`MTL4ComputePipeline.h`, `MTLComputePipeline.h`, `MTLPipeline.h`, `MTLTypes.h`) | Enables deadlock-free, hardware-scheduled persistent GPU compute kernels (useful if X-Metal implements GPU-side work queues, tile-binning, or multi-stage software eDRAM/texture untiling pipelines with cross-SIMD-group synchronization). |
| **Low-Precision & Multi-Plane `MTLTensor` (M5/M6 Neural Accelerators)** | `MTLTensorDataTypeMetalFloat8E5M2`, `MetalFloat8E4M3`, `MetalFloat8UE8M0`, `MetalFloat4E2M1`, `UInt2`, `Int2`; `MTLTensorPlaneTypeData` / `Scales`; `MTLTensorAuxiliaryPlaneDescriptor`, `MTLTensorAuxiliaryPlaneDescriptorMap`; `MTLDevice/newTensorWithDescriptor:attachments:error:`; `MTL4ComputeCommandEncoder/copyFromTensor:...sourcePlane:...destinationPlane:` (`MTLTensor.h`, `MTLDevice.h`, `MTL4ComputeCommandEncoder.h`) | Exposes M5 (`Apple10`) and M6 (`Apple11`) GPU-embedded Neural Accelerators with block-scaled (block size 32, UE8M0 scales) FP8/FP4/Int2 tensors directly inside Metal shaders (`tensorOps`) and `MTL4MachineLearningCommandEncoder`. |
| **MetalFX 4.1 Enhancements** | `MTLFXTemporalScaler`: `outputResolutionMotionVectorsEnabled`, `jitteredMotionVectorsEnabled`, `reactiveMaskTextureUsage` (replacing `reactiveTextureUsage`), input/output subrectangle offsets (`colorContentOffsetX/Y`, `depthContentOffsetX/Y`, `motionContentOffsetX/Y`, `reactiveMaskContentOffsetX/Y`, `outputOffsetX/Y`).<br>`MTLFXFrameInterpolator`: `requiresPrevColorTexture` (opt-out so MetalFX manages prev frame), `worldToViewMatrix`, `viewToClipMatrix` (camera-only motion derivation), `distortionTextureEnabled`/`distortionTexture`, subrectangle offsets (`contentWidth/Height`, `outputOffsetX/Y`, etc.). (`MTLFXTemporalScaler.h`, `MTLFXFrameInterpolator.h`) | Subrectangle offsets cleanly support dynamic-resolution Xbox 360 framebuffers without cropping blits; `worldToViewMatrix`/`viewToClipMatrix` + `requiresPrevColorTexture = NO` simplify frame interpolation integration. |

---

### 1.3 Emulating Xenos 10 MB eDRAM on Apple Silicon TBDR

The Xbox 360's Xenos R500 is an early hybrid tiled architecture: a **10 MB on-die eDRAM daughter die** stores up to 2,048 tiles (`80×16` samples = `1,280` samples = `5,120` bytes per tile at 32bpp, or `10,240` bytes at 64bpp). All rendering targets eDRAM; games explicitly invoke **eDRAM Resolve** passes (with optional MSAA resolve, clear, exponent bias, or format conversion) to write rendered tiles back to 512 MB main RAM, and large framebuffers/MSAA often use **predicated tiling** (rendering a screen in 2–4 strips that fit inside 10 MB eDRAM).

Apple Silicon's **Tile-Based Deferred Rendering (TBDR)** GPU is an extraordinary natural fit for Xenos eDRAM — far superior to discrete desktop IMR (Immediate Mode Rendering) GPUs:

| Xenos eDRAM Feature | Apple Silicon TBDR Mechanism `[SDK]` `[Web/Apple Docs]` | Recommended X-Metal Strategy |
| :--- | :--- | :--- |
| **On-die 10 MB eDRAM bandwidth** | **32 KB on-chip Tile Memory** per GPU core (`Apple4`–`Apple11`), `MTL4RenderPassDescriptor.tileWidth` / `tileHeight`, `imageblockSampleLength`, `threadgroupMemoryLength` | Keep transient render targets and MSAA color/depth buffers in on-chip Tile Memory using **`MTLStorageModeMemoryless`** (`MTLLoadActionClear` / `MTLStoreActionDontCare` or `MTLStoreActionMultisampleResolve`) whenever a game resolves and discards eDRAM! Eliminates main-RAM round-trips entirely. |
| **Persistent / cross-pass eDRAM retention** | `MTLStorageModePrivate` + `MTLTextureCompressionTypeLossless` (default when `allowGPUOptimizedContents = YES`) | When a game reuses eDRAM contents across render passes or reads back resolved surfaces, back virtual eDRAM surfaces with private losslessly compressed textures (`MTLTextureCompressionTypeLossless`), cutting unified-RAM bandwidth while preserving exact bits. |
| **eDRAM Tile Aliasing & Render-Target Reinterpretation** (e.g., rendering color into the same eDRAM tile offsets previously used as depth, or reinterpreting RGBA8 <-> R32F) | **Two-tier hybrid architecture:**<br>1. **Fast Path (Native RT + Programmable Blending):** Native `MTLTexture` render targets per active eDRAM base/pitch/format, with compute-shader bit-copy sync on eDRAM base-address overlap.<br>2. **Exact Path (Tile-Memory / ROV eDRAM Emulation):** Explicit **Imageblocks** + **Programmable Blending** (`[[color(N)]]`) + **Raster Order Groups** (`[[raster_order_group(N)]]`, up to 4 groups on Apple GPUs) writing raw 32-bit/64-bit eDRAM words into an aliased eDRAM buffer/imageblock! | Unlike Vulkan/D3D12 where ROV (`FragmentShaderInterlock`) is slow or unsupported on many GPUs, Apple Silicon **Raster Order Groups + Programmable Blending** execute at full hardware tile-memory speed — giving X-Metal a clean escape hatch for games with pathological eDRAM aliasing (e.g., *Halo 3*, *Red Dead Redemption*, *Forza*). |
| **Xenos 2× / 4× MSAA & Custom Sample Patterns** | `MTL4RenderPassDescriptor/setSamplePositions:count:` (`MTLSamplePosition`), hardware MSAA resolve (`MTLStoreActionMultisampleResolve`), or custom **Tile Shader** (`MTL4TileRenderPipelineDescriptor` + `dispatchThreadsPerTile:`) resolve | Configure exact Xenos 2×/4× MSAA sample coordinates via `setSamplePositions:count:`. Use a **Tile Shader** inside the same render pass (reading all MSAA samples directly from on-chip Tile Memory before store!) when a game performs custom resolve filters, exponent-biased HDR resolves, or FP10/7e3 packing. |
| **FP10 / 7e3 (`FMT_2_10_10_10_FLOAT`)** — 3× unsigned 10-bit float (7-bit mantissa, 3-bit exponent, range `[0.0, 32.0)`) + 2-bit alpha | **No native Metal pixel format** (`MTLPixelFormatRG11B10Float` is 6e5/5e5, NOT 7e3, and lacks 2-bit alpha). | Back render target with **`MTLPixelFormatRGBA16Float`** (exact superset of 7e3's `[0, 32)` range and 7-bit mantissa precision!). Enforce 7e3 clamping/quantization and custom Xenos blend saturation via **Programmable Blending** in fragment shaders and pack/unpack exact 7e3 bits in the **Tile Shader / Compute Resolve** when resolving to guest RAM. |
| **`D24FS8` (20e4 24-bit float depth + 8-bit stencil) & `D24S8`** | **`MTLPixelFormatDepth24Unorm_Stencil8` is NEVER supported on Apple Silicon and is deprecated in macOS 27.0.** Use **`MTLPixelFormatDepth32Float_Stencil8`** (`MTLPixelFormat.h:333-334`). | Back both `D24S8` and `D24FS8` with `MTLPixelFormatDepth32Float_Stencil8`. For `D24FS8` (widely used with inverted depth `[1..0]` in *Halo 3*, *Gears of War*, *Mass Effect*), convert/quantize 20e4 <-> IEEE FP32 accurately during depth resolve/upload (and optionally clamp/round depth in shader when exact bit-equality is required) and use `MTLBlitOptionDepthFromDepthStencil` / `MTLBlitOptionStencilFromDepthStencil` in `MTL4ComputeCommandEncoder` for raw depth/stencil transfers. |
| **`EDRAM_16_16_16_16_EXPAND` / `16_16` signed `[-32, 32]`** | `MTLPixelFormatRGBA16Float` / `RG16Float` | Emulate signed fixed-point `[-32, 32]` range seamlessly in `RGBA16Float` with shader-side scale/bias (or programmable blending) and exact packing on eDRAM resolve. |
| **Xenos Textures (BC1–BC5, DXN, DXT3A, DXT5A, CTX1, tiled/endian-swapped)** | `MTLDevice.supportsBCTextureCompression` (native `BC1`–`BC7` on Apple Silicon), `MTLTextureSwizzleChannels`, `MTLTextureViewDescriptor.minLOD` (Metal 4.1) | Untile & endian-swap on GPU via compute kernels inside `MTL4ComputeCommandEncoder` directly from the shared guest-RAM `MTLBuffer`. Map `DXT5A` -> `BC4`, `DXN` -> `BC5` (with swizzle), and decompress Xenos-exclusive `CTX1` / `DXT3A` in compute to `RGBA8Unorm` / `R8Unorm`. |

---

### 1.4 Xenos Shader Pipeline -> Metal 4.1

#### Direct Xenos UCODE -> MSL 4.1 vs. `libmetalirconverter` / LLVM AIR
- **Why NOT `libmetalirconverter` (`Metal Shader Converter`) `[Web/Apple Docs]`:** `libmetalirconverter` translates **Microsoft DXIL** (DirectX 12 SM 6.x bytecode) into Metal IR (`.metallib`) while emulating DX12 Root Signatures over Argument Buffers. Xenos shaders are **R500 VLIW microcode (`UCODE`)**, NOT DXIL. Translating `UCODE -> HLSL/DXIL -> libmetalirconverter -> Metal IR` adds a massive double-translation pipeline, cannot directly emit Apple Silicon TBDR **Programmable Blending / Imageblocks / Raster Order Groups / Tile Shaders**, and injects DX12 binding-emulation overhead that Metal 4's `MTL4ArgumentTable` + `MTLTextureViewPool` avoids completely.
- **Why NOT Direct LLVM AIR Bitcode Generation:** Apple's AIR (Apple Intermediate Representation) bitcode format is private, undocumented, and changes across macOS/Xcode releases. Targeting it directly creates severe maintenance fragility.
- **Recommended Pipeline — Direct Xenos UCODE -> IR -> MSL 4.1 (`MTLLanguageVersion4_1`) `[SDK]`:**
  1. Disassemble & lift Xenos R500 VLIW ALU + Fetch microcode into a clean SSA shader IR (optimizing dead channels, constant folding, and control-flow structuring).
  2. Emit idiomatic **MSL 4.1** configured with:
     - `MTLCompileOptions.languageVersion = MTLLanguageVersion4_1`
     - `MTLCompileOptions.mathMode = MTLMathModeSafe` (or `MTLMathModeRelaxed` where NaN/Inf preservation suffices; avoids `Fast` breaking Xbox 360 NaN/0*Inf shader idioms!)
     - `MTLCompileOptions.floatingPointConversionRoundingMode` (Metal 4.1) for deterministic narrowing float conversions
     - `MTLCompileOptions.preserveInvariance = YES` for multi-pass Z-prepass invariance!
  3. Compile asynchronously via **`MTL4Compiler`** (`newLibraryWithDescriptor:completionHandler:` and `newRenderPipelineStateWithDescriptor:compilerTaskOptions:completionHandler:`) with `device.shouldMaximizeConcurrentCompilation = YES`.

#### Mapping Xenos-Specific Shader Features to Metal 4.1
1. **`vfetch` (Pull-Model Vertex Fetching):**  
   Xenos has no fixed-function vertex input layout; vertex shaders execute arbitrary `vfetch` instructions with byte-swap, format decode, stride, and offset specified in fetch constants.
   - **Metal 4.1 Mapping:** Bind the 512 MB guest-RAM `MTLBuffer` (or sliced vertex ranges via `MTLGPUAddress`) directly in `MTL4ArgumentTable` (`setAddress:atIndex:`), OR create zero-overhead typed buffer views via `MTLTextureViewPool/setTextureViewFromBuffer:` — utilizing **Metal 4.1's new 3-component `MTLPixelFormatRGB8/16/32*` texture buffer formats** for packed 3-component vertex streams without padding!
   - This eliminates `MTLVertexDescriptor` combinatorial PSO proliferation entirely: the same vertex shader PSO works across arbitrary runtime vertex layouts!
2. **`memexport` (Arbitrary Scatter-Write from Vertex/Pixel Shaders):**  
   Xenos shaders can scatter-write up to 5 × 128-bit registers (`eM0..eM4`) to arbitrary guest physical memory (`eA`) for GPU skinning, particle simulation, or stream-out.
   - **Metal 4.1 Mapping:** Pass a writable `device uint32_t*` GPU address pointing directly into the UMA shared guest-RAM `MTLBuffer` via `MTL4ArgumentTable`. Translated MSL writes endian-swapped elements directly to guest RAM. Follow with an explicit `barrierAfterStages:MTLStageVertex|MTLStageFragment beforeQueueStages:... visibilityOptions:MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias` so subsequent draws/computes (or PPC CPU after `MTLSharedEvent`) observe coherent `memexport` results.
3. **Xenos Hardware Tessellation -> Metal 4 Object + Mesh Shaders `[SDK]`:**  
   - **Critical Verified Fact:** `MTL4RenderCommandEncoder.h` has **zero** legacy tessellation methods (`setTessellationFactorBuffer:`, `drawPatches:`, `drawIndexedPatches:` were dropped in Metal 4).
   - **Metal 4.1 Mapping:** Translate Xenos continuous, discrete, and adaptive tessellation (triangle/quad/line patches, e.g., *Viva Piñata*, *Halo Wars*, *Banjo-Kazooie: Nuts & Bolts*) directly to **`MTL4MeshRenderPipelineDescriptor`** (Object + Mesh shaders dispatched via `drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:`). The Object shader evaluates Xenos tessellation factors & passes patch descriptors in `[[payload]]` (`payloadMemoryLength`); the Mesh shader evaluates the translated Xenos domain/vertex shader and emits triangle primitives directly to the rasterizer. (If a tessellated draw also uses `memexport` without rasterization, dispatch a Compute shader instead.)
4. **Eliminating Shader/PSO Stutters (4-Layer Strategy) `[SDK]`:**
   - **Layer 1 — Bindless + Pull-Model Decoupling:** `MTL4ArgumentTable` + `MTLTextureViewPool` + pull-model `vfetch` removes vertex-layout and resource-binding permutations from PSO keys.
   - **Layer 2 — Metal 4 Unspecialized Flexible Pipelines:** Compile initial render PSOs with `MTL4BlendStateUnspecialized`, `MTLPixelFormatUnspecialized`, and `MTL4LogicalToPhysicalColorAttachmentMappingStateInherited` (dynamically remapping MRT outputs on the encoder via `setColorAttachmentMap:` + `MTLLogicalToPhysicalColorAttachmentMap`!). Specialize hot variants asynchronously in the background via `MTL4Compiler/newRenderPipelineStateBySpecializationWithDescriptor:pipeline:error:` — drastically shrinking cold-cache PSO count!
   - **Layer 3 — Parallel Async Compilation:** Set `device.shouldMaximizeConcurrentCompilation = YES` and run `MTL4Compiler` background tasks on Efficiency cores so guest CPU threads on Super/Performance cores never stall.
   - **Layer 4 — Persistent On-Disk `MTL4Archive` per Title ID:** Attach an **`MTL4PipelineDataSetSerializer`** (`MTL4PipelineDataSetSerializerConfigurationCaptureBinaries`) to `MTL4CompilerDescriptor.pipelineDataSetSerializer`, periodically flush via `serializeAsArchiveAndFlushToURL:error:`, and pass loaded `MTL4Archive` instances via `MTL4CompilerTaskOptions.lookupArchives` on subsequent launches for near-instantaneous PSO warm-up.

---

### 1.5 MetalFX, `MTL4MachineLearningCommandEncoder` / `MTLTensor`, `CAMetalDisplayLink` & EDR/HDR

#### MetalFX in Metal 4.1 (`MetalFX.framework`) `[SDK]` `[Web/Apple Docs]`
All four MetalFX effects expose first-class Metal 4 protocols (`MTL4FX*`) constructed with an `MTL4Compiler` and encoded directly into `MTL4CommandBuffer` (`encodeToCommandBuffer:`):

| MetalFX 4 Protocol | Verified macOS 27 Additions `[SDK]` | X-Metal Use Case & Real-World Applicability |
| :--- | :--- | :--- |
| **`MTL4FXSpatialScaler`** | Metal 4 `encodeToCommandBuffer:` | **Tier-1 Default Upscaler (100% compatibility).** Requires ONLY color input — works on every Xbox 360 game (720p / sub-720p like *Halo 3* 1152×640 or *GTA IV* 1152×640 -> 4K/5K Retina displays) with zero motion vectors or depth heuristics. |
| **`MTL4FXTemporalScaler`** | `outputResolutionMotionVectorsEnabled`, `jitteredMotionVectorsEnabled`, `reactiveMaskTextureUsage`, subrectangle offsets (`colorContentOffsetX/Y`, `depthContentOffsetX/Y`, `motionContentOffsetX/Y`, `reactiveMaskContentOffsetX/Y`, `outputOffsetX/Y`) + M5/M6 neural temporal upscaling | **Opt-In Enhanced Upscaler.** Subrectangle offsets map cleanly to dynamic-resolution-scaling Xbox 360 titles without intermediate crop blits. Requires jittered rendering + depth + motion vectors (available via camera-matrix hooks, game patches, or optical-flow motion estimation). |
| **`MTL4FXFrameInterpolator`** | `requiresPrevColorTexture = NO` (internal history tracking), `worldToViewMatrix` & `viewToClipMatrix` (derives camera-only motion from depth!), `distortionTexture`, `uiTexture`/`uiTextureComposited`, subrectangle offsets (`contentWidth/Height`, `outputOffsetX/Y`, etc.) | **30fps -> 60/120Hz Smooth Motion (Opt-In).** Particularly exciting for 30fps-locked Xbox 360 classics on 120Hz ProMotion Macs. **Honest Caveat:** Without per-object motion vectors or separated HUD (`uiTexture`), fast-moving foreground characters and HUD elements can exhibit warping/ghosting; best paired with camera-matrix hooks + optional optical-flow motion vectors (or user toggle). |
| **`MTL4FXTemporalDenoisedScaler`** | `reactiveMaskTextureUsage`, Metal 4 `encodeToCommandBuffer:` | **Not for baseline emulation.** Designed for noisy ray-traced/path-traced outputs; reserve strictly for hypothetical future ray-tracing mod packs. |

#### `MTL4MachineLearningCommandEncoder` & `MTLTensor`: Where Useful vs. Where NOT to Force It `[SDK]` `[Web/Apple Docs]`
- **Where NOT to Force It:** Never insert ML encoders into Xenos rasterization, eDRAM emulation, shader translation, or PPC64 execution. Emulation correctness demands deterministic bit-exact semantics and minimal frame latency.
- **Where It Genuinely Adds Value (Optional Post-Processing on M5/M6 Neural Accelerators):**
  - **GPU-Inline Optical Flow / Motion Vector Estimation:** Running a lightweight quantized FP8/FP4 (`MTLTensorDataTypeMetalFloat8E4M3` / `MetalFloat4E2M1` with `MTLTensorPlaneTypeScales` UE8M0 auxiliary planes) optical-flow network via `MTL4MachineLearningCommandEncoder` (`dispatchNetworkWithIntermediatesHeap:`) directly on the `MTL4CommandBuffer` GPU timeline can synthesize dense motion vectors for games that don't expose them, unlocking high-quality `MTL4FXFrameInterpolator` / `MTL4FXTemporalScaler` without CPU-GPU synchronization or CoreML dispatch overhead!
  - **Optional Neural Texture Super-Resolution / Post-Process AA:** Inline shader `tensorOps` or ML-encoder post-passes for retro HUD/FMV sharpening without leaving the Metal 4 command buffer.

#### `CAMetalDisplayLink` (120 Hz ProMotion VRR) & EDR/HDR Output `[SDK]`
- **Frame Pacing & Low Latency (`CAMetalDisplayLink.h`, `CAMetalLayer.h`):**
  - Drive presentation with **`CAMetalDisplayLink`** (`initWithMetalLayer:`, `preferredFrameRateRange`, `preferredFrameLatency`) rather than legacy `CVDisplayLink` or blocking `nextDrawable` loops.
  - Read `CAMetalDisplayLinkUpdate.targetTimestamp` and `targetPresentationTimestamp` to lock Xbox 360 VBlank interrupts (`VdSwap` / 30 Hz or 60 Hz guest pacing) tightly to ProMotion VRR refresh intervals (e.g., exact 30/60/120 Hz divisors with zero 3:2 judder and minimal input-to-photon latency).
  - **Verified Metal 4 Presentation Sequence:**
    1. Attach `layer.residencySet` (`macos(26.0)`) to `MTL4CommandQueue` once (`addResidencySet:`).
    2. Inside `metalDisplayLink:needsUpdate:`, grab `let drawable = update.drawable`.
    3. Encode frame into `MTL4CommandBuffer`, end encoding.
    4. Call `queue.waitForDrawable(drawable)` -> `queue.commit([cmdBuf], count: 1, options: opts)` -> `queue.signalDrawable(drawable)` -> `drawable.present(atTime: update.targetPresentationTimestamp)` (or `drawable.present()`).
- **Native EDR / HDR Output (`CAMetalLayer.h`):**
  - Many flagship Xbox 360 titles rendered lighting natively in linear HDR into FP10 `7e3` or `RGBA16Float` eDRAM buffers (*Halo 3*, *Gears of War*, *Forza Motorsport 3/4*, *Alan Wake*) before compressing to 8-bit SDR.
  - Setting `CAMetalLayer.wantsExtendedDynamicRangeContent = YES`, `pixelFormat = MTLPixelFormatRGBA16Float` (or `MTLPixelFormatBGR10_XR` / `BGRA10_XR`), `colorspace = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3)`, and optional `EDRMetadata` (`CAEDRMetadata`) allows X-Metal to output true Extended Dynamic Range ("Auto-HDR" or pre-tonemap HDR hook) directly onto MacBook Pro XDR / Studio Display XDR panels!

---

## 2. Apple Silicon CPU & Memory Innovations for Xenon PPC64

### 2.1 Apple Silicon ARM64 ISA Mapping for Xenon PPC64 `[Host]` `[Web/Apple Docs]`

The Xbox 360's **Xenon CPU** is a 3.2 GHz, **3-core, 6-hardware-thread (2-way SMT)**, **in-order**, **big-endian** PowerPC 64-bit processor with **128-byte cache lines** and **VMX128** (AltiVec extended from 32 to 128 × 128-bit vector registers, plus dot-product and permute extensions).

Below is the verified mapping from the local **Apple M6** `sysctl hw.optional.arm.*` ISA matrix (applicable across M3/M4/M5/M6 where noted) to X-Metal's ARM64 JIT backend:

| ARM64 / Apple Silicon ISA Feature | Verified on Local M6 (`sysctl`) `[Host]` | Xenon PPC64 JIT Translation Win |
| :--- | :--- | :--- |
| **`REV` / `REV16` / `REV32` / `REV64`** (base A64) | Always present (A64 baseline) | Single-cycle hardware big-endian <-> little-endian byte swaps on scalar guest loads/stores (`lwz`, `ld`, `lhz`, `stw`, `std`, `sth`). Eliminates multi-instruction swap sequences; pair with `LDR`/`STR` fusion in the JIT register allocator (and elide swaps for byte-accesses `lbz`/`stb` and byte-reversed `lwbrx`/`stwbrx`!). |
| **NEON (`AdvSIMD`) + `AdvSIMD_HPFPCvt` + `FEAT_FP16`** | `AdvSIMD = 1`, `FEAT_FP16 = 1`, `AdvSIMD_HPFPCvt = 1` | Primary backend for **VMX128**: 128-bit `FMLA` maps `vmaddfp`, `TBL` maps `vperm`/`vpermwi`, `REV32`/`REV64` handles big-endian vector loads/stores, `FCVTN`/`FCVTL` accelerates `vpkd3d`/`vupkd3d` half-float packing. **Register-pressure note:** A64 has 32 × 128-bit `V0..V31` vs. VMX128's 128 vector registers (`vr0..vr127`) — hot-register caching + direct L1D spill into a 128-byte-aligned `PPCContext` struct keeps spill latency minimal (128 KB L1D on M6 Super cores). |
| **AMX / SME / SME2 / SME2.1** | `FEAT_SME = 1`, `FEAT_SME2 = 1`, `FEAT_SME2p1 = 1`, `sme_max_svl_b = 64` (512-bit streaming vectors) | **Do NOT use for per-instruction VMX128 JIT codegen!** Entering/exiting Streaming SVE mode (`SMSTART`/`SMSTOP`) flushes/zeros NEON register state and incurs pipeline transition cost that would destroy basic-block JIT throughput. Reserve SME2/AMX strictly for bulk host-side tasks (Accelerate `vDSP` audio mixing/FFT, offline tools). |
| **`FEAT_LSE` & `FEAT_LSE2` + `FEAT_LRCPC` / `FEAT_LRCPC2`** | `FEAT_LSE = 1`, `FEAT_LSE2 = 1`, `FEAT_LRCPC = 1`, `FEAT_LRCPC2 = 1` | Maps PPC64 load-linked/store-conditional (`lwarx`/`ldarx`/`stwcx.`/`stdcx.`). Use `LDAXR`/`STLXR` for exact LL/SC loops when short, or `CASAL` (`FEAT_LSE`) for emulated reservation-table compare-and-swap (avoids livelock under heavy 6-thread contention while preserving PPC 128-byte reservation granule semantics!). `FEAT_LSE2` guarantees single-copy atomicity for aligned/16-byte accesses; `FEAT_LRCPC2` (`LDAPR`) provides fast acquire loads. |
| **`FEAT_FRINTTS`** | `FEAT_FRINTTS = 1` | Hardware `FRINT32Z`/`FRINT64Z`/`FRINT32X`/`FRINT64X` instructions saturate out-of-range floats identically to integer conversion clamping, dramatically simplifying PPC `fctiw`/`fctiwz`/`fctid`/`fctidz` edge-case emulation (NaN / overflow clamping). |
| **`FEAT_AFP` & `FEAT_FPMR` & `FP_SyncExceptions`** | `FEAT_AFP = 1`, `FEAT_FPMR = 1`, `FP_SyncExceptions = 1` | `FEAT_AFP` exposes Alternate Floating-Point (`FPCR.AH`) semantics (flush-to-zero / default-NaN handling without trashing IEEE modes), useful when matching VMX128's non-IEEE Java/NJ (flush-to-zero) mode vs. scalar PPC IEEE-754 FPU! |
| **`FEAT_CSSC` & `FEAT_FAMINMAX` & `FEAT_CRC32`** | `FEAT_CSSC = 1`, `FEAT_FAMINMAX = 1`, `FEAT_CRC32 = 1` | `FEAT_CSSC` (`CNT`/`ABS`/`SMIN`/`SMAX`/`UMIN`/`UMAX`) accelerates PPC integer bit-ops (`cntlzw`, `cntlzd`, `popcnt`) and saturating VMX helpers. `FEAT_CRC32` accelerates ultra-fast 4 KB sub-page content hashing for dirty-page / SMC verification! |
| **`FEAT_JSCVT`** | `FEAT_JSCVT = 1` | JavaScript-specific `FJCVTZS` (modulo-2³² float->int32); **not** directly applicable to PPC `fctiwz` (which saturates rather than wraps). Do not misuse for PPC float-to-int. |
| **`FEAT_BTI`, `FEAT_PAuth` / `PAuth2` / `FPAC` / `PAuth_LR`, `FEAT_MTE4`** | `FEAT_BTI = 1`, `FEAT_PAuth = 1`, `FEAT_FPAC = 1`, `FEAT_PAuth_LR = 1`, `FEAT_MTE4 = 1` | Standard third-party macOS apps compile for `arm64` (not `arm64e`), so JIT code does not require PAC signing internally; however, C++ <-> JIT trampolines and indirect call tables should keep clean `arm64` ABI alignment and be `BTI`-ready (`BTI j`/`BTI c` at block entry points costs 0 cycles on non-BTI pages and future-proofs against stricter macOS code-integrity policies). `FEAT_MTE4` is useful in Debug/ASan-like host memory checks. |
| **128-Byte Cache Lines (`hw.cachelinesize = 128`)** | `128` bytes `[Host]` | **Exact match to Xenon PPC64!** `dcbz128` zeroes one native Apple Silicon cache line; aligning `PPCContext` per-thread structs and emulated reservation granules to 128 bytes eliminates false sharing across all 6 emulated guest threads. |

#### Core-Tier Thread Scheduling on Apple Silicon (M3–M6) `[Host]`
On the local 12-core Apple M6 (`2 Super` + `4 Performance` + `6 Efficiency` cores), there are **6 high-performance cores (2 Super + 4 Performance)** — an exact 1:1 match for Xenon's **6 hardware threads**!
- Run the 6 Xenon guest PPC threads and the Xenos GPU command-processor thread at `QOS_CLASS_USER_INTERACTIVE` (or `QOS_CLASS_USER_INITIATED`) so XNU schedules them onto the `Super` and `Performance` clusters.
- Run asynchronous `MTL4Compiler` shader compilation, disk `MTL4Archive` serialization, and VFS/STFS/GOD decompression at `QOS_CLASS_UTILITY` so XNU steers them to the `6 Efficiency` cores — isolating guest emulation from shader-compile CPU contention!

---

### 2.2 JIT Execution on macOS (Apple Silicon) `[SDK]` `[Web/Apple Docs]`

#### Hardened Runtime Entitlements: `allow-jit` vs. `allow-unsigned-executable-memory`
- **`com.apple.security.cs.allow-jit` (REQUIRED & RECOMMENDED):** Permits creating writable+executable memory **strictly through `mmap(..., MAP_JIT)`**, with hardware per-thread W^X enforcement. Fully supported by Apple Developer ID **Notarization**.
- **`com.apple.security.cs.allow-unsigned-executable-memory` (AVOID):** Broad escape hatch allowing arbitrary unsigned pages to be marked executable *without* `MAP_JIT` (e.g., `mprotect(PROT_EXEC)` or non-`MAP_JIT` dual-mapped `mach_vm_remap`). Apple explicitly discourages this entitlement unless legacy code cannot use `MAP_JIT`. **X-Metal does NOT need `allow-unsigned-executable-memory` if designed properly around `MAP_JIT`.**
- **`com.apple.security.cs.jit-write-allowlist` (Optional Defense-in-Depth) `[SDK]`:** Verified in `pthread/pthread.h:595-727`. Replaces unrestricted `pthread_jit_write_protect_np` with statically allowlisted callbacks (`PTHREAD_JIT_WRITE_ALLOW_CALLBACKS_NP(...)` + `pthread_jit_write_with_callback_np(cb, ctx)` + `pthread_jit_write_freeze_callbacks_np()`), preventing ROP/JOP gadgets from toggling JIT writeability.

#### W^X Strategy: Per-Thread `MAP_JIT` Toggle vs. Dual-Mapping (`mach_vm_remap`)
| Dimension | `MAP_JIT` + `pthread_jit_write_protect_np` (Recommended) | Dual-Mapping (`mach_vm_remap` RW + RX views) |
| :--- | :--- | :--- |
| **Hardware Mechanism** | Hardware per-thread `APRR`/`SPRR` permission register toggle in user space (~10–30 ns, **no syscall**!) | Two distinct virtual addresses mapped to the same physical pages (`RW-` alias + `R-X` alias) |
| **Entitlements & Notarization** | Clean `com.apple.security.cs.allow-jit` only; 100% Apple-sanctioned and future-proof | Fails on `MAP_JIT` pages; requires `allow-unsigned-executable-memory` and risks future macOS hardening blocks |
| **Multi-Threaded Architecture Win** | Because `pthread_jit_write_protect_np` is **per-thread**, guest CPU execution threads stay permanently in **execute mode (`1`)** while a dedicated background/inline compilation path (or dedicated JIT-emitter thread) holds **write mode (`0`)**, emits batched blocks, calls **`sys_icache_invalidate(start, len)`** (`libkern/OSCacheControl.h`), and atomically publishes the code pointer! | Avoids toggling on single-threaded emission, but breaks strict W^X isolation across threads because the writable alias is always globally addressable |
| **Instruction Cache Coherence** | **Mandatory:** `sys_icache_invalidate(addr, size)` (emits `DC CVAU` + `DSB ISH` + `IC IVAU` + `DSB ISH` + `ISB`) before any thread executes newly written or patched ARM64 instructions! | Same — `sys_icache_invalidate` on the executable alias is still mandatory |

**X-Metal JIT Design Rule:** Allocate the ARM64 code cache with `mmap(nullptr, cacheSize, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0)`. Verify `pthread_jit_write_protect_supported_np()`. Batch basic-block/function emissions per `pthread_jit_write_protect_np(0)` -> emit -> `sys_icache_invalidate` -> `pthread_jit_write_protect_np(1)` window (or dedicate a writer thread holding `0` while all 6 guest threads remain permanently at `1`), and keep the code cache within ±128 MB so direct ARM64 `B`/`BL` branch linking works without trampolines!

---

### 2.3 Memory Architecture, the 16 KB Page Challenge, UMA Zero-Copy & Hardware TSO

#### 1. The 16 KB Host Page vs. Xbox 360 4 KB / 64 KB / 16 MB Page Challenge `[Host]`
Apple Silicon enforces a fixed **16 KB (`0x4000`) hardware page size** (`hw.pagesize = 16384`), whereas Xbox 360 titles allocate across three guest page granularities:
- **64 KB (`0x10000`) and 16 MB (`0x1000000`) guest pages:** Clean integer multiples of 16 KB (`4×` and `1024×`). Host `mach_vm_protect` / `mprotect` and `mach_vm_remap` work at exact 1:1 granularity with zero friction.
- **4 KB (`0x1000`) guest pages:** **Four 4 KB guest pages occupy a single 16 KB host page.** This creates two concrete emulation challenges that X-Metal must design around from Day 1:
  1. **Writewatch / Dirty-Page Tracking & Self-Modifying Code (SMC):** Protecting a 4 KB guest page with `mprotect(PROT_READ)` actually write-protects the entire surrounding **16 KB host page**, causing false-positive `SIGBUS`/`SIGSEGV` (or Mach exception `EXC_BAD_ACCESS`) faults when adjacent 4 KB sub-pages are written.  
     *X-Metal Mitigation:* Maintain a **4 KB sub-page shadow state table** (tracking per-4 KB guest permissions, dirty bits, and `FEAT_CRC32` content hashes). When a 16 KB host fault fires, unprotect the 16 KB page, mark only the faulting 4 KB sub-page (or re-verify sub-page hashes on GPU consume), and avoid putting hot CPU-written 4 KB allocations and GPU-watched textures on the same 16 KB page where the kernel HLE controls allocation placement (`NtAllocateVirtualMemory` / `MmAllocatePhysicalMemoryEx` — align physical/virtual allocations to 16 KB whenever guest flags allow!).
  2. **Non-16 KB-Aligned Virtual-to-Physical Remaps & Mixed Permissions:** If a game maps two non-contiguous 4 KB physical pages inside the same 16 KB virtual range (or sets `PAGE_READONLY` next to `PAGE_READWRITE` inside one 16 KB host page), host MMU remapping cannot express it directly.  
     *X-Metal Mitigation:* Fast-path direct host-pointer loads/stores (single base-register + guest-address offset!) for all 16 KB-compatible regions (which covers >95% of Xbox 360 allocations, especially the 64 KB/16 MB heaps and physical mirrors), with a **compact software page-table / slow-path trap or JIT helper fallback** exclusively for sub-16 KB-misaligned or mixed-permission 4 KB pages.

#### 2. Zero-Copy Physical RAM Mirrors via `mach_vm_remap` `[SDK]`
The Xbox 360 maps its **512 MB unified physical RAM** simultaneously into multiple fixed virtual address aliases:
- `0x00000000–0x3FFFFFFF` / `0x40000000–0x7FFFFFFF` / `0x80000000–0x9FFFFFFF`: virtual/XEX heaps (4 KB / 64 KB / 16 MB)
- **`0xA0000000–0xBFFFFFFF`**: Primary physical RAM mirror (**64 KB pages**, cached)
- **`0xC0000000–0xDFFFFFFF`**: Physical RAM mirror (**16 MB pages**, write-combined / GPU-mapped)
- **`0xE0000000–0xFFFFFFFF`**: Physical RAM mirror (**4 KB pages**, cached, with a **`0x1000` physical offset** relative to physical RAM base)

Because 512 MB (`0x20000000`) is an exact multiple of Apple Silicon's 16 KB host page (`32,768` pages), X-Metal allocates **one 4 GB contiguous virtual address reservation** via `mach_vm_allocate` (or `mmap(PROT_NONE)`), creates a dedicated **16 KB-aligned 512 MB physical RAM backing mapping**, and uses **`mach_vm_remap`** (`mach/mach_vm.h`, with `copy = FALSE`, `VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE`) to alias that exact physical RAM backing cleanly at zero copy cost into `0xA0000000`, `0xC0000000`, and 16 KB-aligned `0xE0000000`:
- **Critical 16 KB `mach_vm_remap` Alignment Constraint for `0xE0000000`:** Because `mach_vm_remap` enforces 16 KB (`0x4000`) alignment on **both** source and destination addresses, the kernel **cannot** directly remap `0xE0000000` to `physicalRAMBase + 0x1000`. Instead, `mach_vm_remap` maps the 16 KB-aligned 512 MB backing cleanly at `0xA0000000`, `0xC0000000`, and aligned `0xE0000000`, while the `0x1000` physical offset for `0xE0000000` guest accesses is applied in address translation / JIT base math (while `0xA0000000` and `0xC0000000` execute as single-instruction `LDR`/`STR` + `REV` relative to a dedicated ARM64 base register such as `X28`).

#### 3. Unified Memory Architecture (UMA) Zero-Copy CPU<->GPU Bridge `[SDK]`
This is X-Metal's **single biggest architectural advantage** over PC/Windows emulators (where discrete GPUs sit behind PCIe and force endless CPU->GPU staging uploads and GPU->CPU readbacks):
- On Apple Silicon (`device.hasUnifiedMemory == YES`), X-Metal wraps the dedicated 16 KB-aligned 512 MB physical RAM backing directly into a single **`MTLBuffer`** via:
  ```objc
  id<MTLBuffer> guestRAMBuffer = [device newBufferWithBytesNoCopy:physicalRAMBackingRW
                                                           length:512ULL * 1024 * 1024
                                                          options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                                      deallocator:nil];
  ```
- **What this unlocks immediately:**
  1. **Zero-copy `vfetch` & Index Buffers:** Xenos vertex buffers and index buffers live directly in `guestRAMBuffer`. Pass `guestRAMBuffer.gpuAddress + guestPhysAddr` straight into `MTL4ArgumentTable/setAddress:atIndex:` and `MTL4RenderCommandEncoder/drawIndexedPrimitives:...indexBuffer:`!
  2. **Zero-copy `memexport`:** GPU `memexport` shaders write directly into `guestRAMBuffer` at `guestPhysAddr`, immediately visible to the Xenon PPC64 CPU upon `MTLSharedEvent` completion — zero staging readback buffers!
  3. **Zero-copy GPU Texture Untiling Source:** Xenos tiled/swizzled textures in guest RAM are read directly by a Metal 4 compute kernel from `guestRAMBuffer` and written into GPU-optimized `MTLStorageModePrivate` + `MTLTextureCompressionTypeLossless` `MTLTexture`s inside the unified `MTL4ComputeCommandEncoder` — zero CPU staging copy!
  4. **Zero `didModifyRange:` Overhead:** `MTLStorageModeManaged` and `didModifyRange:` are deprecated in macOS 27.0; `MTLStorageModeShared` is natively cache-coherent across CPU and GPU submission boundaries on Apple Silicon!
- **Coherence, Writewatch Safety & Alignment Guardrails:**
  - **Dedicated Permanently-RW Backing Guardrail (CRITICAL):** `newBufferWithBytesNoCopy:` **must** wrap a **dedicated, permanently `PROT_READ | PROT_WRITE` 512 MB host mapping** (`physicalRAMBackingRW`) of the physical RAM pages — **never** one of the CPU-facing virtual mirrors (`0xA0000000` / `0xC0000000` / `0xE0000000` or virtual heaps) whose page protections are mutated by `mprotect` / `mach_vm_protect` for writewatch dirty-page tracking or SMC invalidation. Because `mach_vm_remap` creates independent virtual-protection entries over the same underlying physical pages, CPU writewatch faults on the guest mirrors never conflict with or break Metal's shared GPU buffer view!
  - `physicalRAMBackingRW` and `length` must be multiples of `vm_page_size` (16 KB).
  - Add `guestRAMBuffer` once to X-Metal's persistent `MTLResidencySet` attached to `MTL4CommandQueue`.
  - GPU reads/writes are guaranteed coherent with CPU reads/writes at **command-buffer commit / `MTLSharedEvent` signal boundaries** (NOT lock-free mid-flight concurrent CPU+GPU mutation of the same cache line without synchronization — Xenos PM4 ring-buffer submission and `EVENT_WRITE_EXT` fences provide exact natural sync points!).

#### 4. Apple Silicon Hardware TSO Mode — Availability & Applicability `[Web/Apple Docs]`
- **Hardware Reality:** Apple Silicon cores contain a hardware Total Store Order toggle (`ACTLR_EL1.TSOEN`) built for Rosetta 2 x86-64 translation.
- **macOS Policy Reality:** On macOS, hardware TSO is **strictly private to XNU / Rosetta 2** — there is **no public API, no public `sysctl`, and no third-party entitlement** to enable hardware TSO for native ARM64 processes.
- **Architectural Verdict for X-Metal: Hardware TSO is NOT needed (and would be counter-productive)!**  
  Unlike x86-64 (TSO), **Xenon PowerPC is already a weakly-ordered architecture** closely aligned with ARM64's native relaxed memory model. Xbox 360 games explicitly emit PowerPC memory barriers whenever ordering is required:
  - `sync` (`hwsync`) -> ARM64 `DMB ISH`
  - `lwsync` -> ARM64 `DMB ISH` (or `DMB ISHLD` / acquire-release `LDAR`/`STLR` when paired with locks; conservative `DMB ISH` is 100% sound and fast on M-series)
  - `eieio` -> ARM64 `DMB ISHST` (or `DMB ISH` for MMIO-visible stores)
  - `isync` -> ARM64 `ISB` (plus `DMB ISHLD` where guest code relies on `isync` as an import/acquire barrier after a conditional branch!)
  - Running natively in ARM64's relaxed model maximizes Apple Silicon out-of-order load/store throughput across all 6 guest threads.

---

## 3. Audio, Input, Game Mode & App Shell (macOS 27)

### 3.1 Low-Latency XMA / XAudio2 Audio Pipeline `[SDK]`

Xbox 360 games output audio at **48 kHz** via **XAudio2** (up to 6 channels / 5.1 surround), processing in **256-sample (5.33 ms)** mixing blocks fed by hardware-decoded **XMA / XMA2** streams (modified WMA Pro decoded in **512-sample / 10.67 ms** native frames).

| Layer | Recommended macOS 27 API `[SDK]` | Why This Choice |
| :--- | :--- | :--- |
| **Output HAL** | **CoreAudio AUHAL** (`AudioToolbox`: `kAudioUnitSubType_HALOutput`, `kAudioOutputUnitProperty_EnableIO`, `CoreAudio`: `kAudioDevicePropertyBufferFrameSize`) in **C++23** | Direct, allocation-free C callback at 48 kHz with 128–256 frame buffers (**2.67–5.33 ms** hardware latency — exact match to Xbox 360's 5.33 ms XAudio2 frame quantum!). Avoid `AVAudioEngine` on the hot emulator output path (higher graph overhead and Obj-C/Swift indirection; reserve `AVAudioEngine` only if needed for non-critical UI audio). |
| **Real-Time Scheduling (Audio Workgroups)** | **`os_workgroup_t`** via `kAudioDevicePropertyIOThreadOSWorkgroup` / `kAudioOutputUnitProperty_OSWorkgroup` + **`AudioWorkIntervalCreate`** (`AudioToolbox/AudioWorkInterval.h`, `OS_CLOCK_MACH_ABSOLUTE_TIME`) | Joins X-Metal's real-time audio mixing thread to the hardware output device's workgroup and wraps the asynchronous XMA2 decode worker in a deadline-driven work interval so macOS schedules audio deterministically without dropouts even under heavy CPU/GPU load. |
| **Language Safety Constraint** | **100% C++23 real-time audio path** | `AudioWorkInterval.h:52-53` explicitly documents: *"the Swift runtime is unsafe for use on realtime threads"* (and marks `AudioWorkIntervalCreate` `__SWIFT_UNAVAILABLE_MSG`). Lock-free SPSC ring buffer between XMA2/XAudio2 producer and AUHAL render callback must contain zero Swift calls, zero Obj-C messaging, zero heap allocations, and zero mutexes. |
| **SIMD DSP & Resampling** | **Accelerate `vDSP`** (`vDSP_vflt16`, `vDSP_vsmul`, `vDSP_vma`, `vDSP_desamp`, `vDSP_fft_zrip`) | Hardware-vectorized (NEON / AMX-accelerated) float32 channel mixing, 5.1 -> stereo/Spatial downmix, dynamic micro-resampling (smoothly compensating guest vs. host audio clock drift without clicks), and IMDCT acceleration for native XMA/XMA2 decoding. |

---

### 3.2 Input (`GameController` Framework on macOS 27) `[SDK]`

- **Controller Support (`GCXboxGamepad.h`, `GCExtendedGamepad`, `GCDevicePhysicalInput`):**
  - Native zero-config support for Bluetooth & USB **Xbox Wireless Controllers** (Xbox One S, Xbox Series X|S, Xbox Elite Series 2 including `paddleButton1..4` and `buttonShare`), PlayStation DualSense (`GCDualSenseGamepad`), DualShock 4, Switch Pro, and MFi controllers.
  - **Legacy Wired Xbox 360 USB Controllers Caveat:** Apple's `GameController` framework targets modern HID/Bluetooth Xbox One/Series controllers; original wired Xbox 360 controllers use Microsoft's proprietary XUSB protocol and are **not** natively enumerated as `GCXboxGamepad` on macOS — support them only via an optional secondary user-space USB/IOKit/DriverKit backend if desired, keeping `GameController` as the primary zero-friction input API.
- **Rumble / Haptics vs. Adaptive Triggers (Exact Hardware Mapping):**
  - **Xbox 360 XInput Dual-Motor Rumble (`wLeftMotorSpeed`, `wRightMotorSpeed`):** Map via **`GCDeviceHaptics`** (`GCDeviceHaptics.h`, `GCDeviceHapticsLocality.h`) by instantiating two `CHHapticEngine` instances (`GCHapticsLocalityLeftHandle` for the low-frequency heavy motor, `GCHapticsLocalityRightHandle` for the high-frequency motor) and updating continuous haptic events with dynamic intensity parameters (`CHHapticDynamicParameter`) so rumble updates smoothly without stopping/restarting patterns.
  - **Xbox Impulse Triggers:** `GCHapticsLocalityLeftTrigger` and `GCHapticsLocalityRightTrigger` expose trigger rumble motors on Xbox One/Series controllers (available for optional enhanced feedback).
  - **Adaptive Resistive Triggers (`GCDualSenseAdaptiveTrigger`):** Specific to **Sony DualSense** controllers (modes: `Feedback`, `Weapon`, `Vibration`, `SlopeFeedback`, 10 discrete positions) — **not** present on Xbox hardware; usable purely as an optional enhancement for DualSense players.
- **Xbox Guide / Home Button Handling — NEW in macOS 27 (`GCControllerHomeButtonSettingsManager.h`) `[SDK]`:**
  - Historically on macOS, pressing the Xbox Guide button launched macOS Games / Game Center / Launchpad instead of reaching the emulator.
  - macOS 27 introduces **`GCControllerHomeButtonSettingsManager`** (`API_AVAILABLE(macos(27.0))`):
    1. Request in-app handling by setting `controller.physicalInputProfile.buttons[GCInputButtonHome].preferredSystemGestureState = GCSystemGestureStateDisabled`.
    2. Inspect `readControllerHomeButtonInAppActionWithError:` to check if the system is set to `GCControllerHomeButtonSettingInAppActionDefer` (or `Disabled`).
    3. If the system overrides the Guide button, prompt the user with a one-click button calling `openControllerHomeButtonSettingsForActivity:GCControllerHomeButtonSettingsCustomizeInAppActionActivity error:` to jump straight to System Settings!

---

### 3.3 macOS Game Mode & Info.plist Configuration `[Web/Apple Docs]`

| Info.plist Key | Status on macOS 27 | Configuration & Behavior |
| :--- | :--- | :--- |
| **`LSSupportsGameMode`** | **Current & Required** (`macos(26.0)+`) | Set Boolean **`YES`**. Explicitly opts X-Metal into macOS Game Mode when full-screen: throttles background system daemons, prioritizes CPU/GPU scheduling, doubles Bluetooth Xbox/DualSense controller polling rate, and minimizes AirPods/Bluetooth audio latency. |
| **`LSApplicationCategoryType`** | Active | Set String **`public.app-category.games`** for consistent OS/LaunchServices classification alongside `LSSupportsGameMode`. |
| **`GCSupportsGameMode`** | **Deprecated** (iOS 18.0–18.6) | Do **not** use; formally replaced by `LSSupportsGameMode`. |
| **`NSSupportsAutomaticGraphicsSwitching`** | **Obsolete / No-Op on Apple Silicon & macOS 27** | Legacy Intel MacBook Pro dual-GPU (iGPU + dGPU) key. Completely irrelevant on Apple Silicon's single unified GPU (and macOS 27 drops Intel Macs). Omit. |

---

### 3.4 Swift 6.4.2 + C++23 Interoperability & macOS 27 Liquid Glass UI `[SDK]` `[Xcode Docs]` `[Web/Apple Docs]`

#### Recommended Hybrid Language Architecture
- **C++23 Emulation Core (`XMetalCore`, Apple Clang 21.0.0, `-std=c++23`):**
  - Xenon PPC64 ARM64 JIT (`MAP_JIT` / `pthread_jit_write_protect_np`), 4 GB guest memory & `mach_vm_remap`, Xenos PM4 processor & UCODE->MSL 4.1 compiler, **Metal 4.1 renderer** (via **`metal-cpp`** updated for Metal 4 or a thin Objective-C++23 `MTL4` layer where Swift/Obj-C headers lead `metal-cpp` releases), CoreAudio AUHAL + `AudioWorkInterval` + `vDSP` real-time audio, XEX2/STFS/GDFX VFS, and Xbox 360 kernel HLE.
- **Swift 6.4.2 Native App Shell (`XMetalApp`, `-cxx-interoperability-mode=default`):**
  - **Swift 6.2–6.4 Concurrency (`Swift-Concurrency-Updates.md`) `[Xcode Docs]`:** Enable Approachable Concurrency with `@MainActor` default actor isolation for the UI target, isolated protocol conformances (`extension Model: @MainActor Protocol`), and explicit `@concurrent` functions for offloading library scanning / artwork decoding / archive I/O — guaranteeing compile-time data-race safety without fighting spurious `Sendable` friction on UI state.
  - **Zero-Overhead Swift 6.4 <-> C++23 Interop (`Swift-InlineArray-Span.md`, `[Web/Apple Docs]`):**
    - Bridge C++23 `std::span` <-> Swift **`Span` / `MutableSpan` / `RawSpan`** for zero-copy, lifetime-checked inspection of frame telemetry, controller snapshots, and game metadata.
    - Bridge C++ move-only handles (`std::unique_ptr` / RAII engine handles) to Swift **`~Copyable`** non-copyable types with zero ARC overhead.
    - Use **`InlineArray<count, Element>`** for fixed-size UI/input structs (e.g., 4-player controller slots, frame-time ring graphs) without heap allocations.
    - Use standardized **`@c`** (SE-0495) for C-ABI callback hooks from C++23 to Swift where direct C++ templates aren't desired.

#### Native macOS 27 Liquid Glass UI (`SwiftUI` & `AppKit`) `[Xcode Docs]`
Verified from Xcode 27.2's `SwiftUI-Implementing-Liquid-Glass-Design.md` and `AppKit-Implementing-Liquid-Glass-Design.md`:
- **Game Library, Settings & Inspector Shell (SwiftUI):**
  - Use `NavigationSplitView` with `.background` extension under the sidebar and `.scrollExtensionMode(.underSidebar)` for modern macOS 27 cover-art browsing.
  - Apply `.glassEffect(.regular.interactive(), in: .rect(cornerRadius: 16))` and `.buttonStyle(.glass)` / `.buttonStyle(.glassProminent)` wrapped inside **`GlassEffectContainer(spacing:)`** (with `@Namespace` + `.glassEffectID(_:in:)` / `.glassEffectUnion(id:namespace:)` for smooth morphing transitions when opening the in-game Quick Menu or Performance HUD!).
- **In-Game Floating Overlay over `CAMetalLayer` (AppKit / SwiftUI):**
  - When embedding the `CAMetalLayer`-backed emulator viewport inside an `NSView`, overlay translucent pause/guide menus or subtle HUD pills with **`NSGlassEffectView`** inside an **`NSGlassEffectContainerView`** (reducing compositing passes).
  - **Critical Performance Rule from Apple's AppKit Liquid Glass Docs `[Xcode Docs]`:** *"Liquid Glass effects require significant GPU resources — use them strategically for important UI elements."* During active gameplay, **hide/unmount all `NSGlassEffectView` / `.glassEffect()` overlays** so WindowServer backdrop blur passes do not compete with X-Metal's `MTL4CommandQueue` GPU frame budget; only instantiate/reveal Liquid Glass surfaces when the user invokes the Xbox Guide / Pause overlay or HUD!

---

## 4. Architectural Summary & Key Decisions for Phase 2

1. **Zero-Copy UMA First:** Back the 512 MB Xbox 360 physical RAM once on a 16 KB boundary in a **dedicated permanently-`PROT_READ|PROT_WRITE` host mapping**, alias it via `mach_vm_remap` into `0xA0000000` (64 KB), `0xC0000000` (16 MB), and 16 KB-aligned `0xE0000000` (4 KB; handling the `0x1000` physical offset in address translation / JIT base math), and wrap the dedicated permanently-RW backing (never a writewatched CPU mirror) in one `MTLStorageModeShared` `MTLBuffer` (`newBufferWithBytesNoCopy:`) for zero-copy `vfetch`, index buffers, `memexport`, and GPU compute texture untiling.
2. **Pure Metal 4.1 (`MTLLanguageVersion4_1`) Engine:** Built around `MTL4CommandAllocator`, `MTL4CommandBuffer`, `MTL4CommandQueue`, `MTL4ArgumentTable`, `MTLResidencySet` (+ `CAMetalLayer.residencySet`), `MTLTextureViewPool` (with Metal 4.1's `minLOD` + 3-component `RGB8/16/32` texture buffers), unified `MTL4ComputeCommandEncoder`, explicit `MTL4VisibilityOptions` barriers, `MTL4MeshRenderPipelineDescriptor` for Xenos tessellation (since legacy tessellation was removed in Metal 4), and 4-layer anti-stutter (`MTL4Compiler` + unspecialized pipelines + `MTL4Archive` + `MTL4PipelineDataSetSerializer`).
3. **TBDR-Native eDRAM:** Memoryless transient MSAA/depth attachments + `MTLPixelFormatDepth32Float_Stencil8` (macOS 27 deprecates `D24S8`) + `RGBA16Float` with Programmable Blending & Tile Shader resolves for FP10/7e3 + Raster Order Groups fallback for pathological eDRAM tile aliasing.
4. **Clean ARM64 PPC64 JIT:** `MAP_JIT` + `pthread_jit_write_protect_np` + `sys_icache_invalidate` under `com.apple.security.cs.allow-jit` only; native relaxed ARM64 memory model (no Rosetta TSO needed for weakly-ordered PPC); NEON for VMX128 (no SME2 in hot JIT loops); 4 KB shadow-page tracking over 16 KB host pages; core-tier QoS pinning across M6 Super/Performance vs. Efficiency cores.
5. **C++23 Real-Time Core + Swift 6.4.2 Liquid Glass Shell:** Keep CoreAudio AUHAL + `os_workgroup_t` + `vDSP` + JIT + Metal 4.1 rendering strictly in C++23; drive 120 Hz ProMotion VRR via `CAMetalDisplayLink`, Game Mode via `LSSupportsGameMode = YES`, Xbox Guide button via macOS 27 `GCControllerHomeButtonSettingsManager`, and Liquid Glass UI cleanly in Swift 6.4.2 (hidden during active gameplay).
