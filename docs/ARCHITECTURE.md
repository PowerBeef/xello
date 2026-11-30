# X-Metal System Architecture Specification

**Project:** **X-Metal** — Ground-Up Xbox 360 Emulator for Apple Silicon Macs (**BSD-3-Clause**)  
**Target Platform Floor:** Apple Silicon (`arm64`), **macOS 27.0+** (`MACOSX_DEPLOYMENT_TARGET=27.0`), **`MTLGPUFamilyApple9`+ (Apple M3/M4/M5/M6) + `MTLGPUFamilyMetal4`**, **Metal 4.1** (`MTLLanguageVersion4_1`), **C++23** (Apple Clang 21), **Swift 6.4.2**  
**Verified Reference Host:** `macOS 27.2.1` (Build `26B131`, Darwin `27.2.0`, `RELEASE_ARM64_T8152`) · Xcode `27.2` (`27B52`, `MacOSX27.2.sdk`) · **Apple M6** (12 cores: 2 Super + 4 Performance + 6 Efficiency, 16 GiB UMA, 16 KiB host pages, 128 B cache lines)  
**Canonical Identity:** C++23 namespace `xmetal::*` · Swift App Target `XMetalApp` · Bridge Module `XMetalBridge` · Shader Archive `XMetalShaders.metallib` · Bundle ID `com.xmetal.emulator`

> **Companion Documents & Verified Phase-1 Ground Truth**  
> Every hardware invariant, macOS 27 / Metal 4.1 symbol, Xbox 360 subsystem detail, and toolchain rule in this specification is grounded in the verified Phase-1 research corpus and synchronized with the operational handbook and phased execution plan:
> - [AGENTS.md](file:///Users/patricedery/Coding%20projects/x-metal/AGENTS.md) — Canonical agent operational handbook, locked-in ADRs, MCP/sandbox routing matrix, coding standards, and DoD/Git/Swarm rules.
> - [xenia-canary.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/xenia-canary.md) — Xenia Canary CPU/HIR/A64, 512 MiB UMA, 16 KiB page hazards, Xenos R500 eDRAM/UCODE, Kernel HLE, VFS, and XMA2 lessons.
> - [rexglue-sdk.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/rexglue-sdk.md) — ReXGlue SDK modular C++23 DAG, `IGraphicsSystem` isolation, TLSF allocator, `PPCContext`/`FPCR`, and AOT caching synthesis.
> - [apple-macos27-metal41.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/apple-macos27-metal41.md) — `MacOSX27.2.sdk` ground-truth Metal 4.1, MetalFX 4.1, Apple M6 ISA, `MAP_JIT`, UMA zero-copy, CoreAudio AUHAL, `GameController`, and Liquid Glass APIs.
> - [antigravity-apple-tooling.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/antigravity-apple-tooling.md) — Apple Clang 21 / Swift 6.4.2 / CMake 4.5 / XcodeGen 2.49 build topology, sandbox constraints, profiling, signing, notarization, and `swift-mlx` boundary.
> - [IMPLEMENTATION_PLAN.md](file:///Users/patricedery/Coding%20projects/x-metal/IMPLEMENTATION_PLAN.md) — Phased implementation roadmap (Phase 0–Phase 9) aligned 1:1 with this architecture.

---

## 1. Architectural Philosophy & Platform Baseline

### 1.1 Why Ground-Up for Apple Silicon, macOS 27 & Metal 4.1

Legacy Xbox 360 emulators carry deep Windows / x86-64 / discrete-GPU (D3D12/Vulkan) assumptions that actively fight Apple Silicon hardware: 4 KiB OS page-fault write-watching across aliased memory views, duplicated 512 MiB GPU mirrors with PCIe staging/readback stalls, host geometry shaders unsupported by Metal, fragile MoltenVK/SPIRV-Cross translation layers, and SDL2/Win32 audio/input stacks.

**X-Metal** preserves the battle-tested conceptual foundations of Xenia Canary (compact SSA HIR with late byte-swap fusion, hardened LL/SC reservation granules, bit-exact 10 MiB eDRAM math, modular HLE kernel/VFS/XMA2) and ReXGlue SDK (acyclic C++23 library DAG, strict `IGraphicsSystem` boundary, $O(1)$ TLSF guest allocation, persistent AOT optimization, typed CVars and declarative TOML profiles), while redesigning every hardware boundary from scratch around **Apple Silicon UMA, 16 KiB pages, 128 B cache lines, TBDR tile memory, and native Metal 4.1**:

1. **Zero-Copy Apple Silicon UMA:** The Xbox 360's 512 MiB unified GDDR3 memory maps onto a **single dedicated permanently-`PROT_READ|PROT_WRITE` 16 KiB-aligned host allocation** wrapped in one zero-copy `MTLStorageModeShared` `MTLBuffer` (`newBufferWithBytesNoCopy:`). Vertex pulls (`vfetch`), index reads, `memexport` scatter writes, GPU texture untiling, and CPU-read eDRAM resolves touch the same physical DRAM with zero staging duplication.
2. **Pure Metal 4.1 (`MTLLanguageVersion4_1`) & TBDR-First eDRAM:** Direct `Xenos UCODE -> SSA IR -> MSL 4.1` compilation via async `MTL4Compiler` with zero MoltenVK, zero DXIL/`libmetalirconverter`, and zero undocumented private AIR bitcode. A **Two-Tier 10 MiB eDRAM Engine** pairs an ultra-fast native TBDR path (Memoryless MSAA + `RGBA16Float` programmable blending + Tile Shader resolve) with automatic per-render-pass escalation to a bit-exact Raster Order Group (`[[raster_order_group(n)]]`) + Imageblock fallback whenever a title exploits eDRAM tile/depth-column-swap aliasing.
3. **Hybrid Tier-1 ARM64 JIT + Tier-2 Persistent AOT Cache:** Turnkey immediate boot via fast `PPC64 -> HIR -> ARM64` dynamic JIT, upgraded transparently in the background on Efficiency cores into a content-addressed persistent AOT ARM64 cache loaded once into `MAP_JIT` on warm boot—delivering near-static AOT performance with **zero gameplay W^X toggles**, full self-modifying code (SMC) support, and 100% AMFI + Hardened Runtime (`com.apple.security.cs.allow-jit` + Library Validation) compliance.
4. **Native macOS 27 Platform Layer:** 100% C++23 real-time audio (CoreAudio AUHAL + `os_workgroup_t` + `AudioWorkIntervalCreate` + Accelerate `vDSP`), native `GameController` + macOS 27 `GCControllerHomeButtonSettingsManager` (Xbox Guide button) + `LSSupportsGameMode = YES`, `CAMetalDisplayLink` 120 Hz ProMotion VRR + EDR/HDR, and a Swift 6.4.2 Liquid Glass app shell (`XMetalApp`) that unmounts backdrop glass during active gameplay.

### 1.2 Verified Hardware, OS & Toolchain Invariants

| Dimension | Verified Baseline (`MacOSX27.2.sdk` / Local Host) | Architectural Contract in X-Metal |
| :--- | :--- | :--- |
| **Target OS & Hardware Floor** | **macOS `27.0+`** (verified `27.2.1` / `26B131`), `arm64`, **`MTLGPUFamilyApple9`+ (Apple M3 / M4 / M5 / M6) + `MTLGPUFamilyMetal4` hard minimum** | Startup asserts `supportsFamily(.apple9) && supportsFamily(.metal4)`, unconditionally guaranteeing Apple Silicon Dynamic Caching, hardware Mesh Shaders, and pure Metal 4.1 (`MTLLanguageVersion4_1`); zero Intel/x86_64 or pre-M3 paths. |
| **CPU Topology & ISA Detection** | Reference Apple M6: 12 cores — **2 Super** (192 KiB L1I, 128 KiB L1D, 20 MiB L2) + **4 Performance** (128 KiB L1I, 64 KiB L1D, 20 MiB L2) + **6 Efficiency** (160 KiB L1I, 96 KiB L1D, 8 MiB L2) | Dynamically detects core tiers (`hw.nperflevels` — M6 3-tier `2S+4P+6E` vs M3/M4/M5 2-tier P+E) and optional CPU features (`FEAT_AFP`, `FEAT_CSSC` via `sysctlbyname`) at runtime; on M6, 6 Super+Performance cores match Xenon's **6 hardware threads** 1:1 while 6 Efficiency cores absorb Tier-2 AOT, `MTL4Compiler`, and VFS decompression. |
| **Page & Cache Geometry** | `hw.pagesize = 16384` (16 KiB); `hw.cachelinesize = 128` bytes | 128 B cache line matches Xenon `dcbz128` and reservation granules exactly; 4 KiB guest pages managed via software dirty bitmap + `FEAT_CRC32` sub-page hashing. |
| **Unified Memory Budget** | 16 GiB UMA (`17,179,869,184` B) baseline | 512 MiB guest RAM = 3.1% of RAM; strict residency/heap budgets and zero `swift-mlx` on the emulation hot path. |
| **Metal & GPU Families** | Metal `4.1` (`MTLLanguageVersion4_1`), **`MTLGPUFamilyApple9 = 1009` (M3/M4) + `MTLGPUFamilyMetal4 = 5002` floor**; dynamically detects `MTLGPUFamilyApple10 = 1010` (M5) / `MTLGPUFamilyApple11 = 1011` (M6) | Exclusively `MTL4*` command/compiler/argument/residency stack; runtime-detected M5/M6 Neural Accelerators (`MTLTensor` FP8/FP4); `debug.iogpu.metal4_disable_async_mapping = 0`, `iogpu.dynamic_lwm = 1`. |
| **License & Third-Party Deps** | **BSD-3-Clause** (all clean-room X-Metal source); **pinned Git submodules** under `third_party/` | Deterministic commits, isolated from `-Wall -Wextra -Werror`, 100% offline sandbox builds after clone; LGPL-2.1 deps (`libmspack`, minimal XMA/XMA2-only `ffmpeg-xma`) packaged strictly as embedded Developer ID–signed `.dylib`s in `Contents/Frameworks/`. |
| **C++ & Swift Compilers** | Apple Clang `21.0.0` (`-std=c++23`, `__cplusplus == 202302L`); Apple Swift `6.4.2` (`-cxx-interoperability-mode=default`) | All linked C++23 static libraries compiled strictly with Apple Clang 21 (never mixing Homebrew LLVM `libc++`). Homebrew LLVM `23.1.6` used solely for offline `clang-tidy`/`clang-format`/`clangd`. |
| **Build Orchestration** | CMake `4.5.1` + Ninja `1.13.2` + `ccache`; XcodeGen `2.49.0` -> `X-Metal.xcodeproj` | SwiftPM targets (if any) must specify `.cxx2b` / `.gnucxx2b` (SwiftPM lacks `.cxx23`). Static `.metal` shaders built by Xcode's Metal Toolchain (`XMetalShaders.metallib`). |

### 1.3 macOS 27 Explicit Deprecation & Exclusion Rules

Verified directly from `MacOSX27.2.sdk` headers, X-Metal **forbids** use of the following deprecated/removed APIs anywhere in the codebase:

| Forbidden Legacy API / Key | Status on macOS 27 / Metal 4.1 | Mandatory X-Metal Replacement |
| :--- | :--- | :--- |
| `MTLStorageModeManaged`, `didModifyRange:`, `synchronizeResource:` | Deprecated (`macos(27.0)`) — no-op on Apple Silicon | `MTLStorageModeShared`, `MTLStorageModePrivate`, `MTLStorageModeMemoryless` |
| `MTLPixelFormatDepth24Unorm_Stencil8`, `X24_Stencil8`, `isDepth24Stencil8PixelFormatSupported` | Never supported on Apple Silicon; deprecated (`macos(27.0)`) | `MTLPixelFormatDepth32Float_Stencil8` (+ `20e4` conversion shaders) |
| `MTLGPUFamilyMac2`, `MTLGPUFamilyCommon1/2/3`, `MTLStoreActionOptions` | Deprecated (`macos(27.0)`) | `MTLGPUFamilyApple9`+ (hard floor) + `MTLGPUFamilyMetal4` |
| `drawPatches:`, `drawIndexedPatches:`, `setTessellationFactorBuffer:` | Removed from `MTL4RenderCommandEncoder` | `MTL4MeshRenderPipelineDescriptor` (Object + Mesh shaders) |
| `GCSupportsGameMode` / `NSSupportsAutomaticGraphicsSwitching` | Deprecated / Obsolete on Apple Silicon | `LSSupportsGameMode = YES` + `LSApplicationCategoryType = public.app-category.games` |
| `com.apple.security.cs.allow-unsigned-executable-memory` | Discouraged broad bypass | `com.apple.security.cs.allow-jit = true` (with `MAP_JIT`) |
| MoltenVK, SPIRV-Cross, `libmetalirconverter` (DXIL), private LLVM AIR | Architectural overhead / fragility | Direct `Xenos UCODE -> SSA IR -> MSL 4.1` via `MTL4Compiler` |
| Rosetta hardware TSO (`ACTLR_EL1.TSOEN`) | Private to XNU / Rosetta 2 (no public API) | Native relaxed ARM64 ordering + explicit `DMB`/`ISB`/`LDAR`/`STLR` |
| SME / SME2 (`SMSTART`/`SMSTOP`) in JIT loops | Flushes NEON state; severe transition penalty | ARM64 NEON (`AdvSIMD` + `FEAT_FP16`) for VMX128 |
| Swift / Obj-C on real-time audio threads | Unsafe (`AudioWorkInterval.h:52-53`) | 100% C++23 AUHAL callback + `os_workgroup_t` + `vDSP` |

---

## 2. Build Topology, Module DAG & Cross-Language Boundaries

### 2.1 Hybrid CMake + XcodeGen Build Architecture

X-Metal splits its build into two cleanly decoupled layers so C++23 engine engineers get sub-second Ninja/`ctest` iteration while macOS UI, Metal 4.1 shader compilation, Instruments profiling, and Developer ID archiving remain native Xcode targets:

1. **C++23 Emulation Core (CMake `4.5.1` + Ninja `1.13.2` + `ccache`):**
   - Builds **15 static C++23 libraries** plus headless CLI `xmetal-cli` and unit test runner `xmetal-tests`, with all third-party dependencies tracked as **pinned Git submodules under `third_party/`** (deterministic commits, isolated from strict `-Wall -Wextra -Werror` warning flags on `xmetal-*` targets, guaranteeing **100% offline builds** inside the terminal sandbox after initial clone).
   - Pins `CMAKE_CXX_COMPILER` to Xcode 27.2's Apple Clang `21.0.0` (`/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++`) across `Debug`, `Profile` (`-O2 -g -fno-omit-frame-pointer`, `dwarf-with-dsym`), and `Release` (`-O3 -flto=thin`, `dwarf-with-dsym`) presets.
   - Mirrors ReXGlue SDK's clean `EXPORT_NAME` target aliasing: every library `xmetal-<mod>` automatically exposes a namespaced CMake alias (`xmetal::base`, `xmetal::memory`, etc.) and strict `target_include_directories` boundaries (`#pragma once`, `<xmetal/...>` public headers).
2. **Native macOS 27 App & Shader Bundle (XcodeGen `2.49.0` -> `X-Metal.xcodeproj`):**
   - Declarative `project.yml` generates `X-Metal.xcodeproj` (zero `.pbxproj` merge conflicts) containing:
     - **`XMetalApp`:** Swift 6.4.2 + SwiftUI macOS 27 Liquid Glass app target (`com.xmetal.emulator`), linked against `xmetal-bridge` and its transitive static core archive (`libxmetal_core.a` merging the 15 `xmetal-*` libs + permissive static submodules) via a pre-build CMake/Ninja phase tracked by explicit `.xcfilelist` inputs/outputs, plus **embedded LGPL-2.1 `.dylib`s** (`libmspack`, minimal XMA/XMA2-only `ffmpeg-xma`) under `X-Metal.app/Contents/Frameworks/` (`@rpath`, signed for Hardened Runtime Library Validation).
     - **`XMetalShaders.metallib`:** Static Metal 4.1 `.metal` kernels (Tier-A/Tier-B eDRAM tile resolve, 32×32 texture untiling, `CTX1`/`DXT3A` compute decoders, Object+Mesh primitive expanders, EDR/HDR presentation tone-mapping) compiled cleanly through Xcode's Metal Toolchain Cryptex.
     - **`XMetal.entitlements`:** Minimal Hardened Runtime entitlements (`com.apple.security.cs.allow-jit = true`, `com.apple.security.app-sandbox = false`, Library Validation retained). Whenever Hardened Runtime Library Validation is active, `X-Metal.app` and embedded `Contents/Frameworks/*.dylib`s MUST share the **same Team ID** (local **Apple Development** cert during Phases 0–8; **Developer ID Application + `--timestamp`** in Phase 9); pure ad-hoc (`-`) signing is strictly a fallback for local non-Hardened-Runtime `Debug` builds (or Phase 0 before embedded `.dylib`s) when no Apple Development cert is configured.

### 2.2 Complete 15-Module Acyclic Dependency DAG

```mermaid
flowchart TD
    APP["XMetalApp (Swift 6.4.2 Liquid Glass)"]
    SHADERS["XMetalShaders.metallib (Metal 4.1)"]
    BRIDGE["xmetal-bridge (XMetalBridge C/C++23 Facade)"]
    CLI["xmetal-cli (Headless Runner)"]
    TESTS["xmetal-tests (Catch2 + PPC/GPU Suite)"]
    RUNTIME["xmetal-runtime (Emulator Orchestrator)"]

    KERNEL["xmetal-kernel (XEX2, xboxkrnl, xam, xbdm)"]
    GPU_M4["xmetal-gpu-metal4 (Native Metal 4.1 IGraphicsSystem)"]
    APU["xmetal-apu (C++23 AUHAL, XMA2, IAudioSystem)"]
    HID["xmetal-hid (GameController, IInputSystem)"]
    CPU_AOT["xmetal-cpu-aot (Tier-2 Background AOT Cache)"]
    CPU_A64["xmetal-cpu-a64 (Tier-1 ARM64 MAP_JIT Backend)"]
    CPU_HIR["xmetal-cpu-hir (SSA HIR + Opt Passes)"]
    CPU_PPC["xmetal-cpu-ppc (Xenon PPC64/VMX128 Frontend)"]
    GPU_UCODE["xmetal-gpu-ucode (UCODE -> SSA IR -> MSL 4.1)"]
    GPU_COMMON["xmetal-gpu-common (IGraphicsSystem, PM4, eDRAM Meta)"]
    VFS["xmetal-vfs (Host, GDFX, ZAR, STFS, GOD)"]
    MEM["xmetal-memory (512 MiB UMA, 16 KiB, TLSF, Dirty Bitmap)"]
    BASE["xmetal-base (CVars, Logging, Clocks, QoS, TOML)"]

    APP --> BRIDGE
    APP --> SHADERS
    CLI --> RUNTIME
    TESTS --> RUNTIME
    BRIDGE --> RUNTIME

    RUNTIME --> KERNEL
    RUNTIME --> GPU_M4
    RUNTIME --> APU
    RUNTIME --> HID
    RUNTIME --> CPU_AOT

    CPU_AOT --> CPU_A64
    CPU_AOT --> CPU_HIR
    CPU_AOT --> CPU_PPC
    CPU_A64 --> CPU_HIR
    CPU_A64 --> CPU_PPC
    CPU_A64 --> MEM
    CPU_PPC --> CPU_HIR
    CPU_PPC --> MEM

    KERNEL --> CPU_A64
    KERNEL --> VFS
    KERNEL --> GPU_COMMON
    KERNEL --> APU
    KERNEL --> HID
    KERNEL --> MEM

    GPU_M4 --> GPU_UCODE
    GPU_M4 --> GPU_COMMON
    GPU_M4 --> MEM
    GPU_M4 -.->|"loads at runtime"| SHADERS
    GPU_UCODE --> GPU_COMMON
    GPU_COMMON --> MEM

    APU --> MEM
    VFS --> BASE
    GPU_COMMON --> BASE
    HID --> BASE
    MEM --> BASE
    CPU_PPC --> BASE
    CPU_HIR --> BASE
```

### 2.3 Target & Namespace Specification Matrix

| # | CMake Target | C++23 Namespace | Responsibility & Strict Boundary Rules | Direct Dependencies |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `xmetal-base` | `xmetal::base` | Typed CVar registry (CLI > Env > Per-Game TOML > Global TOML > Defaults, late registration), `os_log`/`os_signpost`/Tracy sinks, `CNTVCT_EL0` ordered clock, Apple Silicon QoS thread helpers, `FEAT_CRC32` utilities, TOML parser. | macOS System libs |
| 2 | `xmetal-memory` | `xmetal::memory` | 4 GiB guest VA window, dedicated permanently-RW 16 KiB-aligned 512 MiB backing, `mach_vm_remap` mirrors (`0xA0000000`/`0xC0000000`), `0xE0000000` `+0x1000` translator, `VirtualHeap`, `PhysicalHeap`, TLSF `GuestAllocator`, 4 KiB dirty table + `FEAT_CRC32` verifier, MMIO dispatch registry. | `xmetal-base` |
| 3 | `xmetal-cpu-hir` | `xmetal::cpu::hir` | Pure platform-agnostic typed SSA HIR (`HIRBuilder`, `Instr`, `Value`, `Block`, generic context-offset POD descriptors), 8-stage optimization pipeline (including `ContextPromotionPass` and late `MemorySequenceCombinationPass`), linear-scan register allocation. | `xmetal-base` |
| 4 | `xmetal-cpu-ppc` | `xmetal::cpu::ppc` | `alignas(128) PPCContext`, Xenon PPC64 + VMX128 decoder, basic-block/CFG builder, PPC->HIR emitters (lowering guest instructions via `HIRBuilder`), `FPSCR`/`VSCR` semantics. | `xmetal-base`, `xmetal-memory`, `xmetal-cpu-hir` |
| 5 | `xmetal-cpu-a64` | `xmetal::cpu::a64` | Tier-1 ARM64 dynamic JIT backend (`MAP_JIT` arena, `pthread_jit_write_protect_np`, `sys_icache_invalidate`, NEON VMX128, `REV*`, hardened 128 B LL/SC granules + `FEAT_LSE`, `FEAT_FRINTTS`/`FEAT_AFP`/`FEAT_CSSC`, indirection table + `ResolveFunctionThunk`, JIT PC symbol map). | `xmetal-base`, `xmetal-memory`, `xmetal-cpu-hir`, `xmetal-cpu-ppc` |
| 6 | `xmetal-cpu-aot` | `xmetal::cpu::aot` | Tier-2 background optimizing recompiler & persistent content-addressed `.xmaot` cache (warm-boot single-copy load into `MAP_JIT`, runtime CFG profiling intake, SMC block invalidation). | `xmetal-base`, `xmetal-cpu-hir`, `xmetal-cpu-ppc`, `xmetal-cpu-a64` |
| 7 | `xmetal-vfs` | `xmetal::vfs` | `VirtualFileSystem`, NT path mapping (`game:`, `cache:`, `content:`), modular `IVfsDevice` implementations: `HostPathDevice`, `DiscImageDevice` (GDFX Redump XGD3/XGD2 & trimmed XISO + multi-disc swap), `DiscZArchiveDevice` (`.zar` Zstd), `StfsContainerDevice` (STFS), `XContentContainerDevice` (GOD/SVOD). | `xmetal-base` |
| 8 | `xmetal-kernel` | `xmetal::kernel` | XEX2 loader (retail/devkit AES-128-CBC, LZX decompression, multi-module DLL ordinal resolution), `KernelState`, `ObjectTable`, `XThread`/`XHostThread` (guest `KPCR`/`KTHREAD` in `r13`, fibers, APC/DPC, TLS), NT sync objects (`XMutant`, `XEvent`, `XSemaphore`, `XTimer`), `xboxkrnl.exe`, `xam.xex` (`ProfileManager`, `ContentManager`, achievements, saves, XNet stubs), `xbdm.xex`. | `xmetal-base`, `xmetal-memory`, `xmetal-vfs`, `xmetal-cpu-a64`, `xmetal-gpu-common`, `xmetal-apu`, `xmetal-hid` |
| 9 | `xmetal-gpu-common` | `xmetal::gpu` | Abstract **`IGraphicsSystem`** interface (zero Metal headers exposed to kernel!), Xenos PM4 command processor, `RegisterFile`, eDRAM 80×16 tile/format definitions (`7e3`, `20e4`, PWL), 32×32 texture swizzle math, `NullGraphicsSystem` for headless testing. | `xmetal-base`, `xmetal-memory` |
| 10 | `xmetal-gpu-ucode` | `xmetal::gpu::ucode` | Xenos R500 VLIW microcode disassembler, `AnalyzeUcode` control-flow structurer, SSA shader IR, direct **MSL 4.1** source generator (`vfetch`, `tfetch`, `memexport`, tessellation domain, Tier-A programmable blend & Tier-B ROV epilogues). | `xmetal-base`, `xmetal-gpu-common` |
| 11 | `xmetal-gpu-metal4` | `xmetal::gpu::metal4` | Native Metal 4.1 `IGraphicsSystem` implementation (thin Objective-C++23/ARC-disabled `MTL4*` engine): zero-copy 512 MiB `MTLBuffer`, `MTL4CommandQueue`/`Allocator`/`Buffer`, unified `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable`, `MTLTextureViewPool`, `MTLResidencySet`, `MTL4Compiler`/`MTL4Archive`, Two-Tier eDRAM Engine, Object+Mesh pipelines, `MTL4FX*`, `CAMetalDisplayLink` & EDR/HDR. | `xmetal-base`, `xmetal-memory`, `xmetal-gpu-common`, `xmetal-gpu-ucode`, `Metal.framework`, `MetalFX.framework`, `QuartzCore.framework` |
| 12 | `xmetal-apu` | `xmetal::apu` | Abstract **`IAudioSystem`** + 100% C++23 CoreAudio AUHAL output, `os_workgroup_t` + `AudioWorkIntervalCreate`, Accelerate `vDSP` mixer/resampler, 320-context XMA/XMA2 state machine & decoder, XAudio2 client ring buffers. | `xmetal-base`, `xmetal-memory`, `AudioToolbox`, `CoreAudio`, `Accelerate` |
| 13 | `xmetal-hid` | `xmetal::hid` | Abstract **`IInputSystem`** + native `GameController` driver (`GCXboxGamepad`, `GCDualSenseGamepad`, `GCDeviceHaptics`, macOS 27 `GCControllerHomeButtonSettingsManager`, keyboard mapper). | `xmetal-base`, `GameController.framework`, `CoreHaptics.framework` |
| 14 | `xmetal-runtime` | `xmetal::runtime` | Top-level `Emulator` lifecycle orchestrator: boots XEX2/ISO/ZAR/STFS/GOD, wires Memory/CPU/VFS/Kernel/GPU/APU/HID, applies declarative TOML per-title compatibility profiles & binary patches, publishes lock-free frame telemetry snapshots. | `xmetal-kernel`, `xmetal-gpu-metal4`, `xmetal-apu`, `xmetal-hid`, `xmetal-cpu-aot` |
| 15 | `xmetal-bridge` | `xmetal::bridge` | Narrow **`XMetalBridge`** C ABI + Swift 6.4.2 C++23 interop boundary (`module.modulemap`): opaque RAII engine handle (`~Copyable` in Swift), `CAMetalLayer*` attachment, `Span`-backed telemetry/library structs, `@c` event callbacks. **Never exposes HIR, JIT, PM4, or template-heavy headers to Swift.** | `xmetal-runtime` |
| — | `xmetal-cli` | — | Headless CLI driver for CI boot verification, PM4 replay, AOT pre-warming, Instruments benchmark launches, and reusable `--games-dir ./games` local compatibility & regression harness. | `xmetal-runtime` |
| — | `xmetal-tests` | — | Catch2 unit/differential test binary: PPC64/VMX128/LL-SC verification, 16 KiB memory/dirty-bitmap tests, XEX2/VFS tests, UCODE->MSL golden compiler tests. | Core static targets |

### 2.4 Core Subsystem Abstraction Contracts

Enforcing ReXGlue's strict interface rule, `xmetal-kernel` and `xmetal-runtime` communicate with graphics, audio, and input **exclusively** through pure abstract C++23 interfaces—never downcasting to Metal 4, CoreAudio, or GameController internals:

- **`xmetal::gpu::IGraphicsSystem` (`xmetal-gpu-common`):**
  - `Initialize(Memory&, Processor&, void* caMetalLayer)` — attaches `CAMetalLayer*` (or `nullptr` in headless/CI mode), binds zero-copy `guestRAMBuffer`.
  - `InitializeRingBuffer(uint32_t ptr, uint32_t size_log2)` / `UpdateWritePointer(uint32_t wptr)` — fed by `VdInitializeRingBuffer` and guest MMIO `CP_RB_WPTR` writes.
  - `EnableReadPointerWriteBack(uint32_t ptr, uint32_t block_size_log2)` — hardware read-pointer writeback to guest RAM.
  - `RequestSwap(uint32_t frontbuffer_ptr, uint32_t width, uint32_t height)` — triggered by `VdSwap`, synchronized to `CAMetalDisplayLink`.
  - `SetInterruptCallback(uint32_t callback_guest_addr, uint32_t user_data)` — dispatches VBlank and GPU fence interrupts via guest DPCs.
  - `CaptureNextFrame(std::filesystem::path gputrace_out)` — invokes `MTLCaptureManager` developer `.gputrace` capture.
- **`xmetal::apu::IAudioSystem` (`xmetal-apu`):**
  - `RegisterClient(uint32_t callback_guest_addr, uint32_t callback_arg, uint32_t* out_client_index)` / `UnregisterClient(uint32_t index)` / `SubmitFrame(uint32_t index, uint32_t samples_guest_ptr)`.
  - `XmaDecoder()` — exposes 320-context MMIO interface (`0x7FEA0000`) to `xmetal-memory`.
- **`xmetal::hid::IInputSystem` (`xmetal-hid`):**
  - `GetState(uint32_t user_index, XInputState* out_state)` / `SetState(uint32_t user_index, const XInputVibration& vib)` / `GetCapabilities(...)` / `GetKeystroke(...)` — synchronous lock-free atomic snapshot reads (matching ReXGlue `v0.12.0` synchronous pad-poll semantics).

---

## 3. Memory Architecture: 512 MiB UMA & 16 KiB Host Pages

### 3.1 Xbox 360 4 GiB Virtual Address Space Map

Retail Xbox 360 titles execute in 32-bit effective address mode (`MSR[SF] = 0`) over a fixed 4 GiB virtual address layout backed by 512 MiB of unified physical RAM:

| Guest Virtual Range | Span | Guest Page Size | Backing & Role | Host Apple Silicon Mapping Strategy (16 KiB Host Pages) |
| :--- | :--- | :--- | :--- | :--- |
| `0x00000000–0x3FFFFFFF` | 1 GiB | **4 KiB** | `VirtualHeap` (`NtAllocateVirtualMemory`), thread stacks, dynamic allocations. Page `0x00000000` guarded when `protect_zero = true`. | Allocated inside contiguous 4 GiB host VA reservation (`virtual_membase`). 4 KiB shadow permission table decouples guest 4 KiB protections from 16 KiB `mprotect`; non-fixed allocations aligned to 16 KiB when guest flags allow. |
| `0x40000000–0x7FFFFFFF` | 1 GiB | **64 KiB** (+ high MMIO) | `VirtualHeap` large pages; upper range hosts hardware MMIO (e.g., XMA at `0x7FEA0000`, Xenos GPU registers). | Exact 4× multiple of 16 KiB host pages (`mach_vm_protect` 1:1). MMIO subranges left `PROT_NONE` or routed via inline address-range check / Mach exception dispatch to `MmioRegistry`. |
| `0x80000000–0x9FFFFFFF` | 512 MiB | **4 KiB / 64 KiB** | Title XEX2 image (typically `0x82000000`), loaded DLLs, kernel/encrypted structures (`KPCR`/`KTHREAD`, XEX headers). | Mapped inside `virtual_membase`. Mixed R/X vs R/W 4 KiB XEX sections resolved via 4 KiB shadow table (preventing 16 KiB false code-invalidation faults when `.text` and `.data` share a 16 KiB host page). |
| `0xA0000000–0xBFFFFFFF` | 512 MiB | **64 KiB** | **Physical RAM Mirror** (`X_MEM_LARGE_PAGES`, cached) -> Physical `0x00000000–0x1FFFFFFF`. | **Zero-copy `mach_vm_remap`** (`copy = FALSE`) directly onto `physicalRAMBackingRW` (`32,768` × 16 KiB pages). Single-instruction `LDR`/`STR` + `REV` relative to `virtual_membase`. |
| `0xC0000000–0xDFFFFFFF` | 512 MiB | **16 MiB** | **Physical RAM Mirror** (`X_MEM_16MB_PAGES`, write-combined / GPU assets) -> Physical `0x00000000–0x1FFFFFFF`. | **Zero-copy `mach_vm_remap`** (`copy = FALSE`) directly onto `physicalRAMBackingRW`. Single-instruction `LDR`/`STR` + `REV` relative to `virtual_membase`. |
| `0xE0000000–0xFFFFFFFF` | 512 MiB − 4 KiB | **4 KiB** (**`+0x1000` physical offset**) | **Physical RAM Mirror** where guest `0xE0000000` maps to physical **`0x00001000`** (shifted +4 KiB relative to `0xA0000000`/`0xC0000000`), plus GPU/MMIO windows. | **`mach_vm_remap` CANNOT align on `+0x1000` (violates 16 KiB page alignment).** Mapped 16 KiB-aligned at `virtual_membase + 0xE0000000`, with **`+0x1000` physical offset applied in JIT/runtime address translation** (see §3.3). |

### 3.2 Zero-Copy Physical Backing & UMA GPU Bridge

```mermaid
flowchart LR
    subgraph GuestVA["4 GiB Contiguous Guest VA Reservation (virtual_membase)"]
        V0["0x00000000..0x3FFFFFFF (4 KiB VirtualHeap)"]
        V4["0x40000000..0x7FFFFFFF (64 KiB VirtualHeap + MMIO)"]
        V8["0x80000000..0x9FFFFFFF (XEX2 Image + Kernel)"]
        VA["0xA0000000..0xBFFFFFFF (64 KiB Physical Mirror)"]
        VC["0xC0000000..0xDFFFFFFF (16 MiB Physical Mirror)"]
        VE["0xE0000000..0xFFFFFFFF (4 KiB Mirror: +0x1000 JIT/Runtime Offset)"]
    end

    subgraph Backing["Dedicated Permanently-RW 16 KiB-Aligned Backing"]
        PHYS["physicalRAMBackingRW (512 MiB, PROT_READ + PROT_WRITE, NEVER mprotected)"]
    end

    subgraph GPU["Apple Silicon Metal 4.1 Zero-Copy UMA"]
        MTLBUF["guestRAMBuffer (MTLBuffer newBufferWithBytesNoCopy, MTLStorageModeShared)"]
        VFETCH["vfetch / Index Buffers / Constant Buffers (Direct MTLGPUAddress)"]
        MEMEXP["memexport Scatter Writes (Direct GPU -> Guest RAM)"]
        UNTILE["MTL4ComputeCommandEncoder Texture Untiling Source"]
    end

    subgraph Dirty["16 KiB-Safe Dirty Tracking"]
        BMP["4 KiB Software Dirty Table (131,072 x 1B = 128 KiB, zero-CAS STRB)"]
        CRC["FEAT_CRC32 Sub-Page Content Hasher (Texture Cache & SMC)"]
    end

    VA -->|"mach_vm_remap (copy=FALSE, 16 KiB aligned)"| PHYS
    VC -->|"mach_vm_remap (copy=FALSE, 16 KiB aligned)"| PHYS
    VE -->|"JIT/Runtime: phys = (ea + 0x1000) & 0x1FFFFFFF"| PHYS

    PHYS -->|"newBufferWithBytesNoCopy (Zero Copy)"| MTLBUF
    MTLBUF --> VFETCH
    MTLBUF --> MEMEXP
    MTLBUF --> UNTILE

    VA -->|"Inline physical store marks 4 KiB bit"| BMP
    VC -->|"Inline physical store marks 4 KiB bit"| BMP
    VE -->|"Inline physical store marks 4 KiB bit"| BMP
    BMP -->|"Checked on GPU texture validate"| CRC
```

**Critical Architectural Invariant — Dedicated Permanently-RW Backing (`physicalRAMBackingRW`):**
1. X-Metal allocates the 512 MiB physical backing once on a 16 KiB page boundary (`mach_vm_allocate`) with permanent `PROT_READ | PROT_WRITE` protection.
2. `xmetal-gpu-metal4` wraps `physicalRAMBackingRW` in **one** `MTLBuffer`:
   ```objc
   id<MTLBuffer> guestRAMBuffer = [device newBufferWithBytesNoCopy:physicalRAMBackingRW
                                                            length:512ULL * 1024 * 1024
                                                           options:MTLResourceStorageModeShared |
                                                                   MTLResourceHazardTrackingModeUntracked
                                                       deallocator:nil];
   ```
3. `guestRAMBuffer` is registered once inside the persistent `MTLResidencySet` attached to `MTL4CommandQueue`.
4. **Hard Safety Rule:** `mprotect` / `mach_vm_protect` is **NEVER** called on `physicalRAMBackingRW`. Because `mach_vm_remap` creates independent virtual-protection descriptors over the same underlying physical pages, any CPU-side guard protection applied to guest virtual mirrors can never fault, revoke, or conflict with Metal's shared GPU view.
5. **Coherence Boundary:** On Apple Silicon UMA (`device.hasUnifiedMemory == YES`), `MTLStorageModeShared` is hardware cache-coherent across CPU and GPU at **command-buffer submission and `MTLSharedEvent` completion boundaries** (zero `didModifyRange:` calls, zero staging copies, zero PCIe readbacks). Xenos PM4 ring-buffer submissions (`CP_RB_WPTR`) and `PM4_EVENT_WRITE` / `EVENT_WRITE_EXT` fences provide natural, exact hardware synchronization points.

### 3.3 Handling the `0xE0000000` (`+0x1000`) Physical Mirror on 16 KiB Pages

Because macOS `mach_vm_remap` strictly requires both source and destination addresses to be multiples of `vm_page_size` (`0x4000` / 16 KiB), mapping guest `0xE0000000` directly onto `physicalRAMBackingRW + 0x1000` is impossible at the XNU VM layer. X-Metal solves this cleanly with **zero-branch fast-path translation**:

- `0xA0000000–0xBFFFFFFF` and `0xC0000000–0xDFFFFFFF` are `mach_vm_remap`-aliased at offset `0x0` onto `physicalRAMBackingRW`, so direct `virtual_membase + ea` accesses hit physical RAM in 1 cycle.
- In `virtual_membase + 0xE0000000`, the 512 MiB host view is **also** `mach_vm_remap`-aliased at 16 KiB-aligned offset `0x0` onto `physicalRAMBackingRW`, and `virtual_membase` reserves **`4 GiB + 16 KiB`** (placing a `PROT_NONE` 16 KiB guard tail at `virtual_membase + 0x100000000`). X-Metal's JIT memory emitter and `Memory::TranslateVirtual(uint32_t ea)` apply the exact `+0x1000` adjustment in 64-bit address arithmetic whenever `ea >= 0xE0000000`:
  ```asm
  ; Branchless ARM64 sequence (valid exact encodings, zero constant load, zero 32-bit wrap):
  ; Input: x_ea = zero-extended 32-bit guest effective address (w_ea)
  lsr  w16, w_ea, #29          ; top 3 bits == 7 iff ea in [0xE0000000, 0xFFFFFFFF]
  cmp  w16, #7
  add  x17, x_ea, #0x1000      ; #0x1000 = 1<<12 (valid imm12<<12); 64-bit prevents 0xFFFFF000 wrap-to-zero
  csel x17, x17, x_ea, eq      ; x17 = ea + 0x1000 if [0xE0000000..0xFFFFFFFF], else ea
  ldr  w_val, [x20, x17]       ; x20 = virtual_membase (ea >= 0xFFFFF000 traps cleanly in guard tail)
  ; Note: when HIR range analysis proves ea < 0xE0000000 (e.g., r1 stack, r2 TOC, r13 KPCR,
  ; or known 0x82XXXXXX / 0xAXXXXXXX base), all 4 prefix instructions are elided to 1 LDR!
  ```
- For guest virtual-to-physical translation (`MmGetPhysicalAddress` and GPU physical address decode):
  - `0xA0000000–0xBFFFFFFF`: `phys = ea & 0x1FFFFFFF`
  - `0xC0000000–0xDFFFFFFF`: `phys = ea & 0x1FFFFFFF`
  - `0xE0000000–0xFFFFFFFF` (`ea < 0xFFFFF000`): `phys = (ea + 0x1000) & 0x1FFFFFFF`

### 3.4 Eliminating 16 KiB `SIGSEGV` Writewatch Storms: 4 KiB Software Dirty Table + `FEAT_CRC32`

Xenia's legacy `mprotect(PROT_READ)` writewatch causes catastrophic 16 KiB false-sharing `SIGSEGV` storms on Apple Silicon whenever a CPU-hot 4 KiB page sits adjacent to a watched GPU texture page. X-Metal eliminates writewatch `SIGSEGV` faults for GPU resources completely:

1. **Linear GPU Buffers (`vfetch`, Index, Constants, `memexport`, CPU-Read Resolves):** Need **zero** dirty tracking. Because the GPU reads and writes `guestRAMBuffer` directly via UMA, both CPU and GPU see up-to-date bytes immediately at PM4 / `MTLSharedEvent` synchronization boundaries.
2. **Untiled / Decoded Host Texture Cache Validation:**
   - Only decoded/untiled GPU textures cached in `MTLStorageModePrivate` textures need invalidation when the guest CPU overwrites backing physical RAM.
   - `xmetal-memory` maintains a **4 KiB Software Dirty Table** covering all `512 MiB / 4 KiB = 131,072` physical 4 KiB pages as a lock-free byte-per-page array (**`uint8_t dirty_pages[131072]` = 128 KiB**, fitting cleanly inside Apple Silicon L1D/L2) using **`0 = dirty, 1 = clean`** polarity (initialized to `0x01`).
   - **Store-First Ordering & Non-Physical Guarding:**
     - **Strict Store-Before-Dirty Ordering:** The dirty mark **`strb wzr, [x22, x16]`** MUST always execute **after** the guest store instruction (`str`/`strh`/`strb`/`st1`). Because Xbox 360 titles emit a PowerPC `sync`/`lwsync`/`eieio` (`DMB ISH` / `DMB ISHST`) before advancing `CP_RB_WPTR`, both the data store and the subsequent dirty byte are guaranteed globally visible before the GPU command processor consumes the texture; for any mid-frame concurrent CPU writes, executing `str` first (or `stlrb wzr, [x22, x16]` on strict async paths) guarantees the GPU validator cannot clear the dirty bit to `1` and hash stale pre-store bytes while losing the update.
     - **Non-Physical Store Elision vs. Guarding (`ea < 0xA0000000`):**
       - When HIR range analysis statically proves `ea < 0xA0000000` (stack `r1`, TOC `r2`, KPCR `r13`, or known `VirtualHeap`/`0x82XXXXXX` bases), **both** the `+0x1000` prefix and the dirty-mark postfix are completely elided (emitting a single `str w_val, [x20, w_ea, uxtw]`).
       - When HIR statically proves `0xA0000000 <= ea < 0xE0000000`, only the 2-instruction postfix (`ubfx` + `strb wzr`) follows `str`.
       - When the address range is statically unproven, `w16 = ea >> 29` (already computed for the `0xE0000000` check!) guards the dirty mark so virtual-heap stores (`w16 < 5`) never dirty physical texture pages:
         ```asm
         ; 1. Branchless 0xE0000000 (+0x1000) translation:
         lsr   w16, w_ea, #29           ; top 3 bits: 5=0xA, 6=0xC, 7=0xE (<5 = non-physical)
         cmp   w16, #7
         add   x17, x_ea, #0x1000       ; valid imm12<<12; 64-bit avoids 32-bit wrap
         csel  x17, x17, x_ea, eq
         ; 2. Guest store executes FIRST (must precede dirty mark!):
         str   w_val, [x20, x17]        ; x20 = virtual_membase
         ; 3. Guarded 4 KiB physical dirty mark (zero-CAS, zero extra register):
         cmp   w16, #5                  ; ea >= 0xA0000000 iff top 3 bits >= 5
         b.lo  .Lskip_dirty             ; skip dirtying for virtual-heap / XEX stores
         ubfx  x16, x17, #12, #17       ; exact 4 KiB physical page index [0..131071]
         strb  wzr, [x22, x16]          ; mark page dirty (0) AFTER store in x22 = dirty_pages[]
         .Lskip_dirty:
         ```
   - **Race-Free Sub-Page `FEAT_CRC32` Content Verification:** When the GPU texture cache validates a texture whose backing 4 KiB page byte is `0` (dirty), it atomically resets the byte to `1` via `exchange(1, std::memory_order_acq_rel)` (`SWPALB`) **before** computing a hardware-accelerated **`FEAT_CRC32` (`__crc32cd`)** digest over the texture's exact byte footprint (~8 GB/s+ per core on Apple Silicon). Any concurrent CPU store during hashing clears the byte back to `0` so updates are never missed. If the `FEAT_CRC32` digest matches the cached texture's stored hash (e.g., an adjacent struct inside the same 4 KiB page was written, or identical data was rewritten), the GPU skips untiling/re-uploading entirely!
3. **Self-Modifying Code (SMC) & 4 KiB Sub-Page Protection Table:**
   - Guest code pages (`0x80000000–0x9FFFFFFF` or dynamically JIT'd regions) are rare to write after load. X-Metal maintains a **4 KiB Shadow Page Table** (`ShadowPageEntry[1,048,576]` = 4 MiB covering the full 4 GiB VA space) recording exact guest 4 KiB permissions (`R/W/X`), `has_translated_code` bit, and code `FEAT_CRC32` hash.
   - Executable 16 KiB host pages containing translated guest code are protected `PROT_READ` *only* on the CPU virtual mapping. If a guest store faults inside a 16 KiB page containing mixed `.text` (4 KiB) + `.data` (4 KiB):
     - If the faulting 4 KiB sub-page has `has_translated_code == 0`, the handler logs a **mixed-page split**, upgrades the 16 KiB host page to `PROT_READ|PROT_WRITE`, marks the `.text` sub-page for lightweight software/CRC check on rare dynamic code calls, and **never takes another `SIGSEGV` storm on that `.data` page**.
     - If the faulting 4 KiB sub-page has `has_translated_code == 1`, the handler invalidates only the translated functions intersecting that 4 KiB sub-page in the indirection table (reverting them to `ResolveFunctionThunk`), marks the sub-page dirty, and resumes execution cleanly.
   - **16 KiB-Friendly HLE Allocation Placement:** `VirtualHeap` and `PhysicalHeap` align non-fixed `NtAllocateVirtualMemory` and `MmAllocatePhysicalMemoryEx` placements to 16 KiB boundaries whenever guest alignment constraints permit, preventing unrelated 4 KiB allocations from sharing a 16 KiB host page in the first place.
   - **Zero-Page & Debug Guards:** `protect_zero` (default `true`, overridable per title in TOML for games like *Saints Row (2006)*) guards `0x00000000–0x00003FFF` in hardware while inspecting `0x00001000–0x00003FFF` against the 4 KiB shadow table inside the Mach exception handler so legitimate probes above `0x0FFF` never spuriously crash. `scribble_heap` fills newly allocated guest heap pages with `0xCD` when enabled via CVar/profile.

### 3.5 Deterministic $O(1)$ TLSF Allocator (`GuestAllocator`)

Adopted from ReXGlue SDK, X-Metal's `GuestAllocator` (used for kernel guest heap shims, `KPCR`/`KTHREAD` blocks, XMA context buffers, and internal GPU staging metadata) uses **TLSF (Two-Level Segregated Fit)**, guaranteeing bounded $O(1)$ allocation/deallocation latency and low fragmentation with zero unbounded free-list walks on hot kernel paths.

---

## 4. CPU Execution Engine: Xenon PPC64 -> Hybrid ARM64 JIT & Persistent AOT

### 4.1 Xenon Architectural State (`alignas(128) PPCContext`)

Xenon is a 3.2 GHz, tri-core, 2-way SMT (**6 hardware threads**), big-endian PowerPC 64-bit processor with **128-byte cache lines** and **VMX128**. Matching Apple Silicon's `hw.cachelinesize = 128` eliminates cross-core false sharing across all 6 guest threads:

```cpp
namespace xmetal::cpu::ppc {

struct alignas(128) PPCContext {
  // Hot integer & control state (Cache Lines 0-3)
  uint64_t r[32];             // r1 = SP, r2 = TOC, r13 = KPCR/TLS pointer
  uint64_t lr;                // Link Register
  uint64_t ctr;               // Count Register
  uint64_t xer;               // Fixed-Point Exception Register (SO/OV/CA)
  uint32_t cr[8];             // Unpacked CR0..CR7 fields (1 byte/field or 4B for fast branch)
  uint32_t fpscr;             // Guest IEEE-754 FPU Status & Control
  uint32_t vscr;              // Guest VMX128 Vector Status & Control (NJ/SAT)
  uint32_t msr;               // Machine State Register (SF=0 in retail 32-bit EA mode)
  uint32_t thread_id;         // Guest hardware thread index (0..5)

  // Hardened 128-byte LL/SC reservation state (Cache Line 4)
  alignas(128) uint64_t reserve_address;
  uint64_t reserve_value;
  uint32_t reserve_size;      // 4 (lwarx) or 8 (ldarx)
  uint32_t reserve_active;

  // Scalar FPU registers (Cache Lines 5-6)
  alignas(128) double f[32];

  // VMX128 128x128-bit vector register file = 2,048 bytes (Cache Lines 7-22, 16-byte stride aligned)
  alignas(128) uint8_t v[128][16];

  // Runtime pointers cached in context for thunk/exception recovery
  alignas(128) void* thread_state;
  void* kernel_state;
};

}  // namespace xmetal::cpu::ppc
```

### 4.2 Apple Silicon ARM64 Register Allocation Contract

X-Metal's ARM64 code generator (`xmetal-cpu-a64` & `xmetal-cpu-aot`) strictly respects Darwin `arm64` ABI invariants (notably never touching Apple's platform-reserved `x18` register) while exploiting Apple Silicon's 31 GPRs and 32 NEON registers:

| ARM64 Register(s) | X-Metal Role | Persistence & Rationale |
| :--- | :--- | :--- |
| **`x19`** | `PPCContext*` base pointer | Pinned callee-saved across all guest blocks; all context spills use `[x19, #imm]`. |
| **`x20`** | `virtual_membase` (4 GiB guest VA base) | Pinned callee-saved; guest loads compile to `LDR [x20, w_ea, uxtw]`. |
| **`x21`** | `physicalRAMBackingRW` base (512 MiB) | Pinned callee-saved; fast path for direct physical-mirror and reservation granule math. |
| **`x22`** | 4 KiB Dirty Table base (`uint8_t[131072]`) | Pinned callee-saved; enables 2-instruction inline physical-store dirty marking (`ubfx` + `strb`). |
| **`x23`** | Indirection Table base (`void**` by `(ea - base) >> 2`) | Pinned callee-saved; fast `bctr`/`bctrl` indirect dispatch without hash-table lookups. |
| **`x24`–`x28`** | Allocatable callee-saved PPC GPR cache | Preserved across inline helper calls; holds hot guest GPRs (`r1`, `r3`–`r6`, loop counters). |
| **`x0`–`x15`** | Caller-saved HIR allocatable GPRs & scratch | Used for transient SSA values, `REV*` swaps, and C++ HLE call arguments. |
| **`x16`, `x17`** | Intra-procedure scratch (`IP0`/`IP1`) & inline memory-op helpers | Short-lived scratch (never live across basic-block calls or HIR values): used for branchless `0xE0000000` (`+0x1000`) address translation (§3.3), inline 4 KiB dirty-table indexing (§3.4), thunk/trampoline dispatch, and ±128 MiB long-branch veneers. |
| **`x18`** | **macOS Darwin Platform Register (FORBIDDEN)** | **NEVER read or written by JIT/AOT code** (owned by XNU/Apple Darwin ABI). |
| **`x29`, `x30`, `sp`** | Host Frame Pointer (`FP`), Link Register (`LR`), 16 B-aligned Stack | Standard Darwin frame chain maintained at thunks so Instruments (`Time Profiler` / `Processor Trace`) and `axiom_xcsym` unwind cleanly! |
| **`v0`–`v31`** | Full 32-register NEON pool for VMX128 & scalar FPRs | Cuts VMX128 register spilling in half compared to x86-64's 16 XMM registers; `v8`–`v15` lower-64-bit ABI preservation handled inside `HostToGuestThunk`/`GuestToHostThunk`. |

### 4.3 Xenon PPC64 & VMX128 -> Apple Silicon ARM64 ISA Mapping

| Xenon PPC64 / VMX128 Feature | Verified Apple Silicon ARM64 Lowering | Architectural Rationale & Edge-Case Handling |
| :--- | :--- | :--- |
| **Big-Endian Scalar Loads/Stores** (`lwz`, `ld`, `lhz`, `stw`, `std`, `sth`) | Late `MemorySequenceCombinationPass` fuses `ByteSwap` + `Load`/`Store` -> `LDR` + `REV`/`REV32`/`REV16` (stores: `REV*` + `STR`). Elide swaps on `lbz`/`stb`, `lwbrx`/`stwbrx`. | Zero-stall execution on Apple Silicon's wide OoO decoders; avoids misaligned trap overhead. |
| **VMX128 Arithmetic & Dot Products** (`vmaddfp`, `vdot3fp`, `vdot4fp`) | Native 128-bit **NEON (`AdvSIMD`)**: `FMLA.4S`, `FMUL.4S` + `FADDP.4S`. **Explicitly NO SME / SME2 / AMX in JIT loops.** | Entering/exiting Streaming SVE (`SMSTART`/`SMSTOP`) flushes NEON register state and incurs severe pipeline transition stalls. |
| **VMX128 32-Byte Cross-Register Permute** (`vperm`, `vpermwi`, `vperm128`) | Native 2-register NEON **`TBL vD.16B, {vA.16B, vB.16B}, vIdx.16B`** (register allocator prefers adjacent `vN, vN+1` pairs). | Replaces 4+ SSE/AVX instructions on x64 with a single native Apple Silicon instruction. |
| **VMX128 Half-Float & D3D Vertex Pack/Unpack** (`vpkd3d128`, `vupkd3d128`, `vpkshss`) | **`FEAT_FP16` + `AdvSIMD_HPFPCvt`** (`FCVTN`, `FCVTL`) + saturating narrow (`SQXTN`/`UQXTN`) + `MOVI` constant synthesis. | Directly reflects verified Xenia Canary A64 constant optimizations (`Avoid LoadV128Const scratch-memory`). |
| **Scalar FP-to-Int Saturating Conversion** (`fctiw`, `fctiwz`, `fctid`, `fctidz`) | **`FEAT_FRINTTS`**: `FRINT32Z`, `FRINT64Z`, `FRINT32X`, `FRINT64X` + `FCVTZS`. (**NEVER** use `FEAT_JSCVT` / `FJCVTZS`, which wraps mod $2^{32}$.) | Exact hardware saturation matching PowerPC NaN/overflow clamping semantics. |
| **VMX128 FTZ/DN vs. Scalar IEEE-754 FPU** (`FPSCR` / `VSCR.NJ`) | Runtime-detected **`FEAT_AFP`** (`sysctl hw.optional.arm.FEAT_AFP`, `FPCR.AH` alternate FP semantics) with clean scoped `FPCR` (`FZ`/`DN`/rounding mode) fallback on M3 (`Apple9`). **Mandatory `fpscr.InitHost()` on EVERY guest thread start and `XHostThread` callback re-entry!** | Directly incorporates ReXGlue `XHostThread::Execute` and Xenia Canary A64 `Scope VMX FPCR` lessons so host callbacks never leak mismatched FP rounding/denormal state across M3–M6. |
| **Integer Bit-Ops & Cache Zero** (`cntlzw`, `cntlzd`, `popcnt`, `dcbz128`) | Runtime-detected **`FEAT_CSSC`** (`sysctl hw.optional.arm.FEAT_CSSC` -> `CNT`, `ABS`, `SMIN`, `SMAX`, `UMIN`, `UMAX`; baseline ARM64/NEON fallback on M3), `CLZ`, and **`DC ZVA`** for `dcbz128` (exact 128 B line on Apple Silicon!). | 1:1 hardware match for 128-byte `dcbz128` cache line zeroing without loops while scaling cleanly from M3 (`Apple9`) through M6 (`Apple11`). |
| **Memory Barriers & Guest Timebase** (`sync`, `lwsync`, `eieio`, `isync`, `mftb`) | `sync` -> `DMB ISH`; `lwsync` -> `DMB ISH` (or `LDAR`/`STLR`/`FEAT_LRCPC2` `LDAPR`); `eieio` -> `DMB ISHST`/`DMB ISH`; `isync` -> `ISB` (+ `DMB ISHLD` import barrier); `mftb` -> `ISB` + `MRS CNTVCT_EL0` (scaled to 49.875 MHz Xenon timebase). | Native relaxed ARM64 matches weakly-ordered PPC (zero need for Rosetta-private TSO); `ISB`-ordered tick read directly enforces ReXGlue's ARM64 `v0.12.0` tick-ordering fix. |
| **Hardened 128-Byte LL/SC Atomics** (`lwarx`/`ldarx` & `stwcx.`/`stdcx.`) | **Dual-Path:** (1) Pattern-matched short RMW idioms -> **`FEAT_LSE`** (`CASAL`, `LDADDAL`, `LDCLRAL`, `LDSETAL`) + **`FEAT_LSE2`** 16-byte single-copy atomicity; (2) General LL/SC -> **Per-128-Byte Reservation Granule Table** (`alignas(128)` striped locks/epochs). | Raw ARM64 `LDAXR`/`STLXR` breaks when guest code executes spills/branches between `lwarx` and `stwcx.`. The reservation table holds the granule claim **across the `stwcx.` store** (Xenia Canary `28bc50d`) and **guarantees claim release inside the exception handler if `stwcx.` faults** (Xenia Canary `11689d2`), preventing ABA bugs and multi-thread livelocks. |
| **Code Integrity & Diagnostics** | Emit `BTI j`/`BTI c` landing pads at compiled block entries (0 cycles on non-BTI pages); publish lock-free `[host_pc_start, host_pc_end) -> (guest_ppc_ea, hash, module_id)` entries. | Future-proofs against stricter Darwin control-flow integrity; enables full JIT frame attribution in crash dumps (`axiom_xcsym`) and live `lldb-mcp` sessions. |

### 4.4 Hybrid Tier-1 Dynamic JIT + Tier-2 Background Persistent AOT Cache

X-Metal synthesizes Xenia Canary's turnkey dynamic JIT with ReXGlue SDK's optimizing AOT compilation into a **Two-Tier Execution Engine** tailored specifically for Apple Silicon's `MAP_JIT` / AMFI / Hardened Runtime rules:

```mermaid
flowchart LR
    XEX["XEX2 / DLL Guest Binary"]
    CACHE_CHK{"Valid .xmaot Cache Exists? (SHA-256 + ISA Ver)"}

    subgraph WarmBoot["Warm Boot Fast Path (Zero Gameplay W^X Toggles)"]
        VERIFY["Verify SHA-256 + Reloc Table"]
        LOAD_ONCE["pthread_jit_write_protect_np(0) -> Copy/Relocate into MAP_JIT -> sys_icache_invalidate -> (1)"]
    end

    subgraph Tier1["Tier-1 Fast Dynamic JIT (Cold Boot & SMC)"]
        FRONT["xmetal-cpu-ppc (PPC64/VMX128 Decoder + Frontend)"]
        HIR["xmetal-cpu-hir (SSA HIR + 8 Fast Passes)"]
        EMIT["xmetal-cpu-a64 (Fast ARM64 Emitter -> MAP_JIT +/-128 MiB)"]
        PROF["Runtime CFG & Hotness Profiler (bctr/bctrl Targets + Switch Bounds)"]
    end

    subgraph Tier2["Tier-2 Background Optimizer (QOS_CLASS_UTILITY / Efficiency Cores)"]
        OPT["xmetal-cpu-aot (Whole-Function Opt: Cross-Block RegAlloc, Dead-CR Elim, Tight NEON)"]
        SERIAL["Serialize Relocatable ARM64 + Patch Table -> Content-Addressed .xmaot"]
    end

    EXEC["Guest Execution on 6 Super/Perf Cores (Permanent W^X Execute Mode = 1)"]
    SMC["4 KiB Sub-Page SMC Fault -> Unlink Indirection Slot -> Fallback to Tier-1"]

    XEX --> CACHE_CHK
    CACHE_CHK -->|"Yes (Warm Boot)"| VERIFY
    VERIFY --> LOAD_ONCE
    LOAD_ONCE --> EXEC

    CACHE_CHK -->|"No (Cold Boot / Uncached Block)"| FRONT
    FRONT --> HIR
    HIR --> EMIT
    EMIT --> EXEC
    EXEC --> PROF
    PROF -->|"Hot Function / Confirmed CFG"| OPT
    OPT --> SERIAL
    OPT -->|"Atomic Indirection Table Swap"| EXEC
    EXEC -->|"Write to Code Page"| SMC
    SMC --> FRONT
```

#### Tier-1 HIR Optimization Pass Order (`xmetal-cpu-hir`)
Sub-millisecond per-function compilation via a compact, non-LLVM custom SSA HIR running 8 focused passes:
1. `ControlFlowAnalysisPass` (CFG + dominator tree construction)
2. `ControlFlowSimplificationPass` (dead edge & trampoline pruning)
3. `ContextPromotionPass` (promotes repeated `PPCContext` GPR/FPR/VR/CR memory traffic into SSA values kept in host registers; disableable via `--store_all_context_values` for debugging)
4. `ConstantPropagationPass`
5. `SimplificationPass` & `ValueReductionPass` (algebraic identities, shift/mask folding, 32-bit EA range proof eliding `0xE0000000` offset checks)
6. `DeadCodeEliminationPass` (strips unused CR/XER flag computations)
7. `MemorySequenceCombinationPass` (**intentionally late** — fuses `ByteSwap` + `Load`/`Store` into single endian-swapped memory HIR ops so `xmetal-cpu-a64` emits tight `LDR`+`REV*` pairs)
8. `RegisterAllocationPass` (linear-scan over pinned + caller-saved GPRs and 32 NEON registers with 2-register adjacency hints for `TBL`/`vperm`).

#### Tier-2 Background Persistent AOT Cache & AMFI Compliance (`xmetal-cpu-aot`)
- **Solving ReXGlue's Jump-Table Limitation Automatically:** Tier-1 executes cold code immediately while recording runtime-verified indirect `bctr`/`bctrl` jump targets, switch-table extents, and call counts alongside static XEX2 `.pdata` tables. Tier-2 ingests this ground-truth CFG metadata on background Efficiency cores (`QOS_CLASS_UTILITY`)—eliminating manual reverse-engineered TOML jump tables while still honoring optional TOML `[[switch_tables]]` overrides for edge cases.
- **AMFI & Hardened Runtime Compliance (CRITICAL):** Under `com.apple.security.cs.allow-jit` + Library Validation (without `allow-unsigned-executable-memory` or `disable-library-validation`), macOS forbids `mmap(..., PROT_READ|PROT_EXEC)` of unsigned on-disk files and rejects loading ad-hoc-signed or mismatched-Team-ID `.dylib`s (which is why embedded LGPL-2.1 `.dylib`s in `Contents/Frameworks/` must share the same Team ID as `X-Metal.app` whenever Hardened Runtime is enabled, whereas `.xmaot` CPU caches are never `dlopen`ed). Therefore:
  1. X-Metal allocates a single contiguous **128 MiB `MAP_JIT` code arena** (`mmap(..., PROT_READ|PROT_WRITE|PROT_EXEC, MAP_PRIVATE|MAP_ANONYMOUS|MAP_JIT, -1, 0)`), keeping all compiled functions within ±128 MiB so ARM64 direct `B`/`BL` branch linking succeeds with zero trampolines.
  2. On **warm boot**, X-Metal validates the per-title `.xmaot` artifact's SHA-256 digest (keyed by `(XEX SHA-256, X-Metal AOT ABI Version, Host CPU Feature Mask)`), calls **`pthread_jit_write_protect_np(0)` once**, copies and relocates the cached ARM64 code blocks into the `MAP_JIT` arena, patches runtime thunk addresses, executes **`sys_icache_invalidate(arena_start, loaded_bytes)`**, and calls **`pthread_jit_write_protect_np(1)`** permanently for all 6 execution threads.
  3. During gameplay, warm-booted titles experience **zero cold-JIT compile stutters and zero W^X toggles**. Only uncached indirect targets or SMC-invalidated pages invoke the dedicated JIT emitter thread (which batches emissions inside a single `pthread_jit_write_protect_np(0)` -> emit -> `sys_icache_invalidate()` -> `(1)` window, while all 6 guest execution threads stay permanently in execute mode `1`!).
  4. **Optional Defense-in-Depth:** Release builds can opt into `com.apple.security.cs.jit-write-allowlist` (`PTHREAD_JIT_WRITE_ALLOW_CALLBACKS_NP`, `pthread_jit_write_with_callback_np`, `pthread_jit_write_freeze_callbacks_np`) to eliminate unrestricted `pthread_jit_write_protect_np` gadgets.

### 4.5 Multi-Core Thread Scheduling & Core-Tier Pinning

On Apple Silicon's asymmetric core clusters (dynamically detected via `hw.nperflevels` — adapting seamlessly from M3/M4/M5 2-tier P+E systems to the 12-core Apple M6's 3-tier **2 Super + 4 Performance + 6 Efficiency** topology):

| X-Metal Thread Pool | Thread Count | POSIX / Mach QoS Policy | Target Apple Silicon Cluster |
| :--- | :--- | :--- | :--- |
| **Xenon Guest Hardware Threads (`XThread`)** | Up to 6 active runnable guest threads (3 cores × 2 SMT) | `QOS_CLASS_USER_INTERACTIVE` (`pthread_set_qos_class_self_np`) | **2 Super + 4 Performance** (exact 1:1 hardware match!) |
| **Xenos PM4 Command Processor & Metal 4 Encoder** | 1 dedicated thread (+ optional parallel suspending/resuming render pass workers) | `QOS_CLASS_USER_INTERACTIVE` | **Super / Performance** |
| **CoreAudio AUHAL Output & XMA2 Decode Worker** | 1 OS RT callback + 1 work-interval worker | `os_workgroup_t` + `AudioWorkIntervalCreate` (real-time deadline) | **Real-Time Audio QoS** (zero dropouts) |
| **Tier-2 AOT Compiler & `MTL4Compiler` Shader Tasks** | Bounded worker pool (`min(4, efficiency_cores)`) | `QOS_CLASS_UTILITY` (`device.shouldMaximizeConcurrentCompilation = YES`) | **6 Efficiency Cores** (zero contention with guest gameplay) |
| **VFS Decompression (LZX/ZArchive) & `MTL4Archive` Disk Flush** | Async I/O worker pool | `QOS_CLASS_UTILITY` / `QOS_CLASS_BACKGROUND` | **Efficiency Cores** |

---

## 5. Xenos R500 -> Native Metal 4.1 GPU Engine

### 5.1 End-to-End Graphics & Presentation Pipeline

```mermaid
sequenceDiagram
    participant PPC as Xenon PPC Guest Thread (S/P Core)
    participant CP as PM4 Command Processor (xmetal-gpu-common)
    participant COMP as MTL4Compiler (Efficiency Core)
    participant M4 as Metal 4.1 Encoder (xmetal-gpu-metal4)
    participant GPU as Apple Silicon GPU (MTL4CommandQueue)
    participant DL as CAMetalDisplayLink (120 Hz ProMotion VRR)

    PPC->>CP: Write PM4 packets to ring buffer and update CP_RB_WPTR
    CP->>CP: Parse Type 0/2/3 packets and follow PM4_INDIRECT_BUFFER
    alt Uncached Xenos UCODE Shader
        CP->>COMP: Lift UCODE -> SSA IR -> MSL 4.1 + async MTL4CompilerTask
        COMP-->>M4: Return unspecialized PSO or cached MTL4Archive hit
    end
    CP->>M4: Dispatch texture untiling / CTX1 decode (MTL4ComputeCommandEncoder)
    M4->>M4: Emit explicit MTL4VisibilityOptionDevice barrier
    CP->>M4: Evaluate eDRAM Tier-A vs Tier-B escalation for render pass
    M4->>M4: Encode MTL4RenderCommandEncoder (MTL4ArgumentTable + vfetch + Tile Resolve)
    CP->>M4: PM4_EVENT_WRITE_EXT -> queue.signalEvent(sharedEvent, fenceVal)
    DL->>M4: metalDisplayLink needsUpdate (targetPresentationTimestamp)
    M4->>M4: Encode MTL4FXSpatial / Temporal / FrameInterp + EDR tone output
    M4->>GPU: waitForDrawable -> commit(cmdBufs) -> signalDrawable -> present(atTime)
    GPU-->>PPC: MTLSharedEvent completion -> Guest VdSwap / Fence DPC (Zero-Copy UMA)
```

### 5.2 Command Processor (`PM4`) & Metal 4.1 Execution Architecture

- **PM4 Ring Buffer (`xmetal-gpu-common`):** Reads 32-bit big-endian command words from guest RAM (`CP_RB_BASE`, `CP_RB_RPTR`, `CP_RB_WPTR`), following `PM4_INDIRECT_BUFFER` chains and decoding Type 0 (register burst writes), Type 2 (NOP), and Type 3 (`PM4_ME_INIT`, `PM4_DRAW_INDX`, `PM4_DRAW_INDX_2`, `PM4_EVENT_WRITE`, `PM4_WAIT_REG_MEM`, `PM4_MEM_WRITE`, `PM4_SET_CONSTANT`, `PM4_REG_RMW`) packets into `RegisterFile`.
- **Metal 4.1 Core Resource & Submission Stack (`xmetal-gpu-metal4`):**
  - **`MTL4CommandAllocator` Ring (Triple-Buffered):** One pre-allocated allocator per frame-in-flight (`reset()` only after `MTLSharedEvent` signals frame retirement) — zero per-frame command memory churn.
  - **`MTL4CommandBuffer`:** Reusable across frames (`beginCommandBufferWithAllocator:options:` / `endCommandBuffer`), supporting parallel multi-threaded render-pass recording via `MTL4RenderEncoderOptionSuspending` / `MTL4RenderEncoderOptionResuming` when predicated tiling splits a frame across strips.
  - **`MTL4CommandQueue`:** Batched submission (`commit:count:options:` with `MTL4CommitFeedback` GPU timestamps), explicit `signalEvent:value:` / `waitForEvent:value:` (`MTLSharedEvent` bridging Xenos `EVENT_WRITE_EXT` and `PM4_WAIT_REG_MEM` back to PPC threads), and explicit presentation handshakes (`waitForDrawable:` / `signalDrawable:`).
  - **Unified `MTL4ComputeCommandEncoder`:** Executes compute (`MTLStageDispatch`), blit/copy (`MTLStageBlit`), and depth/stencil plane extracts (`MTLBlitOptionDepthFromDepthStencil` / `StencilFromDepthStencil`) inside **a single encoder** with zero blit-encoder transition overhead.
  - **`MTL4ArgumentTable`:** Allocated with `maxBufferBindCount <= 31`, `maxTextureBindCount <= 128`, `maxSamplerStateBindCount <= 16`, `supportAttributeStrides = YES`. Mutates only dirty Xenos constant/vertex/texture slots between draws; Metal snapshots the table at draw/dispatch time.
  - **`MTLTextureViewPool` (`MTLResourceViewPool`):** Pre-allocated hardware descriptor pool stamping lightweight typed views (`setTextureView:descriptor:atIndex:`, `setTextureViewFromBuffer:descriptor:offset:bytesPerRow:atIndex:`) directly into `MTLResourceID` handles — eliminating Objective-C `MTLTexture` view allocation churn!
  - **`MTLResidencySet`:** Persistent residency sets (staying well under Metal 4's 32-set queue cap) hold `guestRAMBuffer`, eDRAM backing textures/buffer, texture cache `MTLHeap`s, and `CAMetalLayer.residencySet` (attached once at init).

### 5.3 Direct Xenos UCODE -> SSA IR -> MSL 4.1 Shader Pipeline

X-Metal translates Xenos R500 VLIW microcode directly into idiomatic **MSL 4.1 (`MTLLanguageVersion4_1`)**:

1. **UCODE Analysis & Structuring (`xmetal-gpu-ucode`):**
   - Decodes decoupled `CF_OPCODE` control flow (`kExec`, `kExecPred`, `kCondJmp`, `kCondCall`, `kLoopStart`/`kLoopEnd`, `kAlloc`), dual-issue Vector+Scalar ALU clauses, `vfetch` (full/mini), `tfetch` (1D/2D/3D/Cube/`kGetTextureComputedLod`), and `memexport` (`eA`, `eM0`–`eM4`).
   - Reconstructs structured `if`/`else`/`while`/`switch` blocks into a clean SSA shader IR, eliminating dead channels and folding constant modifiers.
2. **MSL 4.1 Compilation Options (`MTLCompileOptions`):**
   - `languageVersion = MTLLanguageVersion4_1`
   - `mathMode = MTLMathModeSafe` (default; avoids `Fast` breaking Xbox 360 NaN / `0 * Inf` masking idioms in UE3/RAGE shaders)
   - `floatingPointConversionRoundingMode` (Metal 4.1: `ToNearestEven` / `TowardZero`) matching R500 narrowing FP32->FP16 semantics
   - `preserveInvariance = YES` (mandatory for multi-pass Z-prepass depth invariance).
3. **Metal 4.1 Hardware-Specific Shader Wins:**
   - **Pull-Model `vfetch` with Metal 4.1 3-Component RGB Texture Buffers:** Bind `guestRAMBuffer` via `MTLGPUAddress` in `MTL4ArgumentTable` OR stamp read-only `MTLTextureTypeTextureBuffer` views in `MTLTextureViewPool` using Metal 4.1's new **`MTLPixelFormatRGB8Unorm/Snorm/Uint/Sint`**, **`MTLPixelFormatRGB16Unorm/Snorm/Uint/Sint/Float`**, and **`MTLPixelFormatRGB32Uint/Sint/Float`** formats (strictly read-only, no `MTLTextureUsageShaderWrite`). Packed 3/6/12-byte Xbox 360 vertex streams decode in hardware without 4-channel padding or `MTLVertexDescriptor` PSO permutations!
   - **Per-View `tfetch` `MIN_MIP_LEVEL` Clamping:** Maps directly onto Metal 4.1's **`MTLTextureViewDescriptor.minLOD`** inside `MTLTextureViewPool` — zero mip-chain texture copies.
   - **Persistent Compute Kernels (Metal 4.1):** For optional GPU-side work queues, tile binning, or multi-stage untiling/decompression pipelines requiring cross-SIMD-group progress, configure `MTL4ComputePipelineDescriptor` with `forwardProgressUsage` (`MTLForwardProgressUsageSIMDGroupParallel` / `Automatic`), `contentionRelief` (`MTLContentionReliefAutomatic`), and `optimizeForPersistentKernel = YES`, sizing grids via `recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:`.
4. **4-Layer Zero-Stutter Shader & PSO Strategy:**
   - **Layer 1 (Bindless & Pull-Model Decoupling):** Pull-model `vfetch` + `MTL4ArgumentTable` + `MTLTextureViewPool` strips vertex layouts and texture binding counts out of PSO cache keys.
   - **Layer 2 (Metal 4 Unspecialized Flexible Pipelines):** Compile base render pipelines with `MTL4BlendStateUnspecialized`, `MTLPixelFormatUnspecialized`, and `MTL4LogicalToPhysicalColorAttachmentMappingStateInherited` (dynamically binding MRT routing per draw via `setColorAttachmentMap:` + `MTLLogicalToPhysicalColorAttachmentMap`). Specialize hot permutations asynchronously via `MTL4Compiler/newRenderPipelineStateBySpecializationWithDescriptor:pipeline:error:`.
   - **Layer 3 (Parallel Async Compilation):** `device.shouldMaximizeConcurrentCompilation = YES`; dispatch `MTL4CompilerTask` jobs onto Efficiency cores.
   - **Layer 4 (Persistent Per-Title `MTL4Archive`):** Attach `MTL4PipelineDataSetSerializer` (`MTL4PipelineDataSetSerializerConfigurationCaptureBinaries`) to `MTL4CompilerDescriptor`, flush periodically via `serializeAsArchiveAndFlushToURL:error:`, and pass saved per-Title-ID `MTL4Archive` files via `MTL4CompilerTaskOptions.lookupArchives` on warm launch.

### 5.4 Object + Mesh Shaders Replacing Geometry Shaders & Legacy Tessellation

Metal has **no geometry shader stage**, and Metal 4's `MTL4RenderCommandEncoder` **removed legacy hardware tessellation** (`drawPatches:` / `drawIndexedPatches:` / `setTessellationFactorBuffer:`). X-Metal unifies both Xenos topology expansion and hardware tessellation cleanly onto **`MTL4MeshRenderPipelineDescriptor`**:

| Xenos GPU Feature | Xenia Legacy Approach (Breaks on Metal) | X-Metal Native Metal 4.1 Mapping |
| :--- | :--- | :--- |
| **`kRectangleList`** (3-vertex screen quad — ubiquitous in UI/post/shadows) | Host Geometry Shader | **Object+Mesh (`MTL4MeshRenderPipelineDescriptor`)**: Object reads 3 indices/verts from `guestRAMBuffer`, Mesh invokes translated Xenos VS for 3 verts, synthesizes 4th parallelogram corner (`v3 = v1 + v2 - v0`), emits 2 triangles. |
| **`kQuadList` & Sized `kPointList` Sprites** | Host Geometry Shader | **Object+Mesh**: Mesh expands each quad into 2 triangles or each point sprite + `psize` into a screen-aligned quad with interpolated UV `[0,1]²`. |
| **`kTriangleFan` / `kLineLoop`** | CPU index rewrite or GS | Lightweight GPU compute index-buffer rewrite inside `MTL4ComputeCommandEncoder` (or Mesh emitter). |
| **Xenos Hardware Tessellation** (Continuous, Discrete, Adaptive over Line/Triangle/Quad patches — e.g., *Viva Piñata*, *Halo Wars*, *Banjo-Kazooie*) | Hull + Domain Shaders (unavailable in Metal 4) | **Object+Mesh (`drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:`)**: Object shader computes Xenos tessellation factors and packs patch descriptors into `[[payload]]` (`payloadMemoryLength`); Mesh shader evaluates the translated Xenos domain/vertex UCODE and emits rasterizable triangles directly. If tessellation pairs with rasterizer-disabled `memexport`, dispatch a Compute shader instead. |

### 5.5 Two-Tier 10 MiB eDRAM Engine & Escalation Decision Algorithm

#### Xenos 10 MiB eDRAM Hardware Geometry
- **Total Capacity:** `2,048` tiles × `5,120` bytes/tile = `10,485,760` bytes (**10 MiB**).
- **Tile Unit:** `80 × 16` MSAA samples @ 32 bpp (`64` bpp formats halve horizontal pixel span per tile):
  - **1× MSAA (32 bpp):** `80 × 16` px/tile · **2× MSAA (32 bpp):** `80 × 8` px/tile · **4× MSAA (32 bpp):** `40 × 8` px/tile.
- **Depth/Stencil Column Swap:** Within every depth/stencil tile, Xenos hardware swaps **sample columns `0–39` and `40–79`** relative to color tiles.
- **Exotic Surface Formats:**
  - **`7e3` / FP10 (`FMT_2_10_10_10_FLOAT`):** 3× unsigned 10-bit float (7-bit mantissa, 3-bit exponent, range `[0.0, 31.875]`) + 2-bit alpha. *Not* `RG11B10Float`.
  - **`20e4` (`D24FS8`):** 24-bit unsigned float depth (20-bit mantissa, 4-bit exponent, range `[0, 2)`) + 8-bit stencil, heavily paired with reversed-Z (`1.0` near -> `0.0` far).
  - **PWL Gamma & `EDRAM_16_16_16_16_EXPAND`:** Piecewise-linear gamma curves and signed `[-32, 32]` fixed-point render targets.

#### Two-Tier Execution Paths

| Tier | Backing & Apple Silicon TBDR Mechanism | Format & MSAA Implementation | Performance & Fidelity Profile |
| :--- | :--- | :--- | :--- |
| **Tier-A: Native TBDR Fast Path** (Default) | Transient attachments use **`MTLStorageModeMemoryless`** inside 32 KiB on-chip Tile Memory (`MTLLoadActionClear` / `MTLStoreActionDontCare` or `MultisampleResolve`); cross-pass retained targets use **`MTLStorageModePrivate`** + `MTLTextureCompressionTypeLossless`. | - Exact Xenos 2×/4× sample patterns via `MTL4RenderPassDescriptor/setSamplePositions:count:`<br>- `7e3` / PWL / `16_16_16_16_EXPAND` backed by **`MTLPixelFormatRGBA16Float`** + **Programmable Blending (`[[color(n)]]`)** for exact clamping/quantization/blend saturation<br>- `D24S8` & `D24FS8` backed by **`MTLPixelFormatDepth32Float_Stencil8`** + native `setDepthTestMinBound:maxBound:`<br>- **Tile Shader** (`MTL4TileRenderPipelineDescriptor` + `dispatchThreadsPerTile:`) resolves MSAA, applies HDR exponent bias, and bit-packs `7e3`/PWL directly from on-chip Tile Memory into guest RAM! | Maximum Apple Silicon TBDR bandwidth efficiency; zero main-RAM traffic for transient MSAA/depth; handles >85% of render passes at full speed. |
| **Tier-B: Bit-Exact ROV / Imageblock Path** (Automatic Escalation) | Single raw 10 MiB flat eDRAM backing buffer (`MTLStorageModePrivate`, `2,048 × 5,120` B) accessed through **Raster Order Groups (`[[raster_order_group(0)]]`)** + Tile-Memory **Imageblocks** to cache active eDRAM tiles on-chip across draws within the pass. | Software Output Merger in MSL 4.1 fragment epilogue performs exact `80×16` tile addressing, **depth column swap (`0–39 <-> 40–79`)**, bit-exact `7e3`, `20e4`, and PWL gamma depth/stencil test and alpha blending directly on raw 32-bit/64-bit eDRAM words. | 100% bit-exact eDRAM reinterpretation & aliasing (critical for *Red Dead Redemption*, *PGR4*, *Halo 3*, *Forza*); far faster on Apple Silicon TBDR than ROV/FSI on discrete IMR GPUs. |

#### Deterministic Automatic Per-Render-Pass Escalation Algorithm

```mermaid
flowchart TD
    START["Begin Xenos Render Pass (Inspect RB_SURFACE_INFO, RB_COLOR_INFO[0..3], RB_DEPTH_INFO)"]
    T_PROF{"Title Profile Forces Tier-B? (gpu.edram_mode == tier_b)"}
    T_MRT{"Overlapping MRT Tile Ranges Among Active Color Targets?"}
    T_CD{"Color <-> Depth Tile Range Overlap? (Depth Column Swap Required)"}
    T_REINT{"Live Un-Cleared Tiles Reinterpreted? (Format/BPP/MSAA Mismatch)"}
    T_EXACT{"Bit-Exact 20e4 Equality or Sub-Tile Unaligned Aliasing Active?"}
    T_STRIP{"Predicated Tiling Cross-Strip Partial-Clear Dependency?"}

    SYNC_B["Materialize Dirty Tier-A Tiles -> 10 MiB Flat eDRAM Buffer + Barrier (Device + ResourceAlias)"]
    TIER_B["Execute Pass on Tier-B (Bit-Exact ROV + Imageblocks + 10 MiB eDRAM)"]
    SYNC_A["If Backing Valid in Tier-B Only: Unpack Cleanly -> Tier-A Texture + Barrier"]
    TIER_A["Execute Pass on Tier-A (Native TBDR Memoryless/Private + Programmable Blend + Tile Resolve)"]
    UPDATE["Update 2,048-Tile Ownership Table (TileMetadata[0..2047])"]
    DEESC{"Full eDRAM Clear or Resolving-Clear Resets Aliased Tiles?"}
    RESET["Reset Aliased Tile Flags -> Eligible for Tier-A Next Pass"]

    START --> T_PROF
    T_PROF -->|"Yes"| SYNC_B
    T_PROF -->|"No"| T_MRT
    T_MRT -->|"Yes"| SYNC_B
    T_MRT -->|"No"| T_CD
    T_CD -->|"Yes"| SYNC_B
    T_CD -->|"No"| T_REINT
    T_REINT -->|"Yes"| SYNC_B
    T_REINT -->|"No"| T_EXACT
    T_EXACT -->|"Yes"| SYNC_B
    T_EXACT -->|"No"| T_STRIP
    T_STRIP -->|"Yes"| SYNC_B
    T_STRIP -->|"No"| SYNC_A

    SYNC_B --> TIER_B
    SYNC_A --> TIER_A
    TIER_B --> UPDATE
    TIER_A --> UPDATE
    UPDATE --> DEESC
    DEESC -->|"Yes"| RESET
    DEESC -->|"No"| END["Commit Pass"]
    RESET --> END
```

```cpp
namespace xmetal::gpu::metal4 {

enum class EdramTier : uint8_t { kTierA_NativeTBDR, kTierB_BitExactROV };

struct TileOwnership {
  uint32_t owner_surface_hash;
  uint16_t format_id;        // Xenos ColorFormat or DepthFormat
  uint8_t  role;             // 0 = Free/Cleared, 1 = Color32, 2 = Color64, 3 = DepthStencil
  uint8_t  msaa_samples;     // 1, 2, or 4
  EdramTier resident_tier;   // Where the authoritative bits currently live
};

// Evaluated once per Xenos render-pass boundary (O(active_tiles), <= 2048 entries):
EdramTier SelectRenderPassEdramTier(const RenderPassDesc& pass,
                                    std::span<const TileOwnership, 2048> tiles,
                                    const TitleGpuProfile& profile) noexcept {
  if (profile.force_edram_tier_b) return EdramTier::kTierB_BitExactROV;
  if (pass.has_overlapping_mrt_tile_ranges()) return EdramTier::kTierB_BitExactROV;
  if (pass.requires_exact_20e4_bit_equality() || pass.has_unaligned_subtile_alias()) {
    return EdramTier::kTierB_BitExactROV;
  }
  if (pass.has_predicated_cross_strip_partial_clear()) return EdramTier::kTierB_BitExactROV;

  for (const auto& attachment : pass.active_attachments()) {
    if (attachment.is_fully_cleared_before_load()) continue;  // Clean overwrite breaks old alias
    for (uint32_t t = attachment.tile_begin; t < attachment.tile_end; ++t) {
      const TileOwnership& cur = tiles[t];
      if (cur.role == 0) continue;
      // Trigger 1: Color <-> Depth aliasing (requires 0-39 <-> 40-79 column swap)
      if ((cur.role == 3) != attachment.is_depth()) return EdramTier::kTierB_BitExactROV;
      // Trigger 2: Format / BPP / MSAA reinterpretation on live tile data
      if (cur.format_id != attachment.xenos_format ||
          cur.role != attachment.expected_role() ||
          cur.msaa_samples != pass.msaa_samples) {
        return EdramTier::kTierB_BitExactROV;
      }
    }
  }
  return EdramTier::kTierA_NativeTBDR;
}

}  // namespace xmetal::gpu::metal4
```

**De-Escalation Rule:** Whenever an eDRAM resolve clears the resolved tiles (`RB_COPY_CONTROL` clear flag) or a subsequent render pass starts with a full clear over previously aliased tile ranges, `TileOwnership::role` resets to `0` (`Free/Cleared`), allowing subsequent passes in the same frame to immediately return to **Tier-A Native TBDR** without sticky performance degradation.

### 5.6 Explicit Metal 4.1 Barrier & Cache-Coherence Hazard Rules

Metal 4 disables implicit per-resource hazard tracking on `MTL4CommandBuffer` (`MTLResourceHazardTrackingModeUntracked`). X-Metal enforces a strict, centralized barrier matrix inside `Metal4BarrierTracker`:

| Xenos GPU Hazard Scenario | Exact Metal 4.1 Barrier Method | Stage Mask (`After -> Before`) | `MTL4VisibilityOptions` |
| :--- | :--- | :--- | :--- |
| **Compute Texture Untile -> Vertex / Object / Mesh / Fragment `tfetch`** | Consumer barrier (`barrierAfterQueueStages:beforeStages:visibilityOptions:`) on `MTL4RenderCommandEncoder` | `MTLStageDispatch` -> `MTLStageVertex \| MTLStageObject \| MTLStageMesh \| MTLStageFragment` | `MTL4VisibilityOptionDevice` |
| **Unified Compute Blit (`copyFromBuffer`) -> Compute Kernel (`CTX1` decode)** | Intra-pass barrier (`barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:`) on `MTL4ComputeCommandEncoder` | `MTLStageBlit` -> `MTLStageDispatch` | `MTL4VisibilityOptionDevice` |
| **`memexport` (VS/Object/Mesh/PS write to `guestRAMBuffer`) -> Next Draw `vfetch` / Index Read / Texture Untile** | Producer barrier (`barrierAfterStages:beforeQueueStages:visibilityOptions:`) on `MTL4RenderCommandEncoder` | `MTLStageVertex \| MTLStageObject \| MTLStageMesh \| MTLStageFragment` -> `MTLStageVertex \| MTLStageObject \| MTLStageMesh \| MTLStageDispatch` | `MTL4VisibilityOptionDevice \| MTL4VisibilityOptionResourceAlias` |
| **Tier-A Tile Resolve (Write to `guestRAMBuffer` / Private Texture) -> Subsequent `tfetch`** | Consumer barrier on next `MTL4RenderCommandEncoder` (or `MTL4ComputeCommandEncoder`) | `MTLStageTile \| MTLStageFragment` -> `MTLStageFragment \| MTLStageDispatch` | `MTL4VisibilityOptionDevice \| MTL4VisibilityOptionResourceAlias` |
| **Tier-A <-> Tier-B eDRAM Escalation / De-Escalation Sync** | Producer barrier after sync compute shader before escalated render pass | `MTLStageDispatch` -> `MTLStageFragment \| MTLStageTile` | `MTL4VisibilityOptionDevice \| MTL4VisibilityOptionResourceAlias` |
| **Pass-to-Pass Execution Dependency Only (No Data Alias / Pure Ordering)** | Consumer/Intra-pass barrier | Relevant producer -> consumer stages | `MTL4VisibilityOptionNone` |
| **GPU Write (`memexport` / eDRAM Resolve) -> Xenon PPC CPU Read** | `MTL4CommandQueue/signalEvent:value:` (`MTLSharedEvent`) + CPU wait | Command-buffer commit boundary | Implicit UMA device-to-CPU coherence on `MTLSharedEvent` signal |

### 5.7 Texture Cache, Swizzling & Format Conversion

- **GPU-Side Direct Untiling:** Xenos 2D textures use **32×32 macro-tiled** layouts (`TiledOffset2DOuter`, `TiledOffset2DInner`) with per-surface endian modes (`kNone`, `k8in16`, `k8in32`, `k16in32`). Inside the unified `MTL4ComputeCommandEncoder`, compute kernels read raw guest bytes straight out of `guestRAMBuffer` and write untiled/endian-swapped texels into `MTLStorageModePrivate` + `MTLTextureCompressionTypeLossless` textures.
- **Native & Decoded Compression Formats:**
  - `BC1`–`BC5` (`DXT1`–`DXT5`, `DXT5A -> BC4`, `DXN -> BC5` with `MTLTextureSwizzleChannels`): native Apple Silicon hardware BC decoding (`device.supportsBCTextureCompression == YES`) after GPU compute untile/endian-swap.
  - Xenos-exclusive **`CTX1`** (2-channel 64-bit/block normal maps) and **`DXT3A`**: decompressed via Metal 4.1 compute kernels into `RGBA8Unorm` / `R8Unorm`.
- **Cache Key & Invalidation:** Keyed by `(guest_phys_addr, width, height, depth, mip_count, xenos_format, endian, tiled, pitch)`. Validated via the 4 KiB software dirty byte table + `FEAT_CRC32` digest (§3.4); descriptor views (swizzles, format aliases, `minLOD`) are stamped into `MTLTextureViewPool` with zero texture reallocation.

### 5.8 Presentation, MetalFX 4.1, `CAMetalDisplayLink` & EDR/HDR

- **120 Hz ProMotion VRR Frame Pacing (`CAMetalDisplayLink`):**
  1. Register `layer.residencySet` (`macos(26.0)`) on `MTL4CommandQueue` once during swapchain creation.
  2. Configure `CAMetalDisplayLink` with `preferredFrameRateRange` (e.g., 30–120 Hz matching title cadence) and `preferredFrameLatency = 1` (minimum input-to-photon latency).
  3. Inside `metalDisplayLink:needsUpdate:`, align Xbox 360 VBlank DPC (`VdSwap`) with `update.targetTimestamp`, acquire `drawable = update.drawable`, encode final MetalFX/HDR composition into `MTL4CommandBuffer`, and execute the verified Metal 4 handoff:
     `queue.waitForDrawable(drawable)` -> `queue.commit([cmdBuf], count: 1, options: opts)` -> `queue.signalDrawable(drawable)` -> `drawable.present(atTime: update.targetPresentationTimestamp)`.
- **MetalFX 4.1 Pipeline (`MetalFX.framework`, inline on `MTL4CommandBuffer`):**
  - **`MTL4FXSpatialScaler` (Default — 100% Game Compatibility):** Color-only high-quality upscaling from 720p / sub-720p (e.g., 1152×640 -> 4K/5K Retina) with zero depth/motion prerequisites.
  - **`MTL4FXTemporalScaler` (Opt-In Enhanced):** Exploits Metal 4.1 subrectangle offsets (`colorContentOffsetX/Y`, `depthContentOffsetX/Y`, `motionContentOffsetX/Y`, `reactiveMaskContentOffsetX/Y`, `outputOffsetX/Y`), `outputResolutionMotionVectorsEnabled`, `jitteredMotionVectorsEnabled`, and `reactiveMaskTextureUsage` to handle dynamic-resolution Xbox 360 titles without cropping blits (when paired with camera/motion hooks or title patches).
  - **`MTL4FXFrameInterpolator` (Opt-In 30 -> 60/120 Hz):** Uses Metal 4.1 `requiresPrevColorTexture = NO`, `worldToViewMatrix` + `viewToClipMatrix` (camera-only motion derivation from depth), `distortionTexture`, `uiTexture`/`uiTextureComposited`, and subrectangle offsets. *Honest Caveat:* Without per-object motion vectors or isolated HUD textures, fast foreground motion/HUD can ghost; exposed strictly as an opt-in per-title feature (future M5/M6 optional `MTL4MachineLearningCommandEncoder` + FP8/FP4 `MTLTensor` optical-flow synthesis, runtime-gated via `supportsFamily(.apple10)`, can supply dense motion vectors inline on the GPU without CPU sync).
- **Native EDR / HDR Output:** Configure `CAMetalLayer.wantsExtendedDynamicRangeContent = YES`, `pixelFormat = MTLPixelFormatRGBA16Float` (or `BGR10_XR` / `BGRA10_XR`), `colorspace = CGColorSpace.extendedLinearDisplayP3`, and `CAEDRMetadata` so Xbox 360 titles rendering linear HDR (`7e3` / `RGBA16Float`) display true specular headroom on XDR panels.

---

## 6. Audio (APU), Kernel HLE, VFS, Input (HID) & App Shell

### 6.1 Audio Processing Unit (`xmetal-apu`) — 100% C++23 Real-Time CoreAudio

The Xbox 360 APU outputs **48 kHz 6-channel (5.1) float PCM** in **256-sample (~5.33 ms)** XAudio2 render quanta, fed by **320 hardware XMA/XMA2 decoding contexts** (64-byte context structs in guest RAM controlled via MMIO `0x7FEA0000`, parsing 2,048-byte packets containing 512-sample WMA-Pro-derived frames that frequently straddle packet boundaries).

- **Hard Language & Real-Time Safety Boundary:** Per `MacOSX27.2.sdk`'s `AudioToolbox/AudioWorkInterval.h:52-53`, the Swift runtime is unsafe on real-time audio threads (`AudioWorkIntervalCreate` is `__SWIFT_UNAVAILABLE_MSG`). X-Metal enforces **100% pure C++23** across the entire audio render and XMA2 pipeline: **zero Swift calls, zero Objective-C messaging, zero heap allocations, and zero mutexes** inside the AUHAL callback.
- **CoreAudio AUHAL & Audio Workgroups:**
  - Opens `kAudioUnitSubType_HALOutput` at 48 kHz with `kAudioDevicePropertyBufferFrameSize` tuned to **128–256 frames (2.67–5.33 ms)**—an exact 1:1 cadence match to Xbox 360's 5.33 ms audio frame!
  - Joins the audio producer/mixer to the hardware output workgroup via `kAudioDevicePropertyIOThreadOSWorkgroup` / `kAudioOutputUnitProperty_OSWorkgroup` (`os_workgroup_t`), and schedules the dedicated asynchronous XMA2 decode worker inside an **`AudioWorkIntervalCreate`** (`OS_CLOCK_MACH_ABSOLUTE_TIME`) real-time deadline interval.
- **Rewritten 320-Context XMA/XMA2 Engine:** Incorporates Xenia Canary's rewritten context state machine lessons (`use_new_decoder` packet-straddling/loop-end fixes, dedicated worker thread, bounded `apu_max_queued_frames` queue clamping to prevent latency creep and lock stalls), backed by minimal XMA/XMA2-only **`third_party/ffmpeg-xma`** (`libavcodec`) packaged strictly as an **embedded signed `.dylib` under `Contents/Frameworks/`** (LGPL-2.1 compliant + Hardened Runtime Library Validation compatible; optional native `vDSP`-accelerated IMDCT path).
- **Accelerate `vDSP` Signal Processing:** Hardware-vectorized `vDSP_vflt16`, `vDSP_vsmul`, `vDSP_vma`, `vDSP_desamp`, and `vDSP_fft_zrip` handle 5.1 -> stereo/Spatial downmixing (`apu.force_stereo` CVar) and smooth fractional micro-resampling to absorb guest/host clock drift without audible clicks.
- **Lock-Free SPSC Ring Buffers:** Decouple guest `XAudioSubmitFrame` / XMA2 outputs from the AUHAL real-time render callback using acquire/release atomic indices aligned to 128-byte cache lines.

### 6.2 Kernel HLE (`xmetal-kernel`) & Virtual File System (`xmetal-vfs`)

- **XEX2 Executable Loader:**
  - Parses `XEX2` headers, security blocks, Execution/Title/Media IDs, region flags, entry point, default stack size, TLS templates, and import tables.
  - Decrypts per-title AES-128-CBC session keys and blocks automatically for retail (`xe_xex2_retail_key`), devkit (`xe_xex2_devkit_key`), and unencrypted homebrew XEXs; decompresses raw, zero-filled basic, and Microsoft **LZX** (`third_party/libmspack` embedded `.dylib` in `Contents/Frameworks/`, LGPL-2.1) blocks directly into guest `0x82000000` memory.
  - Supports multi-module loading (`.xex` + game DLLs) and numeric **ordinal dynamic linking** (`ExportResolver`) patching guest thunk slots directly to HLE C++ dispatch entries (`xboxkrnl.exe`, `xam.xex`, `xbdm.xex`).
- **HLE OS Modules:**
  - **`xboxkrnl.exe`:** Memory (`NtAllocateVirtualMemory`, `NtFreeVirtualMemory`, `MmAllocatePhysicalMemoryEx`, `MmFreePhysicalMemory`, `MmGetPhysicalAddress`, `MmQueryStatistics`, `NtAllocateEncryptedMemory`), Threading/Sync (`ExCreateThread`, `KeWaitForSingleObject`/`MultipleObjects`, `KeDelayExecutionThread`, `KeSetAffinityThread`, `KeInsertQueueApc`, `KeInsertQueueDpc`, spinlocks), Video (`VdInitializeEngines`, `VdInitializeRingBuffer`, `VdSwap`, `VdGetCurrentDisplayMode`), XConfig (`ExGetXConfigSetting`), Crypto (`XeCrypt*`), NT File I/O (`NtCreateFile`/`ReadFile`/`WriteFile`), Audio (`XAudioRegisterRenderDriverClient`).
  - **`xam.xex`:** `ProfileManager` (up to 4 local profiles, XUIDs, gamerpics, GPD settings, achievements with macOS 27 notification toasts), `ContentManager` (save games, DLC, title updates, XBLA licenses), `XNet*` Winsock/system-link stubs, and native macOS modal/keyboard dialog bridges. Core HLE `xboxkrnl`/`xam` remains **100% clean-room** and boots titles with zero proprietary firmware required, while supporting optional read-only mounting of user-supplied system assets (e.g., `XenonSCLatin.xtt` system font, `FFFE07DF*` avatar/UI PIRS/STFS packages, or opt-in `dash.xex` bring-up testing) without ever requiring or shipping them.
  - **`xbdm.xex`:** Xbox Debug Monitor telemetry stubs preventing devkit-instrumented titles from crashing.
- **Threading, Guest `KPCR`/`KTHREAD`, Fibers, APC/DPC & Sync Objects:**
  - Each guest `XThread` maps **1:1 to a native POSIX/Mach thread** pinned to `QOS_CLASS_USER_INTERACTIVE`.
  - Allocates guest-visible **`KPCR`** and **`KTHREAD`** structs in guest RAM and initializes PPC **`r13`** to the thread's `KPCR`/TLS pointer so inline guest reads of TLS slots, thread ID, and IRQL execute natively without kernel traps.
  - `XHostThread` entry/re-entry wrappers unconditionally invoke `ctx.fpscr.InitHost()` before executing any guest callback (APCs, DPCs, `VdSwap`, `XAudio` callbacks).
  - Supports guest fibers, alertable-wait **APC** queues, timer/VBlank/audio **DPC** queues, and a 32-bit handle `ObjectTable` managing ref-counted `XMutant`, `XEvent`, `XSemaphore`, `XTimer`, `XFile`, `XModule`, `XThread`, and `XNotifyListener` objects.
- **Modular Virtual File System (`xmetal-vfs`):**
  - Mounts Xbox 360 NT device namespaces (`\Device\Cdrom0` / `game:`, `\Device\Harddisk0\Partition1`, `cache:`, `content:`) over five first-class `IVfsDevice` implementations:
    1. **`HostPathDevice`** (unpacked directories, save folders, title update overlays, with immediate host file-size sync after writes)
    2. **`DiscImageDevice`** (uncompressed 2 KiB-sector **GDFX** `.iso` / XISO images with 64-bit `pread`/mapped I/O for 8+ GiB discs and runtime **Multi-Disc Swapping** remounting `\Device\Cdrom0` + firing `xam.xex` disc-change notifications)
    3. **`DiscZArchiveDevice`** (`.zar` Zstandard-compressed random-access block archives, adopted from Xenia Canary)
    4. **`StfsContainerDevice`** (STFS packages for XBLA, DLC, title updates, profiles)
    5. **`XContentContainerDevice`** (multi-file GOD / SVOD volumes).
  - **GDFX Game-Partition Auto-Detection (`DiscImageDevice`):** Probes candidate game-partition base offsets in order for the 20-byte GDFX Volume Descriptor magic `"MICROSOFT*XBOX*MEDIA"` at sector 32 (`partition_base + 0x10000`, where sector size = `2,048` bytes), validating both root directory sector and size bounds before mounting:

    | Disc Image Format | Game Partition Base Offset | GDFX Volume Descriptor Offset (`base + 0x10000`) | Notes |
    | :--- | :--- | :--- | :--- |
    | **Trimmed XISO** | `0x00000000` | `0x00010000` | Stripped video/security partition; game partition begins at byte 0. |
    | **Legacy / Alternate XISO Offsets** | `0x0000FB20` · `0x00020600` | `0x0001FB20` · `0x00030600` | Xenia-verified legacy disc/partition-table offsets probed for older non-Redump dumps. |
    | **Redump XGD3** (Full 8.13 GiB / `8,738,846,720` B disc) | `0x02080000` | `0x02090000` | Late-generation Xbox 360 discs (verified live against *Halo 4* Disc 1 at `0x02090000`). Requires 64-bit offsets throughout `DiscImageDevice`. |
    | **Redump XGD2** (Full dual-layer disc) | `0x0FD90000` | `0x0FDA0000` | Standard Xbox 360 Redump images preserving the leading DVD-Video/PFI/DMI security partition. |

    All directory entry sector offsets inside the GDFX B-tree are resolved as `partition_base + (uint64_t(sector) * 2048ULL)`, ensuring seamless identical mounting across Redump XGD3, Redump XGD2, and trimmed XISO images.
- **Declarative TOML Compatibility DB & Patcher:** Per-Title-ID TOML profiles (`profiles/<TitleID>.toml`) and community patches (`patches/*.patch.toml`) override CVars (`gpu.edram_mode`, `memory.protect_zero`, `memory.scribble_heap`, `apu.force_stereo`, `gpu.readback_mode`), supply optional known `[[switch_tables]]` for Tier-2 AOT, and apply load-time memory patches cleanly outside core emulation code.

### 6.3 Input (`xmetal-hid`) & macOS 27 Game Mode

- **`GameController.framework` Primary Driver:**
  - Native zero-config support for up to 4 players using Bluetooth/USB **Xbox Wireless Controllers** (`GCXboxGamepad`: Xbox One S, Series X|S, Elite Series 2 paddles/Share), **DualSense** (`GCDualSenseGamepad`), DualShock 4, Switch Pro, MFi controllers, and a built-in keyboard-to-gamepad mapper.
  - **Dual-Motor Xbox 360 Rumble (`GCDeviceHaptics`):** Maps XInput `wLeftMotorSpeed` (heavy low-frequency) and `wRightMotorSpeed` (high-frequency) onto two persistent `CHHapticEngine` instances (`GCHapticsLocalityLeftHandle` and `GCHapticsLocalityRightHandle`), updating continuous events dynamically via `CHHapticDynamicParameter` without pattern restart glitches. Optional enhancements expose Xbox Impulse Triggers (`GCHapticsLocalityLeftTrigger`/`RightTrigger`) and DualSense resistive triggers (`GCDualSenseAdaptiveTrigger`).
  - **Legacy Wired USB Xbox 360 XUSB Caveat:** Original wired Xbox 360 controllers use Microsoft's proprietary XUSB protocol and are not enumerated by `GCXboxGamepad` on macOS; kept cleanly isolated as an optional secondary user-space IOKit HID backend behind `IInputSystem`.
- **macOS 27 Xbox Guide Button (`GCControllerHomeButtonSettingsManager`):**
  - Sets `controller.physicalInputProfile.buttons[GCInputButtonHome].preferredSystemGestureState = GCSystemGestureStateDisabled`.
  - Queries `readControllerHomeButtonInAppActionWithError:` to check for `GCControllerHomeButtonSettingInAppActionDefer`.
  - If macOS intercepts the Guide button, `XMetalApp` surfaces a one-click prompt calling `openControllerHomeButtonSettingsForActivity:GCControllerHomeButtonSettingsCustomizeInAppActionActivity error:` to open System Settings directly.
- **macOS Game Mode (`Info.plist`):**
  - Declares **`LSSupportsGameMode = YES`** and **`LSApplicationCategoryType = public.app-category.games`** (omitting deprecated `GCSupportsGameMode` and obsolete `NSSupportsAutomaticGraphicsSwitching`), activating macOS Game Mode in full-screen for doubled Bluetooth controller polling rates, prioritized CPU/GPU scheduling, and reduced Bluetooth audio latency.

### 6.4 Native macOS 27 Liquid Glass App Shell (`XMetalApp`), `XMetalBridge` & `swift-mlx` Boundary

- **Swift 6.4.2 Concurrency & `XMetalBridge` Interop:**
  - `XMetalApp` enables Approachable Concurrency with `@MainActor` default actor isolation for UI views/view-models and explicit `@concurrent` tasks for off-main library scanning, cover-art decoding, and archive inspection.
  - Crosses into `xmetal-bridge` (`XMetalBridge`) via zero-overhead Swift 6.4 <-> C++23 primitives: `std::span` <-> Swift `Span`/`MutableSpan`/`RawSpan` for live telemetry rings, `~Copyable` RAII handles wrapping `std::unique_ptr<EmulatorHandle>`, `InlineArray<4, ControllerSlot>` for fixed-size controller UI state, and `@c` (SE-0495) callbacks for lifecycle/achievement notifications.
- **Liquid Glass Surface Discipline & Gameplay GPU Budget Protection:**
  - **`Operate` Mode (Game Library, Per-Game Settings, Controller Mapper, Performance Inspector, Debugger):** `NavigationSplitView` with `.scrollExtensionMode(.underSidebar)`, `.glassEffect(.regular.interactive(), in: .rect(cornerRadius: 16))` and `.buttonStyle(.glass)` inside `GlassEffectContainer(spacing:)` (`@Namespace` + `.glassEffectID` / `.glassEffectUnion`), tabular numerals for FPS/frametime/guest addresses, strict contrast and accessibility compliance.
  - **`Experience` Mode (Active Emulation Viewport over `CAMetalLayer`):** Pause/Guide menus and performance pills use `NSGlassEffectView` inside `NSGlassEffectContainerView`. **Mandatory GPU Budget Rule:** During active unpaused gameplay, all `NSGlassEffectView` and `.glassEffect()` overlays are **explicitly hidden/unmounted** so WindowServer backdrop blur passes never compete with `MTL4CommandQueue` frame deadlines!
- **Strict `swift-mlx` Architectural Boundary:**
  - **Zero `swift-mlx` on the hot emulation path** (CPU JIT, Xenos rasterization, eDRAM, MetalFX upscaling, or real-time audio). `MLXArray` is non-`Sendable`, shares a global `evalLock`, and incurs lazy-graph compilation latency incompatible with 16.67 ms / 8.33 ms frame budgets.
  - Any future opt-in offline tooling or pause-screen OCR feature using `swift-mlx` must execute out-of-band inside an isolated Swift `actor` bounded by **`WiredMemoryManager.shared` + `WiredMemoryTicket`** (`withWiredLimit`, never deprecated `GPU.withWiredLimit`/`Memory.withWiredLimit`) with a strict cap so MLX cannot starve the 16 GiB UMA budget.

---

## 7. Security, Entitlements, Diagnostics & Verification Architecture

### 7.1 Licensing, Hardened Runtime, Entitlements & Direct Distribution

All clean-room X-Metal source code is licensed under **BSD-3-Clause**. Because X-Metal requires dynamic `MAP_JIT` code generation, during Phases 0–8 it uses local **Apple Development** signing (same Team ID across `X-Metal.app` and embedded `Contents/Frameworks/*.dylib`s with `XMetal.entitlements` and Hardened Runtime Library Validation active; pure ad-hoc `-` signing is strictly a fallback for local non-Hardened-Runtime `Debug` builds or Phase 0 before embedded `.dylib`s when no Apple Development cert is configured), and targets **direct macOS distribution via a Signed & Notarized DMG** in Phase 9 (Developer ID Application + Hardened Runtime + Apple Notary API v2) rather than the Mac App Store:

- **`XMetal.entitlements` (Minimal Privilege Principle):**
  ```xml
  <?xml version="1.0" encoding="UTF-8"?>
  <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
  <plist version="1.0">
  <dict>
      <key>com.apple.security.cs.allow-jit</key>
      <true/>
  </dict>
  </plist>
  ```
  - `com.apple.security.app-sandbox`: **omitted / `false`**.
  - `com.apple.security.cs.disable-library-validation`: **omitted** (Library Validation stays active on all Hardened Runtime and Release builds; LGPL-2.1 dependencies `libmspack` and minimal XMA/XMA2-only `ffmpeg-xma` are packaged strictly as **embedded `.dylib`s under `X-Metal.app/Contents/Frameworks/`** with `@rpath` install names, signed with the **same Team ID** as `X-Metal.app` — local **Apple Development** cert in Phases 0–8 and **Developer ID Application + `--timestamp`** in Phase 9 — for full LGPL-2.1 compliance and Library Validation compatibility; pure ad-hoc `-` signing is only a local fallback for non-Hardened-Runtime `Debug` builds when no Apple Development cert is configured).
  - `com.apple.security.cs.allow-unsigned-executable-memory`: **strictly forbidden** (replaced cleanly by `MAP_JIT` warm-boot loading).
  - `com.apple.security.device.usb`: **omitted** (App Sandbox-only key; not a Hardened Runtime entitlement).
  - `com.apple.security.device.audio-input` / `bluetooth`: **omitted** unless headset microphone passthrough or raw Bluetooth access beyond `GameController` is explicitly added in a future release.
- **Phase 9 Release & Notarization Invariant (Signed & Notarized DMG):** Release builds archive via `asc xcode archive`, export with Developer ID via **`xcodebuild -exportArchive`** (`ExportOptions.developer-id.plist` with `method=developer-id`, since `asc xcode export` lacks `developer-id`), package via `hdiutil create` into `X-Metal.dmg`, sign the `.dmg` with `codesign --force --timestamp`, submit via `asc notarization submit --wait`, staple the `.dmg` directly (`asc notarization staple --confirm`), and verify with `asc notarization validate` & `spctl -a -vvv -t open --context context:primary-signature X-Metal.dmg` (honoring Apple's CDHash stapling rule; any optional future ZIP/Sparkle updater must staple `.app` before repackaging the distributable `.zip`).

### 7.2 Telemetry, Logging, Crash Symbolication & Profiling Hooks

- **Unified Logging:** Structured `os_log_create("com.xmetal.emulator", "jit"|"memory"|"gpu"|"kernel"|"apu"|"vfs"|"hid")` in C++23 and `Logger(subsystem: "com.xmetal.emulator", category: ...)` in Swift 6.4.2 — captured on macOS via `memorydetective`'s `logShow`/`logStream` (never iOS-only `axiom_xclog_*`).
- **Signposts & Profiler Hooks:** `os_signpost` intervals on PM4 submission, eDRAM Tier-A/Tier-B escalation, Tier-1/Tier-2 compilation, and `VdSwap` frame pacing feed directly into Instruments (`Time Profiler`, `Processor Trace`, `Metal System Trace`, `Game Performance`, `Audio System Trace`, `Game Memory`), gated programmatically via `axiom_xcprof_compare` and `memorydetective` (`captureMemgraph` with `MallocStackLogging=1`, `analyzeAbandonedMemory`, `compareTracesByPattern`).
- **JIT Crash Attribution:** Because `MAP_JIT` blocks have no Mach-O dSYM, `xmetal-cpu-a64` maintains a lock-free JIT PC range table (`[host_pc_start, host_pc_end) -> (guest_ppc_addr, block_hash, xex_module)`) dumped on fatal faults and queryable via a companion `lldb-mcp` script, complementing `axiom_xcsym_crash` symbolication of all C++23/Swift host frames.
- **Frame-Level GPU Inspection:** Developer hotkey and `xmetal-cli --capture-frame N` trigger **`MTLCaptureManager`** (`MTLCaptureDestination.gpuTraceDocument`) to write `.gputrace` bundles inspectable in Xcode 27.2's Metal Debugger (verifying `MTL4ArgumentTable` slots, `vfetch` buffers, and Tier-A/Tier-B eDRAM passes).

### 7.3 Local `games/` & `SystemUpdate/` Compatibility & Regression Harness Boundary

To validate X-Metal continuously against real commercial Xbox 360 engines, retail STFS/PIRS containers, and notoriously hard-to-emulate edge cases while preserving strict clean-room repository hygiene:

- **Strict `.gitignore`, READ-ONLY & Clean-Room Packaging Boundary:** `/Users/patricedery/Coding projects/x-metal/games/` and `/Users/patricedery/Coding projects/x-metal/SystemUpdate/` are **strictly `.gitignore`d and READ-ONLY** — NEVER modify, delete, commit, reverse-engineer proprietary code into X-Metal source, hardcode machine-specific paths to them, or bundle any file under `games/` or `SystemUpdate/` into `XMetalApp` / release `.xcarchive`/`.dmg` artifacts. **`.local-baselines/`** is strictly `.gitignore`d local-only harness output written exclusively by `xmetal-cli --baseline-dir` / `--report-json` (never manually edited, committed, or bundled into `X-Metal.app`). Core HLE `xboxkrnl`/`xam` remains 100% clean-room and boots titles with zero proprietary firmware required, while supporting optional read-only mounting of user-supplied system assets (`XenonSCLatin.xtt`, `FFFE07DF*` avatar/UI packages, or opt-in `dash.xex` bring-up testing) without ever requiring or shipping them.
- **Reusable Multi-Title & System-Update Harness (`xmetal-cli --games-dir ./games --smoke | --full` & optional `--system-update-dir ./SystemUpdate`):** Automatically discovers every supported container dropped into `games/` (Redump XGD3/XGD2 `.iso`, trimmed XISO, `.zar`, STFS, GOD, or extracted title folders) and optionally validates real retail **STFS/PIRS** packages (`su20076000_00000000`, `FFFE07DF00000001/02/06/08`) and broad **XEX2** decryption/LZX/DLL import-ordinal coverage (`dash.xex`, `AvatarEditor.xex`, `Xna_TitleLauncher.xex`, `dash.ClosedCaptionDll.xex`) from `SystemUpdate/` via phase-appropriate read-only gates (`--smoke` on every task in Phases 1+; `--full` at phase boundaries):
  - **VFS & Loader Gate:** Mounts the detected partition layout (`0x02080000` XGD3, `0x0FD90000` XGD2, `0x00000000` XISO), locates `default.xex`, decrypts/decompresses XEX2 headers and LZX sections, and audits every imported `xboxkrnl.exe` / `xam.xex` / `xbdm.xex` ordinal against `ExportResolver`.
  - **Runtime & GPU Regression Gate:** Captures structured per-Title-ID JSON telemetry (boot stage reached, Tier-1 JIT vs. Tier-2 AOT block hit rate, `SIGSEGV`/SMC fault count, 4 KiB dirty-table CRC skip rate, eDRAM Tier-A vs. Tier-B pass escalation ratio, `MTL4Compiler` shader permutation/cache-hit stats, AUHAL/XMA2 underruns) alongside offscreen Metal 4.1 frame captures for deterministic PNG/SSIM regression diffing.
- **Engine Stress-Test Coverage:** Progressive drops into `games/`—beginning with Redump XGD3 *Halo 4 (Disc 1)* (Blam! engine stressing 6-thread VMX128 job pools, `7e3` FP10 HDR eDRAM resolves, depth aliasing, `memexport`, XMA2 streaming, heavy shader permutations, and multi-disc mounts) and expanding to additional third-party engines—continuously exercise every subsystem contract defined in §§3–6.
