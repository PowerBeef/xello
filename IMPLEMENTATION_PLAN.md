# X-Metal — End-to-End Implementation Plan

**Project:** X-Metal (`com.xmetal.emulator`, **BSD-3-Clause**) — Ground-Up Xbox 360 Emulator for Apple Silicon Macs  
**Target Platform Floor:** macOS 27.0+ (`arm64`), **`MTLGPUFamilyApple9`+ (Apple M3/M4/M5/M6) + `MTLGPUFamilyMetal4`**, Metal 4.1 (`MTLLanguageVersion4_1`), C++23 (`Apple Clang 21`), Swift `6.4.2`  
**Verified Local Host Baseline:** macOS `27.2.1` (`26B131`, Darwin `27.2.0`), Apple M6 (12 cores: 2 Super + 4 Performance + 6 Efficiency, 16 GiB UMA, 16 KiB pages, 128 B cache lines), Xcode `27.2` (`27B52`, `MacOSX27.2.sdk`)  
**Companion Specs:** [docs/ARCHITECTURE.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/ARCHITECTURE.md) · [AGENTS.md](file:///Users/patricedery/Coding%20projects/x-metal/AGENTS.md)

---

## 1. Executive Summary & Target Baseline

**X-Metal** is an Apple Silicon–native, ground-up Xbox 360 emulator engineered around the hardware strengths of modern M-series Macs running **macOS 27** and **Metal 4.1**. Rather than porting legacy Windows/x86-64/discrete-GPU/MoltenVK abstractions, X-Metal synthesizes battle-tested Xbox 360 emulation architecture from Xenia Canary and modular C++23 runtime engineering from ReXGlue SDK with a pure Apple Silicon UMA, TBDR, and Metal 4.1 design.

### 1.1 Grounding Research Reports
Every architectural decision, Apple API, C++23/Swift 6 idiom, and Antigravity MCP workflow in this plan is grounded in the four verified Phase-1 research reports:

1. [xenia-canary.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/xenia-canary.md) — Xenon PPC64 JIT/HIR pipeline, hardened LL/SC reservations, 10 MiB eDRAM tile geometry (`7e3`, `20e4`, PWL, depth column swap), 320-context XMA/XMA2 audio, XEX2/VFS/kernel HLE, and why 4 KiB assumptions / MoltenVK / host geometry shaders hurt macOS.
2. [rexglue-sdk.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/rexglue-sdk.md) — Acyclic modular CMake library DAG, `IGraphicsSystem` decoupling, deterministic $O(1)$ TLSF allocator, typed CVar hierarchy, ARM64 `FPCR` thread re-entry and timebase ordering fixes, and ReXGlue-inspired persistent AOT caching over `MAP_JIT`.
3. [apple-macos27-metal41.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/apple-macos27-metal41.md) — `MacOSX27.2.sdk`-verified Metal 4.0/4.1 APIs (`MTL4*`, `MTLLanguageVersion4_1`, `RGB8/16/32*` texture buffers, `minLOD`, `MTLFloatingPointConversionRoundingMode`, `MTL4MeshRenderPipelineDescriptor`, `MTL4FX*`), zero-copy UMA `newBufferWithBytesNoCopy:`, `mach_vm_remap`, `MAP_JIT` W^X, AUHAL + `AudioWorkIntervalCreate` + `vDSP`, `GCControllerHomeButtonSettingsManager`, `LSSupportsGameMode`, and macOS 27 Liquid Glass UI rules.
4. [antigravity-apple-tooling.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/antigravity-apple-tooling.md) — Verified host toolchain inventory, Antigravity MCP server capabilities and macOS platform boundaries (`sosumi`, `axiom`, `context7`, `mobilebuildmcp`, `memorydetective`, `lldb-mcp`, `pyghidra-mcp`, `cua-driver`, `impeccable`, `asc`), terminal sandbox collisions, and Developer ID notarization rules.

### 1.2 Canonical Architectural Contract & Verified Baseline

| Dimension | Canonical Specification |
| :--- | :--- |
| **Identity, License & Deps** | Project **`X-Metal`** (**BSD-3-Clause** clean-room core), C++23 namespace **`xmetal::*`**, Swift 6.4.2 app target **`XMetalApp`**, narrow C/C++23 interop bridge **`XMetalBridge`**, bundle ID **`com.xmetal.emulator`**. Third-party deps are **pinned Git submodules under `third_party/`** (offline sandbox builds, isolated from `-Wall -Wextra -Werror`); LGPL-2.1 deps (`libmspack`, minimal XMA/XMA2-only `ffmpeg-xma`) ship strictly as **embedded Developer ID–signed `.dylib`s** in `Contents/Frameworks/`. |
| **Target OS & Hardware Floor** | Hard minimum: **`macOS 27.0+`** (`MACOSX_DEPLOYMENT_TARGET = 27.0`), **`MTLGPUFamilyApple9`+ (Apple M3 / M4 / M5 / M6) + `MTLGPUFamilyMetal4`**. Startup asserts `supportsFamily(.apple9) && supportsFamily(.metal4)` (unconditionally guaranteeing Apple Silicon Dynamic Caching, hardware Mesh Shaders, and pure Metal 4.1 `MTLLanguageVersion4_1`), while dynamically detecting M5/M6 (`Apple10`/`Apple11`) Neural Accelerators (`MTLTensor` FP8/FP4), `FEAT_AFP`/`FEAT_CSSC`, and M6 3-tier `2S+4P+6E` topology at runtime. Reference host: macOS `27.2.1` (`MacOSX27.2.sdk`), Apple M6 (16 GiB UMA, `hw.pagesize = 16384`, `hw.cachelinesize = 128`). |
| **Signing, Release & DoD** | Phases 0–8: **same-Team-ID local Apple Development signing** across `X-Metal.app` and embedded `Contents/Frameworks/*.dylib`s with `XMetal.entitlements` (`com.apple.security.cs.allow-jit`, Hardened Runtime + Library Validation active; pure ad-hoc `-` signing is strictly a fallback for local non-Hardened-Runtime `Debug` builds or Phase 0 before embedded `.dylib`s when no Apple Development cert is configured); Phase 9: **Signed & Notarized DMG** (`xcodebuild -exportArchive` `method=developer-id` → `hdiutil` → `codesign` → `asc notarization submit/staple` → `spctl`). Every task passes CMake/Ninja + `xmetal-tests` (+ `mobilebuildmcp` when `app/`/`shaders/`/`project.yml` change) + read-only `xmetal-cli --games-dir ./games --smoke` (Phases 1+; `--full` at phase boundaries; optional `--system-update-dir ./SystemUpdate` for retail STFS/PIRS & XEX2 validation); local Conventional Commits only (never `git push` unprompted); **`games/`** and **`SystemUpdate/`** are strictly `.gitignore`d and **READ-ONLY** (core HLE stays 100% clean-room with zero proprietary firmware required); **`.local-baselines/`** is strictly `.gitignore`d local-only harness output written exclusively by `xmetal-cli` (never manually edited, committed, or bundled). |
| **Compilers & Build Tools** | **Apple Clang `21.0.0`** (`-std=c++23`) for all linked C++23 targets; **Apple Swift `6.4.2`**; **CMake `4.5.1`** + **Ninja `1.13.2`** + `ccache`; **XcodeGen `2.49.0`**; **Xcode `27.2`** (`27B52`). Homebrew LLVM `23.1.6` is strictly restricted to offline `clang-tidy`/`clang-format`/`clangd` (never linked into app binaries). |
| **CPU Execution** | **Hybrid Tier-1 Fast SSA HIR → ARM64 Dynamic JIT** + **Tier-2 Background Persistent AOT Cache** loaded once into `MAP_JIT` on warm boot (`pthread_jit_write_protect_np(0)` → `sys_icache_invalidate()` → `(1)`). NEON for VMX128 (never SME2 in hot JIT); relaxed ARM64 memory ordering (no Rosetta TSO); `REV*` endian swaps; hardened 128 B reservation granules + `FEAT_LSE`; per-thread `FPCR` FTZ/DN init. |
| **Memory Subsystem** | Dedicated permanently-`PROT_READ\|PROT_WRITE` 16 KiB-aligned 512 MiB physical backing wrapped in one zero-copy `MTLBuffer` (`newBufferWithBytesNoCopy:`, `MTLStorageModeShared`); `mach_vm_remap` for `0xA0000000`/`0xC0000000`; JIT/runtime `+0x1000` offset for `0xE0000000`; 4 KiB software dirty table (128 KiB byte-per-page array) + `FEAT_CRC32` sub-page hashing (zero 16 KiB `SIGSEGV` storms); deterministic $O(1)$ TLSF `GuestAllocator`. |
| **GPU (Metal 4.1)** | Direct **Xenos UCODE → SSA IR → MSL 4.1 (`MTLLanguageVersion4_1`)** via async `MTL4Compiler` + unspecialized pipelines + `MTL4Archive`/`MTL4PipelineDataSetSerializer` (zero MoltenVK, zero SPIR-V, zero `libmetalirconverter`/DXIL, zero private AIR). `MTL4CommandAllocator`/`Buffer`/`Queue`, unified `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable`, `MTLTextureViewPool`, `MTLResidencySet`, explicit `MTL4VisibilityOptions` barriers, Metal 4.1 `RGB8/16/32*` texture buffers for `vfetch`, `minLOD`, `MTLFloatingPointConversionRoundingMode`, Object+Mesh shaders (`MTL4MeshRenderPipelineDescriptor`) for primitives & tessellation, Two-Tier 10 MiB eDRAM (**Tier-A Native TBDR Fast Path** + **Tier-B Bit-Exact ROV Path**), `MTL4FX*`, `CAMetalDisplayLink` 120 Hz VRR, EDR/HDR. |
| **Audio, Input & App UI** | 100% C++23 CoreAudio **AUHAL** + `AudioWorkIntervalCreate` + `os_workgroup_t` + Accelerate **`vDSP`** + 320-context XMA/XMA2 decoder; **`GameController`** + macOS 27 **`GCControllerHomeButtonSettingsManager`** + `LSSupportsGameMode = YES`; Swift 6.4.2 Liquid Glass UI hidden/unmounted during active gameplay; `swift-mlx` strictly off the emulation hot path. |
| **Banned Deprecated macOS 27 APIs** | Never use `MTLStorageModeManaged`, `MTLBuffer/didModifyRange:`, `MTLBlitCommandEncoder/synchronizeResource:`, `MTLPixelFormatDepth24Unorm_Stencil8`, `MTLPixelFormatX24_Stencil8`, `MTLGPUFamilyMac2`, `MTLStoreActionOptions`, `drawPatches:`, `GCSupportsGameMode`, `NSSupportsAutomaticGraphicsSwitching`, `com.apple.security.cs.allow-unsigned-executable-memory`, or `com.apple.security.device.usb`. |

---

## 2. Repository & Directory Blueprint

### 2.1 Exact Directory Tree (`/Users/patricedery/Coding projects/x-metal`)

```text
/Users/patricedery/Coding projects/x-metal/
├── CMakeLists.txt                       # Root CMake 4.5+ (15 core static libs + xmetal-cli + xmetal-tests)
├── CMakePresets.json                    # macos-arm64-debug, macos-arm64-profile, macos-arm64-release
├── project.yml                          # XcodeGen 2.49.0 spec -> generates X-Metal.xcodeproj
├── .gitignore                           # Strictly ignores games/, SystemUpdate/, .local-baselines/, *.iso, *.xex, *.lex, *.xzp, *.xtt, *.zar, build/, .asc/artifacts/
├── games/                               # [GITIGNORED, READ-ONLY, NEVER BUNDLED] Local user Xbox 360 disc/package corpus (e.g., Halo 4 Redump XGD3 Disc 1)
├── SystemUpdate/                        # [GITIGNORED, READ-ONLY, NEVER BUNDLED] Optional local retail 2.0.17559.0 system update (STFS/PIRS & retail XEX2 validation; never reverse-engineered into source)
├── .mobilebuildmcp/
│   └── config.yaml                      # Persisted MobileBuildMCP defaults (scheme: XMetalApp, arch: arm64)
├── .clang-format                        # C++23 formatting rules
├── .clang-tidy                          # Static analysis rules (invoked via Homebrew LLVM 23)
├── .swiftlint.yml                       # SwiftLint 0.65.1 rules for XMetalApp
├── AGENTS.md                            # Canonical agent operational handbook & locked-in ADRs
├── IMPLEMENTATION_PLAN.md               # This executable engineering plan
├── cmake/
│   ├── SetupAppleToolchain.cmake        # Pins Apple Clang 21, -std=c++23, arm64, macOS 27.0, ccache
│   └── XMetalTargets.cmake              # Target macro + automatic xmetal::* alias export (ReXGlue pattern)
├── docs/
│   ├── ARCHITECTURE.md                  # Canonical system architecture specification
│   ├── PRODUCT.md                       # Impeccable product intent (authored in Phase 9)
│   ├── DESIGN.md                        # Impeccable Liquid Glass surface/token spec (authored in Phase 9)
│   └── research/
│       ├── xenia-canary.md
│       ├── rexglue-sdk.md
│       ├── apple-macos27-metal41.md
│       └── antigravity-apple-tooling.md
├── third_party/                         # Pinned Git submodules (deterministic commits, offline sandbox builds, isolated from xmetal-* warnings)
│   ├── xbyak_aarch64/                   # ARM64 JIT assembler (BSD-3-Clause, static)
│   ├── tlsf/                            # Two-Level Segregated Fit O(1) allocator (BSD-3-Clause, static)
│   ├── libmspack/                       # LZX decompression for XEX2 (LGPL-2.1: embedded .dylib in Contents/Frameworks/, Developer ID-signed in Release)
│   ├── zarchive/                        # .zar compressed disc image support (MIT, static)
│   ├── zstd/                            # Zstandard backend for ZArchive & AOT cache compression (BSD-3-Clause, static)
│   ├── ffmpeg-xma/                      # Minimal libavcodec XMA/XMA2-only build (LGPL-2.1: embedded .dylib in Contents/Frameworks/, Developer ID-signed in Release)
│   ├── spdlog/                          # Structured C++23 logging backend (paired with os_log)
│   ├── tomlplusplus/                    # TOML parser for CVars, per-game profiles, and patches
│   └── catch2/                          # Catch2 v3 C++23 unit test framework
├── include/
│   └── xmetal/                          # Public module headers (#pragma once, <xmetal/...>)
│       ├── base/                        # logging.h, cvar.h, clock.h, threading.h, endian.h, bit_ops.h, profiling.h
│       ├── memory/                      # memory.h, heap.h, guest_allocator.h, dirty_tracker.h, mmio.h
│       ├── cpu/
│       │   ├── ppc/                     # ppc_context.h, ppc_decoder.h, ppc_frontend.h, ppc_fpscr.h
│       │   ├── hir/                     # hir_builder.h, hir_opcodes.h, hir_pass.h, hir_module.h
│       │   ├── a64/                     # a64_backend.h, a64_code_cache.h, a64_emitter.h, jit_symbol_table.h
│       │   └── aot/                     # aot_cache.h, aot_compiler.h, aot_loader.h, cfg_profiler.h
│       ├── vfs/                         # virtual_file_system.h, vfs_device.h, vfs_entry.h
│       ├── kernel/                      # kernel_state.h, object_table.h, xobject.h, xthread.h, xex_module.h, export_resolver.h
│       ├── gpu/
│       │   ├── common/                  # graphics_system.h (IGraphicsSystem), xenos.h, registers.h, pm4.h, command_processor.h
│       │   ├── ucode/                   # ucode.h, ucode_ir.h, ucode_analyzer.h, msl4_emitter.h
│       │   └── metal4/                  # metal4_graphics_system.h, edram_manager.h, texture_cache.h, pipeline_cache.h, metalfx_presenter.h
│       ├── apu/                         # audio_system.h (IAudioSystem), xma_decoder.h, xma_context.h, auhal_driver.h
│       ├── hid/                         # input_system.h (IInputSystem), xinput_state.h, gc_driver.h
│       ├── runtime/                     # emulator.h, title_profile.h, patcher.h, telemetry.h
│       └── bridge/                      # xmetal_bridge.h, xmetal_bridge_types.h, module.modulemap
├── src/
│   ├── base/                            # Target: xmetal-base
│   ├── memory/                          # Target: xmetal-memory
│   ├── cpu/
│   │   ├── ppc/                         # Target: xmetal-cpu-ppc
│   │   ├── hir/                         # Target: xmetal-cpu-hir
│   │   ├── a64/                         # Target: xmetal-cpu-a64
│   │   └── aot/                         # Target: xmetal-cpu-aot
│   ├── vfs/                             # Target: xmetal-vfs (host, gdfx, zarchive, stfs, xcontent/god)
│   ├── kernel/                          # Target: xmetal-kernel (xboxkrnl/, xam/, xbdm/, loader/)
│   ├── gpu/
│   │   ├── common/                      # Target: xmetal-gpu-common (IGraphicsSystem, NullGraphicsSystem, PM4)
│   │   ├── ucode/                       # Target: xmetal-gpu-ucode (UCODE -> SSA IR -> MSL 4.1)
│   │   └── metal4/                      # Target: xmetal-gpu-metal4 (Obj-C++23 Metal 4.1 + MetalFX 4.1)
│   ├── apu/                             # Target: xmetal-apu (100% C++23 AUHAL + AudioWorkInterval + vDSP + XMA2)
│   ├── hid/                             # Target: xmetal-hid (Obj-C++23 GameController + Keyboard + Null)
│   ├── runtime/                         # Target: xmetal-runtime (Emulator lifecycle, CVars, TOML profiles/patches)
│   ├── bridge/                          # Target: xmetal-bridge (Narrow C/C++23 XMetalBridge facade)
│   └── cli/                             # Target: xmetal-cli (Headless emulator, VFS dump, shader/PPC CLI)
├── shaders/                             # Compiled into XMetalShaders.metallib (MTLLanguageVersion4_1)
│   ├── common/                          # xenos_formats.metal (7e3, 20e4, PWL), xenos_edram_tile.metal
│   ├── edram/                           # edram_tile_resolve.metal, edram_rov_om.metal, edram_clear.metal
│   ├── texture/                         # tex_untile_2d.metal, tex_untile_3d.metal, tex_decode_ctx1_dxt3a.metal
│   ├── primitives/                      # prim_rect_quad_mesh.metal, prim_point_sprite_mesh.metal, tess_patch_mesh.metal
│   └── presentation/                    # present_edr_tonemap.metal, present_blit.metal
├── app/                                 # Swift 6.4.2 macOS 27 Native App (Target: XMetalApp)
│   ├── XMetalApp.swift                  # @main SwiftUI App, MenuBar commands, Settings, WindowGroups
│   ├── Info.plist                       # LSSupportsGameMode=YES, LSApplicationCategoryType=public.app-category.games
│   ├── XMetal.entitlements              # com.apple.security.cs.allow-jit=true, app-sandbox=false
│   ├── Resources/                       # Assets.xcassets (Liquid Glass Icon), Localizable.xcstrings
│   ├── Models/                          # LibraryStore, TitleEntry, ControllerSlot (InlineArray), TelemetryFrame (Span)
│   ├── Services/                        # EmulatorSession (~Copyable), GameControllerCoordinator, ProfileStore
│   └── Views/
│       ├── Library/                     # Operate mode: NavigationSplitView (.scrollExtensionMode(.underSidebar))
│       ├── Viewport/                    # Experience mode: CAMetalLayer NSView + CAMetalDisplayLink host
│       ├── Overlay/                     # NSGlassEffectContainerView / GlassEffectContainer Pause/Guide/HUD
│       ├── Settings/                    # Video/MetalFX/EDR, Audio, Input (Guide Button), Per-Game TOML
│       └── Inspector/                   # Operate mode: Tabular-numeral FPS/frametime/eDRAM/JIT debugger
├── config/
│   └── default.config.toml              # Typed CVar defaults
├── profiles/                            # Declarative per-TitleID TOML profiles (e.g., 4D5307E6.toml)
├── patches/                             # Load-time TOML binary/memory patches (*.patch.toml)
├── packaging/
│   ├── ExportOptions.developer-id.plist # method=developer-id, signingStyle=automatic, teamID
│   └── scripts/                         # release_archive.sh, release_notarize_dmg.sh (canonical Phase 9 DMG release)
├── scripts/
│   ├── build_core_for_xcode.sh          # CMake/Ninja wrapper invoked by Xcode Pre-Build phase
│   ├── gen_xcfilelists.sh               # Generates input/output .xcfilelist for zero-overhead Xcode incremental builds
│   └── lint.sh                          # clang-format, clang-tidy (Homebrew LLVM 23), swiftlint, swift-format
└── tests/
    ├── unit/                            # Target: xmetal-tests (Catch2 + CTest)
    │   ├── base/                        # Clock/CNTVCT_EL0 ordering, CVar precedence, endian helpers
    │   ├── memory/                      # 512 MiB UMA, mach_vm_remap, 0xE0000000 +0x1000, 128 KiB dirty table + FEAT_CRC32, TLSF
    │   ├── ppc/                         # Synthetic PPC64/VMX128/FPSCR/LL-SC/SMC instruction & concurrency tests
    │   ├── vfs/                         # Host, GDFX ISO, ZArchive .zar, STFS, GOD/SVOD mount & read tests
    │   ├── kernel/                      # XEX2 decrypt/LZX, ordinal linking, NT sync objects, APC/DPC, r13 KPCR
    │   ├── gpu/                         # PM4 packet disassembly, UCODE -> SSA IR -> MSL 4.1 compilation
    │   └── apu/                         # 320-ctx XMA2 state machine, packet straddling, loop-end, SPSC ring
    ├── integration/                     # Target: XMetalAppTests (XCTest / Swift Testing via mobilebuildmcp)
    │   ├── Metal4CoreTests.swift        # Live MTL4CommandQueue/Allocator/ArgumentTable/TextureViewPool/RGB* vfetch
    │   ├── EDRamGoldenTests.swift       # Offscreen Tier-A & Tier-B ROV 7e3/20e4/PWL/MSAA SSIM golden-PNG tests
    │   ├── MetalFXTests.swift           # MTL4FXSpatialScaler, MTL4FXTemporalScaler, MTL4FXFrameInterpolator
    │   └── BridgeInteropTests.swift     # Swift 6.4.2 <-> C++23 Span, ~Copyable, InlineArray, @c callback tests
    ├── ui/                              # cua-driver native macOS GUI regression scripts
    └── fixtures/                        # Synthetic PPC64 .bin, mock XEX2, XMA2 streams, golden PNGs
```

### 2.2 CMake 4.5+ Module DAG (15 Core Libraries + CLI + Tests)

Every core C++23 library is declared via `xmetal_add_library()` in `cmake/XMetalTargets.cmake`, exporting `xmetal::<name>` aliases cleanly (mirroring ReXGlue's acyclic target discipline). Concrete GPU/Audio/Input implementations never leak upward into `xmetal-kernel` or `xmetal-cpu-*`; all cross-subsystem interaction traverses `IGraphicsSystem`, `IAudioSystem`, and `IInputSystem`.

```mermaid
flowchart TD
    base["xmetal-base"]
    mem["xmetal-memory"]
    vfs["xmetal-vfs"]
    hir["xmetal-cpu-hir"]
    ppc["xmetal-cpu-ppc"]
    a64["xmetal-cpu-a64"]
    aot["xmetal-cpu-aot"]
    gpuc["xmetal-gpu-common (IGraphicsSystem, PM4)"]
    ucode["xmetal-gpu-ucode (UCODE to SSA to MSL 4.1)"]
    mtl4["xmetal-gpu-metal4 (Metal 4.1 and MetalFX)"]
    apu["xmetal-apu (IAudioSystem, AUHAL, XMA2)"]
    hid["xmetal-hid (IInputSystem, GCController)"]
    krnl["xmetal-kernel (XEX2, xboxkrnl, xam, xbdm)"]
    rt["xmetal-runtime (Emulator, Patcher, Profiles)"]
    br["xmetal-bridge (XMetalBridge C/C++23 ABI)"]
    cli["xmetal-cli"]
    tst["xmetal-tests"]
    shaders["XMetalShaders.metallib (Metal 4.1)"]
    app["XMetalApp (Swift 6.4.2 + XcodeGen)"]

    mem --> base
    vfs --> base
    hir --> base
    ppc --> hir
    ppc --> mem
    a64 --> hir
    a64 --> ppc
    a64 --> mem
    aot --> hir
    aot --> a64
    aot --> ppc
    gpuc --> mem
    ucode --> gpuc
    mtl4 --> gpuc
    mtl4 --> ucode
    mtl4 --> shaders
    apu --> mem
    hid --> base
    krnl --> mem
    krnl --> vfs
    krnl --> ppc
    krnl --> a64
    krnl --> gpuc
    krnl --> apu
    krnl --> hid
    rt --> krnl
    rt --> aot
    rt --> mtl4
    rt --> apu
    rt --> hid
    br --> rt
    cli --> rt
    tst --> rt
    app --> br
    app --> shaders
```

| # | CMake Target | Namespace | Dependencies | Primary Responsibility |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `xmetal-base` | `xmetal::base` | System (`os_log`, `libkern`), `spdlog`, `toml++` | Platform primitives, `CNTVCT_EL0` ordered clock, typed CVars (`CLI > Env > TOML > default`), QoS threads, endian/bit helpers, `os_signpost`. |
| 2 | `xmetal-memory` | `xmetal::memory` | `xmetal-base`, `tlsf` | 4 GiB + 16 KiB VA map, 512 MiB permanently-RW backing, `mach_vm_remap` (`0xA0000000`/`0xC0000000`), `+0x1000` `0xE0000000`, 4 KiB software dirty table (128 KiB byte-per-page array) + `FEAT_CRC32`, TLSF `GuestAllocator`. |
| 3 | `xmetal-cpu-hir` | `xmetal::cpu::hir` | `xmetal-base` | SSA HIR opcodes, `HIRBuilder`, CFG/ContextPromotion/ConstantProp/DCE/Late-MemorySequenceCombination/RegAlloc passes. |
| 4 | `xmetal-cpu-ppc` | `xmetal::cpu::ppc` | `xmetal-cpu-hir`, `xmetal-memory` | `alignas(128) PPCContext`, Xenon PPC64 + VMX128 decoder, `PPCTranslator` → HIR emitters, `FPSCR` host sync. |
| 5 | `xmetal-cpu-a64` | `xmetal::cpu::a64` | `xmetal-cpu-hir`, `xmetal-cpu-ppc`, `xmetal-memory`, `xbyak_aarch64` | Tier-1 ARM64 Dynamic JIT, `MAP_JIT` code cache, NEON VMX128, `REV*`, hardened 128 B LL/SC + `FEAT_LSE`, thunks, JIT PC symbol table. |
| 6 | `xmetal-cpu-aot` | `xmetal::cpu::aot` | `xmetal-cpu-hir`, `xmetal-cpu-a64`, `xmetal-cpu-ppc`, `zstd` | Runtime CFG profiler, Tier-2 background optimizing compiler (Efficiency cores), content-addressed AOT cache, warm-boot `MAP_JIT` loader, SMC invalidation. |
| 7 | `xmetal-vfs` | `xmetal::vfs` | `xmetal-base`, `zarchive`, `zstd` | `VirtualFileSystem` + `HostPathDevice`, `DiscImageDevice` (GDFX ISO), `DiscZArchiveDevice` (`.zar`), `StfsContainerDevice`, `XContentContainerDevice` (GOD/SVOD). |
| 8 | `xmetal-gpu-common` | `xmetal::gpu` | `xmetal-memory` | `IGraphicsSystem` interface, `NullGraphicsSystem`, Xenos R500 registers/formats/tile math, PM4 ring buffer & packet disassembler, `CommandProcessor`. |
| 9 | `xmetal-gpu-ucode` | `xmetal::gpu::ucode` | `xmetal-gpu-common` | Xenos VLIW UCODE disassembler, control-flow structurer, SSA shader IR, direct **MSL 4.1** (`MTLLanguageVersion4_1`) emitter. |
| 10 | `xmetal-gpu-metal4` | `xmetal::gpu::metal4` | `xmetal-gpu-common`, `xmetal-gpu-ucode`, `Metal`, `MetalFX`, `QuartzCore` | Obj-C++23 Metal 4.1 engine: zero-copy `guestRAMBuffer`, `MTL4*` queues/allocators/tables/pools/residency, Tier-A TBDR & Tier-B ROV eDRAM, Mesh shaders, `MTL4Archive`, `MTL4FX*`, EDR. |
| 11 | `xmetal-apu` | `xmetal::apu` | `xmetal-memory`, `AudioToolbox`, `CoreAudio`, `Accelerate`, `ffmpeg-xma` | `IAudioSystem`, 100% C++23 AUHAL + `AudioWorkIntervalCreate` + `os_workgroup_t` + `vDSP`, lock-free SPSC ring, 320-context XMA/XMA2 decoder, `NullAudioSystem`. |
| 12 | `xmetal-hid` | `xmetal::hid` | `xmetal-base`, `GameController`, `CoreHaptics` | `IInputSystem`, Obj-C++23 `GCController` + `GCDeviceHaptics` + macOS 27 `GCControllerHomeButtonSettingsManager`, keyboard mapper, `NullInputSystem`. |
| 13 | `xmetal-kernel` | `xmetal::kernel` | `xmetal-memory`, `xmetal-vfs`, `xmetal-cpu-ppc`, `xmetal-cpu-a64`, `xmetal-gpu-common`, `xmetal-apu`, `xmetal-hid`, `libmspack` | XEX2 decryptor/LZX loader, `ExportResolver`, `KernelState`, `ObjectTable`, `XThread`/`KPCR`, APC/DPC, `xboxkrnl.exe`, `xam.xex`, `xbdm.xex`. |
| 14 | `xmetal-runtime` | `xmetal::runtime` | `xmetal-kernel`, `xmetal-cpu-aot`, `xmetal-gpu-metal4`, `xmetal-apu`, `xmetal-hid` | Top-level `Emulator` lifecycle orchestrator, per-TitleID TOML profile loader, binary/memory patcher, telemetry snapshots. |
| 15 | `xmetal-bridge` | `xmetal::bridge` | `xmetal-runtime` | Narrow, template-free C/C++23 interop boundary (`XMetalBridge`, `module.modulemap`) consumed by Swift 6.4.2 (`Span`, `~Copyable`, `InlineArray`, `@c`). |
| CLI | `xmetal-cli` | — | `xmetal-runtime` | Headless test runner, deterministic frame benchmark, `vfs-dump`, offline UCODE→MSL dump, PPC disassembler. |
| Tests | `xmetal-tests` | — | `xmetal-runtime`, `Catch2` | Automated C++23 CTest suite across base, memory, PPC/VMX128/JIT, VFS, kernel, PM4/UCODE, and XMA2. |

### 2.3 `CMakePresets.json` Configuration Outline

Three presets strictly pin **Apple Clang 21.0.0** (`/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++`), Ninja `1.13.2`, `CMAKE_CXX_STANDARD=23`, `CMAKE_OSX_ARCHITECTURES=arm64`, `CMAKE_OSX_DEPLOYMENT_TARGET=27.0`, `CMAKE_EXPORT_COMPILE_COMMANDS=ON`, and `ccache`:

- **`macos-arm64-debug`**: `-O0 -g -DXMETAL_DEBUG=1` (fast incremental dev & LLDB inspection).
- **`macos-arm64-profile`**: `-O2 -g -fno-omit-frame-pointer -DXMETAL_PROFILE=1` (**mandatory** preset for Instruments / `axiom_xcprof_*` / `memorydetective` / `axiom_xcsym_*` accurate unwinding).
- **`macos-arm64-release`**: `-O3 -g -flto=thin -DNDEBUG` (paired with `DWARF with dSYM File` in Xcode archive for crash symbolication and release distribution).

### 2.4 XcodeGen `project.yml` Outline

```yaml
name: X-Metal
options:
  bundleIdPrefix: com.xmetal
  deploymentTarget:
    macOS: "27.0"
  xcodeVersion: "27.2"
  createIntermediateGroups: true

configs:
  Debug: debug
  Profile: release
  Release: release

settings:
  base:
    ARCHS: arm64
    MACOSX_DEPLOYMENT_TARGET: "27.0"
    SWIFT_VERSION: "6.0"                          # Swift 6.4.2 strict concurrency mode
    SWIFT_APPROACHABLE_CONCURRENCY: YES           # Enables InferIsolatedConformances & NonisolatedNonsendingByDefault
    SWIFT_DEFAULT_ACTOR_ISOLATION: MainActor      # Approachable Concurrency default for UI target
    SWIFT_OBJC_INTEROP_MODE: objcxx               # Emits -cxx-interoperability-mode=default + -Xcc -std=c++23
    CLANG_CXX_LANGUAGE_STANDARD: c++23
    CLANG_CXX_LIBRARY: libc++
    MTL_LANGUAGE_REVISION: Metal41                # Verified Xcode 27.2 setting -> -std=metal4.1 (MTLLanguageVersion4_1)
    MTL_MATH_MODE: SAFE                           # Preserves Xbox 360 NaN / 0*Inf shader semantics
    ENABLE_HARDENED_RUNTIME: YES                  # Requires same-Team-ID Apple Development / Developer ID cert on app + embedded LGPL .dylibs (local non-HR Debug override allowed only if no Apple Dev cert is installed; never disable Library Validation on HR/Release)
  configs:
    Debug:
      DEBUG_INFORMATION_FORMAT: dwarf
      GCC_OPTIMIZATION_LEVEL: 0
      SWIFT_OPTIMIZATION_LEVEL: -Onone
    Profile:
      DEBUG_INFORMATION_FORMAT: dwarf-with-dsym
      GCC_OPTIMIZATION_LEVEL: 2
      SWIFT_OPTIMIZATION_LEVEL: -O
      OTHER_CFLAGS: ["-fno-omit-frame-pointer"]
      OTHER_CPLUSPLUSFLAGS: ["-fno-omit-frame-pointer"]
    Release:
      DEBUG_INFORMATION_FORMAT: dwarf-with-dsym
      GCC_OPTIMIZATION_LEVEL: 3
      SWIFT_OPTIMIZATION_LEVEL: -O
      LLVM_LTO: YES_THIN

targets:
  XMetalApp:
    type: application
    platform: macOS
    sources:
      - path: app
        excludes: ["Info.plist", "XMetal.entitlements"]
      - path: shaders
        includes: ["**/*.metal"]                  # Compiled via Xcode Metal Toolchain into XMetalShaders.metallib
    info:
      path: app/Info.plist
    entitlements:
      path: app/XMetal.entitlements
    preBuildScripts:
      - name: "Build X-Metal C++23 Core (CMake/Ninja + libtool merge + LGPL dylib staging)"
        # Normalizes ${CONFIGURATION} (Debug/Profile/Release) -> lowercase CMake preset,
        # builds all 15 static libs + permissive static submodules into libxmetal_core.a via libtool -static,
        # and stages LGPL-2.1 .dylibs (libmspack Phase 1+, ffmpeg-xma Phase 6+) for Contents/Frameworks/.
        script: "${SRCROOT}/scripts/build_core_for_xcode.sh ${CONFIGURATION}"
        inputFileLists: ["${SRCROOT}/build/xcode_core_inputs.xcfilelist"]
        outputFileLists: ["${SRCROOT}/build/xcode_core_outputs.xcfilelist"]
    settings:
      base:
        PRODUCT_BUNDLE_IDENTIFIER: com.xmetal.emulator
        PRODUCT_NAME: X-Metal
        METAL_LIBRARY_FILE_BASE: XMetalShaders    # Verified Xcode 27.2 setting -> emits XMetalShaders.metallib
        MTL_ENABLE_DEBUG_INFO: INCLUDE_SOURCE
        SWIFT_INCLUDE_PATHS: "$(SRCROOT)/include/xmetal/bridge"
        LD_RUNPATH_SEARCH_PATHS: ["$(inherited)", "@executable_path/../Frameworks"]
        OTHER_LDFLAGS:
          - "-lxmetal_core"                       # Merged archive (15 libxmetal-*.a + permissive static submodules via libtool -static)
      configs:
        Debug:
          LIBRARY_SEARCH_PATHS: ["$(SRCROOT)/build/macos-arm64-debug/lib"]
        Profile:
          LIBRARY_SEARCH_PATHS: ["$(SRCROOT)/build/macos-arm64-profile/lib"]
        Release:
          LIBRARY_SEARCH_PATHS: ["$(SRCROOT)/build/macos-arm64-release/lib"]
    dependencies:
      - sdk: Metal.framework
      - sdk: MetalFX.framework
      - sdk: QuartzCore.framework
      - sdk: AudioToolbox.framework
      - sdk: CoreAudio.framework
      - sdk: Accelerate.framework
      - sdk: GameController.framework
      - sdk: CoreHaptics.framework

  XMetalAppTests:
    type: bundle.unit-test
    platform: macOS
    sources:
      - path: tests/integration
    dependencies:
      - target: XMetalApp

schemes:
  XMetalApp:
    build:
      targets:
        XMetalApp: all
        XMetalAppTests: [test]
    test:
      gatherCoverageData: true
      targets:
        - XMetalAppTests
    profile:
      config: Profile
```

> **Note on SwiftPM C++23 Packages:** If any auxiliary local SwiftPM package (e.g., `Packages/XMetalKit`) wraps C++23 code directly, its `Package.swift` **must** specify `cxxLanguageStandard: .cxx2b` (or `.gnucxx2b`) — Xcode 27.2's `PackageDescription` rejects `.cxx23`, while `.cxx2b` compiles with `__cplusplus == 202302L`.

### 2.5 `app/XMetal.entitlements` & `app/Info.plist` Keys

**`app/XMetal.entitlements` (Minimal, Hardened Runtime + Developer ID Compliant):**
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
- **Security Discipline:** Keep `com.apple.security.app-sandbox` omitted (`false`). Never enable `com.apple.security.cs.allow-unsigned-executable-memory` or `com.apple.security.cs.disable-library-validation`. Do **not** include `com.apple.security.device.usb` (App Sandbox–only key). Only add `com.apple.security.device.audio-input` (+ `NSMicrophoneUsageDescription`) if Xbox 360 headset mic passthrough is added later. Optional Phase 8/9 hardening: evaluate `com.apple.security.cs.jit-write-allowlist` (`PTHREAD_JIT_WRITE_ALLOW_CALLBACKS_NP` + `pthread_jit_write_freeze_callbacks_np()`).

**`app/Info.plist` Required Keys:**
- `CFBundleIdentifier`: `com.xmetal.emulator`
- `LSMinimumSystemVersion`: `27.0`
- `LSSupportsGameMode`: `true` (**required** on macOS 26/27 — doubles Bluetooth controller polling, throttles background daemons, prioritizes CPU/GPU)
- `LSApplicationCategoryType`: `public.app-category.games`
- **Explicitly Omitted:** `GCSupportsGameMode` (deprecated iOS 18 key), `NSSupportsAutomaticGraphicsSwitching` (obsolete Intel dual-GPU key).

---

## 3. Antigravity Apple Development Workflow & Tooling Protocol

Every implementation phase integrates Antigravity's verified Apple MCP servers and skills while respecting strict **macOS platform boundaries** and **terminal sandbox constraints** audited in [antigravity-apple-tooling.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/antigravity-apple-tooling.md).

### 3.1 Operating Protocol by Activity

| Activity | Primary MCP / Skill | Mandatory Procedure & Guardrails |
| :--- | :--- | :--- |
| **Apple API & Metal 4.1 Verification** | `sosumi` + `axiom` + `context7_context7` | Query `sosumi` (`searchAppleDocumentation`, `fetchAppleDocumentation`, `fetchAppleVideoTranscript`) and `axiom` (`axiom_search_skills` with `source:"apple"\|"axiom"`, sectioned `axiom_read_skill` — never full reads on large skills). **Always verify protocol conformances and `@available(macOS 27, *)` directly in `MacOSX27.2.sdk` headers / `.swiftinterface`.** Use `context7_context7` (`resolve-library-id` → `query-docs`, max 3 calls/tool) for CMake 4, Catch2, FFmpeg, zstd, and toml++. |
| **C++23 Core Build & Unit Tests** | `cmake` + `ninja` + `ctest` (sandboxed) | Run `cmake --preset macos-arm64-debug`, `cmake --build --preset ...`, and `ctest --preset ...` inside the terminal sandbox, setting `CLANG_MODULE_CACHE_PATH=/tmp/clang-module-cache` when Apple framework headers are included. Run `clang-tidy` / `clang-format` via `/opt/homebrew/opt/llvm/bin/`. |
| **macOS App Build, Metal Shaders & Integration Tests** | `mobilebuildmcp` (+ `/opt/homebrew/bin/xcproject`) | **First call in every session:** `session_show_defaults` (never run in parallel with `discover_projs`). Then `build_macos`, `test_macos` (with `-enableCodeCoverage YES`), `launch_mac_app`, `stop_mac_app`, `get_coverage_report`, `get_file_coverage`. Use `xcproject inspect` for fast read-only `.xcodeproj` checks. |
| **CPU JIT & Microarch Profiling** | `axiom_xcprof_*` (`Profile` config) | Run `axiom_xcprof_doctor` once. Record with `axiom_xcprof_record` (`Time Profiler`, `CPU Counters`, `Processor Trace`, `Audio System Trace`; pass `allowLaunch: true` when launching headless binaries). Gate PRs with `axiom_xcprof_compare(failOnRegression: true, thresholdPct: 3.0)`. |
| **Memory, Leaks, Hitches, Hangs & macOS Logs** | `memorydetective` (`Profile` config) | Launch target with **`MallocStackLogging=1`** (mandatory on macOS 26+ for `leaks --outputGraph`). Use `captureMemgraph` → `analyzeMemgraph` → `findCycles` → `classifyCycle` → `analyzeAbandonedMemory` → `verifyFix`. Profile `Metal System Trace` / `Game Performance` / `Animation Hitches` / `App Launch` via `recordTimeProfile` (or `recordViaInstrumentsApp` fallback) → `summarizeTrace` → `analyzeMemoryFootprint` / `analyzeAllocations` / `analyzeAnimationHitches` / `analyzeHangs` → `compareTracesByPattern`. Capture macOS Unified Logs (`com.xmetal.emulator`) via **`logShow` / `logStream`**. |
| **GPU Draw-Call & Shader Inspection** | Xcode Metal Debugger (`.gputrace`) | Wire a developer hotkey/CLI flag calling `MTLCaptureManager` (`MTLCaptureDestination.gpuTraceDocument`) to capture `.gputrace` bundles for individual Xenos draw calls, `MTL4ArgumentTable` slots, and eDRAM tiles (not covered by `xctrace`). |
| **Crash Symbolication & Native JIT Debugging** | `axiom_xcsym_*` + `lldb-mcp` (+ `pyghidra-mcp`) | Symbolicate `.ips` crashes with `axiom_xcsym_verify` → `axiom_xcsym_crash` (honor partial-report exit codes `3`/`4`/`7`; route `hang_report` to `memorydetective` `analyzeHangs`). Resolve `MAP_JIT` frames via X-Metal's runtime JIT PC→guest-PPC symbol table and inspect live traps/registers with **`lldb-mcp`** (`debugger_list`, `command`). Use `pyghidra-mcp` strictly for clean-room homebrew/test XEX2 ABI & ordinal verification. |
| **macOS 27 Liquid Glass UI Craft & GUI QA** | `impeccable` + `axiom` + `cua-driver` | Load `impeccable context` + `craft-floor.md` (`Operate` mode for Library/Settings/Inspector; `Experience` mode for Viewport). Fill Impeccable's missing `macos.md` with Axiom's `axiom-design--liquid-glass`, `axiom-macos--*`, Xcode 27.2 Liquid Glass docs, and `sosumi` HIG. Run `liquid-glass-auditor`, `swiftui-performance-analyzer`, `accessibility-auditor`. Automate native macOS GUI QA background-safely with **`cua-driver`** (`check_permissions({prompt:false})`, `agent_display`, `launch_app`, `get_window_state`, `run_steps({observe:{}})`, `invoke_menu`, `verify_state`, `start_recording`/`stop_recording`). |
| **Developer ID Signing & DMG Notarization** | `asc` + `xcodebuild -exportArchive` + `hdiutil`/`codesign`/`spctl` | Phases 0–8 use same-Team-ID local **Apple Development** signing across `X-Metal.app` & embedded `Contents/Frameworks/*.dylib`s with `XMetal.entitlements` (`allow-jit`, Hardened Runtime + Library Validation active; pure ad-hoc `-` is strictly a local non-Hardened-Runtime `Debug` fallback when no Apple Development cert is configured). In Phase 9: run `asc auth status`, `asc doctor`, `asc xcode doctor` first; archive via `asc xcode archive`; export via **`xcodebuild -exportArchive`** (`ExportOptions.developer-id.plist` with `method=developer-id` — `asc xcode export` lacks `developer-id`); sign embedded LGPL `.dylib`s & `.dmg`; submit via `asc notarization submit --wait`; staple `.dmg` directly (`asc notarization staple --confirm`); verify with `asc notarization validate` & `spctl`. Always confirm with user before mutating/notarizing. |

### 3.2 Hard Platform Boundaries & Terminal Sandbox Routing Rules

| Verified Constraint / Trap | Root Cause | Mandatory X-Metal Rule |
| :--- | :--- | :--- |
| **`mobilebuildmcp` `screenshot` / `snapshot_ui` / `debugging`** | `targetPlatforms` is iOS/Simulator-only | **Never call for macOS X-Metal.** Use **`cua-driver`** for macOS screenshots/AX/GUI automation and **`lldb-mcp`** for macOS LLDB debugging. |
| **`axiom_xclog_*`** | Targets iOS Simulators / physical iOS devices | **Never call for macOS X-Metal.** Use **`memorydetective` `logShow` / `logStream`** (`subsystem: "com.xmetal.emulator"`). |
| **SwiftPM `CXXLanguageStandard`** | `PackageDescription` lacks `.cxx23` | Always use **`.cxx2b`** (or `.gnucxx2b`) in any `Package.swift` wrapping C++23. |
| **`xcrun metal` / `xcrun metallib` in terminal sandbox** | Cryptex mount returns `EPERM` (misleading `"missing Metal Toolchain"`) | **Never re-download MetalToolchain.** Compile `.metal` shaders via host-side **`mobilebuildmcp` (`build_macos`)** or invoke standalone `xcrun metal` outside sandbox. |
| **`xctrace` in terminal sandbox** | Crashes (`NSCocoaErrorDomain 512`) writing `InstrumentsCLI` cache | **Never invoke raw `xctrace` in sandbox.** Always use host-side **`axiom_xcprof_*`** or **`memorydetective`**. |
| **Bare `swift` CLI in terminal sandbox** | `ModuleCache` write returns `EPERM` | Use **`mobilebuildmcp`** (`swift_package_build`/`test`, `build_macos`); pass `CLANG_MODULE_CACHE_PATH=/tmp/clang-module-cache` for sandboxed `cmake`/`clang++`. |
| **`asc` API / `security` / `codesign` in sandbox** | Keychain & HTTPS `api.appstoreconnect.apple.com` blocked | Split command chains; run **only** the single Keychain/Notary command unsandboxed (`BypassSandbox: true`) after explicit user confirmation. |
| **`swift-mlx` on emulation hot path** | Non-`Sendable` `MLXArray`, global `evalLock`, lazy graph sync | **Zero `swift-mlx` in CPU/GPU/APU loops.** Reserve strictly for offline/opt-in auxiliary tools inside an actor capped by `WiredMemoryTicket.withWiredLimit`. |

---

## 4. Phased Step-by-Step Implementation Roadmap (Phase 0 – Phase 9)

```mermaid
flowchart LR
    P0["Phase 0: Scaffold & CI"] --> P1["Phase 1: Base, UMA, VFS, XEX2"]
    P1 --> P2["Phase 2: PPC64, HIR, Tier-1 A64 JIT"]
    P2 --> P3["Phase 3: Kernel HLE & 6-Thread Bring-Up"]
    P3 --> P4["Phase 4: PM4 & Metal 4.1 + UCODE-to-MSL"]
    P4 --> P5["Phase 5: Tier-A TBDR eDRAM & 3D Games"]
    P5 --> P6["Phase 6: AUHAL/XMA2, GameController & Playable Titles"]
    P6 --> P7["Phase 7: Tier-B ROV, Mesh/Tess, memexport, AAA"]
    P7 --> P8["Phase 8: Tier-2 AOT, MTL4Archive, MetalFX 4.1, 120Hz EDR"]
    P8 --> P9["Phase 9: Liquid Glass App, Audit, GUI QA & Notarization"]
```

---

### Phase 0: Repository Scaffolding, Hybrid CMake+XcodeGen Build, `XMetal.entitlements`, CI & Antigravity MCP Harness Bring-Up

#### Goal
Establish a clean, warning-free hybrid C++23 (CMake 4.5+ / Ninja / Apple Clang 21) + Swift 6.4.2 (XcodeGen / `X-Metal.xcodeproj`) build graph with all 15 static library skeletons, `XMetalBridge`, `XMetalShaders.metallib`, `XMetal.entitlements`, headless CLI, Catch2/XCTest harnesses, and verified Antigravity MCP instrumentation before writing emulation logic.

#### Ordered Engineering Steps
1. **Create CMake Toolchain & Module Macros:**
   - Write `cmake/SetupAppleToolchain.cmake` pinning Apple Clang 21 (`/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++`), `-std=c++23`, `arm64`, `MACOSX_DEPLOYMENT_TARGET=27.0`, `ccache` launcher, and strict warning flags (**`-Wall -Wextra -Werror`**) scoped strictly to `xmetal-*` targets under `src/` (never `third_party/`).
   - Write `cmake/XMetalTargets.cmake` defining `xmetal_add_library()` with automatic `xmetal::*` CMake alias synthesis (ReXGlue pattern).
   - Write root `CMakeLists.txt` and `CMakePresets.json` (`macos-arm64-debug`, `macos-arm64-profile`, `macos-arm64-release`) declaring all 15 core library targets (`xmetal-base` through `xmetal-bridge`), `xmetal-cli`, and `xmetal-tests` (Catch2 + CTest).
2. **Pin Bootstrap Dependencies as Git Submodules (`third_party/`):**
   - Pin `Catch2`, `spdlog`, `tomlplusplus`, `tlsf`, and `xbyak_aarch64` as deterministic Git submodules under `third_party/` (isolated from `xmetal-*` warning flags, enabling **100% offline terminal sandbox builds** after initial clone; license headers verified as `BSD-3-Clause` / `MIT` / `BSL-1.0`).
3. **Create Stub Skeletons & Narrow Swift↔C++23 Bridge:**
   - Create minimal version/identity compilation units in each of the 15 `src/*` targets (`xmetal::base::VersionInfo()`), stamped with **BSD-3-Clause** headers.
   - Create `include/xmetal/bridge/xmetal_bridge.h`, `xmetal_bridge_types.h`, and `module.modulemap` exporting a clean, template-free C/C++23 ABI (`xmetal_engine_create`, `xmetal_engine_destroy`, `xmetal_version_string`) verifiable from Swift 6.4.2.
   - Create minimal `shaders/presentation/present_blit.metal` (`MTLLanguageVersion4_1` passthrough shader) to validate `XMetalShaders.metallib` compilation end-to-end.
4. **Create XcodeGen Spec, Entitlements & App Shell Skeleton:**
   - Write `app/XMetal.entitlements` (`com.apple.security.cs.allow-jit = true`; `com.apple.security.app-sandbox` omitted / `false`) configured for same-Team-ID local **Apple Development** signing during Phases 0–8 (preserving Hardened Runtime + Library Validation; pure ad-hoc `-` signing is only a fallback for local non-Hardened-Runtime `Debug` builds or Phase 0 before embedded `.dylib`s when no Apple Development cert is configured).
   - Write `app/Info.plist` (`CFBundleIdentifier = com.xmetal.emulator`, `LSMinimumSystemVersion = 27.0`, `LSSupportsGameMode = YES`, `LSApplicationCategoryType = public.app-category.games`).
   - Write `scripts/build_core_for_xcode.sh` and `scripts/gen_xcfilelists.sh`: normalize Xcode's capitalized `${CONFIGURATION}` (`Debug`/`Profile`/`Release`) to lowercase (`debug`/`profile`/`release`) before invoking `cmake --build --preset "macos-arm64-${cfg_lower}"` (preventing case-sensitive CMake preset and APFS path failures), merge all 15 `libxmetal-*.a` targets plus permissive static submodules (`xbyak_aarch64`, `tlsf`, `zarchive`, `zstd`, `spdlog`) into `build/macos-arm64-${cfg_lower}/lib/libxmetal_core.a` via `libtool -static`, and stage embedded LGPL-2.1 `.dylib`s (`libmspack` Phase 1+, `ffmpeg-xma` Phase 6+) with `@rpath` install names for embedding & signing into `X-Metal.app/Contents/Frameworks/` under the **same Team ID** as `X-Metal.app` (local Apple Development cert in Phases 1–8; Developer ID + `--timestamp` in Phase 9, retaining Hardened Runtime Library Validation; ad-hoc `-` only as a local non-Hardened-Runtime `Debug` fallback), skipping work in milliseconds when `.xcfilelist` inputs are unchanged.
   - Write `project.yml` and generate `X-Metal.xcodeproj` via `xcodegen generate`.
   - Write minimal `app/XMetalApp.swift` verifying `XMetalBridge` calls, enforcing the hard startup floor assertion **`device.supportsFamily(.apple9) && device.supportsFamily(.metal4)`** (M3/M4/M5/M6 + Metal 4.1), and displaying dynamically detected hardware telemetry (`Apple10`/`Apple11` Neural Accelerators, `FEAT_AFP`/`FEAT_CSSC`, `hw.nperflevels` core topology, `16 KiB` page size).
5. **Configure `.gitignore`, Linting, Formatting & `.mobilebuildmcp/config.yaml`:**
   - Create root `.gitignore` **explicitly ignoring `games/`, `SystemUpdate/`, `.local-baselines/`, `*.iso`, `*.xex`, `*.lex`, `*.xzp`, `*.xtt`, `*.zar`, `*.god`, `build/`, `.build/`, and `.asc/artifacts/`** so user-supplied Xbox 360 disc images (including `games/Halo 4 ... (Disc 1).iso`), optional local retail system updates (`SystemUpdate/`), and local regression artifacts are never staged, committed, or copied into `X-Metal.app` bundles. Verify `project.yml` source globs strictly exclude `games/`, `SystemUpdate/`, and `.local-baselines/`.
   - Add `.clang-format`, `.clang-tidy`, `.swiftlint.yml`, and `scripts/lint.sh` (invoking `/opt/homebrew/opt/llvm/bin/clang-tidy` on `compile_commands.json` + `swiftlint` + `xcrun swift-format`).
   - Persist `.mobilebuildmcp/config.yaml` pointing at `X-Metal.xcodeproj`, scheme `XMetalApp`, `arch: arm64`, `bundleId: com.xmetal.emulator`.

#### Antigravity MCP / Skill Commands to Run
- `context7_context7`: `resolve-library-id` + `query-docs` for CMake 4 presets and Catch2 v3 CTest integration.
- `mobilebuildmcp`:
  1. `session_show_defaults` (first call, standalone)
  2. `session_set_defaults({projectPath: "/Users/patricedery/Coding projects/x-metal/X-Metal.xcodeproj", scheme: "XMetalApp", configuration: "Debug", arch: "arm64", bundleId: "com.xmetal.emulator", persist: true})`
  3. `build_macos` (verifies CMake pre-build, Apple Clang 21 linkage, Swift 6.4.2 interop, and Metal 4.1 Cryptex shader compilation)
  4. `test_macos({extraArgs: ["-enableCodeCoverage", "YES", "-resultBundlePath", ".build/Phase0.xcresult"]})` → `get_coverage_report`
- `xcproject inspect /Users/patricedery/Coding\ projects/x-metal/X-Metal.xcodeproj` (read-only settings audit).
- `axiom_xcprof_doctor` + `memorydetective` (`listTraceDevices`, `listTraceTemplates`) + `cua-driver` (`health_report`, `check_permissions({prompt: false})`) to validate the full profiling & QA environment on Day 1.

#### Automated Tests & Bring-Up Milestone
- **Unit (`ctest`):** `xmetal-tests` passes skeleton version/ABI smoke test; `xmetal-cli --version` prints Apple Clang 21 + M6 host telemetry.
- **Integration (`test_macos`):** `BridgeInteropTests.swift` calls `XMetalBridge`, asserts `MTLCreateSystemDefaultDevice()` satisfies **`supportsFamily(.apple9) && supportsFamily(.metal4)`**, logs runtime-detected `Apple10`/`Apple11` + `FEAT_AFP`/`FEAT_CSSC` + core-tier topology, and loads `XMetalShaders.metallib`.
- **Milestone:** `XMetalApp` builds cleanly in `Debug`, `Profile`, and `Release` configurations, launches on macOS 27.2.1 with local Apple Development signing (or Phase-0 ad-hoc fallback when no Apple Development cert is configured) + `com.apple.security.cs.allow-jit`, and proves `pthread_jit_write_protect_supported_np() == 1`.

#### Exit Criteria & Quantitative KPIs
- Zero compiler warnings in `src/` and `app/` under Swift 6 strict concurrency and `-Wall -Wextra -Werror` (scoped to `xmetal-*` targets only).
- Incremental no-op `build_macos` completes in **< 2.0 s** (verified `.xcfilelist` cache hit).
- Clean `cmake --build --preset macos-arm64-debug` builds all 15 targets in **< 10 s** with Ninja + `ccache`.
- `codesign -d --entitlements :-` on built `X-Metal.app` confirms `com.apple.security.cs.allow-jit = true`, `app-sandbox` omitted (`false`), and zero unauthorized entitlements; `git status --ignored` confirms `games/` and `SystemUpdate/` are ignored & unmodified and absent from `X-Metal.app/Contents/Resources`.

---

### Phase 1: Core Foundations — `xmetal-base`, 512 MiB UMA Memory Subsystem, VFS & XEX2 Loader

#### Goal
Build the rock-solid Apple Silicon 16 KiB–native foundation: deterministic clock/CVar/logging infrastructure, the complete 4 GiB Xbox 360 virtual address map backed by a permanently-RW 512 MiB physical arena with zero-copy `mach_vm_remap` mirrors and 4 KiB `FEAT_CRC32` dirty tracking, a complete VFS supporting all major Xbox 360 container formats, and a full XEX2 decryptor/LZX loader.

#### Ordered Engineering Steps
1. **`xmetal-base` (`include/xmetal/base/`, `src/base/`):**
   - Implement `logging.h/.cc` bridging `spdlog` sinks and macOS Unified Logging (`os_log_create("com.xmetal.emulator", "base"|"memory"|"jit"|"kernel"|"gpu"|"apu"|"vfs")`) plus `os_signpost` interval helpers (`profiling.h`).
   - Implement typed CVar registry (`cvar.h/.cc`) with strict precedence (**CLI flags > Env vars > TOML config > defaults**) and late-registration support (`config/default.config.toml`).
   - Implement ARM64 ordered guest timebase clock (`clock.h/.cc`): read `CNTVCT_EL0` paired with `ISB` / acquire-release ordering (applying ReXGlue `v0.12.0`'s ARM64 tick-sequence lesson) and scale cleanly to Xbox 360's exact **49.875 MHz** Xenon timebase (`mftb`).
   - Implement Apple Silicon QoS thread helpers (`threading.h/.cc`) dynamically detecting `hw.nperflevels` core topology at runtime (adapting seamlessly across M3/M4/M5 2-tier P+E and M6 3-tier `2S+4P+6E` systems) and mapping guest/GPU threads to `QOS_CLASS_USER_INTERACTIVE` and background I/O/AOT/shader workers to `QOS_CLASS_UTILITY`.
2. **`xmetal-memory` (`include/xmetal/memory/`, `src/memory/`):**
   - Allocate **one dedicated, permanently `PROT_READ | PROT_WRITE`, 16 KiB-aligned 512 MiB physical RAM backing** (`physicalRAMBackingRW`) via `mach_vm_allocate`. **Invariant:** Never call `mprotect` or `mach_vm_protect` on `physicalRAMBackingRW` so Metal's zero-copy `MTLBuffer` view never breaks.
   - Reserve a contiguous **4 GiB + 16 KiB virtual address space** (`virtual_membase`, accommodating the 16 KiB wrap-around guard tail for `0xE0000000`) via `mach_vm_allocate` (`VM_PROT_NONE`) and establish Xbox 360 regions:
     - `0x00000000–0x3FFFFFFF`: `VirtualHeap` (4 KiB logical pages; align non-fixed allocations to 16 KiB host boundaries where guest flags permit).
     - `0x40000000–0x7FFFFFFF`: `VirtualHeap` (64 KiB pages) + `MmioRegistry` (`mmio.h`, covering `0x7FEA0000` XMA and Xenos GPU MMIO registers).
     - `0x80000000–0x9FFFFFFF`: XEX2 title image (`0x82000000` typical) + kernel/encrypted heaps.
     - `0xA0000000–0xBFFFFFFF` (64 KiB) & `0xC0000000–0xDFFFFFFF` (16 MiB): zero-copy physical mirrors via **`mach_vm_remap`** (`copy = FALSE`, `VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE`) pointing directly to `physicalRAMBackingRW`.
     - `0xE0000000–0xFFFFFFFF` (4 KiB, **`+0x1000` physical offset**): `mach_vm_remap` 16 KiB-aligned backing at `0xE0000000` (with 16 KiB wrap-around guard tail) and apply `+0x1000` inside `Memory::TranslateVirtual()` and JIT physical-mirror base math (`phys = (ea + 0x1000) & 0x1FFFFFFF`) because `0x1000` violates 16 KiB `mach_vm_remap` alignment.
   - Implement **4 KiB sub-page shadow metadata & dirty tracker (`dirty_tracker.h/.cc`)**:
     - Maintain `ShadowPageEntry[1,048,576]` (4 MiB covering the full 4 GiB VA space) tracking per-4 KiB guest permissions (`R/W/X`), `has_translated_code`, and `FEAT_CRC32` code digests (solving 16 KiB mixed-permission `.text`/`.data` and `memory.protect_zero` `0x0000–0x3FFF` hazards; expose `memory.protect_zero` and `memory.scribble_heap` `0xCD` CVars).
     - Maintain a **128 KiB byte-per-page 4 KiB dirty table (`uint8_t dirty_pages[131072]`)** covering all 512 MiB of physical RAM using **`0 = dirty, 1 = clean`** polarity (initialized to `0x01`, fitting cleanly in M6's 128 KiB L1D / 20 MiB L2 and enabling race-free inline `STRB WZR` dirty marks across 6 cores without bit-level RMW hazards, cleared atomically to `1` via `exchange(1, std::memory_order_acq_rel)` / `SWPALB` before hashing), paired with hardware **`FEAT_CRC32`** (`__crc32cd`) 4 KiB content hashing to verify texture/SMC changes with **zero 16 KiB `SIGSEGV` false-sharing storms**.
   - Implement `GuestAllocator` (`guest_allocator.h/.cc`) backed by deterministic $O(1)$ **TLSF** for kernel/shim heap allocations.
3. **`xmetal-vfs` (`include/xmetal/vfs/`, `src/vfs/`):**
   - Implement `VirtualFileSystem` mounting `\Device\Cdrom0` (`game:`), `\Device\Harddisk0\Partition1`, `cache:`, and `content:` over modular `IVfsDevice` implementations:
     - **`DiscImageDevice` (GDFX ISO / XISO with Automatic Partition-Offset Probing):** Probe sector 32 (`partition_base + 0x10000`, 2 KiB sectors, 64-bit `pread`/mapped offsets for 8+ GiB discs) for the 20-byte `MICROSOFT*XBOX*MEDIA` GDFX volume descriptor across Xenia's complete candidate offset table:
       1. **Trimmed XISO:** `0x00000000` (descriptor at `0x00010000`).
       2. **Legacy / Alternate XISO offsets:** `0x0000FB20` (`0x0001FB20`) and `0x00020600` (`0x00030600`).
       3. **Redump XGD3 full disc image (`8,738,846,720` B):** `0x02080000` (descriptor verified live at `0x02090000` on `games/Halo 4 ... (Disc 1).iso`).
       4. **Redump XGD2 full dual-layer disc image:** `0x0FD90000` (descriptor at `0x0FDA0000`).
       Resolve all GDFX B-tree entries as `partition_base + (uint64_t(sector) * 2048ULL)` and support runtime **Multi-Disc Swapping** (remounting `\Device\Cdrom0` and firing `xam.xex` disc-change notifications).
     - **`DiscZArchiveDevice`:** `.zar` Zstandard-compressed random-access block archives.
     - **`StfsContainerDevice`:** STFS packages for XBLA titles, DLC, title updates, and gamer profiles.
     - **`XContentContainerDevice`:** Multi-file GOD / SVOD containers.
     - **`HostPathDevice`:** Extracted host directories, save folders, and title-update overlays with immediate host file-size synchronization after writes.
   - Wire `xmetal-cli vfs-dump`, the initial **`xmetal-cli --games-dir ./games --stage=vfs-xex`** compatibility harness command, and the optional read-only **`xmetal-cli --system-update-dir ./SystemUpdate --stage=vfs-xex`** validator to auto-discover every `.iso`/`.zar`/STFS/PIRS/GOD/folder in `games/` and optional `SystemUpdate/`, detect partition/package formats, and validate `default.xex` / system `.xex` & `.lex` loading.
4. **XEX2 Executable Loader (`include/xmetal/kernel/xex_module.h`, `src/kernel/loader/`):**
   - Pin `third_party/libmspack` as a Git submodule built strictly as an **embedded `.dylib` under `Contents/Frameworks/`** (LGPL-2.1 compliant, `@rpath`, signed with the **same Team ID** as `X-Metal.app` — local Apple Development cert in Phases 1–8 and Developer ID + `--timestamp` in Phase 9 — to satisfy Hardened Runtime Library Validation; ad-hoc `-` only on local non-Hardened-Runtime `Debug` fallback) for LZX decompression, and implement clean AES-128-CBC decryption for retail, devkit, and unencrypted homebrew XEX2 images.
   - Parse `XEX2` headers, security info, optional headers (Execution ID / Title ID / Media ID, entry point, base address, default stack size, TLS template, import libraries, `.pdata` unwind tables), decompress raw/basic/LZX blocks into guest RAM at `0x82000000+`, and build the ordinal-based `ExportResolver` table (`(library, ordinal)` → HLE thunk/variable slot) plus multi-module DLL loader.

#### Antigravity MCP / Skill Commands to Run
- `sosumi`: `searchAppleDocumentation` for `mach_vm_remap`, `os_log`, `os_signpost` (verify against `MacOSX27.2.sdk/usr/include/mach/mach_vm.h`).
- `context7_context7`: `query-docs` for `tomlplusplus`, `zstd`, and `spdlog`.
- `pyghidra-mcp`: optionally inspect clean-room open-source homebrew `.xex` binaries (`import_binary`, `list_imports`, `list_exports`) to cross-verify XEX2 optional header offsets and ordinal import tables.
- `mobilebuildmcp`: `build_macos` + `test_macos`; inspect runtime Unified Logs via `memorydetective` `logShow({process: "xmetal-cli", subsystem: "com.xmetal.emulator", last: "2m"})`.

#### Automated Tests & Bring-Up Milestone
- **Unit (`ctest` — `tests/unit/base/`, `memory/`, `vfs/`, `kernel/`):**
  - Mirror coherence test: write through `0xA0000000 + off`, read identically from `0xC0000000 + off`, `physicalRAMBackingRW + off`, and `0xE0000000 + (off - 0x1000)`.
  - 16 KiB/4 KiB stress test: adjacent 4 KiB pages with mixed R/W/RO flags via `ShadowPageEntry`, `memory.protect_zero` allowing `0x1000–0x3FFF` probe without false fault, 128 KiB byte-per-page dirty table `STRB`/`SWPALB` + `FEAT_CRC32` sub-page change detection benchmark.
  - TLSF `GuestAllocator` randomized alloc/free fragmentation & $O(1)$ latency test.
  - VFS round-trip tests against synthetic **Redump XGD3 (`0x02080000`)**, **Redump XGD2 (`0x0FD90000`)**, **trimmed XISO (`0x00000000`)**, `.zar`, STFS, GOD, and host-path fixtures.
  - XEX2 loader tests parsing synthetic uncompressed, basic-block, and LZX-compressed XEX2 fixtures and validating `.pdata` & ordinal import resolution.
- **Live Phase-1 Milestone (`games/` & Optional `SystemUpdate/` Smoke Test):** Run `xmetal-cli --games-dir ./games --stage=vfs-xex --smoke` against the local Redump XGD3 disc image **`games/Halo 4 (France, Canada) (En,Ja,Fr,De,Es,It,Nl,Pt,No,Da,Fi,Zh,Ko,Pl,Ru) (Disc 1).iso`** (8,738,846,720 bytes) and optionally `xmetal-cli --system-update-dir ./SystemUpdate --stage=vfs-xex --smoke`:
  1. Auto-detect Redump XGD3 partition at offset **`0x02080000`** (`MICROSOFT*XBOX*MEDIA` verified at `0x02090000`) and enumerate the GDFX directory tree (`default.xex`, `.map` packs, multi-disc assets).
  2. Read, decrypt (AES-128-CBC), and LZX-decompress `default.xex` cleanly into guest RAM (`0x82000000+`), emitting JSON telemetry with Title ID, Media ID, entry point, `.pdata` function count, TLS template, and complete `xboxkrnl.exe`/`xam.xex` ordinal import inventory.
  3. Validate real retail **STFS/PIRS** package parsing (`su20076000_00000000`, `FFFE07DF00000001/02/06/08`) and broad **XEX2** decryption/LZX/DLL import-ordinal coverage (`dash.xex`, `AvatarEditor.xex`, `Xna_TitleLauncher.xex`, `dash.ClosedCaptionDll.xex`, `dash.*.xex`) from read-only `SystemUpdate/` (never modifying, reverse-engineering into source, or shipping any file from it), plus any additional titles dropped into `games/`.

#### Exit Criteria & Quantitative KPIs
- 100% pass rate on Memory, VFS (XGD3/XGD2/XISO/ZAR/STFS/GOD/Host), and XEX2 Catch2 suites with **> 85%** line coverage (`get_coverage_report`).
- Live `xmetal-cli --games-dir ./games --stage=vfs-xex` mounts Halo 4 Disc 1 (XGD3) and decompresses its `default.xex` in **< 1.5 s** with zero checksum/LZX/mapping errors.
- `FEAT_CRC32` hash throughput **> 8 GB/s** per core on Apple M6 (< 0.5 µs per 4 KiB sub-page).
- Zero host `SIGSEGV` faults triggered by normal guest RAM reads/writes across `0xA0000000`/`0xC0000000`/`0xE0000000`.
- Combined metadata footprint (`ShadowPageEntry[1,048,576]` + 128 KiB dirty table + `VirtualHeap`/`PhysicalHeap` bitmaps) **≤ 8 MiB** outside the 512 MiB physical backing.

---

### Phase 2: Xenon PPC64 Frontend, SSA HIR, and Tier-1 ARM64 Dynamic JIT

#### Goal
Implement the complete Xenon PPC64 + VMX128 frontend, fast sub-millisecond SSA HIR compiler, and Apple Silicon–native Tier-1 ARM64 JIT backend executing inside `MAP_JIT` with full NEON VMX128 lowering, big-endian `REV*` fusion, hardened 128-byte LL/SC reservations + `FEAT_LSE`, and exact `FPCR` FTZ/DN semantics.

#### Ordered Engineering Steps
1. **`xmetal-cpu-hir` (`include/xmetal/cpu/hir/`, `src/cpu/hir/`):**
   - Define typed SSA HIR (`Instr`, `Value`, `Block`, `HIRBuilder`, `opcodes.h`) covering integer (i8–i64), scalar float (f32/f64), `VEC128`, context load/store, guest memory load/store, endian swap, atomic LL/SC & CAS, barriers, and control flow.
   - Implement Xenia-proven fast compiler pass pipeline (`src/cpu/hir/passes/`):
     1. `ControlFlowAnalysisPass` & `ControlFlowSimplificationPass`
     2. `ContextPromotionPass` (promotes hot `PPCContext` slots into SSA values; honor `--store_all_context_values` debug CVar)
     3. `ConstantPropagationPass`, `SimplificationPass`, `ValueReductionPass`, `DeadCodeEliminationPass`
     4. Late **`MemorySequenceCombinationPass`** (fuses `ByteSwap` + `Load`/`Store` so A64 emits clean `LDR`/`STR` + `REV*`)
     5. `RegisterAllocationPass` (linear-scan tuned for ARM64's 31 GPRs and **32 NEON registers `v0`–`v31`**).
2. **`xmetal-cpu-ppc` (`include/xmetal/cpu/ppc/`, `src/cpu/ppc/`):**
   - Define **`struct alignas(128) PPCContext`** (128-byte Apple Silicon / Xenon cache-line aligned, eliminating cross-thread false sharing): `r[32]`, `f[32]`, `v[128]` (VMX128), `lr`, `ctr`, `cr0..cr7`, `xer`, `msr`, `fpscr`, `vscr`, and per-thread 128-byte reservation granule slot.
   - Implement 32-bit fixed-width PPC64 + VMX128 table-driven decoder (`ppc_decoder.cc`) and basic-block scanner (`ppc_frontend.cc`, utilizing XEX2 `.pdata` bounds + branch discovery).
   - Implement HIR emitters: `ppc_emit_alu.cc`, `ppc_emit_fpu.cc`, `ppc_emit_vmx128.cc` (all 128 vector registers, `vmaddfp`, `vperm`/`vpermwi`, 3D/4D dot products `vmsum3fp`/`vmsum4fp`, `vpkd3d128`/`vupkd3d128`, `vrfiz`/`vrefp`/`vrsqrtefp`), `ppc_emit_control.cc`, and `ppc_emit_memory.cc` (including `dcbz128`, `sync`/`lwsync`/`eieio`/`isync`, and `lwarx`/`ldarx`/`stwcx.`/`stdcx.`).
   - Implement `PPCFPSCR::InitHost()` (`ppc_fpscr.h`) configuring ARM64 `FPCR` rounding modes and flush-to-zero/default-NaN (`FZ`/`DN`) cleanly on every guest thread start and host-to-guest re-entry (ReXGlue lesson).
3. **`xmetal-cpu-a64` (`include/xmetal/cpu/a64/`, `src/cpu/a64/`):**
   - **Code Cache (`a64_code_cache.cc`):** Allocate 16 KiB-aligned `MAP_JIT` arena (≤ 128 MiB per block pool so direct `B`/`BL` linking needs no veneers). Verify `pthread_jit_write_protect_supported_np()`. Batch per-function emission inside `pthread_jit_write_protect_np(0)` → emit → `sys_icache_invalidate(start, len)` → `pthread_jit_write_protect_np(1)`. Place `BTI j`/`BTI c` at block entry points (0-cycle future-proofing).
   - **Register Pinning & Calling Thunks (`a64_emitter.cc`):** Pin callee-saved registers (`x19` = `PPCContext*`, `x20` = `virtual_membase`, `x21` = `physicalRAMBackingRW`, `x22` = 128 KiB dirty table `uint8_t[131072]`, `x23` = `indirection_table_base`); reserve `x16`/`x17` for thunk/veneer dispatch, branchless 64-bit `0xE0000000 +0x1000` address translation, and dirty-table indexing; **never read or write `x18`** (Apple Darwin platform register), and preserve `x29`/`x30`/`sp` frame chains at thunks so Instruments and `axiom_xcsym` unwind cleanly. Emit `HostToGuestThunk`, `GuestToHostThunk`, and lazy `ResolveFunctionThunk` wired to a flat guest-address indirection table (`bctr`/`bctrl` fast dispatch).
   - **Apple Silicon ISA Lowering (`a64_seq_*.cc`):**
     - **Big-Endian Memory & Strict Store-Before-Dirty Ordering:** Lower fused loads/stores to `LDR`/`STR` + `REV`/`REV32`/`REV16` (elide swaps for `lbz`/`stb`/`lwbrx`/`stwbrx`). Handle `0xE0000000` `+0x1000` via branchless 64-bit `lsr w16, w_ea, #29` / `cmp w16, #7` / `add x17, x_ea, #0x1000` / `csel x17, x17, x_ea, eq`. Emit the guest `str` **strictly BEFORE** marking dirty (`ubfx x16, x17, #12, #17` + `strb wzr, [x22, x16]`, polarity `0 = dirty`); elide both prefix and dirty postfix when HIR proves `ea < 0xA0000000` (`r1`/`r2`/`r13`/`0x82XXXXXX`), and guard unproven stores with `cmp w16, #5` / `b.lo .Lskip_dirty`.
     - **VMX128 via NEON (Zero SME2):** Use all 32 NEON registers (`v0`–`v31`), `FMLA` for `vmaddfp`, single-instruction 2-register **`TBL`** for `vperm`, `REV32`/`REV64` for vector swaps, `FCVTN`/`FCVTL` for `D3DCOLOR`/half-float packing, and scoped `FPCR` (using runtime-detected **`FEAT_AFP`** `FPCR.AH` via `sysctl hw.optional.arm.FEAT_AFP`, with clean scoped `FZ`/`DN` fallback on M3 `Apple9`) inside VMX helpers without clobbering scalar IEEE FPU state. **Never emit `SMSTART`/`SMSTOP`.**
     - **Verified Apple Silicon ISA Accelerators (M3–M6):** Lower saturating float-to-int (`fctiw`/`fctiwz`/`fctid`/`fctidz`) via **`FEAT_FRINTTS`** (`FRINT32Z`/`FRINT64Z`/`FRINT32X`/`FRINT64X` — never `FEAT_JSCVT`/`FJCVTZS`); lower `cntlzw`/`cntlzd`/`popcnt` via runtime-detected **`FEAT_CSSC`** (`sysctl hw.optional.arm.FEAT_CSSC`, with clean baseline ARM64 fallback on M3); lower `dcbz128` via **`DC ZVA`** (exact 128-byte cache-line match!).
     - **Relaxed Memory Ordering:** `sync` → `DMB ISH`, `lwsync` → `DMB ISH` (or `LDAR`/`STLR`), `eieio` → `DMB ISHST`/`DMB ISH`, `isync` → `ISB` (+ `DMB ISHLD` import barrier).
     - **Hardened 128-Byte LL/SC (`lwarx`/`ldarx`/`stwcx.`/`stdcx.`):** Implement per-thread 128-byte reservation-granule claim held across `stwcx.` store (Xenia Canary `28bc50d`) and guaranteed release on Mach/POSIX fault cleanup (Xenia Canary `11689d2`), plus pattern-matched **`FEAT_LSE` (`CASAL`/`LDADDAL`)** fast-paths for recognized short atomic RMW idioms.
   - **JIT Symbol Table & Exception Handler (`jit_symbol_table.cc`):** Maintain a lock-free interval map `[host_pc_start, host_pc_end) → (guest_ppc_addr, block_hash, xex_module)` dumped on crash and queryable via an `lldb-mcp` helper command; install Mach/POSIX exception handler for SMC write invalidation, MMIO traps, and PPC `tw`/`td` breakpoints.

#### Antigravity MCP / Skill Commands to Run
- `sosumi`: verify `pthread_jit_write_protect_np`, `sys_icache_invalidate` (`MacOSX27.2.sdk/usr/include/pthread/pthread.h` & `libkern/OSCacheControl.h`).
- `lldb-mcp`: `debugger_list` + `command` to step through emitted `MAP_JIT` ARM64 blocks, inspect `x19`–`x23`, `v0`–`v31`, `FPCR`, and verify JIT symbol lookup on synthetic traps.
- `axiom_xcprof_record` (`template: "Time Profiler"` & `"CPU Counters"`) on synthetic PPC/VMX128 JIT microbenchmarks (`Profile` config) → `axiom_xcprof_analyze` → save baseline `.trace` for CI gating via `axiom_xcprof_compare`.
- `axiom_xcsym_crash` on an intentional test crash to validate host symbolication + JIT PC sidecar dump.

#### Automated Tests & Bring-Up Milestone
- **Unit (`ctest` — `tests/unit/ppc/`):**
  - 500+ synthetic PPC64 + VMX128 instruction verification tests (ALU, carry/overflow `XER`/`CR0`, rotate/mask `rlwinm`/`rldicl`, FPU IEEE NaN/rounding + `FEAT_FRINTTS` clamping, VMX128 `vperm`/`vmaddfp`/`vpkd3d128`/FTZ denormals, `dcbz128`, endian swaps).
  - 6-thread LL/SC contention & ABA stress test (1M atomic increments/CAS loops across 6 concurrent threads + fault-during-`stwcx.` recovery test — zero deadlocks, zero lost updates).
  - Self-Modifying Code (SMC) test: write new PPC instructions to an already-compiled guest code page, verify 4 KiB invalidation and re-JIT execution.
- **Milestone:** Headless `xmetal-cli run-ppc` executes compiled multi-threaded PPC64 + VMX128 synthetic benchmarks (matrix skinning, SHA-256, lock-free queues) natively inside `MAP_JIT` on Apple M6, AND `xmetal-cli --games-dir ./games --stage=ppc-scan` statically decodes, lowers to HIR, and Tier-1 compiles 100% of `.pdata` functions across `games/Halo 4 ... (Disc 1).iso` (and any newly added titles in `games/`) with zero unimplemented PPC64/VMX128 opcode failures.

#### Exit Criteria & Quantitative KPIs
- **100% pass rate** on PPC64, VMX128, `FPSCR`/`FPCR`, 6-thread LL/SC, and SMC test suites.
- Average Tier-1 JIT compile latency **< 0.5 ms per function** (< 5 µs per basic block).
- 6-thread LL/SC stress test completes **10M operations in < 2.0 s** with zero livelocks or ABA failures.
- Zero `SMSTART`/`SMSTOP` instructions in emitted A64 code; zero W^X `EXC_BAD_ACCESS` faults under `com.apple.security.cs.allow-jit`.

---

### Phase 3: Kernel HLE (`xboxkrnl.exe`, `xam.xex`, `xbdm.xex`), Multi-Core Guest Threading & Headless Bring-Up

#### Goal
Implement the Xbox 360 NT-derived HLE operating system layer, 6-hardware-thread scheduling mapped 1:1 onto Apple M6's 2 Super + 4 Performance cores, guest `KPCR`/`KTHREAD`/`r13` TLS structures, APC/DPC/sync primitives, and boot real open-source Xbox 360 homebrew/test XEX2 binaries headlessly to main loop / text output.

#### Ordered Engineering Steps
1. **Kernel Core, Object Table & Guest Threading (`src/kernel/`):**
   - Implement `KernelState` (`kernel_state.cc`) and handle-based `ObjectTable` (`object_table.cc`) managing ref-counted `XObject` subclasses: `XMutant` (`KMUTANT` recursive mutex), `XEvent` (manual/auto `KEVENT`), `XSemaphore` (`KSEMAPHORE`), `XTimer` (`KTIMER`), `XFile`, `XModule`, `XThread`, `XHostThread`, and `XNotifyListener`.
   - Implement `XThread` (`xthread.cc`):
     - 1:1 host POSIX thread scheduled at `QOS_CLASS_USER_INTERACTIVE` (landing cleanly on M6's 6 Super/Performance cores) with guest-visible `KPCR` + `KTHREAD` + TLS block allocated in guest RAM and bound to PPC **`r13`**.
     - Call `ctx->fpscr.InitHost()` on thread creation and every host-to-guest callback re-entry (`XHostThread::Execute`).
     - Support guest fibers, alertable waits (`KeWaitForSingleObject` / `KeWaitForMultipleObjects`), `KeDelayExecutionThread`, `KeSetAffinityThread`, APC queues (`KeInsertQueueApc`), and DPC queues (`KeInsertQueueDpc` for timers, VBlank, audio/IO completions).
2. **`xboxkrnl.exe` HLE Ordinals (`src/kernel/xboxkrnl/`):**
   - **Memory:** `NtAllocateVirtualMemory`, `NtFreeVirtualMemory`, `MmAllocatePhysicalMemoryEx`, `MmFreePhysicalMemory`, `MmGetPhysicalAddress`, `MmQueryStatistics`, `NtAllocateEncryptedMemory`, and companion virtual-protect/query ordinals.
   - **Threading & Sync:** `ExCreateThread`, `KeWaitForSingleObject`/`MultipleObjects`, `KeDelayExecutionThread`, `KeSetAffinityThread`, `KeInsertQueueApc`, `KeInsertQueueDpc`, spinlocks, critical sections, and companion event/mutant/semaphore/timer ordinals.
   - **File I/O:** `NtCreateFile`, `NtReadFile`, `NtWriteFile`, and companion open/query/directory/close ordinals routed cleanly to `xmetal-vfs`.
   - **Video Bridge (strictly via `IGraphicsSystem`):** `VdInitializeEngines`, `VdInitializeRingBuffer`, `VdSwap`, `VdGetCurrentDisplayMode`, ring-buffer writeback, and VBlank interrupt callbacks.
   - **Audio Bridge (strictly via `IAudioSystem`):** `XAudioRegisterRenderDriverClient` and companion unregister/submit/speaker-config ordinals.
   - **System Config & Crypto:** `ExGetXConfigSetting`, `XeCrypt*` (SHA/AES/RC4/Random), and guest debug print routing into `os_log` (`kernel` category).
3. **`xam.xex` & `xbdm.xex` HLE (`src/kernel/xam/`, `src/kernel/xbdm/`):**
   - **`xam`:** `ProfileManager` (up to 4 local offline profiles, XUIDs, sign-in state, GPD settings, achievements), `ContentManager` (save-game mounting, DLC/TU/XBLA license enumeration, multi-disc content mounts), `XamInputGetState`/`XamInputSetState` (via `IInputSystem`), notification listeners, system UI message-box/keyboard dialog bridges (headless auto-dismiss or UI callback), and `XNet*` offline stubs. Core HLE `xboxkrnl`/`xam` remains **100% clean-room** and boots titles with zero proprietary firmware required, while supporting optional read-only mounting of user-supplied system assets (e.g., `XenonSCLatin.xtt` system font, `FFFE07DF*` avatar/UI PIRS/STFS packages, or opt-in `dash.xex` bring-up testing) without ever requiring or shipping them.
   - **`xbdm`:** Safe no-op/telemetry stubs for devkit-instrumented titles.
4. **Runtime Orchestrator & TOML Patcher (`xmetal-runtime`):**
   - Implement `Emulator` (`src/runtime/emulator.cc`) wiring `Memory`, `VFS`, `Processor`, `KernelState`, `NullGraphicsSystem`, `NullAudioSystem`, `NullInputSystem`, per-TitleID TOML profiles (`profiles/<TitleID>.toml`), and load-time TOML binary patches (`patches/*.patch.toml`).

#### Antigravity MCP / Skill Commands to Run
- `memorydetective`:
  - `logStream({process: "xmetal-cli", subsystem: "com.xmetal.emulator", level: "debug", durationSec: 30})` to inspect unimplemented kernel ordinals and `DbgPrint` output live during homebrew boot.
  - `captureMemgraph` (launched with `MallocStackLogging=1`) + `analyzeMemgraph` after repeated boot/shutdown cycles to verify `KernelState`/`ObjectTable` teardown leaks zero handles or threads.
- `lldb-mcp`: inspect guest `r13` (`KPCR`), thread stacks, and HLE ordinal dispatch traps.
- `axiom_get_agent("concurrency-auditor")` when reviewing lock-free DPC/APC and `ObjectTable` synchronization.

#### Automated Tests & Bring-Up Milestone
- **Unit (`ctest` — `tests/unit/kernel/`):**
  - `ObjectTable` handle lifecycle, `XMutant` recursion, `XEvent` auto/manual reset, `XSemaphore` count bounds, `XTimer` DPC firing, alertable-wait APC delivery, and multi-thread `KeWaitForMultipleObjects` tests.
  - `NtCreateFile`/`NtReadFile`/`NtWriteFile` round-trip tests through `VirtualFileSystem`.
  - `r13` `KPCR`/TLS read-write verification from JIT-compiled guest code across 6 concurrent threads.
- **Milestone:** `xmetal-cli run --gpu=null --audio=null <homebrew.xex>` boots open-source Xbox 360 homebrew / XDK console test executables to completion (exercising threads, VFS reads, and `VdInitializeRingBuffer` + `VdSwap` cadence), AND `xmetal-cli --games-dir ./games --stage=kernel-boot --gpu=null --audio=null` runs headless bring-up across Halo 4 Disc 1 (and all titles in `games/`) emitting a zero-crash ordinal-coverage & 6-thread initialization report.

#### Exit Criteria & Quantitative KPIs
- 100% pass rate on Kernel HLE & 6-thread sync Catch2 tests.
- Clean boot and clean shutdown (zero leaked threads/handles verified by `memorydetective` `analyzeAbandonedMemory`) across 10 consecutive boot/unload cycles of test XEX2 binaries.
- Guest `KeQueryPerformanceCounter` drift **< 0.1%** over 60 s against host wall clock.

---

### Phase 4: Xenos R500 Command Processor (PM4) & Metal 4.1 Core Bring-Up

#### Goal
Bring up the native **Metal 4.1** (`MTLLanguageVersion4_1`) GPU engine behind `IGraphicsSystem` with zero MoltenVK, zero SPIR-V, and zero `libmetalirconverter`: decode Xenos PM4 ring-buffer packets, wrap the permanently-RW 512 MiB guest physical RAM in a zero-copy `MTLBuffer`, translate Xenos VLIW UCODE directly through SSA IR into MSL 4.1, and render the first textured/shaded 2D & 3D draws via `MTL4CommandQueue`, `MTL4ArgumentTable`, `MTLTextureViewPool`, and async `MTL4Compiler`.

#### Ordered Engineering Steps
1. **Xenos Common & PM4 Command Processor (`xmetal-gpu-common` — `src/gpu/common/`):**
   - Implement `RegisterFile` (`registers.h`, `register_file.cc`) mirroring Xenos MMIO registers (float/bool/loop constants, vertex/texture fetch constants, viewport/scissor/raster/blend/depth/stencil/RB surface & resolve configs, shader bindings).
   - Implement `CommandProcessor` (`command_processor.cc`) running on a `QOS_CLASS_USER_INTERACTIVE` worker thread reading big-endian 32-bit words from `CP_RB_BASE`/`RPTR`/`WPTR`, traversing `PM4_INDIRECT_BUFFER`, and dispatching Type 0/2/3 packets (`PM4_ME_INIT`, `PM4_DRAW_INDX`, `PM4_DRAW_INDX_2`, `PM4_EVENT_WRITE`, `PM4_EVENT_WRITE_EXT`, `PM4_WAIT_REG_MEM`, `PM4_MEM_WRITE`, `PM4_SET_CONSTANT`, `PM4_REG_RMW`).
   - Synchronize GPU-to-CPU fences (`PM4_EVENT_WRITE_EXT`, `PM4_MEM_WRITE`, `VdSwap`) directly with `MTLSharedEvent` signaled by `MTL4CommandQueue`.
2. **Direct Xenos UCODE → SSA IR → MSL 4.1 Compiler (`xmetal-gpu-ucode` — `src/gpu/ucode/`):**
   - Implement Xenos VLIW microcode disassembler (`ucode_decoder.cc`): separate Control Flow (`kExec`, `kExecPred`, `kCondJmp`, `kCondCall`, `kLoopStart`, `kLoopEnd`, `kAlloc`), dual-issue Vector+Scalar ALU clauses (negate/abs/swizzle/saturate/predication), `vfetch` (full & mini), and `tfetch` (1D/2D/3D/Cube, explicit LOD/gradients, `getCompTexLOD`, swizzles).
   - Lift decoupled control flow into structured SSA Shader IR (`ucode_analyzer.cc`, `ucode_ir.cc`) performing dead-channel elimination, constant folding, and loop/if-else reconstruction.
   - Implement **Direct MSL 4.1 Emitter (`msl4_emitter.cc`)** targeting `MTLLanguageVersion4_1`:
     - Emit bindless argument-table bindings (`[[buffer(N)]]`, `[[texture(N)]]`, `[[sampler(N)]]`).
     - Lower pull-model `vfetch` to raw `guestRAMBuffer` (`device const uint32_t*`) reads with endian swap and format decode (upgraded in Phase 5 with Metal 4.1 `RGB8/16/32*` texture buffers).
     - Configure `MTLCompileOptions`: `languageVersion = MTLLanguageVersion4_1`, `mathMode = MTLMathModeSafe` (preserving Xbox 360 NaN / `0*Inf` idioms), `floatingPointConversionRoundingMode` (Metal 4.1 deterministic narrowing), `preserveInvariance = YES` (Z-prepass invariance).
3. **Metal 4.1 Core Engine (`xmetal-gpu-metal4` — `src/gpu/metal4/`):**
   - **Zero-Copy Guest RAM Bridge:** Wrap `Memory::physical_ram_backing_rw()` (dedicated permanently-RW 16 KiB-aligned 512 MiB mapping) in ONE `MTLBuffer` via `[device newBufferWithBytesNoCopy:ptr length:512ULL<<20 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked deallocator:nil]`.
   - **Metal 4 Submission Ring (`metal4_context.mm`):**
     - Create `MTL4CommandQueue` (`newMTL4CommandQueueWithDescriptor:error:`), triple-buffered `MTL4CommandAllocator` ring (`reset()` gated by `MTLSharedEvent` frame completion), and reusable `MTL4CommandBuffer`s.
     - Create persistent **`MTLResidencySet`** containing `guestRAMBuffer`, constant ring buffers, and texture heaps; attach it and `CAMetalLayer.residencySet` once to `MTL4CommandQueue` (`addResidencySet:`).
     - Create **`MTL4ArgumentTable`** (`maxBufferBindCount = 31`, `maxTextureBindCount = 128`, `maxSamplerStateBindCount = 16`) and **`MTLTextureViewPool`** (`MTLResourceViewPoolDescriptor`) to stamp lightweight `MTLResourceID` descriptors with zero per-draw Obj-C allocation churn.
   - **Explicit Barrier Tracker (`metal4_barrier_tracker.mm`):** Emit minimal consumer/producer/intra-pass barriers (`barrierAfterQueueStages:beforeStages:visibilityOptions:`, `barrierAfterStages:beforeQueueStages:visibilityOptions:`, `barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:`) using `MTL4VisibilityOptionNone`, `MTL4VisibilityOptionDevice`, and `MTL4VisibilityOptionResourceAlias`.
   - **Async `MTL4Compiler` & Unspecialized Flexible Pipelines (`pipeline_cache.mm`):**
     - Enable `device.shouldMaximizeConcurrentCompilation = YES`.
     - Compile translated MSL 4.1 libraries and **unspecialized render pipelines** (`MTL4BlendStateUnspecialized`, `MTLPixelFormatUnspecialized`, `MTL4LogicalToPhysicalColorAttachmentMappingStateInherited` + dynamic `setColorAttachmentMap:`) asynchronously on `QOS_CLASS_UTILITY` Efficiency cores, triggering background specialization (`newRenderPipelineStateBySpecializationWithDescriptor:pipeline:error:`) for hot PSOs.
   - **GPU Frame Capture Hook:** Wire `MTLCaptureManager` (`MTLCaptureDestination.gpuTraceDocument`) to CLI flag `--capture-frame=<N>` and a debug hotkey so any frame can be opened in Xcode 27.2's Metal Debugger.

#### Antigravity MCP / Skill Commands to Run
- `sosumi`: `searchAppleDocumentation` + `fetchAppleDocumentation` + `fetchAppleVideoTranscript` for Metal 4 (`MTL4CommandQueue`, `MTL4ArgumentTable`, `MTLTextureViewPool`, `MTL4Compiler`, `MTLResidencySet`) — cross-verified directly against `MacOSX27.2.sdk/System/Library/Frameworks/Metal.framework/Headers/MTL4*.h`.
- `axiom`: `axiom_search_skills("metal 4")` → sectioned `axiom_read_skill` on `axiom-graphics--metal-migration` and `axiom-graphics--metal-migration-ref`.
- `mobilebuildmcp`: `build_macos` (compiles Obj-C++23 `xmetal-gpu-metal4` + `XMetalShaders.metallib` host-side cleanly!) + `test_macos`.
- `memorydetective`: `recordTimeProfile` (`template: "Metal System Trace"`) → `inspectTrace` → `summarizeTrace` to confirm zero implicit-sync bubbles and clean triple-buffered `MTL4CommandAllocator` reuse.

#### Automated Tests & Bring-Up Milestone
- **Unit (`ctest` — `tests/unit/gpu/`):**
  - PM4 ring-buffer wrap-around, `PM4_INDIRECT_BUFFER` nesting, `PM4_SET_CONSTANT`, and `PM4_DRAW_INDX` parser tests.
  - UCODE → SSA IR → MSL 4.1 golden snapshot tests (ALU predication, loops, `vfetch`, `tfetch`, structured `if`/`else`).
- **Integration (`test_macos` — `tests/integration/Metal4CoreTests.swift`):**
  - Live Metal 4.1 test compiling generated MSL 4.1 via `MTL4Compiler`, binding zero-copy `guestRAMBuffer` via `MTL4ArgumentTable`, drawing indexed primitives directly via `MTLGPUAddress` into an offscreen target, and verifying pixel output + `MTLSharedEvent` CPU visibility.
- **Milestone:** Homebrew 3D demos (spinning triangle/cube, D3D9 XDK samples) execute through full Xenon PPC64 JIT → Kernel HLE → PM4 Ring Buffer → UCODE→MSL 4.1 → Metal 4.1 and display live rendered frames in a host window, AND `xmetal-cli --games-dir ./games --stage=shader-sweep` captures PM4/UCODE→MSL 4.1 translation coverage & `MTL4Compiler` stats across Halo 4 Disc 1 and all titles in `games/`.

#### Exit Criteria & Quantitative KPIs
- 100% pass rate on PM4, UCODE→MSL 4.1, and live `Metal4CoreTests` suites.
- Zero per-frame Obj-C allocations inside the steady-state draw submission loop (verified via `memorydetective` `analyzeAllocations`).
- Unspecialized render PSO cold compilation **< 8 ms** median on Apple M6; `MTL4ArgumentTable` + `MTLTextureViewPool` draw-call CPU overhead **< 1.5 µs/draw**.
- Zero Metal Validation Layer warnings or `MTL4VisibilityOptions` hazard errors on captured `.gputrace` frames.

---

### Phase 5: 10 MiB eDRAM Tier-A Native TBDR Engine, Texture Cache, `RGB*` `vfetch` & First Rendered 3D Games

#### Goal
Harness Apple Silicon's Tile-Based Deferred Rendering (TBDR) hardware for high-speed 10 MiB eDRAM emulation (Tier-A Native TBDR Fast Path), implement GPU compute texture untiling/deswizzling directly out of zero-copy guest RAM, upgrade `vfetch` with Metal 4.1's 3-component `RGB8/16/32*` texture buffers, and render the first commercial 3D Xbox 360 games cleanly.

#### Ordered Engineering Steps
1. **10 MiB eDRAM Tier-A Native TBDR Engine (`src/gpu/metal4/edram_manager.mm`, `shaders/edram/`):**
   - Model Xenos eDRAM tile space via `TileOwnership[2048]` (`2,048` tiles × `5,120` B = 10 MiB; `80×16` samples/tile at 32bpp: 1× = `80×16` px, 2× = `80×8` px, 4× = `40×8` px; 64bpp halves width) and wire the `EdramTier` (`kTierA_NativeTBDR`, `kTierB_BitExactROV`) & `SelectRenderPassEdramTier()` scaffolding from `docs/ARCHITECTURE.md` (running Tier-A now and logging tile/depth-alias escalation candidates for Phase 7 Tier-B ROV).
   - **On-Chip Memoryless Fast Path:** Allocate transient single-pass MSAA color/depth attachments with **`MTLStorageModeMemoryless`** (`MTLLoadActionClear` / `MTLStoreActionDontCare` or `MTLStoreActionMultisampleResolve`) keeping them entirely inside Apple Silicon's **32 KiB on-chip Tile Memory**! Use **`MTLStorageModePrivate` + `MTLTextureCompressionTypeLossless`** for cross-pass persistent eDRAM surfaces.
   - **Programmable Xenos MSAA Sample Positions:** Set exact Xenos 2×/4× MSAA coordinates via `MTL4RenderPassDescriptor/setSamplePositions:count:` (eliminating shadow acne and UE3 black-grid artifacts).
   - **Exotic Xenos Surface Formats:**
     - **FP10 / `7e3` (`k_2_10_10_10_FLOAT`):** Back with **`MTLPixelFormatRGBA16Float`** (exact superset of `[0.0, 31.875]` and 7-bit mantissa; never `RG11B10Float`), enforcing `[0, 31.875]` clamping, 7e3 quantization, and Xenos blend saturation via **Programmable Blending (`[[color(n)]]`)** in fragment shaders.
     - **`EDRAM_16_16_16_16_EXPAND` / `16_16` signed `[-32, 32]` & PWL Gamma:** Back with `RGBA16Float` / `RG16Float` with Programmable Blending PWL gamma curves.
     - **`D24S8` & `D24FS8` (`20e4` Reversed-Z Float Depth):** Back strictly with **`MTLPixelFormatDepth32Float_Stencil8`** (macOS 27 deprecates `Depth24Unorm_Stencil8`). Implement exact `20e4 ↔ FP32` conversion (`Float20e4To32` / `Float32To20e4`) during depth upload/resolve and use `MTLBlitOptionDepthFromDepthStencil` / `MTLBlitOptionStencilFromDepthStencil` inside unified `MTL4ComputeCommandEncoder`. Enable hardware depth bounds via `MTL4RenderCommandEncoder/setDepthTestMinBound:maxBound:`.
   - **Tile Shader eDRAM Resolve (`shaders/edram/edram_tile_resolve.metal`):** Implement **`MTL4TileRenderPipelineDescriptor`** dispatched via `dispatchThreadsPerTile:` inside the active render pass to read MSAA samples straight from on-chip Tile Memory, apply custom Xenos resolve filters / exponent bias / `7e3` or `20e4` packing / optional eDRAM clear, and write resolved tiled/linear surfaces directly into zero-copy `guestRAMBuffer`!
2. **GPU Compute Texture Cache & Deswizzling (`src/gpu/metal4/texture_cache.mm`, `shaders/texture/`):**
   - Execute texture untiling (`TiledOffset2DOuter`/`TiledOffset2DInner` 32×32 macro-tiles) and per-surface endian swaps (`kNone`, `k8in16`, `k8in32`, `k16in32`) inside the unified **`MTL4ComputeCommandEncoder`** reading straight from zero-copy `guestRAMBuffer` into `MTLStorageModePrivate` + `MTLTextureCompressionTypeLossless` textures.
   - Map `BC1`–`BC5` directly to Apple Silicon's native BC hardware (`DXT5A` → `BC4`, `DXN` → `BC5` + `MTLTextureSwizzleChannels`); decompress Xenos-exclusive **`CTX1`** and **`DXT3A`** in compute (`tex_decode_ctx1_dxt3a.metal`).
   - Bind textures via **`MTLTextureViewPool`** applying Metal 4.1's **`MTLTextureViewDescriptor.minLOD`** directly for Xenos `MIN_MIP_LEVEL` clamping (zero mip-chain copies!).
   - Invalidate cached textures using Phase 1's **128 KiB 4 KiB dirty byte table** (atomically exchanging `0 → 1` via `SWPALB` before hashing) + **`FEAT_CRC32`** hash check (zero `SIGSEGV` writewatch storms; expose `clear_memory_page_state` CVar for edge-case titles).
3. **Metal 4.1 `RGB*` Texture Buffers for Pull-Model `vfetch` (`src/gpu/ucode/msl4_emitter.cc`, `src/gpu/metal4/`):**
   - For packed 3-component Xenos vertex streams (`FMT_32_32_32_FLOAT`, `FMT_16_16_16_*`, `FMT_8_8_8_*`), stamp read-only `MTLTextureTypeTextureBuffer` views via `MTLTextureViewPool/setTextureViewFromBuffer:descriptor:offset:bytesPerRow:atIndex:` using Metal 4.1's **`MTLPixelFormatRGB8/16/32*`** formats (honoring read-only restriction: no `MTLTextureUsageShaderWrite`).
   - Emit `MTL4VisibilityOptionDevice` intra-pass/consumer barriers via `Metal4BarrierTracker` between compute texture untiling and vertex/fragment consumption.
4. **Basic Primitive Index Conversion (`src/gpu/common/primitive_processor.cc`):**
   - Implement fast CPU/compute index conversion for `kTriangleFan`, `kLineLoop`, and initial `kRectangleList` / `kQuadList` unrolling so 2D UI and 3D XBLA/commercial titles render immediately (upgraded to zero-overhead Object+Mesh shaders in Phase 7).

#### Antigravity MCP / Skill Commands to Run
- `sosumi`: verify `MTLTextureViewDescriptor.minLOD`, `MTLPixelFormatRGB32Float` buffer constraints, `MTL4TileRenderPipelineDescriptor`, and `setSamplePositions:count:` against `MacOSX27.2.sdk`.
- `mobilebuildmcp`: `build_macos` + `test_macos` running `EDRamGoldenTests.swift`.
- `memorydetective`: `recordTimeProfile` (`template: "Game Memory"` and `"Metal System Trace"`) → `analyzeMemoryFootprint` to verify `MTLStorageModeMemoryless` attachments consume **0 bytes** of resident RAM and lossless texture compression stays well inside the 16 GiB UMA budget.

#### Automated Tests & Bring-Up Milestone
- **Unit (`ctest`):** 80×16 eDRAM tile address math, `Float7e3To32` / `Float32To7e3` bit-exactness across all 1,024 values, `Float20e4To32` / `Float32To20e4` reversed-Z precision, 32×32 macro-tile offset tests.
- **Integration (`test_macos` — `tests/integration/EDRamGoldenTests.swift`):**
  - Offscreen Metal 4.1 golden-PNG SSIM tests for: `7e3` HDR blend + Tile Shader resolve, `D24FS8` reversed-Z depth test, 4× MSAA custom Xenos sample positions, `CTX1`/`DXT3A`/`BC5` compute untiling, and Metal 4.1 `RGB32Float` `vfetch` texture buffer.
- **Milestone:** First 2D/3D XBLA titles and early 3D commercial Xbox 360 titles boot to title screens and in-game 3D scenes with correct textures, lighting, and depth sorting at real-time frame rates, AND `xmetal-cli --games-dir ./games --stage=frame-capture` records baseline rendered PNGs + eDRAM Tier-A/escalation telemetry for Halo 4 Disc 1 (initial Blam! engine intro/menus) and all titles in `games/`.

#### Exit Criteria & Quantitative KPIs
- Offscreen `EDRamGoldenTests` achieve **SSIM ≥ 0.998** against reference bit-exact outputs (`7e3`, `20e4`, PWL, MSAA, `CTX1`/`DXT3A`).
- `MTLStorageModeMemoryless` transient eDRAM targets report **0 bytes** resident GPU footprint in `Game Memory` trace.
- Texture untile + `FEAT_CRC32` validation overhead **< 0.5 ms/frame** on steady-state 3D scenes.
- Zero 16 KiB false-sharing `SIGSEGV` faults during gameplay.

---

### Phase 6: Audio (C++23 AUHAL + XMA/XMA2), Input (`GameController` + macOS 27 Guide Button) & First Playable Commercial Titles

#### Goal
Deliver glitch-free, ultra-low-latency 48 kHz 5.1/stereo audio and native Xbox/DualSense controller input with macOS 27 Guide button capture and Game Mode—turning rendered 3D scenes into genuinely playable commercial Xbox 360 titles.

#### Ordered Engineering Steps
1. **100% C++23 Real-Time Audio Backend (`xmetal-apu` — `src/apu/`):**
   - **Strict Language Boundary:** Keep the entire AUHAL callback, SPSC ring buffer, `AudioWorkInterval`, and `vDSP` mixer **100% C++23** (zero Swift runtime calls, zero Obj-C messaging, zero heap allocations, zero mutexes — honoring `AudioWorkInterval.h`'s `__SWIFT_UNAVAILABLE_MSG` realtime-thread contract).
   - **CoreAudio AUHAL Driver (`auhal_driver.cc`):**
     - Instantiate `kAudioUnitSubType_HALOutput` (`AudioToolbox`), configure 48 kHz float32 output with 128–256 frame hardware buffers (`kAudioDevicePropertyBufferFrameSize` → **2.67–5.33 ms**, matching Xbox 360's 256-sample / 5.33 ms XAudio2 cadence).
     - Join the hardware output device's real-time audio workgroup (`os_workgroup_t` via `kAudioDevicePropertyIOThreadOSWorkgroup` / `kAudioOutputUnitProperty_OSWorkgroup`).
     - Drain a lock-free SPSC ring buffer (`apu_max_queued_frames` CVar cap) and perform **Accelerate `vDSP`** (`vDSP_vflt16`, `vDSP_vsmul`, `vDSP_vma`, `vDSP_desamp`) channel mixing, 5.1 → stereo downmix (`apu.force_stereo` CVar), and micro-resampling to absorb guest↔host clock drift smoothly without clicks.
   - **320-Context XMA/XMA2 Hardware Decoder (`xma_decoder.cc`, `xma_context.cc`):**
     - Hook MMIO registers at `0x7FEA0000` and model all **320 hardware XMA contexts** (64-byte guest RAM context blocks) using Xenia Canary's rewritten context state machine (`use_new_decoder` design): exact 2,048-byte packet traversal, 15-bit-length-prefixed 512-sample frame parsing across packet boundaries, bit-offset loop-start/loop-end, and subframe-skip rules.
     - Run the dedicated XMA decode worker thread inside **`AudioWorkIntervalCreate`** (`OS_CLOCK_MACH_ABSOLUTE_TIME`) so macOS meets audio deadlines under heavy JIT/GPU load.
     - Link minimal XMA/XMA2-only **`third_party/ffmpeg-xma`** (`libavcodec` XMA2 decoder only, stripping all unneeded codecs/muxers; pinned Git submodule packaged strictly as an **embedded `.dylib` under `Contents/Frameworks/`** — signed with the **same Team ID** as `X-Metal.app` via a local **Apple Development** cert during Phases 6–8 and **Developer ID Application + `--timestamp`** in Phase 9, LGPL-2.1 compliant and fully compatible with Hardened Runtime Library Validation, with ad-hoc `-` only as a local non-Hardened-Runtime `Debug` fallback when no Apple Development cert is configured; optionally accelerate IMDCT paths via `vDSP_fft_zrip`).
   - **XAudio2 Guest Driver Bridge (`xaudio_bridge.cc`):** Drive the guest's registered `XAudioRegisterRenderDriverClient` callback on the exact 5.33 ms cadence via DPC/dedicated host audio-pump thread.
2. **Native Input & macOS 27 Guide Button (`xmetal-hid` — `src/hid/`):**
   - Implement `GCInputDriver` (`gc_driver.mm`) over `GameController.framework`:
     - Enumerate up to 4 players across `GCXboxGamepad` (Xbox One S / Series X|S / Elite Series 2 paddles), `GCDualSenseGamepad`, DualShock 4, Switch Pro, and MFi controllers; maintain lock-free atomic snapshot read synchronously by `XamInputGetState` (ReXGlue `v0.12.0` synchronous poll lesson).
     - **Dual-Motor XInput Rumble (`GCDeviceHaptics`):** Instantiate two `CHHapticEngine`s per controller (`GCHapticsLocalityLeftHandle` low-freq heavy motor + `GCHapticsLocalityRightHandle` high-freq motor) driven via **`CHHapticDynamicParameter`** continuous intensity updates (zero pattern stop/restart stutter). Expose optional Impulse Trigger (`GCHapticsLocalityLeftTrigger`/`RightTrigger`) and DualSense adaptive-trigger (`GCDualSenseAdaptiveTrigger`) enhancements.
     - **macOS 27 Xbox Guide Button (`GCControllerHomeButtonSettingsManager`):** Set `controller.physicalInputProfile.buttons[GCInputButtonHome].preferredSystemGestureState = GCSystemGestureStateDisabled`; query `readControllerHomeButtonInAppActionWithError:` (`GCControllerHomeButtonSettingInAppActionDefer`/`Disabled`); expose bridge action calling `openControllerHomeButtonSettingsForActivity:GCControllerHomeButtonSettingsCustomizeInAppActionActivity error:` so users can grant in-app Guide capture in one click.
     - Implement low-latency keyboard-to-gamepad fallback (`keyboard_driver.mm`) and document the wired XUSB Xbox 360 controller caveat (optional out-of-scope secondary IOKit backend).
   - Verify `LSSupportsGameMode = YES` activates macOS Game Mode in full-screen gameplay.

#### Antigravity MCP / Skill Commands to Run
- `sosumi`: `fetchAppleDocumentation` for `AudioWorkIntervalCreate`, `GCControllerHomeButtonSettingsManager`, `GCDeviceHaptics`, and `LSSupportsGameMode` (cross-checked against `MacOSX27.2.sdk`).
- `axiom`: sectioned `axiom_read_skill` on `axiom-games--game-input`.
- `axiom_xcprof_record({attach: "X-Metal", template: "Audio System Trace", timeLimit: "30s"})` → `axiom_xcprof_analyze` to confirm zero CoreAudio IO deadline misses or priority inversions on the AUHAL render thread.
- `mobilebuildmcp`: `build_run_macos` + `test_macos`.

#### Automated Tests & Bring-Up Milestone
- **Unit (`ctest` — `tests/unit/apu/`, `tests/unit/hid/`):**
  - XMA2 bitstream tests covering 2,048-byte packet-straddling frames, bit-offset loops, multi-context (320 concurrent contexts) scheduling, and silence/reset recovery.
  - Lock-free SPSC ring-buffer + `vDSP` 5.1→stereo & micro-resampler accuracy tests (THD / SNR check, zero allocations verified with custom `operator new` trap).
  - XInput button/axis/deadzone/rumble mapping unit tests.
- **Milestone:** Playable end-to-end commercial XBLA & early 3D retail titles with synchronized 48 kHz XMA2 music/SFX, dual-motor Bluetooth Xbox/DualSense rumble, and macOS 27 Guide button pausing/resuming emulation, AND `xmetal-cli --games-dir ./games --stage=audio-soak` validates multi-context XMA2 streaming stability (zero muted contexts, zero ring underruns) across Halo 4 Disc 1 and all titles in `games/`.

#### Exit Criteria & Quantitative KPIs
- **Zero CoreAudio render-thread dropouts / deadline misses** over a 5-minute gameplay stress capture in `Audio System Trace`.
- Audio end-to-end output buffer latency **≤ 10.67 ms** (hardware buffer 5.33 ms + 1 queued frame).
- Zero Swift/Obj-C frames and **zero heap allocations** inside the AUHAL IOProc callback.
- Controller input poll-to-guest latency **< 4 ms** under macOS Game Mode (`LSSupportsGameMode = YES`).

---

### Phase 7: GPU Accuracy & Completeness — Tier-B Bit-Exact ROV eDRAM, Object+Mesh Shaders, `memexport` & AAA Compatibility

#### Goal
Close the accuracy gap needed for flagship late-generation AAA Xbox 360 titles (*Halo 3*, *Gears of War*, *Mass Effect*, *Red Dead Redemption*, *Forza Motorsport 3/4*, *PGR4*, *Viva Piñata*, *Banjo-Kazooie: Nuts & Bolts*): build the Tier-B Bit-Exact Raster Order Group eDRAM engine, replace all geometry-shader/legacy-tessellation needs with Metal 4 Object+Mesh shaders, and complete zero-copy UMA `memexport`.

#### Ordered Engineering Steps
1. **Tier-B Bit-Exact ROV eDRAM Fallback (`src/gpu/metal4/edram_rov.mm`, `shaders/edram/edram_rov_om.metal`):**
   - Allocate a single **10 MiB raw eDRAM buffer** (2,048 tiles × 5,120 B) representing exact Xenos eDRAM memory.
   - Implement Apple Silicon **Imageblock + Programmable Blending + Raster Order Group (`[[raster_order_group(n)]]`)** software Output-Merger kernels executing in on-chip tile memory before flushing to the 10 MiB eDRAM buffer:
     - Exact 80×16 sample tile addressing (1× / 2× / 4× MSAA, 32bpp & 64bpp).
     - Exact **depth/stencil sample column swap (columns 0–39 ↔ 40–79)** so games reinterpreting depth tiles as `8_8_8_8` color (and vice versa) get bit-identical pixels.
     - Bit-exact `7e3` FP10 HDR, `20e4` floating-point reversed-Z depth/stencil testing, PWL gamma curves, and per-MRT write masks/blending.
   - Implement **automatic Tier-A ↔ Tier-B escalation & de-escalation** via `SelectRenderPassEdramTier()` + `TileOwnership[2048]` (plus per-TitleID TOML override `gpu.edram_mode = "auto"|"tier_a"|"tier_b"`): run Tier-A Native TBDR (`kTierA_NativeTBDR`) by default, promote passes exhibiting overlapping MRT tile ranges, color↔depth aliasing (depth column swap), live tile format/BPP/MSAA reinterpretation, exact `20e4` equality, or cross-strip predicated partial clears to Tier-B ROV (`kTierB_BitExactROV`) with explicit `MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias` barriers via `Metal4BarrierTracker`, and reset tile flags on full/resolve clears to de-escalate back to Tier-A cleanly.
2. **Metal 4 Object + Mesh Shaders for Xenos Primitives & Hardware Tessellation (`src/gpu/metal4/mesh_pipeline.mm`, `shaders/primitives/`):**
   - **Zero Geometry Shaders & Zero Legacy `drawPatches:`** (removed in Metal 4):
   - Build **`MTL4MeshRenderPipelineDescriptor`** pipelines dispatched via `drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:`:
     - **`kRectangleList` & `kQuadList` (`prim_rect_quad_mesh.metal`):** Object/Mesh stage pulls 3 (rect) or 4 (quad) vertices via `vfetch` from `guestRAMBuffer`, synthesizes the 4th parallelogram vertex for `kRectangleList`, and emits 2 triangles directly to the rasterizer (fixing UE3/AAA UI, bloom, and shadow passes cleanly).
     - **`kPointList` (`prim_point_sprite_mesh.metal`):** Expands sized point sprites with screen-space UVs directly in the Mesh stage.
     - **Xenos Hardware Tessellation (`tess_patch_mesh.metal` + `ucode/msl4_emitter.cc`):** Object shader computes Xenos continuous, discrete, or adaptive tessellation factors for line/triangle/quad patches and passes patch descriptors via `[[payload]]` (`payloadMemoryLength`); Mesh shader evaluates the translated Xenos domain/vertex shader and emits tessellated primitives directly (or dispatches a unified `MTL4ComputeCommandEncoder` kernel when tessellation + `memexport` disables rasterization).
3. **Zero-Copy UMA `memexport` (`src/gpu/ucode/msl4_emitter.cc`, `src/gpu/metal4/`):**
   - Lower Xenos `alloc export` (`eA`, `eM0`–`eM4`) in vertex and pixel shaders to direct endian-swapped scatter-writes via `device uint32_t*` into zero-copy `guestRAMBuffer` (bound through `MTL4ArgumentTable`).
   - Emit explicit `barrierAfterStages:MTLStageVertex|MTLStageFragment beforeQueueStages:... visibilityOptions:MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias` via `Metal4BarrierTracker` so subsequent draws/computes observe coherent skinning/particle/cloth outputs, and signal `MTLSharedEvent` when the Xenon PPC64 CPU consumes `memexport` outputs—zero PCIe staging readbacks!
4. **AAA Compatibility Quirk Database (`profiles/`, `patches/`):**
   - Author declarative per-TitleID TOML profiles (`profiles/<TitleID>.toml`) and binary patches (`patches/*.patch.toml`) exposing CVars (`gpu.edram_mode`, `gpu.readback_mode`, `memory.protect_zero`, `memory.scribble_heap`, `apu.force_stereo`) and multi-disc swap pairings while keeping core emulator code 100% title-agnostic.

#### Antigravity MCP / Skill Commands to Run
- `sosumi`: verify `MTL4MeshRenderPipelineDescriptor`, `drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:`, and `[[raster_order_group(n)]]` limits in `MacOSX27.2.sdk`.
- `mobilebuildmcp`: `build_macos` + `test_macos` running expanded `EDRamGoldenTests.swift` (comparing Tier-B ROV outputs pixel-for-pixel against reference golden images).
- `memorydetective`: `recordTimeProfile` (`template: "Metal System Trace"` & `"Game Performance"`) → `analyzeAnimationHitches` to measure Tier-B ROV tile-memory cost vs. Tier-A TBDR and confirm zero pipeline stalls.
- Xcode Metal Debugger (`.gputrace` via `--capture-frame`): inspect Object→Mesh payload memory, Raster Order Group tile execution, and `memexport` buffer writes directly.

#### Automated Tests & Bring-Up Milestone
- **Integration (`test_macos` — `tests/integration/EDRamGoldenTests.swift`):**
  - Tier-B ROV depth-as-color column-swap (0–39 ↔ 40–79) bit-exactness test (100% exact bit match).
  - `MTL4MeshRenderPipelineDescriptor` golden-image tests for `kRectangleList`, `kQuadList`, sized `kPointList`, and adaptive triangle/quad patch tessellation.
  - Zero-copy `memexport` round-trip test: GPU vertex shader scatter-writes transformed skinning matrices into `guestRAMBuffer`, `MTLSharedEvent` signals CPU, CPU reads exact big-endian bytes without any copy/blit.
- **Milestone:** Flagship AAA Xbox 360 titles exhibiting eDRAM aliasing, tessellation, `kRectangleList` post-processing, and `memexport` skinning—anchored live by **`games/Halo 4 ... (Disc 1).iso`** (Blam! engine: 6-thread VMX128 jobs, `7e3` HDR eDRAM resolves, depth aliasing → Tier-B ROV escalation, `memexport`, multi-disc swap) plus any additional titles dropped into `games/` (*Halo 3*, *Gears of War*, *Forza Motorsport 3/4*, *Red Dead Redemption*, *Viva Piñata*)—render cleanly without missing UI, shadow-grid artifacts, or exploding skinned meshes.

#### Exit Criteria & Quantitative KPIs
- Tier-B ROV golden tests achieve **100% bit-exactness** on `7e3`, `20e4`, PWL, and depth column-swap reinterpretation.
- Tier-B ROV frame time overhead on Apple M6 stays within **≤ 1.35×** of Tier-A TBDR (leveraging on-chip Apple Silicon tile memory rather than discrete-VRAM ROV stalls).
- Zero Metal Validation Layer alias/visibility errors across `memexport` and Tier-A↔Tier-B transitions.
- ≥ 5 distinct AAA engine families (Unreal Engine 3, Blam!, RAGE, ForzaTech, Rare tessellation) pass automated 60-second rendered frame-stability smoke runs.

---

### Phase 8: Apple Silicon Performance Turbo — Tier-2 AOT Cache, `MTL4Archive`, MetalFX 4.1, 120 Hz ProMotion VRR & EDR/HDR

#### Goal
Unlock Apple Silicon's full performance ceiling and flagship visual fidelity: eliminate cold-start/in-game CPU and shader stutters via a ReXGlue-inspired Tier-2 persistent AOT cache (AMFI/Hardened Runtime compliant) and `MTL4Archive` shader caching, scale 720p/sub-720p classics to 4K/5K Retina with MetalFX 4.1 (`MTL4FX*`), pace smoothly on 120 Hz ProMotion VRR via `CAMetalDisplayLink`, and preserve native HDR lighting on XDR displays via EDR.

#### Ordered Engineering Steps
1. **Tier-2 Background Persistent AOT Cache (`xmetal-cpu-aot` — `src/cpu/aot/`):**
   - **Runtime-Verified CFG Profiler (`cfg_profiler.cc`):** While Tier-1 JIT executes, record observed indirect `bctr`/`blr` targets, switch-table bounds, and hot-function invocation counts alongside XEX2 `.pdata` metadata—automatically solving ReXGlue's manual TOML jump-table limitation.
   - **Optimizing Background Compiler (`aot_compiler.cc`):** Run on `QOS_CLASS_UTILITY` Efficiency cores (zero contention with 6 guest threads on Super/Performance cores). Apply multi-pass HIR optimizations—cross-block register allocation, dead `cr0`–`cr7` flag elimination, aggressive constant folding, and optimal NEON VMX128 lowering—emitting relocatable ARM64 blocks into a content-addressed, zstd-compressed on-disk cache (`~/Library/Caches/com.xmetal.emulator/aot/<xex_sha256>_v<abi>_<cpu_mask>.xmaot`).
   - **AMFI / Hardened Runtime Compliant Warm-Boot Loader (`aot_loader.cc`):**
     - Strictly under `com.apple.security.cs.allow-jit` + Library Validation (never `mmap(PROT_EXEC)` on unsigned cache files, never `dlopen` unsigned `.dylib`).
     - On warm boot: allocate `MAP_JIT` arena once → verify SHA-256 integrity → toggle `pthread_jit_write_protect_np(0)` **once** → copy & relocate cached ARM64 code blocks into `MAP_JIT` → `sys_icache_invalidate()` → flip `pthread_jit_write_protect_np(1)` **permanently** for the AOT arena → atomically populate indirection table. Result: **zero cold-JIT compile latency and zero gameplay W^X toggles**.
     - **SMC Safety:** Maintain 4 KiB `ShadowPageEntry` & 128 KiB byte-per-page dirty-table checks on cached guest code pages; any guest write invalidates only affected functions in the indirection table back to Tier-1 JIT.
2. **Persistent Metal 4 Shader Cache (`src/gpu/metal4/pipeline_cache.mm`):**
   - Attach **`MTL4PipelineDataSetSerializer`** (`MTL4PipelineDataSetSerializerConfigurationCaptureBinaries`) to `MTL4CompilerDescriptor.pipelineDataSetSerializer`.
   - Flush harvested per-TitleID binary archives asynchronously on Efficiency cores via `serializeAsArchiveAndFlushToURL:error:` to `~/Library/Caches/com.xmetal.emulator/shaders/<title_id>_<gpu_family>.mtl4archive`.
   - On subsequent launches, load the archive as `MTL4Archive` and pass it via `MTL4CompilerTaskOptions.lookupArchives`, pairing with unspecialized→specialized background PSO warming to eliminate shader compilation stutters.
3. **MetalFX 4.1 Upscaling & Frame Interpolation (`src/gpu/metal4/metalfx_presenter.mm`):**
   - Construct all `MTL4FX*` scalers using X-Metal's `MTL4Compiler` and encode inline into `MTL4CommandBuffer` via `encodeToCommandBuffer:`:
     - **`MTL4FXSpatialScaler` (Default — 100% Compatibility):** Upscales any 720p / sub-720p (*Halo 3* / *GTA IV* 1152×640) Xbox 360 framebuffer cleanly to 4K/5K Retina with zero motion-vector dependencies.
     - **`MTL4FXTemporalScaler` (Opt-In):** Configure Metal 4.1 subrectangle offsets (`colorContentOffsetX/Y`, `depthContentOffsetX/Y`, `motionContentOffsetX/Y`, `reactiveMaskContentOffsetX/Y`, `outputOffsetX/Y`), `outputResolutionMotionVectorsEnabled`, `jitteredMotionVectorsEnabled`, and `reactiveMaskTextureUsage` for dynamic-resolution titles without crop blits.
     - **`MTL4FXFrameInterpolator` (Opt-In 30 → 60/120 Hz):** Configure Metal 4.1 `requiresPrevColorTexture = NO`, `worldToViewMatrix`/`viewToClipMatrix` (camera-only motion from depth), `distortionTexture`, `uiTexture`, and subrectangle offsets. Clearly surface UI caveat regarding HUD/fast-object warping when per-object motion vectors are unavailable.
     - *(Optional M5/M6 Research Hook, gated at runtime via `supportsFamily(.apple10)`):* Prototype GPU-inline FP8/FP4 (`MTLTensorDataTypeMetalFloat8E4M3`/`MetalFloat4E2M1` + UE8M0 `MTLTensorPlaneTypeScales`) optical-flow motion estimation via `MTL4MachineLearningCommandEncoder` strictly off the default critical path.
4. **120 Hz ProMotion VRR & Native EDR/HDR Output (`src/gpu/metal4/display_link.mm`, `shaders/presentation/`):**
   - Drive presentation exclusively via **`CAMetalDisplayLink`** (`initWithMetalLayer:`, `preferredFrameRateRange`, `preferredFrameLatency`) synchronizing `VdSwap` VBlank callbacks to `targetTimestamp` / `targetPresentationTimestamp`.
   - Execute verified Metal 4 presentation order: `queue.waitForDrawable(drawable)` → `queue.commit([cmdBuf], count: 1, options: opts)` → `queue.signalDrawable(drawable)` → `drawable.present(atTime: update.targetPresentationTimestamp)`.
   - **Native EDR / HDR Mode:** Configure `CAMetalLayer.wantsExtendedDynamicRangeContent = YES`, `pixelFormat = MTLPixelFormatRGBA16Float` (or `MTLPixelFormatBGR10_XR`), `colorspace = CGColorSpace.extendedLinearDisplayP3`, and `CAEDRMetadata` to pass linear `7e3`/`RGBA16Float` HDR highlights directly to MacBook Pro XDR / Studio Display XDR panels.

#### Antigravity MCP / Skill Commands to Run
- `sosumi`: verify `MTL4PipelineDataSetSerializer`, `MTL4Archive`, `MTL4FXTemporalScaler` / `MTL4FXFrameInterpolator` macOS 27 properties, `CAMetalDisplayLink`, and `CAEDRMetadata` against `MacOSX27.2.sdk`.
- `axiom`: sectioned `axiom_read_skill` on `axiom-graphics--display-performance`, `axiom-graphics--hdr-color-ref`, and `axiom-graphics--resizable-rendering`.
- `axiom_xcprof_record` (`Time Profiler` + `Processor Trace` on `Profile` config) → **`axiom_xcprof_compare({baseline: "phase7_jit.trace", current: "phase8_aot.trace", failOnRegression: true, thresholdPct: 3.0})`** to quantify Tier-2 AOT CPU speedup.
- `memorydetective`: `recordTimeProfile` (`template: "Animation Hitches"` & `"Game Performance"`) → `analyzeAnimationHitches` + `compareTracesByPattern({before, after, category: "animation-hitches"})` to verify stutter elimination.

#### Automated Tests & Bring-Up Milestone
- **Unit (`ctest`):** Tier-2 AOT cache serialize → integrity verify → `MAP_JIT` warm-boot relocate → execute → SMC invalidate-single-function test; `MTL4Archive` round-trip serialization test.
- **Integration (`test_macos` — `tests/integration/MetalFXTests.swift`):** Live `MTL4FXSpatialScaler`, `MTL4FXTemporalScaler` (with subrectangle offsets), and `MTL4FXFrameInterpolator` (`requiresPrevColorTexture = NO`) encode-and-verify tests on Apple M6.
- **Milestone:** Warm boot of **Halo 4 Disc 1** (and every cached AAA title in `games/`) achieves zero shader-compile/JIT hitches across a 5-minute `xmetal-cli --games-dir ./games --stage=full-soak` run despite Halo 4's high shader permutation density, rendering upscaled to 4K Retina via MetalFX 4.1 at locked 60/120 Hz ProMotion VRR with native EDR highlights from `7e3` HDR lighting on XDR hardware.

#### Exit Criteria & Quantitative KPIs
- Tier-2 AOT cache delivers **≥ 25% reduction** in guest CPU time vs. Tier-1 JIT on compute-heavy benchmarks (verified via `axiom_xcprof_compare`).
- Warm-boot AOT + `MTL4Archive` load completes in **< 500 ms** with **0 gameplay `pthread_jit_write_protect_np` toggles** on cached code.
- **0 animation hitches > 100 ms** (`analyzeAnimationHitches`) and **0 hangs > 250 ms** (`analyzeHangs`) over a 5-minute warm-cache run.
- `MTL4FXSpatialScaler` 720p → 4K GPU pass completes in **< 1.2 ms** on Apple M6.

---

### Phase 9: Native macOS 27 Liquid Glass App (`XMetalApp`), Full Profiling & Leak Audit, Automated GUI Testing, Signing & Developer ID Notarization

#### Goal
Craft the polished native Swift 6.4.2 + macOS 27 Liquid Glass application shell, harden concurrency/accessibility/memory hygiene to zero-leak production standards, automate native macOS GUI QA with `cua-driver`, and ship a Hardened Runtime–signed, Apple-notarized, Gatekeeper-verified Developer ID release.

#### Ordered Engineering Steps
1. **Design System & Liquid Glass Architecture (`docs/PRODUCT.md`, `docs/DESIGN.md`, `app/`):**
   - Establish `impeccable` product intent (`PRODUCT.md`) and design system (`DESIGN.md`) using strict surface mode separation:
     - **`Operate` Mode** (Game Library, Per-Game Settings, Controller Mapper, Performance Inspector, Memory/Shader Debugger): native macOS 27 hierarchy, tabular numerals (`monospacedDigit()`) for FPS/frametime/guest hex addresses, crisp contrast ≥ 4.5:1, zero decorative glass bloat, complete empty/loading/error/disabled states.
     - **`Experience` Mode** (Emulation Viewport): edge-to-edge Metal 4.1 framebuffer with zero distracting chrome.
   - Build SwiftUI + AppKit macOS 27 Liquid Glass views (`app/Views/`):
     - **Library (`Library/`):** `NavigationSplitView` with `.background` extension under sidebar and `.scrollExtensionMode(.underSidebar)`, cover art grid, Title ID metadata, per-game TOML quick overrides, and `@concurrent` background library scanner + cover artwork cache (keeping `@MainActor` default actor isolation responsive).
     - **Viewport & Overlay (`Viewport/`, `Overlay/`):** Embed `CAMetalLayer` inside an `NSViewRepresentable` host; render the summonable Xbox Guide / Quick Pause / Performance HUD overlay using **`NSGlassEffectView`** inside **`NSGlassEffectContainerView`** (and SwiftUI `GlassEffectContainer(spacing:)` + `@Namespace` + `.glassEffectID(_:in:)` / `.glassEffectUnion(id:namespace:)` + `.buttonStyle(.glass)` / `.buttonStyle(.glassProminent)`). **Enforce Apple's Liquid Glass GPU rule:** completely **hide and unmount** all Liquid Glass overlay views during active gameplay so WindowServer backdrop blurs never compete with `MTL4CommandQueue`.
     - **Input & Settings (`Settings/`):** Full controller mapping UI showing live `GCControllerHomeButtonSettingsManager` Guide-button status with a one-click `"Open Controller Settings"` button calling `openControllerHomeButtonSettingsForActivity:GCControllerHomeButtonSettingsCustomizeInAppActionActivity error:`, MetalFX 4.1 / EDR toggles, eDRAM Tier-A/Tier-B selector, and per-TitleID TOML editor.
     - **Swift 6.4.2 ↔ C++23 Interop (`Services/EmulatorSession.swift`, `Models/`):** Wrap `XMetalBridge` engine lifecycle in a Swift `~Copyable` RAII handle, stream live frame/CPU/GPU telemetry via zero-copy `Span`/`RawSpan` ↔ `std::span`, store 4-player controller slots and 120-frame timing rings in heap-free `InlineArray`, and wire C++→Swift notifications via `@c` (SE-0495).
     - **Strict `swift-mlx` Guardrail:** Keep `swift-mlx` completely absent from `XMetalApp`'s emulation runtime (if an optional offline HD texture-pack tool is ever added later, isolate it in an actor capped by `WiredMemoryTicket.withWiredLimit`).
2. **Comprehensive Memory, Leak, Crash & Performance Audit (`Profile` Build):**
   - Run 5 consecutive load-game → play → pause/HUD → unload-game cycles under `MallocStackLogging=1`, capturing before/after `.memgraph` snapshots via `memorydetective` (`captureMemgraph`, `analyzeMemgraph`, `findCycles`, `classifyCycle`, `analyzeAbandonedMemory`, `verifyFix`). Verify zero retain cycles across Swift closures, `CAMetalDisplayLink`, `GCController` observers, and C++23 `XMetalBridge` teardown.
   - Run `App Launch`, `Time Profiler`, `Metal System Trace`, `Animation Hitches`, `Power Profiler`, and `Audio System Trace` audits; verify total RSS on 16 GiB Mac stays comfortably bounded (≤ 3.5 GiB under AAA load including 512 MiB guest RAM + texture/shader caches).
   - Verify end-to-end crash symbolication pipeline (`axiom_xcsym_verify` + `axiom_xcsym_crash` against archived `.dSYM`s + JIT PC sidecar table).
3. **Automated Native macOS GUI & Visual Regression Suite (`tests/ui/`):**
   - Implement background-safe `cua-driver` QA suite running on an isolated `agent_display` (`1440×900`, 1:1 non-Retina):
     - Launch `com.xmetal.emulator` via `launch_app` (never `open -a`), verify Library empty/populated states via narrow `get_window_state(query: ...)` + `element_token`, drive Settings / Per-Game Config / Menu Bar (`invoke_menu(["Emulation", "Reset"])`), launch test XEX into Experience mode, verify Liquid Glass HUD mounts on Pause and unmounts on Resume via `verify_state`, and capture ScreenCaptureKit evidence via `start_recording`/`stop_recording`.
4. **Hardened Runtime Signing, Developer ID Export & Apple Notarization (`packaging/` — Signed & Notarized DMG):**
   - Create `packaging/ExportOptions.developer-id.plist` (`method = developer-id`, `signingStyle = automatic`, `teamID = <TEAM_ID>`).
   - Sign embedded LGPL-2.1 `.dylib`s (`libmspack`, `ffmpeg-xma` under `Contents/Frameworks/`) with Developer ID + `--timestamp`; preserve Hardened Runtime (`flags=...(runtime)`), `com.apple.security.cs.allow-jit = true`, and Library Validation.
   - Execute the verified Phase 9 DMG release pipeline (with **explicit user confirmation** and **isolated unsandboxed calls** only for Keychain/Notary commands):
     1. Preflight: `asc auth status`, `asc doctor`, `asc xcode doctor --output json`, `security find-identity -v -p codesigning | grep "Developer ID Application"`, and verify zero files from `games/` or `SystemUpdate/` (`*.iso`, `*.xex`, `*.lex`, `*.xzp`, `*.xtt`, `*.zar`, `FFFE07DF*`) exist anywhere inside the archive or `X-Metal.app` bundle.
     2. Archive: `asc xcode archive --project X-Metal.xcodeproj --scheme XMetalApp --configuration Release --clean --archive-path .asc/artifacts/X-Metal.xcarchive --xcodebuild-flag=-destination --xcodebuild-flag=generic/platform=macOS --output json`.
     3. Export (**must use `xcodebuild -exportArchive`**, not `asc xcode export` which lacks `developer-id`): `xcodebuild -exportArchive -archivePath .asc/artifacts/X-Metal.xcarchive -exportPath .asc/artifacts/export -exportOptionsPlist packaging/ExportOptions.developer-id.plist` (or wrap in `asc signing run` on CI).
     4. Verify signature & entitlements: `codesign -dvvv` (confirm `Developer ID Application`, `Timestamp`, `flags=...(runtime)` on `X-Metal.app` and embedded `Contents/Frameworks/*.dylib`) and `codesign -d --entitlements :-` (confirm `com.apple.security.cs.allow-jit = true`).
     5. **Build, Sign, Notarize & Staple Canonical Release DMG (honoring Apple's CDHash rule):** `hdiutil create -volname "X-Metal" -srcfolder .asc/artifacts/export/X-Metal.app -ov -format UDZO .asc/artifacts/X-Metal.dmg` → `codesign --force --timestamp --sign "Developer ID Application: ..." .asc/artifacts/X-Metal.dmg` → `asc notarization submit --file .asc/artifacts/X-Metal.dmg --wait --output json` → `asc notarization staple --file .asc/artifacts/X-Metal.dmg --confirm` → `asc notarization validate --file .asc/artifacts/X-Metal.dmg` → `spctl -a -vvv -t open --context context:primary-signature .asc/artifacts/X-Metal.dmg`. *(If an optional Sparkle `.zip` updater is ever added later, staple `.app` directly before repackaging the distributable `.zip` — never staple a `.zip`.)*

#### Antigravity MCP / Skill Commands to Run
- `impeccable`: `impeccable context`, read `craft-floor.md` before every UI edit, `/impeccable init`, `/impeccable shape`, `/impeccable audit`, `/impeccable harden`, `/impeccable polish`.
- `axiom`:
  - `axiom_search_skills("Liquid Glass", source: "apple")` → read `SwiftUI-Implementing-Liquid-Glass-Design.md` & `AppKit-Implementing-Liquid-Glass-Design.md`.
  - Sectioned `axiom_read_skill`: `axiom-design--liquid-glass`, `axiom-macos--windows`, `axiom-macos--menus-and-commands`, `axiom-macos--settings`, `axiom-macos--direct-distribution`, `axiom-security--code-signing`.
  - Run audit agents via `axiom_get_agent`: `liquid-glass-auditor`, `swiftui-performance-analyzer`, `accessibility-auditor`, `concurrency-auditor`, `memory-auditor`, `security-privacy-scanner`.
- `sosumi`: `fetchAppleDocumentation("/design/human-interface-guidelines/...")` for macOS windowing, Liquid Glass materials, and menu-bar HIG compliance.
- `cua-driver`: `health_report`, `check_permissions({prompt: false})`, `agent_display`, `launch_app`, `get_window_state`, `run_steps`, `invoke_menu`, `verify_state`, `start_recording`/`stop_recording`.
- `memorydetective`: `captureMemgraph`, `analyzeMemgraph`, `findCycles`, `analyzeAbandonedMemory`, `verifyFix`, `detectLeaksInXCTest({scheme: "XMetalApp", destination: "platform=macOS", processName: "X-Metal"})`, `analyzeAppLaunch`, `analyzeEnergyImpact`, `cleanupTraces({dryRun: true})`.
- `mobilebuildmcp`: `build_macos`, `test_macos`, `get_coverage_report`.
- `asc`: `asc auth status`, `asc doctor`, `asc xcode archive`, `asc notarization package|submit|log|staple|validate`.

#### Automated Tests & Bring-Up Milestone
- **Unit & Integration (`ctest` + `test_macos`):** Full regression pass with `detectLeaksInXCTest` enabled.
- **GUI QA (`cua-driver`):** Full automated end-to-end user journey (Library → Settings → Guide Button check → Launch → Pause Liquid Glass HUD → Resume → Reset via Menu Bar → Quit) passes with recorded ScreenCaptureKit video evidence.
- **Milestone:** Signed, Apple-notarized, stapled `X-Metal.dmg` installs and launches cleanly on a fresh macOS 27 Apple Silicon (`MTLGPUFamilyApple9`+) Mac with zero Gatekeeper warnings.

#### Exit Criteria & Quantitative KPIs
- **Zero retain cycles and zero abandoned `MTLBuffer`/`MTLTexture`/session allocations** verified by `memorydetective` `verifyFix` across 5 consecutive game load/unload cycles.
- Cold app launch to interactive Library **< 600 ms** (`analyzeAppLaunch`).
- **0% Liquid Glass GPU compositing overhead** during active gameplay (verified in `Metal System Trace` with overlay views unmounted).
- Total peak memory footprint under AAA gameplay **≤ 3.5 GiB** on 16 GiB M6 (`analyzeMemoryFootprint`).
- `spctl -a -vvv` returns `accepted` (`source=Notarized Developer ID`) on both `.app` and `.dmg`, and `axiom_xcsym_verify` confirms 100% UUID parity between release binary and archived `.dSYM`.

---

## 5. Cross-Cutting Test Strategy & Compatibility Ladder

### 5.1 Five-Layer Automated Verification Pyramid

| Layer | Runner / Tool | Scope & Cadence | Blocking Gate |
| :--- | :--- | :--- | :--- |
| **L1 — Fast C++23 Core Unit Tests** | `ctest` (`xmetal-tests`, Catch2 v3) | Every commit (sandboxed, < 15 s): PPC64/VMX128/FPSCR/LL-SC, 16 KiB/4 KiB memory & `0xE0000000 +0x1000`, 128 KiB 4 KiB software dirty table + `FEAT_CRC32`, TLSF, VFS containers, XEX2 loader, Kernel sync/APC/DPC, PM4, UCODE→MSL 4.1, XMA2 bitstreams. | 100% pass; zero UB/warnings. |
| **L2 — Live Metal 4.1 & Bridge Integration** | `mobilebuildmcp` `test_macos` (`XMetalAppTests`) | Every PR: `MTL4*` queues/argument tables/view pools, `RGB*` `vfetch`, Tier-A & Tier-B ROV eDRAM golden-PNG SSIM diffs, `MTL4FX*`, Swift 6.4.2 ↔ C++23 `Span`/`~Copyable`/`InlineArray` interop. | 100% pass; Tier-A SSIM ≥ 0.998; Tier-B bit-exact; line coverage ≥ 80%. |
| **L3 — Performance, Memory & Audio Gates** | `axiom_xcprof_compare` + `memorydetective` (`Profile` build) | Nightly / perf PRs: CPU JIT regression diff (`thresholdPct: 3.0`), `verifyFix` / `analyzeAbandonedMemory` across 5 load/unload cycles, `compareTracesByPattern` (hitches/hangs/launch), `Audio System Trace` dropout audit. | Zero > 3% CPU regression; 0 leaks; 0 hitches > 100 ms; 0 audio dropouts. |
| **L4 — Native macOS GUI & Visual QA** | `cua-driver` on `agent_display` | Release candidates & UI PRs: Library, Settings, Liquid Glass HUD mount/unmount, menu bar commands, ScreenCaptureKit evidence recording. | 100% `verify_state` assertions pass; zero focus stealing. |
| **L5 — Compatibility & Signing Gate** | `xmetal-cli` headless soak + `asc` / `spctl` / `codesign` | Pre-release: multi-title headless + rendered 5-minute soak tests, Developer ID signature/entitlement verification, Apple Notary API v2 submission & stapling. | Zero crashes; Gatekeeper `accepted`; 100% dSYM UUID match. |

### 5.2 Progressive Xbox 360 Compatibility Ladder

Titles are verified progressively against cleanly scoped hardware/OS milestones (testing strictly with legally obtained user dumps and open-source homebrew):

| Rung | Target Phase | Representative Software Category | Key Subsystems Exercised |
| :--- | :--- | :--- | :--- |
| **Stage A — Micro-Tests** | Phase 2 | Synthetic PPC64, VMX128, `FPSCR`, 6-thread LL/SC, SMC `.bin` fixtures | `xmetal-cpu-ppc`, `hir`, `a64`, `MAP_JIT`, `FEAT_LSE`, `FEAT_FRINTTS`, `FEAT_CSSC` |
| **Stage B — Homebrew & XDK Samples** | Phases 3–4 | Open-source `libxenon` / XDK console & basic D3D9 2D/3D demos | XEX2 LZX loader, `xboxkrnl`/`xam` basics, `r13` KPCR, PM4 ring buffer, UCODE→MSL 4.1 |
| **Stage C — Simple 2D/3D XBLA Titles** | Phase 5 | STFS-packaged XBLA games (*Geometry Wars*, *N+*, *Braid*, *Castle Crashers*-class) | STFS VFS, Tier-A TBDR eDRAM, `kRectangleList`, BC1–BC5/swizzled textures, `MTL4ArgumentTable` |
| **Stage D — Early 3D Commercial Titles** | Phase 6 | Standard D3D9/XMA2 retail titles (*Kameo*, *Perfect Dark Zero*, *Ridge Racer 6*-class) | GDFX ISO/`.zar`, 6-thread sync, 320-context XMA2 + AUHAL + `vDSP`, `GCController` + rumble + Guide button |
| **Stage E — Flagship AAA Stress Suite** | Phases 7–8 | **Halo 4 Disc 1** (in local `games/` — Redump XGD3, Blam! engine: 6-thread VMX128 jobs, `7e3` HDR resolves, depth aliasing, `memexport`, heavy XMA2 streaming, dense shader permutations, multi-disc), *Halo 3* / *Reach*, *Gears of War* / *Mass Effect* (UE3 MSAA sample positions + `7e3` bloom), *Red Dead Redemption* / *PGR4* (pathological eDRAM aliasing → Tier-B ROV), *Forza Motorsport 3/4* (`gpu.readback_mode` + XMA2 heavy), *Viva Piñata* / *Banjo-Kazooie: N&B* (Xenos hardware tessellation → Object+Mesh shaders), *Alan Wake* (EDR HDR + dynamic res) | XGD3 `0x02080000` VFS, Tier-B ROV (`[[raster_order_group]]`), depth column swap, Object+Mesh tessellation, zero-copy `memexport`, Tier-2 AOT cache, `MTL4Archive`, `MTL4FX*`, 120 Hz VRR + EDR |

### 5.3 Reusable `games/` & Optional `SystemUpdate/` Compatibility & Regression Harness

To convert the user's local, strictly `.gitignore`d and **READ-ONLY** **`games/`** corpus—starting with `Halo 4 (France, Canada) (En,Ja,Fr,De,Es,It,Nl,Pt,No,Da,Fi,Zh,Ko,Pl,Ru) (Disc 1).iso` (8,738,846,720 bytes, Redump XGD3) and expanding as additional hard-to-emulate Xbox 360 titles/engines are dropped in—plus the optional strictly `.gitignore`d and **READ-ONLY** **`SystemUpdate/`** directory (extracted retail 2.0.17559.0 STFS/PIRS & XEX2 corpus) into an automated regression engine across **Phases 1–9**, `xmetal-cli` implements a plug-and-play directory-driven harness supporting fast per-task **`--smoke`** checks (required by DoD in Phases 1+) and deep phase-boundary **`--full`** runs (never modifying, deleting, committing, reverse-engineering into source, or bundling any file under `games/` or `SystemUpdate/`; writing local-only harness outputs exclusively to `.gitignore`d `.local-baselines/`, which is never manually edited, committed, or bundled):

```bash
# Per-task fast regression check (Phases 1+ DoD):
./build/macos-arm64-debug/bin/xmetal-cli \
  --games-dir ./games \
  --stage <vfs-xex|ppc-scan|kernel-boot|shader-sweep|frame-capture|audio-soak|full-soak> \
  --smoke \
  --baseline-dir ./.local-baselines

# Phase-boundary deep regression & soak check (Profile build):
./build/macos-arm64-profile/bin/xmetal-cli \
  --games-dir ./games \
  --stage <vfs-xex|ppc-scan|kernel-boot|shader-sweep|frame-capture|audio-soak|full-soak> \
  --full \
  --baseline-dir ./.local-baselines \
  --report-json ./.local-baselines/report.json

# Optional Phase 1+ retail STFS/PIRS & broad XEX2/DLL import-ordinal validation (strictly read-only):
./build/macos-arm64-debug/bin/xmetal-cli \
  --system-update-dir ./SystemUpdate \
  --stage vfs-xex \
  --smoke \
  --baseline-dir ./.local-baselines
```

> **Git & Milestone Discipline (ADR-5):** Create clean local **Conventional Commits** (`feat(module):`, `fix(module):`, `perf(module):`, `test(module):`, `docs:`, `build:`) at verified milestone boundaries after passing the full Definition of Done; **NEVER run `git push`** unless the user explicitly asks.

#### Progressive Stage Contract Across Phases 1–9

| Harness Stage | Introduced | What It Automatically Verifies for Every Title in `games/` | Per-Title Baseline Artifacts (Gitignored under `.local-baselines/<TitleID>/`) |
| :--- | :---: | :--- | :--- |
| **`vfs-xex`** | Phase 1 | Auto-detects container format & GDFX partition offset (`0x00000000`, `0x0000FB20`, `0x00020600`, `0x02080000` XGD3, `0x0FD90000` XGD2), enumerates VFS tree, decrypts & LZX-decompresses `default.xex` + DLLs, records Title ID / Media ID / `.pdata` / ordinal imports. | `vfs_xex.json` (format, offset, XEX SHA-256, import count, parse latency) |
| **`ppc-scan`** | Phase 2 | Decodes and Tier-1 compiles 100% of static `.pdata` PPC64/VMX128 functions into `MAP_JIT`; flags any unimplemented PPC/VMX128 opcodes or HIR verification errors before runtime. | `ppc_scan.json` (compiled functions, opcode histogram, Tier-1 compile ms) |
| **`kernel-boot`** | Phase 3 | Boots headlessly (`--gpu=null --audio=null`) for bounded tick/wall budget; tracks 6-thread creation, `KPCR`/`r13` setup, VFS reads, `VdInitializeRingBuffer`/`VdSwap` reachability, and missing kernel/XAM ordinals. | `kernel_boot.json` (boot milestone reached, missing ordinals list, RSS) |
| **`shader-sweep`** | Phase 4 | Executes with Metal 4.1 enabled; translates encountered Xenos UCODE → SSA IR → MSL 4.1 via `MTL4Compiler`, recording unspecialized/specialized PSO compile latency and validation errors. | `shader_stats.json` (unique VS/PS count, MSL errors, compile P50/P99 ms) |
| **`frame-capture`** | Phases 5 & 7 | Captures deterministic offscreen Metal 4.1 PNG frames (e.g., frames 60, 180, 300) + optional `--capture-frame` `.gputrace`; tracks Tier-A vs. Tier-B ROV escalation rate, `memexport` counts, and SSIM regression against prior baselines. | `frame_<N>.png`, `edram_stats.json` (Tier-A/B pass counts, SSIM delta) |
| **`audio-soak`** | Phase 6 | Drives live 320-context XMA2 decoder + C++23 AUHAL/null-timed sink; logs active XMA context high-water mark, packet-straddle decode errors, and SPSC ring underruns. | `audio_soak.json` (max contexts, decode errors, underrun count) |
| **`full-soak`** | Phases 8–9 | Runs cold-boot then warm-boot (`.xmaot` + `MTL4Archive` + MetalFX 4.1 + 120 Hz pacing) for 60–300 s; exports frametime P50/P95/P99, hitch count (> 100 ms), peak RSS, and `axiom_xcprof_compare` / `memorydetective` regression gates. | `soak_telemetry.json`, `.trace`, `.memgraph` diff verdict |

#### Anchor Stress Target — *Halo 4* Disc 1 (Blam! Engine, Redump XGD3)
Dropping *Halo 4* Disc 1 into `games/` immediately gives X-Metal one of the hardest late-generation Xbox 360 stress suites across almost every subsystem:
- **VFS & Multi-Disc (`Phase 1`, `Phase 3`, `Phase 7`):** Full 8,738,846,720-byte Redump **XGD3** (`0x02080000` partition, 64-bit offsets), large `.map` streaming I/O, and multi-disc content/disc-swap paths (Disc 1 Campaign / Disc 2 War Games install).
- **Xenon CPU (`Phase 2`, `Phase 8`):** Aggressive 6-hardware-thread Blam! job scheduler heavily utilizing VMX128 (`vperm`, `vmaddfp`, FTZ/DN) and contended 128-byte LL/SC synchronization.
- **Xenos GPU & 10 MiB eDRAM (`Phases 4–5`, `Phase 7–8`):** High shader permutation density (stressing async `MTL4Compiler`, unspecialized PSOs, and `MTL4Archive`), `7e3` FP10 HDR lighting resolves (ideal EDR/XDR showcase), `D24FS8` (`20e4`) reversed-Z depth aliasing triggering Tier-A → Tier-B ROV escalation, and `memexport` scatter writes.
- **APU (`Phase 6`):** Heavy concurrent multi-context XMA2 music/dialogue/SFX streaming exercising packet-straddling and `AudioWorkIntervalCreate` deadline scheduling.

As the user drops additional notoriously difficult titles/engines into `games/` (e.g., RAGE, Unreal Engine 3, ForzaTech, Rare tessellation, Tri-Ace/MT Framework), the exact same `--games-dir ./games` invocation automatically discovers, profiles, baselines, and regression-gates every title with zero code changes.

---

## 6. Engineering Risk Register & Mitigations

| # | Risk | Likelihood | Impact | Detection Signal | Concrete Mitigation |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **R1** | **16 KiB Host Page vs. 4 KiB Guest Page Fault Storms & Aliasing** (`mprotect` false sharing, `0xE0000000 +0x1000` misalignment, `protect_zero` over-protection) | High | Critical | High kernel time in `Time Profiler`; `SIGSEGV` storms in `lldb-mcp`; crashes probing `0x1000–0x3FFF`. | Never use `mprotect` writewatch on `physicalRAMBackingRW` or linear buffers; use 128 KiB byte-per-page dirty table (`0 = dirty, 1 = clean`, store-before-dirty `strb wzr`, `SWPALB` clear) + `FEAT_CRC32` hashing; align kernel allocations to 16 KiB where allowed; apply `0xE0000000` `+0x1000` in JIT/runtime math; decouple 4 KiB `ShadowPageEntry` permissions from host 16 KiB protections. |
| **R2** | **10 MiB eDRAM Aliasing & Exotic Format Divergence** (`7e3`, `20e4`, PWL, depth column swap 0–39 ↔ 40–79) | High | High | Blown-out UE3/Blam! HDR, Z-fighting, corrupted shadows/reflections, failed `EDRamGoldenTests` SSIM. | Two-tier eDRAM architecture: Tier-A Native TBDR (`RGBA16Float` + Programmable Blending + `Depth32Float_Stencil8` + Tile Shader resolve + `setSamplePositions:count:`) with automatic `SelectRenderPassEdramTier()` / `profiles/<TitleID>.toml` promotion to Tier-B Bit-Exact ROV (`[[raster_order_group]]` + Imageblocks) for aliased passes. |
| **R3** | **6-Thread PPC64 Concurrency, LL/SC Livelock & ARM64 Weak Memory Ordering** | Medium | Critical | Random hangs in 6-thread AAA titles (e.g., Halo 4 Blam! jobs); lost atomic updates; guest clock/seqlock tears. | Hardened 128 B reservation granule held across `stwcx.` store (`28bc50d`) and released on fault (`11689d2`); `FEAT_LSE` fast paths; explicit `DMB ISH`/`ISB` for `sync`/`lwsync`/`isync` and `CNTVCT_EL0` reads; mandatory 6-thread contention suite in Phase 2. |
| **R4** | **Shader & PSO Compilation Stutter on Cold Launch** | High | High | `analyzeAnimationHitches` > 100 ms spikes when new materials/effects appear (e.g., Halo 4 dense shader permutations). | 4-layer anti-stutter pipeline: (1) bindless `MTL4ArgumentTable`/`MTLTextureViewPool` + pull-model `vfetch`, (2) Metal 4 unspecialized flexible PSOs + background specialization, (3) async `MTL4Compiler` on Efficiency cores (`shouldMaximizeConcurrentCompilation = YES`), (4) persistent per-TitleID `MTL4Archive` via `MTL4PipelineDataSetSerializer`. |
| **R5** | **16 GiB Unified Memory Exhaustion** (512 MiB guest RAM + JIT/AOT caches + Metal texture/eDRAM heaps + macOS/Xcode) | Medium | High | `analyzeMemoryFootprint` RSS > 4 GiB; Jetsam/swap thrashing; frame pacing drops. | Use `MTLStorageModeMemoryless` for transient MSAA/eDRAM targets (0 B RAM), `MTLTextureCompressionTypeLossless` for private textures, zero-copy `guestRAMBuffer` (saving 512 MiB vs. Xenia), LRU texture-cache eviction cap (≤ 1.5 GiB), and strict ban on `swift-mlx` in the runtime hot path. |
| **R6** | **AMFI / Hardened Runtime / Notarization Rejections** (`MAP_JIT`, unsigned AOT cache, CDHash stapling mismatch) | Medium | Critical | `EXC_BAD_ACCESS` on JIT emit; Notary error; `Error 65: no record` on `staple`. | Use **only** `com.apple.security.cs.allow-jit` (never `allow-unsigned-executable-memory`); warm-load Tier-2 AOT cache via single `MAP_JIT` copy + `sys_icache_invalidate`; export via `xcodebuild -exportArchive` (`developer-id`); obey DMG vs. `.app`-before-ZIP CDHash stapling rule; sign all bundled dylibs with `--timestamp`. |
| **R7** | **XMA/XMA2 Packet-Straddling & Real-Time Audio Dropouts** | Medium | High | Crackle/muting in long sessions; deadline misses in `Audio System Trace`. | Adopt Xenia Canary's rewritten 320-context state machine; keep AUHAL + `vDSP` + SPSC ring 100% C++23 (zero Swift/allocs/mutexes); join `os_workgroup_t` and wrap XMA worker in `AudioWorkIntervalCreate`; cap queued frames (`apu_max_queued_frames`). |
| **R8** | **macOS 27 Liquid Glass GPU Contention During Gameplay** | Low | Medium | Frame-time drops whenever overlay/HUD is active or accidentally left mounted. | Strictly hide and unmount `NSGlassEffectView` / `.glassEffect()` hierarchy during active `Experience`-mode gameplay; audit with `Metal System Trace` and Axiom `liquid-glass-auditor`. |
| **R9** | **Terminal Sandbox & Tooling Friction During Automated Agent/CI Runs** (`xcrun metal` Cryptex `EPERM`, `xctrace` cache crash, SwiftPM `.cxx23`, iOS-only MCP tools) | High | Medium | Misleading `"missing Metal Toolchain"` errors; `xctrace` crashes; broken SwiftPM manifests. | Enforce §3.2 Routing Rules: compile `.metal` via host-side `mobilebuildmcp`, profile via `axiom_xcprof_*`/`memorydetective`, debug macOS via `lldb-mcp`, automate GUI via `cua-driver`, use `.cxx2b` in SwiftPM, pass `CLANG_MODULE_CACHE_PATH=/tmp/clang-module-cache` for sandboxed `cmake`, and isolate unsandboxed Keychain/`asc` commands. |
| **R10** | **Clean-Room, Third-Party License & Local `games/` / `SystemUpdate/` Asset Hygiene** | Low | Critical | Licensing incompatibility, tainted code, or accidental git commit / app-bundle inclusion of user ISOs or retail system updates. | Author all clean-room X-Metal core code under **BSD-3-Clause** (core HLE `xboxkrnl`/`xam` boots titles with zero proprietary firmware required; user-supplied system assets mounted strictly read-only & opt-in); track third-party deps as **pinned Git submodules** under `third_party/` (isolated from `xmetal-*` warnings, offline builds); package LGPL-2.1 components (`libmspack`, minimal XMA/XMA2-only `ffmpeg-xma`) strictly as **embedded `.dylib`s in `Contents/Frameworks/`** sharing the same Team ID as `X-Metal.app` (Apple Development in Phases 1–8; Developer ID + `--timestamp` in Phase 9, LGPL-2.1 compliant + Hardened Runtime Library Validation compatible) with full attribution; treat **`games/`** and **`SystemUpdate/`** as strictly `.gitignore`d and **READ-ONLY** (never modify, delete, commit, reverse-engineer proprietary code into X-Metal source, hardcode machine-specific paths to, or bundle into `X-Metal.app`/DMG) and **`.local-baselines/`** as strictly `.gitignore`d local-only harness output (written exclusively by `xmetal-cli`, never manually edited, committed, or bundled); never commit proprietary keys/BIOS dumps. |
