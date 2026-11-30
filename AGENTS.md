# X-Metal — Agent Operational Handbook (`AGENTS.md`)

Canonical operational manual for Antigravity sessions and `/swarm` workers building **X-Metal**, a ground-up Xbox 360 emulator engineered natively for Apple Silicon, **macOS 27**, and **Metal 4.1**. Every path, symbol, flag, and MCP tool below is verified against the local host and `MacOSX27.2.sdk`.

---

## 1. Project Identity, Host Baseline & Canonical Docs

| Property | Canonical Value |
| :--- | :--- |
| **Project / Bundle ID** | **X-Metal** · `com.xmetal.emulator` · License: **BSD-3-Clause** (all clean-room X-Metal source) |
| **Code Identity** | C++23 namespace `xmetal::*` · Swift App `XMetalApp` · Bridge `XMetalBridge` · Shaders `XMetalShaders.metallib` |
| **Hard Platform Floor** | **macOS 27.0+** (`MACOSX_DEPLOYMENT_TARGET=27.0`), `arm64`, **`MTLGPUFamilyApple9`+ (M3/M4/M5/M6) + `MTLGPUFamilyMetal4`** |
| **Verified Reference Host** | macOS `27.2.1` (`26B131`, Darwin `27.2.0`), Xcode `27.2` (`27B52`, `MacOSX27.2.sdk`), **Apple M6** (12 cores: `2 Super + 4 Performance + 6 Efficiency`, 16 GiB UMA, `hw.pagesize = 16384`, `hw.cachelinesize = 128`) |
| **Verified Toolchain** | Apple Clang `21.0.0` (`-std=c++23`), Swift `6.4.2`, Metal `4.1` (`MTLLanguageVersion4_1`), CMake `4.5.1`, Ninja `1.13.2`, `ccache`, XcodeGen `2.49.0`, `xcproject`, `swiftlint` `0.65.1`, `asc` `7.8.0`, `cua-driver` `0.68.0` |

**Canonical Docs (Read Before Modifying Subsystems):**
- System Architecture Spec: [docs/ARCHITECTURE.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/ARCHITECTURE.md)
- Phased Roadmap (Phases 0–9): [IMPLEMENTATION_PLAN.md](file:///Users/patricedery/Coding%20projects/x-metal/IMPLEMENTATION_PLAN.md)
- Verified Research Corpus: [xenia-canary.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/xenia-canary.md) · [rexglue-sdk.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/rexglue-sdk.md) · [apple-macos27-metal41.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/apple-macos27-metal41.md) · [antigravity-apple-tooling.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/antigravity-apple-tooling.md)

**Authoritative Local SDK & Xcode Docs Paths (Ground Truth — Never Guess OS 26/27 APIs):**
- SDK Headers: `/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/` (`Metal.framework/Headers/MTL4*.h`, `MetalFX.framework/Headers/MTL4FX*.h`, `GameController.framework/Headers/`, `AudioToolbox.framework/Headers/AudioWorkInterval.h`)
- Xcode 27.2 Docs: `/Applications/Xcode.app/Contents/PlugIns/IDEIntelligenceChat.framework/Versions/A/Resources/AdditionalDocumentation/` (`SwiftUI-Implementing-Liquid-Glass-Design.md`, `AppKit-Implementing-Liquid-Glass-Design.md`, `Swift-Concurrency-Updates.md`, `Swift-InlineArray-Span.md`)

---

## 2. Locked-In Project Decisions (ADRs) & Architectural Invariants

### 2.1 Five Locked-In User Decisions (Non-Negotiable)

| ADR | Area | Locked-In Contract |
| :--- | :--- | :--- |
| **ADR-1** | **License & LGPL-2.1 Packaging** | **BSD-3-Clause** for all clean-room X-Metal source code + **embedded Developer ID–signed `.dylib`s** (`X-Metal.app/Contents/Frameworks/`) for LGPL-2.1 dependencies (`libmspack`, minimal XMA/XMA2-only `ffmpeg-xma`) so binary distribution is LGPL-compliant and passes Hardened Runtime Library Validation. |
| **ADR-2** | **Third-Party Dependencies** | **Pinned Git submodules under `third_party/`** — deterministic commits, strictly isolated from `xmetal-*` warning flags, and **100% offline builds** inside the terminal sandbox after initial clone. |
| **ADR-3** | **Minimum Hardware & OS Floor** | **`MTLGPUFamilyApple9`+ (Apple M3 / M4 / M5 / M6) + `MTLGPUFamilyMetal4` on macOS 27.0+ hard minimum.** Startup MUST assert `supportsFamily(.apple9) && supportsFamily(.metal4)`, unconditionally guaranteeing Apple Silicon Dynamic Caching, hardware Mesh Shaders, and pure Metal 4.1 (`MTLLanguageVersion4_1`), while dynamically detecting M5/M6 (`MTLGPUFamilyApple10` / `Apple11`) Neural Accelerators (`MTLTensor` FP8/FP4), `FEAT_AFP`/`FEAT_CSSC`, and M6 3-tier `2S+4P+6E` core topology at runtime. |
| **ADR-4** | **Identity, Signing & Release** | Bundle ID **`com.xmetal.emulator`**. During Phases 0–8, sign `X-Metal.app` and embedded `Contents/Frameworks/*.dylib`s with the **same Team ID** via a local **Apple Development** certificate + `app/XMetal.entitlements` (`com.apple.security.cs.allow-jit = true`, Hardened Runtime + Library Validation active; pure ad-hoc `-` signing is strictly a fallback for local non-Hardened-Runtime `Debug` builds or Phase 0 before embedded `.dylib`s when no Apple Development cert is installed). Ship a **Signed & Notarized DMG** in Phase 9 (`asc xcode archive` → `xcodebuild -exportArchive` with `method=developer-id` → `hdiutil create` → `codesign` → `asc notarization submit` → `asc notarization staple` → `spctl` verify). |
| **ADR-5** | **Workflow, Git & `games/` Gate** | Strict DoD: every task passes CMake/Ninja + `xmetal-tests` (+ `mobilebuildmcp` `build_macos`/`test_macos` whenever `app/`, `shaders/`, `include/xmetal/bridge/`, or `project.yml` changes) + phase-appropriate read-only `xmetal-cli --games-dir ./games --smoke` (Phases 1+; `--full` at phase boundaries; optional `--system-update-dir ./SystemUpdate` for retail STFS/PIRS & XEX2 validation). Local **Conventional Commits** at verified milestones; **NEVER `git push`** unless user explicitly asks. **`games/`** and **`SystemUpdate/`** are strictly `.gitignore`d and **READ-ONLY**; **`.local-baselines/`** is strictly `.gitignore`d local-only harness output written exclusively by `xmetal-cli` (never manually edited, committed, or bundled). |

### 2.2 Hardware Capability Tiering & Core Architectural Invariants

| Capability / Subsystem | Mandatory Invariant |
| :--- | :--- |
| **Startup Hardware Gate** | Hard assert `device.supportsFamily(.apple9) && device.supportsFamily(.metal4)` (Obj-C: `MTLGPUFamilyApple9` `1009` + `MTLGPUFamilyMetal4` `5002`). Guarantees Dynamic Caching, hardware Mesh Shaders, `MTLLanguageVersion4_1`, `FEAT_LSE`/`LSE2`, `FEAT_FRINTTS`, `FEAT_FP16`, `FEAT_CRC32`, 16 KiB pages, 128 B cache lines. |
| **Runtime-Detected Tiers** | Probe via Metal & `sysctlbyname` at startup: `MTLGPUFamilyApple10` (`1010`, M5) / `Apple11` (`1011`, M6) for Neural Accelerators (`MTLTensor` FP8/FP4); `hw.optional.arm.FEAT_AFP` & `FEAT_CSSC` (clean fallback on M3); `hw.nperflevels` for M6 3-tier `2S+4P+6E` vs M3/M4/M5 2-tier P+E QoS scheduling. |
| **CPU Execution** | Hybrid **Tier-1 SSA HIR → ARM64 Dynamic JIT** (`MAP_JIT` ≤ 128 MiB pool, `pthread_jit_write_protect_np` + `sys_icache_invalidate`) + **Tier-2 background `.xmaot` AOT cache** on Efficiency cores (copied once into `MAP_JIT` on warm boot = 0 gameplay W^X toggles). NEON (`v0`–`v31`, `TBL` `vperm`, `FMLA`) for VMX128; relaxed ARM64 + `DMB`/`ISB`/`LDAR`/`STLR`; `REV*`; `DC ZVA` for `dcbz128`; hardened 128 B LL/SC granules + `FEAT_LSE`; `fpscr.InitHost()` on thread start & `XHostThread` re-entry; `alignas(128) PPCContext`; JIT PC symbol table. |
| **Memory (512 MiB UMA)** | Dedicated permanently-`PROT_READ\|PROT_WRITE` 16 KiB-aligned 512 MiB `physicalRAMBackingRW` wrapped in **one zero-copy `MTLBuffer`** (`newBufferWithBytesNoCopy:`, `MTLResourceStorageModeShared \| MTLResourceHazardTrackingModeUntracked`). Contiguous `4 GiB + 16 KiB` `virtual_membase`; `mach_vm_remap` for `0xA0000000`/`0xC0000000`; branchless 64-bit `+0x1000` for `0xE0000000`; **128 KiB byte-per-page 4 KiB dirty table** (`0 = dirty, 1 = clean`, store-before-dirty `strb wzr`, `SWPALB` clear) + `FEAT_CRC32` + 4 MiB `ShadowPageEntry` table; $O(1)$ TLSF `GuestAllocator`. |
| **GPU (Metal 4.1 & eDRAM)** | Direct **Xenos UCODE → SSA IR → MSL 4.1 (`MTLLanguageVersion4_1`)** via async `MTL4Compiler` + unspecialized PSOs + `MTL4Archive`/`MTL4PipelineDataSetSerializer`. Pure `MTL4*` stack (`MTL4CommandQueue`/`Allocator`/`Buffer`, unified `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable`, `MTLTextureViewPool` with read-only `RGB8/16/32*` `vfetch` & `minLOD`, `MTLResidencySet`, explicit `MTL4VisibilityOptions` barriers). **Two-Tier 10 MiB eDRAM:** Tier-A Native TBDR (`MTLStorageModeMemoryless`, `RGBA16Float` Programmable Blending, `Depth32Float_Stencil8`, Tile Shader resolve) + automatic per-pass escalation to Tier-B Bit-Exact ROV (`[[raster_order_group]]` + Imageblock + depth column swap `0–39 ↔ 40–79`). `MTL4MeshRenderPipelineDescriptor` for primitives & tessellation; `MTL4FX*`; `CAMetalDisplayLink` 120 Hz VRR; EDR/HDR. |
| **Audio, HID & App UI** | **100% C++23** AUHAL (`kAudioUnitSubType_HALOutput`) + `os_workgroup_t` + `AudioWorkIntervalCreate` + Accelerate `vDSP` + lock-free SPSC + 320-ctx XMA/XMA2 (`ffmpeg-xma` embedded `.dylib`). `GameController` + `GCDeviceHaptics` + macOS 27 `GCControllerHomeButtonSettingsManager` + `LSSupportsGameMode = YES`. Swift 6.4.2 Liquid Glass shell (`Operate` vs `Experience`). |

---

## 3. Hard Non-Negotiable Rules ("Never Do This")

| Category | Strictly Forbidden | Mandatory X-Metal Alternative |
| :--- | :--- | :--- |
| **Deprecated macOS 27 Metal APIs** | `MTLStorageModeManaged`, `MTLResourceStorageModeManaged`, `didModifyRange:`, `synchronizeResource:`, `MTLPixelFormatDepth24Unorm_Stencil8`, `X24_Stencil8`, `isDepth24Stencil8PixelFormatSupported`, `MTLGPUFamilyMac2`, `MTLGPUFamilyCommon1/2/3`, `MTLStoreActionOptions`, `drawPatches:`, `drawIndexedPatches:`, `setTessellationFactorBuffer:` | `MTLStorageModeShared` / `Private` / `Memoryless`, `MTLPixelFormatDepth32Float_Stencil8` (+ `20e4` conversion), `MTLGPUFamilyApple9`+ + `MTLGPUFamilyMetal4`, `MTL4MeshRenderPipelineDescriptor` (Object + Mesh shaders). |
| **Deprecated Info.plist & Entitlements** | `GCSupportsGameMode`, `NSSupportsAutomaticGraphicsSwitching`, `com.apple.security.cs.allow-unsigned-executable-memory`, `com.apple.security.cs.disable-library-validation`, `com.apple.security.device.usb`, `com.apple.security.app-sandbox = true` | `LSSupportsGameMode = YES`, `LSApplicationCategoryType = public.app-category.games`, `com.apple.security.cs.allow-jit = true` (only), `com.apple.security.app-sandbox` omitted, Library Validation kept active. |
| **Zero-Copy UMA Safety** | Calling `mprotect` / `mach_vm_protect` on `physicalRAMBackingRW`, or 16 KiB `mprotect` writewatch on GPU textures/buffers | Dedicated permanently-RW `physicalRAMBackingRW` + 128 KiB 4 KiB software dirty table (strict store-before-dirty `strb wzr`) + `FEAT_CRC32` sub-page hashing. |
| **Real-Time Audio Thread** | Any Swift call, Obj-C message, heap allocation, or mutex on the AUHAL IOProc or `AudioWorkIntervalCreate` RT path | 100% pure C++23 AUHAL callback + `os_workgroup_t` + lock-free SPSC ring + Accelerate `vDSP`. |
| **Banned Translation & HW Misuses** | MoltenVK, SPIR-V / SPIRV-Cross, DXIL / `libmetalirconverter`, private undocumented LLVM AIR bitcode; SME/SME2 (`SMSTART`/`SMSTOP`) in VMX128 JIT loops; `FEAT_JSCVT` (`FJCVTZS`) for PPC float-to-int; Rosetta TSO (`ACTLR_EL1.TSOEN`); touching Apple platform register `x18`; `swift-mlx` on the emulation hot path; linking Homebrew LLVM `libc++` | Direct Xenos UCODE → SSA IR → MSL 4.1 via `MTL4Compiler`; ARM64 NEON for VMX128; `FEAT_FRINTTS`; native relaxed ARM64 + `DMB`/`ISB`; reserve any future offline/opt-in `swift-mlx` tool to an isolated Swift `actor` capped by `WiredMemoryManager.shared` + `WiredMemoryTicket.withWiredLimit` (never deprecated `GPU.withWiredLimit`/`Memory.withWiredLimit`); link strictly with Apple Clang 21. |
| **Liquid Glass GPU Budget** | Leaving `NSGlassEffectView` or `.glassEffect()` mounted during active unpaused gameplay | Explicitly hide & unmount all Liquid Glass overlays in active `Experience` mode so WindowServer backdrop blurs never contend with `MTL4CommandQueue`. |
| **Acyclic Module DAG & Boundaries** | Any CPU DAG cycle; leaking Metal/CoreAudio/GameController headers into `xmetal-kernel` or `xmetal-cpu-*`; exposing HIR/JIT/PM4 templates across `XMetalBridge` | Enforce `hir -> base`, `ppc -> hir + memory`, `a64 -> hir + ppc + memory`, `aot -> hir + ppc + a64`; cross subsystems exclusively via `IGraphicsSystem`, `IAudioSystem`, `IInputSystem`, and narrow `XMetalBridge`. |
| **`games/`, `SystemUpdate/` & Clean-Room Hygiene** | Modifying, deleting, committing, hardcoding machine-specific paths to, or bundling any file under `games/` or `SystemUpdate/`; reverse-engineering proprietary `SystemUpdate/` code into X-Metal source; manually editing, committing, or bundling `.local-baselines/`; copying GPL/tainted code; committing console CPU keys, KeyVaults, NAND, or BIOS dumps; running `git push` unprompted | Treat **`games/`** and **`SystemUpdate/`** as strictly `.gitignore`d and **READ-ONLY** (core HLE `xboxkrnl`/`xam` remains 100% clean-room and boots titles with zero proprietary firmware required; standard public XEX2 retail/devkit keys are allowed for turnkey retail boot, matching Xenia Canary & ReXGlue; user-supplied system assets may only be mounted read-only at runtime as opt-in); treat **`.local-baselines/`** as strictly `.gitignore`d local-only output written exclusively by `xmetal-cli --baseline-dir` / `--report-json`; keep all core code clean-room BSD-3-Clause; commit locally only unless the user explicitly asks to push. |

---

## 4. Repository Topology, Module Ownership & Build/Test Commands

### 4.1 15 Core CMake Targets, App Shell & Pinned `third_party/` Submodules

| Target / Layer | Path | Namespace / Lang | Ownership & Dependency Boundary |
| :--- | :--- | :--- | :--- |
| `xmetal-base` | `src/base/` | `xmetal::base` (C++23) | Typed CVars (`CLI > Env > TOML > default`), `os_log`/`os_signpost`/`spdlog`, ordered `CNTVCT_EL0` 49.875 MHz clock, QoS threads, `FEAT_CRC32`. |
| `xmetal-memory` | `src/memory/` | `xmetal::memory` (C++23) | `4 GiB+16 KiB` VA map, permanently-RW 512 MiB backing, `mach_vm_remap` (`0xA`/`0xC`), `+0x1000` `0xE`, 128 KiB dirty table, `ShadowPageEntry`, TLSF, MMIO. |
| `xmetal-cpu-hir` | `src/cpu/hir/` | `xmetal::cpu::hir` (C++23) | Platform-agnostic SSA HIR, `HIRBuilder`, 8-pass pipeline (incl. late `MemorySequenceCombinationPass`), linear-scan regalloc (`v0`–`v31`). |
| `xmetal-cpu-ppc` | `src/cpu/ppc/` | `xmetal::cpu::ppc` (C++23) | `alignas(128) PPCContext`, Xenon PPC64 + VMX128 decoder, CFG builder, PPC→HIR emitters, `PPCFPSCR::InitHost()`. |
| `xmetal-cpu-a64` | `src/cpu/a64/` | `xmetal::cpu::a64` (C++23) | Tier-1 ARM64 `MAP_JIT` (`xbyak_aarch64`), NEON VMX128, `REV*`, 128 B LL/SC + `FEAT_LSE`, runtime-detected `FEAT_AFP`/`FEAT_CSSC`, JIT PC table. |
| `xmetal-cpu-aot` | `src/cpu/aot/` | `xmetal::cpu::aot` (C++23) | Runtime CFG profiler, Tier-2 Efficiency-core optimizer, `.xmaot` (`zstd`) warm-boot `MAP_JIT` loader, SMC invalidation. |
| `xmetal-vfs` | `src/vfs/` | `xmetal::vfs` (C++23) | `VirtualFileSystem`: `HostPathDevice`, `DiscImageDevice` (XGD3 `0x02080000`, XGD2 `0x0FD90000`, XISO `0x0`), `.zar`, STFS, GOD/SVOD. |
| `xmetal-gpu-common` | `src/gpu/common/` | `xmetal::gpu` (C++23) | `IGraphicsSystem`, `NullGraphicsSystem`, Xenos R500 registers/tile math, PM4 ring buffer & `CommandProcessor`. |
| `xmetal-gpu-ucode` | `src/gpu/ucode/` | `xmetal::gpu::ucode` (C++23) | Xenos VLIW UCODE disassembler, control-flow structurer, SSA shader IR, direct **MSL 4.1** emitter. |
| `xmetal-gpu-metal4` | `src/gpu/metal4/` | `xmetal::gpu::metal4` (Obj-C++23) | Pure Metal 4.1 engine: zero-copy `guestRAMBuffer`, `MTL4*` stack, Two-Tier eDRAM, Mesh shaders, `MTL4Archive`, `MTL4FX*`, EDR, `MTLCaptureManager`. |
| `xmetal-apu` | `src/apu/` | `xmetal::apu` (C++23) | `IAudioSystem`, 100% C++23 AUHAL + `os_workgroup_t` + `AudioWorkIntervalCreate` + `vDSP` + SPSC ring + 320-ctx XMA/XMA2 (`ffmpeg-xma` `.dylib`). |
| `xmetal-hid` | `src/hid/` | `xmetal::hid` (Obj-C++23) | `IInputSystem`, `GCController` + `GCDeviceHaptics` + macOS 27 `GCControllerHomeButtonSettingsManager`, keyboard mapper. |
| `xmetal-kernel` | `src/kernel/` | `xmetal::kernel` (C++23) | XEX2 AES-128-CBC/LZX (`libmspack` `.dylib`), `ExportResolver`, `KernelState`, `ObjectTable`, `XThread`/`r13` KPCR, `xboxkrnl`/`xam`/`xbdm`. |
| `xmetal-runtime` | `src/runtime/` | `xmetal::runtime` (C++23) | Top-level `Emulator` orchestrator, `profiles/*.toml`, load-time `patches/*.patch.toml`, telemetry snapshots. |
| `xmetal-bridge` | `src/bridge/` | `xmetal::bridge` (C/C++23) | Narrow, template-free `XMetalBridge` (`include/xmetal/bridge/module.modulemap`) for Swift 6.4.2 (`Span`, `~Copyable`, `InlineArray`, `@c`). |
| `xmetal-cli` / `xmetal-tests` | `src/cli/`, `tests/unit/` | C++23 / Catch2 v3 | Headless CLI + `--games-dir ./games` compatibility harness / automated CTest suite. |
| `XMetalApp` / `XMetalShaders.metallib` | `app/`, `shaders/`, `project.yml` | Swift `6.4.2` / MSL `4.1` | XcodeGen `X-Metal.xcodeproj`, `XMetal.entitlements`, `XMetalAppTests` (`tests/integration/`), embedded LGPL `.dylib`s in `Contents/Frameworks/`. |

**Pinned `third_party/` Git Submodules (Isolated from `xmetal-*` Warning Flags; 100% Offline Sandbox Builds):**
- **Permissive static libs (merged into `libxmetal_core.a`):** `xbyak_aarch64` (BSD-3-Clause), `tlsf` (BSD-3-Clause), `zarchive` (MIT), `zstd` (BSD-3-Clause), `spdlog` (MIT), `tomlplusplus` (MIT), `catch2` (BSL-1.0, test-only).
- **LGPL-2.1 embedded `.dylib`s (`X-Metal.app/Contents/Frameworks/`, `@rpath`, signed for Library Validation):** `libmspack` (Phase 1+, XEX2 LZX) and minimal XMA/XMA2-only `ffmpeg-xma` (Phase 6+, `libavcodec` XMA2 only).

**Support Directories & Config Files:**

| Path | Role & Ownership Rule |
| :--- | :--- |
| `CMakeLists.txt`, `CMakePresets.json`, `cmake/` | Root CMake 4.5+ build graph, Apple Clang 21 toolchain pinning (`SetupAppleToolchain.cmake`), `xmetal_add_library()` (`XMetalTargets.cmake`). |
| `project.yml`, `.mobilebuildmcp/config.yaml` | XcodeGen 2.49.0 spec (`X-Metal.xcodeproj`) and persisted `mobilebuildmcp` defaults (`XMetalApp`, `arm64`, `com.xmetal.emulator`). |
| `config/`, `profiles/`, `patches/` | Typed CVar defaults (`default.config.toml`), per-TitleID compatibility overrides (`profiles/<TitleID>.toml`), load-time patches (`patches/*.patch.toml`). |
| `packaging/`, `scripts/` | Phase 9 `ExportOptions.developer-id.plist` + release scripts; `build_core_for_xcode.sh`, `gen_xcfilelists.sh`, `lint.sh`. |
| `tests/unit/`, `tests/integration/`, `tests/ui/` | L1 Catch2 CTest (`xmetal-tests`), L2 live Metal 4.1 / Bridge XCTests (`XMetalAppTests`), L4 `cua-driver` GUI regressions. |
| `games/` | **Strictly `.gitignore`d & READ-ONLY** — local user Xbox 360 disc/package corpus; never modify, delete, commit, hardcode paths to, or bundle. |
| `SystemUpdate/` | **Strictly `.gitignore`d & READ-ONLY** — optional local retail 2.0.17559.0 system update (STFS/PIRS + retail XEX2/assets); never modify, delete, commit, reverse-engineer into source, hardcode paths to, or bundle. |
| `.local-baselines/` | **Strictly `.gitignore`d local-only harness output** — written exclusively by `xmetal-cli --baseline-dir` / `--report-json`; never manually edit, commit, or bundle. |

### 4.2 Exact Build, Test, Lint & Release Commands

```bash
# 1. C++23 Core Configure, Build & CTest (sandboxed; ALWAYS set CLANG_MODULE_CACHE_PATH)
CLANG_MODULE_CACHE_PATH=/tmp/clang-module-cache cmake --preset macos-arm64-debug
CLANG_MODULE_CACHE_PATH=/tmp/clang-module-cache cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --output-on-failure

# CMakePresets.json presets (all pin Apple Clang 21, Ninja, arm64, macOS 27.0, ccache):
#   macos-arm64-debug   (-O0 -g -DXMETAL_DEBUG=1)
#   macos-arm64-profile (-O2 -g -fno-omit-frame-pointer -DXMETAL_PROFILE=1)  <- MANDATORY for Instruments/memgraph/xcsym
#   macos-arm64-release (-O3 -g -flto=thin -DNDEBUG)

# 2. Regenerate Xcode Project after modifying project.yml
xcodegen generate

# 3. Xcode Pre-Build Bridge (normalizes Debug|Profile|Release -> lowercase preset, merges 15 libxmetal-*.a +
#    permissive static deps via libtool -static -> libxmetal_core.a, stages LGPL .dylibs for Contents/Frameworks/)
./scripts/build_core_for_xcode.sh Debug

# 4. Formatting & Static Analysis (Homebrew LLVM 23 clang-tidy/format offline ONLY + swiftlint + xcrun swift-format)
./scripts/lint.sh
```

- **App, Shaders & XCTest (`mobilebuildmcp`):** First call `session_show_defaults` (standalone), persist defaults once:
  ```json
  session_set_defaults({
    "projectPath": "/Users/patricedery/Coding projects/x-metal/X-Metal.xcodeproj",
    "scheme": "XMetalApp", "configuration": "Debug", "arch": "arm64",
    "bundleId": "com.xmetal.emulator", "persist": true
  })
  ```
  Then invoke `build_macos`, `test_macos({extraArgs: ["-enableCodeCoverage", "YES", "-resultBundlePath", ".build/XMetal.xcresult"]})`, and `get_coverage_report`.
- **SwiftPM C++23 Rule:** Any auxiliary local `Package.swift` wrapping C++23 MUST specify **`cxxLanguageStandard: .cxx2b`** (or `.gnucxx2b`) — Xcode 27.2's `PackageDescription` rejects `.cxx23`, while `.cxx2b` compiles with `__cplusplus == 202302L`.
- **Signing & Entitlements (`app/XMetal.entitlements`, `app/Info.plist`, `project.yml`):**
  - `XMetal.entitlements`: **only** `com.apple.security.cs.allow-jit = true` (`com.apple.security.app-sandbox` omitted; Library Validation retained).
  - `Info.plist`: `CFBundleIdentifier = com.xmetal.emulator`, `LSMinimumSystemVersion = 27.0`, `LSSupportsGameMode = YES`, `LSApplicationCategoryType = public.app-category.games`.
  - **Phases 0–8:** Sign `X-Metal.app` and embedded `Contents/Frameworks/*.dylib`s with the **same Team ID** using a local **Apple Development** cert + `XMetal.entitlements` (keeping Hardened Runtime + Library Validation active; verify via `codesign -d --entitlements :- <X-Metal.app>`). Pure ad-hoc (`-`) signing is strictly a fallback for local non-Hardened-Runtime `Debug` builds (or Phase 0 before embedded `.dylib`s) when no Apple Development cert is configured — never disable Library Validation on Hardened Runtime / Release builds.
  - **Phase 9 Signed & Notarized DMG** (explicit user confirmation required; isolate Keychain/Notary calls with `BypassSandbox: true`):
  ```bash
  asc xcode archive --project X-Metal.xcodeproj --scheme XMetalApp --configuration Release --clean \
    --archive-path .asc/artifacts/X-Metal.xcarchive --xcodebuild-flag=-destination --xcodebuild-flag=generic/platform=macOS --output json
  xcodebuild -exportArchive -archivePath .asc/artifacts/X-Metal.xcarchive -exportPath .asc/artifacts/export \
    -exportOptionsPlist packaging/ExportOptions.developer-id.plist
  hdiutil create -volname "X-Metal" -srcfolder .asc/artifacts/export/X-Metal.app -ov -format UDZO .asc/artifacts/X-Metal.dmg
  codesign --force --timestamp --sign "Developer ID Application: <NAME> (<TEAM_ID>)" .asc/artifacts/X-Metal.dmg
  asc notarization submit --file .asc/artifacts/X-Metal.dmg --wait --output json
  asc notarization staple --file .asc/artifacts/X-Metal.dmg --confirm
  asc notarization validate --file .asc/artifacts/X-Metal.dmg
  spctl -a -vvv -t open --context context:primary-signature .asc/artifacts/X-Metal.dmg
  ```

---

## 5. Antigravity Apple MCP Servers, Skills & Sandbox Routing Matrix

### 5.1 Task → Tool Routing Matrix

| Task | Use Tool / Skill | Never Use / Why |
| :--- | :--- | :--- |
| **Apple APIs, Metal 4.1, macOS 27 HIG** | `sosumi` (`searchAppleDocumentation`, `fetchAppleDocumentation`, `fetchAppleVideoTranscript`) + local `MacOSX27.2.sdk` headers / `.swiftinterface` | Never trust training memory for OS 26/27 APIs or Swift generic conformances without checking SDK headers. |
| **Apple Patterns, Audits & `.xcodeproj`** | `axiom` (`axiom_search_skills(source:"apple"\|"axiom")`, sectioned `axiom_read_skill`, `axiom_get_agent`) + `/opt/homebrew/bin/xcproject inspect` | Never pass `full: true` on large Axiom skills (use `sections`); never deny OS/Xcode ≥ 26. |
| **Third-Party C++/CMake Library Docs** | `context7_context7` (`resolve-library-id` → `query-docs`, max 3 calls/tool) | Never pass proprietary code/keys; prefer over raw web search for CMake 4, Catch2, FFmpeg, zstd, toml++. |
| **macOS App Build, Metal Shaders & XCTest** | `mobilebuildmcp` (`session_show_defaults` first & standalone, `build_macos`, `build_run_macos`, `test_macos`, `launch_mac_app`, `stop_mac_app`, `get_coverage_report`, `get_file_coverage`, `swift_package_*`) | Never call `discover_projs` in parallel with `session_show_defaults`; **never call `screenshot`, `snapshot_ui`, or `debugging`** (iOS/Simulator-only). |
| **Native macOS LLDB / `MAP_JIT` Debugging** | `lldb-mcp` (`debugger_list`, `command`) + X-Metal JIT PC symbol table | Never use `mobilebuildmcp` `debugging` (`debug_attach_sim` etc. do not support macOS). |
| **CPU JIT, Microarch & Audio Profiling (`Profile`)** | `axiom_xcprof_*` (`axiom_xcprof_doctor`, `axiom_xcprof_record` [`allowLaunch: true` for CLI], `axiom_xcprof_analyze`, `axiom_xcprof_compare(failOnRegression: true, thresholdPct: 3.0)`) | Never invoke raw `xctrace` in terminal sandbox (`NSCocoaErrorDomain 512`). |
| **Memory, Leaks, Hitches, Hangs & macOS Logs** | `memorydetective` (`captureMemgraph` [requires **`MallocStackLogging=1`**], `analyzeMemgraph`, `findCycles`, `classifyCycle`, `analyzeAbandonedMemory`, `verifyFix`, `recordTimeProfile`/`recordViaInstrumentsApp`, `inspectTrace`, `summarizeTrace`, `analyzeMemoryFootprint`, `analyzeAnimationHitches`, `analyzeHangs`, `compareTracesByPattern`, `detectLeaksInXCTest`, **`logShow` / `logStream`**) | **Never call `axiom_xclog_*`** (iOS Simulator/device-only) or `memorydetective`'s iOS-only `bootAndLaunchForLeakInvestigation` / `captureScenarioState` / `replayScenario`. |
| **Crash Symbolication & Triage** | `axiom_xcsym_*` (`axiom_xcsym_verify`, `axiom_xcsym_crash`, `axiom_xcsym_resolve`, `axiom_xcsym_triage`, `axiom_xcsym_anonymize`) | Honor partial-report exit codes `3`/`4`/`7`; route `hang_report` (exit `1`) to `memorydetective` `analyzeHangs`; map `MAP_JIT` PCs via X-Metal's JIT symbol table. |
| **Frame-Level GPU Draw/Shader Debugging** | `MTLCaptureManager` (`MTLCaptureDestination.gpuTraceDocument`, `--capture-frame`) → Xcode Metal Debugger | Neither `axiom_xcprof_*` nor `memorydetective` inspects individual draw calls or `MTL4ArgumentTable` slots. |
| **Liquid Glass UI Craft & Audits** | `impeccable` (`impeccable context`, `craft-floor.md`, `Operate` vs `Experience`) + Axiom (`axiom-design--liquid-glass`, `axiom-macos--*`, `source:"apple"` docs, `liquid-glass-auditor`, `swiftui-performance-analyzer`, `accessibility-auditor`) + `sosumi` HIG | Impeccable v4.12.0 ships no `macos.md`; always pair with Axiom macOS/Liquid Glass skills and read `craft-floor.md` before every UI edit. |
| **Background-Safe Native macOS GUI QA** | `cua-driver` (`health_report`, `check_permissions({prompt:false})`, `agent_display`, `launch_app`, `get_window_state`, `run_steps({observe:{}})`, `invoke_menu`, `verify_state`, `start_recording`/`stop_recording`) | Never use `mobilebuildmcp` `screenshot`/`snapshot_ui`, `open -a`, `osascript activate`, `cliclick`, or deprecated `get_accessibility_tree`/`replay_trajectory`/`install_ffmpeg`. |
| **Developer ID Signing & DMG Notarization** | `asc` (`asc auth status`, `asc doctor`, `asc xcode doctor`, `asc xcode archive`, `asc notarization submit\|log\|staple\|validate`, `asc signing run`) + `xcodebuild -exportArchive` (`method=developer-id`) + `hdiutil`/`codesign`/`spctl` | **`asc xcode export` lacks `developer-id`** (use `xcodebuild -exportArchive`); CDHash rule: staple `.dmg` directly (never staple a `.zip`; if ever shipping ZIP, staple `.app` first). Always confirm with user before mutating/notarizing. |
| **Clean-Room Homebrew XEX2 Inspection** | `pyghidra-mcp` (`import_binary`, `list_imports`, `disassemble`) | Strictly for clean-room homebrew/test XEX2 ABI & ordinal verification. |

**Verified High-Value Axiom Skills & Audit Agents:**
- Skills (`axiom_read_skill` with `sections`): `axiom-graphics--metal-migration`, `axiom-graphics--display-performance`, `axiom-graphics--hdr-color-ref`, `axiom-games--game-input`, `axiom-concurrency--swift-concurrency`, `axiom-swift--ownership-conventions`, `axiom-design--liquid-glass`, `axiom-macos--windows`, `axiom-macos--menus-and-commands`, `axiom-macos--settings`, `axiom-macos--direct-distribution`, `axiom-security--code-signing`.
- Audit Agents (`axiom_get_agent`): `build-fixer`, `test-failure-analyzer`, `concurrency-auditor`, `memory-auditor`, `crash-analyzer`, `liquid-glass-auditor`, `swiftui-performance-analyzer`, `accessibility-auditor`, `security-privacy-scanner`.

### 5.2 Terminal Sandbox Collisions & Safety Rules

| Blocked in Sandbox | Root Cause / Misleading Error | Mandatory Routing Fix |
| :--- | :--- | :--- |
| `xcrun metal` / `xcrun metallib` | Cryptex mount returns `EPERM` → misleading `"missing Metal Toolchain"` | **Never re-download MetalToolchain.** Compile `.metal` shaders via host-side `mobilebuildmcp` (`build_macos`) or standalone unsandboxed `xcrun metal`. |
| `xctrace` | Crashes (`NSCocoaErrorDomain 512`) writing `InstrumentsCLI` cache | Always invoke Instruments via host-side **`axiom_xcprof_*`** or **`memorydetective`**. |
| Bare `swift` CLI | `ModuleCache` write returns `EPERM` | Use **`mobilebuildmcp`** for Swift builds/tests; pass `CLANG_MODULE_CACHE_PATH=/tmp/clang-module-cache` for sandboxed `cmake`/`clang++`. |
| `asc` API / `security` / `codesign` | Keychain & HTTPS `api.appstoreconnect.apple.com` blocked | Preflight read-only (`asc auth status`, `asc doctor`, `ASC_READ_ONLY=1`); split chains and run **only** the single Keychain/Notary command with `BypassSandbox: true` after **explicit user confirmation**. |

---

## 6. Language, API & Coding Standards

### 6.1 C++23 & ARM64 JIT (`src/`, `include/xmetal/`)
- **Compiler & Warnings:** Apple Clang `21.0.0`, `-std=c++23`, `libc++`, `arm64`, `MACOSX_DEPLOYMENT_TARGET=27.0`. Enforce **`-Wall -Wextra -Werror`** strictly on `xmetal-*` targets (isolated from `third_party/` submodules).
- **Structure & Telemetry:** `#pragma once`, `<xmetal/<mod>/...>` public headers, `xmetal::<mod>` namespaces, `alignas(128)` for hot cross-thread state (`PPCContext`, LL/SC granules, SPSC rings), `os_log_create("com.xmetal.emulator", ...)` + `os_signpost`.
- **ARM64 JIT Register Contract:** Pin `x19 = PPCContext*`, `x20 = virtual_membase`, `x21 = physicalRAMBackingRW`, `x22 = dirty_pages[131072]`, `x23 = indirection_table_base`; `x16`/`x17` = short-lived translation/dirty/thunk scratch; **`x18` FORBIDDEN** (Darwin platform register); preserve `x29`/`x30`/`sp` frame chains at thunks for Instruments/`xcsym`; use full `v0`–`v31` NEON pool; emit guest `str` **strictly before** `strb wzr, [x22, x16]`.

### 6.2 Objective-C++23 & Metal 4.1 (`src/gpu/metal4/`, `src/hid/`)
- Thin `.mm` wrappers with zero per-frame Obj-C allocations in steady-state draw submission (ARC disabled on Metal 4 hot encoder paths or tightly scoped `@autoreleasepool`).
- Assert `[device supportsFamily:MTLGPUFamilyApple9] && [device supportsFamily:MTLGPUFamilyMetal4]` at startup; dynamically gate `Apple10`/`Apple11` (`MTLTensor` FP8/FP4).
- Wrap `physicalRAMBackingRW` with `MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked`; route all GPU hazards through `Metal4BarrierTracker` (`barrierAfterQueueStages:beforeStages:visibilityOptions:`, `barrierAfterStages:beforeQueueStages:visibilityOptions:`, `barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:` with `MTL4VisibilityOptionNone`, `Device`, or `ResourceAlias`).
- Verified Metal 4 presentation sequence inside `CAMetalDisplayLink`: `queue.waitForDrawable(drawable)` → `queue.commit([cmdBuf], count: 1, options: opts)` → `queue.signalDrawable(drawable)` → `drawable.present(atTime: update.targetPresentationTimestamp)`.

### 6.3 MSL 4.1 (`shaders/`, `xmetal-gpu-ucode`) & Swift 6.4.2 (`app/`)
- **MSL 4.1:** `MTL_LANGUAGE_REVISION = Metal41` (`MTLLanguageVersion4_1`), `METAL_LIBRARY_FILE_BASE = XMetalShaders`, **`MTL_MATH_MODE = SAFE`** (`MTLMathModeSafe` — preserves Xbox 360 NaN/`0*Inf` idioms), `preserveInvariance = YES`, Metal 4.1 `floatingPointConversionRoundingMode`.
- **Swift `6.4.2`:** `SWIFT_VERSION = 6.0` (strict concurrency), **`SWIFT_APPROACHABLE_CONCURRENCY = YES`**, **`SWIFT_DEFAULT_ACTOR_ISOLATION = MainActor`**, `SWIFT_OBJC_INTEROP_MODE = objcxx`, `@concurrent` for off-main I/O/library scanning. Cross `XMetalBridge` exclusively via `Span`/`MutableSpan`/`RawSpan`, `~Copyable` RAII handles, `InlineArray`, and `@c` (SE-0495) callbacks.

### 6.4 License & Embedded LGPL-2.1 `.dylib` Rule
- All clean-room X-Metal source code is **BSD-3-Clause**.
- LGPL-2.1 submodules (`third_party/libmspack`, minimal XMA/XMA2-only `third_party/ffmpeg-xma`) compile strictly as embedded `.dylib`s in `X-Metal.app/Contents/Frameworks/` (`@rpath`, `LD_RUNPATH_SEARCH_PATHS = ["$(inherited)", "@executable_path/../Frameworks"]`). Whenever Hardened Runtime Library Validation is active, `X-Metal.app` and every embedded `.dylib` MUST share the **same Team ID** (local **Apple Development** cert in Phases 0–8; **Developer ID Application + `--timestamp`** in Phase 9); pure ad-hoc (`-`) signing is only a local fallback for non-Hardened-Runtime `Debug` builds when no Apple Development cert is installed, and Library Validation is never disabled on Hardened Runtime or Release builds.

---

## 7. Verification Gates, `games/` Harness & Git / Swarm Protocol

### 7.1 Strict Definition of Done (Every Task)

1. **Core Build:** `CLANG_MODULE_CACHE_PATH=/tmp/clang-module-cache cmake --build --preset macos-arm64-debug` succeeds with zero warnings under `-Wall -Wextra -Werror` in `src/` (also verify `macos-arm64-profile` for perf/profiling changes).
2. **Unit Tests:** `ctest --preset macos-arm64-debug --output-on-failure` (`xmetal-tests`) passes 100%.
3. **App / Shader / Bridge Changes:** Whenever `app/`, `shaders/`, `include/xmetal/bridge/`, or `project.yml` changes, run `xcodegen generate` (if `project.yml` changed) + `mobilebuildmcp` `build_macos` & `test_macos` (`XMetalAppTests`).
4. **`games/` & `SystemUpdate/` Regression Gate (Phases 1+):** Run the phase-appropriate read-only `xmetal-cli --games-dir ./games --smoke` check (`--full` at phase boundaries), plus optional `--system-update-dir ./SystemUpdate` when changing VFS/STFS/PIRS/XEX2/ordinal loaders.
5. **Hygiene:** Run `./scripts/lint.sh` and confirm `games/` and `SystemUpdate/` remain ignored & unmodified, `.local-baselines/` remains ignored, and none are bundled into `X-Metal.app`.

### 7.2 Read-Only `games/` & `SystemUpdate/` Compatibility Harness

```bash
# Per-task fast regression check (Phases 1+):
./build/macos-arm64-debug/bin/xmetal-cli --games-dir ./games --stage <stage> --smoke --baseline-dir ./.local-baselines

# Phase-boundary full regression & soak check (Profile build):
./build/macos-arm64-profile/bin/xmetal-cli --games-dir ./games --stage <stage> --full --baseline-dir ./.local-baselines --report-json ./.local-baselines/report.json

# Optional Phase 1+ retail STFS/PIRS & broad XEX2/DLL validation (strictly read-only):
./build/macos-arm64-debug/bin/xmetal-cli --system-update-dir ./SystemUpdate --stage vfs-xex --smoke --baseline-dir ./.local-baselines
```

- **Optional Runtime System Assets:** Core HLE (`xboxkrnl`/`xam`) is 100% clean-room and boots titles with zero proprietary firmware required. X-Metal also supports optional read-only mounting of user-supplied system assets (e.g., `XenonSCLatin.xtt` system font, `FFFE07DF*` avatar/UI packages, or opt-in `dash.xex` bring-up testing) without ever requiring or shipping them.

| Stage | Phase | Verifies Across Every Auto-Discovered Title in `games/` (Read-Only; Anchored on Halo 4 Disc 1 XGD3 `0x02080000`) |
| :--- | :---: | :--- |
| `vfs-xex` | P1 | Container & GDFX partition probe (XGD3 `0x02080000`, XGD2 `0x0FD90000`, XISO `0x0`), AES-128-CBC + LZX `default.xex` load, ordinal inventory. |
| `ppc-scan` | P2 | Static `.pdata` PPC64/VMX128 decode, HIR lower, and Tier-1 `MAP_JIT` compile (zero unimplemented opcodes). |
| `kernel-boot` | P3 | Headless bring-up (`--gpu=null --audio=null`), 6-thread `r13` KPCR setup, VFS reads, `VdSwap` reachability, missing-ordinal report. |
| `shader-sweep` | P4 | Live Metal 4.1 UCODE → SSA IR → MSL 4.1 via `MTL4Compiler`, PSO compile P50/P99 latency & validation errors. |
| `frame-capture` | P5, P7 | Offscreen Metal 4.1 PNG/SSIM baselines, Tier-A TBDR vs Tier-B ROV escalation telemetry, Mesh shaders & `memexport`. |
| `audio-soak` | P6 | 320-context XMA/XMA2 decode stability, packet-straddle handling, AUHAL/SPSC underrun count. |
| `full-soak` | P8–P9 | Cold + warm boot (`.xmaot` + `MTL4Archive` + MetalFX 4.1 + 120 Hz VRR), frametime P50/P95/P99, hitches, RSS, `xcprof`/`memorydetective` gates. |

### 7.3 Git Policy & `/swarm` Multi-Agent Protocol

- **Conventional Commits (Local Only):** Commit at verified milestone boundaries only; **NEVER run `git push`** unless the user explicitly asks. Never stage `games/`, `SystemUpdate/`, `.local-baselines/`, `build/`, `.asc/artifacts/`, `*.iso`, `*.xex`, `*.lex`, `*.xzp`, `*.xtt`, `*.zar`, or `*.god`.

| Prefix | Usage & Valid Scopes (`base`, `memory`, `cpu-*`, `vfs`, `kernel`, `gpu-*`, `apu`, `hid`, `runtime`, `bridge`, `app`, `shaders`) |
| :--- | :--- |
| `feat(<scope>):` | New user-facing or subsystem capability (e.g., `feat(memory): implement 128 KiB 4 KiB dirty table`). |
| `fix(<scope>):` | Bug fix, accuracy fix, or memory/concurrency safety fix (e.g., `fix(gpu-metal4): add ResourceAlias barrier after memexport`). |
| `perf(<scope>):` | Measurable CPU/GPU/memory optimization verified by `axiom_xcprof_compare` or `memorydetective`. |
| `test(<scope>):` | Unit, integration, golden-PNG, or `cua-driver` test additions/updates. |
| `docs:` / `build:` | Architecture/plan/handbook docs (`docs:`) or CMake/XcodeGen/submodule/packaging changes (`build:`). |

- **Pre-Commit Verification Check:** Before every local commit, run `git status --ignored --short` to verify `games/` and `SystemUpdate/` remain ignored & unmodified and `.local-baselines/` remains ignored (and on app/entitlement edits, confirm `codesign -d --entitlements :-` reports only `com.apple.security.cs.allow-jit = true`).
- **`/swarm` Execution Pattern:** Assign strictly **disjoint file/module ownership** aligned to the 15 CMake targets, `shaders/`, `app/`, and `tests/` (never two authors editing the same file). Give parallel authors `workspace:"share"` and pair every coding wave with an independent **READ-ONLY verifier** (`workspace:"inherit"`) auditing builds, tests, SDK symbols, and invariants. On peer handoffs, `@mention` only the next acting peer (`@verifier` / `@author`); tag `@coordinator` only on final `[done]` delivery or genuine blockers.
