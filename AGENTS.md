# Xello — Agent Operational Handbook (`AGENTS.md`)

Canonical manual for Antigravity sessions & `/swarm` workers building **Xello** (`com.xello.emulator`, **BSD-3-Clause**): ground-up Xbox 360 emulator native to Apple Silicon, **macOS 27**, and **Metal 4.1**. Verified on Apple M6 (`macOS 27.2.1` `26B131`, `Xcode 27.2`, `MacOSX27.2.sdk`).

## 1. Identity, Platform Floor & Canonical Docs

| Property | Canonical Value |
| :--- | :--- |
| **Identity** | **Xello** · `com.xello.emulator` · **BSD-3-Clause** · `xello::*` (C++23) · `XelloApp` · `XelloBridge` · `XelloShaders.metallib` |
| **Hard Floor** | **macOS 27.0+** (`MACOSX_DEPLOYMENT_TARGET=27.0`), `arm64`, **`MTLGPUFamilyApple9`+ (M3–M6) + `MTLGPUFamilyMetal4`** |
| **Host / Tools** | Apple M6 (`2S+4P+6E`, 16 GiB UMA, 16 KiB page, 128 B line) · Clang `21.0.0`, Swift `6.4.2`, Metal `4.1`, CMake `4.5.1`, Ninja, `ccache`, XcodeGen `2.49.0`, `xcproject`, `swiftlint`, `asc`, `cua-driver` |

**Specs & Handbooks:** [REFERENCE_HANDBOOK.md](docs/REFERENCE_HANDBOOK.md) · [ARCHITECTURE.md](docs/ARCHITECTURE.md) · [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) · [PRODUCT.md](docs/PRODUCT.md) · [DESIGN.md](docs/DESIGN.md) · [THIRD_PARTY_LICENSES.md](packaging/THIRD_PARTY_LICENSES.md) · [playtest/README.md](tests/playtest/README.md) · [reference_specs/README.md](tests/playtest/reference_specs/README.md)
**8 Research Dossiers ([research/README.md](docs/research/README.md)):** [1:xenia-canary](docs/research/xenia-canary.md) · [2:rexglue-sdk](docs/research/rexglue-sdk.md) · [3:apple-macos27-metal41](docs/research/apple-macos27-metal41.md) · [4:antigravity-apple-tooling](docs/research/antigravity-apple-tooling.md) · [5:xbox360-ecosystem-survey](docs/research/xbox360-ecosystem-survey.md) · [6:xbox360-hardware-and-dev-docs](docs/research/xbox360-hardware-and-dev-docs.md) · [7:ppc-to-arm64-translation](docs/research/ppc-to-arm64-translation.md) · [8:xbox360-d3d9-to-metal41](docs/research/xbox360-d3d9-to-metal41.md)
**Audits (`docs/audits/`):** [tooling-workflow](docs/audits/audit-tooling-workflow.md) · [cpu-memory](docs/audits/audit-cpu-memory.md) · [gpu-metal4](docs/audits/audit-gpu-metal4.md) · [kernel-vfs-apu-hid](docs/audits/audit-kernel-vfs-apu-hid.md) · [app-bridge](docs/audits/audit-app-bridge.md)
**Local SDK:** `/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/` (`Metal/MTL4*.h`, `MetalFX/MTL4FX*.h`, `GameController/`, `AudioToolbox/AudioWorkInterval.h`) & Xcode `AdditionalDocumentation/`.

## 2. Locked-In ADRs (1–5), Hardware Tiers & Module DAG

- **ADR-1 (License & LGPL-2.1):** Xello core is **BSD-3-Clause**. LGPL-2.1 deps (`libmspack`, minimal XMA/XMA2-only `ffmpeg-xma`) ship strictly as **embedded `.dylib`s** (`Xello.app/Contents/Frameworks/`, `@rpath`, Team-ID-matched signed; NEVER in `libxello_core.a`).
- **ADR-2 (Pinned Submodules):** All deps live under `third_party/`, isolated from `xello-*` warnings, 100% offline builds. Permissive static libs (`libxello_core.a`): `xbyak_aarch64` (**Apache-2.0**), `tlsf` (BSD-3-Clause), `zarchive` (**MIT-0**), `zstd` (BSD-3-Clause), `spdlog` (MIT), `tomlplusplus` (MIT), `catch2` (BSL-1.0, test-only).
- **ADR-3 (Hardware Floor & Tiers):** Assert `device.supportsFamily(.apple9) && device.supportsFamily(.metal4)` (`1009`+`5002`) at startup (Dynamic Caching, Mesh Shaders, `MTLLanguageVersion4_1`, `FEAT_LSE/LSE2/FRINTTS/FP16/CRC32`, 16 KiB pages, 128 B lines). Runtime-probe `Apple10`/`Apple11` (`MTLTensor` FP8/FP4), `hw.optional.arm.FEAT_AFP`, `FEAT_CSSC`, **`FEAT_RPRES`** (12-bit `FRECPE`/`FRSQRTE`), and `hw.nperflevels` (`2S+4P+6E` vs P+E).
- **ADR-4 (Identity & Signing):** `com.xello.emulator`; `app/Xello.entitlements` has **only** `com.apple.security.cs.allow-jit = true` (Hardened Runtime + Library Validation; no `app-sandbox`). Sign `Xello.app` + `Contents/Frameworks/*.dylib`s with **same Team ID** (Apple Development in dev; Developer ID + Notary DMG via `./scripts/package_dmg.sh`; ad-hoc `-` strictly fallback for non-HR Debug without cert).
- **ADR-5 (DoD, Git & Corpus):** Strict DoD (§7); local **Conventional Commits** only (**NEVER `git push`** unprompted). `games/` & `SystemUpdate/` are `.gitignore`d **READ-ONLY**; `.local-baselines/` is `.gitignore`d output written only by `xello-cli`.

**15 Acyclic Targets (`src/`):** `base` · `memory` (permanently-RW 512 MiB `physicalRAMBackingRW` zero-copy `MTLBuffer`, `4 GiB+16 KiB` VA, `mach_vm_remap` `0xA`/`0xC`, `+0x1000` `0xE`, 128 KiB dirty table+`FEAT_CRC32`, TLSF) · `cpu-hir` (→`base` ONLY) · `cpu-ppc` (→`hir+memory`, `alignas(128) PPCContext`) · `cpu-a64` (→`hir+ppc+memory`, ≤128 MiB `MAP_JIT`, NEON VMX128, 128 B LL/SC) · `cpu-aot` (→`hir+ppc+a64`, E-core `.xlaot`) · `vfs` (XGD3/XGD2/XISO/`.zar`/STFS/GOD/SVOD) · `gpu-common` (`IGraphicsSystem`, PM4, Xenos math) · `gpu-ucode` (UCODE→SSA→MSL 4.1) · `gpu-metal4` (pure `MTL4*`, Two-Tier TBDR/ROV eDRAM, Mesh, `MTL4Archive`, `MTL4FX*`, EDR) · `apu` (100% C++23 AUHAL+`os_workgroup_t`+`AudioWorkIntervalCreate`+`vDSP`+SPSC+320-ctx XMA2) · `hid` (`GCController`/`GCDeviceHaptics`/`GCControllerHomeButtonSettingsManager`) · `kernel` (XEX2, `xboxkrnl`/`xam`/`xbdm`, `r13` KPCR) · `runtime` (`Emulator`, `profiles/`, `patches/`, playtest) · `bridge` (narrow C/C++23 bridge for Swift 6.4.2). Plus `xello-cli`, `xello-tests`, `XelloApp` (`app/`, `shaders/`, `project.yml`), `XelloAppTests` (`tests/integration/`).

## 3. Hard Non-Negotiable Rules ("Never Do This") & Copyleft Firewall

| Category | Strictly Forbidden | Mandatory Alternative |
| :--- | :--- | :--- |
| **Deprecated Metal** | `MTLStorageModeManaged`, `didModifyRange:`, `synchronizeResource:`, `Depth24Unorm_Stencil8`, `X24_Stencil8`, `MTLGPUFamilyMac2`/`Common*`, `MTLStoreActionOptions`, `drawPatches:`, `setTessellationFactorBuffer:` | `Shared`/`Private`/`Memoryless`, `Depth32Float_Stencil8` (+`20e4`), `Apple9`++`Metal4`, `MTL4MeshRenderPipelineDescriptor`. |
| **Plist / Entitlements** | `GCSupportsGameMode`, `NSSupportsAutomaticGraphicsSwitching`, `allow-unsigned-executable-memory`, `disable-library-validation`, `device.usb`, `app-sandbox = true` | `LSSupportsGameMode=YES`, `LSApplicationCategoryType=public.app-category.games`, `allow-jit=true` ONLY, Library Validation on. |
| **UMA & RT Audio** | `mprotect`/`mach_vm_protect` on `physicalRAMBackingRW` or 16 KiB writewatch; ANY Swift/Obj-C/alloc/mutex on AUHAL IOProc or `AudioWorkInterval` RT thread | Permanently-RW 512 MiB backing + 128 KiB dirty table (`strb wzr` after store) + `FEAT_CRC32`; 100% pure C++23 AUHAL + SPSC + `vDSP`. |
| **Banned Tech & HW** | MoltenVK, SPIR-V/SPIRV-Cross, DXIL/`libmetalirconverter`, private AIR; SME/SME2 in JIT; `FEAT_JSCVT`; Rosetta TSO; touching **`x18`**; `swift-mlx` on hot path; Homebrew LLVM `libc++` | Direct UCODE→SSA→MSL 4.1 (`MTL4Compiler`); NEON VMX128; `FEAT_FRINTTS`; relaxed ARM64+`DMB`/`ISB`; Apple Clang 21 only; isolate opt-in `swift-mlx` via `WiredMemoryManager.shared`+`WiredMemoryTicket.withWiredLimit`. |
| **Glass & DAG** | `NSGlassEffectView`/`.glassEffect()` mounted in unpaused gameplay; CPU DAG cycles; Metal/Audio/HID headers in `kernel`/`cpu-*`; templates in `XelloBridge` | Unmount ALL glass in active `Experience` mode (0% GPU); cross subsystems only via `IGraphicsSystem`, `IAudioSystem`, `IInputSystem`, `XelloBridge`. |
| **Corpus & Clean-Room** | Modifying/committing/hardcoding/bundling `games/` or `SystemUpdate/`; reversing `SystemUpdate/`; editing/committing/bundling `.local-baselines/`; leaked XDK/CPU keys/KV/NAND/BIOS; unprompted `git push` | `games/` & `SystemUpdate/` `.gitignore`d **READ-ONLY** (core HLE needs 0 firmware; public XEX2 keys allowed); `.local-baselines/` written only by `xello-cli`. |
| **Copyleft Firewall** | **NO CODE COPYING** from `GPL-2.0` (`xenon`, `xenra`/`xemu`, `RPCS3`, `Dolphin`, `QEMU`, `SheepShaver`, `PearPC`), `MPL-2.0` (`Cemu`), `AGPL-3.0` (`Xendroid+`), `GPL-3.0` (`Velocity`, `DingusPPC`, `Darling`), or binary-only (`X360 Mobile`, Rosetta 1/2) | 100% clean-room BSD-3-Clause code; conceptual invariants only ([research/README.md §4](docs/research/README.md#4-strict-clean-room--spdx-licensing-governance)). |

## 4. 20 Verified Apple M6 / macOS 27.2.1 / Metal 4.1 (`AGX G18G`) & Xenon/Xenos Pitfalls

Verified live on M6 ([REFERENCE_HANDBOOK.md §2](docs/REFERENCE_HANDBOOK.md#2-verified-live-apple-m6--macos-2721--metal-41-agx-g18g-engineering-field-notes)):

| # | Verified Pitfall | Mandatory Fix |
| :-: | :--- | :--- |
| **1** | `MTL4PipelineDataSetSerializer` fails silently if `CaptureDescriptors` OR'd with `CaptureBinaries`. | Use `MTL4PipelineDataSetSerializerConfigurationCaptureBinaries` **only**. |
| **2** | `makeArchive(url:)` / `newArchiveWithURL:` breaks under `MTL_SHADER_VALIDATION=1`. | Guard archive-reload tests with `MTL_SHADER_VALIDATION != "1"`; fallback to `MTL4Compiler`. |
| **3** | `MTL_SHADER_VALIDATION`, `MTL_DEBUG_LAYER`, or `METAL_CAPTURE_ENABLED` slows MetalFX/PSOs ~12×. | Never run ms KPI gates under Metal instrumentation; auto-guard strict ms assertions. |
| **4** | `AGX G18G` rejects/warns non-void VS return on `rasterizationEnabled=NO` `memexport` PSOs. | Emit `vertex void xenos_vs_memexport_main(...)` when `rasterization_enabled == false`. |
| **5** | Xenos 8-bit ALU source swizzles are **additive** `(lane_i - i) & 3` (`.xyzw=0x00`, `.xxxx=0x6C`). | Always build swizzles via `EncodeAluSwizzle()`. |
| **6** | Single-encode `MTL4CommandBuffer` microbenchmarks drop M6 GPU to idle DVFS (2–3× slower). | Warm up ≥4 commits × 8 encodes; time ≥4 batched encodes per buffer (divide by batch). |
| **7** | Beta docs cite `.scrollExtensionMode` & `glassEffect(_:in:isEnabled:)` — absent in `MacOSX27.2.sdk`! | Use verified SDK symbols only (`.backgroundExtensionEffect()`, `.scrollEdgeEffectStyle`, `.glassEffect(_:in:)`, `GlassEffectContainer`, `NSGlassEffectView`). |
| **8** | macOS 27 DER-only entitlements break legacy `codesign -d --entitlements :-`. | Always run **`codesign -d --entitlements - <Xello.app>`** matching `[Bool] true` or `<true/>`. |
| **9** | Wall-clock `sleep_until` audio pumps drift against the 48 kHz DAC crystal. | Crystal-lock 256-sample XAudio2 pump to AUHAL atomic `frames_rendered()` in `os_workgroup_t`. |
| **10** | SwiftPM rejects `.cxx23`; sandboxed `clang++` needs writable module cache. | Use `cxxLanguageStandard: .cxx2b`; `CLANG_MODULE_CACHE_PATH=/tmp/clang-module-cache` (in `CMakePresets.json`). |
| **11** | M3–M6 `DCZID_EL0.BS = 4` zeroes **64 B** per `DC ZVA` despite 128 B cache lines. | Emit `128 / (4 << DCZID_EL0.BS)` (2× 64 B) `DC ZVA` for `dcbz`/`dcbz128` + dirty mark. |
| **12** | M6 **`FEAT_RPRES = 1`** stays 8-bit unless **`FPCR.AH = 1`** (`FEAT_AFP`)! | Gate 1-op 12b `FRECPE`/`FRSQRTE` on `feat_rpres && feat_afp` + `FPCR.AH = 1` (M3 fallback). |
| **13** | `SQ_TEX_3` bit 0 is `num_format` (`[11:0]` shifts swizzles by 1b, killing Red!). | Decode `swizzle` `words[3][12:1]`, filters `words[3][27:19]`, `mip_min/max` `words[4][5:2]/[9:6]`. |
| **14** | `k_2_10_10_10[_FLOAT]_AS_16_16_16_16` (`10`/`12`) as 64-bpp causes 2× ROV corruption. | `10` & `12` are **32-bpp** in eDRAM (**only** `5`, `7`, `15` are 64-bpp). |
| **15** | Wrapped `d3d9.lib` 64-dword `VdSwap` slots leave stale packets in `+0x40..+0xFC`. | Unconditionally NOP-fill (`0x80000000`) all 48 trailing dwords (`+0x40..+0xFC`) in `VdSwap`. |
| **16** | `TBZ`/`TBNZ` (±32 KiB) overflows before 512 KiB `CBZ`/`B.cond` (`xbyak` `bad err=3`). | Gate `TBZ`/`TBNZ` on dedicated **24 KiB** `use_long_tbz_branches_` threshold. |
| **17** | Round-trip test helpers mask bit shifts; 2-swap probes miss post-load logos/flickers. | Anchor tests to **raw XDK hex**; bisect via `--playtest-ab-tier-a`; probe `45/95/145` swaps + `read_file` PNGs. |
| **18** | 64-bit `CR0` (`Rc=1`) breaks `MSR[SF]=0` `subf.` clamps (`0x00000000FFFFFFFF` → `GT`). | `Rc=1` (`CR0`) compares **signed low-32 `result[32:63]`** vs `0`; `OE=1` (`XER.OV`) & `XER.CA` use 32-bit! |
| **19** | Inverted Xenos CF `AddressingMode` `w1[11]` skips `oPos.w=1` (crushes *RE5* sprites). | CF `w1` bit 11 is **`0 = kAbsolute, 1 = kRelative`**. |
| **20** | Full-base `MmQueryAllocationSize(ptr)` breaks RAGE sub-allocator (*MCLA*). | Return remaining page-aligned bytes from `ptr` to end: **`(end_page - query_page) << page_shift`**. |

## 5. Exact Build, Test, Lint, Hygiene, Coverage & Release Commands

```bash
# Core Build & CTest (CLANG_MODULE_CACHE_PATH embedded in CMakePresets.json base preset)
cmake --preset macos-arm64-debug && cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --output-on-failure
# Presets: macos-arm64-{debug,profile,release,asan,tsan,coverage}

# Live Host Metal 4.1 C++ Unit Tests (sandboxed ctest skips live GPU tests!)
XELLO_REQUIRE_GPU=1 ./build/macos-arm64-debug/bin/xello-tests "[gpu][metal4]"

# Hygiene, Strict Parallel Lint, Isolated Coverage & Milestone DoD Orchestrator
./scripts/check_hygiene.sh                          # <2s gate (AGENTS <=19.5KiB, SPDX, CVars, links, plists, LGPL)
./scripts/lint.sh [--changed|--fix|--include-mm|--check-shaders]
./scripts/coverage.sh "[cpu][a64]" src/cpu/a64      # isolated /tmp build + llvm-cov (auto-cleaned)
./scripts/verify_milestone.sh --quick               # or --full / --host-gpu

# Xcode Bridge, GUI QA & Release DMG Pipeline
xcodegen generate                                   # after project.yml edits
./scripts/build_core_for_xcode.sh Debug             # Debug|Profile|Release -> build/xcode_staged/${CONFIGURATION}/
./tests/ui/run_cua_qa.sh --dry-run
./scripts/package_dmg.sh --dry-run                  # --preflight-only | --execute --team-id <TEAM_ID> (confirm first!)
codesign -d --entitlements - <Xello.app>            # assert ONLY allow-jit = true
```

- **`mobilebuildmcp`:** Call `session_show_defaults` standalone first, then `session_set_defaults({projectPath:"<REPO_ROOT>/Xello.xcodeproj", scheme:"XelloApp", configuration:"Debug", arch:"arm64", bundleId:"com.xello.emulator", persist:true})`, then `build_macos` / **solo** `test_macos`.

## 6. Antigravity MCP Routing & Terminal Sandbox Rules

| Task | Use Tool / Skill | Rule / Never Use |
| :--- | :--- | :--- |
| **Apple APIs / HIG** | `sosumi` + local `MacOSX27.2.sdk` headers | Never guess OS 26/27 symbols. |
| **Audits / `.xcodeproj`** | `axiom` (`axiom_search_skills`, sectioned `axiom_read_skill`, `axiom_get_agent`) + `xcproject inspect` | Never pass `full: true` on large skills. |
| **3rd-Party C++/CMake** | `context7_context7` (`resolve-library-id` → `query-docs`) | Never send proprietary code/keys. |
| **App / Shaders / XCTest** | `mobilebuildmcp` (`build_macos`, `test_macos`, `get_coverage_report`) | Never call `screenshot`/`snapshot_ui`/`debugging`. |
| **LLDB / `MAP_JIT`** | `lldb-mcp` + Xello JIT PC symbol table | Never use `mobilebuildmcp` `debugging`. |
| **CPU / Audio Profile** | `axiom_xcprof_*` (`record`, `analyze`, `compare`) on `Profile` | Never run raw `xctrace` in sandbox (`512` crash). |
| **Memory / Hangs / Logs** | `memorydetective` (`captureMemgraph` w/ `MallocStackLogging=1`, `analyzeHangs`, `logShow`) | Never call `axiom_xclog_*` (iOS-only). |
| **Crashes & GPU Draws** | `axiom_xcsym_*` (crashes) · `MTLCaptureManager` `.gputrace` (draws) | Route hangs (exit 1) to `memorydetective` `analyzeHangs`. |
| **UI Craft & GUI QA** | `impeccable` (`craft-floor.md`) + Axiom Liquid Glass · `cua-driver` (`agent_display`, `run_steps`) | Never use `open -a`, `osascript activate`, `cliclick`. |
| **Release & XEX2** | `asc` + `xcodebuild -exportArchive` (`developer-id`) · `pyghidra-mcp` | `asc xcode export` lacks `developer-id`; staple `.dmg`. |

**Sandbox Collisions:** `xcrun metal` Cryptex `EPERM` → `mobilebuildmcp` (never re-download MetalToolchain). `xctrace` → `axiom_xcprof_*`/`memorydetective`. Bare `swift` ModuleCache `EPERM` → `mobilebuildmcp`. Keychain/Notary (`asc`/`security`/`codesign`) → split chains; run ONLY the single Keychain/Notary call with `BypassSandbox: true` after explicit user confirmation.

## 7. Coding Standards, DoD, Playtesting & `/swarm` Protocol

- **C++23 / JIT / Metal 4.1 / Swift 6.4.2:** Apple Clang 21, `-std=c++23`, `-Wall -Wextra -Werror` on `xello-*`; `#pragma once`; `alignas(128)` cross-thread state; `os_log`/`os_signpost`. **JIT & Xenon:** `x19=PPCContext*`, `x20=virtual_membase`, `x21=physicalRAMBackingRW`, `x22=dirty_pages[131072]`, `x23=indirection_table`, `x16`/`x17` scratch, **`x18` FORBIDDEN**, preserve `x29`/`x30`/`sp`, emit guest `str` **before** `strb wzr,[x22,x16]`; `MSR[SF]=0` 32b `CR0`/`XER.OV`/`XER.CA`; `vpkd3d128`=`3.0f` bias (`w3`/`w2..3`), `vupkd3d128` (`[20:18]` `d3d_type`, `w3`/`w2..3`, BE halfwords)=**`1.0f` (`0x3F800000`) unsigned** (`D3DCOLOR`/`NORMPACKED32.W`/`UINT_2_10_10_10`/`USHORT2/4`) & `3.0f` signed ONLY; `vpermwi128`=`raw[8:6]+raw[20:16]`. **Metal 4:** 0 steady-state Obj-C allocs; `Metal4BarrierTracker`; `waitForDrawable`→`commit`→`signalDrawable`→`present(atTime:)`; MSL `MTLLanguageVersion4_1`, `MTL_MATH_MODE=SAFE`, `TowardZero`, `preserveInvariance=YES`. **Swift:** `SWIFT_VERSION=6.0`, `SWIFT_APPROACHABLE_CONCURRENCY=YES`, `MainActor`, `XelloBridge` via `Span`/`~Copyable`/`InlineArray`/`@c`.
- **Definition of Done:** (1) `./scripts/check_hygiene.sh`; (2) CMake Debug (+ Profile for perf) 0 warnings; (3) `ctest` 100% (+ host `XELLO_REQUIRE_GPU=1` for GPU edits); (4) `mobilebuildmcp` `build_macos` & solo `test_macos` for `app/`/`shaders/`/`bridge/`/`project.yml`; (5) `./scripts/lint.sh`; (6) read-only `xello-cli --games-dir ./games --stage <stage> --smoke` (`--full` at milestones; stages: `vfs-xex`, `ppc-scan`, `kernel-boot`, `shader-sweep`, `frame-capture`, `audio-soak`, `gpu-accuracy`, `full-soak`, `playtest`; optional `--system-update-dir ./SystemUpdate`).
- **Playtesting & Real-Hardware Loop:** Retail Xbox 360 hardware (`tests/playtest/reference_specs/<TITLE_ID>.reference.toml`) is **Tier-1 ground truth** (peer emulators are Tier-2 diagnostics only). Run `xello-cli --stage=playtest` with `deep_boot_progression.playtest.toml` (`45/95/145` swaps + `read_file` PNGs), `--playtest-ref-spec=...`, `--playtest-ab-tier-a` (10s `auto` vs `tier_a` `CompareTierFrames()` bisect), and `--playtest-capture-gputrace-on-error`; diff with `./scripts/diff_playtest.py <base> <cand> --markdown --fail-on-regression`. Expand new games per [reference_specs/README.md](tests/playtest/reference_specs/README.md).
- **Git (Local Only):** Conventional Commits (`feat|fix|perf|test|docs|build(<scope>): ...`); **NEVER `git push`** unprompted; run `git status --ignored --short` & `codesign -d --entitlements -` pre-commit.
- **`/swarm` Isolation:** (1) Strictly **disjoint file/target ownership** (`workspace:"inherit"` when disjoint, `"share"` for overlapping edits) + READ-ONLY verifier; (2) **NEVER share `build/macos-arm64-*` concurrently** — parallel builders MUST use a private `/tmp/xello_<worker>_build` (`CCACHE_DIR="$PWD/build/.ccache"`, `CLANG_MODULE_CACHE_PATH=/tmp/clang-module-cache`) and **`rm -rf` it before `[done]`**; (3) Roster names **≤ 24 chars**; run `test_macos` solo; verify host GPU tests with `XELLO_REQUIRE_GPU=1`; (4) Peer handoffs `@mention` only next peer; tag `@coordinator [done]` on delivery or blockers.
