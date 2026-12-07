# Xello — Agent Operational Handbook (`AGENTS.md`)

Manual for Antigravity & `/swarm` building **Xello** (`com.xello.emulator`, **BSD-3-Clause**): Apple Silicon Xbox 360 emulator on **macOS 27.2.1** (`26B131`, `Xcode 27.2`, **Metal 4.1**).

## 1. Identity, Platform Floor & Canonical Docs

| Property | Canonical Value |
| :--- | :--- |
| **Identity** | **Xello** · `com.xello.emulator` · **BSD-3-Clause** · `xello::*` (C++23) · `XelloApp` · `XelloBridge` · `XelloShaders.metallib` |
| **Hard Floor** | **macOS 27.0+** (`MACOSX_DEPLOYMENT_TARGET=27.0`), `arm64`, **`MTLGPUFamilyApple9`+ (M3–M6) + `MTLGPUFamilyMetal4`** |
| **Host/Tools** | Apple M6 (`2S+4P+6E`, 16 GiB UMA, 16 KiB/128 B) · Clang 21, Swift 6.4.2, Metal 4.1, CMake 4.5, Ninja, `ccache`, XcodeGen, `xcproject`, `swiftlint`, `asc`, `cua-driver` |

**Specs & Handbooks:** [REFERENCE_HANDBOOK.md](docs/REFERENCE_HANDBOOK.md) · [ARCHITECTURE.md](docs/ARCHITECTURE.md) · [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) · [PRODUCT.md](docs/PRODUCT.md) · [DESIGN.md](docs/DESIGN.md) · [THIRD_PARTY_LICENSES.md](packaging/THIRD_PARTY_LICENSES.md) · [playtest](tests/playtest/README.md) · [reference_specs](tests/playtest/reference_specs/README.md) · [hw_fixtures](tests/hw_fixtures/README.md)
**8 Research Dossiers ([research/README.md](docs/research/README.md)):** [1:xenia-canary](docs/research/xenia-canary.md) · [2:rexglue-sdk](docs/research/rexglue-sdk.md) · [3:apple-macos27-metal41](docs/research/apple-macos27-metal41.md) · [4:antigravity-apple-tooling](docs/research/antigravity-apple-tooling.md) · [5:xbox360-ecosystem-survey](docs/research/xbox360-ecosystem-survey.md) · [6:xbox360-hardware-and-dev-docs](docs/research/xbox360-hardware-and-dev-docs.md) · [7:ppc-to-arm64-translation](docs/research/ppc-to-arm64-translation.md) · [8:xbox360-d3d9-to-metal41](docs/research/xbox360-d3d9-to-metal41.md)
**Audits ([audits/README.md](docs/audits/README.md)):** [sprint15-031e972](docs/audits/audit-sprint15-031e972.md) (latest; 15 audits indexed)
**SDK:** `MacOSX.sdk/.../Frameworks/` (`MTL4*.h`, `MTL4FX*.h`, `GameController/`, `AudioWorkInterval.h`) & `AdditionalDocumentation/`.

## 2. Locked-In ADRs (1–5), Hardware Tiers & Module DAG

- **ADR-1 (LGPL-2.1):** Core is **BSD-3-Clause**. LGPL-2.1 (`libmspack`, XMA-only `ffmpeg-xma`) ship only as embedded `.dylib`s (`Contents/Frameworks/`, `@rpath`, Team-ID signed; NEVER in `libxello_core.a`).
- **ADR-2 (Submodules):** `third_party/`, warning-isolated, offline. Static: `xbyak_aarch64` (Apache-2.0), `tlsf`/`zstd` (BSD-3), `zarchive` (MIT-0), `spdlog`/`tomlplusplus` (MIT), `catch2` (BSL-1.0, tests).
- **ADR-3 (HW Floor & Tiers):** Assert `.apple9 && .metal4` (`1009`+`5002`) at startup (Dynamic Caching, Mesh, `MTLLanguageVersion4_1`, `FEAT_LSE/LSE2/FRINTTS/FP16/CRC32`, 16 KiB pages, 128 B lines). Probe `Apple10`/`Apple11` (`MTLTensor` FP8/FP4), `FEAT_AFP`, `FEAT_CSSC`, **`FEAT_RPRES`** (12b `FRECPE`/`FRSQRTE`), `hw.nperflevels` (`2S+4P+6E` vs P+E).
- **ADR-4 (Signing):** `com.xello.emulator`; `app/Xello.entitlements` has **only** `com.apple.security.cs.allow-jit = true` (Hardened Runtime + Library Validation; no `app-sandbox`). Sign `Xello.app` + `Frameworks/*.dylib`s w/ same Team ID (`package_dmg.sh`; `-` only Debug).
- **ADR-5 (Git/Corpus):** DoD (§7); local **Conventional Commits** (**NEVER `git push`**). `games/` & `SystemUpdate/` `.gitignore`d **RO**; `.local-baselines/` via `xello-cli`.

**16 Acyclic Targets (`src/`):** `base` · `memory` (RW 512 MiB `physicalRAMBackingRW` zero-copy `MTLBuffer`, `4 GiB+16 KiB` VA, `mach_vm_remap` `0xA`/`0xC`, `+0x1000` `0xE`, 128 KiB dirty table+`FEAT_CRC32`, TLSF) · `cpu-hir` (→`base` ONLY) · `cpu-ppc` (→`hir+memory`, `alignas(128) PPCContext`) · `cpu-a64` (→`hir+ppc+memory`, ≤128 MiB `MAP_JIT` via `JitCodeWriter`, NEON VMX128, 128 B LL/SC) · `cpu-aot` (→`hir+ppc+a64`, E-core `.xlaot`) · `vfs` (XGD3/XGD2/XISO/`.zar`/STFS/GOD/SVOD) · `gpu-common` (`IGraphicsSystem`, PM4, Xenos math) · `gpu-ucode` (UCODE→SSA→MSL 4.1) · `gpu-metal4` (pure `MTL4*`, Two-Tier TBDR/ROV, Mesh, `MTL4Archive`, `MTL4FX*`, EDR) · `apu` (C++23 AUHAL+`os_workgroup_t`+`AudioWorkIntervalCreate`+`vDSP`+SPSC+320-ctx XMA2) · `hid` (`GCController`/`GCDeviceHaptics`/`GCControllerHomeButtonSettingsManager`) · `net` (`INetworkSystem`, Bonjour System Link) · `kernel` (XEX2, `xboxkrnl`/`xam`/`xbdm`, `r13` KPCR) · `runtime` (`Emulator`, `profiles/`, `patches/`, playtest) · `bridge` (C/C++23 Swift 6.4.2 bridge). Plus `xello-cli`, `xello-tests`, `XelloApp` (`app/`, `shaders/`, `project.yml`), `XelloAppTests` (`tests/integration/`).

## 3. Hard Non-Negotiable Rules ("Never Do This") & Copyleft Firewall

| Category | Strictly Forbidden | Mandatory Alternative |
| :--- | :--- | :--- |
| **Deprecated Metal** | `MTLStorageModeManaged`, `didModifyRange:`, `synchronizeResource:`, `Depth24Unorm_Stencil8`, `X24_Stencil8`, `MTLGPUFamilyMac2`/`Common*`, `MTLStoreActionOptions`, `drawPatches:`, `setTessellationFactorBuffer:` | `Shared`/`Private`/`Memoryless`, `Depth32Float_Stencil8` (+`20e4`), `Apple9`++`Metal4`, `MTL4MeshRenderPipelineDescriptor`. |
| **Plist / Entitlements** | `GCSupportsGameMode`, `NSSupportsAutomaticGraphicsSwitching`, `allow-unsigned-executable-memory`, `disable-library-validation`, `device.usb`, `app-sandbox = true` | `LSSupportsGameMode=YES`, `LSApplicationCategoryType=public.app-category.games`, `allow-jit=true` ONLY, Library Validation on. |
| **UMA & RT Audio** | `mprotect`/`mach_vm_protect` on `physicalRAMBackingRW` or 16 KiB writewatch; ANY Swift/Obj-C/alloc/mutex on AUHAL IOProc or `AudioWorkInterval` RT thread | Permanently-RW 512 MiB backing + 128 KiB dirty table (`strb wzr` after store) + `FEAT_CRC32`; 100% pure C++23 AUHAL + SPSC + `vDSP`. |
| **Banned Tech & HW** | MoltenVK, SPIR-V/SPIRV-Cross, DXIL/`libmetalirconverter`, private AIR; SME/SME2 in JIT; `FEAT_JSCVT`; Rosetta TSO; touching **`x18`**; `swift-mlx` on hot path; Homebrew LLVM `libc++` | Direct UCODE→SSA→MSL 4.1 (`MTL4Compiler`); NEON VMX128; `FEAT_FRINTTS`; relaxed ARM64+`DMB`/`ISB`; Apple Clang 21 only; isolate opt-in `swift-mlx` via `WiredMemoryManager.shared`+`WiredMemoryTicket.withWiredLimit`. |
| **Glass & DAG** | `NSGlassEffectView`/`.glassEffect()` unpaused; CPU DAG cycles; Metal/Audio/HID/Net in `kernel`/`cpu-*`; raw `pthread_jit_write_protect_np` outside `jit_code_writer.cc`; templates in `XelloBridge` | Unmount ALL glass in active `Experience` (0% GPU); use `I{Graphics,Audio,Input,Network}System`, `XelloBridge`. |
| **Raw Accuracy** | Hardcoded Title-ID workarounds/branches in C++/Obj-C++ core; per-game `profiles/` or `patches/` as first resort | Authentic title-agnostic Xenon/Xenos/kernel accuracy first; `profiles/*.toml` & `patches/` strictly last resort. |
| **Corpus/Clean-Room** | Modifying/committing/bundling `games/`, `SystemUpdate/`, `.local-baselines/`; reversing `SystemUpdate/`; leaked XDK/CPU keys/KV/NAND/BIOS; unprompted `git push` | `games/` & `SystemUpdate/` `.gitignore`d **RO** (0 firmware; public XEX2 keys ok); `.local-baselines/` via `xello-cli` only. |
| **Copyleft Firewall** | **NO CODE COPYING** from `GPL-2.0` (`xenon`, `xenra`/`xemu`, `RPCS3`, `Dolphin`, `QEMU`, `SheepShaver`, `PearPC`), `MPL-2.0` (`Cemu`), `AGPL-3.0` (`Xendroid+`), `GPL-3.0` (`Velocity`, `DingusPPC`, `Darling`), or binary-only (`X360 Mobile`, Rosetta 1/2) | 100% clean-room BSD-3-Clause code; conceptual invariants only ([research/README.md §4](docs/research/README.md#4-strict-clean-room--spdx-licensing-governance)). |

## 4. 48 Verified Apple M6 / macOS 27.2.1 / Metal 4.1 (`AGX G18G`) & Xenon/Xenos Pitfalls

Verified live on M6 ([REFERENCE_HANDBOOK.md §2](docs/REFERENCE_HANDBOOK.md#2-verified-live-apple-m6--macos-2721--metal-41-agx-g18g-engineering-field-notes)):

| # | Verified Pitfall | Mandatory Fix |
| :-: | :--- | :--- |
| **1–3** | `MTL4PipelineDataSetSerializer` fails w/ `CaptureDescriptors`; `makeArchive`/MetalFX (~12×) break w/ `MTL_SHADER_VALIDATION=1`. | `CaptureBinaries` only; guard archive/ms KPIs vs `MTL_SHADER_VALIDATION`/`MTL_DEBUG_LAYER`/`METAL_CAPTURE_ENABLED`. |
| **4–6** | `AGX G18G` rejects non-void VS w/ `rasterizationEnabled=NO` `memexport`; ALU swizzles `(lane_i-i)&3`; single-encode drops DVFS. | Emit `vertex void xenos_vs_memexport_main`; `EncodeAluSwizzle()` (`.xyzw=0x00`, `.xxxx=0x6C`); warmup ≥4×8, batch ≥4. |
| **7–8** | Beta docs cite absent `.scrollExtensionMode`/`glassEffect(_:in:isEnabled:)`; macOS 27 DER breaks `codesign --entitlements :-`. | Use `.backgroundExtensionEffect()`, `.scrollEdgeEffectStyle`, `.glassEffect(_:in:)`; `codesign -d --entitlements -`. |
| **9–10** | Wall-clock audio drifts vs 48 kHz DAC; SwiftPM rejects `.cxx23`; sandboxed `clang++` needs writable module cache. | Lock 256-sample pump to AUHAL `frames_rendered()` in `os_workgroup_t`; `.cxx2b`, `CLANG_MODULE_CACHE_PATH=/tmp/clang-module-cache`. |
| **11–12** | M3–M6 `DCZID_EL0.BS=4` zeroes 64 B/op; M6 `FEAT_RPRES=1` stays 8b unless `FPCR.AH=1` (`VSCR.NJ=0` keeps `AH=0`). | Emit `128/(4<<BS)` (2×64 B) `DC ZVA`+dirty mark; gate 12b `FRECPE`/`FRSQRTE` on `rpres&&afp`+`FPCR.AH=1` (1-NR if `NJ=0`). |
| **13–14** | `SQ_TEX_3` bit 0 is `num_format` (`[11:0]` kills Red!); eDRAM `10`/`12` (`AS_16_16_16_16`) as 64-bpp corrupts ROV 2×. | Decode `swizzle [12:1]`, filters `[27:19]`, `mip [5:2]/[9:6]`; `10`/`12` are **32-bpp** (only `5`,`7`,`15` 64-bpp). |
| **15–16** | Wrapped `VdSwap` 64-dw slots leave stale `+0x40..+0xFC`; `TBZ`/`TBNZ` (±32 KiB) overflows before 512 KiB `CBZ`. | NOP-fill (`0x80000000`) trailing 48 dw in `VdSwap`; gate `TBZ`/`TBNZ` on 24 KiB `use_long_tbz_branches_`. |
| **17–20** | Round-trip helpers mask shifts; 64b `CR0` breaks `MSR[SF]=0`; inverted CF `w1[11]` crushes *RE5*; full-base `MmQueryAllocationSize` breaks *MCLA*. | Raw XDK hex + `CompileUcodeToMsl4` + `--playtest-ab-tier-a`; 32b `CR0`/`XER`; CF `w1[11]`=`0:Abs,1:Rel`; `(end-query)<<shift`. |
| **21–24** | `vfetch_full` clobbers `r0.x`; linear Bink needs 256 B pitch; `SQ_TEX_2` 3D is `11+11+10`b; `0x4908` loop shifts +8; unmasked `WAIT_REG_MEM`; `0x7F` traps. | Latch `vfetch_latched_vidx`; `row_pitch/bpb`; 3D by `dimension()`; `-0x908`; mask `val`/`ref`; `FastmemMmioTrampoline`/`KPCR+0x00`/UserMode APC. |
| **25–28** | XMA2 loops straddle `buf0→buf1`; forced `*_AS_16` PWL clips `sRGB 1..12`; `ccmp #2` inverts `fsel`; XAM `AddHandle` leaks; `k8in32` 16b IB swaps `(hw^1)`. | `SKIP_MANUAL`+128-trim; `GAMMA`-only PWL+toe+`present_snapshot_tex[3]`; `ccmp #4`; `RegisterGuestObject`; `FetchGuestIndex16`; `tls_static_-4*slot`. |
| **29–32** | `SQ_INTERPOLATOR_CNTL` `[15:0]`=shade; `O(N^2)` CFG/FPCR stalls 37k-blk fns; `AGX` ROV runs per-sample; callbacks leak `@autoreleasepool`; LE `ZPD`; 24 B enum hdr. | `[15:0]=shade`/`[31:16]=sampling`; 64-insn cap; `[[sample_id]]`+`floor(pos.xy)`+`@autoreleasepool`; LE `ZPD`; `GuestXamEnumeratorHeader`+`0x0002000E`+self-suspend. |
| **33–35** | Skipping L0/shorter-axis `packed_mips` kills UI/props; sync `OnDeferredMemoryWrite`/`OnInterrupt` adds 37% `psynch`; 720p eDRAM clips `>720p` RTs. | Pack L0/shorter-axis mips; GPU-timeline callbacks+smart `kAuto`; high-water eDRAM w/ tight per-pass canvas. |
| **36–40** | `vupkhsh128`/`vupklsh128` (`raw&0x420`) misdecoded; `WakeBatch` barging/cross-thread CS/`<512M` `VdEnableRingBufferRPtrWriteBack`; synth XMA MMIO/`512B` stereo/3-arg `MmMapIoSpace`; UserMode FPR drop/`_vscwprintf`; missing `SCREEN_EXTENT_REPORT`/32-blk 3D LUT/ROV clear alias. | Split `0x420`+cone at `s1->def`; FIFO handoff+cross-thread CS+`0xA0000000|ptr`; LE `0x1800..1AA4`+`256B` stereo+`320×64B` phys+4-arg `MmMapIoSpace`; FPR+VR snap+`_vscwprintf`; `PM4_EVENT_WRITE_EXT`+32-blk 3D LUT+4.1 `tfetch`+`.rgb` bias+ROV flush. |
| **41–44** | MXFP8/4 `MTLTensor` rejects `UsageMachineLearning`; `MTL4FXFrameInterpolator` needs 2-frame prime (`F1` stutter); `setMaximumDrawableCount:` throws under `CAMetalDisplayLink`; `serializeAsArchiveAndFlushToURL:` drains serializer (`BySpecialization` unharvested). | `MTLTensorUsageCompute` (`MTLTensor.h:280`); `interp_frames_since_reset` (`0→1→≥2`); guard `maximumDrawableCount` (`!=`+`@try`); additive `.s001..s064` shards in `lookupArchives`. |
| **45–48** | `KeLeaveUserMode` clobbers UserMode FPR/VR (`ContextFlags=5` freezes *Fez*); `VGT_HOS_*` `0x2284..2288`/implicit `0x10..12`/`QuadPatch` ABI breaks *Viva*; unclipped `kCopy` `kRectangleList`/swapped `getGradients` blanks *Forza 4*; ROV span clear/self-alias/unclamped canvas thrashes. | Preserve FPR/VR on `KeLeaveUserMode`, gate `KeEnterUserMode` on `ContextFlags`; `VGT_HOS_*`+`kImplicit`+symmetric `QuadPatch`+edge cull; `ClipResolveToDrawRect`+`(du/dx,du/dy,dv/dx,dv/dy)`; exact-base clear+`SamePixelMapping`+clamped canvas. |

## 5. Exact Build, Test, Lint, Hygiene, Coverage & Release Commands

```bash
# Core Build, CTest & 10/10 HW Goldens (CLANG_MODULE_CACHE_PATH in CMakePresets.json)
cmake --preset macos-arm64-debug && cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --output-on-failure
./build/macos-arm64-debug/bin/xello-cli --headless --verify-golden # 10/10 (<30ms Rel)
# Presets: macos-arm64-{debug,profile,release,asan,tsan,coverage}

# Live Host Metal 4.1 & ROV Goldens (sandboxed ctest skips live GPU)
XELLO_REQUIRE_GPU=1 ./build/macos-arm64-debug/bin/xello-tests "[gpu][metal4]"
./build/macos-arm64-debug/bin/xello-cli --headless --verify-golden --gpu=metal4

# Hygiene, Lint, Coverage & DoD
./scripts/check_hygiene.sh # <2s (AGENTS<=19.5KiB, SPDX, CVars, links, LGPL, DAG)
./scripts/lint.sh [--changed|--fix|--include-mm|--check-shaders]
./scripts/coverage.sh "[cpu][a64]" src/cpu/a64 # /tmp build + llvm-cov
./scripts/bisect_subsystem.sh -s cpu/a64 -r "{CLI} --headless --verify-golden"
./scripts/inspect_png.py <frame.png> [--roi name:0.3,0.8,0.7,0.92]
./scripts/verify_milestone.sh --quick # or --full / --host-gpu

# Xcode Bridge, GUI QA & Release DMG
xcodegen generate # after project.yml edits
./scripts/build_core_for_xcode.sh Debug # Debug|Profile|Release -> build/xcode_staged/<CONFIG>/
./tests/ui/run_cua_qa.sh --dry-run
./scripts/package_dmg.sh --dry-run # --preflight-only | --execute --team-id <TEAM_ID> (confirm!)
codesign -d --entitlements - <Xello.app> # assert ONLY allow-jit = true
```

- **`mobilebuildmcp`:** `session_show_defaults`, then `session_set_defaults({projectPath:"<REPO_ROOT>/Xello.xcodeproj", scheme:"XelloApp", configuration:"Debug", arch:"arm64", bundleId:"com.xello.emulator", persist:true})`, then `build_macos` / **solo** `test_macos`.

## 6. Antigravity MCP Routing & Terminal Sandbox Rules

| Task | Use Tool / Skill | Rule / Never Use |
| :--- | :--- | :--- |
| **Apple APIs / HIG** | `sosumi` + local `MacOSX27.2.sdk` headers | Never guess OS 26/27 symbols. |
| **Audits / `.xcodeproj`** | `axiom` (`axiom_search_skills`, sectioned `axiom_read_skill`, `axiom_get_agent`) + `xcproject inspect` | Never pass `full: true` on large skills. |
| **3rd-Party C++/CMake** | `context7_context7` (`resolve-library-id` → `query-docs`) | Never send proprietary code/keys. |
| **App / Shaders / XCTest** | `mobilebuildmcp` (`build_macos`, `test_macos`, `get_coverage_report`) | Never call `screenshot`/`snapshot_ui`/`debugging`. |
| **LLDB / `MAP_JIT`** | `lldb-mcp` + Xello JIT PC symbol table | Never use `mobilebuildmcp` `debugging`. |
| **CPU / Audio Profile** | `axiom_xcprof_*` (`record` w/ explicit `output`+`allowExternalOutput:true`, `analyze`, `compare`) | Never run raw `xctrace` in sandbox (`512` crash). |
| **Memory / Hangs / Logs** | `memorydetective` (`captureMemgraph` w/ `MallocStackLogging=1`, `analyzeHangs`, `logShow`) | Never call `axiom_xclog_*` (iOS-only). |
| **Crashes & GPU Draws** | `axiom_xcsym_*` (crashes) · `MTLCaptureManager` `.gputrace` (draws) | Route hangs (exit 1) to `memorydetective` `analyzeHangs`. |
| **UI Craft & GUI QA** | `impeccable` (`craft-floor.md`) + Axiom Liquid Glass · `cua-driver` (`agent_display`, `run_steps`) | Never use `open -a`, `osascript activate`, `cliclick`. |
| **Release & XEX2** | `asc` + `xcodebuild -exportArchive` (`developer-id`) · `pyghidra-mcp` | `asc xcode export` lacks `developer-id`; staple `.dmg`. |

**Sandbox:** `xcrun metal` Cryptex `EPERM` → `mobilebuildmcp` (never re-download MetalToolchain). `xctrace` → `axiom_xcprof_*`/`memorydetective`. Bare `swift` ModuleCache `EPERM` → `mobilebuildmcp`. Keychain/Notary (`asc`/`security`/`codesign`) → solo `BypassSandbox: true` after confirmation.

## 7. Coding Standards, DoD, Playtesting & `/swarm` Protocol

- **C++23 / JIT / Metal 4.1 / Swift 6.4.2:** Apple Clang 21, `-std=c++23`, `-Wall -Wextra -Werror` on `xello-*`; `#pragma once`; `alignas(128)` cross-thread state; `os_log`/`os_signpost`. **JIT & Xenon:** `x19=PPCContext*`, `x20=virtual_membase`, `x21=physicalRAMBackingRW`, `x22=dirty_pages[131072]`, `x23=indirection_table`, `x16`/`x17` scratch, **`x18` FORBIDDEN**, preserve `x29`/`x30`/`sp`, guest `str` **before** `strb wzr,[x22,x16]`; `MSR[SF]=0` 32b `CR0`/`XER.OV`/`XER.CA`; `vpkd3d128`=`3.0f` (`w3`/`w2..3`), `vupkd3d128` (`[20:18]`, `w3`/`w2..3`, BE halfwords)=**`1.0f` unsigned** & `3.0f` signed ONLY; `vpermwi128`=`raw[8:6]+raw[20:16]`. **Metal 4:** 0 warm Obj-C allocs; `Metal4BarrierTracker`; `waitForDrawable`→`commit`→`signalDrawable`→`present(atTime:)`; MSL `4_1`, `SAFE`, `TowardZero`, `preserveInvariance=YES`. **Swift:** `6.0`, `APPROACHABLE_CONCURRENCY`, `MainActor`, `Span`/`~Copyable`/`InlineArray`/`@c`.
- **DoD:** (1) `check_hygiene.sh`; (2) Debug (+Profile/ASan for perf/lifetime) 0 warnings; (3) `ctest` + `--verify-golden` (`10/10`) + **solo** host Release `XELLO_REQUIRE_GPU=1` for GPU; (4) `mobilebuildmcp` `build_macos` + solo `test_macos` + live `cua-driver` for `app/`/`shaders/presentation/`/`display_link.mm`/`bridge/`/`project.yml`; (5) `lint.sh --include-mm --check-shaders`; (6) RO `xello-cli --games-dir ./games --smoke` (`--full` at milestones).
- **Doc-First (Anti-Spin):** Gather concrete data first (logs, A/B bisect, `.gputrace`, XEX disasm), **STOP after 2–3 failed hypotheses** — consult `REFERENCE_HANDBOOK.md` §1–§2, `docs/research/`, `MacOSX27.2.sdk`/`sosumi`, or retail specs.
- **Playtest:** Specs (`tests/playtest/reference_specs/*.reference.toml`) = Tier-1 ground truth. Run `--stage=playtest` (`settle_non_black_swaps`, `[[steps.roi]]`), inspect PNGs (`read_file` + `inspect_png.py`), bisect `--playtest-ab-tier-a`/`bisect_subsystem.sh`, `.gputrace` on error, `diff_playtest.py`.
- **Git:** Local Conventional Commits (`feat|fix|perf|test|docs|build(<scope>): ...`); **NEVER `git push`** unprompted; check `git status --ignored --short` & `codesign -d --entitlements -` pre-commit.
- **`/swarm`:** (1) Disjoint ownership (`inherit` disjoint, `share` overlap) + RO verifier; cite `docs/research/` & `REFERENCE_HANDBOOK.md`; (2) Isolated `/tmp/xello_<w>_build` (`CCACHE_DIR="$PWD/build/.ccache"`, `CLANG_MODULE_CACHE_PATH=/tmp/clang-module-cache`), `rm -rf` pre-`[done]`; (3) Pre-`[done]`: subsystem tests + `./bin/xello-tests "[emulator]"` (`ActiveHandleCount()==0`), `equivalence_classes.h`, `clang-tidy -p <build> --warnings-as-errors='*'` on `.cc`/`.mm`, ASan on concurrency/lifetime, CPU `CompileUcodeToMsl4` on hex shaders; (4) Docs after ≤3 probes or `@coordinator`; (5) Roster ≤24 chars; solo `test_macos`; host `XELLO_REQUIRE_GPU=1`; `@coordinator [done]`.
