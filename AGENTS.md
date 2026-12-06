# Xello — Agent Operational Handbook (`AGENTS.md`)

Canonical manual for Antigravity & `/swarm` workers building **Xello** (`com.xello.emulator`, **BSD-3-Clause**): ground-up Xbox 360 emulator native to Apple Silicon, **macOS 27**, and **Metal 4.1** (`macOS 27.2.1` `26B131`, `Xcode 27.2`, `MacOSX27.2.sdk`).

## 1. Identity, Platform Floor & Canonical Docs

| Property | Canonical Value |
| :--- | :--- |
| **Identity** | **Xello** · `com.xello.emulator` · **BSD-3-Clause** · `xello::*` (C++23) · `XelloApp` · `XelloBridge` · `XelloShaders.metallib` |
| **Hard Floor** | **macOS 27.0+** (`MACOSX_DEPLOYMENT_TARGET=27.0`), `arm64`, **`MTLGPUFamilyApple9`+ (M3–M6) + `MTLGPUFamilyMetal4`** |
| **Host / Tools** | Apple M6 (`2S+4P+6E`, 16 GiB UMA, 16 KiB page, 128 B line) · Clang `21.0.0`, Swift `6.4.2`, Metal `4.1`, CMake `4.5.1`, Ninja, `ccache`, XcodeGen `2.49.0`, `xcproject`, `swiftlint`, `asc`, `cua-driver` |

**Specs & Handbooks:** [REFERENCE_HANDBOOK.md](docs/REFERENCE_HANDBOOK.md) · [ARCHITECTURE.md](docs/ARCHITECTURE.md) · [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) · [PRODUCT.md](docs/PRODUCT.md) · [DESIGN.md](docs/DESIGN.md) · [THIRD_PARTY_LICENSES.md](packaging/THIRD_PARTY_LICENSES.md) · [playtest](tests/playtest/README.md) · [reference_specs](tests/playtest/reference_specs/README.md) · [hw_fixtures](tests/hw_fixtures/README.md)
**8 Research Dossiers ([research/README.md](docs/research/README.md)):** [1:xenia-canary](docs/research/xenia-canary.md) · [2:rexglue-sdk](docs/research/rexglue-sdk.md) · [3:apple-macos27-metal41](docs/research/apple-macos27-metal41.md) · [4:antigravity-apple-tooling](docs/research/antigravity-apple-tooling.md) · [5:xbox360-ecosystem-survey](docs/research/xbox360-ecosystem-survey.md) · [6:xbox360-hardware-and-dev-docs](docs/research/xbox360-hardware-and-dev-docs.md) · [7:ppc-to-arm64-translation](docs/research/ppc-to-arm64-translation.md) · [8:xbox360-d3d9-to-metal41](docs/research/xbox360-d3d9-to-metal41.md)
**Audits ([audits/README.md](docs/audits/README.md)):** [sprint9-3488d54](docs/audits/audit-sprint9-3488d54.md) (latest; all 9 audits indexed)
**Local SDK:** `/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/` (`Metal/MTL4*.h`, `MetalFX/MTL4FX*.h`, `GameController/`, `AudioToolbox/AudioWorkInterval.h`) & Xcode `AdditionalDocumentation/`.

## 2. Locked-In ADRs (1–5), Hardware Tiers & Module DAG

- **ADR-1 (LGPL-2.1):** Xello core is **BSD-3-Clause**. LGPL-2.1 deps (`libmspack`, XMA-only `ffmpeg-xma`) ship only as embedded `.dylib`s (`Contents/Frameworks/`, `@rpath`, Team-ID signed; NEVER in `libxello_core.a`).
- **ADR-2 (Submodules):** Deps in `third_party/`, warning-isolated, 100% offline. Static (`libxello_core.a`): `xbyak_aarch64` (**Apache-2.0**), `tlsf` (BSD-3), `zarchive` (**MIT-0**), `zstd` (BSD-3), `spdlog` (MIT), `tomlplusplus` (MIT), `catch2` (BSL-1.0, tests).
- **ADR-3 (HW Floor & Tiers):** Assert `.apple9 && .metal4` (`1009`+`5002`) at startup (Dynamic Caching, Mesh, `MTLLanguageVersion4_1`, `FEAT_LSE/LSE2/FRINTTS/FP16/CRC32`, 16 KiB pages, 128 B lines). Probe `Apple10`/`Apple11` (`MTLTensor` FP8/FP4), `FEAT_AFP`, `FEAT_CSSC`, **`FEAT_RPRES`** (12b `FRECPE`/`FRSQRTE`), `hw.nperflevels` (`2S+4P+6E` vs P+E).
- **ADR-4 (Signing):** `com.xello.emulator`; `app/Xello.entitlements` has **only** `com.apple.security.cs.allow-jit = true` (Hardened Runtime + Library Validation; no `app-sandbox`). Sign `Xello.app` + `Frameworks/*.dylib`s w/ same Team ID (`package_dmg.sh`; `-` only non-HR Debug).
- **ADR-5 (DoD, Git & Corpus):** Strict DoD (§7); local **Conventional Commits** (**NEVER `git push`** unprompted). `games/` & `SystemUpdate/` `.gitignore`d **READ-ONLY**; `.local-baselines/` written only by `xello-cli`.

**16 Acyclic Targets (`src/`):** `base` · `memory` (RW 512 MiB `physicalRAMBackingRW` zero-copy `MTLBuffer`, `4 GiB+16 KiB` VA, `mach_vm_remap` `0xA`/`0xC`, `+0x1000` `0xE`, 128 KiB dirty table+`FEAT_CRC32`, TLSF) · `cpu-hir` (→`base` ONLY) · `cpu-ppc` (→`hir+memory`, `alignas(128) PPCContext`) · `cpu-a64` (→`hir+ppc+memory`, ≤128 MiB `MAP_JIT` via `JitCodeWriter`, NEON VMX128, 128 B LL/SC) · `cpu-aot` (→`hir+ppc+a64`, E-core `.xlaot`) · `vfs` (XGD3/XGD2/XISO/`.zar`/STFS/GOD/SVOD) · `gpu-common` (`IGraphicsSystem`, PM4, Xenos math) · `gpu-ucode` (UCODE→SSA→MSL 4.1) · `gpu-metal4` (pure `MTL4*`, Two-Tier TBDR/ROV, Mesh, `MTL4Archive`, `MTL4FX*`, EDR) · `apu` (C++23 AUHAL+`os_workgroup_t`+`AudioWorkIntervalCreate`+`vDSP`+SPSC+320-ctx XMA2) · `hid` (`GCController`/`GCDeviceHaptics`/`GCControllerHomeButtonSettingsManager`) · `net` (`INetworkSystem`, Bonjour System Link) · `kernel` (XEX2, `xboxkrnl`/`xam`/`xbdm`, `r13` KPCR) · `runtime` (`Emulator`, `profiles/`, `patches/`, playtest) · `bridge` (C/C++23 Swift 6.4.2 bridge). Plus `xello-cli`, `xello-tests`, `XelloApp` (`app/`, `shaders/`, `project.yml`), `XelloAppTests` (`tests/integration/`).

## 3. Hard Non-Negotiable Rules ("Never Do This") & Copyleft Firewall

| Category | Strictly Forbidden | Mandatory Alternative |
| :--- | :--- | :--- |
| **Deprecated Metal** | `MTLStorageModeManaged`, `didModifyRange:`, `synchronizeResource:`, `Depth24Unorm_Stencil8`, `X24_Stencil8`, `MTLGPUFamilyMac2`/`Common*`, `MTLStoreActionOptions`, `drawPatches:`, `setTessellationFactorBuffer:` | `Shared`/`Private`/`Memoryless`, `Depth32Float_Stencil8` (+`20e4`), `Apple9`++`Metal4`, `MTL4MeshRenderPipelineDescriptor`. |
| **Plist / Entitlements** | `GCSupportsGameMode`, `NSSupportsAutomaticGraphicsSwitching`, `allow-unsigned-executable-memory`, `disable-library-validation`, `device.usb`, `app-sandbox = true` | `LSSupportsGameMode=YES`, `LSApplicationCategoryType=public.app-category.games`, `allow-jit=true` ONLY, Library Validation on. |
| **UMA & RT Audio** | `mprotect`/`mach_vm_protect` on `physicalRAMBackingRW` or 16 KiB writewatch; ANY Swift/Obj-C/alloc/mutex on AUHAL IOProc or `AudioWorkInterval` RT thread | Permanently-RW 512 MiB backing + 128 KiB dirty table (`strb wzr` after store) + `FEAT_CRC32`; 100% pure C++23 AUHAL + SPSC + `vDSP`. |
| **Banned Tech & HW** | MoltenVK, SPIR-V/SPIRV-Cross, DXIL/`libmetalirconverter`, private AIR; SME/SME2 in JIT; `FEAT_JSCVT`; Rosetta TSO; touching **`x18`**; `swift-mlx` on hot path; Homebrew LLVM `libc++` | Direct UCODE→SSA→MSL 4.1 (`MTL4Compiler`); NEON VMX128; `FEAT_FRINTTS`; relaxed ARM64+`DMB`/`ISB`; Apple Clang 21 only; isolate opt-in `swift-mlx` via `WiredMemoryManager.shared`+`WiredMemoryTicket.withWiredLimit`. |
| **Glass & DAG** | `NSGlassEffectView`/`.glassEffect()` in unpaused gameplay; CPU DAG cycles; Metal/Audio/HID/Net headers in `kernel`/`cpu-*`; raw `pthread_jit_write_protect_np` outside `jit_code_writer.cc`; templates in `XelloBridge` | Unmount ALL glass in active `Experience` (0% GPU); cross subsystems via `IGraphicsSystem`, `IAudioSystem`, `IInputSystem`, `INetworkSystem`, `XelloBridge`. |
| **Raw Accuracy** | Hardcoded Title-ID workarounds/branches in C++/Obj-C++ core; per-game `profiles/` or `patches/` as first resort | Authentic title-agnostic Xenon/Xenos/kernel accuracy first; `profiles/*.toml` & `patches/` strictly last resort. |
| **Corpus & Clean-Room** | Modifying/committing/hardcoding/bundling `games/` or `SystemUpdate/`; reversing `SystemUpdate/`; editing/committing/bundling `.local-baselines/`; leaked XDK/CPU keys/KV/NAND/BIOS; unprompted `git push` | `games/` & `SystemUpdate/` `.gitignore`d **READ-ONLY** (0 firmware needed; public XEX2 keys ok); `.local-baselines/` written only by `xello-cli`. |
| **Copyleft Firewall** | **NO CODE COPYING** from `GPL-2.0` (`xenon`, `xenra`/`xemu`, `RPCS3`, `Dolphin`, `QEMU`, `SheepShaver`, `PearPC`), `MPL-2.0` (`Cemu`), `AGPL-3.0` (`Xendroid+`), `GPL-3.0` (`Velocity`, `DingusPPC`, `Darling`), or binary-only (`X360 Mobile`, Rosetta 1/2) | 100% clean-room BSD-3-Clause code; conceptual invariants only ([research/README.md §4](docs/research/README.md#4-strict-clean-room--spdx-licensing-governance)). |

## 4. 32 Verified Apple M6 / macOS 27.2.1 / Metal 4.1 (`AGX G18G`) & Xenon/Xenos Pitfalls

Verified live on M6 ([REFERENCE_HANDBOOK.md §2](docs/REFERENCE_HANDBOOK.md#2-verified-live-apple-m6--macos-2721--metal-41-agx-g18g-engineering-field-notes)):

| # | Verified Pitfall | Mandatory Fix |
| :-: | :--- | :--- |
| **1–3** | `MTL4PipelineDataSetSerializer` fails w/ `CaptureDescriptors`; `makeArchive` & MetalFX (~12×) break under `MTL_SHADER_VALIDATION=1`. | `CaptureBinaries` **only**; guard archive-reload & ms KPI tests against `MTL_SHADER_VALIDATION`/`MTL_DEBUG_LAYER`/`METAL_CAPTURE_ENABLED`. |
| **4–6** | `AGX G18G` rejects non-void VS on `rasterizationEnabled=NO` `memexport`; ALU swizzles additive `(lane_i-i)&3`; single-encode drops DVFS. | Emit `vertex void xenos_vs_memexport_main`; use `EncodeAluSwizzle()` (`.xyzw=0x00`, `.xxxx=0x6C`); warmup ≥4×8 & batch ≥4 encodes. |
| **7–8** | Beta docs cite absent `.scrollExtensionMode` / `glassEffect(_:in:isEnabled:)`; macOS 27 DER entitlements break `codesign --entitlements :-`. | Use verified SDK symbols (`.backgroundExtensionEffect()`, `.scrollEdgeEffectStyle`, `.glassEffect(_:in:)`); inspect via `codesign -d --entitlements -`. |
| **9–10** | Wall-clock audio drifts vs 48 kHz DAC; SwiftPM rejects `.cxx23`; sandboxed `clang++` needs writable module cache. | Crystal-lock 256-sample pump to AUHAL `frames_rendered()` in `os_workgroup_t`; `.cxx2b` & `CLANG_MODULE_CACHE_PATH=/tmp/clang-module-cache`. |
| **11–12** | M3–M6 `DCZID_EL0.BS=4` zeroes 64 B/op; M6 `FEAT_RPRES=1` stays 8-bit unless `FPCR.AH=1` (`VSCR.NJ=0` keeps `FPCR.AH=0`). | Emit `128/(4<<BS)` (2×64 B) `DC ZVA`+dirty mark; gate 12b `FRECPE`/`FRSQRTE` on `feat_rpres&&feat_afp` + `FPCR.AH=1` (1-NR when `NJ=0`). |
| **13–14** | `SQ_TEX_3` bit 0 is `num_format` (`[11:0]` kills Red!); eDRAM `10`/`12` (`AS_16_16_16_16`) as 64-bpp causes 2× ROV corruption. | Decode `swizzle [12:1]`, filters `[27:19]`, `mip [5:2]/[9:6]`; `10` & `12` are **32-bpp** (**only** `5`,`7`,`15` are 64-bpp). |
| **15–16** | Wrapped `VdSwap` 64-dw slots leave stale `+0x40..+0xFC`; `TBZ`/`TBNZ` (±32 KiB) overflows before 512 KiB `CBZ` (`bad err=3`). | Unconditionally NOP-fill (`0x80000000`) trailing 48 dwords in `VdSwap`; gate `TBZ`/`TBNZ` on dedicated **24 KiB** `use_long_tbz_branches_`. |
| **17** | Round-trip helpers mask bit shifts; 2-swap probes miss logos/Bink/gamma bugs. | Anchor tests to **raw XDK hex** + CPU `CompileUcodeToMsl4`; bisect `--playtest-ab-tier-a`; probe `45/95/145..400` swaps + `read_file` PNGs. |
| **18–20** | 64b `CR0` breaks `MSR[SF]=0` `subf.` clamps; inverted CF `w1[11]` crushes *RE5*; full-base `MmQueryAllocationSize` breaks *MCLA*. | 32b signed `CR0`/`XER.OV`/`XER.CA`; CF `w1[11]`=`0:Abs,1:Rel`; `MmQueryAllocationSize`=`(end_page-query_page)<<page_shift`. |
| **21–22** | `vfetch_full` overwrites `r0.x` before `vfetch_mini`; linear Bink `k_8`/`YUY2` needs 256 B pitch; `SQ_TEX_2` 3D LUT is `11+11+10`b. | Latch `vfetch_latched_vidx` (keep `dst_write_mask==0`); pass `row_pitch_bytes/bpb` for linear textures; dispatch 3D LUT by `dimension()`. |
| **23–24** | `0x4908` loop `&0x1F` shifts +8; unmasked `WAIT_REG_MEM` stalls; `0x7F` fastmem/TLS/I/O APC traps (`S6-CPU-04`, `S6-KRN-03`). | Subtract `0x908`; mask `val` & `ref`; `FastmemMmioTrampoline`, `lse_in_flight`, direct `KPCR+0x00` `.tls`, `UserMode` (`1`) `PIO_APC_ROUTINE`. |
| **25–26** | XMA2 loops straddle `buf0→buf1`; forced `*_AS_16` PWL washes blacks & `<1/255` clips `sRGB 1..12` (`S6-GPU-01..03`). | `AV_CODEC_FLAG2_SKIP_MANUAL`+128-sample trim; PWL strictly on `GAMMA` + preserve `sRGB 1..12` toe + `present_snapshot_tex[3]` + open Memoryless MSAA. |
| **27–28** | ARM64 `ccmp #2` (`C=1`) inverts `fsel` on `+` floats; XAM `AddHandle` leaks handle; `k8in32` 16b IB swaps `(hw^1)`. | Pass `#4` (`Z=1`) to `ccmp` (10 IEEE classes); anchor XAM via `RegisterGuestObject`; `FetchGuestIndex16`; `tls_static_addr_-4*slot`. |
| **29–30** | `SQ_INTERPOLATOR_CNTL` `[15:0]` is `param_shade` (swap forces `[[flat]]` on MSAA); `O(N^2)` `ppc_cfg`/`FpcrPlan` stalls 37k-blk fns. | Decode `[15:0]=shade`, `[31:16]=sampling`; 64-insn switch cap & gen loops; `XELLO_SUPPRESS_SYSTEM_SETTINGS_UI=1` in tests. |
| **31–32** | `AGX G18G` ROV `[[raster_order_group]]` runs per-sample w/ full `[[sample_mask]]`; C++ GPU threads leak `@autoreleasepool`; ZPD is LE & `XamGetPrivateEnumStructureFromHandle` needs 24 B header. | Bind `[[sample_id]]`+`floor(pos.xy)`+lowest-sample `memexport`; `@autoreleasepool` on GPU callbacks; LE `ZPD`; `GuestXamEnumeratorHeader`+`0x0002000E`+NT self-suspend. |

## 5. Exact Build, Test, Lint, Hygiene, Coverage & Release Commands

```bash
# Core Build, CTest & 7/7 HW Micro-ROM Goldens (CLANG_MODULE_CACHE_PATH in CMakePresets.json)
cmake --preset macos-arm64-debug && cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --output-on-failure
./build/macos-arm64-debug/bin/xello-cli --headless --verify-golden  # 7/7 HW ROMs (<15ms Profile)
# Presets: macos-arm64-{debug,profile,release,asan,tsan,coverage}

# Live Host Metal 4.1 C++ & ROV Goldens (sandboxed ctest skips live GPU!)
XELLO_REQUIRE_GPU=1 ./build/macos-arm64-debug/bin/xello-tests "[gpu][metal4]"
./build/macos-arm64-debug/bin/xello-cli --headless --verify-golden --gpu=metal4

# Hygiene, Lint, Coverage & DoD
./scripts/check_hygiene.sh                          # <2s (AGENTS<=19.5KiB, SPDX, CVars, links, LGPL)
./scripts/lint.sh [--changed|--fix|--include-mm|--check-shaders]
./scripts/coverage.sh "[cpu][a64]" src/cpu/a64      # /tmp build + llvm-cov
./scripts/bisect_subsystem.sh -s cpu/a64 -r "{CLI} --headless --verify-golden"
./scripts/inspect_png.py <frame.png> [--roi name:0.3,0.8,0.7,0.92]
./scripts/verify_milestone.sh --quick               # or --full / --host-gpu

# Xcode Bridge, GUI QA & Release DMG
xcodegen generate                                   # after project.yml edits
./scripts/build_core_for_xcode.sh Debug             # Debug|Profile|Release -> build/xcode_staged/<CONFIG>/
./tests/ui/run_cua_qa.sh --dry-run
./scripts/package_dmg.sh --dry-run                  # --preflight-only | --execute --team-id <TEAM_ID> (confirm!)
codesign -d --entitlements - <Xello.app>            # assert ONLY allow-jit = true
```

- **`mobilebuildmcp`:** `session_show_defaults` first, then `session_set_defaults({projectPath:"<REPO_ROOT>/Xello.xcodeproj", scheme:"XelloApp", configuration:"Debug", arch:"arm64", bundleId:"com.xello.emulator", persist:true})`, then `build_macos` / **solo** `test_macos`.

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

**Sandbox Collisions:** `xcrun metal` Cryptex `EPERM` → `mobilebuildmcp` (never re-download MetalToolchain). `xctrace` → `axiom_xcprof_*`/`memorydetective`. Bare `swift` ModuleCache `EPERM` → `mobilebuildmcp`. Keychain/Notary (`asc`/`security`/`codesign`) → solo `BypassSandbox: true` after confirmation.

## 7. Coding Standards, DoD, Playtesting & `/swarm` Protocol

- **C++23 / JIT / Metal 4.1 / Swift 6.4.2:** Apple Clang 21, `-std=c++23`, `-Wall -Wextra -Werror` on `xello-*`; `#pragma once`; `alignas(128)` cross-thread state; `os_log`/`os_signpost`. **JIT & Xenon:** `x19=PPCContext*`, `x20=virtual_membase`, `x21=physicalRAMBackingRW`, `x22=dirty_pages[131072]`, `x23=indirection_table`, `x16`/`x17` scratch, **`x18` FORBIDDEN**, preserve `x29`/`x30`/`sp`, guest `str` **before** `strb wzr,[x22,x16]`; `MSR[SF]=0` 32b `CR0`/`XER.OV`/`XER.CA`; `vpkd3d128`=`3.0f` (`w3`/`w2..3`), `vupkd3d128` (`[20:18]`, `w3`/`w2..3`, BE halfwords)=**`1.0f` unsigned** & `3.0f` signed ONLY; `vpermwi128`=`raw[8:6]+raw[20:16]`. **Metal 4:** 0 warm Obj-C allocs; `Metal4BarrierTracker`; `waitForDrawable`→`commit`→`signalDrawable`→`present(atTime:)`; MSL `4_1`, `SAFE`, `TowardZero`, `preserveInvariance=YES`. **Swift:** `6.0`, `APPROACHABLE_CONCURRENCY`, `MainActor`, `Span`/`~Copyable`/`InlineArray`/`@c`.
- **Definition of Done:** (1) `check_hygiene.sh`; (2) Debug (+ Profile/ASan for perf/lifetime) 0 warnings; (3) `ctest` + `--verify-golden` (`7/7`) + host `XELLO_REQUIRE_GPU=1` for GPU; (4) `mobilebuildmcp` `build_macos` + solo `test_macos` for `app/`/`shaders/`/`bridge/`/`project.yml`; (5) `lint.sh --include-mm --check-shaders`; (6) read-only `xello-cli --games-dir ./games --smoke` (`--full` at milestones).
- **Doc-First (Anti-Spin):** Gather concrete data first (logs, A/B bisect, `.gputrace`, XEX disasm), **STOP after 2–3 failed hypotheses** — consult `REFERENCE_HANDBOOK.md` §1–§2, `docs/research/`, `MacOSX27.2.sdk`/`sosumi`, or retail specs before coding.
- **Playtest Loop:** Retail specs (`tests/playtest/reference_specs/*.reference.toml`) are Tier-1 ground truth. Run `--stage=playtest` (`settle_non_black_swaps`, `[[steps.roi]]`), inspect PNGs via `read_file` + `inspect_png.py`, bisect `--playtest-ab-tier-a` / `bisect_subsystem.sh`, capture `.gputrace` on error, diff via `diff_playtest.py`.
- **Git:** Local Conventional Commits (`feat|fix|perf|test|docs|build(<scope>): ...`); **NEVER `git push`** unprompted; check `git status --ignored --short` & `codesign -d --entitlements -` pre-commit.
- **`/swarm` Protocol:** (1) Disjoint ownership (`inherit` disjoint, `share` overlap) + RO verifier; cite `docs/research/` & `REFERENCE_HANDBOOK.md`; (2) Never share `build/macos-arm64-*` — use `/tmp/xello_<w>_build` (`CCACHE_DIR="$PWD/build/.ccache"`, `CLANG_MODULE_CACHE_PATH=/tmp/clang-module-cache`) & `rm -rf` pre-`[done]`; (3) Pre-`[done]`: subsystem tests + `./bin/xello-tests "[emulator]"` (`ActiveHandleCount()==0`), `equivalence_classes.h`, `clang-tidy -p <build> --warnings-as-errors='*'` on `.cc`/`.mm`, ASan on concurrency/lifetime, CPU `CompileUcodeToMsl4` on hex shaders; (4) Consult docs after ≤3 probes or escalate to `@coordinator`; (5) Roster ≤24 chars; solo `test_macos`; host `XELLO_REQUIRE_GPU=1`; tag `@coordinator [done]`.
