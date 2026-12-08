# Xello — End-to-End Implementation Plan

**Project:** Xello (`com.xello.emulator`, **BSD-3-Clause**) — Ground-Up Xbox 360 Emulator for Apple Silicon Macs  
**Target Platform Floor:** macOS 27.0+ (`arm64`), **`MTLGPUFamilyApple9`+ (Apple M3/M4/M5/M6) + `MTLGPUFamilyMetal4`**, Metal 4.1 (`MTLLanguageVersion4_1`), C++23 (`Apple Clang 21`), Swift `6.4.2`  
**Verified Local Host Baseline:** macOS `27.2.1` (`26B131`, Darwin `27.2.0`), Apple M6 (12 cores: 2 Super + 4 Performance + 6 Efficiency, 16 GiB UMA, 16 KiB pages, 128 B cache lines; live-verified `FEAT_AFP=1`, `FEAT_CSSC=1`, `FEAT_RPRES=1`), Xcode `27.2` (`27B52`, `MacOSX27.2.sdk`)  
**Companion Specs:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/REFERENCE_HANDBOOK.md](docs/REFERENCE_HANDBOOK.md) · [docs/research/README.md](docs/research/README.md) · [AGENTS.md](AGENTS.md)

> [!IMPORTANT]
> **Project Milestone Status (Verified Live on Apple M6 / macOS 27.2.1):**
> - **Phases 0–9 (`f8f9134..6366630`) — COMPLETE & VERIFIED:** All 16 C++23 core targets (with `xello-net` added in Sprint #6), Tier-1 `MAP_JIT` + Tier-2 `.xlaot` AOT, 430+ HLE exports, pure Metal 4.1 Two-Tier TBDR/ROV + Mesh shaders + `MTL4Archive` + `MTL4FX*`, 100% C++23 AUHAL + XMA2, `GameController`, Swift 6.4.2 Liquid Glass `XelloApp`, automated Playtest Harness, and DMG packaging scripts.
> - **Xello Identity Rename (`0ab7eff`) — COMPLETE & VERIFIED:** Canonical bundle ID `com.xello.emulator`, C++23 namespace `xello::*`, `XelloApp`, `XelloBridge`, and `XelloShaders.metallib`.
> - **Sprint #1 (`c909ba9`) — COMPLETE & VERIFIED:** All **11/11** original P0 hardware-accuracy items (`P0-1..P0-11`) + initial retail kernel unblockers (`329/329` CTest, `42/42` live Apple M6 XCTest incl. [Sprint1P0Tests.swift](tests/integration/Sprint1P0Tests.swift), `0` warnings, `0` unimplemented ordinals across 7 discs).
> - **Sprint #2 (`def42ad`) — COMPLETE & VERIFIED:** All **7/7** P0 D3D9→Metal 4.1 rendering blockers (`D3D9-GAP-01..07`), 17-item external audit (`BUG-01..17`), authentic PM4/`VdSwap`/VBlank DPC dispatch, `438/438` Debug & ASan/UBSan CTest, `125/125` live M6 Metal 4.1 C++, `54/54` XCTests, and first live retail draws & swaps.
> - **Sprint #3 (`1230ff6`) — COMPLETE & VERIFIED:** Recognizable **1280×720 live retail rendering** across *Forza Motorsport 4* (Discs 1 & 2), *Diablo III: Reaper of Souls – UEE*, *Resident Evil: Revelations 2* (zero-copy 1.8 GB PIRS STFS `5841144C` relaunch), and *Resident Evil 5*; 6 Xenon VMX128 hardware fixes (`vpkd3d128` `3.0f` vs. `vupkd3d128` `1.0f` unsigned / `3.0f` signed bias, `vpermwi128`, word `3`/`2..3`) + `MSR[SF]=0` 32-bit `XER.CA`; **`D3D9-GAP-08..12,14`** & **`CPU-OPT-1..5,11,12,14`** (`13.66 Mops/s` = `6.0×` `FEAT_LSE` atomics, `260.0 Mverts/s` VMX128 skinning, `3,538 Kblocks/s` SHA-256, `0.08 ms` warm `.xlaot` load); **`476/476`** Debug & ASan/UBSan CTests, **`151/151`** live M6 Metal 4.1 C++ (`520,547` assertions), **`54/54`** XCTests, and **`0` unimplemented kernel ordinals hit across all 8 tested retail discs**.
> - **Sprint #4 (`5b79c46`) — COMPLETE & VERIFIED:** **`6 / 8` retail discs visually rendering 1280×720 retail graphics** (adding full-size *Resident Evil 5* `CAPCOM®` logo & *Midnight Club: Los Angeles* Rockstar/Social Club screen) and **`8 / 8` discs running with `0` guest faults & `0` unimplemented ordinals** (incl. *Gears of War 2* running 26s fault-free); all **`14/14` `D3D9-GAP-01..14`** & **`7/7` `P1-1..P1-7`** resolved (`MSR[SF]=0` 32-bit `CR0`/`XER.OV`, Xenos CF `AddressingMode` bit-11 `0=kAbsolute`, remaining-bytes `MmQueryAllocationSize`, loop-hoisted `CPU-OPT-4` `269.0 Mverts/s` skinning, `13.6–16.4 Mops/s` `FEAT_LSE` atomics, zero-alloc IB pool, warm `MTL4Archive` auto-persistence, `--playtest-ab-tier-a` & dead-channel guardrails); **`484/484`** Debug & ASan/UBSan CTests, **`153/153`** live M6 Metal 4.1 C++ (`524,183` assertions), **`54/54`** XCTests.
> - **Sprint #5 (`7c8b8d1` + `58270d3`) — COMPLETE & VERIFIED:** All **`14/14` `CPU-OPT-1..14`** (`CPU-OPT-6..10,13`: `0x7F` `VM_PROT_NONE` fastmem MMIO + post-epilogue `DeferColdStub` + **`−704 B` `112 B` Tier-1 frames**, Rosetta-1 BE `REV` elimination & loop hoisting, Xbox 360 ABI cross-call `r14..r31`/`vr14..vr31` & `d8..d15` promotion, inline `mftb` `133/64` + inline NEON `vpkd3d128`/`vupkd3d128` across all 9 D3D `PackType`s, `f32` `FCVT` fusion, `O(1)` PC-relative `bctr` jump tables), **`P2-1..P2-4`** (**`7/7`** independent BSD-3-Clause hardware micro-test ROM goldens in [tests/hw_fixtures/](tests/hw_fixtures/README.md) via `xello-cli --headless --verify-golden`, XMA2 cross-buffer straddled loop restart + `AV_CODEC_FLAG2_SKIP_MANUAL` 128-sample seam trim, cross-offset 128 B LL/SC + `lse_in_flight` vs. `FEAT_LSE` validation, async `XamShow*UI` `XN_SYS_UI` pacing & atomic `NtSignalAndWait`), **3D menu / Bink FMV / zero-alloc GPU hot-path hardening** (unlocking live *Midnight Club: LA* **Rockstar `R★` Bink FMV** at `489,165` draws & *Halo 4* `26×` swap unblock to `154–159` swaps), and **full `25/25` `5b79c46` external audit closure** ([audit-sprint5-5b79c46.md](docs/audits/audit-sprint5-5b79c46.md): `SHOT-01/02` Xenos PWL→linear + `< 1/255` black-floor clamp + sRGB present/readback, `TITLE-H4`, `TITLE-GOW2`, `GPU-NEW-01..06`, `CPU-NEW-01..04`, `KRN-NEW-01..06`, `APP-NEW-01..04`).
> - **Sprint #6 (`1f2b258`) — COMPLETE & VERIFIED:** **100% of Original Research Backlog Resolved (`11/11 P0`, `14/14 D3D9-GAP`, `7/7 P1`, `14/14 CPU-OPT`, `6/6 P2`)!** Landed **`P2-5`** (16th acyclic core target `xello-net`: pure C++23 `INetworkSystem` + macOS `Network.framework` / Bonjour `_xello-syslink._udp` System Link LAN + `SystemLinkLoopbackBus` + **42 `xam_net` retail ordinals** incl. `xam.xex!@26` `NetDll_inet_addr` + 4 `net.*` CVars), **`P2-6`** (centralized `JitCodeWriter` enforcing `0` raw `pthread_jit_write_protect_np` calls outside `jit_code_writer.cc`, `jit-write-allowlist`-ready, plus `PatchUserOverrideStore` & native Swift 6.4.2 **Load-Time Patches** toggles in `XelloApp` Game Inspector), and **lock-free direct guest-RAM `RtlEnterCriticalSection`/`LeaveCriticalSection`** (`6.17M pairs/s` Debug) + zero-mutex `KeEnterCriticalRegion` (boosting *Gears of War 2* HLE throughput **22×** from `5.78M → 127.5M` calls / `12,310` functions / `14` threads / `3` draws) + real-hardware `4D53082D.reference.toml`. Verified **`535/535`** Debug, Profile & ASan/UBSan CTests, **`73/73`** live M6 `[gpu][metal4]` (`17,442` assertions, `0.440 ms` ROV) + **`7/7`** `--verify-golden --gpu=metal4`, **`58/58`** `XelloAppTests`, **`23/23`** live M6 `[bridge],[net]` with **`0 leaks` across `176,137` malloc nodes**, and `./scripts/package_dmg.sh --preflight-only` green (**v1.0 public release intentionally held until Xello reaches ≥ 80% playable commercial library compatibility!**).
> - **Sprint #7 — COMPLETE & VERIFIED:** Closed **19/19 `1f2b258` external audit findings** ([audit-sprint7-1f2b258.md](docs/audits/audit-sprint7-1f2b258.md): `S6-CPU-01..06`, `S6-GPU-01..04`, `S6-KRN-01..05`, `S6-NET-01`, `S6-APP-01..03`) + **5/5 Phase II roadmap adjustments**, locked **Raw Hardware Accuracy First** (`0` hardcoded TitleID hacks in `src/`/`include/`/`shaders/`) and the falsifiable 50-title manifest ([docs/COMPATIBILITY_MATRIX.toml](docs/COMPATIBILITY_MATRIX.toml)), and unblocked **ALL `8 / 8` retail discs (7 / 7 anchor titles)** to crisp 1280×720 live Apple M6 Metal 4.1 rendering — including first live HD renders for *Gears of War 2* (`EPIC GAMES` mosaic / `Microsoft Game Studios`) and *Halo 4* (metallic bootlogo / `Microsoft Studios` / `343 INDUSTRIES™`), clean live 3D title/menu screens for *Diablo III* (`3D cathedral` + interactive screen-bounds menu + real `2,456 B` `prefs.dat` save) and *RE: Revelations 2* (clean `auto` Tier-B ROV `PRESS ANY BUTTON` title screen), fixed `#1A181A` charcoal + `71.76%` `sRGB 1..12` toe & full-frame `2x` `resolution_scale` on *Forza 4*, and fixed *MCLA* trademarks + live Rockstar `R★` Bink FMV. Verified **`562/562`** Debug, Profile, ASan+UBSan & Release CTests (`0` warnings), **`75/75`** live M6 `[gpu][metal4]` (`17,436` assertions), upgraded **`7/7`** `--verify-golden --gpu=metal4` (`Tier-2 .xlaot 2/2` + `Live Metal 4.1 PM4 4/4`), **`58/58`** `XelloAppTests`, **`26/26`** live host `[net],[bridge]` (`XELLO_REQUIRE_HOST_NET=1`, **`0` leaks across `178,901` nodes**), `43/43` live CVars (`0` exemptions), and **`11/11`** `check_hygiene.sh`.
> - **Sprint #8 (`8e3567c`) — COMPLETE & VERIFIED:** Unified `A64HirInstructionLowerer<RelocPolicy>` (`-4,841` net LOC), closed **23/23 `6df75e7` audit items** ([audit-sprint8-6df75e7.md](docs/audits/audit-sprint8-6df75e7.md)), landed Predicated Tiling, FP32 HDR blend, `SRC1`, cubemaps, `20e4` ROV, and live *Diablo III* 3D Hero Creation & Main Menu.
> - **Sprint #9 — COMPLETE & VERIFIED:** Full 16 GiB UMA residency & **`memorydetective` `@autoreleasepool` leak fix** (`-142.6 MiB` / `-0.97 MiB/min` RSS slope on 2-min solo *Diablo III* 3D soak, `942.7 MiB` peak RSS, `pso_hitches = 0`, `0` leaks), **`AGX G18G` `[[raster_order_group(0)]]` per-sample `[[sample_id]]` MSAA ROV fix** + `SQ_INTERPOLATOR_CNTL` fix + `2×/4×` Tier-B->Tier-A unpack (***Diablo III* live Act I Overlook Road 3D gameplay** in `auto` mode with persistent hero reload!), **64-byte LE `PM4_EVENT_WRITE_ZPD`** (***Gears of War 2* live 3D `GEARS OF WAR 2 — PRESS START` title screen** + *Viva Piñata* unblock), **`XamGetPrivateEnumStructureFromHandle` + `XMsgInProcessCall(0xFE, 0x0002000E)`** (***Halo 4* live 3D Campaign Difficulty menu**!), NT self-/remote-suspend (`-97.8%` *Viva Piñata* spin), range-precise CLR JIT SMC (*Fez* `0` stale warnings), `39,751`-assertion Bink 1.9 CPU oracle, live multi-disc swapping & `0x000B0000` TU overlays, and **10/10 retail packages verified with `0` crashes & `0` unimplemented ordinals** ([audit-sprint9-3488d54.md](docs/audits/audit-sprint9-3488d54.md)).
> - **Sprint #10 (`6e5c936`) — COMPLETE & VERIFIED:** Locked **30/60 FPS** pacing on Apple M6 (`-35%` `psynch` lock/CV contention via lock-free kernel waits, NEON/SWAR `DirtyPageTracker`, GPU-timeline `OnDeferredMemoryWrite`/`OnInterrupt`, and smart `kAuto` readback: *Diablo III* Overlook Road **`p50 = 16.76 ms` / `59.7 FPS`** in default `auto`, *Forza 4* locked **60.0 FPS**, *Halo 4*/*GoW2*/*MCLA*/*Fable II*/*Viva Piñata* locked **30.0 FPS**), fixed ATI Xenos Level-0/shorter-axis packed mip-tails (*Diablo III* crimson Health Bar & painted signpost) + dynamic per-pass `> 720p` eDRAM canvas (`1024×1024`/`768×768` targets, `flat_band = 0.0000`), upgraded engine-agnostic UI layout/chroma/occlusion harness (`0` false positives across all 10 retail packages, `32/32` `[playtest]` tests), expanded HW micro-ROM goldens to **`10/10`** (`25.77 ms` CPU / `667.92 ms` Metal 4), and verified **`673/673`** Debug & ASan CTest, **`93/93`** live `[gpu][metal4]`, **`62/62`** `XelloAppTests`, `lint.sh` clean, and `11/11` `check_hygiene.sh` ([audit-sprint10-23f8f20.md](docs/audits/audit-sprint10-23f8f20.md)).
> - **Sprint #11 (`c1a7bbd`) — WAVE 1–2 HARDWARE CLOSURE COMPLETE:** `382` `xboxkrnl` exports (`98.23%` corpus coverage), UserMode FPR+VR preservation, `vupkhsh128`/`vupklsh128`, FIFO `WaitCoordinator` handoff, 29-bit physical `VdEnableRingBufferRPtrWriteBack`, cross-thread `RtlLeaveCriticalSection`, guest `xenos_domain_eval` tessellation, `PM4_EVENT_WRITE_EXT` (`SCREEN_EXTENT_REPORT`), 3D LUT `32`-block macro-tile + ROV fixes, authentic XMA1 + retail LE XMA MMIO + 4-arg `MmMapIoSpace` + 320-voice audio, `10/10` real-hardware UI-ROI reference specs + `EvaluatePlayableRubric()`, and all **10 local retail titles (11 packages)** running with `0` guest crashes ([audit-sprint11-6e5c936.md](docs/audits/audit-sprint11-6e5c936.md)).
> - **Sprint #12 (`b49ed6c`) — WAVE 1–2 CERTIFICATION COMPLETE (Track 4 v1.0 DMG Gated at ≥ 40/50 Playable):** Shipped Apple M5/M6 (`Apple10`+) MXFP8/MXFP4 `MTLTensor` neural optical flow (`0.409–0.776 ms`) + 2-frame warmup `MTL4FXFrameInterpolator`, `XelloApp` Release UX polish (bundled `COMPATIBILITY_MATRIX.toml`, Save/DLC/TU manager, paused `Swap Disc…` & System Link LAN pill, `"Test Rumble"`, `AppIcon`, `PrivacyInfo.xcprivacy`), 6-agent Axiom audit closure, `717/717` CTests, `107/107` live `[gpu][metal4]`, `10/10` HW goldens, `71/71` `XelloAppTests`, `6/6` live `cua-driver` scenarios, 5-cycle CLI+GUI `memorydetective` soak (`0` Xello leaks, `517.6 MiB` peak GUI RSS), and `366.82 ms` median cold launch ([audit-sprint12-c1a7bbd.md](docs/audits/audit-sprint12-c1a7bbd.md)).
> - **Sprint #13 (`061a278`) — COMPLETE & VERIFIED:** Closed all **`18/18` `P0` audit defects**, added `macos-arm64-tsan` (`174/174` host-concurrency tests, `673,802` assertions, `0` races after fixing `xma_context.cc`, `clock.cc`, `dirty_tracker.cc`), enforced 12-gate hygiene (16-target acyclic DAG + out-of-tree `ffmpeg-xma` + CMake-generated embedded shaders), split Runtime/CLI/Bridge/Kernel monolith TUs, landed 1:1 raw hardware gamepad deadzone parity (`0` default + `0%–25%` sliders) + `FEAT_RPRES` Diagnostics UI, fixed the Sprint #11 Tier-A `k_2_10_10_10_AS_16_16_16_16 -> RGB10A2Unorm` surface-split bug (`k_archive_meta_schema=5`) unlocking **first-ever live 3D *Fable II* Bowerstone Old Town gameplay** (`1.99M` draws, `7` XMA2 voices, `0` errors) alongside *Diablo III* Act I (`1.59M` draws, `51.3 FPS`, `0` visual/ROI errors — both honestly kept `in_game` under strict `[P1-PT-01]`/`[P1-APU-04]` gates), and verified **`755/755`** Debug & ASan CTest, **`109/109`** live `[gpu][metal4]` (`4.26M` assertions), **`10/10`** HW goldens (`25.59 ms` Profile / `517.62 ms` Metal 4), **`79/79`** `XelloAppTests`, and live `cua-driver` GUI QA ([audit-sprint13-dc65825.md](docs/audits/audit-sprint13-dc65825.md)).
> - **Sprint #14 (`031e972`) — COMPLETE & VERIFIED:** Decomposed `metal4_graphics_system.mm` & `msl4_emitter.cc` into 10 TUs, shipped multi-shard `MTL4Archive` + 8-property `BySpecialization` (Pitfall #44), real ADR-1 `libmspack.dylib` `LDI*` (`691/691` Forza 4 chunks), `0` `kAuhal` underruns across all 10 anchors, and promoted *RE5* & *RE:Rev2* to `in_game` (`4/10` `in_game`; [audit-sprint14-090ae70.md](docs/audits/audit-sprint14-090ae70.md)).
> - **Sprint #15 (`d51781f`) — COMPLETE & VERIFIED:** Decomposed `pipeline_cache.mm` (`5,943 -> 886` LOC) + extracted `edram_tier_sync.metal`, closed `[P2-PPC-08/09]`/`[P2-CPU-10]`/`[P3-ARCH-12]` $O(1)$ TLSF/`[P1-LDR-02]` multi-DLL relocation, landed ROV pass continuation (Pitfall #48: `-58.2%` *Fable II* / `-52.5%` *MCLA* Tier-B), *Forza 4* predicated `kCopy` + `getGradients` (Pitfall #47), *Viva Piñata* 4-part HW tessellation (Pitfall #46), and *Fez* `KeLeaveUserMode` FPR/VR preservation (Pitfall #45 — promoting ***Fez* `booting -> in_game`**, `5/10` `in_game`, `0` `booting`; [audit-sprint15-031e972.md](docs/audits/audit-sprint15-031e972.md)).
> - **Sprint #16 (`408122e`) — COMPLETE & VERIFIED:** Decomposed `edram_manager.mm` (`4,300 -> 844` LOC) into 4 TUs, landed **Pitfall #49** (`EdramMode::kDepthOnly` alpha-test bypass — restoring console-perfect *Forza Motorsport 4* Ferrari 458 Italia / `FM | 4` title visuals), dirty-tracked $O(1)$ LRU `rgbVFetchCache`, split 4 KiB VS/PS constants, 2048-bit `EdramTileBitmask`, *Fable II* 7.5% `ReadHostFpsr`/`InitHost` fast paths, `[P1-VFS-03]` STFS 64-bit bounds, `[P1-CPU-05]` SMC tests, 18-API `[P2-QA-03]` C99 bridge tests, `wait_visual_change` + 6 external QA scenarios, and promoted ***Midnight Club: LA* (`545407F8`) `menus -> in_game`** (`7.18M` draws, `6/10` `in_game`, `4/10` `menus`, `0` `booting`, `0` crashes/unimpl/underruns across all 10 anchors; `805/805` Debug & ASan CTest, `180/180` expanded TSan, `128/128` live M6 `[gpu][metal4]`, `10/10` live Metal 4.1 goldens, `79/79` `XelloAppTests`, `12/12` `check_hygiene.sh`; [audit-sprint16-815a39d.md](docs/audits/audit-sprint16-815a39d.md)).
> - **Current Active Frontier:** **Sprint #17 (Post-Sprint #16 Audit Closure [`16 P0` / `54 P1` in [audit-post-sprint16-408122e.md](docs/audits/audit-post-sprint16-408122e.md)]: Wave 1 `kMulPrev2` *Gears of War 2* Act I + `XamNui*`/`XamInputGetKeystroke` *Forza 4* + `XamShowDeviceSelectorUI` *Viva Piñata* + *Fez*/*Halo 4* Playtest Fixes → `9–10/10` `in_game`; Wave 2 *MCLA* `VirtualHeap` RSS + TLSF `dma_index_cache` Residency; Wave 3 CPU/AOT/Bridge/Runtime/Net Concurrency Hardening; Wave 4 Release DMG Privacy/Signing Unblock; Real-HW Ref PNGs + 15-Min `playable_soak` Certifications & SSD Rotation Waves → `≥ 40 / 50` `Playable` v1.0 Gate)** — see **[Section 7](#7-phase-ii-roadmap-road-to--80-playable-commercial-library-sprints-717--v10-public-release-gate)**.

---

## 1. Executive Summary & Target Baseline

**Xello** is an Apple Silicon–native, ground-up Xbox 360 emulator engineered around the hardware strengths of modern M-series Macs running **macOS 27** and **Metal 4.1**. Rather than porting legacy Windows/x86-64/discrete-GPU/MoltenVK abstractions, Xello synthesizes battle-tested Xbox 360 emulation architecture from Xenia Canary and modular C++23 runtime engineering from ReXGlue SDK with a pure Apple Silicon UMA, TBDR, and Metal 4.1 design.

### 1.1 Grounding Research Reports
Every architectural decision, Apple API, C++23/Swift 6 idiom, Antigravity MCP workflow, and Post-Phase-9 retail bring-up sprint in this plan is grounded in the eight verified technical research dossiers indexed in [docs/research/README.md](docs/research/README.md):

1. [xenia-canary.md](docs/research/xenia-canary.md) — Xenon PPC64 JIT/HIR pipeline, hardened LL/SC reservations, 10 MiB eDRAM tile geometry (`7e3`, `20e4`, PWL, depth column swap), 320-context XMA/XMA2 audio, XEX2/VFS/kernel HLE, and why 4 KiB assumptions / MoltenVK / host geometry shaders hurt macOS.
2. [rexglue-sdk.md](docs/research/rexglue-sdk.md) — Acyclic modular CMake library DAG, `IGraphicsSystem` decoupling, deterministic $O(1)$ TLSF allocator, typed CVar hierarchy, ARM64 `FPCR` thread re-entry and timebase ordering fixes, and ReXGlue-inspired persistent AOT caching over `MAP_JIT`.
3. [apple-macos27-metal41.md](docs/research/apple-macos27-metal41.md) — `MacOSX27.2.sdk`-verified Metal 4.0/4.1 APIs (`MTL4*`, `MTLLanguageVersion4_1`, `RGB8/16/32*` texture buffers, `minLOD`, `MTLFloatingPointConversionRoundingMode`, `MTL4MeshRenderPipelineDescriptor`, `MTL4FX*`), zero-copy UMA `newBufferWithBytesNoCopy:`, `mach_vm_remap`, `MAP_JIT` W^X, AUHAL + `AudioWorkIntervalCreate` + `vDSP`, `GCControllerHomeButtonSettingsManager`, `LSSupportsGameMode`, and macOS 27 Liquid Glass UI rules.
4. [antigravity-apple-tooling.md](docs/research/antigravity-apple-tooling.md) — Verified host toolchain inventory, Antigravity MCP server capabilities and macOS platform boundaries (`sosumi`, `axiom`, `context7`, `mobilebuildmcp`, `memorydetective`, `lldb-mcp`, `pyghidra-mcp`, `cua-driver`, `impeccable`, `asc`), terminal sandbox collisions, and Developer ID notarization rules.
5. [xbox360-ecosystem-survey.md](docs/research/xbox360-ecosystem-survey.md) — Architectural survey of 11 Xbox 360 emulators, strict no-code-copying SPDX license firewall, retail compatibility insights (`gpu.readback_mode`, decal bias, `TowardZero`, atomic saves, `license_mask`, 40 Hz ProMotion, `INetworkSystem`), and Tier-1 real-hardware ground truth protocol.
6. [xbox360-hardware-and-dev-docs.md](docs/research/xbox360-hardware-and-dev-docs.md) — Primary Xbox 360 hardware specification catalog, 14 line-verified codebase hardware-accuracy findings, retail engine risk matrix, and 7-suite original `libxenon` hardware micro-test ROM strategy.
7. [ppc-to-arm64-translation.md](docs/research/ppc-to-arm64-translation.md) — Independent PowerPC → Apple Silicon ARM64 translation study (13 console & classic PowerPC Mac translators), live-verified M6 `FEAT_RPRES=1` (12-bit hardware `FRECPE`/`FRSQRTE`), and **14 code-anchored optimizations (`CPU-OPT-1..14`)**.
8. [xbox360-d3d9-to-metal41.md](docs/research/xbox360-d3d9-to-metal41.md) — Independent 3-way mapping of Xbox 360 Direct3D 9.0c+ (and D3D10-class Xenos extensions) → Xenos PM4/registers → native Metal 4.1, and **14 Sprint #2+ line-level GPU semantic gaps (`D3D9-GAP-01..14`)**.

### 1.2 Canonical Architectural Contract & Verified Baseline

| Dimension | Canonical Specification |
| :--- | :--- |
| **Identity, License & Deps** | Project **`Xello`** (**BSD-3-Clause** from-scratch core), C++23 namespace **`xello::*`**, Swift 6.4.2 app target **`XelloApp`**, narrow C/C++23 interop bridge **`XelloBridge`**, bundle ID **`com.xello.emulator`**. Third-party deps are **pinned Git submodules under `third_party/`** (offline sandbox builds, isolated from `-Wall -Wextra -Werror`); LGPL-2.1 deps (`libmspack`, minimal XMA/XMA2-only `ffmpeg-xma`) ship strictly as **embedded Developer ID–signed `.dylib`s** in `Contents/Frameworks/`. |
| **Target OS & Hardware Floor** | Hard minimum: **`macOS 27.0+`** (`MACOSX_DEPLOYMENT_TARGET = 27.0`), **`MTLGPUFamilyApple9`+ (Apple M3 / M4 / M5 / M6) + `MTLGPUFamilyMetal4`**. Startup asserts `supportsFamily(.apple9) && supportsFamily(.metal4)` (unconditionally guaranteeing Apple Silicon Dynamic Caching, hardware Mesh Shaders, and pure Metal 4.1 `MTLLanguageVersion4_1`), while dynamically detecting M5/M6 (`Apple10`/`Apple11`) Neural Accelerators (`MTLTensor` FP8/FP4), `FEAT_AFP`/`FEAT_CSSC`/`FEAT_RPRES` (12-bit `FRECPE`/`FRSQRTE`, verified `= 1` on M6), and M6 3-tier `2S+4P+6E` topology at runtime. Reference host: macOS `27.2.1` (`MacOSX27.2.sdk`), Apple M6 (16 GiB UMA, `hw.pagesize = 16384`, `hw.cachelinesize = 128`). |
| **Signing, Release & DoD** | Phases 0–8: **same-Team-ID local Apple Development signing** across `Xello.app` and embedded `Contents/Frameworks/*.dylib`s with `Xello.entitlements` (`com.apple.security.cs.allow-jit`, Hardened Runtime + Library Validation active; pure ad-hoc `-` signing is strictly a fallback for local non-Hardened-Runtime `Debug` builds or Phase 0 before embedded `.dylib`s when no Apple Development cert is configured); Phase 9: **Signed & Notarized DMG** (`xcodebuild -exportArchive` `method=developer-id` → `hdiutil` → `codesign` → `asc notarization submit/staple` → `spctl`). Every task passes CMake/Ninja + `xello-tests` (+ `mobilebuildmcp` when `app/`/`shaders/`/`project.yml` change) + read-only `xello-cli --games-dir ./games --smoke` (Phases 1+; `--full` at phase boundaries; optional `--system-update-dir ./SystemUpdate` for retail STFS/PIRS & XEX2 validation); local Conventional Commits only (never `git push` unprompted); **`games/`** and **`SystemUpdate/`** are strictly `.gitignore`d and **READ-ONLY** (core HLE stays 100% original from-scratch BSD-3-Clause with zero proprietary firmware required); **`.local-baselines/`** is strictly `.gitignore`d local-only harness output written exclusively by `xello-cli` (never manually edited, committed, or bundled). |
| **Compilers & Build Tools** | **Apple Clang `21.0.0`** (`-std=c++23`) for all linked C++23 targets; **Apple Swift `6.4.2`**; **CMake `4.5.1`** + **Ninja `1.13.2`** + `ccache`; **XcodeGen `2.49.0`**; **Xcode `27.2`** (`27B52`). Homebrew LLVM `23.1.6` is strictly restricted to offline `clang-tidy`/`clang-format`/`clangd` (never linked into app binaries). |
| **CPU Execution** | **Hybrid Tier-1 Fast SSA HIR → ARM64 Dynamic JIT** + **Tier-2 Background Persistent AOT Cache** loaded once into `MAP_JIT` on warm boot (`pthread_jit_write_protect_np(0)` → `sys_icache_invalidate()` → `(1)`). NEON for VMX128 (never SME2 in hot JIT); relaxed ARM64 memory ordering (no Rosetta TSO); `REV*` endian swaps; hardened 128 B reservation granules + `FEAT_LSE`; per-thread `FPCR` FTZ/DN init. |
| **Memory Subsystem** | Dedicated permanently-`PROT_READ\|PROT_WRITE` 16 KiB-aligned 512 MiB physical backing wrapped in one zero-copy `MTLBuffer` (`newBufferWithBytesNoCopy:`, `MTLStorageModeShared`); `mach_vm_remap` for `0xA0000000`/`0xC0000000`; JIT/runtime `+0x1000` offset for `0xE0000000`; 4 KiB software dirty table (128 KiB byte-per-page array) + `FEAT_CRC32` sub-page hashing (zero 16 KiB `SIGSEGV` storms); deterministic $O(1)$ TLSF `GuestAllocator`. |
| **GPU (Metal 4.1)** | Direct **Xenos UCODE → SSA IR → MSL 4.1 (`MTLLanguageVersion4_1`)** via async `MTL4Compiler` + unspecialized pipelines + `MTL4Archive`/`MTL4PipelineDataSetSerializer` (zero MoltenVK, zero SPIR-V, zero `libmetalirconverter`/DXIL, zero private AIR). `MTL4CommandAllocator`/`Buffer`/`Queue`, unified `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable`, `MTLTextureViewPool`, `MTLResidencySet`, explicit `MTL4VisibilityOptions` barriers, Metal 4.1 `RGB8/16/32*` texture buffers for `vfetch`, `minLOD`, `MTLFloatingPointConversionRoundingMode`, Object+Mesh shaders (`MTL4MeshRenderPipelineDescriptor`) for primitives & tessellation, Two-Tier 10 MiB eDRAM (**Tier-A Native TBDR Fast Path** + **Tier-B Bit-Exact ROV Path**), `MTL4FX*`, `CAMetalDisplayLink` 120 Hz VRR, EDR/HDR. |
| **Audio, Input & App UI** | 100% C++23 CoreAudio **AUHAL** + `AudioWorkIntervalCreate` + `os_workgroup_t` + Accelerate **`vDSP`** + 320-context XMA/XMA2 decoder; **`GameController`** + macOS 27 **`GCControllerHomeButtonSettingsManager`** + `LSSupportsGameMode = YES`; Swift 6.4.2 Liquid Glass UI hidden/unmounted during active gameplay; `swift-mlx` strictly off the emulation hot path. |
| **Raw Accuracy Policy** | **Raw Xenon/Xenos/NT-kernel hardware accuracy FIRST; per-title profiles (`profiles/*.toml`) & binary patches (`patches/*.patch.toml`) strictly as a very last resort.** **ZERO hardcoded Title-ID workarounds or branches in emulator C++/Obj-C++ core code.** Every fix must derive from verified Xbox 360 hardware/SDK behavior so the entire commercial library benefits automatically; `profiles/*.toml` may only record optional user display/tuning metadata or proven non-hardware-resolvable workarounds after raw accuracy is exhausted. |
| **Banned Deprecated macOS 27 APIs** | Never use `MTLStorageModeManaged`, `MTLBuffer/didModifyRange:`, `MTLBlitCommandEncoder/synchronizeResource:`, `MTLPixelFormatDepth24Unorm_Stencil8`, `MTLPixelFormatX24_Stencil8`, `MTLGPUFamilyMac2`, `MTLStoreActionOptions`, `drawPatches:`, `GCSupportsGameMode`, `NSSupportsAutomaticGraphicsSwitching`, `com.apple.security.cs.allow-unsigned-executable-memory`, or `com.apple.security.device.usb`. |

---

## 2. Repository & Directory Blueprint

### 2.1 Exact Directory Tree (`<REPO_ROOT>`)

```text
<REPO_ROOT>/
├── CMakeLists.txt                       # Root CMake 4.5+ (16 core static libs + xello-cli + xello-tests)
├── CMakePresets.json                    # macos-arm64-debug, macos-arm64-profile, macos-arm64-release
├── project.yml                          # XcodeGen 2.49.0 spec -> generates Xello.xcodeproj
├── .gitignore                           # Strictly ignores games/, SystemUpdate/, .local-baselines/, *.iso, *.xex, *.lex, *.xzp, *.xtt, *.zar, build/, .asc/artifacts/
├── games/                               # [GITIGNORED, READ-ONLY, NEVER BUNDLED] Local user Xbox 360 disc/package corpus (e.g., Halo 4 Redump XGD3 Disc 1)
├── SystemUpdate/                        # [GITIGNORED, READ-ONLY, NEVER BUNDLED] Optional local retail 2.0.17559.0 system update (STFS/PIRS & retail XEX2 validation; never reverse-engineered into source)
├── .mobilebuildmcp/
│   └── config.yaml                      # Persisted MobileBuildMCP defaults (scheme: XelloApp, arch: arm64)
├── .clang-format                        # C++23 formatting rules
├── .clang-tidy                          # Static analysis rules (invoked via Homebrew LLVM 23)
├── .swiftlint.yml                       # SwiftLint 0.65.1 rules for XelloApp
├── AGENTS.md                            # Canonical agent operational handbook & locked-in ADRs
├── IMPLEMENTATION_PLAN.md               # This executable engineering plan
├── cmake/
│   ├── SetupAppleToolchain.cmake        # Pins Apple Clang 21, -std=c++23, arm64, macOS 27.0, ccache
│   └── XelloTargets.cmake              # Target macro + automatic xello::* alias export (ReXGlue pattern)
├── docs/
│   ├── ARCHITECTURE.md                  # Canonical system architecture specification
│   ├── REFERENCE_HANDBOOK.md            # Master Xenon/Xenos/M6 engineering handbook (49 field notes, P0-P2/D3D9-GAP/CPU-OPT)
│   ├── PRODUCT.md                       # Impeccable product intent
│   ├── DESIGN.md                        # Verified MacOSX27.2.sdk Liquid Glass surface/token spec
│   ├── audits/                          # 17 sprint & subsystem audits (indexed in docs/audits/README.md)
│   └── research/                        # 8 technical research dossiers (indexed in docs/research/README.md)
│       ├── README.md
│       ├── xenia-canary.md
│       ├── rexglue-sdk.md
│       ├── apple-macos27-metal41.md
│       ├── antigravity-apple-tooling.md
│       ├── xbox360-ecosystem-survey.md
│       ├── xbox360-hardware-and-dev-docs.md
│       ├── ppc-to-arm64-translation.md
│       └── xbox360-d3d9-to-metal41.md
├── third_party/                         # Pinned Git submodules (deterministic commits, offline sandbox builds, isolated from xello-* warnings)
│   ├── xbyak_aarch64/                   # ARM64 JIT assembler (Apache-2.0, static)
│   ├── tlsf/                            # Two-Level Segregated Fit O(1) allocator (BSD-3-Clause, static)
│   ├── libmspack/                       # LZX decompression for XEX2 (LGPL-2.1: embedded .dylib in Contents/Frameworks/, Developer ID-signed in Release)
│   ├── zarchive/                        # .zar compressed disc image support (MIT-0, static)
│   ├── zstd/                            # Zstandard backend for ZArchive & AOT cache compression (BSD-3-Clause, static)
│   ├── ffmpeg-xma/                      # Minimal libavcodec XMA/XMA2-only build (LGPL-2.1: embedded .dylib in Contents/Frameworks/, Developer ID-signed in Release)
│   ├── spdlog/                          # Structured C++23 logging backend (paired with os_log)
│   ├── tomlplusplus/                    # TOML parser for CVars, per-game profiles, and patches
│   └── catch2/                          # Catch2 v3 C++23 unit test framework
├── include/
│   └── xello/                          # Public module headers (#pragma once, <xello/...>)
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
│       ├── net/                         # network_system.h (INetworkSystem, Bonjour System Link, loopback)
│       ├── runtime/                     # emulator.h, title_profile.h, patcher.h, telemetry.h, playtest_harness.h
│       └── bridge/                      # xello_bridge.h, xello_bridge_types.h, module.modulemap
├── src/
│   ├── base/                            # Target: xello-base
│   ├── memory/                          # Target: xello-memory
│   ├── cpu/
│   │   ├── ppc/                         # Target: xello-cpu-ppc
│   │   ├── hir/                         # Target: xello-cpu-hir
│   │   ├── a64/                         # Target: xello-cpu-a64
│   │   └── aot/                         # Target: xello-cpu-aot
│   ├── vfs/                             # Target: xello-vfs (host, gdfx, zarchive, stfs, xcontent/god)
│   ├── kernel/                          # Target: xello-kernel (xboxkrnl/, xam/, xbdm/, loader/)
│   ├── gpu/
│   │   ├── common/                      # Target: xello-gpu-common (IGraphicsSystem, NullGraphicsSystem, PM4)
│   │   ├── ucode/                       # Target: xello-gpu-ucode (UCODE -> SSA IR -> MSL 4.1)
│   │   └── metal4/                      # Target: xello-gpu-metal4 (Obj-C++23 Metal 4.1 + MetalFX 4.1)
│   ├── apu/                             # Target: xello-apu (100% C++23 AUHAL + AudioWorkInterval + vDSP + XMA2)
│   ├── hid/                             # Target: xello-hid (Obj-C++23 GameController + Keyboard + Null)
│   ├── net/                             # Target: xello-net (INetworkSystem + Network.framework Bonjour System Link + Loopback)
│   ├── runtime/                         # Target: xello-runtime (Emulator lifecycle, CVars, TOML profiles/patches)
│   ├── bridge/                          # Target: xello-bridge (Narrow C/C++23 XelloBridge facade)
│   └── cli/                             # Target: xello-cli (Headless emulator, VFS dump, shader/PPC CLI)
├── shaders/                             # Compiled into XelloShaders.metallib (MTLLanguageVersion4_1)
│   ├── edram/                           # edram_tile_resolve.metal, edram_rov_om.metal, edram_*_types.h
│   ├── texture/                         # tex_untile.metal, tex_decode_ctx1_dxt3a.metal, texture_compute_types.h
│   ├── primitives/                      # prim_rect_quad_mesh.metal, prim_point_sprite_mesh.metal, tess_patch_mesh.metal, prim_mesh_types.h
│   └── presentation/                    # present_blit.metal, neural_optical_flow.metal, present_types.h
├── app/                                 # Swift 6.4.2 macOS 27 Native App (Target: XelloApp)
│   ├── XelloApp.swift                  # @main SwiftUI App, MenuBar commands, Settings, single-instance Window("Xello", id: "main")
│   ├── Info.plist                       # LSSupportsGameMode=YES, LSApplicationCategoryType=public.app-category.games, NSBonjourServices
│   ├── PrivacyInfo.xcprivacy            # Apple Privacy Manifest
│   ├── Xello.entitlements              # com.apple.security.cs.allow-jit=true ONLY (Hardened Runtime + Library Validation)
│   ├── Resources/                       # Assets.xcassets (Liquid Glass AppIcon)
│   ├── Models/                          # DesignTokens, GameLibraryModels, SaveAndContentModels, ControllerSlot (InlineArray)
│   ├── Services/                        # EmulatorSession (~Copyable + RetainedEngineHandle), CompatibilityMatrixStore, SaveAndContentService, ProfileTomlService
│   └── Views/
│       ├── Library/                     # Operate mode: NavigationSplitView (.backgroundExtensionEffect() / .scrollEdgeEffectStyle) + Inspector
│       ├── Viewport/                    # Experience mode: CAMetalLayer NSView + CAMetalDisplayLink host
│       ├── Overlay/                     # GlassEffectContainer QuickPauseOverlay & non-glass PerformanceHudOverlay
│       ├── Settings/                    # Graphics (MetalFX/EDR/Neural Flow), Audio, Input (Guide Button + Anti-Drift Deadzones), System & Caches
│       └── Diagnostics/                 # Operate mode: HardwareDiagnosticsView (GPU tier, 16 modules, FEAT_RPRES ISA flags)
├── config/
│   └── default.config.toml              # Typed CVar defaults
├── profiles/                            # Declarative per-TitleID TOML profiles (e.g., 4D530919.toml)
├── patches/                             # Load-time TOML binary/memory patches (*.patch.toml)
├── packaging/
│   ├── ExportOptions.developer-id.plist # method=developer-id, signingStyle=automatic, teamID
│   └── THIRD_PARTY_LICENSES.md          # Complete permissive + LGPL-2.1 attribution & source-offer notice
├── scripts/
│   ├── build_core_for_xcode.sh          # CMake/Ninja wrapper invoked by Xcode Pre-Build phase
│   ├── gen_xcfilelists.sh               # Generates input/output .xcfilelist for zero-overhead Xcode incremental builds
│   ├── check_hygiene.sh                 # 12-gate repo hygiene, SPDX, matrix, CVar parity, link & DAG validator
│   ├── package_dmg.sh                   # Canonical DMG release pipeline with v1.0 honesty gate & entitlements audit
│   ├── certify_memory_5cycle.sh         # 5-cycle MallocStackLogging=1 CLI + GUI memorydetective soak & cold-launch KPI script
│   └── lint.sh                          # clang-format, clang-tidy (Homebrew LLVM 23), swiftlint, swift-format
└── tests/
    ├── unit/                            # Target: xello-tests (Catch2 + CTest)
    │   ├── base/                        # Clock/CNTVCT_EL0 ordering, CVar precedence, endian helpers, VBlank cadence
    │   ├── memory/                      # 512 MiB UMA, mach_vm_remap, 0xE0000000 +0x1000, 128 KiB dirty table + FEAT_CRC32, TLSF
    │   ├── cpu/                         # ppc/, hir/, a64/, aot/ + equivalence_classes.h (PPC64/VMX128/LL-SC/SMC/AOT parity)
    │   ├── vfs/                         # Host, GDFX ISO, ZArchive .zar, STFS, GOD/SVOD, OverlayDevice & multi-disc tests
    │   ├── kernel/                      # XEX2 decrypt/LZX, ordinal linking, NT sync objects, APC/DPC, r13 KPCR
    │   ├── gpu/                         # common/ (PM4/eDRAM/tiling), ucode/ (UCODE->MSL 4.1), metal4/ (live Metal 4.1 + ROV + Neural Flow)
    │   ├── apu/                         # 320-ctx XMA1/XMA2 state machine, packet straddling, loop-end, SPSC ring, vDSP
    │   ├── hid/                         # AtomicGamepadSlot, deadzone mapping, rumble coalescing, 4-player hot-plug
    │   ├── net/                         # Bonjour System Link LAN, real UDP/TCP loopback, QoS payloads
    │   └── runtime/                     # Emulator E2E lifecycle, TOML profiles/patches, playtest harness, bridge tests
    ├── integration/                     # Target: XelloAppTests (XCTest via mobilebuildmcp)
    │   ├── Metal4CoreTests.swift        # Live MTL4CommandQueue/Allocator/ArgumentTable/TextureViewPool/RGB* vfetch
    │   ├── EDRamGoldenTests.swift       # Offscreen Tier-A & Tier-B ROV 7e3/20e4/PWL/MSAA SSIM golden-PNG tests
    │   ├── MetalFXTests.swift           # MTL4FXSpatialScaler, MTL4FXTemporalScaler, MTL4FXFrameInterpolator
    │   ├── BridgeInteropTests.swift     # Swift 6.4.2 <-> C++23 Span, ~Copyable, InlineArray, @c callback tests
    │   └── Sprint13AppHardeningTests.swift # Single-window, deadzones, FEAT_RPRES, STFS validation, matrix aliases
    ├── ui/                              # cua-driver native macOS GUI regression scripts (run_cua_qa.sh, cua_qa_plan.json)
    ├── hw_fixtures/                     # 10 independent BSD-3-Clause hardware micro-test ROM goldens
    └── playtest/                        # Playtest templates & 10 real-hardware Xbox 360 reference specs
```

### 2.2 CMake 4.5+ Module DAG (16 Core Libraries + CLI + Tests)

Every core C++23 library is declared via `xello_add_library()` in `cmake/XelloTargets.cmake`, exporting `xello::<name>` aliases cleanly (mirroring ReXGlue's acyclic target discipline). Concrete GPU/Audio/Input/Network implementations never leak upward into `xello-kernel` or `xello-cpu-*`; all cross-subsystem interaction traverses `IGraphicsSystem`, `IAudioSystem`, `IInputSystem`, and `INetworkSystem`.

```mermaid
flowchart TD
    base["xello-base"]
    mem["xello-memory"]
    vfs["xello-vfs"]
    hir["xello-cpu-hir"]
    ppc["xello-cpu-ppc"]
    a64["xello-cpu-a64"]
    aot["xello-cpu-aot"]
    gpuc["xello-gpu-common (IGraphicsSystem, PM4)"]
    ucode["xello-gpu-ucode (UCODE to SSA to MSL 4.1)"]
    mtl4["xello-gpu-metal4 (Metal 4.1 and MetalFX)"]
    apu["xello-apu (IAudioSystem, AUHAL, XMA2)"]
    hid["xello-hid (IInputSystem, GCController)"]
    net["xello-net (INetworkSystem, Bonjour System Link)"]
    krnl["xello-kernel (XEX2, xboxkrnl, xam, xbdm)"]
    rt["xello-runtime (Emulator, Patcher, Profiles)"]
    br["xello-bridge (XelloBridge C/C++23 ABI)"]
    cli["xello-cli"]
    tst["xello-tests"]
    shaders["XelloShaders.metallib (Metal 4.1)"]
    app["XelloApp (Swift 6.4.2 + XcodeGen)"]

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
    net --> base
    krnl --> mem
    krnl --> vfs
    krnl --> ppc
    krnl --> a64
    krnl --> gpuc
    krnl --> apu
    krnl --> hid
    krnl --> net
    rt --> krnl
    rt --> aot
    rt --> mtl4
    rt --> apu
    rt --> hid
    rt --> net
    br --> rt
    cli --> rt
    tst --> rt
    app --> br
    app --> shaders
```

| # | CMake Target | Namespace | Dependencies | Primary Responsibility |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `xello-base` | `xello::base` | System (`os_log`, `libkern`), `spdlog`, `toml++` | Platform primitives, `CNTVCT_EL0` ordered clock, typed CVars (`CLI > Env > TOML > default`), QoS threads, endian/bit helpers, `os_signpost`. |
| 2 | `xello-memory` | `xello::memory` | `xello-base`, `tlsf` | 4 GiB + 16 KiB VA map, 512 MiB permanently-RW backing, `mach_vm_remap` (`0xA0000000`/`0xC0000000`), `+0x1000` `0xE0000000`, 4 KiB software dirty table (128 KiB byte-per-page array) + `FEAT_CRC32`, TLSF `GuestAllocator`. |
| 3 | `xello-cpu-hir` | `xello::cpu::hir` | `xello-base` | SSA HIR opcodes, `HIRBuilder`, CFG/ContextPromotion/ConstantProp/DCE/Late-MemorySequenceCombination/RegAlloc passes. |
| 4 | `xello-cpu-ppc` | `xello::cpu::ppc` | `xello-cpu-hir`, `xello-memory` | `alignas(128) PPCContext`, Xenon PPC64 + VMX128 decoder, `PPCTranslator` → HIR emitters, `FPSCR` host sync. |
| 5 | `xello-cpu-a64` | `xello::cpu::a64` | `xello-cpu-hir`, `xello-cpu-ppc`, `xello-memory`, `xbyak_aarch64` | Tier-1 ARM64 Dynamic JIT, `MAP_JIT` code cache, NEON VMX128, `REV*`, hardened 128 B LL/SC + `FEAT_LSE`, thunks, JIT PC symbol table. |
| 6 | `xello-cpu-aot` | `xello::cpu::aot` | `xello-cpu-hir`, `xello-cpu-a64`, `xello-cpu-ppc`, `zstd` | Runtime CFG profiler, Tier-2 background optimizing compiler (Efficiency cores), content-addressed AOT cache, warm-boot `MAP_JIT` loader, SMC invalidation. |
| 7 | `xello-vfs` | `xello::vfs` | `xello-base`, `zarchive`, `zstd` | `VirtualFileSystem` + `HostPathDevice`, `DiscImageDevice` (GDFX ISO), `DiscZArchiveDevice` (`.zar`), `StfsContainerDevice`, `XContentContainerDevice` (GOD/SVOD). |
| 8 | `xello-gpu-common` | `xello::gpu` | `xello-memory` | `IGraphicsSystem` interface, `NullGraphicsSystem`, Xenos R500 registers/formats/tile math, PM4 ring buffer & packet disassembler, `CommandProcessor`. |
| 9 | `xello-gpu-ucode` | `xello::gpu::ucode` | `xello-gpu-common` | Xenos VLIW UCODE disassembler, control-flow structurer, SSA shader IR, direct **MSL 4.1** (`MTLLanguageVersion4_1`) emitter. |
| 10 | `xello-gpu-metal4` | `xello::gpu::metal4` | `xello-gpu-common`, `xello-gpu-ucode`, `Metal`, `MetalFX`, `QuartzCore` | Obj-C++23 Metal 4.1 engine: zero-copy `guestRAMBuffer`, `MTL4*` queues/allocators/tables/pools/residency, Tier-A TBDR & Tier-B ROV eDRAM, Mesh shaders, `MTL4Archive`, `MTL4FX*`, EDR. |
| 11 | `xello-apu` | `xello::apu` | `xello-memory`, `AudioToolbox`, `CoreAudio`, `Accelerate`, `ffmpeg-xma` | `IAudioSystem`, 100% C++23 AUHAL + `AudioWorkIntervalCreate` + `os_workgroup_t` + `vDSP`, lock-free SPSC ring, 320-context XMA/XMA2 decoder, `NullAudioSystem`. |
| 12 | `xello-hid` | `xello::hid` | `xello-base`, `GameController`, `CoreHaptics` | `IInputSystem`, Obj-C++23 `GCController` + `GCDeviceHaptics` + macOS 27 `GCControllerHomeButtonSettingsManager`, keyboard mapper, `NullInputSystem`. |
| 13 | `xello-net` | `xello::net` | `xello-base`, `Network.framework` | Pure C++23 `INetworkSystem`, `MacNetworkSystem` (`Network.framework` + Bonjour `_xello-syslink._udp` System Link LAN + virtual `10.36.x.y` `XnAddr`/`XnKey` registry + QoS + opt-in REST), `SystemLinkLoopbackBus`, `NullNetworkSystem`. |
| 14 | `xello-kernel` | `xello::kernel` | `xello-memory`, `xello-vfs`, `xello-cpu-ppc`, `xello-cpu-a64`, `xello-gpu-common`, `xello-apu`, `xello-hid`, `xello-net`, `libmspack` | XEX2 decryptor/LZX loader, `ExportResolver`, `KernelState`, `ObjectTable`, `XThread`/`KPCR`, lock-free `RtlCriticalSection`, APC/DPC, `xboxkrnl.exe`, `xam.xex`, `xbdm.xex`. |
| 15 | `xello-runtime` | `xello::runtime` | `xello-kernel`, `xello-cpu-aot`, `xello-gpu-metal4`, `xello-apu`, `xello-hid`, `xello-net` | Top-level `Emulator` lifecycle orchestrator, per-TitleID TOML profile loader, binary/memory patcher + `PatchUserOverrideStore`, playtest harness, telemetry snapshots. |
| 16 | `xello-bridge` | `xello::bridge` | `xello-runtime` | Narrow, template-free C/C++23 interop boundary (`XelloBridge`, `module.modulemap`) consumed by Swift 6.4.2 (`Span`, `~Copyable`, `InlineArray`, `@c`). |
| CLI | `xello-cli` | — | `xello-runtime` | Headless test runner, deterministic frame benchmark, `vfs-dump`, offline UCODE→MSL dump, PPC disassembler. |
| Tests | `xello-tests` | — | `xello-runtime`, `Catch2` | Automated C++23 CTest suite across base, memory, PPC/VMX128/JIT, VFS, kernel, PM4/UCODE, and XMA2. |

### 2.3 `CMakePresets.json` Configuration Outline

Three presets strictly pin **Apple Clang 21.0.0** (`/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++`), Ninja `1.13.2`, `CMAKE_CXX_STANDARD=23`, `CMAKE_OSX_ARCHITECTURES=arm64`, `CMAKE_OSX_DEPLOYMENT_TARGET=27.0`, `CMAKE_EXPORT_COMPILE_COMMANDS=ON`, and `ccache`:

- **`macos-arm64-debug`**: `-O0 -g -DXELLO_DEBUG=1` (fast incremental dev & LLDB inspection).
- **`macos-arm64-profile`**: `-O2 -g -fno-omit-frame-pointer -DXELLO_PROFILE=1` (**mandatory** preset for Instruments / `axiom_xcprof_*` / `memorydetective` / `axiom_xcsym_*` accurate unwinding).
- **`macos-arm64-release`**: `-O3 -g -flto=thin -DNDEBUG` (paired with `DWARF with dSYM File` in Xcode archive for crash symbolication and release distribution).

### 2.4 XcodeGen `project.yml` Outline

```yaml
name: Xello
options:
  bundleIdPrefix: com.xello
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
  XelloApp:
    type: application
    platform: macOS
    sources:
      - path: app
        excludes: ["Info.plist", "Xello.entitlements"]
      - path: shaders
        includes: ["**/*.metal"]                  # Compiled via Xcode Metal Toolchain into XelloShaders.metallib
    info:
      path: app/Info.plist
    entitlements:
      path: app/Xello.entitlements
    preBuildScripts:
      - name: "Build Xello C++23 Core (CMake/Ninja + libtool merge + LGPL dylib staging)"
        # Normalizes ${CONFIGURATION} (Debug/Profile/Release) -> lowercase CMake preset,
        # builds all 15 static libs + permissive static submodules into libxello_core.a via libtool -static,
        # and stages LGPL-2.1 .dylibs (libmspack Phase 1+, ffmpeg-xma Phase 6+) for Contents/Frameworks/.
        script: "${SRCROOT}/scripts/build_core_for_xcode.sh ${CONFIGURATION}"
        inputFileLists: ["${SRCROOT}/build/xcode_core_inputs.xcfilelist"]
        outputFileLists: ["${SRCROOT}/build/xcode_core_outputs.xcfilelist"]
    settings:
      base:
        PRODUCT_BUNDLE_IDENTIFIER: com.xello.emulator
        PRODUCT_NAME: Xello
        METAL_LIBRARY_FILE_BASE: XelloShaders    # Verified Xcode 27.2 setting -> emits XelloShaders.metallib
        MTL_ENABLE_DEBUG_INFO: INCLUDE_SOURCE
        SWIFT_INCLUDE_PATHS: "$(SRCROOT)/include/xello/bridge"
        LD_RUNPATH_SEARCH_PATHS: ["$(inherited)", "@executable_path/../Frameworks"]
        OTHER_LDFLAGS:
          - "-lxello_core"                       # Merged archive (15 libxello-*.a + permissive static submodules via libtool -static)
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

  XelloAppTests:
    type: bundle.unit-test
    platform: macOS
    sources:
      - path: tests/integration
    dependencies:
      - target: XelloApp

schemes:
  XelloApp:
    build:
      targets:
        XelloApp: all
        XelloAppTests: [test]
    test:
      gatherCoverageData: true
      targets:
        - XelloAppTests
    profile:
      config: Profile
```

> **Note on SwiftPM C++23 Packages:** If any auxiliary local SwiftPM package (e.g., `Packages/XelloKit`) wraps C++23 code directly, its `Package.swift` **must** specify `cxxLanguageStandard: .cxx2b` (or `.gnucxx2b`) — Xcode 27.2's `PackageDescription` rejects `.cxx23`, while `.cxx2b` compiles with `__cplusplus == 202302L`.

### 2.5 `app/Xello.entitlements` & `app/Info.plist` Keys

**`app/Xello.entitlements` (Minimal, Hardened Runtime + Developer ID Compliant):**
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
- `CFBundleIdentifier`: `com.xello.emulator`
- `LSMinimumSystemVersion`: `27.0`
- `LSSupportsGameMode`: `true` (**required** on macOS 26/27 — doubles Bluetooth controller polling, throttles background daemons, prioritizes CPU/GPU)
- `LSApplicationCategoryType`: `public.app-category.games`
- **Explicitly Omitted:** `GCSupportsGameMode` (deprecated iOS 18 key), `NSSupportsAutomaticGraphicsSwitching` (obsolete Intel dual-GPU key).

---

## 3. Antigravity Apple Development Workflow & Tooling Protocol

Every implementation phase integrates Antigravity's verified Apple MCP servers and skills while respecting strict **macOS platform boundaries** and **terminal sandbox constraints** audited in [antigravity-apple-tooling.md](docs/research/antigravity-apple-tooling.md).

### 3.1 Operating Protocol by Activity

| Activity | Primary MCP / Skill | Mandatory Procedure & Guardrails |
| :--- | :--- | :--- |
| **Apple API & Metal 4.1 Verification** | `sosumi` + `axiom` + `context7_context7` | Query `sosumi` (`searchAppleDocumentation`, `fetchAppleDocumentation`, `fetchAppleVideoTranscript`) and `axiom` (`axiom_search_skills` with `source:"apple"\|"axiom"`, sectioned `axiom_read_skill` — never full reads on large skills). **Always verify protocol conformances and `@available(macOS 27, *)` directly in `MacOSX27.2.sdk` headers / `.swiftinterface`.** Use `context7_context7` (`resolve-library-id` → `query-docs`, max 3 calls/tool) for CMake 4, Catch2, FFmpeg, zstd, and toml++. |
| **C++23 Core Build & Unit Tests** | `cmake` + `ninja` + `ctest` (sandboxed) | Run `cmake --preset macos-arm64-debug`, `cmake --build --preset ...`, and `ctest --preset ...` inside the terminal sandbox, setting `CLANG_MODULE_CACHE_PATH=/tmp/clang-module-cache` when Apple framework headers are included. Run `clang-tidy` / `clang-format` via `/opt/homebrew/opt/llvm/bin/`. |
| **macOS App Build, Metal Shaders & Integration Tests** | `mobilebuildmcp` (+ `/opt/homebrew/bin/xcproject`) | **First call in every session:** `session_show_defaults` (never run in parallel with `discover_projs`). Then `build_macos`, `test_macos` (with `-enableCodeCoverage YES`), `launch_mac_app`, `stop_mac_app`, `get_coverage_report`, `get_file_coverage`. Use `xcproject inspect` for fast read-only `.xcodeproj` checks. |
| **CPU JIT & Microarch Profiling** | `axiom_xcprof_*` (`Profile` config) | Run `axiom_xcprof_doctor` once. Record with `axiom_xcprof_record` (`Time Profiler`, `CPU Counters`, `Processor Trace`, `Audio System Trace`; pass `allowLaunch: true` when launching headless binaries). Gate PRs with `axiom_xcprof_compare(failOnRegression: true, thresholdPct: 3.0)`. |
| **Memory, Leaks, Hitches, Hangs & macOS Logs** | `memorydetective` (`Profile` config) | Launch target with **`MallocStackLogging=1`** (mandatory on macOS 26+ for `leaks --outputGraph`). Use `captureMemgraph` → `analyzeMemgraph` → `findCycles` → `classifyCycle` → `analyzeAbandonedMemory` → `verifyFix`. Profile `Metal System Trace` / `Game Performance` / `Animation Hitches` / `App Launch` via `recordTimeProfile` (or `recordViaInstrumentsApp` fallback) → `summarizeTrace` → `analyzeMemoryFootprint` / `analyzeAllocations` / `analyzeAnimationHitches` / `analyzeHangs` → `compareTracesByPattern`. Capture macOS Unified Logs (`com.xello.emulator`) via **`logShow` / `logStream`**. |
| **GPU Draw-Call & Shader Inspection** | Xcode Metal Debugger (`.gputrace`) | Wire a developer hotkey/CLI flag calling `MTLCaptureManager` (`MTLCaptureDestination.gpuTraceDocument`) to capture `.gputrace` bundles for individual Xenos draw calls, `MTL4ArgumentTable` slots, and eDRAM tiles (not covered by `xctrace`). |
| **Crash Symbolication & Native JIT Debugging** | `axiom_xcsym_*` + `lldb-mcp` (+ `pyghidra-mcp`) | Symbolicate `.ips` crashes with `axiom_xcsym_verify` → `axiom_xcsym_crash` (honor partial-report exit codes `3`/`4`/`7`; route `hang_report` to `memorydetective` `analyzeHangs`). Resolve `MAP_JIT` frames via Xello's runtime JIT PC→guest-PPC symbol table and inspect live traps/registers with **`lldb-mcp`** (`debugger_list`, `command`). Use `pyghidra-mcp` strictly for open-source homebrew/test XEX2 ABI & ordinal verification. |
| **macOS 27 Liquid Glass UI Craft & GUI QA** | `impeccable` + `axiom` + `cua-driver` | Load `impeccable context` + `craft-floor.md` (`Operate` mode for Library/Settings/Inspector; `Experience` mode for Viewport). Fill Impeccable's missing `macos.md` with Axiom's `axiom-design--liquid-glass`, `axiom-macos--*`, Xcode 27.2 Liquid Glass docs, and `sosumi` HIG. Run `liquid-glass-auditor`, `swiftui-performance-analyzer`, `accessibility-auditor`. Automate native macOS GUI QA background-safely with **`cua-driver`** (`check_permissions({prompt:false})`, `agent_display`, `launch_app`, `get_window_state`, `run_steps({observe:{}})`, `invoke_menu`, `verify_state`, `start_recording`/`stop_recording`). |
| **Developer ID Signing & DMG Notarization** | `asc` + `xcodebuild -exportArchive` + `hdiutil`/`codesign`/`spctl` | Phases 0–8 use same-Team-ID local **Apple Development** signing across `Xello.app` & embedded `Contents/Frameworks/*.dylib`s with `Xello.entitlements` (`allow-jit`, Hardened Runtime + Library Validation active; pure ad-hoc `-` is strictly a local non-Hardened-Runtime `Debug` fallback when no Apple Development cert is configured). In Phase 9: run `asc auth status`, `asc doctor`, `asc xcode doctor` first; archive via `asc xcode archive`; export via **`xcodebuild -exportArchive`** (`ExportOptions.developer-id.plist` with `method=developer-id` — `asc xcode export` lacks `developer-id`); sign embedded LGPL `.dylib`s & `.dmg`; submit via `asc notarization submit --wait`; staple `.dmg` directly (`asc notarization staple --confirm`); verify with `asc notarization validate` & `spctl`. Always confirm with user before mutating/notarizing. |

### 3.2 Hard Platform Boundaries & Terminal Sandbox Routing Rules

| Verified Constraint / Trap | Root Cause | Mandatory Xello Rule |
| :--- | :--- | :--- |
| **`mobilebuildmcp` `screenshot` / `snapshot_ui` / `debugging`** | `targetPlatforms` is iOS/Simulator-only | **Never call for macOS Xello.** Use **`cua-driver`** for macOS screenshots/AX/GUI automation and **`lldb-mcp`** for macOS LLDB debugging. |
| **`axiom_xclog_*`** | Targets iOS Simulators / physical iOS devices | **Never call for macOS Xello.** Use **`memorydetective` `logShow` / `logStream`** (`subsystem: "com.xello.emulator"`). |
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

### Phase 0: Repository Scaffolding, Hybrid CMake+XcodeGen Build, `Xello.entitlements`, CI & Antigravity MCP Harness Bring-Up

#### Goal
Establish a clean, warning-free hybrid C++23 (CMake 4.5+ / Ninja / Apple Clang 21) + Swift 6.4.2 (XcodeGen / `Xello.xcodeproj`) build graph with all 15 static library skeletons, `XelloBridge`, `XelloShaders.metallib`, `Xello.entitlements`, headless CLI, Catch2/XCTest harnesses, and verified Antigravity MCP instrumentation before writing emulation logic.

#### Ordered Engineering Steps
1. **Create CMake Toolchain & Module Macros:**
   - Write `cmake/SetupAppleToolchain.cmake` pinning Apple Clang 21 (`/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++`), `-std=c++23`, `arm64`, `MACOSX_DEPLOYMENT_TARGET=27.0`, `ccache` launcher, and strict warning flags (**`-Wall -Wextra -Werror`**) scoped strictly to `xello-*` targets under `src/` (never `third_party/`).
   - Write `cmake/XelloTargets.cmake` defining `xello_add_library()` with automatic `xello::*` CMake alias synthesis (ReXGlue pattern).
   - Write root `CMakeLists.txt` and `CMakePresets.json` (`macos-arm64-debug`, `macos-arm64-profile`, `macos-arm64-release`) declaring all 15 core library targets (`xello-base` through `xello-bridge`), `xello-cli`, and `xello-tests` (Catch2 + CTest).
2. **Pin Bootstrap Dependencies as Git Submodules (`third_party/`):**
   - Pin `Catch2`, `spdlog`, `tomlplusplus`, `tlsf`, and `xbyak_aarch64` as deterministic Git submodules under `third_party/` (isolated from `xello-*` warning flags, enabling **100% offline terminal sandbox builds** after initial clone; license headers verified as `BSD-3-Clause` / `MIT` / `BSL-1.0`).
3. **Create Stub Skeletons & Narrow Swift↔C++23 Bridge:**
   - Create minimal version/identity compilation units in each of the 15 `src/*` targets (`xello::base::VersionInfo()`), stamped with **BSD-3-Clause** headers.
   - Create `include/xello/bridge/xello_bridge.h`, `xello_bridge_types.h`, and `module.modulemap` exporting a clean, template-free C/C++23 ABI (`xello_engine_create`, `xello_engine_destroy`, `xello_version_string`) verifiable from Swift 6.4.2.
   - Create minimal `shaders/presentation/present_blit.metal` (`MTLLanguageVersion4_1` passthrough shader) to validate `XelloShaders.metallib` compilation end-to-end.
4. **Create XcodeGen Spec, Entitlements & App Shell Skeleton:**
   - Write `app/Xello.entitlements` (`com.apple.security.cs.allow-jit = true`; `com.apple.security.app-sandbox` omitted / `false`) configured for same-Team-ID local **Apple Development** signing during Phases 0–8 (preserving Hardened Runtime + Library Validation; pure ad-hoc `-` signing is only a fallback for local non-Hardened-Runtime `Debug` builds or Phase 0 before embedded `.dylib`s when no Apple Development cert is configured).
   - Write `app/Info.plist` (`CFBundleIdentifier = com.xello.emulator`, `LSMinimumSystemVersion = 27.0`, `LSSupportsGameMode = YES`, `LSApplicationCategoryType = public.app-category.games`).
   - Write `scripts/build_core_for_xcode.sh` and `scripts/gen_xcfilelists.sh`: normalize Xcode's capitalized `${CONFIGURATION}` (`Debug`/`Profile`/`Release`) to lowercase (`debug`/`profile`/`release`) before invoking `cmake --build --preset "macos-arm64-${cfg_lower}"` (preventing case-sensitive CMake preset and APFS path failures), merge all 15 `libxello-*.a` targets plus permissive static submodules (`xbyak_aarch64`, `tlsf`, `zarchive`, `zstd`, `spdlog`) into `build/macos-arm64-${cfg_lower}/lib/libxello_core.a` via `libtool -static`, and stage embedded LGPL-2.1 `.dylib`s (`libmspack` Phase 1+, `ffmpeg-xma` Phase 6+) with `@rpath` install names for embedding & signing into `Xello.app/Contents/Frameworks/` under the **same Team ID** as `Xello.app` (local Apple Development cert in Phases 1–8; Developer ID + `--timestamp` in Phase 9, retaining Hardened Runtime Library Validation; ad-hoc `-` only as a local non-Hardened-Runtime `Debug` fallback), skipping work in milliseconds when `.xcfilelist` inputs are unchanged.
   - Write `project.yml` and generate `Xello.xcodeproj` via `xcodegen generate`.
   - Write minimal `app/XelloApp.swift` verifying `XelloBridge` calls, enforcing the hard startup floor assertion **`device.supportsFamily(.apple9) && device.supportsFamily(.metal4)`** (M3/M4/M5/M6 + Metal 4.1), and displaying dynamically detected hardware telemetry (`Apple10`/`Apple11` Neural Accelerators, `FEAT_AFP`/`FEAT_CSSC`, `hw.nperflevels` core topology, `16 KiB` page size).
5. **Configure `.gitignore`, Linting, Formatting & `.mobilebuildmcp/config.yaml`:**
   - Create root `.gitignore` **explicitly ignoring `games/`, `SystemUpdate/`, `.local-baselines/`, `*.iso`, `*.xex`, `*.lex`, `*.xzp`, `*.xtt`, `*.zar`, `*.god`, `build/`, `.build/`, and `.asc/artifacts/`** so user-supplied Xbox 360 disc images (including `games/Halo 4 ... (Disc 1).iso`), optional local retail system updates (`SystemUpdate/`), and local regression artifacts are never staged, committed, or copied into `Xello.app` bundles. Verify `project.yml` source globs strictly exclude `games/`, `SystemUpdate/`, and `.local-baselines/`.
   - Add `.clang-format`, `.clang-tidy`, `.swiftlint.yml`, and `scripts/lint.sh` (invoking `/opt/homebrew/opt/llvm/bin/clang-tidy` on `compile_commands.json` + `swiftlint` + `xcrun swift-format`).
   - Persist `.mobilebuildmcp/config.yaml` pointing at `Xello.xcodeproj`, scheme `XelloApp`, `arch: arm64`, `bundleId: com.xello.emulator`.

#### Antigravity MCP / Skill Commands to Run
- `context7_context7`: `resolve-library-id` + `query-docs` for CMake 4 presets and Catch2 v3 CTest integration.
- `mobilebuildmcp`:
  1. `session_show_defaults` (first call, standalone)
  2. `session_set_defaults({projectPath: "<REPO_ROOT>/Xello.xcodeproj", scheme: "XelloApp", configuration: "Debug", arch: "arm64", bundleId: "com.xello.emulator", persist: true})`
  3. `build_macos` (verifies CMake pre-build, Apple Clang 21 linkage, Swift 6.4.2 interop, and Metal 4.1 Cryptex shader compilation)
  4. `test_macos({extraArgs: ["-enableCodeCoverage", "YES", "-resultBundlePath", ".build/Phase0.xcresult"]})` → `get_coverage_report`
- `xcproject inspect Xello.xcodeproj` (read-only settings audit).
- `axiom_xcprof_doctor` + `memorydetective` (`listTraceDevices`, `listTraceTemplates`) + `cua-driver` (`health_report`, `check_permissions({prompt: false})`) to validate the full profiling & QA environment on Day 1.

#### Automated Tests & Bring-Up Milestone
- **Unit (`ctest`):** `xello-tests` passes skeleton version/ABI smoke test; `xello-cli --version` prints Apple Clang 21 + M6 host telemetry.
- **Integration (`test_macos`):** `BridgeInteropTests.swift` calls `XelloBridge`, asserts `MTLCreateSystemDefaultDevice()` satisfies **`supportsFamily(.apple9) && supportsFamily(.metal4)`**, logs runtime-detected `Apple10`/`Apple11` + `FEAT_AFP`/`FEAT_CSSC` + core-tier topology, and loads `XelloShaders.metallib`.
- **Milestone:** `XelloApp` builds cleanly in `Debug`, `Profile`, and `Release` configurations, launches on macOS 27.2.1 with local Apple Development signing (or Phase-0 ad-hoc fallback when no Apple Development cert is configured) + `com.apple.security.cs.allow-jit`, and proves `pthread_jit_write_protect_supported_np() == 1`.

#### Exit Criteria & Quantitative KPIs
- Zero compiler warnings in `src/` and `app/` under Swift 6 strict concurrency and `-Wall -Wextra -Werror` (scoped to `xello-*` targets only).
- Incremental no-op `build_macos` completes in **< 2.0 s** (verified `.xcfilelist` cache hit).
- Clean `cmake --build --preset macos-arm64-debug` builds all 15 targets in **< 10 s** with Ninja + `ccache`.
- `codesign -d --entitlements :-` on built `Xello.app` confirms `com.apple.security.cs.allow-jit = true`, `app-sandbox` omitted (`false`), and zero unauthorized entitlements; `git status --ignored` confirms `games/` and `SystemUpdate/` are ignored & unmodified and absent from `Xello.app/Contents/Resources`.

---

### Phase 1: Core Foundations — `xello-base`, 512 MiB UMA Memory Subsystem, VFS & XEX2 Loader

#### Goal
Build the rock-solid Apple Silicon 16 KiB–native foundation: deterministic clock/CVar/logging infrastructure, the complete 4 GiB Xbox 360 virtual address map backed by a permanently-RW 512 MiB physical arena with zero-copy `mach_vm_remap` mirrors and 4 KiB `FEAT_CRC32` dirty tracking, a complete VFS supporting all major Xbox 360 container formats, and a full XEX2 decryptor/LZX loader.

#### Ordered Engineering Steps
1. **`xello-base` (`include/xello/base/`, `src/base/`):**
   - Implement `logging.h/.cc` bridging `spdlog` sinks and macOS Unified Logging (`os_log_create("com.xello.emulator", "base"|"memory"|"jit"|"kernel"|"gpu"|"apu"|"vfs")`) plus `os_signpost` interval helpers (`profiling.h`).
   - Implement typed CVar registry (`cvar.h/.cc`) with strict precedence (**CLI flags > Env vars > TOML config > defaults**) and late-registration support (`config/default.config.toml`).
   - Implement ARM64 ordered guest timebase clock (`clock.h/.cc`): read `CNTVCT_EL0` paired with `ISB` / acquire-release ordering (applying ReXGlue `v0.12.0`'s ARM64 tick-sequence lesson) and scale cleanly to Xbox 360's exact **49.875 MHz** Xenon timebase (`mftb`).
   - Implement Apple Silicon QoS thread helpers (`threading.h/.cc`) dynamically detecting `hw.nperflevels` core topology at runtime (adapting seamlessly across M3/M4/M5 2-tier P+E and M6 3-tier `2S+4P+6E` systems) and mapping guest/GPU threads to `QOS_CLASS_USER_INTERACTIVE` and background I/O/AOT/shader workers to `QOS_CLASS_UTILITY`.
2. **`xello-memory` (`include/xello/memory/`, `src/memory/`):**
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
3. **`xello-vfs` (`include/xello/vfs/`, `src/vfs/`):**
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
   - Wire `xello-cli vfs-dump`, the initial **`xello-cli --games-dir ./games --stage=vfs-xex`** compatibility harness command, and the optional read-only **`xello-cli --system-update-dir ./SystemUpdate --stage=vfs-xex`** validator to auto-discover every `.iso`/`.zar`/STFS/PIRS/GOD/folder in `games/` and optional `SystemUpdate/`, detect partition/package formats, and validate `default.xex` / system `.xex` & `.lex` loading.
4. **XEX2 Executable Loader (`include/xello/kernel/xex_module.h`, `src/kernel/loader/`):**
   - Pin `third_party/libmspack` as a Git submodule built strictly as an **embedded `.dylib` under `Contents/Frameworks/`** (LGPL-2.1 compliant, `@rpath`, signed with the **same Team ID** as `Xello.app` — local Apple Development cert in Phases 1–8 and Developer ID + `--timestamp` in Phase 9 — to satisfy Hardened Runtime Library Validation; ad-hoc `-` only on local non-Hardened-Runtime `Debug` fallback) for LZX decompression, and implement clean AES-128-CBC decryption for retail, devkit, and unencrypted homebrew XEX2 images using the standard public XEX2 session-decryption keys (with optional runtime overrides via `--xex.retail_key` / `XELLO_XEX_RETAIL_KEY` / local `keys.toml`; zero private/CPU/KV/NAND keys or BIOS dumps).
   - Parse `XEX2` headers, security info, optional headers (Execution ID / Title ID / Media ID, entry point, base address, default stack size, TLS template, import libraries, `.pdata` unwind tables), decompress raw/basic/LZX blocks into guest RAM at `0x82000000+`, and build the ordinal-based `ExportResolver` table (`(library, ordinal)` → HLE thunk/variable slot) plus multi-module DLL loader.

#### Antigravity MCP / Skill Commands to Run
- `sosumi`: `searchAppleDocumentation` for `mach_vm_remap`, `os_log`, `os_signpost` (verify against `MacOSX27.2.sdk/usr/include/mach/mach_vm.h`).
- `context7_context7`: `query-docs` for `tomlplusplus`, `zstd`, and `spdlog`.
- `pyghidra-mcp`: optionally inspect open-source homebrew `.xex` binaries (`import_binary`, `list_imports`, `list_exports`) to cross-verify XEX2 optional header offsets and ordinal import tables.
- `mobilebuildmcp`: `build_macos` + `test_macos`; inspect runtime Unified Logs via `memorydetective` `logShow({process: "xello-cli", subsystem: "com.xello.emulator", last: "2m"})`.

#### Automated Tests & Bring-Up Milestone
- **Unit (`ctest` — `tests/unit/base/`, `memory/`, `vfs/`, `kernel/`):**
  - Mirror coherence test: write through `0xA0000000 + off`, read identically from `0xC0000000 + off`, `physicalRAMBackingRW + off`, and `0xE0000000 + (off - 0x1000)`.
  - 16 KiB/4 KiB stress test: adjacent 4 KiB pages with mixed R/W/RO flags via `ShadowPageEntry`, `memory.protect_zero` allowing `0x1000–0x3FFF` probe without false fault, 128 KiB byte-per-page dirty table `STRB`/`SWPALB` + `FEAT_CRC32` sub-page change detection benchmark.
  - TLSF `GuestAllocator` randomized alloc/free fragmentation & $O(1)$ latency test.
  - VFS round-trip tests against synthetic **Redump XGD3 (`0x02080000`)**, **Redump XGD2 (`0x0FD90000`)**, **trimmed XISO (`0x00000000`)**, `.zar`, STFS, GOD, and host-path fixtures.
  - XEX2 loader tests parsing synthetic uncompressed, basic-block, and LZX-compressed XEX2 fixtures and validating `.pdata` & ordinal import resolution.
- **Live Phase-1 Milestone (`games/` & Optional `SystemUpdate/` Smoke Test):** Run `xello-cli --games-dir ./games --stage=vfs-xex --smoke` against the local Redump XGD3 disc image **`games/Halo 4 (France, Canada) (En,Ja,Fr,De,Es,It,Nl,Pt,No,Da,Fi,Zh,Ko,Pl,Ru) (Disc 1).iso`** (8,738,846,720 bytes) and optionally `xello-cli --system-update-dir ./SystemUpdate --stage=vfs-xex --smoke`:
  1. Auto-detect Redump XGD3 partition at offset **`0x02080000`** (`MICROSOFT*XBOX*MEDIA` verified at `0x02090000`) and enumerate the GDFX directory tree (`default.xex`, `.map` packs, multi-disc assets).
  2. Read, decrypt (AES-128-CBC), and LZX-decompress `default.xex` cleanly into guest RAM (`0x82000000+`), emitting JSON telemetry with Title ID, Media ID, entry point, `.pdata` function count, TLS template, and complete `xboxkrnl.exe`/`xam.xex` ordinal import inventory.
  3. Validate real retail **STFS/PIRS** package parsing (`su20076000_00000000`, `FFFE07DF00000001/02/06/08`) and broad **XEX2** decryption/LZX/DLL import-ordinal coverage (`dash.xex`, `AvatarEditor.xex`, `Xna_TitleLauncher.xex`, `dash.ClosedCaptionDll.xex`, `dash.*.xex`) from read-only `SystemUpdate/` (never modifying, reverse-engineering into source, or shipping any file from it), plus any additional titles dropped into `games/`.

#### Exit Criteria & Quantitative KPIs
- 100% pass rate on Memory, VFS (XGD3/XGD2/XISO/ZAR/STFS/GOD/Host), and XEX2 Catch2 suites with **> 85%** line coverage (`get_coverage_report`).
- Live `xello-cli --games-dir ./games --stage=vfs-xex` mounts Halo 4 Disc 1 (XGD3) and decompresses its `default.xex` in **< 1.5 s** with zero checksum/LZX/mapping errors.
- `FEAT_CRC32` hash throughput **> 8 GB/s** per core on Apple M6 (< 0.5 µs per 4 KiB sub-page).
- Zero host `SIGSEGV` faults triggered by normal guest RAM reads/writes across `0xA0000000`/`0xC0000000`/`0xE0000000`.
- Combined metadata footprint (`ShadowPageEntry[1,048,576]` + 128 KiB dirty table + `VirtualHeap`/`PhysicalHeap` bitmaps) **≤ 8 MiB** outside the 512 MiB physical backing.

---

### Phase 2: Xenon PPC64 Frontend, SSA HIR, and Tier-1 ARM64 Dynamic JIT

#### Goal
Implement the complete Xenon PPC64 + VMX128 frontend, fast sub-millisecond SSA HIR compiler, and Apple Silicon–native Tier-1 ARM64 JIT backend executing inside `MAP_JIT` with full NEON VMX128 lowering, big-endian `REV*` fusion, hardened 128-byte LL/SC reservations + `FEAT_LSE`, and exact `FPCR` FTZ/DN semantics.

#### Ordered Engineering Steps
1. **`xello-cpu-hir` (`include/xello/cpu/hir/`, `src/cpu/hir/`):**
   - Define typed SSA HIR (`Instr`, `Value`, `Block`, `HIRBuilder`, `opcodes.h`) covering integer (i8–i64), scalar float (f32/f64), `VEC128`, context load/store, guest memory load/store, endian swap, atomic LL/SC & CAS, barriers, and control flow.
   - Implement Xenia-proven fast compiler pass pipeline (`src/cpu/hir/passes/`):
     1. `ControlFlowAnalysisPass` & `ControlFlowSimplificationPass`
     2. `ContextPromotionPass` (promotes hot `PPCContext` slots into SSA values; honor `--store_all_context_values` debug CVar)
     3. `ConstantPropagationPass`, `SimplificationPass`, `ValueReductionPass`, `DeadCodeEliminationPass`
     4. Late **`MemorySequenceCombinationPass`** (fuses `ByteSwap` + `Load`/`Store` so A64 emits clean `LDR`/`STR` + `REV*`)
     5. `RegisterAllocationPass` (linear-scan tuned for ARM64's 31 GPRs and **32 NEON registers `v0`–`v31`**).
2. **`xello-cpu-ppc` (`include/xello/cpu/ppc/`, `src/cpu/ppc/`):**
   - Define **`struct alignas(128) PPCContext`** (128-byte Apple Silicon / Xenon cache-line aligned, eliminating cross-thread false sharing): `r[32]`, `f[32]`, `v[128]` (VMX128), `lr`, `ctr`, `cr0..cr7`, `xer`, `msr`, `fpscr`, `vscr`, and per-thread 128-byte reservation granule slot.
   - Implement 32-bit fixed-width PPC64 + VMX128 table-driven decoder (`ppc_decoder.cc`) and basic-block scanner (`ppc_frontend.cc`, utilizing XEX2 `.pdata` bounds + branch discovery).
   - Implement HIR emitters: `ppc_emit_alu.cc`, `ppc_emit_fpu.cc`, `ppc_emit_vmx128.cc` (all 128 vector registers, `vmaddfp`, `vperm`/`vpermwi`, 3D/4D dot products `vmsum3fp`/`vmsum4fp`, `vpkd3d128`/`vupkd3d128`, `vrfiz`/`vrefp`/`vrsqrtefp`), `ppc_emit_control.cc`, and `ppc_emit_memory.cc` (including `dcbz128`, `sync`/`lwsync`/`eieio`/`isync`, and `lwarx`/`ldarx`/`stwcx.`/`stdcx.`).
   - Implement `PPCFPSCR::InitHost()` (`ppc_fpscr.h`) configuring ARM64 `FPCR` rounding modes and flush-to-zero/default-NaN (`FZ`/`DN`) cleanly on every guest thread start and host-to-guest re-entry (ReXGlue lesson).
3. **`xello-cpu-a64` (`include/xello/cpu/a64/`, `src/cpu/a64/`):**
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
- **Milestone:** Headless `xello-cli run-ppc` executes compiled multi-threaded PPC64 + VMX128 synthetic benchmarks (matrix skinning, SHA-256, lock-free queues) natively inside `MAP_JIT` on Apple M6, AND `xello-cli --games-dir ./games --stage=ppc-scan` statically decodes, lowers to HIR, and Tier-1 compiles 100% of `.pdata` functions across `games/Halo 4 ... (Disc 1).iso` (and any newly added titles in `games/`) with zero unimplemented PPC64/VMX128 opcode failures.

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
   - **File I/O:** `NtCreateFile`, `NtReadFile`, `NtWriteFile`, and companion open/query/directory/close ordinals routed cleanly to `xello-vfs`.
   - **Video Bridge (strictly via `IGraphicsSystem`):** `VdInitializeEngines`, `VdInitializeRingBuffer`, `VdSwap`, `VdGetCurrentDisplayMode`, ring-buffer writeback, and VBlank interrupt callbacks.
   - **Audio Bridge (strictly via `IAudioSystem`):** `XAudioRegisterRenderDriverClient` and companion unregister/submit/speaker-config ordinals.
   - **System Config & Crypto:** `ExGetXConfigSetting`, `XeCrypt*` (SHA/AES/RC4/Random), and guest debug print routing into `os_log` (`kernel` category).
3. **`xam.xex` & `xbdm.xex` HLE (`src/kernel/xam/`, `src/kernel/xbdm/`):**
   - **`xam`:** `ProfileManager` (up to 4 local offline profiles, XUIDs, sign-in state, GPD settings, achievements), `ContentManager` (save-game mounting, DLC/TU/XBLA license enumeration, multi-disc content mounts), `XamInputGetState`/`XamInputSetState` (via `IInputSystem`), notification listeners, system UI message-box/keyboard dialog bridges (headless auto-dismiss or UI callback), and `XNet*` offline stubs. Core HLE `xboxkrnl`/`xam` remains **100% original from-scratch BSD-3-Clause** and boots titles with zero proprietary firmware required, while supporting optional read-only mounting of user-supplied system assets (e.g., `XenonSCLatin.xtt` system font, `FFFE07DF*` avatar/UI PIRS/STFS packages, or opt-in `dash.xex` bring-up testing) without ever requiring or shipping them.
   - **`xbdm`:** Safe no-op/telemetry stubs for devkit-instrumented titles.
4. **Runtime Orchestrator & TOML Patcher (`xello-runtime`):**
   - Implement `Emulator` (`src/runtime/emulator.cc`) wiring `Memory`, `VFS`, `Processor`, `KernelState`, `NullGraphicsSystem`, `NullAudioSystem`, `NullInputSystem`, per-TitleID TOML profiles (`profiles/<TitleID>.toml`), and load-time TOML binary patches (`patches/*.patch.toml`).

#### Antigravity MCP / Skill Commands to Run
- `memorydetective`:
  - `logStream({process: "xello-cli", subsystem: "com.xello.emulator", level: "debug", durationSec: 30})` to inspect unimplemented kernel ordinals and `DbgPrint` output live during homebrew boot.
  - `captureMemgraph` (launched with `MallocStackLogging=1`) + `analyzeMemgraph` after repeated boot/shutdown cycles to verify `KernelState`/`ObjectTable` teardown leaks zero handles or threads.
- `lldb-mcp`: inspect guest `r13` (`KPCR`), thread stacks, and HLE ordinal dispatch traps.
- `axiom_get_agent("concurrency-auditor")` when reviewing lock-free DPC/APC and `ObjectTable` synchronization.

#### Automated Tests & Bring-Up Milestone
- **Unit (`ctest` — `tests/unit/kernel/`):**
  - `ObjectTable` handle lifecycle, `XMutant` recursion, `XEvent` auto/manual reset, `XSemaphore` count bounds, `XTimer` DPC firing, alertable-wait APC delivery, and multi-thread `KeWaitForMultipleObjects` tests.
  - `NtCreateFile`/`NtReadFile`/`NtWriteFile` round-trip tests through `VirtualFileSystem`.
  - `r13` `KPCR`/TLS read-write verification from JIT-compiled guest code across 6 concurrent threads.
- **Milestone:** `xello-cli run --gpu=null --audio=null <homebrew.xex>` boots open-source Xbox 360 homebrew / XDK console test executables to completion (exercising threads, VFS reads, and `VdInitializeRingBuffer` + `VdSwap` cadence), AND `xello-cli --games-dir ./games --stage=kernel-boot --gpu=null --audio=null` runs headless bring-up across Halo 4 Disc 1 (and all titles in `games/`) emitting a zero-crash ordinal-coverage & 6-thread initialization report.

#### Exit Criteria & Quantitative KPIs
- 100% pass rate on Kernel HLE & 6-thread sync Catch2 tests.
- Clean boot and clean shutdown (zero leaked threads/handles verified by `memorydetective` `analyzeAbandonedMemory`) across 10 consecutive boot/unload cycles of test XEX2 binaries.
- Guest `KeQueryPerformanceCounter` drift **< 0.1%** over 60 s against host wall clock.

---

### Phase 4: Xenos R500 Command Processor (PM4) & Metal 4.1 Core Bring-Up

#### Goal
Bring up the native **Metal 4.1** (`MTLLanguageVersion4_1`) GPU engine behind `IGraphicsSystem` with zero MoltenVK, zero SPIR-V, and zero `libmetalirconverter`: decode Xenos PM4 ring-buffer packets, wrap the permanently-RW 512 MiB guest physical RAM in a zero-copy `MTLBuffer`, translate Xenos VLIW UCODE directly through SSA IR into MSL 4.1, and render the first textured/shaded 2D & 3D draws via `MTL4CommandQueue`, `MTL4ArgumentTable`, `MTLTextureViewPool`, and async `MTL4Compiler`.

#### Ordered Engineering Steps
1. **Xenos Common & PM4 Command Processor (`xello-gpu-common` — `src/gpu/common/`):**
   - Implement `RegisterFile` (`registers.h`, `register_file.cc`) mirroring Xenos MMIO registers (float/bool/loop constants, vertex/texture fetch constants, viewport/scissor/raster/blend/depth/stencil/RB surface & resolve configs, shader bindings).
   - Implement `CommandProcessor` (`command_processor.cc`) running on a `QOS_CLASS_USER_INTERACTIVE` worker thread reading big-endian 32-bit words from `CP_RB_BASE`/`RPTR`/`WPTR`, traversing `PM4_INDIRECT_BUFFER`, and dispatching Type 0/2/3 packets (`PM4_ME_INIT`, `PM4_DRAW_INDX`, `PM4_DRAW_INDX_2`, `PM4_EVENT_WRITE`, `PM4_EVENT_WRITE_EXT`, `PM4_WAIT_REG_MEM`, `PM4_MEM_WRITE`, `PM4_SET_CONSTANT`, `PM4_REG_RMW`).
   - Synchronize GPU-to-CPU fences (`PM4_EVENT_WRITE_EXT`, `PM4_MEM_WRITE`, `VdSwap`) directly with `MTLSharedEvent` signaled by `MTL4CommandQueue`.
2. **Direct Xenos UCODE → SSA IR → MSL 4.1 Compiler (`xello-gpu-ucode` — `src/gpu/ucode/`):**
   - Implement Xenos VLIW microcode disassembler (`ucode_decoder.cc`): separate Control Flow (`kExec`, `kExecPred`, `kCondJmp`, `kCondCall`, `kLoopStart`, `kLoopEnd`, `kAlloc`), dual-issue Vector+Scalar ALU clauses (negate/abs/swizzle/saturate/predication), `vfetch` (full & mini), and `tfetch` (1D/2D/3D/Cube, explicit LOD/gradients, `getCompTexLOD`, swizzles).
   - Lift decoupled control flow into structured SSA Shader IR (`ucode_analyzer.cc`, `ucode_ir.cc`) performing dead-channel elimination, constant folding, and loop/if-else reconstruction.
   - Implement **Direct MSL 4.1 Emitter (`msl4_emitter.cc`)** targeting `MTLLanguageVersion4_1`:
     - Emit bindless argument-table bindings (`[[buffer(N)]]`, `[[texture(N)]]`, `[[sampler(N)]]`).
     - Lower pull-model `vfetch` to raw `guestRAMBuffer` (`device const uint32_t*`) reads with endian swap and format decode (upgraded in Phase 5 with Metal 4.1 `RGB8/16/32*` texture buffers).
     - Configure `MTLCompileOptions`: `languageVersion = MTLLanguageVersion4_1`, `mathMode = MTLMathModeSafe` (preserving Xbox 360 NaN / `0*Inf` idioms), `floatingPointConversionRoundingMode` (Metal 4.1 deterministic narrowing), `preserveInvariance = YES` (Z-prepass invariance).
3. **Metal 4.1 Core Engine (`xello-gpu-metal4` — `src/gpu/metal4/`):**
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
- `mobilebuildmcp`: `build_macos` (compiles Obj-C++23 `xello-gpu-metal4` + `XelloShaders.metallib` host-side cleanly!) + `test_macos`.
- `memorydetective`: `recordTimeProfile` (`template: "Metal System Trace"`) → `inspectTrace` → `summarizeTrace` to confirm zero implicit-sync bubbles and clean triple-buffered `MTL4CommandAllocator` reuse.

#### Automated Tests & Bring-Up Milestone
- **Unit (`ctest` — `tests/unit/gpu/`):**
  - PM4 ring-buffer wrap-around, `PM4_INDIRECT_BUFFER` nesting, `PM4_SET_CONSTANT`, and `PM4_DRAW_INDX` parser tests.
  - UCODE → SSA IR → MSL 4.1 golden snapshot tests (ALU predication, loops, `vfetch`, `tfetch`, structured `if`/`else`).
- **Integration (`test_macos` — `tests/integration/Metal4CoreTests.swift`):**
  - Live Metal 4.1 test compiling generated MSL 4.1 via `MTL4Compiler`, binding zero-copy `guestRAMBuffer` via `MTL4ArgumentTable`, drawing indexed primitives directly via `MTLGPUAddress` into an offscreen target, and verifying pixel output + `MTLSharedEvent` CPU visibility.
- **Milestone:** Homebrew 3D demos (spinning triangle/cube, D3D9 XDK samples) execute through full Xenon PPC64 JIT → Kernel HLE → PM4 Ring Buffer → UCODE→MSL 4.1 → Metal 4.1 and display live rendered frames in a host window, AND `xello-cli --games-dir ./games --stage=shader-sweep` captures PM4/UCODE→MSL 4.1 translation coverage & `MTL4Compiler` stats across Halo 4 Disc 1 and all titles in `games/`.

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
- **Milestone:** First 2D/3D XBLA titles and early 3D commercial Xbox 360 titles boot to title screens and in-game 3D scenes with correct textures, lighting, and depth sorting at real-time frame rates, AND `xello-cli --games-dir ./games --stage=frame-capture` records baseline rendered PNGs + eDRAM Tier-A/escalation telemetry for Halo 4 Disc 1 (initial Blam! engine intro/menus) and all titles in `games/`.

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
1. **100% C++23 Real-Time Audio Backend (`xello-apu` — `src/apu/`):**
   - **Strict Language Boundary:** Keep the entire AUHAL callback, SPSC ring buffer, `AudioWorkInterval`, and `vDSP` mixer **100% C++23** (zero Swift runtime calls, zero Obj-C messaging, zero heap allocations, zero mutexes — honoring `AudioWorkInterval.h`'s `__SWIFT_UNAVAILABLE_MSG` realtime-thread contract).
   - **CoreAudio AUHAL Driver (`auhal_driver.cc`):**
     - Instantiate `kAudioUnitSubType_HALOutput` (`AudioToolbox`), configure 48 kHz float32 output with 128–256 frame hardware buffers (`kAudioDevicePropertyBufferFrameSize` → **2.67–5.33 ms**, matching Xbox 360's 256-sample / 5.33 ms XAudio2 cadence).
     - Join the hardware output device's real-time audio workgroup (`os_workgroup_t` via `kAudioDevicePropertyIOThreadOSWorkgroup` / `kAudioOutputUnitProperty_OSWorkgroup`).
     - Drain a lock-free SPSC ring buffer (`apu_max_queued_frames` CVar cap) and perform **Accelerate `vDSP`** (`vDSP_vflt16`, `vDSP_vsmul`, `vDSP_vma`, `vDSP_desamp`) channel mixing, 5.1 → stereo downmix (`apu.force_stereo` CVar), and micro-resampling to absorb guest↔host clock drift smoothly without clicks.
   - **320-Context XMA/XMA2 Hardware Decoder (`xma_decoder.cc`, `xma_context.cc`):**
     - Hook MMIO registers at `0x7FEA0000` and model all **320 hardware XMA contexts** (64-byte guest RAM context blocks) using Xenia Canary's rewritten context state machine (`use_new_decoder` design): exact 2,048-byte packet traversal, 15-bit-length-prefixed 512-sample frame parsing across packet boundaries, bit-offset loop-start/loop-end, and subframe-skip rules.
     - Run the dedicated XMA decode worker thread inside **`AudioWorkIntervalCreate`** (`OS_CLOCK_MACH_ABSOLUTE_TIME`) so macOS meets audio deadlines under heavy JIT/GPU load.
     - Link minimal XMA/XMA2-only **`third_party/ffmpeg-xma`** (`libavcodec` XMA2 decoder only, stripping all unneeded codecs/muxers; pinned Git submodule packaged strictly as an **embedded `.dylib` under `Contents/Frameworks/`** — signed with the **same Team ID** as `Xello.app` via a local **Apple Development** cert during Phases 6–8 and **Developer ID Application + `--timestamp`** in Phase 9, LGPL-2.1 compliant and fully compatible with Hardened Runtime Library Validation, with ad-hoc `-` only as a local non-Hardened-Runtime `Debug` fallback when no Apple Development cert is configured; optionally accelerate IMDCT paths via `vDSP_fft_zrip`).
   - **XAudio2 Guest Driver Bridge (`xaudio_bridge.cc`):** Drive the guest's registered `XAudioRegisterRenderDriverClient` callback on the exact 5.33 ms cadence via DPC/dedicated host audio-pump thread.
2. **Native Input & macOS 27 Guide Button (`xello-hid` — `src/hid/`):**
   - Implement `GCInputDriver` (`gc_driver.mm`) over `GameController.framework`:
     - Enumerate up to 4 players across `GCXboxGamepad` (Xbox One S / Series X|S / Elite Series 2 paddles), `GCDualSenseGamepad`, DualShock 4, Switch Pro, and MFi controllers; maintain lock-free atomic snapshot read synchronously by `XamInputGetState` (ReXGlue `v0.12.0` synchronous poll lesson).
     - **Dual-Motor XInput Rumble (`GCDeviceHaptics`):** Instantiate two `CHHapticEngine`s per controller (`GCHapticsLocalityLeftHandle` low-freq heavy motor + `GCHapticsLocalityRightHandle` high-freq motor) driven via **`CHHapticDynamicParameter`** continuous intensity updates (zero pattern stop/restart stutter). Expose optional Impulse Trigger (`GCHapticsLocalityLeftTrigger`/`RightTrigger`) and DualSense adaptive-trigger (`GCDualSenseAdaptiveTrigger`) enhancements.
     - **macOS 27 Xbox Guide Button (`GCControllerHomeButtonSettingsManager`):** Set `controller.physicalInputProfile.buttons[GCInputButtonHome].preferredSystemGestureState = GCSystemGestureStateDisabled`; query `readControllerHomeButtonInAppActionWithError:` (`GCControllerHomeButtonSettingInAppActionDefer`/`Disabled`); expose bridge action calling `openControllerHomeButtonSettingsForActivity:GCControllerHomeButtonSettingsCustomizeInAppActionActivity error:` so users can grant in-app Guide capture in one click.
     - Implement low-latency keyboard-to-gamepad fallback (`keyboard_driver.mm`) and document the wired XUSB Xbox 360 controller caveat (optional out-of-scope secondary IOKit backend).
   - Verify `LSSupportsGameMode = YES` activates macOS Game Mode in full-screen gameplay.

#### Antigravity MCP / Skill Commands to Run
- `sosumi`: `fetchAppleDocumentation` for `AudioWorkIntervalCreate`, `GCControllerHomeButtonSettingsManager`, `GCDeviceHaptics`, and `LSSupportsGameMode` (cross-checked against `MacOSX27.2.sdk`).
- `axiom`: sectioned `axiom_read_skill` on `axiom-games--game-input`.
- `axiom_xcprof_record({attach: "Xello", template: "Audio System Trace", timeLimit: "30s"})` → `axiom_xcprof_analyze` to confirm zero CoreAudio IO deadline misses or priority inversions on the AUHAL render thread.
- `mobilebuildmcp`: `build_run_macos` + `test_macos`.

#### Automated Tests & Bring-Up Milestone
- **Unit (`ctest` — `tests/unit/apu/`, `tests/unit/hid/`):**
  - XMA2 bitstream tests covering 2,048-byte packet-straddling frames, bit-offset loops, multi-context (320 concurrent contexts) scheduling, and silence/reset recovery.
  - Lock-free SPSC ring-buffer + `vDSP` 5.1→stereo & micro-resampler accuracy tests (THD / SNR check, zero allocations verified with custom `operator new` trap).
  - XInput button/axis/deadzone/rumble mapping unit tests.
- **Milestone:** Playable end-to-end commercial XBLA & early 3D retail titles with synchronized 48 kHz XMA2 music/SFX, dual-motor Bluetooth Xbox/DualSense rumble, and macOS 27 Guide button pausing/resuming emulation, AND `xello-cli --games-dir ./games --stage=audio-soak` validates multi-context XMA2 streaming stability (zero muted contexts, zero ring underruns) across Halo 4 Disc 1 and all titles in `games/`.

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
1. **Tier-2 Background Persistent AOT Cache (`xello-cpu-aot` — `src/cpu/aot/`):**
   - **Runtime-Verified CFG Profiler (`cfg_profiler.cc`):** While Tier-1 JIT executes, record observed indirect `bctr`/`blr` targets, switch-table bounds, and hot-function invocation counts alongside XEX2 `.pdata` metadata—automatically solving ReXGlue's manual TOML jump-table limitation.
   - **Optimizing Background Compiler (`aot_compiler.cc`):** Run on `QOS_CLASS_UTILITY` Efficiency cores (zero contention with 6 guest threads on Super/Performance cores). Apply multi-pass HIR optimizations—cross-block register allocation, dead `cr0`–`cr7` flag elimination, aggressive constant folding, and optimal NEON VMX128 lowering—emitting relocatable ARM64 blocks into a content-addressed, zstd-compressed on-disk cache (`~/Library/Caches/com.xello.emulator/aot/<xex_sha256>_v<abi>_<cpu_mask>.xlaot`).
   - **AMFI / Hardened Runtime Compliant Warm-Boot Loader (`aot_loader.cc`):**
     - Strictly under `com.apple.security.cs.allow-jit` + Library Validation (never `mmap(PROT_EXEC)` on unsigned cache files, never `dlopen` unsigned `.dylib`).
     - On warm boot: allocate `MAP_JIT` arena once → verify SHA-256 integrity → toggle `pthread_jit_write_protect_np(0)` **once** → copy & relocate cached ARM64 code blocks into `MAP_JIT` → `sys_icache_invalidate()` → flip `pthread_jit_write_protect_np(1)` **permanently** for the AOT arena → atomically populate indirection table. Result: **zero cold-JIT compile latency and zero gameplay W^X toggles**.
     - **SMC Safety:** Maintain 4 KiB `ShadowPageEntry` & 128 KiB byte-per-page dirty-table checks on cached guest code pages; any guest write invalidates only affected functions in the indirection table back to Tier-1 JIT.
2. **Persistent Metal 4 Shader Cache (`src/gpu/metal4/pipeline_cache.mm`):**
   - Attach **`MTL4PipelineDataSetSerializer`** (`MTL4PipelineDataSetSerializerConfigurationCaptureBinaries`) to `MTL4CompilerDescriptor.pipelineDataSetSerializer`.
   - Flush harvested per-TitleID binary archives asynchronously on Efficiency cores via `serializeAsArchiveAndFlushToURL:error:` to `~/Library/Caches/com.xello.emulator/shaders/<title_id>_<gpu_family>.mtl4archive`.
   - On subsequent launches, load the archive as `MTL4Archive` and pass it via `MTL4CompilerTaskOptions.lookupArchives`, pairing with unspecialized→specialized background PSO warming to eliminate shader compilation stutters.
3. **MetalFX 4.1 Upscaling & Frame Interpolation (`src/gpu/metal4/metalfx_presenter.mm`):**
   - Construct all `MTL4FX*` scalers using Xello's `MTL4Compiler` and encode inline into `MTL4CommandBuffer` via `encodeToCommandBuffer:`:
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
- **Milestone:** Warm boot of **Halo 4 Disc 1** (and every cached AAA title in `games/`) achieves zero shader-compile/JIT hitches across a 5-minute `xello-cli --games-dir ./games --stage=full-soak` run despite Halo 4's high shader permutation density, rendering upscaled to 4K Retina via MetalFX 4.1 at locked 60/120 Hz ProMotion VRR with native EDR highlights from `7e3` HDR lighting on XDR hardware.

#### Exit Criteria & Quantitative KPIs
- Tier-2 AOT cache delivers **≥ 25% reduction** in guest CPU time vs. Tier-1 JIT on compute-heavy benchmarks (verified via `axiom_xcprof_compare`).
- Warm-boot AOT + `MTL4Archive` load completes in **< 500 ms** with **0 gameplay `pthread_jit_write_protect_np` toggles** on cached code.
- **0 animation hitches > 100 ms** (`analyzeAnimationHitches`) and **0 hangs > 250 ms** (`analyzeHangs`) over a 5-minute warm-cache run.
- `MTL4FXSpatialScaler` 720p → 4K GPU pass completes in **< 1.2 ms** on Apple M6.

---

### Phase 9: Native macOS 27 Liquid Glass App (`XelloApp`), Full Profiling & Leak Audit, Automated GUI Testing, Signing & Developer ID Notarization

#### Goal
Craft the polished native Swift 6.4.2 + macOS 27 Liquid Glass application shell, harden concurrency/accessibility/memory hygiene to zero-leak production standards, automate native macOS GUI QA with `cua-driver`, and ship a Hardened Runtime–signed, Apple-notarized, Gatekeeper-verified Developer ID release.

#### Ordered Engineering Steps
1. **Design System & Liquid Glass Architecture (`docs/PRODUCT.md`, `docs/DESIGN.md`, `app/`):**
   - Establish `impeccable` product intent (`PRODUCT.md`) and design system (`DESIGN.md`) using strict surface mode separation:
     - **`Operate` Mode** (Game Library, Per-Game Settings, Controller Mapper, Performance Inspector, Memory/Shader Debugger): native macOS 27 hierarchy, tabular numerals (`monospacedDigit()`) for FPS/frametime/guest hex addresses, crisp contrast ≥ 4.5:1, zero decorative glass bloat, complete empty/loading/error/disabled states.
     - **`Experience` Mode** (Emulation Viewport): edge-to-edge Metal 4.1 framebuffer with zero distracting chrome.
   - Build SwiftUI + AppKit macOS 27 Liquid Glass views (`app/Views/`):
     - **Library (`Library/`):** `NavigationSplitView` using verified `MacOSX27.2.sdk` Liquid Glass modifiers (`.backgroundExtensionEffect()` and `.scrollEdgeEffectStyle(_:for:)` — see [DESIGN.md](docs/DESIGN.md)), cover art grid, Title ID metadata, per-game TOML quick overrides, and `@concurrent` background library scanner + cover artwork cache (keeping `@MainActor` default actor isolation responsive).
     - **Viewport & Overlay (`Viewport/`, `Overlay/`):** Embed `CAMetalLayer` inside an `NSViewRepresentable` host; render the summonable Xbox Guide / Quick Pause / Performance HUD overlay using **`NSGlassEffectView`** inside **`NSGlassEffectContainerView`** (and SwiftUI `GlassEffectContainer(spacing:)` + `@Namespace` + `.glassEffectID(_:in:)` / `.glassEffectUnion(id:namespace:)` + `.buttonStyle(.glass)` / `.buttonStyle(.glassProminent)`). **Enforce Apple's Liquid Glass GPU rule:** completely **hide and unmount** all Liquid Glass overlay views during active gameplay so WindowServer backdrop blurs never compete with `MTL4CommandQueue`.
     - **Input & Settings (`Settings/`):** Full controller mapping UI showing live `GCControllerHomeButtonSettingsManager` Guide-button status with a one-click `"Open Controller Settings"` button calling `openControllerHomeButtonSettingsForActivity:GCControllerHomeButtonSettingsCustomizeInAppActionActivity error:`, MetalFX 4.1 / EDR toggles, eDRAM Tier-A/Tier-B selector, and per-TitleID TOML editor.
     - **Swift 6.4.2 ↔ C++23 Interop (`Services/EmulatorSession.swift`, `Models/`):** Wrap `XelloBridge` engine lifecycle in a Swift `~Copyable` RAII handle, stream live frame/CPU/GPU telemetry via zero-copy `Span`/`RawSpan` ↔ `std::span`, store 4-player controller slots and 120-frame timing rings in heap-free `InlineArray`, and wire C++→Swift notifications via `@c` (SE-0495).
     - **Strict `swift-mlx` Guardrail:** Keep `swift-mlx` completely absent from `XelloApp`'s emulation runtime (if an optional offline HD texture-pack tool is ever added later, isolate it in an actor capped by `WiredMemoryTicket.withWiredLimit`).
2. **Comprehensive Memory, Leak, Crash & Performance Audit (`Profile` Build):**
   - Run 5 consecutive load-game → play → pause/HUD → unload-game cycles under `MallocStackLogging=1`, capturing before/after `.memgraph` snapshots via `memorydetective` (`captureMemgraph`, `analyzeMemgraph`, `findCycles`, `classifyCycle`, `analyzeAbandonedMemory`, `verifyFix`). Verify zero retain cycles across Swift closures, `CAMetalDisplayLink`, `GCController` observers, and C++23 `XelloBridge` teardown.
   - Run `App Launch`, `Time Profiler`, `Metal System Trace`, `Animation Hitches`, `Power Profiler`, and `Audio System Trace` audits; verify total RSS on 16 GiB Mac stays comfortably bounded (≤ 3.5 GiB under AAA load including 512 MiB guest RAM + texture/shader caches).
   - Verify end-to-end crash symbolication pipeline (`axiom_xcsym_verify` + `axiom_xcsym_crash` against archived `.dSYM`s + JIT PC sidecar table).
3. **Automated Native macOS GUI & Visual Regression Suite (`tests/ui/`):**
   - Implement background-safe `cua-driver` QA suite running on an isolated `agent_display` (`1440×900`, 1:1 non-Retina):
     - Launch `com.xello.emulator` via `launch_app` (never `open -a`), verify Library empty/populated states via narrow `get_window_state(query: ...)` + `element_token`, drive Settings / Per-Game Config / Menu Bar (`invoke_menu(["Emulation", "Reset"])`), launch test XEX into Experience mode, verify Liquid Glass HUD mounts on Pause and unmounts on Resume via `verify_state`, and capture ScreenCaptureKit evidence via `start_recording`/`stop_recording`.
4. **Hardened Runtime Signing, Developer ID Export & Apple Notarization (`packaging/` — Signed & Notarized DMG):**
   - Create `packaging/ExportOptions.developer-id.plist` (`method = developer-id`, `signingStyle = automatic`, `teamID = <TEAM_ID>`).
   - Sign embedded LGPL-2.1 `.dylib`s (`libmspack`, `ffmpeg-xma` under `Contents/Frameworks/`) with Developer ID + `--timestamp`; preserve Hardened Runtime (`flags=...(runtime)`), `com.apple.security.cs.allow-jit = true`, and Library Validation.
   - Execute the verified Phase 9 DMG release pipeline (with **explicit user confirmation** and **isolated unsandboxed calls** only for Keychain/Notary commands):
     1. Preflight: `asc auth status`, `asc doctor`, `asc xcode doctor --output json`, `security find-identity -v -p codesigning | grep "Developer ID Application"`, and verify zero files from `games/` or `SystemUpdate/` (`*.iso`, `*.xex`, `*.lex`, `*.xzp`, `*.xtt`, `*.zar`, `FFFE07DF*`) exist anywhere inside the archive or `Xello.app` bundle.
     2. Archive: `asc xcode archive --project Xello.xcodeproj --scheme XelloApp --configuration Release --clean --archive-path .asc/artifacts/Xello.xcarchive --xcodebuild-flag=-destination --xcodebuild-flag=generic/platform=macOS --output json`.
     3. Export (**must use `xcodebuild -exportArchive`**, not `asc xcode export` which lacks `developer-id`): `xcodebuild -exportArchive -archivePath .asc/artifacts/Xello.xcarchive -exportPath .asc/artifacts/export -exportOptionsPlist packaging/ExportOptions.developer-id.plist` (or wrap in `asc signing run` on CI).
     4. Verify signature & entitlements: `codesign -dvvv` (confirm `Developer ID Application`, `Timestamp`, `flags=...(runtime)` on `Xello.app` and embedded `Contents/Frameworks/*.dylib`) and `codesign -d --entitlements -` (confirm `com.apple.security.cs.allow-jit = true` ONLY; never legacy `:-` on macOS 27 DER blobs).
     5. **Build, Sign, Notarize & Staple Canonical Release DMG (honoring Apple's CDHash rule):** `hdiutil create -volname "Xello" -srcfolder .asc/artifacts/export/Xello.app -ov -format UDZO .asc/artifacts/Xello.dmg` → `codesign --force --timestamp --sign "Developer ID Application: ..." .asc/artifacts/Xello.dmg` → `asc notarization submit --file .asc/artifacts/Xello.dmg --wait --output json` → `asc notarization staple --file .asc/artifacts/Xello.dmg --confirm` → `asc notarization validate --file .asc/artifacts/Xello.dmg` → `spctl -a -vvv -t open --context context:primary-signature .asc/artifacts/Xello.dmg`. *(If an optional Sparkle `.zip` updater is ever added later, staple `.app` directly before repackaging the distributable `.zip` — never staple a `.zip`.)*

#### Antigravity MCP / Skill Commands to Run
- `impeccable`: `impeccable context`, read `craft-floor.md` before every UI edit, `/impeccable init`, `/impeccable shape`, `/impeccable audit`, `/impeccable harden`, `/impeccable polish`.
- `axiom`:
  - `axiom_search_skills("Liquid Glass", source: "apple")` → read `SwiftUI-Implementing-Liquid-Glass-Design.md` & `AppKit-Implementing-Liquid-Glass-Design.md`.
  - Sectioned `axiom_read_skill`: `axiom-design--liquid-glass`, `axiom-macos--windows`, `axiom-macos--menus-and-commands`, `axiom-macos--settings`, `axiom-macos--direct-distribution`, `axiom-security--code-signing`.
  - Run audit agents via `axiom_get_agent`: `liquid-glass-auditor`, `swiftui-performance-analyzer`, `accessibility-auditor`, `concurrency-auditor`, `memory-auditor`, `security-privacy-scanner`.
- `sosumi`: `fetchAppleDocumentation("/design/human-interface-guidelines/...")` for macOS windowing, Liquid Glass materials, and menu-bar HIG compliance.
- `cua-driver`: `health_report`, `check_permissions({prompt: false})`, `agent_display`, `launch_app`, `get_window_state`, `run_steps`, `invoke_menu`, `verify_state`, `start_recording`/`stop_recording`.
- `memorydetective`: `captureMemgraph`, `analyzeMemgraph`, `findCycles`, `analyzeAbandonedMemory`, `verifyFix`, `detectLeaksInXCTest({scheme: "XelloApp", destination: "platform=macOS", processName: "Xello"})`, `analyzeAppLaunch`, `analyzeEnergyImpact`, `cleanupTraces({dryRun: true})`.
- `mobilebuildmcp`: `build_macos`, `test_macos`, `get_coverage_report`.
- `asc`: `asc auth status`, `asc doctor`, `asc xcode archive`, `asc notarization package|submit|log|staple|validate`.

#### Automated Tests & Bring-Up Milestone
- **Unit & Integration (`ctest` + `test_macos`):** Full regression pass with `detectLeaksInXCTest` enabled.
- **GUI QA (`cua-driver`):** Full automated end-to-end user journey (Library → Settings → Guide Button check → Launch → Pause Liquid Glass HUD → Resume → Reset via Menu Bar → Quit) passes with recorded ScreenCaptureKit video evidence.
- **Milestone:** Signed, Apple-notarized, stapled `Xello.dmg` installs and launches cleanly on a fresh macOS 27 Apple Silicon (`MTLGPUFamilyApple9`+) Mac with zero Gatekeeper warnings.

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
| **L1 — Fast C++23 Core Unit Tests** | `ctest` (`xello-tests`, Catch2 v3) | Every commit (sandboxed, < 15 s): PPC64/VMX128/FPSCR/LL-SC, 16 KiB/4 KiB memory & `0xE0000000 +0x1000`, 128 KiB 4 KiB software dirty table + `FEAT_CRC32`, TLSF, VFS containers, XEX2 loader, Kernel sync/APC/DPC, PM4, UCODE→MSL 4.1, XMA2 bitstreams. | 100% pass; zero UB/warnings. |
| **L2 — Live Metal 4.1 & Bridge Integration** | `mobilebuildmcp` `test_macos` (`XelloAppTests`) | Every PR: `MTL4*` queues/argument tables/view pools, `RGB*` `vfetch`, Tier-A & Tier-B ROV eDRAM golden-PNG SSIM diffs, `MTL4FX*`, Swift 6.4.2 ↔ C++23 `Span`/`~Copyable`/`InlineArray` interop. | 100% pass; Tier-A SSIM ≥ 0.998; Tier-B bit-exact; line coverage ≥ 80%. |
| **L3 — Performance, Memory & Audio Gates** | `axiom_xcprof_compare` + `memorydetective` (`Profile` build) | Nightly / perf PRs: CPU JIT regression diff (`thresholdPct: 3.0`), `verifyFix` / `analyzeAbandonedMemory` across 5 load/unload cycles, `compareTracesByPattern` (hitches/hangs/launch), `Audio System Trace` dropout audit. | Zero > 3% CPU regression; 0 leaks; 0 hitches > 100 ms; 0 audio dropouts. |
| **L4 — Native macOS GUI & Visual QA** | `cua-driver` on `agent_display` | Release candidates & UI PRs: Library, Settings, Liquid Glass HUD mount/unmount, menu bar commands, ScreenCaptureKit evidence recording. | 100% `verify_state` assertions pass; zero focus stealing. |
| **L5 — Compatibility & Signing Gate** | `xello-cli` headless soak + `asc` / `spctl` / `codesign` | Pre-release: multi-title headless + rendered 5-minute soak tests, Developer ID signature/entitlement verification, Apple Notary API v2 submission & stapling. | Zero crashes; Gatekeeper `accepted`; 100% dSYM UUID match. |

### 5.2 Progressive Xbox 360 Compatibility Ladder

Titles are verified progressively against cleanly scoped hardware/OS milestones (testing strictly with legally obtained user dumps and open-source homebrew):

| Rung | Target Phase | Representative Software Category | Key Subsystems Exercised |
| :--- | :--- | :--- | :--- |
| **Stage A — Micro-Tests** | Phase 2 | Synthetic PPC64, VMX128, `FPSCR`, 6-thread LL/SC, SMC `.bin` fixtures | `xello-cpu-ppc`, `hir`, `a64`, `MAP_JIT`, `FEAT_LSE`, `FEAT_FRINTTS`, `FEAT_CSSC` |
| **Stage B — Homebrew & XDK Samples** | Phases 3–4 | Open-source `libxenon` / XDK console & basic D3D9 2D/3D demos | XEX2 LZX loader, `xboxkrnl`/`xam` basics, `r13` KPCR, PM4 ring buffer, UCODE→MSL 4.1 |
| **Stage C — Simple 2D/3D XBLA Titles** | Phase 5 | STFS-packaged XBLA games (*Geometry Wars*, *N+*, *Braid*, *Castle Crashers*-class) | STFS VFS, Tier-A TBDR eDRAM, `kRectangleList`, BC1–BC5/swizzled textures, `MTL4ArgumentTable` |
| **Stage D — Early 3D Commercial Titles** | Phase 6 | Standard D3D9/XMA2 retail titles (*Kameo*, *Perfect Dark Zero*, *Ridge Racer 6*-class) | GDFX ISO/`.zar`, 6-thread sync, 320-context XMA2 + AUHAL + `vDSP`, `GCController` + rumble + Guide button |
| **Stage E — Flagship AAA Stress Suite** | Phases 7–8 | **Halo 4 Disc 1** (in local `games/` — Redump XGD3, Blam! engine: 6-thread VMX128 jobs, `7e3` HDR resolves, depth aliasing, `memexport`, heavy XMA2 streaming, dense shader permutations, multi-disc), *Halo 3* / *Reach*, *Gears of War* / *Mass Effect* (UE3 MSAA sample positions + `7e3` bloom), *Red Dead Redemption* / *PGR4* (pathological eDRAM aliasing → Tier-B ROV), *Forza Motorsport 3/4* (`gpu.readback_mode` + XMA2 heavy), *Viva Piñata* / *Banjo-Kazooie: N&B* (Xenos hardware tessellation → Object+Mesh shaders), *Alan Wake* (EDR HDR + dynamic res) | XGD3 `0x02080000` VFS, Tier-B ROV (`[[raster_order_group]]`), depth column swap, Object+Mesh tessellation, zero-copy `memexport`, Tier-2 AOT cache, `MTL4Archive`, `MTL4FX*`, 120 Hz VRR + EDR |

### 5.3 Reusable `games/` & Optional `SystemUpdate/` Compatibility & Regression Harness

To convert the user's local, strictly `.gitignore`d and **READ-ONLY** **`games/`** corpus—starting with `Halo 4 (France, Canada) (En,Ja,Fr,De,Es,It,Nl,Pt,No,Da,Fi,Zh,Ko,Pl,Ru) (Disc 1).iso` (8,738,846,720 bytes, Redump XGD3) and expanding as additional hard-to-emulate Xbox 360 titles/engines are dropped in—plus the optional strictly `.gitignore`d and **READ-ONLY** **`SystemUpdate/`** directory (extracted retail 2.0.17559.0 STFS/PIRS & XEX2 corpus) into an automated regression engine across **Phases 1–9**, `xello-cli` implements a plug-and-play directory-driven harness supporting fast per-task **`--smoke`** checks (required by DoD in Phases 1+) and deep phase-boundary **`--full`** runs (never modifying, deleting, committing, reverse-engineering into source, or bundling any file under `games/` or `SystemUpdate/`; writing local-only harness outputs exclusively to `.gitignore`d `.local-baselines/`, which is never manually edited, committed, or bundled):

```bash
# Per-task fast regression check (Phases 1+ DoD):
./build/macos-arm64-debug/bin/xello-cli \
  --games-dir ./games \
  --stage <vfs-xex|ppc-scan|kernel-boot|shader-sweep|frame-capture|audio-soak|full-soak> \
  --smoke \
  --baseline-dir ./.local-baselines

# Phase-boundary deep regression & soak check (Profile build):
./build/macos-arm64-profile/bin/xello-cli \
  --games-dir ./games \
  --stage <vfs-xex|ppc-scan|kernel-boot|shader-sweep|frame-capture|audio-soak|full-soak> \
  --full \
  --baseline-dir ./.local-baselines \
  --report-json ./.local-baselines/report.json

# Optional Phase 1+ retail STFS/PIRS & broad XEX2/DLL import-ordinal validation (strictly read-only):
./build/macos-arm64-debug/bin/xello-cli \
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
| **`full-soak`** | Phases 8–9 | Runs cold-boot then warm-boot (`.xlaot` + `MTL4Archive` + MetalFX 4.1 + 120 Hz pacing) for 60–300 s; exports frametime P50/P95/P99, hitch count (> 100 ms), peak RSS, and `axiom_xcprof_compare` / `memorydetective` regression gates. | `soak_telemetry.json`, `.trace`, `.memgraph` diff verdict |

#### Anchor Stress Target — *Halo 4* Disc 1 (Blam! Engine, Redump XGD3)
Dropping *Halo 4* Disc 1 into `games/` immediately gives Xello one of the hardest late-generation Xbox 360 stress suites across almost every subsystem:
- **VFS & Multi-Disc (`Phase 1`, `Phase 3`, `Phase 7`):** Full 8,738,846,720-byte Redump **XGD3** (`0x02080000` partition, 64-bit offsets), large `.map` streaming I/O, and multi-disc content/disc-swap paths (Disc 1 Campaign / Disc 2 War Games install).
- **Xenon CPU (`Phase 2`, `Phase 8`):** Aggressive 6-hardware-thread Blam! job scheduler heavily utilizing VMX128 (`vperm`, `vmaddfp`, FTZ/DN) and contended 128-byte LL/SC synchronization.
- **Xenos GPU & 10 MiB eDRAM (`Phases 4–5`, `Phase 7–8`):** High shader permutation density (stressing async `MTL4Compiler`, unspecialized PSOs, and `MTL4Archive`), `7e3` FP10 HDR lighting resolves (ideal EDR/XDR showcase), `D24FS8` (`20e4`) reversed-Z depth aliasing triggering Tier-A → Tier-B ROV escalation, and `memexport` scatter writes.
- **APU (`Phase 6`):** Heavy concurrent multi-context XMA2 music/dialogue/SFX streaming exercising packet-straddling and `AudioWorkIntervalCreate` deadline scheduling.

As the user drops additional notoriously difficult titles/engines into `games/` (e.g., RAGE, Unreal Engine 3, ForzaTech, Rare tessellation, Tri-Ace/MT Framework), the exact same `--games-dir ./games` invocation automatically discovers, profiles, baselines, and regression-gates every title with zero code changes.

---

## 6. Post-Phase-9 Retail Game Visual Bring-Up & Apple Silicon Optimization Roadmap (Sprints #1–#6)

With **Phases 0–9** (`f8f9134..6366630`) and the **Xello** identity rename (`0ab7eff`) complete, Xello transitioned into a 6-sprint retail visual bring-up, Apple Silicon performance optimization, and production-release program grounded in [docs/REFERENCE_HANDBOOK.md](docs/REFERENCE_HANDBOOK.md), **Dossier #7** ([ppc-to-arm64-translation.md](docs/research/ppc-to-arm64-translation.md) — `CPU-OPT-1..14` + `FEAT_RPRES=1`), and **Dossier #8** ([xbox360-d3d9-to-metal41.md](docs/research/xbox360-d3d9-to-metal41.md) — `D3D9-GAP-01..14`).

| Sprint | Status | Theme & Primary Deliverable | Backlog Scope | Verified / Blocking Exit Gate |
| :--- | :---: | :--- | :--- | :--- |
| **Sprint #1** | **COMPLETE** (`c909ba9`) | **P0 Hardware-Accuracy Closure & Retail Boot Unblockers** | `P0-1..P0-11` + retail `MmAllocatePhysicalMemoryEx` / TLS / `XMsgStartIORequest` | `329/329` CTest, `42/42` live M6 XCTest, `0` warnings, `0` unimpl ordinals across all 7 discs, `VdSwap` reached on *RE Rev 2* & *Forza 4 Disc 2*. |
| **Sprint #2** | **COMPLETE** (`def42ad`) | **"First Retail Pixels on Screen" Vertical Slice & Audit Hardening** | **`D3D9-GAP-01..07`** + 17-item external audit (`BUG-01..17`) + authentic PM4/`VdSwap`/VBlank DPC | `438/438` Debug & ASan/UBSan CTest, `125/125` live M6 Metal 4.1 C++ (`250,851` assertions), `54/54` XCTest, live retail draws & swaps across 8 discs. |
| **Sprint #3** | **COMPLETE** (`1230ff6`) | **Recognizable 1280×720 Retail Graphics, VMX128/UCODE/eDRAM Accuracy & CPU Surge** | **`D3D9-GAP-08..12,14`** + **`CPU-OPT-1..5,11,12,14`** + `P1-2`/`P1-4` + 6 VMX128 fixes + PIRS STFS relaunch | `476/476` Debug & ASan/UBSan CTest, `151/151` live M6 Metal 4.1 C++ (`520,547` assertions), `54/54` XCTest, `6.0×` `FEAT_LSE` atomics (`13.66 Mops/s`), `0` unimpl ordinals across 8 discs, live 1280×720 retail screenshots. |
| **Sprint #4** | **COMPLETE** (`5b79c46`) | **14/14 `D3D9-GAP` & 7/7 `P1` Closure, Hitch Smoothing, QA Guardrails & 6/8 Visual / 8/8 Fault-Free Bring-Up** | **`D3D9-GAP-13`** + **`P1-1..P1-7`** + `CPU-OPT-4` loop hoist + `--playtest-ab-tier-a`/dead-channel QA + *GoW2*/*MCLA*/*RE5* breakthroughs | `484/484` Debug & ASan/UBSan CTest, `153/153` live M6 Metal 4.1 C++ (`524,183` assertions), `54/54` XCTest, `269.0 Mverts/s` skinning, `6/8` discs rendering 1280×720, `8/8` discs `0` faults & `0` unimpl ordinals. |
| **Sprint #5** | **COMPLETE** (`7c8b8d1`) | **14/14 `CPU-OPT` Closure, 7/7 Hardware ROM Goldens, `P2-1..P2-4`, `25/25` `5b79c46` Audit Remediations & Live Bink FMV** | **`CPU-OPT-6..10,13`** + **`P2-1..P2-4`** + **`25/25`** `5b79c46` external audit fixes + 3D menu / Bink / zero-alloc GPU hot path | `524/524` Debug & ASan/UBSan CTest, `190/190` live M6 Metal 4.1 C++ (`487,691` assertions), `56/56` XCTest, `7/7` `--verify-golden` (`13.65 ms`), `18.39 Mops/s` atomics, `3,962 Kblocks/s` SHA-256, *MCLA* live `R★` Bink FMV, *Halo 4* `154–159` swaps. |
| **Sprint #6** | **COMPLETE** | **System Link LAN (`P2-5`), `JitCodeWriter` & Inspector Patch UI (`P2-6`), Lock-Free Critical Sections & Release Preflight** | **`P2-5`** (`xello-net` + Bonjour + 42 `xam_net` ordinals incl. `@26`), **`P2-6`** (`JitCodeWriter` + `XelloApp` patch toggles), lock-free `RtlEnterCriticalSection` + `4D53082D.reference.toml` *(v1.0 DMG deferred to Sprint #12 ≥ 80% Playable Gate)* | `535/535` Debug/Profile/ASan CTest, `73/73` live M6 `[gpu][metal4]` (`17,442` assertions) + `7/7` `--verify-golden --gpu=metal4`, `58/58` XCTest, `23/23` live `[bridge],[net]` w/ `0` leaks (`176,137` nodes), *GoW2* `22×` HLE surge (`127.5M` calls / `14` threads / `3` draws), `package_dmg.sh --preflight-only` PASS. |

---

### Sprint #1 (COMPLETE — `c909ba9`): Hardware-Accuracy P0 Closure & Initial 6-Title Retail Kernel Unblockers

#### Goal
Resolve all 11 original P0 hardware-accuracy & compatibility blockers (`P0-1..P0-11`) identified across Dossiers #5–#6, wire `XelloBridge`/`XelloApp` controls, and push all 7 retail discs in `games/` to `0` unimplemented ordinals and live `VdSwap` / `CP_RB_WPTR` execution.

#### Verified Delivered Milestones (`c909ba9` — 82 files, `+10,444 / -1,140` lines)
- **All 11/11 Original P0 Items Resolved:**
  - `P0-1` (`tfetchCube` `xenos_cube_face_uv_to_dir` all-6-face decode), `P0-2` (inline ROV `20e4` `0x38800000` 1024× subnormal fix + 4× MSAA ordering + stencil parity), `P0-3` (live Tier-B ROV escalation dispatch + 2,048-tile sync), `P0-4` (`vpkd3d128` `3.0` bias + `d3d_pack` + `±65504.0` FP16 saturation; refined in Sprint #3 `1230ff6` for `vupkd3d128` `1.0f` unsigned bias & word `3`/`2..3` layout), `P0-5` (`PM4_COND_EXEC` `0x44`, `SET_BIN_MASK`/`SELECT` `0x50`/`0x51`, `VIZ_QUERY`/`EVENT_WRITE_ZPD` parsing), `P0-6` (3-mode zero-copy UMA `gpu.readback_mode` across C++/Bridge/Swift UI), `P0-7` (Tier-A & Tier-B `PA_SU_POLY_OFFSET_*` decal depth bias + `oDepth`), `P0-8` (`MTLLanguageVersion4_1` + `MTLMathModeSafe` + `TowardZero` + `preserveInvariance = YES`), `P0-9` (atomic temp+`fsync`+`rename` saves + `cache:`/`scratch:`), `P0-10` (`xam.license_mask=-1` + offline Live XUID + multi-`.xex` UI/CLI selector), `P0-11` (`constinit` A64 tables + immediate guards + `.pdata` SEH `RtlUnwind`).
- **Authentic Retail Kernel Unblockers:**
  - Enforced authentic retail physical RAM bounds `[0x00010000, 0x1FC00000)` in `MmAllocatePhysicalMemoryEx` (unblocking *Halo 4*'s `461 MiB` `0x1CCF0000` arena at `0xA2F10000`), expanded guest TLS to `1,024` isolated 16 KiB-aligned slots outside TLSF `kernel_heap_`, added `shadow_page_table()` safety in `ResolveKernelDispatcherObject` (fixing *Forza 4 Disc 2* DPC `0x38000000` crash), and implemented `xam.xex!@503` (`0x01F7` `XMsgStartIORequest`).
- **Verified Exit Evidence:** **`329/329` CTest (`xello-tests`) PASSED** · **`42/42` live Apple M6 XCTest (`XelloAppTests`, incl. [Sprint1P0Tests.swift](tests/integration/Sprint1P0Tests.swift)) PASSED** · **`0` warnings** across Clang 21 / `clang-tidy` / `swiftlint` / `swift-format` · **`0` unimplemented ordinals across all 7 retail discs** · *Resident Evil: Revelations 2* (`[PASS] Swaps=1..2`, `CP_RB_WPTR` `0x16→0x43`) & *Forza Motorsport 4 Disc 2* (`[PASS] Swaps=1..2`) reaching live `VdSwap`, alongside `[PASS]` on *Forza 4 Disc 1* & *Midnight Club: LA*.

---

### Sprint #2 (COMPLETE — `def42ad`): "First Retail Pixels on Screen" Vertical Slice, `D3D9-GAP-01..07` & External Audit `BUG-01..17`

#### Goal
Close all **7 P0 Direct3D 9.0c+ → Metal 4.1 rendering & presentation blockers (`D3D9-GAP-01..07`)** audited in [docs/research/xbox360-d3d9-to-metal41.md §3](docs/research/xbox360-d3d9-to-metal41.md#L233-L246), remediate all 17 findings from the 5-track external audit (`BUG-01..17`), and achieve live `PM4_DRAW_INDX` retail draws & swaps on Apple M6 Metal 4.1.

#### Verified Delivered Milestones (`def42ad`)
- **All 7/7 `D3D9-GAP-01..07` Items Resolved:**
  - `D3D9-GAP-01` (`SwapSurface` zero-copy untile → `MetalFxPresenter` → `CAMetalDisplayLink` + lossless playtest PNG readback), `D3D9-GAP-02` (single-applied `sys.vfetch_base_vertex` in VS prologue), `D3D9-GAP-03` (`PaSuVtxCntl` separated from `kPaScVizQuery = 0x2293`, half-pixel `PIX_CENTER == 0` shift, window-offset `VPOS`/`VFACE`/point-sprite `param_gen`), `D3D9-GAP-04` (Tier-A 1- & 2-sided stencil), `D3D9-GAP-05` (Tier-A fragment alpha test + `MTL4AlphaToCoverageStateEnabled` + `RB_COLOR_MASK == 0` preservation), `D3D9-GAP-06` (signed viewport/NDC flips, winding inversion, `PA_SC_WINDOW_OFFSET`/`SCREEN_SCISSOR`, `depthClipMode`), `D3D9-GAP-07` (guest translated VS + PS linked into `MTL4MeshRenderPipelineDescriptor`).
- **External Audit Hardening (`BUG-01..17`):**
  - Hardened Tier-2 AOT trap/MMIO/`r2`/dynamic-`LR`/SMC invalidation, `mtvscr`/`VSCR.NJ` `FpcrMode`, `AddrInterval` end-byte & 8-consumer `DirtyTracker`, UCODE `AluSource`/DCE/gradient/CF handling, Metal 4 fence/MRT1/archive/MSAA descriptors, empirical `KPCR+0x00`/`.tls`/`IRQL+0x10B` & zero-`siglongjmp` cooperative unwind, `<1 ms` bridge init (zero dual-UMA spike), and scoped ASan/UBSan + LGPL license bundling.
- **Verified Exit Evidence (`def42ad`):** **`438/438`** Debug & ASan/UBSan CTests · **`125/125`** live M6 Metal 4.1 C++ (`250,851` assertions) · **`54/54`** `XelloAppTests` · `0` lint violations · `11/11` `check_hygiene.sh` · live 8-disc Metal 4.1 draws & swaps (*Forza 4 D2* `32` swaps/`123` draws, *RE: Revelations 2* `623` swaps/`647` draws, *RE5* `8` swaps/`528` draws/`924` audio frames).

---

### Sprint #3 (COMPLETE — `1230ff6`): Recognizable 1280×720 Retail Graphics, VMX128/UCODE/eDRAM Accuracy & Apple Silicon CPU Surge

#### Goal
Deliver unmistakable **1280×720 retail Xbox 360 graphics** on Apple M6 Metal 4.1, pull forward and close **`D3D9-GAP-08..12,14`** alongside **`CPU-OPT-1..5,11,12,14`** (`FEAT_RPRES=1` + `FEAT_LSE` + `FEAT_CSSC`), and achieve `0` unimplemented kernel ordinals across all 8 local retail discs.

#### Verified Delivered Milestones (`1230ff6` — 101 files, `+14,688 / -1,475` lines)
1. **CPU, VMX128 & Tier-2 `.xlaot` Accuracy + Performance Surge (`cpu-hir`, `cpu-ppc`, `cpu-a64`, `cpu-aot`):**
   - **6 Interlocking Xenon VMX128 Fixes + `MSR[SF]=0` 32-Bit `XER.CA`:** Fixed `vpermwi128` split `perm` (`raw[8:6]` + `raw[20:16]`), `vupkd3d128` `[20:18]` `d3d_type`, unrotated word `3` (32-bit) / words `2..3` (64-bit) lanes, `kFloat16_4` (`rev32 + fcvtl2`), BE `(hi16, lo16)` halfwords, and **`1.0f` (`0x3F800000`) bias for unsigned `vupkd3d128` fields (`D3DCOLOR`, `NORMPACKED32.W`, `UINT_2_10_10_10`, `USHORT2/4`) vs. `3.0f` (`0x40400000`) on `vpkd3d128` & signed `vupkd3d128` fields**, plus 32-bit `XER.CA` carry across all 11 carrying integer ops (`addic[.]`, `subfic`, `addc`/`subfc`, `adde`/`subfe`, `addme`/`subfme`, `addze`/`subfze`) and PowerISA single-precision FPU (`M-4`).
   - **8 `CPU-OPT` Items Landed (`CPU-OPT-1..5,11,12,14`):** `kBitfieldExtract`/`Insert` → 1-insn `UBFM`/`BFM` (`CPU-OPT-1`, **`3,538 Kblocks/s`** SHA-256); BE `kAtomicAdd`/`Or`/`And`/`Xor` → inline `FEAT_LSE` `CASAL`/`LDSETAL`/`LDCLRAL`/`LDEORAL` (`CPU-OPT-2`, **`6.0×` speedup to `13.66 Mops/s`** across 6 threads); frame-unwound tail calls + `LR`-mismatch guard (`CPU-OPT-3`); lazy `VSCR.NJ` / `FEAT_AFP` `FPCR.AH|FIZ` (`CPU-OPT-4` / `P1-2`); Tier-1 `CrBitAndBranchFoldingPass` + `TBZ`/`TBNZ` with dedicated **24 KiB `use_long_tbz_branches_`** (`CPU-OPT-5`, `0` Xbyak `err=3`); M6 `FEAT_RPRES=1` 12-bit `FRECPE`/`FRSQRTE` requiring `FPCR.AH=1` + `FEAT_CSSC` `SMIN`/`SMAX`/`UMIN`/`UMAX` (`CPU-OPT-11`, **`260.0 Mverts/s`** skinning); single-page aligned dirty marks (`CPU-OPT-12`); batched `MAP_JIT` commits (`CPU-OPT-14`, **`0.08 ms`** warm `.xlaot` load, `0` gameplay W^X toggles).
2. **Xenos R500 UCODE, `SQ_TEX` Bitfields, Two-Tier eDRAM & `D3D9-GAP-08..12,14` (`gpu-*`, `shaders/`):**
   - Fixed `SQ_TEX_3` `swizzle [12:1]` (bit 0 = `num_format`), `words[3][27:19]` filters, `words[4][5:2]/[9:6]` mip clamps & S5.5 `lod_bias`; fixed 5 Xenos R500 UCODE invariants (`RelativeRegister` `d1[29]`, unified `export_data` `0.0f`/`1.0f` lanes, `addsc`/`mulsc`/`subsc` const `W` + temp `X`, scalar 1/2-op swizzles); fixed 32-bpp eDRAM layout for formats `10`/`12` (`k_2_10_10_10[_FLOAT]_AS_16_16_16_16`), per-`edram_base` clear isolation, cross-tier `k_8_8_8_8_GAMMA` PWL sync, 4×-MSAA fast-clear, `DepthOnly` passes, tiled `RB_COPY`, and Tier-B ROV mesh draws.
   - Landed **`D3D9-GAP-08..12,14`** & **`P1-4`** (`YUY2`/`UYVY`, sampled `D24S8`/`D24FS8`, `16`-bit, `TextureSign` PWL, `2DArray`, hardware `visibilityResultBuffer` occlusion queries, `PA_CL_UCP_0..5` `[[clip_distance]]`, sampler `lod_bias` & border-color-frac, `kFrontAndBack`, non-restart `0xFFFF` strip promotion, `FillMode::kPoint`, all 12 Metal 4.1 `RGB*` `vfetch` formats, and `SQ_INTERPOLATOR_CNTL` flat/centroid qualifiers).
3. **Retail Kernel, Zero-Copy PIRS STFS Relaunch & 8-Disc Bring-Up (`kernel`, `vfs`, `runtime`):**
   - Unconditional 48-dword trailing `PM4_NOP` fill in `VdSwap`'s 64-dword ring slot (`0` truncated IB / fence timeouts), NT overlapped async `STATUS_PENDING` I/O, `XCONFIG_USER_CATEGORY` fixes, `XamContentLaunchImageFromFileInternal` (`@0x0257`) zero-copy 1.8 GB PIRS STFS in-place relaunch (*RE: Revelations 2* `43430840 → 5841144C`), `@1495`/`@1175`/`@520`/`@500`/`@201`/`@202` XAM exports, and `VK_PAD_*` playtest keystrokes.
   - **Verified Exit Evidence (`1230ff6`):** **`476/476`** Debug & ASan/UBSan CTests (`0` errors, `0` warnings across 4 presets) · **`151/151`** live M6 Metal 4.1 C++ (`520,547` assertions) · **`54/54`** `XelloAppTests` · **`0` unimplemented ordinals across all 8 retail discs** · lossless 1280×720 retail renders live across *Forza 4* Discs 1 & 2, *Diablo III: RoS*, *RE: Revelations 2*, and *RE5*.

---

### Sprint #4 (COMPLETE): `14/14` `D3D9-GAP` & `7/7` `P1` Closure, Hitch Smoothing, QA Guardrails & `6/8` Visual / `8/8` Fault-Free Bring-Up

#### Goal
Close the remaining `D3D9-GAP-13` and `P1-1..P1-7` items, eliminate loop-interior `FPCR` toggles (`CPU-OPT-4`), embed permanent `--playtest-ab-tier-a` + dead-channel workflow guardrails, and unlock *Midnight Club: Los Angeles*, *Resident Evil 5*, and *Gears of War 2* on live Apple M6 Metal 4.1.

#### Verified Delivered Milestones
1. **3 Systemic Xenon / Xenos / Kernel Hardware Fixes Unlocking *MCLA*, *RE5*, and *Gears of War 2*:**
   - **Xenon `MSR[SF]=0` 32-Bit `CR0` (`Rc=1`) & `XER.OV` (`OE=1`) ([ppc_emit_internal.h](src/cpu/ppc/ppc_emit_internal.h#L189)):** Fixed `UpdateCr0` to compare signed low-32 bits `result[32:63]` vs. `0` (and 32-bit `XER.OV`), fixing `subf.` negative clamps in *Gears of War 2*'s `FTextureLODSettings::CalculateLODBias` and advancing *Gears of War 2* (`4D53082D`) to **26s fault-free** (`0` guest faults, `0` unimplemented ordinals).
   - **Xenos R500 CF `AddressingMode` Bit 11 (`0 = kAbsolute, 1 = kRelative`) ([ucode.h](include/xello/gpu/ucode/ucode.h#L53-L56), [ucode_decoder.cc](src/gpu/ucode/ucode_decoder.cc#L227)):** Fixed inverted CF `w1[11]` polarity, unlocking *Resident Evil 5*'s (`434307D4`) ESRB text (`swap_45`) and **full-size 1280×720 `CAPCOM®` logo** (`swap_95`, `4,525` draws).
   - **Remaining-Bytes `MmQueryAllocationSize(ptr)` ([xboxkrnl_memory.cc](src/kernel/xboxkrnl/xboxkrnl_memory.cc#L589)):** Returned `(end_page - query_page) << page_shift` from `ptr` to allocation end, unlocking RAGE's physical shader heap in *Midnight Club: Los Angeles* (`545407F8`) to render its **1280×720 Rockstar Games / Social Club screen** (`254,124` draws).
2. **`D3D9-GAP-13`, `P1-1..P1-7`, Loop-Hoisted `CPU-OPT-4` & Warm `MTL4Archive` Persistence:**
   - Pre-reserved depth-indexed `ib_scratch_` pools in `CommandProcessor` (`D3D9-GAP-13`, **0 steady-state IB heap allocs**); added 4-slot PS `XelloPsMemExportQueue` suppressing killed-pixel `memexport` writes (`P1-3`) + `[[flat]]`/`[[centroid_perspective]]` & MSAA audit (`P1-1`); atomic per-TitleID `.mtl4archive` serialization on `Shutdown()` + no-draw fence stall removal (`P1-6`, cutting *RE5* `p99` `386ms → 298ms`).
   - Loop-hoisted CFG `FpcrMode` propagation (`CPU-OPT-4` / `P1-2`: **`0` `MRS`/`MSR FPCR` inside VMX128 loops**, boosting skinning to **`269.0 Mverts/s`** and `FEAT_LSE` atomics to **`13.6–16.4 Mops/s`**).
   - Unified `VdCallGraphicsNotificationRoutines` VBlank/trampoline delivery, true `KeRemoveQueueApc`, `KDPC.inserted` dedup, and `IRQL == 0 && critical_region_depth == 0` APC gating (`P1-5`).
   - Hard-fail `--gpu=metal4` / `--playtest-gpu=metal4` check, per-channel RGBA `[warning/dead_color_channel]` diagnostics, `--playtest-ab-tier-a` (`auto` vs. `tier_a` diff), [deep_boot_progression.playtest.toml](tests/playtest/templates/deep_boot_progression.playtest.toml), and M3–M6 `RecommendHostTierDefaults` (`P1-7`).
3. **Verified Exit Evidence:** **`484/484`** Debug & ASan/UBSan CTests (`100%`) · **`153/153`** live M6 Metal 4.1 C++ (`524,183` assertions, `0` Metal validation errors) · **`54/54`** `XelloAppTests` · **`6/8` retail discs visually rendering 1280×720** · **`8/8` discs running with `0` faults & `0` unimplemented ordinals**.

---

### Sprint #5 (COMPLETE): `14/14` `CPU-OPT` Closure, `7/7` Independent Hardware Micro-Test ROM Goldens, `P2-1..P2-4` & 3D Menu / Bink GPU Hardening

#### Goal
Elevate Xello's JIT/AOT codegen to full **`14/14` `CPU-OPT-1..14`** completion on Apple Silicon, close **`P2-1..P2-4`** (APU XMA2 cross-buffer loops, cross-offset 128 B LL/SC vs. `FEAT_LSE`, async `XamShow*UI` / atomic `NtSignalAndWait`, and **7/7** offline hardware micro-test ROM goldens), and harden Xenos → Metal 4.1 3D menu, Bink FMV, and zero-alloc draw/shader hot paths.

#### Verified Delivered Milestones
1. **`CPU-OPT-6` — Guard-Page `0x7F` Fastmem MMIO, Near/Far-Code Splitting & `−704 B` Frame Shrink ([memory.cc](src/memory/memory.cc), [a64_seq_mem.cc](src/cpu/a64/a64_seq_mem.cc), [a64_emitter.cc](src/cpu/a64/a64_emitter.cc), [a64_exception_handler.cc](src/cpu/a64/a64_exception_handler.cc)):**
   - Guarded `[virtual_membase + 0x7F000000, +16 MiB)` as `VM_PROT_NONE` (`TryRecoverFastmemMmio` decoding GPR & FP/SIMD accesses across both Tier-1 and Tier-2 `.xlaot` `MAP_JIT` arenas with **`0` inline `cmp #0x7F` checks**), deferred cold stubs (`DeferColdStub`) past function epilogues, and shrank standard Tier-1 stack frames by **`−704 B` (`816 B → 112 B`)**.
2. **`CPU-OPT-7`, `CPU-OPT-8`, `CPU-OPT-9`, `CPU-OPT-10`, `CPU-OPT-13` — Full `14/14` `CPU-OPT` Completion ([aot_compiler.cc](src/cpu/aot/aot_compiler.cc), [memory_sequence_combination_pass.cc](src/cpu/hir/passes/memory_sequence_combination_pass.cc), [simplification_pass.cc](src/cpu/hir/passes/simplification_pass.cc), [a64_seq_vec.cc](src/cpu/a64/a64_seq_vec.cc), [ppc_emit_control.cc](src/cpu/ppc/ppc_emit_control.cc)):**
   - Rosetta-1 register-resident big-endian swap elimination & loop-invariant `REV` hoisting (`CPU-OPT-7`); Xbox 360 ABI cross-call promotion (`r14..r31`/`vr14..vr31`) + `d8..d15` scalar FP callee-saves (`CPU-OPT-8`); inline seqlock `mftb` (`CNTVCT_EL0` `133/64` + `LDUMAXAL`), inline NEON `vpkd3d128`/`vupkd3d128` across all 9 D3D `PackType`s, `TBL` `vslo`/`vsro`, and NEON `popcnt`/`cmpb` (`CPU-OPT-9`); scalar FPU `f32`-exact `FCVT` fusion (`CPU-OPT-10`); and `O(1)` PC-relative ARM64 jump tables (`ADR+LDRSW+ADD+BR`) for dense recovered `bctr` switches (`CPU-OPT-13`).
3. **`P2-1..P2-4` — 7-Suite Hardware Micro-Test ROM Goldens, XMA2 Loops, Cross-Offset LL/SC & Kernel Sync ([tests/hw_fixtures/README.md](tests/hw_fixtures/README.md), [xma_context.cc](src/apu/xma_context.cc), [a64_reservation.cc](src/cpu/a64/a64_reservation.cc), [xam_misc.cc](src/kernel/xam/xam_misc.cc), [xboxkrnl_threading.cc](src/kernel/xboxkrnl/xboxkrnl_threading.cc)):**
   - Landed all **7** original (**BSD-3-Clause**) hardware micro-test ROM suites & IEEE CRC-32 goldens (`hw_vmx128_d3d_pack`, `hw_ppc_llsc_mem`, `hw_xenos_edram_alias`, `hw_xenos_msaa_centroid`, `hw_xenos_alu_cube_kill`, `hw_xenos_memexport_tess`, `hw_xma2_loop_straddle`) verified via `xello-cli --headless --verify-golden` (`P2-1`); XMA2 straddled `input_buffer_0 → input_buffer_1` loop-end restart + `AV_CODEC_FLAG2_SKIP_MANUAL` & `FrameSubframeWindow` 128-sample seam trim (`P2-2`); cross-offset 128 B LL/SC `*reserved_addr == reserved_value` + `LDADDAL` epoch checks (`P2-3`); and deferred `XN_SYS_UI(0)` + async `XOVERLAPPED` pacing & atomic `NtSignalAndWaitForSingleObjectEx` (`P2-4`).
4. **3D Menu, Bink FMV & Zero-Alloc GPU Hot-Path Hardening ([command_processor.cc](src/gpu/common/command_processor.cc), [ucode_analyzer.cc](src/gpu/ucode/ucode_analyzer.cc), [msl4_emitter.cc](src/gpu/ucode/msl4_emitter.cc), [texture_cache.mm](src/gpu/metal4/texture_cache.mm), [pipeline_cache.mm](src/gpu/metal4/pipeline_cache.mm), [metal4_graphics_system.mm](src/gpu/metal4/metal4_graphics_system.mm)):**
   - Hardened `PM4_LOAD_ALU_CONSTANT`/`PM4_SET_CONSTANT`/`2` (`0x4908` loop bank, bool+loop bursts, `>= 0x2800` regs), relocated/split `PM4_IM_LOAD` (`start_dwords > 0` + 3,072-dword IM mirror), `PM4_REG_RMW` `rol_val`, `PM4_WAIT_REG_MEM`/`PM4_COND_WRITE` `reference & mask` across all 8 compare modes, and `WaitUntilIdle` `!worker_busy_` synchronization; fixed Xenos SQ `vfetch_latched_vidx` (`r0.x` overwrite & `dst_write_mask == 0` primer preservation + `signed_rf_mode`), 256 B linear Bink `k_8`/`k_8_8`/`YUY2` pitch & `SQ_TEX_2` 3D LUT union + `vol_mag_filter`, and eliminated all warm steady-state heap/Obj-C allocations across shader switches, PSO/mesh lookups, `MTLTextureViewDescriptor` views, MSAA resolves, and eDRAM tier sync.
5. **External Audit (`5b79c46`) Full-Stack Remediation (`25/25`: `SHOT-01/02`, `TITLE-H4`, `TITLE-GOW2`, `GPU-NEW-01..06`, `CPU-NEW-01..04`, `KRN-NEW-01..06`, `APP-NEW-01..04` — [audit-sprint5-5b79c46.md](docs/audits/audit-sprint5-5b79c46.md)):**
   - **GPU & Display (`present_blit.metal`, `metalfx_presenter.mm`, `display_link.mm`, `metal4_graphics_system.mm`, `msl4_emitter.cc`, `ucode_decoder.cc`, `ucode_ir.cc`, `pipeline_cache.mm`):** Wired Xenos PWL→linear decode (`pwl_gamma_ramp`/`DC_LUT_PWL_DATA`), `< 1/255` sub-LSB black-floor clamp, and sRGB OETF across SDR presentation & PNG readback (`SHOT-01/02`); `NextCommitFenceValue()` RGB32Float-only `vfetch` overflow retirement (`GPU-NEW-01`); double-buffered owned `present_snapshot_tex[2]` + standalone VRR `MTL4CommandBuffer` & deadlock-free `DetachPresentationLayer` (`GPU-NEW-02`); dynamic `4..16`-slot `simd_is_helper_thread()` PS `memexport` (`GPU-NEW-03`); dual `c0`/`c1` constant counting + 2D `getGradients` (`GPU-NEW-04`); locked `GetOrCreateGuestMeshPipeline` (`GPU-NEW-05`); ROV `discard_fragment()` + occlusion query dirty marks (`GPU-NEW-06`); and `gpu.resolution_scale` (`1x..3x`) preserved across `SetDisplayMode`.
   - **CPU, Kernel, APU, VFS, HID & App (`a64_*`, `memory.cc`, `xboxkrnl_*`, `xam_*`, `apu`, `vfs`, `hid`, `bridge`, `app/`):** Landed `O(1)` `HostToGuestThunk` dynamic `BLR` loop (`CPU-NEW-01`), unconditional `icbi` + cooperative termination unwind (`CPU-NEW-02`), linearizable `lse_in_flight` 128 B granule + failed `CASAL` skip (`CPU-NEW-03`), `VSCR.NJ=0` `FPCR.AH=0` NR (`CPU-NEW-04`), typed 8/16/64-bit MMIO & canonical CVar registration (`APP-NEW-02`), kernel/APU/VFS/HID lifetime & handle safety (`KRN-NEW-01..06`), and live Swift 6.4.2 UI/settings wiring (`APP-NEW-01..04`).
6. **Verified Exit Evidence:** **`524/524`** Debug & ASan/UBSan CTests (`0` errors, `0` warnings across 4 presets) · **`190/190`** live M6 Metal 4.1 C++ (`487,691` assertions, `< 1.5 µs/draw`, `0` heap allocs) · **`56/56`** `XelloAppTests` · **`7/7`** `--verify-golden` hardware micro-ROMs (`168/168` checks in `13.65 ms`) · **`0`** strict `./scripts/lint.sh --include-mm --check-shaders` violations · **`18.39 Mops/s`** 6-thread atomics (`+34.6%`), **`3,962 Kblocks/s`** SHA-256 (`+12.0%`), **`264.5 Mverts/s`** VMX128 skinning · live 8-disc playtest wins (*Midnight Club: LA* live **Rockstar `R★` Bink FMV** at `489,165` draws, *Forza 4* pure `RGB(0,0,0)` floor, *RE:Rev2* sRGB `CAPCOM®` parity, *RE5* `DOLBY DIGITAL`, *Halo 4* unblocked `26×` to `154–159` swaps).

---

### Sprint #6 (COMPLETE): System Link LAN (`P2-5`), `JitCodeWriter` & Patch Inspector (`P2-6`), Lock-Free Critical Sections & Release Preflight

#### Goal
Complete the final two original Phase-1/Research backlog items (**`P2-5`** and **`P2-6`** — bringing the entire `P0` + `D3D9-GAP` + `P1` + `CPU-OPT` + `P2` research matrix to **100% completion**), eliminate UE3 critical-section HLE contention in *Gears of War 2*, and certify zero-leak runtime & Developer ID preflight readiness while holding the public v1.0 `Xello.dmg` release until Xello reaches **≥ 80% playable commercial compatibility** (Section 7).

#### Verified Delivered Milestones
1. **`P2-5` — Original `xello-net` (`INetworkSystem` + Bonjour System Link LAN + 42 `xam_net` Ordinals — [network_system.h](include/xello/net/network_system.h), [mac_network_system.mm](src/net/mac_network_system.mm), [xam_net.cc](src/kernel/xam/xam_net.cc)):**
   - Added 16th acyclic core static target `xello-net` exposing zero Apple/Obj-C headers to `xello-kernel`.
   - Implemented `MacNetworkSystem` (`Network.framework` + `Foundation` linked in [project.yml](project.yml)): POSIX UDP/TCP/VDP sockets, `nw_listener_t`/`nw_browser_t` Bonjour mDNS `_xello-syslink._udp` LAN peer discovery, virtual `10.36.x.y` ↔ `GuestXnAddr`/`XnKey` registry, `255.255.255.255`/`10.36.255.255` broadcast fanout, QoS listener/responder, opt-in REST matchmaking hook, and `SystemLinkLoopbackBus` (`CreateLocalLoopbackPair()`).
   - Registered 4 typed `net.*` CVars (`net.mode`, `net.system_link_port`, `net.bonjour_enabled`, `net.rest_endpoint`) synced to [config/default.config.toml](config/default.config.toml) across both CLI and `XelloBridge`.
   - Delegated all 25 existing `NetDll_*` exports through `ks.network_system()` and added **17 new retail ordinals (42 total)** including **`xam.xex!@26` (`0x001A` `NetDll_inet_addr`)**, `NetDll_recvfrom`/`sendto`, `NetDll_XNetCreateKey`/`RegisterKey`/`UnregisterKey`/`XnAddrToInAddr`/`UnregisterInAddr`, `NetDll_WSA*Event`, `shutdown`, `getsockopt`, `getsockname`, `listen`, and `accept`.
2. **`P2-6` — Centralized `JitCodeWriter` (`jit-write-allowlist`-Ready) & Per-Title Patch Toggle Inspector UI ([jit_code_writer.h](include/xello/cpu/a64/jit_code_writer.h), [jit_code_writer.cc](src/cpu/a64/jit_code_writer.cc), [patcher.cc](src/runtime/patcher.cc), [GameInspectorView.swift](app/Views/Library/GameInspectorView.swift)):**
   - Routed **100%** of `pthread_jit_write_protect_np` & `sys_icache_invalidate` transitions through `JitCodeWriter` (including `-DXELLO_USE_JIT_WRITE_ALLOWLIST` support for `MacOSX27.2.sdk` `PTHREAD_JIT_WRITE_ALLOW_CALLBACKS_NP` / `pthread_jit_write_with_callback_np`), enforced permanently in [scripts/check_hygiene.sh](scripts/check_hygiene.sh) Gate `[03/11]` (`0` direct calls outside `jit_code_writer.cc`).
   - Added `PatchUserOverrideStore` (`<overrides_dir>/<TITLE_ID>.patch_overrides.toml`, never mutating bundled `patches/`), `Patcher::ApplyUserOverrides` / `QueryTitlePatches`, C99 `XelloBridge` patch APIs, and the native macOS 27 **Load-Time Patches** section (`GameInspectorPatchesSection`) in `XelloApp` with 2 new Swift XCTests.
3. **Lock-Free Guest-RAM `RtlEnterCriticalSection`, Zero-Mutex `KeEnterCriticalRegion` & *Gears of War 2* Ground Truth ([xboxkrnl_threading.cc](src/kernel/xboxkrnl/xboxkrnl_threading.cc), [4D53082D.reference.toml](tests/playtest/reference_specs/4D53082D.reference.toml)):**
   - Replaced global-mutex + thundering-herd `NotifyAllLocked()` with an authentic NT/Xenon direct guest-RAM big-endian `std::atomic_ref<uint32_t>` fast path on `GuestRtlCriticalSection` (`+0x10 lock_count`, `+0x14 recursion_count`, `+0x18 owning_thread`), achieving **`6.17M enter+leave pairs/s` in Debug** (`0` mutexes / `0` map lookups on uncontended enter/recursive/leave), plus zero-mutex `KeEnterCriticalRegion`/`KeLeaveCriticalRegion` and hardened TTAS `AcquireGuestSpinLock`.
   - Boosted *Gears of War 2* (`4D53082D`) HLE throughput **22×** (`5.78M → 127.5M` calls, `10,608 → 12,310` compiled functions, `10 → 14` threads, `3` GPU draws, `2` resolves, `0` unimplemented ordinals) and curated original real-hardware manifest [4D53082D.reference.toml](tests/playtest/reference_specs/4D53082D.reference.toml).
4. **Verified Exit Evidence & Release Gate Decision:**
   - **`535 / 535`** Debug, Profile & ASan/UBSan CTests (`0` errors, `0` warnings across all 4 presets including Release `-O3 -flto=thin`); **`11 / 11`** `check_hygiene.sh`; **`0`** `./scripts/lint.sh --include-mm --check-shaders` violations.
   - **`73 / 73`** live Apple M6 Metal 4.1 `[gpu][metal4]` tests (`17,442` assertions, `SSIM = 1.0 / 0.999909`, `0.440 ms` ROV) + **`7 / 7`** `--verify-golden --gpu=metal4` (`105.55 ms`); **`58 / 58`** `XelloAppTests` (`codesign -d --entitlements -` confirmed ONLY `allow-jit = true`).
   - **`23 / 23`** live Apple M6 `[bridge],[net]` tests (`1,831` assertions, live `Network.framework` Bonjour + 2-instance System Link `10.36.0.17 ↔ 10.36.0.34`) verified under `MallocStackLogging=1 leaks --atExit` with **`0 leaks for 0 total leaked bytes`** across **`176,137` malloc nodes**; uncontended Profile CPU benchmarks: **`268.90 Mverts/s`** skinning, **`3,983.50 Kblocks/s`** SHA-256, **`18.40 Mops/s`** atomics (`SME=0 x18=0 [CLEAN]`).
   - `./scripts/package_dmg.sh --preflight-only` **PASSED** (Developer ID + `asc` Notary toolchain verified ready); **v1.0 public release (`--execute`) intentionally deferred to Sprint #12** once Xello reaches **≥ 80% playable commercial library compatibility**.

---

## 7. Phase II Roadmap: Road to ≥ 80% Playable Commercial Library (Sprints #7–#17+ & v1.0 Public Release Gate)

> [!IMPORTANT]
> **v1.0 Public Release & Raw Hardware Accuracy Policy:**
> 1. **v1.0 Gate:** Xello will **NOT** ship a v1.0 public release until the emulator achieves **≥ 80% Playable compatibility (`≥ 40 / 50` titles)** on our versioned, falsifiable multi-engine commercial compatibility manifest ([docs/COMPATIBILITY_MATRIX.toml](docs/COMPATIBILITY_MATRIX.toml) — 50 representative titles spanning 12 major Xbox 360 engine families and 7 genres, verified with zero proprietary firmware dumps).
> 2. **Raw Hardware Accuracy First (Zero Title-ID Hacks):** Compatibility across the Xbox 360 library must be won through **authentic, title-agnostic Xenon PPC64, Xenos GPU, XMA2 APU, and NT/Xbox 360 kernel hardware accuracy**. **Hardcoded Title-ID checks/workarounds in emulator C++/Obj-C++ core code are strictly forbidden**, and per-game compatibility profiles (`profiles/*.toml`) or load-time binary patches (`patches/*.patch.toml`) are a **very last resort** (reserved exclusively for optional user tuning/enhancements or verified dead-end edge cases after hardware-accurate fixes are exhausted).
> 3. Every sprint below directly leverages Xello's **8 technical research dossiers** ([docs/research/README.md](docs/research/README.md)) and live Apple M6 telemetry to march systematically up the playability funnel: **1f2b258 Stabilization + Interactive Menus & First Live 3D Frames → Unified CPU Lowerer + Full 3D Fidelity (incl. Predicated Tiling) & Controls/Audio → Multi-Level Streaming & 16 GiB Stability → Sustained 30/60 FPS & 10/10 Real Micro-ROMs → ≥ 40/50 Playable Catalog → v1.0 Public Release**.

### 7.1 Compatibility Tier Rubric & Master Phase II Sprint Sequence

| Compatibility Tier | Objective Definition |
| :--- | :--- |
| **`Booting`** | Reaches `VdSwap` and renders intros/splashes/Bink FMVs with `0` guest faults and `0` unimplemented ordinals (where `6/8` anchor discs stand at Sprint #6). |
| **`Menus`** | Reaches interactive main/title menus, accepts controller/`VK_PAD_*` input, completes XAM profile/storage selection, and saves/loads settings without hangs. |
| **`In-Game`** | Loads into live interactive 3D gameplay (controls, camera, HUD, XMA2 audio active), even if visual glitches, hitches, or chapter-transition crashes remain. |
| **`Playable` (v1.0 Gate)** | Sustained **30/60 FPS** target pacing on Apple Silicon (`M3–M6`), faithful real-hardware 3D visuals (`ref_structural_ssim ≥ 0.72`, `0` severe ROV/HDR/clipping/shadow bugs), clean multi-voice XMA/XMA2 audio (`0` dropouts/clicks), working saves/DLC/multi-disc swaps, and `≤ 3.5 GiB` peak RSS across `≥ 15`-minute multi-level sessions without softlocks or crashes. |

| Sprint | Playability Milestone | Primary Technical Focus | Grounding Research Dossiers | Blocking Exit Gate |
| :--- | :--- | :--- | :--- | :--- |
| **Sprint #7** *(COMPLETE)* | **`1f2b258` Stabilization, Interactive Menus & All 8/8 Retail Discs Live** | Closed **19/19 `1f2b258` audit items** ([audit-sprint7-1f2b258.md](docs/audits/audit-sprint7-1f2b258.md)), enforced title-agnostic raw accuracy (`0` hardcoded TitleID hacks), real Tier-1+Tier-2/Metal 4 `--verify-golden`, XAM saves, live 3D title fixes (*Diablo III*, *RE:Rev2*, *MCLA*, *Forza 4*), *Halo 4* & *GoW2* unblocks, `docs/COMPATIBILITY_MATRIX.toml` | [Dossier #1](docs/research/xenia-canary.md) · [Dossier #5](docs/research/xbox360-ecosystem-survey.md) · [Dossier #6](docs/research/xbox360-hardware-and-dev-docs.md) · [Dossier #8](docs/research/xbox360-d3d9-to-metal41.md) | **PASSED:** 19/19 `1f2b258` audit items closed, `7/7` real Tier-1+Tier-2/Metal 4 `--verify-golden`, clean `forza4-disc1-disclaimer.png` (`#1A181A`) + `2x` scale, **all `8/8` discs visually rendering** (*Diablo III* & *RE:Rev2* at `menus`, *Halo 4* & *GoW2* live HD renders). |
| **Sprint #8** *(COMPLETE)* | **Unified CPU Lowerer (`CPU-ARCH-NOTE`), Full 3D Fidelity (incl. Predicated Tiling), Controls & Audio** | Unified Tier-1 & Tier-2 emitters into **`A64HirInstructionLowerer<RelocPolicy>`** (`-4,841` net LOC), closed 23/23 `6df75e7` audit items, Predicated Tiling, FP32 HDR `SRC1`, cubemaps, `20e4` ROV, 64-voice XMA2/HID | [Dossier #7](docs/research/ppc-to-arm64-translation.md) · [Dossier #6](docs/research/xbox360-hardware-and-dev-docs.md) · [Dossier #8](docs/research/xbox360-d3d9-to-metal41.md) · [Dossier #3](docs/research/apple-macos27-metal41.md) | **PASSED:** `-4,841` net LOC (`<= 2.55%` perf variance), `23/23` audit items closed, `605/605` CTests, `78/78` live M6 `[gpu][metal4]`, `59/59` `XelloAppTests`, live *Diablo III* 3D Hero Creation & Main Menu. |
| **Sprint #9** *(COMPLETE)* | **Multi-Level Streaming, 16 GiB UMA Stability, ROV MSAA Parity & 10-Package Coverage** | Fence-safe `TextureCache`/`MTLTextureViewPool`/eDRAM LRU + `memorydetective` `@autoreleasepool` fix (`-0.97 MiB/min` RSS slope), `AGX G18G` ROV `[[sample_id]]` + `2×/4×` unpack, 64B LE `PM4_EVENT_WRITE_ZPD`, `XamGetPrivateEnumStructureFromHandle` + `0x0002000E`, NT self-/remote-suspend, range-precise CLR JIT SMC, multi-disc swap & TU VFS overlays | [Dossier #1](docs/research/xenia-canary.md) · [Dossier #2](docs/research/rexglue-sdk.md) · [Dossier #3](docs/research/apple-macos27-metal41.md) · [Dossier #5](docs/research/xbox360-ecosystem-survey.md) | **PASSED:** 10/10 retail packages (`0` crashes, `0` unimpl ordinals), *Diablo III* Act I Overlook Road 3D gameplay + `-0.97 MiB/min` 2-min soak (`942.7 MiB` RSS, `0` leaks, `pso_hitches=0`), *Halo 4* 3D Campaign menu, *GoW2* 3D title, *Fable II* Main Menu, `653/653` CTests, `86/86` live M6 `[gpu][metal4]`, `62/62` `XelloAppTests`. |
| **Sprint #10** *(COMPLETE)* | **Sustained 30/60 FPS M3–M6 Tuning, Xenos Packed Mips + `>720p` eDRAM Canvas, UI Harness & 10/10 Micro-ROMs** | Eliminated 36.8% `psynch` contention (`p50=16.76 ms` *Diablo III* in default `auto`, locked 60 FPS *Forza 4*, locked 30 FPS *Halo 4*/*GoW2*/*MCLA*/*Fable II*/*Viva Piñata*), fixed Level-0/shorter-axis packed mips + per-pass `>720p` eDRAM canvas, upgraded engine-agnostic UI/occlusion harness, expanded HW goldens to **10/10** | [Dossier #7](docs/research/ppc-to-arm64-translation.md) · [Dossier #6](docs/research/xbox360-hardware-and-dev-docs.md) · [Dossier #4](docs/research/antigravity-apple-tooling.md) | **PASSED (`6e5c936`):** `10/10` `--verify-golden` (`667.92 ms` Metal 4), `673/673` Debug/ASan CTest, `93/93` `[gpu][metal4]`, `62/62` `XelloAppTests`, `0` false-positive UI warnings across all 10 retail packages, `flat_band=0.0000`. |
| **Sprint #11** *(WAVE 1–2 COMPLETE; ≥ 40/50 GATE OPEN)* | **≥ 80% Commercial Library Compatibility Push (`≥ 40 / 50` `Playable`)** | Broaden raw-accuracy compatibility across all 12 engine families in [docs/COMPATIBILITY_MATRIX.toml](docs/COMPATIBILITY_MATRIX.toml) (UE3, Blam!, RAGE, MT Framework, ForzaTech, Blizzard, Frostbite, Creation/Gamebryo, CryEngine 3, Source, Rare/Remedy/Platinum/idTech, XBLA/XNA): long-tail `xboxkrnl`/`xam` ordinals, rare `D3DFMT_*`/tessellation/`PM4` idioms, XMA1 + 320-voice XMA2 saturation (zero hardcoded TitleID hacks; `profiles/*.toml` strictly last resort) | [Dossier #5](docs/research/xbox360-ecosystem-survey.md) · [Dossier #6](docs/research/xbox360-hardware-and-dev-docs.md) · [Dossier #8](docs/research/xbox360-d3d9-to-metal41.md) | **Wave 1–2 PASSED (`c1a7bbd`):** `382` `xboxkrnl` exports, `10/10` local retail titles (`0` crashes), `10/10` UI-ROI ref specs. **Open v1.0 Gate:** **`≥ 40 / 50` (`≥ 80.0%`) `Playable`** verified against [docs/COMPATIBILITY_MATRIX.toml](docs/COMPATIBILITY_MATRIX.toml). |
| **Sprint #12** *(WAVE 1–2 COMPLETE; TRACK 4 GATED)* | **Apple M5/M6 Neural Optical Flow, Release UX Certification & v1.0 Public Release Gate** | Shipped Apple M5/M6 (`Apple10`/`Apple11`) MXFP8/MXFP4 `MTLTensor` optical-flow motion vectors for `MTL4FXFrameInterpolator`, `XelloApp` Library/Save/DLC/Disc-Swap/LAN UX polish, 5-cycle `memorydetective` zero-leak certification, `cua-driver` L4 GUI + 6-agent Axiom audits; Track 4 signed & Apple-notarized **`Xello.dmg`** intentionally gated at `≥ 40/50 Playable` | [Dossier #3](docs/research/apple-macos27-metal41.md) · [Dossier #4](docs/research/antigravity-apple-tooling.md) · [DESIGN.md](docs/DESIGN.md) | **Wave 1–2 PASSED (`b49ed6c`):** `0` Xello leaks (`517.6 MiB` peak GUI RSS, `366.82 ms` cold launch), `6/6` `cua-driver` L4 & 6/6 Axiom audits, `717/717` CTests, `107/107` `[gpu][metal4]`, `71/71` `XelloAppTests`. **Track 4 Gated:** `≥ 40/50` Playable + user-confirmed `spctl -a -vvv` **`accepted`** notarized `Xello.dmg`. |
| **Sprint #13** *(COMPLETE `061a278`)* | **Foundation Hardening, 18-P0 Sweep, TSan Closure, Monolith Splits & *Fable II* 3D Unblock** | Closed all `18/18` `P0` audit defects; added `macos-arm64-tsan` (`0` races across `174` host-concurrency tests) & 12-gate acyclic DAG hygiene; out-of-tree `ffmpeg-xma`; CMake-generated embedded `.metal` headers; Runtime/CLI/Bridge/Kernel TU splits; 1:1 raw gamepad deadzone (`0` default + `0%–25%` UI sliders) + `FEAT_RPRES` Diagnostics UI; fail-closed `[P1-PT-01]`/`[P1-APU-04]` Playable Rubric & `<= 12`-game SSD rotation receipts; fixed Tier-A `k_2_10_10_10_AS_16_16_16_16 -> RGB10A2Unorm` surface split (`k_archive_meta_schema=5`) unlocking live 3D *Fable II* Bowerstone Old Town | [audit-sprint13-dc65825.md](docs/audits/audit-sprint13-dc65825.md) · [Dossier #6](docs/research/xbox360-hardware-and-dev-docs.md) · [Dossier #8](docs/research/xbox360-d3d9-to-metal41.md) | **PASSED (`061a278`):** `755/755` Debug & ASan CTest, `174/174` TSan (`0` warnings), `109/109` live `[gpu][metal4]` (`4.26M` assertions), `10/10` HW goldens (`25.59 ms` Profile / `517.62 ms` Metal 4), `79/79` `XelloAppTests`, live `cua-driver` GUI QA, `12/12` hygiene; *Diablo III* Act I (`51.3 FPS`) & *Fable II* 3D Bowerstone (`1.99M` draws, `7` XMA2 voices) verified live (`in_game`). |
| **Sprint #14** *(COMPLETE `031e972`)* | **GPU Monolith Splits, Cold PSO Elimination (Pitfall #44), ROV Throughput, `LDI*` & `4/10` Local Anchors `in_game`** | Split `metal4_graphics_system.mm` & `msl4_emitter.cc` into 10 TUs; landed `[P1-GPU-06..13]`, `[P2-GPU-14..16]`, `[P1-KRN-03.1..5]`, disc-embedded `00000002/` DLC auto-mount, `libmspack` `LDI*` (`691/691` Forza 4 chunks), `XamProfileEnumerate` (`-99.3%` spin), `kAuhal` buffering (`0` underruns across 10/10 anchors), 8-property `BySpecialization` + additive `.s001..s064` archive shards, and *Fable II* `y=360` tile fix (`p50 -10.18 ms`). | [audit-sprint14-090ae70.md](docs/audits/audit-sprint14-090ae70.md) · [Dossier #3](docs/research/apple-macos27-metal41.md) · [Dossier #8](docs/research/xbox360-d3d9-to-metal41.md) | **PASSED (`031e972`):** `775/775` Debug & ASan CTest, `177/177` TSan (`0` races), `118/118` `[gpu][metal4]`, `10/10` HW goldens, `79/79` XCTests; promoted *RE5* & *RE:Rev2* to `in_game` (`4/10` `in_game`, `5/10` `menus`, `1/10` `booting`). |
| **Sprint #15** *(COMPLETE `d51781f`)* | **`pipeline_cache` Split, P1/P2 CPU/Memory/Loader Closure, ROV Continuation, HW Tessellation, *Forza 4* 3D Restore & `5/10` `in_game`** | Split `pipeline_cache.mm` (`5,943->886` LOC) + extracted `edram_tier_sync.metal`; landed `[P2-PPC-08/09]`, `[P2-CPU-10]`, `[P3-ARCH-12]` ($O(1)$ TLSF), `[P1-LDR-02]` multi-DLL PE relocation & static TLS; wired ROV pass continuation + Wave 2 Pitfall #48 fix (*Fable II* Tier-B `-58.2%`, *MCLA* `-52.5%`/draw, *Viva Piñata* `-43.5%`/draw), 16k intrusive LRUs, `MEMEXPORT` tess barrier, `XamCache*`, *Forza 4* predicated `kCopy` rect clipping & `getGradients`, *Viva Piñata* 4-part HW tessellation, and *Fez* `KeLeaveUserMode` FPR/VR preservation + `XamWriteGamerTile`. | [audit-sprint15-031e972.md](docs/audits/audit-sprint15-031e972.md) · [Dossier #6](docs/research/xbox360-hardware-and-dev-docs.md) · [Dossier #8](docs/research/xbox360-d3d9-to-metal41.md) | **PASSED (`d51781f`):** `790/790` Debug & ASan CTest, `178/178` TSan (`2.78M` assertions, `0` races), `122/122` `[gpu][metal4]`, `10/10` HW goldens (`26.38 ms` Profile / `555.81 ms` Metal 4.1), `79/79` XCTests; promoted *Fez* `booting -> in_game` (`5/10` `in_game`, `5/10` `menus`, `0` `booting`, `0` unimpl, `0` underruns). |
| **Sprint #16** *(COMPLETE `408122e`)* | **`edram_manager` Split, Pitfall #49 *Forza 4* `kDepthOnly` Alpha-Test Bypass, `rgbVFetchCache`/FPSCR Perf, QA Scenarios & `6/10` `in_game`** | Split `edram_manager.mm` (`4,300 -> 844` LOC) into 4 TUs; landed Pitfall #49 (`EdramMode::kDepthOnly` alpha-test bypass — restoring console-perfect *Forza 4* Ferrari 458 Italia / `FM \| 4` title visuals), `FMT_32_32_32_32_FLOAT`, multi-rect `ClipResolveToDrawRect`, `SCREEN_EXTENT_REPORT` bypass, dirty-tracked $O(1)$ LRU `rgbVFetchCache`, split 4 KiB VS/PS constants, 2048-bit `EdramTileBitmask`, *Fable II* 7.5% `ReadHostFpsr`/`InitHost` fast paths, `[P1-VFS-03]` STFS 64-bit bounds, `[P1-CPU-05]` SMC tests, 18-API `[P2-QA-03]` C99 bridge tests, and `wait_visual_change` + 6 external QA scenarios. | [audit-sprint16-815a39d.md](docs/audits/audit-sprint16-815a39d.md) · [Dossier #6](docs/research/xbox360-hardware-and-dev-docs.md) · [Dossier #8](docs/research/xbox360-d3d9-to-metal41.md) | **PASSED (`408122e`):** `805/805` Debug & ASan CTest, `180/180` expanded TSan (`2.78M` assertions, `0` races), `128/128` live M6 `[gpu][metal4]`, `10/10` HW goldens (`31.88 ms` Profile / `558.58 ms` Metal 4.1), `79/79` `XelloAppTests`, `10/10` ISOs + `16/16` DLC smoke, `12/12` hygiene; promoted ***MCLA* `menus -> in_game`** (`6/10` `in_game`, `4/10` `menus`, `0` `booting`). |
| **Sprint #17+** *(NEXT)* | **Post-Sprint #16 Audit Closure (`16 P0` / `54 P1`), `9–10/10` Anchor `in_game`, UMA/Residency & DMG Unblock, Real-HW `playable` Certifications & SSD Rotation to `≥ 40/50 Playable` & v1.0 `Xello.dmg`** | **Wave 1 (Retail Unlocks):** `P0-GPU-01` `kMulPrev2` + `P1-GPU-01..05` (*GoW 2* Act I + `Auto == Tier-A` ROV parity), `P0-KRN-01/02/03/04` + `P0-HID-01` + `P1-KRN-01/02` (*Forza 4* `XamNui*`/`GetKeystroke`, *Viva Piñata* `DeviceSelectorUI`), `P1-PT-01/02` + `P2-PT-01` + `P2-QA-01` (*Fez*/*Halo 4* metrics & CI gates). **Wave 2 (UMA/Residency):** `P1-CPU-01` `VirtualHeap` virgin-page/`MAP_FIXED PROT_NONE`/`Decommit` + `P1-GPU-09` TLSF slab `dma_index_cache`/`rgb_vfetch_cache`. **Wave 3 (Concurrency/Safety):** CPU/AOT, `XelloBridge`, Runtime & Net `P0`/`P1` hardening. **Wave 4 (Release DMG):** `P0-PKG-01`/`P1-PKG-01` (`N_OSO`/`#filePath`/signing). Followed by 15-min `playable_soak` receipts & `<= 12`-title SSD rotation batches to `≥ 40/50` (`≥ 80%`) `Playable` -> Track 4 notarized `Xello.dmg`. | [audit-post-sprint16-408122e.md](docs/audits/audit-post-sprint16-408122e.md) · [Dossier #3](docs/research/apple-macos27-metal41.md) · [Dossier #4](docs/research/antigravity-apple-tooling.md) · [Dossier #5](docs/research/xbox360-ecosystem-survey.md) | **Sprint #17:** `16/16` `P0` closed, `9–10/10` local anchors `in_game`, *MCLA* `residencyCount < 100` & `memory_` RSS reclaimed, `package_dmg.sh --preflight-only` clean. **v1.0 Gate:** **`≥ 40 / 50` (`≥ 80%`) `Playable`** + `spctl -a -vvv` **`accepted`** notarized `Xello.dmg`. |

---

### Sprint #7 (COMPLETE & VERIFIED): `1f2b258` Stabilization, Interactive Menus, XAM Storage/Profile/Save Flows & All 8/8 Retail Discs Live

#### Goal
Closed **all 19 confirmed `1f2b258` external audit regressions** ([audit-sprint7-1f2b258.md](docs/audits/audit-sprint7-1f2b258.md)), locked raw hardware accuracy (`0` hardcoded TitleID hacks in core code), and unblocked **all 8 / 8 retail discs (7 / 7 anchor titles)** to clean 1280×720 live rendering on Apple M6 Metal 4.1.

#### Research Corpus Steering Anchors
- **XAM Content / Profile / Storage Flows & Multi-Module DLL TLS:** [xenia-canary.md §5.2](docs/research/xenia-canary.md#L271-L276), [xbox360-ecosystem-survey.md §3 (P0-5, P0-6)](docs/research/xbox360-ecosystem-survey.md#L208-L210), and [xbox360-hardware-and-dev-docs.md §2.3](docs/research/xbox360-hardware-and-dev-docs.md#L127).
- **Live 3D Scene Bring-Up & `1f2b258` Remediations:** [xbox360-d3d9-to-metal41.md §2.3–§2.7](docs/research/xbox360-d3d9-to-metal41.md#L120-L230), [ppc-to-arm64-translation.md §3](docs/research/ppc-to-arm64-translation.md#L225-L318), [REFERENCE_HANDBOOK.md §2 & §4.1](docs/REFERENCE_HANDBOOK.md#41-retail-10-title-bring-up-status--priority-map), and [docs/COMPATIBILITY_MATRIX.toml](docs/COMPATIBILITY_MATRIX.toml).

#### Ordered Engineering Steps
1. **`1f2b258` Full-Stack Stabilization (`S6-CPU-01..06`, `S6-GPU-01..04`, `S6-KRN-01..05`, `S6-NET-01`, `S6-APP-01..03`):**
   - **CPU/Memory:** Wire `RtlUnwind` `dynamic_blr_target_pc`, eliminate `sibling_thunk` `kCallIndirect` (fixing intra-frame `setjmp`/`longjmp` AND restoring `CPU-OPT-8` `AotContextSummary` + SMC callee eviction), hoist `ldr` before `EmitBeginLseInFlight`, move `0x7F` fastmem MMIO onto async-signal-safe `FastmemMmioTrampoline`, fix `ValueReductionPass` rounding/subnormals, close Tier-2 parity gaps, harden `AllowlistWriteSpansCallback`, and add `Memory::SetProtectZero/SetScribbleHeap`.
   - **GPU/Display:** Fix `_AS_16_16_16_16` double-gamma & `texture_cache.mm` `is_linear_sdr` + sub-LSB toe cliff (re-capturing clean `forza4-disc1-disclaimer.png` / `forza4-disc2-ferrari.png`), harden standalone VRR presentation barriers/triple-buffering, route `gpu.resolution_scale` (`1x/2x/3x`) cleanly through `MetalFxPresenter`, and fix XDR `srgb_to_linear`, ROV `memexport`/atomic occlusion order, `DecodeAlu` `addsc0`, and async main-queue `display_link.mm`.
   - **Kernel/Net/Runtime/App/Golden Harness:** Store guest `PKTHREAD` (`KPCR+0x100`) in `RTL_CRITICAL_SECTION::OwningThread`, drain `async_io_thread_` before stack unmapping + `IsWritable()` checks + `~XFile()` close + `WaitMode`/`KernelMode` APCs + `CompleteOverlapped` `pCompletionContext`, reap exited `XThread`s + allocate fresh module TLS index on stripped PE `DataDirectory[9]` (pulled forward from Sprint #11!), mix applied patch hashes into `.xlaot` cache keys, upgrade `HwGoldenVerifier` Suites 1–2 to Tier-1 + Tier-2 `.xlaot` and Suites 3–6 to real PM4→Metal 4.1 execution, fix `MacNetworkSystem` real LAN IP + `host_fd` async wakeup + `app/Info.plist` `NSLocalNetworkUsageDescription`/`NSBonjourServices` + `net.*` CVar wiring, and clean up `ApplyHostTierDefaults` / `package_dmg.sh` / `verify_milestone.sh`.
2. **Interactive Menus, Live 3D Title Fixes & *Halo 4* / *GoW2* Unblocks:**
   - Fix live 3D title rendering bugs exposed on M6 (*Diablo III* rainbow 3D backdrop & cyan billboards, *RE:Rev2* `auto` Tier-B ROV whiteout & garbled `PRESS ANY BUTTON` bar, *MCLA* small tiled logo, *RE5* 22-resolve/frame perf bottleneck).
   - Fix *Diablo III* post-`PRESS ANY BUTTON` `guest_fault(0x00000624, fn=0x83156F60)` & *Forza 4 Disc 1* `swap=105` post-disclaimer stall, harden XAM storage/profile/save flows, and unblock *Gears of War 2* (`4D53082D`) + *Halo 4* (`4D530919`) into live 1280×720 visuals.
3. **Interactive `menu_to_gameplay` Harness & Falsifiable 50-Title Matrix ([docs/COMPATIBILITY_MATRIX.toml](docs/COMPATIBILITY_MATRIX.toml)):**
   - Land `tests/playtest/templates/menu_to_gameplay.playtest.toml` + `PlaytestDiagnostics` (`swap_timeline`, `active_threads`, `compatibility_tier`) and lock our versioned 50-title compatibility matrix (`≥ 40/50 Playable` v1.0 gate).

#### Exit Criteria (Sprint #7)
- **19/19 `1f2b258` audit items closed & documented** (`docs/audits/audit-sprint7-1f2b258.md`), clean `forza4-disc1-disclaimer.png` (`p50_luma == 0`), real two-socket POSIX UDP System Link test & `gpu.resolution_scale = 2` full-frame verified, and real Tier-1+Tier-2 / PM4→Metal 4.1 `7/7` `--verify-golden` passing.
- **≥ 5 / 7** anchor titles advance through interactive menus into **clean live 3D title/gameplay scenes (`Menus`/`In-Game`)**, with *Halo 4* & *Gears of War 2* advancing past startup stalls and `0` unimplemented ordinals.
- Full `./scripts/verify_milestone.sh --full` & `--host-gpu` + `58+` `XelloAppTests` + `11/11` `check_hygiene.sh` pass `100%`.

---

### Sprint #8 (COMPLETE & VERIFIED): Unified CPU Lowerer (`CPU-ARCH-NOTE`), Full 3D Scene Fidelity (Predicated Tiling), 23/23 `6df75e7` Audit Closure, Controls & Multi-Voice Audio

> **Completed & Verified on Live Apple M6 (`macOS 27.2.1`, pure `MTL4*` Metal 4.1 — full 23/23 audit remediation matrix in [docs/audits/audit-sprint8-6df75e7.md](docs/audits/audit-sprint8-6df75e7.md)):**
> - **Unified `A64HirInstructionLowerer<RelocPolicy>` (`CPU-ARCH-NOTE`):** Consolidated Tier-1 `MAP_JIT` (`src/cpu/a64/a64_seq_*.cc`) and Tier-2 `.xlaot` (`src/cpu/aot/aot_compiler.cc`) behind one policy-parameterized lowerer (`include/xello/cpu/a64/a64_hir_lowerer.h` + `detail/a64_lowerer_{alu,ctrl,fpu,mem,vec}.h`), **eliminating `4,841` net duplicated emitter LOC** (`18,444 -> 13,603`, beating the `>= 4,500` exit bar) with `<= 2.55%` Profile benchmark variance (`265.21 Mverts/s`, `3,861.91 Kblocks/s`, `17.82 Mops/s`).
> - **23 / 23 Post-Sprint #7 External Audit Items (`6df75e7`) Closed & Locked:** `S7-CPU-01..06` (incl. `fsel` pure-integer `ccmp #4` fix locked across all 20 `f64`/`f32` IEEE categories under `FPSCR.NI=1`), `S7-GPU-01..05` (`FetchGuestIndex16`, real `2560x1440` 2x MetalFX readbacks, HDR passthrough, main-thread VRR residency, pure-black `RGB(0,0,0)` letterbox bars), `S7-KRN-01..06` (unified negative-offset TLS at `tls_static_addr_ - 4 * slot`, `pointer_ref_count_` reap & `SIGUSR1` AOT unwind, 64 KiB streaming `XeCrypt*`, `DllMain`/PE TLS, `xboxkrnl.exe` -> `328` exports), `S7-NET-01..03` (production Bonjour `_xello-syslink._udp` + directed subnet broadcast + real TCP `SOCK_STREAM` + QoS payloads + zero-handle WSA anchor), `S7-RT-01` (live-safe `DeactivateLiveSession`), `S7-APP-01` (`47/47` live CVars, tri-state quick overrides, 0% gameplay Liquid Glass on `PerformanceHudOverlay`), and `S7-QA-01` (auto-GPU `--verify-golden` + Gate `[07/11]` 50-title matrix validation).
> - **Predicated Tiling, FP32 HDR Blend, Dual-Source `SRC1`, Cubemaps, `20e4` ROV & 64-Voice XMA2/HID:** Full live Apple M6 verification (`78/78` `[gpu][metal4]`, `30/30` `[net],[bridge]` with `0` leaks across `182,920` nodes, `605/605` CTests across Debug/ASan/Release, `59/59` `XelloAppTests`, `7/7` auto-Metal-4.1 `--verify-golden`, `11/11` `check_hygiene.sh`, `0`-error full lint), plus live *Diablo III* 3D Barbarian Hero Creation, 3D Main Menu, Difficulty selector, & Act I loading (`873` swaps, `77,039` draws, `0` errors) and all 8/8 local retail discs verified with `0` hardcoded TitleID branches.

---

### Sprint #9 (COMPLETE & VERIFIED): Multi-Level Streaming, 16 GiB UMA Residency, ROV MSAA Parity, Persistent Saves & 10-Package Coverage

> **Completed & Verified on Live Apple M6 (`macOS 27.2.1`, pure `MTL4*` Metal 4.1 — full closeout audit in [docs/audits/audit-sprint9-3488d54.md](docs/audits/audit-sprint9-3488d54.md)):**
> 1. **16 GiB UMA Residency, Zero-Retention View Pool, LRU & `memorydetective` `@autoreleasepool` Leak Elimination (`RES-H4-BINK-LRU` RESOLVED):** Auto-tiered `gpu.texture_cache_budget_mib = 1536 MiB`, zero-retention `MTLTextureViewPool` slot reuse, 4,096-entry `TextureCache` + Bink ring reuse, `EdramManager` `384 MiB` private LRU, bounded `ppc_cfg.cc` 64-insn windows (`Halo 4` RSS **`-77.5%`**), and `@autoreleasepool` scopes on all pure-C++ GPU callbacks (`metal4_graphics_system.mm`, `edram_manager.mm`) eliminating `697,076` (`142.6 MiB`) undrained autoreleased Metal 4 objects -> **2-minute solo *Diablo III* 3D soak flat `-0.97 MiB/min` RSS slope (`942.7 MiB` peak RSS, `2,474` swaps, `222,609` draws, `pso_hitches = 0`, `0` leaks, `0` retain cycles)**.
> 2. **`AGX G18G` Tier-B ROV `[[raster_order_group(0)]]` Per-Sample `[[sample_id]]`, `RES-D3-BRIDGE` & Bidirectional `2×/4×` MSAA Unpack:** Fixed `SQ_INTERPOLATOR_CNTL` `[15:0]`/`[31:16]` swap, bound `[[sample_id]]` in `xenos_ps_rov_main` & `edram_rov_om_fragment`, bounded `ComputeEffectiveEdramHeight` by viewport bottom with mid-pass sub-viewport safety, and added per-sample `2×/4× MSAA` Tier-B->Tier-A color+depth+stencil unpack -> ***Diablo III* renders silky-smooth crack-free live 3D Act I Overlook Road gameplay (`1,054` swaps, `88,973` draws) in `auto` mode with persistent hero reload**.
> 3. **64-Byte Mixed-Endian `PM4_EVENT_WRITE_ZPD`, `XamGetPrivateEnumStructureFromHandle` + `0x0002000E`, NT Self-/Remote-Suspend & CLR JIT SMC Coexistence:** Fixed little-endian 8-dword `PM4_EVENT_WRITE_ZPD` (unblocking ***Gears of War 2* live 3D `GEARS OF WAR 2 — PRESS START` title screen** at `swap=311` + *Viva Piñata* `swap=347`), implemented 24 B `GuestXamEnumeratorHeader` + `XMsgInProcessCall(0xFE, 0x0002000E)` (unblocking ***Halo 4* live 3D Campaign Difficulty menu** & *Diablo III* save reload), implemented lock-free atomic NT self-/remote-suspension (`-97.8%` *Viva Piñata* null-GPU spin) + `xboxkrnl` `538..547` (`XUsbcam*`) & `xam` `310`/`536`/`625`/`633`/`2500` (`xboxkrnl.exe` `97.49%` live-corpus coverage), added 4,096-entry range-precise SMC history ring (*Fez* `0` stale warnings across `24,000+` CLR methods), and locked a `39,751`-assertion Bink 1.9 CPU oracle ([a64_bink_idct_test.cc](tests/unit/cpu/a64/a64_bink_idct_test.cc)).
> 4. **Multi-Disc Runtime Swapping, `0x000B0000` Title Update VFS Overlays & Full 10-Package Verification:** Verified `OverlayDevice` TU overlays, live `Emulator::SwapDisc` + `XN_SYS_CDROM` + SwiftUI **Swap Disc…** UI (*Forza 4* Disc 1 + Disc 2 + `--dlc-dir`), persistent saves, and all **10/10 retail packages** (*Diablo III*, *Halo 4*, *Gears of War 2*, *Fable II*, *Viva Piñata: TiP*, *Forza 4* Disc 1+2, *RE5*, *RE:Rev2*, *MCLA*, *Fez*) with **`0` crashes, `0` unimplemented ordinals, and `0` hardcoded Title-ID hacks**. Remaining Sprint #10 handoffs (steady-state `~150 ms` hitch profiling, GPU Bink `PS=40d5408bf2f2a312` highlight flecks, *Diablo III* Overlook Road ground-splat, *RE:Rev2* disc-embedded `00000002/` DLC auto-mount, *Fez* XNA exit) are tracked in Sprint #10 below.

#### Goal
Graduate titles from `In-Game` (first 3D scene) to **`Playable`** (multi-chapter / multi-race stability, persistent saves, multi-disc swaps, bounded 16 GiB UMA memory, and zero warm-cache stutter).

#### Research Corpus Steering Anchors
- **16 GiB UMA Residency & Anti-Stutter:** [apple-macos27-metal41.md §1.4](docs/research/apple-macos27-metal41.md#L139-L144) & Risk R5 (`≤ 3.5 GiB` peak RSS).
- **Real-Hardware Visual Ground Truth:** [xbox360-ecosystem-survey.md §4](docs/research/xbox360-ecosystem-survey.md#L242-L306) & [REFERENCE_HANDBOOK.md §5](docs/REFERENCE_HANDBOOK.md#5-playtesting-visual-accuracy--real-hardware-reference-workflow).

#### Ordered Engineering Steps
1. **Deterministic 16 GiB UMA Memory Budget & Fence-Safe LRU Eviction (`src/gpu/metal4/`):**
   - Implement bounded LRU eviction across `TextureCache`, `MTLTextureViewPool` (`16,384` slots), `MTLResidencySet`, and retained Tier-A private eDRAM surfaces (retiring allocations strictly at `NextCommitFenceValue()`), preventing pool exhaustion or Jetsam pressure during 30+ minute open-world streaming (*MCLA*, *Halo 4*, *RE5*).
2. **Warm-Cache Hitch Elimination & Async Pipeline Specialization:**
   - Validate the full 4-layer anti-stutter stack (`MTL4ArgumentTable` + unspecialized PSOs → Efficiency-core async specialization + per-TitleID `MTL4Archive` + Tier-2 `.xlaot`) via `memorydetective` `analyzeAnimationHitches` across chapter/track transitions (**0 hitches > 100 ms** on warm cache).
3. **Multi-Disc Runtime Swapping, Title Updates & Persistent Save Round-Trips (`src/vfs/`, `src/kernel/xam/`, `app/`):**
   - Verify live Disc 1 ↔ Disc 2 swapping + `XN_SYS_CDROM` notifications (*Forza 4*, *Halo 4*), STFS/GOD Title Update overlays, and end-to-end `play → save → quit → relaunch → load save` persistence (including *Diablo III* `account.dat`).
4. **Real-Hardware 3D Gameplay Reference Parity (`tests/playtest/reference_specs/`):**
   - Validate `early_gameplay` and `heavy_lighting_stress` checkpoints across all 7 anchor manifests against real Xbox 360 hardware (`ref_structural_ssim ≥ 0.72`, `ref_color_hist_distance ≤ 0.22`).

#### Exit Criteria (Sprint #9)
- **≥ 6 / 7** anchor titles pass 30-minute multi-level/multi-race soaks at **`≤ 3.5 GiB` peak RSS** (`memorydetective` `analyzeMemoryFootprint`) with `0` crashes, `0` warm hitches > 100 ms, and verified save→relaunch→load persistence.

---

### Sprint #10: Sustained 30/60 FPS M3–M6 Performance Tuning & `10 / 10` Real Micro-ROM Goldens — **COMPLETE**

> [!NOTE]
> **Sprint #10 Complete & Certified on Live Apple M6 (`AGX G18G`, macOS `27.2.1` — see [audit-sprint10-23f8f20.md](docs/audits/audit-sprint10-23f8f20.md)):**
> 1. **Empirically Profiled Lock-Free Kernel, NEON/SWAR `DirtyPageTracker` & 3-Stage 60 FPS GPU Tuning (`-35%` Lock/CV Contention):** Replaced global wait-lock contention with per-object waitlists across `XEvent`/`XMutant`/`XSemaphore`/`XTimer`/`XThread`, added M3–M6 `hw.nperflevels` topology-aware QoS & spin backoff (`src/base/threading.cc`), vectorized `DirtyPageTracker` + `SWPALB`, enforced integer-divisor 30/40/60/120 Hz ProMotion VRR `VdSwap` VBlank pacing, and landed 3 GPU 60 FPS optimizations ($O(1)$ `RenderPassConfigMatchesActive` with `eff_pitch` break, smart `kAuto` readback skipping GPU-sampled & HDR/float RTs, and GPU-timeline coalesced `OnDeferredMemoryWrite` + `OnInterrupt` flush-before-ISR coherence). Live `Time Profiler` (`memorydetective`) proved `__psynch_cvwait`/`__psynch_mutexwait` dropped from **`36.8%` to `< 1.5%`**, lifting *Diablo III* Overlook Road in **default `auto` mode** from `34.2 FPS` (`p50 ~29 ms`) to **`p50 = 16.76 ms` (`59.7 FPS`), `avg_fps = 53.9–54.5 FPS`, `pso_hitches = 0`**, alongside locked **60.0 FPS** on *Forza 4* (`p50 = 16.68–16.71 ms`) and locked **30.0 FPS** on *Halo 4* / *Gears of War 2* / *MCLA* / *Fable II* / *Viva Piñata*.
> 2. **100% Title-Agnostic ATI Xenos R500 Visual Fixes (`Packed Mip-Tails` + `Dynamic >720p eDRAM Canvas`):** Fixed Level-0 packed mip-tail (`min(w, h) <= 16` packed in `base_address`) & shorter-axis packing ([texture_tiling.cc](src/gpu/common/texture_tiling.cc), [texture_cache.mm](src/gpu/metal4/texture_cache.mm)) — restoring *Diablo III*'s crimson Health Bar (`dom=red 2.78x`) & painted signpost props — and decoupled per-pass dynamic eDRAM canvas sizing (`max(rt_dim, pass_dim)`) from the `1280×720` display swapchain ([metal4_graphics_system.mm](src/gpu/metal4/metal4_graphics_system.mm)) so `1024×1024` / `768×768` off-screen fog-of-war/decal/shadow targets render & resolve completely (`flat_occlusion_band_ratio: 0.1216 -> 0.0000`).
> 3. **Engine-Agnostic UI Layout, Positioning, Chroma & Flat-Occlusion-Band Harness:** Upgraded [playtest_harness.h](include/xello/runtime/playtest_harness.h), [playtest_harness.cc](src/runtime/playtest_harness.cc), and [inspect_png.py](scripts/inspect_png.py) with 12 new UI/layout/occlusion metrics (`mean_saturation`, `dominant_channel`, `luma_centroid_norm`, `edge_centroid_norm`, `active_bbox_norm`, `border_clip_ratios`, `horizontal_asymmetry`, `flat_occlusion_band_*`), `IssueCategory::kFlatOcclusionBand`, and 17 `[[steps.roi]]` / `[[checkpoints.ui_rois]]` assertions verified across all 10 retail packages with `0` false positives.
> 4. **`10 / 10` Real Hardware Micro-ROM Goldens & Full Verification:** Added Suites #8–#10 (`hw_xenos_tess_patches`, `hw_xenos_cube_array_resolve`, `hw_krnl_dll_tls_seh`) — **`10 / 10` `--verify-golden --gpu=metal4` PASS (`667.92 ms`, Tier-2 AOT `3/3` + Live Metal 4.1 PM4 `6/6`)**, **`93 / 93` live `[gpu][metal4]` tests PASS**, and `0` regressions across all 10 retail packages.

#### Goal
Lock sustained full-speed 30/60 FPS gameplay across Apple M3 (`Apple9`) through M6 (`Apple11`) Macs on the unified ARM64 lowerer, and expand the upgraded Tier-1+Tier-2 & real PM4→Metal 4.1 hardware micro-ROM suite to **10 / 10**.

#### Research Corpus Steering Anchors
- **Apple Silicon Profiling & ARM64 Tuning:** [ppc-to-arm64-translation.md §3](docs/research/ppc-to-arm64-translation.md#L225-L318) & [antigravity-apple-tooling.md](docs/research/antigravity-apple-tooling.md) (`axiom_xcprof_compare`).
- **Hardware Micro-ROM Strategy:** [xbox360-hardware-and-dev-docs.md §3.3](docs/research/xbox360-hardware-and-dev-docs.md#L164-L185).

#### Ordered Engineering Steps
1. **Live 3D Gameplay CPU/GPU Profiling & 30/60 FPS Locking (`Profile` Preset, M3–M6):**
   - Profile live 3D gameplay with `axiom_xcprof_record` / `axiom_xcprof_compare` (`Time Profiler` + `Processor Trace` + `Metal System Trace`):
     - Inline/lock-free any remaining hot HLE synchronization primitives (extending Sprint #6's 22× `RtlEnterCriticalSection` win to hot `KeSetEvent`/`KeWaitForSingleObject`/TLS/heap paths where profiling shows > 2% CPU).
     - Optimize `DirtyPageTracker` + `FEAT_CRC32` scanning for large open-world streaming frames and tune guest spin-quanta backoff across 8/10-core M3/M4 (`Apple9`) vs. 12-core M6 (`2S+4P+6E`).
     - Verify integer-divisor ProMotion VRR cadence (`30 / 40 / 60 / 120 Hz` with strict `VdSwap` VBlank lock so 30 FPS physics titles never speed up).
2. **Expand Real Hardware Micro-ROMs to `10 / 10` (`tests/hw_fixtures/`):**
   - Add Suites #8–#10 (BSD-3-Clause, executing real Tier-1 + Tier-2 `.xlaot` & real PM4→Metal 4.1 pixel CRCs via `xello-cli --headless --verify-golden --gpu=metal4`):
     - **`hw_xenos_tess_patches`** (`DISCRETE`/`CONTINUOUS`/`ADAPTIVE` triangle/quad/line patches + Mesh shader invariance),
     - **`hw_xenos_cube_array_resolve`** (dynamic 6-face cubemap + 2D-array resolves + `minLOD`/`lodMaxClamp`),
     - **`hw_krnl_dll_tls_seh`** (multi-module `.xex` DLL `LdrLoadDll`, per-module `KPCR+0x00` `_tls_index`, and nested `.pdata` `RtlUnwind`).

#### Exit Criteria (Sprint #10)
- **10 / 10** `--verify-golden` (real Tier-1+Tier-2 & `--gpu=metal4`) pass with zero bypasses; zero > 3% CPU regression in `axiom_xcprof_compare`.
- Sustained target 30/60 FPS gameplay achieved on Apple M6 (and ≥ 30 FPS on M3 `Apple9` baseline) across anchor titles.

---

### Sprint #11: ≥ 80% Commercial Library Compatibility Push (`≥ 40 / 50` `Playable`) & Long-Tail Closure — **IN PROGRESS (Wave 1–2 Hardware Closure Complete)**

> [!NOTE]
> **Sprint #11 Wave 1–2 Complete & Certified on Live Apple M6 (`AGX G18G`, macOS `27.2.1` — see [audit-sprint11-6e5c936.md](docs/audits/audit-sprint11-6e5c936.md)):**
> 1. **Long-Tail `xboxkrnl.exe` (`382` Exports, `98.23%` Live-Corpus Coverage) & `xam.xex` Services:** Landed 37 new `xboxkrnl` exports (MD5/SHA256/384/512/HMAC/DES/3DES, IOCP `NtQueryIoCompletion`, encrypted memory, 4:3/16:9/PAL-50/60 `VdQueryVideoMode`, `_vscwprintf` + 5 CRT siblings fixing *Viva Piñata* `SIGBUS`), UserMode FPR+VR preservation in `KeContextFromKframes`/`KeEnterUserMode` (fixing *Fez* XNA CLR -> `1,515` swaps, `57.4 FPS`, `0` crashes), 17 `XamAvatar*` + 12 Social/Marketplace/Guide UI + gamerpic + `NetDll_XNetQosServiceLookup` (`0x0047`) ordinals, and STFS `00000002/` DLC hardening.
> 2. **Sync Fairness, 29-Bit Physical DMA & VMX128 Bink Decode:** Fixed `vupkhsh128`/`vupklsh128` (`raw & 0x420`, fixing *Diablo III* fresh-boot Wax-Seal `SIGBUS` -> full fresh-boot to Act I Overlook Road at locked 60 FPS `p50 = 16.66 ms`), HIR SSA dominance (`351,177 / 351,177` `.pdata` functions clean), lock-free `DispatchExternTrampoline`, FIFO `WaitCoordinator` handoff (restoring *Fable II* to Bowerstone 3D `in_game` while keeping *Diablo III* `p50 = 16.66 ms`), 29-bit physical `VdEnableRingBufferRPtrWriteBack` (unblocking *RE5*, *Gears 2*, & *Halo 4*), and cross-thread `RtlLeaveCriticalSection` (unblocking *MCLA* `[PASS]` at `30.0 FPS`).
> 3. **Guest Domain-Shader Tessellation, Rare Xenos Formats, 3D LUT / ROV & `SCREEN_EXTENT_REPORT`:** Wired guest `xenos_domain_eval` hardware tessellation on `MTL4MeshRenderPipelineDescriptor` + compute `memexport`, rare formats (`k_1_REVERSE`/`k_1`/1D untile/`k_4_4_4_4`/`k_8_A`/`k_8_B`/signed BC5/`PM4_REG_TO_MEM`/`FetchGuestIndex32`), `PM4_EVENT_WRITE_EXT` (`SCREEN_EXTENT_REPORT`, fixing *Viva Piñata* `x=640` cutout), and 3D LUT `32`-block macro-tile + `tfetch` half-texel + `.rgb` `color_exp_bias` + ROV materialization (fixing all 3 *Halo 4* visual defects in `auto`).
> 4. **Authentic XMA1, Retail Xenon LE XMA MMIO, 4-Arg `MmMapIoSpace` & 320-Voice Audio:** Landed XMA1 32-bit BE headers, 320-voice lock-free scaling, 5-rate `vDSP` resampling, retail LE XMA MMIO (`0x7FEA1800..1AA4`), `256 B` stereo output blocks, contiguous `320×64 B` physical context table, 4-arg `MmMapIoSpace`, and click-free RT-safe idle DAC — unblocking *Forza 4* (`3,448` swaps, `212,283` draws, `2,169` XMA2 frames) & *RE:Rev2* (`Language`/`Brightness`, `0`–`1` underruns).
> 5. **Verification & Harness:** Expanded independent original-Xbox-360-only reference specs to `10/10` with engine-agnostic `[[checkpoints.ui_rois]]` + `playable_soak.playtest.toml` + `EvaluatePlayableRubric()`; **`707/707` Debug & ASan+UBSan CTests**, **`98/98` live `[gpu][metal4]` (`814,929` assertions)**, **`10/10` live Metal 4.1 HW goldens**, **`62/62` `XelloAppTests`**, **`11/11` hygiene**, and **all 10 local retail titles running with `0` crashes**. Sprint #11 remains open until `>= 40 / 50` (`>= 80%`) titles in [docs/COMPATIBILITY_MATRIX.toml](docs/COMPATIBILITY_MATRIX.toml) pass the 15-minute `Playable` rubric.

#### Goal
Systematically broaden Xello from its 7 anchor engines to **`≥ 40 / 50` (`≥ 80.0%`) `Playable` compatibility** across the versioned 50-title, 12-engine commercial catalog manifest ([docs/COMPATIBILITY_MATRIX.toml](docs/COMPATIBILITY_MATRIX.toml)).

#### Research Corpus Steering Anchors
- **Multi-Engine Compatibility Catalog:** [docs/COMPATIBILITY_MATRIX.toml](docs/COMPATIBILITY_MATRIX.toml), [xbox360-ecosystem-survey.md §2–§3](docs/research/xbox360-ecosystem-survey.md#L100-L240), [xbox360-hardware-and-dev-docs.md §2–§3](docs/research/xbox360-hardware-and-dev-docs.md#L90-L165), [xbox360-d3d9-to-metal41.md §2](docs/research/xbox360-d3d9-to-metal41.md#L80-L231), [xenia-canary.md §5–§6](docs/research/xenia-canary.md#L253-L324).

#### Ordered Engineering Steps
1. **Long-Tail `xboxkrnl` & `xam` Catalog Services (`src/kernel/`):**
   - Close recurring commercial-catalog ordinal & behavioral gaps across Frostbite, Gamebryo/Creation, CryEngine 3, Source, idTech 5, Rare, Platinum, Kojima/Fox, and XBLA/XNA titles:
     - Original `XamAvatar*` stubs, `XamShowFriendsUI`/achievements/gamerpics/leaderboards, `XamUserCreateStatsEnumerator`, `NtCreateIoCompletion`/`NtSetIoCompletion`, `NtAllocateEncryptedMemory`, `ExRegisterTitleTerminateNotification`, `XeCrypt*` SHA/HMAC/RC4/AES/RSA primitives, and `VdQueryVideoMode` (4:3, 16:9, PAL-50/60) queries.
2. **Long-Tail Xenos GPU & Direct3D 9.0c+ Edge Cases (`src/gpu/`, `shaders/`):**
   - Complete remaining rare texture/resolve formats (`DXN`/`BC5` signed/unsigned, `k_16_16_16_16_EXPAND`, `k_10_11_11`/`k_11_11_10` signed normals, `k_4_4_4_4`, `k_1_5_5_5`, `k_5_6_5`, `k_1_REVERSE`, `k_8_A`/`k_8_B`), compute-path tessellation paired with `memexport`, instanced `SetStreamSourceFreq` edge cases, `VGT_DMA_INDEX_TYPE` 32-bit endianness variants, and rare `PM4_MEM_WRITE`/`REG_TO_MEM` idioms.
3. **Long-Tail APU / XMA1 / High-Voice-Count Audio (`src/apu/`):**
   - Support legacy **XMA1** streams alongside XMA2, high-voice-count (> 64 concurrent active contexts) stress without lock contention, multi-rate (22.05 / 24 / 32 / 44.1 / 48 kHz) `vDSP` resampling, and rapid cutscene context reuse.
4. **Falsifiable 50-Title Compatibility Scorecard (Raw Accuracy First):**
   - Run automated `≥ 15`-minute `Playable` rubric playtests across [docs/COMPATIBILITY_MATRIX.toml](docs/COMPATIBILITY_MATRIX.toml) with **zero hardcoded TitleID hacks** in emulator core code (fixing defects through authentic Xenon/Xenos/kernel behavior; using `profiles/*.toml` or `patches/*.patch.toml` strictly as a very last resort), updating statuses strictly from live test evidence until **`≥ 40 / 50` (`≥ 80.0%`) titles are verified `Playable`**.

#### Exit Criteria (Sprint #11 — The v1.0 Unlock Gate!)
- **`≥ 40 / 50` (`≥ 80.0%`) titles in [docs/COMPATIBILITY_MATRIX.toml](docs/COMPATIBILITY_MATRIX.toml) verified `Playable`** under the §7.1 rubric (sustained 30/60 FPS, clean visuals, clean audio, persistent saves, multi-level stability).
- `0` proprietary firmware requirements; `100%` `check_hygiene.sh`, `ctest` (Debug/Profile/ASan), `--verify-golden` (`10/10`), host `[gpu][metal4]`, and `XelloAppTests`.

---

### Sprint #12: Apple M5/M6 Neural Motion Vectors, Release UX Polish & Certification — **WAVE 1–2 COMPLETE (`b49ed6c`); TRACK 4 v1.0 PUBLIC RELEASE GATED AT ≥ 80% PLAYABLE**

> **Sprint #12 Wave 1–2 Complete & Certified on Live Apple M6 (`AGX G18G`, macOS `27.2.1` — see [audit-sprint12-c1a7bbd.md](docs/audits/audit-sprint12-c1a7bbd.md)):**
> 1. **Apple M5/M6 (`Apple10`+) Neural Optical Flow & Live `MTL4FXFrameInterpolator`:** Shipped 3-level MXFP8/MXFP4 `MTLTensor` (`MTLTensorUsageCompute`) + `mpp::tensor_ops::matmul2d` motion estimation, `R8Unorm` HUD/disocclusion reactive mask, 64-bin scene-cut detector, optional `MTL4MachineLearningCommandEncoder` hook, `Apple9` bypass, and 2-frame warmup `MTL4FXFrameInterpolator` wiring (`0.409–0.776 ms` 720p flow, `1.570–1.623 ms` combined, `1.0000` midpoint SSIM, `0` warm allocs).
> 2. **Native macOS 27 `XelloApp` Release UX & C99 `XelloBridge`:** Extended C99 bridge (`XelloNetworkTelemetry`, optical flow, `RumblePulseController`); bundled `COMPATIBILITY_MATRIX.toml` with WCAG AA/AAA badges & sidebar filters; added Save Data + hardened STFS DLC/Title-Update manager, paused `Swap Disc…` & System Link LAN pill, Settings System Link / `"Test Rumble"` / Neural Optical Flow controls, native `AppIcon`, and `PrivacyInfo.xcprivacy`.
> 3. **Full Wave 2 Certification (6-Agent Axiom Audit + Live `cua-driver` + 5-Cycle `memorydetective` Soak):** Resolved all 3 Axiom P1s & 10 P2s plus 4 live GUI/presentation catches (including QuartzCore `CAMetalLayer setMaximumDrawableCount:` `NSInvalidArgumentException` under `CAMetalDisplayLink`); certified **`717/717` Debug CTests**, **`107/107` live `[gpu][metal4]` (`5.05M` assertions)**, **`10/10` HW goldens** (`20.48 ms` CPU / `598.02 ms` Metal 4.1), **`71/71` `XelloAppTests`**, **`6/6` live `cua-driver` L4 GUI scenarios**, **5-cycle CLI + GUI `memorydetective` soak (`0` Xello leaks, `0` retain cycles, `517.6 MiB` peak GUI footprint `<= 3.5 GiB`)**, and **`366.82 ms` median cold launch (`< 600 ms`)**.
> 4. **Track 4 Public Release Gate (`v1_release_gate_active = true`, UNCHANGED):** `./scripts/package_dmg.sh --dry-run` verifies the honesty gate (`playable = 0/50 < 40`); Track 4 (`package_dmg.sh --execute` + `asc notarization submit/staple`) remains intentionally blocked until `>= 40 / 50` titles reach certified `playable` and the user explicitly confirms Keychain/Notary signing.

#### Goal
Deliver final Apple Silicon showcase features and production zero-leak/GUI/security certification (**Tracks 1–3 COMPLETE**), then—once commercial compatibility certifies **≥ 80% (`≥ 40 / 50`) `Playable`**—execute Track 4 to ship the public Developer ID–signed, Apple-notarized, Gatekeeper-verified **`Xello v1.0` (`Xello.dmg`)**.

#### Research Corpus Steering Anchors
- **M5/M6 Neural Accelerators (`Apple10`/`Apple11`):** [apple-macos27-metal41.md §1.5](docs/research/apple-macos27-metal41.md#L147-L165) (`MTL4MachineLearningCommandEncoder` + FP8/FP4 `MTLTensor` optical flow for `MTL4FXFrameInterpolator`, strictly zero `swift-mlx` on the hot path).
- **Production Certification & Notarized DMG:** [antigravity-apple-tooling.md](docs/research/antigravity-apple-tooling.md), [DESIGN.md](docs/DESIGN.md), [PRODUCT.md](docs/PRODUCT.md), and [scripts/package_dmg.sh](scripts/package_dmg.sh).

#### Ordered Engineering Steps
1. **Opt-In Apple M5/M6 (`Apple10`/`Apple11`) Neural Optical Flow for `MTL4FXFrameInterpolator`:**
   - Runtime-gated on `supportsFamily(.apple10)`, implement an optional inline GPU-only `MTL4MachineLearningCommandEncoder` + FP8/FP4 `MTLTensor` (`MTLTensorDataTypeMetalFloat8E4M3`/`MetalFloat4E2M1` + UE8M0 scales) motion-vector pass feeding `MTL4FXFrameInterpolator` / `MTL4FXTemporalScaler` for ultra-clean 30 → 60/120 Hz ProMotion gameplay with minimal HUD ghosting (cleanly bypassed on M3/M4 `Apple9`).
2. **Native macOS 27 `XelloApp` Release UX Polish (`app/`):**
   - Polish Library compatibility badges, Save/DLC/Title-Update & Multi-Disc Swap management UI, Bonjour System Link LAN peer indicator, and Controller Guide-button / Haptics preferences strictly per [DESIGN.md](docs/DESIGN.md) (`Operate` vs. `Experience` 0% gameplay glass rule).
3. **Final 5-Cycle Memory, GUI & Security Certification (`Profile` & `Release` Builds):**
   - Run **5 consecutive live 3D game load → play → pause Liquid Glass HUD → unload cycles** under `MallocStackLogging=1` + `memorydetective` (`captureMemgraph`, `findCycles`, `analyzeAbandonedMemory`, `verifyFix`) verifying **0 leaks / 0 retain cycles** and peak RSS **≤ 3.5 GiB** on 16 GiB M6.
   - Run full **`cua-driver` L4 native macOS GUI QA** on `agent_display` with ScreenCaptureKit evidence + all 6 Axiom audit agents (`liquid-glass-auditor`, `swiftui-performance-analyzer`, `accessibility-auditor`, `concurrency-auditor`, `memory-auditor`, `security-privacy-scanner`).
4. **Sign, Notarize, Staple & Verify `Xello v1.0` (`Xello.dmg`):**
   - With **explicit user confirmation** and isolated unsandboxed Keychain/Notary steps, execute `./scripts/package_dmg.sh --execute` (`asc xcode archive` → `xcodebuild -exportArchive` `method=developer-id` → Team-ID-matched `--timestamp` signing of embedded LGPL `.dylib`s & `Xello.app` → `hdiutil create` → `codesign` DMG → `asc notarization submit` → `asc notarization staple` → `asc notarization validate` → `spctl -a -vvv` + `axiom_xcsym_verify`).

#### Exit Criteria & Release Gate (v1.0)
- **≥ 80% commercial library `Playable` gate certified** (Sprints #14–#16).
- **0 leaks & 0 retain cycles** across 5 live 3D game load/unload cycles (`memorydetective`); cold launch **< 600 ms**; peak RSS **≤ 3.5 GiB**; **0% Liquid Glass GPU overhead** during active gameplay.
- `cua-driver` L4 GUI suite & all 6 Axiom audit agents pass `100%`; `0` files from `games/`, `SystemUpdate/`, or `.local-baselines/` exist inside `Xello.app` or `Xello.dmg`.
- `spctl -a -vvv -t open --context context:primary-signature .asc/artifacts/Xello.dmg` returns **`accepted` (`source=Notarized Developer ID`)**, `codesign -d --entitlements -` confirms ONLY `com.apple.security.cs.allow-jit = true` + Hardened Runtime + Library Validation, and `axiom_xcsym_verify` confirms 100% UUID parity with archived `.dSYM`s.

---

### Sprint #13: Foundation Hardening, 18-P0 Sweep, TSan Closure, Monolith Splits & *Fable II* 3D Unblock — **COMPLETE & VERIFIED (`061a278`)**

> **Sprint #13 Complete & Verified on Live Apple M6 (`AGX G18G`, macOS `27.2.1` — see [audit-sprint13-dc65825.md](docs/audits/audit-sprint13-dc65825.md)):**
> 1. **All 18/18 `P0` Audit Defects & Build/DAG/Signing Hardening:** Clean-clone ad-hoc/Team-ID signing separation, out-of-tree `third_party/ffmpeg-xma`, 12th hygiene gate (`16` targets / `64` acyclic `#include` edges + Apple-framework isolation), layered per-source `CVarRegistry` (`ClearLayer`), multi-session `XelloEngine` isolation & single-window Swift 6.4.2 lifecycle, `MAP_JIT` safe-point flush + atomic AOT batch publish, VMX128 `lvrx*`/`stvrx*`/`vcmpbfp` fixes, 16 KiB `PAGE_GUARD` enforcement, `DISPATCHER_HEADER` coherence + C SEH `CSpecificHandler` + millicode unwind, `HostPathDevice::RenameEntry` inode stability, `.xexp` LZX delta TUs, 64 MiB GPU constant ring + BE DMA index cache + `xenos_domain_eval` ABI + `SET_BIN_MASK` + plural `PlanReadBarriers` + format-aware clears, single-stream XMA zero-holdback, and authentic **1:1 raw hardware gamepad deadzone parity** (`0` default + `0%–25%` UI sliders) + `FEAT_RPRES` Diagnostics UI.
> 2. **Staged Monolith TU Splits & Zero-Drift Embedded Shaders:** Decomposed Runtime (`playtest_*.cc`), CLI (`cli_*.cc`, `playtest_runner.cc`), Bridge (`bridge_*.cc`), and Kernel (`xboxkrnl_*.cc`), and replaced duplicated inline `.metal` strings with CMake-generated embedded shader headers ([embed_shader.cmake](src/gpu/metal4/embed_shader.cmake)).
> 3. **ThreadSanitizer (`macos-arm64-tsan`) Closure — `0` Data Races:** Eliminated real races in [xma_context.cc](src/apu/xma_context.cc), [clock.cc](src/base/clock.cc) (`[P1-BASE-07]` Dekker `seq_cst` drain), and [dirty_tracker.cc](src/memory/dirty_tracker.cc) -> **`174 / 174` host-concurrency tests (`673,802` assertions), `0` TSan warnings**.
> 4. **Pre-Existing Sprint #11 *Fable II* Black-Screen Root-Caused & Fixed:** Aligned `MapXenosColorRenderTargetFormat(k_2_10_10_10_AS_16_16_16_16)` to `MTLPixelFormatRGB10A2Unorm` ([metal4_context.mm](src/gpu/metal4/metal4_context.mm)), bumped `k_archive_meta_schema` `4 -> 5` ([pipeline_cache.mm](src/gpu/metal4/pipeline_cache.mm)), and added a live Metal 4.1 reopen-resolve regression test ([edram_rov_test.mm](tests/unit/gpu/metal4/edram_rov_test.mm)) — unlocking **first-ever live 3D *Fable II* Bowerstone Old Town gameplay** (`1,994,564` draws, `584` textures, `7` active XMA2 streams, `0` errors, `0` Hero/Rose skin corruption, `0` NaN bloom) alongside *Diablo III* Act I (`1,592,627` draws, `51.3 FPS`, `0` visual/ROI errors). Both remain honestly at `status = "in_game"` in [docs/COMPATIBILITY_MATRIX.toml](docs/COMPATIBILITY_MATRIX.toml) under Sprint #13's fail-closed `[P1-PT-01]`/`[P1-APU-04]` Playable Rubric until Sprint #14 closes ROV throughput, `kAuhal` zone-load smoothing, and local real-Xbox-360 reference PNG baselines.

---

### Sprint #14: GPU Monolith Splits, Cold PSO Elimination (Pitfall #44), ROV Throughput, `libmspack` `LDI*` & `4/10` Local Anchors `in_game` — **COMPLETE & VERIFIED**

> **Sprint #14 Complete & Verified on Live Apple M6 (`AGX G18G`, macOS `27.2.1` — see [audit-sprint14-090ae70.md](docs/audits/audit-sprint14-090ae70.md)):**
> 1. **Wave 0 (GPU Monolith Decomposition):** Split [metal4_graphics_system.mm](src/gpu/metal4/metal4_graphics_system.mm) (`9,758 -> 2,129` LOC across `metal4_gs_{constants,draw_dispatch,resolve_readback,vrr_present}.mm` + `metal4_gs_internal.h`) and [msl4_emitter.cc](src/gpu/ucode/msl4_emitter.cc) (`5,632 -> 811` LOC across `msl4_emit_{preamble,mesh_tess,fetch_memexport,alu_cf}.cc` + `msl4_emit_internal.h`).
> 2. **Wave 1 (`P1`/`P2` GPU, Kernel/XAM & Zero-Underrun `kAuhal`):** Landed `[P1-GPU-06..13]`, `[P2-GPU-14..16]`, `[P3-GPU-19]`, `[P1-KRN-03.1..5]`, `[P2-KRN-07]`, automatic disc-embedded `00000002/` STFS DLC mount across PIRS relaunch ([content_manager.cc](src/kernel/xam/content_manager.cc)), and `kAuhal` startup/zone-load buffering (`max_queued_frames=12`, `startup_preroll=4`, `target_depth=6` -> **`0` underruns across ALL `10/10` local anchors**).
> 3. **Wave 2 (Cold PSO Elimination, `LDI*`, `XamProfileEnumerate` & ROV Throughput):** Implemented 8-property `*Unspecialized` fast `BySpecialization` + additive `.s001..s064.mtl4archive` shards (Pitfall #44 in [pipeline_cache.mm](src/gpu/metal4/pipeline_cache.mm) — crushing cold PSO hitches: *Halo 4* `102 -> 7`, *Viva Piñata* `119 -> 24`, *RE:Rev2* `73 -> 29`, warm *Diablo III* `0` hitches / `52.15 FPS` / `p50=17.48 ms`); shipped real ADR-1 `libmspack.dylib` `LDI*` ([xboxkrnl_ldi.cc](src/kernel/xboxkrnl/xboxkrnl_ldi.cc), `691/691` Forza 4 LZX chunks) + `XamProfileEnumerate` (`-99.3%` Forza 4 spin `676M -> 4.4M`); optimized ROV throughput & fixed live *Fable II* `y = 360` split via `tile_tier_a_owner[2048]` + `retain_msaa_on_tier_b` (`p50 44.43 -> 34.25 ms` `-10.18 ms`, `mat -40%`, `unpack -52.6%`).
> 4. **10-Anchor Live M6 Verification & Promotions (`4 / 10` `in_game`):** Promoted ***Resident Evil 5*** (Chapter 1-1 BSAA Kijuju 3D) and ***Resident Evil: Revelations 2*** (Episode 1 Claire Redfield 3D via auto-mounted disc DLC) to `status = "in_game"` in [docs/COMPATIBILITY_MATRIX.toml](docs/COMPATIBILITY_MATRIX.toml), unlocked first-ever live 3D Hollywood/Downtown LA open world in ***Midnight Club: LA*** (`3.77M` draws, `2,790` textures), and passed `775/775` Debug & ASan+UBSan CTests, `177/177` TSan (`0` warnings), `118/118` live M6 `[gpu][metal4]`, `10/10` HW goldens (`23.13 ms` Profile / `542.11 ms` Metal 4.1), `79/79` `XelloAppTests`, live `cua-driver` GUI QA, `10/10` corpus smoke, and `12/12` `check_hygiene.sh`.

---

### Sprint #15: `pipeline_cache` Split, P1/P2 CPU/Memory/Loader Closure, ROV Continuation, HW Tessellation, *Forza 4* 3D Restore & `5/10` Local Anchors `in_game` — **COMPLETE & VERIFIED**

> **Sprint #15 Complete & Verified on Live Apple M6 (`AGX G18G`, macOS `27.2.1` — see [audit-sprint15-031e972.md](docs/audits/audit-sprint15-031e972.md)):**
> 1. **Wave 0 (`pipeline_cache` Split & Shader Extraction):** Decomposed [pipeline_cache.mm](src/gpu/metal4/pipeline_cache.mm) (`5,943 -> 886` LOC) into 5 focused units (`pipeline_cache_{internal.h,key_hash.mm,archive_io.mm,render.mm,mesh_tess.mm}`) and extracted [edram_tier_sync.metal](shaders/edram/edram_tier_sync.metal) (`xcodegen generate` wired into `XelloShaders.metallib`).
> 2. **Wave 1 (5-Track Core CPU, Memory, Multi-DLL Loader, GPU & CLR Fixes):** Landed `[P2-PPC-08/09]` (VMX128 `VSCR.SAT`, `FPSCR.FPCC`, `FPSR.QC`), `[P2-CPU-10]` (LTCG `guest_span_start`), `[P3-ARCH-12]` ($O(1)$ TLSF `GuestAllocator`), and `[P1-LDR-02]` (64 KiB conflict-free multi-DLL VA allocator + PPC32 PE base relocation + negative-offset static TLS hardening); landed attachmentless ROV pass continuation, MSAA `kAuto` retention, 16k intrusive DMA index & `TextureCache` LRUs, `MEMEXPORT` tessellation barrier, and `1152×640` dual-`7e3` prep tests; shipped `XamCache*` (`@692/693/695` -> `0` unimpl across all 10 titles), *Forza 4* predicated `kCopy` `ClipResolveToDrawRect()` & `getGradients` channel order (Pitfall #47 — restoring 3D Turn 10/`FM` logo from 100% black), *Viva Piñata* 4-part hardware tessellation (Pitfall #46 — 100% restoring foreground 3D garden terrain, `+23.5%` FPS), and *Fez* `KeLeaveUserMode` FPR/VR preservation + `XamWriteGamerTile` (Pitfall #45 — unblocking 3D wireframe `FEZ` -> starfield Main Menu -> live Gomez bedroom).
> 3. **Wave 2 (ROV Continuation Pitfall #48 Fix & Full 10-Anchor Certification):** Caught & fixed ROV pending-clear/self-alias/clamped-canvas continuation asymmetry (*Fable II* Tier-B `-58.2%`, *MCLA* `-52.5%`/draw across `5.73M` draws, *Viva Piñata* `-43.5%`/draw), promoted ***Fez* (`584109C0`) `booting -> in_game`** (`5/10` local anchors `in_game`, `5/10` `menus`, `0` `booting`, `0` crashes, `0` unimpls, `0` underruns), and passed `790/790` Debug & ASan+UBSan CTests, `178/178` TSan (`2.78M` assertions, `0` races), `122/122` live M6 `[gpu][metal4]` (`394,593` assertions), `10/10` HW goldens (`26.38 ms` Profile / `555.81 ms` Metal 4.1), `79/79` `XelloAppTests`, `10/10` corpus smoke, and `12/12` `check_hygiene.sh`.

---

### Sprint #16: `edram_manager` Split, Pitfall #49 *Forza 4* `kDepthOnly` Alpha-Test Bypass, `rgbVFetchCache`/FPSCR Perf, QA Scenarios & `6/10` Local Anchors `in_game` — **COMPLETE & VERIFIED (`408122e`)**

> **Sprint #16 Complete & Verified on Live Apple M6 (`AGX G18G`, macOS `27.2.1` — see [audit-sprint16-815a39d.md](docs/audits/audit-sprint16-815a39d.md)):**
> 1. **Wave 0 (`edram_manager` Split & Wave 0 Profiles):** Decomposed [edram_manager.mm](src/gpu/metal4/edram_manager.mm) (`4,300 -> 844` LOC) into 4 focused units (`edram_manager_internal.h`, `edram_surface_cache.mm`, `edram_tier_sync.mm`, `edram_pass_continuation.mm`) and captured live `Time Profiler` traces on *Fable II* and *Midnight Club: LA*.
> 2. **Wave 1 (4-Track `/swarm`: Pitfall #49 *Forza 4* Fix, ROV/CPU Perf, Hardening & External QA Scenarios):** Landed **Pitfall #49** (`EdramMode::kDepthOnly` alpha-test bypass across `metal4_gs_constants.mm`, `msl4_emitter.cc`, and `metal4_gs_resolve_readback.mm` — restoring console-perfect *Forza Motorsport 4* Ferrari 458 Italia / `FM | FORZA MOTORSPORT® | 4` title visuals), `FMT_32_32_32_32_FLOAT` (`0x26`), multi-rect `ClipResolveToDrawRect`, `SCREEN_EXTENT_REPORT` viewport bypass, dirty-tracked $O(1)$ LRU `rgbVFetchCache`, split 4 KiB VS/PS constants, 2048-bit `EdramTileBitmask`, *Fable II* 7.5% `ReadHostFpsr`/`InitHost` fast paths, `[P1-VFS-03]` STFS 64-bit bounds, `[P1-CPU-05]` off-signal SMC tests, 18-API `[P2-QA-03]` C99 bridge contract tests, and `wait_visual_change` + 6 external BSD-3-Clause QA scenarios (`tests/playtest/scenarios/`).
> 3. **Wave 2 (60s ROV Canary, 10-Anchor Live M6 Verification & *MCLA* Promotion):** Promoted ***Midnight Club: Los Angeles* (`545407F8`) `menus -> in_game`** (`7.18M` draws, Lamborghini Miura Wilshire, `VEHICLE SELECT`, live 3D Sunset Strip Booker opening -> **`6/10` local anchors `in_game`, `4/10` `menus`, `0` `booting`**, `0` crashes/unimpl/underruns across all 10 anchors), isolated *Gears of War 2* Act I's `RGB(13,13,13)` 3D scene delta via Tier-A A/B, and passed **`805/805`** Debug & ASan+UBSan CTests, **`180/180`** expanded TSan (`2.78M` assertions, `0` races), **`128/128`** live M6 `[gpu][metal4]` (`377k` assertions), **`10/10`** HW goldens (`31.88 ms` Profile / `558.58 ms` Metal 4.1), **`79/79`** `XelloAppTests`, `10/10` ISOs + `16/16` DLC smoke, and **`12/12`** `check_hygiene.sh`.

---

### Sprint #17+: Post-Sprint #16 Audit Closure (`16 P0` / `54 P1`), `9–10/10` Anchor `in_game`, UMA/Residency & DMG Unblock, Real-HW `playable` Certifications & SSD Rotation Waves to `≥ 40 / 50` (`80%`) v1.0 Release — **PLANNED (Next Resume Point: Sprint #17)**

Grounded directly in our line-verified Post-Sprint #16 Deep Repository Audit ([audit-post-sprint16-408122e.md](docs/audits/audit-post-sprint16-408122e.md) — **16 `P0`**, **54 `P1`**, **36 `P2`**, and **19 `P3`/monolith items**):

- **Sprint #17 — Four Parallel Remediation Waves (100% Original BSD-3-Clause, Zero Code Copying, 0 Title-ID Hacks):**
  1. **Wave 1 — Retail Unlocks (`6/10 -> 9–10/10` Local Anchors `in_game`) & Playtest Signal Hygiene:**
     - **GPU/UCODE:** Fix **`P0-GPU-01`** (`AluScalarOpcode::kMulPrev2` missing `src0.b` & `ps <= 0.0f` check -> unlocks *Gears of War 2* Act I 3D world + `pow(x<=1, y)` across UE3/XDK) plus **`P1-GPU-01..05`** (`DetectXenosFullSurfaceOverwriteImpl` VS passthrough gate, `Metal4BarrierTracker::EndEncoder()` barrier elision, Tier-A `GAMMA` double-PWL clear, ROV `depth_bounds` gate & fixed-point `src` pre-blend clamp -> restores `Auto == Tier-A` ROV parity & *GoW 2* cyan bloom).
     - **Kernel/HID:** Fix **`P0-KRN-01`** (`XamNui*` `0x83010001 -> 0 / 0x83010014`) + **`P0-HID-01`** (`XamInputGetKeystroke[Ex]` `XINPUT_FLAG_ANYUSER`/`ANYDEVICE` masking -> unlocks *Forza Motorsport 4*), **`P0-KRN-02`** (`XamShowDeviceSelectorUI` spurious `XN_SYS_STORAGEDEVICESCHANGED`) + **`P1-KRN-01/02`** (`XamContentCreate*` `length = 0`, ARM64 `CompleteOverlapped` store order -> unlocks *Viva Piñata: TiP* save creation), and **`P0-KRN-03/04`** (`NtSetTimerEx`/`NtCancelTimer` 1B `PBOOLEAN`, `WriteGuestPpcContextRecord` authentic `CONTEXT` layout).
     - **Playtest & CI Gates:** Fix **`P1-PT-01/02`** (*Fez* 5× pixel-art phase-aware `tile_seam_score` & windowbox exclusion; *Halo 4* full-bleed backdrop `main_menu_rail` & subtitled 2.39:1 letterbox), **`P2-PT-01`** (`playable_soak` `default_max_ms = 960000` & pre-capture tail hold), and **`P2-QA-01`** (`verify_milestone.sh --host-gpu` stale Release rebuild, `playable_readiness.py`, `diff_playtest.py`, `check_hygiene.sh`).
  2. **Wave 2 — UMA RSS & GPU Residency Breakthrough (*MCLA* `~1,167 MiB` `memory_` RSS & `residencyCount = 9,983`):**
     - **Memory:** Fix **`P1-CPU-01`** (`VirtualHeap` 20 KiB `ever_written` bitmap, skip `MEM_RESERVE`/virgin `memset(0)`, release `guarded_host_aliases_` before atomic `MAP_FIXED PROT_NONE` reclaim, add `VirtualHeap::Decommit` for `MEM_DECOMMIT`), **`P0-MEM-01`** (`PhysicalHeap::Protect` underflow), and **`P1-CPU-10/11`**.
     - **GPU Residency:** Fix **`P1-GPU-09`** (TLSF-managed 4–8 MiB shared slab sub-allocator + dynamic-IB bypass for `dma_index_cache`/`rgb_vfetch_cache`, cutting *MCLA* `residencyCount 9,983 -> <100`), **`P1-GPU-08`** (`rgb_vfetch_cache` `Shutdown()` cleanup), and **`P1-GPU-06/07/10/11/12`**.
  3. **Wave 3 — CPU/AOT, Bridge, Runtime, APU/HID & Network Concurrency/Safety Hardening:**
     - **CPU/AOT:** Fix **`P0-CPU-01/02`** (Tier-1 `CompileHIR`/`Execute` epoch flush UAFs), **`P0-CPU-03`** (BE `kAtomicAdd` `kKnownVirtualLow` + `lse_in_flight` deadlock), **`P0-AOT-01/02`** (`PromoteCompiledBatch` `expected_word_offset`, `PlanJumpTables` sunk `kStoreContext`), and **`P1-CPU-03..09`**.
     - **Bridge/Runtime/App:** Fix **`P0-RT-01`** (`SyncRuntimeCVarsToSubsystems` `network_system_` UAF), **`P0-BRG-01/02`** (30+ C99 bridge `ScopedSharedLifecycleLock` guards & `CallbackHub` drain deadlock), **`P1-BRG-01..03`** (`extern "C"` exception guard, `RunTitleSession` exit/fault teardown, pause-vs-exit race), and **`P1-APP-01..03`** (`~/Library/Caches/com.xello.emulator` path alignment, `EmulatorSession.reset()` viewport preservation, `SaveAndContentService` symlink/`ditto` pipe fixes).
     - **APU/HID/Net:** Fix **`P1-APU-01..03`** (`SyncFromCVars` pause mute clobber, `XmaContext` multi-buffer subframe drop & `0xC0000000` DMA bounds), **`P1-HID-01`** (`KeyboardDriver` `Cmd+Key` & `GCKeyboard`), and **`P1-NET-01..04`** (`ShutdownSocket` FD-reuse, blocking `Connect` hang, 5 `closing` guards, multi-XEX UDP 3074 leak).
  4. **Wave 4 — Release Packaging & Notarization Unblock (`package_dmg.sh`):**
     - Fix **`P0-PKG-01`** (gate `#filePath` behind `#if DEBUG`, add `-ffile-prefix-map` / `-fdebug-prefix-map`, `strip -S -x` staged Release `.dylib`s & enable `STRIP_INSTALLED_PRODUCT = YES` in Release) and **`P1-PKG-01`** (scope `CODE_SIGN_IDENTITY = -` to Debug/Profile & pass Developer ID identity for Release), verified via `./scripts/package_dmg.sh --dry-run` & `--preflight-only`.
- **Post-Sprint #17 — Real-Hardware `playable` Certifications & `<= 12`-Game SSD Rotation Batches → `≥ 40 / 50` (`80%`) v1.0 Release:**
  1. **First Real-Hardware `playable` Certifications:** Stage authentic real-Xbox-360 HDMI reference PNGs under `.local-baselines/playtest/<TITLE_ID>/reference/` and execute 15-min `--playable-soak` certifications across the 10 local anchors, persisting `.local-baselines/certifications/<TITLE_ID>.playable.json` receipts before rotating certified ISOs off Mac SSD.
  2. **Rotation Batches 1–2 (`<= 12` Active Titles on Mac SSD → `≥ 40/50 Playable` & v1.0 Notarized `Xello.dmg`):** Rotate in Source Engine (*The Orange Box*, *Portal 2*, *L4D2*), XBLA (*Braid*, *Castle Crashers*, *Super Meat Boy*, *Geometry Wars 2*), Blam!/MT/ForzaTech siblings (*Halo 3*, *ODST*, *Reach*, *DMC4*, *SF4*, *FM3*, *Forza Horizon*), Creation/Gamebryo (*Skyrim*, *Oblivion*, *Fallout: NV*), RAGE (*Red Dead Redemption*), UE3 (*GoW1*, *ME2*, *Borderlands 2*), Japanese/3P Action (*Bayonetta*, *Dark Souls*, *MGS HD*, *TTT2*), and 1P (*Alan Wake*, *PGR4*, *Banjo-Kazooie: N&B*); cross `≥ 40/50` (`≥ 80%`) and execute Track 4 Developer ID signing + Apple Notarization + Gatekeeper certification of `Xello.dmg` upon explicit user confirmation. (Ongoing monolith splits for the remaining 6 `>3,000`-LOC TUs — `playtest_hw_golden.cc`, `mac_network_system.mm`, `aot_compiler.cc`, `xam_misc.cc`, `emulator.cc`, `a64_emitter.cc` — fold incrementally into Wave 0 of subsequent sprints.)

---

## 8. Engineering Risk Register & Mitigations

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
| **R10** | **No-Code-Copying, Third-Party License & Local `games/` / `SystemUpdate/` Asset Hygiene** | Low | Critical | Licensing incompatibility, copied/tainted code, or accidental git commit / app-bundle inclusion of user ISOs or retail system updates. | Author all original Xello core code from scratch under **BSD-3-Clause** with strict no-code-copying governance (core HLE `xboxkrnl`/`xam` boots titles with zero proprietary firmware required; user-supplied system assets mounted strictly read-only & opt-in); track third-party deps as **pinned Git submodules** under `third_party/` (isolated from `xello-*` warnings, offline builds); package LGPL-2.1 components (`libmspack`, minimal XMA/XMA2-only `ffmpeg-xma`) strictly as **embedded `.dylib`s in `Contents/Frameworks/`** sharing the same Team ID as `Xello.app` (Apple Development in Phases 1–8; Developer ID + `--timestamp` in Phase 9, LGPL-2.1 compliant + Hardened Runtime Library Validation compatible) with full attribution and verbatim LGPL-2.1 license texts; treat **`games/`** and **`SystemUpdate/`** as strictly `.gitignore`d and **READ-ONLY** (never modify, delete, commit, reverse-engineer proprietary code into Xello source, hardcode machine-specific paths to, or bundle into `Xello.app`/DMG) and **`.local-baselines/`** as strictly `.gitignore`d local-only harness output (written exclusively by `xello-cli`, never manually edited, committed, or bundled); public retail/devkit XEX2 session-decryption keys allowed (matching `AGENTS.md §3`), while never committing leaked private/XDK/CPU/KV/NAND keys or BIOS dumps. |
