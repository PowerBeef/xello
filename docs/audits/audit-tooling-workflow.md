<!-- Copyright (c) 2026 Xello Contributors -->
<!-- SPDX-License-Identifier: BSD-3-Clause -->

# Xello Project Tooling, Build/Lint/Test Infrastructure & Operational Workflow Audit

**Audit Date:** 2026-12-01 (Post-Sprint #1 `8706a9a`, Pre-Sprint #2)  
**Scope:** `AGENTS.md`, `CMakeLists.txt`, `CMakePresets.json`, `cmake/*.cmake`, `project.yml`, `scripts/*`, `.clang-format`, `.clang-tidy`, `.swiftlint.yml`, `.gitignore`, `.mobilebuildmcp/config.yaml`, `config/default.config.toml`, `packaging/*`, `tests/ui/*`, `tests/playtest/*`, `docs/REFERENCE_HANDBOOK.md`, `docs/research/README.md`, and live `ctest` / `XelloAppTests` / `clang-tidy` / `clang-format` / `libtool` behavior on Apple M6 (`macOS 27.2.1`, `Xcode 27.2`).  
**Mode:** Strictly read-only inspection; zero existing files modified.

---

## Executive Summary

Xello's core build architecture (Apple Clang 21 pinning, offline pinned `third_party/` submodules, `libmspack` + `ffmpeg-xma` LGPL-2.1 `.dylib` boundary, `cua-driver` virtual-display GUI QA, and `package_dmg.sh` Developer ID / Notary pipeline) is structurally strong — `407/407` audited source/script files carry valid `BSD-3-Clause` SPDX headers, `libxello_core.a` (`178.6 MiB` Debug) contains **`0` LGPL symbols**, and `0` deprecated macOS 27 APIs are called in source code.

However, empirical verification uncovered **one critical operational prompt-injection failure** and **seven high-impact build/lint/test/hygiene gaps** that directly slow down multi-agent sprints or silently mask defects:

| # | Critical Empirical Finding | Measured Impact | Severity |
| :-: | :--- | :--- | :---: |
| **1** | **`AGENTS.md` Silently Truncated by 38.4% in `<user_rules>`** | `AGENTS.md` is **`38,719 bytes`** (`269` lines), but Antigravity's rule-injection budget truncates at **`23,835 bytes`** (end of line 170), silently dropping **`14,884 bytes`** (lines 171–269): rows 3–13 of §5.1 Tool Routing, **all** of §5.2 Sandbox Collisions, **all** of §6 Coding/JIT/Metal/Swift/LGPL Standards, and **all** of §7 Definition of Done, `games/` Harness, Git Policy, and `/swarm` Protocol from every agent's system prompt! | **CRITICAL** |
| **2** | **`scripts/lint.sh` Blind to 64 C++/Obj-C++ TUs & Exits 0 on Warnings** | `.clang-tidy:16` sets `WarningsAsErrors: ''` and `lint.sh:81` omits `--warnings-as-errors='*'`. `collect_cpp_sources()` skips all **`14` `src/**/*.mm`** files (hiding **`119` live warnings**, including `bugprone-exception-escape` in `~EdramRovEngine`), all **`50` `tests/unit/**/*.{cc,mm}`** files, and all **`13` `shaders/**/*.{metal,h}`** files (`723` `clang-format` violation lines). Missing repo `.swift-format` file; serial `clang-tidy` takes ~3–4 min vs **`40.3s`** parallel (`-P 8`). | **HIGH** |
| **3** | **Xcode LGPL `.dylib` Staging Config-Contamination & Stale `xcfilelist`** | `build/xcode_staged/` is a single directory shared across `Debug`/`Profile`/`Release` even though all 3 LGPL `.dylib`s are binary-distinct per config; combined with `project.yml:81` `basedOnDependencyAnalysis: true`, switching configs without `--clean` can embed Debug `.dylib`s into a Release app. `xello_core_inputs.xcfilelist` is manual-only and omits `third_party/`. | **HIGH** |
| **4** | **`shader_archive_test.mm:643` SIGSEGV Root Cause + Silent GPU Skips** | `InspectShaderArchiveFile()` (`pipeline_cache.mm:694-722`) falls through to `kValidCandidate` for arbitrary `0xDEADBEEF` binary garbage, passing malformed bytes directly to macOS 27.2.1 `[device newArchiveWithURL:error:]`. Furthermore, sandboxed `ctest` silently skips all live Metal 4.1 unit tests (`rc=0`) unless `XELLO_REQUIRE_GPU=1` runs on the host. | **HIGH** |
| **5** | **`ctest` & `MetalFXTests` Load-Sensitive KPI Flakiness** | `17` wall-clock/throughput assertions are mixed directly into default unit tests (including `dirty_tracker_test.cc:204` `> 8 GB/s` and `MetalFXTests.swift:300-312` `< 1.2 ms`, which violates M6 DVFS Field Note #6 by using single-encode commits with CPU wait bubbles and lacks `MTL_DEBUG_LAYER`/`METAL_CAPTURE_ENABLED` guards). | **HIGH** |
| **6** | **Live Hygiene Defects Caught by Audit** | (a) Literal control-byte rename artifacts `\x01PROTECT_AGXELLO_U\x02G18G` / `\x01PROTECT_AGXELLO_L\x02g18g` survive in 3 tracked files (`msl4_emitter.h:403`, `ucode_test.cc:2810`, `docs/research/README.md:53` — breaking its heading anchor!). (b) `config/default.config.toml` has **15 unregistered keys** while **20 live CVars** are absent from it. (c) `package_dmg.sh:175` omits `*.god`/`*.svod`. | **HIGH** |
| **7** | **Zero Sanitizer / Coverage CMake Presets & Missing Automation Scripts** | `CMakePresets.json` has no `ASan`/`UBSan`, `TSan`, or `Coverage` presets and omits `CLANG_MODULE_CACHE_PATH` from `environment`. No `check_hygiene.sh`, `diff_playtest.py`, `coverage.sh`, or `verify_milestone.sh` scripts exist yet. | **HIGH / MEDIUM** |

---

## Priority Summary Matrix

| Priority Tier | ID | Upgrade Item | Primary Files / Targets | Effort |
| :--- | :---: | :--- | :--- | :---: |
| **HIGH ROI (Do Now)** | **U-01** | Refactor `AGENTS.md` to **≤ 19.5 KiB** (zero `<user_rules>` truncation), fix stale items, add 12 M6 pitfalls, Swarm rules, Copyleft firewall, Dossiers #5–#8 & Playtest loop | [AGENTS.md](file:///Users/patricedery/Coding%20projects/x-metal/AGENTS.md) | M |
| **HIGH ROI (Do Now)** | **U-02** | Fix `scripts/lint.sh` + `.clang-tidy` (`WarningsAsErrors`, parallel `-P 8`, include `src/**/*.mm`, `tests/unit/`, `shaders/`, pin `.swift-format`, fail on missing tools) | [scripts/lint.sh](file:///Users/patricedery/Coding%20projects/x-metal/scripts/lint.sh), [.clang-tidy](file:///Users/patricedery/Coding%20projects/x-metal/.clang-tidy), `.swift-format` | M |
| **HIGH ROI (Do Now)** | **U-03** | Create `./scripts/check_hygiene.sh` (1-sec gate incl. `AGENTS.md` byte ceiling, rename control-byte check, CVar/TOML parity, link/anchor check, LGPL symbol check) + fix the 3 live hygiene defects | `scripts/check_hygiene.sh`, [msl4_emitter.h](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/gpu/ucode/msl4_emitter.h#L403), [ucode_test.cc](file:///Users/patricedery/Coding%20projects/x-metal/tests/unit/gpu/ucode/ucode_test.cc#L2810), [docs/research/README.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/README.md#L53), [default.config.toml](file:///Users/patricedery/Coding%20projects/x-metal/config/default.config.toml), [package_dmg.sh](file:///Users/patricedery/Coding%20projects/x-metal/scripts/package_dmg.sh#L175-L186) | S–M |
| **HIGH ROI (Do Now)** | **U-04** | Fix `pipeline_cache.mm` corrupt archive magic whitelist (`shader_archive_test.mm:643` SIGSEGV) + decouple `[perf]`/`[kpi]` Catch2 tags & fix `MetalFXTests.swift` DVFS batching | [pipeline_cache.mm](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/pipeline_cache.mm#L694-L722), [shader_archive_test.mm](file:///Users/patricedery/Coding%20projects/x-metal/tests/unit/gpu/metal4/shader_archive_test.mm#L628-L658), [dirty_tracker_test.cc](file:///Users/patricedery/Coding%20projects/x-metal/tests/unit/memory/dirty_tracker_test.cc#L150-L207), [MetalFXTests.swift](file:///Users/patricedery/Coding%20projects/x-metal/tests/integration/MetalFXTests.swift#L296-L312) | S–M |
| **HIGH ROI (Do Now)** | **U-05** | Create `./scripts/diff_playtest.py` for Sprint #2+ retail bring-up telemetry & SSIM delta comparisons | `scripts/diff_playtest.py` | S |
| **HIGH ROI (Do Now)** | **U-06** | Fix Xcode `.dylib` staging config-contamination, auto-fresh `xcfilelist`, and add `CLANG_MODULE_CACHE_PATH` to `CMakePresets.json` | [build_core_for_xcode.sh](file:///Users/patricedery/Coding%20projects/x-metal/scripts/build_core_for_xcode.sh), [gen_xcfilelists.sh](file:///Users/patricedery/Coding%20projects/x-metal/scripts/gen_xcfilelists.sh), [project.yml](file:///Users/patricedery/Coding%20projects/x-metal/project.yml), [CMakePresets.json](file:///Users/patricedery/Coding%20projects/x-metal/CMakePresets.json) | M |
| **MEDIUM ROI (Next Sprint)** | **U-07** | Add Sanitizer (`macos-arm64-asan-ubsan`, `macos-arm64-tsan`) & Coverage (`macos-arm64-coverage`) CMake presets + `./scripts/coverage.sh` | [CMakePresets.json](file:///Users/patricedery/Coding%20projects/x-metal/CMakePresets.json), [XelloTargets.cmake](file:///Users/patricedery/Coding%20projects/x-metal/cmake/XelloTargets.cmake), `scripts/coverage.sh` | M |
| **MEDIUM ROI (Next Sprint)** | **U-08** | Create `./scripts/verify_milestone.sh` single-command DoD orchestrator (`--quick` / `--milestone` / `--host-gpu`) | `scripts/verify_milestone.sh` | S–M |
| **MEDIUM ROI (Next Sprint)** | **U-09** | Clean up the **119 existing `src/**/*.mm` `clang-tidy` warnings** (prioritizing the 3 `bugprone-exception-escape` findings in `edram_rov.mm`) so strict `.mm` gating can be enforced | `src/gpu/metal4/*.mm`, `src/hid/*.mm` | M |
| **NICE TO HAVE** | **U-10** | Simplify `libxello_core.a` merge (`libtool -static` direct in `0.32s` + unique `module_info` names) & verify `build_core_for_xcode.sh` archive-deletion invalidation | [build_core_for_xcode.sh](file:///Users/patricedery/Coding%20projects/x-metal/scripts/build_core_for_xcode.sh#L133-L165), `src/*/module_info.cc` | S |
| **NICE TO HAVE** | **U-11** | Format `shaders/**/*.{metal,h}` once with `clang-format` + add offline MSL lint hook + `ccache` sloppiness tuning | `shaders/**`, [.clang-format](file:///Users/patricedery/Coding%20projects/x-metal/.clang-format), [CMakePresets.json](file:///Users/patricedery/Coding%20projects/x-metal/CMakePresets.json) | S |

---

## Dimension 1: `AGENTS.md` Accuracy, Truncation Crisis & Upgrade Blueprint

### 1.1 CRITICAL Finding — Silent `<user_rules>` Prompt-Injection Truncation (`HIGH ROI — Do Now`, `U-01`)

Direct byte inspection of [AGENTS.md](file:///Users/patricedery/Coding%20projects/x-metal/AGENTS.md) and the live `<user_rules>` system injection confirms a severe workflow defect:

- **Total file size:** **`38,719 bytes`** (`269` lines).
- **Exact prompt-injection cutoff:** Line `170` (`cum_bytes = 23,836`; Antigravity truncates at **`~23,835 bytes`** / ~24 KiB rule budget, appending `<truncated 14884 bytes>`).
- **Silently dropped content (`14,884 bytes` = `38.44%` of the file, lines 171–269):**
  - **§5.1 rows 3–13** (`context7`, `mobilebuildmcp`, `lldb-mcp`, `axiom_xcprof_*`, `memorydetective`, `axiom_xcsym_*`, `MTLCaptureManager`, `impeccable`, `cua-driver`, `asc`, `pyghidra-mcp`).
  - **100% of §5.2** (Terminal Sandbox Collisions: `xcrun metal` Cryptex `EPERM`, `xctrace` `NSCocoaErrorDomain 512`, bare `swift` ModuleCache `EPERM`, `asc` Keychain isolation).
  - **100% of §6** (ARM64 JIT register contract `x19`–`x23` / `x18` forbidden / store-before-dirty, Metal 4 presentation sequence, MSL 4.1 `MTL_MATH_MODE = SAFE`, Swift 6.4.2 concurrency & bridge types, LGPL-2.1 `.dylib` Team-ID parity).
  - **100% of §7** (Strict Definition of Done, `games/` & `SystemUpdate/` compatibility harness commands & stage table, Conventional Commits / never `git push`, Pre-Commit checks, and `/swarm` Multi-Agent Protocol).

**Consequence:** Every fresh Antigravity session and every spawned `/swarm` worker starts **without** the coding standards, sandbox routing rules, DoD gates, Git rules, or `/swarm` protocol in its system prompt unless it explicitly invokes `read_file("AGENTS.md")`.

### 1.2 Line-by-Line Staleness & Missing Lessons Audit in `AGENTS.md`

| Ref in `AGENTS.md` | Verified Defect / Gap | Ground Truth & Exact Required Fix |
| :--- | :--- | :--- |
| **§1 Lines 17–20** | Lists only Dossiers #1–#4; completely omits **Dossiers #5–#8**, `docs/REFERENCE_HANDBOOK.md`, `docs/research/README.md`, `docs/PRODUCT.md`, and `docs/DESIGN.md`. | Link [docs/REFERENCE_HANDBOOK.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/REFERENCE_HANDBOOK.md), [docs/research/README.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/README.md) (all 8 dossiers: #1–#4 plus `xbox360-ecosystem-survey.md`, `xbox360-hardware-and-dev-docs.md`, `ppc-to-arm64-translation.md`, `xbox360-d3d9-to-metal41.md`), `docs/PRODUCT.md`, and `docs/DESIGN.md`. |
| **§2.2 Line 45** | Runtime-Detected Tiers probes `FEAT_AFP` and `FEAT_CSSC` but omits live-verified M6 **`FEAT_RPRES=1`** (12-bit hardware `FRECPE`/`FRSQRTE` matching Xenon `vrefp`/`vrsqrtefp`). | Add `hw.optional.arm.FEAT_RPRES` alongside `FEAT_AFP`/`FEAT_CSSC` (per [REFERENCE_HANDBOOK.md §2 #12](file:///Users/patricedery/Coding%20projects/x-metal/docs/REFERENCE_HANDBOOK.md#L81)). |
| **§3 / §6.4** | No **Copyleft License Firewall** naming the surveyed peer ecosystems. | Codify strict NO CODE COPYING from `GPL-2.0` (`xenon`, `xenra`/`xemu`, `RPCS3`, `Dolphin`, `QEMU`, `SheepShaver`, `PearPC`), `MPL-2.0` (`Cemu`), `AGPL-3.0` (`Xendroid+`), `GPL-3.0` (`Velocity`, `DingusPPC`, `Darling`), and binary-only (`X360 Mobile`, Rosetta 1/2), referencing [docs/research/README.md §4](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/README.md#L75-L84). |
| **§4.1 Line 93** | **Factual license errors:** lists `xbyak_aarch64 (BSD-3-Clause)` and `zarchive (MIT)`. | Correct to **`xbyak_aarch64 (Apache-2.0)`** and **`zarchive (MIT-0)`** matching [CMakeLists.txt:94](file:///Users/patricedery/Coding%20projects/x-metal/CMakeLists.txt#L94) and [packaging/THIRD_PARTY_LICENSES.md:13,15](file:///Users/patricedery/Coding%20projects/x-metal/packaging/THIRD_PARTY_LICENSES.md#L13-L15). |
| **§4.1 Line 103 & §4.2 Lines 147–159** | Lists only `build_core_for_xcode.sh`, `gen_xcfilelists.sh`, `lint.sh`; omits `build_ffmpeg_xma.sh` & `package_dmg.sh`. §4.2 prints 11 raw DMG shell lines instead of referencing `./scripts/package_dmg.sh`. | Replace raw DMG block (saves ~1.1 KiB!) with `./scripts/package_dmg.sh --dry-run \| --preflight-only \| --execute --team-id <TEAM_ID>` and link `packaging/THIRD_PARTY_LICENSES.md`. |
| **§4.2 Line 146 & §7.3 Line 268** | **Broken macOS 27 command:** recommends `codesign -d --entitlements :- <Xello.app>`. | On macOS 27 DER-only entitlement blobs, `:-` (deprecated XML slot) fails or returns empty ([REFERENCE_HANDBOOK.md §2 #8](file:///Users/patricedery/Coding%20projects/x-metal/docs/REFERENCE_HANDBOOK.md#L77), [package_dmg.sh:291](file:///Users/patricedery/Coding%20projects/x-metal/scripts/package_dmg.sh#L291)). Fix to **`codesign -d --entitlements - <Xello.app>`** (matching `[Bool] true` or `<true/>`). |
| **Missing Section** | **12 Empirically Verified Apple M6 / macOS 27.2.1 / Metal 4.1 (`AGX G18G`) Pitfalls** are absent from `AGENTS.md` (currently only in 87 KiB `REFERENCE_HANDBOOK.md`). | Add a compact 12-bullet guardrail table (~1.8 KiB) covering all 12 empirical pitfalls: (1) `CaptureBinaries`-only `MTL4PipelineDataSetSerializer`, (2) `makeArchive(url:)` vs `MTL_SHADER_VALIDATION=1`, (3) ~12× MetalFX/PSO slowdown under validation, (4) `vertex void` on `rasterizationEnabled = NO` `memexport`, (5) additive Xenos swizzles `0x00`/`0x6C`, (6) M6 GPU DVFS batching, (7) `MacOSX27.2.sdk` absent beta Liquid Glass symbols (`.scrollExtensionMode`, `glassEffect(_:in:isEnabled:)`), (8) DER `codesign -d --entitlements -`, (9) crystal-locked AUHAL `frames_rendered()`, (10) SwiftPM `.cxx2b` + `CLANG_MODULE_CACHE_PATH`, (11) `DCZID_EL0.BS=4` (2× 64 B `DC ZVA`), (12) `FEAT_RPRES=1` 12-bit `FRECPE`/`FRSQRTE`. |
| **§7.2 Lines 231–255** | Missing **`gpu-accuracy`** and **`playtest`** stages (both live in [src/cli/main.cc:275-276](file:///Users/patricedery/Coding%20projects/x-metal/src/cli/main.cc#L275-L276)), and omits the **Playtesting & Real-Hardware Reference Expansion Workflow**. | Add `xello-cli --stage=playtest` (`--playtest-ref-spec=tests/playtest/reference_specs/<TITLE_ID>.reference.toml`, `--playtest-capture-gputrace-on-error`), Tier-A vs Tier-B `CompareTierFrames()`, `.gputrace` Xcode triage, `./scripts/diff_playtest.py`, and the 5-step new-game reference expansion rule (linking `tests/playtest/reference_specs/README.md`). |
| **§7.3 Line 269** | `/swarm` protocol recommends `workspace:"share"` without codifying empirically discovered parallel-worker isolation rules! | Codify exact Sprint #1 + Phase 7–9 swarm rules: (a) Prefer `workspace:"inherit"` with **strictly disjoint file/target ownership** when workers build/edit non-overlapping modules, OR `workspace:"share"` for conflicting edits; (b) NEVER share `build/macos-arm64-*` concurrently across parallel builders — each parallel worker building CMake MUST use a private `/tmp/xello_<worker>_build` dir (with `CCACHE_DIR=$PWD/build/.ccache`, `CLANG_MODULE_CACHE_PATH=/tmp/clang-module-cache`) and **`rm -rf` it before posting `[done]`**; (c) Worker roster names **≤ 24 chars** (`[a-z0-9][a-z0-9_-]*`); (d) Run **`mobilebuildmcp` `test_macos` solo** (zero concurrent GPU/CPU builds) so `MetalFX < 1.2 ms` isn't distorted by contention; (e) Verify live Metal 4 C++ unit tests outside sandbox with **`XELLO_REQUIRE_GPU=1`** (sandboxed `ctest` skips GPU tests!). |

### 1.3 Concrete `AGENTS.md` Budget Blueprint (Target: ≤ 19,500 Bytes / ~19.0 KiB)

To guarantee **0 bytes truncated** in `<user_rules>` (leaving **> 4 KiB safety margin** below the 23,835-byte cliff), restructure `AGENTS.md` into a high-density operational index that links out to `docs/REFERENCE_HANDBOOK.md` and `docs/research/antigravity-apple-tooling.md` for long prose:

| Section | Proposed Scope | Target Budget | Moved Out To |
| :--- | :--- | :---: | :--- |
| **§1 Identity, Floor & Canonical Index** | 5-row host/toolchain table + links to `ARCHITECTURE.md`, `IMPLEMENTATION_PLAN.md`, `REFERENCE_HANDBOOK.md`, `docs/research/README.md` (Dossiers #1–#8), `PRODUCT.md`, `DESIGN.md`, SDK paths | `2.0 KiB` | Verbose dossier blurbs stay in `docs/research/README.md` |
| **§2 Locked-In ADRs (1–5) & Core Invariants** | Compact ADR-1..5 bullets (correcting `xbyak_aarch64` Apache-2.0, `ZArchive` MIT-0) + Hardware gate (`Apple9`+`Metal4`, runtime `Apple10/11`, `FEAT_AFP/CSSC/RPRES`) | `2.6 KiB` | Subsystem deep-dives stay in `ARCHITECTURE.md` & `REFERENCE_HANDBOOK.md §1` |
| **§3 Hard Rules ("Never Do This") + Copyleft Firewall** | Deprecated macOS 27 APIs, Info.plist/Entitlements, UMA `mprotect` ban, RT Audio ban, Banned translation/HW misuses, 0% Gameplay Liquid Glass, DAG rules, `games/`/`SystemUpdate/`/`.local-baselines/`, 24-repo Copyleft Firewall | `3.0 KiB` | Detailed peer table stays in `docs/research/README.md §4` & `REFERENCE_HANDBOOK.md §3` |
| **§4 Empirically Verified M6 / macOS 27.2.1 Guardrails (12 Pitfalls)** | Crisp 12-row table of live `AGX G18G` / `MacOSX27.2.sdk` pitfalls (linking `REFERENCE_HANDBOOK.md §2`) | `2.4 KiB` | Code anchors & extended notes stay in `REFERENCE_HANDBOOK.md §2` |
| **§5 Build, Test, Lint, Playtest & Release Commands** | Exact CMake/CTest (`macos-arm64-*`, `asan-ubsan`, `tsan`), `XELLO_REQUIRE_GPU=1`, `xcodegen`, `build_core_for_xcode.sh`, `lint.sh`, `check_hygiene.sh`, `coverage.sh`, `verify_milestone.sh`, `diff_playtest.py`, `package_dmg.sh`, `mobilebuildmcp` defaults, `codesign -d --entitlements -`, `.cxx2b` | `3.0 KiB` | Full 15-target descriptions stay in `ARCHITECTURE.md §2`; full DMG shell commands live inside `scripts/package_dmg.sh` |
| **§6 MCP Routing & Terminal Sandbox Rules** | Compact Task→Tool table + 4 sandbox collision rules (`xcrun metal`, `xctrace`, `swift`, `asc`/Keychain) + top Axiom skills/agents | `2.5 KiB` | Exhaustive MCP flag lists stay in `docs/research/antigravity-apple-tooling.md` |
| **§7 Coding Standards, DoD, Playtest Loop & `/swarm` Protocol** | ARM64 JIT register contract (`x19–x23`, no `x18`), Metal 4 presentation, MSL 4.1 (`TowardZero`, `SAFE`), Swift 6.4.2 settings, 6-step DoD, Playtest + Reference Spec loop, Git Conventional Commits, and full `/swarm` isolation rules | `3.2 KiB` | Detailed playtest schema stays in `tests/playtest/README.md` & `reference_specs/README.md` |
| **TOTAL** | **Complete, 100% Un-Truncated Injection** | **`~18.7 KiB` (≤ 19,500 B)** | **Enforced automatically by `./scripts/check_hygiene.sh` (`<= 20,480 B`)** |

---

## Dimension 2: Build, Lint, Static Analysis & Xcode Bridge Tooling

### 2.1 `scripts/lint.sh`, `.clang-tidy` & Missing `.swift-format` (`HIGH ROI — Do Now`, `U-02`, `U-09`)

Empirical audit of [scripts/lint.sh](file:///Users/patricedery/Coding%20projects/x-metal/scripts/lint.sh) and [.clang-tidy](file:///Users/patricedery/Coding%20projects/x-metal/.clang-tidy) revealed **six concrete defects**:

1. **Silent Exit-0 on `clang-tidy` Warnings (Root Cause of Sprint #1 Slippage):**
   - [.clang-tidy:16](file:///Users/patricedery/Coding%20projects/x-metal/.clang-tidy#L16) sets `WarningsAsErrors: ''`.
   - [scripts/lint.sh:81](file:///Users/patricedery/Coding%20projects/x-metal/scripts/lint.sh#L81) invokes `"${CLANG_TIDY}" -p "$(dirname "${COMPILE_DB}")" --quiet "${CPP_TU_FILES[@]}"` with **no `--warnings-as-errors`**.
   - Result: `clang-tidy` prints warnings to stdout and exits `0`, so `lint.sh` happily prints `[lint] All checks passed.`!
2. **Complete Blind Spot on `src/**/*.mm` (14 Objective-C++ Files — 119 Hidden Live Warnings!):**
   - [scripts/lint.sh:39](file:///Users/patricedery/Coding%20projects/x-metal/scripts/lint.sh#L39) `collect_cpp_sources()` matches ONLY `*.cc` and `*.cpp`, omitting `*.mm` despite all `14` `src/**/*.mm` files being present in `build/macos-arm64-debug/compile_commands.json`!
   - Live run of Homebrew LLVM 23 `clang-tidy` on all 14 `src/**/*.mm` files executed cleanly (`stderr = ''`) and exposed **`119` warnings**, including real bugs:
     - **`bugprone-exception-escape`** at `src/gpu/metal4/edram_rov.mm:394` (`ParseEdramModeOverride`), `edram_rov.mm:424` (`GetConfiguredEdramModeOverride`), and **`edram_rov.mm:887` (`~EdramRovEngine` — destructor can call `std::terminate`!)**
     - **`performance-no-automatic-move`** at `src/gpu/metal4/edram_rov.mm:176,182`
     - `modernize-use-auto`, `modernize-use-designated-initializers`, and `readability-identifier-naming` (`kEmbeddedRectQuadMsl` etc. in `mesh_pipeline.mm`).
3. **Complete Blind Spot on `tests/unit/**/*.{cc,mm}` (50 Files) & `shaders/**/*.{metal,h}` (13 Files):**
   - `clang-tidy` skips `tests/unit/` entirely (all 43 `.cc` + 7 `.mm` entries are in `compile_commands.json`; a 5-file sample immediately found 3 `modernize-use-auto` warnings in `tests/unit/apu/`).
   - `clang-format` (`scripts/lint.sh:55`) only scans `include src tests/unit` — skipping `shaders/` (`8` `.metal` + `5` `.h` files). Live `clang-format --dry-run --Werror` on `shaders/` reported **`723` violation lines** (primarily comment alignment and wrapping).
   - Note: `clang-tidy` cannot directly parse `.metal` shaders because they aren't in `compile_commands.json`, but `clang-format` handles `.metal` cleanly as C++-like syntax (with `--style=file` or an explicit `Language: Cpp` fallback).
4. **Serial `clang-tidy` Execution Bottleneck (~5× Slower Than Necessary):**
   - [scripts/lint.sh:81](file:///Users/patricedery/Coding%20projects/x-metal/scripts/lint.sh#L81) passes all `125` `src/**/*.cc` files to a single single-threaded `clang-tidy` process (~3–4 minutes).
   - Empirically benchmarked on Apple M6 with `xargs -0 -P 8 -n 8`: all `125` `src/**/*.cc` files completed in **`40.3s`** (`0` warnings!). Adding a `--changed` flag (scanning only `git diff --name-only HEAD` + untracked files) drops inner-loop linting to **< 5 seconds**!
5. **Missing Repo-Pinned `.swift-format` Configuration File:**
   - Verified via root directory listing: **no `.swift-format` file exists**.
   - [scripts/lint.sh:111](file:///Users/patricedery/Coding%20projects/x-metal/scripts/lint.sh#L111) runs `xcrun swift-format lint --strict` using Xcode's implicit built-in defaults (`lineLength: 100`, `indentation: 2`), which conflicts with [.swiftlint.yml:58](file:///Users/patricedery/Coding%20projects/x-metal/.swiftlint.yml#L58) (`line_length: warning: 120, error: 140`) and can silently break when Xcode updates default rules.
6. **Silent Pass When Required Linters Are Absent:**
   - [scripts/lint.sh:66,83,104](file:///Users/patricedery/Coding%20projects/x-metal/scripts/lint.sh#L66) and line 86 (missing `compile_commands.json`) print a warning and exit `0`.

**Concrete Upgrade Specification (`U-02` + `U-09`):**
- **`.clang-tidy`:** Set `WarningsAsErrors: '*'` (after cleaning up the 119 `src/**/*.mm` warnings in `U-09`, or pass `--warnings-as-errors='*'` for `src/**/*.cc` immediately and enable for `src/**/*.mm` once `U-09` lands; add `tests/unit/` with `-readability-magic-numbers,-bugprone-unchecked-optional-access` or check-only test profile so Catch2 macros don't produce false positives).
- **`.swift-format`:** Commit a minimal repo-root JSON config pinned to Xello's Swift 6.4.2 style (`version: 1`, `lineLength: 120` aligned with `.swiftlint.yml`, `indentation: { "spaces": 2 }`, `tabWidth: 2`, `respectsExistingLineBreaks: true`) and pass `--configuration "${REPO_ROOT}/.swift-format"` in `scripts/lint.sh`.
- **`scripts/lint.sh`:**
  - Support flags: `--fix`, `--changed` (git-modified files only for fast inner-loop checks), `--jobs N` (default `8`), `--include-mm` (default ON once `U-09` clears the 119 warnings), `--include-tests`, `--include-shaders`, `--allow-missing-tools`.
  - Run `clang-tidy` in parallel via `xargs -0 -P "${JOBS}" -n 4` with `--warnings-as-errors='*'` (preserving nonzero exit code across all workers).
  - Add `shaders/` (`*.metal`, `*.h`) to `clang-format` (after a single clean formatting commit `U-11`).
  - Fail nonzero if `clang-format`, `clang-tidy`, `swiftlint`, or `compile_commands.json` is missing (unless `--allow-missing-tools` is explicitly passed).

---

### 2.2 Xcode Core Bridge (`build_core_for_xcode.sh`, `gen_xcfilelists.sh`, `project.yml`) (`HIGH ROI — Do Now`, `U-06`; `NICE TO HAVE`, `U-10`)

Empirical audit exposed **three real build-correctness / speed issues**:

1. **CRITICAL: LGPL `.dylib` Configuration-Contamination Bug in `build/xcode_staged/` (`U-06`):**
   - Live SHA-256 verification proved all 3 LGPL-2.1 `.dylib`s are **binary-distinct** across `Debug`, `Profile`, and `Release`:
     - `libmspack.dylib`: Debug `13383088119e` ≠ Profile `9564d2456392` ≠ Release `706558ded2fc`
     - `libavutil.dylib`: Debug `f73088323f27` ≠ Profile `56d8f2f8813d` ≠ Release `df87d16b3390`
     - `libavcodec.dylib`: Debug `f111aa0af21f` ≠ Profile `368212e5aff0` ≠ Release `3a03db19a475`
   - Yet [project.yml:122-133](file:///Users/patricedery/Coding%20projects/x-metal/project.yml#L122-L133) embeds all three from a **single un-namespaced directory `build/xcode_staged/`**, while [project.yml:81](file:///Users/patricedery/Coding%20projects/x-metal/project.yml#L81) enables `basedOnDependencyAnalysis: true` with [gen_xcfilelists.sh:50-58](file:///Users/patricedery/Coding%20projects/x-metal/scripts/gen_xcfilelists.sh#L50-L58) listing `$(SRCROOT)/build/xcode_staged/*.dylib` as outputs.
   - **Failure scenario:** Build `Release` (time $T_1$) → build `Debug` (time $T_2 > T_1$, overwriting `build/xcode_staged/*.dylib` with Debug `-O1 -DXELLO_DEBUG=1` dylibs) → build `Release` (no source edits). Because `build/macos-arm64-release/lib/libxello_core.a` ($T_1$) and `build/xcode_staged/*.dylib` ($T_2$) are BOTH newer than all source files ($T_0$), Xcode's dependency analyzer **skips `build_core_for_xcode.sh`** and silently embeds **`Debug` LGPL `.dylib`s into the `Release` `Xello.app`**!
   - **Fix (`U-06`):**
     - Option A (cleanest): Replace `basedOnDependencyAnalysis: true` + brittle manual `.xcfilelist` with `basedOnDependencyAnalysis: false` on the pre-build script (because `build_core_for_xcode.sh` ALREADY has a ~30 ms `ninja -n` fast no-op path that checks `stage_lgpl_dylibs` via `cmp -s` on every invocation!), **AND** record `build/xcode_staged/.active_preset` so switching configs always refreshes `build/xcode_staged/*.dylib` cleanly.
     - Option B (if keeping `basedOnDependencyAnalysis: true` to silence Xcode's script-phase warning): Stage into config-scoped `build/macos-arm64-$(XELLO_CMAKE_PRESET)/lib/` via a post-compile `Copy Files` / `Run Script` embed+sign phase OR generate `build/xello_core_inputs.xcfilelist` automatically during CMake configure (`configure_file` / CMake `POST_BUILD`) AND add `build/xcode_staged/.active_preset_$(XELLO_CMAKE_PRESET)` as a config-stamped output!
2. **Stale `build/xello_core_inputs.xcfilelist` Risk & Missing `third_party/` Inputs (`U-06`):**
   - Currently `build/xello_core_inputs.xcfilelist` happens to match (`294/294` files), ONLY because it was manually refreshed after Sprint #1. Adding any new `.h`/`.cc`/`.mm` file without manually running `./scripts/gen_xcfilelists.sh` leaves Xcode silently skipping C++ rebuilds!
   - Furthermore, [gen_xcfilelists.sh:31](file:///Users/patricedery/Coding%20projects/x-metal/scripts/gen_xcfilelists.sh#L31) scans only `cmake include src` — completely missing `third_party/` submodule sources (`libmspack`, `xbyak_aarch64`, `tlsf`, `zarchive`, `zstd`, `spdlog`, `tomlplusplus`) and `scripts/gen_xcfilelists.sh` itself.
   - **Fix:** Add `--check` mode to `gen_xcfilelists.sh` (invoked by `check_hygiene.sh` to catch drift in < 0.1s), auto-invoke `gen_xcfilelists.sh` inside `build_core_for_xcode.sh`, and switch `project.yml` pre-build script to Option A (`basedOnDependencyAnalysis: false`) or auto-syncing config-stamped outputs.
3. **`ar -x` Extraction Overhead & Deleted-Archive Blind Spot (`U-10`):**
   - [build_core_for_xcode.sh:133-165](file:///Users/patricedery/Coding%20projects/x-metal/scripts/build_core_for_xcode.sh#L133-L165) unpacks all 20 `.a` archives (`178.6 MiB` total) via `ar -x` + a bash `mv` loop to avoid filename collisions among the `8` libraries containing `module_info.cc.o`.
   - Live benchmark: `/usr/bin/libtool -static -no_warning_for_no_symbols -o out.a "${INPUT_ARCHIVES[@]}"` accepts all 20 `.a` archives directly in **`0.32s`** (`rc=0`, `0 stderr lines`, exact `178.6 MiB`).
   - Also, `archives_need_merge()` only checks `-nt` mtimes — if a library `.a` is *removed*, `libxello_core.a` retains stale symbols. Writing a sorted manifest checksum (`build/<preset>/lib/.xello_core_manifest`) guarantees re-merge on archive add/remove as well as mtime change.
   - `ccache` stats (`build/.ccache`): **`98.07%`** cacheable (`8,266/8,429`), **`36.58%`** hit rate (`3,024` hits, `1.7 / 5.0 GiB` used) — healthy and well-sized.

---

### 2.3 `CMakeLists.txt`, `CMakePresets.json` & `cmake/*.cmake` (`HIGH ROI`, `U-06`; `MEDIUM ROI`, `U-07`)

Audit of [CMakeLists.txt](file:///Users/patricedery/Coding%20projects/x-metal/CMakeLists.txt), [CMakePresets.json](file:///Users/patricedery/Coding%20projects/x-metal/CMakePresets.json), [cmake/SetupAppleToolchain.cmake](file:///Users/patricedery/Coding%20projects/x-metal/cmake/SetupAppleToolchain.cmake), and [cmake/XelloTargets.cmake](file:///Users/patricedery/Coding%20projects/x-metal/cmake/XelloTargets.cmake):

1. **Missing `CLANG_MODULE_CACHE_PATH` in `CMakePresets.json` (`HIGH ROI — Do Now`, `U-06`):**
   - [CMakePresets.json:15-17](file:///Users/patricedery/Coding%20projects/x-metal/CMakePresets.json#L15-L17) sets `CCACHE_DIR` in `macos-arm64-base.environment`, but omits `CLANG_MODULE_CACHE_PATH`.
   - Adding `"CLANG_MODULE_CACHE_PATH": "/tmp/clang-module-cache"` to `macos-arm64-base.environment` lets plain `cmake --preset macos-arm64-debug` and `cmake --build --preset macos-arm64-debug` succeed inside the terminal sandbox with zero extra env prefix!
2. **Zero Sanitizer Presets (`ASan`/`UBSan` & `TSan`) (`MEDIUM ROI — Next Sprint`, `U-07`):**
   - Grep across `CMakeLists.txt` and `cmake/*.cmake` confirmed **`0` sanitizer or coverage hooks**.
   - Xello runs 6 guest PPC threads + PM4 GPU command processor + AUHAL RT audio thread + Efficiency-core AOT & `MTL4Compiler` queues + 128 B LL/SC reservations + `ObjectTable` + `DirtyTracker` `STRB`/`SWPALB` atomics. Catching data races, use-after-frees, or UB during Sprints #2–#5 (`CPU-OPT-1..14`, `D3D9-GAP-01..14`, `P1-5` DPC/APC) without `TSan`/`ASan`/`UBSan` is flying blind!
   - **Concrete Specification (`cmake/XelloTargets.cmake` + `CMakePresets.json`):**
     - Add CMake cache options `XELLO_SANITIZER` (`OFF|asan_ubsan|tsan`) and `XELLO_ENABLE_COVERAGE` (`OFF|ON`), applied inside `xello_add_library()` and `xello_add_executable()` (strictly scoped to `xello-*` targets, NEVER leaking onto `third_party/` unless ABI-required; note `TSan` requires `-fsanitize=thread` on `xello-*` targets and linking).
     - Add 3 new presets to `CMakePresets.json`:
       - **`macos-arm64-asan-ubsan`:** `-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -DXELLO_DEBUG=1` (note: document `ASAN_OPTIONS=detect_leaks=0:abort_on_error=1` and note `Memory` 4 GiB VA tests may need `ASAN_OPTIONS=protect_shadow_gap=0` or excluding `MAP_JIT`/`4 GiB` shadow collisions via Catch2 tag `[!asan_incompatible]` if needed).
       - **`macos-arm64-tsan`:** `-O1 -g -fno-omit-frame-pointer -fsanitize=thread -DXELLO_DEBUG=1` (specifically targeting `[dirty]`, `[kernel]`, `[apu]`, `[pm4]`, `[aot]`, `[hid]` multi-threaded suites!).
       - **`macos-arm64-coverage`:** `-O1 -g -fprofile-instr-generate -fcoverage-mapping -DXELLO_DEBUG=1` (paired with `./scripts/coverage.sh`).
3. **Reusable `./scripts/coverage.sh` Wrapper (`MEDIUM ROI`, `U-07`):**
   - Replaces ad-hoc 10-line `LLVM_PROFILE_FILE` / `xcrun llvm-profdata` / `xcrun llvm-cov` shell one-liners used repeatedly in Phases 1–9 & Sprint #1.
   - **CLI Specification:**
     ```bash
     ./scripts/coverage.sh [--preset macos-arm64-coverage] [--filter "[cpu][a64]"] [--min-line-pct 85] <src/path1> [src/path2 ...]
     ```
     - Configures/builds `macos-arm64-coverage` if needed, runs `xello-tests` with `LLVM_PROFILE_FILE=/tmp/xello_cov_$$_%p.profraw`, merges via `xcrun llvm-profdata merge -sparse`, runs `xcrun llvm-cov report` scoped to the given `src/` paths, prints line/region/function summary, optionally fails if line coverage `< --min-line-pct`, and cleans `/tmp/xello_cov_$$_*` via `trap EXIT`.

---

## Dimension 3: Verification, Documentation Hygiene, Test Stability & Playtest Tooling

### 3.1 Live Hygiene Defects Caught During Audit (`HIGH ROI — Do Now`, `U-03`)

Three real tracked-repo hygiene bugs were discovered live and MUST be fixed alongside landing `check_hygiene.sh`:

1. **Corrupted Control-Byte Rename Artifacts (`\x01PROTECT_AGXELLO_*\x02`) in 3 Tracked Files:**
   - [include/xello/gpu/ucode/msl4_emitter.h:403](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/gpu/ucode/msl4_emitter.h#L403): `// satisfying Apple Silicon \x01PROTECT_AGXELLO_U\x02G18G ...` → fix to `AGX G18G`.
   - [tests/unit/gpu/ucode/ucode_test.cc:2810](file:///Users/patricedery/Coding%20projects/x-metal/tests/unit/gpu/ucode/ucode_test.cc#L2810): `// ... (Apple M6 \x01PROTECT_AGXELLO_U\x02G18G` → fix to `AGX G18G`.
   - [docs/research/README.md:53](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/README.md#L53): `Apple M6 (\`\x01PROTECT_AGXELLO_U\x02G18G\`)` AND broken heading anchor `#2-verified-live-apple-m6--macos-2721--metal-41-\x01PROTECT_AGXELLO_L\x02g18g-engineering-field-notes` → fix to `AGX G18G` and `#2-verified-live-apple-m6--macos-2721--metal-41-agx-g18g-engineering-field-notes`.
2. **`config/default.config.toml` vs. Live Registered CVar Drift (15 Orphaned Keys + 20 Undocumented CVars):**
   - Cross-checking [config/default.config.toml](file:///Users/patricedery/Coding%20projects/x-metal/config/default.config.toml) (`29` keys) against every `CVarRegistry::Register<...>()` call in `src/` (`34` keys) revealed massive naming divergence:
     - **15 keys in `default.config.toml` are NOT registered in `src/`:** `apu.backend`, `cpu.clock_scale`, `cpu.jit_code_cache_mb`, `cpu.tier2_aot` *(live CVar is `cpu.aot_enabled`!)*, `gpu.backend`, `gpu.edr_enabled` *(live: `gpu.hdr_edr`!)*, `gpu.max_fps` *(live: `gpu.target_fps`!)*, `gpu.metalfx_mode` *(live: `gpu.upscaler`!)*, `gpu.resolution_scale`, `gpu.shader_cache` *(live: `gpu.shader_cache_enabled`!)*, `gpu.vsync`, `memory.clear_memory_page_state` *(live: `gpu.clear_memory_page_state`!)*, `telemetry.capture_frame` *(live: `gpu.capture_frame`!)*, `telemetry.hud_enabled`, `vfs.mount_cache`.
     - **20 live CVars registered in `src/` are missing from `default.config.toml`:** `cpu.aot_cache_dir`, `cpu.aot_enabled`, `cpu.aot_hot_threshold`, `gpu.capture_frame`, `gpu.capture_output`, `gpu.clear_memory_page_state`, `gpu.frame_interpolation`, `gpu.hdr_edr`, `gpu.shader_cache_dir`, `gpu.shader_cache_enabled`, `gpu.target_fps`, `gpu.upscaler`, `hid.impulse_triggers`, `hid.keyboard_enabled`, `hid.left_deadzone`, `hid.nintendo_positional_layout`, `hid.right_deadzone`, `hid.trigger_threshold`, `xam.license_mask`, `xex.retail_key`.
   - **Impact:** A user editing `config/default.config.toml` (e.g., setting `cpu.tier2_aot = false` or `gpu.shader_cache = false` or `gpu.max_fps = 60`) will experience silent no-ops! Reconcile `config/default.config.toml` 1:1 with live `CVarRegistry` registrations and enforce parity in `check_hygiene.sh`.
3. **`scripts/package_dmg.sh` Bundle Hygiene Extension Gap:**
   - [scripts/package_dmg.sh:175-186](file:///Users/patricedery/Coding%20projects/x-metal/scripts/package_dmg.sh#L175-L186) scans for `*.iso`, `*.xex`, `*.lex`, `*.xzp`, `*.xtt`, `*.zar`, `FFFE07DF*`, `games`, `SystemUpdate`, `.local-baselines`, but **omits `*.god`, `*.svod`, `*.gputrace`, `*.xlaot`, and `*.mtl4archive`**. Add all five to `scan_bundle_hygiene()`.

---

### 3.2 Root-Cause Analysis: `shader_archive_test.mm:643` SIGSEGV & `ctest` / `XelloAppTests` Flakiness (`HIGH ROI — Do Now`, `U-04`)

#### A. `tests/unit/gpu/metal4/shader_archive_test.mm:643` SIGSEGV + Silent Sandbox GPU Skips
1. **Exact Crash Mechanism:**
   - At [shader_archive_test.mm:628-643](file:///Users/patricedery/Coding%20projects/x-metal/tests/unit/gpu/metal4/shader_archive_test.mm#L628-L643) (Step C2), the test writes `4,096` bytes of repeating `0xDE 0xAD 0xBE 0xEF` to `expected_archive_path` and calls `recover_bin_cache.OpenTitleArchive(...)` → `LoadLookupArchiveFromDisk(...)`.
   - Inside [pipeline_cache.mm:694-722](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/pipeline_cache.mm#L694-L722), `InspectShaderArchiveFile()` explicitly checks for `is_mtl_prefix` (`"MTL"`) or `is_known_binary_magic` (`0xCBFEBABE` / `0xCAFEBABE` / `0xCFFAEDFE`), returns `kValidCandidate` on line 703 if matched, **AND THEN FALLS THROUGH TO `out.status = kValidCandidate` ON LINE 721 FOR ANY NON-ASCII ARBITRARY BINARY GARBAGE!**
   - `LoadLookupArchiveFromDisk()` ([pipeline_cache.mm:357](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/pipeline_cache.mm#L357)) therefore feeds `4,096` bytes of `0xDEADBEEF` straight into macOS 27.2.1's `[device newArchiveWithURL:url error:&arch_err]`, where Apple's `AGXMetalG18G` / `Metal.framework` binary archive parser can SIGSEGV on unvalidated header offsets instead of returning `nil` + `NSError`!
   - **Concrete Fix:**
     - Tighten `InspectShaderArchiveFile()` (`pipeline_cache.mm:694-722`) to **whitelist** genuine `MTL4Archive` binary magic bytes (verify the exact first 4–8 bytes produced by `MTL4PipelineDataSetSerializer::serializeAsArchiveAndFlushToURL:` on live M6, e.g., `MTLB` / `MTLA` / Mach-O / Fat binary) and return **`ShaderArchiveFileStatus::kInvalidHeader`** for unrecognized binary headers like `0xDEADBEEF` **before** calling `newArchiveWithURL:`.
     - Update Step C2 in `shader_archive_test.mm:628-658` to assert `InspectShaderArchiveFile` rejects arbitrary `0xDEADBEEF` pre-flight (zero calls into `Metal.framework` with raw garbage!), AND test truncated/corrupted body recovery using a valid header prefix copied from Step A's real archive (with `MTL_SHADER_VALIDATION=1` guard matching `MetalFXTests.swift:383`).
2. **Silent Sandbox GPU Test Blind Spot:**
   - Running `./build/macos-arm64-debug/bin/xello-tests "[shader_archive]"` inside the terminal sandbox exited `0` while printing **`SKIPPED: Metal GPU device unavailable in sandboxed environment`** (`shader_archive_test.mm:451`).
   - All `7` Metal 4 `.mm` unit test files in `tests/unit/gpu/metal4/` share this pattern — meaning sandboxed `ctest` silently skips 100% of C++ live Metal 4 tests!
   - **Concrete Fix:** Document and wire `XELLO_REQUIRE_GPU=1 ./build/macos-arm64-debug/bin/xello-tests "[gpu][metal4]"` as an explicit host-side step in `verify_milestone.sh --host-gpu` and `AGENTS.md` DoD whenever `src/gpu/metal4/` or `shaders/` changes.

#### B. `ctest` & `XelloAppTests` Timing / Throughput KPI Flakiness
Audit found **`17` wall-clock/throughput assertions** embedded directly inside default unit tests, plus 1 fragile MetalFX integration test:

| File & Line | Assertion | Why It Flakes | Concrete Fix |
| :--- | :--- | :--- | :--- |
| [dirty_tracker_test.cc:150-206](file:///Users/patricedery/Coding%20projects/x-metal/tests/unit/memory/dirty_tracker_test.cc#L150-L206) | `CHECK(gb_per_sec > 8.0); CHECK(us_per_page < 0.5);` (`#if !defined(XELLO_DEBUG)`) | Fails on `-O0` builds missing `-DXELLO_DEBUG=1` **AND** flakes in `macos-arm64-profile` whenever concurrent CPU load (parallel `ctest -j` or swarm compilation) contends with the single benchmark thread! | Split into two Catch2 test cases: deterministic RFC 3720 functional correctness (`[memory][dirty][crc32]`) + tagged **`[perf][kpi][.kpi]`** (hidden by default in `ctest`, explicitly run solo in `Profile` via `xello-tests "[kpi]"`) and guard with `#if defined(__OPTIMIZE__) && !defined(XELLO_DEBUG)`. |
| [MetalFXTests.swift:296-312](file:///Users/patricedery/Coding%20projects/x-metal/tests/integration/MetalFXTests.swift#L296-L312) | `XCTAssertLessThan(medianMs, 1.2)` | Only 1 warmup commit (4 encodes) then 14 **single-encode** commits with synchronous CPU wait bubbles (allowing M6 `AGX G18G` to drop into idle DVFS clocks, directly contradicting [metalfx_presenter.mm:1728-1750](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metalfx_presenter.mm#L1728-L1750) Field Note #6!). Also checks only `MTL_SHADER_VALIDATION`, omitting `MTL_DEBUG_LAYER` & `METAL_CAPTURE_ENABLED`. | Match `metalfx_presenter.mm`'s M6 DVFS batching (≥4 warmup commits × 8 encodes, then timed 4× batched encodes per `MTL4CommandBuffer` divided by 4), guard on all three Metal instrumentation env vars, and enforce running `test_macos` solo in `AGENTS.md`. |
| [metal4_core_test.mm:858](file:///Users/patricedery/Coding%20projects/x-metal/tests/unit/gpu/metal4/metal4_core_test.mm#L858), [playtest_harness_test.cc:1123](file:///Users/patricedery/Coding%20projects/x-metal/tests/unit/runtime/playtest_harness_test.cc#L1123), [hid_test.cc:487](file:///Users/patricedery/Coding%20projects/x-metal/tests/unit/hid/hid_test.cc#L487), [subsystem_interfaces_test.cc:254](file:///Users/patricedery/Coding%20projects/x-metal/tests/unit/runtime/subsystem_interfaces_test.cc#L254) | `median_cold_pso_ms < 8.0`, `avg_fps > 50.0`, `max_poll_ms < 4.0`, `stop_ms < 200` | Tight wall-clock bounds inside default functional `ctest` fail under background compilation or `ASan`/`TSan` instrumentation! | Tag strict perf KPIs with `[kpi]` (and relax or skip under `#if defined(XELLO_SANITIZER)` / `XELLO_SKIP_TIMING_KPIS=1`), keeping functional correctness 100% deterministic under `ctest` and `ASan`/`TSan`. |

---

### 3.3 Concrete Specifications for 4 High-ROI New Automation Scripts

#### 1. `./scripts/check_hygiene.sh` (`HIGH ROI — Do Now`, `U-03`)
A **~1-second, 100% offline, sandbox-safe** deterministic gate enforcing every Xello architectural, legal, and documentation invariant automatically (exit `0` only if all 11 checks pass):

| Check # | Gate | Exact Verification Logic |
| :---: | :--- | :--- |
| **1** | **`AGENTS.md` Prompt Budget** | Assert `wc -c < AGENTS.md <= 20480` (prevents silent `<user_rules>` truncation!). |
| **2** | **Zero Rename / Control-Byte Artifacts** | Fail on any `\x01`–`\x08` control byte, `PROTECT_AGXELLO`, or stray `xmetal`/`XMetal`/`com.xmetal` outside workspace paths across `include/`, `src/`, `app/`, `shaders/`, `scripts/`, `tests/`, `docs/`. |
| **3** | **Zero Deprecated macOS 27 APIs & `swift-mlx`** | Scan `include/`, `src/`, `app/`, `shaders/` (stripping `//` & `/* */` comments to avoid doc-comment false positives like `mesh_pipeline.mm:844`) for `MTLStorageModeManaged`, `didModifyRange`, `synchronizeResource`, `Depth24Unorm_Stencil8`, `MTLGPUFamilyMac2`, `MTLStoreActionOptions`, `drawPatches`, `GCSupportsGameMode`, `NSSupportsAutomaticGraphicsSwitching`, `disable-library-validation`, `allow-unsigned-executable-memory`, `import MLX`. |
| **4** | **Zero Hardcoded `games/` or `SystemUpdate/` Paths** | Scan `include/`, `src/`, `app/`, `shaders/`, `tests/unit/`, `tests/integration/`, `tests/ui/` for hardcoded references to `/Users/` or literal `games/`/`SystemUpdate/` asset filenames (exempting CLI usage strings). |
| **5** | **100% SPDX `BSD-3-Clause` Headers** | Verify every `.h/.hpp/.c/.cc/.cpp/.mm/.swift/.metal/.sh/.cmake` and `CMakeLists.txt` under `include/`, `src/`, `app/`, `shaders/`, `scripts/`, `cmake/`, `tests/unit/`, `tests/integration/` contains `SPDX-License-Identifier: BSD-3-Clause` in its first 15 lines. |
| **6** | **LGPL-2.1 Boundary in `libxello_core.a`** | When `build/macos-arm64-*/lib/libxello_core.a` exists, run `nm -gU` and assert **`0`** defined symbols matching `_mspack_`, `_avcodec_`, `_avutil_`, `_av_frame_`. |
| **7** | **Plist & Entitlements Contract** | Run `plutil -lint` on `app/Info.plist`, `app/Xello.entitlements`, `packaging/ExportOptions.developer-id.plist`; assert `Info.plist` has `CFBundleIdentifier == com.xello.emulator`, `LSMinimumSystemVersion == 27.0`, `LSSupportsGameMode == true`; assert `Xello.entitlements` has **exclusively** `com.apple.security.cs.allow-jit == true` (count of keys == 1); assert `ExportOptions` has `method == developer-id`. |
| **8** | **TOML Manifests & `default.config.toml` CVar Parity** | Parse all `config/*.toml`, `profiles/*.toml`, `patches/*.toml`, `tests/playtest/**/*.toml` via Python `tomllib`; assert every key in `config/default.config.toml` exists in a `Register<...>()` call in `src/` (preventing silent config no-ops!). |
| **9** | **Markdown `file://`, Relative Links & Heading Anchors** | Validate every `[text](file://...)` and relative path link + `#heading-anchor` across `AGENTS.md`, `IMPLEMENTATION_PLAN.md`, `docs/**/*.md`, `tests/**/*.md`, `packaging/**/*.md` (would have caught `docs/research/README.md:53` immediately!). |
| **10** | **`xcfilelist` Freshness (`--check`)** | Verify `build/xello_core_inputs.xcfilelist` matches live `cmake/`, `include/`, `src/` (if `build/` exists). |
| **11** | **Git Read-Only Corpus & Clean-Tree Hygiene** | Assert `games/`, `SystemUpdate/`, and `.local-baselines/` are ignored by `git check-ignore` and have **0** staged/tracked files in `git ls-files`. |

#### 2. `./scripts/diff_playtest.py` (`HIGH ROI — Do Now`, `U-05`)
Directly addresses Sprint #2–#5 retail bring-up by comparing a baseline vs. candidate `xello-cli --stage=playtest` sweep (supporting both single-title `playtest_report.json` from [playtest_harness.cc:3456-3605](file:///Users/patricedery/Coding%20projects/x-metal/src/runtime/playtest_harness.cc#L3456-L3605) and multi-title `playtest_summary.json` from [playtest_runner.cc:337-360](file:///Users/patricedery/Coding%20projects/x-metal/src/cli/playtest_runner.cc#L337-L360), automatically resolving each title's `report_json` path!):

- **CLI Interface:**
  ```bash
  ./scripts/diff_playtest.py <baseline.json|dir> <candidate.json|dir> \
    [--markdown] [--fail-on-regression] [--min-ssim-delta -0.02] [--max-rss-pct 15]
  ```
- **Per-Title Delta Columns Extracted from Exact Verified JSON Fields:**
  - Identity: `title_id`, title stem, `passed` (`PASS→PASS`, `FAIL→PASS`, `PASS→FAIL`)
  - Bring-Up Progress: `boot.swaps`, `gpu.draws_executed`, `gpu.tier_a_passes` / `gpu.tier_b_passes`, `boot.compiled_functions` (JIT funcs), `boot.hle_calls_total`, `boot.unimplemented_ordinals_unique`, `boot.stop_reason` (showing exact transition, e.g., `guest_fault(0x14) → completed`)
  - Visual Accuracy: worst/mean frame `metrics.ref_structural_ssim`, `metrics.ref_color_hist_distance`, `metrics.tile_seam_score`, `metrics.non_black_ratio` (highlighting first non-black retail pixels!)
  - Performance & Stability: `perf.avg_fps`, `perf.p99_ms`, `perf.hitches_gt_100ms`, `perf.peak_rss_mib`, `audio.underruns`, `error_count` / `warning_count`
- **Regression Exit Semantics (`--fail-on-regression`):** Exits `1` if any title flips `PASS→FAIL`, increases `error_count` or `unimplemented_ordinals_unique`, drops `boot.swaps` or `gpu.draws_executed` to `0` from `>0`, regresses `ref_structural_ssim` below `--min-ssim-delta`, or spikes `peak_rss_mib` above `--max-rss-pct`. Prints a copy-pasteable GitHub Markdown table with `--markdown` for Sprint reports and `REFERENCE_HANDBOOK.md §4.1` updates.

#### 3. `./scripts/coverage.sh` (`MEDIUM ROI — Next Sprint`, `U-07`)
- Wraps `macos-arm64-coverage` + `xello-tests` + `xcrun llvm-profdata merge` + `xcrun llvm-cov report` for any Catch2 filter and `src/` subset, enforcing optional `--min-line-pct` and auto-cleaning `/tmp` `.profraw`/`.profdata` files.

#### 4. `./scripts/verify_milestone.sh` (`MEDIUM ROI — Next Sprint`, `U-08`)
Single repeatable Definition-of-Done runner replacing 8 manual commands at every task/sprint boundary:
- **`--quick`** (per-task, ~30–60s, sandbox-safe): `check_hygiene.sh` → `cmake --build --preset macos-arm64-debug` → `ctest --preset macos-arm64-debug` (excluding `[kpi]`) → `lint.sh --changed`.
- **`--milestone`** (phase/sprint gate): `check_hygiene.sh` → `Debug` + `Profile` build → full `ctest` → full parallel `lint.sh` → `tests/ui/run_cua_qa.sh --dry-run` → `scripts/package_dmg.sh --dry-run` → read-only `xello-cli --games-dir ./games --stage=playtest --smoke` (when `games/` exists) + optional `diff_playtest.py` against `.local-baselines/prev_milestone.json`.
- **`--host-gpu`** (run standalone outside sandbox when GPU/Metal code changed): `XELLO_REQUIRE_GPU=1 ./build/macos-arm64-debug/bin/xello-tests "[gpu][metal4]"` + `Profile` solo `[kpi]` suite.

---

## Detailed Execution Sequence (Recommended Rollout)

1. **Immediate Pre-Sprint #2 Tooling PR (1 small focused wave — `U-01` through `U-06`):**
   - Fix the 3 live hygiene defects (`PROTECT_AGXELLO` control bytes, `default.config.toml` CVar parity, `package_dmg.sh` `*.god`/`*.svod`).
   - Land `./scripts/check_hygiene.sh` and `./scripts/diff_playtest.py`.
   - Rewrite `AGENTS.md` to **≤ 19.5 KiB** with all Sprint #1 / M6 / Playtest / Swarm / Copyleft / Dossier #5–#8 upgrades (verified `< 20,480 B` by `check_hygiene.sh`).
   - Fix `pipeline_cache.mm` archive magic whitelist + `shader_archive_test.mm:643` + `[kpi]` Catch2 tag separation + `MetalFXTests.swift` M6 DVFS batching.
   - Upgrade `scripts/lint.sh` (parallel `-P 8`, `--changed`, `--warnings-as-errors='*'` on `src/**/*.cc`), add `.swift-format`, add `CLANG_MODULE_CACHE_PATH` to `CMakePresets.json`, and fix `build_core_for_xcode.sh` / `project.yml` `.dylib` config-contamination.
2. **Early Sprint #2–#3 Follow-Up (`U-07` through `U-09`):**
   - Clear the 119 `src/**/*.mm` `clang-tidy` warnings (`U-09`, starting with the 3 `bugprone-exception-escape` findings in `edram_rov.mm`) and flip `src/**/*.mm` to `--warnings-as-errors='*'` in `lint.sh`.
   - Land `macos-arm64-asan-ubsan`, `macos-arm64-tsan`, `macos-arm64-coverage` presets + `./scripts/coverage.sh` + `./scripts/verify_milestone.sh`.
3. **Opportunistic Cleanup (`U-10`–`U-11`):**
   - Switch `build_core_for_xcode.sh` to direct `libtool -static` (`0.32s`) with archive-manifest tracking, and format `shaders/**/*.{metal,h}` once so `lint.sh` covers MSL files cleanly.
