# Xello

**Xello** (`com.xello.emulator`) is a clean-room, ground-up Xbox 360 emulator engineered natively for Apple Silicon, **macOS 27**, and **Metal 4.1**. Rather than adapting legacy x86-64, discrete-GPU, or MoltenVK/SPIR-V/DXIL translation layers, Xello is built from day one around Apple Silicon's 16 KiB Unified Memory Architecture (UMA), Tile-Based Deferred Rendering (TBDR), ARM64 NEON (`FEAT_LSE`, `FEAT_AFP`, `FEAT_CSSC`, `FEAT_RPRES`), and pure `MTL4*` GPU execution.

## Target Hardware & OS Floor

| Requirement | Minimum Baseline |
| :--- | :--- |
| **Operating System** | **macOS 27.0+** (`arm64`) |
| **GPU Family** | **`MTLGPUFamilyApple9`+ (Apple M3 / M4 / M5 / M6)** and **`MTLGPUFamilyMetal4`** |
| **Shader Language** | Metal 4.1 (`MTLLanguageVersion4_1`) |
| **Toolchain** | Xcode 27.2+ (Apple Clang 21, C++23, Swift 6.4.2), CMake 4.5+, Ninja, XcodeGen |

At startup, Xello asserts `supportsFamily(.apple9) && supportsFamily(.metal4)`—guaranteeing Dynamic Caching, hardware Mesh Shaders, and native Metal 4.1—while dynamically probing Apple M4–M6 `FEAT_RPRES` (12-bit hardware `FRECPE`/`FRSQRTE` matching Xenon VMX128), `FEAT_AFP`/`FEAT_CSSC`, M5/M6 (`Apple10`/`Apple11`) `MTLTensor` capabilities, and multi-tier core topology (`hw.nperflevels`, e.g. Apple M6 `2S+4P+6E`) at runtime.

---

## Live Retail Xbox 360 Rendering on Apple Silicon & Metal 4.1

Unmodified retail Xbox 360 titles running live on **Apple M6 (`macOS 27.2.1`, pure `MTL4*` Metal 4.1)** with zero proprietary firmware dumps—**8 lossless 1280×720 captures across 6 retail discs** via `xello-cli --stage=playtest`:

| ![Forza Motorsport 4 Disc 2 Ferrari 458 Italia](docs/assets/screenshots/forza4-disc2-ferrari.png) | ![Diablo III: Reaper of Souls Logo](docs/assets/screenshots/diablo3-reaper-of-souls-logo.png) |
| :---: | :---: |
| ***Forza Motorsport 4 (Disc 2)* (`4D530910`)** — FM4 emblem, Ferrari 458 Italia road artwork & Disc 1 prompt (`~30.6 FPS`) | ***Diablo III: Reaper of Souls – UEE* (`394F07D4`)** — Radiant volumetric title crest & light shafts |
| ![Resident Evil 5 Capcom Logo](docs/assets/screenshots/resident-evil5-capcom-logo.png) | ![Midnight Club: Los Angeles Rockstar Screen](docs/assets/screenshots/midnight-club-la-rockstar.png) |
| ***Resident Evil 5* (`434307D4`)** — Full-size 1280×720 `CAPCOM®` splash (`4,525` GPU draws, warm `MTL4Archive`) | ***Midnight Club: Los Angeles – Complete Edition* (`545407F8`)** — Rockstar Games / Rockstar San Diego & Social Club screen (`254,124` draws) |
| ![Diablo III: Reaper of Souls Autosave Screen](docs/assets/screenshots/diablo3-autosave-screen.png) | ![Resident Evil: Revelations 2 Capcom Logo](docs/assets/screenshots/re-revelations2-capcom-logo.png) |
| ***Diablo III: Reaper of Souls – UEE* (`394F07D4`)** — Live in-engine `AUTOSAVE` notice & animated soulstone indicator | ***Resident Evil: Revelations 2* (`5841144C`)** — `CAPCOM®` splash after zero-copy 1.8 GB PIRS STFS in-place relaunch |
| ![Resident Evil: Revelations 2 Simplygon Splash](docs/assets/screenshots/re-revelations2-simplygon.png) | ![Forza Motorsport 4 Disc 1 Legal Disclaimer](docs/assets/screenshots/forza4-disc1-disclaimer.png) |
| ***Resident Evil: Revelations 2* (`5841144C`)** — `SIMPLYGON™` middleware splash (`Tier-A` TBDR + PWL gamma) | ***Forza Motorsport 4 (Disc 1)* (`4D530910`)** — 1280×720 Turn 10 / TopGear legal disclaimer screen (`~25 FPS`) |

---

## Current Project Status (Sprint #4 Complete)

Phases 0–9 (`f8f9134..6366630`) and Post-Phase-9 Sprints #1 (`c909ba9`), #2 (`def42ad`), #3 (`1230ff6`), and #4 are complete and verified live on Apple M6 (`macOS 27.2.1`, `Xcode 27.2`):

| Verification / Telemetry Pillar | Verified Result (Sprint #4 Complete) |
| :--- | :--- |
| **Core Unit & Sanitizer Suites** | **`484 / 484`** Debug CTests (`100%`) and **`484 / 484`** ASan + UBSan CTests (`0` errors, `0` warnings across Debug/Profile/Release/ASan) |
| **Live Metal 4.1 C++ GPU Suites** | **`153 / 153`** live host M6 `[gpu][metal4]` test cases (**`524,183` assertions**, `0` Metal validation errors) |
| **macOS App & Bridge XCTests** | **`54 / 54`** `XelloAppTests` passing (`Swift 6.4.2` ↔ `C++23` `XelloBridge`, `MTL4*`, `MTL4FX*`, eDRAM goldens) |
| **Retail Compatibility & Kernel HLE** | **`6 / 8` retail discs visually rendering 1280×720 retail graphics** · **`8 / 8` discs running with `0` guest faults & `0` unimplemented ordinals** (incl. *Gears of War 2* running 26s fault-free; zero copyrighted firmware required) |
| **Apple M6 CPU & `.xlaot` Benchmarks** (`Profile` `-O2`) | **`13.6–16.4 Mops/s`** 6-thread BE `FEAT_LSE` atomics (**`6.0×+`** lock-free speedup) · **`269.0 Mverts/s`** NEON VMX128 skinning (loop-hoisted `FPCR` + `FEAT_RPRES=1`) · **`3,538 Kblocks/s`** SHA-256 · **`0.08 ms`** warm Tier-2 `.xlaot` load (**`0` gameplay W^X toggles**) |

---

## Architecture Highlights

- **CPU (`xello-cpu-hir`, `ppc`, `a64`, `aot`):** Hybrid Tier-1 SSA HIR → ARM64 Dynamic JIT (`≤ 128 MiB` `MAP_JIT`) paired with a Tier-2 Efficiency-core background AOT cache (`.xlaot`), full NEON VMX128 lowering (loop-aware `FEAT_AFP` `VSCR.NJ=1` FTZ + 12-bit `FEAT_RPRES` `FRECPE`/`FRSQRTE` with `FPCR.AH=1`), `MSR[SF]=0` 32-bit `CR0`/`XER.OV`/`XER.CA` semantics, single-instruction `UBFM`/`BFM` rotate-masks, `TBZ`/`TBNZ` CR folding, relaxed ARM64 memory ordering, and hardened 128-byte LL/SC reservation granules + inline big-endian `FEAT_LSE` (`CASAL`/`LDSETAL`/`LDCLRAL`/`LDEORAL`).
- **Memory (`xello-memory`):** Permanently-RW 16 KiB-aligned 512 MiB `physicalRAMBackingRW` wrapped in a single zero-copy `MTLBuffer` (`newBufferWithBytesNoCopy:`, `MTLStorageModeShared`), `mach_vm_remap` physical mirrors (`0xA0000000` / `0xC0000000`), branchless `+0x1000` handling for `0xE0000000`, deterministic $O(1)$ TLSF `GuestAllocator`, and a 128 KiB byte-per-4-KiB dirty table paired with `FEAT_CRC32` sub-page hashing (zero `mprotect` `SIGSEGV` writewatch storms).
- **GPU (`xello-gpu-common`, `ucode`, `metal4`):** Direct Xenos R500 UCODE → SSA IR → MSL 4.1 (`MTLLanguageVersion4_1`, `TowardZero`, `MTLMathModeSafe`) via async `MTL4Compiler` + persistent per-TitleID `MTL4Archive`, pure `MTL4*` queues/allocators/argument tables/texture view pools, zero-allocation PM4 indirect-buffer replay, Two-Tier 10 MiB eDRAM (**Tier-A Native TBDR** + automatic per-pass **Tier-B Bit-Exact ROV** escalation), Object+Mesh shaders (`MTL4MeshRenderPipelineDescriptor`) for `kRectangleList`/`kQuadList`/point-sprites/tessellation, hardware `visibilityResultBuffer` occlusion queries, `MTL4FX*` upscaling, and 120 Hz ProMotion VRR + EDR presentation.
- **Kernel, VFS, Audio, Input & App (`xello-kernel`, `vfs`, `apu`, `hid`, `XelloApp`):** Clean-room `xboxkrnl.exe`/`xam.xex`/`xbdm.xex` HLE (`r13` KPCR, 1,024 TLS slots, VBlank graphics notifications, `KDPC`/APC gating, `.pdata` SEH `RtlUnwind`, zero-copy PIRS STFS in-place title relaunch), modular VFS (XGD3/XGD2/XISO, `.zar`, STFS, GOD/SVOD), 100% C++23 CoreAudio AUHAL + `AudioWorkIntervalCreate` + `os_workgroup_t` + `vDSP` + 320-context XMA/XMA2 audio, `GameController` + `GCDeviceHaptics` + `GCControllerHomeButtonSettingsManager` (`LSSupportsGameMode = YES`), and a native Swift 6.4.2 macOS 27 Liquid Glass app (unmounting all glass during active gameplay for 0% GPU overhead).

---

## Build & Verification Quickstart

### 1. Clone with Submodules

```bash
git clone --recursive https://github.com/PowerBeef/xello.git
cd xello
```

### 2. Build & Test the C++23 Core (`CMakePresets.json`)

```bash
# Debug build & unit tests (CLANG_MODULE_CACHE_PATH is embedded in CMakePresets.json)
cmake --preset macos-arm64-debug && cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --output-on-failure

# AddressSanitizer + UndefinedBehaviorSanitizer build & suite
cmake --preset macos-arm64-asan && cmake --build --preset macos-arm64-asan
ctest --preset macos-arm64-asan --output-on-failure

# Live host Apple Silicon Metal 4.1 C++ GPU unit tests
XELLO_REQUIRE_GPU=1 ./build/macos-arm64-debug/bin/xello-tests "[gpu][metal4]"
```

Available CMake presets: `macos-arm64-debug` (`-O0 -g`), `macos-arm64-profile` (`-O2 -g -fno-omit-frame-pointer` for Instruments / `xcprof` / `memgraph`), `macos-arm64-release` (`-O3 -g -flto=thin`), `macos-arm64-asan`, `macos-arm64-tsan`, and `macos-arm64-coverage`.

### 3. Stage Core & Build the Native macOS 27 App (`XelloApp`)

```bash
./scripts/build_core_for_xcode.sh Debug   # Debug | Profile | Release -> build/xcode_staged/<CONFIG>/
xcodegen generate
xcodebuild -project Xello.xcodeproj -scheme XelloApp -configuration Debug build
```

### 4. Deterministic Playtest Harness, Hygiene & Lint Gates

```bash
# Fast (<2s) repository hygiene gate (11/11 architectural, SPDX, plist, CVar & link checks)
./scripts/check_hygiene.sh

# Parallel C++23 / Obj-C++23 / Metal 4.1 / Swift 6.4.2 format & static analysis gate
./scripts/lint.sh --include-mm --check-shaders

# Live Metal 4.1 retail playtest & deep-boot swap progression probe (read-only on ./games)
./build/macos-arm64-profile/bin/xello-cli \
  --stage=playtest \
  --title="./games/<TITLE_ISO_OR_DIR>" \
  --playtest-script=tests/playtest/templates/deep_boot_progression.playtest.toml \
  --playtest-out=.local-baselines/playtest/deep_probe
```

---

## Documentation

- [Engineering Reference & Retail Bring-Up Handbook](docs/REFERENCE_HANDBOOK.md) — Xenon/Xenos/Apple M6 quick reference, 20 live M6/Metal 4.1/Xenon/Xenos field notes, 11-emulator matrix, and `P0`/`P1`/`P2` + `D3D9-GAP` + `CPU-OPT` status
- [System Architecture Specification](docs/ARCHITECTURE.md) — Full subsystem architecture across CPU, UMA memory, Metal 4.1 GPU, APU, HID, VFS, kernel HLE, and `XelloBridge`
- [End-to-End Implementation Plan](IMPLEMENTATION_PLAN.md) — Phases 0–9 blueprint and Sprints #1–#6 retail bring-up & optimization roadmap
- [Product Specification](docs/PRODUCT.md) & [macOS 27 Liquid Glass Design System](docs/DESIGN.md) — `Operate` vs. `Experience` UI architecture and verified `MacOSX27.2.sdk` Liquid Glass contract
- [Deterministic Playtest & Visual/Perf Harness](tests/playtest/README.md) & [Real-Hardware Reference Specs](tests/playtest/reference_specs/README.md)
- [Clean-Room Research Corpus (8 Dossiers)](docs/research/README.md) — Deep-dive technical dossiers on Xenon, Xenos, Metal 4.1, PPC→ARM64, and D3D9→Metal 4.1
- [Agent Operational Handbook (`AGENTS.md`)](AGENTS.md) — Locked-in ADRs, non-negotiable guardrails, build/test commands, and `/swarm` protocol
- [Third-Party Licenses & LGPL-2.1 Compliance](packaging/THIRD_PARTY_LICENSES.md)

---

## Licensing

All clean-room Xello source code is licensed under the **BSD 3-Clause License** — see [LICENSE](LICENSE).

Permissive third-party dependencies (`xbyak_aarch64`, `tlsf`, `zarchive`, `zstd`, `spdlog`, `tomlplusplus`, and test-only `Catch2`) are pinned as Git submodules under `third_party/` and statically linked into `libxello_core.a`.

LGPL-2.1 dependencies (`libmspack` for XEX2 LZX decompression and a minimal XMA/XMA2-only `ffmpeg-xma` build for audio decoding) are dynamically linked and shipped strictly as embedded, Team-ID-signed `.dylib` binaries inside `Xello.app/Contents/Frameworks/` (documented in [packaging/THIRD_PARTY_LICENSES.md](packaging/THIRD_PARTY_LICENSES.md)) so binary distributions comply with LGPL-2.1 while preserving macOS Hardened Runtime Library Validation.
