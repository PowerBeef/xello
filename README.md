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
| ***Forza Motorsport 4 (Disc 2)* (`4D530910`)** — FM4 emblem, Ferrari 458 Italia artwork & true `RGB(0,0,0)` PWL→sRGB black floor (`~30 FPS`) | ***Diablo III: Reaper of Souls – UEE* (`394F07D4`)** — Radiant volumetric title crest & light shafts |
| ![Resident Evil 5 Capcom Logo](docs/assets/screenshots/resident-evil5-capcom-logo.png) | ![Midnight Club: Los Angeles Rockstar Bink Intro](docs/assets/screenshots/midnight-club-la-rockstar.png) |
| ***Resident Evil 5* (`434307D4`)** — Full-size 1280×720 `CAPCOM®` → `DOLBY DIGITAL` sequence (`4,525` draws, warm `MTL4Archive`) | ***Midnight Club: Los Angeles – Complete Edition* (`545407F8`)** — Live **Rockstar Games `R★` Bink FMV intro** (`489,165` GPU draws, 256 B linear Bink planes) |
| ![Diablo III: Reaper of Souls Autosave Screen](docs/assets/screenshots/diablo3-autosave-screen.png) | ![Resident Evil: Revelations 2 Capcom Logo](docs/assets/screenshots/re-revelations2-capcom-logo.png) |
| ***Diablo III: Reaper of Souls – UEE* (`394F07D4`)** — Live in-engine `AUTOSAVE` notice & animated soulstone indicator | ***Resident Evil: Revelations 2* (`5841144C`)** — Full-brightness sRGB `CAPCOM®` splash after zero-copy 1.8 GB PIRS STFS relaunch |
| ![Resident Evil: Revelations 2 Simplygon Splash](docs/assets/screenshots/re-revelations2-simplygon.png) | ![Forza Motorsport 4 Disc 1 Legal Disclaimer](docs/assets/screenshots/forza4-disc1-disclaimer.png) |
| ***Resident Evil: Revelations 2* (`5841144C`)** — `SIMPLYGON™` middleware splash (`Tier-A` TBDR + PWL→sRGB gamma) | ***Forza Motorsport 4 (Disc 1)* (`4D530910`)** — 1280×720 Turn 10 / TopGear legal disclaimer screen (`175` swaps, true PWL→sRGB) |

---

## Current Project Status (Sprint #6 Complete — Phase II Road to ≥ 80% Playable Underway)

Phases 0–9 (`f8f9134..6366630`) and Post-Phase-9 Sprints #1 (`c909ba9`), #2 (`def42ad`), #3 (`1230ff6`), #4 (`5b79c46`), #5 (`7c8b8d1` + `58270d3`), and #6 are complete and verified live on Apple M6 (`macOS 27.2.1`, `Xcode 27.2`) — resolving **100% of Xello's original research backlog** (`11/11 P0`, `14/14 D3D9-GAP`, `7/7 P1`, `14/14 CPU-OPT`, `6/6 P2`, `25/25` `5b79c46` audit fixes):

| Verification / Telemetry Pillar | Verified Result (Sprint #6 Complete) |
| :--- | :--- |
| **Core Unit & Sanitizer Suites** | **`535 / 535`** Debug, Profile & ASan + UBSan CTests (`0` errors, `0` warnings across Debug/Profile/Release/ASan; `11/11` hygiene; `0` lint violations) |
| **Live Metal 4.1 C++ GPU Suites** | **`73 / 73`** live host M6 `[gpu][metal4]` test cases (**`17,442` assertions**, `SSIM = 1.0 / 0.999909`, `0.440 ms` ROV, `0` Metal validation errors) |
| **Clean-Room Hardware Micro-ROMs** | **`7 / 7`** offline `--verify-golden` (`13.65 ms`) AND **`7 / 7`** live Metal 4.1 `--verify-golden --gpu=metal4` (`105.55 ms`, zero proprietary assets) |
| **macOS App, Bridge & System Link** | **`58 / 58`** `XelloAppTests` (`Swift 6.4.2` ↔ `C++23` `XelloBridge`, Game Inspector patch toggles, `MTL4*`, `MTL4FX*`, eDRAM goldens) · **`23 / 23`** live M6 `[bridge],[net]` (`Network.framework` Bonjour `_xello-syslink._udp` + 2-instance System Link `10.36.0.17 ↔ 10.36.0.34`, **`0` leaks across `176,137` malloc nodes**) |
| **Retail Compatibility & Kernel HLE** | **`6 / 8` retail discs visually rendering 1280×720 retail graphics** (incl. live *Midnight Club: LA* **Rockstar `R★` Bink FMV**, *Forza 4* pure `RGB(0,0,0)` floor, *RE:Rev2* sRGB `CAPCOM®`, *RE5* `DOLBY DIGITAL`) · *Halo 4* at `154–159` swaps · *Gears of War 2* **22× HLE surge** (`127.5M` calls / `12,310` functions / `14` threads / `3` draws) via lock-free `RtlEnterCriticalSection` + `@26` · **`8 / 8` discs `0` faults & `0` unimplemented ordinals** |
| **Apple M6 CPU, Sync & `.xlaot` Benchmarks** | **`268.90 Mverts/s`** NEON VMX128 skinning · **`3,983.50 Kblocks/s`** SHA-256 · **`18.40 Mops/s`** 6-thread BE `FEAT_LSE` + 128 B LL/SC · **`6.17M pairs/s`** lock-free guest-RAM `RtlEnterCriticalSection` (Debug) · **`0.08 ms`** warm Tier-2 `.xlaot` load (`0` gameplay W^X toggles, centralized `JitCodeWriter`) |

> **v1.0 Release Gate Policy:** Developer ID / Apple Notary preflight (`./scripts/package_dmg.sh --preflight-only`) is verified green, and the **v1.0 public release (`Xello.dmg`) is intentionally held until Xello reaches ≥ 80% playable commercial compatibility** across our multi-genre test library! Follow the **Phase II Sprints #7–#12** roadmap in [IMPLEMENTATION_PLAN.md §7](IMPLEMENTATION_PLAN.md#7-phase-ii-roadmap-road-to--80-playable-commercial-library-sprints-712--v10-public-release-gate).

---

## Architecture Highlights

- **CPU (`xello-cpu-hir`, `ppc`, `a64`, `aot`):** Complete `14/14` `CPU-OPT` hybrid Tier-1 SSA HIR → ARM64 Dynamic JIT (`≤ 128 MiB` `MAP_JIT` gated exclusively by centralized `JitCodeWriter` ready for `jit-write-allowlist`, `−704 B` frames, `0x7F` `VM_PROT_NONE` fastmem MMIO, near/far cold stubs) + Tier-2 E-core `.xlaot` AOT cache: Rosetta-1 register-resident BE `REV` elimination & loop hoisting, Xbox 360 ABI cross-call promotion (`r14..r31`/`vr14..vr31` + `d8..d15`), scalar `f32` `FCVT` fusion, `O(1)` PC-relative ARM64 `bctr` jump tables (`ADR+LDRSW+ADD+BR`), inline `CNTVCT_EL0` (`133/64`) `mftb` & NEON `vpkd3d128`/`vupkd3d128`/`vslo`/`vsro`/`cmpb`/`popcnt`, `FEAT_RPRES=1` 12-bit `FRECPE`/`FRSQRTE`, `O(1)` `HostToGuestThunk` dynamic `BLR` unwinding, and linearizable 128 B `lse_in_flight` LL/SC + `FEAT_LSE` atomics.
- **Memory (`xello-memory`):** Permanently-RW 16 KiB-aligned 512 MiB `physicalRAMBackingRW` wrapped in a single zero-copy `MTLBuffer` (`newBufferWithBytesNoCopy:`, `MTLStorageModeShared`), `mach_vm_remap` physical mirrors (`0xA0000000` / `0xC0000000`), branchless `+0x1000` handling for `0xE0000000`, `VM_PROT_NONE` `0x7F` MMIO guard with 8/16/32/64-bit fastmem recovery, deterministic $O(1)$ TLSF `GuestAllocator`, and a 128 KiB byte-per-4-KiB dirty table paired with `FEAT_CRC32` sub-page hashing (zero `mprotect` `SIGSEGV` writewatch storms).
- **GPU (`xello-gpu-common`, `ucode`, `metal4`):** Direct Xenos R500 UCODE → SSA IR → MSL 4.1 (`MTLLanguageVersion4_1`, `TowardZero`, `MTLMathModeSafe`) via async `MTL4Compiler` + persistent per-TitleID `MTL4Archive`, pure `MTL4*` queues/allocators/argument tables/texture view pools, zero-allocation warm draw/shader/PM4 indirect-buffer replay, Two-Tier 10 MiB eDRAM (**Tier-A Native TBDR** + automatic per-pass **Tier-B Bit-Exact ROV** escalation with occlusion-accurate `discard_fragment()`), Object+Mesh shaders (`MTL4MeshRenderPipelineDescriptor`), 256 B linear Bink FMV planes, Xenos 3-segment PWL→linear→sRGB/EDR presentation on double-buffered `present_snapshot_tex[2]`, `MTL4FX*` upscaling, and 120 Hz ProMotion VRR + EDR presentation.
- **Kernel, Networking, VFS, Audio, Input & App (`xello-kernel`, `net`, `vfs`, `apu`, `hid`, `XelloApp`):** Clean-room `xboxkrnl.exe`/`xam.xex`/`xbdm.xex` HLE (`r13` KPCR module TLS directory, 1,024 dynamic TLS slots, lock-free guest-RAM `RtlEnterCriticalSection`/`LeaveCriticalSection`, zero-mutex `KeEnterCriticalRegion`, VBlank graphics notifications, Special vs. Normal Kernel APC gating, async overlapped `NtReadFile`/`NtWriteFile` + `XIoCompletion`, deferred `XN_SYS_UI` + atomic `NtSignalAndWait`, `.pdata` SEH `RtlUnwind`, zero-copy PIRS STFS in-place title relaunch), 16th core target `xello-net` (`INetworkSystem` + `Network.framework` Bonjour `_xello-syslink._udp` System Link LAN + 42 `xam_net` ordinals), modular VFS (XGD3/XGD2/XISO, `.zar`, STFS, GOD/SVOD), 100% C++23 CoreAudio AUHAL + `AudioWorkIntervalCreate` + `os_workgroup_t` + `vDSP` + 320-context XMA/XMA2 audio (cross-buffer loop wrap & 128-sample subframe seam trim), `GameController` (`VK_PAD_*` keystrokes) + `GCDeviceHaptics` + `GCControllerHomeButtonSettingsManager` (`LSSupportsGameMode = YES`), and a native Swift 6.4.2 macOS 27 Liquid Glass app with Game Inspector load-time patch toggles (unmounting all glass during active gameplay for 0% GPU overhead).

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

# Offline 7-suite clean-room hardware micro-test ROM golden verification (zero proprietary assets)
./build/macos-arm64-profile/bin/xello-cli --headless --verify-golden

# Live Metal 4.1 retail playtest & deep-boot swap progression probe (read-only on ./games)
./build/macos-arm64-profile/bin/xello-cli \
  --stage=playtest \
  --title="./games/<TITLE_ISO_OR_DIR>" \
  --playtest-script=tests/playtest/templates/deep_boot_progression.playtest.toml \
  --playtest-out=.local-baselines/playtest/deep_probe
```

---

## Documentation

- [Engineering Reference & Retail Bring-Up Handbook](docs/REFERENCE_HANDBOOK.md) — Xenon/Xenos/Apple M6 quick reference, 26 live M6/Metal 4.1/Xenon/Xenos field notes, 11-emulator matrix, and `P0`/`P1`/`P2` + `D3D9-GAP` + `CPU-OPT` status
- [Sprint #5 External Audit (`5b79c46`) Counter-Verification & Remediation Matrix](docs/audits/audit-sprint5-5b79c46.md) — Line-by-line verification and clean-room closure of all `25/25` external audit findings
- [Clean-Room Hardware Micro-Test ROM Suites (`--verify-golden`)](tests/hw_fixtures/README.md) — 7 BSD-3-Clause hardware-derived CPU/VMX128/eDRAM/UCODE/XMA2 verification fixtures
- [System Architecture Specification](docs/ARCHITECTURE.md) — Full subsystem architecture across CPU, UMA memory, Metal 4.1 GPU, APU, HID, VFS, kernel HLE, and `XelloBridge`
- [End-to-End Implementation Plan & Road to ≥ 80% Playable Library](IMPLEMENTATION_PLAN.md) — Phases 0–9, Sprints #1–#6 complete, and Phase II Sprints #7–#12 roadmap to v1.0 public release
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
