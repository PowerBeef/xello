<div align="center">

<img src="docs/assets/xello-logo.png" width="128" height="128" alt="Xello App Icon" />

# Xello

**A ground-up, from-scratch Xbox 360 emulator built exclusively for Apple Silicon, macOS 27, and Metal 4.1.**

[![macOS 27.0+](https://img.shields.io/badge/macOS-27.0%2B-000000?style=flat-square&logo=apple&logoColor=white)](#system-requirements)
[![Apple Silicon M3-M6](https://img.shields.io/badge/Apple%20Silicon-M3%20%E2%80%93%20M6-1f6feb?style=flat-square&logo=apple&logoColor=white)](#system-requirements)
[![Metal 4.1](https://img.shields.io/badge/Graphics-Metal%204.1-2ea043?style=flat-square)](#under-the-hood)
[![Retail Suite](https://img.shields.io/badge/Local%20Retail%20Suite-6%2F10%20In--Game%20%7C%204%2F10%20Menus-238636?style=flat-square)](#retail-game-status)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-555555?style=flat-square)](LICENSE)

[Showcase](#live-showcase-on-apple-silicon) ·
[Game Status](#retail-game-status) ·
[Why Xello](#why-xello) ·
[macOS Experience](#native-macos-27-experience) ·
[Build from Source](#building-from-source) ·
[Roadmap](#roadmap-to-v10) ·
[Docs](#documentation)

</div>

---

> [!NOTE]
> **Active Pre-v1.0 Development:** Xello runs unmodified retail Xbox 360 discs and digital packages on Apple Silicon with **zero proprietary firmware or BIOS dumps** and **zero per-game hacks** in core code. All **10 local retail test titles (11 packages)** currently boot cleanly with **0 guest crashes, 0 unimplemented kernel ordinals, and 0 audio underruns**, with **6 of 10 running live 3D gameplay (`In-Game`)** and **4 of 10 reaching interactive 3D `Menus`**.
>
> We are intentionally holding our first public **`v1.0` macOS DMG release** until at least **80% (40 of 50 titles)** across 12 major Xbox 360 engine families in [docs/COMPATIBILITY_MATRIX.toml](docs/COMPATIBILITY_MATRIX.toml) pass automated 15-minute `Playable` certification.

---

## Live Showcase on Apple Silicon

Every screenshot below is an unmodified retail Xbox 360 disc or package running live on an **Apple M6 Mac (`macOS 27.2.1`, pure Metal 4.1)** with zero firmware dumps and zero per-game core hacks.

### Live 3D Gameplay (`6 / 10` Local Anchors `In-Game`)

| ![Diablo III: Reaper of Souls Act I Overlook Road](docs/assets/screenshots/diablo3-overlook-road-3d.png) | ![Fable II Bowerstone Old Town Gameplay](docs/assets/screenshots/fable2-bowerstone-3d.png) |
| :---: | :---: |
| ***Diablo III: Reaper of Souls (UEE)***<br>Live 60 FPS Act I Overlook Road 3D gameplay with volumetric fog, real-time shadows, minimap, and persistent saves | ***Fable II***<br>Live 3D Bowerstone Old Town gameplay with falling snow, glowing fire brazier, and multi-voice XMA2 audio |
| ![Midnight Club: Los Angeles Wilshire Blvd Lamborghini Miura](docs/assets/screenshots/mcla-wilshire-miura-3d.png) | ![Resident Evil: Revelations 2 Episode 1 Claire 3D](docs/assets/screenshots/re-revelations2-claire-3d.png) |
| ***Midnight Club: Los Angeles***<br>Live 3D RAGE Engine rendering on Wilshire Blvd with real-time dynamic cubemap hood reflections and Sunset Strip story mode | ***Resident Evil: Revelations 2***<br>Live 3D Episode 1 gameplay running through automatic Tier-B ROV eDRAM with auto-mounted disc DLC and specular reflections |
| ![Resident Evil 5 Chapter 1-1 Kijuju 3D](docs/assets/screenshots/re5-kijuju-bsaa-3d.png) | ![Fez Gomez Bedroom Gameplay](docs/assets/screenshots/fez-bedroom-gameplay.png) |
| ***Resident Evil 5***<br>Live 3D Chapter 1-1 Kijuju arrival on MT Framework 1.4 with HDR lighting and multi-voice dialogue | ***Fez***<br>Live ~60 FPS gameplay running the Xbox 360 XNA / .NET CF CLR runtime with range-precise self-modifying JIT code |

### Interactive 3D Menus (`4 / 10` Local Anchors `Menus`)

| ![Forza Motorsport 4 Ferrari 458 Italia Title Screen](docs/assets/screenshots/forza4-ferrari-title-3d.png) | ![Viva Pinata: Trouble in Paradise 3D Tessellated Garden](docs/assets/screenshots/viva-pinata-garden-3d.png) |
| :---: | :---: |
| ***Forza Motorsport 4***<br>Console-accurate 3D Ferrari 458 Italia showcase with `kDepthOnly` Z-clears, PWL-to-sRGB gamma, and multi-disc swap support | ***Viva Pinata: Trouble in Paradise***<br>Live 3D garden terrain rendered via Metal 4.1 Object+Mesh hardware domain tessellation and reflective water |
| ![Halo 4 3D UNSC Infinity Orbital Main Menu](docs/assets/screenshots/halo4-orbital-menu-3d.png) | ![Gears of War 2 Campaign Menu](docs/assets/screenshots/gow2-campaign-menu.png) |
| ***Halo 4***<br>Live 3D UNSC Infinity orbital backdrop with 3D LUT color grading, anamorphic lens flare, and `7e3` HDR ROV | ***Gears of War 2***<br>Live Unreal Engine 3 Campaign Menu backed by lock-free critical sections, 2x MSAA predicated tiling, and Bink FMV |

---

## Retail Game Status

| Local Anchor Suite | `In-Game` (Live 3D) | `Menus` (Interactive) | `Booting` | Crashes / Audio Underruns | `v1.0` Playable Gate |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **10 / 10 Titles** *(11 packages)* | **6 / 10** | **4 / 10** | **0 / 10** | **0 / 0** | **0 / 50** *(Target: 40 / 50)* |

| Title | Engine | Status | Apple M6 Pacing | Verified Progress & Next Milestone |
| :--- | :--- | :---: | :---: | :--- |
| ***Diablo III: Reaper of Souls (UEE)*** | Blizzard Console | **In-Game** | **~60 FPS** (`p50 16.7 ms`) | Live Act I gameplay, 3D Hero Creation, persistent saves; ready for 15-min `Playable` soak |
| ***Fez*** | XNA / .NET CF CLR | **In-Game** | **~60 FPS** (`p50 16.7 ms`) | Live Gomez bedroom & XNA CLR JIT SMC; ready for 15-min `Playable` soak |
| ***Fable II*** | Lionhead Engine | **In-Game** | **~30 FPS** (`p50 33.3 ms`) | Live 3D Bowerstone Old Town gameplay & multi-voice XMA2; ready for 15-min `Playable` soak |
| ***Resident Evil 5*** | MT Framework 1.4 | **In-Game** | **~30 FPS** (`p50 33.7 ms`) | Live Chapter 1-1 Kijuju 3D & saves; ready for 15-min `Playable` soak |
| ***Resident Evil: Revelations 2*** | MT Framework 2.x | **In-Game** | **~30 FPS** (`p50 35.5 ms`) | Live Episode 1 Claire 3D via auto-mounted disc DLC & PIRS relaunch; ready for `Playable` soak |
| ***Midnight Club: Los Angeles*** | RAGE | **In-Game** | Open World *(WIP perf)* | Live 3D Vehicle Select, Wilshire Miura & Sunset Strip opening; Sprint #17 cuts UMA RSS & residency |
| ***Forza Motorsport 4*** *(2 Discs)* | ForzaTech | **Menus** | **30-60 FPS** (`p50 33.3 ms`) | Console-accurate 3D title & multi-disc swap; Sprint #17 `XamNui*` + keystroke fix unlocks racing |
| ***Viva Pinata: Trouble in Paradise*** | Rare Engine | **Menus** | **~30 FPS** (`p50 33.5 ms`) | Hardware-tessellated 3D garden; Sprint #17 `XamShowDeviceSelectorUI` fix unlocks save & garden |
| ***Gears of War 2*** | Unreal Engine 3 | **Menus** | **~30 FPS** (`p50 33.3 ms`) | Reaches live Act I HUD; Sprint #17 `kMulPrev2` `pow()` + ROV fixes restore the full 3D hospital |
| ***Halo 4*** | Blam! | **Menus** | **~30 FPS** (`p50 33.4 ms`) | Crisp 3D UNSC Infinity menu & campaign launch; Sprint #17 calibration & Dawn mission push |

<details>
<summary><strong>View full 50-title, 12-engine v1.0 compatibility roadmap breakdown</strong></summary>

Xello tracks **50 representative commercial titles** across **12 major Xbox 360 engine families** in [docs/COMPATIBILITY_MATRIX.toml](docs/COMPATIBILITY_MATRIX.toml):

- **Blam!** (*Halo 4*, *Halo 3*, *Halo: Reach*, *Halo 3: ODST*)
- **ForzaTech** (*Forza Motorsport 4*, *Forza Motorsport 3*, *Forza Horizon*)
- **Unreal Engine 3** (*Gears of War 2*, *Gears of War*, *Mass Effect 2*, *Borderlands 2*, *BioShock*, *Batman: Arkham City*, *Mirror's Edge*)
- **RAGE** (*Midnight Club: Los Angeles*, *Red Dead Redemption*, *Grand Theft Auto IV*, *Max Payne 3*)
- **MT Framework** (*Resident Evil 5*, *Resident Evil: Revelations 2*, *Devil May Cry 4*, *Lost Planet 2*, *Dead Rising*, *Street Fighter IV*)
- **Blizzard, Lionhead & Rare** (*Diablo III: RoS*, *Fable II*, *Fable III*, *Viva Pinata: TiP*, *Banjo-Kazooie: Nuts & Bolts*, *Kameo*)
- **Source Engine** (*The Orange Box*, *Portal 2*, *Left 4 Dead 2*)
- **Creation / Gamebryo** (*Skyrim*, *Oblivion*, *Fallout: New Vegas*)
- **Frostbite, CryEngine & idTech / 3P Action** (*Battlefield: Bad Company 2*, *Crysis 2*, *Alan Wake*, *Bayonetta*, *Dark Souls*, *Metal Gear Solid HD*, *Vanquish*, *PGR 4*, *Tekken Tag Tournament 2*)
- **XBLA / XNA** (*Fez*, *Braid*, *Castle Crashers*, *Super Meat Boy*, *Geometry Wars 2*)

Each title must pass an automated **15-minute `Playable` rubric** (sustained 30/60 FPS, `0` crashes/softlocks, real-hardware visual parity, `0` audio dropouts, working saves, and `<= 3.5 GiB` peak RSS) before earning a `Playable` badge.

</details>

---

## Why Xello

Most multi-platform console emulators treat macOS as an afterthought, layering x86 memory traps and Vulkan-to-Metal shims on top of Apple hardware. Xello is architected from day one around Apple Silicon's real hardware advantages:

| Pillar | How Xello Works on Apple Silicon |
| :--- | :--- |
| **Direct Xenos-to-Metal 4.1 Pipeline** | Translates ATI Xenos R500 shader microcode straight through a custom SSA IR into native Metal 4.1 (`MTLLanguageVersion4_1`). No MoltenVK, no SPIR-V, no SPIRV-Cross, no DXIL, and no closed-source converters. |
| **True Unified Memory (Zero Page-Fault Storms)** | Keeps the entire 512 MiB Xbox 360 RAM permanently read/write inside one zero-copy `MTLBuffer` (`newBufferWithBytesNoCopy:`), eliminating 16 KiB `mprotect`/`SIGSEGV` storms via a 128 KiB dirty table and hardware `FEAT_CRC32`. |
| **Two-Tier 10 MiB eDRAM Engine** | Runs fast native Apple Silicon TBDR (`MTLStorageModeMemoryless` MSAA + Programmable Blending + Tile Shaders) by default, seamlessly escalating to a bit-exact Raster Order Group (ROV) path whenever a game aliases eDRAM, uses `7e3` HDR, or reads `20e4` depth-as-color. |
| **Hybrid ARM64 JIT + Background AOT Cache** | Compiles cold PowerPC code instantaneously in a Tier-1 ARM64 `MAP_JIT` emitter (using NEON for VMX128, relaxed memory ordering, and M4-M6 `FEAT_RPRES` 12-bit reciprocals), while Efficiency cores build persistent `.xlaot` caches and multi-shard `MTL4Archive` shader caches for hitch-free subsequent launches. |
| **Zero-Overhead Real-Time Audio** | 100% lock-free C++23 CoreAudio AUHAL with `AudioWorkIntervalCreate`, `os_workgroup_t`, Accelerate `vDSP` 5.1 mixing, and a 320-context XMA1/XMA2 decoder (zero Swift, Obj-C, locks, or heap allocations on the audio thread). |
| **Raw Hardware Accuracy First** | Zero hardcoded Title-ID workarounds in core emulator C++/Obj-C++ code. Every CPU, GPU, audio, and kernel fix improves the entire Xbox 360 catalog at once. |

---

## Native macOS 27 Experience

Xello ships as a single-window, native **Swift 6.4.2** macOS 27 application (`XelloApp`) designed to feel right at home on a Mac:

- **macOS 27 Liquid Glass Where It Counts, 0% GPU Overhead in Gameplay:** Rich Liquid Glass surfaces frame your Game Library, Game Inspector, and Quick Pause overlay, then **completely unmount during active gameplay** so 100% of GPU bandwidth goes to your game.
- **Display & Upscaling:** 120 Hz ProMotion VRR presentation via `CAMetalDisplayLink`, `MTL4FX` spatial/temporal upscaling (`1x`/`2x`/`3x`), EDR/HDR tone mapping, and Apple M5/M6 MXFP8/MXFP4 `MTLTensor` neural optical flow for `MTL4FXFrameInterpolator`.
- **Controllers & Haptics:** 4-player `GameController` XInput support with raw 1:1 zero-deadzone passthrough by default (plus optional 0% to 25% anti-drift sliders), 60 Hz dual-motor `GCDeviceHaptics`, macOS 27 Guide button routing, and Apple Game Mode (`LSSupportsGameMode`).
- **Library, Saves, DLC & LAN System Link:** Built-in compatibility badges, atomic STFS save backup/export, disc-embedded DLC & `0x000B0000` Title Update management, live multi-disc swapping (`Swap Disc...`), per-title settings/patch toggles, and zero-config Bonjour (`_xello-syslink._udp`) System Link LAN discovery.

---

## System Requirements

| Component | Requirement |
| :--- | :--- |
| **Mac** | Apple Silicon **M3, M4, M5, or M6** (`MTLGPUFamilyApple9`+ and `MTLGPUFamilyMetal4`) |
| **Operating System** | **macOS 27.0 or later** (`arm64`) |
| **Build Toolchain** | Xcode 27.2+ (Apple Clang 21, C++23, Swift 6.4.2), CMake 4.5+, Ninja, XcodeGen |

At startup, Xello verifies `Apple9` + `Metal4` hardware support and automatically enables optional M4-M6 accelerators (`FEAT_RPRES`, `FEAT_AFP`, `FEAT_CSSC`, `Apple10`/`Apple11` tensor hardware, and multi-tier core topology).

---

## Building from Source

### 1. Clone with Submodules

```bash
git clone --recursive https://github.com/PowerBeef/xello.git
cd xello
```

### 2. Build the C++23 Core & Run Tests

```bash
cmake --preset macos-arm64-debug && cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --output-on-failure
```

### 3. Build the Native macOS App (`XelloApp`)

```bash
./scripts/build_core_for_xcode.sh Debug   # Debug | Profile | Release
xcodegen generate
xcodebuild -project Xello.xcodeproj -scheme XelloApp -configuration Debug build
```

### 4. Launch a Local Disc or Package via CLI

```bash
./build/macos-arm64-profile/bin/xello-cli run --gpu=metal4 --audio=auhal "/path/to/game.iso"
```

<details>
<summary><strong>More build presets, live Metal 4.1 GPU tests, and hardware goldens</strong></summary>

Available CMake presets: `macos-arm64-debug`, `macos-arm64-profile`, `macos-arm64-release`, `macos-arm64-asan`, `macos-arm64-tsan`, and `macos-arm64-coverage`.

```bash
# Run live Apple Silicon Metal 4.1 GPU tests (128 tests)
XELLO_REQUIRE_GPU=1 ./build/macos-arm64-debug/bin/xello-tests "[gpu][metal4]"

# Run all 10 independent hardware micro-test ROM goldens (no game files required)
./build/macos-arm64-debug/bin/xello-cli --headless --verify-golden --gpu=metal4

# Run the 12-gate repository hygiene suite
./scripts/check_hygiene.sh
```

</details>

---

## Under the Hood

Xello is organized into **16 strictly acyclic C++23 core libraries**, a narrow C99 interop bridge (`XelloBridge`), native Metal 4.1 shaders (`XelloShaders.metallib`), and a Swift 6.4.2 app (`XelloApp`).

| Subsystem | Key Capabilities Implemented Today |
| :--- | :--- |
| **Xenon PPC64 CPU & JIT/AOT** | Full PPC64 + VMX128 frontend, SSA HIR optimizer (big-endian `REV` elimination, cross-call register promotion, `f32` fusion, `O(1)` jump tables, loop-hoisted `FPCR`), unified `A64HirInstructionLowerer<RelocPolicy>` powering Tier-1 `MAP_JIT` and Efficiency-core `.xlaot` caches, `0x7F` fastmem MMIO trampoline, 128 B LL/SC + `FEAT_LSE` atomics, and `.pdata` SEH `RtlUnwind`. |
| **512 MiB UMA Memory** | Zero-copy 512 MiB shared RAM `MTLBuffer`, `mach_vm_remap` physical mirrors (`0xA0000000` / `0xC0000000`), branchless `+0x1000` `0xE0000000` mapping, 4 KiB shadow-page permissions, `O(1)` TLSF guest allocator, and 128 KiB dirty tracking with `FEAT_CRC32`. |
| **Xenos GPU & Metal 4.1** | Pure `MTL4*` queues/allocators/bindless `MTL4ArgumentTable` + `MTLTextureViewPool`, direct R500 UCODE -> MSL 4.1 (`TowardZero`), multi-shard `BySpecialization` `MTL4Archive`, Two-Tier eDRAM (TBDR + ROV with pass continuation & `kDepthOnly` alpha-test bypass), Predicated Tiling, FP32 HDR & `SRC1` blending, dynamic cubemaps, `20e4` depth-as-color, Object+Mesh primitives & 4-part hardware tessellation, dirty-tracked `rgbVFetchCache`, `MEMEXPORT`, 3D LUTs, Bink linear planes, `MTL4FX*`, and M5/M6 neural optical flow. |
| **Kernel HLE & VFS** | From-scratch `xboxkrnl.exe`, `xam.xex`, and `xbdm.xex` (480+ exports, 382 `xboxkrnl` covering 98.23% of the 10-title corpus) with zero firmware: XEX2 AES/LZX (`libmspack` `LDI*`), multi-DLL PE relocation & static TLS, FIFO-fair lock-free critical sections, async APC/IOCP I/O, streaming crypto, atomic STFS saves, disc-embedded `00000002/` DLC auto-mount, live multi-disc swap, `0x000B0000` TU overlays, and 5 VFS formats (XGD3, XGD2, XISO, `.zar`, STFS/PIRS/GOD/SVOD). |
| **Audio, Input & Networking** | 320-context XMA1/XMA2 decoder with retail LE MMIO & 128-sample loop trim, crystal-locked 48 kHz AUHAL (`0` underruns across 10/10 anchors), 5-rate `vDSP` resampling & 5.1 downmix, 4-player `GameController` + `GCDeviceHaptics` + raw zero-deadzone default, and native `Network.framework` + Bonjour System Link LAN. |
| **Verification & Testing** | Automated playtest harness (`xello-cli --stage=playtest`), **`805`** Debug/ASan CTests, **`180`** TSan host-concurrency tests (`0` races), **`128`** live Apple M6 `[gpu][metal4]` tests, **`79`** Swift/XCTest integration tests, and **`10/10`** independent hardware micro-test ROM goldens. |

---

## Roadmap to v1.0

1. **Now: Sprint #17 (Post-Sprint #16 Audit Closure & `9-10/10` Local Anchors `In-Game`)**
   - Unblock the 4 remaining `Menus` titles via authentic hardware fixes documented in [audit-post-sprint16-408122e.md](docs/audits/audit-post-sprint16-408122e.md): `kMulPrev2` `pow()` + ROV parity (*Gears of War 2* Act I), `XamNui*` + `XamInputGetKeystroke[Ex]` flags (*Forza Motorsport 4*), `XamShowDeviceSelectorUI` storage notification (*Viva Pinata: TiP*), and playtest calibration (*Fez* / *Halo 4*).
   - Reclaim eager `VirtualHeap` RSS (`~1.17 GiB` on *MCLA*) and move GPU index/vfetch caches onto TLSF slabs (`residencyCount 9,983 -> <100`), harden remaining CPU/AOT/Bridge/Runtime/Net concurrency `P0`s, and clear Release DMG privacy & signing gates.
2. **Next: 15-Minute `Playable` Certification & Multi-Engine Expansion**
   - Stage real Xbox 360 HDMI reference baselines, certify all 10 local anchors through automated 15-minute `--playable-soak` runs, and expand across all 12 engine families in [docs/COMPATIBILITY_MATRIX.toml](docs/COMPATIBILITY_MATRIX.toml).
3. **Public `v1.0` Milestone (`>= 40 / 50` `Playable`)**
   - Ship the first public Developer ID-signed, Apple-notarized, Gatekeeper-stapled **`Xello.dmg`** once at least **80% (40/50)** of the manifest reaches certified `Playable` status.

---

## Documentation

| Document | Description |
| :--- | :--- |
| [Implementation Plan & Roadmap](IMPLEMENTATION_PLAN.md) | Complete engineering plan, sprint history, and active Sprint #17+ Phase II roadmap |
| [50-Title Compatibility Matrix](docs/COMPATIBILITY_MATRIX.toml) | Tracked commercial game manifest and objective `Playable` rubric for the `v1.0` gate |
| [System Architecture](docs/ARCHITECTURE.md) | Deep-dive design across CPU, UMA memory, Metal 4.1 GPU, APU, HID, VFS, kernel, networking, and `XelloBridge` |
| [Engineering Reference Handbook](docs/REFERENCE_HANDBOOK.md) | 49 empirically verified Apple Silicon, macOS 27, Metal 4.1, Xenon, and Xenos field notes |
| [Product & Liquid Glass Design](docs/PRODUCT.md) · [DESIGN.md](docs/DESIGN.md) | macOS 27 `Operate` vs. `Experience` UI design contract and verified Liquid Glass APIs |
| [Research Corpus](docs/research/README.md) | 8 technical dossiers covering Xbox 360 hardware, PPC-to-ARM64 translation, D3D9-to-Metal 4.1, and macOS 27 (strict no-code-copying policy) |
| [Engineering Audits](docs/audits/README.md) | 17 sprint & adversarial audits ([Post-Sprint 16](docs/audits/audit-post-sprint16-408122e.md), [Sprint 16](docs/audits/audit-sprint16-815a39d.md), [Sprint 15](docs/audits/audit-sprint15-031e972.md), [Sprint 14](docs/audits/audit-sprint14-090ae70.md)) |
| [Playtest & Hardware Fixtures](tests/playtest/README.md) | [Reference Specs](tests/playtest/reference_specs/README.md), [Hardware Micro-Test ROMs](tests/hw_fixtures/README.md), and [Contributor Handbook](AGENTS.md) |

---

## Licensing

All original Xello source code is written from scratch under the **BSD 3-Clause License** with a strict no-code-copying policy (see [docs/research/README.md](docs/research/README.md#4-no-code-copying--spdx-licensing-governance) and [LICENSE](LICENSE)).

Permissive third-party dependencies (`xbyak_aarch64` under Apache-2.0, `zarchive` under MIT-0, `tlsf` and `zstd` under BSD-3-Clause, and `spdlog` and `tomlplusplus` under MIT) are pinned as Git submodules under `third_party/` and statically linked into `libxello_core.a` (with `Catch2` under BSL-1.0 linked strictly into `xello-tests`).

LGPL-2.1 dependencies (`libmspack` for XEX2 LZX decompression and a minimal XMA/XMA2-only `ffmpeg-xma` build for audio decoding) are dynamically linked and packaged strictly as standalone, Team-ID-signed `.dylib` binaries inside `Xello.app/Contents/Frameworks/` (documented in [packaging/THIRD_PARTY_LICENSES.md](packaging/THIRD_PARTY_LICENSES.md)) to maintain LGPL-2.1 compliance alongside macOS Hardened Runtime Library Validation.
