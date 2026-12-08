# Xello

**Xello** is a clean-room, ground-up Xbox 360 emulator built specifically for Apple Silicon Macs running **macOS 27** and **Metal 4.1**.

Instead of porting an older x86-64 desktop emulator or routing graphics through translation layers like MoltenVK, SPIR-V, or DXIL, Xello is designed from scratch around how Apple Silicon actually works: unified memory, Tile-Based Deferred Rendering (TBDR), ARM64 NEON, Efficiency-core background compilation, and native `MTL4*` Metal 4.1 execution. It runs retail Xbox 360 software with zero proprietary firmware or BIOS dumps required.

> **Early Development Status:** Xello is under active development. All **10 local retail titles (11 packages)** in our retail test suite currently boot and render clean 1280x720 output on Apple Silicon with **zero guest crashes, zero unimplemented kernel ordinals, zero AUHAL audio underruns, and zero per-game hacks in core code**: **6 of 10 local anchors run live interactive 3D gameplay (`in_game`)** (*Diablo III: Reaper of Souls*, *Fable II*, *Resident Evil 5*, *Resident Evil: Revelations 2*, *Fez*, and *Midnight Club: Los Angeles*) and **4 of 10 reach interactive `menus`** (*Halo 4*, *Forza Motorsport 4*, *Gears of War 2*, and *Viva Piñata: Trouble in Paradise*). We are intentionally holding our first public `v1.0` macOS release until at least **80% (40 of 50 titles)** in our multi-engine compatibility manifest ([docs/COMPATIBILITY_MATRIX.toml](docs/COMPATIBILITY_MATRIX.toml)) reach certified `Playable` status.

---

## Live Screenshots on Apple Silicon (Metal 4.1)

Every screenshot below is an unmodified retail Xbox 360 disc running live on an **Apple M6 Mac (`macOS 27.2.1`, pure Metal 4.1)** with zero proprietary firmware dumps and zero per-game hacks in the core emulator:

| ![Diablo III: Reaper of Souls 3D Hero Creation](docs/assets/screenshots/diablo3-hero-creation-3d.png) | ![Diablo III: Reaper of Souls 3D Main Menu](docs/assets/screenshots/diablo3-main-menu-3d.png) |
| :---: | :---: |
| ***Diablo III: Reaper of Souls (UEE)***<br>Live 3D Barbarian Hero Creation with animated character skinning and volumetric lighting | ***Diablo III: Reaper of Souls (UEE)***<br>Interactive 3D Main Menu, character banner, persistent saves, and Act I loading |
| ![Resident Evil: Revelations 2 Title Screen](docs/assets/screenshots/re-revelations2-title.png) | ![Gears of War 2 Epic Games Intro](docs/assets/screenshots/gow2-epic-games.png) |
| ***Resident Evil: Revelations 2***<br>Title screen running through automatic Tier-B ROV eDRAM emulation after in-place PIRS STFS launch | ***Gears of War 2***<br>1280x720 HD Unreal Engine 3 intro mosaic and Microsoft Game Studios video |
| ![Halo 4 Bootlogo](docs/assets/screenshots/halo4-bootlogo.png) | ![Halo 4 343 Industries Intro](docs/assets/screenshots/halo4-343-industries.png) |
| ***Halo 4***<br>Metallic bootlogo following clean-room RSA-2048/PKCS#1 verification | ***Halo 4***<br>343 Industries HD intro sequence rendered at 1280x720 with pure-black letterboxing |
| ![Forza Motorsport 4 Disc 2](docs/assets/screenshots/forza4-disc2-ferrari.png) | ![Forza Motorsport 4 Disc 1](docs/assets/screenshots/forza4-disc1-disclaimer.png) |
| ***Forza Motorsport 4 (Disc 2)***<br>Smooth dark-shadow gradation (1280x720 capture; full 2560x1440 2x MetalFX spatial scaling supported) | ***Forza Motorsport 4 (Disc 1)***<br>Legal screen with accurate Xenos PWL-to-sRGB gamma tone mapping |
| ![Midnight Club: Los Angeles](docs/assets/screenshots/midnight-club-la-rockstar.png) | ![Resident Evil 5 Capcom Logo](docs/assets/screenshots/resident-evil5-capcom-logo.png) |
| ***Midnight Club: Los Angeles***<br>Live Rockstar Games Bink video intro using 256-byte linear video planes | ***Resident Evil 5***<br>Full-resolution Capcom splash and menu transition sequence |

---

## What Makes Xello Different

Most cross-platform console emulators treat macOS as a secondary target, layering x86-era memory traps and Vulkan-to-Metal shims on top of Apple hardware. Xello takes the opposite approach:

- **Direct Xenos-to-Metal 4.1 Shader Pipeline (No Translation Layers):** Xello translates ATI Xenos R500 shader microcode directly through a custom SSA IR into native Metal 4.1 Shading Language (`MTLLanguageVersion4_1`). There is no MoltenVK, no SPIR-V, no SPIRV-Cross, no DXIL, and no closed-source converter library. Shaders compile asynchronously on Efficiency cores through `MTL4Compiler` and persist across launches in per-title `MTL4Archive` caches.
- **Built for Apple Silicon Unified Memory (No 16 KiB Page-Fault Storms):** The Xbox 360 uses 4 KiB memory pages while Apple Silicon uses 16 KiB pages, which causes heavy `mprotect`/`SIGSEGV` false-sharing overhead in traditional emulators. Xello keeps the entire 512 MiB Xbox 360 RAM permanently read/write in a single zero-copy `MTLBuffer` (`newBufferWithBytesNoCopy:`) and tracks GPU-visible writes through a 128 KiB software dirty-page table paired with hardware `FEAT_CRC32` hashing.
- **Two-Tier 10 MiB eDRAM Engine:** The Xbox 360's fast on-die 10 MiB eDRAM is notoriously difficult to emulate accurately without tanking performance. Xello combines a fast **Tier-A native Apple TBDR path** (`MTLStorageModeMemoryless` MSAA + Programmable Blending + Tile Shader resolves) with automatic per-pass escalation to a **Tier-B bit-exact Raster Order Group (ROV) path** whenever a game uses tricky eDRAM memory aliasing, `7e3` HDR, or `20e4` depth-as-color tricks.
- **Hybrid ARM64 Dynamic JIT + Persistent AOT Cache:** Cold PowerPC code compiles immediately through a fast Tier-1 ARM64 `MAP_JIT` compiler using native NEON for VMX128 vectors, relaxed ARM64 memory ordering (no Rosetta TSO overhead), and Apple M4-M6 `FEAT_RPRES` 12-bit reciprocals. Hot functions are optimized in the background on Efficiency cores into a persistent `.xlaot` cache that reloads in under a millisecond with zero gameplay W^X toggles.
- **Real-Time Pure C++23 Audio & Native macOS 27 Integration:** Audio runs entirely in lock-free C++23 on CoreAudio AUHAL with `AudioWorkIntervalCreate`, `os_workgroup_t`, Accelerate `vDSP` 5.1 mixing, and a 320-context XMA/XMA2 decoder (zero Swift, Obj-C, mutexes, or heap allocations on the audio thread). The native Swift 6 app uses macOS 27 Liquid Glass in the library and pause menus, then completely unmounts all glass surfaces during active gameplay for 0% GPU overhead, alongside Apple Game Mode, `GameController` haptics, and Bonjour LAN System Link.
- **Raw Hardware Accuracy Over Game Hacks:** Xello focuses on faithful Xenon, Xenos, XMA2, and Xbox 360 kernel behavior so fixes lift the entire game library at once. Core C++ and Obj-C++ code contains zero hardcoded Title-ID workarounds, keeping per-game profiles and patches strictly as an optional last resort.

---

## What Is Implemented Today

| Subsystem | Current Capabilities |
| :--- | :--- |
| **Xenon PPC64 CPU & JIT/AOT** | Full PPC64 + VMX128 frontend, SSA HIR optimizer (register-resident big-endian `REV` elimination, cross-call ABI register promotion, `f32` fusion, `O(1)` jump tables, loop-hoisted `FPCR` tracking), unified `A64HirInstructionLowerer<RelocPolicy>` serving both Tier-1 `MAP_JIT` and persistent Tier-2 `.xlaot` AOT caches, `0x7F` fastmem MMIO trampoline, 128-byte LL/SC + `FEAT_LSE` atomics, and `.pdata` SEH `RtlUnwind`. |
| **512 MiB UMA Memory** | Zero-copy 512 MiB shared RAM buffer, `mach_vm_remap` physical mirrors (`0xA0000000` / `0xC0000000`), branchless `+0x1000` `0xE0000000` mapping, 4 KiB shadow-page permissions, `O(1)` TLSF guest allocator, `MADV_FREE` virtual reclamation, and 128 KiB dirty tracking with `FEAT_CRC32`. |
| **Xenos GPU & Metal 4.1** | Pure `MTL4*` command queue, triple-buffered allocators, bindless `MTL4ArgumentTable` + `MTLTextureViewPool`, direct R500 UCODE -> MSL 4.1 compiler with `TowardZero` rounding and additive multi-shard `MTL4Archive` `BySpecialization` pipelines, Two-Tier eDRAM (TBDR + bit-exact ROV with attachmentless pass continuation and `kDepthOnly` alpha-test bypass), multi-tile Predicated Tiling, FP32 HDR constant & dual-source `SRC1` blending, dynamic cubemaps, `20e4` depth-as-color ROV, Object+Mesh shaders for `kRectangleList`/`kQuadList`/point sprites/4-part guest domain tessellation, dirty-tracked `rgbVFetchCache`, `MEMEXPORT`, 3D LUTs, Bink 256-byte linear planes, PWL-to-sRGB/EDR presentation, bounded 16 GiB UMA LRU residency eviction, `MTL4FX*` upscaling (`1x`/`2x`/`3x`), Apple M5/M6 MXFP8/MXFP4 `MTLTensor` neural optical flow for `MTL4FXFrameInterpolator`, and 120 Hz ProMotion VRR. |
| **Kernel HLE, VFS & Storage** | Clean-room `xboxkrnl.exe`, `xam.xex`, and `xbdm.xex` implementation (480+ exports, 382 `xboxkrnl` exports covering 98.23% of the 10-title retail corpus) with zero firmware required: XEX2 AES/LZX (`libmspack` `LDI*`) loading, multi-DLL PE relocation, `DllMain` & PE TLS callbacks, unified negative-offset multi-module DLL TLS, FIFO-fair lock-free guest-RAM critical sections, async overlapped file I/O with APC/IOCP completion, streaming RSA/SHA/MD5/DES/AES/RC4 crypto, XAM profiles/storage/atomic `content/<XUID>/<TitleID>/00000001/` STFS saves, disc-embedded `00000002/` DLC auto-mounting, live multi-disc swapping, `0x000B0000` Title Update VFS overlays (`OverlayDevice`), and five VFS backends (XGD3, XGD2, XISO, `.zar` ZArchive, STFS/PIRS in-place relaunch, GOD/SVOD). |
| **Audio (APU)** | 320-context lock-free XMA1/XMA2 hardware decoder with retail little-endian XMA MMIO, cross-buffer loop wrapping, and 128-sample subframe trim, crystal-locked 48 kHz CoreAudio AUHAL output (`0` underruns across all 10 retail anchors), 5-rate `vDSP` resampling and 5.1-to-stereo downmix, and lock-free SPSC ring buffers. |
| **Input & Networking** | 4-player `GameController` XInput support with hot-plug, raw 1:1 zero-deadzone passthrough by default (with optional 0%-25% anti-drift deadzone sliders), `VK_PAD_*` menu keystrokes, 60 Hz dual-motor `GCDeviceHaptics`, macOS 27 Guide button routing, keyboard fallback, and native `Network.framework` + Bonjour (`_xello-syslink._udp`) System Link LAN auto-discovery, directed subnet broadcast, QoS payloads, and UDP/TCP/WSA async packet routing across Xello's 16 acyclic C++23 core targets. |
| **macOS App & Testing** | Single-window native Swift 6.4.2 / macOS 27 Liquid Glass app (`XelloApp`) with game library, compatibility matrix badges, Save/DLC/Title-Update management, per-title settings and patch toggles, non-glass gameplay HUD overlay (0% gameplay glass GPU overhead), deterministic playtest harness (`xello-cli --stage=playtest`), `805` Debug/ASan unit tests, `180` TSan concurrency tests, `128` live Metal 4.1 GPU tests, `79` XCTests, and `10/10` clean-room hardware micro-test ROM goldens (`--verify-golden` auto-selecting Metal 4.1 on supported Macs). |

### What Is Still Ahead

We are actively working through Phase II (**Sprint #17**, scoped by our [Post-Sprint #16 Deep Repository Audit](docs/audits/audit-post-sprint16-408122e.md)) to graduate commercial 3D titles into full, sustained 30/60 FPS `Playable` status:
- **Sprint #17 Wave 1 (`6/10 -> 9-10/10` Local Anchors `in_game`):** Fix the four newly root-caused retail hardware & playtest blockers: `kMulPrev2` (`pow(x <= 1, y)`) + ROV parity for *Gears of War 2* Act I, `XamNui*` disconnected semantics + `XamInputGetKeystroke[Ex]` flags for *Forza Motorsport 4*, `XamShowDeviceSelectorUI` spurious storage notifications for *Viva Piñata: TiP*, and pixel-art / full-bleed backdrop playtest calibration for *Fez* and *Halo 4*.
- **Sprint #17 Waves 2-4 (Memory, Concurrency & Release Readiness):** Eliminate eager `VirtualHeap` zero-fault RSS (`~1.17 GiB` on *Midnight Club: LA*) and sub-allocate GPU DMA index / `rgbVFetch` caches via TLSF slabs (`residencyCount 9,983 -> <100`), close the remaining CPU/AOT, `XelloBridge`, Runtime, and `MacNetworkSystem` `P0`/`P1` concurrency defects, and clear Release DMG binary privacy (`N_OSO` STABS / `#filePath`) & clean-checkout signing blockers.
- **Playable Certification & `v1.0` Gate (`>= 40/50`):** Stage real Xbox 360 HDMI reference baselines, execute automated 15-minute `Playable` rubric certification soaks across all 12 engine families in [docs/COMPATIBILITY_MATRIX.toml](docs/COMPATIBILITY_MATRIX.toml) (rotating titles through our local workspace while persisting per-title certification records), and ship Developer ID-signed, Apple-notarized, Gatekeeper-stapled `Xello.dmg` once the `>= 80%` (`40/50`) `Playable` release gate is met.

---

## System Requirements

| Component | Requirement |
| :--- | :--- |
| **Mac** | Apple Silicon **M3, M4, M5, or M6** (`MTLGPUFamilyApple9`+ and `MTLGPUFamilyMetal4`) |
| **OS** | **macOS 27.0 or later** (`arm64`) |
| **Build Tools** | Xcode 27.2+ (Apple Clang 21, C++23, Swift 6.4.2), CMake 4.5+, Ninja, XcodeGen |

At startup, Xello verifies `Apple9` + `Metal4` support and dynamically probes optional M4-M6 features such as `FEAT_RPRES` (12-bit reciprocals), `FEAT_AFP`, `FEAT_CSSC`, `Apple10`/`Apple11` tensor hardware, and multi-tier core layouts (`hw.nperflevels`).

---

## Building from Source

### 1. Clone the Repository with Submodules

```bash
git clone --recursive https://github.com/PowerBeef/xello.git
cd xello
```

### 2. Build and Test the C++23 Core

```bash
# Build Debug preset and run unit tests
cmake --preset macos-arm64-debug && cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --output-on-failure

# Run live Apple Silicon Metal 4.1 GPU tests
XELLO_REQUIRE_GPU=1 ./build/macos-arm64-debug/bin/xello-tests "[gpu][metal4]"

# Run the 10 clean-room hardware micro-test ROM goldens (no game files needed)
./build/macos-arm64-debug/bin/xello-cli --headless --verify-golden --gpu=metal4
```

Available CMake presets: `macos-arm64-debug`, `macos-arm64-profile`, `macos-arm64-release`, `macos-arm64-asan`, `macos-arm64-tsan`, and `macos-arm64-coverage`.

### 3. Build the Native macOS App (`XelloApp`)

```bash
./scripts/build_core_for_xcode.sh Debug   # Debug | Profile | Release
xcodegen generate
xcodebuild -project Xello.xcodeproj -scheme XelloApp -configuration Debug build
```

### 4. Run a Local Disc or Package via CLI

```bash
./build/macos-arm64-profile/bin/xello-cli run --gpu=metal4 --audio=auhal "/path/to/game.iso"
```

---

## Documentation

- [System Architecture](docs/ARCHITECTURE.md): Subsystem design across CPU, UMA memory, Metal 4.1 GPU, APU, HID, VFS, kernel HLE, networking, and `XelloBridge`
- [50-Title Compatibility Matrix](docs/COMPATIBILITY_MATRIX.toml): Tracked commercial game list and objective `Playable` rubric for our `v1.0` release gate
- [Implementation Plan & Roadmap](IMPLEMENTATION_PLAN.md): Full engineering plan and active Phase II roadmap
- [Engineering Reference Handbook](docs/REFERENCE_HANDBOOK.md): Xenon, Xenos, and Apple Silicon technical reference notes and verification workflows
- [Clean-Room Research Corpus](docs/research/README.md): 8 technical dossiers covering Xbox 360 hardware, PPC-to-ARM64 translation, D3D9-to-Metal 4.1, and macOS 27 APIs
- [Product & Liquid Glass Design Specs](docs/PRODUCT.md) ([DESIGN.md](docs/DESIGN.md)): macOS 27 `Operate` vs. `Experience` UI design contract
- [Playtest Harness](tests/playtest/README.md), [Real-Hardware Reference Specs](tests/playtest/reference_specs/README.md), and [Hardware Micro-Test ROMs](tests/hw_fixtures/README.md)
- [Engineering Audits](docs/audits/README.md) ([Post-Sprint 16 Audit](docs/audits/audit-post-sprint16-408122e.md), [Sprint 16](docs/audits/audit-sprint16-815a39d.md), [Sprint 15](docs/audits/audit-sprint15-031e972.md), [Sprint 14](docs/audits/audit-sprint14-090ae70.md)) and [Contributor / Agent Handbook](AGENTS.md)
- [Third-Party Licenses](packaging/THIRD_PARTY_LICENSES.md)

---

## Licensing

All clean-room Xello source code is licensed under the **BSD 3-Clause License**. See [LICENSE](LICENSE) for details.

Permissive third-party dependencies (`xbyak_aarch64` under Apache-2.0, `zarchive` under MIT-0, `tlsf` and `zstd` under BSD-3-Clause, and `spdlog` and `tomlplusplus` under MIT) are pinned as Git submodules under `third_party/` and statically linked into `libxello_core.a` (with `Catch2` under BSL-1.0 linked strictly into `xello-tests`).

LGPL-2.1 dependencies (`libmspack` for XEX2 LZX decompression and a minimal XMA/XMA2-only `ffmpeg-xma` build for audio decoding) are dynamically linked and packaged strictly as standalone, Team-ID-signed `.dylib` binaries inside `Xello.app/Contents/Frameworks/` (documented in [packaging/THIRD_PARTY_LICENSES.md](packaging/THIRD_PARTY_LICENSES.md)) to maintain LGPL-2.1 compliance alongside macOS Hardened Runtime Library Validation.
