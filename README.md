# X-Metal

**X-Metal** is a clean-room, ground-up Xbox 360 emulator engineered natively for Apple Silicon, **macOS 27**, and **Metal 4.1**. Rather than adapting legacy x86-64, discrete-GPU, or MoltenVK translation layers, X-Metal is built from day one around Apple Silicon's 16 KiB Unified Memory Architecture (UMA), Tile-Based Deferred Rendering (TBDR), ARM64 NEON, and pure `MTL4*` GPU execution.

## Target Hardware & OS Floor

| Requirement | Minimum Baseline |
| :--- | :--- |
| **Operating System** | **macOS 27.0+** (`arm64`) |
| **GPU Family** | **`MTLGPUFamilyApple9`+ (Apple M3 / M4 / M5 / M6)** and **`MTLGPUFamilyMetal4`** |
| **Shader Language** | Metal 4.1 (`MTLLanguageVersion4_1`) |
| **Toolchain** | Xcode 27.2+ (Apple Clang 21, C++23, Swift 6.4.2), CMake 4.5+, Ninja, XcodeGen |

At startup, X-Metal asserts `supportsFamily(.apple9) && supportsFamily(.metal4)` (guaranteeing Dynamic Caching, hardware Mesh Shaders, and Metal 4.1) while dynamically probing Apple M5/M6 (`Apple10`/`Apple11`) Neural Accelerators (`MTLTensor`), `FEAT_AFP`/`FEAT_CSSC`, and multi-tier core topology (`hw.nperflevels`) at runtime.

## Architecture Highlights

- **CPU (`xmetal-cpu-*`):** Hybrid Tier-1 SSA HIR → ARM64 Dynamic JIT (`MAP_JIT` with `pthread_jit_write_protect_np`) plus a Tier-2 Efficiency-core background AOT cache (`.xmaot`), full NEON VMX128 lowering, relaxed ARM64 memory ordering, and hardened 128-byte LL/SC reservation granules.
- **Memory (`xmetal-memory`):** Permanently-RW 16 KiB-aligned 512 MiB physical RAM arena wrapped in a single zero-copy `MTLBuffer` (`MTLStorageModeShared`), `mach_vm_remap` physical mirrors (`0xA0000000` / `0xC0000000`), branchless `+0x1000` handling for `0xE0000000`, and a 128 KiB 4 KiB-page software dirty table paired with `FEAT_CRC32` hashing.
- **GPU (`xmetal-gpu-*`):** Direct Xenos UCODE → SSA IR → MSL 4.1 compilation via async `MTL4Compiler` + `MTL4Archive`, pure `MTL4*` queues/allocators/argument tables/texture view pools, Two-Tier 10 MiB eDRAM (Tier-A Native TBDR + automatic per-pass Tier-B ROV escalation), Mesh Shaders for Xenos primitives/tessellation, `MTL4FX*`, and 120 Hz VRR EDR presentation.
- **Audio, Input & App (`xmetal-apu`, `xmetal-hid`, `XMetalApp`):** 100% C++23 CoreAudio AUHAL + `AudioWorkIntervalCreate` + Accelerate `vDSP` + 320-context XMA/XMA2 audio, `GameController` + `GCDeviceHaptics` + `LSSupportsGameMode`, and a native Swift 6.4.2 Liquid Glass macOS app.

## Build Quickstart

### 1. Clone with Submodules

```bash
git clone --recursive https://github.com/PowerBeef/x-metal.git
cd x-metal
```

### 2. Build & Test the C++23 Core

```bash
CLANG_MODULE_CACHE_PATH=/tmp/clang-module-cache cmake --preset macos-arm64-debug
CLANG_MODULE_CACHE_PATH=/tmp/clang-module-cache cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --output-on-failure
```

Available CMake presets:
- `macos-arm64-debug` (`-O0 -g`, fast incremental development)
- `macos-arm64-profile` (`-O2 -g -fno-omit-frame-pointer`, Instruments / `xcprof` / `memgraph` profiling)
- `macos-arm64-release` (`-O3 -g -flto=thin`, release builds)

### 3. Generate & Build the Native macOS App

```bash
xcodegen generate
xcodebuild -project X-Metal.xcodeproj -scheme XMetalApp -configuration Debug build
```

### 4. Format & Lint

```bash
./scripts/lint.sh
```

## Documentation

- [System Architecture Specification](docs/ARCHITECTURE.md)
- [End-to-End Implementation Plan (Phases 0–9)](IMPLEMENTATION_PLAN.md)
- [Agent Operational Handbook & Architectural Invariants](AGENTS.md)

## Licensing

All clean-room X-Metal source code is licensed under the **BSD 3-Clause License** — see [LICENSE](LICENSE).

Permissive third-party dependencies (`xbyak_aarch64`, `tlsf`, `zarchive`, `zstd`, `spdlog`, `tomlplusplus`, and test-only `Catch2`) are pinned as Git submodules under `third_party/` and statically linked.

LGPL-2.1 dependencies (`libmspack` for XEX2 LZX decompression and a minimal XMA/XMA2-only `ffmpeg-xma` build for audio decoding) are dynamically linked and shipped strictly as embedded signed `.dylib` binaries inside `X-Metal.app/Contents/Frameworks/` so binary distributions comply with LGPL-2.1 while retaining macOS Hardened Runtime Library Validation.
