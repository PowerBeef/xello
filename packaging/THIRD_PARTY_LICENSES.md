# Xello Third-Party Software Notices and Licenses

**Xello** original first-party source code is written from scratch under the **BSD-3-Clause License** (`Copyright (c) 2026 Xello Contributors`; strict no-code-copying policy).

Xello incorporates or dynamically links the pinned open-source third-party libraries listed below under `third_party/`. Every third-party component is built strictly offline from its pinned Git submodule commit with zero proprietary console firmware, keys, or game assets bundled.

---

## 1. Pinned `third_party/` Dependency Attribution Table

| Component | Upstream Repository | Pinned Revision | License | Linkage & Distribution | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **xbyak_aarch64** | `https://github.com/fujitsu/xbyak_aarch64` | `v1.1.1-9-ge61bad5` (`e61bad54`) | **Apache-2.0** | Static (`libxello_core.a`) | ARM64 dynamic JIT / AOT machine-code assembler (`MAP_JIT`) |
| **tlsf** | `https://github.com/mattconte/tlsf` | `deff9ab5` | **BSD-3-Clause** | Static (`libxello_core.a`) | $O(1)$ Two-Level Segregated Fit guest virtual/physical memory allocator |
| **ZArchive** | `https://github.com/Exzap/ZArchive` | `v0.1.2-4-g965b66c` (`965b66c8`) | **MIT-0** (MIT No Attribution) | Static (`libxello_core.a`) | Read-only `.zar` compressed game archive container VFS device |
| **Zstandard (zstd)** | `https://github.com/facebook/zstd` | `v1.5.7` (`f8745da6`) | **BSD-3-Clause** *(elected under dual BSD-3-Clause / GPL-2.0)* | Static (`libxello_core.a`) | Compression for `.zar` archives and persistent `.xlaot` Tier-2 AOT caches |
| **spdlog** | `https://github.com/gabime/spdlog` | `79524ddd` | **MIT** | Static (`libxello_core.a`) | Structured diagnostic logging sink alongside Apple `os_log` |
| **toml++ (`tomlplusplus`)** | `https://github.com/marzer/tomlplusplus` | `v3.5.1` (`efd80e03`) | **MIT** | Static (`libxello_core.a`) | TOML configuration, per-TitleID `profiles/*.toml`, and `patches/*.patch.toml` parser |
| **Catch2** | `https://github.com/catchorg/Catch2` | `v3.16.1` (`08092139`) | **BSL-1.0** (Boost Software License 1.0) | **Test-only** (`xello-tests`; **never shipped** in `Xello.app` or `Xello.dmg`) | Automated C++23 unit test suite |
| **libmspack** | `https://github.com/kyz/libmspack` | `v0.12alpha` (`6bb29c71`) | **LGPL-2.1** | **Dynamic `.dylib`** (`Xello.app/Contents/Frameworks/libmspack.dylib`, `@rpath/libmspack.dylib`) | Microsoft LZX decompression for Xbox 360 XEX2 executables |
| **FFmpeg (`ffmpeg-xma`)** | `https://github.com/FFmpeg/FFmpeg` | `n7.1.5` (`3a0867c2`) | **LGPL-2.1+** (`CONFIG_GPL=0`, `CONFIG_NONFREE=0`) | **Dynamic `.dylib`s** (`Xello.app/Contents/Frameworks/libavutil.dylib`, `libavcodec.dylib`, `@rpath/*.dylib`) | Minimal audio-only XMA1 / XMA2 / WMAPro packet decoding (`--disable-everything --enable-decoder=xma1,xma2,wmapro`) |

---

## 2. LGPL-2.1 Compliance, Source Availability & Relinking Notice

In accordance with **GNU Lesser General Public License version 2.1 (LGPL-2.1)** Section 6 and Xello's Architecture Decision Records (**ADR-1** and **ADR-4**):

1. **Strict Dynamic Linking Boundary:**
   - `libmspack` (`libmspack.dylib`) and the minimal LGPL-2.1 XMA/XMA2 FFmpeg build (`libavutil.dylib` and `libavcodec.dylib`) are compiled exclusively as dynamic shared libraries (`@rpath/*.dylib`) and embedded under `Xello.app/Contents/Frameworks/`.
   - They are **never** statically linked or merged into `libxello_core.a` or the `Xello` main executable.
   - `ffmpeg-xma` is configured with `--disable-everything --enable-decoder=xma1,xma2,wmapro --enable-shared --disable-static` and verified at build time (`scripts/build_ffmpeg_xma.sh`) to have `CONFIG_GPL 0` and `CONFIG_NONFREE 0`.

2. **Corresponding Source Availability:**
   - Complete, unmodified upstream source code for both `libmspack` (`third_party/libmspack`, commit `6bb29c71d689e30a6f9c2ab9a84db8bb3877830b`) and `ffmpeg-xma` (`third_party/ffmpeg-xma`, commit `3a0867c2bfda4a4d4309ca1a8cbdc6175e67f587`), together with Xello's exact build scripts (`CMakeLists.txt`, `scripts/build_ffmpeg_xma.sh`, `scripts/build_core_for_xcode.sh`), are provided in the Xello source repository.
   - Full copies of the LGPL-2.1 license text are included at `third_party/libmspack/libmspack/COPYING.LIB` and `third_party/ffmpeg-xma/COPYING.LGPLv2.1`.

3. **User Relinking & Replacement on macOS 27 (Apple Silicon):**
   - Users may build a modified version of `libmspack.dylib`, `libavutil.dylib`, or `libavcodec.dylib` preserving the ABI and `@rpath/<name>.dylib` install name (`install_name_tool -id @rpath/<name>.dylib`) and replace the corresponding file inside `Xello.app/Contents/Frameworks/`.
   - Because official releases ship with macOS **Hardened Runtime** and **Library Validation** enabled (requiring the main executable and embedded `.dylib`s to share a valid code-signing Team ID), a user substituting a custom-built LGPL `.dylib` must re-sign both the modified `.dylib` and `Xello.app` with their own local Apple Development certificate (or ad-hoc signature for local non-Hardened-Runtime use) preserving `app/Xello.entitlements` (`com.apple.security.cs.allow-jit = true`).

---

## 3. Permissive License Summaries & Copyright Notices

- **xbyak_aarch64 (Apache-2.0):** Copyright FUJITSU LIMITED / xbyak_aarch64 contributors. Licensed under the Apache License, Version 2.0. Full text: `third_party/xbyak_aarch64/LICENSE`.
- **tlsf (BSD-3-Clause):** Copyright (c) 2006–2016, Matthew Conte. All rights reserved. Full text: `third_party/tlsf/tlsf.h`.
- **ZArchive (MIT-0):** Copyright 2022 Exzap. Full text: `third_party/zarchive/LICENSE`.
- **Zstandard (BSD-3-Clause):** Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved. Full text: `third_party/zstd/LICENSE`.
- **spdlog (MIT):** Copyright (c) 2016–present, Gabi Melman and spdlog contributors. Full text: `third_party/spdlog/LICENSE`.
- **toml++ (MIT):** Copyright (c) Mark Gillard. Full text: `third_party/tomlplusplus/LICENSE`.
- **Catch2 (BSL-1.0, test-only):** Boost Software License, Version 1.0. Full text: `third_party/catch2/LICENSE.txt`.

---

## 4. Apple macOS 27 System Frameworks

`Xello.app` dynamically links standard Apple macOS 27 system frameworks provided by the operating system (`Metal`, `MetalFX`, `QuartzCore`, `CoreGraphics`, `AudioToolbox`, `CoreAudio`, `Accelerate`, `GameController`, `CoreHaptics`, `Network`, `UniformTypeIdentifiers`, `AppKit`, `SwiftUI`), none of which are redistributed inside the application bundle.
