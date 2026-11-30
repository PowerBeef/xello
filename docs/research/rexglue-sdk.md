# ReXGlue SDK — Deep Architectural Research for X-Metal

**Target Context:** Ground-up Xbox 360 emulator (**X-Metal**) for Apple Silicon Macs running macOS 27 with Metal 4.1  
**Primary Subject:** [ReXGlue SDK (`rexglue/rexglue-sdk`)](https://github.com/rexglue/rexglue-sdk) and the broader Xbox 360 static recompilation ecosystem (`XenonRecomp`, `XenosRecomp`, `rexdex`, Xenia lineage)  
**Verified Release Baseline:** `v0.9.0` – `v0.12.0` (2026 releases on `github.com/rexglue/rexglue-sdk`)

---

## 1. Project Overview, Scope & Ecosystem Lineage

### 1.1 What ReXGlue SDK Is (and Is Not)

**ReXGlue SDK** (`https://github.com/rexglue/rexglue-sdk`; documentation at `https://rexglue.com` and `https://github.com/rexglue/rexglue-sdk/wiki`) is an open-source **ahead-of-time (AOT) static recompilation toolkit and modular C++23 runtime SDK** for Xbox 360 software. Founded and led by Tom (`tomcl7`) with core contributions from Rien (`graine` / `Graine25`), Carlos Estrague (`mrcmunir`), Loreaxe, and community contributors, ReXGlue takes decrypted Xbox 360 PowerPC binaries (`.xex` executables and Xbox 360 DLL modules), statically analyzes their control flow, emits portable C++23 source code, and links that generated code against a modular runtime SDK to produce native executables for Windows, Linux, and macOS (x86-64 and Apple Silicon ARM64).

Crucially, **ReXGlue is an SDK for building native per-title ports — not a turnkey drag-and-drop emulator**:
- Bringing up a title requires running `rexglue init` and `rexglue codegen`, authoring TOML manifests (`project_manifest.toml`) for unresolved jump/switch tables or multi-module layouts, supplying optional native function overrides or mid-instruction hooks (`[[midasm_hook]]`), and compiling the generated C++ with Clang (`Clang 20+` or `AppleClang 17+` / Xcode 26+).
- Unlike pure per-game static ports that must reimplement the entire D3D9 graphics engine from scratch, ReXGlue pairs its AOT CPU recompiler with a **reusable, Xenia-derived runtime SDK and pluggable LLE Xenos GPU backend (`rexgpu-xenos`)**, allowing titles to boot relatively quickly while exposing clean override boundaries for incremental native optimization.

### 1.2 License & Legal Hygiene

- **`rexglue/rexglue-sdk`**: Licensed under the **BSD 3-Clause License** (`LICENSE` in repository root).
- **Vendored Third-Party Code (`thirdparty/`)**: Individual submodules retain their respective upstream licenses (e.g., BSD 3-Clause for Xenia-derived layers, MIT/Zlib/BSL for libraries like SIMDe/SDL3/ImGui/Tracy/Catch2, and LGPL/GPL considerations for FFmpeg audio decoding depending on build configuration).
- **Related Ecosystem Licenses**: `hedge-dev/XenonRecomp` and `hedge-dev/XenosRecomp` are **MIT-licensed**; `xenia-canary/xenia-canary` is **BSD 3-Clause**.

### 1.3 Sibling Repositories under `github.com/rexglue`

| Repository | URL | Role |
| :--- | :--- | :--- |
| **`rexglue-sdk`** | `https://github.com/rexglue/rexglue-sdk` | Core AOT codegen pipeline, `rexglue` CLI, modular runtime libraries, and `rexgpu-xenos` GPU plugin. |
| **`demo-iruka`** | `https://github.com/rexglue/demo-iruka` | Official reference/demo recompilation project illustrating SDK integration (`rex::*` CMake targets, manifest setup, `rex::ReXApp` subclassing). |
| **`rexglue-media`** | `https://github.com/rexglue/rexglue-media` | Official project artwork, logos, and media assets. |

### 1.4 Lineage: `rexdex` -> `XenonRecomp` / `XenosRecomp` -> `Xenia` -> `ReXGlue SDK`

Understanding the exact division of responsibility across these four projects is critical to avoid conflating static recompilation with dynamic emulation:

| Project | CPU Execution Model | GPU / Shader Model | OS / Kernel Runtime | Primary Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **`rexdex/recompiler`** | Early AOT PPC-to-C++ prototype ("OG" Xbox 360 static recompiler) | Minimal / experimental | Minimal | Pioneered feasibility of static Xenon binary lifting. |
| **`hedge-dev/XenonRecomp` + `XenosRecomp`** (*Unleashed Recompiled*) | **Offline AOT PPC -> C++** (`XenonRecomp`) | **Offline AOT Xenos UCODE -> HLSL -> DXIL/SPIR-V** (`XenosRecomp`) + custom per-game D3D9 HLE renderer (e.g., `plume`) | Bespoke per-game C++ shims | Maximum native performance & custom PC features, but requires heavy per-game reverse engineering & renderer reimplementation. |
| **`xenia-canary/xenia-canary`** | **Runtime Dynamic JIT** (PPC -> HIR -> x64 / A64 backend) | **Runtime LLE Xenos PM4** command processor + runtime UCODE -> SPIR-V/DXBC/DXIL (Vulkan / D3D12) | Full HLE `xboxkrnl` / `xam` / `xbdm` / VFS / APU / HID | Turnkey general-purpose Xbox 360 emulator; boots arbitrary titles with no offline compilation step. |
| **`rexglue/rexglue-sdk`** | **Offline AOT PPC -> C++23** (`rexglue codegen`, XenonRecomp-inspired) | **Pluggable `IGraphicsSystem`**: defaults to Xenia-derived **LLE `rexgpu-xenos`** (Vulkan/MoltenVK, D3D12, exp. D3D11), swappable for native plugins (e.g., community `rexgpu-regpu` / Glue2GPU) | Modular, Xenia-derived HLE SDK (`rexkernel`, `rexxam`, `rexxbdm`, VFS, APU, HID, `ReXApp`) | Reusable developer SDK bridging fast bring-up (via LLE GPU + shared kernel runtime) with native AOT CPU speed and incremental hooking. |

### 1.5 Verified Repository Layout & Structural Evolution

In current `rexglue/rexglue-sdk` (`main` / `v0.10`–`v0.12`), the root `CMakeLists.txt` explicitly wires `thirdparty/` followed by **15 granular `src/` subdirectories** (plus `tests/` when `REXGLUE_BUILD_TESTS` is enabled):

```text
rexglue-sdk/
├── CMakeLists.txt              # Root build: C++23 enforced, REXGLUE_INSTALL_TARGETS -> rex::* aliases
├── CMakePresets.json           # Cross-platform presets (win-amd64, linux-amd64, mac-arm64, mac-amd64)
├── LICENSE                     # BSD 3-Clause
├── cmake/
│   ├── SetupPlatform.cmake     # Host OS/arch detection, Clang/AppleClang enforcement, ObjC/ObjC++ on macOS
│   ├── rex_version.cmake       # SDK version stamping
│   ├── rexglue_target.cmake    # Target declaration helpers
│   ├── rexglue_module.cmake    # Recompiled guest module CMake helpers
│   ├── rexglue_metadata.cmake  # Title/achievement metadata staging
│   └── rexglue_project.cmake   # Downstream project wiring macros
├── include/rex/                # Public headers (#pragma once, angle-bracket <rex/...>, e.g. <rex/logging.h>, <rex/platform.h>)
├── thirdparty/                 # Vendored Git submodules (compiled prior to strict SDK warning/SIMD flags)
├── src/
│   ├── base/                   # Core utilities, platform layer, logging (spdlog), CVars, timing/ticks (rexbase)
│   ├── xenos/                  # Shared Xenos GPU definitions, register/shader/format metadata
│   ├── ppc/                    # PPCContext, register unions, endian helpers, FPSCR, atomics, dispatch macros (rexppc)
│   ├── filesystem/             # VFS: STFS, SVOD, GDFX (ISO), host filesystem mounting
│   ├── gpu/                    # Abstract IGraphicsSystem plugin interface & loader (rexgpu)
│   ├── gpu/xenos/              # Standalone loadable LLE Xenos GPU plugin (rexgpu-xenos)
│   ├── apu/                    # Audio Processing Unit: XMA/XMA2 decoding (FFmpeg), SDL3 output (rexapu)
│   ├── hid/                    # Human Interface Devices: SDL3 controller/XInput translation (rexhid)
│   ├── ui/                     # SDL3 windowing, Cocoa CAMetalLayerSurface, ImGui overlays, rex_app.cpp (rexui)
│   ├── kernel/                 # xboxkrnl.exe HLE, XEX2 loader, threads, sync objects, TLSF allocator, heaps (rexkernel)
│   ├── xam/                    # xam.xex HLE: profiles, locale, achievements, saves, system UI, net stubs (rexxam)
│   ├── xbdm/                   # xbdm.xex debug monitor protocol & telemetry stubs
│   ├── app/                    # ReXApp host wrapper & application entrypoint glue (rexapp)
│   ├── codegen/                # AOT PPC static analyzer, FunctionScanner, instruction builders, C++ emitter (rexcodegen)
│   └── rexglue/                # rexglue CLI driver (init, init achievements, codegen)
└── tests/                      # Catch2 unit tests (REXGLUE_BUILD_TESTS) + PPC verification suite (REXGLUE_BUILD_PPC_TESTS)
```

> **Note on Directory/Target Evolution:** Earlier pre-`v0.9` versions of `rexglue-sdk` (and some older downstream forks/docs) used coarser folder and target names such as `src/core` (`rexcore`), `src/system` (`rexsystem`), `src/graphics` (`rexgraphics`), `src/audio` (`rexaudio`), and `src/input`. Starting with the `v0.9.0`–`v0.12.0` modularization waves—which split `xam`/`xbdm` out of `kernel`, separated shared `xenos` definitions from the loadable `rexgpu-xenos` plugin, and established `rexbase`—the source tree settled onto the 15-module layout above.

**CMake Export Aliasing Pattern (`CMakeLists.txt`):** When consumed via `add_subdirectory()` instead of `find_package()`, `rexglue-sdk` iterates over `REXGLUE_INSTALL_TARGETS`, reads each target's `EXPORT_NAME`, and automatically synthesizes `rex::<export_name>` aliases:

```cmake
foreach (target IN LISTS REXGLUE_INSTALL_TARGETS)
  get_target_property(_export_name ${target} EXPORT_NAME)
  if (NOT _export_name)
    set(_export_name ${target})
  endif ()
  if (NOT TARGET rex::${_export_name})
    add_library(rex::${_export_name} ALIAS ${target})
  endif ()
endforeach ()
```

**Namespace & Style Conventions (from repository wiki/contributing guidelines):**
- Lowercase nested namespaces rooted at `rex::` (e.g., `rex::system`, `rex::graphics`, `rex::ppc`, `rex::cvar`, `rex::log`, `rex::ReXApp`).
- Namespace bodies are **not indented**, and closing braces carry explicit scope comments (`} // namespace rex::foo`).
- Public headers use `#pragma once` and angle-bracket include paths (`#include <rex/logging.h>`, `#include <rex/platform.h>`).

---

## 2. Codegen / Static Recompilation Model vs. Runtime SDK

ReXGlue draws a hard architectural boundary between **offline build-time codegen (`src/codegen`, `src/rexglue`)** and **execution-time runtime libraries (`src/ppc`, `src/kernel`, `src/gpu`, etc.)**.

### 2.1 `rexglue` CLI & Manifest-Driven Workflow

1. **`rexglue init`**:
   - Scaffolds a project workspace (`rexglue init --app_name <name> --app_root <path>`, `--force`), generating `CMakeLists.txt`, `CMakePresets.json`, `project_manifest.toml`, `assets/` layout, and a `ReXApp` subclass template.
   - **`rexglue init achievements`** (added in `v0.9.0`): Parses embedded XDBF/achievement metadata straight out of `default.xex` and emits structured TOML for the runtime achievement overlay.
2. **`rexglue codegen <manifest.toml>`**:
   - Ingests `project_manifest.toml` (which replaced earlier one-shot `rexglue migrate` workflows in `v0.9.0`), specifying the primary `.xex` executable plus any dynamically loaded Xbox 360 DLL modules.
   - Supports `--ignore-stamp` to bypass build-stamp caching and force full regeneration of C++ translation units under `generated/`.

### 2.2 Static Analysis, Function Boundaries & Control-Flow Recovery

Rather than pulling in a heavyweight general-purpose disassembler like Capstone at codegen time, `src/codegen/` implements a **purpose-built Xenon PPC64 decoder, `FunctionScanner`, and instruction builder pipeline** (`src/codegen/builders/`):

- **Function Boundary Discovery**: Combines XEX2 PE headers, `.pdata` exception/unwind tables, `bl` direct call-graph traversal, and MSVC Xbox 360 RTTI/vtable heuristics to locate function entry points and extents without requiring IDA/Ghidra exports.
- **Compiler Save/Restore Helpers (`savegpr_*` / `restgpr_*`, `savefpr_*` / `restfpr_*`, `savevmx_*` / `restvmx_*`)**: Xbox 360 MSVC emits out-of-line register save/restore millicode routines in function prologues/epilogues. Codegen recognizes and lowers these explicitly so native C++ stack frames and non-volatile register preservation stay intact.
- **Switch / Jump Tables (`bctr` / `[[switch_tables]]`)**:
  - Automatic pattern matching recovers indexed jump tables feeding `mtctr` + `bctr` and lowers them into structured C++ `switch` statements inside the enclosing function.
  - Where static heuristics miss obfuscated or hand-assembled jump tables, developers declare explicit entries via `[[switch_tables]]` in the TOML manifest. Notably, targets listed in `[[switch_tables]]` can dynamically extend the recognized upper bound of a discovered function.
- **Indirect Calls & Function Table Dispatch (`PPC_CALL_INDIRECT_FUNC` / `PPC_LOOKUP_FUNC`)**:
  - Virtual calls, function pointers, and unresolved `bctr` branches lower to `PPC_CALL_INDIRECT_FUNC`, which calls `PPC_LOOKUP_FUNC(addr)` against a flat guest-address-to-host-function-pointer table mapped across the module's image span.
  - **`function_table_base`** (refined in `v0.12.0`): Allows explicit placement of the binary's function dispatch table address space to prevent overlap across multi-module (`.xex` + DLL) layouts.
- **Link Register (`lr`), Count Register (`ctr`) & `setjmp`/`longjmp`**:
  - Direct calls (`bl`) compile to direct native C++ calls (`PPC_CALL_FUNC`), maintaining `ctx.lr` for ABI compliance and indirect return scenarios; counted loops (`bdnz`/`bdz`) decrement `ctx.ctr` directly.
  - Non-local jumps (`setjmp`/`longjmp`) receive special codegen handling—including a `v0.12.0` fix treating thunks that branch solely to `setjmp`/`longjmp` as direct `setjmp`/`longjmp` invocations, as well as supporting multi-address `setjmp` call sites.
- **Function Overrides & Mid-ASM Hooks**:
  - Generated functions are emitted via `PPC_FUNC(sub_XXXXXXXX)` / `DEFINE_REX_FUNC(sub_XXXXXXXX)` with `REX_FUNC_PROLOGUE()`, using weak linkage so any port can replace a guest subroutine with native C++ without editing generated files.
  - **Mach-O Weak-Override Workaround (`v0.10.0`)**: ELF (Linux) and PE/COFF (Windows/Clang) support `__attribute__((alias(...)))` for zero-overhead symbol overrides, which Apple's **Mach-O** linker rejects outright. On Darwin (`mac-arm64` / `mac-amd64`), ReXGlue emits **weak, `[[clang::musttail]]`-enforced tail-called thunks** so overrides compile to a single unconditional branch with zero stack growth.
  - **`[[midasm_hook]]`**: Manifest-driven surgical injection of native C++ callbacks at exact guest PPC addresses (`address = 0x82XXXXXX`), configurable to fire before (`after_instruction = false`) or after (`after_instruction = true`) the instruction, passing named guest registers as `PPCRegister&` parameters (`registers = ["r3", "r4"]`), and optionally hijacking control flow (`jump_address_on_true`, `return_on_false`).

### 2.3 CPU State (`PPCContext`), Memory Endianness & Atomics

Every recompiled guest function adopts a uniform host ABI signature:

```cpp
void sub_82XXXXXX(PPCContext& __restrict ctx, uint8_t* base);
```

- **`struct alignas(0x40) PPCContext`** (`ppc_context.h` lineage): 64-byte cache-line-aligned architectural state holding:
  - **32 General-Purpose Registers (`r0`–`r31`)**: Multi-width union (`PPCRegister`: `u8`, `s8`, `u16`, `s16`, `u32`, `s32`, `u64`, `s64`).
  - **32 Floating-Point Registers (`f0`–`f31`)**: IEEE 754 doubles (Xenon stores single-precision floats promoted in 64-bit FPRs).
  - **128 Vector Registers (`v0`–`v127`)**: 128-bit `PPCVRegister` unions modeling Xenon's **VMX128** extension (4× the 32 registers of baseline AltiVec).
  - **Control/Status Registers**: 8 Condition Register fields (`cr0`–`cr7` / `PPCCRRegister`), Link Register (`lr`), Count Register (`ctr`), Fixed-Point Exception Register (`xer`), Machine State Register (`msr`), Floating-Point Status & Control Register (`fpscr` / `PPCFPSCRRegister`), plus effective-address/reservation fields.
- **Big-Endian Memory Helpers (`PPC_LOAD_*` / `PPC_STORE_*`)**:
  - Guest addresses index directly into the flat 4GB virtual memory reservation at `base + ea`.
  - Macros such as `PPC_LOAD_U32` and `PPC_STORE_U32` perform unaligned-safe loads/stores paired with big-endian <-> little-endian byte-swap intrinsics (`__builtin_bswap16/32/64`), which Clang compiles to single-cycle `REV16`/`REV32`/`REV` instructions on Apple Silicon ARM64.
- **LL/SC Atomics (`lwarx`/`ldarx` and `stwcx.`/`stdcx.`)**:
  - PowerPC's Load-Linked / Store-Conditional primitives track a reservation address and loaded value per thread; `stwcx.` lowers to an atomic compare-and-swap (`std::atomic` CAS) against guest memory (`base + ea`) and updates `cr0.eq` to reflect reservation success or failure.
  - Because ARM64 has a **weakly-ordered memory model** (unlike x86-64's Total Store Order), missing fences surface subtle concurrency bugs on Apple Silicon—vividly illustrated by ReXGlue `v0.12.0`'s commit `fix(base): order the host tick read against the tick sequence on ARM64`.

### 2.4 VMX128 SIMD (`SIMDe` -> SSE/AVX & ARM NEON) and Floating-Point Semantics

- **VMX128 -> `SIMDe`**:
  - Xenon's custom **VMX128** ISA adds 96 extra vector registers (`v32`–`v127`) and Direct3D-specific vector instructions (e.g., 3D/4D dot products, compressed D3D vertex packing/unpacking `vpkd3d128`/`vupkd3d128`, custom permutes `vperm128`).
  - ReXGlue vendors **SIMDe** (*SIMD-Everywhere*) in `thirdparty/` to translate emitted vector intrinsics portably onto x86-64 (SSE/AVX, targeting `x86-64-v3`) and ARM64 (**NEON**). Clang's optimizer then lowers SIMDe inline wrappers directly to native NEON instructions (`fmla`, `tbl`, `rev32`, etc.).
- **FPSCR, Flush-to-Zero (FTZ/DAZ) & NaN Semantics**:
  - Xbox 360 titles rely heavily on Xenon's VMX non-Java (FTZ/DAZ) mode and specific scalar FPU rounding/masking rules governed by `FPSCR`.
  - ReXGlue manages host/guest FP parity through `PPCFPSCRRegister` and platform helpers (`fpscr.h`), mapping guest rounding modes and flush flags onto x86 `MXCSR` and ARM64 `FPCR` via `enableFlushMode()` and `disableFlushMode()`.
  - **Critical Runtime Lesson (`XHostThread::Execute`)**: ReXGlue explicitly initializes host FP state (`ctx->fpscr.InitHost()`) on **host-thread re-entry paths** (audio/GPU callbacks, kernel worker threads). Without resetting host `MXCSR`/`FPCR` on thread re-entry, host threads can inherit mismatched rounding/denormal/exception masks and diverge numerically or trap on denormals.

---

## 3. Runtime Subsystems in `rexglue-sdk`

ReXGlue packages its Xenia-derived and newly written runtime layers into clean, independently linkable CMake libraries:

| Subsystem | Repo Path(s) | Key Responsibilities & Verified Patterns |
| :--- | :--- | :--- |
| **Base & Config** | `src/base/` (`rexbase`) | Platform abstraction, build stamping, host clock/tick ordering (ARM64 seqlock/tick fix), `spdlog` logging (`<rex/logging.h>`), **CVar system (`REXCVAR` / `rex::cvar`)** with typed TOML config, late-registering CVar support, and strict precedence (**CLI flags > Env vars > TOML config > defaults**), plus Tracy profiler integration. |
| **PPC Runtime** | `src/ppc/` (`rexppc`) | `PPCContext`, register/FPSCR helpers, indirect function table lookup (`PPC_LOOKUP_FUNC`), Mach-O weak `[[clang::musttail]]` override thunks, atomic reservation helpers. |
| **Memory & Allocators** | `src/kernel/`, `src/base/` | 4GB flat guest virtual address space (`VirtualAlloc` / `mmap`) mapping Xbox 360's 512MB UMA and physical mirrors (`0xA0000000`–`0xBFFFFFFF`: 64 KB pages, `0xC0000000`–`0xDFFFFFFF`: 16 MB pages, `0xE0000000`–`0xFFFFFFFF`: 4 KB pages with `0x1000` physical offset); `VirtualHeap` and `PhysicalHeap`; **TLSF (Two-Level Segregated Fit)** $O(1)$ deterministic allocator in `GuestAllocator` and shim heap (replaced `o1heap`); OS page-protection / write-watch dirty tracking (note: custom VA reservations and fault handlers conflict with ASan). |
| **Kernel HLE & XEX2** | `src/kernel/` (`rexkernel`) | XEX2 parsing, retail/devkit decryption & decompression (LZX via `libmspack`), console-key verification (`v0.12.0`), multi-module DLL loading via `project_manifest.toml`; `xboxkrnl.exe` ordinal-based HLE exports wired via `ExportResolver` and `FunctionDispatcher`; kernel object table (`X_OBJECT_HEADER`), threading (`XThread` / `XHostThread`), events/semaphores/mutants/timers, TLS, APCs/DPCs. |
| **XAM & XBDM** | `src/xam/` (`rexxam`), `src/xbdm/` | High-level `xam.xex` dashboard services: user profiles, locale (`--user_language`), content/save management, **achievement system & toast overlays** (`v0.9.0`), system dialogs, XNet/XLive stubs; `xbdm.xex` debug monitor stubs. |
| **Graphics Plugin ABI** | `src/gpu/` (`rexgpu`), `src/xenos/`, `src/gpu/xenos/` (`rexgpu-xenos`) | **`IGraphicsSystem`** decoupled plugin interface (`rex_gpu_create`, `rex_gpu_abi_version`, `--gpu_plugin=xenos`) introduced in `v0.9.0`. Default loadable plugin **`rexgpu-xenos`** runs LLE Xenos PM4 command processor, 10MB eDRAM emulation/resolves, texture deswizzling, and runtime UCODE -> SPIR-V / DXIL translation (Vulkan/MoltenVK, D3D12, exp. D3D11). |
| **Audio (APU)** | `src/apu/` (`rexapu`) | XMA / XMA2 hardware audio context emulation and decoding (FFmpeg-backed), audio ring-buffer scheduling, **SDL3** audio backend, `apu.force_stereo` downmix cvar (`v0.12.0`). |
| **Input (HID)** | `src/hid/` (`rexhid`) | **SDL3** gamepad/keyboard/mouse backend mapping host controllers to Xbox 360 XInput packets; synchronous pad-state read handling during polls (`v0.12.0`). |
| **Filesystem (VFS)** | `src/filesystem/` | Virtual File System mounting **STFS**, **SVOD**, **GDFX (ISO)**, and host directory trees (`game:\`, `cache:\`, save containers); host file-size synchronization after writes (`v0.12.0`). |
| **UI & App Host** | `src/ui/` (`rexui`), `src/app/` (`rexapp`) | **SDL3** windowing (Cocoa `CAMetalLayerSurface` on macOS, Win32/Wayland/X11 elsewhere), Dear ImGui developer/settings/achievement overlays, and **`rex::ReXApp`** (`src/ui/rex_app.cpp`, `REX_DEFINE_APP`) exposing virtual per-title hooks: `OnPreSetup()`, `OnConfigurePaths()`, `OnPostLoadXexImage()`, `OnPreLaunchModule()`. |

---

## 4. Graphics, Platform Portability & macOS / Apple Silicon Status

### 4.1 The `IGraphicsSystem` Plugin Architecture (`v0.9.0+`)

One of ReXGlue's smartest architectural evolutions occurred in `v0.9.0`, when Xenos GPU emulation was decoupled from the core runtime into a dynamically loaded plugin (**`rexgpu-xenos`**) behind **`IGraphicsSystem`** (`rex_gpu_create`, `rex_gpu_abi_version`, selectable via `--gpu_plugin=xenos`):
- Kernel and application code **never downcast** directly to Xenos internals; all communication crosses `IGraphicsSystem`.
- Titles immediately inherit Xenia-proven LLE Xenos compatibility (PM4 ring buffer, 10MB eDRAM, tiling/resolves, runtime UCODE shader translation, CPU unclipped-draw extent estimation added in `v0.12.0`).
- Community developers can independently build drop-in high-performance renderer plugins—such as `rexgpu-regpu` (Glue2GPU)—without modifying `rexglue-sdk`.

### 4.2 macOS & Apple Silicon (`mac-arm64`) Support Status (`v0.10.0` – `v0.12.0`)

ReXGlue introduced end-to-end macOS support for both Intel (`mac-amd64`) and Apple Silicon (`mac-arm64`) in **`v0.10.0`** (August 2026) and continued maturing it through **`v0.12.0`**. Its implementation exposes **critical real-world friction points** on Apple Silicon:

1. **Vulkan Routed Through MoltenVK (Not Native Metal)**:
   - `rexgpu-xenos` runs its Vulkan backend on macOS via **MoltenVK** (`Vulkan -> SPIR-V -> SPIRV-Cross -> MSL -> Metal`), presented onto a Cocoa `CAMetalLayerSurface` obtained from SDL3's Cocoa driver.
   - To make Xenos work through MoltenVK, ReXGlue had to add multiple workarounds and maintenance burdens:
     - **Rectangle-List Topology (`D3DPT_RECTLIST`)**: Special SPIR-V generation to emulate Xenos screen-space rectangle primitives because Metal lacks a native rect-list topology.
     - **Packed 16-Bit Textures**: MoltenVK cannot natively sample several Xbox 360 packed 16-bit formats (e.g., `5_6_5`, `1_5_5_5`, `4_4_4_4`), forcing ReXGlue to fall back to RGBA8 conversion loaders.
     - **Pinned Vulkan Stack**: ReXGlue had to stage a pinned `Vulkan-Loader` + `MoltenVK` build (and added the **VMA / Vulkan Memory Allocator** component for macOS in `v0.12.0`) rather than relying on arbitrary system Vulkan installs, plus fix Vulkan present-semaphore reuse / swapchain retirement synchronization (`v0.12.0`).
     - **Legacy AMD Metal Culling Workarounds**: Disabling face culling paths on older Intel/AMD Metal drivers.
2. **Apple Silicon 16KB Host Page Size vs. Xbox 360 4KB Guest Pages**:
   - Xbox 360 allocates virtual memory in 4KB, 64KB, and 16MB pages, whereas Apple Silicon macOS enforces a **16KB (`hw.pagesize = 16384`)** hardware page size.
   - Page-protection-based writewatch (dirty tracking for GPU texture/vertex invalidation) and fine-grained 4KB guard pages suffer from **4× false-sharing granularity** when 4 guest pages share a single 16KB host page, requiring explicit `PAGE_SIZE`-aware alignment and fault handling in `VirtualHeap`/`PhysicalHeap`.
3. **Mach-O Binary Format Limitations**:
   - Lack of `__attribute__((alias(...)))` forced Darwin-specific weak `[[clang::musttail]]` thunks for `DEFINE_REX_FUNC`.
4. **ARM64 Weak Memory Ordering**:
   - Required explicit memory/instruction ordering fixes on ARM64 host tick reads (`v0.12.0`).

### 4.3 Build System, Compiler Requirements & Third-Party Dependencies

- **Build System**: **CMake 3.25+** with `CMakePresets.json` (`win-amd64`, `linux-amd64`, `mac-arm64`, `mac-amd64`) and optional Windows PowerShell helper module (`PSReX`: `rex-configure`, `rex-build`, `rex-test`).
- **Compiler & Language Standard**: Strictly enforces **C++23** (`set(CMAKE_CXX_STANDARD 23)`) and modern Clang toolchains—**Clang 20+** on Windows (`clang-cl`) / Linux (`REXGLUE_GCC_INSTALL_DIR` for `libstdc++` linking) or **AppleClang 17+ (Xcode 26+)** on macOS (with Objective-C / Objective-C++ enabled for Cocoa/Metal surface integration).
- **Key CMake Options**: `REXGLUE_BUILD_TESTS`, `REXGLUE_BUILD_PPC_TESTS`, `REXGLUE_ENABLE_TRACY` (default `ON`), `REXGLUE_ENABLE_SANITIZERS`, `REXGLUE_ENABLE_TSAN`.
- **Core Vendored Dependencies (`thirdparty/` Git submodules)**: `SIMDe`, `SDL3`, `Dear ImGui`, `spdlog` / `fmt`, TOML parser, `libmspack` (XEX LZX decompression; requires `git config core.symlinks true` on Windows), `FFmpeg` (XMA/XMA2 decoding), `Vulkan-Headers` / `Vulkan-Loader` / `MoltenVK` / `VMA`, `Tracy`, and `Catch2` (tests).

---

## 5. Comparative Architecture Synthesis for X-Metal (ReXGlue vs. Xenia Canary)

### 5.1 Architectural Comparison Matrix

| Dimension | Xenia Canary | ReXGlue SDK | Recommended **X-Metal** (macOS 27 / Metal 4.1) |
| :--- | :--- | :--- | :--- |
| **CPU Execution** | Dynamic JIT (PPC -> HIR -> x64 / A64) | Static AOT (PPC -> C++23 -> Clang `-O3`) | **Hybrid Tiered ARM64 JIT + Persistent AOT Code Cache** |
| **Boot Experience** | Turnkey (any `.xex`/ISO/GOD boots immediately) | Developer port (offline `codegen` + manifest + Clang build) | **Turnkey** (cold boot via fast JIT; warm boot via cached AOT native blocks) |
| **Self-Modifying / Dynamic Code** | Handled natively via page-fault invalidation + re-JIT | Unsupported natively (requires manual hook/override) | **Supported cleanly** (16KB-aware page watch invalidates AOT/JIT blocks and falls back to JIT) |
| **Apple Silicon W^X (`MAP_JIT`)** | Runtime `pthread_jit_write_protect_np` toggling during JIT emission | Zero `MAP_JIT` overhead (pure AOT signed Mach-O binary) | **Single warm-boot load into `MAP_JIT`, zero W^X toggles during gameplay** (AMFI/Hardened Runtime compliant under `com.apple.security.cs.allow-jit` + Library Validation; Tier 1 `MAP_JIT` toggles only for cold/SMC paths) |
| **GPU Backend on macOS** | Vulkan -> MoltenVK (fragile/incomplete on macOS) | `rexgpu-xenos` Vulkan -> MoltenVK (rect-list/16-bit texture workarounds) | **Ground-up Native Metal 4.1** (direct Xenos PM4 -> Metal 4.1, UCODE -> MSL/Metal IR, Apple Silicon TBDR tile memory for 10MB eDRAM) |
| **Shader Compilation** | Runtime UCODE -> SPIR-V/DXBC | Runtime UCODE -> SPIR-V/DXIL (LLE plugin) | **Runtime UCODE -> MSL via `MTL4Compiler` + Persistent Pipeline Harvesting (`MTL4PipelineDataSetSerializer` / `MTL4Archive`)** |
| **Runtime Modularity** | Monolithic emulator tree, legacy Windows/x86/Premake assumptions | Clean 15-target CMake SDK (`rex::*`), `IGraphicsSystem` plugin ABI, TLSF allocator, `REXCVAR` | **Modular C++23 core + Swift 6 macOS 27 UI** behind strict subsystem interfaces (`IGraphicsSystem`, `IAudioSystem`, `IVFS`) |
| **Per-Game Fixes** | Often hardcoded `title_id` branches inside core subsystems | Declarative TOML manifests, `[[midasm_hook]]`, `ReXApp` hooks, CVars | **Declarative TOML Compatibility DB** (per-title CVars, GPU quirks, known switch tables, optional binary patches) |

### 5.2 What ReXGlue SDK Does Cleaner & More Modularly Than Xenia

1. **Decoupled Library DAG & Clean Build Targets**: ReXGlue's granular CMake target hierarchy (`rex::base`, `rex::ppc`, `rex::kernel`, `rex::xam`, `rex::gpu`, `rex::apu`, `rex::hid`, etc.) with dual `add_subdirectory()` / `find_package()` aliasing enforces real module boundaries—far cleaner than Xenia's historically tightly coupled internal headers and Windows-first Premake/build scripts.
2. **True GPU Abstraction (`IGraphicsSystem`)**: Extracting `rexgpu-xenos` behind `IGraphicsSystem` (`v0.9.0`) prevents kernel and CPU code from leaking GPU implementation details. That same boundary makes headless testing (with a null or PM4-capture GPU) trivial.
3. **Modern C++23 + Minimal Legacy Cruft**: Requiring C++23 + Clang/AppleClang, standardizing on **SDL3** (for audio/HID/windowing where cross-platform), integrating **Tracy** natively, and replacing older allocators with deterministic $O(1)$ **TLSF** eliminates years of legacy Win32/X11/DirectSound/XAudio2 cruft.
4. **Structured Configuration & Override Surfaces**: ReXGlue's typed `REXCVAR` hierarchy (with late-registration support), `ReXApp` lifecycle hooks, and TOML-based `[[midasm_hook]]` / `[[switch_tables]]` keep per-game hacks cleanly separated from core emulation engines.
5. **AOT Compilation Quality**: Letting LLVM/Clang optimize whole PowerPC functions ahead-of-time unlocks cross-block register allocation, dead condition-code (`cr0`–`cr7`) elimination, constant folding, and tight ARM64 NEON lowering that a fast single-pass JIT cannot match on first execution.

### 5.3 Dynamic JIT vs. Hybrid Static-Recomp AOT Caching on Apple Silicon

**Where Dynamic JIT Is Strictly Required for X-Metal:**
- **Zero-Friction Emulation**: Users expect to open an ISO, GOD, or XBLA package and play immediately—not run a CLI recompiler, reverse-engineer jump tables in TOML, and invoke Xcode/Clang for 10 minutes.
- **Unreachable / Runtime-Computed Indirect Targets**: Titles using computed vtables, overlay loaders, or compressed runtime code segments can jump to addresses invisible to offline static scanners.
- **Self-Modifying Code (SMC) & Dynamic Modules**: Any title patching instructions in place or executing dynamically generated bytecode/thunks breaks a purely static AOT binary.

**Where a ReXGlue-Inspired Persistent AOT Cache Supercharges Apple Silicon:**
X-Metal can capture the **best of both Xenia and ReXGlue** via a **Two-Tier JIT + Persistent AOT Module Cache** (conceptually analogous to macOS Rosetta 2's AOT cache):
1. **Cold Boot — Tier 1 Fast ARM64 JIT**:
   - Decodes Xenon PPC64 -> compact HIR -> fast AArch64 emitter into `MAP_JIT` memory (`com.apple.security.cs.allow-jit` entitlement + per-thread `pthread_jit_write_protect_np`).
   - Simultaneously records **runtime-verified CFG metadata** (observed indirect `bctr`/`blr` targets, switch-table bounds, and hot function profiles) alongside static XEX2 `.pdata` tables—completely solving ReXGlue's biggest manual pain point (missing jump tables)!
2. **Background / Warm Boot — Tier 2 Optimizing AOT Cache**:
   - Once a module's hot functions (or full static `.text` image) are profiled, a background worker (leveraging Apple Silicon's abundant efficiency/performance cores) compiles validated functions through an optimizing backend (e.g., LLVM ORC/AOT or multi-pass HIR->AArch64 optimizer with cross-block register allocation, dead-CR elimination, and native NEON VMX128 lowering—without needing SIMDe C++ source round-trips) into a content-addressed on-disk **AOT binary cache** keyed by XEX SHA-256 + emulator ISA version.
   - **AMFI / Hardened Runtime Compliant Warm-Boot Loading:** On Apple Silicon macOS with Hardened Runtime + `com.apple.security.cs.allow-jit` (and *without* `com.apple.security.cs.allow-unsigned-executable-memory` or `com.apple.security.cs.disable-library-validation`), macOS forbids `mmap(..., PROT_READ|PROT_EXEC)` of unsigned on-disk cache files and blocks `dlopen` of ad-hoc-signed `.dylib`s. Therefore, X-Metal allocates a `MAP_JIT` code arena once at startup, toggles `pthread_jit_write_protect_np(0)` **once** during warm boot to copy/relocate the verified cached ARM64 blocks into `MAP_JIT` memory, flushes instruction caches via `sys_icache_invalidate()`, and flips back to `pthread_jit_write_protect_np(1)` permanently for that arena. This achieves zero cold-JIT compilation latency and **zero per-block W^X toggles during gameplay** while staying strictly within `allow-jit` + Library Validation.
3. **Transparent SMC Fallback**:
   - Executable guest pages tracked by the AOT cache remain write-protected (accounting carefully for **16KB Apple Silicon page granularity** by maintaining a 4KB sub-page dirty bitmap inside the fault handler). If a guest writes to an executable page, X-Metal invalidates only the affected functions in the function dispatch table and seamlessly falls back to Tier 1 JIT.

### 5.4 Concrete Architectural Patterns X-Metal Should Adopt from ReXGlue SDK

1. **Strict `IGraphicsSystem` Contract — Backed by Native Metal 4.1 (Zero MoltenVK)**:
   - Adopt ReXGlue's clean `IGraphicsSystem` isolation between runtime/kernel and GPU, **but reject MoltenVK**.
   - Every macOS workaround ReXGlue needed in `v0.10.0`–`v0.12.0` (rect-list SPIR-V hacks, packed 16-bit RGBA8 fallbacks, pinned `Vulkan-Loader`/`MoltenVK`, swapchain semaphore waits) disappears when translating Xenos PM4 + UCODE **directly into Metal 4.1 / MSL / Metal IR**, unlocking Apple Silicon TBDR tile memory for 10MB eDRAM resolves, native compute/mesh shaders for Xenos rect-lists/tessellation/memexport, and persistent Metal 4 pipeline caching (`MTL4Compiler`, `MTL4PipelineDataSetSerializer`, and read-only `MTL4Archive` lookup archives).
2. **Modular C++23 Core Library Topology**:
   - Mirror ReXGlue's clean CMake library decomposition (`xmetal::base`, `xmetal::ppc`, `xmetal::memory`, `xmetal::kernel`, `xmetal::xam`, `xmetal::vfs`, `xmetal::apu`, `xmetal::hid`, `xmetal::gpu`, `xmetal::gpu::metal4`), exposing a narrow C/C++23 interop facade to a native **Swift 6 / macOS 27 Liquid Glass** app shell (replacing SDL3 + ImGui for the primary macOS UX, while keeping a lightweight debug overlay option).
3. **Cache-Line-Aligned `PPCContext` + Mandatory `FPCR` Init on Every Thread Re-Entry**:
   - Adopt ReXGlue's `PPCContext` design, bumped to **`alignas(128)`** to match Apple Silicon's 128-byte cache lines and eliminate false sharing across emulated Xenon hardware threads (3 cores / 6 SMT threads).
   - Enforce `fpscr.InitHost()` on every guest thread start and host-to-guest callback re-entry (ReXGlue's `XHostThread::Execute` lesson), configuring ARM64 `FPCR` (`FZ`, `DN`, rounding mode) consistently.
4. **Explicit ARM64 Memory-Ordering Discipline**:
   - Directly apply the lesson from ReXGlue's `fix(base): order the host tick read against the tick sequence on ARM64`: pair every `CNTVCT_EL0` guest timebase read with proper `ISB` / acquire-release ordering, map PowerPC `lwarx`/`stwcx.` cleanly to ARM64 `LDAXR`/`STLXR` (or LSE `CASAL` with reservation-granule checks), and honor `sync`/`lwsync`/`isync` fences.
5. **Deterministic $O(1)$ TLSF Allocator & 16KB-First Memory Subsystem**:
   - Adopt ReXGlue's migration from legacy allocators to **TLSF** for deterministic guest/shim heap management.
   - Design X-Metal's `VirtualHeap`/`PhysicalHeap` and GPU writewatch from day one around **Apple Silicon's 16KB hardware page size** (sub-page dirty tracking / soft-dirty or hash verification for co-resident 4KB guest pages) rather than retrofitting a 4KB x86 assumption.
6. **Typed CVar System + Declarative TOML Game Profiles**:
   - Adopt ReXGlue's typed `REXCVAR` precedence model (CLI > Env > TOML > defaults, with late-registration support) and declarative per-title TOML profiles (custom CVars, GPU/eDRAM quirks, verified jump tables for AOT caching, and optional patch hooks) so core emulation code remains game-agnostic.
7. **Built-In PPC Instruction Verification Suite & Profiling Hooks**:
   - Adopt ReXGlue's `REXGLUE_BUILD_PPC_TESTS` practice early: build an automated PPC64 / VMX128 / FPSCR instruction-level differential test suite (validated against hardware/reference outputs) alongside first-class **Instruments / `os_signpost` + Tracy** telemetry hooks to catch ARM64 codegen, endianness, and NaN/FTZ regressions immediately.

---

## 6. Verified References

- **ReXGlue SDK Repository:** `https://github.com/rexglue/rexglue-sdk` (`CMakeLists.txt`, `LICENSE`, `releases` `v0.9.0`–`v0.12.0`)
- **ReXGlue Official Documentation & Wiki:** `https://rexglue.com`, `https://github.com/rexglue/rexglue-sdk/wiki`, `https://github.com/rexglue/rexglue-sdk/wiki/Contributing`
- **ReXGlue Sibling Repositories:** `https://github.com/rexglue/demo-iruka`, `https://github.com/rexglue/rexglue-media`
- **Xbox 360 Static Recompilation Lineage:** `https://github.com/hedge-dev/XenonRecomp`, `https://github.com/hedge-dev/XenosRecomp`, `https://github.com/rexdex/recompiler`, `https://github.com/xenia-canary/xenia-canary`
