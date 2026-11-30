# Xenia Canary Deep Architectural Research Report

**Target Repository:** [`xenia-canary/xenia-canary`](https://github.com/xenia-canary/xenia-canary) (primary active branch: `canary_experimental`), compared where relevant with upstream [`xenia-project/xenia`](https://github.com/xenia-project/xenia) and Apple-focused community forks (`has207/xenia-edge`, `wmarti/xenia-mac`, `xenios-jp/XeniOS`).  
**Purpose:** Architectural intelligence and lessons learned for designing **X-Metal**, a ground-up Xbox 360 emulator for modern Apple Silicon Macs running macOS 27 with Metal 4.1.

---

## Executive Summary

**Xenia Canary** is the de facto production fork of the Xenia Xbox 360 research emulator. Built in C++ around a dynamic binary translation (JIT) engine for the tri-core PowerPC Xenon CPU, a PM4/microcode-translating GPU pipeline for the ATI Xenos R500, and a High-Level Emulation (HLE) layer for the Windows-NT-derived Xbox 360 kernel, Xenia Canary diverges substantially from conservative mainline `xenia-project/xenia` through:

- An actively developed native **ARM64 (`a64`) JIT backend** powered by Fujitsu's `third_party/xbyak_aarch64`.
- Hardened PowerPC **LL/SC (`lwarx`/`stwcx.`) reservation granule** handling and multi-thread synchronization fixes.
- High-accuracy **Xenos GPU emulation**: programmable **Xenos MSAA sample positions** (`xenos_sample_positions`), D3D12 **ROV** (`render_target_path_d3d12 = "rov"`) and Vulkan **FSI** (`render_target_path_vulkan = "fsi"`) software Output-Merger paths for 10 MiB eDRAM, configurable GPU-to-CPU readbacks (`readback_resolve`), and resolution scaling (`draw_resolution_scale_x/y`) with FSR/CAS/FXAA presentation.
- A rewritten **XMA/XMA2 audio context state machine** (`use_new_decoder` / `xma_decoder = "new"`) and dedicated XMA worker threading (`use_dedicated_xma_thread`).
- Expanded OS/ecosystem subsystems: TOML game patcher (`src/xenia/patcher/`), per-game configs (`config/<TitleID>.config.toml`), `ProfileManager` (local profiles/achievements/XUIDs), compressed `.zar` disc images (`disc_zarchive_device`), and extended `xboxkrnl`/`xam` HLE coverage.

At the same time, Xenia Canary carries deep **Windows / x86-64 / discrete-GPU (D3D12/Vulkan)** assumptions—4 KB host-page expectations, OS page-fault write-watching across aliased memory views, host geometry shaders for Xenos primitive conversion, discrete CPU/GPU staging uploads/readbacks, and no native Metal/CoreAudio/GameController backends—that make porting it cleanly to Apple Silicon macOS painful. A ground-up emulator like **X-Metal** can keep Xenia's proven conceptual models (SSA HIR + late byte-swap fusion, bit-exact 10 MiB eDRAM emulation, modular HLE kernel/VFS) while redesigning memory, JIT, and GPU pipelines natively around **Apple Silicon UMA, 16 KB pages, TBDR tile memory / Raster Order Groups, and Metal Mesh Shaders**.

---

## 1. Repository & Subsystem Architecture

### 1.1 Build System & Ecosystem Lineage

- **Build Orchestration:** Xenia Canary uses a custom Python build tool (`xenia-build` / `xenia-build.py`, invoked via `xb` / `xb.bat`) paired with **Premake 5** (`premake5.lua` at root and per-module) to generate Visual Studio solutions or GNU Makefiles, build shaders (`buildshaders`), and run test targets.
- **Key `third_party/` Dependencies:** `xbyak` (x86-64 JIT assembler), `xbyak_aarch64` (Fujitsu ARM64 JIT assembler, pulled selectively on ARM64 targets), FFmpeg (XMA/XMA2 audio decoding), `mspack`/LZX (XEX2 decompression), `zarchive` (`.zar` compressed disc images), `imgui` (in-app UI/overlays), `SDL2` (cross-platform audio/HID fallback), and SPIR-V/DXC tooling.
- **Fork Landscape:**
  - `xenia-project/xenia`: Conservative upstream research repo (D3D12/Vulkan, Windows/Linux, x64-centric).
  - `xenia-canary/xenia-canary` (`canary_experimental`): Fast-moving primary fork integrating community GPU/CPU/kernel/APU/patcher/A64 advancements.
  - `has207/xenia-edge`: Experimental downstream fork of Canary exploring broader cross-platform/UI/backend changes.
  - `wmarti/xenia-mac` & `xenios-jp/XeniOS`: Community Apple Silicon / iOS / macOS forks branching off Canary/Edge to experiment with native ARM64 `MAP_JIT` and Metal rendering pipelines (with XeniOS exploring both Apple's **Metal Shader Converter** (`libmetalirconverter`, DXIL → Metal IR, via `xenios-jp/metal-shader-converter`) and the separate community open-source **`xenios-jp/spirv2air`** (SPIR-V → AIR) compiler as alternatives to SPIRV-Cross). Upstream `xenia-canary` itself does **not** ship a native macOS Metal backend.

### 1.2 `src/xenia/` Module Map

Top-level orchestration lives directly under `src/xenia/` (`emulator.h/.cc`, `memory.h/.cc`), coordinating ten core subsystem directories:

| Module | Primary Responsibility | Verified Key Files / Subdirectories |
| :--- | :--- | :--- |
| `src/xenia/app/` | Application entry points, host window lifecycle, config loading (`xenia-canary.config.toml`, per-game `config/<TitleID>.config.toml`), Discord RPC | `emulator_window.*`, platform entry points |
| `src/xenia/base/` | Cross-platform OS/hardware abstraction: virtual memory, exception handling, threading, clocks, logging, console variables (`cvar`), math/endianness | `memory.h`, `memory_win.cc`, `memory_posix.cc`, `exception_handler.h/.cc`, `threading.h`, `threading_win.cc`, `threading_posix.cc`, `cvar.h/.cc` |
| `src/xenia/cpu/` | Xenon PowerPC 64-bit dynamic binary translator (JIT): PPC decoder/frontend, SSA HIR, optimization passes, x64 & A64 backends, XEX loader, export dispatch | `ppc/`, `hir/`, `compiler/passes/`, `backend/x64/`, `backend/a64/`, `xex_module.cc`, `processor.cc`, `thread_state.cc`, `export_resolver.cc` |
| `src/xenia/gpu/` | Xenos R500 GPU emulation: ring buffer & PM4 packet command processor, register file, microcode shader translator, 10 MiB eDRAM render target cache, shared memory & texture cache, primitive processor, host API backends | `command_processor.cc`, `xenos.h`, `registers.h`, `register_file.h`, `register_table.inc`, `packet_disassembler.cc`, `ucode.h`, `shader_translator.cc`, `spirv_shader_translator.cc`, `dxbc_shader_translator.cc`, `render_target_cache.cc`, `shared_memory.cc`, `texture_cache.cc`, `texture_util.cc`, `primitive_processor.cc`, `d3d12/`, `vulkan/`, `null/` |
| `src/xenia/apu/` | Audio Processing Unit emulation: 320-context XMA/XMA2 hardware decoder (FFmpeg-backed), XAudio2 render client interface, sample conversion, audio drivers | `audio_system.cc`, `audio_driver.cc`, `xma_decoder.cc`, `xma_context.cc`, `xma_context_new.cc` / `xma_context_old.cc`, `conversion.h`, `xaudio2/`, `sdl/`, `nop/` |
| `src/xenia/kernel/` | High-Level Emulation (HLE) of Xbox 360 OS: global `KernelState`, `ObjectTable`, threads/fibers/APCs/DPCs, NT sync primitives, `xboxkrnl.exe`, `xam.xex`, `xbdm.xex`, profiles, content manager | `kernel_state.cc`, `xthread.cc`, `xobject.cc`, `xmutant.cc`, `xevent.cc`, `xsemaphore.cc`, `xtimer.cc`, `user_module.cc`, `util/xex2_info.h`, `xboxkrnl/`, `xam/`, `xbdm/` |
| `src/xenia/vfs/` | Virtual File System unifying disc images, compressed archives, STFS/XContent packages, and host directories | `virtual_file_system.h`, `devices/disc_image_device.*`, `devices/disc_zarchive_device.*`, `devices/stfs_container_device.*`, `devices/xcontent_container_device.*`, `devices/host_path_device.*` |
| `src/xenia/hid/` | Human Interface Devices & controller input abstraction | `input_system.h/.cc`, `xinput/`, `sdl/`, `winkey/`, `nop/` |
| `src/xenia/ui/` | Native window surfaces, graphics presentation, post-processing (FSR, CAS, FXAA), ImGui menus/dialogs | Windowing backends, ImGui drawer, presenter |
| `src/xenia/patcher/` | Canary-specific game patching & plugin subsystem parsing TOML patches (`patches/*.patch.toml`) to patch guest memory/code at load time | Patch loader, TOML parser, plugin hooks |

```text
                        ┌────────────────────────────────────┐
                        │       src/xenia/app/ & ui/         │
                        │ (Window, ImGui, FSR/CAS, Config)   │
                        └─────────────────┬──────────────────┘
                                          │
                        ┌─────────────────▼──────────────────┐
                        │     Emulator (src/xenia/emulator)  │
                        └──┬──────┬───────┬───────┬───────┬──┘
                           │      │       │       │       │
            ┌──────────────▼┐  ┌──▼───┐ ┌─▼────┐ ┌▼────┐ ┌▼─────┐
            │    Memory     │  │ CPU  │ │ GPU  │ │ APU │ │Kernel│
            │ (512MB UMA +  │◄─┤(PPC->│ │(PM4, │ │(XMA,│ │(HLE, │
            │  4GB Guest VA)│◄─┤ HIR->│ │Ucode,│ │FFmpg│ │XEX2, │
            │               │◄─┤x64/64│ │eDRAM)│ │48kHz│ │VFS)  │
            └───────────────┘  └──────┘ └──────┘ └─────┘ └──────┘
                                           │       │        │
                                       D3D12/VK  XA2/SDL  HID/Patcher
```

---

## 2. CPU Architecture (Xenon PPC64 → Host JIT)

### 2.1 Guest Hardware Baseline: IBM Xenon

The Xbox 360 **Xenon** CPU is a custom big-endian, in-order, tri-core symmetrical PowerPC 64-bit processor with 2-way SMT (**6 hardware threads**). Despite having 64-bit GPRs (`r0`–`r31`), retail Xbox 360 titles execute in **32-bit effective address mode** (`MSR[SF] = 0`). Its architectural state—modeled directly in `src/xenia/cpu/ppc/ppc_context.h` (`PPCContext`)—includes:

- **32 × 64-bit GPRs** (`uint64_t r[32]`): `r1` stack pointer, `r2` TOC, `r13` KPCR/TLS pointer.
- **32 × 64-bit FPRs** (`double f[32]`).
- **128 × 128-bit VMX128 vector registers** (`vec128_t v[128]`): custom Microsoft/IBM extension quadrupling standard AltiVec's 32 vector registers, adding 3D math primitives (3/4-component dot products, `D3DCOLOR` pack/unpack, half-float conversions) and operating predominantly in non-IEEE Flush-to-Zero (FTZ) mode.
- **Special/Control Registers:** `lr` (Link Register), `ctr` (Count Register), `cr0`–`cr7` (Condition Register fields), `xer` (Fixed-Point Exception Register / carry), `fpscr`, `vscr`, and reservation/lock metadata.

### 2.2 PPC Frontend & HIR Compilation Pipeline

Xenia does **not** use LLVM (to avoid multi-hundred-millisecond JIT compile stutters). Instead, it implements a fast, custom 3-stage compiler:

```text
Guest PPC Binary (.xex)
   │
   ▼  [1. Frontend: src/xenia/cpu/ppc/]
      ppc_frontend.cc -> ppc_translator.cc -> ppc_emit_{alu,fpu,altivec,control,memory}.cc
   │
   ▼  [2. Platform-Agnostic SSA HIR: src/xenia/cpu/hir/]
      hir_builder.cc, instr.cc, value.cc, block.cc, opcodes.h
   │
   ▼  [3. Optimization Passes: src/xenia/cpu/compiler/passes/]
      ControlFlowAnalysis -> ControlFlowSimplification -> ContextPromotion ->
      ConstantPropagation -> Simplification / ValueReduction ->
      DeadCodeElimination -> MemorySequenceCombination -> RegisterAllocation
   │
   ▼  [4. Host Code Generation: src/xenia/cpu/backend/{x64,a64}/]
      xbyak (x86-64)  OR  xbyak_aarch64 (ARM64)  ->  Executable Code Cache
```

- **Frontend (`src/xenia/cpu/ppc/`):** Decodes 32-bit fixed-width PowerPC instructions (`ppc_decode_data.h`, `ppc_opcode_info.h`), splits functions into basic blocks, and lowers instructions via category emitters (`ppc_emit_alu.cc`, `ppc_emit_fpu.cc`, `ppc_emit_altivec.cc`, `ppc_emit_control.cc`, `ppc_emit_memory.cc`) into HIR using `HIRBuilder`. Unit verification lives in `src/xenia/cpu/ppc/testing/` (`.s` assembly test suites driven by `ppc_testing_main.cc`).
- **HIR (`src/xenia/cpu/hir/`):** Typed, SSA-style intermediate representation (`Instr`, `Value`, `Block`) supporting scalar integer/float, 128-bit vector (`VEC128_TYPE`), guest context load/store, memory load/store, endian byte-swap, atomic exchange, and branch/call opcodes.
- **Compiler Optimization Passes (`src/xenia/cpu/compiler/passes/`):**
  1. **`ControlFlowAnalysisPass`** (`control_flow_analysis_pass.cc`) & **`ControlFlowSimplificationPass`**: Construct CFG edges and dominator trees, prune dead/redundant branches.
  2. **`ContextPromotionPass`** (`context_promotion_pass.cc`): Critical for performance—promotes repeated loads/stores of `PPCContext` slots (GPRs/FPRs/VRs/CRs) within basic blocks into SSA values kept in host registers, eliminating redundant memory round-trips (dead store stripping can be disabled with `--store_all_context_values` for debugging).
  3. **`ConstantPropagationPass`** (`constant_propagation_pass.cc`), **`SimplificationPass`**, **`ValueReductionPass`**, & **`DeadCodeEliminationPass`** (`dead_code_elimination_pass.cc`): Classic algebraic folding, strength reduction, and dead instruction removal.
  4. **`MemorySequenceCombinationPass`** (`memory_sequence_combination_pass.cc`): Intentionally runs **late** in the pipeline; matches big-endian `ByteSwap` + `Load`/`Store` sequences and fuses them into endian-swapped memory HIR operations so backends emit optimal native instructions.
  5. **`RegisterAllocationPass`** (`register_allocation_pass.cc`): Linear-scan-style lifetime tracking and host register assignment with spill slots (`AllocLocal`/`StoreLocal`).

### 2.3 Backend Architecture: x64 vs. ARM64 (`a64`) Status in Xenia Canary

- **x64 Backend (`src/xenia/cpu/backend/x64/`):** Mature primary backend built on **`third_party/xbyak`**. Components: `x64_backend.cc`, `x64_code_cache.cc` (plus `x64_code_cache_win.cc`), `x64_emitter.*`, and per-category instruction sequence emitters (`x64_seq_memory.cc`, `x64_seq_vector.cc`, etc.). Dedicates host registers to `PPCContext*` and `virtual_membase` (typically `RDI`) so guest loads compile to base+index instructions. On Windows, integrates with OS SEH unwind tables via `RtlAddGrowableFunctionTable` / `RtlGrowFunctionTable` / `RtlDeleteGrowableFunctionTable`.
- **ARM64 / A64 Backend (`src/xenia/cpu/backend/a64/`):** Contrary to outdated assumptions that Xenia is x64-only, **`xenia-canary` (`canary_experimental`) contains an actively developed native ARM64 (`a64`) JIT backend**:
  - **Assembler Choice:** Uses Fujitsu's **`third_party/xbyak_aarch64`** (pulled selectively by `xenia-build.py` on ARM64 targets). *Oaknut* was discussed early on, but `xbyak_aarch64` was chosen to mirror `xbyak`'s API style.
  - **Verified Progress in `xenia-canary`** (originating around WIP ARM64 PR `#2336` and iterated through PRs/commits on `canary_experimental`):
    - Context & Register Pool: `[A64] Dedicate x19 as backend context pointer` (`756ae7a`), `[A64] Add v8-v15 to allocatable VEC pool` (`02d2cb5`).
    - FP & VMX Semantics: `[CPU/A64] Add PPC FP state handling` (`be64fb1`), `[A64/Vector] Scope VMX FPCR in vector helpers` (`3906ff1`).
    - Vector/Memory Optimizations: `[a64] Optimize EmitD3DCOLOR constants` (`cfc1e4d`), `[a64] Optimize FlushDenormals_V128 constants` (`531c49f`), `[a64] Optimize OPCODE_RECIP constants` (`095bbbb`), `[a64] Avoid LoadV128Const scratch-memory usage` (`39706a0`), `[a64] Use LoadV128Const for OPCODE_SPLAT` (`a045586`), `[a64] Optimize mov+dup idioms into movi` (PR `#928`, `f2a90ce`), `DC ZVA` for `OPCODE_MEMSET`, bitmask immediate encoding, and MSVC-ARM64 build fixes (`#927`, `a88cd5d`).
  - **Platform Gap:** Upstream Canary's A64 backend has primarily targeted Windows-on-ARM (MSVC-ARM64) and Linux/Android; Apple Silicon macOS requirements (`MAP_JIT`, per-thread W^X toggling via `pthread_jit_write_protect_np`, 16 KB code-cache alignment) live in downstream forks (`wmarti/xenia-mac`, `xenios-jp/XeniOS`).

### 2.4 VMX128 SIMD & Big-Endian Memory Handling

- **VMX128 Register Pressure:** Xenon's 128 vector registers vastly exceed x86-64's 16 XMM registers (causing heavy spill traffic into `PPCContext::v[128]`). ARM64's **32 NEON registers (`v0`–`v31`)** cut vector register spilling roughly in half.
- **`vperm` (32-Byte Cross-Register Permute):** Heavily used by Xbox 360 games for swizzles, endian swaps, and packing. On x64 (SSE/AVX), `vperm` requires multiple `pshufb` + mask + `por` instructions; on ARM64 NEON, `TBL` natively performs a 16-byte lookup across two consecutive 128-bit registers (`vN, vN+1`) in a single instruction (when arguments are placed adjacent).
- **VMX/FPU Denormals & Rounding:** VMX128 frequently runs with non-IEEE flush-to-zero (FTZ) enabled while scalar PPC FPU uses IEEE-754. Xenia must toggle or scope MXCSR (x64) or `FPCR` (A64, e.g., commit `3906ff1`) around vector helpers without corrupting scalar FPU state.
- **Big-Endian Memory Access:** Because `MemorySequenceCombinationPass` fuses `ByteSwap` with loads/stores, x64 uses `movbe` (or `bswap`) for scalars and `pshufb` for 128-bit vectors. ARM64 lacks a single fused load-and-swap instruction, using `LDR` + `REV`/`REV32`/`REV16` (for scalars) and `REV32`/`REV64`/`TBL` (for 128-bit NEON vectors). On Apple Silicon's wide out-of-order pipelines, `LDR` + `REV` executes with near-zero throughput overhead.

### 2.5 Code Cache, Dispatch, Self-Modifying Code & Exceptions

- **Thunks & Indirection Table (`x64_code_cache.cc` / `a64_code_cache`):**
  - `HostToGuestThunk` and `GuestToHostThunk` bridge native C++ runtime/HLE calls and JIT-compiled guest code, preserving ABI callee-saved registers and stack alignment.
  - Guest indirect calls (`bctr`, `bctrl`, function pointers) and uncompiled inter-function branches dispatch through an **indirection table** indexed by guest virtual address. Uncompiled slots point to `ResolveFunctionThunk` (`EmitResolveFunctionThunk`), which calls `Processor::ResolveFunction`, JIT-compiles the target block, registers it in the code cache, and atomically patches the indirection table entry to point directly to the native host code.
  - `LookupFunction` resolves host instruction pointers back to guest functions for exception handling and debugging.
- **Self-Modifying Code (SMC) & Dynamic Overlays:** Retail XEX code sections are mostly static, but script JITs, unpacked overlays, and runtime patches do write executable memory. Xenia tracks/write-protects translated guest code pages or handles explicit range invalidations, unlinking affected blocks from lookup/indirection tables and recycling cache space so subsequent execution triggers re-translation.
- **Debug/Compat Memory Guards:** `protect_zero = true` (default) unmaps/protects guest page `0x00000000` to catch null dereferences (must be set to `false` for titles like *Saints Row (2006)* that tolerate null reads/writes on hardware); `scribble_heap = true` fills newly allocated heap pages with `0xCD` to surface or work around uninitialized memory reads (e.g., *Viva Piñata: Trouble in Paradise*).
- **Exceptions & Interrupts (`src/xenia/base/exception_handler*.cc`):** Registers platform exception handlers—Windows **VEH** (`AddVectoredExceptionHandler`) or POSIX **`SIGSEGV` (`sigaction`)**—routed through static C wrappers (`ExceptionCallbackThunk`) into `X64Backend::ExceptionCallback` / `Emulator` to intercept MMIO accesses, memory watch faults, breakpoints (`0x0F0B` / PPC `tw`/`td`), and unmapped memory faults.

### 2.6 Atomic LL/SC Reservations (`lwarx`/`ldarx` & `stwcx.`/`stdcx.`)

PowerPC uses **Load-Link / Store-Conditional (LL/SC)** on cache-line reservation granules, whereas x86-64 only provides Compare-And-Swap (`lock cmpxchg`). Naive CAS translation suffers from the **ABA problem** (a concurrent modification $A \to B \to A$ falsely succeeds) and race conditions when arbitrary guest instructions execute between `lwarx` and `stwcx.`.

Xenia Canary has significantly hardened reservation emulation in `ppc_emit_memory.cc` / `x64_seq_memory.cc`:
- Tracks reservation granules/claims per thread rather than taking a coarse global emulator lock (which caused severe multi-thread contention and livelocks in heavy titles).
- Verified Canary commits directly addressing real-world multi-thread hangs and fault races:
  - `[x64] Hold the reservation granule while stwcx. stores` (commit `28bc50d`) — ensures no concurrent writer can slip in during the conditional store window.
  - `[CPU] Release a stwcx. granule claim when its store faults` (commit `11689d2`) — guarantees page faults during `stwcx.` clean up the granule claim instead of deadlocking other threads permanently.
- **Key ARM64 subtlety:** Although ARM64 has native `LDAXR`/`STLXR` instructions, guest PowerPC code can execute arbitrary instructions (including branches, spills, or other loads/stores) between `lwarx` and `stwcx.`, which breaks ARM64's fragile local exclusive monitor and can cause permanent livelock. Thus ARM64 emulators must still use either a software reservation-granule protocol or pattern-matched fast-path **FEAT_LSE** (`CASAL`/`LDADDAL`) for recognized short atomic read-modify-write idioms.

---

## 3. Memory Architecture & the 16 KB Apple Silicon Challenge

### 3.1 Xbox 360 512 MiB UMA Virtual Address Map

The Xbox 360 has **512 MiB of unified GDDR3 RAM** shared between Xenon and Xenos, exposed through a fixed 32-bit guest virtual address space modeled in `src/xenia/memory.h`, `src/xenia/memory.cc`, and `src/xenia/kernel/xboxkrnl/xboxkrnl_memory.cc`:

| Guest Virtual Range | Size | Backing / Page Granularity | Xenia Heap Class & Role |
| :--- | :--- | :--- | :--- |
| `0x00000000–0x3FFFFFFF` | 1 GiB | Virtual, **4 KB** pages | `VirtualHeap` — general user-space virtual allocations (`NtAllocateVirtualMemory`) |
| `0x40000000–0x7FFFFFFF` | 1 GiB | Virtual, **64 KB** pages (+ high MMIO windows) | `VirtualHeap` — large-page virtual allocations; upper region hosts hardware MMIO (e.g., XMA registers at `0x7FEA0000`, GPU regs) |
| `0x80000000–0x9FFFFFFF` | 512 MiB | Virtual, **4 KB / 64 KB** pages | Title XEX image (`0x82000000` typical), system/kernel/encrypted regions (`0x80000000`/`0x90000000`) |
| `0xA0000000–0xBFFFFFFF` | 512 MiB | **Physical mirror**, **64 KB** pages | `PhysicalHeap` — maps directly to physical `0x00000000–0x1FFFFFFF` (`X_MEM_LARGE_PAGES`) |
| `0xC0000000–0xDFFFFFFF` | 512 MiB | **Physical mirror**, **16 MB** large pages | `PhysicalHeap` — aliased physical view (`X_MEM_16MB_PAGES`) mapping to physical `0x00000000–0x1FFFFFFF` for large GPU/asset buffers |
| `0xE0000000–0xFFFFFFFF` | 512 MiB − 4 KB | **Physical mirror**, **4 KB** pages (**`+0x1000` physical offset**) | `PhysicalHeap` — aliased physical view where guest `0xE0000000` maps to physical **`0x00001000`** (shifted by +4 KB relative to `0xA0000000`/`0xC0000000`), alongside GPU/MMIO regions |

### 3.2 Host Mapping, Heap Hierarchy & Dirty-Page Tracking

- **Fixed-Offset 64-bit Host Reservation:** `Memory` reserves contiguous 4 GiB host virtual windows—`virtual_membase` (defaulting to `0x100000000`) and `physical_membase` (defaulting to `0x200000000`, shifted dynamically if occupied)—via `src/xenia/base/memory_win.cc` / `memory_posix.cc`. JIT-compiled code converts 32-bit guest addresses to 64-bit host pointers with a single base+offset addition (plus the `+0x1000` adjustment for the `0xE0000000` range), avoiding a software TLB lookup on every load/store.
- **Zero-Copy Physical Aliasing & the `0xE0000000` `+0x1000` Offset Quirk:** To make writes across `0xA0000000`, `0xC0000000`, `0xE0000000`, and `physical_membase` instantaneously coherent, Xenia creates a single 512 MiB OS shared-memory / file-mapping object (`CreateFileMapping` + `MapViewOfFileEx` on Windows; `shm_open` + `mmap` on POSIX) and maps multiple views onto the same backing pages. However, because Windows enforces **64 KB** view-mapping granularity (`MapViewOfFileEx`), Xenia **cannot** directly map `0xE0000000` to backing offset `0x1000`; instead it maps the `0xE0000000` host view at a 64 KB-aligned boundary and compensates with a **`+0x1000` host offset adjustment** in JIT/runtime translation whenever guest addresses fall in `0xE0000000–0xFFFFFFFF`.
- **Heap Hierarchy:** `BaseHeap` manages page allocation bitmaps, `Alloc`/`AllocFixed`, protection flags, and `page_size()`, subclassed into `VirtualHeap` and `PhysicalHeap` (queried by `LookupHeap(0xA0000000)` / `0xC0000000` / `0xE0000000` in `xboxkrnl_memory.cc`). Kernel allocations round up to guest page size (`4 * 1024`, `64 * 1024`, or `16 * 1024 * 1024` depending on `X_MEM_LARGE_PAGES` / `X_MEM_16MB_PAGES`), and thread stacks in `xthread.cc` reserve guard pages sized to `heap->page_size()`.
- **Dirty-Page / Write-Watch Tracking (`src/xenia/gpu/shared_memory.cc`):** Because discrete PC GPUs cannot directly read host CPU RAM over PCIe without explicit copies, `SharedMemory` mirrors guest physical pages into a host GPU buffer and tracks CPU modifications via **OS page-protection traps**:
  - Watched guest physical pages are marked read-only (`VirtualProtect` / `mprotect`).
  - When guest CPU code writes to a watched page, the host traps via **VEH** (`STATUS_ACCESS_VIOLATION` on Windows) or **`SIGSEGV`** (POSIX), marks the range dirty in `SharedMemory` (so the GPU backend re-uploads changed ranges before the next draw), and restores write access.
  - *Note on Win32 `MEM_WRITE_WATCH`:* While Win32 offers `GetWriteWatch` for `MEM_PRIVATE` allocations, `MEM_WRITE_WATCH` cannot be applied to `MapViewOfFileEx` multi-view shared mappings—forcing Xenia's aliased physical memory to rely on page-fault write-protection across mirrors.

### 3.3 The 16 KB Host Page vs. 4 KB Guest Page Problem on Apple Silicon macOS

Apple Silicon hardware and the macOS XNU kernel strictly enforce a **16 KB (`16,384`-byte) page size**, whereas Xbox 360 guest code assumes **4 KB (`4,096`-byte)** granularity for virtual heaps (`0x00000000`), XEX sections, stack guards, and the `0xE0000000` physical mirror. **Every single Apple Silicon host page encompasses four 4 KB guest pages.**

This creates five concrete architectural hazards when porting Xenia-style memory management to macOS:

1. **False-Sharing Fault Storms in Page-Fault Write-Watching:** Calling `mprotect(..., PROT_READ)` to watch a 4 KB guest texture page silently write-protects the 3 adjacent 4 KB guest pages sharing that 16 KB host page. If a game places a frequently written CPU structure (vertex ring buffer, animation scratchpad, or heap object) next to a GPU texture on a 4 KB boundary, every CPU write triggers a kernel `SIGSEGV`/Mach-exception round-trip (~thousands of cycles), cratering performance.
2. **Sub-16 KB Alignment Failures (`mmap` / `mach_vm_remap`):** `NtAllocateVirtualMemory`, `MmAllocatePhysicalMemoryEx`, and `AllocFixed` frequently request 4 KB, 8 KB, or 12 KB alignments. On macOS, `mmap`, `mprotect`, and `mach_vm_remap` fail or silently expand to 16 KB boundaries—breaking fine-grained protection (e.g., an executable 4 KB XEX code page adjacent to a writable 4 KB `.data` page, or a 4 KB thread stack guard page).
3. **Zero-Page Guard Over-Protection:** `protect_zero = true` on a 16 KB host protects `0x00000000–0x00003FFF` (16 KB) instead of `0x00000000–0x00000FFF` (4 KB), risking false faults if a title maps or probes `0x1000–0x3FFF`.
4. **Physical Mirror Aliasing Alignment & the `0xE0000000` `+0x1000` Offset:** While the `0xA0000000` (64 KB) and `0xC0000000` (16 MB) mirrors start at physical `0x00000000` and alias cleanly onto 512 MiB backing RAM via `mach_vm_remap` (16 KB-aligned!), **`0xE0000000` maps to physical `0x00001000` (`+0x1000`)**, which is **not 16 KB aligned**. Consequently, `mach_vm_remap` cannot map `0xE0000000` directly to `physical_backing + 0x1000` on Apple Silicon; just as Xenia works around Windows's 64 KB `MapViewOfFileEx` granularity, macOS must handle the `+0x1000` offset in JIT/runtime address translation (and similarly cannot use raw kernel VM aliasing for arbitrary 4 KB-aligned partial physical remappings).
5. **`MAP_JIT` & Hardened Runtime W^X:** macOS Apple Silicon forbids simultaneous `PROT_READ | PROT_WRITE | PROT_EXEC` pages without `MAP_JIT` (which requires the `com.apple.security.cs.allow-jit` entitlement). JIT emission requires per-thread `pthread_jit_write_protect_np(false)` -> write -> `pthread_jit_write_protect_np(true)` -> `sys_icache_invalidate()`, and all JIT region management must respect 16 KB page alignment. (This is one reason early Rosetta 2 x86_64 builds of `wmarti/xenia-mac` booted more games initially than early native ARM64 builds, before native memory/JIT handling matured.)

---

## 4. GPU Architecture (Xenos R500)

### 4.1 Command Processor, Ring Buffer & Register State

- **Command Processor (`src/xenia/gpu/command_processor.cc`):** Runs a dedicated GPU command-processing loop reading 32-bit big-endian words from the guest ring buffer (configured via register writes to `CP_RB_BASE`, `CP_RB_RPTR`, `CP_RB_WPTR`), following indirect command buffers (`PM4_INDIRECT_BUFFER`) written by guest D3D9 command-buffer builders.
- **PM4 Packet Stream (`src/xenia/gpu/xenos.h`, `src/xenia/gpu/packet_disassembler.cc`):**
  - **Type 0 packets:** Bulk sequential writes into the GPU register file.
  - **Type 2 packets:** NOP / filler padding.
  - **Type 3 packets:** Structured command opcodes (`PM4_ME_INIT`, `PM4_DRAW_INDX`, `PM4_DRAW_INDX_2`, `PM4_INDIRECT_BUFFER`, `PM4_EVENT_WRITE`, `PM4_WAIT_REG_MEM`, `PM4_MEM_WRITE`, `PM4_SET_CONSTANT`, `PM4_REG_RMW`, etc.).
- **Register File (`src/xenia/gpu/registers.h`, `register_file.h`, `register_table.inc`):** Mirrors the complete Xenos MMIO register state—float/bool/loop shader constants, vertex & texture fetch constants, viewport/scissor/clip state, RB (Render Backend) surface/blend/depth/stencil/resolve configs, and shader microcode bindings.

### 4.2 Shader Microcode (UCODE) & Translation

The Xenos R500 introduced the first mainstream **unified shader architecture** (precursor to ATI TeraScale / Qualcomm Adreno), executing proprietary binary microcode (`ucode`) defined in `src/xenia/gpu/ucode.h` and translated by `src/xenia/gpu/shader_translator.cc` into backend-specific bytecode (`dxbc_shader_translator.cc` for D3D12, `spirv_shader_translator.cc` for Vulkan):

- **Decoupled Control Flow (`CF_OPCODE`):** Control flow instructions live in a separate stream from ALU and Fetch clauses. During `AnalyzeUcode()`, the translator parses `kExec` / `kExecPred` (execute ALU/fetch clause), `kCondJmp` / `kCondCall` (predicated jumps/subroutines), `kLoopStart` / `kLoopEnd` (hardware loop counters), and `kAlloc` (allocate position, interpolators, pixel color, or memexport buffers), reconstructing structured control flow (`if`/`else`, `while`/`switch`) required by modern SPIR-V/DXBC/MSL compilers.
- **Dual-Issue ALU Clauses:** Each ALU slot packs a 4-component vector op plus a scalar op, with input modifiers (negate, abs, swizzle), output saturate, and per-instruction predication.
- **Programmable Vertex Fetch (`vfetch`):** Xenos has **no fixed-function vertex input assembly**; vertex shaders explicitly execute `vfetch` (full and mini) instructions referencing vertex fetch constants (base address in guest physical RAM, stride, format, endianness). Xenia binds guest `SharedMemory` as a raw byte-address buffer (`ByteAddressBuffer` / SSBO) and translates `vfetch` into manual address calculation, endian swapping, and format unpacking in the vertex shader!
- **Texture Fetch (`tfetch`):** Supports 1D, 2D, 3D, and Cube sampling, explicit LOD/gradients, `getCompTexLOD` (`kGetTextureComputedLod`), border colors, custom channel swizzles, signed/unsigned format interpretation, and fetch-time format overrides.
- **Memory Export (`memexport`):** A distinctive Xenos feature (`alloc export`, export address register `eA`, export payload registers `eM0`–`eM4`) allowing vertex or pixel shaders to scatter-write arbitrary formatted records directly back to guest physical RAM (used for GPU skinning, particle simulation, and cloth/physics). Xenia translates `memexport` to UAV/SSBO writes into `SharedMemory`, requiring memory barriers and (when read by the CPU) GPU-to-CPU readbacks.
- **Hardware Tessellation:** Xenos supports fixed-function continuous, discrete, and adaptive tessellation over line, triangle, and quad patches (with vertex shaders acting as domain evaluation shaders). Xenia tracks this via `HostVertexShaderType` and maps patches to host hull/domain shaders (or alternative vertex/compute pathways where host APIs differ).
- **Primitive Conversion (`src/xenia/gpu/primitive_processor.cc`):** Xenos supports legacy/console-specific topologies including **`kRectangleList`** (3 vertices defining an axis-aligned/parallelogram screen quad—ubiquitous for UI, post-processing, and shadow passes), **`kQuadList`**, **`kPointList`** (sized point sprites), **`kTriangleFan`**, and **`kLineLoop`**. **Crucially, Xenos itself has NO programmable geometry shader stage**; Xenia relies on **host geometry shaders** (`PipelineGeometryShader::kRectangleList`, `PipelineGeometryShader::kQuadList`, point-sprite expansion) or index conversion on D3D12/Vulkan solely to emulate these Xenos topologies.

### 4.3 The 10 MiB eDRAM, Custom Formats & Resolve Pipeline

Xenos attaches **10 MiB of embedded DRAM (eDRAM)** directly on-package with dedicated logic for 4× MSAA, alpha blending, and Z/stencil testing. Games routinely alias and reinterpret the exact same eDRAM tiles across passes (e.g., rendering HDR color, clearing via color writes, reinterpreting depth tiles as `8_8_8_8` color for post-processing, or tiling 720p/1080p frames in multiple predicated slices when the framebuffer exceeds 10 MiB):

- **Exact eDRAM Tile Geometry:**
  - Total capacity: **2,048 tiles × 5,120 bytes/tile = 10,485,760 bytes (10 MiB)**.
  - Tile unit: **80 × 16 MSAA samples** at 32 bits per sample (64 bpp formats halve horizontal pixel coverage per tile).
  - Effective pixel dimensions per 32 bpp tile: **1× = 80×16 px**, **2× MSAA = 80×8 px**, **4× MSAA = 40×8 px**.
  - **Depth/Stencil Column Swap:** Inside every depth/stencil tile, Xenos hardware swaps **sample columns 0–39 and 40–79** relative to color tiles. Games that reinterpret depth buffers as color textures (or vice versa) depend on this exact swizzle.
- **Exotic Xenos Surface Formats (`src/xenia/gpu/xenos.h`):**
  - **7e3 / FP10 (`k_2_10_10_10_FLOAT` / `D3DFMT_A2B10G10R10F_EDRAM`):** Packed 32-bit HDR color with 2-bit alpha and three unsigned 10-bit floats (**7-bit mantissa, 3-bit exponent**, range `[0.0, 31.875]`, converted via `Float7e3To32`). Heavily used in Unreal Engine 3 HDR/bloom/vignette pipelines; approximating it with `R11G11B10F` or `RGBA16F` without matching exponent bias and clamping causes blown-out highlights and blending glitches.
  - **20e4 Floating-Point Depth (`k_24_8_FLOAT`):** 24-bit unsigned float depth (**20-bit mantissa, 4-bit exponent**, range `[0, 2)`) + 8-bit stencil (`Float20e4To32`, `Float32To20e4`), paired with **reversed-Z** (`1.0` near → `0.0` far) to prevent distant Z-fighting.
  - **PWL (Piecewise Linear) Gamma:** Hardware gamma-encoded blending/resolve curves (`k_8_8_8_8_AS_16_16_16_16`, `k_2_10_10_10_AS_16_16_16_16`, etc.) that differ subtly from standard sRGB.
  - **Programmable Xenos MSAA Sample Positions:** Xenos sample coordinates differ from D3D11/12 standard patterns; Canary's `xenos_sample_positions = true` enables programmable sample positions to eliminate shadow acne and UE3 black-grid artifacts (e.g., *Gears of War*, *Mass Effect*, *TNA iMPACT!*).
- **eDRAM Resolve & Readbacks:** A Xenos `resolve` command copies/downsamples/format-converts a rectangle of eDRAM tiles into tiled or linear textures in 512 MiB main RAM (optionally clearing eDRAM simultaneously). When games read resolved surfaces on the CPU (e.g., *Forza*, *Fable II* thumbnails/reflection maps), Canary exposes `readback_resolve` (`none`, `fast`, `full` — formerly `d3d12_readback_resolve`) to trade frame-time stalls for accuracy.
- **Xenia's Dual Render Target Cache Architecture (`render_target_cache.cc`, `d3d12_render_target_cache.cc`, `vulkan_render_target_cache.cc`):**
  1. **Host Render Targets (`rtv` in D3D12 / `fbo` in Vulkan):** Uses native hardware render targets and fixed-function OM blending. Fast, but requires expensive copy-on-alias transfers when games reinterpret eDRAM regions and loses bit-exactness on `7e3`, `20e4`, depth column swaps, and PWL gamma.
  2. **Software Output Merger via ROV / FSI (`rov` in D3D12 / `fsi` in Vulkan `VK_EXT_fragment_shader_interlock`):** Allocates a single **10 MiB UAV/SSBO** representing raw eDRAM tiles. Pixel shaders enter a rasterizer-ordered critical section and manually perform depth/stencil testing, 80×16 tile addressing (including depth column swap), `7e3`/`20e4`/PWL math, and alpha blending in shader code. Eliminates alias copies and achieves near-perfect fidelity (critical for *Red Dead Redemption*, *PGR4*, and resolution scaling), at the cost of heavy overdraw serialization and GPU bandwidth pressure on discrete GPUs.

### 4.4 Texture Swizzling, Formats & Caching

- **`src/xenia/gpu/texture_util.cc` & `texture_cache.cc`:** Xenos stores 2D textures in **32×32 macro-tiled** layouts (`TiledOffset2DOuter`, `TiledOffset2DInner`), with per-surface big-endian swap modes (`Endian::kNone`, `k8in16`, `k8in32`, `k16in32`) and Xbox-specific compressed formats such as **`CTX1`** (ATI 2-channel 64-bit/block normal map format) and **`DXN`** (BC5/3Dc).
- Xenia untiles and format-converts textures on the host GPU using **compute shaders** reading directly out of `SharedMemory`, caching host texture views keyed by physical address, dimensions, format, and pitch, and invalidating them when `SharedMemory` detects CPU writes (with `clear_memory_page_state = true` available in Canary as a workaround for engines like Yuke's that trigger stale-page mesh/texture corruption).

### 4.5 D3D12 vs. Vulkan vs. MoltenVK & Native Metal Pain Points

- **Upstream Status:** D3D12 (`src/xenia/gpu/d3d12/`) is Canary's primary, most complete backend; Vulkan (`src/xenia/gpu/vulkan/`) lags slightly behind in edge-case stability/features. Both rely on persistent pipeline caches (`d3d12_pipeline_cache`, `vulkan_pipeline_cache`). Upstream `xenia-canary` has **no native Metal backend**.
- **Why MoltenVK Fails Xenia Badly on macOS:**
  1. **No Geometry Shaders:** Metal has **no geometry shader stage**; Xenia's host geometry shaders for `kRectangleList`, `kQuadList`, and point sprites cannot map 1:1 through MoltenVK, breaking UI/post-processing/particles unless rewritten to compute/mesh/vertex expansion.
  2. **Fragment Shader Interlock / ROV Friction:** While Apple Silicon Metal natively supports **Raster Order Groups (`[[raster_order_group(n)]]`)** (Apple GPU Family 4 / A11 / M1+), mapping Vulkan `SPV_EXT_fragment_shader_interlock` through MoltenVK + SPIRV-Cross has historically been incomplete or fragile, forcing fallback to lower-accuracy `fbo` paths.
  3. **Tessellation Model Mismatch:** Metal's compute-driven tessellation factor / post-tessellation vertex function model differs structurally from Vulkan/D3D12 hull+domain pipelines, causing translation hoops and overhead in MoltenVK.
  4. **Shader Translation Bottlenecks:** Community forks (`wmarti/xenia-mac`, `xenios-jp/XeniOS`) hit severe syntax, feature, and compile-time walls translating Xenia's complex SPIR-V shaders via SPIRV-Cross into text MSL. To work around SPIRV-Cross limitations, XeniOS explored two distinct alternatives: Apple's **Metal Shader Converter (`libmetalirconverter`)**—which translates **DXIL → Metal IR** (explored via `xenios-jp/metal-shader-converter`)—and the separate community open-source **`xenios-jp/spirv2air`** compiler, which translates **SPIR-V → AIR** directly, while still wrestling with eDRAM resolve accuracy and synchronization fences.

---

## 5. Kernel HLE & OS Services

### 5.1 XEX2 Executable Loader

Implemented across `src/xenia/cpu/xex_module.cc`, `src/xenia/kernel/util/xex2_info.h`, and `src/xenia/kernel/user_module.cc`:

- **Container Structure:** XEX2 wraps a PowerPC PE image inside a signed, encrypted, and usually compressed container with a `XEX2` magic header, security info block, and optional header directory (Execution ID / Title ID / Media ID, entry point, base load address, default thread stack size, import libraries, TLS info, ratings/region flags).
- **Decryption (Retail vs. Devkit):** Xenia decrypts the per-title AES-128-CBC session key (and encrypted image blocks) using hardcoded symmetric master keys (`xe_xex2_retail_key` vs. `xe_xex2_devkit_key`, implemented via `rijndael-alg-fst.c`), automatically handling retail, devkit, and unencrypted homebrew binaries.
- **Decompression:** Supports raw, basic (zero-filled block), and **Microsoft LZX** block-compressed XEX images (decompressed via `mspack`/LZX helpers into guest RAM before relocation and code discovery).
- **Ordinal-Based Dynamic Linking:** Xbox 360 modules import kernel and DLL exports by **numeric ordinal** (`xex2_import_library`). During load, `UserModule` / `ExportResolver` walks import tables, resolves each `(library, ordinal)` against HLE kernel exports (`xboxkrnl.exe`, `xam.xex`, `xbdm.xex`) or loaded user DLLs (`GetProcAddressByOrdinal`), and patches guest thunk slots/variables directly to HLE C++ dispatch entries.

### 5.2 HLE OS Modules (`src/xenia/kernel/`)

- **`xboxkrnl/` (`xboxkrnl.exe`):** Core Windows-NT-derived microkernel exports:
  - Memory (`xboxkrnl_memory.cc`): `NtAllocateVirtualMemory`, `NtFreeVirtualMemory`, `MmAllocatePhysicalMemoryEx`, `MmFreePhysicalMemory`, `MmGetPhysicalAddress`, `MmQueryStatistics`, plus Canary additions such as `NtAllocateEncryptedMemory`.
  - Threading & Sync (`xboxkrnl_threading.cc`): `ExCreateThread`, `KeWaitForSingleObject`/`MultipleObjects`, `KeDelayExecutionThread`, `KeSetAffinityThread`, `KeInsertQueueApc`, `KeInsertQueueDpc`, spinlocks, critical sections.
  - Video (`xboxkrnl_video.cc`): `VdInitializeEngines`, `VdInitializeRingBuffer`, `VdSwap`, `VdGetCurrentDisplayMode`, interrupt callbacks.
  - System Config (`xboxkrnl_xconfig.cc`): Hardware/region/language/AV settings (`ExGetXConfigSetting`), crypto (`XeCrypt*`), IO (`NtCreateFile`, `NtReadFile`, `NtWriteFile`), audio client registration (`XAudioRegisterRenderDriverClient`).
- **`xam/` (`xam.xex` — Xbox Application Manager):** Dashboard & platform services:
  - `xam_user.cc` + `ProfileManager`: Local user profiles, XUIDs, sign-in state (up to 4 local players), achievements, gamerpics, profile settings/GPD storage.
  - `xam_content.cc` + `ContentManager`: Mounting save games, DLC, title updates, XBLA licenses, and content enumeration.
  - `xam_net.cc`: Winsock-like Xbox sockets (`XNet*`), system-link/session stubs, and community Netplay/tunneling hooks (e.g., XLink Kai / custom netplay branches built atop Canary).
  - System UI notifications, message boxes, keyboard dialogs (rendered via ImGui).
- **`xbdm/` (`xbdm.xex`):** Xbox Debug Monitor stubs allowing devkit-instrumented titles to boot cleanly without crashing on debug telemetry exports.

### 5.3 Threading, Fibers, APC/DPC, TLS & Synchronization

- **Guest-to-Host Threading (`src/xenia/kernel/xthread.cc`, `kernel_state.cc`):** Each guest `XThread` maps **1:1 to a native host OS thread**. Xenia allocates guest-visible NT structures—**`KPCR`** (Kernel Processor Control Region) and **`KTHREAD`**—in guest RAM, pointing PPC register **`r13`** to the thread's KPCR/TLS block so inline guest code reading `r13`-relative offsets (TLS slots, thread ID, IRQL/current thread) works without kernel traps.
- **APC & DPC Delivery:** `XThread` maintains guest Asynchronous Procedure Call (`KeInsertQueueApc`) queues processed during alertable waits (`KeWaitFor*` with `Alertable = TRUE`, `NtYieldExecution`, `KeDelayExecutionThread`) and Deferred Procedure Call (DPC) queues used by timers, GPU VdSwap notifications, and audio/IO completions.
- **Handle Table & Waitable Objects (`xobject.cc`):** `KernelState` owns an `ObjectTable` mapping 32-bit NT handles to ref-counted `XObject` instances:
  - `XMutant` (`xmutant.cc` — recursive ownership mutex `KMUTANT`)
  - `XEvent` (`xevent.cc` — manual/auto-reset `KEVENT`)
  - `XSemaphore` (`xsemaphore.cc` — counting `KSEMAPHORE`)
  - `XTimer` (`xtimer.cc` — waitable `KTIMER`)
  - `XFile`, `XModule`, `XThread`, `XNotifyListener`.

### 5.4 Virtual File System (`src/xenia/vfs/`)

`VirtualFileSystem` mounts Xbox 360 NT device paths (`\Device\Cdrom0` / `game:`, `\Device\Harddisk0\Partition1`, `cache:`, `content:`) onto modular `Device` drivers under `src/xenia/vfs/devices/`:

- **`disc_image_device.*`**: Standard uncompressed **GDFX** (`.iso` / XISO) 2 KB-sector Xbox 360 disc images.
- **`disc_zarchive_device.*`**: Canary-added **ZArchive (`.zar`)** Zstandard-compressed random-access block archives, dramatically shrinking disc dumps while mounting transparently.
- **`stfs_container_device.*`**: **STFS** (Secure Transacted File System) packages for XBLA titles, DLC, title updates, and gamer profiles.
- **`xcontent_container_device.*`**: Multi-file **XContent** / **GOD** (Games on Demand) / **SVOD** container volumes.
- **`host_path_device.*`**: Direct pass-through to unpacked host directories, save data folders, and title update overlays.
- Companion CLI utility **`xenia-vfs-dump`** exercises the same device layer offline for extracting packages and verifying container parsing.

---

## 6. Audio (APU) & Input (HID)

### 6.1 APU & XMA/XMA2 Hardware Emulation (`src/xenia/apu/`)

- **Xbox 360 Hardware Model:** The southbridge/APU exposes **320 hardware XMA decoding contexts** (each described by a 64-byte context block in guest RAM, controlled via MMIO registers at `0x7FEA0000`) plus a 48 kHz 6-channel (5.1) float PCM mix output driven by **256-sample (~5.33 ms) render frames**. Guest audio middleware (**XAudio2** / **XACT**, compiled directly into game XEXs) registers a guest callback via `XAudioRegisterRenderDriverClient`, mixes voices on the Xenon CPU, and submits compressed XMA/XMA2 buffers to the hardware XMA contexts.
- **XMA/XMA2 Bitstream & Decoder Architecture (`xma_decoder.cc`, `xma_context.cc`, `xma_context_new.cc` / `xma_context_old.cc`):**
  - XMA/XMA2 streams consist of **2,048-byte packets** holding 15-bit-length-prefixed WMA-Pro-derived frames of **512 samples** (frames frequently straddle 2 KB packet boundaries, with complex bit-offset loop-start/loop-end and subframe-skip rules).
  - Xenia delegates raw frame decompression to **FFmpeg's XMA2 decoder**, wrapped in Xenia's hardware context state machine (`XmaDecoder` / `XmaContext`).
  - **Xenia Canary Improvements:** Mainline's original XMA context implementation suffered from packet-straddling bugs, loop-end truncation, lock contention, and permanent audio muting in demanding titles (*Forza Horizon*, *Crackdown*, *Ninja Gaiden 2*). Canary introduced a rewritten context decoder (**`use_new_decoder = true`** / **`xma_decoder = "new"`**, alongside `master`, `old`, `fake`), dedicated worker threading (**`use_dedicated_xma_thread`**), and queue-depth clamping (**`apu_max_queued_frames`**) to bound latency and prevent recursive lock stalls.
- **Host Output Drivers:** `AudioSystem` / `AudioDriver` (`conversion.h` for sample/channel conversion) dispatches to **`xaudio2/`** (Windows primary), **`sdl/`** (cross-platform SDL2 fallback), or **`nop/`**. Upstream `xenia-canary` has **no native CoreAudio / AudioToolbox backend**.

### 6.2 Input / HID (`src/xenia/hid/`)

- **`InputSystem` (`src/xenia/hid/input_system.h/.cc`):** Polls up to 4 virtual Xbox 360 controllers (buttons, triggers, sticks, rumble/vibration, keystroke queries for `XamInputGetState` / `XamInputSetState`).
- **Drivers (`[HID] hid = "any"`):**
  - `xinput/`: Native Windows XInput driver (primary).
  - `sdl/`: Cross-platform SDL2 GameController driver (DualSense, DualShock, Switch Pro, generic pads).
  - `winkey/`: Windows-specific keyboard-to-gamepad mapper.
  - `nop/`: Null input driver.
- Upstream `xenia-canary` has **no native Apple `GameController.framework` (`GCController`) backend**.

---

## 7. Key Lessons & Pitfalls for X-Metal (macOS 27 / Metal 4.1 / Apple Silicon)

### 7.1 What Xenia Canary Got Right (Preserve in X-Metal)

1. **Fast Custom SSA HIR Instead of LLVM:** Keeping JIT compilation sub-millisecond per function via a compact custom HIR with targeted passes (`ContextPromotionPass`, late `MemorySequenceCombinationPass`, fast register allocation) avoids unbearable in-game compile stutters.
2. **Indirection-Table Lazy Compilation:** Mapping guest code addresses through a flat indirection table defaulting to a `ResolveFunction` thunk yields fast indirect branches (`bctr`/`bctrl`) without expensive hash-table lookups on every call.
3. **Bit-Exact 10 MiB eDRAM Emulation Model:** Xenia proved that approximate fixed-function render targets alone cannot accurately emulate Xenos's aggressive eDRAM aliasing, `7e3` FP10 HDR, `20e4` reversed-Z depth, depth column swaps, and PWL gamma. Exact math + tile-aware emulation is mandatory for high compatibility.
4. **Hardened LL/SC Reservation Granule Semantics:** Holding the reservation granule across `stwcx.` and releasing on fault (`28bc50d`, `11689d2`) prevents elusive multi-thread hangs in late-generation 6-thread titles.
5. **Clean HLE Kernel / VFS / Patcher Architecture:** Separating `xboxkrnl`, `xam`, `xbdm`, modular VFS devices (definitely support **`.zar` ZArchive**, GDFX `.iso`, STFS, XContent/GOD, and host directories from day one), per-game TOML configs, and a rewritten 320-context XMA state machine are battle-tested wins.

### 7.2 Where Legacy Windows / x86 / D3D12 / Vulkan Assumptions Hurt macOS & Apple Silicon

| Legacy Xenia Assumption | Impact on Apple Silicon macOS |
| :--- | :--- |
| **4 KB host page size everywhere** (`VirtualProtect`/`mprotect` for GPU write-watch, guard pages, XEX sections) | **16 KB false-sharing fault storms**, broken sub-16 KB protection boundaries, over-protected zero page (`0x0000–0x3FFF`). |
| **Discrete GPU split memory** (staging uploads into GPU `SharedMemory` + expensive `readback_resolve` downloads over PCIe) | Wastes bandwidth, duplicates 512 MiB of RAM, and causes CPU/GPU synchronization stalls on hardware that already has **true zero-copy UMA**. |
| **Host Geometry Shaders** for `kRectangleList`, `kQuadList`, point sprites | **Unsupported in Metal and MoltenVK**—forces fragile fallback hacks or broken UI/post-processing. |
| **SPIR-V → MoltenVK / SPIRV-Cross translation layer** | Pipeline/descriptor mismatch, fragile `VK_EXT_fragment_shader_interlock` lowering, tessellation overhead, shader compile stalls. |
| **x64-first JIT with retrofitted `xbyak_aarch64`** | Misses Apple Silicon strengths (native `MAP_JIT` W^X lifecycle, full 32 NEON regs + 2-reg `TBL` for `vperm`, FEAT_LSE/LSE2 atomics, clean Mach unwind info). |
| **Win32/Premake5/XAudio2/XInput/Winkey stack** | Non-native UX, extra SDL2 latency/translation layers, painful Xcode/signing/Hardened Runtime integration. |

### 7.3 Architectural Blueprint Recommendations for X-Metal

> *Note: Specific macOS 27 and Metal 4.1 API class/method names are verified separately in `docs/research/apple-macos27-metal41.md`; the recommendations below focus on the hardware/architectural mismatches exposed by Xenia Canary.*

1. **Zero-Copy Apple Silicon UMA for Guest Physical RAM:**
   - Allocate the Xbox 360's 512 MiB physical memory as a **dedicated, permanently `PROT_READ | PROT_WRITE`, 16 KB-aligned physical backing mapping** exposed directly to Metal as a zero-copy `MTLResourceStorageModeShared` buffer (`newBufferWithBytesNoCopy:` / `makeBuffer(bytesNoCopy:)`). Crucially, Metal's `bytesNoCopy` buffer must wrap this dedicated permanently-RW backing—**never** one of the `mprotect`-writewatched CPU virtual mirrors—so CPU page-protection changes cannot conflict with Metal's shared GPU view.
   - Vertex fetch (`vfetch`), index reads, constant buffers, `memexport`, and CPU-read `resolve` outputs (`readback_resolve`) operate directly on the **same physical DRAM pages**—eliminating Xenia's 512 MiB GPU mirror copy, staging buffers, and PCIe readback stalls!
   - Use **explicit Metal synchronization / fences** rather than page-fault write-watching for linear buffers; retain dirty-tracking *only* for **untiled/decoded host texture cache entries**, using a **software dirty-page bitmap** (updated via a cheap inline 2-instruction bit-set in JIT physical stores, or 16 KB coarse watch + 4 KB hash/dirty-bit check) to completely eliminate 16 KB false-sharing `SIGSEGV` storms.
2. **16 KB-Native Guest Virtual Memory & `MAP_JIT` Design:**
   - Alias the `0xA0000000` (64 KB) and `0xC0000000` (16 MB) physical mirrors to the 512 MiB backing via `mach_vm_remap` (both 512 MiB/16 KB-aligned), and handle the `0xE0000000` (`+0x1000` physical offset) mirror via JIT/runtime `+0x1000` address-translation math (since `0x1000` violates 16 KB `mach_vm_remap` alignment).
   - For the 4 KB guest virtual heap (`0x00000000–0x3FFFFFFF`) and sub-16 KB protection requests (guard pages, mixed R/W/X XEX sections), decouple guest 4 KB protection metadata from host 16 KB `mprotect` permissions (enforcing strict 4 KB boundaries in software or padding non-fixed allocations to 16 KB where guest code permits).
   - Design the JIT code cache natively around `MAP_JIT` + Hardened Runtime (`com.apple.security.cs.allow-jit`), 16 KB block alignment, batched `pthread_jit_write_protect_np` toggles, and `sys_icache_invalidate`.
3. **Direct Xenos UCODE → SSA IR → MSL 4.1 Shader Pipeline (Zero MoltenVK / SPIR-V):**
   - Translate Xenos microcode directly through X-Metal's SSA shader IR into **MSL 4.1**, compiled natively via Metal 4's **`MTL4Compiler`** (aligning with `docs/research/apple-macos27-metal41.md`), bypassing SPIR-V and MoltenVK entirely. Avoid emitting private/undocumented Apple AIR bitcode directly, which is fragile across macOS/GPU driver updates compared to Apple's officially supported MSL 4.1 + `MTL4Compiler` toolchain.
4. **Exploit Apple Silicon TBDR (Tile Memory + Imageblocks + Raster Order Groups) for 10 MiB eDRAM:**
   - Unlike discrete immediate-mode PC GPUs where ROV/FSI hammers off-chip VRAM/L2, Apple Silicon GPUs are **Tile-Based Deferred Renderers (TBDR)** with fast on-chip tile memory and native **Raster Order Groups (`[[raster_order_group(n)]]`)**.
   - Design a **two-tier eDRAM strategy** tailored to Apple Silicon:
     - **Primary High-Accuracy Path:** Emulate the 10 MiB eDRAM tile buffer using Metal **Raster Order Groups** with exact 80×16 tile addressing, depth column swap, `7e3` FP10, `20e4` depth, and PWL gamma—and explore **Tile Shaders / Imageblocks** to keep active eDRAM tiles resident in on-chip tile memory across draw calls within a render pass before flushing back to the 10 MiB eDRAM backing buffer, drastically cutting the overdraw penalty Xenia suffers on discrete GPUs.
     - **Programmable Blending Fast Path:** For passes without cross-tile aliasing, use native Metal programmable blending (`[[color(n)]]`) in on-chip tile memory for zero-bandwidth custom blend/format math (including `7e3` and PWL gamma) without touching global memory.
5. **Replace Geometry Shaders with Metal Mesh Shaders & Programmable Vertex Pulling:**
   - **Never emit Geometry Shaders.** Translate Xenos `kRectangleList`, `kQuadList`, point sprites, and even **Xenos hardware tessellation** directly onto **Metal Mesh Shaders** (Object + Mesh stages) or instanced programmable vertex pulling (reading raw guest vertex RAM via `vfetch` from the zero-copy 512 MiB `MTLBuffer`).
   - Use **MetalFX** upscaling natively in place of bolted-on FSR shaders.
6. **Apple Silicon-First ARM64 JIT Backend:**
   - Build the AArch64 code generator from scratch (or using a clean modern ARM64 assembler) with Apple Silicon as the sole target: dedicate callee-saved registers (`x19`–`x28`) to `PPCContext*`, `virtual_membase`, `physical_membase`, and dirty-bitmap pointer; utilize all **32 NEON registers** for VMX128 with native 2-register **`TBL`** for `vperm`; lower fused big-endian loads/stores to `LDR`+`REV`/`REV32`/`REV16`; implement hybrid **FEAT_LSE** (`CASAL`) fast-paths + lock-free reservation-granule tracking for `lwarx`/`stwcx.`.
7. **100% Native Apple Platform Layer:**
   - **Audio:** Native **CoreAudio / AudioToolbox** lock-free 48 kHz ring buffer synchronized to the 256-sample (~5.33 ms) Xbox 360 render cadence, paired with a clean 320-context XMA2 state machine (linking only minimal static FFmpeg `libavcodec` XMA2 or a dedicated XMA2 decoder—avoiding SDL2).
   - **Input:** Native **`GameController.framework` (`GCController`)** supporting Xbox, DualSense, rumble/haptics, and keyboard mapping without XInput/SDL2 bloat.
   - **UI & Packaging:** Native **Swift 6 + SwiftUI (macOS 27 Liquid Glass)** frontend over a clean **C++23** emulation core, compiled natively via Xcode/SwiftPM/CMake with first-class Instruments profiling and Developer ID signing/notarization.
