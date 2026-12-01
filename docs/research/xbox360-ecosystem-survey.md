<!-- Copyright (c) 2026 X-Metal Contributors -->
<!-- SPDX-License-Identifier: BSD-3-Clause -->

# Xbox 360 Emulator Ecosystem Technical Survey & X-Metal Engineering Dossier

**Scope:** Clean-room architectural survey of **11 active and historical Xbox 360 emulator repositories** compared directly against **X-Metal** (`com.xmetal.emulator`, ground-up Apple Silicon / macOS 27 / Metal 4.1, BSD-3-Clause).  
**Companion Corpus:** Builds upon—without duplicating—[xenia-canary.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/xenia-canary.md), [rexglue-sdk.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/rexglue-sdk.md), [apple-macos27-metal41.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/apple-macos27-metal41.md), [docs/ARCHITECTURE.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/ARCHITECTURE.md), and [tests/playtest/reference_specs/README.md](file:///Users/patricedery/Coding%20projects/x-metal/tests/playtest/reference_specs/README.md).

---

## Clean-Room & Licensing Hygiene Policy (Mandatory)

All clean-room X-Metal source code is licensed under **BSD-3-Clause** (ADR-1). Every repository surveyed below was researched strictly via public documentation, release notes, and architectural summaries for **clean-room engineering intelligence only**. No external repositories were cloned into this workspace, and no source code may be copied from copyleft, binary-only, or license-ambiguous projects into X-Metal.

| Hygiene Tier | Repositories | Verified License / SPDX | Mandatory X-Metal Rule |
| :--- | :--- | :--- | :--- |
| **Copyleft / Viral — STRICT NO CODE COPYING** | **Xenon** (`xenon-emu/xenon`)<br>**Xendroid+** (`phforner0/Xendroid-Plus`)<br>**Xenra** (`Yebot32/xenra`) | `GPL-2.0-only` (Xenon)<br>`AGPL-3.0-or-later` + mixed `GPL-3.0`/BSD (Xendroid+)<br>Mixed `GPL-2.0` (`xemu`) + `BSD-3-Clause` (`Xenia Edge`) (Xenra) | **STRICT NO CODE COPYING.** Clean-room architectural & behavioral study only. Never copy, adapt, or derive source code from these repositories. |
| **Binary-Only / Unverified Wrapper — STRICT NO CODE COPYING** | **X360 Mobile** (`Ashnar2602/X360-Mobile---OFFICIAL`) | Public APK release hub over Xenia Edge/Canary; wrapper source & license unpublished/unverified | **STRICT NO CODE COPYING / NO REVERSE ENGINEERING.** Study public release changelogs and user-facing UX lessons only. |
| **Permissive BSD Lineage — Clean-Room Architectural Study** | **Xenia** (`xenia-project/xenia`)<br>**Xenia Canary** (`xenia-canary/xenia-canary`)<br>**Xenia Canary Netplay** (`AdrianCassar/xenia-canary`)<br>**Xenia Edge** (`has207/xenia-edge`)<br>**XeniOS** (`xenios-jp/XeniOS`)<br>**macXenos** (`bourbonicfisky/macXenos`)*<br>**XenDroid** (`rfandango/XenDroid`)* | `BSD-3-Clause` (Xenia, Canary, Netplay, Edge, XeniOS); Xenia-derived BSD compatibility asserted by `macXenos` and `XenDroid` (*verify upstream `LICENSE` before any direct reuse*) | **Clean-room implementation preferred.** X-Metal is a ground-up C++23 / Swift 6.4.2 / Metal 4.1 engine; adopt only conceptual architecture, hardware invariants, and empirical compatibility lessons without importing legacy Windows/Premake/Metal 3 boilerplate. |

> [!CAUTION]
> **Proprietary Console Asset Rule:** Low-level emulators such as `xenon-emu/xenon` (1BL, NAND, CPU Key) and dual-generation wrappers such as `Yebot32/xenra` (Original Xbox MCPX/BIOS for `xemu`) require copyrighted console dumps. X-Metal's clean-room HLE kernel (`xboxkrnl`/`xam`) **never** requires, ships, or reverse-engineers proprietary firmware, CPU keys, KeyVaults, or NAND dumps.

---

## 1. Executive Comparison Matrix (11 Ecosystem Projects vs. X-Metal)

### 1.1 Ecosystem Genealogy

```mermaid
flowchart TD
    XENIA["1. Xenia (xenia-project/xenia)<br/>BSD-3-Clause | Conservative Upstream"]
    CANARY["2. Xenia Canary (xenia-canary/xenia-canary)<br/>BSD-3-Clause | Primary Windows/x64 Fork"]
    NETPLAY["3. Xenia Canary Netplay (AdrianCassar/xenia-canary)<br/>BSD-3-Clause | XNet + WebServices + System Link"]
    EDGE["4. Xenia Edge (has207/xenia-edge)<br/>BSD-3-Clause | Cross-Platform ARM64/Metal/Vulkan Hub"]

    MACXENOS["5. macXenos (bourbonicfisky/macXenos)<br/>BSD-derived* | macOS Metal + MetalFX + Blades UI"]
    XENIOS["6. XeniOS (xenios-jp/XeniOS)<br/>BSD-3-Clause | iOS/iPadOS/macOS + spirv2air + TXM"]
    X360MOB["8. X360 Mobile (Ashnar2602/X360-Mobile---OFFICIAL)<br/>Binary Release Hub | Android ARM64 Vulkan APK"]
    XENRA["9. Xenra (Yebot32/xenra)<br/>Mixed GPL-2.0 (xemu) + BSD | Android/iOS Dual-Gen"]
    XENDROID["10. XenDroid (rfandango/XenDroid)<br/>BSD-compatible* | Android Kotlin + Edge + Turnip"]
    XENDROIDP["11. Xendroid+ (phforner0/Xendroid-Plus)<br/>AGPL-3.0-or-later | Android + ZeroFG + 40 FPS"]

    XENON["7. Xenon (xenon-emu/xenon)<br/>GPL-2.0-only | Orthogonal Clean-Sheet LLE"]
    XMETAL["X-Metal (Ground-Up Apple Silicon / macOS 27)<br/>BSD-3-Clause | Native Metal 4.1 + UMA + Tier-2 AOT"]

    XENIA --> CANARY
    CANARY --> NETPLAY
    CANARY --> EDGE
    CANARY -.-> MACXENOS
    EDGE --> MACXENOS
    EDGE --> XENIOS
    EDGE --> X360MOB
    EDGE --> XENRA
    EDGE --> XENDROID
    XENDROID --> XENDROIDP
```

### 1.2 Master Side-by-Side Comparison Matrix

| # | Project & Repo URL | SPDX License & Clean-Room Status | Active Status (2025–2026) | Target Platforms | CPU Strategy (x64 / ARM64 / JIT / AOT / LLE) | GPU Backend | eDRAM Approach | Unique Differentiator | Key Limitation vs. **X-Metal** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **Xenia**<br>[github.com/xenia-project/xenia](https://github.com/xenia-project/xenia) | `BSD-3-Clause` *(Permissive)* | Slow / conservative research mainline | Windows (`x86_64`), experimental Linux (`x86_64`) | HLE + custom SSA HIR → `xbyak` x86-64 JIT (ARM64/A64 minimal/not official) | D3D12 (primary), Vulkan (secondary); **no Metal** | Host RT (`rtv`/`fbo`) + Software ROV (D3D12) / FSI (Vulkan) | Original canonical research codebase defining HIR, PM4, UCODE, and eDRAM math | Windows/x64/D3D12-centric; 4 KiB page-fault writewatch; discrete-GPU staging copies; no macOS/Metal/ARM64 support |
| **2** | **Xenia Canary**<br>[github.com/xenia-canary/xenia-canary](https://github.com/xenia-canary/xenia-canary) | `BSD-3-Clause` *(Permissive)* | **Active** (primary Windows fork) | Windows (`x86_64`, early WoA `arm64`), Linux (mostly via Wine/Proton) | HLE + SSA HIR → `xbyak` (x64) & maturing `xbyak_aarch64` (`a64`) JIT; no persistent AOT | D3D12 (primary), Vulkan (secondary); **no native Metal** | `rtv`/`fbo` + D3D12 `rov` / Vulkan `fsi`; programmable `xenos_sample_positions`; 3-tier `readback_resolve` (`none`/`fast`/`full`) | De facto retail game compatibility leader; TOML patcher; rewritten XMA2 decoder; hardened LL/SC granules | No native macOS Metal/CoreAudio/GameController stack; 4 KiB OS writewatch hazards on 16 KiB Apple Silicon pages; no Metal 4 Mesh/TBDR or AOT cache |
| **3** | **Xenia Canary Netplay**<br>[github.com/AdrianCassar/xenia-canary](https://github.com/AdrianCassar/xenia-canary) | `BSD-3-Clause` *(Permissive)* | **Active** (specialized netplay fork) | Windows (`x86_64`) + self-hostable `Xenia-WebServices` backend | Same as Xenia Canary (`xbyak` x64 JIT) | Same as Xenia Canary (D3D12 / Vulkan; no Metal) | Same as Xenia Canary (`rtv`/`rov`, `fbo`/`fsi`) | Full emulated Xbox Live matchmaking (`XSession`/`XLSP`/`XNet`/`XStorage`) via REST API + UPnP + System Link LAN/VPN/XLink Kai | Windows/x64 only; inherits Canary's discrete-GPU & non-macOS architecture; relies on external REST/VPN infrastructure |
| **4** | **Xenia Edge**<br>[github.com/has207/xenia-edge](https://github.com/has207/xenia-edge) | `BSD-3-Clause` *(Permissive)* | **Very Active** (cross-platform innovation hub) | Windows (`x64`/`arm64`), Linux, macOS (Apple Silicon & Intel), Android/iOS (via downstream), Libretro | HLE + SSA HIR → `xbyak` (x64) + actively developed `xbyak_aarch64` (A64) JIT (guest SEH/`RtlUnwind` fixes, operand range checks) | D3D12, modernized Vulkan, **native Metal** (`SPIR-V → Mesa spirv_to_dxil → DXIL → libmetalirconverter → AIR`, plus `spirv2air` pathways) | Host RT + ROV/FSI; shared eDRAM dump/ownership-transfer shaders; FBO/ROV decal polygon-offset fixes; native `oDepth` routing | Upstream convergence engine powering XeniOS, Libretro, XenDroid, Xendroid+, Xenra, and X360 Mobile | Multi-hop shader pipeline (`UCODE → SPIR-V → DXIL → AIR` / closed-source `libmetalirconverter`) rather than direct MSL 4.1; carries legacy Xenia memory-watch & Metal 3-era constraints; no Metal 4.1 `MTL4*` or Tier-2 AOT |
| **5** | **macXenos**<br>[github.com/bourbonicfisky/macXenos](https://github.com/bourbonicfisky/macXenos) | `BSD-3-Clause`-derived* *(Verify upstream `LICENSE`; clean-room study)* | **Active** (macOS-focused fork/rewrite) | macOS (Apple Silicon `arm64`, Sequoia 15+ targeted) | HLE + Xenia-derived PPC → ARM64 JIT (no persistent Tier-2 AOT documented) | **Native Metal** (custom macOS Metal pipeline replacing MoltenVK; shader cache; MetalFX + AMD FSR) | Metal render-target / eDRAM mapping derived from Xenia Canary/Edge | Mac-first UX with native MetalFX/FSR upscaling and classic Xbox 360 "Blades" UI aesthetic | Built on Xenia's legacy C++ core & Metal 3-era APIs (not pure macOS 27 `MTL4*` / `MTL4FX*`); lacks X-Metal's dedicated zero-copy UMA 4 KiB dirty-table design, Two-Tier TBDR/Imageblock ROV engine, and Tier-2 `.xmaot` AOT |
| **6** | **XeniOS**<br>[github.com/xenios-jp/XeniOS](https://github.com/xenios-jp/XeniOS) | `BSD-3-Clause` *(Permissive)* | **Active** (Apple iOS/iPadOS/macOS leader) | iOS / iPadOS (`arm64` w/ external JIT enabler), macOS (Apple Silicon `arm64`, macOS 15+) | HLE + Xenia Edge `xbyak_aarch64` A64 JIT + **TXM JIT broker** (`brk #0xf00d`, dual-mapping for OS 26+ iOS/iPadOS) | **Native Metal** via custom **`xenios-jp/spirv2air`** (direct `SPIR-V → Apple AIR .metallib`, bypassing LLVM, MSL text & closed MSC) | Shared eDRAM dump/transfer shaders via `spirv2air`; Metal patch-based tessellation (*Fable II*) | First open-source `SPIR-V → AIR` direct `.metallib` compiler (`spirv2air`) + iOS TXM JIT broker | **Undocumented private AIR bitcode** carries severe OS-breakage risk (explicitly forbidden in X-Metal); legacy Metal patch tessellation removed in Metal 4; iOS Jetsam/JIT friction (`StikDebug`); no `MTL4*` / Tier-2 AOT |
| **7** | **Xenon**<br>[github.com/xenon-emu/xenon](https://github.com/xenon-emu/xenon) | **`GPL-2.0-only`** *(STRICT NO CODE COPYING)* | **Active** (low-level hardware research) | Windows, Linux (`x86_64`, `arm64` host targets) | **True Hardware LLE**: custom PPC64 interpreter/JIT emulating full MMU, SLB/TLB, Timebase, Hypervisor, `1BL` bootchain | Early low-level Xenos R500 scaffolding (2D/Vulkan/OpenGL research referencing `freedreno`) | Raw LLE Xenos register/framebuffer research (no full retail 3D eDRAM yet) | Only active **Low-Level Emulator (LLE)**; boots `1BL`, NAND, **XeLL**, `lk-ppc`, and `ppc64-xenon` Linux | Research-only (cannot play retail 3D Xbox 360 games); requires copyrighted console `1BL`/NAND/CPU Key; GPL-2.0 incompatible with BSD-3-Clause |
| **8** | **X360 Mobile**<br>[github.com/Ashnar2602/X360-Mobile---OFFICIAL](https://github.com/Ashnar2602/X360-Mobile---OFFICIAL) | **Binary-only APK hub** *(Unverified wrapper over Xenia Edge/Canary — NO CODE COPYING)* | **Active** (0.6.x APK releases) | Android (`arm64-v8a`) | Xenia Edge/Canary A64 JIT (`xbyak_aarch64`) | Vulkan 1.3+ (Android mobile GPUs) | Inherited from Xenia Edge Vulkan backend | Turnkey mobile UX: per-game startup `.xex` selector, TU/DLC container manager, ISO/XISO/XEX/ZAR support | Closed/unpublished wrapper source; Android-only; bound by mobile Vulkan driver & thermal limits |
| **9** | **Xenra**<br>[github.com/Yebot32/xenra](https://github.com/Yebot32/xenra) | **Mixed `GPL-2.0` (`xemu`) + `BSD-3-Clause` (`Xenia Edge`)** *(STRICT NO CODE COPYING)* | **Active** (v0.3.6–v0.5.0+) | Android 10+ (`arm64-v8a`), experimental iOS (w/ StikDebug JIT) | Dual-core wrapper: `xemu` (x86 PIII for OG Xbox) + `Xenia Edge` A64 JIT (Xbox 360) | Vulkan (Android), Metal (experimental iOS via Edge) | Inherited from Xenia Edge | Single app unifying Original Xbox + Xbox 360; automatic hardware profiling & performance/compatibility core presets; custom frame-gen & save-state UX | GPL-tainted composite wrapper; requires OG Xbox BIOS/MCPX; inherits Edge's shader/memory limits rather than ground-up Metal 4.1 |
| **10** | **XenDroid**<br>[github.com/rfandango/XenDroid](https://github.com/rfandango/XenDroid) | `BSD-3-Clause` / Xenia-compatible* *(Clean-room study)* | **Active** (regular Edge rebases) | Android (`arm64-v8a`, Snapdragon Adreno 740+ recommended) | Xenia Edge A64 JIT (`xbyak_aarch64`) + native Kotlin Android frontend | Vulkan (heavily dependent on sideloaded **Turnip** Adreno drivers) | Inherited from Xenia Edge Vulkan; user-tunable `readback_resolve` & `max_queued_frames` | Clean Kotlin + Xenia Edge rebase (evolved from `xa360e`); strong Android handheld/gamepad UX & `.zar` support | Android-only; relies heavily on third-party Turnip Vulkan drivers to work around stock Adreno bugs; no Metal/macOS |
| **11** | **Xendroid+**<br>[github.com/phforner0/Xendroid-Plus](https://github.com/phforner0/Xendroid-Plus) | **`AGPL-3.0-or-later`** + mixed `GPL-3.0`/BSD *(STRICT NO CODE COPYING)* | **Active** (fork of XenDroid) | Android (`arm64-v8a`, Snapdragon/Adreno handhelds) | Xenia Edge A64 JIT w/ older Snapdragon fixes & lower-overhead vertex RTZ tweaks | Vulkan + Adreno startup fixes + **ZeroFG** frame-gen + **SGSR1** scaling | Inherited from Xenia Edge + accuracy patches | Pragmatic mobile optimizations: **40 FPS cap for 120 Hz screens**, **ZeroFG**, disk-speed-aware storage/save fixes (*Mass Effect*), Xbox Live-profile DLC unlock | AGPL-3.0 viral license; Android/Vulkan-only; relies on software RTZ workarounds that Apple Metal 4.1 solves in hardware |
| **★** | **X-Metal** *(This Project)*<br>`com.xmetal.emulator` | **`BSD-3-Clause`** (clean-room core + signed LGPL-2.1 `.dylib`s in `Contents/Frameworks/`) | **Active** (Ground-up Phases 0–9) | **macOS 27.0+**, Apple Silicon (`MTLGPUFamilyApple9`+ M3/M4/M5/M6 + `MTLGPUFamilyMetal4`) | **Hybrid Tier-1 SSA HIR → ARM64 `MAP_JIT` (`xbyak_aarch64`) + Tier-2 Efficiency-Core `.xmaot` Persistent AOT Cache** (0 gameplay W^X toggles) | **Pure Native Metal 4.1** (`MTLLanguageVersion4_1`, direct `UCODE → SSA IR → MSL 4.1`, `MTL4*` stack, Object+Mesh shaders, `MTL4Archive`, `MTL4FX*`, EDR/HDR) | **Two-Tier 10 MiB eDRAM Engine:** Tier-A Native TBDR (`Memoryless` + `RGBA16Float` Programmable Blend + Tile Shader Resolve) + automatic per-pass Tier-B Bit-Exact ROV (`[[raster_order_group]]` + Imageblock + depth col swap `0–39 ↔ 40–79`) | Ground-up Apple Silicon UMA zero-copy (`newBufferWithBytesNoCopy:` + 128 KiB 4 KiB dirty table + `FEAT_CRC32`), pure Metal 4.1 (zero MoltenVK/MSC/private AIR), 100% C++23 AUHAL + `AudioWorkIntervalCreate`, Swift 6.4.2 Liquid Glass shell | New clean-room engine (compatibility still climbing vs. Canary/Edge's 10+ years of per-game HLE tuning; macOS 27 + M3+ floor intentionally excludes Intel/M1/M2/Windows/Android) |

---

## 2. Per-Project Technical Deep Dives

### 2.1 Desktop Upstream Lineage: Xenia & Xenia Canary (2025–2026 Delta)

> *Note: Xenia Canary's foundational CPU/HIR/A64, 512 MiB memory map, 16 KiB page hazards, Xenos R500 eDRAM/UCODE, Kernel HLE, VFS, and XMA2 architecture are already documented exhaustively in [docs/research/xenia-canary.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/xenia-canary.md). This subsection strictly captures the 2025–2026 delta and mainline-vs-Canary divergence.*

1. **Xenia (`xenia-project/xenia`, `BSD-3-Clause`):**
   - Remains the conservative upstream research repository targeting Windows `x86_64` (D3D12 Feature Level 12_0 / SM 6.0 primary, Vulkan secondary).
   - Official releases remain x86-64 Windows-first (AVX/AVX2); native macOS/Metal and consumer ARM64 builds are not supported upstream. Android support in upstream was historically restricted to GPU trace playback rather than playable game execution.
   - **Why X-Metal diverges:** Mainline Xenia preserves 4 KiB OS page-fault write-watching, discrete-GPU staging uploads, Premake 5 build orchestration, and host geometry shaders—every one of which penalizes Apple Silicon TBDR + 16 KiB UMA hosts.
2. **Xenia Canary (`xenia-canary/xenia-canary`, `BSD-3-Clause`):**
   - Continues as the production compatibility leader on Windows `x86_64` while feeding foundational ARM64 (`a64`) and GPU improvements downstream into Xenia Edge.
   - **2025–2026 Verified Technical Milestones:**
     - **A64 Backend Hardening:** Continued maturation of `src/xenia/cpu/backend/a64/` (`third_party/xbyak_aarch64`), including fixing C++ static initialization order bugs across A64 sequence tables (`[CPU/A64] Avoid static init order in A64 sequences`), Windows-on-ARM (MSVC-ARM64) build support, FP/VMX `FPCR` scoping, and vector constant-load optimizations.
     - **Granular 3-Tier `readback_resolve` (`none` / `fast` / `full`):** Replaced the old binary `d3d12_readback_resolve = true/false` toggle. `fast` resolves thumbnails/lighting/road-surface dependencies (critical for *Forza Motorsport 4*, *Halo 4*, *Resident Evil 5*) without the severe frame-time collapse of synchronous `full` readbacks over PCIe.
     - **Per-Title Compatibility CVars:** Stabilized `xenos_sample_positions`, `mount_cache`, `mount_scratch`, `clear_memory_page_state`, `license_mask = -1` (unlocking Disc 2 / DLC packs such as *Forza Motorsport 4* content in `content/4D530910/00000002/`), and community TOML patch distribution via `xenia-canary/game-patches`.
   - **Remaining Gap vs. X-Metal:** Even with a maturing A64 backend, upstream Canary still lacks native macOS Metal, CoreAudio AUHAL, and `GameController` backends, has no persistent Tier-2 AOT cache, and relies on Windows/discrete-GPU assumptions.

---

### 2.2 Multiplayer & Networked HLE: Xenia Canary Netplay (`AdrianCassar/xenia-canary`)

- **Repository & License:** `https://github.com/AdrianCassar/xenia-canary` + companion `AdrianCassar/Xenia-WebServices` · **`BSD-3-Clause`** · Active.
- **Technical Architecture:**
  - **Emulated Xbox Live over REST (`Xenia-WebServices`):** Rather than stubbing `xam_net` / `XLive` calls to return offline errors, the fork routes `XSession*` (session create/search/join/modify/delete), `XLSP`, `XStorage` (user/title cloud storage), profile gamerpics/settings, and user presence (plus Discord Rich Presence) through a clean, self-hostable REST API backend.
  - **`XNet` Peer-to-Peer Addressing:** Implements `XNet*` address registration, `XNADDR`↔IP resolution, and secure P2P socket translation so retail titles establish real UDP peer sessions without requiring Microsoft's retired/proprietary security associations.
  - **UPnP & System Link LAN Play:** Integrates automatic UPnP port mapping for zero-config hosting behind consumer NAT routers, alongside full **System Link** (Xbox 360 LAN) packet bridging compatible with virtual LAN / tunneling tools (XLink Kai, Radmin VPN).
  - **Content & Licensing Interaction:** Documents how `license_mask` interacts with XBLA/DLC/Title Updates during multiplayer sessions where mismatched TU/DLC manifests reject peers.
- **Architectural Lesson for X-Metal:** X-Metal's `xmetal-kernel` (`xam.xex`) currently stubs `XNet*` ([ARCHITECTURE.md §6.2](file:///Users/patricedery/Coding%20projects/x-metal/docs/ARCHITECTURE.md#L726)). Designing an explicit, decoupled **`INetworkSystem`** boundary early (paralleling `IGraphicsSystem`/`IAudioSystem`/`IInputSystem`) allows clean-room local System Link over macOS `Network.framework`/BSD sockets + Bonjour discovery (and optional user-configured REST matchmaking) later without coupling network I/O into core HLE.

---

### 2.3 Apple Silicon, ARM64 & Metal Peers (Deepest Technical Focus)

#### A. Xenia Edge (`has207/xenia-edge`, `BSD-3-Clause`) — The Cross-Platform Convergence Hub
- **Why It Matters Most:** Branched from Xenia Canary and maintained by `has207`, **Xenia Edge** has become the shared emulation engine underlying nearly the entire 2025–2026 non-Windows ecosystem: **XeniOS**, the **Libretro core**, **XenDroid**, **Xendroid+**, **Xenra**, **X360 Mobile**, and partially **macXenos**.
- **Verified Architectural Innovations:**
  1. **Native Metal Backend & Multi-Stage Shader Pipeline:**
     - Pioneered an official native Apple **Metal** GPU backend targeting macOS 15+ (Apple Silicon `arm64` & Intel) and iOS.
     - **Shader Translation Evolution:** Early macOS attempts choked on MoltenVK and SPIRV-Cross MSL text generation. Xenia Edge introduced a **`Xenos UCODE → SPIR-V → Mesa spirv_to_dxil → DXIL → Apple Metal Shader Converter (libmetalirconverter.dylib) → AIR`** pipeline (building Mesa's `spirv_to_dxil` via `third_party/mesa` and fetching signed `libmetalirconverter.dylib` in `xenia-build.py`), while also interacting closely with XeniOS's direct **`spirv2air`** pathway.
     - *Critical Contrast with X-Metal:* While clever for retrofitting Xenia's existing SPIR-V translator onto Metal 3, `UCODE → SPIR-V → DXIL → AIR` traverses **three intermediate shader representations**, pulls in a Mesa submodule + Apple's closed-source `libmetalirconverter` binary (which must be fetched/signed externally), and forfeits direct Metal 4.1 idioms (`MTLLanguageVersion4_1`, read-only `RGB8/16/32*` texture buffers for `vfetch`, `MTLTextureViewDescriptor.minLOD`, `MTLCompileOptions.floatingPointConversionRoundingMode = TowardZero`, unspecialized `MTL4` flexible PSOs, and Tile-Memory Imageblock ROVs). X-Metal's direct **`UCODE → SSA IR → MSL 4.1`** via async `MTL4Compiler` + persistent `MTL4Archive` is dramatically simpler, 100% open/offline, and Apple-sanctioned for macOS 27.
  2. **Shared eDRAM / Render-Target & Vulkan/Metal Refinements:**
     - Hoisted eDRAM dump and ownership-transfer shader emitters out of backend-specific Vulkan/Metal code into shared emitters, resolving host render targets directly into shared memory.
     - Routed guest depth (`oDepth`) natively and landed explicit **FBO/ROV polygon-offset fixes for decal draws** (eliminating Z-fighting on overlapping road/wall decals in titles like *Midnight Club: LA* and *Forza 4*).
     - Refined viewport/scissor caching and `readback_resolve` layout handling.
  3. **A64 (`arm64`) JIT, Kernel & Networking Advances:**
     - Heavy iteration on `[A64]` instruction translation, operand range checking, and **guest structured exception handling (`RtlUnwind` / exception handler delivery)** on ARM64.
     - 16 KiB host-page memory adjustments for modern ARM64 kernels (Apple Silicon macOS/iOS and 16 KiB Linux/Android).
     - Socket option refinements (`SO_RCVBUF`), System Link / XLink Kai networking, guest spin-quanta tuning for multi-threaded CPU contention, and ported XMA2 packet-boundary fixes.
- **Key Limitations vs. X-Metal:** Still bound to Xenia's legacy Premake/Python build system, Metal 3-era command submission (no `MTL4CommandAllocator` / `MTL4ArgumentTable` / `MTLTextureViewPool` / `MTL4MeshRenderPipelineDescriptor` / `MTL4FX*`), discrete-memory assumptions (separate `SharedMemory` mirror vs. X-Metal's single zero-copy 512 MiB `newBufferWithBytesNoCopy:` UMA buffer + 128 KiB software dirty table), and cold-only JIT without a Tier-2 Efficiency-core `.xmaot` AOT cache.

#### B. XeniOS (`xenios-jp/XeniOS`, `BSD-3-Clause`) — `spirv2air` & Apple TXM JIT Lessons
- **Repository & Companion Tooling:** `https://github.com/xenios-jp/XeniOS` + `https://github.com/xenios-jp/spirv2air` · **`BSD-3-Clause`** · Active.
- **Verified Architectural Innovations:**
  1. **`xenios-jp/spirv2air` (Direct `SPIR-V → Apple AIR .metallib`):**
     - Rather than paying SPIRV-Cross MSL string-compile latency or redistributing Apple's closed-source `libmetalirconverter.dylib` + Mesa `spirv_to_dxil`, XeniOS built **`spirv2air`**: a lightweight, LLVM-free compiler emitting **Apple Intermediate Representation (AIR)** binary `.metallib` archives directly from SPIR-V for game shaders, eDRAM dump/transfer shaders, and tessellated surfaces (demonstrated on *Fable II*).
     - *Strategic Verdict for X-Metal:* While `spirv2air` solves cold-compile stutter on resource-constrained iPhones, **Apple AIR is an undocumented, private LLVM-derived bitcode format** that Apple can mutate in any macOS/Xcode point release. X-Metal's architecture explicitly **forbids undocumented private AIR bitcode** ([ARCHITECTURE.md §1.3](file:///Users/patricedery/Coding%20projects/x-metal/docs/ARCHITECTURE.md#L57)), achieving the same zero-stutter goal safely via Apple's official Metal 4.1 **unspecialized flexible PSOs + parallel Efficiency-core `MTL4Compiler` + persistent binary `MTL4Archive` (`MTL4PipelineDataSetSerializer`)**.
  2. **Legacy Metal Patch Tessellation vs. Metal 4 Removal:**
     - XeniOS routes tessellated surfaces (*Fable II*) through Metal 3's legacy patch-drawing pipeline (`drawPatches:`). On **macOS 27 Metal 4.1**, Apple **removed** `drawPatches:` / `drawIndexedPatches:` / `setTessellationFactorBuffer:` from `MTL4RenderCommandEncoder`! X-Metal's `MTL4MeshRenderPipelineDescriptor` (Object + Mesh shaders) cleanly unifies both Xenos tessellation and primitive expansion (`kRectangleList`, `kQuadList`, sized `kPointList`) on pure Metal 4.1.
  3. **Apple Silicon TXM (Trusted Execution Monitor) & JIT Broker (`brk #0xf00d`):**
     - On newer Apple Silicon chips running iOS/iPadOS 26+, hardware **TXM** enforces strict code-page integrity, breaking naive `MAP_JIT` dual-mappings. XeniOS implemented a dedicated **TXM JIT broker path (`brk #0xf00d`)** coordinating with external debuggers (`StikDebug` + `universal.js`) and leverages `com.apple.developer.kernel.increased-memory-limit` to survive iOS Jetsam limits.
     - *Lesson for X-Metal:* Although macOS 27 natively grants `MAP_JIT` via `com.apple.security.cs.allow-jit` without an external debugger, XeniOS's TXM battle validates X-Metal's design of isolating all JIT writes into a single write-controlled emitter thread (leaving all 6 guest threads permanently in execute mode `1`), supporting `com.apple.security.cs.jit-write-allowlist` (`pthread_jit_write_with_callback_np`), and loading `.xmaot` once at warm boot!
  4. **Game-Specific Findings on Metal:** XeniOS's compatibility tracker explicitly highlights *Resident Evil: Revelations 2* booting to menu on Metal but hitting post-loading instability—directly relevant to X-Metal's `43430840` validation target.

#### C. macXenos (`bourbonicfisky/macXenos`, `BSD-3-Clause`-derived*) — Native macOS Metal & UX Focus
- **Repository & Author:** `https://github.com/bourbonicfisky/macXenos` (Greg Gant / `bourbonicfisky`) · C++ / Metal · Active · *Inherits Xenia's BSD lineage; inspect upstream `LICENSE` directly before any non-clean-room interaction.*
- **Verified Technical & Product Highlights:**
  - **Native macOS Metal Rewrite of Xenia Canary/Edge:** Rebuilt the graphics path to target Apple's Metal API natively on Apple Silicon Macs (targeting macOS Sequoia 15+), eliminating MoltenVK translation overhead.
  - **Shader Caching & Upscaling:** Integrates persistent shader caching to reduce runtime compilation hitching, internal resolution scaling, and both **Apple MetalFX** and **AMD FSR** upscaling.
  - **Mac-First User Experience:** Ships an authentic homage to the classic Xbox 360 **"Blades"** dashboard interface alongside macOS-native presentation—demonstrating strong user demand for a polished, native macOS experience rather than raw ImGui overlays.
- **Architectural Gaps vs. X-Metal:**
  - Targets macOS 15+ Metal 3-era APIs (missing macOS 27's `MTL4CommandQueue`/`Allocator`/`ArgumentTable`, `MTLTextureViewPool`, `MTL4MeshRenderPipelineDescriptor`, `MTL4FXFrameInterpolator`, `MTLCompileOptions.floatingPointConversionRoundingMode`, and `GCControllerHomeButtonSettingsManager`).
  - Inherits Xenia's C++ core topology rather than X-Metal's ground-up acyclic 15-library C++23 DAG, dedicated permanently-RW 512 MiB UMA `newBufferWithBytesNoCopy:` backing + 128 KiB 4 KiB dirty table, Two-Tier TBDR/Imageblock ROV eDRAM engine, Tier-2 `.xmaot` AOT cache, 100% C++23 AUHAL + `AudioWorkIntervalCreate` audio engine, and Swift 6.4.2 Liquid Glass UI (unmounted during gameplay).

---

### 2.4 Low-Level Hardware Research (LLE): Xenon (`xenon-emu/xenon`, `GPL-2.0-only`)

> [!WARNING]
> **STRICT CLEAN-ROOM BOUNDARY (`GPL-2.0-only`):** `xenon-emu/xenon` is licensed under **GNU GPL v2.0**. Never copy, translate, or derive any code from `xenon-emu/xenon` into BSD-3-Clause X-Metal. Study its publicly documented hardware-research milestones solely for architectural awareness.

- **Repository & Scope:** `https://github.com/xenon-emu/xenon` · C++ · Active experimental **Low-Level Emulator (LLE)** for Windows & Linux (`x86_64` and `arm64` host support).
- **Verified Technical Architecture:**
  - **Bare-Metal Bootchain:** Executes authentic console firmware sequentially from **`1BL`** (First Bootloader) → encrypted NAND flash → Hypervisor → low-level payloads (**XeLL / XeLL Reloaded**, **Little Kernel `lk-ppc`**, and **`ppc64-xenon` Linux**). Requires user-dumped `1BL`, NAND, and CPU Key.
  - **Xenon CPU & MMU/SLB:** Models the IBM PowerPC 64-bit tri-core Xenon processor—including full **MMU**, **Segment Lookaside Buffer (SLB)**, **TLB**, hardware **Timebase**, and exception vectors—drawing structural inspiration from RPCS3's Cell PPU (which shares IBM PPE lineage with Xenon).
  - **System Peripherals & Xenos GPU:** Implements early low-level models of the **SMC** (System Management Controller: power/thermal/tray/LED), Southbridge/bus controllers, XMA scaffolding, and early Xenos R500 register/2D graphics bring-up referencing open-source **`freedreno`** (Qualcomm Adreno, direct architectural descendant of ATI Xenos R500!) register documentation.
- **High-Value Clean-Room Takeaways for X-Metal (HLE):**
  1. **Cross-Thread PowerPC Timebase Coherence:** LLE research underscores how sensitive Xbox 360 kernels and multi-threaded game schedulers are to a strictly monotonic, synchronized 49.875 MHz PowerPC Timebase across all 6 hardware threads (`CNTVCT_EL0` in X-Metal's `xmetal-base`).
  2. **Adreno / `freedreno` Hardware Lineage:** Because Qualcomm's Adreno 2xx–3xx lineage descended directly from ATI's Xenos/Imageon architecture, public `freedreno` register specs (independent permissive/MIT hardware docs, not GPL code) remain a valuable cross-reference for ambiguous Xenos R500 PM4/RB register bits and reset defaults.
  3. **Exception & Interrupt Precision:** Even in HLE, retail titles install structured exception handlers and inspect guest `KPCR`/`r13` and `FPSCR`/`MSR` state; validating exact register preservation across guest exceptions prevents subtle hangs that HLE-only implementations often overlook.

---

### 2.5 Mobile ARM64 / Vulkan Ecosystem (4 Projects)

All four mobile projects converge on **`has207/xenia-edge` + `xbyak_aarch64`** running on ARM64 handhelds/phones, revealing invaluable real-world lessons about **ARM64 JIT behavior, 16 KiB page/memory pressure, mobile TBDR GPUs (Adreno), shader overhead, storage timing, and 120 Hz display pacing**:

1. **XenDroid (`rfandango/XenDroid`, `BSD-3-Clause` / Xenia-compatible*):**
   - Originated as a fork of `xa360e` (Xenia Canary), then underwent a complete rebase onto **Xenia Edge** paired with a native **Kotlin** Android frontend (`arm64-v8a`, Snapdragon Adreno 740+ recommended).
   - **Key Technical Signals:**
     - Exposes **`readback_resolve`** and **`apu_max_queued_frames`** directly to users as primary per-game stability/latency levers—confirming how frequently mobile/ARM64 hosts hit GPU readback vs. audio-queue drift bottlenecks.
     - Heavily depends on user-sideloaded **Mesa Turnip** Vulkan drivers on Qualcomm Adreno GPUs to bypass proprietary stock driver bugs (descriptor, FSI, and format quirks). *X-Metal advantage:* Apple's unified Metal 4.1 driver stack on M3/M4/M5/M6 is completely uniform and first-party—zero third-party driver sideloading required.
2. **Xendroid+ (`phforner0/Xendroid-Plus`, `AGPL-3.0-or-later` — STRICT NO CODE COPYING):**
   - Active fork of XenDroid delivering remarkably pragmatic, battle-tested mobile engineering findings:
     - **Vertex Shader Software Round-Toward-Zero (RTZ) Overhead:** Identified software RTZ emulation in translated vertex shaders as a significant mobile GPU bottleneck and optimized it. *Huge X-Metal win:* Metal 4.1 provides **`MTLCompileOptions.floatingPointConversionRoundingMode = TowardZero`** natively in Apple Silicon shader compilation—zero software RTZ ALU tax!
     - **40 FPS Frame-Rate Cap for 120 Hz Displays:** Added an explicit **40 FPS** lock tailored to 120 Hz VRR/fixed-refresh screens (exact 3-vsync cadence = 25 ms/frame, smoother than 30 FPS when a heavy title can't lock 60 FPS). Directly applicable to X-Metal's `CAMetalDisplayLink` 120 Hz ProMotion pacing!
     - **Storage Timing & Cache-Drive Allocation Fixes (*Mass Effect*):** Discovered that games fail save/load or cache allocation when emulated storage behaves unlike Xbox 360 disk timing/semantics—tuning storage sequencing resolved persistent save/load crashes.
     - **Xbox Live-Enabled Profile Flag for DLC (*Fight Night Champion*):** Highlighted that specific retail DLC packs check not only `license_mask`, but also whether the active local profile reports an Xbox Live-enabled XUID/signin state.
     - **ZeroFG Frame Generation (`Zero` / `ReallyZero`) & SGSR1 Scaling:** Integrated opt-in frame generation (recommending a locked 30/60 FPS base cadence first) and edge-directed upscaling. X-Metal supersedes both natively via **`MTL4FXSpatialScaler`**, **`MTL4FXTemporalScaler`**, and **`MTL4FXFrameInterpolator`**.
3. **Xenra (`Yebot32/xenra`, Mixed `GPL-2.0` [`xemu`] + `BSD-3-Clause` [`Xenia Edge`] — STRICT NO CODE COPYING):**
   - Dual-generation mobile app unifying Original Xbox (`xemu`) and Xbox 360 (`Xenia Edge`) on Android 10+ (`arm64-v8a`, Vulkan) and experimental iOS (Metal + StikDebug JIT).
   - **Key UX/Systems Signals:** Automatic host GPU/RAM detection assigning tiered performance vs. compatibility presets; unified multi-format library/save-state management; custom game patch toggling. Informs X-Metal's runtime Apple Silicon tiering (`Apple9` M3/M4 vs. `Apple10` M5 vs. `Apple11` M6, 16 GiB vs. 24+ GiB UMA).
4. **X360 Mobile (`Ashnar2602/X360-Mobile---OFFICIAL`, Binary-Only APK Release Hub — STRICT NO CODE COPYING):**
   - Public GitHub distribution hub for signed Android Vulkan 1.3+ APKs derived from Xenia Edge / Canary (0.6.x series).
   - **Key UX Signals:** Highlights real-world user friction points solved in releases—**per-game startup `.xex` executable selectors** (critical for multi-launcher compilations and multi-disc retail packages), unified Title Update / DLC container installation, and seamless `.iso`/`.xiso`/`.xex`/`.zar` library ingestion.

---

## 3. Actionable Clean-Room Architectural Improvements for X-Metal (Prioritized P0 / P1 / P2)

Every item below is a concrete, clean-room improvement grounded in empirical findings from the 11 peer repositories, mapped directly to X-Metal's 15-module C++23 / Metal 4.1 architecture and validated against our **6 retail test titles** (`4D530919`, `4D530910`, `394F07D4`, `434307D4`, `43430840`, `545407F8`).

### P0 — Critical Correctness, Compatibility & Anti-Crash Improvements

| ID | Improvement | Target Module(s) | Ecosystem Evidence | Concrete Clean-Room Implementation in X-Metal |
| :--- | :--- | :--- | :--- | :--- |
| **P0-1** | **Deterministic A64 Sequence Registration, Immediate Range Audits & Guest `RtlUnwind` / SEH Delivery** | `xmetal-cpu-a64`<br>`xmetal-kernel` | `xenia-canary` (`Avoid static init order in A64 sequences`), `xenia-edge` (`[A64]` operand range checks & guest SEH/`RtlUnwind` fixes) | Ban global static constructors for ARM64 HIR-lowering tables (use `constinit` / `constexpr` lookup tables indexed by `HIROpcode`). Assert every ARM64 logical/offset immediate before `xbyak_aarch64` emission with clean register-materialization fallback. Implement full guest PPC SEH unwind (`RtlUnwind` / `.pdata` handler walk) cleanly over Darwin `x29`/`x30` frame chains. |
| **P0-2** | **3-Tier Zero-Copy UMA `gpu.readback_mode` (`none` / `fast` / `full`) + Hotkey Toggle** | `xmetal-gpu-metal4`<br>`xmetal-runtime`<br>`XMetalApp` | `xenia-canary`, `xenia-edge`, `XenDroid` (*Forza 4* thumbnails/roads, *Halo 4* lighting, *RE5* Ch. 4-1/4-2 pitch-black fog/lighting) | Implement explicit `none` / `fast` / `full` (+ `auto` resolving per profile) modes for `gpu.readback_mode`. Because X-Metal's `guestRAMBuffer` is zero-copy UMA (`MTLStorageModeShared`), **`fast`** writes resolved eDRAM surfaces straight into `guestRAMBuffer` without stalling the CPU (data becomes coherent automatically at the next `MTLSharedEvent` retirement, 1-frame latency, ~0 stall), while **`full`** waits on the resolve's `MTLSharedEvent` fence (microseconds on UMA vs. milliseconds on PCIe!). Expose an optional quick-toggle for *Forza 4* menu-vs-race testing. |
| **P0-3** | **Decal Polygon-Offset Parity Across Tier-A TBDR & Tier-B ROV + Native `oDepth` Routing** | `xmetal-gpu-metal4`<br>`xmetal-gpu-ucode` | `xenia-edge` (FBO/ROV polygon-offset decal fixes & native `oDepth` routing) | In Tier-A (`Depth32Float_Stencil8`), map `PA_SU_POLY_OFFSET_*` with exact `20e4`↔`FP32` scale conversion via `setDepthBias:slopeScale:clamp:`. Crucially, in **Tier-B Software ROV** (where hardware depth testing is bypassed), explicitly compute `dfdx(z)`/`dfdy(z)` slope-scaled polygon offset inside the MSL 4.1 ROV depth epilogue and preserve shader-exported `oDepth` across both tiers—eliminating Z-fighting on *Midnight Club: LA* road decals, *Forza 4* track marks, and *Halo 4* scorch decals. |
| **P0-4** | **Hardware Round-Toward-Zero (`TowardZero`) Verification in `MTLCompileOptions`** | `xmetal-gpu-ucode`<br>`xmetal-gpu-metal4` | `Xendroid+` (discovered heavy vertex-shader ALU overhead from software RTZ emulation on mobile ARM GPUs) | Standardize Metal 4.1's `MTLCompileOptions.floatingPointConversionRoundingMode = TowardZero` + `mathMode = MTLMathModeSafe` + `preserveInvariance = YES` across translated Xenos vertex/pixel shaders instead of emitting software RTZ bit-masking sequences. Add dedicated `xmetal-tests` golden MSL/runtime tests verifying R500 FP32→FP16 and Z-prepass invariance. |
| **P0-5** | **Atomic Transactional Saves (`account.dat`) + Virtual `cache:`/`scratch:` & Async I/O Pacing** | `xmetal-vfs`<br>`xmetal-kernel` | `xenia-canary` (*Diablo III* `394F07D4` `account.dat` save corruption & relaunch infinite loop/crash), `Xendroid+` (*Mass Effect* storage timing & cache-drive fixes) | Wrap `HostPathDevice` / `ContentManager` save writes in atomic temp-file + `fsync` + `rename` transactions (eliminating half-written `account.dat` on unclean exit). First-class support for `mount_cache` (`cache:` partition) and `mount_scratch` (`scratch:` partition) CVars. Ensure async `NtReadFile`/`NtWriteFile` completion APCs/events honor Xbox 360 ordering even when Apple Silicon NVMe completes in microseconds. |
| **P0-6** | **Complete DLC/Content Entitlement Flags (`license_mask` + Offline Live-Capable XUID) & Multi-`.xex` Selector** | `xmetal-kernel`<br>`xmetal-vfs`<br>`XMetalApp` | `xenia-canary` (*Forza 4* Disc 2 `content/4D530910/00000002/` needing `license_mask = -1`), `Xendroid+` (Live-profile DLC unlock), `X360 Mobile` (per-game `.xex` launcher selector) | Support configurable `xam.license_mask` (defaulting to full local entitlement `-1` for user-owned Disc 2 / DLC packages) and an offline-capable Xbox Live XUID profile flag in `ProfileManager` so titles like *Forza 4* Disc 2 car packs mount seamlessly. Expose multi-`.xex` entrypoint selection in `xmetal-cli` and `XMetalApp` for multi-launcher discs. |

### P1 — High-Leverage Performance, Pacing & Hardware Accuracy Improvements

| ID | Improvement | Target Module(s) | Ecosystem Evidence | Concrete Clean-Room Implementation in X-Metal |
| :--- | :--- | :--- | :--- | :--- |
| **P1-1** | **ProMotion 120 Hz `40 FPS` Cadence + Strict Guest VBlank / Physics Decoupling** | `xmetal-gpu-metal4`<br>`xmetal-runtime`<br>`XMetalApp` | `Xendroid+` (`40 FPS` cap for 120 Hz displays), `xenia-canary` (*Halo 4* `4D530919` `vsync-off-speedup` physics coupling) | Offer clean integer-divisor ProMotion frame-pacing targets on `CAMetalDisplayLink`: `30 Hz` (4×), `40 Hz` (3×), `60 Hz` (2×), and `120 Hz` (1×). Enforce hardware-accurate `VdSwap` VBlank pacing by default (`gpu.vsync = true` / guest cadence lock) so 30 Hz physics-coupled titles (*Halo 4*, *RE5*, *RE Rev 2*, *Midnight Club LA*) never fast-forward on 120 Hz MacBook Pro / Studio Display ProMotion panels. |
| **P1-2** | **Centralized Shared eDRAM Sync, Ownership-Transfer & Resolve Kernels (`XMetalShaders.metallib`)** | `shaders/`<br>`xmetal-gpu-metal4` | `xenia-edge` & `XeniOS` (hoisting shared eDRAM dump & ownership-transfer shaders out of backend boilerplate) | Keep Tier-A ↔ Tier-B 2,048-tile materialization/unpacking, `80×16` MSAA resolve, `7e3`/`20e4`/PWL converters, and depth-column-swap (`0–39 ↔ 40–79`) kernels strictly unified inside static `XMetalShaders.metallib` with Catch2/XCTest round-trip bit-exactness verification. |
| **P1-3** | **Guest Spin-Quanta Backoff & Bounded `apu.max_queued_frames` Drift Guard** | `xmetal-kernel`<br>`xmetal-cpu-a64`<br>`xmetal-apu` | `xenia-edge` (guest spin-quanta balancing), `XenDroid` (`apu_max_queued_frames` tuning) | Emit bounded spin-backoff (`YIELD` / `sched_yield` after configurable spin quanta) in tight guest spinlocks so 6 `XThread`s never starve the PM4 encoder or AUHAL XMA2 worker on 12-core Apple M6 / 8–10-core M3/M4 systems. Clamp XAudio2/XMA2 queued frames via `apu.max_queued_frames` paired with `vDSP` fractional micro-resampling to eliminate audio drift in *Diablo III* & *Midnight Club: LA*. |
| **P1-4** | **Apple Silicon Hardware-Tier Auto-Presets (`Apple9` M3/M4 vs. `Apple10` M5 vs. `Apple11` M6)** | `xmetal-base`<br>`xmetal-runtime`<br>`XMetalApp` | `Xenra` (automatic hardware capability profiling & preset scaling) | At startup, combine `supportsFamily(.apple9/.apple10/.apple11)`, `hw.nperflevels` (`2S+4P+6E` vs. `P+E`), and `hw.memsize` (16 GiB vs. 24+ GiB UMA) to auto-configure Efficiency-core `MTL4Compiler`/AOT thread budgets, MetalFX scaling defaults, and texture-cache residency caps without manual user tweaking. |
| **P1-5** | **LLE-Informed Timebase, `MSR[SF]=0` Wraparound & `PM4_ME_INIT` Reset Audit** | `xmetal-base`<br>`xmetal-cpu-ppc`<br>`xmetal-gpu-common` | `xenon-emu/xenon` (LLE Timebase/MMU/SLB/Xenos hardware research; clean-room behavioral invariants only, referencing public `freedreno` register maps) | Verify strict monotonic cross-core 49.875 MHz `mftb`/`mftbu` ordering (`ISB` + `CNTVCT_EL0`), verify 32-bit effective address truncation under `MSR[SF]=0` across all load/store/branch paths, and audit Xenos `RegisterFile` reset values on `PM4_ME_INIT` against public hardware documentation. |

### P2 — Ecosystem Differentiation & Phase 8–9 Expansion

| ID | Improvement | Target Module(s) | Ecosystem Evidence | Concrete Clean-Room Implementation in X-Metal |
| :--- | :--- | :--- | :--- | :--- |
| **P2-1** | **Clean-Room `INetworkSystem` for Local System Link LAN + Optional Pluggable Session REST Backend** | `xmetal-kernel` (`xam_net`)<br>future `xmetal-net` | `AdrianCassar/xenia-canary` (`XNet*`, `XSession*`, `XLSP`, `XStorage`, UPnP, System Link) | Introduce a pure abstract `INetworkSystem` interface behind `xmetal-kernel` (`xam_net`). Phase 8/9 can implement local LAN **System Link** over macOS `Network.framework` / BSD UDP sockets + Bonjour mDNS peer discovery (zero third-party VPN needed on LAN!) plus opt-in user-configured REST matchmaking endpoints for *Halo 4*, *RE5*, and *Midnight Club: LA*. |
| **P2-2** | **Hardened Single-Writer `MAP_JIT` Abstraction (`jit-write-allowlist` Ready)** | `xmetal-cpu-a64`<br>`xmetal-cpu-aot` | `XeniOS` (iOS 26+ TXM `brk #0xf00d` broker hardening) | Keep every write to the 128 MiB `MAP_JIT` arena routed exclusively through a single C++23 `JitCodeWriter` gate so Release builds can transparently opt into `com.apple.security.cs.jit-write-allowlist` (`pthread_jit_write_with_callback_np`) if future macOS versions tighten Apple Silicon TXM policies. |
| **P2-3** | **Per-Title Patch Ecosystem Compatibility (`patches/<TitleID>.patch.toml`)** | `xmetal-runtime`<br>`patches/` | `xenia-canary/game-patches` (*Forza 4* `DetailBlurMPHForMaxBlur`, *Midnight Club LA* 60 FPS/blur/imposter patches, *Halo 4* Bink/FPS patches) | Ensure X-Metal's `patches/*.patch.toml` schema cleanly supports load-time memory patches (conditional on XEX hash/TitleID/MediaID) with per-patch UI toggles in `XMetalApp` while keeping default validation strictly unpatched against real Xbox 360 hardware specs. |

### 3.1 Ecosystem Pitfall-to-Fix Mapping for X-Metal's 6 Retail Test Titles

| TitleID | Retail Title (Engine) | Known Failure Modes Across Peer Emulators | X-Metal Clean-Room Architectural Fix & Profile Action |
| :--- | :--- | :--- | :--- |
| **`4D530919`** | *Halo 4* (Blam!) | Intro Bink (`Intro_6.bik`) boot crash on some builds; physics fast-forward when VSync disabled (`vsync-off-speedup`); lighting/exposure glitches without `readback_resolve`; heavy 6-thread LL/SC contention | Enforce strict `VdSwap` 30 Hz VBlank cadence (**P1-1**); zero-copy UMA `readback_mode = "fast"` (**P0-2**); 128 B LL/SC granules + `FEAT_LSE` + spin backoff (**P1-3**); automatic Tier-A→Tier-B ROV for depth-as-color + `7e3` bloom; Disc 1+2 pairing (`profiles/4D530919.toml`). |
| **`4D530910`** | *Forza Motorsport 4* (ForzaTech) | Black/corrupt car thumbnails & road surfaces without `readback_resolve = "fast"`; track speed-blur & square shadows; Disc 2 car packs locked unless `license_mask = -1` + `content/4D530910/00000002/`; texture corruption on non-native translation layers | Zero-copy UMA `readback_mode = "fast"` (**P0-2**); native `xenos_sample_positions` + Tier-A/Tier-B decal bias (**P0-3**); `xam.license_mask = -1` & Disc 2 content mount (**P0-6**); native `MTL4` direct MSL 4.1 (zero MoltenVK/MSC translation corruption). |
| **`394F07D4`** | *Diablo III: Reaper of Souls – UEE* (Blizzard) | Notorious `account.dat` save corruption causing infinite loops/crashes on relaunch after exit; dense particle/UI bursts; multi-voice XMA2 audio load | Atomic write-temp-`fsync`-`rename` save flushing (**P0-5**); hardware Metal 4 Object+Mesh shaders for `kPointList` particles & `kRectangleList` UI; 100% C++23 AUHAL + bounded `apu.max_queued_frames` (**P1-3**). |
| **`434307D4`** | *Resident Evil 5* (MT Framework 1.4) | Pitch-black lighting/fog in Chapters 4-1 & 4-2 and intense light-flash artifacts in early chapters unless `readback_resolve` (`fast`/`full`) and accurate `7e3` HDR clamping are active | Zero-copy UMA `readback_mode = "fast"` (escalate to `full` if Ch. 4-1/4-2 requires sync) (**P0-2**); bit-exact `7e3` `[0.0, 31.875]` clamping & Kijuju LUT fidelity in Tier-A programmable blend / Tier-B ROV; `MTLMathModeSafe` (**P0-4**). |
| **`43430840`** | *Resident Evil: Revelations 2* (MT Framework 2.x) | Early init failures, black screens, and post-loading crashes observed on Xenia & XeniOS Metal; deferred MRT G-buffer + `20e4` reversed-Z depth precision sensitivity | Guest A64 SEH/`RtlUnwind` + deterministic A64 tables (**P0-1**); `mount_cache` hardening (**P0-5**); exact `20e4` reversed-Z + native `oDepth` routing (**P0-3**) + `MTLMathModeSafe` + `preserveInvariance = YES` (**P0-4**). |
| **`545407F8`** | *Midnight Club: Los Angeles* (RAGE) | Random "Graphics device lost" GPU hangs during intense events (e.g., DUB events); car reflection & environmental flicker bugs; road decal Z-fighting; multi-stream XMA2 radio/engine audio | Explicit `Metal4BarrierTracker` (`Device \| ResourceAlias`) preventing GPU faults on `memexport` decals & dynamic car-paint cube maps; Tier-B ROV polygon-offset parity (**P0-3**); `xenia-edge`-informed reflection shader audit; bounded XMA2 AUHAL queue (**P1-3**). |

---

## 4. Competitive Benchmarking & Visual-Comparison Protocol

X-Metal's verification system already establishes **original retail Xbox 360 hardware** as the single source of visual truth via [tests/playtest/reference_specs/README.md](file:///Users/patricedery/Coding%20projects/x-metal/tests/playtest/reference_specs/README.md). Peer emulators (`xenia-edge`, `xenia-canary`, `macXenos`, `XeniOS`) are valuable **strictly as a Tier-2 secondary diagnostic & competitive performance benchmark**, never as visual ground truth.

### 4.1 Strict Truth Hierarchy (Real Hardware Always Wins)

```mermaid
flowchart TD
    T1["TIER 1 — ABSOLUTE VISUAL GROUND TRUTH<br/>Original Retail Xbox 360 Hardware<br/>(tests/playtest/reference_specs/*.reference.toml + .local-baselines/.../reference/*.png)"]
    T2["TIER 2 — SECONDARY DIAGNOSTIC TRIANGULATION<br/>Peer Emulators on Same Host / Reference PC<br/>(xenia-edge, macXenos, XeniOS on Apple M6; xenia-canary D3D12 ROV on Windows)"]
    DEC{"Do Real Xbox 360 Hardware and a Peer Emulator Disagree?"}
    RULE["REAL XBOX 360 HARDWARE OVERRIDES 100% OF THE TIME.<br/>Log peer discrepancy as a peer-emulator bug; NEVER tune X-Metal to match a peer artifact!"]
    TRI["Use Peer Agreement/Disagreement Strictly to Isolate Root Cause:<br/>- X-Metal != Hardware AND Peer == Hardware -> X-Metal bug (fix X-Metal)<br/>- X-Metal == Peer != Hardware -> Shared HLE/title quirk (fix X-Metal against Hardware)<br/>- X-Metal == Hardware AND Peer != Hardware -> Verified X-Metal Fidelity Win!"]

    T1 --> DEC
    T2 --> DEC
    DEC -->|"Disagreement"| RULE
    DEC -->|"Diagnostic Triangulation"| TRI
```

**Concrete Cases Where Real Xbox 360 Hardware MUST Override Peer Emulators:**
1. **`7e3` HDR Bloom, Exposure & Tone-Mapping:** Peer emulators running host-RT (`rtv`/`fbo`) or imprecise `R11G11B10F` approximations clip or blow out specular bloom in *Halo 4*, *RE5*, and *Midnight Club: LA*. Only retail Xbox 360 captures define authentic bloom intensity and LUT grading.
2. **Missing `readback_resolve` Effects:** Comparing against a peer build running `readback_resolve = "none"` can mask missing *Forza 4* car thumbnails/reflections or broken *RE5* Chapter 4-1/4-2 lighting.
3. **Shader-Translation / MoltenVK / MSC / `spirv2air` Artifacts:** Color-channel swaps, cutscene glitches, or decal Z-fighting seen in `xenia-edge`/`XeniOS`/`macXenos` builds must never be treated as expected behavior.
4. **Community Patches, Upscalers & Frame-Gen:** Peer runs with 60 FPS patches (*Midnight Club LA*), disabled motion blur, FSR/SGSR1, or ZeroFG alter visual/temporal fidelity; visual accuracy audits compare **unpatched native-resolution X-Metal output** against **original retail Xbox 360 hardware**.

### 4.2 Repeatable Competitive Benchmarking Protocol (Same-Host Apple M6)

All benchmark outputs and local comparison captures live exclusively under the **`.gitignore`d `.local-baselines/benchmarks/`** directory (never committed or bundled; `games/` remains strictly read-only).

#### Step 1 — Controlled Build & Environment Baseline
- **X-Metal Build:** Use the **`macos-arm64-profile`** preset (`-O2 -g -fno-omit-frame-pointer -DXMETAL_PROFILE=1`) for Instruments / Metal System Trace profiling, and **`macos-arm64-release`** (`-O3 -flto=thin -DNDEBUG`) for pure FPS / frame-time / power-draw benchmarks.
- **Host Controls (Same Apple Silicon Mac — e.g., Apple M6, 16 GiB UMA, macOS 27.2):**
  - AC power connected, Low Power Mode off, identical display resolution & refresh rate (120 Hz ProMotion), macOS Game Mode active (`LSSupportsGameMode = YES`), background apps closed.
  - Run **both Cold Boot** (empty shader & `.xmaot` cache — measures compile stutter!) and **Warm Boot** (populated `MTL4Archive` + `.xmaot` — measures steady-state gameplay!).

#### Step 2 — Quantitative Metrics Matrix (X-Metal vs. `xenia-edge` / `macXenos` / `XeniOS`)

| Metric Category | Exact Measurements | Target X-Metal Advantage Over Peers |
| :--- | :--- | :--- |
| **Frame Pacing & Throughput** | `avg_fps`, `1% low FPS`, `0.1% low FPS`, `p95`/`p99` frame time (ms), dropped VBlanks | Eliminates cold/warm shader & JIT hitches via Tier-2 `.xmaot` + unspecialized `MTL4` PSOs + `MTL4Archive` |
| **Cold-Boot & Shader Stutter** | Time-to-first-frame (ms), total shader compilation wall-time, max single-frame stutter spike during first 120 s | Direct `UCODE → MSL 4.1` + Efficiency-core `MTL4Compiler` beats multi-stage `SPIR-V → DXIL → AIR` / SPIRV-Cross |
| **Memory & UMA Footprint** | Peak resident memory (`phys_footprint` via `xcprof` / Instruments `Allocations`), page-fault count (`SIGSEGV`/Mach traps/sec) | Zero 16 KiB writewatch `SIGSEGV` storms (128 KiB dirty table + `FEAT_CRC32`); zero duplicated 512 MiB GPU mirror |
| **GPU Efficiency & Thermals** | GPU utilization %, TBDR bandwidth (Metal System Trace), Tier-A vs. Tier-B pass ratio, SoC package power (W) | Tier-A `Memoryless` TBDR + Tile Shader resolve slashes DRAM bandwidth vs. full-frame ROV or host-copy RT |
| **Visual Fidelity vs. Real Hardware** | `ref_structural_ssim`, `ref_color_hist_distance`, `tile_seam_score` from `xmetal-cli --stage=playtest` against `tests/playtest/reference_specs/<TITLE_ID>.reference.toml` | Exceeds calibrated real-hardware thresholds across all 6 retail titles; Tier-A vs. Tier-B verified via `FrameQualityAnalyzer::CompareTierFrames()` |
| **Audio Latency & Stability** | AUHAL underrun/glitch count, end-to-end XAudio2-to-CoreAudio buffer latency (ms) | 100% C++23 AUHAL + `os_workgroup_t` + `AudioWorkIntervalCreate` targets zero dropouts at 2.67–5.33 ms |

#### Step 3 — Standardized Visual-Diagnostic Triage Loop
1. **Run X-Metal Playtest Harness Against Real Xbox 360 Reference Spec:**
   ```bash
   ./build/macos-arm64-profile/bin/xmetal-cli \
     --stage=playtest \
     --title="./games/<TITLE_PATH>" \
     --playtest-script=tests/playtest/templates/title_boot_and_press_start.playtest.toml \
     --playtest-ref-spec=tests/playtest/reference_specs/<TITLE_ID>.reference.toml \
     --playtest-out=.local-baselines/playtest/<TITLE_ID> \
     --playtest-capture-gputrace-on-error
   ```
2. **Audit Against Real Hardware First:** Inspect `.local-baselines/playtest/<TITLE_ID>/playtest_report.json` (`ref_structural_ssim`, `ref_color_hist_distance`, `tile_seam_score`, `issues[]`) and review `frames/*.png` + `_diff.png` side-by-side with `.local-baselines/playtest/<TITLE_ID>/reference/<checkpoint>.png`.
3. **Internal Tier-A vs. Tier-B Isolation:** Before consulting any external emulator, run `FrameQualityAnalyzer::CompareTierFrames()` (or `--gpu-edram-mode=tier_b` + `--gpu-readback-mode=full`) and inspect `.gputrace` in Xcode Metal Debugger to determine whether a glitch originates in Tier-A TBDR escalation, readback timing, or UCODE→MSL translation.
4. **Optional Tier-2 Peer Emulator Triangulation:** If a visual or behavioral anomaly persists even under `tier_b` + `full` readback, capture the identical checkpoint scene in a local `xenia-edge` / `macXenos` / `xenia-canary` (D3D12 ROV) run under `.local-baselines/benchmarks/peer_captures/<TITLE_ID>/`:
   - If the peer matches **real Xbox 360 hardware** while X-Metal diverges → file a targeted X-Metal CPU/UCODE/Metal4/Kernel bug.
   - If the peer exhibits the **exact same bug** vs. real Xbox 360 hardware → investigate shared HLE kernel/game-quirk assumptions (e.g., `license_mask`, `mount_cache`, `account.dat`, or Xenos register edge case) and engineer a clean-room fix in X-Metal that beats the peer!
   - If X-Metal matches **real Xbox 360 hardware** while the peer diverges → record the verified fidelity win in `.local-baselines/benchmarks/summary.json` (never altering `tests/playtest/reference_specs/`).

---

## 5. Verification Summary & Sources

All 11 target repositories were verified via live web search during this clean-room survey (no external repositories were cloned into the workspace):

1. `https://github.com/xenia-project/xenia` (`BSD-3-Clause`)
2. `https://github.com/xenia-canary/xenia-canary` (`BSD-3-Clause`)
3. `https://github.com/AdrianCassar/xenia-canary` (`BSD-3-Clause`, paired with `AdrianCassar/Xenia-WebServices`)
4. `https://github.com/has207/xenia-edge` (`BSD-3-Clause`)
5. `https://github.com/bourbonicfisky/macXenos` (Xenia-derived BSD lineage*; native macOS Metal rewrite)
6. `https://github.com/xenios-jp/XeniOS` (`BSD-3-Clause`, paired with `xenios-jp/spirv2air`)
7. `https://github.com/xenon-emu/xenon` (`GPL-2.0-only` — strict NO CODE COPYING)
8. `https://github.com/Ashnar2602/X360-Mobile---OFFICIAL` (binary APK release hub — strict NO CODE COPYING)
9. `https://github.com/Yebot32/xenra` (mixed `GPL-2.0` `xemu` + `BSD-3-Clause` `Xenia Edge` — strict NO CODE COPYING)
10. `https://github.com/rfandango/XenDroid` (Xenia-compatible BSD lineage*; Kotlin + Xenia Edge Android port)
11. `https://github.com/phforner0/Xendroid-Plus` (`AGPL-3.0-or-later` + mixed third-party — strict NO CODE COPYING)
