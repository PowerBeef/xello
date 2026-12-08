# Product: Xello

<!-- impeccable:product-schema 1 -->

## Platform

macos

- **Target OS Floor:** macOS 27.0+ (`LSMinimumSystemVersion = 27.0`, verified on macOS 27.2.1 / `MacOSX27.2.sdk`)
- **Hardware Floor:** Apple Silicon (`arm64`) with **`MTLGPUFamilyApple9`+ (Apple M3, M4, M5, M6) + `MTLGPUFamilyMetal4`** — enforced unconditionally at launch (`HardwareCheck.enforceMinimumFloor()`), with runtime capability tiering for M5 (`Apple10`) / M6 (`Apple11`) Neural Accelerators (shipping MXFP8/MXFP4 `MTLTensor` neural optical flow for `MTL4FXFrameInterpolator`), `FEAT_AFP` / `FEAT_CSSC` / `FEAT_RPRES`, and M6 3-tier `2 Super + 4 Performance + 6 Efficiency` core topology.
- **Native Stack:** Single-window Swift 6.4.2 (`XelloApp`, SwiftUI + AppKit macOS 27 Liquid Glass) over a pure C99/C++23 facade (`XelloBridge`) driving 16 acyclic C++23 emulation libraries (`xello::*`, including `xello-net`) and static/runtime Metal 4.1 (`MTLLanguageVersion4_1`) shaders (`XelloShaders.metallib`).
- **Distribution:** Direct macOS distribution via a Hardened Runtime–signed, Apple-notarized, Gatekeeper-verified Developer ID DMG (`com.xello.emulator`).

---

## Users

### Primary Audience: Apple Silicon Mac Gaming Enthusiasts
- **Situation:** macOS 27 users on Apple Silicon (M3–M6 MacBook Pro, Mac Studio, iMac, Mac mini) who legally own Xbox 360 discs, digital packages, or personal dumps and want to play them natively on their Mac with modern display and controller ergonomics — without Windows VMs, Wine/CrossOver wrappers, MoltenVK translation layers, or manual config-file editing.
- **Job to Be Done:** Point Xello at an existing read-only library folder (or open a single title), launch straight into smooth 60/120 Hz ProMotion gameplay upscaled cleanly to Retina/4K with native Xbox or DualSense controller rumble and Guide-button pause controls, and tweak per-game graphics or compatibility settings only when desired.

### Secondary Audience: Game Preservationists & Emulation Engineers
- **Situation:** Technical enthusiasts, archival preservationists, and contributors verifying Xbox 360 hardware fidelity (Xenos R500 10 MiB eDRAM aliasing, `7e3` FP10 HDR, `20e4` depth, Xenon 6-thread VMX128 execution, multi-disc GDFX images) and maintaining declarative per-TitleID compatibility profiles (`profiles/<TitleID>.toml`) and load-time patches (`patches/*.patch.toml`).
- **Job to Be Done:** Inspect TitleID metadata, active CVar precedence, eDRAM Tier-A/Tier-B escalation ratios, Tier-2 AOT `.xlaot` and `MTL4Archive` shader cache footprints, Apple Silicon hardware capabilities, and Metal `.gputrace` frame captures without leaving the native macOS workspace.

---

## Product Purpose

**Xello** is a ground-up, from-scratch Xbox 360 emulator engineered specifically for Apple Silicon Unified Memory Architecture (UMA), macOS 27, and Metal 4.1.

Legacy Xbox 360 emulators carry Windows, x86-64, and discrete PCIe GPU assumptions (4 KiB OS page-fault write-watching, duplicated GPU memory staging, geometry shaders, MoltenVK/SPIR-V translation, and Win32/SDL audio/input shims) that fight Apple Silicon hardware. Xello exists to make Xbox 360 preservation and play feel like a **first-class native macOS 27 application**: instant launch, zero-copy 512 MiB UMA sharing, TBDR-first eDRAM rendering with automatic bit-exact ROV escalation, silent background Tier-2 AOT and `MTL4Archive` caching on Efficiency cores, and an interface that stays crisp and utilitarian while browsing (`Operate`) and disappears completely once gameplay begins (`Experience`).

**What Success Means:**
- A user adds a folder of legally owned `.iso` (Redump XGD3/XGD2 or trimmed XISO), `.zar`, STFS, GOD/SVOD, or extracted `default.xex` titles and launches into playable gameplay in two interactions.
- During active gameplay, Xello's UI gets completely out of the way — zero visible chrome and zero WindowServer Liquid Glass compositing overhead competing with `MTL4CommandQueue`.
- Warm launches resume in sub-second time with zero gameplay shader or JIT stutters, clean 48 kHz AUHAL audio, native controller haptics, and bounded memory footprint on a 16 GiB Mac.

---

## Positioning

Xello's defining mechanism cannot be truthfully copied by cross-platform wrappers or compatibility layers:
1. **Apple Silicon UMA & Pure Metal 4.1 Native Engine:** Single permanently-RW 512 MiB physical backing wrapped in one zero-copy `MTLStorageModeShared` `MTLBuffer`, direct `Xenos UCODE -> SSA IR -> MSL 4.1` compilation via `MTL4Compiler`, Two-Tier 10 MiB eDRAM (Memoryless TBDR fast path + per-pass `[[raster_order_group]]` bit-exact fallback), Metal 4 Object+Mesh shaders for primitives/tessellation, and inline `MTL4FX*` upscaling/frame interpolation + native EDR/HDR on XDR displays.
2. **Turnkey Hybrid ARM64 Execution:** Instant Tier-1 `MAP_JIT` boot paired with automatic Efficiency-core Tier-2 `.xlaot` persistent AOT caching — zero gameplay W^X toggles on warm boot and zero manual reverse-engineered jump tables required.
3. **100% Native macOS 27 Platform Integration:** Pure C++23 real-time CoreAudio AUHAL (`os_workgroup_t` + `AudioWorkIntervalCreate` + Accelerate `vDSP`), native `GameController` + dual-motor `GCDeviceHaptics` + macOS 27 `GCControllerHomeButtonSettingsManager` Xbox Guide-button integration, `LSSupportsGameMode = YES`, `CAMetalDisplayLink` 120 Hz ProMotion VRR, and a Swift 6.4.2 Liquid Glass shell designed strictly around `Operate` vs. `Experience` mode separation.

---

## Core User Journeys

### Journey 1: Library Discovery & Per-Title Launch (`Operate` Mode)
1. **First Launch (Empty Library):** Xello launches cold in `< 600 ms` into the native macOS `NavigationSplitView` Library. When no games folder is configured, an instructive empty state teaches the user to add a read-only games folder (`File > Add Games Folder...`, `⇧⌘O`) or open an individual game container (`File > Open Game...`, `⌘O`), listing every supported format (`.iso` XGD3/XGD2/XISO, `.zar`, STFS, GOD/SVOD, `default.xex`).
2. **Background Indexing:** Selecting a folder triggers an off-main `@concurrent` scan that discovers titles, validates GDFX/STFS/XEX2 headers read-only, parses TitleID hex (e.g., `4D530919`), matches bundled `profiles/<TitleID>.toml` compatibility notes, and groups multi-disc releases (e.g., *Halo 4* Disc 1 + Disc 2) without blocking `@MainActor` scrolling or search.
3. **Inspect & Launch:** Users search/filter by title or TitleID, inspect per-title metadata and TOML CVar overrides in the right-hand inspector without opening a modal, and launch immediately via double-click, Return, or the primary Play control.

### Journey 2: Instant Play Viewport (`Experience` Mode)
1. **Mode Transition:** Launching a title transitions cleanly into `Experience` mode: an edge-to-edge Metal 4.1 `CAMetalLayer` viewport synchronized to `CAMetalDisplayLink` (30–120 Hz ProMotion VRR) with macOS Game Mode active in full screen (`LSSupportsGameMode = YES`).
2. **Zero-Chrome Execution:** During active unpaused gameplay, **all Liquid Glass surfaces, toolbars, and floating HUD overlays are explicitly hidden and unmounted from the view hierarchy** so WindowServer backdrop blurs never contend with `MTL4CommandQueue`.
3. **Warm-Boot Responsiveness:** Cached Tier-2 `.xlaot` blocks and `MTL4Archive` binary pipelines load in `< 500 ms` with zero gameplay W^X toggles; uncached shaders compile asynchronously on Efficiency cores.

### Journey 3: Quick Pause, Xbox Guide & Performance HUD (`Experience` Overlay)
1. **Summon:** Pressing the controller **Xbox Guide / Home button** (routed in-app via macOS 27 `GCControllerHomeButtonSettingsManager`), pressing `Esc`, or invoking `Emulation > Pause / Resume` (`⌘P`) pauses guest execution and mounts the translucent Liquid Glass Quick Pause HUD over the paused Metal frame.
2. **Action & Telemetry:** From the Quick Pause overlay, the user can **Resume**, **Reset** (`⌘R`), open **Settings** (`⌘,`), toggle the compact **Performance HUD** (`⌥⌘H` — FPS, frametime ms, eDRAM Tier-A/Tier-B pass state, MetalFX/EDR status, AOT/shader cache state, AUHAL latency), or **Stop** (`⌘.`) to unload cleanly back to the Library.
3. **Resume Cleanup:** Resuming immediately unmounts the Quick Pause Liquid Glass container from the view hierarchy, returning GPU compositing overhead to `0%`.

### Journey 4: Controller & macOS 27 Guide-Button Configuration (`Operate` Settings)
1. **Plug-and-Play 4-Player Status & Optional Anti-Drift Deadzones:** Opening **Settings > Input** displays all 4 fixed controller slots (`InlineArray<4, ControllerSlot>`) showing connection status, controller type (`Xbox Wireless`, `DualSense`, `Switch Pro`, `MFi`, or `Keyboard Fallback`), battery level, and hardware capabilities (dual-handle `GCDeviceHaptics`, Xbox Impulse Triggers, DualSense Adaptive Triggers, Elite paddles), alongside a `"Test Rumble"` check and optional **Anti-Drift Deadzones (`0%–25%`)** for Left Stick, Right Stick, and Triggers (defaulting to **`0%`** raw 1:1 hardware passthrough so games apply their own native deadzones).
2. **Zero-Friction Guide Button Setup:** Xello inspects live macOS 27 Home/Guide button routing via `GCControllerHomeButtonSettingsManager` (`xello_engine_query_guide_button_action`). If macOS still intercepts the Guide button (`System Default`) rather than deferring to Xello (`Defer to App`), the UI explains the state plainly and offers a single `"Open Controller Settings"` button invoking `openControllerHomeButtonSettingsForActivity:GCControllerHomeButtonSettingsCustomizeInAppActionActivity error:` (`xello_engine_open_guide_button_settings`) directly into macOS System Settings.

### Journey 5: Graphics, MetalFX 4.1, EDR/HDR & eDRAM Tuning (`Operate` Settings & Inspector)
1. **Global Defaults:** Under **Settings > Graphics** and **Settings > Audio**, users configure:
   - **MetalFX 4.1 Upscaler & Neural Optical Flow:** `Off`, `Spatial` (default — 100% title compatibility), or `Temporal` (opt-in enhanced), plus an independent opt-in **Frame Interpolation** toggle with honest ghosting/HUD-artifact guidance and Apple M5/M6 (`Apple10`+) **Neural Optical Flow** (`auto`, `off`, `mxfp8`, `mxfp4`) supplying dense GPU motion vectors and HUD reactive masks.
   - **Display & HDR:** Native **EDR / HDR** toggle for XDR displays (`RGBA16Float` / `extendedLinearDisplayP3`) and **Target FPS / ProMotion VRR** cap (`30`, `60`, `120`, `Uncapped`).
   - **10 MiB eDRAM Mode:** `Auto` (Tier-A Native TBDR with automatic per-pass Tier-B ROV escalation — default), `Tier-A (TBDR Fast Path)`, or `Tier-B (Bit-Exact ROV)`.
   - **Audio (AUHAL):** Live hardware latency/buffer-size/workgroup status readout, **Force Stereo (5.1 → 2.0 via `vDSP`)** toggle, and **Mute** toggle.
2. **Per-Title Overrides:** The Per-Game Inspector lets users inspect or customize `profiles/<TitleID>.toml` CVar overrides (precedence: `CLI > Env > Per-TitleID TOML > Global TOML > Built-in Defaults`) without altering global preferences.

### Journey 6: Hardware Diagnostics & Cache Management (`Operate` Diagnostics & System Settings)
1. **Hardware Diagnostics (`View > Show Hardware Diagnostics`, `⌥⌘D`):** Opens a structured native diagnostics view displaying the verified Apple Silicon GPU tier (`Apple9` M3/M4, `Apple10` M5, `Apple11` M6), Neural Accelerator support, `XelloShaders.metallib` integrity, CPU brand, core topology (`3-tier Super+Performance+Efficiency` vs `2-tier`), unified memory size, 16 KiB page / 128 B cache line geometry, ARM64 ISA feature flags (`LSE`, `LSE2`, `CRC32`, `FRINTTS`, `AFP`, `CSSC`, `FEAT_RPRES`), and `MAP_JIT` W^X status.
2. **Cache Management (**Settings > System**):** Inspects on-disk footprint and warm-load metrics for Tier-2 AOT `.xlaot` caches and `MTL4Archive` shader binary archives, toggles caching, and clears per-title or global caches cleanly with explicit confirmation and immediate size feedback.

---

## Capabilities and Constraints

### Confirmed Technical Capabilities
- **Supported Game Containers (Read-Only):** Redump XGD3 `.iso` (`0x02080000`), Redump XGD2 `.iso` (`0x0FD90000`), trimmed XISO `.iso` (`0x00000000` + legacy offsets), Zstandard `.zar` (`DiscZArchiveDevice`), STFS (`StfsContainerDevice`), multi-file GOD/SVOD (`XContentContainerDevice`), and extracted title directories containing `default.xex` (`HostPathDevice`), including runtime multi-disc swap support.
- **Bridge Contract (`XelloBridge`):** Narrow C99 ABI (`include/xello/bridge/xello_bridge.h`) wrapped in Swift 6.4.2 `~Copyable` RAII handles (`EngineHandle`), `Span`/`RawSpan` telemetry readers, heap-free `InlineArray` slot/ring buffers, and `@c` (SE-0495) callbacks.
- **Configuration Precedence:** Typed CVar system (`config/default.config.toml`) enforcing strict deterministic precedence: `CLI > Environment > Per-TitleID TOML > Global TOML > Built-in Defaults`.

### Binding Architectural & Legal Constraints
- **Strict No-Code-Copying & Zero-Firmware Policy:** Core HLE (`xboxkrnl.exe`, `xam.xex`, `xbdm.xex`) is 100% original from-scratch BSD-3-Clause code and boots titles with **zero proprietary Xbox 360 firmware, BIOS, NAND, KeyVault, or console CPU keys required or bundled**. Optional user-supplied system assets (such as fonts or avatar/UI containers) may only be mounted read-only at runtime as opt-in and are never required or distributed.
- **Read-Only User Game Directories & Canonical Save Storage:** User game folders (including local test corpora `games/` — 10 local retail titles / 11 packages — and `SystemUpdate/`) are **strictly read-only**. Xello never writes, renames, touches, or deletes files inside any user-selected game folder. Canonical XAM save data (`~/Library/Application Support/Xello/content/<XUID>/<TitleID>/00000001/`), installed STFS DLC/Title Updates (`content/0000000000000000/<TitleID>/<contentTypeHex>/`), `.xlaot` AOT caches, `MTL4Archive` shader caches, user global config, and user per-title TOML overrides (layered on top of bundled `profiles/`) are stored exclusively under macOS standard app data/cache directories (`~/Library/Application Support/Xello/` and `~/Library/Caches/Xello/`).
- **Verified Hardware Baseline:** Offline and live Metal 4.1 verification covers `10/10` independent BSD-3-Clause hardware micro-test ROM goldens (`xello-cli --headless --verify-golden --gpu=metal4`) alongside our 50-title multi-engine compatibility matrix (`docs/COMPATIBILITY_MATRIX.toml`).
- **Zero Telemetry Exfiltration & Offline-First:** Xello makes zero outbound analytics, crash-reporting, telemetry, or license-verification network requests. All runtime diagnostics remain strictly local on the user's Mac.
- **LGPL-2.1 Packaging & Hardened Runtime Hygiene:** Original first-party Xello source is BSD-3-Clause; LGPL-2.1 libraries (`libmspack`, minimal XMA/XMA2-only `ffmpeg-xma`) ship exclusively as embedded, Team-ID-matched signed `.dylib`s under `Xello.app/Contents/Frameworks/`. Minimal entitlement: `com.apple.security.cs.allow-jit = true` only (`com.apple.security.app-sandbox` omitted; Library Validation active; `allow-unsigned-executable-memory` forbidden).
- **Strict `swift-mlx` Guardrail:** `swift-mlx` is completely absent from `XelloApp`'s emulation hot path.
- **Hard Platform Cutoff:** Systems lacking `MTLGPUFamilyApple9` or `MTLGPUFamilyMetal4` (or below macOS 27.0) are explicitly unsupported and presented with a clear, actionable hardware-requirements error screen rather than degraded fallback rendering.

---

## Brand Commitments

- **Name & Identifier:** **Xello** · Bundle ID `com.xello.emulator` · License **BSD-3-Clause**.
- **Voice & Copy Tone:** Direct, technically accurate, calm, and respectful of user intelligence. Controls name their exact action ("Add Games Folder", "Open Controller Settings", "Clear Shader Cache"). Errors name the exact failure and the concrete recovery step. Never hype, never cute mascot copy, never vague "Something went wrong" alerts.
- **No Fabricated Claims:** Product UI and documentation state only verified hardware/engine facts (e.g., honest caveat that `MTL4FXFrameInterpolator` can exhibit HUD/fast-foreground ghosting when games lack per-object motion vectors).

---

## Product Principles

1. **Disappear Into the Game (`Operate` vs. `Experience`):** When managing titles, controllers, or profiles, act like a rock-solid native macOS utility. The instant a game runs unpaused, step aside completely — zero chrome, zero blur passes, zero frame-budget contention.
2. **Zero-Config Default, Deep Escape Hatch:** Sensible defaults (`MetalFX Spatial`, `eDRAM Auto`, `EDR On`, `Tier-2 AOT On`, `120 Hz VRR`) deliver immediate fidelity out of the box, while preservationists can override any CVar per TitleID cleanly via declarative TOML.
3. **Never Surprise the Hardware Budget:** Respect Apple Silicon's unified memory (`<= 3.5 GiB` peak RSS), GPU command queue (`0%` overlay compositing during play), audio real-time deadlines (100% C++23 AUHAL), and Efficiency vs. Super/Performance core isolation.
4. **Zero-Firmware & Read-Only Integrity:** Treat user game libraries as sacred read-only archives, ship zero proprietary console assets, collect zero user telemetry, and keep security entitlements minimal.
5. **Native macOS 27 Citizen:** Honor macOS menus, keyboard shortcuts, Settings scenes, VoiceOver, Reduced Transparency, Reduced Motion, Increased Contrast, and Game Mode — never invent alien cross-platform UI patterns when macOS provides a sharper native affordance.

---

## Measurable UX & Quality KPIs

| Metric | Target Threshold | Verification Method |
| :--- | :--- | :--- |
| **Cold App Launch to Interactive Library** | **`< 600 ms`** | Instruments `App Launch` (`memorydetective` `analyzeAppLaunch`) on `Profile` build |
| **Active Gameplay Liquid Glass GPU Overhead** | **`0%`** (0 mounted `NSGlassEffectView` / `.glassEffect()` layers while unpaused) | `Metal System Trace` + `cua-driver` `verify_state` mount/unmount assertions |
| **Peak Unified Memory Footprint (AAA Gameplay)** | **`<= 3.5 GiB` RSS** on 16 GiB Apple Silicon Mac (incl. 512 MiB UMA guest RAM + caches) | `memorydetective` `analyzeMemoryFootprint` + `captureMemgraph` |
| **Session Lifecycle Leak Hygiene** | **`0` retain cycles & `0` abandoned `MTLBuffer`/`MTLTexture`/session allocations** | 5 consecutive load -> play -> pause/HUD -> unload cycles under `MallocStackLogging=1` (`memorydetective` `verifyFix`) |
| **Warm-Boot Cache Load (`.xlaot` + `MTL4Archive`)** | **`< 500 ms`**, **`0` gameplay W^X toggles**, **`0` hitches > 100 ms**, **`0` hangs > 250 ms** | `xello-cli --stage=full-soak` + Instruments `Animation Hitches` (`analyzeAnimationHitches` / `analyzeHangs`) |
| **Real-Time Audio Output Cadence** | **2.67–5.33 ms** AUHAL buffer (128–256 frames @ 48 kHz), **`0` steady-state underruns** | `XelloAudioTelemetry` + Instruments `Audio System Trace` |
| **Accessibility & Contrast Conformance** | **WCAG AA `>= 4.5:1`** body/label contrast (`>= 3:1` large/UI) in Light, Dark, and Increased Contrast; 100% keyboard + VoiceOver operable; clean Reduce Transparency & Reduce Motion fallbacks | `axiom` `accessibility-auditor` + `cua-driver` AX tree inspection (`tests/ui/`) |
| **Release Gatekeeper & Symbolication Parity** | `spctl -a -vvv` -> `accepted` (`source=Notarized Developer ID`) on `.app` & `.dmg`; **100% UUID parity** between release binary and archived `.dSYM` | `asc notarization validate` + `spctl` + `axiom_xcsym_verify` |

---

## Accessibility & Inclusion

- **Full Keyboard & Gamepad Operability:** Every core journey (browsing Library, searching, opening Settings, launching a game, summoning/navigating Quick Pause HUD, inspecting Diagnostics) works seamlessly via keyboard shortcuts, macOS Full Keyboard Access (`Tab` / arrow keys / `Return` / `Esc`), and connected game controllers in the Quick Pause overlay.
- **VoiceOver First-Class Support:** Every interactive control carries a deterministic `accessibilityIdentifier`, concise human-readable `accessibilityLabel`, contextual `accessibilityValue` (e.g., `"Spatial"`, `"Auto (Tier-A + Tier-B)"`, `"Connected, 85% battery"`), and `accessibilityHint` where action outcomes are non-obvious.
- **System Visual & Motion Preferences:** Xello respects macOS **Light/Dark Appearance**, **Increase Contrast** (`colorSchemeContrast == .increased`), **Reduce Transparency** (`accessibilityReduceTransparency`), and **Reduce Motion** (`accessibilityReduceMotion`) automatically across both SwiftUI and AppKit Liquid Glass surfaces.
- **Legible Technical Telemetry:** All numeric readouts (FPS, frametime ms, memory MiB, audio latency ms, TitleID hex `4D530919`, shader/AOT counts) use fixed-width tabular figures (`.monospacedDigit()` / SF Mono) to eliminate visual jitter during live updates.
