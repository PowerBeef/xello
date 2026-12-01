# Xello macOS 27 App Shell, C99 Bridge & UI QA — Adversarial Architectural Audit

**Audit Scope:** `app/**`, `include/xello/bridge/**`, `src/bridge/**`, `tests/integration/**`, `tests/ui/**` (cross-referenced against `docs/DESIGN.md`, `docs/PRODUCT.md`, `project.yml`, `src/runtime/emulator.cc`, `src/gpu/metal4/display_link.mm`, `src/hid/{mac_input_system,keyboard_driver,gc_driver}.mm`, `include/xello/base/cvar.h`, and Xcode 27.2 AdditionalDocumentation).  
**Target Platform:** macOS 27.0+ (`MacOSX27.2.sdk`), Swift `6.4.2` (`SWIFT_APPROACHABLE_CONCURRENCY = YES`, `SWIFT_DEFAULT_ACTOR_ISOLATION = MainActor`), Metal `4.1` (`MTLGPUFamilyApple9`+ & `MTLGPUFamilyMetal4`).

---

## 1. Executive Verdict by Layer

| Layer | Verdict | Summary |
| :--- | :--- | :--- |
| **`XelloBridge` (`include/xello/bridge/*`, `src/bridge/xello_bridge.cc`)** | **FAIL — Pre-Sprint-2 Fixes Required** | Multiple critical concurrency and lifetime defects: `unique_lock(emulator_rw_mutex)` held across full `Emulator::Initialize()` starves `@MainActor`; raw unretained `CAMetalLayer*` and `XelloEngine*` / `userData` pointers create UAF windows during callback teardown and `Reset`; `RunTitleSession` mutates AppKit (`NSScreen`) and CoreAnimation (`CAMetalLayer` / `CAMetalDisplayLink`) off the main thread; global `CVarSource::kRuntimeOverride` clobbers all per-title `profiles/*.toml` settings; UTF-8 truncation in `CopyCStringBounded` silently erases Swift strings; lacks live playtest/screenshot/GPU-capture hooks already built in C++. |
| **`Services & Concurrency` (`app/Services/*`, `app/Models/*`)** | **FAIL — Pre-Sprint-2 Fixes Required** | Every session-control call (`stop`, `reset`, `launch*`, `clearCaches`, `shutdown`, `deinit`) synchronously joins background threads or runs disk I/O directly on `@MainActor`, guaranteeing hangs `> 250 ms` under live retail workloads. Telemetry polling performs two recursive `FileManager` directory walks on `@MainActor` every 250 ms. Three compounding bugs (`GameLibraryScanner` `??` short-circuit, `forTitleID: nil` on launch, missing `profiles/`/`patches/` bundle resources in `project.yml`) render both bundled and user per-title TOML profiles largely non-functional. |
| **`Viewport & Liquid Glass` (`app/Views/Viewport/*`, `app/Views/Overlay/*`)** | **CONDITIONAL PASS — High-Severity UX & Lifecycle Fixes Needed** | The core **Zero-Gameplay-Glass** invariant holds in active unpaused gameplay (`QuickPauseOverlay` and `PerformanceHudOverlay` use genuine SwiftUI conditional removal; `MetalViewportNSView` calls `removeFromSuperview()`). However, keyboard focus breaks after Resume/Settings, `Esc` cannot dismiss `QuickPauseOverlay`, `flagsChanged` (Shift/Ctrl bindings) and key-repeat filtering are missing, `viewDidChangeBackingProperties()` is unimplemented, and pausing mounts two separate glass containers (AppKit + SwiftUI) violating the Single-Container Batching Rule. |
| **`Operate UI & A11y` (`app/Views/Library/*`, `Settings/*`, `Diagnostics/*`, `Commands/*`)** | **CONDITIONAL PASS — Functional & A11y Gaps** | Clean native macOS 27 Liquid Glass visual architecture (`NavigationSplitView`, `.backgroundExtensionEffect()`, `.scrollEdgeEffectStyle(.soft, for: .top)`, `ToolbarSpacer`, tabular digits), **but** 4 Settings controls are completely unwired no-ops (`resolutionScalePicker`, `rumbleToggle`, `aotCacheToggle`, `shaderCacheToggle`), `LibraryTileView` is unreachable by keyboard (`Tab`/Arrows/`Return`), `⌘F` is unimplemented, `Quick Overrides` destroys existing TOML sections and lacks string escaping, and `settings.tab.*` / `viewport.metalHost` duplicate `accessibilityIdentifier`s across parent/child AX nodes. |
| **`Tests & QA` (`tests/integration/*`, `tests/ui/*`)** | **NEEDS HARDENING** | `XelloAppUITests.swift` renders zero SwiftUI views and asserts only `UserDefaults` (never bridge readback) for Sprint #1 controls; `testEmulatorSessionDeinitZeroRetainCycles` masks the `deinit` UAF by always calling `shutdown()`; `cua_qa_plan.json` / `run_cua_qa.sh` omit all three Sprint #1 UI controls (`settings.readbackModePicker`, `settings.licenseMaskPicker`, `library.xexPicker`), false-pass Audio/System tab switches due to duplicate tab IDs, burn 3.5 s probing unconfigured URL schemes, and never test `Reset`, `Performance HUD`, `Esc` pause/resume, or process-level clean exit. |

---

## 2. Ranked Findings

### CRITICAL Findings

#### [CRIT-1] Synchronous `@MainActor` Thread Joins, Lock Starvation & Disk I/O Guarantee UI Hangs `> 250 ms`
- **Locations:**
  - [EmulatorSession.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/EmulatorSession.swift#L162-L175) (`shutdown()`), [EmulatorSession.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/EmulatorSession.swift#L249-L265) (`launchPackage`), [EmulatorSession.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/EmulatorSession.swift#L312-L338) (`reset()`, `stop()`)
  - [EmulatorSession+Library.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/EmulatorSession+Library.swift#L95-L109) (`clearCaches`)
  - [EmulatorSession+Telemetry.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/EmulatorSession+Telemetry.swift#L18-L81) (250 ms `refreshTelemetry()` + `refreshCacheFootprint()`)
  - [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L721-L745) (`StopActiveSessionLocked` → `session_thread.join()`), [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L786-L815) (`unique_lock(emulator_rw_mutex)` across `Emulator::Initialize`), [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L1989-L2033) (`WaitForBackgroundIdle` + `fs::remove`)
- **Concrete Failure Scenario:**
  1. **Every Launch/Reset Freezes `@MainActor`:** `RunTitleSession` acquires `std::unique_lock emu_lock(engine->emulator_rw_mutex)` at [xello_bridge.cc:786](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L786) and holds it across `engine->emulator->Initialize(cfg)` (tearing down and re-initializing 512 MiB guest RAM, Metal 4 context, AUHAL, and GameController). Simultaneously on `@MainActor`, SwiftUI mounts `MetalViewportNSView` (calling `xello_engine_attach_metal_layer`) and the 250 ms telemetry loop calls `xello_engine_get_runtime_snapshot` / `get_performance_telemetry` / `get_audio_telemetry` / `get_input_telemetry`. Every one of those blocks on `std::shared_lock(engine->emulator_rw_mutex)` — stalling `@MainActor` for the entire `Initialize()` duration (easily `300–800 ms`, violating the `0 hangs > 250 ms` KPI in [docs/PRODUCT.md:128](file:///Users/patricedery/Coding%20projects/x-metal/docs/PRODUCT.md#L128)).
  2. **`Stop` / `Reset` / Re-launch / `Destroy` Synchronously Join Guest Threads on `@MainActor`:** `xello_engine_stop()`, `xello_engine_reset()`, `xello_engine_destroy()`, and even `xello_engine_launch_*_async()` call `StopActiveSessionLocked()`, which executes `engine->session_thread.join()` directly on `@MainActor`. If a retail guest thread is stuck in a tight JIT spin loop, flushing `MTL4Archive`, or awaiting an OS resource, macOS permanently beachballs; if anything during `Emulator::Shutdown()` waits on the main RunLoop (`CAMetalDisplayLink` / AppKit), this becomes an **instant deadlock**.
  3. **`Clear Caches` Blocks `@MainActor` on Efficiency-Core AOT Compilation:** `xello_engine_clear_caches()` calls `aot_cache()->WaitForBackgroundIdle()` ([xello_bridge.cc:2009](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L2009)) and synchronously unlinks cache files on `@MainActor`.
  4. **250 ms `@MainActor` Filesystem Crawl:** `refreshTelemetry()` runs `refreshCacheFootprint()` ([EmulatorSession+Telemetry.swift:72-81](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/EmulatorSession+Telemetry.swift#L72-L81)), performing two `FileManager.default.enumerator` walks on `@MainActor` 4 times per second — even during active unpaused gameplay!
- **Recommended Fix:**
  - Introduce a dedicated serial C++/Swift engine actor or `@concurrent` background worker for all blocking engine lifecycle operations (`initializeEngine`, `launch`, `reset`, `stop`, `clearCaches`, `shutdown`). Never call `session_thread.join()`, `Emulator::Initialize()`, `Emulator::Shutdown()`, or `WaitForBackgroundIdle()` on `@MainActor`.
  - In `xello_bridge.cc`, construct and initialize the replacement `std::unique_ptr<Emulator>` **outside** `emulator_rw_mutex`, then swap the pointer under a microsecond `unique_lock` (or use `std::shared_ptr<Emulator>` atomic snapshots so readers never stall during initialization).
  - Move `refreshCacheFootprint()` off `@MainActor` into a `@concurrent` helper invoked only when Settings > System is visible or after cache clear/session stop — never on a 250 ms gameplay tick.

---

#### [CRIT-2] Use-After-Free in `EngineCallbackBridge` (`@c` Callbacks) and Unretained `CAMetalLayer*` Across Threads
- **Locations:**
  - [XelloEngineHandle.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/XelloEngineHandle.swift#L46-L82), [XelloEngineHandle.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/XelloEngineHandle.swift#L434-L472)
  - [EmulatorSession.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/EmulatorSession.swift#L13-L14), [EmulatorSession.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/EmulatorSession.swift#L155-L159)
  - [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L99), [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L307-L317), [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L391-L403), [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L465-L467), [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L1390-L1395)
- **Concrete Failure Scenario:**
  1. **Unretained `EngineCallbackBridge` UAF on In-Flight Callbacks:** `XelloEngineHandle.registerCallbacks(bridge:)` passes `Unmanaged.passUnretained(bridge).toOpaque()` ([XelloEngineHandle.swift:453](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/XelloEngineHandle.swift#L453)). Both `TransitionSessionState` ([xello_bridge.cc:307-316](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L307-L316)) and the `MacInputSystem` guide-button lambda ([xello_bridge.cc:391-402](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L391-L402)) copy `(cb, ud)` under `callback_mutex`, **release `callback_mutex`**, and then invoke `cb(..., ud)`. If `@MainActor` calls `clearCallbacks()` or drops `EmulatorSession` (where `callbackBridge` is declared *after* `engine` at lines 13–14 and `deinit` does not null `engine` before ARC destroys stored properties) while `session_thread` or `com.xello.hid.gamecontroller` has already copied `ud`, `Unmanaged<EngineCallbackBridge>.fromOpaque(userData).takeUnretainedValue()` dereferences freed memory.
  2. **Unretained `CAMetalLayer*` UAF on Reset/Re-Attach:** `XelloEngineHandle.attachMetalLayer(_:)` passes `Unmanaged.passUnretained(layer).toOpaque()` ([XelloEngineHandle.swift:435](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/XelloEngineHandle.swift#L435)), and `xello_bridge.cc:1393` caches the raw `void* engine->attached_metal_layer` without retaining it (`CFRetain`). During `RunTitleSession` → `ReapplyPreferencesLocked` ([xello_bridge.cc:465-466](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L465-L466)), `metal_layer` is copied out of `meta_mutex` and passed to `AttachPresentationLayer()` on the background thread with zero ownership guarantee if `MetalViewportNSView` is simultaneously dismantled.
- **Recommended Fix:**
  - Add a callback-context destructor hook (`typedef void (*XelloContextReleaseCallback)(void* user_data)`) or wrap callback dispatch in `xello_bridge.cc` using a `std::shared_ptr<CallbackSlot>` + in-flight atomic counter / `std::condition_variable` barrier so `xello_engine_set_*_callback(..., nullptr, nullptr)` and `xello_engine_destroy()` **guarantee** zero callbacks are executing or pending after return. On Swift's side, either pass a retained `Unmanaged.passRetained(bridge)` released by the C destructor callback, or store `callbackBridge` inside an explicit teardown box owned by `XelloEngineHandle` so `callbackBridge` strictly outlives `xello_engine_destroy()`.
  - Retain `attached_metal_layer` with `CFRetain` / `CFRelease` (or strong `CAMetalLayer*` under Obj-C++ ARC) inside `XelloEngine`, never storing an unretained raw `void*`.

---

#### [CRIT-3] Background Thread Mutating AppKit (`NSScreen`) and CoreAnimation (`CAMetalLayer` / `CAMetalDisplayLink`)
- **Locations:**
  - [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L465-L467), [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L786-L806), [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L922-L923)
  - [emulator.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/runtime/emulator.cc#L175)
  - [display_link.mm](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/display_link.mm#L164-L192), [display_link.mm](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/display_link.mm#L238-L284), [display_link.mm](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/display_link.mm#L454-L492)
  - [MetalViewportView.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Viewport/MetalViewportView.swift#L82-L91)
- **Concrete Failure Scenario:**
  `RunTitleSession` executes on the background `xello-session` thread (`xello::base::SpawnThread`). It calls `engine->emulator->Initialize(cfg)` → `QuerySystemMaxEdrHeadroom()` (which dynamically invokes `[NSScreen mainScreen]` and KVC on an AppKit `NSScreen` off the main thread) and then `ReapplyPreferencesLocked()` → `emu->AttachPresentationLayer(metal_layer)` → `ConfigureMetalLayerForPresentation()` (which mutates `layer.device`, `pixelFormat`, `colorspace`, `wantsExtendedDynamicRangeContent`, `EDRMetadata`, `maximumDrawableCount`, `displaySyncEnabled`, `framebufferOnly` directly on the background thread without a `CATransaction` while `MetalViewportNSView.layout()` concurrently writes `layer.contentsScale` and `layer.drawableSize` on `@MainActor`), followed by `[[CAMetalDisplayLink alloc] initWithMetalLayer:layer]` + `[link addToRunLoop:[NSRunLoop mainRunLoop] ...]` from the background thread. Under macOS 27 Main Thread Checker / Thread Sanitizer or rapid window resize during launch/reset, this causes CoreAnimation property races, corrupted drawable formats, or AppKit main-thread assertion failures.
- **Recommended Fix:**
  - Dispatch `QuerySystemMaxEdrHeadroom()`, `ConfigureMetalLayerForPresentation()`, and `CAMetalDisplayLink` attach/reconfigure/invalidate onto the main queue (carefully avoiding synchronous `dispatch_sync(main)` while holding any lock that `@MainActor` might wait on!), or pass the display's EDR headroom (`window.screen?.maximumExtendedDynamicRangeColorComponentValue`) from `MetalViewportNSView` on `@MainActor` through `XelloBridge` whenever the view attaches or moves displays.

---

#### [CRIT-4] Triple-Layered Per-Title Profile Breakage: Bundled & User `profiles/*.toml` Are Silently Ignored in `XelloApp`
- **Locations:**
  - [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L1777-L1779), [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L1813-L1815), [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L1852-L1854) vs. [cvar.h](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/base/cvar.h#L33-L42) & [emulator.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/runtime/emulator.cc#L638-L646)
  - [EmulatorSession.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/EmulatorSession.swift#L203-L213), [EmulatorSession.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/EmulatorSession.swift#L248) vs. [EmulatorSession+Library.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/EmulatorSession+Library.swift#L218-L229)
  - [GameLibraryScanner.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/GameLibraryScanner.swift#L169-L170), [GameLibraryScanner.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/GameLibraryScanner.swift#L183-L188)
  - [project.yml](file:///Users/patricedery/Coding%20projects/x-metal/project.yml#L65-L73)
- **Concrete Failure Scenario:**
  Four compounding defects break Xello's declarative per-TitleID compatibility system end-to-end inside `XelloApp`:
  1. **Startup Global Defaults Clobber All Per-Title Profiles:** `EmulatorSession.applyPreferencesToEngine()` runs at startup and calls `setEdramMode(.auto)`, `setReadbackMode(.auto)`, and `setLicenseMask(.fullRetail)`. In `xello_bridge.cc`, those three functions write into the global `CVarRegistry::Instance()` at **`CVarSource::kRuntimeOverride` (tier `5`)**. When any game boots, `Emulator::ExecuteLoadedTitle()` applies `profiles/<TitleID>.toml` at **`CVarSource::kProfileToml` (tier `2`)** — which `CVarRegistry` **silently rejects** because `5 > 2`! Even untouched global defaults permanently override every title's `gpu.edram_mode`, `gpu.readback_mode`, and `xam.license_mask`!
  2. **User Inspector Overrides Are Never Loaded on Launch:** `EmulatorSession.launchPackage()` calls `resolveEffectiveProfilesDirectory(forTitleID: nil)` ([EmulatorSession.swift:248](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/EmulatorSession.swift#L248)). Because `titleID` is always `nil`, the `userProfilesDir` branch in [EmulatorSession+Library.swift:219-227](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/EmulatorSession+Library.swift#L219-L227) is dead code; launches always pass `bundledProfilesDir` and ignore user overrides saved in `~/Library/Application Support/Xello/profiles/`.
  3. **Library Scanner Never Reads Bundled Profiles for Valid Games:** `GameLibraryScanner.swift:183-188` executes `inspectGamePackage(path:, profilesDir: userProfilesDir) ?? inspectGamePackage(path:, profilesDir: bundledProfilesDir)`. Because `xello_inspect_game_package` returns `0` (`valid = 1`, `has_profile = 0`) even when no profile exists in `userProfilesDir`, the `??` fallback **never executes for any valid game** (and instead double-parses every corrupt file!). Every Library tile loses its bundled `hasProfile`, `engineFamily`, `titleName`, and `defaultEdramMode`.
  4. **Shipped `.app` Bundles Omit `profiles/` and `patches/`:** [project.yml:65-73](file:///Users/patricedery/Coding%20projects/x-metal/project.yml#L65-L73) never copies `profiles/` or `patches/` into `Xello.app/Contents/Resources/`. Outside a repo-root CWD, `resolveBundledProfilesDirectory()` and `resolveBundledPatchesDirectory()` both return `nil`.
- **Recommended Fix:**
  - Write global Settings preferences at `CVarSource::kGlobalToml` (tier `1`) when `"auto"` / global default, and reserve `kRuntimeOverride` strictly for explicit non-Auto overrides (or reset session CVars per launch and layer `Default < Global Preferences < Bundled Profile < User Profile < Explicit Session Override`).
  - Pass **both** `user_profiles_dir` and `bundled_profiles_dir` into `xello_inspect_game_package` and `xello_engine_launch_*_async` (checking user override first, falling back to bundled profile — zero double-mounting of ISOs).
  - Add `profiles/` and `patches/` as folder resources in `project.yml` under `XelloApp.sources`.

---

### HIGH Findings

#### [HIGH-1] Broken Keyboard Focus, Dead Modifier Bindings & Unusable `Esc` in `Experience` Mode
- **Locations:**
  - [MetalViewportView.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Viewport/MetalViewportView.swift#L71-L80), [MetalViewportView.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Viewport/MetalViewportView.swift#L200-L207), [MetalViewportView.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Viewport/MetalViewportView.swift#L231-L236)
  - [QuickPauseOverlay.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Overlay/QuickPauseOverlay.swift#L115-L130)
  - [EmulatorSession.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/EmulatorSession.swift#L376-L383)
  - [keyboard_driver.h](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/hid/keyboard_driver.h#L57-L59), [keyboard_driver.h](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/hid/keyboard_driver.h#L104)
- **Concrete Failure Scenario:**
  1. **Keyboard Input Dies Permanently After First Pause/Resume:** `MetalViewportNSView` calls `window.makeFirstResponder(self)` only once inside `viewDidMoveToWindow()` (synchronously during SwiftUI view insertion, where SwiftUI's own focus reconciliation can immediately steal focus back). Worse, clicking **Resume** (`hud.resumeButton`) or opening/closing **Settings** moves first responder away from `MetalViewportNSView`, and `updateNSView` **never** restores first responder when `isPausedOverlayMounted` transitions `true -> false`. Gameplay keys (`WASD`, `Space`, `Z/X/C/V`) and `Esc` stop working until the user manually clicks the black viewport.
  2. **`Esc` Cannot Dismiss `QuickPauseOverlay`:** [docs/DESIGN.md:300](file:///Users/patricedery/Coding%20projects/x-metal/docs/DESIGN.md#L300) specifies `Resume (Return / Esc / controller A or Guide)`. While `QuickPauseOverlay` is open, `hud.resumeButton` binds only `.keyboardShortcut(.defaultAction)` (`Return`) — NOT `.cancelAction` (`Esc`), and neither `QuickPauseOverlay` nor `EmulationViewportContainer` handles `.onExitCommand` or controller `A`/`B`.
  3. **Holding `Esc` Rapidly Oscillates Pause/Resume:** `MetalViewportNSView.keyDown(with:)` ignores `event.isARepeat`, forwarding every OS key-repeat event to `forwardKeyEvent` → `togglePauseResume()`.
  4. **Left Shift (`LT` alt) & Left Control (`L3`) Are 100% Dead in `XelloApp`:** `KeyboardDriverConfig.install_appkit_monitor` is `false` ([keyboard_driver.h:104](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/hid/keyboard_driver.h#L104)), so AppKit keyboard events flow exclusively through `MetalViewportNSView`. Because `MetalViewportNSView` never overrides `flagsChanged(with:)`, modifier keys defined in `KeyboardBindings` (`mac_vk_left_shift`, `mac_vk_left_control`) can never be triggered.
  5. **Stuck Keys on Window Deactivation / `⌘Tab`:** Neither `resignFirstResponder()` nor `NSWindow.didResignKeyNotification` clears pressed keys (and `MacInputSystem::ResetKeyboardState()` is not exposed in `XelloBridge`). Holding `W` while pressing `⌘Tab` leaves the character running forward forever.
- **Recommended Fix:**
  - Defer `window.makeFirstResponder(nsView)` via `DispatchQueue.main.async` on viewport entry AND whenever `isPausedOverlayMounted` becomes `false` (and on `windowDidBecomeKey` while unpaused).
  - Add `.keyboardShortcut(.cancelAction)` (or `.onExitCommand { session.resume() }`) to `QuickPauseOverlay` and wire controller `A`/`B`/D-pad focus navigation.
  - Filter `guard !event.isARepeat else { return }` in `keyDown(with:)`, skip forwarding `⌘`-modified shortcut presses to guest input, implement `flagsChanged(with:)` for `0x38` (Left Shift) and `0x3B` (Left Control), expose `xello_engine_reset_keyboard_state()`, and call it on `resignFirstResponder` / `windowDidResignKey` / `pause()`.

---

#### [HIGH-2] Four Settings Controls Are Completely Unwired No-Ops (`resolutionScale`, `rumble`, `aotCache`, `shaderCache`)
- **Locations:**
  - [EmulatorSession+Library.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/EmulatorSession+Library.swift#L60-L62) (`updateResolutionScale`), [EmulatorSession+Library.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/EmulatorSession+Library.swift#L76-L78) (`updateRumbleEnabled`)
  - [SystemSettingsView.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Settings/SystemSettingsView.swift#L19-L26) (`settings.aotCacheToggle`), [SystemSettingsView.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Settings/SystemSettingsView.swift#L64-L71) (`settings.shaderCacheToggle`)
  - [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L795) (hardcodes `cfg.enable_aot_cache = true;`)
  - [mac_input_system.mm](file:///Users/patricedery/Coding%20projects/x-metal/src/hid/mac_input_system.mm#L466-L468) (`SetRumbleEnabled` exists in C++ but has no bridge API)
- **Concrete Failure Scenario:**
  A user opens **Settings** (`⌘,`), sets **Internal Resolution Scale** to `2× (1440p)`, disables **Dual-Motor Controller Rumble**, or turns off **Tier-2 AOT Cache** / **Metal 4.1 Shader Cache**. Every control updates `UserDefaults` and renders the new state in SwiftUI, giving false feedback, while **zero calls reach `XelloBridge`** and the emulation core completely ignores all four settings (and `xello_bridge.cc:795` unconditionally forces `cfg.enable_aot_cache = true`).
- **Recommended Fix:**
  - Expose `xello_engine_set_rumble_enabled`, `xello_engine_set_resolution_scale`, `xello_engine_set_aot_cache_enabled`, and `xello_engine_set_shader_cache_enabled` in `xello_bridge.h`, persist them on `XelloEngine` (re-applied on `RunTitleSession` / `Initialize`), and wire all four Settings controls + `applyPreferencesToEngine()` through `XelloEngineHandle` (with live bridge readback assertions in `XelloAppUITests`).

---

#### [HIGH-3] Missing `viewDidChangeBackingProperties()` and Multi-Display / App-Quit Lifecycle Gaps in `MetalViewportNSView` & `XelloApp`
- **Locations:**
  - [MetalViewportView.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Viewport/MetalViewportView.swift#L33-L37), [MetalViewportView.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Viewport/MetalViewportView.swift#L43-L51), [MetalViewportView.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Viewport/MetalViewportView.swift#L82-L91)
  - [XelloApp.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/XelloApp.swift#L6-L46)
- **Concrete Failure Scenario:**
  1. **Stale Scale & EDR Headroom Across Displays:** `MetalViewportNSView` overrides `layout()` and `viewDidMoveToWindow()`, but **never** overrides `viewDidChangeBackingProperties()` (nor observes `NSWindow.didChangeScreenNotification`). Dragging Xello from a 1× external SDR display onto a 2× Liquid Retina XDR MacBook Pro display leaves `metalLayer.contentsScale` at `1.0`, `drawableSize` at half resolution, and `Metal4DisplayLink`'s cached `max_edr_headroom` stuck at `1.0×` until a manual resize occurs.
  2. **Hardcoded EDR on Layer Creation:** `makeBackingLayer()` sets `metalLayer.wantsExtendedDynamicRangeContent = true` unconditionally ([MetalViewportView.swift:46](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Viewport/MetalViewportView.swift#L46)), even when the user disabled Native EDR/HDR.
  3. **No Cooperative App-Termination Teardown:** `XelloApp` has no `@NSApplicationDelegateAdaptor` or `NSApplication.willTerminateNotification` observer calling `session.shutdown()`. Pressing `⌘Q` during live gameplay can terminate the process without detaching `CAMetalLayer`, stopping `session_thread`, or flushing `.xlaot` / `MTL4Archive` caches cleanly.
  4. **Fragile `deinit` Actor Assumption:** `MetalViewportNSView.deinit` calls `MainActor.assumeIsolated { tearDown() }` ([MetalViewportView.swift:34](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Viewport/MetalViewportView.swift#L34)); if ARC ever releases the view off the main thread, Swift traps immediately.
- **Recommended Fix:**
  - Override `viewDidChangeBackingProperties()` in `MetalViewportNSView` to update `metalLayer.contentsScale`, `drawableSize`, and notify the engine to refresh EDR headroom (`ReconfigureLayer`).
  - Add an `@NSApplicationDelegateAdaptor` in `XelloApp` implementing `applicationWillTerminate` to trigger clean `session.shutdown()` (and `applicationShouldTerminateAfterLastWindowClosed` if desired).
  - Replace `MainActor.assumeIsolated` in `MetalViewportNSView.deinit` with Swift 6.2+ `isolated deinit` (or perform teardown deterministically in `viewDidMoveToWindow(nil)` + `dismantleNSView`).

---

#### [HIGH-4] Session State Machine Races & Re-Entrant Lock Deadlock Risk in `xello_bridge.cc`
- **Locations:**
  - [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L721-L745), [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L817-L858), [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L1562-L1625)
  - [EmulatorSession.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/EmulatorSession.swift#L288-L297)
- **Concrete Failure Scenario:**
  1. **`STOPPING` Overwritten by `RUNNING`:** `RunTitleSession` checks `stop_requested` at line 817, passes, and is preempted before line 823. `StopActiveSessionLocked` sets `stop_requested = true` and transitions `session_state` to `STOPPING`. `RunTitleSession` resumes at line 823 and calls `TransitionSessionState(engine, XELLO_SESSION_RUNNING)`, emitting an illegal `STOPPING -> RUNNING` callback before noticing `stop_requested` at line 828.
  2. **`Pause` During Early Boot Freezes Clock Without Suspending Guest Threads:** `xello_engine_pause()` does not acquire `lifecycle_mutex`. If called right after line 823 (`RUNNING`) while `LaunchTitle()` is still loading the XEX2 and before `main_thread->Create()` ([emulator.cc:720](file:///Users/patricedery/Coding%20projects/x-metal/src/runtime/emulator.cc#L720)), `ks->GetAllThreads()` is empty, yet `SetGuestClockPaused(true)` and `is_paused = true` are set — the subsequently spawned guest `main_thread` runs un-suspended against a frozen guest clock!
  3. **UI Pause During `.loading` Silently Evaporates:** `EmulatorSession.pause()` ([EmulatorSession.swift:288-297](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/EmulatorSession.swift#L288-L297)) allows pausing when `sessionState == .loading` (`hasActiveSession == true`), skips `engine?.pause()`, sets `sessionState = .paused` and `isPausedOverlayMounted = true`, and then calls `refreshTelemetry()` on line 296 — which reads `rawState == .loading != .paused` and immediately calls `applyEngineStateTransition(.loading)`, unmounting the pause overlay in the same frame!
  4. **Callback Invoked While Holding `lifecycle_mutex`:** `StopActiveSessionLocked` calls `TransitionSessionState()` at lines 726 and 744 while holding `lifecycle_mutex`. Any C/test callback invoking `xello_engine_stop`/`reset`/`launch` synchronously self-deadlocks on `lifecycle_mutex`.
- **Recommended Fix:**
  - Guard all state transitions with a dedicated `state_mutex` (validating allowed transition edges), notify `state_callback` **after** releasing `lifecycle_mutex`, transition `LOADING -> RUNNING` only *after* `main_thread` is created (or have `LaunchTitle` honor an initial-pause gate), and disable/queue pause requests while `sessionState == .loading`.

---

#### [HIGH-5] UTF-8 Mid-Codepoint Truncation in `CopyCStringBounded` Silently Erases Swift Strings
- **Locations:**
  - [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L266-L275), [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L1908-L1913)
  - [XelloEngineHandle.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/XelloEngineHandle.swift#L125-L126), [XelloEngineHandle.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/XelloEngineHandle.swift#L423-L424), [XelloEngineHandle.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/XelloEngineHandle.swift#L476-L481)
- **Concrete Failure Scenario:**
  `CopyCStringBounded` slices `src` at raw byte `dst_size - 1`. If an Xbox 360 STFS `display_name` (Japanese/European/trademark UTF-8 characters), a nested `.xex` relative path (`relative_path[256]`), or a localized error message (`last_error[256]`) exceeds buffer capacity mid-character, `dst` ends with orphaned UTF-8 lead bytes. On the Swift side, `extractCString` uses `String(bytes: bytes, encoding: .utf8) ?? ""` — which **returns `nil` on any invalid trailing UTF-8 byte and silently collapses the entire title name, path, or error string to `""`**.
- **Recommended Fix:**
  - Make `CopyCStringBounded` UTF-8-aware: when truncating (`src.size() >= dst_size`), walk `copy_len` backward past any trailing incomplete multi-byte sequence (`(b & 0xC0) == 0x80` and its incomplete lead byte) before writing `'\0'`.
  - On the Swift side, replace `String(bytes: bytes, encoding: .utf8) ?? ""` with `String(decoding: bytes, as: UTF8.self)` (using `Span<UInt8>` / `RawSpan` directly!).

---

#### [HIGH-6] `GameLibraryScanner` Duplicate-Disc Corruption, Symlink Loops & Folder Persistence Flaws
- **Locations:**
  - [GameLibraryScanner.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/GameLibraryScanner.swift#L137-L141), [GameLibraryScanner.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/GameLibraryScanner.swift#L239-L269), [GameLibraryScanner.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/GameLibraryScanner.swift#L321-L371)
  - [AppPreferences.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/AppPreferences.swift#L84-L86), [EmulatorSession+Library.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/EmulatorSession+Library.swift#L147-L155)
- **Concrete Failure Scenario:**
  1. **Overlapping Folders or Symlinks Produce Fake "Multi-Disc" Games & Duplicate SwiftUI IDs:** `scanFolders` calls `collectCandidatesReadOnly(in:)` with a fresh `WalkState()` per configured folder ([GameLibraryScanner.swift:138](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/GameLibraryScanner.swift#L138)) and never deduplicates `candidates` by resolved realpath. Adding both `/Games` and `/Games/Halo` — or having a directory symlink inside `/Games` — causes `walkDirectory` (`standardizedFileURL`, which does **not** resolve symlinks) to collect the same `.iso` twice, group both under `titleIDHex`, flag a 1-disc game as `isMultiDisc == true`, and emit duplicate `GameDiscEntry.id == path` values into `ForEach(game.discs)` ([GameInspectorView.swift:153](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Library/GameInspectorView.swift#L153)).
  2. **Root-Level Extracted Game Folder Bug:** `walkDirectory` checks `default.xex` only when `depth > 0` ([GameLibraryScanner.swift:325](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/GameLibraryScanner.swift#L325)). Adding an extracted game folder directly scans `default.xex` as a raw `.xex` file instead of the folder container, bypassing multi-XEX container discovery for sibling `.xex` files.
  3. **Symlink Cycle Fan-Out:** Because `visitedDirs` tracks `standardizedFileURL.path` rather than `resolvingSymlinksInPath().path` (or `fileResourceIdentifierKey` inode), a symlink pointing to an ancestor (`ln -s .. loop`) is traversed recursively up to `maxScanDepth = 4`, multiplying every title 4×.
- **Recommended Fix:**
  - Share a single `WalkState` (tracking `URLResourceKey.fileResourceIdentifierKey` / `resolvingSymlinksInPath().path` for both directories and candidate files) across all configured folders in `scanFolders`, deduplicate candidate files before `inspectCandidates`, and handle `depth == 0` `default.xex` folders cleanly.
  - Persist macOS `URL` bookmark data (`.minimalBookmark`, with stale-bookmark refresh and path display fallback) alongside folder paths so renamed folders and remounted external SSDs stay linked cleanly.

---

#### [HIGH-7] Duplicate `accessibilityIdentifier`s Break Deterministic AX Targeting & Cause CUA False-Passes
- **Locations:**
  - [SettingsRootView.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Settings/SettingsRootView.swift#L24-L45) vs. [GraphicsSettingsView.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Settings/GraphicsSettingsView.swift#L144), [AudioSettingsView.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Settings/AudioSettingsView.swift#L84), [InputSettingsView.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Settings/InputSettingsView.swift#L87), [SystemSettingsView.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Settings/SystemSettingsView.swift#L159)
  - [MetalViewportView.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Viewport/MetalViewportView.swift#L56) vs. [MetalViewportView.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Viewport/MetalViewportView.swift#L255)
  - [run_cua_qa.sh](file:///Users/patricedery/Coding%20projects/x-metal/tests/ui/run_cua_qa.sh#L1214-L1239)
- **Concrete Failure Scenario:**
  - All 4 Settings tabs attach `settings.tab.{graphics,audio,input,system}` to **both** the `Tab` toolbar button AND the tab's inner `Form`. In `run_cua_qa.sh`, `find_identifier_in_snapshot()` returns the first matching node, which can target the non-clickable `Form` instead of the tab item. Worse, `scenario_03` verifies switching to Audio and System tabs by checking *only* `present_all=["settings.tab.audio"]` / `["settings.tab.system"]` — which **always succeeds because the tab bar item itself carries that ID even if clicking the tab did nothing**!
  - Similarly, `viewport.metalHost` is set on both `MetalViewportNSView` (`setAccessibilityIdentifier`) and the wrapping SwiftUI `MetalViewportRepresentable` (`.accessibilityIdentifier`), producing duplicate AX elements.
- **Recommended Fix:**
  - Keep `settings.tab.{graphics,audio,input,system}` exclusively on the `Tab` labels (and use distinct pane IDs like `settings.pane.graphics` on the `Form` if needed), and remove the redundant `.accessibilityIdentifier(AccessibilityID.viewportMetalHost)` from `MetalViewportRepresentable` (keeping it solely on `MetalViewportNSView`).
  - Update `run_cua_qa.sh` `scenario_03` to assert tab-specific inner controls on every tab (`settings.readbackModePicker` on Graphics, `settings.audioForceStereoToggle`/`settings.audioMuteToggle` on Audio, `settings.guideButtonSettings` on Input, `settings.licenseMaskPicker`/`settings.clearAotCacheButton` on System).

---

#### [HIGH-8] `Operate` Library Tiles Are Unreachable by Keyboard & `⌘F` Search Shortcut Is Missing
- **Locations:**
  - [LibraryTileView.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Library/LibraryTileView.swift#L76-L91)
  - [ToolbarSearchField.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Library/ToolbarSearchField.swift#L7-L9)
  - [XelloCommands.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Commands/XelloCommands.swift#L16-L69)
- **Concrete Failure Scenario:**
  [docs/PRODUCT.md:55,137](file:///Users/patricedery/Coding%20projects/x-metal/docs/PRODUCT.md#L55) requires full keyboard operability (`Tab` / arrow keys / `Return` to select and launch library tiles, and `⌘F` to focus search per [docs/DESIGN.md:257](file:///Users/patricedery/Coding%20projects/x-metal/docs/DESIGN.md#L257)). `LibraryTileView` uses raw `.onTapGesture` modifiers on a `VStack` without `.focusable()`, `.onKeyPress`, or a semantic `Button`/`.accessibilityAction` — making the entire Library grid completely inaccessible to keyboard-only users (and degrading VoiceOver `AXPress`). Meanwhile, `ToolbarSearchField`'s doc comment promises `Cmd+F focus support`, but no `⌘F` command or responder wiring exists anywhere in `app/`.
- **Recommended Fix:**
  - Make `LibraryTileView` keyboard-focusable (`.focusable()`, `.focusEffectDisabled(false)` or native focus ring, `.onKeyPress(.return) { onLaunch() }`, `.onKeyPress(.space) { onSelect() }`, plus `.accessibilityAction(named: "Launch") { onLaunch() }`), and add arrow-key grid selection on `GameLibraryView`.
  - Add `Edit > Find…` (`⌘F`) in `XelloCommands` focusing `ToolbarSearchField` via `Notification` or `@FocusedValue` / `NSWindow.makeFirstResponder`.

---

### MEDIUM Findings

#### [MED-1] `QuickPauseOverlay` Violates Single-Container Batching (Dual AppKit + SwiftUI Glass) & Reduce-Transparency Parity
- **Locations:**
  - [MetalViewportView.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Viewport/MetalViewportView.swift#L112-L174), [MetalViewportView.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Viewport/MetalViewportView.swift#L248-L264)
  - [QuickPauseOverlay.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Overlay/QuickPauseOverlay.swift#L115-L178)
  - [PerformanceHudOverlay.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Overlay/PerformanceHudOverlay.swift#L27-L44)
- **Concrete Failure Scenario:**
  When paused, `EmulationViewportContainer` mounts **both** SwiftUI's `QuickPauseOverlay` (`GlassEffectContainer`) AND AppKit's `MetalViewportNSView` top-leading `"PAUSED · <title>"` `NSGlassEffectContainerView` + `NSGlassEffectView` — running two separate compositor glass passes (violating [docs/DESIGN.md:212](file:///Users/patricedery/Coding%20projects/x-metal/docs/DESIGN.md#L212)). Additionally, `pauseBadgeGlassView.effectIsInteractive = true` is set on a non-interactive static `NSTextField`, `MetalViewportNSView` never observes `NSWorkspace.accessibilityDisplayOptionsDidChangeNotification` live (so toggling Reduce Transparency while paused leaves the AppKit glass view mounted), and `QuickPauseOverlay` keeps `.buttonStyle(.glassProminent)` / `.buttonStyle(.glass)` on its 4 action buttons even when `accessibilityReduceTransparency == true`.
- **Recommended Fix:**
  - Remove the redundant AppKit `"PAUSED"` badge (or keep AppKit glass strictly for non-SwiftUI overlays), observe `NSWorkspace.accessibilityDisplayOptionsDidChangeNotification` if retained, and switch `QuickPauseOverlay`'s action buttons to `.buttonStyle(.borderedProminent)` / `.buttonStyle(.bordered)` when `reduceTransparency == true`.

---

#### [MED-2] `ProfileTomlService` Validator Rejects Valid TOML; `Quick Overrides` Destroys Profile Data & Lacks Escaping
- **Locations:**
  - [ProfileTomlService.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/ProfileTomlService.swift#L48-L77), [ProfileTomlService.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/ProfileTomlService.swift#L152-L226)
  - [GameInspectorView.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Library/GameInspectorView.swift#L100-L129), [GameInspectorView.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Views/Library/GameInspectorView.swift#L321-L394)
  - [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L1916-L1965)
- **Concrete Failure Scenario:**
  1. `ProfileTomlService.validateSyntax` rejects valid TOML containing trailing comments on section headers (`[cvars.gpu] # note`), trailing comments on `title_id = "4D530919" # Halo 4`, multi-line arrays, or single-quoted/`'''` strings.
  2. `GameInspectorView.applyQuickOverridesToToml()` **completely overwrites** `tomlSource`, wiping out `[engine]`, `notes = """..."""`, `readback_mode`, `scribble_heap`, and `clear_memory_page_state` from bundled profiles, and interpolates `title_name = "\(game.titleName)"` **without TOML escaping** (any `"` or `\` in a title breaks save).
  3. Saving or resetting a single profile synchronously calls `xello_engine_write_profile_toml` / `removeItem` (`try?` swallowing disk errors) on `@MainActor`, then triggers a full `session.rescanLibrary()` across all game folders just to update one `hasUserOverride` flag.
  4. `xello_engine_write_profile_toml` uses a `getpid()`-only temp filename (colliding if two saves race in-process), omits `fsync`, and returns only `-1` with no error buffer, so I/O failures report `"XelloBridge TOML parser rejected this profile"`.
  5. Multi-XEX selection (`selectedXexRelativePath` in `GameInspectorView`) is view-local `@State`: selecting an alternate `.xex` in `library.xexPicker` works only from Inspector's `"Play Title"` button, while the toolbar `library.launchButton` and tile double-click ignore the selection!
- **Recommended Fix:**
  - Expose `xello_validate_profile_toml` (using real `toml++` + returning structured line/error text) and return error diagnostics from `xello_engine_write_profile_toml` (using unique `pid + atomic_seq` temp files + `fsync`).
  - Patch individual keys in-place inside `applyQuickOverridesToToml()` (preserving `[engine]`, `notes`, and other keys) with proper TOML escaping; update only the affected `LibraryGameItem` instead of triggering a full library rescan; hoist `selectedXexByGameID` into `EmulatorSession` so toolbar Play and Inspector Play stay consistent.

---

#### [MED-3] Cold App Launch Runs Full `Emulator::Initialize()` Synchronously Inside `XelloApp.init()`
- **Locations:**
  - [XelloApp.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/XelloApp.swift#L10-L20)
  - [EmulatorSession.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/EmulatorSession.swift#L144-L152)
  - [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L991-L1015)
- **Concrete Failure Scenario:**
  Before the first `WindowGroup` scene even mounts, `XelloApp.init()` synchronously executes `HardwareCheck.probe()` (loading `XelloShaders.metallib`) AND `xello_engine_create()`, which calls `Emulator::Initialize()` — allocating the 512 MiB UMA guest memory region, initializing Metal 4.1 context/residency sets, opening CoreAudio AUHAL, and registering `GameController` drivers — **only for `RunTitleSession` to immediately tear down and re-initialize the entire `Emulator` when a game actually launches!** This adds unnecessary startup latency against the `< 600 ms` cold-launch KPI ([docs/PRODUCT.md:124](file:///Users/patricedery/Coding%20projects/x-metal/docs/PRODUCT.md#L124)) and holds 512 MiB+ RSS while sitting idle in Library (`Operate`) mode.
- **Recommended Fix:**
  - Defer heavy guest-RAM (`512 MiB`) / JIT / Metal 4 session allocation until a title actually launches, or initialize `XelloEngine` asynchronously in `.task` after the Library window is interactive, keeping only lightweight HID/Audio telemetry probes active while idle.

---

#### [MED-4] Frame-Timing Ring Corruption & `p99Ms` Miscomputation
- **Locations:**
  - [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L412-L416), [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L1730-L1737)
  - [XelloEngineHandle.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/XelloEngineHandle.swift#L343-L367)
- **Concrete Failure Scenario:**
  `InstallFramePresentCallbackLocked` pushes authentic per-swap deltas (`swap_count`) into `frame_times_ms`, **but** every 250 ms `xello_engine_get_runtime_snapshot()` also calls `SyncFrameTimingLocked(engine, max(swap_count, swaps_committed, display_link.frames_presented), dl_interval_ms)`. When `CAMetalDisplayLink` runs at 120 Hz while a game swaps at 30/60 FPS, `display_link.frames_presented` exceeds `swap_count`, injecting DisplayLink cadence averaged over 250 ms polling windows into the guest frame-time ring and misreporting guest FPS as display refresh rate. Additionally, `XelloEngineHandle.summarizeFrameTimes` assigns `p99Ms: maxSample` instead of computing the true 99th percentile.
- **Recommended Fix:**
  - Track guest swap timing (`swap_count`) separately from DisplayLink presentation cadence (`display_link.frames_presented`), and compute genuine `p99` over a stack-sorted copy of `frameTimesRing`.

---

#### [MED-5] `XelloAppUITests`, `BridgeInteropTests` & `run_cua_qa.sh` Coverage & Brittleness Gaps
- **Locations:**
  - [XelloAppUITests.swift](file:///Users/patricedery/Coding%20projects/x-metal/tests/integration/XelloAppUITests.swift#L42-L93), [XelloAppUITests.swift](file:///Users/patricedery/Coding%20projects/x-metal/tests/integration/XelloAppUITests.swift#L333-L396)
  - [BridgeInteropTests.swift](file:///Users/patricedery/Coding%20projects/x-metal/tests/integration/BridgeInteropTests.swift#L28-L33), [BridgeInteropTests.swift](file:///Users/patricedery/Coding%20projects/x-metal/tests/integration/BridgeInteropTests.swift#L175-L179)
  - [HardwareCheck.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/HardwareCheck.swift#L34-L47), [HardwareCheck.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/HardwareCheck.swift#L191-L205)
  - [cua_qa_plan.json](file:///Users/patricedery/Coding%20projects/x-metal/tests/ui/cua_qa_plan.json#L286-L302), [run_cua_qa.sh](file:///Users/patricedery/Coding%20projects/x-metal/tests/ui/run_cua_qa.sh#L959-L966), [run_cua_qa.sh](file:///Users/patricedery/Coding%20projects/x-metal/tests/ui/run_cua_qa.sh#L1250-L1279), [run_cua_qa.sh](file:///Users/patricedery/Coding%20projects/x-metal/tests/ui/run_cua_qa.sh#L1362-L1375)
  - [Info.plist](file:///Users/patricedery/Coding%20projects/x-metal/app/Info.plist#L1-L34)
- **Concrete Failure Scenarios:**
  1. **Sprint #1 Controls Untested in Both Layers:** `XelloAppUITests.testSprint1ReadbackModeAndLicenseMaskRoundTrips` asserts only `session.preferences.*` (never reading back `session.engine?.readbackMode` or `session.engine?.licenseMask`), tests `inspectPackageExecutables` only on `"/nonexistent/package"`, and never tests `launchExecutableAsync`. `cua_qa_plan.json` and `run_cua_qa.sh` completely omit `settings.readbackModePicker`, `settings.licenseMaskPicker`, and `library.xexPicker`.
  2. **Zero SwiftUI View Rendering Tests:** `XelloAppUITests.swift` never instantiates a single SwiftUI view (`NSHostingView` or `XCUIApplication`).
  3. **Masked Teardown & Lifecycle Leaks:** `testEmulatorSessionDeinitZeroRetainCycles` explicitly calls `session.shutdown()`, never testing raw ARC `deinit` safety; `testEngineHandleFiveConsecutiveLifecycleCycles` never launches a title, attaches a `CAMetalLayer`, or toggles Pause HUD (failing the 5-cycle load→play→pause→unload KPI in [docs/PRODUCT.md:127](file:///Users/patricedery/Coding%20projects/x-metal/docs/PRODUCT.md#L127)); `testSettingsAndBridgeRoundTrips` passes `(aot: false, shaders: false)` to `clearCaches`, executing an immediate early return.
  4. **Brittle CUA Runner Mechanics:**
     - `run_cua_qa.sh` Scenario 04 always wastes 3.5 s probing `urls: ["file://..."]` before falling back to `--open` because `app/Info.plist` declares no `CFBundleDocumentTypes`.
     - `run_cua_qa.sh` Scenario 06 checks only `list_app_windows(pid)` instead of actual process exit (`kill -0`), false-passing if `Xello.app` hangs in `xello_engine_destroy()` after closing its window.
     - `find_identifier_in_snapshot` ([run_cua_qa.sh:959-965](file:///Users/patricedery/Coding%20projects/x-metal/tests/ui/run_cua_qa.sh#L959-L965)) substring-matches identifiers against `label`/`title`/`value`, risking false positives.
     - Scenarios never exercise `Emulation > Reset`, `Emulation > Toggle Performance HUD` (`viewport.perfHud`), `Esc` pause/resume, `library.grid`/`library.inspector`/`library.xexPicker`, or `hud.stopButton`.
  5. **Dead Code & Incomplete Probe Validation:** `HardwareCheck.swift:34-47` retains a redundant `EngineHandle` (`~Copyable`) tested only by `BridgeInteropTests.swift:28`, and `HardwareCheck.probe()` checks `hasPresentBlitVertex`/`hasPresentBlitFragment` ([HardwareCheck.swift:191-192](file:///Users/patricedery/Coding%20projects/x-metal/app/HardwareCheck.swift#L191-L192)) without throwing if required shaders are missing. `BridgeInteropTests.testPhase6GuideButtonCallbackAndNullGuards` silently skips its assertions if a physical controller is paired (`controller_kind != 6`).
- **Recommended Fix:**
  - Remove dead `EngineHandle` (migrate `BridgeInteropTests` to `XelloEngineHandle`), fail `HardwareCheck.probe()` if required present blit functions are missing, and add real multi-XEX + bridge readback + live 5-cycle launch/pause/stop + concurrency/UTF-8 stress tests.
  - Extend `cua_qa_plan.json` & `run_cua_qa.sh` to cover Sprint #1 controls, tab-content assertions, `Reset`, `Performance HUD`, `Esc` pause/resume, and real process-exit verification (`kill -0`), and add `CFBundleDocumentTypes` (`.xex`, `.iso`, `.zar`) to `Info.plist` if URL-open is intended to work.

---

### ARCHITECTURAL REWORK Findings

#### [ARCH-1] `XelloBridge` Lacks Live Interactive Playtest, Framebuffer Screenshot & Metal `.gputrace` Capture Hooks
- **Locations:**
  - [xello_bridge.h](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/bridge/xello_bridge.h#L1-L83)
  - Existing unbridged C++ primitives: [mac_input_system.mm](file:///Users/patricedery/Coding%20projects/x-metal/src/hid/mac_input_system.mm#L326-L366) (`SetVirtualState`/`ClearVirtualState`), [playtest_harness.h](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/runtime/playtest_harness.h#L49-L58) (`EncodePngRgba8`/`WritePngFile`), [metal4_context.h](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/gpu/metal4/metal4_context.h#L130-L136) (`BeginGpuTraceCapture`/`EndGpuTraceCapture`/`ConfigureFrameCapture`), [metal4_graphics_system.h](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/gpu/metal4/metal4_graphics_system.h#L279)
- **Architectural Gap:**
  [docs/PRODUCT.md:24](file:///Users/patricedery/Coding%20projects/x-metal/docs/PRODUCT.md#L24) explicitly targets preservationists inspecting *"Metal `.gputrace` frame captures without leaving the native macOS workspace"*, and Sprint 2+ interactive retail playtesting needs deterministic virtual-controller input and raw framebuffer PNG capture (distinct from WindowServer window screenshots). All three capabilities already exist in `xello::hid`, `xello::gpu::metal4`, and `xello::runtime`, yet none are exposed across `XelloBridge`.
- **Recommended Bridge Additions (Minimal C99 ABI):**
  - `xello_engine_set_virtual_gamepad(XelloEngine*, uint32_t user_index, const XelloVirtualGamepad*)` & `xello_engine_clear_virtual_gamepad(XelloEngine*, uint32_t user_index)`
  - `xello_engine_capture_framebuffer_png(XelloEngine*, const char* out_png_path, char* err_buf, uint32_t err_buf_size)`
  - `xello_engine_trigger_gpu_capture(XelloEngine*, const char* out_gputrace_path, uint32_t frame_count, char* err_buf, uint32_t err_buf_size)` (plus a `Debug / Capture Metal Frame (.gputrace)` menu action or Quick Pause preservation tool)
  - `xello_engine_reset_keyboard_state(XelloEngine*)` and structured error reporting (`xello_engine_get_last_error`) for synchronous failure paths (`launch_*`, `write_profile_toml`, `inspect_*`).

#### [ARCH-2] Unify `EmulatorSession` Behind an Explicit Non-Blocking Engine Worker Actor
- **Locations:**
  - [EmulatorSession.swift](file:///Users/patricedery/Coding%20projects/x-metal/app/Services/EmulatorSession.swift#L10-L384)
  - [xello_bridge.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/bridge/xello_bridge.cc#L56-L109)
- **Architectural Gap:**
  Currently `@MainActor EmulatorSession` directly holds the `~Copyable XelloEngineHandle` and calls blocking C99 lifecycle, cache-clearing, and mutex-contending telemetry functions inline on the main thread, while `XelloEngine` simultaneously spawns its own raw `std::thread session_thread` and re-creates `Emulator` on every launch.
- **Recommended Rework:**
  - Encapsulate `XelloEngineHandle` inside a dedicated Swift `actor EngineController` (or non-main serial executor) that exposes `async` methods for `launch`, `pause`, `resume`, `reset`, `stop`, `clearCaches`, and `pollTelemetry()`, publishing immutable value snapshots back to `@MainActor EmulatorSession`.
  - Pair this with an explicit `XelloEngine` callback-drain barrier and main-thread `CAMetalLayer` / `NSScreen` handoff so `@MainActor` is strictly non-blocking (`0` hangs `> 250 ms`), zero UAF windows exist on `deinit`, and `XelloApp` launches cold without allocating 512 MiB of idle guest RAM.

---

## 3. Pre-Sprint-2 Must-Fix Shortlist

Prioritized minimum gate before beginning Sprint 2 retail gameplay polish:

1. **Eliminate `@MainActor` Blocking & Lock Starvation (`CRIT-1`, `ARCH-2`):** Move `stop()`, `reset()`, `launch*()`, `clearCaches()`, `shutdown()`, and `refreshCacheFootprint()` off `@MainActor`; construct `Emulator` outside `emulator_rw_mutex` before swapping so telemetry/input/layer calls never stall during `Initialize()`.
2. **Close Callback & `CAMetalLayer` UAF Windows (`CRIT-2`, `CRIT-3`):** Add an in-flight callback barrier + retained context lifecycle in `xello_bridge.cc` / `EngineCallbackBridge`; retain `attached_metal_layer` (`CFRetain`/`CFRelease`) and dispatch all `NSScreen` / `CAMetalLayer` / `CAMetalDisplayLink` calls strictly to the main thread.
3. **Fix the Triple Per-Title Profile Breakage (`CRIT-4`):** Stop stamping global Settings defaults at `CVarSource::kRuntimeOverride` (`kGlobalToml` instead), pass both `userProfilesDir` and `bundledProfilesDir` into inspection & launch, and bundle `profiles/` + `patches/` into `Xello.app/Contents/Resources/` in `project.yml`.
4. **Repair `Experience` Mode Focus, `Esc` & Modifier Keys (`HIGH-1`, `HIGH-3`):** Re-assert `MetalViewportNSView` first responder on launch and after Resume/Settings, add `Esc` dismiss to `QuickPauseOverlay`, ignore key-repeat on `Esc`, implement `flagsChanged(with:)` (Shift/Ctrl), reset held keys on focus loss, add `viewDidChangeBackingProperties()`, and wire `applicationWillTerminate` → `session.shutdown()`.
5. **Wire the 4 Dead Settings Controls & Fix UTF-8 Truncation (`HIGH-2`, `HIGH-5`):** Expose & wire `resolutionScale`, `rumble`, `aotCache`, and `shaderCache` through `XelloBridge`; make `CopyCStringBounded` UTF-8-boundary-safe and switch Swift C-string decoding to `String(decoding:as:UTF8.self)`.
6. **Fix Duplicate AX IDs, Scanner Deduplication & QA Blind Spots (`HIGH-6`, `HIGH-7`, `HIGH-8`, `MED-5`):** Remove duplicate `settings.tab.*` and `viewport.metalHost` AX IDs, deduplicate `GameLibraryScanner` by realpath/inode across folders, make `LibraryTileView` keyboard-operable (`Tab`/`Return`) + wire `⌘F`, and update `XelloAppUITests` + `cua_qa_plan.json` / `run_cua_qa.sh` to assert Sprint #1 controls (`readbackModePicker`, `licenseMaskPicker`, `xexPicker`), bridge readback values, `Esc` pause/resume, and real process exit.
