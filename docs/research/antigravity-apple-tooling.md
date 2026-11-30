# Antigravity Apple Tooling & Engineering Playbook for X-Metal

**Target Project:** X-Metal — ground-up Xbox 360 emulator (C++23 core + Swift 6 macOS 27 Liquid Glass app + Metal 4.1 / MetalFX backend)  
**Host Baseline Verified:** macOS 27.2.1 (Build `26B131`) · Apple M6 (`arm64`, 12 cores: 2 Super / 4 Performance / 6 Efficiency, 16 GiB unified RAM, 16,384-byte host page size) · Xcode 27.2 (Build `27B52`, SDK `macosx27.2`)  
**Scope:** Complete audit of installed Antigravity MCP servers, Apple-platform skills, and local macOS CLI developer tools, synthesized into an end-to-end 7-stage engineering lifecycle playbook.

---

## 1. Local macOS Developer Toolchain & Host Inventory

All tools below were verified directly against the local macOS 27.2.1 host environment.

### 1.1 Hardware & OS Baseline

| Property | Verified Value | Engineering Implication for X-Metal |
|---|---|---|
| macOS | `27.2.1` (Build `26B131`) | Native macOS 27 Liquid Glass & Metal 4.1 target matches host directly |
| CPU | Apple M6 (`arm64`), 12 cores (`hw.nperflevels = 3`: 2 Super, 4 Performance, 6 Efficiency) | Pin Xenon PPC64 guest threads / JIT compilation to Super/Performance QoS (`QOS_CLASS_USER_INTERACTIVE`) and background shader pre-warm / VFS I/O to Utility/Efficiency cores |
| Unified Memory | `16 GiB` (`17,179,869,184` bytes) | Tight budget when combining 512 MiB guest RAM mirrors, JIT code cache, Metal 4 heaps/textures, and Xcode/Instruments — requires disciplined memory profiling and wired-memory caps |
| Host Page Size | `16,384` bytes (`16 KiB`) | Xbox 360 4 KiB guest pages cannot map 1:1 to `mprotect` writewatch pages; requires software dirty tracking or 16 KiB page coalescing |
| Xcode & SDK | Xcode `27.2` (`27B52`), `/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk` (`macosx27.2`) | Ships full Metal 4 (`MTL4*.h`, `MTL4MachineLearning*.h`) and MetalFX 4 (`MTL4FXSpatialScaler.h`, `MTL4FXTemporalScaler.h`, `MTL4FXTemporalDenoisedScaler.h`, `MTL4FXFrameInterpolator.h`) headers |

### 1.2 Verified Local CLI Tools

| Tool | Path | Verified Version / Status | Role in X-Metal |
|---|---|---|---|
| `xcodebuild` | `/usr/bin/xcodebuild` | Xcode `27.2` (`27B52`) | App build/archive/export (prefer `mobilebuildmcp` for day-to-day builds; `asc xcode archive` / `xcodebuild -exportArchive` for Developer ID release) |
| `swift` / `swift package` | `/usr/bin/swift` | Apple Swift `6.4.2` (`swift-driver 1.168.6`, `swiftlang-6.4.2.1.9`, `arm64-apple-macosx27.2.0`) | Swift 6 strict concurrency host app, Swift Testing, SwiftPM packages (**Note:** `PackageDescription.CXXLanguageStandard` exposes `.cxx2b` / `.gnucxx2b`, not `.cxx23`) |
| `clang++` (Apple) | `/usr/bin/clang++` (Xcode toolchain) | Apple clang `21.0.0` (`clang-2100.4.1.1`); `__cplusplus == 202302L` with both `-std=c++23` and `-std=c++2b` | **Primary compiler** for all C++23 emulator targets linked into the Swift 6 app (guarantees ABI, `libc++`, Swift/C++ interop, and dSYM parity) |
| Homebrew LLVM | `/opt/homebrew/opt/llvm/bin/` (`llvm@23`) | Homebrew Clang/LLVM `23.1.6` (`__cplusplus == 202302L`) | Static analysis & tooling (`clang-tidy`, `clang-format` 23.1.6, `clangd`, `llc`, `opt`) — do **not** mix Homebrew `libc++` into Swift-linked app binaries |
| `cmake` | `/opt/homebrew/bin/cmake` | `4.5.1` | C++23 core build graph, `compile_commands.json` export, third-party C++ dependencies, `ctest` |
| `ninja` | `/opt/homebrew/bin/ninja` | `1.13.2` | Sub-second incremental C++23 rebuilds |
| `ccache` | `/opt/homebrew/bin/ccache` | Installed | Compiler cache for fast C++23 clean/branch rebuilds |
| `xcodegen` | `/opt/homebrew/bin/xcodegen` | `2.49.0` | Declarative `project.yml` -> `X-Metal.xcodeproj` generation (eliminates `.pbxproj` merge conflicts) |
| `xcproject` | `/opt/homebrew/bin/xcproject` | Installed (bundled with `axiom-mcp`, Swift 6.4 build) | Read-only `.xcodeproj` / `.pbxproj` inspection (`discover`, `inspect`, `settings`) without spawning `xcodebuild` |
| `xcrun metal` / `xcrun metallib` | Xcode toolchain stub -> Cryptex mount `com.apple.MobileAsset.MetalToolchain-v27.2.47.0.*` | Installed via Cryptex; **blocked (`EPERM`) inside terminal sandbox** (see §4.1) | Offline `.metal` -> `.air` -> `.metallib` shader compilation; run via host-side `mobilebuildmcp` (`xcodebuild`) or unsandboxed |
| `xctrace` | `/usr/bin/xctrace` | `27.2` (`27B52`); **crashes inside terminal sandbox** writing InstrumentsCLI cache (see §4.1) | Instruments trace recording/export; invoke via `axiom_xcprof_*` or `memorydetective` MCP servers |
| `asc` | `/opt/homebrew/bin/asc` | `7.8.0` | Apple Notary API v2 (`asc notarization package|submit|staple|validate|status|log|list`), `asc xcode archive|doctor|version`, `asc signing run` |
| `cua-driver` | `/Users/patricedery/.local/bin/cua-driver` | `0.68.0` | Background-safe native macOS GUI automation, AX + screenshot inspection, ScreenCaptureKit recording |
| `swiftlint` / `xcrun swift-format` / Apple `clang-format` | `/opt/homebrew/bin/swiftlint`, Xcode toolchain | `0.65.1` / `6.4.4` / `21.0.0` | Automated Swift 6 and C++23 formatting and lint gates |
| `lldb`, `atos`, `symbols`, `dsymutil`, `codesign`, `xcrun stapler`, `xcrun notarytool` | `/usr/bin/*`, Xcode toolchain | Installed | Native debugging, symbolication, signing verification, ticket stapling |
| `brew` / `git` / `python3` / `pkg-config` | `/opt/homebrew/bin`, `/usr/bin` | Homebrew `7.0.17` · Git `2.54.0` · Python `3.15.2` | Dependency & script tooling |
| Not installed (optional) | — | `tuist`, `sccache`, `metal-shaderconverter` not present | Not required (`xcodegen` + `ccache` + native Xenos UCODE->MSL translator cover all needs) |

### 1.3 Verified Xcode 27.2 Instruments Templates (Relevant to X-Metal)

Verified directly inside `/Applications/Xcode.app/Contents/Applications/Instruments.app`:
- **CPU / JIT:** `Time Profiler`, `CPU Profiler`, `CPU Counters`, `Processor Trace` (hardware trace on Apple Silicon M6), `System Trace`, `Swift Concurrency`
- **GPU / Graphics:** `Metal System Trace`, `Game Performance`, `Game Performance Overview`, `Game Memory`, `Animation Hitches`, `SwiftUI`
- **Memory & I/O:** `Allocations`, `Leaks`, `File Activity`, `Activity Monitor`
- **Audio, Launch & Power:** `Audio System Trace`, `App Launch`, `Power Profiler`, `Logging`, `Network`

---

## 2. Installed Antigravity MCP Servers & Skills Audit

### 2.1 Core Apple-Development MCP Servers (`/Users/patricedery/.gemini/antigravity/mcp/`)

#### 1. `axiom` (`axiom-mcp` v27.8.1 · 19 tools · `instructions.md` present)
- **Knowledge & Audit Tools (4):**
  - `axiom_get_catalog` (`category`, `includeDescriptions`) — browse 316 bundled skills across categories (`Graphics & Metal`, `Games`, `macOS`, `UI & Design`, `Concurrency & Async`, `Performance`, `Build & Environment`, `Testing`, `Shipping & Distribution`, etc.).
  - `axiom_search_skills` (`query*`, `category`, `limit`, `skillType: discipline|reference|diagnostic`, `source: axiom|apple`) — BM25 search across Axiom skills **and** Xcode 27.2's bundled Apple docs (`/Applications/Xcode.app/Contents/PlugIns/IDEIntelligenceChat.framework/Versions/A/Resources/AdditionalDocumentation`, including `AppKit-Implementing-Liquid-Glass-Design.md`, `SwiftUI-Implementing-Liquid-Glass-Design.md`, `SwiftUI-New-Toolbar-Features.md`, `Swift-Concurrency-Updates.md`, `Swift-InlineArray-Span.md`).
  - `axiom_read_skill` (`skills*`, `listSections`, `sections` / `full`) — **token-lean rule:** unscoped reads of large skills return a section index; re-read with a `sections` filter (~8× smaller) rather than `full: true`.
  - `axiom_get_agent` (`agent*`) — loads instructions for 44 specialized audit agents, including `build-fixer`, `build-optimizer`, `spm-conflict-resolver`, `concurrency-auditor`, `swift-performance-analyzer`, `performance-profiler`, `memory-auditor`, `energy-auditor`, `crash-analyzer`, `triage-analyzer`, `liquid-glass-auditor`, `swiftui-architecture-auditor`, `swiftui-layout-auditor`, `swiftui-performance-analyzer`, `accessibility-auditor`, `ux-flow-auditor`, `testing-auditor`, `test-debugger`, `test-failure-analyzer`, `security-privacy-scanner`.
- **Instruments Profiling Tools (`axiom_xcprof_*`, 4 tools — native macOS + Xcode):**
  - `axiom_xcprof_doctor` — verifies `xctrace`, template count, and devices.
  - `axiom_xcprof_record` (`attach`, `launch` [requires `allowLaunch: true`], `allProcesses` [requires `allowAllProcesses: true`], `device` [defaults to `host`], `preset: cpu|memory|network|energy|full|full-ios`, `template`, `instruments`, `timeLimit`, `maxDuration` [default `60s`], `output` [default under `XCPROF_TRACE_ROOT`; external paths require `allowExternalOutput: true`], `dryRun`, `runName`).
  - `axiom_xcprof_analyze` (`trace*`, `dsym`, `userBinary`, `startMs`, `endMs`, `hangThresholdMs` [default `250`]) — structured CPU/hang/network JSON with user-code attribution.
  - `axiom_xcprof_compare` (`baseline*`, `current*`, `dsym`, `failOnRegression`, `thresholdPct`) — per-function CPU-share delta diff for CI performance regression gating.
- **Crash Symbolication & Triage (`axiom_xcsym_*`, 7 tools — native macOS + Xcode):**
  - `axiom_xcsym_crash` (`file*`, `dsym`, `dsymPaths`, `format: summary|standard|full`, `filter`, `fromMetrickit`, `noCache`, `noDefaults`, `noSpotlight`, `noSymbolicate`, `preferLocallySymbolicated`) — end-to-end parse, dSYM discovery, `atos` symbolication, and classification for `.ips` (v1/v2), MetricKit `MXCrashDiagnostic` JSON, legacy `.crash`, and `.xccrashpoint`. **Critical exit-code contract:** `3` (UUID mismatch), `4` (arch mismatch), and `7` (other images missing/mismatched) still return partial reports; `2` = missing input or missing main-binary dSYM; `1` = usage error or non-crash (`hang_report` / `non_fatal_resource` routed elsewhere); `5`/`6`/`8` = real tool/timeout/output failure.
  - `axiom_xcsym_verify`, `axiom_xcsym_find_dsym`, `axiom_xcsym_list_dsyms`, `axiom_xcsym_resolve` (direct `atos` on `addresses*` + `loadAddr*` + `dsym*`), `axiom_xcsym_triage` (file-path JSONL root-cause clustering), `axiom_xcsym_anonymize` (strips PII before sharing fixtures).
- **Console Capture (`axiom_xclog_*`, 4 tools — CRITICAL PLATFORM LIMITATION):**
  - `axiom_xclog_list`, `axiom_xclog_launch`, `axiom_xclog_attach`, `axiom_xclog_show` target **iOS Simulators** (and `show` also supports physical iOS devices via `deviceUdid`). They do **not** capture local macOS desktop app logs — use `memorydetective`'s `logShow`/`logStream` for X-Metal on macOS!
- **Key `instructions.md` rules:** Never deny OS/Xcode versions ≥ 26 (Apple jumped 18 -> 26 -> 27); establish `MACOSX_DEPLOYMENT_TARGET` before version-specific advice; cite the Axiom skill name once when it materially shapes an answer.

#### 2. `sosumi` (4 tools · `instructions.md` present)
- `searchAppleDocumentation` (`query*`), `fetchAppleDocumentation` (`path*` — supports both `/documentation/...` and `/design/human-interface-guidelines/...`), `fetchAppleVideoTranscript` (`path*` — WWDC / Meet with Apple transcripts + code samples), `fetchExternalDocumentation` (`url*` — public Swift-DocC sites).
- **Critical `instructions.md` caveat:** Apple's rendered docs can have missing or inaccurate generic conformance conditions (e.g., `Conforms when Element conforms to Hashable`). Whenever a Swift/Metal protocol conformance or availability matters, cross-check the declaration directly in the local SDK's `.swiftinterface` or `.h` header under `MacOSX.sdk`.

#### 3. `mobilebuildmcp` (`mobilebuildmcp` v2.7.1 · 38 currently exposed tools · `instructions.md` present)
- **Currently enabled macOS-relevant tools:**
  - Session defaults (`session_show_defaults`, `session_set_defaults`, `session_clear_defaults`, `session_use_defaults_profile`) — **mandatory first call:** always call `session_show_defaults` before the first build/run/test in a session; never call `discover_projs` in parallel with it.
  - Discovery & cleanup (`discover_projs`, `list_schemes`, `show_build_settings`, `clean`, `get_app_bundle_id`).
  - **macOS workflow (enabled):** `build_macos`, `build_run_macos`, `test_macos`, `launch_mac_app`, `stop_mac_app`, `get_mac_app_path`, `get_mac_bundle_id`.
  - **SwiftPM workflow (enabled):** `swift_package_build`, `swift_package_test`, `swift_package_run`, `swift_package_stop`, `swift_package_list`, `swift_package_clean`.
  - **Coverage workflow (enabled):** `get_coverage_report`, `get_file_coverage` (parses `.xcresult` bundles).
  - Workflow control: `manage-workflows` (`workflowNames*`, `enable*`).
- **CRITICAL VERIFIED PLATFORM BOUNDARIES (from MobileBuildMCP 2.7.1 manifests):**
  - `ui-automation` (`screenshot`, `snapshot_ui`, plus disabled `tap`, `batch`, etc.) has **`targetPlatforms: [iOS]`** — it operates exclusively on **iOS Simulators** via `simctl` / AXe. It does **not** capture or inspect macOS desktop windows!
  - `debugging` (`debug_attach_sim`, `debug_lldb_command`, etc.) has **`targetPlatforms: [iOS, tvOS, watchOS, visionOS]`** — simulator-only, **not** macOS!
  - `project-scaffolding` (`scaffold_macos_project`, `targetPlatforms: [iOS, macOS]`) and `xcode-ide` (`xcode_ide_*` bridge to Xcode's `mcpbridge`) exist in v2.7.1 but are disabled by default; enable via `manage-workflows` or `.mobilebuildmcp/config.yaml` only if needed.

#### 4. `memorydetective` (`memorydetective` v1.18.2 · 42 tools)
- **Trace discovery, recording & synthesis (`[mg.discover]`, `[mg.trace]`, `[mg.synthesize]`, `[mg.build]`, `[ops]`):**
  - `listTraceDevices` (includes the local Mac's hardware UDID!), `listTraceTemplates`, `getInvestigationPlaybook` (`memgraph-leak`, `perf-hangs`, `ui-jank`, `app-launch-slow`, `verify-fix`).
  - `recordTimeProfile` (`output*`, `deviceId` or `simulatorId`, `attachAppName`/`attachPid`/`launchBundleId`, `template`, `durationSec` ≤ 600) and `recordViaInstrumentsApp` (GUI escape hatch polling `$MEMORYDETECTIVE_TRACE_ROOT` if `xctrace record` hangs or for interactive Metal traces).
  - `inspectTrace` (first call on any `.trace`: returns schemas + `suggestedNextCalls[]`) and `summarizeTrace` (one-call markdown card + structured summary with `focus: hangs|hitches|allocations|launch|network|all`).
  - Specialized trace analyzers: `analyzeTimeProfile`, `analyzeAllocations`, `analyzeMemoryFootprint` (peak resident/dirty/VM regions), `analyzeAnimationHitches` (100 ms threshold), `analyzeHangs` (250 ms threshold + `topFramesByHangStartNs` main-thread-violation enrichment), `analyzeAppLaunch`, `analyzeEnergyImpact`, `analyzeLeakTimeline`, `analyzeNetworkActivity`.
  - Regression gate: `compareTracesByPattern` (`before*`, `after*`, `category: hangs|animation-hitches|app-launch`, custom `thresholds`) -> PASS/PARTIAL/FAIL.
  - Hygiene: `cleanupTraces` (`dryRun: true` by default; scoped to `MEMORYDETECTIVE_TRACE_ROOT` unless `MEMORYDETECTIVE_ALLOW_EXTERNAL_CLEANUP=1`).
- **Heap, Leak & Abandoned-Memory Analysis (`[mg.memory]`, `[mg.render]`, `[mg.ci]` — ALL WORK ON LOCAL macOS APPS):**
  - `captureMemgraph` (`appName` or `pid`, `output*`) — wraps `leaks --outputGraph` for local Mac apps (requires launching target with `MallocStackLogging=1` on macOS 26+).
  - `analyzeMemgraph`, `findCycles`, `findRetainers`, `classifyCycle` (8 known Swift/ObjC retain-cycle antipatterns + `suggestedNextCalls`), `reachableFromCycle`, `countAlive`, `diffMemgraphs`, `analyzeAbandonedMemory` (catches non-cycle leaks: orphaned KVO, NotificationCenter, unbounded caches, singletons), `renderCycleGraph` (Mermaid / DOT), `verifyFix` (before/after cycle-semantic PASS/PARTIAL/FAIL gate with `expectedAliveClasses` and `expectedPatternId`).
  - CI leak harnesses: `detectLeaksInXCTest` / `detectLeaksInXCUITest` (accept `destination`, e.g., `platform=macOS`, and `processName`).
- **Host macOS Unified Logging (`[mg.log]` — CRITICAL FOR X-METAL):**
  - `logShow` (`last`, `level: default|info|debug`, `process`, `subsystem`, `predicate`, `maxEntries`) and `logStream` (`durationSec` ≤ 60, `process`, `subsystem`, `predicate`, `level`) wrap macOS `/usr/bin/log` directly on the local Mac.
- **Swift Symbol Inspection (`[mg.code]`):**
  - `swiftGetSymbolDefinition`, `swiftGetSymbolsOverview`, `swiftGetHoverInfo`, `swiftFindSymbolReferences` (requires IndexStoreDB at `<projectRoot>/.build/index/store`), `swiftSearchPattern` (regex, no LSP/index required).
- **Post-mortem production diagnostics (`[mg.production]`):** `analyzeMetricKitPayload` (`.mxdiagnostic` payloads; note MetricKit is real-device/production only).
- **iOS-Simulator-Only Tools to Skip on macOS:** `bootAndLaunchForLeakInvestigation`, `captureScenarioState` (requires `simulatorUDID`), `replayScenario` (iOS Simulator + `axe`).

#### 5. `cua-driver_cua-driver` (`cua-driver` v0.68.0 · 63 tools · `instructions.md` present)
- **Role:** Primary **background-safe native macOS GUI automation, AX tree inspection, screenshot capture, and visual regression** server.
- **Core macOS tools:** `health_report`, `check_permissions` (`prompt: false` for read-only TCC status), `list_apps`, `list_windows`, `launch_app` (idempotent, background-safe via `FocusRestoreGuard`, supports `creates_new_application_instance` and `additional_arguments`), `get_window_state` (returns **both** compact 250-node AX markdown tree + screenshot; supports `query`, `max_elements`, `since: "latest"` diffs, `include_screenshot: false`, `include_accessibility_tree: false`), `click` / `double_click` / `right_click` / `type_text` / `set_value` / `press_key` / `hotkey` / `scroll` / `drag` / `zoom`, `invoke_menu` (exact native menu bar paths without fronting), `set_window_frame`, `run_steps` (preferred batched execution with `observe: {}`, `wait_for`, `expect`), `run_script` (sandboxed JS loops/branches over `cua` API), `verify_state` (bounded predicate assertions), `agent_display` (virtual off-screen display, 1:1 non-Retina, no TCC needed!), `start_recording` / `stop_recording` (native macOS ScreenCaptureKit `SCStream` + `SCRecordingOutput` MP4 + per-turn `before.png`/`after.png`/`action.json` — zero `ffmpeg` needed on macOS).
- **Non-negotiable macOS rules (from `MACOS.md` & `instructions.md`):** Never launch apps with `open -a` / `open <path>` or use `osascript activate` / `cliclick` (they steal user focus). Always start narrow with `query`, act by `element_token` (`<snapshot_id>:N`), use pixels `(x, y)` only on non-AX surfaces (like X-Metal's `MTKView` Metal 4 framebuffer), and never treat `effect: "unverifiable"` or `unknown` as success. Deprecated tools to avoid: `get_accessibility_tree`, `replay_trajectory`, `install_ffmpeg`.

#### 6. `context7_context7` (2 tools · `instructions.md` present)
- `resolve-library-id` (`libraryName*`, `query*`) -> `query-docs` (`libraryId*`, `query*`, `language`, `version`).
- **Rules:** Max 3 calls per tool per question; never pass proprietary code, keys, or secrets; prefer over web search for third-party C++23/Swift/CMake library APIs (CMake 4, Catch2/GoogleTest, FFmpeg `libavcodec`, Oaknut/AsmJit, Capstone, zstd/lz4, Swift Testing, Sparkle).

#### 7. Bonus Pre-Installed Non-Apple-Exclusive MCPs Useful for X-Metal
Inspection of `/Users/patricedery/.gemini/antigravity/mcp/` revealed three additional configured MCP servers that directly fill gaps in an Xbox 360 emulator workflow:
- **`lldb-mcp`** (2 tools: `debugger_list`, `command`) — fills the **macOS native LLDB gap** left by MobileBuildMCP's simulator-only `debugging` workflow; essential for live inspection of ARM64 JIT code buffers, `SIGSEGV`/`EXC_BAD_ACCESS` writewatch traps, register state, and C++23/Swift mixed stacks.
- **`pyghidra-mcp`** (20 tools: `import_binary`, `decompile_function`, `disassemble`, `list_imports`, `list_exports`, `list_xrefs`, `search_code`, `gen_callgraph`, etc.) — valuable for clean-room analysis of homebrew / test PPC64 XEX2 binaries, ABI/calling-convention verification, and kernel ordinal dispatch inspection.
- **`perfetto-mcp`** (12 tools) — Android-oriented by default (`anr_*`, `binder_*`), **but** its generic `execute_sql_query` and `find_slices` work on standard Perfetto `.pftrace` files if X-Metal instruments its C++23 JIT/GPU scheduler with Perfetto SDK track events for cross-thread timeline SQL queries.

### 2.2 Installed Apple-Relevant Skills Summary

| Skill File | Version / Scope | Key Actionable Directives & Constraints |
|---|---|---|
| `/Users/patricedery/.gemini/config/skills/axiom/SKILL.md` | Axiom MCP companion | Token-lean lookup (`axiom_search_skills` -> sectioned `axiom_read_skill`); pair `mobilebuildmcp` for builds/tests with `axiom` for Apple guidance, audits, `xcsym`, `xcprof`, and `/opt/homebrew/bin/xcproject`. |
| `/Users/patricedery/.gemini/config/skills/mobilebuildmcp/SKILL.md` | MobileBuildMCP companion | Prefer over raw `xcodebuild`/`xcrun`; always run `session_show_defaults` first; check `.mobilebuildmcp/config.yaml` when workflow tools are absent. |
| `/Users/patricedery/.gemini/config/skills/swift-mlx/SKILL.md` (+ `wired-memory.md`, `custom-kernels.md`) | MLX Swift (`MLX`, `MLXNN`, `MLXFast`, `WiredMemoryManager`) | `MLXArray` is **not `Sendable`**, global `evalLock` serializes streams, lazy graphs require explicit `eval()`, encapsulate inside actors, use `WiredMemoryTicket.withWiredLimit` (never deprecated `GPU.withWiredLimit`/`Memory.withWiredLimit`). |
| `/Users/patricedery/.gemini/config/skills/impeccable/SKILL.md` (+ `mode-operate.md`, `craft-floor.md`, `ios.md`, `audit.native.md`) | v4.12.0 (`PRODUCT.md`, `DESIGN.md`, 20+ commands) | Run `impeccable context` once per session; load `craft-floor.md` before any UI edit; select surface **Mode** (`Operate` for emulator library/settings/debugger, `Experience` for game viewport). **Gap:** ships `ios.md` and `android.md`, **no `macos.md`** — must pair with Axiom's macOS/Liquid Glass skills and Sosumi HIG. |
| `/Users/patricedery/.gemini/config/plugins/asc/skills/asc-notarization/SKILL.md` | Developer ID signing & Notary API v2 | Preflight `security find-identity` + fix broken trust settings; archive -> `xcodebuild -exportArchive` (`method: developer-id`) -> verify chain & timestamp -> `asc notarization submit --wait` -> `asc notarization log` on failure -> `staple`. |
| `/Users/patricedery/.gemini/config/plugins/asc/skills/asc-xcode-build/SKILL.md` | `asc xcode` build/archive/export/version | Prefer `asc xcode archive` & `asc xcode version edit/bump`; note `asc xcode export --method` only accepts `app-store-connect`, `release-testing`, `debugging`, `enterprise` — **use `xcodebuild -exportArchive` for `developer-id`**. |
| `/Users/patricedery/.gemini/config/plugins/asc/skills/asc-signing-setup/SKILL.md` | Certs, profiles, `asc signing sync` / `asc signing run` | Developer ID certs cannot be created via ASC API (use Developer Portal); `asc signing sync push` rejects private-identity sync for `MAC_APP_DIRECT`; use `asc signing run` for ephemeral-keychain CI exports. |
| `/Users/patricedery/.gemini/config/plugins/asc/rules/AGENTS.md` + `asc-cli-usage/SKILL.md` | `asc` safety & CLI conventions | Always run `asc auth status` / `asc doctor` first; API/Keychain calls require running outside terminal sandbox; prefer `--read-only` / `ASC_READ_ONLY=1` / `validate`; **always confirm with user before mutating/publishing/revoking**. |
| `/Users/patricedery/.gemini/config/plugins/cua-driver/skills/cua-driver/SKILL.md` (+ `MACOS.md`, `RUNTIME.md`) | v0.68.0 macOS GUI automation | Strict no-foreground contract; `launch_app` + targeted `get_window_state` + `run_steps({observe:{}})` + `verify_state`; check TCC Accessibility + Screen Recording + macOS 26+ direct-capture consent via `cua-driver permissions status --json`. |

---

## 3. Antigravity Apple Tooling Matrix & 7-Stage Lifecycle Integration

### 3.1 Master Tooling Matrix

| Stage | Primary MCP / Skill | Secondary / Fallback Tools | Key Commands / Skills | Critical macOS 27 / X-Metal Rule |
|---|---|---|---|---|
| **1. Architecture & API Verification** | `sosumi` + `axiom` + `context7` | Local `MacOSX.sdk` headers / `.swiftinterface` | `searchAppleDocumentation`, `fetchAppleVideoTranscript`, `axiom_search_skills(source:"apple"\|"axiom")`, `query-docs` | Verify Swift/Metal protocol conformances & Metal 4.1 symbols directly against `MacOSX.sdk` headers; never trust training memory for OS 26/27 APIs |
| **2. Scaffolding, Swift 6 + C++23 Build & Testing** | `mobilebuildmcp` + `cmake`/`ninja` | `xcodegen` 2.49.0, `xcproject`, `ctest`, `swiftlint`, `xcrun swift-format`, LLVM `clang-tidy` | `session_show_defaults`, `build_macos`, `test_macos`, `swift_package_test`, `get_coverage_report` | Link C++23 core with **Apple Clang 21** (not Homebrew LLVM 23); SwiftPM uses `.cxx2b` not `.cxx23`; delegate Xcode/Metal builds to host-side `mobilebuildmcp` to bypass sandbox traps |
| **3. CPU JIT, Memory, GPU & Hitch Profiling** | `axiom_xcprof_*` + `memorydetective` | Xcode Metal Debugger (`.gputrace` / `MTLCaptureManager`), Instruments GUI (`recordViaInstrumentsApp`) | `axiom_xcprof_record/analyze/compare`, `captureMemgraph`, `analyzeAbandonedMemory`, `verifyFix`, `compareTracesByPattern`, `Metal System Trace`, `Processor Trace`, `Audio System Trace` | Use `axiom_xcprof_compare` for JIT CPU regression gates and `memorydetective` for memgraph/hitch/hang gates; launch with `MallocStackLogging=1` for `.memgraph`; use `MTLCaptureManager` for draw-call/shader GPU captures |
| **4. Crash Symbolication & Runtime Log Triage** | `axiom_xcsym_*` + `memorydetective` (`logShow`/`logStream`) | `lldb-mcp`, `atos`, `dsymutil`, `/usr/bin/log` | `axiom_xcsym_verify/crash/resolve/triage`, `logStream`, `logShow` | **`axiom_xclog_*` is iOS Simulator/device only** — use `memorydetective` `logShow`/`logStream` for macOS; emit a custom JIT PC->guest-PPC symbol table for `MAP_JIT` frames |
| **5. macOS 27 Liquid Glass UI & GUI Verification** | `impeccable` + `axiom` + `cua-driver` | `sosumi` HIG, `XCTest` golden framebuffer checks | `impeccable` (`Operate`/`Experience`, `craft-floor.md`), `axiom-design--liquid-glass`, `liquid-glass-auditor`, `cua-driver` (`get_window_state`, `run_steps`, `verify_state`, `agent_display`, `start_recording`) | **`mobilebuildmcp` `screenshot`/`snapshot_ui` are iOS Simulator only** — use `cua-driver` for macOS GUI tests; use AX `element_token` for chrome and pixels/framebuffer tests for `MTKView` |
| **6. Signing, Hardened Runtime & Notarization** | `asc` (`asc-notarization`, `asc-xcode-build`, `asc-signing-setup`) | `xcodebuild -exportArchive`, `codesign`, `security`, `spctl` | `asc xcode archive`, `xcodebuild -exportArchive` (`developer-id`), `asc notarization package/submit/staple/validate`, `asc signing run` | Direct distribution with Hardened Runtime + `com.apple.security.cs.allow-jit` (no App Sandbox / no MAS); `asc xcode export` lacks `developer-id`; run Keychain/Notary commands unsandboxed with explicit user confirmation |
| **7. `swift-mlx` Architectural Boundary** | Native Metal 4.1 + MetalFX (`MTL4FX*`) for runtime | `swift-mlx` strictly for offline / opt-in auxiliary tooling | `MTL4MachineLearningCommandEncoder`, `MTL4FXFrameInterpolator`, `WiredMemoryTicket` | **Zero `swift-mlx` on the emulation hot path**; any auxiliary MLX tool must live in an actor under a `WiredMemoryTicket` cap |

---

### 3.2 Stage-by-Stage Engineering Playbook

#### Stage 1: Architecture & API Verification
1. **Apple Framework & Metal 4.1 APIs (`sosumi` + `MacOSX.sdk`):**
   - Query `sosumi` `searchAppleDocumentation` -> `fetchAppleDocumentation` for Metal 4.1 (`MTL4CommandQueue`, `MTL4CommandAllocator`, `MTL4RenderCommandEncoder`, `MTL4ArgumentTable`, `MTL4Compiler`, `MTL4Archive`), MetalFX 4 (`MTL4FXSpatialScaler`, `MTL4FXTemporalScaler`, `MTL4FXFrameInterpolator`), `GameController`, `AudioToolbox`/`AVAudioEngine`, and macOS 27 AppKit/SwiftUI APIs.
   - Fetch WWDC 2025/2026 Metal 4 & Liquid Glass sessions via `fetchAppleVideoTranscript` (includes official code samples).
   - **Mandatory verification step (per `sosumi/instructions.md`):** Confirm exact method signatures, `@available(macOS 27, *)` gates, and generic conformance clauses against local SDK headers (`/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/Metal.framework/Headers/MTL4*.h` and `.swiftinterface` files).
2. **Apple-Platform Engineering Patterns (`axiom`):**
   - Run `axiom_search_skills` with targeted queries and read only needed sections via `axiom_read_skill`.
   - High-value verified skills for X-Metal:
     - Graphics & Games: `axiom-graphics--metal-migration`, `axiom-graphics--metal-migration-ref`, `axiom-graphics--display-performance`, `axiom-graphics--hdr-color-ref`, `axiom-graphics--resizable-rendering`, `axiom-games--game-input`.
     - Swift 6 & Ownership: `axiom-concurrency--swift-concurrency`, `axiom-concurrency--synchronization`, `axiom-swift--ownership-conventions`, plus Xcode 27.2's bundled `Swift-InlineArray-Span.md` and `Swift-Concurrency-Updates.md` (`source: "apple"`).
     - macOS Host Architecture: `axiom-macos--appkit-interop`, `axiom-macos--windows`, `axiom-macos--menus-and-commands`, `axiom-macos--settings`, `axiom-macos--direct-distribution`.
3. **C++23 / Build / Third-Party Libraries (`context7`):**
   - Use `resolve-library-id` -> `query-docs` (with `language: "C++"` or `"CMake"`) for CMake 4 presets, Catch2/GoogleTest, FFmpeg `libavcodec` (XMA2 decode), Oaknut/AsmJit (ARM64 codegen), zstd/lz4, and Sparkle auto-update APIs.

---

#### Stage 2: Project Scaffolding, Hybrid Swift 6 + C++23 Build & Testing
**Design Goal:** Give C++23 developers sub-second Ninja/`ctest` iteration while keeping `mobilebuildmcp` (`build_macos`, `build_run_macos`, `test_macos`, `get_coverage_report`) as the zero-friction, single-command build/test harness for the full macOS app.

##### Recommended Hybrid Build Topology
```text
x-metal/
├── core/                         # Pure C++23 emulator engine (CMake 4.5.1 + Ninja 1.13.2)
│   ├── CMakeLists.txt            # Exports compile_commands.json; builds libxmetal_core.a + ctest suites
│   ├── CMakePresets.json         # macos-arm64-debug, macos-arm64-profile, macos-arm64-release (Apple Clang 21!)
│   ├── include/xmetal_bridge/    # Narrow C ABI + Swift-interop-clean C++23 facade + module.modulemap
│   └── src/{base,cpu,memory,gpu,kernel,apu,vfs,hid}/
├── shaders/                      # Static Metal 4.1 .metal shaders (eDRAM resolve, swizzle, blit, UI)
├── Packages/XMetalKit/           # Local SwiftPM package (Swift 6.4.2): Metal 4.1 host, GameController, ViewModels
│   └── Package.swift             # If wrapping C++ directly: cxxLanguageStandard: .cxx2b (NOT .cxx23!)
├── app/                          # Native macOS 27 SwiftUI + AppKit Liquid Glass app + X-Metal.entitlements
├── project.yml                   # XcodeGen 2.49.0 spec -> generates X-Metal.xcodeproj (committed or generated)
├── .mobilebuildmcp/config.yaml   # Persisted macOS defaults for MobileBuildMCP
└── docs/
```

##### How to Make `mobilebuildmcp` Seamless with C++23 + Swift 6
1. **Generate `X-Metal.xcodeproj` declaratively with `xcodegen 2.49.0`** (`project.yml`):
   - Define three build configurations: `Debug` (`-O0 -g`), **`Profile`** (`-O2 -g -fno-omit-frame-pointer`, `DEBUG_INFORMATION_FORMAT = dwarf-with-dsym` — essential for Instruments/`axiom_xcprof`/`axiom_xcsym` on JIT/C++ frames), and `Release` (`-O3 -flto=thin`, `dwarf-with-dsym`, Hardened Runtime).
   - Add an Xcode **Pre-Build Run Script Phase** (or External Build System target dependency) that invokes `cmake --build --preset macos-arm64-${CONFIGURATION}` using **explicit `.xcfilelist` input/output paths** (`libxmetal_core.a` + bridge headers) so incremental `build_macos` runs skip CMake work in milliseconds when C++ files are untouched.
   - **Compiler/ABI discipline:** Always pin `CMAKE_CXX_COMPILER=/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++` (Apple Clang 21.0.0) in `CMakePresets.json` so `libc++`, Swift/C++ interop (`-cxx-interoperability-mode=default`), DWARF debug info, and Mach-O UUIDs match Xcode 27.2. Use Homebrew LLVM 23.1.6 **only** for offline `clang-tidy` / `clang-format` / `clangd` analysis.
   - **Narrow Bridge Boundary:** Expose a clean C ABI (or small non-templated C++23 facade with `SWIFT_IMMORTAL_REFERENCE` / `SWIFT_SHARED_REFERENCE` annotations) in `include/xmetal_bridge/module.modulemap`. Never expose raw template-heavy HIR/JIT/PM4 internals directly to Swift's C++ importer (avoids slow Swift compiles and fragile importer diagnostics).
   - **Static `.metal` shaders** live in the Xcode target's Sources build phase so `xcodebuild` (invoked host-side by `mobilebuildmcp`) compiles them automatically using Xcode's Metal Toolchain Cryptex without hitting terminal sandbox `EPERM`.
2. **Configure `mobilebuildmcp` session defaults once:**
   - First in every session, call `session_show_defaults`.
   - Initialize `.mobilebuildmcp/config.yaml` via:
     ```json
     session_set_defaults({
       "projectPath": "/Users/patricedery/Coding projects/x-metal/X-Metal.xcodeproj",
       "scheme": "X-Metal",
       "configuration": "Debug",
       "arch": "arm64",
       "bundleId": "com.xmetal.emulator",
       "persist": true
     })
     ```
   - Use `xcproject inspect` / `xcproject discover` for fast, read-only `.xcodeproj` auditing without invoking `xcodebuild`.
3. **Two-Tier Automated Test & Coverage Loop:**
   - **Tier 1 — Fast C++23 Core Unit Tests (`cmake` + `ninja` + `ctest`):** Test PPC64 instruction decode, HIR optimization passes, ARM64 emitter encoding, big-endian memory/16 KiB writewatch logic, XEX2 loader, PM4 parser, and Xenos UCODE->MSL translation directly in the sandbox (set `CLANG_MODULE_CACHE_PATH=/tmp/clang-module-cache` if any Apple framework headers are included).
   - **Tier 2 — Full macOS Host, Bridge & Metal 4.1 Integration Tests (`mobilebuildmcp`):**
     - `swift_package_test({packagePath: "Packages/XMetalKit", parallel: true, showCodecov: true})` for pure Swift 6 modules.
     - `test_macos({extraArgs: ["-enableCodeCoverage", "YES", "-resultBundlePath", ".build/X-Metal.xcresult"]})` for live Metal 4.1 device pipelines, `MTL4FX` scalers, Swift<->C++ bridge, and UI view models.
     - Inspect line-level coverage via `get_coverage_report({xcresultPath: ".build/X-Metal.xcresult", showFiles: true})` and `get_file_coverage`.
   - On build/test failures, load Axiom's `build-fixer` or `test-failure-analyzer` agent (`axiom_get_agent`) and `axiom-build--build-debugging` / `axiom-testing--swift-testing`.

---

#### Stage 3: CPU JIT, Memory, GPU Frame-Time & Hitch Profiling
Always profile the **`Profile` build configuration** (`-O2 -g -fno-omit-frame-pointer` + `dSYM`) so stack unwinds across C++23, Swift 6, and Metal callbacks are accurate.

1. **CPU JIT, PPC64 Dispatch & CI Regression Gating (`axiom_xcprof_*`):**
   - Preflight once: `axiom_xcprof_doctor`.
   - Record against the host Mac (defaults to `device: "host"`):
     - General CPU hotspots: `axiom_xcprof_record({attach: "X-Metal", template: "Time Profiler", timeLimit: "30s"})` (or `launch` with `allowLaunch: true` for deterministic headless benchmark runs).
     - Microarchitectural JIT tuning on Apple M6 (branch mispredicts, icache misses from self-modifying code, TLB pressure): record with `template: "CPU Counters"` or `template: "Processor Trace"`.
     - Real-time XMA2/CoreAudio underruns: `template: "Audio System Trace"`.
   - Analyze structured hotspots: `axiom_xcprof_analyze({trace: "<path>.trace", userBinary: "X-Metal", hangThresholdMs: 250})`.
   - **Automated CI JIT regression gate:** Run `axiom_xcprof_compare({baseline: "base.trace", current: "pr.trace", failOnRegression: true, thresholdPct: 3.0})` to catch per-function CPU regressions in PPC64->ARM64 codegen or command-processor parsing.

2. **Memory Footprint, Retain Cycles & Abandoned Caches (`memorydetective`):**
   - Launch X-Metal with **`MallocStackLogging=1`** (mandatory on macOS 26+ for `leaks --outputGraph` to capture complete allocation stacks; pass via `session_set_defaults` `env` or launch environment).
   - **Interactive leak & abandoned-memory loop (critical for 512 MiB UMA + shader/texture cache eviction on 16 GiB Macs):**
     1. Boot title A -> `captureMemgraph({appName: "X-Metal", output: "/tmp/before.memgraph"})`.
     2. Unload title A / boot title B / repeat -> `captureMemgraph({appName: "X-Metal", output: "/tmp/after.memgraph"})`.
     3. Cycle analysis: `analyzeMemgraph` -> `classifyCycle` -> `findRetainers` -> `reachableFromCycle` -> `renderCycleGraph` (Mermaid).
     4. **Non-cycle leak analysis (catches orphaned KVO/NotificationCenter, leaked `MTLBuffer`/texture cache entries, SwiftUI closures):** `analyzeAbandonedMemory({beforePath, afterPath})`.
     5. Jump straight to Swift culprit declarations via `swiftGetSymbolDefinition` / `swiftFindSymbolReferences` (requires IndexStoreDB at `.build/index/store`) / `swiftSearchPattern`.
     6. Gate the fix with `verifyFix({before, after, expectedPatternId, expectedAliveClasses: [...]})`.
   - **Trace-based memory analysis:** Record with `Allocations`, `Leaks`, or `Game Memory` templates -> `inspectTrace` / `summarizeTrace` -> `analyzeAllocations`, `analyzeMemoryFootprint` (tracks peak resident/dirty bytes and VM regions across guest RAM + Metal heaps), `analyzeLeakTimeline`.
   - **CI leak testing:** Use `detectLeaksInXCTest({scheme: "X-Metal", destination: "platform=macOS", processName: "X-Metal", testCaseFilter: "..."})`.

3. **GPU Frame-Time, Hitches, Hangs & Launch Profiling (`memorydetective` + Xcode Metal Debugger):**
   - Discover the local Mac's UDID via `listTraceDevices` and available templates via `listTraceTemplates`.
   - Capture `Metal System Trace`, `Game Performance`, `Animation Hitches`, `App Launch`, or `Power Profiler` via `recordTimeProfile` (passing the Mac's `deviceId`) or `axiom_xcprof_record`. If CLI `xctrace record` ever wedges or needs interactive GPU timeline setup, invoke `memorydetective`'s **`recordViaInstrumentsApp`** escape hatch.
   - Triage with `summarizeTrace({tracePath, focus: "hitches"|"hangs"|"allocations"|"launch"})`, then drill down with `analyzeAnimationHitches` (100 ms threshold), `analyzeHangs` (250 ms threshold — enrich with `analyzeTimeProfile` via `topFramesByHangStartNs`), `analyzeAppLaunch`, and `analyzeEnergyImpact`.
   - Gate PRs with `compareTracesByPattern({before, after, category: "animation-hitches"|"hangs"|"app-launch"})`.
   - **Explicit boundary — Shader & Draw-Call Level GPU Debugging:** Neither `axiom_xcprof_*` nor `memorydetective` inspects individual Metal 4.1 draw calls, shader registers, bound `MTL4ArgumentTable` slots, or 10 MiB eDRAM resolve attachments. For frame-level GPU debugging, wire a developer hotkey/CLI flag using **`MTLCaptureManager`** (`MTLCaptureDestination.gpuTraceDocument`) to write `.gputrace` bundles and open them in **Xcode 27.2's Metal Debugger**.
   - Clean stale trace bloat regularly via `cleanupTraces({dryRun: true, olderThanDays: 7})` before approving deletion.

---

#### Stage 4: Crash Symbolication & Runtime Log Triage
1. **Crash Symbolication (`axiom_xcsym_*`):**
   - When X-Metal crashes (`~/Library/Logs/DiagnosticReports/X-Metal-*.ips` or TestFlight/MetricKit diagnostics):
     1. Validate dSYM UUID/arch parity: `axiom_xcsym_verify({file: "<crash>.ips", dsymPaths: "<build_dsym_dir>"})`.
     2. Symbolicate & classify end-to-end: `axiom_xcsym_crash({file: "<crash>.ips", format: "standard"})`. Check exit codes (`3`/`4`/`7` indicate partial symbolication; exit `1` with `hang_report` routes to `memorydetective` `analyzeHangs`).
     3. Locate missing dSYMs with `axiom_xcsym_find_dsym` / `axiom_xcsym_list_dsyms`, or resolve ad-hoc addresses with `axiom_xcsym_resolve({dsym, loadAddr, addresses})`.
     4. Cluster bulk crash corpora via `axiom_xcsym_triage` (file-path JSONL) and scrub PII with `axiom_xcsym_anonymize` before attaching logs to issues.
   - **Emulator JIT Symbolication Caveat:** Dynamically emitted ARM64 blocks inside `MAP_JIT` regions are **not** Mach-O binaries and have **no dSYM**. `axiom_xcsym_*` will symbolicate all C++23/Swift host frames cleanly, while JIT frames appear as raw hex PCs. **Required X-Metal engineering measure:** Maintain a lock-free ring/table mapping host JIT code ranges `[host_pc_start, host_pc_end) -> (guest_ppc_addr, block_hash, xex_module)` and dump it to crash metadata (plus provide a lightweight `lldb-mcp` helper command to resolve JIT PCs interactively during live debugging!).
2. **Runtime Log Triage (`memorydetective` — NOT `axiom_xclog_*`):**
   - Instrument C++23 (`os_log_create("com.xmetal.emulator", "jit"|"gpu"|"kernel"|"apu"|"vfs")`) and Swift 6 (`Logger(subsystem: "com.xmetal.emulator", category: ...)`) using macOS Unified Logging.
   - **Important:** Do **not** call `axiom_xclog_*` for X-Metal on macOS (those tools target iOS Simulators / physical iOS devices). Instead use:
     - Live bounded capture: `memorydetective` `logStream({process: "X-Metal", subsystem: "com.xmetal.emulator", level: "debug", durationSec: 30})`.
     - Post-mortem lookback: `memorydetective` `logShow({process: "X-Metal", subsystem: "com.xmetal.emulator", last: "5m", level: "info"})`.
   - For deep C++23/JIT signal crashes (e.g., writewatch `EXC_BAD_ACCESS` handlers, corrupted PPC registers), attach with **`lldb-mcp`** (`debugger_list`, `command`) and load Axiom's `axiom-build--lldb` / `crash-analyzer` guidance.

---

#### Stage 5: Native macOS 27 Liquid Glass UI Design & Automated GUI Verification
1. **Design & Craft Workflow (`impeccable` + `axiom` + `sosumi`):**
   - **Surface Mode Discipline (per `impeccable` `mode-operate.md`):**
     - Game Library, Per-Game Settings, Controller Mapper, Performance Inspector, and Memory/Shader Debugger run in **`Operate` mode** — native macOS 27 controls, scanability, tabular numerals for FPS/frametime/guest addresses, zero decorative glass bloat, crisp semantic hierarchy.
     - Active Emulation Window runs in **`Experience` mode** — the Metal 4.1 framebuffer leads edge-to-edge while Liquid Glass HUD/toolbar chrome recedes seamlessly until summoned.
   - **Step-by-step UI execution:**
     1. Run `impeccable context` once per session; capture durable intent in `PRODUCT.md` (`/impeccable init`) and design tokens/surfaces in `DESIGN.md` (`/impeccable shape`).
     2. **Fill Impeccable's macOS platform gap:** Because `impeccable` v4.12.0 ships `ios.md` and `android.md` without a `macos.md` reference, pair it directly with:
        - Axiom's `axiom-design--liquid-glass`, `axiom-design--liquid-glass-ref`, `axiom-macos--windows`, `axiom-macos--menus-and-commands`, `axiom-macos--settings`, `axiom-macos--swiftui-differences`, `axiom-swiftui--toolbars`.
        - Xcode 27.2's bundled `SwiftUI-Implementing-Liquid-Glass-Design.md` and `AppKit-Implementing-Liquid-Glass-Design.md` via `axiom_search_skills(source: "apple")`.
        - `sosumi` `fetchAppleDocumentation("/design/human-interface-guidelines/...")` for macOS windowing, Liquid Glass material hierarchy, and menu-bar HIG rules.
     3. Immediately before editing any SwiftUI/AppKit view, read `impeccable/reference/craft-floor.md` (contrast ≥ 4.5:1, real states: empty/loading/error/disabled, no nested card soup, no decorative glass).
     4. Post-implementation audits: run Axiom's `liquid-glass-auditor`, `swiftui-performance-analyzer`, and `accessibility-auditor` agents (`axiom_get_agent`) alongside `/impeccable audit`, `/impeccable harden`, and `/impeccable polish`.

2. **Automated Native macOS GUI & Visual Verification (`cua-driver` — NOT `mobilebuildmcp`):**
   - **Do NOT use `mobilebuildmcp`'s `screenshot` or `snapshot_ui` for X-Metal on macOS** — those tools are strictly `targetPlatforms: [iOS]` Simulator tools. (Reserve them only if X-Metal ever builds an iOS/iPadOS companion harness.)
   - **Canonical `cua-driver` macOS verification loop:**
     1. Preflight read-only: `health_report()` or `check_permissions({prompt: false})`. Confirm `accessibility` and `screen_recording` are granted (if missing, follow `cua-driver permissions grant` — see §4.3).
     2. Optional isolated virtual screen (keeps the developer's main monitor undisturbed): `agent_display({action: "create", width: 1440, height: 900, name: "xmetal-qa", session: "qa-1"})` -> `set_window_frame` to move X-Metal onto that display (1:1 non-Retina pixels!).
     3. Background-safe launch (never `open -a`): `launch_app({bundle_id: "com.xmetal.emulator", session: "qa-1"})`.
     4. Narrow AX + visual observation: `get_window_state({pid, window_id, query: "Library|Settings|Play", session: "qa-1"})`. Every call returns both a bounded AX tree (with `element_token` `<snapshot_id>:N`) and a screenshot.
     5. Batched interaction & assertion: drive controls via `run_steps({pid, window_id, session: "qa-1", steps: [...], observe: {}})` (or `run_script` for multi-title loops and `invoke_menu` for macOS menu-bar actions like `["Emulation", "Reset"]`). Re-read with `since: "latest"` diffs!
     6. Deterministic postcondition check: `verify_state({pid, window_id, expect: [...], include_screenshot: true})`.
     7. Evidence & visual regression recording: `start_recording({output_dir: "...", record_video: true, session: "qa-1"})` -> execute flow -> `stop_recording()` (uses native macOS ScreenCaptureKit `SCStream` + `SCRecordingOutput` with zero `ffmpeg` dependency).
   - **Handling the Metal 4.1 Game Viewport (`MTKView` / `CAMetalLayer`):** macOS Accessibility exposes the surrounding Liquid Glass SwiftUI/AppKit chrome cleanly (`element_token`), while the live 3D Xbox 360 canvas is opaque to AX. Verify chrome via AX `element_token` + `verify_state`, and verify rendered 3D frames via `get_window_state({include_accessibility_tree: false})` / `zoom` for visual smoke checks **plus** deterministic offscreen Metal texture readback (SSIM / golden PNG diff) inside `test_macos` for pixel-exact GPU regression tests!

---

#### Stage 6: Signing, Hardened Runtime (`allow-jit`), Developer ID Notarization & Release
##### Distribution Channel & Entitlements Architecture
- **Channel:** Direct macOS distribution (**Developer ID Application + Hardened Runtime + Apple Notarization**, optionally Sparkle updates). Do **not** target the Mac App Store while X-Metal uses a dynamic ARM64 JIT (`MAP_JIT`), because App Sandbox + MAS review policies are incompatible with unrestricted console-emulator dynamic code generation.
- **Minimal Required Entitlements (`X-Metal.entitlements`):**
  - `com.apple.security.cs.allow-jit = true` — permits `mmap(..., MAP_JIT)` + per-thread Apple Silicon W^X toggling via `pthread_jit_write_protect_np(0/1)`. **Prefer `allow-jit` strictly over the overly permissive `com.apple.security.cs.allow-unsigned-executable-memory`**, and keep `com.apple.security.app-sandbox = false`.
  - Keep library validation enabled (`com.apple.security.cs.disable-library-validation` omitted) unless loading user-supplied unsigned plugins; sign every bundled dylib/framework (e.g., FFmpeg) with your Developer ID and `--timestamp`.
  - **Hardened Runtime hardware entitlements (only when needed):** Add `com.apple.security.device.audio-input = true` (+ `NSMicrophoneUsageDescription` in `Info.plist`) *only* if Xbox 360 headset microphone passthrough is implemented, and `com.apple.security.device.bluetooth = true` (+ `NSBluetoothAlwaysUsageDescription`) *only* if raw Bluetooth access beyond `GameController` is needed. Do **not** add `com.apple.security.device.usb` — that is an App Sandbox entitlement, not a Hardened Runtime entitlement (and standard USB/Bluetooth controllers via `GameController` / IOKit HID do not need it when `com.apple.security.app-sandbox = false`).

##### Verified End-to-End Release Pipeline (Respecting `asc` Safety Rules)
> **Mandatory Safety & Sandbox Gate (per `asc/rules/AGENTS.md`):**
> 1. Run `asc auth status`, `asc doctor`, and `asc xcode doctor --output json` first.
> 2. Keychain (`security`, `codesign`) and Notary API HTTPS calls (`api.appstoreconnect.apple.com`) **must run outside the default terminal sandbox** — isolate only those exact commands rather than elevating build/prep chains.
> 3. Prefer `--read-only` / `ASC_READ_ONLY=1` and verification passes before any mutation.
> 4. **Always obtain explicit user confirmation** before executing release/submission/certificate mutations (`asc notarization submit`, `asc notarization staple --confirm`, `asc certificates revoke`, `asc publish`, `asc submit`).

1. **Preflight Developer ID Identity (outside sandbox):**
   ```bash
   security find-identity -v -p codesigning | grep "Developer ID Application"
   ```
   - Note (`asc-signing-setup/SKILL.md`): Developer ID Application / Installer certificates **cannot** be created via the App Store Connect API — create them at `https://developer.apple.com/account/resources/certificates/add`. If `codesign` errors with `"Invalid trust settings"` / `errSecInternalComponent`, audit `security dump-trust-settings` and remove custom overrides via `security remove-trusted-cert`.
2. **Version Bump & Archive (`asc-xcode-build`):**
   ```bash
   asc xcode version view --project "X-Metal.xcodeproj" --output json
   asc xcode archive \
     --project "X-Metal.xcodeproj" \
     --scheme "X-Metal" \
     --configuration Release \
     --clean \
     --archive-path ".asc/artifacts/X-Metal.xcarchive" \
     --xcodebuild-flag=-destination \
     --xcodebuild-flag=generic/platform=macOS \
     --output json
   ```
3. **Export with Developer ID (`xcodebuild -exportArchive` — verified CLI limitation!):**
   - **`asc xcode export --method` only accepts `app-store-connect`, `release-testing`, `debugging`, or `enterprise` — it does NOT support `developer-id`.** Therefore, follow `asc-notarization/SKILL.md` with an explicit `ExportOptions.developer-id.plist` (`method = developer-id`, `signingStyle = automatic`, `teamID = <TEAM_ID>`):
     ```bash
     xcodebuild -exportArchive \
       -archivePath ".asc/artifacts/X-Metal.xcarchive" \
       -exportPath ".asc/artifacts/export" \
       -exportOptionsPlist "Packaging/ExportOptions.developer-id.plist"
     ```
   - For isolated CI signing without mutating the login keychain, wrap the export in `asc signing run --identity ... --identity-password-file ... -- xcodebuild -exportArchive ...`. (Note: `asc signing sync push` rejects private-identity sync for `MAC_APP_DIRECT`.)
   - **Verify signature, Hardened Runtime, timestamp, and `allow-jit` entitlement before upload:**
     ```bash
     codesign -dvvv ".asc/artifacts/export/X-Metal.app" 2>&1 | grep -E "Authority|Timestamp|flags="
     codesign -d --entitlements :- ".asc/artifacts/export/X-Metal.app"
     ```
     Confirm `Authority=Developer ID Application: ...`, `Timestamp=...`, `flags=...(runtime)`, and `com.apple.security.cs.allow-jit` = `<true/>`.
4. **Notarize, Staple & Gatekeeper-Verify (`asc` 7.8.0):**
   > **Important CDHash rule:** Apple's notarization ticket binds to the exact artifact submitted (its CDHash). Never submit a `.zip` and then attempt to staple a newly created `.dmg` (that fails with `Error 65: no record` because the `.dmg` itself was never notarized). Choose the matching flow for your release container:

   - **Option A — DMG Release Flow (drag-and-drop installer):**
     ```bash
     # 1. Create and codesign the DMG itself (Developer ID + secure timestamp)
     hdiutil create -volname "X-Metal" -srcfolder ".asc/artifacts/export/X-Metal.app" -ov -format UDZO ".asc/artifacts/X-Metal.dmg"
     codesign --force --timestamp --sign "Developer ID Application: YOUR NAME (TEAM_ID)" ".asc/artifacts/X-Metal.dmg"

     # 2. Submit the signed DMG via Apple Notary API v2 (requires explicit user confirmation + unsandboxed HTTPS)
     asc notarization submit --file ".asc/artifacts/X-Metal.dmg" --wait --output json
     # On failure, inspect the Notary diagnostic log:
     asc notarization log --id "<SUBMISSION_ID>"

     # 3. Staple and validate the notarized DMG, and verify Gatekeeper acceptance
     asc notarization staple --file ".asc/artifacts/X-Metal.dmg" --confirm
     asc notarization validate --file ".asc/artifacts/X-Metal.dmg"
     spctl -a -vvv -t open --context context:primary-signature ".asc/artifacts/X-Metal.dmg"
     ```
   - **Option B — ZIP / Sparkle Release Flow (notarize `.app` via `.zip`, staple `.app`, then repackage):**
     ```bash
     # 1. Package the signed .app into a submission ZIP (uses ditto; never overwrites existing output)
     asc notarization package \
       --file ".asc/artifacts/export/X-Metal.app" \
       --output-path ".asc/artifacts/X-Metal-submit.zip"

     # 2. Submit via Apple Notary API v2 (requires explicit user confirmation + unsandboxed HTTPS)
     asc notarization submit --file ".asc/artifacts/X-Metal-submit.zip" --wait --output json
     # On failure, inspect the Notary diagnostic log:
     asc notarization log --id "<SUBMISSION_ID>"

     # 3. Staple & validate the contained .app bundle (ZIPs cannot be stapled directly), then recreate the distributable ZIP
     asc notarization staple --file ".asc/artifacts/export/X-Metal.app" --confirm
     asc notarization validate --file ".asc/artifacts/export/X-Metal.app"
     spctl -a -vvv -t exec ".asc/artifacts/export/X-Metal.app"
     asc notarization package \
       --file ".asc/artifacts/export/X-Metal.app" \
       --output-path ".asc/artifacts/X-Metal-dist.zip"
     ```
   - Also consult Axiom's `axiom-macos--direct-distribution` and `axiom-security--code-signing` skills for nested dylib signing and Sparkle EdDSA update verification.

---

#### Stage 7: Clear Architectural Boundary on `swift-mlx`

| Workload Category | Use Native Metal 4.1 / MetalFX (`MTL4*`, `MTL4FX*`) | Use `swift-mlx` (`MLX`, `MLXNN`, `MLXFast`) | Rationale |
|---|---|---|---|
| **Xenos R500 GPU emulation, command processor, UCODE->MSL shaders, 10 MiB eDRAM tile/resolve, texture swizzle** | **YES (Mandatory)** | **NO** | Real-time rasterization/compute requires zero-copy `MTL4CommandBuffer` / `MTL4RenderCommandEncoder` / `MTL4ComputeCommandEncoder` control with deterministic sub-millisecond frame pacing. |
| **Real-time upscaling, anti-aliasing & frame generation (720p -> 4K / 60->120 fps)** | **YES (Mandatory)** | **NO** | macOS 27.2 SDK natively ships `MTL4FXSpatialScaler`, `MTL4FXTemporalScaler`, `MTL4FXTemporalDenoisedScaler`, and `MTL4FXFrameInterpolator` running inline on the Metal 4 command buffer. |
| **Inline neural shading / denoising inside the render graph (future)** | **YES (Preferred)** | **NO** | Metal 4 ships native `MTL4MachineLearningCommandEncoder` + `MTL4MachineLearningPipeline` (`Metal.framework`), avoiding cross-queue sync, lazy graph compilation stalls, and MLX's global `evalLock`. |
| **Offline developer / asset pipelines** (e.g., batch AI HD texture-pack upscaling, offline compatibility/shader-pattern clustering, test-suite image similarity analysis) | Optional | **YES (Strong Fit)** | High-throughput batch array/NN workloads on Apple Silicon unified memory where lazy evaluation and Python/Swift parity shine without real-time 16.67 ms deadlines. |
| **Opt-in out-of-band UX features** (e.g., pause-screen OCR/translation overlay for import Xbox 360 titles, local compatibility Q&A) | N/A | **YES (Strictly Isolated)** | Must run out-of-band from the emulation loop inside a dedicated Swift `actor` (since `MLXArray` is non-`Sendable` and lazy ops are not thread-safe) and must never block the main or GPU submission thread. |

**Mandatory 16 GiB Unified-Memory Guardrail if `swift-mlx` Is Ever Added:**
Coordinate any auxiliary MLX workload through `WiredMemoryManager.shared` using `WiredMemoryTicket` (`.reservation` for weights while idle, `.active` via `withWiredLimit` only during inference) with a custom `CappedPolicy` (see `swift-mlx/references/wired-memory.md`) so MLX never starves X-Metal's 512 MiB guest RAM, JIT code cache, or Metal 4 texture heaps. Never call deprecated `GPU.withWiredLimit(...)` or `Memory.withWiredLimit(...)`.

---

## 4. Prerequisites, Friction Points & Day-1 Setup Checklist

### 4.1 Verified Terminal Sandbox Friction Points (Observed on This Host)

Running read-only diagnostics on this Mac exposed **four concrete sandbox collisions** that every X-Metal engineer and agent must plan around:

| Failure Observed in Terminal Sandbox | Exact Error Seen | Root Cause | Recommended Solution |
|---|---|---|---|
| `xcrun metal` / `xcrun metallib` | `couldn't stat toolchains directory: '/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-v27.2.47.0.Fzkfjc' (errno=Operation not permitted)` -> misleading `"missing Metal Toolchain"` | Metal Toolchain is mounted via Cryptex outside sandbox read roots | **Do not re-download MetalToolchain.** Build `.metal` shaders via host-side `mobilebuildmcp` (`build_macos`) or invoke standalone `xcrun metal` unsandboxed |
| `xctrace list templates` / `xctrace record` | `NSCocoaErrorDomain Code=512 ... /private/var/folders/.../C/com.apple.dt.InstrumentsCLI/path_manager` | `DVTInstrumentsAnalysisCore` writes to Darwin's user cache dir outside sandbox | Always invoke Instruments through host-side **`axiom_xcprof_*`** or **`memorydetective`** MCP servers (never raw `xctrace` in sandbox) |
| Bare `swift` CLI invocations | `error opening '/var/folders/.../C/clang/ModuleCache/Swift-*.swiftmodule': Operation not permitted` | Swift/Clang default module cache points to blocked Darwin user cache dir | Use **`mobilebuildmcp`** (`swift_package_build`/`swift_package_test`/`build_macos`) for Swift builds; for sandboxed `clang++`/`cmake`, pass `CLANG_MODULE_CACHE_PATH=/tmp/clang-module-cache` |
| `asc` API / `security` / `codesign` | Keychain & HTTPS `api.appstoreconnect.apple.com` access denied | Terminal sandbox blocks network and macOS Keychain | Split command chains; run **only** the single Keychain/Notary command with `BypassSandbox: true` after explicit user confirmation |

### 4.2 Other Tool-Specific Friction Points & Prerequisites

1. **`mobilebuildmcp` workflow scoping & session defaults:**
   - Must call `session_show_defaults` first in every session.
   - `ui-automation` and `debugging` workflows do **not** support macOS (`targetPlatforms` are iOS / Simulator only). Use `cua-driver` for macOS GUI and `lldb-mcp` for macOS LLDB.
   - If `scaffold_macos_project` or Xcode IDE bridge (`xcode-ide`) is desired later, enable via `manage-workflows` or `.mobilebuildmcp/config.yaml` and reload the MCP session.
2. **SwiftPM `CXXLanguageStandard` naming trap:**
   - Xcode 27.2's `PackageDescription` exposes `.cxx2b` and `.gnucxx2b` (which emit `-std=c++2b` -> `__cplusplus == 202302L`), **not** `.cxx23`. Using `.cxx23` fails manifest compilation.
3. **`memorydetective` macOS prerequisites:**
   - Launch X-Metal with `MallocStackLogging=1` before calling `captureMemgraph` (macOS 26+ regression in `leaks --outputGraph`).
   - Build an IndexStoreDB (`swift build -Xswiftc -index-store-path -Xswiftc <repo>/.build/index/store`) if using `swiftFindSymbolReferences`.
   - Trace root defaults to `$MEMORYDETECTIVE_TRACE_ROOT` (`~/Library/Application Support/memorydetective/traces`); periodically prune with `cleanupTraces`.
   - If `recordTimeProfile` hangs on a specific Instruments template, use `recordViaInstrumentsApp` (user-in-loop fallback).
4. **`axiom_xcprof_record` safety guards:**
   - `launch` requires `allowLaunch: true`; `allProcesses` requires `allowAllProcesses: true`; external output paths outside `XCPROF_TRACE_ROOT` require `allowExternalOutput: true`; `maxDuration` defaults to `60s`.
5. **`cua-driver` macOS TCC & direct-capture onboarding:**
   - Requires two TCC grants attributed to `com.trycua.driver` (`/Applications/CuaDriver.app`): **Accessibility** and **Screen Recording**, plus macOS 26+ (Tahoe/27) one-time **direct-capture consent** for ScreenCaptureKit recording.
   - Run `cua-driver permissions grant` once interactively (or `cua-driver permissions status --json` for read-only check). For unattended CI runs, start `cua-driver serve --no-automation-prompts` before connecting MCP so Automation consent prompts fail closed instead of hanging.
6. **`impeccable` macOS gap:**
   - No `macos.md` native platform reference exists in Impeccable v4.12.0; always pair with Axiom's `axiom-macos--*` / `axiom-design--liquid-glass` skills and Sosumi HIG.
7. **`asc` Developer ID export & sync limits:**
   - `asc xcode export --method` lacks `developer-id` (use `xcodebuild -exportArchive` with `ExportOptions.plist`).
   - Developer ID certificates cannot be minted via ASC API (create in Apple Developer Portal).
   - `asc signing sync push` rejects private-identity sync for `MAC_APP_DIRECT`.

### 4.3 Day-1 Bootstrap Checklist for X-Metal

- [ ] **Toolchain check:** Confirm `xcodebuild -version` (`27.2`), `cmake --version` (`4.5.1`), `ninja --version` (`1.13.2`), `xcodegen --version` (`2.49.0`), `asc --version` (`7.8.0`), `cua-driver --version` (`0.68.0`).
- [ ] **Create `core/CMakePresets.json`:** Pin Apple Clang 21 (`-std=c++23`), Ninja generator, `CMAKE_EXPORT_COMPILE_COMMANDS=ON`, `ccache` launcher, and `Debug` / `Profile` (`-O2 -g -fno-omit-frame-pointer`) / `Release` presets.
- [ ] **Create `project.yml` (XcodeGen) -> `X-Metal.xcodeproj`:** Wire CMake pre-build phase with `.xcfilelist` outputs, `X-Metal.entitlements` (`com.apple.security.cs.allow-jit`), `DWARF with dSYM File` in `Profile`/`Release`, and `enableCodeCoverage: true` on test schemes.
- [ ] **Persist MobileBuildMCP defaults:** Call `session_show_defaults` -> `session_set_defaults({projectPath, scheme: "X-Metal", configuration: "Debug", arch: "arm64", bundleId: "com.xmetal.emulator", persist: true})` to write `.mobilebuildmcp/config.yaml`.
- [ ] **Verify profiling & crash pipelines:** Call `axiom_xcprof_doctor` and `memorydetective` `listTraceDevices` + `listTraceTemplates` once to confirm host recording readiness.
- [ ] **Verify GUI QA readiness:** Run `cua-driver` `health_report()` (or `check_permissions({prompt: false})`) and complete `cua-driver permissions grant` if Accessibility / Screen Recording / direct capture are pending.
- [ ] **Verify release readiness (when ready to ship):** Outside sandbox, run `asc auth status`, `asc doctor`, `asc xcode doctor --output json`, and `security find-identity -v -p codesigning | grep "Developer ID Application"`.
