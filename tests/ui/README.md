# Xello Native macOS GUI QA Suite (`tests/ui/`)

Automated, background-safe native macOS 27 GUI verification suite for **Xello** (`com.xello.emulator`), powered by **`cua-driver`** (`>= 0.68.0`) and traced 1:1 to [docs/DESIGN.md](../../docs/DESIGN.md#L312-L368) and [docs/PRODUCT.md](../../docs/PRODUCT.md).

---

## Files in This Directory

| File | Role |
| :--- | :--- |
| [cua_qa_plan.json](./cua_qa_plan.json) | Machine-readable declarative QA contract specifying all **7 normative menu paths**, all **20 mandatory `accessibilityIdentifier`s**, **7 Sprint #12 UX `accessibilityIdentifier`s**, hygiene invariants, and all **6 end-to-end QA scenarios**. |
| [run_cua_qa.sh](./run_cua_qa.sh) | Executable (`BSD-3-Clause`, `set -euo pipefail`) `cua-driver` runner supporting `--dry-run`, `--app`, `--recording-dir`, `--no-recording`, and `--help`, with isolated `1440x900` virtual `agent_display` management and guaranteed `trap` cleanup. |
| [README.md](./README.md) | Usage, macOS TCC prerequisites, synthetic fixture behavior, and traceability to `docs/DESIGN.md`. |

---

## Prerequisites

### Dry-Run Mode (Sandbox & CI Safe)
- `bash`, `python3` (standard macOS system binaries)
- Optional: `cua-driver` on `$PATH` (reported when present)
- Launches **zero** GUI processes, creates **zero** virtual displays, and writes **nothing** under `.local-baselines/`.

### Live GUI QA Mode
- **OS & Hardware:** macOS 27.0+ on Apple Silicon M3+ (`MTLGPUFamilyApple9` + `MTLGPUFamilyMetal4`).
- **Built App:** `Xello.app` built via Xcode / `mobilebuildmcp` (`build_macos`) with `CFBundleIdentifier = com.xello.emulator`.
- **Driver:** `cua-driver` `>= 0.68.0` on `$PATH`.
- **macOS TCC Permissions (Manual User Approval Required):**
  1. Run `cua-driver permissions grant` in an interactive macOS desktop session.
  2. Under **System Settings > Privacy & Security**, enable **CuaDriver** (`/Applications/CuaDriver.app`) for both:
     - **Accessibility** (required for AX tree inspection, snapshot-bound `element_token` actions, and native `invoke_menu`)
     - **Screen & System Audio Recording** (required for grounding screenshots and trajectory capture)
  3. Confirm readiness read-only via `cua-driver permissions status --json`.

> **Permission Hygiene:** `run_cua_qa.sh` checks permissions strictly read-only (`permissions status --json`, `check_permissions({"prompt":false})`, `health_report`) and exits cleanly with exit code `2` and actionable instructions if either grant is missing. It **never** attempts any macOS TCC or permission bypass.

---

## Usage

```bash
# 1. Validate plan contract, JSON schema, cua-driver CLI, and ephemeral /tmp XEX2 fixture (no GUI)
./tests/ui/run_cua_qa.sh --dry-run

# 2. Run full live QA against installed/registered com.xello.emulator
./tests/ui/run_cua_qa.sh

# 3. Run full live QA against a specific freshly built Xello.app bundle
./tests/ui/run_cua_qa.sh --app ./build/DerivedData/Build/Products/Debug/Xello.app

# 4. Run live QA without per-turn trajectory recording, writing report to a custom directory
./tests/ui/run_cua_qa.sh --no-recording --recording-dir ./.local-baselines/ui_qa_custom

# 5. Print CLI usage
./tests/ui/run_cua_qa.sh --help
```

---

## Isolation, Synthetic Fixture & Cleanup Guarantees

- **Zero Dependency on `games/` or `SystemUpdate/`:** The suite **never** reads, writes, lists, or depends on `games/` or `SystemUpdate/`. For Scenario 4 (`Experience` mode & Zero-Gameplay-Glass), `run_cua_qa.sh` generates a clean-room, unencrypted looping PPC64 XEX2 binary (`synthetic_loop.xex`, TitleID `584D0009`, importing `xboxkrnl.exe!VdSwap` `0x025B`, matching `tests/unit/runtime/phase9_bridge_test.cc`) inside an ephemeral `/tmp/xello_ui_qa_*` directory marked read-only (`0444`).
- **No-Foreground Contract (`agent_display`):** Live runs create an isolated `1440x900` virtual display via `cua-driver call agent_display '{"action":"create",...}'` and position `Xello.app` windows there via `set_window_frame`. The runner never calls `open -a`, `osascript activate`, or `cliclick`, and uses snapshot-bound `element_token` (`<snapshot_id>:N`) actions via `run_steps` and native `invoke_menu`.
- **Mandatory `trap` Cleanup (`EXIT INT TERM`):** On normal exit, assertion failure, or interruption, `run_cua_qa.sh` deterministically:
  1. Stops trajectory recording (`stop_recording` / `cua-driver recording stop`),
  2. Cooperatively quits `com.xello.emulator` (`Cmd+Q`, escalating to `kill_app` only if unresponsive),
  3. Destroys the virtual `agent_display` (`action: "remove"`),
  4. Ends the named `cua-driver` session (`end_session`), and
  5. Removes the ephemeral `/tmp/xello_ui_qa_*` synthetic fixture directory.
- **Local-Only Output Artifacts (`.local-baselines/`):** Live runs write structured results to `.local-baselines/ui_qa/cua_qa_report.json` (plus `screenshots/` and optional `trajectory/`). `.local-baselines/` is strictly `.gitignore`d and never committed or bundled.

---

## Traceability to `docs/DESIGN.md`

### End-to-End QA Scenarios

| # | Scenario ID | Mode Transition | Key Assertions |
| :---: | :--- | :--- | :--- |
| 1 | `01_cold_launch_operate_mode` | Cold -> `Operate` | `library.emptyState` or `library.grid`, `library.search`, `library.addFolderButton` **PRESENT**; `viewport.metalHost`, `viewport.pauseHud`, `hud.swapDiscButton`, `hardware.unsupportedView` **ABSENT**; when populated, non-destructive Inspector probe verifies `inspector.saveDataSection`, `inspector.dlcUpdatesSection`, and `library.compatBadge`. |
| 2 | `02_hardware_diagnostics_sheet` | `Operate` | `invoke_menu(["View", "Show Hardware Diagnostics"])` -> `diagnostics.sheet` **PRESENT** -> `Esc` -> `diagnostics.sheet` **ABSENT**. |
| 3 | `03_native_settings_window` | `Operate` | `⌘,` -> `settings.tab.graphics` (`settings.upscalerPicker`, `settings.edramModePicker`, `settings.hdrToggle`, `settings.neuralOpticalFlowToggle`), `settings.tab.audio`, `settings.tab.input` (`settings.guideButtonSettings`, `settings.testRumbleButton` when controller connected/visible), `settings.tab.system` (`settings.systemLinkStatus`) -> `⌘W`. |
| 4 | `04_synthetic_xex_experience_zero_glass` | `Operate` -> `Experience` | Launch read-only `/tmp` `synthetic_loop.xex` -> `viewport.metalHost` **PRESENT**; **`viewport.pauseHud`**, `hud.*` (including `hud.swapDiscButton`), and `viewport.perfHud` **ABSENT** (non-truncated AX tree proving the **0% Gameplay Liquid Glass** invariant!). |
| 5 | `05_pause_hud_mount_unmount_cycle` | `Experience` (Paused -> Running) | `invoke_menu(["Emulation", "Pause / Resume"])` -> **`viewport.pauseHud`, `hud.resumeButton`, `hud.resetButton`, `hud.stopButton`, `hud.settingsButton` PRESENT** (+ `hud.swapDiscButton` probe) -> `run_steps` click `hud.resumeButton` (`element_token`) -> **`viewport.pauseHud` and `hud.swapDiscButton` ABSENT**. |
| 6 | `06_clean_session_teardown_and_quit` | `Experience` -> `Operate` -> Exit | `invoke_menu(["Emulation", "Stop"])` -> `viewport.metalHost`, `viewport.pauseHud`, `hud.swapDiscButton` **ABSENT**, Library restored -> `⌘Q` -> zero remaining windows and process exited. |

### Normative Contract Coverage (100% Parity with `docs/DESIGN.md` Lines 319–355 + Sprint #12 UX)

- **7 Normative Menu Paths:**
  `["File", "Open Game..."]`, `["File", "Add Games Folder..."]`, `["Emulation", "Pause / Resume"]`, `["Emulation", "Reset"]`, `["Emulation", "Stop"]`, `["Emulation", "Toggle Performance HUD"]`, `["View", "Show Hardware Diagnostics"]` (plus standard `["Xello", "Settings..."]`).
- **20 Mandatory `accessibilityIdentifier`s:**
  `library.search`, `library.addFolderButton`, `library.grid`, `library.emptyState`, `library.launchButton`, `viewport.metalHost`, `viewport.pauseHud`, `hud.resumeButton`, `hud.resetButton`, `hud.stopButton`, `hud.settingsButton`, `settings.tab.graphics`, `settings.tab.audio`, `settings.tab.input`, `settings.tab.system`, `settings.guideButtonSettings`, `settings.upscalerPicker`, `settings.edramModePicker`, `settings.hdrToggle`, `diagnostics.sheet`.
- **7 Sprint #12 UX Verification `accessibilityIdentifier`s:**
  `settings.neuralOpticalFlowToggle`, `settings.systemLinkStatus`, `settings.testRumbleButton`, `hud.swapDiscButton`, `inspector.saveDataSection`, `inspector.dlcUpdatesSection`, `library.compatBadge` (exact or `library.compatBadge.<TITLE_ID>`).
