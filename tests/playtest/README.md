# X-Metal Deterministic Playtest & Visual/Perf Feedback Harness

This directory hosts reusable, generic `.playtest.toml` scripts for X-Metal's automated Xbox 360 playtesting, visual quality analysis, golden-frame regression checking, and correlated performance telemetry loop (`xmetal-cli --stage=playtest`).

> **Clean-Room Rule:** Never commit game assets, screenshots, `.gputrace` files, or machine-specific paths to `games/` or `SystemUpdate/` here. All playtest outputs default to `.local-baselines/playtest/` (strictly `.gitignore`d).

---

## Quick Start

```bash
# Single title using the built-in menu-navigation probe (START -> DPAD_DOWN -> A)
xmetal-cli --stage=playtest --title=/path/to/title.iso

# Single title with a custom declarative script & golden reference comparison
xmetal-cli --stage=playtest \
  --title=/path/to/title.iso \
  --playtest-script=tests/playtest/templates/title_boot_and_press_start.playtest.toml \
  --playtest-golden-dir=/path/to/golden_pngs \
  --playtest-out=.local-baselines/playtest/my_run \
  --playtest-capture-gputrace-on-error

# Read-only corpus sweep (--smoke selects one anchor title; --full tests all titles)
xmetal-cli --stage=playtest --games-dir=./games --smoke --playtest-max-ms=8000
```

## CLI Flags (`--stage=playtest`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--title=<path>` | — | Single Xbox 360 title (`.iso`, `.zar`, `.xex`, GOD/SVOD, STFS, or directory). |
| `--games-dir=<dir>` | — | Read-only title corpus directory (auto-discovers sibling `dlc/`). |
| `--playtest-script=<path.toml>` | Built-in probe | Declarative `.playtest.toml` input & assertion script. |
| `--playtest-ref-spec=<path.reference.toml>` | — | Real Xbox 360 hardware reference spec (`native_fps`, `native_width/height`, perceptual thresholds & checkpoints). |
| `--playtest-out=<dir>` | `.local-baselines/playtest` | Output directory for `playtest_report.json`, `frames/*.png`, diff heatmaps, and `.gputrace`. |
| `--playtest-golden-dir=<dir>` | — | Directory containing golden reference `.png` images referenced by `golden_file`. |
| `--playtest-max-ms=<ms>` | `8000` | Maximum playtest wall-clock duration in milliseconds. |
| `--playtest-gpu=metal4\|null` | `metal4` | Graphics backend (`metal4` falls back cleanly to `null` if no Metal 4.1 GPU is present). |
| `--playtest-capture-gputrace-on-error` | off | Schedules an Xcode `.gputrace` capture automatically on the first visual error. |

---

## Declarative `.playtest.toml` Schema

Top-level metadata:
- `name` (string): Script identifier recorded in `playtest_report.json`.
- `description` (string): Human-readable description.
- `default_max_ms` (uint32): Default playtest wall-clock cap (overridden by `--playtest-max-ms`).
- `sample_interval_ms` (uint32, default `4`): Polling cadence for swaps, frametimes, and analog ramps.

Each `[[steps]]` entry supports:

| Action | Fields | Behavior |
| :--- | :--- | :--- |
| `press` | `button` or `buttons = [...]`, `user_index` (`0..3`), `duration_ms` / `duration_frames`, `release_after_ms` | Presses Xbox 360 button(s), waits hold duration, releases, and optionally settles for `release_after_ms`. |
| `hold` | `button` or `buttons = [...]`, `user_index`, `duration_ms` / `duration_frames` | Presses and keeps button(s) held across subsequent steps. |
| `release` | Optional `button` / `buttons`, `user_index`, `duration_ms` / `duration_frames` | Releases specified button(s), or clears all buttons + analog axes when omitted. |
| `analog` | `lx`, `ly`, `rx`, `ry` in `[-1.0, 1.0]`, `lt`, `rt` in `[0.0, 1.0]`, `ramp_ms`, `duration_ms`, `hold` | Smoothly ramps and holds virtual sticks/triggers, then returns to neutral unless `hold = true`. |
| `wait` | `duration_ms`, `wait_swaps` | Waits for wall-clock duration and/or `VdSwap` increments while sampling frametimes & RSS. |
| `capture` | `label`, optional `golden_file` | Reads back RGBA8 frame (Metal 4.1 readback or guest frontbuffer fallback), writes `frames/frame_NNNNNN_<label>.png`, analyzes visual quality, and writes `_diff.png` if `golden_file` is set. |
| `assert_visual` | `expect_not_black`, `expect_changed_from_prev`, `min_non_black_ratio`, `max_tile_seam_score`, `max_magenta_ratio`, `min_golden_ssim`, `golden_file` | Fails the step with a structured `PlaytestIssue` if any visual predicate fails. |
| `assert_perf` | `min_fps`, `max_p99_frame_ms`, `max_hitches_100ms`, `max_audio_underruns`, `max_rss_mib` | Fails the step if rolling frametime, audio underrun, or resident memory budgets are exceeded. |

Supported Xbox 360 buttons: `A`, `B`, `X`, `Y`, `START`, `BACK`, `GUIDE`, `DPAD_UP`, `DPAD_DOWN`, `DPAD_LEFT`, `DPAD_RIGHT`, `LB`, `RB`, `LS`, `RS`.

---

## Automated Feedback Loop

1. Run `xmetal-cli --stage=playtest ...`.
2. Inspect `<playtest-out>/playtest_report.json` for structured `issues[]` (`severity`, `category`, `metric_value`, `threshold`, `diagnosis`, `suggested_subsystem`).
3. View `<playtest-out>/frames/frame_NNNNNN_<label>.png` (and `_diff.png` heatmaps) directly in macOS Preview or AI vision tools.
4. Fix the identified GPU / shader / eDRAM / kernel / audio / performance defect and re-run to confirm `passed: true` and `error_count: 0`.
