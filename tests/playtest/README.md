# Xello Deterministic Playtest & Visual/Perf Feedback Harness

This directory hosts reusable, generic `.playtest.toml` scripts and real-hardware `.reference.toml` manifests for Xello's automated Xbox 360 playtesting, visual quality analysis, Tier-A vs. Tier-B eDRAM differential bisects, and correlated performance telemetry loop (`xello-cli --stage=playtest`).

> **Clean-Room Rule:** Never commit game assets, retail corpus screenshots from `.local-baselines/`, `.gputrace` files, or machine-specific paths to `games/` or `SystemUpdate/` here. All playtest outputs default to `.local-baselines/playtest/` (strictly `.gitignore`d).

---

## Reusable Templates (`tests/playtest/templates/`)

| Template | Default Cap | Purpose |
| :--- | :---: | :--- |
| [title_boot_and_press_start.playtest.toml](templates/title_boot_and_press_start.playtest.toml) | `10,000 ms` | Fast menu-navigation smoke probe (`boot → capture → START → DPAD_DOWN + A → capture`). |
| [deep_boot_progression.playtest.toml](templates/deep_boot_progression.playtest.toml) | `26,000 ms` | **Deep retail boot probe (`45 / 95 / 145` swaps):** waits for ~45, ~95 (`+50`), and ~145 (`+50`) `VdSwap`s interspersed with `START` & `A` presses, capturing `swap_45`, `swap_95`, and `swap_145` PNGs (`settle_non_black_swaps = 15` to ride through inter-logo fade-to-black transitions cleanly) and checking non-magenta / tile-seam invariants past initial MPQ/package loads. |
| [extended_bink_and_menu.playtest.toml](templates/extended_bink_and_menu.playtest.toml) | `45,000 ms` | **Extended Multi-Bink FMV & 3D menu probe (`45 / 120 / 240 / 400` swaps, `RES-MULTI-BINK`):** advances past multi-screen legal/trademark sequences and multi-movie UE3/Blam!/MT-Framework Bink intro chains into 3D title menus with `settle_non_black_swaps = 20` (`240..420` swaps) and `forbid_geometry_explosion = true`. |
| [menu_to_gameplay.playtest.toml](templates/menu_to_gameplay.playtest.toml) | `60,000 ms` | **Interactive Menu-to-Gameplay probe (`45 / 120 / 240 / 320 / 420 / 560` swaps + live analog probe):** drives retail titles from boot splash (`START`), legal/autosave (`A`), title screen (`START`), storage/profile confirm (`A`), and main menu (`A`) into live 3D gameplay (`swap_560` + stick/trigger probe → `early_gameplay` checkpoint auto-matched against `.reference.toml`). |
| [deep_gameplay_push.playtest.toml](templates/deep_gameplay_push.playtest.toml) | `120,000 ms` | **Deep Multi-Bink, Multi-Layer Menu & 3D Gameplay Push:** title-agnostic progression riding multi-Bink intros (`settle_non_black_swaps = 20`, `forbid_geometry_explosion = true`), navigating nested menus (`START`, `A`, `DPAD_DOWN`, `DPAD_UP`), and executing 3 sustained gameplay input waves (sticks, triggers, bumpers, face buttons) capturing `title_screen`, `main_menu`, `opening_scene`, `early_gameplay`, and `heavy_lighting_stress` with steady-state hitch & RSS slope gates. |
| [gameplay_input_sweep.playtest.toml](templates/gameplay_input_sweep.playtest.toml) | `12,000 ms` | Analog stick (`LX/LY`, `RX/RY`), trigger (`LT/RT`), bumper, and face-button sweep with frametime, RSS & AUHAL underrun gates. |
| [soak_streaming_stability.playtest.toml](templates/soak_streaming_stability.playtest.toml) | `60,000 ms` | **Streaming & UMA residency soak (`--playtest-max-ms=1800000` for 30-min soak; stops cleanly at `--playtest-max-ms` cap):** multi-stage menu + controller/camera streaming sweep with periodic `capture` (`settle_non_black_swaps = 15`, `forbid_geometry_explosion = true`) and `assert_perf` enforcing `max_rss_mib = 3584.0` (`<= 3.5 GiB`), `max_hitches_100ms = 0` (steady-state post-warmup), `max_audio_underruns = 0`, and `max_rss_slope_mib_per_min = 5.0` at 10/20/30-min checkpoints. |
| [playable_soak.playtest.toml](templates/playable_soak.playtest.toml) | `900,000 ms` | **15-Minute `Playable` Rubric Certification Soak (`docs/COMPATIBILITY_MATRIX.toml`):** title-agnostic boot -> menus -> 3D gameplay -> 5/10/15-min wall-clock soak intervals (no 30-FPS `wait_swaps` early-exit caps on Stages 5–7 so 60-FPS titles sustain `>= 900,000 ms`) enforcing all 5 objective `Playable` criteria (`forbid_flat_occlusion_band = true`, `forbid_geometry_explosion = true`, real `auhal` audio with `max_audio_underruns = 0`, `max_rss_mib = 3584.0`, `max_hitches_100ms = 0`, `max_rss_slope_mib_per_min = 5.0`), evaluated by `PlaytestHarness::EvaluatePlayableRubric()` and emitting `.local-baselines/certifications/<TITLE_ID>.playable.json` on pass. |
| [multi_disc_swap_probe.playtest.toml](templates/multi_disc_swap_probe.playtest.toml) | `30,000 ms` | **Multi-disc VFS hot-swap probe (`action = "swap_disc"`, `disc_path = "{DISC2}"`):** boots Disc 1, captures initial state, atomically swaps `\Device\Cdrom0` to `--playtest-disc2`, pumps post-swap frames, and asserts clean rendering + `0` underruns/crashes. |

---

## Quick Start

```bash
# 1. Deep retail boot progression probe (45 / 95 / 145 swaps + real-hardware reference spec)
xello-cli --stage=playtest \
  --title="./games/<TITLE_ISO_OR_DIR>" \
  --playtest-script=tests/playtest/templates/deep_boot_progression.playtest.toml \
  --playtest-ref-spec=tests/playtest/reference_specs/<TITLE_ID>.reference.toml \
  --playtest-out=.local-baselines/playtest/deep_probe \
  --playtest-capture-gputrace-on-error

# 1b. Interactive menu-to-gameplay progression probe (45 / 120 / 240 / 320 / 420 / 560 swaps + stick/trigger probe)
xello-cli --stage=playtest \
  --title="./games/<TITLE_ISO_OR_DIR>" \
  --playtest-script=tests/playtest/templates/menu_to_gameplay.playtest.toml \
  --playtest-ref-spec=tests/playtest/reference_specs/<TITLE_ID>.reference.toml \
  --playtest-out=.local-baselines/playtest/menu_to_gameplay \
  --playtest-capture-gputrace-on-error

# 1c. Deep multi-Bink & multi-layer menu-to-3D-gameplay push (all 5 canonical .reference.toml checkpoints)
xello-cli --stage=playtest \
  --title="./games/<TITLE_ISO_OR_DIR>" \
  --playtest-script=tests/playtest/templates/deep_gameplay_push.playtest.toml \
  --playtest-ref-spec=tests/playtest/reference_specs/<TITLE_ID>.reference.toml \
  --playtest-out=.local-baselines/playtest/deep_gameplay_push \
  --playtest-capture-gputrace-on-error

# 2. Automated 10s Tier-A vs. Auto eDRAM A/B bisect (isolates ROV/clear vs. upstream CPU/UCODE bugs)
xello-cli --stage=playtest \
  --title="./games/<TITLE_ISO_OR_DIR>" \
  --playtest-ab-tier-a \
  --playtest-max-ms=10000 \
  --playtest-out=.local-baselines/playtest/ab_bisect

# 3. Single title with golden reference comparison
xello-cli --stage=playtest \
  --title=/path/to/title.iso \
  --playtest-script=tests/playtest/templates/title_boot_and_press_start.playtest.toml \
  --playtest-golden-dir=/path/to/golden_pngs \
  --playtest-out=.local-baselines/playtest/my_run

# 4. Read-only corpus sweep (--smoke selects one anchor title; --full tests all titles;
#    auto-discovers tests/playtest/reference_specs/<TITLE_ID>.reference.toml incl. alias IDs
#    and defaults to --audio=auhal; add --apu.mute=true for silent speaker runs)
xello-cli --stage=playtest --games-dir=./games --audio=auhal --apu.mute=true --smoke --playtest-max-ms=8000

# 5. 15-minute Playable rubric certification soak (emits .local-baselines/certifications/<TITLE_ID>.playable.json on pass)
xello-cli --stage=playtest \
  --title="./games/<TITLE_ISO_OR_DIR>" \
  --audio=auhal \
  --apu.mute=true \
  --playtest-script=tests/playtest/templates/playable_soak.playtest.toml \
  --playtest-out=.local-baselines/playtest/playable_soak_15m

# 6. 30-minute streaming & UMA residency soak (<= 3.5 GiB RSS, 0 hitches > 100 ms, 0 AUHAL underruns)
xello-cli --stage=playtest \
  --title="./games/<TITLE_ISO_OR_DIR>" \
  --audio=auhal \
  --playtest-script=tests/playtest/templates/soak_streaming_stability.playtest.toml \
  --playtest-ref-spec=tests/playtest/reference_specs/<TITLE_ID>.reference.toml \
  --playtest-max-ms=1800000 \
  --playtest-out=.local-baselines/playtest/soak_30m

# 7. Multi-disc hot-swap probe (Disc 1 -> Disc 2 live VFS swap via {DISC2})
xello-cli --stage=playtest \
  --title="./games/<DISC1_ISO_OR_DIR>" \
  --playtest-disc2="./games/<DISC2_ISO_OR_DIR>" \
  --playtest-script=tests/playtest/templates/multi_disc_swap_probe.playtest.toml \
  --playtest-out=.local-baselines/playtest/multi_disc_swap
```

## CLI Flags (`--stage=playtest`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--title=<path>` | — | Single Xbox 360 title (`.iso`, `.zar`, `.xex`, GOD/SVOD, STFS/PIRS, or directory). |
| `--games-dir=<dir>` | — | Read-only title corpus directory (auto-discovers sibling `dlc/`). |
| `--playtest-script=<path.toml>` | Built-in probe | Declarative `.playtest.toml` input & assertion script. |
| `--playtest-disc2=<path>` | — | Secondary disc path (`.iso`, `.zar`, STFS/PIRS, GOD/SVOD, or directory) substituted for `disc_path = "{DISC2}"` during `swap_disc` steps. |
| `--playtest-ref-spec=<path.reference.toml>` | Auto-discovered | Real Xbox 360 hardware reference spec ([reference_specs/README.md](reference_specs/README.md)). When omitted, `xello-cli` auto-discovers `tests/playtest/reference_specs/<TITLE_ID>.reference.toml` per title (including alias Title IDs such as `5841144C -> 43430840`). |
| `--playtest-out=<dir>` | `.local-baselines/playtest` | Output directory for `playtest_report.json`, `frames/*.png`, diff heatmaps, and `.gputrace`. When `EvaluatePlayableRubric()` passes on a retail title, also writes `.local-baselines/certifications/<TITLE_ID>.playable.json`. |
| `--playtest-golden-dir=<dir>` | — | Directory containing golden reference `.png` images referenced by `golden_file`. |
| `--playtest-max-ms=<ms>` | Script `default_max_ms` (`8000`) | Maximum playtest wall-clock duration in milliseconds. |
| `--playtest-gpu=metal4\|null` | `metal4` | Graphics backend. Explicitly requesting `metal4` when no live Metal 4.1 GPU is available (e.g. inside a GPU-restricted sandbox) hard-fails with a diagnostic error rather than silently running `null`; pass `null` explicitly for headless CI. |
| `--audio=auhal\|null` | `auhal` | Audio backend for `--stage=playtest`. Defaults to live 48 kHz CoreAudio AUHAL + XMA2 (`auhal`); pair with `--apu.mute=true` for silent speaker runs while keeping full AUHAL DAC pacing and XMA2 decode active. Passing `--audio=null` is smoke-only and cannot pass `EvaluatePlayableRubric()` Criterion 4. |
| `--playtest-ab-tier-a` | off | Runs each target twice (`gpu.edram_mode="auto"` into `<out>/auto` vs. `"tier_a"` into `<out>/tier_a`), compares corresponding captures via `FrameQualityAnalyzer::CompareTierFrames()`, prints a concise `[A/B Tier-A vs Auto]` verdict, and records `"ab_tier_comparison"` in the JSON report. |
| `--playtest-swap-checkpoints=<N,M,...>` | — | Synthesizes a multi-swap progression script on the fly (e.g. `45,95,145,220,300,400`) capturing lossless PNGs at each cumulative `VdSwap` checkpoint without writing a custom `.playtest.toml`. |
| `--playtest-capture-gputrace-on-error` | off | Schedules an Xcode `.gputrace` capture automatically on the first visual error. |

---

## Declarative `.playtest.toml` Schema

Top-level metadata:
- `name` (string): Script identifier recorded in `playtest_report.json`.
- `description` (string): Human-readable description.
- `default_max_ms` (uint32): Default playtest wall-clock cap (overridden by `--playtest-max-ms`). When the cap expires mid-script (e.g. a 1-min or 5-min smoke run of a 30-min soak template), the harness stops cleanly with `terminated_by_max_ms_cap = true` and `stop_reason = "max_ms_cap"` rather than reporting a false failure.
- `sample_interval_ms` (uint32, default `4`): Polling cadence for swaps, frametimes, and analog ramps.
- `warmup_ms` (uint32, optional, default `0` = auto): Explicit cold-boot warmup window in milliseconds separating `cold_boot_hitches_gt_100ms` from `steady_state_hitches_gt_100ms` (when `0`, defaults to `min(20% of max_ms, 30,000 ms)`, scaling to `20%` of elapsed duration on shorter runs).

Each `[[steps]]` entry supports:

| Action | Fields | Behavior |
| :--- | :--- | :--- |
| `press` | `button` or `buttons = [...]`, `user_index` (`0..3`), `duration_ms` / `duration_frames`, `release_after_ms` | Presses Xbox 360 button(s) (and synthesizes matching `XamInputGetKeystrokeEx` `VK_PAD_*` events), waits hold duration, releases, and optionally settles for `release_after_ms`. |
| `hold` | `button` or `buttons = [...]`, `user_index`, `duration_ms` / `duration_frames` | Presses and keeps button(s) held across subsequent steps. |
| `release` | Optional `button` / `buttons`, `user_index`, `duration_ms` / `duration_frames` | Releases specified button(s), or clears all buttons + analog axes when omitted. |
| `analog` | `lx`, `ly`, `rx`, `ry` in `[-1.0, 1.0]`, `lt`, `rt` in `[0.0, 1.0]`, `ramp_ms`, `duration_ms`, `hold` | Smoothly ramps and holds virtual sticks/triggers, then returns to neutral unless `hold = true`. |
| `wait` | `duration_ms`, `wait_swaps` | Waits until `wait_swaps` additional `VdSwap`s occur (bounded by `duration_ms` when both are non-zero) while sampling frametimes & RSS. |
| `capture` | `label`, optional `golden_file`, `settle_non_black_swaps`, `settle_min_non_black_ratio`, `forbid_geometry_explosion`, `forbid_flat_occlusion_band`, `max_flat_occlusion_band_ratio`, `[[steps.roi]]` | Reads back lossless RGBA8 frame (pumping up to `settle_non_black_swaps` additional `VdSwap`s if mid-fade below `settle_min_non_black_ratio`, recording `settled_swaps=N`), writes `frames/frame_NNNNNN_<label>.png`, computes visual/UI-layout/occlusion-band/geometry-explosion metrics, evaluates optional `[[steps.roi]]` and matching `.reference.toml` `[[checkpoints.ui_rois]]` assertions, and writes `_diff.png` if `golden_file` is set. |
| `assert_visual` | `expect_not_black`, `expect_changed_from_prev`, `min_non_black_ratio`, `max_tile_seam_score`, `max_magenta_ratio`, `min_golden_ssim`, `golden_file`, `forbid_geometry_explosion`, `max_geometry_explosion_span_ratio`, `forbid_flat_occlusion_band`, `max_flat_occlusion_band_ratio`, `[[steps.roi]]` | Fails the step with a structured `PlaytestIssue` if any global visual predicate, geometry-explosion check, flat occlusion-band check, or `[[steps.roi]]` assertion fails. |
| `assert_perf` | `min_fps`, `max_p99_frame_ms`, `max_hitches_100ms` (post-warmup / steady-state), `max_total_hitches_100ms` (incl. cold boot), `max_audio_underruns`, `max_rss_mib`, `max_rss_slope_mib_per_min` | Fails the step if rolling frametime, post-warmup hitch, audio underrun, peak RSS, or post-warmup steady-state RSS growth slope budgets are exceeded. |
| `swap_disc` | `disc_path`, optional `duration_ms` / `duration_frames` / `wait_swaps` | Resolves `disc_path` (`"{DISC2}"` → `--playtest-disc2`, or a relative sibling filename resolved against `--title`'s parent directory), mounts a read-only replacement `VfsDevice` via `vfs::DetectPackageFormat` (`DiscImageDevice`, `DiscZArchiveDevice`, `StfsContainerDevice`, `XContentContainerDevice`, or read-only `HostPathDevice`), calls `VirtualFileSystem::SwapDisc` on `\Device\Cdrom0`, optionally pumps post-swap frames, and records `disc_swap_gen=N` in the step `detail` (failing cleanly with `assertion_failed` if missing or invalid). |

Supported Xbox 360 buttons: `A`, `B`, `X`, `Y`, `START`, `BACK`, `GUIDE`, `DPAD_UP`, `DPAD_DOWN`, `DPAD_LEFT`, `DPAD_RIGHT`, `LB`, `RB`, `LS`, `RS`.

### Inter-Logo Settle Window, UI Rendering / Positioning ROIs, Occlusion Bands & Geometry Explosion Checks

- **`settle_non_black_swaps` & `settle_min_non_black_ratio` (`capture`):** When `settle_non_black_swaps > 0` and the initial capture falls below `settle_min_non_black_ratio` (defaults to `black_screen_non_black_ratio = 0.005`), the harness pumps up to `N` extra `VdSwap`s (bounded by `--playtest-max-ms`) until a non-black frame arrives, updating `swap_count` and recording `settled_swaps=N` in the step `detail`. Prevents false-positive `[error/black_screen]` and `[error/flicker_spike]` during retail splash fade-outs.
- **`[[steps.roi]]` & `[[checkpoints.ui_rois]]` UI Rendering & Positioning Assertions (`capture`, `assert_visual`, & `.reference.toml`):** Evaluates normalized sub-rectangles (`0.0 <= x0 < x1 <= 1.0`, `0.0 <= y0 < y1 <= 1.0`) with `name` and engine-agnostic UI checks mirrored 1-for-1 with `scripts/inspect_png.py`:
  - **Coverage / detail / luma:** `min_non_black_ratio`, `max_non_black_ratio`, `min_edge_energy`, `max_edge_energy`, `max_dominant_color_ratio`, `min_unique_colors_5bit`, `min_mean_luma`, `max_mean_luma`.
  - **Chroma / fill / occlusion:** `min_r_mean` / `max_r_mean` / `min_g_mean` / `max_g_mean` / `min_b_mean` / `max_b_mean` (`[0..255]`), `min_saturation` / `max_saturation` (`[0..1]`), `dominant_channel` (`"red" | "green" | "blue" | "neutral"`, triggered when strongest channel mean `> max(4.0, second_mean * 1.15)`), `min_channel_dominance_ratio` (`strongest_mean / max(1.0, second_mean)`), `max_flat_occlusion_band_ratio` (`[0..1]`).
  - **Positioning / alignment / clipping:** `min_centroid_x` / `max_centroid_x` / `min_centroid_y` / `max_centroid_y` (evaluates `edge_centroid_norm` when `edge_energy > 0.002`, else `luma_centroid_norm`), `max_border_clip_ratio` (max of `[top, bottom, left, right]` 1px edge fractions of `luma > 0.04` pixels), `max_horizontal_asymmetry` (mean `|L(x,y) - L(w-1-x,y)|` across half width).
  - Any `.reference.toml` checkpoint with `[[checkpoints.ui_rois]]` is evaluated automatically during `PlaytestHarness` captures whose `label` matches `checkpoints[].id` (exact or longest-prefix match).
- **`forbid_flat_occlusion_band` / `max_flat_occlusion_band_ratio` (`flat_occlusion_band`):** Scans horizontal & vertical interior spans for contiguous abrupt step edges (`|L(pos+2) - L(pos-2)| >= 0.075`, bridging up to 3–4px gaps, run `>= 35%` span) bordering a flat/low-detail occlusion band (`>= 12%` deep, `smooth_ratio >= 0.80`, `luma_stddev <= 0.085`, `b_mean < 0.96`), while skipping sparse/monochrome logo canvases (`unique_colors_5bit < 48`) and symmetric pure-black cinematic letterbox/pillarbox bars (`>= 85%` span with mirrored opposite pure-black strip). Emits `kWarning` automatically above `max_flat_occlusion_band_ratio = 0.08`, or hard `kError` when a step sets `forbid_flat_occlusion_band = true` or `max_flat_occlusion_band_ratio`.
- **`forbid_geometry_explosion` (`geometry_explosion_suspect`):** Measures `geometry_explosion_flat_span_ratio` across non-canvas (excluding uniform pure-black `<= 4` and pure-white `>= 252` backgrounds) central active viewport (`[0.15..0.85, 0.15..0.85]`) spans to catch screen-filling flat/Gouraud 3D triangle wedges caused by `cpu-a64 (vupkd3d128) / gpu-ucode (vfetch)` regressions without false-failing stylized cartoon scenes on pure-white canvases (`kWarning` automatically above `max_geometry_explosion_span_ratio`, or hard `kError` when `forbid_geometry_explosion = true`).
- **Frame UI Layout & Chroma Metrics (`frames[].metrics` in `playtest_report.json`):** Every captured frame records `mean_saturation`, `dominant_channel`, `channel_dominance_ratio`, `luma_centroid_norm`, `edge_centroid_norm`, `active_bbox_norm`, `border_clip_ratios`, `horizontal_asymmetry`, `flat_occlusion_band_ratio`, `max_abrupt_edge_run_ratio`, `flat_occlusion_band_orientation`, and `flat_occlusion_band_bounds_norm`.
- **Soak Telemetry (`perf` & `gpu` in `playtest_report.json`):** Every report records `rss_start_mib`, `rss_end_mib`, `peak_rss_mib`, `rss_slope_mib_per_min` (OLS linear slope over steady-state samples after the first 20% warmup), `cold_boot_hitches_gt_100ms` vs. `steady_state_hitches_gt_100ms` (`warmup_cutoff_ms`, `steady_state_p99_ms`, `steady_state_max_ms`), `terminated_by_max_ms_cap` / `steps_skipped_by_cap`, and read-only Metal 4.1 GPU/LRU residency counters (`texture_cache_resident_mib`, `texture_cache_lru_evictions`, `edram_private_resident_mib`, `edram_surface_evictions`, `shader_archive_loaded`, `shader_archive_binary_hits`, `pipeline_hitches_gt_100ms`).

---

## Built-In Stall & Menu-Progression Diagnostics (`playtest_report.json`)

Every `playtest_report.json` includes a zero-runtime-overhead `"diagnostics"` object collected at step boundaries and immediately before guest shutdown so menu/loading stalls can be triaged without re-running under heavy tracing:

| Field | Type | Description |
| :--- | :---: | :--- |
| `compatibility_tier` | string | Automated objective classification aligned with [IMPLEMENTATION_PLAN.md §7.1](../../IMPLEMENTATION_PLAN.md#71-compatibility-tier-rubric--master-phase-ii-sprint-sequence): `"none"`, `"booting"`, `"menus"`, or `"in_game"` (based on 0 faults, 0 unimplemented ordinals, non-black swaps, accepted input steps with visual transitions, stall absence, and 3D GPU shader/draw complexity). |
| `hle_calls_total` | uint64 | Total HLE kernel/XAM ordinal dispatches executed during the run. |
| `unimplemented_ordinals_hit` | uint64 | Cumulative calls to unimplemented kernel/XAM ordinals across the run (`unimplemented_ordinals[]` lists top hits as `{library, ordinal, name, calls}`). |
| `active_thread_count` | uint32 | Number of live/registered guest `XThread`s immediately before harness shutdown. |
| `disc_swap_generation` | uint64 | Final `VirtualFileSystem::disc_swap_generation()` counter observed before shutdown (`0` when no `swap_disc` ran; increments monotonically on each live disc swap). |
| `stalled` / `stall_swap` / `stall_since_ms` | bool / uint64 / float | Flags runs that stopped advancing both `swaps` and `draws` for `>= 3000 ms` prior to shutdown (excluding clean `title_terminated` exits), recording the exact swap count and timestamp where progress ceased. |
| `active_threads` | array | Pre-shutdown guest thread snapshot (`{thread_id, name, state, start_address, last_pc}`) pinpointing where stalled threads were executing or blocked. |
| `swap_timeline` | array | Step-boundary GPU progress checkpoints (`{step_index, step_label, elapsed_ms, swaps, draws, resolves, tier_a, tier_b}`) revealing exact stall boundaries across multi-stage menu progressions. |

---

## Automated Visual Diagnostics & Triage Workflow

1. **Probe Deep Boot (`45 / 95 / 145`), Extended Bink/Menus (`45 / 120 / 240 / 400`), & Menu-to-Gameplay (`45 / 120 / 240 / 320 / 420 / 560`):** Run `xello-cli --stage=playtest` with [deep_boot_progression.playtest.toml](templates/deep_boot_progression.playtest.toml), [extended_bink_and_menu.playtest.toml](templates/extended_bink_and_menu.playtest.toml), [menu_to_gameplay.playtest.toml](templates/menu_to_gameplay.playtest.toml), or `--playtest-swap-checkpoints=45,95,145,240,400`. Short 2-swap probes miss post-load logos, PIRS relaunches, Bink intro movies, and interactive storage/menu transitions.
2. **Inspect Per-Channel RGBA, Black-Floor Pedestal & Gamma/sRGB Fidelity:** Every captured frame in `playtest_report.json` records `r_mean`/`g_mean`/`b_mean`/`a_mean`, `r_max`/`g_max`/`b_max`/`a_max`, and `unique_colors_5bit`. Check both `[warning/dead_color_channel]` (catches `SQ_TEX_3` `[12:1]` swizzle / `RB_COLOR_MASK` / `vupkd3d128` defects) AND dark-scene RGB minima/midtone luminance (catches lifted PWL `RGB(3,3,3)` pedestals `SHOT-01` or linear-in-sRGB ~3× crushed logos `SHOT-02`!).
3. **Visually Inspect Captured PNGs Directly:** Always view `<playtest-out>/frames/frame_NNNNNN_swap_*.png` directly (e.g. via `read_file` or macOS Preview) alongside numeric metrics—never trust `non_black_ratio` alone without visual confirmation.
4. **Verify Offline Clean-Room Hardware Micro-ROMs First (`--verify-golden`):** Before debugging retail visual regressions, run `xello-cli --headless --verify-golden` (`10/10` BSD-3-Clause hardware fixtures in [tests/hw_fixtures/README.md](../hw_fixtures/README.md), `< 30 ms` on Release, or `--gpu=metal4` for live Metal 4.1 parity) to rule out VMX128, LL/SC, eDRAM, UCODE, tessellation, cube-array, kernel SEH, or XMA2 regressions instantly.
5. **Bisect `auto` vs. `tier_a` in One Command (`--playtest-ab-tier-a`):** Whenever a frame exhibits white flashes, 2×-wide tile stretching, or missing geometry, run `--playtest-ab-tier-a --playtest-max-ms=10000`:
   - **`auto` broken, `tier_a` clean** → bug is isolated to Tier-B ROV (`edram_rov_om.metal`), 32/64-bpp tile stride, or cross-tier `pending_clears` / PWL sync (`edram_manager.mm`).
   - **Both `auto` and `tier_a` broken identically** → bug is upstream in PPC/VMX128 CPU math, UCODE→MSL translation, `SQ_TEX` bitfields, or `PA_CL_VTE_CNTL` viewport state.
6. **Regression Diffing:** Compare baseline vs. candidate reports with `./scripts/diff_playtest.py <base_report.json> <cand_report.json> --markdown --fail-on-regression`.
