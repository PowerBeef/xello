<!-- Copyright (c) 2026 Xello Contributors -->
<!-- SPDX-License-Identifier: BSD-3-Clause -->

# Real Xbox 360 Hardware Graphics Reference Manifests (`tests/playtest/reference_specs/`)

This directory holds clean-room, BSD-3-Clause **real Xbox 360 hardware graphics reference manifests** (`<TITLE_ID>.reference.toml`) consumed by Xello's deterministic playtest harness (`xello-cli --stage=playtest --playtest-ref-spec=...`).

Each manifest captures verified **original retail Xbox 360 hardware** ground truth — native framebuffer resolution, anti-aliasing mode, frame-rate & v-sync behavior, ATI Xenos 10 MiB eDRAM / `7e3` HDR / `20e4` depth / `memexport` characteristics, calibrated perceptual comparison thresholds, verified hardware reference sources, and concrete visual checkpoints — so Xello's Metal 4.1 renderer can be continuously audited against authentic 2005–2015 Xbox 360 output.

---

## Clean-Room Architecture & Hygiene Contract

| Layer | Location | Git Status | Contents |
| :--- | :--- | :--- | :--- |
| **Reference Manifests** | `tests/playtest/reference_specs/<TITLE_ID>.reference.toml` | **Committed** (BSD-3-Clause) | Declarative TOML metadata, verified real-hardware specs, perceptual thresholds, canonical external URLs, and checkpoint checklists. |
| **Local Reference Keyframes** | `.local-baselines/playtest/<TITLE_ID>/reference/<checkpoint_id>.png` | **Strictly `.gitignore`d** | Locally extracted real Xbox 360 hardware reference PNGs used for SSIM / color-histogram / visual diff comparison. **NEVER commit or bundle.** |
| **Live Playtest Captures & Reports** | `.local-baselines/playtest/<TITLE_ID>/` | **Strictly `.gitignore`d** | Xello captured `frames/*.png`, `_diff.png` heatmaps, `playtest_report.json`, and optional `.gputrace` files written by `xello-cli --stage=playtest`. |
| **User Title Corpus** | `games/` & `SystemUpdate/` | **Strictly `.gitignore`d & READ-ONLY** | Local retail disc/package files. Never modify, delete, commit, hardcode paths to, or bundle. |

> **Real-Hardware Ground-Truth Rule:** Every manifest MUST reference **original retail Xbox 360 hardware** only. Strictly exclude PC ports, Xbox One / Series X|S / PS4 / Switch remasters (e.g., *Halo: The Master Chief Collection*, *Resident Evil 5 Remastered*, *Revelations 2* 8th-gen), PS3 ports (which frequently differ in resolution and AA, such as *Midnight Club: LA* 960x720 QAA), and Xenia / emulator footage. Never fabricate URLs or commit ephemeral search-engine redirect tokens.

---

## Curated Retail Reference Catalog (10 Active Titles)

All 10 manifests enforce Sprint #9–#11 perceptual parity (`min_structural_ssim >= 0.72`, `max_color_hist_distance <= 0.22`, `max_tile_seam_score <= 1.25`) and carry engine- and title-agnostic `[[checkpoints.ui_rois]]` assertions covering title framing, HUD layout/chroma/clipping, and flat-occlusion-band integrity:

| TitleID | Title | Engine | Native Res | AA Mode | Target FPS | Primary Xenos / Metal 4.1 Stress | Manifest |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `4D530919` | *Halo 4* | Blam! | `1280x720` | FXAA | `30` (locked) | Dual-HDR `7e3` bloom, depth-as-color eDRAM aliasing (Tier-B ROV), `memexport` skinning/particles, 6-thread LL/SC, Disc 1+2 | [4D530919.reference.toml](4D530919.reference.toml) |
| `4D530910` | *Forza Motorsport 4* | ForzaTech | `1280x720` | `2x` / `4x` MSAA | `60` (locked) | Dynamic `2x/4x` MSAA, `7e3` IBL HDR, GPU-to-CPU thumbnail/reflection readbacks, `memexport`, decoupled 30 Hz mirrors, Disc 1+2 | [4D530910.reference.toml](4D530910.reference.toml) |
| `394F07D4` | *Diablo III: Reaper of Souls – UEE* | Blizzard | `1120x584` | Hardware MSAA | `60` (50–60) | Sub-HD `1120x584` -> 720p scaling, dense `kPointList` particles & `kRectangleList` UI (Metal 4 Mesh shaders), `account.dat` saves, multi-voice XMA2 | [394F07D4.reference.toml](394F07D4.reference.toml) |
| `434307D4` | *Resident Evil 5* | MT Framework 1.4 | `1280x720` | Dynamic `4x/2x/0x` MSAA | `30` (adaptive v-sync) | `7e3` HDR bloom/DoF/eye-adaptation, Kijuju LUT color grading, depth-as-color SSAO, `kRectangleList` post-process quads | [434307D4.reference.toml](434307D4.reference.toml) |
| `43430840` | *Resident Evil: Revelations 2* | MT Framework 2.x | `1280x720` | FXAA | `30` (double-buffered) | PIRS STFS relaunch (`5841144C`), deferred MRT G-buffer, `20e4` reversed-Z depth resolves, volumetric flashlight/fog `kRectangleList` lighting | [43430840.reference.toml](43430840.reference.toml) |
| `4D53082D` | *Gears of War 2* | Unreal Engine 3 | `1280x720` | `2x` MSAA | `30` (adaptive v-sync) | `2x` MSAA Predicated Tiling, `7e3` sun-shaft/explosion bloom, `20e4` reversed-Z depth, `kRectangleList` deferred passes, `memexport` particles | [4D53082D.reference.toml](4D53082D.reference.toml) |
| `545407F8` | *Midnight Club: Los Angeles* | RAGE | `1280x720` | `2x` MSAA | `30` (adaptive v-sync) | Open-world streaming, `7e3` neon/sun bloom, depth-as-color Tier-B ROV, dynamic car paint cube-maps, `memexport` decals | [545407F8.reference.toml](545407F8.reference.toml) |
| `4D5307F1` | *Fable II (Rev 2)* | Lionhead | `1120x720` | `2x` MSAA + motion blur | `30` (v-sync cap) | Sub-HD `1120x720` soft storybook bloom & motion blur, `7e3` HDR, depth-as-color ROV, Bink 1.9 (`PS=40d5408bf2f2a312`), multi-voice XMA2 | [4D5307F1.reference.toml](4D5307F1.reference.toml) |
| `4D53085F` | *Viva Piñata: Trouble in Paradise* | Rare Engine | `1280x720` | `2x` MSAA | `30` (locked) | ATI Xenos hardware tessellation & displacement terrain/ponds, multi-shell alpha-test paper fur, `7e3` HDR, Bink 1.9, `XUsbcam*` | [4D53085F.reference.toml](4D53085F.reference.toml) |
| `584109C0` | *Fez* | XNA / `.NET CF CLR` | `1280x720` | None (nearest trixel) | `60` (v-sync) | XBLA STFS managed `.NET CF CLR` JIT SMC (64 KiB thread stacks), orthographic 3D 16x16x16 trixel rotation, `7e3` twilight glow, XMA2 synth | [584109C0.reference.toml](584109C0.reference.toml) |

---

## Manifest Schema (`<TITLE_ID>.reference.toml`)

Parsed natively by `xello::runtime::LoadReferenceSpecFromFile()` (`include/xello/runtime/playtest_harness.h`):

- **`[title]`**: `title_id` (8-hex string), `name`, `engine`, `publisher`, `release_year`.
- **`[hardware_spec]`**: `native_width`, `native_height`, `aa_mode`, `target_fps`, `vsync_behavior`, `hdr_edram_notes`.
- **`[perceptual_thresholds]`**: Tolerances calibrated for comparing uncompressed Xello RGBA8 captures against compressed real-hardware HDMI/YouTube/web reference keyframes:
  - `min_structural_ssim`: Downsampled luma structural SSIM floor (`>= 0.72`, `0.72–0.75`; resilient to H.264/VP9 macroblocking, sensitive to missing geometry/HUD/UI corruption).
  - `max_color_hist_distance`: Bhattacharyya color-histogram distance ceiling (`<= 0.22`; catches gamma/PWL/`7e3`/channel-swap/bloom errors without false positives from capture-card variance).
  - `max_tile_seam_score`: Xenos `80x16` eDRAM & `32x32` texture tile-boundary seam ratio ceiling (`<= 1.25`, `1.20–1.25`).
  - `max_fps_drop_pct`: Maximum tolerated drop below `hardware_spec.target_fps` (`low_fps_threshold = target_fps * (1 - max_fps_drop_pct / 100)`).
  - `allow_dynamic_sky_particles`: Marks whether dynamic skyboxes/weather/particles are expected to vary frame-to-frame (`true`).
- **`[[sources]]`**: Verified real Xbox 360 capture & technical analysis entries (`kind = "hardware_longplay" | "technical_analysis"`, `url`, `channel_or_site`, `verified_hardware = "Xbox 360"`, `notes`).
- **`[[checkpoints]]`**: 4–5 playtest checkpoints matching playtest script `capture` labels (`title_screen`, `main_menu`, `opening_scene`, `early_gameplay`, `heavy_lighting_stress`), each defining:
  - `id`: Matches the `label` in `.playtest.toml` `[[steps]]` (`action = "capture"`, exact or longest-prefix match).
  - `expected_menu_inputs`: Xbox 360 controller sequence to reach the checkpoint.
  - `local_reference_png`: Relative path under `.local-baselines/playtest/<TITLE_ID>/reference/<id>.png`.
  - `visual_expectations`: Concrete real-hardware rendering invariants (palette/LUT, HUD anchors, lighting/bloom, shadows, reflections, fonts/logos).
  - `known_emulation_glitches_to_watch`: Specific visual/audio failure modes known for that engine & title.
  - **`[[checkpoints.ui_rois]]`** *(optional)*: Title- and engine-agnostic UI rendering, chroma/fill, and layout/positioning assertions evaluated automatically by `PlaytestHarness` whenever a capture label matches `checkpoints[].id` (exact or prefix match). Shares the exact schema of `.playtest.toml` `[[steps.roi]]`:
    - Geometry: `name`, `x0`, `y0`, `x1`, `y1` (`0.0 <= x0 < x1 <= 1.0`, `0.0 <= y0 < y1 <= 1.0`).
    - Coverage / detail / luma: `min_non_black_ratio`, `max_non_black_ratio`, `min_edge_energy`, `max_edge_energy`, `max_dominant_color_ratio`, `min_unique_colors_5bit`, `min_mean_luma`, `max_mean_luma`.
    - Chroma / fill / occlusion: `min_r_mean`, `max_r_mean`, `min_g_mean`, `max_g_mean`, `min_b_mean`, `max_b_mean` (`[0, 255]`), `min_saturation`, `max_saturation` (`[0, 1]`), `dominant_channel` (`"red" | "green" | "blue" | "neutral"`), `min_channel_dominance_ratio` (`>= 0`), `max_flat_occlusion_band_ratio` (`[0, 1]`).
    - Positioning / alignment / clipping: `min_centroid_x`, `max_centroid_x`, `min_centroid_y`, `max_centroid_y` (evaluates `edge_centroid_norm` when `edge_energy > 0.002`, else `luma_centroid_norm`), `max_border_clip_ratio` (ceiling across all 4 1px edges), `max_horizontal_asymmetry` (`[0, 1]`).

---

## Repeatable Expansion Playbook (Adding a New Game)

Follow this exact 5-step workflow whenever a new retail Xbox 360 title is added to your local read-only `games/` directory:

### Step 1 — Probe TitleID, Package Format & Engine Traits (Read-Only)
Inspect the new title without mutating `games/`:

```bash
./build/macos-arm64-debug/bin/xello-cli \
  --stage=vfs-xex \
  --title="/path/to/new_title.iso"
```

Record the printed `title_id` (8 uppercase hex digits, e.g., `4D530919`), `media_id`, disc count, and package format. Check whether `profiles/<TITLE_ID>.toml` already exists; if the title needs specific eDRAM, readback, or multi-disc settings, align the profile metadata first.

### Step 2 — Curate Verified Real Xbox 360 Hardware Sources
Gather **original Xbox 360 hardware** ground truth only:
1. **Technical Analysis:** Locate Digital Foundry (Eurogamer / `digitalfoundry.net`), Beyond3D rendering resolution threads, or equivalent hardware pixel-count/frame-time analyses documenting exact native `width x height`, AA mode, target FPS, v-sync/tearing behavior, and Xenos eDRAM / HDR / `memexport` quirks.
2. **Real-Hardware Video & Stills:** Locate unedited Xbox 360 HDMI longplays/walkthroughs (e.g., World of Longplays `longplays.org`, Speedrun.com filtered strictly to `Platform = Xbox 360`, MobyGames Xbox 360 galleries, TrueAchievements Xbox 360 walkthroughs).
3. **Strict Exclusion Check:** Reject any source captured from PC ports, Xbox One / Series X|S / PS4 / Switch remasters, PS3 builds, or Xenia / emulator videos. Record only verified canonical URLs actually observed during curation.

### Step 3 — Author & Validate `tests/playtest/reference_specs/<TITLE_ID>.reference.toml`
Create `tests/playtest/reference_specs/<TITLE_ID>.reference.toml` with an `SPDX-License-Identifier: BSD-3-Clause` header, following the exact schema above (using canonical checkpoint IDs `title_screen`, `main_menu`, `opening_scene`, `early_gameplay`, and `heavy_lighting_stress` so standard templates auto-bind).

Validate TOML syntax across all manifests:

```bash
python3 -c '
import glob, tomllib
for p in sorted(glob.glob("tests/playtest/reference_specs/*.reference.toml")):
    with open(p, "rb") as f:
        data = tomllib.load(f)
    assert "title" in data and "hardware_spec" in data and "perceptual_thresholds" in data
    assert len(data.get("sources", [])) >= 2 and len(data.get("checkpoints", [])) >= 4
    print("OK:", p, data["title"]["title_id"], data["title"]["name"])
'
```

### Step 4 — Extract Local Real-Hardware Reference Keyframes (Never Committed)
Create the `.gitignore`d local reference folder and extract clean 16:9 PNG frames corresponding to each `checkpoints[].id` from your locally captured/downloaded real Xbox 360 hardware video (e.g., via `ffmpeg`):

```bash
mkdir -p .local-baselines/playtest/<TITLE_ID>/reference

# Example: extract a single real-hardware keyframe at timestamp HH:MM:SS
ffmpeg -ss 00:00:42 -i /tmp/xbox360_capture.mp4 -frames:v 1 \
  .local-baselines/playtest/<TITLE_ID>/reference/title_screen.png
```

Verify every extracted PNG matches the checkpoint scene (`title_screen.png`, `main_menu.png`, `opening_scene.png`, `early_gameplay.png`, `heavy_lighting_stress.png`) and confirm `git status` shows **zero** untracked images inside the repository.

### Step 5 — Run `xello-cli --stage=playtest` & Side-by-Side Vision Review
Execute Xello's playtest harness against the new reference spec (auto-applying perceptual thresholds, FPS floor, resolution check, and checkpoint reference PNG matching):

```bash
./build/macos-arm64-debug/bin/xello-cli \
  --stage=playtest \
  --title="/path/to/new_title.iso" \
  --playtest-script=tests/playtest/templates/title_boot_and_press_start.playtest.toml \
  --playtest-ref-spec=tests/playtest/reference_specs/<TITLE_ID>.reference.toml \
  --playtest-out=.local-baselines/playtest/<TITLE_ID> \
  --playtest-capture-gputrace-on-error
```

Then close the feedback loop:
1. Inspect `.local-baselines/playtest/<TITLE_ID>/playtest_report.json` for `ref_structural_ssim`, `ref_color_hist_distance`, `tile_seam_score`, `avg_fps`, and structured `issues[]`.
2. Open captured `frames/frame_NNNNNN_<label>.png` side-by-side with `.local-baselines/playtest/<TITLE_ID>/reference/<label>.png` (and generated `_diff.png` heatmaps) in macOS Preview or AI vision review, auditing every item in `visual_expectations` and `known_emulation_glitches_to_watch`.
3. When investigating suspected Xenos eDRAM / blending / depth-aliasing bugs, cross-check Tier-A TBDR vs. Tier-B Bit-Exact ROV via `FrameQualityAnalyzer::CompareTierFrames()` (or `--playtest-capture-gputrace-on-error` -> Xcode Metal Debugger) before applying targeted fixes.
