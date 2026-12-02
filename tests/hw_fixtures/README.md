<!-- Copyright (c) 2026 Xello Contributors -->
<!-- SPDX-License-Identifier: BSD-3-Clause -->

# Xello Clean-Room Hardware Micro-Test ROMs & Golden Manifests (`tests/hw_fixtures/`)

100% clean-room (**BSD-3-Clause**) hardware-derived micro-test ROM descriptors and deterministic IEEE CRC-32 golden manifests for **Xello** (`com.xello.emulator`).

## Clean-Room & Licensing Provenance

- **License:** `BSD-3-Clause` ([`LICENSE`](../../LICENSE)).
- **Zero Proprietary Content:** Contains **zero** retail game code/assets, **zero** Microsoft XDK headers/libraries, and **zero** Xbox 360 firmware, hypervisor, NAND, or key material.
- **Strict Copyleft Firewall:** Contains **zero** code or fixtures copied from GPL/LGPL/MPL/AGPL projects (including `libxenon`, QEMU, Dolphin, RPCS3, or Cemu). All PPC64/VMX128 instruction words, Xenos R500 96-bit microcode slots, PM4 command packets, and 31-bit XMA2 frames are authored from first-principles hardware architectural specifications.

## Canonical 7-Suite Golden Matrix

| # | Suite ID | Manifest | Subsystems Exercised | Hardware Ground-Truth Invariants Verified |
| :-: | :--- | :--- | :--- | :--- |
| **1** | `hw_vmx128_d3d_pack` | [hw_vmx128_d3d_pack.golden.toml](hw_vmx128_d3d_pack.golden.toml) | `memory`, `cpu-ppc`, `cpu-hir`, `cpu-a64` (`MAP_JIT`) | Real big-endian Xenon PPC64 + VMX128 ROM at `0x82000000` writing 64 words to `0x82100000`: `vpkd3d128` (`3.0f` bias, `±65504` FP16 saturation + NaN→0, `w3`/`w2..3` shift, clear vs merge+rotate), `vupkd3d128` (`[20:18]` `d3d_type`, **`1.0f` (`0x3F800000`) unsigned** `D3DCOLOR`/`NORMPACKED32.W`/`UINT_2_10_10_10`/`USHORT2/4` vs **`3.0f` (`0x40400000`) signed** `NORMSHORT2/4`/`NORMPACKED32.XYZ`, `FLOAT16_2`/`FLOAT16_4`, BE `(hi16, lo16)` halfwords), `vpermwi128` (`raw[8:6]+raw[20:16]`), and `MSR[SF]=0` 32-bit `CR0`, `XER.OV`, and `XER.CA` (`addi +1; addic -1; subfe.`). |
| **2** | `hw_ppc_llsc_mem` | [hw_ppc_llsc_mem.golden.toml](hw_ppc_llsc_mem.golden.toml) | `memory`, `cpu-ppc`, `cpu-a64` (multi-threaded) | 4-thread contended `lwarx`/`stwcx.` & `ldarx`/`stdcx.`, cross-offset 128 B reservation granule semantics (`lwarx(X)` + `FEAT_LSE` / atomic RMW on `X` invalidating `stwcx.(X+4)` and `stdcx.(X+8)`), `0xA0000000`/`0xC0000000` physical mirrors, `+0x1000` `0xE0000000` offset, 128 B `dcbz`/`dcbz128` zeroing, and 4 KiB multi-consumer dirty-page tracking. |
| **3** | `hw_xenos_edram_alias` | [hw_xenos_edram_alias.golden.toml](hw_xenos_edram_alias.golden.toml) | `gpu-common`, `gpu-metal4` | 10 MiB `80×16` eDRAM tile wrap & sample addressing, exhaustive 1,024-code `7e3` (`FP10`) round-trip & HDR pack, `20e4` (`D24FS8`) subnormal/normal round-trip + depth column `0..39 ↔ 40..79` swap, 32-bpp `AS_16_16_16_16` (`10`/`12`) vs 64-bpp (`5`/`7`/`15`) tile pitch, 10-bit 4-segment PWL gamma LUT, PM4 `RB_MODECONTROL`/`RB_SURFACE_INFO`/`RB_COLOR_INFO`/`RB_COPY_CONTROL` execution, Two-Tier TBDR→ROV escalation, and optional live Metal 4.1 ROV GPU parity (`--gpu=metal4`). |
| **4** | `hw_xenos_msaa_centroid` | [hw_xenos_msaa_centroid.golden.toml](hw_xenos_msaa_centroid.golden.toml) | `gpu-common`, `gpu-ucode`, `gpu-metal4` | Xenos 1×/2×/4× MSAA 1/16th-pixel sample coordinates (including rotated 2× `(12/16, 4/16)`, `(4/16, 12/16)`), `80×16` → `80×8` (2×) / `40×8` (4×) eDRAM tile dimensions & sample byte offsets, `SQ_INTERPOLATOR_CNTL` + `SQ_CONTEXT_MISC` `[[flat]]` / `[[centroid_perspective]]` MSL 4.1 emission, and 7e3 MSAA resolve sample filters + `exp_bias`. |
| **5** | `hw_xenos_alu_cube_kill` | [hw_xenos_alu_cube_kill.golden.toml](hw_xenos_alu_cube_kill.golden.toml) | `gpu-ucode` (`UcodeDecoder` → `UcodeAnalyzer` → `Msl4Emitter`) | Additive `EncodeAluSwizzle` (`(lane_i - i) & 3`), CF `w1[11]` `AddressingMode` (`0 = kAbsolute, 1 = kRelative`), scalar-constant `addsc0`/`subsc0`/`mulsc1` (`const.w` / `temp.x`), 6-face `xenos_cube` ↔ `xenos_cube_face_uv_to_dir` exact round-trip, and zero-write-mask `kill_*` suppressing `XelloPsMemExportQueue` commits across `eM0..eM3` in both Tier-A and Tier-B ROV modes. |
| **6** | `hw_xenos_memexport_tess` | [hw_xenos_memexport_tess.golden.toml](hw_xenos_memexport_tess.golden.toml) | `gpu-common`, `gpu-ucode` | `0x4B000000` constant-bias `eA` element index + `const0100` stream descriptor decode, rasterization-disabled `vertex void xenos_vs_memexport_main` (`AGX G18G`), compute/domain/mesh callable VS modes, `kQuadList` & `kRectangleList` (`v3 = v1 + v2 - v0`) index expansion, non-restart `0xFFFF` vertex `65535` promotion vs restart `0xFFFFFFFF`, and `kQuadPatch` PM4 dispatch. |
| **7** | `hw_xma2_loop_straddle` | [hw_xma2_loop_straddle.golden.toml](hw_xma2_loop_straddle.golden.toml) | `apu` (`XmaDecoder` / `XmaContext`), `memory` | Clean-room synthesized 31-bit XMA2 frames straddling `input_buffer_0 → input_buffer_1` across 2,048-byte packets with `loop_count = 255` (infinite) and `loop_count = 2` (finite) + 128-sample `loop_subframe_start` / `loop_subframe_end` seam trimming and deterministic guest PCM output ring CRC-32. |

## CLI Usage

Run all **7/7** suites headlessly (exits `0` iff every per-case check and whole-buffer IEEE CRC-32 golden matches):

```bash
# Default table report across all 7 suites (auto-discovers tests/hw_fixtures/)
./build/macos-arm64-debug/bin/xello-cli --headless --verify-golden

# Machine-readable JSON report or single-suite filter
./build/macos-arm64-debug/bin/xello-cli --headless --verify-golden --json
./build/macos-arm64-debug/bin/xello-cli --headless --verify-golden --suite hw_vmx128_d3d_pack

# Optional live Apple Silicon Metal 4.1 ROV hardware parity check on Suite 3
./build/macos-arm64-debug/bin/xello-cli --headless --verify-golden --gpu=metal4
```

## C++ API & CI Enforcement

- Public verifier API: [`playtest_harness.h`](../../include/xello/runtime/playtest_harness.h) (`xello::runtime::HwGoldenVerifier`)
- Implementation: [`playtest_harness.cc`](../../src/runtime/playtest_harness.cc)
- CLI runner: [`playtest_runner.cc`](../../src/cli/playtest_runner.cc) (`RunVerifyGoldenStage`)
- Offline CI Catch2 suite (`[hw_golden][sprint5]`): [`playtest_harness_test.cc`](../../tests/unit/runtime/playtest_harness_test.cc)
