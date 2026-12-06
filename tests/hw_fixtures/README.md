<!-- Copyright (c) 2026 Xello Contributors -->
<!-- SPDX-License-Identifier: BSD-3-Clause -->

# Xello Clean-Room Hardware Micro-Test ROMs & Golden Manifests (`tests/hw_fixtures/`)

100% clean-room (**BSD-3-Clause**) hardware-derived micro-test ROM descriptors and deterministic IEEE CRC-32 golden manifests for **Xello** (`com.xello.emulator`).

## Clean-Room & Licensing Provenance

- **License:** `BSD-3-Clause` ([`LICENSE`](../../LICENSE)).
- **Zero Proprietary Content:** Contains **zero** retail game code/assets, **zero** Microsoft XDK headers/libraries, and **zero** Xbox 360 firmware, hypervisor, NAND, or key material.
- **Strict Copyleft Firewall:** Contains **zero** code or fixtures copied from GPL/LGPL/MPL/AGPL projects (including `libxenon`, QEMU, Dolphin, RPCS3, or Cemu). All PPC64/VMX128 instruction words, Xenos R500 96-bit microcode slots, PM4 command packets, synthetic XEX2/DLL headers, and 31-bit XMA2 frames are authored from first-principles hardware architectural specifications.

## Canonical 10-Suite Golden Matrix

| # | Suite ID | Manifest | Subsystems Exercised | Hardware Ground-Truth Invariants Verified |
| :-: | :--- | :--- | :--- | :--- |
| **1** | `hw_vmx128_d3d_pack` | [hw_vmx128_d3d_pack.golden.toml](hw_vmx128_d3d_pack.golden.toml) | `memory`, `cpu-ppc`, `cpu-hir`, `cpu-a64` (`MAP_JIT` + `.xlaot`) | Real big-endian Xenon PPC64 + VMX128 ROM at `0x82000000` writing 64 words to `0x82100000` under **both Tier-1 `MAP_JIT` and Tier-2 `.xlaot` AOT**: `vpkd3d128` (`3.0f` bias, `±65504` FP16 saturation + NaN→0, `w3`/`w2..3` shift, clear vs merge+rotate), `vupkd3d128` (`[20:18]` `d3d_type`, **`1.0f` (`0x3F800000`) unsigned** vs **`3.0f` (`0x40400000`) signed**, BE `(hi16, lo16)` halfwords), `vpermwi128` (`raw[8:6]+raw[20:16]`), and `MSR[SF]=0` 32-bit `CR0`, `XER.OV`, and `XER.CA` (`addi +1; addic -1; subfe.`). |
| **2** | `hw_ppc_llsc_mem` | [hw_ppc_llsc_mem.golden.toml](hw_ppc_llsc_mem.golden.toml) | `memory`, `cpu-ppc`, `cpu-a64` (multi-threaded, `MAP_JIT` + `.xlaot`) | 4-thread contended `lwarx`/`stwcx.` & `ldarx`/`stdcx.` under **both Tier-1 `MAP_JIT` and Tier-2 `.xlaot` AOT**, cross-offset 128 B reservation granule semantics (`lwarx(X)` + `FEAT_LSE` / atomic RMW on `X` invalidating `stwcx.(X+4)` and `stdcx.(X+8)`), `0xA0000000`/`0xC0000000` physical mirrors, `+0x1000` `0xE0000000` offset, 128 B `dcbz`/`dcbz128` zeroing, and 4 KiB multi-consumer dirty-page tracking. |
| **3** | `hw_xenos_edram_alias` | [hw_xenos_edram_alias.golden.toml](hw_xenos_edram_alias.golden.toml) | `gpu-common`, `gpu-metal4` | 10 MiB `80×16` eDRAM tile wrap & sample addressing, exhaustive 1,024-code `7e3` (`FP10`) round-trip & HDR pack, `20e4` (`D24FS8`) subnormal/normal round-trip + depth column `0..39 ↔ 40..79` swap, 32-bpp `AS_16_16_16_16` (`10`/`12`) vs 64-bpp (`5`/`7`/`15`) tile pitch, 10-bit 4-segment PWL gamma LUT, PM4 `RB_MODECONTROL`/`RB_SURFACE_INFO`/`RB_COLOR_INFO`/`RB_COPY_CONTROL` execution, Two-Tier TBDR→ROV escalation, and live Metal 4.1 ROV GPU parity (`--gpu=metal4`). |
| **4** | `hw_xenos_msaa_centroid` | [hw_xenos_msaa_centroid.golden.toml](hw_xenos_msaa_centroid.golden.toml) | `gpu-common`, `gpu-ucode`, `gpu-metal4` | Xenos 1×/2×/4× MSAA 1/16th-pixel sample coordinates (including rotated 2× `(12/16, 4/16)`, `(4/16, 12/16)`), `80×16` → `80×8` (2×) / `40×8` (4×) eDRAM tile dimensions & sample byte offsets, `SQ_INTERPOLATOR_CNTL` + `SQ_CONTEXT_MISC` `[[flat]]` / `[[centroid_perspective]]` MSL 4.1 emission, 7e3 MSAA resolve sample filters + `exp_bias`, and live Metal 4.1 MSAA PM4 parity (`--gpu=metal4`). |
| **5** | `hw_xenos_alu_cube_kill` | [hw_xenos_alu_cube_kill.golden.toml](hw_xenos_alu_cube_kill.golden.toml) | `gpu-ucode` (`UcodeDecoder` → `UcodeAnalyzer` → `Msl4Emitter`), `gpu-metal4` | Additive `EncodeAluSwizzle` (`(lane_i - i) & 3`), CF `w1[11]` `AddressingMode` (`0 = kAbsolute, 1 = kRelative`), scalar-constant `addsc0`/`subsc0`/`mulsc1` (`const.w` / `temp.x`), 6-face `xenos_cube` ↔ `xenos_cube_face_uv_to_dir` exact round-trip, zero-write-mask `kill_*` suppressing `XelloPsMemExportQueue` commits across `eM0..eM3` in both Tier-A and Tier-B ROV modes, and live Metal 4.1 PM4 parity (`--gpu=metal4`). |
| **6** | `hw_xenos_memexport_tess` | [hw_xenos_memexport_tess.golden.toml](hw_xenos_memexport_tess.golden.toml) | `gpu-common`, `gpu-ucode`, `gpu-metal4` | `0x4B000000` constant-bias `eA` element index + `const0100` stream descriptor decode, rasterization-disabled `vertex void xenos_vs_memexport_main` (`AGX G18G`), compute/domain/mesh callable VS modes, `kQuadList` & `kRectangleList` (`v3 = v1 + v2 - v0`) index expansion, non-restart `0xFFFF` vertex `65535` promotion vs restart `0xFFFFFFFF`, `kQuadPatch` PM4 dispatch, and live Metal 4.1 PM4 parity (`--gpu=metal4`). |
| **7** | `hw_xma2_loop_straddle` | [hw_xma2_loop_straddle.golden.toml](hw_xma2_loop_straddle.golden.toml) | `apu` (`XmaDecoder` / `XmaContext`), `memory` | Clean-room synthesized 31-bit XMA2 frames straddling `input_buffer_0 → input_buffer_1` across 2,048-byte packets with `loop_count = 255` (infinite) and `loop_count = 2` (finite) + 128-sample `loop_subframe_start` / `loop_subframe_end` seam trimming and deterministic guest PCM output ring CRC-32. |
| **8** | `hw_xenos_tess_patches` | [hw_xenos_tess_patches.golden.toml](hw_xenos_tess_patches.golden.toml) | `gpu-common`, `gpu-ucode`, `gpu-metal4` (Tess + Mesh) | `DISCRETE`, `CONTINUOUS`, and `ADAPTIVE` tessellation across `kTrianglePatch`, `kQuadPatch`, and `kLinePatch` (`VGT_HOS_CNTL`, `VGT_HOS_MAX_TESS_LEVEL`, `VGT_HOS_MIN_TESS_LEVEL`, `VGT_HOS_REUSE_DEPTH`), factor clamping/NaN guards, C0 symmetry & barycentric/UV domain-coordinate invariance, pure `MTL4MeshRenderPipelineDescriptor` MSL 4.1 emission (zero deprecated `drawPatches`), and live Metal 4.1 PM4 triangle/quad/line patch mesh draws & resolved pixel CRC-32 (`--gpu=metal4`). |
| **9** | `hw_xenos_cube_array_resolve` | [hw_xenos_cube_array_resolve.golden.toml](hw_xenos_cube_array_resolve.golden.toml) | `gpu-common`, `gpu-ucode`, `gpu-metal4` (Cube/Arr/LOD) | Dynamic 6-face cubemap (`+X/-X/+Y/-Y/+Z/-Z`, `Dimension::kCube`, `xenos_cube` ↔ `xenos_cube_face_uv_to_dir`, packed mip tail & 2D tiling bijectivity), 2D texture-array slice resolves (`RB_COPY_DEST_BASE` + `copy_dest_array`/`copy_dest_slice` + `SQ_TEX` `stacked()`/`depth_stack()`), `SQ_TEX_4` mip `minLOD`/`lodMaxClamp` (`[5:2]`/`[9:6]`) & 10-bit S5.5 `lod_bias` (`[21:12]`), and live Metal 4.1 PM4 6-face cube + 4-slice array resolve, `MTLTextureType2DArray`, and mip-clamped sampling CRC-32 (`--gpu=metal4`). |
| **10** | `hw_krnl_dll_tls_seh` | [hw_krnl_dll_tls_seh.golden.toml](hw_krnl_dll_tls_seh.golden.toml) | `kernel`, `memory`, `cpu-ppc`, `cpu-a64` (`MAP_JIT` + `.xlaot`) | Clean-room multi-module synthetic XEX2/DLL loading (`default.xex` + `math_helper.xex` + `tls_stripped.xex` via `XexLoadImage`/`XexLoadImageFromMemory`/`XexGetProcedureAddress`/`XexUnloadImage`), authentic per-module `KPCR+0x00` & negative-offset TLS (`tls_static_addr_ - 4 * slot`, read-only `_tls_index` preservation, stripped PE `DataDirectory[9]`, 2-thread isolation), nested cross-module `.pdata` SEH `RtlUnwind` restoring callee-saved `r30`/`r31` & SP across **both Tier-1 `MAP_JIT` and Tier-2 `.xlaot` AOT** with 100% bit-exact CRC-32 parity and `ActiveHandleCount() == 0`. |

## CLI Usage

Run all **10/10** suites headlessly (exits `0` iff every per-case check, whole-buffer IEEE CRC-32 golden, `3/3` Tier-2 `.xlaot` AOT parity, and optional `6/6` Live Metal 4.1 PM4 parity match):

```bash
# Default table report across all 10 suites (auto-discovers tests/hw_fixtures/)
./build/macos-arm64-debug/bin/xello-cli --headless --verify-golden

# Machine-readable JSON report or single-suite filter
./build/macos-arm64-debug/bin/xello-cli --headless --verify-golden --json
./build/macos-arm64-debug/bin/xello-cli --headless --verify-golden --suite hw_krnl_dll_tls_seh

# Live Apple Silicon Metal 4.1 PM4 hardware parity across all 6 GPU suites (Suites 3, 4, 5, 6, 8, 9)
./build/macos-arm64-debug/bin/xello-cli --headless --verify-golden --gpu=metal4
```

## C++ API & CI Enforcement

- Public verifier API: [`playtest_harness.h`](../../include/xello/runtime/playtest_harness.h) (`xello::runtime::HwGoldenVerifier`)
- Implementation: [`playtest_harness.cc`](../../src/runtime/playtest_harness.cc)
- CLI runner: [`playtest_runner.cc`](../../src/cli/playtest_runner.cc) (`RunVerifyGoldenStage`)
- Offline CI Catch2 suites (`[hw_golden][sprint5]`, `[hw_golden][sprint7]`): [`playtest_harness_test.cc`](../../tests/unit/runtime/playtest_harness_test.cc)
