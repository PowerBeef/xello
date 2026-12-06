# Xello — Engineering & External Adversarial Audits (`docs/audits/`)

Canonical index of internal subsystem audits and external adversarial checkpoint reviews across Xello's bring-up and Phase II sprints. Every finding is counter-verified against real hardware docs ([docs/research/README.md](../research/README.md)), live Apple M6 (`AGX G18G`) Metal 4.1 execution, and retail Xbox 360 telemetry ([REFERENCE_HANDBOOK.md](../REFERENCE_HANDBOOK.md)).

## 1. Post-Checkpoint External Adversarial Audits (Chronological)

| Audit Report | Checkpoint Reviewed | Scope & Verified Outcome |
| :--- | :---: | :--- |
| **[audit-sprint9-3488d54.md](audit-sprint9-3488d54.md)** | `3488d54` -> Sprint #9 | **Sprint #9 Complete & Certified Across 10 Retail Packages (9 Titles):** `memorydetective` `@autoreleasepool` fix (`-142.6 MiB` / `-0.97 MiB/min` RSS slope on 2-min *Diablo III* 3D soak), `AGX G18G` `[[raster_order_group(0)]]` per-sample `[[sample_id]]` MSAA ROV fix (*Diablo III* Act I Overlook Road crack-free), 64-byte LE `PM4_EVENT_WRITE_ZPD` (*Gears of War 2* 3D title screen), `XamGetPrivateEnumStructureFromHandle` + `XMsgInProcessCall(0xFE, 0x0002000E)` (*Halo 4* 3D Campaign Difficulty menu + *Diablo III* save reload), NT self-/remote-suspend (`-97.8%` *Viva Piñata* spin), range-precise CLR JIT SMC (*Fez* `0` stale warns), and 39,751-assertion Bink 1.9 CPU oracle. |
| **[audit-sprint8-6df75e7.md](audit-sprint8-6df75e7.md)** | `6df75e7` (Post-Sprint #7) | **23 / 23 findings counter-verified & remediated in Sprint #8 (`8e3567c`)** across unified `A64HirInstructionLowerer` (`vupkd3d128` unsigned `1.0f` bias, negative-offset dynamic TLS, `ccmp #4` `fsel`), GPU (`FetchGuestIndex16`, `2560x1440` `2x` MetalFX readback, pure-black letterbox), Kernel/XAM (`RegisterGuestObject` zero-handle WSA hub, `XNetXnAddrToInAddr` auto-register), and `HostTierDefaults` wiring. |
| **[audit-sprint7-1f2b258.md](audit-sprint7-1f2b258.md)** | `1f2b258` (Post-Sprint #6) | **21 / 21 findings counter-verified & remediated in Sprint #7 (`6df75e7`)** across `S6-CPU-01..04` (`FastmemMmioTrampoline`, `lse_in_flight`), `S6-GPU-01..04` (`GAMMA`-only PWL, `sRGB 1..12` shadow toe, `present_snapshot_tex[3]`, open Memoryless MSAA pass), `S6-KRN-01..06` (`KPCR+0x00` `.tls`, `UserMode` `PIO_APC_ROUTINE`), and `S6-NET/APU`. |
| **[audit-sprint5-5b79c46.md](audit-sprint5-5b79c46.md)** | `5b79c46` (Post-Sprint #4) | **25 / 25 findings remediated in Sprint #5** across `CPU-NEW-01..05` (`DC ZVA` 2x64B, `FPCR.AH=1` `FEAT_RPRES`, `lse_in_flight`), `GPU-NEW-01..06` (ROV visibility `discard_fragment()`, dynamic `XelloPsMemExportQueue`), `KRN-NEW-01..05`, and `APU-NEW-01..03` (XMA2 straddled loops & 128-sample subframe trim). |

## 2. Foundational Subsystem & Workflow Audits

| Audit Report | Subsystem Scope | Key Invariants Institutionalized |
| :--- | :--- | :--- |
| **[audit-cpu-memory.md](audit-cpu-memory.md)** | `memory`, `cpu-hir`, `cpu-ppc`, `cpu-a64`, `cpu-aot` | Permanently-RW 512 MiB UMA backing + 128 KiB dirty table (`0` `SIGSEGV` writewatches), `MSR[SF]=0` 32b `CR0`/`XER`, `JitCodeWriter` W^X isolation, `0x7F` `VM_PROT_NONE` fastmem MMIO. |
| **[audit-gpu-metal4.md](audit-gpu-metal4.md)** | `gpu-common`, `gpu-ucode`, `gpu-metal4`, `shaders/` | Pure `MTL4*` command submission, Two-Tier TBDR + `[[raster_order_group(0)]]` ROV, `MTL4Archive` (`CaptureBinaries` only), `TowardZero` + `preserveInvariance`, zero warm Obj-C allocs. |
| **[audit-kernel-vfs-apu-hid.md](audit-kernel-vfs-apu-hid.md)** | `kernel`, `vfs`, `apu`, `hid`, `net` | Lock-free C++23 AUHAL (`AudioWorkIntervalCreate` + SPSC + `vDSP`), `GCController` haptics & Home button, atomic `fsync` saves, `xboxkrnl`/`xam` NT object & APC semantics. |
| **[audit-app-bridge.md](audit-app-bridge.md)** | `bridge`, `app/` (`XelloApp`), `packaging/` | Pure C99 `XelloBridge` ABI, Swift 6.4.2 `APPROACHABLE_CONCURRENCY`, 0% gameplay Liquid Glass overhead, Hardened Runtime (`allow-jit = true` ONLY) + Team-ID signed LGPL `.dylib`s. |
| **[audit-tooling-workflow.md](audit-tooling-workflow.md)** | `scripts/`, `CMakePresets.json`, `project.yml`, `/swarm` | `<2s` 11-gate `check_hygiene.sh`, parallel `lint.sh`, isolated `/tmp/xello_<worker>_build` + shared `ccache`, `bisect_subsystem.sh`, `inspect_png.py`, and `verify_milestone.sh`. |
