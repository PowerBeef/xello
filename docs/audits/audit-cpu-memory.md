# Xello Core Foundation Audit: `xello-base`, `xello-memory`, and `xello-cpu-*`

- **Audit Scope:** `include/xello/{base,memory,cpu}/**` and `src/{base,memory,cpu}/**` (~41,139 LOC across 6 modules)
- **Audit Mode:** Strictly read-only adversarial architectural, concurrency, ABI, and code-correctness review
- **Target Platform:** Apple Silicon (`MTLGPUFamilyApple9`+, ARM64), macOS 27.0+, Metal 4.1 (`MTLLanguageVersion4_1`)

---

## 1. Executive Verdict

| Module | Verdict | Rationale |
| :--- | :--- | :--- |
| **`xello-base`** | **Needs Targeted Fixes** | Lock-free scalar `CVar<T>::Get()` and ordered `CNTVCT_EL0` reads are well structured, but `GuestClock` suffers from global CAS ping-pong on every `mftb`/counter read, formal C++23 seqlock data-race UB, and backward jumps in `QueryGuestSystemTime()`; `logging.cc` has an `AddLogSink` vector reallocation data race. |
| **`xello-memory`** | **Needs Structural Rework** | The core UMA invariant (`physical_ram_backing_rw_` is never `mprotect`ed) holds cleanly, but `GuestAllocator` stores raw 64-bit host TLSF pointers in-band inside guest-writable RAM (plus 64 KiB alignment mismatches), `ShadowPageTable` performs non-atomic RMW updates that drop SMC/protection bits, `DirtyTracker` lacks store-release ordering in JIT/AOT and uses a destructive single-consumer `SWPALB`, and `MmioRegistry` has a lock-free bounds race and callback UAF. |
| **`xello-cpu-hir`** | **Needs Targeted Fixes** | The SSA IR data structures and validator are clean, but `RegisterAllocationPass` retroactively aliases expired spill slots onto live evicted intervals and misses irreducible loops / nested fixed-point extension; `MemorySequenceCombinationPass` has unsound `kKnownVirtualLow`/`kKnownPhysicalDirect` address-range propagation and unsafe Pattern-B block removal; `ConstantPropagationPass` folds FP ops under leaked guest `FPCR`. |
| **`xello-cpu-ppc`** | **Needs Targeted Fixes** | `PPCContext` `alignas(128)` layout, 32-bit `MSR[SF]=0` EA wraparound in load/store emitters, `rlwinm` mask wrap, and REV32 VMX128 lane indexing are solid. Real gaps: `mtfsfi`/`mtfsf`/`mtfsb0`/`mtfsb1`/`mtvscr` never sync host `FPCR`, `bdnz`/`bdz` tests 64-bit `CTR` instead of low 32 bits, `blr` ignores modified `LR`, `icbi` is a no-op, and single-precision FPU ops pre-convert inputs to `f32`. |
| **`xello-cpu-a64`** | **Needs Structural Rework** | Zero-`x18` enforcement, `HostToGuestThunk` callee-save preservation, and Tier-1 `FEAT_FRINTTS` lowering are strong, but tail calls leak host stack frames via `BLR`, `x16` clobbers spilled carry results, large frames miss Darwin stack probing and clobber `x16`/`x17` during live-reg saves, `SignalHandler` has lock/W^X leaks via `siglongjmp` + Darwin TLV UB + AOT arena blindness, `ReservationTable` breaks ABA & `FEAT_LSE` coherence, `A64CodeCache` has SMC races, `HostToGuestThunk` leaks guest `FPCR` to C++, and inline MMIO stubs bloat code ~10–30x. |
| **`xello-cpu-aot`** | **Needs Structural Rework** | `aot_compiler.cc` duplicates ~4,350 lines of `xello-cpu-a64` codegen, directly introducing 6+ Tier-1/Tier-2 parity bugs (`FEAT_FRINTTS` broken positive saturation, `temp_vec_base_` stack-slot corruption, 8/16-bit `kRotateLeft`, `ERR_ILLEGAL_CONST_RANGE` crashes). Independently, Tier-2 tail calls overwrite callee return values via `EmitFlushModifiedPromoted()`, `RunGlobalContextOptimization` introduces dangling deleted SSA values and stale-`live_in` miscompilations, `AotLoader` has a 32-bit overflow heap write and `munmap` UAF, and `AotFormat` has an OOM DoS. |

---

## 2. Ranked Findings

### CRITICAL

#### [C-1] `AotRelocatableEmitter` Tail Calls Silently Overwrite Callee Return Values with Stale Promoted Registers
- **Anchors:** [aot_compiler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_compiler.cc#L2532-L2545), [aot_compiler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_compiler.cc#L5676-L5785), [aot_compiler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_compiler.cc#L1417-L1436)
- **Failure Scenario / Root Cause:**
  On `kCall`, `kCallIndirect`, and `kCallExtern` with `kTail | kNoReturn`, `AotRelocatableEmitter` flushes promoted registers (`EmitFlushModifiedPromoted()` at L5684/L5722/L5767), executes `BL`/`BLR` to the callee, skips `EmitLoadAllPromoted()` because `is_tail_or_noreturn == true`, and branches to `epilogue_label_` (L5701/L5751/L5778). `EmitEpilogue()` unconditionally calls `EmitFlushModifiedPromoted()` again (L2536). Because promoted GPRs live in callee-saved `x24`–`x28` (which the callee restored to the caller's pre-call argument values!) and promoted FPRs/VRs live in caller-clobbered `v8`–`v23` (which the callee overwrote with arbitrary temporaries!), `EmitEpilogue()` **silently overwrites `PPCContext` return values (`r3`, `r4`, `f1`, `v2`, `cr0`, `lr`, etc.) with stale pre-call arguments or random vector garbage** on every Tier-2 tail call.
- **Recommended Fix:**
  Add a separate `epilogue_no_flush_label_` placed *after* `EmitFlushModifiedPromoted()` for any post-call exit path—and better yet, implement true tail-call frame teardown (`EmitFlushModifiedPromoted()` → restore `x24`–`x28` → restore `x29`/`x30` & `sp` → `B` / `BR` instead of `BL` / `BLR`, solving C-2 simultaneously).

#### [C-2] Both Tier-1 JIT and Tier-2 AOT Tail Calls (`kCall` / `kCallIndirect` / `kCallExtern`) Execute `BLR`/`BL` Without Frame Teardown → Host Stack Overflow
- **Anchors:** [a64_seq_ctrl.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_seq_ctrl.cc#L80-L144), [aot_compiler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_compiler.cc#L5676-L5785)
- **Failure Scenario / Root Cause:**
  External unconditional branches (`b target`), `bctr` tail jumps, and CFG fall-off-end edges lower to `kCall`/`kCallIndirect` with `CallFlags::kTail | CallFlags::kNoReturn`. Both emitters call the target via `cg.blr(cg.x17)` / `EmitRelocDirectCall` (emits `BL`) **before** popping the current stack frame (typically 768+ B), then branch to `epilogue_label_` afterward. Any mutually recursive tail-call state machine, thunk chain, or cross-function loop (`A -> b B -> b A`) grows the host ARM64 Darwin stack monotonically until hitting the stack guard page and crashing with `SIGSEGV`.
- **Recommended Fix:**
  For `kTail | kNoReturn` calls (`kCall` / `kCallIndirect`), flush promoted slots (Tier-2), compute target host PC into `x17` (or guest PC in `w16` for resolve thunk), restore callee-saved `x24`–`x28`, restore `x29`/`x30` and pop `frame_size_`, and branch via **`BR x17`** (or direct **`B target`** relocation in Tier-2).

#### [C-3] `RegisterAllocationPass` Retroactively Assigns Expired Spill Slots to Live Evicted Intervals & Misses Irreducible / Nested Loop Liveness
- **Anchors:** [register_allocation_pass.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/hir/passes/register_allocation_pass.cc#L116-L158), [register_allocation_pass.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/hir/passes/register_allocation_pass.cc#L230-L247), [control_flow_analysis_pass.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/hir/passes/control_flow_analysis_pass.cc#L165-L174)
- **Failure Scenario / Root Cause:**
  1. **Retroactive spill-slot aliasing:** `LinearScanPool` recycles `active_spills[i].slot` into `free_spill_slots` as soon as `active_spills[i].live_end < ref.live_start` (L119). Under register pressure, L141–153 evicts `evicted = active.Back()`—whose `evicted.live_start` can be *much earlier* than `ref.live_start`—and assigns it a recycled slot from `free_spill_slots` without live-range splitting. Concrete corruption: `S_old` uses `slot 0` for `[5, 40]`; `E` holds `r0` for `[10, 100]`; at `t=50`, `S_old` expires and frees `slot 0`; `C [50, 60]` evicts `E` into `slot 0`. Codegen writes `E` to `slot 0` at `t=10`, **silently clobbering `S_old` while `S_old` is live `[5, 40]`**.
  2. **Irreducible loops & non-fixed-point extension:** `ControlFlowAnalysisPass` (L165–174) marks `EdgeFlags::kBackEdge` only when `e->dst->Dominates(src)` (reducible loops only). Irreducible loops (emitted by Xenon MSVC switch/jump-table optimizations) have backward RPO edges (`rpo_index[dst] <= rpo_index[src]`) with `IsBackEdge() == false`, so intervals live across them are never extended. Furthermore, L231–247 performs only a single loop-extension pass instead of iterating to fixed point, under-extending nested loops when outer back-edges precede inner ones in RPO.
- **Recommended Fix:**
  1. Never allocate a recycled spill slot to an interval unless `slot_last_end < target.live_start` (track per-slot `last_end` rather than a plain free stack, or assign monotonic spill slots for retroactively evicted intervals).
  2. Replace dominance-only back-edge extension with standard backward CFG liveness (`live_in`/`live_out` bitsets iterated to fixed point over all edges, including irreducible ones) or extend across every backward RPO edge to fixed point.

#### [C-4] `RunGlobalContextOptimization` Introduces Dangling Deleted SSA Values, Stale-`live_in` Store-Sinking Miscompilations, and Unconverged Dead-Store Deletion
- **Anchors:** [aot_compiler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_compiler.cc#L520-L588), [aot_compiler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_compiler.cc#L611-L733), [aot_compiler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_compiler.cc#L766-L854)
- **Failure Scenario / Root Cause:**
  Three distinct compiler soundness bugs in Tier-2 `RunGlobalContextOptimization`:
  1. **Dangling deleted SSA def in Part B (L777 + L846–852):** `summaries[B1].exit_values[off]` caches `v1 = B1's kLoadContext(off)` before mutation. In RPO order, when `B1` is processed, `B1`'s `kLoadContext` is forwarded from `B0` (`val`) and **removed** (`instr->Remove()`), unlinking `v1->def`, while `summaries[B1].exit_values[off]` still points to `v1`! When `B2` (`idom == B1`) runs next, L849 rewrites `B2`'s load to use the **deleted** `v1`, leaving an undefined SSA value (`invalid_reg_index`, `spill_slot = -1`) that emits out-of-bounds `[sp, #-16]` loads or corrupt registers.
  2. **Stale `live_in[succ0]` after sinking `kLoadContext` (L656–709 + L731–732):** In `B` containing `Store(A, v1); t = Load(A); Store(B, t); Branch(succ0, succ1)` where `A` is live only in `succ1` and `B` only in `succ0`, `try_sink_into(succ0, succ1)` sinks `Store(B, t)` and then sinks `Load(A)` into `succ0` **without adding `A` to `live_in[succ0]`**. Immediately afterward, `try_sink_into(succ1, succ0)` consults stale `live_in[succ0]`, sees `A` "dead" in `succ0`, and sinks `Store(A, v1)` into `succ1`. Path `B -> succ0` now reads uninitialized/stale `A`.
  3. **Unconverged liveness deletion (L520):** `while (changed && iters < 32U)` terminates without checking `if (changed) return;`. On large retail CFGs taking >32 iterations, `live_out` is an under-approximation and L575–576 **deletes live `kStoreContext` instructions**.
- **Recommended Fix:**
  1. Update `summaries[b->ordinal].exit_values` whenever a forwarded `kLoadContext` is replaced (or follow a forwarding map `val -> replacement`).
  2. Update `live_in[live_succ->ordinal]` when sinking `kLoadContext`s in Loop 2 (or recompute/invalidate before running the symmetric `try_sink_into`).
  3. If `changed` is still true after hitting the iteration cap, abort Part A dead-store elimination and sinking completely.

#### [C-5] Unsound `kKnownVirtualLow` / `kKnownPhysicalDirect` Address Provenance Propagation Elides `+0x1000` & `DirtyTracker` Marks
- **Anchors:** [memory_sequence_combination_pass.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/hir/passes/memory_sequence_combination_pass.cc#L189-L243), [ppc_frontend.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/ppc/ppc_frontend.cc#L369-L378), [aot_compiler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_compiler.cc#L5950-L5952)
- **Failure Scenario / Root Cause:**
  `AnnotateAddressRanges` propagates `kKnownVirtualLow` (`< 0xA0000000`) and `kKnownPhysicalDirect` (`0xA0000000..0xDFFFFFFF`) across `kAdd`/`kSub` for any constant `|d| <= 16 MiB` (`0x01000000`) **without checking boundary crossings or 32-bit wraparound**, and chains transitively across multiple adds/subs.
  - `base = 0x9FF00000` (`kKnownVirtualLow`) `+ 0x00200000` = `0xA0100000` (physical mirror) is tagged `kKnownVirtualLow` → **silently skips `DirtyTracker`**, causing permanent GPU texture/buffer stale data.
  - `base = 0x00000000` (`kKnownVirtualLow`) `- 0x1000` = `0xFFFFF000` (`0xE0000000` mirror!) is tagged `kKnownVirtualLow` → **elides both `+0x1000` and `DirtyTracker`**, reading/writing the wrong 4 KiB physical page.
  - `base = 0xDFFF0000` (`kKnownPhysicalDirect`) `+ 0x20000` = `0xE0010000` is tagged `kKnownPhysicalDirect` → **elides `+0x1000`**, silently accessing physical offset `0x1000` off.
  - Additionally, `r2` (TOC/SDA) and `r1` (SP) are unconditionally marked `kKnownVirtualLow` even if leaf/custom code reuses `r2` as scratch or places a fiber stack in physical RAM.
- **Recommended Fix:**
  Track conservative `[min_u32, max_u32]` unsigned intervals (rejecting any add/sub that can cross `0xA0000000`, `0xE0000000`, or wrap modulo `2^32`). Only tag `kKnownVirtualLow` from `kLoadContext` when guaranteed by ABI (`r13` KPCR, and `r1` only with a small bounded displacement `[-64 KiB, +64 KiB]` if stacks are strictly allocated inside `< 0x9F000000`, never transitively across unbounded chains; remove unconditional `r2`).

#### [C-6] `DirtyTracker` Missing Store-Release Ordering in JIT & AOT (`STRB WZR` Reordering Race) + Multi-Consumer Destructive `SWPALB` Hazard
- **Anchors:** [a64_seq_mem.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_seq_mem.cc#L52-L83), [aot_compiler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_compiler.cc#L2577-L2597), [dirty_tracker.h](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/memory/dirty_tracker.h#L198-L203), [dirty_tracker.h](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/memory/dirty_tracker.h#L254-L287)
- **Failure Scenario / Root Cause:**
  1. **ARM64 memory-ordering race:** Both Tier-1 (`a64_seq_mem.cc:72-78`) and Tier-2 (`aot_compiler.cc:2588-2592`) emit a **relaxed `STRB WZR, [x22, x16]`** immediately after a relaxed guest `STR` or `DC ZVA` with **no `DMB ISHST` and no `STLRB`**. On weakly-ordered Apple Silicon, the GPU/command-processor thread calling `ConsumeDirtyPage()` (`SWPALB`, `acq_rel`) can observe `dirty == 0` *before* the guest `STR` becomes globally visible, atomically flip the byte back to `1` (clean), and hash/upload **stale physical RAM**—permanently losing the texture/vertex-buffer update!
  2. **Destructive single-byte consumption:** `DirtyTracker` stores a single byte per 4 KiB page (`0=dirty, 1=clean`) destructively cleared by `SWPALB`. While [texture_cache.mm](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/texture_cache.mm#L439) is currently the only caller, the header contract explicitly intends both GPU caches and SMC validators (and multiple sub-page textures/buffers sharing one 4 KiB page) to consume it; any second consumer calling `ConsumeDirtyPage` destroys the notification for all others.
  3. **Wraparound / cross-mirror gaps in C++ helpers:** `Memory::Write<T>` ([memory.h](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/memory/memory.h#L143-L146)) on an unaligned 8-byte store spanning `0xBFFFFFFC..0xC0000003` passes `(0x1FFFFFFC, 8)` to `MarkRangeDirty`, which clamps at `512 MiB` ([dirty_tracker.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/memory/dirty_tracker.cc#L209)) and fails to mark physical page 0 dirty. `Memory::CopyToGuest` ([memory.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/memory/memory.cc#L177-L196)) starting `< 0xA0000000` and spanning into `>= 0xA0000000` skips `DirtyTracker` entirely, and spanning `0xDFFFF000 -> 0xE0000000` wraps `phys` to `0` instead of `0x1000`.
- **Recommended Fix:**
  Emit `STLRB WZR, [x16]` (using `add x16, x22, x16` since `STLRB` takes `[Xn]`) or `DMB ISHST` before `STRB WZR` on the physical-mirror slow path (never on `< 0xA0000000` virtual stack/heap stores). For multi-consumer safety, see AR-4 (monotonic per-page generation or explicit `DirtyTracker` epoch sweep owned solely by one coordinator).

#### [C-7] `x16` Register Clobbering on Spilled Carry Ops (Tier-1 & Tier-2), 8/16-Bit `kRotateLeft`, Large-Frame `EmitSaveLiveRegs`, and Tier-2 `temp_vec_base_` Collision
- **Anchors:** [a64_seq_alu.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_seq_alu.cc#L653-L685), [a64_seq_alu.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_seq_alu.cc#L713-L794), [a64_seq_alu.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_seq_alu.cc#L1181-L1196), [aot_compiler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_compiler.cc#L3051-L3103), [a64_emitter.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_emitter.cc#L752-L795), [a64_emitter.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_emitter.cc#L1190-L1226), [aot_compiler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_compiler.cc#L4168-L4199), [aot_compiler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_compiler.cc#L4766-L4785), [aot_compiler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_compiler.cc#L4870-L4896), [aot_compiler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_compiler.cc#L4930-L4947)
- **Failure Scenario / Root Cause:**
  1. **Spilled `dst` + `track_carry` (Tier-1 `kAdd`/`kAddWithCarry`/`kSub`; Tier-2 `kAdd`/`kSub`):** `DestGpr64(dst, cg.x16)` returns `x16` when `dst` is spilled. `cg.adds(x16, s1, s2)` writes the sum to `x16`, and the immediately following `cg.cset(cg.w16, CS)` **overwrites `x16` with `0`/`1`**, causing `CommitGpr(dst, x16)` to spill the carry bit instead of the arithmetic result!
  2. **Spilled 8/16-bit `kRotateLeft` (Tier-1 L1181–1196) & Broken 8/16-bit `kRotateLeft` (Tier-2 L3417–3434):** In Tier-1, when `dst` is spilled (`d == w16`), `LoadGpr32(sh_val, d)` clobbers `w16` (holding `s1`) before `lsrv(d, w16, w17)`. In Tier-2, 8/16-bit `kRotateLeft` emits a raw 32-bit `ror`/`rorv` instead of width-masked rotate.
  3. **Large-frame `x16`/`x17` clobber across `EmitSaveLiveRegs`/`EmitRestoreLiveRegs`:** Multiple sites ([a64_seq_mem.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_seq_mem.cc#L299-L321), [L434-L456](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_seq_mem.cc#L434-L456), [L502-L570](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_seq_mem.cc#L502-L570), [aot_compiler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_compiler.cc#L5717-L5725)) stash helper arguments/return values in `x16`/`x17` across `EmitSaveLiveRegs`/`EmitRestoreLiveRegs`. When frame offsets exceed `32760` (64-bit) or `65520` (128-bit), `EmitStrOffsetSafe`/`EmitLdrOffsetSafe` clobber `x16`/`x17`.
  4. **Tier-2 `temp_vec_base_` stack-slot collision + unscoped `ScopedTempVec`:** In Tier-2 `kVecShift128` (L4168–4199), `kVecLog2`/`kVecExp2` (L4766–4785), `kVecPack` D3D (L4870–4896), and `kVecUnpack` D3D (L4930–4947), `ScopedTempVec` saves live NEON registers into `temp_vec_base_ + 0/+16`, the code **immediately overwrites `temp_vec_base_ + 0/+16` with helper arguments**, and `~ScopedTempVec()` runs *after* `EmitRestoreLiveRegs`, restoring helper arguments into live NEON registers! Worse, L4182/L4772/L4879/L4935 use raw `cg.add(x0, sp, temp_vec_base_)`, throwing `ERR_ILLEGAL_CONST_RANGE` whenever `temp_vec_base_ + 32 > 4095`.
- **Recommended Fix:**
  Commit `d` *before* `cset(w17, CS)` (using `w17` for carry so `d == x16` is never touched, and keeping `StoreFlagSlot` safe on large frames); dedicate separate `helper_arg_base_` slots below offset 4095 for helper args/return values instead of passing them in `x16`/`x17` across `EmitSaveLiveRegs`; and delete the duplicated Tier-2 emitter in favor of a single unified emitter (AR-1).

#### [C-8] Tier-2 `FEAT_FRINTTS` (`kConvert`) Returns `INT32_MIN` (`0x80000000`) Instead of `INT32_MAX` (`0x7FFFFFFF`) on Positive Overflow
- **Anchors:** [aot_compiler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_compiler.cc#L2856-L2880) vs [a64_seq_alu.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_seq_alu.cc#L370-L448)
- **Failure Scenario / Root Cause:**
  ARM64 `FRINT32Z`/`FRINT32X`/`FRINT64Z`/`FRINT64X` return `-2^31` / `-2^63` for **both** negative overflow, NaN, **and positive overflow (`+Inf`, `+1e20`)**, so feeding the result directly to `FCVTZS` produces `0x80000000` (`INT32_MIN`) for `fctiwz(+1e20)` instead of PowerPC's `0x7FFFFFFF` (`INT32_MAX`). Tier-1 (`a64_seq_alu.cc:370-448`) correctly emits the 5-instruction `FCMP + CSEL` positive-overflow fixup; Tier-2 (`aot_compiler.cc:2856-2880`) omits it completely, and also ignores explicit `kToNearest`/`kToPosInf`/`kToNegInf` rounding modes by falling through to `FRINT32X`/`FRINT64X`.
- **Recommended Fix:**
  Unify with Tier-1's verified 5-instruction `FEAT_FRINTTS` lowering (and restrict `FRINT32X`/`FRINT64X` to `kDynamic`, using `FRINTN`/`P`/`M` + saturation clamp for explicit rounding modes).

#### [C-9] `GuestAllocator` (TLSF) Stores Raw 64-Bit Host Pointers In-Band Inside Guest-Writable RAM + 64 KiB Alignment & Wraparound Bugs
- **Anchors:** [guest_allocator.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/memory/guest_allocator.cc#L77), [guest_allocator.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/memory/guest_allocator.cc#L148-L232)
- **Failure Scenario / Root Cause:**
  1. **Host pointer corruption from guest writes:** `tlsf_add_pool(instance, aligned_host_ptr, usable_pool_size)` (L77) places TLSF `block_header_t` metadata (including raw 64-bit host `next_free`/`prev_free` pointers) **directly inside guest RAM**. Any guest buffer overrun, game bug, or uninitialized write corrupts host pointers inside TLSF free lists, causing arbitrary host memory corruption/crashes on the next `Allocate`/`Free`. Additionally, `Free()` mutates TLSF headers inside physical mirrors without notifying `DirtyTracker`.
  2. **64 KiB alignment mismatch & fragmentation:** Xbox 360 allocations routinely request `64 KiB` alignment, whereas `host_base_` is only `16 KiB`-aligned (Darwin page size). `bases_congruent` (L150) evaluates `false` 75% of the time, forcing `Allocate()` into the `tlsf_malloc(size + 65536)` + `std::unordered_map` fallback under `mutex_`—wasting up to 64 KiB per allocation and breaking $O(1)$ lock-free/zero-heap-alloc behavior.
  3. **32-bit wraparound & unchecked `Free()`:** L176 `(raw_guest + uint32_t(align_mask)) & ~uint32_t(align_mask)` can wrap `uint32_t` to `0` near 4 GiB, inserting `{0, raw_block}` into `misaligned_blocks_`. `Free(guest_addr)` (L216–222) passes any unallocated in-range address straight to `tlsf_free()`, immediately corrupting the heap. `PoolSize()`/`GuestBase()` also read mutable fields without `mutex_`.
- **Recommended Fix:**
  Replace in-band TLSF with an **out-of-band host-side allocator** (see AR-3) storing all block/free-list metadata exclusively in host RAM indexed by guest address, with `64 KiB`-native alignment and $O(1)$ validation on `Free()`.

#### [C-10] `ShadowPageTable` Non-Atomic Load-Modify-Store Data Races Corrupt SMC Tracking & Page Access Bits
- **Anchors:** [dirty_tracker.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/memory/dirty_tracker.cc#L119-L184), [heap.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/memory/heap.cc#L283-L291), [heap.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/memory/heap.cc#L736-L740)
- **Failure Scenario / Root Cause:**
  `MarkTranslatedCode`, `ClearTranslatedCode`, `UpdateHostPage16KMixedFlags`, `VirtualHeap::Protect`, and `PhysicalHeap::Protect` all execute separate `Load(page)` → mutate bitfield → `Store(page)` with **no CAS loop** and **no shared lock** between JIT/AOT threads (`MarkTranslatedCode`/`ClearTranslatedCode`) and `VirtualHeap`/`PhysicalHeap` mutexes. Concurrent `VirtualHeap::Protect` + JIT compilation on the same 4 KiB page drops updates: `Protect` silently zeroes `has_translated_code_bit`/`code_hash_24` (breaking SMC detection!), or `MarkTranslatedCode` overwrites `PageAccess` or resurrects `allocated_bit = 1` on a just-freed page.
- **Recommended Fix:**
  Expose an atomic `UpdateEntry(page, fn)` helper in `ShadowPageTable` implemented with a `compare_exchange_weak` loop (`memory_order_acq_rel`) on the 32-bit `std::atomic<uint32_t>` entry, and route every bitfield modification (`MarkTranslatedCode`, `ClearTranslatedCode`, `UpdateHostPage16KMixedFlags`, `VirtualHeap`, `PhysicalHeap`) through it.

#### [C-11] `A64ExceptionHandler::SignalHandler` Signal-Safety Violations, Lock/W^X Leaks on `siglongjmp`, Darwin TLV Hazard, and AOT Arena Blindness
- **Anchors:** [a64_exception_handler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_exception_handler.cc#L194-L315), [a64_exception_handler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_exception_handler.cc#L389)
- **Failure Scenario / Root Cause:**
  1. **Missing `pc_in_jit` guard on guest-memory faults (L228):** `if (addr_in_guest_mem)` executes `siglongjmp` even when the fault occurred inside **C++ host code** (e.g., `Memory::CopyFromGuest`, kernel HLE, or JIT compiler holding `compile_mutex_`, `VirtualHeap::mutex_`, or `ScopedJitWriteLock` with `tls_jit_write_depth == 1`). `siglongjmp` skips all C++ RAII destructors, permanently leaking locks (instant deadlock) and leaving `MAP_JIT` stuck writable/non-executable on that thread.
  2. **Non-async-signal-safe C++ `thread_local` access (L195):** Reading C++ `thread_local tls_active_guest` inside a Darwin signal handler invokes `_tlv_get_addr`, which lazily allocates/locks on threads that never previously touched the TLV (e.g., Metal, Audio, GCD threads) — undefined behavior / deadlock if any non-guest thread faults.
  3. **Blind to `AotLoader`'s separate `MAP_JIT` arena (L204):** `ContainsHostPc(host_pc)` only checks `A64CodeCache`, not `AotLoader::arena_base_`. Hardware `BRK` (`SIGTRAP`) and faults inside Tier-2 AOT code are **not recognized as guest code**, terminating the process instead of dispatching traps/SMC!
  4. **Global handler uninstallation (L313) & unchecked FP dereference (L389):** `ChainPreviousHandler` calls `::sigaction(sig, prev, nullptr)`, globally uninstalling Xello's signal handler for all other running guest threads. `ComputeGuestUnwindState` calls `memcpy` from arbitrary `cur_fp` without verifying stack bounds.
- **Recommended Fix:**
  Replace C++ `thread_local` with a pre-allocated POSIX `pthread_key_t` (or fixed lock-free thread table keyed by `pthread_self()`) initialized before `Install()`; register AOT arena `[base, end)` bounds in `ActiveGuestThreadState` / `A64CodeCache`; require `pc_in_guest_code` (or an explicit per-thread C++ fault-guard flag with no locks held) before `siglongjmp`; never overwrite process-wide `sigaction` inside `ChainPreviousHandler`; and validate `cur_fp` lies within the thread's `[stack_bottom, stack_top)` before reading.

#### [C-12] `ReservationTable` (`lwarx`/`stwcx.`) Broken ABA Protection, `FEAT_LSE` Coherence Violation, and Unaligned `SIGBUS`
- **Anchors:** [a64_reservation.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_reservation.cc#L18-L24), [a64_reservation.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_reservation.cc#L150-L179), [a64_reservation.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_reservation.cc#L212-L237), [a64_seq_mem.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_seq_mem.cc#L573-L747)
- **Failure Scenario / Root Cause:**
  1. **ABA epoch in `thread_local` instead of `PPCContext`:** `tls_reservation_epoch` lives in host TLS rather than `PPCContext` Cache Line 3. If a guest fiber migrates across host threads (or after context switch where `tls_reservation_epoch.ctx != ctx`), `epoch_ok` defaults to **`true`** (L150/L212), silently disabling ABA protection!
  2. **`FEAT_LSE` inline atomics bypass `ReservationTable`:** `kAtomicCompareExchange` (`CASAL`), `kAtomicAdd` (`LDADDAL`), and `kAtomicExchange` (`SWPAL`) in both Tier-1 (`a64_seq_mem.cc:573-747`) and Tier-2 (`aot_compiler.cc:5406-5555`) **never bump `granule.epoch`**. Consequently: (a) an `A -> B -> A` sequence performed via `FEAT_LSE` allows a racing `lwarx`/`stwcx.` thread to falsely commit (ABA); and (b) cross-offset `stwcx.` (L168–172), which blindly commits `__atomic_store_n` whenever `granule.epoch` is unchanged, falsely succeeds even when another thread modified the granule via `FEAT_LSE`!
  3. **Unaligned `SIGBUS`:** `LoadAcquireReserve` / `StoreReleaseConditional` dereference `guest_addr` with `__atomic_load_n`/`__atomic_compare_exchange_n` without masking low 2/3 bits (`& ~3U` / `& ~7U` per PowerPC `lwarx`/`ldarx` alignment behavior or faulting cleanly), causing hardware `SIGBUS` on ARM64.
- **Recommended Fix:**
  Store `reserve_epoch` directly inside `PPCContext` Cache Line 3 (eliminating `tls_reservation_epoch`); make `MemorySequenceCombinationPass` either bump the reservation granule's `epoch` after every inline `FEAT_LSE` atomic (cheap 2-instruction `add`/`str` to a pinned/table slot) or restrict LSE fusion until reservation coherence is unified; and mask/validate alignment on `lwarx`/`ldarx`/`stwcx.`/`stdcx.`.

#### [C-13] Missing Darwin Stack Probe (`___chkstk_darwin`) for Large JIT & AOT Frames (`>= 16 KiB`)
- **Anchors:** [a64_emitter.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_emitter.cc#L1471-L1477), [aot_compiler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_compiler.cc#L2505-L2516)
- **Failure Scenario / Root Cause:**
  Both `A64Emitter::EmitPrologue` and `AotRelocatableEmitter::EmitPrologue` subtract arbitrarily large `frame_size_` from `sp` in one shot (`sub sp, sp, x16`) without probing intermediate 16 KiB pages. On macOS ARM64 (`hw.pagesize == 16384`), functions with high spill pressure (`>= 1024` spill slots = `>= 16 KiB` frame) leap straight past the Darwin thread stack guard page, corrupting adjacent thread stacks or heap allocations instead of cleanly trapping stack exhaustion.
- **Recommended Fix:**
  Whenever `frame_size_ >= 16384`, emit a 4-instruction 16 KiB probe loop in the prologue (decrement `sp` by `16384` and touch `[sp]` via `ldr xzr, [sp]` until the remainder `< 16384`, then subtract the remainder).

#### [C-14] `AotLoader` 32-Bit Relocation Offset Overflow (Heap Write) & `Unload()` `munmap` UAF + `AotFormat` Unbounded `reserve()` OOM DoS + `A64CodeCache` SMC Registration Race
- **Anchors:** [aot_loader.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_loader.cc#L354-L373), [aot_loader.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_loader.cc#L409-L438), [aot_loader.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_loader.cc#L499-L511), [aot_format.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_format.cc#L386), [aot_format.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_format.cc#L528), [a64_code_cache.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_code_cache.cc#L378-L479), [aot_cache_manager.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_cache_manager.cc#L153)
- **Failure Scenario / Root Cause:**
  1. **32-bit integer overflow → heap buffer overflow (`aot_loader.cc:354`):** `reloc.code_word_offset` is `uint32_t`. For `code_word_offset >= 0xFFFFFFFCU`, `reloc.code_word_offset + 4U` wraps modulo `2^32` to `0..3 <= fn.code_words.size()`, bypassing the bounds check so `PatchMov64` (L373) writes 16 bytes ~16 GiB past `staged_words.data()`. Similarly, L438 `(fn.guest_addr + eff_guest_size - 1U) >> 12` overflows `uint32_t` near `0xFFFFFFFF`.
  2. **Unbounded OOM DoS (`aot_format.cc:386, 528`):** `out_archive.functions.reserve(hdr.function_count)` is called before checking `hdr.function_count <= payload.size() / 24`; a tiny valid-SHA-256 `.xlaot` file with `function_count = 0xFFFFFFFF` attempts a ~340 GiB allocation. `ReadArchiveFromFile` (L528) also lacks a max file-size cap.
  3. **`munmap` UAF (`aot_loader.cc:499-511`, `aot_cache_manager.cc:153`):** `AotLoader::Unload()` calls `::munmap(arena_base_, arena_size_)` without clearing `A64CodeCache::indirection_table_` entries pointing into `arena_base_`. Reloading an archive or executing during/after `AotCacheManager::Shutdown()` jumps into unmapped memory (`SIGSEGV`). Also `aot_loader.cc:409-412` calls raw `pthread_jit_write_protect_np`, bypassing `ScopedJitWriteLock`'s TLS depth counter.
  4. **SMC registration/invalidation race (`a64_code_cache.cc:378-479`):** `RegisterGuestEntry` writes `indirection_table_[slot]` *outside* `page_map_mutex_` before inserting into `page_to_guest_entries_`. Concurrent `InvalidateGuestRange` can miss the newly registered function (or have its `resolve_thunk_` reset overwritten by the racing `host_code` store), leaving stale pre-SMC code permanently executable. Multi-page functions invalidated on one page also leave dangling `guest_addr` entries in sibling pages' vectors and stale `has_translated_code` bits.
- **Recommended Fix:**
  1. Rewrite `aot_loader.cc:354` as `fn.code_words.size() < 4U || reloc.code_word_offset > fn.code_words.size() - 4U` (and use `uint64_t` for page-end math).
  2. Bound `hdr.function_count <= remaining_bytes / kMinFunctionRecordBytes` and enforce a sensible max `.xlaot` file size (e.g., 256 MiB) before `reserve()`.
  3. Have `AotLoader::Unload(A64CodeCache&)` reset all loaded `indirection_table_` slots to `resolve_thunk` (with guest threads quiesced) before `::munmap`, and use `ScopedJitWriteLock` for W^X toggling.
  4. Hold `page_map_mutex_` across both `page_to_guest_entries_` insertion and `indirection_table_[slot]` publication (checking a page-modification generation counter before publishing!), and track function-to-pages reverse mapping so invalidation cleans all sibling pages atomically.

---

### HIGH

#### [H-1] `mtfsfi` / `mtfsf` / `mtfsb0` / `mtfsb1` and `mtvscr` Never Synchronize Host ARM64 `FPCR`
- **Anchors:** [ppc_emit_fpu.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/ppc/ppc_emit_fpu.cc#L246-L294), [ppc_emit_vmx128.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/ppc/ppc_emit_vmx128.cc#L1058-L1062)
- **Failure Scenario / Root Cause:**
  All four FPSCR-mutating PowerPC instructions (`mtfsfi`, `mtfsf`, `mtfsb0`, `mtfsb1`) and `mtvscr` only store to `PPCContext::fpscr`/`vscr` via `kStoreContext` and never update ARM64 `FPCR`. XDK CRT routines (`ftol`, `floor`, `ceil`, `_controlfp`) toggle `FPSCR.RN` (round-to-zero/±Inf) and `FPSCR.NI`/`VSCR.NJ` (FTZ) dynamically; every subsequent `fctiw` (`kDynamic`), `frsp`, `fadd`, and VMX FP op silently uses stale `FPCR`.
- **Recommended Fix:**
  Add a lightweight HIR opcode `kSyncHostFpcr` (lowering inline to ~6 instructions reading `ctx->fpscr` → mapping `RN`/`NI` → `MSR FPCR`, or calling `PPCFPSCR::InitHost`) and emit it after `mtfsfi`/`mtfsf`/`mtfsb0`/`mtfsb1`/`mtvscr`.

#### [H-2] `HostToGuestThunk` Leaks Guest `FPCR` Into Host C++ & `ResolveFunctionThunk` Fails to Restore `FPCR` — Corrupting `ConstantPropagationPass`
- **Anchors:** [a64_emitter.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_emitter.cc#L1264-L1318), [a64_emitter.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_emitter.cc#L1353-L1386), [constant_propagation_pass.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/hir/passes/constant_propagation_pass.cc#L35-L49), [constant_propagation_pass.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/hir/passes/constant_propagation_pass.cc#L533-L599)
- **Failure Scenario / Root Cause:**
  1. `EmitHostToGuestThunk` (L1285–1294) calls `init_host_fpcr_fn` (setting non-IEEE `DN=1`, guest `FZ`, guest `RMode`) and **never saves/restores the caller's host `FPCR`** on exit! All host C++ code subsequently running on that thread (kernel HLE, `GuestClock` double math, JIT compilation, UI/Metal) executes under non-standard guest `FPCR`.
  2. `EmitResolveFunctionThunk` (L1353–1386) calls C++ `resolve_function_fn` on the guest thread under leaked guest `FPCR`, and does not re-sync guest `FPCR` on return. Inside JIT compilation, `ConstantPropagationPass::ApplyRounding(x, kToNearest)` calls `std::nearbyint(x)`—which obeys the **active host `FPCR.RMode`** rather than round-to-nearest-even—silently mis-folding FP constants whenever the guest left `FPSCR.RN != 0`!
- **Recommended Fix:**
  Save host `FPCR` (`MRS x16, FPCR` → stack slot) in `EmitHostToGuestThunk` before `init_host_fpcr_fn` and restore it (`MSR FPCR, x16`) before returning to C++; save/restore IEEE-default `FPCR` around `resolve_function_fn` (and `kCallExtern`); and implement `ApplyRounding(..., kToNearest)` explicitly via IEEE round-to-nearest-even without relying on host `FE_*` state.

#### [H-3] `bdnz` / `bdz` (`EvalBranchCondition`) Tests All 64 Bits of `CTR` Instead of Low 32 Bits in `MSR[SF]=0` Mode
- **Anchors:** [ppc_emit_control.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/ppc/ppc_emit_control.cc#L34-L39)
- **Failure Scenario / Root Cause:**
  Per PowerPC 64-bit Architecture 2.02, when `MSR[SF]=0` (Xbox 360 32-bit mode), `bc`/`bclr` decrements the full 64-bit `CTR` but tests **`CTR[32:63] == 0`** (low 32 bits only). `EvalBranchCondition` compares the full 64-bit `ctr_dec` against `0ULL`. Any code loading a negative/sign-extended 32-bit value or dirty upper 32 bits into `CTR` (e.g., `mtctr` from a sign-extended `rX`) enters an **infinite loop** (`0xFFFFFFFF_00000000 != 0`).
- **Recommended Fix:**
  Truncate `ctr_dec` to `TypeName::kInt32` before comparing to `0U` (`b.CompareEq(b.Truncate(ctr_dec, kInt32), b.LoadConstantUint32(0U))`).

#### [H-4] `bclr` (`blr`) Unconditionally Emits `kReturn`, Ignoring Modified `PPCContext::lr`
- **Anchors:** [ppc_emit_control.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/ppc/ppc_emit_control.cc#L157-L175)
- **Failure Scenario / Root Cause:**
  `EmitBranchBclr` always lowers `blr` to `b.Return()` (host ARM64 `RET` to the host caller), ignoring `PPCContext::lr`. Whenever guest code computes a jump via `mtlr rX; blr` (computed dispatch tables, `longjmp`, fiber/coroutine switches, or XDK `__restgprlr` epilogues that jump to a different return address), execution silently returns to the wrong host caller instead of dispatching to `ctx->lr`.
- **Recommended Fix:**
  Track the expected return `lr` on entry (or compare `ctx->lr` against the saved entry `lr` on `blr` in functions that execute `mtlr` / `kCall` / `kCallIndirect`); fast-path `RET` when `ctx->lr == entry_lr`, and fall back to `kCallIndirect(ctx->lr, kTail | kNoReturn)` on mismatch.

#### [H-5] `icbi` Lowered to `b.Nop()` & `SetSmcFaultHandler` Unwired — Virtual-RAM SMC Never Invalidated
- **Anchors:** [ppc_emit_memory.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/ppc/ppc_emit_memory.cc#L520-L530), [a64_exception_handler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_exception_handler.cc#L185)
- **Failure Scenario / Root Cause:**
  `icbi` is lowered to `b.Nop()`. Retail titles and JIT-ed script engines / runtime patchers flush freshly written code via `dcbst; sync; icbi; isync`, often inside virtual RAM (`< 0xA0000000`), which `DirtyTracker` does not track at all. Additionally, `A64ExceptionHandler::SetSmcFaultHandler` has zero callers across `src/`, so even write-protected code pages have no active invalidation callback.
- **Recommended Fix:**
  Lower `icbi` to an HIR `kInvalidateCode(ea)` opcode (calling `InvalidateGuestRange(ea & ~127U, 128U)` fast-guarded by checking `ShadowPageTable::has_translated_code_bit`), and wire `A64ExceptionHandler::SetSmcFaultHandler` in `Emulator` / `A64Backend` initialization (using an async-signal-safe deferral or clean trap path).

#### [H-6] `GuestClock` Global CAS Ping-Pong on Every Read, Formal C++23 Seqlock UB, and Backward Jumps in `QueryGuestSystemTime()`
- **Anchors:** [clock.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/base/clock.cc#L125-L129), [clock.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/base/clock.cc#L164-L226), [clock.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/base/clock.cc#L228-L296), [clock.h](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/base/clock.h#L90-L95)
- **Failure Scenario / Root Cause:**
  1. **Cross-cluster CAS contention:** Every `QueryHostCounter()` executes `EnforceMonotonicFloor(monotonic_guard, raw)` (`compare_exchange_weak(..., acq_rel)` on one global static atomic), and `QueryGuestTickCount()` executes a **second** global CAS on `last_guest_ticks_` (which shares the same 128 B cache line as `seq_` and `epoch_`). Under 6 guest threads executing `mftb` / `KeQueryPerformanceCounter`, this serializes every clock read across Apple Silicon P/S/E clusters even though `ISB + MRS CNTVCT_EL0` is already architecturally monotonic across all cores.
  2. **Seqlock C++23 data-race UB:** `ReadSnapshot()` reads non-atomic `EpochState copy = epoch_` (including `__uint128_t`, `double`, `bool`) concurrently with non-atomic writes in `SetPaused`/`SetScale`/`Reset` (formal UB under C++23 `[intro.races]`; compiler may tear/hoist loads).
  3. **Backward time jump in `QueryGuestSystemTime()`:** L212–226 applies no monotonic floor. If `SetPaused(true)` samples `now = 1000` (L233) while a concurrent reader samples `host_now = 1005` before `seq_` increments, subsequent calls after pause return `1000 < 1005` (breaking guest `KeQuerySystemTime` / frame-delta math).
- **Recommended Fix:**
  Remove `EnforceMonotonicFloor` from `QueryHostCounter()` (rely on Apple Silicon's architectural `ISB + CNTVCT_EL0` monotonicity); store `EpochState` fields as `std::atomic<uint64_t>` with `memory_order_relaxed` inside the seqlock (or double-buffered immutable snapshots selected by an atomic index); and put `last_guest_ticks_` / `last_system_time_` on separate `alignas(128)` cache lines (updating monotonically only when needed on pause/scale transitions, not via CAS on every unpaused read!).

#### [H-7] `MmioRegistry` Lock-Free Bounds Visibility Race & Callback Use-After-Free
- **Anchors:** [mmio.h](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/memory/mmio.h#L55-L62), [mmio.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/memory/mmio.cc#L84-L145), [mmio.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/memory/mmio.cc#L156-L167)
- **Failure Scenario / Root Cause:**
  1. **Stale bounds race:** `UpdateBoundsLocked` writes `min_address_` and `max_address_` with `memory_order_relaxed`, then writes `range_count_` with `memory_order_release`. When a 2nd MMIO range is registered while `range_count_` is already `>= 1`, a concurrent reader in `MaybeMmioAddress()` can observe `range_count_ == 1` (previous release) alongside stale `min_address_`/`max_address_`, returning `false` so `Memory::Read/Write` dereferences `VM_PROT_NONE` → `SIGSEGV`.
  2. **Callback UAF:** `Read32`/`Write32` copy the `std::function` callback under `shared_lock`, release the lock, and invoke it; a concurrent `UnregisterRange()` followed by device teardown frees the captured `this` pointer while the callback is executing.
- **Recommended Fix:**
  Pack `[min_address_, max_address_]` into a single `std::atomic<uint64_t>` updated with `memory_order_release` (read with `memory_order_acquire`), or keep a fixed 64 KiB/4 KiB page bitmap for `0x7F000000..0x7FFFFFFF`. Hold a `std::shared_ptr` token (or RCU/reference-counted device handle) per registered range so `UnregisterRange()` waits for or safely extends the lifetime of in-flight MMIO callbacks.

#### [H-8] `AotRuntimeSymbols::FromBackend` Silently Swallows All Guest Traps via No-Op `XelloAotTrapFallback`
- **Anchors:** [aot_loader.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_loader.cc#L59-L60), [aot_loader.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_loader.cc#L174)
- **Failure Scenario / Root Cause:**
  `AotRuntimeSymbols::FromBackend` binds `syms.trap_dispatch_fn = &XelloAotTrapFallback`, an empty no-op function, instead of routing to `A64Backend`'s trap trampoline. Any AOT-compiled `tw`/`td`/`twi`/`tdi`/`DebugBreak` (`kTrap`/`kDebugBreak` when `!use_hardware_trap_instruction`) silently does nothing and exits the function, diverging from Tier-1 and hiding guest assertions/exceptions. (`XelloAotMmioRead32`/`Write32` also bypass `A64Backend`'s MMIO statistics counters.)
- **Recommended Fix:**
  Expose `A64Backend::TrapDispatchEntry()` (and MMIO counters) on `A64Backend` and wire `AotRuntimeSymbols::FromBackend` directly to them.

#### [H-9] `AotCacheManager` In-Flight Background Compile vs SMC Invalidation Race & `FlushCacheToDisk` Dirty-Flag Clear Race
- **Anchors:** [aot_cache_manager.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_cache_manager.cc#L285-L351), [aot_cache_manager.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_cache_manager.cc#L417-L427), [aot_loader.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_loader.cc#L577-L590)
- **Failure Scenario / Root Cause:**
  1. **Stale SMC code persisted to `.xlaot`:** `InvalidateGuestRange` does not cancel or tag in-flight jobs in `WorkerLoop` or queued items in `compile_queue_`. If the Efficiency-core worker is compiling function `F` when guest SMC overwrites `F`, `WorkerLoop` finishes and calls `StageCompiledFunction(stale_F)` *after* `InvalidateGuestRange`, persisting stale machine code into the on-disk `.xlaot` archive for the next boot!
  2. **Lost staged functions on flush:** `FlushCacheToDisk()` copies `staged_archive_` under mutex, releases the mutex to write to disk, and then unconditionally sets `archive_dirty_ = false` (L307). Any functions staged by `WorkerLoop` during disk I/O have their dirty flag wiped and are silently dropped on `Shutdown()`.
  3. **Code-cache pollution:** `AotLoader::InvalidateGuestRange` (L577) calls `code_cache.RegisterGuestEntry(fn_addr, 4U, resolve_thunk, nullptr)`, appending duplicate/stale `resolve_thunk` entries into `page_to_guest_entries_` instead of calling `code_cache.InvalidateGuestRange()`.
- **Recommended Fix:**
  Maintain a monotonic `smc_epoch_` (checked before `StageCompiledFunction`) and a `staged_generation_` counter (`archive_dirty_` cleared only when `staged_generation_ == flushed_generation_`). Have `AotLoader::InvalidateGuestRange` delegate slot resets to a dedicated `A64CodeCache::ResetGuestEntryToResolve(fn_addr)` without mutating `page_to_guest_entries_` as a fake compiled function.

#### [H-10] `MemorySequenceCombinationPass` Pattern B Deletes Pure Instructions in `b2` Without Checking Live Uses, and Pattern A Never Fires on Big-Endian PPC
- **Anchors:** [memory_sequence_combination_pass.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/hir/passes/memory_sequence_combination_pass.cc#L299-L301), [memory_sequence_combination_pass.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/hir/passes/memory_sequence_combination_pass.cc#L383-L440)
- **Failure Scenario / Root Cause:**
  1. Pattern B (`kAtomicCompareExchange`) checks `!HasSideEffectsBetween(b2_first, b2_term)` and then calls `module.RemoveBlock(b2)` (L436). Any pure non-side-effecting instruction in `b2` whose result is still referenced in the exit block (e.g., an address computation or promoted value) is deleted along with `b2`, leaving dangling SSA uses.
  2. Pattern A (`kAtomicAdd`) gates on `!ll_be` (L300), so it is completely dead on big-endian Xbox 360 PowerPC `lwarx`/`stwcx.` code even though `A64Emitter` and `AotRelocatableEmitter` both implement big-endian `kAtomicAdd`!
- **Recommended Fix:**
  Verify every non-matched instruction in `b2` has zero uses outside `b2` before removing `b2`, and enable Pattern A for `ll_be == true` (once `ReservationTable` + `FEAT_LSE` coherence in C-12 is fixed).

#### [H-11] `A64Backend::LookupOrCompile` Duplicate-Compile Race Exhausting Non-Evicting `MAP_JIT` Pool
- **Anchors:** [a64_backend.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_backend.cc#L158-L222)
- **Failure Scenario / Root Cause:**
  `LookupOrCompile` drops `compile_mutex_` between checking `indirection_table_` and compiling, or serializes full HIR translation under a single global `compile_mutex_`. Concurrent misses on the same cold function (`CompileHIR` called directly or multiple threads racing into `ResolveFunctionTrampoline`) compile duplicate copies into the bump-allocated, non-evicting 64 MiB `MAP_JIT` arena, leaking executable pool capacity permanently.
- **Recommended Fix:**
  Add a per-function in-flight compile table (deduplicating concurrent misses on the same `guest_addr` via a condition variable while allowing different functions to translate HIR in parallel, taking `compile_mutex_` only during final `A64CodeCache::CommitCode`).

---

### MEDIUM

#### [M-1] `VirtualHeap` 16 KiB Protection Union Silently Disables `protect_zero_` Null-Page Guard
- **Anchors:** [heap.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/memory/heap.cc#L116-L143), [heap.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/memory/heap.cc#L426-L440)
- **Failure Scenario / Root Cause:**
  When `protect_zero_ == true`, guest page 0 (`0x0000..0x0FFF`) is `kNoAccess`, but allocating `0x1000..0x1FFF` computes the 16 KiB host-page union (`kReadWrite`) and calls `mach_vm_protect` for `0x0000..0x3FFF` as `VM_PROT_READ|VM_PROT_WRITE`, silently disabling hardware null-pointer trapping on `0x0000..0x0FFF`. Likewise, `CommitAllocationLocked` (L434) temporarily raises a shared 16 KiB host page to `RW` while zeroing/scribbling even when sibling 4 KiB pages are `kReadOnly`, and discards `mach_vm_protect` return codes.
- **Recommended Fix:**
  Reserve the entire first 16 KiB (`0x0000..0x3FFF`) when `protect_zero_ == true`, check `mach_vm_protect` return status, and document/guard mixed-access 16 KiB host-page writes.

#### [M-2] `PhysicalHeap::AllocateAt` Rejects Valid `0xE0000000` Wrap Ranges & `Deallocate` Truncates Unaligned Interior Addresses
- **Anchors:** [heap.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/memory/heap.cc#L627-L686)
- **Failure Scenario / Root Cause:**
  `PhysicalHeap::AllocateAt` (L642) rejects `0xFFFFE000` with `size = 0x2000` (`first_phys_page = 131071`, `page_count = 2` fails `131071 > 131072 - 2`) despite the `0xE0000000` `+0x1000` mapping wrapping cleanly across the 16 KiB guard tail. `PhysicalHeap::Deallocate` (L679–685) truncates `guest_address >> 12`, freeing an allocation even when given an unaligned interior offset inside page 0 (inconsistent with `VirtualHeap::Deallocate`).
- **Recommended Fix:**
  Require `(guest_address & 0xFFFU) == 0U` in `PhysicalHeap::Deallocate`, and handle `0xE0000000` wraparound explicitly if 4 KiB-shifted allocations span `0xFFFFF000`.

#### [M-3] `Memory::Read<T>` / `Write<T>` Missing `initialized_` Guard & Non-32-Bit MMIO Bypass
- **Anchors:** [memory.h](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/memory/memory.h#L117-L147)
- **Failure Scenario / Root Cause:**
  `Read<T>` and `Write<T>` do not assert/check `virtual_membase_ != nullptr`, and only dispatch `mmio_registry_` when `sizeof(T) == 4U`. Any 8/16/64-bit read/write to `0x7Fxxxxxx` (in both C++ helpers and JIT/AOT `kLoad`/`kStore`) bypasses MMIO dispatch and hits `VM_PROT_NONE` (`SIGSEGV`).
- **Recommended Fix:**
  Add `assert(virtual_membase_ != nullptr)` in `Read`/`Write` and support sub-word / 64-bit MMIO forwarding (splitting 64-bit into two 32-bit MMIO ops and masking 8/16-bit accesses).

#### [M-4] Single-Precision PPC FPU Ops Pre-Convert Inputs to `f32` (Double-Rounding) & Omit `FPSCR`/`CR1` Status Updates
- **Anchors:** [ppc_emit_fpu.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/ppc/ppc_emit_fpu.cc#L80-L131)
- **Failure Scenario / Root Cause:**
  `fadds`, `fsubs`, `fmuls`, `fdivs`, `fmadds`, `fmsubs`, `fnmadds`, `fnmsubs` narrow their `f64` register inputs to `f32` *before* performing arithmetic. PowerPC ISA 2.02 computes the operation in full `f64` precision (using the `f64` contents of `frA`/`frB`/`frC`) and rounds only the final result to single precision (stored back as `f64`). Pre-converting operands introduces double-rounding errors and premature overflow/underflow to `Inf`/`0`. Additionally, `fcmpu`/`fcmpo` and `.`-form FP ops never update `FPSCR` FX/FEX/VX/OX bits read by `CR1`.
- **Recommended Fix:**
  Compute single-precision FPU arithmetic in `f64`, then round the result via `kConvert(f64 -> f32)` + `kConvert(f32 -> f64)` (matching `frsp`).

#### [M-5] `EmitVsum2Sws` / `EmitVsumSws` / `EmitVsum4` / `EmitVmsumHalfs` Perform Intermediate Saturation Instead of Exact Wide Sum
- **Anchors:** [ppc_emit_vmx128.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/ppc/ppc_emit_vmx128.cc#L359), [ppc_emit_vmx128.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/ppc/ppc_emit_vmx128.cc#L374-L427)
- **Failure Scenario / Root Cause:**
  Chaining multiple 32-bit saturating adds (`sat(sat(a + b) + c)`) produces wrong results when `a + b` saturates to `INT32_MAX` and `c < 0` (exact 34-bit sum does not overflow, whereas intermediate saturation yields `INT32_MAX + c`). Also `VSCR.SAT` is never set by saturating VMX instructions.
- **Recommended Fix:**
  Accumulate in 64-bit signed lanes (`SADDL`/`SADDW` or 64-bit `kVecAdd`) and saturate once at the final narrowing step (`SQXTN`).

#### [M-6] `RunLoopInvariantCodeMotion` Only Checks Header Entries — Unsound on Irreducible Side-Entry Loops
- **Anchors:** [aot_compiler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_compiler.cc#L1147-L1162)
- **Failure Scenario / Root Cause:**
  `RunLoopInvariantCodeMotion` verifies `header` has a single outside predecessor (`preheader`), but never checks whether any *other* block `lb != header` in `loop_blocks` has an incoming edge from outside `loop_blocks`. On an irreducible loop with a side-entry into `lb`, `preheader` does not dominate `lb`, yet LICM hoists `lb`'s instructions into `preheader`—leaving uses in `lb` reading uninitialized registers on the side-entry path.
- **Recommended Fix:**
  Reject the loop if any block `lb != header` in `loop_blocks` has a predecessor outside `loop_blocks` (or verify `preheader->Dominates(lb)` for every `lb` before hoisting from `lb`).

#### [M-7] `logging.cc` `AddLogSink` Vector Reallocation Race & Global Mutex on Every Enabled Log Call
- **Anchors:** [logging.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/base/logging.cc#L306-L310), [logging.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/base/logging.cc#L338-L354)
- **Failure Scenario / Root Cause:**
  `AddLogSink` calls `logger->sinks().push_back(sink)` under `state.mutex` while concurrent `LogRaw` calls iterate `logger->sinks()` *without* holding `state.mutex`—a vector reallocation data race / UAF. Additionally, `GetLogger()` acquires global `state.mutex` on every enabled log line.
- **Recommended Fix:**
  Store immutable `std::shared_ptr<spdlog::logger>` slots updated atomically via copy-on-write on `AddLogSink` (creating a new logger with the extended sink list and swapping it in), eliminating both the race and the per-log global mutex.

#### [M-8] `CVarRegistry::Get<T>()` Called Inside `CompilerOptions::FromCVars()` on Every JIT Compile & `ResetToDefault()` Skips Callbacks
- **Anchors:** [cvar.h](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/base/cvar.h#L281-L287), [cvar.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/base/cvar.cc#L247-L252), [cvar.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/base/cvar.cc#L492-L501), [hir_pass.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/hir/hir_pass.cc#L25-L32)
- **Failure Scenario / Root Cause:**
  `CompilerOptions::FromCVars()` calls `CVarRegistry::Instance().Get<bool>(...)`, which heap-allocates a normalized `std::string`, locks both the registry mutex and the entry mutex, and copies a full `CVarSnapshot` on every JIT function compile. Independently, `CVarEntry::ResetToDefault()` (L247–252) mutates the value without firing registered change callbacks.
- **Recommended Fix:**
  Hold a cached `CVar<bool>` handle (lock-free `memory_order_relaxed` read) in `hir_pass.cc` instead of string lookup via `CVarRegistry::Get`, and invoke callbacks inside `CVarEntry::ResetToDefault()` when the value changes.

---

### ARCHITECTURAL REWORK

#### [AR-1] Unify Tier-1 (`xello-cpu-a64`) and Tier-2 (`xello-cpu-aot`) ARM64 Emitters (Delete ~4,350 Lines of Duplicated Codegen)
- **Anchors:** [aot_compiler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_compiler.cc#L1521-L5868) vs `src/cpu/a64/{a64_emitter.cc, a64_seq_*.cc}`
- **Problem:**
  `aot_compiler.cc` (6,133 LOC) contains a copy-pasted, silently diverged 4,350-line reimplementation of the entire ARM64 backend. This duplication has already produced **6 verified Tier-1 ↔ Tier-2 correctness divergences** (C-1, C-7, C-8, 8/16-bit `kRotateLeft`, `ERR_ILLEGAL_CONST_RANGE` crashes, trap swallowing) and forces every future ARM64 fix (`STLRB`, tail-call `BR`, stack probe, `x16` carry fix, MMIO refactoring) to be implemented and tested twice.
- **Target Architecture:**
  Parameterize `A64Emitter` with a lightweight `EmitPolicy` (`DirectPointerPolicy` for Tier-1 JIT vs `RelocationPolicy` + `PromotionTable` for Tier-2 AOT). Keep `xello-cpu-aot` focused strictly on Tier-2 HIR optimization passes, `PromotionPlan`, `.xlaot` serialization, and `AotCacheManager`/`AotLoader` lifecycle.

#### [AR-2] Replace Inline Per-Instruction MMIO Slow-Path Bloat With Trap-Based (`VM_PROT_NONE`) or Shared Out-of-Line Cold Stubs
- **Anchors:** [a64_seq_mem.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_seq_mem.cc#L200-L214), [a64_seq_mem.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_seq_mem.cc#L294-L345), [a64_seq_mem.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_seq_mem.cc#L430-L458), [aot_compiler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/aot/aot_compiler.cc#L5065-L5315)
- **Problem:**
  Every single 32-bit `kLoad` and `kStore`—including ordinary stack `lwz`/`stw` tagged `kKnownVirtualLow`!—currently emits an inline `0x7Fxxxxxx` branch **plus an inline 30–120 instruction cold stub** (`EmitSaveLiveRegs` + `BLR` + `EmitRestoreLiveRegs`) right in the middle of the hot instruction stream. This bloats JIT/AOT code size by ~10–30x, thrashes Apple Silicon L1I cache, breaks branch-predictor density, and rapidly exhausts the non-evicting 64 MiB `MAP_JIT` pool on retail titles.
- **Target Architecture:**
  Because `0x7F000000..0x7FFFFFFF` is already mapped `VM_PROT_NONE` in `virtual_membase_`, move MMIO dispatch either to (a) a cold out-of-line section at the end of each function gated out whenever `kKnownVirtualLow` excludes `0x7Fxxxxxx`, or (b) hardware `VM_PROT_NONE` trap-and-patch / exception-assisted MMIO dispatch (zero inline instructions on normal loads/stores, automatically supporting 8/16/32/64-bit MMIO!).

#### [AR-3] Move `GuestAllocator` Metadata Out-of-Band (Zero Host Pointers in Guest RAM)
- **Anchors:** [guest_allocator.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/memory/guest_allocator.cc#L77-L232)
- **Problem:**
  Embedding TLSF headers inside guest-writable memory is fundamentally unsafe for an emulator (C-9) and breaks `64 KiB` alignment congruence on 16 KiB-page macOS hosts.
- **Target Architecture:**
  Implement a clean host-side segregated-fit / red-black or TLSF-over-handle allocator where all node/free-list metadata resides in host C++ memory (`std::vector`/pool), keyed strictly by 32-bit guest offsets. Guarantees zero guest-to-host pointer corruption, native `64 KiB` alignment with zero wasted padding, and $O(1)$ invalid-free detection.

#### [AR-4] Coherent Multi-Consumer `DirtyTracker` + End-to-End SMC Pipeline
- **Anchors:** [dirty_tracker.h](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/memory/dirty_tracker.h#L198-L287), [a64_code_cache.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_code_cache.cc#L378-L479), [a64_exception_handler.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/cpu/a64/a64_exception_handler.cc#L185-L265)
- **Problem:**
  Today `DirtyTracker` has a single destructive `SWPALB` consumer byte, JIT/AOT emit relaxed `STRB WZR` (C-6), `ShadowPageTable` has RMW races (C-10), `A64CodeCache` has SMC registration races (C-14), `icbi` is a no-op (H-5), and `SetSmcFaultHandler` has zero callers.
- **Target Architecture:**
  1. Emit store-release (`STLRB WZR` or `DMB ISHST + STRB WZR`) on physical-mirror stores.
  2. Keep `DirtyTracker`'s 128 KiB byte table strictly single-producer-mark / **single-sweeper-consume** (e.g., a central `DirtyPageEpoch` sweeper increments a per-page 32-bit dirty generation counter in host RAM whenever it consumes a `0` byte via `SWPALB`, allowing arbitrarily many GPU textures, vertex buffers, and SMC validators to compare their last-seen generation non-destructively!).
  3. Wire `icbi` + write-protected virtual-RAM SMC faults cleanly through atomic `ShadowPageTable` CAS + `A64CodeCache`/`AotCacheManager` generation-checked invalidation.

---

## 3. Verified Invariants (Cleared — No Issues Found)

The following high-risk invariants were explicitly verified against source lines and cleared:
- **`physical_ram_backing_rw_` never `mprotect`ed:** Verified in [memory.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/memory/memory.cc) and [heap.cc](file:///Users/patricedery/Coding%20projects/x-metal/src/memory/heap.cc) — `mach_vm_protect` is called only on `virtual_membase_` (`< 0xA0000000`), never on `physical_ram_backing_rw_` or `PhysicalHeap`, preserving zero-copy Metal 4.1 `MTLBuffer` safety.
- **`0xA`/`0xC` `mach_vm_remap` aliasing & `0xE` `+0x1000` guard tail:** `4 GiB + 16 KiB` `virtual_membase_` with 4 KiB-shifted `0xE0000000` guard page is correctly wired.
- **`PPCContext` 128 B alignment & layout:** [ppc_context.h](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/cpu/ppc/ppc_context.h) enforces `alignas(128)` with `static_assert` checks on `reserve_addr`, `f`, and `v` cache-line boundaries.
- **Zero `x18` register usage:** Enforced by allocatable masks (`0x1F00FFFFU`), `XRegFor`/`WRegFor` assertions, and post-emit `AuditArm64Instructions` across both Tier-1 and Tier-2.
- **`HostToGuestThunk` callee-saved registers & 16 B SP alignment:** Preserves `x19`–`x28` and `d8`–`d15` with 16 B-aligned stack frames across helper `BLR` calls.
- **Tier-1 `FEAT_FRINTTS` lowering, `rlwinm` wraparound, `ComputeSignedAddOverflow64`, and `kAnd` `< 0xA0000000` mask proof:** All mathematically verified against PowerPC 2.02 and ARMv8.5-A specs.

---

## 4. Pre-Sprint-2 Must-Fix Shortlist

Land these **6 highest-leverage foundation fixes** before scaling into retail game bring-up and Sprint #3 CPU optimizations:

1. **Fix `RegisterAllocationPass` Spill-Slot Aliasing & Irreducible-Loop Liveness (`C-3`) + `x16` Carry-Spill Clobber (`C-7`):** Eliminates the worst silent codegen corruption bugs affecting both Tier-1 and Tier-2 immediately.
2. **Fix Tier-2 Tail-Call Return-Value Clobbering (`C-1`), True Tail-Call `BR`/`B` Teardown (`C-2`), and `RunGlobalContextOptimization` Soundness (`C-4`):** Prevents guaranteed return-value corruption, stack-overflow crashes, and dangling-SSA miscompilations in retail binaries.
3. **Unify Tier-1 & Tier-2 ARM64 Emitters (`AR-1` + `C-8` + `C-13`):** Eliminates ~4,350 lines of duplicated codegen, automatically fixing Tier-2 `FEAT_FRINTTS` saturation, `temp_vec_base_` corruption, 8/16-bit `kRotateLeft`, and adding Darwin 16 KiB stack probing once for both tiers.
4. **Harden Memory & Synchronization Ordering (`C-5`, `C-6`, `C-10`, `C-12`):** Add `STLRB`/`DMB ISHST` to physical-mirror dirty marking, fix `kKnownVirtualLow`/`kKnownPhysicalDirect` interval bounds, make `ShadowPageTable` updates atomic CAS, and unify `ReservationTable` epoch tracking with `PPCContext` & `FEAT_LSE`.
5. **Fix `A64ExceptionHandler` Signal-Safety & AOT Bounds (`C-11`) + `AotLoader`/`AotFormat` Memory Safety (`C-14`):** Eliminates `siglongjmp` lock/W^X deadlocks, Darwin TLV signal UB, AOT `SIGTRAP` blindness, the 32-bit relocation heap overflow, and `.xlaot` OOM DoS.
6. **Fix `HostToGuestThunk` `FPCR` Hygiene (`H-2`), `mtfsf*`/`mtvscr` `FPCR` Sync (`H-1`), 32-Bit `CTR` Branch Test (`H-3`), and Move `GuestAllocator` Out-of-Band (`C-9` / `AR-3`):** Closes remaining PowerPC ISA correctness gaps and removes guest-writable host pointers before retail title testing.
