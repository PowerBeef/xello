# Xello Graphics Stack — Adversarial Architectural & Code-Quality Audit

> **Scope:** `xello-gpu-common`, `xello-gpu-ucode`, `xello-gpu-metal4`, and `shaders/` (`62,150` total LOC across `include/xello/gpu/**`, `src/gpu/**`, `shaders/**`, `tests/unit/gpu/**`).  
> **Baseline:** Pure Metal 4.1 (`MTLLanguageVersion4_1`, `MTL4*`, `MTLGPUFamilyApple9`+ / `MTLGPUFamilyMetal4`, macOS `27.2.1`, `MacOSX27.2.sdk`).  
> **Non-Duplication Note:** Known Xbox 360 D3D9 feature gaps (`D3D9-GAP-01..14`) already catalogued in [xbox360-d3d9-to-metal41.md](file:///Users/patricedery/Coding%20projects/x-metal/docs/research/xbox360-d3d9-to-metal41.md) are intentionally excluded except where they intersect structural bugs or Metal 4.1 safety defects in existing code.

---

## 1. Executive Verdict per Subsystem

| Subsystem | Footprint (src + hdr) | Readiness Verdict | Summary Assessment |
| :--- | :--- | :--- | :--- |
| **`xello-gpu-common`** | ~3.5k LOC (`command_processor.cc` 1,522 LOC) | **CONDITIONAL PASS — Fix Sync & Flush Hazards Before Sprint #2** | Ring-buffer modular wraparound and 20e4/7e3/tiling math are clean and well-tested, **but** `RegisterFile` is completely unsynchronized against concurrent guest CPU MMIO vs CP worker access, `PM4_WAIT_REG_MEM` / `PM4_SET_PREDICATION` / `PM4_COND_EXEC` read guest RAM without flushing uncommitted Metal 4 command buffers (deadlocking on GPU-signaled fences), and `PM4_INDIRECT_BUFFER` heap-allocates up to 4 MiB per call with no total-packet cycle budget. |
| **`xello-gpu-ucode`** | ~7.4k LOC (`msl4_emitter.cc` 3,096 LOC) | **HIGH RISK — Correctness Bugs Will Miscompile Real Retail Shaders** | Bit-level decode/encode and Xenos safe-math (`0 * Inf == 0`) are solid, **but** `ucode_analyzer.cc` silently drops backward/loop-exit `kCondJmp` (`break`/`while`), mis-lowers `kExecEnd` inside branches (falls through), invalidly merges non-`Clean` `kCondExecPred` into `if/else`, and corrupts `interpolator_mask` on partial writes or subroutine reads. `ucode_ir.cc` constant folding zeroes live lanes of cross-lane ALU ops (`max4`/`cube`/`dp2add`/`maxa`), and `msl4_emitter.cc` has multiple semantic bugs (`setp_*_push` `.w` vs `.x` mismatch, `use_register_lod` adding `src.w`, single `sys.edram_format_flags` shared across all 4 MRTs, `memexport` 32-bit multiply overflow, 64-GPR hard cap). |
| **`xello-gpu-metal4`** | ~20.8k LOC (`mesh_pipeline.mm` 3,522, `metal4_graphics_system.mm` 3,376, `edram_manager.mm` 2,784, `metalfx_presenter.mm` 2,632, `pipeline_cache.mm` 2,351, `edram_rov.mm` 2,028) | **NOT PRODUCTION-SAFE — Multiple CRITICAL Metal 4.1 UAF, Barrier, Residency & Lifecycle Defects** | Ambitious pure-`MTL4*` foundation, **but** suffers systemic GPU lifetime hazards (no fence-deferred retirement for `MTLResidencySet` removals, `MTLTextureViewPool` slots, staging-buffer reallocations, `TextureCache`/`EdramManager` evictions, or `MetalFX` scalers), a broken `Metal4BarrierTracker` stage-mask erasure model, an async CPU-CRC32 stale-texture bug after GPU resolves/memexports, `MTLStorageModeMemoryless` frame loss on mid-frame pass breaks, the known `0xDEADBEEF` `MTL4Archive` SIGSEGV root cause, a `Metal4DisplayLink` delegate UAF, and 6 isolated `MTL4Compiler` instances duplicating 2,591 LOC of inline MSL. |
| **`shaders/`** | ~6.9k LOC (`edram_rov_om.metal` 2,679, `tess_patch_mesh.metal` 1,246, `edram_tile_resolve.metal` 872) | **MEDIUM RISK — Active Header Drift & Inline MSL Duplication** | Math kernels (7e3, 20e4, PWL, 32×32/32×16×4 tiling, CTX1/DXT3A) are high-precision and bounds-masked to 512 MiB UMA. **However**, `edram_rov_types.h` has **already drifted** from `edram_rov_om.metal` (missing `poly_offset_*` fields/flags), `edram_rov_om.metal` Imageblock kernels ignore `window_offset` in tile addressing while `EdramRovEngine` enables Imageblock with non-zero `window_offset`, and 435 LOC of inline ROV MSL in `msl4_emitter.cc` diverges in both struct layout (`112 B` vs `256 B`) and format rounding/clamping from `edram_rov_om.metal`. |

---

## 2. Ranked Findings

### CRITICAL Findings

#### CRIT-01 — Root Cause of `shader_archive_test.mm:643` Corrupt `0xDEADBEEF` Archive SIGSEGV (`FIX BEFORE SPRINT #2`)
- **Anchors:**
  - [pipeline_cache.mm#L675-L722](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/pipeline_cache.mm#L675-L722) (`InspectShaderArchiveFile`)
  - [pipeline_cache.mm#L351-L361](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/pipeline_cache.mm#L351-L361) (`[device newArchiveWithURL:url error:&arch_err]`)
  - [shader_archive_test.mm#L636-L654](file:///Users/patricedery/Coding%20projects/x-metal/tests/unit/gpu/metal4/shader_archive_test.mm#L636-L654)
- **Concrete Failure Mode:** `InspectShaderArchiveFile` checks an allowlist (`is_mtl_prefix || is_known_binary_magic`, L694–L705) and returns `kValidCandidate`, then rejects all-printable-ASCII files (L707–L719), and then **unconditionally falls through to `return ArchiveHeaderStatus::kValidCandidate;` on line 721**. That fallthrough renders the magic-byte allowlist dead code. Any non-ASCII corrupt or truncated disk cache (including the test's 4,096-byte `0xDEADBEEF` pattern) bypasses validation and is passed directly to macOS 27.2.1 `[MTLDevice newArchiveWithURL:error:]`, which dereferences unvalidated archive offsets internally and crashes the process with `SIGSEGV`.
- **Rework Recommendation:**
  1. Invert `InspectShaderArchiveFile` into a **strict magic allowlist** derived from an actual `MTL4PipelineDataSetSerializer` output on macOS 27 (reject anything whose magic bytes do not match).
  2. Write a tiny atomic sidecar manifest (`<archive>.xmeta`) containing `{magic, schema_version, file_size, crc32c_or_sha256, metal_gpu_family, macos_build_version}` alongside every `FlushTitleArchive()`. Verify exact size, checksum, GPU family, and OS build **before** ever calling `newArchiveWithURL:`; on mismatch or missing sidecar, quarantine/unlink the stale `.mtl4archive` cleanly and rebuild. (Header-only checks cannot prevent driver crashes from mid-file bit-rot or OS-upgrade ABI shifts.)

---

#### CRIT-02 — Systemic GPU Use-After-Free & Immediate Non-Residency Across `Metal4Context`, `TextureCache`, `EdramManager`, and `MetalFxPresenter` (`FIX BEFORE SPRINT #2`)
- **Anchors:**
  - [metal4_context.mm#L227-L233](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_context.mm#L227-L233) (`FreePersistentViewSlot` immediate reuse)
  - [metal4_context.mm#L258-L268](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_context.mm#L258-L268) (`RemoveResidentAllocation` immediate `removeAllocation:` + `commit`)
  - [texture_cache.mm#L398-L422](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/texture_cache.mm#L398-L422) (`EnsureStagingBuffer` immediate release on growth)
  - [texture_cache.mm#L573-L627](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/texture_cache.mm#L573-L627) (`EvictToBudgetInternal` self-deadlock + UAF)
  - [texture_cache.mm#L997-L1005](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/texture_cache.mm#L997-L1005), [L1236](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/texture_cache.mm#L1236), [L1367](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/texture_cache.mm#L1367)
  - [edram_manager.mm#L785-L808](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/edram_manager.mm#L785-L808), [L1322-L1353](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/edram_manager.mm#L1322-L1353), [L1544-L1578](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/edram_manager.mm#L1544-L1578)
  - [metalfx_presenter.mm#L1161](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metalfx_presenter.mm#L1161), [L1221](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metalfx_presenter.mm#L1221), [L1272](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metalfx_presenter.mm#L1272)
  - SDK Ground Truth: `MTLResidencySet.h:134` — committing a residency set after `removeAllocation:` makes the allocation **non-resident immediately** for in-flight GPU work!
- **Concrete Failure Modes:**
  1. **`TextureCache` mid-frame self-deadlock + GPU page fault:** Active textures are stamped with `last_used_fence = LastSubmittedFenceValue() + 1U` (the **uncommitted** current frame). When the cache exceeds budget mid-frame (e.g., binding texture #12 of a 16-texture draw), `EvictToBudgetInternal` only protects `&key` (not textures #0–#11 already bound in `fs_tbl`!) and calls `(void)context->WaitForFence(candidate->second.last_used_fence, 2000U)` (`texture_cache.mm:608`). Waiting on an uncommitted fence **stalls for 2,000 ms**, ignores the `false` timeout return, and immediately executes `RemoveResidentAllocation`, `FreePersistentViewSlot` (overwriting an active `MTLTextureViewPool` descriptor in flight!), and `textures.erase(candidate)` -> AGX GPU MMU page fault / device hang.
  2. **`EdramManager::EvictSurfacesIfNeeded` (`edram_manager.mm:1322-1353`):** `CachedEdramSurface` has **no `last_used_fence` field at all**; any surface not currently bound as an active RT/DS is immediately evicted, removed from residency, and destroyed while frames `N-1` / `N-2` are still executing on the GPU.
  3. **Staging-buffer growth UAFs (`texture_cache.mm:398`, `edram_manager.mm:785`, `edram_manager.mm:1544`):** Growing `linear_staging_buf`, `color_staging_buf`, or `depth_staging_buf`/`stencil_staging_buf` immediately removes the old buffer from residency and assigns `= nil`, freeing it while earlier blits/dispatches in the **same** or prior in-flight command buffers still reference its GPU VA.
  4. **`MetalFxPresenter` scaler replacement (`metalfx_presenter.mm:1161, 1221, 1272`):** Dynamic resolution / config changes release the active `MTL4FXSpatialScaler`/`TemporalScaler`/`FrameInterpolator` immediately without waiting for prior GPU frames referencing them to finish.
- **Rework Recommendation:**
  - Add a centralized **fence-tagged `DeferredRetirementQueue`** owned by `Metal4Context` (drained inside `BeginFrame()` after `WaitForFence(slot_fences[slot])` and in `WaitForIdle()`/`Shutdown()`):
    - `RetireAllocation(id<MTLAllocation> alloc)` (retains strong ref + defers `removeAllocation:` until `last_submitted_fence + 1` completes).
    - `RetirePersistentViewSlot(std::uint32_t slot)` (returns slot to freelist only after GPU retirement).
    - `RetireObject(id obj)` (for `MTL4FX*` scalers and pipelines).
  - Batch `[residency_set commit]` once per `Metal4Context::EndFrame()` (before `[queue commit:]`) instead of committing synchronously on every texture/buffer allocation/removal.
  - In `TextureCache::EvictToBudgetInternal`, **never** evict entries with `last_used_fence > LastSubmittedFenceValue()` (in-current-frame), and protect all currently bound draw slots (`protected_keys` span); allow soft budget overrun within a single frame and retire eligible entries asynchronously via `RetireAllocation`.

---

#### CRIT-03 — `Metal4BarrierTracker` Multi-Stage Mask Erasure, Missing Intra-Pass `MEMEXPORT` Barrier, and Staging Buffer WAR Races (`FIX BEFORE SPRINT #2`)
- **Anchors:**
  - [metal4_barrier_tracker.mm#L85-L115](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_barrier_tracker.mm#L85-L115) (`PlanReadBarrier`)
  - [metal4_barrier_tracker.mm#L130-L152](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_barrier_tracker.mm#L130-L152) (`PlanProducerBarrier`)
  - [metal4_graphics_system.mm#L2507-L2523](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_graphics_system.mm#L2507-L2523) (post-draw `MEMEXPORT` barrier)
  - [texture_cache.mm#L732-L736](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/texture_cache.mm#L732-L736) (BC untile staging WAR)
  - [edram_manager.mm#L1133-L1205](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/edram_manager.mm#L1133-L1205) (MRT Tier-B→Tier-A unpack `color_staging_buf` WAR)
  - [edram_manager.mm#L2253-L2320](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/edram_manager.mm#L2253-L2320) (back-to-back depth resolve staging WAR)
  - [edram_manager.mm#L2726-L2734](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/edram_manager.mm#L2726-L2734) (`DispatchEdramTileColorResolve` barrier skipped if `barrier_tracker == nullptr`)
  - SDK Ground Truth: `MTL4CommandEncoder.h:76-90` (`barrierAfterStages:beforeQueueStages:` synchronizes **subsequent encoders**, NOT subsequent draws in the same render encoder; intra-encoder sync requires `barrierAfterStages:beforeStages:`).
- **Concrete Failure Modes:**
  1. **Consumer stage-mask erasure:** When compute untiles `kGuestRam` or `kTextureCache`, `queue_dirty_stages = kDispatch`. If the next render encoder first requests `PlanReadBarrier(kGuestRam, kFragment, false)`, line 112 unconditionally sets `state.queue_dirty_stages = GpuStage::kNone`. Any subsequent `kVertex`, `kObject`, `kMesh`, or `kDispatch` reader (or an aliased reader with `aliased_read = true`) sees `kNone` and emits **no barrier and no `MTL4VisibilityOptionResourceAlias`** -> stale cache lines / corrupted vertices or textures! Likewise, Priority 1 (`L85-L104`) returns early after clearing `encoder_dirty_stages` without ever draining `queue_dirty_stages`, and `PlanProducerBarrier` (`L142-L149`) clears producer dirty bits globally even though it only protected `before_queue_stages`.
  2. **Intra-pass `MEMEXPORT` race (`metal4_graphics_system.mm:2507-2523`):** A vertex shader `MEMEXPORT` draw (e.g., GPU skinning) emits `PlanProducerBarrier` (`barrierAfterStages:beforeQueueStages:`), which per Metal 4.1 only blocks **later encoders**. Because `RenderPassConfigMatchesActive` does not split passes on `raster_enabled` / `MEMEXPORT`, a following consumer draw in the **same** render pass executing `vfetch` from `guestRAMBuffer` runs concurrently with the `MEMEXPORT` scatter-writes -> intermittent vertex explosion / corrupted skinning!
  3. **Shared staging buffer WAR races:**
     - `TextureCache::EncodeUploadEntry` (`texture_cache.mm:732-736`) omits the `Blit -> Dispatch` WAR barrier on the final mip/slice; uploading two BC textures in one compute encoder races texture 1's `copyFromBuffer:` against texture 2's `untile_blocks_pso` on the shared `linear_staging_buf`.
     - `EdramManager::UnpackRovToTierASurfaces` (`edram_manager.mm:1133-1205`) loops over RT0..RT3 reusing a single `color_staging_buf` with **no `Blit -> Dispatch` WAR barrier** between RT `i` and RT `i+1`.
     - Back-to-back `ResolveDepthToGuestRam` calls (`edram_manager.mm:2253-2320`) reuse `depth_staging_buf`/`stencil_staging_buf` without a `Dispatch -> Blit` WAR barrier between resolves.
- **Rework Recommendation:**
  - Refactor `Metal4BarrierTracker` to track **per-consumer-stage satisfied bitmasks** (e.g., `std::array<GpuStage, 7>` or `(dirty_producers, satisfied_consumers, satisfied_alias_consumers)`) so satisfying `kFragment` never erases pending visibility for `kVertex`/`kDispatch`/`kMesh`/`kBlit`, and an `aliased_read=true` always emits `MTL4VisibilityOptionResourceAlias` until satisfied for that stage.
  - For intra-pass `MEMEXPORT` in `metal4_graphics_system.mm`, emit an **intra-encoder** `[enc barrierAfterStages:prod beforeStages:MTLStageVertex|MTLStageFragment|MTLStageObject|MTLStageMesh visibilityOptions:MTL4VisibilityOptionDevice|MTL4VisibilityOptionResourceAlias]` (or force an encoder break for `EdramMode::kNop` memexport passes) in addition to marking `kGuestRam` queue-dirty.
  - Emit explicit `MTLStageBlit -> MTLStageDispatch` (or `MTLStageDispatch -> MTLStageBlit`) WAR barriers unconditionally whenever reusing `linear_staging_buf`, `color_staging_buf`, or `depth_staging_buf`, or sub-allocate staging regions per frame from the triple-buffered ring.

---

#### CRIT-04 — Transient `MTLTextureViewPool` Slot Corruption on Draw 1 & Pool Exhaustion (`FIX BEFORE SPRINT #2`)
- **Anchors:**
  - [metal4_graphics_system.mm#L2238-L2244](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_graphics_system.mm#L2238-L2244) (`BindTexturesBeforeRenderPassLocked` called **before** `EnsureRenderEncoderLocked`)
  - [metal4_graphics_system.mm#L2321](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_graphics_system.mm#L2321) (`BindRgbVFetchTextureBuffersLocked`)
  - [metal4_context.mm#L235-L245](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_context.mm#L235-L245) (`AllocateTransientViewSlot` — unlocked, no `frame_active` check)
  - [metal4_context.mm#L696-L705](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_context.mm#L696-L705) (`BeginFrame` resets `transient_view_slot_offset = 0U`)
  - [metal4_context.mm#L738-L763](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_context.mm#L738-L763) (`AllocateConstants` — no `frame_active` check)
  - [texture_cache.mm#L767](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/texture_cache.mm#L767), [L829](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/texture_cache.mm#L829) (1 transient view slot per mip × slice upload)
- **Concrete Failure Mode:**
  1. **Draw-1 slot clobbering & in-flight frame overwrite:** On the first draw of a frame (`frame_active == false`), `OnDraw` calls `BindTexturesBeforeRenderPassLocked()` (`L2239`) *before* `EnsureRenderEncoderLocked()` (`L2242`, which calls `EnsureFrameActiveLocked()` -> `BeginFrame()`). If all textures are cache hits (so no compute upload triggered `BeginFrame()`), any texture requiring a custom `minLOD`/swizzle calls `AllocateTransientViewSlot()` **before** `BeginFrame()` has waited on `slot_fences[current_frame_slot]` — mutating a live GPU frame's view pool slot! Worse, three lines later `BeginFrame()` runs and resets `transient_view_slot_offset = 0U` (`metal4_context.mm:700`), causing `BindRgbVFetchTextureBuffersLocked()` (`L2321`) or Draw 2 to allocate the **exact same pool indices** already written into `fs_tbl` for Draw 1, corrupting Draw 1's texture bindings!
  2. **Transient pool exhaustion:** With `4096` total slots (`1` reserved + `2047` persistent + `2048` split across 3 frames = **only `682` transient slots/frame**), uploading ~12 mipmapped cubemaps (12 × 6 × 10 = 720 views) or ~70 mipmapped 2D textures in a single loading/streaming frame exhausts the transient ring and causes `EncodeUploadEntry` to return `false`, leaving missing/black textures!
- **Rework Recommendation:**
  - Call `EnsureFrameActiveLocked()` at the **very top** of `OnDraw()` / `OnResolve()` before touching any view pool or constant allocator, and `assert(impl_->frame_active)` inside `AllocateTransientViewSlot()` and `AllocateConstants()` (plus guard `AllocateTransientViewSlot()` with `view_pool_mutex`).
  - Expand `MTLTextureViewPool` capacity (e.g., `16,384` slots: `4,096` persistent + `4,096` transient × 3 frames) and add a safe flush-and-advance fallback if transient slots ever saturate mid-frame.

---

#### CRIT-05 — Async GPU Resolve / `MEMEXPORT` → `TextureCache` CPU `FEAT_CRC32` Stale-Texture Bug (`FIX BEFORE SPRINT #2`)
- **Anchors:**
  - [edram_manager.mm#L2365-L2374](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/edram_manager.mm#L2365-L2374) (`ResolveDepthToGuestRam`), [L2737-L2745](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/edram_manager.mm#L2737-L2745) (`DispatchEdramTileColorResolve`)
  - [edram_rov.mm#L1681-L1690](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/edram_rov.mm#L1681-L1690), [L1784-L1792](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/edram_rov.mm#L1784-L1792)
  - [metal4_graphics_system.mm#L861-L872](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_graphics_system.mm#L861-L872), [L2524](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_graphics_system.mm#L2524)
  - [texture_cache.mm#L483-L527](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/texture_cache.mm#L483-L527) (`ValidateEntryNeedsUpload`)
- **Concrete Failure Mode:** Every GPU render-to-texture pass (shadow map, bloom, reflections, UI RT, `MEMEXPORT` procedural texture) marks the destination physical range dirty via `dirty_tracker().MarkRangeDirty(...)` **at command-encode time** — long before the GPU executes the resolve/memexport into `guestRAMBuffer`. When the very next draw in the same frame binds that resolved texture, `TextureCache::ValidateEntryNeedsUpload` atomically clears the dirty bits (`SWPALB 0->1`) and computes a **CPU `FEAT_CRC32`** over `guestRAMBuffer` (`texture_cache.mm:509-520`). Because the GPU has NOT written the new frame's pixels yet, the CPU hashes the **stale previous-frame bytes**, matches `new_base_crc == entry.base_crc32`, increments `crc_validated_skips`, and **skips re-uploading the texture entirely**! Even on frame 1 where CRCs differ, the CPU caches the *stale* CRC, causing frame 2 to desynchronize.
- **Rework Recommendation:**
  - Maintain a separate GPU-side dirty tracking table (e.g., `gpu_written_epoch` per 4 KiB page or interval map of `(phys_range, write_fence_value)`) updated on GPU resolve/`MEMEXPORT`.
  - In `TextureCache::ValidateEntryNeedsUpload`, whenever a texture's physical range overlaps any `gpu_written_epoch > entry.last_upload_gpu_epoch` (or `write_fence_value > completed_fence`): **bypass CPU CRC32 comparison completely** (never read `guestRAMBuffer` from CPU!), invalidate `entry.base_crc32_valid = false`, and unconditionally dispatch the GPU compute untile ordered strictly behind the resolve/`MEMEXPORT` via `Metal4BarrierTracker`!

---

#### CRIT-06 — `MTLStorageModeMemoryless` Frame Destruction on Pass Breaks, Silently Dropped Color Resolves & Missing Tier-B→Tier-A MSAA Unpack (`FIX BEFORE SPRINT #2`)
- **Anchors:**
  - [metal4_graphics_system.mm#L1124-L1125](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_graphics_system.mm#L1124-L1125) (`transient_color` / `transient_depth` forced memoryless whenever `msaa != k1X || !enable_readback_capture`)
  - [metal4_graphics_system.mm#L941](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_graphics_system.mm#L941) (mid-frame texture upload ends active render pass), [L2327](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_graphics_system.mm#L2327) (constant ring flush ends pass)
  - [metal4_graphics_system.mm#L2729-L2765](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_graphics_system.mm#L2729-L2765) (`OnResolve`: depth resolve closes render encoder -> color resolve silently dropped!)
  - [edram_manager.mm#L901](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/edram_manager.mm#L901) (`MaterializeTierASurfacesToRov` skips `MTLStorageModeMemoryless`), [L1096-L1137](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/edram_manager.mm#L1096-L1137), [L1207-L1209](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/edram_manager.mm#L1207-L1209) (`UnpackRovToTierASurfaces` skips `sampleCount != 1U`)
  - [metal4_graphics_system.mm#L266](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_graphics_system.mm#L266), [L801](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_graphics_system.mm#L801), [L1170](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_graphics_system.mm#L1170), [L2578](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_graphics_system.mm#L2578), [L2610](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_graphics_system.mm#L2610) (clamping `depth_base == 0` -> `1024U`)
- **Concrete Failure Modes:**
  1. **Destroyed framebuffer on any mid-frame pass split:** In default production mode (`enable_readback_capture == false`) or any 2×/4× MSAA render target, `EnsureRenderEncoderLocked` allocates `MTLStorageModeMemoryless` attachments (`MTLStoreActionDontCare`). Any mid-frame pass split — triggered routinely whenever a draw binds a newly dirtied/uncached texture (`L941`), flushes constants (`L2327`), resolves depth (`L2729`), or escalates Tier-A→Tier-B (`edram_manager.mm:901` skips memoryless textures!) — **permanently discards all previously drawn geometry and Z-buffer contents** in that eDRAM pass!
  2. **Silently dropped color resolves (`L2729-L2765`):** `OnResolve` executes `ResolveDepthToGuestRam` (which closes `active_render_encoder`) *before* `if (active_render_encoder != nil) DispatchEdramTileColorResolve(...)`. Whenever a guest resolves depth and color (or triggers a texture upload before resolving), `active_render_encoder` is `nil` and the color resolve + color clear is **silently skipped**!
  3. **MSAA Tier-B→Tier-A corruption (`edram_manager.mm:1098, 1136, 1209`):** `UnpackRovToTierASurfaces` skips all textures with `sampleCount != 1U`, yet `PrepareRenderPass` sets `MTLLoadActionLoad`, leaving MSAA color/depth targets filled with undefined contents after de-escalation.
  4. **Illegal `depth_base == 0 -> 1024U` rewrite:** Xbox 360 titles legally place depth-only shadow passes or aliased color/depth buffers at eDRAM tile `0`. Silently remapping `0 -> 1024U` breaks tile-overlap detection (masking real Tier-B escalations) and reads/writes the wrong eDRAM tiles!
- **Rework Recommendation:**
  - Default Tier-A eDRAM backing textures to `MTLStorageModePrivate` (`MTLStoreActionStore` / `MTLLoadActionLoad`) so mid-frame pass breaks (texture uploads, resolves, Tier-A↔Tier-B transitions) are 100% lossless; reserve `MTLStorageModeMemoryless` *only* for proven single-pass transient surfaces (e.g., known full-clear-to-tile-resolve passes with zero mid-pass texture uploads or escalations).
  - In `OnResolve`, dispatch Tile Color Resolve *while* the render encoder is still open (before depth resolve closes it), AND add a compute fallback (`ResolveTierAColorTextureToGuestRam`) whenever `active_render_encoder == nil`.
  - Implement MSAA Tier-B→Tier-A unpack (via a render-pass fullscreen triangle writing `[[sample_id]]` / `[[depth(any)]]`) or stay in Tier-B for MSAA surfaces until cleared.
  - Remove all five `depth_base == 0 -> 1024U` rewrites; track depth attachment liveness explicitly via `RB_DEPTHCONTROL` / `RB_MODECONTROL::edram_mode`.

---

#### CRIT-07 — `Metal4DisplayLink` Delegate Use-After-Free & Unsynchronized Presentation Commit (`FIX BEFORE SPRINT #2`)
- **Anchors:**
  - [display_link.mm#L47-L62](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/display_link.mm#L47-L62) (`XelloDisplayLinkDelegateProxy::metalDisplayLink:needsUpdate:`)
  - [display_link.mm#L290-L350](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/display_link.mm#L290-L350) (`PresentDrawable`)
  - [display_link.mm#L488-L529](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/display_link.mm#L488-L529) (`AttachToMetalLayer`, `Detach`)
- **Concrete Failure Mode:**
  1. **Use-After-Free in VSync callback:** `metalDisplayLink:needsUpdate:` locks `_owner_mutex`, copies raw pointer `target = _owner`, **unlocks `_owner_mutex`**, and then invokes `target->HandleDisplayLinkUpdate(update)` (`L56-L61`). If `Detach()` or `~Metal4DisplayLink()` runs concurrently on a background/session thread, `Detach()` clears `_owner = nullptr` and destroys `Impl` while the main RunLoop thread is executing inside `target->HandleDisplayLinkUpdate(...)` -> heap UAF crash!
  2. **Off-main-thread AppKit/CoreAnimation mutations & unsynchronized residency teardown:** `AttachToMetalLayer` and `Detach` mutate `CAMetalLayer` properties and add/invalidate `CAMetalDisplayLink` on `[NSRunLoop mainRunLoop]` from arbitrary calling threads, and `Detach` removes `attached_layer_residency_set` from `MTL4CommandQueue` without waiting for GPU idle.
  3. **Bypassed `Metal4Context` frame fence on `PresentDrawable` (`L290-L350`):** `PresentDrawable` calls `[queue commit:&cmd_buf count:1]` directly without signaling `Metal4Context`'s `MTLSharedEvent`, recording `slot_fences[slot]`, or advancing `current_frame_slot`. Once `Swap()` routes through `PresentDrawable`, `BeginFrame()` will reset the in-flight `MTL4CommandAllocator` immediately (allocator corruption) or double-commit the same command buffer!
- **Rework Recommendation:**
  - Store a `std::weak_ptr<Impl>` in `XelloDisplayLinkDelegateProxy`, lock it into a `std::shared_ptr<Impl>` on every callback, and dispatch `CAMetalLayer`/`CAMetalDisplayLink` attach/detach synchronously onto the main queue (avoiding deadlock if already on main thread).
  - Route `PresentDrawable` strictly through `Metal4Context::EndFrameAndPresent(id<CAMetalDrawable>)` so `waitForDrawable:`, `commit:`, `signalDrawable:`, `signalEvent:value:`, `slot_fences[slot]`, and `current_frame_slot` remain atomic and owned by one state machine.

---

#### CRIT-08 — `CommandProcessor` Unflushed GPU Reads & `PM4_WAIT_REG_MEM` Permanent Deadlock (`FIX BEFORE SPRINT #2`)
- **Anchors:**
  - [command_processor.cc#L1112-L1159](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/common/command_processor.cc#L1112-L1159) (`HandleWaitRegMem`)
  - [command_processor.cc#L858-L875](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/common/command_processor.cc#L858-L875) (`HandleSetPredication`)
  - [command_processor.cc#L961-L971](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/common/command_processor.cc#L961-L971) (`HandleCondExec`)
  - [command_processor.cc#L1395-L1410](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/common/command_processor.cc#L1395-L1410) (`PM4_DRAW_INDX` ignores `NormalizePhysicalAddress` failure)
- **Concrete Failure Mode:**
  1. **Permanent CP worker deadlock in `PM4_WAIT_REG_MEM`:** When a retail title submits a GPU write (`MEMEXPORT`, eDRAM resolve, occlusion query, or GPU fence) followed by `PM4_WAIT_REG_MEM` (memory space) polling that address, `HandleWaitRegMem` spins in `while (!stop_requested_)` reading guest RAM directly on the CP thread **without ever calling `backend_->OnFlushPendingWork()`** and **with zero timeout**! Because `Metal4GraphicsSystem` batches draws into an uncommitted `MTL4CommandBuffer` until `Swap()` or explicit flush, the GPU never executes the write -> **permanent hang of the entire GPU command processor**.
  2. **Stale CPU predication reads (`PM4_SET_PREDICATION`, `PM4_COND_EXEC`):** Both read visibility/predicate memory directly on the CPU without flushing prior GPU occlusion/ZPD/memexport commands, causing flickering/culled geometry on predicated rendering (standard on Xbox 360 engines like Unreal Engine 3 and Halo's Blam!).
  3. **Silent address-0 index buffer read (`L1400-L1406`):** `(void)NormalizePhysicalAddress(...)` discards failure and dispatches `OnDraw` with `phys_addr = 0`, silently reading page 0 of guest RAM as indices.
- **Rework Recommendation:**
  - Invoke `backend_->OnFlushPendingWork()` (syncing GPU writes to UMA) before spinning in `HandleWaitRegMem` (memory space) and before reading memory in `HandleSetPredication` / `HandleCondExec` whenever the backend has pending GPU writes. Add a bounded watchdog timeout with diagnostic logging in `HandleWaitRegMem` so unimplemented GPU events cannot wedge shutdown or playtests silently.
  - Reject malformed `PM4_DRAW_INDX` packets when `NormalizePhysicalAddress` fails instead of reading physical address `0`.

---

#### CRIT-09 — `xello-gpu-ucode` Control-Flow Lowering & IR Optimizer Miscompilation Bugs (`FIX BEFORE SPRINT #2`)
- **Anchors:**
  - [ucode_analyzer.cc#L591-L596](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/ucode/ucode_analyzer.cc#L591-L596), [L620-L625](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/ucode/ucode_analyzer.cc#L620-L625), [L649-L654](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/ucode/ucode_analyzer.cc#L649-L654) (`kExecEnd` inside branches falls through!)
  - [ucode_analyzer.cc#L641-L646](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/ucode/ucode_analyzer.cc#L641-L646) (unsound fusion of non-`Clean` `kCondExecPred` into `if/else`)
  - [ucode_analyzer.cc#L670](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/ucode/ucode_analyzer.cc#L670), [L694-L736](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/ucode/ucode_analyzer.cc#L694-L736) (loop `break`/`continue` and backward `kCondJmp` silently dropped!)
  - [ucode_ir.cc#L113-L153](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/ucode/ucode_ir.cc#L113-L153), [L246-L260](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/ucode/ucode_ir.cc#L246-L260) (constant folder zeroes live lanes of cross-lane ALU ops!)
  - [msl4_emitter.cc#L1563-L1565](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/ucode/msl4_emitter.cc#L1563-L1565) (`setp_*_push` `.w` vs `.x` predicate stack corruption)
- **Concrete Failure Modes:**
  1. **Silent deletion of loop `break`, `continue`, and `while`-loops (`ucode_analyzer.cc:670, 706, 732`):** `kLoopStart` recurses with `end_cf = loop_end_idx`. Any conditional `break` (`kCondJmp` targeting `loop_end_idx + 1`) fails `target <= end_cf` and hits `"unstructured kCondJmp target ... ignored"`; any backward `kCondJmp` (`while` / `do-while` loops emitted by Xbox 360 FXC) fails `target > i + 1` and is silently dropped!
  2. **Fallthrough after `kExecEnd` inside `if`/`loop` (`ucode_analyzer.cc:591-596`):** Returning from recursive `LiftCfRange` stops lifting the inner branch *without* emitting an MSL shader exit (`return out;` / `goto epilogue`), so execution falls straight through into subsequent CF instructions after the `if` closes.
  3. **Invalid `kCondExecPred` `if/else` fusion (`ucode_analyzer.cc:641-646`):** Fuses `cexecpred(p0)` + `cexecpred(!p0)` into `if (p0) { C1 } else { C2 }`. Unlike `kCondExecPredClean`, non-clean `kCondExecPred` permits `C1` to modify `p0` (`setp_*`/`setp_pop`/`setp_inv`). In the fused `if/else`, `C2` is never executed when `C1` flips `p0` from `true` to `false`.
  4. **Cross-lane constant-folding corruption (`ucode_ir.cc:246-260`):** `FoldBlockConstants` computes `active_mask` ONLY for `kDot4`/`kDot3`, falling back to `alu.vector_write_mask` for `kMax4`, `kCube`, `kDot2Add`, `kDst`, `kMovA`, and `kPredSet*Push`! When e.g. `max4 r1.x, r0` or `maxa r1.x, r0, r2` has `write_mask = 0x1` and `r0.x` is a known constant (`1.0f`), `TrySubstitute` (`L122-L126`) replaces the entire `r0` operand with `float4(1.0f, 0.0f, 0.0f, 0.0f)` — **silently zeroing live runtime values in `r0.yzw` (including `r0.w` for `maxa` address register `a0`!)**.
  5. **`setp_*_push` predicate/counter desync (`msl4_emitter.cc:1563-1565`):** Evaluates `p0` from `v_a.w` / `v_b.w`, but computes the pushed predicate stack counter from `v_a.x` / `v_b.x` — corrupting nested `setp_pop`/`setp_inv` blocks on real FXC pixel shaders.
- **Rework Recommendation:**
  - In `ucode_ir.cc`, reuse `VectorSourceActiveMask(alu.vector_opc, alu.vector_write_mask, i)` inside `FoldBlockConstants` (just as DCE already does!) and only substitute an operand when ALL lanes active for that opcode are known constants.
  - In `ucode_analyzer.cc`:
    1. Restrict `kCondExecPred` `if/else` fusion strictly to `kCondExecPredClean` (where `p0` is guaranteed unmodified).
    2. Emit an explicit `ShaderStmtKind::kEndShader` (or structured `pc` switch loop!) for `IsControlFlowEnd` inside nested blocks.
    3. Support structured `break`/`continue` (`target == loop_end_idx` / `loop_end_idx + 1`), AND add a **CF `pc` state-machine fallback (`while (true) switch (cf_pc)`)** whenever unstructured/backward `kCondJmp` or overlapping branches are detected (matching Xenia's proven `TranslateControlFlow` strategy — zero dropped jumps on any retail shader!).
  - In `msl4_emitter.cc:1563-1565`, evaluate both `p0` and the pushed counter consistently from `.w` (per Xenos R500 `setp_*_push` ISA).

---

### HIGH Findings

#### HIGH-01 — Unsynchronized `RegisterFile` Data Race Between Guest CPU MMIO & CP Worker Thread (`FIX BEFORE SPRINT #2`)
- **Anchors:**
  - [metal4_graphics_system.mm#L1936-L1960](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_graphics_system.mm#L1936-L1960) (MMIO read/write handlers)
  - [registers.h#L1400-L1444](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/gpu/common/registers.h#L1400-L1444), [register_file.cc#L298-L342](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/common/register_file.cc#L298-L342)
  - [command_processor.cc#L413-L488](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/common/command_processor.cc#L413-L488) (`ProcessRingBufferOnce` vs `InitializeRingBuffer`)
- **Concrete Failure Mode:** Guest PPC threads invoke MMIO read/write callbacks directly into `cp->register_file().Write(...)` (`values_`, `reg_dirty_bits_`, and `dirty_flags_` are all plain non-atomic integers/arrays!) concurrently with the CP worker thread executing Type-0 PM4 packets and `Metal4GraphicsSystem::OnDraw` calling `ConsumeDirtyFlags()`. Under C++23 / ARM64 this is undefined behavior and can silently lose dirty flags (`dirty_flags_ = 0U` racing a concurrent `dirty_flags_ |= flag`) or tear ring-buffer re-initialization (`rb_base_phys_`/`rb_size_dwords_` cached at top of `ProcessRingBufferOnce`, then `read_pointer_.store(next_rptr)` clobbering `0` after `InitializeRingBuffer`).
- **Rework Recommendation:** Make `RegisterFile::values_` and `dirty_flags_` `std::atomic<uint32_t>` (or route MMIO writes through a dedicated CP register/control mutex), use `dirty_flags_.exchange(0U, std::memory_order_acq_rel)` in `ConsumeDirtyFlags()`, and synchronize `InitializeRingBuffer` with `ProcessRingBufferOnce` via a generation counter or CP state mutex.

---

#### HIGH-02 — `PipelineCache` Correctness, Blending, Key-Collision & Teardown Races (`FIX BEFORE SPRINT #2`)
- **Anchors:**
  - [pipeline_cache.mm#L1512-L1524](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/pipeline_cache.mm#L1512-L1524), [L1662-L1686](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/pipeline_cache.mm#L1662-L1686), [L1760](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/pipeline_cache.mm#L1760) (`compat_lib` dropped on 2nd blend variant)
  - [pipeline_cache.mm#L1694](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/pipeline_cache.mm#L1694), [L1740](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/pipeline_cache.mm#L1740) (`enable_async_specialization == false` leaves blending permanently disabled!)
  - [pipeline_cache.mm#L904-L908](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/pipeline_cache.mm#L904-L908) (`MTL4BlendStateUnspecialized` ignores guest `write_mask`)
  - [pipeline_cache.mm#L1118-L1127](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/pipeline_cache.mm#L1118-L1127) (`ShaderVariantKey` omits `rt_blend_modes`, `emit_all_interpolators`, `enable_memexport`, etc.)
  - [pipeline_cache.mm#L2069-L2103](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/pipeline_cache.mm#L2069-L2103) (`CloseTitleArchive` never clears in-memory shader/PSO maps)
  - [pipeline_cache.mm#L1018-L1020](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/pipeline_cache.mm#L1018-L1020), [L1329-L1334](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/pipeline_cache.mm#L1329-L1334), [L1360](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/pipeline_cache.mm#L1360), [L2166](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/pipeline_cache.mm#L2166) (raw pointer return + shutdown race)
- **Concrete Failure Modes:**
  1. **Broken VS/PS interpolator compat specialization:** When PS reads interpolators not emitted by VS, `GetOrCreateRenderPipeline` re-emits `compat_lib` with `emit_all_interpolators = true`, builds the unspecialized base PSO, and **discards `compat_lib`**. On a second blend-state draw sharing that base PSO, `base_pso != nil` skips L1662–L1686 and submits the **original incompatible `vs_copy`** to async specialization -> Metal compilation error!
  2. **Sync mode permanently disables HW blending:** When `enable_async_specialization == false`, `L1694` still sets `unspecialized = true` (`MTL4BlendStateUnspecialized` = blending off), and `L1740` never runs specialization -> alpha-blended UI/particles render permanently opaque!
  3. **Write-mask corruption on Frame 1:** `MTL4BlendStateUnspecialized` forces `att.writeMask = MTLColorWriteMaskAll` (`L907`), allowing depth-only or channel-masked draws (`write_mask = 0`) to overwrite color attachments until async specialization finishes.
  4. **Shader variant cache collisions:** `ShaderVariantKey` hashes only 4 booleans, omitting `rt_blend_modes[0..3]`, `edram_blend_rt_mask`, `emit_all_interpolators`, `enable_memexport`, `enable_invariant_position` -> wrong shader variant silently returned from cache!
  5. **Title-switch leak & serializer miss + shutdown race:** `CloseTitleArchive` leaves all `shaders`/`render_psos` resident forever across title switches (bloating RAM and preventing the new title's `MTL4PipelineDataSetSerializer` from recording shared-hash PSOs); `FindShaderMetadata` returns a raw pointer into `std::unordered_map` after unlocking `mutex` (UAF on rehash/clear); `Shutdown` races `dispatch_group_async` because `shutting_down` is checked outside the lock that sets it.
- **Rework Recommendation:**
  - Expand `ShaderVariantKey` to hash **all** semantic `EmitOptions` fields (static-assert struct size / field coverage).
  - Cache `compat_lib` alongside `unspecialized_psos` (keyed by `(vs_handle, ps_interp_mask)`), only use `MTL4BlendStateUnspecialized` when `enable_async_specialization == true` AND `write_mask == 0xF`, and return `ShaderMetadata` by value (`std::optional<ShaderMetadata>`).
  - Drain async groups cleanly under lock on `CloseTitleArchive`/`Shutdown` (incrementing a generation / holding `dispatch_group_enter` under `mutex` before unlocking), clear per-title PSO maps on title switch (retiring GPU pipelines via `Metal4Context`), and replace unbounded `library_compile_ms`/`cold_pso_compile_ms` vectors with fixed-size ring buffers (currently `Stats()` copies and sorts the entire unbounded history every 250 ms telemetry tick!).

---

#### HIGH-03 — `xello-gpu-ucode` Semantic Bugs in `MetadataCollector`, Dual-Issue ALU, `tfetch` LOD, MRT Programmable Blending & `memexport` (`FOLD INTO SPRINT #2` — except `MetadataCollector` & `tfetch` LOD: `FIX BEFORE SPRINT #2`)
- **Anchors:**
  - [ucode_analyzer.cc#L786-L813](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/ucode/ucode_analyzer.cc#L786-L813), [L1078-L1082](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/ucode/ucode_analyzer.cc#L1078-L1082) (`MetadataCollector` `written_gprs` bugs)
  - [msl4_emitter.cc#L2117-L2126](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/ucode/msl4_emitter.cc#L2117-L2126) (`use_register_lod` adds `src_gpr.w`)
  - [msl4_emitter.cc#L2175-L2225](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/ucode/msl4_emitter.cc#L2175-L2225) (predicated ALU mutating `p0` before `kExport`/`kKill`; vector `maxa`/`setp` mutating `a0`/`p0` before scalar half evaluates)
  - [msl4_emitter.cc#L2414-L2435](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/ucode/msl4_emitter.cc#L2414-L2435) (`kLoopStart::is_repeat` ignored; `kReturn` inside subroutine loop skips `aL = saved_aL`)
  - [msl4_emitter.cc#L3008-L3045](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/ucode/msl4_emitter.cc#L3008-L3045) (all 4 MRTs share ONE `sys.edram_format_flags` blend control)
  - [msl4_emitter.cc#L390-L391](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/ucode/msl4_emitter.cc#L390-L391) (`memexport` 32-bit `elem_idx * stride` overflow)
  - [ucode.h#L15](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/gpu/ucode/ucode.h#L15), [msl4_emitter.cc#L100-L107](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/ucode/msl4_emitter.cc#L100-L107) (hard 64-GPR cap vs 128-GPR Xenos dynamic addressing)
- **Concrete Failure Modes:**
  1. **Missing pixel interpolators (`ucode_analyzer.cc:786-813, 1081`):** (a) `written_gprs` is NOT reset before visiting `subroutines` after `main_block`, so a subroutine reading interpolator `rN` that `main_block` overwrote later omits `rN` from `interpolator_mask`; (b) a partial lane write (`mov r0.w, c0.x`) sets the entire GPR bit in `written_gprs`, hiding subsequent reads of interpolated `r0.xyz`; (c) dynamic `r[0 + a0]` in a pixel shader never marks `0..15` live.
  2. **Corrupted explicit-LOD sampling (`msl4_emitter.cc:2118`):** Emits `level(tex_reg_lod + src_gpr.w)` instead of `level(tex_reg_lod + bias)` — whenever `src_gpr.zw` stores a second UV pair (ubiquitous in Xbox 360 D3D9 shaders), `src_gpr.w` adds bogus mip bias, turning sharp textures into blurry lowest-mip mud.
  3. **Dual-issue & predicated side-effect ordering (`msl4_emitter.cc:2178-2225`):** Vector `maxa`/`setp_*_push` overwrites `a0`/`p0` before the simultaneous scalar half reads them; predicated ALU mutating `p0` causes its paired `kExport`/`kKill` to test the post-mutation `p0` instead of the pre-instruction `p0`.
  4. **MRT programmable-blend corruption (`msl4_emitter.cc:3016-3044`):** `XelloSystemConstants` holds only one `edram_format_flags` word (`RB_BLENDCONTROL`), so enabling programmable blending on MRTs forces RT1..RT3 to use RT0's blend equation and blend enable bit.
  5. **Repeat-loop `aL` clobber & subroutine `return` leak (`msl4_emitter.cc:2415-2434`):** `l.is_repeat` is ignored (clobbering an enclosing loop's `aL`), and `kReturn` inside a subroutine loop exits before `aL = saved_aL`.
  6. **32-bit multiply overflow in `memexport` (`msl4_emitter.cc:390-391`):** `elem_idx * stride` can wrap 32-bit `uint` and pass `word_offset >= base_dwords && word_offset + dwords <= 0x08000000u`, allowing out-of-range scatter writes into arbitrary 512 MiB UMA guest RAM.
- **Rework Recommendation:** Track per-channel `written_gpr_masks[64]` (4 bits/reg) in `MetadataCollector` and visit subroutines with `written_gpr_masks` saved at call sites (or empty); fix `use_register_lod` to `level(tex_reg_lod + lod_bias)`; snapshot `const bool pred_ok = ...;` and stage `next_a0`/`next_p0` across dual-issue ALU slots; add `uint edram_blend_controls[4]` to `XelloSystemConstants`; honor `l.is_repeat` and emit `aL = saved_aL;` before `return;` inside loops; use `ulong(elem_idx) * ulong(stride)` in `xenos_memexport_write`; raise dynamic GPR ceiling to 128 when `uses_dynamic_indexing` is true.

---

#### HIGH-04 — Unlocked Cross-Thread Reads & Unsafe `MetalFxPresenter` State / Sync (`FIX BEFORE SPRINT #2`)
- **Anchors:**
  - [metal4_graphics_system.mm#L3313-L3368](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_graphics_system.mm#L3313-L3368) (`Stats()` reads sub-engines without `render_mutex`)
  - [metal4_graphics_system.mm#L2094-L2095](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_graphics_system.mm#L2094-L2095) (`Swap()` reads `rt_width`/`rt_height` outside `render_mutex`)
  - [metal4_context.mm#L790-L810](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_context.mm#L790-L810) (`WaitForFence` mutates non-atomic `stats.fence_waits` from `const`)
  - [metalfx_presenter.mm#L475-L478](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metalfx_presenter.mm#L475-L478), [L1008](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metalfx_presenter.mm#L1008), [L1072](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metalfx_presenter.mm#L1072), [L1554](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metalfx_presenter.mm#L1554)
- **Concrete Failure Mode:**
  1. `Metal4GraphicsSystem::Stats()` (polled every 250 ms by Swift UI) reads non-atomic counters/maps across `context`, `barrier_tracker`, `edram_manager`, `edram_rov_engine`, and `texture_cache` without locking `render_mutex`, causing TSan data races (and potential torn reads/crashes during `Shutdown()`).
  2. `MetalFxPresenter::Config()` (`L1072`) returns a direct `const&` to `impl_->config` without locking `mutex` while `SetConfig()` mutates it under `mutex`.
  3. `MetalFxPresenter` uses a single shared `present_params_buf` (`L1008, L1554`) when `!IsFrameActive()`, causing frame `N+1` CPU writes to race frame `N` GPU fragment reads.
  4. `CommitAndWaitWithGpuTiming` (`L475-L478`) mutates `context->impl()->next_fence_value` directly (bypassing `last_submitted_fence` tracking!) and busy-spins with `std::this_thread::yield()`.
- **Rework Recommendation:** Snapshot GPU stats into an atomic/mutex-guarded telemetry struct at `EndFrame()` (or make counters `std::atomic<uint64_t>`), return `MetalFxPresenter::Config()` by value under `mutex`, always allocate present params from `Metal4Context::AllocateConstants` (or triple-buffer `present_params_buf`), and remove direct `context->impl()->next_fence_value` mutation.

---

#### HIGH-05 — Active Header Drift (`edram_rov_types.h` vs `edram_rov_om.metal`) & Imageblock `window_offset` Bug (`FIX BEFORE SPRINT #2`)
- **Anchors:**
  - [edram_rov_types.h#L94-L98](file:///Users/patricedery/Coding%20projects/x-metal/shaders/edram/edram_rov_types.h#L94-L98), [L186-L218](file:///Users/patricedery/Coding%20projects/x-metal/shaders/edram/edram_rov_types.h#L186-L218) vs [edram_rov_om.metal#L104-L111](file:///Users/patricedery/Coding%20projects/x-metal/shaders/edram/edram_rov_om.metal#L104-L111), [L184-L215](file:///Users/patricedery/Coding%20projects/x-metal/shaders/edram/edram_rov_om.metal#L184-L215)
  - [edram_rov.mm#L371-L372](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/edram_rov.mm#L371-L372), [L1108-L1167](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/edram_rov.mm#L1108-L1167) (`CanUseImageblockCache`)
  - [edram_rov_om.metal#L1280-L1318](file:///Users/patricedery/Coding%20projects/x-metal/shaders/edram/edram_rov_om.metal#L1280-L1318), [L1543-L1565](file:///Users/patricedery/Coding%20projects/x-metal/shaders/edram/edram_rov_om.metal#L1543-L1565), [L1680-L1695](file:///Users/patricedery/Coding%20projects/x-metal/shaders/edram/edram_rov_om.metal#L1680-L1695), [L1803-L1847](file:///Users/patricedery/Coding%20projects/x-metal/shaders/edram/edram_rov_om.metal#L1803-L1847)
- **Concrete Failure Mode:**
  1. **Already-drifted host/shader ABI:** `edram_rov_om.metal` added `kDepthFlagPolyOffsetFrontEnable`/`BackEnable`/`SeparateBack`, `EdramRovDepthParams::poly_offset_back_packed`, and `EdramRovDrawParams::poly_offset_scale`/`poly_offset_offset`, while `shaders/edram/edram_rov_types.h` (included by C++ `edram_rov.mm`) still defines those fields as `reserved` / `reserved_0` / `reserved_1` and lacks the flag constants! Polygon-offset decals in `EdramRovEngine` therefore cannot be populated by C++ (and silently stay `0.0f`).
  2. **Broken `PA_SC_WINDOW_OFFSET` in Imageblock ROV mode:** `CanUseImageblockCache` (`edram_rov.mm:1108-1167`) permits non-zero `window_offset_x/y` (even specializing `k_feat_window_offset`). However, `edram_rov_tile_load_1x` and `edram_rov_tile_store_1x` load/store at unshifted `gid.xy`, and `edram_rov_om_imageblock_*_fragment` writes back into `[[imageblock_data]]` at unshifted `in.position.xy` — so `window_offset` only clips against scissor instead of translating pixels in eDRAM!
- **Rework Recommendation:**
  - Sync `edram_rov_types.h` immediately — better yet, `#include "edram_rov_types.h"` directly from `edram_rov_om.metal` (using `-I shaders/edram` in `MTL4LibraryDescriptor` / Xcode shader build settings) so C++/MSL struct drift becomes a compile-time impossibility!
  - In `EdramRovEngine::CanUseImageblockCache`, reject `window_offset_x != 0 || window_offset_y != 0` (falling back to Direct 10 MiB ROV, which translates `(px, py)` accurately), or apply `window_offset` in tile load/store when uniform across the pass.

---

### MEDIUM Findings

#### MED-01 — `CommandProcessor` Heap Churn, Uncoalesced `rptr` Writeback & Unbounded Branching IB Work (`FOLD INTO SPRINT #2`)
- **Anchors:**
  - [command_processor.cc#L164](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/common/command_processor.cc#L164), [L480-L488](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/common/command_processor.cc#L480-L488) (`rptr_writeback_block_log2_` stored but never used)
  - [command_processor.cc#L502-L591](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/common/command_processor.cc#L502-L591) (`HandleIndirectBuffer` allocates `std::vector<uint32_t>` up to 4 MiB per IB; no total-packet cycle guard)
- **Concrete Failure Mode:** Every `PM4_INDIRECT_BUFFER` call allocates a fresh heap vector (up to 4 MiB × 16 nesting levels = 64 MiB churn); `WriteBackReadPointer` writes guest RAM and triggers dirty-tracker writes on *every* single packet instead of coalescing per `rptr_writeback_block_log2_`; and while nesting depth is capped at 16, a DAG/branching IB tree can execute $O(2^{16})$ buffers without a per-kick packet budget.
- **Rework Recommendation:** Reuse a pre-allocated per-depth scratch buffer pool (or read directly from `physical_ram` span when aligned/contiguous), coalesce `rptr` writeback per `1U << rptr_writeback_block_log2_` (flushing on idle), and enforce a per-submission packet budget (e.g., `1,000,000` packets) before yielding/logging an infinite-IB diagnostic.

---

#### MED-02 — `vfetch` Ignores `size_in_dwords` Bounds & `kill_*` + `MEMEXPORT` Helper-Lane Write Hazard (`FOLD INTO SPRINT #2`)
- **Anchors:**
  - [msl4_emitter.cc#L1882-L1892](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/ucode/msl4_emitter.cc#L1882-L1892) (`fetch_consts.vertex_fetch[slot].y & 0x3FFFFFFFu` unused)
  - [msl4_emitter.cc#L2383-L2391](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/ucode/msl4_emitter.cc#L2383-L2391) (non-ROV `discard_fragment()` without guarding subsequent `memexport`)
  - [msl4_emitter.h#L403](file:///Users/patricedery/Coding%20projects/x-metal/include/xello/gpu/ucode/msl4_emitter.h#L403) (stray control-byte rename artifact `PROTECT_AGXELLO_U`)
- **Concrete Failure Mode:** Out-of-bounds vertex fetches wrap around 512 MiB UMA (`& 0x07FFFFFFu`) instead of returning `0.0f` when `word_offset >= size_in_dwords`; in pixel shaders using both `kill_*` and `memexport` in Tier-A mode, demoted helper lanes after `discard_fragment()` can still execute `xenos_memexport_write` into `guest_ram`.
- **Rework Recommendation:** Bounds-check `vfetch` against `vf_fc.y & 0x3FFFFFFFu` (returning `float4(0,0,0,1)` if out-of-bounds), track `bool killed = false;` in non-ROV memexport pixel shaders to skip `xenos_memexport_flush`, and clean up the comment artifact at `msl4_emitter.h:403`.

---

#### MED-03 — `EdramManager::ResolveDepthToGuestRam` & `Metal4GraphicsSystem::OnDraw` Redundant `MTL4ArgumentTable` Limits & Production Binary Bloat (`FOLD INTO SPRINT #2`)
- **Anchors:**
  - [metalfx_presenter.mm#L1800-L2632](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metalfx_presenter.mm#L1800-L2632) (~830 LOC of `Benchmark*`/`Verify*` test harness compiled into production `xello-gpu-metal4`)
  - [mesh_pipeline.mm#L2600-L3522](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/mesh_pipeline.mm#L2600-L3522) (CPU reference math + verification routines compiled into production `xello-gpu-metal4`)
  - [metal4_context.mm#L112-L127](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_context.mm#L112-L127) (`MTL4ArgumentTable` capacity: 16 buffers, 128 textures, 16 samplers — tight for `vfetch_texture_buffer_base = 32` + 96 slots = 128 exact!)
- **Concrete Failure Mode:** ~1,500+ LOC of benchmark/golden-test harnesses live inside production `libxello-gpu-metal4.a`, increasing link time, binary footprint, and API surface area (e.g., `CommitAndWaitWithGpuTiming` mutating private context state). Meanwhile, `MTL4ArgumentTable` texture capacity (`128`) has zero headroom above `vfetch_texture_buffer_base (32) + max_vertex_fetch_slots (96) = 128`.
- **Rework Recommendation:** Move all `Benchmark*` / `Verify*` test routines out of `src/gpu/metal4/` into `tests/unit/gpu/metal4/` test helpers, and assert slot bounds `< max_texture_bind_count` before every `setTexture:atIndex:` call.

---

### ARCHITECTURAL REWORK Findings

#### ARCH-01 — Six Separate `MTL4Compiler` Instances & 2,591 LOC of Duplicated Inline MSL in `.mm` Files (`FOLD INTO SPRINT #2`)
- **Anchors:**
  - Compilers instantiated independently in: `PipelineCache`, `TextureCache`, `EdramManager`, `EdramRovEngine`, `MeshPipelineManager`, `MetalFxPresenter`.
  - Inline MSL raw strings shadowing `shaders/`:
    - [mesh_pipeline.mm#L113-L2084](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/mesh_pipeline.mm#L113-L2084) (**1,965 lines** shadowing `shaders/primitives/{prim_rect_quad_mesh,prim_point_sprite_mesh,tess_patch_mesh}.metal`)
    - [edram_manager.mm#L55-L456](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/edram_manager.mm#L55-L456) (**401 lines** of Tier-A↔Tier-B sync kernels absent from `shaders/`)
    - [metalfx_presenter.mm#L44-L269](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metalfx_presenter.mm#L44-L269) (**225 lines** already drifted by **152 diff lines** from `shaders/presentation/present_blit.metal`!)
- **Concrete Failure Mode:** Five subsystems bypass `PipelineCache`'s shared `MTL4Compiler` / `MTL4Archive` / `MTL4PipelineDataSetSerializer`, adding cold-start shader compile overhead and duplicating ~2.6k LOC of MSL inside C++ string literals (which already drifted in `metalfx_presenter.mm` and bypass `metal` offline compiler checks during `XelloShaders.metallib` builds).
- **Rework Recommendation:**
  - Expose one shared `id<MTL4Compiler>` on `Metal4Context` (created once, optionally bound to the system builtin archive).
  - Eliminate **all** inline MSL raw strings from `.mm` files: compile `shaders/**/*.metal` (including moving `edram_manager.mm`'s 401-line sync kernels into `shaders/edram/edram_tier_sync.metal`) into `XelloShaders.metallib` (for `Xello.app`) AND embed via a CMake-generated `generated_shaders_embed.h` (for standalone `xello-cli` / `xello-tests` without an app bundle) so there is **strictly one source of truth**!

---

#### ARCH-02 — Dual Divergent ROV Implementations: `msl4_emitter.cc` Inline ROV vs `shaders/edram/edram_rov_om.metal` (`FOLD INTO SPRINT #2`)
- **Anchors:**
  - [msl4_emitter.cc#L565-L999](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/ucode/msl4_emitter.cc#L565-L999) (435 lines inline ROV; `XelloRovOmParams` 112 B at `[[buffer(4)]]`, `edram_rov_buffer` at `[[buffer(5)]]`)
  - [shaders/edram/edram_rov_om.metal#L161-L1235](file:///Users/patricedery/Coding%20projects/x-metal/shaders/edram/edram_rov_om.metal#L161-L1235) (`EdramRovDrawParams` 256 B at `[[buffer(0)]]`, `edram_buf` at `[[buffer(1)]]`)
- **Concrete Failure Mode:** There are currently **two incompatible Tier-B ROV output mergers** with divergent parameter ABIs (`112 B` vs `256 B`), divergent feature sets (`msl4_emitter.cc` lacks `exp_bias`, `subtile_offset_x/y`, `window_offset_x/y`, `scissor`, `alpha_to_coverage`, `dual_source` blending, float4 `blend_constant`, and Imageblock caching!), and divergent format math (`msl4_emitter.cc:752` allows `-32768 * (32/32767) = -32.001f` and `L811` allows `-32768`, while `edram_rov_om.metal:537, 548` clamps `[-32767, 32767]`; NaN handling differs in `xenos_clamp_16expand` and `xenos_rov_write_color`). Every future D3D9 OM fix (e.g., alpha-to-coverage, per-RT exp bias, dual-source blend) will have to be implemented twice and will inevitably drift.
- **Architectural Verdict — Share a Single Canonical Generated/Included Header (Do NOT Stay Dual):**
  - **Extract a single canonical `shaders/edram/edram_rov_om_core.metal.inc` (pure helper functions + `EdramRovDrawParams` / `XelloRovOmParams` unified struct + 7e3/20e4/PWL/Expand16/tile-addressing/depth-stencil/blend OM commit).**
  - Both `shaders/edram/edram_rov_om.metal` (via `#include`) AND `msl4_emitter.cc` (via CMake-embedded `constexpr std::string_view k_edram_rov_om_core_msl` generated directly from that file at build time) consume the **exact same canonical MSL code**.
  - Unify the runtime parameter struct so emitted ROV pixel shaders receive the full `EdramRovDrawParams` (at `[[buffer(4)]]`), instantly unlocking `exp_bias`, `subtile_offset`, `window_offset`, `alpha_to_coverage`, and `dual_source` blending for real translated game shaders with **zero** duplicated MSL logic!

---

#### ARCH-03 — God-Class Bottlenecks: `metal4_graphics_system.mm` (3,376 LOC) & `msl4_emitter.cc` (3,096 LOC) (`FOLD INTO SPRINT #2`)
- **Anchors:**
  - [metal4_graphics_system.mm#L1-L3376](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/metal4/metal4_graphics_system.mm#L1-L3376) (single `Impl` struct managing MMIO, register decoding, viewport/scissor/raster state, texture/sampler binding, vertex/index upload, primitive conversion, Tier-A/Tier-B pass lifecycle, `MEMEXPORT`, resolves, `Swap()` presentation, readback capture, and telemetry)
  - [msl4_emitter.cc#L1-L3096](file:///Users/patricedery/Coding%20projects/x-metal/src/gpu/ucode/msl4_emitter.cc#L1-L3096) (single translation unit mixing 1,330 LOC of embedded MSL library templates with ALU/VFetch/TFetch/CF emission and 5 entry-point ABI modes)
- **Assessment & Concrete Decomposition Plan:**
  - **`metal4_graphics_system.mm` — YES, warrants targeted decomposition in Sprint #2 (highest ROI):** At 3,376 LOC, every Sprint #2–#4 D3D9 feature (`D3D9-GAP-01..14`: VPOS/VFACE, instancing, point sprites/rect lists via `MeshPipelineManager`, `Swap()`/`MetalFxPresenter` live wiring, dynamic state) will collide in the same monolithic file and `render_mutex` lock scope. Split cleanly into **4 cohesive internal TUs** sharing a small `Metal4RenderState` header (no public API churn):
    1. `metal4_graphics_system.mm` (~900 LOC): lifecycle, `CommandProcessor` callbacks (`OnDraw`, `OnResolve`, `Swap`), lock boundary, stats snapshot.
    2. `metal4_state_translator.mm` (~800 LOC): Xenos register -> Metal 4 state extraction (blend, depth/stencil, rasterizer, viewport/scissor, `XelloSystemConstants` / `XelloFetchConstants` packing, `EdramPassDesc` builder).
    3. `metal4_draw_encoder.mm` (~900 LOC): render-pass lifecycle (`EnsureRenderEncoderLocked`, Tier-A/Tier-B transitions, texture/vfetch binding, indexed/auto/mesh draw dispatch, `MEMEXPORT` flush).
    4. `metal4_present_readback.mm` (~600 LOC): `Swap()` -> `MetalFxPresenter` / `Metal4DisplayLink` presentation pipeline, headless PNG readback capture, `.gputrace` triggers.
  - **`msl4_emitter.cc` — YES, warrants immediate light extraction (zero risk, ~1,100 LOC removed):** Simply extracting the 3 static MSL runtime library blocks (`EmitEdramBlendHelpers`, `EmitMemExportHelpers`, `EmitRovEdramHelpers`, plus `EmitCommonPreamble` vfetch/math helpers — ~1,150 LOC total!) into canonical `.metal.inc` files embedded via CMake immediately shrinks `msl4_emitter.cc` from `3,096` -> `~1,900` LOC (and optionally split `msl4_emitter_alu.cc` vs `msl4_emitter_fetch.cc` only if Sprint #2 adds substantial D3D9 lowering).
  - **`mesh_pipeline.mm` (3,522 LOC), `edram_manager.mm` (2,784 LOC), `metalfx_presenter.mm` (2,632 LOC):** Eliminating embedded inline MSL raw strings (`ARCH-01`) and moving `Benchmark*`/`Verify*` harnesses to `tests/unit/gpu/metal4/` (`MED-03`) automatically cuts `mesh_pipeline.mm` to **~1,100 LOC**, `edram_manager.mm` to **~2,300 LOC**, and `metalfx_presenter.mm` to **~1,500 LOC** without inventing artificial classes!

---

## 3. Top 5 Structural Rework / Hardening Recommendations

| Priority | Initiative | Target Timing | Concrete Deliverables & Payoff |
| :--- | :--- | :--- | :--- |
| **1** | **Centralized GPU Lifetime, Residency & Barrier Engine (`Metal4Context` + `Metal4BarrierTracker`)** | **FIX BEFORE SPRINT #2** | Add a fence-tagged `DeferredRetirementQueue` to `Metal4Context` (retiring allocations, `MTLTextureViewPool` persistent slots, staging buffers, and `MTL4FX*` scalers strictly after `slot_fences[slot]` completes); batch `[residency_set commit]` once per frame before `commit:`; ensure `BeginFrame()` runs before any `AllocateTransientViewSlot`/`AllocateConstants`; expand view pool to 16k slots; fix `Metal4BarrierTracker` per-stage consumer satisfaction + intra-pass `MEMEXPORT` + staging WAR barriers; fix `Metal4DisplayLink` `weak_ptr` UAF + unified `EndFrameAndPresent`. Eliminates **CRIT-02, CRIT-03, CRIT-04, CRIT-07**. |
| **2** | **Lossless Tier-A/Tier-B eDRAM & GPU-Written Texture Coherence** | **FIX BEFORE SPRINT #2** | Default Tier-A eDRAM targets to `MTLStorageModePrivate` (eliminating framebuffer loss on mid-frame pass breaks); fix `OnResolve` ordering + compute color-resolve fallback so color resolves are never dropped after depth resolves; add separate `gpu_written_epoch` tracking so `TextureCache` bypasses stale CPU `FEAT_CRC32` skips after GPU resolves/`MEMEXPORT`; remove `depth_base == 0 -> 1024U` overrides; sync `edram_rov_types.h` and reject `window_offset != 0` in Imageblock mode. Eliminates **CRIT-05, CRIT-06, HIGH-05**. |
| **3** | **Crash-Proof `MTL4Archive` & Hardened `PipelineCache` + CP/RegisterFile Synchronization** | **FIX BEFORE SPRINT #2** | Turn `InspectShaderArchiveFile` into a strict magic allowlist + `.xmeta` checksum/OS/GPU-family manifest (fixing the `0xDEADBEEF` SIGSEGV); fix `PipelineCache` `compat_lib`, sync-mode HW blending, `write_mask`, `ShaderVariantKey`, title-switch cleanup, and shutdown races; make `RegisterFile` atomic/synchronized and call `OnFlushPendingWork()` before `PM4_WAIT_REG_MEM` / `PM4_SET_PREDICATION` / `PM4_COND_EXEC` (with timeout). Eliminates **CRIT-01, CRIT-08, HIGH-01, HIGH-02, HIGH-04**. |
| **4** | **`xello-gpu-ucode` Control-Flow & Optimizer Hardening** | **FIX BEFORE SPRINT #2 (core bugs) / FOLD INTO SPRINT #2 (MRT/128-GPR)** | Fix `ucode_ir.cc` `FoldBlockConstants` cross-lane active mask, `ucode_analyzer.cc` `MetadataCollector` per-channel/subroutine interpolator tracking, non-`Clean` `kCondExecPred` fusion, `kExecEnd` branch exit, structured `break`/`continue` + `pc` state-machine fallback for unstructured/backward `kCondJmp`, `setp_*_push` `.w` fix, `use_register_lod` fix, dual-issue `a0`/`p0` staging, `memexport` 64-bit bounds check, and per-RT `edram_blend_controls[4]`. Eliminates **CRIT-09, HIGH-03, MED-02**. |
| **5** | **Single-Source Shaders, Shared `MTL4Compiler`, Unified ROV Core & Targeted File Decomposition** | **FOLD INTO SPRINT #2** | Share one `MTL4Compiler` on `Metal4Context`; replace 2,591 LOC of duplicated inline MSL in `.mm` files with CMake-embedded `shaders/**/*.metal` + shared `edram_rov_om_core.metal.inc` consumed by both `edram_rov_om.metal` and `msl4_emitter.cc` (unified `EdramRovDrawParams` ABI); extract `Benchmark*`/`Verify*` harnesses out of production `.mm` files into `tests/`; decompose `metal4_graphics_system.mm` (3,376 LOC) into 4 cohesive internal TUs (`graphics_system`, `state_translator`, `draw_encoder`, `present_readback`). Eliminates **ARCH-01, ARCH-02, ARCH-03, MED-03**. |
