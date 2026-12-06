// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/metal4/metal4_barrier_tracker.h"

#include "metal4_internal.h"

namespace xello::gpu::metal4 {

void Metal4BarrierTracker::Reset() noexcept {
  active_encoder_ = EncoderDomain::kNone;
  domains_.fill(DomainHazardState{});
  stats_ = BarrierTrackerStats{};
}

void Metal4BarrierTracker::BeginCommandBuffer() noexcept {
  active_encoder_ = EncoderDomain::kNone;
  for (auto& state : domains_) {
    state.encoder_dirty_stages = GpuStage::kNone;
    state.encoder_aliased = false;
    state.encoder_satisfied_consumers = GpuStage::kNone;
    state.encoder_satisfied_alias_consumers = GpuStage::kNone;
    state.producer_flushed_stages = GpuStage::kNone;
    state.producer_satisfied_queue_consumers = GpuStage::kNone;
    state.producer_satisfied_queue_alias_consumers = GpuStage::kNone;
  }
}

void Metal4BarrierTracker::EndCommandBuffer() noexcept {
  EndEncoder();
  // Command buffer commit establishes queue-level visibility via MTLSharedEvent / queue ordering;
  // clear per-command-buffer local encoder dirty bits while keeping cross-command-buffer queue
  // dirty stages intact for subsequent command buffers on the same MTL4CommandQueue.
}

void Metal4BarrierTracker::BeginEncoder(EncoderDomain domain) noexcept {
  if (active_encoder_ != EncoderDomain::kNone) {
    EndEncoder();
  }
  active_encoder_ = domain;
}

void Metal4BarrierTracker::EndEncoder() noexcept {
  if (active_encoder_ == EncoderDomain::kNone) {
    return;
  }
  // Promote all writes issued inside the ending encoder into queue-level dirty state so subsequent
  // encoders know which queue stages must complete before reading. Preserve producer-barrier
  // satisfaction ONLY for downstream queue stages explicitly covered when all encoder dirty stages
  // were flushed.
  for (auto& state : domains_) {
    if (state.encoder_dirty_stages != GpuStage::kNone) {
      const GpuStage remaining_unflushed =
          state.encoder_dirty_stages & ~state.producer_flushed_stages;
      const bool had_prior_queue_dirty = state.queue_dirty_stages != GpuStage::kNone;
      state.queue_dirty_stages |= state.encoder_dirty_stages;
      state.queue_aliased = state.queue_aliased || state.encoder_aliased;

      if (remaining_unflushed == GpuStage::kNone && !had_prior_queue_dirty) {
        state.queue_satisfied_consumers = state.producer_satisfied_queue_consumers;
        state.queue_satisfied_alias_consumers = state.producer_satisfied_queue_alias_consumers;
      } else {
        // Any unflushed write or pre-existing queue dirty state requires re-synchronizing all
        // consumer stages unless explicitly satisfied by both.
        state.queue_satisfied_consumers =
            had_prior_queue_dirty
                ? (state.queue_satisfied_consumers & state.producer_satisfied_queue_consumers)
                : GpuStage::kNone;
        state.queue_satisfied_alias_consumers =
            had_prior_queue_dirty ? (state.queue_satisfied_alias_consumers &
                                     state.producer_satisfied_queue_alias_consumers)
                                  : GpuStage::kNone;
      }
    }
    state.encoder_dirty_stages = GpuStage::kNone;
    state.encoder_aliased = false;
    state.encoder_satisfied_consumers = GpuStage::kNone;
    state.encoder_satisfied_alias_consumers = GpuStage::kNone;
    state.producer_flushed_stages = GpuStage::kNone;
    state.producer_satisfied_queue_consumers = GpuStage::kNone;
    state.producer_satisfied_queue_alias_consumers = GpuStage::kNone;
  }
  active_encoder_ = EncoderDomain::kNone;
}

void Metal4BarrierTracker::RecordWrite(ResourceDomain domain, GpuStage producer_stage,
                                       bool resource_aliased) noexcept {
  if (producer_stage == GpuStage::kNone) {
    return;
  }
  const auto idx = static_cast<std::size_t>(domain);
  if (idx >= domain_count) {
    return;
  }
  DomainHazardState& state = domains_[idx];
  if (active_encoder_ != EncoderDomain::kNone) {
    state.encoder_dirty_stages |= producer_stage;
    state.encoder_aliased = state.encoder_aliased || resource_aliased;
    state.encoder_satisfied_consumers = GpuStage::kNone;
    state.encoder_satisfied_alias_consumers = GpuStage::kNone;
    state.producer_flushed_stages &= ~producer_stage;
    state.producer_satisfied_queue_consumers = GpuStage::kNone;
    state.producer_satisfied_queue_alias_consumers = GpuStage::kNone;
  } else {
    state.queue_dirty_stages |= producer_stage;
    state.queue_aliased = state.queue_aliased || resource_aliased;
    state.queue_satisfied_consumers = GpuStage::kNone;
    state.queue_satisfied_alias_consumers = GpuStage::kNone;
  }
}

bool Metal4BarrierTracker::NeedsRenderEncoderSplitForRead(ResourceDomain domain,
                                                          GpuStage consumer_stage,
                                                          bool aliased_read) const noexcept {
  if (active_encoder_ != EncoderDomain::kRender || consumer_stage == GpuStage::kNone) {
    return false;
  }
  const auto idx = static_cast<std::size_t>(domain);
  if (idx >= domain_count) {
    return false;
  }
  const DomainHazardState& state = domains_[idx];
  const GpuStage valid_mask = ValidStagesForEncoder(EncoderDomain::kRender);
  const GpuStage valid_after = ValidIntraPassAfterStagesForEncoder(EncoderDomain::kRender);
  const GpuStage unsyncable_after = (state.encoder_dirty_stages & valid_mask) & ~valid_after;
  if (unsyncable_after == GpuStage::kNone) {
    return false;
  }
  const bool need_alias = state.encoder_aliased || aliased_read;
  const GpuStage already_satisfied =
      need_alias ? state.encoder_satisfied_alias_consumers : state.encoder_satisfied_consumers;
  const GpuStage unsatisfied = (consumer_stage & valid_mask) & ~already_satisfied;
  return unsatisfied != GpuStage::kNone;
}

BarrierRecord Metal4BarrierTracker::PlanReadBarrier(ResourceDomain domain, GpuStage consumer_stage,
                                                    bool aliased_read) noexcept {
  const auto idx = static_cast<std::size_t>(domain);
  if (idx >= domain_count || consumer_stage == GpuStage::kNone) {
    ++stats_.elided_barriers;
    return BarrierRecord{};
  }

  DomainHazardState& state = domains_[idx];

  // Priority 1: Intra-pass dependency (write happened earlier in the SAME encoder).
  // On MTL4RenderCommandEncoder, ONLY Vertex|Object|Mesh are valid in barrierAfterEncoderStages;
  // Fragment/Tile writes can NEVER be satisfied via kIntraPass and require splitting the encoder.
  if (state.encoder_dirty_stages != GpuStage::kNone && active_encoder_ != EncoderDomain::kNone) {
    const GpuStage valid_mask = ValidStagesForEncoder(active_encoder_);
    const GpuStage valid_after = ValidIntraPassAfterStagesForEncoder(active_encoder_);
    const GpuStage after = state.encoder_dirty_stages & valid_after;
    const GpuStage unsyncable_after = (state.encoder_dirty_stages & valid_mask) & ~valid_after;
    const GpuStage before = consumer_stage & valid_mask;
    const bool need_alias = state.encoder_aliased || aliased_read;
    const GpuStage already_satisfied =
        need_alias ? state.encoder_satisfied_alias_consumers : state.encoder_satisfied_consumers;
    const GpuStage unsatisfied = before & ~already_satisfied;
    if (after != GpuStage::kNone && unsatisfied != GpuStage::kNone) {
      const BarrierVisibility vis =
          need_alias ? BarrierVisibility::kDeviceAndAlias : BarrierVisibility::kDevice;
      // Only mark satisfied when no unsynchronizable Fragment/Tile write remains in this encoder.
      if (unsyncable_after == GpuStage::kNone) {
        state.encoder_satisfied_consumers |= unsatisfied;
        if (need_alias) {
          state.encoder_satisfied_alias_consumers |= unsatisfied;
        }
      }
      ++stats_.intrapass_barriers;
      RecordVisibilityStats(vis);
      return BarrierRecord{
          .kind = BarrierKind::kIntraPass,
          .after_stages = after,
          .before_stages = unsatisfied,
          .visibility = vis,
      };
    }
  }

  // Priority 2: Consumer queue barrier (write happened in an earlier encoder on the same queue).
  // Track satisfaction per consumer stage and alias level so satisfying e.g. kFragment never
  // wipes pending visibility for kVertex / kMesh / kDispatch or a subsequent aliased_read=true.
  if (state.queue_dirty_stages != GpuStage::kNone) {
    const bool need_alias = state.queue_aliased || aliased_read;
    const GpuStage already_satisfied =
        need_alias ? state.queue_satisfied_alias_consumers : state.queue_satisfied_consumers;
    const GpuStage unsatisfied = consumer_stage & ~already_satisfied;
    if (unsatisfied != GpuStage::kNone) {
      const BarrierVisibility vis =
          need_alias ? BarrierVisibility::kDeviceAndAlias : BarrierVisibility::kDevice;
      state.queue_satisfied_consumers |= unsatisfied;
      if (need_alias) {
        state.queue_satisfied_alias_consumers |= unsatisfied;
      }
      ++stats_.consumer_barriers;
      RecordVisibilityStats(vis);
      return BarrierRecord{
          .kind = BarrierKind::kConsumerQueue,
          .after_stages = state.queue_dirty_stages,
          .before_stages = unsatisfied,
          .visibility = vis,
      };
    }
  }

  ++stats_.elided_barriers;
  return BarrierRecord{};
}

std::size_t Metal4BarrierTracker::PlanReadBarriers(ResourceDomain domain, GpuStage consumer_stage,
                                                   bool aliased_read,
                                                   std::array<BarrierRecord, 2U>& out_records,
                                                   bool* out_requires_encoder_split) noexcept {
  out_records = {};
  if (out_requires_encoder_split != nullptr) {
    *out_requires_encoder_split = false;
  }
  const auto idx = static_cast<std::size_t>(domain);
  if (idx >= domain_count || consumer_stage == GpuStage::kNone) {
    ++stats_.elided_barriers;
    return 0U;
  }

  std::size_t count = 0U;
  DomainHazardState& state = domains_[idx];

  // Queue barrier first (synchronizes writes from earlier encoders on the queue).
  if (state.queue_dirty_stages != GpuStage::kNone) {
    const bool need_alias = state.queue_aliased || aliased_read;
    const GpuStage already_satisfied =
        need_alias ? state.queue_satisfied_alias_consumers : state.queue_satisfied_consumers;
    const GpuStage unsatisfied = consumer_stage & ~already_satisfied;
    if (unsatisfied != GpuStage::kNone) {
      const BarrierVisibility vis =
          need_alias ? BarrierVisibility::kDeviceAndAlias : BarrierVisibility::kDevice;
      state.queue_satisfied_consumers |= unsatisfied;
      if (need_alias) {
        state.queue_satisfied_alias_consumers |= unsatisfied;
      }
      ++stats_.consumer_barriers;
      RecordVisibilityStats(vis);
      out_records[count++] = BarrierRecord{
          .kind = BarrierKind::kConsumerQueue,
          .after_stages = state.queue_dirty_stages,
          .before_stages = unsatisfied,
          .visibility = vis,
      };
    }
  }

  // Intra-pass barrier second (synchronizes writes from earlier draws/dispatches in THIS encoder).
  // On MTL4RenderCommandEncoder, Fragment/Tile writes CANNOT be synchronized by kIntraPass; never
  // mark them satisfied and signal *out_requires_encoder_split so caller splits for kConsumerQueue.
  if (state.encoder_dirty_stages != GpuStage::kNone && active_encoder_ != EncoderDomain::kNone) {
    const GpuStage valid_mask = ValidStagesForEncoder(active_encoder_);
    const GpuStage valid_after = ValidIntraPassAfterStagesForEncoder(active_encoder_);
    const GpuStage after = state.encoder_dirty_stages & valid_after;
    const GpuStage unsyncable_after = (state.encoder_dirty_stages & valid_mask) & ~valid_after;
    const GpuStage before = consumer_stage & valid_mask;
    const bool need_alias = state.encoder_aliased || aliased_read;
    const GpuStage already_satisfied =
        need_alias ? state.encoder_satisfied_alias_consumers : state.encoder_satisfied_consumers;
    const GpuStage unsatisfied = before & ~already_satisfied;
    if (unsyncable_after != GpuStage::kNone && unsatisfied != GpuStage::kNone &&
        out_requires_encoder_split != nullptr) {
      *out_requires_encoder_split = true;
    }
    if (after != GpuStage::kNone && unsatisfied != GpuStage::kNone) {
      const BarrierVisibility vis =
          need_alias ? BarrierVisibility::kDeviceAndAlias : BarrierVisibility::kDevice;
      if (unsyncable_after == GpuStage::kNone) {
        state.encoder_satisfied_consumers |= unsatisfied;
        if (need_alias) {
          state.encoder_satisfied_alias_consumers |= unsatisfied;
        }
      }
      ++stats_.intrapass_barriers;
      RecordVisibilityStats(vis);
      out_records[count++] = BarrierRecord{
          .kind = BarrierKind::kIntraPass,
          .after_stages = after,
          .before_stages = unsatisfied,
          .visibility = vis,
      };
    }
  }

  if (count == 0U) {
    ++stats_.elided_barriers;
  }
  return count;
}

BarrierRecord Metal4BarrierTracker::PlanProducerBarrier(ResourceDomain domain,
                                                        GpuStage after_stages,
                                                        GpuStage before_queue_stages,
                                                        BarrierVisibility visibility) noexcept {
  if (after_stages == GpuStage::kNone || before_queue_stages == GpuStage::kNone) {
    ++stats_.elided_barriers;
    return BarrierRecord{};
  }

  const auto idx = static_cast<std::size_t>(domain);
  if (idx < domain_count) {
    DomainHazardState& state = domains_[idx];
    // Per Metal 4.1 (MTL4CommandEncoder.h), barrierAfterStages:beforeQueueStages: synchronizes
    // subsequent encoders ONLY for before_queue_stages (NOT same-encoder draws and NOT other
    // consumer stages). Keep encoder_dirty_stages intact for intra-pass readers, and record which
    // downstream queue stages are satisfied once EndEncoder promotes the write.
    const bool flushes_device = HasVisibility(visibility, BarrierVisibility::kDevice);
    const bool flushes_alias = HasVisibility(visibility, BarrierVisibility::kResourceAlias);
    if (flushes_device) {
      state.producer_flushed_stages |= after_stages;
      state.producer_satisfied_queue_consumers |= before_queue_stages;
      if (flushes_alias) {
        state.producer_satisfied_queue_alias_consumers |= before_queue_stages;
      }
    }
  }

  ++stats_.producer_barriers;
  RecordVisibilityStats(visibility);
  return BarrierRecord{
      .kind = BarrierKind::kProducerQueue,
      .after_stages = after_stages,
      .before_stages = before_queue_stages,
      .visibility = visibility,
  };
}

BarrierRecord Metal4BarrierTracker::PlanExecutionBarrier(GpuStage after_stages,
                                                         GpuStage before_stages,
                                                         bool intra_pass) noexcept {
  if (after_stages == GpuStage::kNone || before_stages == GpuStage::kNone) {
    ++stats_.elided_barriers;
    return BarrierRecord{};
  }
  if (intra_pass) {
    const GpuStage valid_mask = ValidStagesForEncoder(active_encoder_);
    const GpuStage valid_after = ValidIntraPassAfterStagesForEncoder(active_encoder_);
    const GpuStage after = after_stages & valid_after;
    const GpuStage before = before_stages & valid_mask;
    if (after == GpuStage::kNone || before == GpuStage::kNone) {
      ++stats_.elided_barriers;
      return BarrierRecord{};
    }
    ++stats_.intrapass_barriers;
    return BarrierRecord{
        .kind = BarrierKind::kIntraPass,
        .after_stages = after,
        .before_stages = before,
        .visibility = BarrierVisibility::kNone,
    };
  }
  ++stats_.consumer_barriers;
  return BarrierRecord{
      .kind = BarrierKind::kConsumerQueue,
      .after_stages = after_stages,
      .before_stages = before_stages,
      .visibility = BarrierVisibility::kNone,
  };
}

void Metal4BarrierTracker::RecordVisibilityStats(BarrierVisibility visibility) noexcept {
  if (HasVisibility(visibility, BarrierVisibility::kDevice)) {
    ++stats_.device_flushes;
  }
  if (HasVisibility(visibility, BarrierVisibility::kResourceAlias)) {
    ++stats_.alias_flushes;
  }
}

MTLStages ToMtlStages(GpuStage stages) noexcept {
  MTLStages out = 0;
  if (HasStage(stages, GpuStage::kVertex)) {
    out |= MTLStageVertex;
  }
  if (HasStage(stages, GpuStage::kFragment)) {
    out |= MTLStageFragment;
  }
  if (HasStage(stages, GpuStage::kTile)) {
    out |= MTLStageTile;
  }
  if (HasStage(stages, GpuStage::kObject)) {
    out |= MTLStageObject;
  }
  if (HasStage(stages, GpuStage::kMesh)) {
    out |= MTLStageMesh;
  }
  if (HasStage(stages, GpuStage::kResourceState)) {
    out |= MTLStageResourceState;
  }
  if (HasStage(stages, GpuStage::kDispatch)) {
    out |= MTLStageDispatch;
  }
  if (HasStage(stages, GpuStage::kBlit)) {
    out |= MTLStageBlit;
  }
  return out;
}

MTL4VisibilityOptions ToMtl4Visibility(BarrierVisibility visibility) noexcept {
  MTL4VisibilityOptions out = MTL4VisibilityOptionNone;
  if (HasVisibility(visibility, BarrierVisibility::kDevice)) {
    out |= MTL4VisibilityOptionDevice;
  }
  if (HasVisibility(visibility, BarrierVisibility::kResourceAlias)) {
    out |= MTL4VisibilityOptionResourceAlias;
  }
  return out;
}

void EmitBarrierOnEncoder(id<MTL4CommandEncoder> encoder, const BarrierRecord& record) noexcept {
  if (encoder == nil || record.IsNoOp()) {
    return;
  }
  const MTLStages after = ToMtlStages(record.after_stages);
  const MTLStages before = ToMtlStages(record.before_stages);
  if (after == 0 || before == 0) {
    return;
  }
  const MTL4VisibilityOptions vis = ToMtl4Visibility(record.visibility);
  switch (record.kind) {
    case BarrierKind::kConsumerQueue:
      [encoder barrierAfterQueueStages:after beforeStages:before visibilityOptions:vis];
      break;
    case BarrierKind::kProducerQueue:
      [encoder barrierAfterStages:after beforeQueueStages:before visibilityOptions:vis];
      break;
    case BarrierKind::kIntraPass: {
      MTLStages eff_after = after;
      if ([encoder conformsToProtocol:@protocol(MTL4RenderCommandEncoder)]) {
        eff_after &= (MTLStageVertex | MTLStageObject | MTLStageMesh);
      }
      if (eff_after != 0) {
        [encoder barrierAfterEncoderStages:eff_after
                       beforeEncoderStages:before
                         visibilityOptions:vis];
      }
      break;
    }
    case BarrierKind::kNone:
      break;
  }
}

std::size_t EmitReadBarriersOnEncoder(id<MTL4CommandEncoder> encoder,
                                      Metal4BarrierTracker* barrier_tracker, ResourceDomain domain,
                                      GpuStage consumer_stage, bool aliased_read,
                                      bool* out_requires_encoder_split) noexcept {
  if (out_requires_encoder_split != nullptr) {
    *out_requires_encoder_split = false;
  }
  if (encoder == nil || barrier_tracker == nullptr) {
    return 0U;
  }
  std::array<BarrierRecord, 2U> records{};
  const std::size_t count = barrier_tracker->PlanReadBarriers(domain, consumer_stage, aliased_read,
                                                              records, out_requires_encoder_split);
  for (std::size_t i = 0U; i < count; ++i) {
    EmitBarrierOnEncoder(encoder, records[i]);
  }
  return count;
}

}  // namespace xello::gpu::metal4
