// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/gpu/metal4/metal4_barrier_tracker.h"

#include "metal4_internal.h"

namespace xmetal::gpu::metal4 {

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
  // encoders know which queue stages must complete before reading.
  for (auto& state : domains_) {
    if (state.encoder_dirty_stages != GpuStage::kNone) {
      state.queue_dirty_stages |= state.encoder_dirty_stages;
      state.queue_aliased = state.queue_aliased || state.encoder_aliased;
      state.encoder_dirty_stages = GpuStage::kNone;
      state.encoder_aliased = false;
    }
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
  } else {
    state.queue_dirty_stages |= producer_stage;
    state.queue_aliased = state.queue_aliased || resource_aliased;
  }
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
  if (state.encoder_dirty_stages != GpuStage::kNone && active_encoder_ != EncoderDomain::kNone) {
    const GpuStage valid_mask = ValidStagesForEncoder(active_encoder_);
    const GpuStage after = state.encoder_dirty_stages & valid_mask;
    const GpuStage before = consumer_stage & valid_mask;
    if (after != GpuStage::kNone && before != GpuStage::kNone) {
      const BarrierVisibility vis = (state.encoder_aliased || aliased_read)
                                        ? BarrierVisibility::kDeviceAndAlias
                                        : BarrierVisibility::kDevice;
      state.encoder_dirty_stages = GpuStage::kNone;
      state.encoder_aliased = false;
      ++stats_.intrapass_barriers;
      RecordVisibilityStats(vis);
      return BarrierRecord{
          .kind = BarrierKind::kIntraPass,
          .after_stages = after,
          .before_stages = before,
          .visibility = vis,
      };
    }
  }

  // Priority 2: Consumer queue barrier (write happened in an earlier encoder on the same queue).
  if (state.queue_dirty_stages != GpuStage::kNone) {
    const BarrierVisibility vis = (state.queue_aliased || aliased_read)
                                      ? BarrierVisibility::kDeviceAndAlias
                                      : BarrierVisibility::kDevice;
    const GpuStage after = state.queue_dirty_stages;
    state.queue_dirty_stages = GpuStage::kNone;
    state.queue_aliased = false;
    ++stats_.consumer_barriers;
    RecordVisibilityStats(vis);
    return BarrierRecord{
        .kind = BarrierKind::kConsumerQueue,
        .after_stages = after,
        .before_stages = consumer_stage,
        .visibility = vis,
    };
  }

  ++stats_.elided_barriers;
  return BarrierRecord{};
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
    // Producer barrier flushes encoder writes to the requested visibility point so subsequent
    // encoders on the queue do not need a duplicate consumer barrier for the same stages.
    state.encoder_dirty_stages &= ~after_stages;
    if (state.encoder_dirty_stages == GpuStage::kNone) {
      state.encoder_aliased = false;
    }
    state.queue_dirty_stages &= ~after_stages;
    if (state.queue_dirty_stages == GpuStage::kNone) {
      state.queue_aliased = false;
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
    const GpuStage after = after_stages & valid_mask;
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
    case BarrierKind::kIntraPass:
      [encoder barrierAfterEncoderStages:after beforeEncoderStages:before visibilityOptions:vis];
      break;
    case BarrierKind::kNone:
      break;
  }
}

}  // namespace xmetal::gpu::metal4
