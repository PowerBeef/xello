// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace xello::gpu::metal4 {

// Pure C++23 stage bitmask mapping 1:1 onto Metal 4 MTLStages (zero Metal headers exposed).
enum class GpuStage : std::uint8_t {
  kNone = 0U,
  kVertex = 1U << 0U,
  kFragment = 1U << 1U,
  kTile = 1U << 2U,
  kObject = 1U << 3U,
  kMesh = 1U << 4U,
  kResourceState = 1U << 5U,
  kDispatch = 1U << 6U,
  kBlit = 1U << 7U,

  kAllRender = 0x1FU,   // kVertex | kFragment | kTile | kObject | kMesh
  kAllCompute = 0xC0U,  // kDispatch | kBlit
  kAll = 0xFFU,         // kAllRender | kAllCompute | kResourceState
};

[[nodiscard]] constexpr GpuStage operator|(GpuStage lhs, GpuStage rhs) noexcept {
  return static_cast<GpuStage>(static_cast<std::uint32_t>(lhs) | static_cast<std::uint32_t>(rhs));
}

[[nodiscard]] constexpr GpuStage operator&(GpuStage lhs, GpuStage rhs) noexcept {
  return static_cast<GpuStage>(static_cast<std::uint32_t>(lhs) & static_cast<std::uint32_t>(rhs));
}

[[nodiscard]] constexpr GpuStage operator~(GpuStage value) noexcept {
  return static_cast<GpuStage>(~static_cast<std::uint32_t>(value));
}

constexpr GpuStage& operator|=(GpuStage& lhs, GpuStage rhs) noexcept {
  lhs = lhs | rhs;
  return lhs;
}

constexpr GpuStage& operator&=(GpuStage& lhs, GpuStage rhs) noexcept {
  lhs = lhs & rhs;
  return lhs;
}

[[nodiscard]] constexpr bool HasStage(GpuStage mask, GpuStage flag) noexcept {
  return (static_cast<std::uint32_t>(mask) & static_cast<std::uint32_t>(flag)) != 0U;
}

// Pure C++23 cache coherence flags mapping 1:1 onto MTL4VisibilityOptions.
enum class BarrierVisibility : std::uint8_t {
  kNone = 0U,
  kDevice = 1U << 0U,
  kResourceAlias = 1U << 1U,
  kDeviceAndAlias = kDevice | kResourceAlias,
};

[[nodiscard]] constexpr BarrierVisibility operator|(BarrierVisibility lhs,
                                                    BarrierVisibility rhs) noexcept {
  return static_cast<BarrierVisibility>(static_cast<std::uint8_t>(lhs) |
                                        static_cast<std::uint8_t>(rhs));
}

[[nodiscard]] constexpr bool HasVisibility(BarrierVisibility mask,
                                           BarrierVisibility flag) noexcept {
  return (static_cast<std::uint8_t>(mask) & static_cast<std::uint8_t>(flag)) != 0U;
}

enum class BarrierKind : std::uint8_t {
  kNone = 0U,
  kConsumerQueue = 1U,  // barrierAfterQueueStages:beforeStages:visibilityOptions:
  kProducerQueue = 2U,  // barrierAfterStages:beforeQueueStages:visibilityOptions:
  kIntraPass = 3U,      // barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:
};

enum class EncoderDomain : std::uint8_t {
  kNone = 0U,
  kRender = 1U,
  kCompute = 2U,
};

enum class ResourceDomain : std::uint8_t {
  kGuestRam = 0U,
  kRenderTarget = 1U,
  kTextureCache = 2U,
  kEdramBuffer = 3U,
  kStagingBuffer = 4U,
  kCount = 5U,
};

struct BarrierRecord {
  BarrierKind kind = BarrierKind::kNone;
  GpuStage after_stages = GpuStage::kNone;
  GpuStage before_stages = GpuStage::kNone;
  BarrierVisibility visibility = BarrierVisibility::kNone;

  [[nodiscard]] constexpr bool IsNoOp() const noexcept {
    return kind == BarrierKind::kNone || after_stages == GpuStage::kNone ||
           before_stages == GpuStage::kNone;
  }

  [[nodiscard]] constexpr bool operator==(const BarrierRecord&) const noexcept = default;
};

struct BarrierTrackerStats {
  std::uint64_t consumer_barriers = 0U;
  std::uint64_t producer_barriers = 0U;
  std::uint64_t intrapass_barriers = 0U;
  std::uint64_t elided_barriers = 0U;
  std::uint64_t device_flushes = 0U;
  std::uint64_t alias_flushes = 0U;

  [[nodiscard]] constexpr bool operator==(const BarrierTrackerStats&) const noexcept = default;
};

// Centralized explicit Metal 4.1 stage-to-stage hazard & cache-coherence tracker.
// Tracks producer writes per ResourceDomain across render/compute encoders and emits minimal
// consumer, producer, and intra-pass barriers with exact MTL4VisibilityOptions.
class Metal4BarrierTracker {
 public:
  Metal4BarrierTracker() = default;

  void Reset() noexcept;

  void BeginCommandBuffer() noexcept;
  void EndCommandBuffer() noexcept;

  void BeginEncoder(EncoderDomain domain) noexcept;
  void EndEncoder() noexcept;

  // Records a GPU write into a resource domain by producer_stage inside the active encoder.
  void RecordWrite(ResourceDomain domain, GpuStage producer_stage,
                   bool resource_aliased = false) noexcept;

  // Plans the minimal barrier required before consumer_stage reads from domain (either intra-pass
  // if produced in the current encoder, queue consumer barrier if produced in an earlier encoder,
  // or no-op if already coherent). Clears satisfied hazard bits to elide duplicate barriers.
  // NOTE: Prefer PlanReadBarriers() so cross-encoder kConsumerQueue barriers are never dropped
  // when intra-encoder writes also exist.
  [[nodiscard]] BarrierRecord PlanReadBarrier(ResourceDomain domain, GpuStage consumer_stage,
                                              bool aliased_read = false) noexcept;

  // Plans all barriers required before consumer_stage reads from domain (handles cases where
  // both an earlier encoder and the active encoder wrote to the same domain). Returns the count
  // of non-noop records written into out_records (0, 1, or 2).
  // When the active encoder is a render encoder and has unsynchronizable Fragment/Tile writes to
  // domain (which MTL4RenderCommandEncoder::barrierAfterEncoderStages cannot synchronize), those
  // Fragment/Tile writes are NEVER marked satisfied and *out_requires_encoder_split is set to true
  // so the caller can split the render encoder and emit a kConsumerQueue barrier.
  [[nodiscard]] std::size_t PlanReadBarriers(ResourceDomain domain, GpuStage consumer_stage,
                                             bool aliased_read,
                                             std::array<BarrierRecord, 2U>& out_records,
                                             bool* out_requires_encoder_split = nullptr) noexcept;

  // Returns true if the active render encoder has unsynchronizable Fragment/Tile writes to domain
  // that require splitting the render encoder (EndEncoder + new render encoder + kConsumerQueue
  // barrier) before consumer_stage reads domain.
  [[nodiscard]] bool NeedsRenderEncoderSplitForRead(ResourceDomain domain, GpuStage consumer_stage,
                                                    bool aliased_read = false) const noexcept;

  // Plans an explicit producer barrier (e.g., memexport or tile resolve -> subsequent encoders)
  // and records which downstream queue stages were satisfied by the producer flush.
  [[nodiscard]] BarrierRecord PlanProducerBarrier(ResourceDomain domain, GpuStage after_stages,
                                                  GpuStage before_queue_stages,
                                                  BarrierVisibility visibility) noexcept;

  // Plans a pure execution-ordering barrier (MTL4VisibilityOptionNone) between stages.
  [[nodiscard]] BarrierRecord PlanExecutionBarrier(GpuStage after_stages, GpuStage before_stages,
                                                   bool intra_pass) noexcept;

  // Returns the valid stage mask for an encoder domain (prevents Metal validation errors on
  // intra-pass barriers).
  [[nodiscard]] static constexpr GpuStage ValidStagesForEncoder(EncoderDomain domain) noexcept {
    switch (domain) {
      case EncoderDomain::kRender:
        return GpuStage::kAllRender;
      case EncoderDomain::kCompute:
        return GpuStage::kAllCompute;
      case EncoderDomain::kNone:
        return GpuStage::kNone;
    }
    return GpuStage::kNone;
  }

  // Returns the valid `afterEncoderStages` mask for intra-pass barriers on an encoder domain.
  // On Apple Silicon TBDR MTL4RenderCommandEncoder, only geometry stages (Vertex | Object | Mesh)
  // are valid in barrierAfterEncoderStages; Fragment/Tile require splitting the render encoder.
  [[nodiscard]] static constexpr GpuStage ValidIntraPassAfterStagesForEncoder(
      EncoderDomain domain) noexcept {
    switch (domain) {
      case EncoderDomain::kRender:
        return GpuStage::kVertex | GpuStage::kObject | GpuStage::kMesh;
      case EncoderDomain::kCompute:
        return GpuStage::kAllCompute;
      case EncoderDomain::kNone:
        return GpuStage::kNone;
    }
    return GpuStage::kNone;
  }

  [[nodiscard]] EncoderDomain active_encoder() const noexcept { return active_encoder_; }
  [[nodiscard]] BarrierTrackerStats Stats() const noexcept { return stats_; }

 private:
  struct DomainHazardState {
    GpuStage queue_dirty_stages = GpuStage::kNone;
    bool queue_aliased = false;
    GpuStage queue_satisfied_consumers = GpuStage::kNone;
    GpuStage queue_satisfied_alias_consumers = GpuStage::kNone;

    GpuStage encoder_dirty_stages = GpuStage::kNone;
    bool encoder_aliased = false;
    GpuStage encoder_satisfied_consumers = GpuStage::kNone;
    GpuStage encoder_satisfied_alias_consumers = GpuStage::kNone;

    // Downstream queue stages already satisfied by an explicit PlanProducerBarrier inside the
    // active encoder (applied when EndEncoder promotes encoder writes to queue-dirty state).
    GpuStage producer_flushed_stages = GpuStage::kNone;
    GpuStage producer_satisfied_queue_consumers = GpuStage::kNone;
    GpuStage producer_satisfied_queue_alias_consumers = GpuStage::kNone;
  };

  void RecordVisibilityStats(BarrierVisibility visibility) noexcept;

  static constexpr std::size_t domain_count = static_cast<std::size_t>(ResourceDomain::kCount);

  EncoderDomain active_encoder_ = EncoderDomain::kNone;
  std::array<DomainHazardState, domain_count> domains_{};
  BarrierTrackerStats stats_{};
};

}  // namespace xello::gpu::metal4
