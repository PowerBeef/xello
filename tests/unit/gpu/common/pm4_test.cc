// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/common/pm4.h"

#include "xello/gpu/common/command_processor.h"
#include "xello/gpu/common/registers.h"
#include "xello/gpu/common/texture_tiling.h"
#include "xello/gpu/common/xenos.h"
#include "xello/memory/memory.h"

#include <atomic>
#include <bit>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <thread>
#include <utility>
#include <vector>

namespace xello::gpu {
namespace {

struct RecordedShaderLoad {
  ShaderType type = ShaderType::kVertex;
  std::uint32_t guest_addr = 0U;
  std::vector<std::uint32_t> words;
};

struct RecordedDraw {
  PrimitiveType primitive_type = PrimitiveType::kNone;
  MajorMode major_mode = MajorMode::kExplicit;
  IndexSource index_source = IndexSource::kAutoIndex;
  IndexFormat index_format = IndexFormat::kInt16;
  Endian index_endian = Endian::kNone;
  std::uint32_t index_count = 0U;
  std::uint32_t index_buffer_phys_addr = 0U;
  std::uint32_t index_buffer_size_words = 0U;
  std::vector<std::uint32_t> inline_indices;
  std::int32_t base_vertex = 0;
  std::uint32_t min_vertex_index = 0U;
  std::uint32_t max_vertex_index = 0U;
  std::uint32_t viz_query_info = 0U;
  bool is_indexed = false;
};

struct RecordedMemWrite {
  std::uint32_t physical_addr = 0U;
  std::uint64_t value = 0U;
  bool is_64bit = false;
  Endian endian = Endian::kNone;
};

struct RecordedSwap {
  std::uint32_t frontbuffer_ptr = 0U;
  std::uint32_t width = 0U;
  std::uint32_t height = 0U;
};

struct RecordedZpdEvent {
  std::uint32_t event_type = 0U;
  std::uint32_t guest_addr = 0U;
};

class RecordingCommandBackend final : public ICommandBackend {
 public:
  void OnShaderLoad(ShaderType type, std::uint32_t guest_addr,
                    std::span<const std::uint32_t> ucode_words) override {
    std::scoped_lock lock(mutex_);
    shaders_.push_back(RecordedShaderLoad{
        .type = type,
        .guest_addr = guest_addr,
        .words = std::vector<std::uint32_t>(ucode_words.begin(), ucode_words.end()),
    });
  }

  void OnDraw(const DrawCallInfo& info) override {
    std::scoped_lock lock(mutex_);
    draws_.push_back(RecordedDraw{
        .primitive_type = info.primitive_type,
        .major_mode = info.major_mode,
        .index_source = info.index_source,
        .index_format = info.index_format,
        .index_endian = info.index_endian,
        .index_count = info.index_count,
        .index_buffer_phys_addr = info.index_buffer_phys_addr,
        .index_buffer_size_words = info.index_buffer_size_words,
        .inline_indices =
            std::vector<std::uint32_t>(info.inline_indices.begin(), info.inline_indices.end()),
        .base_vertex = info.base_vertex,
        .min_vertex_index = info.min_vertex_index,
        .max_vertex_index = info.max_vertex_index,
        .viz_query_info = info.viz_query_info,
        .is_indexed = info.is_indexed(),
    });
  }

  void OnResolve(const ResolveInfo& info) override {
    std::scoped_lock lock(mutex_);
    resolves_.push_back(info);
  }

  void OnMemoryWrite(std::uint32_t physical_addr, std::uint64_t value, bool is_64bit,
                     Endian endian) override {
    std::scoped_lock lock(mutex_);
    mem_writes_.push_back(RecordedMemWrite{
        .physical_addr = physical_addr,
        .value = value,
        .is_64bit = is_64bit,
        .endian = endian,
    });
  }

  void OnEventWrite(std::uint32_t event_type) override {
    std::scoped_lock lock(mutex_);
    events_.push_back(event_type);
  }

  void OnSwap(std::uint32_t frontbuffer_ptr, std::uint32_t width, std::uint32_t height) override {
    std::scoped_lock lock(mutex_);
    swaps_.push_back(RecordedSwap{
        .frontbuffer_ptr = frontbuffer_ptr,
        .width = width,
        .height = height,
    });
  }

  void OnSwapSurface(const SwapSurfaceInfo& info) override {
    {
      std::scoped_lock lock(mutex_);
      swap_surfaces_.push_back(info);
    }
    OnSwap(info.frontbuffer_ptr, info.width, info.height);
  }

  void OnFlushPendingWork() override {
    flush_count_.fetch_add(1U, std::memory_order_acq_rel);
    std::function<void()> hook;
    {
      std::scoped_lock lock(mutex_);
      hook = flush_hook_;
    }
    if (hook) {
      hook();
    }
  }

  void OnInterrupt(std::uint32_t cpu_mask) override {
    std::scoped_lock lock(mutex_);
    interrupts_.push_back(cpu_mask);
  }

  void OnInvalidateState(std::uint32_t state_mask) override {
    std::scoped_lock lock(mutex_);
    invalidates_.push_back(state_mask);
  }

  void OnVizQuery(const VizQueryInfo& info) override {
    std::function<void(const VizQueryInfo&)> hook;
    {
      std::scoped_lock lock(mutex_);
      viz_queries_.push_back(info);
      hook = viz_query_hook_;
    }
    if (hook) {
      hook(info);
    }
  }

  void OnEventWriteZpd(std::uint32_t event_type, std::uint32_t guest_addr) override {
    std::function<void(std::uint32_t, std::uint32_t)> hook;
    {
      std::scoped_lock lock(mutex_);
      zpd_events_.push_back(RecordedZpdEvent{.event_type = event_type, .guest_addr = guest_addr});
      hook = zpd_hook_;
    }
    if (hook) {
      hook(event_type, guest_addr);
    }
  }

  void SetVizQueryHook(std::function<void(const VizQueryInfo&)> hook) {
    std::scoped_lock lock(mutex_);
    viz_query_hook_ = std::move(hook);
  }

  void SetZpdHook(std::function<void(std::uint32_t, std::uint32_t)> hook) {
    std::scoped_lock lock(mutex_);
    zpd_hook_ = std::move(hook);
  }

  void SetFlushHook(std::function<void()> hook) {
    std::scoped_lock lock(mutex_);
    flush_hook_ = std::move(hook);
  }

  std::vector<RecordedShaderLoad> Shaders() const {
    std::scoped_lock lock(mutex_);
    return shaders_;
  }
  std::vector<RecordedDraw> Draws() const {
    std::scoped_lock lock(mutex_);
    return draws_;
  }
  std::vector<ResolveInfo> Resolves() const {
    std::scoped_lock lock(mutex_);
    return resolves_;
  }
  std::vector<RecordedMemWrite> MemWrites() const {
    std::scoped_lock lock(mutex_);
    return mem_writes_;
  }
  std::vector<std::uint32_t> Events() const {
    std::scoped_lock lock(mutex_);
    return events_;
  }
  std::vector<RecordedSwap> Swaps() const {
    std::scoped_lock lock(mutex_);
    return swaps_;
  }
  std::vector<SwapSurfaceInfo> SwapSurfaces() const {
    std::scoped_lock lock(mutex_);
    return swap_surfaces_;
  }
  std::vector<std::uint32_t> Interrupts() const {
    std::scoped_lock lock(mutex_);
    return interrupts_;
  }
  std::vector<std::uint32_t> Invalidates() const {
    std::scoped_lock lock(mutex_);
    return invalidates_;
  }
  std::vector<VizQueryInfo> VizQueries() const {
    std::scoped_lock lock(mutex_);
    return viz_queries_;
  }
  std::vector<RecordedZpdEvent> ZpdEvents() const {
    std::scoped_lock lock(mutex_);
    return zpd_events_;
  }
  std::uint32_t FlushCount() const noexcept { return flush_count_.load(std::memory_order_acquire); }

 private:
  mutable std::mutex mutex_;
  std::vector<RecordedShaderLoad> shaders_;
  std::vector<RecordedDraw> draws_;
  std::vector<ResolveInfo> resolves_;
  std::vector<RecordedMemWrite> mem_writes_;
  std::vector<std::uint32_t> events_;
  std::vector<RecordedSwap> swaps_;
  std::vector<SwapSurfaceInfo> swap_surfaces_;
  std::vector<std::uint32_t> interrupts_;
  std::vector<std::uint32_t> invalidates_;
  std::vector<VizQueryInfo> viz_queries_;
  std::vector<RecordedZpdEvent> zpd_events_;
  std::function<void(const VizQueryInfo&)> viz_query_hook_;
  std::function<void(std::uint32_t, std::uint32_t)> zpd_hook_;
  std::function<void()> flush_hook_;
  std::atomic<std::uint32_t> flush_count_{0U};
};

// Writes a big-endian stream of 32-bit words into a circular ring buffer starting at wptr,
// returning the wrapped next write pointer.
std::uint32_t WriteRingWords(xello::memory::Memory& mem, std::uint32_t rb_base,
                             std::uint32_t rb_size_dwords, std::uint32_t wptr,
                             std::span<const std::uint32_t> words) {
  const std::uint32_t mask = rb_size_dwords - 1U;
  for (std::uint32_t word : words) {
    mem.Write<std::uint32_t>(rb_base + ((wptr & mask) * 4U), word);
    wptr = (wptr + 1U) & mask;
  }
  return wptr;
}

void WriteBufferWords(xello::memory::Memory& mem, std::uint32_t base_addr,
                      std::span<const std::uint32_t> words) {
  for (std::size_t i = 0U; i < words.size(); ++i) {
    mem.Write<std::uint32_t>(base_addr + static_cast<std::uint32_t>(i * 4U), words[i]);
  }
}

}  // namespace

TEST_CASE("Xenos hardware constants, enums, and endian swap helpers", "[gpu][pm4]") {
  CHECK(edram_size_bytes == 10U * 1024U * 1024U);
  CHECK(edram_tile_count == 2048U);
  CHECK(edram_tile_bytes == 5120U);
  CHECK(edram_tile_width_samples == 80U);
  CHECK(edram_tile_height_samples == 16U);
  CHECK(edram_depth_column_swap_width == 40U);

  constexpr std::uint32_t sample = 0x12345678U;
  CHECK(GpuEndianSwap32(sample, Endian::kNone) == 0x12345678U);
  CHECK(GpuEndianSwap32(sample, Endian::k8in16) == 0x34127856U);
  CHECK(GpuEndianSwap32(sample, Endian::k8in32) == 0x78563412U);
  CHECK(GpuEndianSwap32(sample, Endian::k16in32) == 0x56781234U);

  for (Endian mode : {Endian::kNone, Endian::k8in16, Endian::k8in32, Endian::k16in32}) {
    CHECK(GpuEndianSwap32(GpuEndianSwap32(sample, mode), mode) == sample);
  }

  CHECK(GpuEndianSwap16(0x1234U, Endian::kNone) == 0x1234U);
  CHECK(GpuEndianSwap16(0x1234U, Endian::k8in16) == 0x3412U);
  CHECK(GpuEndianSwap16(0x1234U, Endian::k8in32) == 0x3412U);
  CHECK(GpuEndianSwap16(0x1234U, Endian::k16in32) == 0x1234U);

  CHECK(ColorRenderTargetFormatToColorFormat(ColorRenderTargetFormat::k_8_8_8_8) ==
        ColorFormat::k_8_8_8_8);
  CHECK(ColorRenderTargetFormatToColorFormat(ColorRenderTargetFormat::k_2_10_10_10_FLOAT) ==
        ColorFormat::k_2_10_10_10_FLOAT);
  CHECK(ColorRenderTargetFormatToColorFormat(ColorRenderTargetFormat::k_16_16_16_16_FLOAT) ==
        ColorFormat::k_16_16_16_16_FLOAT);
  CHECK(ColorRenderTargetFormatToColorFormat(ColorRenderTargetFormat::k_32_FLOAT) ==
        ColorFormat::k_32_FLOAT);
  CHECK_FALSE(IsColorRenderTargetFormat64Bpp(ColorRenderTargetFormat::k_8_8_8_8));
  CHECK_FALSE(IsColorRenderTargetFormat64Bpp(ColorRenderTargetFormat::k_2_10_10_10_AS_16_16_16_16));
  CHECK_FALSE(
      IsColorRenderTargetFormat64Bpp(ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16));
  CHECK(IsColorRenderTargetFormat64Bpp(ColorRenderTargetFormat::k_16_16_16_16));
  CHECK(IsColorRenderTargetFormat64Bpp(ColorRenderTargetFormat::k_16_16_16_16_FLOAT));
  CHECK(IsColorRenderTargetFormat64Bpp(ColorRenderTargetFormat::k_32_32_FLOAT));

  CHECK(MsaaSampleCount(MsaaSamples::k1X) == 1U);
  CHECK(MsaaSampleCount(MsaaSamples::k2X) == 2U);
  CHECK(MsaaSampleCount(MsaaSamples::k4X) == 4U);

  CHECK(IsPatchPrimitiveType(PrimitiveType::kTrianglePatch));
  CHECK(IsPatchPrimitiveType(PrimitiveType::kQuadPatch));
  CHECK(IsPatchPrimitiveType(PrimitiveType::kLinePatch));
  CHECK_FALSE(IsPatchPrimitiveType(PrimitiveType::kTriangleList));
  CHECK(PrimitiveTypeName(PrimitiveType::kRectangleList) == "RectangleList");
  CHECK(PrimitiveTypeName(PrimitiveType::kTriangleList) == "TriangleList");

  // PM4 header encode/decode and comparison helpers.
  const std::uint32_t t0 = Pm4MakeType0Header(0x210FU, 6U, false);
  CHECK(Pm4GetPacketType(t0) == Pm4PacketType::kType0);
  CHECK(Pm4GetType0BaseIndex(t0) == 0x210FU);
  CHECK(Pm4GetType0Count(t0) == 6U);
  CHECK_FALSE(Pm4GetType0OneRegWrite(t0));

  const std::uint32_t t0_one = Pm4MakeType0Header(0x2000U, 4U, true);
  CHECK(Pm4GetType0OneRegWrite(t0_one));

  CHECK(Pm4GetPacketType(Pm4MakeType2Nop()) == Pm4PacketType::kType2);

  const std::uint32_t t3 = Pm4MakeType3Header(Pm4Opcode::kDrawIndx, 5U, true);
  CHECK(Pm4GetPacketType(t3) == Pm4PacketType::kType3);
  CHECK(Pm4GetType3Opcode(t3) == Pm4Opcode::kDrawIndx);
  CHECK(Pm4GetType3Count(t3) == 5U);
  CHECK(Pm4GetType3Predicate(t3));
  CHECK(Pm4OpcodeName(Pm4Opcode::kDrawIndx) == "PM4_DRAW_INDX");
  CHECK(Pm4OpcodeName(Pm4Opcode::kXeSwap) == "PM4_XE_SWAP");
  CHECK(Pm4OpcodeName(static_cast<Pm4Opcode>(0xFEU)) == "PM4_UNKNOWN");

  CHECK_FALSE(Pm4EvaluateCompare(Pm4WaitCompareFunc::kAlwaysFail, 5U, 5U));
  CHECK(Pm4EvaluateCompare(Pm4WaitCompareFunc::kLessThan, 4U, 5U));
  CHECK_FALSE(Pm4EvaluateCompare(Pm4WaitCompareFunc::kLessThan, 5U, 5U));
  CHECK(Pm4EvaluateCompare(Pm4WaitCompareFunc::kLessThanEqual, 5U, 5U));
  CHECK(Pm4EvaluateCompare(Pm4WaitCompareFunc::kEqual, 5U, 5U));
  CHECK(Pm4EvaluateCompare(Pm4WaitCompareFunc::kNotEqual, 4U, 5U));
  CHECK(Pm4EvaluateCompare(Pm4WaitCompareFunc::kGreaterThanEqual, 5U, 5U));
  CHECK(Pm4EvaluateCompare(Pm4WaitCompareFunc::kGreaterThan, 6U, 5U));
  CHECK(Pm4EvaluateCompare(Pm4WaitCompareFunc::kAlwaysPass, 0U, 99U));
}

TEST_CASE("RegisterFile covers 0x0000..0x4FFF, constants, typed accessors, dirty flags, and hooks",
          "[gpu][pm4]") {
  RegisterFile regs;
  CHECK(regs.dirty_flags() == static_cast<std::uint32_t>(RegisterDirtyFlag::kAll));
  CHECK(regs.ConsumeDirtyFlags() == static_cast<std::uint32_t>(RegisterDirtyFlag::kAll));
  CHECK(regs.dirty_flags() == 0U);
  CHECK(regs.raw_values().size() == register_file_size);

  // Core MMIO 0x0000..0x0FFF + out-of-range safety.
  regs.Write(Register::kScratchReg0, 0x11223344U);
  CHECK(regs.Read(Register::kScratchReg0) == 0x11223344U);
  CHECK(regs.HasDirty(RegisterDirtyFlag::kGeneral));
  CHECK(regs.IsRegisterDirty(Register::kScratchReg0));
  regs.ClearRegisterDirty(RegIndex(Register::kScratchReg0));
  CHECK_FALSE(regs.IsRegisterDirty(Register::kScratchReg0));
  regs.Write(register_file_size + 10U, 0xDEADBEEFU);
  CHECK(regs.Read(register_file_size + 10U) == 0U);
  CHECK_FALSE(regs.IsRegisterDirty(register_file_size + 10U));
  regs.ClearRegisterDirty(register_file_size + 10U);

  // 512 x float4 ALU constants (VS 0..255 at 0x4000..0x43FF, PS 0..255 at 0x4400..0x47FF).
  regs.ClearDirtyFlags();
  const Float4 vs_c7{.x = 1.5F, .y = -2.25F, .z = 3.0F, .w = 4.75F};
  const Float4 ps_c255{.x = 0.25F, .y = 0.5F, .z = 0.75F, .w = 1.0F};
  regs.SetFloat4Constant(7U, vs_c7);
  regs.SetFloat4Constant(256U + 255U, ps_c255);
  regs.SetFloat4Constant(512U, vs_c7);  // OOB ignored
  CHECK(regs.GetFloat4Constant(7U) == vs_c7);
  CHECK(regs.GetVsFloat4Constant(7U) == vs_c7);
  CHECK(regs.GetPsFloat4Constant(255U) == ps_c255);
  CHECK(regs.GetFloat4Constant(512U) == Float4{});
  CHECK(regs.GetVsFloat4Constant(256U) == Float4{});
  CHECK(regs.GetPsFloat4Constant(256U) == Float4{});
  CHECK(regs.ReadFloat(vs_const_base + (7U * 4U) + 1U) == Catch::Approx(-2.25F));
  CHECK(regs.AluConstantsRaw().size() == alu_const_dword_count);
  CHECK(regs.VsConstantsRaw().size() == 1024U);
  CHECK(regs.PsConstantsRaw().size() == 1024U);
  CHECK(regs.HasDirty(RegisterDirtyFlag::kAluConstants));

  // 8 bool constant words = 256 booleans (0x4900..0x4907).
  regs.ClearDirtyFlags();
  regs.SetBoolWord(0U, 0x00000005U);
  regs.SetBoolConstant(255U, true);
  regs.SetBoolConstant(0U, false);
  regs.SetBoolWord(8U, 0xFFFFFFFFU);  // OOB ignored
  regs.SetBoolConstant(256U, true);   // OOB ignored
  CHECK(regs.GetBoolWord(0U) == 0x00000004U);
  CHECK(regs.GetBoolWord(8U) == 0U);
  CHECK_FALSE(regs.GetBoolConstant(0U));
  CHECK(regs.GetBoolConstant(2U));
  CHECK(regs.GetBoolConstant(255U));
  CHECK_FALSE(regs.GetBoolConstant(256U));
  CHECK(regs.BoolWordsRaw()[7] == (1U << 31U));
  CHECK(regs.HasDirty(RegisterDirtyFlag::kBoolConstants));

  // 32 loop constants (0x4908..0x4927) with signed negative step.
  regs.ClearDirtyFlags();
  // count = 16, start = 4, step = -2 (0xFE)
  regs.SetLoopConstant(31U, (0xFEU << 16U) | (4U << 8U) | 16U);
  regs.SetLoopConstant(32U, 0xFFFFFFFFU);  // OOB ignored
  const LoopConstant loop = regs.GetLoopConstant(31U);
  CHECK(loop.count() == 16U);
  CHECK(loop.start() == 4U);
  CHECK(loop.step() == -2);
  CHECK(regs.GetLoopConstant(32U).raw == 0U);
  CHECK(regs.LoopConstantsRaw().size() == 32U);
  CHECK(regs.HasDirty(RegisterDirtyFlag::kLoopConstants));

  // Fetch constants: 32 texture (6 words) & 96 vertex (2 words) aliasing 0x4800..0x48BF.
  regs.ClearDirtyFlags();
  TextureFetchConstant tex{};
  tex.words[0] = (1U << 31U) | (40U << 22U) | 2U;  // tiled, pitch=40, type=2
  tex.words[1] = (0x12345U << 12U) | (static_cast<std::uint32_t>(Endian::k8in32) << 6U) |
                 static_cast<std::uint32_t>(TextureFormat::k_DXT5A);
  tex.words[2] = (719U << 13U) | 1279U;  // 1280 x 720
  tex.words[3] = PackTextureFetchSwizzle(0x688U);
  tex.words[4] = (5U << 6U) | (2U << 2U);
  tex.words[5] = (0x12350U << 12U) | (static_cast<std::uint32_t>(TextureDimension::k2D) << 9U);
  regs.SetTextureFetchConstant(0U, tex);
  regs.SetTextureFetchConstant(32U, tex);  // OOB ignored

  const TextureFetchConstant tex_out = regs.GetTextureFetchConstant(0U);
  CHECK(tex_out == tex);
  CHECK(tex_out.type() == 2U);
  CHECK(tex_out.tiled());
  CHECK(tex_out.pitch_tiles() == 40U);
  CHECK(tex_out.format() == TextureFormat::k_DXT5A);
  CHECK(tex_out.endian() == Endian::k8in32);
  CHECK(tex_out.base_address() == 0x12345000U);
  CHECK(tex_out.width_2d() == 1280U);
  CHECK(tex_out.height_2d() == 720U);
  CHECK(tex_out.swizzle() == 0x688U);
  CHECK(tex_out.mip_min_level() == 2U);
  CHECK(tex_out.mip_max_level() == 5U);
  CHECK(tex_out.dimension() == TextureDimension::k2D);
  CHECK(tex_out.mip_address() == 0x12350000U);
  CHECK(regs.GetTextureFetchConstant(32U) == TextureFetchConstant{});

  // Verify aliasing: slot 0 texture (6 dwords) overlays vertex slots 0, 1, 2 (2 dwords each).
  const VertexFetchConstant vf0_aliased = regs.GetVertexFetchConstant(0U);
  CHECK(vf0_aliased.words[0] == tex.words[0]);
  CHECK(vf0_aliased.words[1] == tex.words[1]);

  VertexFetchConstant vf{};
  vf.words[0] = 0x00400000U | 3U;  // addr 0x00400000, type=3
  vf.words[1] =
      (1U << 28U) | (2U << 26U) | (1024U << 2U) | static_cast<std::uint32_t>(Endian::k8in32);
  regs.SetVertexFetchConstant(95U, vf);
  regs.SetVertexFetchConstant(96U, vf);  // OOB ignored
  const VertexFetchConstant vf_out = regs.GetVertexFetchConstant(95U);
  CHECK(vf_out == vf);
  CHECK(vf_out.type() == 3U);
  CHECK(vf_out.address() == 0x00400000U);
  CHECK(vf_out.endian() == Endian::k8in32);
  CHECK(vf_out.size_dwords() == 1024U);
  CHECK(vf_out.request_size() == 2U);
  CHECK(vf_out.clamp_mode() == 1U);
  CHECK(regs.GetVertexFetchConstant(96U) == VertexFetchConstant{});
  CHECK(regs.FetchConstantsRaw().size() == fetch_const_dword_count);
  CHECK(regs.HasDirty(RegisterDirtyFlag::kFetchConstants));

  // Typed hardware register structs round-trip.
  SqProgramCntl prog{};
  prog.set_vs_regs(12U);
  prog.set_ps_regs(16U);
  prog.set_vs_resource(true);
  prog.set_ps_resource(true);
  prog.set_param_gen(true);
  prog.set_gen_index_pix(false);
  prog.set_vs_export_count(4U);
  prog.set_vs_export_mode(2U);
  prog.set_ps_export_mode(5U);
  prog.set_ps_export_z(true);
  prog.set_gen_index_vtx(true);
  regs.Write(Register::kSqProgramCntl, prog.raw);
  CHECK(regs.sq_program_cntl().vs_regs() == 12U);
  CHECK(regs.sq_program_cntl().ps_regs() == 16U);
  CHECK(regs.sq_program_cntl().vs_resource());
  CHECK(regs.sq_program_cntl().ps_resource());
  CHECK(regs.sq_program_cntl().param_gen());
  CHECK_FALSE(regs.sq_program_cntl().gen_index_pix());
  CHECK(regs.sq_program_cntl().vs_export_count() == 4U);
  CHECK(regs.sq_program_cntl().vs_export_mode() == 2U);
  CHECK(regs.sq_program_cntl().ps_export_z());
  CHECK(regs.sq_program_cntl().ps_export_mode() == 5U);
  CHECK(regs.sq_program_cntl().gen_index_vtx());
  CHECK(regs.HasDirty(RegisterDirtyFlag::kShaderConfig));

  SqContextMisc ctx_misc{};
  ctx_misc.set_inst_pred_optimize(true);
  ctx_misc.set_sc_output_screen_xy(true);
  ctx_misc.set_sc_sample_cntl(2U);
  ctx_misc.set_param_gen_pos(7U);
  ctx_misc.set_perf_counter_ref(true);
  ctx_misc.set_yield_optimize(true);
  ctx_misc.set_tx_cache_sel(true);
  regs.Write(Register::kSqContextMisc, ctx_misc.raw);
  CHECK(regs.sq_context_misc().inst_pred_optimize());
  CHECK(regs.sq_context_misc().sc_output_screen_xy());
  CHECK(regs.sq_context_misc().sc_sample_cntl() == 2U);
  CHECK(regs.sq_context_misc().param_gen_pos() == 7U);
  CHECK(regs.sq_context_misc().perf_counter_ref());
  CHECK(regs.sq_context_misc().yield_optimize());
  CHECK(regs.sq_context_misc().tx_cache_sel());

  // Viewport & Scissor & Rasterizer.
  regs.ClearDirtyFlags();
  regs.WriteFloat(Register::kPaClVportXScale, 640.0F);
  regs.WriteFloat(Register::kPaClVportXOffset, 640.0F);
  regs.WriteFloat(Register::kPaClVportYScale, -360.0F);
  regs.WriteFloat(Register::kPaClVportYOffset, 360.0F);
  regs.WriteFloat(Register::kPaClVportZScale, 1.0F);
  regs.WriteFloat(Register::kPaClVportZOffset, 0.0F);
  const ViewportState vp = regs.GetViewport();
  CHECK(vp.x_scale == Catch::Approx(640.0F));
  CHECK(vp.y_scale == Catch::Approx(-360.0F));
  CHECK(vp.z_scale == Catch::Approx(1.0F));
  CHECK(regs.HasDirty(RegisterDirtyFlag::kViewport));

  PaScWindowOffset win_off{};
  win_off.set_window_x_offset(-16);
  win_off.set_window_y_offset(32);
  regs.Write(Register::kPaScWindowOffset, win_off.raw);
  CHECK(regs.pa_sc_window_offset().window_x_offset() == -16);
  CHECK(regs.pa_sc_window_offset().window_y_offset() == 32);

  PaScScissorCoord tl{};
  tl.set_x(10U);
  tl.set_y(20U);
  tl.set_window_offset_disable(true);
  PaScScissorCoord br{};
  br.set_x(1280U);
  br.set_y(720U);
  regs.Write(Register::kPaScWindowScissorTl, tl.raw);
  regs.Write(Register::kPaScWindowScissorBr, br.raw);
  regs.Write(Register::kPaScScreenScissorTl, tl.raw);
  regs.Write(Register::kPaScScreenScissorBr, br.raw);
  CHECK(
      regs.GetWindowScissor() ==
      ScissorRect{
          .left = 10U, .top = 20U, .right = 1280U, .bottom = 720U, .window_offset_disable = true});
  CHECK(regs.GetScreenScissor() == regs.GetWindowScissor());
  CHECK(regs.HasDirty(RegisterDirtyFlag::kScissor));

  PaSuScModeCntl su{};
  su.set_cull_mode(CullMode::kBack);
  su.set_face_cw(true);
  su.set_poly_mode(1U);
  su.set_polymode_front_ptype(FillMode::kLine);
  su.set_polymode_back_ptype(FillMode::kSolid);
  su.set_poly_offset_front_enable(true);
  su.set_poly_offset_back_enable(false);
  su.set_msaa_enable(true);
  su.set_vtx_window_offset_enable(true);
  su.set_provoking_vtx_last(true);
  su.set_multi_prim_ib_ena(true);
  regs.Write(Register::kPaSuScModeCntl, su.raw);
  CHECK(regs.pa_su_sc_mode_cntl().cull_mode() == CullMode::kBack);
  CHECK_FALSE(regs.pa_su_sc_mode_cntl().cull_front());
  CHECK(regs.pa_su_sc_mode_cntl().cull_back());
  CHECK(regs.pa_su_sc_mode_cntl().face_cw());
  CHECK(regs.pa_su_sc_mode_cntl().polymode_front_ptype() == FillMode::kLine);
  CHECK(regs.pa_su_sc_mode_cntl().polymode_back_ptype() == FillMode::kSolid);
  CHECK(regs.pa_su_sc_mode_cntl().msaa_enable());
  CHECK(regs.HasDirty(RegisterDirtyFlag::kRasterizer));

  PaClClipCntl clip{};
  clip.set_ucp_ena(0x3FU);
  clip.set_ps_ucp_mode(2U);
  clip.set_clip_disable(false);
  clip.set_dx_clip_space_def(true);
  clip.set_vtx_kill_or(true);
  clip.set_xy_nan_retain(true);
  clip.set_z_nan_retain(true);
  clip.set_w_nan_retain(true);
  regs.Write(Register::kPaClClipCntl, clip.raw);
  CHECK(regs.pa_cl_clip_cntl().ucp_ena() == 0x3FU);
  CHECK(regs.pa_cl_clip_cntl().dx_clip_space_def());
  CHECK(regs.pa_cl_clip_cntl().w_nan_retain());

  PaClVteCntl vte{};
  vte.set_vport_x_scale_ena(true);
  vte.set_vport_x_offset_ena(true);
  vte.set_vport_y_scale_ena(true);
  vte.set_vport_y_offset_ena(true);
  vte.set_vport_z_scale_ena(true);
  vte.set_vport_z_offset_ena(true);
  vte.set_vtx_xy_fmt(false);
  vte.set_vtx_z_fmt(false);
  vte.set_vtx_w0_fmt(true);
  regs.Write(Register::kPaClVteCntl, vte.raw);
  CHECK(regs.pa_cl_vte_cntl().vport_x_scale_ena());
  CHECK(regs.pa_cl_vte_cntl().vtx_w0_fmt());

  // Render Targets, Depth/Stencil, Blend, Resolve.
  RbSurfaceInfo surf{};
  surf.set_surface_pitch(1280U);
  surf.set_msaa_samples(MsaaSamples::k4X);
  surf.set_hiz_pitch(640U);
  regs.Write(Register::kRbSurfaceInfo, surf.raw);
  CHECK(regs.rb_surface_info().surface_pitch() == 1280U);
  CHECK(regs.rb_surface_info().msaa_samples() == MsaaSamples::k4X);
  CHECK(regs.rb_surface_info().hiz_pitch() == 640U);

  RbColorInfo rt0{};
  rt0.set_color_base(64U);
  rt0.set_color_format(ColorRenderTargetFormat::k_2_10_10_10_FLOAT);
  rt0.set_color_exp_bias(-4);
  regs.Write(Register::kRbColorInfo, rt0.raw);
  regs.Write(Register::kRbColor1Info, rt0.raw);
  regs.Write(Register::kRbColor2Info, rt0.raw);
  regs.Write(Register::kRbColor3Info, rt0.raw);
  for (std::uint32_t rt = 0U; rt < 4U; ++rt) {
    CHECK(regs.rb_color_info(rt).color_base() == 64U);
    CHECK(regs.rb_color_info(rt).color_format() == ColorRenderTargetFormat::k_2_10_10_10_FLOAT);
    CHECK(regs.rb_color_info(rt).color_exp_bias() == -4);
  }
  CHECK(regs.rb_color_info(4U).raw == 0U);

  RbDepthInfo depth_info{};
  depth_info.set_depth_base(1024U);
  depth_info.set_depth_format(DepthRenderTargetFormat::kD24FS8);
  regs.Write(Register::kRbDepthInfo, depth_info.raw);
  CHECK(regs.rb_depth_info().depth_base() == 1024U);
  CHECK(regs.rb_depth_info().depth_format() == DepthRenderTargetFormat::kD24FS8);

  RbDepthControl depth_ctrl{};
  depth_ctrl.set_stencil_enable(true);
  depth_ctrl.set_z_enable(true);
  depth_ctrl.set_z_write_enable(true);
  depth_ctrl.set_early_z_enable(true);
  depth_ctrl.set_z_func(CompareFunction::kGreaterEqual);
  depth_ctrl.set_backface_enable(true);
  depth_ctrl.set_stencil_func(CompareFunction::kAlways);
  depth_ctrl.set_stencil_fail(StencilOp::kKeep);
  depth_ctrl.set_stencil_zpass(StencilOp::kReplace);
  depth_ctrl.set_stencil_zfail(StencilOp::kDecrClamp);
  depth_ctrl.set_stencil_func_bf(CompareFunction::kNotEqual);
  depth_ctrl.set_stencil_fail_bf(StencilOp::kZero);
  depth_ctrl.set_stencil_zpass_bf(StencilOp::kIncrWrap);
  depth_ctrl.set_stencil_zfail_bf(StencilOp::kInvert);
  regs.Write(Register::kRbDepthControl, depth_ctrl.raw);
  CHECK(regs.rb_depth_control().z_enable());
  CHECK(regs.rb_depth_control().z_func() == CompareFunction::kGreaterEqual);
  CHECK(regs.rb_depth_control().stencil_zpass() == StencilOp::kReplace);
  CHECK(regs.rb_depth_control().stencil_zfail_bf() == StencilOp::kInvert);

  RbStencilRefMask sref{};
  sref.set_stencil_ref(0x5AU);
  sref.set_stencil_mask(0xFFU);
  sref.set_stencil_write_mask(0x0FU);
  regs.Write(Register::kRbStencilRefMask, sref.raw);
  regs.Write(Register::kRbStencilRefMaskBf, sref.raw);
  CHECK(regs.rb_stencil_ref_mask().stencil_ref() == 0x5AU);
  CHECK(regs.rb_stencil_ref_mask().stencil_mask() == 0xFFU);
  CHECK(regs.rb_stencil_ref_mask().stencil_write_mask() == 0x0FU);
  CHECK(regs.rb_stencil_ref_mask_bf().stencil_ref() == 0x5AU);

  RbBlendControl blend{};
  blend.set_color_src_blend(BlendFactor::kOne);
  blend.set_color_comb_fcn(BlendOp::kAdd);
  blend.set_color_dest_blend(BlendFactor::kZero);
  blend.set_alpha_src_blend(BlendFactor::kOne);
  blend.set_alpha_comb_fcn(BlendOp::kAdd);
  blend.set_alpha_dest_blend(BlendFactor::kZero);
  CHECK_FALSE(blend.IsBlendEnabled());

  blend.set_color_src_blend(BlendFactor::kSrcAlpha);
  blend.set_color_dest_blend(BlendFactor::kOneMinusSrcAlpha);
  CHECK(blend.IsBlendEnabled());
  regs.Write(Register::kRbBlendControl0, blend.raw);
  regs.Write(Register::kRbBlendControl1, blend.raw);
  regs.Write(Register::kRbBlendControl2, blend.raw);
  regs.Write(Register::kRbBlendControl3, blend.raw);
  for (std::uint32_t rt = 0U; rt < 4U; ++rt) {
    CHECK(regs.rb_blend_control(rt).color_src_blend() == BlendFactor::kSrcAlpha);
    CHECK(regs.rb_blend_control(rt).color_dest_blend() == BlendFactor::kOneMinusSrcAlpha);
  }
  CHECK(regs.rb_blend_control(4U).raw == 0U);

  regs.WriteFloat(Register::kRbBlendRed, 0.1F);
  regs.WriteFloat(Register::kRbBlendGreen, 0.2F);
  regs.WriteFloat(Register::kRbBlendBlue, 0.3F);
  regs.WriteFloat(Register::kRbBlendAlpha, 0.4F);
  const BlendColor bc = regs.GetBlendColor();
  CHECK(bc.red == Catch::Approx(0.1F));
  CHECK(bc.alpha == Catch::Approx(0.4F));

  RbColorControl color_ctrl{};
  color_ctrl.set_alpha_func(CompareFunction::kGreater);
  color_ctrl.set_alpha_test_enable(true);
  color_ctrl.set_alpha_to_mask_enable(true);
  color_ctrl.set_rop_code(12U);
  color_ctrl.set_dither_mode(1U);
  color_ctrl.set_dither_type(2U);
  regs.Write(Register::kRbColorControl, color_ctrl.raw);
  regs.WriteFloat(Register::kRbAlphaRef, 0.5F);
  CHECK(regs.rb_color_control().alpha_test_enable());
  CHECK(regs.rb_color_control().alpha_func() == CompareFunction::kGreater);
  CHECK(regs.rb_color_control().rop_code() == 12U);
  CHECK(regs.rb_alpha_ref() == Catch::Approx(0.5F));

  RbColorMask cmask{};
  cmask.set_write_mask(0U, 0xFU);
  cmask.set_write_mask(1U, 0x7U);
  cmask.set_write_mask(2U, 0x3U);
  cmask.set_write_mask(3U, 0x1U);
  cmask.set_write_mask(4U, 0xFU);
  regs.Write(Register::kRbColorMask, cmask.raw);
  CHECK(regs.rb_color_mask().write_mask(0U) == 0xFU);
  CHECK(regs.rb_color_mask().write_mask(1U) == 0x7U);
  CHECK(regs.rb_color_mask().write_mask(2U) == 0x3U);
  CHECK(regs.rb_color_mask().write_mask(3U) == 0x1U);
  CHECK(regs.rb_color_mask().write_mask(4U) == 0U);

  // RegisterName checks across ranges.
  CHECK(RegisterName(RegIndex(Register::kCpRbBase)) == "CP_RB_BASE");
  CHECK(RegisterName(RegIndex(Register::kRbSurfaceInfo)) == "RB_SURFACE_INFO");
  CHECK(RegisterName(RegIndex(Register::kVgtDrawInitiator)) == "VGT_DRAW_INITIATOR");
  CHECK(RegisterName(RegIndex(Register::kRbCopyControl)) == "RB_COPY_CONTROL");
  CHECK(RegisterName(vs_const_base + 4U) == "SQ_VS_CONST");
  CHECK(RegisterName(ps_const_base + 4U) == "SQ_PS_CONST");
  CHECK(RegisterName(fetch_const_base + 2U) == "SQ_FETCH_CONST");
  CHECK(RegisterName(bool_const_base + 1U) == "SQ_CF_BOOLEANS");
  CHECK(RegisterName(loop_const_base + 1U) == "SQ_CF_LOOP");
  CHECK(RegisterName(0x3999U) == "UNKNOWN");

  // Write hooks & global observer.
  std::uint32_t hook_hits = 0U;
  std::uint32_t hook_old = 0U;
  std::uint32_t hook_new = 0U;
  regs.SetWriteHook(Register::kScratchReg1,
                    [&](std::uint32_t /*reg*/, std::uint32_t old_v, std::uint32_t new_v) {
                      ++hook_hits;
                      hook_old = old_v;
                      hook_new = new_v;
                    });
  std::uint32_t global_hits = 0U;
  regs.SetGlobalWriteObserver([&](std::uint32_t /*reg*/, std::uint32_t /*old_v*/,
                                  std::uint32_t /*new_v*/) { ++global_hits; });
  regs.Write(Register::kScratchReg1, 0xAAAAU);
  regs.Write(Register::kScratchReg1, 0xBBBBU);
  CHECK(hook_hits == 2U);
  CHECK(hook_old == 0xAAAAU);
  CHECK(hook_new == 0xBBBBU);
  CHECK(global_hits == 2U);

  // WriteRange single_register vs sequential.
  const std::array<std::uint32_t, 3> burst{0x10U, 0x20U, 0x30U};
  regs.WriteRange(RegIndex(Register::kScratchReg2), burst, false);
  CHECK(regs.Read(Register::kScratchReg2) == 0x10U);
  CHECK(regs.Read(Register::kScratchReg3) == 0x20U);
  CHECK(regs.Read(Register::kScratchReg4) == 0x30U);
  regs.WriteRange(RegIndex(Register::kScratchReg5), burst, true);
  CHECK(regs.Read(Register::kScratchReg5) == 0x30U);
  CHECK(regs.Read(Register::kScratchReg6) == 0U);

  regs.ClearWriteHook(RegIndex(Register::kScratchReg1));
  regs.SetWriteHook(RegIndex(Register::kScratchReg2), {});
  regs.ClearAllWriteHooks();
  regs.ClearAllRegisterDirty();
  CHECK_FALSE(regs.IsRegisterDirty(Register::kScratchReg1));
}

TEST_CASE("CommandProcessor handles ring-buffer wrap-around, Type 0/2, partial packets, and errors",
          "[gpu][pm4]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  RecordingCommandBackend backend;
  CommandProcessor cp(&mem, &backend);

  // Validate NormalizePhysicalAddress and InitializeRingBuffer bounds.
  std::uint32_t phys_out = 0U;
  CHECK_FALSE(CommandProcessor::NormalizePhysicalAddress(0xA0001000U, nullptr));
  CHECK(CommandProcessor::NormalizePhysicalAddress(0xA0001000U, &phys_out));
  CHECK(phys_out == 0x00001000U);
  CHECK(CommandProcessor::NormalizePhysicalAddress(0x00002000U, &phys_out));
  CHECK(phys_out == 0x00002000U);
  CHECK_FALSE(CommandProcessor::NormalizePhysicalAddress(0x50000000U, &phys_out));

  CHECK_FALSE(
      cp.InitializeRingBuffer(0xA0100000U, CommandProcessor::max_ring_buffer_log2_size + 1U));
  CHECK_FALSE(cp.InitializeRingBuffer(0x50000000U, 4U));
  CHECK_FALSE(cp.InitializeRingBuffer(0xBFFFE000U, 11U));  // 16 KiB at -8 KiB exceeds 512 MiB

  // Allocate tiny 16-dword (64-byte) ring buffer (log2_size = 3 -> 2^(3+3)=64B = 16 dwords)
  // to force immediate wrap-around!
  const std::uint32_t rb_base =
      mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t wb_phys_mirror =
      mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(rb_base != 0U);
  REQUIRE(wb_phys_mirror != 0U);

  REQUIRE(cp.InitializeRingBuffer(rb_base, 3U));
  CHECK(cp.ring_buffer_base() == rb_base);
  CHECK(cp.ring_buffer_log2_size() == 3U);
  CHECK(cp.ring_buffer_size_dwords() == 16U);

  cp.EnableReadPointerWriteBack(wb_phys_mirror, 0U);
  CHECK(cp.read_pointer_writeback_ptr() == wb_phys_mirror);
  CHECK(mem.Read<std::uint32_t>(wb_phys_mirror) == 0U);

  // Advance cursor to dword 14 with 14 Type-2 NOPs.
  std::vector<std::uint32_t> nops(14U, Pm4MakeType2Nop());
  std::uint32_t wptr = WriteRingWords(mem, rb_base, 16U, 0U, nops);
  cp.UpdateWritePointer(wptr);
  CHECK(cp.ProcessRingBufferOnce() == 14U);
  CHECK(cp.read_pointer() == 14U);
  CHECK(mem.Read<std::uint32_t>(wb_phys_mirror) == 14U);

  // Write a 4-word Type-0 packet (header + 3 words) straddling 14 -> 15 -> 0 -> 1!
  const std::array<std::uint32_t, 4> wrapped_t0{
      Pm4MakeType0Header(RegIndex(Register::kScratchReg0), 3U),
      0x11111111U,
      0x22222222U,
      0x33333333U,
  };
  // First publish only 2 of the 4 words (partial packet) -> must NOT advance rptr!
  (void)WriteRingWords(mem, rb_base, 16U, 14U, wrapped_t0);
  cp.UpdateWritePointer(0U);  // Only 2 dwords visible (14, 15)
  CHECK(cp.ProcessRingBufferOnce() == 0U);
  CHECK(cp.read_pointer() == 14U);

  // Now publish full packet (wptr = 2).
  cp.UpdateWritePointer(2U);
  CHECK(cp.ProcessRingBufferOnce() == 1U);
  CHECK(cp.read_pointer() == 2U);
  CHECK(mem.Read<std::uint32_t>(wb_phys_mirror) == 2U);
  CHECK(cp.register_file().Read(Register::kScratchReg0) == 0x11111111U);
  CHECK(cp.register_file().Read(Register::kScratchReg1) == 0x22222222U);
  CHECK(cp.register_file().Read(Register::kScratchReg2) == 0x33333333U);

  // Test Type-1 word and oversized packet recovery.
  const std::array<std::uint32_t, 2> bad_packets{
      0x40000000U,                       // Type 1 (invalid on Xenos)
      Pm4MakeType0Header(0x2000U, 20U),  // Exceeds 16-dword ring size
  };
  wptr = WriteRingWords(mem, rb_base, 16U, 2U, bad_packets);
  cp.UpdateWritePointer(wptr);
  CHECK(cp.ProcessRingBufferOnce() == 0U);
  CHECK(cp.read_pointer() == 4U);
  CHECK(cp.Stats().unknown_packets == 2U);

  // Verify raw physical and virtual heap rptr writeback addresses work cleanly too.
  const std::uint32_t raw_phys_wb =
      xello::memory::Memory::PhysicalMirrorToPhysical(wb_phys_mirror) + 16U;
  cp.EnableReadPointerWriteBack(raw_phys_wb, 0U);
  CHECK(mem.Read<std::uint32_t>(wb_phys_mirror + 16U) == 4U);

  const std::uint32_t virt_wb =
      mem.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(virt_wb != 0U);
  cp.EnableReadPointerWriteBack(virt_wb, 0U);
  CHECK(mem.Read<std::uint32_t>(virt_wb) == 4U);
}

TEST_CASE("CommandProcessor executes nested PM4_INDIRECT_BUFFER with recursion depth guard",
          "[gpu][pm4]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  RecordingCommandBackend backend;
  CommandProcessor cp(&mem, &backend);

  const std::uint32_t rb_base =
      mem.AllocatePhysical(0x4000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t ib1_addr =
      mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t ib2_addr =
      mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t cyclic_ib =
      mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(cp.InitializeRingBuffer(rb_base, 8U));  // 512 dwords

  // IB2 writes SCRATCH_REG1 = 0x2222 and a Type-2 NOP.
  const std::array<std::uint32_t, 3> ib2_words{
      Pm4MakeType0Header(RegIndex(Register::kScratchReg1), 1U),
      0x2222U,
      Pm4MakeType2Nop(),
  };
  WriteBufferWords(mem, ib2_addr, ib2_words);

  // IB1 writes SCRATCH_REG0 = 0x1111, calls IB2 via PM4_INDIRECT_BUFFER_PFD, then writes
  // SCRATCH_REG2 = 0x3333.
  const std::array<std::uint32_t, 7> ib1_words{
      Pm4MakeType0Header(RegIndex(Register::kScratchReg0), 1U),
      0x1111U,
      Pm4MakeType3Header(Pm4Opcode::kIndirectBufferPfd, 2U),
      xello::memory::Memory::PhysicalMirrorToPhysical(ib2_addr),
      static_cast<std::uint32_t>(ib2_words.size()),
      Pm4MakeType0Header(RegIndex(Register::kScratchReg2), 1U),
      0x3333U,
  };
  WriteBufferWords(mem, ib1_addr, ib1_words);

  const std::array<std::uint32_t, 3> ring_call{
      Pm4MakeType3Header(Pm4Opcode::kIndirectBuffer, 2U),
      ib1_addr,
      static_cast<std::uint32_t>(ib1_words.size()),
  };
  const std::uint32_t wptr =
      WriteRingWords(mem, rb_base, cp.ring_buffer_size_dwords(), 0U, ring_call);
  cp.UpdateWritePointer(wptr);
  CHECK(cp.ProcessRingBufferOnce() == 1U);
  CHECK(cp.register_file().Read(Register::kScratchReg0) == 0x1111U);
  CHECK(cp.register_file().Read(Register::kScratchReg1) == 0x2222U);
  CHECK(cp.register_file().Read(Register::kScratchReg2) == 0x3333U);
  CHECK(cp.Stats().indirect_buffers_executed == 2U);

  // Cyclic self-referencing indirect buffer must terminate cleanly at max_indirect_buffer_depth.
  const std::array<std::uint32_t, 3> cyclic_words{
      Pm4MakeType3Header(Pm4Opcode::kIndirectBuffer, 2U),
      cyclic_ib,
      3U,
  };
  WriteBufferWords(mem, cyclic_ib, cyclic_words);
  cp.ResetStats();
  CHECK(cp.ExecuteIndirectBuffer(cyclic_ib, 3U));
  CHECK(cp.Stats().indirect_buffers_executed == CommandProcessor::max_indirect_buffer_depth);

  // Zero-size, non-physical, out-of-bounds, and truncated IB edge cases.
  CHECK(cp.ExecuteIndirectBuffer(ib1_addr, 0U));
  CHECK_FALSE(cp.ExecuteIndirectBuffer(0x50000000U, 4U));
  CHECK_FALSE(cp.ExecuteIndirectBuffer(0xBFFFFFFCU, 8U));
  const std::array<std::uint32_t, 2> truncated_ib{
      Pm4MakeType0Header(RegIndex(Register::kScratchReg0), 5U),
      0x1234U,
  };
  WriteBufferWords(mem, ib2_addr, truncated_ib);
  cp.ResetStats();
  CHECK(cp.ExecuteIndirectBuffer(ib2_addr, 2U));
  CHECK(cp.Stats().unknown_packets == 1U);
}

TEST_CASE("CommandProcessor executes constant loads, REG_RMW, COND_WRITE, and REG_TO_MEM",
          "[gpu][pm4]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  RecordingCommandBackend backend;
  CommandProcessor cp(&mem, &backend);

  const std::uint32_t ib_addr =
      mem.AllocatePhysical(0x4000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t alu_src =
      mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t scratch_mem =
      mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t scratch_mem_phys =
      xello::memory::Memory::PhysicalMirrorToPhysical(scratch_mem);

  // Stage 4 floats in guest physical RAM for PM4_LOAD_ALU_CONSTANT.
  const std::array<std::uint32_t, 4> staged_floats{
      std::bit_cast<std::uint32_t>(10.0F),
      std::bit_cast<std::uint32_t>(20.0F),
      std::bit_cast<std::uint32_t>(30.0F),
      std::bit_cast<std::uint32_t>(40.0F),
  };
  WriteBufferWords(mem, alu_src, staged_floats);
  mem.Write<std::uint32_t>(scratch_mem, 0x000000A5U);

  std::vector<std::uint32_t> cmds;
  auto push = [&](std::initializer_list<std::uint32_t> words) {
    cmds.insert(cmds.end(), words.begin(), words.end());
  };

  // 1. PM4_SET_CONSTANT -> ALU (VS float4 #2)
  push({Pm4MakeType3Header(Pm4Opcode::kSetConstant, 5U),
        (static_cast<std::uint32_t>(Pm4SetConstantType::kAlu) << 16U) | (2U * 4U),
        std::bit_cast<std::uint32_t>(1.0F), std::bit_cast<std::uint32_t>(2.0F),
        std::bit_cast<std::uint32_t>(3.0F), std::bit_cast<std::uint32_t>(4.0F)});

  // 2. PM4_SET_CONSTANT -> Fetch (vertex slot #3 -> dword offset 6)
  push({Pm4MakeType3Header(Pm4Opcode::kSetConstant, 3U),
        (static_cast<std::uint32_t>(Pm4SetConstantType::kFetch) << 16U) | 6U, 0x00200003U,
        (128U << 2U) | static_cast<std::uint32_t>(Endian::k8in32)});

  // 3. PM4_SET_CONSTANT -> Bool word #1
  push({Pm4MakeType3Header(Pm4Opcode::kSetConstant, 2U),
        (static_cast<std::uint32_t>(Pm4SetConstantType::kBool) << 16U) | 1U, 0x80000001U});

  // 4. PM4_SET_CONSTANT -> Loop #5
  push({Pm4MakeType3Header(Pm4Opcode::kSetConstant, 2U),
        (static_cast<std::uint32_t>(Pm4SetConstantType::kLoop) << 16U) | 5U,
        (2U << 16U) | (1U << 8U) | 8U});

  // 5. PM4_SET_CONSTANT -> Register (RB_SURFACE_INFO = 0x2000 + 0)
  push({Pm4MakeType3Header(Pm4Opcode::kSetConstant, 2U),
        (static_cast<std::uint32_t>(Pm4SetConstantType::kRegister) << 16U) | 0U,
        (static_cast<std::uint32_t>(MsaaSamples::k2X) << 16U) | 1280U});

  // 6. PM4_SET_CONSTANT2 direct register write (VGT_INDX_OFFSET = 0x2102)
  push({Pm4MakeType3Header(Pm4Opcode::kSetConstant2, 2U), RegIndex(Register::kVgtIndxOffset),
        static_cast<std::uint32_t>(-12)});

  // 7. PM4_LOAD_ALU_CONSTANT -> PS float4 #1 (offset = 257 * 4 = 1028)
  push({Pm4MakeType3Header(Pm4Opcode::kLoadAluConstant, 3U),
        xello::memory::Memory::PhysicalMirrorToPhysical(alu_src), 257U * 4U, 4U});

  // 8. PM4_REG_RMW: immediate AND+OR, then register-sourced AND+ADD
  push({Pm4MakeType0Header(RegIndex(Register::kScratchReg0), 3U), 0x00FF00FFU, 0x0000FFFFU, 0x10U});
  push({Pm4MakeType3Header(Pm4Opcode::kRegRmw, 3U), RegIndex(Register::kScratchReg0), 0x000F00FFU,
        0x12000000U});  // -> 0x120F00FF
  push({Pm4MakeType3Header(Pm4Opcode::kRegRmw, 3U),
        (1U << 31U) | (1U << 30U) | (1U << 29U) | RegIndex(Register::kScratchReg0),
        RegIndex(Register::kScratchReg1),
        RegIndex(Register::kScratchReg2)});  // (0x120F00FF & 0xFFFF) + 0x10 = 0x10F

  // 9. PM4_COND_WRITE: memory poll (true -> reg write), then reg poll (false -> skipped),
  //    then reg poll (true -> memory write)
  push({Pm4MakeType3Header(Pm4Opcode::kCondWrite, 6U),
        (1U << 4U) | static_cast<std::uint32_t>(Pm4WaitCompareFunc::kEqual),
        scratch_mem_phys | static_cast<std::uint32_t>(Endian::k8in32), 0xA5U, 0xFFU,
        RegIndex(Register::kScratchReg3), 0xC0FFEE01U});
  push({Pm4MakeType3Header(Pm4Opcode::kCondWrite, 6U),
        static_cast<std::uint32_t>(Pm4WaitCompareFunc::kEqual), RegIndex(Register::kScratchReg3),
        0x0U, 0xFFFFFFFFU, RegIndex(Register::kScratchReg4), 0xBAD00000U});
  push({Pm4MakeType3Header(Pm4Opcode::kCondWrite, 6U),
        (1U << 8U) | static_cast<std::uint32_t>(Pm4WaitCompareFunc::kEqual),
        RegIndex(Register::kScratchReg3), 0xC0FFEE01U, 0xFFFFFFFFU,
        (scratch_mem_phys + 4U) | static_cast<std::uint32_t>(Endian::k8in32), 0xFACEB00CU});

  // 10. PM4_REG_TO_MEM
  push({Pm4MakeType3Header(Pm4Opcode::kRegToMem, 2U), RegIndex(Register::kScratchReg3),
        (scratch_mem_phys + 8U) | static_cast<std::uint32_t>(Endian::k8in32)});

  WriteBufferWords(mem, ib_addr, cmds);
  REQUIRE(cp.ExecuteIndirectBuffer(ib_addr, static_cast<std::uint32_t>(cmds.size())));

  CHECK(cp.register_file().GetVsFloat4Constant(2U) == Float4{1.0F, 2.0F, 3.0F, 4.0F});
  CHECK(cp.register_file().GetPsFloat4Constant(1U) == Float4{10.0F, 20.0F, 30.0F, 40.0F});
  CHECK(cp.register_file().GetVertexFetchConstant(3U).address() == 0x00200000U);
  CHECK(cp.register_file().GetVertexFetchConstant(3U).size_dwords() == 128U);
  CHECK(cp.register_file().GetBoolWord(1U) == 0x80000001U);
  CHECK(cp.register_file().GetLoopConstant(5U).count() == 8U);
  CHECK(cp.register_file().GetLoopConstant(5U).start() == 1U);
  CHECK(cp.register_file().GetLoopConstant(5U).step() == 2);
  CHECK(cp.register_file().rb_surface_info().surface_pitch() == 1280U);
  CHECK(cp.register_file().rb_surface_info().msaa_samples() == MsaaSamples::k2X);
  CHECK(cp.register_file().vgt_indx_offset() == -12);
  CHECK(cp.register_file().Read(Register::kScratchReg0) == 0x0000010FU);
  CHECK(cp.register_file().Read(Register::kScratchReg3) == 0xC0FFEE01U);
  CHECK(cp.register_file().Read(Register::kScratchReg4) == 0U);
  CHECK(mem.Read<std::uint32_t>(scratch_mem + 4U) == 0xFACEB00CU);
  CHECK(mem.Read<std::uint32_t>(scratch_mem + 8U) == 0xC0FFEE01U);
  CHECK(backend.MemWrites().size() == 2U);
}

TEST_CASE("CommandProcessor executes shader loads, draws, resolves, fences, predication, and swaps",
          "[gpu][pm4]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  RecordingCommandBackend backend;
  CommandProcessor cp(&mem, &backend);

  const std::uint32_t ib_addr =
      mem.AllocatePhysical(0x4000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t vs_ucode_addr =
      mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t fence_addr =
      mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t fence_phys = xello::memory::Memory::PhysicalMirrorToPhysical(fence_addr);

  const std::array<std::uint32_t, 6> vs_ucode{0x01020304U, 0x05060708U, 0x090A0B0CU,
                                              0x0D0E0F10U, 0x11121314U, 0x15161718U};
  WriteBufferWords(mem, vs_ucode_addr, vs_ucode);

  std::vector<std::uint32_t> cmds;
  auto push = [&](std::initializer_list<std::uint32_t> words) {
    cmds.insert(cmds.end(), words.begin(), words.end());
  };

  // Misc lifecycle & control packets.
  push({Pm4MakeType3Header(Pm4Opcode::kMeInit, 2U), 0x1U, 0x2U});
  push({Pm4MakeType3Header(Pm4Opcode::kNop, 1U), 0xDEADBEEFU});
  push({Pm4MakeType3Header(Pm4Opcode::kWaitForIdle, 1U), 0U});
  push({Pm4MakeType3Header(Pm4Opcode::kInterrupt, 1U), 0x00000001U});
  push({Pm4MakeType3Header(Pm4Opcode::kInvalidateState, 1U), 0x000000FFU});
  push({Pm4MakeType3Header(Pm4Opcode::kVizQuery, 1U), 0x1U});

  // 1. PM4_IM_LOAD (vertex shader from guest RAM)
  push({Pm4MakeType3Header(Pm4Opcode::kImLoad, 2U),
        xello::memory::Memory::PhysicalMirrorToPhysical(vs_ucode_addr) |
            static_cast<std::uint32_t>(ShaderType::kVertex),
        static_cast<std::uint32_t>(vs_ucode.size())});

  // 2. PM4_IM_LOAD_IMMEDIATE (inline pixel shader)
  push({Pm4MakeType3Header(Pm4Opcode::kImLoadImmediate, 5U),
        static_cast<std::uint32_t>(ShaderType::kPixel), 3U, 0xAABBCCDDU, 0x11223344U, 0x55667788U});

  // 3. Configure draw bounds & EDRAM_MODE = kColorDepth, then PM4_DRAW_INDX (DMA 16-bit indexed)
  RbModeControl draw_mode{};
  draw_mode.set_edram_mode(EdramMode::kColorDepth);
  push({Pm4MakeType0Header(RegIndex(Register::kRbModeControl), 1U), draw_mode.raw});
  push({Pm4MakeType0Header(RegIndex(Register::kVgtMaxVtxIndx), 3U), 1000U, 10U, 5U});

  VgtDrawInitiator dma_init{};
  dma_init.set_prim_type(PrimitiveType::kTriangleList);
  dma_init.set_source_select(IndexSource::kDma);
  dma_init.set_index_size(IndexFormat::kInt16);
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx, 5U), 0x00000007U, dma_init.raw, 36U, 0xA0300000U,
        (static_cast<std::uint32_t>(Endian::k8in16) << 30U) | 18U});

  // 4. PM4_DRAW_INDX_2 with inline indices (kImmediate)
  VgtDrawInitiator imm_init{};
  imm_init.set_prim_type(PrimitiveType::kRectangleList);
  imm_init.set_source_select(IndexSource::kImmediate);
  imm_init.set_index_size(IndexFormat::kInt32);
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 5U), imm_init.raw, 3U, 0U, 1U, 2U});

  // 5. Predicated binning: mask out draw -> skipped, then re-enable -> dispatched!
  push({Pm4MakeType3Header(Pm4Opcode::kSetBinMaskLo, 1U), 0x00000001U});
  push({Pm4MakeType3Header(Pm4Opcode::kSetBinMaskHi, 1U), 0x00000000U});
  push({Pm4MakeType3Header(Pm4Opcode::kSetBinSelectLo, 1U), 0x00000002U});
  push({Pm4MakeType3Header(Pm4Opcode::kSetBinSelectHi, 1U), 0x00000000U});
  VgtDrawInitiator auto_init{};
  auto_init.set_prim_type(PrimitiveType::kQuadList);
  auto_init.set_source_select(IndexSource::kAutoIndex);
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 2U, /*predicate=*/true), auto_init.raw, 4U});
  push({Pm4MakeType3Header(Pm4Opcode::kSetBinSelectLo, 1U), 0x00000001U});
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 2U, /*predicate=*/true), auto_init.raw, 4U});

  // 6. eDRAM Resolve (RB_MODECONTROL = kCopy + RB_COPY_CONTROL + PM4_DRAW_INDX_2)
  RbModeControl copy_mode{};
  copy_mode.set_edram_mode(EdramMode::kCopy);
  RbCopyControl copy_ctrl{};
  copy_ctrl.set_copy_src_select(0U);
  copy_ctrl.set_copy_sample_select(CopySampleSelect::kAverage4Samples);
  copy_ctrl.set_color_clear_enable(true);
  copy_ctrl.set_depth_clear_enable(true);
  copy_ctrl.set_clear_mask(0xFU);
  copy_ctrl.set_copy_command(CopyCommand::kConvert);
  RbCopyDestPitch copy_pitch{};
  copy_pitch.set_copy_dest_pitch(1280U);
  copy_pitch.set_copy_dest_height(720U);
  RbCopyDestInfo copy_info{};
  copy_info.set_copy_dest_endian(Endian::k8in32);
  copy_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
  copy_info.set_copy_dest_swap(true);
  RbDepthClearValue dclear{};
  dclear.set_stencil_clear(0x11U);
  dclear.set_depth_clear(0xFFFFFFU);

  push({Pm4MakeType0Header(RegIndex(Register::kRbModeControl), 1U), copy_mode.raw});
  push({Pm4MakeType0Header(RegIndex(Register::kRbCopyControl), 7U), copy_ctrl.raw, 0xA0400000U,
        copy_pitch.raw, copy_info.raw, 0U, dclear.raw, 0xFF00AA55U});
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 2U), auto_init.raw, 3U});

  // Depth resolve variant (copy_src_select == 4)
  copy_ctrl.set_copy_src_select(4U);
  push({Pm4MakeType0Header(RegIndex(Register::kRbCopyControl), 1U), copy_ctrl.raw});
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx, 3U), 0U, auto_init.raw, 3U});

  // 7. PM4_MEM_WRITE (32-bit BE & 64-bit BE), PM4_EVENT_WRITE, PM4_EVENT_WRITE_SHD,
  //    PM4_EVENT_WRITE_EXT (64-bit fence)
  push({Pm4MakeType3Header(Pm4Opcode::kMemWrite, 2U),
        fence_phys | static_cast<std::uint32_t>(Endian::k8in32), 0x12345678U});
  push({Pm4MakeType3Header(Pm4Opcode::kMemWrite, 3U),
        (fence_phys + 8U) | static_cast<std::uint32_t>(Endian::k8in32), 0xAAAABBBBU, 0xCCCCDDDDU});
  push({Pm4MakeType3Header(Pm4Opcode::kEventWrite, 1U), 0x14U});
  push({Pm4MakeType3Header(Pm4Opcode::kEventWriteShd, 3U), 0x15U,
        (fence_phys + 16U) | static_cast<std::uint32_t>(Endian::k8in32), 0x77778888U});
  push({Pm4MakeType3Header(Pm4Opcode::kEventWriteExt, 4U), 0x16U,
        (fence_phys + 24U) | static_cast<std::uint32_t>(Endian::k8in32), 0xCAFE0001U, 0xBABE0002U});

  // 8. PM4_XE_SWAP (both 4-word magic form and 3-word direct form) + unknown opcode
  push({Pm4MakeType3Header(Pm4Opcode::kXeSwap, 4U), pm4_xe_swap_magic, 0xA0400000U, 1280U, 720U});
  push({Pm4MakeType3Header(Pm4Opcode::kXeSwap, 3U), 0xA0500000U, 1920U, 1080U});
  push({Pm4MakeType3Header(static_cast<Pm4Opcode>(0x77U), 1U), 0U});

  WriteBufferWords(mem, ib_addr, cmds);
  REQUIRE(cp.ExecuteIndirectBuffer(ib_addr, static_cast<std::uint32_t>(cmds.size())));

  // Verify shaders.
  const auto shaders = backend.Shaders();
  REQUIRE(shaders.size() == 2U);
  CHECK(shaders[0].type == ShaderType::kVertex);
  CHECK(shaders[0].words == std::vector<std::uint32_t>(vs_ucode.begin(), vs_ucode.end()));
  CHECK(shaders[1].type == ShaderType::kPixel);
  CHECK(shaders[1].guest_addr == 0U);
  CHECK(shaders[1].words == std::vector<std::uint32_t>{0xAABBCCDDU, 0x11223344U, 0x55667788U});

  // Verify draws (3 executed, 1 predicated out).
  const auto draws = backend.Draws();
  REQUIRE(draws.size() == 3U);
  CHECK(draws[0].primitive_type == PrimitiveType::kTriangleList);
  CHECK(draws[0].is_indexed);
  CHECK(draws[0].index_format == IndexFormat::kInt16);
  CHECK(draws[0].index_endian == Endian::k8in16);
  CHECK(draws[0].index_count == 36U);
  CHECK(draws[0].index_buffer_phys_addr == 0x00300000U);
  CHECK(draws[0].index_buffer_size_words == 18U);
  CHECK(draws[0].base_vertex == 5);
  CHECK(draws[0].min_vertex_index == 10U);
  CHECK(draws[0].max_vertex_index == 1000U);
  CHECK(draws[0].viz_query_info == 7U);

  CHECK(draws[1].primitive_type == PrimitiveType::kRectangleList);
  CHECK(draws[1].index_source == IndexSource::kImmediate);
  CHECK(draws[1].inline_indices == std::vector<std::uint32_t>{0U, 1U, 2U});

  CHECK(draws[2].primitive_type == PrimitiveType::kQuadList);
  CHECK_FALSE(draws[2].is_indexed);

  // Verify resolves (color + depth).
  const auto resolves = backend.Resolves();
  REQUIRE(resolves.size() == 2U);
  CHECK_FALSE(resolves[0].is_depth_source());
  CHECK(resolves[0].copy_dest_base_phys == 0x00400000U);
  CHECK(resolves[0].copy_dest_pitch.copy_dest_pitch() == 1280U);
  CHECK(resolves[0].copy_dest_pitch.copy_dest_height() == 720U);
  CHECK(resolves[0].copy_dest_info.copy_dest_format() == ColorFormat::k_8_8_8_8);
  CHECK(resolves[0].copy_dest_info.copy_dest_swap());
  CHECK(resolves[0].copy_control.copy_command() == CopyCommand::kConvert);
  CHECK(resolves[0].copy_control.color_clear_enable());
  CHECK(resolves[0].copy_control.depth_clear_enable());
  CHECK(resolves[0].clear_color == 0xFF00AA55U);
  CHECK(resolves[0].depth_clear_value.stencil_clear() == 0x11U);
  CHECK(resolves[0].depth_clear_value.depth_clear() == 0xFFFFFFU);
  CHECK(resolves[1].is_depth_source());

  // Verify GPU->CPU memory writes & events.
  CHECK(mem.Read<std::uint32_t>(fence_addr) == 0x12345678U);
  CHECK(mem.Read<std::uint32_t>(fence_addr + 8U) == 0xAAAABBBBU);
  CHECK(mem.Read<std::uint32_t>(fence_addr + 12U) == 0xCCCCDDDDU);
  CHECK(mem.Read<std::uint32_t>(fence_addr + 16U) == 0x77778888U);
  CHECK(mem.Read<std::uint32_t>(fence_addr + 24U) == 0xCAFE0001U);
  CHECK(mem.Read<std::uint32_t>(fence_addr + 28U) == 0xBABE0002U);

  const auto mem_writes = backend.MemWrites();
  REQUIRE(mem_writes.size() == 4U);
  CHECK_FALSE(mem_writes[0].is_64bit);
  CHECK(mem_writes[1].is_64bit);
  CHECK(mem_writes[1].value == ((0xCCCCDDDDULL << 32U) | 0xAAAABBBBULL));
  CHECK(mem_writes[3].is_64bit);
  CHECK(mem_writes[3].value == ((0xBABE0002ULL << 32U) | 0xCAFE0001ULL));

  CHECK(backend.Events() == std::vector<std::uint32_t>{0x14U, 0x15U, 0x16U});
  CHECK(backend.Interrupts() == std::vector<std::uint32_t>{1U});
  CHECK(backend.Invalidates() == std::vector<std::uint32_t>{0xFFU});
  CHECK(backend.FlushCount() == 1U);

  const auto swaps = backend.Swaps();
  REQUIRE(swaps.size() == 2U);
  CHECK(swaps[0].frontbuffer_ptr == 0xA0400000U);
  CHECK(swaps[0].width == 1280U);
  CHECK(swaps[0].height == 720U);
  CHECK(swaps[1].frontbuffer_ptr == 0xA0500000U);
  CHECK(swaps[1].width == 1920U);
  CHECK(swaps[1].height == 1080U);

  const CommandProcessorStats stats = cp.Stats();
  CHECK(stats.draws_dispatched == 3U);
  CHECK(stats.resolves_dispatched == 2U);
  CHECK(stats.shaders_loaded == 2U);
  CHECK(stats.swaps_executed == 2U);
  CHECK(stats.predicated_packets_skipped == 1U);
  CHECK(stats.unknown_packets == 1U);
}

TEST_CASE(
    "CommandProcessor async worker, WAIT_REG_MEM unblock, shutdown cancellation, and writeback",
    "[gpu][pm4]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  RecordingCommandBackend backend;
  CommandProcessor cp(&mem, &backend);

  const std::uint32_t rb_base =
      mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t wb_addr =
      mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t gate_addr =
      mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t gate_phys = xello::memory::Memory::PhysicalMirrorToPhysical(gate_addr);
  const std::uint32_t done_phys = gate_phys + 4U;

  // 32-dword ring buffer (log2 = 4 -> 128 bytes = 32 dwords) to exercise wrap-around on worker.
  REQUIRE(cp.InitializeRingBuffer(rb_base, 4U));
  cp.EnableReadPointerWriteBack(wb_addr, 0U);
  mem.Write<std::uint32_t>(gate_addr, 0U);
  mem.Write<std::uint32_t>(gate_addr + 4U, 0U);

  cp.StartWorkerThread();
  CHECK(cp.IsWorkerRunning());
  cp.StartWorkerThread();  // Idempotent

  // Batch 1: WAIT_REG_MEM on memory (waiting until *gate_addr == 0xCAFEBABE), followed by
  // PM4_MEM_WRITE signaling *done_addr = 0x55AA1234 and PM4_XE_SWAP.
  std::vector<std::uint32_t> batch1{
      Pm4MakeType3Header(Pm4Opcode::kWaitRegMem, 5U),
      (1U << 4U) | static_cast<std::uint32_t>(Pm4WaitCompareFunc::kEqual),
      gate_phys | static_cast<std::uint32_t>(Endian::k8in32),
      0xCAFEBABEU,
      0xFFFFFFFFU,
      0x10U,
      Pm4MakeType3Header(Pm4Opcode::kMemWrite, 2U),
      done_phys | static_cast<std::uint32_t>(Endian::k8in32),
      0x55AA1234U,
      Pm4MakeType3Header(Pm4Opcode::kXeSwap, 4U),
      pm4_xe_swap_magic,
      0xA0400000U,
      1280U,
      720U,
  };
  std::uint32_t wptr = WriteRingWords(mem, rb_base, 32U, 0U, batch1);
  cp.UpdateWritePointer(wptr);

  // Confirm worker is still blocked on PM4_WAIT_REG_MEM before gate is signaled.
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  CHECK(mem.Read<std::uint32_t>(gate_addr + 4U) == 0U);
  CHECK(backend.Swaps().empty());

  // Unblock PM4_WAIT_REG_MEM from another thread!
  mem.Write<std::uint32_t>(gate_addr, 0xCAFEBABEU);
  REQUIRE(cp.WaitUntilIdle(2000U));
  CHECK(mem.Read<std::uint32_t>(gate_addr + 4U) == 0x55AA1234U);
  CHECK(backend.Swaps().size() == 1U);
  CHECK(cp.read_pointer() == wptr);
  CHECK(mem.Read<std::uint32_t>(wb_addr) == wptr);

  // Batch 2: Wrap around end of 32-dword ring buffer + register-mode WAIT_REG_MEM (already
  // satisfied)
  // + unsatisfiable WAIT_REG_MEM canceled cleanly by StopWorkerThread().
  std::vector<std::uint32_t> batch2(16U, Pm4MakeType2Nop());
  // Set SCRATCH_REG7 = 0x42, immediately pass reg-mode WAIT_REG_MEM on SCRATCH_REG7 == 0x42.
  batch2.push_back(Pm4MakeType0Header(RegIndex(Register::kScratchReg7), 1U));
  batch2.push_back(0x42U);
  batch2.push_back(Pm4MakeType3Header(Pm4Opcode::kWaitRegMem, 5U));
  batch2.push_back(static_cast<std::uint32_t>(Pm4WaitCompareFunc::kEqual));
  batch2.push_back(RegIndex(Register::kScratchReg7));
  batch2.push_back(0x42U);
  batch2.push_back(0xFFU);
  batch2.push_back(0x10U);
  wptr = WriteRingWords(mem, rb_base, 32U, wptr, batch2);
  cp.UpdateWritePointer(wptr);
  REQUIRE(cp.WaitUntilIdle(2000U));
  CHECK(cp.register_file().Read(Register::kScratchReg7) == 0x42U);
  CHECK(mem.Read<std::uint32_t>(wb_addr) == wptr);

  // Now submit an unsatisfiable WAIT_REG_MEM and verify StopWorkerThread() aborts it promptly.
  const std::array<std::uint32_t, 6> hanging_wait{
      Pm4MakeType3Header(Pm4Opcode::kWaitRegMem, 5U),
      (1U << 4U) | static_cast<std::uint32_t>(Pm4WaitCompareFunc::kEqual),
      gate_phys | static_cast<std::uint32_t>(Endian::k8in32),
      0xDEADC0DEU,
      0xFFFFFFFFU,
      0x10U,
  };
  wptr = WriteRingWords(mem, rb_base, 32U, wptr, hanging_wait);
  cp.UpdateWritePointer(wptr);
  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  const auto stop_start = std::chrono::steady_clock::now();
  cp.StopWorkerThread();
  const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - stop_start)
                           .count();
  CHECK_FALSE(cp.IsWorkerRunning());
  CHECK(stop_ms < 500);

  // Verify ClearStopRequest & SetBackend(nullptr) work cleanly.
  cp.ClearStopRequest();
  cp.SetBackend(nullptr);
  CHECK(cp.ExecuteIndirectBuffer(0U, 0U));
}

TEST_CASE("RegisterName exhaustive coverage and CommandProcessor defensive error paths",
          "[gpu][pm4]") {
  // Exercise every named Xenos register in RegisterName() and ClassifyRegisterDirtyFlag().
  constexpr std::array<Register, 81> all_named_registers{
      Register::kCpRbBase,
      Register::kCpRbCntl,
      Register::kCpRbRptrAddr,
      Register::kCpRbRptr,
      Register::kCpRbWptr,
      Register::kCpRbWptrDelay,
      Register::kCpRbRptrWr,
      Register::kScratchUmsk,
      Register::kScratchAddr,
      Register::kScratchReg0,
      Register::kScratchReg1,
      Register::kScratchReg2,
      Register::kScratchReg3,
      Register::kScratchReg4,
      Register::kScratchReg5,
      Register::kScratchReg6,
      Register::kScratchReg7,
      Register::kRbSurfaceInfo,
      Register::kRbColorInfo,
      Register::kRbDepthInfo,
      Register::kRbColor1Info,
      Register::kRbColor2Info,
      Register::kRbColor3Info,
      Register::kPaScScreenScissorTl,
      Register::kPaScScreenScissorBr,
      Register::kPaScWindowOffset,
      Register::kPaScWindowScissorTl,
      Register::kPaScWindowScissorBr,
      Register::kVgtMaxVtxIndx,
      Register::kVgtMinVtxIndx,
      Register::kVgtIndxOffset,
      Register::kVgtMultiPrimIbResetIndx,
      Register::kRbColorMask,
      Register::kRbBlendRed,
      Register::kRbBlendGreen,
      Register::kRbBlendBlue,
      Register::kRbBlendAlpha,
      Register::kRbFogColor,
      Register::kRbStencilRefMaskBf,
      Register::kRbStencilRefMask,
      Register::kRbAlphaRef,
      Register::kPaClVportXScale,
      Register::kPaClVportXOffset,
      Register::kPaClVportYScale,
      Register::kPaClVportYOffset,
      Register::kPaClVportZScale,
      Register::kPaClVportZOffset,
      Register::kSqProgramCntl,
      Register::kSqContextMisc,
      Register::kSqInterpolatorCntl,
      Register::kSqWrapping0,
      Register::kSqWrapping1,
      Register::kSqPsProgram,
      Register::kSqVsProgram,
      Register::kVgtOutputPathCntl,
      Register::kVgtHosCntl,
      Register::kVgtHosMaxTessLevel,
      Register::kVgtHosMinTessLevel,
      Register::kVgtHosReuseDepth,
      Register::kVgtDrawInitiator,
      Register::kRbDepthControl,
      Register::kRbBlendControl0,
      Register::kRbColorControl,
      Register::kPaClClipCntl,
      Register::kPaSuScModeCntl,
      Register::kPaClVteCntl,
      Register::kRbModeControl,
      Register::kRbSampleCountCtl,
      Register::kRbColorDestMask,
      Register::kRbBlendControl1,
      Register::kRbBlendControl2,
      Register::kRbBlendControl3,
      Register::kPaSuPointSize,
      Register::kPaSuPointMinMax,
      Register::kPaSuLineCntl,
      Register::kPaSuVtxCntl,
      Register::kRbCopyControl,
      Register::kRbCopyDestBase,
      Register::kRbCopyDestPitch,
      Register::kRbCopyDestInfo,
      Register::kRbCopyDestPixelOffset,
  };
  for (Register reg : all_named_registers) {
    CHECK(RegisterName(RegIndex(reg)) != "UNKNOWN");
    CHECK(ClassifyRegisterDirtyFlag(RegIndex(reg)) != RegisterDirtyFlag::kNone);
  }
  CHECK(RegisterName(RegIndex(Register::kRbDepthClearValue)) == "RB_DEPTHCLEARVALUE");
  CHECK(RegisterName(RegIndex(Register::kRbClearColor)) == "RB_CLEAR_COLOR");
  CHECK(RegisterName(RegIndex(Register::kRbColorClearHi)) == "RB_COLORCLEARHI");

  // WriteRange OOB break guard.
  RegisterFile regs;
  const std::array<std::uint32_t, 3> oob_vals{1U, 2U, 3U};
  regs.WriteRange(register_file_size - 1U, oob_vals, false);
  CHECK(regs.Read(register_file_size - 1U) == 1U);

  // Uninitialized / null memory CommandProcessor safety.
  CommandProcessor null_cp(nullptr, nullptr);
  CHECK(null_cp.ProcessRingBufferOnce() == 0U);
  CHECK_FALSE(null_cp.ExecuteIndirectBuffer(0xA0001000U, 4U));
  null_cp.EnableReadPointerWriteBack(0xA0001000U, 0U);

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  RecordingCommandBackend backend;
  CommandProcessor cp(&mem, &backend);

  // Invalid writeback targets (0x50000000 unallocated, 0xFFFFFFFE misaligned/OOB).
  cp.EnableReadPointerWriteBack(0x50000000U, 0U);
  cp.EnableReadPointerWriteBack(0xFFFFFFFEU, 0U);

  const std::uint32_t ib_addr =
      mem.AllocatePhysical(0x4000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t rb_base =
      mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(cp.InitializeRingBuffer(rb_base, 4U));  // 32 dwords

  // Malformed / short payload guards + unknown target types + OOB guards in one IB.
  std::vector<std::uint32_t> edge_cmds;
  auto push = [&](std::initializer_list<std::uint32_t> words) {
    edge_cmds.insert(edge_cmds.end(), words.begin(), words.end());
  };

  push({0x40000000U});  // Type-1 word inside IB -> unknown_packets++
  push({Pm4MakeType3Header(Pm4Opcode::kSetConstant, 1U), 0U});
  push({Pm4MakeType3Header(Pm4Opcode::kSetConstant, 2U), (99U << 16U), 0x1U});
  push({Pm4MakeType3Header(Pm4Opcode::kSetConstant2, 1U), 0x2000U});
  push({Pm4MakeType3Header(Pm4Opcode::kLoadAluConstant, 2U), 0U, 0U});
  push({Pm4MakeType3Header(Pm4Opcode::kLoadAluConstant, 3U), 0x50000000U, 0U, 4U});
  // LOAD_ALU_CONSTANT hitting end of ALU bank (offset 2046, count 8 -> stops cleanly at 2048).
  push({Pm4MakeType3Header(Pm4Opcode::kLoadAluConstant, 3U), 0x00000000U, 2046U, 8U});
  // LOAD_ALU_CONSTANT hitting end of 512 MiB physical RAM.
  push({Pm4MakeType3Header(Pm4Opcode::kLoadAluConstant, 3U), 0x1FFFFFFCU, 0U, 4U});
  push({Pm4MakeType3Header(Pm4Opcode::kRegRmw, 2U), 0U, 0U});
  push({Pm4MakeType3Header(Pm4Opcode::kCondWrite, 2U), 0U, 0U});
  push({Pm4MakeType3Header(Pm4Opcode::kCondWrite, 6U), (1U << 4U) | 3U, 0x50000000U, 0U, 0U, 0U,
        0U});
  push({Pm4MakeType3Header(Pm4Opcode::kWaitRegMem, 2U), 0U, 0U});
  push({Pm4MakeType3Header(Pm4Opcode::kWaitRegMem, 5U), (1U << 4U) | 3U, 0x50000000U, 0U, 0U, 0U});
  push({Pm4MakeType3Header(Pm4Opcode::kMemWrite, 1U), 0U});
  push({Pm4MakeType3Header(Pm4Opcode::kMemWrite, 2U), 0x50000000U, 0U});
  push({Pm4MakeType3Header(Pm4Opcode::kMemWrite, 3U), 0x1FFFFFFCU, 1U, 2U});
  push({Pm4MakeType3Header(Pm4Opcode::kEventWriteShd, 1U), 0U});
  push({Pm4MakeType3Header(Pm4Opcode::kEventWriteExt, 1U), 0U});
  push({Pm4MakeType3Header(Pm4Opcode::kImLoad, 1U), 0U});
  push({Pm4MakeType3Header(Pm4Opcode::kImLoad, 2U), 0x50000000U, 4U});
  push({Pm4MakeType3Header(Pm4Opcode::kImLoad, 2U), 0x1FFFFFFCU, 16U});
  push({Pm4MakeType3Header(Pm4Opcode::kImLoadImmediate, 1U), 0U});
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx, 2U), 0U, 0U});
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 1U), 0U});
  push({Pm4MakeType3Header(Pm4Opcode::kXeSwap, 1U), 0xA0600000U});
  // Resolve with non-physical copy_dest_base fallback.
  RbModeControl copy_mode{};
  copy_mode.set_edram_mode(EdramMode::kCopy);
  push({Pm4MakeType0Header(RegIndex(Register::kRbModeControl), 1U), copy_mode.raw});
  push({Pm4MakeType0Header(RegIndex(Register::kRbCopyDestBase), 1U), 0x50001234U});
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 2U), 0U, 3U});

  WriteBufferWords(mem, ib_addr, edge_cmds);
  REQUIRE(cp.ExecuteIndirectBuffer(ib_addr, static_cast<std::uint32_t>(edge_cmds.size())));
  CHECK(cp.Stats().unknown_packets == 1U);
  REQUIRE(backend.Swaps().size() == 1U);
  CHECK(backend.Swaps()[0].frontbuffer_ptr == 0xA0600000U);
  CHECK(backend.Swaps()[0].width == 0U);
  REQUIRE(backend.Resolves().size() == 1U);
  CHECK(backend.Resolves()[0].copy_dest_base_phys == 0x50001234U);

  // Exercise synchronous RequestStop() aborting a WAIT_REG_MEM from a helper thread.
  const std::array<std::uint32_t, 6> sync_wait{
      Pm4MakeType3Header(Pm4Opcode::kWaitRegMem, 5U),
      static_cast<std::uint32_t>(Pm4WaitCompareFunc::kAlwaysFail),
      RegIndex(Register::kScratchReg0),
      0U,
      0xFFFFFFFFU,
      0x10U,
  };
  WriteBufferWords(mem, ib_addr, sync_wait);
  std::thread canceller([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    cp.RequestStop();
  });
  CHECK(cp.ExecuteIndirectBuffer(ib_addr, static_cast<std::uint32_t>(sync_wait.size())));
  canceller.join();
  cp.ClearStopRequest();

  // Exercise worker thread partial-packet wait-and-resume path.
  cp.StartWorkerThread();
  const std::array<std::uint32_t, 2> split_pkt{
      Pm4MakeType0Header(RegIndex(Register::kScratchReg6), 1U),
      0x99887766U,
  };
  (void)WriteRingWords(mem, rb_base, 32U, 0U, split_pkt);
  cp.UpdateWritePointer(1U);  // Only header visible -> worker sleeps on partial packet
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  cp.UpdateWritePointer(2U);  // Complete packet -> worker finishes immediately
  REQUIRE(cp.WaitUntilIdle(2000U));
  CHECK(cp.register_file().Read(Register::kScratchReg6) == 0x99887766U);
  cp.StopWorkerThread();
}

TEST_CASE("PM4 predicated tiling 64-bit SET_BIN_MASK/SELECT and Reset semantics",
          "[gpu][pm4][command_processor]") {
  CHECK(Pm4OpcodeName(Pm4Opcode::kSetPredication) == "PM4_SET_PREDICATION");
  CHECK(Pm4OpcodeName(Pm4Opcode::kCondExec) == "PM4_COND_EXEC");
  CHECK(Pm4OpcodeName(Pm4Opcode::kSetBinMask) == "PM4_SET_BIN_MASK");
  CHECK(Pm4OpcodeName(Pm4Opcode::kSetBinSelect) == "PM4_SET_BIN_SELECT");
  CHECK(Pm4OpcodeName(Pm4Opcode::kVizQuery) == "PM4_VIZ_QUERY");
  CHECK(Pm4OpcodeName(Pm4Opcode::kEventWriteZpd) == "PM4_EVENT_WRITE_ZPD");

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  RecordingCommandBackend backend;
  CommandProcessor cp(&mem, &backend);

  CHECK(cp.bin_mask() == 0xFFFFFFFFFFFFFFFFULL);
  CHECK(cp.bin_select() == 0xFFFFFFFFFFFFFFFFULL);
  CHECK_FALSE(cp.predication_active());
  CHECK_FALSE(cp.predication_skip());

  const std::uint32_t rb_base =
      mem.AllocatePhysical(0x4000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t ib_addr =
      mem.AllocatePhysical(0x4000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(cp.InitializeRingBuffer(rb_base, 8U));  // 512 dwords

  RbModeControl draw_mode{};
  draw_mode.set_edram_mode(EdramMode::kColorDepth);
  VgtDrawInitiator draw_init{};
  draw_init.set_prim_type(PrimitiveType::kTriangleList);
  draw_init.set_source_select(IndexSource::kAutoIndex);

  // Indirect buffer runs inside the 64-bit bin state established in the primary ring buffer:
  // bin_mask = 0x00010000_00000000, bin_select = 0x00020000_00000000 -> disjoint upper bits!
  std::vector<std::uint32_t> ib_cmds;
  auto push_ib = [&](std::initializer_list<std::uint32_t> words) {
    ib_cmds.insert(ib_cmds.end(), words.begin(), words.end());
  };
  // Draw #1: predicated -> skipped because (bin_mask & bin_select) == 0.
  push_ib({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 2U, /*predicate=*/true), draw_init.raw, 3U});
  // Unpredicated register write still executes.
  push_ib({Pm4MakeType0Header(RegIndex(Register::kScratchReg0), 1U), 0xABCD1234U});
  // Switch bin_select to 0x00010000_00000000 (word 0 = lo, word 1 = hi) -> matches!
  push_ib({Pm4MakeType3Header(Pm4Opcode::kSetBinSelect, 2U), 0x00000000U, 0x00010000U});
  // Draw #2: predicated -> executes!
  push_ib({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 2U, /*predicate=*/true), draw_init.raw, 6U});
  // Switch bin_mask to 0x00000000_00000008 (word 0 = lo, word 1 = hi) -> disjoint again!
  push_ib({Pm4MakeType3Header(Pm4Opcode::kSetBinMask, 2U), 0x00000008U, 0x00000000U});
  // Draw #3 (PM4_DRAW_INDX): predicated -> skipped!
  push_ib(
      {Pm4MakeType3Header(Pm4Opcode::kDrawIndx, 3U, /*predicate=*/true), 0U, draw_init.raw, 9U});
  WriteBufferWords(mem, ib_addr, ib_cmds);

  std::vector<std::uint32_t> ring_cmds;
  auto push_ring = [&](std::initializer_list<std::uint32_t> words) {
    ring_cmds.insert(ring_cmds.end(), words.begin(), words.end());
  };
  push_ring({Pm4MakeType0Header(RegIndex(Register::kRbModeControl), 1U), draw_mode.raw});
  // Set 64-bit bin_mask = 0x00010000_00000000 and bin_select = 0x00020000_00000000 (LO, HI).
  push_ring({Pm4MakeType3Header(Pm4Opcode::kSetBinMask, 2U), 0x00000000U, 0x00010000U});
  push_ring({Pm4MakeType3Header(Pm4Opcode::kSetBinSelect, 2U), 0x00000000U, 0x00020000U});
  push_ring({Pm4MakeType3Header(Pm4Opcode::kIndirectBuffer, 2U), ib_addr,
             static_cast<std::uint32_t>(ib_cmds.size())});

  const std::uint32_t wptr =
      WriteRingWords(mem, rb_base, cp.ring_buffer_size_dwords(), 0U, ring_cmds);
  cp.UpdateWritePointer(wptr);
  CHECK(cp.ProcessRingBufferOnce() == 4U);

  CHECK(cp.bin_mask() == 0x0000000000000008ULL);
  CHECK(cp.bin_select() == 0x0001000000000000ULL);
  CHECK(cp.register_file().Read(Register::kScratchReg0) == 0xABCD1234U);

  const auto draws = backend.Draws();
  REQUIRE(draws.size() == 1U);
  CHECK(draws[0].index_count == 6U);

  const CommandProcessorStats stats = cp.Stats();
  CHECK(stats.draws_dispatched == 1U);
  CHECK(stats.bin_predicated_draws_skipped == 2U);
  CHECK(stats.predicated_packets_skipped == 2U);

  // Verify Reset() restores default all-ones bin masks, clears predication, stats, and registers.
  cp.Reset();
  CHECK(cp.bin_mask() == 0xFFFFFFFFFFFFFFFFULL);
  CHECK(cp.bin_select() == 0xFFFFFFFFFFFFFFFFULL);
  CHECK_FALSE(cp.predication_active());
  CHECK_FALSE(cp.predication_skip());
  CHECK(cp.Stats() == CommandProcessorStats{});
  CHECK(cp.register_file().Read(Register::kScratchReg0) == 0U);
}

TEST_CASE("PM4_COND_EXEC executes and skips accurately in ring buffer and indirect buffer",
          "[gpu][pm4][command_processor]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  RecordingCommandBackend backend;
  CommandProcessor cp(&mem, &backend);

  const std::uint32_t rb_base =
      mem.AllocatePhysical(0x4000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t ib_addr =
      mem.AllocatePhysical(0x4000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t cond_mem =
      mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t cond_phys = xello::memory::Memory::PhysicalMirrorToPhysical(cond_mem);

  // Guest RAM condition words (written in Xbox 360 big-endian via mem.Write<uint32_t>).
  mem.Write<std::uint32_t>(cond_mem + 0U, 0x00000000U);  // false
  mem.Write<std::uint32_t>(cond_mem + 4U, 0x00000001U);  // true
  mem.Write<std::uint32_t>(cond_mem + 8U, 0x000000A0U);  // bitmask test (bits 7 & 5 set)

  // 1. Indirect buffer tests: 2-word false skip, 2-word true execute, 3-word masked skip/execute,
  //    4-word Adreno/Xenos form, bin-predicated COND_EXEC skip, and malformed OOB skip clamp!
  std::vector<std::uint32_t> ib_cmds;
  auto push_ib = [&](std::initializer_list<std::uint32_t> words) {
    ib_cmds.insert(ib_cmds.end(), words.begin(), words.end());
  };

  // False 2-word COND_EXEC skips 2 dwords (Type-0 write to SCRATCH_REG0).
  push_ib({Pm4MakeType3Header(Pm4Opcode::kCondExec, 2U), cond_phys, 2U});
  push_ib({Pm4MakeType0Header(RegIndex(Register::kScratchReg0), 1U), 0xBAD00000U});

  // True 2-word COND_EXEC executes following Type-0 write to SCRATCH_REG1.
  push_ib({Pm4MakeType3Header(Pm4Opcode::kCondExec, 2U), (cond_phys + 4U), 2U});
  push_ib({Pm4MakeType0Header(RegIndex(Register::kScratchReg1), 1U), 0x11112222U});

  // 3-word masked COND_EXEC: (0xA0 & 0x01) == 0 -> skips SCRATCH_REG2 write.
  push_ib({Pm4MakeType3Header(Pm4Opcode::kCondExec, 3U),
           (cond_phys + 8U) | static_cast<std::uint32_t>(Endian::k8in32), 0x00000001U, 2U});
  push_ib({Pm4MakeType0Header(RegIndex(Register::kScratchReg2), 1U), 0xBAD00002U});

  // 3-word masked COND_EXEC: (0xA0 & 0x20) != 0 -> executes SCRATCH_REG3 write.
  push_ib({Pm4MakeType3Header(Pm4Opcode::kCondExec, 3U), cond_phys + 8U, 0x00000020U, 2U});
  push_ib({Pm4MakeType0Header(RegIndex(Register::kScratchReg3), 1U), 0x33334444U});

  // 4-word Adreno/Xenos CP_COND_EXEC form: false -> skips SCRATCH_REG4 write.
  push_ib({Pm4MakeType3Header(Pm4Opcode::kCondExec, 4U), cond_phys, cond_phys, 0xFFFFFFFFU, 2U});
  push_ib({Pm4MakeType0Header(RegIndex(Register::kScratchReg4), 1U), 0xBAD00004U});

  // Bin-predicated COND_EXEC with disjoint bin_mask & bin_select skips its body even though
  // condition word in guest RAM is non-zero!
  push_ib({Pm4MakeType3Header(Pm4Opcode::kSetBinMask, 2U), 0x1U, 0U});
  push_ib({Pm4MakeType3Header(Pm4Opcode::kSetBinSelect, 2U), 0x2U, 0U});
  push_ib({Pm4MakeType3Header(Pm4Opcode::kCondExec, 2U, /*predicate=*/true), cond_phys + 4U, 2U});
  push_ib({Pm4MakeType0Header(RegIndex(Register::kScratchReg5), 1U), 0xBAD00005U});
  push_ib({Pm4MakeType3Header(Pm4Opcode::kSetBinMask, 2U), 0xFFFFFFFFU, 0xFFFFFFFFU});
  push_ib({Pm4MakeType3Header(Pm4Opcode::kSetBinSelect, 2U), 0xFFFFFFFFU, 0xFFFFFFFFU});

  // Sentinel write after all valid COND_EXEC blocks to prove exact cursor alignment.
  push_ib({Pm4MakeType0Header(RegIndex(Register::kScratchReg6), 1U), 0x55556666U});

  // Invalid address COND_EXEC must safely no-op without OOB read, followed by malformed huge
  // skip_count that clamps cleanly to end of IB without OOB access.
  push_ib({Pm4MakeType3Header(Pm4Opcode::kCondExec, 2U), 0x50000000U, 2U});
  push_ib({Pm4MakeType3Header(Pm4Opcode::kCondExec, 2U), cond_phys, 0xFFFFFFFFU});
  push_ib({Pm4MakeType0Header(RegIndex(Register::kScratchReg7), 1U), 0xBAD00007U});

  WriteBufferWords(mem, ib_addr, ib_cmds);
  REQUIRE(cp.ExecuteIndirectBuffer(ib_addr, static_cast<std::uint32_t>(ib_cmds.size())));

  CHECK(cp.register_file().Read(Register::kScratchReg0) == 0U);
  CHECK(cp.register_file().Read(Register::kScratchReg1) == 0x11112222U);
  CHECK(cp.register_file().Read(Register::kScratchReg2) == 0U);
  CHECK(cp.register_file().Read(Register::kScratchReg3) == 0x33334444U);
  CHECK(cp.register_file().Read(Register::kScratchReg4) == 0U);
  CHECK(cp.register_file().Read(Register::kScratchReg5) == 0U);
  CHECK(cp.register_file().Read(Register::kScratchReg6) == 0x55556666U);
  CHECK(cp.register_file().Read(Register::kScratchReg7) == 0U);
  CHECK(cp.Stats().cond_exec_skipped == 5U);

  // 2. Primary ring buffer test with wrap-around across a tiny 16-dword ring!
  cp.Reset();
  REQUIRE(cp.InitializeRingBuffer(rb_base, 3U));  // 16 dwords

  // Advance rptr to dword 12 so the COND_EXEC + skipped body wraps across dword 15 -> 0!
  std::vector<std::uint32_t> nops(12U, Pm4MakeType2Nop());
  std::uint32_t wptr = WriteRingWords(mem, rb_base, 16U, 0U, nops);
  cp.UpdateWritePointer(wptr);
  CHECK(cp.ProcessRingBufferOnce() == 12U);
  CHECK(cp.read_pointer() == 12U);

  // Place COND_EXEC (3 dwords: 12,13,14) + skipped write (2 dwords: 15,0) + live write (2 dwords:
  // 1,2) = 7 dwords total wrapping across the ring boundary!
  const std::array<std::uint32_t, 7> wrapped_cond{
      Pm4MakeType3Header(Pm4Opcode::kCondExec, 2U),
      cond_phys,  // 0 -> skip 2 dwords across wrap boundary (15, 0)
      2U,
      Pm4MakeType0Header(RegIndex(Register::kScratchReg0), 1U),
      0xDEAD0000U,
      Pm4MakeType0Header(RegIndex(Register::kScratchReg1), 1U),
      0xCAFE9999U,
  };
  wptr = WriteRingWords(mem, rb_base, 16U, 12U, wrapped_cond);
  cp.UpdateWritePointer(wptr);
  CHECK(cp.ProcessRingBufferOnce() == 2U);
  CHECK(cp.read_pointer() == wptr);
  CHECK(cp.register_file().Read(Register::kScratchReg0) == 0U);
  CHECK(cp.register_file().Read(Register::kScratchReg1) == 0xCAFE9999U);
  CHECK(cp.Stats().cond_exec_skipped == 1U);

  // Malformed oversized skip_count inside ring buffer clamps safely to wptr without overshooting.
  const std::array<std::uint32_t, 5> oob_ring_cond{
      Pm4MakeType3Header(Pm4Opcode::kCondExec, 2U),
      cond_phys,
      500U,
      Pm4MakeType0Header(RegIndex(Register::kScratchReg2), 1U),
      0xDEAD2222U,
  };
  wptr = WriteRingWords(mem, rb_base, 16U, wptr, oob_ring_cond);
  cp.UpdateWritePointer(wptr);
  CHECK(cp.ProcessRingBufferOnce() == 1U);
  CHECK(cp.read_pointer() == wptr);
  CHECK(cp.register_file().Read(Register::kScratchReg2) == 0U);
  CHECK(cp.Stats().cond_exec_skipped == 2U);
}

TEST_CASE("PM4_VIZ_QUERY, PM4_EVENT_WRITE_ZPD, and PM4_SET_PREDICATION guest RAM writeback",
          "[gpu][pm4][command_processor]") {
  // Verify minimal ICommandBackend subclass without OnVizQuery/OnEventWriteZpd overrides compiles.
  class MinimalBackend final : public ICommandBackend {
   public:
    void OnShaderLoad(ShaderType, std::uint32_t, std::span<const std::uint32_t>) override {}
    void OnDraw(const DrawCallInfo&) override {}
    void OnResolve(const ResolveInfo&) override {}
    void OnMemoryWrite(std::uint32_t, std::uint64_t, bool, Endian) override {}
    void OnEventWrite(std::uint32_t) override {}
    void OnSwap(std::uint32_t, std::uint32_t, std::uint32_t) override {}
  };
  MinimalBackend minimal_backend;
  minimal_backend.OnVizQuery(VizQueryInfo{});
  minimal_backend.OnEventWriteZpd(0x15U, 0U);

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  RecordingCommandBackend backend;
  CommandProcessor cp(&mem, &backend);

  const std::uint32_t ib_addr =
      mem.AllocatePhysical(0x4000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t query_mem =
      mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t query_phys = xello::memory::Memory::PhysicalMirrorToPhysical(query_mem);

  // Verify additive registers (VGT_EVENT_INITIATOR, PA_SC_VIZ_QUERY, RB_SAMPLE_COUNT_ADDR,
  // PA_SU_POLY_OFFSET_*) work cleanly in RegisterFile.
  PaScVizQuery viz_reg{};
  viz_reg.set_viz_query_ena(true);
  viz_reg.set_viz_query_id(19U);
  viz_reg.set_kill_pix_post_hi_z(true);
  viz_reg.set_kill_pix_post_detail_z(false);
  cp.register_file().Write(Register::kPaScVizQuery, viz_reg.raw);
  CHECK(cp.register_file().pa_sc_viz_query().viz_query_ena());
  CHECK(cp.register_file().pa_sc_viz_query().viz_query_id() == 19U);
  CHECK(cp.register_file().pa_sc_viz_query().kill_pix_post_hi_z());
  CHECK_FALSE(cp.register_file().pa_sc_viz_query().kill_pix_post_detail_z());

  cp.register_file().WriteFloat(Register::kPaSuPolyOffsetFrontScale, 1.5F);
  cp.register_file().WriteFloat(Register::kPaSuPolyOffsetFrontOffset, -0.0005F);
  cp.register_file().WriteFloat(Register::kPaSuPolyOffsetBackScale, 2.0F);
  cp.register_file().WriteFloat(Register::kPaSuPolyOffsetBackOffset, 0.001F);
  CHECK(cp.register_file().pa_su_poly_offset_front_scale() == Catch::Approx(1.5F));
  CHECK(cp.register_file().pa_su_poly_offset_front_offset() == Catch::Approx(-0.0005F));
  CHECK(cp.register_file().pa_su_poly_offset_back_scale() == Catch::Approx(2.0F));
  CHECK(cp.register_file().pa_su_poly_offset_back_offset() == Catch::Approx(0.001F));

  // Slot layout inside query_mem:
  //   +0x00: PM4_VIZ_QUERY default fallback writeback slot (initialized to 0)
  //   +0x04: PM4_VIZ_QUERY custom backend override slot (initialized to 0)
  //   +0x20: PM4_EVENT_WRITE_ZPD 8-dword D3D9 sentinel block (0xFFFFFEED) via RB_SAMPLE_COUNT_ADDR
  //   +0x60: PM4_EVENT_WRITE_ZPD explicit 2-word backend override slot
  //   +0x80: PM4_SET_PREDICATION occluded slot (0)
  //   +0x84: PM4_SET_PREDICATION visible slot (0x80000001)
  mem.Write<std::uint32_t>(query_mem + 0x00U, 0U);
  mem.Write<std::uint32_t>(query_mem + 0x04U, 0U);
  for (std::uint32_t i = 0U; i < 8U; ++i) {
    mem.Write<std::uint32_t>(query_mem + 0x20U + (i * 4U), pm4_zpd_sentinel);
  }
  mem.Write<std::uint32_t>(query_mem + 0x60U, 0U);
  mem.Write<std::uint32_t>(query_mem + 0x80U, 0U);
  mem.Write<std::uint32_t>(query_mem + 0x84U, pm4_viz_query_done_bit | 1U);

  // Configure hooks that overwrite ONLY the dedicated override slots (+0x04 and +0x60).
  backend.SetVizQueryHook([&](const VizQueryInfo& info) {
    if (info.is_end && info.guest_addr == (query_phys + 0x04U)) {
      mem.Write<std::uint32_t>(query_mem + 0x04U, pm4_viz_query_done_bit | 0x77U);
    }
  });
  backend.SetZpdHook([&](std::uint32_t /*event_type*/, std::uint32_t guest_addr) {
    if (guest_addr == (query_phys + 0x60U)) {
      mem.Write<std::uint32_t>(query_mem + 0x60U, pm4_viz_query_done_bit | 0x200U);
    }
  });

  RbModeControl draw_mode{};
  draw_mode.set_edram_mode(EdramMode::kColorDepth);
  RbModeControl copy_mode{};
  copy_mode.set_edram_mode(EdramMode::kCopy);
  VgtDrawInitiator draw_init{};
  draw_init.set_prim_type(PrimitiveType::kTriangleList);
  draw_init.set_source_select(IndexSource::kAutoIndex);

  std::vector<std::uint32_t> cmds;
  auto push = [&](std::initializer_list<std::uint32_t> words) {
    cmds.insert(cmds.end(), words.begin(), words.end());
  };

  // 1. PM4_VIZ_QUERY begin + end on default slot (+0x00) -> fallback writes 0x80000001 BE!
  push({Pm4MakeType3Header(Pm4Opcode::kVizQuery, 2U), Pm4MakeVizQueryWord(5U, false),
        query_phys + 0x00U});
  push({Pm4MakeType3Header(Pm4Opcode::kVizQuery, 2U), Pm4MakeVizQueryWord(5U, true),
        query_phys + 0x00U});

  // 2. PM4_VIZ_QUERY end on backend-handled slot (+0x04) -> backend's 0x80000077 preserved!
  push({Pm4MakeType3Header(Pm4Opcode::kVizQuery, 2U), Pm4MakeVizQueryWord(6U, true),
        query_phys + 0x04U});

  // 3. PM4_EVENT_WRITE_ZPD 1-word form targeting RB_SAMPLE_COUNT_ADDR (+0x20, 8-dword sentinel
  //    block) -> updates VGT_EVENT_INITIATOR, writes 0x80000001 at +0x20, replaces 0xFFFFFEED
  //    sentinels so guest occlusion polls never deadlock!
  push({Pm4MakeType0Header(RegIndex(Register::kRbSampleCountAddr), 1U), query_phys + 0x20U});
  push({Pm4MakeType3Header(Pm4Opcode::kEventWriteZpd, 1U), 0x15U});

  // 4. PM4_EVENT_WRITE_ZPD 2-word explicit address on backend-handled slot (+0x60).
  push({Pm4MakeType3Header(Pm4Opcode::kEventWriteZpd, 2U), 0x16U,
        (query_phys + 0x60U) | static_cast<std::uint32_t>(Endian::k8in32)});

  // 5. PM4_SET_PREDICATION (DRAW_VISIBLE): occluded slot (+0x80 == 0) skips PREDICATED scene draws
  //    (Type-3 header bit 0 == 1) while unpredicated draws (predicate == 0) and eDRAM resolves
  //    (kCopy) still run; CONTINUE with visible slot (+0x84) unskips; DRAW_NOT_VISIBLE with
  //    visible slot (+0x84) skips predicated draws; kClear restores normal drawing.
  push({Pm4MakeType0Header(RegIndex(Register::kRbModeControl), 1U), draw_mode.raw});
  push({Pm4MakeType3Header(Pm4Opcode::kSetPredication, 2U), query_phys + 0x80U,
        Pm4MakePredicationControl(Pm4PredicationOp::kZPass, /*draw_visible=*/true, false)});
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 2U, /*predicate=*/true), draw_init.raw,
        3U});  // predicated -> skipped!
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 2U, /*predicate=*/false), draw_init.raw,
        9U});  // unpredicated -> runs!
  push({Pm4MakeType0Header(RegIndex(Register::kRbModeControl), 1U), copy_mode.raw});
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 2U), draw_init.raw, 3U});  // resolve runs!
  push({Pm4MakeType0Header(RegIndex(Register::kRbModeControl), 1U), draw_mode.raw});
  // CONTINUE with visible result (+0x84) -> visible, predicated draw executes!
  push({Pm4MakeType3Header(Pm4Opcode::kSetPredication, 2U), query_phys + 0x84U,
        Pm4MakePredicationControl(Pm4PredicationOp::kZPass, /*draw_visible=*/true, true)});
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 2U, /*predicate=*/true), draw_init.raw,
        12U});  // executes!
  // DRAW_NOT_VISIBLE against visible result (+0x84) -> predicated draw skipped!
  push({Pm4MakeType3Header(Pm4Opcode::kSetPredication, 2U), query_phys + 0x84U,
        Pm4MakePredicationControl(Pm4PredicationOp::kZPass, /*draw_visible=*/false, false)});
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 2U, /*predicate=*/true), draw_init.raw,
        15U});  // skipped!
  // Clear predication -> predicated draw executes!
  push({Pm4MakeType3Header(Pm4Opcode::kSetPredication, 2U), 0U,
        Pm4MakePredicationControl(Pm4PredicationOp::kClear, false, false)});
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 2U, /*predicate=*/true), draw_init.raw,
        18U});  // executes!

  WriteBufferWords(mem, ib_addr, cmds);
  REQUIRE(cp.ExecuteIndirectBuffer(ib_addr, static_cast<std::uint32_t>(cmds.size())));

  // Verify VIZ_QUERY writebacks & callbacks.
  CHECK(mem.Read<std::uint32_t>(query_mem + 0x00U) == (pm4_viz_query_done_bit | 1U));
  CHECK(mem.Read<std::uint32_t>(query_mem + 0x04U) == (pm4_viz_query_done_bit | 0x77U));
  const auto viz_calls = backend.VizQueries();
  REQUIRE(viz_calls.size() == 3U);
  CHECK(viz_calls[0].query_id == 5U);
  CHECK_FALSE(viz_calls[0].is_end);
  CHECK(viz_calls[1].query_id == 5U);
  CHECK(viz_calls[1].is_end);
  CHECK(viz_calls[2].query_id == 6U);
  CHECK(viz_calls[2].is_end);

  // Verify EVENT_WRITE_ZPD writebacks (authentic 8-dword little-endian Xenos sample block:
  // dword 0 == 0, dword 4 ZPass_A at +16 B == 1 LE, all BE 0xFFFFFEED sentinels cleared).
  CHECK(cp.register_file().vgt_event_initiator() == 0x16U);
  CHECK(mem.Read<std::uint32_t>(query_mem + 0x20U) == 0U);
  CHECK(std::byteswap(mem.Read<std::uint32_t>(query_mem + 0x20U + 16U)) == 1U);
  CHECK(std::byteswap(mem.Read<std::uint32_t>(query_mem + 0x20U + 20U)) == 0U);
  CHECK(mem.Read<std::uint32_t>(query_mem + 0x20U + 4U) == 0U);
  CHECK(mem.Read<std::uint32_t>(query_mem + 0x60U) == (pm4_viz_query_done_bit | 0x200U));
  const auto zpd_calls = backend.ZpdEvents();
  REQUIRE(zpd_calls.size() == 2U);
  CHECK(zpd_calls[0].event_type == 0x15U);
  CHECK(zpd_calls[0].guest_addr == query_phys + 0x20U);
  CHECK(zpd_calls[1].event_type == 0x16U);
  CHECK(zpd_calls[1].guest_addr == query_phys + 0x60U);

  // Verify SET_PREDICATION draws, resolves, and telemetry stats.
  const auto draws = backend.Draws();
  REQUIRE(draws.size() == 3U);
  CHECK(draws[0].index_count == 9U);
  CHECK(draws[1].index_count == 12U);
  CHECK(draws[2].index_count == 18U);
  CHECK(backend.Resolves().size() == 1U);
  CHECK_FALSE(cp.predication_active());
  CHECK_FALSE(cp.predication_skip());

  const CommandProcessorStats stats = cp.Stats();
  CHECK(stats.viz_queries_executed == 3U);
  CHECK(stats.zpd_events_written == 2U);
  CHECK(stats.draws_dispatched == 3U);
  CHECK(stats.resolves_dispatched == 1U);
  CHECK(stats.bin_predicated_draws_skipped == 2U);
}

TEST_CASE("Track 4 hardening: CRIT-08 PM4 flush/timeout/DMA safety & HIGH-01 RegisterFile atomics",
          "[gpu][pm4][hardening]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  RecordingCommandBackend backend;
  CommandProcessor cp(&mem, &backend);

  constexpr std::uint32_t k_ib_phys = 0x00440000U;
  constexpr std::uint32_t k_ib_addr = 0xA0000000U | k_ib_phys;
  constexpr std::uint32_t k_sync_phys = 0x00450000U;
  constexpr std::uint32_t k_sync_addr = 0xA0000000U | k_sync_phys;

  SECTION("CRIT-08: PM4_WAIT_REG_MEM flushes pending GPU work and honors bounded timeout") {
    mem.Write<std::uint32_t>(k_sync_addr + 0x00U, 0U);
    backend.SetFlushHook([&]() {
      // Simulate GPU completing a pending fence write when OnFlushPendingWork() runs.
      mem.Write<std::uint32_t>(k_sync_addr + 0x00U, 0x13579BDFU);
    });

    const std::vector<std::uint32_t> wait_ok{
        Pm4MakeType3Header(Pm4Opcode::kWaitRegMem, 5U),
        (1U << 4U) | static_cast<std::uint32_t>(Pm4WaitCompareFunc::kEqual),
        k_sync_phys | static_cast<std::uint32_t>(Endian::k8in32),
        0x13579BDFU,
        0xFFFFFFFFU,
        0x04U,
    };
    WriteBufferWords(mem, k_ib_addr, wait_ok);
    const std::uint32_t flushes_before = backend.FlushCount();
    REQUIRE(cp.ExecuteIndirectBuffer(k_ib_addr, static_cast<std::uint32_t>(wait_ok.size())));
    CHECK(backend.FlushCount() > flushes_before);

    // Unsatisfiable WAIT_REG_MEM must exit cleanly after bounded watchdog timeout (never hang).
    backend.SetFlushHook(nullptr);
    mem.Write<std::uint32_t>(k_sync_addr + 0x04U, 0U);
    cp.SetWaitRegMemTimeoutMs(25U);
    const std::vector<std::uint32_t> wait_timeout{
        Pm4MakeType3Header(Pm4Opcode::kWaitRegMem, 5U),
        (1U << 4U) | static_cast<std::uint32_t>(Pm4WaitCompareFunc::kEqual),
        (k_sync_phys + 0x04U) | static_cast<std::uint32_t>(Endian::k8in32),
        0xDEADCAFEU,
        0xFFFFFFFFU,
        0x04U,
    };
    WriteBufferWords(mem, k_ib_addr, wait_timeout);
    const auto t0 = std::chrono::steady_clock::now();
    REQUIRE(cp.ExecuteIndirectBuffer(k_ib_addr, static_cast<std::uint32_t>(wait_timeout.size())));
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();
    CHECK(elapsed_ms >= 20);
    CHECK(elapsed_ms < 2000);
    cp.SetWaitRegMemTimeoutMs(5000U);
  }

  SECTION("CRIT-08: PM4_SET_PREDICATION and PM4_COND_EXEC flush GPU work before reading RAM") {
    mem.Write<std::uint32_t>(k_sync_addr + 0x10U, 0U);
    mem.Write<std::uint32_t>(k_sync_addr + 0x14U, 0U);
    backend.SetFlushHook([&]() {
      // GPU query/predicate values become visible only after OnFlushPendingWork().
      mem.Write<std::uint32_t>(k_sync_addr + 0x10U, pm4_viz_query_done_bit | 7U);
      mem.Write<std::uint32_t>(k_sync_addr + 0x14U, 1U);
    });

    RbModeControl draw_mode{};
    draw_mode.set_edram_mode(EdramMode::kColorDepth);
    VgtDrawInitiator auto_init{};
    auto_init.set_prim_type(PrimitiveType::kTriangleList);
    auto_init.set_source_select(IndexSource::kAutoIndex);

    const std::vector<std::uint32_t> cmds{
        Pm4MakeType0Header(RegIndex(Register::kRbModeControl), 1U),
        draw_mode.raw,
        // SET_PREDICATION reads +0x10 after flushing -> visible (count=7) -> draw executes!
        Pm4MakeType3Header(Pm4Opcode::kSetPredication, 2U),
        k_sync_phys + 0x10U,
        Pm4MakePredicationControl(Pm4PredicationOp::kZPass, /*draw_visible=*/true, false),
        Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 2U, /*predicate=*/true),
        auto_init.raw,
        6U,
        Pm4MakeType3Header(Pm4Opcode::kSetPredication, 2U),
        0U,
        Pm4MakePredicationControl(Pm4PredicationOp::kClear, false, false),
        // COND_EXEC reads +0x14 after flushing -> non-zero -> does NOT skip next packet!
        Pm4MakeType3Header(Pm4Opcode::kCondExec, 4U),
        (k_sync_phys + 0x14U) | static_cast<std::uint32_t>(Endian::k8in32),
        0U,
        0U,
        3U,
        Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 2U),
        auto_init.raw,
        9U,
    };
    WriteBufferWords(mem, k_ib_addr, cmds);
    const std::uint32_t flushes_before = backend.FlushCount();
    REQUIRE(cp.ExecuteIndirectBuffer(k_ib_addr, static_cast<std::uint32_t>(cmds.size())));
    CHECK(backend.FlushCount() >= flushes_before + 2U);
    const auto draws = backend.Draws();
    REQUIRE(draws.size() == 2U);
    CHECK(draws[0].index_count == 6U);
    CHECK(draws[1].index_count == 9U);
  }

  SECTION("CRIT-08: PM4_DRAW_INDX rejects invalid DMA index address instead of aliasing phys 0") {
    RbModeControl draw_mode{};
    draw_mode.set_edram_mode(EdramMode::kColorDepth);
    VgtDrawInitiator dma_init{};
    dma_init.set_prim_type(PrimitiveType::kTriangleList);
    dma_init.set_source_select(IndexSource::kDma);
    dma_init.set_index_size(IndexFormat::kInt16);

    const std::vector<std::uint32_t> bad_dma{
        Pm4MakeType0Header(RegIndex(Register::kRbModeControl), 1U),
        draw_mode.raw,
        Pm4MakeType3Header(Pm4Opcode::kDrawIndx, 5U),
        0U,
        dma_init.raw,
        6U,
        0x50000000U,  // Invalid non-physical DMA index address
        3U,
    };
    WriteBufferWords(mem, k_ib_addr, bad_dma);
    REQUIRE(cp.ExecuteIndirectBuffer(k_ib_addr, static_cast<std::uint32_t>(bad_dma.size())));
    CHECK(backend.Draws().empty());
  }

  SECTION("HIGH-01: RegisterFile concurrent atomic writes/snapshots and rptr writeback ordering") {
    RegisterFile& rf = cp.register_file();
    rf.Reset();
    std::atomic<bool> done{false};
    std::uint32_t observed_dirty = 0U;

    std::thread writer([&]() {
      for (std::uint32_t i = 0U; i < 500U; ++i) {
        rf.Write(alu_const_base, i);
        rf.Write(Register::kRbColorInfo, i);
        rf.Write(Register::kSqProgramCntl, i);
      }
      done.store(true, std::memory_order_release);
    });

    std::uint32_t snapshot_checks = 0U;
    while (!done.load(std::memory_order_acquire)) {
      observed_dirty |= static_cast<std::uint32_t>(rf.ConsumeDirtyFlags());
      const auto alu_snap = rf.AluConstantsRaw();
      CHECK(alu_snap.size() == 2048U);
      ++snapshot_checks;
    }
    writer.join();
    observed_dirty |= static_cast<std::uint32_t>(rf.ConsumeDirtyFlags());
    CHECK(snapshot_checks > 0U);
    CHECK((observed_dirty & static_cast<std::uint32_t>(RegisterDirtyFlag::kAluConstants)) != 0U);
    CHECK((observed_dirty & static_cast<std::uint32_t>(RegisterDirtyFlag::kRenderTargets)) != 0U);
    CHECK((observed_dirty & static_cast<std::uint32_t>(RegisterDirtyFlag::kShaderConfig)) != 0U);
    CHECK(rf.AluConstantsRaw()[0] == 499U);

    // Ring buffer rptr writeback must be committed to guest RAM before read_pointer() advances.
    constexpr std::uint32_t k_rb_phys = 0x00460000U;
    constexpr std::uint32_t k_wb_phys = 0x00462000U;
    REQUIRE(cp.InitializeRingBuffer(0xA0000000U | k_rb_phys, 4U));
    cp.EnableReadPointerWriteBack(0xA0000000U | k_wb_phys, 0U);
    const std::vector<std::uint32_t> nops{Pm4MakeType2Nop(), Pm4MakeType2Nop()};
    const std::uint32_t wptr = WriteRingWords(mem, 0xA0000000U | k_rb_phys, 32U, 0U, nops);
    cp.UpdateWritePointer(wptr);
    CHECK(cp.ProcessRingBufferOnce() == 2U);
    CHECK(cp.read_pointer() == wptr);
    CHECK(mem.Read<std::uint32_t>(0xA0000000U | k_wb_phys) == wptr);
  }
}

TEST_CASE("Sprint #2 D3D9 register fixes, defaults, and retail PM4 packet semantics",
          "[gpu][common][pm4][sprint2]") {
  SECTION("D3D9-GAP-03 & GAP-05/06: PA_SU_VTX_CNTL (0x2302) vs PA_SC_VIZ_QUERY (0x2293) & Reset") {
    STATIC_CHECK(RegIndex(Register::kPaScVizQuery) == 0x2293U);
    STATIC_CHECK(RegIndex(Register::kPaScLineCntl) == 0x2300U);
    STATIC_CHECK(RegIndex(Register::kPaScAaConfig) == 0x2301U);
    STATIC_CHECK(RegIndex(Register::kPaSuVtxCntl) == 0x2302U);
    CHECK(RegisterName(RegIndex(Register::kPaScVizQuery)) == "PA_SC_VIZ_QUERY");
    CHECK(RegisterName(RegIndex(Register::kPaSuVtxCntl)) == "PA_SU_VTX_CNTL");
    CHECK(RegisterName(RegIndex(Register::kPaScLineCntl)) == "PA_SC_LINE_CNTL");
    CHECK(ClassifyRegisterDirtyFlag(RegIndex(Register::kPaSuVtxCntl)) ==
          RegisterDirtyFlag::kRasterizer);

    RegisterFile regs;
    // Reset() D3D9 power-on defaults.
    CHECK(regs.Read(Register::kRbColorMask) == reset_rb_color_mask);
    for (std::uint32_t rt = 0U; rt < 4U; ++rt) {
      CHECK(regs.rb_color_mask().write_mask(rt) == 0xFU);
    }
    CHECK(regs.Read(Register::kPaClVteCntl) == reset_pa_cl_vte_cntl);
    CHECK(regs.pa_cl_vte_cntl().vport_x_scale_ena());
    CHECK(regs.pa_cl_vte_cntl().vport_x_offset_ena());
    CHECK(regs.pa_cl_vte_cntl().vport_y_scale_ena());
    CHECK(regs.pa_cl_vte_cntl().vport_y_offset_ena());
    CHECK(regs.pa_cl_vte_cntl().vport_z_scale_ena());
    CHECK(regs.pa_cl_vte_cntl().vport_z_offset_ena());
    CHECK_FALSE(regs.pa_cl_vte_cntl().vtx_xy_fmt());
    CHECK_FALSE(regs.pa_cl_vte_cntl().vtx_z_fmt());
    CHECK(regs.pa_cl_vte_cntl().vtx_w0_fmt());
    CHECK(regs.Read(Register::kPaClClipCntl) == reset_pa_cl_clip_cntl);
    CHECK(regs.pa_cl_clip_cntl().dx_clip_space_def());
    CHECK(regs.pa_cl_clip_cntl().depth_clip_enable());

    // Explicit RB_COLOR_MASK == 0x0 must be preserved (Z-prepass / stencil-only pass).
    regs.Write(Register::kRbColorMask, 0U);
    CHECK(regs.rb_color_mask().write_mask(0U) == 0U);

    // Non-collision between PA_SU_VTX_CNTL and PA_SC_VIZ_QUERY.
    PaScVizQuery viz{};
    viz.set_viz_query_ena(true);
    viz.set_viz_query_id(19U);
    viz.set_kill_pix_post_hi_z(true);
    PaSuVtxCntl vtx_cntl{};
    vtx_cntl.set_pix_center(true);
    vtx_cntl.set_round_mode(2U);
    vtx_cntl.set_quant_mode(5U);
    regs.Write(Register::kPaScVizQuery, viz.raw);
    regs.Write(Register::kPaSuVtxCntl, vtx_cntl.raw);
    CHECK(regs.pa_sc_viz_query().viz_query_ena());
    CHECK(regs.pa_sc_viz_query().viz_query_id() == 19U);
    CHECK(regs.pa_sc_viz_query().kill_pix_post_hi_z());
    CHECK(regs.pa_su_vtx_cntl().pix_center());
    CHECK_FALSE(regs.pa_su_vtx_cntl().is_d3d_pixel_center());
    CHECK(regs.pa_su_vtx_cntl().round_mode() == 2U);
    CHECK(regs.pa_su_vtx_cntl().quant_mode() == 5U);

    // Point size & clip control helpers.
    PaSuPointSize pts{};
    pts.set_width(8U * 16U);   // half-extent 8.0 px -> diameter 16.0 px
    pts.set_height(4U * 16U);  // half-extent 4.0 px -> diameter 8.0 px
    regs.Write(Register::kPaSuPointSize, pts.raw);
    CHECK(regs.pa_su_point_size().width_px() == Catch::Approx(16.0F));
    CHECK(regs.pa_su_point_size().height_px() == Catch::Approx(8.0F));

    PaSuPointMinMax pmm{};
    pmm.set_min_size(8U);         // 0.5 half-extent -> 1.0 px min diameter
    pmm.set_max_size(32U * 16U);  // 32.0 half-extent -> 64.0 px max diameter
    regs.Write(Register::kPaSuPointMinMax, pmm.raw);
    CHECK(regs.pa_su_point_minmax().min_size_px() == Catch::Approx(1.0F));
    CHECK(regs.pa_su_point_minmax().max_size_px() == Catch::Approx(64.0F));

    PaClClipCntl clip{};
    clip.set_clip_disable(true);
    clip.set_boundary_edge_flag_ena(true);
    clip.set_dis_clip_err_detect(true);
    regs.Write(Register::kPaClClipCntl, clip.raw);
    CHECK_FALSE(regs.pa_cl_clip_cntl().depth_clip_enable());
    CHECK(regs.pa_cl_clip_cntl().boundary_edge_flag_ena());
    CHECK(regs.pa_cl_clip_cntl().dis_clip_err_detect());
  }

  SECTION("D3D9-GAP-01: PM4_XE_SWAP 10-dword SQ_TEX fetch payload + NullGraphicsSystem") {
    xello::memory::Memory mem;
    REQUIRE(mem.Initialize());

    constexpr std::uint32_t k_rb_phys = 0x00480000U;
    constexpr std::uint32_t k_rb_addr = 0xA0000000U | k_rb_phys;
    RecordingCommandBackend backend;
    CommandProcessor cp(&mem, &backend);
    REQUIRE(cp.InitializeRingBuffer(k_rb_addr, 6U));  // 128 dwords

    const std::array<std::uint32_t, pm4_xe_swap_fetch_words> fetch_words{
        0x80280002U,  // tiled=1, pitch=10 tiles (1280px), type=2
        0x01E00086U,  // base=0x01E00000, endian=k8in32, format=k_8_8_8_8 (0x06)
        (719U << 13U) | 1279U, 0x00000688U, 0x00000000U,
        0x00000200U,  // 2D
    };
    const auto swap_pkt = Pm4MakeXeSwapPacket(0xA1E00000U, 1280U, 720U, fetch_words);
    CHECK(swap_pkt.size() == pm4_xe_swap_packet_dwords);
    CHECK(Pm4GetType3Opcode(swap_pkt[0]) == Pm4Opcode::kXeSwap);
    CHECK(Pm4GetType3Count(swap_pkt[0]) == pm4_xe_swap_payload_dwords);
    CHECK(swap_pkt[1] == pm4_xe_swap_magic);
    CHECK(swap_pkt[15] == pm4_type2_nop_word);

    const std::vector<std::uint32_t> stream(swap_pkt.begin(), swap_pkt.end());
    const std::uint32_t wptr = WriteRingWords(mem, k_rb_addr, 128U, 0U, stream);
    cp.UpdateWritePointer(wptr);
    CHECK(cp.ProcessRingBufferOnce() == 6U);  // 1 PM4_XE_SWAP + 5 PM4_NOP

    const auto surfaces = backend.SwapSurfaces();
    REQUIRE(surfaces.size() == 1U);
    CHECK(surfaces[0].frontbuffer_ptr == 0xA1E00000U);
    CHECK(surfaces[0].width == 1280U);
    CHECK(surfaces[0].height == 720U);
    CHECK(surfaces[0].has_fetch);
    CHECK(surfaces[0].fetch_words == fetch_words);

    // NullGraphicsSystem::SwapSurface preserves full SwapSurfaceInfo and legacy LastSwapInfo.
    NullGraphicsSystem null_gs(NullGraphicsConfig{.enable_vblank_thread = false});
    REQUIRE(null_gs.Initialize(&mem));
    const SwapEventInfo ev = null_gs.SwapSurface(surfaces[0]);
    CHECK(ev.frontbuffer_ptr == 0xA1E00000U);
    CHECK(ev.frontbuffer_width == 1280U);
    CHECK(ev.frontbuffer_height == 720U);
    CHECK(ev.swap_count == 1U);
    CHECK(null_gs.LastSwapSurfaceInfo() == surfaces[0]);
    null_gs.Shutdown();
  }

  SECTION("Retail PM4 fixes: kInterrupt=0x54, EVENT_WRITE_SHD counter, compact DRAW_INDX/2") {
    STATIC_CHECK(static_cast<std::uint8_t>(Pm4Opcode::kInterrupt) == 0x54U);
    STATIC_CHECK(static_cast<std::uint8_t>(Pm4Opcode::kEventWriteCfl) == 0x59U);
    STATIC_CHECK(static_cast<std::uint8_t>(Pm4Opcode::kDrawIndxBin) == 0x34U);
    STATIC_CHECK(static_cast<std::uint8_t>(Pm4Opcode::kDrawIndx2Bin) == 0x35U);

    xello::memory::Memory mem;
    REQUIRE(mem.Initialize());

    constexpr std::uint32_t k_ib_phys = 0x00490000U;
    constexpr std::uint32_t k_ib_addr = 0xA0000000U | k_ib_phys;
    constexpr std::uint32_t k_shd_phys = 0x00492000U;
    constexpr std::uint32_t k_shd_addr = 0xA0000000U | k_shd_phys;
    mem.Write<std::uint32_t>(k_shd_addr, 0xDEADBEEFU);

    RecordingCommandBackend backend;
    CommandProcessor cp(&mem, &backend);

    RbModeControl draw_mode{};
    draw_mode.set_edram_mode(EdramMode::kColorDepth);

    // Compact authentic Xenos 1-dword PM4_DRAW_INDX_2 (kAutoIndex, num_indices=3).
    VgtDrawInitiator auto_1w{};
    auto_1w.set_prim_type(PrimitiveType::kRectangleList);
    auto_1w.set_source_select(IndexSource::kAutoIndex);
    auto_1w.set_num_indices(3U);

    // Authentic Xenos PM4_DRAW_INDX_2 inline immediate (num_indices=3, payload[1..3]=indices).
    VgtDrawInitiator imm_compact{};
    imm_compact.set_prim_type(PrimitiveType::kTriangleList);
    imm_compact.set_source_select(IndexSource::kImmediate);
    imm_compact.set_index_size(IndexFormat::kInt32);
    imm_compact.set_num_indices(3U);

    // Authentic Xenos 2-dword PM4_DRAW_INDX (kAutoIndex) & 4-dword PM4_DRAW_INDX (kDma).
    VgtDrawInitiator auto_2w{};
    auto_2w.set_prim_type(PrimitiveType::kQuadList);
    auto_2w.set_source_select(IndexSource::kAutoIndex);
    auto_2w.set_num_indices(8U);

    VgtDrawInitiator dma_4w{};
    dma_4w.set_prim_type(PrimitiveType::kTriangleList);
    dma_4w.set_source_select(IndexSource::kDma);
    dma_4w.set_index_size(IndexFormat::kInt16);
    dma_4w.set_num_indices(12U);

    const std::vector<std::uint32_t> cmds{
        Pm4MakeType0Header(RegIndex(Register::kRbModeControl), 1U),
        draw_mode.raw,
        Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 1U),
        auto_1w.raw,
        Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 4U),
        imm_compact.raw,
        10U,
        11U,
        12U,
        Pm4MakeType3Header(Pm4Opcode::kDrawIndx, 2U),
        0U,
        auto_2w.raw,
        Pm4MakeType3Header(Pm4Opcode::kDrawIndx, 4U),
        0U,
        dma_4w.raw,
        0xA0300000U,
        (static_cast<std::uint32_t>(Endian::k8in16) << 30U) | 6U,
        Pm4MakeType3Header(Pm4Opcode::kEventWriteCfl, 1U),
        0x04U,
        Pm4MakeType3Header(Pm4Opcode::kInterrupt, 1U),
        0x00000002U,
        // Retail PM4_EVENT_WRITE_SHD with bit 31 set: writes counter (1, then 2), NOT 0xDEADBEEF!
        Pm4MakeType3Header(Pm4Opcode::kEventWriteShd, 3U),
        0x80000003U,
        k_shd_phys,
        0xDEADBEEFU,
        Pm4MakeType3Header(Pm4Opcode::kEventWriteShd, 3U),
        0x80000003U,
        k_shd_phys + 4U,
        0xDEADBEEFU,
    };

    WriteBufferWords(mem, k_ib_addr, cmds);
    REQUIRE(cp.ExecuteIndirectBuffer(k_ib_addr, static_cast<std::uint32_t>(cmds.size())));

    const auto draws = backend.Draws();
    REQUIRE(draws.size() == 4U);
    CHECK(draws[0].primitive_type == PrimitiveType::kRectangleList);
    CHECK(draws[0].index_count == 3U);
    CHECK(draws[1].primitive_type == PrimitiveType::kTriangleList);
    CHECK(draws[1].index_count == 3U);
    CHECK(draws[1].inline_indices == std::vector<std::uint32_t>{10U, 11U, 12U});
    CHECK(draws[2].primitive_type == PrimitiveType::kQuadList);
    CHECK(draws[2].index_count == 8U);
    CHECK(draws[3].primitive_type == PrimitiveType::kTriangleList);
    CHECK(draws[3].index_count == 12U);
    CHECK(draws[3].index_buffer_phys_addr == 0x00300000U);
    CHECK(draws[3].index_buffer_size_words == 6U);
    CHECK(draws[3].index_endian == Endian::k8in16);

    REQUIRE(backend.Interrupts().size() == 1U);
    CHECK(backend.Interrupts()[0] == 0x00000002U);
    CHECK(mem.Read<std::uint32_t>(k_shd_addr) == 1U);
    CHECK(mem.Read<std::uint32_t>(k_shd_addr + 4U) == 2U);
    CHECK(cp.Stats().unknown_packets == 0U);
  }

  SECTION("Retail PM4 SCRATCH_REG0..7 writeback unblocks d3d9.lib PM4_WAIT_REG_MEM before VdSwap") {
    STATIC_CHECK(RegIndex(Register::kScratchUmsk) == 0x01DCU);
    STATIC_CHECK(RegIndex(Register::kScratchAddr) == 0x01DDU);
    CHECK(RegisterName(RegIndex(Register::kScratchUmsk)) == "SCRATCH_UMSK");
    CHECK(RegisterName(RegIndex(Register::kScratchAddr)) == "SCRATCH_ADDR");

    xello::memory::Memory mem;
    REQUIRE(mem.Initialize());

    constexpr std::uint32_t k_ib_phys = 0x004A0000U;
    constexpr std::uint32_t k_ib_addr = 0xA0000000U | k_ib_phys;
    constexpr std::uint32_t k_scratch_phys = 0x00019000U;
    constexpr std::uint32_t k_scratch_addr = 0xA0000000U | k_scratch_phys;
    for (std::uint32_t i = 0U; i < 8U; ++i) {
      mem.Write<std::uint32_t>(k_scratch_addr + (i * 4U), 0U);
    }

    RecordingCommandBackend backend;
    CommandProcessor cp(&mem, &backend);
    cp.SetWaitRegMemTimeoutMs(250U);

    // Exact live retail d3d9.lib sequence: SCRATCH_UMSK=0x00020037 (mask bits 0,1,2,4,5; k8in32),
    // SCRATCH_ADDR=0x00019000, SCRATCH_REG1=1 -> WAIT_REG_MEM(0x00019006 == 1),
    // SCRATCH_REG0=4 -> WAIT_REG_MEM(0x00019002 == 4), masked-off SCRATCH_REG3 ignored,
    // PM4_REG_RMW on SCRATCH_REG2 also writes back!
    const std::vector<std::uint32_t> cmds{
        Pm4MakeType0Header(RegIndex(Register::kScratchUmsk), 2U),
        0x00020037U,
        k_scratch_phys,
        Pm4MakeType0Header(RegIndex(Register::kScratchReg1), 1U),
        1U,
        Pm4MakeType3Header(Pm4Opcode::kWaitRegMem, 5U),
        (1U << 4U) | static_cast<std::uint32_t>(Pm4WaitCompareFunc::kEqual),
        (k_scratch_phys + 4U) | static_cast<std::uint32_t>(Endian::k8in32),
        1U,
        0xFFFFFFFFU,
        0x10U,
        Pm4MakeType0Header(RegIndex(Register::kScratchReg0), 1U),
        4U,
        Pm4MakeType3Header(Pm4Opcode::kWaitRegMem, 5U),
        (1U << 4U) | static_cast<std::uint32_t>(Pm4WaitCompareFunc::kEqual),
        k_scratch_phys | static_cast<std::uint32_t>(Endian::k8in32),
        4U,
        0xFFFFFFFFU,
        0x10U,
        // Bit 3 is NOT set in 0x37 -> register updates, guest memory stays 0.
        Pm4MakeType0Header(RegIndex(Register::kScratchReg3), 1U),
        0xDEAD0003U,
        // Bit 2 IS set in 0x37 -> PM4_REG_RMW writes back to k_scratch_phys + 8.
        Pm4MakeType3Header(Pm4Opcode::kRegRmw, 3U),
        RegIndex(Register::kScratchReg2),
        0U,
        0xCAFE0002U,
    };

    WriteBufferWords(mem, k_ib_addr, cmds);
    const auto start = std::chrono::steady_clock::now();
    REQUIRE(cp.ExecuteIndirectBuffer(k_ib_addr, static_cast<std::uint32_t>(cmds.size())));
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - start)
                                .count();
    // Must complete immediately without hitting the 250ms WAIT_REG_MEM watchdog!
    CHECK(elapsed_ms < 200);
    CHECK(mem.Read<std::uint32_t>(k_scratch_addr + 0U) == 4U);
    CHECK(mem.Read<std::uint32_t>(k_scratch_addr + 4U) == 1U);
    CHECK(mem.Read<std::uint32_t>(k_scratch_addr + 8U) == 0xCAFE0002U);
    CHECK(mem.Read<std::uint32_t>(k_scratch_addr + 12U) == 0U);
    CHECK(cp.register_file().Read(Register::kScratchReg3) == 0xDEAD0003U);

    // Also verify guest Xenos MMIO write (via WriteRegister / register_file().Write) clears
    // SCRATCH_REG0/1 and immediately wakes PM4_WAIT_REG_MEM waiting for == 0 (d3d9.lib post-IRQ!).
    const std::vector<std::uint32_t> wait_clear_cmds{
        Pm4MakeType3Header(Pm4Opcode::kWaitRegMem, 5U),
        (1U << 4U) | static_cast<std::uint32_t>(Pm4WaitCompareFunc::kEqual),
        k_scratch_phys | static_cast<std::uint32_t>(Endian::k8in32),
        0U,
        0xFFFFFFFFU,
        0x10U,
        Pm4MakeType3Header(Pm4Opcode::kWaitRegMem, 5U),
        (1U << 4U) | static_cast<std::uint32_t>(Pm4WaitCompareFunc::kEqual),
        (k_scratch_phys + 4U) | static_cast<std::uint32_t>(Endian::k8in32),
        0U,
        0xFFFFFFFFU,
        0x10U,
    };
    WriteBufferWords(mem, k_ib_addr, wait_clear_cmds);
    std::thread mmio_clearer([&]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      cp.WriteRegister(RegIndex(Register::kScratchReg0), 0U);
      cp.register_file().Write(Register::kScratchReg1, 0U);
    });
    const auto wait_start = std::chrono::steady_clock::now();
    REQUIRE(
        cp.ExecuteIndirectBuffer(k_ib_addr, static_cast<std::uint32_t>(wait_clear_cmds.size())));
    mmio_clearer.join();
    const auto wait_elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::steady_clock::now() - wait_start)
                                     .count();
    CHECK(wait_elapsed_ms < 200);
    CHECK(mem.Read<std::uint32_t>(k_scratch_addr + 0U) == 0U);
    CHECK(mem.Read<std::uint32_t>(k_scratch_addr + 4U) == 0U);
  }
}

TEST_CASE("Audit HIGH fix: BUG-11 CP synchronization, endian unification & WAIT_REG flush",
          "[gpu][common][pm4]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  SECTION("ResolveConditionEndian unifies endian 0 -> k8in32 in COND_WRITE and WAIT_REG_MEM") {
    RecordingCommandBackend backend;
    CommandProcessor cp(&mem, &backend);

    constexpr std::uint32_t k_ib_addr = 0xA0500000U;
    constexpr std::uint32_t k_mem_addr = 0xA0510000U;
    constexpr std::uint32_t k_mem_phys = 0x00510000U;

    // Guest CPU writes big-endian 32-bit values (matching Endian::k8in32).
    mem.Write<std::uint32_t>(k_mem_addr + 0U, 0x12345678U);
    mem.Write<std::uint32_t>(k_mem_addr + 4U, 0U);

    // Raw low 2 bits == 0 (Endian::kNone) must resolve to Endian::k8in32 in BOTH
    // PM4_WAIT_REG_MEM and PM4_COND_WRITE (poll + write)!
    const std::vector<std::uint32_t> cmds{
        // 1. PM4_WAIT_REG_MEM polling k_mem_phys with raw endian bits == 0.
        Pm4MakeType3Header(Pm4Opcode::kWaitRegMem, 5U),
        (1U << 4U) | static_cast<std::uint32_t>(Pm4WaitCompareFunc::kEqual),
        k_mem_phys,  // low 2 bits == 0!
        0x12345678U,
        0xFFFFFFFFU,
        0x10U,
        // 2. PM4_COND_WRITE polling k_mem_phys (raw endian 0) and writing k_mem_phys + 4 (raw
        //    endian 0) with 0xCAFEBABE.
        Pm4MakeType3Header(Pm4Opcode::kCondWrite, 6U),
        (1U << 8U) | (1U << 4U) | static_cast<std::uint32_t>(Pm4WaitCompareFunc::kEqual),
        k_mem_phys,  // low 2 bits == 0!
        0x12345678U,
        0xFFFFFFFFU,
        k_mem_phys + 4U,  // low 2 bits == 0!
        0xCAFEBABEU,
    };
    WriteBufferWords(mem, k_ib_addr, cmds);
    cp.SetWaitRegMemTimeoutMs(100U);
    REQUIRE(cp.ExecuteIndirectBuffer(k_ib_addr, static_cast<std::uint32_t>(cmds.size())));
    CHECK(mem.Read<std::uint32_t>(k_mem_addr + 4U) == 0xCAFEBABEU);
    REQUIRE(backend.MemWrites().size() == 1U);
    CHECK(backend.MemWrites()[0].endian == Endian::k8in32);
  }

  SECTION("PM4_WAIT_REG_MEM in register mode flushes pending backend work without deadlock") {
    class RegFlushBackend final : public ICommandBackend {
     public:
      CommandProcessor* cp = nullptr;
      std::atomic<std::uint32_t> flush_calls{0U};
      void OnShaderLoad(ShaderType, std::uint32_t, std::span<const std::uint32_t>) override {}
      void OnDraw(const DrawCallInfo&) override {}
      void OnResolve(const ResolveInfo&) override {}
      void OnMemoryWrite(std::uint32_t, std::uint64_t, bool, Endian) override {}
      void OnEventWrite(std::uint32_t) override {}
      void OnSwap(std::uint32_t, std::uint32_t, std::uint32_t) override {}
      void OnFlushPendingWork() override {
        flush_calls.fetch_add(1U, std::memory_order_acq_rel);
        // Simulate GPU backend completing work and updating the waited register + reading CP state
        // (proving ring_mutex_ is NOT held during OnFlushPendingWork!).
        if (cp != nullptr) {
          (void)cp->bin_mask();
          cp->WriteRegister(RegIndex(Register::kScratchReg5), 0x00000099U);
        }
      }
    };

    RegFlushBackend backend;
    CommandProcessor cp(&mem, &backend);
    backend.cp = &cp;
    cp.SetWaitRegMemTimeoutMs(250U);

    constexpr std::uint32_t k_ib_addr = 0xA0520000U;
    cp.register_file().Write(Register::kScratchReg5, 0U);

    const std::vector<std::uint32_t> wait_reg_cmds{
        Pm4MakeType3Header(Pm4Opcode::kWaitRegMem, 5U),
        static_cast<std::uint32_t>(Pm4WaitCompareFunc::kEqual),  // poll_memory == 0 (WAIT_REG)
        RegIndex(Register::kScratchReg5),
        0x00000099U,
        0xFFFFFFFFU,
        0x10U,
    };
    WriteBufferWords(mem, k_ib_addr, wait_reg_cmds);
    REQUIRE(cp.ExecuteIndirectBuffer(k_ib_addr, static_cast<std::uint32_t>(wait_reg_cmds.size())));
    CHECK(backend.flush_calls.load(std::memory_order_acquire) == 1U);
    CHECK(cp.register_file().Read(Register::kScratchReg5) == 0x00000099U);
  }

  SECTION("Concurrent InitializeRingBuffer/Reset vs worker rptr & predication state stays clean") {
    RecordingCommandBackend backend;
    CommandProcessor cp(&mem, &backend);

    constexpr std::uint32_t k_rb_base = 0xA0530000U;
    constexpr std::uint32_t k_wb_addr = 0xA0540000U;
    constexpr std::uint32_t k_rb_log2 = 5U;  // 64 dwords
    constexpr std::uint32_t k_rb_dwords = 1U << (k_rb_log2 + 1U);

    REQUIRE(cp.InitializeRingBuffer(k_rb_base, k_rb_log2));
    cp.EnableReadPointerWriteBack(k_wb_addr, 0U);
    cp.StartWorkerThread();

    for (std::uint32_t round = 0U; round < 20U; ++round) {
      const std::vector<std::uint32_t> batch{
          Pm4MakeType3Header(Pm4Opcode::kSetBinMask, 2U),
          0x00000000U,
          0x00000001U,
          Pm4MakeType3Header(Pm4Opcode::kSetBinSelect, 2U),
          0x00000000U,
          0x00000001U,
          Pm4MakeType2Nop(),
          Pm4MakeType2Nop(),
      };
      const std::uint32_t wptr = WriteRingWords(mem, k_rb_base, k_rb_dwords, 0U, batch);
      cp.UpdateWritePointer(wptr);
      // Concurrently reinitialize ring buffer while worker is processing; the rb_generation_
      // guard under ring_mutex_ must prevent any stale rptr / register / writeback overwrite!
      REQUIRE(cp.InitializeRingBuffer(k_rb_base, k_rb_log2));
      CHECK(cp.read_pointer() == 0U);
      CHECK(cp.register_file().Read(Register::kCpRbRptr) == 0U);
      CHECK(mem.Read<std::uint32_t>(k_wb_addr) == 0U);
      // Wait for any in-flight packet from the previous generation to finish, then re-verify reset.
      REQUIRE(cp.WaitUntilIdle(1000U));
      REQUIRE(cp.InitializeRingBuffer(k_rb_base, k_rb_log2));
      CHECK(cp.bin_mask() == 0xFFFFFFFFFFFFFFFFULL);
      CHECK(cp.bin_select() == 0xFFFFFFFFFFFFFFFFULL);
      CHECK_FALSE(cp.predication_active());
      CHECK_FALSE(cp.predication_skip());
    }

    cp.StopWorkerThread();
    cp.Reset();
    CHECK(cp.bin_mask() == 0xFFFFFFFFFFFFFFFFULL);
    CHECK(cp.bin_select() == 0xFFFFFFFFFFFFFFFFULL);
    CHECK_FALSE(cp.predication_active());
  }
}

TEST_CASE("Sprint 3 Track 1: SQ_TEX_0..5 bitfields, PA_CL_UCP_0..5, SQ_INTERPOLATOR_CNTL & PM4",
          "[gpu][common][pm4][registers]") {
  SECTION("SQ_TEX_0..5 exact ATI Xenos R500 bitfields and retail RE5 fetch constants") {
    // Authentic retail Resident Evil 5 1280x720 tiled BGRA 8_8_8_8 fetch constant captured live.
    const TextureFetchConstant re5_fb{
        .words = {0x8A000002U, 0x01A31086U, 0x0059E4FFU, 0x00000C14U, 0x00000000U, 0x00000218U},
    };
    CHECK(re5_fb.type() == 2U);
    CHECK(re5_fb.tiled());
    CHECK(re5_fb.pitch_tiles() == 40U);  // 40 * 32 = 1280 px
    CHECK(re5_fb.format() == TextureFormat::k_8_8_8_8);
    CHECK(re5_fb.endian() == Endian::k8in32);
    CHECK(re5_fb.base_address() == 0x01A31000U);
    CHECK(re5_fb.width_2d() == 1280U);
    CHECK(re5_fb.height_2d() == 720U);
    CHECK(re5_fb.num_format() == 0U);
    // Swizzle lives at words[3][12:1]: (0x00000C14 >> 1) & 0xFFF = 0x060A (B,G,R,A -> R,G,B,A).
    CHECK(re5_fb.swizzle() == 0x060AU);
    CHECK((re5_fb.swizzle() & 7U) == 2U);
    CHECK(((re5_fb.swizzle() >> 3U) & 7U) == 1U);
    CHECK(((re5_fb.swizzle() >> 6U) & 7U) == 0U);
    CHECK(((re5_fb.swizzle() >> 9U) & 7U) == 3U);
    CHECK(re5_fb.dimension() == TextureDimension::k2D);
    CHECK(re5_fb.tri_clamp() == 3U);
    CHECK(re5_fb.aniso_bias() == 0U);

    // Full synthetic SQ_TEX_0..5 coverage across every bitfield.
    TextureFetchConstant tfc{};
    tfc.words[0] = 2U  // type [1:0]
                   | (static_cast<std::uint32_t>(TextureSign::kGamma) << 2U) |
                   (static_cast<std::uint32_t>(TextureSign::kGamma) << 4U) |
                   (static_cast<std::uint32_t>(TextureSign::kSigned) << 6U) |
                   (static_cast<std::uint32_t>(TextureSign::kUnsignedBiased) << 8U) |
                   (6U << 10U)     // clamp_x = kClampToBorder [12:10]
                   | (7U << 13U)   // clamp_y = kMirrorOnceBorder [15:13]
                   | (2U << 16U)   // clamp_z = kClampToEdge [18:16]
                   | (16U << 22U)  // pitch_tiles [30:22]
                   | (1U << 31U);  // tiled [31]
    tfc.words[1] = static_cast<std::uint32_t>(TextureFormat::k_DXT1)     // format [5:0]
                   | (static_cast<std::uint32_t>(Endian::k8in16) << 6U)  // endian [7:6]
                   | (2U << 8U)                                          // request_size [9:8]
                   | (1U << 10U)                                         // stacked [10]
                   | (1U << 11U)                                         // clamp_policy [11]
                   | 0x02468000U;  // base_address [31:12] << 12
    // Stacked 2D: width[12:0] = 255 (256), height[25:13] = 127 (128), depth[31:26] = 5 (6 slices).
    tfc.words[2] = 255U | (127U << 13U) | (5U << 26U);
    // words[3]: num_format=1, swizzle=0x688 at [12:1], exp_adjust=-12 (0x34 in 6-bit), filters.
    tfc.words[3] = 1U | PackTextureFetchSwizzle(0x688U) | (0x34U << 13U) | (1U << 19U) |
                   (2U << 21U) | (1U << 23U) | (4U << 25U);
    // words[4]: vol_mag=1, vol_min=1, mip_min=3 [5:2], mip_max=9 [9:6], walks, lod_bias=-48 (-1.5).
    const std::uint32_t neg_bias_10 = static_cast<std::uint32_t>(-48) & 0x3FFU;
    tfc.words[4] = 1U | (1U << 1U) | (3U << 2U) | (9U << 6U) | (1U << 10U) | (1U << 11U) |
                   (neg_bias_10 << 12U) | (0x1FU << 22U) | (0x0AU << 27U);
    // words[5]: border_color=2, force_bcw_max=1, tri_clamp=2, aniso_bias=5, dim=1, packed_mips=1.
    tfc.words[5] =
        2U | (1U << 2U) | (2U << 3U) | (5U << 5U) | (1U << 9U) | (1U << 11U) | 0x03579000U;

    CHECK(tfc.sign_x() == TextureSign::kGamma);
    CHECK(tfc.sign_y() == TextureSign::kGamma);
    CHECK(tfc.sign_z() == TextureSign::kSigned);
    CHECK(tfc.sign_w() == TextureSign::kUnsignedBiased);
    CHECK(tfc.has_gamma_sign());
    CHECK(tfc.has_signed_channel());
    CHECK(tfc.clamp_x() == 6U);
    CHECK(tfc.clamp_y() == 7U);
    CHECK(tfc.clamp_z() == 2U);
    CHECK(tfc.pitch_tiles() == 16U);
    CHECK(tfc.tiled());
    CHECK(tfc.format() == TextureFormat::k_DXT1);
    CHECK(tfc.endian() == Endian::k8in16);
    CHECK(tfc.request_size() == 2U);
    CHECK(tfc.stacked());
    CHECK(tfc.clamp_policy() == 1U);
    CHECK(tfc.base_address() == 0x02468000U);
    CHECK(tfc.width_stack() == 256U);
    CHECK(tfc.height_stack() == 128U);
    CHECK(tfc.depth_stack() == 6U);
    CHECK(tfc.num_format() == 1U);
    CHECK(tfc.swizzle() == 0x688U);
    CHECK(tfc.exp_adjust() == -12);
    CHECK(tfc.mag_filter() == 1U);
    CHECK(tfc.min_filter() == 2U);
    CHECK(tfc.mip_filter() == 1U);
    CHECK(tfc.aniso_filter() == 4U);
    CHECK(tfc.vol_mag_filter() == 1U);
    CHECK(tfc.vol_min_filter() == 1U);
    CHECK(tfc.mip_min_level() == 3U);
    CHECK(tfc.mip_max_level() == 9U);
    CHECK(tfc.mag_aniso_walk());
    CHECK(tfc.min_aniso_walk());
    CHECK(tfc.lod_bias_raw() == -48);
    CHECK(tfc.lod_bias() == Catch::Approx(-1.5F));
    CHECK(tfc.grad_exp_adjust_h() == -1);
    CHECK(tfc.grad_exp_adjust_v() == 10);
    CHECK(tfc.border_color() == 2U);
    CHECK(tfc.force_bcw_max());
    CHECK(tfc.tri_clamp() == 2U);
    CHECK(tfc.aniso_bias() == 5U);
    CHECK(tfc.dimension() == TextureDimension::k2D);
    CHECK(tfc.packed_mips());
    CHECK(tfc.mip_address() == 0x03579000U);

    // Positive & extreme S5.5 lod_bias checks.
    tfc.words[4] = (48U << 12U);
    CHECK(tfc.lod_bias_raw() == 48);
    CHECK(tfc.lod_bias() == Catch::Approx(1.5F));
    tfc.words[4] = (0x200U << 12U);  // -512
    CHECK(tfc.lod_bias_raw() == -512);
    CHECK(tfc.lod_bias() == Catch::Approx(-16.0F));
    tfc.words[4] = (0x1FFU << 12U);  // +511
    CHECK(tfc.lod_bias_raw() == 511);
    CHECK(tfc.lod_bias() == Catch::Approx(511.0F / 32.0F));

    // Stacked 2D mip layout honors depth > 1.
    const TextureLayoutDesc stacked_desc{
        .format = TextureFormat::k_8_8_8_8,
        .dimension = TextureDimension::k2D,
        .width = 64U,
        .height = 64U,
        .depth = 6U,
        .mip_levels = 1U,
        .tiled = true,
        .packed_mips = false,
    };
    const auto layout = CalculateTextureMipLayout(stacked_desc);
    REQUIRE(layout.mip_count == 1U);
    CHECK(layout.levels[0].depth_slices == 6U);
    CHECK(layout.levels[0].slice_pitch_bytes > 0U);
    CHECK(layout.levels[0].byte_size == layout.levels[0].slice_pitch_bytes * 6U);
  }

  SECTION("PA_CL_UCP_0..5 register round-trip, dirty classification & SQ_INTERPOLATOR_CNTL") {
    CHECK(RegIndex(Register::kPaClUcp0X) == 0x2140U);
    CHECK(RegIndex(Register::kPaClUcp5W) == 0x2157U);
    CHECK(RegisterName(RegIndex(Register::kPaClUcp0X)) == "PA_CL_UCP_0_X");
    CHECK(RegisterName(RegIndex(Register::kPaClUcp5W)) == "PA_CL_UCP_5_W");

    RegisterFile regs;
    regs.ClearDirtyFlags();
    regs.SetUserClipPlane(0U, {1.0F, 0.0F, 0.0F, -0.5F});
    regs.SetUserClipPlane(5U, {0.0F, -1.0F, 0.25F, 2.0F});
    CHECK(regs.HasDirty(RegisterDirtyFlag::kRasterizer));

    const auto planes = regs.GetUserClipPlanes();
    CHECK(planes[0].x == Catch::Approx(1.0F));
    CHECK(planes[0].w == Catch::Approx(-0.5F));
    CHECK(planes[5].y == Catch::Approx(-1.0F));
    CHECK(planes[5].z == Catch::Approx(0.25F));
    CHECK(planes[5].w == Catch::Approx(2.0F));
    CHECK(regs.GetUserClipPlane(6U).x == 0.0F);

    regs.Write(Register::kSqInterpolatorCntl, 0x00030007U);
    const SqInterpolatorCntl ic = regs.sq_interpolator_cntl();
    CHECK(ic.param_shade() == 0x0007U);
    CHECK(ic.sampling_pattern() == 0x0003U);
  }

  SECTION("PM4_COND_EXEC 4-word Xenos command_id, PM4_DRAW_INDX_BIN/2_BIN & 64-dword VdSwap IB") {
    xello::memory::Memory mem;
    REQUIRE(mem.Initialize());
    RecordingCommandBackend backend;
    CommandProcessor cp(&mem, &backend);

    const std::uint32_t ib_addr =
        mem.AllocatePhysical(0x4000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
    const std::uint32_t cond_mem =
        mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
    const std::uint32_t cond_phys = xello::memory::Memory::PhysicalMirrorToPhysical(cond_mem);
    const std::uint32_t alu_mem =
        mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
    const std::uint32_t alu_phys = xello::memory::Memory::PhysicalMirrorToPhysical(alu_mem);

    // Even non-zero boolean word (bit 0 == 0!): authentic 4-word Xenos PM4_COND_EXEC passes
    // command_id=1 in payload[2], which must NOT mask bit 0 of *bool_addr!
    mem.Write<std::uint32_t>(cond_mem + 0U, 0x00000002U);
    mem.Write<std::uint32_t>(cond_mem + 4U, 0x00000000U);
    // Write a 32-bit float constant 3.5f in big-endian for PM4_LOAD_ALU_CONSTANT.
    mem.Write<std::uint32_t>(alu_mem + 0U, std::bit_cast<std::uint32_t>(3.5F));

    std::vector<std::uint32_t> ib;
    auto push = [&](std::initializer_list<std::uint32_t> words) {
      ib.insert(ib.end(), words.begin(), words.end());
    };

    // 1. 4-word Xenos COND_EXEC with command_id = 1 and *bool_addr = 2 -> MUST execute!
    push({Pm4MakeType3Header(Pm4Opcode::kCondExec, 4U), cond_phys, cond_phys, 1U, 2U});
    push({Pm4MakeType0Header(RegIndex(Register::kScratchReg0), 1U), 0x12345678U});
    // 2. 4-word Xenos COND_EXEC with command_id = 1 and *bool_addr = 0 -> MUST skip!
    push({Pm4MakeType3Header(Pm4Opcode::kCondExec, 4U), cond_phys + 4U, cond_phys + 4U, 1U, 2U});
    push({Pm4MakeType0Header(RegIndex(Register::kScratchReg1), 1U), 0xBAD00001U});

    // 3. PM4_LOAD_ALU_CONSTANT with explicit k8in32 endian in low 2 bits.
    push({Pm4MakeType3Header(Pm4Opcode::kLoadAluConstant, 3U),
          alu_phys | static_cast<std::uint32_t>(Endian::k8in32), 0U, 1U});

    // 4. PM4_DRAW_INDX_BIN (0x34) & PM4_DRAW_INDX_2_BIN (0x35) with bin_select = 0x4 (LO, HI).
    push({Pm4MakeType0Header(RegIndex(Register::kRbModeControl), 1U),
          static_cast<std::uint32_t>(EdramMode::kColorDepth)});
    push({Pm4MakeType3Header(Pm4Opcode::kSetBinMask, 2U), 0x00000004U, 0U});
    push({Pm4MakeType3Header(Pm4Opcode::kSetBinSelect, 2U), 0x00000004U, 0U});
    // Disjoint bin_mask (0x1) -> skipped!
    push({Pm4MakeType3Header(Pm4Opcode::kDrawIndxBin, 4U), 0U,
          (3U << 16U) | static_cast<std::uint32_t>(PrimitiveType::kTriangleList), 0x00000001U, 0U});
    // Matching bin_mask (0x4) -> dispatched!
    push({Pm4MakeType3Header(Pm4Opcode::kDrawIndxBin, 4U), 0U,
          (6U << 16U) | static_cast<std::uint32_t>(PrimitiveType::kTriangleList), 0x00000004U, 0U});
    // Disjoint DRAW_INDX_2_BIN (0x2) -> skipped!
    push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2Bin, 3U),
          (3U << 16U) | static_cast<std::uint32_t>(PrimitiveType::kRectangleList), 0x00000002U,
          0U});
    // Matching DRAW_INDX_2_BIN (0x4) -> dispatched!
    push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2Bin, 3U),
          (4U << 16U) | static_cast<std::uint32_t>(PrimitiveType::kQuadList), 0x00000004U, 0U});

    // 5. Full 64-dword retail VdSwap slot (16-dword PM4_XE_SWAP + 48 Type-2 NOPs) followed by
    //    trailing PM4_EVENT_WRITE_SHD fence write — verifying exact IB alignment to end!
    const auto swap_pkt = Pm4MakeXeSwapPacket(
        0xE0240000U, 1280U, 720U,
        {0x8A000002U, 0x01A31086U, 0x0059E4FFU, 0x00000C14U, 0x00000000U, 0x00000218U});
    ib.insert(ib.end(), swap_pkt.begin(), swap_pkt.end());
    ib.insert(ib.end(), pm4_xe_swap_retail_slot_dwords - pm4_xe_swap_packet_dwords,
              pm4_type2_nop_word);
    push({Pm4MakeType3Header(Pm4Opcode::kEventWriteShd, 3U), 0x00000003U,
          (cond_phys + 8U) | static_cast<std::uint32_t>(Endian::k8in32), 0xCAFEBABEU});

    WriteBufferWords(mem, ib_addr, ib);
    REQUIRE(cp.ExecuteIndirectBuffer(ib_addr, static_cast<std::uint32_t>(ib.size())));

    CHECK(cp.Stats().unknown_packets == 0U);
    CHECK(cp.register_file().Read(Register::kScratchReg0) == 0x12345678U);
    CHECK(cp.register_file().Read(Register::kScratchReg1) == 0U);
    CHECK(cp.register_file().ReadFloat(alu_const_base) == Catch::Approx(3.5F));
    CHECK(cp.Stats().draws_dispatched == 2U);
    CHECK(cp.Stats().bin_predicated_draws_skipped == 2U);
    const auto draws = backend.Draws();
    REQUIRE(draws.size() == 2U);
    CHECK(draws[0].index_count == 6U);
    CHECK(draws[1].index_count == 4U);
    CHECK(draws[1].primitive_type == PrimitiveType::kQuadList);
    CHECK(cp.Stats().swaps_executed == 1U);
    CHECK(mem.Read<std::uint32_t>(cond_mem + 8U) == 0xCAFEBABEU);
  }

  SECTION(
      "D3D9-GAP-13: Pre-reserved per-depth IB scratch pool executes nested & large IBs with 0 "
      "steady-state reallocs") {
    xello::memory::Memory mem;
    REQUIRE(mem.Initialize());
    RecordingCommandBackend backend;
    CommandProcessor cp(&mem, &backend);

    // 1. Verify all 16 recursion depths are pre-allocated once on construction.
    CHECK(cp.IndirectBufferScratchCapacity(0U) >=
          CommandProcessor::default_ib_depth0_reserve_words);
    for (std::uint32_t d = 1U; d < CommandProcessor::max_indirect_buffer_depth; ++d) {
      CHECK(cp.IndirectBufferScratchCapacity(d) >=
            CommandProcessor::default_ib_nested_reserve_words);
      CHECK(cp.IndirectBufferScratchData(d) != nullptr);
    }
    CHECK(cp.IndirectBufferScratchCapacity(CommandProcessor::max_indirect_buffer_depth) == 0U);
    CHECK(cp.IndirectBufferScratchData(CommandProcessor::max_indirect_buffer_depth) == nullptr);

    const std::uint32_t nested_region =
        mem.AllocatePhysical(0x40000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
    const std::uint32_t nested_phys =
        xello::memory::Memory::PhysicalMirrorToPhysical(nested_region);

    // 2. Build a 4-level nested IB chain (depth 0 -> depth 1 -> depth 2 -> depth 3) where each
    //    parent IB ALSO executes trailing packets AFTER returning from the child IB (verifying
    //    child depths never overwrite or reallocate parent scratch spans!).
    const std::uint32_t ib0_va = nested_region + 0x0000U;
    const std::uint32_t ib1_va = nested_region + 0x1000U;
    const std::uint32_t ib2_va = nested_region + 0x2000U;
    const std::uint32_t ib3_va = nested_region + 0x3000U;
    const std::uint32_t ib1_phys = nested_phys + 0x1000U;
    const std::uint32_t ib2_phys = nested_phys + 0x2000U;
    const std::uint32_t ib3_phys = nested_phys + 0x3000U;

    const std::array<std::uint32_t, 2U> ib3_words = {
        Pm4MakeType0Header(RegIndex(Register::kScratchReg3), 1U),
        0x33333333U,
    };
    const std::array<std::uint32_t, 5U> ib2_words = {
        Pm4MakeType3Header(Pm4Opcode::kIndirectBuffer, 2U),
        ib3_phys,
        static_cast<std::uint32_t>(ib3_words.size()),
        Pm4MakeType0Header(RegIndex(Register::kScratchReg2), 1U),
        0x22222222U,
    };
    const std::array<std::uint32_t, 5U> ib1_words = {
        Pm4MakeType3Header(Pm4Opcode::kIndirectBufferPfd, 2U),
        ib2_phys,
        static_cast<std::uint32_t>(ib2_words.size()),
        Pm4MakeType0Header(RegIndex(Register::kScratchReg1), 1U),
        0x11111111U,
    };
    const std::array<std::uint32_t, 5U> ib0_words = {
        Pm4MakeType3Header(Pm4Opcode::kIndirectBuffer, 2U),
        ib1_phys,
        static_cast<std::uint32_t>(ib1_words.size()),
        Pm4MakeType0Header(RegIndex(Register::kScratchReg0), 1U),
        0x0000AAAAU,
    };
    WriteBufferWords(mem, ib0_va, ib0_words);
    WriteBufferWords(mem, ib1_va, ib1_words);
    WriteBufferWords(mem, ib2_va, ib2_words);
    WriteBufferWords(mem, ib3_va, ib3_words);

    const std::uint32_t* const ptr0_before = cp.IndirectBufferScratchData(0U);
    const std::uint32_t* const ptr1_before = cp.IndirectBufferScratchData(1U);
    const std::uint32_t* const ptr2_before = cp.IndirectBufferScratchData(2U);
    const std::uint32_t* const ptr3_before = cp.IndirectBufferScratchData(3U);

    for (int iter = 0; iter < 64; ++iter) {
      REQUIRE(cp.ExecuteIndirectBuffer(ib0_va, static_cast<std::uint32_t>(ib0_words.size())));
    }
    CHECK(cp.Stats().indirect_buffers_executed == 64U * 4U);
    CHECK(cp.Stats().indirect_buffer_scratch_reallocs == 0U);
    CHECK(cp.IndirectBufferScratchData(0U) == ptr0_before);
    CHECK(cp.IndirectBufferScratchData(1U) == ptr1_before);
    CHECK(cp.IndirectBufferScratchData(2U) == ptr2_before);
    CHECK(cp.IndirectBufferScratchData(3U) == ptr3_before);
    CHECK(cp.register_file().Read(Register::kScratchReg0) == 0x0000AAAAU);
    CHECK(cp.register_file().Read(Register::kScratchReg1) == 0x11111111U);
    CHECK(cp.register_file().Read(Register::kScratchReg2) == 0x22222222U);
    CHECK(cp.register_file().Read(Register::kScratchReg3) == 0x33333333U);

    // 3. Large IB (> default_ib_depth0_reserve_words) grows once to power-of-two capacity and
    //    reuses that exact buffer across subsequent large/small runs and Reset() with 0 reallocs.
    constexpr std::size_t k_large_words = 20000U;
    const std::uint32_t large_va =
        mem.AllocatePhysical(0x20000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
    std::vector<std::uint32_t> large_ib(k_large_words, pm4_type2_nop_word);
    large_ib[k_large_words - 2U] = Pm4MakeType0Header(RegIndex(Register::kScratchReg7), 1U);
    large_ib[k_large_words - 1U] = 0x778899AAU;
    WriteBufferWords(mem, large_va, large_ib);

    REQUIRE(cp.ExecuteIndirectBuffer(large_va, static_cast<std::uint32_t>(large_ib.size())));
    CHECK(cp.Stats().indirect_buffer_scratch_reallocs == 1U);
    CHECK(cp.register_file().Read(Register::kScratchReg7) == 0x778899AAU);

    const std::size_t grown_cap = cp.IndirectBufferScratchCapacity(0U);
    const std::uint32_t* const grown_ptr = cp.IndirectBufferScratchData(0U);
    CHECK(grown_cap >= 32768U);

    cp.Reset();
    CHECK(cp.IndirectBufferScratchCapacity(0U) == grown_cap);
    CHECK(cp.IndirectBufferScratchData(0U) == grown_ptr);

    for (int iter = 0; iter < 16; ++iter) {
      REQUIRE(cp.ExecuteIndirectBuffer(large_va, static_cast<std::uint32_t>(large_ib.size())));
      REQUIRE(cp.ExecuteIndirectBuffer(ib0_va, static_cast<std::uint32_t>(ib0_words.size())));
    }
    CHECK(cp.Stats().indirect_buffer_scratch_reallocs == 0U);
    CHECK(cp.IndirectBufferScratchCapacity(0U) == grown_cap);
    CHECK(cp.IndirectBufferScratchData(0U) == grown_ptr);
  }
}

TEST_CASE(
    "Sprint 5 PM4 completeness: raw-XDK LOAD_ALU_CONSTANT, SET_CONSTANT loop/bool/reg masks, "
    "relocated/split IM_LOAD, REG_RMW rol_val, and WAIT_REG_MEM/COND_WRITE all 8 compare modes",
    "[gpu][pm4][sprint5]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  RecordingCommandBackend backend;
  CommandProcessor cp(&mem, &backend);

  const std::uint32_t ib_va =
      mem.AllocatePhysical(0x8000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t shadow_va =
      mem.AllocatePhysical(0x4000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t ucode_va =
      mem.AllocatePhysical(0x4000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t sync_va =
      mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(ib_va != 0U);
  REQUIRE(shadow_va != 0U);
  REQUIRE(ucode_va != 0U);
  REQUIRE(sync_va != 0U);

  const std::uint32_t shadow_phys = xello::memory::Memory::PhysicalMirrorToPhysical(shadow_va);
  const std::uint32_t ucode_phys = xello::memory::Memory::PhysicalMirrorToPhysical(ucode_va);
  const std::uint32_t sync_phys = xello::memory::Memory::PhysicalMirrorToPhysical(sync_va);

  // 1. Raw-XDK PM4_LOAD_ALU_CONSTANT (0xC0022F00) across float ALU, fetch, bool, and loop banks,
  //    plus PM4_SET_CONSTANT (0x2D) / PM4_SET_CONSTANT2 (0x55) full-vs-relative index masking
  //    (verifying non-32-aligned loop_const_base 0x4908 and registers >= 0x2800).
  {
    const std::array<std::uint32_t, 8U> shadow_words = {
        std::bit_cast<std::uint32_t>(1.25F),
        std::bit_cast<std::uint32_t>(-2.50F),
        std::bit_cast<std::uint32_t>(3.75F),
        std::bit_cast<std::uint32_t>(0.50F),
        0x00400003U,                                               // VFC0 word 0
        (64U << 2U) | static_cast<std::uint32_t>(Endian::k8in32),  // VFC0 word 1
        0xCAFE0001U,                                               // bool word 0
        (4U << 16U) | (2U << 8U) | 12U,                            // loop const 0
    };
    WriteBufferWords(mem, shadow_va, shadow_words);

    std::vector<std::uint32_t> cmds = {
        // Raw XDK PM4_LOAD_ALU_CONSTANT -> VS float4 #5 (0x4014)
        0xC0022F00U,
        shadow_phys,
        0x00004014U,
        4U,
        // Raw XDK PM4_LOAD_ALU_CONSTANT -> Fetch slot 0 (0x4800, untyped 0x4xxx shadow load)
        0xC0022F00U,
        shadow_phys + 16U,
        0x00004800U,
        2U,
        // Raw XDK PM4_LOAD_ALU_CONSTANT -> Bool word 0 (0x4900) & Loop #0 (0x4908)
        0xC0022F00U,
        shadow_phys + 24U,
        0x00004900U,
        1U,
        0xC0022F00U,
        shadow_phys + 28U,
        0x00004908U,
        1U,
        // Raw XDK PM4_SET_CONSTANT (0x2D) kLoop (type=3) with full 0x4908+3 = 0x490B index!
        // Prior & 0x1F bug mapped 0x490B -> (0x490B & 0x1F) == 11 instead of loop index 3!
        0xC0012D00U,
        0x0003490BU,
        (1U << 16U) | (0U << 8U) | 7U,
        // Raw XDK PM4_SET_CONSTANT2 (0x55) with full 0x4908+6 = 0x490E loop constant index:
        0xC0015500U,
        0x0003490EU,
        (3U << 16U) | (1U << 8U) | 9U,
        // Raw XDK PM4_SET_CONSTANT kBool 10-dword contiguous burst spanning bool[0..7] + loop[0..1]
        0xC00A2D00U,
        0x00024900U,
        0xB0000000U,
        0xB0000001U,
        0xB0000002U,
        0xB0000003U,
        0xB0000004U,
        0xB0000005U,
        0xB0000006U,
        0xB0000007U,
        (1U << 16U) | (0U << 8U) | 15U,
        (2U << 16U) | (1U << 8U) | 16U,
        // Raw XDK PM4_SET_CONSTANT kRegister (type=4) targeting register >= 0x2800 (0x2904):
        0xC0012D00U,
        0x00040904U,
        0x55AA1234U,
    };
    WriteBufferWords(mem, ib_va, cmds);
    REQUIRE(cp.ExecuteIndirectBuffer(ib_va, static_cast<std::uint32_t>(cmds.size())));

    CHECK(cp.register_file().GetVsFloat4Constant(5U) == Float4{1.25F, -2.50F, 3.75F, 0.50F});
    CHECK(cp.register_file().GetVertexFetchConstant(0U).address() == 0x00400000U);
    CHECK(cp.register_file().GetVertexFetchConstant(0U).size_dwords() == 64U);
    CHECK(cp.register_file().GetBoolWord(0U) == 0xB0000000U);
    CHECK(cp.register_file().GetBoolWord(7U) == 0xB0000007U);
    CHECK(cp.register_file().GetLoopConstant(0U).count() == 15U);
    CHECK(cp.register_file().GetLoopConstant(1U).count() == 16U);
    CHECK(cp.register_file().GetLoopConstant(3U).count() == 7U);
    CHECK(cp.register_file().GetLoopConstant(6U).count() == 9U);
    CHECK(cp.register_file().Read(0x2904U) == 0x55AA1234U);
  }

  // 2. Raw-XDK PM4_IM_LOAD (0x27) & PM4_IM_LOAD_IMMEDIATE (0x2B): relocated standalone shader
  //    at start_dwords > 0 AND 2-packet split Sequencer Instruction Memory upload!
  {
    // Minimal valid 2-slot (6-dword) Xenos pixel shader:
    // Slot 0: CF0 = kAlloc colors (size=0), CF1 = kExecEnd(addr=1, count=1)
    // Slot 1: ALU vector MAXA/MOV oC0 = r0
    constexpr std::array<std::uint32_t, 6U> k_valid_ps_ucode = {
        0x00000000U, 0x1001C400U, 0x20000000U,  // CF0=Alloc(color), CF1=ExecEnd(addr=1, cnt=1)
        0x000F8000U, 0x00000000U, 0xC2000000U,  // ALU export oC0 = max(r0, r0)
    };
    WriteBufferWords(mem, ucode_va, k_valid_ps_ucode);

    const std::size_t shaders_before = backend.Shaders().size();
    const std::vector<std::uint32_t> im_cmds = {
        // (a) Relocated standalone PS upload at start_dwords = 96, size = 6 dwords:
        0xC0012700U,
        ucode_phys | 0x1U,  // ShaderType::kPixel = 1
        (96U << 16U) | 6U,
        // (b) Split 2-packet VS IM upload via PM4_IM_LOAD_IMMEDIATE (chunk 0 @ 0, chunk 1 @ 3):
        Pm4MakeType3Header(Pm4Opcode::kImLoadImmediate, 5U),
        0U,  // ShaderType::kVertex = 0
        (0U << 16U) | 3U,
        k_valid_ps_ucode[0],
        k_valid_ps_ucode[1],
        k_valid_ps_ucode[2],
        Pm4MakeType3Header(Pm4Opcode::kImLoadImmediate, 5U),
        0U,
        (3U << 16U) | 3U,
        k_valid_ps_ucode[3],
        k_valid_ps_ucode[4],
        k_valid_ps_ucode[5],
    };
    WriteBufferWords(mem, ib_va, im_cmds);
    REQUIRE(cp.ExecuteIndirectBuffer(ib_va, static_cast<std::uint32_t>(im_cmds.size())));

    const auto shaders = backend.Shaders();
    REQUIRE(shaders.size() >= shaders_before + 2U);
    const auto& reloc_ps = shaders[shaders_before];
    CHECK(reloc_ps.type == ShaderType::kPixel);
    CHECK(reloc_ps.words ==
          std::vector<std::uint32_t>(k_valid_ps_ucode.begin(), k_valid_ps_ucode.end()));

    // Final assembled VS load from chunk 1 must contain all 6 dwords [0..5].
    const auto& split_vs = shaders.back();
    CHECK(split_vs.type == ShaderType::kVertex);
    CHECK(split_vs.words ==
          std::vector<std::uint32_t>(k_valid_ps_ucode.begin(), k_valid_ps_ucode.end()));
  }

  // 3. Raw-XDK PM4_REG_RMW (0xC0022100) with non-zero rol_val (bits [28:24]).
  {
    const std::uint32_t scratch0 = RegIndex(Register::kScratchReg0);
    const std::vector<std::uint32_t> rmw_cmds = {
        Pm4MakeType0Header(scratch0, 1U),
        0x80000012U,
        // rol_val = 4 -> rotl(0x80000012 & 0x800000FF, 4) | 0x00000005 = 0x00000128 | 5 = 0x12D
        0xC0022100U,
        (4U << 24U) | scratch0,
        0x800000FFU,
        0x00000005U,
    };
    WriteBufferWords(mem, ib_va, rmw_cmds);
    REQUIRE(cp.ExecuteIndirectBuffer(ib_va, static_cast<std::uint32_t>(rmw_cmds.size())));
    CHECK(cp.register_file().Read(Register::kScratchReg0) == 0x0000012DU);
  }

  // 4. PM4_COND_WRITE (0x45) & PM4_WAIT_REG_MEM (0x3C) across all 8 comparison functions (0..7)
  //    plus masked `reference & mask` (reference has unmasked upper bits set -> must still match!).
  {
    mem.Write<std::uint32_t>(sync_va, 0xABCD0020U);

    struct CompareCase {
      Pm4WaitCompareFunc fn;
      std::uint32_t ref_unmasked;
      bool expect_pass_for_0x20;
    };
    constexpr std::array<CompareCase, 8U> k_cases = {{
        {Pm4WaitCompareFunc::kAlwaysFail, 0xFFFF0020U, false},
        {Pm4WaitCompareFunc::kLessThan, 0xFFFF0030U, true},
        {Pm4WaitCompareFunc::kEqual, 0xFFFF0020U, true},
        {Pm4WaitCompareFunc::kLessThanEqual, 0xFFFF0020U, true},
        {Pm4WaitCompareFunc::kGreaterThan, 0xFFFF0010U, true},
        {Pm4WaitCompareFunc::kNotEqual, 0xFFFF0021U, true},
        {Pm4WaitCompareFunc::kGreaterThanEqual, 0xFFFF0020U, true},
        {Pm4WaitCompareFunc::kAlwaysPass, 0xFFFF0099U, true},
    }};

    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t idx = 0U; idx < k_cases.size(); ++idx) {
      const auto& tc = k_cases[idx];
      cp.register_file().Write(Register::kScratchReg5, 0x11111111U);
      const std::uint32_t cond_fn_mem = (1U << 4U) | static_cast<std::uint32_t>(tc.fn);
      std::vector<std::uint32_t> cmds = {
          0xC0054500U,  // PM4_COND_WRITE (6 dwords)
          cond_fn_mem,
          sync_phys | static_cast<std::uint32_t>(Endian::k8in32),
          tc.ref_unmasked,
          0x000000FFU,  // mask -> masked value is 0x20, masked ref is tc.ref_unmasked & 0xFF!
          RegIndex(Register::kScratchReg5),
          0x22220000U + static_cast<std::uint32_t>(idx),
      };
      if (tc.expect_pass_for_0x20) {
        // Also run raw-XDK PM4_WAIT_REG_MEM (0xC0043C00) with the same unmasked reference & 0xFF
        // mask; without `reference & mask` each of these 7 waits spun for 500 ms (3.5 s total)!
        cmds.insert(cmds.end(), {
                                    0xC0043C00U,
                                    cond_fn_mem,
                                    sync_phys | static_cast<std::uint32_t>(Endian::k8in32),
                                    tc.ref_unmasked,
                                    0x000000FFU,
                                    1U,
                                });
      }
      WriteBufferWords(mem, ib_va, cmds);
      REQUIRE(cp.ExecuteIndirectBuffer(ib_va, static_cast<std::uint32_t>(cmds.size())));
      const std::uint32_t expected_reg =
          tc.expect_pass_for_0x20 ? (0x22220000U + static_cast<std::uint32_t>(idx)) : 0x11111111U;
      CHECK(cp.register_file().Read(Register::kScratchReg5) == expected_reg);
    }
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();
    CHECK(elapsed_ms < 250);
  }
}

TEST_CASE(
    "Sprint 8: PM4 Predicated Tiling multi-tile replay (SET_BIN_MASK/SELECT_LO/HI, "
    "DRAW_INDX_BIN/2_BIN, COND_EXEC & ResolveInfo screen_scissor/window_offset)",
    "[gpu][pm4][command_processor][sprint8]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  RecordingCommandBackend backend;
  CommandProcessor cp(&mem, &backend);

  const std::uint32_t tile_ib_va =
      mem.AllocatePhysical(0x2000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t main_ib_va =
      mem.AllocatePhysical(0x2000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t cond_va =
      mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(tile_ib_va != 0U);
  REQUIRE(main_ib_va != 0U);
  REQUIRE(cond_va != 0U);
  const std::uint32_t cond_phys = xello::memory::Memory::PhysicalMirrorToPhysical(cond_va);
  mem.Write<std::uint32_t>(cond_va, 1U);

  VgtDrawInitiator draw_init{};
  draw_init.set_prim_type(PrimitiveType::kTriangleList);
  draw_init.set_source_select(IndexSource::kAutoIndex);

  // Recorded scene IB replayed once per tile (tiles 0, 1, 2 = bits 0, 1, 2):
  // - Draw A (bin 0 only via DRAW_INDX_BIN, index_count = 3)
  // - Draw B (bins 1|2 via DRAW_INDX_2_BIN, index_count = 6)
  // - Draw C (bin 2 only via SET_BIN_MASK_LO/HI + predicated DRAW_INDX_2, index_count = 9)
  // - COND_EXEC gated by bin_mask (bit 0) -> only executes in tile 0 (writes SCRATCH_REG7 = 0x77)
  std::vector<std::uint32_t> scene_ib;
  auto push_scene = [&](std::initializer_list<std::uint32_t> w) {
    scene_ib.insert(scene_ib.end(), w.begin(), w.end());
  };
  push_scene({Pm4MakeType3Header(Pm4Opcode::kDrawIndxBin, 5U), 0U, draw_init.raw, 0x1U, 0x0U, 3U});
  push_scene({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2Bin, 4U), draw_init.raw, 0x6U, 0x0U, 6U});
  push_scene({Pm4MakeType3Header(Pm4Opcode::kSetBinMaskLo, 1U), 0x4U});
  push_scene({Pm4MakeType3Header(Pm4Opcode::kSetBinMaskHi, 1U), 0x0U});
  push_scene(
      {Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 2U, /*predicate=*/true), draw_init.raw, 9U});
  push_scene({Pm4MakeType3Header(Pm4Opcode::kSetBinMaskLo, 1U), 0x1U});
  push_scene({Pm4MakeType3Header(Pm4Opcode::kCondExec, 4U, /*predicate=*/true),
              cond_phys | static_cast<std::uint32_t>(Endian::k8in32), 0U, 1U, 2U});
  push_scene({Pm4MakeType0Header(RegIndex(Register::kScratchReg7), 1U), 0x00000077U});
  WriteBufferWords(mem, tile_ib_va, scene_ib);

  RbModeControl draw_mode{};
  draw_mode.set_edram_mode(EdramMode::kColorDepth);
  RbModeControl copy_mode{};
  copy_mode.set_edram_mode(EdramMode::kCopy);

  const std::array<std::uint32_t, 3U> tile_tops = {0U, 256U, 512U};
  const std::array<std::uint32_t, 3U> tile_heights = {256U, 256U, 208U};

  std::vector<std::uint32_t> main_ib;
  auto push_main = [&](std::initializer_list<std::uint32_t> w) {
    main_ib.insert(main_ib.end(), w.begin(), w.end());
  };

  for (std::uint32_t t = 0U; t < 3U; ++t) {
    PaScWindowOffset win_off{};
    win_off.set_window_x_offset(0);
    win_off.set_window_y_offset(-static_cast<std::int32_t>(tile_tops[t]));
    PaScScissorCoord win_tl{};
    win_tl.set_x(0U);
    win_tl.set_y(tile_tops[t]);
    PaScScissorCoord win_br{};
    win_br.set_x(1280U);
    win_br.set_y(tile_tops[t] + tile_heights[t]);
    PaScScissorCoord scr_tl{};
    scr_tl.set_x(0U);
    scr_tl.set_y(0U);
    PaScScissorCoord scr_br{};
    scr_br.set_x(1280U);
    scr_br.set_y(tile_heights[t]);

    push_main({Pm4MakeType0Header(RegIndex(Register::kRbModeControl), 1U), draw_mode.raw});
    push_main({Pm4MakeType0Header(RegIndex(Register::kPaScWindowOffset), 1U), win_off.raw});
    push_main(
        {Pm4MakeType0Header(RegIndex(Register::kPaScWindowScissorTl), 2U), win_tl.raw, win_br.raw});
    push_main(
        {Pm4MakeType0Header(RegIndex(Register::kPaScScreenScissorTl), 2U), scr_tl.raw, scr_br.raw});
    push_main({Pm4MakeType3Header(Pm4Opcode::kSetBinSelectLo, 1U), 1U << t});
    push_main({Pm4MakeType3Header(Pm4Opcode::kSetBinSelectHi, 1U), 0U});
    push_main({Pm4MakeType3Header(Pm4Opcode::kIndirectBuffer, 2U), tile_ib_va,
               static_cast<std::uint32_t>(scene_ib.size())});

    // Resolve tile strip into shared 1280x720 destination surface.
    RbCopyControl cc{};
    cc.set_copy_command(CopyCommand::kConvert);
    cc.set_copy_src_select(0U);
    cc.set_color_clear_enable(true);
    RbCopyDestPitch cdp{};
    cdp.set_copy_dest_pitch(1280U);
    cdp.set_copy_dest_height(720U);
    push_main({Pm4MakeType0Header(RegIndex(Register::kRbModeControl), 1U), copy_mode.raw});
    push_main({Pm4MakeType0Header(RegIndex(Register::kRbCopyControl), 1U), cc.raw});
    push_main({Pm4MakeType0Header(RegIndex(Register::kRbCopyDestBase), 1U), 0x01000000U});
    push_main({Pm4MakeType0Header(RegIndex(Register::kRbCopyDestPitch), 1U), cdp.raw});
    push_main(
        {Pm4MakeType0Header(RegIndex(Register::kRbCopyDestPixelOffset), 1U), tile_tops[t] << 16U});
    push_main({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 2U), draw_init.raw, 3U});
  }

  WriteBufferWords(mem, main_ib_va, main_ib);
  REQUIRE(cp.ExecuteIndirectBuffer(main_ib_va, static_cast<std::uint32_t>(main_ib.size())));

  // Tile 0: Draw A (3); Tile 1: Draw B (6); Tile 2: Draw B (6) + Draw C (9) -> 4 draws total!
  const auto draws = backend.Draws();
  REQUIRE(draws.size() == 4U);
  CHECK(draws[0].index_count == 3U);
  CHECK(draws[1].index_count == 6U);
  CHECK(draws[2].index_count == 6U);
  CHECK(draws[3].index_count == 9U);
  CHECK(cp.register_file().Read(Register::kScratchReg7) == 0x00000077U);

  const auto resolves = backend.Resolves();
  REQUIRE(resolves.size() == 3U);
  for (std::size_t t = 0U; t < 3U; ++t) {
    CHECK(resolves[t].window_offset.window_y_offset() == -static_cast<std::int32_t>(tile_tops[t]));
    CHECK(resolves[t].window_scissor.top == tile_tops[t]);
    CHECK(resolves[t].window_scissor.bottom == tile_tops[t] + tile_heights[t]);
    CHECK(resolves[t].screen_scissor.top == 0U);
    CHECK(resolves[t].screen_scissor.bottom == tile_heights[t]);
    CHECK((resolves[t].copy_dest_pixel_offset >> 16U) == tile_tops[t]);
  }
}

TEST_CASE(
    "Sprint 9 Wave 3: PM4_EVENT_WRITE_ZPD 64-byte mixed-endian XDK D3DQuery_Occlusion "
    "contract (Gears of War 2 / Viva Pinata)",
    "[gpu][pm4][sprint9]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  RecordingCommandBackend backend;
  CommandProcessor cp(&mem, &backend);

  // Allocate a 64-byte (16-dword) XDK occlusion query block at guest 0x80300000 (phys 0x00300000):
  //   END block:   +0x00..+0x1F (+0x10 = ZPass_A, +0x14 = ZPass_B, pre-filled w/ BE 0xFFFFFEED)
  //   START block: +0x20..+0x3F (+0x30 = ZPass_A, +0x34 = ZPass_B, NOT pre-filled w/ sentinel!)
  constexpr std::uint32_t q_va = 0xA0300000U;
  constexpr std::uint32_t q_phys = 0x00300000U;
  constexpr std::uint32_t ib_va = 0xA0301000U;
  for (std::uint32_t i = 0U; i < 16U; ++i) {
    mem.Write<std::uint32_t>(q_va + (i * 4U), 0xDEAD0000U | i);
  }
  // Retail PPC `stw -0x113, 0x10(r11); stw -0x113, 0x14(r11)` (BIG-ENDIAN 0xFFFFFEED):
  mem.Write<std::uint32_t>(q_va + 0x10U, pm4_zpd_sentinel);
  mem.Write<std::uint32_t>(q_va + 0x14U, pm4_zpd_sentinel);

  std::vector<std::uint32_t> cmds;
  auto push = [&](std::initializer_list<std::uint32_t> words) {
    cmds.insert(cmds.end(), words.begin(), words.end());
  };

  // D3DQuery::Issue(D3DISSUE_BEGIN) -> RB_SAMPLE_COUNT_ADDR = q_phys + 0x20, PM4_EVENT_WRITE_ZPD
  push({Pm4MakeType0Header(RegIndex(Register::kRbSampleCountAddr), 1U), q_phys + 0x20U});
  push({Pm4MakeType3Header(Pm4Opcode::kEventWriteZpd, 1U), 0x15U});
  // D3DQuery::Issue(D3DISSUE_END) -> RB_SAMPLE_COUNT_ADDR = q_phys + 0x00 (test PM4_EVENT_WRITE
  // 0x46 with ZPASS_DONE = 0x15 routing as well!)
  push({Pm4MakeType0Header(RegIndex(Register::kRbSampleCountAddr), 1U), q_phys + 0x00U});
  push({Pm4MakeType3Header(Pm4Opcode::kEventWrite, 1U), 0x15U});

  WriteBufferWords(mem, ib_va, cmds);
  REQUIRE(cp.ExecuteIndirectBuffer(ib_va, static_cast<std::uint32_t>(cmds.size())));

  // Simulate retail PPC D3DQuery::GetData (Gears of War 2 0x829783A8 / Viva Pinata 0x82658B98):
  // 1. Poll +0x10 and +0x14 via big-endian `lwz`: must NOT equal 0xFFFFFEED!
  const std::uint32_t r10_be = mem.Read<std::uint32_t>(q_va + 0x10U);
  const std::uint32_t r9_be = mem.Read<std::uint32_t>(q_va + 0x14U);
  CHECK_FALSE((r10_be == pm4_zpd_sentinel && r9_be == pm4_zpd_sentinel));
  // 2. Dword 0 (+0x00 & +0x20) must NOT be overwritten with 0x80000000|count!
  CHECK(mem.Read<std::uint32_t>(q_va + 0x00U) == 0U);
  CHECK(mem.Read<std::uint32_t>(q_va + 0x20U) == 0U);
  // 3. Byte-swap END (+0x10/+0x14) from LE and `lwbrx` START (+0x30/+0x34) from LE:
  const std::uint32_t end_a = std::byteswap(r10_be);
  const std::uint32_t end_b = std::byteswap(r9_be);
  const std::uint32_t start_a = std::byteswap(mem.Read<std::uint32_t>(q_va + 0x30U));
  const std::uint32_t start_b = std::byteswap(mem.Read<std::uint32_t>(q_va + 0x34U));
  CHECK(end_b == 0U);
  CHECK(start_b == 0U);
  CHECK(((end_a + end_b) - (start_a + start_b)) == 1U);
}

TEST_CASE(
    "Sprint 11: PM4_REG_TO_MEM 64-bit/loop/accum/deferred ordering & VGT_DMA_BASE/SIZE endian "
    "variants",
    "[gpu][pm4][sprint11]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  struct DeferredRecord {
    std::uint32_t phys_addr = 0U;
    std::vector<std::uint32_t> words;
    Endian endian = Endian::kNone;
  };
  class DeferredOrderingBackend final : public ICommandBackend {
   public:
    explicit DeferredOrderingBackend(xello::memory::Memory* m) : mem_(m) {}

    void OnShaderLoad(ShaderType /*type*/, std::uint32_t /*guest_addr*/,
                      std::span<const std::uint32_t> /*ucode_words*/) override {}
    void OnDraw(const DrawCallInfo& info) override { draws_.push_back(info); }
    void OnResolve(const ResolveInfo& /*info*/) override {}
    void OnMemoryWrite(std::uint32_t /*physical_addr*/, std::uint64_t /*value*/, bool /*is_64bit*/,
                       Endian /*endian*/) override {}
    void OnEventWrite(std::uint32_t /*event_type*/) override {}
    void OnSwap(std::uint32_t /*frontbuffer_ptr*/, std::uint32_t /*width*/,
                std::uint32_t /*height*/) override {}

    bool OnDeferredMemoryWrite(std::uint32_t physical_addr, std::span<const std::uint32_t> words,
                               Endian endian) override {
      deferred_.push_back(DeferredRecord{
          .phys_addr = physical_addr,
          .words = std::vector<std::uint32_t>(words.begin(), words.end()),
          .endian = endian,
      });
      return true;
    }

    void OnFlushPendingWork() override {
      ++flush_count_;
      // Commit every queued deferred write in exact GPU-timeline FIFO order.
      for (const auto& rec : deferred_) {
        for (std::size_t i = 0U; i < rec.words.size(); ++i) {
          const std::uint32_t off = rec.phys_addr + static_cast<std::uint32_t>(i * 4U);
          const std::uint32_t swapped = GpuEndianSwap32(rec.words[i], rec.endian);
          std::memcpy(mem_->TranslatePhysical(off), &swapped, sizeof(swapped));
        }
      }
      deferred_.clear();
    }

    std::vector<DeferredRecord> deferred_;
    std::vector<DrawCallInfo> draws_;
    std::uint32_t flush_count_ = 0U;

   private:
    xello::memory::Memory* mem_ = nullptr;
  };

  DeferredOrderingBackend backend(&mem);
  CommandProcessor cp(&mem, &backend);

  const std::uint32_t ib_addr =
      mem.AllocatePhysical(0x4000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t dst_addr =
      mem.AllocatePhysical(0x4000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(ib_addr != 0U);
  REQUIRE(dst_addr != 0U);
  const std::uint32_t dst_phys = dst_addr & xello::memory::physical_address_mask;

  std::vector<std::uint32_t> cmds;
  auto push = [&](std::initializer_list<std::uint32_t> words) {
    cmds.insert(cmds.end(), words.begin(), words.end());
  };

  // Seed Scratch0..Scratch3 = 0xFFFFFFFC, 0x00000001, 0x00000005, 0x00000002.
  push({Pm4MakeType0Header(RegIndex(Register::kScratchReg0), 4U), 0xFFFFFFFCU, 0x00000001U,
        0x00000005U, 0x00000002U});

  // 1. Non-accum 4-dword loop PM4_REG_TO_MEM (loop_count=4 in bits [29:16]) -> deferred FIFO!
  push({Pm4MakeType3Header(Pm4Opcode::kRegToMem, 2U),
        RegIndex(Register::kScratchReg0) | (4U << 16U),
        (dst_phys + 0x00U) | static_cast<std::uint32_t>(Endian::k8in32)});

  // 2. Non-accum 64-bit PM4_REG_TO_MEM (bit 30 = 1, loop_count = 0 -> 1 pair = 2 dwords) -> FIFO!
  push({Pm4MakeType3Header(Pm4Opcode::kRegToMem, 2U),
        RegIndex(Register::kScratchReg0) | (1U << 30U),
        (dst_phys + 0x20U) | static_cast<std::uint32_t>(Endian::k8in32)});

  // 3. 32-bit accum PM4_REG_TO_MEM (bit 31 = 1) onto dst_phys + 0x00 (must flush deferred first!).
  //    Before accum: dst[0] = 0xFFFFFFFC; add Scratch2 (5) -> wraps to 0x00000001!
  push({Pm4MakeType3Header(Pm4Opcode::kRegToMem, 2U),
        RegIndex(Register::kScratchReg2) | (1U << 31U),
        (dst_phys + 0x00U) | static_cast<std::uint32_t>(Endian::k8in32)});

  // 4. 64-bit accum PM4_REG_TO_MEM (bits 31|30) onto dst_phys + 0x20:
  //    Before accum: (lo=0xFFFFFFFC, hi=1); add (Scratch2=5, Scratch3=2) -> (lo=1, hi=4) with
  //    carry!
  push({Pm4MakeType3Header(Pm4Opcode::kRegToMem, 2U),
        RegIndex(Register::kScratchReg2) | (1U << 31U) | (1U << 30U),
        (dst_phys + 0x20U) | static_cast<std::uint32_t>(Endian::k8in32)});

  // 5. Register-driven VGT_DMA_BASE/SIZE + PM4_DRAW_INDX_2 across all 4 Endian swap modes.
  const std::array<Endian, 4U> endians = {Endian::kNone, Endian::k8in16, Endian::k8in32,
                                          Endian::k16in32};
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    VgtDmaSize dma_sz{};
    dma_sz.set_num_words(6U + i);
    dma_sz.set_swap_mode(endians[i]);
    VgtDrawInitiator init{};
    init.set_prim_type(PrimitiveType::kTriangleList);
    init.set_source_select(IndexSource::kDma);
    init.set_index_size(IndexFormat::kInt32);
    init.set_num_indices(6U + i);
    push({Pm4MakeType0Header(RegIndex(Register::kVgtDmaBase), 2U), dst_phys + 0x100U + (i * 0x40U),
          dma_sz.raw});
    push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 1U), init.raw});
  }

  WriteBufferWords(mem, ib_addr, cmds);
  REQUIRE(cp.ExecuteIndirectBuffer(ib_addr, static_cast<std::uint32_t>(cmds.size())));

  CHECK(backend.flush_count_ >= 2U);
  // Check 4-dword loop + 32-bit accum at +0x00..+0x0C.
  CHECK(mem.Read<std::uint32_t>(dst_addr + 0x00U) == 0x00000001U);
  CHECK(mem.Read<std::uint32_t>(dst_addr + 0x04U) == 0x00000001U);
  CHECK(mem.Read<std::uint32_t>(dst_addr + 0x08U) == 0x00000005U);
  CHECK(mem.Read<std::uint32_t>(dst_addr + 0x0CU) == 0x00000002U);
  // Check 64-bit pair + 64-bit accum with carry at +0x20..+0x24.
  CHECK(mem.Read<std::uint32_t>(dst_addr + 0x20U) == 0x00000001U);
  CHECK(mem.Read<std::uint32_t>(dst_addr + 0x24U) == 0x00000004U);

  // Verify all 4 VGT_DMA_SIZE endian swap modes reached OnDraw cleanly.
  REQUIRE(backend.draws_.size() == 4U);
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    CHECK(backend.draws_[i].index_source == IndexSource::kDma);
    CHECK(backend.draws_[i].index_format == IndexFormat::kInt32);
    CHECK(backend.draws_[i].index_endian == endians[i]);
    CHECK(backend.draws_[i].index_buffer_phys_addr == dst_phys + 0x100U + (i * 0x40U));
    CHECK(backend.draws_[i].index_buffer_size_words == 6U + i);
  }
}

TEST_CASE(
    "Sprint #11: 2-word PM4_EVENT_WRITE_EXT SCREEN_EXTENT_REPORT writes 8B extents and preserves "
    "trailing D3D9 patch pointer",
    "[gpu][pm4]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  RecordingCommandBackend backend;
  CommandProcessor cp(&mem, &backend);

  const std::uint32_t ib_addr =
      mem.AllocatePhysical(0x2000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t report_va =
      mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(ib_addr != 0U);
  REQUIRE(report_va != 0U);
  const std::uint32_t report_phys = report_va & xello::memory::physical_address_mask;

  // Seed guest D3D9 predicated-tiling extent report struct:
  //   +0x00..+0x07: sentinel extents (overwritten by GPU SCREEN_EXTENT_REPORT event 0x1A)
  //   +0x08..+0x0F: D3D9 command-buffer patch metadata & pointer (MUST remain untouched!)
  mem.Write<std::uint32_t>(report_va + 0x00U, 0xDEADBEEFU);
  mem.Write<std::uint32_t>(report_va + 0x04U, 0xCAFEBABEU);
  mem.Write<std::uint32_t>(report_va + 0x08U, 0x11223344U);
  mem.Write<std::uint32_t>(report_va + 0x0CU, 0x80ABCDEFU);

  std::vector<std::uint32_t> cmds;
  auto push = [&](std::initializer_list<std::uint32_t> words) {
    cmds.insert(cmds.end(), words.begin(), words.end());
  };

  // Set 1280x720 viewport and issue authentic 2-word PM4_EVENT_WRITE_EXT (0x5A)
  // with VGT_EVENT_INITIATOR=0x1A (SCREEN_EXTENT_REPORT) and Endian::k8in16.
  push({Pm4MakeType0Header(RegIndex(Register::kPaClVportXScale), 4U),
        std::bit_cast<std::uint32_t>(640.0F), std::bit_cast<std::uint32_t>(640.0F),
        std::bit_cast<std::uint32_t>(-360.0F), std::bit_cast<std::uint32_t>(360.0F)});
  push({Pm4MakeType3Header(Pm4Opcode::kEventWriteExt, 2U), 0x1AU,
        report_phys | static_cast<std::uint32_t>(Endian::k8in16)});

  WriteBufferWords(mem, ib_addr, cmds);
  REQUIRE(cp.ExecuteIndirectBuffer(ib_addr, static_cast<std::uint32_t>(cmds.size())));

  // Verify big-endian 16-bit [min_x=0, max_x=1280, min_y=0, max_y=720] at +0x00..+0x07.
  CHECK(mem.Read<std::uint16_t>(report_va + 0x00U) == 0U);
  CHECK(mem.Read<std::uint16_t>(report_va + 0x02U) == 1280U);
  CHECK(mem.Read<std::uint16_t>(report_va + 0x04U) == 0U);
  CHECK(mem.Read<std::uint16_t>(report_va + 0x06U) == 720U);

  // Verify trailing D3D9 patch pointer at +0x08..+0x0F was NOT clobbered.
  CHECK(mem.Read<std::uint32_t>(report_va + 0x08U) == 0x11223344U);
  CHECK(mem.Read<std::uint32_t>(report_va + 0x0CU) == 0x80ABCDEFU);
}

TEST_CASE(
    "Sprint #13 P0-GPU-03: PM4_SET_BIN_MASK/SELECT LO|HI order with DRAW_INDX_BIN and "
    "Type-3 predicate bit gating under PM4_SET_PREDICATION",
    "[gpu][pm4][sprint13]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  RecordingCommandBackend backend;
  CommandProcessor cp(&mem, &backend);

  const std::uint32_t ib_addr =
      mem.AllocatePhysical(0x4000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t pred_va =
      mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(ib_addr != 0U);
  REQUIRE(pred_va != 0U);
  const std::uint32_t pred_phys = xello::memory::Memory::PhysicalMirrorToPhysical(pred_va);

  // Occluded ZPass slot (0 samples passed).
  mem.Write<std::uint32_t>(pred_va + 0x00U, 0U);

  RbModeControl draw_mode{};
  draw_mode.set_edram_mode(EdramMode::kColorDepth);
  VgtDrawInitiator tri_init{};
  tri_init.set_prim_type(PrimitiveType::kTriangleList);
  tri_init.set_source_select(IndexSource::kAutoIndex);

  std::vector<std::uint32_t> cmds;
  auto push = [&](std::initializer_list<std::uint32_t> words) {
    cmds.insert(cmds.end(), words.begin(), words.end());
  };

  push({Pm4MakeType0Header(RegIndex(Register::kRbModeControl), 1U), draw_mode.raw});

  // 1. PM4_SET_BIN_MASK & PM4_SET_BIN_SELECT use LO in word 0, HI in word 1 (matching
  //    kSetBinMaskLo/Hi and kDrawIndxBin).
  push({Pm4MakeType3Header(Pm4Opcode::kSetBinMask, 2U), 0x11223344U, 0x55667788U});
  push({Pm4MakeType3Header(Pm4Opcode::kSetBinSelect, 2U), 0x00000010U, 0x00000000U});
  // Verify DRAW_INDX_BIN with matching low bit (0x10, 0x0) executes and disjoint high bit skips.
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndxBin, 4U), 0U,
        (3U << 16U) | static_cast<std::uint32_t>(PrimitiveType::kTriangleList), 0x00000010U, 0U});
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndxBin, 4U), 0U,
        (6U << 16U) | static_cast<std::uint32_t>(PrimitiveType::kTriangleList), 0U, 0x00000010U});

  // Switch bin_select to high bit 36 (lo=0, hi=0x10) and verify DRAW_INDX_2_BIN matches high word.
  push({Pm4MakeType3Header(Pm4Opcode::kSetBinSelect, 2U), 0x00000000U, 0x00000010U});
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2Bin, 3U),
        (9U << 16U) | static_cast<std::uint32_t>(PrimitiveType::kTriangleList), 0U, 0x00000010U});
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2Bin, 3U),
        (12U << 16U) | static_cast<std::uint32_t>(PrimitiveType::kTriangleList), 0x00000010U, 0U});

  // Restore all-ones bin_mask & bin_select for predication gating tests.
  push({Pm4MakeType3Header(Pm4Opcode::kSetBinMask, 2U), 0xFFFFFFFFU, 0xFFFFFFFFU});
  push({Pm4MakeType3Header(Pm4Opcode::kSetBinSelect, 2U), 0xFFFFFFFFU, 0xFFFFFFFFU});

  // 2. Active PM4_SET_PREDICATION (predication_skip_ == true):
  //    ONLY draws with Type-3 predicate bit == 1 are skipped; predicate == 0 draws MUST execute!
  push({Pm4MakeType3Header(Pm4Opcode::kSetPredication, 2U), pred_phys,
        Pm4MakePredicationControl(Pm4PredicationOp::kZPass, /*draw_visible=*/true, false)});
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx, 3U, /*predicate=*/true), 0U, tri_init.raw,
        15U});  // skipped
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx, 3U, /*predicate=*/false), 0U, tri_init.raw,
        18U});  // executes!
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 2U, /*predicate=*/true), tri_init.raw,
        21U});  // skipped
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 2U, /*predicate=*/false), tri_init.raw,
        24U});  // executes!
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndxBin, 4U, /*predicate=*/true), 0U,
        (27U << 16U) | static_cast<std::uint32_t>(PrimitiveType::kTriangleList), 1U,
        0U});  // skipped
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndxBin, 4U, /*predicate=*/false), 0U,
        (30U << 16U) | static_cast<std::uint32_t>(PrimitiveType::kTriangleList), 1U,
        0U});  // executes!
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2Bin, 3U, /*predicate=*/true),
        (33U << 16U) | static_cast<std::uint32_t>(PrimitiveType::kTriangleList), 1U,
        0U});  // skipped
  push({Pm4MakeType3Header(Pm4Opcode::kDrawIndx2Bin, 3U, /*predicate=*/false),
        (36U << 16U) | static_cast<std::uint32_t>(PrimitiveType::kTriangleList), 1U,
        0U});  // executes!

  // Final check of SET_BIN_MASK / SET_BIN_SELECT exact 64-bit values (LO in word 0, HI in word 1).
  push({Pm4MakeType3Header(Pm4Opcode::kSetBinMask, 2U), 0x89ABCDEFU, 0x01234567U});
  push({Pm4MakeType3Header(Pm4Opcode::kSetBinSelect, 2U), 0xFEDCBA98U, 0x76543210U});

  WriteBufferWords(mem, ib_addr, cmds);
  REQUIRE(cp.ExecuteIndirectBuffer(ib_addr, static_cast<std::uint32_t>(cmds.size())));

  CHECK(cp.bin_mask() == 0x0123456789ABCDEFULL);
  CHECK(cp.bin_select() == 0x76543210FEDCBA98ULL);

  const auto draws = backend.Draws();
  REQUIRE(draws.size() == 6U);
  CHECK(draws[0].index_count == 3U);   // DRAW_INDX_BIN low match
  CHECK(draws[1].index_count == 9U);   // DRAW_INDX_2_BIN high match
  CHECK(draws[2].index_count == 18U);  // unpredicated DRAW_INDX
  CHECK(draws[3].index_count == 24U);  // unpredicated DRAW_INDX_2
  CHECK(draws[4].index_count == 30U);  // unpredicated DRAW_INDX_BIN
  CHECK(draws[5].index_count == 36U);  // unpredicated DRAW_INDX_2_BIN

  const CommandProcessorStats stats = cp.Stats();
  CHECK(stats.draws_dispatched == 6U);
  CHECK(stats.bin_predicated_draws_skipped == 6U);
  CHECK(stats.predicated_packets_skipped == 6U);
}

TEST_CASE("Sprint 14 P1-GPU-10: PM4_EVENT_WRITE_EXT 2-word gates 8B write strictly on event 0x1A",
          "[gpu][pm4][p1_gpu_10]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  RecordingCommandBackend backend;
  CommandProcessor cp(&mem, &backend);

  // Configure a deterministic 1280x720 viewport [100..740) x [40..400).
  cp.register_file().WriteFloat(Register::kPaClVportXScale, 320.0F);
  cp.register_file().WriteFloat(Register::kPaClVportXOffset, 420.0F);
  cp.register_file().WriteFloat(Register::kPaClVportYScale, -180.0F);
  cp.register_file().WriteFloat(Register::kPaClVportYOffset, 220.0F);

  constexpr std::uint32_t k_ib_addr = 0xA0640000U;
  constexpr std::uint32_t k_extent_phys = 0x00650000U;
  constexpr std::uint32_t k_other_phys = 0x00650020U;
  constexpr std::uint32_t k_sentinel0 = 0xDEADBEEFU;
  constexpr std::uint32_t k_sentinel1 = 0xCAFEBABEU;

  // Pre-fill both 8-byte slots with recognizable sentinel bytes.
  auto write_be_u32 = [&](std::uint32_t phys, std::uint32_t val) {
    const std::uint32_t be = std::byteswap(val);
    std::memcpy(mem.TranslatePhysical(phys), &be, sizeof(be));
  };
  auto read_raw_u32 = [&](std::uint32_t phys) -> std::uint32_t {
    std::uint32_t raw = 0U;
    std::memcpy(&raw, mem.TranslatePhysical(phys), sizeof(raw));
    return raw;
  };
  write_be_u32(k_extent_phys + 0U, k_sentinel0);
  write_be_u32(k_extent_phys + 4U, k_sentinel1);
  write_be_u32(k_other_phys + 0U, k_sentinel0);
  write_be_u32(k_other_phys + 4U, k_sentinel1);

  std::vector<std::uint32_t> cmds;
  // 1. Non-0x1A 2-word PM4_EVENT_WRITE_EXT (e.g., 0x04 CACHE_FLUSH_TS & 0x15 VS_DEALLOC):
  //    MUST update VGT_EVENT_INITIATOR + notify OnEventWrite, and MUST NOT touch guest RAM!
  cmds.push_back(Pm4MakeType3Header(Pm4Opcode::kEventWriteExt, 2U));
  cmds.push_back(0x04U);
  cmds.push_back(k_other_phys | static_cast<std::uint32_t>(Endian::k8in16));

  cmds.push_back(Pm4MakeType3Header(Pm4Opcode::kEventWriteExt, 2U));
  cmds.push_back(0x15U);
  cmds.push_back(k_other_phys | static_cast<std::uint32_t>(Endian::k8in32));

  // 2. Authentic 0x1A (SCREEN_EXTENT_REPORT) 2-word PM4_EVENT_WRITE_EXT:
  //    MUST write [max_x<<16|min_x, max_y<<16|min_y] with requested endianness.
  cmds.push_back(Pm4MakeType3Header(Pm4Opcode::kEventWriteExt, 2U));
  cmds.push_back(0x1AU);
  cmds.push_back(k_extent_phys | static_cast<std::uint32_t>(Endian::k8in16));

  WriteBufferWords(mem, k_ib_addr, cmds);
  REQUIRE(cp.ExecuteIndirectBuffer(k_ib_addr, static_cast<std::uint32_t>(cmds.size())));

  // Non-0x1A target memory MUST remain completely untouched.
  CHECK(std::byteswap(read_raw_u32(k_other_phys + 0U)) == k_sentinel0);
  CHECK(std::byteswap(read_raw_u32(k_other_phys + 4U)) == k_sentinel1);

  // 0x1A target memory MUST contain viewport extents [min_x=100, max_x=740, min_y=40, max_y=400].
  const std::uint32_t word0 = GpuEndianSwap32(read_raw_u32(k_extent_phys + 0U), Endian::k8in16);
  const std::uint32_t word1 = GpuEndianSwap32(read_raw_u32(k_extent_phys + 4U), Endian::k8in16);
  CHECK((word0 & 0xFFFFU) == 100U);
  CHECK(((word0 >> 16U) & 0xFFFFU) == 740U);
  CHECK((word1 & 0xFFFFU) == 40U);
  CHECK(((word1 >> 16U) & 0xFFFFU) == 400U);

  // Backend received all 3 event notifications in order and register reflects the last event.
  const auto events = backend.Events();
  REQUIRE(events.size() == 3U);
  CHECK(events[0] == 0x04U);
  CHECK(events[1] == 0x15U);
  CHECK(events[2] == 0x1AU);
  CHECK(cp.register_file().Read(Register::kVgtEventInitiator) == 0x1AU);

  // Verify lock-free atomic stats reflect execution and ResetStats() zeroes cleanly.
  const CommandProcessorStats s = cp.Stats();
  CHECK(s.indirect_buffers_executed == 1U);
  CHECK(s.packets_processed == 3U);
  cp.ResetStats();
  CHECK(cp.Stats() == CommandProcessorStats{});
}

TEST_CASE(
    "Sprint 15: Xenos VGT_HOS registers (0x2284..0x2288), MajorMode::kImplicit patch prim "
    "normalization (0x10..0x12), and screen-space kCopy resolve rect clipping & predication",
    "[gpu][common][pm4][sprint15]") {
  SECTION("Authentic ATI Xenos R500 HOS register addresses and dirty flags") {
    CHECK(RegIndex(Register::kVgtOutputPathCntl) == 0x2284U);
    CHECK(RegIndex(Register::kVgtHosCntl) == 0x2285U);
    CHECK(RegIndex(Register::kVgtHosMaxTessLevel) == 0x2286U);
    CHECK(RegIndex(Register::kVgtHosMinTessLevel) == 0x2287U);
    CHECK(RegIndex(Register::kVgtHosReuseDepth) == 0x2288U);
    CHECK(RegisterName(0x2284U) == "VGT_OUTPUT_PATH_CNTL");
    CHECK(RegisterName(0x2285U) == "VGT_HOS_CNTL");
    CHECK(RegisterName(0x2286U) == "VGT_HOS_MAX_TESS_LEVEL");
    CHECK(RegisterName(0x2287U) == "VGT_HOS_MIN_TESS_LEVEL");
    CHECK(RegisterName(0x2288U) == "VGT_HOS_REUSE_DEPTH");
    CHECK(ClassifyRegisterDirtyFlag(0x2284U) == RegisterDirtyFlag::kDraw);
    CHECK(ClassifyRegisterDirtyFlag(0x2285U) == RegisterDirtyFlag::kDraw);
    CHECK(ClassifyRegisterDirtyFlag(0x2286U) == RegisterDirtyFlag::kDraw);
    CHECK(ClassifyRegisterDirtyFlag(0x2287U) == RegisterDirtyFlag::kDraw);
    CHECK(ClassifyRegisterDirtyFlag(0x2288U) == RegisterDirtyFlag::kDraw);
  }

  SECTION(
      "MajorMode::kImplicit 0x10..0x12 normalizes to Line/Triangle/QuadPatch while kExplicit "
      "stays k2DCopyRectListV0..V2") {
    xello::memory::Memory mem;
    REQUIRE(mem.Initialize());
    RecordingCommandBackend backend;
    CommandProcessor cp(&mem, &backend);

    auto append_pkt = [](std::vector<std::uint32_t>& out, std::uint32_t hdr,
                         std::initializer_list<std::uint32_t> payload) {
      out.push_back(hdr);
      out.insert(out.end(), payload.begin(), payload.end());
    };
    auto make_init = [](std::uint32_t raw_prim, MajorMode mode, std::uint32_t count) {
      VgtDrawInitiator init{};
      init.set_prim_type(static_cast<PrimitiveType>(raw_prim));
      init.set_source_select(IndexSource::kAutoIndex);
      init.set_major_mode(mode);
      init.set_num_indices(count);
      return init.raw;
    };

    std::vector<std::uint32_t> ib;
    // Implicit 0x10/0x11/0x12 via PM4_DRAW_INDX & PM4_DRAW_INDX_2 -> Line/Triangle/QuadPatch.
    append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kDrawIndx, 2U),
               {0U, make_init(0x10U, MajorMode::kImplicit, 4U)});
    append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kDrawIndx, 2U),
               {0U, make_init(0x11U, MajorMode::kImplicit, 8U)});
    append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kDrawIndx, 2U),
               {0U, make_init(0x12U, MajorMode::kImplicit, 1024U)});
    append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 1U),
               {make_init(0x12U, MajorMode::kImplicit, 16U)});
    // Explicit 0x10/0x11/0x12 MUST preserve k2DCopyRectListV0..V2.
    append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 1U),
               {make_init(0x10U, MajorMode::kExplicit, 3U)});
    append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 1U),
               {make_init(0x11U, MajorMode::kExplicit, 3U)});
    append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 1U),
               {make_init(0x12U, MajorMode::kExplicit, 3U)});
    // Legacy synthetic 0x19 kQuadPatch still passes through cleanly.
    append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 1U),
               {make_init(0x19U, MajorMode::kImplicit, 4U)});

    constexpr std::uint32_t k_ib_addr = 0xA0100000U;
    WriteBufferWords(mem, k_ib_addr, ib);
    REQUIRE(cp.ExecuteIndirectBuffer(k_ib_addr, static_cast<std::uint32_t>(ib.size())));

    const auto draws = backend.Draws();
    REQUIRE(draws.size() == 8U);
    CHECK(draws[0].primitive_type == PrimitiveType::kLinePatch);
    CHECK(draws[1].primitive_type == PrimitiveType::kTrianglePatch);
    CHECK(draws[2].primitive_type == PrimitiveType::kQuadPatch);
    CHECK(draws[2].index_count == 1024U);
    CHECK(draws[3].primitive_type == PrimitiveType::kQuadPatch);
    CHECK(draws[4].primitive_type == PrimitiveType::k2DCopyRectListV0);
    CHECK(draws[5].primitive_type == PrimitiveType::k2DCopyRectListV1);
    CHECK(draws[6].primitive_type == PrimitiveType::k2DCopyRectListV2);
    CHECK(draws[7].primitive_type == PrimitiveType::kQuadPatch);
  }

  SECTION(
      "3-tile predicated tiling screen-space kCopy resolve culls out-of-tile rects and honors "
      "PM4_SET_PREDICATION") {
    xello::memory::Memory mem;
    REQUIRE(mem.Initialize());
    RecordingCommandBackend backend;
    CommandProcessor cp(&mem, &backend);

    auto append_pkt = [](std::vector<std::uint32_t>& out, std::uint32_t hdr,
                         std::initializer_list<std::uint32_t> payload) {
      out.push_back(hdr);
      out.insert(out.end(), payload.begin(), payload.end());
    };
    auto write_phys_words = [&](std::uint32_t phys, std::span<const std::uint32_t> words,
                                Endian endian) {
      auto* dst = mem.TranslatePhysical(phys);
      for (std::size_t i = 0U; i < words.size(); ++i) {
        const std::uint32_t raw = GpuEndianSwap32(words[i], endian);
        std::memcpy(dst + (i * sizeof(std::uint32_t)), &raw, sizeof(raw));
      }
    };

    // Authentic 15-dword XDK resolve VS (0x5FD527A90D470A3F):
    //   vfetch_full r0.xy11, r0.x, vf0 fmt=FMT_32_32_FLOAT stride=2 offset=0; max oPos, r0, r0.
    constexpr std::array<std::uint32_t, 15U> k_xdk_resolve_vs = {{
        0x10011002U,
        0x00001200U,
        0xC4000000U,
        0x00000000U,
        0x1003C200U,
        0x22000000U,
        0x00080000U,
        0x00253B48U,
        0x00000002U,
        0xC80F803EU,
        0x00000000U,
        0xE2000000U,
        0x00000000U,
        0x00000000U,
        0x00000000U,
    }};
    constexpr std::uint32_t k_vs_phys = 0x00110000U;
    constexpr std::uint32_t k_vb0_phys = 0x00120000U;
    constexpr std::uint32_t k_vb1_phys = 0x00120100U;
    constexpr std::uint32_t k_vb2_phys = 0x00120200U;
    constexpr std::uint32_t k_vb_ogl_phys = 0x00120300U;
    write_phys_words(k_vs_phys, k_xdk_resolve_vs, Endian::k8in32);

    auto write_rect_vb = [&](std::uint32_t phys, float x0, float y0, float x1, float y1) {
      const std::array<std::uint32_t, 6U> verts = {{
          std::bit_cast<std::uint32_t>(x0),
          std::bit_cast<std::uint32_t>(y0),
          std::bit_cast<std::uint32_t>(x1),
          std::bit_cast<std::uint32_t>(y0),
          std::bit_cast<std::uint32_t>(x1),
          std::bit_cast<std::uint32_t>(y1),
      }};
      write_phys_words(phys, verts, Endian::k8in32);
    };
    // 3 horizontal strips for 1280x720 (D3D pixel center -0.5 offset): [0..256), [256..512),
    // [512..720).
    write_rect_vb(k_vb0_phys, -0.5F, -0.5F, 1279.5F, 255.5F);
    write_rect_vb(k_vb1_phys, -0.5F, 255.5F, 1279.5F, 511.5F);
    write_rect_vb(k_vb2_phys, -0.5F, 511.5F, 1279.5F, 719.5F);
    write_rect_vb(k_vb_ogl_phys, 0.0F, 0.0F, 320.0F, 192.0F);

    auto make_vfc0 = [](std::uint32_t phys) -> std::array<std::uint32_t, 2U> {
      return {(phys & ~0x3U) | 3U, (6U << 2U) | static_cast<std::uint32_t>(Endian::k8in32)};
    };
    auto make_resolve_draw = []() {
      VgtDrawInitiator init{};
      init.set_prim_type(PrimitiveType::kRectangleList);
      init.set_source_select(IndexSource::kAutoIndex);
      init.set_num_indices(3U);
      return init.raw;
    };

    std::vector<std::uint32_t> ib;
    // Load XDK resolve VS into instruction memory (PM4_IM_LOAD payload: addr|shader_type,
    // (start_dwords << 16) | size_dwords).
    append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kImLoad, 2U),
               {k_vs_phys | 0U, static_cast<std::uint32_t>(k_xdk_resolve_vs.size())});

    RbModeControl copy_mc{};
    copy_mc.set_edram_mode(EdramMode::kCopy);
    RbCopyControl copy_ctrl{};
    copy_ctrl.set_color_clear_enable(true);
    copy_ctrl.set_depth_clear_enable(true);
    PaSuScModeCntl su_mode{};
    su_mode.set_vtx_window_offset_enable(true);

    append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kRbModeControl), 1U), {copy_mc.raw});
    append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kRbCopyControl), 1U), {copy_ctrl.raw});
    append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaClVteCntl), 1U), {0x00000300U});
    append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaSuVtxCntl), 1U), {0x00000004U});
    append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaSuScModeCntl), 1U), {su_mode.raw});
    append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaScScreenScissorTl), 2U),
               {0U, (8192U << 16U) | 8192U});

    struct TileSpec {
      std::int32_t woff_y;
      std::uint32_t top;
      std::uint32_t bottom;
      std::uint32_t dest_phys;
    };
    const std::array<TileSpec, 3U> tiles = {{
        {.woff_y = 0, .top = 0U, .bottom = 256U, .dest_phys = 0x16299000U},
        {.woff_y = -256, .top = 256U, .bottom = 512U, .dest_phys = 0x163D9000U},
        {.woff_y = -512, .top = 512U, .bottom = 720U, .dest_phys = 0x16519000U},
    }};
    const std::array<std::uint32_t, 3U> vbs = {{k_vb0_phys, k_vb1_phys, k_vb2_phys}};

    // Replay all 3 resolve rects inside every tile pass (9 resolve draws -> exactly 3 survive!).
    for (const TileSpec& tile : tiles) {
      PaScWindowOffset woff{};
      woff.set_window_x_offset(0);
      woff.set_window_y_offset(tile.woff_y);
      append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaScWindowOffset), 1U), {woff.raw});
      append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaScWindowScissorTl), 2U),
                 {(tile.top << 16U) | 0U, (tile.bottom << 16U) | 1280U});
      append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kRbCopyDestBase), 1U), {tile.dest_phys});
      for (const std::uint32_t vb : vbs) {
        const auto fc = make_vfc0(vb);
        append_pkt(ib, Pm4MakeType0Header(fetch_const_base, 2U), {fc[0], fc[1]});
        append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 1U), {make_resolve_draw()});
      }
    }

    // Also test OGL pixel center (PA_SU_VTX_CNTL = 0x5) with integer (0..320, 0..192) rect.
    append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaScWindowOffset), 1U), {0U});
    append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaSuVtxCntl), 1U), {0x00000005U});
    append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaScWindowScissorTl), 2U),
               {0U, (192U << 16U) | 320U});
    append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kRbCopyDestBase), 1U), {0x17279000U});
    {
      const auto fc = make_vfc0(k_vb_ogl_phys);
      append_pkt(ib, Pm4MakeType0Header(fetch_const_base, 2U), {fc[0], fc[1]});
      append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 1U), {make_resolve_draw()});
    }

    // Synthetic NDC resolve (PA_CL_VTE_CNTL = 0x43F) passes through untouched even with stale vf0.
    append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaClVteCntl), 1U), {0x0000043FU});
    append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaScWindowScissorTl), 2U),
               {0U, (64U << 16U) | 64U});
    append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kRbCopyDestBase), 1U), {0x17300000U});
    append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 1U), {make_resolve_draw()});

    // Predicated kCopy resolve MUST be skipped when PM4_SET_PREDICATION is active-skip.
    constexpr std::uint32_t k_pred_mem_phys = 0x00120400U;
    write_phys_words(k_pred_mem_phys, std::array<std::uint32_t, 2U>{0U, 0U}, Endian::kNone);
    append_pkt(
        ib, Pm4MakeType3Header(Pm4Opcode::kSetPredication, 2U),
        {k_pred_mem_phys, Pm4MakePredicationControl(Pm4PredicationOp::kBool, /*draw_visible=*/true,
                                                    /*continue_predication=*/false)});
    append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kRbCopyDestBase), 1U), {0x17400000U});
    append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 1U, /*predicate=*/true),
               {make_resolve_draw()});

    constexpr std::uint32_t k_ib_addr = 0xA0130000U;
    WriteBufferWords(mem, k_ib_addr, ib);
    REQUIRE(cp.ExecuteIndirectBuffer(k_ib_addr, static_cast<std::uint32_t>(ib.size())));

    const auto resolves = backend.Resolves();
    REQUIRE(resolves.size() == 5U);
    CHECK(resolves[0].copy_dest_base_phys == 0x16299000U);
    CHECK(resolves[0].window_scissor.left == 0U);
    CHECK(resolves[0].window_scissor.top == 0U);
    CHECK(resolves[0].window_scissor.right == 1280U);
    CHECK(resolves[0].window_scissor.bottom == 256U);
    CHECK(resolves[0].window_scissor.window_offset_disable);

    CHECK(resolves[1].copy_dest_base_phys == 0x163D9000U);
    CHECK(resolves[1].window_scissor.top == 0U);
    CHECK(resolves[1].window_scissor.bottom == 256U);
    CHECK(resolves[1].window_scissor.window_offset_disable);

    CHECK(resolves[2].copy_dest_base_phys == 0x16519000U);
    CHECK(resolves[2].window_scissor.top == 0U);
    CHECK(resolves[2].window_scissor.bottom == 208U);
    CHECK(resolves[2].window_scissor.window_offset_disable);

    CHECK(resolves[3].copy_dest_base_phys == 0x17279000U);
    CHECK(resolves[3].window_scissor.right == 320U);
    CHECK(resolves[3].window_scissor.bottom == 192U);

    CHECK(resolves[4].copy_dest_base_phys == 0x17300000U);
    CHECK(resolves[4].window_scissor.right == 64U);
    CHECK(resolves[4].window_scissor.bottom == 64U);
    CHECK_FALSE(resolves[4].window_scissor.window_offset_disable);
  }
}

TEST_CASE(
    "Sprint 16: passthrough resolve FMT_32_32_32_32_FLOAT (0x26), >192-vert multi-rect resolve, "
    "horizontal tile offset, and viewport-bypass SCREEN_EXTENT_REPORT",
    "[gpu][pm4][sprint16]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  RecordingCommandBackend backend;
  CommandProcessor cp(&mem, &backend);

  auto append_pkt = [](std::vector<std::uint32_t>& out, std::uint32_t hdr,
                       std::initializer_list<std::uint32_t> payload) {
    out.push_back(hdr);
    out.insert(out.end(), payload.begin(), payload.end());
  };
  auto write_phys_words = [&](std::uint32_t phys, std::span<const std::uint32_t> words,
                              Endian endian) {
    auto* dst = mem.TranslatePhysical(phys);
    for (std::size_t i = 0U; i < words.size(); ++i) {
      const std::uint32_t raw = GpuEndianSwap32(words[i], endian);
      std::memcpy(dst + (i * sizeof(std::uint32_t)), &raw, sizeof(raw));
    }
  };

  // Raw XDK resolve VS with FMT_32_32_32_32_FLOAT (0x26, stride=4) vs invalid INT format (0x22).
  constexpr std::array<std::uint32_t, 15U> k_xdk_resolve_vs_fmt26 = {{
      0x10011002U,
      0x00001200U,
      0xC4000000U,
      0x00000000U,
      0x1003C200U,
      0x22000000U,
      0x00080000U,
      0x00263B48U,  // fmt = 0x26 (FMT_32_32_32_32_FLOAT), dst_swiz = .xy11
      0x00000004U,  // stride = 4 dwords
      0xC80F803EU,
      0x00000000U,
      0xE2000000U,
      0x00000000U,
      0x00000000U,
      0x00000000U,
  }};
  constexpr std::array<std::uint32_t, 15U> k_xdk_resolve_vs_fmt22 = {{
      0x10011002U,
      0x00001200U,
      0xC4000000U,
      0x00000000U,
      0x1003C200U,
      0x22000000U,
      0x00080000U,
      0x00223B48U,  // fmt = 0x22 (FMT_32_32 INT -> must NOT be decoded as float32 XY)
      0x00000002U,
      0xC80F803EU,
      0x00000000U,
      0xE2000000U,
      0x00000000U,
      0x00000000U,
      0x00000000U,
  }};

  constexpr std::uint32_t k_vs26_phys = 0x00140000U;
  constexpr std::uint32_t k_vs22_phys = 0x00140100U;
  constexpr std::uint32_t k_vb_float4_phys = 0x00141000U;
  constexpr std::uint32_t k_vb_horiz0_phys = 0x00142000U;
  constexpr std::uint32_t k_vb_horiz1_phys = 0x00142100U;
  constexpr std::uint32_t k_vb_many_phys = 0x00150000U;
  constexpr std::uint32_t k_extent_phys = 0x00143000U;
  write_phys_words(k_vs26_phys, k_xdk_resolve_vs_fmt26, Endian::k8in32);
  write_phys_words(k_vs22_phys, k_xdk_resolve_vs_fmt22, Endian::k8in32);

  auto write_float4_rect = [&](std::uint32_t phys, float x0, float y0, float x1, float y1) {
    const std::array<std::uint32_t, 12U> verts = {{
        std::bit_cast<std::uint32_t>(x0),
        std::bit_cast<std::uint32_t>(y0),
        0U,
        std::bit_cast<std::uint32_t>(1.0F),
        std::bit_cast<std::uint32_t>(x1),
        std::bit_cast<std::uint32_t>(y0),
        0U,
        std::bit_cast<std::uint32_t>(1.0F),
        std::bit_cast<std::uint32_t>(x1),
        std::bit_cast<std::uint32_t>(y1),
        0U,
        std::bit_cast<std::uint32_t>(1.0F),
    }};
    write_phys_words(phys, verts, Endian::k8in32);
  };
  write_float4_rect(k_vb_float4_phys, -0.5F, -0.5F, 319.5F, 159.5F);
  // Horizontal multi-tile rects: Tile 0 [0, 240), Tile 1 [240, 480).
  write_float4_rect(k_vb_horiz0_phys, -0.5F, -0.5F, 239.5F, 255.5F);
  write_float4_rect(k_vb_horiz1_phys, 239.5F, -0.5F, 479.5F, 255.5F);

  // 80 rects = 240 verts (> old 192-vert cap), where rect #79 reaches (1024, 512).
  {
    std::vector<std::uint32_t> many_verts;
    many_verts.reserve(80U * 12U);
    for (std::uint32_t r = 0U; r < 80U; ++r) {
      const float x0 = (r < 79U) ? -0.5F : 511.5F;
      const float y0 = (r < 79U) ? -0.5F : 255.5F;
      const float x1 = (r < 79U) ? 63.5F : 1023.5F;
      const float y1 = (r < 79U) ? 63.5F : 511.5F;
      const std::array<std::uint32_t, 12U> rv = {{
          std::bit_cast<std::uint32_t>(x0),
          std::bit_cast<std::uint32_t>(y0),
          0U,
          std::bit_cast<std::uint32_t>(1.0F),
          std::bit_cast<std::uint32_t>(x1),
          std::bit_cast<std::uint32_t>(y0),
          0U,
          std::bit_cast<std::uint32_t>(1.0F),
          std::bit_cast<std::uint32_t>(x1),
          std::bit_cast<std::uint32_t>(y1),
          0U,
          std::bit_cast<std::uint32_t>(1.0F),
      }};
      many_verts.insert(many_verts.end(), rv.begin(), rv.end());
    }
    write_phys_words(k_vb_many_phys, many_verts, Endian::k8in32);
  }

  auto make_vfc0 = [](std::uint32_t phys,
                      std::uint32_t size_dwords) -> std::array<std::uint32_t, 2U> {
    return {(phys & ~0x3U) | 3U, (size_dwords << 2U) | static_cast<std::uint32_t>(Endian::k8in32)};
  };
  auto make_resolve_draw = [](std::uint32_t count) {
    VgtDrawInitiator init{};
    init.set_prim_type(PrimitiveType::kRectangleList);
    init.set_source_select(IndexSource::kAutoIndex);
    init.set_num_indices(count);
    return init.raw;
  };

  const std::uint32_t fetch_const_base = RegIndex(Register::kSqFetchConstBase);
  RbModeControl copy_mc{};
  copy_mc.set_edram_mode(EdramMode::kCopy);
  RbCopyControl copy_ctrl{};
  copy_ctrl.set_color_clear_enable(true);
  PaSuScModeCntl su_mode{};
  su_mode.set_vtx_window_offset_enable(true);

  std::vector<std::uint32_t> ib;
  append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kRbModeControl), 1U), {copy_mc.raw});
  append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kRbCopyControl), 1U), {copy_ctrl.raw});
  append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaClVteCntl), 1U), {0x00000300U});
  append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaSuVtxCntl), 1U), {0x00000004U});
  append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaSuScModeCntl), 1U), {su_mode.raw});
  append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaScScreenScissorTl), 2U),
             {0U, (8192U << 16U) | 8192U});

  // 1. FMT_32_32_32_32_FLOAT (0x26) clips tightly to [0, 0, 320, 160].
  append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kImLoad, 2U),
             {k_vs26_phys | 0U, static_cast<std::uint32_t>(k_xdk_resolve_vs_fmt26.size())});
  append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaScWindowOffset), 1U), {0U});
  append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaScWindowScissorTl), 2U),
             {0U, (720U << 16U) | 1280U});
  append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kRbCopyDestBase), 1U), {0x18100000U});
  {
    const auto fc = make_vfc0(k_vb_float4_phys, 12U);
    append_pkt(ib, Pm4MakeType0Header(fetch_const_base, 2U), {fc[0], fc[1]});
    append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 1U), {make_resolve_draw(3U)});
  }

  // 2. 240-vert (80-rect) multi-rect resolve includes rect #79 at [512..1024, 256..512].
  append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kRbCopyDestBase), 1U), {0x18200000U});
  {
    const auto fc = make_vfc0(k_vb_many_phys, 80U * 12U);
    append_pkt(ib, Pm4MakeType0Header(fetch_const_base, 2U), {fc[0], fc[1]});
    append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 1U), {make_resolve_draw(240U)});
  }

  // 3. >3072-vert resolve falls back safely unclipped instead of truncating rects beyond the cap.
  append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kRbCopyDestBase), 1U), {0x18250000U});
  append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 1U), {make_resolve_draw(3075U)});

  // 4. Horizontal predicated tiling: Tile 1 woff_x = -240, wsc = [240, 0, 480, 256].
  //    Tile 0 rect [0, 240) is culled; Tile 1 rect [240, 480) clips to eDRAM-local [0, 0, 240,
  //    256].
  PaScWindowOffset woff_h{};
  woff_h.set_window_x_offset(-240);
  woff_h.set_window_y_offset(0);
  append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaScWindowOffset), 1U), {woff_h.raw});
  append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaScWindowScissorTl), 2U),
             {240U, (256U << 16U) | 480U});
  append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kRbCopyDestBase), 1U), {0x18300000U});
  {
    const auto fc0 = make_vfc0(k_vb_horiz0_phys, 12U);
    append_pkt(ib, Pm4MakeType0Header(fetch_const_base, 2U), {fc0[0], fc0[1]});
    append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 1U), {make_resolve_draw(3U)});
    const auto fc1 = make_vfc0(k_vb_horiz1_phys, 12U);
    append_pkt(ib, Pm4MakeType0Header(fetch_const_base, 2U), {fc1[0], fc1[1]});
    append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 1U), {make_resolve_draw(3U)});
  }

  // 5. FMT_32_32 INT (0x22) must be rejected by ExtractPassthroughResolveVFetch (passes unclipped).
  append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kImLoad, 2U),
             {k_vs22_phys | 0U, static_cast<std::uint32_t>(k_xdk_resolve_vs_fmt22.size())});
  append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaScWindowOffset), 1U), {0U});
  append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaScWindowScissorTl), 2U),
             {0U, (256U << 16U) | 512U});
  append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kRbCopyDestBase), 1U), {0x18400000U});
  {
    const auto fc = make_vfc0(k_vb_float4_phys, 12U);
    append_pkt(ib, Pm4MakeType0Header(fetch_const_base, 2U), {fc[0], fc[1]});
    append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kDrawIndx2, 1U), {make_resolve_draw(3U)});
  }

  // 6. SCREEN_EXTENT_REPORT (0x1A) under screen-space VTE=0x300 ignores stale 32x32 viewport and
  //    reports window scissor [0, 0, 1280, 720].
  append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaClVportXScale), 4U),
             {std::bit_cast<std::uint32_t>(16.0F), std::bit_cast<std::uint32_t>(16.0F),
              std::bit_cast<std::uint32_t>(-16.0F), std::bit_cast<std::uint32_t>(16.0F)});
  append_pkt(ib, Pm4MakeType0Header(RegIndex(Register::kPaScWindowScissorTl), 2U),
             {0U, (720U << 16U) | 1280U});
  append_pkt(ib, Pm4MakeType3Header(Pm4Opcode::kEventWriteExt, 2U),
             {0x1AU, k_extent_phys | static_cast<std::uint32_t>(Endian::k8in16)});

  constexpr std::uint32_t k_ib_addr = 0xA0160000U;
  WriteBufferWords(mem, k_ib_addr, ib);
  REQUIRE(cp.ExecuteIndirectBuffer(k_ib_addr, static_cast<std::uint32_t>(ib.size())));

  const auto resolves = backend.Resolves();
  REQUIRE(resolves.size() == 5U);
  // 1. FMT_32_32_32_32_FLOAT clipped tightly to [0, 0, 320, 160].
  CHECK(resolves[0].copy_dest_base_phys == 0x18100000U);
  CHECK(resolves[0].window_scissor.left == 0U);
  CHECK(resolves[0].window_scissor.top == 0U);
  CHECK(resolves[0].window_scissor.right == 320U);
  CHECK(resolves[0].window_scissor.bottom == 160U);
  CHECK(resolves[0].window_scissor.window_offset_disable);

  // 2. 240-vert multi-rect resolve includes rect #79 -> [0, 0, 1024, 512].
  CHECK(resolves[1].copy_dest_base_phys == 0x18200000U);
  CHECK(resolves[1].window_scissor.right == 1024U);
  CHECK(resolves[1].window_scissor.bottom == 512U);
  CHECK(resolves[1].window_scissor.window_offset_disable);

  // 3. >3072-vert resolve passes unclipped [0, 0, 1280, 720].
  CHECK(resolves[2].copy_dest_base_phys == 0x18250000U);
  CHECK(resolves[2].window_scissor.right == 1280U);
  CHECK(resolves[2].window_scissor.bottom == 720U);
  CHECK_FALSE(resolves[2].window_scissor.window_offset_disable);

  // 4. Horizontal Tile 1 survived and clipped to eDRAM-local [0, 0, 240, 256] (Tile 0 culled).
  CHECK(resolves[3].copy_dest_base_phys == 0x18300000U);
  CHECK(resolves[3].window_scissor.left == 0U);
  CHECK(resolves[3].window_scissor.right == 240U);
  CHECK(resolves[3].window_scissor.bottom == 256U);
  CHECK(resolves[3].window_scissor.window_offset_disable);

  // 5. FMT_32_32 INT (0x22) rejected -> unclipped [0, 0, 512, 256].
  CHECK(resolves[4].copy_dest_base_phys == 0x18400000U);
  CHECK(resolves[4].window_scissor.right == 512U);
  CHECK(resolves[4].window_scissor.bottom == 256U);
  CHECK_FALSE(resolves[4].window_scissor.window_offset_disable);

  // 6. SCREEN_EXTENT_REPORT under VTE=0x300 reported window scissor [0, 1280] x [0, 720].
  std::uint32_t raw0 = 0U;
  std::uint32_t raw1 = 0U;
  std::memcpy(&raw0, mem.TranslatePhysical(k_extent_phys + 0U), sizeof(raw0));
  std::memcpy(&raw1, mem.TranslatePhysical(k_extent_phys + 4U), sizeof(raw1));
  const std::uint32_t w0 = GpuEndianSwap32(raw0, Endian::k8in16);
  const std::uint32_t w1 = GpuEndianSwap32(raw1, Endian::k8in16);
  CHECK((w0 & 0xFFFFU) == 0U);
  CHECK(((w0 >> 16U) & 0xFFFFU) == 1280U);
  CHECK((w1 & 0xFFFFU) == 0U);
  CHECK(((w1 >> 16U) & 0xFFFFU) == 720U);
}

}  // namespace xello::gpu
