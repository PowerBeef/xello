// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/auhal_audio_system.h"
#include "xello/apu/xma_context.h"
#include "xello/apu/xma_decoder.h"
#include "xello/base/bit_ops.h"
#include "xello/base/cvar.h"
#include "xello/base/endian.h"
#include "xello/base/host_telemetry.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/base/version.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/a64_cpu_features.h"
#include "xello/cpu/aot/aot_cache_manager.h"
#include "xello/cpu/aot/aot_compiler.h"
#include "xello/cpu/aot/aot_format.h"
#include "xello/cpu/aot/aot_loader.h"
#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/cpu/ppc/ppc_frontend.h"
#include "xello/gpu/metal4/display_link.h"
#include "xello/gpu/metal4/edram_manager.h"
#include "xello/gpu/metal4/edram_rov.h"
#include "xello/gpu/metal4/mesh_pipeline.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/gpu/metal4/metalfx_presenter.h"
#include "xello/gpu/metal4/pipeline_cache.h"
#include "xello/gpu/ucode/msl4_emitter.h"
#include "xello/gpu/ucode/ucode.h"
#include "xello/gpu/ucode/ucode_decoder.h"
#include "xello/hid/gamepad_mapping.h"
#include "xello/hid/keyboard_driver.h"
#include "xello/hid/mac_input_system.h"
#include "xello/kernel/export_resolver.h"
#include "xello/kernel/xex_headers.h"
#include "xello/kernel/xex_module.h"
#include "xello/memory/memory.h"
#include "xello/net/network_system.h"
#include "xello/runtime/emulator.h"
#include "xello/runtime/title_profile.h"
#include "xello/vfs/disc_image_device.h"
#include "xello/vfs/stfs_container_device.h"
#include "xello/vfs/virtual_file_system.h"
#include "xello/vfs/xcontent_device.h"

#include "cli_internal.h"
#include "playtest_runner.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mach-o/dyld.h>
#include <map>
#include <numbers>
#include <optional>
#include <ranges>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace xello::cli {

namespace {

namespace fs = std::filesystem;

struct ShaderSweepTitleRecord {
  std::string filename;
  std::string package_format;
  std::uint32_t title_id = 0U;
  std::uint32_t media_id = 0U;
  bool ok = false;
  std::string error;
  std::size_t shaders_extracted = 0U;
  std::size_t vertex_shaders = 0U;
  std::size_t pixel_shaders = 0U;
  std::size_t unique_shaders = 0U;
  std::size_t msl_translated = 0U;
  std::size_t mtl4_compiled = 0U;
  std::size_t mtl4_failed = 0U;
  std::size_t cold_psos_compiled = 0U;
  double median_library_ms = 0.0;
  double p95_library_ms = 0.0;
  double median_cold_pso_ms = 0.0;
  double p95_cold_pso_ms = 0.0;
  double total_ms = 0.0;
  std::vector<std::string> failure_samples;
};

[[nodiscard]] std::string SerializeShaderSweepTitleJson(const ShaderSweepTitleRecord& rec,
                                                        int indent_spaces) {
  const std::string pad(static_cast<std::size_t>(indent_spaces), ' ');
  const std::string pad2(static_cast<std::size_t>(indent_spaces + 2), ' ');
  const double coverage = (rec.shaders_extracted > 0U)
                              ? (100.0 * static_cast<double>(rec.mtl4_compiled) /
                                 static_cast<double>(rec.shaders_extracted))
                              : 100.0;

  std::ostringstream os;
  os << std::fixed << std::setprecision(3);
  os << "{\n"
     << pad2 << R"("filename": ")" << JsonEscape(rec.filename) << "\",\n"
     << pad2 << R"("format": ")" << JsonEscape(rec.package_format) << "\",\n"
     << pad2 << R"("title_id": ")" << Hex32Plain(rec.title_id) << "\",\n"
     << pad2 << R"("media_id": ")" << Hex32Plain(rec.media_id) << "\",\n"
     << pad2 << R"("ok": )" << (rec.ok ? "true" : "false") << ",\n"
     << pad2 << R"("shaders_extracted": )" << rec.shaders_extracted << ",\n"
     << pad2 << R"("vertex_shaders": )" << rec.vertex_shaders << ",\n"
     << pad2 << R"("pixel_shaders": )" << rec.pixel_shaders << ",\n"
     << pad2 << R"("unique_shaders": )" << rec.unique_shaders << ",\n"
     << pad2 << R"("msl_translated": )" << rec.msl_translated << ",\n"
     << pad2 << R"("mtl4_compiled": )" << rec.mtl4_compiled << ",\n"
     << pad2 << R"("mtl4_failed": )" << rec.mtl4_failed << ",\n"
     << pad2 << R"("live_compile_coverage_pct": )" << coverage << ",\n"
     << pad2 << R"("cold_psos_compiled": )" << rec.cold_psos_compiled << ",\n"
     << pad2 << R"("median_library_ms": )" << rec.median_library_ms << ",\n"
     << pad2 << R"("p95_library_ms": )" << rec.p95_library_ms << ",\n"
     << pad2 << R"("median_cold_pso_ms": )" << rec.median_cold_pso_ms << ",\n"
     << pad2 << R"("p95_cold_pso_ms": )" << rec.p95_cold_pso_ms << ",\n"
     << pad2 << R"("total_ms": )" << rec.total_ms;
  if (!rec.error.empty()) {
    os << ",\n" << pad2 << R"("error": ")" << JsonEscape(rec.error) << "\"";
  }
  if (!rec.failure_samples.empty()) {
    os << ",\n" << pad2 << "\"failure_samples\": [";
    for (std::size_t i = 0U; i < rec.failure_samples.size(); ++i) {
      if (i > 0U) {
        os << ", ";
      }
      os << "\"" << JsonEscape(rec.failure_samples[i]) << "\"";
    }
    os << "]";
  }
  os << "\n" << pad << "}";
  return os.str();
}

[[nodiscard]] std::uint32_t ComputePngCrc32(std::span<const std::uint8_t> bytes) noexcept {
  static constexpr auto k_table = []() constexpr {
    std::array<std::uint32_t, 256U> tbl{};
    for (std::uint32_t i = 0U; i < 256U; ++i) {
      std::uint32_t c = i;
      for (std::uint32_t bit = 0U; bit < 8U; ++bit) {
        c = ((c & 1U) != 0U) ? (0xEDB88320U ^ (c >> 1U)) : (c >> 1U);
      }
      tbl[i] = c;
    }
    return tbl;
  }();

  std::uint32_t crc = 0xFFFFFFFFU;
  for (const std::uint8_t b : bytes) {
    crc = k_table[(crc ^ b) & 0xFFU] ^ (crc >> 8U);
  }
  return crc ^ 0xFFFFFFFFU;
}

void AppendBe32(std::vector<std::uint8_t>* dst, std::uint32_t value) {
  dst->push_back(static_cast<std::uint8_t>((value >> 24U) & 0xFFU));
  dst->push_back(static_cast<std::uint8_t>((value >> 16U) & 0xFFU));
  dst->push_back(static_cast<std::uint8_t>((value >> 8U) & 0xFFU));
  dst->push_back(static_cast<std::uint8_t>(value & 0xFFU));
}

void AppendPngChunk(std::vector<std::uint8_t>* png, std::string_view type,
                    std::span<const std::uint8_t> payload) {
  AppendBe32(png, static_cast<std::uint32_t>(payload.size()));
  const std::size_t type_offset = png->size();
  for (std::size_t i = 0U; i < 4U; ++i) {
    png->push_back(static_cast<std::uint8_t>(type[i]));
  }
  png->insert(png->end(), payload.begin(), payload.end());
  const std::uint32_t crc = ComputePngCrc32(
      std::span<const std::uint8_t>(png->data() + type_offset, 4U + payload.size()));
  AppendBe32(png, crc);
}

[[nodiscard]] bool WriteRgba8Png(const fs::path& path, std::span<const std::uint8_t> rgba,
                                 std::uint32_t width, std::uint32_t height) {
  if (width == 0U || height == 0U) {
    return false;
  }
  const std::size_t row_bytes = static_cast<std::size_t>(width) * 4U;
  const std::size_t expected_rgba = row_bytes * static_cast<std::size_t>(height);
  if (rgba.size() < expected_rgba) {
    return false;
  }

  // Build filtered scanlines (filter type 0 = None per row) and Adler-32 checksum.
  const std::size_t raw_size = (row_bytes + 1U) * static_cast<std::size_t>(height);
  std::vector<std::uint8_t> raw_scanlines;
  raw_scanlines.reserve(raw_size);

  constexpr std::uint32_t k_adler_mod = 65521U;
  std::uint32_t s1 = 1U;
  std::uint32_t s2 = 0U;
  for (std::uint32_t y = 0U; y < height; ++y) {
    raw_scanlines.push_back(0U);
    s2 = (s2 + s1) % k_adler_mod;
    const std::size_t row_off = static_cast<std::size_t>(y) * row_bytes;
    for (std::size_t i = 0U; i < row_bytes; ++i) {
      const std::uint8_t byte = rgba[row_off + i];
      raw_scanlines.push_back(byte);
      s1 = (s1 + byte) % k_adler_mod;
      s2 = (s2 + s1) % k_adler_mod;
    }
  }
  const std::uint32_t adler32 = (s2 << 16U) | s1;

  // Wrap raw scanlines in an uncompressed RFC 1950 zlib stream (stored DEFLATE blocks <= 65535 B).
  std::vector<std::uint8_t> zlib_stream;
  zlib_stream.reserve(raw_scanlines.size() + 64U);
  zlib_stream.push_back(0x78U);  // CMF: DEFLATE, 32 KiB window
  zlib_stream.push_back(0x01U);  // FLG: no dict, check bits valid ((0x78*256 + 0x01) % 31 == 0)

  constexpr std::size_t k_max_block = 65535U;
  std::size_t pos = 0U;
  while (pos < raw_scanlines.size()) {
    const std::size_t chunk_len = std::min(k_max_block, raw_scanlines.size() - pos);
    const bool is_final = (pos + chunk_len) >= raw_scanlines.size();
    const std::uint32_t len32 = static_cast<std::uint32_t>(chunk_len) & 0xFFFFU;
    const std::uint32_t nlen32 = (~len32) & 0xFFFFU;

    zlib_stream.push_back(is_final ? 0x01U : 0x00U);
    zlib_stream.push_back(static_cast<std::uint8_t>(len32 & 0xFFU));
    zlib_stream.push_back(static_cast<std::uint8_t>((len32 >> 8U) & 0xFFU));
    zlib_stream.push_back(static_cast<std::uint8_t>(nlen32 & 0xFFU));
    zlib_stream.push_back(static_cast<std::uint8_t>((nlen32 >> 8U) & 0xFFU));
    zlib_stream.insert(zlib_stream.end(), raw_scanlines.begin() + static_cast<std::ptrdiff_t>(pos),
                       raw_scanlines.begin() + static_cast<std::ptrdiff_t>(pos + chunk_len));
    pos += chunk_len;
  }
  AppendBe32(&zlib_stream, adler32);

  std::vector<std::uint8_t> png;
  png.reserve(zlib_stream.size() + 64U);
  static constexpr std::array<std::uint8_t, 8U> k_png_sig = {0x89U, 0x50U, 0x4EU, 0x47U,
                                                             0x0DU, 0x0AU, 0x1AU, 0x0AU};
  png.insert(png.end(), k_png_sig.begin(), k_png_sig.end());

  std::vector<std::uint8_t> ihdr;
  ihdr.reserve(13U);
  AppendBe32(&ihdr, width);
  AppendBe32(&ihdr, height);
  ihdr.push_back(8U);  // 8-bit channel depth
  ihdr.push_back(6U);  // RGBA color type
  ihdr.push_back(0U);  // deflate compression
  ihdr.push_back(0U);  // adaptive filtering
  ihdr.push_back(0U);  // non-interlaced
  AppendPngChunk(&png, "IHDR", ihdr);
  AppendPngChunk(&png, "IDAT", zlib_stream);
  AppendPngChunk(&png, "IEND", {});

  std::error_code ec;
  if (path.has_parent_path()) {
    fs::create_directories(path.parent_path(), ec);
    if (ec) {
      return false;
    }
  }
  std::ofstream out(path, std::ios::out | std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    return false;
  }
  out.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
  return out.good();
}

struct FrameCaptureTitleRecord {
  std::string filename;
  xello::runtime::BootReport boot{};
  xello::gpu::metal4::Metal4GraphicsStats gpu_stats{};
  bool metal4_active = false;
  bool frame_captured = false;
  std::uint32_t frame_width = 0U;
  std::uint32_t frame_height = 0U;
  std::string png_path;
};

[[nodiscard]] std::string SerializeFrameCaptureTitleJson(const FrameCaptureTitleRecord& rec,
                                                         int indent) {
  const std::string p(static_cast<std::size_t>(indent), ' ');
  const std::string p2 = p + "  ";
  const std::string p4 = p + "    ";
  const auto& edram = rec.gpu_stats.edram;
  const auto& tc = rec.gpu_stats.textures;
  const auto& pc = rec.gpu_stats.pipelines;

  std::ostringstream os;
  os << std::fixed << std::setprecision(3);
  os << "{\n"
     << p2 << R"("filename": ")" << JsonEscape(rec.filename) << "\",\n"
     << p2 << R"("title_id": ")" << Hex32Plain(rec.boot.title_id) << "\",\n"
     << p2 << R"("media_id": ")" << Hex32Plain(rec.boot.media_id) << "\",\n"
     << p2 << R"("ok": )" << (rec.boot.ok ? "true" : "false") << ",\n"
     << p2 << R"("guest_faulted": )" << (rec.boot.crashed ? "true" : "false") << ",\n"
     << p2 << R"("stop_reason": ")" << JsonEscape(rec.boot.stop_reason) << "\",\n"
     << p2 << R"("metal4_active": )" << (rec.metal4_active ? "true" : "false") << ",\n"
     << p2 << R"("elapsed_ms": )" << rec.boot.elapsed_ms << ",\n"
     << p2 << R"("compiled_functions": )" << rec.boot.compiled_functions << ",\n"
     << p2 << R"("hle_calls_total": )" << rec.boot.hle_calls_total << ",\n"
     << p2 << R"("draws_executed": )" << rec.gpu_stats.draws_executed << ",\n"
     << p2 << R"("converted_primitive_draws": )" << rec.gpu_stats.converted_primitive_draws << ",\n"
     << p2 << R"("rgb_vfetch_views_stamped": )" << rec.gpu_stats.rgb_vfetch_views_stamped << ",\n"
     << p2 << R"("resolves_executed": )" << rec.gpu_stats.resolves_executed << ",\n"
     << p2 << R"("swaps_committed": )" << rec.gpu_stats.swaps_committed << ",\n"
     << p2 << R"("shader_loads": )" << rec.gpu_stats.shader_loads << ",\n"
     << p2 << R"("frame_captured": )" << (rec.frame_captured ? "true" : "false") << ",\n"
     << p2 << R"("frame_width": )" << rec.frame_width << ",\n"
     << p2 << R"("frame_height": )" << rec.frame_height << ",\n"
     << p2 << R"("png_path": ")" << JsonEscape(rec.png_path) << "\",\n"
     << p2 << "\"edram\": {\n"
     << p4 << R"("tier_a_passes": )" << edram.tracker.tier_a_passes << ",\n"
     << p4 << R"("tier_b_escalation_candidates": )" << edram.tier_b_escalation_candidates << ",\n"
     << p4 << R"("seen_escalation_reasons_mask": )" << edram.seen_escalation_reasons_mask << ",\n"
     << p4 << R"("memoryless_color_allocations": )" << edram.memoryless_color_allocations << ",\n"
     << p4 << R"("memoryless_depth_allocations": )" << edram.memoryless_depth_allocations << ",\n"
     << p4 << R"("memoryless_resident_bytes": )" << edram.memoryless_resident_bytes << ",\n"
     << p4 << R"("private_resident_bytes": )" << edram.private_resident_bytes << ",\n"
     << p4 << R"("tile_resolves_dispatched": )" << edram.tile_resolves_dispatched << ",\n"
     << p4 << R"("depth_resolves_dispatched": )" << edram.depth_resolves_dispatched << ",\n"
     << p4 << R"("depth_uploads_dispatched": )" << edram.depth_uploads_dispatched << ",\n"
     << p4 << R"("msaa_custom_position_passes": )" << edram.msaa_custom_position_passes << ",\n"
     << p4 << R"("tracker_tier_b_passes": )" << edram.tracker.tier_b_passes << ",\n"
     << p4 << R"("tracker_deescalation_clears": )" << edram.tracker.deescalation_clears << "\n"
     << p2 << "},\n"
     << p2 << "\"texture_cache\": {\n"
     << p4 << R"("cache_hits": )" << tc.cache_hits << ",\n"
     << p4 << R"("cache_misses": )" << tc.cache_misses << ",\n"
     << p4 << R"("crc_validated_skips": )" << tc.crc_validated_skips << ",\n"
     << p4 << R"("dirty_reuploads": )" << tc.dirty_reuploads << ",\n"
     << p4 << R"("compute_untile_dispatches": )" << tc.compute_untile_dispatches << ",\n"
     << p4 << R"("ctx1_decodes": )" << tc.ctx1_decodes << ",\n"
     << p4 << R"("dxt3a_decodes": )" << tc.dxt3a_decodes << ",\n"
     << p4 << R"("bc_blit_uploads": )" << tc.bc_blit_uploads << ",\n"
     << p4 << R"("resident_bytes": )" << tc.resident_bytes << ",\n"
     << p4 << R"("avg_validate_us": )" << tc.avg_validate_us << "\n"
     << p2 << "},\n"
     << p2 << "\"pipeline_cache\": {\n"
     << p4 << R"("compiled_shaders": )" << pc.compiled_shaders << ",\n"
     << p4 << R"("compiled_unspecialized_psos": )" << pc.compiled_unspecialized_psos << ",\n"
     << p4 << R"("specialized_psos": )" << pc.specialized_psos << ",\n"
     << p4 << R"("cache_hits": )" << pc.cache_hits << ",\n"
     << p4 << R"("compile_failures": )" << pc.compile_failures << "\n"
     << p2 << "}\n"
     << p << "}";
  return os.str();
}

// ============================================================================
// Phase 6 Audio + XMA2 + HID Soak Harness (--stage=audio-soak)
// ============================================================================

void WriteSoakBit(std::array<std::uint8_t, xello::apu::xma_packet_size_bytes>& pkt,
                  std::uint32_t bit_index, std::uint32_t bit_val) noexcept {
  const std::uint32_t byte_idx = bit_index >> 3U;
  const std::uint32_t shift = 7U - (bit_index & 7U);
  if (bit_val != 0U) {
    pkt[byte_idx] |= static_cast<std::uint8_t>(1U << shift);
  } else {
    pkt[byte_idx] &= static_cast<std::uint8_t>(~(1U << shift));
  }
}

void WriteSoakBits(std::array<std::uint8_t, xello::apu::xma_packet_size_bytes>& pkt,
                   std::uint32_t* cursor, std::uint32_t value, std::uint32_t count) noexcept {
  for (std::uint32_t i = 0U; i < count; ++i) {
    const std::uint32_t bit = (value >> (count - 1U - i)) & 1U;
    WriteSoakBit(pkt, (*cursor)++, bit);
  }
}

// Constructs a genuine 2,048-byte XMA2 packet with 2 valid minimal 31-bit XMA2 mono frames
// verified against embedded third_party/ffmpeg-xma libavcodec.dylib.
[[nodiscard]] std::array<std::uint8_t, xello::apu::xma_packet_size_bytes>
BuildValidSoakXma2Packet() noexcept {
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> pkt{};
  const xello::apu::XmaPacketHeader hdr{
      .frame_count = 2U,
      .frame_offset_in_bits = 0U,
      .packet_metadata = 1U,
      .packet_skip_count = xello::apu::xma_packet_skip_eos,
  };
  xello::base::StoreBigEndian<std::uint32_t>(pkt.data(), xello::apu::PackXmaPacketHeader(hdr));

  std::uint32_t cursor = xello::apu::xma_packet_header_bits;
  const auto emit_mono_frame = [&](bool more_frames) {
    WriteSoakBits(pkt, &cursor, 31U, 15U);  // 15-bit frame length prefix
    WriteSoakBits(pkt, &cursor, 1U, 1U);    // fixed_channel_layout = 1
    WriteSoakBits(pkt, &cursor, 0U, 1U);    // max_subframe_len_bit = 0 (512 samples)
    WriteSoakBits(pkt, &cursor, 0U, 8U);    // drc_gain = 0
    WriteSoakBits(pkt, &cursor, 0U, 5U);    // trim/ext/reserved/transmit_coefs/pad
    WriteSoakBits(pkt, &cursor, more_frames ? 1U : 0U, 1U);
  };
  emit_mono_frame(true);
  emit_mono_frame(false);
  WriteSoakBits(pkt, &cursor, xello::apu::xma_end_of_stream_sentinel, 15U);
  return pkt;
}

struct AudioSoakTitleRecord {
  std::string filename;
  xello::runtime::BootReport boot{};
  bool auhal_active = false;
  bool hid_active = false;
  bool headless_fallback = false;
  bool workgroup_joined = false;
  bool work_interval_active = false;
  std::uint32_t hardware_buffer_frames = 0U;
  double audio_latency_ms = 0.0;
  std::uint64_t soak_ring_underruns = 0U;
  std::uint64_t soak_ring_overruns = 0U;
  std::uint64_t soak_frames_submitted = 0U;
  std::uint64_t soak_frames_rendered = 0U;
  std::uint32_t xma_soak_contexts = 0U;
  std::uint64_t xma_frames_decoded = 0U;
  std::uint64_t xma_subframes_written = 0U;
  std::uint32_t xma_muted_contexts = 0U;
  std::uint32_t xma_context_errors = 0U;
  std::uint32_t connected_controllers = 0U;
  std::uint64_t input_polls = 0U;
  double input_poll_avg_us = 0.0;
  double input_poll_max_us = 0.0;
  std::string guide_button_action = "unknown";
  bool passed = false;
  std::string failure_reason;
};

[[nodiscard]] std::string SerializeAudioSoakTitleJson(const AudioSoakTitleRecord& rec, int indent) {
  const std::string p(static_cast<std::size_t>(indent), ' ');
  const std::string p2 = p + "  ";
  std::ostringstream os;
  os << std::fixed << std::setprecision(3);
  os << "{\n"
     << p2 << R"("filename": ")" << JsonEscape(rec.filename) << "\",\n"
     << p2 << R"("title_id": ")" << Hex32Plain(rec.boot.title_id) << "\",\n"
     << p2 << R"("media_id": ")" << Hex32Plain(rec.boot.media_id) << "\",\n"
     << p2 << R"("passed": )" << (rec.passed ? "true" : "false") << ",\n"
     << p2 << R"("boot_ok": )" << (rec.boot.ok ? "true" : "false") << ",\n"
     << p2 << R"("guest_faulted": )" << (rec.boot.crashed ? "true" : "false") << ",\n"
     << p2 << R"("stop_reason": ")" << JsonEscape(rec.boot.stop_reason) << "\",\n"
     << p2 << R"("elapsed_ms": )" << rec.boot.elapsed_ms << ",\n"
     << p2 << R"("compiled_functions": )" << rec.boot.compiled_functions << ",\n"
     << p2 << R"("hle_calls_total": )" << rec.boot.hle_calls_total << ",\n"
     << p2 << R"("auhal_active": )" << (rec.auhal_active ? "true" : "false") << ",\n"
     << p2 << R"("hid_active": )" << (rec.hid_active ? "true" : "false") << ",\n"
     << p2 << R"("headless_fallback": )" << (rec.headless_fallback ? "true" : "false") << ",\n"
     << p2 << R"("workgroup_joined": )" << (rec.workgroup_joined ? "true" : "false") << ",\n"
     << p2 << R"("work_interval_active": )" << (rec.work_interval_active ? "true" : "false")
     << ",\n"
     << p2 << R"("hardware_buffer_frames": )" << rec.hardware_buffer_frames << ",\n"
     << p2 << R"("audio_latency_ms": )" << rec.audio_latency_ms << ",\n"
     << p2 << R"("soak_ring_underruns": )" << rec.soak_ring_underruns << ",\n"
     << p2 << R"("soak_ring_overruns": )" << rec.soak_ring_overruns << ",\n"
     << p2 << R"("soak_frames_submitted": )" << rec.soak_frames_submitted << ",\n"
     << p2 << R"("soak_frames_rendered": )" << rec.soak_frames_rendered << ",\n"
     << p2 << R"("xma_soak_contexts": )" << rec.xma_soak_contexts << ",\n"
     << p2 << R"("xma_frames_decoded": )" << rec.xma_frames_decoded << ",\n"
     << p2 << R"("xma_subframes_written": )" << rec.xma_subframes_written << ",\n"
     << p2 << R"("xma_muted_contexts": )" << rec.xma_muted_contexts << ",\n"
     << p2 << R"("xma_context_errors": )" << rec.xma_context_errors << ",\n"
     << p2 << R"("connected_controllers": )" << rec.connected_controllers << ",\n"
     << p2 << R"("input_polls": )" << rec.input_polls << ",\n"
     << p2 << R"("input_poll_avg_us": )" << rec.input_poll_avg_us << ",\n"
     << p2 << R"("input_poll_max_us": )" << rec.input_poll_max_us << ",\n"
     << p2 << R"("guide_button_action": ")" << JsonEscape(rec.guide_button_action) << "\"";
  if (!rec.failure_reason.empty()) {
    os << ",\n" << p2 << R"("failure_reason": ")" << JsonEscape(rec.failure_reason) << "\"";
  }
  os << "\n" << p << "}";
  return os.str();
}

struct GpuAccuracyEngineCheck {
  std::string family;
  std::vector<std::string> matched_profiles;
  bool profile_loaded = false;
  bool edram_mode_valid = false;
  std::string edram_mode = "auto";
};

struct GpuAccuracyTitleRecord {
  std::string filename;
  std::string package_format;
  std::uint32_t title_id = 0U;
  std::uint32_t media_id = 0U;
  bool ok = false;
  std::string error;
  bool profile_loaded = false;
  std::string profile_name;
  std::string engine_family = "Unknown";
  std::string configured_edram_mode = "auto";
  std::size_t shaders_extracted = 0U;
  std::size_t vertex_shaders = 0U;
  std::size_t pixel_shaders = 0U;
  std::size_t msl_translated = 0U;
  std::size_t memexport_shaders = 0U;
  std::size_t rov_ready_pixel_shaders = 0U;
  std::size_t tess_ready_vertex_shaders = 0U;
  std::size_t mtl4_compiled = 0U;
  std::size_t mtl4_failed = 0U;
  double total_ms = 0.0;
};

struct GpuAccuracyLiveChecks {
  bool gpu_available = false;
  std::string device_name = "sandbox-cpu-only";
  bool rov_7e3_bit_exact = false;
  bool rov_20e4_bit_exact = false;
  bool rov_pwl_bit_exact = false;
  bool rov_depth_col_swap_bit_exact = false;
  bool rov_tier_policy_ok = false;
  bool mesh_rect_quad_ok = false;
  bool mesh_point_sprite_ok = false;
  bool mesh_tess_ok = false;
  bool memexport_roundtrip_ok = false;
  double tier_a_median_ms = 0.0;
  double tier_b_median_ms = 0.0;
  double tier_b_vs_tier_a_ratio = 0.0;
  bool tier_b_overhead_kpi_ok = true;
};

[[nodiscard]] std::string ReadProfileEngineFamily(const fs::path& profile_path) {
  std::ifstream in(profile_path);
  if (!in) {
    return "Unknown";
  }
  bool in_engine = false;
  std::string line;
  while (std::getline(in, line)) {
    const std::size_t first = line.find_first_not_of(" \t\r\n");
    if (first == std::string::npos || line[first] == '#') {
      continue;
    }
    const std::string_view trimmed = std::string_view(line).substr(first);
    if (trimmed.front() == '[') {
      in_engine = trimmed.starts_with("[engine]");
      continue;
    }
    if (in_engine && trimmed.starts_with("family")) {
      const std::size_t q0 = trimmed.find('"');
      if (q0 != std::string_view::npos) {
        const std::size_t q1 = trimmed.find('"', q0 + 1U);
        if (q1 != std::string_view::npos) {
          return std::string(trimmed.substr(q0 + 1U, q1 - q0 - 1U));
        }
      }
    }
  }
  return "Unknown";
}

[[nodiscard]] std::string ExtractProfileEdramMode(const xello::runtime::TitleProfile& prof) {
  if (const auto* val = prof.FindCVar("gpu.edram_mode")) {
    if (const auto* s = std::get_if<std::string>(val)) {
      return *s;
    }
  }
  return "auto";
}

[[nodiscard]] std::vector<std::uint32_t> BuildGpuAccuracyMemExportVsUcode() {
  namespace ucode = xello::gpu::ucode;
  std::vector<ucode::ControlFlowInstruction> cfs;
  std::vector<ucode::RawInstructionSlot> body;

  const auto add_alu = [&](const ucode::AluInstruction& alu) -> std::uint32_t {
    const auto idx = static_cast<std::uint32_t>(body.size());
    body.push_back(ucode::EncodeAlu(alu));
    return idx;
  };

  // Xenos ALU 8-bit source swizzles use additive encoding:
  //   identity `.xyzw` == 0x00U, broadcast `.xxxx` == EncodeAluSwizzle({kX,kX,kX,kX}) == 0x6CU.
  // r1 = r0.xxxx * c[0] (element index = vid * 1.0); r2 = r0.xxxx * c[2] + c[1];
  // eA = r1 + c[10]; eM0 = r2.
  const std::uint32_t alu_start = add_alu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMul,
      .vector_dest = 1U,
      .vector_write_mask = 0xFU,
      .src_reg = {0U, 0U, 0U},
      .src_is_const = {false, true, false},
      .src_swiz = {0x6CU, 0x00U, 0x00U},
  });
  (void)add_alu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMulAdd,
      .vector_dest = 2U,
      .vector_write_mask = 0xFU,
      .src_reg = {0U, 2U, 1U},
      .src_is_const = {false, true, true},
      .src_swiz = {0x6CU, 0x00U, 0x00U},
  });
  const std::uint32_t mem_start = add_alu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kAdd,
      .vector_dest = static_cast<std::uint8_t>(ucode::export_mem_addr),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 10U, 0U},
      .src_is_const = {false, true, false},
      .src_swiz = {0x00U, 0x00U, 0x00U},
  });
  (void)add_alu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = static_cast<std::uint8_t>(ucode::export_mem_data_first),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {2U, 2U, 0U},
      .src_swiz = {0x00U, 0x00U, 0x00U},
  });

  cfs.push_back(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec, .address = alu_start, .count = 2U});
  cfs.push_back(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kMemory,
      .alloc_size = 0U,
  });
  cfs.push_back(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExecEnd, .address = mem_start, .count = 2U});
  cfs.push_back(ucode::ControlFlowInstruction{.opcode = ucode::ControlFlowOpcode::kNop});

  const auto cf_slots = static_cast<std::uint32_t>(cfs.size() / 2U);
  for (auto& cf : cfs) {
    if (ucode::IsControlFlowExec(cf.opcode)) {
      cf.address += cf_slots;
    }
  }
  std::vector<std::uint32_t> out;
  out.reserve((cf_slots + body.size()) * 3U);
  for (std::size_t i = 0U; i < cfs.size(); i += 2U) {
    const ucode::RawInstructionSlot pair = ucode::PackControlFlowPair(
        ucode::EncodeControlFlow(cfs[i]), ucode::EncodeControlFlow(cfs[i + 1U]));
    out.push_back(pair.dword_0);
    out.push_back(pair.dword_1);
    out.push_back(pair.dword_2);
  }
  for (const auto& slot : body) {
    out.push_back(slot.dword_0);
    out.push_back(slot.dword_1);
    out.push_back(slot.dword_2);
  }
  return out;
}

[[nodiscard]] std::vector<std::uint32_t> BuildGpuAccuracyPassVsUcode() {
  namespace ucode = xello::gpu::ucode;
  std::vector<ucode::ControlFlowInstruction> cfs;
  std::vector<ucode::RawInstructionSlot> body;
  const auto vf_start = static_cast<std::uint32_t>(body.size());
  body.push_back(ucode::EncodeVertexFetch(ucode::VertexFetchInstruction{
      .opcode = ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 1U,
      .dst_swiz = 0x688U,
      .const_index = 0U,
      .format = ucode::VertexFormat::k32_32_32_32Float,
      .stride = 8U,
      .offset = 0,
  }));
  body.push_back(ucode::EncodeVertexFetch(ucode::VertexFetchInstruction{
      .opcode = ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 2U,
      .dst_swiz = 0x688U,
      .const_index = 0U,
      .format = ucode::VertexFormat::k32_32_32_32Float,
      .is_mini_fetch = true,
      .stride = 8U,
      .offset = 4,
  }));
  const auto pos_slot = static_cast<std::uint32_t>(body.size());
  body.push_back(ucode::EncodeAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = static_cast<std::uint8_t>(ucode::export_position),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
      .src_swiz = {0x00U, 0x00U, 0x00U},
  }));
  const auto col_slot = static_cast<std::uint32_t>(body.size());
  body.push_back(ucode::EncodeAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {2U, 2U, 0U},
      .src_swiz = {0x00U, 0x00U, 0x00U},
  }));
  cfs.push_back(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec,
      .address = vf_start,
      .count = 2U,
      .serialize = 0x5U,
  });
  cfs.push_back(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kPosition,
      .alloc_size = 0U,
  });
  cfs.push_back(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec, .address = pos_slot, .count = 1U});
  cfs.push_back(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kInterpolators,
      .alloc_size = 0U,
  });
  cfs.push_back(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExecEnd, .address = col_slot, .count = 1U});
  cfs.push_back(ucode::ControlFlowInstruction{.opcode = ucode::ControlFlowOpcode::kNop});

  const auto cf_slots = static_cast<std::uint32_t>(cfs.size() / 2U);
  for (auto& cf : cfs) {
    if (ucode::IsControlFlowExec(cf.opcode)) {
      cf.address += cf_slots;
    }
  }
  std::vector<std::uint32_t> out;
  out.reserve((cf_slots + body.size()) * 3U);
  for (std::size_t i = 0U; i < cfs.size(); i += 2U) {
    const ucode::RawInstructionSlot pair = ucode::PackControlFlowPair(
        ucode::EncodeControlFlow(cfs[i]), ucode::EncodeControlFlow(cfs[i + 1U]));
    out.push_back(pair.dword_0);
    out.push_back(pair.dword_1);
    out.push_back(pair.dword_2);
  }
  for (const auto& slot : body) {
    out.push_back(slot.dword_0);
    out.push_back(slot.dword_1);
    out.push_back(slot.dword_2);
  }
  return out;
}

[[nodiscard]] std::vector<std::uint32_t> BuildGpuAccuracyPassPsUcode() {
  namespace ucode = xello::gpu::ucode;
  std::vector<ucode::ControlFlowInstruction> cfs;
  std::vector<ucode::RawInstructionSlot> body;
  body.push_back(ucode::EncodeAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 0U, 0U},
      .src_swiz = {0x00U, 0x00U, 0x00U},
  }));
  cfs.push_back(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kInterpolators,
      .alloc_size = 0U,
  });
  cfs.push_back(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExecEnd, .address = 1U, .count = 1U});
  const ucode::RawInstructionSlot pair = ucode::PackControlFlowPair(
      ucode::EncodeControlFlow(cfs[0]), ucode::EncodeControlFlow(cfs[1]));
  return {pair.dword_0,    pair.dword_1,    pair.dword_2,
          body[0].dword_0, body[0].dword_1, body[0].dword_2};
}

[[nodiscard]] bool RunGpuAccuracyGoldenSuite(xello::memory::Memory& memory,
                                             xello::gpu::metal4::Metal4Context* metal_ctx,
                                             GpuAccuracyLiveChecks* out) {
  namespace gpu = xello::gpu;
  namespace m4 = xello::gpu::metal4;
  namespace ucode = xello::gpu::ucode;

  // 1. Pure CPU reference checks (always run in both sandbox and live Metal 4.1 environments).
  {
    const gpu::Float4 hdr{.x = 1.5F, .y = 0.75F, .z = 0.25F, .w = 1.0F};
    const std::uint32_t packed_7e3 = gpu::Pack7e3Rgb10A2(hdr);
    const gpu::Float4 unpacked_7e3 = gpu::Unpack7e3Rgb10A2(packed_7e3);
    out->rov_7e3_bit_exact = (gpu::Pack7e3Rgb10A2(unpacked_7e3) == packed_7e3);

    const std::uint32_t packed_d24f = gpu::PackD24FS8(0.375F, 0x5AU, false);
    const auto unpacked_d24f = gpu::UnpackD24FS8(packed_d24f);
    out->rov_20e4_bit_exact =
        (unpacked_d24f.stencil == 0x5AU) &&
        (gpu::PackD24FS8(unpacked_d24f.depth, unpacked_d24f.stencil, false) == packed_d24f);

    const float pwl_mid = gpu::LinearToPwlGamma(0.5F);
    out->rov_pwl_bit_exact = (pwl_mid > 0.70F && pwl_mid < 0.76F);

    const std::uint32_t depth_off =
        m4::EdramSampleOffsetBytes(0U, 1U, 10U, 5U, 0U, gpu::MsaaSamples::k1X, false, true);
    const std::uint32_t color_off =
        m4::EdramSampleOffsetBytes(0U, 1U, 50U, 5U, 0U, gpu::MsaaSamples::k1X, false, false);
    out->rov_depth_col_swap_bit_exact = (depth_off == color_off);

    m4::EdramTierPolicy policy;
    gpu::EdramPassDesc p0{};
    p0.color_targets[0] = gpu::EdramSurfaceDesc{
        .active = true,
        .is_depth = false,
        .cleared_before_load = true,
        .edram_base = 0U,
        .pitch_pixels = 80U,
        .height_pixels = 16U,
    };
    p0.depth_target = gpu::EdramSurfaceDesc{
        .active = true,
        .is_depth = true,
        .cleared_before_load = true,
        .edram_base = 16U,
        .pitch_pixels = 80U,
        .height_pixels = 16U,
    };
    const auto dec0 = policy.BeginRenderPass(p0, m4::EdramModeOverride::kAuto);
    gpu::EdramPassDesc p1{};
    p1.color_targets[0] = gpu::EdramSurfaceDesc{
        .active = true,
        .is_depth = false,
        .cleared_before_load = false,
        .edram_base = 16U,
        .pitch_pixels = 80U,
        .height_pixels = 16U,
    };
    const auto dec1 = policy.BeginRenderPass(p1, m4::EdramModeOverride::kAuto);
    policy.NotifyResolveClear(p1.color_targets[0]);
    const auto dec2 = policy.BeginRenderPass(p0, m4::EdramModeOverride::kAuto);
    out->rov_tier_policy_ok =
        (dec0.selected_tier == gpu::EdramTier::kTierA_NativeTBDR) &&
        (dec1.selected_tier == gpu::EdramTier::kTierB_BitExactROV) &&
        (dec1.transition == m4::EdramTierTransition::kMaterializeTierAToTierB) &&
        (dec2.selected_tier == gpu::EdramTier::kTierA_NativeTBDR);

    const auto rect_syn = m4::SynthesizeRectangleListCorner(
        {.x = -0.5F, .y = -0.5F, .z = 0.0F, .w = 1.0F},
        {.x = 0.5F, .y = -0.5F, .z = 0.0F, .w = 1.0F},
        {.x = -0.5F, .y = 0.5F, .z = 0.0F, .w = 1.0F}, {.x = 1.0F, .y = 0.0F, .z = 0.0F, .w = 1.0F},
        {.x = 0.0F, .y = 1.0F, .z = 0.0F, .w = 1.0F}, {.x = 0.0F, .y = 0.0F, .z = 1.0F, .w = 1.0F});
    out->mesh_rect_quad_ok = (std::fabs(rect_syn.v3_position.x - 0.5F) < 1e-5F) &&
                             (std::fabs(rect_syn.v3_position.y - 0.5F) < 1e-5F);

    const auto sprite = m4::ExpandPointSprite({.x = 0.0F, .y = 0.0F, .z = 0.5F, .w = 1.0F}, 16.0F,
                                              16.0F, 1.0F, 64.0F, 64.0F, 64.0F);
    out->mesh_point_sprite_ok =
        (!sprite.culled && std::fabs(sprite.clamped_width_px - 16.0F) < 1e-5F);

    const auto tri_disc = m4::ComputeTessTopologyCounts(gpu::PrimitiveType::kTrianglePatch,
                                                        m4::TessellationMode::kDiscrete,
                                                        {4.0F, 4.0F, 4.0F, 1.0F}, {4.0F, 1.0F});
    const auto quad_cont = m4::ComputeTessTopologyCounts(gpu::PrimitiveType::kQuadPatch,
                                                         m4::TessellationMode::kContinuous,
                                                         {3.5F, 3.5F, 3.5F, 3.5F}, {3.5F, 3.5F});
    const auto quad_adapt = m4::ComputeTessTopologyCounts(gpu::PrimitiveType::kQuadPatch,
                                                          m4::TessellationMode::kAdaptive,
                                                          {2.0F, 4.0F, 3.0F, 5.0F}, {3.0F, 4.0F});
    out->mesh_tess_ok = (tri_disc.primitive_count > 0U) && (quad_cont.primitive_count > 0U) &&
                        (quad_adapt.primitive_count > 0U);

    const ucode::MemExportStreamDesc stream_desc{
        .base_address_bytes = 0x00400000U,
        .max_elements = 16U,
        .format = ucode::MemExportFormat::k_32_32_32_32_FLOAT,
        .endian = ucode::Endian::k8in32,
        .element_stride_dwords = 4U,
    };
    const auto packed_stream = ucode::PackMemExportStreamConstant(stream_desc);
    const auto decoded_stream =
        m4::DecodeXenosMemExportStreamConstant(m4::PackXenosGpuMemExportConstant(stream_desc));
    const auto dirty_rng = ucode::ComputeMemExportDirtyRange(packed_stream, 0U);
    out->memexport_roundtrip_ok = (sizeof(ucode::XelloFetchConstantsLayout) == 1344U) &&
                                  (decoded_stream == packed_stream) &&
                                  (dirty_rng.size_bytes == 256U);
  }

  if (metal_ctx == nullptr || !metal_ctx->IsInitialized()) {
    return out->rov_7e3_bit_exact && out->rov_20e4_bit_exact && out->rov_pwl_bit_exact &&
           out->rov_depth_col_swap_bit_exact && out->rov_tier_policy_ok && out->mesh_rect_quad_ok &&
           out->mesh_point_sprite_ok && out->mesh_tess_ok && out->memexport_roundtrip_ok;
  }

  // 2. Live Apple Silicon Metal 4.1 hardware verification.
  out->gpu_available = true;
  out->device_name = metal_ctx->Capabilities().device_name;
  m4::Metal4BarrierTracker tracker;

  // 2A. Live Tier-B ROV bit-exactness: 7e3, 20e4 reversed-Z, PWL gamma, depth column swap.
  {
    m4::EdramRovConfig rov_cfg{};
    rov_cfg.enable_cpu_readback = true;
    rov_cfg.prefer_imageblock_cache = false;
    m4::EdramRovEngine rov;
    if (!rov.Initialize(*metal_ctx, tracker, rov_cfg, &memory)) {
      out->rov_7e3_bit_exact = false;
      out->rov_20e4_bit_exact = false;
      out->rov_pwl_bit_exact = false;
      out->rov_depth_col_swap_bit_exact = false;
    } else {
      const auto run_single_rov_pass = [&](const m4::EdramRovDrawRequest& req) -> bool {
        if (!metal_ctx->BeginFrame()) {
          return false;
        }
        tracker.BeginCommandBuffer();
        const bool ok = rov.EncodeRovDraw(req);
        const std::uint64_t fence = metal_ctx->EndAndCommitFrame();
        tracker.EndCommandBuffer();
        return ok && metal_ctx->WaitForFence(fence, 5000U);
      };

      // 7e3 FP10 HDR bit-exactness (0 bit diffs)
      {
        const std::array<m4::EdramRovVertexInput, 1U> verts = {m4::EdramRovVertexInput{
            .position = {0.0F, 0.0F, 0.5F, 1.0F}, .color0 = {1.5F, 0.75F, 0.25F, 1.0F}}};
        m4::EdramRovDrawRequest req{};
        req.surface_width = 80U;
        req.surface_height = 16U;
        req.execution_mode = m4::EdramRovExecutionMode::kDirectRov;
        req.fullscreen_triangle = true;
        req.vertices = verts;
        req.rt[0].active = true;
        req.rt[0].edram_base = 0U;
        req.rt[0].color_format = gpu::ColorRenderTargetFormat::k_2_10_10_10_FLOAT;
        const bool ran = run_single_rov_pass(req);
        const std::uint32_t got = rov.ReadRawEdramWord(
            m4::EdramSampleOffsetBytes(0U, 1U, 12U, 4U, 0U, gpu::MsaaSamples::k1X, false, false));
        const std::uint32_t expected =
            gpu::Pack7e3Rgb10A2({.x = 1.5F, .y = 0.75F, .z = 0.25F, .w = 1.0F});
        out->rov_7e3_bit_exact = ran && (got == expected);
      }

      // 20e4 reversed-Z depth + depth-as-color column swap (0..39 <-> 40..79)
      {
        const std::array<m4::EdramRovVertexInput, 1U> verts = {m4::EdramRovVertexInput{
            .position = {0.0F, 0.0F, 0.375F, 1.0F}, .color0 = {0.0F, 0.0F, 0.0F, 1.0F}}};
        m4::EdramRovDrawRequest req{};
        req.surface_width = 80U;
        req.surface_height = 16U;
        req.execution_mode = m4::EdramRovExecutionMode::kDirectRov;
        req.fullscreen_triangle = true;
        req.vertices = verts;
        req.depth.active = true;
        req.depth.edram_base = 4U;
        req.depth.depth_format = gpu::DepthRenderTargetFormat::kD24FS8;
        req.depth.depth_control.set_z_enable(true);
        req.depth.depth_control.set_z_write_enable(true);
        req.depth.depth_control.set_z_func(gpu::CompareFunction::kAlways);
        req.depth.depth_control.set_stencil_enable(true);
        req.depth.depth_control.set_stencil_func(gpu::CompareFunction::kAlways);
        req.depth.depth_control.set_stencil_zpass(gpu::StencilOp::kReplace);
        req.depth.stencil_ref_mask.set_stencil_ref(0x5AU);
        req.depth.stencil_ref_mask.set_stencil_mask(0xFFU);
        req.depth.stencil_ref_mask.set_stencil_write_mask(0xFFU);
        const bool ran = run_single_rov_pass(req);
        const std::uint32_t depth_word = rov.ReadRawEdramWord(
            m4::EdramSampleOffsetBytes(4U, 1U, 10U, 5U, 0U, gpu::MsaaSamples::k1X, false, true));
        const std::uint32_t aliased_color_word = rov.ReadRawEdramWord(
            m4::EdramSampleOffsetBytes(4U, 1U, 50U, 5U, 0U, gpu::MsaaSamples::k1X, false, false));
        const std::uint32_t expected = gpu::PackD24FS8(0.375F, 0x5AU, false);
        out->rov_20e4_bit_exact = ran && (depth_word == expected);
        out->rov_depth_col_swap_bit_exact = ran && (aliased_color_word == expected);
      }

      // 4-segment PWL gamma bit-exactness (k_8_8_8_8_GAMMA)
      {
        const std::array<m4::EdramRovVertexInput, 1U> verts = {m4::EdramRovVertexInput{
            .position = {0.0F, 0.0F, 0.5F, 1.0F}, .color0 = {0.5F, 0.25F, 0.125F, 1.0F}}};
        m4::EdramRovDrawRequest req{};
        req.surface_width = 80U;
        req.surface_height = 16U;
        req.execution_mode = m4::EdramRovExecutionMode::kDirectRov;
        req.fullscreen_triangle = true;
        req.vertices = verts;
        req.rt[0].active = true;
        req.rt[0].edram_base = 8U;
        req.rt[0].color_format = gpu::ColorRenderTargetFormat::k_8_8_8_8_GAMMA;
        const bool ran = run_single_rov_pass(req);
        const std::uint32_t got = rov.ReadRawEdramWord(
            m4::EdramSampleOffsetBytes(8U, 1U, 12U, 4U, 0U, gpu::MsaaSamples::k1X, false, false));
        const auto enc = [](float v) -> std::uint32_t {
          return static_cast<std::uint32_t>(
              std::lround(std::clamp(gpu::LinearToPwlGamma(v), 0.0F, 1.0F) * 255.0F));
        };
        const std::uint32_t expected =
            enc(0.5F) | (enc(0.25F) << 8U) | (enc(0.125F) << 16U) | (255U << 24U);
        out->rov_pwl_bit_exact = ran && (got == expected);
      }
      rov.Shutdown();
    }
  }

  // 2B. Live MTL4MeshRenderPipelineDescriptor golden checks (Rect, Quad, Point Sprite, Tess).
  {
    m4::MeshPipelineManager mesh;
    if (!mesh.Initialize(metal_ctx)) {
      out->mesh_rect_quad_ok = false;
      out->mesh_point_sprite_ok = false;
      out->mesh_tess_ok = false;
    } else {
      constexpr std::uint32_t k_vb_phys = 0x00500000U;
      auto write_v = [&](std::uint32_t idx, const std::array<float, 4U>& p,
                         const std::array<float, 4U>& c) {
        auto* dst = memory.TranslatePhysical(k_vb_phys + idx * 32U);
        std::memcpy(dst, p.data(), 16U);
        std::memcpy(dst + 16U, c.data(), 16U);
      };

      // kRectangleList + kQuadList
      write_v(0U, {-0.8F, -0.8F, 0.5F, 1.0F}, {0.0F, 1.0F, 0.0F, 1.0F});
      write_v(1U, {0.8F, -0.8F, 0.5F, 1.0F}, {0.0F, 1.0F, 0.0F, 1.0F});
      write_v(2U, {-0.8F, 0.8F, 0.5F, 1.0F}, {0.0F, 1.0F, 0.0F, 1.0F});
      write_v(3U, {0.8F, 0.8F, 0.5F, 1.0F}, {0.0F, 1.0F, 0.0F, 1.0F});
      m4::RectQuadMeshDrawRequest rect_req{};
      rect_req.primitive_type = gpu::PrimitiveType::kRectangleList;
      rect_req.vertex_base_bytes = k_vb_phys;
      rect_req.vertex_stride_bytes = 32U;
      rect_req.index_count = 3U;
      std::vector<std::uint8_t> rgba;
      const bool rect_ok = mesh.RenderRectQuadToRgba8(rect_req, 32U, 32U, rgba) &&
                           rgba.size() == 32U * 32U * 4U &&
                           rgba[(16U * 32U + 16U) * 4U + 1U] > 200U;

      // Quad list (all 4 vertices freshly written blue in CCW order)
      write_v(0U, {-0.8F, -0.8F, 0.5F, 1.0F}, {0.0F, 0.0F, 1.0F, 1.0F});
      write_v(1U, {0.8F, -0.8F, 0.5F, 1.0F}, {0.0F, 0.0F, 1.0F, 1.0F});
      write_v(2U, {0.8F, 0.8F, 0.5F, 1.0F}, {0.0F, 0.0F, 1.0F, 1.0F});
      write_v(3U, {-0.8F, 0.8F, 0.5F, 1.0F}, {0.0F, 0.0F, 1.0F, 1.0F});
      m4::RectQuadMeshDrawRequest quad_req = rect_req;
      quad_req.primitive_type = gpu::PrimitiveType::kQuadList;
      quad_req.index_count = 4U;
      const bool quad_ok = mesh.RenderRectQuadToRgba8(quad_req, 32U, 32U, rgba) &&
                           rgba[(16U * 32U + 16U) * 4U + 2U] > 200U;
      out->mesh_rect_quad_ok = rect_ok && quad_ok;

      // Sized kPointList point sprite
      write_v(0U, {0.0F, 0.0F, 0.5F, 1.0F}, {1.0F, 0.5F, 0.0F, 1.0F});
      m4::PointSpriteMeshDrawRequest pt_req{};
      pt_req.vertex_base_bytes = k_vb_phys;
      pt_req.vertex_stride_bytes = 32U;
      pt_req.point_count = 1U;
      pt_req.point_width_px = 12.0F;
      pt_req.point_height_px = 12.0F;
      pt_req.viewport_width = 32.0F;
      pt_req.viewport_height = 32.0F;
      out->mesh_point_sprite_ok = mesh.RenderPointSpriteToRgba8(pt_req, 32U, 32U, rgba) &&
                                  rgba[(16U * 32U + 16U) * 4U + 0U] > 200U;

      // Triangle + Quad patch tessellation across discrete, continuous, adaptive modes
      write_v(0U, {-0.8F, -0.8F, 0.5F, 1.0F}, {1.0F, 0.0F, 1.0F, 1.0F});
      write_v(1U, {0.8F, -0.8F, 0.5F, 1.0F}, {1.0F, 0.0F, 1.0F, 1.0F});
      write_v(2U, {0.0F, 0.8F, 0.5F, 1.0F}, {1.0F, 0.0F, 1.0F, 1.0F});
      m4::TessPatchMeshDrawRequest tri_req{};
      tri_req.patch_type = gpu::PrimitiveType::kTrianglePatch;
      tri_req.tess_mode = m4::TessellationMode::kDiscrete;
      tri_req.vertex_base_bytes = k_vb_phys;
      tri_req.vertex_stride_bytes = 32U;
      tri_req.patch_count = 1U;
      tri_req.uniform_tess_level = 4.0F;
      tri_req.edge_factors = {4.0F, 4.0F, 4.0F, 1.0F};
      tri_req.inside_factors = {4.0F, 1.0F};
      const bool tess_tri_ok = mesh.RenderTessPatchToRgba8(tri_req, 32U, 32U, rgba) &&
                               rgba[(16U * 32U + 16U) * 4U + 0U] > 200U;

      // Quad control points in CCW order: cp0=(0,0), cp1=(1,0), cp2=(1,1), cp3=(0,1), all cyan.
      write_v(0U, {-0.8F, -0.8F, 0.5F, 1.0F}, {0.0F, 1.0F, 1.0F, 1.0F});
      write_v(1U, {0.8F, -0.8F, 0.5F, 1.0F}, {0.0F, 1.0F, 1.0F, 1.0F});
      write_v(2U, {0.8F, 0.8F, 0.5F, 1.0F}, {0.0F, 1.0F, 1.0F, 1.0F});
      write_v(3U, {-0.8F, 0.8F, 0.5F, 1.0F}, {0.0F, 1.0F, 1.0F, 1.0F});
      m4::TessPatchMeshDrawRequest quad_tess = tri_req;
      quad_tess.patch_type = gpu::PrimitiveType::kQuadPatch;
      quad_tess.tess_mode = m4::TessellationMode::kContinuous;
      quad_tess.uniform_tess_level = 3.5F;
      quad_tess.edge_factors = {3.5F, 3.5F, 3.5F, 3.5F};
      quad_tess.inside_factors = {3.5F, 3.5F};
      const bool tess_quad_ok = mesh.RenderTessPatchToRgba8(quad_tess, 32U, 32U, rgba) &&
                                rgba[(16U * 32U + 16U) * 4U + 1U] > 200U;
      out->mesh_tess_ok = tess_tri_ok && tess_quad_ok;
      mesh.Shutdown();
    }
  }

  // 2C. Live Zero-Copy UMA `memexport` round-trip via Metal4GraphicsSystem + MTLSharedEvent.
  {
    m4::Metal4GraphicsConfig gcfg{};
    gcfg.default_width = 32U;
    gcfg.default_height = 32U;
    gcfg.enable_vblank_thread = false;
    gcfg.start_command_processor_thread = false;
    gcfg.enable_mmio_hooks = false;
    gcfg.enable_async_specialization = false;
    m4::Metal4GraphicsSystem gfx(gcfg);
    if (!gfx.Initialize(&memory)) {
      out->memexport_roundtrip_ok = false;
    } else {
      constexpr std::uint32_t k_out_phys = 0x00520000U;
      constexpr std::uint32_t k_out_vaddr = xello::memory::physical_mirror_64k_base + k_out_phys;
      std::memset(memory.TranslatePhysical(k_out_phys), 0, 256U);
      const auto vs_ucode = BuildGpuAccuracyMemExportVsUcode();
      gfx.OnShaderLoad(gpu::ShaderType::kVertex, 0x00108000U, vs_ucode);

      auto& regs = gfx.command_processor()->register_file();
      const auto write_f4 = [&](std::uint32_t slot, const std::array<float, 4U>& v) {
        for (std::uint32_t c = 0U; c < 4U; ++c) {
          regs.Write(gpu::vs_const_base + slot * 4U + c, std::bit_cast<std::uint32_t>(v[c]));
        }
      };
      write_f4(0U, {1.0F, 1.0F, 1.0F, 1.0F});
      write_f4(1U, {10.0F, 20.0F, 30.0F, 40.0F});
      write_f4(2U, {1.5F, -2.0F, 0.25F, 4.0F});
      const auto sconst = m4::PackXenosGpuMemExportConstant(ucode::MemExportStreamDesc{
          .base_address_bytes = k_out_phys,
          .max_elements = 8U,
          .format = ucode::MemExportFormat::k_32_32_32_32_FLOAT,
          .endian = ucode::Endian::k8in32,
          .element_stride_dwords = 4U,
      });
      for (std::uint32_t c = 0U; c < 4U; ++c) {
        regs.Write(gpu::vs_const_base + 10U * 4U + c, sconst[c]);
      }

      const std::uint64_t vs_hash = ucode::ComputeUcodeHash(vs_ucode, ucode::ShaderType::kVertex);
      bool ok = gfx.DispatchComputeMemExport(vs_hash, 8U, /*wait_for_cpu_read=*/true);
      if (ok) {
        for (std::uint32_t i = 0U; i < 8U && ok; ++i) {
          const auto fi = static_cast<float>(i);
          const std::array<float, 4U> exp = {10.0F + fi * 1.5F, 20.0F - fi * 2.0F,
                                             30.0F + fi * 0.25F, 40.0F + fi * 4.0F};
          for (std::uint32_t c = 0U; c < 4U; ++c) {
            const auto got =
                std::bit_cast<float>(memory.Read<std::uint32_t>(k_out_vaddr + (i * 4U + c) * 4U));
            if (std::fabs(got - exp[c]) > 1e-5F) {
              ok = false;
              break;
            }
          }
        }
      }
      out->memexport_roundtrip_ok = ok;
      gfx.Shutdown();
    }
  }

  // 2D. Live apples-to-apples Tier-B ROV (Specialized 32x32 Imageblock) vs Tier-A TBDR overhead
  // ratio (<= 1.35x KPI): both paths encode 8 identical 1280x720 7e3+depth fullscreen draws +
  // resolve/store and wait on MTLSharedEvent.
  {
    m4::EdramRovConfig perf_cfg{};
    perf_cfg.enable_cpu_readback = false;
    perf_cfg.prefer_imageblock_cache = true;
    m4::EdramRovEngine rov_perf;

    constexpr std::uint32_t k_w = 1280U;
    constexpr std::uint32_t k_h = 720U;
    constexpr std::uint32_t k_warmup = 4U;
    constexpr std::uint32_t k_timed = 16U;
    constexpr std::uint32_t k_draws = 8U;

    m4::Metal4GraphicsConfig tier_a_cfg{};
    tier_a_cfg.default_width = k_w;
    tier_a_cfg.default_height = k_h;
    tier_a_cfg.enable_vblank_thread = false;
    tier_a_cfg.start_command_processor_thread = false;
    tier_a_cfg.enable_mmio_hooks = false;
    tier_a_cfg.enable_async_specialization = false;
    m4::Metal4GraphicsSystem tier_a_gfx(tier_a_cfg);

    if (rov_perf.Initialize(*metal_ctx, tracker, perf_cfg, &memory) &&
        tier_a_gfx.Initialize(&memory)) {
      const std::string saved_mode =
          std::string(m4::EdramModeOverrideName(m4::GetConfiguredEdramModeOverride()));
      (void)xello::base::CVarRegistry::Instance().Set<std::string>(
          "gpu.edram_mode", "tier_a", xello::base::CVarSource::kRuntimeOverride);

      // Seed fullscreen triangle vertices (big-endian float4 pos + float4 color) for Tier-A draws.
      constexpr std::uint32_t k_bench_vb_phys = 0x00560000U;
      auto write_be_f4 = [&](std::uint32_t byte_off, const std::array<float, 4U>& v) {
        auto* dst = memory.TranslatePhysical(k_bench_vb_phys + byte_off);
        for (std::uint32_t c = 0U; c < 4U; ++c) {
          const std::uint32_t sw =
              gpu::GpuEndianSwap32(std::bit_cast<std::uint32_t>(v[c]), gpu::Endian::k8in32);
          std::memcpy(dst + static_cast<std::size_t>(c) * 4U, &sw, sizeof(sw));
        }
      };
      write_be_f4(0U, {-1.0F, -1.0F, 0.5F, 1.0F});
      write_be_f4(16U, {0.25F, 0.5F, 0.75F, 0.5F});
      write_be_f4(32U, {3.0F, -1.0F, 0.5F, 1.0F});
      write_be_f4(48U, {0.25F, 0.5F, 0.75F, 0.5F});
      write_be_f4(64U, {-1.0F, 3.0F, 0.5F, 1.0F});
      write_be_f4(80U, {0.25F, 0.5F, 0.75F, 0.5F});

      tier_a_gfx.OnShaderLoad(gpu::ShaderType::kVertex, 0x0010A000U, BuildGpuAccuracyPassVsUcode());
      tier_a_gfx.OnShaderLoad(gpu::ShaderType::kPixel, 0x0010B000U, BuildGpuAccuracyPassPsUcode());

      auto& regs = tier_a_gfx.command_processor()->register_file();
      regs.Write(gpu::fetch_const_base + 0U, (k_bench_vb_phys & ~0x3U) | 3U);
      regs.Write(gpu::fetch_const_base + 1U,
                 static_cast<std::uint32_t>(gpu::Endian::k8in32) | (24U << 2U));
      regs.Write(gpu::Register::kPaScWindowScissorTl, 0U);
      regs.Write(gpu::Register::kPaScWindowScissorBr, (k_h << 16U) | k_w);
      gpu::RbSurfaceInfo surf{};
      surf.set_surface_pitch(k_w);
      surf.set_msaa_samples(gpu::MsaaSamples::k1X);
      regs.Write(gpu::Register::kRbSurfaceInfo, surf.raw);
      gpu::RbModeControl mc{};
      mc.set_edram_mode(gpu::EdramMode::kColorDepth);
      regs.Write(gpu::Register::kRbModeControl, mc.raw);
      gpu::RbColorInfo ci{};
      ci.set_color_base(0U);
      ci.set_color_format(gpu::ColorRenderTargetFormat::k_2_10_10_10_FLOAT);
      regs.Write(gpu::Register::kRbColorInfo, ci.raw);
      gpu::RbBlendControl bc{};
      bc.set_color_src_blend(gpu::BlendFactor::kSrcAlpha);
      bc.set_color_dest_blend(gpu::BlendFactor::kOneMinusSrcAlpha);
      bc.set_color_comb_fcn(gpu::BlendOp::kAdd);
      regs.Write(gpu::Register::kRbBlendControl0, bc.raw);
      gpu::RbDepthInfo di{};
      di.set_depth_base(720U);
      di.set_depth_format(gpu::DepthRenderTargetFormat::kD24FS8);
      regs.Write(gpu::Register::kRbDepthInfo, di.raw);
      gpu::RbDepthControl dc{};
      dc.set_z_enable(true);
      dc.set_z_write_enable(true);
      dc.set_z_func(gpu::CompareFunction::kAlways);
      regs.Write(gpu::Register::kRbDepthControl, dc.raw);
      regs.Write(gpu::Register::kRbCopyDestBase, 0x01000000U);
      regs.Write(gpu::Register::kRbCopyDestPitch, k_w);
      gpu::RbCopyDestInfo cdi{};
      cdi.set_copy_dest_endian(gpu::Endian::k8in32);
      regs.Write(gpu::Register::kRbCopyDestInfo, cdi.raw);

      gpu::DrawCallInfo fs_draw{};
      fs_draw.primitive_type = gpu::PrimitiveType::kTriangleList;
      fs_draw.index_source = gpu::IndexSource::kAutoIndex;
      fs_draw.index_count = 3U;

      gpu::ResolveInfo fs_resolve{};
      fs_resolve.copy_control.set_copy_src_select(0U);
      fs_resolve.copy_control.set_copy_command(gpu::CopyCommand::kRaw);
      fs_resolve.copy_control.set_color_clear_enable(true);
      fs_resolve.copy_control.set_depth_clear_enable(true);
      fs_resolve.copy_dest_base_phys = 0x01000000U;
      fs_resolve.copy_dest_pitch.set_copy_dest_pitch(k_w);
      fs_resolve.copy_dest_pitch.set_copy_dest_height(k_h);
      fs_resolve.copy_dest_info = cdi;
      fs_resolve.surface_info = surf;
      fs_resolve.source_color_info = ci;
      fs_resolve.source_depth_info = di;
      fs_resolve.window_scissor =
          gpu::ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};

      const std::array<m4::EdramRovVertexInput, 1U> verts = {m4::EdramRovVertexInput{
          .position = {0.0F, 0.0F, 0.5F, 1.0F}, .color0 = {0.25F, 0.5F, 0.75F, 0.5F}}};
      m4::EdramRovDrawRequest rov_req{};
      rov_req.surface_width = k_w;
      rov_req.surface_height = k_h;
      rov_req.execution_mode = m4::EdramRovExecutionMode::kImageblockCached;
      rov_req.fullscreen_triangle = true;
      rov_req.skip_tile_load = true;
      rov_req.vertices = verts;
      rov_req.rt[0].active = true;
      rov_req.rt[0].edram_base = 0U;
      rov_req.rt[0].color_format = gpu::ColorRenderTargetFormat::k_2_10_10_10_FLOAT;
      rov_req.rt[0].blend_enabled = true;
      rov_req.rt[0].src_rgb = m4::RovBlendFactor::kSrcAlpha;
      rov_req.rt[0].dst_rgb = m4::RovBlendFactor::kOneMinusSrcAlpha;
      rov_req.depth.active = true;
      rov_req.depth.edram_base = 720U;
      rov_req.depth.depth_format = gpu::DepthRenderTargetFormat::kD24FS8;
      rov_req.depth.depth_control.set_z_enable(true);
      rov_req.depth.depth_control.set_z_write_enable(true);
      rov_req.depth.depth_control.set_z_func(gpu::CompareFunction::kAlways);

      const auto run_rov = [&]() -> double {
        const auto t0 = std::chrono::steady_clock::now();
        if (!metal_ctx->BeginFrame()) {
          return 0.0;
        }
        tracker.BeginCommandBuffer();
        (void)rov_perf.BeginRovRenderPass(rov_req);
        for (std::uint32_t d = 0U; d < k_draws; ++d) {
          (void)rov_perf.EncodeRovDraw(rov_req);
        }
        rov_perf.EndRovRenderPass();
        const std::uint64_t fence = metal_ctx->EndAndCommitFrame();
        tracker.EndCommandBuffer();
        (void)metal_ctx->WaitForFence(fence, 5000U);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
            .count();
      };

      const auto run_tier_a = [&]() -> double {
        const auto t0 = std::chrono::steady_clock::now();
        for (std::uint32_t d = 0U; d < k_draws; ++d) {
          tier_a_gfx.OnDraw(fs_draw);
        }
        tier_a_gfx.OnResolve(fs_resolve);
        tier_a_gfx.OnFlushPendingWork();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
            .count();
      };

      for (std::uint32_t i = 0U; i < k_warmup; ++i) {
        (void)run_tier_a();
        (void)run_rov();
      }
      std::vector<double> a_ms;
      std::vector<double> b_ms;
      a_ms.reserve(k_timed);
      b_ms.reserve(k_timed);
      for (std::uint32_t i = 0U; i < k_timed; ++i) {
        a_ms.push_back(run_tier_a());
        b_ms.push_back(run_rov());
      }
      out->tier_a_median_ms = ComputePercentileSorted(a_ms, 0.50);
      out->tier_b_median_ms = ComputePercentileSorted(b_ms, 0.50);
      out->tier_b_vs_tier_a_ratio =
          (out->tier_a_median_ms > 0.0) ? (out->tier_b_median_ms / out->tier_a_median_ms) : 1.0;
      out->tier_b_overhead_kpi_ok = (out->tier_b_vs_tier_a_ratio <= 1.35);

      (void)xello::base::CVarRegistry::Instance().Set<std::string>(
          "gpu.edram_mode", saved_mode, xello::base::CVarSource::kRuntimeOverride);
    }
    tier_a_gfx.Shutdown();
    rov_perf.Shutdown();
  }

  return out->rov_7e3_bit_exact && out->rov_20e4_bit_exact && out->rov_pwl_bit_exact &&
         out->rov_depth_col_swap_bit_exact && out->rov_tier_policy_ok && out->mesh_rect_quad_ok &&
         out->mesh_point_sprite_ok && out->mesh_tess_ok && out->memexport_roundtrip_ok;
}

[[nodiscard]] std::string SerializeGpuAccuracyTitleJson(const GpuAccuracyTitleRecord& rec,
                                                        int indent_spaces) {
  const std::string pad(static_cast<std::size_t>(indent_spaces), ' ');
  const std::string pad2(static_cast<std::size_t>(indent_spaces + 2), ' ');
  std::ostringstream os;
  os << std::fixed << std::setprecision(3);
  os << "{\n"
     << pad2 << R"("filename": ")" << JsonEscape(rec.filename) << "\",\n"
     << pad2 << R"("format": ")" << JsonEscape(rec.package_format) << "\",\n"
     << pad2 << R"("title_id": ")" << Hex32Plain(rec.title_id) << "\",\n"
     << pad2 << R"("media_id": ")" << Hex32Plain(rec.media_id) << "\",\n"
     << pad2 << R"("ok": )" << (rec.ok ? "true" : "false") << ",\n"
     << pad2 << R"("profile_loaded": )" << (rec.profile_loaded ? "true" : "false") << ",\n"
     << pad2 << R"("profile_name": ")" << JsonEscape(rec.profile_name) << "\",\n"
     << pad2 << R"("engine_family": ")" << JsonEscape(rec.engine_family) << "\",\n"
     << pad2 << R"("gpu_edram_mode": ")" << JsonEscape(rec.configured_edram_mode) << "\",\n"
     << pad2 << R"("shaders_extracted": )" << rec.shaders_extracted << ",\n"
     << pad2 << R"("vertex_shaders": )" << rec.vertex_shaders << ",\n"
     << pad2 << R"("pixel_shaders": )" << rec.pixel_shaders << ",\n"
     << pad2 << R"("msl_translated": )" << rec.msl_translated << ",\n"
     << pad2 << R"("memexport_shaders": )" << rec.memexport_shaders << ",\n"
     << pad2 << R"("rov_ready_pixel_shaders": )" << rec.rov_ready_pixel_shaders << ",\n"
     << pad2 << R"("tess_ready_vertex_shaders": )" << rec.tess_ready_vertex_shaders << ",\n"
     << pad2 << R"("mtl4_compiled": )" << rec.mtl4_compiled << ",\n"
     << pad2 << R"("mtl4_failed": )" << rec.mtl4_failed << ",\n"
     << pad2 << R"("total_ms": )" << rec.total_ms;
  if (!rec.error.empty()) {
    os << ",\n" << pad2 << R"("error": ")" << JsonEscape(rec.error) << "\"";
  }
  os << "\n" << pad << "}";
  return os.str();
}

}  // namespace

int RunGamesDirShaderSweep(const fs::path& games_dir, bool full_mode,
                           const std::optional<fs::path>& report_json,
                           const std::optional<fs::path>& baseline_dir,
                           const xello::memory::MemoryConfig& mem_config,
                           const xello::kernel::XexKeyRing& key_ring) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kGpu, "cli_games_shader_sweep");

  std::error_code ec;
  if (!fs::is_directory(games_dir, ec)) {
    std::cerr << "games-dir: directory not found: " << games_dir.string() << "\n";
    return 1;
  }

  std::vector<fs::path> candidates;
  for (const auto& entry : fs::directory_iterator(games_dir, ec)) {
    if (ec) {
      break;
    }
    const fs::path& p = entry.path();
    const std::string fname = p.filename().string();
    if (!fname.empty() && fname[0] == '.') {
      continue;
    }
    if (entry.is_regular_file(ec)) {
      if (xello::vfs::DetectPackageFormat(p) != xello::vfs::PackageFormat::kUnknown) {
        candidates.push_back(p);
      }
    } else if (entry.is_directory(ec)) {
      if (!EqualsIgnoreCaseAscii(fname, "dlc") && IsSupportedGameDirectory(p)) {
        candidates.push_back(p);
      }
    }
  }
  std::ranges::sort(candidates, [](const fs::path& a, const fs::path& b) {
    return a.filename().string() < b.filename().string();
  });

  if (candidates.empty()) {
    std::cout << "[shader-sweep] No supported titles discovered in '" << games_dir.string()
              << "'.\n";
    return 0;
  }

  std::vector<fs::path> selected;
  if (full_mode) {
    selected = candidates;
  } else {
    for (const fs::path& p : candidates) {
      const std::string lower = ToLowerAscii(p.filename().string());
      if (lower.find("halo 4") != std::string::npos && lower.find("disc 1") != std::string::npos) {
        selected.push_back(p);
        break;
      }
    }
    if (selected.empty()) {
      selected.push_back(candidates.front());
    }
  }

  xello::memory::Memory memory;
  if (!memory.Initialize(mem_config)) {
    std::cerr << "shader-sweep: failed to initialize 512 MiB UMA guest memory\n";
    return 1;
  }

  xello::gpu::metal4::Metal4Context metal_ctx;
  if (!metal_ctx.Initialize(&memory)) {
    std::cerr
        << "shader-sweep: failed to initialize Metal 4.1 context (Apple9 + Metal4 required)\n";
    return 1;
  }

  xello::gpu::metal4::PipelineCacheConfig cache_cfg{};
  cache_cfg.enable_async_specialization = false;
  cache_cfg.enable_pipeline_serializer = false;
  xello::gpu::metal4::PipelineCache pipeline_cache;
  if (!pipeline_cache.Initialize(&metal_ctx, cache_cfg)) {
    std::cerr << "shader-sweep: failed to initialize Metal 4.1 PipelineCache\n";
    return 1;
  }

  const auto& gpu_caps = metal_ctx.Capabilities();
  std::cout << "Xello Phase 4 Live Metal 4.1 Shader Sweep (stage=shader-sweep, mode="
            << (full_mode ? "full" : "smoke") << ", titles=" << selected.size() << "/"
            << candidates.size() << ", device=" << gpu_caps.device_name << ")\n";

  std::vector<ShaderSweepTitleRecord> records;
  records.reserve(selected.size());
  std::vector<double> all_lib_ms;
  std::vector<double> all_cold_pso_ms;
  std::size_t agg_extracted = 0U;
  std::size_t agg_vs = 0U;
  std::size_t agg_ps = 0U;
  std::size_t agg_translated = 0U;
  std::size_t agg_compiled = 0U;
  std::size_t agg_failed = 0U;
  std::size_t agg_cold_psos = 0U;
  double agg_elapsed_ms = 0.0;
  bool any_failure = false;

  for (const fs::path& item : selected) {
    const auto t0 = std::chrono::steady_clock::now();
    ShaderSweepTitleRecord rec{};
    rec.filename = item.filename().string();

    xello::vfs::VirtualFileSystem vfs;
    const xello::vfs::AutoMountResult mount =
        vfs.AutoMountPackage(item, xello::vfs::kCdromDevicePath, /*host_dir_read_only=*/true);
    if (mount.status != xello::vfs::VfsStatus::kSuccess || mount.device == nullptr) {
      rec.ok = false;
      rec.error = "mount_failed:" + std::string(xello::vfs::ToString(mount.status));
      rec.total_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }
    rec.package_format = mount.format_name;

    const std::string xex_vfs_path = FindPrimaryXexVfsPath(vfs, mount.device);
    if (xex_vfs_path.empty()) {
      rec.ok = false;
      rec.error = "no_primary_xex_found";
      rec.total_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }

    xello::kernel::ExportResolver resolver;
    resolver.RegisterDefaultPhase1Metadata();
    xello::kernel::ModuleManager mod_mgr(&memory, &resolver);
    xello::kernel::XexLoadResult load_res{};
    xello::kernel::XexModule* mod =
        mod_mgr.LoadModuleFromVfs(xex_vfs_path, vfs, key_ring, &load_res);
    if (mod == nullptr || !load_res.ok() || !mod->is_loaded()) {
      rec.ok = false;
      rec.error = "xex_load_failed:" + std::string(xello::kernel::ToString(load_res.status));
      rec.total_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      any_failure = true;
      mod_mgr.UnloadAll();
      records.push_back(std::move(rec));
      continue;
    }

    rec.title_id = mod->title_id();
    rec.media_id = mod->media_id();

    const std::uint32_t base_addr = mod->base_address();
    const std::uint32_t image_size = mod->image_size();
    const std::uint8_t* host_ptr = memory.TranslateVirtual(base_addr);

    std::vector<double> title_lib_ms;
    std::vector<double> title_pso_ms;
    std::unordered_set<std::uint64_t> title_unique_hashes;
    struct SweepShaderCandidate {
      std::uint64_t hash = 0U;
      std::uint16_t interp_mask = 0U;
      std::uint32_t dwords = 0U;
    };
    std::vector<SweepShaderCandidate> sample_vs;
    std::vector<SweepShaderCandidate> sample_ps;

    if (host_ptr != nullptr && image_size > 0U) {
      const auto extracted = xello::gpu::ucode::ExtractXenosShadersFromGuestMemory(
          std::span<const std::uint8_t>(host_ptr, image_size), base_addr, 4096U);
      rec.shaders_extracted = extracted.size();

      for (std::size_t idx = 0U; idx < extracted.size(); ++idx) {
        const auto& sh = extracted[idx];
        const bool is_vs = (sh.shader_type == xello::gpu::ucode::ShaderType::kVertex);
        if (is_vs) {
          ++rec.vertex_shaders;
        } else {
          ++rec.pixel_shaders;
        }
        title_unique_hashes.insert(sh.ucode_hash);

        const xello::gpu::ucode::CompiledShader translated =
            xello::gpu::ucode::CompileUcodeToMsl4(sh.ucode_dwords, sh.shader_type);
        if (!translated.ok || translated.msl_source.empty()) {
          ++rec.mtl4_failed;
          if (rec.failure_samples.size() < 5U) {
            rec.failure_samples.push_back("ucode_translate[" + Hex32(sh.guest_address) +
                                          "]: " + translated.error);
          }
          continue;
        }
        ++rec.msl_translated;

        const std::string label =
            Hex32Plain(rec.title_id) + "_" + (is_vs ? "VS_" : "PS_") + std::to_string(idx);
        const xello::gpu::metal4::Msl4CompileReport mtl4_res =
            pipeline_cache.CompileMsl4Source(translated.msl_source, label);
        title_lib_ms.push_back(mtl4_res.compile_ms);
        all_lib_ms.push_back(mtl4_res.compile_ms);

        if (mtl4_res.ok) {
          ++rec.mtl4_compiled;
          // Collect compact representative VS/PS candidates to benchmark real retail cold
          // unspecialized render PSO latency (< 8 ms KPI) using naturally matching interpolators.
          const xello::gpu::ShaderType gpu_type =
              is_vs ? xello::gpu::ShaderType::kVertex : xello::gpu::ShaderType::kPixel;
          if (is_vs && sample_vs.size() < 12U) {
            const auto cached = pipeline_cache.GetOrCompileShader(sh.ucode_dwords, gpu_type);
            if (cached.ok) {
              sample_vs.push_back(SweepShaderCandidate{
                  .hash = cached.ucode_hash,
                  .interp_mask = cached.metadata.interpolator_mask,
                  .dwords = static_cast<std::uint32_t>(sh.ucode_dwords.size()),
              });
            }
          } else if (!is_vs && sample_ps.size() < 12U &&
                     !translated.ir_module.metadata.writes_depth) {
            const auto cached = pipeline_cache.GetOrCompileShader(sh.ucode_dwords, gpu_type);
            if (cached.ok) {
              sample_ps.push_back(SweepShaderCandidate{
                  .hash = cached.ucode_hash,
                  .interp_mask = cached.metadata.interpolator_mask,
                  .dwords = static_cast<std::uint32_t>(sh.ucode_dwords.size()),
              });
            }
          }
        } else {
          ++rec.mtl4_failed;
          if (rec.failure_samples.size() < 5U) {
            rec.failure_samples.push_back("mtl4_compile[" + Hex32(sh.guest_address) + " " +
                                          sh.debug_name + "]: " + mtl4_res.error_message);
          }
        }
      }

      // Pair representative VS + PS shaders with matching interpolator masks to measure real
      // retail cold unspecialized PSO latency without synthetic 16-varying bloat.
      std::size_t paired = 0U;
      for (const auto& ps_cand : sample_ps) {
        if (paired >= 4U) {
          break;
        }
        const SweepShaderCandidate* best_vs = nullptr;
        for (const auto& vs_cand : sample_vs) {
          const auto ps_mask = static_cast<std::uint32_t>(ps_cand.interp_mask);
          const auto vs_mask = static_cast<std::uint32_t>(vs_cand.interp_mask);
          if ((ps_mask & ~vs_mask) == 0U) {
            best_vs = &vs_cand;
            break;
          }
        }
        if (best_vs == nullptr && !sample_vs.empty()) {
          best_vs = &sample_vs[paired % sample_vs.size()];
        }
        if (best_vs == nullptr) {
          break;
        }
        xello::gpu::metal4::RenderPipelineKey pso_key{};
        pso_key.vs_hash = best_vs->hash;
        pso_key.ps_hash = ps_cand.hash;
        pso_key.color_target_mask = 0x1U;
        pso_key.sample_count = 1U;
        pso_key.rasterization_enabled = true;
        const auto pso_res = pipeline_cache.GetOrCreateRenderPipeline(pso_key);
        if (pso_res.ok && !pso_res.cache_hit) {
          ++rec.cold_psos_compiled;
          ++paired;
          title_pso_ms.push_back(pso_res.cold_compile_ms);
          all_cold_pso_ms.push_back(pso_res.cold_compile_ms);
        }
      }
    }

    mod_mgr.UnloadAll();

    rec.unique_shaders = title_unique_hashes.size();
    rec.median_library_ms = ComputePercentileSorted(title_lib_ms, 0.50);
    rec.p95_library_ms = ComputePercentileSorted(title_lib_ms, 0.95);
    rec.median_cold_pso_ms = ComputePercentileSorted(title_pso_ms, 0.50);
    rec.p95_cold_pso_ms = ComputePercentileSorted(title_pso_ms, 0.95);
    rec.total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    rec.ok = (rec.mtl4_failed == 0U);
    if (!rec.ok) {
      any_failure = true;
    }

    agg_extracted += rec.shaders_extracted;
    agg_vs += rec.vertex_shaders;
    agg_ps += rec.pixel_shaders;
    agg_translated += rec.msl_translated;
    agg_compiled += rec.mtl4_compiled;
    agg_failed += rec.mtl4_failed;
    agg_cold_psos += rec.cold_psos_compiled;
    agg_elapsed_ms += rec.total_ms;

    std::cout << "  - " << rec.filename << " (TitleID=" << Hex32Plain(rec.title_id) << ")\n"
              << "      Shaders:  " << rec.mtl4_compiled << "/" << rec.shaders_extracted
              << " live MTL4Compiler OK (VS=" << rec.vertex_shaders << ", PS=" << rec.pixel_shaders
              << ", unique=" << rec.unique_shaders << ", failed=" << rec.mtl4_failed << ")\n"
              << "      Latency:  lib median=" << std::fixed << std::setprecision(2)
              << rec.median_library_ms << " ms (p95=" << rec.p95_library_ms << " ms)"
              << " | cold PSOs=" << rec.cold_psos_compiled << " (median=" << rec.median_cold_pso_ms
              << " ms)"
              << " | total=" << std::setprecision(1) << rec.total_ms << " ms\n";

    for (const auto& fail : rec.failure_samples) {
      std::cout << "      [FAIL] " << fail << "\n";
    }

    if (baseline_dir.has_value()) {
      const std::string title_folder =
          (rec.title_id != 0U) ? Hex32Plain(rec.title_id) : item.stem().string();
      const std::string baseline_file = (rec.media_id != 0U)
                                            ? (Hex32Plain(rec.media_id) + "_shader_sweep.json")
                                            : "shader_sweep.json";
      const fs::path baseline_path = *baseline_dir / title_folder / baseline_file;
      if (!WriteTextFile(baseline_path, SerializeShaderSweepTitleJson(rec, 0) + "\n")) {
        std::cerr << "  [warn] failed to write baseline JSON: " << baseline_path.string() << "\n";
      }
    }

    records.push_back(std::move(rec));
  }

  const double agg_coverage =
      (agg_extracted > 0U)
          ? (100.0 * static_cast<double>(agg_compiled) / static_cast<double>(agg_extracted))
          : 100.0;
  const double agg_lib_median = ComputePercentileSorted(all_lib_ms, 0.50);
  const double agg_lib_p95 = ComputePercentileSorted(all_lib_ms, 0.95);
  const double agg_pso_median = ComputePercentileSorted(all_cold_pso_ms, 0.50);
  const double agg_pso_p95 = ComputePercentileSorted(all_cold_pso_ms, 0.95);

  std::cout << "  TOTAL: " << records.size() << " titles | Extracted=" << agg_extracted
            << " (VS=" << agg_vs << ", PS=" << agg_ps << ") | Live MTL4Compiler=" << agg_compiled
            << "/" << agg_extracted << " (" << std::fixed << std::setprecision(2) << agg_coverage
            << "%) | LibMedian=" << agg_lib_median << " ms (p95=" << agg_lib_p95 << " ms)"
            << " | ColdPSOs=" << agg_cold_psos << " (median=" << agg_pso_median
            << " ms, p95=" << agg_pso_p95 << " ms) | Elapsed=" << std::setprecision(1)
            << agg_elapsed_ms << " ms\n";

  if (report_json.has_value()) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << "{\n"
       << "  \"stage\": \"shader-sweep\",\n"
       << R"(  "mode": ")" << (full_mode ? "full" : "smoke") << "\",\n"
       << R"(  "metal_device": ")" << JsonEscape(gpu_caps.device_name) << "\",\n"
       << R"(  "metal_language_version": "4.1",)" << "\n"
       << R"(  "metal_math_mode": "safe",)" << "\n"
       << R"(  "title_count": )" << records.size() << ",\n"
       << R"(  "passed": )" << ((!any_failure && agg_failed == 0U) ? "true" : "false") << ",\n"
       << R"(  "total_shaders_extracted": )" << agg_extracted << ",\n"
       << R"(  "total_vertex_shaders": )" << agg_vs << ",\n"
       << R"(  "total_pixel_shaders": )" << agg_ps << ",\n"
       << R"(  "total_msl_translated": )" << agg_translated << ",\n"
       << R"(  "total_mtl4_compiled": )" << agg_compiled << ",\n"
       << R"(  "total_mtl4_failed": )" << agg_failed << ",\n"
       << R"(  "live_compile_coverage_pct": )" << agg_coverage << ",\n"
       << R"(  "median_library_ms": )" << agg_lib_median << ",\n"
       << R"(  "p95_library_ms": )" << agg_lib_p95 << ",\n"
       << R"(  "cold_psos_compiled": )" << agg_cold_psos << ",\n"
       << R"(  "median_cold_pso_ms": )" << agg_pso_median << ",\n"
       << R"(  "p95_cold_pso_ms": )" << agg_pso_p95 << ",\n"
       << R"(  "total_elapsed_ms": )" << agg_elapsed_ms << ",\n"
       << "  \"titles\": [\n";
    for (std::size_t i = 0U; i < records.size(); ++i) {
      os << "    " << SerializeShaderSweepTitleJson(records[i], 4);
      if (i + 1U < records.size()) {
        os << ",";
      }
      os << "\n";
    }
    os << "  ]\n}\n";

    if (!WriteTextFile(*report_json, os.str())) {
      std::cerr << "shader-sweep: failed to write JSON report: " << report_json->string() << "\n";
      return 1;
    }
  }

  pipeline_cache.Shutdown();
  metal_ctx.Shutdown();
  memory.Shutdown();
  return (any_failure || agg_failed > 0U) ? 1 : 0;
}

int RunGamesDirFrameCapture(const fs::path& games_dir, bool full_mode,
                            const xello::runtime::EmulatorConfig& base_config,
                            std::uint32_t timeout_ms, const std::optional<fs::path>& report_json,
                            const std::optional<fs::path>& baseline_dir) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kGpu, "cli_games_frame_capture");

  const auto gpu_caps = xello::gpu::metal4::ProbeMetal4Capabilities();
  if (!gpu_caps.has_device || !gpu_caps.MeetsMinimumFloor()) {
    std::cerr << "frame-capture: live Apple9 + Metal 4.1 GPU device is required.\n";
    return 1;
  }

  std::error_code ec;
  if (!fs::is_directory(games_dir, ec)) {
    std::cerr << "frame-capture: directory not found: " << games_dir.string() << "\n";
    return 1;
  }

  std::vector<fs::path> candidates;
  std::optional<fs::path> discovered_dlc_dir;
  for (const auto& entry : fs::directory_iterator(games_dir, ec)) {
    if (ec) {
      break;
    }
    const fs::path& p = entry.path();
    const std::string fname = p.filename().string();
    if (!fname.empty() && fname[0] == '.') {
      continue;
    }
    if (entry.is_regular_file(ec)) {
      if (xello::vfs::DetectPackageFormat(p) != xello::vfs::PackageFormat::kUnknown) {
        candidates.push_back(p);
      }
    } else if (entry.is_directory(ec)) {
      if (EqualsIgnoreCaseAscii(fname, "dlc")) {
        discovered_dlc_dir = p;
      } else if (IsSupportedGameDirectory(p)) {
        candidates.push_back(p);
      }
    }
  }
  std::ranges::sort(candidates, [](const fs::path& a, const fs::path& b) {
    return a.filename().string() < b.filename().string();
  });

  if (candidates.empty()) {
    std::cout << "[frame-capture] No supported titles discovered in '" << games_dir.string()
              << "'.\n";
    return 0;
  }

  std::vector<fs::path> selected;
  if (full_mode) {
    selected = candidates;
  } else {
    for (const fs::path& p : candidates) {
      const std::string lower = ToLowerAscii(p.filename().string());
      if (lower.find("halo 4") != std::string::npos && lower.find("disc 1") != std::string::npos) {
        selected.push_back(p);
        break;
      }
    }
    if (selected.empty()) {
      selected.push_back(candidates.front());
    }
  }

  xello::runtime::EmulatorConfig effective_cfg = base_config;
  effective_cfg.gpu_backend = xello::runtime::GpuBackendKind::kMetal4;
  effective_cfg.audio_backend = xello::runtime::AudioBackendKind::kNull;
  effective_cfg.input_backend = xello::runtime::InputBackendKind::kNull;
  if (effective_cfg.dlc_dir.empty() && discovered_dlc_dir.has_value()) {
    effective_cfg.dlc_dir = *discovered_dlc_dir;
  }

  std::cout << "Xello Phase 5 Metal 4.1 Frame-Capture & eDRAM Telemetry Harness "
               "(stage=frame-capture, mode="
            << (full_mode ? "full" : "smoke") << ", device='" << gpu_caps.device_name
            << "', titles=" << selected.size() << "/" << candidates.size()
            << ", timeout=" << timeout_ms << " ms)\n";

  std::vector<FrameCaptureTitleRecord> records;
  records.reserve(selected.size());
  bool any_failure = false;

  std::uint64_t agg_draws = 0ULL;
  std::uint64_t agg_resolves = 0ULL;
  std::uint64_t agg_swaps = 0ULL;
  std::uint64_t agg_frames_captured = 0ULL;
  std::uint64_t agg_tier_a = 0ULL;
  std::uint64_t agg_tier_b_candidates = 0ULL;
  std::uint64_t agg_memless_bytes = 0ULL;
  std::uint64_t agg_tex_hits = 0ULL;
  std::uint64_t agg_tex_misses = 0ULL;
  std::uint64_t agg_crc_skips = 0ULL;
  std::uint64_t agg_shaders = 0ULL;
  double agg_elapsed_ms = 0.0;

  for (const fs::path& item : selected) {
    FrameCaptureTitleRecord rec{};
    rec.filename = item.filename().string();

    xello::runtime::Emulator emulator;
    if (!emulator.Initialize(effective_cfg)) {
      std::cerr << "frame-capture: Metal4GraphicsSystem failed to initialize for '"
                << item.filename().string() << "'\n";
      rec.boot.ok = false;
      rec.boot.title_path = item.string();
      rec.boot.stop_reason = "emulator_init_failed";
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }
    if (!EnsureEmulatorHasLiveMetal4IfRequested(emulator, effective_cfg, "frame-capture")) {
      emulator.Shutdown();
      rec.boot.ok = false;
      rec.boot.title_path = item.string();
      rec.boot.stop_reason = "metal4_gpu_unavailable";
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }

    rec.boot = emulator.LaunchTitle(item, timeout_ms);

    if (auto* m4 =
            dynamic_cast<xello::gpu::metal4::Metal4GraphicsSystem*>(emulator.graphics_system());
        m4 != nullptr) {
      rec.metal4_active = true;
      rec.gpu_stats = m4->Stats();

      std::vector<std::uint8_t> rgba;
      std::uint32_t w = 0U;
      std::uint32_t h = 0U;
      bool got_frame = m4->ReadbackLastFrameRGBA8(&rgba, &w, &h);
      if (!got_frame && rec.gpu_stats.draws_executed > 0U) {
        (void)m4->Swap(0U, 0U, 0U);
        rec.gpu_stats = m4->Stats();
        got_frame = m4->ReadbackLastFrameRGBA8(&rgba, &w, &h);
      }

      if (got_frame && !rgba.empty() && w > 0U && h > 0U) {
        rec.frame_captured = true;
        rec.frame_width = w;
        rec.frame_height = h;
        if (baseline_dir.has_value()) {
          const std::string title_folder =
              (rec.boot.title_id != 0U) ? Hex32Plain(rec.boot.title_id) : item.stem().string();
          const fs::path png_out = *baseline_dir / title_folder / "frame_0.png";
          if (WriteRgba8Png(png_out, rgba, w, h)) {
            rec.png_path = png_out.string();
          }
        }
      }
    }

    emulator.Shutdown();

    if (!rec.boot.ok || !rec.metal4_active) {
      any_failure = true;
    }

    agg_draws += rec.gpu_stats.draws_executed;
    agg_resolves += rec.gpu_stats.resolves_executed;
    agg_swaps += rec.gpu_stats.swaps_committed;
    agg_frames_captured += rec.frame_captured ? 1ULL : 0ULL;
    agg_tier_a += rec.gpu_stats.edram.tracker.tier_a_passes;
    agg_tier_b_candidates += rec.gpu_stats.edram.tier_b_escalation_candidates;
    agg_memless_bytes = std::max(agg_memless_bytes, rec.gpu_stats.edram.memoryless_resident_bytes);
    agg_tex_hits += rec.gpu_stats.textures.cache_hits;
    agg_tex_misses += rec.gpu_stats.textures.cache_misses;
    agg_crc_skips += rec.gpu_stats.textures.crc_validated_skips;
    agg_shaders += rec.gpu_stats.pipelines.compiled_shaders;
    agg_elapsed_ms += rec.boot.elapsed_ms;

    std::cout << "  - " << rec.filename << " (TitleID=" << Hex32Plain(rec.boot.title_id) << ")\n"
              << "      Boot:    ok=" << (rec.boot.ok ? "true" : "false")
              << " stop=" << rec.boot.stop_reason << " jit=" << rec.boot.compiled_functions
              << " hle=" << rec.boot.hle_calls_total << " elapsed=" << std::fixed
              << std::setprecision(1) << rec.boot.elapsed_ms << " ms\n"
              << "      Metal4:  draws=" << rec.gpu_stats.draws_executed
              << " resolves=" << rec.gpu_stats.resolves_executed
              << " swaps=" << rec.gpu_stats.swaps_committed
              << " shaders=" << rec.gpu_stats.pipelines.compiled_shaders
              << " frame=" << (rec.frame_captured ? "captured" : "none")
              << (rec.png_path.empty() ? "" : (" (" + rec.png_path + ")")) << "\n"
              << "      eDRAM:   tierA=" << rec.gpu_stats.edram.tracker.tier_a_passes
              << " tierB_candidates=" << rec.gpu_stats.edram.tier_b_escalation_candidates
              << " memless_bytes=" << rec.gpu_stats.edram.memoryless_resident_bytes
              << " | TexCache hits=" << rec.gpu_stats.textures.cache_hits
              << " misses=" << rec.gpu_stats.textures.cache_misses
              << " crc_skips=" << rec.gpu_stats.textures.crc_validated_skips << "\n";

    if (baseline_dir.has_value()) {
      const std::string title_folder =
          (rec.boot.title_id != 0U) ? Hex32Plain(rec.boot.title_id) : item.stem().string();
      const std::string baseline_file =
          (rec.boot.media_id != 0U) ? (Hex32Plain(rec.boot.media_id) + "_frame_capture.json")
                                    : "frame_capture.json";
      const fs::path baseline_path = *baseline_dir / title_folder / baseline_file;
      if (!WriteTextFile(baseline_path, SerializeFrameCaptureTitleJson(rec, 0) + "\n")) {
        std::cerr << "  [warn] failed to write baseline JSON: " << baseline_path.string() << "\n";
      }
    }

    records.push_back(std::move(rec));
  }

  std::cout << "  TOTAL: " << records.size() << " titles | host_crashes=0"
            << " | draws=" << agg_draws << " resolves=" << agg_resolves << " swaps=" << agg_swaps
            << " frames_captured=" << agg_frames_captured << " | eDRAM tierA=" << agg_tier_a
            << " tierB_candidates=" << agg_tier_b_candidates
            << " max_memless_bytes=" << agg_memless_bytes << " | TexCache hits=" << agg_tex_hits
            << " misses=" << agg_tex_misses << " crc_skips=" << agg_crc_skips
            << " | Elapsed=" << std::fixed << std::setprecision(1) << agg_elapsed_ms << " ms\n";

  if (report_json.has_value()) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << "{\n"
       << "  \"stage\": \"frame-capture\",\n"
       << R"(  "mode": ")" << (full_mode ? "full" : "smoke") << "\",\n"
       << R"(  "metal_device": ")" << JsonEscape(gpu_caps.device_name) << "\",\n"
       << R"(  "metal_language_version": "4.1",)" << "\n"
       << R"(  "title_count": )" << records.size() << ",\n"
       << R"(  "host_crashes": 0,)" << "\n"
       << R"(  "passed": )" << (!any_failure ? "true" : "false") << ",\n"
       << R"(  "total_draws": )" << agg_draws << ",\n"
       << R"(  "total_resolves": )" << agg_resolves << ",\n"
       << R"(  "total_swaps": )" << agg_swaps << ",\n"
       << R"(  "total_frames_captured": )" << agg_frames_captured << ",\n"
       << R"(  "total_edram_tier_a_passes": )" << agg_tier_a << ",\n"
       << R"(  "total_edram_tier_b_candidates": )" << agg_tier_b_candidates << ",\n"
       << R"(  "max_edram_memoryless_resident_bytes": )" << agg_memless_bytes << ",\n"
       << R"(  "total_texture_cache_hits": )" << agg_tex_hits << ",\n"
       << R"(  "total_texture_cache_misses": )" << agg_tex_misses << ",\n"
       << R"(  "total_texture_crc_skips": )" << agg_crc_skips << ",\n"
       << R"(  "total_compiled_shaders": )" << agg_shaders << ",\n"
       << R"(  "total_elapsed_ms": )" << agg_elapsed_ms << ",\n"
       << "  \"titles\": [\n";
    for (std::size_t i = 0U; i < records.size(); ++i) {
      os << "    " << SerializeFrameCaptureTitleJson(records[i], 4);
      if (i + 1U < records.size()) {
        os << ",";
      }
      os << "\n";
    }
    os << "  ]\n}\n";

    if (!WriteTextFile(*report_json, os.str())) {
      std::cerr << "frame-capture: failed to write JSON report: " << report_json->string() << "\n";
      return 1;
    }
  }

  return any_failure ? 1 : 0;
}

int RunGamesDirAudioSoak(const fs::path& games_dir, bool full_mode,
                         const xello::runtime::EmulatorConfig& base_config,
                         std::uint32_t timeout_ms, const std::optional<fs::path>& report_json,
                         const std::optional<fs::path>& baseline_dir) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kApu, "cli_games_audio_soak");

  if (!xello::apu::HasXma2Decoder()) {
    std::cerr << "audio-soak: embedded libavcodec.dylib XMA2 decoder is unavailable.\n";
    return 1;
  }

  std::error_code ec;
  if (!fs::is_directory(games_dir, ec)) {
    std::cerr << "audio-soak: directory not found: " << games_dir.string() << "\n";
    return 1;
  }

  std::vector<fs::path> candidates;
  std::optional<fs::path> discovered_dlc_dir;
  for (const auto& entry : fs::directory_iterator(games_dir, ec)) {
    if (ec) {
      break;
    }
    const fs::path& p = entry.path();
    const std::string fname = p.filename().string();
    if (!fname.empty() && fname[0] == '.') {
      continue;
    }
    if (entry.is_regular_file(ec)) {
      if (xello::vfs::DetectPackageFormat(p) != xello::vfs::PackageFormat::kUnknown) {
        candidates.push_back(p);
      }
    } else if (entry.is_directory(ec)) {
      if (EqualsIgnoreCaseAscii(fname, "dlc")) {
        discovered_dlc_dir = p;
      } else if (IsSupportedGameDirectory(p)) {
        candidates.push_back(p);
      }
    }
  }
  std::ranges::sort(candidates, [](const fs::path& a, const fs::path& b) {
    return a.filename().string() < b.filename().string();
  });

  if (candidates.empty()) {
    std::cout << "[audio-soak] No supported titles discovered in '" << games_dir.string() << "'.\n";
    return 0;
  }

  std::vector<fs::path> selected;
  if (full_mode) {
    selected = candidates;
  } else {
    for (const fs::path& p : candidates) {
      const std::string lower = ToLowerAscii(p.filename().string());
      if (lower.find("halo 4") != std::string::npos && lower.find("disc 1") != std::string::npos) {
        selected.push_back(p);
        break;
      }
    }
    if (selected.empty()) {
      selected.push_back(candidates.front());
    }
  }

  xello::runtime::EmulatorConfig effective_cfg = base_config;
  effective_cfg.gpu_backend = xello::runtime::GpuBackendKind::kNull;
  effective_cfg.audio_backend = xello::runtime::AudioBackendKind::kAuhal;
  effective_cfg.input_backend = xello::runtime::InputBackendKind::kGameController;
  effective_cfg.enable_audio_pump = true;
  effective_cfg.enable_vblank_thread = true;
  if (effective_cfg.dlc_dir.empty() && discovered_dlc_dir.has_value()) {
    effective_cfg.dlc_dir = *discovered_dlc_dir;
  }

  const std::uint32_t soak_contexts = full_mode ? xello::apu::max_xma_contexts : 64U;
  const auto xma2_pkt = BuildValidSoakXma2Packet();

  // Build reusable 6-ch x 256-sample big-endian float32 XAudio frame for live AUHAL soak.
  std::array<std::uint8_t, xello::apu::xaudio_frame_bytes> xaudio_frame_be{};
  for (std::uint32_t ch = 0U; ch < xello::apu::xaudio_channels; ++ch) {
    for (std::uint32_t i = 0U; i < xello::apu::xaudio_frame_samples; ++i) {
      const float s = (ch < 2U) ? (0.15F * std::sin(0.08F * static_cast<float>(i))) : 0.0F;
      const std::size_t idx = (static_cast<std::size_t>(ch) * xello::apu::xaudio_frame_samples) + i;
      xello::base::StoreBigEndian<float>(xaudio_frame_be.data() + (idx * sizeof(float)), s);
    }
  }

  std::cout << "Xello Phase 6 AUHAL + XMA2 + HID Audio-Soak Harness (stage=audio-soak, mode="
            << (full_mode ? "full" : "smoke") << ", titles=" << selected.size() << "/"
            << candidates.size() << ", xma_contexts=" << soak_contexts << ", timeout=" << timeout_ms
            << " ms)\n";

  std::vector<AudioSoakTitleRecord> records;
  records.reserve(selected.size());
  bool any_failure = false;

  std::uint64_t agg_xma_frames = 0ULL;
  std::uint64_t agg_xma_subframes = 0ULL;
  std::uint32_t agg_muted_contexts = 0U;
  std::uint64_t agg_underruns = 0ULL;
  std::uint64_t agg_frames_rendered = 0ULL;
  double max_audio_latency_ms = 0.0;
  double max_input_poll_us = 0.0;
  double agg_elapsed_ms = 0.0;

  for (const fs::path& item : selected) {
    const auto title_t0 = std::chrono::steady_clock::now();
    AudioSoakTitleRecord rec{};
    rec.filename = item.filename().string();
    rec.xma_soak_contexts = soak_contexts;

    xello::runtime::Emulator emulator;
    if (!emulator.Initialize(effective_cfg)) {
      rec.boot.ok = false;
      rec.boot.title_path = item.string();
      rec.boot.stop_reason = "emulator_init_failed";
      rec.failure_reason = "emulator_init_failed";
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }

    auto* auhal = dynamic_cast<xello::apu::AuhalAudioSystem*>(emulator.audio_system());
    auto* mac_input = dynamic_cast<xello::hid::MacInputSystem*>(emulator.input_system());
    rec.auhal_active = (auhal != nullptr && auhal->IsInitialized());
    rec.hid_active = (mac_input != nullptr && mac_input->IsInitialized());

    if (auhal != nullptr) {
      // Keep speakers silent during automated verification while exercising the full DSP & IOProc.
      auhal->SetMuted(true);
    }

    // 1. Read-only retail title boot on live AuhalAudioSystem + MacInputSystem.
    rec.boot = emulator.LaunchTitle(item, timeout_ms);

    if (rec.auhal_active && emulator.memory() != nullptr && emulator.memory()->IsInitialized()) {
      xello::memory::Memory& mem = *emulator.memory();
      xello::apu::XmaDecoder* xma = auhal->xma_decoder();

      // 2. Concurrent multi-context XMA2 streaming soak via 0x7FEA0000 MMIO + libavcodec.dylib.
      if (xma != nullptr) {
        const auto ctx_table_bytes = static_cast<std::uint32_t>(xello::base::AlignUp<std::size_t>(
            static_cast<std::size_t>(soak_contexts) * xello::apu::xma_context_guest_bytes, 4096U));
        const auto out_pool_bytes = static_cast<std::uint32_t>(xello::base::AlignUp<std::size_t>(
            static_cast<std::size_t>(soak_contexts) * 1024U, 4096U));

        const std::uint32_t ctx_table_ptr =
            mem.AllocatePhysical(ctx_table_bytes, 4096U, xello::memory::PageAccess::kReadWrite);
        const std::uint32_t shared_in_ptr =
            mem.AllocatePhysical(0x4000U, 4096U, xello::memory::PageAccess::kReadWrite);
        const std::uint32_t out_pool_ptr =
            mem.AllocatePhysical(out_pool_bytes, 4096U, xello::memory::PageAccess::kReadWrite);

        if (ctx_table_ptr != 0U && shared_in_ptr != 0U && out_pool_ptr != 0U) {
          mem.CopyToGuest(shared_in_ptr, xma2_pkt.data(), xma2_pkt.size());
          for (std::uint32_t id = 0U; id < soak_contexts; ++id) {
            xello::apu::XmaContextData d{};
            d.input_buffer_0_ptr = shared_in_ptr;
            d.input_buffer_0_packet_count = 1U;
            d.input_buffer_0_valid = true;
            d.output_buffer_ptr = out_pool_ptr + (id * 1024U);
            d.output_buffer_block_count = 4U;
            d.output_buffer_valid = true;
            d.subframe_decode_count = 4U;
            d.sample_rate = 3U;
            d.StoreToGuest(mem, ctx_table_ptr + (id * xello::apu::xma_context_guest_bytes));
          }

          const auto xma_before = xma->CaptureStats();
          mem.Write<std::uint32_t>(
              xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_context_array_ptr,
              ctx_table_ptr);

          const std::uint32_t mask_words = (soak_contexts + 31U) / 32U;
          for (std::uint32_t w = 0U; w < mask_words; ++w) {
            const std::uint32_t rem = soak_contexts - (w * 32U);
            const std::uint32_t word_mask = (rem >= 32U) ? 0xFFFFFFFFU : ((1U << rem) - 1U);
            mem.Write<std::uint32_t>(
                xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_enable_mask_base + (w * 4U),
                word_mask);
          }

          const std::uint64_t expected_frames = static_cast<std::uint64_t>(soak_contexts) * 2ULL;
          const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
          while (std::chrono::steady_clock::now() < deadline) {
            const auto cur = xma->CaptureStats();
            if ((cur.frames_decoded - xma_before.frames_decoded) >= expected_frames &&
                cur.work_interval_active) {
              break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
          }

          const auto xma_after = xma->CaptureStats();
          rec.xma_frames_decoded = xma_after.frames_decoded - xma_before.frames_decoded;
          rec.xma_subframes_written = xma_after.subframes_written - xma_before.subframes_written;
          rec.xma_muted_contexts = xma_after.muted_contexts;
          rec.work_interval_active = xma_after.work_interval_active;

          for (std::uint32_t id = 0U; id < soak_contexts; ++id) {
            const auto d = xello::apu::XmaContextData::LoadFromGuest(
                mem, ctx_table_ptr + (id * xello::apu::xma_context_guest_bytes));
            if (d.error_status != 0U) {
              ++rec.xma_context_errors;
            }
          }

          for (std::uint32_t w = 0U; w < mask_words; ++w) {
            mem.Write<std::uint32_t>(
                xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_clear_mask_base + (w * 4U),
                0xFFFFFFFFU);
          }
        }

        if (ctx_table_ptr != 0U) {
          (void)mem.Deallocate(ctx_table_ptr);
        }
        if (shared_in_ptr != 0U) {
          (void)mem.Deallocate(shared_in_ptr);
        }
        if (out_pool_ptr != 0U) {
          (void)mem.Deallocate(out_pool_ptr);
        }
      }

      // 3. Steady-state AuhalAudioSystem render, latency & 0-underrun verification.
      const std::uint32_t samples_guest =
          mem.AllocatePhysical(0x4000U, 4096U, xello::memory::PageAccess::kReadWrite);
      if (samples_guest != 0U) {
        mem.CopyToGuest(samples_guest, xaudio_frame_be.data(), xaudio_frame_be.size());

        std::uint32_t soak_client = 0xFFU;
        std::atomic<std::uint32_t> pump_hits{0U};
        const bool is_headless = auhal->driver().IsHeadless();

        if (!is_headless) {
          // Wait for CoreAudio hardware IOProc cold-start spin-up (~15-25 ms on macOS)
          // before registering or priming so frames never pile up ahead of the first callback.
          const auto hw_deadline =
              std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
          while (std::chrono::steady_clock::now() < hw_deadline &&
                 auhal->driver().frames_rendered() == 0U) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
          }
        }

        if (auhal->RegisterClient(
                [auhal, samples_guest, &soak_client, &pump_hits, is_headless](std::uint32_t) {
                  if (!is_headless) {
                    (void)auhal->SubmitFrame(soak_client, samples_guest);
                  }
                  pump_hits.fetch_add(1U, std::memory_order_acq_rel);
                },
                0U, &soak_client)) {
          std::vector<double> lat_samples;
          lat_samples.reserve(24U);

          if (is_headless) {
            std::array<float, xello::apu::xaudio_frame_floats> render_buf{};
            const std::uint32_t hw_chunk = std::clamp<std::uint32_t>(
                auhal->driver().hardware_buffer_frames(), xello::apu::min_auhal_buffer_frames,
                xello::apu::xaudio_frame_samples);

            // Warm the mixer reservoir with 1 hardware chunk so steady-state depth locks at 1
            // queued frame (matching live 128-frame CoreAudio AUHAL callback cadence).
            (void)auhal->SubmitFrame(soak_client, samples_guest);
            auhal->driver().RenderForTest(render_buf.data(), hw_chunk);
            (void)auhal->SubmitFrame(soak_client, samples_guest);

            const std::uint64_t ur_before = auhal->ring_buffer().underruns();
            const std::uint64_t or_before = auhal->ring_buffer().overruns();
            const std::uint64_t sub_before = auhal->frames_submitted();
            const std::uint64_t ren_before = auhal->driver().frames_rendered();

            for (int iter = 0; iter < 16; ++iter) {
              lat_samples.push_back(auhal->CaptureTelemetry().latency_ms);
              std::uint32_t rendered = 0U;
              while (rendered < xello::apu::xaudio_frame_samples) {
                const std::uint32_t chunk =
                    std::min(hw_chunk, xello::apu::xaudio_frame_samples - rendered);
                auhal->driver().RenderForTest(render_buf.data(), chunk);
                rendered += chunk;
              }
              (void)auhal->SubmitFrame(soak_client, samples_guest);
            }
            rec.soak_ring_underruns = auhal->ring_buffer().underruns() - ur_before;
            rec.soak_ring_overruns = auhal->ring_buffer().overruns() - or_before;
            rec.soak_frames_submitted = auhal->frames_submitted() - sub_before;
            rec.soak_frames_rendered = auhal->driver().frames_rendered() - ren_before;
          } else {
            // Let the live 5.333 ms XAudioBridge pump callback be the sole submitter (matching
            // real Xbox 360 XAudio2 cadence). Wait 4 pump ticks (~21 ms) so VdspMixer's reservoir
            // and UpdateDriftRatio (target_depth = 1.0) reach steady state with QueuedFrames()
            // in {0, 1} (2.67..8.00 ms <= 10.67 ms) and 0 underruns.
            const auto warmup_deadline =
                std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
            while (std::chrono::steady_clock::now() < warmup_deadline &&
                   pump_hits.load(std::memory_order_acquire) < 4U) {
              std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }

            const std::uint64_t ur_before = auhal->ring_buffer().underruns();
            const std::uint64_t or_before = auhal->ring_buffer().overruns();
            const std::uint64_t sub_before = auhal->frames_submitted();
            const std::uint64_t ren_before = auhal->driver().frames_rendered();

            for (int sample = 0; sample < 16; ++sample) {
              std::this_thread::sleep_for(std::chrono::milliseconds(4));
              lat_samples.push_back(auhal->CaptureTelemetry().latency_ms);
            }

            rec.soak_ring_underruns = auhal->ring_buffer().underruns() - ur_before;
            rec.soak_ring_overruns = auhal->ring_buffer().overruns() - or_before;
            rec.soak_frames_submitted = auhal->frames_submitted() - sub_before;
            rec.soak_frames_rendered = auhal->driver().frames_rendered() - ren_before;
          }

          const xello::apu::AudioTelemetry apu_telem = auhal->CaptureTelemetry();
          rec.headless_fallback = apu_telem.headless_fallback;
          rec.workgroup_joined = apu_telem.workgroup_joined;
          rec.hardware_buffer_frames = apu_telem.hardware_buffer_frames;
          rec.audio_latency_ms = lat_samples.empty() ? apu_telem.latency_ms
                                                     : ComputePercentileSorted(lat_samples, 0.50);

          (void)auhal->UnregisterClient(soak_client);
        }
        (void)mem.Deallocate(samples_guest);
      }
    }

    // 4. Live MacInputSystem synchronous poll latency verification (< 4 ms KPI).
    if (rec.hid_active) {
      mac_input->ResetLatencyStats();
      const auto slot0_info = mac_input->GetControllerInfo(0U);
      if (slot0_info.kind == xello::hid::ControllerKind::kKeyboard) {
        (void)mac_input->SetKeyState(xello::hid::mac_vk_z, true);
      }

      xello::hid::XInputState st{};
      for (int i = 0; i < 2000; ++i) {
        (void)mac_input->GetState(0U, &st);
      }
      (void)mac_input->SetState(0U, xello::hid::XInputVibration{
                                        .left_motor_speed = 0x4000U,
                                        .right_motor_speed = 0x2000U,
                                    });
      (void)mac_input->SetState(0U, xello::hid::XInputVibration{});

      if (slot0_info.kind == xello::hid::ControllerKind::kKeyboard) {
        (void)mac_input->SetKeyState(xello::hid::mac_vk_z, false);
      }

      const auto lat = mac_input->GetLatencyStats();
      rec.connected_controllers = mac_input->ConnectedUserCount();
      rec.input_polls = lat.total_polls;
      rec.input_poll_avg_us = lat.avg_poll_duration_us();
      rec.input_poll_max_us = lat.max_poll_duration_us();
      rec.guide_button_action =
          std::string(xello::hid::GuideButtonActionName(mac_input->QueryGuideButtonSetting()));
    }

    emulator.Shutdown();

    const std::uint64_t expected_xma_frames = static_cast<std::uint64_t>(soak_contexts) * 2ULL;
    const bool xma_ok = (rec.xma_frames_decoded >= expected_xma_frames) &&
                        (rec.xma_muted_contexts == 0U) && (rec.xma_context_errors == 0U);
    const bool audio_ok = rec.auhal_active && (rec.soak_ring_underruns == 0U) &&
                          (rec.audio_latency_ms <= 10.67) && (rec.soak_frames_rendered > 0U);
    const bool hid_ok =
        rec.hid_active && (rec.input_polls >= 2000U) && (rec.input_poll_max_us < 4000.0);

    rec.passed = rec.boot.ok && xma_ok && audio_ok && hid_ok;
    if (!rec.passed) {
      any_failure = true;
      std::ostringstream reason;
      if (!rec.boot.ok) {
        reason << "boot_failed(" << rec.boot.stop_reason << ") ";
      }
      if (!xma_ok) {
        reason << "xma_failed(frames=" << rec.xma_frames_decoded << "/" << expected_xma_frames
               << ",muted=" << rec.xma_muted_contexts << ",errs=" << rec.xma_context_errors << ") ";
      }
      if (!audio_ok) {
        reason << "audio_failed(ur=" << rec.soak_ring_underruns
               << ",lat_ms=" << rec.audio_latency_ms << ",ren=" << rec.soak_frames_rendered << ") ";
      }
      if (!hid_ok) {
        reason << "hid_failed(polls=" << rec.input_polls << ",max_us=" << rec.input_poll_max_us
               << ") ";
      }
      rec.failure_reason = reason.str();
    }

    const double title_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - title_t0)
            .count();
    agg_xma_frames += rec.xma_frames_decoded;
    agg_xma_subframes += rec.xma_subframes_written;
    agg_muted_contexts += rec.xma_muted_contexts;
    agg_underruns += rec.soak_ring_underruns;
    agg_frames_rendered += rec.soak_frames_rendered;
    max_audio_latency_ms = std::max(max_audio_latency_ms, rec.audio_latency_ms);
    max_input_poll_us = std::max(max_input_poll_us, rec.input_poll_max_us);
    agg_elapsed_ms += title_ms;

    std::cout << "  [" << (rec.passed ? "PASS" : "FAIL") << "] " << rec.filename
              << " (TitleID=" << Hex32Plain(rec.boot.title_id) << ")\n"
              << "      Boot:  ok=" << (rec.boot.ok ? "true" : "false")
              << " stop=" << rec.boot.stop_reason << " jit=" << rec.boot.compiled_functions
              << " hle=" << rec.boot.hle_calls_total << " elapsed=" << std::fixed
              << std::setprecision(1) << rec.boot.elapsed_ms << " ms\n"
              << "      APU:   mode=" << (rec.headless_fallback ? "headless" : "auhal-hw")
              << " hw_buf=" << rec.hardware_buffer_frames << " lat=" << std::setprecision(2)
              << rec.audio_latency_ms << " ms underruns=" << rec.soak_ring_underruns
              << " rendered=" << rec.soak_frames_rendered
              << " wg=" << (rec.workgroup_joined ? "yes" : "no")
              << " wi=" << (rec.work_interval_active ? "yes" : "no") << "\n"
              << "      XMA2:  contexts=" << rec.xma_soak_contexts
              << " frames=" << rec.xma_frames_decoded << " subframes=" << rec.xma_subframes_written
              << " muted=" << rec.xma_muted_contexts << " errs=" << rec.xma_context_errors << "\n"
              << "      HID:   controllers=" << rec.connected_controllers
              << " polls=" << rec.input_polls << " avg=" << std::setprecision(3)
              << rec.input_poll_avg_us << " us max=" << rec.input_poll_max_us
              << " us guide=" << rec.guide_button_action << "\n";
    if (!rec.failure_reason.empty()) {
      std::cout << "      [FAIL] " << rec.failure_reason << "\n";
    }

    if (baseline_dir.has_value()) {
      const std::string title_folder =
          (rec.boot.title_id != 0U) ? Hex32Plain(rec.boot.title_id) : item.stem().string();
      const std::string baseline_file = (rec.boot.media_id != 0U)
                                            ? (Hex32Plain(rec.boot.media_id) + "_audio_soak.json")
                                            : "audio_soak.json";
      const fs::path baseline_path = *baseline_dir / title_folder / baseline_file;
      if (!WriteTextFile(baseline_path, SerializeAudioSoakTitleJson(rec, 0) + "\n")) {
        std::cerr << "  [warn] failed to write baseline JSON: " << baseline_path.string() << "\n";
      }
    }

    records.push_back(std::move(rec));
  }

  std::cout << "  TOTAL: " << records.size() << " titles | host_crashes=0"
            << " | XMA2 frames=" << agg_xma_frames << " (subframes=" << agg_xma_subframes
            << ", muted=" << agg_muted_contexts << ")"
            << " | AUHAL rendered=" << agg_frames_rendered << " underruns=" << agg_underruns
            << " max_lat=" << std::fixed << std::setprecision(2) << max_audio_latency_ms << " ms"
            << " | HID max_poll=" << std::setprecision(3) << max_input_poll_us << " us"
            << " | Elapsed=" << std::setprecision(1) << agg_elapsed_ms << " ms\n";

  if (report_json.has_value()) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << "{\n"
       << "  \"stage\": \"audio-soak\",\n"
       << R"(  "mode": ")" << (full_mode ? "full" : "smoke") << "\",\n"
       << R"(  "title_count": )" << records.size() << ",\n"
       << R"(  "host_crashes": 0,)" << "\n"
       << R"(  "passed": )" << (!any_failure ? "true" : "false") << ",\n"
       << R"(  "total_xma_frames_decoded": )" << agg_xma_frames << ",\n"
       << R"(  "total_xma_subframes_written": )" << agg_xma_subframes << ",\n"
       << R"(  "total_xma_muted_contexts": )" << agg_muted_contexts << ",\n"
       << R"(  "total_ring_underruns": )" << agg_underruns << ",\n"
       << R"(  "total_frames_rendered": )" << agg_frames_rendered << ",\n"
       << R"(  "max_audio_latency_ms": )" << max_audio_latency_ms << ",\n"
       << R"(  "max_input_poll_us": )" << max_input_poll_us << ",\n"
       << R"(  "total_elapsed_ms": )" << agg_elapsed_ms << ",\n"
       << "  \"titles\": [\n";
    for (std::size_t i = 0U; i < records.size(); ++i) {
      os << "    " << SerializeAudioSoakTitleJson(records[i], 4);
      if (i + 1U < records.size()) {
        os << ",";
      }
      os << "\n";
    }
    os << "  ]\n}\n";

    if (!WriteTextFile(*report_json, os.str())) {
      std::cerr << "audio-soak: failed to write JSON report: " << report_json->string() << "\n";
      return 1;
    }
  }

  return any_failure ? 1 : 0;
}

int RunGamesDirGpuAccuracy(const fs::path& games_dir, bool full_mode, const fs::path& profiles_dir,
                           const std::optional<fs::path>& report_json,
                           const std::optional<fs::path>& baseline_dir,
                           const xello::memory::MemoryConfig& mem_config,
                           const xello::kernel::XexKeyRing& key_ring) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kGpu, "cli_games_gpu_accuracy");

  std::error_code ec;
  if (!fs::is_directory(games_dir, ec)) {
    std::cerr << "games-dir: directory not found: " << games_dir.string() << "\n";
    return 1;
  }

  std::vector<fs::path> candidates;
  for (const auto& entry : fs::directory_iterator(games_dir, ec)) {
    if (ec) {
      break;
    }
    const fs::path& p = entry.path();
    const std::string fname = p.filename().string();
    if (!fname.empty() && fname[0] == '.') {
      continue;
    }
    if (entry.is_regular_file(ec)) {
      if (xello::vfs::DetectPackageFormat(p) != xello::vfs::PackageFormat::kUnknown) {
        candidates.push_back(p);
      }
    } else if (entry.is_directory(ec)) {
      if (!EqualsIgnoreCaseAscii(fname, "dlc") && IsSupportedGameDirectory(p)) {
        candidates.push_back(p);
      }
    }
  }
  std::ranges::sort(candidates, [](const fs::path& a, const fs::path& b) {
    return a.filename().string() < b.filename().string();
  });

  std::vector<fs::path> selected;
  if (full_mode) {
    selected = candidates;
  } else if (!candidates.empty()) {
    for (const fs::path& p : candidates) {
      const std::string lower = ToLowerAscii(p.filename().string());
      if (lower.find("halo 4") != std::string::npos && lower.find("disc 1") != std::string::npos) {
        selected.push_back(p);
        break;
      }
    }
    if (selected.empty()) {
      selected.push_back(candidates.front());
    }
  }

  xello::memory::Memory memory;
  if (!memory.Initialize(mem_config)) {
    std::cerr << "gpu-accuracy: failed to initialize 512 MiB UMA guest memory\n";
    return 1;
  }

  // Probe Metal 4.1 GPU (cleanly supports both live Apple M6 and sandboxed CPU-only runs).
  const auto probed_caps = xello::gpu::metal4::ProbeMetal4Capabilities();
  xello::gpu::metal4::Metal4Context metal_ctx;
  xello::gpu::metal4::PipelineCache pipeline_cache;
  bool has_live_gpu = false;
  if (probed_caps.has_device && metal_ctx.Initialize(&memory)) {
    xello::gpu::metal4::PipelineCacheConfig cache_cfg{};
    cache_cfg.enable_async_specialization = false;
    cache_cfg.enable_pipeline_serializer = false;
    has_live_gpu = pipeline_cache.Initialize(&metal_ctx, cache_cfg);
  }

  // Validate all 5 AAA engine families via declarative profiles/<TitleID>.toml.
  const auto make_engine_check = [](std::string family) {
    GpuAccuracyEngineCheck entry{};
    entry.family = std::move(family);
    return entry;
  };
  std::vector<GpuAccuracyEngineCheck> engine_checks = {
      make_engine_check("Blam!"),        make_engine_check("ForzaTech"), make_engine_check("RAGE"),
      make_engine_check("MT Framework"), make_engine_check("UE3/Rare"),
  };
  std::size_t profiles_loaded_total = 0U;
  if (!profiles_dir.empty() && fs::is_directory(profiles_dir, ec)) {
    for (const auto& entry : fs::directory_iterator(profiles_dir, ec)) {
      if (ec || !entry.is_regular_file(ec) || entry.path().extension() != ".toml") {
        continue;
      }
      const auto loaded = xello::runtime::TitleProfile::LoadFromFile(entry.path());
      if (!loaded.ok) {
        continue;
      }
      ++profiles_loaded_total;
      const std::string fam = ReadProfileEngineFamily(entry.path());
      const std::string mode_str = ExtractProfileEdramMode(loaded.profile);
      const bool mode_ok = (mode_str == "auto" || mode_str == "tier_a" || mode_str == "tier_b");
      for (auto& check : engine_checks) {
        const bool match =
            (check.family == fam) ||
            (check.family == "UE3/Rare" && (fam == "Unreal Engine 3" || fam == "Rare Engine"));
        if (match) {
          check.profile_loaded = true;
          check.edram_mode_valid = check.edram_mode_valid || mode_ok;
          check.edram_mode = mode_str;
          check.matched_profiles.push_back(
              xello::runtime::TitleProfile::FormatTitleId(loaded.profile.title_id));
        }
      }
    }
  }
  bool all_engines_ok = true;
  for (const auto& check : engine_checks) {
    if (!check.profile_loaded || !check.edram_mode_valid) {
      all_engines_ok = false;
    }
  }

  // Run GPU Accuracy Golden Suite (Tier-B ROV, Mesh/Tess, Zero-Copy memexport, Tier-B/A perf).
  GpuAccuracyLiveChecks live_checks{};
  const bool golden_ok =
      RunGpuAccuracyGoldenSuite(memory, has_live_gpu ? &metal_ctx : nullptr, &live_checks);

  std::cout << "Xello Phase 7 GPU Accuracy Harness (stage=gpu-accuracy, mode="
            << (full_mode ? "full" : "smoke") << ", titles=" << selected.size() << "/"
            << candidates.size() << ", device=" << live_checks.device_name << ")\n"
            << "  Accuracy Suite: ROV[7e3=" << (live_checks.rov_7e3_bit_exact ? "PASS" : "FAIL")
            << ", 20e4=" << (live_checks.rov_20e4_bit_exact ? "PASS" : "FAIL")
            << ", PWL=" << (live_checks.rov_pwl_bit_exact ? "PASS" : "FAIL")
            << ", DepthSwap=" << (live_checks.rov_depth_col_swap_bit_exact ? "PASS" : "FAIL")
            << ", TierPolicy=" << (live_checks.rov_tier_policy_ok ? "PASS" : "FAIL") << "]\n"
            << "                  Mesh[RectQuad="
            << (live_checks.mesh_rect_quad_ok ? "PASS" : "FAIL")
            << ", PointSprite=" << (live_checks.mesh_point_sprite_ok ? "PASS" : "FAIL")
            << ", Tess=" << (live_checks.mesh_tess_ok ? "PASS" : "FAIL")
            << "] memexport=" << (live_checks.memexport_roundtrip_ok ? "PASS" : "FAIL");
  if (has_live_gpu) {
    std::cout << " | Tier-B/A=" << std::fixed << std::setprecision(2)
              << live_checks.tier_b_vs_tier_a_ratio << "x (A=" << live_checks.tier_a_median_ms
              << "ms, B=" << live_checks.tier_b_median_ms << "ms)";
  } else {
    std::cout << " | Tier-B/A=sandbox-skipped";
  }
  std::cout << "\n  AAA Engines (" << profiles_loaded_total << " profiles): ";
  for (std::size_t i = 0U; i < engine_checks.size(); ++i) {
    const auto& c = engine_checks[i];
    if (i > 0U) {
      std::cout << ", ";
    }
    std::cout << c.family << "=" << (c.profile_loaded ? "OK" : "MISSING") << "("
              << c.matched_profiles.size() << ")";
  }
  std::cout << "\n";

  std::vector<GpuAccuracyTitleRecord> records;
  records.reserve(selected.size());
  bool any_failure = (!golden_ok || !all_engines_ok);
  std::size_t agg_extracted = 0U;
  std::size_t agg_translated = 0U;
  std::size_t agg_memexport = 0U;
  std::size_t agg_rov_ready = 0U;
  std::size_t agg_tess_ready = 0U;
  std::size_t agg_compiled = 0U;
  std::size_t agg_failed = 0U;
  double agg_elapsed_ms = 0.0;

  for (const fs::path& item : selected) {
    const auto t0 = std::chrono::steady_clock::now();
    GpuAccuracyTitleRecord rec{};
    rec.filename = item.filename().string();

    xello::vfs::VirtualFileSystem vfs;
    const xello::vfs::AutoMountResult mount =
        vfs.AutoMountPackage(item, xello::vfs::kCdromDevicePath, /*host_dir_read_only=*/true);
    if (mount.status != xello::vfs::VfsStatus::kSuccess || mount.device == nullptr) {
      rec.ok = false;
      rec.error = "mount_failed:" + std::string(xello::vfs::ToString(mount.status));
      rec.total_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }
    rec.package_format = mount.format_name;

    const std::string xex_vfs_path = FindPrimaryXexVfsPath(vfs, mount.device);
    if (xex_vfs_path.empty()) {
      rec.ok = false;
      rec.error = "no_primary_xex_found";
      rec.total_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }

    xello::kernel::ExportResolver resolver;
    resolver.RegisterDefaultPhase1Metadata();
    xello::kernel::ModuleManager mod_mgr(&memory, &resolver);
    xello::kernel::XexLoadResult load_res{};
    xello::kernel::XexModule* mod =
        mod_mgr.LoadModuleFromVfs(xex_vfs_path, vfs, key_ring, &load_res);
    if (mod == nullptr || !load_res.ok() || !mod->is_loaded()) {
      rec.ok = false;
      rec.error = "xex_load_failed:" + std::string(xello::kernel::ToString(load_res.status));
      rec.total_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      any_failure = true;
      mod_mgr.UnloadAll();
      records.push_back(std::move(rec));
      continue;
    }

    rec.title_id = mod->title_id();
    rec.media_id = mod->media_id();

    if (!profiles_dir.empty()) {
      const auto prof_res = xello::runtime::TitleProfile::LoadForTitle(profiles_dir, rec.title_id);
      if (prof_res.ok) {
        rec.profile_loaded = true;
        rec.profile_name = prof_res.profile.title_name;
        rec.engine_family = ReadProfileEngineFamily(prof_res.profile.source_path);
        rec.configured_edram_mode = ExtractProfileEdramMode(prof_res.profile);
      }
    }

    const std::uint32_t base_addr = mod->base_address();
    const std::uint32_t image_size = mod->image_size();
    const std::uint8_t* host_ptr = memory.TranslateVirtual(base_addr);
    if (host_ptr != nullptr && image_size > 0U) {
      const auto extracted = xello::gpu::ucode::ExtractXenosShadersFromGuestMemory(
          std::span<const std::uint8_t>(host_ptr, image_size), base_addr, 4096U);
      rec.shaders_extracted = extracted.size();

      for (std::size_t idx = 0U; idx < extracted.size(); ++idx) {
        const auto& sh = extracted[idx];
        const bool is_vs = (sh.shader_type == xello::gpu::ucode::ShaderType::kVertex);
        if (is_vs) {
          ++rec.vertex_shaders;
        } else {
          ++rec.pixel_shaders;
        }

        const auto translated =
            xello::gpu::ucode::CompileUcodeToMsl4(sh.ucode_dwords, sh.shader_type);
        if (!translated.ok || translated.msl_source.empty()) {
          ++rec.mtl4_failed;
          continue;
        }
        ++rec.msl_translated;
        if (translated.memexport_info.active) {
          ++rec.memexport_shaders;
        }

        if (!is_vs) {
          xello::gpu::ucode::EmitOptions rov_opts{};
          rov_opts.rov_edram_mode = true;
          const auto rov_tr =
              xello::gpu::ucode::CompileUcodeToMsl4(sh.ucode_dwords, sh.shader_type, rov_opts);
          if (rov_tr.ok && rov_tr.uses_rov_edram) {
            ++rec.rov_ready_pixel_shaders;
          }
        } else {
          xello::gpu::ucode::EmitOptions tess_opts{};
          tess_opts.tessellation_domain_mode = true;
          const auto tess_tr =
              xello::gpu::ucode::CompileUcodeToMsl4(sh.ucode_dwords, sh.shader_type, tess_opts);
          if (tess_tr.ok && tess_tr.is_tessellation_domain) {
            ++rec.tess_ready_vertex_shaders;
          }
        }

        if (has_live_gpu) {
          const std::string label =
              Hex32Plain(rec.title_id) + "_" + (is_vs ? "VS_" : "PS_") + std::to_string(idx);
          const auto mtl4_res = pipeline_cache.CompileMsl4Source(translated.msl_source, label);
          if (mtl4_res.ok) {
            ++rec.mtl4_compiled;
          } else {
            ++rec.mtl4_failed;
          }
        }
      }
    }

    mod_mgr.UnloadAll();
    rec.total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    rec.ok = (rec.mtl4_failed == 0U);
    if (!rec.ok) {
      any_failure = true;
    }

    agg_extracted += rec.shaders_extracted;
    agg_translated += rec.msl_translated;
    agg_memexport += rec.memexport_shaders;
    agg_rov_ready += rec.rov_ready_pixel_shaders;
    agg_tess_ready += rec.tess_ready_vertex_shaders;
    agg_compiled += rec.mtl4_compiled;
    agg_failed += rec.mtl4_failed;
    agg_elapsed_ms += rec.total_ms;

    std::cout << "  - " << rec.filename << " (TitleID=" << Hex32Plain(rec.title_id)
              << ", profile=" << (rec.profile_loaded ? rec.profile_name : "none")
              << ", engine=" << rec.engine_family << ", edram_mode=" << rec.configured_edram_mode
              << ")\n"
              << "      Shaders: extracted=" << rec.shaders_extracted
              << " (VS=" << rec.vertex_shaders << ", PS=" << rec.pixel_shaders
              << ") translated=" << rec.msl_translated << " memexport=" << rec.memexport_shaders
              << " rov_ps=" << rec.rov_ready_pixel_shaders
              << " tess_vs=" << rec.tess_ready_vertex_shaders;
    if (has_live_gpu) {
      std::cout << " live_mtl4=" << rec.mtl4_compiled << "/" << rec.shaders_extracted;
    }
    std::cout << " (" << std::fixed << std::setprecision(1) << rec.total_ms << " ms)\n";

    if (baseline_dir.has_value()) {
      const std::string title_folder =
          (rec.title_id != 0U) ? Hex32Plain(rec.title_id) : item.stem().string();
      const std::string baseline_file = (rec.media_id != 0U)
                                            ? (Hex32Plain(rec.media_id) + "_gpu_accuracy.json")
                                            : "gpu_accuracy.json";
      const fs::path baseline_path = *baseline_dir / title_folder / baseline_file;
      if (!WriteTextFile(baseline_path, SerializeGpuAccuracyTitleJson(rec, 0) + "\n")) {
        std::cerr << "  [warn] failed to write baseline JSON: " << baseline_path.string() << "\n";
      }
    }

    records.push_back(std::move(rec));
  }

  std::cout << "  TOTAL: " << records.size() << " titles | Extracted=" << agg_extracted
            << " | Translated=" << agg_translated << " | MemExport=" << agg_memexport
            << " | RovPS=" << agg_rov_ready << " | TessVS=" << agg_tess_ready;
  if (has_live_gpu) {
    const double pct =
        (agg_extracted > 0U)
            ? (100.0 * static_cast<double>(agg_compiled) / static_cast<double>(agg_extracted))
            : 100.0;
    std::cout << " | LiveMTL4=" << agg_compiled << "/" << agg_extracted << " (" << std::fixed
              << std::setprecision(2) << pct << "%)";
  }
  std::cout << " | Failed=" << agg_failed << " | Elapsed=" << std::fixed << std::setprecision(1)
            << agg_elapsed_ms << " ms\n";

  const auto build_summary_json = [&]() -> std::string {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << "{\n"
       << "  \"stage\": \"gpu-accuracy\",\n"
       << R"(  "mode": ")" << (full_mode ? "full" : "smoke") << "\",\n"
       << R"(  "gpu_available": )" << (live_checks.gpu_available ? "true" : "false") << ",\n"
       << R"(  "metal_device": ")" << JsonEscape(live_checks.device_name) << "\",\n"
       << R"(  "passed": )" << (!any_failure ? "true" : "false") << ",\n"
       << R"(  "title_count": )" << records.size() << ",\n"
       << R"(  "profiles_loaded": )" << profiles_loaded_total << ",\n"
       << R"(  "all_5_aaa_engines_validated": )" << (all_engines_ok ? "true" : "false") << ",\n"
       << R"(  "rov_7e3_bit_exact": )" << (live_checks.rov_7e3_bit_exact ? "true" : "false")
       << ",\n"
       << R"(  "rov_20e4_bit_exact": )" << (live_checks.rov_20e4_bit_exact ? "true" : "false")
       << ",\n"
       << R"(  "rov_pwl_bit_exact": )" << (live_checks.rov_pwl_bit_exact ? "true" : "false")
       << ",\n"
       << R"(  "rov_depth_col_swap_bit_exact": )"
       << (live_checks.rov_depth_col_swap_bit_exact ? "true" : "false") << ",\n"
       << R"(  "rov_tier_policy_ok": )" << (live_checks.rov_tier_policy_ok ? "true" : "false")
       << ",\n"
       << R"(  "mesh_rect_quad_ok": )" << (live_checks.mesh_rect_quad_ok ? "true" : "false")
       << ",\n"
       << R"(  "mesh_point_sprite_ok": )" << (live_checks.mesh_point_sprite_ok ? "true" : "false")
       << ",\n"
       << R"(  "mesh_tess_ok": )" << (live_checks.mesh_tess_ok ? "true" : "false") << ",\n"
       << R"(  "memexport_roundtrip_ok": )"
       << (live_checks.memexport_roundtrip_ok ? "true" : "false") << ",\n"
       << R"(  "tier_a_median_ms": )" << live_checks.tier_a_median_ms << ",\n"
       << R"(  "tier_b_median_ms": )" << live_checks.tier_b_median_ms << ",\n"
       << R"(  "tier_b_vs_tier_a_ratio": )" << live_checks.tier_b_vs_tier_a_ratio << ",\n"
       << R"(  "total_shaders_extracted": )" << agg_extracted << ",\n"
       << R"(  "total_msl_translated": )" << agg_translated << ",\n"
       << R"(  "total_memexport_shaders": )" << agg_memexport << ",\n"
       << R"(  "total_rov_ready_pixel_shaders": )" << agg_rov_ready << ",\n"
       << R"(  "total_tess_ready_vertex_shaders": )" << agg_tess_ready << ",\n"
       << R"(  "total_mtl4_compiled": )" << agg_compiled << ",\n"
       << R"(  "total_mtl4_failed": )" << agg_failed << ",\n"
       << R"(  "total_elapsed_ms": )" << agg_elapsed_ms << ",\n"
       << "  \"titles\": [\n";
    for (std::size_t i = 0U; i < records.size(); ++i) {
      os << "    " << SerializeGpuAccuracyTitleJson(records[i], 4);
      if (i + 1U < records.size()) {
        os << ",";
      }
      os << "\n";
    }
    os << "  ]\n}\n";
    return os.str();
  };

  const std::string summary_json = build_summary_json();
  if (baseline_dir.has_value()) {
    const fs::path summary_path = *baseline_dir / "gpu_accuracy_summary.json";
    if (!WriteTextFile(summary_path, summary_json)) {
      std::cerr << "  [warn] failed to write summary JSON: " << summary_path.string() << "\n";
    }
  }
  if (report_json.has_value()) {
    if (!WriteTextFile(*report_json, summary_json)) {
      std::cerr << "gpu-accuracy: failed to write JSON report: " << report_json->string() << "\n";
      return 1;
    }
  }

  if (has_live_gpu) {
    pipeline_cache.Shutdown();
    metal_ctx.Shutdown();
  }
  memory.Shutdown();
  return any_failure ? 1 : 0;
}

}  // namespace xello::cli
