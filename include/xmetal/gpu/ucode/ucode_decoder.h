// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/gpu/ucode/ucode.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace xmetal::gpu::ucode {

// Xbox 360 D3D9 compiled shader container magic identifiers (big-endian on disc/guest RAM).
inline constexpr std::uint32_t shader_container_magic_pixel = 0x102A1100U;
inline constexpr std::uint32_t shader_container_magic_vertex = 0x102A1101U;
inline constexpr std::size_t shader_container_header_size = 0x24U;

struct ClauseInstruction {
  std::uint32_t slot_index = 0U;
  bool is_fetch = false;
  bool is_serialized = false;
  AluInstruction alu{};
  FetchInstruction fetch{};
};

struct DecodedClause {
  std::uint32_t cf_index = 0U;
  ControlFlowInstruction cf{};
  std::vector<ClauseInstruction> instructions;
};

struct DecodedShader {
  ShaderType shader_type = ShaderType::kVertex;
  std::uint64_t ucode_hash = 0U;
  std::vector<std::uint32_t> raw_dwords;
  std::vector<ControlFlowInstruction> cf_instructions;
  std::vector<DecodedClause> clauses;
  std::vector<std::string> warnings;

  [[nodiscard]] const DecodedClause* FindClause(std::uint32_t cf_index) const noexcept;
};

struct DecodeOptions {
  // Set true if input uint32_t words are raw big-endian words read directly from guest RAM.
  bool swap_big_endian = false;
};

struct DecodeResult {
  bool ok = false;
  DecodedShader shader{};
  std::string error;
};

// Computes a deterministic 64-bit content hash (combining FNV-1a and ARM64 FEAT_CRC32)
// over the normalized host-endian microcode dwords and shader stage.
[[nodiscard]] std::uint64_t ComputeUcodeHash(std::span<const std::uint32_t> dwords,
                                             ShaderType type) noexcept;

// Decodes a Xenos R500 microcode stream from 32-bit dwords (each 96-bit slot = 3 dwords).
[[nodiscard]] DecodeResult DecodeShader(std::span<const std::uint32_t> dwords, ShaderType type,
                                        DecodeOptions options = {});

// Convenience wrapper decoding a raw byte buffer (big-endian by default for Xbox 360 guest RAM).
[[nodiscard]] DecodeResult DecodeShaderBytes(std::span<const std::uint8_t> bytes, ShaderType type,
                                             bool big_endian = true);

// Human-readable Xenos assembly disassemblers for debugging and golden tests.
[[nodiscard]] std::string DisassembleControlFlow(const ControlFlowInstruction& cf,
                                                 std::uint32_t cf_index);
[[nodiscard]] std::string DisassembleAlu(const AluInstruction& alu, ShaderType type);
[[nodiscard]] std::string DisassembleFetch(const FetchInstruction& fetch);
[[nodiscard]] std::string DisassembleShader(const DecodedShader& shader);

// Xbox 360 D3D9 compiled shader container header (0x24 bytes, big-endian in guest memory).
struct ShaderContainerHeader {
  std::uint32_t magic = 0U;
  std::uint32_t virtual_size = 0U;
  std::uint32_t physical_size = 0U;
  std::uint32_t debug_info_offset = 0U;
  std::uint32_t constant_table_offset = 0U;
  std::uint32_t definitions_offset = 0U;
  std::uint32_t shader_desc_offset = 0U;
  std::uint32_t reserved_0 = 0U;
  std::uint32_t reserved_1 = 0U;
};

struct ExtractedShader {
  std::uint32_t guest_address = 0U;
  ShaderType shader_type = ShaderType::kVertex;
  ShaderContainerHeader header{};
  std::vector<std::uint32_t> ucode_dwords;  // Host-endian microcode dwords ready for DecodeShader
  std::uint64_t ucode_hash = 0U;
  std::string debug_name;
};

// Parses a single big-endian D3D9 Xbox 360 shader container (0x102A1100 PS / 0x102A1101 VS).
[[nodiscard]] std::optional<ExtractedShader> ParseXenosShaderContainer(
    std::span<const std::uint8_t> blob, std::uint32_t guest_address = 0U);

// Scans a guest memory buffer (e.g., loaded XEX2 image or asset pack) for embedded Xbox 360
// D3D9 shader containers (0x102A1100 / 0x102A1101) and extracts validated microcode blobs.
[[nodiscard]] std::vector<ExtractedShader> ExtractXenosShadersFromGuestMemory(
    std::span<const std::uint8_t> memory, std::uint32_t base_guest_address = 0U,
    std::size_t max_shaders = 4096U);

}  // namespace xmetal::gpu::ucode
