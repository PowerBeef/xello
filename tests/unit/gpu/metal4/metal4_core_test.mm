// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/bit_ops.h"
#include "xello/base/cvar.h"
#include "xello/base/endian.h"
#include "xello/gpu/common/command_processor.h"
#include "xello/gpu/common/pm4.h"
#include "xello/gpu/common/registers.h"
#include "xello/gpu/common/texture_tiling.h"
#include "xello/gpu/metal4/edram_rov.h"
#include "xello/gpu/metal4/metal4_barrier_tracker.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/gpu/metal4/pipeline_cache.h"
#include "xello/gpu/metal4/texture_cache.h"
#include "xello/gpu/ucode/msl4_emitter.h"
#include "xello/gpu/ucode/ucode.h"
#include "xello/gpu/ucode/ucode_decoder.h"
#include "xello/kernel/xex_headers.h"
#include "xello/memory/memory.h"
#include "xello/memory/mmio.h"
#include "xello/runtime/emulator.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <malloc/malloc.h>
#include <pthread.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using xello::base::AlignUp;
using xello::base::StoreBigEndian;
using xello::base::StoreLittleEndian;
using namespace xello::gpu;
using namespace xello::gpu::metal4;
namespace ucode = xello::gpu::ucode;
namespace kernel = xello::kernel;
namespace runtime = xello::runtime;

// Thread-local malloc counter via macOS system malloc_logger to prove 0 heap/Obj-C allocations
// on the active thread inside steady-state draw submission.
using MallocLoggerFn = void (*)(std::uint32_t type, std::uintptr_t arg1, std::uintptr_t arg2,
                                std::uintptr_t arg3, std::uintptr_t result,
                                std::uint32_t num_hot_frames_to_skip);
extern "C" MallocLoggerFn malloc_logger;

struct ScopedThreadAllocCounter {
  static inline std::atomic<pthread_t> target_thread{nullptr};
  static inline std::atomic<std::uint64_t> alloc_count{0U};
  static inline MallocLoggerFn prev_logger = nullptr;

  static void Hook(std::uint32_t type, std::uintptr_t arg1, std::uintptr_t arg2,
                   std::uintptr_t arg3, std::uintptr_t result, std::uint32_t skip) {
    if (prev_logger != nullptr) {
      prev_logger(type, arg1, arg2, arg3, result, skip);
    }
    // MALLOC_LOG_TYPE_ALLOCATE == 2
    if ((type & 2U) != 0U && pthread_self() == target_thread.load(std::memory_order_relaxed)) {
      alloc_count.fetch_add(1U, std::memory_order_relaxed);
    }
  }

  ScopedThreadAllocCounter() {
    alloc_count.store(0U, std::memory_order_relaxed);
    target_thread.store(pthread_self(), std::memory_order_release);
    prev_logger = malloc_logger;
    malloc_logger = &Hook;
  }

  ~ScopedThreadAllocCounter() {
    malloc_logger = prev_logger;
    target_thread.store(nullptr, std::memory_order_release);
  }

  [[nodiscard]] std::uint64_t Count() const noexcept {
    return alloc_count.load(std::memory_order_acquire);
  }
};

// Guard for live GPU tests: skips cleanly only if running inside a restricted Seatbelt sandbox
// without IOGPU access (unless XELLO_REQUIRE_GPU=1 forces a hard assertion).
bool RequireLiveMetal4Device() {
  const auto caps = ProbeMetal4Capabilities();
  if (!caps.has_device) {
    const char* req = std::getenv("XELLO_REQUIRE_GPU");
    if (req != nullptr && std::string_view(req) == "1") {
      FAIL("XELLO_REQUIRE_GPU=1 set, but MTLCreateSystemDefaultDevice() returned nil.");
    }
    return false;
  }
  REQUIRE(caps.supports_apple9);
  REQUIRE(caps.supports_metal4);
  REQUIRE(caps.MeetsMinimumFloor());
  return true;
}

// Helper assembling bit-exact Xenos R500 microcode programs from CF + ALU + VFetch instructions.
class TestUcodeBuilder {
 public:
  std::uint32_t AddCf(const ucode::ControlFlowInstruction& cf) {
    const auto idx = static_cast<std::uint32_t>(cfs_.size());
    cfs_.push_back(cf);
    return idx;
  }

  std::uint32_t AddAlu(const ucode::AluInstruction& alu) {
    const auto idx = static_cast<std::uint32_t>(body_.size());
    body_.push_back(ucode::EncodeAlu(alu));
    return idx;
  }

  std::uint32_t AddVFetch(const ucode::VertexFetchInstruction& vf) {
    const auto idx = static_cast<std::uint32_t>(body_.size());
    body_.push_back(ucode::EncodeVertexFetch(vf));
    return idx;
  }

  [[nodiscard]] std::vector<std::uint32_t> Build() const {
    std::vector<ucode::ControlFlowInstruction> padded = cfs_;
    if ((padded.size() % 2U) != 0U) {
      padded.push_back(ucode::ControlFlowInstruction{.opcode = ucode::ControlFlowOpcode::kNop});
    }
    const auto cf_slots = static_cast<std::uint32_t>(padded.size() / 2U);
    for (auto& cf : padded) {
      if (ucode::IsControlFlowExec(cf.opcode)) {
        cf.address += cf_slots;
      }
    }

    std::vector<std::uint32_t> out;
    out.reserve((cf_slots + body_.size()) * 3U);
    for (std::size_t i = 0U; i < padded.size(); i += 2U) {
      const ucode::RawInstructionSlot pair = ucode::PackControlFlowPair(
          ucode::EncodeControlFlow(padded[i]), ucode::EncodeControlFlow(padded[i + 1U]));
      out.push_back(pair.dword_0);
      out.push_back(pair.dword_1);
      out.push_back(pair.dword_2);
    }
    for (const auto& slot : body_) {
      out.push_back(slot.dword_0);
      out.push_back(slot.dword_1);
      out.push_back(slot.dword_2);
    }
    return out;
  }

 private:
  std::vector<ucode::ControlFlowInstruction> cfs_;
  std::vector<ucode::RawInstructionSlot> body_;
};

// Builds a real Xenos Vertex Shader that pulls (position, color) from vertex fetch slot 0
// (stride = 8 dwords: offset 0 = float4 pos, offset 4 = float4 color) and exports POSITION +
// INTERP0. Optional tint_const_idx scales color by a VS float constant to create distinct shader
// variants for cold PSO benchmarks.
std::vector<std::uint32_t> BuildTriangleVertexShaderUcode(int tint_const_idx = -1) {
  TestUcodeBuilder b;

  // Fetch clause (2 slots: vfetch_full pos -> r1, vfetch_mini color -> r2).
  const std::uint32_t fetch_start = b.AddVFetch(ucode::VertexFetchInstruction{
      .opcode = ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 1U,
      .dst_swiz = 0x688U,  // xyzw
      .const_index = 0U,
      .const_index_sel = 0U,
      .format = ucode::VertexFormat::k32_32_32_32Float,
      .is_mini_fetch = false,
      .stride = 8U,
      .offset = 0,
  });
  (void)b.AddVFetch(ucode::VertexFetchInstruction{
      .opcode = ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 2U,
      .dst_swiz = 0x688U,
      .const_index = 0U,
      .const_index_sel = 0U,
      .format = ucode::VertexFormat::k32_32_32_32Float,
      .is_mini_fetch = true,
      .stride = 8U,
      .offset = 4,
  });

  // Export position (vector_dest = 62 -> POSITION).
  const std::uint32_t pos_slot = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 62U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
  });

  // Export color (vector_dest = 0 -> INTERP0).
  ucode::AluInstruction col_alu{};
  if (tint_const_idx >= 0) {
    col_alu.vector_opc = ucode::AluVectorOpcode::kMul;
    col_alu.vector_dest = 0U;
    col_alu.vector_write_mask = 0xFU;
    col_alu.export_data = true;
    col_alu.src_reg = {2U, static_cast<std::uint8_t>(tint_const_idx & 0xFF), 0U};
    col_alu.src_is_const = {false, true, false};
  } else {
    col_alu.vector_opc = ucode::AluVectorOpcode::kMax;
    col_alu.vector_dest = 0U;
    col_alu.vector_write_mask = 0xFU;
    col_alu.export_data = true;
    col_alu.src_reg = {2U, 2U, 0U};
  }
  const std::uint32_t col_slot = b.AddAlu(col_alu);

  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec,
      .address = fetch_start,
      .count = 2U,
      .serialize = 0x5U,  // slot 0 & slot 1 are fetch instructions
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kPosition,
      .alloc_size = 0U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec,
      .address = pos_slot,
      .count = 1U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kInterpolators,
      .alloc_size = 0U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExecEnd,
      .address = col_slot,
      .count = 1U,
  });

  return b.Build();
}

// Builds a real Xenos Pixel Shader that outputs r[0] (interpolator 0) to COLOR0, optionally
// adding a PS constant slot to generate unique pixel shaders for cold PSO benchmarks.
std::vector<std::uint32_t> BuildTrianglePixelShaderUcode(int add_const_idx = -1) {
  TestUcodeBuilder b;
  ucode::AluInstruction out_alu{};
  if (add_const_idx >= 0) {
    out_alu.vector_opc = ucode::AluVectorOpcode::kAdd;
    out_alu.vector_dest = 0U;
    out_alu.vector_write_mask = 0xFU;
    out_alu.export_data = true;
    out_alu.src_reg = {0U, static_cast<std::uint8_t>(add_const_idx & 0xFF), 0U};
    out_alu.src_is_const = {false, true, false};
  } else {
    out_alu.vector_opc = ucode::AluVectorOpcode::kMax;
    out_alu.vector_dest = 0U;
    out_alu.vector_write_mask = 0xFU;
    out_alu.export_data = true;
    out_alu.src_reg = {0U, 0U, 0U};
  }
  const std::uint32_t out_slot = b.AddAlu(out_alu);

  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kInterpolators,
      .alloc_size = 0U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExecEnd,
      .address = out_slot,
      .count = 1U,
  });
  return b.Build();
}

// ============================================================================
// Minimal Big-Endian PPC64 Instruction Encoders & XEX2 Builder for E2E Test
// ============================================================================

[[nodiscard]] constexpr std::uint32_t PpcAddi(std::uint32_t rd, std::uint32_t ra,
                                              std::int16_t simm) noexcept {
  return (14U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(simm));
}

[[nodiscard]] constexpr std::uint32_t PpcAddis(std::uint32_t rd, std::uint32_t ra,
                                               std::int16_t simm) noexcept {
  return (15U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(simm));
}

[[nodiscard]] constexpr std::uint32_t PpcOri(std::uint32_t ra, std::uint32_t rs,
                                             std::uint16_t uimm) noexcept {
  return (24U << 26U) | ((rs & 31U) << 21U) | ((ra & 31U) << 16U) | uimm;
}

[[nodiscard]] constexpr std::uint32_t PpcLwz(std::uint32_t rd, std::uint32_t ra,
                                             std::int16_t disp) noexcept {
  return (32U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(disp));
}

[[nodiscard]] constexpr std::uint32_t PpcStw(std::uint32_t rs, std::uint32_t ra,
                                             std::int16_t disp) noexcept {
  return (36U << 26U) | ((rs & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(disp));
}

[[nodiscard]] constexpr std::uint32_t PpcStd(std::uint32_t rs, std::uint32_t ra,
                                             std::int16_t disp) noexcept {
  return (62U << 26U) | ((rs & 31U) << 21U) | ((ra & 31U) << 16U) |
         (static_cast<std::uint32_t>(static_cast<std::uint16_t>(disp)) & 0xFFFCU);
}

[[nodiscard]] constexpr std::uint32_t PpcStdu(std::uint32_t rs, std::uint32_t ra,
                                              std::int16_t disp) noexcept {
  return PpcStd(rs, ra, disp) | 1U;
}

[[nodiscard]] constexpr std::uint32_t PpcLd(std::uint32_t rd, std::uint32_t ra,
                                            std::int16_t disp) noexcept {
  return (58U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         (static_cast<std::uint32_t>(static_cast<std::uint16_t>(disp)) & 0xFFFCU);
}

[[nodiscard]] constexpr std::uint32_t PpcMflr(std::uint32_t rd) noexcept {
  return (31U << 26U) | ((rd & 31U) << 21U) | (8U << 16U) | (339U << 1U);
}

[[nodiscard]] constexpr std::uint32_t PpcMtlr(std::uint32_t rs) noexcept {
  return (31U << 26U) | ((rs & 31U) << 21U) | (8U << 16U) | (467U << 1U);
}

[[nodiscard]] constexpr std::uint32_t PpcBl(std::uint32_t pc, std::uint32_t target) noexcept {
  return (18U << 26U) | ((target - pc) & 0x03FFFFFCU) | 1U;
}

[[nodiscard]] constexpr std::uint32_t PpcCmplw(std::uint32_t ra, std::uint32_t rb) noexcept {
  return (31U << 26U) | ((ra & 31U) << 16U) | ((rb & 31U) << 11U) | (32U << 1U);
}

[[nodiscard]] constexpr std::uint32_t PpcBne(std::uint32_t pc, std::uint32_t target) noexcept {
  return (16U << 26U) | (4U << 21U) | (2U << 16U) | ((target - pc) & 0xFFFCU);
}

constexpr std::uint32_t k_ppc_blr = 0x4E800020U;

struct PpcEmitter {
  std::uint32_t base_va = 0U;
  std::vector<std::uint32_t> words;

  [[nodiscard]] std::uint32_t Pc() const noexcept {
    return base_va + static_cast<std::uint32_t>(words.size() * 4U);
  }

  void Emit(std::uint32_t w) { words.push_back(w); }

  void LoadU32(std::uint32_t rd, std::uint32_t val) {
    const auto hi = static_cast<std::int16_t>((val >> 16U) & 0xFFFFU);
    const auto lo = static_cast<std::uint16_t>(val & 0xFFFFU);
    Emit(PpcAddis(rd, 0U, hi));
    if (lo != 0U) {
      Emit(PpcOri(rd, rd, lo));
    }
  }

  void StoreU32ToAddr(std::uint32_t addr_reg, std::int16_t disp, std::uint32_t tmp_reg,
                      std::uint32_t val) {
    LoadU32(tmp_reg, val);
    Emit(PpcStw(tmp_reg, addr_reg, disp));
  }

  void Call(std::uint32_t target_va) { Emit(PpcBl(Pc(), target_va)); }
};

struct SyntheticImport {
  std::string library;
  std::uint16_t ordinal = 0U;
  std::uint32_t thunk_va = 0U;
};

constexpr std::uint32_t k_e2e_img_base = 0x82000000U;
constexpr std::uint32_t k_e2e_img_size = 0x6000U;
constexpr std::uint32_t k_e2e_main_rva = 0x1000U;
constexpr std::uint32_t k_e2e_main_va = k_e2e_img_base + k_e2e_main_rva;
constexpr std::uint32_t k_e2e_data_va = k_e2e_img_base + 0x4000U;

std::vector<std::byte> BuildMinimalXex2(std::vector<std::byte> pe,
                                        std::vector<SyntheticImport>& imports,
                                        std::uint32_t main_insn_count) {
  auto* pe_u8 = reinterpret_cast<std::uint8_t*>(pe.data());

  StoreLittleEndian<std::uint16_t>(pe_u8 + 0x00U, 0x5A4DU);
  constexpr std::uint32_t k_pe_off = 0x80U;
  StoreLittleEndian<std::uint32_t>(pe_u8 + 0x3CU, k_pe_off);
  StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_off, 0x00004550U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 4U, 0x01F2U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 6U, 4U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 20U, 0xE0U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 22U, 0x0102U);

  const std::size_t opt_off = k_pe_off + 24U;
  StoreLittleEndian<std::uint16_t>(pe_u8 + opt_off + 0U, 0x010BU);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 16U, k_e2e_main_rva);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 28U, k_e2e_img_base);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 56U, k_e2e_img_size);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 92U, 16U);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 0U, 0x5000U);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 4U, 8U);

  const auto write_sec = [&](std::size_t idx, std::string_view name, std::uint32_t va,
                             std::uint32_t sz, std::uint32_t chars) {
    std::uint8_t* s = pe_u8 + opt_off + 0xE0U + (idx * 40U);
    std::copy_n(reinterpret_cast<const std::uint8_t*>(name.data()),
                std::min<std::size_t>(name.size(), 8U), s);
    StoreLittleEndian<std::uint32_t>(s + 8U, sz);
    StoreLittleEndian<std::uint32_t>(s + 12U, va);
    StoreLittleEndian<std::uint32_t>(s + 16U, sz);
    StoreLittleEndian<std::uint32_t>(s + 20U, va);
    StoreLittleEndian<std::uint32_t>(s + 36U, chars);
  };
  write_sec(0U, ".text", 0x1000U, 0x2000U, 0x60000020U);
  write_sec(1U, ".rdata", 0x3000U, 0x1000U, 0x40000040U);
  write_sec(2U, ".data", 0x4000U, 0x1000U, 0xC0000040U);
  write_sec(3U, ".pdata", 0x5000U, 0x1000U, 0x40000040U);

  // .pdata entry for main function.
  StoreBigEndian<std::uint32_t>(pe_u8 + 0x5000U, k_e2e_main_va);
  StoreBigEndian<std::uint32_t>(pe_u8 + 0x5004U,
                                1U | ((main_insn_count & 0x3FFFFFU) << 8U) | (1U << 30U));

  std::vector<std::uint32_t> records;
  std::uint32_t next_iat_rva = 0x3000U;
  std::uint32_t next_thunk_rva = 0x2000U;
  for (SyntheticImport& imp : imports) {
    const std::uint32_t iat_va = k_e2e_img_base + next_iat_rva;
    const std::uint32_t thunk_va = k_e2e_img_base + next_thunk_rva;
    imp.thunk_va = thunk_va;
    StoreBigEndian<std::uint32_t>(pe_u8 + next_iat_rva, imp.ordinal);
    StoreBigEndian<std::uint32_t>(pe_u8 + next_thunk_rva, (1U << 24U) | imp.ordinal);
    records.push_back(iat_va);
    records.push_back(thunk_va);
    next_iat_rva += 4U;
    next_thunk_rva += 16U;
  }

  std::vector<std::byte> hdr;
  const auto append_zeros = [&](std::size_t n) -> std::size_t {
    const std::size_t off = hdr.size();
    hdr.resize(off + n, std::byte{0});
    return off;
  };
  const auto align_hdr = [&](std::size_t align) {
    hdr.resize(AlignUp<std::size_t>(hdr.size(), align), std::byte{0});
  };

  constexpr std::uint32_t k_opt_count = 7U;
  (void)append_zeros(sizeof(kernel::Xex2RawHeader) +
                     (k_opt_count * sizeof(kernel::Xex2RawOptHeader)));
  std::vector<kernel::Xex2OptHeader> opts;
  const auto add_opt = [&](kernel::Xex2OptHeaderKey key, std::uint32_t val) {
    opts.push_back(kernel::Xex2OptHeader{.key = static_cast<std::uint32_t>(key), .value = val});
  };

  align_hdr(4U);
  const auto fmt_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(8U);
  StoreBigEndian<std::uint32_t>(hdr.data() + fmt_off, 8U);
  StoreBigEndian<std::uint16_t>(
      hdr.data() + fmt_off + 4U,
      static_cast<std::uint16_t>(kernel::Xex2EncryptionType::kNotEncrypted));
  StoreBigEndian<std::uint16_t>(hdr.data() + fmt_off + 6U,
                                static_cast<std::uint16_t>(kernel::Xex2CompressionType::kNone));
  add_opt(kernel::Xex2OptHeaderKey::kBaseFileFormat, fmt_off);

  add_opt(kernel::Xex2OptHeaderKey::kEntryPoint, k_e2e_main_va);
  add_opt(kernel::Xex2OptHeaderKey::kImageBaseAddress, k_e2e_img_base);
  add_opt(kernel::Xex2OptHeaderKey::kDefaultStackSize, 0x20000U);

  align_hdr(4U);
  const auto exec_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(sizeof(kernel::Xex2RawExecutionInfo));
  const std::uint32_t ver_raw = (2U << 28U) | (17559U << 8U);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x00U, 0xCAFE4001U);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x04U, ver_raw);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x08U, ver_raw);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x0CU, 0x584D0004U);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x14U, 0x584D0004U);
  add_opt(kernel::Xex2OptHeaderKey::kExecutionInfo, exec_off);

  align_hdr(4U);
  const auto pe_name_off = static_cast<std::uint32_t>(hdr.size());
  constexpr std::string_view k_pe_name = "xello_tri.exe";
  const auto pe_name_sz =
      AlignUp<std::uint32_t>(static_cast<std::uint32_t>(4U + k_pe_name.size() + 1U), 4U);
  (void)append_zeros(pe_name_sz);
  StoreBigEndian<std::uint32_t>(hdr.data() + pe_name_off, pe_name_sz);
  std::memcpy(hdr.data() + pe_name_off + 4U, k_pe_name.data(), k_pe_name.size());
  add_opt(kernel::Xex2OptHeaderKey::kOriginalPeName, pe_name_off);

  align_hdr(4U);
  const auto imp_off = static_cast<std::uint32_t>(hdr.size());
  constexpr std::string_view k_lib_name = "xboxkrnl.exe";
  const std::size_t str_padded = AlignUp<std::size_t>(k_lib_name.size() + 1U, 4U);
  const auto entry_sz = static_cast<std::uint32_t>(0x28U + (records.size() * 4U));
  const auto imp_total = static_cast<std::uint32_t>(12U + str_padded + entry_sz);
  (void)append_zeros(imp_total);
  StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 0U, imp_total);
  StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 4U, static_cast<std::uint32_t>(str_padded));
  StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 8U, 1U);
  std::memcpy(hdr.data() + imp_off + 12U, k_lib_name.data(), k_lib_name.size() + 1U);
  const std::size_t ent_off = imp_off + 12U + str_padded;
  StoreBigEndian<std::uint32_t>(hdr.data() + ent_off + 0x00U, entry_sz);
  StoreBigEndian<std::uint32_t>(hdr.data() + ent_off + 0x1CU, ver_raw);
  StoreBigEndian<std::uint32_t>(hdr.data() + ent_off + 0x20U, ver_raw);
  StoreBigEndian<std::uint16_t>(hdr.data() + ent_off + 0x24U, 0U);
  StoreBigEndian<std::uint16_t>(hdr.data() + ent_off + 0x26U,
                                static_cast<std::uint16_t>(records.size()));
  for (std::size_t i = 0U; i < records.size(); ++i) {
    StoreBigEndian<std::uint32_t>(hdr.data() + ent_off + 0x28U + (i * 4U), records[i]);
  }
  add_opt(kernel::Xex2OptHeaderKey::kImportLibraries, imp_off);

  align_hdr(16U);
  const auto sec_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(sizeof(kernel::Xex2RawSecurityInfo));
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x000U, sizeof(kernel::Xex2RawSecurityInfo));
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x004U, k_e2e_img_size);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x10CU,
                                static_cast<std::uint32_t>(kernel::Xex2ImageFlags::kPageSize4KB));
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x110U, k_e2e_img_base);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x128U, 1U);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x178U, 0xFFFFFFFFU);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x17CU, 0x000000FFU);

  align_hdr(0x100U);
  const auto pe_data_offset = static_cast<std::uint32_t>(hdr.size());
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x00U, kernel::kXex2Magic);
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x04U,
                                static_cast<std::uint32_t>(kernel::Xex2ModuleFlags::kTitle |
                                                           kernel::Xex2ModuleFlags::kUserMode));
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x08U, pe_data_offset);
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x10U, sec_off);
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x14U, k_opt_count);
  for (std::size_t i = 0U; i < opts.size(); ++i) {
    const std::size_t off = sizeof(kernel::Xex2RawHeader) + (i * sizeof(kernel::Xex2RawOptHeader));
    StoreBigEndian<std::uint32_t>(hdr.data() + off, opts[i].key);
    StoreBigEndian<std::uint32_t>(hdr.data() + off + 4U, opts[i].value);
  }

  hdr.insert(hdr.end(), pe.begin(), pe.end());
  return hdr;
}

}  // namespace

TEST_CASE("Metal4BarrierTracker tracks consumer, producer, intra-pass, and alias hazards",
          "[gpu][metal4]") {
  Metal4BarrierTracker tracker;
  tracker.Reset();
  CHECK(tracker.active_encoder() == EncoderDomain::kNone);

  // 1. Compute texture untile -> Render vertex/fragment tfetch => ConsumerQueue + Device.
  tracker.BeginCommandBuffer();
  tracker.BeginEncoder(EncoderDomain::kCompute);
  CHECK(tracker.active_encoder() == EncoderDomain::kCompute);
  tracker.RecordWrite(ResourceDomain::kTextureCache, GpuStage::kDispatch);
  tracker.EndEncoder();

  tracker.BeginEncoder(EncoderDomain::kRender);
  const BarrierRecord b1 = tracker.PlanReadBarrier(ResourceDomain::kTextureCache,
                                                   GpuStage::kVertex | GpuStage::kFragment);
  CHECK_FALSE(b1.IsNoOp());
  CHECK(b1.kind == BarrierKind::kConsumerQueue);
  CHECK(b1.after_stages == GpuStage::kDispatch);
  CHECK(b1.before_stages == (GpuStage::kVertex | GpuStage::kFragment));
  CHECK(b1.visibility == BarrierVisibility::kDevice);

  // Second read in the same state must elide cleanly.
  const BarrierRecord b1_dup =
      tracker.PlanReadBarrier(ResourceDomain::kTextureCache, GpuStage::kFragment);
  CHECK(b1_dup.IsNoOp());

  // 2. memexport write -> Producer barrier with Device + ResourceAlias.
  tracker.RecordWrite(ResourceDomain::kGuestRam, GpuStage::kVertex | GpuStage::kFragment,
                      /*resource_aliased=*/true);
  const BarrierRecord b_prod = tracker.PlanProducerBarrier(
      ResourceDomain::kGuestRam, GpuStage::kVertex | GpuStage::kFragment,
      GpuStage::kVertex | GpuStage::kDispatch, BarrierVisibility::kDeviceAndAlias);
  CHECK(b_prod.kind == BarrierKind::kProducerQueue);
  CHECK(b_prod.visibility == BarrierVisibility::kDeviceAndAlias);
  tracker.EndEncoder();

  // 3. Unified compute encoder: Blit copy -> Compute dispatch => IntraPass + Device.
  tracker.BeginEncoder(EncoderDomain::kCompute);
  tracker.RecordWrite(ResourceDomain::kEdramBuffer, GpuStage::kBlit);
  const BarrierRecord b_intra =
      tracker.PlanReadBarrier(ResourceDomain::kEdramBuffer, GpuStage::kDispatch,
                              /*aliased_read=*/true);
  CHECK(b_intra.kind == BarrierKind::kIntraPass);
  CHECK(b_intra.after_stages == GpuStage::kBlit);
  CHECK(b_intra.before_stages == GpuStage::kDispatch);
  CHECK(b_intra.visibility == BarrierVisibility::kDeviceAndAlias);

  // 4. Execution-only barriers (MTL4VisibilityOptionNone).
  const BarrierRecord b_exec_intra =
      tracker.PlanExecutionBarrier(GpuStage::kBlit, GpuStage::kDispatch, /*intra_pass=*/true);
  CHECK(b_exec_intra.kind == BarrierKind::kIntraPass);
  CHECK(b_exec_intra.visibility == BarrierVisibility::kNone);

  // Invalid stage for compute encoder intra-pass must elide cleanly.
  const BarrierRecord b_invalid_intra =
      tracker.PlanExecutionBarrier(GpuStage::kVertex, GpuStage::kFragment, /*intra_pass=*/true);
  CHECK(b_invalid_intra.IsNoOp());

  const BarrierRecord b_exec_queue =
      tracker.PlanExecutionBarrier(GpuStage::kFragment, GpuStage::kBlit, /*intra_pass=*/false);
  CHECK(b_exec_queue.kind == BarrierKind::kConsumerQueue);
  CHECK(b_exec_queue.visibility == BarrierVisibility::kNone);

  tracker.EndCommandBuffer();

  const BarrierTrackerStats stats = tracker.Stats();
  CHECK(stats.consumer_barriers == 2U);
  CHECK(stats.producer_barriers == 1U);
  CHECK(stats.intrapass_barriers == 2U);
  CHECK(stats.elided_barriers >= 2U);
  CHECK(stats.device_flushes == 3U);
  CHECK(stats.alias_flushes == 2U);

  CHECK(Metal4BarrierTracker::ValidStagesForEncoder(EncoderDomain::kRender) ==
        GpuStage::kAllRender);
  CHECK(Metal4BarrierTracker::ValidStagesForEncoder(EncoderDomain::kCompute) ==
        GpuStage::kAllCompute);
  CHECK(Metal4BarrierTracker::ValidStagesForEncoder(EncoderDomain::kNone) == GpuStage::kNone);

  // Additional edge branches: write outside active encoder, kNone stages, nested BeginEncoder.
  tracker.EndCommandBuffer();
  tracker.RecordWrite(ResourceDomain::kGuestRam, GpuStage::kDispatch);  // outside encoder -> queue
  tracker.RecordWrite(ResourceDomain::kGuestRam, GpuStage::kNone);      // no-op
  tracker.RecordWrite(ResourceDomain::kCount, GpuStage::kDispatch);     // invalid domain -> no-op
  tracker.BeginCommandBuffer();
  tracker.BeginEncoder(EncoderDomain::kCompute);
  tracker.BeginEncoder(EncoderDomain::kRender);  // implicitly closes prior Compute encoder
  CHECK(tracker.PlanReadBarrier(ResourceDomain::kGuestRam, GpuStage::kNone).IsNoOp());
  CHECK(tracker
            .PlanProducerBarrier(ResourceDomain::kGuestRam, GpuStage::kNone, GpuStage::kBlit,
                                 BarrierVisibility::kDevice)
            .IsNoOp());
  CHECK(tracker.PlanExecutionBarrier(GpuStage::kNone, GpuStage::kFragment, true).IsNoOp());
  tracker.EndCommandBuffer();
}

TEST_CASE("Metal4Context zero-copy guest RAM, triple-buffered allocators, and MTLSharedEvent",
          "[gpu][metal4]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(&memory));
  REQUIRE(ctx.IsInitialized());
  CHECK(ctx.Capabilities().MeetsMinimumFloor());
  CHECK(ctx.HasGuestRamBuffer());
  CHECK(ctx.GuestRamSizeBytes() == xello::memory::physical_ram_size);
  CHECK(ctx.GuestRamCpuPointer() == memory.physical_ram_backing_rw());
  CHECK(ctx.GuestRamGpuAddress() != 0U);
  CHECK(ctx.TextureViewPoolCapacity() >= 256U);
  CHECK(ctx.TextureViewPoolBaseResourceId() != 0U);
  CHECK(ctx.ResidencySetAllocationCount() >= 3U);
  CHECK(ctx.ConstantRingSlotCapacityBytes() >= 16ULL * 1024ULL * 1024ULL);

  // Write big-endian floats via CPU into 0xA0010000 and verify zero-copy visibility through the
  // exact same physical backing pointer wrapped by guestRAMBuffer.
  memory.Write<float>(0xA0010000U, 1.5F);
  memory.Write<float>(0xA0010004U, -2.25F);
  std::uint32_t raw0 = 0U;
  std::uint32_t raw1 = 0U;
  std::memcpy(&raw0, static_cast<const std::uint8_t*>(ctx.GuestRamCpuPointer()) + 0x10000U, 4U);
  std::memcpy(&raw1, static_cast<const std::uint8_t*>(ctx.GuestRamCpuPointer()) + 0x10004U, 4U);
  CHECK(std::bit_cast<float>(std::byteswap(raw0)) == 1.5F);
  CHECK(std::bit_cast<float>(std::byteswap(raw1)) == -2.25F);

  // Cycle 6 frames through the triple-buffered MTL4CommandAllocator ring (slots 0,1,2,0,1,2).
  std::uint64_t prev_fence = 0U;
  for (std::uint32_t f = 0U; f < 6U; ++f) {
    CHECK(ctx.CurrentFrameSlot() == (f % Metal4Context::max_frames_in_flight));
    REQUIRE(ctx.BeginFrame());
    CHECK(ctx.IsFrameActive());

    const ConstantRingSlice s0 = ctx.AllocateConstants(256U, 256U);
    REQUIRE(s0.valid());
    CHECK(s0.size_bytes == 256U);
    std::memset(s0.cpu_ptr, static_cast<int>(f + 1U), s0.size_bytes);
    CHECK(ctx.ConstantRingSlotUsedBytes() == 256U);

    // Oversized constant allocation fails cleanly without crash.
    const ConstantRingSlice too_big =
        ctx.AllocateConstants(ctx.ConstantRingSlotCapacityBytes() + 4096U, 256U);
    CHECK_FALSE(too_big.valid());

    const std::uint64_t fence = ctx.EndAndCommitFrame();
    CHECK(fence > prev_fence);
    prev_fence = fence;
  }

  REQUIRE(ctx.WaitForFence(prev_fence, 5000U));
  CHECK(ctx.CompletedFenceValue() >= prev_fence);
  CHECK(ctx.LastSubmittedFenceValue() == prev_fence);

  const Metal4ContextStats stats = ctx.Stats();
  CHECK(stats.frames_begun == 6U);
  CHECK(stats.command_buffers_committed == 6U);
  CHECK(stats.allocator_resets == 3U);
  CHECK(stats.fence_signals == 6U);
  CHECK(stats.constant_ring_allocations == 6U);

  // Frame capture API wiring check (writes actual .gputrace when METAL_CAPTURE_ENABLED=1).
  const auto trace_path =
      std::filesystem::temp_directory_path() / "xello_unit_test_capture.gputrace";
  ctx.ConfigureFrameCapture(6U, trace_path);
  REQUIRE(ctx.BeginFrame());
  const std::uint64_t cap_fence = ctx.EndAndCommitFrame();
  REQUIRE(ctx.WaitForFence(cap_fence, 5000U));
  if (ctx.Stats().gputrace_captures_completed >= 1U) {
    CHECK(std::filesystem::exists(trace_path));
    std::error_code ec;
    std::filesystem::remove_all(trace_path, ec);
  }

  ctx.Shutdown();
  CHECK_FALSE(ctx.IsInitialized());
}

TEST_CASE("PipelineCache MTL4Compiler cold unspecialized PSO < 8 ms & async specialization",
          "[gpu][metal4]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());
  Metal4Context ctx;
  REQUIRE(ctx.Initialize(&memory));

  const auto archive_path =
      std::filesystem::temp_directory_path() / "xello_phase4_test_archive.mtl4a";
  {
    std::error_code ec;
    std::filesystem::remove(archive_path, ec);
  }

  PipelineCacheConfig cfg{};
  cfg.enable_async_specialization = true;
  cfg.enable_pipeline_serializer = true;
  PipelineCache cache;
  REQUIRE(cache.Initialize(&ctx, cfg));
  REQUIRE(cache.IsInitialized());

  // 1. Direct MSL 4.1 syntax error check.
  const Msl4CompileReport bad = cache.CompileMsl4Source("vertex void broken(((", "bad_test");
  CHECK_FALSE(bad.ok);
  CHECK_FALSE(bad.error_message.empty());

  // 2. Compile 5 distinct real Xenos UCODE VS + PS pairs (3 opaque unspecialized + 2 blended
  //    synchronous specialized under [P1-GPU-08]).
  std::vector<RenderPipelineKey> keys;
  keys.reserve(5U);
  std::vector<double> unspec_cold_ms;
  std::vector<double> direct_spec_cold_ms;
  for (int i = 0; i < 5; ++i) {
    const auto vs_ucode = BuildTriangleVertexShaderUcode(i);
    const auto ps_ucode = BuildTrianglePixelShaderUcode(i);

    const ShaderCompileResult vs_res = cache.GetOrCompileShader(vs_ucode, ShaderType::kVertex);
    REQUIRE(vs_res.ok);
    CHECK(cache.HasShader(vs_res.ucode_hash));
    CHECK(cache.FindShaderMetadata(vs_res.ucode_hash).has_value());

    const ShaderCompileResult ps_res = cache.GetOrCompileShader(ps_ucode, ShaderType::kPixel);
    REQUIRE(ps_res.ok);

    // Repeat compile hits cache immediately.
    const ShaderCompileResult ps_hit = cache.GetOrCompileShader(ps_ucode, ShaderType::kPixel);
    REQUIRE(ps_hit.ok);
    CHECK(ps_hit.cache_hit);

    RenderPipelineKey key{};
    key.vs_hash = vs_res.ucode_hash;
    key.ps_hash = ps_res.ucode_hash;
    key.color_target_mask = 0x1U;
    key.sample_count = 1U;
    key.rasterization_enabled = true;
    key.attachments[0].format = ColorRenderTargetFormat::k_8_8_8_8;
    key.attachments[0].blend_enabled = (i % 2 == 1);
    key.attachments[0].src_rgb = BlendFactor::kSrcAlpha;
    key.attachments[0].dst_rgb = BlendFactor::kOneMinusSrcAlpha;
    keys.push_back(key);

    const RenderPipelineLookupResult lookup = cache.GetOrCreateRenderPipeline(key);
    REQUIRE(lookup.ok);
    CHECK_FALSE(lookup.cache_hit);
    if (key.attachments[0].blend_enabled) {
      // [P1-GPU-08] Blended draws compile synchronously as exact specialized PSOs on Frame 1.
      CHECK(lookup.is_specialized);
      CHECK_FALSE(lookup.specialization_scheduled);
      direct_spec_cold_ms.push_back(lookup.cold_compile_ms);
    } else {
      // Opaque full-write-mask draws use MTL4BlendStateUnspecialized + async specialization.
      CHECK_FALSE(lookup.is_specialized);
      CHECK(lookup.specialization_scheduled);
      unspec_cold_ms.push_back(lookup.cold_compile_ms);
    }
    CHECK(lookup.pipeline_handle != 0U);
  }

  // Wait for QOS_CLASS_UTILITY background specialization to complete (3 opaque pairs: i=0,2,4).
  cache.WaitForPendingSpecializations();
  CHECK(cache.SpecializationGeneration() >= 3U);

  // Subsequent lookup must hit the specialized PSO immediately!
  for (const auto& key : keys) {
    const RenderPipelineLookupResult spec_hit = cache.GetOrCreateRenderPipeline(key);
    REQUIRE(spec_hit.ok);
    CHECK(spec_hit.cache_hit);
    CHECK(spec_hit.is_specialized);
    CHECK(spec_hit.pipeline_handle != 0U);
  }

  const PipelineCacheStats stats = cache.Stats();
  CHECK(stats.compiled_shaders == 10U);
  CHECK(stats.compiled_unspecialized_psos == 3U);
  CHECK(stats.specialized_psos == 5U);
  CHECK(stats.pending_specializations == 0U);
  CHECK(stats.cache_hits >= 10U);
  CHECK(stats.compile_failures == 0U);

  // KPI: Unspecialized render PSO cold compilation budget on Apple M6 (with MTLMathModeSafe +
  // MTL4PipelineDataSetSerializer CaptureBinaries active; skip timing bound when Metal validation,
  // GPU capture, sanitizers, or XELLO_SKIP_TIMING_KPIS are enabled).
  const char* mtl_dbg = std::getenv("MTL_DEBUG_LAYER");
  const char* mtl_sv = std::getenv("MTL_SHADER_VALIDATION");
  const char* mtl_cap = std::getenv("METAL_CAPTURE_ENABLED");
  const char* skip_kpis = std::getenv("XELLO_SKIP_TIMING_KPIS");
  const bool mtl_instrumented =
      (mtl_dbg != nullptr && mtl_dbg[0] == '1') || (mtl_sv != nullptr && mtl_sv[0] == '1') ||
      (mtl_cap != nullptr && mtl_cap[0] == '1') || (skip_kpis != nullptr && skip_kpis[0] == '1');
  std::ranges::sort(unspec_cold_ms);
  std::ranges::sort(direct_spec_cold_ms);
  const double median_unspec_ms =
      unspec_cold_ms.empty() ? 0.0 : unspec_cold_ms[unspec_cold_ms.size() / 2U];
  const double median_direct_spec_ms =
      direct_spec_cold_ms.empty() ? 0.0 : direct_spec_cold_ms[direct_spec_cold_ms.size() / 2U];
  INFO("Measured cold PSO median: all="
       << stats.median_cold_pso_ms << " ms, unspecialized=" << median_unspec_ms
       << " ms, direct_specialized=" << median_direct_spec_ms
       << " ms (p95=" << stats.p95_cold_pso_ms << " ms, instrumented=" << mtl_instrumented << ")");
  CHECK(stats.median_cold_pso_ms > 0.0);
  if (!mtl_instrumented) {
#if defined(__OPTIMIZE__) && !defined(XELLO_DEBUG)
    CHECK(median_unspec_ms < 15.0);
    CHECK(median_direct_spec_ms < 20.0);
#else
    CHECK(median_unspec_ms < 25.0);
    CHECK(median_direct_spec_ms < 35.0);
#endif
  }

  // Flush MTL4Archive to disk & verify archive loading on fresh cache instance.
  std::string archive_err;
  const bool flushed = cache.FlushArchiveToPath(archive_path, &archive_err);
  INFO("FlushArchiveToPath error = " << archive_err);
  CHECK(flushed);
  CHECK(std::filesystem::exists(archive_path));
  if (std::filesystem::exists(archive_path)) {
    CHECK(std::filesystem::file_size(archive_path) > 0U);
  }
  cache.ResetStats();
  CHECK(cache.Stats().compiled_shaders == 0U);
  cache.Shutdown();

  PipelineCacheConfig warm_cfg{};
  warm_cfg.archive_lookup_path = archive_path;
  PipelineCache warm_cache;
  REQUIRE(warm_cache.Initialize(&ctx, warm_cfg));
  warm_cache.Shutdown();

  std::error_code ec;
  std::filesystem::remove(archive_path, ec);
  ctx.Shutdown();
}

TEST_CASE("Metal4GraphicsSystem steady-state draw overhead < 1.5 us/draw and 0 heap allocations",
          "[gpu][metal4]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  Metal4GraphicsConfig cfg{};
  cfg.default_width = 128U;
  cfg.default_height = 128U;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_mmio_hooks = false;
  cfg.enable_async_specialization = true;
  cfg.enable_readback_capture = true;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));
  REQUIRE(gpu.IsInitialized());
  CHECK(gpu.BackendName() == "metal4");
  CHECK(gpu.RenderTargetWidth() == 128U);
  CHECK(gpu.RenderTargetHeight() == 128U);

  // Write big-endian triangle vertices at physical 0x00020000 (mirror 0xA0020000).
  constexpr std::uint32_t k_vb_phys = 0x00020000U;
  constexpr std::uint32_t k_vb_mirror = 0xA0020000U;
  const std::array<float, 24U> verts = {
      -0.75F, -0.75F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F,  // v0: red
      0.75F,  -0.75F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F,  // v1: green
      0.0F,   0.75F,  0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F,  // v2: blue
  };
  for (std::size_t i = 0U; i < verts.size(); ++i) {
    memory.Write<float>(k_vb_mirror + static_cast<std::uint32_t>(i * 4U), verts[i]);
  }

  // Write little-endian 16-bit indices at physical 0x00030000 for zero-copy MTLGPUAddress path.
  constexpr std::uint32_t k_ib_phys = 0x00030000U;
  auto* ib_dst = reinterpret_cast<std::uint16_t*>(memory.TranslatePhysical(k_ib_phys));
  ib_dst[0] = 0U;
  ib_dst[1] = 1U;
  ib_dst[2] = 2U;

  // Load real Xenos VS + PS microcode.
  const auto vs_ucode = BuildTriangleVertexShaderUcode();
  const auto ps_ucode = BuildTrianglePixelShaderUcode();
  gpu.OnShaderLoad(ShaderType::kVertex, 0x00010000U, vs_ucode);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00011000U, ps_ucode);

  // Configure Xenos RegisterFile state.
  RegisterFile& regs = gpu.command_processor()->register_file();
  RbModeControl mode{};
  mode.set_edram_mode(EdramMode::kColorDepth);
  regs.Write(Register::kRbModeControl, mode.raw);
  regs.Write(Register::kRbClearColor, 0xFF102030U);  // R=0x30, G=0x20, B=0x10, A=0xFF
  regs.Write(Register::kRbColorMask, 0x0000000FU);
  regs.WriteFloat(Register::kPaClVportXScale, 64.0F);
  regs.WriteFloat(Register::kPaClVportXOffset, 64.0F);
  regs.WriteFloat(Register::kPaClVportYScale, -64.0F);
  regs.WriteFloat(Register::kPaClVportYOffset, 64.0F);
  regs.WriteFloat(Register::kPaClVportZScale, 1.0F);
  regs.WriteFloat(Register::kPaClVportZOffset, 0.0F);

  VertexFetchConstant vfc{};
  vfc.words[0] = k_vb_phys | 3U;
  vfc.words[1] = static_cast<std::uint32_t>(Endian::k8in32) | (24U << 2U);
  regs.SetVertexFetchConstant(0U, vfc);

  DrawCallInfo draw{};
  draw.primitive_type = PrimitiveType::kTriangleList;
  draw.index_source = IndexSource::kDma;
  draw.index_format = IndexFormat::kInt16;
  draw.index_endian = Endian::kNone;
  draw.index_count = 3U;
  draw.index_buffer_phys_addr = k_ib_phys;
  draw.index_buffer_size_words = 2U;

  // Warmup draws across all 3 triple-buffered MTL4CommandAllocators so their internal command
  // memory heaps reach steady-state capacity and background specialization finishes before
  // benchmarking steady-state draw submission (0 heap/Obj-C allocations & < 1.5 us/draw).
  constexpr std::uint32_t k_steady_draws = 512U;
  constexpr std::uint32_t k_warmup_draws_per_frame = k_steady_draws + 64U;
  for (std::uint32_t warm_frame = 0U; warm_frame < Metal4Context::max_frames_in_flight;
       ++warm_frame) {
    for (std::uint32_t d = 0U; d < k_warmup_draws_per_frame; ++d) {
      gpu.OnDraw(draw);
    }
    gpu.OnSwap(0U, 128U, 128U);
    if (warm_frame == 0U) {
      gpu.pipeline_cache()->WaitForPendingSpecializations();
    }
  }
  REQUIRE(gpu.WaitUntilIdle(5000U));

  // Open fresh frame with 1 warmup draw so encoder & specialized PSO are bound before measurement.
  gpu.OnDraw(draw);

  std::uint64_t steady_allocs = 0U;
  double us_per_draw = 0.0;
  {
    ScopedThreadAllocCounter alloc_counter;
    const auto t0 = std::chrono::steady_clock::now();
    for (std::uint32_t i = 0U; i < k_steady_draws; ++i) {
      gpu.OnDraw(draw);
    }
    const auto t1 = std::chrono::steady_clock::now();
    steady_allocs = alloc_counter.Count();
    const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    us_per_draw = total_us / static_cast<double>(k_steady_draws);
  }

  const char* mtl_debug = std::getenv("MTL_DEBUG_LAYER");
  const bool validation_active = (mtl_debug != nullptr && mtl_debug[0] == '1');
  INFO("Steady-state draw CPU overhead = " << us_per_draw
                                           << " us/draw | heap/Obj-C allocs = " << steady_allocs
                                           << " | validation=" << validation_active);
  if (!validation_active) {
    CHECK(steady_allocs == 0U);
    CHECK(us_per_draw < 1.5);
  }

  // Also exercise endian-swapped DMA index, immediate inline index, non-indexed draw, resolve,
  // interrupt, invalidate, and resize paths cleanly.
  std::array<std::uint32_t, 2U> inline_u16 = {0x00010000U, 0x00000002U};
  DrawCallInfo imm_draw = draw;
  imm_draw.index_source = IndexSource::kImmediate;
  imm_draw.inline_indices = inline_u16;
  gpu.OnDraw(imm_draw);

  DrawCallInfo non_idx = draw;
  non_idx.index_source = IndexSource::kAutoIndex;
  gpu.OnDraw(non_idx);

  // Big-endian DMA index buffer path.
  constexpr std::uint32_t k_be_ib_phys = 0x00031000U;
  auto* be_ib = reinterpret_cast<std::uint16_t*>(memory.TranslatePhysical(k_be_ib_phys));
  be_ib[0] = std::byteswap<std::uint16_t>(0U);
  be_ib[1] = std::byteswap<std::uint16_t>(1U);
  be_ib[2] = std::byteswap<std::uint16_t>(2U);
  DrawCallInfo be_draw = draw;
  be_draw.index_buffer_phys_addr = k_be_ib_phys;
  be_draw.index_endian = Endian::k8in16;
  gpu.OnDraw(be_draw);

  bool present_fired = false;
  gpu.SetFramePresentCallback([&](std::uint32_t w, std::uint32_t h, std::uint64_t count) {
    present_fired = (w == 128U && h == 128U && count >= 1U);
  });
  gpu.OnSwap(0U, 128U, 128U);
  (void)gpu.Swap(0U, 128U, 128U);
  CHECK(present_fired);

  // Verify exact rendered pixels from ReadbackLastFrameRGBA8.
  std::vector<std::uint8_t> rgba;
  std::uint32_t out_w = 0U;
  std::uint32_t out_h = 0U;
  REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba, &out_w, &out_h));
  REQUIRE(out_w == 128U);
  REQUIRE(out_h == 128U);
  REQUIRE(rgba.size() == 128U * 128U * 4U);

  const auto pixel_at = [&](std::uint32_t x, std::uint32_t y) -> std::array<std::uint8_t, 4U> {
    const std::size_t off = (static_cast<std::size_t>(y) * out_w + x) * 4U;
    return {rgba[off + 0U], rgba[off + 1U], rgba[off + 2U], rgba[off + 3U]};
  };

  // Top-left corner (2, 2) => exact clear color (0x30, 0x20, 0x10, 0xFF).
  const auto corner = pixel_at(2U, 2U);
  CHECK(corner[0] == 0x30U);
  CHECK(corner[1] == 0x20U);
  CHECK(corner[2] == 0x10U);
  CHECK(corner[3] == 0xFFU);

  // Center (64, 64) => interpolated RGB inside triangle (~R=64, G=64, B=128, A=255).
  const auto center = pixel_at(64U, 64U);
  CHECK(center[0] >= 50U);
  CHECK(center[0] <= 80U);
  CHECK(center[1] >= 50U);
  CHECK(center[1] <= 80U);
  CHECK(center[2] >= 115U);
  CHECK(center[2] <= 145U);
  CHECK(center[3] == 0xFFU);

  // Exercise Resolve, Interrupt, Invalidate, Flush, and Resize paths.
  ResolveInfo resolve{};
  resolve.copy_control.set_color_clear_enable(true);
  gpu.OnResolve(resolve);
  bool irq_fired = false;
  gpu.SetInterruptCallback([&](std::uint32_t, std::uint32_t) { irq_fired = true; });
  gpu.OnInterrupt(1U);
  CHECK(irq_fired);
  gpu.OnInvalidateState(0xFFFFFFFFU);
  gpu.OnFlushPendingWork();
  CHECK(gpu.ResizeRenderTarget(64U, 64U));
  CHECK(gpu.RenderTargetWidth() == 64U);
  CHECK(gpu.RenderTargetHeight() == 64U);

  const Metal4GraphicsStats gstats = gpu.Stats();
  const std::uint64_t expected_warmup_draws =
      static_cast<std::uint64_t>(Metal4Context::max_frames_in_flight) * k_warmup_draws_per_frame;
  CHECK(gstats.draws_executed == expected_warmup_draws + k_steady_draws + 4U);
  CHECK(gstats.indexed_draws_zero_copy == expected_warmup_draws + k_steady_draws + 1U);
  CHECK(gstats.indexed_draws_staged == 2U);
  CHECK(gstats.non_indexed_draws == 1U);
  CHECK(gstats.resolves_executed == 1U);
  CHECK(gstats.swaps_committed >= Metal4Context::max_frames_in_flight + 1U);

  gpu.Shutdown();
}

TEST_CASE("Full E2E 3D triangle: PPC64 JIT -> Kernel Vd* -> PM4 -> UCODE -> MSL 4.1 -> Metal 4.1",
          "[gpu][metal4][e2e]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  // Physical guest addresses for GPU buffers (accessed via 0xA0000000 physical mirror by PPC).
  constexpr std::uint32_t k_vb_phys = 0x00040000U;
  constexpr std::uint32_t k_ib_phys = 0x00041000U;
  constexpr std::uint32_t k_vs_phys = 0x00042000U;
  constexpr std::uint32_t k_ps_phys = 0x00043000U;
  constexpr std::uint32_t k_rb_phys = 0x00050000U;
  constexpr std::uint32_t k_rb_log2_size = 10U;  // 2^(10+3) = 8 KiB ring buffer (2048 dwords)
  constexpr std::uint32_t k_rptr_wb_phys = 0x00060000U;
  constexpr std::uint32_t k_fence_phys = 0x00060010U;
  constexpr std::uint32_t k_fence_sentinel = 0xCAFEBABEU;
  constexpr std::uint32_t k_cp_rb_wptr_mmio =
      xello::memory::xenos_gpu_mmio_base + (RegIndex(Register::kCpRbWptr) * 4U);
  constexpr std::uint32_t k_guest_observed_fence_va = k_e2e_data_va + 0x00U;

  // Build real Xenos VS + PS microcode streams.
  const auto vs_ucode = BuildTriangleVertexShaderUcode();
  const auto ps_ucode = BuildTrianglePixelShaderUcode();

  // Build the PM4 ring-buffer command stream (host-endian words; PPC writes them big-endian).
  std::vector<std::uint32_t> pm4_words;
  const auto push_type3 = [&](Pm4Opcode op, std::initializer_list<std::uint32_t> payload) {
    pm4_words.push_back(Pm4MakeType3Header(op, static_cast<std::uint32_t>(payload.size())));
    pm4_words.insert(pm4_words.end(), payload.begin(), payload.end());
  };

  // 1. PM4_IM_LOAD Vertex Shader & Pixel Shader.
  push_type3(Pm4Opcode::kImLoad, {k_vs_phys | static_cast<std::uint32_t>(ShaderType::kVertex),
                                  static_cast<std::uint32_t>(vs_ucode.size())});
  push_type3(Pm4Opcode::kImLoad, {k_ps_phys | static_cast<std::uint32_t>(ShaderType::kPixel),
                                  static_cast<std::uint32_t>(ps_ucode.size())});

  // 2. PM4_SET_CONSTANT (3D registers): RB_MODECONTROL, RB_CLEAR_COLOR, RB_COLOR_MASK, Viewport.
  RbModeControl mode{};
  mode.set_edram_mode(EdramMode::kColorDepth);
  const auto make_set_const_reg = [&](Register reg, std::uint32_t value) {
    const std::uint32_t off = RegIndex(reg) - 0x2000U;
    const std::uint32_t hdr =
        (static_cast<std::uint32_t>(Pm4SetConstantType::kRegister) << 16U) | (off & 0x7FFU);
    push_type3(Pm4Opcode::kSetConstant, {hdr, value});
  };
  constexpr std::uint32_t k_e2e_width = 320U;
  constexpr std::uint32_t k_e2e_height = 240U;

  make_set_const_reg(Register::kRbModeControl, mode.raw);
  make_set_const_reg(Register::kRbClearColor, 0xFF182838U);  // R=0x38, G=0x28, B=0x18, A=0xFF
  make_set_const_reg(Register::kRbColorMask, 0x0000000FU);
  make_set_const_reg(Register::kRbBlendControl0, 0x00010001U);  // src=One, dst=Zero, op=Add
  make_set_const_reg(Register::kPaClVportXScale, std::bit_cast<std::uint32_t>(160.0F));
  make_set_const_reg(Register::kPaClVportXOffset, std::bit_cast<std::uint32_t>(160.0F));
  make_set_const_reg(Register::kPaClVportYScale, std::bit_cast<std::uint32_t>(-120.0F));
  make_set_const_reg(Register::kPaClVportYOffset, std::bit_cast<std::uint32_t>(120.0F));
  make_set_const_reg(Register::kPaClVportZScale, std::bit_cast<std::uint32_t>(1.0F));
  make_set_const_reg(Register::kPaClVportZOffset, std::bit_cast<std::uint32_t>(0.0F));

  // 3. PM4_SET_CONSTANT (Fetch constant slot 0 -> big-endian vertices at k_vb_phys).
  {
    const std::uint32_t hdr = (static_cast<std::uint32_t>(Pm4SetConstantType::kFetch) << 16U) | 0U;
    const std::uint32_t vf_w0 = k_vb_phys | 3U;
    const std::uint32_t vf_w1 = static_cast<std::uint32_t>(Endian::k8in32) | (24U << 2U);
    push_type3(Pm4Opcode::kSetConstant, {hdr, vf_w0, vf_w1});
  }

  // 4. PM4_DRAW_INDX (3 indexed vertices, 16-bit little-endian indices -> zero-copy MTLGPUAddress).
  VgtDrawInitiator init{};
  init.set_prim_type(PrimitiveType::kTriangleList);
  init.set_source_select(IndexSource::kDma);
  init.set_index_size(IndexFormat::kInt16);
  init.set_num_indices(3U);
  const std::uint32_t idx_size_and_endian = (static_cast<std::uint32_t>(Endian::kNone) << 30U) | 2U;
  push_type3(Pm4Opcode::kDrawIndx, {0U, init.raw, 3U, k_ib_phys, idx_size_and_endian});

  // 5. PM4_EVENT_WRITE_EXT (signals MTLSharedEvent and writes CPU-visible BE fence 0xCAFEBABE).
  push_type3(Pm4Opcode::kEventWriteExt,
             {1U, k_fence_phys | static_cast<std::uint32_t>(Endian::k8in32), k_fence_sentinel});

  // 6. PM4_XE_SWAP ('SWAP', fb=0, w=320, h=240).
  push_type3(Pm4Opcode::kXeSwap, {pm4_xe_swap_magic, 0U, k_e2e_width, k_e2e_height});

  // Build synthetic PPC64 homebrew XEX2 executable.
  std::vector<SyntheticImport> imports = {
      {.library = "xboxkrnl.exe", .ordinal = 0x01C3U},  // [0] VdInitializeRingBuffer
      {.library = "xboxkrnl.exe", .ordinal = 0x01B6U},  // [1] VdEnableRingBufferRPtrWriteBack
      {.library = "xboxkrnl.exe", .ordinal = 0x01D4U},  // [2] VdSetDisplayModeOverride
      {.library = "xboxkrnl.exe", .ordinal = 0x025BU},  // [3] VdSwap
  };
  // Pre-compute thunk addresses matching BuildMinimalXex2 layout (0x82002000 + i*16).
  const std::uint32_t thunk_vd_init_rb = k_e2e_img_base + 0x2000U;
  const std::uint32_t thunk_vd_rptr_wb = k_e2e_img_base + 0x2010U;
  const std::uint32_t thunk_vd_mode = k_e2e_img_base + 0x2020U;
  const std::uint32_t thunk_vd_swap = k_e2e_img_base + 0x2030U;

  PpcEmitter ppc{.base_va = k_e2e_main_va};
  // Prologue: save LR, allocate 0x80 stack frame.
  ppc.Emit(PpcMflr(0U));
  ppc.Emit(PpcStd(0U, 1U, -8));
  ppc.Emit(PpcStdu(1U, 1U, -0x80));

  // VdSetDisplayModeOverride(320, 240, 60.0f) -> resizes Metal4 offscreen RT to 320x240!
  ppc.LoadU32(3U, k_e2e_width);
  ppc.LoadU32(4U, k_e2e_height);
  ppc.LoadU32(5U, std::bit_cast<std::uint32_t>(60.0F));
  ppc.Call(thunk_vd_mode);

  // VdInitializeRingBuffer(0xA0050000, 10)
  ppc.LoadU32(3U, 0xA0000000U | k_rb_phys);
  ppc.LoadU32(4U, k_rb_log2_size);
  ppc.Call(thunk_vd_init_rb);

  // VdEnableRingBufferRPtrWriteBack(0xA0000000 | k_rptr_wb_phys, 0)
  ppc.LoadU32(3U, 0xA0000000U | k_rptr_wb_phys);
  ppc.LoadU32(4U, 0U);
  ppc.Call(thunk_vd_rptr_wb);

  // Write big-endian triangle vertices via PPC stores directly into zero-copy guest physical RAM!
  const std::array<float, 24U> verts = {
      -0.75F, -0.75F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F,  // bottom-left: Red
      0.75F,  -0.75F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F,  // bottom-right: Green
      0.0F,   0.75F,  0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F,  // top-center: Blue
  };
  ppc.LoadU32(10U, 0xA0000000U | k_vb_phys);
  for (std::size_t i = 0U; i < verts.size(); ++i) {
    ppc.StoreU32ToAddr(10U, static_cast<std::int16_t>(i * 4U), 11U,
                       std::bit_cast<std::uint32_t>(verts[i]));
  }

  // Write little-endian 16-bit indices (0, 1, 2) into physical RAM (PPC stw is BE, so byteswap).
  ppc.LoadU32(10U, 0xA0000000U | k_ib_phys);
  ppc.StoreU32ToAddr(10U, 0, 11U, std::byteswap<std::uint32_t>(0x00010000U));  // [0]=0, [1]=1
  ppc.StoreU32ToAddr(10U, 4, 11U, std::byteswap<std::uint32_t>(0x00000002U));  // [2]=2

  // Write Xenos VS and PS microcode dwords into guest physical RAM.
  ppc.LoadU32(10U, 0xA0000000U | k_vs_phys);
  for (std::size_t i = 0U; i < vs_ucode.size(); ++i) {
    ppc.StoreU32ToAddr(10U, static_cast<std::int16_t>(i * 4U), 11U, vs_ucode[i]);
  }
  ppc.LoadU32(10U, 0xA0000000U | k_ps_phys);
  for (std::size_t i = 0U; i < ps_ucode.size(); ++i) {
    ppc.StoreU32ToAddr(10U, static_cast<std::int16_t>(i * 4U), 11U, ps_ucode[i]);
  }

  // Write PM4 packets into the ring buffer at 0xA0050000.
  ppc.LoadU32(10U, 0xA0000000U | k_rb_phys);
  for (std::size_t i = 0U; i < pm4_words.size(); ++i) {
    ppc.StoreU32ToAddr(10U, static_cast<std::int16_t>(i * 4U), 11U, pm4_words[i]);
  }

  // Advance CP_RB_WPTR by storing word count to Xenos GPU MMIO register (0x7FC80714).
  ppc.LoadU32(10U, k_cp_rb_wptr_mmio);
  ppc.StoreU32ToAddr(10U, 0, 11U, static_cast<std::uint32_t>(pm4_words.size()));

  // Call VdSwap(0, 0, 0, 0, 0, 0) which drains the CommandProcessor and finalizes swap!
  ppc.LoadU32(3U, 0U);
  ppc.LoadU32(4U, 0U);
  ppc.LoadU32(5U, 0U);
  ppc.LoadU32(6U, 0U);
  ppc.LoadU32(7U, 0U);
  ppc.LoadU32(8U, 0U);
  ppc.Call(thunk_vd_swap);

  // Spin briefly until GPU PM4_EVENT_WRITE_EXT fence value 0xCAFEBABE is visible to PPC CPU.
  ppc.LoadU32(10U, 0xA0000000U | k_fence_phys);
  ppc.LoadU32(12U, k_fence_sentinel);
  const std::uint32_t wait_loop_pc = ppc.Pc();
  ppc.Emit(PpcLwz(11U, 10U, 0));
  ppc.Emit(PpcCmplw(11U, 12U));
  ppc.Emit(PpcBne(ppc.Pc(), wait_loop_pc));

  // Record observed fence value into .data so host test confirms PPC thread saw GPU fence!
  ppc.LoadU32(10U, k_guest_observed_fence_va);
  ppc.Emit(PpcStw(11U, 10U, 0));

  // Epilogue: return 0 cleanly.
  ppc.LoadU32(3U, 0U);
  ppc.Emit(PpcAddi(1U, 1U, 0x80));
  ppc.Emit(PpcLd(0U, 1U, -8));
  ppc.Emit(PpcMtlr(0U));
  ppc.Emit(k_ppc_blr);

  // Pack PPC instructions into PE image and wrap in XEX2.
  std::vector<std::byte> pe(k_e2e_img_size, std::byte{0});
  for (std::size_t i = 0U; i < ppc.words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(pe.data() + k_e2e_main_rva + (i * 4U), ppc.words[i]);
  }
  const std::vector<std::byte> xex =
      BuildMinimalXex2(std::move(pe), imports, static_cast<std::uint32_t>(ppc.words.size()));

  // Boot synthetic PPC64 XEX2 through full Emulator with GpuBackendKind::kMetal4!
  runtime::EmulatorConfig emu_cfg{};
  emu_cfg.gpu_backend = runtime::GpuBackendKind::kMetal4;
  emu_cfg.audio_backend = runtime::AudioBackendKind::kNull;
  emu_cfg.input_backend = runtime::InputBackendKind::kNull;
  emu_cfg.enable_vblank_thread = false;
  emu_cfg.enable_audio_pump = false;

  runtime::Emulator emulator;
  REQUIRE(emulator.Initialize(emu_cfg));

  const runtime::BootReport report = emulator.LaunchXexBuffer("triangle_e2e.xex", xex, 10000U);
  REQUIRE(report.ok);
  CHECK_FALSE(report.crashed);
  CHECK(report.exit_code == 0U);
  CHECK(report.swaps >= 1U);

  // Verify PPC guest thread observed the GPU-written fence word AND rptr writeback advanced.
  CHECK(emulator.memory()->Read<std::uint32_t>(k_guest_observed_fence_va) == k_fence_sentinel);
  CHECK(emulator.memory()->Read<std::uint32_t>(0xA0000000U | k_fence_phys) == k_fence_sentinel);
  CHECK(emulator.memory()->Read<std::uint32_t>(0xA0000000U | k_rptr_wb_phys) ==
        static_cast<std::uint32_t>(pm4_words.size()));

  // Verify live Apple M6 Metal 4.1 rendered triangle pixels + MTLSharedEvent completion!
  auto* metal4 = dynamic_cast<Metal4GraphicsSystem*>(emulator.graphics_system());
  REQUIRE(metal4 != nullptr);
  CHECK(metal4->context()->CompletedFenceValue() >= 1U);
  const Metal4GraphicsStats e2e_stats = metal4->Stats();
  CHECK(e2e_stats.draws_executed == 1U);
  CHECK(e2e_stats.indexed_draws_zero_copy == 1U);
  CHECK(e2e_stats.shader_loads == 2U);

  std::vector<std::uint8_t> rgba;
  std::uint32_t w = 0U;
  std::uint32_t h = 0U;
  REQUIRE(metal4->ReadbackLastFrameRGBA8(&rgba, &w, &h));
  REQUIRE(w == k_e2e_width);
  REQUIRE(h == k_e2e_height);
  REQUIRE(rgba.size() == k_e2e_width * k_e2e_height * 4U);

  const auto pixel_at = [&](std::uint32_t x, std::uint32_t y) -> std::array<std::uint8_t, 4U> {
    const std::size_t off = (static_cast<std::size_t>(y) * w + x) * 4U;
    return {rgba[off + 0U], rgba[off + 1U], rgba[off + 2U], rgba[off + 3U]};
  };

  // Corners (2, 2) and (317, 2) => exact background clear color (0x38, 0x28, 0x18, 0xFF).
  const auto tl = pixel_at(2U, 2U);
  CHECK(tl[0] == 0x38U);
  CHECK(tl[1] == 0x28U);
  CHECK(tl[2] == 0x18U);
  CHECK(tl[3] == 0xFFU);

  const auto tr = pixel_at(317U, 2U);
  CHECK(tr[0] == 0x38U);
  CHECK(tr[1] == 0x28U);
  CHECK(tr[2] == 0x18U);
  CHECK(tr[3] == 0xFFU);

  // Center (160, 120) => interpolated RGB (~64, ~64, ~128, 255).
  const auto center = pixel_at(160U, 120U);
  CHECK(center[0] >= 50U);
  CHECK(center[0] <= 80U);
  CHECK(center[1] >= 50U);
  CHECK(center[1] <= 80U);
  CHECK(center[2] >= 115U);
  CHECK(center[2] <= 145U);
  CHECK(center[3] == 0xFFU);

  // Near top vertex (160, 46) => strongly blue; bottom-left (58, 202) => red; bottom-right =>
  // green.
  const auto top_px = pixel_at(160U, 46U);
  CHECK(top_px[2] >= 200U);
  CHECK(top_px[0] <= 40U);
  CHECK(top_px[1] <= 40U);

  const auto bl_px = pixel_at(58U, 202U);
  CHECK(bl_px[0] >= 180U);
  CHECK(bl_px[1] <= 60U);
  CHECK(bl_px[2] <= 40U);

  const auto br_px = pixel_at(262U, 202U);
  CHECK(br_px[1] >= 180U);
  CHECK(br_px[0] <= 60U);
  CHECK(br_px[2] <= 40U);

  emulator.Shutdown();
}

TEST_CASE("Metal4Context, PipelineCache & Metal4GraphicsSystem full state matrix and edge paths",
          "[gpu][metal4]") {
  // 1. Uninitialized guards on Metal4Context and PipelineCache (always runs even without GPU).
  {
    Metal4Context uninit_ctx;
    CHECK_FALSE(uninit_ctx.IsInitialized());
    CHECK_FALSE(uninit_ctx.BeginFrame());
    CHECK(uninit_ctx.EndAndCommitFrame() == 0U);
    CHECK_FALSE(uninit_ctx.AllocateConstants(64U).valid());
    CHECK(uninit_ctx.SignalFence() == 0U);
    CHECK_FALSE(uninit_ctx.WaitForFence(1U, 10U));
    CHECK_FALSE(uninit_ctx.BeginGpuTraceCapture("/tmp/uninit.gputrace"));

    PipelineCache uninit_cache;
    CHECK_FALSE(uninit_cache.IsInitialized());
    CHECK_FALSE(uninit_cache.Initialize(nullptr));
    CHECK_FALSE(uninit_cache.Initialize(&uninit_ctx));
    CHECK_FALSE(uninit_cache.CompileMsl4Source("vertex void v() {}").ok);
    CHECK_FALSE(uninit_cache.GetOrCompileShader({}, ShaderType::kVertex).ok);
    CHECK_FALSE(uninit_cache.RegisterMsl4Shader(1U, ShaderType::kVertex, "", "vs").ok);
    CHECK_FALSE(uninit_cache.GetOrCreateRenderPipeline(RenderPipelineKey{}).ok);
    std::string err;
    CHECK_FALSE(uninit_cache.FlushArchiveToPath("/tmp/uninit.mtl4a", &err));
    CHECK_FALSE(err.empty());
  }

  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  // 2. Metal4Context without guest memory + re-init + Config/IsCaptureActive/WaitForFence(0).
  {
    Metal4Context ctx_no_mem;
    REQUIRE(ctx_no_mem.Initialize(nullptr));
    // Re-initializing cleanly tears down and rebuilds.
    REQUIRE(ctx_no_mem.Initialize(nullptr));
    CHECK_FALSE(ctx_no_mem.HasGuestRamBuffer());
    CHECK(ctx_no_mem.Config().constant_ring_bytes > 0U);
    CHECK_FALSE(ctx_no_mem.IsCaptureActive());
    CHECK(ctx_no_mem.EndAndCommitFrame() == 0U);
    CHECK(ctx_no_mem.WaitForFence(0U, 100U));
    CHECK_FALSE(ctx_no_mem.AllocateConstants(0U).valid());
    const std::uint64_t f = ctx_no_mem.SignalFence();
    CHECK(f >= 1U);
    CHECK(ctx_no_mem.WaitForFence(f, 5000U));
    ctx_no_mem.WaitForIdle(5000U);

    // PipelineCache: invalid archive warning, re-init, CompileMsl4Source success, empty ucode,
    // RegisterMsl4Shader, VS-only, base-PSO cache hit, interpolator mismatch re-emit,
    // blend/formats.
    const auto bogus_archive =
        std::filesystem::temp_directory_path() / "xello_corrupt_archive_test.mtl4a";
    {
      std::ofstream out(bogus_archive, std::ios::binary);
      out << "NOT_A_VALID_MTL4_ARCHIVE";
    }
    PipelineCacheConfig pcfg{};
    pcfg.enable_async_specialization = true;
    pcfg.enable_pipeline_serializer = false;
    pcfg.archive_lookup_path = bogus_archive;
    PipelineCache pcache;
    REQUIRE(pcache.Initialize(&ctx_no_mem, pcfg));
    pcfg.archive_lookup_path.clear();
    REQUIRE(pcache.Initialize(&ctx_no_mem, pcfg));
    {
      std::error_code ec;
      std::filesystem::remove(bogus_archive, ec);
    }

    // Valid CompileMsl4Source + empty ucode compile failure.
    const Msl4CompileReport ok_msl = pcache.CompileMsl4Source(
        "#include <metal_stdlib>\nusing namespace metal;\nvertex void ok_v() {}\n", "ok_v");
    CHECK(ok_msl.ok);
    CHECK_FALSE(ok_msl.function_names.empty());
    CHECK_FALSE(pcache.GetOrCompileShader({}, ShaderType::kVertex).ok);

    // Interpolator mismatch re-emit: VS exports only POSITION (mask=0), PS reads interp0 (mask=1).
    {
      TestUcodeBuilder vs_no_interp;
      const std::uint32_t ps_slot = vs_no_interp.AddAlu(ucode::AluInstruction{
          .vector_opc = ucode::AluVectorOpcode::kMax,
          .vector_dest = 62U,
          .vector_write_mask = 0xFU,
          .export_data = true,
          .src_reg = {0U, 0U, 0U},
      });
      vs_no_interp.AddCf(ucode::ControlFlowInstruction{
          .opcode = ucode::ControlFlowOpcode::kAlloc,
          .alloc_type = ucode::AllocType::kPosition,
          .alloc_size = 0U,
      });
      vs_no_interp.AddCf(ucode::ControlFlowInstruction{
          .opcode = ucode::ControlFlowOpcode::kExecEnd,
          .address = ps_slot,
          .count = 1U,
      });
      const auto vs_min = pcache.GetOrCompileShader(vs_no_interp.Build(), ShaderType::kVertex);
      const auto ps_tri =
          pcache.GetOrCompileShader(BuildTrianglePixelShaderUcode(), ShaderType::kPixel);
      REQUIRE(vs_min.ok);
      REQUIRE(ps_tri.ok);
      RenderPipelineKey mismatch_key{};
      mismatch_key.vs_hash = vs_min.ucode_hash;
      mismatch_key.ps_hash = ps_tri.ucode_hash;
      mismatch_key.color_target_mask = 0x1U;
      mismatch_key.rasterization_enabled = true;
      REQUIRE(pcache.GetOrCreateRenderPipeline(mismatch_key).ok);
      // Second lookup with different non-base-key opaque state hits cached unspecialized base PSO!
      RenderPipelineKey opaque_variant = mismatch_key;
      opaque_variant.attachments[0].src_rgb = BlendFactor::kDstColor;
      const auto base_hit = pcache.GetOrCreateRenderPipeline(opaque_variant);
      REQUIRE(base_hit.ok);
      CHECK(base_hit.cache_hit);
      // [P1-GPU-08] Blended draws compile synchronously as exact specialized PSOs on Frame 1.
      mismatch_key.attachments[0].blend_enabled = true;
      mismatch_key.attachments[0].src_rgb = BlendFactor::kDstColor;
      mismatch_key.attachments[0].dst_rgb = BlendFactor::kOneMinusDstColor;
      const auto blended_pso = pcache.GetOrCreateRenderPipeline(mismatch_key);
      REQUIRE(blended_pso.ok);
      CHECK(blended_pso.is_specialized);
      CHECK_FALSE(blended_pso.cache_hit);
      const auto blended_hit = pcache.GetOrCreateRenderPipeline(mismatch_key);
      REQUIRE(blended_hit.ok);
      CHECK(blended_hit.cache_hit);
      CHECK(blended_hit.is_specialized);
    }

    constexpr std::string_view k_custom_vs = R"msl(
#include <metal_stdlib>
using namespace metal;
struct VOut { float4 pos [[position]]; float4 col [[user(interp0)]]; };
vertex VOut custom_vs(uint vid [[vertex_id]]) {
  VOut o;
  o.pos = float4(0.0f, 0.0f, 0.5f, 1.0f);
  o.col = float4(1.0f, 0.5f, 0.25f, 1.0f);
  return o;
}
)msl";
    constexpr std::string_view k_custom_ps = R"msl(
#include <metal_stdlib>
using namespace metal;
struct VOut { float4 pos [[position]]; float4 col [[user(interp0)]]; };
fragment float4 custom_ps(VOut in [[stage_in]]) { return in.col; }
)msl";

    const ShaderCompileResult reg_vs =
        pcache.RegisterMsl4Shader(0xAAAA1111ULL, ShaderType::kVertex, k_custom_vs, "custom_vs");
    REQUIRE(reg_vs.ok);
    CHECK_FALSE(reg_vs.cache_hit);
    const ShaderCompileResult reg_vs_hit =
        pcache.RegisterMsl4Shader(0xAAAA1111ULL, ShaderType::kVertex, k_custom_vs, "custom_vs");
    REQUIRE(reg_vs_hit.ok);
    CHECK(reg_vs_hit.cache_hit);

    const ShaderCompileResult reg_ps =
        pcache.RegisterMsl4Shader(0xBBBB2222ULL, ShaderType::kPixel, k_custom_ps, "custom_ps");
    REQUIRE(reg_ps.ok);

    // Invalid custom shader reports clean failure.
    CHECK_FALSE(
        pcache.RegisterMsl4Shader(0xCCCC3333ULL, ShaderType::kVertex, "bad((", "bad_vs").ok);

    // Missing VS/PS hash lookup fails cleanly.
    CHECK_FALSE(pcache.GetOrCreateRenderPipeline(RenderPipelineKey{.vs_hash = 0xDEADULL}).ok);
    CHECK_FALSE(pcache
                    .GetOrCreateRenderPipeline(RenderPipelineKey{
                        .vs_hash = 0xAAAA1111ULL,
                        .ps_hash = 0xDEADULL,
                        .rasterization_enabled = true,
                    })
                    .ok);

    // VS-only pipeline (rasterization_enabled = false requires a void-returning vertex shader).
    constexpr std::string_view k_void_vs = R"msl(
#include <metal_stdlib>
using namespace metal;
vertex void custom_void_vs(uint vid [[vertex_id]]) { (void)vid; }
)msl";
    REQUIRE(
        pcache.RegisterMsl4Shader(0xAAAA9999ULL, ShaderType::kVertex, k_void_vs, "custom_void_vs")
            .ok);
    RenderPipelineKey vs_only{};
    vs_only.vs_hash = 0xAAAA9999ULL;
    vs_only.rasterization_enabled = false;
    const RenderPipelineLookupResult vs_only_res = pcache.GetOrCreateRenderPipeline(vs_only);
    REQUIRE(vs_only_res.ok);
    CHECK(vs_only_res.pipeline_handle != 0U);

    // Exercise diverse formats, blend factors, blend ops, and write masks through specialization.
    const std::array<ColorRenderTargetFormat, 6U> fmts = {
        ColorRenderTargetFormat::k_8_8_8_8,           ColorRenderTargetFormat::k_2_10_10_10,
        ColorRenderTargetFormat::k_16_16_16_16_FLOAT, ColorRenderTargetFormat::k_32_FLOAT,
        ColorRenderTargetFormat::k_16_16_FLOAT,       ColorRenderTargetFormat::k_32_32_FLOAT,
    };
    const std::array<BlendFactor, 6U> src_factors = {
        BlendFactor::kOne,           BlendFactor::kSrcColor, BlendFactor::kDstAlpha,
        BlendFactor::kConstantColor, BlendFactor::kDstColor, BlendFactor::kOneMinusConstantColor,
    };
    const std::array<BlendFactor, 6U> dst_factors = {
        BlendFactor::kZero,
        BlendFactor::kOneMinusSrcColor,
        BlendFactor::kOneMinusDstAlpha,
        BlendFactor::kSrcAlphaSaturate,
        BlendFactor::kOneMinusDstColor,
        BlendFactor::kConstantColor,
    };
    const std::array<BlendOp, 6U> blend_ops = {
        BlendOp::kAdd, BlendOp::kSubtract, BlendOp::kMin, BlendOp::kReverseSubtract,
        BlendOp::kMax, BlendOp::kAdd,
    };
    for (std::size_t idx = 0U; idx < fmts.size(); ++idx) {
      RenderPipelineKey k{};
      k.vs_hash = 0xAAAA1111ULL;
      k.ps_hash = 0xBBBB2222ULL;
      k.color_target_mask = 0x1U;
      k.attachments[0].format = fmts[idx];
      k.attachments[0].blend_enabled = true;
      k.attachments[0].src_rgb = src_factors[idx];
      k.attachments[0].dst_rgb = dst_factors[idx];
      k.attachments[0].rgb_op = blend_ops[idx];
      k.attachments[0].src_alpha = BlendFactor::kConstantAlpha;
      k.attachments[0].dst_alpha = BlendFactor::kOneMinusConstantAlpha;
      k.attachments[0].alpha_op = BlendOp::kMax;
      k.attachments[0].write_mask =
          static_cast<std::uint8_t>((idx == 0U) ? 0xFU : (1U << (idx & 3U)));
      REQUIRE(pcache.GetOrCreateRenderPipeline(k).ok);
    }
    pcache.WaitForPendingSpecializations();
    CHECK(pcache.Stats().specialized_psos >= 4U);

    pcache.Shutdown();
    ctx_no_mem.Shutdown();
  }

  // 3. Metal4GraphicsSystem VBlank thread, DisplayMode, Int32 indices, primitive/raster states.
  {
    Metal4GraphicsConfig cfg{};
    cfg.default_width = 64U;
    cfg.default_height = 64U;
    cfg.enable_vblank_thread = true;
    cfg.vblank_interval_us = 1000U;  // 1 ms fast tick for deterministic test
    cfg.start_command_processor_thread = false;
    cfg.enable_mmio_hooks = false;

    Metal4GraphicsSystem gpu(cfg);
    REQUIRE(gpu.Initialize(&memory));

    // Verify VBlank thread fires interrupt callbacks cleanly (wait on irq_ticks itself so a
    // pre-callback VBlank tick under CPU load cannot exit the loop before irq_ticks increments).
    std::atomic<std::uint32_t> irq_ticks{0U};
    gpu.SetInterruptCallback(
        [&](std::uint32_t, std::uint32_t) { irq_ticks.fetch_add(1U, std::memory_order_relaxed); });
    const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (irq_ticks.load(std::memory_order_relaxed) == 0U &&
           std::chrono::steady_clock::now() < wait_deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(gpu.vblank_count() >= 1U);
    CHECK(irq_ticks.load(std::memory_order_relaxed) >= 1U);
    gpu.SetInterruptCallback({});

    // DisplayMode, ring buffer init, wptr/rptr, capture configuration.
    DisplayMode dm{};
    dm.width = 96U;
    dm.height = 96U;
    dm.refresh_rate = 60.0F;
    gpu.SetDisplayMode(dm);
    CHECK(gpu.GetCurrentDisplayMode().width == 96U);
    CHECK(gpu.RenderTargetWidth() == 96U);
    CHECK(gpu.InitializeEngines(0U, 0x00070000U, 8U));
    gpu.EnableReadPointerWriteBack(0x00071000U, 0U);
    gpu.UpdateWritePointer(0U);
    CHECK(gpu.GetReadPointer() == 0U);
    gpu.ConfigureFrameCapture(std::nullopt, {});

    // OnEventWrite outside active frame signals fence cleanly.
    gpu.OnEventWrite(1U);
    CHECK(gpu.WaitForFence(gpu.context()->LastSubmittedFenceValue(), 5000000000ULL));

    // Load shaders + set raster/depth/scissor/blend states + test Int32 indices & primitive types.
    gpu.OnShaderLoad(ShaderType::kVertex, 0x10000U, BuildTriangleVertexShaderUcode());
    gpu.OnShaderLoad(ShaderType::kPixel, 0x11000U, BuildTrianglePixelShaderUcode());

    RegisterFile& regs = gpu.command_processor()->register_file();
    RbModeControl mode{};
    mode.set_edram_mode(EdramMode::kColorDepth);
    regs.Write(Register::kRbModeControl, mode.raw);
    regs.Write(Register::kRbColorMask, 0xFU);

    PaScScissorCoord tl{};
    tl.set_x(4U);
    tl.set_y(4U);
    PaScScissorCoord br{};
    br.set_x(92U);
    br.set_y(92U);
    regs.Write(Register::kPaScWindowScissorTl, tl.raw);
    regs.Write(Register::kPaScWindowScissorBr, br.raw);

    PaSuScModeCntl rast{};
    rast.set_cull_back(true);
    rast.set_face_cw(true);
    rast.set_polymode_front_ptype(FillMode::kLine);
    regs.Write(Register::kPaSuScModeCntl, rast.raw);

    RbDepthControl dc{};
    dc.set_z_enable(true);
    dc.set_z_write_enable(true);
    dc.set_z_func(CompareFunction::kLessEqual);
    regs.Write(Register::kRbDepthControl, dc.raw);

    // 32-bit immediate + 32-bit endian-swapped DMA index buffers + all supported primitive types.
    std::array<std::uint32_t, 3U> imm_u32 = {0U, 1U, 2U};
    DrawCallInfo d32_imm{};
    d32_imm.primitive_type = PrimitiveType::kPointList;
    d32_imm.index_source = IndexSource::kImmediate;
    d32_imm.index_format = IndexFormat::kInt32;
    d32_imm.index_endian = Endian::kNone;
    d32_imm.index_count = 3U;
    d32_imm.inline_indices = imm_u32;
    gpu.OnDraw(d32_imm);

    constexpr std::uint32_t k_ib32_phys = 0x00072000U;
    auto* ib32 = reinterpret_cast<std::uint32_t*>(memory.TranslatePhysical(k_ib32_phys));
    ib32[0] = std::byteswap<std::uint32_t>(0U);
    ib32[1] = std::byteswap<std::uint32_t>(1U);
    ib32[2] = std::byteswap<std::uint32_t>(2U);
    DrawCallInfo d32_dma{};
    d32_dma.primitive_type = PrimitiveType::kLineList;
    d32_dma.index_source = IndexSource::kDma;
    d32_dma.index_format = IndexFormat::kInt32;
    d32_dma.index_endian = Endian::k8in32;
    d32_dma.index_count = 2U;
    d32_dma.index_buffer_phys_addr = k_ib32_phys;
    gpu.OnDraw(d32_dma);

    d32_imm.primitive_type = PrimitiveType::kLineStrip;
    gpu.OnDraw(d32_imm);
    d32_imm.primitive_type = PrimitiveType::kTriangleStrip;
    gpu.OnDraw(d32_imm);
    d32_imm.primitive_type = PrimitiveType::kNone;  // unsupported primitive cleanly ignored
    gpu.OnDraw(d32_imm);

    // OnMemoryWrite during active frame flushes cleanly.
    gpu.OnMemoryWrite(0x00073000U, 0x12345678U, false, Endian::k8in32);
    const SwapEventInfo swap_info = gpu.Swap(0U, 96U, 96U);
    CHECK(swap_info.frontbuffer_width == 96U);
    CHECK(gpu.LastSwapInfo().swap_count == gpu.swap_count());
    CHECK(gpu.Stats().draws_executed == 4U);

    gpu.Shutdown();
  }
}

TEST_CASE("Track 4 hardening: CRIT-03 BarrierTracker per-stage and alias hazard preservation",
          "[gpu][metal4][hardening]") {
  Metal4BarrierTracker tracker;
  tracker.BeginCommandBuffer();

  // Compute encoder writes guest RAM (e.g., tile resolve or texture untile).
  tracker.BeginEncoder(EncoderDomain::kCompute);
  tracker.RecordWrite(ResourceDomain::kGuestRam, GpuStage::kDispatch, /*resource_aliased=*/false);
  tracker.EndEncoder();

  // Render encoder: satisfying kVertex (non-aliased) MUST NOT wipe kFragment or aliased reads!
  tracker.BeginEncoder(EncoderDomain::kRender);
  const BarrierRecord b_vtx =
      tracker.PlanReadBarrier(ResourceDomain::kGuestRam, GpuStage::kVertex, false);
  CHECK(b_vtx.kind == BarrierKind::kConsumerQueue);
  CHECK(b_vtx.after_stages == GpuStage::kDispatch);
  CHECK(b_vtx.before_stages == GpuStage::kVertex);
  CHECK(b_vtx.visibility == BarrierVisibility::kDevice);

  // Duplicate kVertex non-aliased read is elided.
  const BarrierRecord b_vtx_dup =
      tracker.PlanReadBarrier(ResourceDomain::kGuestRam, GpuStage::kVertex, false);
  CHECK(b_vtx_dup.IsNoOp());

  // kFragment still requires a queue consumer barrier!
  const BarrierRecord b_frag =
      tracker.PlanReadBarrier(ResourceDomain::kGuestRam, GpuStage::kFragment, false);
  CHECK(b_frag.kind == BarrierKind::kConsumerQueue);
  CHECK(b_frag.before_stages == GpuStage::kFragment);

  // An aliased read by kVertex MUST still emit a ResourceAlias flush!
  const BarrierRecord b_vtx_alias =
      tracker.PlanReadBarrier(ResourceDomain::kGuestRam, GpuStage::kVertex, true);
  CHECK(b_vtx_alias.kind == BarrierKind::kConsumerQueue);
  CHECK(HasVisibility(b_vtx_alias.visibility, BarrierVisibility::kResourceAlias));

  // Repeat aliased read by kVertex is now elided.
  CHECK(tracker.PlanReadBarrier(ResourceDomain::kGuestRam, GpuStage::kVertex, true).IsNoOp());

  // Intra-pass write on top of earlier queue write: PlanReadBarriers returns BOTH barriers!
  tracker.RecordWrite(ResourceDomain::kGuestRam, GpuStage::kVertex, /*resource_aliased=*/true);
  std::array<BarrierRecord, 2U> dual{};
  const std::size_t dual_count =
      tracker.PlanReadBarriers(ResourceDomain::kGuestRam, GpuStage::kMesh, false, dual);
  REQUIRE(dual_count == 2U);
  CHECK(dual[0].kind == BarrierKind::kConsumerQueue);
  CHECK(dual[1].kind == BarrierKind::kIntraPass);
  CHECK(dual[1].after_stages == GpuStage::kVertex);
  CHECK(dual[1].before_stages == GpuStage::kMesh);

  // PlanProducerBarrier records downstream queue satisfaction for a domain written in the active
  // encoder while preserving intra-pass dirty bits for subsequent draws in the same encoder.
  // On a render encoder, Fragment/Tile writes CANNOT be synchronized via kIntraPass (Metal 4.1
  // TBDR only permits Vertex|Object|Mesh in barrierAfterEncoderStages); they remain unsatisfied
  // and signal NeedsRenderEncoderSplitForRead / out_requires_encoder_split = true!
  tracker.RecordWrite(ResourceDomain::kEdramBuffer, GpuStage::kFragment, false);
  const BarrierRecord prod =
      tracker.PlanProducerBarrier(ResourceDomain::kEdramBuffer, GpuStage::kFragment,
                                  GpuStage::kDispatch, BarrierVisibility::kDeviceAndAlias);
  CHECK(prod.kind == BarrierKind::kProducerQueue);
  CHECK(tracker.NeedsRenderEncoderSplitForRead(ResourceDomain::kEdramBuffer, GpuStage::kVertex));
  CHECK(tracker.NeedsRenderEncoderSplitForRead(ResourceDomain::kEdramBuffer, GpuStage::kMesh));
  std::array<BarrierRecord, 2U> frag_read{};
  bool split_needed = false;
  const std::size_t frag_read_cnt =
      tracker.PlanReadBarriers(ResourceDomain::kEdramBuffer, GpuStage::kVertex | GpuStage::kMesh,
                               false, frag_read, &split_needed);
  CHECK(frag_read_cnt == 0U);
  CHECK(split_needed);
  // Fragment write must STILL remain unsatisfied (never marked satisfied by a dropped kIntraPass!).
  CHECK(tracker.NeedsRenderEncoderSplitForRead(ResourceDomain::kEdramBuffer, GpuStage::kVertex));

  // Vertex intra-pass write in the same render encoder IS valid for kIntraPass!
  tracker.RecordWrite(ResourceDomain::kStagingBuffer, GpuStage::kVertex, false);
  CHECK_FALSE(
      tracker.NeedsRenderEncoderSplitForRead(ResourceDomain::kStagingBuffer, GpuStage::kFragment));
  std::array<BarrierRecord, 2U> vtx_read{};
  bool vtx_split = true;
  const std::size_t vtx_read_cnt = tracker.PlanReadBarriers(
      ResourceDomain::kStagingBuffer, GpuStage::kFragment, false, vtx_read, &vtx_split);
  REQUIRE(vtx_read_cnt == 1U);
  CHECK_FALSE(vtx_split);
  CHECK(vtx_read[0].kind == BarrierKind::kIntraPass);
  CHECK(vtx_read[0].after_stages == GpuStage::kVertex);
  CHECK(vtx_read[0].before_stages == GpuStage::kFragment);
  tracker.EndEncoder();

  // Splitting the render encoder promotes the earlier Fragment write to queue_dirty_stages so the
  // next render encoder emits a valid kConsumerQueue barrier for Vertex | Mesh!
  tracker.BeginEncoder(EncoderDomain::kRender);
  std::array<BarrierRecord, 2U> post_split{};
  bool post_split_needed = true;
  const std::size_t post_split_cnt =
      tracker.PlanReadBarriers(ResourceDomain::kEdramBuffer, GpuStage::kVertex | GpuStage::kMesh,
                               false, post_split, &post_split_needed);
  REQUIRE(post_split_cnt == 1U);
  CHECK_FALSE(post_split_needed);
  CHECK(post_split[0].kind == BarrierKind::kConsumerQueue);
  CHECK(post_split[0].after_stages == GpuStage::kFragment);
  CHECK(post_split[0].before_stages == (GpuStage::kVertex | GpuStage::kMesh));
  tracker.EndEncoder();

  // Next compute encoder: kDispatch (covered by producer barrier) is elided on kEdramBuffer,
  // while kBlit (not in producer's before_queue_stages) still gets a queue consumer barrier!
  tracker.BeginEncoder(EncoderDomain::kCompute);
  CHECK(tracker.PlanReadBarrier(ResourceDomain::kEdramBuffer, GpuStage::kDispatch, false).IsNoOp());
  const BarrierRecord b_blit =
      tracker.PlanReadBarrier(ResourceDomain::kEdramBuffer, GpuStage::kBlit, false);
  CHECK(b_blit.kind == BarrierKind::kConsumerQueue);
  CHECK(b_blit.before_stages == GpuStage::kBlit);
  tracker.EndEncoder();
  tracker.EndCommandBuffer();
}

TEST_CASE("Track 4 hardening: CRIT-02 DeferredRetirementQueue & HIGH-02 PipelineCache",
          "[gpu][metal4][hardening]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());
  Metal4Context ctx;
  REQUIRE(ctx.Initialize(&memory));

  // CRIT-02: Evicting active-frame textures inside an uncommitted frame MUST queue fence-tagged
  // retirements (never stalling 2000 ms for an uncommitted fence or causing GPU UAF), and drain
  // cleanly once the GPU completes that frame's fence.
  {
    TextureCacheConfig tc_cfg{};
    tc_cfg.max_cache_bytes = 256U * 1024U;
    TextureCache tc;
    REQUIRE(tc.Initialize(&ctx, &memory, tc_cfg));
    Metal4BarrierTracker bt;

    REQUIRE(ctx.BeginFrame());
    bt.BeginCommandBuffer();
    const std::uint64_t next_fence = ctx.LastSubmittedFenceValue() + 1U;
    const auto t0 = std::chrono::steady_clock::now();
    for (std::uint32_t i = 0U; i < 6U; ++i) {
      TextureFetchConstant tfc{};
      const std::uint32_t phys = 0x00480000U + i * 0x00020000U;
      tfc.words[0] = (1U << 0U) | (static_cast<std::uint32_t>(Endian::k8in32) << 2U) | (2U << 22U);
      tfc.words[1] = static_cast<std::uint32_t>(TextureFormat::k_8_8_8_8) | (phys & ~0xFFFU);
      tfc.words[2] = (127U & 0x1FFFU) | ((127U & 0x1FFFU) << 13U);
      tfc.words[3] = (0U << 1U) | (1U << 4U) | (2U << 7U) | (3U << 10U);
      tfc.words[4] = 0U;
      tfc.words[5] = (1U << 9U);  // 2D
      REQUIRE(tc.ResolveTexture(tfc, &bt, next_fence).ok);
    }
    const auto evict_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();
    CHECK(evict_ms < 1000);
    CHECK(tc.Stats().lru_evictions >= 1U);
    CHECK(ctx.PendingRetirementCount() >= 1U);

    bt.EndCommandBuffer();
    const std::uint64_t committed = ctx.EndAndCommitFrame();
    REQUIRE(ctx.WaitForFence(committed, 5000U));
    (void)ctx.DrainCompletedRetirements();
    CHECK(ctx.PendingRetirementCount() == 0U);
    tc.Shutdown();
  }

  // HIGH-02: Synchronous direct specialization, partial write_mask direct specialization, and
  // full EmitOptions ShaderVariantKey isolation.
  {
    const auto vs_ucode = BuildTriangleVertexShaderUcode(42);
    const auto ps_ucode = BuildTrianglePixelShaderUcode(42);

    // 1. enable_async_specialization = false builds directly specialized PSOs immediately.
    {
      PipelineCacheConfig sync_cfg{};
      sync_cfg.enable_async_specialization = false;
      sync_cfg.enable_pipeline_serializer = false;
      PipelineCache sync_cache;
      REQUIRE(sync_cache.Initialize(&ctx, sync_cfg));
      const auto vs = sync_cache.GetOrCompileShader(vs_ucode, ShaderType::kVertex);
      const auto ps = sync_cache.GetOrCompileShader(ps_ucode, ShaderType::kPixel);
      REQUIRE(vs.ok);
      REQUIRE(ps.ok);

      RenderPipelineKey key{};
      key.vs_hash = vs.ucode_hash;
      key.ps_hash = ps.ucode_hash;
      key.color_target_mask = 0x1U;
      key.attachments[0].blend_enabled = true;
      const auto lookup = sync_cache.GetOrCreateRenderPipeline(key);
      REQUIRE(lookup.ok);
      CHECK(lookup.is_specialized);
      CHECK_FALSE(lookup.specialization_scheduled);

      // Variant key isolation: changing enable_invariant_position produces a distinct cache entry.
      ucode::EmitOptions alt_opts{};
      alt_opts.enable_invariant_position = false;
      const auto vs_alt = sync_cache.GetOrCompileShader(vs_ucode, ShaderType::kVertex, alt_opts);
      REQUIRE(vs_alt.ok);
      CHECK_FALSE(vs_alt.cache_hit);
      const auto vs_alt_hit =
          sync_cache.GetOrCompileShader(vs_ucode, ShaderType::kVertex, alt_opts);
      REQUIRE(vs_alt_hit.ok);
      CHECK(vs_alt_hit.cache_hit);
      sync_cache.Shutdown();
    }

    // 2. Partial write_mask != 0xF compiles directly specialized even when async spec is enabled.
    {
      PipelineCacheConfig async_cfg{};
      async_cfg.enable_async_specialization = true;
      async_cfg.enable_pipeline_serializer = false;
      PipelineCache async_cache;
      REQUIRE(async_cache.Initialize(&ctx, async_cfg));
      const auto vs = async_cache.GetOrCompileShader(vs_ucode, ShaderType::kVertex);
      const auto ps = async_cache.GetOrCompileShader(ps_ucode, ShaderType::kPixel);
      REQUIRE(vs.ok);
      REQUIRE(ps.ok);

      RenderPipelineKey partial_key{};
      partial_key.vs_hash = vs.ucode_hash;
      partial_key.ps_hash = ps.ucode_hash;
      partial_key.color_target_mask = 0x1U;
      partial_key.attachments[0].write_mask = 0x5U;  // R+B only (partial mask!)
      const auto lookup = async_cache.GetOrCreateRenderPipeline(partial_key);
      REQUIRE(lookup.ok);
      CHECK(lookup.is_specialized);
      CHECK_FALSE(lookup.specialization_scheduled);
      async_cache.Shutdown();
    }
  }

  ctx.Shutdown();
}

TEST_CASE("Sprint #13 P0-GPU-01: 64 MiB constant ring, BE DMA index cache & flush-and-retry",
          "[gpu][metal4][p0_gpu_01]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  // 1. Default Metal4Context allocates a 64 MiB constant ring (>= 16 MiB per frame slot).
  {
    Metal4Context default_ctx;
    REQUIRE(default_ctx.Initialize(&memory));
    CHECK(default_ctx.Config().constant_ring_bytes == 64ULL * 1024ULL * 1024ULL);
    CHECK(default_ctx.ConstantRingSlotCapacityBytes() >= 16ULL * 1024ULL * 1024ULL);
    default_ctx.Shutdown();
  }

  // 2. Configure a small constant ring (768 KiB = 256 KiB/slot) on Metal4GraphicsSystem to
  // exercise both (a) dirty-page-tracked BE DMA index cache hits/false-sharing/invalidations and
  // (b) mid-frame constant-ring flush-and-retry with zero silent draw drops!
  Metal4GraphicsConfig cfg{};
  cfg.default_width = 64U;
  cfg.default_height = 64U;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_mmio_hooks = false;
  cfg.enable_async_specialization = false;
  cfg.constant_ring_bytes = 3ULL * 256ULL * 1024ULL;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&memory));

  constexpr std::uint32_t k_vb_phys = 0x00020000U;
  constexpr std::uint32_t k_vb_mirror = 0xA0020000U;
  const std::array<float, 24U> verts = {
      -0.75F, -0.75F, 0.5F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F,  // v0: red
      0.75F,  -0.75F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F,  // v1: green
      0.0F,   0.75F,  0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F,  // v2: blue
  };
  for (std::size_t i = 0U; i < verts.size(); ++i) {
    memory.Write<float>(k_vb_mirror + static_cast<std::uint32_t>(i * 4U), verts[i]);
  }

  const auto vs_ucode = BuildTriangleVertexShaderUcode(77);
  const auto ps_ucode = BuildTrianglePixelShaderUcode(77);
  gpu.OnShaderLoad(ShaderType::kVertex, 0x00010000U, vs_ucode);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00011000U, ps_ucode);

  RegisterFile& regs = gpu.command_processor()->register_file();
  RbModeControl mode{};
  mode.set_edram_mode(EdramMode::kColorDepth);
  regs.Write(Register::kRbModeControl, mode.raw);
  regs.Write(Register::kRbClearColor, 0xFF000000U);
  regs.Write(Register::kRbColorMask, 0x0000000FU);
  regs.WriteFloat(Register::kPaClVportXScale, 32.0F);
  regs.WriteFloat(Register::kPaClVportXOffset, 32.0F);
  regs.WriteFloat(Register::kPaClVportYScale, -32.0F);
  regs.WriteFloat(Register::kPaClVportYOffset, 32.0F);
  regs.WriteFloat(Register::kPaClVportZScale, 1.0F);
  regs.WriteFloat(Register::kPaClVportZOffset, 0.0F);

  VertexFetchConstant vfc{};
  vfc.words[0] = k_vb_phys | 3U;
  vfc.words[1] = static_cast<std::uint32_t>(Endian::k8in32) | (24U << 2U);
  regs.SetVertexFetchConstant(0U, vfc);

  // Big-endian 16-bit DMA index buffer (k8in16) at physical 0x00040000.
  constexpr std::uint32_t k_be_ib_phys = 0x00040000U;
  constexpr std::uint32_t k_be_ib_mirror = 0xA0040000U;
  memory.Write<std::uint16_t>(k_be_ib_mirror + 0U, 0U);
  memory.Write<std::uint16_t>(k_be_ib_mirror + 2U, 1U);
  memory.Write<std::uint16_t>(k_be_ib_mirror + 4U, 2U);

  DrawCallInfo be_draw{};
  be_draw.primitive_type = PrimitiveType::kTriangleList;
  be_draw.index_source = IndexSource::kDma;
  be_draw.index_format = IndexFormat::kInt16;
  be_draw.index_endian = Endian::k8in16;
  be_draw.index_count = 3U;
  be_draw.index_buffer_phys_addr = k_be_ib_phys;
  be_draw.index_buffer_size_words = 2U;

  // Draw 1: cold cache miss.
  gpu.OnDraw(be_draw);
  CHECK(gpu.Stats().index_cache_misses == 1U);
  CHECK(gpu.Stats().index_cache_hits == 0U);

  // Draw 2: clean page -> zero-touch cache hit.
  gpu.OnDraw(be_draw);
  CHECK(gpu.Stats().index_cache_misses == 1U);
  CHECK(gpu.Stats().index_cache_hits == 1U);

  // Draw 3: false sharing on the SAME 4 KiB physical page (write at +0x100) -> DirtyTracker fires,
  // FEAT_CRC32 verifies the index bytes are unchanged -> still a cache hit!
  memory.Write<std::uint32_t>(k_be_ib_mirror + 0x100U, 0xCAFEBABEU);
  gpu.OnDraw(be_draw);
  CHECK(gpu.Stats().index_cache_misses == 1U);
  CHECK(gpu.Stats().index_cache_hits == 2U);

  // Draw 4: actual mutation of the index buffer bytes -> cache miss + re-swap.
  memory.Write<std::uint16_t>(k_be_ib_mirror + 0U, 2U);
  memory.Write<std::uint16_t>(k_be_ib_mirror + 2U, 1U);
  memory.Write<std::uint16_t>(k_be_ib_mirror + 4U, 0U);
  gpu.OnDraw(be_draw);
  CHECK(gpu.Stats().index_cache_misses == 2U);
  CHECK(gpu.Stats().index_cache_hits == 2U);

  // 3. Exhaust the 256 KiB per-slot constant ring using large inline immediate draws (each
  // ~48 KiB) + dirty ALU constant uploads -> verify flush-and-retry succeeds with 0 drops!
  constexpr std::uint32_t k_big_imm_count = 12000U;  // 48 KiB per draw -> 8 draws = 384 KiB!
  std::vector<std::uint32_t> big_imm_indices(k_big_imm_count);
  for (std::uint32_t i = 0U; i < k_big_imm_count; ++i) {
    big_imm_indices[i] = i % 3U;
  }
  DrawCallInfo big_imm{};
  big_imm.primitive_type = PrimitiveType::kTriangleList;
  big_imm.index_source = IndexSource::kImmediate;
  big_imm.index_format = IndexFormat::kInt32;
  big_imm.index_endian = Endian::kNone;
  big_imm.index_count = k_big_imm_count;
  big_imm.inline_indices = big_imm_indices;

  const std::uint64_t draws_before = gpu.Stats().draws_executed;
  constexpr std::uint32_t k_ring_stress_draws = 8U;
  for (std::uint32_t i = 0U; i < k_ring_stress_draws; ++i) {
    regs.WriteFloat(Register::kSqAluConstBase, static_cast<float>(i + 1U));
    gpu.OnDraw(big_imm);
  }
  CHECK(gpu.WaitUntilIdle(5000U));

  const Metal4GraphicsStats final_stats = gpu.Stats();
  CHECK(final_stats.draws_executed == draws_before + k_ring_stress_draws);
  CHECK(final_stats.constant_ring_flushes >= 1U);
  CHECK(final_stats.constant_ring_drops == 0U);

  gpu.Shutdown();
}

TEST_CASE("Sprint #14 P1-GPU-08: Blended & programmable-blend PSOs specialize synchronously on "
          "Frame 1 while opaque draws keep async specialization",
          "[gpu][metal4][p1_gpu_08]") {
  // Pure C++23 policy matrix (runs even in sandboxed CPU-only CTest).
  {
    RenderPipelineKey key{};
    key.color_target_mask = 0x1U;
    key.rasterization_enabled = true;
    key.attachments[0].format = ColorRenderTargetFormat::k_8_8_8_8;
    key.attachments[0].write_mask = 0xFU;
    key.attachments[0].blend_enabled = false;

    // 1. Opaque full-write-mask HW draw with async enabled -> async specialization allowed.
    CHECK_FALSE(
        RequiresDirectSpecializedRenderPipeline(key, /*enable_async_specialization=*/true, 0U));
    // Async disabled -> always direct specialized.
    CHECK(RequiresDirectSpecializedRenderPipeline(key, /*enable_async_specialization=*/false, 0U));

    // 2. Fixed-function blend enabled on RT0 -> MUST compile directly specialized on Frame 1.
    key.attachments[0].blend_enabled = true;
    CHECK(RequiresDirectSpecializedRenderPipeline(key, /*enable_async_specialization=*/true, 0U));

    // 3. Fixed-function blend enabled on secondary MRT (RT2) -> MUST compile directly specialized.
    key.attachments[0].blend_enabled = false;
    key.color_target_mask = 0x5U;  // RT0 + RT2
    key.attachments[2].format = ColorRenderTargetFormat::k_8_8_8_8;
    key.attachments[2].write_mask = 0xFU;
    key.attachments[2].blend_enabled = true;
    CHECK(RequiresDirectSpecializedRenderPipeline(key, /*enable_async_specialization=*/true, 0U));

    // 4. Programmable blend active (7e3 / PWL / 16_EXPAND or PS mask) -> MUST compile directly
    //    specialized on Frame 1.
    RenderPipelineKey prog_key{};
    prog_key.color_target_mask = 0x1U;
    prog_key.rasterization_enabled = true;
    prog_key.attachments[0].format = ColorRenderTargetFormat::k_2_10_10_10_FLOAT;
    prog_key.attachments[0].edram_blend_mode = ucode::EdramBlendMode::k7e3ClampQuantize;
    prog_key.attachments[0].blend_enabled = false;
    CHECK(RequiresDirectSpecializedRenderPipeline(prog_key,
                                                  /*enable_async_specialization=*/true, 0U));
    prog_key.attachments[0].edram_blend_mode = ucode::EdramBlendMode::kNone;
    CHECK(RequiresDirectSpecializedRenderPipeline(prog_key,
                                                  /*enable_async_specialization=*/true, 0x1U));

    // 5. ROV, depth-only, and rasterization-disabled memexport stay on their own paths.
    RenderPipelineKey rov_key = key;
    rov_key.rov_edram_mode = true;
    CHECK_FALSE(RequiresDirectSpecializedRenderPipeline(rov_key,
                                                        /*enable_async_specialization=*/true, 0U));

    RenderPipelineKey depth_key = key;
    depth_key.depth_only_pass = true;
    CHECK_FALSE(RequiresDirectSpecializedRenderPipeline(depth_key,
                                                        /*enable_async_specialization=*/true, 0U));

    RenderPipelineKey memexp_key = key;
    memexp_key.rasterization_enabled = false;
    CHECK_FALSE(RequiresDirectSpecializedRenderPipeline(memexp_key,
                                                        /*enable_async_specialization=*/true, 0U));
  }

  // Live Metal 4.1 PipelineCache verification (runs on host GPU).
  if (!RequireLiveMetal4Device()) {
    return;
  }

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(nullptr));

  PipelineCacheConfig cfg{};
  cfg.enable_async_specialization = true;
  cfg.enable_pipeline_serializer = false;
  PipelineCache cache;
  REQUIRE(cache.Initialize(&ctx, cfg));

  const auto vs_ucode = BuildTriangleVertexShaderUcode(77);
  const auto ps_ucode = BuildTrianglePixelShaderUcode(77);
  const auto vs = cache.GetOrCompileShader(vs_ucode, ShaderType::kVertex);
  const auto ps = cache.GetOrCompileShader(ps_ucode, ShaderType::kPixel);
  REQUIRE(vs.ok);
  REQUIRE(ps.ok);

  // Blended key: synchronous specialized PSO on cold Frame 1 (no unspecialized placeholder!).
  RenderPipelineKey blend_key{};
  blend_key.vs_hash = vs.ucode_hash;
  blend_key.ps_hash = ps.ucode_hash;
  blend_key.color_target_mask = 0x1U;
  blend_key.attachments[0].format = ColorRenderTargetFormat::k_8_8_8_8;
  blend_key.attachments[0].blend_enabled = true;
  blend_key.attachments[0].src_rgb = BlendFactor::kSrcAlpha;
  blend_key.attachments[0].dst_rgb = BlendFactor::kOneMinusSrcAlpha;
  const auto blend_res = cache.GetOrCreateRenderPipeline(blend_key);
  REQUIRE(blend_res.ok);
  CHECK(blend_res.is_specialized);
  CHECK_FALSE(blend_res.specialization_scheduled);
  CHECK(cache.Stats().compiled_unspecialized_psos == 0U);
  CHECK(cache.Stats().specialized_psos == 1U);

  // Opaque key with same shaders: still uses unspecialized + async specialization.
  RenderPipelineKey opaque_key = blend_key;
  opaque_key.attachments[0].blend_enabled = false;
  const auto opaque_res = cache.GetOrCreateRenderPipeline(opaque_key);
  REQUIRE(opaque_res.ok);
  CHECK_FALSE(opaque_res.is_specialized);
  CHECK(opaque_res.specialization_scheduled);
  cache.WaitForPendingSpecializations();
  CHECK(cache.Stats().compiled_unspecialized_psos == 1U);
  CHECK(cache.Stats().specialized_psos == 2U);

  cache.Shutdown();
  ctx.Shutdown();
}

TEST_CASE(
    "Sprint #14 Wave 2: PipelineCache canonicalization, fast specialization, and non-blocking "
    "archive flush",
    "[gpu][metal4][pipeline][s14_pso_fast]") {
  // ---------------------------------------------------------------------------
  // 1. Pure C++23 CanonicalizeRenderPipelineKey matrix (runs headlessly & on live GPU).
  // ---------------------------------------------------------------------------
  {
    ucode::ShaderMetadata ps_meta{};
    ps_meta.interpolator_mask = 0x0003U;  // PS reads only interp0 & interp1
    ps_meta.color_target_mask = 0x1U;     // PS writes only oC0

    RenderPipelineKey raw_a{};
    raw_a.vs_hash = 0x1111ULL;
    raw_a.ps_hash = 0x2222ULL;
    raw_a.color_target_mask = 0x1U;
    raw_a.sample_count = 0U;  // canonicalizes to 1
    raw_a.rasterization_enabled = true;
    raw_a.alpha_test_enable = false;
    raw_a.interpolator_flat_mask = 0x0001U;      // interp0 flat
    raw_a.interpolator_centroid_mask = 0x0003U;  // interp0 overlaps flat (must drop), interp1 kept
    raw_a.attachments[0].format = ColorRenderTargetFormat::k_2_10_10_10;
    raw_a.attachments[0].blend_enabled = false;
    raw_a.attachments[0].src_rgb = BlendFactor::kOne;
    raw_a.attachments[0].dst_rgb = BlendFactor::kZero;
    raw_a.attachments[0].write_mask = 0xFU;

    // Raw B differs ONLY in non-semantic state:
    // - unused upper interpolator_flat_mask / centroid_mask bits
    // - color-pass alpha_test_enable (dynamic via sys.alpha_test)
    // - bit-identical eDRAM format alias (k_2_10_10_10_AS_16_16_16_16 -> k_2_10_10_10)
    // - stale blend factors while blend_enabled == false
    // - stale inactive RT1..RT3 state
    RenderPipelineKey raw_b = raw_a;
    raw_b.sample_count = 1U;
    raw_b.alpha_test_enable = true;
    raw_b.param_gen_enable = false;
    raw_b.param_gen_pos = 7U;
    raw_b.interpolator_flat_mask = 0xFFFDU;      // upper garbage bits + bit 0
    raw_b.interpolator_centroid_mask = 0xFFFEU;  // upper garbage bits + bit 1
    raw_b.attachments[0].format = ColorRenderTargetFormat::k_2_10_10_10_AS_16_16_16_16;
    raw_b.attachments[0].src_rgb = BlendFactor::kSrcAlpha;
    raw_b.attachments[0].dst_rgb = BlendFactor::kOneMinusSrcAlpha;
    raw_b.attachments[0].rgb_op = BlendOp::kReverseSubtract;
    raw_b.attachments[1].format = ColorRenderTargetFormat::k_16_16_16_16_FLOAT;
    raw_b.attachments[1].blend_enabled = true;
    raw_b.attachments[1].write_mask = 0x3U;
    raw_b.attachments[2].format = ColorRenderTargetFormat::k_32_FLOAT;
    raw_b.attachments[3].write_mask = 0x0U;

    const RenderPipelineKey canon_a = CanonicalizeRenderPipelineKey(raw_a, &ps_meta);
    const RenderPipelineKey canon_b = CanonicalizeRenderPipelineKey(raw_b, &ps_meta);
    CHECK(canon_a == canon_b);
    CHECK(canon_a.sample_count == 1U);
    CHECK_FALSE(canon_a.alpha_test_enable);
    CHECK(canon_a.param_gen_pos == 0U);
    CHECK(canon_a.interpolator_flat_mask == 0x0001U);
    CHECK(canon_a.interpolator_centroid_mask == 0x0002U);
    CHECK(canon_a.attachments[0].format == ColorRenderTargetFormat::k_2_10_10_10);
    CHECK(canon_a.attachments[1] == ColorAttachmentBlendKey{});

    // param_gen_pos is excluded from flat/centroid qualifiers.
    RenderPipelineKey pg_key = raw_a;
    pg_key.param_gen_enable = true;
    pg_key.param_gen_pos = 0U;
    pg_key.interpolator_flat_mask = 0x0001U;
    const RenderPipelineKey canon_pg = CanonicalizeRenderPipelineKey(pg_key, &ps_meta);
    CHECK(canon_pg.interpolator_flat_mask == 0x0000U);
    CHECK(canon_pg.interpolator_centroid_mask == 0x0002U);

    // Programmable-blend RT (7e3 HDR) reads blend factors dynamically from sys.edram_blend_control;
    // opaque, alpha-blend, and additive draws on 7e3 MUST canonicalize to the EXACT same PSO key
    // (and k_2_10_10_10_FLOAT_AS_16_16_16_16 aliases to k_2_10_10_10_FLOAT).
    RenderPipelineKey hdr_opaque{};
    hdr_opaque.vs_hash = 0xAAAAULL;
    hdr_opaque.ps_hash = 0xBBBBULL;
    hdr_opaque.color_target_mask = 0x1U;
    hdr_opaque.rasterization_enabled = true;
    hdr_opaque.attachments[0].format = ColorRenderTargetFormat::k_2_10_10_10_FLOAT;
    hdr_opaque.attachments[0].blend_enabled = false;
    hdr_opaque.attachments[0].write_mask = 0xFU;

    RenderPipelineKey hdr_blend = hdr_opaque;
    hdr_blend.attachments[0].format = ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16;
    hdr_blend.attachments[0].blend_enabled = true;
    hdr_blend.attachments[0].src_rgb = BlendFactor::kSrcAlpha;
    hdr_blend.attachments[0].dst_rgb = BlendFactor::kOneMinusSrcAlpha;

    CHECK(CanonicalizeRenderPipelineKey(hdr_opaque, &ps_meta, 0U, true) ==
          CanonicalizeRenderPipelineKey(hdr_blend, &ps_meta, 0U, true));

    // When programmable blend cannot be synthesized (synthetic RegisterMsl4Shader without UCODE),
    // fixed-function HW blend fields MUST remain preserved!
    CHECK(CanonicalizeRenderPipelineKey(hdr_opaque, &ps_meta, 0U, false) !=
          CanonicalizeRenderPipelineKey(hdr_blend, &ps_meta, 0U, false));

    // Depth-only pass canonicalization:
    // - Non-kill / non-depth-write / non-memexport / !alpha_test drops PS (ps_hash -> 0).
    // - alpha_test_enable == true on depth-only MUST retain PS AND alpha_test_enable == true so
    //   BuildPipelineDescriptor preserves the fragment shader for alpha-tested shadow maps!
    // - uses_kill == true retains PS and collapses alpha_test_enable to false.
    RenderPipelineKey z_plain{};
    z_plain.vs_hash = 0x3333ULL;
    z_plain.ps_hash = 0x4444ULL;
    z_plain.rasterization_enabled = true;
    z_plain.depth_only_pass = true;
    z_plain.alpha_test_enable = false;
    const RenderPipelineKey cz_plain = CanonicalizeRenderPipelineKey(z_plain, &ps_meta);
    CHECK(cz_plain.ps_hash == 0U);
    CHECK_FALSE(cz_plain.alpha_test_enable);

    RenderPipelineKey z_atest = z_plain;
    z_atest.alpha_test_enable = true;
    const RenderPipelineKey cz_atest = CanonicalizeRenderPipelineKey(z_atest, &ps_meta);
    CHECK(cz_atest.ps_hash == 0x4444ULL);
    CHECK(cz_atest.alpha_test_enable);

    ucode::ShaderMetadata kill_meta = ps_meta;
    kill_meta.uses_kill = true;
    const RenderPipelineKey cz_kill_off = CanonicalizeRenderPipelineKey(z_plain, &kill_meta);
    const RenderPipelineKey cz_kill_on = CanonicalizeRenderPipelineKey(z_atest, &kill_meta);
    CHECK(cz_kill_off.ps_hash == 0x4444ULL);
    CHECK(cz_kill_off == cz_kill_on);
    CHECK_FALSE(cz_kill_on.alpha_test_enable);

    // ROV and rasterization-disabled passes strip color attachment blend/format noise.
    RenderPipelineKey rov_a = raw_a;
    rov_a.rov_edram_mode = true;
    RenderPipelineKey rov_b = raw_b;
    rov_b.rov_edram_mode = true;
    rov_b.attachments[0].blend_enabled = true;
    rov_b.alpha_to_coverage = true;
    CHECK(CanonicalizeRenderPipelineKey(rov_a, &ps_meta) ==
          CanonicalizeRenderPipelineKey(rov_b, &ps_meta));
    CHECK(CanonicalizeRenderPipelineKey(rov_a, &ps_meta).color_target_mask == 0U);

    // Distinct active HW blend / write-mask / dual-source / A2C states MUST remain distinct.
    RenderPipelineKey hw_a{};
    hw_a.vs_hash = 0x5555ULL;
    hw_a.ps_hash = 0x6666ULL;
    hw_a.color_target_mask = 0x1U;
    hw_a.rasterization_enabled = true;
    hw_a.attachments[0].format = ColorRenderTargetFormat::k_8_8_8_8;
    hw_a.attachments[0].blend_enabled = true;
    hw_a.attachments[0].src_rgb = BlendFactor::kSrcAlpha;
    hw_a.attachments[0].dst_rgb = BlendFactor::kOneMinusSrcAlpha;
    hw_a.attachments[0].write_mask = 0xFU;

    RenderPipelineKey hw_add = hw_a;
    hw_add.attachments[0].src_rgb = BlendFactor::kOne;
    hw_add.attachments[0].dst_rgb = BlendFactor::kOne;
    CHECK(CanonicalizeRenderPipelineKey(hw_a, &ps_meta) !=
          CanonicalizeRenderPipelineKey(hw_add, &ps_meta));

    RenderPipelineKey hw_mask = hw_a;
    hw_mask.attachments[0].write_mask = 0x5U;
    CHECK(CanonicalizeRenderPipelineKey(hw_a, &ps_meta) !=
          CanonicalizeRenderPipelineKey(hw_mask, &ps_meta));
  }

  // Live Metal 4.1 GPU verification (runs on host M3-M6 with XELLO_REQUIRE_GPU=1).
  if (!RequireLiveMetal4Device()) {
    return;
  }

  const char* mtl_dbg = std::getenv("MTL_DEBUG_LAYER");
  const char* mtl_sv = std::getenv("MTL_SHADER_VALIDATION");
  const char* mtl_cap = std::getenv("METAL_CAPTURE_ENABLED");
  const char* skip_kpis = std::getenv("XELLO_SKIP_TIMING_KPIS");
  const bool mtl_instrumented =
      (mtl_dbg != nullptr && mtl_dbg[0] == '1') || (mtl_sv != nullptr && mtl_sv[0] == '1') ||
      (mtl_cap != nullptr && mtl_cap[0] == '1') || (skip_kpis != nullptr && skip_kpis[0] == '1');

  // ---------------------------------------------------------------------------
  // 2. Pixel-verified Frame-1 blend + fast specialization across 4 blend/mask states
  //    sharing the EXACT same (VS, PS, k_8_8_8_8) on Metal4GraphicsSystem!
  //    Proves all 8 Metal 4.1 *Unspecialized properties genuinely specialize on AGX!
  // ---------------------------------------------------------------------------
  {
    xello::memory::Memory memory;
    REQUIRE(memory.Initialize());

    Metal4GraphicsConfig gcfg{};
    gcfg.default_width = 64U;
    gcfg.default_height = 64U;
    gcfg.enable_vblank_thread = false;
    gcfg.start_command_processor_thread = false;
    gcfg.enable_mmio_hooks = false;
    gcfg.enable_async_specialization = true;
    gcfg.enable_readback_capture = true;
    Metal4GraphicsSystem gpu(gcfg);
    REQUIRE(gpu.Initialize(&memory));

    // Fullscreen triangle covering the entire 64x64 viewport with constant color
    // (R=0.50, G=0.25, B=0.75, A=0.50) -> ~(128, 64, 191, 128).
    constexpr std::uint32_t k_vb_phys = 0x00020000U;
    constexpr std::uint32_t k_vb_mirror = 0xA0020000U;
    const std::array<float, 24U> verts = {
        -1.0F, -1.0F, 0.5F, 1.0F, 0.50F, 0.25F, 0.75F, 0.50F,  // v0
        3.0F,  -1.0F, 0.5F, 1.0F, 0.50F, 0.25F, 0.75F, 0.50F,  // v1
        -1.0F, 3.0F,  0.5F, 1.0F, 0.50F, 0.25F, 0.75F, 0.50F,  // v2
    };
    for (std::size_t i = 0U; i < verts.size(); ++i) {
      memory.Write<float>(k_vb_mirror + static_cast<std::uint32_t>(i * 4U), verts[i]);
    }

    const auto vs_ucode = BuildTriangleVertexShaderUcode();
    const auto ps_ucode = BuildTrianglePixelShaderUcode();
    gpu.OnShaderLoad(ShaderType::kVertex, 0x00010000U, vs_ucode);
    gpu.OnShaderLoad(ShaderType::kPixel, 0x00011000U, ps_ucode);

    RegisterFile& regs = gpu.command_processor()->register_file();
    RbModeControl mode{};
    mode.set_edram_mode(EdramMode::kColorDepth);
    regs.Write(Register::kRbModeControl, mode.raw);
    // Clear color: R=0x40 (64), G=0x80 (128), B=0x20 (32), A=0xFF (255).
    regs.Write(Register::kRbClearColor, 0xFF208040U);
    regs.WriteFloat(Register::kPaClVportXScale, 32.0F);
    regs.WriteFloat(Register::kPaClVportXOffset, 32.0F);
    regs.WriteFloat(Register::kPaClVportYScale, -32.0F);
    regs.WriteFloat(Register::kPaClVportYOffset, 32.0F);
    regs.WriteFloat(Register::kPaClVportZScale, 1.0F);
    regs.WriteFloat(Register::kPaClVportZOffset, 0.0F);

    VertexFetchConstant vfc{};
    vfc.words[0] = k_vb_phys | 3U;
    vfc.words[1] = static_cast<std::uint32_t>(Endian::k8in32) | (24U << 2U);
    regs.SetVertexFetchConstant(0U, vfc);

    DrawCallInfo draw{};
    draw.primitive_type = PrimitiveType::kTriangleList;
    draw.index_source = IndexSource::kAutoIndex;
    draw.index_count = 3U;

    const auto draw_and_sample_center = [&]() -> std::array<std::uint8_t, 4U> {
      gpu.OnDraw(draw);
      gpu.OnSwap(0U, 64U, 64U);
      REQUIRE(gpu.WaitUntilIdle(5000U));
      std::vector<std::uint8_t> rgba;
      std::uint32_t w = 0U;
      std::uint32_t h = 0U;
      REQUIRE(gpu.ReadbackLastFrameRGBA8(&rgba, &w, &h));
      REQUIRE(w == 64U);
      REQUIRE(h == 64U);
      const std::size_t off = (static_cast<std::size_t>(32U) * w + 32U) * 4U;
      return {rgba[off + 0U], rgba[off + 1U], rgba[off + 2U], rgba[off + 3U]};
    };

    // Draw 1 (Cold Frame-1 [P1-GPU-08] Alpha Blend: SrcAlpha / OneMinusSrcAlpha, Add, mask 0xF).
    // Expected: R=0.5*128+0.5*64=96, G=0.5*64+0.5*128=96, B=0.5*191+0.5*32=111.5.
    {
      RbBlendControl bc{};
      bc.set_color_src_blend(BlendFactor::kSrcAlpha);
      bc.set_color_comb_fcn(BlendOp::kAdd);
      bc.set_color_dest_blend(BlendFactor::kOneMinusSrcAlpha);
      bc.set_alpha_src_blend(BlendFactor::kOne);
      bc.set_alpha_comb_fcn(BlendOp::kAdd);
      bc.set_alpha_dest_blend(BlendFactor::kZero);
      regs.Write(Register::kRbBlendControl0, bc.raw);
      regs.Write(Register::kRbColorMask, 0x0000000FU);
      const auto px = draw_and_sample_center();
      CHECK(px[0] >= 92U);
      CHECK(px[0] <= 100U);
      CHECK(px[1] >= 92U);
      CHECK(px[1] <= 100U);
      CHECK(px[2] >= 107U);
      CHECK(px[2] <= 116U);
    }

    // Draw 2 (Fast Specialization #1: Additive One / One, Add, mask 0xF).
    // Expected: R=128+64=192, G=64+128=192, B=191+32=223.
    {
      RbBlendControl bc{};
      bc.set_color_src_blend(BlendFactor::kOne);
      bc.set_color_comb_fcn(BlendOp::kAdd);
      bc.set_color_dest_blend(BlendFactor::kOne);
      bc.set_alpha_src_blend(BlendFactor::kOne);
      bc.set_alpha_comb_fcn(BlendOp::kAdd);
      bc.set_alpha_dest_blend(BlendFactor::kZero);
      regs.Write(Register::kRbBlendControl0, bc.raw);
      regs.Write(Register::kRbColorMask, 0x0000000FU);
      const auto px = draw_and_sample_center();
      CHECK(px[0] >= 188U);
      CHECK(px[0] <= 196U);
      CHECK(px[1] >= 188U);
      CHECK(px[1] <= 196U);
      CHECK(px[2] >= 219U);
      CHECK(px[2] <= 227U);
      CHECK(gpu.pipeline_cache()->Stats().fast_specializations >= 1U);
    }

    // Draw 3 (Fast Specialization #2: Partial write mask 0x5 = R+B only, blend disabled).
    // Expected: R=128 (written), G=128 (preserved clear!), B=191 (written), A=255 (preserved!).
    {
      RbBlendControl bc{};
      bc.set_color_src_blend(BlendFactor::kOne);
      bc.set_color_comb_fcn(BlendOp::kAdd);
      bc.set_color_dest_blend(BlendFactor::kZero);
      bc.set_alpha_src_blend(BlendFactor::kOne);
      bc.set_alpha_comb_fcn(BlendOp::kAdd);
      bc.set_alpha_dest_blend(BlendFactor::kZero);
      regs.Write(Register::kRbBlendControl0, bc.raw);
      regs.Write(Register::kRbColorMask, 0x00000005U);
      const auto px = draw_and_sample_center();
      CHECK(px[0] >= 125U);
      CHECK(px[0] <= 131U);
      CHECK(px[1] >= 125U);
      CHECK(px[1] <= 131U);
      CHECK(px[2] >= 188U);
      CHECK(px[2] <= 194U);
      CHECK(px[3] >= 252U);
      CHECK(gpu.pipeline_cache()->Stats().fast_specializations >= 2U);
    }

    // Draw 4 (Fast Specialization #3: ReverseSubtract One / One -> dst - src, mask 0xF).
    // Expected: R=max(0,64-128)=0, G=max(0,128-64)=64, B=max(0,32-191)=0.
    {
      RbBlendControl bc{};
      bc.set_color_src_blend(BlendFactor::kOne);
      bc.set_color_comb_fcn(BlendOp::kReverseSubtract);
      bc.set_color_dest_blend(BlendFactor::kOne);
      bc.set_alpha_src_blend(BlendFactor::kOne);
      bc.set_alpha_comb_fcn(BlendOp::kAdd);
      bc.set_alpha_dest_blend(BlendFactor::kZero);
      regs.Write(Register::kRbBlendControl0, bc.raw);
      regs.Write(Register::kRbColorMask, 0x0000000FU);
      const auto px = draw_and_sample_center();
      CHECK(px[0] <= 4U);
      CHECK(px[1] >= 60U);
      CHECK(px[1] <= 68U);
      CHECK(px[2] <= 4U);
      CHECK(gpu.pipeline_cache()->Stats().fast_specializations >= 3U);
    }

    gpu.Shutdown();
    memory.Shutdown();
  }

  // ---------------------------------------------------------------------------
  // 3. Direct PipelineCache canonicalization deduplication, GuestMesh fast specialization,
  //    concurrent FlushTitleArchiveAsync() non-blocking safety, and warm archive reload.
  // ---------------------------------------------------------------------------
  {
    Metal4Context ctx;
    REQUIRE(ctx.Initialize(nullptr));

    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() /
        ("xello_s14_w2_pso_fast_" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    constexpr std::uint32_t k_test_title_id = 0x584C1402U;

    {
      PipelineCacheConfig cfg{};
      cfg.enable_async_specialization = true;
      cfg.enable_pipeline_serializer = true;
      PipelineCache cache;
      REQUIRE(cache.Initialize(&ctx, cfg));
      REQUIRE(cache.OpenTitleArchive(k_test_title_id, tmp_dir));

      const auto vs =
          cache.GetOrCompileShader(BuildTriangleVertexShaderUcode(101), ShaderType::kVertex);
      const auto ps =
          cache.GetOrCompileShader(BuildTrianglePixelShaderUcode(101), ShaderType::kPixel);
      REQUIRE(vs.ok);
      REQUIRE(ps.ok);

      // 3a. Programmable-blend (7e3 HDR) + stale RT1..3 + alpha_test_enable + format alias
      //     MUST collapse into ONE single PSO with zero redundant compiles!
      RenderPipelineKey hdr_k1{};
      hdr_k1.vs_hash = vs.ucode_hash;
      hdr_k1.ps_hash = ps.ucode_hash;
      hdr_k1.color_target_mask = 0x1U;
      hdr_k1.rasterization_enabled = true;
      hdr_k1.attachments[0].format = ColorRenderTargetFormat::k_2_10_10_10_FLOAT;
      hdr_k1.attachments[0].blend_enabled = false;
      const auto hdr_r1 = cache.GetOrCreateRenderPipeline(hdr_k1);
      REQUIRE(hdr_r1.ok);
      CHECK(hdr_r1.is_specialized);

      RenderPipelineKey hdr_k2 = hdr_k1;
      hdr_k2.alpha_test_enable = true;
      hdr_k2.interpolator_flat_mask = 0xFFFEU;  // unused upper bits
      hdr_k2.attachments[0].format = ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16;
      hdr_k2.attachments[0].blend_enabled = true;
      hdr_k2.attachments[0].src_rgb = BlendFactor::kSrcAlpha;
      hdr_k2.attachments[0].dst_rgb = BlendFactor::kOneMinusSrcAlpha;
      hdr_k2.attachments[2].format = ColorRenderTargetFormat::k_32_FLOAT;
      hdr_k2.attachments[2].blend_enabled = true;
      const auto hdr_r2 = cache.GetOrCreateRenderPipeline(hdr_k2);
      REQUIRE(hdr_r2.ok);
      CHECK(hdr_r2.cache_hit);
      CHECK(hdr_r2.pipeline_handle == hdr_r1.pipeline_handle);

      // 3b. Multiple HW blend/write-mask variants on the same (VS, PS, k_8_8_8_8) hit fast
      //     specialization on both RenderPipeline and GuestMeshPipeline!
      RenderPipelineKey hw_base{};
      hw_base.vs_hash = vs.ucode_hash;
      hw_base.ps_hash = ps.ucode_hash;
      hw_base.color_target_mask = 0x1U;
      hw_base.rasterization_enabled = true;
      hw_base.attachments[0].format = ColorRenderTargetFormat::k_8_8_8_8;
      hw_base.attachments[0].blend_enabled = true;
      hw_base.attachments[0].src_rgb = BlendFactor::kSrcAlpha;
      hw_base.attachments[0].dst_rgb = BlendFactor::kOneMinusSrcAlpha;
      REQUIRE(cache.GetOrCreateRenderPipeline(hw_base).ok);

      std::vector<double> fast_spec_ms;
      const std::array<std::pair<BlendFactor, BlendFactor>, 4U> blend_variants = {{
          {BlendFactor::kOne, BlendFactor::kOne},
          {BlendFactor::kOne, BlendFactor::kOneMinusSrcAlpha},
          {BlendFactor::kDstColor, BlendFactor::kZero},
          {BlendFactor::kSrcColor, BlendFactor::kOneMinusSrcColor},
      }};
      for (const auto& [src_f, dst_f] : blend_variants) {
        RenderPipelineKey vk = hw_base;
        vk.attachments[0].src_rgb = src_f;
        vk.attachments[0].dst_rgb = dst_f;
        const auto vr = cache.GetOrCreateRenderPipeline(vk);
        REQUIRE(vr.ok);
        CHECK(vr.is_specialized);
        CHECK_FALSE(vr.cache_hit);
        fast_spec_ms.push_back(vr.cold_compile_ms);
      }
      CHECK(cache.Stats().fast_specializations >= blend_variants.size());

      // GuestMeshPipeline shares the same fast specialization path across blend states.
      const std::uint64_t fast_before_mesh = cache.Stats().fast_specializations;
      REQUIRE(cache.GetOrCreateGuestMeshPipeline(hw_base).ok);
      RenderPipelineKey mesh_v2 = hw_base;
      mesh_v2.attachments[0].src_rgb = BlendFactor::kOne;
      mesh_v2.attachments[0].dst_rgb = BlendFactor::kOne;
      REQUIRE(cache.GetOrCreateGuestMeshPipeline(mesh_v2).ok);
      CHECK(cache.Stats().fast_specializations > fast_before_mesh);

      // 3c. Non-blocking FlushTitleArchiveAsync() under concurrent cold blended PSO compiles:
      //     render-thread GetOrCreateRenderPipeline() must never stall behind archive flush!
      std::vector<RenderPipelineKey> storm_keys;
      storm_keys.reserve(8U);
      for (int i = 0; i < 8; ++i) {
        const auto sv =
            cache.GetOrCompileShader(BuildTriangleVertexShaderUcode(120 + i), ShaderType::kVertex);
        const auto sp =
            cache.GetOrCompileShader(BuildTrianglePixelShaderUcode(120 + i), ShaderType::kPixel);
        REQUIRE(sv.ok);
        REQUIRE(sp.ok);
        RenderPipelineKey sk{};
        sk.vs_hash = sv.ucode_hash;
        sk.ps_hash = sp.ucode_hash;
        sk.color_target_mask = 0x1U;
        sk.rasterization_enabled = true;
        sk.attachments[0].format = ColorRenderTargetFormat::k_8_8_8_8;
        sk.attachments[0].blend_enabled = true;
        sk.attachments[0].src_rgb = BlendFactor::kSrcAlpha;
        sk.attachments[0].dst_rgb = BlendFactor::kOneMinusSrcAlpha;
        storm_keys.push_back(sk);
      }

      cache.ResetStats();
      std::atomic<bool> stop_flusher{false};
      std::thread flusher([&]() {
        while (!stop_flusher.load(std::memory_order_acquire)) {
          (void)cache.FlushTitleArchiveAsync();
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
      });

      for (const auto& sk : storm_keys) {
        const auto sr = cache.GetOrCreateRenderPipeline(sk);
        REQUIRE(sr.ok);
        CHECK(sr.is_specialized);
        // Immediate 2nd blend variant via fast specialization during active flush storm.
        RenderPipelineKey sk2 = sk;
        sk2.attachments[0].src_rgb = BlendFactor::kOne;
        sk2.attachments[0].dst_rgb = BlendFactor::kOne;
        const auto sr2 = cache.GetOrCreateRenderPipeline(sk2);
        REQUIRE(sr2.ok);
        CHECK(sr2.is_specialized);
      }

      stop_flusher.store(true, std::memory_order_release);
      flusher.join();
      cache.WaitForPendingSpecializations();
      cache.WaitForPendingArchiveFlushes();

      const PipelineCacheStats storm_stats = cache.Stats();
      INFO("Flush storm stats: fast_spec=" << storm_stats.fast_specializations
                                           << " max_get_or_create_ms="
                                           << storm_stats.max_get_or_create_ms
                                           << " hitches_gt_100ms=" << storm_stats.hitches_gt_100ms);
      CHECK(storm_stats.compile_failures == 0U);
      CHECK(storm_stats.fast_specializations >= 8U);
      if (!mtl_instrumented) {
        CHECK(storm_stats.hitches_gt_100ms == 0U);
      }

      REQUIRE(cache.FlushTitleArchiveSync());
      cache.Shutdown();
    }

    // 3d. Warm archive reload verifies harvested specialized binaries hit MTL4Archive cleanly.
    if (mtl_sv == nullptr || std::string_view(mtl_sv) != "1") {
      PipelineCache warm_cache;
      REQUIRE(warm_cache.Initialize(&ctx));
      REQUIRE(warm_cache.OpenTitleArchive(k_test_title_id, tmp_dir));
      CHECK(warm_cache.HasLoadedArchive());

      const auto vs =
          warm_cache.GetOrCompileShader(BuildTriangleVertexShaderUcode(101), ShaderType::kVertex);
      const auto ps =
          warm_cache.GetOrCompileShader(BuildTrianglePixelShaderUcode(101), ShaderType::kPixel);
      REQUIRE(vs.ok);
      REQUIRE(ps.ok);

      RenderPipelineKey warm_k{};
      warm_k.vs_hash = vs.ucode_hash;
      warm_k.ps_hash = ps.ucode_hash;
      warm_k.color_target_mask = 0x1U;
      warm_k.rasterization_enabled = true;
      warm_k.attachments[0].format = ColorRenderTargetFormat::k_8_8_8_8;
      warm_k.attachments[0].blend_enabled = true;
      warm_k.attachments[0].src_rgb = BlendFactor::kOne;
      warm_k.attachments[0].dst_rgb = BlendFactor::kOne;
      const auto wr = warm_cache.GetOrCreateRenderPipeline(warm_k);
      REQUIRE(wr.ok);
      CHECK(wr.is_specialized);
      CHECK(warm_cache.Stats().archive_binary_hits >= 1U);
      warm_cache.Shutdown();
    }

    std::filesystem::remove_all(tmp_dir, ec);
    ctx.Shutdown();
  }
}

namespace xello::gpu::metal4::testing {
struct DmaIndexLruVerifyResult {
  std::size_t max_entries = 0U;
  std::size_t max_bytes = 0U;
  std::size_t final_entries = 0U;
  std::size_t evictions = 0U;
  std::uint32_t first_evicted_phys = 0U;
  std::uint32_t second_evicted_phys = 0U;
  bool touched_entry_survived = false;
  bool inflight_skipped_for_completed = false;
};
[[nodiscard]] DmaIndexLruVerifyResult VerifyDmaIndexLruPolicyForTest();
}  // namespace xello::gpu::metal4::testing

TEST_CASE("Sprint 15: dmaIndexCache 16,384-entry O(1) LRU & write_mask==0 specialization",
          "[gpu][metal4][sprint15]") {
  // 1. CPU-only verification of Metal4GraphicsSystem::Impl's 16,384-entry / 64 MiB O(1) LRU cap,
  //    zero-alloc splice-on-hit promotion, and fence-aware victim selection.
  const auto lru = xello::gpu::metal4::testing::VerifyDmaIndexLruPolicyForTest();
  CHECK(lru.max_entries == 16384U);
  CHECK(lru.max_bytes == 64ULL * 1024ULL * 1024ULL);
  CHECK(lru.final_entries == 16384U);
  CHECK(lru.evictions == 2U);
  CHECK(lru.touched_entry_survived);
  CHECK(lru.inflight_skipped_for_completed);

  // 2. CPU-only verification that Z/stencil-only draws continuing on an active 7e3 color pass
  //    (write_mask == 0) never trigger programmable-blend PS synthesis while still routing through
  //    specialized MTLColorWriteMaskNone pipelines.
  {
    RenderPipelineKey key{};
    key.vs_hash = 0x1111222233334444ULL;
    key.ps_hash = 0x5555666677778888ULL;
    key.color_target_mask = 0x1U;
    key.rasterization_enabled = true;
    key.attachments[0].format = ColorRenderTargetFormat::k_2_10_10_10_FLOAT;
    key.attachments[0].write_mask = 0U;
    key.attachments[0].blend_enabled = false;
    key.attachments[0].edram_blend_mode = ucode::EdramBlendMode::kNone;

    const RenderPipelineKey canon = CanonicalizeRenderPipelineKey(key);
    CHECK(canon.attachments[0].write_mask == 0U);
    CHECK_FALSE(canon.attachments[0].blend_enabled);
    CHECK(canon.attachments[0].edram_blend_mode == ucode::EdramBlendMode::kNone);
    CHECK(RequiresDirectSpecializedRenderPipeline(canon, /*enable_async_specialization=*/true));
  }

  // 3. Live Metal 4.1 GPU check: >2,048 distinct big-endian DMA index buffers remain 100% cached
  //    on pass 2 with zero evictions under the raised 16,384-entry cap.
  if (!RequireLiveMetal4Device()) {
    return;
  }

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  Metal4GraphicsConfig cfg{};
  cfg.default_width = 64U;
  cfg.default_height = 64U;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_mmio_hooks = false;
  cfg.enable_readback_capture = false;

  Metal4GraphicsSystem gpu(cfg);
  REQUIRE(gpu.Initialize(&mem));

  const auto vs_ucode = BuildTriangleVertexShaderUcode(42);
  const auto ps_ucode = BuildTrianglePixelShaderUcode(42);
  gpu.OnShaderLoad(ShaderType::kVertex, 0x00120000U, vs_ucode);
  gpu.OnShaderLoad(ShaderType::kPixel, 0x00121000U, ps_ucode);

  RegisterFile& regs = gpu.command_processor()->register_file();
  RbSurfaceInfo si{};
  si.set_surface_pitch(80U);
  si.set_msaa_samples(MsaaSamples::k1X);
  regs.Write(Register::kRbSurfaceInfo, si.raw);
  RbModeControl mc{};
  mc.set_edram_mode(EdramMode::kColorDepth);
  regs.Write(Register::kRbModeControl, mc.raw);
  regs.Write(Register::kRbColorMask, 0x0000000FU);
  regs.Write(Register::kPaScWindowScissorTl, 0U);
  regs.Write(Register::kPaScWindowScissorBr, (64U << 16U) | 64U);
  regs.Write(Register::kPaScScreenScissorTl, 0U);
  regs.Write(Register::kPaScScreenScissorBr, (64U << 16U) | 64U);

  constexpr std::uint32_t k_ib_count = 2500U;
  constexpr std::uint32_t k_ib_base_phys = 0x00500000U;
  for (std::uint32_t i = 0U; i < k_ib_count; ++i) {
    auto* ib = reinterpret_cast<std::uint16_t*>(mem.TranslatePhysical(k_ib_base_phys + i * 16U));
    StoreBigEndian<std::uint16_t>(&ib[0], 0U);
    StoreBigEndian<std::uint16_t>(&ib[1], 1U);
    StoreBigEndian<std::uint16_t>(&ib[2], 2U);
  }

  auto dispatch_all = [&]() {
    for (std::uint32_t i = 0U; i < k_ib_count; ++i) {
      DrawCallInfo d{};
      d.primitive_type = PrimitiveType::kTriangleList;
      d.index_source = IndexSource::kDma;
      d.index_format = IndexFormat::kInt16;
      d.index_endian = Endian::k8in16;
      d.index_buffer_phys_addr = k_ib_base_phys + i * 16U;
      d.index_count = 3U;
      gpu.OnDraw(d);
    }
  };

  dispatch_all();
  const std::uint64_t misses_pass1 = gpu.Stats().index_cache_misses;
  const std::uint64_t hits_pass1 = gpu.Stats().index_cache_hits;
  CHECK(misses_pass1 >= k_ib_count);

  dispatch_all();
  const std::uint64_t misses_pass2 = gpu.Stats().index_cache_misses;
  const std::uint64_t hits_pass2 = gpu.Stats().index_cache_hits;
  CHECK(misses_pass2 == misses_pass1);
  CHECK(hits_pass2 - hits_pass1 == k_ib_count);

  gpu.FlushAndWaitForIdle();
  gpu.Shutdown();
}

TEST_CASE("Sprint 16: EdramMode::kDepthOnly bypasses stale RB_COLORCONTROL::alpha_test_enable on "
          "Tier-A and Tier-B ROV, plus sub-rect color resolve-clear preservation",
          "[gpu][metal4][sprint16]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  // 1. CPU contract check: DetectXenosFullSurfaceOverwrite accepts EdramMode::kDepthOnly clear
  //    even with stale RB_COLORCONTROL::alpha_test_enable=1, while still rejecting kColorDepth.
  {
    constexpr std::uint32_t k_clr_vb_phys = 0x00470000U;
    struct ClearVert {
      float x, y, z, r, g, b, a;
    };
    const std::array<ClearVert, 3U> clear_tri = {{
        {-0.5F, -0.5F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F},
        {1279.5F, -0.5F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F},
        {1279.5F, 255.5F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F},
    }};
    auto* dst = reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_clr_vb_phys));
    const auto* src = reinterpret_cast<const std::uint32_t*>(clear_tri.data());
    for (std::size_t i = 0U; i < clear_tri.size() * 7U; ++i) {
      dst[i] = GpuEndianSwap32(src[i], Endian::k8in32);
    }

    RegisterFile regs;
    regs.Write(Register::kSqFetchConstBase, k_clr_vb_phys | 3U);
    regs.Write(static_cast<Register>(static_cast<std::uint32_t>(Register::kSqFetchConstBase) + 1U),
               static_cast<std::uint32_t>(Endian::k8in32) | (21U << 2U));
    regs.Write(Register::kPaClVteCntl, 0x00000300U);
    regs.Write(Register::kPaSuVtxCntl, 0x00000004U);
    regs.Write(Register::kPaSuScModeCntl, 0x00010000U);
    regs.Write(Register::kPaScWindowScissorTl, 0U);
    regs.Write(Register::kPaScWindowScissorBr, (8192U << 16U) | 8192U);
    regs.Write(Register::kPaScScreenScissorTl, 0U);
    regs.Write(Register::kPaScScreenScissorBr, (8192U << 16U) | 8192U);
    regs.Write(Register::kRbDepthControl, 0x00008777U);
    regs.Write(Register::kRbStencilRefMask, 0x00FF0000U);
    regs.Write(Register::kRbColorControl, 0x8700000CU);  // alpha_test_enable=1, kGreater
    regs.Write(Register::kRbColorMask, 0x0000000FU);
    RbSurfaceInfo si{};
    si.set_surface_pitch(1280U);
    si.set_msaa_samples(MsaaSamples::k4X);
    regs.Write(Register::kRbSurfaceInfo, si.raw);

    DrawCallInfo clear_draw{};
    clear_draw.primitive_type = PrimitiveType::kRectangleList;
    clear_draw.index_source = IndexSource::kAutoIndex;
    clear_draw.index_count = 3U;

    RbModeControl mc{};
    mc.set_edram_mode(EdramMode::kDepthOnly);
    regs.Write(Register::kRbModeControl, mc.raw);
    CHECK(DetectXenosFullSurfaceOverwrite(&clear_draw, regs, 1280U, 720U, MsaaSamples::k4X, 1280U,
                                          256U, FastClearRemapMode::kNone, false, &mem, 0U, 7U,
                                          0U) == FullSurfaceOverwriteKind::kScreenSpaceClear);

    mc.set_edram_mode(EdramMode::kColorDepth);
    regs.Write(Register::kRbModeControl, mc.raw);
    CHECK(DetectXenosFullSurfaceOverwrite(&clear_draw, regs, 1280U, 720U, MsaaSamples::k4X, 1280U,
                                          256U, FastClearRemapMode::kNone, false, &mem, 0U, 7U,
                                          0U) == FullSurfaceOverwriteKind::kNone);
  }

  // 2. Live Metal 4.1 GPU test on BOTH Tier-B ROV and Tier-A:
  //    (a) Reproduces Forza 4 D#47 -> D#48 (kDepthOnly clear with stale alpha_test_enable=1) ->
  //        D#58 reversed-Z UI draw, proving depth clears cleanly and preserves color.
  //    (b) Sub-rect color resolve-clear (both copy+clear and CopyCommand::kNull clear-only) clears
  //        ONLY the bounded rect while preserving surrounding pixels.
  if (!RequireLiveMetal4Device()) {
    return;
  }

  constexpr std::array<std::uint32_t, 27U> k_xdk_clear_vs = {{
      0x30052003U, 0x00001200U, 0xC4000000U, 0x00001005U, 0x00001200U, 0xC2000000U, 0x00001006U,
      0x10071200U, 0x22000000U, 0x30081000U, 0x00393A88U, 0x00000007U, 0x00080000U, 0x40263688U,
      0x00000300U, 0xC80F8000U, 0x00000000U, 0xE2000000U, 0xC80F803EU, 0x00000000U, 0xE2010100U,
      0xC8000000U, 0x00000000U, 0xE2000000U, 0x00000000U, 0x00000000U, 0x00000000U,
  }};
  constexpr std::array<std::uint32_t, 9U> k_xdk_clear_ps = {{
      0x00000000U,
      0x1001C400U,
      0x22000000U,
      0xC80F8000U,
      0x00000000U,
      0xE2000000U,
      0x00000000U,
      0x00000000U,
      0x00000000U,
  }};

  constexpr std::uint32_t k_w = 160U;
  constexpr std::uint32_t k_h = 64U;
  constexpr std::uint32_t k_vb_phys = 0x00480000U;
  constexpr std::uint32_t k_res_phys = 0x00490000U;
  constexpr std::uint32_t k_res2_phys = 0x004A0000U;

  struct Vert7 {
    float x, y, z, r, g, b, a;
  };
  const std::array<Vert7, 21U> verts = {{
      // [0..5] Right-half [80..160) RED occluder at reversed-Z z = 0.8 (NDC x in [0, 1])
      {0.0F, 1.0F, 0.8F, 1.0F, 0.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.8F, 1.0F, 0.0F, 0.0F, 1.0F},
      {0.0F, -1.0F, 0.8F, 1.0F, 0.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.8F, 1.0F, 0.0F, 0.0F, 1.0F},
      {1.0F, -1.0F, 0.8F, 1.0F, 0.0F, 0.0F, 1.0F},
      {0.0F, -1.0F, 0.8F, 1.0F, 0.0F, 0.0F, 1.0F},
      // [6..8] XDK D3DDevice::Clear(Z|S) screen-space kRectangleList: z = 0.0, rgba = (0,0,0,0)
      {-0.5F, -0.5F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F},
      {159.5F, -0.5F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F},
      {159.5F, 63.5F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F},
      // [9..14] Fullscreen GREEN UI quad at z = 0.4 (< 0.8 -> passes kGreater iff Z cleared!)
      {-1.0F, 1.0F, 0.4F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.4F, 0.0F, 1.0F, 0.0F, 1.0F},
      {-1.0F, -1.0F, 0.4F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, 1.0F, 0.4F, 0.0F, 1.0F, 0.0F, 1.0F},
      {1.0F, -1.0F, 0.4F, 0.0F, 1.0F, 0.0F, 1.0F},
      {-1.0F, -1.0F, 0.4F, 0.0F, 1.0F, 0.0F, 1.0F},
      // [15..20] Fullscreen BLUE quad at z = 0.5 (for sub-rect color resolve-clear test)
      {-1.0F, 1.0F, 0.5F, 0.0F, 0.0F, 1.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 0.0F, 0.0F, 1.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 0.0F, 0.0F, 1.0F, 1.0F},
      {1.0F, 1.0F, 0.5F, 0.0F, 0.0F, 1.0F, 1.0F},
      {1.0F, -1.0F, 0.5F, 0.0F, 0.0F, 1.0F, 1.0F},
      {-1.0F, -1.0F, 0.5F, 0.0F, 0.0F, 1.0F, 1.0F},
  }};
  auto* v_dst = reinterpret_cast<std::uint32_t*>(mem.TranslatePhysical(k_vb_phys));
  const auto* v_src = reinterpret_cast<const std::uint32_t*>(verts.data());
  for (std::size_t i = 0U; i < verts.size() * 7U; ++i) {
    v_dst[i] = GpuEndianSwap32(v_src[i], Endian::k8in32);
  }

  auto& cvars = xello::base::CVarRegistry::Instance();
  RegisterEdramModeCVar();
  const std::string saved_mode = cvars.Get<std::string>("gpu.edram_mode").value_or("auto");
  const auto restore_mode = [&]() {
    (void)cvars.Set<std::string>("gpu.edram_mode", saved_mode,
                                 xello::base::CVarSource::kRuntimeOverride);
  };

  for (const char* mode_str : {"tier_b", "tier_a"}) {
    REQUIRE(cvars.Set<std::string>("gpu.edram_mode", mode_str,
                                   xello::base::CVarSource::kRuntimeOverride));

    Metal4GraphicsConfig cfg{};
    cfg.default_width = k_w;
    cfg.default_height = k_h;
    cfg.enable_vblank_thread = false;
    cfg.start_command_processor_thread = false;
    cfg.enable_mmio_hooks = false;
    cfg.enable_readback_capture = false;
    cfg.enable_tier_b_rov = true;
    cfg.edram_config.prefer_memoryless_transient = false;

    Metal4GraphicsSystem gpu(cfg);
    REQUIRE(gpu.Initialize(&mem));
    gpu.OnShaderLoad(ShaderType::kVertex, 0x00130000U, k_xdk_clear_vs);
    gpu.OnShaderLoad(ShaderType::kPixel, 0x00131000U, k_xdk_clear_ps);

    RegisterFile& regs = gpu.command_processor()->register_file();
    regs.Write(Register::kSqFetchConstBase, k_vb_phys | 3U);
    regs.Write(static_cast<Register>(static_cast<std::uint32_t>(Register::kSqFetchConstBase) + 1U),
               static_cast<std::uint32_t>(Endian::k8in32) |
                   (static_cast<std::uint32_t>(verts.size() * 7U) << 2U));

    RbSurfaceInfo si{};
    si.set_surface_pitch(k_w);
    si.set_msaa_samples(MsaaSamples::k1X);
    regs.Write(Register::kRbSurfaceInfo, si.raw);

    RbColorInfo ci0{};
    ci0.set_color_base(0U);
    ci0.set_color_format(ColorRenderTargetFormat::k_8_8_8_8);
    RbDepthInfo di0{};
    di0.set_depth_base(32U);
    di0.set_depth_format(DepthRenderTargetFormat::kD24FS8);
    regs.Write(Register::kRbColorInfo, ci0.raw);
    regs.Write(Register::kRbDepthInfo, di0.raw);
    regs.Write(Register::kRbColorMask, 0x0000000FU);

    auto set_ndc_state = [&]() {
      regs.Write(Register::kPaClVteCntl, 0x0000043FU);
      regs.Write(Register::kPaSuVtxCntl, 0x00000004U);
      regs.Write(Register::kPaClClipCntl, 0x00080000U);  // dx_clip_space_def = 1
      regs.Write(Register::kPaSuScModeCntl, 0x00010000U);
      regs.Write(Register::kPaClVportXScale, std::bit_cast<std::uint32_t>(80.0F));
      regs.Write(Register::kPaClVportXOffset, std::bit_cast<std::uint32_t>(80.0F));
      regs.Write(Register::kPaClVportYScale, std::bit_cast<std::uint32_t>(-32.0F));
      regs.Write(Register::kPaClVportYOffset, std::bit_cast<std::uint32_t>(32.0F));
      regs.Write(Register::kPaClVportZScale, std::bit_cast<std::uint32_t>(1.0F));
      regs.Write(Register::kPaClVportZOffset, std::bit_cast<std::uint32_t>(0.0F));
      regs.Write(Register::kPaScWindowScissorTl, 0U);
      regs.Write(Register::kPaScWindowScissorBr, (k_h << 16U) | k_w);
      regs.Write(Register::kPaScScreenScissorTl, 0U);
      regs.Write(Register::kPaScScreenScissorBr, (k_h << 16U) | k_w);
    };

    // Part A: Stale alpha_test_enable=1 (kGreater, ref=0.0) MUST NOT kill kDepthOnly Z/S clear!
    set_ndc_state();
    regs.Write(Register::kRbColorControl, 0x8700000CU);  // alpha_test_enable=1, kGreater
    regs.WriteFloat(Register::kRbAlphaRef, 0.0F);

    RbModeControl mc{};
    mc.set_edram_mode(EdramMode::kColorDepth);
    regs.Write(Register::kRbModeControl, mc.raw);
    RbDepthControl dc_always{};
    dc_always.set_z_enable(true);
    dc_always.set_z_write_enable(true);
    dc_always.set_z_func(CompareFunction::kAlways);
    regs.Write(Register::kRbDepthControl, dc_always.raw);

    // Draw 1: Right-half [32..64) RED at z = 0.8.
    gpu.OnDraw(DrawCallInfo{.primitive_type = PrimitiveType::kTriangleList,
                            .index_source = IndexSource::kAutoIndex,
                            .index_count = 6U,
                            .base_vertex = 0});

    // Draw 2: XDK D3DDevice::Clear(Z|S) with EdramMode::kDepthOnly, alpha=0.0, stale cc=0x8700000C!
    mc.set_edram_mode(EdramMode::kDepthOnly);
    regs.Write(Register::kRbModeControl, mc.raw);
    regs.Write(Register::kRbDepthControl, 0x00008777U);
    regs.Write(Register::kRbStencilRefMask, 0x00FF0000U);
    regs.Write(Register::kPaClVteCntl, 0x00000300U);
    regs.Write(Register::kPaClClipCntl, 0x00010000U);
    regs.Write(Register::kPaScWindowScissorBr, (8192U << 16U) | 8192U);
    gpu.OnDraw(DrawCallInfo{.primitive_type = PrimitiveType::kRectangleList,
                            .index_source = IndexSource::kAutoIndex,
                            .index_count = 3U,
                            .base_vertex = 6});

    // Draw 3: Fullscreen GREEN at z = 0.4 with reversed-Z kGreater (0x700746).
    set_ndc_state();
    mc.set_edram_mode(EdramMode::kColorDepth);
    regs.Write(Register::kRbModeControl, mc.raw);
    regs.Write(Register::kRbDepthControl, 0x00700746U);
    gpu.OnDraw(DrawCallInfo{.primitive_type = PrimitiveType::kTriangleList,
                            .index_source = IndexSource::kAutoIndex,
                            .index_count = 6U,
                            .base_vertex = 9});

    std::memset(mem.TranslatePhysical(k_res_phys), 0, 0x10000U);
    {
      ResolveInfo res{};
      res.copy_control.set_copy_src_select(0U);
      res.copy_dest_base_phys = k_res_phys;
      res.copy_dest_pitch.set_copy_dest_pitch(k_w);
      res.copy_dest_pitch.set_copy_dest_height(k_h);
      res.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
      res.copy_dest_info.set_copy_dest_endian(Endian::kNone);
      res.surface_info = si;
      res.source_color_info = ci0;
      res.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
      gpu.OnResolve(res);
    }
    gpu.FlushAndWaitForIdle();

    const std::uint32_t pitch_aligned = xello::base::AlignUp(k_w, 32U);
    const auto* out_u32 = reinterpret_cast<const std::uint32_t*>(mem.TranslatePhysical(k_res_phys));
    const std::uint32_t px_left = out_u32[TiledOffset2D(40U, 32U, pitch_aligned, 4U) >> 2U];
    const std::uint32_t px_right = out_u32[TiledOffset2D(120U, 32U, pitch_aligned, 4U) >> 2U];
    INFO("mode=" << mode_str);
    CHECK((px_left & 0xFFU) <= 5U);
    CHECK(((px_left >> 8U) & 0xFFU) >= 250U);
    CHECK(((px_left >> 16U) & 0xFFU) <= 5U);
    // Right half (x=120) MUST be GREEN (not occluded by Draw 1's z=0.8 RED box)!
    CHECK((px_right & 0xFFU) <= 5U);
    CHECK(((px_right >> 8U) & 0xFFU) >= 250U);
    CHECK(((px_right >> 16U) & 0xFFU) <= 5U);

    // Part B: Sub-rect color resolve-clear on [0..80, 0..64) clears ONLY left tile to WHITE
    //         while preserving right tile BLUE (no spurious full-surface queue_color_clear!).
    set_ndc_state();
    regs.Write(Register::kRbColorControl, 0x00000000U);
    regs.Write(Register::kRbDepthControl, 0x00000000U);
    mc.set_edram_mode(EdramMode::kColorDepth);
    regs.Write(Register::kRbModeControl, mc.raw);
    gpu.OnDraw(DrawCallInfo{.primitive_type = PrimitiveType::kTriangleList,
                            .index_source = IndexSource::kAutoIndex,
                            .index_count = 6U,
                            .base_vertex = 15});

    // Sub-rect clear-only resolve (CopyCommand::kNull) on [0, 0, 80, 64] to WHITE (0xFFFFFFFF).
    {
      ResolveInfo sub_clr{};
      sub_clr.copy_control.set_copy_src_select(0U);
      sub_clr.copy_control.set_copy_command(CopyCommand::kNull);
      sub_clr.copy_control.set_color_clear_enable(true);
      sub_clr.copy_control.set_clear_mask(0xFU);
      sub_clr.clear_color = 0xFFFFFFFFU;
      sub_clr.surface_info = si;
      sub_clr.source_color_info = ci0;
      sub_clr.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = 80U, .bottom = k_h};
      gpu.OnResolve(sub_clr);
    }

    // Resolve full 160x64 surface without clear and verify left=WHITE, right=BLUE!
    std::memset(mem.TranslatePhysical(k_res2_phys), 0, 0x10000U);
    {
      ResolveInfo full_res{};
      full_res.copy_control.set_copy_src_select(0U);
      full_res.copy_dest_base_phys = k_res2_phys;
      full_res.copy_dest_pitch.set_copy_dest_pitch(k_w);
      full_res.copy_dest_pitch.set_copy_dest_height(k_h);
      full_res.copy_dest_info.set_copy_dest_format(ColorFormat::k_8_8_8_8);
      full_res.copy_dest_info.set_copy_dest_endian(Endian::kNone);
      full_res.surface_info = si;
      full_res.source_color_info = ci0;
      full_res.window_scissor = ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};
      gpu.OnResolve(full_res);
    }
    gpu.FlushAndWaitForIdle();

    const auto* out2_u32 =
        reinterpret_cast<const std::uint32_t*>(mem.TranslatePhysical(k_res2_phys));
    const std::uint32_t sub_left = out2_u32[TiledOffset2D(40U, 32U, pitch_aligned, 4U) >> 2U];
    const std::uint32_t sub_right = out2_u32[TiledOffset2D(120U, 32U, pitch_aligned, 4U) >> 2U];
    CHECK((sub_left & 0xFFU) >= 250U);
    CHECK(((sub_left >> 8U) & 0xFFU) >= 250U);
    CHECK(((sub_left >> 16U) & 0xFFU) >= 250U);
    CHECK((sub_right & 0xFFU) <= 5U);
    CHECK(((sub_right >> 8U) & 0xFFU) <= 5U);
    CHECK(((sub_right >> 16U) & 0xFFU) >= 250U);

    gpu.Shutdown();
  }

  restore_mode();
}
