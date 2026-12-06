#!/usr/bin/env bash
# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Generates or verifies Xcode .xcfilelist input/output dependency manifests for
# the XelloApp pre-build CMake/Ninja bridge script. Strictly excludes games/,
# SystemUpdate/, .local-baselines/, and build artifacts.
#
# Usage:
#   ./scripts/gen_xcfilelists.sh [--check] [--quiet]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

CHECK_ONLY=0
QUIET=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check)
      CHECK_ONLY=1
      shift
      ;;
    --quiet)
      QUIET=1
      shift
      ;;
    -h|--help)
      echo "Usage: ./scripts/gen_xcfilelists.sh [--check] [--quiet]"
      exit 0
      ;;
    *)
      echo "[gen_xcfilelists] Error: Unknown option '$1'." >&2
      exit 2
      ;;
  esac
done

mkdir -p "${REPO_ROOT}/build"

INPUTS_FILE="${REPO_ROOT}/build/xello_core_inputs.xcfilelist"
OUTPUTS_FILE="${REPO_ROOT}/build/xello_core_outputs.xcfilelist"

TMP_INPUTS="$(mktemp /tmp/xello_core_inputs.XXXXXX)"
TMP_OUTPUTS="$(mktemp /tmp/xello_core_outputs.XXXXXX)"
trap 'rm -f "${TMP_INPUTS}" "${TMP_OUTPUTS}"' EXIT

{
  for f in \
    CMakeLists.txt \
    CMakePresets.json \
    scripts/build_core_for_xcode.sh \
    scripts/build_ffmpeg_xma.sh \
    scripts/gen_xcfilelists.sh \
    third_party/ffmpeg-xma/configure \
    .git/modules/third_party/ffmpeg-xma/HEAD \
    third_party/spdlog/CMakeLists.txt \
    third_party/tomlplusplus/CMakeLists.txt; do
    if [[ -f "${REPO_ROOT}/${f}" ]]; then
      printf '$(SRCROOT)/%s\n' "${f}"
    fi
  done

  for dir in \
    cmake \
    include \
    shaders \
    src \
    third_party/ffmpeg-xma/libavcodec \
    third_party/ffmpeg-xma/libavutil \
    third_party/spdlog/cmake \
    third_party/spdlog/include \
    third_party/spdlog/src \
    third_party/tlsf \
    third_party/tomlplusplus/cmake \
    third_party/tomlplusplus/include \
    third_party/xbyak_aarch64/src \
    third_party/xbyak_aarch64/xbyak_aarch64 \
    third_party/zarchive/include \
    third_party/zarchive/src \
    third_party/zstd/build/cmake \
    third_party/zstd/lib \
    third_party/libmspack/libmspack/mspack; do
    if [[ -d "${REPO_ROOT}/${dir}" ]]; then
      find "${dir}" -type f \
        \( -name '*.cmake' -o -name 'CMakeLists.txt' -o -name '*.h' -o -name '*.hpp' \
           -o -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.mm' \
           -o -name '*.metal' -o -name '*.S' -o -name 'module.modulemap' \) \
        ! -path 'games/*' \
        ! -path 'SystemUpdate/*' \
        ! -path '.local-baselines/*' \
        ! -path 'build/*' \
        ! -path '.build/*' \
        | LC_ALL=C sort \
        | while IFS= read -r rel; do
            printf '$(SRCROOT)/%s\n' "${rel}"
          done
    fi
  done
} | LC_ALL=C sort -u > "${TMP_INPUTS}"

cat > "${TMP_OUTPUTS}" <<'EOF'
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libxello_core.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libspdlog.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libtlsf.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libxbyak_aarch64.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libzarchive.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libzstd.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libxello-apu.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libxello-base.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libxello-bridge.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libxello-cpu-a64.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libxello-cpu-aot.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libxello-cpu-hir.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libxello-cpu-ppc.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libxello-gpu-common.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libxello-gpu-metal4.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libxello-gpu-ucode.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libxello-hid.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libxello-kernel.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libxello-memory.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libxello-net.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libxello-runtime.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libxello-vfs.a
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libmspack.dylib
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libavutil.dylib
$(SRCROOT)/build/$(XELLO_CMAKE_PRESET)/lib/libavcodec.dylib
$(SRCROOT)/build/xcode_staged/$(CONFIGURATION)/libmspack.dylib
$(SRCROOT)/build/xcode_staged/$(CONFIGURATION)/libavutil.dylib
$(SRCROOT)/build/xcode_staged/$(CONFIGURATION)/libavcodec.dylib
EOF

if [[ ${CHECK_ONLY} -eq 1 ]]; then
  STALE=0
  if [[ ! -f "${INPUTS_FILE}" ]] || ! cmp -s "${TMP_INPUTS}" "${INPUTS_FILE}"; then
    echo "[gen_xcfilelists] STALE: ${INPUTS_FILE} differs from live source tree (run ./scripts/gen_xcfilelists.sh)." >&2
    STALE=1
  fi
  if [[ ! -f "${OUTPUTS_FILE}" ]] || ! cmp -s "${TMP_OUTPUTS}" "${OUTPUTS_FILE}"; then
    echo "[gen_xcfilelists] STALE: ${OUTPUTS_FILE} differs from expected config-scoped outputs (run ./scripts/gen_xcfilelists.sh)." >&2
    STALE=1
  fi
  exit "${STALE}"
fi

if [[ ! -f "${INPUTS_FILE}" ]] || ! cmp -s "${TMP_INPUTS}" "${INPUTS_FILE}"; then
  cp -f "${TMP_INPUTS}" "${INPUTS_FILE}"
fi

if [[ ! -f "${OUTPUTS_FILE}" ]] || ! cmp -s "${TMP_OUTPUTS}" "${OUTPUTS_FILE}"; then
  cp -f "${TMP_OUTPUTS}" "${OUTPUTS_FILE}"
fi

if [[ ${QUIET} -eq 0 ]]; then
  echo "[gen_xcfilelists] Inputs:  ${INPUTS_FILE} ($(wc -l < "${INPUTS_FILE}" | tr -d ' ') files)"
  echo "[gen_xcfilelists] Outputs: ${OUTPUTS_FILE}"
fi
