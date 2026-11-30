#!/usr/bin/env bash
# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Generates Xcode .xcfilelist input/output dependency manifests for the
# XMetalApp pre-build CMake/Ninja bridge script. Strictly excludes games/,
# SystemUpdate/, .local-baselines/, and build artifacts.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p "${REPO_ROOT}/build"

INPUTS_FILE="${REPO_ROOT}/build/xmetal_core_inputs.xcfilelist"
OUTPUTS_FILE="${REPO_ROOT}/build/xmetal_core_outputs.xcfilelist"

TMP_INPUTS="$(mktemp "${REPO_ROOT}/build/.xmetal_core_inputs.XXXXXX")"
TMP_OUTPUTS="$(mktemp "${REPO_ROOT}/build/.xmetal_core_outputs.XXXXXX")"
trap 'rm -f "${TMP_INPUTS}" "${TMP_OUTPUTS}"' EXIT

{
  for f in CMakeLists.txt CMakePresets.json scripts/build_core_for_xcode.sh scripts/build_ffmpeg_xma.sh; do
    if [[ -f "${REPO_ROOT}/${f}" ]]; then
      printf '$(SRCROOT)/%s\n' "${f}"
    fi
  done

  for dir in cmake include src; do
    if [[ -d "${REPO_ROOT}/${dir}" ]]; then
      find "${dir}" -type f \
        \( -name '*.cmake' -o -name 'CMakeLists.txt' -o -name '*.h' -o -name '*.hpp' \
           -o -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.mm' \
           -o -name 'module.modulemap' \) \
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
$(SRCROOT)/build/$(XMETAL_CMAKE_PRESET)/lib/libxmetal_core.a
$(SRCROOT)/build/$(XMETAL_CMAKE_PRESET)/lib/libmspack.dylib
$(SRCROOT)/build/$(XMETAL_CMAKE_PRESET)/lib/libavutil.dylib
$(SRCROOT)/build/$(XMETAL_CMAKE_PRESET)/lib/libavcodec.dylib
$(SRCROOT)/build/xcode_staged/libmspack.dylib
$(SRCROOT)/build/xcode_staged/libavutil.dylib
$(SRCROOT)/build/xcode_staged/libavcodec.dylib
EOF

if [[ ! -f "${INPUTS_FILE}" ]] || ! cmp -s "${TMP_INPUTS}" "${INPUTS_FILE}"; then
  mv "${TMP_INPUTS}" "${INPUTS_FILE}"
fi

if [[ ! -f "${OUTPUTS_FILE}" ]] || ! cmp -s "${TMP_OUTPUTS}" "${OUTPUTS_FILE}"; then
  mv "${TMP_OUTPUTS}" "${OUTPUTS_FILE}"
fi

echo "[gen_xcfilelists] Inputs:  ${INPUTS_FILE} ($(wc -l < "${INPUTS_FILE}" | tr -d ' ') files)"
echo "[gen_xcfilelists] Outputs: ${OUTPUTS_FILE}"
