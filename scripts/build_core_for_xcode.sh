#!/usr/bin/env bash
# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Xcode Pre-Build bridge for the X-Metal C++23 CMake/Ninja core.
# Normalizes Xcode ${CONFIGURATION} (Debug|Profile|Release) -> lowercase preset,
# builds all 15 static libraries + permissive static third_party deps, merges
# them via libtool -static into build/macos-arm64-<cfg>/lib/libxmetal_core.a,
# and stages embedded LGPL-2.1 .dylibs (libmspack Phase 1+, ffmpeg-xma Phase 6+)
# into build/xcode_staged/ for Xcode's native Embed Frameworks (CodeSignOnCopy)
# phase. LGPL .dylibs are NEVER merged into libxmetal_core.a.
#
# Fast no-op path: exits in milliseconds when Ninja reports no work to do,
# libxmetal_core.a is up to date, and staged LGPL .dylibs match the active config.

set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

RAW_CONFIG="${1:-${CONFIGURATION:-Debug}}"
CFG_LOWER="$(printf '%s' "${RAW_CONFIG}" | tr '[:upper:]' '[:lower:]')"

case "${CFG_LOWER}" in
  debug|profile|release)
    ;;
  *)
    echo "[build_core_for_xcode] Unsupported configuration '${RAW_CONFIG}' (expected Debug, Profile, or Release)." >&2
    exit 1
    ;;
esac

PRESET="macos-arm64-${CFG_LOWER}"
BUILD_DIR="${REPO_ROOT}/build/${PRESET}"
LIB_DIR="${BUILD_DIR}/lib"
OUT_LIB="${LIB_DIR}/libxmetal_core.a"
STAGE_DIR="${REPO_ROOT}/build/xcode_staged"

export CLANG_MODULE_CACHE_PATH="${CLANG_MODULE_CACHE_PATH:-/tmp/clang-module-cache}"
mkdir -p "${CLANG_MODULE_CACHE_PATH}" "${LIB_DIR}" "${STAGE_DIR}"

collect_input_archives() {
  find "${LIB_DIR}" -maxdepth 1 -type f -name '*.a' \
    ! -name 'libxmetal_core.a' \
    ! -name '*Catch2*' \
    ! -name '*catch2*' \
    ! -name '*mspack*' \
    ! -name '*avcodec*' \
    ! -name '*avutil*' \
    ! -name '*ffmpeg*' \
    | LC_ALL=C sort
}

archives_need_merge() {
  if [[ ! -f "${OUT_LIB}" ]]; then
    return 0
  fi
  local archive
  for archive in "$@"; do
    if [[ "${archive}" -nt "${OUT_LIB}" ]]; then
      return 0
    fi
  done
  return 1
}

stage_lgpl_dylibs() {
  local name dylib install_name staged
  for name in libmspack.dylib libavutil.dylib libavcodec.dylib; do
    dylib="${LIB_DIR}/${name}"
    if [[ ! -f "${dylib}" ]]; then
      echo "[build_core_for_xcode] Error: Expected LGPL-2.1 dynamic library '${dylib}' not found." >&2
      exit 1
    fi

    install_name="$(/usr/bin/otool -D "${dylib}" | tail -n 1 | tr -d '[:space:]')"
    if [[ "${install_name}" != "@rpath/${name}" ]]; then
      echo "[build_core_for_xcode] Error: Expected install name '@rpath/${name}' for '${dylib}', got '${install_name}'." >&2
      exit 1
    fi

    staged="${STAGE_DIR}/${name}"
    if [[ ! -f "${staged}" ]] || ! cmp -s "${dylib}" "${staged}"; then
      echo "[build_core_for_xcode] Staging ${dylib} -> ${staged} (${install_name})"
      cp -f "${dylib}" "${staged}"
    fi
  done
}

# Fast no-op path when CMake is already configured and Ninja has zero pending work.
if [[ -f "${BUILD_DIR}/build.ninja" \
   && -f "${OUT_LIB}" \
   && -f "${LIB_DIR}/libmspack.dylib" \
   && -f "${LIB_DIR}/libavutil.dylib" \
   && -f "${LIB_DIR}/libavcodec.dylib" ]]; then
  if command -v ninja >/dev/null 2>&1; then
    NINJA_DRY="$(ninja -C "${BUILD_DIR}" -n xmetal-bridge mspack ffmpeg_xma_build 2>/dev/null || true)"
    if [[ "${NINJA_DRY}" == *"ninja: no work to do."* ]]; then
      INPUT_ARCHIVES=()
      while IFS= read -r a; do
        [[ -n "${a}" ]] && INPUT_ARCHIVES+=("${a}")
      done < <(collect_input_archives)

      if [[ ${#INPUT_ARCHIVES[@]} -gt 0 ]] && ! archives_need_merge "${INPUT_ARCHIVES[@]}"; then
        stage_lgpl_dylibs
        exit 0
      fi
    fi
  fi
fi

if [[ ! -f "${BUILD_DIR}/build.ninja" ]]; then
  echo "[build_core_for_xcode] Configuring CMake preset '${PRESET}'..."
  cmake --preset "${PRESET}"
fi

echo "[build_core_for_xcode] Building xmetal-bridge, mspack, and ffmpeg_xma_build (${PRESET})..."
cmake --build --preset "${PRESET}" --target xmetal-bridge mspack ffmpeg_xma_build

INPUT_ARCHIVES=()
while IFS= read -r a; do
  [[ -n "${a}" ]] && INPUT_ARCHIVES+=("${a}")
done < <(collect_input_archives)

if [[ ${#INPUT_ARCHIVES[@]} -eq 0 ]]; then
  echo "[build_core_for_xcode] Error: No static archives found under '${BUILD_DIR}'." >&2
  exit 1
fi

if archives_need_merge "${INPUT_ARCHIVES[@]}"; then
  TMP_DIR="$(mktemp -d "${LIB_DIR}/.merge_objs.XXXXXX")"
  TMP_OUT="${OUT_LIB}.tmp.$$"
  trap 'rm -rf "${TMP_DIR}" "${TMP_OUT}"' EXIT

  echo "[build_core_for_xcode] Merging ${#INPUT_ARCHIVES[@]} static archives -> ${OUT_LIB}"
  MERGED_OBJS=()
  for archive in "${INPUT_ARCHIVES[@]}"; do
    stem="$(basename "${archive}" .a)"
    sub="${TMP_DIR}/${stem}"
    mkdir -p "${sub}"
    (cd "${sub}" && /usr/bin/ar -x "${archive}")
    idx=0
    for obj in "${sub}"/*.o; do
      [[ -e "${obj}" ]] || continue
      base_obj="$(basename "${obj}")"
      unique_obj="${TMP_DIR}/${stem}__${idx}__${base_obj}"
      mv "${obj}" "${unique_obj}"
      MERGED_OBJS+=("${unique_obj}")
      idx=$((idx + 1))
    done
  done

  if [[ ${#MERGED_OBJS[@]} -eq 0 ]]; then
    echo "[build_core_for_xcode] Error: Extracted zero object files from static archives." >&2
    exit 1
  fi

  /usr/bin/libtool -static -no_warning_for_no_symbols -o "${TMP_OUT}" "${MERGED_OBJS[@]}"
  mv "${TMP_OUT}" "${OUT_LIB}"
  rm -rf "${TMP_DIR}"
  trap - EXIT
fi

stage_lgpl_dylibs
