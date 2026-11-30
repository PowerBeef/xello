#!/usr/bin/env bash
# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Out-of-tree, idempotent builder for minimal LGPL-2.1 XMA1/XMA2/WMAPro
# FFmpeg shared libraries (libavcodec.dylib + libavutil.dylib) from the pinned
# third_party/ffmpeg-xma submodule.
#
# Architectural invariants (ADR-1, ADR-2, ADR-4):
#   - 100% offline, out-of-tree into build/ffmpeg-xma/<preset>/ (zero writes
#     inside third_party/ffmpeg-xma/).
#   - Strictly LGPL-2.1 (CONFIG_GPL=0, CONFIG_NONFREE=0), Apple Clang 21,
#     arm64, macOS 27.0+, zero Homebrew/external dylib dependencies.
#   - Strictly SHARED (.dylib) with @rpath/libavcodec.dylib and
#     @rpath/libavutil.dylib install names (NEVER statically merged into
#     libxmetal_core.a).
#
# Usage:
#   ./scripts/build_ffmpeg_xma.sh <preset|Debug|Profile|Release> [output_lib_dir]

set -euo pipefail

export PATH="/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin:${PATH:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
FFMPEG_SRC="${REPO_ROOT}/third_party/ffmpeg-xma"

if [[ ! -f "${FFMPEG_SRC}/configure" || ! -f "${FFMPEG_SRC}/COPYING.LGPLv2.1" ]]; then
  echo "[build_ffmpeg_xma] Error: third_party/ffmpeg-xma submodule not initialized." >&2
  exit 1
fi

RAW_PRESET="${1:-macos-arm64-debug}"
PRESET_LOWER="$(printf '%s' "${RAW_PRESET}" | tr '[:upper:]' '[:lower:]')"

case "${PRESET_LOWER}" in
  debug|macos-arm64-debug)
    PRESET="macos-arm64-debug"
    OPT_CFLAGS="-O1 -g -DXMETAL_DEBUG=1"
    ;;
  profile|relwithdebinfo|macos-arm64-profile)
    PRESET="macos-arm64-profile"
    OPT_CFLAGS="-O2 -g -fno-omit-frame-pointer -DXMETAL_PROFILE=1"
    ;;
  release|macos-arm64-release)
    PRESET="macos-arm64-release"
    OPT_CFLAGS="-O3 -g -DNDEBUG"
    ;;
  *)
    echo "[build_ffmpeg_xma] Unsupported preset '${RAW_PRESET}' (expected debug|profile|release or macos-arm64-*)." >&2
    exit 1
    ;;
esac

OUTPUT_LIB_DIR="${2:-${REPO_ROOT}/build/${PRESET}/lib}"
BUILD_DIR="${REPO_ROOT}/build/ffmpeg-xma/${PRESET}"
STAGED_INCLUDE_DIR="${BUILD_DIR}/include"
OUT_DYLIB_DIR="${BUILD_DIR}/out"
STAMP_FILE="${BUILD_DIR}/.build_stamp"

TOOLCHAIN_BIN="/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin"
CC="${TOOLCHAIN_BIN}/clang"
AR="${TOOLCHAIN_BIN}/ar"
RANLIB="${TOOLCHAIN_BIN}/ranlib"
NM="${TOOLCHAIN_BIN}/nm"
STRIP="${TOOLCHAIN_BIN}/strip"

if [[ ! -x "${CC}" ]]; then
  echo "[build_ffmpeg_xma] Error: Apple Clang 21 not found at ${CC}." >&2
  exit 1
fi

SDKROOT="$(/usr/bin/xcrun --sdk macosx --show-sdk-path)"
if [[ ! -d "${SDKROOT}" ]]; then
  echo "[build_ffmpeg_xma] Error: macOS SDK not found." >&2
  exit 1
fi

export CLANG_MODULE_CACHE_PATH="${CLANG_MODULE_CACHE_PATH:-/tmp/clang-module-cache}"
mkdir -p "${CLANG_MODULE_CACHE_PATH}" "${BUILD_DIR}" "${STAGED_INCLUDE_DIR}" "${OUT_DYLIB_DIR}" "${OUTPUT_LIB_DIR}"

# Compute deterministic stamp from submodule HEAD + script contents + preset + SDK path.
FFMPEG_HEAD="$(git -C "${FFMPEG_SRC}" rev-parse HEAD 2>/dev/null || echo unknown)"
SCRIPT_HASH="$(/usr/bin/shasum -a 256 "${BASH_SOURCE[0]}" | awk '{print $1}')"
EXPECTED_STAMP="v1|${PRESET}|${FFMPEG_HEAD}|${SCRIPT_HASH}|${SDKROOT}"

sync_outputs_to_lib_dir() {
  local name src dst
  for name in libavutil.dylib libavcodec.dylib; do
    src="${OUT_DYLIB_DIR}/${name}"
    dst="${OUTPUT_LIB_DIR}/${name}"
    if [[ ! -f "${dst}" ]] || ! cmp -s "${src}" "${dst}"; then
      cp -f "${src}" "${dst}"
    fi
  done
}

# Fast idempotent no-op path.
if [[ -f "${STAMP_FILE}" \
   && -f "${OUT_DYLIB_DIR}/libavutil.dylib" \
   && -f "${OUT_DYLIB_DIR}/libavcodec.dylib" \
   && -f "${STAGED_INCLUDE_DIR}/libavcodec/avcodec.h" \
   && -f "${STAGED_INCLUDE_DIR}/libavutil/avconfig.h" ]]; then
  CURRENT_STAMP="$(cat "${STAMP_FILE}")"
  if [[ "${CURRENT_STAMP}" == "${EXPECTED_STAMP}" ]]; then
    sync_outputs_to_lib_dir
    exit 0
  fi
fi

# Maintain a relative symlink `src -> ../../../third_party/ffmpeg-xma` inside
# build/ffmpeg-xma/<preset>/ so FFmpeg configure selects `source_path=src`
# without whitespace in SRC_PATH (safe even when REPO_ROOT contains spaces)
# and never writes anything into third_party/ffmpeg-xma/.
ln -sfn "../../../third_party/ffmpeg-xma" "${BUILD_DIR}/src"

echo "[build_ffmpeg_xma] Configuring minimal LGPL-2.1 XMA1/XMA2/WMAPro FFmpeg (${PRESET})..."
(
  cd "${BUILD_DIR}"
  SDKROOT="${SDKROOT}" TMPDIR="/tmp" ./src/configure \
    --prefix=/xmetal-ffmpeg \
    --arch=arm64 \
    --target-os=darwin \
    --cc="${CC}" \
    --host-cc="${CC}" \
    --host-cflags="-isysroot ${SDKROOT}" \
    --host-ldflags="-isysroot ${SDKROOT}" \
    --ar="${AR}" \
    --ranlib="${RANLIB}" \
    --nm="${NM}" \
    --strip="${STRIP}" \
    --sysroot="${SDKROOT}" \
    --extra-cflags="-arch arm64 -mmacosx-version-min=27.0 ${OPT_CFLAGS}" \
    --extra-ldflags="-arch arm64 -mmacosx-version-min=27.0 -Wl,-headerpad_max_install_names" \
    --install-name-dir=@rpath \
    --enable-shared \
    --disable-static \
    --disable-stripping \
    --disable-everything \
    --enable-decoder=xma1,xma2,wmapro \
    --enable-neon \
    --disable-programs \
    --disable-doc \
    --disable-avdevice \
    --disable-avformat \
    --disable-avfilter \
    --disable-swscale \
    --disable-swresample \
    --disable-network \
    --disable-autodetect
)

# Enforce LGPL-2.1 purity (never GPL or nonfree).
if ! grep -q '^#define CONFIG_GPL 0$' "${BUILD_DIR}/config.h" || \
   ! grep -q '^#define CONFIG_NONFREE 0$' "${BUILD_DIR}/config.h"; then
  echo "[build_ffmpeg_xma] Error: FFmpeg config is not pure LGPL-2.1 (CONFIG_GPL or CONFIG_NONFREE non-zero)." >&2
  exit 1
fi

NCPU="$(/usr/sbin/sysctl -n hw.logicalcpu 2>/dev/null || echo 8)"
echo "[build_ffmpeg_xma] Building libavutil + libavcodec (${PRESET}, -j${NCPU})..."
(
  cd "${BUILD_DIR}"
  /usr/bin/make -j"${NCPU}"
  rm -rf include pkgconfig
  mkdir -p include pkgconfig
  /usr/bin/make DESTDIR="" INCDIR="include" PKGCONFIGDIR="pkgconfig" install-headers
)

# Dereference versioned shared libraries into stable unversioned @rpath dylibs.
AVUTIL_BUILT="${BUILD_DIR}/libavutil/libavutil.dylib"
AVCODEC_BUILT="${BUILD_DIR}/libavcodec/libavcodec.dylib"

if [[ ! -f "${AVUTIL_BUILT}" || ! -f "${AVCODEC_BUILT}" ]]; then
  echo "[build_ffmpeg_xma] Error: Expected built dylibs missing under ${BUILD_DIR}." >&2
  exit 1
fi

AVUTIL_OUT="${OUT_DYLIB_DIR}/libavutil.dylib"
AVCODEC_OUT="${OUT_DYLIB_DIR}/libavcodec.dylib"

cp -L -f "${AVUTIL_BUILT}" "${AVUTIL_OUT}"
cp -L -f "${AVCODEC_BUILT}" "${AVCODEC_OUT}"
chmod 0755 "${AVUTIL_OUT}" "${AVCODEC_OUT}"

# Normalize install names to @rpath/libavutil.dylib and @rpath/libavcodec.dylib.
/usr/bin/install_name_tool -id "@rpath/libavutil.dylib" "${AVUTIL_OUT}"

OLD_AVUTIL_DEP="$(/usr/bin/otool -L "${AVCODEC_OUT}" | awk '/libavutil/{print $1; exit}')"
if [[ -z "${OLD_AVUTIL_DEP}" ]]; then
  echo "[build_ffmpeg_xma] Error: Could not detect libavutil dependency in ${AVCODEC_OUT}." >&2
  exit 1
fi

/usr/bin/install_name_tool \
  -id "@rpath/libavcodec.dylib" \
  -change "${OLD_AVUTIL_DEP}" "@rpath/libavutil.dylib" \
  "${AVCODEC_OUT}"

# Refresh valid ad-hoc arm64 Mach-O signatures for local CLI/CTest loading
# (Xcode CodeSignOnCopy replaces these with Apple Development / Developer ID).
/usr/bin/codesign --force --sign - "${AVUTIL_OUT}" >/dev/null 2>&1
/usr/bin/codesign --force --sign - "${AVCODEC_OUT}" >/dev/null 2>&1

# Verify install names and external dependencies (only libSystem + @rpath/libavutil.dylib).
AVUTIL_ID="$(/usr/bin/otool -D "${AVUTIL_OUT}" | tail -n 1 | tr -d '[:space:]')"
AVCODEC_ID="$(/usr/bin/otool -D "${AVCODEC_OUT}" | tail -n 1 | tr -d '[:space:]')"
if [[ "${AVUTIL_ID}" != "@rpath/libavutil.dylib" || "${AVCODEC_ID}" != "@rpath/libavcodec.dylib" ]]; then
  echo "[build_ffmpeg_xma] Error: Unexpected install names: avutil='${AVUTIL_ID}', avcodec='${AVCODEC_ID}'." >&2
  exit 1
fi

BAD_DEPS="$(/usr/bin/otool -L "${AVUTIL_OUT}" "${AVCODEC_OUT}" | awk '
  /^[[:space:]]+/ {
    dep = $1
    if (dep != "@rpath/libavutil.dylib" &&
        dep != "@rpath/libavcodec.dylib" &&
        dep !~ /^\/usr\/lib\/libSystem\.B\.dylib$/ &&
        dep !~ /^\/System\/Library\/Frameworks\//) {
      print dep
    }
  }
')"
if [[ -n "${BAD_DEPS}" ]]; then
  echo "[build_ffmpeg_xma] Error: Unexpected non-system dependencies in ffmpeg-xma dylibs:" >&2
  echo "${BAD_DEPS}" >&2
  exit 1
fi

printf '%s\n' "${EXPECTED_STAMP}" > "${STAMP_FILE}"
sync_outputs_to_lib_dir
echo "[build_ffmpeg_xma] Ready: ${OUTPUT_LIB_DIR}/libavutil.dylib + libavcodec.dylib (${PRESET})"
