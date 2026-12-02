#!/usr/bin/env bash
# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Fast (~15s via shared ccache), 100% sandbox-safe differential subsystem
# bisect helper for Xello.
#
# Exports a clean baseline snapshot (<ref>, default HEAD) into /tmp via
# `git archive` (zero writes to `.git/` or the active working tree), symlinks
# read-only `third_party/` (and `games/` if present), overlays working-tree
# edits ONLY for the requested subsystem(s), builds `xello-cli` / `xello-tests`
# against the shared `build/.ccache`, and optionally runs a probe command.
#
# Usage:
#   ./scripts/bisect_subsystem.sh --subsystems cpu/a64,gpu/ucode [--base HEAD] [--run "{CLI} --headless --verify-golden"]
#   ./scripts/bisect_subsystem.sh --dry-run --subsystems cpu

set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BASE_REF="HEAD"
SUBSYSTEMS_CSV=""
BUILD_TYPE="Debug"
TARGETS=("xello-cli")
RUN_CMD=""
KEEP_WORKDIR=0
DRY_RUN=0
WORKDIR=""

usage() {
  cat <<'EOF'
Xello Sandbox-Safe Differential Subsystem Bisect Helper

Isolates multi-subsystem regressions in ~15s (via shared ccache) without
modifying the working tree or touching `.git/worktrees`.

Usage:
  ./scripts/bisect_subsystem.sh --subsystems <list> [OPTIONS]

Required:
  -s, --subsystems <csv>   Comma-separated subsystem paths to overlay from the
                           current working tree onto <base-ref> (use "none" for
                           pure baseline). Examples:
                             cpu, cpu/a64, cpu/ppc, cpu/hir, cpu/aot,
                             gpu, gpu/common, gpu/ucode, gpu/metal4, shaders,
                             kernel, vfs, apu, hid, net, runtime, bridge, memory, base

Options:
  -b, --base <git-ref>     Baseline git commit/ref to export (default: HEAD).
  -c, --config <type>      CMake build type: Debug, RelWithDebInfo, Release (default: Debug).
  -t, --targets <csv>      Comma-separated CMake targets (default: xello-cli).
  -r, --run <command>      Shell command to run inside the temporary tree after building.
                           Placeholders `{CLI}`, `{TESTS}`, and `{BUILD}` expand to the
                           built `xello-cli`, `xello-tests`, and build dir paths.
  -w, --workdir <dir>      Explicit `/tmp/...` directory (default: `/tmp/xello_bisect_<pid>`).
  -k, --keep               Keep temporary directory on exit for follow-up inspection.
      --dry-run            Print planned export, overlay paths, and build commands, then exit.
  -h, --help               Show this help message and exit.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -s|--subsystems)
      SUBSYSTEMS_CSV="${2:-}"
      shift 2
      ;;
    -b|--base)
      BASE_REF="${2:-}"
      shift 2
      ;;
    -c|--config)
      BUILD_TYPE="${2:-}"
      shift 2
      ;;
    -t|--targets)
      IFS=',' read -r -a TARGETS <<< "${2:-}"
      shift 2
      ;;
    -r|--run)
      RUN_CMD="${2:-}"
      shift 2
      ;;
    -w|--workdir)
      WORKDIR="${2:-}"
      shift 2
      ;;
    -k|--keep)
      KEEP_WORKDIR=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[bisect] Error: Unknown option '$1'." >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${SUBSYSTEMS_CSV}" ]]; then
  echo "[bisect] Error: --subsystems <csv> is required (pass 'none' for pure baseline)." >&2
  usage >&2
  exit 2
fi

if [[ -z "${WORKDIR}" ]]; then
  WORKDIR="/tmp/xello_bisect_$$"
fi

case "${WORKDIR}" in
  /tmp/*|/private/tmp/*) ;;
  *)
    echo "[bisect] Error: --workdir must reside under /tmp for workspace safety (got '${WORKDIR}')." >&2
    exit 2
    ;;
esac

IFS=',' read -r -a RAW_SUBSYSTEMS <<< "${SUBSYSTEMS_CSV}"
OVERLAY_REL_PATHS=()

add_overlay_if_present() {
  local rel="$1"
  if [[ -e "${REPO_ROOT}/${rel}" ]]; then
    for existing in "${OVERLAY_REL_PATHS[@]:-}"; do
      if [[ "${existing}" == "${rel}" ]]; then
        return
      fi
    done
    OVERLAY_REL_PATHS+=("${rel}")
  fi
}

for raw_sub in "${RAW_SUBSYSTEMS[@]}"; do
  sub="$(echo "${raw_sub}" | tr -d '[:space:]')"
  if [[ -z "${sub}" || "${sub}" == "none" ]]; then
    continue
  fi
  case "${sub}" in
    shaders)
      add_overlay_if_present "shaders"
      ;;
    gpu)
      add_overlay_if_present "include/xello/gpu"
      add_overlay_if_present "src/gpu"
      add_overlay_if_present "shaders"
      ;;
    app)
      add_overlay_if_present "app"
      ;;
    *)
      add_overlay_if_present "include/xello/${sub}"
      add_overlay_if_present "src/${sub}"
      if [[ -e "${REPO_ROOT}/${sub}" ]]; then
        add_overlay_if_present "${sub}"
      fi
      ;;
  esac
done

echo "[bisect] Baseline ref : ${BASE_REF}"
echo "[bisect] Workdir      : ${WORKDIR}"
echo "[bisect] Build type   : ${BUILD_TYPE} (targets: ${TARGETS[*]})"
if [[ ${#OVERLAY_REL_PATHS[@]} -eq 0 ]]; then
  echo "[bisect] Overlays     : <none — pure ${BASE_REF} baseline>"
else
  echo "[bisect] Overlays     : ${OVERLAY_REL_PATHS[*]}"
fi

if [[ ${DRY_RUN} -eq 1 ]]; then
  echo "[bisect] Dry-run complete (0 files written)."
  exit 0
fi

cleanup() {
  if [[ ${KEEP_WORKDIR} -eq 0 && -d "${WORKDIR}" ]]; then
    rm -rf "${WORKDIR}"
  elif [[ -d "${WORKDIR}" ]]; then
    echo "[bisect] Kept workdir: ${WORKDIR}"
  fi
}
trap cleanup EXIT

rm -rf "${WORKDIR}"
mkdir -p "${WORKDIR}"

git -C "${REPO_ROOT}" archive "${BASE_REF}" | tar -x -C "${WORKDIR}"

rm -rf "${WORKDIR}/third_party"
ln -s "${REPO_ROOT}/third_party" "${WORKDIR}/third_party"

if [[ -d "${REPO_ROOT}/build/ffmpeg-xma" ]]; then
  mkdir -p "${WORKDIR}/build"
  ln -s "${REPO_ROOT}/build/ffmpeg-xma" "${WORKDIR}/build/ffmpeg-xma"
fi

if [[ -d "${REPO_ROOT}/games" ]]; then
  ln -s "${REPO_ROOT}/games" "${WORKDIR}/games"
fi

for rel in "${OVERLAY_REL_PATHS[@]:-}"; do
  if [[ -z "${rel}" ]]; then
    continue
  fi
  src_path="${REPO_ROOT}/${rel}"
  dst_path="${WORKDIR}/${rel}"
  rm -rf "${dst_path}"
  mkdir -p "$(dirname "${dst_path}")"
  cp -R "${src_path}" "${dst_path}"
done

BUILD_DIR="${WORKDIR}/out_build"
export CCACHE_DIR="${CCACHE_DIR:-${REPO_ROOT}/build/.ccache}"
export CLANG_MODULE_CACHE_PATH="${CLANG_MODULE_CACHE_PATH:-/tmp/clang-module-cache}"
mkdir -p "${CCACHE_DIR}" "${CLANG_MODULE_CACHE_PATH}"

cmake -S "${WORKDIR}" -B "${BUILD_DIR}" -G Ninja \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  >/dev/null

cmake --build "${BUILD_DIR}" --target "${TARGETS[@]}"

CLI_BIN="${BUILD_DIR}/bin/xello-cli"
TESTS_BIN="${BUILD_DIR}/bin/xello-tests"
echo "[bisect] Build succeeded -> ${BUILD_DIR}/bin"

if [[ -n "${RUN_CMD}" ]]; then
  EXPANDED_CMD="${RUN_CMD//\{CLI\}/${CLI_BIN}}"
  EXPANDED_CMD="${EXPANDED_CMD//\{TESTS\}/${TESTS_BIN}}"
  EXPANDED_CMD="${EXPANDED_CMD//\{BUILD\}/${BUILD_DIR}}"
  echo "[bisect] Running: ${EXPANDED_CMD}"
  (cd "${WORKDIR}" && /bin/zsh -c "${EXPANDED_CMD}")
fi
