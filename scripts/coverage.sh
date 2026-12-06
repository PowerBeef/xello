#!/usr/bin/env bash
# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Isolated LLVM source-based code coverage wrapper for Xello C++23 unit tests.
# Always builds inside a private /tmp/xello_cov_XXXXXX directory (CCACHE_DISABLE=1)
# and unconditionally removes the temp directory via trap EXIT/INT/TERM.
#
# Usage:
#   ./scripts/coverage.sh "<catch2_filter>" <source_path1> [source_path2 ...]
#   ./scripts/coverage.sh [--filter "<catch2_filter>"] [--min-line-pct N] [--jobs N] <source_paths...>

set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

CATCH2_FILTER=""
MIN_LINE_PCT=""
PRESET="macos-arm64-coverage"
JOBS="$(/usr/sbin/sysctl -n hw.ncpu 2>/dev/null || echo 8)"
INCLUDE_CLI=0
CLI_ONLY=0
CLI_INVOCATIONS=()
POSITIONAL=()

usage() {
  cat <<'EOF'
Xello Isolated LLVM Source-Based Coverage Runner

Usage:
  ./scripts/coverage.sh "<catch2_filter>" <source_path1> [source_path2 ...]
  ./scripts/coverage.sh [--filter "<catch2_filter>"] [--min-line-pct N] [--jobs N] [--include-cli] [--cli-only] [--cli-args "..."] <source_paths...>

Options:
  --filter EXPR       Catch2 test tag/name filter (e.g. "[cpu][a64]" or "[memory]").
  --min-line-pct PCT  Fail with exit code 1 if TOTAL line coverage is below PCT (e.g. 85).
  --preset NAME       CMake configure preset to base coverage flags on (default: macos-arm64-coverage).
  --jobs N, -j N      Parallel Ninja build jobs (default: hw.ncpu).
  --include-cli       Also build & instrument xello-cli (auto-enabled whenever any source path is under src/cli).
  --cli-only          Measure xello-cli invocations only without running xello-tests.
  --cli-args ARGS     Custom xello-cli argument string to invoke (repeatable; defaults to headless smoke/golden invocations).
  -h, --help          Show this help message and exit.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --filter)
      [[ $# -ge 2 ]] || { echo "[coverage] Error: --filter requires an argument." >&2; exit 2; }
      CATCH2_FILTER="$2"
      shift 2
      ;;
    --min-line-pct)
      [[ $# -ge 2 ]] || { echo "[coverage] Error: --min-line-pct requires a number." >&2; exit 2; }
      MIN_LINE_PCT="$2"
      shift 2
      ;;
    --preset)
      [[ $# -ge 2 ]] || { echo "[coverage] Error: --preset requires a preset name." >&2; exit 2; }
      PRESET="$2"
      shift 2
      ;;
    --jobs|-j)
      [[ $# -ge 2 ]] || { echo "[coverage] Error: $1 requires a positive integer." >&2; exit 2; }
      JOBS="$2"
      shift 2
      ;;
    --include-cli)
      INCLUDE_CLI=1
      shift
      ;;
    --cli-only)
      INCLUDE_CLI=1
      CLI_ONLY=1
      shift
      ;;
    --cli-args)
      [[ $# -ge 2 ]] || { echo "[coverage] Error: --cli-args requires an argument string." >&2; exit 2; }
      INCLUDE_CLI=1
      CLI_INVOCATIONS+=("$2")
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

# Support clean positional shorthand: ./scripts/coverage.sh "<catch2_filter>" <source_paths...>
if [[ -z "${CATCH2_FILTER}" && ${#POSITIONAL[@]} -ge 2 && ! -e "${POSITIONAL[0]}" ]]; then
  CATCH2_FILTER="${POSITIONAL[0]}"
  SOURCE_PATHS=("${POSITIONAL[@]:1}")
else
  SOURCE_PATHS=("${POSITIONAL[@]}")
fi

if [[ ${#SOURCE_PATHS[@]} -eq 0 ]]; then
  echo "[coverage] Error: Specify at least one source path to report coverage for." >&2
  usage >&2
  exit 2
fi

CLI_SRC_ROOT="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "${REPO_ROOT}/src/cli")"
ABS_SOURCE_PATHS=()
for sp in "${SOURCE_PATHS[@]}"; do
  if [[ -e "${sp}" ]]; then
    real_sp="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "${sp}")"
    ABS_SOURCE_PATHS+=("${real_sp}")
    if [[ "${real_sp}" == "${CLI_SRC_ROOT}" || "${real_sp}" == "${CLI_SRC_ROOT}/"* ]]; then
      INCLUDE_CLI=1
    fi
  else
    echo "[coverage] Error: Source path not found: ${sp}" >&2
    exit 2
  fi
done

TMP_COV_DIR="$(mktemp -d /tmp/xello_cov_XXXXXX)"
cleanup() {
  local rc=$?
  if [[ -n "${TMP_COV_DIR}" && "${TMP_COV_DIR}" == /tmp/xello_cov_* && -d "${TMP_COV_DIR}" ]]; then
    rm -rf "${TMP_COV_DIR}"
  fi
  return "${rc}"
}
trap cleanup EXIT INT TERM

COV_BUILD_DIR="${TMP_COV_DIR}/build"
PROFRAW_PATTERN="${TMP_COV_DIR}/xello_%p.profraw"
PROFDATA_FILE="${TMP_COV_DIR}/xello.profdata"

export CCACHE_DISABLE=1
export CLANG_MODULE_CACHE_PATH="${CLANG_MODULE_CACHE_PATH:-/tmp/clang-module-cache}"
mkdir -p "${CLANG_MODULE_CACHE_PATH}" "${COV_BUILD_DIR}"

CMAKE_CLI_FLAG="OFF"
BUILD_TARGETS=()
if [[ ${CLI_ONLY} -eq 0 ]]; then
  BUILD_TARGETS+=(xello-tests)
fi
if [[ ${INCLUDE_CLI} -eq 1 ]]; then
  CMAKE_CLI_FLAG="ON"
  BUILD_TARGETS+=(xello-cli)
fi

echo "[coverage] Configuring isolated coverage build in ${COV_BUILD_DIR} (preset=${PRESET}, cli=${CMAKE_CLI_FLAG}, CCACHE_DISABLE=1)..."
cmake --preset "${PRESET}" -B "${COV_BUILD_DIR}" -DXELLO_BUILD_CLI="${CMAKE_CLI_FLAG}" >/dev/null

echo "[coverage] Building ${BUILD_TARGETS[*]} (-j${JOBS})..."
cmake --build "${COV_BUILD_DIR}" --target "${BUILD_TARGETS[@]}" -j "${JOBS}"

COV_OBJECTS=()
TEST_BIN="${COV_BUILD_DIR}/bin/xello-tests"
CLI_BIN="${COV_BUILD_DIR}/bin/xello-cli"

if [[ ${CLI_ONLY} -eq 0 ]]; then
  if [[ ! -x "${TEST_BIN}" ]]; then
    echo "[coverage] Error: Built test binary missing at ${TEST_BIN}" >&2
    exit 1
  fi
  COV_OBJECTS+=("${TEST_BIN}")
  echo "[coverage] Running xello-tests${CATCH2_FILTER:+ (filter=${CATCH2_FILTER})}..."
  if [[ -n "${CATCH2_FILTER}" ]]; then
    LLVM_PROFILE_FILE="${PROFRAW_PATTERN}" "${TEST_BIN}" "${CATCH2_FILTER}"
  else
    LLVM_PROFILE_FILE="${PROFRAW_PATTERN}" "${TEST_BIN}"
  fi
fi

if [[ ${INCLUDE_CLI} -eq 1 ]]; then
  if [[ ! -x "${CLI_BIN}" ]]; then
    echo "[coverage] Error: Built CLI binary missing at ${CLI_BIN}" >&2
    exit 1
  fi
  COV_OBJECTS+=("${CLI_BIN}")
  if [[ ${#CLI_INVOCATIONS[@]} -eq 0 ]]; then
    CLI_INVOCATIONS=(
      "--version"
      "--help"
      "--host-info"
      "--headless --verify-golden"
    )
  fi
  for cli_args in "${CLI_INVOCATIONS[@]}"; do
    echo "[coverage] Running xello-cli ${cli_args}..."
    # shellcheck disable=SC2086
    LLVM_PROFILE_FILE="${PROFRAW_PATTERN}" "${CLI_BIN}" ${cli_args} >/dev/null
  done
fi

shopt -s nullglob
PROFRAWS=("${TMP_COV_DIR}"/*.profraw)
shopt -u nullglob

if [[ ${#PROFRAWS[@]} -eq 0 ]]; then
  echo "[coverage] Error: No .profraw files generated." >&2
  exit 1
fi

echo "[coverage] Merging ${#PROFRAWS[@]} profile(s) with xcrun llvm-profdata..."
xcrun llvm-profdata merge -sparse "${PROFRAWS[@]}" -o "${PROFDATA_FILE}"

echo "[coverage] Generating xcrun llvm-cov report..."
LLVM_COV_CMD=(xcrun llvm-cov report "${COV_OBJECTS[0]}")
for ((idx = 1; idx < ${#COV_OBJECTS[@]}; ++idx)); do
  LLVM_COV_CMD+=(-object "${COV_OBJECTS[${idx}]}")
done
LLVM_COV_CMD+=(-instr-profile="${PROFDATA_FILE}" "${ABS_SOURCE_PATHS[@]}")
REPORT_OUT="$("${LLVM_COV_CMD[@]}")"
printf '%s\n' "${REPORT_OUT}"

if [[ -n "${MIN_LINE_PCT}" ]]; then
  python3 - "${REPORT_OUT}" "${MIN_LINE_PCT}" <<'PYEOF'
import re
import sys

report = sys.argv[1]
min_pct = float(sys.argv[2])
total_line = None
for line in report.splitlines():
    if line.startswith("TOTAL"):
        total_line = line
if not total_line:
    raise SystemExit("[coverage] Error: Could not locate TOTAL row in llvm-cov report.")
pcts = re.findall(r"(\d+\.\d+)%", total_line)
# llvm-cov report columns: Regions% | Functions% | Lines% | [Branches%]
if len(pcts) < 3:
    raise SystemExit(f"[coverage] Error: Unexpected TOTAL row format: {total_line}")
line_pct = float(pcts[2])
print(f"[coverage] Measured TOTAL line coverage: {line_pct:.2f}% (minimum required: {min_pct:.2f}%)")
if line_pct < min_pct:
    raise SystemExit(f"[coverage] FAIL: Line coverage {line_pct:.2f}% < {min_pct:.2f}%")
PYEOF
fi
