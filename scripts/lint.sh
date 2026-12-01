#!/usr/bin/env bash
# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Strict, parallel formatting and static analysis gate across Xello C++23,
# Objective-C++23, MSL 4.1 shaders, and Swift 6.4.2 sources.
#
# Usage:
#   ./scripts/lint.sh [--fix] [--changed] [--jobs N] [--include-mm]
#                     [--include-tests] [--check-shaders] [--allow-missing-tools]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

FIX_MODE=0
CHANGED_ONLY=0
INCLUDE_MM=0
INCLUDE_TESTS=0
CHECK_SHADERS=0
ALLOW_MISSING_TOOLS=0
JOBS="${LINT_JOBS:-$(/usr/sbin/sysctl -n hw.ncpu 2>/dev/null || echo 8)}"

usage() {
  cat <<'EOF'
Xello Formatting & Static Analysis Runner

Usage:
  ./scripts/lint.sh [OPTIONS]

Options:
  --fix                  Apply in-place formatting fixes (clang-format, swiftlint, swift-format).
  --changed              Restrict checks to git-modified and untracked files (fast inner loop).
  --jobs N, -j N         Parallel clang-tidy worker count (default: hw.ncpu).
  --include-mm           Include Objective-C++ (src/**/*.mm) in strict clang-tidy analysis.
  --include-tests        Include tests/unit/ translation units in clang-tidy analysis.
  --check-shaders        Run clang-format on shaders/**/*.{metal,h} and offline MSL 4.1 syntax
                         verification via `xcrun metal -fsyntax-only` (gracefully falls back
                         when Metal Toolchain Cryptex is sandbox-blocked).
  --allow-missing-tools  Warn instead of failing if a required linter or compile_commands.json
                         is unavailable.
  -h, --help             Show this help message and exit.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fix)
      FIX_MODE=1
      shift
      ;;
    --changed)
      CHANGED_ONLY=1
      shift
      ;;
    --jobs|-j)
      [[ $# -ge 2 ]] || { echo "[lint] Error: $1 requires an integer argument." >&2; exit 2; }
      JOBS="$2"
      shift 2
      ;;
    --include-mm)
      INCLUDE_MM=1
      shift
      ;;
    --include-tests)
      INCLUDE_TESTS=1
      shift
      ;;
    --check-shaders)
      CHECK_SHADERS=1
      shift
      ;;
    --allow-missing-tools)
      ALLOW_MISSING_TOOLS=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[lint] Error: Unknown option '$1'." >&2
      usage >&2
      exit 2
      ;;
  esac
done

if ! [[ "${JOBS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "[lint] Error: --jobs must be a positive integer (got '${JOBS}')." >&2
  exit 2
fi

CLANG_FORMAT="${CLANG_FORMAT:-/opt/homebrew/opt/llvm/bin/clang-format}"
CLANG_TIDY="${CLANG_TIDY:-/opt/homebrew/opt/llvm/bin/clang-tidy}"
SWIFTLINT="${SWIFTLINT:-/opt/homebrew/bin/swiftlint}"
SWIFT_FORMAT_CONFIG="${REPO_ROOT}/.swift-format"
COMPILE_DB="${COMPILE_DB:-${REPO_ROOT}/build/macos-arm64-debug/compile_commands.json}"

missing_tool() {
  local msg="$1"
  if [[ ${ALLOW_MISSING_TOOLS} -eq 1 ]]; then
    echo "[lint] Warning: ${msg}" >&2
    return 0
  fi
  echo "[lint] ERROR: ${msg} (pass --allow-missing-tools to override)." >&2
  exit 1
}

# Collect git-changed + untracked paths once when --changed is requested.
CHANGED_SET_FILE=""
cleanup() {
  if [[ -n "${CHANGED_SET_FILE}" && -f "${CHANGED_SET_FILE}" ]]; then
    rm -f "${CHANGED_SET_FILE}"
  fi
}
trap cleanup EXIT

if [[ ${CHANGED_ONLY} -eq 1 ]]; then
  CHANGED_SET_FILE="$(mktemp /tmp/xello_lint_changed_XXXXXX)"
  {
    git diff --name-only --diff-filter=ACMRTUXB HEAD 2>/dev/null || true
    git diff --cached --name-only --diff-filter=ACMRTUXB 2>/dev/null || true
    git ls-files --others --exclude-standard 2>/dev/null || true
  } | LC_ALL=C sort -u > "${CHANGED_SET_FILE}"
fi

filter_changed() {
  if [[ ${CHANGED_ONLY} -eq 0 ]]; then
    cat
    return 0
  fi
  if [[ ! -s "${CHANGED_SET_FILE}" ]]; then
    return 0
  fi
  LC_ALL=C comm -12 <(LC_ALL=C sort -u) "${CHANGED_SET_FILE}"
}

collect_cpp_format_files() {
  local -a dirs=()
  for d in "$@"; do
    [[ -d "${d}" ]] && dirs+=("${d}")
  done
  [[ ${#dirs[@]} -eq 0 ]] && return 0
  find "${dirs[@]}" -type f \
    \( -name '*.h' -o -name '*.hpp' -o -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.mm' \) \
    | LC_ALL=C sort | filter_changed
}

collect_shader_files() {
  [[ -d "shaders" ]] || return 0
  find shaders -type f \( -name '*.metal' -o -name '*.h' \) | LC_ALL=C sort | filter_changed
}

collect_cpp_tus() {
  local -a dirs=("src")
  if [[ ${INCLUDE_TESTS} -eq 1 && -d "tests/unit" ]]; then
    dirs+=("tests/unit")
  fi
  if [[ ${INCLUDE_MM} -eq 1 ]]; then
    find "${dirs[@]}" -type f \( -name '*.cc' -o -name '*.cpp' -o -name '*.mm' \) \
      | LC_ALL=C sort | filter_changed
  else
    find "${dirs[@]}" -type f \( -name '*.cc' -o -name '*.cpp' \) \
      | LC_ALL=C sort | filter_changed
  fi
}

collect_swift_files() {
  local -a dirs=()
  for d in "$@"; do
    [[ -d "${d}" ]] && dirs+=("${d}")
  done
  [[ ${#dirs[@]} -eq 0 ]] && return 0
  find "${dirs[@]}" -type f -name '*.swift' | LC_ALL=C sort | filter_changed
}

# 1. C++23 / Obj-C++ formatting (clang-format)
CPP_ALL_FILES=()
while IFS= read -r file; do
  [[ -n "${file}" ]] && CPP_ALL_FILES+=("${file}")
done < <(collect_cpp_format_files include src tests/unit)

if [[ ${#CPP_ALL_FILES[@]} -gt 0 ]]; then
  if [[ -x "${CLANG_FORMAT}" ]]; then
    echo "[lint] Running clang-format on ${#CPP_ALL_FILES[@]} C/C++/Obj-C++ files..."
    if [[ ${FIX_MODE} -eq 1 ]]; then
      "${CLANG_FORMAT}" -i "${CPP_ALL_FILES[@]}"
    else
      "${CLANG_FORMAT}" --dry-run --Werror "${CPP_ALL_FILES[@]}"
    fi
  else
    missing_tool "${CLANG_FORMAT} not found for clang-format."
  fi
else
  echo "[lint] No matching C/C++/Obj-C++ files to clang-format."
fi

# 2. Optional MSL 4.1 shader formatting & offline syntax verification (--check-shaders)
if [[ ${CHECK_SHADERS} -eq 1 ]]; then
  SHADER_FILES=()
  while IFS= read -r file; do
    [[ -n "${file}" ]] && SHADER_FILES+=("${file}")
  done < <(collect_shader_files)

  if [[ ${#SHADER_FILES[@]} -gt 0 ]]; then
    if [[ -x "${CLANG_FORMAT}" ]]; then
      echo "[lint] Running clang-format on ${#SHADER_FILES[@]} Metal shader files..."
      if [[ ${FIX_MODE} -eq 1 ]]; then
        "${CLANG_FORMAT}" -i --style=file --assume-filename=shader.cpp "${SHADER_FILES[@]}"
      else
        for sf in "${SHADER_FILES[@]}"; do
          "${CLANG_FORMAT}" --dry-run --Werror --style=file --assume-filename=shader.cpp "${sf}"
        done
      fi
    else
      missing_tool "${CLANG_FORMAT} not found for shader clang-format."
    fi

    METAL_SOURCES=()
    for sf in "${SHADER_FILES[@]}"; do
      [[ "${sf}" == *.metal ]] && METAL_SOURCES+=("${sf}")
    done

    if [[ ${#METAL_SOURCES[@]} -gt 0 ]]; then
      echo "[lint] Checking Metal 4.1 syntax (xcrun metal -fsyntax-only) on ${#METAL_SOURCES[@]} .metal files..."
      PROBE_OUT="$(xcrun -sdk macosx metal --version 2>&1 || true)"
      if [[ "${PROBE_OUT}" == *"cannot execute tool 'metal'"* || "${PROBE_OUT}" == *"unable to find utility"* || "${PROBE_OUT}" == *"Operation not permitted"* ]]; then
        echo "[lint] Info: xcrun metal Cryptex unavailable inside terminal sandbox; skipping offline -fsyntax-only (use mobilebuildmcp build_macos)."
      else
        for ms in "${METAL_SOURCES[@]}"; do
          xcrun -sdk macosx metal -std=metal4.1 -I"${REPO_ROOT}/shaders" -I"${REPO_ROOT}/include" -fsyntax-only "${ms}"
        done
      fi
    fi
  else
    echo "[lint] No matching Metal shader files under shaders/."
  fi
fi

# 3. Parallel strict C++23 static analysis (clang-tidy via Homebrew LLVM 23)
CPP_TU_FILES=()
while IFS= read -r file; do
  [[ -n "${file}" ]] && CPP_TU_FILES+=("${file}")
done < <(collect_cpp_tus)

if [[ ${#CPP_TU_FILES[@]} -gt 0 ]]; then
  if [[ ! -f "${COMPILE_DB}" ]]; then
    missing_tool "compile_commands.json not found at ${COMPILE_DB}; run 'cmake --preset macos-arm64-debug' first."
  elif [[ ! -x "${CLANG_TIDY}" ]]; then
    missing_tool "${CLANG_TIDY} not found for clang-tidy."
  else
    echo "[lint] Running parallel clang-tidy (-P ${JOBS}, --warnings-as-errors='*') on ${#CPP_TU_FILES[@]} translation units..."
    printf '%s\0' "${CPP_TU_FILES[@]}" \
      | xargs -0 -P "${JOBS}" -n 4 \
          "${CLANG_TIDY}" -p "$(dirname "${COMPILE_DB}")" --quiet --warnings-as-errors='*'
  fi
else
  echo "[lint] No matching C++ translation units for clang-tidy."
fi

# 4. Swift 6.4.2 linting & formatting (swiftlint --strict + xcrun swift-format --strict)
SWIFT_FILES=()
while IFS= read -r file; do
  [[ -n "${file}" ]] && SWIFT_FILES+=("${file}")
done < <(collect_swift_files app tests/integration)

if [[ ${#SWIFT_FILES[@]} -gt 0 ]]; then
  if [[ -x "${SWIFTLINT}" ]]; then
    echo "[lint] Running swiftlint on ${#SWIFT_FILES[@]} Swift files..."
    if [[ ${FIX_MODE} -eq 1 ]]; then
      "${SWIFTLINT}" lint --fix --config "${REPO_ROOT}/.swiftlint.yml" "${SWIFT_FILES[@]}"
    else
      "${SWIFTLINT}" lint --strict --config "${REPO_ROOT}/.swiftlint.yml" "${SWIFT_FILES[@]}"
    fi
  else
    missing_tool "${SWIFTLINT} not found for swiftlint."
  fi

  if [[ ! -f "${SWIFT_FORMAT_CONFIG}" ]]; then
    missing_tool "Missing repo Swift format config at ${SWIFT_FORMAT_CONFIG}."
  elif xcrun swift-format --version >/dev/null 2>&1; then
    echo "[lint] Running xcrun swift-format (--configuration .swift-format) on ${#SWIFT_FILES[@]} Swift files..."
    if [[ ${FIX_MODE} -eq 1 ]]; then
      xcrun swift-format format --in-place --configuration "${SWIFT_FORMAT_CONFIG}" "${SWIFT_FILES[@]}"
    else
      xcrun swift-format lint --strict --configuration "${SWIFT_FORMAT_CONFIG}" "${SWIFT_FILES[@]}"
    fi
  else
    missing_tool "xcrun swift-format unavailable."
  fi
else
  echo "[lint] No matching Swift files under app/, tests/integration/."
fi

echo "[lint] All checks passed."
