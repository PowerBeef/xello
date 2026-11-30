#!/usr/bin/env bash
# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Runs formatting and static analysis checks across X-Metal C++23 and Swift 6.4.2 sources.
# Usage: ./scripts/lint.sh [--fix]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

FIX_MODE=0
if [[ "${1:-}" == "--fix" ]]; then
  FIX_MODE=1
fi

CLANG_FORMAT="${CLANG_FORMAT:-/opt/homebrew/opt/llvm/bin/clang-format}"
CLANG_TIDY="${CLANG_TIDY:-/opt/homebrew/opt/llvm/bin/clang-tidy}"
SWIFTLINT="${SWIFTLINT:-/opt/homebrew/bin/swiftlint}"
COMPILE_DB="${COMPILE_DB:-${REPO_ROOT}/build/macos-arm64-debug/compile_commands.json}"

collect_files() {
  local -a dirs=()
  for d in "$@"; do
    [[ -d "${d}" ]] && dirs+=("${d}")
  done
  [[ ${#dirs[@]} -eq 0 ]] && return 0
  find "${dirs[@]}" -type f \( -name '*.h' -o -name '*.hpp' -o -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.mm' \) | sort
}

collect_cpp_sources() {
  local -a dirs=()
  for d in "$@"; do
    [[ -d "${d}" ]] && dirs+=("${d}")
  done
  [[ ${#dirs[@]} -eq 0 ]] && return 0
  find "${dirs[@]}" -type f \( -name '*.cc' -o -name '*.cpp' \) | sort
}

collect_swift_files() {
  local -a dirs=()
  for d in "$@"; do
    [[ -d "${d}" ]] && dirs+=("${d}")
  done
  [[ ${#dirs[@]} -eq 0 ]] && return 0
  find "${dirs[@]}" -type f -name '*.swift' | sort
}

# 1. C++23 / Obj-C++ formatting (clang-format)
CPP_ALL_FILES=()
while IFS= read -r file; do
  [[ -n "${file}" ]] && CPP_ALL_FILES+=("${file}")
done < <(collect_files include src tests/unit)

if [[ ${#CPP_ALL_FILES[@]} -gt 0 ]]; then
  if [[ -x "${CLANG_FORMAT}" ]]; then
    echo "[lint] Running clang-format on ${#CPP_ALL_FILES[@]} C/C++/Obj-C++ files..."
    if [[ ${FIX_MODE} -eq 1 ]]; then
      "${CLANG_FORMAT}" -i "${CPP_ALL_FILES[@]}"
    else
      "${CLANG_FORMAT}" --dry-run --Werror "${CPP_ALL_FILES[@]}"
    fi
  else
    echo "[lint] Warning: ${CLANG_FORMAT} not found; skipping clang-format." >&2
  fi
else
  echo "[lint] No C/C++/Obj-C++ files found under include/, src/, tests/unit/; skipping clang-format."
fi

# 2. C++23 static analysis (clang-tidy via Homebrew LLVM 23)
CPP_TU_FILES=()
while IFS= read -r file; do
  [[ -n "${file}" ]] && CPP_TU_FILES+=("${file}")
done < <(collect_cpp_sources src)

if [[ ${#CPP_TU_FILES[@]} -gt 0 && -f "${COMPILE_DB}" ]]; then
  if [[ -x "${CLANG_TIDY}" ]]; then
    echo "[lint] Running clang-tidy on ${#CPP_TU_FILES[@]} C++ translation units..."
    "${CLANG_TIDY}" -p "$(dirname "${COMPILE_DB}")" --quiet "${CPP_TU_FILES[@]}"
  else
    echo "[lint] Warning: ${CLANG_TIDY} not found; skipping clang-tidy." >&2
  fi
else
  echo "[lint] Skipping clang-tidy (no src/*.cc files or compile_commands.json absent)."
fi

# 3. Swift 6.4.2 linting & formatting (swiftlint + xcrun swift-format)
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
    echo "[lint] Warning: ${SWIFTLINT} not found; skipping swiftlint." >&2
  fi

  echo "[lint] Running xcrun swift-format on ${#SWIFT_FILES[@]} Swift files..."
  if [[ ${FIX_MODE} -eq 1 ]]; then
    xcrun swift-format format --in-place "${SWIFT_FILES[@]}"
  else
    xcrun swift-format lint --strict "${SWIFT_FILES[@]}"
  fi
else
  echo "[lint] No Swift files found under app/, tests/integration/; skipping swiftlint and swift-format."
fi

echo "[lint] All checks passed."
