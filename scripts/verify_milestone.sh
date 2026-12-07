#!/usr/bin/env bash
# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Single repeatable Definition-of-Done (DoD) verifier for Xello tasks and
# sprint/phase milestones.
#
# Usage:
#   ./scripts/verify_milestone.sh --quick
#   ./scripts/verify_milestone.sh --full [--skip-games] [--baseline <dir|json>]
#   ./scripts/verify_milestone.sh --host-gpu

set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"
export XELLO_SUPPRESS_SYSTEM_SETTINGS_UI=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

MODE="quick"
SKIP_GAMES=0
BASELINE_PATH=""

usage() {
  cat <<'EOF'
Xello Definition-of-Done & Milestone Verification Orchestrator

Usage:
  ./scripts/verify_milestone.sh [--quick | --full | --host-gpu] [OPTIONS]

Modes:
  --quick            Fast per-task gate (sandbox-safe):
                     check_hygiene.sh -> Debug build -> ctest -> --verify-golden (10/10)
                     -> lint.sh --changed --include-mm --check-shaders
                     -> package_dmg.sh --dry-run -> run_cua_qa.sh --dry-run
                     -> certify_memory_5cycle.sh --dry-run.
  --full             Full milestone/phase boundary gate (alias: --milestone):
                     check_hygiene.sh -> Debug + Profile + ASan/UBSan builds & ctest
                     -> TSan host-concurrency gate ([base],[memory],[vfs],[apu],[hid],[net],[bridge])
                     -> Profile --verify-golden (10/10)
                     -> full parallel lint.sh --include-mm --check-shaders
                     -> package_dmg.sh --dry-run -> run_cua_qa.sh --dry-run
                     -> certify_memory_5cycle.sh --dry-run -> optional read-only games/ smoke.
  --host-gpu         Live host Metal 4.1 GPU, ASan & Network suite (run solo outside sandbox):
                     prints Apple Silicon SoC tier capabilities (xello-cli --host-info),
                     runs Release + ASan/UBSan XELLO_REQUIRE_GPU=1 xello-tests "[gpu][metal4]",
                     runs Release xello-cli --headless --verify-golden --gpu=metal4 (10/10),
                     and runs XELLO_REQUIRE_HOST_NET=1 (+ leaks --atExit) "[net],[bridge]".

Options:
  --skip-games       Skip optional read-only games/ playtest smoke during --full.
  --baseline PATH    Compare playtest output against baseline dir/JSON via diff_playtest.py.
  -h, --help         Show this help message and exit.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick)
      MODE="quick"
      shift
      ;;
    --full|--milestone)
      MODE="full"
      shift
      ;;
    --host-gpu)
      MODE="host-gpu"
      shift
      ;;
    --skip-games)
      SKIP_GAMES=1
      shift
      ;;
    --baseline)
      [[ $# -ge 2 ]] || { echo "[verify] Error: --baseline requires a path." >&2; exit 2; }
      BASELINE_PATH="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[verify] Error: Unknown option '$1'." >&2
      usage >&2
      exit 2
      ;;
  esac
done

export CLANG_MODULE_CACHE_PATH="${CLANG_MODULE_CACHE_PATH:-/tmp/clang-module-cache}"
mkdir -p "${CLANG_MODULE_CACHE_PATH}"

step() {
  printf '\n[verify] === %s ===\n' "$1"
}

if [[ "${MODE}" == "host-gpu" ]]; then
  step "Host Metal 4.1 Live GPU Unit Tests (Release, XELLO_REQUIRE_GPU=1)"
  echo "[verify] Note: Run --host-gpu solo outside the terminal sandbox so MTLCreateSystemDefaultDevice() is accessible and GPU KPIs have zero CPU contention."
  echo "[verify] Tip:  For live retail eDRAM A/B bisect, run: xello-cli --stage=playtest --playtest-gpu=metal4 --audio=auhal --playtest-ab-tier-a ..."
  TEST_BIN="${REPO_ROOT}/build/macos-arm64-release/bin/xello-tests"
  CLI_BIN="${REPO_ROOT}/build/macos-arm64-release/bin/xello-cli"
  if [[ ! -x "${TEST_BIN}" || ! -x "${CLI_BIN}" ]]; then
    cmake --preset macos-arm64-release
    cmake --build --preset macos-arm64-release --target xello-tests xello-cli
  fi
  if [[ -x "${CLI_BIN}" ]]; then
    "${CLI_BIN}" --host-info
  fi
  XELLO_REQUIRE_GPU=1 "${TEST_BIN}" "[gpu][metal4]"
  if [[ -x "${CLI_BIN}" ]]; then
    step "Host Metal 4.1 Hardware Micro-ROM Goldens (10/10 --verify-golden --gpu=metal4)"
    "${CLI_BIN}" --headless --verify-golden --gpu=metal4
  fi
  step "Host Metal 4.1 Obj-C++ AddressSanitizer + UBSan ([gpu][metal4])"
  ASAN_TEST_BIN="${REPO_ROOT}/build/macos-arm64-asan/bin/xello-tests"
  if [[ ! -f "${REPO_ROOT}/build/macos-arm64-asan/build.ninja" ]]; then
    cmake --preset macos-arm64-asan
  fi
  cmake --build --preset macos-arm64-asan --target xello-tests
  ASAN_OPTIONS=detect_leaks=0 XELLO_REQUIRE_GPU=1 "${ASAN_TEST_BIN}" "[gpu][metal4]"

  step "Host Network (Bonjour System Link) & Bridge Leak Gate ([net],[bridge])"
  if [[ -x /usr/bin/leaks ]]; then
    if /usr/bin/leaks --atExit -- /usr/bin/true >/dev/null 2>&1; then
      XELLO_REQUIRE_HOST_NET=1 /usr/bin/leaks --atExit -- "${TEST_BIN}" "[net],[bridge]"
    else
      echo "[verify] /usr/bin/leaks taskport unavailable; running XELLO_REQUIRE_HOST_NET=1 directly."
      XELLO_REQUIRE_HOST_NET=1 "${TEST_BIN}" "[net],[bridge]"
    fi
  else
    XELLO_REQUIRE_HOST_NET=1 "${TEST_BIN}" "[net],[bridge]"
  fi
  echo "[verify] HOST-GPU + ASAN + HOST-NET SUITE PASSED."
  exit 0
fi

step "1. Deterministic Repo Hygiene Gate"
./scripts/check_hygiene.sh

step "2. C++23 Core Build (macos-arm64-debug)"
if [[ ! -f "${REPO_ROOT}/build/macos-arm64-debug/build.ninja" ]]; then
  cmake --preset macos-arm64-debug
fi
cmake --build --preset macos-arm64-debug

step "3. Automated CTest Unit Suite (macos-arm64-debug)"
ctest --preset macos-arm64-debug --output-on-failure

step "4. Clean-Room Hardware Micro-ROM Goldens (10/10 --verify-golden)"
"${REPO_ROOT}/build/macos-arm64-debug/bin/xello-cli" --headless --verify-golden

if [[ "${MODE}" == "full" ]]; then
  step "5. C++23 Profile Build, CTest & Hardware Micro-ROM Goldens (macos-arm64-profile)"
  if [[ ! -f "${REPO_ROOT}/build/macos-arm64-profile/build.ninja" ]]; then
    cmake --preset macos-arm64-profile
  fi
  cmake --build --preset macos-arm64-profile
  ctest --preset macos-arm64-profile --output-on-failure
  "${REPO_ROOT}/build/macos-arm64-profile/bin/xello-cli" --headless --verify-golden

  step "6. AddressSanitizer + UBSan Build & CTest (macos-arm64-asan)"
  if [[ ! -f "${REPO_ROOT}/build/macos-arm64-asan/build.ninja" ]]; then
    cmake --preset macos-arm64-asan
  fi
  cmake --build --preset macos-arm64-asan
  ctest --preset macos-arm64-asan --output-on-failure

  step "7. ThreadSanitizer Host-Concurrency Gate (macos-arm64-tsan: [base],[memory],[vfs],[apu],[hid],[net],[bridge])"
  if [[ ! -f "${REPO_ROOT}/build/macos-arm64-tsan/build.ninja" ]]; then
    cmake --preset macos-arm64-tsan
  fi
  cmake --build --preset macos-arm64-tsan --target xello-tests
  TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1:handle_segv=0:allow_user_segv_handler=1" \
    "${REPO_ROOT}/build/macos-arm64-tsan/bin/xello-tests" "[base],[memory],[vfs],[apu],[hid],[net],[bridge]"

  step "8. Full Parallel Strict Lint (--include-mm --check-shaders)"
  ./scripts/lint.sh --include-mm --check-shaders
else
  step "5. Changed-File Strict Lint (--changed --include-mm --check-shaders)"
  ./scripts/lint.sh --changed --include-mm --check-shaders
fi

step "Release Packaging Dry-Run (package_dmg.sh --dry-run)"
./scripts/package_dmg.sh --dry-run

step "Native macOS GUI QA Dry-Run (run_cua_qa.sh --dry-run)"
./tests/ui/run_cua_qa.sh --dry-run

step "5-Cycle Memory & Cold-Launch Dry-Run (certify_memory_5cycle.sh --dry-run)"
./scripts/certify_memory_5cycle.sh --dry-run

if [[ "${MODE}" == "full" && ${SKIP_GAMES} -eq 0 && -d "${REPO_ROOT}/games" ]]; then
  CLI_BIN="${REPO_ROOT}/build/macos-arm64-debug/bin/xello-cli"
  if [[ -x "${CLI_BIN}" ]]; then
    step "Read-Only games/ Smoke Harness (--stage=vfs-xex --smoke)"
    "${CLI_BIN}" --games-dir ./games --stage vfs-xex --smoke --baseline-dir ./.local-baselines
    if [[ -n "${BASELINE_PATH}" && -d "${BASELINE_PATH}" ]]; then
      PLAYTEST_CURRENT_DIR="${REPO_ROOT}/.local-baselines/playtest_current"
      mkdir -p "${PLAYTEST_CURRENT_DIR}"
      if [[ "$(cd "${BASELINE_PATH}" && pwd -P)" == "$(cd "${PLAYTEST_CURRENT_DIR}" && pwd -P)" ]]; then
        PLAYTEST_CURRENT_DIR="${REPO_ROOT}/.local-baselines/playtest_candidate"
      fi
      rm -rf "${PLAYTEST_CURRENT_DIR}"
      mkdir -p "${PLAYTEST_CURRENT_DIR}"
      step "Fresh Playtest Run -> ${PLAYTEST_CURRENT_DIR} (--stage=playtest --audio=auhal --smoke)"
      "${CLI_BIN}" --games-dir ./games --stage playtest --audio=auhal --smoke --playtest-out "${PLAYTEST_CURRENT_DIR}"
      step "Playtest Regression Diff (diff_playtest.py)"
      ./scripts/diff_playtest.py "${BASELINE_PATH}" "${PLAYTEST_CURRENT_DIR}" --fail-on-regression
    fi
  fi
fi

echo ""
echo "[verify] MILESTONE VERIFICATION (${MODE}) PASSED."
