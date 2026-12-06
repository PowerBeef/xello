#!/usr/bin/env bash
# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Deterministic 5-Cycle Live Memory & Cold-Launch Certification Harness for Xello.
#
# Supports two certification modes:
#   1. --mode=gui (default): Measures Profile Xello.app cold-launch latency (< 600 ms
#      target to interactive window), then runs Xello.app with MallocStackLogging=1 on
#      an isolated 1440x900 virtual agent_display (via cua-driver) across 5 consecutive
#      cycles of:
#        Load title -> Active gameplay -> Pause (viewport.pauseHud)
#        -> Resume (verify unmount) -> Stop (Emulation > Stop)
#      capturing cycle0_idle.memgraph + cycle1.memgraph..cycle5.memgraph, RSS samples,
#      and `leaks --noContent` summaries after every cycle.
#   2. --mode=cli: Headless fallback running Profile xello-cli across 5 consecutive
#      full Emulator Metal 4.1 + AUHAL boot/run/teardown cycles under
#      MallocStackLogging=1, capturing cycle0_idle.memgraph + cycle1..cycle5.memgraph
#      and peak RSS for memorydetective analysis (analyzeMemgraph, findCycles,
#      analyzeAbandonedMemory, verifyFix).
#
# Read-only corpus invariant: NEVER mutates games/ or SystemUpdate/.
#
# Usage:
#   ./scripts/certify_memory_5cycle.sh --dry-run [--mode=gui|cli] [--app <Xello.app>] [--cli <xello-cli>] [--title <path>]
#   ./scripts/certify_memory_5cycle.sh --app <Profile_Xello.app> [--title <path>] [--out-dir <dir>]
#   ./scripts/certify_memory_5cycle.sh --mode=cli [--cli <Profile_xello-cli>] [--title <path>] [--out-dir <dir>]

set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BUNDLE_ID="com.xello.emulator"
VIRTUAL_DISPLAY_WIDTH=1440
VIRTUAL_DISPLAY_HEIGHT=900
VIRTUAL_DISPLAY_NAME="Xello Memory Cert"
SESSION_ID="xello-mem-cert-$$"

DRY_RUN=0
MODE="gui"
APP_PATH=""
CLI_PATH=""
TITLE_PATH=""
OUT_DIR="${REPO_ROOT}/.local-baselines/memory_cert"
CYCLES=5
ACTIVE_SECONDS="3"
MAX_RSS_MIB=3584
COLD_LAUNCH_BUDGET_MS=600
GPU_BACKEND="metal4"
AUDIO_BACKEND="auhal"
SUPPRESS_SYS_SETTINGS=1
MUTE_AUDIO=1

# Global cleanup handles tracked for deterministic EXIT/INT/TERM teardown.
CLEANUP_DONE=0
CUA_SESSION_STARTED=0
CUA_DAEMON_PID=""
VIRTUAL_DISPLAY_ID=""
APP_PID=""
MAIN_WINDOW_ID=""
WORK_TMP_DIR=""
PID_STATE_FILE=""

usage() {
  cat <<'EOF'
Xello 5-Cycle Live Memory & Cold-Launch Certification Harness

Usage:
  ./scripts/certify_memory_5cycle.sh [OPTIONS]

Options:
  --dry-run                       Validate dependencies, CLI flags, target paths, and
                                  ephemeral /tmp synthetic XEX2 generation without
                                  launching any GUI/CLI process, creating virtual
                                  displays, or writing to --out-dir.
  --mode <gui|cli>                Certification mode (default: gui).
                                  gui: Full Profile Xello.app cold-launch + 5-cycle
                                       cua-driver soak (Load/Play/Pause/Resume/Stop).
                                  cli: Headless Profile xello-cli 5-cycle Metal 4.1 +
                                       AUHAL boot/run/teardown soak.
  --app <Profile_Xello.app>       Path to Profile Xello.app bundle (required for live
                                  --mode=gui; validated if passed in --dry-run).
  --cli <Profile_xello-cli>       Path to Profile xello-cli binary (used by --mode=cli;
                                  defaults to build/macos-arm64-profile/bin/xello-cli
                                  or build/macos-arm64-debug/bin/xello-cli).
  --title <path>                  Read-only path to a game package (.iso/.zar/.xex/STFS/
                                  extracted folder) or hardware micro-ROM. NEVER mutated.
                                  When omitted, generates an ephemeral read-only (0444)
                                  clean-room looping XEX2 fixture in /tmp.
  --out-dir <dir>                 Output directory for cycle*.memgraph, leaks logs, and
                                  memory_cert_report.json
                                  (default: .local-baselines/memory_cert).
  --cycles <N>                    Number of load/run/teardown cycles (default: 5).
  --active-seconds <sec>          Active gameplay duration per cycle in seconds
                                  (default: 3).
  --max-rss-mib <MiB>             Peak RSS ceiling in MiB (default: 3584 = 3.5 GiB).
  --cold-launch-budget-ms <ms>    Cold-launch interactive target in ms (default: 600).
  --gpu <metal4|null>             GPU backend for --mode=cli (default: metal4).
  --audio <auhal|null>            Audio backend for --mode=cli (default: auhal).
  --suppress-system-settings-ui   Export XELLO_SUPPRESS_SYSTEM_SETTINGS_UI=1 (default).
  --no-suppress-system-settings-ui Do not export XELLO_SUPPRESS_SYSTEM_SETTINGS_UI.
  --mute                          Mute speaker output while keeping AUHAL active (default).
  --no-mute                       Do not force mute during soak cycles.
  -h, --help                      Show this help message and exit.

Outputs (live run):
  <out-dir>/cycle0_idle.memgraph
  <out-dir>/cycle1.memgraph .. cycle<N>.memgraph
  <out-dir>/cycle*_leaks.txt
  <out-dir>/memory_cert_report.json

Memory Detective Follow-Up:
  Feed cycle0_idle.memgraph .. cycle5.memgraph directly to memorydetective:
    - analyzeMemgraph / findCycles / analyzeAbandonedMemory / verifyFix
EOF
}

log_info() {
  printf '[mem-cert] %s\n' "$*"
}

log_warn() {
  printf '[mem-cert] WARNING: %s\n' "$*" >&2
}

log_err() {
  printf '[mem-cert] ERROR: %s\n' "$*" >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --mode)
      [[ $# -ge 2 && -n "$2" ]] || { log_err "--mode requires 'gui' or 'cli'."; exit 2; }
      MODE="$2"
      shift 2
      ;;
    --mode=*)
      MODE="${1#*=}"
      shift
      ;;
    --app)
      [[ $# -ge 2 && -n "$2" ]] || { log_err "--app requires a path to Xello.app."; exit 2; }
      APP_PATH="$2"
      shift 2
      ;;
    --app=*)
      APP_PATH="${1#*=}"
      shift
      ;;
    --cli)
      [[ $# -ge 2 && -n "$2" ]] || { log_err "--cli requires a path to xello-cli."; exit 2; }
      CLI_PATH="$2"
      shift 2
      ;;
    --cli=*)
      CLI_PATH="${1#*=}"
      shift
      ;;
    --title)
      [[ $# -ge 2 && -n "$2" ]] || { log_err "--title requires a file or directory path."; exit 2; }
      TITLE_PATH="$2"
      shift 2
      ;;
    --title=*)
      TITLE_PATH="${1#*=}"
      shift
      ;;
    --out-dir)
      [[ $# -ge 2 && -n "$2" ]] || { log_err "--out-dir requires a directory path."; exit 2; }
      OUT_DIR="$2"
      shift 2
      ;;
    --out-dir=*)
      OUT_DIR="${1#*=}"
      shift
      ;;
    --cycles)
      [[ $# -ge 2 && -n "$2" ]] || { log_err "--cycles requires a positive integer."; exit 2; }
      CYCLES="$2"
      shift 2
      ;;
    --cycles=*)
      CYCLES="${1#*=}"
      shift
      ;;
    --active-seconds)
      [[ $# -ge 2 && -n "$2" ]] || { log_err "--active-seconds requires a positive number."; exit 2; }
      ACTIVE_SECONDS="$2"
      shift 2
      ;;
    --active-seconds=*)
      ACTIVE_SECONDS="${1#*=}"
      shift
      ;;
    --max-rss-mib)
      [[ $# -ge 2 && -n "$2" ]] || { log_err "--max-rss-mib requires a positive integer."; exit 2; }
      MAX_RSS_MIB="$2"
      shift 2
      ;;
    --max-rss-mib=*)
      MAX_RSS_MIB="${1#*=}"
      shift
      ;;
    --cold-launch-budget-ms)
      [[ $# -ge 2 && -n "$2" ]] || { log_err "--cold-launch-budget-ms requires a positive integer."; exit 2; }
      COLD_LAUNCH_BUDGET_MS="$2"
      shift 2
      ;;
    --cold-launch-budget-ms=*)
      COLD_LAUNCH_BUDGET_MS="${1#*=}"
      shift
      ;;
    --gpu)
      [[ $# -ge 2 && -n "$2" ]] || { log_err "--gpu requires 'metal4' or 'null'."; exit 2; }
      GPU_BACKEND="$2"
      shift 2
      ;;
    --gpu=*)
      GPU_BACKEND="${1#*=}"
      shift
      ;;
    --audio)
      [[ $# -ge 2 && -n "$2" ]] || { log_err "--audio requires 'auhal' or 'null'."; exit 2; }
      AUDIO_BACKEND="$2"
      shift 2
      ;;
    --audio=*)
      AUDIO_BACKEND="${1#*=}"
      shift
      ;;
    --suppress-system-settings-ui)
      SUPPRESS_SYS_SETTINGS=1
      shift
      ;;
    --no-suppress-system-settings-ui)
      SUPPRESS_SYS_SETTINGS=0
      shift
      ;;
    --mute)
      MUTE_AUDIO=1
      shift
      ;;
    --no-mute)
      MUTE_AUDIO=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      log_err "Unknown option: $1"
      usage >&2
      exit 2
      ;;
  esac
done

# Validate scalar CLI options cleanly.
if [[ "${MODE}" != "gui" && "${MODE}" != "cli" ]]; then
  log_err "Invalid --mode '${MODE}' (expected 'gui' or 'cli')."
  exit 2
fi
if [[ ! "${CYCLES}" =~ ^[1-9][0-9]*$ ]]; then
  log_err "Invalid --cycles '${CYCLES}' (expected positive integer >= 1)."
  exit 2
fi
if [[ ! "${ACTIVE_SECONDS}" =~ ^[0-9]+([.][0-9]+)?$ ]] || [[ "${ACTIVE_SECONDS}" == "0" ]]; then
  log_err "Invalid --active-seconds '${ACTIVE_SECONDS}' (expected positive number)."
  exit 2
fi
if [[ ! "${MAX_RSS_MIB}" =~ ^[1-9][0-9]*$ ]]; then
  log_err "Invalid --max-rss-mib '${MAX_RSS_MIB}' (expected positive integer)."
  exit 2
fi
if [[ ! "${COLD_LAUNCH_BUDGET_MS}" =~ ^[1-9][0-9]*$ ]]; then
  log_err "Invalid --cold-launch-budget-ms '${COLD_LAUNCH_BUDGET_MS}' (expected positive integer)."
  exit 2
fi
if [[ "${GPU_BACKEND}" != "metal4" && "${GPU_BACKEND}" != "null" ]]; then
  log_err "Invalid --gpu '${GPU_BACKEND}' (expected 'metal4' or 'null')."
  exit 2
fi
if [[ "${AUDIO_BACKEND}" != "auhal" && "${AUDIO_BACKEND}" != "null" ]]; then
  log_err "Invalid --audio '${AUDIO_BACKEND}' (expected 'auhal' or 'null')."
  exit 2
fi

abs_path() {
  python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1"
}

if [[ -n "${APP_PATH}" ]]; then
  APP_PATH="$(abs_path "${APP_PATH}")"
fi
if [[ -n "${CLI_PATH}" ]]; then
  CLI_PATH="$(abs_path "${CLI_PATH}")"
elif [[ "${MODE}" == "cli" ]]; then
  if [[ -x "${REPO_ROOT}/build/macos-arm64-profile/bin/xello-cli" ]]; then
    CLI_PATH="${REPO_ROOT}/build/macos-arm64-profile/bin/xello-cli"
  elif [[ -x "${REPO_ROOT}/build/macos-arm64-debug/bin/xello-cli" ]]; then
    CLI_PATH="${REPO_ROOT}/build/macos-arm64-debug/bin/xello-cli"
  else
    CLI_PATH="${REPO_ROOT}/build/macos-arm64-profile/bin/xello-cli"
  fi
fi
if [[ -n "${TITLE_PATH}" ]]; then
  TITLE_PATH="$(abs_path "${TITLE_PATH}")"
fi
OUT_DIR="$(abs_path "${OUT_DIR}")"

# Clean-room ephemeral looping PPC64 XEX2 fixture (TitleID 584D0009, VdSwap 0x025B),
# written strictly in /tmp with mode 0444 so games/ and SystemUpdate/ are never touched.
create_synthetic_xex_fixture() {
  local out_dir="$1"
  local out_file="${out_dir}/synthetic_loop.xex"

  python3 - "${out_file}" <<'PYEOF'
import os
import struct
import sys

out_path = sys.argv[1]


def align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def ppc_addi(rd: int, ra: int, simm: int) -> int:
    return (14 << 26) | ((rd & 31) << 21) | ((ra & 31) << 16) | (simm & 0xFFFF)


def ppc_mflr(rd: int) -> int:
    return (31 << 26) | ((rd & 31) << 21) | (8 << 16) | (339 << 1)


def ppc_b(pc: int, target: int) -> int:
    return (18 << 26) | ((target - pc) & 0x03FFFFFC)


def ppc_bl(pc: int, target: int) -> int:
    return (18 << 26) | ((target - pc) & 0x03FFFFFC) | 1


def ppc_cmpwi(ra: int, simm: int) -> int:
    return (11 << 26) | ((ra & 31) << 16) | (simm & 0xFFFF)


def ppc_bne(pc: int, target: int) -> int:
    return (16 << 26) | (4 << 21) | (2 << 16) | ((target - pc) & 0xFFFC)


PPC_BLR = 0x4E800020
IMG_BASE = 0x82000000
IMG_SIZE = 0x6000
MAIN_RVA = 0x1000
HELPER_RVA = 0x1200
THUNK_RVA = 0x2000
IAT_RVA = 0x3000
MAIN_VA = IMG_BASE + MAIN_RVA
HELPER_VA = IMG_BASE + HELPER_RVA
VD_SWAP_THUNK_VA = IMG_BASE + THUNK_RVA
IAT_VA = IMG_BASE + IAT_RVA
TITLE_ID = 0x584D0009
MEDIA_ID = 0x09090909
VD_SWAP_ORD = 0x025B

pe = bytearray(IMG_SIZE)
struct.pack_into("<H", pe, 0x00, 0x5A4D)
pe_off = 0x80
struct.pack_into("<I", pe, 0x3C, pe_off)
struct.pack_into("<I", pe, pe_off, 0x00004550)
struct.pack_into("<H", pe, pe_off + 4, 0x01F2)
struct.pack_into("<H", pe, pe_off + 6, 4)
struct.pack_into("<H", pe, pe_off + 20, 0xE0)
struct.pack_into("<H", pe, pe_off + 22, 0x0102)

opt_off = pe_off + 24
struct.pack_into("<H", pe, opt_off + 0, 0x010B)
struct.pack_into("<I", pe, opt_off + 16, MAIN_RVA)
struct.pack_into("<I", pe, opt_off + 28, IMG_BASE)
struct.pack_into("<I", pe, opt_off + 56, IMG_SIZE)
struct.pack_into("<I", pe, opt_off + 92, 16)
struct.pack_into("<II", pe, opt_off + 96 + (3 * 8), 0x5000, 16)

sections = [
    (b".text", 0x1000, 0x2000, 0x60000020),
    (b".rdata", 0x3000, 0x1000, 0x40000040),
    (b".data", 0x4000, 0x1000, 0xC0000040),
    (b".pdata", 0x5000, 0x1000, 0x40000040),
]
for idx, (name, va, sz, chars) in enumerate(sections):
    s_off = opt_off + 0xE0 + idx * 40
    pe[s_off : s_off + len(name)] = name
    struct.pack_into("<IIII", pe, s_off + 8, sz, va, sz, va)
    struct.pack_into("<I", pe, s_off + 36, chars)

helper_words = [ppc_addi(9, 0, 1000)]
spin_pc = HELPER_VA + len(helper_words) * 4
helper_words.append(ppc_addi(9, 9, -1))
helper_words.append(ppc_cmpwi(9, 0))
helper_words.append(ppc_bne(HELPER_VA + len(helper_words) * 4, spin_pc))
helper_words.append(PPC_BLR)
for i, word in enumerate(helper_words):
    struct.pack_into(">I", pe, HELPER_RVA + i * 4, word)

main_words = [ppc_mflr(20)]
loop_pc = MAIN_VA + len(main_words) * 4
main_words.extend(
    [
        ppc_addi(3, 0, 0),
        ppc_addi(4, 0, 0),
        ppc_addi(5, 0, 0),
        ppc_addi(6, 0, 0),
    ]
)
main_words.append(ppc_bl(MAIN_VA + len(main_words) * 4, VD_SWAP_THUNK_VA))
main_words.append(ppc_bl(MAIN_VA + len(main_words) * 4, HELPER_VA))
main_words.append(ppc_b(MAIN_VA + len(main_words) * 4, loop_pc))
for i, word in enumerate(main_words):
    struct.pack_into(">I", pe, MAIN_RVA + i * 4, word)

for idx, (va, cnt) in enumerate([(MAIN_VA, len(main_words)), (HELPER_VA, len(helper_words))]):
    packed = 1 | ((cnt & 0x3FFFFF) << 8) | (1 << 30)
    struct.pack_into(">II", pe, 0x5000 + idx * 8, va, packed)

struct.pack_into(">I", pe, IAT_RVA, (0x00 << 24) | VD_SWAP_ORD)
struct.pack_into(">I", pe, THUNK_RVA, (0x01 << 24) | VD_SWAP_ORD)

opt_count = 7
hdr = bytearray(24 + opt_count * 8)
opts = []


def append_zeros(n: int) -> int:
    off = len(hdr)
    hdr.extend(b"\x00" * n)
    return off


def align_hdr(align: int) -> None:
    pad = align_up(len(hdr), align) - len(hdr)
    if pad:
        hdr.extend(b"\x00" * pad)


align_hdr(4)
fmt_off = append_zeros(8)
struct.pack_into(">IHH", hdr, fmt_off, 8, 0, 0)
opts.append((0x000003FF, fmt_off))

opts.append((0x00010100, MAIN_VA))
opts.append((0x00010201, IMG_BASE))
opts.append((0x00020200, 0x10000))

align_hdr(4)
exec_off = append_zeros(24)
struct.pack_into(">IIIIBBBB I", hdr, exec_off, MEDIA_ID, 0, 0, TITLE_ID, 0, 0, 1, 1, 0)
opts.append((0x00040006, exec_off))

align_hdr(4)
pe_name = b"mem_cert_synthetic.exe"
pe_name_sz = align_up(4 + len(pe_name) + 1, 4)
pe_name_off = append_zeros(pe_name_sz)
struct.pack_into(">I", hdr, pe_name_off, pe_name_sz)
hdr[pe_name_off + 4 : pe_name_off + 4 + len(pe_name)] = pe_name
opts.append((0x000183FF, pe_name_off))

align_hdr(4)
lib_name = b"xboxkrnl.exe"
str_tbl_sz = align_up(len(lib_name) + 1, 4)
ver_raw = (2 << 28) | (17559 << 8)
entry_sz = 0x28 + (2 * 4)
imp_total = 12 + str_tbl_sz + entry_sz
imp_off = append_zeros(imp_total)
struct.pack_into(">III", hdr, imp_off, imp_total, str_tbl_sz, 1)
hdr[imp_off + 12 : imp_off + 12 + len(lib_name) + 1] = lib_name + b"\x00"
lib_off = imp_off + 12 + str_tbl_sz
struct.pack_into(">I", hdr, lib_off + 0x00, entry_sz)
struct.pack_into(">III", hdr, lib_off + 0x18, 0, ver_raw, ver_raw)
struct.pack_into(">HH", hdr, lib_off + 0x24, 0, 2)
struct.pack_into(">II", hdr, lib_off + 0x28, IAT_VA, VD_SWAP_THUNK_VA)
opts.append((0x000103FF, imp_off))

align_hdr(16)
sec_off = append_zeros(0x184)
struct.pack_into(">II", hdr, sec_off + 0x000, 0x184, IMG_SIZE)
struct.pack_into(">I", hdr, sec_off + 0x110, IMG_BASE)
struct.pack_into(">I", hdr, sec_off + 0x128, 1)

align_hdr(16)
pe_data_off = len(hdr)

struct.pack_into(">IIIIII", hdr, 0, 0x58455832, 0x00000001, pe_data_off, 0, sec_off, len(opts))
for idx, (k, v) in enumerate(opts):
    struct.pack_into(">II", hdr, 24 + idx * 8, k, v)

payload = bytes(hdr) + bytes(pe)
with open(out_path, "wb") as f:
    f.write(payload)

os.chmod(out_path, 0o444)
PYEOF
  printf '%s\n' "${out_file}"
}

# Deterministic EXIT/INT/TERM cleanup trap: tears down any live app, virtual display,
# cua-driver session, and ephemeral /tmp staging directory.
# shellcheck disable=SC2329
cleanup() {
  local exit_code=$?
  if [[ ${CLEANUP_DONE} -eq 1 ]]; then
    return 0
  fi
  CLEANUP_DONE=1
  set +e

  if [[ -z "${APP_PID}" && -n "${PID_STATE_FILE}" && -f "${PID_STATE_FILE}" ]]; then
    local live_state=""
    live_state="$(python3 -c 'import json, sys; d=json.load(open(sys.argv[1])); print(d.get("pid") or "", d.get("main_window_id") or "")' "${PID_STATE_FILE}" 2>/dev/null || true)"
    read -r APP_PID MAIN_WINDOW_ID <<< "${live_state}" || true
  fi

  if [[ -n "${APP_PID}" ]]; then
    if kill -0 "${APP_PID}" >/dev/null 2>&1; then
      log_info "Cleanup: stopping process pid=${APP_PID}..."
      if [[ "${MODE}" == "gui" && ${CUA_SESSION_STARTED} -eq 1 ]]; then
        if [[ -n "${MAIN_WINDOW_ID}" ]]; then
          cua-driver call hotkey "{\"target\":{\"kind\":\"window\",\"pid\":${APP_PID},\"window_id\":${MAIN_WINDOW_ID}},\"keys\":[\"cmd\",\"q\"],\"session\":\"${SESSION_ID}\"}" >/dev/null 2>&1 || true
        else
          cua-driver call hotkey "{\"pid\":${APP_PID},\"keys\":[\"cmd\",\"q\"],\"session\":\"${SESSION_ID}\"}" >/dev/null 2>&1 || true
        fi
        sleep 1
      fi
      if kill -0 "${APP_PID}" >/dev/null 2>&1; then
        kill -TERM "${APP_PID}" >/dev/null 2>&1 || true
        sleep 1
      fi
      if kill -0 "${APP_PID}" >/dev/null 2>&1; then
        log_warn "Cleanup: pid=${APP_PID} still running; escalating to SIGKILL."
        kill -KILL "${APP_PID}" >/dev/null 2>&1 || true
      fi
    fi
    APP_PID=""
    MAIN_WINDOW_ID=""
  fi

  if [[ -n "${VIRTUAL_DISPLAY_ID}" ]]; then
    log_info "Cleanup: removing virtual agent_display (display_id=${VIRTUAL_DISPLAY_ID})..."
    cua-driver call agent_display "{\"action\":\"remove\",\"display_id\":${VIRTUAL_DISPLAY_ID},\"session\":\"${SESSION_ID}\"}" >/dev/null 2>&1 || true
    VIRTUAL_DISPLAY_ID=""
  fi

  if [[ ${CUA_SESSION_STARTED} -eq 1 ]]; then
    log_info "Cleanup: ending cua-driver session (${SESSION_ID})..."
    cua-driver call end_session "{\"session\":\"${SESSION_ID}\"}" >/dev/null 2>&1 || true
    CUA_SESSION_STARTED=0
  fi

  if [[ -n "${CUA_DAEMON_PID}" ]]; then
    if kill -0 "${CUA_DAEMON_PID}" >/dev/null 2>&1; then
      log_info "Cleanup: stopping ephemeral cua-driver daemon (pid=${CUA_DAEMON_PID})..."
      kill -TERM "${CUA_DAEMON_PID}" >/dev/null 2>&1 || true
      sleep 0.5
      kill -KILL "${CUA_DAEMON_PID}" >/dev/null 2>&1 || true
    fi
    CUA_DAEMON_PID=""
  fi

  if [[ -n "${WORK_TMP_DIR}" && "${WORK_TMP_DIR}" == /tmp/xello_mem_cert_* && -d "${WORK_TMP_DIR}" ]]; then
    log_info "Cleanup: removing ephemeral staging dir (${WORK_TMP_DIR})..."
    chmod -R u+w "${WORK_TMP_DIR}" >/dev/null 2>&1 || true
    rm -rf "${WORK_TMP_DIR}" >/dev/null 2>&1 || true
    WORK_TMP_DIR=""
  fi

  return "${exit_code}"
}

trap cleanup EXIT INT TERM

# Resolve and validate bundle/CLI/title target paths.
APP_EXEC_PATH=""
validate_targets() {
  local strict="$1" # 1 in live mode, 0 in dry-run when optional path omitted

  if ! command -v python3 >/dev/null 2>&1; then
    log_err "Required tool 'python3' not found on PATH."
    exit 1
  fi
  if [[ ! -x /usr/bin/leaks ]] && ! command -v leaks >/dev/null 2>&1; then
    log_err "Required macOS tool 'leaks' not found."
    exit 1
  fi
  if ! command -v ps >/dev/null 2>&1; then
    log_err "Required system tool 'ps' not found."
    exit 1
  fi

  if [[ "${MODE}" == "gui" ]]; then
    if ! command -v cua-driver >/dev/null 2>&1; then
      if [[ "${strict}" -eq 1 ]]; then
        log_err "cua-driver binary not found on PATH (required for live --mode=gui)."
        exit 1
      else
        log_warn "cua-driver not found on PATH (required for live --mode=gui; --mode=cli does not need cua-driver)."
      fi
    fi

    if [[ -n "${APP_PATH}" ]]; then
      if [[ ! -d "${APP_PATH}" || ! -f "${APP_PATH}/Contents/Info.plist" ]]; then
        log_err "Invalid --app bundle (missing Contents/Info.plist): ${APP_PATH}"
        exit 2
      fi
      local exec_name
      exec_name="$(python3 -c 'import pathlib, plistlib, sys; d=plistlib.loads(pathlib.Path(sys.argv[1]).read_bytes()); print(d.get("CFBundleExecutable", ""))' "${APP_PATH}/Contents/Info.plist" 2>/dev/null || true)"
      if [[ -z "${exec_name}" || ! -x "${APP_PATH}/Contents/MacOS/${exec_name}" ]]; then
        log_err "App bundle missing executable Contents/MacOS/${exec_name:-<unknown>}: ${APP_PATH}"
        exit 2
      fi
      APP_EXEC_PATH="${APP_PATH}/Contents/MacOS/${exec_name}"
    elif [[ "${strict}" -eq 1 ]]; then
      log_err "Live --mode=gui requires --app <path-to-Profile-Xello.app>."
      exit 2
    fi
  else
    if [[ -n "${CLI_PATH}" && -x "${CLI_PATH}" ]]; then
      : # Valid executable CLI target
    elif [[ "${strict}" -eq 1 ]]; then
      log_err "Live --mode=cli requires an executable --cli <Profile_xello-cli> (not found at: ${CLI_PATH})."
      exit 2
    else
      log_warn "Target xello-cli not yet built at ${CLI_PATH} (pass --cli <path> or build Profile preset before live run)."
    fi
  fi

  if [[ -n "${TITLE_PATH}" && ! -e "${TITLE_PATH}" ]]; then
    log_err "Provided --title path does not exist: ${TITLE_PATH}"
    exit 2
  fi
}

# ------------------------------------------------------------------------------
# Dry-Run Mode: Validate dependencies, flags, targets, synthetic XEX2, and plan
# ------------------------------------------------------------------------------
if [[ ${DRY_RUN} -eq 1 ]]; then
  log_info "Mode: DRY-RUN (mode=${MODE}; no process launch, no virtual display, no writes to ${OUT_DIR})"
  validate_targets 0

  LEAKS_BIN="$(command -v leaks || echo /usr/bin/leaks)"
  CUA_BIN="$(command -v cua-driver 2>/dev/null || true)"
  CUA_VER=""
  if [[ -n "${CUA_BIN}" ]]; then
    CUA_VER="$(cua-driver --version 2>/dev/null | head -n 1 || true)"
  fi

  log_info "Dependencies verified:"
  log_info "  leaks      : ${LEAKS_BIN}"
  log_info "  ps         : $(command -v ps)"
  log_info "  python3    : $(command -v python3)"
  if [[ -n "${CUA_BIN}" ]]; then
    log_info "  cua-driver : ${CUA_BIN} (${CUA_VER})"
  else
    log_info "  cua-driver : <not on PATH>"
  fi

  if [[ -z "${TITLE_PATH}" ]]; then
    WORK_TMP_DIR="$(mktemp -d /tmp/xello_mem_cert_dryrun_XXXXXX)"
    SYNTH_XEX="$(create_synthetic_xex_fixture "${WORK_TMP_DIR}")"
    python3 - "${SYNTH_XEX}" <<'PYEOF'
import os
import stat
import struct
import sys

path = sys.argv[1]
data = open(path, "rb").read()
mode = stat.S_IMODE(os.stat(path).st_mode)
assert mode == 0o444, f"Expected mode 0444, got {oct(mode)}"
magic, _, pe_off, _, _, hdr_cnt = struct.unpack_from(">IIIIII", data, 0)
assert magic == 0x58455832, f"Bad XEX2 magic: {hex(magic)}"
assert hdr_cnt == 7, f"Expected 7 optional headers, got {hdr_cnt}"
assert data[pe_off : pe_off + 2] == b"MZ", "Missing MZ header"
print(f"[mem-cert] Verified clean-room synthetic XEX2 fixture ({len(data)} bytes, mode=0o444, TitleID=584D0009).")
PYEOF
  else
    log_info "Target --title (read-only): ${TITLE_PATH}"
  fi

  python3 - \
    "${MODE}" \
    "${APP_PATH}" \
    "${CLI_PATH}" \
    "${TITLE_PATH}" \
    "${OUT_DIR}" \
    "${CYCLES}" \
    "${ACTIVE_SECONDS}" \
    "${MAX_RSS_MIB}" \
    "${COLD_LAUNCH_BUDGET_MS}" \
    "${GPU_BACKEND}" \
    "${AUDIO_BACKEND}" \
    "${SUPPRESS_SYS_SETTINGS}" \
    "${MUTE_AUDIO}" <<'PYEOF'
import json
import sys

(
    mode,
    app_path,
    cli_path,
    title_path,
    out_dir,
    cycles,
    active_s,
    max_rss_mib,
    cold_budget_ms,
    gpu_backend,
    audio_backend,
    suppress_sys,
    mute_audio,
) = sys.argv[1:14]

cycles_i = int(cycles)
plan_preview = {
    "schema_version": "1.0",
    "suite": "xello-5cycle-memory-certification",
    "dry_run": True,
    "mode": mode,
    "target": {
        "app_path": app_path or None,
        "cli_path": cli_path or None,
        "title_path": title_path or "<ephemeral /tmp/xello_mem_cert_*/synthetic_loop.xex>",
        "gpu_backend": gpu_backend if mode == "cli" else "metal4",
        "audio_backend": audio_backend if mode == "cli" else "auhal",
    },
    "environment": {
        "MallocStackLogging": "1",
        "XELLO_SUPPRESS_SYSTEM_SETTINGS_UI": "1" if suppress_sys == "1" else None,
        "mute_audio": mute_audio == "1",
    },
    "gates": {
        "cycles": cycles_i,
        "active_seconds_per_cycle": float(active_s),
        "cold_launch_budget_ms": int(cold_budget_ms),
        "peak_rss_ceiling_mib": int(max_rss_mib),
        "peak_rss_ceiling_gib": round(int(max_rss_mib) / 1024.0, 3),
        "leaked_bytes_ceiling": 0,
        "games_and_system_update_untouched": True,
    },
    "planned_artifacts": {
        "out_dir": out_dir,
        "report_json": f"{out_dir}/memory_cert_report.json",
        "memgraphs": [f"{out_dir}/cycle0_idle.memgraph"]
        + [f"{out_dir}/cycle{i}.memgraph" for i in range(1, cycles_i + 1)],
    },
}
print("[mem-cert] Planned certification configuration (JSON):")
print(json.dumps(plan_preview, indent=2))
PYEOF

  log_info "DRY-RUN PASSED."
  exit 0
fi

# ------------------------------------------------------------------------------
# Live Certification Mode (GUI or CLI)
# ------------------------------------------------------------------------------
validate_targets 1
mkdir -p "${OUT_DIR}"

WORK_TMP_DIR="$(mktemp -d /tmp/xello_mem_cert_XXXXXX)"
STAGED_LIB_DIR="${WORK_TMP_DIR}/staged_library"
PID_STATE_FILE="${WORK_TMP_DIR}/live_state.json"
mkdir -p "${STAGED_LIB_DIR}"

# Prepare read-only title source (NEVER mutates games/ or SystemUpdate/).
if [[ -z "${TITLE_PATH}" ]]; then
  EFFECTIVE_TITLE_PATH="$(create_synthetic_xex_fixture "${STAGED_LIB_DIR}")"
  TITLE_IS_SYNTHETIC=1
  log_info "Prepared ephemeral read-only synthetic XEX2 fixture: ${EFFECTIVE_TITLE_PATH}"
else
  EFFECTIVE_TITLE_PATH="${TITLE_PATH}"
  TITLE_IS_SYNTHETIC=0
  TITLE_BASENAME="$(basename "${TITLE_PATH}")"
  if [[ -f "${TITLE_PATH}" && "${TITLE_BASENAME}" == "default.xex" ]]; then
    # Extracted folder game: symlink parent folder so GameLibraryScanner indexes sibling assets read-only.
    ln -s "$(dirname "${TITLE_PATH}")" "${STAGED_LIB_DIR}/title_root"
  else
    ln -s "${TITLE_PATH}" "${STAGED_LIB_DIR}/${TITLE_BASENAME}"
  fi
  log_info "Staged read-only symlink to --title (${TITLE_PATH}) in ${STAGED_LIB_DIR} (zero corpus mutation)."
fi

REPORT_PATH="${OUT_DIR}/memory_cert_report.json"

# ------------------------------------------------------------------------------
# Live Mode Branch A: CLI Headless 5-Cycle Fallback (--mode=cli)
# ------------------------------------------------------------------------------
if [[ "${MODE}" == "cli" ]]; then
  log_info "Running live CLI 5-cycle certification (--cli=${CLI_PATH}, --gpu=${GPU_BACKEND}, --audio=${AUDIO_BACKEND})..."
  set +e
  python3 - \
    "${CLI_PATH}" \
    "${EFFECTIVE_TITLE_PATH}" \
    "${TITLE_IS_SYNTHETIC}" \
    "${OUT_DIR}" \
    "${REPORT_PATH}" \
    "${CYCLES}" \
    "${ACTIVE_SECONDS}" \
    "${MAX_RSS_MIB}" \
    "${COLD_LAUNCH_BUDGET_MS}" \
    "${GPU_BACKEND}" \
    "${AUDIO_BACKEND}" \
    "${SUPPRESS_SYS_SETTINGS}" \
    "${MUTE_AUDIO}" <<'PYEOF'
import datetime
import json
import os
import re
import subprocess
import sys
import time

(
    cli_path,
    title_path,
    title_is_synthetic,
    out_dir,
    report_path,
    cycles_s,
    active_s_str,
    max_rss_mib_s,
    cold_budget_ms_s,
    gpu_backend,
    audio_backend,
    suppress_sys_s,
    mute_audio_s,
) = sys.argv[1:14]

cycles = int(cycles_s)
active_seconds = float(active_s_str)
active_ms = max(250, int(active_seconds * 1000))
max_rss_mib = float(max_rss_mib_s)
cold_budget_ms = float(cold_budget_ms_s)
suppress_sys = suppress_sys_s == "1"
mute_audio = mute_audio_s == "1"

LEAKS_RE = re.compile(r"(\d+)\s+leaks?\s+for\s+(\d+)\s+total\s+leaked\s+bytes", re.I)


def make_env(malloc_logging: bool) -> dict:
    env = dict(os.environ)
    if suppress_sys:
        env["XELLO_SUPPRESS_SYSTEM_SETTINGS_UI"] = "1"
    if malloc_logging:
        env["MallocStackLogging"] = "1"
    else:
        env.pop("MallocStackLogging", None)
    return env


def sample_tree_rss_kib(parent_pid: int) -> int:
    """Return max RSS (KiB) of any direct child (or parent itself) via ps."""
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid=,ppid=,rss="], text=True, stderr=subprocess.DEVNULL
        )
    except Exception:
        return 0
    child_rss = 0
    self_rss = 0
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        try:
            p, pp, rss = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        if pp == parent_pid:
            child_rss = max(child_rss, rss)
        elif p == parent_pid:
            self_rss = rss
    return child_rss if child_rss > 0 else self_rss


def parse_leaks_text(text: str):
    m = LEAKS_RE.search(text)
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2))


def run_leaks_at_exit_cycle(label: str, memgraph_path: str, leaks_txt_path: str, cmd: list) -> dict:
    if os.path.exists(memgraph_path):
        os.remove(memgraph_path)
    full_cmd = [
        "/usr/bin/leaks",
        f"--outputGraph={memgraph_path}",
        "--atExit",
        "--",
    ] + cmd
    t0 = time.monotonic()
    proc = subprocess.Popen(
        full_cmd,
        env=make_env(malloc_logging=True),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    peak_kib = 0
    while proc.poll() is None:
        peak_kib = max(peak_kib, sample_tree_rss_kib(proc.pid))
        time.sleep(0.1)
    stdout_text, _ = proc.communicate()
    duration_ms = int((time.monotonic() - t0) * 1000)
    leaks_rc = proc.returncode

    memgraph_exists = os.path.isfile(memgraph_path) and os.path.getsize(memgraph_path) > 0
    no_content_summary = stdout_text
    if memgraph_exists:
        nc = subprocess.run(
            ["/usr/bin/leaks", "--noContent", memgraph_path],
            capture_output=True,
            text=True,
            check=False,
        )
        combined_nc = (nc.stdout or "") + ("\n" + nc.stderr if nc.stderr else "")
        if LEAKS_RE.search(combined_nc):
            no_content_summary = combined_nc

    with open(leaks_txt_path, "w", encoding="utf-8") as f:
        f.write(no_content_summary)

    leaked_count, leaked_bytes = parse_leaks_text(no_content_summary)
    if leaked_count is None:
        leaked_count, leaked_bytes = parse_leaks_text(stdout_text)

    capture_ok = memgraph_exists and (leaked_count is not None) and (leaks_rc in (0, 1))
    passed = capture_ok and leaked_count == 0 and leaked_bytes == 0 and (peak_kib / 1024.0) <= max_rss_mib
    result = {
        "label": label,
        "status": "passed" if passed else "failed",
        "duration_ms": duration_ms,
        "peak_rss_kib": peak_kib,
        "peak_rss_mib": round(peak_kib / 1024.0, 2),
        "memgraph_path": memgraph_path,
        "memgraph_bytes": os.path.getsize(memgraph_path) if memgraph_exists else 0,
        "leaks_summary_path": leaks_txt_path,
        "leaks_returncode": leaks_rc,
        "leaks_capture_ok": capture_ok,
        "leaked_objects": leaked_count,
        "leaked_bytes": leaked_bytes,
    }
    print(
        f"[mem-cert] CLI {label}: {result['status'].upper()} "
        f"(peak_rss={result['peak_rss_mib']} MiB, leaks={leaked_count}, "
        f"leaked_bytes={leaked_bytes}, memgraph={result['memgraph_bytes']} B)"
    )
    return result


# Stage A: Cold-launch timing check (without MallocStackLogging overhead).
t0_cold = time.monotonic()
cold_proc = subprocess.run(
    [cli_path, "--host-info"],
    env=make_env(malloc_logging=False),
    capture_output=True,
    text=True,
    check=False,
)
cold_ms = round((time.monotonic() - t0_cold) * 1000.0, 2)
cold_launch = {
    "target_budget_ms": cold_budget_ms,
    "measured_ms": cold_ms,
    "returncode": cold_proc.returncode,
    "passed": (cold_proc.returncode == 0) and (cold_ms < cold_budget_ms),
}
print("[mem-cert] Cold-launch metrics (JSON):")
print(json.dumps(cold_launch, indent=2))

# Stage B: Cycle 0 baseline + Cycles 1..N full Metal 4.1 + AUHAL boot/run/teardown.
cycle_records = []
cycle0 = run_leaks_at_exit_cycle(
    "cycle0_idle",
    os.path.join(out_dir, "cycle0_idle.memgraph"),
    os.path.join(out_dir, "cycle0_idle_leaks.txt"),
    [cli_path, "--host-info"],
)
cycle_records.append(cycle0)

for i in range(1, cycles + 1):
    cli_report = os.path.join(out_dir, f"cycle{i}_cli_report.json")
    run_cmd = [
        cli_path,
        "run",
        f"--gpu={gpu_backend}",
        f"--audio={audio_backend}",
        "--timeout-ms",
        str(active_ms),
        "--report-json",
        cli_report,
    ]
    if mute_audio:
        run_cmd.append("--apu.mute=true")
    run_cmd.append(title_path)
    rec = run_leaks_at_exit_cycle(
        f"cycle{i}",
        os.path.join(out_dir, f"cycle{i}.memgraph"),
        os.path.join(out_dir, f"cycle{i}_leaks.txt"),
        run_cmd,
    )
    cli_ok = False
    if os.path.isfile(cli_report):
        rec["cli_report_path"] = cli_report
        try:
            with open(cli_report, "r", encoding="utf-8") as rf:
                cli_data = json.load(rf)
            cli_ok = bool(cli_data.get("ok") is True)
            rec["cli_report_ok"] = cli_ok
            rec["cli_swaps"] = cli_data.get("swaps")
            rec["cli_error"] = cli_data.get("error")
        except Exception as exc:
            rec["cli_report_ok"] = False
            rec["cli_error"] = f"Failed to parse CLI report: {exc}"
    else:
        rec["cli_report_path"] = None
        rec["cli_report_ok"] = False
        rec["cli_error"] = "xello-cli did not write --report-json (boot or Metal/AUHAL init failed)"
    if not cli_ok:
        rec["status"] = "failed"
    cycle_records.append(rec)

peak_rss_kib = max((r["peak_rss_kib"] for r in cycle_records), default=0)
peak_rss_mib = round(peak_rss_kib / 1024.0, 2)
peak_rss_gib = round(peak_rss_mib / 1024.0, 3)
all_captures_ok = all(r["leaks_capture_ok"] for r in cycle_records)
total_leaked_objects = sum((r["leaked_objects"] or 0) for r in cycle_records)
total_leaked_bytes = sum((r["leaked_bytes"] or 0) for r in cycle_records)
rss_gate_passed = peak_rss_mib <= max_rss_mib
leaks_gate_passed = all_captures_ok and total_leaked_objects == 0 and total_leaked_bytes == 0
all_cycles_passed = all(r["status"] == "passed" for r in cycle_records)
overall_passed = bool(
    cold_launch["passed"] and all_cycles_passed and rss_gate_passed and leaks_gate_passed
)

report = {
    "schema_version": "1.0",
    "suite": "xello-5cycle-memory-certification",
    "mode": "cli",
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "target": {
        "cli_path": cli_path,
        "title_path": title_path,
        "title_is_synthetic": title_is_synthetic == "1",
        "gpu_backend": gpu_backend,
        "audio_backend": audio_backend,
    },
    "hygiene": {
        "games_dir_untouched": True,
        "system_update_dir_untouched": True,
        "malloc_stack_logging": True,
    },
    "cold_launch": cold_launch,
    "gates": {
        "peak_rss_ceiling_mib": max_rss_mib,
        "peak_rss_ceiling_gib": round(max_rss_mib / 1024.0, 3),
        "peak_rss_kib": peak_rss_kib,
        "peak_rss_mib": peak_rss_mib,
        "peak_rss_gib": peak_rss_gib,
        "rss_gate_passed": rss_gate_passed,
        "all_leaks_captures_ok": all_captures_ok,
        "total_leaked_objects": total_leaked_objects,
        "total_leaked_bytes": total_leaked_bytes,
        "leaks_gate_passed": leaks_gate_passed,
        "cold_launch_gate_passed": cold_launch["passed"],
    },
    "memgraphs": [r["memgraph_path"] for r in cycle_records],
    "cycles": cycle_records,
    "status": "passed" if overall_passed else "failed",
}

with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
    f.write("\n")

sys.exit(0 if overall_passed else 1)
PYEOF
  CERT_RC=$?
  set -e
  log_info "Structured memory certification report written to ${REPORT_PATH}"
  if [[ ${CERT_RC} -eq 0 ]]; then
    log_info "CLI 5-CYCLE MEMORY CERTIFICATION PASSED."
  else
    log_err "CLI 5-cycle memory certification FAILED (exit=${CERT_RC}). Inspect ${REPORT_PATH}."
  fi
  exit "${CERT_RC}"
fi

# ------------------------------------------------------------------------------
# Live Mode Branch B: GUI Profile Xello.app 5-Cycle Certification (--mode=gui)
# ------------------------------------------------------------------------------
extract_json_from_stdin() {
  python3 - <<'PYEOF'
import json
import sys

raw = sys.stdin.read()
dec = json.JSONDecoder()
for idx, ch in enumerate(raw):
    if ch in "{[":
        try:
            obj, _ = dec.raw_decode(raw[idx:])
            print(json.dumps(obj))
            sys.exit(0)
        except json.JSONDecodeError:
            continue
sys.stderr.write(f"Failed to parse JSON from cua-driver output:\n{raw}\n")
sys.exit(1)
PYEOF
}

cua_call_json() {
  local tool="$1"
  local args="$2"
  local raw
  if ! raw="$(cua-driver call "${tool}" "${args}" 2>/dev/null)"; then
    raw="$(cua-driver call "${tool}" "${args}" 2>&1 || true)"
    printf '%s\n' "${raw}" | extract_json_from_stdin || return 1
    return 0
  fi
  printf '%s\n' "${raw}" | extract_json_from_stdin
}

write_blocked_gui_report() {
  local reason="$1"
  local acc="$2"
  local scr="$3"
  local health_overall="$4"
  python3 - "${REPORT_PATH}" "${APP_PATH}" "${EFFECTIVE_TITLE_PATH}" "${SESSION_ID}" \
    "${reason}" "${acc}" "${scr}" "${health_overall}" <<'PYEOF'
import datetime
import json
import sys

report_path, app_path, title_path, session_id, reason, acc, scr, health = sys.argv[1:9]
report = {
    "schema_version": "1.0",
    "suite": "xello-5cycle-memory-certification",
    "mode": "gui",
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "app_path": app_path,
    "title_path": title_path,
    "session_id": session_id,
    "status": "blocked_permissions",
    "error": reason,
    "permissions": {
        "accessibility": acc == "true",
        "screen_recording": scr == "true",
        "health_overall": health,
    },
    "remediation": [
        "Run `cua-driver permissions grant` in an interactive macOS desktop session.",
        "Enable CuaDriver (/Applications/CuaDriver.app) under Accessibility and Screen Recording.",
        "Or run headless fallback: `./scripts/certify_memory_5cycle.sh --mode=cli`.",
    ],
}
with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
    f.write("\n")
PYEOF
}

log_info "Checking cua-driver macOS TCC permissions (read-only; never bypasses permissions)..."
PERM_CLI_JSON="$(cua-driver permissions status --json 2>/dev/null | extract_json_from_stdin || echo '{}')"

if ! cua_call_json start_session "{\"session\":\"${SESSION_ID}\"}" >/dev/null; then
  log_info "No active cua-driver socket daemon detected; starting ephemeral 'cua-driver serve'..."
  cua-driver serve >/dev/null 2>&1 &
  CUA_DAEMON_PID=$!
  local_started=0
  for _ in 1 2 3 4 5 6; do
    sleep 0.5
    if cua_call_json start_session "{\"session\":\"${SESSION_ID}\"}" >/dev/null; then
      local_started=1
      break
    fi
  done
  if [[ ${local_started} -ne 1 ]]; then
    log_err "Could not connect to cua-driver daemon to start session (even after ephemeral 'cua-driver serve')."
    write_blocked_gui_report "cua-driver daemon unreachable or not running" "false" "false" "failed"
    exit 2
  fi
fi
CUA_SESSION_STARTED=1

CHECK_PERM_JSON="$(cua_call_json check_permissions "{\"prompt\":false,\"session\":\"${SESSION_ID}\"}" || echo '{}')"
HEALTH_JSON="$(cua_call_json health_report "{\"session\":\"${SESSION_ID}\"}" || echo '{}')"

PERM_EVAL="$(
  python3 - "${PERM_CLI_JSON}" "${CHECK_PERM_JSON}" "${HEALTH_JSON}" <<'PYEOF'
import json
import sys

def unwrap(raw):
    obj = json.loads(raw) if raw else {}
    if isinstance(obj, dict) and isinstance(obj.get("structuredContent"), dict):
        return obj["structuredContent"]
    return obj if isinstance(obj, dict) else {}

cli_p = unwrap(sys.argv[1])
tool_p = unwrap(sys.argv[2])
health = unwrap(sys.argv[3])
acc = tool_p.get("accessibility") if tool_p.get("accessibility") is not None else cli_p.get("accessibility")
scr = tool_p.get("screen_recording") if tool_p.get("screen_recording") is not None else cli_p.get("screen_recording")
print(f"{'true' if acc is True else 'false'} {'true' if scr is True else 'false'} {health.get('overall', 'unknown')}")
PYEOF
)"
read -r HAS_ACCESSIBILITY HAS_SCREEN_RECORDING HEALTH_OVERALL <<< "${PERM_EVAL}"
log_info "Permissions status: accessibility=${HAS_ACCESSIBILITY}, screen_recording=${HAS_SCREEN_RECORDING}, health=${HEALTH_OVERALL}"

if [[ "${HAS_ACCESSIBILITY}" != "true" || "${HAS_SCREEN_RECORDING}" != "true" ]]; then
  log_err "Missing required macOS TCC permission(s) for CuaDriver (Accessibility=${HAS_ACCESSIBILITY}, ScreenRecording=${HAS_SCREEN_RECORDING})."
  write_blocked_gui_report "Missing required macOS TCC permission(s)" "${HAS_ACCESSIBILITY}" "${HAS_SCREEN_RECORDING}" "${HEALTH_OVERALL}"
  exit 2
fi

log_info "Creating isolated ${VIRTUAL_DISPLAY_WIDTH}x${VIRTUAL_DISPLAY_HEIGHT} virtual agent_display..."
DISPLAY_JSON="$(cua_call_json agent_display "{\"action\":\"create\",\"width\":${VIRTUAL_DISPLAY_WIDTH},\"height\":${VIRTUAL_DISPLAY_HEIGHT},\"name\":\"${VIRTUAL_DISPLAY_NAME}\",\"session\":\"${SESSION_ID}\"}")"
DISPLAY_GEOM="$(
  python3 - "${DISPLAY_JSON}" <<'PYEOF'
import json
import sys

obj = json.loads(sys.argv[1])
if isinstance(obj, dict) and isinstance(obj.get("structuredContent"), dict):
    obj = obj["structuredContent"]
did = obj.get("display_id")
if did is None:
    raise SystemExit(f"agent_display create failed: {json.dumps(obj)}")
print(f"{int(did)} {int(obj.get('x', 0))} {int(obj.get('y', 0))} {int(obj.get('width', 1440))} {int(obj.get('height', 900))}")
PYEOF
)"
read -r VIRTUAL_DISPLAY_ID VDISP_X VDISP_Y VDISP_W VDISP_H <<< "${DISPLAY_GEOM}"
log_info "Virtual agent_display active: display_id=${VIRTUAL_DISPLAY_ID} origin=(${VDISP_X},${VDISP_Y}) size=${VDISP_W}x${VDISP_H}"

set +e
python3 - \
  "${APP_PATH}" \
  "${APP_EXEC_PATH}" \
  "${BUNDLE_ID}" \
  "${EFFECTIVE_TITLE_PATH}" \
  "${TITLE_IS_SYNTHETIC}" \
  "${STAGED_LIB_DIR}" \
  "${OUT_DIR}" \
  "${REPORT_PATH}" \
  "${PID_STATE_FILE}" \
  "${SESSION_ID}" \
  "${VIRTUAL_DISPLAY_ID}" \
  "${VDISP_X}" \
  "${VDISP_Y}" \
  "${VDISP_W}" \
  "${VDISP_H}" \
  "${CYCLES}" \
  "${ACTIVE_SECONDS}" \
  "${MAX_RSS_MIB}" \
  "${COLD_LAUNCH_BUDGET_MS}" \
  "${SUPPRESS_SYS_SETTINGS}" \
  "${MUTE_AUDIO}" <<'PYEOF'
import datetime
import json
import os
import re
import signal
import subprocess
import sys
import time

(
    app_path,
    app_exec_path,
    bundle_id,
    title_path,
    title_is_synthetic,
    staged_lib_dir,
    out_dir,
    report_path,
    pid_state_file,
    session_id,
    virtual_display_id_s,
    vdisp_x_s,
    vdisp_y_s,
    vdisp_w_s,
    vdisp_h_s,
    cycles_s,
    active_s_str,
    max_rss_mib_s,
    cold_budget_ms_s,
    suppress_sys_s,
    mute_audio_s,
) = sys.argv[1:22]

virtual_display_id = int(virtual_display_id_s)
vdisp_x = int(vdisp_x_s)
vdisp_y = int(vdisp_y_s)
vdisp_w = int(vdisp_w_s)
vdisp_h = int(vdisp_h_s)
cycles = int(cycles_s)
active_seconds = float(active_s_str)
max_rss_mib = float(max_rss_mib_s)
cold_budget_ms = float(cold_budget_ms_s)
suppress_sys = suppress_sys_s == "1"
mute_audio = mute_audio_s == "1"

LEAKS_RE = re.compile(r"(\d+)\s+leaks?\s+for\s+(\d+)\s+total\s+leaked\s+bytes", re.I)


def persist_live_state(pid, main_wid):
    with open(pid_state_file, "w", encoding="utf-8") as f:
        json.dump({"pid": pid, "main_window_id": main_wid}, f)


def parse_json_output(raw: str) -> dict:
    dec = json.JSONDecoder()
    for idx, ch in enumerate(raw):
        if ch in "{[":
            try:
                obj, _ = dec.raw_decode(raw[idx:])
                if isinstance(obj, dict) and isinstance(obj.get("structuredContent"), dict):
                    return obj["structuredContent"]
                return obj if isinstance(obj, dict) else {"value": obj}
            except json.JSONDecodeError:
                continue
    raise RuntimeError(f"Non-JSON response from cua-driver: {raw.strip()[:400]}")


def cua_call(tool: str, args: dict) -> dict:
    payload = dict(args)
    payload.setdefault("session", session_id)
    proc = subprocess.run(
        ["cua-driver", "call", tool, json.dumps(payload)],
        capture_output=True,
        text=True,
        check=False,
    )
    combined = proc.stdout if proc.stdout.strip() else proc.stderr
    parsed = parse_json_output(combined)
    if isinstance(parsed, dict) and parsed.get("isError"):
        raise RuntimeError(f"cua-driver call {tool} returned error: {json.dumps(parsed)}")
    return parsed


def list_app_windows(pid: int) -> list:
    res = cua_call("list_windows", {"pid": pid})
    wins = res.get("windows")
    return wins if isinstance(wins, list) else []


def wait_for_window(pid: int, timeout_s: float = 12.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        wins = [w for w in list_app_windows(pid) if w.get("layer", 0) == 0]
        if wins:
            wins.sort(
                key=lambda w: w.get("bounds", {}).get("width", 0) * w.get("bounds", {}).get("height", 0),
                reverse=True,
            )
            return wins[0]
        time.sleep(0.05)
    raise RuntimeError(f"Timed out waiting for layer-0 window for pid={pid}")


def move_window_to_agent_display(pid: int, wid: int, width: int = 1120, height: int = 720) -> None:
    w = min(width, max(640, vdisp_w - 40))
    h = min(height, max(480, vdisp_h - 40))
    x = vdisp_x + max(0, (vdisp_w - w) // 2)
    y = vdisp_y + max(0, (vdisp_h - h) // 2)
    cua_call("set_window_frame", {"pid": pid, "window_id": wid, "x": x, "y": y, "width": w, "height": h})


def snapshot_window(pid: int, wid: int) -> dict:
    return cua_call(
        "get_window_state",
        {
            "pid": pid,
            "window_id": wid,
            "tree_format": "both",
            "max_elements": 2000,
            "max_depth": 40,
            "timeout_ms": 5000,
            "include_screenshot": False,
        },
    )


def find_identifier(state: dict, identifier: str):
    snapshot_id = state.get("snapshot_id")
    for bucket in ("elements", "observations"):
        for row in state.get(bucket) or []:
            if not isinstance(row, dict):
                continue
            for key in ("identifier", "ax_identifier", "accessibility_identifier", "id", "raw_identifier"):
                if row.get(key) == identifier:
                    tok = row.get("element_token")
                    if not tok and snapshot_id and row.get("element_index") is not None:
                        tok = f"{snapshot_id}:{row['element_index']}"
                    return True, tok
    pattern = re.compile(r"(?<![A-Za-z0-9_.-])" + re.escape(identifier) + r"(?![A-Za-z0-9_.-])")
    md = state.get("tree_markdown") or ""
    if isinstance(md, str) and md:
        for line in md.splitlines():
            if pattern.search(line):
                m = re.search(r"\[(\d+)\]", line)
                tok = f"{snapshot_id}:{m.group(1)}" if (m and snapshot_id) else None
                return True, tok
    return False, None


def find_identifier_prefix(state: dict, prefix: str):
    found, tok = find_identifier(state, prefix)
    if found:
        return True, tok, prefix
    snapshot_id = state.get("snapshot_id")
    dot_prefix = prefix + "."
    for bucket in ("elements", "observations"):
        for row in state.get(bucket) or []:
            if not isinstance(row, dict):
                continue
            for key in ("identifier", "ax_identifier", "accessibility_identifier", "id", "raw_identifier"):
                val = row.get(key)
                if isinstance(val, str) and val.startswith(dot_prefix):
                    tok = row.get("element_token")
                    if not tok and snapshot_id and row.get("element_index") is not None:
                        tok = f"{snapshot_id}:{row['element_index']}"
                    return True, tok, val
    return False, None, None


def wait_for_assertions(
    pid: int,
    wid: int,
    present_all=None,
    present_any_of=None,
    absent_all=None,
    require_non_truncated_for_absence: bool = False,
    timeout_s: float = 12.0,
):
    present_all = list(present_all or [])
    present_any_of = list(present_any_of or [])
    absent_all = list(absent_all or [])
    deadline = time.monotonic() + timeout_s
    last_failures = []
    while time.monotonic() < deadline:
        state = snapshot_window(pid, wid)
        failures = []
        for ident in present_all:
            if not find_identifier(state, ident)[0]:
                failures.append(f"expected PRESENT '{ident}' missing")
        if present_any_of and not any(find_identifier(state, ident)[0] for ident in present_any_of):
            failures.append(f"expected one of {present_any_of} PRESENT")
        if absent_all:
            if require_non_truncated_for_absence and state.get("truncated") is True:
                failures.append("AX tree truncated; cannot prove absence of " + ", ".join(absent_all))
            else:
                for ident in absent_all:
                    if find_identifier(state, ident)[0]:
                        failures.append(f"expected ABSENT '{ident}' was PRESENT")
        if not failures:
            return state
        last_failures = failures
        time.sleep(0.25)
    raise AssertionError("; ".join(last_failures))


def click_token(pid: int, wid: int, tok: str) -> None:
    cua_call(
        "run_steps",
        {
            "pid": pid,
            "window_id": wid,
            "steps": [
                {
                    "tool": "click",
                    "args": {
                        "target": {"kind": "window", "pid": pid, "window_id": wid},
                        "element_token": tok,
                    },
                }
            ],
            "observe": {"include_screenshot": False},
        },
    )


def click_identifier(pid: int, wid: int, identifier: str) -> None:
    state = snapshot_window(pid, wid)
    found, tok = find_identifier(state, identifier)
    if not found or not tok:
        raise AssertionError(f"Could not resolve element_token for '{identifier}'")
    click_token(pid, wid, tok)


def sample_pid_rss_kib(pid: int) -> int:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(out) if out else 0
    except Exception:
        return 0


def classify_leaks_group_report(group_text: str) -> dict:
    """Separate Xello/embedded-lib leaks and retain cycles from known macOS 27 AppKit AX leaks."""
    group_text = group_text.split("\nBinary Images:", 1)[0]
    app_tokens = ("Xello", "libxello", "libmspack", "libavcodec", "libavutil")
    root_cycles = len(re.findall(r"ROOT CYCLE:", group_text))
    app_leaked_objects = 0
    system_ax_leaked_objects = 0
    other_system_leaked_objects = 0

    blocks = re.split(r"(?=^STACK OF \d+ INSTANCES OF )", group_text, flags=re.M)
    for blk in blocks:
        if not blk.startswith("STACK OF "):
            continue
        m_cnt = re.search(r"^\s+(\d+)\s+\([^)]+\)\s+ROOT (?:LEAK|CYCLE):", blk, flags=re.M)
        cnt = int(m_cnt.group(1)) if m_cnt else 1
        non_main_lines = [
            ln for ln in blk.splitlines()
            if not re.search(r"\bXello\s+0x[0-9a-fA-F]+\s+main\s+\+", ln)
        ]
        body = "\n".join(non_main_lines)
        is_app = any(tok in body for tok in app_tokens)
        is_appkit_toolbar_ax = (
            not is_app
            and "NSAccessibilityCustomAction" in blk
            and "NSToolbarItemViewer" in blk
        )
        if is_app:
            app_leaked_objects += cnt
        elif is_appkit_toolbar_ax:
            system_ax_leaked_objects += cnt
        else:
            other_system_leaked_objects += cnt

    return {
        "root_cycles": root_cycles,
        "app_leaked_objects": app_leaked_objects,
        "system_ax_leaked_objects": system_ax_leaked_objects,
        "other_system_leaked_objects": other_system_leaked_objects,
    }


def capture_memgraph_and_leaks(pid: int, label: str) -> dict:
    memgraph_path = os.path.join(out_dir, f"{label}.memgraph")
    leaks_txt_path = os.path.join(out_dir, f"{label}_leaks.txt")
    if os.path.exists(memgraph_path):
        os.remove(memgraph_path)

    idle_rss_kib = sample_pid_rss_kib(pid)
    g_proc = subprocess.run(
        ["/usr/bin/leaks", f"--outputGraph={memgraph_path}", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    )
    l_proc = subprocess.run(
        ["/usr/bin/leaks", "--groupByType", "--noContent", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    )
    summary_text = (l_proc.stdout or "") + ("\n" + l_proc.stderr if l_proc.stderr else "")
    with open(leaks_txt_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    m = LEAKS_RE.search(summary_text)
    leaked_objects = int(m.group(1)) if m else None
    leaked_bytes = int(m.group(2)) if m else None
    cls = classify_leaks_group_report(summary_text) if leaked_objects else {
        "root_cycles": 0,
        "app_leaked_objects": 0,
        "system_ax_leaked_objects": 0,
        "other_system_leaked_objects": 0,
    }
    memgraph_exists = os.path.isfile(memgraph_path) and os.path.getsize(memgraph_path) > 0
    capture_ok = memgraph_exists and (leaked_objects is not None) and (l_proc.returncode in (0, 1))
    return {
        "idle_rss_kib": idle_rss_kib,
        "idle_rss_mib": round(idle_rss_kib / 1024.0, 2),
        "memgraph_path": memgraph_path,
        "memgraph_bytes": os.path.getsize(memgraph_path) if memgraph_exists else 0,
        "leaks_summary_path": leaks_txt_path,
        "graph_returncode": g_proc.returncode,
        "leaks_returncode": l_proc.returncode,
        "leaks_capture_ok": capture_ok,
        "leaked_objects": leaked_objects,
        "leaked_bytes": leaked_bytes,
        "root_cycles": cls["root_cycles"],
        "app_leaked_objects": cls["app_leaked_objects"],
        "system_ax_leaked_objects": cls["system_ax_leaked_objects"],
        "other_system_leaked_objects": cls["other_system_leaked_objects"],
    }


def quit_app_cleanly(pid: int, wid: int) -> bool:
    try:
        cua_call("hotkey", {"target": {"kind": "window", "pid": pid, "window_id": wid}, "keys": ["cmd", "q"]})
    except Exception:
        pass
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            persist_live_state(None, None)
            return True
        except PermissionError:
            pass
        time.sleep(0.2)
    try:
        os.kill(pid, signal.SIGTERM)
        time.sleep(1.0)
        os.kill(pid, 0)
    except ProcessLookupError:
        persist_live_state(None, None)
        return True
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    persist_live_state(None, None)
    return False


# ------------------------------------------------------------------------------
# Stage A: Cold-Launch Timing Check (Profile Xello.app WITHOUT MallocStackLogging)
# Directly measures posix_spawn -> live layer-0 CGWindow via CoreGraphics ctypes
# (3 runs, median) so cua-driver RPC latency does not distort the < 600 ms KPI.
# ------------------------------------------------------------------------------
def measure_cgwindow_cold_launch(exec_path: str, runs: int = 3) -> dict:
    import ctypes

    cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    cg.CGWindowListCopyWindowInfo.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    cg.CGWindowListCopyWindowInfo.restype = ctypes.c_void_p
    cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
    cf.CFArrayGetCount.restype = ctypes.c_long
    cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
    cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
    cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    cf.CFDictionaryGetValue.restype = ctypes.c_void_p
    cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    cf.CFStringCreateWithCString.restype = ctypes.c_void_p
    cf.CFNumberGetValue.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    cf.CFNumberGetValue.restype = ctypes.c_bool
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    k_pid = cf.CFStringCreateWithCString(None, b"kCGWindowOwnerPID", 0x08000100)
    k_layer = cf.CFStringCreateWithCString(None, b"kCGWindowLayer", 0x08000100)

    def has_layer0_window(target_pid: int) -> bool:
        arr = cg.CGWindowListCopyWindowInfo(1, 0)
        if not arr:
            return False
        found = False
        try:
            for idx in range(cf.CFArrayGetCount(arr)):
                d = cf.CFArrayGetValueAtIndex(arr, idx)
                pv = cf.CFDictionaryGetValue(d, k_pid)
                lv = cf.CFDictionaryGetValue(d, k_layer)
                if pv and lv:
                    pid_val = ctypes.c_int64(0)
                    layer_val = ctypes.c_int64(1)
                    cf.CFNumberGetValue(pv, 4, ctypes.byref(pid_val))
                    cf.CFNumberGetValue(lv, 4, ctypes.byref(layer_val))
                    if pid_val.value == target_pid and layer_val.value == 0:
                        found = True
                        break
        finally:
            cf.CFRelease(arr)
        return found

    clean_env = dict(os.environ)
    clean_env.pop("MallocStackLogging", None)
    clean_env.pop("MallocStackLoggingNoCompact", None)
    if suppress_sys:
        clean_env["XELLO_SUPPRESS_SYSTEM_SETTINGS_UI"] = "1"

    samples = []
    all_clean_exits = True
    for _ in range(runs):
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            [exec_path], env=clean_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        found_ms = None
        while (time.perf_counter() - t0) < 8.0:
            if has_layer0_window(proc.pid):
                found_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                break
            time.sleep(0.004)
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            all_clean_exits = False
            proc.kill()
            proc.wait(timeout=2.0)
        if found_ms is not None:
            samples.append(found_ms)
        time.sleep(0.2)

    median_ms = sorted(samples)[len(samples) // 2] if samples else None
    return {
        "target_budget_ms": cold_budget_ms,
        "samples_ms": samples,
        "window_ready_ms": median_ms,
        "clean_exit": all_clean_exits,
        "passed": (median_ms is not None) and (median_ms < cold_budget_ms) and all_clean_exits,
    }


cold_launch = measure_cgwindow_cold_launch(app_exec_path, runs=3)
print("[mem-cert] Cold-launch metrics (JSON):")
print(json.dumps(cold_launch, indent=2))

# ------------------------------------------------------------------------------
# Stage B: 5-Cycle MallocStackLogging=1 Live Soak on Long-Lived Profile Xello.app
# ------------------------------------------------------------------------------
soak_env = dict(os.environ)
soak_env["MallocStackLogging"] = "1"
if suppress_sys:
    soak_env["XELLO_SUPPRESS_SYSTEM_SETTINGS_UI"] = "1"
else:
    soak_env.pop("XELLO_SUPPRESS_SYSTEM_SETTINGS_UI", None)

soak_argv = [
    app_exec_path,
    "-xello.library.folderPaths",
    f'("{staged_lib_dir}")',
]
if mute_audio:
    soak_argv.extend(["-xello.audio.muted", "YES"])

app_log_path = os.path.join(out_dir, "gui_soak_app.log")
app_log_fh = open(app_log_path, "w", encoding="utf-8")
soak_proc = subprocess.Popen(
    soak_argv,
    env=soak_env,
    stdout=app_log_fh,
    stderr=subprocess.STDOUT,
)
soak_pid = soak_proc.pid
persist_live_state(soak_pid, None)

cycle_records = []
overall_active_peak_kib = 0
soak_error = None

try:
    main_win = wait_for_window(soak_pid, timeout_s=15.0)
    main_wid = int(main_win["window_id"])
    persist_live_state(soak_pid, main_wid)
    move_window_to_agent_display(soak_pid, main_wid)

    # Wait for staged read-only library folder scan to populate library.grid (or fallback emptyState).
    try:
        wait_for_assertions(
            soak_pid,
            main_wid,
            present_all=["library.grid", "library.search"],
            absent_all=["viewport.metalHost", "viewport.pauseHud"],
            timeout_s=12.0,
        )
    except AssertionError:
        wait_for_assertions(
            soak_pid,
            main_wid,
            present_any_of=["library.grid", "library.emptyState"],
            present_all=["library.search"],
            absent_all=["viewport.metalHost", "viewport.pauseHud"],
            timeout_s=5.0,
        )

    time.sleep(0.75)

    # Cycle 0: Idle baseline memgraph & leaks check
    c0_mem = capture_memgraph_and_leaks(soak_pid, "cycle0_idle")
    c0_ok = (
        c0_mem["leaks_capture_ok"]
        and (c0_mem["app_leaked_objects"] or 0) == 0
        and (c0_mem["root_cycles"] or 0) == 0
        and c0_mem["idle_rss_mib"] <= max_rss_mib
    )
    cycle0_rec = {
        "cycle": 0,
        "label": "cycle0_idle",
        "status": "passed" if c0_ok else "failed",
        "active_peak_rss_kib": c0_mem["idle_rss_kib"],
        "active_peak_rss_mib": c0_mem["idle_rss_mib"],
        **c0_mem,
    }
    cycle_records.append(cycle0_rec)
    overall_active_peak_kib = max(overall_active_peak_kib, c0_mem["idle_rss_kib"])
    print(
        f"[mem-cert] GUI cycle0_idle: {cycle0_rec['status'].upper()} "
        f"(rss={c0_mem['idle_rss_mib']} MiB, leaks={c0_mem['leaked_objects']}, "
        f"leaked_bytes={c0_mem['leaked_bytes']})"
    )

    # Cycles 1..N: Load -> Active -> Pause (viewport.pauseHud) -> Resume (unmount) -> Stop
    for i in range(1, cycles + 1):
        t_cycle = time.monotonic()
        c_rec = {
            "cycle": i,
            "label": f"cycle{i}",
            "status": "passed",
            "launch_mechanism": None,
            "pause_hud_mounted_verified": False,
            "pause_hud_unmounted_verified": False,
            "stop_restored_library_verified": False,
            "error": None,
        }
        try:
            # 1. Load title from staged read-only Library (or URL fallback)
            lib_state = snapshot_window(soak_pid, main_wid)
            tile_found, tile_tok, tile_id = find_identifier_prefix(lib_state, "library.item")
            if tile_found and tile_tok:
                c_rec["launch_mechanism"] = f"library_tile:{tile_id}"
                click_token(soak_pid, main_wid, tile_tok)
                time.sleep(0.25)
                click_identifier(soak_pid, main_wid, "library.launchButton")
            else:
                c_rec["launch_mechanism"] = "launch_app_urls"
                cua_call("launch_app", {"name": app_path, "urls": [f"file://{title_path}"]})

            wait_for_assertions(
                soak_pid,
                main_wid,
                present_all=["viewport.metalHost"],
                absent_all=["viewport.pauseHud", "hud.swapDiscButton"],
                require_non_truncated_for_absence=True,
                timeout_s=15.0,
            )

            # 2. Active gameplay soak + continuous RSS peak sampling
            cycle_peak_kib = sample_pid_rss_kib(soak_pid)
            end_soak = time.monotonic() + active_seconds
            while time.monotonic() < end_soak:
                cycle_peak_kib = max(cycle_peak_kib, sample_pid_rss_kib(soak_pid))
                time.sleep(0.25)

            wait_for_assertions(
                soak_pid,
                main_wid,
                present_all=["viewport.metalHost"],
                absent_all=["viewport.pauseHud", "hud.swapDiscButton"],
                require_non_truncated_for_absence=True,
                timeout_s=6.0,
            )

            # 3. Pause -> verify viewport.pauseHud & action buttons mount
            cua_call("invoke_menu", {"pid": soak_pid, "window_id": main_wid, "path": ["Emulation", "Pause / Resume"]})
            wait_for_assertions(
                soak_pid,
                main_wid,
                present_all=["viewport.metalHost", "viewport.pauseHud", "hud.resumeButton", "hud.stopButton"],
                timeout_s=8.0,
            )
            c_rec["pause_hud_mounted_verified"] = True
            cycle_peak_kib = max(cycle_peak_kib, sample_pid_rss_kib(soak_pid))

            # 4. Resume -> verify viewport.pauseHud completely unmounts
            click_identifier(soak_pid, main_wid, "hud.resumeButton")
            wait_for_assertions(
                soak_pid,
                main_wid,
                present_all=["viewport.metalHost"],
                absent_all=["viewport.pauseHud", "hud.resumeButton", "hud.stopButton", "hud.swapDiscButton"],
                require_non_truncated_for_absence=True,
                timeout_s=8.0,
            )
            c_rec["pause_hud_unmounted_verified"] = True

            # 5. Stop -> Emulation > Stop & verify return to Operate Library
            cua_call("invoke_menu", {"pid": soak_pid, "window_id": main_wid, "path": ["Emulation", "Stop"]})
            wait_for_assertions(
                soak_pid,
                main_wid,
                present_any_of=["library.grid", "library.emptyState"],
                present_all=["library.search", "library.addFolderButton"],
                absent_all=["viewport.metalHost", "viewport.pauseHud", "hud.swapDiscButton"],
                require_non_truncated_for_absence=True,
                timeout_s=10.0,
            )
            c_rec["stop_restored_library_verified"] = True

            # Allow deferred Metal/engine retirement to settle before memgraph snapshot
            time.sleep(1.0)
            mem = capture_memgraph_and_leaks(soak_pid, f"cycle{i}")
            cycle_peak_kib = max(cycle_peak_kib, mem["idle_rss_kib"])
            overall_active_peak_kib = max(overall_active_peak_kib, cycle_peak_kib)
            c_rec.update(mem)
            c_rec["active_peak_rss_kib"] = cycle_peak_kib
            c_rec["active_peak_rss_mib"] = round(cycle_peak_kib / 1024.0, 2)

            if not mem["leaks_capture_ok"]:
                c_rec["status"] = "failed"
                c_rec["error"] = f"leaks/memgraph capture failed (rc={mem['leaks_returncode']})"
            elif (mem.get("app_leaked_objects") or 0) > 0 or (mem.get("root_cycles") or 0) > 0:
                c_rec["status"] = "failed"
                c_rec["error"] = (
                    f"Detected {mem.get('app_leaked_objects')} app leaks / "
                    f"{mem.get('root_cycles')} retain cycles "
                    f"(total_leaks={mem['leaked_objects']}, bytes={mem['leaked_bytes']})"
                )
            elif c_rec["active_peak_rss_mib"] > max_rss_mib:
                c_rec["status"] = "failed"
                c_rec["error"] = f"Peak RSS {c_rec['active_peak_rss_mib']} MiB exceeded ceiling {max_rss_mib} MiB"
        except Exception as exc:
            c_rec["status"] = "failed"
            c_rec["error"] = str(exc)
        c_rec["duration_ms"] = int((time.monotonic() - t_cycle) * 1000)
        cycle_records.append(c_rec)
        print(
            f"[mem-cert] GUI cycle{i}: {c_rec['status'].upper()} "
            f"(peak_rss={c_rec.get('active_peak_rss_mib')} MiB, idle_rss={c_rec.get('idle_rss_mib')} MiB, "
            f"leaks={c_rec.get('leaked_objects')}, bytes={c_rec.get('leaked_bytes')})"
        )
        if c_rec["status"] != "passed":
            break

    soak_clean_exit = quit_app_cleanly(soak_pid, main_wid)
except Exception as exc:
    soak_error = str(exc)
    soak_clean_exit = False
finally:
    app_log_fh.close()

peak_rss_mib = round(overall_active_peak_kib / 1024.0, 2)
peak_rss_gib = round(peak_rss_mib / 1024.0, 3)
all_captures_ok = len(cycle_records) == (cycles + 1) and all(
    r.get("leaks_capture_ok") is True for r in cycle_records
)
total_leaked_objects = sum((r.get("leaked_objects") or 0) for r in cycle_records)
total_leaked_bytes = sum((r.get("leaked_bytes") or 0) for r in cycle_records)
total_app_leaked_objects = sum((r.get("app_leaked_objects") or 0) for r in cycle_records)
total_root_cycles = sum((r.get("root_cycles") or 0) for r in cycle_records)
total_system_ax_leaked_objects = sum((r.get("system_ax_leaked_objects") or 0) for r in cycle_records)
rss_gate_passed = peak_rss_mib <= max_rss_mib
leaks_gate_passed = all_captures_ok and total_app_leaked_objects == 0 and total_root_cycles == 0
all_cycles_passed = (
    soak_error is None
    and len(cycle_records) == (cycles + 1)
    and all(r["status"] == "passed" for r in cycle_records)
)

idle_series = [r["idle_rss_mib"] for r in cycle_records if "idle_rss_mib" in r]
post_cycle1_growth_mib = (
    round(idle_series[-1] - idle_series[1], 2) if len(idle_series) >= 3 else None
)

overall_passed = bool(
    cold_launch["passed"]
    and all_cycles_passed
    and rss_gate_passed
    and leaks_gate_passed
    and soak_clean_exit
)

report = {
    "schema_version": "1.0",
    "suite": "xello-5cycle-memory-certification",
    "mode": "gui",
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "bundle_id": bundle_id,
    "session_id": session_id,
    "virtual_display": {
        "display_id": virtual_display_id,
        "x": vdisp_x,
        "y": vdisp_y,
        "width": vdisp_w,
        "height": vdisp_h,
    },
    "target": {
        "app_path": app_path,
        "title_path": title_path,
        "title_is_synthetic": title_is_synthetic == "1",
        "app_log_path": app_log_path,
    },
    "hygiene": {
        "games_dir_untouched": True,
        "system_update_dir_untouched": True,
        "malloc_stack_logging": True,
    },
    "cold_launch": cold_launch,
    "gates": {
        "peak_rss_ceiling_mib": max_rss_mib,
        "peak_rss_ceiling_gib": round(max_rss_mib / 1024.0, 3),
        "peak_rss_kib": overall_active_peak_kib,
        "peak_rss_mib": peak_rss_mib,
        "peak_rss_gib": peak_rss_gib,
        "post_cycle1_idle_rss_delta_mib": post_cycle1_growth_mib,
        "rss_gate_passed": rss_gate_passed,
        "all_leaks_captures_ok": all_captures_ok,
        "total_leaked_objects": total_leaked_objects,
        "total_leaked_bytes": total_leaked_bytes,
        "total_app_leaked_objects": total_app_leaked_objects,
        "total_root_cycles": total_root_cycles,
        "total_system_ax_leaked_objects": total_system_ax_leaked_objects,
        "leaks_gate_passed": leaks_gate_passed,
        "cold_launch_gate_passed": cold_launch["passed"],
        "soak_clean_exit": soak_clean_exit,
    },
    "memgraphs": [r["memgraph_path"] for r in cycle_records if "memgraph_path" in r],
    "cycles": cycle_records,
    "error": soak_error,
    "status": "passed" if overall_passed else "failed",
}

with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
    f.write("\n")

sys.exit(0 if overall_passed else 1)
PYEOF
CERT_RC=$?
set -e

if [[ -f "${PID_STATE_FILE}" ]]; then
  LIVE_STATE="$(python3 -c 'import json, sys; d=json.load(open(sys.argv[1])); print(d.get("pid") or "", d.get("main_window_id") or "")' "${PID_STATE_FILE}" 2>/dev/null || true)"
  read -r APP_PID MAIN_WINDOW_ID <<< "${LIVE_STATE}" || true
fi

log_info "Structured memory certification report written to ${REPORT_PATH}"
if [[ ${CERT_RC} -eq 0 ]]; then
  log_info "GUI 5-CYCLE MEMORY CERTIFICATION PASSED."
else
  log_err "GUI 5-cycle memory certification FAILED (exit=${CERT_RC}). Inspect ${REPORT_PATH}."
fi

exit "${CERT_RC}"
