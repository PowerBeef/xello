#!/usr/bin/env bash
# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Automated Native macOS 27 Liquid Glass GUI QA runner for Xello via cua-driver.
# Aligned 100% with docs/DESIGN.md (7-path Menu-Bar & 20-ID Accessibility Contract)
# and docs/PRODUCT.md (Operate vs. Experience separation, 0% gameplay Liquid Glass).
#
# Usage:
#   ./tests/ui/run_cua_qa.sh [--dry-run] [--app <path>] [--recording-dir <path>] [--no-recording] [--help]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PLAN_PATH="${SCRIPT_DIR}/cua_qa_plan.json"

BUNDLE_ID="com.xello.emulator"
VIRTUAL_DISPLAY_WIDTH=1440
VIRTUAL_DISPLAY_HEIGHT=900
VIRTUAL_DISPLAY_NAME="Xello UI QA"
SESSION_ID="xello-ui-qa-$$"

DRY_RUN=0
NO_RECORDING=0
APP_PATH=""
RECORDING_DIR="${REPO_ROOT}/.local-baselines/ui_qa"

# Cleanup state tracked globally for the mandatory EXIT/INT/TERM trap.
CLEANUP_DONE=0
CUA_SESSION_STARTED=0
CUA_DAEMON_PID=""
RECORDING_ACTIVE=0
VIRTUAL_DISPLAY_ID=""
APP_PID=""
MAIN_WINDOW_ID=""
SYNTHETIC_TMP_DIR=""
SYNTHETIC_XEX_PATH=""
PID_STATE_FILE=""

usage() {
  cat <<'EOF'
Xello Native macOS GUI QA Runner (cua-driver)

Usage:
  ./tests/ui/run_cua_qa.sh [OPTIONS]

Options:
  --dry-run                 Validate cua_qa_plan.json (7 menu paths, 20 mandatory
                            accessibilityIdentifiers, 6 scenarios), verify cua-driver
                            CLI availability, self-test ephemeral /tmp synthetic XEX2
                            generation, print the planned cua-driver execution steps,
                            and exit without launching any GUI application or touching
                            .local-baselines/.
  --app <path>              Path to a specific Xello.app bundle to launch. When
                            omitted, cua-driver launches bundle_id com.xello.emulator.
  --recording-dir <path>    Directory for QA report JSON, screenshots, and trajectory
                            recordings (default: .local-baselines/ui_qa).
  --no-recording            Skip cua-driver start_recording / stop_recording capture
                            while still running all 6 live GUI QA scenarios and writing
                            cua_qa_report.json.
  --help, -h                Show this help message and exit.

Prerequisites (live run):
  - macOS 27.0+ on Apple Silicon M3+ (MTLGPUFamilyApple9 + MTLGPUFamilyMetal4)
  - cua-driver >= 0.68.0 on PATH with macOS Accessibility and Screen Recording granted
    via `cua-driver permissions grant` (this script never bypasses macOS permissions)
  - Never modifies, reads, or depends on games/ or SystemUpdate/
EOF
}

log_info() {
  printf '[ui-qa] %s\n' "$*"
}

log_warn() {
  printf '[ui-qa] WARNING: %s\n' "$*" >&2
}

log_err() {
  printf '[ui-qa] ERROR: %s\n' "$*" >&2
}

# Parse CLI arguments.
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --no-recording)
      NO_RECORDING=1
      shift
      ;;
    --app)
      if [[ $# -lt 2 || -z "${2}" ]]; then
        log_err "--app requires a path to Xello.app"
        usage >&2
        exit 2
      fi
      APP_PATH="$2"
      shift 2
      ;;
    --app=*)
      APP_PATH="${1#*=}"
      if [[ -z "${APP_PATH}" ]]; then
        log_err "--app requires a path to Xello.app"
        usage >&2
        exit 2
      fi
      shift
      ;;
    --recording-dir)
      if [[ $# -lt 2 || -z "${2}" ]]; then
        log_err "--recording-dir requires a directory path"
        usage >&2
        exit 2
      fi
      RECORDING_DIR="$2"
      shift 2
      ;;
    --recording-dir=*)
      RECORDING_DIR="${1#*=}"
      if [[ -z "${RECORDING_DIR}" ]]; then
        log_err "--recording-dir requires a directory path"
        usage >&2
        exit 2
      fi
      shift
      ;;
    --help|-h)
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

# Resolve relative --app / --recording-dir paths cleanly against caller CWD.
if [[ -n "${APP_PATH}" ]]; then
  APP_PATH="$(python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "${APP_PATH}")"
fi
RECORDING_DIR="$(python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "${RECORDING_DIR}")"

# Build an ephemeral clean-room unencrypted looping PPC64 XEX2 fixture in /tmp.
# Mirrors tests/unit/runtime/phase9_bridge_test.cc (TitleID 584D0009, VdSwap 0x025B)
# so Experience mode stays actively running without ever touching games/ or SystemUpdate/.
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

# 1. Construct virtual-layout PE32 image (.text, .rdata, .data, .pdata)
pe = bytearray(IMG_SIZE)
struct.pack_into("<H", pe, 0x00, 0x5A4D)  # "MZ"
pe_off = 0x80
struct.pack_into("<I", pe, 0x3C, pe_off)
struct.pack_into("<I", pe, pe_off, 0x00004550)  # "PE\0\0"
struct.pack_into("<H", pe, pe_off + 4, 0x01F2)  # PowerPC BE
struct.pack_into("<H", pe, pe_off + 6, 4)  # NumberOfSections
struct.pack_into("<H", pe, pe_off + 20, 0xE0)  # SizeOfOptionalHeader
struct.pack_into("<H", pe, pe_off + 22, 0x0102)  # Characteristics

opt_off = pe_off + 24
struct.pack_into("<H", pe, opt_off + 0, 0x010B)  # PE32 magic
struct.pack_into("<I", pe, opt_off + 16, MAIN_RVA)
struct.pack_into("<I", pe, opt_off + 28, IMG_BASE)
struct.pack_into("<I", pe, opt_off + 56, IMG_SIZE)
struct.pack_into("<I", pe, opt_off + 92, 16)
# Exception directory (.pdata) at RVA 0x5000 (2 entries = 16 bytes)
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

# Helper spin loop at HELPER_VA
helper_words = [ppc_addi(9, 0, 1000)]
spin_pc = HELPER_VA + len(helper_words) * 4
helper_words.append(ppc_addi(9, 9, -1))
helper_words.append(ppc_cmpwi(9, 0))
helper_words.append(ppc_bne(HELPER_VA + len(helper_words) * 4, spin_pc))
helper_words.append(PPC_BLR)
for i, word in enumerate(helper_words):
    struct.pack_into(">I", pe, HELPER_RVA + i * 4, word)

# Main loop calling VdSwap + helper indefinitely so session remains RUNNING until paused/stopped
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

# .pdata entries for main and helper
for idx, (va, cnt) in enumerate([(MAIN_VA, len(main_words)), (HELPER_VA, len(helper_words))]):
    packed = 1 | ((cnt & 0x3FFFFF) << 8) | (1 << 30)
    struct.pack_into(">II", pe, 0x5000 + idx * 8, va, packed)

# Import IAT + thunk slots for xboxkrnl.exe ordinal 0x025B (VdSwap)
struct.pack_into(">I", pe, IAT_RVA, (0x00 << 24) | VD_SWAP_ORD)
struct.pack_into(">I", pe, THUNK_RVA, (0x01 << 24) | VD_SWAP_ORD)

# 2. Construct XEX2 headers matching include/xello/kernel/xex_headers.h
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


# BaseFileFormat (unencrypted, uncompressed)
align_hdr(4)
fmt_off = append_zeros(8)
struct.pack_into(">IHH", hdr, fmt_off, 8, 0, 0)
opts.append((0x000003FF, fmt_off))

opts.append((0x00010100, MAIN_VA))  # EntryPoint
opts.append((0x00010201, IMG_BASE))  # ImageBaseAddress
opts.append((0x00020200, 0x10000))  # DefaultStackSize

# ExecutionInfo (24 bytes)
align_hdr(4)
exec_off = append_zeros(24)
struct.pack_into(">IIIIBBBB I", hdr, exec_off, MEDIA_ID, 0, 0, TITLE_ID, 0, 0, 1, 1, 0)
opts.append((0x00040006, exec_off))

# OriginalPeName
align_hdr(4)
pe_name = b"ui_qa_synthetic.exe"
pe_name_sz = align_up(4 + len(pe_name) + 1, 4)
pe_name_off = append_zeros(pe_name_sz)
struct.pack_into(">I", hdr, pe_name_off, pe_name_sz)
hdr[pe_name_off + 4 : pe_name_off + 4 + len(pe_name)] = pe_name
opts.append((0x000183FF, pe_name_off))

# ImportLibraries (xboxkrnl.exe)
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

# SecurityInfo (0x184 bytes)
align_hdr(16)
sec_off = append_zeros(0x184)
struct.pack_into(">II", hdr, sec_off + 0x000, 0x184, IMG_SIZE)
struct.pack_into(">I", hdr, sec_off + 0x110, IMG_BASE)
struct.pack_into(">I", hdr, sec_off + 0x128, 1)

align_hdr(16)
pe_data_off = len(hdr)

# Fill Xex2RawHeader (24 bytes) & Xex2RawOptHeader table
struct.pack_into(">IIIIII", hdr, 0, 0x58455832, 0x00000001, pe_data_off, 0, sec_off, len(opts))
for idx, (k, v) in enumerate(opts):
    struct.pack_into(">II", hdr, 24 + idx * 8, k, v)

payload = bytes(hdr) + bytes(pe)
with open(out_path, "wb") as f:
    f.write(payload)

# Mark read-only to honor Xello's read-only game package invariant.
os.chmod(out_path, 0o444)
PYEOF
  printf '%s\n' "${out_file}"
}

# Mandatory cleanup trap: ALWAYS stops recording, quits com.xello.emulator,
# removes /tmp synthetic fixture, destroys virtual agent_display, and ends session.
# shellcheck disable=SC2329
cleanup() {
  local exit_code=$?
  if [[ ${CLEANUP_DONE} -eq 1 ]]; then
    return 0
  fi
  CLEANUP_DONE=1
  set +e

  # Sync live PID/window handles if Python exited early or was interrupted by SIGINT/SIGTERM.
  if [[ -z "${APP_PID}" && -n "${PID_STATE_FILE}" && -f "${PID_STATE_FILE}" ]]; then
    local live_state=""
    live_state="$(python3 -c 'import json, sys; d=json.load(open(sys.argv[1])); print(d.get("pid") or "", d.get("main_window_id") or "")' "${PID_STATE_FILE}" 2>/dev/null || true)"
    read -r APP_PID MAIN_WINDOW_ID <<< "${live_state}" || true
  fi

  if [[ ${RECORDING_ACTIVE} -eq 1 ]]; then
    log_info "Cleanup: stopping cua-driver trajectory recording..."
    cua-driver call stop_recording "{\"session\":\"${SESSION_ID}\"}" >/dev/null 2>&1 || true
    cua-driver recording stop >/dev/null 2>&1 || true
    RECORDING_ACTIVE=0
  fi

  if [[ -n "${APP_PID}" ]]; then
    log_info "Cleanup: quitting ${BUNDLE_ID} (pid=${APP_PID})..."
    if [[ -n "${MAIN_WINDOW_ID}" ]]; then
      cua-driver call hotkey "{\"target\":{\"kind\":\"window\",\"pid\":${APP_PID},\"window_id\":${MAIN_WINDOW_ID}},\"keys\":[\"cmd\",\"q\"],\"session\":\"${SESSION_ID}\"}" >/dev/null 2>&1 || true
    else
      cua-driver call hotkey "{\"pid\":${APP_PID},\"keys\":[\"cmd\",\"q\"],\"session\":\"${SESSION_ID}\"}" >/dev/null 2>&1 || true
    fi
    sleep 1
    if kill -0 "${APP_PID}" >/dev/null 2>&1; then
      log_warn "Cleanup: ${BUNDLE_ID} (pid=${APP_PID}) still alive after Cmd+Q; terminating via cua-driver kill_app."
      cua-driver call kill_app "{\"pid\":${APP_PID},\"session\":\"${SESSION_ID}\"}" >/dev/null 2>&1 || true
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

  if [[ -n "${SYNTHETIC_TMP_DIR}" && "${SYNTHETIC_TMP_DIR}" == /tmp/xello_ui_qa_* && -d "${SYNTHETIC_TMP_DIR}" ]]; then
    log_info "Cleanup: removing ephemeral synthetic fixture (${SYNTHETIC_TMP_DIR})..."
    chmod -R u+w "${SYNTHETIC_TMP_DIR}" >/dev/null 2>&1 || true
    rm -rf "${SYNTHETIC_TMP_DIR}" >/dev/null 2>&1 || true
    SYNTHETIC_TMP_DIR=""
    SYNTHETIC_XEX_PATH=""
  fi

  return "${exit_code}"
}

trap cleanup EXIT INT TERM

# Validate cua_qa_plan.json contract integrity (used in both --dry-run and live runs).
validate_plan_contract() {
  python3 - "${PLAN_PATH}" <<'PYEOF'
import json
import sys

plan_path = sys.argv[1]
with open(plan_path, "r", encoding="utf-8") as f:
    plan = json.load(f)

expected_menus = [
    ["File", "Open Game..."],
    ["File", "Add Games Folder..."],
    ["Emulation", "Pause / Resume"],
    ["Emulation", "Reset"],
    ["Emulation", "Stop"],
    ["Emulation", "Toggle Performance HUD"],
    ["View", "Show Hardware Diagnostics"],
]
actual_menus = [item["path"] for item in plan.get("normative_menu_paths", [])]
if actual_menus != expected_menus:
    raise SystemExit(
        f"Normative menu contract mismatch: expected {expected_menus}, got {actual_menus}"
    )

expected_ids = [
    "library.search",
    "library.addFolderButton",
    "library.grid",
    "library.emptyState",
    "library.launchButton",
    "viewport.metalHost",
    "viewport.pauseHud",
    "hud.resumeButton",
    "hud.resetButton",
    "hud.stopButton",
    "hud.settingsButton",
    "settings.tab.graphics",
    "settings.tab.audio",
    "settings.tab.input",
    "settings.tab.system",
    "settings.guideButtonSettings",
    "settings.upscalerPicker",
    "settings.edramModePicker",
    "settings.hdrToggle",
    "diagnostics.sheet",
]
actual_ids = [item["id"] for item in plan.get("mandatory_accessibility_identifiers", [])]
if actual_ids != expected_ids:
    missing = [x for x in expected_ids if x not in actual_ids]
    extra = [x for x in actual_ids if x not in expected_ids]
    raise SystemExit(
        f"Mandatory 20-ID contract mismatch (missing={missing}, extra={extra})"
    )

expected_s12_ids = [
    "settings.neuralOpticalFlowToggle",
    "settings.systemLinkStatus",
    "settings.testRumbleButton",
    "hud.swapDiscButton",
    "inspector.saveDataSection",
    "inspector.dlcUpdatesSection",
    "library.compatBadge",
]
actual_s12_ids = [item["id"] for item in plan.get("sprint12_accessibility_identifiers", [])]
if actual_s12_ids != expected_s12_ids:
    missing = [x for x in expected_s12_ids if x not in actual_s12_ids]
    extra = [x for x in actual_s12_ids if x not in expected_s12_ids]
    raise SystemExit(
        f"Sprint #12 UX identifier contract mismatch (missing={missing}, extra={extra})"
    )

scenarios = plan.get("scenarios", [])
if len(scenarios) != 6:
    raise SystemExit(f"Expected 6 end-to-end QA scenarios, got {len(scenarios)}")

hygiene = plan.get("hygiene_invariants", {})
for key in (
    "games_dir_read_only_and_untouched",
    "system_update_dir_read_only_and_untouched",
    "zero_gameplay_glass_required",
    "permission_bypass_forbidden",
):
    if hygiene.get(key) is not True:
        raise SystemExit(f"Required hygiene invariant {key} is not true")

print(
    f"Validated {plan_path}: "
    f"{len(actual_menus)} normative menu paths, "
    f"{len(actual_ids)} mandatory accessibilityIdentifiers, "
    f"{len(actual_s12_ids)} Sprint #12 UX identifiers, "
    f"{len(scenarios)} end-to-end scenarios."
)
PYEOF
}

if [[ ! -f "${PLAN_PATH}" ]]; then
  log_err "QA plan not found at ${PLAN_PATH}"
  exit 1
fi

if [[ -n "${APP_PATH}" ]]; then
  if [[ ! -d "${APP_PATH}" || ! -f "${APP_PATH}/Contents/Info.plist" ]]; then
    log_err "Provided --app bundle is invalid or missing Contents/Info.plist: ${APP_PATH}"
    exit 2
  fi
  APP_EXEC_NAME="$(python3 -c 'import pathlib, plistlib, sys; d=plistlib.loads(pathlib.Path(sys.argv[1]).read_bytes()); print(d.get("CFBundleExecutable", ""))' "${APP_PATH}/Contents/Info.plist" 2>/dev/null || true)"
  if [[ -z "${APP_EXEC_NAME}" || ! -x "${APP_PATH}/Contents/MacOS/${APP_EXEC_NAME}" ]]; then
    log_err "Provided --app bundle is missing executable Contents/MacOS/${APP_EXEC_NAME:-<unknown>}: ${APP_PATH}"
    exit 2
  fi
fi

# ------------------------------------------------------------------------------
# Dry-Run Mode: Validate plan, cua-driver CLI, synthetic fixture, and print plan
# ------------------------------------------------------------------------------
if [[ ${DRY_RUN} -eq 1 ]]; then
  log_info "Mode: DRY-RUN (no GUI launch, no virtual display mutation, no .local-baselines/ writes)"
  validate_plan_contract

  if command -v cua-driver >/dev/null 2>&1; then
    CUA_VER="$(cua-driver --version 2>/dev/null | head -n 1 || true)"
    log_info "Detected cua-driver CLI: $(command -v cua-driver) (${CUA_VER})"
  else
    log_warn "cua-driver binary not found on PATH (live runs require cua-driver >= 0.68.0)."
  fi

  # Verify clean-room synthetic XEX2 generation in an ephemeral /tmp directory and verify bytes.
  SYNTHETIC_TMP_DIR="$(mktemp -d /tmp/xello_ui_qa_dryrun_XXXXXX)"
  SYNTHETIC_XEX_PATH="$(create_synthetic_xex_fixture "${SYNTHETIC_TMP_DIR}")"
  python3 - "${SYNTHETIC_XEX_PATH}" <<'PYEOF'
import os
import stat
import struct
import sys

path = sys.argv[1]
data = open(path, "rb").read()
mode = stat.S_IMODE(os.stat(path).st_mode)
assert mode == 0o444, f"Expected read-only mode 0444, got {oct(mode)}"
magic, flags, pe_off, reserved, sec_off, hdr_cnt = struct.unpack_from(">IIIIII", data, 0)
assert magic == 0x58455832, f"Bad XEX2 magic: {hex(magic)}"
assert hdr_cnt == 7, f"Expected 7 optional headers, got {hdr_cnt}"
assert data[pe_off : pe_off + 2] == b"MZ", "Missing MZ header in PE payload"
assert data[pe_off + 0x80 : pe_off + 0x84] == b"PE\x00\x00", "Missing PE signature"
machine = struct.unpack_from("<H", data, pe_off + 0x84)[0]
assert machine == 0x01F2, f"Expected PowerPC machine 0x01F2, got {hex(machine)}"
print(
    f"Verified ephemeral synthetic XEX2 fixture ({len(data)} bytes, mode={oct(mode)}, "
    f"TitleID=584D0009, VdSwap=0x025B); will be removed by EXIT trap."
)
PYEOF

  log_info "Planned live execution parameters:"
  log_info "  Target app       : ${APP_PATH:-bundle_id:${BUNDLE_ID}}"
  log_info "  Virtual display  : ${VIRTUAL_DISPLAY_WIDTH}x${VIRTUAL_DISPLAY_HEIGHT} (agent_display)"
  log_info "  Recording dir    : ${RECORDING_DIR} (recording enabled: $((1 - NO_RECORDING)))"
  log_info "  Report output    : ${RECORDING_DIR}/cua_qa_report.json"
  log_info "  Read-only policy : games/ and SystemUpdate/ are NEVER accessed"
  log_info "Planned cua-driver command sequence:"
  cat <<EOF
  1. cua-driver permissions status --json
  2. cua-driver call start_session '{"session":"${SESSION_ID}"}'
  3. cua-driver call check_permissions '{"prompt":false,"session":"${SESSION_ID}"}'
  4. cua-driver call health_report '{"session":"${SESSION_ID}"}'
  5. cua-driver call agent_display '{"action":"create","width":${VIRTUAL_DISPLAY_WIDTH},"height":${VIRTUAL_DISPLAY_HEIGHT},"name":"${VIRTUAL_DISPLAY_NAME}","session":"${SESSION_ID}"}'
  6. [if recording] cua-driver call start_recording '{"output_dir":"${RECORDING_DIR}/trajectory","record_video":false,"session":"${SESSION_ID}"}'
  7. Scenario 01: cua-driver call launch_app + set_window_frame + get_window_state/verify_state (Operate Library + non-destructive Inspector probe for library.compatBadge, inspector.saveDataSection, inspector.dlcUpdatesSection)
  8. Scenario 02: cua-driver call invoke_menu ["View","Show Hardware Diagnostics"] -> diagnostics.sheet -> press_key escape -> absent
  9. Scenario 03: cua-driver call hotkey ["cmd",","] -> settings.tab.{graphics,audio,input,system} + mandatory & Sprint #12 controls (settings.neuralOpticalFlowToggle, settings.testRumbleButton, settings.systemLinkStatus) -> hotkey ["cmd","w"]
 10. Scenario 04: Launch ephemeral /tmp/xello_ui_qa_*/synthetic_loop.xex -> viewport.metalHost PRESENT & viewport.pauseHud + hud.swapDiscButton ABSENT (Zero-Gameplay-Glass)
 11. Scenario 05: cua-driver call invoke_menu ["Emulation","Pause / Resume"] -> viewport.pauseHud + hud.{resume,reset,stop,settings}Button PRESENT (+ hud.swapDiscButton probe) -> run_steps click hud.resumeButton -> viewport.pauseHud + hud.swapDiscButton ABSENT
 12. Scenario 06: cua-driver call invoke_menu ["Emulation","Stop"] -> viewport.metalHost + hud.swapDiscButton ABSENT & Library restored -> hotkey ["cmd","q"]
 13. Trap cleanup: stop_recording -> quit app -> remove agent_display -> end_session -> rm -rf /tmp/xello_ui_qa_*
EOF
  log_info "DRY-RUN PASSED."
  exit 0
fi

# ------------------------------------------------------------------------------
# Live Mode: Preflight, Isolated Virtual Display, Recording, 6 Scenarios, Report
# ------------------------------------------------------------------------------
validate_plan_contract

if ! command -v cua-driver >/dev/null 2>&1; then
  log_err "cua-driver binary not found on PATH. Install cua-driver >= 0.68.0 before running live UI QA."
  exit 1
fi

CUA_VERSION="$(cua-driver --version 2>/dev/null | head -n 1 || echo "unknown")"
REPORT_PATH="${RECORDING_DIR}/cua_qa_report.json"
SCREENSHOT_DIR="${RECORDING_DIR}/screenshots"
TRAJECTORY_DIR="${RECORDING_DIR}/trajectory"
mkdir -p "${RECORDING_DIR}" "${SCREENSHOT_DIR}"

# Helper: extract JSON object from cua-driver output (strips any telemetry banner lines).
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
    # Capture stderr too for diagnostics when a tool call fails.
    raw="$(cua-driver call "${tool}" "${args}" 2>&1 || true)"
    printf '%s\n' "${raw}" | extract_json_from_stdin || return 1
    return 0
  fi
  printf '%s\n' "${raw}" | extract_json_from_stdin
}

write_blocked_report() {
  local reason="$1"
  local acc="$2"
  local scr="$3"
  local health_overall="$4"
  python3 - "${REPORT_PATH}" "${BUNDLE_ID}" "${APP_PATH}" "${CUA_VERSION}" "${SESSION_ID}" \
    "${reason}" "${acc}" "${scr}" "${health_overall}" <<'PYEOF'
import datetime
import json
import sys

(
    report_path,
    bundle_id,
    app_path,
    cua_version,
    session_id,
    reason,
    acc,
    scr,
    health_overall,
) = sys.argv[1:10]

report = {
    "schema_version": "1.0",
    "suite": "xello-macos27-cua-ui-qa",
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "bundle_id": bundle_id,
    "app_path": app_path or None,
    "cua_driver_version": cua_version,
    "session_id": session_id,
    "status": "blocked_permissions",
    "error": reason,
    "permissions": {
        "accessibility": acc == "true",
        "screen_recording": scr == "true",
        "health_overall": health_overall,
    },
    "remediation": [
        "Run `cua-driver permissions grant` in an interactive macOS desktop session.",
        "Enable CuaDriver (/Applications/CuaDriver.app) under System Settings > Privacy & Security > Accessibility.",
        "Enable CuaDriver (/Applications/CuaDriver.app) under System Settings > Privacy & Security > Screen & System Audio Recording.",
        "Re-run `./tests/ui/run_cua_qa.sh`.",
    ],
    "summary": {
        "total_scenarios": 6,
        "passed": 0,
        "failed": 0,
        "skipped": 6,
    },
    "scenarios": [],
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
    log_err "Run 'cua-driver permissions grant' in an interactive macOS session to start CuaDriver and grant Accessibility + Screen Recording permissions."
    write_blocked_report "cua-driver daemon unreachable or not running" "false" "false" "failed"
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

cli_p = json.loads(sys.argv[1]) if sys.argv[1] else {}
tool_p = json.loads(sys.argv[2]) if sys.argv[2] else {}
health = json.loads(sys.argv[3]) if sys.argv[3] else {}

def unwrap(obj):
    if isinstance(obj, dict) and isinstance(obj.get("structuredContent"), dict):
        return obj["structuredContent"]
    return obj if isinstance(obj, dict) else {}

cli_p = unwrap(cli_p)
tool_p = unwrap(tool_p)
health = unwrap(health)

acc = tool_p.get("accessibility")
if acc is None:
    acc = cli_p.get("accessibility")
scr = tool_p.get("screen_recording")
if scr is None:
    scr = cli_p.get("screen_recording")

overall = health.get("overall", "unknown")
print(f"{'true' if acc is True else 'false'} {'true' if scr is True else 'false'} {overall}")
PYEOF
)"

read -r HAS_ACCESSIBILITY HAS_SCREEN_RECORDING HEALTH_OVERALL <<< "${PERM_EVAL}"
log_info "Permissions status: accessibility=${HAS_ACCESSIBILITY}, screen_recording=${HAS_SCREEN_RECORDING}, health=${HEALTH_OVERALL}"

if [[ "${HAS_ACCESSIBILITY}" != "true" || "${HAS_SCREEN_RECORDING}" != "true" ]]; then
  MISSING_LIST=""
  [[ "${HAS_ACCESSIBILITY}" != "true" ]] && MISSING_LIST="Accessibility"
  if [[ "${HAS_SCREEN_RECORDING}" != "true" ]]; then
    if [[ -n "${MISSING_LIST}" ]]; then
      MISSING_LIST="${MISSING_LIST} and Screen Recording"
    else
      MISSING_LIST="Screen Recording"
    fi
  fi
  log_err "Missing required macOS TCC permission(s) for CuaDriver: ${MISSING_LIST}."
  log_err "Action required (manual approval — Xello QA never bypasses macOS permissions):"
  log_err "  1. Run: cua-driver permissions grant"
  log_err "  2. In System Settings > Privacy & Security, enable CuaDriver (/Applications/CuaDriver.app)"
  log_err "     under BOTH Accessibility and Screen & System Audio Recording."
  log_err "  3. Re-run: ./tests/ui/run_cua_qa.sh"
  write_blocked_report "Missing required macOS TCC permission(s): ${MISSING_LIST}" \
    "${HAS_ACCESSIBILITY}" "${HAS_SCREEN_RECORDING}" "${HEALTH_OVERALL}"
  log_info "Wrote blocked status report to ${REPORT_PATH}"
  exit 2
fi

# Create isolated 1440x900 virtual agent_display so QA windows stay off the user's primary display.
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

# Optionally start trajectory recording.
if [[ ${NO_RECORDING} -eq 0 ]]; then
  rm -rf "${TRAJECTORY_DIR}"
  mkdir -p "${TRAJECTORY_DIR}"
  log_info "Starting cua-driver trajectory recording in ${TRAJECTORY_DIR}..."
  cua_call_json start_recording "{\"output_dir\":\"${TRAJECTORY_DIR}\",\"record_video\":false,\"session\":\"${SESSION_ID}\"}" >/dev/null || true
  REC_STATE_JSON="$(cua_call_json get_recording_state "{\"session\":\"${SESSION_ID}\"}" || echo '{}')"
  REC_ENABLED="$(python3 -c 'import json, sys; o=json.loads(sys.argv[1]); o=o.get("structuredContent", o); print("true" if o.get("enabled") else "false")' "${REC_STATE_JSON}" 2>/dev/null || echo "false")"
  if [[ "${REC_ENABLED}" != "true" ]]; then
    cua-driver recording start "${TRAJECTORY_DIR}" >/dev/null 2>&1 || true
  fi
  RECORDING_ACTIVE=1
fi

# Create ephemeral read-only synthetic XEX2 fixture in /tmp (cleaned up by EXIT trap).
SYNTHETIC_TMP_DIR="$(mktemp -d /tmp/xello_ui_qa_XXXXXX)"
SYNTHETIC_XEX_PATH="$(create_synthetic_xex_fixture "${SYNTHETIC_TMP_DIR}")"
log_info "Prepared ephemeral read-only synthetic XEX2 fixture: ${SYNTHETIC_XEX_PATH} (TitleID=584D0009)"

# Execute all 6 declarative scenarios using Python driver orchestration over cua-driver CLI,
# writing state PIDs back so the Bash EXIT trap always has live cleanup handles.
PID_STATE_FILE="${SYNTHETIC_TMP_DIR}/live_state.json"

set +e
python3 - \
  "${PLAN_PATH}" \
  "${REPORT_PATH}" \
  "${SCREENSHOT_DIR}" \
  "${TRAJECTORY_DIR}" \
  "${PID_STATE_FILE}" \
  "${SESSION_ID}" \
  "${BUNDLE_ID}" \
  "${APP_PATH}" \
  "${CUA_VERSION}" \
  "${VIRTUAL_DISPLAY_ID}" \
  "${VDISP_X}" \
  "${VDISP_Y}" \
  "${VDISP_W}" \
  "${VDISP_H}" \
  "${NO_RECORDING}" \
  "${SYNTHETIC_XEX_PATH}" \
  "${HAS_ACCESSIBILITY}" \
  "${HAS_SCREEN_RECORDING}" \
  "${HEALTH_OVERALL}" <<'PYEOF'
import datetime
import json
import os
import re
import subprocess
import sys
import time

(
    plan_path,
    report_path,
    screenshot_dir,
    trajectory_dir,
    pid_state_file,
    session_id,
    bundle_id,
    app_path,
    cua_version,
    virtual_display_id,
    vdisp_x,
    vdisp_y,
    vdisp_w,
    vdisp_h,
    no_recording,
    synthetic_xex_path,
    has_accessibility,
    has_screen_recording,
    health_overall,
) = sys.argv[1:20]

virtual_display_id = int(virtual_display_id)
vdisp_x = int(vdisp_x)
vdisp_y = int(vdisp_y)
vdisp_w = int(vdisp_w)
vdisp_h = int(vdisp_h)
recording_enabled = no_recording == "0"

with open(plan_path, "r", encoding="utf-8") as f:
    plan = json.load(f)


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
    try:
        parsed = parse_json_output(combined)
    except Exception as exc:
        raise RuntimeError(
            f"cua-driver call {tool} failed (rc={proc.returncode}): {exc}"
        ) from exc
    if proc.returncode != 0 and not parsed:
        raise RuntimeError(f"cua-driver call {tool} exited {proc.returncode}: {proc.stderr.strip()}")
    if isinstance(parsed, dict) and parsed.get("isError"):
        raise RuntimeError(f"cua-driver call {tool} returned error: {json.dumps(parsed)}")
    return parsed


def persist_live_state(pid, main_wid):
    with open(pid_state_file, "w", encoding="utf-8") as f:
        json.dump({"pid": pid, "main_window_id": main_wid}, f)


def list_app_windows(pid: int) -> list:
    res = cua_call("list_windows", {"pid": pid})
    wins = res.get("windows")
    if isinstance(wins, list):
        return wins
    return []


def wait_for_window(pid: int, timeout_s: float = 12.0, exclude_ids=None) -> dict:
    exclude_ids = set(exclude_ids or [])
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        wins = [
            w
            for w in list_app_windows(pid)
            if w.get("window_id") not in exclude_ids and (w.get("layer", 0) == 0)
        ]
        if wins:
            # Prefer largest area top-level window for main window, or newest non-excluded window.
            wins.sort(
                key=lambda w: (
                    w.get("bounds", {}).get("width", 0) * w.get("bounds", {}).get("height", 0)
                ),
                reverse=True,
            )
            return wins[0]
        time.sleep(0.25)
    raise RuntimeError(f"Timed out waiting for window belonging to pid={pid}")


def move_window_to_agent_display(pid: int, wid: int, width: int, height: int) -> None:
    w = min(width, max(640, vdisp_w - 40))
    h = min(height, max(480, vdisp_h - 40))
    x = vdisp_x + max(0, (vdisp_w - w) // 2)
    y = vdisp_y + max(0, (vdisp_h - h) // 2)
    cua_call(
        "set_window_frame",
        {"pid": pid, "window_id": wid, "x": x, "y": y, "width": w, "height": h},
    )


def snapshot_window(pid: int, wid: int, tag: str) -> tuple:
    shot_path = os.path.join(screenshot_dir, f"{tag}.png")
    state = cua_call(
        "get_window_state",
        {
            "pid": pid,
            "window_id": wid,
            "tree_format": "both",
            "max_elements": 2000,
            "max_depth": 40,
            "timeout_ms": 5000,
            "include_screenshot": True,
            "screenshot_out_file": shot_path,
        },
    )
    return state, shot_path


def find_identifier_in_snapshot(state: dict, identifier: str):
    """Locate an accessibilityIdentifier in elements, observations, or tree_markdown.

    Returns (found: bool, element_token: Optional[str]).
    Prioritizes exact AXIdentifier matches across all rows before any fallback checks.
    """
    snapshot_id = state.get("snapshot_id")

    for bucket in ("elements", "observations"):
        rows = state.get(bucket) or []
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            for key in ("identifier", "ax_identifier", "accessibility_identifier", "id", "raw_identifier"):
                val = row.get(key)
                if isinstance(val, str) and val == identifier:
                    tok = row.get("element_token")
                    if not tok and snapshot_id and row.get("element_index") is not None:
                        tok = f"{snapshot_id}:{row['element_index']}"
                    return True, tok

    pattern = re.compile(r"(?<![A-Za-z0-9_.-])" + re.escape(identifier) + r"(?![A-Za-z0-9_.-])")
    for bucket in ("elements", "observations"):
        rows = state.get(bucket) or []
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            for key in ("label", "title", "description", "help", "value"):
                val = row.get(key)
                if isinstance(val, str) and pattern.search(val):
                    tok = row.get("element_token")
                    if not tok and snapshot_id and row.get("element_index") is not None:
                        tok = f"{snapshot_id}:{row['element_index']}"
                    return True, tok

    md = state.get("tree_markdown") or ""
    if isinstance(md, str) and md:
        for line in md.splitlines():
            if pattern.search(line):
                m = re.search(r"\[(\d+)\]", line)
                tok = f"{snapshot_id}:{m.group(1)}" if (m and snapshot_id) else None
                return True, tok

    return False, None


def find_identifier_prefix_in_snapshot(state: dict, prefix: str):
    """Locate an exact accessibilityIdentifier or `<prefix>.<suffix>` match.

    Returns (found: bool, element_token: Optional[str], matched_id: Optional[str]).
    Used for parameterized identifiers like `library.compatBadge.<TITLE_ID>`,
    `library.item.<TITLE_ID>`, and `settings.testRumbleButton.<slot>`.
    """
    found, tok = find_identifier_in_snapshot(state, prefix)
    if found:
        return True, tok, prefix

    snapshot_id = state.get("snapshot_id")
    dot_prefix = prefix + "."
    for bucket in ("elements", "observations"):
        rows = state.get(bucket) or []
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            for key in ("identifier", "ax_identifier", "accessibility_identifier", "id", "raw_identifier"):
                val = row.get(key)
                if isinstance(val, str) and val.startswith(dot_prefix):
                    tok = row.get("element_token")
                    if not tok and snapshot_id and row.get("element_index") is not None:
                        tok = f"{snapshot_id}:{row['element_index']}"
                    return True, tok, val

    pattern = re.compile(
        r"(?<![A-Za-z0-9_.-])(" + re.escape(dot_prefix) + r"[A-Za-z0-9_.-]+)(?![A-Za-z0-9_.-])"
    )
    md = state.get("tree_markdown") or ""
    if isinstance(md, str) and md:
        for line in md.splitlines():
            m_id = pattern.search(line)
            if m_id:
                m_idx = re.search(r"\[(\d+)\]", line)
                tok = f"{snapshot_id}:{m_idx.group(1)}" if (m_idx and snapshot_id) else None
                return True, tok, m_id.group(1)

    return False, None, None


def find_element_by_label_in_snapshot(state: dict, label_text: str):
    """Locate a clickable element by exact label/title (e.g., toolbar 'Inspector' button)."""
    snapshot_id = state.get("snapshot_id")
    target_lower = label_text.strip().lower()
    for row in state.get("elements") or []:
        if not isinstance(row, dict):
            continue
        for key in ("label", "title", "description"):
            val = row.get(key)
            if isinstance(val, str) and val.strip().lower() == target_lower:
                tok = row.get("element_token")
                if not tok and snapshot_id and row.get("element_index") is not None:
                    tok = f"{snapshot_id}:{row['element_index']}"
                if tok:
                    return True, tok
    return False, None


def has_connected_controller_in_snapshot(state: dict) -> bool:
    """Detect if any settings.controllerSlot.* card reports a connected gamepad."""
    for bucket in ("elements", "observations"):
        for row in state.get(bucket) or []:
            if not isinstance(row, dict):
                continue
            ident = ""
            for key in ("identifier", "ax_identifier", "accessibility_identifier", "id"):
                val = row.get(key)
                if isinstance(val, str) and val.startswith("settings.controllerSlot."):
                    ident = val
                    break
            if not ident:
                continue
            summary = " ".join(
                str(row.get(k) or "") for k in ("value", "label", "title", "description")
            ).lower()
            if summary and "disconnected" not in summary and "awaiting gamecontroller" not in summary and "empty" not in summary:
                return True
    return False


def click_element_token(pid: int, wid: int, tok: str) -> dict:
    return cua_call(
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


def wait_for_assertions(
    pid: int,
    wid: int,
    tag: str,
    present_all=None,
    present_any_of=None,
    absent_all=None,
    require_non_truncated_for_absence: bool = False,
    timeout_s: float = 8.0,
):
    present_all = list(present_all or [])
    present_any_of = list(present_any_of or [])
    absent_all = list(absent_all or [])
    deadline = time.monotonic() + timeout_s
    last_failures = []
    last_state = None
    last_shot = None

    while time.monotonic() < deadline:
        state, shot = snapshot_window(pid, wid, tag)
        last_state, last_shot = state, shot
        failures = []

        for ident in present_all:
            found, _ = find_identifier_in_snapshot(state, ident)
            if not found:
                failures.append(f"expected PRESENT identifier '{ident}' not found")

        if present_any_of:
            if not any(find_identifier_in_snapshot(state, ident)[0] for ident in present_any_of):
                failures.append(
                    f"expected at least one of {present_any_of} to be PRESENT, none found"
                )

        if absent_all:
            if require_non_truncated_for_absence and state.get("truncated") is True:
                failures.append(
                    "AX tree truncated; cannot exhaustively prove absence of "
                    + ", ".join(absent_all)
                )
            else:
                for ident in absent_all:
                    found, _ = find_identifier_in_snapshot(state, ident)
                    if found:
                        failures.append(f"expected ABSENT identifier '{ident}' was PRESENT")

        if not failures:
            return state, shot
        last_failures = failures
        time.sleep(0.35)

    raise AssertionError("; ".join(last_failures))


def click_by_identifier(pid: int, wid: int, identifier: str, tag: str) -> dict:
    state, _ = snapshot_window(pid, wid, f"{tag}_preclick")
    found, tok = find_identifier_in_snapshot(state, identifier)
    if not found or not tok:
        raise AssertionError(
            f"Could not resolve snapshot-bound element_token for identifier '{identifier}'"
        )
    return cua_call(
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


def launch_xello(additional_args=None, urls=None, force_new_instance: bool = True) -> tuple:
    args = {}
    if app_path:
        args["name"] = app_path
    else:
        args["bundle_id"] = bundle_id
    if force_new_instance:
        args["creates_new_application_instance"] = True
    if additional_args:
        args["additional_arguments"] = list(additional_args)
    if urls:
        args["urls"] = list(urls)
    res = cua_call("launch_app", args)
    pid = res.get("pid")
    if not isinstance(pid, int) or pid <= 0:
        raise RuntimeError(f"launch_app did not return a valid pid: {json.dumps(res)}")
    win = wait_for_window(pid, timeout_s=12.0)
    wid = int(win["window_id"])
    persist_live_state(pid, wid)
    move_window_to_agent_display(pid, wid, 1120, 720)
    return pid, wid


scenarios_report = []
ctx = {"pid": None, "main_wid": None}


def run_scenario(sc_id: str, name: str, fn):
    t0 = time.monotonic()
    rec = {
        "id": sc_id,
        "name": name,
        "status": "passed",
        "duration_ms": 0,
        "checks": [],
        "screenshots": [],
        "error": None,
    }
    try:
        fn(rec)
    except Exception as exc:
        rec["status"] = "failed"
        rec["error"] = str(exc)
    rec["duration_ms"] = int((time.monotonic() - t0) * 1000)
    scenarios_report.append(rec)
    print(f"[ui-qa] Scenario {sc_id}: {rec['status'].upper()} ({rec['duration_ms']} ms)")
    if rec["error"]:
        print(f"[ui-qa]   Detail: {rec['error']}", file=sys.stderr)
    return rec["status"] == "passed"


# Scenario 01: Cold launch & Operate mode verification
def scenario_01(rec):
    pid, wid = launch_xello()
    ctx["pid"] = pid
    ctx["main_wid"] = wid
    # Deterministic verify_state check that main window exists.
    v = cua_call(
        "verify_state",
        {
            "pid": pid,
            "window_id": wid,
            "expect": [{"window": {"exists": True}}],
            "stable_samples": 2,
            "timeout_ms": 5000,
        },
    )
    rec["checks"].append({"check": "verify_state.main_window_exists", "result": v.get("status", "ok")})
    state_lib, shot = wait_for_assertions(
        pid,
        wid,
        "01_operate_library",
        present_any_of=["library.emptyState", "library.grid"],
        present_all=["library.search", "library.addFolderButton"],
        absent_all=[
            "viewport.metalHost",
            "viewport.pauseHud",
            "hud.swapDiscButton",
            "hardware.unsupportedView",
        ],
        require_non_truncated_for_absence=True,
    )
    rec["screenshots"].append(shot)
    rec["checks"].append(
        {
            "check": "operate_mode_identifiers",
            "present_any_of": ["library.emptyState", "library.grid"],
            "present_all": ["library.search", "library.addFolderButton"],
            "absent_all": [
                "viewport.metalHost",
                "viewport.pauseHud",
                "hud.swapDiscButton",
                "hardware.unsupportedView",
            ],
        }
    )

    # Sprint #12 non-destructive check: Library compatibility badges & Game Inspector sections
    # (inspector.saveDataSection, inspector.dlcUpdatesSection, library.compatBadge).
    grid_present, _ = find_identifier_in_snapshot(state_lib, "library.grid")
    if grid_present:
        badge_found, _, badge_id = find_identifier_prefix_in_snapshot(state_lib, "library.compatBadge")
        rec["checks"].append(
            {
                "check": "library.compatBadge_grid_probe",
                "status": "passed",
                "state": "present" if badge_found else "not_shown_untested_or_non_matrix_titles",
                "matched_id": badge_id,
            }
        )
        tile_found, tile_tok, tile_id = find_identifier_prefix_in_snapshot(state_lib, "library.item")
        inspector_was_open, _ = find_identifier_in_snapshot(state_lib, "library.inspector")
        inspector_opened_by_qa = False
        if tile_found and tile_tok:
            click_element_token(pid, wid, tile_tok)
            time.sleep(0.25)
            state_after_select, _ = snapshot_window(pid, wid, "01_after_tile_select")
            inspector_now_open, _ = find_identifier_in_snapshot(state_after_select, "library.inspector")
            if not inspector_now_open:
                insp_btn_found, insp_btn_tok = find_element_by_label_in_snapshot(
                    state_after_select, "Inspector"
                )
                if insp_btn_found and insp_btn_tok:
                    click_element_token(pid, wid, insp_btn_tok)
                    inspector_opened_by_qa = True
                    inspector_now_open = True
            if inspector_now_open:
                state_insp, shot_insp = wait_for_assertions(
                    pid,
                    wid,
                    "01_inspector_sections",
                    present_all=[
                        "library.inspector",
                        "inspector.saveDataSection",
                        "inspector.dlcUpdatesSection",
                    ],
                    timeout_s=6.0,
                )
                rec["screenshots"].append(shot_insp)
                insp_badge_found, _, insp_badge_id = find_identifier_prefix_in_snapshot(
                    state_insp, "library.compatBadge"
                )
                if not insp_badge_found:
                    raise AssertionError(
                        "Expected 'library.compatBadge' (or 'library.compatBadge.<TITLE_ID>') in Game Inspector"
                    )
                rec["checks"].append(
                    {
                        "check": "sprint12_inspector_sections_and_compat_badge",
                        "status": "passed",
                        "selected_tile": tile_id,
                        "present_all": ["inspector.saveDataSection", "inspector.dlcUpdatesSection"],
                        "compat_badge_id": insp_badge_id,
                    }
                )
            else:
                rec["checks"].append(
                    {
                        "check": "sprint12_inspector_sections_and_compat_badge",
                        "status": "passed",
                        "state": "inspector_toggle_unavailable",
                    }
                )
            if inspector_opened_by_qa and not inspector_was_open:
                state_restore, _ = snapshot_window(pid, wid, "01_inspector_restore")
                btn_found, btn_tok = find_element_by_label_in_snapshot(state_restore, "Inspector")
                if btn_found and btn_tok:
                    click_element_token(pid, wid, btn_tok)
                    time.sleep(0.2)
    else:
        rec["checks"].append(
            {
                "check": "sprint12_library_and_inspector_probe",
                "status": "passed",
                "state": "skipped_empty_library",
                "identifiers": [
                    "library.compatBadge",
                    "inspector.saveDataSection",
                    "inspector.dlcUpdatesSection",
                ],
            }
        )


# Scenario 02: Hardware Diagnostics sheet
def scenario_02(rec):
    pid, wid = ctx["pid"], ctx["main_wid"]
    cua_call("invoke_menu", {"pid": pid, "window_id": wid, "path": ["View", "Show Hardware Diagnostics"]})
    _, shot_open = wait_for_assertions(
        pid, wid, "02_diagnostics_open", present_all=["diagnostics.sheet"]
    )
    rec["screenshots"].append(shot_open)
    rec["checks"].append({"check": "diagnostics.sheet_mounted", "status": "passed"})

    cua_call(
        "press_key",
        {"target": {"kind": "window", "pid": pid, "window_id": wid}, "key": "escape"},
    )
    try:
        _, shot_closed = wait_for_assertions(
            pid,
            wid,
            "02_diagnostics_closed",
            absent_all=["diagnostics.sheet"],
            require_non_truncated_for_absence=True,
            timeout_s=3.5,
        )
    except AssertionError:
        click_by_identifier(pid, wid, "diagnostics.closeButton", "02_diagnostics_close")
        _, shot_closed = wait_for_assertions(
            pid,
            wid,
            "02_diagnostics_closed",
            absent_all=["diagnostics.sheet"],
            require_non_truncated_for_absence=True,
            timeout_s=5.0,
        )
    rec["screenshots"].append(shot_closed)
    rec["checks"].append({"check": "diagnostics.sheet_dismissed", "status": "passed"})


# Scenario 03: Native Settings window (Cmd+,)
def scenario_03(rec):
    pid, wid = ctx["pid"], ctx["main_wid"]
    before_ids = {w["window_id"] for w in list_app_windows(pid)}
    cua_call(
        "hotkey",
        {"target": {"kind": "window", "pid": pid, "window_id": wid}, "keys": ["cmd", ","]},
    )
    try:
        settings_win = wait_for_window(pid, timeout_s=4.0, exclude_ids=before_ids)
    except RuntimeError:
        cua_call("invoke_menu", {"pid": pid, "window_id": wid, "path": ["Xello", "Settings..."]})
        settings_win = wait_for_window(pid, timeout_s=6.0, exclude_ids=before_ids)
    swid = int(settings_win["window_id"])
    move_window_to_agent_display(pid, swid, 620, 580)

    # Graphics tab (assert inner controls including Sprint #1 readbackModePicker & resolutionScalePicker
    # plus Sprint #12 opt-in settings.neuralOpticalFlowToggle)
    click_by_identifier(pid, swid, "settings.tab.graphics", "03_tab_graphics")
    _, shot_g = wait_for_assertions(
        pid,
        swid,
        "03_settings_graphics",
        present_all=[
            "settings.tab.graphics",
            "settings.upscalerPicker",
            "settings.edramModePicker",
            "settings.readbackModePicker",
            "settings.resolutionScalePicker",
            "settings.hdrToggle",
            "settings.neuralOpticalFlowToggle",
        ],
    )
    rec["screenshots"].append(shot_g)
    rec["checks"].append(
        {
            "check": "settings.tab.graphics",
            "status": "passed",
            "sprint12_verified": ["settings.neuralOpticalFlowToggle"],
        }
    )

    # Audio tab (assert tab-specific inner controls, not just the tab bar label)
    click_by_identifier(pid, swid, "settings.tab.audio", "03_tab_audio")
    _, shot_a = wait_for_assertions(
        pid,
        swid,
        "03_settings_audio",
        present_all=[
            "settings.tab.audio",
            "settings.audioForceStereoToggle",
            "settings.audioMuteToggle",
        ],
    )
    rec["screenshots"].append(shot_a)
    rec["checks"].append({"check": "settings.tab.audio", "status": "passed"})

    # Input tab (+ Sprint #12 settings.testRumbleButton + Sprint #13 anti-drift deadzone sliders)
    click_by_identifier(pid, swid, "settings.tab.input", "03_tab_input")
    state_i, shot_i = wait_for_assertions(
        pid,
        swid,
        "03_settings_input",
        present_all=[
            "settings.tab.input",
            "settings.rumbleToggle",
            "settings.leftDeadzoneSlider",
            "settings.rightDeadzoneSlider",
            "settings.triggerThresholdSlider",
            "settings.guideButtonSettings",
        ],
    )
    rumble_btn_found, _, rumble_btn_id = find_identifier_prefix_in_snapshot(
        state_i, "settings.testRumbleButton"
    )
    controller_connected = has_connected_controller_in_snapshot(state_i)
    if controller_connected and not rumble_btn_found:
        raise AssertionError(
            "Expected 'settings.testRumbleButton' to be PRESENT in Settings > Input when a controller is connected"
        )
    rec["screenshots"].append(shot_i)
    rec["checks"].append(
        {
            "check": "settings.tab.input",
            "status": "passed",
            "test_rumble_button": "present" if rumble_btn_found else "not_mounted_no_connected_controller",
            "matched_id": rumble_btn_id,
            "controller_connected": controller_connected,
        }
    )

    # System tab (assert Sprint #1 licenseMaskPicker + AOT/shader cache + Sprint #12 settings.systemLinkStatus)
    click_by_identifier(pid, swid, "settings.tab.system", "03_tab_system")
    _, shot_s = wait_for_assertions(
        pid,
        swid,
        "03_settings_system",
        present_all=[
            "settings.tab.system",
            "settings.aotCacheToggle",
            "settings.shaderCacheToggle",
            "settings.licenseMaskPicker",
            "settings.clearAotCacheButton",
            "settings.networkModePicker",
            "settings.systemLinkStatus",
        ],
    )
    rec["screenshots"].append(shot_s)
    rec["checks"].append(
        {
            "check": "settings.tab.system",
            "status": "passed",
            "sprint12_verified": ["settings.systemLinkStatus"],
        }
    )

    # Close Settings window cleanly
    cua_call(
        "hotkey",
        {"target": {"kind": "window", "pid": pid, "window_id": swid}, "keys": ["cmd", "w"]},
    )
    rec["checks"].append({"check": "settings_window_closed", "status": "passed"})


# Scenario 04: Synthetic read-only /tmp XEX launch -> Experience mode (Zero-Gameplay-Glass)
def scenario_04(rec):
    pid, wid = ctx["pid"], ctx["main_wid"]
    launched_via = "urls"
    try:
        cua_call(
            "launch_app",
            (
                {"name": app_path, "urls": [f"file://{synthetic_xex_path}"]}
                if app_path
                else {"bundle_id": bundle_id, "urls": [f"file://{synthetic_xex_path}"]}
            ),
        )
        wait_for_assertions(
            pid, wid, "04_experience_url_probe", present_all=["viewport.metalHost"], timeout_s=2.5
        )
    except Exception:
        # Fallback to deterministic --open <path> argument on a clean launch when .xex UTType
        # is not registered via LaunchServices CFBundleDocumentTypes.
        launched_via = "additional_arguments:--open"
        cua_call(
            "hotkey",
            {"target": {"kind": "window", "pid": pid, "window_id": wid}, "keys": ["cmd", "q"]},
        )
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and list_app_windows(pid):
            time.sleep(0.2)
        pid, wid = launch_xello(additional_args=["--open", synthetic_xex_path], force_new_instance=True)
        ctx["pid"] = pid
        ctx["main_wid"] = wid

    _, shot = wait_for_assertions(
        pid,
        wid,
        "04_experience_zero_glass",
        present_all=["viewport.metalHost"],
        absent_all=[
            "viewport.pauseHud",
            "hud.resumeButton",
            "hud.resetButton",
            "hud.stopButton",
            "hud.settingsButton",
            "hud.swapDiscButton",
            "viewport.perfHud",
        ],
        require_non_truncated_for_absence=True,
        timeout_s=10.0,
    )
    rec["screenshots"].append(shot)
    rec["checks"].append(
        {
            "check": "experience_mode_zero_gameplay_glass",
            "launched_via": launched_via,
            "viewport_metal_host": "present",
            "viewport_pause_hud": "absent",
            "hud_swap_disc_button": "absent",
        }
    )


# Scenario 05: Pause HUD mount & unmount cycle
def scenario_05(rec):
    pid, wid = ctx["pid"], ctx["main_wid"]
    cua_call("invoke_menu", {"pid": pid, "window_id": wid, "path": ["Emulation", "Pause / Resume"]})
    state_paused, shot_paused = wait_for_assertions(
        pid,
        wid,
        "05_pause_hud_mounted",
        present_all=[
            "viewport.metalHost",
            "viewport.pauseHud",
            "hud.resumeButton",
            "hud.resetButton",
            "hud.stopButton",
            "hud.settingsButton",
        ],
    )
    swap_btn_found, _ = find_identifier_in_snapshot(state_paused, "hud.swapDiscButton")
    rec["screenshots"].append(shot_paused)
    rec["checks"].append(
        {
            "check": "pause_hud_and_buttons_mounted",
            "status": "passed",
            "hud_swap_disc_button_paused": "present" if swap_btn_found else "absent_single_disc_fixture",
        }
    )

    click_by_identifier(pid, wid, "hud.resumeButton", "05_click_resume")
    _, shot_resumed = wait_for_assertions(
        pid,
        wid,
        "05_pause_hud_unmounted",
        present_all=["viewport.metalHost"],
        absent_all=[
            "viewport.pauseHud",
            "hud.resumeButton",
            "hud.resetButton",
            "hud.stopButton",
            "hud.settingsButton",
            "hud.swapDiscButton",
        ],
        require_non_truncated_for_absence=True,
    )
    rec["screenshots"].append(shot_resumed)
    rec["checks"].append(
        {
            "check": "pause_hud_unmounted_on_resume",
            "status": "passed",
            "hud_swap_disc_button_unpaused": "absent",
        }
    )


# Scenario 06: Clean session teardown & clean app quit
def scenario_06(rec):
    pid, wid = ctx["pid"], ctx["main_wid"]
    cua_call("invoke_menu", {"pid": pid, "window_id": wid, "path": ["Emulation", "Stop"]})
    _, shot_stopped = wait_for_assertions(
        pid,
        wid,
        "06_library_restored",
        present_any_of=["library.emptyState", "library.grid"],
        present_all=["library.search", "library.addFolderButton"],
        absent_all=["viewport.metalHost", "viewport.pauseHud", "hud.swapDiscButton"],
        require_non_truncated_for_absence=True,
    )
    rec["screenshots"].append(shot_stopped)
    rec["checks"].append({"check": "emulation_stop_restores_library", "status": "passed"})

    cua_call(
        "hotkey",
        {"target": {"kind": "window", "pid": pid, "window_id": wid}, "keys": ["cmd", "q"]},
    )
    deadline = time.monotonic() + 8.0
    process_exited = False
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            process_exited = True
            break
        except PermissionError:
            pass
        time.sleep(0.25)
    remaining = list_app_windows(pid)
    if remaining:
        raise AssertionError(f"Expected 0 remaining windows after Cmd+Q, found {len(remaining)}")
    if not process_exited:
        raise AssertionError(f"Expected process pid={pid} to exit cleanly after Cmd+Q")
    persist_live_state(None, None)
    rec["checks"].append({"check": "clean_app_quit", "status": "passed"})


all_ok = True
ordered = [
    ("01_cold_launch_operate_mode", "Cold launch and Operate mode verification", scenario_01),
    ("02_hardware_diagnostics_sheet", "Hardware Diagnostics sheet open and Esc dismiss", scenario_02),
    ("03_native_settings_window", "Native Settings window tabs and controls", scenario_03),
    ("04_synthetic_xex_experience_zero_glass", "Synthetic read-only XEX launch and Zero-Gameplay-Glass verification", scenario_04),
    ("05_pause_hud_mount_unmount_cycle", "Pause HUD mount and Resume unmount cycle", scenario_05),
    ("06_clean_session_teardown_and_quit", "Clean session teardown and app quit", scenario_06),
]

for idx, (sc_id, sc_name, fn) in enumerate(ordered):
    if idx > 0 and ctx["pid"] is None:
        scenarios_report.append(
            {
                "id": sc_id,
                "name": sc_name,
                "status": "skipped",
                "duration_ms": 0,
                "checks": [],
                "screenshots": [],
                "error": "Skipped because cold launch did not establish an active window.",
            }
        )
        all_ok = False
        continue
    if not run_scenario(sc_id, sc_name, fn):
        all_ok = False
        if idx == 0:
            ctx["pid"] = None

passed_n = sum(1 for s in scenarios_report if s["status"] == "passed")
failed_n = sum(1 for s in scenarios_report if s["status"] == "failed")
skipped_n = sum(1 for s in scenarios_report if s["status"] == "skipped")

report = {
    "schema_version": "1.0",
    "suite": plan["suite"],
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "bundle_id": bundle_id,
    "app_path": app_path or None,
    "cua_driver_version": cua_version,
    "session_id": session_id,
    "virtual_display": {
        "display_id": virtual_display_id,
        "x": vdisp_x,
        "y": vdisp_y,
        "width": vdisp_w,
        "height": vdisp_h,
    },
    "recording": {
        "enabled": recording_enabled,
        "dir": trajectory_dir if recording_enabled else None,
    },
    "permissions": {
        "accessibility": has_accessibility == "true",
        "screen_recording": has_screen_recording == "true",
        "health_overall": health_overall,
    },
    "synthetic_fixture": {
        "title_id": "584D0009",
        "read_only": True,
        "games_dir_untouched": True,
        "system_update_dir_untouched": True,
    },
    "contract_coverage": {
        "normative_menu_paths_count": len(plan["normative_menu_paths"]),
        "mandatory_accessibility_identifiers_count": len(
            plan["mandatory_accessibility_identifiers"]
        ),
        "sprint12_accessibility_identifiers_count": len(
            plan.get("sprint12_accessibility_identifiers", [])
        ),
    },
    "status": "passed" if all_ok else "failed",
    "summary": {
        "total_scenarios": len(scenarios_report),
        "passed": passed_n,
        "failed": failed_n,
        "skipped": skipped_n,
        "total_duration_ms": sum(s["duration_ms"] for s in scenarios_report),
    },
    "scenarios": scenarios_report,
}

with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
    f.write("\n")

sys.exit(0 if all_ok else 1)
PYEOF
RUNNER_RC=$?
set -e

# Sync live PID/window handles written by Python back into Bash so trap cleanup tears down any survivor.
if [[ -f "${PID_STATE_FILE}" ]]; then
  LIVE_STATE="$(python3 -c 'import json, sys; d=json.load(open(sys.argv[1])); print(d.get("pid") or "", d.get("main_window_id") or "")' "${PID_STATE_FILE}" 2>/dev/null || true)"
  read -r APP_PID MAIN_WINDOW_ID <<< "${LIVE_STATE}" || true
fi

log_info "Structured QA report written to ${REPORT_PATH}"
if [[ ${RUNNER_RC} -eq 0 ]]; then
  log_info "ALL 6 CUA-DRIVER GUI QA SCENARIOS PASSED."
else
  log_err "One or more GUI QA scenarios failed (exit=${RUNNER_RC}). Inspect ${REPORT_PATH}."
fi

exit "${RUNNER_RC}"
