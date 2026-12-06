#!/usr/bin/env bash
# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Phase 9 Hardened Runtime Signing, Developer ID Export & Apple Notarization
# pipeline for Xello (com.xello.emulator) on macOS 27 Apple Silicon.
#
# Honors ADR-1, ADR-4, ADR-5, and Apple's CDHash notarization rule:
#   - Strictly refuses to submit to Apple Notary unless --execute is passed.
#   - Uses `xcodebuild -exportArchive` (NOT `asc xcode export`) for Developer ID.
#   - Verifies Hardened Runtime, Timestamp, Developer ID Team ID parity across
#     Xello.app AND all 3 embedded LGPL-2.1 dylibs (libmspack, libavutil,
#     libavcodec), `com.apple.security.cs.allow-jit = true`, and active Library
#     Validation (never `disable-library-validation`).
#   - Enforces strict bundle hygiene: ZERO retail game assets, SystemUpdate
#     assets, or .local-baselines artifacts anywhere in .xcarchive or Xello.app.
#
# Usage:
#   ./scripts/package_dmg.sh --dry-run [--team-id TEAMID] [--identity "Developer ID Application: ..."]
#   ./scripts/package_dmg.sh --preflight-only [--scan-bundle PATH]
#   ./scripts/package_dmg.sh --execute --team-id TEAMID [--identity "Developer ID Application: ..."]

set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

MODE=""
TEAM_ID="${XELLO_TEAM_ID:-}"
SIGN_IDENTITY="${XELLO_DEVELOPER_ID:-}"
OUT_DIR="${REPO_ROOT}/.asc/artifacts"
SCAN_BUNDLE_TARGET=""
ALLOW_BELOW_V1_GATE=0

PROJECT_PATH="${REPO_ROOT}/Xello.xcodeproj"
SCHEME="XelloApp"
EXPORT_PLIST_TEMPLATE="${REPO_ROOT}/packaging/ExportOptions.developer-id.plist"
LICENSES_FILE="${REPO_ROOT}/packaging/THIRD_PARTY_LICENSES.md"
COMPAT_MATRIX_FILE="${REPO_ROOT}/docs/COMPATIBILITY_MATRIX.toml"
LIBMSPACK_LICENSE="${REPO_ROOT}/third_party/libmspack/libmspack/COPYING.LIB"
FFMPEG_LICENSE="${REPO_ROOT}/third_party/ffmpeg-xma/COPYING.LGPLv2.1"

usage() {
  cat <<'EOF'
Xello Developer ID Release Packaging & Apple Notarization Pipeline

Modes (exactly one required):
  --dry-run         Validate packaging inputs and print the full release plan
                    without touching Keychain, archiving, or submitting to Notary.
  --preflight-only  Run live toolchain/auth/Developer ID identity preflight checks
                    and bundle hygiene verification (never submits to Notary).
  --execute         Execute full archive -> Developer ID export -> codesign/hygiene
                    verification -> UDZO DMG creation -> DMG signing -> Apple Notary
                    submission -> stapling -> Gatekeeper spctl verification.

Options:
  --team-id ID           10-character Apple Developer Team ID (or env XELLO_TEAM_ID).
  --identity NAME        Full "Developer ID Application: ..." signing identity
                         (or env XELLO_DEVELOPER_ID; auto-detected in --execute if unique).
  --output-dir DIR       Output directory for archive/export/DMG (default: .asc/artifacts).
  --scan-bundle P        Run the strict bundle hygiene scanner against path P.
  --preview              Explicitly acknowledge a pre-v1.0 preview artifact when
                         docs/COMPATIBILITY_MATRIX.toml has v1_release_gate_active=true
                         and fewer than target_playable_count (40) playable titles.
  --allow-below-v1-gate  Alias for --preview (required for --execute below v1.0 floor).
  -h, --help             Show this help text.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      [[ -z "${MODE}" ]] || { echo "[package_dmg] Error: Specify only one mode." >&2; exit 2; }
      MODE="dry-run"
      shift
      ;;
    --preflight-only)
      [[ -z "${MODE}" ]] || { echo "[package_dmg] Error: Specify only one mode." >&2; exit 2; }
      MODE="preflight-only"
      shift
      ;;
    --execute)
      [[ -z "${MODE}" ]] || { echo "[package_dmg] Error: Specify only one mode." >&2; exit 2; }
      MODE="execute"
      shift
      ;;
    --team-id)
      [[ $# -ge 2 ]] || { echo "[package_dmg] Error: --team-id requires an argument." >&2; exit 2; }
      TEAM_ID="$2"
      shift 2
      ;;
    --identity)
      [[ $# -ge 2 ]] || { echo "[package_dmg] Error: --identity requires an argument." >&2; exit 2; }
      SIGN_IDENTITY="$2"
      shift 2
      ;;
    --output-dir)
      [[ $# -ge 2 ]] || { echo "[package_dmg] Error: --output-dir requires an argument." >&2; exit 2; }
      OUT_DIR="$2"
      shift 2
      ;;
    --scan-bundle)
      [[ $# -ge 2 ]] || { echo "[package_dmg] Error: --scan-bundle requires an argument." >&2; exit 2; }
      SCAN_BUNDLE_TARGET="$2"
      shift 2
      ;;
    --preview|--allow-below-v1-gate)
      ALLOW_BELOW_V1_GATE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[package_dmg] Error: Unknown option '$1'." >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${MODE}" ]]; then
  echo "[package_dmg] Error: Refusing to run without an explicit mode (--dry-run, --preflight-only, or --execute)." >&2
  usage >&2
  exit 2
fi

ARCHIVE_PATH="${OUT_DIR}/Xello.xcarchive"
EXPORT_DIR="${OUT_DIR}/export"
APP_PATH="${EXPORT_DIR}/Xello.app"
DMG_STAGE_DIR="${OUT_DIR}/dmg_stage"
DMG_PATH="${OUT_DIR}/Xello.dmg"
RESOLVED_PLIST="${OUT_DIR}/ExportOptions.resolved.plist"

lint_plist() {
  local plist_file="$1"
  if [[ -x "/usr/bin/plutil" ]]; then
    /usr/bin/plutil -lint "${plist_file}" >/dev/null
  else
    python3 -c 'import pathlib, plistlib, sys; plistlib.loads(pathlib.Path(sys.argv[1]).read_bytes())' "${plist_file}"
  fi
}

extract_plist_key() {
  local plist_file="$1"
  local key="$2"
  if [[ -x "/usr/bin/plutil" ]]; then
    /usr/bin/plutil -extract "${key}" raw -o - "${plist_file}"
  else
    python3 -c 'import pathlib, plistlib, sys
data = plistlib.loads(pathlib.Path(sys.argv[1]).read_bytes())
val = data.get(sys.argv[2])
if val is None:
    sys.exit(1)
print(val)' "${plist_file}" "${key}"
  fi
}

replace_plist_string() {
  local plist_file="$1"
  local key="$2"
  local val="$3"
  if [[ -x "/usr/bin/plutil" ]]; then
    /usr/bin/plutil -replace "${key}" -string "${val}" "${plist_file}"
  else
    python3 -c 'import pathlib, plistlib, sys
p = pathlib.Path(sys.argv[1])
data = plistlib.loads(p.read_bytes())
data[sys.argv[2]] = sys.argv[3]
p.write_bytes(plistlib.dumps(data, fmt=plistlib.FMT_XML))' "${plist_file}" "${key}" "${val}"
  fi
}

validate_static_packaging_inputs() {
  echo "[package_dmg] Validating static packaging inputs..."
  if [[ ! -f "${EXPORT_PLIST_TEMPLATE}" ]]; then
    echo "[package_dmg] Error: Missing ${EXPORT_PLIST_TEMPLATE}" >&2
    exit 1
  fi
  lint_plist "${EXPORT_PLIST_TEMPLATE}"
  if [[ ! -f "${LICENSES_FILE}" ]]; then
    echo "[package_dmg] Error: Missing ${LICENSES_FILE}" >&2
    exit 1
  fi
  if [[ ! -s "${LIBMSPACK_LICENSE}" ]]; then
    if [[ "${MODE}" == "dry-run" ]]; then
      echo "[package_dmg] [DRY-RUN] Missing submodule checkout for ${LIBMSPACK_LICENSE} (run 'git submodule update --init --recursive')."
    else
      echo "[package_dmg] Error: Missing verbatim LGPL-2.1 license ${LIBMSPACK_LICENSE}" >&2
      echo "[package_dmg] Hint: Run 'git submodule update --init --recursive' to populate third_party/ submodules." >&2
      exit 1
    fi
  fi
  if [[ ! -s "${FFMPEG_LICENSE}" ]]; then
    if [[ "${MODE}" == "dry-run" ]]; then
      echo "[package_dmg] [DRY-RUN] Missing submodule checkout for ${FFMPEG_LICENSE} (run 'git submodule update --init --recursive')."
    else
      echo "[package_dmg] Error: Missing verbatim LGPL-2.1 license ${FFMPEG_LICENSE}" >&2
      echo "[package_dmg] Hint: Run 'git submodule update --init --recursive' to populate third_party/ submodules." >&2
      exit 1
    fi
  fi
  if [[ ! -f "${REPO_ROOT}/app/Xello.entitlements" ]]; then
    echo "[package_dmg] Error: Missing app/Xello.entitlements" >&2
    exit 1
  fi
  lint_plist "${REPO_ROOT}/app/Xello.entitlements"

  # Verify entitlements template grants ONLY com.apple.security.cs.allow-jit = true
  # (never disable-library-validation, allow-unsigned-executable-memory, app-sandbox, etc.).
  python3 - "${REPO_ROOT}/app/Xello.entitlements" <<'PYEOF'
import pathlib
import plistlib
import sys

ent_path = pathlib.Path(sys.argv[1])
ent = plistlib.loads(ent_path.read_bytes())
expected = {"com.apple.security.cs.allow-jit": True}
if ent != expected:
    raise SystemExit(
        f"[package_dmg] Error: {ent_path} must contain ONLY {expected!r}, got {ent!r}"
    )
PYEOF

  # Verify docs/COMPATIBILITY_MATRIX.toml exists and evaluate v1_release_gate_active honesty gate.
  if [[ ! -s "${COMPAT_MATRIX_FILE}" ]]; then
    echo "[package_dmg] Error: Missing required compatibility matrix ${COMPAT_MATRIX_FILE}" >&2
    exit 1
  fi
  check_v1_compatibility_release_gate

  # Confirm ExportOptions template specifies method=developer-id.
  local method_val
  method_val="$(extract_plist_key "${EXPORT_PLIST_TEMPLATE}" method)"
  if [[ "${method_val}" != "developer-id" ]]; then
    echo "[package_dmg] Error: Expected method=developer-id in ${EXPORT_PLIST_TEMPLATE}, got '${method_val}'." >&2
    exit 1
  fi
  echo "[package_dmg] Static packaging inputs OK."
}

# Compatibility honesty gate: reads docs/COMPATIBILITY_MATRIX.toml and prevents an accidental
# v1.0.0 public release when v1_release_gate_active = true and playable < target_playable_count (40).
check_v1_compatibility_release_gate() {
  python3 - "${COMPAT_MATRIX_FILE}" "${MODE}" "${ALLOW_BELOW_V1_GATE}" <<'PYEOF'
import pathlib
import sys
import tomllib

matrix_path = pathlib.Path(sys.argv[1])
mode = sys.argv[2]
allow_below = sys.argv[3] == "1"

doc = tomllib.loads(matrix_path.read_text(encoding="utf-8"))
meta = doc.get("meta")
titles = doc.get("titles")
if not isinstance(meta, dict) or not isinstance(titles, list):
    raise SystemExit(f"[package_dmg] Error: Invalid TOML schema in {matrix_path}")

gate_active = bool(meta.get("v1_release_gate_active", True))
target_playable = int(meta.get("target_playable_count", 40))
total_titles = int(meta.get("total_titles", len(titles)))

counts = {}
for entry in titles:
    st = str(entry.get("status", "untested"))
    counts[st] = counts.get(st, 0) + 1
playable = counts.get("playable", 0)

breakdown = ", ".join(
    f"{k}={counts.get(k, 0)}" for k in ("in_game", "menus", "booting", "none", "untested") if counts.get(k, 0)
)
print(
    f"[package_dmg] Compatibility gate: playable={playable}/{total_titles} "
    f"(v1.0 floor={target_playable}, v1_release_gate_active={str(gate_active).lower()}"
    + (f"; {breakdown}" if breakdown else "")
    + ")"
)

if gate_active and playable < target_playable:
    if mode == "execute":
        if not allow_below:
            raise SystemExit(
                f"[package_dmg] ERROR: v1_release_gate_active=true in {matrix_path} and only "
                f"{playable}/{target_playable} titles have status='playable'. "
                "Refusing to build an accidental v1.0.0 release DMG below the compatibility floor. "
                "Pass --preview or --allow-below-v1-gate explicitly for a pre-v1.0 preview build."
            )
        print(
            f"[package_dmg] NOTICE: Proceeding with pre-v1.0 preview build "
            f"(--preview / --allow-below-v1-gate explicitly set; playable={playable}/{target_playable})."
        )
    else:
        print(
            f"[package_dmg] WARNING: v1_release_gate_active=true and playable={playable} < "
            f"v1.0 floor ({target_playable}). Public v1.0.0 release is BLOCKED; --execute "
            "requires --preview or --allow-below-v1-gate until >= 40 titles reach 'playable'."
        )
PYEOF
}

# Strict bundle hygiene gate: rejects ANY retail game file, SystemUpdate asset,
# or local baseline artifact anywhere inside an archive or app bundle.
scan_bundle_hygiene() {
  local target="$1"
  if [[ ! -e "${target}" ]]; then
    echo "[package_dmg] Error: Hygiene scan target does not exist: ${target}" >&2
    exit 1
  fi
  echo "[package_dmg] Running strict bundle hygiene scan on: ${target}"

  local forbidden_hits
  forbidden_hits="$(find "${target}" \( \
      -iname '*.iso' -o \
      -iname '*.xiso' -o \
      -iname '*.xex' -o \
      -iname '*.lex' -o \
      -iname '*.xzp' -o \
      -iname '*.xtt' -o \
      -iname '*.zar' -o \
      -iname '*.god' -o \
      -iname '*.svod' -o \
      -iname '*.gputrace' -o \
      -iname '*.memgraph' -o \
      -iname '*.xlaot' -o \
      -iname '*.mtl4archive' -o \
      -iname 'FFFE07DF*' -o \
      -name 'games' -o \
      -name 'SystemUpdate' -o \
      -name '.local-baselines' -o \
      -name '.DS_Store' \
    \) -print)"

  if [[ -n "${forbidden_hits}" ]]; then
    echo "[package_dmg] FATAL: Forbidden game/system-update/baseline/.DS_Store artifacts detected inside bundle:" >&2
    echo "${forbidden_hits}" >&2
    exit 1
  fi

  local app_root=""
  if [[ "${target}" == *.app ]]; then
    app_root="${target}"
  elif [[ -d "${target}/Products/Applications/Xello.app" ]]; then
    app_root="${target}/Products/Applications/Xello.app"
  fi

  # Reject any .DS_Store files inside Xello.app/Contents/Resources/ and scan Release
  # Mach-O binaries for leaked local host /Users/ path strings (binary privacy gate).
  if [[ -n "${app_root}" && -d "${app_root}" ]]; then
    if [[ -d "${app_root}/Contents/Resources" ]]; then
      local ds_hits
      ds_hits="$(find "${app_root}/Contents/Resources" -name '.DS_Store' -print)"
      if [[ -n "${ds_hits}" ]]; then
        echo "[package_dmg] FATAL: .DS_Store files detected inside ${app_root}/Contents/Resources/:" >&2
        echo "${ds_hits}" >&2
        exit 1
      fi
    fi

    local bin_leaks=""
    local bin_path bin_matches
    for bin_path in \
      "${app_root}/Contents/MacOS/Xello" \
      "${app_root}/Contents/Frameworks/libmspack.dylib" \
      "${app_root}/Contents/Frameworks/libavutil.dylib" \
      "${app_root}/Contents/Frameworks/libavcodec.dylib"; do
      if [[ -f "${bin_path}" ]]; then
        bin_matches="$(/usr/bin/strings "${bin_path}" | grep -E '/Users/[A-Za-z0-9_.-]+' | head -n 10 || true)"
        if [[ -n "${bin_matches}" ]]; then
          bin_leaks+="${bin_path}:"$'\n'"${bin_matches}"$'\n'
        fi
      fi
    done
    if [[ -n "${bin_leaks}" ]]; then
      echo "[package_dmg] FATAL: Leaked host /Users/ path string(s) detected in Release binary:" >&2
      printf '%s' "${bin_leaks}" >&2
      exit 1
    fi
  fi

  # When scanning an .app bundle, confirm embedded LGPL-2.1 dylibs and expected release resources exist.
  if [[ "${target}" == *.app ]]; then
    local dylib
    for dylib in libmspack.dylib libavutil.dylib libavcodec.dylib; do
      if [[ ! -f "${target}/Contents/Frameworks/${dylib}" ]]; then
        echo "[package_dmg] Error: Expected embedded LGPL-2.1 library missing: ${target}/Contents/Frameworks/${dylib}" >&2
        exit 1
      fi
    done

    if [[ ! -s "${target}/Contents/Resources/COMPATIBILITY_MATRIX.toml" ]]; then
      echo "[package_dmg] Error: Expected bundled resource missing: ${target}/Contents/Resources/COMPATIBILITY_MATRIX.toml" >&2
      exit 1
    fi

    local lic_file
    for lic_file in THIRD_PARTY_LICENSES.md libmspack-COPYING.LIB ffmpeg-xma-COPYING.LGPLv2.1; do
      if [[ ! -s "${target}/Contents/Resources/Licenses/${lic_file}" ]]; then
        echo "[package_dmg] Error: Expected license resource missing: ${target}/Contents/Resources/Licenses/${lic_file}" >&2
        exit 1
      fi
    done

    if [[ ! -s "${target}/Contents/Resources/AppIcon.icns" && ! -s "${target}/Contents/Resources/Assets.car" ]]; then
      if [[ "${MODE}" == "execute" ]]; then
        echo "[package_dmg] Error: Expected compiled AppIcon resource missing (AppIcon.icns or Assets.car) in ${target}/Contents/Resources/" >&2
        exit 1
      else
        echo "[package_dmg] WARNING: Compiled AppIcon resource (AppIcon.icns or Assets.car) not found in ${target}/Contents/Resources/." >&2
      fi
    fi
  fi
  echo "[package_dmg] Bundle hygiene scan PASSED (0 forbidden artifacts)."
}

run_preflight_checks() {
  validate_static_packaging_inputs

  echo "[package_dmg] Running preflight tool & signing checks..."
  local failures=0

  if ! command -v asc >/dev/null 2>&1; then
    echo "[package_dmg] Preflight FAIL: 'asc' CLI not found on PATH." >&2
    failures=$((failures + 1))
  else
    echo "[package_dmg] -> asc auth status"
    if ! asc auth status; then
      echo "[package_dmg] Preflight FAIL: 'asc auth status' reported unauthenticated or error." >&2
      failures=$((failures + 1))
    fi
    echo "[package_dmg] -> asc doctor"
    if ! asc doctor; then
      echo "[package_dmg] Preflight FAIL: 'asc doctor' reported issues." >&2
      failures=$((failures + 1))
    fi
    echo "[package_dmg] -> asc xcode doctor --output json"
    if ! asc xcode doctor --output json >/dev/null; then
      echo "[package_dmg] Preflight FAIL: 'asc xcode doctor --output json' reported issues." >&2
      failures=$((failures + 1))
    fi
  fi

  echo "[package_dmg] -> security find-identity -v -p codesigning (Developer ID Application)"
  local dev_id_lines
  dev_id_lines="$(/usr/bin/security find-identity -v -p codesigning 2>/dev/null | grep "Developer ID Application" || true)"
  if [[ -z "${dev_id_lines}" ]]; then
    echo "[package_dmg] Preflight FAIL: No 'Developer ID Application' signing identity found in Keychain." >&2
    failures=$((failures + 1))
  else
    echo "${dev_id_lines}"
  fi

  if [[ -n "${SCAN_BUNDLE_TARGET}" ]]; then
    scan_bundle_hygiene "${SCAN_BUNDLE_TARGET}"
  else
    if [[ -d "${ARCHIVE_PATH}" ]]; then
      scan_bundle_hygiene "${ARCHIVE_PATH}"
    fi
    if [[ -d "${APP_PATH}" ]]; then
      scan_bundle_hygiene "${APP_PATH}"
    fi
  fi

  if [[ ${failures} -gt 0 ]]; then
    echo "[package_dmg] Preflight completed with ${failures} failure(s)." >&2
    exit 1
  fi
  echo "[package_dmg] All preflight checks PASSED."
}

verify_app_codesign_and_entitlements() {
  local app="$1"
  local expected_team="$2"
  echo "[package_dmg] Verifying Developer ID signatures, Hardened Runtime & entitlements on ${app}..."

  /usr/bin/codesign --verify --deep --strict --verbose=2 "${app}"

  local app_info
  app_info="$(/usr/bin/codesign -dvvv "${app}" 2>&1)"
  echo "${app_info}"

  if ! grep -q "Authority=Developer ID Application:" <<< "${app_info}"; then
    echo "[package_dmg] Error: ${app} is not signed with a Developer ID Application authority." >&2
    exit 1
  fi
  if ! grep -q "Timestamp=" <<< "${app_info}"; then
    echo "[package_dmg] Error: ${app} signature is missing a secure Apple Timestamp." >&2
    exit 1
  fi
  if ! grep -Eq "flags=.*\(runtime\)" <<< "${app_info}"; then
    echo "[package_dmg] Error: ${app} is missing Hardened Runtime flag (runtime)." >&2
    exit 1
  fi
  if [[ -n "${expected_team}" ]] && ! grep -q "TeamIdentifier=${expected_team}" <<< "${app_info}"; then
    echo "[package_dmg] Error: ${app} TeamIdentifier does not match expected '${expected_team}'." >&2
    exit 1
  fi

  local ent_xml
  ent_xml="$(/usr/bin/codesign -d --entitlements - --xml "${app}" 2>/dev/null || true)"
  if [[ -n "${ent_xml}" ]] && grep -q "<plist" <<< "${ent_xml}"; then
    python3 - "${app}" "${ent_xml}" <<'PYEOF'
import plistlib
import sys

app_path, xml_text = sys.argv[1], sys.argv[2]
start = xml_text.find("<?xml")
if start == -1:
    start = xml_text.find("<plist")
ent = plistlib.loads(xml_text[start:].encode("utf-8"))
expected = {"com.apple.security.cs.allow-jit": True}
if ent != expected:
    raise SystemExit(
        f"[package_dmg] Error: {app_path} entitlements must be ONLY {expected!r}, got {ent!r}"
    )
PYEOF
  else
    local ent_out
    ent_out="$(/usr/bin/codesign -d --entitlements - "${app}" 2>&1)"
    if ! grep -q "com.apple.security.cs.allow-jit" <<< "${ent_out}" || \
       ! awk '/com\.apple\.security\.cs\.allow-jit/{found=1} found && /\[Bool\] true|<true\/>/{ok=1; exit} END{exit !ok}' <<< "${ent_out}"; then
      echo "[package_dmg] Error: ${app} is missing com.apple.security.cs.allow-jit = true entitlement." >&2
      exit 1
    fi
    if grep -Eq "com\.apple\.security\.(cs\.disable-library-validation|cs\.allow-unsigned-executable-memory|app-sandbox|device\.usb)" <<< "${ent_out}"; then
      echo "[package_dmg] Error: ${app} contains forbidden entitlement(s)." >&2
      exit 1
    fi
  fi

  # Verify expected release resources (COMPATIBILITY_MATRIX.toml, verbatim LGPL-2.1 license texts, AppIcon).
  if [[ ! -s "${app}/Contents/Resources/COMPATIBILITY_MATRIX.toml" ]]; then
    echo "[package_dmg] Error: Missing required compatibility matrix in app bundle: ${app}/Contents/Resources/COMPATIBILITY_MATRIX.toml" >&2
    exit 1
  fi
  local lic_file
  for lic_file in THIRD_PARTY_LICENSES.md libmspack-COPYING.LIB ffmpeg-xma-COPYING.LGPLv2.1; do
    if [[ ! -s "${app}/Contents/Resources/Licenses/${lic_file}" ]]; then
      echo "[package_dmg] Error: Missing required license text in app bundle: ${app}/Contents/Resources/Licenses/${lic_file}" >&2
      exit 1
    fi
  done
  if [[ ! -s "${app}/Contents/Resources/AppIcon.icns" && ! -s "${app}/Contents/Resources/Assets.car" ]]; then
    echo "[package_dmg] Error: Missing compiled AppIcon resource (AppIcon.icns or Assets.car) in ${app}/Contents/Resources/" >&2
    exit 1
  fi

  # Verify all 3 embedded LGPL-2.1 dylibs carry Developer ID + Timestamp + matching Team ID.
  local dylib dylib_path dylib_info
  for dylib in libmspack.dylib libavutil.dylib libavcodec.dylib; do
    dylib_path="${app}/Contents/Frameworks/${dylib}"
    /usr/bin/codesign --verify --strict --verbose=2 "${dylib_path}"
    dylib_info="$(/usr/bin/codesign -dvvv "${dylib_path}" 2>&1)"
    if ! grep -q "Authority=Developer ID Application:" <<< "${dylib_info}"; then
      echo "[package_dmg] Error: ${dylib_path} is not signed with Developer ID Application." >&2
      exit 1
    fi
    if ! grep -q "Timestamp=" <<< "${dylib_info}"; then
      echo "[package_dmg] Error: ${dylib_path} is missing a secure Timestamp." >&2
      exit 1
    fi
    if [[ -n "${expected_team}" ]] && ! grep -q "TeamIdentifier=${expected_team}" <<< "${dylib_info}"; then
      echo "[package_dmg] Error: ${dylib_path} TeamIdentifier does not match '${expected_team}' (Library Validation will fail)." >&2
      exit 1
    fi
    echo "[package_dmg] Verified embedded LGPL-2.1 dylib: ${dylib} (Developer ID + Timestamp + TeamID OK)"
  done
}

if [[ "${MODE}" == "dry-run" ]]; then
  validate_static_packaging_inputs
  if [[ -n "${SCAN_BUNDLE_TARGET}" ]]; then
    scan_bundle_hygiene "${SCAN_BUNDLE_TARGET}"
  fi
  DISPLAY_TEAM="${TEAM_ID:-<TEAM_ID>}"
  DISPLAY_IDENTITY="${SIGN_IDENTITY:-Developer ID Application: <NAME> (${DISPLAY_TEAM})}"
  cat <<EOF
[package_dmg] DRY-RUN PLAN (no Keychain, archive, or Apple Notary actions executed):
  1. Preflight:
       asc auth status
       asc doctor
       asc xcode doctor --output json
       security find-identity -v -p codesigning | grep "Developer ID Application"
       plutil -lint ${EXPORT_PLIST_TEMPLATE}
  2. Resolve ExportOptions plist (teamID=${DISPLAY_TEAM} -> ${RESOLVED_PLIST})
  3. Archive Release build:
       asc xcode archive --project ${PROJECT_PATH} --scheme ${SCHEME} --configuration Release --clean \\
         --archive-path ${ARCHIVE_PATH} \\
         --xcodebuild-flag=-destination --xcodebuild-flag=generic/platform=macOS \\
         --xcodebuild-flag=DEVELOPMENT_TEAM=${DISPLAY_TEAM} --xcodebuild-flag=ENABLE_HARDENED_RUNTIME=YES --output json
  4. Strict bundle hygiene scan on ${ARCHIVE_PATH}
       (asserts ZERO *.iso, *.xiso, *.xex, *.lex, *.xzp, *.xtt, *.zar, *.god, *.svod, *.gputrace, *.memgraph, *.xlaot, *.mtl4archive, FFFE07DF*, games/, SystemUpdate/, .local-baselines/, .DS_Store, and ZERO /Users/ string leaks in Release binaries)
  5. Stage release resources into archive Xello.app/Contents/Resources/
       (COMPATIBILITY_MATRIX.toml + Licenses/{THIRD_PARTY_LICENSES.md,libmspack-COPYING.LIB,ffmpeg-xma-COPYING.LGPLv2.1})
       and export Developer ID app (via xcodebuild -exportArchive):
       xcodebuild -exportArchive -archivePath ${ARCHIVE_PATH} -exportPath ${EXPORT_DIR} \\
         -exportOptionsPlist ${RESOLVED_PLIST}
  6. Strict bundle hygiene scan + Developer ID / Hardened Runtime / ONLY allow-jit / COMPATIBILITY_MATRIX.toml / AppIcon / LGPL license verification on:
       ${APP_PATH}
       ${APP_PATH}/Contents/Frameworks/libmspack.dylib
       ${APP_PATH}/Contents/Frameworks/libavutil.dylib
       ${APP_PATH}/Contents/Frameworks/libavcodec.dylib
  7. Build UDZO DMG (including /Applications symlink + THIRD_PARTY_LICENSES.md + Licenses/ LGPL-2.1 texts):
       hdiutil create -volname "Xello" -srcfolder ${DMG_STAGE_DIR} -ov -format UDZO ${DMG_PATH}
  8. Sign DMG (Apple CDHash rule: sign DMG before Notary submission):
       codesign --force --timestamp --sign "${DISPLAY_IDENTITY}" ${DMG_PATH}
  9. Apple Notary API v2 submit, staple, validate & Gatekeeper spctl verify:
       asc notarization submit --file ${DMG_PATH} --wait --output json
       asc notarization staple --file ${DMG_PATH} --confirm
       asc notarization validate --file ${DMG_PATH}
       spctl -a -vvv -t open --context context:primary-signature ${DMG_PATH}
[package_dmg] Dry-run validation complete. Pass --execute explicitly to run release & notarization.
EOF
  exit 0
fi

if [[ "${MODE}" == "preflight-only" ]]; then
  run_preflight_checks
  exit 0
fi

# =============================================================================
# --execute mode (EXPLICIT opt-in for Developer ID archive + Apple Notarization)
# =============================================================================
if [[ "${MODE}" != "execute" ]]; then
  echo "[package_dmg] Internal error: unexpected mode '${MODE}'." >&2
  exit 2
fi

if [[ -z "${TEAM_ID}" ]]; then
  echo "[package_dmg] Error: --execute requires --team-id <TEAM_ID> or env XELLO_TEAM_ID." >&2
  exit 2
fi
if [[ ! "${TEAM_ID}" =~ ^[A-Z0-9]{10}$ ]]; then
  echo "[package_dmg] Error: Invalid Apple Team ID '${TEAM_ID}' (expected 10 uppercase alphanumeric chars)." >&2
  exit 2
fi

if [[ ! -d "${PROJECT_PATH}" ]]; then
  echo "[package_dmg] Error: Missing Xcode project at ${PROJECT_PATH}. Run 'xcodegen generate' first." >&2
  exit 1
fi

run_preflight_checks

# Auto-resolve Developer ID Application identity matching TEAM_ID if not explicitly supplied.
if [[ -z "${SIGN_IDENTITY}" ]]; then
  MATCHED_IDS=()
  while IFS= read -r line; do
    [[ -n "${line}" ]] && MATCHED_IDS+=("${line}")
  done < <(/usr/bin/security find-identity -v -p codesigning 2>/dev/null \
    | sed -n 's/.*"\(Developer ID Application: [^"]*('"${TEAM_ID}"')\)".*/\1/p')
  if [[ ${#MATCHED_IDS[@]} -ne 1 ]]; then
    echo "[package_dmg] Error: Expected exactly 1 Developer ID Application identity for team '${TEAM_ID}', found ${#MATCHED_IDS[@]}. Pass --identity explicitly." >&2
    exit 1
  fi
  SIGN_IDENTITY="${MATCHED_IDS[0]}"
fi

mkdir -p "${OUT_DIR}"
rm -rf "${ARCHIVE_PATH}" "${EXPORT_DIR}" "${DMG_STAGE_DIR}" "${DMG_PATH}" "${RESOLVED_PLIST}"

# Render resolved ExportOptions plist with explicit teamID (never mutates tracked template).
cp -f "${EXPORT_PLIST_TEMPLATE}" "${RESOLVED_PLIST}"
replace_plist_string "${RESOLVED_PLIST}" teamID "${TEAM_ID}"
lint_plist "${RESOLVED_PLIST}"

echo "[package_dmg] [1/6] Archiving XelloApp (Release) -> ${ARCHIVE_PATH}..."
asc xcode archive \
  --project "${PROJECT_PATH}" \
  --scheme "${SCHEME}" \
  --configuration Release \
  --clean \
  --archive-path "${ARCHIVE_PATH}" \
  --xcodebuild-flag=-destination \
  --xcodebuild-flag=generic/platform=macOS \
  --xcodebuild-flag="DEVELOPMENT_TEAM=${TEAM_ID}" \
  --xcodebuild-flag=ENABLE_HARDENED_RUNTIME=YES \
  --output json

scan_bundle_hygiene "${ARCHIVE_PATH}"

# Ensure expected release resources (COMPATIBILITY_MATRIX.toml + verbatim LGPL-2.1 license texts)
# are present inside the archived Xello.app BEFORE xcodebuild -exportArchive seals and signs the bundle.
ARCHIVE_RES_DIR="${ARCHIVE_PATH}/Products/Applications/Xello.app/Contents/Resources"
ARCHIVE_LIC_DIR="${ARCHIVE_RES_DIR}/Licenses"
mkdir -p "${ARCHIVE_LIC_DIR}"
if [[ ! -s "${ARCHIVE_RES_DIR}/COMPATIBILITY_MATRIX.toml" ]]; then
  cp -f "${COMPAT_MATRIX_FILE}" "${ARCHIVE_RES_DIR}/COMPATIBILITY_MATRIX.toml"
fi
cp -f "${LICENSES_FILE}" "${ARCHIVE_LIC_DIR}/THIRD_PARTY_LICENSES.md"
cp -f "${LIBMSPACK_LICENSE}" "${ARCHIVE_LIC_DIR}/libmspack-COPYING.LIB"
cp -f "${FFMPEG_LICENSE}" "${ARCHIVE_LIC_DIR}/ffmpeg-xma-COPYING.LGPLv2.1"

echo "[package_dmg] [2/6] Exporting Developer ID bundle via xcodebuild -exportArchive..."
/usr/bin/xcodebuild -exportArchive \
  -archivePath "${ARCHIVE_PATH}" \
  -exportPath "${EXPORT_DIR}" \
  -exportOptionsPlist "${RESOLVED_PLIST}"

if [[ ! -d "${APP_PATH}" ]]; then
  echo "[package_dmg] Error: Exported application missing at ${APP_PATH}." >&2
  exit 1
fi

scan_bundle_hygiene "${APP_PATH}"
verify_app_codesign_and_entitlements "${APP_PATH}" "${TEAM_ID}"

echo "[package_dmg] [3/6] Creating compressed UDZO release DMG -> ${DMG_PATH}..."
mkdir -p "${DMG_STAGE_DIR}/Licenses"
/usr/bin/ditto "${APP_PATH}" "${DMG_STAGE_DIR}/Xello.app"
ln -s /Applications "${DMG_STAGE_DIR}/Applications"
cp -f "${LICENSES_FILE}" "${DMG_STAGE_DIR}/THIRD_PARTY_LICENSES.md"
cp -f "${LIBMSPACK_LICENSE}" "${DMG_STAGE_DIR}/Licenses/libmspack-COPYING.LIB"
cp -f "${FFMPEG_LICENSE}" "${DMG_STAGE_DIR}/Licenses/ffmpeg-xma-COPYING.LGPLv2.1"

/usr/bin/hdiutil create \
  -volname "Xello" \
  -srcfolder "${DMG_STAGE_DIR}" \
  -ov \
  -format UDZO \
  "${DMG_PATH}"

rm -rf "${DMG_STAGE_DIR}"

echo "[package_dmg] [4/6] Signing DMG with '${SIGN_IDENTITY}'..."
/usr/bin/codesign --force --timestamp --sign "${SIGN_IDENTITY}" "${DMG_PATH}"
/usr/bin/codesign -dvvv "${DMG_PATH}"

echo "[package_dmg] [5/6] Submitting DMG to Apple Notary API v2 and stapling..."
asc notarization submit --file "${DMG_PATH}" --wait --output json
asc notarization staple --file "${DMG_PATH}" --confirm
asc notarization validate --file "${DMG_PATH}"

echo "[package_dmg] [6/6] Gatekeeper verification (spctl)..."
/usr/sbin/spctl -a -vvv -t open --context context:primary-signature "${DMG_PATH}"

echo "[package_dmg] SUCCESS: Signed, notarized, stapled, and Gatekeeper-verified DMG ready at: ${DMG_PATH}"
