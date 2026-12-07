#!/usr/bin/env bash
# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Fast (<2s), 100% offline, sandbox-safe deterministic hygiene gate for Xello.
# Verifies all architectural, licensing, config, plist, documentation, DAG, and
# read-only corpus invariants in a single command (exit 0 iff all 12 checks pass).
#
# Usage:
#   ./scripts/check_hygiene.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

python3 - "${REPO_ROOT}" <<'PYEOF'
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tomllib
import urllib.parse
from pathlib import Path

repo_root = Path(sys.argv[1]).resolve()
TOTAL_CHECKS = 12
failures: list[str] = []


def ok(num: int, label: str, detail: str = "") -> None:
    suffix = f" ({detail})" if detail else ""
    print(f"[hygiene] PASS [{num:02d}/{TOTAL_CHECKS:02d}] {label}{suffix}")


def fail(num: int, label: str, details: list[str]) -> None:
    print(f"[hygiene] FAIL [{num:02d}/{TOTAL_CHECKS:02d}] {label}")
    for line in details[:25]:
        print(f"          - {line}")
    if len(details) > 25:
        print(f"          - ... and {len(details) - 25} more")
    failures.append(label)


def strip_c_comments(text: str) -> str:
    """Strip C/C++/Obj-C++/Swift/Metal // and /* */ comments while preserving string literals."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_str = False
    str_ch = ""
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == str_ch:
                in_str = False
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = True
            str_ch = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def walk_files(roots: list[str], exts: set[str] | None = None, names: set[str] | None = None) -> list[Path]:
    found: list[Path] = []
    skip_dirs = {".git", "build", ".build", "third_party", "games", "SystemUpdate", ".local-baselines", "Xello.xcodeproj"}
    for root in roots:
        p = repo_root / root
        if p.is_file():
            found.append(p)
            continue
        if not p.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(p):
            dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
            for fn in sorted(filenames):
                fp = Path(dirpath) / fn
                if exts is None and names is None:
                    found.append(fp)
                elif (exts and fp.suffix in exts) or (names and fn in names):
                    found.append(fp)
    return found


# ---------------------------------------------------------------------------
# [01/12] AGENTS.md prompt-injection byte ceiling (<= 19,500 bytes)
# ---------------------------------------------------------------------------
agents_path = repo_root / "AGENTS.md"
max_agents_bytes = 19500
if not agents_path.is_file():
    fail(1, "AGENTS.md prompt budget", ["AGENTS.md not found"])
else:
    size = agents_path.stat().st_size
    if size <= max_agents_bytes:
        ok(1, "AGENTS.md prompt budget", f"{size} / {max_agents_bytes} bytes")
    else:
        fail(1, "AGENTS.md prompt budget", [f"AGENTS.md is {size} bytes (ceiling {max_agents_bytes})"])

# ---------------------------------------------------------------------------
# [02/12] Zero stray control bytes (\x01..\x08) or rename artifacts
# ---------------------------------------------------------------------------
ctrl_hits: list[str] = []
scan_text_files = walk_files(
    [
        "README.md",
        "AGENTS.md",
        "IMPLEMENTATION_PLAN.md",
        "CMakeLists.txt",
        "CMakePresets.json",
        "project.yml",
        "include",
        "src",
        "app",
        "shaders",
        "scripts",
        "cmake",
        "tests",
        "docs",
        "config",
        "profiles",
        "patches",
        "packaging",
    ],
    exts={
        ".md", ".txt", ".h", ".hpp", ".c", ".cc", ".cpp", ".mm", ".swift",
        ".metal", ".sh", ".py", ".cmake", ".toml", ".json", ".yml", ".yaml",
        ".plist", ".entitlements", ".xcconfig", ".modulemap",
    },
    names={"CMakeLists.txt"},
)
ctrl_re = re.compile(rb"[\x01-\x08]")
for fp in scan_text_files:
    rel = fp.relative_to(repo_root).as_posix()
    raw = fp.read_bytes()
    m = ctrl_re.search(raw)
    if m:
        line_no = raw[: m.start()].count(b"\n") + 1
        ctrl_hits.append(f"{rel}:{line_no}: stray control byte 0x{m.group(0)[0]:02x}")
    if not rel.startswith("docs/audits/") and rel != "scripts/check_hygiene.sh":
        if b"PROTECT_AGXELLO" in raw:
            line_no = raw[: raw.index(b"PROTECT_AGXELLO")].count(b"\n") + 1
            ctrl_hits.append(f"{rel}:{line_no}: stray PROTECT_AGXELLO token")
        if b"com.xmetal" in raw:
            line_no = raw[: raw.index(b"com.xmetal")].count(b"\n") + 1
            ctrl_hits.append(f"{rel}:{line_no}: stray com.xmetal bundle identifier")
if ctrl_hits:
    fail(2, "Zero control-byte / rename artifacts", ctrl_hits)
else:
    ok(2, "Zero control-byte / rename artifacts", f"{len(scan_text_files)} files clean")

# ---------------------------------------------------------------------------
# [03/12] Zero deprecated macOS 27 Metal/Plist APIs & zero swift-mlx
# ---------------------------------------------------------------------------
deprecated_tokens = [
    "MTLStorageModeManaged",
    "MTLResourceStorageModeManaged",
    "didModifyRange:",
    "synchronizeResource:",
    "MTLPixelFormatDepth24Unorm_Stencil8",
    "MTLPixelFormatX24_Stencil8",
    "isDepth24Stencil8PixelFormatSupported",
    "MTLGPUFamilyMac2",
    "MTLGPUFamilyCommon1",
    "MTLGPUFamilyCommon2",
    "MTLGPUFamilyCommon3",
    "MTLStoreActionOptions",
    "drawPatches:",
    "drawIndexedPatches:",
    "setTessellationFactorBuffer:",
    "GCSupportsGameMode",
    "NSSupportsAutomaticGraphicsSwitching",
    "disable-library-validation",
    "allow-unsigned-executable-memory",
    ".scrollExtensionMode",
    "import MLX",
    "import MLXLMCommon",
]
dep_hits: list[str] = []
jit_wx_re = re.compile(r"\bpthread_jit_write_protect_np\b")
internal_anchor_handle_re = re.compile(
    r"\bAddHandle\s*\(\s*[A-Za-z0-9_]*(?:lifetime|anchor|hub|singleton)[A-Za-z0-9_]*",
    re.I,
)
reg_exports_fn_re = re.compile(
    r"\bRegister[A-Za-z0-9_]*Exports\s*\([^)]*\)\s*\{(.*?)\n\}",
    re.S,
)
code_files = walk_files(
    ["include", "src", "app", "shaders"],
    exts={".h", ".hpp", ".c", ".cc", ".cpp", ".mm", ".swift", ".metal"},
)
# Load retail Title-IDs from docs/COMPATIBILITY_MATRIX.toml for the zero-Title-ID-hack core check.
matrix_title_ids: set[str] = set()
_cm_path = repo_root / "docs/COMPATIBILITY_MATRIX.toml"
if _cm_path.is_file():
    try:
        _cm_doc = tomllib.loads(_cm_path.read_text(encoding="utf-8"))
        for _t in _cm_doc.get("titles", []):
            if isinstance(_t, dict):
                if isinstance(_t.get("title_id"), str):
                    matrix_title_ids.add(_t["title_id"].upper())
                for _a in _t.get("alias_title_ids", []) or []:
                    if isinstance(_a, str):
                        matrix_title_ids.add(_a.upper())
    except Exception:
        pass
core_title_id_re = (
    re.compile(r"\b0[xX](" + "|".join(sorted(matrix_title_ids)) + r")[uUlL]*\b", re.I)
    if matrix_title_ids
    else None
)
core_no_tid_prefixes = ("src/cpu/", "src/memory/", "src/gpu/", "src/apu/", "src/hid/", "src/net/", "src/kernel/")
for fp in code_files:
    rel = fp.relative_to(repo_root).as_posix()
    stripped = strip_c_comments(fp.read_text(encoding="utf-8", errors="replace"))
    check_jit_wx = rel.startswith(("include/", "src/")) and rel != "src/cpu/a64/jit_code_writer.cc"
    check_kernel_anchor = rel.startswith("src/kernel/")
    check_no_tid = core_title_id_re is not None and rel.startswith(core_no_tid_prefixes)
    if check_kernel_anchor:
        for m_exp in reg_exports_fn_re.finditer(stripped):
            if "AddHandle(" in m_exp.group(1):
                line_no = stripped[: m_exp.start()].count("\n") + 1
                dep_hits.append(
                    f"{rel}:{line_no}: Register*Exports must not call AddHandle() "
                    "(use RegisterGuestObject with a 0xFFFFFFF* sentinel so ActiveHandleCount() stays 0)"
                )
    for idx, line in enumerate(stripped.splitlines(), start=1):
        # Also ignore comment lines inside embedded R"MSL(...)MSL" shader string literals.
        if line.lstrip().startswith("//"):
            continue
        for tok in deprecated_tokens:
            if tok in line:
                dep_hits.append(f"{rel}:{idx}: forbidden token '{tok}'")
        if check_jit_wx and jit_wx_re.search(line):
            dep_hits.append(
                f"{rel}:{idx}: direct 'pthread_jit_write_protect_np' forbidden outside "
                "src/cpu/a64/jit_code_writer.cc (use xello::cpu::a64::JitCodeWriter)"
            )
        if check_kernel_anchor and internal_anchor_handle_re.search(line):
            dep_hits.append(
                f"{rel}:{idx}: internal HLE lifetime/anchor/hub object passed to AddHandle() "
                "(use RegisterGuestObject so ActiveHandleCount() == 0 across boot/shutdown)"
            )
        if check_no_tid:
            m_tid = core_title_id_re.search(line)
            if m_tid:
                dep_hits.append(
                    f"{rel}:{idx}: hardcoded retail Title-ID literal '0x{m_tid.group(1).upper()}' "
                    "forbidden in core emulator code (use authentic title-agnostic hardware behavior)"
                )
if dep_hits:
    fail(3, "Zero deprecated APIs, swift-mlx, raw JIT W^X, anchor AddHandle & Title-ID hacks", dep_hits)
else:
    ok(3, "Zero deprecated APIs, swift-mlx, raw JIT W^X, anchor AddHandle & Title-ID hacks", f"{len(code_files)} files clean")

# ---------------------------------------------------------------------------
# [04/12] Zero hardcoded /Users/ (code + docs) or games/SystemUpdate asset paths
# ---------------------------------------------------------------------------
path_hits: list[str] = []
user_path_scan_files = walk_files(
    [
        "README.md",
        "AGENTS.md",
        "IMPLEMENTATION_PLAN.md",
        "CMakeLists.txt",
        "CMakePresets.json",
        "project.yml",
        "include",
        "src",
        "app",
        "shaders",
        "scripts",
        "cmake",
        "tests",
        "docs",
        "config",
        "profiles",
        "patches",
        "packaging",
    ],
    exts={
        ".md", ".txt", ".h", ".hpp", ".c", ".cc", ".cpp", ".mm", ".swift",
        ".metal", ".sh", ".py", ".cmake", ".toml", ".json", ".yml", ".yaml",
        ".plist", ".entitlements", ".xcconfig", ".modulemap",
    },
    names={"CMakeLists.txt"},
)
corpus_scan_roots = ("include/", "src/", "app/", "shaders/", "tests/unit/", "tests/integration/", "tests/ui/", "scripts/")
hardcoded_users_re = re.compile(r"/Users/[A-Za-z0-9_.-]+")
hardcoded_corpus_re = re.compile(
    r'(?:"|\')(?:\.{0,2}/)?(?:games|SystemUpdate)/[^"\']+\.(?:iso|zar|god|svod|xtt|lex|xzp)(?:"|\')'
    r'|(?:"|\')\./(?:games|SystemUpdate)/[^"\']+\.xex(?:"|\')',
    re.I,
)
for fp in user_path_scan_files:
    rel = fp.relative_to(repo_root).as_posix()
    text = fp.read_text(encoding="utf-8", errors="replace")
    is_code = fp.suffix in (".h", ".hpp", ".c", ".cc", ".cpp", ".mm", ".swift", ".metal")
    stripped = strip_c_comments(text) if is_code else text
    check_corpus = rel.startswith(corpus_scan_roots) and fp.suffix in (
        ".h", ".hpp", ".c", ".cc", ".cpp", ".mm", ".swift", ".metal", ".sh", ".py"
    )
    for idx, line in enumerate(stripped.splitlines(), start=1):
        if fp.suffix in (".sh", ".py") and line.lstrip().startswith("#"):
            if hardcoded_users_re.search(line):
                path_hits.append(f"{rel}:{idx}: hardcoded /Users/ path")
            continue
        if hardcoded_users_re.search(line):
            path_hits.append(f"{rel}:{idx}: hardcoded /Users/ path")
        if check_corpus and hardcoded_corpus_re.search(line):
            path_hits.append(f"{rel}:{idx}: hardcoded games/ or SystemUpdate/ asset path")
if path_hits:
    fail(4, "Zero hardcoded /Users/ or corpus paths", path_hits)
else:
    ok(4, "Zero hardcoded /Users/ or corpus paths", f"{len(user_path_scan_files)} files clean")

# ---------------------------------------------------------------------------
# [05/12] 100% SPDX BSD-3-Clause headers on all Xello source/script files
# ---------------------------------------------------------------------------
spdx_missing: list[str] = []
spdx_files = walk_files(
    ["CMakeLists.txt", "include", "src", "app", "shaders", "scripts", "cmake", "tests/unit", "tests/integration"],
    exts={".h", ".hpp", ".c", ".cc", ".cpp", ".mm", ".swift", ".metal", ".sh", ".py", ".cmake"},
    names={"CMakeLists.txt"},
)
for fp in spdx_files:
    rel = fp.relative_to(repo_root).as_posix()
    head = "\n".join(fp.read_text(encoding="utf-8", errors="replace").splitlines()[:15])
    if "SPDX-License-Identifier: BSD-3-Clause" not in head:
        spdx_missing.append(rel)
if spdx_missing:
    fail(5, "100% SPDX BSD-3-Clause headers", spdx_missing)
else:
    ok(5, "100% SPDX BSD-3-Clause headers", f"{len(spdx_files)}/{len(spdx_files)} files compliant")

# ---------------------------------------------------------------------------
# [06/12] Zero LGPL-2.1 symbols in libxello_core.a (when present)
# ---------------------------------------------------------------------------
lgpl_hits: list[str] = []
core_libs = sorted(repo_root.glob("build/macos-arm64-*/lib/libxello_core.a"))
lgpl_sym_re = re.compile(r"\b_(?:mspack_|lzxd_|avcodec_|avutil_|av_frame_|av_packet_)")
for lib in core_libs:
    proc = subprocess.run(["/usr/bin/nm", "-gU", str(lib)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        lgpl_hits.append(f"{lib.relative_to(repo_root)}: nm failed ({proc.stderr.strip()})")
        continue
    for line in proc.stdout.splitlines():
        if lgpl_sym_re.search(line):
            lgpl_hits.append(f"{lib.relative_to(repo_root)}: {line.strip()}")
if lgpl_hits:
    fail(6, "Zero LGPL symbols in libxello_core.a", lgpl_hits)
else:
    detail = f"{len(core_libs)} archive(s) clean" if core_libs else "no libxello_core.a built yet (skipped)"
    ok(6, "Zero LGPL symbols in libxello_core.a", detail)

# ---------------------------------------------------------------------------
# [07/12] Plist, Entitlements, Matrix & Reference Specs contract
# ---------------------------------------------------------------------------
plist_errors: list[str] = []
plutil_bin = shutil.which("plutil")
plist_paths = [
    repo_root / "app/Info.plist",
    repo_root / "app/Xello.entitlements",
    repo_root / "packaging/ExportOptions.developer-id.plist",
]
for pp in plist_paths:
    if not pp.is_file():
        plist_errors.append(f"Missing required plist: {pp.relative_to(repo_root)}")
        continue
    if plutil_bin is not None:
        res = subprocess.run([plutil_bin, "-lint", str(pp)], capture_output=True, text=True, check=False)
        if res.returncode != 0:
            plist_errors.append(f"plutil -lint failed for {pp.relative_to(repo_root)}: {res.stdout.strip()} {res.stderr.strip()}")
    else:
        try:
            plistlib.loads(pp.read_bytes())
        except Exception as exc:
            plist_errors.append(f"plistlib parse failed for {pp.relative_to(repo_root)}: {exc}")

if not plist_errors:
    info = plistlib.loads((repo_root / "app/Info.plist").read_bytes())
    if info.get("CFBundleIdentifier") != "com.xello.emulator":
        plist_errors.append(f"Info.plist CFBundleIdentifier={info.get('CFBundleIdentifier')!r} (expected com.xello.emulator)")
    if str(info.get("LSMinimumSystemVersion")) != "27.0":
        plist_errors.append(f"Info.plist LSMinimumSystemVersion={info.get('LSMinimumSystemVersion')!r} (expected '27.0')")
    if info.get("LSSupportsGameMode") is not True:
        plist_errors.append("Info.plist missing LSSupportsGameMode = true")
    if info.get("LSApplicationCategoryType") != "public.app-category.games":
        plist_errors.append("Info.plist LSApplicationCategoryType != public.app-category.games")
    local_net_desc = info.get("NSLocalNetworkUsageDescription")
    if not isinstance(local_net_desc, str) or not local_net_desc.strip():
        plist_errors.append("Info.plist missing non-empty NSLocalNetworkUsageDescription")
    bonjour_services = info.get("NSBonjourServices")
    if not isinstance(bonjour_services, list) or "_xello-syslink._udp" not in bonjour_services:
        plist_errors.append(
            f"Info.plist NSBonjourServices must include '_xello-syslink._udp' (got {bonjour_services!r})"
        )
    for bad in ("GCSupportsGameMode", "NSSupportsAutomaticGraphicsSwitching"):
        if bad in info:
            plist_errors.append(f"Info.plist contains forbidden deprecated key {bad}")

    ent = plistlib.loads((repo_root / "app/Xello.entitlements").read_bytes())
    if ent != {"com.apple.security.cs.allow-jit": True}:
        plist_errors.append(f"Xello.entitlements must contain ONLY allow-jit=true (got {ent!r})")

    exp = plistlib.loads((repo_root / "packaging/ExportOptions.developer-id.plist").read_bytes())
    if exp.get("method") != "developer-id":
        plist_errors.append(f"ExportOptions method={exp.get('method')!r} (expected 'developer-id')")

compat_matrix_path = repo_root / "docs/COMPATIBILITY_MATRIX.toml"
if not compat_matrix_path.is_file():
    plist_errors.append("Missing required docs/COMPATIBILITY_MATRIX.toml")
else:
    try:
        matrix_doc = tomllib.loads(compat_matrix_path.read_text(encoding="utf-8"))
    except Exception as exc:
        plist_errors.append(f"docs/COMPATIBILITY_MATRIX.toml parse error: {exc}")
        matrix_doc = {}
    if matrix_doc:
        meta = matrix_doc.get("meta")
        titles = matrix_doc.get("titles")
        if not isinstance(meta, dict):
            plist_errors.append("docs/COMPATIBILITY_MATRIX.toml missing [meta] table")
        else:
            if meta.get("schema_version") != 1:
                plist_errors.append(f"COMPATIBILITY_MATRIX meta.schema_version={meta.get('schema_version')!r} (expected 1)")
            if meta.get("total_titles") != 50:
                plist_errors.append(f"COMPATIBILITY_MATRIX meta.total_titles={meta.get('total_titles')!r} (expected 50)")
            if meta.get("target_playable_count") != 40:
                plist_errors.append(f"COMPATIBILITY_MATRIX meta.target_playable_count={meta.get('target_playable_count')!r} (expected 40)")
            ratio = meta.get("target_playable_ratio")
            if not isinstance(ratio, (int, float)) or abs(float(ratio) - 0.80) > 1e-6:
                plist_errors.append(f"COMPATIBILITY_MATRIX meta.target_playable_ratio={ratio!r} (expected 0.80)")
            if meta.get("v1_release_gate_active") is not True:
                plist_errors.append("COMPATIBILITY_MATRIX meta.v1_release_gate_active must be true")
            audit_sprint_nums = [
                int(m.group(1))
                for p in (repo_root / "docs/audits").glob("audit-sprint*.md")
                for m in [re.match(r"audit-sprint(\d+)-", p.name)]
                if m
            ]
            if audit_sprint_nums:
                max_audit_sprint = max(audit_sprint_nums)
                decl_sprint = meta.get("last_updated_sprint")
                if decl_sprint != max_audit_sprint:
                    plist_errors.append(
                        f"COMPATIBILITY_MATRIX meta.last_updated_sprint={decl_sprint!r} != "
                        f"latest docs/audits/audit-sprint{max_audit_sprint}-*.md"
                    )
        matrix_tally: dict[str, int] = {"playable": 0, "in_game": 0, "menus": 0, "booting": 0, "none": 0, "untested": 0}
        if not isinstance(titles, list) or len(titles) != 50:
            plist_errors.append(
                f"COMPATIBILITY_MATRIX [[titles]] count={len(titles) if isinstance(titles, list) else 'invalid'} (expected 50)"
            )
        else:
            valid_statuses = {"untested", "none", "booting", "menus", "in_game", "playable"}
            valid_genres = {"shooter", "racer", "rpg", "action_adventure", "open_world", "fighter", "xbla"}
            title_id_re = re.compile(r"^[0-9A-F]{8}$")
            seen_ids: set[str] = set()
            seen_aliases: set[str] = set()
            seen_names: set[str] = set()
            for idx, entry in enumerate(titles):
                if not isinstance(entry, dict):
                    plist_errors.append(f"COMPATIBILITY_MATRIX titles[{idx}] is not a table")
                    continue
                tid = entry.get("title_id")
                if not isinstance(tid, str) or not title_id_re.match(tid):
                    plist_errors.append(f"COMPATIBILITY_MATRIX titles[{idx}] invalid title_id={tid!r}")
                elif tid in seen_ids or tid in seen_aliases:
                    plist_errors.append(f"COMPATIBILITY_MATRIX duplicate title_id '{tid}'")
                else:
                    seen_ids.add(tid)
                alias_ids = entry.get("alias_title_ids")
                if alias_ids is not None:
                    if not isinstance(alias_ids, list) or not alias_ids:
                        plist_errors.append(f"COMPATIBILITY_MATRIX {tid}: alias_title_ids must be non-empty list[str]")
                    else:
                        for alias in alias_ids:
                            if not isinstance(alias, str) or not title_id_re.match(alias):
                                plist_errors.append(f"COMPATIBILITY_MATRIX {tid}: invalid alias_title_id={alias!r}")
                            elif alias in seen_ids or alias in seen_aliases:
                                plist_errors.append(f"COMPATIBILITY_MATRIX {tid}: duplicate alias_title_id '{alias}'")
                            else:
                                seen_aliases.add(alias)
                tname = entry.get("name")
                if not isinstance(tname, str) or not tname.strip():
                    plist_errors.append(f"COMPATIBILITY_MATRIX titles[{idx}] missing non-empty name")
                elif tname in seen_names:
                    plist_errors.append(f"COMPATIBILITY_MATRIX duplicate title name '{tname}'")
                else:
                    seen_names.add(tname)
                if not isinstance(entry.get("engine"), str) or not entry["engine"].strip():
                    plist_errors.append(f"COMPATIBILITY_MATRIX {tid}: missing non-empty engine")
                if entry.get("genre") not in valid_genres:
                    plist_errors.append(f"COMPATIBILITY_MATRIX {tid}: invalid genre={entry.get('genre')!r}")
                if not isinstance(entry.get("local_anchor"), bool):
                    plist_errors.append(f"COMPATIBILITY_MATRIX {tid}: local_anchor must be bool")
                if entry.get("status") not in valid_statuses:
                    plist_errors.append(f"COMPATIBILITY_MATRIX {tid}: invalid status={entry.get('status')!r}")
                else:
                    matrix_tally[entry["status"]] = matrix_tally.get(entry["status"], 0) + 1
                stressors = entry.get("stressors")
                if (
                    not isinstance(stressors, list)
                    or not stressors
                    or not all(isinstance(s, str) and s.strip() for s in stressors)
                ):
                    plist_errors.append(f"COMPATIBILITY_MATRIX {tid}: stressors must be non-empty list[str]")

            for prof_fp in sorted((repo_root / "profiles").glob("*.toml")):
                stem_tid = prof_fp.stem.upper()
                if not title_id_re.match(stem_tid):
                    plist_errors.append(
                        f"profiles/{prof_fp.name}: filename stem '{stem_tid}' is not an 8-hex TitleID"
                    )
                    continue
                try:
                    prof_tbl = tomllib.loads(prof_fp.read_text(encoding="utf-8"))
                except Exception as exc:
                    plist_errors.append(f"profiles/{prof_fp.name}: parse error: {exc}")
                    continue
                decl_tid = str(prof_tbl.get("title_id", "")).upper()
                if decl_tid != stem_tid:
                    plist_errors.append(
                        f"profiles/{prof_fp.name}: title_id={decl_tid!r} does not match filename stem '{stem_tid}'"
                    )

            # Cross-check tests/playtest/reference_specs/*.reference.toml ⊆ COMPATIBILITY_MATRIX.toml & README sync.
            ref_specs_dir = repo_root / "tests/playtest/reference_specs"
            ref_spec_files = sorted(ref_specs_dir.glob("*.reference.toml")) if ref_specs_dir.is_dir() else []
            ref_spec_ids: set[str] = set()
            if not ref_spec_files:
                plist_errors.append("tests/playtest/reference_specs: no *.reference.toml manifests found")
            for spec_fp in ref_spec_files:
                spec_tid = spec_fp.name[: -len(".reference.toml")].upper()
                if not title_id_re.match(spec_tid):
                    plist_errors.append(
                        f"tests/playtest/reference_specs/{spec_fp.name}: filename stem '{spec_tid}' is not an 8-hex TitleID"
                    )
                    continue
                ref_spec_ids.add(spec_tid)
                try:
                    spec_tbl = tomllib.loads(spec_fp.read_text(encoding="utf-8"))
                except Exception as exc:
                    plist_errors.append(f"tests/playtest/reference_specs/{spec_fp.name}: parse error: {exc}")
                    continue
                title_tbl = spec_tbl.get("title")
                decl_spec_tid = (
                    str(title_tbl.get("title_id", "")).upper()
                    if isinstance(title_tbl, dict)
                    else str(spec_tbl.get("title_id", "")).upper()
                )
                if decl_spec_tid != spec_tid:
                    plist_errors.append(
                        f"tests/playtest/reference_specs/{spec_fp.name}: title_id={decl_spec_tid!r} != filename stem '{spec_tid}'"
                    )
                if spec_tid not in seen_ids:
                    plist_errors.append(
                        f"tests/playtest/reference_specs/{spec_fp.name}: TitleID '{spec_tid}' missing from docs/COMPATIBILITY_MATRIX.toml"
                    )
            ref_readme = ref_specs_dir / "README.md"
            if ref_readme.is_file():
                ref_readme_txt = ref_readme.read_text(encoding="utf-8", errors="replace")
                m_cnt = re.search(r"\((\d+)\s+Active\s+Titles\)", ref_readme_txt)
                if not m_cnt:
                    plist_errors.append("tests/playtest/reference_specs/README.md: missing '(<N> Active Titles)' count heading")
                elif int(m_cnt.group(1)) != len(ref_spec_files):
                    plist_errors.append(
                        f"tests/playtest/reference_specs/README.md claims {m_cnt.group(1)} Active Titles, "
                        f"but found {len(ref_spec_files)} *.reference.toml files"
                    )
                readme_spec_ids = {
                    m.group(1).upper()
                    for m in re.finditer(r"\b([0-9A-Fa-f]{8})\.reference\.toml\b", ref_readme_txt)
                }
                missing_in_readme = sorted(ref_spec_ids - readme_spec_ids)
                extra_in_readme = sorted(readme_spec_ids - ref_spec_ids)
                if missing_in_readme:
                    plist_errors.append(
                        f"tests/playtest/reference_specs/README.md missing reference spec link(s): {', '.join(missing_in_readme)}"
                    )
                if extra_in_readme:
                    plist_errors.append(
                        f"tests/playtest/reference_specs/README.md lists non-existent reference spec(s): {', '.join(extra_in_readme)}"
                    )

if plist_errors:
    fail(7, "Plist, Entitlements, Matrix & Reference Specs contract", plist_errors)
else:
    tally_str = (
        f"{matrix_tally['playable']} playable, {matrix_tally['in_game']} in_game, "
        f"{matrix_tally['menus']} menus, {matrix_tally['booting']} booting"
    )
    ok(7, "Plist, Entitlements, Matrix & Reference Specs contract", f"3 plists + 50-title matrix [{tally_str}] + {len(ref_spec_files)} ref specs")

# ---------------------------------------------------------------------------
# [08/12] TOML manifests & config/profiles CVar parity
# ---------------------------------------------------------------------------
toml_errors: list[str] = []
toml_files = walk_files(["config", "profiles", "patches", "tests/playtest", "tests/hw_fixtures"], exts={".toml"})
parsed_default_cfg: dict = {}
parsed_profiles: list[tuple[str, dict]] = []
for tf in toml_files:
    rel = tf.relative_to(repo_root).as_posix()
    try:
        data = tomllib.loads(tf.read_text(encoding="utf-8"))
        if rel == "config/default.config.toml":
            parsed_default_cfg = data
        elif rel.startswith("profiles/"):
            parsed_profiles.append((rel, data))
    except Exception as exc:
        toml_errors.append(f"{rel}: TOML parse error: {exc}")

registered_cvars: set[str] = set()
captured_cvars: set[str] = set()
reg_two_arg_re = re.compile(
    r"([=]|(?:\(\s*void\s*\)\s*)?)[A-Za-z0-9_:().>\-\s]*?\bRegister\s*<[^>]+>\s*\(\s*\"([^\"]+)\"\s*,\s*\"([^\"]+)\"",
    re.S,
)
reg_one_arg_re = re.compile(
    r"([=]|(?:\(\s*void\s*\)\s*)?)[A-Za-z0-9_:().>\-\s]*?\bRegister\s*<[^>]+>\s*\(\s*\"([A-Za-z0-9_]+\.[A-Za-z0-9_]+)\"",
    re.S,
)
reg_macro_re = re.compile(
    r'XELLO_DEFINE_CVAR(?:_BOOL|_INT64|_UINT64|_DOUBLE|_STRING)?\s*\(\s*(?:[^,"]+\s*,\s*)?([A-Za-z0-9_]+)\s*,\s*([A-Za-z0-9_]+)\s*,',
    re.S,
)
cvar_scan_texts: dict[str, str] = {}
for sf in walk_files(["src", "include"], exts={".cc", ".cpp", ".mm", ".h", ".hpp"}):
    rel_sf = sf.relative_to(repo_root).as_posix()
    txt = strip_c_comments(sf.read_text(encoding="utf-8", errors="replace"))
    cvar_scan_texts[rel_sf] = txt
    if not rel_sf.startswith("src/"):
        continue
    for m in reg_two_arg_re.finditer(txt):
        full = f"{m.group(2)}.{m.group(3)}".replace("-", "_").lower()
        registered_cvars.add(full)
        if "=" in m.group(1):
            captured_cvars.add(full)
    for m in reg_one_arg_re.finditer(txt):
        full = m.group(2).replace("-", "_").lower()
        registered_cvars.add(full)
        if "=" in m.group(1):
            captured_cvars.add(full)
    for m in reg_macro_re.finditer(txt):
        full = f"{m.group(1)}.{m.group(2)}".replace("-", "_").lower()
        registered_cvars.add(full)
        captured_cvars.add(full)

# Verify every non-handle-captured CVar has >= 1 runtime read/lookup callsite in src/ or include/
# (ignoring registration-guard `!reg.Find("cat.name").has_value()` checks and `--cat.name=` CLI help strings).
for full_cvar in sorted(registered_cvars - captured_cvars):
    cat_part, name_part = full_cvar.split(".", 1)
    guard_re = re.compile(
        r"!\s*[A-Za-z0-9_.()>\-]*Find\s*\(\s*\"" + re.escape(full_cvar) + r"\"\s*\)\s*\.has_value\(\)",
        re.I,
    )
    set_bridge_re = re.compile(
        r"SetBridgeCVar\s*<[^>]+>\s*\(\s*\"" + re.escape(cat_part) + r"\"\s*,\s*\"" + re.escape(name_part) + r"\"",
        re.I,
    )
    consumer_hits = 0
    for rel_sf, txt in cvar_scan_texts.items():
        cleaned = guard_re.sub("", txt)
        cleaned = set_bridge_re.sub("", cleaned)
        consumer_hits += cleaned.lower().count(f'"{full_cvar}"')
    if consumer_hits == 0:
        toml_errors.append(
            f"Registered CVar '{full_cvar}' has 0 runtime read/lookup callsites in src/ or include/ (dead consumer)"
        )

def flatten_toml_keys(tbl: dict, prefix: str = "") -> list[str]:
    keys: list[str] = []
    for k, v in tbl.items():
        full = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            keys.extend(flatten_toml_keys(v, full))
        else:
            keys.append(full)
    return keys

default_keys = [k.replace("-", "_").lower() for k in flatten_toml_keys(parsed_default_cfg)]
for key in default_keys:
    if key not in registered_cvars:
        toml_errors.append(f"config/default.config.toml key '{key}' is not registered in src/")

profile_cvar_total = 0
for prof_rel, prof_data in parsed_profiles:
    cvars_tbl = prof_data.get("cvars")
    if cvars_tbl is None:
        continue
    if not isinstance(cvars_tbl, dict):
        toml_errors.append(f"{prof_rel}: 'cvars' must be a TOML table")
        continue
    for raw_key in flatten_toml_keys(cvars_tbl):
        norm_key = raw_key.replace("-", "_").lower()
        profile_cvar_total += 1
        if norm_key not in registered_cvars:
            toml_errors.append(f"{prof_rel}: profile CVar '{norm_key}' is not registered in src/")

if toml_errors:
    fail(8, "TOML manifests & config/profiles CVar parity", toml_errors)
else:
    ok(8, "TOML manifests & config/profiles CVar parity", f"{len(toml_files)} TOMLs valid, {len(default_keys)} config + {profile_cvar_total} profile keys synced ({len(registered_cvars)} live CVars)")

# ---------------------------------------------------------------------------
# [09/12] Markdown repo-relative & file:// links + heading anchors
# ---------------------------------------------------------------------------
link_errors: list[str] = []
md_files = walk_files(
    ["README.md", "AGENTS.md", "IMPLEMENTATION_PLAN.md", "docs", "tests", "packaging", "patches"],
    exts={".md"},
)
link_re = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
inline_code_re = re.compile(r"`[^`]*`")
external_scheme_re = re.compile(r"^(?:https?|mailto|conversation|data|tel):", re.I)
heading_re = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
anchor_cache: dict[Path, set[str]] = {}


def github_slug(heading: str) -> str:
    s = heading.strip()
    # Strip markdown inline links [label](url) -> label
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    # Strip backticks/bold/italic markers
    s = s.replace("`", "").replace("*", "").replace("_", "")
    s = s.lower()
    out = []
    for ch in s:
        if ch.isalnum() or ch in (" ", "-"):
            out.append(ch)
    return "".join(out).replace(" ", "-")


def get_anchors(path: Path) -> set[str]:
    if path in anchor_cache:
        return anchor_cache[path]
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    in_fence = False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = heading_re.match(line)
        if m:
            slug = github_slug(m.group(2))
            if slug in counts:
                counts[slug] += 1
                anchors.add(f"{slug}-{counts[slug]}")
            else:
                counts[slug] = 0
                anchors.add(slug)
    anchor_cache[path] = anchors
    return anchors


total_links = 0
for mf in md_files:
    rel = mf.relative_to(repo_root).as_posix()
    in_fence = False
    for line_no, line in enumerate(mf.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        scan_line = inline_code_re.sub("", line)
        for m in link_re.finditer(scan_line):
            url = m.group(1)
            if external_scheme_re.match(url):
                continue
            total_links += 1
            parsed = urllib.parse.urlsplit(url)
            frag = urllib.parse.unquote(parsed.fragment)
            if parsed.scheme == "file":
                target = Path(urllib.parse.unquote(parsed.path))
                if not target.exists():
                    link_errors.append(f"{rel}:{line_no}: broken file:// target '{target}'")
                    continue
            elif not parsed.path:
                target = mf
            else:
                decoded_path = urllib.parse.unquote(parsed.path)
                target = (mf.parent / decoded_path).resolve()
                if not target.exists():
                    link_errors.append(f"{rel}:{line_no}: broken relative link '{url}'")
                    continue
            if frag and target.is_file() and target.suffix == ".md":
                if re.fullmatch(r"L\d+(?:-L\d+)?", frag):
                    continue
                anchors = get_anchors(target)
                if frag not in anchors:
                    link_errors.append(f"{rel}:{line_no}: broken anchor '#{frag}' in {target.name}")

readme_path = repo_root / "README.md"
if readme_path.is_file():
    for idx_rm, line_rm in enumerate(readme_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        if "\u2014" in line_rm or "\u2013" in line_rm:
            link_errors.append(f"README.md:{idx_rm}: forbidden em-dash or en-dash (use clean human punctuation)")

# Parity check: highest numbered pitfall in AGENTS.md §4 MUST match docs/REFERENCE_HANDBOOK.md §2
handbook_path = repo_root / "docs/REFERENCE_HANDBOOK.md"
if agents_path.is_file() and handbook_path.is_file():
    agents_heading = re.search(r"^##\s+4\.\s+(\d+)\s+Verified\b", agents_path.read_text(encoding="utf-8"), re.M)
    hb_nums = [
        int(m.group(1))
        for m in re.finditer(r"^\|\s+\*\*(\d+)\*\*\s+\|", handbook_path.read_text(encoding="utf-8"), re.M)
    ]
    if agents_heading and hb_nums:
        a_max = int(agents_heading.group(1))
        h_max = max(hb_nums)
        if a_max != h_max:
            link_errors.append(
                f"Pitfall ledger drift: AGENTS.md §4 claims {a_max} pitfalls, "
                f"but docs/REFERENCE_HANDBOOK.md §2 highest row is #{h_max}"
            )

if link_errors:
    fail(9, "Markdown relative/file:// links, anchors & README prose", link_errors)
else:
    ok(9, "Markdown relative/file:// links, anchors & README prose", f"{total_links} links across {len(md_files)} docs verified")

# ---------------------------------------------------------------------------
# [10/12] Xcode .xcfilelist & project.pbxproj shader/Swift freshness
# ---------------------------------------------------------------------------
inputs_xcf = repo_root / "build/xello_core_inputs.xcfilelist"
gen_script = repo_root / "scripts/gen_xcfilelists.sh"
pbxproj_path = repo_root / "Xello.xcodeproj/project.pbxproj"
xcode_errors: list[str] = []
xcode_details: list[str] = []
if inputs_xcf.is_file() and gen_script.is_file():
    res = subprocess.run([str(gen_script), "--check"], capture_output=True, text=True, check=False)
    if res.returncode == 0:
        xcode_details.append("xcfilelists up to date")
    else:
        msg = (res.stderr or res.stdout).strip().splitlines() or ["xcfilelist check failed"]
        xcode_errors.extend(msg)
else:
    xcode_details.append("xcfilelists not generated yet")

if pbxproj_path.is_file():
    pbx_txt = pbxproj_path.read_text(encoding="utf-8", errors="replace")
    metal_files = walk_files(["shaders"], exts={".metal"})
    swift_app_files = walk_files(["app"], exts={".swift"})
    missing_pbx: list[str] = []
    for fp in (*metal_files, *swift_app_files):
        if fp.name not in pbx_txt:
            missing_pbx.append(fp.relative_to(repo_root).as_posix())
    if missing_pbx:
        xcode_errors.append(
            f"Xello.xcodeproj/project.pbxproj missing {len(missing_pbx)} shader/Swift file(s) "
            f"(run 'xcodegen generate'): {', '.join(missing_pbx[:10])}"
        )
    else:
        xcode_details.append(f"{len(metal_files)} shaders + {len(swift_app_files)} Swift files in project.pbxproj")

if xcode_errors:
    fail(10, "Xcode .xcfilelist & project.pbxproj freshness", xcode_errors)
else:
    ok(10, "Xcode .xcfilelist & project.pbxproj freshness", "; ".join(xcode_details))

# ---------------------------------------------------------------------------
# [11/12] Git read-only corpus ignore & clean-tracking check
# ---------------------------------------------------------------------------
git_errors: list[str] = []
for corpus in ("games", "SystemUpdate", ".local-baselines"):
    ig = subprocess.run(["git", "check-ignore", "-q", f"{corpus}/"], cwd=repo_root, check=False)
    if ig.returncode != 0:
        git_errors.append(f"'{corpus}/' is NOT ignored by .gitignore!")
    ls = subprocess.run(["git", "ls-files", corpus], cwd=repo_root, capture_output=True, text=True, check=False)
    if ls.stdout.strip():
        git_errors.append(f"Tracked files found under forbidden directory '{corpus}/'!")

if subprocess.run(["git", "check-ignore", "-q", "default.profraw"], cwd=repo_root, check=False).returncode != 0:
    git_errors.append("'*.profraw' is NOT ignored by .gitignore!")
prof_ls = subprocess.run(["git", "ls-files", "*.profraw", "*.profdata"], cwd=repo_root, capture_output=True, text=True, check=False)
if prof_ls.stdout.strip():
    git_errors.append(f"Tracked LLVM profile artifact(s) found: {prof_ls.stdout.strip()}")

if git_errors:
    fail(11, "Git read-only corpus hygiene", git_errors)
else:
    ok(11, "Git read-only corpus hygiene", "games/, SystemUpdate/, .local-baselines/ ignored & untracked")

# ---------------------------------------------------------------------------
# [12/12] 16-target #include DAG acyclicity & Apple-framework isolation
# ---------------------------------------------------------------------------
dag_errors: list[str] = []
dag_modules = [
    ("base", "include/xello/base", "src/base"),
    ("memory", "include/xello/memory", "src/memory"),
    ("cpu-hir", "include/xello/cpu/hir", "src/cpu/hir"),
    ("cpu-ppc", "include/xello/cpu/ppc", "src/cpu/ppc"),
    ("cpu-a64", "include/xello/cpu/a64", "src/cpu/a64"),
    ("cpu-aot", "include/xello/cpu/aot", "src/cpu/aot"),
    ("vfs", "include/xello/vfs", "src/vfs"),
    ("gpu-common", "include/xello/gpu/common", "src/gpu/common"),
    ("gpu-ucode", "include/xello/gpu/ucode", "src/gpu/ucode"),
    ("gpu-metal4", "include/xello/gpu/metal4", "src/gpu/metal4"),
    ("apu", "include/xello/apu", "src/apu"),
    ("hid", "include/xello/hid", "src/hid"),
    ("net", "include/xello/net", "src/net"),
    ("kernel", "include/xello/kernel", "src/kernel"),
    ("runtime", "include/xello/runtime", "src/runtime"),
    ("bridge", "include/xello/bridge", "src/bridge"),
]
mod_rank = {name: idx for idx, (name, _, _) in enumerate(dag_modules)}
apple_frameworks = {
    "Metal", "MetalFX", "QuartzCore", "AudioToolbox", "CoreAudio", "Accelerate",
    "GameController", "CoreHaptics", "Network", "AppKit", "Foundation",
    "CoreGraphics", "CoreFoundation", "AVFoundation", "CoreMedia", "CoreVideo",
    "UniformTypeIdentifiers", "Cocoa", "IOKit", "Security", "Carbon",
}
allowed_src_frameworks: dict[str, set[str]] = {
    "apu": {"AudioToolbox", "CoreAudio", "Accelerate", "CoreFoundation"},
    "gpu-metal4": {"Metal", "MetalFX", "QuartzCore", "CoreGraphics", "Foundation", "CoreFoundation"},
    "hid": {"GameController", "CoreHaptics", "AppKit", "Foundation", "CoreFoundation"},
    "net": {"Network", "Foundation", "CoreFoundation"},
    "bridge": {"CoreFoundation"},
}
dag_inc_re = re.compile(
    r'^\s*(?:#\s*(?:include|import)\s*[<"]([^>"]+)[>"]|@import\s+([A-Za-z0-9_]+))',
    re.M,
)


def map_xello_include_to_module(inc: str) -> str | None:
    if not inc.startswith("xello/"):
        return None
    rest = inc[len("xello/") :]
    for prefix, target_mod in (
        ("cpu/hir/", "cpu-hir"),
        ("cpu/ppc/", "cpu-ppc"),
        ("cpu/a64/", "cpu-a64"),
        ("cpu/aot/", "cpu-aot"),
        ("gpu/common/", "gpu-common"),
        ("gpu/ucode/", "gpu-ucode"),
        ("gpu/metal4/", "gpu-metal4"),
    ):
        if rest.startswith(prefix):
            return target_mod
    top = rest.split("/", 1)[0]
    return top if top in mod_rank else None


dag_edges: dict[str, set[str]] = {name: set() for name, _, _ in dag_modules}
dag_files_checked = 0
for mod_name, inc_dir, src_dir in dag_modules:
    for is_header_tree, root_dir in ((True, inc_dir), (False, src_dir)):
        for fp in walk_files([root_dir], exts={".h", ".hpp", ".c", ".cc", ".cpp", ".mm"}):
            dag_files_checked += 1
            rel = fp.relative_to(repo_root).as_posix()
            stripped = strip_c_comments(fp.read_text(encoding="utf-8", errors="replace"))
            for m in dag_inc_re.finditer(stripped):
                inc = m.group(1) or m.group(2)
                line_no = stripped[: m.start()].count("\n") + 1
                target_mod = map_xello_include_to_module(inc)
                if target_mod is not None and target_mod != mod_name:
                    dag_edges[mod_name].add(target_mod)
                    if mod_name == "cpu-hir" and target_mod != "base":
                        dag_errors.append(
                            f"{rel}:{line_no}: cpu-hir may depend ONLY on base (found '#include \"{inc}\"')"
                        )
                    elif mod_name == "kernel" and target_mod in ("gpu-metal4", "gpu-ucode"):
                        dag_errors.append(
                            f"{rel}:{line_no}: kernel must not depend on {target_mod} (use gpu-common IGraphicsSystem)"
                        )
                    elif mod_rank[target_mod] >= mod_rank[mod_name]:
                        dag_errors.append(
                            f"{rel}:{line_no}: topological DAG violation {mod_name} -> {target_mod} ('{inc}')"
                        )
                else:
                    fw = inc.split("/", 1)[0]
                    if fw in apple_frameworks:
                        if is_header_tree:
                            dag_errors.append(
                                f"{rel}:{line_no}: Apple framework '{fw}' leaked into public header include/xello/"
                            )
                        else:
                            allowed = allowed_src_frameworks.get(mod_name, set())
                            if fw not in allowed:
                                dag_errors.append(
                                    f"{rel}:{line_no}: forbidden Apple framework '{fw}' included in module '{mod_name}'"
                                )

# Explicit DFS cycle verification over the 16-target include graph.
color: dict[str, int] = {m: 0 for m in dag_edges}
dfs_stack: list[str] = []


def dfs_check(node: str) -> None:
    color[node] = 1
    dfs_stack.append(node)
    for nxt in sorted(dag_edges[node]):
        if color[nxt] == 1:
            cyc = " -> ".join(dfs_stack[dfs_stack.index(nxt) :] + [nxt])
            dag_errors.append(f"Cycle detected in 16-target #include graph: {cyc}")
        elif color[nxt] == 0:
            dfs_check(nxt)
    dfs_stack.pop()
    color[node] = 2


for mod_name in sorted(dag_edges):
    if color[mod_name] == 0:
        dfs_check(mod_name)

edge_count = sum(len(v) for v in dag_edges.values())
if dag_errors:
    fail(12, "16-target #include DAG acyclicity & Apple-framework isolation", dag_errors)
else:
    ok(12, "16-target #include DAG acyclicity & Apple-framework isolation", f"16 targets, {edge_count} acyclic edges across {dag_files_checked} files")

if failures:
    print(f"\n[hygiene] FAILED ({len(failures)}/{TOTAL_CHECKS} checks failed: {', '.join(failures)})", file=sys.stderr)
    sys.exit(1)

print(f"\n[hygiene] ALL {TOTAL_CHECKS} CHECKS PASSED.")
PYEOF
