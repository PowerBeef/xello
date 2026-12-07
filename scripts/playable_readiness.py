#!/usr/bin/env python3
# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
"""Read-only 6-gate `playable` certification readiness dashboard for Xello.

Cross-references docs/COMPATIBILITY_MATRIX.toml, tests/playtest/reference_specs/,
local real-hardware reference PNGs (.local-baselines/playtest/<TID>/reference/),
local soak pass certificates (.local-baselines/certifications/<TID>.playable.json),
and the most recent local playtest_report.json per title to report exact progress
toward Xello's >= 40/50 (80%) Playable v1.0 release gate.

Strictly read-only: never writes to games/, SystemUpdate/, or .local-baselines/.

Usage:
  ./scripts/playable_readiness.py [--all] [--markdown] [--playtest-glob 's15_w2_*']
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
import tomllib
from pathlib import Path
from typing import Any


def count_expected_checkpoints(repo_root: Path, title_id: str) -> int:
    spec_path = repo_root / "tests/playtest/reference_specs" / f"{title_id}.reference.toml"
    if not spec_path.is_file():
        return 5
    try:
        spec = tomllib.loads(spec_path.read_text(encoding="utf-8"))
    except Exception:
        return 5
    cps = spec.get("checkpoints")
    return len(cps) if isinstance(cps, list) and cps else 5


def count_staged_ref_pngs(repo_root: Path, title_id: str, aliases: list[str]) -> int:
    best = 0
    for tid in [title_id, *aliases]:
        ref_dir = repo_root / ".local-baselines/playtest" / tid / "reference"
        if ref_dir.is_dir():
            cnt = len(list(ref_dir.glob("*.png")))
            best = max(best, cnt)
    return best


def find_soak_cert(repo_root: Path, title_id: str, aliases: list[str]) -> str:
    for tid in [title_id, *aliases]:
        cert = repo_root / ".local-baselines/certifications" / f"{tid}.playable.json"
        if cert.is_file():
            try:
                data = json.loads(cert.read_text(encoding="utf-8"))
                if data.get("playable") is True:
                    return "CERTIFIED"
                return "FAILED"
            except Exception:
                return "INVALID"
    return "missing"


def load_latest_reports(repo_root: Path, glob_filter: str | None) -> dict[str, tuple[float, str, dict[str, Any]]]:
    playtest_root = repo_root / ".local-baselines/playtest"
    latest: dict[str, tuple[float, str, dict[str, Any]]] = {}
    if not playtest_root.is_dir():
        return latest
    for rep in sorted(playtest_root.rglob("playtest_report.json")):
        run_name = rep.parent.name
        if glob_filter and not fnmatch.fnmatch(run_name, glob_filter):
            continue
        try:
            mtime = rep.stat().st_mtime
            data = json.loads(rep.read_text(encoding="utf-8"))
        except Exception:
            continue
        tid = str(data.get("title_id") or "").upper()
        if not tid or tid == "00000000":
            continue
        prev = latest.get(tid)
        if prev is None or mtime >= prev[0]:
            latest[tid] = (mtime, run_name, data)
    return latest


def render_table(headers: list[str], rows: list[list[str]], markdown: bool) -> str:
    if markdown:
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for r in rows:
            lines.append("| " + " | ".join(r) + " |")
        return "\n".join(lines)

    widths = [len(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    lines = [
        sep,
        "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |",
        sep,
    ]
    for r in rows:
        lines.append("| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(r)) + " |")
    lines.append(sep)
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Read-only 6-gate Xello playable readiness dashboard.")
    parser.add_argument("--all", action="store_true", help="Show all 50 matrix titles (default: local anchors only)")
    parser.add_argument("--markdown", action="store_true", help="Emit GitHub-flavored Markdown table")
    parser.add_argument(
        "--playtest-glob",
        type=str,
        default=None,
        help="Optional run-directory fnmatch filter under .local-baselines/playtest/ (e.g. 's15_w2_*')",
    )
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    matrix_path = repo_root / "docs/COMPATIBILITY_MATRIX.toml"
    matrix = tomllib.loads(matrix_path.read_text(encoding="utf-8"))
    meta = matrix.get("meta", {})
    titles = matrix.get("titles", [])

    counts: dict[str, int] = {"playable": 0, "in_game": 0, "menus": 0, "booting": 0, "none": 0, "untested": 0}
    for entry in titles:
        st = str(entry.get("status", "untested"))
        counts[st] = counts.get(st, 0) + 1

    latest_reports = load_latest_reports(repo_root, args.playtest_glob)

    selected = titles if args.all else [t for t in titles if t.get("local_anchor") is True]
    headers = [
        "Title (TitleID)",
        "Matrix",
        "Ref PNGs",
        "15m Soak",
        "FPS / p50",
        "Audio",
        "RSS <=3.5G",
        "Crash/Unimpl",
        "Blockers",
    ]
    rows: list[list[str]] = []

    for entry in selected:
        tid = str(entry["title_id"]).upper()
        aliases = [str(a).upper() for a in entry.get("alias_title_ids", [])]
        name = str(entry["name"])
        status = str(entry["status"])

        expected_refs = count_expected_checkpoints(repo_root, tid)
        found_refs = count_staged_ref_pngs(repo_root, tid, aliases)
        cert_status = find_soak_cert(repo_root, tid, aliases)

        rep_tuple = None
        for key in [tid, *aliases]:
            cand = latest_reports.get(key)
            if cand is not None and (rep_tuple is None or cand[0] > rep_tuple[0]):
                rep_tuple = cand

        blockers: list[str] = []
        if status not in ("in_game", "playable"):
            blockers.append(f"status={status}")
        if found_refs < expected_refs:
            blockers.append(f"refs {found_refs}/{expected_refs}")
        if cert_status != "CERTIFIED":
            blockers.append(f"soak:{cert_status}")

        if rep_tuple is None:
            fps_cell = "no run"
            audio_cell = "no run"
            rss_cell = "no run"
            crash_cell = "no run"
        else:
            _, _, data = rep_tuple
            perf = data.get("perf") or {}
            audio = data.get("audio") or {}
            boot = data.get("boot") or {}
            diag = data.get("diagnostics") or {}
            rubric = data.get("playable_rubric") or {}

            avg_fps = float(perf.get("avg_fps", 0.0) or 0.0)
            p50_ms = float(perf.get("p50_ms", 0.0) or 0.0)
            und = int(audio.get("underruns", 0) or 0)
            rss = float(perf.get("peak_rss_mib", 0.0) or 0.0)
            crashed = bool(boot.get("crashed", False))
            unimpl = max(
                int(boot.get("unimplemented_ordinals_unique", 0) or 0),
                int(diag.get("unimplemented_ordinals_hit", 0) or 0),
            )
            min_fps = float(rubric.get("effective_min_fps", 25.5) or 25.5)

            fps_ok = avg_fps >= min_fps
            fps_cell = f"{avg_fps:.1f} / {p50_ms:.1f}ms"
            if not fps_ok:
                blockers.append(f"fps<{min_fps:.1f}")

            audio_cell = f"PASS (0)" if und == 0 else f"FAIL ({und})"
            if und > 0:
                blockers.append(f"underruns={und}")

            rss_cell = f"PASS ({rss:.0f}M)" if rss <= 3584.0 else f"FAIL ({rss:.0f}M)"
            if rss > 3584.0:
                blockers.append("rss>3.5G")

            crash_cell = "PASS (0/0)" if (not crashed and unimpl == 0) else f"FAIL ({int(crashed)}/{unimpl})"
            if crashed:
                blockers.append("crashed")
            if unimpl > 0:
                blockers.append(f"unimpl={unimpl}")

        rows.append([
            f"{name} ({tid})",
            status,
            f"{found_refs}/{expected_refs}",
            cert_status,
            fps_cell,
            audio_cell,
            rss_cell,
            crash_cell,
            ", ".join(blockers) if blockers else "READY",
        ])

    print(
        f"Xello Playable Readiness (Sprint #{meta.get('last_updated_sprint', '?')}) — "
        f"v1.0 Gate: {counts['playable']}/{meta.get('target_playable_count', 40)} playable "
        f"({counts['in_game']} in_game, {counts['menus']} menus, {counts['booting']} booting, "
        f"{counts['none']} none, {counts['untested']} untested / {len(titles)} total)\n"
    )
    print(render_table(headers, rows, markdown=args.markdown))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
