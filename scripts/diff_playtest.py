#!/usr/bin/env python3
# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
"""Compare two Xello playtest baseline directories or JSON reports and emit a
compact terminal or GitHub Markdown regression table.

Supports:
  - Playtest output directories containing playtest_summary.json,
    playtest_report.json, or per-title */playtest_report.json files.
  - Direct paths to playtest_summary.json or single-title playtest_report.json.

Usage:
  ./scripts/diff_playtest.py <baseline.json|dir> <candidate.json|dir> \
      [--markdown] [--fail-on-regression] [--min-ssim-delta -0.02] [--max-rss-pct 15]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class TitleMetrics:
    key: str
    label: str
    title_id: str
    passed: bool
    stop_reason: str
    swaps: int
    draws: int
    unimpl_ordinals: int
    avg_fps: float
    ssim: float | None
    peak_rss_mib: float
    error_count: int
    warning_count: int


def extract_title_metrics(data: dict[str, Any], fallback_label: str) -> TitleMetrics:
    title_id = str(data.get("title_id") or "").upper()
    title_path = str(data.get("title_path") or "")
    stem = Path(title_path).stem if title_path else fallback_label
    label = f"{stem} ({title_id})" if title_id and title_id != "00000000" else stem
    key = title_id if title_id and title_id != "00000000" else stem

    boot = data.get("boot") or {}
    gpu = data.get("gpu") or {}
    perf = data.get("perf") or {}
    frames = data.get("frames") or []

    ssims: list[float] = []
    for frame in frames:
        m = frame.get("metrics") or {}
        if m.get("has_golden_comparison") and isinstance(m.get("ref_structural_ssim"), (int, float)):
            ssims.append(float(m["ref_structural_ssim"]))
        elif isinstance(m.get("ref_structural_ssim"), (int, float)) and float(m["ref_structural_ssim"]) > 0.0:
            ssims.append(float(m["ref_structural_ssim"]))
        elif m.get("has_golden_comparison") and isinstance(m.get("golden_ssim"), (int, float)):
            ssims.append(float(m["golden_ssim"]))
    mean_ssim = (sum(ssims) / len(ssims)) if ssims else None

    swaps = int(boot.get("swaps", data.get("swaps", 0)) or 0)
    draws = int(gpu.get("draws_executed", 0) or 0)
    unimpl = int(boot.get("unimplemented_ordinals_unique", 0) or 0)
    stop_reason = str(boot.get("stop_reason") or ("ok" if data.get("passed") else "unknown"))
    avg_fps = float(perf.get("avg_fps", 0.0) or 0.0)
    peak_rss = float(perf.get("peak_rss_mib", 0.0) or 0.0)
    errors = int(data.get("error_count", data.get("errors", 0)) or 0)
    warnings = int(data.get("warning_count", data.get("warnings", 0)) or 0)

    return TitleMetrics(
        key=key,
        label=label,
        title_id=title_id,
        passed=bool(data.get("passed", False)),
        stop_reason=stop_reason,
        swaps=swaps,
        draws=draws,
        unimpl_ordinals=unimpl,
        avg_fps=avg_fps,
        ssim=mean_ssim,
        peak_rss_mib=peak_rss,
        error_count=errors,
        warning_count=warnings,
    )


def resolve_report_json(entry: dict[str, Any], base_dir: Path) -> dict[str, Any] | None:
    raw_path = entry.get("report_json")
    candidates: list[Path] = []
    if isinstance(raw_path, str) and raw_path:
        p = Path(raw_path)
        candidates.append(p)
        if not p.is_absolute():
            candidates.append(base_dir / p)
        candidates.append(base_dir / p.parent.name / p.name)
    title_path = str(entry.get("title_path") or "")
    if title_path:
        stem = Path(title_path).stem
        candidates.append(base_dir / stem / "playtest_report.json")
    for cand in candidates:
        if cand.is_file():
            try:
                return json.loads(cand.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
    return None


def load_suite(target: Path) -> dict[str, TitleMetrics]:
    if not target.exists():
        raise SystemExit(f"[diff_playtest] Error: Path does not exist: {target}")

    results: dict[str, TitleMetrics] = {}

    if target.is_file():
        data = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(data.get("titles"), list):
            for entry in data["titles"]:
                sub = resolve_report_json(entry, target.parent) or entry
                tm = extract_title_metrics(sub, fallback_label=str(entry.get("title_id") or "title"))
                results[tm.key] = tm
        else:
            tm = extract_title_metrics(data, fallback_label=target.parent.name or target.stem)
            results[tm.key] = tm
        return results

    summary = target / "playtest_summary.json"
    if summary.is_file():
        return load_suite(summary)

    single = target / "playtest_report.json"
    if single.is_file():
        return load_suite(single)

    for rep in sorted(target.rglob("playtest_report.json")):
        data = json.loads(rep.read_text(encoding="utf-8"))
        tm = extract_title_metrics(data, fallback_label=rep.parent.name)
        results[tm.key] = tm

    return results


def fmt_int_delta(a: int | None, b: int | None) -> str:
    if a is None:
        return f"NEW ({b})"
    if b is None:
        return f"DEL ({a})"
    d = b - a
    sign = "+" if d > 0 else ""
    return f"{a}→{b} ({sign}{d})" if d != 0 else f"{b} (0)"


def fmt_float_delta(a: float | None, b: float | None, prec: int = 1, unit: str = "") -> str:
    if a is None and b is None:
        return "n/a"
    if a is None:
        return f"NEW ({b:.{prec}f}{unit})"
    if b is None:
        return f"DEL ({a:.{prec}f}{unit})"
    d = b - a
    sign = "+" if d > 0 else ""
    if abs(d) < (10 ** (-prec)) * 0.5:
        return f"{b:.{prec}f}{unit} (0)"
    return f"{a:.{prec}f}→{b:.{prec}f}{unit} ({sign}{d:.{prec}f})"


def fmt_stop(a: str | None, b: str | None) -> str:
    if a is None:
        return f"NEW ({b})"
    if b is None:
        return f"DEL ({a})"
    return b if a == b else f"{a} → {b}"


def evaluate_regression(
    base: TitleMetrics | None,
    cand: TitleMetrics | None,
    min_ssim_delta: float,
    max_rss_pct: float,
) -> list[str]:
    reasons: list[str] = []
    if base is None or cand is None:
        return reasons
    if base.passed and not cand.passed:
        reasons.append("PASS→FAIL")
    if cand.error_count > base.error_count:
        reasons.append(f"errors +{cand.error_count - base.error_count}")
    if cand.unimpl_ordinals > base.unimpl_ordinals:
        reasons.append(f"unimpl_ordinals +{cand.unimpl_ordinals - base.unimpl_ordinals}")
    if base.swaps > 0 and cand.swaps == 0:
        reasons.append("swaps→0")
    if base.draws > 0 and cand.draws == 0:
        reasons.append("draws→0")
    if base.ssim is not None and cand.ssim is not None:
        if (cand.ssim - base.ssim) < min_ssim_delta:
            reasons.append(f"SSIM {cand.ssim - base.ssim:+.3f}")
    if base.peak_rss_mib > 0.0 and cand.peak_rss_mib > 0.0:
        pct = ((cand.peak_rss_mib - base.peak_rss_mib) / base.peak_rss_mib) * 100.0
        if pct > max_rss_pct:
            reasons.append(f"RSS +{pct:.1f}%")
    return reasons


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
    parser = argparse.ArgumentParser(description="Diff two Xello playtest baseline directories or JSON reports.")
    parser.add_argument("baseline", type=Path, help="Baseline playtest directory or JSON report")
    parser.add_argument("candidate", type=Path, help="Candidate playtest directory or JSON report")
    parser.add_argument("--markdown", action="store_true", help="Emit GitHub-flavored Markdown table")
    parser.add_argument("--fail-on-regression", action="store_true", help="Exit 1 if any regression is detected")
    parser.add_argument("--min-ssim-delta", type=float, default=-0.02, help="Min allowed SSIM delta (default: -0.02)")
    parser.add_argument("--max-rss-pct", type=float, default=15.0, help="Max allowed peak RSS %% increase (default: 15)")
    args = parser.parse_args(argv)

    base_map = load_suite(args.baseline)
    cand_map = load_suite(args.candidate)
    keys = sorted(set(base_map.keys()) | set(cand_map.keys()))

    if not keys:
        print("[diff_playtest] No playtest_report.json or playtest_summary.json entries found.", file=sys.stderr)
        return 1

    headers = [
        "Title",
        "Stop Reason Δ",
        "Swaps Δ",
        "Draws Δ",
        "Unimpl Ordinals Δ",
        "Avg FPS Δ",
        "SSIM Δ",
        "RSS Δ",
    ]
    rows: list[list[str]] = []
    regression_list: list[str] = []

    for key in keys:
        b = base_map.get(key)
        c = cand_map.get(key)
        label = (c or b).label  # type: ignore[union-attr]
        regs = evaluate_regression(b, c, args.min_ssim_delta, args.max_rss_pct)
        if regs:
            regression_list.append(f"{label}: {', '.join(regs)}")
            title_cell = f"{label} [REGR]"
        elif b and c and (not b.passed and c.passed):
            title_cell = f"{label} [FIXED]"
        else:
            title_cell = label

        rows.append([
            title_cell,
            fmt_stop(b.stop_reason if b else None, c.stop_reason if c else None),
            fmt_int_delta(b.swaps if b else None, c.swaps if c else None),
            fmt_int_delta(b.draws if b else None, c.draws if c else None),
            fmt_int_delta(b.unimpl_ordinals if b else None, c.unimpl_ordinals if c else None),
            fmt_float_delta(b.avg_fps if b else None, c.avg_fps if c else None, prec=1),
            fmt_float_delta(b.ssim if b else None, c.ssim if c else None, prec=3),
            fmt_float_delta(b.peak_rss_mib if b else None, c.peak_rss_mib if c else None, prec=1, unit=" MiB"),
        ])

    print(render_table(headers, rows, markdown=args.markdown))
    print(f"\nCompared {len(keys)} title(s): {len(regression_list)} regression(s).")
    for r in regression_list:
        print(f"  - REGRESSION: {r}")

    if args.fail_on_regression and regression_list:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
