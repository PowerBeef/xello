#!/usr/bin/env python3
# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
"""Compare two Xello playtest baseline directories or JSON reports (or summarize a
single wave directory) and emit a compact terminal or GitHub Markdown table with
real perf, ROV pass-count, hitch, audio underrun, and cold-archive telemetry.

Supports:
  - Diff mode: compare baseline vs. candidate playtest_summary.json,
    playtest_report.json, or directories containing */playtest_report.json.
  - Wave summary mode (--wave-table): summarize all */playtest_report.json
    entries in a single directory (optionally filtered with --glob).

Usage:
  ./scripts/diff_playtest.py <baseline.json|dir> <candidate.json|dir> \
      [--markdown] [--fail-on-regression] [--min-ssim-delta -0.02] [--max-rss-pct 15]
  ./scripts/diff_playtest.py --wave-table <dir> [--glob 's15_w2_*'] [--markdown]
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class TitleMetrics:
    key: str
    label: str
    run_name: str
    title_id: str
    passed: bool
    stop_reason: str
    swaps: int
    draws: int
    tier_a_passes: int
    tier_b_passes: int
    unimpl_ordinals: int
    avg_fps: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    steady_hitches: int
    pso_hitches: int
    auhal_underruns: int
    archive_state: str
    ssim: float | None
    peak_rss_mib: float
    error_count: int
    warning_count: int

    @property
    def tier_b_per_1k_draws(self) -> float:
        return (self.tier_b_passes * 1000.0 / self.draws) if self.draws > 0 else 0.0


def classify_archive_state(gpu: dict[str, Any], draws: int, pso_hitches: int) -> str:
    if draws == 0:
        return "n/a"
    loaded = bool(gpu.get("shader_archive_loaded", False))
    hits = int(gpu.get("shader_archive_binary_hits", 0) or 0)
    compiles = int(gpu.get("pipeline_compiles", 0) or 0)
    if not loaded:
        return "cold"
    if pso_hitches >= 5:
        return "cold"
    if compiles > 8 and hits < int(compiles * 0.30):
        return "cold"
    if pso_hitches <= 2 and (compiles <= 8 or hits >= int(compiles * 0.70)):
        return "warm"
    return "partial"


def extract_title_metrics(data: dict[str, Any], fallback_label: str) -> TitleMetrics:
    title_id = str(data.get("title_id") or "").upper()
    title_path = str(data.get("title_path") or "")
    stem = Path(title_path).stem if title_path else fallback_label
    label = f"{stem} ({title_id})" if title_id and title_id != "00000000" else stem
    key = title_id if title_id and title_id != "00000000" else stem

    boot = data.get("boot") or {}
    gpu = data.get("gpu") or {}
    audio = data.get("audio") or {}
    perf = data.get("perf") or {}
    diag = data.get("diagnostics") or {}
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
    tier_a = int(gpu.get("tier_a_passes", 0) or 0)
    tier_b = int(gpu.get("tier_b_passes", 0) or 0)
    unimpl_boot = int(boot.get("unimplemented_ordinals_unique", 0) or 0)
    unimpl_diag = int(diag.get("unimplemented_ordinals_hit", 0) or 0)
    unimpl = max(unimpl_boot, unimpl_diag)
    stop_reason = str(boot.get("stop_reason") or ("ok" if data.get("passed") else "unknown"))
    avg_fps = float(perf.get("avg_fps", 0.0) or 0.0)
    p50_ms = float(perf.get("p50_ms", 0.0) or 0.0)
    p95_ms = float(perf.get("p95_ms", 0.0) or 0.0)
    p99_ms = float(perf.get("p99_ms", 0.0) or 0.0)
    steady_hitches = int(perf.get("steady_state_hitches_gt_100ms", 0) or 0)
    pso_hitches = int(
        gpu.get("pipeline_hitches_gt_100ms", perf.get("pso_hitches_gt_100ms", 0)) or 0
    )
    underruns = int(audio.get("underruns", 0) or 0)
    peak_rss = float(perf.get("peak_rss_mib", 0.0) or 0.0)
    errors = int(data.get("error_count", data.get("errors", 0)) or 0)
    warnings = int(data.get("warning_count", data.get("warnings", 0)) or 0)
    archive_state = classify_archive_state(gpu, draws, pso_hitches)

    return TitleMetrics(
        key=key,
        label=label,
        run_name=fallback_label,
        title_id=title_id,
        passed=bool(data.get("passed", False)),
        stop_reason=stop_reason,
        swaps=swaps,
        draws=draws,
        tier_a_passes=tier_a,
        tier_b_passes=tier_b,
        unimpl_ordinals=unimpl,
        avg_fps=avg_fps,
        p50_ms=p50_ms,
        p95_ms=p95_ms,
        p99_ms=p99_ms,
        steady_hitches=steady_hitches,
        pso_hitches=pso_hitches,
        auhal_underruns=underruns,
        archive_state=archive_state,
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


def load_suite(target: Path, glob_filter: str | None = None) -> dict[str, TitleMetrics]:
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
    if summary.is_file() and not glob_filter:
        return load_suite(summary)

    single = target / "playtest_report.json"
    if single.is_file() and not glob_filter:
        return load_suite(single)

    for rep in sorted(target.rglob("playtest_report.json")):
        run_name = rep.parent.name
        if glob_filter and not fnmatch.fnmatch(run_name, glob_filter):
            continue
        data = json.loads(rep.read_text(encoding="utf-8"))
        tm = extract_title_metrics(data, fallback_label=run_name)
        results[tm.key] = tm

    return results


def load_wave_rows(target: Path, glob_filter: str | None = None) -> list[TitleMetrics]:
    if not target.exists():
        raise SystemExit(f"[diff_playtest] Error: Path does not exist: {target}")
    rows: list[TitleMetrics] = []
    if target.is_file():
        data = json.loads(target.read_text(encoding="utf-8"))
        rows.append(extract_title_metrics(data, fallback_label=target.parent.name or target.stem))
        return rows
    for rep in sorted(target.rglob("playtest_report.json")):
        run_name = rep.parent.name
        if glob_filter and not fnmatch.fnmatch(run_name, glob_filter):
            continue
        data = json.loads(rep.read_text(encoding="utf-8"))
        rows.append(extract_title_metrics(data, fallback_label=run_name))
    return rows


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
    max_p50_pct: float,
    max_fps_drop_pct: float,
    max_tier_b_per_1k_pct: float,
    max_steady_hitch_delta: int,
) -> tuple[list[str], list[str]]:
    """Return (regressions, advisories)."""
    reasons: list[str] = []
    advisories: list[str] = []
    if base is None or cand is None:
        return reasons, advisories

    cold_skew = base.archive_state == "warm" and cand.archive_state == "cold"
    if cold_skew:
        advisories.append("COLD-ARCHIVE vs warm baseline")

    if base.passed and not cand.passed:
        reasons.append("PASS→FAIL")
    if cand.error_count > base.error_count:
        reasons.append(f"errors +{cand.error_count - base.error_count}")
    if cand.unimpl_ordinals > base.unimpl_ordinals:
        reasons.append(f"unimpl_ordinals +{cand.unimpl_ordinals - base.unimpl_ordinals}")
    if cand.auhal_underruns > base.auhal_underruns:
        reasons.append(f"underruns +{cand.auhal_underruns - base.auhal_underruns}")
    if base.swaps > 0 and cand.swaps == 0:
        reasons.append("swaps→0")
    if base.draws > 0 and cand.draws == 0:
        reasons.append("draws→0")

    # ROV pass thrash detector (normalized per 1k draws to stay invariant to deeper gameplay).
    if base.draws >= 1000 and cand.draws >= 1000 and cand.tier_b_passes >= 500:
        base_tb = base.tier_b_per_1k_draws
        cand_tb = cand.tier_b_per_1k_draws
        delta_tb = cand_tb - base_tb
        if base_tb > 0.0:
            pct_tb = (delta_tb / base_tb) * 100.0
            if pct_tb > max_tier_b_per_1k_pct and delta_tb >= 10.0:
                reasons.append(f"TierB/1k {base_tb:.1f}→{cand_tb:.1f} (+{pct_tb:.0f}%)")
        elif delta_tb >= 25.0:
            reasons.append(f"TierB/1k 0→{cand_tb:.1f}")

    # Frame pacing & hitch regression detectors (advisory-only when comparing cold archive vs warm).
    if base.p50_ms > 5.0 and cand.p50_ms > 5.0:
        p50_pct = ((cand.p50_ms - base.p50_ms) / base.p50_ms) * 100.0
        if p50_pct > max_p50_pct:
            msg = f"p50 {base.p50_ms:.2f}→{cand.p50_ms:.2f}ms (+{p50_pct:.1f}%)"
            (advisories if cold_skew else reasons).append(msg)

    if base.avg_fps >= 10.0 and cand.avg_fps > 0.0:
        fps_drop_pct = ((base.avg_fps - cand.avg_fps) / base.avg_fps) * 100.0
        if fps_drop_pct > max_fps_drop_pct:
            msg = f"FPS {base.avg_fps:.1f}→{cand.avg_fps:.1f} (-{fps_drop_pct:.1f}%)"
            (advisories if cold_skew else reasons).append(msg)

    hitch_delta = cand.steady_hitches - base.steady_hitches
    if hitch_delta > max_steady_hitch_delta:
        msg = f"steady_hitches +{hitch_delta}"
        (advisories if cold_skew else reasons).append(msg)

    if base.ssim is not None and cand.ssim is not None:
        if (cand.ssim - base.ssim) < min_ssim_delta:
            reasons.append(f"SSIM {cand.ssim - base.ssim:+.3f}")
    if base.peak_rss_mib > 0.0 and cand.peak_rss_mib > 0.0:
        pct = ((cand.peak_rss_mib - base.peak_rss_mib) / base.peak_rss_mib) * 100.0
        if pct > max_rss_pct:
            reasons.append(f"RSS +{pct:.1f}%")

    return reasons, advisories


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


def run_wave_table(target: Path, glob_filter: str | None, markdown: bool) -> int:
    entries = load_wave_rows(target, glob_filter)
    if not entries:
        print("[diff_playtest] No playtest_report.json entries found.", file=sys.stderr)
        return 1
    headers = [
        "Run",
        "Pass/Err",
        "FPS",
        "p50 / p95 / p99 (ms)",
        "Swaps",
        "Draws",
        "Tier-B (per 1k)",
        "Hitches (st/pso)",
        "Underruns",
        "Unimpl",
        "RSS (MiB)",
        "Archive",
    ]
    rows: list[list[str]] = []
    for m in entries:
        status = f"{'PASS' if m.passed else 'FAIL'} ({m.error_count})"
        rows.append([
            m.run_name,
            status,
            f"{m.avg_fps:.2f}",
            f"{m.p50_ms:.2f} / {m.p95_ms:.2f} / {m.p99_ms:.2f}",
            str(m.swaps),
            str(m.draws),
            f"{m.tier_b_passes} ({m.tier_b_per_1k_draws:.1f})",
            f"{m.steady_hitches}/{m.pso_hitches}",
            str(m.auhal_underruns),
            str(m.unimpl_ordinals),
            f"{m.peak_rss_mib:.1f}",
            m.archive_state,
        ])
    print(render_table(headers, rows, markdown=markdown))
    print(f"\nSummarized {len(entries)} playtest run(s).")
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Diff two Xello playtest baseline directories/JSONs or summarize a wave directory."
    )
    parser.add_argument("baseline", type=Path, help="Baseline playtest directory/JSON (or target dir with --wave-table)")
    parser.add_argument("candidate", type=Path, nargs="?", help="Candidate playtest directory or JSON report")
    parser.add_argument("--wave-table", action="store_true", help="Summarize all playtest reports in a single directory")
    parser.add_argument("--glob", type=str, default=None, help="Optional run-directory fnmatch filter (e.g. 's15_w2_*')")
    parser.add_argument("--baseline-glob", type=str, default=None, help="Optional fnmatch filter for baseline dir")
    parser.add_argument("--candidate-glob", type=str, default=None, help="Optional fnmatch filter for candidate dir")
    parser.add_argument("--markdown", action="store_true", help="Emit GitHub-flavored Markdown table")
    parser.add_argument("--fail-on-regression", action="store_true", help="Exit 1 if any regression is detected")
    parser.add_argument("--min-ssim-delta", type=float, default=-0.02, help="Min allowed SSIM delta (default: -0.02)")
    parser.add_argument("--max-rss-pct", type=float, default=15.0, help="Max allowed peak RSS %% increase (default: 15)")
    parser.add_argument("--max-p50-pct", type=float, default=20.0, help="Max allowed p50 frametime %% increase (default: 20)")
    parser.add_argument("--max-fps-drop-pct", type=float, default=15.0, help="Max allowed avg FPS %% drop (default: 15)")
    parser.add_argument(
        "--max-tier-b-per-1k-pct",
        type=float,
        default=50.0,
        help="Max allowed Tier-B passes per 1k draws %% increase (default: 50)",
    )
    parser.add_argument(
        "--max-steady-hitch-delta",
        type=int,
        default=5,
        help="Max allowed steady-state hitch increase on warm cache (default: 5)",
    )
    args = parser.parse_args(argv)

    if args.wave_table:
        return run_wave_table(args.baseline, args.glob, args.markdown)

    if args.candidate is None:
        parser.error("candidate path is required unless --wave-table is set.")

    base_map = load_suite(args.baseline, args.baseline_glob or args.glob)
    cand_map = load_suite(args.candidate, args.candidate_glob or args.glob)
    keys = sorted(set(base_map.keys()) | set(cand_map.keys()))

    if not keys:
        print("[diff_playtest] No playtest_report.json or playtest_summary.json entries found.", file=sys.stderr)
        return 1

    headers = [
        "Title",
        "Stop Δ",
        "FPS Δ",
        "p50 (ms) Δ",
        "Draws Δ",
        "Tier-B/1k Δ",
        "Hitches (st/pso)",
        "Underruns Δ",
        "Unimpl Δ",
        "SSIM Δ",
        "RSS Δ",
        "Archive",
    ]
    rows: list[list[str]] = []
    regression_list: list[str] = []
    advisory_list: list[str] = []

    for key in keys:
        b = base_map.get(key)
        c = cand_map.get(key)
        label = (c or b).label  # type: ignore[union-attr]
        regs, advs = evaluate_regression(
            b,
            c,
            args.min_ssim_delta,
            args.max_rss_pct,
            args.max_p50_pct,
            args.max_fps_drop_pct,
            args.max_tier_b_per_1k_pct,
            args.max_steady_hitch_delta,
        )
        if regs:
            regression_list.append(f"{label}: {', '.join(regs)}")
            title_cell = f"{label} [REGR]"
        elif advs:
            advisory_list.append(f"{label}: {', '.join(advs)}")
            title_cell = f"{label} [COLD]"
        elif b and c and (not b.passed and c.passed):
            title_cell = f"{label} [FIXED]"
        else:
            title_cell = label

        hitches_cell = (
            f"{b.steady_hitches}/{b.pso_hitches}→{c.steady_hitches}/{c.pso_hitches}"
            if (b and c)
            else (f"NEW ({c.steady_hitches}/{c.pso_hitches})" if c else f"DEL ({b.steady_hitches}/{b.pso_hitches})")  # type: ignore[union-attr]
        )
        archive_cell = (
            c.archive_state
            if (b and c and b.archive_state == c.archive_state)
            else (f"{b.archive_state}→{c.archive_state}" if (b and c) else (c or b).archive_state)  # type: ignore[union-attr]
        )

        rows.append([
            title_cell,
            fmt_stop(b.stop_reason if b else None, c.stop_reason if c else None),
            fmt_float_delta(b.avg_fps if b else None, c.avg_fps if c else None, prec=1),
            fmt_float_delta(b.p50_ms if b else None, c.p50_ms if c else None, prec=2),
            fmt_int_delta(b.draws if b else None, c.draws if c else None),
            fmt_float_delta(
                b.tier_b_per_1k_draws if b else None,
                c.tier_b_per_1k_draws if c else None,
                prec=1,
            ),
            hitches_cell,
            fmt_int_delta(b.auhal_underruns if b else None, c.auhal_underruns if c else None),
            fmt_int_delta(b.unimpl_ordinals if b else None, c.unimpl_ordinals if c else None),
            fmt_float_delta(b.ssim if b else None, c.ssim if c else None, prec=3),
            fmt_float_delta(b.peak_rss_mib if b else None, c.peak_rss_mib if c else None, prec=1, unit=" MiB"),
            archive_cell,
        ])

    print(render_table(headers, rows, markdown=args.markdown))
    print(f"\nCompared {len(keys)} title(s): {len(regression_list)} regression(s), {len(advisory_list)} advisory notice(s).")
    for r in regression_list:
        print(f"  - REGRESSION: {r}")
    for a in advisory_list:
        print(f"  - ADVISORY:   {a}")

    if args.fail_on_regression and regression_list:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
