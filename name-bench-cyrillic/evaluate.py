#!/usr/bin/env python3
"""Evaluate opensanctions/nomenklatura's LogicV2 (and Levenshtein floor) on cyrillic_cis.

Uses nomenklatura/contrib/name_bench/run.py's exact harness functions and
comparators/logicv2.py (LogicV2.compare with default_config) so numbers are
100% apples-to-apples with upstream name_bench runs.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import types
from pathlib import Path

# If system PyICU is not installed, provide a thin icu.Transliterator shim
# backed by rigour._core.maybe_ascii (Rust ICU4X) + text_unidecode.
# Note: for Latin and Cyrillic (100% of this benchmark), rigour.text.translit.ascii_text
# executes rigour._core.maybe_ascii directly and never invokes normality/icu;
# verified 0/122 diffs (exact 4-decimal parity) against logicv2-frozen.csv.
try:
    import icu  # noqa: F401
except ImportError:
    from rigour._core import maybe_ascii
    from text_unidecode import unidecode

    class _Transliterator:
        @classmethod
        def createInstance(cls, _script: str) -> "_Transliterator":
            return cls()

        def transliterate(self, text: str) -> str:
            out = maybe_ascii(text)
            return out if out.isascii() else unidecode(out)

    _icu = types.ModuleType("icu")
    _icu.Transliterator = _Transliterator  # type: ignore[attr-defined]
    sys.modules["icu"] = _icu

NAME_BENCH_DIR = Path("/tmp/oss-ukraine/nomenklatura/contrib/name_bench")
sys.path.insert(0, str(NAME_BENCH_DIR))

from comparators import COMPARATORS  # noqa: E402
from rich.console import Console  # noqa: E402
import run as nb_run  # noqa: E402

HERE = Path(__file__).parent
DEFAULT_CSV = HERE / "cases.csv"
DEFAULT_OUT = HERE / "results"


def summarize_json(results: list[nb_run.CaseResult], comparator_name: str, threshold: float) -> dict:
    overall = nb_run.confusion(results)

    by_cat: dict[str, list[nb_run.CaseResult]] = collections.defaultdict(list)
    by_qual: dict[str, list[nb_run.CaseResult]] = collections.defaultdict(list)
    by_schema: dict[str, list[nb_run.CaseResult]] = collections.defaultdict(list)
    for r in results:
        by_cat[r.category].append(r)
        by_qual[r.quality].append(r)
        by_schema[r.schema].append(r)

    calibration = {}
    for q in nb_run.QUALITY_TIERS:
        m_scores = [r.score for r in by_qual.get(q, []) if r.is_match]
        n_scores = [r.score for r in by_qual.get(q, []) if not r.is_match]
        calibration[q] = {
            "match_n": len(m_scores),
            "match_mean": round(sum(m_scores) / len(m_scores), 4) if m_scores else None,
            "nonmatch_n": len(n_scores),
            "nonmatch_mean": round(sum(n_scores) / len(n_scores), 4) if n_scores else None,
        }

    strong_failures = [
        {
            "case_id": r.case_id,
            "schema": r.schema,
            "category": r.category,
            "outcome": r.outcome,
            "score": round(r.score, 4),
            "name1": r.name1,
            "name2": r.name2,
            "notes": r.notes,
        }
        for r in sorted(
            (r for r in results if r.quality == "STRONG" and r.outcome in ("FP", "FN")),
            key=lambda r: (r.outcome, -abs(r.score - r.threshold)),
        )
    ]

    top_fps = [
        {
            "case_id": r.case_id,
            "schema": r.schema,
            "quality": r.quality,
            "category": r.category,
            "score": round(r.score, 4),
            "name1": r.name1,
            "name2": r.name2,
            "notes": r.notes,
        }
        for r in sorted((r for r in results if r.outcome == "FP"), key=lambda r: -r.score)[:25]
    ]

    top_fns = [
        {
            "case_id": r.case_id,
            "schema": r.schema,
            "quality": r.quality,
            "category": r.category,
            "score": round(r.score, 4),
            "name1": r.name1,
            "name2": r.name2,
            "notes": r.notes,
        }
        for r in sorted((r for r in results if r.outcome == "FN"), key=lambda r: r.score)[:25]
    ]

    return {
        "comparator": comparator_name,
        "threshold": threshold,
        "overall": overall,
        "by_schema": {k: nb_run.confusion(v) for k, v in sorted(by_schema.items())},
        "by_quality": {q: nb_run.confusion(by_qual[q]) for q in nb_run.QUALITY_TIERS if q in by_qual},
        "by_category": {k: nb_run.confusion(v) for k, v in sorted(by_cat.items())},
        "calibration": calibration,
        "strong_failure_count": len(strong_failures),
        "strong_failures": strong_failures,
        "top_fps": top_fps,
        "top_fns": top_fns,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate nomenklatura logicv2 on cyrillic_cis benchmark")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("-t", "--threshold", type=float, default=0.7)
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument(
        "-c",
        "--comparators",
        nargs="+",
        default=["logicv2", "levenshtein"],
        choices=sorted(COMPARATORS),
    )
    args = parser.parse_args()

    console = Console(width=140)
    rows = nb_run.load_cases(args.csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    reports = {}
    for comp_name in args.comparators:
        console.rule(f"[bold cyan]{comp_name}[/bold cyan]")
        results = nb_run.evaluate(rows, COMPARATORS[comp_name], args.threshold)
        out_csv = args.out_dir / f"{comp_name}-results.csv"
        nb_run.dump_csv(results, out_csv)
        nb_run.print_summary(results, args.threshold, args.top, console)
        reports[comp_name] = summarize_json(results, comp_name, args.threshold)

        # Also check sensitivity across thresholds [0.60, 0.70, 0.75, 0.80, 0.85]
        if comp_name == "logicv2":
            sweep = {}
            for th in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85):
                r_th = [
                    nb_run.CaseResult(
                        r.case_group, r.case_id, r.schema, r.name1, r.name2,
                        r.is_match, r.quality, r.category, r.notes, r.score, th,
                    )
                    for r in results
                ]
                sweep[f"{th:.2f}"] = nb_run.confusion(r_th)
            reports[comp_name]["threshold_sweep"] = sweep

    report_path = args.out_dir / "eval_report.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(reports, fh, ensure_ascii=False, indent=2)
    console.print(f"\nSaved full JSON report to [cyan]{report_path}[/cyan]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
