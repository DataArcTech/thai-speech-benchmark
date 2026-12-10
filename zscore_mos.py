#!/usr/bin/env python3
"""Per-annotator Z-score normalization for blind Thai TTS MOS evaluations.

Eliminates individual rater scale bias across blind subjective listening tests:
1. Compute each annotator's mean and population/sample standard deviation across all rated items.
2. Convert each raw rating to z = (score - rater_mean) / rater_std.
3. Rescale back onto the global rating distribution: global_mean + z * global_std.
4. Aggregate calibrated scores per model (and optional evaluation dimension).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Sequence


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def std(values: Sequence[float], ddof: int = 0) -> float:
    if len(values) <= ddof:
        return 0.0
    m = mean(values)
    var = sum((v - m) ** 2 for v in values) / (len(values) - ddof)
    return math.sqrt(var)


def load_ratings(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    required = {"annotator", "model", "score"}
    if not rows or not required.issubset(rows[0].keys()):
        raise ValueError("Input CSV must contain columns: annotator, model, score (optional: dimension)")
    return rows


def calibrate_scores(rows: list[dict[str, str]], ddof: int = 0) -> dict[str, object]:
    by_annotator: dict[str, list[float]] = defaultdict(list)
    all_scores: list[float] = []
    for row in rows:
        val = float(row["score"])
        by_annotator[row["annotator"]].append(val)
        all_scores.append(val)

    global_mean = mean(all_scores)
    global_std = std(all_scores, ddof=ddof)

    annotator_stats = {
        ann: {"mean": round(mean(vals), 4), "std": round(std(vals, ddof=ddof), 4), "n": len(vals)}
        for ann, vals in sorted(by_annotator.items())
    }

    calibrated_by_model: dict[str, list[float]] = defaultdict(list)
    calibrated_by_model_dim: dict[tuple[str, str], list[float]] = defaultdict(list)

    for row in rows:
        ann = row["annotator"]
        model = row["model"]
        dim = row.get("dimension") or "overall"
        raw = float(row["score"])
        ann_vals = by_annotator[ann]
        ann_mean = mean(ann_vals)
        ann_std = std(ann_vals, ddof=ddof)
        z = 0.0 if ann_std == 0.0 else (raw - ann_mean) / ann_std
        calibrated = global_mean + z * global_std
        calibrated_by_model[model].append(calibrated)
        calibrated_by_model_dim[(model, dim)].append(calibrated)

    models_summary = []
    for model, vals in sorted(calibrated_by_model.items(), key=lambda kv: mean(kv[1]), reverse=True):
        dims = {
            dim: round(mean(dvals), 2)
            for (m, dim), dvals in sorted(calibrated_by_model_dim.items())
            if m == model
        }
        models_summary.append(
            {
                "model": model,
                "calibrated_mean": round(mean(vals), 2),
                "ratings": len(vals),
                "dimensions": dims,
            }
        )

    return {
        "global_baseline": {"mean": round(global_mean, 4), "std": round(global_std, 4), "n": len(all_scores)},
        "annotators": annotator_stats,
        "models": models_summary,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute per-annotator Z-score normalized scores from blind TTS ratings CSV."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="UTF-8 CSV with columns: annotator,model,score[,dimension]",
    )
    parser.add_argument(
        "--ddof",
        type=int,
        default=0,
        choices=(0, 1),
        help="Delta degrees of freedom for standard deviation (default: 0).",
    )
    args = parser.parse_args(argv)

    rows = load_ratings(args.input)
    result = calibrate_scores(rows, ddof=args.ddof)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
