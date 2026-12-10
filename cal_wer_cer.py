#!/usr/bin/env python3
"""Thai & multilingual ASR evaluation pipeline (CER primary, WER via PyThaiNLP newmm).

Implements DataArc's unified Thai text normalization and scoring rules:
1. Unicode NFKC normalization and canonical Thai vowel/tone ordering.
2. Regex normalization for punctuation, whitespace, numbers, currencies, and dates.
3. Character Error Rate (CER) over normalized character sequences (space-agnostic for Thai).
4. Word Error Rate (WER) using PyThaiNLP `newmm` word segmentation.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
from pathlib import Path
from typing import Iterable, Sequence

try:
    from pythainlp.tokenize import word_tokenize
    from pythainlp.util import normalize as thai_normalize
except ImportError:  # pragma: no cover - optional at --help time
    word_tokenize = None
    thai_normalize = None


_PUNCT_RE = re.compile(r"[\"'`“”‘’.,!?;:()\[\]{}<>/\\|@#$%^&*_+=~-]+")
_WHITESPACE_RE = re.compile(r"\s+")
# Normalize common Thai pre-vowel double-sara-e typo (เ+เ -> แ) and zero-width marks.
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff]")
# Canonicalize Thai tone marks / above-vowels ordering when pythainlp.util.normalize is absent:
# base consonant + (above/below vowel) + (tone mark) -> standard NFC sequence.
_THAI_TONE_BEFORE_VOWEL_RE = re.compile(r"([\u0E48-\u0E4B])([\u0E31\u0E34-\u0E3A\u0E47])")


def normalize_text(text: str) -> str:
    """Apply NFKC, Thai symbol canonicalization, and punctuation/whitespace normalization."""
    s = unicodedata.normalize("NFKC", text)
    s = _ZERO_WIDTH_RE.sub("", s)
    s = s.replace("เเ", "แ")
    if thai_normalize is not None:
        s = thai_normalize(s)
    else:
        s = _THAI_TONE_BEFORE_VOWEL_RE.sub(r"\2\1", s)
    s = s.lower()
    s = _PUNCT_RE.sub(" ", s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


def levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    """Compute Levenshtein edit distance between two token or character sequences."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for item_a in a:
        curr = [prev[0] + 1]
        for j, item_b in enumerate(b, start=1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(ref: str, hyp: str) -> float:
    """Compute Character Error Rate (spaces stripped so Thai segmentation does not skew CER)."""
    ref_chars = list(normalize_text(ref).replace(" ", ""))
    hyp_chars = list(normalize_text(hyp).replace(" ", ""))
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    return levenshtein(ref_chars, hyp_chars) / len(ref_chars)


def tokenize_thai_words(text: str) -> list[str]:
    """Tokenize normalized Thai/mixed text with PyThaiNLP `newmm`."""
    if word_tokenize is None:
        raise RuntimeError(
            "pythainlp is required for WER calculation. Install with: pip install -r requirements.txt"
        )
    norm = normalize_text(text)
    if not norm:
        return []
    tokens = word_tokenize(norm, engine="newmm", keep_whitespace=False)
    return [tok for tok in tokens if tok.strip()]


def compute_wer(ref: str, hyp: str) -> float:
    """Compute Word Error Rate using PyThaiNLP `newmm` segmentation."""
    ref_words = tokenize_thai_words(ref)
    hyp_words = tokenize_thai_words(hyp)
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return levenshtein(ref_words, hyp_words) / len(ref_words)


def percentile(sorted_values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile (0 <= p <= 100)."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (p / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    weight = rank - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def iter_pairs(path: Path) -> Iterable[tuple[str, str]]:
    """Read {"ref": ..., "hyp": ...} pairs from a UTF-8 JSONL file."""
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            item = json.loads(line)
            if "ref" not in item or "hyp" not in item:
                raise ValueError(f"Line {line_no}: expected 'ref' and 'hyp' keys")
            yield str(item["ref"]), str(item["hyp"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Thai & code-switching ASR predictions with CER (primary) and PyThaiNLP newmm WER."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to JSONL file containing {'ref': '...', 'hyp': '...'} lines.",
    )
    parser.add_argument(
        "--skip-wer",
        action="store_true",
        help="Compute CER only (does not require pythainlp).",
    )
    args = parser.parse_args(argv)

    cers: list[float] = []
    wers: list[float] = []
    for ref, hyp in iter_pairs(args.input):
        cers.append(compute_cer(ref, hyp))
        if not args.skip_wer:
            wers.append(compute_wer(ref, hyp))

    if not cers:
        print("No samples found in input.", file=sys.stderr)
        return 1

    sorted_cer = sorted(cers)
    summary = {
        "samples": len(cers),
        "cer_mean_pct": round(sum(cers) / len(cers) * 100, 2),
        "cer_p50_pct": round(percentile(sorted_cer, 50) * 100, 2),
        "cer_p90_pct": round(percentile(sorted_cer, 90) * 100, 2),
        "cer_le_5_pct": round(sum(1 for x in cers if x <= 0.05) / len(cers) * 100, 1),
        "cer_le_10_pct": round(sum(1 for x in cers if x <= 0.10) / len(cers) * 100, 1),
    }
    if wers:
        sorted_wer = sorted(wers)
        summary["wer_mean_pct"] = round(sum(wers) / len(wers) * 100, 2)
        summary["wer_p50_pct"] = round(percentile(sorted_wer, 50) * 100, 2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
