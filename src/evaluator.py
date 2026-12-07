"""Classify predicted tags against ground truth and compute precision / recall / F1.

Undefined ratios (zero denominator) are returned as None, never silently as 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class JobResult:
    jd_id: str
    correct: list[str] = field(default_factory=list)      # TP: predicted and required
    wrong: list[str] = field(default_factory=list)        # FP: predicted, not required
    missing: list[str] = field(default_factory=list)      # FN: required, not predicted
    optional_predicted: list[str] = field(default_factory=list)  # predicted nice-to-have skills
    excluded: list[str] = field(default_factory=list)     # predictions left out of scoring

    @property
    def tp(self) -> int: return len(self.correct)
    @property
    def fp(self) -> int: return len(self.wrong)
    @property
    def fn(self) -> int: return len(self.missing)


def safe_div(num: float, den: float) -> float | None:
    return None if den == 0 else num / den


def precision(tp: int, fp: int) -> float | None:
    return safe_div(tp, tp + fp)


def recall(tp: int, fn: int) -> float | None:
    return safe_div(tp, tp + fn)


def f1(tp: int, fp: int, fn: int) -> float | None:
    """F1 = 2TP / (2TP + FP + FN): equals 2PR/(P+R) when both are defined, and is 0 (not
    undefined) when TP = 0 but there were predictions or required skills. Undefined only if all are 0."""
    return safe_div(2 * tp, 2 * tp + fp + fn)


def classify(jd_id: str, predicted: list[str], unmapped: list[str], required: list[str],
             optional: list[str], optional_counts_as_wrong: bool = True) -> JobResult:
    """predicted: normalized taxonomy skills (deduplicated); unmapped: tags outside the taxonomy."""
    req = set(required)
    res = JobResult(jd_id)
    for skill in predicted:
        if skill in req:
            res.correct.append(skill)
            continue
        if skill in optional:
            res.optional_predicted.append(skill)
            if not optional_counts_as_wrong:
                res.excluded.append(skill)
                continue
        res.wrong.append(skill)
    res.wrong.extend(unmapped)
    res.missing = [s for s in required if s not in predicted]
    return res


def _rate(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def micro_metrics(results: list[JobResult]) -> dict:
    tp = sum(r.tp for r in results)
    fp = sum(r.fp for r in results)
    fn = sum(r.fn for r in results)
    p, r_, f = precision(tp, fp), recall(tp, fn), f1(tp, fp, fn)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "predicted_scored": tp + fp, "required_total": tp + fn,
        "precision": _rate(p), "recall": _rate(r_), "f1": _rate(f),
        "wrong_rate": _rate(safe_div(fp, tp + fp)),
        "miss_rate": _rate(safe_div(fn, tp + fn)),
    }


def _mean_defined(values: list[float | None]) -> tuple[float | None, int, int]:
    defined = [v for v in values if v is not None]
    return (_rate(sum(defined) / len(defined)) if defined else None), len(defined), len(values) - len(defined)


def per_job_metrics(r: JobResult) -> dict:
    return {"precision": _rate(precision(r.tp, r.fp)), "recall": _rate(recall(r.tp, r.fn)),
            "f1": _rate(f1(r.tp, r.fp, r.fn))}


def macro_metrics(results: list[JobResult]) -> dict:
    """Unweighted mean of per-job scores over jobs where the score is defined."""
    out = {}
    for name in ("precision", "recall", "f1"):
        mean, n_def, n_undef = _mean_defined([per_job_metrics(r)[name] for r in results])
        out[name] = mean
        out[f"{name}_jobs_defined"] = n_def
        out[f"{name}_jobs_undefined"] = n_undef
    return out
