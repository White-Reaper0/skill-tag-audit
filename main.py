"""Run the full skill-tag audit: load -> annotate -> normalize -> evaluate -> analyse -> report."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.annotation import ANNOTATION_SOURCE, annotate_description
from src.data_loader import load_job_descriptions, load_taxonomy
from src.evaluator import classify, macro_metrics, micro_metrics, per_job_metrics
from src.failure_analysis import build_error_log, miss_rate_by_cue, miss_spread, summarize_patterns
from src.normalizer import normalize_tags, synonym_table

ROOT = Path(__file__).resolve().parent
DATA_JD = ROOT / "data" / "job-descriptions-tagged.csv"
DATA_TAX = ROOT / "data" / "skill-list.csv"
OUT = ROOT / "outputs"


def js(items: list[str]) -> str:
    return json.dumps(items, ensure_ascii=False)


def run_scenario(df, annotations, taxonomy, *, mode="lenient", optional_counts_as_wrong=True,
                 ambiguous_as_required=False):
    results, records = [], {}
    for row in df.itertuples():
        ann = annotations[row.jd_id]
        required, optional = list(ann.required), list(ann.optional)
        if ambiguous_as_required:
            required += ann.ambiguous_optional
            optional = [s for s in optional if s not in ann.ambiguous_optional]
        canon, unmapped, recs = normalize_tags(row.predicted_tags, taxonomy, mode)
        records[row.jd_id] = recs
        results.append(classify(row.jd_id, canon, unmapped, required, optional, optional_counts_as_wrong))
    return results, records


def verify(df, annotations, results, metrics) -> None:
    """Independent re-count of headline numbers; raises if anything disagrees."""
    n_required = sum(len(a.required) for a in annotations.values())
    assert len(results) == len(df), "every job must have exactly one result"
    assert metrics["tp"] + metrics["fn"] == n_required, "TP + FN must equal ground-truth required skills"
    for r in results:
        assert not set(r.correct) & set(r.wrong), r.jd_id
        assert set(r.correct) | set(r.missing) == set(annotations[r.jd_id].required), r.jd_id


def main() -> None:
    OUT.mkdir(exist_ok=True)
    taxonomy = load_taxonomy(DATA_TAX)
    df = load_job_descriptions(DATA_JD)

    # Ground truth is built from the description text only (predictions are never passed in).
    annotations = {r.jd_id: annotate_description(r.jd_id, r.title, r.description, taxonomy)
                   for r in df.itertuples()}

    results, records = run_scenario(df, annotations, taxonomy)
    primary = micro_metrics(results)
    verify(df, annotations, results, primary)

    # Annotation sheet
    rows = []
    for row, res in zip(df.itertuples(), results):
        ann = annotations[row.jd_id]
        canon, unmapped, _ = normalize_tags(row.predicted_tags, taxonomy)
        notes = list(ann.notes)
        syn = [f"{r.raw}->{r.canonical}" for r in records[row.jd_id] if r.method == "synonym"]
        if syn:
            notes.append("Synonyms normalized: " + ", ".join(syn) + ".")
        if unmapped:
            notes.append(f"Out-of-taxonomy tags counted WRONG: {unmapped}.")
        if res.optional_predicted:
            notes.append(f"Nice-to-have skills tagged (counted WRONG): {res.optional_predicted}.")
        if len(row.predicted_tags) != len(canon) + len(unmapped):
            notes.append("Duplicate tags removed after normalization.")
        pj = per_job_metrics(res)
        rows.append({
            "jd_id": row.jd_id, "title": row.title,
            "predicted_tags": js(row.predicted_tags),
            "normalized_predicted_tags": js(canon + unmapped),
            "required_ground_truth": js(ann.required),
            "optional_skills": js(ann.optional),
            "correct_tags": js(res.correct), "wrong_tags": js(res.wrong), "missing_tags": js(res.missing),
            "optional_tags_predicted": js(res.optional_predicted),
            "tp": res.tp, "fp": res.fp, "fn": res.fn,
            "precision": pj["precision"], "recall": pj["recall"], "f1": pj["f1"],
            "needs_manual_review": ann.needs_review,
            "annotation_source": ANNOTATION_SOURCE,
            "human_verified": False,
            "annotation_notes": " ".join(notes),
        })
    pd.DataFrame(rows).to_csv(OUT / "annotated_results.csv", index=False, encoding="utf-8")

    # Synonym table (documented mappings + every observed unmappable tag)
    unmapped_seen: dict[str, list[str]] = {}
    for jd_id, recs in records.items():
        for r in recs:
            if r.canonical is None:
                unmapped_seen.setdefault(r.raw, []).append(jd_id)
    synonym_table(unmapped_seen).to_csv(OUT / "synonym_mapping.csv", index=False, encoding="utf-8")

    # Failure analysis
    error_log = build_error_log(results, annotations, records, dict(zip(df.jd_id, df.description)))
    error_log.to_csv(OUT / "failure_analysis.csv", index=False, encoding="utf-8")
    patterns = summarize_patterns(error_log)

    # Sensitivity scenarios (same protocol, one assumption changed each)
    scenarios = {
        "optional_predictions_excluded": dict(optional_counts_as_wrong=False),
        "strict_no_synonym_mapping": dict(mode="strict"),
        "ambiguous_title_skills_as_required": dict(ambiguous_as_required=True),
    }
    sensitivity = {}
    for name, kw in scenarios.items():
        res_s, _ = run_scenario(df, annotations, taxonomy, **kw)
        sensitivity[name] = {"micro": micro_metrics(res_s), "macro": macro_metrics(res_s)}

    all_tags = [t for tags in df.predicted_tags for t in tags]
    subtype_counts = {k: int(v) for k, v in error_log["subtype"].value_counts().items()}
    metrics = {
        "protocol": "primary: lenient synonym normalization; nice-to-have predictions count as WRONG; "
                    "ambiguous title skills follow the text (optional)",
        "n_jobs": len(df),
        "total_predicted_tags_raw": len(all_tags),
        "total_predicted_tags_after_normalization_dedup": sum(r.tp + r.fp + len(r.excluded) for r in results),
        "ground_truth_required_skills": sum(len(a.required) for a in annotations.values()),
        "ground_truth_optional_skills": sum(len(a.optional) for a in annotations.values()),
        "jobs_flagged_for_manual_review": sorted(j for j, a in annotations.items() if a.needs_review),
        "micro": primary,
        "macro": macro_metrics(results),
        "optional_skill_predictions": {
            "count": sum(len(r.optional_predicted) for r in results),
            "jobs": sorted(r.jd_id for r in results if r.optional_predicted),
            "share_of_optional_skills_tagged": round(
                sum(len(r.optional_predicted) for r in results)
                / sum(len(a.optional) for a in annotations.values()), 4),
        },
        "error_subtype_counts": subtype_counts,
        "miss_rate_by_required_cue": miss_rate_by_cue(results, annotations),
        "miss_spread": miss_spread(error_log, results, annotations, dict(zip(df.jd_id, df.title))),
        "wrong_tags_explained_by_patterns": int(((error_log["label"] == "WRONG") & (error_log["pattern"] != "")).sum()),
        "jobs_with_perfect_tags": sorted(r.jd_id for r in results if r.fp == 0 and r.fn == 0),
        "failure_patterns": [{k: v for k, v in p.items() if k != "examples"} |
                             {"example_jd_ids": [e["jd_id"] for e in p["examples"]]} for p in patterns],
        "sensitivity": sensitivity,
    }
    (OUT / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    from src.report import build_report
    build_report(metrics, patterns, ROOT / "reports" / "final_report.pdf")

    m = primary
    print(f"Jobs: {len(df)} | raw tags: {len(all_tags)} | required GT: {m['required_total']}")
    print(f"TP={m['tp']} FP={m['fp']} FN={m['fn']} | P={m['precision']} R={m['recall']} F1={m['f1']}")
    print("Outputs written to", OUT, "and reports/final_report.pdf")


if __name__ == "__main__":
    main()
