"""Turn per-job classification results into an itemised error log and pattern summaries.

Each WRONG / MISSING item gets one error subtype decided by rule (no manual picking):
  optional_tagged_as_required  predicted skill is a nice-to-have in the description
  out_of_taxonomy              predicted tag has no taxonomy equivalent (e.g. soft skills)
  unsupported_by_text          predicted taxonomy skill is not mentioned in the description at all
  missed_required              required skill was not predicted
Synonym-normalized tags are logged too (subtype synonym_variant) but are NOT errors under the
primary protocol; they only become errors in the strict sensitivity run.
"""
from __future__ import annotations

from collections import defaultdict

import pandas as pd

from .annotation import Annotation
from .evaluator import JobResult
from .normalizer import NormalizedTag

# The three reported patterns, each a union of rule-assigned subtypes.
PATTERNS: dict[str, dict[str, object]] = {
    "P1 Under-tagging of explicitly required skills": {
        "subtypes": ["missed_required"],
        "why": "Skills named in the required-skills sentence are dropped. The misses look unsystematic, "
               "so this is incomplete extraction rather than a blind spot for one skill.",
        "impact": "Qualified students never see the role (hidden jobs).",
    },
    "P2 Tags not grounded in the text (off-taxonomy soft skills, unrelated tech)": {
        "subtypes": ["out_of_taxonomy", "unsupported_by_text"],
        "why": "The model adds generic soft skills (Leadership, Teamwork) and unrelated taxonomy skills "
               "(Kubernetes, Blockchain, SAP) that appear nowhere in the description; output is not "
               "constrained to the taxonomy or to evidence in the text.",
        "impact": "Students are matched on skills the job never asked for; off-taxonomy tags cannot be "
                  "matched at all.",
    },
    "P3 Nice-to-have skills tagged as required": {
        "subtypes": ["optional_tagged_as_required"],
        "why": "The model does not read requirement-strength cues ('Bonus if', 'Nice to have', "
               "'is a plus, not a must') and treats every mentioned skill alike.",
        "impact": "Students who lack an optional skill are wrongly filtered out, or ranked as missing it.",
    },
}
SUBTYPE_TO_PATTERN = {st: name for name, p in PATTERNS.items() for st in p["subtypes"]}


def _evidence(description: str, skill: str) -> str:
    for sentence in description.split(". "):
        if skill.casefold() in sentence.casefold():
            return sentence.strip().rstrip(".") + "."
    return "(skill not mentioned in description)"


def build_error_log(results: list[JobResult], annotations: dict[str, Annotation],
                    records: dict[str, list[NormalizedTag]], descriptions: dict[str, str]) -> pd.DataFrame:
    rows = []
    for res in results:
        ann, desc = annotations[res.jd_id], descriptions[res.jd_id]
        raw_for = defaultdict(list)
        for rec in records[res.jd_id]:
            raw_for[rec.canonical or rec.raw].append(rec.raw)
        for rec in records[res.jd_id]:
            if rec.method == "synonym":
                rows.append(dict(jd_id=res.jd_id, label="NORMALIZED (not an error)", subtype="synonym_variant",
                                 predicted_raw=rec.raw, normalized=rec.canonical,
                                 correct_interpretation=f"'{rec.raw}' = taxonomy skill '{rec.canonical}'",
                                 evidence=_evidence(desc, rec.canonical)))
        for tag in res.wrong:
            if tag in ann.optional:
                subtype, interp = "optional_tagged_as_required", f"'{tag}' is nice-to-have, not required"
            elif tag in res.correct or tag in ann.required:
                continue  # cannot happen; guard
            elif any(r.raw == tag and r.canonical is None for r in records[res.jd_id]):
                subtype, interp = "out_of_taxonomy", f"'{tag}' is not an approved skill; should not be tagged"
            else:
                subtype, interp = "unsupported_by_text", f"'{tag}' is not mentioned in the description"
            rows.append(dict(jd_id=res.jd_id, label="WRONG", subtype=subtype,
                             predicted_raw="; ".join(raw_for.get(tag, [tag])), normalized=tag,
                             correct_interpretation=interp, evidence=_evidence(desc, tag)))
        for tag in res.missing:
            rows.append(dict(jd_id=res.jd_id, label="MISSING", subtype="missed_required", predicted_raw="",
                             normalized=tag, correct_interpretation=f"'{tag}' is required but was not tagged",
                             evidence=_evidence(desc, tag)))
    df = pd.DataFrame(rows, columns=["jd_id", "label", "subtype", "predicted_raw", "normalized",
                                     "correct_interpretation", "evidence"])
    df.insert(3, "pattern", df["subtype"].map(SUBTYPE_TO_PATTERN).fillna(""))
    return df


def summarize_patterns(error_log: pd.DataFrame, n_examples: int = 3) -> list[dict]:
    """Counts, affected jobs and the first `n_examples` distinct jd_ids for each pattern."""
    out = []
    for name, spec in PATTERNS.items():
        sub = error_log[error_log["pattern"] == name]
        examples = []
        order = sub.groupby("jd_id").size().sort_values(ascending=False, kind="stable").index
        for jd_id in order:
            grp = sub[sub["jd_id"] == jd_id]
            examples.append({"jd_id": jd_id, "items": grp[["normalized", "correct_interpretation", "evidence"]]
                             .to_dict("records")})
            if len(examples) == n_examples:
                break
        out.append({"pattern": name, "error_count": int(len(sub)),
                    "subtype_counts": {k: int(v) for k, v in sub["subtype"].value_counts().items()},
                    "jobs_affected": int(sub["jd_id"].nunique()), "why": spec["why"],
                    "impact": spec["impact"], "examples": examples})
    return out


def miss_rate_by_cue(results: list[JobResult], annotations: dict[str, Annotation]) -> dict[str, dict]:
    """FN / (TP + FN) grouped by the wording used to introduce required skills."""
    agg: dict[str, dict] = {}
    for r in results:
        d = agg.setdefault(annotations[r.jd_id].required_cue, {"jobs": 0, "tp": 0, "fn": 0})
        d["jobs"] += 1; d["tp"] += r.tp; d["fn"] += r.fn
    for d in agg.values():
        d["miss_rate"] = round(d["fn"] / (d["tp"] + d["fn"]), 4) if d["tp"] + d["fn"] else None
    return agg


def miss_spread(error_log: pd.DataFrame, results: list[JobResult], annotations: dict[str, Annotation],
                titles: dict[str, str]) -> dict:
    """Evidence on whether misses are systematic: by skill, by list position and by role."""
    miss = error_log[error_log["subtype"] == "missed_required"]
    by_skill = miss["normalized"].value_counts()
    positions, last_item = [], 0
    for r in results:
        req = annotations[r.jd_id].required
        for s in r.missing:
            positions.append(req.index(s) + 1)
            last_item += req.index(s) == len(req) - 1
    by_role: dict[str, dict] = {}
    for r in results:
        d = by_role.setdefault(titles[r.jd_id], {"tp": 0, "fn": 0})
        d["tp"] += r.tp; d["fn"] += r.fn
    for d in by_role.values():
        d["miss_rate"] = round(d["fn"] / (d["tp"] + d["fn"]), 4)
    return {"distinct_skills_missed": int(by_skill.size), "max_misses_for_one_skill": int(by_skill.max()),
            "missed_position_counts": {str(k): positions.count(k) for k in sorted(set(positions))},
            "missed_last_item_in_list": int(last_item),
            "miss_rate_by_role": dict(sorted(by_role.items(), key=lambda kv: -kv[1]["miss_rate"]))}
