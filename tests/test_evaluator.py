import inspect
from pathlib import Path

import pandas as pd
import pytest

from src.annotation import annotate_description
from src.data_loader import DataValidationError, load_job_descriptions, load_taxonomy, parse_tags
from src.evaluator import JobResult, classify, f1, macro_metrics, micro_metrics, precision, recall
from src.normalizer import normalize_tags

# The real approved taxonomy, so synonym targets are validated against it.
TAX = load_taxonomy(Path(__file__).resolve().parents[1] / "data" / "skill-list.csv")


# --- metric formulas -------------------------------------------------------------------------
def test_precision_recall_f1_values():
    assert precision(3, 1) == pytest.approx(0.75)
    assert recall(3, 2) == pytest.approx(0.6)
    p, r = 0.75, 0.6
    assert f1(3, 1, 2) == pytest.approx(2 * p * r / (p + r))


def test_zero_denominators_are_undefined_not_zero():
    assert precision(0, 0) is None      # no predictions
    assert recall(0, 0) is None         # no required skills
    assert f1(0, 0, 0) is None          # nothing at all


def test_f1_is_zero_when_no_true_positives_but_errors_exist():
    assert precision(0, 2) == 0.0
    assert f1(0, 2, 3) == 0.0


def test_macro_skips_undefined_jobs_and_reports_them():
    defined = JobResult("A", correct=["x"], wrong=["y"])          # P = 0.5, R = 1.0
    undefined = JobResult("B")                                    # nothing predicted, nothing required
    m = macro_metrics([defined, undefined])
    assert m["precision"] == 0.5 and m["precision_jobs_defined"] == 1 and m["precision_jobs_undefined"] == 1


def test_micro_pools_counts():
    m = micro_metrics([JobResult("A", correct=["a", "b"], wrong=["c"]), JobResult("B", missing=["d"])])
    assert (m["tp"], m["fp"], m["fn"]) == (2, 1, 1)
    assert m["precision"] == pytest.approx(2 / 3, abs=1e-4) and m["recall"] == pytest.approx(2 / 3, abs=1e-4)


# --- normalization ---------------------------------------------------------------------------
def test_synonyms_map_to_taxonomy():
    canon, unmapped, _ = normalize_tags(["Excel", "Node", "JS", "Financial Modeling", "ML"], TAX)
    assert canon == ["Microsoft Excel", "Node.js", "JavaScript", "Financial Modelling", "Machine Learning"]
    assert unmapped == []


def test_case_and_whitespace_normalized():
    canon, _, recs = normalize_tags(["  python ", "sql"], TAX)
    assert canon == ["Python", "SQL"] and {r.method for r in recs} == {"case"}


def test_out_of_taxonomy_tags_are_kept_unmapped_not_coerced():
    canon, unmapped, _ = normalize_tags(["Leadership", "Python"], TAX)
    assert canon == ["Python"] and unmapped == ["Leadership"]


def test_strict_mode_disables_synonyms():
    canon, unmapped, _ = normalize_tags(["Excel", "Python"], TAX, mode="strict")
    assert canon == ["Python"] and unmapped == ["Excel"]


# --- duplicates ------------------------------------------------------------------------------
def test_duplicate_predictions_counted_once():
    canon, _, _ = normalize_tags(["Excel", "Microsoft Excel", "excel", "Python"], TAX)
    assert canon == ["Microsoft Excel", "Python"]
    res = classify("J", canon, [], required=["Microsoft Excel"], optional=[])
    assert (res.tp, res.fp, res.fn) == (1, 1, 0)


def test_duplicate_unmapped_tags_counted_once():
    _, unmapped, _ = normalize_tags(["Teamwork", "teamwork"], TAX)
    assert unmapped == ["Teamwork"]


# --- classification --------------------------------------------------------------------------
def test_classify_correct_wrong_missing_and_optional():
    res = classify("J", ["Python", "Git", "Zendesk"], ["Leadership"], required=["Python", "SQL"], optional=["Git"])
    assert res.correct == ["Python"]
    assert res.wrong == ["Git", "Zendesk", "Leadership"]
    assert res.missing == ["SQL"]
    assert res.optional_predicted == ["Git"]


def test_optional_can_be_excluded_from_scoring():
    res = classify("J", ["Python", "Git"], [], required=["Python"], optional=["Git"], optional_counts_as_wrong=False)
    assert (res.tp, res.fp, res.fn) == (1, 0, 0) and res.excluded == ["Git"]


# --- annotation ------------------------------------------------------------------------------
def test_annotation_never_receives_predictions():
    assert "tag" not in " ".join(inspect.signature(annotate_description).parameters)


def test_annotation_splits_required_and_optional_and_keeps_node_js_intact():
    desc = ("Join X as a Backend Intern. You will use Node.js, Python and Git every day. "
            "SQL is a plus, not a must. Good communication matters in this team.")
    a = annotate_description("J", "Backend Intern", desc, TAX)
    assert a.required == ["Node.js", "Python", "Git"] and a.optional == ["SQL"] and not a.needs_review


def test_user_research_does_not_imply_research():
    desc = "Join X as a Designer. Required: User Research and Git. Nice to have: Python."
    a = annotate_description("J", "Designer", desc, TAX)
    assert a.required == ["User Research", "Git"] and "Research" not in a.required


def test_title_skill_listed_as_optional_is_flagged_ambiguous():
    desc = "Join X as a Customer Support Intern. Required: Zendesk. Nice to have: Customer Support."
    a = annotate_description("J", "Customer Support Intern", desc, TAX)
    assert a.optional == ["Customer Support"] and a.ambiguous_optional == ["Customer Support"] and a.needs_review


def test_unknown_skill_phrase_is_flagged_not_guessed():
    # "Cobol" is not in the taxonomy.
    a = annotate_description("J", "Intern", "Required: Python and Cobol.", TAX)
    assert a.required == ["Python"] and a.needs_review


# --- input validation ------------------------------------------------------------------------
def test_parse_tags_drops_empty_entries():
    assert parse_tags("A; ;B;  C ;") == ["A", "B", "C"]


def test_loader_rejects_duplicate_ids(tmp_path):
    p = tmp_path / "jd.csv"
    pd.DataFrame({"jd_id": ["JD001", "JD001"], "title": ["t", "t"], "company": ["c", "c"],
                  "description": ["d", "d"], "model_tags": ["A", "B"]}).to_csv(p, index=False)
    with pytest.raises(DataValidationError, match="Duplicate"):
        load_job_descriptions(p)


# --- independent cross-check of all 50 real labels ---------------------------------------------
def _independent_labels(title: str, description: str) -> tuple[set[str], set[str]]:
    """Separately written method: find every taxonomy mention after the job title; a mention is
    nice-to-have if its sentence contains an optional marker, otherwise required."""
    import re
    body = description.split(title, 1)[1]
    req, opt = set(), set()
    for sentence in re.split(r"\.\s+(?=[A-Z])", body):
        found, rest = set(), sentence
        for skill in sorted(TAX, key=len, reverse=True):
            pat = r"(?<![\w.])" + re.escape(skill) + r"(?![\w]|\.\w)"
            if re.search(pat, rest):
                found.add(skill)
                rest = re.sub(pat, "#", rest)
        markers = ("Bonus if", "Nice to have", "is a plus, not a must")
        (opt if any(m in sentence for m in markers) else req).update(found)
    return req, opt


def test_labels_agree_with_independent_method_on_all_jobs():
    df = load_job_descriptions(Path(__file__).resolve().parents[1] / "data" / "job-descriptions-tagged.csv")
    for row in df.itertuples():
        a = annotate_description(row.jd_id, row.title, row.description, TAX)
        assert (set(a.required), set(a.optional)) == _independent_labels(row.title, row.description), row.jd_id
