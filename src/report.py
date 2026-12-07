"""Render the one-page PDF write-up. Every number comes from the computed metrics."""
from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

FONT_SIZE = 8.3
BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=FONT_SIZE, leading=10.2, spaceAfter=2)
H1 = ParagraphStyle("h1", parent=BODY, fontName="Helvetica-Bold", fontSize=12.5, leading=15, spaceAfter=3)
H2 = ParagraphStyle("h2", parent=BODY, fontName="Helvetica-Bold", fontSize=9.2, leading=11,
                    spaceBefore=4, spaceAfter=1.5, textColor=colors.HexColor("#1F3A5F"))
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7.9, leading=9.5, spaceAfter=0)
GRID = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#B0B8C4")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF5")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6)]

# Reader-facing label for each pattern's examples.
VERB = {"missed_required": "missed", "out_of_taxonomy": "tagged", "unsupported_by_text": "tagged",
        "optional_tagged_as_required": "tagged"}


def pct(x: float | None) -> str:
    return "undefined" if x is None else f"{100 * x:.1f}%"


def _examples(p: dict, verb: str) -> str:
    lines = []
    for n, e in enumerate(p["examples"]):
        skills = ", ".join(i["normalized"] for i in e["items"])
        line = f"<b>{e['jd_id']}</b> {verb} {skills}"
        ev = e["items"][0]["evidence"]
        if n == 0:
            line += " (none appear in the text)" if ev.startswith("(") else f": <i>\"{ev}\"</i>"
        lines.append(line)
    return "<br/>".join(lines)


def build_report(metrics: dict, patterns: list[dict], path: Path) -> int:
    """Write the PDF and return its page count (raises if it is not exactly one page)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    m, mac, sens = metrics["micro"], metrics["macro"], metrics["sensitivity"]
    opt, spread = metrics["optional_skill_predictions"], metrics["miss_spread"]
    P = lambda t: Paragraph(t, BODY)  # noqa: E731
    C = lambda t: Paragraph(t, CELL)  # noqa: E731

    story = [Paragraph("Skill-Tag Audit: How Often Are the Model's Tags Right?", H1),
             P("<b>Goal.</b> Measure how often the model's skill tags on 50 job descriptions (JDs) are right, "
               "and how often it misses a required skill. A wrong tag sends students to roles they cannot do; "
               "a missed tag hides roles they could.")]

    story.append(Paragraph("1. The check", H2))
    story.append(P(
        "<b>Ground truth from the text only</b> (the model's tags are never used). Every JD lists its skills in "
        "one <i>required</i> sentence (\"Required:\", \"We need someone who knows\", \"You must be comfortable "
        "with\", \"You will use ... every day\") and one <i>nice-to-have</i> sentence (\"Nice to have:\", "
        "\"Bonus if you have used\", \"... is a plus, not a must\"). Only approved skills from those sentences "
        f"are labelled; nothing is added from the job title. Result: {metrics['ground_truth_required_skills']} "
        f"required and {metrics['ground_truth_optional_skills']} nice-to-have skills."))
    story.append(P(
        "<b>CORRECT</b>: the tag is a required skill. <b>WRONG</b>: it is not (nice-to-have, not an approved "
        "skill, or not in the text). <b>MISSING</b>: a required skill that was not tagged. "
        "<b>Synonyms</b> are mapped first with a documented table (Excel = Microsoft Excel, Node = Node.js, "
        "Financial Modeling = Financial Modelling...), then duplicates are removed. Tags with no approved "
        "equivalent (Leadership, Teamwork...) are WRONG. <b>Nice-to-have</b> skills are never required, and "
        "tagging one is WRONG because matching treats every tag as a requirement. <b>Ambiguous:</b> "
        f"{' and '.join(metrics['jobs_flagged_for_manual_review'])} list the role's own skill only as "
        "nice-to-have; labelled as written, flagged, and tested both ways below."))

    story.append(Paragraph("2. The numbers (all 50 JDs)", H2))
    rows = [["Measure", "Result", "Counts behind it"],
            ["Tags that are right (precision)", pct(m["precision"]), f"{m['tp']} correct of {m['predicted_scored']} tags"],
            ["Required skills found (recall)", pct(m["recall"]), f"{m['tp']} found of {m['required_total']} required"],
            ["Required skills missed", pct(m["miss_rate"]), f"{m['fn']} missed of {m['required_total']} required"],
            ["F1", pct(m["f1"]), f"TP {m['tp']}, FP {m['fp']}, FN {m['fn']}"],
            ["Average per JD (precision / recall / F1)",
             f"{pct(mac['precision'])} / {pct(mac['recall'])} / {pct(mac['f1'])}",
             f"defined for {mac['precision_jobs_defined']} of {metrics['n_jobs']} JDs"],
            ["Nice-to-have skills tagged as if required", pct(opt["share_of_optional_skills_tagged"]),
             f"{opt['count']} of {metrics['ground_truth_optional_skills']}"]]
    t = Table(rows, colWidths=[70 * mm, 45 * mm, 67 * mm])
    t.setStyle(TableStyle(GRID + [("FONT", (0, 0), (-1, -1), "Helvetica", FONT_SIZE - 0.3),
                                  ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", FONT_SIZE - 0.3)]))
    story += [t, Spacer(1, 2)]
    s_opt = sens["optional_predictions_excluded"]["micro"]
    s_str = sens["strict_no_synonym_mapping"]["micro"]
    s_amb = sens["ambiguous_title_skills_as_required"]["micro"]
    story.append(P(
        f"<b>If a judgement call changes:</b> ignore nice-to-have tags, precision {pct(s_opt['precision'])}; "
        f"no synonym mapping, precision {pct(s_str['precision'])} and recall {pct(s_str['recall'])}; "
        f"ambiguous skills counted as required, precision {pct(s_amb['precision'])}, recall "
        f"{pct(s_amb['recall'])}. Only {len(metrics['jobs_with_perfect_tags'])} of {metrics['n_jobs']} JDs "
        "are tagged perfectly."))

    story.append(Paragraph("3. Three ways it fails", H2))
    role, rr = next(iter(spread["miss_rate_by_role"].items()))
    extra = {0: f" {m['fn']} misses cover {spread['distinct_skills_missed']} different skills (at most "
                f"{spread['max_misses_for_one_skill']} each) and list positions "
                f"{', '.join(spread['missed_position_counts'])}. Worst role: {role} "
                f"({rr['fn']} of {rr['tp'] + rr['fn']}).",
             1: "", 2: ""}
    prow = [["Pattern", "Why it happens / impact on matching", "Examples (jd_id)"]]
    for i, p in enumerate(patterns):
        verb = VERB[next(iter(p["subtype_counts"]), "out_of_taxonomy")]  # pattern may have 0 errors
        prow.append([C(f"<b>{p['pattern'][3:]}</b><br/>{p['error_count']} errors in {p['jobs_affected']} JDs"),
                     C(f"{p['why']}{extra[i]} <i>Impact:</i> {p['impact']}"), C(_examples(p, verb))])
    pt = Table(prow, colWidths=[36 * mm, 78 * mm, 68 * mm])
    pt.setStyle(TableStyle(GRID + [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", FONT_SIZE - 0.3)]))
    story += [pt, Spacer(1, 1)]
    story.append(P(
        f"Patterns 2 and 3 explain {metrics['wrong_tags_explained_by_patterns']} of {m['fp']} wrong tags. "
        "Synonym drift (Excel, Node...) is not scored as an error, but it is why exact string matching "
        "scores so much lower."))

    story.append(Paragraph("4. The fix to make first", H2))
    story.append(P(
        "<b>Change:</b> make the tagger return structured, evidence-backed output. For each skill: an ID from "
        "the approved list (closed enum), a level (<i>required</i> or <i>nice-to-have</i>) and the sentence "
        "that supports it. A validator drops tags whose sentence is not in the JD, sends back approved skills "
        "that appear in the text but were not returned, and passes only <i>required</i> tags to matching. "
        f"<b>Why:</b> it targets every wrong tag here ({metrics['wrong_tags_explained_by_patterns']} of "
        f"{m['fp']}: patterns 2 and 3) and synonym drift, and the completeness check targets pattern 1. "
        "<b>How to check it worked:</b> tag a new held-out set of about 150 JDs with varied wording, labelled "
        "by two people (report Cohen's kappa). Score old and new taggers with this protocol, with bootstrap "
        "95% CIs. Success = precision up 10+ points, recall not lower, zero unapproved tags. "
        "<i>Proposed only; not built or tested.</i>"))

    story.append(Paragraph("5. AI use and limits", H2))
    story.append(P(
        "Claude (Anthropic) wrote the Python pipeline, extraction rules, synonym table, pattern grouping and "
        "a draft of this report, and checked all 50 labels against the text. "
        "The author reviewed the method and results; no labels were changed by hand. Labels were "
        "cross-checked by a second, separately written method (agreement on 50/50 JDs); individual "
        "labels have not been hand-verified. "
        "Limits: all 50 JDs follow one template, so text-cue labelling is near-exact here but would need human "
        "labels on free-form JDs; small samples per role."))

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm,
                            topMargin=11 * mm, bottomMargin=9 * mm, title="Skill-Tag Audit",
                            author="", subject="Model evaluation work sample")
    doc.build(story)
    if doc.page != 1:
        raise RuntimeError(f"Report must fit on one page; it has {doc.page}")
    return doc.page
