# Skill-Tag Audit

### One in four skill tags is wrong, and one in seven required skills goes missing.

[![tests](https://github.com/White-Reaper0/skill-tag-audit/actions/workflows/tests.yml/badge.svg)](https://github.com/White-Reaper0/skill-tag-audit/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![reproducible](https://img.shields.io/badge/outputs-byte--for--byte%20reproducible-success)

A job board matches students to internships using skill tags that a model pulls out of each job description. If a tag is wrong, students get sent to roles they can't do. If a tag is missing, students never see a role they *could* do.

This repo checks that model independently. It builds the correct answer from the job text alone, scores every tag, groups the errors into three patterns, and proposes one fix, with every number traceable to a single command.

> **Read the one-page report:** [`reports/final_report.pdf`](reports/final_report.pdf)
> **See every label:** [`outputs/annotated_results.csv`](outputs/annotated_results.csv)

---

## The verdict

| | Result | Counts behind it |
|---|---:|---|
| **Tags that are right** (precision) | **76.0%** | 152 correct of 200 tags |
| **Required skills found** (recall) | **85.9%** | 152 found of 177 required |
| **Required skills missed** | **14.1%** | 25 missed of 177 |
| F1 | 80.6% | TP 152 · FP 48 · FN 25 |
| Average per job (precision / recall / F1) | 77.8% / 85.1% / 79.6% | defined for all 50 jobs |
| Nice-to-have skills tagged as if required | 40.0% | 20 of 50 |
| Jobs tagged perfectly | **10 of 50** | |

All figures come from [`outputs/evaluation_metrics.json`](outputs/evaluation_metrics.json), which `python main.py` regenerates.

---

## How it fails: three patterns

### 1. Required skills dropped, at random: 25 misses in 20 jobs
> **JD010**, HR Intern: *"You will use Recruiting, Interviewing and HR Operations every day."*
> The model tagged **Recruiting**, and nothing else.

The 25 misses cover **21 different skills**, at most 2 each, and every position in the skill list. This isn't a blind spot for one skill. The model extracts inconsistently. The worst role is Customer Support Intern, which missed 5 of its 15 required skills.
**Impact:** qualified students never see the role.

### 2. Tags with no basis in the text: 28 wrong tags in 25 jobs
> **JD025**, *Marketing* Intern → tagged **Kubernetes** and **Leadership**.
> **JD018**, ML Intern → tagged **Blockchain**. **JD004**, Content Writer → tagged **SAP**.

There are two kinds. Soft skills that aren't on the approved list (Leadership ×7, Teamwork, Problem Solving…) make up 16 of these. Approved skills that appear nowhere in the description make up the other 12.
**Impact:** students get matched on skills the job never asked for.

### 3. "Nice to have" read as "must have": 20 wrong tags in 20 jobs
> **JD004**: *"Bonus if you have used SEO."* → tagged **SEO** as a requirement.

The model tags 40% of all nice-to-have skills, ignoring "Bonus if", "Nice to have" and "is a plus, not a must".
**Impact:** students without an optional skill get filtered out.

**Patterns 2 and 3 account for all 48 wrong tags.**

---

## Synonyms are a hidden problem

The model writes `Excel`, `Node`, `JS`, `Postgres` and `Financial Modeling` where the approved list says `Microsoft Excel`, `Node.js`, `JavaScript`, `PostgreSQL` and `Financial Modelling`. That happens 18 times. This audit maps those variants, so they count as correct. A matcher that compares exact strings wouldn't:

| Scoring rule | Precision | Recall |
|---|---:|---:|
| Primary (synonyms mapped, nice-to-have = wrong) | 76.0% | 85.9% |
| Exact string match only | **67.0%** | **75.7%** |
| Nice-to-have tags ignored instead of counted wrong | 84.4% | 85.9% |
| The 2 ambiguous skills (JD029, JD038) counted as required | 77.0% | 86.0% |

Every judgement call in this audit is shown both ways, so you can see how much each one changes the result.

---

## The fix to make first

**Make the tagger return structured, evidence-backed output.** For each skill it returns:

1. an ID from the approved list (a closed enum, so `Kubernetes`-style guesses and `Excel`-style variants can't occur),
2. a level, `required` or `nice_to_have`, and
3. the sentence from the job description that supports it.

A validator then drops tags whose supporting sentence isn't in the text. It also sends back approved skills that appear in the text but weren't returned. Only `required` tags reach the matcher.

Patterns 2 and 3 cover all 48 wrong tags, so this one change targets every wrong tag found here.

| Targets | How |
|---|---|
| Pattern 2 | no supporting sentence or no approved ID means no tag |
| Pattern 3 | the requirement level is explicit |
| Pattern 1 | the completeness check catches skipped skills |
| Synonym drift | approved IDs only |

**How to test it:** score the old and new taggers on a new held-out set of about 150 job descriptions with varied wording. Each should be labelled by two people, with agreement reported as Cohen's κ. Use this exact protocol and report bootstrap 95% confidence intervals. Success means precision up 10+ points, recall not lower, and zero unapproved tags.
*This fix is proposed only. It has not been built or tested.*

---

## How the audit works

```mermaid
flowchart LR
    A[job descriptions<br/>+ model tags] --> B[validate]
    T[approved<br/>skill list] --> B
    B --> C["ground truth<br/>(text only, never sees tags)"]
    B --> D[normalize tags<br/>synonyms · dedupe]
    C --> E{classify}
    D --> E
    E --> F[CORRECT / WRONG / MISSING]
    F --> G[metrics +<br/>sensitivity runs]
    F --> H[failure patterns]
    G --> R[one-page PDF]
    H --> R
```

**Ground truth comes from the text, never from the model.** Every description states its skills in one *required* sentence (`Required:` · `We need someone who knows` · `You must be comfortable with` · `You will use … every day`) and one *nice-to-have* sentence (`Nice to have:` · `Bonus if you have used` · `… is a plus, not a must`). Only approved skills from those sentences are labelled. Nothing is added because a job title usually goes with it. `annotate_description()` doesn't even take the model's tags as an input, and a test enforces that.

| Label | Meaning |
|---|---|
| **CORRECT** | the tag (after synonym mapping) is a required skill |
| **WRONG** | the tag isn't a required skill: it's nice-to-have, not on the approved list, or not in the text |
| **MISSING** | a required skill the model didn't tag |

**Rules for edge cases**
- **Synonyms:** mapped with a documented table, [`outputs/synonym_mapping.csv`](outputs/synonym_mapping.csv). Two judgement calls are flagged: `API → REST APIs` and `Social Media → Social Media Marketing`.
- **Duplicates:** removed *after* mapping, so `Excel` + `Microsoft Excel` counts once.
- **Not on the approved list** (`Leadership`, `Teamwork`, `Communication`…): never forced onto a listed skill, and counted WRONG.
- **Nice-to-have:** never part of the required answer. Tagging one counts as WRONG, because the matcher treats every tag as a requirement.
- **Ambiguous:** JD029 (Customer Support Intern) and JD038 (Machine Learning Intern) list the role's *own* skill only as nice-to-have. They're labelled as written, flagged for human review, and scored both ways.

**Metrics:** precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN). Micro scores pool the counts across jobs; macro scores average per job. **A zero denominator gives `null`, never a silent 0.**

---

## How these numbers were checked

| Check | Result |
|---|---|
| Fresh virtual environment → `pip install -r requirements.txt` → `python main.py` | every output **byte-for-byte identical** |
| Labels re-derived by a second, separately written method (a test) | agrees on **50 / 50** jobs |
| TP / FP / FN recounted from the CSV vs the JSON | identical |
| Built-in self-check | the run fails if correct + missing ≠ required for any job |
| Report length | the PDF build fails if the report runs past one page |
| Unit tests | 21 tests: formulas, zero denominators, synonyms, duplicates, label independence, input validation |

---

## Run it

```bash
pip install -r requirements.txt
python main.py        # rebuilds outputs/ and reports/
python -m pytest      # 21 tests
```

## Repository map

```
data/                       inputs, unchanged copies (SHA-256 verified)
  job-descriptions-tagged.csv   jd_id, title, company, description, model_tags ("a; b; c")
  skill-list.csv                54 approved skills
src/
  data_loader.py            schema + ID + duplicate validation
  annotation.py             text-only ground truth, ambiguity flags
  normalizer.py             synonym table, strict / lenient modes, dedupe
  evaluator.py              CORRECT/WRONG/MISSING, micro + macro metrics
  failure_analysis.py       error log, the 3 patterns, miss statistics
  report.py                 one-page PDF
outputs/
  annotated_results.csv     per job: predicted, normalized, required, optional,
                            correct, wrong, missing (JSON arrays) + notes, review flags
  evaluation_metrics.json   all metrics, raw counts, sensitivity runs
  failure_analysis.csv      one row per error, with the quoted evidence sentence
  synonym_mapping.csv       every mapping and every unmappable tag
reports/final_report.pdf    the one-page write-up
tests/test_evaluator.py
main.py                     runs the whole pipeline
```

## Limits

- All 50 descriptions follow one template, so reading skills from the text is near-exact *here*. Free-form job ads would need human labels.
- 50 jobs is a small sample, so the per-role and per-wording miss rates are indicative only.
- The proposed fix is a design, not a result.

## AI assistance

Built with Claude (Anthropic): the code, extraction rules, synonym table, pattern grouping and drafts of this README and the report. The labels were checked against the text automatically, by two separate methods. The author reviewed the method and results but did not hand-verify individual labels, so every row is marked `human_verified = False`.
