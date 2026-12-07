"""Build ground-truth labels from the job description text ONLY.

Independence guarantee: nothing in this module receives or reads the model's predicted tags.

Every description in this dataset states its skills in cue sentences, e.g.
  required: "Required: A, B and C." / "We need someone who knows ..." /
            "You must be comfortable with ..." / "You will use ... every day."
  optional: "Nice to have: X." / "Bonus if you have used X." / "X is a plus, not a must."
Skills are taken only from those sentences and only if they are exact taxonomy skills.
No skill is added because it is typical for the job title. Anything the rules cannot place
cleanly is flagged for manual review instead of guessed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

REQUIRED_CUES: list[tuple[str, re.Pattern[str]]] = [
    ("Required:", re.compile(r"^Required:\s+(?P<skills>.+)\.$")),
    ("We need someone who knows", re.compile(r"^We need someone who knows\s+(?P<skills>.+)\.$")),
    ("You must be comfortable with", re.compile(r"^You must be comfortable with\s+(?P<skills>.+)\.$")),
    ("You will use ... every day", re.compile(r"^You will use\s+(?P<skills>.+)\s+every day\.$")),
]
OPTIONAL_CUES: list[tuple[str, re.Pattern[str]]] = [
    ("Nice to have:", re.compile(r"^Nice to have:\s+(?P<skills>.+)\.$")),
    ("Bonus if you have used", re.compile(r"^Bonus if you have used\s+(?P<skills>.+)\.$")),
    ("is a plus, not a must", re.compile(r"^(?P<skills>.+?)\s+is a plus, not a must\.$")),
]
# Split at a full stop followed by whitespace and a capital letter, so "Node.js" stays intact.
SENTENCE_SPLIT = re.compile(r"(?<=\.)\s+(?=[A-Z])")
LIST_SPLIT = re.compile(r",\s*|\s+and\s+")

ANNOTATION_SOURCE = "rule-based extraction (rules written with AI assistance); AI-reviewed; human verification pending"


@dataclass
class Annotation:
    jd_id: str
    required_cue: str = ""  # wording that introduced the required skills
    required: list[str] = field(default_factory=list)
    optional: list[str] = field(default_factory=list)
    ambiguous_optional: list[str] = field(default_factory=list)  # optional per text, but plausibly required
    notes: list[str] = field(default_factory=list)
    needs_review: bool = False


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_SPLIT.split(text.strip()) if s.strip()]


def split_skill_list(text: str) -> list[str]:
    return [p.strip() for p in LIST_SPLIT.split(text) if p.strip()]


def _mentions(sentence: str, taxonomy: list[str]) -> list[str]:
    """Taxonomy skills mentioned in a sentence; longest match first so 'User Research' hides 'Research'."""
    found, masked = [], sentence
    for skill in sorted(taxonomy, key=len, reverse=True):
        pat = re.compile(r"(?<![\w+#])" + re.escape(skill) + r"(?![\w+#]|\.\w)", re.IGNORECASE)
        if pat.search(masked):
            found.append(skill)
            masked = pat.sub(" ", masked)
    return found


def annotate_description(jd_id: str, title: str, description: str, taxonomy: list[str]) -> Annotation:
    ann = Annotation(jd_id)
    by_fold = {s.casefold(): s for s in taxonomy}

    def resolve(items: list[str], cue: str) -> list[str]:
        out = []
        for item in items:
            skill = by_fold.get(item.casefold())
            if skill is None:
                ann.notes.append(f"Phrase '{item}' under cue '{cue}' is not a taxonomy skill; not labelled.")
                ann.needs_review = True
            elif skill not in out:
                out.append(skill)
        return out

    for sentence in split_sentences(description):
        matched = False
        for kind, cues in (("required", REQUIRED_CUES), ("optional", OPTIONAL_CUES)):
            for cue, pattern in cues:
                m = pattern.match(sentence)
                if m:
                    matched = True
                    target = ann.required if kind == "required" else ann.optional
                    if kind == "required":
                        ann.required_cue = cue
                    for s in resolve(split_skill_list(m.group("skills")), cue):
                        if s not in target:
                            target.append(s)
                    break
            if matched:
                break
        if not matched:
            # The job title (e.g. "Machine Learning Intern") is not a skill statement; ignore it here.
            stray = _mentions(re.sub(re.escape(title), " ", sentence, flags=re.IGNORECASE), taxonomy)
            if stray:
                ann.notes.append(f"Taxonomy skill(s) {stray} mentioned outside a requirement cue: '{sentence}'.")
                ann.needs_review = True

    both = [s for s in ann.required if s in ann.optional]
    if both:
        ann.notes.append(f"{both} stated as both required and optional; kept as required.")
        ann.optional = [s for s in ann.optional if s not in both]
        ann.needs_review = True
    if not ann.required:
        ann.notes.append("No required-skill cue found.")
        ann.needs_review = True

    title_fold = title.casefold()
    for s in ann.optional:
        if s.casefold() in title_fold:
            ann.ambiguous_optional.append(s)
            ann.notes.append(
                f"AMBIGUOUS: '{s}' is listed only as nice-to-have, yet it names the role ('{title}'). "
                f"Labelled optional (text wins over title); recommend human check.")
            ann.needs_review = True
    return ann
