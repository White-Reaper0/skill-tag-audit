"""Map raw predicted tags onto the approved taxonomy.

Two modes:
  * "lenient" (primary): case-insensitive exact match, then the documented synonym table.
  * "strict" (sensitivity check): exact string match only; anything else is out-of-taxonomy.

Tags that match nothing are kept as *unmapped*; they are never coerced into a taxonomy skill.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

Mode = Literal["lenient", "strict"]

# Policy table: raw variant -> canonical taxonomy skill. Only variants observed in the data are
# listed; nothing speculative. "judgement" rows are defensible but not certain and are flagged.
SYNONYMS: list[dict[str, str]] = [
    {"raw_tag": "Excel", "canonical_skill": "Microsoft Excel", "mapping_type": "short form", "confidence": "high",
     "rationale": "Common short name for the same product."},
    {"raw_tag": "Node", "canonical_skill": "Node.js", "mapping_type": "short form", "confidence": "high",
     "rationale": "Same runtime; '.js' suffix dropped."},
    {"raw_tag": "JS", "canonical_skill": "JavaScript", "mapping_type": "abbreviation", "confidence": "high",
     "rationale": "Standard abbreviation."},
    {"raw_tag": "Postgres", "canonical_skill": "PostgreSQL", "mapping_type": "short form", "confidence": "high",
     "rationale": "Official alternative name of the same database."},
    {"raw_tag": "ML", "canonical_skill": "Machine Learning", "mapping_type": "abbreviation", "confidence": "high",
     "rationale": "Standard abbreviation."},
    {"raw_tag": "Financial Modeling", "canonical_skill": "Financial Modelling", "mapping_type": "spelling variant",
     "confidence": "high", "rationale": "US vs UK spelling of the same skill."},
    {"raw_tag": "API", "canonical_skill": "REST APIs", "mapping_type": "broader term", "confidence": "judgement",
     "rationale": "Generic 'API' is broader than REST; REST APIs is the only API skill in the taxonomy. Flagged."},
    {"raw_tag": "Social Media", "canonical_skill": "Social Media Marketing", "mapping_type": "truncation",
     "confidence": "judgement",
     "rationale": "Truncated name; Social Media Marketing is the only social-media skill in the taxonomy. Flagged."},
]


@dataclass(frozen=True)
class NormalizedTag:
    raw: str
    canonical: str | None  # None => not mappable to the taxonomy
    method: str  # exact | case | synonym | unmapped


def build_lookup(taxonomy: list[str], mode: Mode = "lenient") -> dict[str, tuple[str, str]]:
    """Return {key: (canonical, method)}. Keys are casefolded in lenient mode, verbatim in strict."""
    if mode == "strict":
        return {s: (s, "exact") for s in taxonomy}
    tax_set = set(taxonomy)
    lookup: dict[str, tuple[str, str]] = {s.casefold(): (s, "case") for s in taxonomy}
    for row in SYNONYMS:
        if row["canonical_skill"] not in tax_set:
            raise ValueError(f"Synonym target not in taxonomy: {row['canonical_skill']}")
        key = row["raw_tag"].casefold()
        if key in lookup:
            raise ValueError(f"Synonym '{row['raw_tag']}' collides with a taxonomy skill")
        lookup[key] = (row["canonical_skill"], "synonym")
    return lookup


def normalize_tag(tag: str, lookup: dict[str, tuple[str, str]], mode: Mode = "lenient") -> NormalizedTag:
    tag = " ".join(tag.split())
    key = tag if mode == "strict" else tag.casefold()
    if key not in lookup:
        return NormalizedTag(tag, None, "unmapped")
    canonical, method = lookup[key]
    if method == "case" and canonical == tag:
        method = "exact"
    return NormalizedTag(tag, canonical, method)


def normalize_tags(tags: list[str], taxonomy: list[str], mode: Mode = "lenient"
                   ) -> tuple[list[str], list[str], list[NormalizedTag]]:
    """Normalize then de-duplicate (first occurrence wins).

    Returns (canonical skills, unmapped raw tags, per-tag records).
    """
    lookup = build_lookup(taxonomy, mode)
    records = [normalize_tag(t, lookup, mode) for t in tags]
    canonical: list[str] = []
    unmapped: list[str] = []
    for r in records:
        if r.canonical is not None:
            if r.canonical not in canonical:
                canonical.append(r.canonical)
        elif r.raw.casefold() not in {u.casefold() for u in unmapped}:
            unmapped.append(r.raw)
    return canonical, unmapped, records


def synonym_table(observed_unmapped: dict[str, list[str]]) -> pd.DataFrame:
    """Documented mapping table: synonym rows plus every observed unmappable tag (with jd_ids)."""
    rows = [dict(r) for r in SYNONYMS]
    for tag, ids in sorted(observed_unmapped.items()):
        rows.append({"raw_tag": tag, "canonical_skill": "", "mapping_type": "no taxonomy equivalent",
                     "confidence": "n/a",
                     "rationale": f"Not in the approved taxonomy and not a variant of any taxonomy skill; "
                                  f"counted as WRONG. Seen in: {', '.join(ids)}"})
    return pd.DataFrame(rows, columns=["raw_tag", "canonical_skill", "mapping_type", "confidence", "rationale"])
