"""Load and validate the job-description dataset and the skill taxonomy."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

JD_COLUMNS = ["jd_id", "title", "company", "description", "model_tags"]
TAXONOMY_COLUMN = "skill"
TAG_SEPARATOR = ";"
JD_ID_PATTERN = re.compile(r"JD\d{3}")


class DataValidationError(ValueError):
    """Raised when an input file does not match the expected schema."""


def load_taxonomy(path: str | Path) -> list[str]:
    """Return the approved skills in file order. Rejects blanks-only files and duplicates."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(df.columns) != [TAXONOMY_COLUMN]:
        raise DataValidationError(f"Taxonomy must have exactly one column '{TAXONOMY_COLUMN}', got {list(df.columns)}")
    skills = [s.strip() for s in df[TAXONOMY_COLUMN] if s.strip()]
    if not skills:
        raise DataValidationError("Taxonomy is empty")
    folded = [s.casefold() for s in skills]
    dups = sorted({s for s in skills if folded.count(s.casefold()) > 1})
    if dups:
        raise DataValidationError(f"Duplicate taxonomy skills (case-insensitive): {dups}")
    return skills


def parse_tags(raw: str) -> list[str]:
    """Split a raw 'a; b; c' tag cell into stripped, non-empty tags (order kept, duplicates kept)."""
    return [t.strip() for t in raw.split(TAG_SEPARATOR) if t.strip()]


def load_job_descriptions(path: str | Path) -> pd.DataFrame:
    """Load the tagged job descriptions and add a parsed `predicted_tags` list column."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in JD_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing columns: {missing}")
    for col in JD_COLUMNS:
        blank = df.loc[df[col].str.strip() == "", "jd_id"].tolist()
        if blank:
            raise DataValidationError(f"Blank '{col}' for rows: {blank}")
    bad_ids = [i for i in df["jd_id"] if not JD_ID_PATTERN.fullmatch(i)]
    if bad_ids:
        raise DataValidationError(f"Malformed jd_id values: {bad_ids}")
    dup_ids = df.loc[df["jd_id"].duplicated(), "jd_id"].tolist()
    if dup_ids:
        raise DataValidationError(f"Duplicate jd_id values: {dup_ids}")
    df = df.copy()
    df["predicted_tags"] = df["model_tags"].map(parse_tags)
    return df
