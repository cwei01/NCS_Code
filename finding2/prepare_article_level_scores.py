#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the article-level score table used by Finding 2 analyses."""

import os
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT_SCORE_DIR = ROOT.parent / "finding1" / "review_score_data"
DEFAULT_FIELD_LABELS_CSV = ROOT / "iclr2025_field_labels.csv"
DEFAULT_DECISION_LABELS_XLSX = ROOT / "iclr2025_decision_labels.xlsx"
DEFAULT_OUTPUT_DIR = ROOT / "analysis_outputs"

SCORE_DIR = Path(os.getenv("FINDING2_SCORE_DIR", DEFAULT_SCORE_DIR))
FIELD_LABELS_CSV = Path(os.getenv("FINDING2_FIELD_LABELS_CSV", DEFAULT_FIELD_LABELS_CSV))
DECISION_LABELS_XLSX = Path(os.getenv("FINDING2_DECISION_LABELS_XLSX", DEFAULT_DECISION_LABELS_XLSX))
OUTPUT_DIR = Path(os.getenv("FINDING2_OUTPUT_DIR", DEFAULT_OUTPUT_DIR))

MODEL_SPECS = [
    ("gpt5.2", "GPT-5.2"),
    ("gpt5.4", "GPT-5.4"),
    ("gpt5.5", "GPT-5.5"),
]

DIMENSION_COLUMNS: Dict[str, str] = {
    "problem_formalization": "Problem Formalization & Scope",
    "evidence_rigor": "Evidence Rigor & Validity",
    "methodology": "Research Methodology",
    "impact": "Research Results and impact",
    "robustness": "Robustness & Reliability",
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_csv_with_fallback(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "gbk", "latin1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, encoding="latin1")


def parse_decision_label(value: object) -> Optional[str]:
    if pd.isna(value):
        return None
    text = str(value).strip().lower()
    if "withdraw" in text:
        return "Withdrawn"
    if "reject" in text:
        return "Reject"
    if "oral" in text:
        return "Oral"
    if "spotlight" in text:
        return "Spotlight"
    if "poster" in text or "accept" in text:
        return "Poster"
    return None


def zscore(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    sd = values.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return values - values.mean()
    return (values - values.mean()) / sd


def coerce_score(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    finite = values.dropna()
    if not finite.empty and finite.max() <= 5.0:
        values = values * 2.0
    return values


def score_path(model_stem: str, view: str) -> Path:
    suffix = "_first_expression" if view == "I" else ""
    return SCORE_DIR / f"review_summary_{model_stem}{suffix}.xlsx"


def load_score_sheet(model_stem: str, view: str) -> pd.DataFrame:
    path = score_path(model_stem, view)
    if not path.exists():
        raise FileNotFoundError(f"Missing score workbook: {path}")

    raw = pd.read_excel(path)
    raw.columns = [str(column).strip() for column in raw.columns]
    required = ["Paper", "Final Score", *DIMENSION_COLUMNS.values()]
    missing = [column for column in required if column not in raw.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")

    out = raw[required].copy()
    out = out.rename(columns={"Paper": "paper_id", "Final Score": "score"})
    out["paper_id"] = out["paper_id"].astype(str).str.strip()
    out["score"] = coerce_score(out["score"])
    for short_name, column in DIMENSION_COLUMNS.items():
        out[short_name] = coerce_score(out[column])
    return out[["paper_id", "score", *DIMENSION_COLUMNS.keys()]]


def load_metadata() -> pd.DataFrame:
    if not FIELD_LABELS_CSV.exists():
        raise FileNotFoundError(f"Missing field-label CSV: {FIELD_LABELS_CSV}")
    if not DECISION_LABELS_XLSX.exists():
        raise FileNotFoundError(f"Missing decision-label workbook: {DECISION_LABELS_XLSX}")

    fields = read_csv_with_fallback(FIELD_LABELS_CSV)
    fields.columns = [str(column).strip() for column in fields.columns]
    field_required = {"id", "label"}
    missing = field_required - set(fields.columns)
    if missing:
        raise ValueError(f"{FIELD_LABELS_CSV} missing columns: {sorted(missing)}")

    decisions = pd.read_excel(DECISION_LABELS_XLSX)
    decisions.columns = [str(column).strip() for column in decisions.columns]
    decision_required = {"paper_id", "label"}
    missing = decision_required - set(decisions.columns)
    if missing:
        raise ValueError(f"{DECISION_LABELS_XLSX} missing columns: {sorted(missing)}")

    fields = fields.rename(columns={"id": "paper_id", "label": "field"})
    fields["paper_id"] = fields["paper_id"].astype(str).str.strip()
    fields["field"] = fields["field"].astype(str).str.strip()

    decisions = decisions.rename(columns={"label": "decision_raw"})
    decisions["paper_id"] = decisions["paper_id"].astype(str).str.strip()
    decisions = decisions[["paper_id", "decision_raw"]].drop_duplicates("paper_id")

    meta = fields.merge(decisions, on="paper_id", how="left")
    meta["decision"] = meta["decision_raw"].apply(parse_decision_label)
    if "abstract" in meta.columns:
        meta["abstract_len"] = meta["abstract"].astype(str).str.split().str.len()
    else:
        meta["abstract_len"] = np.nan
    meta["abstract_len_z"] = zscore(meta["abstract_len"])
    return meta[["paper_id", "field", "decision_raw", "decision", "abstract_len", "abstract_len_z"]]


def build_model_table(metadata: pd.DataFrame, model_stem: str, model_label: str) -> pd.DataFrame:
    full = load_score_sheet(model_stem, "F").add_prefix("F_")
    first = load_score_sheet(model_stem, "I").add_prefix("I_")
    full = full.rename(columns={"F_paper_id": "paper_id"})
    first = first.rename(columns={"I_paper_id": "paper_id"})

    data = metadata.merge(full, on="paper_id", how="left").merge(first, on="paper_id", how="left")
    data.insert(1, "model", model_label)
    data["F_z"] = zscore(data["F_score"])
    data["I_z"] = zscore(data["I_score"])
    data["update"] = data["F_score"] - data["I_score"]
    data["update_z"] = zscore(data["update"])
    return data


def build_wide_table(long_table: pd.DataFrame) -> pd.DataFrame:
    base_cols = ["paper_id", "field", "decision_raw", "decision", "abstract_len", "abstract_len_z"]
    wide = long_table[base_cols].drop_duplicates("paper_id").copy()
    value_cols = [
        "F_score",
        "I_score",
        "F_z",
        "I_z",
        "update",
        "update_z",
        *[f"F_{column}" for column in DIMENSION_COLUMNS],
        *[f"I_{column}" for column in DIMENSION_COLUMNS],
    ]
    for model_label in [label for _, label in MODEL_SPECS]:
        model_data = long_table[long_table["model"] == model_label][["paper_id", *value_cols]].copy()
        model_data = model_data.rename(
            columns={column: f"{model_label}_{column}" for column in value_cols}
        )
        wide = wide.merge(model_data, on="paper_id", how="left")
    return wide


def save_model_compat_tables(long_table: pd.DataFrame, output_dir: Path) -> None:
    decision_map = {"Reject": 0, "Poster": 1, "Spotlight": 2, "Oral": 3}
    for model_stem, model_label in MODEL_SPECS:
        model_data = long_table[long_table["model"] == model_label].copy()
        compat = pd.DataFrame(
            {
                "id": model_data["paper_id"],
                "Field": model_data["field"],
                "decision_raw": model_data["decision_raw"],
                "decision_level": model_data["decision"],
                "decision_ord": model_data["decision"].map(decision_map),
                "abstract_len": model_data["abstract_len"],
                "F_raw": model_data["F_score"],
                "I_raw": model_data["I_score"],
                "U_raw": model_data["update"],
                "F_z": model_data["F_z"],
                "I_z": model_data["I_z"],
                "U_z": model_data["update_z"],
                "abstract_len_z": model_data["abstract_len_z"],
            }
        )
        compat.to_csv(output_dir / f"merged_dataset_{model_stem}.csv", index=False)


def main() -> None:
    tables_dir = OUTPUT_DIR / "tables"
    ensure_dir(tables_dir)

    metadata = load_metadata()
    long_parts = [
        build_model_table(metadata, model_stem, model_label)
        for model_stem, model_label in MODEL_SPECS
    ]
    long_table = pd.concat(long_parts, ignore_index=True)
    wide_table = build_wide_table(long_table)

    long_table.to_csv(tables_dir / "article_level_scores_long.csv", index=False)
    wide_table.to_csv(tables_dir / "article_level_scores_wide.csv", index=False)
    save_model_compat_tables(long_table, tables_dir)

    print(f"Saved: {tables_dir / 'article_level_scores_long.csv'}")
    print(f"Saved: {tables_dir / 'article_level_scores_wide.csv'}")


if __name__ == "__main__":
    main()
