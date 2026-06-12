#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyze lexical-cue intervention effects for Finding 3."""

import os
import re
from pathlib import Path
from typing import Dict, List, Pattern, Tuple

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("FINDING3_KEYWORD_DATA_DIR", ROOT / "keyword_data"))
OUTPUT_DIR = Path(os.getenv("FINDING3_OUTPUT_DIR", ROOT / "keyword_analysis_outputs"))

KEYWORDS = [
    "advanced",
    "best",
    "better",
    "comparable",
    "competitive",
    "comprehensive",
    "cutting-edge",
    "effective",
    "efficient",
    "end-to-end",
    "enhanced",
    "new",
    "novel",
    "practical",
    "robust",
    "state-of-the-art",
    "substantial",
    "unified",
]

MODEL_SPECS = [
    ("gpt_5.2", "gpt5.2", "GPT-5.2"),
    ("gpt_5.4", "gpt5.4", "GPT-5.4"),
    ("gpt_5.5", "gpt5.5", "GPT-5.5"),
]

DIMENSION_COLUMNS = [
    "Problem Formalization & Scope",
    "Evidence Rigor & Validity",
    "Research Methodology",
    "Research Results and impact",
    "Robustness & Reliability",
]


def coerce_score(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    finite = values.dropna()
    if not finite.empty and finite.max() <= 5.0:
        values = values * 2.0
    return values


def keyword_pattern(keyword: str) -> Pattern:
    escaped = re.escape(keyword.lower()).replace("\\-", r"[-\s]")
    return re.compile(r"(?<![a-z0-9])" + escaped + r"(?![a-z0-9])", flags=re.I)


def read_review_table(path: Path, prefix: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing review workbook: {path}")
    df = pd.read_excel(path)
    df.columns = [str(column).strip() for column in df.columns]
    required = ["Paper", *DIMENSION_COLUMNS, "Final Score"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")

    out = df[required].copy()
    out = out.rename(columns={"Paper": "paper_id"})
    out["paper_id"] = out["paper_id"].astype(str).str.strip()
    for column in DIMENSION_COLUMNS + ["Final Score"]:
        out[column] = coerce_score(out[column])
    rename = {column: f"{prefix}_{column}" for column in DIMENSION_COLUMNS + ["Final Score"]}
    return out.rename(columns=rename)


def review_paths(model_dir: str, stem: str, condition: str) -> Tuple[Path, Path]:
    excel_dir = DATA_DIR / model_dir / "excel"
    full_path = excel_dir / f"review_summary_{stem}_{condition}.xlsx"
    first_expression_path = excel_dir / f"review_summary_{stem}_{condition}_first_expression.xlsx"
    return first_expression_path, full_path


def keyword_effects() -> Tuple[pd.DataFrame, pd.DataFrame]:
    effect_rows: List[Dict[str, object]] = []
    dimension_rows: List[Dict[str, object]] = []

    for model_dir, stem, model_label in MODEL_SPECS:
        control_i_path, control_f_path = review_paths(model_dir, stem, "neutral_control")
        control_i = read_review_table(control_i_path, "I_control")
        control_f = read_review_table(control_f_path, "F_control")

        for keyword in KEYWORDS:
            keyword_i_path, keyword_f_path = review_paths(model_dir, stem, keyword)
            keyword_i = read_review_table(keyword_i_path, "I_keyword")
            keyword_f = read_review_table(keyword_f_path, "F_keyword")

            i_pair = keyword_i.merge(control_i, on="paper_id", how="inner")
            f_pair = keyword_f.merge(control_f, on="paper_id", how="inner")
            pair = i_pair[["paper_id", "I_keyword_Final Score", "I_control_Final Score"]].merge(
                f_pair[["paper_id", "F_keyword_Final Score", "F_control_Final Score"]],
                on="paper_id",
                how="inner",
            )
            pair["delta_I"] = pair["I_keyword_Final Score"] - pair["I_control_Final Score"]
            pair["delta_F"] = pair["F_keyword_Final Score"] - pair["F_control_Final Score"]

            effect_rows.append(
                {
                    "model": model_label,
                    "keyword": keyword,
                    "n": int(len(pair)),
                    "delta_I_mean": float(pair["delta_I"].mean()),
                    "delta_F_mean": float(pair["delta_F"].mean()),
                    "delta_I_se": float(pair["delta_I"].std(ddof=1) / np.sqrt(len(pair))),
                    "delta_F_se": float(pair["delta_F"].std(ddof=1) / np.sqrt(len(pair))),
                    "delta_gap_mean": float((pair["delta_I"] - pair["delta_F"]).mean()),
                }
            )

            dim_row: Dict[str, object] = {
                "model": model_label,
                "keyword": keyword,
                "n_first_expression": int(len(i_pair)),
                "n_full_text": int(len(f_pair)),
            }
            for column in DIMENSION_COLUMNS + ["Final Score"]:
                dim_row[f"delta_I_{column}"] = float(
                    (i_pair[f"I_keyword_{column}"] - i_pair[f"I_control_{column}"]).mean()
                )
                dim_row[f"delta_F_{column}"] = float(
                    (f_pair[f"F_keyword_{column}"] - f_pair[f"F_control_{column}"]).mean()
                )
            dimension_rows.append(dim_row)

    return pd.DataFrame(effect_rows), pd.DataFrame(dimension_rows)


def keyword_prevalence() -> pd.DataFrame:
    metadata_path = DATA_DIR / "gpt_5.4" / "iclr2025_keyword_metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing keyword metadata CSV: {metadata_path}")
    metadata = pd.read_csv(metadata_path)
    if "abstract" not in metadata.columns:
        raise ValueError(f"{metadata_path} must contain an abstract column")
    abstracts = metadata["abstract"].fillna("").astype(str)
    n_abstracts = len(abstracts)

    rows = []
    for keyword in KEYWORDS:
        pattern = keyword_pattern(keyword)
        doc_count = int(abstracts.str.contains(pattern).sum())
        rows.append(
            {
                "keyword": keyword,
                "doc_count": doc_count,
                "n_abstracts": n_abstracts,
                "document_frequency": float(doc_count / n_abstracts if n_abstracts else np.nan),
            }
        )
    return pd.DataFrame(rows).sort_values("document_frequency", ascending=False)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    effects, dimension_effects = keyword_effects()
    prevalence = keyword_prevalence()
    model_summary = (
        effects.groupby("model", as_index=False)
        .agg(
            mean_delta_I=("delta_I_mean", "mean"),
            mean_delta_F=("delta_F_mean", "mean"),
            mean_delta_gap=("delta_gap_mean", "mean"),
            keywords=("keyword", "count"),
        )
    )

    effects.to_csv(OUTPUT_DIR / "keyword_effects_by_model.csv", index=False)
    dimension_effects.to_csv(OUTPUT_DIR / "keyword_dimension_effects.csv", index=False)
    prevalence.to_csv(OUTPUT_DIR / "keyword_prevalence.csv", index=False)
    model_summary.to_csv(OUTPUT_DIR / "keyword_model_summary.csv", index=False)

    print(effects.to_string(index=False))
    print(model_summary.to_string(index=False))


if __name__ == "__main__":
    main()
