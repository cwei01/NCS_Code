#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute field-level first-expression retention statistics."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.getenv("FINDING2_OUTPUT_DIR", ROOT / "analysis_outputs"))
TABLES_DIR = OUTPUT_DIR / "tables"

MODEL_ORDER = ["GPT-5.2", "GPT-5.4", "GPT-5.5"]
FIELD_ORDER = ["nlp_llm", "vision", "science", "multimodal", "theory_ml", "embodied_ai"]
FIELD_LABELS = {
    "nlp_llm": "NLP & LM",
    "vision": "Vision",
    "science": "AI for Sci",
    "multimodal": "Multimodal",
    "theory_ml": "Found. ML",
    "embodied_ai": "Robotics",
}


def zscore(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    sd = values.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return values - values.mean()
    return (values - values.mean()) / sd


def load_scores() -> pd.DataFrame:
    path = TABLES_DIR / "article_level_scores_long.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run prepare_article_level_scores.py first: {path}")
    return pd.read_csv(path)


def field_model_matrix(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for field in FIELD_ORDER:
        field_data = scores[scores["field"] == field]
        for model in MODEL_ORDER:
            model_data = field_data[field_data["model"] == model].dropna(
                subset=["I_score", "F_score"]
            )
            rho, pvalue = spearmanr(model_data["I_score"], model_data["F_score"])
            rows.append(
                {
                    "field": field,
                    "field_label": FIELD_LABELS[field],
                    "model": model,
                    "rho": float(rho),
                    "p": float(pvalue),
                    "n": int(len(model_data)),
                }
            )
    return pd.DataFrame(rows)


def field_summary(scores: pd.DataFrame, matrix: pd.DataFrame) -> pd.DataFrame:
    work = scores.copy()
    work["absolute_standardized_update"] = np.nan
    for model in MODEL_ORDER:
        idx = work["model"] == model
        work.loc[idx, "absolute_standardized_update"] = (
            zscore(work.loc[idx, "F_score"]) - zscore(work.loc[idx, "I_score"])
        ).abs()

    rows = []
    for field in FIELD_ORDER:
        field_matrix = matrix[matrix["field"] == field]
        field_scores = work[work["field"] == field]
        rows.append(
            {
                "field": field,
                "field_label": FIELD_LABELS[field],
                "mean_rho": float(field_matrix["rho"].mean()),
                "n": int(field_matrix["n"].max()),
                "correction_burden": float(field_scores["absolute_standardized_update"].mean()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    scores = load_scores()
    matrix = field_model_matrix(scores)
    summary = field_summary(scores, matrix)
    matrix.to_csv(TABLES_DIR / "field_model_early_legibility.csv", index=False)
    summary.to_csv(TABLES_DIR / "field_early_legibility_summary.csv", index=False)
    print(matrix.to_string(index=False))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
