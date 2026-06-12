#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Estimate threshold-specific first-expression effects."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.getenv("FINDING2_OUTPUT_DIR", ROOT / "analysis_outputs"))
TABLES_DIR = OUTPUT_DIR / "tables"

MODEL_ORDER = ["GPT-5.2", "GPT-5.4", "GPT-5.5"]
THRESHOLDS = [(1, "Poster+"), (2, "Spotlight+"), (3, "Oral")]
DECISION_ORDER = {"Reject": 0, "Poster": 1, "Spotlight": 2, "Oral": 3}


def load_scores() -> pd.DataFrame:
    path = TABLES_DIR / "article_level_scores_long.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run prepare_article_level_scores.py first: {path}")
    return pd.read_csv(path)


def zscore(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    sd = values.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return values - values.mean()
    return (values - values.mean()) / sd


def fit_model_thresholds(scores: pd.DataFrame, model: str) -> pd.DataFrame:
    data = scores[scores["model"] == model].copy()
    data = data[data["decision"].isin(DECISION_ORDER)].copy()
    data["decision_ord"] = data["decision"].map(DECISION_ORDER)
    data = data.dropna(subset=["decision_ord", "I_score", "F_score", "abstract_len_z"]).copy()
    data["I_z_model"] = zscore(data["I_score"])
    data["F_z_model"] = zscore(data["F_score"])

    rows = []
    for threshold_value, threshold_label in THRESHOLDS:
        data["threshold_outcome"] = (data["decision_ord"] >= threshold_value).astype(int)
        result = smf.logit(
            "threshold_outcome ~ I_z_model + F_z_model + abstract_len_z",
            data=data,
        ).fit(disp=0, cov_type="HC3")

        beta = float(result.params["I_z_model"])
        se = float(result.bse["I_z_model"])
        lo = beta - 1.96 * se
        hi = beta + 1.96 * se
        rows.append(
            {
                "model": model,
                "threshold": threshold_label,
                "n": int(result.nobs),
                "positives": int(data["threshold_outcome"].sum()),
                "beta_I": beta,
                "se_I": se,
                "p_I": float(result.pvalues["I_z_model"]),
                "OR_I": float(np.exp(beta)),
                "OR_I_lo": float(np.exp(lo)),
                "OR_I_hi": float(np.exp(hi)),
                "beta_F": float(result.params["F_z_model"]),
                "p_F": float(result.pvalues["F_z_model"]),
                "OR_F": float(np.exp(result.params["F_z_model"])),
                "aic": float(result.aic),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    scores = load_scores()
    table = pd.concat([fit_model_thresholds(scores, model) for model in MODEL_ORDER], ignore_index=True)
    table.to_csv(TABLES_DIR / "threshold_first_expression_effects.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
