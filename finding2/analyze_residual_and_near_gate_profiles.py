#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute residual first-expression tiers and near-gate dimension profiles."""

import os
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.getenv("FINDING2_OUTPUT_DIR", ROOT / "analysis_outputs"))
TABLES_DIR = OUTPUT_DIR / "tables"

MODEL_ORDER = ["GPT-5.2", "GPT-5.4", "GPT-5.5"]
TIERS = ["Reject", "Withdrawn", "Poster", "Spotlight"]
DIMENSIONS = [
    "problem_formalization",
    "evidence_rigor",
    "methodology",
    "impact",
    "robustness",
]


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


def residual_tier_table(scores: pd.DataFrame) -> pd.DataFrame:
    residual_parts = []
    for model in MODEL_ORDER:
        model_data = scores[scores["model"] == model].dropna(subset=["I_score", "F_score"]).copy()
        z_i = zscore(model_data["I_score"])
        z_f = zscore(model_data["F_score"])
        slope, intercept = np.polyfit(z_f.to_numpy(float), z_i.to_numpy(float), 1)
        model_data["residual_I"] = z_i - (intercept + slope * z_f)
        residual_parts.append(model_data[["paper_id", "model", "residual_I"]])

    residuals = pd.concat(residual_parts, ignore_index=True)
    residual_wide = residuals.pivot(index="paper_id", columns="model", values="residual_I")
    residual_wide["residual_I_mean"] = residual_wide[MODEL_ORDER].mean(axis=1, skipna=False)

    base = scores[["paper_id", "decision"]].drop_duplicates("paper_id")
    work = base.merge(residual_wide[["residual_I_mean"]].reset_index(), on="paper_id", how="left")
    work = work.dropna(subset=["residual_I_mean", "decision"]).copy()
    work = work[work["decision"] != "Oral"].copy()
    work["residual_quintile"] = pd.qcut(
        work["residual_I_mean"].rank(method="first"),
        q=5,
        labels=[1, 2, 3, 4, 5],
    ).astype(int)

    rows = []
    for quintile in range(1, 6):
        sub = work[work["residual_quintile"] == quintile]
        denom = len(sub)
        for tier in TIERS:
            count = int((sub["decision"] == tier).sum())
            rows.append(
                {
                    "quintile": quintile,
                    "tier": tier,
                    "count": count,
                    "n": int(denom),
                    "share": 100.0 * count / denom if denom else np.nan,
                }
            )
    return pd.DataFrame(rows)


def fit_logit_probability(x_values: pd.Series, y_values: pd.Series) -> np.ndarray:
    x = x_values.to_numpy(float).reshape(-1, 1)
    y = y_values.to_numpy(float)
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    model.fit(x, y)
    return model.predict_proba(x)[:, 1]


def near_gate_profile(scores: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    base = scores[["paper_id", "decision"]].drop_duplicates("paper_id")
    base = base.dropna(subset=["decision"]).copy()
    base["poster_plus"] = base["decision"].isin(["Poster", "Spotlight", "Oral"]).astype(int)

    probability_parts = []
    for model in MODEL_ORDER:
        model_data = scores[scores["model"] == model][["paper_id", "F_score"]].dropna().copy()
        model_data = model_data.merge(base[["paper_id", "poster_plus"]], on="paper_id", how="inner")
        model_data[f"{model}_F_only_poster_prob"] = fit_logit_probability(
            model_data["F_score"],
            model_data["poster_plus"],
        )
        probability_parts.append(model_data[["paper_id", f"{model}_F_only_poster_prob"]])

    work = base.copy()
    prob_cols = []
    for part in probability_parts:
        prob_col = [column for column in part.columns if column.endswith("_F_only_poster_prob")][0]
        prob_cols.append(prob_col)
        work = work.merge(part, on="paper_id", how="left")
    work["mean_F_only_poster_prob"] = work[prob_cols].mean(axis=1, skipna=False)

    near = work[work["mean_F_only_poster_prob"].between(0.40, 0.60, inclusive="both")].copy()
    gate_low, gate_high = 0.40, 0.60
    if len(near) < 50:
        near = work[work["mean_F_only_poster_prob"].between(0.35, 0.65, inclusive="both")].copy()
        gate_low, gate_high = 0.35, 0.65
    near["gate_low"] = gate_low
    near["gate_high"] = gate_high

    near_scores = scores[scores["paper_id"].isin(near["paper_id"])].copy()
    rows = []
    for dimension in DIMENSIONS:
        for view, prefix in [("I view", "I"), ("F view", "F")]:
            column = f"{prefix}_{dimension}"
            values = pd.to_numeric(near_scores[column], errors="coerce").dropna()
            rows.append(
                {
                    "dimension": dimension,
                    "view": view,
                    "mean_scaled": float(((values - 2.0) / 8.0).mean()),
                    "n_values": int(len(values)),
                    "near_gate_n_papers": int(len(near)),
                    "gate_low": gate_low,
                    "gate_high": gate_high,
                }
            )
    return pd.DataFrame(rows), near[["paper_id", "decision", "mean_F_only_poster_prob", "gate_low", "gate_high"]]


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    scores = load_scores()

    residual_table = residual_tier_table(scores)
    profile_table, near_papers = near_gate_profile(scores)

    residual_table.to_csv(TABLES_DIR / "residual_first_expression_tiers.csv", index=False)
    profile_table.to_csv(TABLES_DIR / "near_gate_dimension_profile.csv", index=False)
    near_papers.to_csv(TABLES_DIR / "near_gate_papers.csv", index=False)

    print(residual_table.to_string(index=False))
    print(profile_table.to_string(index=False))


if __name__ == "__main__":
    main()
