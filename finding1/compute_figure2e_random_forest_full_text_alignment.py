#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compute the Random Forest summary used for the Figure 2e full-text channel.

The script keeps only the calculation and compact export path:
- read the existing calibration workbook,
- select the best Random Forest row for each LLM,
- recompute correlation p-values when possible,
- write Excel/CSV/JSON outputs for downstream plotting.
"""

import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parent
DEFAULT_KEY_RESULTS = ROOT / "review_score_data" / "comprehensive_5dim_current_dataset_key_results.xlsx"
DEFAULT_FULL_RESULTS = (
    ROOT
    / "comprehensive_5dim_current_dataset_calibration"
    / "comprehensive_5dim_current_dataset_calibration.xlsx"
)
OUTPUT_DIR = ROOT / "figure2e_random_forest_outputs"

RF_SHEET = "recommended_rf_by_llm"
ALL_RESULTS_SHEET = "all_candidate_results"
FEATURE_AUDIT_SHEET = "feature_audit"

EXPORT_COLUMNS = [
    "model",
    "family",
    "method",
    "n",
    "n_features",
    "unique_5dim_patterns",
    "pearson",
    "pearson_p",
    "spearman",
    "spearman_p",
    "r2",
    "rmse",
    "mae",
    "params",
]


def corr_p_value(r: Any, n: Any) -> float:
    """Two-sided p-value for a Pearson/Spearman correlation coefficient."""
    if pd.isna(r) or pd.isna(n) or int(n) < 3:
        return float("nan")
    r = float(np.clip(float(r), -0.999999999999999, 0.999999999999999))
    n = int(n)
    t_stat = r * math.sqrt((n - 2) / max(1e-30, 1.0 - r * r))
    return float(2.0 * stats.t.sf(abs(t_stat), df=n - 2))


def resolve_input_path() -> Path:
    """Choose the workbook to read, with environment-variable override."""
    override = os.getenv("RF_CALIBRATION_INPUT_XLSX")
    if override:
        return Path(override)
    if DEFAULT_KEY_RESULTS.exists():
        return DEFAULT_KEY_RESULTS
    return DEFAULT_FULL_RESULTS


def read_sheet_if_present(excel: pd.ExcelFile, sheet_name: str) -> Optional[pd.DataFrame]:
    if sheet_name not in excel.sheet_names:
        return None
    return pd.read_excel(excel, sheet_name=sheet_name)


def as_bool_series(series: pd.Series) -> pd.Series:
    """Normalize booleans loaded from Excel as bools, numbers, or strings."""
    if series.dtype == bool:
        return series
    text = series.astype(str).str.strip().str.lower()
    return text.isin({"true", "1", "yes", "y"})


def attach_feature_audit(rf_df: pd.DataFrame, feature_audit: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Attach feature-count metadata when the feature audit sheet is available."""
    if feature_audit is None or "model" not in feature_audit.columns:
        return rf_df

    audit_cols = [
        col
        for col in ["model", "n", "n_features", "unique_5dim_patterns", "feature_labels"]
        if col in feature_audit.columns
    ]
    audit = feature_audit.loc[:, audit_cols].drop_duplicates("model")

    overlapping = [col for col in audit.columns if col != "model" and col in rf_df.columns]
    if overlapping:
        rf_df = rf_df.drop(columns=overlapping)
    return rf_df.merge(audit, on="model", how="left")


def select_random_forest_rows(excel: pd.ExcelFile) -> pd.DataFrame:
    """
    Select the best Random Forest row for each LLM.

    Prefer the full candidate-result sheet when present; otherwise use the
    already prepared Random Forest sheet from the key-results workbook.
    """
    all_results = read_sheet_if_present(excel, ALL_RESULTS_SHEET)
    feature_audit = read_sheet_if_present(excel, FEATURE_AUDIT_SHEET)

    if all_results is not None:
        required = {"model", "family", "pearson"}
        missing = required - set(all_results.columns)
        if missing:
            raise KeyError("Missing columns in %s: %s" % (ALL_RESULTS_SHEET, sorted(missing)))

        rows = all_results[all_results["pearson"].notna()].copy()
        if "primary" in rows.columns:
            rows = rows[as_bool_series(rows["primary"])].copy()
        rows = rows[rows["family"].astype(str).str.lower() == "random_forest"].copy()
        if rows.empty:
            raise ValueError("No Random Forest rows found in %s" % ALL_RESULTS_SHEET)

        rf_df = (
            rows.sort_values(["model", "pearson"], ascending=[True, False])
            .groupby("model", as_index=False)
            .head(1)
            .sort_values("pearson", ascending=False)
            .reset_index(drop=True)
        )
        return attach_feature_audit(rf_df, feature_audit)

    rf_df = read_sheet_if_present(excel, RF_SHEET)
    if rf_df is None:
        raise KeyError("Workbook must contain %s or %s" % (ALL_RESULTS_SHEET, RF_SHEET))
    if "family" not in rf_df.columns:
        rf_df = rf_df.copy()
        rf_df["family"] = "random_forest"
    return attach_feature_audit(rf_df, feature_audit)


def add_correlation_p_values(rf_df: pd.DataFrame) -> pd.DataFrame:
    """Recompute p-values from each model's n and correlation values."""
    out = rf_df.copy()
    if {"pearson", "n"}.issubset(out.columns):
        out["pearson_p"] = [corr_p_value(r, n) for r, n in zip(out["pearson"], out["n"])]
    if {"spearman", "n"}.issubset(out.columns):
        out["spearman_p"] = [corr_p_value(r, n) for r, n in zip(out["spearman"], out["n"])]
    return out


def ordered_export_frame(rf_df: pd.DataFrame) -> pd.DataFrame:
    """Return a compact, stable column order without dropping extra diagnostics."""
    out = rf_df.copy()
    for col in EXPORT_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    ordered = EXPORT_COLUMNS + [col for col in out.columns if col not in EXPORT_COLUMNS]
    return out.loc[:, ordered]


def build_summary(rf_df: pd.DataFrame, input_path: Path) -> Dict[str, Any]:
    best = rf_df.sort_values("pearson", ascending=False).iloc[0]
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "input_workbook": str(input_path),
        "n_models": int(rf_df["model"].nunique()),
        "best_model": str(best["model"]),
        "best_method": str(best.get("method", "")),
        "best_pearson": float(best["pearson"]),
        "best_spearman": float(best["spearman"]) if "spearman" in rf_df.columns and not pd.isna(best.get("spearman")) else None,
        "mean_pearson": float(rf_df["pearson"].mean()),
        "median_pearson": float(rf_df["pearson"].median()),
    }


def write_outputs(rf_df: pd.DataFrame, summary: Dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    excel_path = output_dir / "figure2e_random_forest_summary.xlsx"
    csv_path = output_dir / "figure2e_random_forest_summary.csv"
    json_path = output_dir / "figure2e_random_forest_summary.json"

    rf_df.to_csv(csv_path, index=False)
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        rf_df.to_excel(writer, sheet_name="random_forest_by_llm", index=False)
        pd.DataFrame([summary]).to_excel(writer, sheet_name="summary", index=False)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("[done] random forest calculation exported")
    print("Excel:", excel_path)
    print("CSV:", csv_path)
    print("JSON:", json_path)


def main() -> None:
    input_path = resolve_input_path()
    if not input_path.exists():
        raise FileNotFoundError("Input workbook not found: %s" % input_path)

    output_dir = Path(os.getenv("RF_FIGURE2E_OUTPUT_DIR", str(OUTPUT_DIR)))
    excel = pd.ExcelFile(input_path)
    rf_df = select_random_forest_rows(excel)
    rf_df = add_correlation_p_values(rf_df)
    rf_df = ordered_export_frame(rf_df)
    summary = build_summary(rf_df, input_path)
    write_outputs(rf_df, summary, output_dir)


if __name__ == "__main__":
    main()
