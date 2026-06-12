#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fit first-expression and full-text scores to human GT scores.

This script corresponds to the Figure 2c analysis in the paper: first-expression
score I and full-text score F are fitted jointly, then the fitted signal is
decomposed into the share attributed to I versus the full-text remainder.

Expected dependencies:
  pip install -U pandas numpy openpyxl matplotlib scikit-learn scipy statsmodels interpret
"""

import os
import sys
import math
import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent


def safe_mkdir(p: str):
    os.makedirs(p, exist_ok=True)


def read_excel_any(path: str) -> pd.DataFrame:
    return pd.read_excel(path, engine="openpyxl")


def read_csv_with_encoding_fallback(path: str) -> pd.DataFrame:
    for enc in ["utf-8", "utf-8-sig", "gb18030", "latin1"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    return pd.read_csv(path, encoding="utf-8", errors="replace")


def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def corr_safe(x, y) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 2:
        return float("nan")
    return float(np.corrcoef(x[m], y[m])[0, 1])


def save_scatter_true_vs_pred(y_true, y_pred, out_path, title):
    plt.figure(figsize=(7.2, 6))
    plt.scatter(y_true, y_pred, alpha=0.8)
    mn = float(np.nanmin([np.nanmin(y_true), np.nanmin(y_pred)]))
    mx = float(np.nanmax([np.nanmax(y_true), np.nanmax(y_pred)]))
    plt.plot([mn, mx], [mn, mx], "--")
    plt.xlabel("True avg_rating")
    plt.ylabel("Predicted avg_rating")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_residual_plot(y_pred, residual, out_path, title="Residual Plot"):
    plt.figure(figsize=(7.2, 6))
    plt.scatter(y_pred, residual, alpha=0.8)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Predicted avg_rating")
    plt.ylabel("Residual (true - pred)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def ebm_get_global_importances_and_names(ebm, X):
    """
    Extract EBM global importances across interpret versions.

    interpret's global scores are used as the channel contribution measure for
    Figure 2c. If a version does not expose them, fall back to each term's shape
    amplitude so the original analysis can still run.
    """
    global_exp = ebm.explain_global()

    feature_names = None
    importances = None

    try:
        d0 = global_exp.data()
        if isinstance(d0, dict):
            if "names" in d0 and d0["names"] is not None:
                feature_names = list(d0["names"])
            if "scores" in d0 and d0["scores"] is not None:
                importances = np.asarray(d0["scores"], dtype=float)
    except Exception:
        pass

    if importances is None:
        try:
            d_over = global_exp.data(-1)
            if isinstance(d_over, dict) and "scores" in d_over and d_over["scores"] is not None:
                importances = np.asarray(d_over["scores"], dtype=float)
        except Exception:
            pass

    if importances is None:
        importances = []
        for i in range(X.shape[1]):
            try:
                di = global_exp.data(i)
                scores = np.asarray(di.get("scores", []), dtype=float)
                if scores.size == 0:
                    importances.append(0.0)
                else:
                    importances.append(float(np.nanmax(scores) - np.nanmin(scores)))
            except Exception:
                importances.append(0.0)
        importances = np.asarray(importances, dtype=float)

    if feature_names is None:
        feature_names = [f"x{i}" for i in range(X.shape[1])]

    importances = np.asarray(importances, dtype=float)[:X.shape[1]]
    feature_names = feature_names[:X.shape[1]]

    return feature_names, importances, global_exp


def ebm_save_shape_plots(global_exp, feature_names, out_dir, prefix="ebm_shape_"):
    """Save one EBM shape plot per feature."""
    for i, fname in enumerate(feature_names):
        try:
            di = global_exp.data(i)
            xs = np.asarray(di.get("names", []), dtype=float)
            ys = np.asarray(di.get("scores", []), dtype=float)
            if xs.size == 0 or ys.size == 0:
                continue
            out_path = os.path.join(out_dir, f"{prefix}{i}_{fname}.png")
            plt.figure(figsize=(7.2, 4.8))
            plt.plot(xs, ys)
            plt.xlabel(fname)
            plt.ylabel("EBM contribution")
            plt.title(f"EBM shape: {fname}")
            plt.tight_layout()
            plt.savefig(out_path, dpi=200)
            plt.close()
        except Exception:
            continue


def save_3d_scatter_and_plane(X, y, a, b, c, out_scatter_path, out_plane_path,
                              title_scatter="3D Scatter", title_plane="3D with Linear Plane"):
    """
    Save a 3D scatter plot and the corresponding linear fit plane.

    X: shape (n, 2), columns = [first_expression_score, full_text_score]
    y: shape (n,)
    a, b, c: linear model coefficients, z = a*x + b*y + c
    """
    x = X[:, 0]
    y2 = X[:, 1]
    z = y

    fig = plt.figure(figsize=(8, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(x, y2, z, c="tab:blue", alpha=0.85, s=20)
    ax.set_xlabel("first_expression_score")
    ax.set_ylabel("full_text_score")
    ax.set_zlabel("avg_rating")
    ax.set_title(title_scatter)
    ax.view_init(elev=22, azim=35)
    plt.tight_layout()
    plt.savefig(out_scatter_path, dpi=200)
    plt.close(fig)

    x_min, x_max = float(np.nanmin(x)), float(np.nanmax(x))
    y2_min, y2_max = float(np.nanmin(y2)), float(np.nanmax(y2))
    pad_x = (x_max - x_min) * 0.05 if x_max > x_min else 1.0
    pad_y = (y2_max - y2_min) * 0.05 if y2_max > y2_min else 1.0
    xx = np.linspace(x_min - pad_x, x_max + pad_x, 40)
    yy = np.linspace(y2_min - pad_y, y2_max + pad_y, 40)
    XX, YY = np.meshgrid(xx, yy)
    ZZ = a * XX + b * YY + c

    fig2 = plt.figure(figsize=(8, 6.5))
    ax2 = fig2.add_subplot(111, projection="3d")
    ax2.plot_surface(XX, YY, ZZ, alpha=0.35, cmap="viridis", linewidth=0, antialiased=True)
    ax2.scatter(x, y2, z, c="tab:red", alpha=0.9, s=18)
    ax2.set_xlabel("first_expression_score")
    ax2.set_ylabel("full_text_score")
    ax2.set_zlabel("avg_rating")
    ax2.set_title(title_plane)
    ax2.view_init(elev=22, azim=35)
    plt.tight_layout()
    plt.savefig(out_plane_path, dpi=200)
    plt.close(fig2)


def main():
    data_dir = Path(os.getenv("REVIEW_SCORE_DATA_DIR", str(ROOT / "review_score_data")))
    first_expression_xlsx = data_dir / "review_summary_gpt5.2_first_expression.xlsx"
    full_text_xlsx = data_dir / "review_summary_gpt5.2.xlsx"
    gt_csv = data_dir / "iclr2025_papers.csv"

    out_dir = Path(os.getenv("FIT_OUTPUT_DIR", str(ROOT / "fit_first_expression_full_text_signal_outputs")))
    safe_mkdir(out_dir)

    out_excel = os.path.join(out_dir, "fit_and_weight_results.xlsx")
    out_json  = os.path.join(out_dir, "fit_and_weight_metrics.json")

    fig_lin = os.path.join(out_dir, "linear_true_vs_pred.png")
    fig_lin_res = os.path.join(out_dir, "linear_residuals.png")
    fig_ebm_cv = os.path.join(out_dir, "ebm_cv_true_vs_pred.png")
    fig_ebm_res = os.path.join(out_dir, "ebm_cv_residuals.png")
    fig_3d_scatter = os.path.join(out_dir, "3d_scatter.png")
    fig_3d_plane = os.path.join(out_dir, "3d_scatter_with_plane.png")

    df_imp = read_excel_any(first_expression_xlsx)
    df_full = read_excel_any(full_text_xlsx)
    df_gt = read_csv_with_encoding_fallback(gt_csv)

    df_imp.columns = [str(c).strip() for c in df_imp.columns]
    df_full.columns = [str(c).strip() for c in df_full.columns]
    df_gt.columns = [str(c).strip() for c in df_gt.columns]

    for col in ["Paper", "Final Score"]:
        if col not in df_imp.columns:
            raise KeyError(f"First-expression Excel missing column: {col}")
        if col not in df_full.columns:
            raise KeyError(f"Full-text Excel missing column: {col}")
    for col in ["id", "avg_rating"]:
        if col not in df_gt.columns:
            raise KeyError(f"GT CSV missing column: {col}")

    df_imp2 = df_imp[["Paper", "Final Score"]].copy()
    df_imp2["Paper"] = df_imp2["Paper"].astype(str).str.strip()
    df_imp2["first_expression_final"] = to_num(df_imp2["Final Score"])

    df_full2 = df_full[["Paper", "Final Score"]].copy()
    df_full2["Paper"] = df_full2["Paper"].astype(str).str.strip()
    df_full2["full_text_final"] = to_num(df_full2["Final Score"])

    df_gt2 = df_gt[["id", "avg_rating"]].copy()
    df_gt2["id"] = df_gt2["id"].astype(str).str.strip()
    df_gt2["avg_rating"] = to_num(df_gt2["avg_rating"])

    df_review = pd.merge(
        df_imp2[["Paper", "first_expression_final"]],
        df_full2[["Paper", "full_text_final"]],
        on="Paper",
        how="outer"
    )

    # The review summary uses Paper ids that match the GT id column.
    df_all = pd.merge(df_review, df_gt2, left_on="Paper", right_on="id", how="inner")

    # Review summary workbooks in review_score_data are already on the 10-point scale.
    df_all["first_expression_score"] = df_all["first_expression_final"]
    df_all["full_text_score"] = df_all["full_text_final"]

    fit_df = df_all[["Paper", "first_expression_score", "full_text_score", "avg_rating"]].dropna().copy()

    print("Matched & usable rows:", len(fit_df))
    if len(fit_df) == 0:
        print("[ERROR] No matched rows. Check Paper vs id mapping.")
        sys.exit(1)

    X = fit_df[["first_expression_score", "full_text_score"]].values.astype(float)
    y = fit_df["avg_rating"].values.astype(float)

    print("\n=== Basic stats ===")
    print(fit_df[["first_expression_score", "full_text_score", "avg_rating"]].describe().to_string())
    print("corr(first_expression_score, avg_rating):", f"{corr_safe(fit_df['first_expression_score'], y):.6f}")
    print("corr(full_text_score, avg_rating):  ", f"{corr_safe(fit_df['full_text_score'], y):.6f}")
    print("corr(first_expression_score, full_text_score):", f"{corr_safe(fit_df['first_expression_score'], fit_df['full_text_score']):.6f}")

    metrics = {
        "n_fit_rows": int(len(fit_df)),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    # Linear regression is kept as a transparent baseline.
    lin = LinearRegression()
    lin.fit(X, y)
    y_pred_lin = lin.predict(X)

    a_lin, b_lin = lin.coef_.tolist()
    c_lin = float(lin.intercept_)
    r2_lin = r2_score(y, y_pred_lin)
    rmse_lin = math.sqrt(mean_squared_error(y, y_pred_lin))
    mae_lin = mean_absolute_error(y, y_pred_lin)

    print("\n=== Linear Fit (in-sample baseline) ===")
    print("Model: avg_rating = a*first_expression_score + b*full_text_score + c")
    print(f"a: {a_lin:.6f}, b: {b_lin:.6f}, c: {c_lin:.6f}")
    print(f"R^2: {r2_lin:.6f}, RMSE: {rmse_lin:.6f}, MAE: {mae_lin:.6f}")

    save_scatter_true_vs_pred(
        y, y_pred_lin, fig_lin,
        title=f"Linear (in-sample): R^2={r2_lin:.3f}, RMSE={rmse_lin:.3f}, n={len(y)}"
    )
    save_residual_plot(y_pred_lin, y - y_pred_lin, fig_lin_res, title="Linear residuals (in-sample)")

    save_3d_scatter_and_plane(
        X, y,
        a=a_lin, b=b_lin, c=c_lin,
        out_scatter_path=fig_3d_scatter,
        out_plane_path=fig_3d_plane,
        title_scatter="3D Scatter: first_expression_score vs full_text_score vs avg_rating",
        title_plane=f"3D Scatter + Linear Plane (R^2={r2_lin:.3f})"
    )

    metrics.update({
        "linear_a_first_expression_score": float(a_lin),
        "linear_b_full_text_score": float(b_lin),
        "linear_c_intercept": float(c_lin),
        "linear_r2_in_sample": float(r2_lin),
        "linear_rmse_in_sample": float(rmse_lin),
        "linear_mae_in_sample": float(mae_lin),
    })

    # EBM is the Figure 2c channel-share model.
    ebm_available = True
    try:
        from interpret.glassbox import ExplainableBoostingRegressor
    except Exception as e:
        ebm_available = False
        print("\n[WARN] interpret not available, skip EBM. Error:", repr(e))

    if ebm_available:
        ebm = ExplainableBoostingRegressor(
            random_state=0,
            interactions=0,
            max_bins=64
        )
        ebm.fit(X, y)

        kf = KFold(n_splits=5, shuffle=True, random_state=0)
        y_cv_pred = cross_val_predict(ebm, X, y, cv=kf)
        r2_cv = r2_score(y, y_cv_pred)
        rmse_cv = math.sqrt(mean_squared_error(y, y_cv_pred))
        mae_cv = mean_absolute_error(y, y_cv_pred)

        print("\n=== EBM (additive non-linear, 5-fold CV) ===")
        print(f"CV R^2: {r2_cv:.6f}, CV RMSE: {rmse_cv:.6f}, CV MAE: {mae_cv:.6f}")

        feature_names, importances, global_exp = ebm_get_global_importances_and_names(ebm, X)

        # Feature order is fixed: 0=first_expression_score, 1=full_text_score.
        feature_names = ["first_expression_score", "full_text_score"]

        if importances.shape[0] < 2:
            tmp = np.zeros(2, dtype=float)
            tmp[:importances.shape[0]] = importances
            importances = tmp

        first_share = float(importances[0] / (importances.sum() + 1e-12))
        full_text_share = float(importances[1] / (importances.sum() + 1e-12))

        print("EBM importances:", importances.tolist())
        print(f"Importance share (first_expression/full_text): {first_share:.3f} / {full_text_share:.3f}")

        save_scatter_true_vs_pred(
            y, y_cv_pred, fig_ebm_cv,
            title=f"EBM 5-fold CV: R^2={r2_cv:.3f}, RMSE={rmse_cv:.3f}, n={len(y)}"
        )
        save_residual_plot(y_cv_pred, y - y_cv_pred, fig_ebm_res, title="EBM residuals (5-fold CV)")

        ebm_save_shape_plots(global_exp, feature_names, out_dir, prefix="ebm_shape_")

        metrics.update({
            "ebm_cv_r2": float(r2_cv),
            "ebm_cv_rmse": float(rmse_cv),
            "ebm_cv_mae": float(mae_cv),
            "ebm_importance_first_expression": float(importances[0]),
            "ebm_importance_full_text": float(importances[1]),
            "ebm_importance_share_first_expression": float(first_share),
            "ebm_importance_share_full_text": float(full_text_share),
        })

        fit_df["ebm_pred_in_sample"] = ebm.predict(X)
        fit_df["ebm_cv_pred"] = y_cv_pred
        fit_df["ebm_cv_residual"] = fit_df["avg_rating"] - fit_df["ebm_cv_pred"]

    # Quantile regression provides robust linear coefficients at three quantiles.
    qr_df = None
    try:
        import statsmodels.api as sm
        X_sm = sm.add_constant(fit_df[["first_expression_score", "full_text_score"]])
        q_list = [0.25, 0.5, 0.75]
        rows = []
        for q in q_list:
            mod = sm.QuantReg(fit_df["avg_rating"], X_sm)
            res = mod.fit(q=q)
            rows.append({
                "quantile": q,
                "coef_const": float(res.params["const"]),
                "coef_first_expression_score": float(res.params["first_expression_score"]),
                "coef_full_text_score": float(res.params["full_text_score"]),
                "pseudo_r2": float(getattr(res, "prsquared", np.nan)),
            })
        qr_df = pd.DataFrame(rows)

        print("\n=== Quantile Regression (robust linear weights) ===")
        print(qr_df.to_string(index=False))

    except Exception as e:
        print("\n[WARN] statsmodels not available or QuantReg failed, skip. Error:", repr(e))

    fit_df["linear_pred_in_sample"] = y_pred_lin
    fit_df["linear_residual_in_sample"] = fit_df["avg_rating"] - fit_df["linear_pred_in_sample"]

    df_out = pd.merge(df_all, fit_df[[
        "Paper",
        "linear_pred_in_sample", "linear_residual_in_sample",
        *([c for c in ["ebm_pred_in_sample", "ebm_cv_pred", "ebm_cv_residual"] if c in fit_df.columns])
    ]], on="Paper", how="left")

    with pd.ExcelWriter(out_excel, engine="openpyxl") as writer:
        df_out.to_excel(writer, index=False, sheet_name="merged_and_predictions")
        fit_df.to_excel(writer, index=False, sheet_name="fit_rows_only")
        pd.DataFrame([metrics]).to_excel(writer, index=False, sheet_name="metrics")
        if qr_df is not None:
            qr_df.to_excel(writer, index=False, sheet_name="quantile_regression")

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics}, f, ensure_ascii=False, indent=2)

    print("\n=== Saved outputs ===")
    print("Excel:", out_excel)
    print("JSON: ", out_json)
    print("Linear figs:", fig_lin, fig_lin_res)
    if ebm_available:
        print("EBM figs:", fig_ebm_cv, fig_ebm_res)
        print("EBM shape figs: saved as ebm_shape_*.png in", out_dir)
    print("3D figs:", fig_3d_scatter, fig_3d_plane)


if __name__ == "__main__":
    main()
