# -*- coding: utf-8 -*-
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


SCORE_COLUMNS = [
    "Problem Formalization & Scope",
    "Evidence Rigor & Validity",
    "Research Methodology",
    "Research Results and impact",
    "Robustness & Reliability",
    "Final Score",
]


def parse_review_file(file_path: Path) -> Dict:
    """Parse one *_review.txt file into a single output row."""
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    result = {
        "Paper": file_path.stem.replace("_review", ""),
        "Problem Formalization & Scope": np.nan,
        "Evidence Rigor & Validity": np.nan,
        "Research Methodology": np.nan,
        "Research Results and impact": np.nan,
        "Robustness & Reliability": np.nan,
        "Final Score": np.nan,
        "Summary": "",
    }

    score_keys = SCORE_COLUMNS[:-1]

    for category in score_keys:
        # Support both "1. XXX : (Score: 4/5): ..." and
        # "1. XXX (Score: 4/5): ..." formats.
        pattern = rf"\d+\.\s*{re.escape(category)}.*?Score:\s*([\d.]+)\s*\/\s*\d+"
        m = re.search(pattern, content, re.DOTALL | re.IGNORECASE)
        if not m:
            pattern2 = rf"{re.escape(category)}.*?Score:\s*([\d.]+)\s*\/\s*\d+"
            m = re.search(pattern2, content, re.DOTALL | re.IGNORECASE)

        if m:
            try:
                result[category] = float(m.group(1))
            except Exception:
                pass

    # Final Score is the mean of available dimension scores.
    vals = [result[k] for k in score_keys]
    vals = [v for v in vals if isinstance(v, (int, float, np.floating)) and not pd.isna(v)]
    if vals:
        result["Final Score"] = round(sum(vals) / len(vals), 2)

    # Summary
    sm = re.search(r"Summary:\s*(.+?)\s*$", content, re.DOTALL | re.IGNORECASE)
    if sm:
        result["Summary"] = sm.group(1).strip()

    return result


def summarize_folder_to_excel(input_dir: str, output_excel: str):
    """Read all *_review.txt files in a folder and summarize them to Excel."""
    in_dir = Path(input_dir)
    files = sorted(in_dir.glob("*_review.txt"))

    if not in_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if not files:
        raise FileNotFoundError(f"No *_review.txt files found in: {input_dir}")

    rows: List[Dict] = []
    failed = 0

    for fp in files:
        try:
            rows.append(parse_review_file(fp))
        except Exception as e:
            failed += 1
            print(f"[skip] Failed to parse {fp.name}: {e}")

    df = pd.DataFrame(rows)

    cols = [
        "Paper",
        "Problem Formalization & Scope",
        "Evidence Rigor & Validity",
        "Research Methodology",
        "Research Results and impact",
        "Robustness & Reliability",
        "Final Score",
        "Summary",
    ]
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan if c != "Summary" else ""
    df = df[cols].sort_values("Paper")

    out_path = Path(output_excel)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(out_path, index=False)

    print(f"Done: read {len(files)} files, wrote {len(df)} rows, failed {failed}")
    print(f"Output Excel: {out_path}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    input_dir = os.getenv("REVIEW_TEXT_DIR", str(root / "review_outputs" / "full_text_reviews"))
    output_excel = os.getenv(
        "REVIEW_SUMMARY_XLSX",
        str(root / "review_score_data" / "review_summary_custom.xlsx"),
    )

    summarize_folder_to_excel(input_dir, output_excel)
