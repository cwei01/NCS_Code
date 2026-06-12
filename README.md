# Findings Analysis Package

This directory contains the analysis code and tabular data used for the three main findings in the manuscript, *Judging Science by Its Cover: Textual First Impressions in AI-Based Peer Review*. The package is organized to keep raw reviewer-simulation outputs, article metadata, and analysis scripts auditable and separate.

## Structure

- `finding1/`: first-expression and full-text score alignment analyses for Fig. 2.
- `finding2/`: article-level field and decision-threshold analyses for Fig. 3.
- `finding3/`: lexical-cue intervention analyses for Fig. 4.

All review-summary workbooks in this package are stored on the 10-point review scale. Scripts should not apply any additional global score doubling to these files.

## Core Data

- `finding1/review_score_data/`
  - LLM full-text and first-expression score workbooks.
  - `iclr2025_papers.csv` with human ground-truth review scores.
  - `comprehensive_5dim_current_dataset_key_results.xlsx` for the Fig. 2e Random Forest summary.
- `finding2/`
  - `iclr2025_field_labels.csv` for article field labels and abstracts.
  - `iclr2025_decision_labels.xlsx` for conference decision labels.
- `finding3/keyword_data/`
  - Keyword-intervention and neutral-control score workbooks for GPT-5.2, GPT-5.4, and GPT-5.5.
  - `abstract_word_frequency.xlsx` and `gpt_5.4/iclr2025_keyword_metadata.csv` for keyword prevalence checks.

## Main Analysis Scripts

Finding 1:

```bash
python finding1/fit_first_expression_full_text_signal.py
python finding1/compute_figure2e_random_forest_full_text_alignment.py
```

Finding 2:

```bash
python finding2/prepare_article_level_scores.py
python finding2/analyze_field_early_legibility.py
python finding2/analyze_threshold_first_expression_effects.py
python finding2/analyze_residual_and_near_gate_profiles.py
```

Finding 3:

```bash
python finding3/analyze_keyword_effects.py
```

The remaining scripts (`extract_markdown_with_mineru.py`, `score_first_expression.py`, `score_full_text.py`, `summarize_review_scores_to_excel.py`, `build_keyword_intervention_abstracts.py`, and `build_neutral_control_abstracts.py`) document the data-generation pipeline and can be rerun when the corresponding paper PDFs, Markdown files, API credentials, and output locations are supplied.

## Environment

Recommended Python packages:

```bash
pip install pandas numpy scipy statsmodels scikit-learn openpyxl matplotlib seaborn requests pymupdf openai
```

The optional Fig. 2c EBM analysis uses:

```bash
pip install interpret
```

External API credentials are intentionally not stored in the repository. Set them through environment variables before running API-dependent scripts:

```bash
export MINERU_TOKEN=...
export REVIEW_API_KEY=...
export KEYWORD_API_KEY=...
```

Input and output directories can be overridden with environment variables such as `REVIEW_INPUT_DIR`, `REVIEW_OUTPUT_DIR`, `KEYWORD_INPUT_DIR`, `KEYWORD_OUTPUT_BASE_DIR`, `FINDING2_OUTPUT_DIR`, and `FINDING3_OUTPUT_DIR`.

## Research Integrity Notes

- The scripts use deterministic tabular calculations once the reviewer-simulation outputs are fixed.
- No API keys or private credentials are embedded in the submitted code.
- First-expression outputs consistently use the term `first_expression`.
- Keyword analyses compare intervention outputs against neutral-control outputs using paired paper identifiers.
- Generated outputs are written to local output folders and can be regenerated from the supplied tabular data.
