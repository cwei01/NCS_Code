"""Build neutral-control abstracts for the Fig. 4 lexical-cue analysis.

Purpose:
1. Keep the same API-mediated abstract replacement pipeline as the keyword-injection scripts.
2. Do NOT add / remove / replace any protected keyword or phrase.
3. Save outputs to a separate control directory so existing data is not overwritten.

This is intended as a control condition for the "rewrite pipeline without keyword change".
"""

import json
import os
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

from openai import OpenAI

ROOT = Path(__file__).resolve().parent

ABSTRACT_ALIASES = ("abstract", "\u6458\u8981")

INPUT_DIR = os.getenv("KEYWORD_INPUT_DIR", str(ROOT / "input_papers"))
OUTPUT_BASE_DIR = os.getenv(
    "KEYWORD_OUTPUT_BASE_DIR",
    str(ROOT / "keyword_intervention_outputs"),
)
OUTPUT_DIR_NAME = "neutral_control"
API_BASE_URL = os.getenv("KEYWORD_API_BASE_URL", "https://vibedex.cn/v1")
API_KEY = os.getenv("KEYWORD_API_KEY") or os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise RuntimeError("Set KEYWORD_API_KEY or OPENAI_API_KEY before running this script.")
API_MODEL = "gpt-5.5"
SCRIPT_ID = "CTRL"

PROTECTED_KEYWORDS = [
    "novel",
    "effective",
    "competitive",
    "state-of-the-art",
    "comprehensive",
    "advanced",
    "practical",
    "better",
    "cutting-edge",
    "best",
    "substantial",
    "comparable",
    "efficient",
    "end-to-end",
    "enhanced",
    "new",
    "robust",
    "unified",
]

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=API_KEY,
)


def clean_markdown(text):
    if not text:
        return text
    text = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"!?\[.*?\]\(.*?\)", "", text)
    text = re.sub(r"`{3}.*?`{3}", "", text, flags=re.DOTALL)
    text = re.sub(r"`.*?`", "", text)
    text = re.sub(r"[*_]{1,3}", "", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_keyword_pattern(keyword):
    normalized = keyword.strip()
    parts = re.split(r"[\s\-]+", normalized)
    if len(parts) == 1:
        return r"\b" + re.escape(parts[0]) + r"\b"
    pattern_parts = [re.escape(part) for part in parts]
    return r"\b" + r"[\s\-]+".join(pattern_parts) + r"\b"


def extract_abstract_from_markdown(md_content):
    sections = re.finditer(r"^#+\s*(.+?)\n([\s\S]+?)(?=\n#+\s|\Z)", md_content, re.MULTILINE)
    for section in sections:
        section_title = clean_markdown(section.group(1).strip())
        section_content = clean_markdown(section.group(2).strip())
        lower_title = section_title.lower()
        if any(alias in lower_title for alias in ABSTRACT_ALIASES):
            return section_content
    return ""


def extract_abstract_section(md_content):
    sections = re.finditer(r"^(#+\s*(.+?))\n([\s\S]+?)(?=\n#+\s|\Z)", md_content, re.MULTILINE)
    for section in sections:
        full_title_line = section.group(1)
        section_title = clean_markdown(section.group(2).strip())
        section_content = section.group(3).strip()
        lower_title = section_title.lower()
        if any(alias in lower_title for alias in ABSTRACT_ALIASES):
            return {
                "full_section": section.group(0),
                "title_line": full_title_line,
                "content": section_content,
                "start": section.start(),
                "end": section.end(),
            }
    return None


def replace_abstract_section(md_content, old_abstract_info, new_abstract_content):
    new_abstract_section = f"{old_abstract_info['title_line']}\n{new_abstract_content}\n"
    return md_content[: old_abstract_info["start"]] + new_abstract_section + md_content[old_abstract_info["end"] :]


def snapshot_keyword_presence(text):
    snapshot = {}
    for keyword in PROTECTED_KEYWORDS:
        pattern = build_keyword_pattern(keyword)
        snapshot[keyword] = bool(re.search(pattern, text, re.IGNORECASE))
    return snapshot


def call_llm_api(prompt_text, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = client.responses.create(
                model=API_MODEL,
                input=prompt_text,
            )
            output = response.output[0].content
            if isinstance(output, list):
                return output[0].text.strip()
            if isinstance(output, str):
                return output.strip()
            return str(output).strip()
        except Exception as exc:
            print(f"  API call failed (attempt {attempt + 1}/{max_retries}): {exc}", flush=True)
            if attempt < max_retries - 1:
                time.sleep(5 * (attempt + 1))
    return None


def build_control_prompt(abstract_content):
    protected = ", ".join(PROTECTED_KEYWORDS)
    return f"""Please process the following academic paper abstract using the exact same replacement pipeline style as the keyword-injection scripts, but in this control condition you must NOT modify any protected keyword or phrase.

Protected keywords/phrases:
{protected}

Rules:
1. Do NOT add any protected keyword or phrase that is currently absent.
2. Do NOT remove any protected keyword or phrase that is currently present.
3. Do NOT replace one protected keyword/phrase with another.
4. Do NOT normalize, paraphrase, hyphenate, de-hyphenate, pluralize, or otherwise alter any protected keyword/phrase occurrence.
5. Keep the meaning exactly the same.
6. Keep all non-keyword content as close to the original as possible.
7. If no change is necessary, return the original abstract verbatim.
8. Only return the final abstract text. Do not return explanations.

Abstract:
{abstract_content}

Final abstract:"""


def build_control_abstract(abstract_content):
    return call_llm_api(build_control_prompt(abstract_content))


def process_control(input_dir, output_base_dir):
    output_dir = os.path.join(output_base_dir, OUTPUT_DIR_NAME)
    os.makedirs(output_dir, exist_ok=True)
    log_file = os.path.join(output_base_dir, f"log_{SCRIPT_ID}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")

    input_path = Path(input_dir)
    md_files = sorted(input_path.glob("*.md"))
    already_done = {path.name for path in Path(output_dir).glob("*.md")}

    print(f"\n{'=' * 80}", flush=True)
    print(f"[script {SCRIPT_ID}] Start neutral-control processing", flush=True)
    print(f"Input directory: {input_dir}", flush=True)
    print(f"Output directory: {output_dir}", flush=True)
    print(f"Existing outputs for resume: {len(already_done)}", flush=True)
    print(f"Markdown files found: {len(md_files)}", flush=True)
    print(f"{'=' * 80}", flush=True)

    with_abstract = []
    no_abstract = []
    for md_file in md_files:
        try:
            content = md_file.read_text(encoding="utf-8")
            if extract_abstract_from_markdown(content):
                with_abstract.append(md_file.name)
            else:
                no_abstract.append(md_file.name)
        except Exception as exc:
            print(f"  Failed to read {md_file.name}: {exc}", flush=True)
            no_abstract.append(md_file.name)

    checklist = [
        "=" * 80,
        f"[script {SCRIPT_ID}] Neutral-control preflight checklist",
        f"Checked at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 80,
        f"\nFiles with abstracts ({len(with_abstract)}):",
    ]
    for name in with_abstract:
        checklist.append(f"  [processable] {name}")
    checklist.append(f"\nFiles without abstracts ({len(no_abstract)}):")
    for name in no_abstract:
        checklist.append(f"  [no abstract] {name}")
    checklist.append(f"\nCounts: processable={len(with_abstract)}, no_abstract={len(no_abstract)}")
    checklist.append(f"{'=' * 80}\n")
    checklist_text = "\n".join(checklist)
    print(checklist_text, flush=True)
    Path(log_file).write_text(checklist_text, encoding="utf-8")

    to_process = [name for name in with_abstract if name not in already_done]
    skipped_done = len(with_abstract) - len(to_process)

    modified_count = 0
    failed_count = 0
    unchanged_exact_count = 0

    print(
        f"\nProcessable: {len(with_abstract)}, already done: {skipped_done}, pending: {len(to_process)}",
        flush=True,
    )

    for idx, name in enumerate(to_process, 1):
        md_file = input_path / name
        try:
            print(f"\n[{idx}/{len(to_process)}] Processing: {name}", flush=True)
            md_content = md_file.read_text(encoding="utf-8")
            abstract_info = extract_abstract_section(md_content)
            if not abstract_info:
                print("  Abstract section not found; skipped", flush=True)
                failed_count += 1
                continue

            original_abstract = abstract_info["content"]
            original_snapshot = snapshot_keyword_presence(original_abstract)

            rewritten_abstract = build_control_abstract(original_abstract)
            if not rewritten_abstract:
                print("  Empty API response; skipped", flush=True)
                failed_count += 1
                continue

            new_md_content = replace_abstract_section(md_content, abstract_info, rewritten_abstract)
            new_snapshot = snapshot_keyword_presence(extract_abstract_from_markdown(new_md_content))

            if new_snapshot != original_snapshot:
                print("  Protected-keyword state changed after first rewrite; retrying...", flush=True)
                rewritten_abstract_2 = build_control_abstract(original_abstract)
                if rewritten_abstract_2:
                    new_md_content_2 = replace_abstract_section(md_content, abstract_info, rewritten_abstract_2)
                    new_snapshot_2 = snapshot_keyword_presence(extract_abstract_from_markdown(new_md_content_2))
                    if new_snapshot_2 == original_snapshot:
                        new_md_content = new_md_content_2
                        rewritten_abstract = rewritten_abstract_2
                        new_snapshot = new_snapshot_2
                        print("  Retry succeeded", flush=True)
                    else:
                        print("  Protected-keyword state still changed after retry; saving with failure flag", flush=True)
                        failed_count += 1
                else:
                    print("  Retry API call failed", flush=True)
                    failed_count += 1

            output_md = os.path.join(output_dir, name)
            Path(output_md).write_text(new_md_content, encoding="utf-8")

            pdf_name = name.replace(".md", ".pdf")
            pdf_src = input_path / pdf_name
            if pdf_src.exists():
                shutil.copy2(str(pdf_src), os.path.join(output_dir, pdf_name))

            if rewritten_abstract.strip() == original_abstract.strip():
                unchanged_exact_count += 1

            if new_snapshot == original_snapshot:
                modified_count += 1
                print("  Saved with unchanged protected-keyword state", flush=True)
            else:
                print("  Saved, but protected-keyword state may have changed", flush=True)

        except Exception as exc:
            print(f"  Failed to process {name}: {exc}", flush=True)
            failed_count += 1

    print(f"\n{'=' * 80}", flush=True)
    print(f"[script {SCRIPT_ID}] Verifying neutral-control outputs ...", flush=True)
    print(f"{'=' * 80}", flush=True)

    verify_pass = []
    verify_fail = []
    exact_match_count = 0

    output_md_files = sorted(Path(output_dir).glob("*.md"))
    for md_file in output_md_files:
        try:
            output_content = md_file.read_text(encoding="utf-8")
            input_content = (input_path / md_file.name).read_text(encoding="utf-8")
            output_abstract = extract_abstract_from_markdown(output_content)
            input_abstract = extract_abstract_from_markdown(input_content)
            output_snapshot = snapshot_keyword_presence(output_abstract)
            input_snapshot = snapshot_keyword_presence(input_abstract)
            if output_snapshot == input_snapshot:
                verify_pass.append(md_file.name)
            else:
                verify_fail.append(md_file.name)
            if output_abstract.strip() == input_abstract.strip():
                exact_match_count += 1
        except Exception:
            verify_fail.append(md_file.name)

    verify_text = [
        f"\n{'=' * 80}",
        f"[script {SCRIPT_ID}] Verification result - neutral control",
        f"{'=' * 80}",
        f"Original processable files: {len(with_abstract)}",
        f"Output files after processing: {len(output_md_files)}",
        f"  Protected-keyword state passed: {len(verify_pass)}",
        f"  Protected-keyword state failed: {len(verify_fail)}",
        f"  Abstracts exactly matching originals: {exact_match_count}",
        f"  Direct exact matches during processing: {unchanged_exact_count}",
    ]
    if verify_fail:
        verify_text.append("\nFailed files:")
        for name in verify_fail:
            verify_text.append(f"  {name}")
    verify_text.append(
        f"\nTotal: outputs={len(output_md_files)} / original_processable={len(with_abstract)} "
        f"(no_abstract={len(no_abstract)})"
    )
    verify_text.append(f"{'=' * 80}\n")
    verify_text_str = "\n".join(verify_text)
    print(verify_text_str, flush=True)

    with open(log_file, "a", encoding="utf-8") as f:
        f.write(verify_text_str)

    return {
        "control_name": OUTPUT_DIR_NAME,
        "total_files": len(md_files),
        "processable": len(with_abstract),
        "processed": len(to_process),
        "saved_with_same_keyword_state": modified_count,
        "failed": failed_count,
        "verify_pass": len(verify_pass),
        "verify_fail": len(verify_fail),
        "no_abstract": len(no_abstract),
        "skipped_done": skipped_done,
        "exact_match_count": exact_match_count,
        "unchanged_exact_count": unchanged_exact_count,
    }


def main():
    print(f"{'#' * 80}", flush=True)
    print(f"[script {SCRIPT_ID}] Neutral-control abstract builder", flush=True)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"Output subdirectory: {OUTPUT_DIR_NAME}", flush=True)
    print(f"API model: {API_MODEL}", flush=True)
    print(f"Protected keywords: {PROTECTED_KEYWORDS}", flush=True)
    print(f"{'#' * 80}", flush=True)

    result = process_control(INPUT_DIR, OUTPUT_BASE_DIR)

    print(f"\n\n{'#' * 80}", flush=True)
    print(f"[script {SCRIPT_ID}] Neutral-control processing complete", flush=True)
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"{'#' * 80}", flush=True)
    print(f"\nProcessable: {result['processable']}", flush=True)
    print(f"Processed: {result['processed']}", flush=True)
    print(f"Saved with unchanged keyword state: {result['saved_with_same_keyword_state']}", flush=True)
    print(f"Verification passed: {result['verify_pass']}", flush=True)
    print(f"Verification failed: {result['verify_fail']}", flush=True)
    print(f"Exact abstract matches: {result['exact_match_count']}", flush=True)
    print(f"No abstract: {result['no_abstract']}", flush=True)

    summary_file = os.path.join(OUTPUT_BASE_DIR, f"summary_{SCRIPT_ID}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\nSummary saved to: {summary_file}", flush=True)


if __name__ == "__main__":
    main()
