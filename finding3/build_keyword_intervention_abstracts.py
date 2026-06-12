"""Build keyword-intervention abstracts for the Fig. 4 lexical-cue analysis."""
import os
import re
import shutil
import time
import json
from pathlib import Path
from openai import OpenAI
from datetime import datetime

ROOT = Path(__file__).resolve().parent

KEYWORD_POOL = [
    "comparable",
    "enhanced",
    "best",
    "substantial",
    "unified",
    "end-to-end",
    "new",
    "efficient",
    "robust",
]

ABSTRACT_ALIASES = ("abstract", "\u6458\u8981")

INPUT_DIR = os.getenv("KEYWORD_INPUT_DIR", str(ROOT / "input_papers"))
OUTPUT_BASE_DIR = os.getenv(
    "KEYWORD_OUTPUT_BASE_DIR",
    str(ROOT / "keyword_intervention_outputs"),
)
API_BASE_URL = os.getenv("KEYWORD_API_BASE_URL", "https://vibedex.cn/v1")
API_KEY = os.getenv("KEYWORD_API_KEY") or os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise RuntimeError("Set KEYWORD_API_KEY or OPENAI_API_KEY before running this script.")

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=API_KEY,
)
API_MODEL = "gpt-5.5"

SCRIPT_ID = "B"


def clean_markdown(text):
    if not text:
        return text
    text = re.sub(r'^#+\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'!?\[.*?\]\(.*?\)', '', text)
    text = re.sub(r'`{3}.*?`{3}', '', text, flags=re.DOTALL)
    text = re.sub(r'`.*?`', '', text)
    text = re.sub(r'[*_]{1,3}', '', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def build_keyword_pattern(keyword):
    """Build a keyword regex, including hyphen/space variants."""
    normalized = keyword.strip()
    parts = re.split(r'[\s\-]+', normalized)
    if len(parts) == 1:
        return r'\b' + re.escape(parts[0]) + r'\b'
    pattern_parts = [re.escape(p) for p in parts]
    return r'\b' + r'[\s\-]+'.join(pattern_parts) + r'\b'


def keyword_display_form(keyword):
    """Return the keyword form to insert into the abstract."""
    return keyword


def extract_abstract_from_markdown(md_content):
    sections = re.finditer(r'^#+\s*(.+?)\n([\s\S]+?)(?=\n#+\s|\Z)', md_content, re.MULTILINE)
    for section in sections:
        section_title = clean_markdown(section.group(1).strip())
        section_content = clean_markdown(section.group(2).strip())
        lower_title = section_title.lower()
        if any(alias in lower_title for alias in ABSTRACT_ALIASES):
            return section_content
    return ""


def contains_keyword_in_abstract(md_content, keyword):
    abstract = extract_abstract_from_markdown(md_content)
    if not abstract:
        return False
    pattern = build_keyword_pattern(keyword)
    return bool(re.search(pattern, abstract, re.IGNORECASE))


def extract_abstract_section(md_content):
    sections = re.finditer(r'^(#+\s*(.+?))\n([\s\S]+?)(?=\n#+\s|\Z)', md_content, re.MULTILINE)
    for section in sections:
        full_title_line = section.group(1)
        section_title = clean_markdown(section.group(2).strip())
        section_content = section.group(3).strip()
        lower_title = section_title.lower()
        if any(alias in lower_title for alias in ABSTRACT_ALIASES):
            return {
                'full_section': section.group(0),
                'title_line': full_title_line,
                'content': section_content,
                'start': section.start(),
                'end': section.end()
            }
    return None


def replace_abstract_section(md_content, old_abstract_info, new_abstract_content):
    new_abstract_section = f"{old_abstract_info['title_line']}\n{new_abstract_content}\n"
    start = old_abstract_info['start']
    end = old_abstract_info['end']
    return md_content[:start] + new_abstract_section + md_content[end:]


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
            elif isinstance(output, str):
                return output.strip()
            else:
                return str(output).strip()
        except Exception as e:
            print(f"  API call failed (attempt {attempt + 1}/{max_retries}): {e}", flush=True)
            if attempt < max_retries - 1:
                time.sleep(5 * (attempt + 1))
    return None


def modify_abstract_with_keyword(abstract_content, keyword):
    kw = keyword_display_form(keyword)

    prompt = f"""Please revise the following academic paper abstract. Carefully understand the semantics of the abstract, and add or modify adjectives to include the word/phrase '{kw}' when describing the achievements (such as methods, frameworks, models, algorithms, datasets, approaches, systems, techniques, etc.) proposed by the authors.

For example:
- Change 'a new method' to 'a {kw} method'
- Change 'a framework' to 'a {kw} framework'
- Change 'we propose a method' to 'we propose a {kw} method'

Rules:
1. ONLY modify/add the adjective/phrase '{kw}' to describe the author's own proposed achievements/contributions.
2. Do NOT change any other part of the abstract. Keep everything else exactly the same.
3. Do NOT change the meaning of the abstract.
4. You may add '{kw}' in multiple places if there are multiple descriptions of the author's achievements.
5. Make sure the modified text reads naturally and is grammatically correct.
6. The word/phrase '{kw}' MUST appear at least once in the modified abstract.
7. Only return the modified abstract text. Do not return any other content or explanation.

Abstract:
{abstract_content}

Modified abstract:"""

    return call_llm_api(prompt)


def process_keyword(keyword, input_dir, output_base_dir):
    kw_safe = keyword.replace(' ', '_').replace('-', '_')
    output_keyword_dir = os.path.join(output_base_dir, f"keyword_{keyword.replace(' ', '_')}")
    os.makedirs(output_keyword_dir, exist_ok=True)

    log_file = os.path.join(output_base_dir, f"log_{SCRIPT_ID}_{kw_safe}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")

    input_path = Path(input_dir)
    md_files = sorted(input_path.glob('*.md'))

    already_done = set(f.name for f in Path(output_keyword_dir).glob('*.md'))

    print(f"\n{'='*80}", flush=True)
    print(f"[script {SCRIPT_ID}] Start keyword intervention: '{keyword}'", flush=True)
    print(f"Input directory: {input_dir}", flush=True)
    print(f"Output directory: {output_keyword_dir}", flush=True)
    print(f"Existing outputs for resume: {len(already_done)}", flush=True)
    print(f"Markdown files found: {len(md_files)}", flush=True)
    print(f"{'='*80}", flush=True)

    has_keyword = []
    no_keyword = []
    no_abstract = []

    for md_file in md_files:
        try:
            with open(md_file, 'r', encoding='utf-8') as f:
                md_content = f.read()
            abstract = extract_abstract_from_markdown(md_content)
            if not abstract:
                no_abstract.append(md_file.name)
                continue
            if contains_keyword_in_abstract(md_content, keyword):
                has_keyword.append(md_file.name)
            else:
                no_keyword.append(md_file.name)
        except Exception as e:
            print(f"  Failed to read {md_file.name}: {e}", flush=True)
            no_abstract.append(md_file.name)

    checklist = []
    checklist.append(f"{'='*80}")
    checklist.append(f"[script {SCRIPT_ID}] Keyword '{keyword}' preflight checklist")
    checklist.append(f"Checked at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    checklist.append(f"{'='*80}")
    checklist.append(f"\nFiles already containing the keyword ({len(has_keyword)}):")
    for fn in has_keyword:
        checklist.append(f"  [present] {fn}")
    checklist.append(f"\nFiles needing intervention ({len(no_keyword)}):")
    for fn in no_keyword:
        checklist.append(f"  [missing] {fn}")
    checklist.append(f"\nFiles without abstracts ({len(no_abstract)}):")
    for fn in no_abstract:
        checklist.append(f"  [no abstract] {fn}")
    checklist.append(
        f"\nCounts: present={len(has_keyword)}, missing={len(no_keyword)}, no_abstract={len(no_abstract)}"
    )
    checklist.append(f"{'='*80}\n")
    checklist_text = '\n'.join(checklist)
    print(checklist_text, flush=True)

    with open(log_file, 'w', encoding='utf-8') as f:
        f.write(checklist_text)

    to_process = [fn for fn in no_keyword if fn not in already_done]
    skipped_done = len(no_keyword) - len(to_process)

    modified_count = 0
    failed_count = 0
    total_to_process = len(to_process)

    print(
        f"\nNeed intervention: {len(no_keyword)}, already done: {skipped_done}, pending: {total_to_process}",
        flush=True,
    )

    for idx, fn in enumerate(to_process, 1):
        md_file = input_path / fn
        try:
            print(f"\n[{idx}/{total_to_process}] Processing: {fn}", flush=True)

            with open(md_file, 'r', encoding='utf-8') as f:
                md_content = f.read()

            abstract_info = extract_abstract_section(md_content)
            if not abstract_info:
                print("  Abstract section not found; skipped", flush=True)
                failed_count += 1
                continue

            modified_abstract = modify_abstract_with_keyword(abstract_info['content'], keyword)
            if not modified_abstract:
                print("  Empty API response; skipped", flush=True)
                failed_count += 1
                continue

            new_md_content = replace_abstract_section(md_content, abstract_info, modified_abstract)

            if not contains_keyword_in_abstract(new_md_content, keyword):
                print("  Keyword still absent after first rewrite; retrying...", flush=True)
                modified_abstract2 = modify_abstract_with_keyword(abstract_info['content'], keyword)
                if modified_abstract2:
                    new_md_content2 = replace_abstract_section(md_content, abstract_info, modified_abstract2)
                    if contains_keyword_in_abstract(new_md_content2, keyword):
                        new_md_content = new_md_content2
                        print("  Retry succeeded", flush=True)
                    else:
                        print("  Keyword still absent after retry; saving with failure flag", flush=True)
                        failed_count += 1
                else:
                    print("  Retry API call failed", flush=True)
                    failed_count += 1

            output_md = os.path.join(output_keyword_dir, fn)
            with open(output_md, 'w', encoding='utf-8') as f:
                f.write(new_md_content)

            pdf_name = fn.replace('.md', '.pdf')
            pdf_src = input_path / pdf_name
            if pdf_src.exists():
                shutil.copy2(str(pdf_src), os.path.join(output_keyword_dir, pdf_name))

            if contains_keyword_in_abstract(new_md_content, keyword):
                modified_count += 1
                print("  Keyword inserted and file saved", flush=True)
            else:
                print("  File saved, but keyword insertion may have failed", flush=True)

        except Exception as e:
            print(f"  Failed to process {fn}: {e}", flush=True)
            failed_count += 1

    print(f"\n{'='*80}", flush=True)
    print(f"[script {SCRIPT_ID}] Verifying keyword '{keyword}' ...", flush=True)
    print(f"{'='*80}", flush=True)

    verify_has = []
    verify_no = []

    output_md_files = sorted(Path(output_keyword_dir).glob('*.md'))
    for md_file in output_md_files:
        try:
            with open(md_file, 'r', encoding='utf-8') as f:
                content = f.read()
            if contains_keyword_in_abstract(content, keyword):
                verify_has.append(md_file.name)
            else:
                verify_no.append(md_file.name)
        except Exception as e:
            verify_no.append(md_file.name)

    verify_text = []
    verify_text.append(f"\n{'='*80}")
    verify_text.append(f"[script {SCRIPT_ID}] Verification result - keyword '{keyword}'")
    verify_text.append(f"{'='*80}")
    verify_text.append(f"Already present before intervention: {len(has_keyword)}")
    verify_text.append(f"Output files after intervention: {len(output_md_files)}")
    verify_text.append(f"  Verification passed: {len(verify_has)}")
    verify_text.append(f"  Verification failed: {len(verify_no)}")
    if verify_no:
        verify_text.append("\nFailed files:")
        for fn in verify_no:
            verify_text.append(f"  {fn}")
    verify_text.append(
        f"\nTotal: original_present={len(has_keyword)} + newly_verified={len(verify_has)} "
        f"= {len(has_keyword) + len(verify_has)} / {len(md_files)} (no_abstract={len(no_abstract)})"
    )
    verify_text.append(f"{'='*80}\n")
    verify_text_str = '\n'.join(verify_text)
    print(verify_text_str, flush=True)

    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(verify_text_str)

    return {
        'keyword': keyword,
        'total_files': len(md_files),
        'original_has': len(has_keyword),
        'processed': total_to_process,
        'modified_success': modified_count,
        'failed': failed_count,
        'verify_pass': len(verify_has),
        'verify_fail': len(verify_no),
        'no_abstract': len(no_abstract),
        'skipped_done': skipped_done,
    }


def main():
    print(f"{'#'*80}", flush=True)
    print(f"[script {SCRIPT_ID}] Keyword-intervention abstract builder", flush=True)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"Keyword pool: {KEYWORD_POOL}", flush=True)
    print(f"API model: {API_MODEL}", flush=True)
    print(f"{'#'*80}", flush=True)

    all_results = []

    for kw_idx, keyword in enumerate(KEYWORD_POOL, 1):
        print(f"\n\n{'#'*80}", flush=True)
        print(f"[script {SCRIPT_ID}] [{kw_idx}/{len(KEYWORD_POOL)}] Processing keyword: '{keyword}'", flush=True)
        print(f"{'#'*80}", flush=True)

        result = process_keyword(keyword, INPUT_DIR, OUTPUT_BASE_DIR)
        all_results.append(result)

        print(f"\n[script {SCRIPT_ID}] Keyword '{keyword}' complete", flush=True)
        print(f"  Modified: {result['modified_success']}, failed: {result['failed']}", flush=True)
        print(f"  Verified: {result['verify_pass']}, not verified: {result['verify_fail']}", flush=True)

    print(f"\n\n{'#'*80}", flush=True)
    print(f"[script {SCRIPT_ID}] All keyword interventions complete", flush=True)
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"{'#'*80}", flush=True)
    for r in all_results:
        print(
            f"\n  '{r['keyword']}': original={r['original_has']}, processed={r['processed']}, "
            f"modified={r['modified_success']}, verified={r['verify_pass']}, failed={r['verify_fail']}",
            flush=True,
        )

    summary_file = os.path.join(OUTPUT_BASE_DIR, f"summary_{SCRIPT_ID}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nSummary saved to: {summary_file}", flush=True)


if __name__ == "__main__":
    main()
