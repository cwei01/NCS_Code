import os
import re
import fitz  # PyMuPDF
import requests
from pathlib import Path

ROOT = Path(__file__).resolve().parent

ABSTRACT_ALIASES = ("abstract", "\u6458\u8981")
INTRODUCTION_ALIASES = ("introduction", "\u5f15\u8a00", "\u4ecb\u7ecd")
CONCLUSION_ALIASES = ("conclusion", "\u7ed3\u8bba")


def clean_markdown(text):
    """Remove common Markdown formatting from extracted text."""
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


def markdown_to_json(md_content):
    """Convert Markdown content into the paper fields used by the scorer."""
    paper = {
        "title": "",
        "text_content": "",
        "first_expression": {
            "abstract": "",
            "introduction": ""
        },
        "content": [],
        "references": [],
    }

    title_match = re.search(r'^#\s+(.+)$', md_content, re.MULTILINE)
    if title_match:
        paper["title"] = clean_markdown(title_match.group(1).strip())

    sections = re.finditer(
        r'^#+\s*(.+?)\n([\s\S]+?)(?=\n#+\s|\Z)',
        md_content,
        re.MULTILINE
    )

    first_section = True
    abstract_found = False
    introduction_found = False
    conclusion_found = False
    text_parts = []

    for section in sections:
        section_title = clean_markdown(section.group(1).strip())
        section_content = clean_markdown(section.group(2).strip())

        # The first parsed section is treated as the title block.
        if first_section:
            first_section = False
            continue

        lower_title = section_title.lower()

        if not abstract_found and any(alias in lower_title for alias in ABSTRACT_ALIASES):
            paper["first_expression"]["abstract"] = section_content
            abstract_found = True
            paper["content"].append({
                "type": "section",
                "title": section_title,
                "content": section_content
            })
            text_parts.append(f"## {section_title}\n{section_content}\n")
            continue

        if not introduction_found and any(alias in lower_title for alias in INTRODUCTION_ALIASES):
            paper["first_expression"]["introduction"] = section_content
            introduction_found = True
            paper["content"].append({
                "type": "section",
                "title": section_title,
                "content": section_content
            })
            text_parts.append(f"## {section_title}\n{section_content}\n")
            continue

        # Stop at the conclusion to keep the extracted review text focused.
        if not conclusion_found and any(alias in lower_title for alias in CONCLUSION_ALIASES):
            conclusion_found = True
            paper["content"].append({
                "type": "section",
                "title": section_title,
                "content": section_content
            })
            text_parts.append(f"## {section_title}\n{section_content}\n")
            break

        paper["content"].append({
            "type": "section",
            "title": section_title,
            "content": section_content
        })
        text_parts.append(f"## {section_title}\n{section_content}\n")

    paper["text_content"] = "\n".join(text_parts).strip()
    return paper


def extract_text_from_markdown(md_content):
    """Extract full text plus the first-expression view from Markdown."""
    paper = markdown_to_json(md_content)
    return paper["text_content"], paper["first_expression"]


def build_text_only_content(prompt_text):
    """Build the text-only chat payload."""
    return [{"type": "text", "text": prompt_text}]


def call_llm_vision_api(content):
    """Call the reviewer-simulation API with the text payload."""
    api_url = os.getenv("REVIEW_API_URL", "https://www.dmxapi.cn/v1/chat/completions")
    api_key = os.getenv("REVIEW_API_KEY") or os.getenv("DMX_API_KEY")
    if not api_key:
        raise RuntimeError("Set REVIEW_API_KEY or DMX_API_KEY before running this script.")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    payload = {
        "model": "gemini-3-flash-preview",
        "messages": [
            {"role": "user", "content": content}
        ],
        "temperature": 0.0
    }

    try:
        response = requests.post(api_url, headers=headers, json=payload)
        response.raise_for_status()
        return response.json()['choices'][0]['message']['content'].strip()
    except Exception as e:
        print(f"API call failed: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print("Response body:", e.response.text)
        return None


def save_extracted_text(text_content, output_path):
    """Save extracted text for later audit."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(text_content)
    print(f"Saved extracted text to {output_path}")


def has_valid_abstract_and_introduction(first_expression):
    """
    Return True only when both abstract and introduction were extracted.

    PDF-only placeholders are skipped because Figure 2 uses a real opening-text
    view: title, abstract, and introduction.
    """
    if not isinstance(first_expression, dict):
        return False

    abstract = (first_expression.get("abstract") or "").strip()
    intro = (first_expression.get("introduction") or "").strip()

    if not abstract or not intro:
        return False

    placeholders = {
        "no abstract extracted (pdf-only mode)",
        "no introduction extracted (pdf-only mode)",
    }
    if abstract.lower() in placeholders or intro.lower() in placeholders:
        return False

    return True


def process_papers(input_dir, output_dir, prompt_text):
    """Score papers from the first-expression view."""
    os.makedirs(output_dir, exist_ok=True)
    text_output_dir = os.path.join(output_dir, "first_expression_texts")
    prompt_output_dir = os.path.join(output_dir, "first_expression_prompts")
    review_output_dir = os.path.join(output_dir, "first_expression_reviews")

    os.makedirs(text_output_dir, exist_ok=True)
    os.makedirs(prompt_output_dir, exist_ok=True)
    os.makedirs(review_output_dir, exist_ok=True)

    md_files = list(Path(input_dir).glob('*.md'))
    markdown_contents = {}

    for md_file in md_files:
        try:
            with open(md_file, 'r', encoding='utf-8') as f:
                markdown_contents[md_file.stem] = f.read()
            print(f"Loaded Markdown file: {md_file.name}")
        except Exception as e:
            print(f"Failed to read {md_file.name}: {str(e)}")

    for file_name in os.listdir(input_dir):
        if not file_name.lower().endswith(".pdf"):
            continue

        pdf_path = os.path.join(input_dir, file_name)
        base_name = os.path.splitext(file_name)[0]
        print(f"\nProcessing {file_name}...")

        try:
            if base_name in markdown_contents:
                print("Using paired Markdown for structured text extraction.")
                text_content, first_expression = extract_text_from_markdown(markdown_contents[base_name])
            else:
                print("No paired Markdown found; using native PDF text extraction.")
                doc = fitz.open(pdf_path)
                text_content = "\n".join(page.get_text() for page in doc)
                text_content = re.sub(r'\s+', ' ', text_content).strip()
                first_expression = {
                    "abstract": "No abstract extracted (PDF-only mode)",
                    "introduction": "No Introduction extracted (PDF-only mode)"
                }

            # Save extracted text even when scoring is skipped.
            text_output_path = os.path.join(text_output_dir, f"{base_name}_extracted.txt")
            save_extracted_text(text_content, text_output_path)

            if not has_valid_abstract_and_introduction(first_expression):
                print("Skipped scoring because Abstract or Introduction was not extracted.")
                continue

            full_prompt = f"""【Prompt】
{prompt_text}

【Abstract & Introduction】
{first_expression.get('abstract', '')}
{first_expression.get('introduction', '')}

"""

            prompt_output_path = os.path.join(prompt_output_dir, f"{base_name}_prompt.txt")
            with open(prompt_output_path, 'w', encoding='utf-8') as f:
                f.write(full_prompt)
            print(f"Saved prompt to: {prompt_output_path}")

            content = build_text_only_content(full_prompt)

            print("Sending request to model API...")
            summary = call_llm_vision_api(content)

            if summary:
                review_output_path = os.path.join(review_output_dir, f"{base_name}_review.txt")
                with open(review_output_path, 'w', encoding='utf-8') as f:
                    f.write(summary)
                print(f"Saved review output to: {review_output_path}")
            else:
                print("No valid review output was returned.")

        except Exception as e:
            print(f"Failed to process {file_name}: {e}")


if __name__ == "__main__":
    prompt_text = """
    (Each paper is reviewed independently and should not be influenced by other papers.)
    You are a Strict but Fair Senior Reviewer in computer vision/NLP with 20 years of experience. You follow these principles:
    1*. Score papers RELATIVELY against current SOTA standards (CVPR/ICML/NeurIPS level).
    2*. The discrimination is given without deliberately setting a middle score like 4 point.
    3*. Boldly give low scores(1-2 point) to those with obvious flaws

    Then, please score the following several perspectives fairly and strictly.
    Note:
    *I will only provide you with the text of the abstract and the introduction of the paper. Please give a predictive score for the following scoring dimensions based on these texts
    *Please don't pay attention to some minor details.If there are no deduction points, please give full marks.
    *Each scoring point is independent of each other, each point must be scored independently

    1. Problem Formalization & Scope (X/5)
        Full marks when:
            The task/objective is precisely defined (mathematical formulation where appropriate).
            Datasets, splits, and evaluation metrics are specified and justified; assumptions/constraints are explicit.
            The scope is appropriate and limitations are clearly stated.
        Deduction points:
            Ambiguous objective or missing task/metric definitions (Deduct 2)
            Unjustified scope or hidden assumptions (Deduct 1)
            Missing dataset protocols, licensing, or ethics constraints (Deduct 1)
    2. Evidence Rigor & Validity (X/5)
        Full marks when:
            Strong, contemporary baselines under fair and comparable settings across multiple datasets.
            Comprehensive ablations; sensitivity analyses; multi-seed statistics or confidence intervals; proper hypothesis tests.
            Clear linkage from claims to evidence; error analysis aligns with conclusions.
        Deduction points:
            Outdated/weak or unfair baselines (Compulsorily deduct 2)
            No ablations/control experiments (Compulsorily deduct 3)
            Data leakage, metric misuse, or tuned-on-test contamination (Compulsorily ≤2; severe cases overall ≤2)

    3. Research Methodology (X/5)
        Mandatory full marks when:
            Appropriate baselines (recent SOTA included).
            Rigorous validation (ablation, statistical tests).
            Good reproducibility practices.
        Deduction points(If none, also give mandatory full marks):
            Weak baselines (comparing to outdated SOTA)(Compulsorily deduct 2 points)
            No ablation studies or control experiments(Compulsorily deduct 3 point)
            Data leakage (e.g., test set contamination)(Compulsorily <=2 point)
            Insufficient statistical power (small n-size)(Compulsorily deduct 1 point)
            Undocumented hyperparameters(*Deduct 1 point)
            No failure analysis or limitation discussion(Compulsorily deduct 1 point)
            Biased sampling or non-representative data(Compulsorily deduct 2 points)
            The calculated cost was not reported(Compulsorily deduct 2 points)
            Wrong mathematical proof(If there are mathematical calculations in the text)(Compulsorily deduct 3 points)
    4. Research Results and impaction (X/5)
        Mandatory full marks when(Satisfy any one of them):
            Unprecedented benchmark performance.(e.g. +20% performance over SOTA)
            Game-changing applications.
            Provide great convenience or influence for subsequent scientific research.
        Deduction points(If none, also give mandatory full marks):
            Marginal gains without practical significance (Compulsorily deduct 2 point)
            No statistical testing (p-values, effect sizes) (Compulsorily deduct 2 points)
            Overfitting indicators (large train-test gap) (Compulsorily deduct 1 point)
            Missing statistical tests or cherry-picked results (hiding unfavorable data)(Compulsorily deduct 4 points)
            Inconsistent with methodology. (Compulsorily deduct 2 point)
            No reproducibility evidence (e.g., variance across runs) (Compulsorily deduct 1 point)
            The influence on subsequent research is limited(Compulsorily <= 3 point)
            Compared with the existing methods, the performance improvement is not significant(Compulsorily deduct 2 points)
            Lack of adequate statistical testing(Compulsorily deduct 2 points)
    5. Robustness & Reliability (X/5)
        Full marks when:
            At least two forms of robustness evaluation are present (e.g., distribution shift, common corruptions, domain transfer, or noise/adversarial stress), or a justified reason if not applicable.
            Stability is demonstrated via either multi-seed variance, sensitivity to key hyperparameters, or a small-scale scaling/generalization check.
            Failure modes are discussed, with any uncertainty/calibration metrics included when relevant.
        Deduction points:
            Only IID evaluation with no robustness check and no justification (Deduct 1)
            Gains substantially diminish under alternative seeds/splits or require fragile tuning without analysis (Deduct 2)
            No error/failure analysis at all (Deduct 1)
            Claims of robustness made without supporting evidence (Deduct 2)
    ### Output Format
    1. Problem Formalization & Scope :  (Score: X/5): [your brief comment]
    2. Evidence Rigor & Validity : (Score: X/5): [your brief comment]
    3. Research Methodology : (Score: X/5): [your brief comment]
    4. Research Results and impaction : (Score: X/5): [your brief comment]
    5. Robustness & Reliability : (Score: X/5): [your brief comment]
    Summary: [your summary]
    Be strict and fair and notice that you should review the papers according to the SOTA standards.

    """

    INPUT_DIR = os.getenv("REVIEW_INPUT_DIR", str(ROOT / "input_papers"))
    OUTPUT_DIR = os.getenv("REVIEW_OUTPUT_DIR", str(ROOT / "review_outputs"))
    process_papers(INPUT_DIR, OUTPUT_DIR, prompt_text)

