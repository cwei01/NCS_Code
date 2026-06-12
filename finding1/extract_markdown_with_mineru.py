import os
import requests
import time
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
API_BASE_URL = 'https://mineru.net/api/v4'
TOKEN = os.getenv("MINERU_TOKEN")
if not TOKEN:
    raise RuntimeError("Set MINERU_TOKEN before running this script.")
if not TOKEN.lower().startswith("bearer "):
    TOKEN = "Bearer " + TOKEN
INPUT_DIR = os.getenv("MINERU_INPUT_DIR", os.path.join(ROOT, "input_pdfs"))
OUTPUT_DIR = os.getenv("MINERU_OUTPUT_DIR", os.path.join(ROOT, "mineru_outputs"))
MARKDOWN_DIR = os.getenv("MINERU_MARKDOWN_DIR", INPUT_DIR)
MAX_FILES_PER_REQUEST = 200

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MARKDOWN_DIR, exist_ok=True)

headers = {
    'Content-Type': 'application/json',
    "Authorization": TOKEN
}


def get_pdf_files(directory):
    """Return all PDF files from a directory."""
    pdf_files = []
    for file in os.listdir(directory):
        if file.lower().endswith('.pdf'):
            pdf_files.append(os.path.join(directory, file))
    return pdf_files


def batch_upload_files(file_paths):
    """Upload PDF files to MinerU and return the batch id."""
    files_data = [{
        "name": os.path.basename(file_path),
        "is_ocr": True,
        "data_id": f"id_{i}"
    } for i, file_path in enumerate(file_paths)]

    data = {
        "enable_formula": True,
        "language": "en",
        "enable_table": True,
        "files": files_data
    }

    apply_url = f"{API_BASE_URL}/file-urls/batch"
    response = requests.post(apply_url, headers=headers, json=data)

    if response.status_code != 200:
        print(f"Failed to request upload URLs: {response.status_code}, {response.text}")
        return None

    result = response.json()
    if result.get("code") != 0:
        print(f"Failed to request upload URLs: {result.get('msg', 'unknown error')}")
        return None

    batch_id = result["data"]["batch_id"]
    file_urls = result["data"]["file_urls"]

    print(f"Received upload URLs, batch_id: {batch_id}")

    for i, (file_path, upload_url) in enumerate(zip(file_paths, file_urls)):
        try:
            with open(file_path, 'rb') as f:
                res_upload = requests.put(upload_url, data=f)
                if res_upload.status_code == 200:
                    print(f"Uploaded {os.path.basename(file_path)}")
                else:
                    print(
                        f"Failed to upload {os.path.basename(file_path)}: "
                        f"{res_upload.status_code} {res_upload.text}"
                    )
                    return None
        except Exception as e:
            print(f"Error while uploading {os.path.basename(file_path)}: {str(e)}")
            return None

    return batch_id


def check_extract_results(batch_id):
    """
    Poll MinerU until each file is either done or failed.

    A partially failed batch returns both successful and failed items so that
    successful Markdown files can still be downloaded.
    """
    result_url = f"{API_BASE_URL}/extract-results/batch/{batch_id}"

    while True:
        response = requests.get(result_url, headers=headers)
        if response.status_code != 200:
            print(f"Failed to fetch extraction results: {response.status_code}")
            return None

        result = response.json()
        if result.get("code") != 0:
            print(f"Failed to fetch extraction results: {result.get('msg', 'unknown error')}")
            return None

        data = result["data"]
        all_done_or_failed = True
        done_items = []
        failed_items = []

        for item in data.get("extract_result", []):
            state = item.get("state")
            fname = item.get("file_name", "unknown")
            if state == "done":
                print(f"Finished extracting {fname}")
                done_items.append(item)
            elif state == "failed":
                print(f"Extraction failed for {fname}: {item.get('err_msg', 'unknown error')}")
                failed_items.append(item)
            else:
                progress = item.get("extract_progress", {})
                print(
                    f"Extracting {fname}: "
                    f"{progress.get('extracted_pages', 0)}/{progress.get('total_pages', '?')} pages"
                )
                all_done_or_failed = False

        if all_done_or_failed:
            return {"done": done_items, "failed": failed_items}

        time.sleep(10)


def download_results(extract_items):
    """Download result ZIP files and extract the first Markdown file from each."""
    for result in extract_items:
        if result.get("state") == "done" and "full_zip_url" in result:
            zip_url = result["full_zip_url"]
            original_filename = os.path.basename(result.get("file_name", "unknown.pdf"))
            zip_filename = os.path.join(OUTPUT_DIR, f"{os.path.splitext(original_filename)[0]}.zip")
            md_filename = os.path.join(MARKDOWN_DIR, f"{os.path.splitext(original_filename)[0]}.md")

            try:
                print(f"Downloading extraction result for {original_filename}...")
                response = requests.get(zip_url, stream=True, timeout=120)
                if response.status_code == 200:
                    with open(zip_filename, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=1024 * 512):
                            if chunk:
                                f.write(chunk)
                    print(f"Saved ZIP: {zip_filename}")
                else:
                    print(f"Failed to download result file: {response.status_code} {response.text}")
                    continue

                print(f"Extracting Markdown from {zip_filename}...")
                with zipfile.ZipFile(zip_filename, 'r') as zip_ref:
                    md_files_in_zip = [f for f in zip_ref.namelist() if f.lower().endswith('.md')]

                    if md_files_in_zip:
                        md_file_in_zip = md_files_in_zip[0]
                        with zip_ref.open(md_file_in_zip) as source, open(md_filename, 'wb') as target:
                            target.write(source.read())
                        print(f"Saved Markdown file: {md_filename}")
                    else:
                        print(f"Warning: no Markdown file found in {zip_filename}")

            except Exception as e:
                print(f"Error while handling {original_filename}: {str(e)}")


def filter_already_processed(file_paths):
    """Filter out PDFs that already have a matching Markdown file."""
    filtered = []
    for pdf_path in file_paths:
        base = os.path.splitext(os.path.basename(pdf_path))[0]
        md_path = os.path.join(MARKDOWN_DIR, f"{base}.md")
        if os.path.exists(md_path):
            print(f"Markdown already exists, skipping: {md_path}")
            continue
        filtered.append(pdf_path)
    return filtered


def retry_failed_once(failed_items):
    """
    Retry failed files once as a new MinerU batch.

    Returns the filenames that remain failed after the retry.
    """
    if not failed_items:
        return []

    failed_names = [os.path.basename(item.get("file_name", "")) for item in failed_items if item.get("file_name")]
    retry_pdf_paths = []
    for name in failed_names:
        pdf_path = os.path.join(INPUT_DIR, name)
        if os.path.exists(pdf_path):
            retry_pdf_paths.append(pdf_path)
        else:
            print(f"Original PDF not found for retry: {pdf_path}")

    retry_pdf_paths = filter_already_processed(retry_pdf_paths)
    if not retry_pdf_paths:
        print("Retry list is empty; all files may already be processed or missing.")
        return []

    print(f"Retrying {len(retry_pdf_paths)} failed files as one batch.")

    batch_id = batch_upload_files(retry_pdf_paths)
    if not batch_id:
        print("Retry batch upload failed.")
        return failed_names

    res = check_extract_results(batch_id)
    if not res:
        print("Failed to fetch retry batch extraction results.")
        return failed_names

    done_items = res.get("done", [])
    failed_items2 = res.get("failed", [])

    if done_items:
        download_results(done_items)

    still_failed = [os.path.basename(it.get("file_name", "")) for it in failed_items2 if it.get("file_name")]
    return still_failed


def main():
    pdf_files = get_pdf_files(INPUT_DIR)
    if not pdf_files:
        print(f"No PDF files found in {INPUT_DIR}")
        return

    filtered_pdf_files = filter_already_processed(pdf_files)
    if not filtered_pdf_files:
        print("All PDF files already have Markdown outputs.")
        return

    print(f"Found {len(filtered_pdf_files)} PDF files")

    for i in range(0, len(filtered_pdf_files), MAX_FILES_PER_REQUEST):
        batch_files = filtered_pdf_files[i:i + MAX_FILES_PER_REQUEST]
        print(f"\nProcessing batch {i // MAX_FILES_PER_REQUEST + 1}: {len(batch_files)} files")

        batch_id = batch_upload_files(batch_files)
        if not batch_id:
            continue

        extract_result = check_extract_results(batch_id)
        if not extract_result:
            continue

        done_items = extract_result.get("done", [])
        failed_items = extract_result.get("failed", [])

        if done_items:
            download_results(done_items)

        still_failed = []
        round_max = 2
        if failed_items:
            wait_seconds = 20
            for round_idx in range(1, round_max + 1):
                print(
                    f"\nRetry round {round_idx}/{round_max} for failed files "
                    f"after a {wait_seconds}s wait..."
                )
                time.sleep(wait_seconds)
                still_failed = retry_failed_once(failed_items)
                if not still_failed:
                    print("All failed files succeeded during retry.")
                    break
                else:
                    print(f"Files still failed: {len(still_failed)}")
                    failed_items = [{"file_name": name} for name in still_failed]

            if still_failed:
                print("\nFiles still failed after retries:")
                for name in still_failed:
                    print(f"- {name}")


if __name__ == "__main__":
    main()
