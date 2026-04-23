#!/usr/bin/env python3
# coding=utf-8

"""
Script to manually load and explore the Qasper dataset.
Usage: python load_qasper_manual.py
"""
import re
import json
import hashlib
import tarfile
import hashlib

import requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Optional
from tqdm.auto import tqdm

from deepresearch import ASSETS_PATH
from deepresearch.utilities.logs import get_logger
from deepresearch.utilities.llm import get_default_llm_client, remove_think_tag
from deepresearch.utilities.reader import read_text

logger = get_logger(__file__)

# Dataset URLs and file paths
URL_TRAIN_DEV = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
URL_TEST = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz"

DATA_FILES = {
    "train": "qasper-train-v0.3.json",
    "dev": "qasper-dev-v0.3.json",
    "test": "qasper-test-v0.3.json"
}


def download_file(url, output_path):
    """
    Download a file from URL to output_path.

    Args:
        url: URL to download from
        output_path: Path to save the file
    """
    logger.info(f"Downloading from {url}...")
    response = requests.get(url, stream=True)
    response.raise_for_status()

    total_size = int(response.headers.get('content-length', 0))
    block_size = 8192
    downloaded = 0

    with open(output_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=block_size):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    percent = (downloaded / total_size) * 100
                    logger.debug(f"Progress: {percent:.1f}%")

    logger.info(f"Downloaded to {output_path}")


def extract_tar_gz(tar_path, extract_to):
    """
    Extract a .tgz file.

    Args:
        tar_path: Path to the .tgz file
        extract_to: Directory to extract to
    """
    logger.info(f"Extracting {tar_path}...")
    with tarfile.open(tar_path, 'r:gz') as tar:
        tar.extractall(path=extract_to)
    logger.info(f"Extracted to {extract_to}")


def load_json_file(file_path):
    """
    Load a JSON file and return the data.

    Args:
        file_path: Path to the JSON file

    Returns:
        dict: Parsed JSON data
    """
    logger.info(f"Loading {file_path}...")
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    logger.info(f"Loaded {len(data)} papers")
    return data


def download_and_extract_qasper(data_dir='./qasper_data'):
    """
    Download and extract all Qasper dataset files.

    Args:
        data_dir: Directory to store the dataset

    Returns:
        dict: Paths to extracted JSON files
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(exist_ok=True)

    # Download train/dev archive
    train_dev_tar = data_dir / 'qasper-train-dev-v0.3.tgz'
    if not train_dev_tar.exists():
        download_file(URL_TRAIN_DEV, train_dev_tar)

    # Download test archive
    test_tar = data_dir / 'qasper-test-and-evaluator-v0.3.tgz'
    if not test_tar.exists():
        download_file(URL_TEST, test_tar)

    # Extract archives
    extract_tar_gz(train_dev_tar, data_dir)
    extract_tar_gz(test_tar, data_dir)

    # Find the JSON files
    json_paths = {}
    for split, filename in DATA_FILES.items():
        # Search for the file in the extracted directories
        found_files = list(data_dir.rglob(filename))
        if found_files:
            json_paths[split] = found_files[0]
            logger.info(f"Found {split} file: {json_paths[split]}")
        else:
            logger.warning(f"Could not find {filename}")

    return json_paths

def sanitize_filename(filename):
    """
    Sanitize filename by removing or replacing invalid characters.

    Args:
        filename: Original filename string

    Returns:
        str: Sanitized filename
    """
    # Remove or replace invalid characters for filenames
    filename = re.sub(r'[<>:"/\\|?*]', '', filename)
    # Replace multiple spaces with single space
    filename = re.sub(r'\s+', ' ', filename)
    # Trim whitespace
    filename = filename.strip()
    # Limit length to avoid filesystem issues (leaving room for extension)
    max_length = 200
    if len(filename) > max_length:
        filename = filename[:max_length]
    return filename

def get_content_hash(paper):
    """Generate a hash of the paper content to detect duplicates."""
    content = f"{paper['title']}{paper['abstract']}"
    for section in paper['full_text']:
        content += str(section['section_name'])
        content += ''.join(section['paragraphs'])
    return hashlib.md5(content.encode('utf-8')).hexdigest()


def write_paper_content(paper, output_dir, track_file='.written_papers.json'):
    """
    Write all sections of a paper (excluding Q&A) to a markdown file.
    Skips writing if the paper has already been written.

    Args:
        paper: Paper dictionary
        output_dir: Directory to save the paper content files
        track_file: JSON file to track written papers (optional)

    Returns:
        tuple: (filepath, was_written) - Path to file and whether it was newly written
    """
    # Create output directory if it doesn't exist
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load tracking data
    track_path = output_dir / track_file
    written_papers = {}
    if track_path.exists():
        with open(track_path, 'r', encoding='utf-8') as f:
            written_papers = json.load(f)

    # Generate content hash for duplicate detection
    content_hash = get_content_hash(paper)
    paper_id = paper['id']

    # Check if this paper has already been written
    if paper_id in written_papers:
        existing_hash = written_papers[paper_id].get('hash')
        existing_path = written_papers[paper_id].get('path')

        # If content is identical and file still exists, skip writing
        if existing_hash == content_hash and Path(existing_path).exists():
            logger.debug(f"Skipping '{paper['title']}' - already written")
            return existing_path, False

    # Sanitize the title for use as filename
    safe_title = sanitize_filename(paper['title'])
    if not safe_title:  # If title is empty after sanitization
        safe_title = paper_id

    # Create filename with .md extension
    filename = f"{safe_title}.md"
    filepath = output_dir / filename

    # Handle potential duplicate filenames
    counter = 1
    original_filepath = filepath
    while filepath.exists() and str(filepath) != written_papers.get(paper_id, {}).get('path'):
        filename = f"{safe_title}_{counter}.md"
        filepath = output_dir / filename
        counter += 1

    # Write content to file in markdown format
    with open(filepath, 'w', encoding='utf-8') as f:
        # Write title as H1
        f.write(f"# {paper['title']}\n\n")

        # Write abstract
        f.write("## Abstract\n\n")
        f.write(paper['abstract'] + "\n\n")

        # Write all sections
        for section in paper['full_text']:
            section_name = section['section_name']

            # Determine heading level based on section name structure
            # If section name is empty or just whitespace, skip the heading
            if section_name and section_name.strip():
                f.write(f"## {section_name}\n\n")

            # Write all paragraphs in the section
            for paragraph in section['paragraphs']:
                f.write(paragraph + "\n\n")

    # Update tracking data
    written_papers[paper_id] = {
        'path': str(filepath),
        'hash': content_hash,
        'title': paper['title']
    }

    # Save tracking data
    with open(track_path, 'w', encoding='utf-8') as f:
        json.dump(written_papers, f, indent=2)

    logger.debug(f"Written '{paper['title']}' to {filepath}")
    return str(filepath), True


def get_answers_and_evidence(papers, text_evidence_only=True):
    answers_and_evidence = {}
    for paper_data in papers:
        for qa_info in paper_data["qas"]:
            question_id = qa_info["question_id"]
            references = []
            for annotation_info in qa_info["answers"]:
                answer_info = annotation_info["answer"]
                if answer_info["unanswerable"]:
                    references.append({"answer": "Unanswerable", "evidence": [], "type": "none"})
                else:
                    if answer_info["extractive_spans"]:
                        answer = ", ".join(answer_info["extractive_spans"])
                        answer_type = "extractive"
                    elif answer_info["free_form_answer"]:
                        answer = answer_info["free_form_answer"]
                        answer_type = "abstractive"
                    elif answer_info["yes_no"]:
                        answer = "Yes"
                        answer_type = "boolean"
                    elif answer_info["yes_no"] is not None:
                        answer = "No"
                        answer_type = "boolean"
                    else:
                        raise RuntimeError(f"Annotation {answer_info['annotation_id']} does not contain an answer")
                    if text_evidence_only:
                        evidence = [text for text in answer_info["evidence"] if "FLOAT SELECTED" not in text]
                    else:
                        evidence = answer_info["evidence"]
                    references.append({"answer": answer, "evidence": evidence, "type": answer_type})
            answers_and_evidence[question_id] = references

    return answers_and_evidence


QUESTION_AUGMENT_PROMPT = """## Task
You are helping improve question clarity for a document retrieval system. Given a question and document content, rewrite the question to be unambiguous by incorporating specific technical identifiers - WITHOUT using the paper title directly.

## Guidelines:
1. **Replace vague references** like "the paper", "the model", "this approach", "the system", "the authors" with:
   - Specific method/algorithm names (e.g., "BERT", "ResNet", "Transformer")
   - Author surnames (e.g., "Vaswani et al.'s approach")
   - Dataset names (e.g., "ImageNet", "GLUE benchmark")
   - Key technical concepts (e.g., "self-attention mechanism", "contrastive learning")

2. **Add distinguishing context**:
   - Include domain-specific terminology that identifies the work
   - Use acronyms or abbreviated method names when they're well-established
   - Reference unique architectural components or innovations

3. **Quality constraints**:
   - Keep the question natural and conversational
   - Maintain the original question's intent and scope
   - Ensure the question remains searchable (avoid overly complex phrasing)
   - Use 2-4 key terms maximum to avoid over-specification

## Document Content
{document}

## Original Question
{original_question}

## Output Requirements
Return ONLY valid JSON with no additional text or markdown formatting.

Output JSON Schema:
{{
  "augmented_question": "string (the rewritten question with specific terms)",
  "key_terms_used": ["string (list of specific terms that replaced ambiguous references)"],
  "rationale": "string (brief explanation of why these terms were chosen)",
  "confidence": "high|medium|low (high: clear identifiers available, medium: some ambiguity remains, low: insufficient context)"
}}

Output (JSON only):
"""

def get_cache_path(cache_dir: str, paper_id: str, question_id: str) -> Path:
    """Get the cache file path for a paper's augmented questions."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{paper_id}_{question_id}_augmented.json"

def load_cached_augmentations(cache_path: Path) -> Dict[str, Any]:
    """Load cached augmentations if they exist."""
    if cache_path.exists():
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            logger.warning(f"Failed to load cache from {cache_path}: {e}")
    return {}

def save_augmentations_to_cache(cache_path: Path, augmentations: Dict[str, Any]):
    """Save augmentations to cache file."""
    try:
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(augmentations, f, indent=2, ensure_ascii=False)
        logger.debug(f"Saved augmentations to cache: {cache_path}")
    except IOError as e:
        logger.error(f"Failed to save cache to {cache_path}: {e}")

def augment_single_question(
    paper_id: str,
    question_id: int,
    qa: Dict[str, Any],
    document_content: str,
    llm_client: Any,
    cache_dir: str
) -> Dict[str, Any]:
    """
    Augment a single question with caching support.

    Returns:
        Dict with 'paper_id', 'question_id', 'original_qa', and 'augmented_result'
    """
    cache_path = get_cache_path(cache_dir, paper_id, question_id)
    cached_data = load_cached_augmentations(cache_path)

    # Create a unique key for this question
    qa_key = f"qa_{question_id}"
    original_question = qa.get('question', '')

    # Check if we have a cached result for this exact question
    if qa_key in cached_data and cached_data[qa_key].get('original_question') == original_question:
        return {
            'paper_id': paper_id,
            'question_id': question_id,
            'original_qa': qa,
            'augmented_result': cached_data[qa_key]['augmented_result'],
            'from_cache': True
        }

    # Make LLM call
    try:
        prompt = QUESTION_AUGMENT_PROMPT.format(
            document=document_content,
            original_question=original_question
        )

        msgs = [{"role": "user", "content": prompt}]
        result = llm_client.call(msgs)
        result = remove_think_tag(result)

        # Parse JSON result
        try:
            augmented_result = json.loads(result)
        except json.JSONDecodeError:
            # Try to extract JSON from markdown code blocks
            import re
            json_match = re.search(r'```json\s*(.*?)\s*```', result, re.DOTALL)
            if json_match:
                augmented_result = json.loads(json_match.group(1))
            else:
                augmented_result = json.loads(result)

        # Update cache
        cached_data[qa_key] = {
            'original_question': original_question,
            'augmented_result': augmented_result
        }
        save_augmentations_to_cache(cache_path, cached_data)

        return {
            'paper_id': paper_id,
            'question_id': question_id,
            'original_qa': qa,
            'augmented_result': augmented_result,
            'from_cache': False
        }

    except Exception as e:
        logger.error(f"Failed to augment question for {paper_id}, question {question_id}: {e}")
        return {
            'paper_id': paper_id,
            'question_id': question_id,
            'original_qa': qa,
            'augmented_result': None,
            'error': str(e),
            'from_cache': False
        }

def augment_questions_batch(
    papers: List[Dict[str, Any]],
    max_workers: int,
    cache_dir: str = "./cache/augmented_questions",
    limit: int = 0,
    show_progress: bool = True,
) -> List[Dict[str, Any]]:
    """
    Augment multiple questions in parallel with caching.

    Args:
        papers: List of paper dictionaries with 'id', 'file_path', and 'qas'
        cache_dir: Directory to store cached augmentations
        max_workers: Maximum number of parallel workers
        limit: Maximum number of augment for debugging
        show_progress: Whether to show progress bars

    Returns:
        List of papers with augmented questions
    """
    llm_client = get_default_llm_client()

    # Prepare all tasks
    tasks = []
    for paper_data in papers:
        paper_id = paper_data['id']
        paper_path = paper_data['file_path']

        try:
            content = read_text(paper_path)
        except Exception as e:
            logger.error(f"Failed to read content for paper {paper_id}: {e}")
            continue

        for qa in paper_data.get("qas", []):
            tasks.append({
                'paper_id': paper_id,
                'question_id': qa["question_id"],
                'qa': qa,
                'document_content': content,
                'llm_client': llm_client,
                'cache_dir': cache_dir
            })

        if limit > 0 and len(tasks) > limit:
            logger.info(f"Augment limit hit, keep first {limit} items!")
            tasks = tasks[:limit]
            break

    logger.info(f"Processing {len(tasks)} questions from {len(papers)} papers with {max_workers} workers")

    # Stats tracking
    stats = {
        'total': 0,
        'cached': 0,
        'llm_calls': 0,
        'errors': 0
    }

    # Execute in parallel with progress tracking
    results = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_task = {
            executor.submit(
                augment_single_question,
                task['paper_id'],
                task['question_id'],
                task['qa'],
                task['document_content'],
                task['llm_client'],
                task['cache_dir']
            ): task
            for task in tasks
        }

        # Create progress bar
        if show_progress:
            pbar = tqdm(
                total=len(tasks),
                desc="Augmenting questions",
                unit="question",
                ncols=100
            )

        # Collect results as they complete
        for future in as_completed(future_to_task):
            task = future_to_task[future]
            try:
                result = future.result()
                results.append(result)

                # Update stats
                stats['total'] += 1
                if result.get('from_cache', False):
                    stats['cached'] += 1
                elif result.get('error'):
                    stats['errors'] += 1
                else:
                    stats['llm_calls'] += 1

                # Update progress bar
                if show_progress:
                    pbar.set_postfix({
                        'cached': stats['cached'],
                        'llm': stats['llm_calls'],
                        'errors': stats['errors']
                    })
                    pbar.update(1)

            except Exception as e:
                stats['errors'] += 1
                logger.error(f"Task failed for paper {task['paper_id']}, "
                           f"question {task['question_id']}: {e}")
                if show_progress:
                    pbar.update(1)

        if show_progress:
            pbar.close()

    # Merge results back into papers
    results_by_paper = {}
    for result in results:
        paper_id = result['paper_id']
        if paper_id not in results_by_paper:
            results_by_paper[paper_id] = {}
        results_by_paper[paper_id][result['question_id']] = result

    # Update paper data with augmented questions
    logger.info("Merging augmented questions into paper data...")
    if show_progress:
        paper_iterator = tqdm(papers, desc="Merging results", unit="paper")
    else:
        paper_iterator = papers

    for paper_data in paper_iterator:
        paper_id = paper_data['id']
        if paper_id in results_by_paper:
            for qa in paper_data.get("qas", []):
                question_id = qa["question_id"]
                if question_id in results_by_paper[paper_id]:
                    result = results_by_paper[paper_id][question_id]
                    if result['augmented_result']:
                        qa['augmented_result'] = result['augmented_result']

    # Summary
    logger.info(f"Augmentation complete:")
    logger.info(f"  Total questions: {stats['total']}")
    logger.info(f"  From cache: {stats['cached']} ({stats['cached']/stats['total']*100:.1f}%)")
    logger.info(f"  New LLM calls: {stats['llm_calls']} ({stats['llm_calls']/stats['total']*100:.1f}%)")
    logger.info(f"  Errors: {stats['errors']} ({stats['errors']/stats['total']*100:.1f}%)")

    return papers

def load_qasper_split(
    json_path: str,
    output_dir: str,
    augment_questions: bool = True,
    max_workers: int = 5,
    show_progress: bool = True
):
    """
    Load a single split of the Qasper dataset and optionally write paper contents to files.

    Args:
        json_path: Path to the JSON file
        output_dir: Directory to save paper content files (optional)
        augment_questions: Whether to augment questions
        max_workers: Maximum parallel workers for augmentation
        show_progress: Whether to show progress bars

    Returns:
        list: List of paper dictionaries with added 'id' and 'file_path' fields
    """
    logger.info(f"Loading Qasper split from {json_path}")
    data = load_json_file(json_path)
    cache_dir = ASSETS_PATH / "cache" / "augmented_questions"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Convert from dict of papers to list of papers
    papers = []

    paper_items = data.items()
    if show_progress:
        paper_items = tqdm(paper_items, desc="Loading papers", unit="paper")

    for paper_id, paper_data in paper_items:
        paper_data['id'] = paper_id

        # Write paper content to file if output_dir is provided
        if output_dir:
            path_path, was_written = write_paper_content(paper_data, output_dir)
            if was_written:
                logger.debug(f"New file created: {path_path}")
            else:
                logger.debug(f"File already exists: {path_path}")
            paper_data['file_path'] = path_path
        papers.append(paper_data)

    logger.info(f"Loaded {len(papers)} papers")

    # Augment questions if requested
    if augment_questions:
        papers = augment_questions_batch(
            papers,
            cache_dir=cache_dir,
            max_workers=max_workers,
            show_progress=show_progress
        )

    return papers

def explore_paper(paper, verbose=True):
    """
    Print information about a single paper.

    Args:
        paper: Paper dictionary
        verbose: Whether to print detailed information
    """
    if verbose:
        logger.info("=" * 70)
        logger.info(f"Paper ID: {paper['id']}")
        logger.info("=" * 70)
        logger.info(f"Title: {paper['title']}")

        # Show content file path if available
        if 'file_path' in paper:
            logger.info(f"File path: {paper['file_path']}")

        logger.info(f"Abstract:\n{paper['abstract'][:300]}...")
        logger.info(f"Number of sections: {len(paper['full_text'])}")

        # Show section names
        logger.info("Sections:")
        for i, section in enumerate(paper['full_text'][:5]):  # First 5 sections
            logger.info(f"  {i+1}. {section['section_name']} ({len(section['paragraphs'])} paragraphs)")
        if len(paper['full_text']) > 5:
            logger.info(f"  ... and {len(paper['full_text']) - 5} more sections")

        logger.info(f"Number of questions: {len(paper['qas'])}")

        # Show first question and answer
        if paper['qas']:
            qa = paper['qas'][0]
            logger.info("Example Question:")
            logger.info(f"  Q: {qa['question']}")
            logger.info(f"  Question ID: {qa['question_id']}")
            logger.info(f"  NLP Background: {qa['nlp_background']}")
            logger.info(f"  Topic Background: {qa['topic_background']}")
            logger.info(f"  Paper Read: {qa['paper_read']}")

            if qa['answers']:
                answer = qa['answers'][0]['answer']
                logger.info(f"  Example Answer (from {qa['answers'][0]['worker_id']}):")
                logger.info(f"    - Unanswerable: {answer['unanswerable']}")
                if not answer['unanswerable']:
                    if answer['extractive_spans']:
                        logger.info(f"    - Extractive spans: {answer['extractive_spans'][:2]}")
                    if answer['yes_no'] is not None:
                        logger.info(f"    - Yes/No: {answer['yes_no']}")
                    if answer['free_form_answer']:
                        logger.info(f"    - Free form: {answer['free_form_answer'][:150]}...")
                    if answer['evidence']:
                        logger.info(f"    - Evidence sentences: {len(answer['evidence'])}")

        if paper.get('figures_and_tables'):
            logger.info(f"Figures and Tables: {len(paper['figures_and_tables'])}")


def calculate_statistics(papers, split_name=""):
    """
    Calculate and print statistics about the dataset.

    Args:
        papers: List of paper dictionaries
        split_name: Name of the dataset split
    """
    logger.info("=" * 70)
    logger.info(f"DATASET STATISTICS: {split_name}")
    logger.info("=" * 70)

    total_questions = 0
    total_answers = 0
    unanswerable_count = 0
    yes_no_count = 0
    extractive_count = 0
    free_form_count = 0

    for paper in papers:
        total_questions += len(paper['qas'])
        for qa in paper['qas']:
            total_answers += len(qa['answers'])
            for answer_obj in qa['answers']:
                answer = answer_obj['answer']
                if answer['unanswerable']:
                    unanswerable_count += 1
                else:
                    if answer['yes_no'] is not None:
                        yes_no_count += 1
                    if answer['extractive_spans']:
                        extractive_count += 1
                    if answer['free_form_answer']:
                        free_form_count += 1

    logger.info(f"Total papers: {len(papers)}")
    logger.info(f"Total questions: {total_questions}")
    logger.info(f"Total answers: {total_answers}")
    logger.info(f"Average questions per paper: {total_questions / len(papers):.2f}")
    logger.info(f"Average answers per question: {total_answers / total_questions:.2f}")
    logger.info("Answer types:")
    logger.info(f"  - Unanswerable: {unanswerable_count} ({unanswerable_count / total_answers * 100:.2f}%)")
    logger.info(f"  - Yes/No: {yes_no_count} ({yes_no_count / total_answers * 100:.2f}%)")
    logger.info(f"  - Extractive: {extractive_count} ({extractive_count / total_answers * 100:.2f}%)")
    logger.info(f"  - Free-form: {free_form_count} ({free_form_count / total_answers * 100:.2f}%)")


def load_datasets_qasper(write_content_files=True, dataset_split=None):
    """Main function to demonstrate dataset loading.

    Args:
        write_content_files: Whether to write paper contents to separate files
        dataset_split: Which split(s) to load. Options:
            - None: Load all splits (train, dev, test)
            - str: Load single split ('train', 'dev', or 'test')
            - list: Load multiple splits (['train', 'dev'], etc.)

    Returns:
        dict: Dictionary containing requested dataset splits
    """

    # Configuration for each split
    split_config = {
        'train': {'augment_questions': False},
        'dev': {'augment_questions': False},
        'test': {'augment_questions': True}
    }

    # Normalize data_split argument
    valid_splits = set(split_config.keys())

    if dataset_split is None:
        splits_to_load = valid_splits
    elif isinstance(dataset_split, str):
        if dataset_split not in valid_splits:
            raise ValueError(f"Invalid data_split: {dataset_split}. Must be one of {valid_splits}")
        splits_to_load = {dataset_split}
    elif isinstance(dataset_split, (list, tuple, set)):
        splits_to_load = set(dataset_split)
        invalid = splits_to_load - valid_splits
        if invalid:
            raise ValueError(f"Invalid data_split values: {invalid}. Must be subset of {valid_splits}")
    else:
        raise TypeError(f"data_split must be None, str, or list, got {type(dataset_split)}")

    # Set data directory
    data_dir = ASSETS_PATH / "qasper_data"

    # Download and extract the dataset
    logger.info("Step 1: Downloading and extracting Qasper dataset...")
    json_paths = download_and_extract_qasper(data_dir)

    # Load the requested splits
    logger.info("=" * 70)
    logger.info(f"Step 2: Loading splits: {', '.join(sorted(splits_to_load))}...")
    logger.info("=" * 70)

    # Set up base content directory
    content_dir = data_dir / "paper_contents" if write_content_files else None
    if write_content_files:
        logger.info(f"Writing paper contents to: {content_dir}")

    # Load each requested split
    datasets = {}
    for split_name in sorted(splits_to_load):
        # Determine content directory for this split
        split_content_dir = content_dir / split_name if write_content_files else None

        # Load the split
        datasets[split_name] = load_qasper_split(
            json_paths[split_name],
            split_content_dir,
            augment_questions=split_config[split_name]['augment_questions']
        )

        # Log results
        logger.info(f"  - {split_name.capitalize()}: {len(datasets[split_name])} papers")
        if write_content_files:
            logger.info(f"    Content written to: {split_content_dir}")

    return datasets

def main():
    """Main function to demonstrate dataset loading."""

    datasets = load_datasets_qasper(write_content_files=True)

    train_papers = datasets["train"]
    dev_papers = datasets["dev"]
    test_papers = datasets["test"]

    # Explore a sample paper
    logger.info("=" * 70)
    logger.info("Step 3: Exploring sample paper...")
    logger.info("=" * 70)
    explore_paper(train_papers[0])

    # Calculate statistics
    logger.info("=" * 70)
    logger.info("Step 4: Calculating statistics...")
    logger.info("=" * 70)
    calculate_statistics(train_papers, "train")
    calculate_statistics(dev_papers, "dev")
    calculate_statistics(test_papers, "test")
    logger.info("=" * 70)

    # Successfully loaded
    logger.info("Dataset loaded successfully!")
    logger.info("=" * 70)
    logger.info("You can now use the dataset in your code:")
    logger.info("  - dataset['train'] for training data")
    logger.info("  - dataset['dev'] for validation data")
    logger.info("  - dataset['test'] for test data")
    logger.info("Each paper dictionary now includes a 'file_path' field with the path to its content file.")


if __name__ == "__main__":
    main()
