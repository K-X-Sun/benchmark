import re
import json
from pathlib import Path
from typing import Optional, Dict, List

import fitz  # PyMuPDF

from deepresearch import ASSETS_PATH
from deepresearch.utilities.logs import get_logger

logger = get_logger(__file__)

def extract_title_pymupdf(pdf_path: Path) -> Optional[str]:
    """
    Extract title from a PDF paper using PyMuPDF.

    Args:
        pdf_path: Path to the PDF file

    Returns:
        Extracted title or None if not found
    """
    doc = None
    try:
        doc = fitz.open(pdf_path)

        if len(doc) == 0:
            return None

        # First try metadata
        metadata = doc.metadata
        if metadata and metadata.get('title'):
            title = metadata['title'].strip()
            if title and len(title) > 5:
                return title

        # Extract from first page
        first_page = doc[0]
        text = first_page.get_text()

        # Get first few lines (title usually at top)
        lines = [line.strip() for line in text.split('\n') if line.strip()]

        if lines:
            # Title is usually the first substantial line
            for line in lines[:5]:  # Check first 5 lines
                # Skip if line looks like author, email, or URL
                if any(indicator in line.lower() for indicator in ['@', 'http', 'university', 'department']):
                    continue
                # Skip very short lines or single words
                if len(line) > 10 and len(line) < 300:
                    return line

        return None

    except Exception as e:
        logger.error(f"Error extracting title from {pdf_path}: {str(e)}")
        return None

    finally:
        if doc:
            doc.close()

def extract_abstract_pymupdf(pdf_path: Path) -> Optional[str]:
    """
    Extract abstract from a PDF paper using PyMuPDF.

    Args:
        pdf_path: Path to the PDF file

    Returns:
        Extracted abstract text or None if not found/error occurs
    """
    doc = None
    try:
        doc = fitz.open(pdf_path)

        if len(doc) == 0:
            logger.warning(f"PDF has no pages: {pdf_path}")
            return None

        # Check first 2 pages for abstract
        pages_to_check = min(2, len(doc))

        for page_num in range(pages_to_check):
            page = doc[page_num]
            text = page.get_text()

            if not text.strip():
                continue

            # Multiple patterns to catch different abstract formats
            patterns = [
                # Standard "Abstract" header with content until next section
                r'(?i)abstract\s*[:\-]?\s*\n\s*(.*?)(?=\n\s*\n\s*(?:[A-Z][a-z]+\s*){1,3}[:\-]|\n\s*\n\s*\d+\.?\s+[A-Z]|keywords|introduction|\Z)',
                # Abstract in brackets or parentheses
                r'(?i)abstract\s*[:\-]?\s*[\(\[]\s*(.*?)\s*[\)\]]',
                # Simpler fallback pattern
                r'(?i)abstract\s*[:\-]?\s*((?:(?!\n\n)[^\n]|\n(?!\n))+)',
            ]

            for pattern in patterns:
                match = re.search(pattern, text, re.DOTALL)
                if match:
                    abstract_text = match.group(1).strip()
                    # Filter out very short matches (likely false positives)
                    if len(abstract_text) > 50:
                        # Clean up the text
                        abstract_text = re.sub(r'\s+', ' ', abstract_text)
                        logger.info(f"Abstract extracted from {pdf_path.name} (page {page_num + 1})")
                        return abstract_text

        logger.warning(f"No abstract found in {pdf_path.name}")
        return None

    except Exception as e:
        logger.error(f"Error extracting abstract from {pdf_path}: {str(e)}")
        return None

    finally:
        if doc:
            doc.close()

def process_pdf(pdf_path: Path) -> Dict[str, str]:
    """
    Process a single PDF and extract title, path, and abstract.

    Args:
        pdf_path: Path to the PDF file

    Returns:
        Dictionary containing paper information
    """
    # title = extract_title_pymupdf(pdf_path)
    abstract = extract_abstract_pymupdf(pdf_path)

    return {
        "title": pdf_path.stem,
        "path": str(pdf_path.absolute()),
        "abstract": abstract or "Abstract not found",
        "filename": pdf_path.name
    }

def save_to_json(papers_data: List[Dict[str, str]], output_path: Path) -> bool:
    """
    Save papers data to a JSON file.

    Args:
        papers_data: List of paper dictionaries
        output_path: Path to save JSON file

    Returns:
        True if successful, False otherwise
    """
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(papers_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Data saved to {output_path}")
        return True

    except Exception as e:
        logger.error(f"Error saving JSON file: {str(e)}")
        return False

def load_existing_json(json_path: Path) -> List[Dict[str, str]]:
    """
    Load existing JSON data if it exists.

    Args:
        json_path: Path to JSON file

    Returns:
        List of existing paper data or empty list
    """
    if json_path.exists():
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Could not load existing JSON: {str(e)}")
    return []

def main():
    """Main function to process all PDFs and save to JSON."""
    
    doc_dir = ASSETS_PATH / "Documents" / "Paper"
    output_json = ASSETS_PATH / "Documents" / "papers_abstracts.json"

    if not doc_dir.exists():
        logger.error(f"Document directory does not exist: {doc_dir}")
        return

    pdf_files = list(doc_dir.rglob("*.pdf")) #递归查找所有pdf文件

    if not pdf_files:
        logger.warning(f"No PDF files found in {doc_dir}")
        return

    logger.info(f"Found {len(pdf_files)} PDF files to process")

    # Load existing data to avoid reprocessing
    existing_data = load_existing_json(output_json)
    existing_paths = {item['path'] for item in existing_data}

    papers_data = existing_data.copy()
    success_count = 0
    failed_count = 0
    skipped_count = 0

    for file_path in pdf_files:
        file_path_str = str(file_path.absolute())

        # Skip if already processed
        if file_path_str in existing_paths:
            logger.info(f"Skipping already processed: {file_path.name}")
            skipped_count += 1
            continue

        logger.info(f"Processing: {file_path.name}")

        paper_info = process_pdf(file_path)

        if paper_info['abstract'] != "Abstract not found":
            papers_data.append(paper_info)
            success_count += 1
            logger.info(f"Successfully processed: {file_path.name}")
        else:
            # Still save even if abstract not found
            papers_data.append(paper_info)
            failed_count += 1
            logger.warning(f"Abstract not found for: {file_path.name}")

    # Save all data to JSON
    if save_to_json(papers_data, output_json):
        logger.info(f"Processing complete:")
        logger.info(f"  - Total papers in JSON: {len(papers_data)}")
        logger.info(f"  - Newly processed: {success_count + failed_count}")
        logger.info(f"  - Successful: {success_count}")
        logger.info(f"  - Failed: {failed_count}")
        logger.info(f"  - Skipped (already processed): {skipped_count}")
    else:
        logger.error("Failed to save JSON file")

if __name__ == "__main__":
    main()
