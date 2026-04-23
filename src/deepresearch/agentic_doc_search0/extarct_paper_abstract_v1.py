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

# import re
# import json

def clean_abstract(abstract_text):
    if not abstract_text or abstract_text == "Abstract not found":
        return abstract_text
    
    # 1. 移除常见的非摘要内容
    # patterns_to_remove = [
    #     r'Figure \d+:.*?(?=\n|$)',  # 图表描述
    #     r'Table \d+:.*?(?=\n|$)',   # 表格描述
    #     r'∗.*?(?=\n|$)',            # 作者标记
    #     r'†.*?(?=\n|$)',            # 通讯作者标记
    #     r'arXiv:\d+\.\d+v\d+.*?(?=\n|$)',  # arXiv信息
    #     r'doi:.*?(?=\n|$)',         # DOI信息
    #     r'Correspondence:.*?(?=\n|$)',  # 通讯信息
    #     r'Project Page:.*?(?=\n|$)',    # 项目页面
    #     r'The code.*?available at.*?(?=\n|$)',  # 代码链接
    #     r'✔Success.*?✘Failure.*?(?=\n|$)',  # 符号标记
    #     r'Simulator Capability.*?(?=\n|$)',  # 表格标题
    #     r'\d+\.\d+\s+\d+\.\d+.*?(?=\n|$)',  # 数字表格
    # ]

    patterns_to_remove = [
    r'Figure \d+:.*?(?=\n|$)',  # 图表描述
    r'Table \d+:.*?(?=\n|$)',   # 表格描述
    r'∗.*?(?=\n|$)',            # 作者标记
    r'†.*?(?=\n|$)',            # 通讯作者标记
    r'arXiv:\d+\.\d+v\d+.*?(?=\n|$)',  # arXiv信息
    r'doi:.*?(?=\n|$)',         # DOI信息
    r'Correspondence:.*?(?=\n|$)',  # 通讯信息
    r'Project Page:.*?(?=\n|$)',    # 项目页面
    r'The code.*?available at.*?(?=\n|$)',  # 代码链接
    r'✔Success.*?✘Failure.*?(?=\n|$)',  # 符号标记
    r'Simulator Capability.*?(?=\n|$)',  # 表格标题
    r'\d+\.\d+\s+\d+\.\d+.*?(?=\n|$)',  # 数字表格
    
    # 新增：移除Introduction部分
    r'(?i)introduction.*?(?=\n\n|\n[A-Z]|\n\d+\.|\Z)',  # Introduction段落
    r'(?i)1\s+introduction.*?(?=\n\n|\n[A-Z]|\n\d+\.|\Z)',  # 编号的Introduction
    r'(?i)I\.\s*INTRODUCTION.*?(?=\n\n|\n[A-Z]|\n\d+\.|\Z)',  # 罗马数字Introduction
    
    # 新增：移除参考文献引用
    r'\[\d+\]',  # [1], [2], [3] 等数字引用
    r'\[\d+,\s*\d+\]',  # [1, 2] 等多个引用
    r'\[\d+-\d+\]',  # [1-5] 等范围引用
    r'\[\d+,\s*\d+,\s*\d+\]',  # [1, 2, 3] 等多个引用
    r'\[\d+\]\s*\[\d+\]',  # [1][2] 连续引用
    r'\(\d+\)',  # (1), (2) 等括号引用
    r'\(\d+,\s*\d+\)',  # (1, 2) 等多个括号引用
]

    
    cleaned_text = abstract_text
    for pattern in patterns_to_remove:
        cleaned_text = re.sub(pattern, '', cleaned_text, flags=re.MULTILINE)
    
    # 2. 移除多余的空行和空格
    cleaned_text = re.sub(r'\n\s*\n', '\n', cleaned_text)
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text)
    cleaned_text = cleaned_text.strip()
    
    # # 3. 检查是否被截断（以不完整的句子结尾）
    # if cleaned_text and not cleaned_text.endswith(('.', '!', '?', ':')):
    #     # 可能被截断，标记需要人工检查
    #     cleaned_text += " [TRUNCATED - NEEDS REVIEW]"
    
    return cleaned_text

# 批量处理
def fix_abstracts(json_file_path):
    with open(json_file_path, 'r', encoding='utf-8') as f:
        papers = json.load(f)
    
    fixed_papers = []
    issues_found = []
    
    for paper in papers:
        original_abstract = paper['abstract']
        cleaned_abstract = clean_abstract(original_abstract)
        
        paper['abstract'] = cleaned_abstract
        
        # 记录有问题的文献
        if "[TRUNCATED - NEEDS REVIEW]" in cleaned_abstract:
            issues_found.append({
                'filename': paper['filename'],
                'issue': 'truncated',
                'original_length': len(original_abstract),
                'cleaned_length': len(cleaned_abstract)
            })
        elif cleaned_abstract == "Abstract not found":
            issues_found.append({
                'filename': paper['filename'],
                'issue': 'missing',
                'original_length': len(original_abstract),
                'cleaned_length': len(cleaned_abstract)
            })
        
        fixed_papers.append(paper)
    
    return fixed_papers, issues_found

def main():
    """Main function to process all PDFs and save to JSON."""
    
    doc_dir = ASSETS_PATH / "Documents" / "Paper"
    output_json = ASSETS_PATH / "Documents" / "papers_abstracts.json"
    cleaned_output_json = ASSETS_PATH / "Documents" / "papers_abstracts_cleaned_v2.json"
    issues_report_path = ASSETS_PATH / "Documents" / "abstract_issues_report_v2.json"

    if not doc_dir.exists():
        logger.error(f"Document directory does not exist: {doc_dir}")
        return

    pdf_files = list(doc_dir.rglob("*.pdf"))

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

    # Step 1: Process PDFs (existing logic)
    for file_path in pdf_files:
        file_path_str = str(file_path.absolute())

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
            papers_data.append(paper_info)
            failed_count += 1
            logger.warning(f"Abstract not found for: {file_path.name}")

    # Save raw data first
    if save_to_json(papers_data, output_json):
        logger.info(f"Raw processing complete:")
        logger.info(f"  - Total papers: {len(papers_data)}")
        logger.info(f"  - Newly processed: {success_count + failed_count}")
        logger.info(f"  - Successful: {success_count}")
        logger.info(f"  - Failed: {failed_count}")
        logger.info(f"  - Skipped: {skipped_count}")
    else:
        logger.error("Failed to save raw JSON file")
        return

    # Step 2: Clean abstracts using your existing functions
    logger.info("Starting abstract cleaning process...")
    
    try:
        # 直接调用你的 fix_abstracts 函数
        cleaned_papers, issues_found = fix_abstracts(output_json)
        
        # Save cleaned data
        if save_to_json(cleaned_papers, cleaned_output_json):
            logger.info(f"Abstract cleaning complete:")
            logger.info(f"  - Total papers cleaned: {len(cleaned_papers)}")
            logger.info(f"  - Issues found: {len(issues_found)}")
            
            # Report issues
            if issues_found:
                logger.warning("Papers with issues found:")
                for issue in issues_found:
                    logger.warning(f"  - {issue['filename']}: {issue['issue']}")
                
                # Save issues report
                
                with open(issues_report_path, 'w', encoding='utf-8') as f:
                    json.dump(issues_found, f, ensure_ascii=False, indent=2)
                logger.info(f"Issues report saved to: {issues_report_path}")
            
            logger.info(f"Cleaned abstracts saved to: {cleaned_output_json}")
        else:
            logger.error("Failed to save cleaned JSON file")
            
    except Exception as e:
        logger.error(f"Error during abstract cleaning: {str(e)}")

# def main():
#     """Main function to process all PDFs and save to JSON."""
    
#     doc_dir = ASSETS_PATH / "Documents" / "Paper"
#     output_json = ASSETS_PATH / "Documents" / "papers_abstracts.json"

#     if not doc_dir.exists():
#         logger.error(f"Document directory does not exist: {doc_dir}")
#         return

#     pdf_files = list(doc_dir.rglob("*.pdf")) #递归查找所有pdf文件

#     if not pdf_files:
#         logger.warning(f"No PDF files found in {doc_dir}")
#         return

#     logger.info(f"Found {len(pdf_files)} PDF files to process")

#     # Load existing data to avoid reprocessing
#     existing_data = load_existing_json(output_json)
#     existing_paths = {item['path'] for item in existing_data}

#     papers_data = existing_data.copy()
#     success_count = 0
#     failed_count = 0
#     skipped_count = 0

#     for file_path in pdf_files:
#         file_path_str = str(file_path.absolute())

#         # Skip if already processed
#         if file_path_str in existing_paths:
#             logger.info(f"Skipping already processed: {file_path.name}")
#             skipped_count += 1
#             continue

#         logger.info(f"Processing: {file_path.name}")

#         paper_info = process_pdf(file_path)

#         if paper_info['abstract'] != "Abstract not found":
#             papers_data.append(paper_info)
#             success_count += 1
#             logger.info(f"Successfully processed: {file_path.name}")
#         else:
#             # Still save even if abstract not found
#             papers_data.append(paper_info)
#             failed_count += 1
#             logger.warning(f"Abstract not found for: {file_path.name}")

#     # Save all data to JSON
#     if save_to_json(papers_data, output_json):
#         logger.info(f"Processing complete:")
#         logger.info(f"  - Total papers in JSON: {len(papers_data)}")
#         logger.info(f"  - Newly processed: {success_count + failed_count}")
#         logger.info(f"  - Successful: {success_count}")
#         logger.info(f"  - Failed: {failed_count}")
#         logger.info(f"  - Skipped (already processed): {skipped_count}")
#     else:
#         logger.error("Failed to save JSON file")

if __name__ == "__main__":
    main()
