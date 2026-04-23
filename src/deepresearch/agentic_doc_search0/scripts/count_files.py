import os
import json
from pathlib import Path
from typing import Union, Optional, List, Dict, Tuple

from utilities.logs import get_logger
from utilities.llm import count_tokens


logger = get_logger(__file__)


def get_pdfs_pathlib(folder_path, ):
    """Get all PDF files recursively using pathlib"""
    path = Path(folder_path)
    pdf_files = list(path.rglob("*.pdf"))
    return pdf_files


def count_document_files():
    dirs = ["../assets/Documents", "Documents2"]
    files = [x.name for d in dirs for x in get_pdfs_pathlib(d)]
    print(f"Found {len(files)} PDF files")
    print("\n".join(files))

def load_index(index_file):
    """Load document index from JSON file with caching"""
    try:
        with open(index_file, 'r', encoding='utf-8') as f:
            index_data = json.load(f)
        doc_title = index_data.get('document_metadata', {}).get('title', Path(index_file).stem)
        doc_path = index_data.get('document_metadata', {}).get('path')
        if not doc_path or not Path(doc_path).exists():
            logger.warning(f"Document path does not exist for {doc_title}")
            return None

        logger.info(f"  ✓ Loaded index: {doc_title}")
        return index_data
    except Exception as e:
        logger.error(f"Failed to load index {index_file}: {e}")
        return None


def get_index_files():
    index_dir = os.getenv("INDEX_DIR")
    path = Path(index_dir)
    index_files = list(path.rglob("summary_*.json"))
    return index_files


def collect_questions_from_indices():
    doc_questions = {}
    index_files = get_index_files()
    for index_file in index_files:
        index_data = load_index(index_file)
        if index_data:
            doc_title = index_data.get('document_metadata', {}).get('title', Path(index_file).stem)
            doc_questions[doc_title] = index_data.get("document_questions", [])
    with open("questions.json", "w", encoding="utf-8") as f:
        f.write(json.dumps(doc_questions, ensure_ascii=False, indent=2))


def format_index_text(item: Dict, item_type: str = 'document') -> str:
    """Format a single item (document or chunk) for text content used for ranking"""
    if item_type == 'document':
        doc_meta = item.get('document_metadata', {})
        title = doc_meta.get('title', 'Unknown')
        overview = item.get('overview', '')
        key_topics = item.get('document_terminology', {}).keys()
        sample_questions = item.get('document_questions', [])[:3]

        formatted = f"{title}\n"
        if overview:
            formatted += f"Overview: {overview}...\n"
        if key_topics:
            formatted += f"Key topics: {', '.join(list(key_topics)[:10])}\n"
        if sample_questions:
            formatted += f"Sample questions: {'; '.join(sample_questions)}\n"
        return formatted

    else:  # chunk
        doc_title = item.get('document_title', 'Unknown')
        chunk_num = item.get('chunk_id', 0) + 1
        summary = item.get('summary', '')
        return f"{doc_title} - Chunk {chunk_num}\n{summary}\n"


def collect_document_statistics():
    """Collect and analyze token statistics for documents and chunks"""
    index_files = get_index_files()  # Assumes this function exists

    doc_statistics = {}
    global_stats = {
        "total_documents": 0,
        "total_chunks": 0,
        "total_document_index_tokens": 0,
        "total_chunk_index_tokens": 0,
        "documents": {}
    }

    for index_file in index_files:
        document = load_index(index_file)  # Assumes this function exists
        doc_title = document.get('document_metadata', {}).get('title', 'Unknown')
        doc_path = document.get('document_metadata', {}).get('path', '')

        # Process document-level summary
        doc_index_text = format_index_text(document, item_type="document")
        doc_index_tokens = count_tokens(doc_index_text)

        # Process chunks
        chunks_index_data = []
        chunks_index_tokens = []

        for chunk in document.get('chunks', []):
            chunk_data = chunk.copy()
            chunk_data['document_title'] = doc_title
            chunk_data['document_path'] = doc_path
            chunk_data['document_metadata'] = document.get('document_metadata', {})

            chunk_index_text = format_index_text(chunk_data, item_type="chunk")
            chunk_index_tokens = count_tokens(chunk_index_text)
            chunks_index_tokens.append(chunk_index_tokens)

            chunks_index_data.append({
                "chunk_id": chunk_data.get("chunk_id"),
                "index_text": chunk_index_text,
                "index_tokens": chunk_index_tokens
            })

        # Calculate chunk-level statistics
        num_chunks = len(chunks_index_data)
        total_chunk_index_tokens = sum(chunks_index_tokens) if chunks_index_tokens else 0

        # Store document statistics
        doc_statistics[doc_title] = {
            "metadata": {
                "path": doc_path,
                "title": doc_title
            },
            "document_index": {
                "index_text": doc_index_text,
                "index_tokens": doc_index_tokens
            },
            "chunks": chunks_index_data,
            "chunk_statistics": {
                "count": num_chunks,
                "total_index_tokens": total_chunk_index_tokens,
                "min_tokens": min(chunks_index_tokens) if chunks_index_tokens else 0,
                "max_tokens": max(chunks_index_tokens) if chunks_index_tokens else 0
            }
        }

        # Update global statistics
        global_stats["total_documents"] += 1
        global_stats["total_chunks"] += num_chunks
        global_stats["total_document_index_tokens"] += doc_index_tokens
        global_stats["total_chunk_index_tokens"] += total_chunk_index_tokens
        global_stats["documents"][doc_title] = {
            "chunks": num_chunks,
            "document_index_tokens": doc_index_tokens,
            "chunk_index_tokens": total_chunk_index_tokens,
            "index_tokens": doc_index_tokens + total_chunk_index_tokens
        }

    # Calculate global averages
    if global_stats["total_documents"] > 0:
        global_stats["average_chunks_per_document"] = round(
            global_stats["total_chunks"] / global_stats["total_documents"], 2
        )
        global_stats["average_document_index_tokens_per_document"] = round(
            global_stats["total_document_index_tokens"] / global_stats["total_documents"], 2
        )
        global_stats["average_chunk_index_tokens_per_chunk"] = round(
            global_stats["total_chunk_index_tokens"] / global_stats["total_chunks"], 2
        )

    # Save results
    output = {
        "summary": global_stats,
        "documents": doc_statistics
    }

    with open("document_statistics.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    return output


def print_statistics_summary(stats: Dict) -> None:
    """Print a human-readable summary of statistics"""
    summary = stats.get("summary", {})
    print("\n=== Document Collection Statistics ===")
    print(f"Total Documents: {summary.get('total_documents')}")
    print(f"Total Chunks: {summary.get('total_chunks')}")
    print(f"Total Document Index Tokens: {summary.get('total_document_index_tokens'):,}")
    print(f"Total Chunk Index Tokens: {summary.get('total_chunk_index_tokens'):,}")
    print(f"Avg Chunks/Document: {summary.get('average_chunks_per_document')}")
    print(f"Avg Index Tokens/Document: {summary.get('average_document_index_tokens_per_document')}")
    print(f"Avg Index Tokens/Chunk: {summary.get('average_chunk_index_tokens_per_chunk')}")
    print("\n=== Per-Document Breakdown ===")

    for doc_title, doc_stats in summary.get("documents", {}).items():
        print((f"-- {doc_title}: {doc_stats['chunks']} chunks, "
               f"   {doc_stats['document_index_tokens']:,} document_index_tokens, "
               f"   {doc_stats['chunk_index_tokens']:,} chunk_index_tokens, "
               f"   {doc_stats['index_tokens']:,} index_tokens"))


if __name__ == "__main__":
    stats = collect_document_statistics()
    print_statistics_summary(stats)
