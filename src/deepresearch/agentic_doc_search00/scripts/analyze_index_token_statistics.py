import os
import json
from pathlib import Path
from typing import Optional, List, Dict
from dataclasses import dataclass, asdict, field

import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

from utilities.logs import get_logger
from utilities.llm import count_tokens

matplotlib.use("Agg")

logger = get_logger(__file__)


# ===============================
# Dataclasses
# ===============================

@dataclass
class DocumentMetadata:
    title: str
    path: str


@dataclass
class ChunkIndexData:
    chunk_id: int
    index_text: str
    index_tokens: int


@dataclass
class ChunkStatistics:
    count: int
    total_index_tokens: int
    min_tokens: int
    max_tokens: int


@dataclass
class DocumentIndexData:
    index_text: str
    index_tokens: int


@dataclass
class DocumentStats:
    metadata: DocumentMetadata
    document_index: DocumentIndexData
    chunks_index: List[ChunkIndexData]
    chunks_statistics: ChunkStatistics

    @property
    def total_index_tokens(self) -> int:
        return self.document_index.index_tokens + self.chunks_statistics.total_index_tokens


@dataclass
class GlobalStatistics:
    total_documents: int = 0
    total_chunks: int = 0
    total_document_index_tokens: int = 0
    total_chunk_index_tokens: int = 0

    @property
    def total_index_tokens(self) -> int:
        return self.total_document_index_tokens + self.total_chunk_index_tokens

    @property
    def average_chunks_per_document(self) -> float:
        return round(self.total_chunks / self.total_documents, 2) if self.total_documents else 0.0

    @property
    def average_document_index_tokens_per_document(self) -> float:
        return round(self.total_document_index_tokens / self.total_documents, 2) if self.total_documents else 0.0

    @property
    def average_chunk_index_tokens_per_chunk(self) -> float:
        return round(self.total_chunk_index_tokens / self.total_chunks, 2) if self.total_chunks else 0.0


@dataclass
class CollectionStatistics:
    summary: GlobalStatistics
    documents: Dict[str, DocumentStats]

    def to_dict(self) -> Dict:
        return {
            "summary": asdict(self.summary),
            "documents": {
                doc_title: {
                    "metadata": asdict(doc.metadata),
                    "document_index": asdict(doc.document_index),
                    "chunks_index": [asdict(chunk) for chunk in doc.chunks_index],
                    "chunk_statistics": asdict(doc.chunks_statistics),
                }
                for doc_title, doc in self.documents.items()
            },
        }


# ===============================
# Core Functions
# ===============================

def load_index(index_file: Path) -> Optional[Dict]:
    try:
        with open(index_file, "r", encoding="utf-8") as f:
            index_data = json.load(f)
        doc_title = index_data.get("document_metadata", {}).get("title", index_file.stem)
        doc_path = index_data.get("document_metadata", {}).get("path")
        if not doc_path or not Path(doc_path).exists():
            logger.warning(f"Document path does not exist for {doc_title}")
            return None
        logger.info(f"  ✓ Loaded index: {doc_title}")
        return index_data
    except Exception as e:
        logger.error(f"Failed to load index {index_file}: {e}")
        return None


def get_index_files() -> List[Path]:
    index_dir = os.getenv("INDEX_DIR", "./indexes")
    return list(Path(index_dir).rglob("summary_*.json"))


def format_index_text(item: Dict, item_type: str = "document") -> str:
    if item_type == "document":
        doc_meta = item.get("document_metadata", {})
        title = doc_meta.get("title", "Unknown")
        overview = item.get("overview", "")
        key_topics = item.get("document_terminology", {}).keys()
        sample_questions = item.get("document_questions", [])[:3]
        formatted = f"{title}\n"
        if overview:
            formatted += f"Overview: {overview}\n"
        if key_topics:
            formatted += f"Key topics: {', '.join(list(key_topics)[:10])}\n"
        if sample_questions:
            formatted += f"Sample questions: {'; '.join(sample_questions)}\n"
        return formatted
    else:
        doc_title = item.get("document_title", "Unknown")
        chunk_num = item.get("chunk_id", 0) + 1
        summary = item.get("summary", "")
        return f"{doc_title} - Chunk {chunk_num}\n{summary}\n"


def _calculate_chunk_statistics(chunk_tokens: List[int]) -> ChunkStatistics:
    return ChunkStatistics(
        count=len(chunk_tokens),
        total_index_tokens=sum(chunk_tokens) if chunk_tokens else 0,
        min_tokens=min(chunk_tokens) if chunk_tokens else 0,
        max_tokens=max(chunk_tokens) if chunk_tokens else 0,
    )


def collect_document_statistics() -> CollectionStatistics:
    index_files = get_index_files()
    global_stats = GlobalStatistics()
    doc_statistics: Dict[str, DocumentStats] = {}

    for index_file in index_files:
        document = load_index(index_file)
        if not document:
            continue

        doc_title = document.get("document_metadata", {}).get("title", "Unknown")
        doc_path = document.get("document_metadata", {}).get("path", "")

        doc_index_text = format_index_text(document, "document")
        doc_index_tokens = count_tokens(doc_index_text)

        chunks_index_data, chunks_index_tokens = [], []
        for chunk in document.get("chunks", []):
            chunk["document_title"] = doc_title
            chunk["document_path"] = doc_path
            chunk_index_text = format_index_text(chunk, "chunk")
            token_count = count_tokens(chunk_index_text)
            chunks_index_tokens.append(token_count)
            chunks_index_data.append(ChunkIndexData(chunk_id=chunk.get("chunk_id", 0),
                                                   index_text=chunk_index_text,
                                                   index_tokens=token_count))

        doc_stats = DocumentStats(
            metadata=DocumentMetadata(title=doc_title, path=doc_path),
            document_index=DocumentIndexData(index_text=doc_index_text, index_tokens=doc_index_tokens),
            chunks_index=chunks_index_data,
            chunks_statistics=_calculate_chunk_statistics(chunks_index_tokens)
        )

        doc_statistics[doc_title] = doc_stats

        global_stats.total_documents += 1
        global_stats.total_chunks += doc_stats.chunks_statistics.count
        global_stats.total_document_index_tokens += doc_index_tokens
        global_stats.total_chunk_index_tokens += doc_stats.chunks_statistics.total_index_tokens

    stats = CollectionStatistics(summary=global_stats, documents=doc_statistics)

    with open("document_statistics.json", "w", encoding="utf-8") as f:
        json.dump(stats.to_dict(), f, ensure_ascii=False, indent=2)

    return stats


# ===============================
# Visualization
# ===============================

def plot_statistics(stats: CollectionStatistics):
    """Generate plots for token distribution."""
    all_chunks = []
    all_docs = []

    for doc_title, doc_stats in stats.documents.items():
        all_docs.append({
            "Document": doc_title,
            "Document_Tokens": doc_stats.document_index.index_tokens,
            "Chunks": len(doc_stats.chunks_index),
        })
        for chunk in doc_stats.chunks_index:
            all_chunks.append({
                "Document": doc_title,
                "Chunk_ID": chunk.chunk_id,
                "Tokens": chunk.index_tokens,
            })

    pd.set_option('display.precision', 2)  # show 3 decimals
    df_docs = pd.DataFrame(all_docs)
    df_chunks = pd.DataFrame(all_chunks)

    print("\n=== Document Index Token Stats ===")
    print(df_docs["Document_Tokens"].describe())

    print("\n=== Chunk Index Token Stats ===")
    print(df_chunks["Tokens"].describe())

    # --- Plot 1: Document token distribution
    plt.figure()  # Create a new figure
    sns.histplot(df_docs["Document_Tokens"], kde=True, bins=30)
    plt.title("Document Index Token Distribution")
    plt.xlabel("Tokens per Document")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig("Document Index Token Distribution.png")
    logger.info("Saved plot to Document Index Token Distribution.png")
    plt.close()  # Close the figure

    # --- Plot 2: Chunk token distribution
    plt.figure()  # Create a new figure
    sns.histplot(df_chunks["Tokens"], kde=True, bins=50)
    plt.title("Chunk Token Distribution")
    plt.xlabel("Tokens per Chunk")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig("Chunk Token Distribution.png")
    logger.info("Saved plot to Chunk Token Distribution.png")
    plt.close()  # Close the figure

    # --- Plot 3: Boxplot of chunk tokens per document
    plt.figure(figsize=(10, 5))
    sns.boxplot(x="Document", y="Tokens", data=df_chunks)
    plt.title("Chunk Token Boxplot per Document")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("Chunk Token Boxplot per Document.png")
    logger.info("Saved plot to Chunk Token Boxplot per Document.png")
    plt.close()  # Close the figure

    # --- Plot 4: CDF
    plt.figure()
    sorted_tokens = sorted(df_chunks["Tokens"])
    cdf = [i / len(sorted_tokens) for i in range(len(sorted_tokens))]
    plt.plot(sorted_tokens, cdf)
    plt.title("Cumulative Distribution of Chunk Token Counts")
    plt.xlabel("Tokens per Chunk")
    plt.ylabel("CDF")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("Cumulative Distribution of Chunk Token Counts.png")
    logger.info("Cumulative Distribution of Chunk Token Counts.png")
    plt.close()  # Close the figure

def log_statistics_summary(stats: CollectionStatistics) -> None:
    """Log a human-readable summary of statistics"""
    summary = stats.summary
    logger.info(("=== Document Collection Statistics ===\n"
                f"Total Documents: {summary.total_documents}\n"
                f"Total Chunks: {summary.total_chunks}\n"
                f"Total Document Index Tokens: {summary.total_document_index_tokens:,}\n"
                f"Total Chunk Index Tokens: {summary.total_chunk_index_tokens:,}\n"
                f"Avg Chunks/Document: {summary.average_chunks_per_document}\n"
                f"Avg Index Tokens/Document: {summary.average_document_index_tokens_per_document}\n"
                f"Avg Index Tokens/Chunk: {summary.average_chunk_index_tokens_per_chunk}"))

    logger.info("=== Per-Document Breakdown ===")
    for doc_title, doc_stats in stats.documents.items():
        document_index_tokens = doc_stats.document_index.index_tokens
        chunk_index_tokens = doc_stats.chunks_statistics.total_index_tokens
        logger.info(
            f"-- {doc_title}: "
            f"{doc_stats.chunks_statistics.count:,} chunks, "
            f"{document_index_tokens:,} document_index_tokens, "
            f"{chunk_index_tokens:,} chunk_index_tokens, "
            f"{document_index_tokens + chunk_index_tokens:,} index_tokens"
        )


# ===============================
# Main
# ===============================

if __name__ == "__main__":
    stats = collect_document_statistics()
    log_statistics_summary(stats)
    plot_statistics(stats)