from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict

from deepresearch import ASSETS_PATH
from deepresearch.utilities.logs import get_logger
from deepresearch.utilities.llm import count_tokens
from deepresearch.agentic_doc_search.text_chunker import SegmentedTextChunker

logger = get_logger(__file__)


def do_statistics_and_plot_chart(chunks_tokens: List[int], output_dir: Path) -> Dict[str, float]:
    """
    Calculate statistics and generate visualization for chunk token counts.

    Args:
        chunks_tokens: List of token counts for each chunk
        output_dir: Directory to save the plot

    Returns:
        Dictionary containing statistical metrics
    """
    if not chunks_tokens:
        logger.warning("No chunks to analyze")
        return {}

    # Calculate statistics
    stats = {
        "total_chunks": len(chunks_tokens),
        "total_tokens": sum(chunks_tokens),
        "mean_tokens": np.mean(chunks_tokens),
        "median_tokens": np.median(chunks_tokens),
        "std_tokens": np.std(chunks_tokens),
        "min_tokens": min(chunks_tokens),
        "max_tokens": max(chunks_tokens),
        "percentile_25": np.percentile(chunks_tokens, 25),
        "percentile_75": np.percentile(chunks_tokens, 75),
        "percentile_95": np.percentile(chunks_tokens, 95),
    }

    # Log statistics
    logger.info("=" * 60)
    logger.info("Chunk Token Statistics:")
    logger.info("=" * 60)
    for key, value in stats.items():
        if isinstance(value, float):
            logger.info(f"{key.replace('_', ' ').title()}: {value:.2f}")
        else:
            logger.info(f"{key.replace('_', ' ').title()}: {value}")
    logger.info("=" * 60)

    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Chunk Token Distribution Analysis', fontsize=16, fontweight='bold')

    # 1. Histogram
    axes[0, 0].hist(chunks_tokens, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
    axes[0, 0].axvline(stats['mean_tokens'], color='red', linestyle='--',
                       linewidth=2, label=f'Mean: {stats["mean_tokens"]:.0f}')
    axes[0, 0].axvline(stats['median_tokens'], color='green', linestyle='--',
                       linewidth=2, label=f'Median: {stats["median_tokens"]:.0f}')
    axes[0, 0].set_xlabel('Number of Tokens', fontsize=12)
    axes[0, 0].set_ylabel('Frequency', fontsize=12)
    axes[0, 0].set_title('Token Distribution Histogram', fontsize=13)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Box plot
    axes[0, 1].boxplot(chunks_tokens, vert=True)
    axes[0, 1].set_ylabel('Number of Tokens', fontsize=12)
    axes[0, 1].set_title('Token Distribution Box Plot', fontsize=13)
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Cumulative distribution
    sorted_tokens = np.sort(chunks_tokens)
    cumulative = np.arange(1, len(sorted_tokens) + 1) / len(sorted_tokens) * 100
    axes[1, 0].plot(sorted_tokens, cumulative, linewidth=2, color='purple')
    axes[1, 0].set_xlabel('Number of Tokens', fontsize=12)
    axes[1, 0].set_ylabel('Cumulative Percentage (%)', fontsize=12)
    axes[1, 0].set_title('Cumulative Distribution', fontsize=13)
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Statistics summary table
    axes[1, 1].axis('off')
    stats_text = [
        ['Metric', 'Value'],
        ['Total Chunks', f"{stats['total_chunks']:,}"],
        ['Total Tokens', f"{stats['total_tokens']:,}"],
        ['Mean', f"{stats['mean_tokens']:.2f}"],
        ['Median', f"{stats['median_tokens']:.2f}"],
        ['Std Dev', f"{stats['std_tokens']:.2f}"],
        ['Min', f"{stats['min_tokens']:,}"],
        ['Max', f"{stats['max_tokens']:,}"],
        ['25th %ile', f"{stats['percentile_25']:.2f}"],
        ['75th %ile', f"{stats['percentile_75']:.2f}"],
        ['95th %ile', f"{stats['percentile_95']:.2f}"],
    ]

    table = axes[1, 1].table(cellText=stats_text, cellLoc='left', loc='center',
                             colWidths=[0.5, 0.5])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    # Style the header row
    for i in range(2):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # Alternate row colors
    for i in range(1, len(stats_text)):
        for j in range(2):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')

    axes[1, 1].set_title('Summary Statistics', fontsize=13, pad=20)

    plt.tight_layout()

    # Save plot
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "chunk_token_statistics.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    logger.info(f"Chart saved to: {output_file}")

    # Optionally display the plot
    # plt.show()
    plt.close()

    return stats

if __name__ == "__main__":
    documents_folder = ASSETS_PATH / "qasper_data" / "segments" / "segmentation_results_qwen3-30b_v0.2"

    # Check if folder exists
    if not documents_folder.exists():
        logger.error(f"Documents folder not found: {documents_folder}")
        exit(1)

    logger.info(f"Processing documents from: {documents_folder}")

    # Initialize chunker and process documents
    text_chunker = SegmentedTextChunker(documents_folder)
    chunks = text_chunker.chunk_documents()

    logger.info(f"Total chunks extracted: {len(chunks)}")

    # Count tokens for each chunk
    chunks_tokens = []
    for i, chunk in enumerate(chunks):
        tokens = count_tokens(chunk["content"])
        chunks_tokens.append(tokens)

        if (i + 1) % 100 == 0:
            logger.info(f"Processed {i + 1}/{len(chunks)} chunks...")

    # Perform statistics and create visualization
    output_dir = ASSETS_PATH / "analysis_results"
    stats = do_statistics_and_plot_chart(chunks_tokens, output_dir)

    # Optionally save statistics to file
    stats_file = output_dir / "chunk_statistics.txt"
    with open(stats_file, 'w') as f:
        f.write("Chunk Token Statistics\n")
        f.write("=" * 60 + "\n")
        for key, value in stats.items():
            f.write(f"{key.replace('_', ' ').title()}: {value}\n")

    logger.info(f"Statistics saved to: {stats_file}")
    logger.info("Analysis complete!")
