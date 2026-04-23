"""
Script to analyze token statistics for QASPER dataset papers.
Calculates token counts for each section of papers in the test dataset.
Analyzes chunk size effectiveness for RAG system.
"""

import json
from typing import Dict, List, Tuple
import statistics

from tqdm import tqdm

from utilities.logs import get_logger
from utilities.llm import count_tokens
from load_datasets_qasper import load_datasets_qasper
from rag_qa import TextChunker

logger = get_logger(__file__)

text_chunker = TextChunker()

def calculate_paper_tokens(paper: Dict) -> Tuple[List[int], List[int]]:
    """
    Calculate token counts for each paragraph and section in a paper.

    Args:
        paper: Dictionary containing paper data with 'full_text' sections

    Returns:
        Tuple of (paragraph_tokens, section_tokens)
        - paragraph_tokens: List of token counts for each paragraph
        - section_tokens: List of token counts for each section
    """
    paper_id = paper.get('id', 'unknown')
    logger.debug(f"Starting token calculation for paper {paper_id}")

    sections = paper.get("full_text", [])
    paragraph_tokens = []
    section_tokens = []

    if not sections:
        logger.warning(f"Paper {paper_id} has no sections in full_text")
        return paragraph_tokens, section_tokens

    logger.info(f"Paper {paper_id}: Processing {len(sections)} sections")

    # Progress bar for sections
    for idx, section in enumerate(tqdm(sections, desc=f"Processing sections", unit="section", leave=False)):
        paragraphs = section.get("paragraphs", [])
        section_token_count = 0

        if not paragraphs:
            logger.debug(f"Paper {paper_id}, Section {idx}: No paragraphs found")
            section_tokens.append(0)
            continue

        # Progress bar for paragraphs (only for sections with many paragraphs)
        paragraph_iterator = tqdm(paragraphs, desc=f"  Section {idx} paragraphs", unit="para", leave=False) \
                            if len(paragraphs) > 50 else paragraphs

        for para_idx, paragraph in enumerate(paragraph_iterator):
            try:
                token_count = count_tokens(paragraph)
                paragraph_tokens.append(token_count)
                section_token_count += token_count

                # Log unusually large paragraphs
                if token_count > 1000:
                    logger.debug(
                        f"Paper {paper_id}, Section {idx}, Paragraph {para_idx}: "
                        f"Large paragraph with {token_count} tokens"
                    )
            except Exception as e:
                logger.error(
                    f"Error counting tokens for paper {paper_id}, "
                    f"Section {idx}, Paragraph {para_idx}: {e}"
                )
                paragraph_tokens.append(0)

        section_tokens.append(section_token_count)

        logger.debug(
            f"Paper {paper_id}, Section {idx}: {len(paragraphs)} paragraphs, "
            f"{section_token_count} tokens"
        )

    total_tokens = sum(section_tokens)
    logger.info(
        f"Paper {paper_id}: Total {len(paragraph_tokens)} paragraphs, "
        f"{total_tokens} tokens across {len(sections)} sections"
    )

    return paragraph_tokens, section_tokens

def simulate_actual_chunking(paragraphs: List[str], chunk_size: int) -> List[List[str]]:
    """
    Simulate the actual chunking behavior: split by '\n' and fit as many lines as possible.

    Args:
        paragraphs: List of paragraph texts
        chunk_size: Target chunk size in tokens

    Returns:
        List of chunks, where each chunk is a list of paragraph texts
    """
    chunks = []
    current_chunk = []
    current_tokens = 0

    for paragraph in paragraphs:
        para_tokens = count_tokens(paragraph)

        # Check if adding this paragraph would exceed chunk_size
        # Need to account for '\n' separator (approximately 1 token)
        separator_tokens = 1 if current_chunk else 0

        if current_tokens + separator_tokens + para_tokens <= chunk_size:
            # Fits in current chunk
            current_chunk.append(paragraph)
            current_tokens += para_tokens + separator_tokens
        else:
            # Doesn't fit, start new chunk
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = [paragraph]
            current_tokens = para_tokens

    # Add the last chunk
    if current_chunk:
        chunks.append(current_chunk)

    return chunks

def analyze_chunk_effectiveness_realistic(
    paper_paragraphs: List[List[str]],
    chunk_size: int = 400
) -> Dict:
    """
    Analyze chunk effectiveness based on actual chunking behavior.

    Args:
        paper_paragraphs: List of papers, each paper is a list of paragraph texts
        chunk_size: Target chunk size for RAG system

    Returns:
        Dictionary with chunk effectiveness metrics
    """
    logger.info(f"Starting chunk effectiveness analysis with chunk_size={chunk_size}")
    logger.info(f"Total papers to process: {len(paper_paragraphs)}")

    if not paper_paragraphs:
        logger.warning("No paper paragraphs provided")
        return {}

    total_paragraphs = 0
    total_chunks = 0
    chunk_utilizations = []
    paragraphs_split_count = 0
    paragraphs_standalone_count = 0
    paragraphs_combined_count = 0

    chunk_token_counts = []
    paragraphs_per_chunk_counts = []

    # Progress bar for processing papers
    for paper_idx, paper_paras in enumerate(tqdm(paper_paragraphs, desc="Processing papers", unit="paper")):
        if not paper_paras:
            logger.debug(f"Paper {paper_idx} has no paragraphs, skipping")
            continue

        total_paragraphs += len(paper_paras)
        logger.debug(f"Paper {paper_idx}: {len(paper_paras)} paragraphs")

        # Simulate actual chunking
        chunks = simulate_actual_chunking(paper_paras, chunk_size)
        total_chunks += len(chunks)
        logger.debug(f"Paper {paper_idx}: Generated {len(chunks)} chunks")

        # Progress bar for processing chunks (nested, only for large papers)
        chunk_iterator = tqdm(chunks, desc=f"  Analyzing chunks", unit="chunk", leave=False) \
                        if len(chunks) > 100 else chunks

        for chunk in chunk_iterator:
            # Calculate actual chunk tokens
            chunk_text = '\n'.join(chunk)
            chunk_tokens = count_tokens(chunk_text)
            chunk_token_counts.append(chunk_tokens)
            paragraphs_per_chunk_counts.append(len(chunk))

            # Calculate utilization
            utilization = chunk_tokens / chunk_size
            chunk_utilizations.append(utilization)

            # Categorize chunks
            if len(chunk) == 1:
                # Single paragraph in chunk
                para_tokens = count_tokens(chunk[0])
                if para_tokens > chunk_size:
                    # Paragraph is larger than chunk size (would need splitting in reality)
                    paragraphs_split_count += 1
                else:
                    paragraphs_standalone_count += 1
            else:
                # Multiple paragraphs combined in chunk
                paragraphs_combined_count += len(chunk)

    logger.info(f"Processing complete. Total paragraphs: {total_paragraphs}, Total chunks: {total_chunks}")

    if total_paragraphs == 0:
        logger.warning("No paragraphs found in any papers")
        return {}

    # Calculate metrics
    avg_utilization = statistics.mean(chunk_utilizations) if chunk_utilizations else 0
    avg_chunk_tokens = statistics.mean(chunk_token_counts) if chunk_token_counts else 0
    avg_paragraphs_per_chunk = statistics.mean(paragraphs_per_chunk_counts) if paragraphs_per_chunk_counts else 0

    logger.info(f"Average chunk utilization: {avg_utilization * 100:.2f}%")
    logger.info(f"Average chunk tokens: {avg_chunk_tokens:.2f}")
    logger.info(f"Average paragraphs per chunk: {avg_paragraphs_per_chunk:.2f}")

    # Calculate how many paragraphs are "split" (larger than chunk size)
    # vs combined with others
    fragmentation_rate = paragraphs_split_count / total_paragraphs if total_paragraphs > 0 else 0
    combination_rate = paragraphs_combined_count / total_paragraphs if total_paragraphs > 0 else 0
    standalone_rate = paragraphs_standalone_count / total_paragraphs if total_paragraphs > 0 else 0

    logger.info(f"Fragmentation rate: {fragmentation_rate * 100:.2f}%")
    logger.info(f"Combination rate: {combination_rate * 100:.2f}%")
    logger.info(f"Standalone rate: {standalone_rate * 100:.2f}%")

    # Optimal score: high utilization, low fragmentation, good paragraph preservation
    # Penalize both under-utilization and over-fragmentation
    optimal_score = (
        avg_utilization * 100 * 0.4 +  # Reward good utilization (40%)
        (1 - fragmentation_rate) * 100 * 0.4 +  # Reward low fragmentation (40%)
        min(combination_rate, 0.5) * 2 * 100 * 0.2  # Moderate reward for combining (20%, capped at 50%)
    )

    logger.info(f"Optimal score: {optimal_score:.2f}")

    results = {
        'chunk_size': chunk_size,
        'total_paragraphs': total_paragraphs,
        'total_chunks': total_chunks,
        'chunks_per_paragraph': total_chunks / total_paragraphs if total_paragraphs > 0 else 0,
        'avg_paragraphs_per_chunk': avg_paragraphs_per_chunk,
        'avg_chunk_tokens': avg_chunk_tokens,
        'chunk_token_distribution': {
            'mean': avg_chunk_tokens,
            'median': statistics.median(chunk_token_counts) if chunk_token_counts else 0,
            'stdev': statistics.stdev(chunk_token_counts) if len(chunk_token_counts) > 1 else 0,
            'min': min(chunk_token_counts) if chunk_token_counts else 0,
            'max': max(chunk_token_counts) if chunk_token_counts else 0,
        },
        'paragraph_distribution': {
            'split_into_multiple_chunks': {
                'count': paragraphs_split_count,
                'percentage': fragmentation_rate * 100,
            },
            'standalone_in_chunk': {
                'count': paragraphs_standalone_count,
                'percentage': standalone_rate * 100,
            },
            'combined_with_others': {
                'count': paragraphs_combined_count,
                'percentage': combination_rate * 100,
            }
        },
        'fragmentation_rate': fragmentation_rate * 100,
        'avg_chunk_utilization': avg_utilization * 100,
        'optimal_score': optimal_score
    }

    logger.info("Analysis complete")
    return results

def get_paper_paragraphs(papers: List[Dict]) -> List[List[str]]:
    """
    Extract paragraph texts from papers for realistic chunking simulation.

    Args:
        papers: List of paper dictionaries

    Returns:
        List of papers, each containing list of paragraph texts
    """
    all_paper_paragraphs = []

    for paper in papers:
        paper_paragraphs = []
        sections = paper.get("full_text", [])

        for section in sections:
            paragraphs = section.get("paragraphs", [])
            paper_paragraphs.extend(paragraphs)

        if paper_paragraphs:
            all_paper_paragraphs.append(paper_paragraphs)

    return all_paper_paragraphs

def analyze_token_statistics(test_papers: List[Dict], chunk_size: int = 400) -> Dict:
    """
    Analyze token statistics for all papers in the test dataset.

    Args:
        test_papers: List of paper dictionaries from the test dataset
        chunk_size: Target chunk size for RAG system

    Returns:
        Dictionary with comprehensive token and chunk statistics
    """
    all_paragraph_tokens = []
    all_section_tokens = []
    paper_stats = {}
    total_papers = len(test_papers)

    logger.info(f"Starting token analysis for {total_papers} papers")

    for idx, paper in enumerate(test_papers, 1):
        paper_id = paper.get("id", f"unknown_{idx}")

        try:
            paragraph_tokens, section_tokens = calculate_paper_tokens(paper)

            paper_stats[paper_id] = {
                'paragraph_tokens': paragraph_tokens,
                'section_tokens': section_tokens,
                'num_paragraphs': len(paragraph_tokens),
                'num_sections': len(section_tokens),
                'total_tokens': sum(paragraph_tokens)
            }

            all_paragraph_tokens.extend(paragraph_tokens)
            all_section_tokens.extend(section_tokens)

            logger.info(
                f"Processed paper {idx}/{total_papers} (ID: {paper_id}): "
                f"{len(section_tokens)} sections, {len(paragraph_tokens)} paragraphs, "
                f"{sum(paragraph_tokens)} total tokens"
            )

        except Exception as e:
            logger.error(
                f"Error processing paper {idx}/{total_papers} (ID: {paper_id}): {e}",
                exc_info=True
            )
            paper_stats[paper_id] = {
                'paragraph_tokens': [],
                'section_tokens': [],
                'num_paragraphs': 0,
                'num_sections': 0,
                'total_tokens': 0
            }

    # Calculate overall statistics
    overall_stats = calculate_overall_statistics(
        all_paragraph_tokens,
        all_section_tokens,
        paper_stats
    )

    # Get paper paragraphs for realistic chunking analysis
    paper_paragraphs = get_paper_paragraphs(test_papers)

    # Analyze chunk effectiveness with realistic simulation
    chunk_analysis = analyze_chunk_effectiveness_realistic(paper_paragraphs, chunk_size)

    # Compare with alternative chunk sizes
    alternative_chunk_sizes = [200, 300, 400, 500, 600, 800, 1000]
    chunk_comparisons = {}
    for size in alternative_chunk_sizes:
        chunk_comparisons[size] = analyze_chunk_effectiveness_realistic(paper_paragraphs, size)

    return {
        'paper_stats': paper_stats,
        'overall_stats': overall_stats,
        'chunk_analysis': chunk_analysis,
        'chunk_comparisons': chunk_comparisons
    }

def calculate_overall_statistics(
    paragraph_tokens: List[int],
    section_tokens: List[int],
    paper_stats: Dict
) -> Dict:
    """
    Calculate overall statistics for paragraphs and sections.

    Args:
        paragraph_tokens: List of all paragraph token counts
        section_tokens: List of all section token counts
        paper_stats: Dictionary of per-paper statistics

    Returns:
        Dictionary with overall statistics
    """
    if not paragraph_tokens:
        return {}

    # Extract paper-level token counts
    paper_token_counts = [p['total_tokens'] for p in paper_stats.values() if p['total_tokens'] > 0]
    paper_paragraph_counts = [p['num_paragraphs'] for p in paper_stats.values()]
    paper_section_counts = [p['num_sections'] for p in paper_stats.values()]

    return {
        'paragraph_statistics': {
            'total_count': len(paragraph_tokens),
            'mean': statistics.mean(paragraph_tokens),
            'median': statistics.median(paragraph_tokens),
            'stdev': statistics.stdev(paragraph_tokens) if len(paragraph_tokens) > 1 else 0,
            'min': min(paragraph_tokens),
            'max': max(paragraph_tokens),
            'percentile_25': statistics.quantiles(paragraph_tokens, n=4)[0] if len(paragraph_tokens) > 1 else 0,
            'percentile_75': statistics.quantiles(paragraph_tokens, n=4)[2] if len(paragraph_tokens) > 1 else 0,
            'percentile_90': statistics.quantiles(paragraph_tokens, n=10)[8] if len(paragraph_tokens) > 1 else 0,
            'percentile_95': statistics.quantiles(paragraph_tokens, n=20)[18] if len(paragraph_tokens) > 1 else 0,
        },
        'section_statistics': {
            'total_count': len(section_tokens),
            'mean': statistics.mean(section_tokens) if section_tokens else 0,
            'median': statistics.median(section_tokens) if section_tokens else 0,
            'stdev': statistics.stdev(section_tokens) if len(section_tokens) > 1 else 0,
            'min': min(section_tokens) if section_tokens else 0,
            'max': max(section_tokens) if section_tokens else 0,
            'percentile_25': statistics.quantiles(section_tokens, n=4)[0] if len(section_tokens) > 1 else 0,
            'percentile_75': statistics.quantiles(section_tokens, n=4)[2] if len(section_tokens) > 1 else 0,
        },
        'paper_statistics': {
            'total_papers': len(paper_stats),
            'avg_paragraphs_per_paper': statistics.mean(paper_paragraph_counts) if paper_paragraph_counts else 0,
            'avg_sections_per_paper': statistics.mean(paper_section_counts) if paper_section_counts else 0,
            'avg_tokens_per_paper': statistics.mean(paper_token_counts) if paper_token_counts else 0,
            'min_tokens_per_paper': min(paper_token_counts) if paper_token_counts else 0,
            'max_tokens_per_paper': max(paper_token_counts) if paper_token_counts else 0,
            'median_tokens_per_paper': statistics.median(paper_token_counts) if paper_token_counts else 0,
            'stdev_tokens_per_paper': statistics.stdev(paper_token_counts) if len(paper_token_counts) > 1 else 0,
        }
    }

def log_summary_statistics(analysis_results: Dict, summary_output_path: str = "chunk_token_analysis_summary.txt") -> None:
    """
    Log summary statistics for the token analysis and write to file.

    Args:
        analysis_results: Dictionary with complete analysis results
        summary_output_path: Path to save the summary text file
    """
    overall = analysis_results.get('overall_stats', {})
    chunk_analysis = analysis_results.get('chunk_analysis', {})

    para_stats = overall.get('paragraph_statistics', {})
    section_stats = overall.get('section_statistics', {})
    paper_stats = overall.get('paper_statistics', {})

    # Build the entire summary as a single string
    summary_lines = []
    summary_lines.append("=" * 80)
    summary_lines.append("QASPER TOKEN ANALYSIS SUMMARY")
    summary_lines.append("=" * 80)

    # Paper-level statistics
    summary_lines.append("\n📄 PAPER STATISTICS:")
    summary_lines.append(f"  Total papers processed: {paper_stats.get('total_papers', 0)}")
    summary_lines.append(f"  Avg paragraphs per paper: {paper_stats.get('avg_paragraphs_per_paper', 0):.2f}")
    summary_lines.append(f"  Avg sections per paper: {paper_stats.get('avg_sections_per_paper', 0):.2f}")
    summary_lines.append(f"\n  Token Statistics per Paper:")
    summary_lines.append(f"    Mean: {paper_stats.get('avg_tokens_per_paper', 0):,.2f}")
    summary_lines.append(f"    Median: {paper_stats.get('median_tokens_per_paper', 0):,.2f}")
    summary_lines.append(f"    Std deviation: {paper_stats.get('stdev_tokens_per_paper', 0):,.2f}")
    summary_lines.append(f"    Min: {paper_stats.get('min_tokens_per_paper', 0):,}")
    summary_lines.append(f"    Max: {paper_stats.get('max_tokens_per_paper', 0):,}")

    # Paragraph-level statistics
    summary_lines.append("\n📝 PARAGRAPH STATISTICS:")
    summary_lines.append(f"  Total paragraphs: {para_stats.get('total_count', 0):,}")
    summary_lines.append(f"  Mean tokens: {para_stats.get('mean', 0):.2f}")
    summary_lines.append(f"  Median tokens: {para_stats.get('median', 0):.2f}")
    summary_lines.append(f"  Std deviation: {para_stats.get('stdev', 0):.2f}")
    summary_lines.append(f"  Min tokens: {para_stats.get('min', 0)}")
    summary_lines.append(f"  Max tokens: {para_stats.get('max', 0)}")
    summary_lines.append(f"  25th percentile: {para_stats.get('percentile_25', 0):.2f}")
    summary_lines.append(f"  75th percentile: {para_stats.get('percentile_75', 0):.2f}")
    summary_lines.append(f"  90th percentile: {para_stats.get('percentile_90', 0):.2f}")
    summary_lines.append(f"  95th percentile: {para_stats.get('percentile_95', 0):.2f}")

    # Section-level statistics
    summary_lines.append("\n📋 SECTION STATISTICS:")
    summary_lines.append(f"  Total sections: {section_stats.get('total_count', 0):,}")
    summary_lines.append(f"  Mean tokens: {section_stats.get('mean', 0):.2f}")
    summary_lines.append(f"  Median tokens: {section_stats.get('median', 0):.2f}")
    summary_lines.append(f"  Std deviation: {section_stats.get('stdev', 0):.2f}")
    summary_lines.append(f"  Min tokens: {section_stats.get('min', 0)}")
    summary_lines.append(f"  Max tokens: {section_stats.get('max', 0)}")

    # Chunk analysis (updated for realistic chunking)
    summary_lines.append("\n🔍 REALISTIC CHUNK ANALYSIS (400 tokens):")
    summary_lines.append(f"  Total paragraphs: {chunk_analysis.get('total_paragraphs', 0):,}")
    summary_lines.append(f"  Total chunks created: {chunk_analysis.get('total_chunks', 0):,}")
    summary_lines.append(f"  Chunks per paragraph ratio: {chunk_analysis.get('chunks_per_paragraph', 0):.2f}")
    summary_lines.append(f"  Avg paragraphs per chunk: {chunk_analysis.get('avg_paragraphs_per_chunk', 0):.2f}")
    summary_lines.append(f"  Avg tokens per chunk: {chunk_analysis.get('avg_chunk_tokens', 0):.2f}")

    chunk_dist = chunk_analysis.get('chunk_token_distribution', {})
    summary_lines.append(f"\n  Chunk Token Distribution:")
    summary_lines.append(f"    Mean: {chunk_dist.get('mean', 0):.2f}")
    summary_lines.append(f"    Median: {chunk_dist.get('median', 0):.2f}")
    summary_lines.append(f"    Std Dev: {chunk_dist.get('stdev', 0):.2f}")
    summary_lines.append(f"    Min: {chunk_dist.get('min', 0):.2f}")
    summary_lines.append(f"    Max: {chunk_dist.get('max', 0):.2f}")

    para_dist = chunk_analysis.get('paragraph_distribution', {})

    split = para_dist.get('split_into_multiple_chunks', {})
    summary_lines.append(f"\n  Paragraphs requiring split (>chunk_size):")
    summary_lines.append(f"    Count: {split.get('count', 0):,} ({split.get('percentage', 0):.1f}%)")

    standalone = para_dist.get('standalone_in_chunk', {})
    summary_lines.append(f"\n  Paragraphs standalone in chunk:")
    summary_lines.append(f"    Count: {standalone.get('count', 0):,} ({standalone.get('percentage', 0):.1f}%)")

    combined = para_dist.get('combined_with_others', {})
    summary_lines.append(f"\n  Paragraphs combined with others:")
    summary_lines.append(f"    Count: {combined.get('count', 0):,} ({combined.get('percentage', 0):.1f}%)")

    summary_lines.append(f"\n  📊 Key Metrics:")
    summary_lines.append(f"    Fragmentation rate: {chunk_analysis.get('fragmentation_rate', 0):.2f}%")
    summary_lines.append(f"    Avg chunk utilization: {chunk_analysis.get('avg_chunk_utilization', 0):.2f}%")
    summary_lines.append(f"    Optimal score: {chunk_analysis.get('optimal_score', 0):.2f}")

    # Compare chunk sizes
    summary_lines.append("\n📊 CHUNK SIZE COMPARISON:")
    summary_lines.append(f"  {'Size':<8} {'Score':<10} {'Frag%':<10} {'Util%':<10} {'Ch/Para':<10} {'Para/Ch':<10} {'AvgTok'}")
    summary_lines.append(f"  {'-'*8} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*7}")

    comparisons = analysis_results.get('chunk_comparisons', {})
    for size in sorted(comparisons.keys()):
        comp = comparisons[size]
        summary_lines.append(
            f"  {size:<8} "
            f"{comp.get('optimal_score', 0):>9.2f} "
            f"{comp.get('fragmentation_rate', 0):>9.2f} "
            f"{comp.get('avg_chunk_utilization', 0):>9.2f} "
            f"{comp.get('chunks_per_paragraph', 0):>9.2f} "
            f"{comp.get('avg_paragraphs_per_chunk', 0):>9.2f} "
            f"{comp.get('avg_chunk_tokens', 0):>7.1f}"
        )

    # Find best chunk size
    if comparisons:
        best_size = max(comparisons.items(), key=lambda x: x[1].get('optimal_score', 0))
        summary_lines.append(f"\n  ✨ Best chunk size: {best_size[0]} tokens (score: {best_size[1].get('optimal_score', 0):.2f})")

        # Add interpretation
        summary_lines.append("\n💡 RECOMMENDATIONS:")
        current_chunk = 400
        best_chunk = best_size[0]

        if best_chunk == current_chunk:
            summary_lines.append(f"  ✅ Your current chunk size ({current_chunk} tokens) is optimal!")
        else:
            score_diff = best_size[1].get('optimal_score', 0) - comparisons.get(current_chunk, {}).get('optimal_score', 0)
            summary_lines.append(f"  ⚠️  Consider changing chunk size from {current_chunk} to {best_chunk} tokens")
            summary_lines.append(f"     Expected improvement: {score_diff:.2f} points")

        # Add specific recommendations based on metrics
        current_frag = chunk_analysis.get('fragmentation_rate', 0)
        current_util = chunk_analysis.get('avg_chunk_utilization', 0)
        avg_para_per_chunk = chunk_analysis.get('avg_paragraphs_per_chunk', 0)

        if current_frag > 30:
            summary_lines.append(f"  📌 High fragmentation ({current_frag:.1f}%) - Many paragraphs split across chunks")
            summary_lines.append(f"     → Consider increasing chunk size to preserve paragraph boundaries")
        elif current_util < 70:
            summary_lines.append(f"  📌 Low utilization ({current_util:.1f}%) - Chunks not well filled")
            summary_lines.append(f"     → Consider decreasing chunk size for better packing")
        else:
            summary_lines.append(f"  📌 Good balance: {current_frag:.1f}% fragmentation, {current_util:.1f}% utilization")

        if avg_para_per_chunk < 1.5:
            summary_lines.append(f"  📌 Most chunks contain single paragraphs ({avg_para_per_chunk:.2f} para/chunk)")
            summary_lines.append(f"     → Chunk size aligns well with paragraph boundaries")
        elif avg_para_per_chunk > 5:
            summary_lines.append(f"  📌 Many paragraphs per chunk ({avg_para_per_chunk:.2f} para/chunk)")
            summary_lines.append(f"     → Consider if context boundaries are preserved")

    summary_lines.append("\n" + "=" * 80)

    # Join all lines into a single string
    summary_text = "\n".join(summary_lines)

    # Log the entire summary in a single call
    logger.info(f"\n{summary_text}")

    # Write summary to file
    try:
        with open(summary_output_path, 'w', encoding='utf-8') as f:
            f.write(summary_text)
        logger.info(f"Summary written to {summary_output_path}")
    except Exception as e:
        logger.error(f"Failed to write summary to {summary_output_path}: {e}", exc_info=True)

def save_token_statistics(analysis_results: Dict, output_path: str = "token_stats.json") -> None:
    """
    Save token statistics to a JSON file.

    Args:
        analysis_results: Dictionary with complete analysis results
        output_path: Path to save the JSON file
    """
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(analysis_results, f, indent=2, ensure_ascii=False)
        logger.info(f"Token statistics saved to {output_path}")
    except Exception as e:
        logger.error(f"Failed to save token statistics to {output_path}: {e}", exc_info=True)

def main():
    """Main execution function for token statistics analysis."""
    logger.info("Starting QASPER token statistics analysis")

    try:
        # Load datasets
        logger.info("Loading QASPER datasets")
        datasets = load_datasets_qasper()
        test_papers = datasets.get("test", [])

        if not test_papers:
            logger.warning("No test papers found in dataset")
            return

        # Analyze token statistics with chunk size of 400
        analysis_results = analyze_token_statistics(test_papers, chunk_size=400)

        # Log summary
        log_summary_statistics(analysis_results)

        # Save results
        save_token_statistics(analysis_results)

        logger.info("Token statistics analysis completed successfully")

    except Exception as e:
        logger.error(f"Fatal error in main execution: {e}", exc_info=True)
        raise

if __name__ == "__main__":
    main()
