from pathlib import Path
import os
import json
import shutil
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
from datetime import datetime
from typing import Dict, List
import sys

from deepresearch.utilities.logs import get_logger
from deepresearch.agentic_doc_search.prepare_questions import prepare_qasper_questions
from deepresearch.agentic_doc_search.qasper_evaluator import aggregate_results, save_final_results, get_answers_and_evidence

logger = get_logger(__file__)


def recalculate_best_llm_score(result_data):
    """
    Recalculate best_llm_score excluding unanswerable questions.

    Args:
        result_data: The JSON data from a single result file

    Returns:
        tuple: (new_best_llm_score, excluded_count, total_count)
    """
    llm_scores = result_data.get("llm_scores", [])

    if not llm_scores:
        return None, 0, 0

    # Filter out unanswerable questions
    valid_scores = []
    excluded_count = 0

    for score_item in llm_scores:
        # Check if this is an unanswerable question
        if (score_item.get("reference_answer") == "Unanswerable" and
            score_item.get("reference_type") == "none"):
            excluded_count += 1
            logger.debug(f"Excluding unanswerable question with score: {score_item.get('llm_score', 0)}")
        else:
            llm_score = score_item.get("llm_score")
            if llm_score is not None:
                valid_scores.append(llm_score)

    # Calculate new best_llm_score
    if valid_scores:
        new_best_llm_score = max(valid_scores)
    else:
        new_best_llm_score = 0  # or None, depending on your preference

    return new_best_llm_score, excluded_count, len(llm_scores)

def recalculate_score_and_store_json_files(updated_result_path, question_metrics, exclude_unanswerable_answers=True):
    """
    Process all JSON files, recalculate best_llm_score, and save updated files.

    Args:
        updated_result_path: Path to save updated JSON files
        question_metrics: question metrics
        exclude_unanswerable_answers:

    Returns:
        tuple: (updated_scores, processing_summary)
    """
    processing_summary = {
        'total_questions': 0,
        'score_changes': [],
        'failed_updates': [],
        'no_update': 0,
        'total_excluded_answers': 0,
    }

    # Create output directory if it doesn't exist
    updated_result_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"Processing {len(question_metrics)} question metrics for score recalculation...")

    processing_summary['total_questions'] = len(question_metrics)

    for result_data in question_metrics:
        # Store original score for comparison
        question_id = result_data["question_id"]
        file_name = f"{question_id}.json"

        original_score = result_data.get("best_llm_score")

        # Recalculate best_llm_score
        new_score, excluded_count, total_count = recalculate_best_llm_score(result_data)

        if new_score is None:
            logger.warning(f"Could not recalculate score for: {file_name}")
            processing_summary['failed_updates'].append(file_name)
        elif original_score != new_score:
            # Update the score in the data
            result_data["best_llm_score"] = new_score
            result_data["best_llm_score_recalculated"] = True
            result_data["excluded_unanswerable_count"] = excluded_count
            result_data["total_llm_scores_count"] = total_count
            result_data["recalculation_timestamp"] = datetime.now().isoformat()


            processing_summary['total_excluded_answers'] += excluded_count
            processing_summary['score_changes'].append({
                'file': file_name,
                'original_score': original_score,
                'new_score': new_score,
                'excluded_count': excluded_count
            })
        else:
            processing_summary['no_update'] += 1

        # Save updated JSON to new location
        updated_file_path = updated_result_path / file_name
        with open(updated_file_path, 'w') as f:
            json.dump(result_data, f, indent=2)

    logger.info(f"Successfully updated {len(processing_summary['score_changes'])} questions")
    logger.info(f"Total excluded answers: {processing_summary['total_excluded_answers']}")

    return processing_summary

def save_processing_summary(processing_summary, output_path):
    """Save the processing summary to a file."""
    logger.info(f"Saving processing summary to: {output_path}")
    try:
        with open(output_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("SCORE RECALCULATION SUMMARY\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*60 + "\n\n")

            f.write(f"Total questions processed: {processing_summary['total_questions']}\n")
            f.write(f"Successfully updated: {len(processing_summary['score_changes'])}\n")
            f.write(f"Failed updates: {len(processing_summary['failed_updates'])}\n")
            f.write(f"Total excluded answers: {processing_summary['total_excluded_answers']}\n")

            if processing_summary['score_changes']:
                f.write("="*60 + "\n")
                f.write("SCORE CHANGES\n")
                f.write("="*60 + "\n\n")

                for change in processing_summary['score_changes'][:50]:  # Show first 50
                    f.write(f"File: {change['file']}\n")
                    # f.write(f"  Original score: {change['original_score']:.4f if change['original_score'] is not None else 'None'}\n")
                    original_score = f"{change['original_score']:.4f}" if change['original_score'] is not None else 'None'
                    f.write(f"  Original score: {original_score}\n")
                    f.write(f"  New score: {change['new_score']:.4f}\n")
                    f.write(f"  Excluded questions: {change['excluded_count']}\n\n")

                if len(processing_summary['score_changes']) > 50:
                    f.write(f"... and {len(processing_summary['score_changes']) - 50} more changes\n\n")

            if processing_summary['failed_updates']:
                f.write("="*60 + "\n")
                f.write("FAILED UPDATES\n")
                f.write("="*60 + "\n\n")
                for failed_file in processing_summary['failed_updates']:
                    f.write(f"  - {failed_file}\n")

    except Exception as e:
        logger.error(f"Failed to save processing summary: {str(e)}")
        raise

def load_scores(question_metrics: List[Dict]):
    """Load best_llm_scores from all JSON files in the directory."""
    best_llm_scores = []
    error_questions = []
    zero_score_questions = []  # Track questions with score 0

    for result in question_metrics:
        question_id = result.get("question_id", "unknown")
        best_llm_score = result.get("best_llm_score")
        if best_llm_score is None:
            logger.warning(f"Missing best_llm_score for question: {question_id=}")
            error_questions.append(question_id)
            continue

        best_llm_scores.append(best_llm_score)

        # Track questions with score 0
        if best_llm_score == 0:
            question_text = result.get("question", "N/A")
            zero_score_questions.append({
                'question_id': question_id,
                'question': question_text,
            })


    logger.info(f"Successfully loaded {len(best_llm_scores)} llm scores")
    logger.info(f"Found {len(zero_score_questions)} questions with score 0")
    if error_questions:
        logger.warning(f"Encountered errors in {len(error_questions)} files")

    return best_llm_scores, error_questions, zero_score_questions

def calculate_statistics(scores):
    """Calculate comprehensive statistics for the scores."""
    if not scores:
        logger.error("No scores available for statistics calculation")
        return None

    logger.info("Calculating statistics...")

    stats = {
        'count': len(scores),
        'mean': np.mean(scores),
        'median': np.median(scores),
        'std_dev': np.std(scores),
        'min': np.min(scores),
        'max': np.max(scores),
        'percentile_25': np.percentile(scores, 25),
        'percentile_75': np.percentile(scores, 75),
        'percentile_10': np.percentile(scores, 10),
        'percentile_90': np.percentile(scores, 90)
    }

    logger.debug(f"Statistics calculated: mean={stats['mean']:.4f}, median={stats['median']:.4f}")

    return stats

def get_score_distribution(scores):
    """Get the distribution of scores."""
    logger.info("Calculating score distribution...")

    score_counts = Counter(scores)
    total = len(scores)

    distribution = []
    for score in sorted(score_counts.keys()):
        distribution.append({
            'score': score,
            'count': score_counts[score],
            'percentage': (score_counts[score] / total) * 100
        })

    logger.debug(f"Distribution contains {len(distribution)} unique scores")

    return distribution, score_counts

def save_statistics_to_file(stats, distribution, error_files, zero_score_questions, output_path):
    """Save statistics to a text file."""
    logger.info(f"Saving statistics to text file: {output_path}")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        with open(output_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("STATISTICS FOR best_llm_score\n")
            f.write(f"Generated: {timestamp}\n")
            f.write("="*60 + "\n\n")

            if stats:
                f.write("Basic Statistics:\n")
                f.write(f"  Count:          {stats['count']}\n")
                f.write(f"  Mean:           {stats['mean']:.4f}\n")
                f.write(f"  Median:         {stats['median']:.4f}\n")
                f.write(f"  Std Dev:        {stats['std_dev']:.4f}\n")
                f.write(f"  Min:            {stats['min']:.4f}\n")
                f.write(f"  Max:            {stats['max']:.4f}\n\n")

                f.write("Percentiles:\n")
                f.write(f"  10th:           {stats['percentile_10']:.4f}\n")
                f.write(f"  25th:           {stats['percentile_25']:.4f}\n")
                f.write(f"  75th:           {stats['percentile_75']:.4f}\n")
                f.write(f"  90th:           {stats['percentile_90']:.4f}\n\n")

                f.write("Score Distribution:\n")
                for item in distribution:
                    f.write(f"  Score {item['score']}: {item['count']:4d} ({item['percentage']:5.1f}%)\n")

            # Add zero score questions section
            if zero_score_questions:
                f.write("\n" + "="*60 + "\n")
                f.write(f"QUESTIONS NOT ANSWERED BY LLM (Score = 0): {len(zero_score_questions)}\n")
                f.write(f"Percentage: {(len(zero_score_questions)/stats['count']*100):.2f}%\n")
                f.write("="*60 + "\n\n")

                for idx, item in enumerate(zero_score_questions, 1):
                    f.write(f"{idx}. Question ID: {item['question_id']}\n")
                    f.write(f"   Question: {item['question'][:200]}{'...' if len(item['question']) > 200 else ''}\n")
                    f.write("\n")

            if error_files:
                f.write("\n" + "="*60 + "\n")
                f.write(f"ERRORS ({len(error_files)} files):\n")
                f.write("="*60 + "\n")
                for err_file in error_files:
                    f.write(f"  - {err_file}\n")

        logger.info(f"Statistics successfully saved to: {output_path}")

    except Exception as e:
        logger.error(f"Failed to save statistics to text file: {str(e)}")
        raise

def save_statistics_to_json(stats, distribution, error_files, scores, zero_score_questions, output_path):
    """Save statistics to a JSON file."""
    logger.info(f"Saving statistics to JSON file: {output_path}")

    data = {
        'timestamp': datetime.now().isoformat(),
        'statistics': stats,
        'distribution': distribution,
        'zero_score_summary': {
            'count': len(zero_score_questions),
            'percentage': (len(zero_score_questions)/stats['count']*100) if stats and stats['count'] > 0 else 0,
            'questions': zero_score_questions
        },
        'error_files': error_files,
        'raw_scores': scores
    }

    try:
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)

        logger.info(f"Statistics successfully saved to: {output_path}")

    except Exception as e:
        logger.error(f"Failed to save statistics to JSON file: {str(e)}")
        raise

def save_zero_score_questions_csv(zero_score_questions, output_path):
    """Save zero score questions to a separate CSV file for easy review."""
    logger.info(f"Saving zero score questions to CSV: {output_path}")

    try:
        import csv
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            if zero_score_questions:
                fieldnames = ['question_id', 'file', 'question']
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(zero_score_questions)

        logger.info(f"Zero score questions successfully saved to: {output_path}")
    except Exception as e:
        logger.error(f"Failed to save zero score questions to CSV: {str(e)}")
        raise

def create_plots(scores, score_counts, output_path, show_plot=False):
    """Create and save visualization plots."""
    logger.info(f"Creating visualization plots: {output_path}")

    try:
        plt.figure()  # Create a new figure
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # Subplot 1: Histogram with probability density
        logger.debug("Creating histogram plot...")
        axes[0, 0].hist(scores, bins=20, density=True, alpha=0.7, edgecolor='black', color='skyblue')
        axes[0, 0].axvline(np.mean(scores), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(scores):.2f}')
        axes[0, 0].axvline(np.median(scores), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(scores):.2f}')
        axes[0, 0].set_xlabel('Best LLM Score', fontsize=12)
        axes[0, 0].set_ylabel('Probability Density', fontsize=12)
        axes[0, 0].set_title('Probability Distribution of best_llm_score', fontsize=14, fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Subplot 2: Bar chart of frequencies
        logger.debug("Creating bar chart...")
        sorted_scores = sorted(score_counts.keys())
        frequencies = [score_counts[score]/len(scores) for score in sorted_scores]
        axes[0, 1].bar(sorted_scores, frequencies, edgecolor='black', alpha=0.7, color='lightcoral')
        axes[0, 1].set_xlabel('Best LLM Score', fontsize=12)
        axes[0, 1].set_ylabel('Probability', fontsize=12)
        axes[0, 1].set_title('Probability Mass Function of best_llm_score', fontsize=14, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3, axis='y')

        # Subplot 3: Cumulative distribution
        logger.debug("Creating cumulative distribution plot...")
        sorted_scores_array = np.sort(scores)
        cumulative = np.arange(1, len(sorted_scores_array) + 1) / len(sorted_scores_array)
        axes[1, 0].plot(sorted_scores_array, cumulative, linewidth=2, color='purple')
        axes[1, 0].set_xlabel('Best LLM Score', fontsize=12)
        axes[1, 0].set_ylabel('Cumulative Probability', fontsize=12)
        axes[1, 0].set_title('Cumulative Distribution Function', fontsize=14, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)

        # Subplot 4: Box plot
        logger.debug("Creating box plot...")
        axes[1, 1].boxplot(scores, vert=True, patch_artist=True,
                           boxprops=dict(facecolor='lightblue', alpha=0.7),
                           medianprops=dict(color='red', linewidth=2))
        axes[1, 1].set_ylabel('Best LLM Score', fontsize=12)
        axes[1, 1].set_title('Box Plot of best_llm_score', fontsize=14, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3, axis='y')

        # Add overall statistics text
        stats_text = f"n={len(scores)}, μ={np.mean(scores):.2f}, σ={np.std(scores):.2f}"
        fig.text(0.5, 0.02, stats_text, ha='center', fontsize=12, style='italic')

        plt.tight_layout(rect=[0, 0.03, 1, 1])

        # Save the plot
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot successfully saved to: {output_path}")

        # Show the plot if requested
        if show_plot:
            logger.info("Displaying plot... (close the window to continue)")
            plt.show(block=True)  # Add block=True to ensure it waits

        plt.close(fig)

    except Exception as e:
        logger.error(f"Failed to create plots: {str(e)}")
        plt.close("all")
        raise

def load_question_metrics(detailed_result_path):
    """Load best_llm_scores from all JSON files in the directory."""
    question_metrics = []

    if not detailed_result_path.exists():
        logger.error(f"Directory not found: {detailed_result_path}")
        raise FileNotFoundError(f"Directory not found: {detailed_result_path}")

    json_files = list(detailed_result_path.glob("*.json"))
    if not json_files:
        logger.error(f"No JSON files found in: {detailed_result_path}")
        raise ValueError(f"No JSON files found in: {detailed_result_path}")

    logger.info(f"Loading scores from {len(json_files)} files...")

    for file_path in json_files:
        try:
            with open(file_path, 'r') as f:
                result = json.load(f)
                question_id = result.get("question_id")
                if not question_id:
                    continue

                question_metrics.append(result)

        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error in {file_path.name}: {str(e)}")
        except Exception as e:
            logger.error(f"Error processing {file_path.name}: {str(e)}")

    logger.info(f"Successfully loaded {len(question_metrics)} scores!")
    return question_metrics

def filter_unanswerable_question_metrics(question_metrics: List[Dict], gold_answers_and_evidence):
    new_metrics = []
    for metric in question_metrics:
        question_id = metric["question_id"]
        count = gold_answers_and_evidence[question_id]["unanswerable_annotations"]
        total_count = len(gold_answers_and_evidence[question_id]["references"])
        if (count + 1) > total_count // 2:
            logger.warning(f"Skip question ({question_id=} as {count} out of {total_count} is unanswerable!")
            continue

        new_metrics.append(metric)

    return new_metrics

def process_single_folder(result_path, gold_answers_and_evidence, exclude_unanswerable_questions, exclude_unanswerable_answers, replace_question_text_with_golden):
    """Process a single result folder"""
    detailed_result_path = result_path / 'detailed_results'

    # Check if detailed_results folder exists
    if not detailed_result_path.exists():
        logger.warning(f"Skipping {result_path}: detailed_results folder not found")
        return False

    question_metrics = load_question_metrics(detailed_result_path)

    if replace_question_text_with_golden:
        for metric in question_metrics:
            question_id = metric["question_id"]
            metric["question"] = gold_answers_and_evidence[question_id]["question"]

    if not question_metrics:
        logger.warning(f"Skipping {result_path}: no question metrics found")
        return False

    if exclude_unanswerable_questions:
        question_metrics = filter_unanswerable_question_metrics(question_metrics, gold_answers_and_evidence)

    # New path for updated JSON files
    updated_result_path = result_path / 'updated_detailed_results'
    if updated_result_path.exists():
        shutil.rmtree(updated_result_path)

    # Create output directory if it doesn't exist
    result_path.mkdir(parents=True, exist_ok=True)

    logger.info("="*60)
    logger.info(f"Processing: {result_path.name}")
    logger.info("="*60)
    logger.info(f"Result path: {result_path}")
    logger.info(f"Original detailed result path: {detailed_result_path}")
    logger.info(f"Updated detailed result path: {updated_result_path}")

    try:
        # Step 1: Process and update JSON files with recalculated scores
        logger.info("\n" + "="*60)
        logger.info("STEP 1: Recalculating scores and updating JSON files")
        logger.info("="*60)

        processing_summary = recalculate_score_and_store_json_files(updated_result_path,
                                                                    question_metrics,
                                                                    exclude_unanswerable_answers)

        # Save processing summary
        processing_summary_path = result_path / 'recalculation_summary.txt'
        save_processing_summary(processing_summary, processing_summary_path)

        # Also save processing summary as JSON
        processing_summary_json_path = result_path / 'recalculation_summary.json'
        with open(processing_summary_json_path, 'w') as f:
            json.dump(processing_summary, f, indent=2)

        # Step 2: Load scores from updated files for analysis
        logger.info("\n" + "="*60)
        logger.info("STEP 2: Analyzing updated scores")
        logger.info("="*60)

        question_metrics = load_question_metrics(updated_result_path)
        best_llm_scores, error_files, zero_score_questions = load_scores(question_metrics)
        update_results = aggregate_results(question_metrics)
        updated_result_file = result_path / 'updated_results.json'
        save_final_results(updated_result_file, update_results)

        if not best_llm_scores:
            logger.error(f"No valid scores found in {result_path}!")
            return False

        # Calculate statistics
        stats = calculate_statistics(best_llm_scores)
        distribution, score_counts = get_score_distribution(best_llm_scores)

        # Save statistics to text file
        stats_txt_path = result_path / 'statistics_summary.txt'
        save_statistics_to_file(stats, distribution, error_files, zero_score_questions, stats_txt_path)

        # Save statistics to JSON file
        stats_json_path = result_path / 'statistics_summary.json'
        save_statistics_to_json(stats, distribution, error_files, best_llm_scores, zero_score_questions, stats_json_path)

        # Save zero score questions to separate CSV file
        if zero_score_questions:
            zero_score_csv_path = result_path / 'zero_score_questions.csv'
            save_zero_score_questions_csv(zero_score_questions, zero_score_csv_path)

        # Create and save plots
        plot_path = result_path / 'best_llm_score_distribution.png'
        create_plots(best_llm_scores, score_counts, plot_path)

        logger.info("="*60)
        logger.info(f"✓ Analysis complete for {result_path.name}!")
        logger.info("="*60)
        logger.info(f"Generated files:")
        logger.info(f"  - {updated_result_path} (folder with updated JSON files)")
        logger.info(f"  - {processing_summary_path}")
        logger.info(f"  - {processing_summary_json_path}")
        logger.info(f"  - {stats_txt_path}")
        logger.info(f"  - {stats_json_path}")

        if zero_score_questions:
            logger.info(f"  - {result_path / 'zero_score_questions.csv'}")
        logger.info(f"  - {plot_path}")

        return True

    except Exception as e:
        logger.exception(f"✗ Error processing {result_path}: {str(e)}")
        return False

def main():
    # Load data
    exclude_unanswerable_questions = True  # Exclude questions from statistics totally
    exclude_unanswerable_answers = True  # Exclude answers for a single questions (keep other answers for same question)
    replace_question_text_with_golden = True

    gold_data = prepare_qasper_questions(
        use_augment_question=True,
        dataset_split="test")

    if not gold_data:
        logger.error("No gold data to process!")
        exit(1)

    gold_answers_and_evidence = get_answers_and_evidence(gold_data)

    # Automatically find all matching folders
    import glob
    output_folders = [Path(p) for p in glob.glob("output_qasper_evaluator_*") if Path(p).is_dir()]
    output_folders = [Path("outputs/output_predicted_answers_segmentation_results_qwen3-30b_v0.3")]
    logger.info("="*60)
    logger.info("Starting Batch Score Analysis with Recalculation")
    logger.info("="*60)
    logger.info(f"Folders to process: {len(output_folders)}")
    for folder in output_folders:
        logger.info(f"  - {folder}")
    logger.info("="*60)

    # Track processing results
    results_summary = {
        'total_folders': len(output_folders),
        'successful': [],
        'failed': [],
        'skipped': []
    }

    # Process each folder
    for output_folder in output_folders:
        result_path = Path(output_folder)

        logger.info("\n\n" + "="*80)
        logger.info(f"Processing folder: {output_folder}")
        logger.info("="*80 + "\n")

        success = process_single_folder(
            result_path,
            gold_answers_and_evidence,
            exclude_unanswerable_questions,
            exclude_unanswerable_answers,
            replace_question_text_with_golden
        )

        if success:
            results_summary['successful'].append(str(output_folder))
        elif success is False:
            results_summary['failed'].append(str(output_folder))
        else:
            results_summary['skipped'].append(str(output_folder))

    # Print final summary
    logger.info("\n\n" + "="*80)
    logger.info("BATCH PROCESSING SUMMARY")
    logger.info("="*80)
    logger.info(f"Total folders: {results_summary['total_folders']}")
    logger.info(f"Successful: {len(results_summary['successful'])}")
    logger.info(f"Failed: {len(results_summary['failed'])}")
    logger.info(f"Skipped: {len(results_summary['skipped'])}")

    if results_summary['successful']:
        logger.info("\n✓ Successfully processed:")
        for folder in results_summary['successful']:
            logger.info(f"  - {folder}")

    if results_summary['failed']:
        logger.info("\n✗ Failed to process:")
        for folder in results_summary['failed']:
            logger.info(f"  - {folder}")

    if results_summary['skipped']:
        logger.info("\n⊘ Skipped:")
        for folder in results_summary['skipped']:
            logger.info(f"  - {folder}")

    logger.info("="*80)

    # Save batch summary
    batch_summary_path = Path('batch_processing_summary.json')
    with open(batch_summary_path, 'w') as f:
        json.dump(results_summary, f, indent=2)
    logger.info(f"\nBatch summary saved to: {batch_summary_path}")

    # Exit with appropriate code
    if results_summary['failed']:
        sys.exit(1)
    else:
        sys.exit(0)

if __name__ == "__main__":
    main()
