import os
import json
import matplotlib.pyplot as plt
import re
from pathlib import Path
import csv


from utilities.logs import get_logger


logger = get_logger(__file__)


def extract_number_from_folder(folder_name):
    """Extract the number from folder name like 'output_qasper_evaluator_rag_200'"""
    match = re.search(r'_(\d+)$', folder_name)
    return int(match.group(1)) if match else None

def collect_metrics(base_path='.'):
    """Collect metrics from all matching folders"""
    metrics = {}

    # Find all folders matching the pattern
    pattern = re.compile(r'output_qasper_evaluator_rag_\d+')

    for item in os.listdir(base_path):
        folder_path = os.path.join(base_path, item)

        # Check if it's a directory and matches our pattern
        if os.path.isdir(folder_path) and pattern.match(item):
            results_file = os.path.join(folder_path, 'updated_results.json')

            # Check if results.json exists
            if os.path.exists(results_file):
                try:
                    with open(results_file, 'r') as f:
                        data = json.load(f)

                    # Extract the number from folder name
                    number = extract_number_from_folder(item)

                    if number is not None:
                        metrics[number] = {
                            'Answer Score (LLM-based)': data.get('Answer Score (LLM-based)', None),
                            'Answer Score by type (LLM-based)': data.get('Answer Score by type (LLM-based)', {}),
                            'Answer F1 (Token-based)': data.get('Answer F1 (Token-based)', None),
                            'Evidence F1': data.get('Evidence F1', None)
                        }
                        logger.info(f"Loaded metrics from {item}")
                except json.JSONDecodeError:
                    logger.error(f"Error reading JSON from {results_file}")
            else:
                logger.info(f"results.json not found in {item}")

    return metrics

def plot_llm_scores(metrics):  
    """Plot Answer Score (LLM-based) metric"""  
    if not metrics:  
        logger.info("No metrics to plot!")  
        return  
  
    # Sort by the number (x-axis values)  
    sorted_items = sorted(metrics.items())  
    x_values = [item[0] for item in sorted_items]  
    y_values = [item[1]['Answer Score (LLM-based)'] for item in sorted_items]  
  
    # Save main metrics to CSV
    with open('llm_answer_scores.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Configuration Value', 'Answer Score (LLM-based)'])
        for x, y in zip(x_values, y_values):
            writer.writerow([x, y])
    logger.info("Main scores saved to 'llm_answer_scores.csv'")
  
    # Create the plot with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))  
  
    # Main plot (first subplot)
    ax1.plot(x_values, y_values, marker='o', linewidth=2, markersize=8)  
    ax1.set_xlabel('Configuration Value', fontsize=10)  
    ax1.set_ylabel('Answer Score (LLM-based)', fontsize=10)  
    ax1.set_title('Answer Score (LLM-based) vs Configuration', fontsize=12, fontweight='bold')  
    ax1.grid(True, alpha=0.3)  
    ax1.set_xticks(x_values)
    ax1.set_xticklabels(x_values, rotation=45)  
  
    # Add value labels on points  
    for x, y in zip(x_values, y_values):  
        ax1.annotate(f'{y:.3f}', (x, y), textcoords="offset points",  
                    xytext=(0,10), ha='center', fontsize=9)  
  
    # Plot by answer type (second subplot)
    # Collect scores by type  
    types = ['extractive', 'abstractive', 'boolean']  
    type_data = {t: [] for t in types}  
  
    for x in x_values:  
        for t in types:  
            score = metrics[x]['Answer Score by type (LLM-based)'].get(t, None)  
            type_data[t].append(score if score is not None else 0)  
  
    # Save scores by type to CSV
    with open('llm_answer_scores_by_type.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Configuration Value', 'Extractive', 'Abstractive', 'Boolean'])
        for i, x in enumerate(x_values):
            writer.writerow([x, type_data['extractive'][i], 
                           type_data['abstractive'][i], 
                           type_data['boolean'][i]])
    logger.info("Scores by type saved to 'llm_answer_scores_by_type.csv'")
  
    # Plot each type  
    for t in types:  
        ax2.plot(x_values, type_data[t], marker='o', label=t, linewidth=2, markersize=6)  
  
    ax2.set_xlabel('Configuration Value', fontsize=10)  
    ax2.set_ylabel('Answer Score by Type', fontsize=10)  
    ax2.set_title('Answer Score by Type (LLM-based)', fontsize=12, fontweight='bold')  
    ax2.legend()  
    ax2.grid(True, alpha=0.3)  
    ax2.set_xticks(x_values)
    ax2.set_xticklabels(x_values, rotation=45)  
  
    plt.tight_layout()  
    plt.savefig('llm_answer_scores.png', dpi=300, bbox_inches='tight')  
    logger.info("Plot saved as 'llm_answer_scores.png'")  
    plt.show()

def print_summary(metrics):
    """Print a summary table of metrics"""
    logger.info("\n" + "="*70)
    logger.info("SUMMARY OF METRICS")
    logger.info("="*70)
    logger.info(f"{'Config':<10} {'LLM Score':<12} {'Extractive':<12} {'Abstractive':<12} {'Boolean':<10}")
    logger.info("-"*70)

    for config in sorted(metrics.keys()):
        llm_score = metrics[config]['Answer Score (LLM-based)']
        by_type = metrics[config]['Answer Score by type (LLM-based)']
        extractive = by_type.get('extractive', 0)
        abstractive = by_type.get('abstractive', 0)
        boolean = by_type.get('boolean', 0)

        logger.info(f"{config:<10} {llm_score:<12.4f} {extractive:<12.4f} {abstractive:<12.4f} {boolean:<10.4f}")

    logger.info("="*70)

if __name__ == "__main__":
    # Collect metrics from current directory (or specify a path)
    base_path = '.'  # Change this to your base directory if needed

    logger.info(f"Searching for folders in: {os.path.abspath(base_path)}\n")

    metrics = collect_metrics(base_path)

    if metrics:
        logger.info(f"\nFound {len(metrics)} folders with results")
        print_summary(metrics)
        plot_llm_scores(metrics)
    else:
        logger.info("No matching folders found with results.json files")