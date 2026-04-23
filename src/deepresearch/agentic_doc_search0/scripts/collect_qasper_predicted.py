# {'question_id': str, 'predicted_answer': str, 'predicted_evidence': List[str]}

import json
import os
from pathlib import Path
from typing import List, Dict

from deepresearch import ROOT_PATH
from deepresearch.utilities.logs import get_logger


logger = get_logger(__file__)

def extract_data_from_json(json_file_path: str) -> Dict:
    """
    Extract required fields from a single JSON file.

    Args:
        json_file_path: Path to the JSON file

    Returns:
        Dictionary with question_id, predicted_answer, and predicted_evidence
    """
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    predicted_answer = data.get('answer')
    if not predicted_answer:
        predicted_answer = data.get('result', {}).get('answer', '')
    # Extract the required fields
    result = {
        'question_id': data.get('question_id', ''),
        # 'predicted_answer': data.get('answer', {}).get('prediction', ''),
        'predicted_answer': predicted_answer,
        'predicted_evidence': []  # Add logic here if evidence is available in your JSON
    }

    return result

def collect_json_files(folder_path: str, output_file: str):
    """
    Collect data from all JSON files in a folder and write to output file.

    Args:
        folder_path: Path to the folder containing JSON files
        output_file: Path to the output JSONL file
    """
    folder_path = Path(folder_path) / "detailed_results"

    if not folder_path.exists():
        logger.error(f"Folder does not exist: {folder_path}")
        return

    # Find all JSON files in the folder
    json_files = list(folder_path.glob('*.json'))

    if not json_files:
        logger.warning(f"No JSON files found in {folder_path}")
        return

    logger.info(f"Found {len(json_files)} JSON files in {folder_path}")

    # Process each JSON file and write to output
    success_count = 0
    error_count = 0

    with open(output_file, 'w', encoding='utf-8') as out_f:
        for json_file in json_files:
            try:
                result = extract_data_from_json(str(json_file))
                # Write as JSON line
                out_f.write(json.dumps(result, ensure_ascii=False) + '\n')
                logger.info(f"Processed: {json_file.name}")
                success_count += 1
            except json.JSONDecodeError as e:
                logger.error(f"JSON decode error in {json_file.name}: {str(e)}")
                error_count += 1
            except KeyError as e:
                logger.error(f"Missing key in {json_file.name}: {str(e)}")
                error_count += 1
            except Exception as e:
                logger.error(f"Error processing {json_file.name}: {str(e)}")
                error_count += 1

    logger.info(f"Data collection complete!")
    logger.info(f"Successfully processed: {success_count} files")
    if error_count > 0:
        logger.warning(f"Failed to process: {error_count} files")
    logger.info(f"Output saved to: {output_file}")

def collect_json_files_recursive(folder_path: str, output_file: str):
    """
    Recursively collect data from all JSON files in a folder and subfolders.

    Args:
        folder_path: Path to the folder containing JSON files
        output_file: Path to the output JSONL file
    """
    folder = Path(folder_path)

    if not folder.exists():
        logger.error(f"Folder does not exist: {folder_path}")
        return

    # Find all JSON files recursively
    json_files = list(folder.rglob('*.json'))

    if not json_files:
        logger.warning(f"No JSON files found in {folder_path} (including subfolders)")
        return

    logger.info(f"Found {len(json_files)} JSON files in {folder_path} (including subfolders)")

    # Process each JSON file and write to output
    success_count = 0
    error_count = 0

    with open(output_file, 'w', encoding='utf-8') as out_f:
        for json_file in json_files:
            try:
                result = extract_data_from_json(str(json_file))
                # Write as JSON line
                out_f.write(json.dumps(result, ensure_ascii=False) + '\n')
                logger.info(f"Processed: {json_file.relative_to(folder)}")
                success_count += 1
            except json.JSONDecodeError as e:
                logger.error(f"JSON decode error in {json_file.name}: {str(e)}")
                error_count += 1
            except KeyError as e:
                logger.error(f"Missing key in {json_file.name}: {str(e)}")
                error_count += 1
            except Exception as e:
                logger.error(f"Error processing {json_file.name}: {str(e)}")
                error_count += 1

    logger.info(f"Data collection complete!")
    logger.info(f"Successfully processed: {success_count} files")
    if error_count > 0:
        logger.warning(f"Failed to process: {error_count} files")
    logger.info(f"Output saved to: {output_file}")

# Main execution
if __name__ == "__main__":
    # Configuration
    output_path = ROOT_PATH / "outputs"
    INPUT_FOLDER = output_path / "output_segmentation_results_qwen3-30b_v0.3"  # Change this to your folder path
    OUTPUT_FILE = output_path / "predicted_answers_segmentation_results_qwen3-30b_v0.3.jsonl"

    logger.info("Starting JSON data collection...")

    # Choose one of the following:

    # Option 1: Process only JSON files in the specified folder (non-recursive)
    collect_json_files(INPUT_FOLDER, OUTPUT_FILE)

    # Option 2: Process JSON files in the folder and all subfolders (recursive)
    # collect_json_files_recursive(INPUT_FOLDER, OUTPUT_FILE)