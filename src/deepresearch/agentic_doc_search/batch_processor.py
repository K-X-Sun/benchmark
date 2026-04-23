import json
import traceback

from enum import Enum
from pathlib import Path
from typing import Dict, List, Any, Callable, Optional
from functools import partial
from concurrent.futures import ThreadPoolExecutor


from deepresearch.utilities.logs import get_logger

logger = get_logger(__file__)


# ============================================================================
# Progress Management
# ============================================================================
class ProcessingMode(Enum):
    """Processing mode enumeration."""
    PARALLEL = "parallel"
    SEQUENTIAL = "sequential"


def load_progress(progress_file: Path) -> Dict[str, Any]:
    """Load progress from file if it exists."""
    if progress_file.exists():
        with open(progress_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {"completed": [], "results": []}

def save_progress(progress_file: Path, progress_data: Dict[str, Any]):
    """Save progress to file."""
    progress_file.parent.mkdir(parents=True, exist_ok=True)
    with open(progress_file, 'w', encoding='utf-8') as f:
        json.dump(progress_data, f, indent=2, ensure_ascii=False)

# ============================================================================
# Result Management
# ============================================================================

def save_result(output_dir: Path, item_id: str, result_data: Dict, prefix: str = "result") -> Dict:
    """
    Save individual result to a separate file.

    Args:
        output_dir: Output directory path
        item_id: Unique identifier for the item
        result_data: Result data to save
        prefix: Filename prefix (default: "result")

    Returns:
        result file path in string
    """
    output_dir = output_dir / "detailed_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    result_file = output_dir / f"{prefix}_{item_id}.json"
    with open(result_file, 'w', encoding='utf-8') as f:
        json.dump(result_data, f, indent=2, ensure_ascii=False)

    return str(result_file)

# ============================================================================
# Batch Processing - Parallel
# ============================================================================
def process_batch(
    items: List[Dict],
    output_dir: Path,
    progress_file: Path,
    worker_func: Callable,
    worker_config: Optional[Dict] = None,
    mode: ProcessingMode = ProcessingMode.PARALLEL,
    num_workers: int = 4,
    resume: bool = True,
    item_id_key: str = "id",
    log_interval: int = 10,
    batch_size: int = 10,
) -> Dict[str, Any]:
    """
    Generic batch processing with resume capability.

    Args:
        items: List of items to process
        output_dir: Output directory path
        progress_file: Progress tracking file path
        worker_func: Worker function that processes a single item
                    Signature for parallel: func(item: Dict, output_dir: Path, config: Dict) -> Dict
                    Signature for sequential: func(item: Dict, output_dir: Path, config: Dict) -> Any
        worker_config: Configuration dictionary to pass to worker function
        mode: Processing mode - ProcessingMode.PARALLEL or ProcessingMode.SEQUENTIAL
        num_workers: Number of parallel workers (parallel mode only)
        resume: Whether to resume from previous progress
        item_id_key: Key to extract item ID from item dict
        log_interval: Log progress every N items (parallel mode only)
        batch_size: Number of items in each batch for logging (sequential mode only)

    Returns:
        Progress data dictionary with structure:
        {
            "completed": [list of completed IDs],
            "results": [list of result dicts with status]
        }
    """
    # Load existing progress
    progress_data = load_progress(progress_file) if resume else {"completed": [], "results": []}
    completed_ids = set(progress_data["completed"])

    logger.info(f"Total items: {len(items)}")
    logger.info(f"Already completed: {len(completed_ids)}")

    # Filter out completed items
    remaining_items = [
        item for item in items
        if item.get(item_id_key, "unknown") not in completed_ids
    ]

    logger.info(f"Remaining items: {len(remaining_items)}")

    if not remaining_items:
        logger.info("No remaining items to process!")
        return progress_data

    # Route to appropriate processor
    if mode == ProcessingMode.PARALLEL:
        logger.info(f"Processing with {num_workers} parallel workers")
        return _process_parallel(
            remaining_items=remaining_items,
            output_dir=output_dir,
            progress_file=progress_file,
            progress_data=progress_data,
            worker_func=worker_func,
            worker_config=worker_config or {},
            num_workers=num_workers,
            item_id_key=item_id_key,
            log_interval=log_interval,
        )
    else:
        logger.info(f"Processing sequentially in batches of {batch_size}")
        return _process_sequential(
            remaining_items=remaining_items,
            output_dir=output_dir,
            progress_file=progress_file,
            progress_data=progress_data,
            worker_func=worker_func,
            worker_config=worker_config or {},
            item_id_key=item_id_key,
            batch_size=batch_size,
        )

def _process_parallel(
    remaining_items: List[Dict],
    output_dir: Path,
    progress_file: Path,
    progress_data: Dict[str, Any],
    worker_func: Callable,
    worker_config: Dict,
    num_workers: int,
    item_id_key: str,
    log_interval: int,
) -> Dict[str, Any]:
    """Internal parallel processing implementation."""

    # Create partial function with fixed arguments
    worker_partial = partial(
        worker_func,
        output_dir=output_dir,
        config=worker_config
    )

    logger.info(f"\n{'='*60}")
    logger.info(f"Starting parallel processing...")
    logger.info(f"{'='*60}\n")

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        results = executor.map(worker_partial, remaining_items)

        for idx, result in enumerate(results, 1):
            item_id = result.get(item_id_key, "unknown")
            status = result.get("status", "unknown")
            # Save individual result
            result_file = save_result(output_dir, item_id, result.get("result", {}))
            # Update progress
            if status == "success":
                progress_data["completed"].append(item_id)
                progress_data["results"].append({
                    item_id_key: item_id,
                    "status": "success",
                    "result_file": result_file
                })
                logger.info(f"✓ [{idx}/{len(remaining_items)}] Completed: {item_id}")
            else:
                progress_data["results"].append({
                    item_id_key: item_id,
                    "status": "error",
                    "error": result.get("error", "Unknown error"),
                })
                logger.error(f"✗ [{idx}/{len(remaining_items)}] Failed: {item_id}")

            # Save progress after each completion
            save_progress(progress_file, progress_data)

            # Log progress at intervals
            if idx % log_interval == 0:
                logger.info(f"\nProgress: {idx}/{len(remaining_items)} items processed")
                success_count = len([r for r in progress_data["results"] if r.get("status") == "success"])
                error_count = len([r for r in progress_data["results"] if r.get("status") == "error"])
                logger.info(f"Success: {success_count}, Errors: {error_count}\n")

    _log_completion(progress_data, output_dir)
    return progress_data

def _process_sequential(
    remaining_items: List[Dict],
    output_dir: Path,
    progress_file: Path,
    progress_data: Dict[str, Any],
    worker_func: Callable,
    worker_config: Dict,
    item_id_key: str,
    batch_size: int,
) -> Dict[str, Any]:
    """Internal sequential processing implementation."""

    total_batches = (len(remaining_items) + batch_size - 1) // batch_size

    for batch_idx in range(total_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(remaining_items))
        batch = remaining_items[start_idx:end_idx]

        logger.info(f"\n{'='*60}")
        logger.info(f"Processing batch {batch_idx + 1}/{total_batches}")
        logger.info(f"Items {start_idx + 1} to {end_idx} of {len(remaining_items)} remaining")
        logger.info(f"{'='*60}\n")

        for idx, item in enumerate(batch):
            item_id = item.get(item_id_key, f"unknown_{start_idx + idx}")

            try:
                logger.info(f"\n--- Processing item {start_idx + idx + 1}/{len(remaining_items)} ---")
                logger.info(f"Item ID: {item_id}")

                # Call worker function with consistent interface
                result = worker_func(item, output_dir=output_dir, config=worker_config)

                # Save individual result
                result_file = save_result(output_dir, item_id, result)

                # Update progress
                progress_data["completed"].append(item_id)
                progress_data["results"].append({
                    item_id_key: item_id,
                    "status": "success",
                    "result_file": result_file
                })

                save_progress(progress_file, progress_data)
                logger.info(f"✓ Item {item_id} completed and saved")

            except Exception as e:
                logger.error(f"✗ Error processing item {item_id}: {str(e)}")
                logger.error(traceback.format_exc())

                progress_data["results"].append({
                    item_id_key: item_id,
                    "status": "error",
                    "error": str(e)
                })
                save_progress(progress_file, progress_data)
                continue

        logger.info(f"\nBatch {batch_idx + 1} completed. Progress saved.")

    _log_completion(progress_data, output_dir)
    return progress_data

def _log_completion(progress_data: Dict[str, Any], output_dir: Path) -> None:
    """Log completion statistics."""
    logger.info(f"\n{'='*60}")
    logger.info(f"Processing completed!")
    logger.info(f"Total completed: {len(progress_data['completed'])}")
    success_count = len([r for r in progress_data["results"] if r.get("status") == "success"])
    error_count = len([r for r in progress_data["results"] if r.get("status") == "error"])
    logger.info(f"Success: {success_count}, Errors: {error_count}")
    logger.info(f"Results saved in: {output_dir}")
    logger.info(f"{'='*60}\n")


# ============================================================================
# Summary Generation
# ============================================================================

def generate_summary(
    progress_data: Dict[str, Any],
    output_dir: Path,
    additional_info: Optional[Dict] = None
) -> Dict[str, Any]:
    """
    Generate and save summary report.

    Args:
        progress_data: Progress data from batch processing
        output_dir: Output directory path
        additional_info: Additional information to include in summary

    Returns:
        Summary dictionary
    """
    summary = {
        "total_items": len(progress_data["completed"]) +
                      len([r for r in progress_data["results"] if r.get("status") == "error"]),
        "completed": len(progress_data["completed"]),
        "success": len([r for r in progress_data["results"] if r.get("status") == "success"]),
        "errors": len([r for r in progress_data["results"] if r.get("status") == "error"]),
        "error_details": [r for r in progress_data["results"] if r.get("status") == "error"]
    }

    if additional_info:
        summary.update(additional_info)

    summary_file = output_dir / "summary.json"
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info(f"\nSummary saved to: {summary_file}")
    logger.info(f"Success: {summary['success']}, Errors: {summary['errors']}")

    return summary