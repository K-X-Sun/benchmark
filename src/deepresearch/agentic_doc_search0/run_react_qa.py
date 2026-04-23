import os
import json
import traceback
import argparse


from pathlib import Path
from typing import Dict, List, Any
from multiprocessing import cpu_count

from deepresearch import ROOT_PATH
from deepresearch.utilities.logs import get_logger
from deepresearch.inference.react_agent import MultiTurnReactAgent
from deepresearch.agentic_doc_search.prepare_questions import (
    prepare_single_question,
    prepare_qasper_questions,
    prepare_custom_questions,
    filter_questions
)
from deepresearch.agentic_doc_search.batch_processor import (
    ProcessingMode,
    process_batch,
    generate_summary
)

logger = get_logger(__file__)


def prepare_questions(args) -> List[Dict]:
    """
    Main function to prepare questions based on command line arguments.

    Args:
        args: Command line arguments

    Returns:
        List of QA data dictionaries
    """
    if args.input_mode == "single":
        # Option 1: Single question
        if not args.question:
            raise ValueError("--question is required when using --input_mode single")
        qa_datas = prepare_single_question(
            question=args.question,
            question_id=args.question_id
        )
    elif args.input_mode == "qasper":
        # Option 2: QASPER dataset
        qa_datas = prepare_qasper_questions(
            write_content_files=args.write_content_files,
            use_augment_question=True,
            dataset_split=args.dataset_split,
            papers_limit=args.papers_limit,
            questions_per_paper=args.questions_per_paper
        )
    elif args.input_mode == "custom":
        # Option 3: Custom JSON file
        if not args.questions_file:
            raise ValueError("--questions_file is required when using --input_mode custom")
        qa_datas = prepare_custom_questions(args.questions_file)

    else:
        raise ValueError(f"Unknown input_mode: {args.input_mode}")

    # Apply global limit if specified
    if args.limit:
        qa_datas = qa_datas[:args.limit]
        logger.info(f"Applied global limit: {args.limit} questions")

    return qa_datas

def process_single_question(item: Dict, output_dir: Path, config: Dict) -> Dict:
    """
    Worker function for processing a single question.
    Compatible with both parallel and sequential modes.

    Args:
        item: Question data dictionary (qa_data)
        output_dir: Output directory path
        config: Configuration dictionary containing agent_config

    Returns:
        Result dictionary with status and details
    """
    question_id = item.get("question_id", "unknown")

    try:
        # Extract agent config
        agent_config = config.get("agent_config", {})

        # Initialize agent for this worker
        # Note: Each parallel worker gets its own agent instance
        test_agent = MultiTurnReactAgent(
            function_list=agent_config.get("function_list", ["ask_documents"])
        )

        logger.info(f"Processing question: {question_id}")
        logger.info(f"Question: {item['question'][:100]}...")

        # Run agent
        answer = test_agent._run(data=item)

        # Log token usage
        logger.info(f"✓ Question {question_id} completed")
        if hasattr(test_agent.llm, 'log_usage_summary'):
            test_agent.llm.log_usage_summary()

        # Export detailed report (if in sequential mode, use config flag)
        if hasattr(test_agent.llm, 'usage_tracker'):
            if config.get("export_token_usage", False):
                token_usage_dir = output_dir / "token_usages"
                token_usage_dir.mkdir(exist_ok=True)
                test_agent.llm.usage_tracker.export_detailed_report(
                    token_usage_dir / question_id
                )
                test_agent.llm.usage_tracker.reset()

        return {
            "question_id": question_id,
            "status": "success",
            "result": answer
        }

    except Exception as e:
        error_msg = f"Error processing question {question_id}: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())

        return {
            "question_id": question_id,
            "status": "error",
            "error": str(e),
            "traceback": traceback.format_exc()
        }

def process_questions(
    qa_datas: List[Dict],
    output_dir: Path,
    progress_file: Path,
    agent_config: Dict,
    mode: ProcessingMode = ProcessingMode.SEQUENTIAL,
    num_workers: int = 1,
    batch_size: int = 10,
    resume: bool = True
) -> Dict[str, Any]:
    """
    Process questions using the generic process_batch function.

    Args:
        qa_datas: List of question data dictionaries
        output_dir: Output directory path
        progress_file: Progress tracking file path
        agent_config: Agent configuration dictionary
        mode: ProcessingMode.PARALLEL or ProcessingMode.SEQUENTIAL
        num_workers: Number of parallel workers (parallel mode only)
        batch_size: Number of questions per batch for logging (sequential mode only)
        resume: Whether to resume from previous progress

    Returns:
        Progress data dictionary
    """
    # Prepare worker configuration
    worker_config = {
        "agent_config": agent_config,
        "export_token_usage": (mode == ProcessingMode.SEQUENTIAL)
    }

    # Log mode information
    if mode == ProcessingMode.PARALLEL:
        logger.info(f"Starting parallel processing with {num_workers} workers...")
    else:
        logger.info(f"Starting sequential processing with batch size {batch_size}...")

    # Use generic process_batch function
    progress_data = process_batch(
        items=qa_datas,
        output_dir=output_dir,
        progress_file=progress_file,
        worker_func=process_single_question,
        worker_config=worker_config,
        mode=mode,
        num_workers=num_workers,
        resume=resume,
        item_id_key="question_id",
        log_interval=10,
        batch_size=batch_size
    )

    # Log final summary
    logger.info(f"\n{'='*60}")
    logger.info(f"Processing completed!")
    logger.info(f"Total completed: {len(progress_data['completed'])}")

    success_count = len([r for r in progress_data["results"] if r.get("status") == "success"])
    error_count = len([r for r in progress_data["results"] if r.get("status") == "error"])
    logger.info(f"Success: {success_count}, Errors: {error_count}")
    logger.info(f"Results saved in: {output_dir}")
    logger.info(f"{'='*60}\n")

    return progress_data

def main():
    parser = argparse.ArgumentParser(description="Process questions using MultiTurnReactAgent")

    # Model and output arguments
    parser.add_argument("--model", type=str, default=os.getenv("MODEL"))
    parser.add_argument("--output", type=str, default=os.getenv("OUTPUT_PATH", ROOT_PATH / "outputs" / "temp"))
    parser.add_argument("--temperature", type=float, default=float(os.getenv('TEMPERATURE', '0.6')))
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--presence_penalty", type=float, default=float(os.getenv('PRESENCE_PENALTY', '1.1')))

    # Input mode selection
    parser.add_argument(
        "--input_mode",
        type=str,
        choices=["single", "qasper", "custom"],
        default="qasper",
        help="Question input mode: single, qasper, or custom"
    )

    # Option 1: Single question arguments
    parser.add_argument("--question", type=str, help="Single question text (for single mode)")
    parser.add_argument("--question_id", type=str, help="Question ID (for single mode)")

    # Option 2: QASPER dataset arguments
    parser.add_argument(
        "--dataset_split",
        type=str,
        choices=["train", "validation", "test"],
        default="test",
        help="QASPER dataset split (for qasper mode)"
    )
    parser.add_argument(
        "--write_content_files",
        action="store_true",
        default=True,
        help="Write paper content files (for qasper mode)"
    )
    parser.add_argument(
        "--papers_limit",
        type=int,
        help="Limit number of papers to process (for qasper mode)"
    )
    parser.add_argument(
        "--questions_per_paper",
        type=int,
        help="Limit questions per paper (for qasper mode)"
    )

    # Option 3: Custom file arguments
    parser.add_argument(
        "--questions_file",
        type=str,
        help="Path to custom questions JSON file (for custom mode)"
    )
    parser.add_argument(
        "--ref_predicted_answer_file",
        type=str,
        default=None,
        help="Only process questions in this file"
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=min(4, cpu_count()),
        help="Number of parallel workers (default: min(4, cpu_count))"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=10,
        help="Batch size for sequential processing"
    )
    parser.add_argument(
        "--no_resume",
        action="store_true",
        help="Start from scratch instead of resuming"
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Global limit on number of questions to process"
    )

    args = parser.parse_args()

    # Setup output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_file = output_dir / "progress.json"

    logger.info("="*80)
    logger.info("Agentic QA System - Batch Processing")
    logger.info("="*80)
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Progress file: {progress_file}")
    logger.info(f"Input mode: {args.input_mode}")
    logger.info(f"Processing mode: {'parallel' if args.num_workers > 1 else 'sequential'}")
    logger.info(f"Number of workers: {args.num_workers}")

    # Prepare questions based on input mode
    qa_datas = prepare_questions(args)

    if not qa_datas:
        logger.error("No questions to process!")
        exit(1)

    qa_datas = filter_questions(args.ref_predicted_answer_file, qa_datas)

    logger.info(f"Total questions to process: {len(qa_datas)}")
    logger.info("Agent start working!")

    # Agent configuration
    agent_config = {
        "function_list": ["ask_documents"],
        "model": args.model,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "presence_penalty": args.presence_penalty
    }

    # Determine processing mode
    mode = ProcessingMode.PARALLEL if args.num_workers > 1 else ProcessingMode.SEQUENTIAL

    # Process questions using unified interface
    progress_data = process_questions(
        qa_datas=qa_datas,
        output_dir=output_dir,
        progress_file=progress_file,
        agent_config=agent_config,
        mode=mode,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        resume=not args.no_resume
    )

    # Generate summary report using the unified function
    additional_info = {
        "input_mode": args.input_mode,
        "processing_mode": "parallel" if args.num_workers > 1 else "sequential",
        "num_workers": args.num_workers,
        "total_questions": len(qa_datas)
    }

    summary = generate_summary(
        progress_data=progress_data,
        output_dir=output_dir,
        additional_info=additional_info
    )

    logger.info("="*80)
    logger.info("Agentic Document Search System - Processing Complete")
    logger.info("="*80)
    logger.info(f"Total questions: {summary['total_items']}")
    logger.info(f"Successfully processed: {summary['success']}")
    logger.info(f"Errors: {summary['errors']}")
    logger.info(f"Results saved in: {output_dir}")

if __name__ == "__main__":
    main()
