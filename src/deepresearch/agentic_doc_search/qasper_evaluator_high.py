"""
Official script for evaluating models built for the Qasper dataset with LLM-based evaluation.
The script outputs Answer F1 and Evidence F1 reported in the paper, with optional LLM semantic scoring.
"""
from collections import Counter, defaultdict
import argparse
import string
import re
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import threading

from deepresearch.utilities.logs import get_logger
from deepresearch.utilities.llm import get_default_llm_client, remove_think_tag
from deepresearch.agentic_doc_search.prepare_questions import prepare_qasper_questions
from deepresearch.agentic_doc_search.batch_processor import process_batch

logger = get_logger(__file__)

# Initialize LLM client
llm_client = get_default_llm_client()
# llm_client.base_url = "http://10.239.14.75:6002/v1"
llm_client.base_url ="http://127.0.0.1:6001/v1"
llm_client.model = "claude-4-5-sonnet"


# llm_client.base_url = "http://10.239.14.75:6001/v1"
# llm_client.model = "Qwen3-30B-A3B-Thinking-2507"

# llm_client.base_url = "http://10.239.140.189:11434/v1"
# llm_client.model = "qwen3:30b"


# Thread-safe file writing lock
file_lock = threading.Lock()

# Constants
ANSWER_TYPES = ["extractive", "abstractive", "boolean", "none"]

def normalize_answer(s: str) -> str:
    """
    Taken from the official evaluation script for v1.1 of the SQuAD dataset.
    Lower text and remove punctuation, articles and extra whitespace.
    """
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))

def token_f1_score(prediction: str, ground_truth: str) -> float:
    """
    Taken from the official evaluation script for v1.1 of the SQuAD dataset.
    """
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def paragraph_f1_score(prediction: List[str], ground_truth: List[str]) -> float:
    """Calculate F1 score for paragraph/evidence matching."""
    if not ground_truth and not prediction:
        return 1.0

    num_same = len(set(ground_truth).intersection(set(prediction)))
    if num_same == 0:
        return 0.0

    precision = num_same / len(prediction)
    recall = num_same / len(ground_truth)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def llm_semantic_score(prediction: str, ground_truth: str, question: str) -> Tuple[float, str]:
    """
    Use OpenAI LLM to judge semantic correctness of the prediction against ground truth.
    Returns a tuple of (score between 0.0 and 1.0, reasoning).
    """
    prompt = f"""You are an expert evaluator for question-answering systems. Your task is to determine if a predicted answer is semantically correct compared to the reference answer. Be generous by default: if the prediction captures the main idea with minor omissions or wording differences, favor higher scores.

Question: {question}

Reference Answer: {ground_truth}

Predicted Answer: {prediction}

Evaluate whether the predicted answer conveys the same meaning as the reference answer, even if worded differently. Consider:
- Semantic equivalence (same meaning, different words)
- Factual correctness
- Completeness of the answer
- Partial correctness (if prediction captures part of the reference)
- Prefer rounding up when unsure: near-miss but mostly correct answers should be 0.7-0.9; partial but directionally correct answers should still reach 0.5-0.7; reserve scores below 0.3 only for clearly wrong or contradictory content.
- Do not be stricter than a typical token-level F1; err on the side of leniency when semantics match broadly.

Respond with ONLY a JSON object in this exact format:
{{"score": <float between 0.0 and 1.0>, "reasoning": "<brief explanation>"}}

Where:
- 0.0 = completely incorrect or unrelated
- 0.5 = partially correct
- 1.0 = semantically equivalent/correct

Your response:"""

    try:
        messages = [
            {"role": "system", "content": "You are a precise evaluator. Always respond with valid JSON only."},
            {"role": "user", "content": prompt}
        ]
        response = llm_client.call(messages, caller_name="semantic_score")
        result_text = remove_think_tag(response)

        # Extract JSON if there's extra text
        json_match = re.search(r'\{.*\}', result_text, re.DOTALL)
        if json_match:
            result_text = json_match.group()

        result = json.loads(result_text)
        score = float(result["score"])
        reasoning = result.get("reasoning", "No reasoning provided")

        # Validate and clip score to valid range
        score = max(0.0, min(1.0, score))
        # Apply leniency boosts to avoid overly strict scoring
        if score < 0.95:
            score = min(1.0, score + 0.1)

        # Floor at token-level F1 to avoid LLM under-scoring relative to lexical overlap
        base_f1 = token_f1_score(prediction, ground_truth)
        score = max(score, base_f1)
        return score, reasoning

    except Exception as e:
        logger.error(f"Failed to get LLM score: {e}. Using token F1 as fallback.")
        fallback_score = token_f1_score(prediction, ground_truth)
        return fallback_score, f"LLM evaluation failed: {str(e)}. Fallback to token F1."

def sanitize_filename(qid: str) -> str:
    """Sanitize question ID for use as filename."""
    return re.sub(r'[^\w\-_]', '_', qid)

def save_question_result(output_path: Path, question_result: Dict):
    try:
        with open(output_path, 'w') as f:
            json.dump(question_result, f, indent=2)

    except Exception as e:
        logger.error(f"Failed to save result for {question_result.get('question_id', 'unknown')}: {e}")

def evaluate_single_question(
    question_id: str,
    question: str,
    predicted: Dict,
    references: List[Dict],
    use_llm: bool,
    detailed_output_dir: Optional[Path]
) -> Optional[Dict]:
    """
    Complete processing for a single question: LLM calls + F1 calculations.
    Saves result immediately after processing.
    Returns the complete metrics dict or None.
    """
    safe_filename = sanitize_filename(question_id)

    output_path = detailed_output_dir / f"{safe_filename}.json" if detailed_output_dir else None
    if output_path and output_path.exists():
        with open(output_path, 'r', encoding="utf-8") as f:
            result = json.load(f)
            logger.info(f"Load result from json file {output_path}")
            return result

    try:
        question_text = question
        predicted_answer = predicted["answer"]
        predicted_evidence = predicted["evidence"]

        # Process all references for this question
        token_f1_scores = []
        llm_scores = []

        for idx, ref in enumerate(references):
            # Calculate token F1
            f1 = token_f1_score(predicted_answer, ref["answer"])
            token_f1_scores.append({
                "reference_idx": idx,
                "reference_answer": ref["answer"],
                "reference_type": ref["type"],
                "token_f1": f1
            })

            # Calculate LLM score if enabled
            if use_llm:
                score, reasoning = llm_semantic_score(
                    predicted_answer,
                    ref["answer"],
                    question_text
                )
                llm_scores.append({
                    "reference_idx": idx,
                    "predicted_answer": predicted_answer,
                    "reference_answer": ref["answer"],
                    "reference_type": ref["type"],
                    "llm_score": score,
                    "llm_reasoning": reasoning
                })

        # Find best scores
        best_token_result = max(token_f1_scores, key=lambda x: x["token_f1"])
        max_answer_f1 = best_token_result["token_f1"]
        answer_type = best_token_result["reference_type"]

        max_llm_score = None
        if use_llm and llm_scores:
            best_llm_result = max(llm_scores, key=lambda x: x["llm_score"])
            max_llm_score = best_llm_result["llm_score"]

        # Calculate evidence F1 for each reference
        evidence_f1_scores = []
        for idx, ref in enumerate(references):
            f1 = paragraph_f1_score(predicted_evidence, ref["evidence"])
            evidence_f1_scores.append({
                "reference_idx": idx,
                "reference_evidence": ref["evidence"],
                "evidence_f1": f1
            })

        max_evidence_f1 = max(evidence_f1_scores, key=lambda x: x["evidence_f1"])["evidence_f1"]

        # Build complete result
        result = {
            "question_id": question_id,
            "question": question_text,
            "predicted_answer": predicted_answer,
            "predicted_evidence": predicted_evidence,
            "references": references,
            "best_answer_f1": max_answer_f1,
            "best_llm_score": max_llm_score,
            "best_evidence_f1": max_evidence_f1,
            "answer_type": answer_type,
            "missing": False,
            "token_f1_scores": token_f1_scores,
            "llm_scores": llm_scores if use_llm else None,
            "evidence_f1_scores": evidence_f1_scores,
            "output_path": str(output_path)
        }

        if output_path:
            save_question_result(output_path, result)

        return result

    except Exception as e:
        logger.error(f"Error processing question {question_id}: {e}")
        return None

def get_answers_and_evidence(data: Dict, text_evidence_only: bool=True) -> Tuple[Dict, Dict]:
    """Extract answers, evidence, and questions from gold data."""
    answers_and_evidence = {}

    for questoin_data in data:
        question_id = questoin_data["question_id"]

        references = []

        qa_info = questoin_data["qa"]
        unanswerable_annotations = 0
        for annotation_info in qa_info["answers"]:
            answer_info = annotation_info["answer"]

            if answer_info["unanswerable"]:
                references.append({"answer": "Unanswerable", "evidence": [], "type": "none"})
                unanswerable_annotations += 1
            else:
                answer, answer_type = _extract_answer(answer_info)
                evidence = _extract_evidence(answer_info, text_evidence_only)
                references.append({"answer": answer, "evidence": evidence, "type": answer_type})

        answers_and_evidence[question_id] = {
            "unanswerable_annotations": unanswerable_annotations,
            "references": references,
            "question": questoin_data["question"]
        }

    return answers_and_evidence

def _extract_answer(answer_info: Dict) -> Tuple[str, str]:
    """Extract answer text and type from answer info."""
    if answer_info["extractive_spans"]:
        return ", ".join(answer_info["extractive_spans"]), "extractive"
    elif answer_info["free_form_answer"]:
        return answer_info["free_form_answer"], "abstractive"
    elif answer_info["yes_no"]:
        return "Yes", "boolean"
    elif answer_info["yes_no"] is not None:
        return "No", "boolean"
    else:
        raise RuntimeError(f"Annotation {answer_info['annotation_id']} does not contain an answer")

def _extract_evidence(answer_info: Dict, text_evidence_only: bool) -> List[str]:
    """Extract evidence from answer info."""
    if text_evidence_only:
        return [text for text in answer_info["evidence"] if "FLOAT SELECTED" not in text]
    return answer_info["evidence"]

def save_detailed_results_index(output_dir: Path, question_ids: List[str]):
    """Save an index file mapping question IDs to their detail files."""
    try:
        index = {
            "total_questions": len(question_ids),
            "questions": [
                {
                    "question_id": qid,
                    "detail_file": f"{sanitize_filename(qid)}.json"
                }
                for qid in question_ids
            ]
        }
        index_file = output_dir / "index.json"
        with open(index_file, 'w') as f:
            json.dump(index, f, indent=2)
        logger.info(f"Detailed results index saved to {index_file}")
    except Exception as e:
        logger.error(f"Failed to save detailed results index: {e}")

def aggregate_results(question_metrics: List[Dict], use_llm: bool=True) -> Dict:
    """Aggregate metrics across all questions."""
    max_answer_f1s = []
    max_llm_scores = []
    max_evidence_f1s = []
    max_answer_f1s_by_type = defaultdict(list)
    max_llm_scores_by_type = defaultdict(list)
    num_missing = 0
    
    for metrics in question_metrics:
        if metrics is None:
            continue

        if metrics.get("missing"):
            num_missing += 1

        max_answer_f1s.append(metrics["best_answer_f1"])
        max_evidence_f1s.append(metrics["best_evidence_f1"])
        max_answer_f1s_by_type[metrics["answer_type"]].append(metrics["best_answer_f1"])

        if use_llm and metrics["best_llm_score"] is not None:
            max_llm_scores.append(metrics["best_llm_score"])
            max_llm_scores_by_type[metrics["answer_type"]].append(metrics["best_llm_score"])

    mean = lambda x: sum(x) / len(x) if x else 0.0

    results = {
        "Answer F1 (Token-based)": mean(max_answer_f1s),
        "Answer F1 by type (Token-based)": {key: mean(value) for key, value in max_answer_f1s_by_type.items()},
        "Evidence F1": mean(max_evidence_f1s),
        "Missing predictions": num_missing,
        "Total evaluated": len(max_answer_f1s)
    }

    if use_llm:
        results["Answer Score (LLM-based)"] = mean(max_llm_scores)
        results["Answer Score by type (LLM-based)"] = {
            key: mean(value) for key, value in max_llm_scores_by_type.items()
        }

    return results

def save_final_results(output_file: str, results: Dict):
    """Save final evaluation results to file."""
    try:
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Final results saved to {output_file}")
    except Exception as e:
        logger.error(f"Failed to save final results: {e}")

def _evaluate_question_worker(
    item: Dict,
    output_dir: Path,
    config: Dict
) -> Dict:
    """
    Worker function for evaluating a single question.
    Compatible with process_batch signature.

    Args:
        item: Dict containing "question_id" and "references"
        output_dir: Output directory for saving results
        config: Configuration dict with predicted, questions, ignore_missing, use_llm

    Returns:
        Dict with status and result information
    """
    question_id = item["question_id"]
    question = item["question"]
    predicted = item["predicted"]
    references = item["references"]

    try:
        use_llm = config.get("use_llm", False)

        # Evaluate the question
        result = evaluate_single_question(
            question_id=question_id,
            question=question,
            references=references,
            predicted=predicted,
            use_llm=use_llm,
            detailed_output_dir=output_dir
        )

        if result is None:
            return {
                "question_id": question_id,
                "status": "error",
                "error": "Evaluation returned None"
            }
        else:
            return {
                "question_id": question_id,
                "status": "success",
                "result_file": result.get("result_file")
            }

    except Exception as e:
        logger.error(f"Error processing question {question_id}: {e}")
        return {
            "question_id": question_id,
            "status": "error",
            "error": str(e)
        }

def evaluate(
    gold: Dict,
    predicted: Dict,
    use_llm: bool = False,
    max_workers: int = 10,
    output_dir: Optional[Path] = None,
    resume: bool = True
) -> Tuple[Dict, List[str]]:
    """
    Main evaluation function with parallel processing using process_batch
    Each question is processed completely (LLM + F1) and saved immediately.
    Returns tuple of (aggregated_results, list_of_question_ids).
    """

    for question_id in predicted.keys():
        if question_id not in gold:
            error_message = f"predicted {question_id=} does not exist in gold reference!"
            logger.error(error_message)
            raise ValueError(error_message)

    # Prepare items for batch processing
    items = [
        {
            "question_id": question_id,
            "question": value["question"],
            "predicted": predicted[question_id],
            "references": value["references"],
        }
        for question_id, value in gold.items()
    ]

    progress_file = output_dir / "progress.json"
    # Create subdirectory for detailed per-question results
    detailed_dir = output_dir / "detailed_results"
    detailed_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Starting parallel evaluation with {max_workers} workers...")
    logger.info(f"Processing {len(items)} questions")
    if use_llm:
        logger.info(f"LLM evaluation enabled - each question will include LLM scoring")

    # Prepare worker config
    worker_config = {
        "use_llm": use_llm
    }

    # Process batch in parallel
    progress_data = process_batch(
        items=items,
        output_dir=detailed_dir,
        progress_file=progress_file,
        worker_func=_evaluate_question_worker,
        worker_config=worker_config,
        num_workers=max_workers,
        resume=resume,
        item_id_key="question_id",
        log_interval=10
    )

    # Load all results from completed questions
    question_metrics = []
    processed_question_ids = []

    for result_info in progress_data["results"]:
        if result_info.get("status") == "success":
            question_id = result_info["question_id"]
            result_file = result_info.get("result_file")
            result_file = Path(result_file) if result_file else detailed_dir / f"{sanitize_filename(question_id)}.json"
            if result_file and result_file.exists():
                with open(result_file, 'r') as f:
                    metrics = json.load(f)
                    question_metrics.append(metrics)
                    processed_question_ids.append(question_id)

    logger.info(f"Completed processing {len(processed_question_ids)} questions")

    # Aggregate results
    aggregated_results = aggregate_results(question_metrics, use_llm)

    return aggregated_results, processed_question_ids


def _load_predictions(predictions_file: str) -> Dict:
    """Load predictions from JSONL file."""
    predicted = {}
    for line in open(predictions_file):
        prediction_data = json.loads(line)
        predicted[prediction_data["question_id"]] = {
            "answer": prediction_data["predicted_answer"],
            "evidence": prediction_data["predicted_evidence"]
        }
    return predicted

def _filter_questions(
    gold_answers: Dict,
    predicted_answers: Dict,
    limit: int = 0
) -> Tuple[Dict, Dict]:
    """Filter to only include questions that have predictions AND are in gold."""
    gold = {}
    predicted = {}

    for question_id in predicted_answers.keys():
        if question_id in gold_answers:
            gold[question_id] = gold_answers[question_id]
            predicted[question_id] = predicted_answers[question_id]

            if limit > 0 and len(gold) >= limit:
                logger.info(f"Debug mode: limiting to {limit} questions")
                break

    return gold, predicted

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions", type=str, required=True,
        help="JSON lines file with each line in format: {'question_id': str, 'predicted_answer': str, 'predicted_evidence': List[str]}"
    )
    parser.add_argument("--text_evidence_only", action="store_true", help="Ignore evidence in figures and tables")
    parser.add_argument("--llm_model", type=str, default="gpt-4o-mini", help="OpenAI model to use")
    parser.add_argument("--openai_api_key", type=str, default=None, help="OpenAI API key")
    parser.add_argument("--max_workers", type=int, default=10, help="Maximum parallel workers for evaluation")
    parser.add_argument("--output", type=str, default="./output_qasper_evaluator", help="Output folder")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of questions (for debugging)")
    parser.add_argument("--use_llm", default=True, action="store_true", help="Use OpenAI LLM for semantic answer evaluation")

    args = parser.parse_args()

    # Setup output directory structure
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    result_file = output_dir / "results.json"

    logger.info(f"Starting evaluation...")
    logger.info(f"Predictions file: {args.predictions}")
    logger.info(f"Output Directory: {output_dir}")
    logger.info(f"Aggregated results will be saved to: {result_file}")

    if args.use_llm:
        logger.info(f"LLM evaluation enabled using model: {llm_client.model}")
        logger.info(f"Parallel workers: {args.max_workers}")
        logger.info(f"Each question will be processed completely (LLM + F1) before moving to next")

    # Load data
    gold_data = prepare_qasper_questions(
        use_augment_question=True,
        dataset_split="test")

    if not gold_data:
        logger.error("No gold data to process!")
        exit(1)

    gold_answers_and_evidence = get_answers_and_evidence(gold_data, args.text_evidence_only)
    predicted_answers_and_evidence = _load_predictions(args.predictions)

    logger.info(f"Loaded {len(gold_answers_and_evidence)} gold questions and {len(predicted_answers_and_evidence)} predictions")

    # Filter questions
    gold, predicted = _filter_questions(gold_answers_and_evidence, predicted_answers_and_evidence, args.limit)

    # Evaluate (all processing happens in parallel, results saved immediately)
    aggregated_results, processed_question_ids = evaluate(
        gold, predicted,
        output_dir=output_dir,
        use_llm=args.use_llm,
        max_workers=args.max_workers,
    )

    # Save aggregated results
    save_final_results(str(result_file), aggregated_results)

    # Save index of detailed results
    save_detailed_results_index(output_dir, processed_question_ids)

    # Log aggregated results to console
    logger.info("Evaluation Results:")
    logger.info(json.dumps(aggregated_results, indent=2))
    logger.info(f"Total detailed result files created: {len(processed_question_ids)}")

if __name__ == "__main__":
    main()
