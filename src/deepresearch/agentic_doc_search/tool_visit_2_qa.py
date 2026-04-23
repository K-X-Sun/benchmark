import json
import os
from typing import List, Dict, Any

from deepresearch.agentic_doc_search.tool_visit import Visit
from deepresearch.utilities.logs import get_logger

logger = get_logger(__file__)


def _normalize_document_ids(raw_ids: Any) -> List[str]:
    """
    Normalize document ids to a string list.
    Accepts a list/tuple/set or a single value; ignores falsy items.
    """
    doc_ids: List[str] = []
    if isinstance(raw_ids, (list, tuple, set)):
        doc_ids = [str(x) for x in raw_ids if x is not None and str(x).strip() != ""]
    elif raw_ids is not None and str(raw_ids).strip() != "":
        doc_ids = [str(raw_ids)]
    return doc_ids


def process_questions_with_visit_2(json_file_path: str, output_file_path: str):
    """
    Run Visit on two groundtruth documents per question and generate answers.

    Input expectation:
      - Each question item contains `document_ids` (list of two ids) OR
        `document_id` (single or list) OR `pdf_paths` (list) for reference.
      - Answers are stored under `answer_tool_visit_2`.
    """
    visit_tool = Visit()

    with open(json_file_path, "r", encoding="utf-8") as f:
        questions_data: List[Dict[str, Any]] = json.load(f)

    if isinstance(questions_data, dict):
        questions_data = [questions_data]

    for i, question_item in enumerate(questions_data):
        logger.info(f"\n{'='*80}")
        logger.info(f"Processing question {i+1}/{len(questions_data)}")
        logger.info(f"{'='*80}")

        question = question_item.get("question", "")
        # Prefer explicit list of document ids
        document_ids = _normalize_document_ids(question_item.get("document_ids"))
        if not document_ids:
            # Fallback to single document_id field
            document_ids = _normalize_document_ids(question_item.get("document_id"))

        pdf_paths = question_item.get("pdf_paths") or []

        logger.info(f"Question: {question}")
        logger.info(f"Document IDs: {document_ids}")
        if pdf_paths:
            logger.info(f"PDF paths (reference): {pdf_paths}")

        if not question or len(document_ids) < 2:
            msg = "Skipping: missing question text or fewer than 2 document_ids"
            logger.warning(msg)
            question_item["answer_tool_visit_2"] = msg
            continue

        try:
            # Collect retrieved content from both documents
            retrieved_all = []
            for doc_id in document_ids[:2]:
                logger.info(f"Retrieving from document_id={doc_id}")
                retrieved = visit_tool._retrieve_relevant_content(question, doc_id)  # noqa: SLF001
                retrieved_all.extend(retrieved)

            # Generate combined answer using all retrieved chunks
            logger.info("Generating combined answer from two documents")
            answer = visit_tool._generate_answer(question, retrieved_all)  # noqa: SLF001

            # Build response metadata
            response = visit_tool._format_final_response(question, answer, retrieved_all)  # noqa: SLF001
            response["document_ids_used"] = document_ids[:2]
            response["pdf_paths"] = pdf_paths

            logger.info("Answer generated successfully")
            question_item["answer_tool_visit_2"] = response

        except Exception as e:
            error_msg = f"Error generating answer: {e}"
            logger.error(error_msg, exc_info=True)
            question_item["answer_tool_visit_2"] = error_msg

    # Save results
    with open(output_file_path, "w", encoding="utf-8") as f:
        json.dump(questions_data, f, indent=2, ensure_ascii=False)

    logger.info(f"\n{'='*80}")
    logger.info(f"Finished. Results saved to: {output_file_path}")
    logger.info(f"Processed {len(questions_data)} questions")
    logger.info(f"{'='*80}")


if __name__ == "__main__":
    # Default paths; adjust as needed
    input_file = r"C:\Users\kexinsun\my_project\ToKexin\data\rk3_results_by_qwen.json"
    output_file = r"C:\Users\kexinsun\my_project\ToKexin\data\rk3_results_by_qwen_toolvisit2.json"
    process_questions_with_visit_2(input_file, output_file)

