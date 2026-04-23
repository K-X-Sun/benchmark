import json
from pathlib import Path

from deepresearch.agentic_doc_search.tool_visit_2_paper import Visit
from deepresearch.utilities.logs import get_logger

logger = get_logger(__file__)


def process_questions_with_visit(json_file_path: str, output_file_path: str) -> None:
    """Process questions using the Visit tool across two documents per question."""
    visit_tool = Visit()

    data_path = Path(json_file_path)
    questions_data = json.loads(data_path.read_text(encoding='utf-8'))

    if isinstance(questions_data, dict):
        questions_data = [questions_data]

    for i, question_item in enumerate(questions_data):
        logger.info("=" * 80)
        logger.info(f"Processing question {i+1}/{len(questions_data)}")
        logger.info("=" * 80)
        logger.info("=" * 80)

        question = question_item.get("question", "")
        document_ids = question_item.get("document_ids", [])

        document_ids = [str(doc_id) for doc_id in document_ids][:2]

        logger.info(f"Question: {question}")
        logger.info(f"Document IDs: {document_ids}")
        logger.info("-" * 80)

        if not question or len(document_ids) < 2:
            logger.info(f"Skipping question {i+1}: missing question text or two document ids")
            question_item["answer_tool_visit_2"] = "Error: missing question or document_ids"
            continue

        try:
            params = {
                "query": question,
                "document_ids": document_ids
            }

            logger.info("Running Visit tool...")
            result = visit_tool.call(params)

            if isinstance(result, str):
                try:
                    parsed_result = json.loads(result)
                except json.JSONDecodeError:
                    parsed_result = {"answer": result}
            elif isinstance(result, dict):
                parsed_result = result
            else:
                parsed_result = {"answer": str(result)}

            answer_text = parsed_result.get("answer", "") if isinstance(parsed_result, dict) else str(parsed_result)

            logger.info("Answer:")
            logger.info("-" * 40)
            logger.info(answer_text)
            logger.info("-" * 40)

            question_item["answer_tool_visit_2"] = parsed_result
            logger.info(f"Question {i+1} completed")

        except Exception as e:
            error_msg = f"Error: {str(e)}"
            logger.info(f"Question {i+1} failed: {e}")
            question_item["answer_tool_visit_2"] = error_msg

    output_path = Path(output_file_path)
    output_path.write_text(json.dumps(questions_data, indent=2, ensure_ascii=False), encoding='utf-8')

    logger.info("=" * 80)
    logger.info(f"Saved results to: {output_path}")
    logger.info(f"Total questions processed: {len(questions_data)}")
    logger.info("=" * 80)
    logger.info("=" * 80)


    logger.info("=" * 80)
    logger.info(f"Saved results to: {output_path}")
    logger.info(f"Total questions processed: {len(questions_data)}")
    logger.info("=" * 80)
    process_questions_with_visit(input_file, output_file)

if __name__ == "__main__":
    input_file = r"C:\Users\kexinsun\my_project\ToKexin\data\two_questions_answers_2.json"
    output_file = r"C:\Users\kexinsun\my_project\ToKexin\data\two_questions_answers_2_visit_answers.json"
    process_questions_with_visit(input_file, output_file)
