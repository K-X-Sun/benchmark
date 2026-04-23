import json
from typing import List, Dict, Optional

from deepresearch.utilities.logs import get_logger

from deepresearch.agentic_doc_search.load_datasets_qasper import load_datasets_qasper

logger = get_logger(__file__)


def prepare_single_question(question: str, question_id: Optional[str] = None) -> List[Dict]:
    """
    Option 1: Prepare a single question for testing.

    Args:
        question: The question text
        question_id: Optional question ID (auto-generated if not provided)

    Returns:
        List containing a single QA data dictionary
    """
    if question_id is None:
        question_id = f"single_q_{hash(question) % 10000}"

    qa_data = {
        "question_id": question_id,
        "question": question,
        "answer": ""
    }

    logger.info(f"Prepared single question: {question_id}")
    return [qa_data]

def prepare_qasper_questions(
    write_content_files: bool = True,
    use_augment_question: bool = False,
    dataset_split: str = "test",
    papers_limit: Optional[int] = None,
    questions_per_paper: Optional[int] = None,
    total_limit: Optional[int] = None
) -> List[Dict]:
    """
    Prepare questions from QASPER dataset.

    Args:
        write_content_files: Whether to write paper content files
        use_augment_question: Whether to use augmented questions
        dataset_split: Dataset split to use ("train", "validation", or "test")
        papers_limit: Limit number of papers to process
        questions_per_paper: Limit questions per paper

    Returns:
        List of QA data dictionaries
    """

    logger.info(f"Loading QASPER dataset (split: {dataset_split}) with {use_augment_question=}")

    # Load datasets
    datasets = load_datasets_qasper(write_content_files=write_content_files, dataset_split=dataset_split)
    papers = datasets[dataset_split]

    if papers_limit:
        papers = papers[:papers_limit]
        logger.info(f"Limited to {papers_limit} papers")

    # Prepare QA data
    qa_datas = []
    for paper_idx, paper in enumerate(papers):
        title = paper["title"]
        paper_id = paper.get("id", f"paper_{paper_idx}")
        qas = paper.get("qas", [])

        # Limit questions per paper if specified
        if questions_per_paper:
            qas = qas[:questions_per_paper]

        for qa in qas:
            augmented_result = qa.get("augmented_result")
            if use_augment_question and not augmented_result:
                continue

            question_id = qa["question_id"]
            qa_data = {
                "question_id": question_id,
                "question": qa["question"] if not use_augment_question else augmented_result["augmented_question"],
                "paper_id": paper_id,
                "paper_title": title,
                "qa": qa
            }
            qa_datas.append(qa_data)

    if total_limit:
        qa_datas = qa_datas[:total_limit]
        logger.info(f"Applied global limit: {total_limit} questions")

    logger.info(f"Prepared {len(qa_datas)} questions from {len(papers)} papers")
    return qa_datas

def prepare_custom_questions(questions_file: str) -> List[Dict]:
    """
    Option 3: Load questions from a custom JSON file.

    Expected JSON format:
    [
        {
            "question_id": "q1",
            "question": "What is ...",
            "metadata": {...}  // optional
        },
        ...
    ]

    Args:
        questions_file: Path to JSON file containing questions

    Returns:
        List of QA data dictionaries
    """
    logger.info(f"Loading questions from: {questions_file}")

    with open(questions_file, 'r', encoding='utf-8') as f:
        questions = json.load(f)

    qa_datas = []
    for idx, item in enumerate(questions):
        # Ensure required fields
        if "question" not in item:
            logger.warning(f"Skipping item {idx}: missing 'question' field")
            continue

        qa_data = {
            "question_id": item.get("question_id", f"custom_q_{idx}"),
            "question": item["question"],
            "answer": ""
        }

        # Add any additional metadata
        for key, value in item.items():
            if key not in ["question_id", "question", "answer"]:
                qa_data[key] = value

        qa_datas.append(qa_data)

    logger.info(f"Loaded {len(qa_datas)} questions from custom file")
    return qa_datas

def filter_questions(ref_predicted_answer_file, qa_datas):
    if not ref_predicted_answer_file:
        return qa_datas

    predicted_ids = set()
    with open(ref_predicted_answer_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():  # Skip empty lines
                data = json.loads(line)
                predicted_ids.add(data['question_id'])

    new_qa_datas = []
    for data in qa_datas:
        if data["question_id"] in predicted_ids:
            new_qa_datas.append(data)

    logger.info(f"Fitering {len(new_qa_datas)} questions from {len(qa_datas)} questions in total!")
    return new_qa_datas
