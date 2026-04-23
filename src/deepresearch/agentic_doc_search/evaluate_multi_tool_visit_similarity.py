import json
from itertools import combinations
from pathlib import Path

from qasper_evaluator import llm_semantic_score, token_f1_score
from deepresearch.utilities.logs import get_logger

logger = get_logger(__file__)


def evaluate_multi_visit_similarity(
    json_file_path: str,
    output_file: str = None,
    answer_keys=None,
):
    """
    For each question, compute pairwise similarity between multiple Visit answers
    (default: answeer_tool_visit_1..5). Writes scores back to JSON.
    """
    if answer_keys is None:
        answer_keys = [f"answeer_tool_visit_{i}" for i in range(1, 6)]

    path = Path(json_file_path)
    logger.info(f"Loading JSON: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        data = [data]

    logger.info(f"Total questions: {len(data)}")

    for idx, item in enumerate(data):
        question = item.get("question", "")
        available_keys = [k for k in answer_keys if item.get(k)]

        if len(available_keys) < 2:
            logger.info(f"[{idx+1}/{len(data)}] Not enough answers, skipping.")
            item["answer_tool_visit_similarity_pairs"] = []
            item["answer_tool_visit_similarity_avg_llm"] = None
            item["answer_tool_visit_similarity_avg_token_f1"] = None
            continue

        logger.info(f"[{idx+1}/{len(data)}] Evaluating {len(available_keys)} answers, {len(available_keys) * (len(available_keys) - 1) // 2} pairs.")

        pair_scores = []
        llm_scores = []
        token_scores = []

        for a_key, b_key in combinations(available_keys, 2):
            a_text = item.get(a_key, "")
            b_text = item.get(b_key, "")

            llm_score, _ = llm_semantic_score(a_text, b_text, question)

            pair_scores.append(
                {
                    "pair": f"{a_key}_vs_{b_key}",
                    "llm_semantic_score": llm_score,
                }
            )
            llm_scores.append(llm_score)

        item["answer_tool_visit_similarity_pairs"] = pair_scores
        item["answer_tool_visit_similarity_avg_llm"] = sum(llm_scores) / len(llm_scores)

    out_path = Path(output_file) if output_file else path.with_name(path.stem + "_with_similarity.json")
    logger.info(f"Writing results to: {out_path}")
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return data


def main():
    input_file = r"C:\Users\kexinsun\my_project\ToKexin\data\rk3_results_cycle.json"
    output_file = r"C:\Users\kexinsun\my_project\ToKexin\data\rk3_results_cycle_similarity.json"
    evaluate_multi_visit_similarity(input_file, output_file)


if __name__ == "__main__":
    main()
