import json
import os
from typing import Any, Dict, List

from deepresearch.utilities.logs import get_logger
from tool_search import Search

logger = get_logger(__file__)


def load_questions(file_path: str) -> List[Dict[str, Any]]:
    """Load questions file."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            questions = json.load(f)
        if isinstance(questions, dict):
            questions = [questions]
        logger.info(f"Loaded {len(questions)} questions")
        return questions
    except Exception as e:
        logger.error(f"Failed to load questions file: {e}")
        return []


def parse_search_result(result_str: str) -> List[Dict[str, Any]]:
    """Parse search tool raw string into list of documents."""
    try:
        if "[Search] Found" in result_str:
            json_start = result_str.find("{")
            json_end = result_str.rfind("}") + 1
            if json_start != -1 and json_end != -1:
                json_str = result_str[json_start:json_end]
                result_data = json.loads(json_str)
                return result_data.get("documents", [])
        return []
    except Exception as e:
        logger.error(f"Failed to parse search result: {e}")
        return []


def find_groundtruth_ranks(documents: List[Dict[str, Any]], groundtruth_paths: List[str]) -> List[int]:
    """
    Return per-groundtruth rank (1-based). Not found -> -1.
    Avoids reusing the same document for multiple groundtruths.
    """
    ranks: List[int] = []
    normalized_docs = []

    for i, doc in enumerate(documents, 1):
        doc_path = doc.get("path", "")
        doc_title = doc.get("title", "")
        doc_path_normalized = os.path.normpath(doc_path).replace("\\", "/")
        doc_filename = os.path.basename(doc_path_normalized)
        normalized_docs.append(
            {
                "idx": i,
                "path": doc_path_normalized,
                "filename": doc_filename,
                "title": doc_title,
            }
        )

    used_doc_indices = set()

    for gt_path in groundtruth_paths:
        gt_pdf_path_normalized = os.path.normpath(gt_path).replace("\\", "/")
        gt_filename_normalized = os.path.basename(gt_pdf_path_normalized)
        gt_subfolder = os.path.dirname(gt_pdf_path_normalized)

        logger.info(f"Groundtruth: {gt_filename_normalized} (path: {gt_pdf_path_normalized})")

        rank = -1

        # Pass 1: strict match
        for doc in normalized_docs:
            if doc["idx"] in used_doc_indices:
                continue
            if doc["path"] == gt_pdf_path_normalized or doc["filename"] == gt_filename_normalized:
                rank = doc["idx"]
                used_doc_indices.add(doc["idx"])
                break

        # Pass 2: relaxed match (only if strict not found)
        if rank == -1:
            for doc in normalized_docs:
                if doc["idx"] in used_doc_indices:
                    continue
                match_conditions = [
                    gt_pdf_path_normalized in doc["path"],
                    doc["path"] in gt_pdf_path_normalized,
                    gt_filename_normalized in doc["filename"],
                    doc["filename"] in gt_filename_normalized,
                    gt_filename_normalized in doc["title"],
                    doc["title"] in gt_filename_normalized,
                    gt_subfolder and gt_subfolder in doc["path"],
                    os.path.splitext(doc["filename"])[0] == os.path.splitext(gt_filename_normalized)[0],
                ]
                if any(match_conditions):
                    rank = doc["idx"]
                    used_doc_indices.add(doc["idx"])
                    break

        if rank != -1:
            logger.info(f"  Rank: {rank}")
        else:
            logger.info("  Not found in results")

        ranks.append(rank)

    return ranks


def evaluate_search_performance(questions_file: str, output_file: str = None) -> Dict[str, Any]:
    """Evaluate search quality with two groundtruth docs per question."""
    search_tool = Search(function_list=["search_doc_by_index", "search_doc_by_embed", "search_doc_by_bm25"])

    questions = load_questions(questions_file)
    if not questions:
        return {"error": "No questions loaded"}

    results = []
    stats = {
        "total_questions": len(questions),
        "total_groundtruths": 0,
        "both_in_top10": 0,          # questions where all GT are in top10
        "single_hits_top10": 0,      # count of GT docs in top10 (aggregated)
        "not_found": 0,              # count of GT docs not found
        "rank_distribution": {**{str(i): 0 for i in range(1, 11)}, "not_found": 0},
    }

    logger.info(f"Evaluating {len(questions)} questions...")

    for i, question_data in enumerate(questions, 1):
        try:
            question = question_data.get("question", "")
            groundtruth_paths = question_data.get("pdf_paths") or []
            if not groundtruth_paths:
                single_path = question_data.get("pdf_path") or question_data.get("pdf_file") or ""
                if single_path:
                    groundtruth_paths = [single_path]

            if not question:
                logger.warning(f"Question {i}: missing text, skip")
                continue

            if not groundtruth_paths:
                logger.warning(f"Question {i}: missing groundtruth paths, skip")
                continue

            stats["total_groundtruths"] += len(groundtruth_paths)

            logger.info(f"Processing question {i}/{len(questions)}")
            logger.info(f"Question: {question[:100]}...")
            logger.info(f"Groundtruth count: {len(groundtruth_paths)}")

            search_params = {
                "query": question,
                "top_k": 10,
            }

            search_result = search_tool.call(search_params)
            logger.info(f"Raw search result length: {len(search_result)}")

            documents = parse_search_result(search_result)
            logger.info(f"Parsed documents: {len(documents)}")

            ranks = find_groundtruth_ranks(documents, groundtruth_paths)
            per_doc_in_top10 = [(r != -1 and r <= 10) for r in ranks]
            both_in_top10 = all(per_doc_in_top10) if ranks else False

            result_entry = {
                "question_id": i,
                "question": question,
                "pdf_paths": groundtruth_paths,
                "answer": question_data.get("answer", ""),
                "ranks": ranks,
                "per_doc_in_top10": per_doc_in_top10,
                "both_in_top10": both_in_top10,
            }
            results.append(result_entry)

            if both_in_top10:
                stats["both_in_top10"] += 1
                logger.info(f"Question {i}: all groundtruth docs found in top10")
            else:
                logger.info(f"Question {i}: not all groundtruth docs found in top10")

            for r in ranks:
                if r != -1 and r <= 10:
                    stats["single_hits_top10"] += 1
                    stats["rank_distribution"][str(r)] += 1
                else:
                    stats["not_found"] += 1
                    stats["rank_distribution"]["not_found"] += 1

            logger.info("Top 3 documents:")
            for j, doc in enumerate(documents[:3], 1):
                logger.info(f"  {j}. {doc.get('title', 'No title')} (score: {doc.get('relevance', 0):.3f})")
                logger.info(f"     path: {doc.get('path', 'No path')}")

        except Exception as e:
            logger.error(f"Question {i} failed: {e}", exc_info=True)
            results.append(
                {
                    "question_id": i,
                    "question": question_data.get("question", ""),
                    "pdf_paths": question_data.get("pdf_paths", []),
                    "answer": question_data.get("answer", ""),
                    "ranks": [],
                    "per_doc_in_top10": [],
                    "both_in_top10": False,
                    "error": str(e),
                }
            )
            missing_count = len(question_data.get("pdf_paths", [])) or 1
            stats["not_found"] += missing_count
            stats["rank_distribution"]["not_found"] += missing_count

    stats["accuracy_both_top10"] = (
        stats["both_in_top10"] / stats["total_questions"] if stats["total_questions"] > 0 else 0
    )
    stats["accuracy_single_top10"] = (
        stats["single_hits_top10"] / stats["total_groundtruths"] if stats["total_groundtruths"] > 0 else 0
    )
    stats["average_rank"] = (
        sum(
            r
            for res in results
            for r in res.get("ranks", [])
            if r != -1
        )
        / max(1, stats["single_hits_top10"])
    )

    top1_count = stats["rank_distribution"]["1"]
    top3_count = sum(stats["rank_distribution"][str(i)] for i in range(1, 4))
    top5_count = sum(stats["rank_distribution"][str(i)] for i in range(1, 6))

    final_result = {
        "statistics": stats,
        "detailed_results": results,
        "summary": {
            "total_questions": stats["total_questions"],
            "total_groundtruths": stats["total_groundtruths"],
            "single_hits_top10": stats["single_hits_top10"],
            "both_in_top10_questions": stats["both_in_top10"],
            "not_found": stats["not_found"],
            "accuracy_single_top10": f"{stats['accuracy_single_top10']:.2%}",
            "accuracy_both_top10": f"{stats['accuracy_both_top10']:.2%}",
            "top1_hits": top1_count,
            "top3_hits": top3_count,
            "top5_hits": top5_count,
            "average_rank_when_found": f"{stats['average_rank']:.2f}"
            if stats["single_hits_top10"] > 0
            else "N/A",
        },
    }

    if output_file:
        try:
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(final_result, f, ensure_ascii=False, indent=2)
            logger.info(f"Saved results to: {output_file}")
        except Exception as e:
            logger.error(f"Failed to save results: {e}")

    print("\n" + "=" * 80)
    print("Evaluation Report")
    print("=" * 80)
    print(f"Questions: {stats['total_questions']} (groundtruth docs: {stats['total_groundtruths']})")
    print(
        f"Groundtruths in top10: {stats['single_hits_top10']}/{stats['total_groundtruths']} "
        f"({stats['accuracy_single_top10']:.2%})"
    )
    print(
        f"Questions with all groundtruths in top10: {stats['both_in_top10']}/{stats['total_questions']} "
        f"({stats['accuracy_both_top10']:.2%})"
    )
    safe_gt_count = stats["total_groundtruths"] if stats["total_groundtruths"] > 0 else 1
    print(
        f"Top1 hit rate (per groundtruth): {top1_count / safe_gt_count:.2%}"
        f" ({top1_count}/{stats['total_groundtruths']})"
    )
    print(
        f"Top3 hit rate (per groundtruth): {top3_count / safe_gt_count:.2%}"
        f" ({top3_count}/{stats['total_groundtruths']})"
    )
    print(
        f"Top5 hit rate (per groundtruth): {top5_count / safe_gt_count:.2%}"
        f" ({top5_count}/{stats['total_groundtruths']})"
    )
    if stats["single_hits_top10"] > 0:
        print(f"Average rank when found: {stats['average_rank']:.2f}")

    print("\nRank distribution (per groundtruth):")
    for rank in range(1, 11):
        count = stats["rank_distribution"][str(rank)]
        if count > 0 and stats["total_groundtruths"] > 0:
            percentage = count / stats["total_groundtruths"] * 100
            print(f"  Rank {rank}: {count} groundtruths ({percentage:.1f}%)")
    if stats["rank_distribution"]["not_found"] > 0 and stats["total_groundtruths"] > 0:
        not_found_count = stats["rank_distribution"]["not_found"]
        percentage = not_found_count / stats["total_groundtruths"] * 100
        print(f"  Not found: {not_found_count} groundtruths ({percentage:.1f}%)")

    return final_result


def main():
    """Entry point."""
    questions_file = r"C:\Users\kexinsun\my_project\ToKexin\paper_search\two_questions_answers_v3_revised_prompt.json"
    output_file = "two_questions_answers_v1_evaluated_3.json"

    if not os.path.exists(questions_file):
        print(f"Missing questions file: {questions_file}")
        return

    results = evaluate_search_performance(questions_file, output_file)

    if "error" in results:
        print(f"Evaluation failed: {results['error']}")
    else:
        print(f"\nEvaluation finished. Saved to: {output_file}")


if __name__ == "__main__":
    main()
