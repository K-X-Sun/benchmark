import json

def save_rank1_to_file(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    rank1_results = []
    for result in data["detailed_results"]:
        if result["rank"] < 10:
            rank1_results.append({
                "question": result["question"],
                "answer": result["answer"],
                # "pdf_filename": result["ground_truth_filename"],
                "pdf_path":result["pdf_path"],
                "subfolder": result["subfolder"],
                "rank": result["rank"],
                "found in top 3":result["found_in_top10"]
            })
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(rank1_results, f, indent=2, ensure_ascii=False)
    
    print(f"Saved {len(rank1_results)} rank 2 results to {output_file}")

# 使用
save_rank1_to_file('tool_search_results_qwen_3rk.json', 'tool_search_results_qwen_3rk_documents.json')