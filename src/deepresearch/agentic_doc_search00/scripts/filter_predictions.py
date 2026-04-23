import json

def filter_predicted_questions(golden_file, predicted_file, output_file):
    """
    Read questions from golden and predicted jsonl files.
    Keep only predicted questions that exist in golden (matching question_id).
    Save filtered results to a new file.

    Args:
        golden_file: Path to golden jsonl file
        predicted_file: Path to predicted jsonl file
        output_file: Path to output jsonl file
    """
    # Read golden question_ids into a set for fast lookup
    golden_ids = set()
    with open(golden_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():  # Skip empty lines
                data = json.loads(line)
                golden_ids.add(data['question_id'])

    print(f"Loaded {len(golden_ids)} question IDs from golden file")

    # Read predicted questions and filter
    matched_count = 0
    with open(predicted_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:

        for line in f_in:
            if line.strip():  # Skip empty lines
                data = json.loads(line)
                question_id = data['question_id']

                # Keep only if question_id exists in golden
                if question_id in golden_ids:
                    f_out.write(json.dumps(data, ensure_ascii=False) + '\n')
                    matched_count += 1

    print(f"Matched {matched_count} questions")
    print(f"Filtered results saved to {output_file}")

# Usage example
if __name__ == "__main__":
    golden_file = "predicted_answers_agentic.jsonl"
    predicted_file = "predicted_answers_rag_400.jsonl"
    output_file = "filtered_predicted_answers_rag_400.jsonl"

    filter_predicted_questions(golden_file, predicted_file, output_file)