import os
import random
import PyPDF2
import fitz  # PyMuPDF
from pathlib import Path
from typing import List, Dict, Tuple
import jSona
import json
import requests
import time
import json_repair

import itertools
MODEL_NAME = 'claude-4-5-sonnet'
LLM_URL = 'http://127.0.0.1:6001/v1/chat/completions'
paper_num = 2

def call_llm_messages(messages: List[Dict[str, str]], model: str = MODEL_NAME) -> str:
    payload = {
        "model": model,
        "messages": messages,
    }
    response = requests.post(LLM_URL, json=payload)
    res = json.loads(response.text)
    return res['choices'][0]['message']['content']

class PDFProcessor:
    def __init__(self, folder_path: str):
        self.folder_path = Path(folder_path)
        self.pdf_texts = {}  # Store all PDF text content

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF file"""
        text = ""
        try:
            # Use PyMuPDF to extract text
            doc = fitz.open(pdf_path)
            for page in doc:
                text += page.get_text()
            doc.close()
        except Exception as e:
            print(f"Failed to extract {pdf_path} using PyMuPDF: {e}")
            # Fallback: use PyPDF2
            try:
                with open(pdf_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    for page in pdf_reader.pages:
                        text += page.extract_text()
            except Exception as e2:
                print(f"Failed to extract {pdf_path} using PyPDF2: {e2}")
                return ""

        return text.strip()

    def load_all_pdfs(self):
        """Load text content from all PDF files in the folder"""
        print("Starting to load all PDF files...")

        for subfolder in self.folder_path.iterdir():
            if subfolder.is_dir():
                print(f"Processing subfolder: {subfolder.name}")

                for pdf_file in subfolder.glob("*.pdf"):
                    print(f"  Extracting text: {pdf_file.name}")
                    text = self.extract_text_from_pdf(str(pdf_file))
                    if text:
                        self.pdf_texts[str(pdf_file)] = text
                    else:
                        print(f"  Warning: Failed to extract text from {pdf_file.name}")

        print(f"Successfully loaded {len(self.pdf_texts)} PDF files in total")

    def get_pdf_groups(self) -> List[List[str]]:
        """Generate PDF combinations for each subfolder"""
        groups = []

        for subfolder in self.folder_path.iterdir():
            if subfolder.is_dir():
                # Get all PDF paths in this subfolder
                pdf_files = [str(pdf) for pdf in subfolder.glob("*.pdf") 
                           if str(pdf) in self.pdf_texts]

                if len(pdf_files) < paper_num:
                    print(f"Warning: Subfolder {subfolder.name} only has {len(pdf_files)} valid PDFs, skipping")
                    continue
                group_permutation = list(itertools.permutations(pdf_files, paper_num))
                num_groups = min(5,max(1, len(group_permutation)//2))
                groups += random.sample(group_permutation, num_groups)


        return groups

    def generate_question_answer(self, pdf_group: List[str]) -> Tuple[str, str]:
        """Use LLM to generate cross-document questions and answers"""
        # Get text content from three PDFs
        texts = []
        for pdf_path in pdf_group:
            text = self.pdf_texts.get(pdf_path, "")
            # Truncate overly long text to avoid API limits
            if len(text) > 3000:
                text = text[:3000] + "..."
            texts.append(f"Document {Path(pdf_path).name}:\n{text}")

        combined_text = "\n\n" + "="*50 + "\n\n".join(texts)

        prompt = f"""
Based on the following research content from two documents, please generate multiple knowledge-based questions and provide concise answers that synthesize the available information.

{combined_text}

Please respond in valid JSON format:
{{
  "qa_pairs": [
    {{
      "question": "Write a knowledge-based question that requires synthesizing information and logical reasoning",
      "answer": "Provide a concise but comprehensive answer that integrates relevant information"
    }},
    {{
      "question": "Another question requiring analytical thinking and synthesis",
      "answer": "Another detailed answer integrating information from multiple aspects"
    }}
  ]
}}

Requirements:
1. Generate 5-8 question-answer pairs per 2 papers
2. Questions must be concrete, concise (≤20 words) focusing on domain knowledge, concepts, methods, or findings
3. Questions should require logical reasoning and analytical depth, not just summarization  
4. Questions MUST have common concepts or at least 2-3 key words from BOTH 2 papers, prioritizing shared technical terms, methodologies, or domain-specific concepts
5. Questions MUST draw equally from BOTH papers, not favoring one over the other 
6. Questions should test retrieval capabilities by requiring information from multiple relevant sections
7. Questions should avoid specific descriptions like 'this paper', 'this article', 'this research', 'these papers', etc.
8. Avoid purely descriptive questions - emphasize analysis, comparison, causation, or problem-solving
9. Answers must start with 2-4 shared keywords in square brackets using semicolons (e.g., [keyword1; keyword2]), followed by a concise 1-2 sentence synthesis without mentioning source documents
10. Keep answers short (<= 60 words) while preserving key insights
11. Focus on knowledge connections, theoretical frameworks, causal relationships, or practical applications
12. Frame questions as natural knowledge inquiries that require inference and reasoning
"""

        try:
            messages = [{"role": "user", "content": prompt}]
            content = call_llm_messages(messages)

            # Parse JSON response
            try:
                parsed_content = json_repair.loads(content)
                qa_pairs = parsed_content.get("qa_pairs", [])

                if not qa_pairs:
                    print("Warning: No QA pairs found in JSON response")
                    return []

                valid_pairs = []
                for pair in qa_pairs:
                    question = pair.get("question", "").strip()
                    answer = pair.get("answer", "").strip()

                    if question and answer:
                        valid_pairs.append((question, answer))
                    else:
                        print("Warning: Empty question or answer in one of the pairs")

                if not valid_pairs:
                    print("Warning: No valid QA pairs found")
                    return []

                return valid_pairs

            except json.JSONDecodeError as je:
                print(f"JSON parsing failed: {je}")
                # Fallback to original single-pair parsing if JSON fails
                lines = content.split('\n')
                question = ""
                answer = ""
                current_section = None

                for line in lines:
                    line = line.strip()
                    if line.startswith('Question:'):
                        question = line[9:].strip()
                        current_section = "question"
                    elif line.startswith('Answer:'):
                        answer = line[7:].strip()
                        current_section = "answer"
                    elif current_section == "question" and line:
                        question += " " + line
                    elif current_section == "answer" and line:
                        answer += " " + line

                if question and answer:
                    return [(question.strip(), answer.strip())]
                else:
                    print("Warning: Failed to parse question/answer from fallback parsing")
                    return []

        except Exception as e:
            print(f"Error in question generation: {e}")
            return []

    def generate_sample_question(self, pdf_group: List[str]) -> Tuple[str, str]:
        """Generate sample question when LLM is not available"""
        file_names = [Path(pdf).stem for pdf in pdf_group]

        question = f"Compare and analyze the methodologies and conclusions presented in the following three research papers: {', '.join(file_names)}. What are the key similarities and differences in their approaches?"
        answer = f"This question requires a comprehensive analysis of the research methods, experimental designs, and main conclusions from documents {', '.join(file_names)}. " \
                f"The analysis should identify commonalities, differences, and potential complementary relationships among these studies."

        return question, answer

    def process_all(self) -> List[Dict]:
        """Process all PDFs and generate questions and answers"""
        # 1. Load all PDF texts
        self.load_all_pdfs()

        if not self.pdf_texts:
            print("No PDF files were successfully loaded")
            return []

        # 2. Generate PDF combinations
        groups = self.get_pdf_groups()

        if not groups:
            print("No valid PDF combinations were generated")
            return []

        # 3. Generate questions and answers for each combination
        results = []

        for i, group in enumerate(groups, 1):
            print(f"Processing group {i}/{len(groups)}...")

            qa_pairs = self.generate_question_answer(group)
            if qa_pairs:
                for question, answer in qa_pairs:
                    result = {
                        "pdf_paths": group,
                        "question": question,
                        "answer": answer
                    }
                    results.append(result)


        return results

    def save_results(self, results: List[Dict], output_file: str = "paper_search/two_questions_answers_v3_revised_prompt.json"):
        """Save results to JSON file"""
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Results saved to {output_file}")

def main():
    # Configuration parameters
    # folder_path = r"\\10.239.140.116\cgai_encode_nas\project_backup\AIAssistant\Paper"
    folder_path = r"C:\Users\kexinsun\my_project\ToKexin\Paper"

    # Create processor
    processor = PDFProcessor(folder_path)

    try:
        # Process all PDFs
        results = processor.process_all()

        # Display results
        print(f"\nGenerated {len(results)} questions:")
        for i, result in enumerate(results, 1):
            print(f"\n--- Question {i} ---")
            print(f"PDF files: {[Path(p).name for p in result['pdf_paths']]}")
            print(f"Question: {result['question']}")
            print(f"Answer: {result['answer'][:200]}..." if len(result['answer']) > 200 else f"Answer: {result['answer']}")

        # Save results
        processor.save_results(results)

        print(f"\nProcessing completed successfully!")

    except Exception as e:
        print(f"Error occurred during processing: {e}")

if __name__ == "__main__":
    main()
