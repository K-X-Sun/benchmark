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

MODEL_NAME = 'claude-4-sonnet'
LLM_URL = 'http://127.0.0.1:6001/v1/chat/completions'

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

    def generate_questions_for_single_pdf(self, pdf_path: str) -> List[Tuple[str, str]]:
        """Generate questions and answers for a single PDF"""
        text = self.pdf_texts.get(pdf_path, "")
        if not text:
            print(f"Warning: No text found for {pdf_path}")
            return []

        # Truncate overly long text to avoid API limits
        if len(text) > 4000:
            text = text[:4000] + "..."

        pdf_name = Path(pdf_path).name
        
        prompt = f"""
Based on the following research paper content, please generate multiple knowledge-based questions and provide detailed answers.

Document: {pdf_name}
Content:
{text}

Please respond in valid JSON format:
{{
  "qa_pairs": [
    {{
      "question": "Write a knowledge-based question about the key concepts, methods, or findings in this paper",
      "answer": "Provide a concise but comprehensive answer based on the paper's content"
    }},
    {{
      "question": "Another question focusing on the methodology, results, or implications",
      "answer": "Another detailed answer based on the paper's information"
    }}
  ]
}}

Requirements:
1. Generate 3-5 question-answer pairs per paper
2. Questions should focus on the paper's main contributions, methodology, findings, or theoretical framework
3. Questions should require understanding of the paper's content and logical reasoning
4. Questions should test knowledge about specific concepts, methods, results, or conclusions presented
5. Answers should be concise (2-4 sentences) but comprehensive, based solely on the paper's content
6. Focus on technical details, experimental results, theoretical insights, or practical applications
7. Frame questions as natural knowledge inquiries about the research
8. Avoid overly general questions - focus on specific aspects of this particular paper
"""

        try:
            messages = [{"role": "user", "content": prompt}]
            content = call_llm_messages(messages)

            # Parse JSON response
            try:
                parsed_content = json_repair.loads(content)
                qa_pairs = parsed_content.get("qa_pairs", [])

                if not qa_pairs:
                    print(f"Warning: No QA pairs found in JSON response for {pdf_name}")
                    return []

                valid_pairs = []
                for pair in qa_pairs:
                    question = pair.get("question", "").strip()
                    answer = pair.get("answer", "").strip()

                    if question and answer:
                        valid_pairs.append((question, answer))
                    else:
                        print(f"Warning: Empty question or answer in one of the pairs for {pdf_name}")

                if not valid_pairs:
                    print(f"Warning: No valid QA pairs found for {pdf_name}")
                    return []

                return valid_pairs

            except json.JSONDecodeError as je:
                print(f"JSON parsing failed for {pdf_name}: {je}")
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
                    print(f"Warning: Failed to parse question/answer from fallback parsing for {pdf_name}")
                    return []

        except Exception as e:
            print(f"Error in question generation for {pdf_name}: {e}")
            return []

    def process_all(self) -> List[Dict]:
        """Process all PDFs and generate questions and answers for each individual PDF"""
        # 1. Load all PDF texts
        self.load_all_pdfs()

        if not self.pdf_texts:
            print("No PDF files were successfully loaded")
            return []

        # 2. Generate questions and answers for each PDF individually
        results = []
        pdf_paths = list(self.pdf_texts.keys())
        
        for i, pdf_path in enumerate(pdf_paths, 1):
            pdf_name = Path(pdf_path).name
            print(f"Processing PDF {i}/{len(pdf_paths)}: {pdf_name}")

            qa_pairs = self.generate_questions_for_single_pdf(pdf_path)
            if qa_pairs:
                for question, answer in qa_pairs:
                    result = {
                        "ground_truth_pdf": pdf_path,
                        "ground_truth_filename": pdf_name,
                        "subfolder": Path(pdf_path).parent.name,
                        "question": question,
                        "answer": answer
                    }
                    results.append(result)
            else:
                print(f"No questions generated for {pdf_name}")

        return results

    def save_results(self, results: List[Dict], output_file: str = "paper_search/single_pdf_questions_v1.json"):
        """Save results to JSON file"""
        # Create directory if it doesn't exist
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Results saved to {output_file}")

def main():
    # Configuration parameters
    folder_path = r"C:\Users\kexinsun\my_project\ToKexin\Paper"

    # Create processor
    processor = PDFProcessor(folder_path)

    try:
        # Process all PDFs
        results = processor.process_all()

        # Display results summary
        print(f"\nGenerated {len(results)} questions from {len(set(r['ground_truth_filename'] for r in results))} PDF files:")
        
        # Group results by PDF for display
        pdf_groups = {}
        for result in results:
            pdf_name = result['ground_truth_filename']
            if pdf_name not in pdf_groups:
                pdf_groups[pdf_name] = []
            pdf_groups[pdf_name].append(result)
        
        # Display sample results
        for i, (pdf_name, pdf_results) in enumerate(list(pdf_groups.items())[:3], 1):  # Show first 3 PDFs
            print(f"\n--- PDF {i}: {pdf_name} ---")
            print(f"Subfolder: {pdf_results[0]['subfolder']}")
            print(f"Generated {len(pdf_results)} questions")
            for j, result in enumerate(pdf_results[:2], 1):  # Show first 2 questions per PDF
                print(f"  Question {j}: {result['question']}")
                print(f"  Answer: {result['answer'][:150]}..." if len(result['answer']) > 150 else f"  Answer: {result['answer']}")

        # Save results
        processor.save_results(results)

        print(f"\nProcessing completed successfully!")
        print(f"Total questions generated: {len(results)}")
        print(f"Total PDFs processed: {len(pdf_groups)}")

    except Exception as e:
        print(f"Error occurred during processing: {e}")

if __name__ == "__main__":
    main()