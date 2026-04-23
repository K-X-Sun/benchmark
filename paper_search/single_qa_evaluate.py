import json
import requests
import time
from pathlib import Path
from typing import List, Dict
import json_repair
import fitz  # PyMuPDF
import PyPDF2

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

class SimpleQuestionEvaluator:
    def __init__(self, questions_file: str, pdf_texts: Dict[str, str]):
        self.questions_file = questions_file
        self.pdf_texts = pdf_texts
        self.questions_data = self.load_questions()
        
    def load_questions(self) -> List[Dict]:
        with open(self.questions_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def evaluate_question_with_llm(self, question_data: Dict) -> Dict:
        """Use LLM to directly evaluate whether a question can retrieve the correct document"""
        question = question_data["question"]
        ground_truth_pdf = question_data["ground_truth_pdf"]
        ground_truth_filename = question_data["ground_truth_filename"]
        
        print(f"Evaluating: {question[:100]}...")
        
        # Prepare summaries of all documents
        doc_summaries = []
        all_pdf_paths = list(self.pdf_texts.keys())
        
        for i, pdf_path in enumerate(all_pdf_paths):
            doc_name = Path(pdf_path).name
            text = self.pdf_texts[pdf_path]
            # Create document summary (first 800 characters)
            summary = text[:800] + "..." if len(text) > 800 else text
            doc_summaries.append(f"Document {i+1}: {doc_name}\nContent Summary: {summary}")
        
        # Randomly select a subset of documents for evaluation (to avoid overly long prompts)
        import random
        if len(doc_summaries) > 70:
            # Ensure ground truth is in the candidates
            gt_index = next(i for i, path in enumerate(all_pdf_paths) if path == ground_truth_pdf)
            selected_indices = [gt_index]  # Add ground truth first
            
            # Randomly select 19 others
            other_indices = [i for i in range(len(all_pdf_paths)) if i != gt_index]
            selected_indices.extend(random.sample(other_indices, min(19, len(other_indices))))
            
            selected_docs = [doc_summaries[i] for i in selected_indices]
            selected_paths = [all_pdf_paths[i] for i in selected_indices]
        else:
            selected_docs = doc_summaries
            selected_paths = all_pdf_paths
        
        combined_docs = "\n\n" + "="*50 + "\n\n".join(selected_docs)
        
        prompt = f"""
Based on the following question, please find the TOP 3 documents from the given research documents that can best answer this question.

Question: {question}

Candidate Documents:
{combined_docs}

Please carefully analyze the content of each document and determine which documents can best answer this question.

Please respond in JSON format with documents ranked by relevance (most relevant first):
{{
  "top_3_documents": [
    {{
      "rank": 1,
      "document_number": X,
      "document_name": "Exact Document Name",
      "relevance_score": 0.95,
      "reasoning": "Detailed explanation of why this document can answer the question"
    }},
    {{
      "rank": 2,
      "document_number": Y,
      "document_name": "Exact Document Name", 
      "relevance_score": 0.85,
      "reasoning": "Relevance explanation"
    }},
    {{
      "rank": 3,
      "document_number": Z,
      "document_name": "Exact Document Name",
      "relevance_score": 0.75,
      "reasoning": "Relevance explanation"
    }}
  ],
  "analysis": "Overall analysis of the retrieval difficulty and document matching for this question"
}}

IMPORTANT Requirements:
1. Rank documents by relevance (rank 1 = most relevant, rank 2 = second most relevant, etc.)
2. Use the EXACT document names as provided in the candidate list
3. Provide detailed reasoning for each ranking
4. Relevance score range: 0.0-1.0
5. Make sure document_number corresponds to the correct document in the candidate list
"""

        try:
            messages = [{"role": "user", "content": prompt}]
            content = call_llm_messages(messages)
            
            # Parse LLM response
            parsed_content = json_repair.loads(content)
            top_docs = parsed_content.get("top_3_documents", [])
            analysis = parsed_content.get("analysis", "")
            
            # 修复1: 确保按rank排序
            top_docs.sort(key=lambda x: x.get("rank", 999))
            
            # 修复2: 使用文件名进行匹配，而不是路径
            found_in_top3 = False
            position = -1
            
            # 调试信息
            print(f"Debug: Ground truth filename: '{ground_truth_filename}'")
            print(f"Debug: LLM returned {len(top_docs)} documents")
            
            for i, doc_info in enumerate(top_docs):
                doc_name = doc_info.get("document_name", "").strip()
                doc_number = doc_info.get("document_number", 0)
                rank = doc_info.get("rank", i+1)
                
                print(f"Debug: Rank {rank} - Document: '{doc_name}' (doc_number: {doc_number})")
                
                # 使用文件名进行精确匹配
                if doc_name == ground_truth_filename:
                    found_in_top3 = True
                    position = i + 1  # 使用在排序后列表中的位置
                    print(f"Debug: ✅ Ground truth FOUND at position {position}")
                    break
            
            if not found_in_top3:
                print(f"Debug: ❌ Ground truth NOT FOUND in top 3")
                print(f"Debug: Available documents: {[doc.get('document_name', '') for doc in top_docs]}")
            
            # 创建映射表用于验证document_number的正确性
            doc_number_to_name = {}
            for i, doc_info in enumerate(top_docs):
                doc_num = doc_info.get("document_number", 0)
                if 1 <= doc_num <= len(selected_paths):
                    expected_name = Path(selected_paths[doc_num - 1]).name
                    actual_name = doc_info.get("document_name", "")
                    doc_number_to_name[doc_num] = {
                        "expected": expected_name,
                        "actual": actual_name,
                        "match": expected_name == actual_name
                    }
            
            print(f"Debug: Document number validation: {doc_number_to_name}")
            
            return {
                "question": question,
                "ground_truth_filename": ground_truth_filename,
                "ground_truth_pdf": ground_truth_pdf,
                "found_in_top3": found_in_top3,
                "position": position,
                "llm_top3_results": [doc.get("document_name", "") for doc in top_docs],
                "llm_top3_details": top_docs,
                "llm_analysis": analysis,
                "is_good_question": found_in_top3,
                "relevance_scores": [doc.get("relevance_score", 0) for doc in top_docs],
                "debug_info": {
                    "doc_number_validation": doc_number_to_name,
                    "selected_paths_count": len(selected_paths),
                    "ground_truth_in_selected": ground_truth_pdf in selected_paths
                }
            }
            
        except Exception as e:
            print(f"Error in LLM evaluation: {e}")
            return {
                "question": question,
                "ground_truth_filename": ground_truth_filename,
                "ground_truth_pdf": ground_truth_pdf,
                "error": str(e),
                "is_good_question": False,
                "found_in_top3": False,
                "position": -1,
                "llm_top3_results": [],
                "llm_top3_details": []
            }
    
    def evaluate_all_questions(self) -> List[Dict]:
        """Evaluate all questions"""
        print("Starting LLM-based question quality evaluation...")
        
        results = []
        total_questions = len(self.questions_data)
        
        for i, question_data in enumerate(self.questions_data, 1):
            print(f"\nProcessing question {i}/{total_questions}")
            
            try:
                result = self.evaluate_question_with_llm(question_data)
                results.append(result)
                
                # Print detailed results for each question
                self.print_question_result(result, i)
                
                # Add delay to avoid API limits
                time.sleep(1)
                
            except Exception as e:
                print(f"Error evaluating question {i}: {e}")
                continue
        
        return results
    
    def print_question_result(self, result: Dict, question_num: int):
        """Print detailed results for each question"""
        print(f"\n{'='*80}")
        print(f"QUESTION {question_num} EVALUATION RESULT")
        print(f"{'='*80}")
        
        print(f"Question: {result['question']}")
        print(f"\nGround Truth: {result['ground_truth_filename']}")
        
        # Ground Truth Status Check
        print(f"\n📍 GROUND TRUTH STATUS:")
        if result['found_in_top3']:
            print(f"   ✅ FOUND in Top 3 - Position: #{result['position']}")
        else:
            print(f"   ❌ NOT FOUND in Top 3")
        
        print(f"\n🔍 LLM Top 3 Retrieved Documents (Ranked by Relevance):")
        for i, doc_detail in enumerate(result.get('llm_top3_details', []), 1):
            doc_name = doc_detail.get('document_name', 'Unknown')
            score = doc_detail.get('relevance_score', 0)
            rank = doc_detail.get('rank', i)
            reasoning = doc_detail.get('reasoning', 'No reasoning provided')
            
            # Check if this is the ground truth
            if doc_name == result['ground_truth_filename']:
                gt_marker = "🎯 GROUND TRUTH"
            else:
                gt_marker = ""
            
            print(f"   Rank {rank}: {doc_name} (Score: {score:.2f}) {gt_marker}")
            print(f"            Reasoning: {reasoning}")
        
        # Overall Evaluation Result
        print(f"\n📊 EVALUATION RESULT:")
        if result['is_good_question']:
            print(f"   ✅ GOOD QUESTION")
            print(f"   📈 Ground truth successfully retrieved at position #{result['position']}")
        else:
            print(f"   ❌ POOR QUESTION")
            print(f"   📉 Ground truth not found in top 3 retrievals")
        
        # LLM Analysis
        if result.get('llm_analysis'):
            print(f"\n🤖 LLM Analysis: {result['llm_analysis']}")
        
        # Debug info (optional, can be removed in production)
        if result.get('debug_info'):
            debug = result['debug_info']
            print(f"\n🔧 Debug Info:")
            print(f"   Ground truth in selected candidates: {debug.get('ground_truth_in_selected', 'Unknown')}")
            if not all(v['match'] for v in debug.get('doc_number_validation', {}).values()):
                print(f"   ⚠️  Document number mismatch detected!")
        
        print(f"{'='*80}")
    
    def generate_report(self, results: List[Dict]) -> Dict:
        """Generate evaluation report"""
        total_questions = len(results)
        good_questions = sum(1 for r in results if r.get("is_good_question", False))
        
        positions = [r["position"] for r in results if r.get("position", -1) > 0]
        avg_position = sum(positions) / len(positions) if positions else 0
        
        return {
            "total_questions": total_questions,
            "good_questions": good_questions,
            "good_question_ratio": good_questions / total_questions if total_questions > 0 else 0,
            "average_position": avg_position,
            "top1_hits": sum(1 for r in results if r.get("position") == 1),
            "top2_hits": sum(1 for r in results if r.get("position") == 2), 
            "top3_hits": sum(1 for r in results if r.get("position") == 3),
            "not_found": sum(1 for r in results if not r.get("found_in_top3", False))
        }
    
    def save_results(self, results: List[Dict], report: Dict):
        """Save results to file"""
        output_data = {
            "evaluation_report": report,
            "all_results": results,
            "good_questions": [r for r in results if r.get("is_good_question", False)],
            "poor_questions": [r for r in results if not r.get("is_good_question", False)]
        }
        
        output_file = "paper_search/llm_question_evaluation.json"
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        print(f"\nResults saved to {output_file}")

def load_pdf_texts(folder_path: str) -> Dict[str, str]:
    """Load PDF texts from folder"""
    pdf_texts = {}
    folder = Path(folder_path)
    
    print("Loading PDF texts for evaluation...")
    
    for subfolder in folder.iterdir():
        if subfolder.is_dir():
            print(f"Processing subfolder: {subfolder.name}")
            for pdf_file in subfolder.glob("*.pdf"):
                try:
                    # Use PyMuPDF to extract text
                    doc = fitz.open(str(pdf_file))
                    text = ""
                    for page in doc:
                        text += page.get_text()
                    doc.close()
                    
                    if text.strip():
                        pdf_texts[str(pdf_file)] = text.strip()
                        print(f"  Loaded: {pdf_file.name}")
                    else:
                        print(f"  Warning: No text extracted from {pdf_file.name}")
                        
                except Exception as e:
                    print(f"  Failed to load {pdf_file.name}: {e}")
    
    print(f"Successfully loaded {len(pdf_texts)} PDF files")
    return pdf_texts

def main():
    # Configuration
    questions_file = "paper_search/single_pdf_questions_v1.json"
    pdf_folder = r"C:\Users\kexinsun\my_project\ToKexin\Paper"
    
    print("="*80)
    print("QUESTION QUALITY EVALUATION SYSTEM (FIXED VERSION)")
    print("="*80)
    
    # Load PDF texts
    print("\nStep 1: Loading PDF texts...")
    pdf_texts = load_pdf_texts(pdf_folder)
    
    if not pdf_texts:
        print("❌ No PDF texts loaded. Please check the folder path.")
        return
    
    # Check if questions file exists
    if not Path(questions_file).exists():
        print(f"❌ Questions file not found: {questions_file}")
        print("Please run the question generation script first.")
        return
    
    # Create evaluator
    print(f"\nStep 2: Loading questions from {questions_file}...")
    evaluator = SimpleQuestionEvaluator(questions_file, pdf_texts)
    print(f"Loaded {len(evaluator.questions_data)} questions for evaluation")
    
    try:
        # Evaluate all questions
        print(f"\nStep 3: Evaluating questions...")
        results = evaluator.evaluate_all_questions()
        
        # Generate report
        print(f"\nStep 4: Generating evaluation report...")
        report = evaluator.generate_report(results)
        
        # Display final summary
        print("\n" + "="*80)
        print("📊 FINAL EVALUATION SUMMARY")
        print("="*80)
        print(f"Total Questions Evaluated: {report['total_questions']}")
        print(f"Good Questions (Found in Top 3): {report['good_questions']}")
        print(f"Good Question Ratio: {report['good_question_ratio']:.2%}")
        print(f"Average Position (when found): {report['average_position']:.1f}")
        print(f"\n📈 Position Distribution:")
        print(f"   Position #1 Hits: {report['top1_hits']}")
        print(f"   Position #2 Hits: {report['top2_hits']}")
        print(f"   Position #3 Hits: {report['top3_hits']}")
        print(f"   Not Found in Top 3: {report['not_found']}")
        
        # Save results
        print(f"\nStep 5: Saving results...")
        evaluator.save_results(results, report)
        
        print(f"\n✅ Evaluation completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during evaluation: {e}")

if __name__ == "__main__":
    main()
