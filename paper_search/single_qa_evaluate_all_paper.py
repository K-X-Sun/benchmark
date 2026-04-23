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
    def __init__(self, questions_file: str, abstracts_file: str):
        self.questions_file = questions_file
        self.abstracts_file = abstracts_file
        self.questions_data = self.load_questions()
        self.abstracts_data = self.load_abstracts()
        self.path_to_abstract = self.create_path_mapping()
        
    def load_questions(self) -> List[Dict]:
        with open(self.questions_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def load_abstracts(self) -> List[Dict]:
        with open(self.abstracts_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def create_path_mapping(self) -> Dict[str, Dict]:
        """创建路径到abstract信息的映射"""
        path_mapping = {}
        for abstract_info in self.abstracts_data:
            path = abstract_info.get('path', '')
            if path:
                # 标准化路径格式
                normalized_path = Path(path).as_posix()
                path_mapping[normalized_path] = abstract_info
                # 也添加原始路径作为备选
                path_mapping[path] = abstract_info
        return path_mapping
    
    def get_abstract_info(self, pdf_path: str) -> Dict:
        """根据PDF路径获取abstract信息"""
        # 尝试多种路径格式匹配
        normalized_path = Path(pdf_path).as_posix()
        
        # 直接匹配
        if pdf_path in self.path_to_abstract:
            return self.path_to_abstract[pdf_path]
        if normalized_path in self.path_to_abstract:
            return self.path_to_abstract[normalized_path]
        
        # 通过文件名匹配
        filename = Path(pdf_path).name
        for abstract_info in self.abstracts_data:
            if abstract_info.get('filename', '') == filename:
                return abstract_info
        
        # 如果找不到，返回默认信息
        return {
            'title': f'Unknown - {filename}',
            'abstract': 'Abstract not available',
            'filename': filename
        }
    
    def evaluate_question_with_llm_batch(self, question_data: Dict, batch_size: int = 62) -> Dict:
        """使用分批处理来评估所有文档，避免context限制"""
        question = question_data["question"]
        ground_truth_pdf = question_data["ground_truth_pdf"]
        ground_truth_filename = question_data["ground_truth_filename"]
        
        print(f"Evaluating: {question[:100]}...")
        
        # 获取所有可用的abstract信息
        all_candidates = []
        for abstract_info in self.abstracts_data:
            title = abstract_info.get('title', 'Unknown Title')
            abstract = abstract_info.get('abstract', 'No abstract available')
            filename = abstract_info.get('filename', 'Unknown File')
            path = abstract_info.get('path', '')
            
            # 限制abstract长度以控制token数量
            if len(abstract) > 1000:
                abstract = abstract[:1000] + "..."
            
            all_candidates.append({
                'title': title,
                'abstract': abstract,
                'filename': filename,
                'path': path
            })
        
        print(f"Total candidates: {len(all_candidates)}")
        
        # 分批处理
        all_batch_results = []
        num_batches = (len(all_candidates) + batch_size - 1) // batch_size
        
        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, len(all_candidates))
            batch_candidates = all_candidates[start_idx:end_idx]
            
            print(f"Processing batch {batch_idx + 1}/{num_batches} ({len(batch_candidates)} documents)")
            
            # 为当前批次创建文档描述
            doc_descriptions = []
            for i, candidate in enumerate(batch_candidates, start_idx + 1):
                doc_desc = f"""Document {i}:
Title: {candidate['title']}
Filename: {candidate['filename']}
Abstract: {candidate['abstract']}"""
                doc_descriptions.append(doc_desc)
            
            combined_docs = "\n\n" + "="*50 + "\n\n".join(doc_descriptions)
            
            prompt = f"""
Based on the following question, please find the TOP 3 documents from the given research documents that can best answer this question.

Question: {question}

Candidate Documents:
{combined_docs}

Please carefully analyze the abstract of each document and determine which documents can best answer this question.

Please respond in JSON format with documents ranked by relevance (most relevant first):
{{
  "top_3_documents": [
    {{
      "rank": 1,
      "document_number": X,
      "document_title": "Exact Document Title",
      "document_filename": "Exact Document Filename",
      "relevance_score": 0.95,
      "reasoning": "Detailed explanation of why this document can answer the question"
    }},
    {{
      "rank": 2,
      "document_number": Y,
      "document_title": "Exact Document Title",
      "document_filename": "Exact Document Filename", 
      "relevance_score": 0.85,
      "reasoning": "Relevance explanation"
    }},
    {{
      "rank": 3,
      "document_number": Z,
      "document_title": "Exact Document Title",
      "document_filename": "Exact Document Filename",
      "relevance_score": 0.75,
      "reasoning": "Relevance explanation"
    }}
  ],
  "batch_analysis": "Analysis of the documents in this batch"
}}

IMPORTANT Requirements:
1. Rank documents by relevance (rank 1 = most relevant)
2. Use the EXACT document titles and filenames as provided
3. Provide detailed reasoning for each ranking
4. Relevance score range: 0.0-1.0
5. Only return the top 3 most relevant documents from this batch
"""

            try:
                messages = [{"role": "user", "content": prompt}]
                content = call_llm_messages(messages)
                
                # 解析LLM响应
                parsed_content = json_repair.loads(content)
                top_docs = parsed_content.get("top_3_documents", [])
                
                # 将批次结果添加到总结果中，并调整document_number为全局索引
                for doc in top_docs:
                    doc['batch_index'] = batch_idx
                    doc['global_document_number'] = doc.get('document_number', 0) + start_idx
                    # 添加完整的候选信息
                    local_doc_num = doc.get('document_number', 1) - 1
                    if 0 <= local_doc_num < len(batch_candidates):
                        doc['candidate_info'] = batch_candidates[local_doc_num]
                
                all_batch_results.extend(top_docs)
                
                # 添加延迟避免API限制
                time.sleep(1)
                
            except Exception as e:
                print(f"Error processing batch {batch_idx + 1}: {e}")
                continue
        
        # 从所有批次结果中选择全局top 3
        all_batch_results.sort(key=lambda x: x.get('relevance_score', 0), reverse=True)
        global_top3 = all_batch_results[:3]
        
        # 重新排序并分配rank
        for i, doc in enumerate(global_top3, 1):
            doc['final_rank'] = i
        
        # 检查ground truth是否在top 3中，并找到其实际排名
        found_in_top3 = False
        position = -1
        ground_truth_actual_rank = -1
        ground_truth_score = 0.0
        
        # 在所有结果中查找ground truth的实际排名
        for i, doc_info in enumerate(all_batch_results, 1):
            doc_filename = doc_info.get("document_filename", "").strip()
            if doc_filename == ground_truth_filename:
                ground_truth_actual_rank = i
                ground_truth_score = doc_info.get("relevance_score", 0)
                break
        
        print(f"Debug: Ground truth filename: '{ground_truth_filename}'")
        print(f"Debug: Global top 3 results:")
        
        for i, doc_info in enumerate(global_top3, 1):
            doc_filename = doc_info.get("document_filename", "").strip()
            doc_title = doc_info.get("document_title", "").strip()
            score = doc_info.get("relevance_score", 0)
            
            print(f"Debug: Rank {i} - Filename: '{doc_filename}' - Title: '{doc_title}' - Score: {score}")
            
            # 使用文件名进行精确匹配
            if doc_filename == ground_truth_filename:
                found_in_top3 = True
                position = i
                print(f"Debug: ✅ Ground truth FOUND at position {position}")
                break
        
        if not found_in_top3:
            print(f"Debug: ❌ Ground truth NOT FOUND in global top 3")
            if ground_truth_actual_rank > 0:
                print(f"Debug: 📍 Ground truth actual rank: #{ground_truth_actual_rank} (Score: {ground_truth_score:.3f})")
            else:
                print(f"Debug: ⚠️ Ground truth not found in any batch results!")
        
        return {
            "question": question,
            "ground_truth_filename": ground_truth_filename,
            "ground_truth_pdf": ground_truth_pdf,
            "found_in_top3": found_in_top3,
            "position": position,
            "ground_truth_actual_rank": ground_truth_actual_rank,
            "ground_truth_score": ground_truth_score,
            "global_top3_results": [doc.get("document_filename", "") for doc in global_top3],
            "global_top3_details": global_top3,
            "all_results_summary": [
                {
                    "rank": i,
                    "filename": doc.get("document_filename", ""),
                    "score": doc.get("relevance_score", 0)
                }
                for i, doc in enumerate(all_batch_results[:10], 1)  # 显示前10名
            ],
            "is_good_question": found_in_top3,
            "relevance_scores": [doc.get("relevance_score", 0) for doc in global_top3],
            "total_candidates_processed": len(all_candidates),
            "total_batches_processed": num_batches,
            "all_batch_results_count": len(all_batch_results)
        }
    
    def evaluate_all_questions(self) -> List[Dict]:
        """评估所有问题"""
        print("Starting comprehensive LLM-based question quality evaluation...")
        
        results = []
        total_questions = len(self.questions_data)
        
        for i, question_data in enumerate(self.questions_data, 1):
            print(f"\nProcessing question {i}/{total_questions}")
            
            try:
                result = self.evaluate_question_with_llm_batch(question_data)
                results.append(result)
                
                # 打印每个问题的详细结果
                self.print_question_result(result, i)
                
                # 添加延迟避免API限制
                time.sleep(2)
                
            except Exception as e:
                print(f"Error evaluating question {i}: {e}")
                continue
        
        return results
    
    def print_question_result(self, result: Dict, question_num: int):
        """打印每个问题的详细结果"""
        print(f"\n{'='*80}")
        print(f"QUESTION {question_num} EVALUATION RESULT")
        print(f"{'='*80}")
        
        print(f"Question: {result['question']}")
        print(f"\nGround Truth: {result['ground_truth_filename']}")
        print(f"Total Candidates Processed: {result.get('total_candidates_processed', 0)}")
        print(f"Total Batches: {result.get('total_batches_processed', 0)}")
        
        # Ground Truth状态检查
        print(f"\n📍 GROUND TRUTH STATUS:")
        if result['found_in_top3']:
            print(f"   ✅ FOUND in Global Top 3 - Position: #{result['position']}")
        else:
            print(f"   ❌ NOT FOUND in Global Top 3")
            actual_rank = result.get('ground_truth_actual_rank', -1)
            if actual_rank > 0:
                gt_score = result.get('ground_truth_score', 0)
                print(f"   📍 Actual Rank: #{actual_rank} (Score: {gt_score:.3f})")
            else:
                print(f"   ⚠️ Ground truth not found in any results!")
        
        print(f"\n🔍 Global Top 3 Retrieved Documents (Ranked by Relevance):")
        for i, doc_detail in enumerate(result.get('global_top3_details', []), 1):
            doc_filename = doc_detail.get('document_filename', 'Unknown')
            doc_title = doc_detail.get('document_title', 'Unknown Title')
            score = doc_detail.get('relevance_score', 0)
            reasoning = doc_detail.get('reasoning', 'No reasoning provided')
            
            # 检查是否为ground truth
            if doc_filename == result['ground_truth_filename']:
                gt_marker = "🎯 GROUND TRUTH"
            else:
                gt_marker = ""
            
            print(f"   Rank {i}: {doc_filename} (Score: {score:.2f}) {gt_marker}")
            print(f"            Title: {doc_title}")
            print(f"            Reasoning: {reasoning}")
        
        # 如果ground truth不在top3，显示完整的top10排名
        if not result['found_in_top3']:
            print(f"\n📊 Complete Top 10 Ranking (for reference):")
            all_results = result.get('all_results_summary', [])
            for rank_info in all_results:
                rank = rank_info['rank']
                filename = rank_info['filename']
                score = rank_info['score']
                
                if filename == result['ground_truth_filename']:
                    gt_marker = "🎯 GROUND TRUTH"
                else:
                    gt_marker = ""
                
                print(f"   #{rank:2d}: {filename} (Score: {score:.3f}) {gt_marker}")
        
        # 总体评估结果
        print(f"\n📊 EVALUATION RESULT:")
        if result['is_good_question']:
            print(f"   ✅ GOOD QUESTION")
            print(f"   📈 Ground truth successfully retrieved at position #{result['position']}")
        else:
            print(f"   ❌ POOR QUESTION")
            actual_rank = result.get('ground_truth_actual_rank', -1)
            if actual_rank > 0:
                print(f"   📉 Ground truth ranked #{actual_rank} (not in top 3)")
            else:
                print(f"   📉 Ground truth not found in any results")
        
        print(f"{'='*80}")
    
    def generate_report(self, results: List[Dict]) -> Dict:
        """生成评估报告"""
        total_questions = len(results)
        good_questions = sum(1 for r in results if r.get("is_good_question", False))
        
        positions = [r["position"] for r in results if r.get("position", -1) > 0]
        avg_position = sum(positions) / len(positions) if positions else 0
        
        # 计算平均处理的候选数量
        avg_candidates = sum(r.get("total_candidates_processed", 0) for r in results) / total_questions if total_questions > 0 else 0
        
        # 统计ground truth的实际排名分布
        actual_ranks = [r.get("ground_truth_actual_rank", -1) for r in results if r.get("ground_truth_actual_rank", -1) > 0]
        avg_actual_rank = sum(actual_ranks) / len(actual_ranks) if actual_ranks else 0
        
        # 统计排名分布
        rank_distribution = {}
        for r in results:
            actual_rank = r.get("ground_truth_actual_rank", -1)
            if actual_rank > 0:
                if actual_rank <= 5:
                    key = f"top_{actual_rank}"
                elif actual_rank <= 10:
                    key = "top_6_10"
                elif actual_rank <= 20:
                    key = "top_11_20"
                else:
                    key = "beyond_20"
                rank_distribution[key] = rank_distribution.get(key, 0) + 1
        
        return {
            "total_questions": total_questions,
            "good_questions": good_questions,
            "good_question_ratio": good_questions / total_questions if total_questions > 0 else 0,
            "average_position": avg_position,
            "average_actual_rank": avg_actual_rank,
            "top1_hits": sum(1 for r in results if r.get("position") == 1),
            "top2_hits": sum(1 for r in results if r.get("position") == 2), 
            "top3_hits": sum(1 for r in results if r.get("position") == 3),
            "not_found": sum(1 for r in results if not r.get("found_in_top3", False)),
            "rank_distribution": rank_distribution,
            "average_candidates_processed": avg_candidates,
            "evaluation_method": "Comprehensive batch processing of all abstracts"
        }
    
    def save_results(self, results: List[Dict], report: Dict):
        """保存结果到文件"""
        output_data = {
            "evaluation_report": report,
            "all_results": results,
            "good_questions": [r for r in results if r.get("is_good_question", False)],
            "poor_questions": [r for r in results if not r.get("is_good_question", False)]
        }
        
        output_file = "paper_search/comprehensive_llm_question_evaluation.json"
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        print(f"\nResults saved to {output_file}")

def main():
    # 配置
    questions_file = "paper_search/single_pdf_questions_v1.json"
    abstracts_file = r"C:\Users\kexinsun\my_project\ToKexin\assets\Documents\papers_abstracts_cleaned_v2.json"
    
    print("="*80)
    print("COMPREHENSIVE QUESTION QUALITY EVALUATION SYSTEM")
    print("="*80)
    
    # 检查文件是否存在
    if not Path(questions_file).exists():
        print(f"❌ Questions file not found: {questions_file}")
        return
    
    if not Path(abstracts_file).exists():
        print(f"❌ Abstracts file not found: {abstracts_file}")
        return
    
    # 创建评估器
    print(f"\nStep 1: Loading questions and abstracts...")
    evaluator = SimpleQuestionEvaluator(questions_file, abstracts_file)
    print(f"Loaded {len(evaluator.questions_data)} questions for evaluation")
    print(f"Loaded {len(evaluator.abstracts_data)} abstracts for comparison")
    
    try:
        # 评估所有问题
        print(f"\nStep 2: Evaluating questions comprehensively...")
        results = evaluator.evaluate_all_questions()
        
        # 生成报告
        print(f"\nStep 3: Generating evaluation report...")
        report = evaluator.generate_report(results)
        
        # 显示最终总结
        print("\n" + "="*80)
        print("📊 FINAL COMPREHENSIVE EVALUATION SUMMARY")
        print("="*80)
        print(f"Total Questions Evaluated: {report['total_questions']}")
        print(f"Good Questions (Found in Top 3): {report['good_questions']}")
        print(f"Good Question Ratio: {report['good_question_ratio']:.2%}")
        print(f"Average Position (when found): {report['average_position']:.1f}")
        print(f"Average Actual Rank: {report['average_actual_rank']:.1f}")
        print(f"Average Candidates Processed per Question: {report['average_candidates_processed']:.0f}")
        print(f"\n📈 Position Distribution:")
        print(f"   Position #1 Hits: {report['top1_hits']}")
        print(f"   Position #2 Hits: {report['top2_hits']}")
        print(f"   Position #3 Hits: {report['top3_hits']}")
        print(f"   Not Found in Top 3: {report['not_found']}")
        
        print(f"\n📊 Actual Rank Distribution:")
        rank_dist = report.get('rank_distribution', {})
        for key, count in rank_dist.items():
            print(f"   {key}: {count}")
        
        # 保存结果
        print(f"\nStep 4: Saving results...")
        evaluator.save_results(results, report)
        
        print(f"\n✅ Comprehensive evaluation completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during evaluation: {e}")

if __name__ == "__main__":
    main()