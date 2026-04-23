# import json
# import os
# from typing import Dict, List, Tuple, Optional
# from pathlib import Path
# import logging

# # 假设你已经有了原始的Search工具和相关依赖
# from your_search_module import Search  # 替换为实际的导入路径

import os

# os.environ["LLM_MODEL"] = "llama3.2:3b"
# os.environ["LLM_PROVIDER"] = "ollama"  
# os.environ["OLLAMA_HOST"] = "http://localhost:11434"


import json
import json5
import time
import asyncio
import datetime

from typing import Dict, Iterator, List, Literal, Optional, Tuple, Union, Any

from qwen_agent.tools.base import BaseTool, register_tool
from qwen_agent.agents.fncall_agent import FnCallAgent

from deepresearch.utilities.logs import get_logger
from deepresearch.inference.prompt import SYSTEM_PROMPT
from deepresearch.utilities.llm import get_default_llm_client, remove_think_tag, count_tokens, parse_json_response
from deepresearch.agentic_doc_search.tool_search_by_index import SearchDocByIndex
from deepresearch.agentic_doc_search.tool_search_by_embedding import SearchDocByEmbed


# os.environ["LLM_MODEL"] = "llama3.2:3b"
# os.environ["LLM_PROVIDER"] = "ollama"
# os.environ["OLLAMA_HOST"] = "http://localhost:11434"


logger = get_logger(__file__)
class QuestionEvaluator:
    """
    基于文档搜索的问题质量评估工具
    """
    
    def __init__(self, abstracts_file: str, search_tool: Search):
        """
        初始化评估器
        
        Args:
            abstracts_file: 包含文档摘要的JSON文件路径
            search_tool: 已配置的搜索工具实例
        """
        self.abstracts_file = abstracts_file
        self.search_tool = search_tool
        self.abstracts_data = self._load_abstracts()
        
    def _load_abstracts(self) -> List[Dict]:
        """加载摘要数据"""
        with open(self.abstracts_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def _normalize_path(self, path: str) -> str:
        """标准化文件路径以便比较"""
        return os.path.normpath(path).lower()
    
    def _find_ground_truth_in_results(self, results: List[Dict], ground_truth_path: str) -> Optional[int]:
        """
        在搜索结果中查找ground truth文档的位置
        
        Args:
            results: 搜索结果列表
            ground_truth_path: ground truth文档路径
            
        Returns:
            如果找到返回位置(1-based)，否则返回None
        """
        normalized_gt = self._normalize_path(ground_truth_path)
        
        for i, result in enumerate(results):
            result_path = self._normalize_path(result.get('path', ''))
            if normalized_gt == result_path:
                return i + 1  # 1-based indexing
                
        # 也尝试通过文件名匹配
        gt_filename = os.path.basename(ground_truth_path).lower()
        for i, result in enumerate(results):
            result_filename = os.path.basename(result.get('path', '')).lower()
            if gt_filename == result_filename:
                return i + 1
                
        return None
    
    def evaluate_single_question(self, question_data: Dict) -> Dict:
        """
        评估单个问题的质量
        
        Args:
            question_data: 包含问题信息的字典
            
        Returns:
            评估结果字典
        """
        question = question_data['question']
        ground_truth_path = question_data['ground_truth_pdf']
        ground_truth_filename = question_data['ground_truth_filename']
        
        # 使用搜索工具进行搜索
        search_params = {"query": question}
        search_results = self.search_tool.call(search_params)
        
        # 解析搜索结果
        if isinstance(search_results, str):
            try:
                search_results = json.loads(search_results)
            except json.JSONDecodeError:
                return {
                    "question": question,
                    "ground_truth_filename": ground_truth_filename,
                    "status": "error",
                    "error": "Failed to parse search results",
                    "search_results": str(search_results)
                }
        
        # 确保我们有结果列表
        if not isinstance(search_results, list):
            return {
                "question": question,
                "ground_truth_filename": ground_truth_filename,
                "status": "error", 
                "error": "Invalid search results format",
                "search_results": search_results
            }
        
        # 取前3个结果
        top3_results = search_results[:3]
        
        # 查找ground truth在结果中的位置
        gt_position = self._find_ground_truth_in_results(top3_results, ground_truth_path)
        
        result = {
            "question": question,
            "ground_truth_filename": ground_truth_filename,
            "ground_truth_path": ground_truth_path,
            "total_results": len(search_results),
            "top3_results": [
                {
                    "rank": i + 1,
                    "title": result.get('title', 'Unknown'),
                    "path": result.get('path', 'Unknown'),
                    "relevance": result.get('relevance', 0.0),
                    "filename": os.path.basename(result.get('path', 'Unknown'))
                }
                for i, result in enumerate(top3_results)
            ]
        }
        
        if gt_position is not None:
            result.update({
                "status": "good_question",
                "ground_truth_rank": gt_position,
                "in_top3": True
            })
        else:
            result.update({
                "status": "poor_question", 
                "ground_truth_rank": None,
                "in_top3": False,
                "top3_files": [
                    os.path.basename(r.get('path', 'Unknown')) 
                    for r in top3_results
                ]
            })
            
        return result
    
    def evaluate_questions_batch(self, questions_file: str, output_file: str = None) -> Dict:
        """
        批量评估问题质量
        
        Args:
            questions_file: 问题文件路径
            output_file: 输出文件路径（可选）
            
        Returns:
            评估统计结果
        """
        # 加载问题数据
        with open(questions_file, 'r', encoding='utf-8') as f:
            questions_data = json.load(f)
        
        results = []
        stats = {
            "total_questions": len(questions_data),
            "good_questions": 0,
            "poor_questions": 0,
            "errors": 0,
            "rank_distribution": {1: 0, 2: 0, 3: 0}
        }
        
        print(f"开始评估 {len(questions_data)} 个问题...")
        
        for i, question_data in enumerate(questions_data):
            print(f"处理问题 {i+1}/{len(questions_data)}: {question_data['question'][:100]}...")
            
            try:
                result = self.evaluate_single_question(question_data)
                results.append(result)
                
                # 更新统计
                if result['status'] == 'good_question':
                    stats['good_questions'] += 1
                    rank = result['ground_truth_rank']
                    if rank in stats['rank_distribution']:
                        stats['rank_distribution'][rank] += 1
                elif result['status'] == 'poor_question':
                    stats['poor_questions'] += 1
                else:
                    stats['errors'] += 1
                    
            except Exception as e:
                print(f"处理问题时出错: {str(e)}")
                error_result = {
                    "question": question_data.get('question', 'Unknown'),
                    "ground_truth_filename": question_data.get('ground_truth_filename', 'Unknown'),
                    "status": "error",
                    "error": str(e)
                }
                results.append(error_result)
                stats['errors'] += 1
        
        # 计算百分比
        stats['good_question_rate'] = stats['good_questions'] / stats['total_questions'] * 100
        stats['poor_question_rate'] = stats['poor_questions'] / stats['total_questions'] * 100
        stats['error_rate'] = stats['errors'] / stats['total_questions'] * 100
        
        final_result = {
            "statistics": stats,
            "detailed_results": results
        }
        
        # 保存结果
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(final_result, f, ensure_ascii=False, indent=2)
            print(f"结果已保存到: {output_file}")
        
        # 打印统计信息
        self._print_statistics(stats)
        
        return final_result
    
    def _print_statistics(self, stats: Dict):
        """打印统计信息"""
        print("\n" + "="*50)
        print("评估结果统计")
        print("="*50)
        print(f"总问题数: {stats['total_questions']}")
        print(f"好问题数: {stats['good_questions']} ({stats['good_question_rate']:.1f}%)")
        print(f"差问题数: {stats['poor_questions']} ({stats['poor_question_rate']:.1f}%)")
        print(f"错误数: {stats['errors']} ({stats['error_rate']:.1f}%)")
        print("\n排名分布:")
        for rank, count in stats['rank_distribution'].items():
            if count > 0:
                print(f"  Top {rank}: {count} 个问题")
        print("="*50)


def main():
    """主函数示例"""
    
    # 文件路径
    questions_file = "paper_search/single_pdf_questions_v1.json"
    abstracts_file = r"C:\Users\kexinsun\my_project\ToKexin\assets\Documents\papers_abstracts_cleaned_v2.json"
    output_file = "question_evaluation_results_agent.json"
    
    # 初始化搜索工具
    search_tool = Search(function_list=["search_doc_by_index", "search_doc_by_embed"])
    
    # 初始化评估器
    evaluator = QuestionEvaluator(abstracts_file, search_tool)
    
    # 批量评估
    results = evaluator.evaluate_questions_batch(
        questions_file=questions_file,
        output_file=output_file
    )
    
    # 可以进一步分析结果
    print("\n详细分析:")
    good_questions = [r for r in results['detailed_results'] if r['status'] == 'good_question']
    poor_questions = [r for r in results['detailed_results'] if r['status'] == 'poor_question']
    
    print(f"\n好问题示例 (前3个):")
    for i, q in enumerate(good_questions[:3]):
        print(f"{i+1}. 问题: {q['question'][:100]}...")
        print(f"   Ground Truth排名: {q['ground_truth_rank']}")
        print(f"   文件: {q['ground_truth_filename']}")
        print()
    
    print(f"\n差问题示例 (前3个):")
    for i, q in enumerate(poor_questions[:3]):
        print(f"{i+1}. 问题: {q['question'][:100]}...")
        print(f"   Ground Truth: {q['ground_truth_filename']}")
        print(f"   Top3结果: {', '.join(q.get('top3_files', []))}")
        print()


if __name__ == "__main__":
    main()