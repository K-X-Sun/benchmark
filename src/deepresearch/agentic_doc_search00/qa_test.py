import os
import sys

# 设置路径
sys.path.append(r'C:\Users\kexinsun\my_project\ToKexin\src')

# # 设置正确的环境变量连接您的LLM代理
# os.environ['MODEL'] = 'claude-4-sonnet'  # 或其他可用模型
# os.environ['ENDPOINT_URL'] = 'http://127.0.0.1:6001/v1'

import json
import time
from pathlib import Path
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass

from deepresearch.utilities.logs import get_logger
from tool_search import Search

logger = get_logger(__file__)

@dataclass
class TestResult:
    """简化的测试结果数据结构"""
    question_id: str
    question: str
    ground_truth_filename: str
    ground_truth_rank: int  # 如果找到，排在第几位（1-10），如果没找到则为-1

class SimpleSearchTester:
    """简化的搜索质量测试器"""
    
    def __init__(self, search_tool: Search, output_dir: str = "./test_results"):
        self.search_tool = search_tool
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # 结果存储
        self.test_results: List[TestResult] = []
    
    def test_single_question(self, question_data: Dict, question_id: str) -> TestResult:
        """测试单个问题"""
        logger.info(f"Testing question {question_id}: {question_data['question'][:100]}...")
        
        # 执行搜索
        search_params = {
            "query": question_data["question"],
            "top_k": 10  # 搜索top10
        }
        
        try:
            # 调用搜索工具
            search_result = self.search_tool.call(search_params)
            
            # 检查ground truth在第几位
            ground_truth_rank = self._find_ground_truth_rank(
                search_result, question_data["ground_truth_filename"]
            )
            
            # 创建测试结果
            test_result = TestResult(
                question_id=question_id,
                question=question_data["question"],
                ground_truth_filename=question_data["ground_truth_filename"],
                ground_truth_rank=ground_truth_rank
            )
            
            rank_info = f"Rank {ground_truth_rank}" if ground_truth_rank > 0 else "NOT FOUND"
            logger.info(f"Question {question_id}: {rank_info}")
            
            return test_result
            
        except Exception as e:
            logger.error(f"Error testing question {question_id}: {e}")
            # 返回失败的测试结果
            return TestResult(
                question_id=question_id,
                question=question_data["question"],
                ground_truth_filename=question_data["ground_truth_filename"],
                ground_truth_rank=-1
            )
    
    def _find_ground_truth_rank(self, search_result: str, ground_truth_filename: str) -> int:
        """在搜索结果中找到ground truth的排名"""
        try:
            # 解析搜索结果
            if "[Search] Found" in search_result:
                json_start = search_result.find('{')
                if json_start != -1:
                    json_str = search_result[json_start:]
                    result_data = json.loads(json_str)
                    
                    documents = result_data.get("documents", [])
                    
                    # 检查每个文档的排名
                    for i, doc in enumerate(documents[:10], 1):  # 只检查前10个
                        doc_title = doc.get("title", "")
                        doc_path = doc.get("path", "")
                        
                        # 检查文件名是否匹配
                        if (ground_truth_filename in doc_title or 
                            ground_truth_filename in doc_path or
                            self._filename_match(doc_title, ground_truth_filename) or
                            self._filename_match(doc_path, ground_truth_filename)):
                            return i
            
            return -1  # 没找到
            
        except Exception as e:
            logger.error(f"Error parsing search result: {e}")
            return -1
    
    def _filename_match(self, doc_info: str, target_filename: str) -> bool:
        """灵活的文件名匹配"""
        if not doc_info or not target_filename:
            return False
        
        # 提取文件名（去掉路径和扩展名）
        target_base = Path(target_filename).stem.lower()
        doc_base = Path(doc_info).stem.lower()
        
        # 检查是否包含主要部分
        return target_base in doc_base or doc_base in target_base
    
    def test_questions_batch(self, questions_file: str, start_idx: int = 0, max_questions: int = None):
        """批量测试问题"""
        logger.info(f"Loading questions from {questions_file}")
        
        # 加载问题数据
        with open(questions_file, 'r', encoding='utf-8') as f:
            questions_data = json.load(f)
        
        # 如果是单个问题，转换为列表
        if isinstance(questions_data, dict):
            questions_data = [questions_data]
        
        # 确定测试范围
        test_questions = questions_data[start_idx:]
        
        # 限制数量（如果指定了max_questions）
        if max_questions and len(test_questions) > max_questions:
            test_questions = test_questions[:max_questions]
        
        logger.info(f"Testing {len(test_questions)} questions starting from index {start_idx}")
        
        # 逐个测试
        for i, question_data in enumerate(test_questions):
            question_id = f"Q{start_idx + i + 1:03d}"
            
            # 测试单个问题
            test_result = self.test_single_question(question_data, question_id)
            self.test_results.append(test_result)
            
            # 显示进度
            if (i + 1) % 10 == 0:
                logger.info(f"Progress: {i + 1}/{len(test_questions)} questions tested")
            
            # 添加延迟避免API限制
            time.sleep(1)  # 1秒延迟
        
        # 生成简化报告
        self._generate_simple_report()
    
    def _generate_simple_report(self):
        """生成简化的排名报告"""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        
        # 计算统计信息
        found_count = sum(1 for result in self.test_results if result.ground_truth_rank > 0)
        not_found_count = len(self.test_results) - found_count
        
        # 1. 生成简洁的JSON报告
        report_file = self.output_dir / f"search_ranking_{timestamp}.json"
        
        report_data = {
            "summary": {
                "total_questions": len(self.test_results),
                "found_count": found_count,
                "not_found_count": not_found_count,
                "success_rate": found_count / len(self.test_results) if self.test_results else 0,
                "rank_distribution": self._calculate_rank_distribution()
            },
            "results": [
                {
                    "question_id": result.question_id,
                    "question": result.question,
                    "ground_truth_filename": result.ground_truth_filename,
                    "rank": result.ground_truth_rank if result.ground_truth_rank > 0 else "NOT_FOUND"
                }
                for result in self.test_results
            ]
        }
        
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        
        # 2. 生成CSV文件
        csv_file = self.output_dir / f"search_ranking_{timestamp}.csv"
        with open(csv_file, 'w', encoding='utf-8') as f:
            f.write("question_id,question,ground_truth_filename,rank\n")
            
            for result in self.test_results:
                rank_str = str(result.ground_truth_rank) if result.ground_truth_rank > 0 else "NOT_FOUND"
                question_clean = result.question.replace('"', '""').replace('\n', ' ')
                f.write(f'"{result.question_id}","{question_clean}","{result.ground_truth_filename}","{rank_str}"\n')
        
        # 打印总结
        self._print_summary()
        
        logger.info(f"\nFiles generated:")
        logger.info(f"  - JSON report: {report_file}")
        logger.info(f"  - CSV report: {csv_file}")
    
    def _calculate_rank_distribution(self) -> Dict[str, int]:
        """计算排名分布统计"""
        rank_dist = {}
        for i in range(1, 11):  # 1-10排名
            rank_dist[str(i)] = 0
        rank_dist["not_found"] = 0
        
        for result in self.test_results:
            if result.ground_truth_rank > 0:
                rank_dist[str(result.ground_truth_rank)] += 1
            else:
                rank_dist["not_found"] += 1
        
        return rank_dist
    
    def _print_summary(self):
        """打印测试总结"""
        found_count = sum(1 for result in self.test_results if result.ground_truth_rank > 0)
        not_found_count = len(self.test_results) - found_count
        
        logger.info("=" * 50)
        logger.info("SEARCH RANKING SUMMARY")
        logger.info("=" * 50)
        logger.info(f"Total questions: {len(self.test_results)}")
        logger.info(f"Found in top 10: {found_count}")
        logger.info(f"Not found: {not_found_count}")
        logger.info(f"Success rate: {found_count / len(self.test_results) * 100:.1f}%")
        
        # 显示排名分布
        rank_dist = self._calculate_rank_distribution()
        logger.info("\nRanking distribution:")
        
        # Top 5 详细显示
        for rank in range(1, 6):
            count = rank_dist.get(str(rank), 0)
            percentage = (count / len(self.test_results) * 100) if self.test_results else 0
            logger.info(f"  Rank {rank}: {count} ({percentage:.1f}%)")
        
        # 6-10 合并显示
        rank_6_10 = sum(rank_dist.get(str(i), 0) for i in range(6, 11))
        percentage_6_10 = (rank_6_10 / len(self.test_results) * 100) if self.test_results else 0
        logger.info(f"  Rank 6-10: {rank_6_10} ({percentage_6_10:.1f}%)")
        
        # 未找到
        not_found_percentage = (not_found_count / len(self.test_results) * 100) if self.test_results else 0
        logger.info(f"  Not found: {not_found_count} ({not_found_percentage:.1f}%)")

def create_search_tool():
    """创建搜索工具"""
    search_tool = Search(function_list=["search_doc_by_embed"])
    search_tool.max_iterations = 1
    return search_tool

def main():
    """主函数"""
    questions_file = r"C:\Users\kexinsun\my_project\ToKexin\paper_search\single_pdf_questions_v1.json"
    
    if not os.path.exists(questions_file):
        logger.error(f"Questions file not found: {questions_file}")
        return
    
    # 初始化搜索工具
    search_tool = create_search_tool()
    
    # 创建测试器
    tester = SimpleSearchTester(search_tool, output_dir="./search_results_of_QA")
    
    # 选择测试模式
    print("Choose testing mode:")
    print("1. Test first 5 questions")
    print("2. Test first 50 questions")
    print("3. Test first 100 questions")
    print("4. Test all questions")
    print("5. Custom range")
    
    choice = input("Enter your choice (1-5): ").strip()
    
    if choice == "1":
        tester.test_questions_batch(questions_file, max_questions=5)
    elif choice == "2":
        tester.test_questions_batch(questions_file, max_questions=50)
    elif choice == "3":
        tester.test_questions_batch(questions_file, max_questions=100)
    elif choice == "4":
        confirm = input("Test all questions? This may take a while. (y/N): ")
        if confirm.lower() == 'y':
            tester.test_questions_batch(questions_file)
    elif choice == "5":
        start_idx = int(input("Start index (0-based): "))
        max_questions = input("Max questions (press Enter for no limit): ").strip()
        max_questions = int(max_questions) if max_questions else None
        tester.test_questions_batch(questions_file, start_idx=start_idx, max_questions=max_questions)

if __name__ == "__main__":
    main()