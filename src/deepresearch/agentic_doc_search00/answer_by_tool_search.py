import os
import json
import json5
import sys
from typing import List, Dict, Any
from pathlib import Path

# 导入 tool_search 中的 Search 类
from tool_search import Search
from deepresearch.utilities.logs import get_logger

logger = get_logger(__file__)


def load_rank1_results(file_path: str) -> List[Dict[str, Any]]:
    """
    加载 rank1_results 数据
    
    Args:
        file_path: 数据文件路径
        
    Returns:
        问题列表
    """
    try:
        # 如果是 .py 文件，尝试作为 Python 模块导入
        if file_path.endswith('.py'):
            import importlib.util
            
            spec = importlib.util.spec_from_file_location("rank1_module", file_path)
            rank1_module = importlib.util.module_from_spec(spec)
            sys.modules["rank1_module"] = rank1_module
            spec.loader.exec_module(rank1_module)
            
            # 尝试找到数据变量
            for attr_name in dir(rank1_module):
                if not attr_name.startswith('_'):
                    attr_value = getattr(rank1_module, attr_name)
                    if isinstance(attr_value, list) and len(attr_value) > 0:
                        if isinstance(attr_value[0], dict) and 'question' in attr_value[0]:
                            logger.info(f"Found data in variable: {attr_name}")
                            return attr_value
        
        # 如果是 JSON 文件
        else:
            with open(file_path, 'r', encoding='utf-8') as f:
                if file_path.endswith('.json5'):
                    data = json5.load(f)
                else:
                    data = json.load(f)
                return data
        
        logger.warning(f"No valid data found in {file_path}")
        return []
        
    except Exception as e:
        logger.error(f"Error loading data from {file_path}: {e}")
        return []


class ToolAnswerGenerator:
    """使用 tool_search 生成答案的类"""
    
    def __init__(self, function_list: List[str] = None):
        """
        初始化答案生成器
        
        Args:
            function_list: 可用的搜索工具列表
        """
        if function_list is None:
            function_list = ["search_doc_by_index", "search_doc_by_embed", "search_doc_by_bm25"]
        
        self.search_tool = Search(function_list=function_list)
        logger.info(f"Initialized ToolAnswerGenerator with tools: {function_list}")
    
    def generate_single_answer(self, question_data: Dict[str, Any], top_k: int = 10) -> Dict[str, Any]:
        """
        为单个问题生成答案
        
        Args:
            question_data: 包含问题信息的字典
            top_k: 每个问题检索的文档数量
            
        Returns:
            包含完整信息的结果字典
        """
        try:
            # 准备搜索参数
            search_params = {
                "query": question_data.get('question', ''),
                "top_k": top_k
            }
            
            # 调用 tool_search
            tool_answer = self.search_tool.call(search_params)
            
            # 构建完整结果
            result = {
                "question": question_data.get("question", ""),
                "pdf_filename": question_data.get("pdf_filename", ""),
                "subfolder": question_data.get("subfolder", ""),
                "ground_truth_answer": question_data.get("answer", ""),
                "tool_answer": tool_answer,
                "search_params": search_params
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            # 即使出错也要保存基本信息
            result = {
                "question": question_data.get("question", ""),
                "pdf_filename": question_data.get("pdf_filename", ""),
                "subfolder": question_data.get("subfolder", ""),
                "ground_truth_answer": question_data.get("answer", ""),
                "tool_answer": f"Error: {str(e)}",
                "search_params": search_params if 'search_params' in locals() else {}
            }
            return result
    
    def generate_batch_answers(self, questions: List[Dict[str, Any]], top_k: int = 10) -> List[Dict[str, Any]]:
        """
        为问题列表生成 tool_search 答案
        
        Args:
            questions: 问题列表
            top_k: 每个问题检索的文档数量
            
        Returns:
            包含 tool_answer 的完整结果列表
        """
        results = []
        total = len(questions)
        
        logger.info(f"Starting to generate tool answers for {total} questions...")
        
        for i, question_data in enumerate(questions, 1):
            logger.info(f"Processing question {i}/{total}")
            logger.info(f"Question: {question_data.get('question', '')[:100]}...")
            
            result = self.generate_single_answer(question_data, top_k)
            results.append(result)
            
            logger.info(f"Successfully processed question {i}/{total}")
        
        return results
    
    def save_results(self, results: List[Dict[str, Any]], output_path: str):
        """
        保存结果到 JSON 文件
        
        Args:
            results: 结果列表
            output_path: 输出文件路径
        """
        try:
            # 确保输出目录存在
            output_dir = os.path.dirname(output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            
            # 保存为 JSON
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            
            logger.info(f"Results saved to {output_path}")
            
            # 打印统计信息
            successful_results = [r for r in results if not r.get("tool_answer", "").startswith("Error:")]
            logger.info(f"Processing summary:")
            logger.info(f"  Total questions: {len(results)}")
            logger.info(f"  Successful: {len(successful_results)}")
            logger.info(f"  Failed: {len(results) - len(successful_results)}")
            
        except Exception as e:
            logger.error(f"Error saving results to {output_path}: {e}")


def main():
    """主函数 - 处理 rank1_results 并生成 tool_answer"""
    
    # 配置文件路径
    rank1_file_path = r"C:\Users\kexinsun\my_project\ToKexin\select_rank_1.py"  # 修改为你的实际路径
    output_file_path = "tool_search_results.json"  # 输出文件路径
    top_k = 10  # 每个问题检索的文档数量
    
    logger.info("=" * 80)
    logger.info("Tool Search Answer Generation")
    logger.info("=" * 80)
    
    # 1. 加载 rank1_results 数据
    logger.info(f"Loading data from: {rank1_file_path}")
    questions = load_rank1_results(rank1_file_path)
    
    if not questions:
        logger.error("No questions loaded. Please check the file path and format.")
        logger.info("Make sure your data file contains a list of dictionaries with 'question' field.")
        return
    
    logger.info(f"Loaded {len(questions)} questions")
    
    # 可选：只处理前几个问题进行测试
    # questions = questions[:3]  # 取消注释以只处理前3个问题
    
    # 2. 初始化生成器并生成答案
    generator = ToolAnswerGenerator()
    logger.info(f"Generating tool answers with top_k={top_k}...")
    results = generator.generate_batch_answers(questions, top_k=top_k)
    
    # 3. 保存结果
    logger.info(f"Saving results to: {output_file_path}")
    generator.save_results(results, output_file_path)
    
    logger.info("=" * 80)
    logger.info("Processing completed!")
    logger.info("=" * 80)


def test_single_question():
    """测试单个问题的函数"""
    # 测试数据
    test_question = {
        "question": "What is the brain-inspired modular architecture proposed for foundation agents, and how does it map to human cognitive functions?",
        "answer": "The paper proposes a modular, brain-inspired architecture that integrates principles from cognitive science, neuroscience, and computational research. This architecture systematically maps the cognitive, perceptual, and operational modules of intelligent agents onto analogous human brain functionalities. The core components include memory systems, world modeling capabilities, reward processing mechanisms, and emotion-like systems, creating a comprehensive framework that mirrors human cognitive processes.",
        "pdf_filename": "Advances and Challenge in Foundation Agents.pdf",
        "subfolder": "Agentic"
    }
    
    logger.info("=" * 80)
    logger.info("Testing Single Question")
    logger.info("=" * 80)
    
    # 初始化生成器
    generator = ToolAnswerGenerator()
    
    # 生成答案
    result = generator.generate_single_answer(test_question, top_k=5)
    
    # 打印结果
    print("\n" + "=" * 50)
    print("QUESTION:")
    print(result["question"])
    print("\n" + "=" * 50)
    print("PDF FILENAME:")
    print(result["pdf_filename"])
    print("\n" + "=" * 50)
    print("SUBFOLDER:")
    print(result["subfolder"])
    print("\n" + "=" * 50)
    print("GROUND TRUTH ANSWER:")
    print(result["ground_truth_answer"])
    print("\n" + "=" * 50)
    print("TOOL ANSWER:")
    print(result["tool_answer"])
    print("=" * 50)
    
    # 保存测试结果
    generator.save_results([result], "single_test_result.json")


def test_custom_data():
    """测试自定义数据的函数"""
    # 如果你想测试特定的数据文件
    custom_file_path = input("Enter the path to your data file (or press Enter to use default): ").strip()
    
    if not custom_file_path:
        custom_file_path = r"C:\Users\kexinsun\my_project\ToKexin\select_rank_1.py"
    
    if not os.path.exists(custom_file_path):
        logger.error(f"File not found: {custom_file_path}")
        return
    
    # 加载数据
    questions = load_rank1_results(custom_file_path)
    if not questions:
        logger.error("No valid questions found in the file.")
        return
    
    # 只处理前3个问题进行测试
    test_questions = questions[:3]
    logger.info(f"Testing with {len(test_questions)} questions from {custom_file_path}")
    
    # 生成答案
    generator = ToolAnswerGenerator()
    results = generator.generate_batch_answers(test_questions, top_k=5)
    
    # 保存结果
    output_path = f"test_results_{len(test_questions)}_questions.json"
    generator.save_results(results, output_path)
    
    logger.info(f"Test completed. Results saved to {output_path}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
        
        if command == "test":
            # 运行单个问题测试
            test_single_question()
        elif command == "custom":
            # 运行自定义数据测试
            test_custom_data()
        else:
            print("Available commands:")
            print("  python generate_tool_answers.py          # 运行完整处理")
            print("  python generate_tool_answers.py test     # 测试单个问题")
            print("  python generate_tool_answers.py custom   # 测试自定义数据文件")
    else:
        # 运行完整处理
        main()