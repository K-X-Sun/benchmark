import json
import os
from typing import Dict, List, Any
from deepresearch.utilities.logs import get_logger

# 导入你的搜索工具
from tool_search import Search  # 请根据实际文件名调整导入路径

logger = get_logger(__file__)

def load_questions(file_path: str) -> List[Dict[str, Any]]:
    """
    加载问题文件
    
    Args:
        file_path: 问题文件路径
        
    Returns:
        问题列表
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            questions = json.load(f)
        
        # 如果是单个对象，转换为列表
        if isinstance(questions, dict):
            questions = [questions]
        
        logger.info(f"成功加载 {len(questions)} 个问题")
        return questions
    except Exception as e:
        logger.error(f"加载问题文件失败: {e}")
        return []

def parse_search_result(result_str: str) -> List[Dict[str, Any]]:
    """
    解析搜索结果字符串，提取文档列表
    
    Args:
        result_str: 搜索工具返回的结果字符串
        
    Returns:
        文档列表，每个文档包含 title, relevance, path
    """
    try:
        # 查找JSON部分
        if "[Search] Found" in result_str:
            # 提取JSON部分
            json_start = result_str.find('{')
            json_end = result_str.rfind('}') + 1
            if json_start != -1 and json_end != -1:
                json_str = result_str[json_start:json_end]
                result_data = json.loads(json_str)
                return result_data.get('documents', [])
        return []
    except Exception as e:
        logger.error(f"解析搜索结果失败: {e}")
        return []

def find_groundtruth_rank(documents: List[Dict[str, Any]], groundtruth_data: Dict[str, str]) -> int:
    """
    在搜索结果中查找groundtruth的排名
    
    Args:
        documents: 搜索返回的文档列表
        groundtruth_data: groundtruth信息，包含path和filename
        
    Returns:
        排名（1-based），如果未找到返回-1
    """
    # 获取groundtruth的多种标识
    gt_pdf_path = groundtruth_data.get('ground_truth_pdf', '')
    gt_filename = groundtruth_data.get('ground_truth_filename', '')
    gt_subfolder = groundtruth_data.get('subfolder', '')
    
    # 标准化路径
    gt_pdf_path_normalized = os.path.normpath(gt_pdf_path).replace('\\', '/')
    gt_filename_normalized = os.path.basename(gt_filename) if gt_filename else ''
    
    logger.info(f"查找groundtruth: {gt_filename} (路径: {gt_pdf_path})")
    
    for i, doc in enumerate(documents, 1):
        doc_path = doc.get('path', '')
        doc_title = doc.get('title', '')
        
        # 标准化文档路径
        doc_path_normalized = os.path.normpath(doc_path).replace('\\', '/')
        doc_filename = os.path.basename(doc_path_normalized)
        
        logger.debug(f"  检查文档 {i}: {doc_title} (路径: {doc_path})")
        
        # 多种匹配方式
        match_conditions = [
            # 完整路径匹配
            doc_path_normalized == gt_pdf_path_normalized,
            # 路径包含关系
            gt_pdf_path_normalized in doc_path_normalized,
            doc_path_normalized in gt_pdf_path_normalized,
            # 文件名匹配
            doc_filename == gt_filename_normalized,
            gt_filename_normalized in doc_filename,
            doc_filename in gt_filename_normalized,
            # 标题匹配
            gt_filename_normalized in doc_title,
            doc_title in gt_filename_normalized,
            # 子文件夹匹配（如果路径中包含子文件夹）
            gt_subfolder and gt_subfolder in doc_path_normalized,
            # 去除扩展名的文件名匹配
            os.path.splitext(doc_filename)[0] == os.path.splitext(gt_filename_normalized)[0]
        ]
        
        if any(match_conditions):
            logger.info(f"  找到匹配！排名: {i}")
            return i
    
    logger.info("  未找到匹配的文档")
    return -1

def evaluate_search_performance(questions_file: str, output_file: str = None) -> Dict[str, Any]:
    """
    评估搜索性能
    
    Args:
        questions_file: 问题文件路径
        output_file: 输出文件路径，如果为None则不保存文件
        
    Returns:
        评估结果
    """
    # 初始化搜索工具
    search_tool = Search(function_list=["search_doc_by_index", "search_doc_by_embed", "search_doc_by_bm25"])
    
    # 加载问题
    questions = load_questions(questions_file)
    if not questions:
        return {"error": "无法加载问题文件"}
    
    results = []
    stats = {
        "total_questions": len(questions),
        "found_in_top10": 0,
        "not_found": 0,
        "rank_distribution": {**{str(i): 0 for i in range(1, 11)}, "not_found": 0}
    }
    
    logger.info(f"开始评估 {len(questions)} 个问题...")
    
    for i, question_data in enumerate(questions, 1):
        try:
            # 提取问题和groundtruth信息
            question = question_data.get('question', '')
            groundtruth_info = {
                'ground_truth_pdf': question_data.get('ground_truth_pdf', ''),
                'ground_truth_filename': question_data.get('ground_truth_filename', ''),
                'subfolder': question_data.get('subfolder', '')
            }
            
            if not question:
                logger.warning(f"问题 {i}: 缺少问题内容")
                continue
            
            logger.info(f"处理问题 {i}/{len(questions)}")
            logger.info(f"问题: {question[:100]}...")
            logger.info(f"目标文档: {groundtruth_info['ground_truth_filename']}")
            
            # 执行搜索
            search_params = {
                "query": question,
                "top_k": 10
            }
            
            search_result = search_tool.call(search_params)
            logger.info(f"搜索完成，结果长度: {len(search_result)}")
            
            # 解析搜索结果
            documents = parse_search_result(search_result)
            logger.info(f"解析得到 {len(documents)} 个文档")
            
            # 查找groundtruth排名
            rank = find_groundtruth_rank(documents, groundtruth_info)
            
            # 记录结果
            result_entry = {
                "question_id": i,
                "question": question,
                "ground_truth_pdf": groundtruth_info['ground_truth_pdf'],
                "ground_truth_filename": groundtruth_info['ground_truth_filename'],
                "subfolder": groundtruth_info['subfolder'],
                "answer": question_data.get('answer', ''),
                "rank": rank,
                "found_in_top10": rank != -1 and rank <= 10,
                "top10_documents": documents[:10]  # 保存top10文档用于调试
            }
            
            results.append(result_entry)
            
            # 更新统计
            if rank != -1 and rank <= 10:
                stats["found_in_top10"] += 1
                stats["rank_distribution"][str(rank)] += 1
                logger.info(f"✓ 问题 {i} 完成，groundtruth排名: {rank}")
            else:
                stats["not_found"] += 1
                stats["rank_distribution"]["not_found"] += 1
                logger.info(f"✗ 问题 {i} 完成，groundtruth未找到")
            
            # 打印top3结果用于调试
            logger.info("Top 3 搜索结果:")
            for j, doc in enumerate(documents[:3], 1):
                logger.info(f"  {j}. {doc.get('title', 'No title')} (相关性: {doc.get('relevance', 0):.3f})")
                logger.info(f"     路径: {doc.get('path', 'No path')}")
            
        except Exception as e:
            logger.error(f"处理问题 {i} 时出错: {e}", exc_info=True)
            result_entry = {
                "question_id": i,
                "question": question_data.get('question', ''),
                "ground_truth_pdf": question_data.get('ground_truth_pdf', ''),
                "ground_truth_filename": question_data.get('ground_truth_filename', ''),
                "subfolder": question_data.get('subfolder', ''),
                "answer": question_data.get('answer', ''),
                "rank": -1,
                "found_in_top10": False,
                "error": str(e)
            }
            results.append(result_entry)
            stats["not_found"] += 1
            stats["rank_distribution"]["not_found"] += 1
    
    # 计算最终统计
    stats["accuracy_top10"] = stats["found_in_top10"] / stats["total_questions"] if stats["total_questions"] > 0 else 0
    stats["average_rank"] = sum(r["rank"] for r in results if r["rank"] != -1) / max(1, stats["found_in_top10"])
    
    # 计算各排名段的统计
    top1_count = stats["rank_distribution"]["1"]
    top3_count = sum(stats["rank_distribution"][str(i)] for i in range(1, 4))
    top5_count = sum(stats["rank_distribution"][str(i)] for i in range(1, 6))
    
    # 准备最终结果
    final_result = {
        "statistics": stats,
        "detailed_results": results,
        "summary": {
            "total_questions": stats["total_questions"],
            "found_in_top1": top1_count,
            "found_in_top3": top3_count,
            "found_in_top5": top5_count,
            "found_in_top10": stats["found_in_top10"],
            "not_found": stats["not_found"],
            "accuracy_top1": f"{top1_count / stats['total_questions']:.2%}",
            "accuracy_top3": f"{top3_count / stats['total_questions']:.2%}",
            "accuracy_top5": f"{top5_count / stats['total_questions']:.2%}",
            "accuracy_top10": f"{stats['accuracy_top10']:.2%}",
            "average_rank_when_found": f"{stats['average_rank']:.2f}" if stats["found_in_top10"] > 0 else "N/A"
        }
    }
    
    # 保存结果到文件
    if output_file:
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(final_result, f, ensure_ascii=False, indent=2)
            logger.info(f"结果已保存到: {output_file}")
        except Exception as e:
            logger.error(f"保存结果文件失败: {e}")
    
    # 打印摘要
    print("\n" + "="*80)
    print("评估结果摘要")
    print("="*80)
    print(f"总问题数: {stats['total_questions']}")
    print(f"Top1准确率: {top1_count / stats['total_questions']:.2%} ({top1_count}/{stats['total_questions']})")
    print(f"Top3准确率: {top3_count / stats['total_questions']:.2%} ({top3_count}/{stats['total_questions']})")
    print(f"Top5准确率: {top5_count / stats['total_questions']:.2%} ({top5_count}/{stats['total_questions']})")
    print(f"Top10准确率: {stats['accuracy_top10']:.2%} ({stats['found_in_top10']}/{stats['total_questions']})")
    if stats["found_in_top10"] > 0:
        print(f"找到时的平均排名: {stats['average_rank']:.2f}")
    
    print("\n详细排名分布:")
    for rank in range(1, 11):
        count = stats["rank_distribution"][str(rank)]
        if count > 0:
            percentage = count / stats['total_questions'] * 100
            print(f"  排名 {rank}: {count} 个问题 ({percentage:.1f}%)")
    if stats["rank_distribution"]["not_found"] > 0:
        not_found_count = stats["rank_distribution"]["not_found"]
        percentage = not_found_count / stats['total_questions'] * 100
        print(f"  未找到: {not_found_count} 个问题 ({percentage:.1f}%)")
    
    return final_result

def main():
    """主函数"""
    questions_file = r"C:\Users\kexinsun\my_project\ToKexin\paper_search\single_pdf_questions_v1_test.json"
    output_file = "QA_search_evaluation_results_add.json"
    
    # 检查输入文件是否存在
    if not os.path.exists(questions_file):
        print(f"错误: 问题文件不存在: {questions_file}")
        return
    
    # 执行评估
    results = evaluate_search_performance(questions_file, output_file)
    
    if "error" in results:
        print(f"评估失败: {results['error']}")
    else:
        print(f"\n评估完成！详细结果已保存到: {output_file}")

if __name__ == "__main__":
    main()