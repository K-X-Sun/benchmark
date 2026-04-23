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

def find_groundtruth_rank(documents: List[Dict[str, Any]], groundtruth_path: str, groundtruth_filename: str, subfolder: str = '') -> int:
    """
    在搜索结果中查找单个groundtruth的排名
    
    Args:
        documents: 搜索返回的文档列表
        groundtruth_path: groundtruth路径
        groundtruth_filename: groundtruth文件名
        subfolder: 子文件夹名
        
    Returns:
        排名（1-based），如果未找到返回-1
    """
    # 标准化路径
    gt_pdf_path_normalized = os.path.normpath(groundtruth_path).replace('\\', '/')
    gt_filename_normalized = os.path.basename(groundtruth_filename) if groundtruth_filename else ''
    
    logger.debug(f"查找groundtruth: {gt_filename_normalized} (路径: {groundtruth_path})")
    
    for i, doc in enumerate(documents, 1):
        doc_path = doc.get('path', '')
        doc_title = doc.get('title', '')
        
        # 标准化文档路径
        doc_path_normalized = os.path.normpath(doc_path).replace('\\', '/')
        doc_filename = os.path.basename(doc_path_normalized)
        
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
            subfolder and subfolder in doc_path_normalized,
            # 去除扩展名的文件名匹配
            os.path.splitext(doc_filename)[0] == os.path.splitext(gt_filename_normalized)[0]
        ]
        
        if any(match_conditions):
            logger.debug(f"  找到匹配！排名: {i}")
            return i
    
    logger.debug("  未找到匹配的文档")
    return -1

def find_both_groundtruths_rank(documents: List[Dict[str, Any]], question_data: Dict[str, Any]) -> Dict[str, int]:
    """
    在搜索结果中查找两个groundtruth的排名
    
    Args:
        documents: 搜索返回的文档列表
        question_data: 问题数据，包含两个groundtruth的信息
        
    Returns:
        包含两个groundtruth排名的字典
    """
    # 提取两个groundtruth的信息
    gt1_info = {
        'path': question_data.get('ground_truth_pdf1', question_data.get('pdf_paths', [''])[0] if question_data.get('pdf_paths') else ''),
        'filename': question_data.get('ground_truth_filename1', question_data.get('pdf_names', [''])[0] if question_data.get('pdf_names') else ''),
        'subfolder': question_data.get('subfolder1', question_data.get('subfolders', [''])[0] if question_data.get('subfolders') else '')
    }
    
    gt2_info = {
        'path': question_data.get('ground_truth_pdf2', question_data.get('pdf_paths', ['', ''])[1] if len(question_data.get('pdf_paths', [])) > 1 else ''),
        'filename': question_data.get('ground_truth_filename2', question_data.get('pdf_names', ['', ''])[1] if len(question_data.get('pdf_names', [])) > 1 else ''),
        'subfolder': question_data.get('subfolder2', question_data.get('subfolders', ['', ''])[1] if len(question_data.get('subfolders', [])) > 1 else '')
    }
    
    logger.info(f"查找两个groundtruth:")
    logger.info(f"  GT1: {gt1_info['filename']} (路径: {gt1_info['path']})")
    logger.info(f"  GT2: {gt2_info['filename']} (路径: {gt2_info['path']})")
    
    # 查找两个groundtruth的排名
    rank1 = find_groundtruth_rank(documents, gt1_info['path'], gt1_info['filename'], gt1_info['subfolder'])
    rank2 = find_groundtruth_rank(documents, gt2_info['path'], gt2_info['filename'], gt2_info['subfolder'])
    
    logger.info(f"  GT1排名: {rank1}, GT2排名: {rank2}")
    
    return {
        'groundtruth1_rank': rank1,
        'groundtruth2_rank': rank2,
        'groundtruth1_info': gt1_info,
        'groundtruth2_info': gt2_info
    }

def evaluate_search_performance(questions_file: str, output_file: str = None) -> Dict[str, Any]:
    """
    评估搜索性能（两个groundtruth版本）
    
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
        "both_found_in_top10": 0,
        "at_least_one_found_in_top10": 0,
        "neither_found": 0,
        "gt1_found_in_top10": 0,
        "gt2_found_in_top10": 0,
        "rank_distribution_gt1": {**{str(i): 0 for i in range(1, 11)}, "not_found": 0},
        "rank_distribution_gt2": {**{str(i): 0 for i in range(1, 11)}, "not_found": 0}
    }
    
    logger.info(f"开始评估 {len(questions)} 个问题...")
    
    for i, question_data in enumerate(questions, 1):
        try:
            # 提取问题
            question = question_data.get('question', '')
            
            if not question:
                logger.warning(f"问题 {i}: 缺少问题内容")
                continue
            
            logger.info(f"处理问题 {i}/{len(questions)}")
            logger.info(f"问题: {question[:100]}...")
            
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
            
            # 查找两个groundtruth的排名
            rank_info = find_both_groundtruths_rank(documents, question_data)
            
            rank1 = rank_info['groundtruth1_rank']
            rank2 = rank_info['groundtruth2_rank']
            
            # 记录结果
            result_entry = {
                "question_id": i,
                "question": question,
                "answer": question_data.get('answer', ''),
                "groundtruth1_path": rank_info['groundtruth1_info']['path'],
                "groundtruth1_filename": rank_info['groundtruth1_info']['filename'],
                "groundtruth1_subfolder": rank_info['groundtruth1_info']['subfolder'],
                "groundtruth1_rank": rank1,
                "groundtruth2_path": rank_info['groundtruth2_info']['path'],
                "groundtruth2_filename": rank_info['groundtruth2_info']['filename'],
                "groundtruth2_subfolder": rank_info['groundtruth2_info']['subfolder'],
                "groundtruth2_rank": rank2,
                "both_found_in_top10": (rank1 != -1 and rank1 <= 10) and (rank2 != -1 and rank2 <= 10),
                "at_least_one_found_in_top10": (rank1 != -1 and rank1 <= 10) or (rank2 != -1 and rank2 <= 10),
                "top10_documents": documents[:10]  # 保存top10文档用于调试
            }
            
            results.append(result_entry)
            
            # 更新统计
            gt1_found = rank1 != -1 and rank1 <= 10
            gt2_found = rank2 != -1 and rank2 <= 10
            
            if gt1_found:
                stats["gt1_found_in_top10"] += 1
                stats["rank_distribution_gt1"][str(rank1)] += 1
            else:
                stats["rank_distribution_gt1"]["not_found"] += 1
            
            if gt2_found:
                stats["gt2_found_in_top10"] += 1
                stats["rank_distribution_gt2"][str(rank2)] += 1
            else:
                stats["rank_distribution_gt2"]["not_found"] += 1
            
            if gt1_found and gt2_found:
                stats["both_found_in_top10"] += 1
                logger.info(f"✓✓ 问题 {i} 完成，两个groundtruth都找到: GT1排名{rank1}, GT2排名{rank2}")
            elif gt1_found or gt2_found:
                stats["at_least_one_found_in_top10"] += 1
                logger.info(f"✓ 问题 {i} 完成，找到一个groundtruth: GT1排名{rank1}, GT2排名{rank2}")
            else:
                stats["neither_found"] += 1
                logger.info(f"✗ 问题 {i} 完成，两个groundtruth都未找到")
            
            # 打印top5结果用于调试
            logger.info("Top 5 搜索结果:")
            for j, doc in enumerate(documents[:5], 1):
                logger.info(f"  {j}. {doc.get('title', 'No title')} (相关性: {doc.get('relevance', 0):.3f})")
                logger.info(f"     路径: {doc.get('path', 'No path')}")
            
        except Exception as e:
            logger.error(f"处理问题 {i} 时出错: {e}", exc_info=True)
            result_entry = {
                "question_id": i,
                "question": question_data.get('question', ''),
                "answer": question_data.get('answer', ''),
                "groundtruth1_path": question_data.get('ground_truth_pdf1', ''),
                "groundtruth1_filename": question_data.get('ground_truth_filename1', ''),
                "groundtruth1_subfolder": question_data.get('subfolder1', ''),
                "groundtruth1_rank": -1,
                "groundtruth2_path": question_data.get('ground_truth_pdf2', ''),
                "groundtruth2_filename": question_data.get('ground_truth_filename2', ''),
                "groundtruth2_subfolder": question_data.get('subfolder2', ''),
                "groundtruth2_rank": -1,
                "both_found_in_top10": False,
                "at_least_one_found_in_top10": False,
                "error": str(e)
            }
            results.append(result_entry)
            stats["neither_found"] += 1
            stats["rank_distribution_gt1"]["not_found"] += 1
            stats["rank_distribution_gt2"]["not_found"] += 1
    
    # 计算最终统计
    total = stats["total_questions"]
    stats["both_found_accuracy"] = stats["both_found_in_top10"] / total if total > 0 else 0
    stats["at_least_one_accuracy"] = stats["at_least_one_found_in_top10"] / total if total > 0 else 0
    stats["gt1_accuracy"] = stats["gt1_found_in_top10"] / total if total > 0 else 0
    stats["gt2_accuracy"] = stats["gt2_found_in_top10"] / total if total > 0 else 0
    
    # 计算平均排名
    gt1_ranks = [r["groundtruth1_rank"] for r in results if r["groundtruth1_rank"] != -1]
    gt2_ranks = [r["groundtruth2_rank"] for r in results if r["groundtruth2_rank"] != -1]
    
    stats["gt1_average_rank"] = sum(gt1_ranks) / len(gt1_ranks) if gt1_ranks else 0
    stats["gt2_average_rank"] = sum(gt2_ranks) / len(gt2_ranks) if gt2_ranks else 0
    
    # 计算各排名段的统计
    def get_rank_stats(rank_dist):
        top1 = rank_dist["1"]
        top3 = sum(rank_dist[str(i)] for i in range(1, 4))
        top5 = sum(rank_dist[str(i)] for i in range(1, 6))
        top10 = sum(rank_dist[str(i)] for i in range(1, 11))
        return top1, top3, top5, top10
    
    gt1_top1, gt1_top3, gt1_top5, gt1_top10 = get_rank_stats(stats["rank_distribution_gt1"])
    gt2_top1, gt2_top3, gt2_top5, gt2_top10 = get_rank_stats(stats["rank_distribution_gt2"])
    
    # 准备最终结果
    final_result = {
        "statistics": stats,
        "detailed_results": results,
        "summary": {
            "total_questions": total,
            "both_found_in_top10": stats["both_found_in_top10"],
            "at_least_one_found_in_top10": stats["at_least_one_found_in_top10"],
            "neither_found": stats["neither_found"],
            "both_found_accuracy": f"{stats['both_found_accuracy']:.2%}",
            "at_least_one_accuracy": f"{stats['at_least_one_accuracy']:.2%}",
            "groundtruth1_stats": {
                "found_in_top1": gt1_top1,
                "found_in_top3": gt1_top3,
                "found_in_top5": gt1_top5,
                "found_in_top10": gt1_top10,
                "accuracy_top1": f"{gt1_top1 / total:.2%}",
                "accuracy_top3": f"{gt1_top3 / total:.2%}",
                "accuracy_top5": f"{gt1_top5 / total:.2%}",
                "accuracy_top10": f"{gt1_top10 / total:.2%}",
                "average_rank_when_found": f"{stats['gt1_average_rank']:.2f}" if stats['gt1_average_rank'] > 0 else "N/A"
            },
            "groundtruth2_stats": {
                "found_in_top1": gt2_top1,
                "found_in_top3": gt2_top3,
                "found_in_top5": gt2_top5,
                "found_in_top10": gt2_top10,
                "accuracy_top1": f"{gt2_top1 / total:.2%}",
                "accuracy_top3": f"{gt2_top3 / total:.2%}",
                "accuracy_top5": f"{gt2_top5 / total:.2%}",
                "accuracy_top10": f"{gt2_top10 / total:.2%}",
                "average_rank_when_found": f"{stats['gt2_average_rank']:.2f}" if stats['gt2_average_rank'] > 0 else "N/A"
            }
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
    print("评估结果摘要（两个Groundtruth）")
    print("="*80)
    print(f"总问题数: {total}")
    print(f"两个都找到: {stats['both_found_in_top10']} ({stats['both_found_accuracy']:.2%})")
    print(f"至少找到一个: {stats['at_least_one_found_in_top10']} ({stats['at_least_one_accuracy']:.2%})")
    print(f"两个都未找到: {stats['neither_found']} ({stats['neither_found'] / total:.2%})")
    
    print(f"\nGroundtruth 1 统计:")
    print(f"  Top1: {gt1_top1} ({gt1_top1 / total:.2%})")
    print(f"  Top3: {gt1_top3} ({gt1_top3 / total:.2%})")
    print(f"  Top5: {gt1_top5} ({gt1_top5 / total:.2%})")
    print(f"  Top10: {gt1_top10} ({gt1_top10 / total:.2%})")
    if stats['gt1_average_rank'] > 0:
        print(f"  平均排名: {stats['gt1_average_rank']:.2f}")
    
    print(f"\nGroundtruth 2 统计:")
    print(f"  Top1: {gt2_top1} ({gt2_top1 / total:.2%})")
    print(f"  Top3: {gt2_top3} ({gt2_top3 / total:.2%})")
    print(f"  Top5: {gt2_top5} ({gt2_top5 / total:.2%})")
    print(f"  Top10: {gt2_top10} ({gt2_top10 / total:.2%})")
    if stats['gt2_average_rank'] > 0:
        print(f"  平均排名: {stats['gt2_average_rank']:.2f}")
    
    return final_result

def main():
    """主函数"""
    questions_file = r"C:\Users\kexinsun\my_project\ToKexin\paper_search\two_pdf_questions_v2.json"  # 更新为两个PDF的问题文件
    output_file = "QA_search_evaluation_results_two_gt.json"
    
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