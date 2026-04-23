"""
问题质量评估和清洗工具
调用原始的Search agent进行问题评估，生成高质量问题集
"""

import os
import json
import datetime
from typing import Dict, List, Optional, Tuple
from pathlib import Path

# 导入你原始的Search类 - 请根据实际文件名修改
from tool_search_agent import Search  # 替换为你的实际文件名


class QuestionCleaner:
    """问题清洗器 - 基于Search agent评估问题质量"""
    
    def __init__(self, search_tool: Search):
        """
        初始化问题清洗器
        
        Args:
            search_tool: 已配置的Search工具实例
        """
        self.search_tool = search_tool
        
    def normalize_path(self, path: str) -> str:
        """
        标准化文件路径以便比较
        
        Args:
            path: 原始文件路径
            
        Returns:
            标准化后的路径
        """
        return os.path.normpath(path).lower().replace('\\', '/')
    
    def find_ground_truth_position(self, search_results: List[Dict], ground_truth_path: str) -> Optional[int]:
        """
        在搜索结果中查找ground truth的位置
        
        Args:
            search_results: 搜索结果列表
            ground_truth_path: ground truth文档路径
            
        Returns:
            如果找到返回位置(1-based)，否则返回None
        """
        normalized_gt = self.normalize_path(ground_truth_path)
        gt_filename = os.path.basename(ground_truth_path).lower()
        
        for i, result in enumerate(search_results[:3]):  # 只检查top3
            result_path = self.normalize_path(result.get('path', ''))
            result_filename = os.path.basename(result.get('path', '')).lower()
            
            # 完整路径匹配
            if normalized_gt in result_path or result_path in normalized_gt:
                return i + 1
                
            # 文件名匹配
            if gt_filename == result_filename:
                return i + 1
                
        return None
    
    def evaluate_single_question(self, question_data: Dict, question_index: int) -> Dict:
        """
        评估单个问题的质量
        
        Args:
            question_data: 问题数据字典
            question_index: 问题索引
            
        Returns:
            评估结果字典
        """
        question = question_data.get('question', '')
        ground_truth_path = question_data.get('ground_truth_pdf', '')
        ground_truth_filename = question_data.get('ground_truth_filename', '')
        
        print(f"\n[{question_index}] 评估问题: {question[:80]}...")
        print(f"Ground Truth: {ground_truth_filename}")
        
        try:
            # 使用Search agent进行搜索
            search_params = {"query": question}
            search_result = self.search_tool.call(search_params)
            
            # 解析搜索结果
            search_results = self._parse_search_result(search_result)
            if search_results is None:
                return self._create_error_result(question_data, "Failed to parse search results")
            
            # 获取top3结果
            top3_results = search_results[:3]
            
            # 查找ground truth位置
            gt_position = self.find_ground_truth_position(search_results, ground_truth_path)
            
            # 构建评估结果
            result = {
                "question_index": question_index,
                "question": question,
                "ground_truth_filename": ground_truth_filename,
                "ground_truth_path": ground_truth_path,
                "subfolder": question_data.get('subfolder', ''),
                "answer": question_data.get('answer', ''),
                "original_question_data": question_data,  # 保存原始数据
                "search_info": {
                    "total_results": len(search_results),
                    "top3_results": [
                        {
                            "rank": i + 1,
                            "title": doc.get('title', 'Unknown'),
                            "path": doc.get('path', 'Unknown'),
                            "relevance": doc.get('relevance', 0.0),
                            "filename": os.path.basename(doc.get('path', 'Unknown'))
                        }
                        for i, doc in enumerate(top3_results)
                    ]
                }
            }
            
            # 添加评估结果
            if gt_position is not None:
                result.update({
                    "evaluation": {
                        "status": "found_in_top3",
                        "ground_truth_rank": gt_position,
                        "in_top3": True,
                        "is_rank1": gt_position == 1,
                        "is_good_question": True
                    }
                })
                print(f"✅ Ground Truth找到! 排名: {gt_position}")
            else:
                result.update({
                    "evaluation": {
                        "status": "not_in_top3",
                        "ground_truth_rank": None,
                        "in_top3": False,
                        "is_rank1": False,
                        "is_good_question": False,
                        "top3_filenames": [
                            os.path.basename(doc.get('path', 'Unknown'))
                            for doc in top3_results
                        ]
                    }
                })
                print(f"❌ Ground Truth未在Top3中找到")
                print(f"Top3结果: {[os.path.basename(doc.get('path', '')) for doc in top3_results]}")
            
            return result
            
        except Exception as e:
            error_msg = f"评估问题时出错: {str(e)}"
            print(f"❌ {error_msg}")
            return self._create_error_result(question_data, error_msg)
    
    def _parse_search_result(self, search_result) -> Optional[List[Dict]]:
        """
        解析搜索结果
        
        Args:
            search_result: 搜索工具返回的结果
            
        Returns:
            解析后的结果列表，如果解析失败返回None
        """
        if isinstance(search_result, str):
            try:
                return json.loads(search_result)
            except json.JSONDecodeError:
                return None
        elif isinstance(search_result, list):
            return search_result
        else:
            return None
    
    def _create_error_result(self, question_data: Dict, error_msg: str) -> Dict:
        """
        创建错误结果
        
        Args:
            question_data: 原始问题数据
            error_msg: 错误信息
            
        Returns:
            错误结果字典
        """
        return {
            "question": question_data.get('question', ''),
            "ground_truth_filename": question_data.get('ground_truth_filename', ''),
            "ground_truth_path": question_data.get('ground_truth_pdf', ''),
            "original_question_data": question_data,
            "evaluation": {
                "status": "error",
                "error": error_msg,
                "is_good_question": False
            }
        }
    
    def clean_questions_batch(self, questions_file: str, output_dir: str = None) -> Dict:
        """
        批量清洗问题
        
        Args:
            questions_file: 问题文件路径
            output_dir: 输出目录路径
            
        Returns:
            清洗结果统计
        """
        # 设置输出目录
        if output_dir is None:
            output_dir = os.path.dirname(questions_file)
        os.makedirs(output_dir, exist_ok=True)
        
        # 加载问题数据
        print(f"📁 加载问题文件: {questions_file}")
        try:
            with open(questions_file, 'r', encoding='utf-8') as f:
                questions_data = json.load(f)
        except Exception as e:
            print(f"❌ 加载问题文件失败: {str(e)}")
            return None
        
        print(f"📊 总共 {len(questions_data)} 个问题需要评估")
        
        # 初始化统计信息
        stats = {
            "total_questions": len(questions_data),
            "found_in_top3": 0,
            "not_in_top3": 0,
            "rank1_count": 0,
            "errors": 0,
            "rank_distribution": {1: 0, 2: 0, 3: 0},
            "success_rate": 0.0,
            "rank1_rate": 0.0
        }
        
        # 存储结果
        all_evaluation_results = []
        top3_questions = []  # 原始格式的top3问题
        rank1_questions = []  # 原始格式的rank1问题
        failed_questions = []  # 失败的问题
        
        # 逐个评估问题
        for i, question_data in enumerate(questions_data, 1):
            print(f"\n{'='*100}")
            print(f"🔍 进度: {i}/{len(questions_data)}")
            
            result = self.evaluate_single_question(question_data, i)
            all_evaluation_results.append(result)
            
            # 更新统计信息
            evaluation = result.get('evaluation', {})
            status = evaluation.get('status', 'error')
            
            if status == 'found_in_top3':
                stats['found_in_top3'] += 1
                rank = evaluation.get('ground_truth_rank')
                if rank in stats['rank_distribution']:
                    stats['rank_distribution'][rank] += 1
                
                # 添加到相应列表
                top3_questions.append(question_data)
                if rank == 1:
                    stats['rank1_count'] += 1
                    rank1_questions.append(question_data)
                    
            elif status == 'not_in_top3':
                stats['not_in_top3'] += 1
                failed_questions.append({
                    "question_data": question_data,
                    "evaluation_result": result
                })
            else:
                stats['errors'] += 1
                failed_questions.append({
                    "question_data": question_data,
                    "evaluation_result": result
                })
        
        # 计算成功率
        stats['success_rate'] = (stats['found_in_top3'] / stats['total_questions']) * 100
        stats['rank1_rate'] = (stats['rank1_count'] / stats['total_questions']) * 100
        
        # 保存结果文件
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_files = self._save_cleaning_results(
            output_dir, timestamp, questions_file, stats, 
            all_evaluation_results, top3_questions, rank1_questions, failed_questions
        )
        
        # 打印统计结果
        self._print_cleaning_statistics(stats, saved_files)
        
        return {
            "statistics": stats,
            "all_evaluation_results": all_evaluation_results,
            "top3_questions": top3_questions,
            "rank1_questions": rank1_questions,
            "failed_questions": failed_questions,
            "saved_files": saved_files
        }
    
    def _save_cleaning_results(self, output_dir: str, timestamp: str, questions_file: str,
                              stats: Dict, all_results: List, top3_questions: List, 
                              rank1_questions: List, failed_questions: List) -> Dict:
        """
        保存清洗结果到文件
        
        Args:
            output_dir: 输出目录
            timestamp: 时间戳
            questions_file: 原始问题文件路径
            stats: 统计信息
            all_results: 所有评估结果
            top3_questions: top3问题列表
            rank1_questions: rank1问题列表
            failed_questions: 失败问题列表
            
        Returns:
            保存的文件路径字典
        """
        saved_files = {}
        
        # 1. 详细评估报告
        detailed_report_file = os.path.join(output_dir, f"question_cleaning_report_{timestamp}.json")
        detailed_report = {
            "cleaning_info": {
                "timestamp": timestamp,
                "original_questions_file": questions_file,
                "total_questions": len(all_results)
            },
            "statistics": stats,
            "detailed_evaluation_results": all_results
        }
        
        with open(detailed_report_file, 'w', encoding='utf-8') as f:
            json.dump(detailed_report, f, ensure_ascii=False, indent=2)
        saved_files['detailed_report'] = detailed_report_file
        
        # 2. 清洗后的Top3问题集（原始格式）
        top3_file = os.path.join(output_dir, f"cleaned_top3_questions_{timestamp}.json")
        with open(top3_file, 'w', encoding='utf-8') as f:
            json.dump(top3_questions, f, ensure_ascii=False, indent=2)
        saved_files['top3_questions'] = top3_file
        
        # 3. 清洗后的Rank1问题集（原始格式）
        rank1_file = os.path.join(output_dir, f"cleaned_rank1_questions_{timestamp}.json")
        with open(rank1_file, 'w', encoding='utf-8') as f:
            json.dump(rank1_questions, f, ensure_ascii=False, indent=2)
        saved_files['rank1_questions'] = rank1_file
        
        # 4. 失败问题分析报告
        failed_report_file = os.path.join(output_dir, f"failed_questions_analysis_{timestamp}.json")
        failed_report = {
            "summary": {
                "total_failed": len(failed_questions),
                "not_in_top3_count": len([f for f in failed_questions if f['evaluation_result'].get('evaluation', {}).get('status') == 'not_in_top3']),
                "error_count": len([f for f in failed_questions if f['evaluation_result'].get('evaluation', {}).get('status') == 'error'])
            },
            "failed_questions": failed_questions
        }
        
        with open(failed_report_file, 'w', encoding='utf-8') as f:
            json.dump(failed_report, f, ensure_ascii=False, indent=2)
        saved_files['failed_analysis'] = failed_report_file
        
        return saved_files
    
    def _print_cleaning_statistics(self, stats: Dict, saved_files: Dict):
        """
        打印清洗统计结果
        
        Args:
            stats: 统计信息
            saved_files: 保存的文件路径
        """
        print(f"\n{'='*100}")
        print("🧹 问题清洗结果统计")
        print(f"{'='*100}")
        print(f"📊 总问题数: {stats['total_questions']}")
        print(f"✅ 在Top3中: {stats['found_in_top3']} ({stats['success_rate']:.1f}%)")
        print(f"❌ 不在Top3中: {stats['not_in_top3']}")
        print(f"🥇 Rank1问题: {stats['rank1_count']} ({stats['rank1_rate']:.1f}%)")
        print(f"⚠️  错误: {stats['errors']}")
        
        print(f"\n📈 排名分布:")
        for rank, count in stats['rank_distribution'].items():
            if count > 0:
                percentage = (count / stats['total_questions']) * 100
                print(f"   Rank {rank}: {count} 个问题 ({percentage:.1f}%)")
        
        print(f"\n📁 生成的文件:")
        print(f"   📋 详细评估报告: {saved_files['detailed_report']}")
        print(f"   🎯 Top3问题集: {saved_files['top3_questions']}")
        print(f"   🏆 Rank1问题集: {saved_files['rank1_questions']}")
        print(f"   🔍 失败问题分析: {saved_files['failed_analysis']}")
        print(f"{'='*100}")


def clean_questions(questions_file: str, output_dir: str = None) -> Dict:
    """
    问题清洗的主函数
    
    Args:
        questions_file: 问题文件路径
        output_dir: 输出目录路径
        
    Returns:
        清洗结果
    """
    print("🚀 启动问题质量清洗系统")
    print("="*100)
    
    # 检查输入文件
    if not os.path.exists(questions_file):
        print(f"❌ 错误: 问题文件不存在: {questions_file}")
        return None
    
    try:
        # 1. 初始化Search工具
        print("🔧 1. 初始化Search工具...")
        search_tool = Search(function_list=["search_doc_by_index", "search_doc_by_embed"])
        
        # 2. 初始化问题清洗器
        print("🧹 2. 初始化问题清洗器...")
        cleaner = QuestionCleaner(search_tool)
        
        # 3. 执行批量清洗
        print("⚡ 3. 开始批量清洗...")
        results = cleaner.clean_questions_batch(questions_file, output_dir)
        
        if results:
            print(f"\n🎉 4. 清洗完成!")
            print(f"   📊 Top3问题: {len(results['top3_questions'])} 个")
            print(f"   🏆 Rank1问题: {len(results['rank1_questions'])} 个")
            print(f"   📁 所有结果文件已保存")
            
            return results
        else:
            print("❌ 清洗失败")
            return None
            
    except Exception as e:
        print(f"❌ 清洗过程中出现错误: {str(e)}")
        return None


def main():
    """主函数"""
    print("🧹 问题质量清洗工具")
    print("="*50)
    
    # 获取输入参数
    questions_file = "paper_search/single_pdf_questions_v1.json"
    # if not questions_file:
    #     # 默认路径
    #     questions_file = "paper_search/single_pdf_questions_v1.json"
    #     print(f"使用默认路径: {questions_file}")
    
    output_dir = "paper_search/single_qa_agent_output.json"
    # if not output_dir:
    #     output_dir = None
    #     print("使用默认输出目录")
    
    # 确认执行
    print(f"\n📋 配置信息:")
    print(f"   输入文件: {questions_file}")
    print(f"   输出目录: {output_dir or '默认(与输入文件同目录)'}")
    
    confirm = input("\n🚀 是否开始清洗? (y/n): ").lower().strip()
    if confirm != 'y':
        print("❌ 取消执行")
        return
    
    # 执行清洗
    results = clean_questions(questions_file, output_dir)
    
    if results:
        # 显示清洗结果摘要
        stats = results['statistics']
        print(f"\n📊 清洗摘要:")
        print(f"   原始问题: {stats['total_questions']} 个")
        print(f"   保留问题: {stats['found_in_top3']} 个 ({stats['success_rate']:.1f}%)")
        print(f"   移除问题: {stats['not_in_top3'] + stats['errors']} 个")
        print(f"   最佳问题: {stats['rank1_count']} 个 ({stats['rank1_rate']:.1f}%)")
        
        # 询问是否查看详细信息
        show_details = input("\n🔍 是否显示详细的失败问题信息? (y/n): ").lower().strip()
        if show_details == 'y':
            failed_questions = results['failed_questions']
            print(f"\n❌ 失败问题详情 (前5个):")
            for i, failed in enumerate(failed_questions[:5], 1):
                question_data = failed['question_data']
                evaluation = failed['evaluation_result'].get('evaluation', {})
                print(f"   {i}. {question_data['question'][:80]}...")
                print(f"      Ground Truth: {question_data['ground_truth_filename']}")
                if evaluation.get('status') == 'not_in_top3':
                    top3_files = evaluation.get('top3_filenames', [])
                    print(f"      Top3结果: {', '.join(top3_files)}")
                print()


if __name__ == "__main__":
    main()