# filter_questions_specific_fixed.py

import json
import os
from typing import Dict, List, Set, Union
from datetime import datetime

class SpecificQuestionFilter:
    """
    专门处理你的特定文件格式的问题筛选工具
    """
    
    def __init__(self):
        pass
    
    def load_json_file(self, file_path: str) -> Union[Dict, List]:
        """加载JSON文件"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"错误: 无法加载文件 {file_path}: {str(e)}")
            return None
    
    def inspect_report_structure(self, report_file: str):
        """
        检查报告文件的结构
        """
        print(f"检查报告文件结构: {report_file}")
        report_data = self.load_json_file(report_file)
        
        if report_data is None:
            return None
        
        print(f"报告数据类型: {type(report_data)}")
        
        if isinstance(report_data, dict):
            print(f"字典的键: {list(report_data.keys())}")
            # 如果是字典，可能包含results字段
            if 'results' in report_data:
                results = report_data['results']
                print(f"results字段类型: {type(results)}")
                if isinstance(results, list) and len(results) > 0:
                    print(f"第一个结果的类型: {type(results[0])}")
                    if isinstance(results[0], dict):
                        print(f"第一个结果的键: {list(results[0].keys())}")
            elif 'all_results' in report_data:
                results = report_data['all_results']
                print(f"all_results字段类型: {type(results)}")
                if isinstance(results, list) and len(results) > 0:
                    print(f"第一个结果的类型: {type(results[0])}")
                    if isinstance(results[0], dict):
                        print(f"第一个结果的键: {list(results[0].keys())}")
        elif isinstance(report_data, list):
            print(f"列表长度: {len(report_data)}")
            if len(report_data) > 0:
                print(f"第一个元素类型: {type(report_data[0])}")
                if isinstance(report_data[0], dict):
                    print(f"第一个元素的键: {list(report_data[0].keys())}")
                elif isinstance(report_data[0], str):
                    print(f"第一个元素内容: {report_data[0][:200]}...")
        
        return report_data
    
    def extract_good_questions_from_report(self, report_data: Union[Dict, List]) -> Set[str]:
        """
        从你的report格式中提取好问题
        """
        good_questions = set()
        
        # 处理不同的数据结构
        results_list = []
        
        if isinstance(report_data, dict):
            # 尝试不同的可能字段名
            for key in ['results', 'all_results', 'detailed_results', 'questions']:
                if key in report_data:
                    results_list = report_data[key]
                    break
            else:
                # 如果没找到，可能整个dict就是一个结果
                results_list = [report_data]
        elif isinstance(report_data, list):
            results_list = report_data
        else:
            print(f"未知的数据格式: {type(report_data)}")
            return good_questions
        
        print(f"处理 {len(results_list)} 个结果...")
        
        for i, result in enumerate(results_list):
            try:
                if isinstance(result, str):
                    # 如果是字符串，尝试解析为JSON
                    try:
                        result = json.loads(result)
                    except:
                        print(f"无法解析第 {i+1} 个结果为JSON")
                        continue
                
                if not isinstance(result, dict):
                    print(f"第 {i+1} 个结果不是字典格式: {type(result)}")
                    continue
                
                # 检查是否是好问题
                found_in_top3 = result.get('found_in_top3', False)
                is_good_question = result.get('is_good_question', False)
                
                # 也检查其他可能的字段名
                if not found_in_top3:
                    found_in_top3 = result.get('in_top3', False)
                
                if not is_good_question:
                    is_good_question = result.get('status') == 'success'
                
                if found_in_top3 or is_good_question:
                    question = result.get('question', '')
                    if question:
                        good_questions.add(question)
                        
            except Exception as e:
                print(f"处理第 {i+1} 个结果时出错: {str(e)}")
                continue
                    
        return good_questions
    
    def filter_questions_by_your_report(self, original_questions_file: str, report_file: str, 
                                      output_file: str = None) -> Dict:
        """
        基于你的report格式筛选原始问题，只保留好问题
        """
        # 加载原始问题数据
        print(f"加载原始问题文件: {original_questions_file}")
        original_data = self.load_json_file(original_questions_file)
        if original_data is None:
            return None
        
        # 检查并加载报告数据
        print(f"检查报告文件结构...")
        report_data = self.inspect_report_structure(report_file)
        if report_data is None:
            return None
        
        # 提取好问题
        print("分析报告，提取好问题...")
        good_questions = self.extract_good_questions_from_report(report_data)
        print(f"找到 {len(good_questions)} 个好问题")
        
        if len(good_questions) == 0:
            print("警告: 没有找到任何好问题，请检查报告文件格式")
            # 显示报告中的一些示例数据
            self.show_sample_data(report_data)
            return None
        
        # 筛选原始问题
        print("筛选原始问题...")
        filtered_questions = []
        removed_questions = []
        
        for question_data in original_data:
            question_text = question_data.get('question', '')
            
            # 如果问题在好问题列表中，则保留
            if question_text in good_questions:
                filtered_questions.append(question_data)
            else:
                removed_questions.append(question_data)
        
        # 统计信息
        stats = {
            "original_count": len(original_data),
            "filtered_count": len(filtered_questions),
            "removed_count": len(removed_questions),
            "good_questions_in_report": len(good_questions),
            "filter_rate": (len(filtered_questions) / len(original_data)) * 100 if original_data else 0
        }
        
        # 保存筛选后的问题
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"filtered_good_questions_{timestamp}.json"
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(filtered_questions, f, ensure_ascii=False, indent=2)
        
        # 可选：保存被移除的问题（用于检查）
        removed_file = output_file.replace('.json', '_removed.json')
        with open(removed_file, 'w', encoding='utf-8') as f:
            json.dump(removed_questions, f, ensure_ascii=False, indent=2)
        
        # 打印统计结果
        self.print_filter_statistics(stats, output_file, removed_file)
        
        return {
            "statistics": stats,
            "filtered_questions": filtered_questions,
            "removed_questions": removed_questions,
            "output_file": output_file,
            "removed_file": removed_file
        }
    
    def show_sample_data(self, report_data: Union[Dict, List]):
        """显示报告数据的示例"""
        print("\n报告数据示例:")
        
        if isinstance(report_data, dict):
            print("字典格式，前5个键值对:")
            for i, (key, value) in enumerate(list(report_data.items())[:5]):
                print(f"  {key}: {str(value)[:100]}...")
        elif isinstance(report_data, list):
            print("列表格式，前3个元素:")
            for i, item in enumerate(report_data[:3]):
                print(f"  [{i}]: {str(item)[:200]}...")
    
    def print_filter_statistics(self, stats: Dict, output_file: str, removed_file: str):
        """打印筛选统计结果"""
        print(f"\n{'='*80}")
        print("问题筛选结果统计")
        print(f"{'='*80}")
        print(f"原始问题数: {stats['original_count']}")
        print(f"报告中好问题数: {stats['good_questions_in_report']}")
        print(f"保留问题数: {stats['filtered_count']}")
        print(f"移除问题数: {stats['removed_count']}")
        print(f"保留率: {stats['filter_rate']:.1f}%")
        print(f"\n文件保存位置:")
        print(f"  筛选后问题: {output_file}")
        print(f"  被移除问题: {removed_file}")
        print(f"{'='*80}")
    
    def analyze_report_details(self, report_file: str):
        """
        分析报告的详细信息
        """
        print(f"\n分析报告详情...")
        report_data = self.load_json_file(report_file)
        if report_data is None:
            return
        
        # 先检查结构
        report_data = self.inspect_report_structure(report_file)
        
        # 提取结果列表
        results_list = []
        if isinstance(report_data, dict):
            for key in ['results', 'all_results', 'detailed_results', 'questions']:
                if key in report_data:
                    results_list = report_data[key]
                    break
        elif isinstance(report_data, list):
            results_list = report_data
        
        if not results_list:
            print("无法找到结果列表")
            return
        
        total_questions = len(results_list)
        found_in_top3_count = 0
        is_good_question_count = 0
        position_1_count = 0
        position_2_count = 0
        position_3_count = 0
        
        for result in results_list:
            if isinstance(result, str):
                try:
                    result = json.loads(result)
                except:
                    continue
            
            if not isinstance(result, dict):
                continue
                
            if result.get('found_in_top3', False) or result.get('in_top3', False):
                found_in_top3_count += 1
                
            if result.get('is_good_question', False) or result.get('status') == 'success':
                is_good_question_count += 1
                
            position = result.get('position') or result.get('ground_truth_rank')
            if position == 1:
                position_1_count += 1
            elif position == 2:
                position_2_count += 1
            elif position == 3:
                position_3_count += 1
        
        print(f"报告分析结果:")
        print(f"  总问题数: {total_questions}")
        print(f"  found_in_top3=True: {found_in_top3_count} ({found_in_top3_count/total_questions*100:.1f}%)")
        print(f"  is_good_question=True: {is_good_question_count} ({is_good_question_count/total_questions*100:.1f}%)")
        print(f"  位置分布:")
        print(f"    Position 1: {position_1_count}")
        print(f"    Position 2: {position_2_count}")
        print(f"    Position 3: {position_3_count}")


def main():
    """主函数 - 处理你的具体文件"""
    
    # 你的具体文件路径
    original_questions_file = r"C:\Users\kexinsun\my_project\ToKexin\paper_search\single_pdf_questions_v1.json"
    report_file = r"C:\Users\kexinsun\my_project\ToKexin\paper_search\comprehensive_llm_question_evaluation.json"
    output_file = r"C:\Users\kexinsun\my_project\ToKexin\paper_search\filtered_good_questions.json"
    
    # 检查文件是否存在
    if not os.path.exists(original_questions_file):
        print(f"错误: 原始问题文件不存在: {original_questions_file}")
        return
    
    if not os.path.exists(report_file):
        print(f"错误: 测试报告文件不存在: {report_file}")
        return
    
    print("="*80)
    print("筛选你的问题文件")
    print("="*80)
    
    # 初始化筛选器
    filter_tool = SpecificQuestionFilter()
    
    # 分析报告
    filter_tool.analyze_report_details(report_file)
    
    # 执行筛选
    result = filter_tool.filter_questions_by_your_report(
        original_questions_file=original_questions_file,
        report_file=report_file,
        output_file=output_file
    )
    
    if result is None:
        print("筛选失败")
        return
    
    # 显示一些示例
    print(f"\n筛选后问题示例 (前5个):")
    for i, question_data in enumerate(result['filtered_questions'][:5]):
        print(f"{i+1}. {question_data['question'][:80]}...")
        print(f"   文件: {question_data['ground_truth_filename']}")
    
    print(f"\n完成! 筛选后的问题已保存到: {output_file}")
    
    # 额外统计信息
    stats = result['statistics']
    print(f"\n最终统计:")
    print(f"  原始问题: {stats['original_count']} 个")
    print(f"  保留问题: {stats['filtered_count']} 个")
    print(f"  移除问题: {stats['removed_count']} 个")
    print(f"  保留率: {stats['filter_rate']:.1f}%")


if __name__ == "__main__":
    main()