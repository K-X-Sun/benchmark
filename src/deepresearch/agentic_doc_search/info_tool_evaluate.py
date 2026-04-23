# import re
# import json
# import json5
# from collections import defaultdict
# from pathlib import Path
# import logging
# from deepresearch.utilities.logs import get_logger

# logger = get_logger(__file__)

# class ToolPerformanceEvaluator:
#     def __init__(self, log_file_path):
#         self.log_file_path = log_file_path
#         self.evaluation_results = []
#         self.tool_stats = defaultdict(lambda: {
#             'total_searches': 0,
#             'direct_discoveries': 0,  # 直接发现groundtruth的次数
#             'contributing_searches': 0,  # 参与成功搜索的次数
#             'first_discoveries': 0,  # 首次发现groundtruth的次数
#             'rank1_hits': 0,
#             'top5_hits': 0,
#             'top10_hits': 0,
#             'avg_rank': 0,
#             'rank_sum': 0,
#             'rank_count': 0,
#             'questions_used': set(),
#             'questions_discovered': set()
#         })
        
#     def parse_log_file(self):
#         """解析日志文件"""
#         with open(self.log_file_path, 'r', encoding='utf-8') as f:
#             log_content = f.read()
        
#         question_blocks = self._split_by_question_processing(log_content)
#         logger.info(f"找到 {len(question_blocks)} 个问题处理块")
        
#         for i, block in enumerate(question_blocks, 1):
#             try:
#                 result = self._parse_question_block_enhanced(block, i)
#                 if result:
#                     self.evaluation_results.append(result)
#                     logger.debug(f"问题 {i}: groundtruth='{result['groundtruth_document']}', "
#                               f"rank={result['groundtruth_rank']}, "
#                               f"discovery_tool={result['final_result'].get('discovery_tool')}")
#             except Exception as e:
#                 logger.error(f"解析问题 {i} 时出错: {e}")
#                 continue
    
#     def _split_by_question_processing(self, log_content):
#         """按问题处理流程分割日志"""
#         pattern = r'处理问题\s+(\d+)/\d+'
#         matches = list(re.finditer(pattern, log_content))
        
#         if not matches:
#             logger.warning("未找到问题处理模式")
#             return []
        
#         blocks = []
#         for i, match in enumerate(matches):
#             start_pos = match.start()
#             if i + 1 < len(matches):
#                 end_pos = matches[i + 1].start()
#             else:
#                 end_pos = len(log_content)
            
#             block = log_content[start_pos:end_pos]
#             blocks.append(block)
        
#         return blocks
    
#     def _parse_question_block_enhanced(self, block, question_id):
#         """增强版问题块解析 - 追踪每轮的实际文档流"""
#         result = {
#             'question_id': question_id,
#             'question': '',
#             'groundtruth_document': '',
#             'groundtruth_rank': None,
#             'rounds_detail': [],  # 每轮的详细信息
#             'final_result': {}
#         }
        
#         # 提取问题文本
#         question_match = re.search(r'问题:\s*(.+?)(?=\n|$)', block)
#         if question_match:
#             result['question'] = question_match.group(1).strip()
#         else:
#             question_match = re.search(r'Question:\s*(.+?)(?=\n|$)', block)
#             if question_match:
#                 result['question'] = question_match.group(1).strip()
        
#         # 按轮次解析
#         rounds_detail = self._parse_rounds_with_documents(block)
#         result['rounds_detail'] = rounds_detail
        
#         # 提取groundtruth信息
#         groundtruth_info = self._extract_groundtruth_info(block)
#         if groundtruth_info:
#             result['groundtruth_document'] = groundtruth_info['document']
#             result['groundtruth_rank'] = groundtruth_info['rank']
        
#         # 分析哪个工具真正找到了groundtruth
#         result['final_result'] = self._analyze_groundtruth_discovery(rounds_detail, groundtruth_info)
        
#         return result
    
#     def _parse_rounds_with_documents(self, block):
#         """解析每轮的工具调用和文档输出"""
#         rounds_detail = []
        
#         # 找到所有轮次
#         round_matches = list(re.finditer(r'Round\s+(\d+):(.*?)(?=Round\s+\d+:|$)', block, re.DOTALL))
        
#         for match in round_matches:
#             round_num = int(match.group(1))
#             round_content = match.group(2)
            
#             round_info = {
#                 'round': round_num,
#                 'tool_called': None,
#                 'tool_args': {},
#                 'documents_found': [],
#                 'intermediate_results': [],
#                 'final_results': [],
#                 'is_final': False
#             }
            
#             # 提取工具调用
#             tool_call = self._extract_tool_call_from_round(round_content)
#             if tool_call:
#                 round_info['tool_called'] = tool_call['tool']
#                 round_info['tool_args'] = tool_call['args']
            
#             # 提取该轮找到的文档（工具直接返回的）
#             documents = self._extract_documents_from_round(round_content)
#             round_info['documents_found'] = documents
            
#             # 提取intermediate_results（LLM的合并结果）
#             intermediate = self._extract_intermediate_results(round_content)
#             round_info['intermediate_results'] = intermediate
            
#             # 检查是否是最终轮次
#             if self._is_final_round(round_content):
#                 round_info['is_final'] = True
#                 final_docs = self._extract_final_results(round_content)
#                 round_info['final_results'] = final_docs
            
#             rounds_detail.append(round_info)
        
#         return rounds_detail
    
#     def _extract_tool_call_from_round(self, round_content):
#         """从轮次内容中提取工具调用信息"""
#         # 查找 "next_function": "tool_name"
#         tool_match = re.search(r'"next_function":\s*"([^"]+)"', round_content)
#         if not tool_match:
#             return None
        
#         tool_name = tool_match.group(1)
        
#         # 提取参数
#         args_match = re.search(r'"arguments":\s*({[^}]*})', round_content, re.DOTALL)
#         args = {}
#         if args_match:
#             try:
#                 args_str = args_match.group(1)
#                 args = json.loads(args_str)
#             except:
#                 try:
#                     args = json5.loads(args_str)
#                 except:
#                     pass
        
#         return {'tool': tool_name, 'args': args}
    
#     def _extract_documents_from_round(self, round_content):
#         """提取该轮搜索实际找到的文档"""
#         documents = []
        
#         # 模式1: 查找工具返回的完整JSON结果
#         json_pattern = r'\[Search\] Found \d+ relevant documents:\s*({.*?"documents":\s*\[.*?\]})'
#         json_match = re.search(json_pattern, round_content, re.DOTALL)
        
#         if json_match:
#             try:
#                 result_json = json_match.group(1)
#                 result_data = json.loads(result_json)
#                 docs = result_data.get('documents', [])
#                 for doc in docs:
#                     documents.append({
#                         'title': doc.get('title', ''),
#                         'relevance': doc.get('relevance', 0),
#                         'path': doc.get('path', '')
#                     })
#             except Exception as e:
#                 logger.debug(f"解析工具返回JSON失败: {e}")
        
#         # 模式2: 查找BM25特定格式
#         if not documents:
#             bm25_pattern = r'BM25 searching for:.*?Found (\d+) relevant documents'
#             bm25_match = re.search(bm25_pattern, round_content, re.DOTALL)
#             if bm25_match:
#                 # 尝试从后续文本中提取文档信息
#                 doc_pattern = r'"title":\s*"([^"]+)".*?"relevance":\s*([\d.]+).*?"path":\s*"([^"]*)"'
#                 doc_matches = re.findall(doc_pattern, round_content, re.DOTALL)
#                 for title, relevance, path in doc_matches:
#                     documents.append({
#                         'title': title,
#                         'relevance': float(relevance),
#                         'path': path
#                     })
        
#         return documents
    
#     def _extract_intermediate_results(self, round_content):
#         """提取LLM输出的intermediate_results"""
#         # 查找 "intermediate_results": [...]
#         pattern = r'"intermediate_results":\s*\[(.*?)\]'
#         match = re.search(pattern, round_content, re.DOTALL)
        
#         if match:
#             try:
#                 results_content = match.group(1).strip()
#                 if results_content:
#                     # 尝试解析为JSON数组
#                     results_json = f'[{results_content}]'
#                     return json.loads(results_json)
#             except Exception as e:
#                 logger.debug(f"解析intermediate_results失败: {e}")
        
#         return []
    
#     def _extract_final_results(self, round_content):
#         """提取final_results"""
#         pattern = r'"final_results":\s*\[(.*?)\]'
#         match = re.search(pattern, round_content, re.DOTALL)
        
#         if match:
#             try:
#                 results_content = match.group(1).strip()
#                 if results_content:
#                     results_json = f'[{results_content}]'
#                     return json.loads(results_json)
#             except Exception as e:
#                 logger.debug(f"解析final_results失败: {e}")
        
#         return []
    
#     def _is_final_round(self, round_content):
#         """判断是否是最终轮次"""
#         final_indicators = [
#             r'"next_function":\s*null',
#             r'"final_results":\s*\[',
#             'Search completed'
#         ]
        
#         return any(re.search(indicator, round_content) for indicator in final_indicators)
    
#     def _extract_groundtruth_info(self, block):
#         """提取groundtruth信息"""
#         groundtruth_pattern = r'查找groundtruth:\s*(.+?)\s*\(路径:'
#         groundtruth_match = re.search(groundtruth_pattern, block)
        
#         if not groundtruth_match:
#             return None
        
#         document_name = groundtruth_match.group(1).strip()
        
#         rank_pattern = r'排名:\s*(\d+)'
#         rank_match = re.search(rank_pattern, block)
        
#         rank = None
#         if rank_match:
#             rank = int(rank_match.group(1))
        
#         return {
#             'document': document_name,
#             'rank': rank
#         }
    
#     def _analyze_groundtruth_discovery(self, rounds_detail, groundtruth_info):
#         """分析哪个工具真正发现了groundtruth文档"""
#         if not groundtruth_info or not rounds_detail:
#             return {
#                 'groundtruth_found': False,
#                 'discovery_round': None,
#                 'discovery_tool': None,
#                 'discovery_method': None,
#                 'all_contributing_tools': []
#             }
        
#         groundtruth_title = groundtruth_info['document']
#         rank = groundtruth_info['rank']
        
#         # 按轮次顺序查找groundtruth文档首次出现
#         for round_info in rounds_detail:
#             # 检查该轮工具直接找到的文档
#             for doc in round_info['documents_found']:
#                 if self._is_same_document(doc['title'], groundtruth_title):
#                     return {
#                         'groundtruth_found': True,
#                         'final_rank': rank,
#                         'discovery_round': round_info['round'],
#                         'discovery_tool': round_info['tool_called'],
#                         'discovery_method': 'direct_search',
#                         'all_contributing_tools': self._get_all_tools_up_to_round(rounds_detail, round_info['round']),
#                         'discovery_relevance': doc['relevance']
#                     }
            
#             # 检查该轮的intermediate_results（LLM合并后的结果）
#             for doc in round_info['intermediate_results']:
#                 if self._is_same_document(doc.get('title', ''), groundtruth_title):
#                     return {
#                         'groundtruth_found': True,
#                         'final_rank': rank,
#                         'discovery_round': round_info['round'],
#                         'discovery_tool': round_info['tool_called'],
#                         'discovery_method': 'llm_consolidation',
#                         'all_contributing_tools': self._get_all_tools_up_to_round(rounds_detail, round_info['round']),
#                         'discovery_relevance': doc.get('relevance', 0)
#                     }
            
#             # 检查final_results（如果是最终轮次）
#             if round_info['is_final']:
#                 for doc in round_info['final_results']:
#                     if self._is_same_document(doc.get('title', ''), groundtruth_title):
#                         return {
#                             'groundtruth_found': True,
#                             'final_rank': rank,
#                             'discovery_round': round_info['round'],
#                             'discovery_tool': round_info['tool_called'],
#                             'discovery_method': 'final_output',
#                             'all_contributing_tools': self._get_all_tools_up_to_round(rounds_detail, round_info['round']),
#                             'discovery_relevance': doc.get('relevance', 0)
#                         }
        
#         # 如果在过程中没找到，但最终排名很好，说明是通过某种方式找到的
#         if rank and rank <= 10:
#             all_tools = [r['tool_called'] for r in rounds_detail if r['tool_called']]
#             return {
#                 'groundtruth_found': True,
#                 'final_rank': rank,
#                 'discovery_round': len(rounds_detail),
#                 'discovery_tool': all_tools[-1] if all_tools else None,
#                 'discovery_method': 'implicit',
#                 'all_contributing_tools': all_tools,
#                 'discovery_relevance': 0
#             }
        
#         return {
#             'groundtruth_found': False,
#             'final_rank': rank,
#             'all_contributing_tools': [r['tool_called'] for r in rounds_detail if r['tool_called']]
#         }
    
#     def _is_same_document(self, title1, title2):
#         """判断两个文档标题是否指向同一文档"""
#         if not title1 or not title2:
#             return False
        
#         # 清理标题
#         title1_clean = title1.lower().strip()
#         title2_clean = title2.lower().strip()
        
#         # 完全匹配
#         if title1_clean == title2_clean:
#             return True
        
#         # 处理标题截断的情况（长度超过10才考虑包含关系）
#         if len(title1_clean) > 10 and len(title2_clean) > 10:
#             if title1_clean in title2_clean or title2_clean in title1_clean:
#                 return True
        
#         # 处理文件名匹配（去掉扩展名）
#         name1 = re.sub(r'\.(pdf|txt|doc|docx)$', '', title1_clean)
#         name2 = re.sub(r'\.(pdf|txt|doc|docx)$', '', title2_clean)
#         if name1 == name2 and len(name1) > 5:
#             return True
        
#         return False
    
#     def _get_all_tools_up_to_round(self, rounds_detail, target_round):
#         """获取目标轮次之前（包括当前轮次）使用的所有工具"""
#         tools = []
#         for round_info in rounds_detail:
#             if round_info['round'] <= target_round and round_info['tool_called']:
#                 tools.append(round_info['tool_called'])
#         return tools
    
#     def update_tool_statistics(self):
#         """更新工具统计信息"""
#         logger.info("开始更新工具统计...")
        
#         # 重置统计
#         self.tool_stats = defaultdict(lambda: {
#             'total_searches': 0,
#             'direct_discoveries': 0,
#             'contributing_searches': 0,
#             'first_discoveries': 0,
#             'rank1_hits': 0,
#             'top5_hits': 0,
#             'top10_hits': 0,
#             'avg_rank': 0,
#             'rank_sum': 0,
#             'rank_count': 0,
#             'questions_used': set(),
#             'questions_discovered': set()
#         })
        
#         for result in self.evaluation_results:
#             qid = result['question_id']
#             rank = result['groundtruth_rank']
            
#             # 统计每个工具的使用次数
#             all_tools = set()
#             for round_info in result['rounds_detail']:
#                 if round_info['tool_called']:
#                     all_tools.add(round_info['tool_called'])
            
#             for tool_name in all_tools:
#                 self.tool_stats[tool_name]['total_searches'] += 1
#                 self.tool_stats[tool_name]['questions_used'].add(qid)
            
#             # 统计成功情况
#             final_result = result['final_result']
#             if final_result.get('groundtruth_found') and rank:
#                 discovery_tool = final_result.get('discovery_tool')
#                 all_contributing = final_result.get('all_contributing_tools', [])
                
#                 # 统计直接发现者
#                 if discovery_tool:
#                     self.tool_stats[discovery_tool]['direct_discoveries'] += 1
#                     self.tool_stats[discovery_tool]['questions_discovered'].add(qid)
#                     self.tool_stats[discovery_tool]['rank_sum'] += rank
#                     self.tool_stats[discovery_tool]['rank_count'] += 1
                    
#                     # 分层统计
#                     if rank == 1:
#                         self.tool_stats[discovery_tool]['rank1_hits'] += 1
#                     if rank <= 5:
#                         self.tool_stats[discovery_tool]['top5_hits'] += 1
#                     if rank <= 10:
#                         self.tool_stats[discovery_tool]['top10_hits'] += 1
                    
#                     # 如果是第一个工具发现的
#                     if all_contributing and all_contributing[0] == discovery_tool:
#                         self.tool_stats[discovery_tool]['first_discoveries'] += 1
                
#                 # 统计所有贡献工具
#                 for tool_name in set(all_contributing):
#                     if tool_name:
#                         self.tool_stats[tool_name]['contributing_searches'] += 1
        
#         # 计算平均排名
#         for tool_name in self.tool_stats:
#             if self.tool_stats[tool_name]['rank_count'] > 0:
#                 self.tool_stats[tool_name]['avg_rank'] = (
#                     self.tool_stats[tool_name]['rank_sum'] / 
#                     self.tool_stats[tool_name]['rank_count']
#                 )
    
#     def debug_document_flow(self):
#         """调试文档流分析"""
#         logger.info("=== 文档流调试 ===")
        
#         # 分析前3个成功案例
#         successful_cases = [r for r in self.evaluation_results 
#                           if r['final_result'].get('groundtruth_found')][:3]
        
#         for result in successful_cases:
#             logger.info(f"\n问题 {result['question_id']}:")
#             logger.info(f"  问题: {result['question'][:80]}...")
#             logger.info(f"  Groundtruth: {result['groundtruth_document']}")
#             logger.info(f"  最终排名: {result['groundtruth_rank']}")
            
#             final_result = result['final_result']
#             logger.info(f"  发现轮次: {final_result.get('discovery_round')}")
#             logger.info(f"  发现工具: {final_result.get('discovery_tool')}")
#             logger.info(f"  发现方式: {final_result.get('discovery_method')}")
#             logger.info(f"  贡献工具: {final_result.get('all_contributing_tools')}")
            
#             # 显示每轮的详细情况
#             for round_info in result['rounds_detail']:
#                 logger.info(f"    Round {round_info['round']}: {round_info['tool_called']}")
#                 logger.info(f"      直接找到: {len(round_info['documents_found'])} 个文档")
#                 logger.info(f"      合并结果: {len(round_info['intermediate_results'])} 个文档")
#                 if round_info['is_final']:
#                     logger.info(f"      最终结果: {len(round_info['final_results'])} 个文档")
    
#     def generate_report(self):
#         """生成评估报告"""
#         self.update_tool_statistics()
        
#         logger.info("=" * 80)
#         logger.info("TOOL PERFORMANCE EVALUATION REPORT (Document Flow Analysis)")
#         logger.info("=" * 80)
        
#         total_questions = len(self.evaluation_results)
#         successful_questions = sum(1 for r in self.evaluation_results 
#                                  if r['final_result'].get('groundtruth_found'))
#         rank1_count = sum(1 for r in self.evaluation_results if r['groundtruth_rank'] == 1)
        
#         logger.info(f"\nOverall Performance:")
#         logger.info(f"Total questions: {total_questions}")
#         logger.info(f"Successful searches: {successful_questions} ({successful_questions/total_questions*100:.1f}%)")
#         logger.info(f"Rank 1 hits: {rank1_count} ({rank1_count/total_questions*100:.1f}%)")
        
#         # 工具统计
#         logger.info("\nTool Performance (Document Discovery Analysis):")
#         logger.info("-" * 120)
#         logger.info(f"{'Tool Name':<25} {'Used':<8} {'Direct':<8} {'Contrib':<8} {'First':<8} {'Rank1':<8} {'Success%':<10} {'Avg Rank':<10}")
#         logger.info("-" * 120)
        
#         for tool_name, stats in self.tool_stats.items():
#             questions_used = len(stats['questions_used'])
#             success_rate = (stats['direct_discoveries'] / questions_used * 100 
#                           if questions_used > 0 else 0)
#             avg_rank = f"{stats['avg_rank']:.1f}" if stats['avg_rank'] > 0 else "N/A"
            
#             logger.info(f"{tool_name:<25} {questions_used:<8} "
#                       f"{stats['direct_discoveries']:<8} {stats['contributing_searches']:<8} "
#                       f"{stats['first_discoveries']:<8} {stats['rank1_hits']:<8} "
#                       f"{success_rate:<9.1f}% {avg_rank:<10}")
    
#     def save_results(self, output_file):
#         """保存结果"""
#         # 转换set为list以便JSON序列化
#         serializable_stats = {}
#         for tool_name, stats in self.tool_stats.items():
#             serializable_stats[tool_name] = {
#                 'total_searches': stats['total_searches'],
#                 'direct_discoveries': stats['direct_discoveries'],
#                 'contributing_searches': stats['contributing_searches'],
#                 'first_discoveries': stats['first_discoveries'],
#                 'rank1_hits': stats['rank1_hits'],
#                 'top5_hits': stats['top5_hits'],
#                 'top10_hits': stats['top10_hits'],
#                 'avg_rank': stats['avg_rank'],
#                 'rank_sum': stats['rank_sum'],
#                 'rank_count': stats['rank_count'],
#                 'questions_used': list(stats['questions_used']),
#                 'questions_discovered': list(stats['questions_discovered'])
#             }
        
#         total_questions = len(self.evaluation_results)
#         output_data = {
#             'summary': {
#                 'total_questions': total_questions,
#                 'successful_searches': sum(1 for r in self.evaluation_results 
#                                          if r['final_result'].get('groundtruth_found')),
#                 'rank1_hits': sum(1 for r in self.evaluation_results if r['groundtruth_rank'] == 1),
#                 'tool_statistics': serializable_stats
#             },
#             'detailed_results': self.evaluation_results
#         }
        
#         with open(output_file, 'w', encoding='utf-8') as f:
#             json.dump(output_data, f, ensure_ascii=False, indent=2)
        
#         logger.info(f"\nResults saved to: {output_file}")

# def main():
#     log_file_path = r"C:\Users\kexinsun\my_project\ToKexin\logs\use_tool_agent_evaluate_qa_251229_145853\log_info.log"
    
#     evaluator = ToolPerformanceEvaluator(log_file_path)
    
#     try:
#         logger.info("开始解析日志文件...")
#         evaluator.parse_log_file()

#         # 调试文档流
#         logger.info("调试文档流...")
#         evaluator.debug_document_flow()
        
#         logger.info("生成评估报告...")
#         evaluator.generate_report()
        
#         logger.info("保存结果...")
#         evaluator.save_results("tool_performance_document_flow_analysis.json")
        
#     except Exception as e:
#         logger.error(f"处理过程中出现错误: {e}")
#         import traceback
#         logger.error(traceback.format_exc())

# if __name__ == "__main__":
#     main()

import re
import json
import json5
from collections import defaultdict
from pathlib import Path
import logging
from deepresearch.utilities.logs import get_logger

logger = get_logger(__file__)

class SimpleToolEvaluator:
    def __init__(self, log_file_path):
        self.log_file_path = log_file_path
        self.simple_results = []
        
    def parse_log_file(self):
        """解析日志文件"""
        with open(self.log_file_path, 'r', encoding='utf-8') as f:
            log_content = f.read()
        
        question_blocks = self._split_by_question_processing(log_content)
        logger.info(f"找到 {len(question_blocks)} 个问题处理块")
        
        for i, block in enumerate(question_blocks, 1):
            try:
                result = self._parse_question_simple(block, i)
                if result:
                    self.simple_results.append(result)
            except Exception as e:
                logger.error(f"解析问题 {i} 时出错: {e}")
                continue
    
    def _split_by_question_processing(self, log_content):
        """按问题处理流程分割日志"""
        pattern = r'处理问题\s+(\d+)/\d+'
        matches = list(re.finditer(pattern, log_content))
        
        if not matches:
            logger.warning("未找到问题处理模式")
            return []
        
        blocks = []
        for i, match in enumerate(matches):
            start_pos = match.start()
            if i + 1 < len(matches):
                end_pos = matches[i + 1].start()
            else:
                end_pos = len(log_content)
            
            block = log_content[start_pos:end_pos]
            blocks.append(block)
        
        return blocks
    
    def _parse_question_simple(self, block, question_id):
        """简化版问题解析"""
        # 提取问题文本
        question = self._extract_question(block)
        
        # 提取groundtruth信息
        groundtruth_info = self._extract_groundtruth_info(block)
        if not groundtruth_info or not groundtruth_info['rank'] or groundtruth_info['rank'] > 10:
            # 只处理成功的案例（排名前10）
            return None
        
        # 分析工具使用情况
        tool_analysis = self._analyze_tools_simple(block, groundtruth_info)
        
        return {
            'question_id': question_id,
            'question': question,
            'groundtruth_document': groundtruth_info['document'],
            'groundtruth_rank': groundtruth_info['rank'],
            'first_tool': tool_analysis['first_tool'],
            'contributing_tools': tool_analysis['contributing_tools'],
            'discovery_tool': tool_analysis['discovery_tool']
        }
    
    def _extract_question(self, block):
        """提取问题文本"""
        question_match = re.search(r'问题:\s*(.+?)(?=\n|$)', block)
        if question_match:
            return question_match.group(1).strip()
        
        question_match = re.search(r'Question:\s*(.+?)(?=\n|$)', block)
        if question_match:
            return question_match.group(1).strip()
        
        return "Unknown Question"
    
    def _extract_groundtruth_info(self, block):
        """提取groundtruth信息"""
        groundtruth_pattern = r'查找groundtruth:\s*(.+?)\s*\(路径:'
        groundtruth_match = re.search(groundtruth_pattern, block)
        
        if not groundtruth_match:
            return None
        
        document_name = groundtruth_match.group(1).strip()
        
        rank_pattern = r'排名:\s*(\d+)'
        rank_match = re.search(rank_pattern, block)
        
        rank = None
        if rank_match:
            rank = int(rank_match.group(1))
        
        return {
            'document': document_name,
            'rank': rank
        }
    
    def _analyze_tools_simple(self, block, groundtruth_info):
        """简化的工具分析 - 修正版"""
        groundtruth_title = groundtruth_info['document']
        
        # 提取所有轮次的工具调用和结果
        tools_used = []
        contributing_tools = []
        first_discovery_tool = None
        
        round_matches = re.finditer(r'Round\s+(\d+):(.*?)(?=Round\s+\d+:|$)', block, re.DOTALL)
        
        for match in round_matches:
            round_num = int(match.group(1))
            round_content = match.group(2)
            
            # 提取工具调用
            tool_match = re.search(r'"next_function":\s*"([^"]+)"', round_content)
            if tool_match:
                tool_name = tool_match.group(1)
                tools_used.append({
                    'round': round_num,
                    'tool': tool_name
                })
                
                # 检查这个工具是否找到了groundtruth文档
                if self._tool_found_groundtruth(round_content, groundtruth_title):
                    if first_discovery_tool is None:
                        first_discovery_tool = tool_name
                    if tool_name not in contributing_tools:
                        contributing_tools.append(tool_name)
        
        # 如果没有明确找到发现者，但搜索成功了，使用启发式方法
        if not contributing_tools and tools_used:
            # 策略1: 如果只有一个工具，那就是它
            if len(tools_used) == 1:
                contributing_tools = [tools_used[0]['tool']]
            else:
                # 策略2: 检查最后一轮是否有final_results
                last_round = None
                for match in re.finditer(r'Round\s+(\d+):(.*?)(?=Round\s+\d+:|$)', block, re.DOTALL):
                    last_round = match
                
                if last_round:
                    last_content = last_round.group(2)
                    if 'final_results' in last_content or '"next_function": null' in last_content:
                        # 最后一轮有最终结果，说明前面的工具都有贡献
                        contributing_tools = [tool['tool'] for tool in tools_used]

        
        # 确保first_tool存在
        first_tool = tools_used[0]['tool'] if tools_used else None
        
        # 如果还是没有contributing_tools，但有成功结果，使用所有工具
        if not contributing_tools and groundtruth_info['rank'] <= 10:
            contributing_tools = [tool['tool'] for tool in tools_used]
            # 去重但保持顺序
            unique_contributing = []
            seen = set()
            for tool in contributing_tools:
                if tool not in seen:
                    unique_contributing.append(tool)
                    seen.add(tool)
            contributing_tools = unique_contributing
        
        return {
            'first_tool': first_tool,
            'contributing_tools': contributing_tools,
        }
    
    def _tool_found_groundtruth(self, round_content, groundtruth_title):
        """检查该轮次是否找到了groundtruth文档"""
        # 方法1: 检查工具返回的文档中是否包含groundtruth
        doc_patterns = [
            r'"title":\s*"([^"]+)"',  # JSON格式的title
            r'Found \d+ relevant documents:.*?"title":\s*"([^"]+)"',  # 搜索结果中的title
        ]
        
        for pattern in doc_patterns:
            matches = re.findall(pattern, round_content, re.DOTALL | re.IGNORECASE)
            for title in matches:
                if self._is_same_document(title, groundtruth_title):
                    return True
        
        # 方法2: 检查intermediate_results中是否包含groundtruth
        intermediate_pattern = r'"intermediate_results":\s*\[(.*?)\]'
        intermediate_match = re.search(intermediate_pattern, round_content, re.DOTALL)
        if intermediate_match:
            intermediate_content = intermediate_match.group(1)
            title_matches = re.findall(r'"title":\s*"([^"]+)"', intermediate_content)
            for title in title_matches:
                if self._is_same_document(title, groundtruth_title):
                    return True
        
        # 方法3: 检查final_results中是否包含groundtruth
        final_pattern = r'"final_results":\s*\[(.*?)\]'
        final_match = re.search(final_pattern, round_content, re.DOTALL)
        if final_match:
            final_content = final_match.group(1)
            title_matches = re.findall(r'"title":\s*"([^"]+)"', final_content)
            for title in title_matches:
                if self._is_same_document(title, groundtruth_title):
                    return True
        
        return False
    
    def _is_same_document(self, title1, title2):
        """判断两个文档标题是否指向同一文档"""
        if not title1 or not title2:
            return False
        
        # 清理标题
        title1_clean = title1.lower().strip()
        title2_clean = title2.lower().strip()
        
        # 完全匹配
        if title1_clean == title2_clean:
            return True
        
        # 处理标题截断的情况（长度超过10才考虑包含关系）
        if len(title1_clean) > 10 and len(title2_clean) > 10:
            if title1_clean in title2_clean or title2_clean in title1_clean:
                return True
        
        # 处理文件名匹配（去掉扩展名）
        name1 = re.sub(r'\.(pdf|txt|doc|docx)$', '', title1_clean)
        name2 = re.sub(r'\.(pdf|txt|doc|docx)$', '', title2_clean)
        if name1 == name2 and len(name1) > 5:
            return True
        
        return False
    
    def generate_simple_report(self):
        """生成简化报告"""
        logger.info("=" * 80)
        logger.info("SIMPLIFIED TOOL EVALUATION REPORT")
        logger.info("=" * 80)
        
        total_questions = len(self.simple_results)
        logger.info(f"成功案例总数: {total_questions}")
        
        # 统计首个工具
        first_tool_stats = defaultdict(int)
        for result in self.simple_results:
            if result['first_tool']:
                first_tool_stats[result['first_tool']] += 1
        
        logger.info("\n首个工具统计:")
        for tool, count in sorted(first_tool_stats.items(), key=lambda x: x[1], reverse=True):
            logger.info(f"  {tool}: {count} 次 ({count/total_questions*100:.1f}%)")
        
        # 统计发现工具
        discovery_stats = defaultdict(int)
        for result in self.simple_results:
            if result['discovery_tool']:
                discovery_stats[result['discovery_tool']] += 1
        
        logger.info("\n发现工具统计:")
        for tool, count in sorted(discovery_stats.items(), key=lambda x: x[1], reverse=True):
            logger.info(f"  {tool}: {count} 次 ({count/total_questions*100:.1f}%)")
        
        # 统计贡献工具
        contributing_stats = defaultdict(int)
        for result in self.simple_results:
            for tool in result['contributing_tools']:
                contributing_stats[tool] += 1
        
        logger.info("\n贡献工具统计:")
        for tool, count in sorted(contributing_stats.items(), key=lambda x: x[1], reverse=True):
            logger.info(f"  {tool}: {count} 次 ({count/total_questions*100:.1f}%)")
        
        # 多工具协作统计
        multi_tool_cases = [r for r in self.simple_results if len(r['contributing_tools']) > 1]
        logger.info(f"\n多工具协作案例: {len(multi_tool_cases)} 个 ({len(multi_tool_cases)/total_questions*100:.1f}%)")
    
    def save_simple_results(self, output_file):
        """保存简化结果"""
        # 创建简化的输出格式
        simplified_data = []
        
        for result in self.simple_results:
            simplified_data.append({
                'question_id': result['question_id'],
                'question': result['question'],
                'groundtruth_document': result['groundtruth_document'],
                'groundtruth_rank': result['groundtruth_rank'],
                'first_tool': result['first_tool'],
                'contributing_tools': result['contributing_tools'],
                'discovery_tool': result.get('discovery_tool')
            })
        
        # 统计信息
        total_questions = len(self.simple_results)
        first_tool_stats = defaultdict(int)
        contributing_stats = defaultdict(int)
        discovery_stats = defaultdict(int)
        
        for result in self.simple_results:
            if result['first_tool']:
                first_tool_stats[result['first_tool']] += 1
            for tool in result['contributing_tools']:
                contributing_stats[tool] += 1
            if result.get('discovery_tool'):
                discovery_stats[result['discovery_tool']] += 1
        
        output_data = {
            'summary': {
                'total_successful_questions': total_questions,
                'first_tool_statistics': dict(first_tool_stats),
                'contributing_tool_statistics': dict(contributing_stats),
                'discovery_tool_statistics': dict(discovery_stats),
                'multi_tool_cases': len([r for r in self.simple_results if len(r['contributing_tools']) > 1])
            },
            'questions': simplified_data
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"\n简化结果已保存到: {output_file}")
        
        # 同时保存CSV格式
        csv_file = output_file.replace('.json', '.csv')
        self._save_csv(csv_file)
    
    def _save_csv(self, csv_file):
        """保存CSV格式"""
        import csv
        
        with open(csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # 写入表头
            writer.writerow(['Question_ID', 'Question', 'Groundtruth_Document', 'Rank', 
                            'First_Tool', 'Discovery_Tool', 'Contributing_Tools'])
            
            # 写入数据
            for result in self.simple_results:
                contributing_tools_str = '; '.join(result['contributing_tools'])
                writer.writerow([
                    result['question_id'],
                    result['question'][:100] + '...' if len(result['question']) > 100 else result['question'],
                    result['groundtruth_document'],
                    result['groundtruth_rank'],
                    result['first_tool'],
                    result.get('discovery_tool', ''),
                    contributing_tools_str
                ])
        
        logger.info(f"CSV格式已保存到: {csv_file}")
    
    def debug_sample_cases(self, num_cases=5):
        """调试样例案例"""
        logger.info(f"=== 调试前 {num_cases} 个案例 ===")
        
        for i, result in enumerate(self.simple_results[:num_cases]):
            logger.info(f"\n案例 {i+1} (问题ID: {result['question_id']}):")
            logger.info(f"  问题: {result['question'][:80]}...")
            logger.info(f"  Groundtruth: {result['groundtruth_document']}")
            logger.info(f"  排名: {result['groundtruth_rank']}")
            logger.info(f"  首个工具: {result['first_tool']}")
            logger.info(f"  发现工具: {result.get('discovery_tool', 'None')}")
            logger.info(f"  贡献工具: {result['contributing_tools']}")

def main():
    log_file_path = r"C:\Users\kexinsun\my_project\ToKexin\logs\use_tool_agent_evaluate_qa_251229_145853\log_info.log"
    
    evaluator = SimpleToolEvaluator(log_file_path)
    
    try:
        logger.info("开始解析日志文件...")
        evaluator.parse_log_file()
        
        # 调试样例案例
        logger.info("调试样例案例...")
        evaluator.debug_sample_cases(5)
        
        logger.info("生成简化报告...")
        evaluator.generate_simple_report()
        
        logger.info("保存简化结果...")
        evaluator.save_simple_results("simple_tool_evaluation_2.json")
        
    except Exception as e:
        logger.error(f"处理过程中出现错误: {e}")
        import traceback
        logger.error(traceback.format_exc())

if __name__ == "__main__":
    main()