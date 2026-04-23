import json
import os
from deepresearch.agentic_doc_search.tool_visit import Visit
from deepresearch.utilities.logs import get_logger
logger = get_logger(__file__)

def process_questions_with_visit(json_file_path: str, output_file_path: str):
    """
    处理JSON文件中的问题，使用Visit工具生成答案
    
    Args:
        json_file_path: 输入的JSON文件路径
        output_file_path: 输出的JSON文件路径
    """
    

    visit_tool = Visit()
    

    with open(json_file_path, 'r', encoding='utf-8') as f:
        questions_data = json.load(f)

    if isinstance(questions_data, dict):
        questions_data = [questions_data]
    

    for i, question_item in enumerate(questions_data):
        logger.info(f"\n{'='*80}")
        logger.info(f"处理第 {i+1}/{len(questions_data)} 个问题")
        logger.info(f"{'='*80}")
        
        question = question_item.get("question", "")
        pdf_path = question_item.get("pdf_path", "")
        pdf_filename = question_item.get("pdf_file", "")
        # pdf_id = question_item.get("document_id","")

        original_doc_id = question_item.get("document_id")
        
        # 🔧 关键修复：将数字ID转换为字符串
        if isinstance(original_doc_id, (int, float)):
            pdf_id = str(original_doc_id)
        else:
            pdf_id = str(original_doc_id) if original_doc_id is not None else ""
        
   
        logger.info(f"问题: {question}")
        logger.info(f"PDF文件: {pdf_filename}")
        logger.info(f"文档ID: {pdf_id}")
        logger.info(f"-" * 80)
        
        if not question or not pdf_path:
            logger.info(f"跳过问题 {i+1}: 缺少question或pdf_path")
            logger.info["answer_tool_visit"] = "Error: 缺少必要字段"
            continue
        
        try:
            # Invoke Visit tool for each question
            params = {
                "query": question,
                "document_id": pdf_id
            }

            for idx in range(1, 6):
                logger.info("Running Visit call")
                result = visit_tool.call(params)

                if isinstance(result, str):
                    try:
                        result_dict = json.loads(result)
                        answer = result_dict.get("answer", result)
                        if isinstance(result_dict, dict) and "sources" in result_dict:
                            logger.info(f"Sources used: {result_dict.get('num_sources_used', 0)}")
                            logger.info(f"Tokens retrieved: {result_dict.get('total_tokens_retrieved', 0)}")
                    except Exception:
                        answer = result
                elif isinstance(result, dict):
                    answer = result.get("answer", str(result))
                else:
                    answer = str(result)

                logger.info(f"\\nVisit answer (run {idx}):")
                logger.info("-" * 40)
                logger.info(answer)
                logger.info("-" * 40)

                question_item[f"answeer_tool_visit_{idx}"] = answer

            logger.info(f"Question {i+1} completed")

        except Exception as e:
            error_msg = f"Error: {str(e)}"
            logger.info(f"Question {i+1} failed: {e}")
            logger.info(f"Error detail: {error_msg}")
            question_item["answer_tool_visit"] = error_msg

    # 保存结果
    with open(output_file_path, 'w', encoding='utf-8') as f:
        json.dump(questions_data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"\n{'='*80}")
    logger.info(f"处理完成，结果保存到: {output_file_path}")
    logger.info(f"共处理 {len(questions_data)} 个问题")
    logger.info(f"{'='*80}")

# 使用示例
if __name__ == "__main__":
    input_file = r"C:\Users\kexinsun\my_project\ToKexin\data\rank3_answer_toolvisit_10_select.json"
    output_file = r"C:\Users\kexinsun\my_project\ToKexin\data\rk3_results_cycle.json"
    
    process_questions_with_visit(input_file, output_file)

# import json
# import os
# from deepresearch.agentic_doc_search.tool_visit import Visit

# def debug_document_quality(visit_tool, doc_id):
#     """
#     调试文档质量和内容分布
#     """
#     print(f"\n=== 调试文档: {doc_id} ===")
    
#     # 1. 检查文档是否存在
#     if doc_id not in visit_tool.document_cache:
#         print(f"✗ 文档ID '{doc_id}' 不存在于缓存中")
#         available_ids = list(visit_tool.document_cache.keys())[:5]
#         print(f"可用的文档ID示例: {available_ids}")
#         return False
    
#     # 2. 检查原始文档内容
#     doc_info = visit_tool.document_cache[doc_id]
#     full_content = doc_info.get('content', '')
    
#     print(f"文档总长度: {len(full_content)} 字符")
    
#     if len(full_content) < 1000:
#         print(f"⚠️  文档内容太短，可能解析有问题")
#         print(f"完整内容: {full_content}")
#         return False
    
#     # 3. 检查关键词分布
#     keywords = ['abstract', 'introduction', 'methodology', 'conclusion', 'results']
#     print("关键词分布:")
#     for keyword in keywords:
#         count = full_content.lower().count(keyword)
#         print(f"  '{keyword}': {count} 次")
    
#     # 4. 检查chunks分布
#     try:
#         chunks = visit_tool._collect_document_chunks(doc_id)
#         print(f"文档chunks数量: {len(chunks)}")
        
#         if len(chunks) == 0:
#             print("✗ 没有找到任何chunks")
#             return False
        
#         # 检查前几个chunks的内容
#         print("前5个chunks内容预览:")
#         for i, chunk in enumerate(chunks[:5]):
#             char_start = chunk.get('char_start', 0)
#             char_end = chunk.get('char_end', 0)
            
#             if char_start >= len(full_content) or char_end > len(full_content):
#                 print(f"  Chunk {i}: ✗ 位置超出文档范围 ({char_start}-{char_end})")
#                 continue
                
#             chunk_content = full_content[char_start:char_end]
#             print(f"  Chunk {i}: 位置 {char_start}-{char_end} ({char_end-char_start} 字符)")
#             print(f"    内容: {chunk_content[:150]}...")
            
#             # 检查是否只是标题页重复
#             if "title" in chunk_content.lower() and "author" in chunk_content.lower() and len(chunk_content) < 500:
#                 print(f"    ⚠️  可能是标题页重复内容")
        
#         return True
        
#     except Exception as e:
#         print(f"✗ 检查chunks时出错: {e}")
#         return False

# def process_questions_with_visit(json_file_path: str, output_file_path: str, debug_mode: bool = True):
#     """
#     处理JSON文件中的问题，使用Visit工具生成答案
    
#     Args:
#         json_file_path: 输入的JSON文件路径
#         output_file_path: 输出的JSON文件路径
#         debug_mode: 是否启用调试模式
#     """
    
#     # 初始化Visit工具
#     print("初始化Visit工具...")
#     visit_tool = Visit()
    
#     # 显示可用文档概览
#     available_docs = list(visit_tool.document_cache.keys())
#     print(f"可用文档数量: {len(available_docs)}")
#     if debug_mode and len(available_docs) > 0:
#         print("前5个可用文档ID:")
#         for i, doc_id in enumerate(available_docs[:5]):
#             print(f"  {i+1}. {doc_id}")
    
#     # 读取JSON文件
#     with open(json_file_path, 'r', encoding='utf-8') as f:
#         questions_data = json.load(f)
    
#     # 如果是单个问题，转换为列表
#     if isinstance(questions_data, dict):
#         questions_data = [questions_data]
    
#     # 统计变量
#     successful_count = 0
#     failed_count = 0
#     debug_checked_docs = set()  # 避免重复调试同一个文档
    
#     # 处理每个问题
#     for i, question_item in enumerate(questions_data):
#         print(f"\n{'='*60}")
#         print(f"处理第 {i+1}/{len(questions_data)} 个问题")
        
#         question = question_item.get("question", "")
#         pdf_path = question_item.get("pdf_path", "")
#         pdf_filename = question_item.get("pdf_filename", "")
        
#         print(f"问题: {question[:100]}{'...' if len(question) > 100 else ''}")
#         print(f"PDF文件名: {pdf_filename}")
        
#         # 从pdf_filename中去掉.pdf后缀作为document_id
#         pdf_id = os.path.splitext(pdf_filename)[0]
#         print(f"使用文档ID: {pdf_id}")
        
#         if not question or not pdf_path:
#             print(f"✗ 跳过问题 {i+1}: 缺少question或pdf_path")
#             question_item["answer_tool_visit"] = "Error: 缺少必要字段"
#             failed_count += 1
#             continue
        
#         # 调试模式：检查文档质量（每个文档只检查一次）
#         if debug_mode and pdf_id not in debug_checked_docs:
#             debug_checked_docs.add(pdf_id)
#             doc_ok = debug_document_quality(visit_tool, pdf_id)
#             if not doc_ok:
#                 print(f"✗ 文档 '{pdf_id}' 存在问题，跳过相关问题")
#                 question_item["answer_tool_visit"] = f"Error: 文档 '{pdf_id}' 质量问题"
#                 failed_count += 1
#                 continue
        
#         try:
#             # 调用Visit工具
#             params = {
#                 "query": question,
#                 "document_id": pdf_id
#             }
            
#             print("正在调用Visit工具...")
#             result = visit_tool.call(params)
            
#             # 如果结果是JSON字符串，解析它
#             if isinstance(result, str):
#                 try:
#                     result_dict = json.loads(result)
#                     answer = result_dict.get("answer", result)
#                 except:
#                     answer = result
#             else:
#                 answer = result.get("answer", str(result)) if isinstance(result, dict) else str(result)
            
#             # 检查答案质量
#             if debug_mode:
#                 if "What's Missing:" in answer or "cannot provide" in answer.lower():
#                     print("⚠️  答案表明缺少关键信息")
#                 elif len(answer) < 100:
#                     print("⚠️  答案较短，可能信息不足")
#                 else:
#                     print("✓ 答案看起来正常")
            
#             # 添加答案到原数据
#             question_item["answer_tool_visit"] = answer
#             successful_count += 1
#             print(f"✓ 问题 {i+1} 处理完成")
            
#         except Exception as e:
#             print(f"✗ 问题 {i+1} 处理失败: {e}")
#             question_item["answer_tool_visit"] = f"Error: {str(e)}"
#             failed_count += 1
    
#     # 保存结果
#     with open(output_file_path, 'w', encoding='utf-8') as f:
#         json.dump(questions_data, f, indent=2, ensure_ascii=False)
    
#     # 输出统计信息
#     print(f"\n{'='*60}")
#     print(f"处理完成！结果保存到: {output_file_path}")
#     print(f"统计信息:")
#     print(f"  总问题数: {len(questions_data)}")
#     print(f"  成功处理: {successful_count}")
#     print(f"  处理失败: {failed_count}")
#     print(f"  成功率: {successful_count/len(questions_data)*100:.1f}%")
#     print(f"{'='*60}")

# # 使用示例
# if __name__ == "__main__":
#     input_file = r"C:\Users\kexinsun\my_project\ToKexin\rank1_question.json"
#     output_file = r"C:\Users\kexinsun\my_project\ToKexin\rank1_answer_toolvisit.json"
    
#     # 启用调试模式
#     process_questions_with_visit(input_file, output_file, debug_mode=True)
    
#     # 如果不想看调试信息，可以设置为False
#     # process_questions_with_visit(input_file, output_file, debug_mode=False)
