import json
import os
from deepresearch.agentic_doc_search.tool_visit import Visit

def process_questions_with_visit(json_file_path: str, output_file_path: str):
    """
    处理JSON文件中的问题，使用Visit工具生成答案
    
    Args:
        json_file_path: 输入的JSON文件路径
        output_file_path: 输出的JSON文件路径
    """
    
    # 初始化Visit工具
    visit_tool = Visit()
    
    # 读取JSON文件
    with open(json_file_path, 'r', encoding='utf-8') as f:
        questions_data = json.load(f)
    
    # 如果是单个问题，转换为列表
    if isinstance(questions_data, dict):
        questions_data = [questions_data]
    
    # 处理每个问题
    for i, question_item in enumerate(questions_data):
        print(f"处理第 {i+1}/{len(questions_data)} 个问题...")
        
        question = question_item.get("question", "")
        pdf_path = question_item.get("pdf_path", "")
        
        # 从pdf_filename中去掉.pdf后缀作为document_id
        pdf_filename = question_item.get("pdf_filename", "")
        pdf_id = os.path.splitext(pdf_filename)[0]
        
        if not question or not pdf_path:
            print(f"跳过问题 {i+1}: 缺少question或pdf_path")
            question_item["answer_tool_visit"] = "Error: 缺少必要字段"
            continue
        
        try:
            # 调用Visit工具 - 使用正确的参数名
            params = {
                "query": question,
                "document_id": pdf_id  # 使用document_id而不是documents
            }
            
            result = visit_tool.call(params)
            
            # 如果结果是JSON字符串，解析它
            if isinstance(result, str):
                try:
                    result_dict = json.loads(result)
                    answer = result_dict.get("answer", result)
                except:
                    answer = result
            else:
                answer = result.get("answer", str(result)) if isinstance(result, dict) else str(result)
            
            # 添加答案到原数据
            question_item["answer_tool_visit"] = answer
            print(f"✓ 问题 {i+1} 处理完成")
            
        except Exception as e:
            print(f"✗ 问题 {i+1} 处理失败: {e}")
            question_item["answer_tool_visit"] = f"Error: {str(e)}"
    
    # 保存结果
    with open(output_file_path, 'w', encoding='utf-8') as f:
        json.dump(questions_data, f, indent=2, ensure_ascii=False)
    
    print(f"处理完成！结果保存到: {output_file_path}")

# 使用示例
if __name__ == "__main__":
    input_file = r"C:\Users\kexinsun\my_project\ToKexin\rank1_question.json"
    output_file = r"C:\Users\kexinsun\my_project\ToKexin\rank1_answer_toolvisit.json"
    
    process_questions_with_visit(input_file, output_file)
# import json
# from deepresearch.agentic_doc_search.tool_visit import Visit

# def process_questions_with_visit(json_file_path: str, output_file_path: str):
#     """
#     处理JSON文件中的问题，使用Visit工具生成答案
    
#     Args:
#         json_file_path: 输入的JSON文件路径
#         output_file_path: 输出的JSON文件路径
#     """
    
#     # 初始化Visit工具
#     visit_tool = Visit()
    
#     # 读取JSON文件
#     with open(json_file_path, 'r', encoding='utf-8') as f:
#         questions_data = json.load(f)
    
#     # 如果是单个问题，转换为列表
#     if isinstance(questions_data, dict):
#         questions_data = [questions_data]
    
#     # 处理每个问题
#     for i, question_item in enumerate(questions_data):
#         print(f"处理第 {i+1}/{len(questions_data)} 个问题...")
        
#         question = question_item.get("question", "")
#         pdf_path = question_item.get("pdf_path", "")
#         pdf_id =  question_item.get("pdf_filename","").removesuffix(".pdf")
        
#         if not question or not pdf_path:
#             print(f"跳过问题 {i+1}: 缺少question或pdf_path")
#             question_item["answer_tool_visit"] = "Error: 缺少必要字段"
#             continue
        
#         try:
#             # 调用Visit工具
#             params = {
#                 "query": question,
#                 "document_id": pdf_id#使用pdf_path作为document_id
#             }
            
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
            
#             # 添加答案到原数据
#             question_item["answer_tool_visit"] = answer
#             print(f"✓ 问题 {i+1} 处理完成")
            
#         except Exception as e:
#             print(f"✗ 问题 {i+1} 处理失败: {e}")
#             question_item["answer_tool_visit"] = f"Error: {str(e)}"
    
#     # 保存结果
#     with open(output_file_path, 'w', encoding='utf-8') as f:
#         json.dump(questions_data, f, indent=2, ensure_ascii=False)
    
#     print(f"处理完成！结果保存到: {output_file_path}")

# # 使用示例
# if __name__ == "__main__":
#     input_file =r"C:\Users\kexinsun\my_project\ToKexin\rank1_question.json"
#     output_file =r"C:\Users\kexinsun\my_project\ToKexin\rank1_answer_toolvisit.json"
    
#     process_questions_with_visit(input_file, output_file)