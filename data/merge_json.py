import json

def merge_json_files():
    # File paths
    doc1_path = r"C:\Users\kexinsun\my_project\ToKexin\data\tool_search_results_qwen_3rk_true.json"
    doc2_path = r"C:\Users\kexinsun\my_project\ToKexin\data\rank1_answer_agent_query_qwen.json"
    
    # Read both JSON files
    with open(doc1_path, 'r', encoding='utf-8') as f1:
        doc1_data = json.load(f1)
    
    with open(doc2_path, 'r', encoding='utf-8') as f2:
        doc2_data = json.load(f2)
    
    # Create a mapping from doc2 based on questions
    doc2_mapping = {}
    for item in doc2_data:
        question = item.get('question', '').strip()
        doc2_mapping[question] = {
            'answer_query_agent': item.get('answer_query_agent', 'none'),
            'pdf_filename': item.get('pdf_filename', 'none'),
            'document_id': item.get('document_id', 'none')
        }
    
    # 为doc1中的每个条目添加三个字段
    for result in doc1_data.get('detailed_results', []):
        question = result.get('question', '').strip()
        
        # 无论是否在doc2中找到匹配，都添加这三个字段
        if question in doc2_mapping:
            # 如果在doc2中找到匹配的问题，使用doc2的值
            result['answer_query_agent'] = doc2_mapping[question]['answer_query_agent']
            result['pdf_file'] = doc2_mapping[question]['pdf_filename']
            result['document_id'] = doc2_mapping[question]['document_id']
        else:
            # 如果在doc2中没有找到匹配的问题，填入'none'
            result['answer_query_agent'] = 'none'
            result['pdf_file'] = 'none'
            result['document_id'] = 'none'
    
    # Save the merged result
    output_path = r"C:\Users\kexinsun\my_project\ToKexin\data\rk3_results_by_qwen.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(doc1_data, f, ensure_ascii=False, indent=2)
    
    print(f"合并文件已保存到: {output_path}")
    
    # 统计信息
    total_questions = len(doc1_data.get('detailed_results', []))
    matched_questions = sum(1 for result in doc1_data.get('detailed_results', []) 
                           if result.get('answer_query_agent') != 'none')
    
    print(f"总问题数: {total_questions}")
    print(f"匹配到的问题数: {matched_questions}")
    print(f"未匹配的问题数: {total_questions - matched_questions}")
    
    return doc1_data

# Execute the merge
merged_data = merge_json_files()

# Display a sample of the merged result
print("\n合并后数据示例:")
if 'detailed_results' in merged_data and len(merged_data['detailed_results']) > 0:
    for i, sample in enumerate(merged_data['detailed_results'][:2]):  # 显示前两个条目
        print(f"\n--- 条目 {i+1} ---")
        print(f"question_id: {sample.get('question_id')}")
        print(f"question: {sample.get('question')}")
        print(f"answer_query_agent: {'存在' if sample.get('answer_query_agent') != 'none' else 'none'}")
        print(f"pdf_filename: {sample.get('pdf_filename')}")
        print(f"document_id: {sample.get('document_id')}")