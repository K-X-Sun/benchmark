#仅用来匹配确实文档的答案

import json

def filter_none_answer_query_agent():
    # 输入文件路径
    input_path = r"C:\Users\kexinsun\my_project\ToKexin\data\rk3_results_by_qwen.json"
    # 输出文件路径
    output_path = r"C:\Users\kexinsun\my_project\ToKexin\data\rk3_results_by_qwen_no_answer.json"
    
    # 读取原始JSON文件
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 筛选出answer_query_agent为none的条目
    filtered_results = []
    
    # 检查数据结构
    if isinstance(data, dict) and 'detailed_results' in data:
        # 如果是包含detailed_results的结构
        for item in data['detailed_results']:
            if item.get('answer_query_agent') == 'none':
                filtered_results.append(item)
        
        # 保持原有的数据结构
        filtered_data = {
            **data,  # 保留其他字段
            'detailed_results': filtered_results
        }
    elif isinstance(data, list):
        # 如果是直接的列表结构
        for item in data:
            if item.get('answer_query_agent') == 'none':
                filtered_results.append(item)
        
        filtered_data = filtered_results
    else:
        print("未识别的数据结构")
        return
    
    # 保存筛选后的结果
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(filtered_data, f, ensure_ascii=False, indent=2)
    
    # 统计信息
    original_count = len(data.get('detailed_results', [])) if isinstance(data, dict) else len(data)
    filtered_count = len(filtered_results)
    
    print(f"原始条目数: {original_count}")
    print(f"筛选出的条目数 (answer_query_agent为none): {filtered_count}")
    print(f"筛选后的文件已保存到: {output_path}")
    
    # 显示几个示例
    if filtered_results:
        print(f"\n前3个筛选出的条目示例:")
        for i, item in enumerate(filtered_results[:3]):
            print(f"\n--- 条目 {i+1} ---")
            print(f"question_id: {item.get('question_id')}")
            print(f"question: {item.get('question', '')[:100]}...")
            print(f"answer_query_agent: {item.get('answer_query_agent')}")
    
    return filtered_data

# 执行筛选
filtered_data = filter_none_answer_query_agent()