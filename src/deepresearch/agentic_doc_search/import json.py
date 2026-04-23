import json
import os
from typing import Dict, List, Any

def merge_answers_to_results(extracted_file: str, target_file: str, output_file: str = None):
    """
    将提取的答案合并到目标结果文件中
    
    Args:
        extracted_file: 提取的问答文件路径
        target_file: 目标结果文件路径  
        output_file: 输出文件路径（可选，默认覆盖target_file）
    """
    
    print("🔄 开始合并答案到结果文件...")
    
    # 读取提取的问答文件
    print(f"📖 读取提取文件: {extracted_file}")
    try:
        with open(extracted_file, 'r', encoding='utf-8') as f:
            extracted_data = json.load(f)
        print(f"✅ 成功读取 {len(extracted_data)} 个问答对")
    except Exception as e:
        print(f"❌ 读取提取文件失败: {e}")
        return False
    
    # 读取目标结果文件
    print(f"📖 读取目标文件: {target_file}")
    try:
        with open(target_file, 'r', encoding='utf-8') as f:
            target_data = json.load(f)
        print(f"✅ 成功读取目标文件，包含 {len(target_data)} 个条目")
    except Exception as e:
        print(f"❌ 读取目标文件失败: {e}")
        return False
    
    # 创建问题编号到答案的映射
    answer_map = {}
    for item in extracted_data:
        question_num = item.get('question_number')
        answer = item.get('answer_query_agent_quantized')
        if question_num and answer:
            answer_map[question_num] = answer
    
    print(f"📋 创建了 {len(answer_map)} 个答案映射")
    
    # 合并答案到目标数据
    merged_count = 0
    not_found_count = 0
    
    for i, item in enumerate(target_data):
        question_id = i + 1  # 假设问题ID从1开始，按数组索引对应
        
        if question_id in answer_map:
            # 添加新的答案字段
            item['answer_query_agent_quantized'] = answer_map[question_id]
            merged_count += 1
            print(f"✅ 合并问题 {question_id}")
        else:
            not_found_count += 1
            print(f"⚠️  问题 {question_id} 没有找到对应答案")
    
    print(f"\n📊 合并统计:")
    print(f"  成功合并: {merged_count} 个")
    print(f"  未找到答案: {not_found_count} 个")
    print(f"  总计: {len(target_data)} 个")
    
    # 保存结果
    if output_file is None:
        output_file = target_file
    
    # 创建备份
    backup_file = target_file.replace('.json', '_backup.json')
    try:
        with open(backup_file, 'w', encoding='utf-8') as f:
            json.dump(target_data, f, indent=2, ensure_ascii=False)
        print(f"💾 原文件备份到: {backup_file}")
    except Exception as e:
        print(f"⚠️  备份失败: {e}")
    
    # 保存合并后的结果
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(target_data, f, indent=2, ensure_ascii=False)
        print(f"💾 合并结果保存到: {output_file}")
        return True
    except Exception as e:
        print(f"❌ 保存失败: {e}")
        return False

def merge_by_question_content(extracted_file: str, target_file: str, output_file: str = None):
    """
    通过问题内容匹配进行合并（更准确的方法）
    """
    print("🔄 通过问题内容匹配进行合并...")
    
    # 读取文件
    with open(extracted_file, 'r', encoding='utf-8') as f:
        extracted_data = json.load(f)
    
    with open(target_file, 'r', encoding='utf-8') as f:
        target_data = json.load(f)
    
    print(f"📊 提取文件: {len(extracted_data)} 个问答")
    print(f"📊 目标文件: {len(target_data)} 个条目")
    
    # 创建问题内容到答案的映射
    answer_map = {}
    for item in extracted_data:
        question = item.get('question', '').strip()
        answer = item.get('answer_query_agent_quantized')
        if question and answer:
            answer_map[question] = answer
    
    # 匹配并合并
    merged_count = 0
    
    for i, item in enumerate(target_data):
        target_question = item.get('question', '').strip()
        
        if target_question in answer_map:
            item['answer_query_agent_quantized'] = answer_map[target_question]
            merged_count += 1
            print(f"✅ 匹配问题 {i+1}: {target_question[:50]}...")
        else:
            # 尝试模糊匹配
            for extracted_question, answer in answer_map.items():
                if (len(target_question) > 10 and len(extracted_question) > 10 and
                    target_question.lower() in extracted_question.lower() or
                    extracted_question.lower() in target_question.lower()):
                    item['answer_query_agent_quantized'] = answer
                    merged_count += 1
                    print(f"✅ 模糊匹配问题 {i+1}")
                    break
            else:
                print(f"⚠️  问题 {i+1} 未找到匹配: {target_question[:50]}...")
    
    print(f"\n📊 通过内容匹配合并了 {merged_count} 个答案")
    
    # 保存结果
    if output_file is None:
        output_file = target_file
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(target_data, f, indent=2, ensure_ascii=False)
    
    print(f"💾 结果保存到: {output_file}")
    return True

def preview_merge_result(merged_file: str, num_preview: int = 3):
    """
    预览合并结果
    """
    print(f"👀 预览合并结果 (前{num_preview}个)...")
    
    with open(merged_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    for i, item in enumerate(data[:num_preview]):
        print(f"\n--- 条目 {i+1} ---")
        print(f"问题: {item.get('question', 'N/A')}")
        
        if 'answer_query_agent_quantized' in item:
            answer = item['answer_query_agent_quantized']
            print(f"新答案: {answer[:200]}...")
        else:
            print("新答案: 未找到")
        
        # 显示其他已有的答案字段
        for key in item.keys():
            if key.startswith('answer') and key != 'answer_query_agent_quantized':
                print(f"{key}: {str(item[key])[:100]}...")
        
        print("-" * 50)

def check_files_structure(extracted_file: str, target_file: str):
    """
    检查文件结构，帮助确定合并策略
    """
    print("🔍 检查文件结构...")
    
    # 检查提取文件
    print(f"\n📋 提取文件结构: {extracted_file}")
    with open(extracted_file, 'r', encoding='utf-8') as f:
        extracted_data = json.load(f)
    
    if extracted_data:
        print(f"  条目数: {len(extracted_data)}")
        print(f"  第一个条目的键: {list(extracted_data[0].keys())}")
        if 'question_number' in extracted_data[0]:
            print(f"  问题编号范围: {extracted_data[0]['question_number']} - {extracted_data[-1]['question_number']}")
    
    # 检查目标文件
    print(f"\n📋 目标文件结构: {target_file}")
    with open(target_file, 'r', encoding='utf-8') as f:
        target_data = json.load(f)
    
    if target_data:
        print(f"  条目数: {len(target_data)}")
        print(f"  第一个条目的键: {list(target_data[0].keys())}")
        
        # 检查是否有问题字段
        if 'question' in target_data[0]:
            print(f"  第一个问题: {target_data[0]['question'][:100]}...")
        
        # 检查已有的答案字段
        answer_fields = [key for key in target_data[0].keys() if key.startswith('answer')]
        print(f"  已有答案字段: {answer_fields}")

# 主函数
if __name__ == "__main__":
    # 文件路径
    extracted_file = r"C:\Users\kexinsun\my_project\ToKexin\extracted_qa_clean.json"
    # target_dir = r"C:\Users\kexinsun\my_project\ToKexin\data"
    # os.makedirs(target_dir,exist_ok = True)
    # target_file = os.path.join(target_dir, "rk3_results_by_qwen_search_visit.json")
    target_file = r"C:\Users\kexinsun\my_project\ToKexin\data\rk3_results_by_qwen_toolvisit2.json"
    
    print("🚀 开始合并答案...")
    
    # 第一步：检查文件结构
    print("="*60)
    print("第一步：检查文件结构")
    print("="*60)
    check_files_structure(extracted_file, target_file)
    
    # 第二步：执行合并
    print("\n" + "="*60)
    print("第二步：执行合并")
    print("="*60)
    
    # 尝试按问题编号合并
    success = merge_answers_to_results(extracted_file, target_file)
    
    if not success:
        print("\n尝试按问题内容匹配...")
        success = merge_by_question_content(extracted_file, target_file)
    
    # 第三步：预览结果
    if success:
        print("\n" + "="*60)
        print("第三步：预览合并结果")
        print("="*60)
        preview_merge_result(target_file)
        
        print(f"\n🎉 合并完成！")
        print(f"📁 结果文件: {target_file}")
        print(f"📁 备份文件: {target_file.replace('.json', '_backup.json')}")
    else:
        print("\n❌ 合并失败")