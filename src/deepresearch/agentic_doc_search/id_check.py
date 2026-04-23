# from deepresearch.agentic_doc_search.tool_visit import Visit

# def show_available_document_ids():
#     """显示所有可用的文档ID"""
#     print("初始化Visit工具...")
#     visit_tool = Visit()
    
#     print("\n" + "="*80)
#     print("所有可用的文档ID:")
#     print("="*80)
    
#     available_docs = list(visit_tool.document_cache.keys())
#     print(f"总共有 {len(available_docs)} 个可用文档:\n")
    
#     for i, doc_id in enumerate(available_docs, 1):
#         doc_info = visit_tool.document_cache[doc_id]
#         title = doc_info.get('document_title', 'Unknown')
#         print(f"{i:3d}. ID: '{doc_id}'")
#         print(f"     Title: '{title}'")
#         print()
    
#     print("="*80)

# if __name__ == "__main__":
#     show_available_document_ids()



from deepresearch.agentic_doc_search.tool_visit import Visit
import json

def diagnose_id_mismatch():
    """诊断ID格式不匹配问题"""
    
    print("=== 诊断ID格式问题 ===")
    
    # 初始化工具
    visit_tool = Visit()
    
    # 显示缓存中的ID格式
    cache_ids = list(visit_tool.document_cache.keys())
    print(f"缓存中的文档数量: {len(cache_ids)}")
    print("缓存中的ID格式示例:")
    for i, doc_id in enumerate(cache_ids[:10]):
        doc_info = visit_tool.document_cache[doc_id]
        title = doc_info.get('document_title', 'Unknown')
        print(f"  {i+1:2d}. ID: {repr(doc_id)} (类型: {type(doc_id).__name__}) - {title}")
    
    # 读取你的问题文件
    with open(r"C:\Users\kexinsun\my_project\ToKexin\rank1_question.json", 'r', encoding='utf-8') as f:
        questions_data = json.load(f)
    
    if isinstance(questions_data, dict):
        questions_data = [questions_data]
    
    print(f"\n问题文件中的ID格式:")
    for i, item in enumerate(questions_data[:5]):
        doc_id = item.get("document_id")
        filename = item.get("pdf_filename", "")
        print(f"  {i+1}. ID: {repr(doc_id)} (类型: {type(doc_id).__name__}) - {filename}")
    
    # 尝试各种匹配方式
    print(f"\n=== 匹配测试 ===")
    test_id = questions_data[0].get("document_id")  # 使用第一个问题的ID进行测试
    print(f"测试ID: {repr(test_id)}")
    
    # 测试不同的转换方式
    test_variations = [
        test_id,                    # 原始值
        str(test_id),              # 转为字符串
        int(test_id) if isinstance(test_id, str) and test_id.isdigit() else test_id,  # 转为整数
        f"'{test_id}'",            # 加单引号
        f'"{test_id}"',            # 加双引号
    ]
    
    print("测试各种ID变换:")
    for i, variation in enumerate(test_variations):
        if variation in visit_tool.document_cache:
            print(f"  ✅ 变换 {i+1}: {repr(variation)} - 找到匹配!")
            return variation
        else:
            print(f"  ❌ 变换 {i+1}: {repr(variation)} - 未找到")
    
    # 检查是否有包含这个数字的ID
    print(f"\n检查包含数字 {test_id} 的ID:")
    for doc_id in cache_ids:
        if str(test_id) in str(doc_id):
            print(f"  🔍 可能匹配: {repr(doc_id)}")
    
    return None

if __name__ == "__main__":
    diagnose_id_mismatch()