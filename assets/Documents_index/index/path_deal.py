import json
import os
from pathlib import Path
import re

def update_json_paths(index_dir, new_base_path):
    """
    批量更新JSON文件中的文档路径
    
    Args:
        index_dir: 包含JSON文件的目录路径
        new_base_path: 新的基础路径
    """
    index_dir = Path(index_dir)
    new_base = Path(new_base_path)
    
    if not index_dir.exists():
        print(f"错误：索引目录不存在 - {index_dir}")
        return
    
    updated_count = 0
    error_count = 0
    
    # 遍历所有JSON文件
    for json_file in index_dir.glob("*.json"):
        try:
            # 读取JSON文件
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 检查是否有path字段
            if 'document_metadata' in data and 'path' in data['document_metadata']:
                old_path = data['document_metadata']['path']
                
                # 使用正则表达式匹配paper及之后的路径
                # 匹配模式：任何字符 + paper + 可选的路径分隔符 + 后续路径
                pattern = r'.*[/\\][Pp]aper[/\\]?(.*)'
                match = re.search(pattern, old_path)
                
                if match:
                    # 获取paper后面的路径部分
                    remaining_path = match.group(1)
                    
                    # 构建新路径
                    if remaining_path:
                        new_path = new_base / remaining_path
                    else:
                        new_path = new_base
                    
                    # 更新路径（使用Windows路径格式）
                    data['document_metadata']['path'] = str(new_path).replace('/', '\\')
                    
                    # 保存更新后的JSON
                    with open(json_file, 'w', encoding='utf-8') as f:
                        json.dump(data, f, indent=2, ensure_ascii=False)
                    
                    print(f"✓ 已更新: {json_file.name}")
                    print(f"  旧路径: {old_path}")
                    print(f"  新路径: {data['document_metadata']['path']}")
                    print()
                    
                    updated_count += 1
                else:
                    print(f"⚠ 跳过: {json_file.name} (路径中未找到'paper')")
            else:
                print(f"⚠ 跳过: {json_file.name} (未找到path字段)")
                
        except Exception as e:
            print(f"✗ 错误处理文件 {json_file.name}: {e}")
            error_count += 1
    
    print(f"\n处理完成:")
    print(f"  成功更新: {updated_count} 个文件")
    print(f"  处理错误: {error_count} 个文件")

def main():
    """主函数"""
    # 配置路径
    # INDEX_DIR = "Documents_index/index"  # JSON文件所在目录
    INDEX_DIR = r"C:\Users\kexinsun\my_project\ToKexin\assets\Documents_index\index"
    NEW_BASE_PATH = r"C:\Users\kexinsun\my_project\ToKexin\assets\Documents_index\Paper"
    
    print("开始批量更新JSON文件路径...")
    print(f"索引目录: {INDEX_DIR}")
    print(f"新基础路径: {NEW_BASE_PATH}")
    print("-" * 50)
    
    update_json_paths(INDEX_DIR, NEW_BASE_PATH)

if __name__ == "__main__":
    main()