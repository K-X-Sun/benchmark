import requests
import json
import re
import os
import time
from typing import List, Dict, Tuple, Optional

def ollama_clean_abstract(abstract_text: str, model: str = "llama3.2") -> Optional[str]:
    """
    使用本地Ollama模型清理摘要
    """
    if not abstract_text or abstract_text == "Abstract not found":
        return abstract_text
    
    prompt = f"""
Extract the original abstract section from this text. Do NOT modify, clean, or change the abstract content in any way. REMOVE: Authors, affiliations, arXiv links, introduction, figures, tables, references, all other sections KEEP: The abstract section exactly as written in the original

Original abstract:
{abstract_text}

Cleaned abstract:
"""
    
    try:
        response = requests.post(
            'http://localhost:11434/api/generate',
            json={
                'model': model,
                'prompt': prompt,
                'stream': False,
                'options': {
                    'temperature': 0.1,  # 低温度保证一致性
                    'top_p': 0.9,
                    'num_predict': 800,  # 限制输出长度
                    'stop': ['\n\n', '原始摘要：', '清理后：']  # 停止词
                }
            },
            timeout=120  # 增加超时时间
        )
        
        if response.status_code == 200:
            result = response.json()
            cleaned_text = result['response'].strip()
            
            # 后处理清理
            cleaned_text = re.sub(r'^(清理后的摘要：?|摘要：?|答案：?)', '', cleaned_text).strip()
            cleaned_text = re.sub(r'\s+', ' ', cleaned_text)
            
            # 质量检查
            if len(cleaned_text) > 20 and len(cleaned_text) < len(abstract_text) * 2:
                return cleaned_text
            else:
                return None
        else:
            print(f"Ollama请求失败，状态码: {response.status_code}")
            return None
            
    except requests.exceptions.ConnectionError:
        print("无法连接到Ollama服务")
        return None
    except requests.exceptions.Timeout:
        print("Ollama请求超时")
        return None
    except Exception as e:
        print(f"Ollama处理失败: {e}")
        return None

def check_ollama_service() -> Tuple[bool, List[str]]:
    """
    检查Ollama服务状态和可用模型
    """
    try:
        # 检查服务状态
        response = requests.get('http://localhost:11434/api/tags', timeout=10)
        if response.status_code == 200:
            models_data = response.json().get('models', [])
            model_names = [m['name'] for m in models_data]
            return True, model_names
        else:
            return False, []
    except requests.exceptions.ConnectionError:
        return False, []
    except Exception:
        return False, []

def select_ollama_model(available_models: List[str]) -> str:
    """
    选择Ollama模型
    """
    if not available_models:
        print("没有可用的模型")
        return None
    
    print(f"\n检测到 {len(available_models)} 个可用模型:")
    for i, model in enumerate(available_models, 1):
        print(f"   {i}. {model}")
    
    # 推荐模型
    recommended_models = ['llama3.2', 'llama3.1', 'mistral', 'qwen2.5']
    recommended = None
    for rec_model in recommended_models:
        for model in available_models:
            if rec_model in model.lower():
                recommended = model
                break
        if recommended:
            break
    
    if recommended:
        print(f"\n推荐使用: {recommended}")
        use_recommended = input("使用推荐模型? (Y/n): ").strip().lower()
        if use_recommended not in ['n', 'no']:
            return recommended
    
    # 手动选择
    while True:
        try:
            choice = input(f"\n请选择模型 (1-{len(available_models)}): ").strip()
            model_idx = int(choice) - 1
            if 0 <= model_idx < len(available_models):
                return available_models[model_idx]
            else:
                print(f"请输入 1-{len(available_models)} 之间的数字")
        except ValueError:
            print("请输入有效数字")
        except KeyboardInterrupt:
            return None

def test_ollama_model(model: str) -> bool:
    """
    测试Ollama模型是否正常工作
    """
    print(f"🧪 测试模型 {model}...")
    
    test_text = "This is a test abstract with Figure 1: showing results. The code is available at github.com/test."
    
    try:
        result = ollama_clean_abstract(test_text, model)
        if result and result != test_text:
            print("模型测试成功")
            return True
        else:
            print("模型测试失败：输出异常")
            return False
    except Exception as e:
        print(f"模型测试失败: {e}")
        return False

def batch_clean_with_ollama(papers_data: List[Dict], model: str) -> Tuple[List[Dict], List[Dict]]:
    """
    使用Ollama批量清理摘要
    """
    cleaned_papers = []
    issues_found = []
    
    total_papers = len(papers_data)
    print(f"\n 开始使用 {model} 处理 {total_papers} 篇论文...")
    
    start_time = time.time()
    success_count = 0
    
    for i, paper in enumerate(papers_data):
        # 显示进度
        progress = (i + 1) / total_papers * 100
        elapsed = time.time() - start_time
        if i > 0:
            eta = elapsed / i * (total_papers - i)
            eta_str = f"ETA: {eta/60:.1f}分钟"
        else:
            eta_str = "计算中..."
        
        print(f"\r🔄 进度: {progress:.1f}% ({i+1}/{total_papers}) | {eta_str} | {paper['filename'][:30]}...", 
              end="", flush=True)
        
        original_abstract = paper['abstract']
        
        try:
            # 使用Ollama清理
            cleaned_abstract = ollama_clean_abstract(original_abstract, model)
            
            if cleaned_abstract is None:
                # Ollama处理失败
                issues_found.append({
                    'filename': paper['filename'],
                    'issue': 'ollama_processing_failed',
                    'original_length': len(original_abstract),
                    'cleaned_length': 0
                })
                cleaned_abstract = original_abstract + " [OLLAMA_FAILED]"
            else:
                success_count += 1
            
            # 创建新的论文记录
            paper_copy = paper.copy()
            paper_copy['abstract'] = cleaned_abstract
            paper_copy['original_abstract'] = original_abstract
            paper_copy['cleaning_method'] = 'ollama'
            paper_copy['model_used'] = model
            paper_copy['cleaning_timestamp'] = time.strftime('%Y-%m-%d %H:%M:%S')
            
            # 检查其他问题
            if cleaned_abstract == "Abstract not found":
                issues_found.append({
                    'filename': paper['filename'],
                    'issue': 'missing_abstract',
                    'original_length': len(original_abstract),
                    'cleaned_length': len(cleaned_abstract)
                })
            elif "[OLLAMA_FAILED]" not in cleaned_abstract:
                # 检查清理质量
                if len(cleaned_abstract) < 20:
                    issues_found.append({
                        'filename': paper['filename'],
                        'issue': 'too_short_after_cleaning',
                        'original_length': len(original_abstract),
                        'cleaned_length': len(cleaned_abstract)
                    })
                elif len(cleaned_abstract) > len(original_abstract) * 1.5:
                    issues_found.append({
                        'filename': paper['filename'],
                        'issue': 'unexpectedly_longer',
                        'original_length': len(original_abstract),
                        'cleaned_length': len(cleaned_abstract)
                    })
            
            cleaned_papers.append(paper_copy)
            
        except Exception as e:
            print(f"\n处理 {paper['filename']} 时出错: {e}")
            issues_found.append({
                'filename': paper['filename'],
                'issue': 'processing_error',
                'error': str(e),
                'original_length': len(original_abstract),
                'cleaned_length': 0
            })
            
            # 保留原始版本
            paper_copy = paper.copy()
            paper_copy['cleaning_method'] = 'failed'
            paper_copy['abstract'] = original_abstract + " [PROCESSING_ERROR]"
            cleaned_papers.append(paper_copy)
    
    elapsed_time = time.time() - start_time
    print(f"\n 处理完成!")
    print(f" 总耗时: {elapsed_time/60:.1f}分钟")
    print(f"成功率: {success_count}/{total_papers} ({success_count/total_papers*100:.1f}%)")
    
    return cleaned_papers, issues_found

def save_results(cleaned_papers: List[Dict], issues: List[Dict], 
                model_name: str, output_dir: str = "output") -> Tuple[str, str]:
    """
    保存清理结果
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成文件名
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    safe_model_name = re.sub(r'[^\w\-_\.]', '_', model_name)
    
    output_file = os.path.join(output_dir, f'cleaned_papers_{safe_model_name}_{timestamp}.json')
    issues_file = os.path.join(output_dir, f'issues_{safe_model_name}_{timestamp}.json')
    
    # 保存清理后的论文
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(cleaned_papers, f, ensure_ascii=False, indent=2)
    
    # 保存问题报告
    with open(issues_file, 'w', encoding='utf-8') as f:
        json.dump(issues, f, ensure_ascii=False, indent=2)
    
    return output_file, issues_file

def print_statistics(papers_data: List[Dict], issues: List[Dict], 
                    model_name: str, output_file: str, issues_file: str):
    """
    打印详细统计信息
    """
    print("\n" + "="*70)
    print("📊 Ollama摘要清理统计报告")
    print("="*70)
    
    total_papers = len(papers_data)
    problem_papers = len(issues)
    success_papers = total_papers - problem_papers
    
    print(f"使用模型: {model_name}")
    print(f"总论文数量: {total_papers}")
    print(f"成功清理: {success_papers} 篇 ({success_papers/total_papers*100:.1f}%)")
    print(f"发现问题: {problem_papers} 篇 ({problem_papers/total_papers*100:.1f}%)")
    
    if issues:
        print(f"\n🔍 问题类型分布:")
        issue_types = {}
        for issue in issues:
            issue_type = issue['issue']
            issue_types[issue_type] = issue_types.get(issue_type, 0) + 1
        
        for issue_type, count in issue_types.items():
            percentage = count / problem_papers * 100
            print(f"   • {issue_type}: {count} 篇 ({percentage:.1f}%)")
        
        print(f"\n📋 需要检查的论文 (前10个):")
        for i, issue in enumerate(issues[:10]):
            print(f"   {i+1:2d}. {issue['filename'][:50]}... - {issue['issue']}")
        
        if len(issues) > 10:
            print(f"   ... 还有 {len(issues) - 10} 个问题")
    
    print(f"\n输出文件:")
    print(f"  清理结果: {output_file}")
    print(f"  问题报告: {issues_file}")

def show_cleaning_examples(cleaned_papers: List[Dict], num_examples: int = 3):
    """
    显示清理示例
    """
    print(f"\n" + "="*70)
    print(f"🔍 Ollama清理效果示例")
    print("="*70)
    
    example_count = 0
    for paper in cleaned_papers:
        if example_count >= num_examples:
            break
            
        original = paper.get('original_abstract', '')
        cleaned = paper.get('abstract', '')
        
        # 跳过失败的清理
        if ("[OLLAMA_FAILED]" in cleaned or 
            "[PROCESSING_ERROR]" in cleaned or 
            cleaned == "Abstract not found" or
            original == cleaned):
            continue
        
        example_count += 1
        print(f"\n示例 {example_count}: {paper['filename']}")
        print("-" * 60)
        
        print(f"统计信息:")
        print(f"   原始长度: {len(original)} 字符")
        print(f"   清理后长度: {len(cleaned)} 字符")
        print(f"   压缩比: {(1 - len(cleaned)/len(original))*100:.1f}%")
        print(f"   使用模型: {paper.get('model_used', 'unknown')}")
        
        print(f"\n原始摘要:")
        print(f"   {original[:300]}{'...' if len(original) > 300 else ''}")
        
        print(f"\n✨ 清理后摘要:")
        print(f"   {cleaned[:300]}{'...' if len(cleaned) > 300 else ''}")

def main():
    """
    主函数 - 专门使用Ollama的摘要清理
    """
    print("🤖 Ollama学术论文摘要清理工具")
    print("="*70)
    
    # 1. 检查Ollama服务
    print("🔍 检查Ollama服务状态...")
    ollama_available, available_models = check_ollama_service()
    
    if not ollama_available:
        print("❌ Ollama服务不可用!")
        print("\n💡 请按以下步骤设置Ollama:")
        print("   1. 安装Ollama: https://ollama.ai/")
        print("   2. 下载模型: ollama pull llama3.2")
        print("   3. 启动服务: ollama serve")
        print("   4. 重新运行此程序")
        return
    
    print(f"✅ Ollama服务正常运行")
    
    # 2. 选择模型
    selected_model = select_ollama_model(available_models)
    if not selected_model:
        print("❌ 未选择模型，程序退出")
        return
    
    # 3. 测试模型
    if not test_ollama_model(selected_model):
        print("❌ 模型测试失败，程序退出")
        return
    
    # 4. 检查输入文件
    input_files = [r'C:\Users\kexinsun\my_project\ToKexin\assets\Documents\papers_abstracts.json']
    input_file = None
    
    for file in input_files:
        if os.path.exists(file):
            input_file = file
            break
    
    if not input_file:
        print("\n❌ 找不到输入文件!")
        print("请确保以下文件之一存在:")
        for file in input_files:
            print(f"   • {file}")
        
        custom_file = input("\n或输入自定义文件路径: ").strip()
        if custom_file and os.path.exists(custom_file):
            input_file = custom_file
        else:
            print("❌ 文件不存在，程序退出")
            return
    
    # 5. 读取数据
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            papers_data = json.load(f)
        
        print(f"\n✅ 成功读取文件: {input_file}")
        print(f"📚 论文数量: {len(papers_data)}")
        
        # 验证数据格式
        if not papers_data or not isinstance(papers_data, list):
            print("❌ 数据格式错误：应该是包含论文信息的列表")
            return
        
        required_fields = ['abstract', 'filename']
        sample_paper = papers_data[0]
        missing_fields = [field for field in required_fields if field not in sample_paper]
        
        if missing_fields:
            print(f"❌ 缺少必要字段: {missing_fields}")
            return
        
    except Exception as e:
        print(f"❌ 读取文件时出错: {e}")
        return
    
    # 6. 确认开始处理
    print(f"\n📋 处理配置:")
    print(f"   📄 输入文件: {input_file}")
    print(f"   📚 论文数量: {len(papers_data)}")
    print(f"   🤖 使用模型: {selected_model}")
    
    # 估算处理时间
    estimated_time = len(papers_data) * 3  # 假设每篇3秒
    print(f"   ⏱️  预计耗时: {estimated_time/60:.1f}分钟")
    
    confirm = input("\n确认开始处理? (y/N): ").strip().lower()
    if confirm not in ['y', 'yes']:
        print("❌ 用户取消操作")
        return
    
    # 7. 批量清理
    try:
        cleaned_papers, issues = batch_clean_with_ollama(papers_data, selected_model)
    except KeyboardInterrupt:
        print("\n❌ 用户中断操作")
        return
    except Exception as e:
        print(f"\n❌ 处理过程中出现错误: {e}")
        return
    
    # 8. 保存结果
    try:
        output_file, issues_file = save_results(cleaned_papers, issues, selected_model)
    except Exception as e:
        print(f"\n❌ 保存结果时出错: {e}")
        return
    
    # 9. 显示统计信息
    print_statistics(papers_data, issues, selected_model, output_file, issues_file)
    
    # 10. 显示清理示例
    show_examples = input("\n是否显示清理示例? (Y/n): ").strip().lower()
    if show_examples not in ['n', 'no']:
        show_cleaning_examples(cleaned_papers)
    
    # 11. 完成提示
    print(f"\n🎉 Ollama摘要清理完成!")
    print(f"🤖 使用模型: {selected_model}")
    print(f"📊 处理论文: {len(papers_data)} 篇")
    if issues:
        print(f"⚠️  发现问题: {len(issues)} 个")
    print(f"💡 建议检查问题报告以确保清理质量")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ 程序被用户中断")
    except Exception as e:
        print(f"\n❌ 程序运行出错: {e}")
        import traceback
        traceback.print_exc()