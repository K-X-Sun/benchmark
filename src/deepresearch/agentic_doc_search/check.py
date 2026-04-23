import re
import json

def extract_qa_clean(log_file_path, output_file_path=None):
    """
    提取问答对并清理答案中的日志格式信息
    """
    print("🔧 开始提取并清理问答对...")
    
    with open(log_file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    qa_pairs = []
    i = 0
    
    while i < len(lines):
        line = lines[i].strip()
        
        # 寻找问题开始
        if 'dealing QA:' in line:
            qa_match = re.search(r'dealing QA: (\d+)/(\d+)', line)
            if qa_match:
                question_num = int(qa_match.group(1))
                total = int(qa_match.group(2))
                
                print(f"\n📝 处理问题 {question_num}/{total}")
                
                # 寻找对应的query行
                question_text = None
                j = i + 1
                while j < len(lines) and j < i + 10:
                    if 'query:' in lines[j]:
                        query_match = re.search(r'query:(.+)', lines[j])
                        if query_match:
                            question_text = query_match.group(1).strip()
                            break
                    j += 1
                
                if not question_text:
                    i += 1
                    continue
                
                # 寻找Final answer
                answer_text = None
                k = j + 1
                while k < len(lines):
                    if 'Final answer:' in lines[k]:
                        # 提取答案内容
                        answer_lines = []
                        answer_start = lines[k].find('Final answer:') + len('Final answer:')
                        first_line = lines[k][answer_start:].strip()
                        if first_line:
                            answer_lines.append(first_line)
                        
                        # 继续收集答案直到找到finished
                        m = k + 1
                        while m < len(lines):
                            current_line = lines[m].strip()
                            
                            # 检查是否到达答案结束
                            if 'query' in current_line and 'finished!' in current_line:
                                break
                            
                            # 清理日志格式并过滤不需要的行
                            clean_line = self.clean_log_line(current_line)
                            
                            if clean_line:
                                answer_lines.append(clean_line)
                            
                            m += 1
                        
                        answer_text = '\n'.join(answer_lines).strip()
                        break
                    
                    k += 1
                
                # 保存问答对
                if question_text and answer_text:
                    qa_pair = {
                        "question_number": question_num,
                        "question": question_text,
                        "answer_query_agent_quantized": answer_text
                    }
                    qa_pairs.append(qa_pair)
                    print(f"✅ 提取问题 {question_num}")
        
        i += 1
    
    print(f"\n📊 总共提取了 {len(qa_pairs)} 个问答对")
    
    if output_file_path and qa_pairs:
        with open(output_file_path, 'w', encoding='utf-8') as f:
            json.dump(qa_pairs, f, indent=2, ensure_ascii=False)
        print(f"💾 结果已保存到: {output_file_path}")
    
    return qa_pairs

def clean_log_line(line):
    """
    清理单行日志，去除不需要的格式信息
    """
    # 去除时间戳和日志级别信息
    line = re.sub(r'^\d{2}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\|.*?INFO.*?:', '', line)
    line = line.strip()
    
    # 过滤掉不需要的行
    unwanted_patterns = [
        r'process_questions_with_agent_query:\d+ -',  # 去掉函数调用信息
        r'--+',  # 去掉分隔线
        r'dealing QA:',  # 去掉问题标记
        r'query:',  # 去掉查询标记
        r'Sources:',  # 去掉来源信息
        r'====+',  # 去掉等号分隔线
        r'^\s*$',  # 去掉空行
    ]
    
    for pattern in unwanted_patterns:
        if re.search(pattern, line):
            return None
    
    return line

# 更简洁的版本
def extract_qa_simple_clean(log_file_path, output_file_path=None):
    """
    简化版本：直接提取核心内容
    """
    with open(log_file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    qa_pairs = []
    
    # 使用更精确的正则表达式
    # 匹配从 "query:" 到 "Final answer:" 到 "finished!" 的完整块
    pattern = r'query:([^|]+?).*?Final answer:\s*(.*?)(?=query \d+ finished!)'
    matches = re.findall(pattern, content, re.DOTALL)
    
    print(f"🔍 找到 {len(matches)} 个匹配项")
    
    for i, (question, answer) in enumerate(matches):
        # 清理问题
        clean_question = question.strip()
        
        # 清理答案
        clean_answer = clean_answer_text(answer)
        
        if clean_question and clean_answer:
            qa_pair = {
                "question_number": i + 1,
                "question": clean_question,
                "answer_query_agent_quantized": clean_answer
            }
            qa_pairs.append(qa_pair)
            print(f"✅ 提取问题 {i + 1}: {clean_question[:50]}...")
    
    if output_file_path and qa_pairs:
        with open(output_file_path, 'w', encoding='utf-8') as f:
            json.dump(qa_pairs, f, indent=2, ensure_ascii=False)
        print(f"💾 结果已保存到: {output_file_path}")
    
    return qa_pairs

def clean_answer_text(raw_answer):
    """
    清理答案文本，去除所有日志格式信息
    """
    lines = raw_answer.split('\n')
    clean_lines = []
    
    for line in lines:
        # 去除时间戳和日志信息
        line = re.sub(r'^\d{2}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\|.*?INFO.*?:', '', line)
        line = line.strip()
        
        # 跳过不需要的行
        if (line and 
            not re.search(r'process_questions_with_agent_query:\d+ -', line) and
            not re.search(r'^--+$', line) and
            not line.startswith('dealing QA:') and
            not line.startswith('query:') and
            not line.startswith('Sources:') and
            not re.search(r'^=+$', line) and
            line != ''):
            clean_lines.append(line)
    
    return '\n'.join(clean_lines).strip()

# 最终版本：专门处理您的日志格式
def extract_qa_final(log_file_path, output_file_path=None):
    """
    最终版本：专门处理您的日志格式
    """
    print("🔧 使用最终版本提取问答对...")
    
    with open(log_file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    qa_pairs = []
    
    # 分割每个问题块
    # 使用 "dealing QA:" 作为分隔符
    blocks = re.split(r'dealing QA: \d+/\d+', content)[1:]  # 跳过第一个空块
    
    for i, block in enumerate(blocks):
        # 提取问题
        query_match = re.search(r'query:([^|]+?)(?=\d{2}-\d{2}-\d{2}|\n)', block)
        if not query_match:
            continue
        
        question = query_match.group(1).strip()
        
        # 提取答案 - 从 "Final answer:" 开始到 "finished!" 结束
        answer_match = re.search(r'Final answer:\s*(.*?)(?=query \d+ finished!)', block, re.DOTALL)
        if not answer_match:
            continue
        
        raw_answer = answer_match.group(1)
        
        # 清理答案
        clean_answer = clean_answer_comprehensive(raw_answer)
        
        if question and clean_answer:
            qa_pair = {
                "question_number": i + 1,
                "question": question,
                "answer_query_agent_quantized": clean_answer
            }
            qa_pairs.append(qa_pair)
            print(f"✅ 提取问题 {i + 1}: {question[:50]}...")
    
    print(f"\n📊 总共提取了 {len(qa_pairs)} 个问答对")
    
    # 显示预览
    if qa_pairs:
        print(f"\n📋 清理后的结果预览:")
        for qa in qa_pairs[:1]:  # 只显示第一个
            print(f"\n--- 问题 {qa['question_number']} ---")
            print(f"Q: {qa['question']}")
            print(f"A: {qa['answer_query_agent_quantized'][:300]}...")
            print("-" * 50)
    
    if output_file_path and qa_pairs:
        with open(output_file_path, 'w', encoding='utf-8') as f:
            json.dump(qa_pairs, f, indent=2, ensure_ascii=False)
        print(f"💾 结果已保存到: {output_file_path}")
    
    return qa_pairs

def clean_answer_comprehensive(raw_answer):
    """
    全面清理答案文本
    """
    lines = raw_answer.split('\n')
    clean_lines = []
    
    for line in lines:
        original_line = line
        
        # 去除时间戳和日志前缀
        line = re.sub(r'^\d{2}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\|.*?INFO.*?:', '', line)
        line = line.strip()
        
        # 跳过特定的不需要的行
        skip_patterns = [
            r'process_questions_with_agent_query:\d+ -',  # 函数调用信息
            r'^--+$',  # 分隔线
            r'^=+$',   # 等号分隔线
            r'dealing QA:',  # 问题标记
            r'query:',       # 查询标记
            r'Sources:',     # 来源信息
            r'^\s*$',        # 空行
        ]
        
        should_skip = False
        for pattern in skip_patterns:
            if re.search(pattern, line):
                should_skip = True
                break
        
        if not should_skip and line:
            clean_lines.append(line)
    
    return '\n'.join(clean_lines).strip()

# 使用
if __name__ == "__main__":
    log_file = r"C:\Users\kexinsun\my_project\ToKexin\logs\use_agent_document_query_260106_100305\log_info.log"
    output_file = r"C:\Users\kexinsun\my_project\ToKexin\extracted_qa_clean.json"
    
    print("🧹 开始提取并清理问答对...")
    qa_pairs = extract_qa_final(log_file, output_file)
    
    if qa_pairs:
        print(f"\n🎉 成功提取并清理了 {len(qa_pairs)} 个问答对!")
        print(f"📁 清理后的文件保存在: {output_file}")
    else:
        print("\n❌ 没有提取到问答对")