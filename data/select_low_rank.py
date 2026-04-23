import json
import os

def analyze_json_scores_and_save_low_samples(filename):
    """分析JSON文件中的评分统计并保存低分样本"""
    
    try:
        # 读取JSON文件
        with open(filename, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 如果是单个对象，转换为列表
        if isinstance(data, dict):
            data = [data]
        
        # 初始化计数器
        llm_score_1 = 0
        llm_score_ge_09 = 0
        llm_score_ge_05 = 0
        llm_score_lt_05 = 0
        
        token_score_1 = 0
        token_score_ge_09 = 0
        token_score_ge_05 = 0
        token_score_lt_05 = 0
        llm_score_ge_08 = 0
        
        # 存储低分样本
        low_llm_samples = []
        low_token_samples = []
        
        for item in data:
            llm_score = item.get('llm_semantic_score_quantized', 0)
            token_score = item.get('token_f1_score_quantized', 0)
            
            # LLM语义评分统计
            if llm_score == 1.0:
                llm_score_1 += 1
            if llm_score >= 0.9:
                llm_score_ge_09 += 1
            if llm_score >= 0.8:
                llm_score_ge_08 += 1
            if llm_score >= 0.5:
                llm_score_ge_05 += 1
            else:
                llm_score_lt_05 += 1
                # 保存完整的低分样本数据
                low_llm_samples.append(item)
            
            # Token F1评分统计
            if token_score == 1.0:
                token_score_1 += 1
            if token_score >= 0.9:
                token_score_ge_09 += 1
            if token_score >= 0.8:
                token_score_ge_08 += 1
            if token_score >= 0.5:
                token_score_ge_05 += 1
            else:
                token_score_lt_05 += 1
                low_token_samples.append(item)
        
        # 生成保存低分样本的文件名
        base_name = os.path.splitext(filename)[0]  # 去掉扩展名
        extension = os.path.splitext(filename)[1]  # 获取扩展名
        
        low_llm_filename = f"{base_name}_new_low_rank{extension}"
        
        # 保存LLM语义评分低分样本
        if low_llm_samples:
            with open(low_llm_filename, 'w', encoding='utf-8') as f:
                json.dump(low_llm_samples, f, ensure_ascii=False, indent=2)
            print(f"✅ LLM语义评分低分样本已保存到: {low_llm_filename}")
        else:
            print("✅ 没有LLM语义评分 < 0.5 的样本")
        
        # 打印统计结果
        total = len(data)
        print("=" * 50)
        print(f"文件: {filename}")
        print(f"总样本数: {total}")
        print("=" * 50)
        
        print("\n=== LLM语义评分统计 ===")
        print(f"评分 = 1.0: {llm_score_1} 个 ({llm_score_1/total*100:.1f}%)")
        print(f"评分 >= 0.9: {llm_score_ge_09} 个 ({llm_score_ge_09/total*100:.1f}%)")
        print(f"评分 >= 0.8: {llm_score_ge_08} 个 ({llm_score_ge_08/total*100:.1f}%)")
        print(f"评分 >= 0.5: {llm_score_ge_05} 个 ({llm_score_ge_05/total*100:.1f}%)")
        print(f"评分 < 0.5: {llm_score_lt_05} 个 ({llm_score_lt_05/total*100:.1f}%)")
        
        print("\n=== Token F1评分统计 ===")
        print(f"评分 = 1.0: {token_score_1} 个 ({token_score_1/total*100:.1f}%)")
        print(f"评分 >= 0.9: {token_score_ge_09} 个 ({token_score_ge_09/total*100:.1f}%)")
        print(f"评分 >= 0.5: {token_score_ge_05} 个 ({token_score_ge_05/total*100:.1f}%)")
        print(f"评分 < 0.5: {token_score_lt_05} 个 ({token_score_lt_05/total*100:.1f}%)")
        
        # 显示LLM语义评分低分样本概览
        if low_llm_samples:
            print("\n" + "=" * 60)
            print(f"=== LLM语义评分 < 0.5 的样本概览 ({len(low_llm_samples)} 个) ===")
            print("=" * 60)
            for i, sample in enumerate(low_llm_samples[:5], 1):  # 只显示前5个
                score = sample.get('llm_semantic_score', 0)
                doc_id = sample.get('document_id', 'N/A')
                question = sample.get('question', '')
                print(f"\n【样本 {i}】(文档ID: {doc_id}, 评分: {score:.3f})")
                print(f"问题: {question[:150]}{'...' if len(question) > 150 else ''}")
            
            if len(low_llm_samples) > 5:
                print(f"\n... 还有 {len(low_llm_samples) - 5} 个样本，详见文件: {low_llm_filename}")
        
        # 计算平均分
        avg_llm_score = sum(item.get('llm_semantic_score', 0) for item in data) / total
        avg_token_score = sum(item.get('token_f1_score', 0) for item in data) / total
        
        print(f"\n=== 平均分 ===")
        print(f"LLM语义评分平均分: {avg_llm_score:.3f}")
        print(f"Token F1评分平均分: {avg_token_score:.3f}")
        
        return {
            'total': total,
            'llm_low_count': llm_score_lt_05,
            'token_low_count': token_score_lt_05,
            'low_llm_filename': low_llm_filename if low_llm_samples else None,
            'avg_llm_score': avg_llm_score,
            'avg_token_score': avg_token_score
        }
        
    except FileNotFoundError:
        print(f"❌ 错误: 找不到文件 '{filename}'")
        print("请确保文件在当前目录下，或提供完整的文件路径")
        return None
    except json.JSONDecodeError as e:
        print(f"❌ 错误: JSON文件格式有误 - {e}")
        return None
    except Exception as e:
        print(f"❌ 错误: {e}")
        return None

# 分析您的文件
if __name__ == "__main__":
    # C:\Users\kexinsun\my_project\ToKexin\data\rk3_answer_agent_query_qwen_score_overall.json
    filename = r"C:\Users\kexinsun\my_project\ToKexin\data\rk3_answer_agent_query_qwen_score_overall.json"
    result = analyze_json_scores_and_save_low_samples(filename)
    
    if result and result['low_llm_filename']:
        print(f"\n🎯 总结:")
        print(f"- 总样本数: {result['total']}")
        print(f"- LLM语义评分 < 0.5: {result['llm_low_count']} 个")
        print(f"- 低分样本已保存到: {result['low_llm_filename']}")