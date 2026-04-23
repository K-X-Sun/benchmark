#计算真值和search-tool生成答案之间的相似性分数
import json
from pathlib import Path

# 直接从qasper_evaluator导入需要的函数
from qasper_evaluator_high import llm_semantic_score, token_f1_score, llm_client
from deepresearch.utilities.logs import get_logger

logger = get_logger(__file__)


def evaluate_and_append_to_json(json_file_path: str, output_file: str = None):
    """
    使用已有的qasper_evaluator函数来评估并添加结果到JSON
    """
    
    # 读取原始JSON文件
    # print(f"正在读取文件: {json_file_path}")
    logger.info(f"正在读取文件: {json_file_path}")
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    logger.info(f"找到 {len(data)} 个问答对")
    # print(f"找到 {len(data)} 个问答对，开始评估...")
    
    # 遍历每个问答对并添加评估结果
    for i, item in enumerate(data):
        question = item["question"]
        ground_truth = item["answer_tool_visit_quantized"]  
        prediction = item["answer_query_agent_quantized"]   
        
        logger.info(f"正在评估第 {i+1}/{len(data)} 个问题...")
        # print(f"正在评估第 {i+1}/{len(data)} 个问题...")
        
        llm_score, reasoning = llm_semantic_score(prediction, ground_truth, question)
        token_f1 = token_f1_score(prediction, ground_truth)
        
        # 添加评估结果到原始数据
        item["llm_semantic_score_quantized_high"] = llm_score
        item["llm_reasoning_quantized_high"] = reasoning
        item["token_f1_score_quantized_high"] = token_f1

        logger.info(f"LLM语义得分: {llm_score:.3f}")
        logger.info(f"Token F1得分: {token_f1:.3f}")
        
        # print(f"LLM语义得分: {llm_score:.3f}")
        # print(f"Token F1得分: {token_f1:.3f}")
    
    # 保存结果
    if output_file is None:
        output_file = json_file_path.replace('.json', '_evaluated.json')
    
    # print(f"正在保存结果到: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    # print(f"评估完成！结果已保存到: {output_file}")
    logger.info(f"评估完成,结果已保存到: {output_file}")
    return data

# 使用示例
def main():
    # json_file_path = r"C:\Users\kexinsun\my_project\ToKexin\data\rk3_answer_agent_query_qwen_score_overall_low_rank_toolvisit.json"
    json_file_path = r"C:\Users\kexinsun\my_project\ToKexin\data\rk3_answer_agent_query_qwen_score_overall_new_low_rank.json"
    
    evaluated_data = evaluate_and_append_to_json(
        json_file_path, 
        output_file=r"C:\Users\kexinsun\my_project\ToKexin\data\rk3_answer_agent_query_qwen_score_overall_new_low_rank_rerank.json"
    )

if __name__ == "__main__":
    main()