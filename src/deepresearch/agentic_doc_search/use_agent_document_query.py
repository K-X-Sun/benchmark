import json
from deepresearch.agentic_doc_search.agent_document_query import AgenticDocumentQuery
from deepresearch.utilities.logs import get_logger
logger = get_logger(__file__)


def process_questions_with_agent_query(json_file_path: str, output_file_path: str):
    """
     generate batch answers
    """
    # 初始化agent
    agent = AgenticDocumentQuery(
        function_list=["search", "visit"],
        max_iterations=10
    )
    
    # load json of query
    with open(json_file_path, 'r', encoding='utf-8') as f:
        questions_data = json.load(f)

    if isinstance(questions_data, dict):
        questions_data = [questions_data]
    
    # deal by query
    for i, question_item in enumerate(questions_data):
        logger.info(f"\n{'='*60}")
        logger.info(f"dealing QA: {i+1}/{len(questions_data)}")
        logger.info(f"{'='*60}")
     
        # get question
        question = question_item.get("question", "")
        # print(f"问题: {question}")
        logger.info(f"query:{question}")
        
        if not question:
            question_item["answer_query_agent_quantized_intel"] = "Error: no query"
            # print("❌ skip: no query!")
            logger.info("skip:no query")
            continue
        
        try:
            # call agent to get answer
            params = {"query": question}
            result = agent.call(params)
            
            
            try:
                result_dict = json.loads(result)
                answer = result_dict.get("answer", str(result))
            except:
                answer = str(result)
            
            # add answer
            question_item["answer_query_agent_quantized_intel"] = answer
            
            # 打印答案用于调试
            # print(f"\n📝 生成的答案:")
            # print(f"{'-'*50}")
            # print(answer)
            # print(f"{'-'*50}")
            # print(f"✅ 问题 {i+1} 完成")

            logger.info(f"\n answer:")
            logger.info(f"{'-'*50}")
            logger.info(answer)
            logger.info(f"{'-'*50}")
            logger.info(f"query {i+1} finished! ")
            
        except Exception as e:
            error_msg = f"Error: {str(e)}"
            question_item["answer_query_agent_quantized_intel"] = error_msg
            # print(f"\n❌ 问题 {i+1} 失败:")
            # print(f"错误: {e}")

            logger.info(f"\n query{i+1} failed...")
            logger.info(f"error: {e}")
    
    # 保存结果
    with open(output_file_path, 'w', encoding='utf-8') as f:
        json.dump(questions_data, f, indent=2, ensure_ascii=False)
    
    # print(f"\n🎉 完成！结果保存到: {output_file_path}")
    logger.info(f"\n  finish all and saved : {output_file_path}")

# 使用
if __name__ == "__main__":
    # input_file = r"C:\Users\kexinsun\my_project\ToKexin\rank1_answer_toolvisitit.json"
    # output_file = r"C:\Users\kexinsun\my_project\ToKexin\rank1_answer_agent_query.json"

    # input_file = r"C:\Users\kexinsun\my_project\ToKexin\rank1_answer_toolvisit.json" 
    # output_file = r"C:\Users\kexinsun\my_project\ToKexin\rank1_answer_agent_query_qwen.json"

    input_file = r"C:\Users\kexinsun\my_project\ToKexin\data\rk3_results_by_qwen_searchvisit.json"
    output_file = r"C:\Users\kexinsun\my_project\ToKexin\data\rk3_results_by_qwen_searchvisit_intel.json"
    
    process_questions_with_agent_query(input_file, output_file)