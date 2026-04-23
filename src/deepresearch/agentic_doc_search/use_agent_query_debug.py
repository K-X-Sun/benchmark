import json
import os
import threading
import time
from dotenv import load_dotenv
from deepresearch.agentic_doc_search.agent_document_query import AgenticDocumentQuery
from deepresearch.utilities.logs import get_logger

# 加载环境变量
load_dotenv()

logger = get_logger(__file__)

def fix_llm_client_url():
    """修复LLM客户端的URL配置"""
    from deepresearch.utilities.llm import get_default_llm_client
    
    llm = get_default_llm_client()
    
    # 检查当前URL
    if hasattr(llm, 'client') and hasattr(llm.client, 'base_url'):
        current_url = str(llm.client.base_url)
        logger.info(f"当前base_url: {current_url}")
        
        # 修正URL逻辑
        if '/v3/v1/' in current_url:
            # 处理 /v3/v1/ 的情况，直接替换为 /v3/
            corrected_url = current_url.replace('/v3/v1/', '/v3/')
            logger.info(f"修正双重路径后base_url: {corrected_url}")
            llm.client.base_url = corrected_url
            
        elif current_url.endswith('/v1/'):
            # 处理只有 /v1/ 结尾的情况
            corrected_url = current_url.replace('/v1/', '/v3/')
            logger.info(f"修正v1为v3后base_url: {corrected_url}")
            llm.client.base_url = corrected_url
            
        elif current_url.endswith('/v1'):
            # 处理 /v1 结尾（无斜杠）的情况
            corrected_url = current_url.replace('/v1', '/v3')
            logger.info(f"修正v1为v3后base_url: {corrected_url}")
            llm.client.base_url = corrected_url
        
        # 验证修改
        final_url = str(llm.client.base_url)
        logger.info(f"最终base_url: {final_url}")
        
        # 检查是否正确
        expected_chat_url = final_url.rstrip('/') + '/chat/completions'
        if expected_chat_url == "http://10.239.140.112:9000/v3/chat/completions":
            logger.info("✅ URL修复成功")
            return True
        else:
            logger.error(f"❌ URL修复后仍不正确: {expected_chat_url}")
            return False
    
    logger.error("无法修正LLM客户端URL")
    return False

def debug_environment():
    """调试环境配置"""
    logger.info("="*60)
    logger.info("环境配置调试")
    logger.info("="*60)
    logger.info(f"MODEL: {os.getenv('MODEL')}")
    logger.info(f"ENDPOINT_URL: {os.getenv('ENDPOINT_URL')}")
    logger.info(f"TEMPERATURE: {os.getenv('TEMPERATURE')}")
    logger.info(f"MAX_TOKENS: {os.getenv('MAX_TOKENS')}")
    logger.info("="*60)

def test_simple_api_call():
    """测试简单的API调用"""
    import requests
    
    # 直接使用正确的完整URL，不依赖环境变量构建
    chat_url = "http://10.239.140.112:9000/v3/chat/completions"
    model = os.getenv('MODEL')
    
    if not model:
        logger.error("MODEL环境变量未设置")
        return False
    
    # 测试最简单的调用
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Hello"}],
        "temperature": 0.1,
        "max_tokens": 50
    }
    
    logger.info("测试简单API调用...")
    logger.info(f"Chat URL: {chat_url}")
    logger.info(f"Payload: {payload}")
    
    try:
        response = requests.post(
            chat_url,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=10
        )
        
        logger.info(f"响应状态码: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            content = data['choices'][0]['message']['content']
            logger.info(f"✅ API调用成功")
            logger.info(f"回复: {content}")
            return True
        else:
            logger.error(f"❌ API调用失败: {response.text}")
            return False
            
    except Exception as e:
        logger.error(f"❌ API调用异常: {e}")
        return False

def test_llm_with_timeout():
    """测试LLM调用，带超时保护"""
    logger.info("测试LLM调用（带超时保护）...")
    
    result = {"success": False, "response": None, "error": None}
    
    def llm_call_thread():
        try:
            from deepresearch.utilities.llm import get_default_llm_client
            llm = get_default_llm_client()
            messages = [{"role": "user", "content": "Hi"}]
            
            logger.info(f"线程中LLM base_url: {llm.client.base_url}")
            response = llm.call(messages, caller_name="TimeoutTest")
            result["success"] = True
            result["response"] = response
        except Exception as e:
            result["error"] = str(e)
    
    # 启动线程
    thread = threading.Thread(target=llm_call_thread)
    thread.daemon = True
    
    start_time = time.time()
    thread.start()
    
    # 等待最多30秒
    thread.join(timeout=200)
    elapsed = time.time() - start_time
    
    if thread.is_alive():
        logger.error(f"❌ LLM调用超时（30秒），实际等待: {elapsed:.2f}s")
        return False
    elif result["success"]:
        logger.info(f"✅ LLM调用成功，耗时: {elapsed:.2f}s")
        logger.info(f"响应: {result['response'][:200]}...")
        return True
    else:
        logger.error(f"❌ LLM调用失败，耗时: {elapsed:.2f}s")
        logger.error(f"错误: {result['error']}")
        return False

def debug_agent_initialization():
    """调试Agent初始化"""
    logger.info("调试Agent初始化...")
    
    try:
        agent = AgenticDocumentQuery(
            function_list=["search", "visit"],
            max_iterations=10
        )
        
        logger.info(f"✅ Agent初始化成功")
        logger.info(f"Agent类型: {type(agent)}")
        logger.info(f"LLM客户端类型: {type(agent.llm)}")
        
        # 在这里修复Agent的LLM客户端URL
        logger.info("修复Agent的LLM客户端URL...")
        if hasattr(agent.llm, 'client') and hasattr(agent.llm.client, 'base_url'):
            current_url = str(agent.llm.client.base_url)
            logger.info(f"Agent LLM当前base_url: {current_url}")
            
            # 修正URL - 处理各种情况
            if '/v3/v1/' in current_url:
                corrected_url = current_url.replace('/v3/v1/', '/v3/')
                agent.llm.client.base_url = corrected_url
                logger.info(f"Agent LLM修正后base_url: {corrected_url}")
            elif current_url.endswith('/v1/'):
                corrected_url = current_url.replace('/v1/', '/v3/')
                agent.llm.client.base_url = corrected_url
                logger.info(f"Agent LLM修正后base_url: {corrected_url}")
            elif current_url.endswith('/v1'):
                corrected_url = current_url.replace('/v1', '/v3')
                agent.llm.client.base_url = corrected_url
                logger.info(f"Agent LLM修正后base_url: {corrected_url}")
        
        # 检查LLM配置
        if hasattr(agent.llm, 'config'):
            config = agent.llm.config
            logger.info(f"LLM配置:")
            logger.info(f"  模型: {getattr(config, 'model', 'Unknown')}")
            logger.info(f"  温度: {getattr(config, 'temperature', 'Unknown')}")
            logger.info(f"  最大tokens: {getattr(config, 'max_generation_tokens', 'Unknown')}")
        
        return agent
        
    except Exception as e:
        logger.error(f"❌ Agent初始化失败: {e}")
        import traceback
        logger.error(f"完整错误: {traceback.format_exc()}")
        return None

def test_agent_simple_call(agent):
    """测试Agent简单调用"""
    logger.info("测试Agent简单调用...")
    
    # 先测试Agent的LLM客户端是否能直接调用
    logger.info("先测试Agent LLM客户端直接调用...")
    
    try:
        # 直接测试LLM客户端
        simple_messages = [{"role": "user", "content": "Hello"}]
        
        logger.info("开始直接LLM调用...")
        logger.info(f"LLM客户端base_url: {agent.llm.client.base_url}")
        
        # 使用线程和超时来测试直接LLM调用
        result = {"success": False, "response": None, "error": None}
        
        def direct_llm_call():
            try:
                response = agent.llm.call(simple_messages, caller_name="DirectTest")
                result["success"] = True
                result["response"] = response
            except Exception as e:
                result["error"] = str(e)
        
        thread = threading.Thread(target=direct_llm_call)
        thread.daemon = True
        
        start_time = time.time()
        thread.start()
        thread.join(timeout=30)
        elapsed = time.time() - start_time
        
        if thread.is_alive():
            logger.error(f"❌ 直接LLM调用超时（30秒），实际等待: {elapsed:.2f}s")
            return False
        elif result["success"]:
            logger.info(f"✅ 直接LLM调用成功，耗时: {elapsed:.2f}s")
            logger.info(f"直接调用结果: {result['response'][:200]}...")
        else:
            logger.error(f"❌ 直接LLM调用失败，耗时: {elapsed:.2f}s")
            logger.error(f"LLM调用错误: {result['error']}")
            return False
        
        # 如果直接LLM调用成功，再测试完整的Agent调用
        logger.info("直接LLM调用成功，现在测试完整Agent调用...")
        
        simple_params = {"query": "Hello, this is a test."}
        
        # 使用线程和超时来测试Agent调用
        agent_result = {"success": False, "response": None, "error": None}
        
        def agent_call():
            try:
                response = agent.call(simple_params)
                agent_result["success"] = True
                agent_result["response"] = response
            except Exception as e:
                agent_result["error"] = str(e)
        
        agent_thread = threading.Thread(target=agent_call)
        agent_thread.daemon = True
        
        start_time = time.time()
        agent_thread.start()
        agent_thread.join(timeout=60)  # Agent调用可能需要更长时间
        elapsed = time.time() - start_time
        
        if agent_thread.is_alive():
            logger.error(f"❌ Agent调用超时（60秒），实际等待: {elapsed:.2f}s")
            return False
        elif agent_result["success"]:
            logger.info(f"✅ Agent调用成功，耗时: {elapsed:.2f}s")
            logger.info(f"结果: {agent_result['response'][:200]}...")
            return True
        else:
            logger.error(f"❌ Agent调用失败，耗时: {elapsed:.2f}s")
            logger.error(f"错误: {agent_result['error']}")
            return False
        
    except Exception as e:
        logger.error(f"❌ 测试Agent调用异常: {e}")
        import traceback
        logger.error(f"完整错误: {traceback.format_exc()}")
        return False

def debug_llm_url_construction():
    """调试LLM客户端URL构建"""
    logger.info("调试LLM客户端URL构建...")
    
    try:
        from deepresearch.utilities.llm import get_default_llm_client
        
        llm = get_default_llm_client()
        
        logger.info("LLM客户端URL调试:")
        if hasattr(llm, 'client') and hasattr(llm.client, 'base_url'):
            base_url = str(llm.client.base_url)
            logger.info(f"当前base_url: {base_url}")
            
            # 检查当前URL是否正确
            expected_full_url = base_url.rstrip('/') + '/chat/completions'
            logger.info(f"期望的完整URL: {expected_full_url}")
            
            if expected_full_url == "http://10.239.140.112:9000/v3/chat/completions":
                logger.info("✅ URL构建正确")
                return True
            else:
                logger.error(f"❌ URL构建不正确，期望: http://10.239.140.112:9000/v3/chat/completions")
                return False
        else:
            logger.error("❌ 无法获取LLM客户端base_url")
            return False
            
    except Exception as e:
        logger.error(f"❌ 调试LLM URL失败: {e}")
        return False

def process_questions_with_agent_query(json_file_path: str, output_file_path: str):
    """
    generate batch answers with enhanced debugging
    """
    
    # 1. 调试环境配置
    debug_environment()
    
    # 2. 修复全局LLM客户端URL
    logger.info("修复全局LLM客户端URL...")
    if not fix_llm_client_url():
        logger.error("无法修复LLM客户端URL，停止处理")
        return
    
    # 3. 测试简单API调用
    if not test_simple_api_call():
        logger.error("简单API调用失败，停止处理")
        return
    
    # 4. 调试LLM客户端URL构建
    if not debug_llm_url_construction():
        logger.error("LLM客户端URL配置有问题，停止处理")
        return
    
    # 5. 直接测试LLM调用（带超时）
    logger.info("直接测试LLM调用...")
    if not test_llm_with_timeout():
        logger.error("直接LLM调用失败，停止处理")
        return
    
    # 6. 调试Agent初始化
    agent = debug_agent_initialization()
    if not agent:
        logger.error("Agent初始化失败，停止处理")
        return
    
    # 7. 测试Agent简单调用
    if not test_agent_simple_call(agent):
        logger.error("Agent简单调用失败，停止处理")
        return
    
    logger.info("✅ 所有预检查通过，开始处理问题...")
    
    # 8. 加载问题数据
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            questions_data = json.load(f)
    except Exception as e:
        logger.error(f"加载问题文件失败: {e}")
        return

    if isinstance(questions_data, dict):
        questions_data = [questions_data]
    
    logger.info(f"加载了 {len(questions_data)} 个问题")
    
    # 9. 处理问题
    for i, question_item in enumerate(questions_data):
        logger.info(f"\n{'='*60}")
        logger.info(f"处理问题: {i+1}/{len(questions_data)}")
        logger.info(f"{'='*60}")
     
        # 获取问题
        question = question_item.get("question", "")
        logger.info(f"问题: {question}")
        
        if not question:
            question_item["answer_query_agent_quantized_intel"] = "Error: no query"
            logger.info("跳过: 无问题内容")
            continue
        
        # 限制问题长度避免token超限
        if len(question) > 1000:
            logger.warning(f"问题过长 ({len(question)} 字符)，截断处理")
            question = question[:1000] + "..."
        
        try:
            # 调用agent获取答案，使用超时保护
            params = {"query": question}
            
            logger.info("开始调用Agent...")
            
            # 使用线程和超时来处理每个问题
            question_result = {"success": False, "response": None, "error": None}
            
            def process_question():
                try:
                    result = agent.call(params)
                    question_result["success"] = True
                    question_result["response"] = result
                except Exception as e:
                    question_result["error"] = str(e)
            
            question_thread = threading.Thread(target=process_question)
            question_thread.daemon = True
            
            start_time = time.time()
            question_thread.start()
            question_thread.join(timeout=120)  # 每个问题最多2分钟
            elapsed = time.time() - start_time
            
            if question_thread.is_alive():
                logger.error(f"问题 {i+1} 处理超时（120秒），实际等待: {elapsed:.2f}s")
                question_item["answer_query_agent_quantized_intel"] = "Error: Processing timeout"
            elif question_result["success"]:
                logger.info(f"Agent调用完成，耗时: {elapsed:.2f}s")
                
                # 解析结果
                try:
                    result_dict = json.loads(question_result["response"])
                    answer = result_dict.get("answer", str(question_result["response"]))
                except:
                    answer = str(question_result["response"])
                
                # 添加答案
                question_item["answer_query_agent_quantized_intel"] = answer
                
                logger.info(f"生成的答案:")
                logger.info(f"{'-'*50}")
                logger.info(answer[:500] + ("..." if len(answer) > 500 else ""))
                logger.info(f"{'-'*50}")
                logger.info(f"问题 {i+1} 完成!")
            else:
                logger.error(f"问题 {i+1} 处理失败，耗时: {elapsed:.2f}s")
                logger.error(f"错误: {question_result['error']}")
                question_item["answer_query_agent_quantized_intel"] = f"Error: {question_result['error']}"
            
            # 每处理一个问题就保存一次，避免全部丢失
            with open(output_file_path, 'w', encoding='utf-8') as f:
                json.dump(questions_data, f, indent=2, ensure_ascii=False)
            
        except Exception as e:
            error_msg = f"Error: {str(e)}"
            question_item["answer_query_agent_quantized_intel"] = error_msg
            
            logger.error(f"问题 {i+1} 处理异常:")
            logger.error(f"错误: {e}")
            
            # 打印详细错误信息
            import traceback
            logger.error(f"完整错误堆栈:")
            logger.error(traceback.format_exc())
            
            # 如果是前几个问题就失败，可能是配置问题
            if i < 3:
                logger.error("前几个问题就失败，可能是配置问题，建议检查")
    
    # 10. 最终保存
    try:
        with open(output_file_path, 'w', encoding='utf-8') as f:
            json.dump(questions_data, f, indent=2, ensure_ascii=False)
        logger.info(f"✅ 完成！结果保存到: {output_file_path}")
    except Exception as e:
        logger.error(f"❌ 保存结果失败: {e}")

def quick_test_full_url():
    """快速测试完整URL是否工作"""
    import requests
    
    # 直接测试完整URL
    full_url = "http://10.239.140.112:9000/v3/chat/completions"
    
    payload = {
        "model": "Qwen3-30B-int4-ov-gs128",
        "messages": [{"role": "user", "content": "Hello"}],
        "temperature": 0.1,
        "max_tokens": 50
    }
    
    logger.info(f"快速测试完整URL: {full_url}")
    
    try:
        response = requests.post(full_url, json=payload, timeout=10)
        logger.info(f"状态码: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            content = data['choices'][0]['message']['content']
            logger.info(f"✅ 完整URL测试成功!")
            logger.info(f"回复: {content}")
            return True
        else:
            logger.error(f"❌ 完整URL测试失败: {response.text}")
            return False
    except Exception as e:
        logger.error(f"❌ 完整URL测试异常: {e}")
        return False

# 使用
if __name__ == "__main__":
    # 先做快速测试
    logger.info("="*80)
    logger.info("开始快速测试...")
    logger.info("="*80)
    
    if not quick_test_full_url():
        logger.error("快速测试失败，请检查API配置")
        exit(1)
    
    # 然后处理问题
    input_file = r"C:\Users\kexinsun\my_project\ToKexin\data\rk3_results_by_qwen_searchvisit.json"
    output_file = r"C:\Users\kexinsun\my_project\ToKexin\data\rk3_results_by_qwen_searchvisit_intel.json"
    
    logger.info("="*80)
    logger.info("开始批量处理...")
    logger.info("="*80)
    
    process_questions_with_agent_query(input_file, output_file)