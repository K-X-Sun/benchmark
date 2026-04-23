import json
import requests
import time
from pathlib import Path
from typing import List, Dict
import json_repair
import re

MODEL_NAME = 'claude-4-sonnet'
LLM_URL = 'http://127.0.0.1:6001/v1/chat/completions'

def call_llm_messages(messages: List[Dict[str, str]], model: str = MODEL_NAME) -> str:
    payload = {
        "model": model,
        "messages": messages,
    }
    response = requests.post(LLM_URL, json=payload)
    res = json.loads(response.text)
    return res['choices'][0]['message']['content']

class DebugQuestionEvaluator:
    def __init__(self, questions_file: str, abstracts_file: str):
        self.questions_file = questions_file
        self.abstracts_file = abstracts_file
        self.questions_data = self.load_questions()
        self.abstracts_data = self.load_abstracts()
        
    def load_questions(self) -> List[Dict]:
        with open(self.questions_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def load_abstracts(self) -> List[Dict]:
        with open(self.abstracts_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def simple_llm_test(self) -> Dict:
        """最简单的LLM连接测试"""
        print(f"\n🧪 SIMPLE LLM CONNECTION TEST")
        print("="*60)
        
        test_payload = {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Hello, please respond with: {\"status\": \"working\", \"test\": true}"}],
        }
        
        try:
            print(f"Testing connection to: {LLM_URL}")
            print(f"Using model: {MODEL_NAME}")
            
            response = requests.post(LLM_URL, json=test_payload, timeout=30)
            print(f"HTTP Status: {response.status_code}")
            
            if response.status_code == 200:
                response_data = response.json()
                print(f"✅ API Response successful")
                print(f"Response keys: {list(response_data.keys())}")
                
                if 'choices' in response_data and len(response_data['choices']) > 0:
                    content = response_data['choices'][0]['message']['content']
                    print(f"✅ LLM Content: {content}")
                    return {"success": True, "content": content}
                else:
                    print(f"❌ Unexpected response structure: {response_data}")
                    return {"success": False, "error": "Unexpected response structure"}
            else:
                print(f"❌ HTTP Error: {response.status_code}")
                print(f"Response: {response.text}")
                return {"success": False, "error": f"HTTP {response.status_code}"}
                
        except requests.exceptions.Timeout:
            print(f"❌ Request timeout")
            return {"success": False, "error": "Timeout"}
        except requests.exceptions.ConnectionError:
            print(f"❌ Connection error - is the LLM service running?")
            return {"success": False, "error": "Connection error"}
        except Exception as e:
            print(f"❌ Unexpected error: {e}")
            return {"success": False, "error": str(e)}
    
    def debug_data_loading(self) -> Dict:
        """调试数据加载"""
        print(f"\n📊 DATA LOADING DEBUG")
        print("="*60)
        
        result = {
            "questions_loaded": len(self.questions_data),
            "abstracts_loaded": len(self.abstracts_data),
            "sample_question": None,
            "sample_abstract": None,
            "ground_truth_check": None
        }
        
        print(f"Questions loaded: {result['questions_loaded']}")
        print(f"Abstracts loaded: {result['abstracts_loaded']}")
        
        if self.questions_data:
            sample_q = self.questions_data[0]
            result["sample_question"] = {
                "question": sample_q.get("question", "")[:100] + "...",
                "ground_truth_filename": sample_q.get("ground_truth_filename", ""),
                "ground_truth_pdf": sample_q.get("ground_truth_pdf", "")
            }
            print(f"\nSample Question:")
            print(f"  Text: {result['sample_question']['question']}")
            print(f"  GT Filename: {result['sample_question']['ground_truth_filename']}")
            
            # 检查ground truth是否在abstracts中
            gt_filename = sample_q.get("ground_truth_filename", "")
            found_gt = False
            for abstract in self.abstracts_data:
                if abstract.get("filename", "") == gt_filename:
                    found_gt = True
                    break
            
            result["ground_truth_check"] = found_gt
            print(f"  GT in abstracts: {'✅ Yes' if found_gt else '❌ No'}")
        
        if self.abstracts_data:
            sample_a = self.abstracts_data[0]
            result["sample_abstract"] = {
                "title": sample_a.get("title", "")[:50] + "...",
                "filename": sample_a.get("filename", ""),
                "abstract_length": len(sample_a.get("abstract", ""))
            }
            print(f"\nSample Abstract:")
            print(f"  Title: {result['sample_abstract']['title']}")
            print(f"  Filename: {result['sample_abstract']['filename']}")
            print(f"  Abstract length: {result['sample_abstract']['abstract_length']}")
        
        return result
    
    def debug_prompt_creation(self, question_data: Dict, num_docs: int = 3) -> Dict:
        """调试prompt创建过程"""
        print(f"\n📝 PROMPT CREATION DEBUG")
        print("="*60)
        
        question = question_data["question"]
        ground_truth_filename = question_data["ground_truth_filename"]
        
        print(f"Question: {question[:100]}...")
        print(f"Ground Truth: {ground_truth_filename}")
        print(f"Using {num_docs} documents for test")
        
        # 创建小批次测试
        test_candidates = self.abstracts_data[:num_docs]
        
        doc_descriptions = []
        gt_in_batch = False
        
        for i, candidate in enumerate(test_candidates, 1):
            title = candidate.get('title', 'Unknown Title')
            abstract = candidate.get('abstract', 'No abstract available')
            filename = candidate.get('filename', 'Unknown File')
            
            # 检查是否包含ground truth
            if filename == ground_truth_filename:
                gt_in_batch = True
                print(f"✅ Ground truth found in batch at position {i}")
            
            # 限制长度
            if len(abstract) > 300:
                abstract = abstract[:300] + "..."
            
            doc_desc = f"""Document {i}:
Title: {title}
Filename: {filename}
Abstract: {abstract}"""
            doc_descriptions.append(doc_desc)
        
        combined_docs = "\n\n" + "="*30 + "\n\n".join(doc_descriptions)
        
        prompt = f"""
Based on the following question, please find the TOP 3 documents from the given research documents that can best answer this question.

Question: {question}

Candidate Documents:
{combined_docs}

Please respond in JSON format with documents ranked by relevance (most relevant first):
{{
  "top_3_documents": [
    {{
      "rank": 1,
      "document_number": X,
      "document_title": "Exact Document Title",
      "document_filename": "Exact Document Filename",
      "relevance_score": 0.95,
      "reasoning": "Detailed explanation"
    }}
  ]
}}

IMPORTANT: Use EXACT filenames as provided.
"""
        
        print(f"\nPrompt Statistics:")
        print(f"  Total length: {len(prompt)} characters")
        print(f"  Estimated tokens: ~{len(prompt) // 4}")
        print(f"  Ground truth in batch: {'✅ Yes' if gt_in_batch else '❌ No'}")
        
        return {
            "prompt": prompt,
            "prompt_length": len(prompt),
            "gt_in_batch": gt_in_batch,
            "num_docs": len(test_candidates)
        }
    
    def debug_llm_call(self, prompt: str) -> Dict:
        """调试LLM调用"""
        print(f"\n🤖 LLM CALL DEBUG")
        print("="*60)
        
        try:
            print(f"Sending prompt to LLM...")
            print(f"Prompt preview (first 200 chars): {prompt[:200]}...")
            
            messages = [{"role": "user", "content": prompt}]
            
            start_time = time.time()
            content = call_llm_messages(messages)
            end_time = time.time()
            
            print(f"✅ LLM responded in {end_time - start_time:.2f} seconds")
            print(f"Response length: {len(content)} characters")
            
            print(f"\n📄 RAW LLM RESPONSE:")
            print("-" * 60)
            print(content)
            print("-" * 60)
            
            return {
                "success": True,
                "raw_response": content,
                "response_time": end_time - start_time,
                "response_length": len(content)
            }
            
        except Exception as e:
            print(f"❌ LLM call failed: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def debug_json_parsing(self, raw_response: str) -> Dict:
        """调试JSON解析"""
        print(f"\n🔧 JSON PARSING DEBUG")
        print("="*60)
        
        parsing_results = {
            "json_repair_success": False,
            "manual_extraction_success": False,
            "standard_json_success": False,
            "parsed_data": None,
            "top_docs_count": 0
        }
        
        # 方法1: 使用json_repair
        try:
            print("Trying json_repair.loads()...")
            parsed_content = json_repair.loads(raw_response)
            parsing_results["json_repair_success"] = True
            parsing_results["parsed_data"] = parsed_content
            print("✅ json_repair parsing successful")
        except Exception as e:
            print(f"❌ json_repair failed: {e}")
        
        # 方法2: 标准JSON解析
        if not parsing_results["json_repair_success"]:
            try:
                print("Trying standard json.loads()...")
                parsed_content = json.loads(raw_response)
                parsing_results["standard_json_success"] = True
                parsing_results["parsed_data"] = parsed_content
                print("✅ Standard JSON parsing successful")
            except Exception as e:
                print(f"❌ Standard JSON failed: {e}")
        
        # 方法3: 手动提取JSON
        if not parsing_results["json_repair_success"] and not parsing_results["standard_json_success"]:
            try:
                print("Trying manual JSON extraction...")
                json_match = re.search(r'\{.*\}', raw_response, re.DOTALL)
                if json_match:
                    json_str = json_match.group()
                    print(f"Extracted JSON string: {json_str[:100]}...")
                    parsed_content = json.loads(json_str)
                    parsing_results["manual_extraction_success"] = True
                    parsing_results["parsed_data"] = parsed_content
                    print("✅ Manual JSON extraction successful")
                else:
                    print("❌ No JSON pattern found in response")
            except Exception as e:
                print(f"❌ Manual extraction failed: {e}")
        
        # 分析解析结果
        if parsing_results["parsed_data"]:
            parsed_data = parsing_results["parsed_data"]
            print(f"\n📊 PARSED DATA ANALYSIS:")
            print(f"  Keys in response: {list(parsed_data.keys())}")
            
            top_docs = parsed_data.get("top_3_documents", [])
            parsing_results["top_docs_count"] = len(top_docs)
            print(f"  Documents found: {len(top_docs)}")
            
            for i, doc in enumerate(top_docs, 1):
                print(f"  Doc {i}:")
                print(f"    Filename: {doc.get('document_filename', 'N/A')}")
                print(f"    Score: {doc.get('relevance_score', 'N/A')}")
                print(f"    Keys: {list(doc.keys())}")
        
        return parsing_results
    
    def full_debug_pipeline(self, question_index: int = 0) -> Dict:
        """完整的调试流程"""
        print(f"\n🔍 FULL DEBUG PIPELINE")
        print("="*80)
        
        results = {}
        
        # 步骤1: 测试LLM连接
        llm_test = self.simple_llm_test()
        results["llm_connection"] = llm_test
        
        if not llm_test["success"]:
            print(f"\n❌ LLM connection failed. Stopping debug.")
            return results
        
        # 步骤2: 检查数据加载
        data_debug = self.debug_data_loading()
        results["data_loading"] = data_debug
        
        if data_debug["questions_loaded"] == 0 or data_debug["abstracts_loaded"] == 0:
            print(f"\n❌ Data loading failed. Stopping debug.")
            return results
        
        # 步骤3: 测试prompt创建
        if question_index >= len(self.questions_data):
            print(f"\n❌ Invalid question index: {question_index}")
            return results
        
        question_data = self.questions_data[question_index]
        prompt_debug = self.debug_prompt_creation(question_data, num_docs=5)
        results["prompt_creation"] = prompt_debug
        
        # 步骤4: 测试LLM调用
        llm_call_debug = self.debug_llm_call(prompt_debug["prompt"])
        results["llm_call"] = llm_call_debug
        
        if not llm_call_debug["success"]:
            print(f"\n❌ LLM call failed. Stopping debug.")
            return results
        
        # 步骤5: 测试JSON解析
        parsing_debug = self.debug_json_parsing(llm_call_debug["raw_response"])
        results["json_parsing"] = parsing_debug
        
        # 步骤6: 总结
        print(f"\n📋 DEBUG SUMMARY")
        print("="*60)
        print(f"✅ LLM Connection: {'OK' if llm_test['success'] else 'FAILED'}")
        print(f"✅ Data Loading: {'OK' if data_debug['questions_loaded'] > 0 else 'FAILED'}")
        print(f"✅ Ground Truth Check: {'OK' if data_debug.get('ground_truth_check') else 'FAILED'}")
        print(f"✅ LLM Call: {'OK' if llm_call_debug['success'] else 'FAILED'}")
        print(f"✅ JSON Parsing: {'OK' if parsing_debug['top_docs_count'] > 0 else 'FAILED'}")
        
        if parsing_debug['top_docs_count'] > 0:
            print(f"🎉 Pipeline working! Found {parsing_debug['top_docs_count']} documents")
        else:
            print(f"❌ Pipeline broken at JSON parsing stage")
        
        return results
    
    def test_batch_processing(self, question_index: int = 0) -> Dict:
        """测试批处理逻辑"""
        print(f"\n⚙️ BATCH PROCESSING TEST")
        print("="*60)
        
        if question_index >= len(self.questions_data):
            return {"error": "Invalid question index"}
        
        question_data = self.questions_data[question_index]
        question = question_data["question"]
        ground_truth_filename = question_data["ground_truth_filename"]
        
        print(f"Testing with question: {question[:50]}...")
        print(f"Ground truth: {ground_truth_filename}")
        
        # 模拟原始的批处理逻辑
        all_candidates = []
        for abstract_info in self.abstracts_data:
            title = abstract_info.get('title', 'Unknown Title')
            abstract = abstract_info.get('abstract', 'No abstract available')
            filename = abstract_info.get('filename', 'Unknown File')
            
            if len(abstract) > 1000:
                abstract = abstract[:1000] + "..."
            
            all_candidates.append({
                'title': title,
                'abstract': abstract,
                'filename': filename
            })
        
        print(f"Total candidates prepared: {len(all_candidates)}")
        
        # 测试单个批次（前10个文档）
        batch_size = 10
        batch_candidates = all_candidates[:batch_size]
        
        print(f"Testing batch with {len(batch_candidates)} documents")
        
        # 检查ground truth是否在批次中
        gt_in_batch = any(c['filename'] == ground_truth_filename for c in batch_candidates)
        print(f"Ground truth in test batch: {'✅ Yes' if gt_in_batch else '❌ No'}")
        
        # 创建批次prompt
        doc_descriptions = []
        for i, candidate in enumerate(batch_candidates, 1):
            doc_desc = f"""Document {i}:
Title: {candidate['title']}
Filename: {candidate['filename']}
Abstract: {candidate['abstract']}"""
            doc_descriptions.append(doc_desc)
        
        combined_docs = "\n\n" + "="*50 + "\n\n".join(doc_descriptions)
        
        prompt = f"""
Based on the following question, please find the TOP 3 documents from the given research documents that can best answer this question.

Question: {question}

Candidate Documents:
{combined_docs}

Please respond in JSON format with documents ranked by relevance (most relevant first):
{{
  "top_3_documents": [
    {{
      "rank": 1,
      "document_number": X,
      "document_title": "Exact Document Title",
      "document_filename": "Exact Document Filename",
      "relevance_score": 0.95,
      "reasoning": "Detailed explanation"
    }}
  ]
}}
"""
        
        print(f"Batch prompt length: {len(prompt)} characters")
        
        # 调用LLM
        try:
            messages = [{"role": "user", "content": prompt}]
            content = call_llm_messages(messages)
            
            print(f"✅ Batch LLM call successful")
            print(f"Response length: {len(content)} characters")
            
            # 解析响应
            try:
                parsed_content = json_repair.loads(content)
                top_docs = parsed_content.get("top_3_documents", [])
                
                print(f"✅ Parsed {len(top_docs)} documents from batch")
                
                # 检查结果
                found_gt = False
                for i, doc in enumerate(top_docs, 1):
                    filename = doc.get("document_filename", "")
                    score = doc.get("relevance_score", 0)
                    print(f"  Rank {i}: {filename} (Score: {score})")
                    
                    if filename == ground_truth_filename:
                        found_gt = True
                        print(f"    🎯 This is the ground truth!")
                
                return {
                    "success": True,
                    "batch_size": len(batch_candidates),
                    "gt_in_batch": gt_in_batch,
                    "docs_returned": len(top_docs),
                    "gt_found_in_results": found_gt,
                    "raw_response": content,
                    "parsed_docs": top_docs
                }
                
            except Exception as parse_error:
                print(f"❌ Batch parsing failed: {parse_error}")
                return {
                    "success": False,
                    "error": "Parsing failed",
                    "raw_response": content
                }
                
        except Exception as llm_error:
            print(f"❌ Batch LLM call failed: {llm_error}")
            return {
                "success": False,
                "error": f"LLM call failed: {llm_error}"
            }

def main_debug():
    """主调试函数"""
    print("🔍 COMPREHENSIVE DEBUG SESSION")
    print("="*80)
    
    # 配置文件
    questions_file = "paper_search/single_pdf_questions_v1.json"
    abstracts_file = r"C:\Users\kexinsun\my_project\ToKexin\assets\Documents\papers_abstracts_cleaned_v2.json"
    
    # 检查文件存在
    if not Path(questions_file).exists():
        print(f"❌ Questions file not found: {questions_file}")
        return
    
    if not Path(abstracts_file).exists():
        print(f"❌ Abstracts file not found: {abstracts_file}")
        return
    
    # 创建调试器
    debugger = DebugQuestionEvaluator(questions_file, abstracts_file)
    
    # 运行完整调试流程
    debug_results = debugger.full_debug_pipeline(question_index=0)
    
    # 如果基础流程通过，测试批处理
    if debug_results.get("json_parsing", {}).get("top_docs_count", 0) > 0:
        print(f"\n" + "="*80)
        batch_results = debugger.test_batch_processing(question_index=0)
        debug_results["batch_processing"] = batch_results
    
    # 保存调试结果
    debug_output_file = "paper_search/debug_results.json"
    Path(debug_output_file).parent.mkdir(parents=True, exist_ok=True)
    
    with open(debug_output_file, 'w', encoding='utf-8') as f:
        json.dump(debug_results, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 Debug results saved to: {debug_output_file}")
    
    return debug_results

if __name__ == "__main__":
    main_debug()