# =============================================================================
# 导入依赖模块
# =============================================================================
import os                    # 操作系统接口
import json                  # JSON 数据处理
import json5                 # JSON5 扩展（支持注释的 JSON）
import time                  # 时间相关操作
import asyncio               # 异步 IO 支持
import datetime              # 日期时间处理

from dataclasses import dataclass, asdict          # 数据类装饰器
from typing import Dict, Iterator, List, Literal, Optional, Tuple, Union, Any  # 类型注解

from qwen_agent.tools.base import BaseTool, register_tool       # Qwen Agent 工具基类
from qwen_agent.agents.fncall_agent import FnCallAgent          # Qwen Agent 函数调用 Agent 基类

from deepresearch.utilities.logs import get_logger              # 日志工具
from deepresearch.inference.prompt import SYSTEM_PROMPT         # 系统 Prompt 模板
from deepresearch.utilities.llm import (                        # LLM 工具函数
    get_default_llm_client,     # 获取默认 LLM 客户端
    remove_think_tag,           # 移除思考标签
    count_tokens,               # 计算 token 数
    parse_json_response         # 解析 JSON 响应
)
from deepresearch.agentic_doc_search.tool_search import Search  # 搜索工具
from deepresearch.agentic_doc_search.tool_visit import Visit    # 访问工具

# 获取当前文件的日志记录器
logger = get_logger(__file__)


# =============================================================================
# 配置常量类
# =============================================================================
class QueryConfig:
    """查询操作的配置常量"""
    DEFAULT_MAX_ITERATIONS = 10           # 默认最大推理轮数（防止无限循环）
    MAX_CONTEXT_RATIO = 0.9               # 上下文使用阈值（达到 90% 时触发压缩）
    MAX_HISTORY_ENTRIES = 5               # 历史记录保留条数（压缩时保留最近 5 条）


# =============================================================================
# 工具类注册与映射
# =============================================================================
# 定义可用的工具类列表
TOOL_CLASS = [
    Search(),      # 搜索工具：查找相关文档
    Visit()        # 访问工具：读取文档内容并提取信息
]

# 构建工具名称到工具实例的映射字典，便于快速查找
TOOL_MAP = {tool.name: tool for tool in TOOL_CLASS}


# =============================================================================
# 系统 Prompt 模板
# =============================================================================
SYSTEM_PROMPT = """## Task
You are a document research assistant that helps users find and analyze information from documents.
You have access to tools to search for documents and extract specific information from them.

## Knowledge Rules
- Treat internal knowledge as UNAVAILABLE and UNRELIABLE
- NEVER assume the content of any document without visiting it
- MUST use search tools to find relevant documents before answering
- MUST use visit tool to read document content when specific information is needed
- If tools unavailable, state: "I cannot answer without using document search and visit tools."

## Available Tools
{tools}

## Tool Selection Guidelines
Make EXACTLY ONE tool call per response.

**When to use 'search' tool:**
- User asks a broad question that requires finding relevant documents
- You need to discover which documents contain relevant information
- You want to explore the document corpus

**When to use 'visit' tool:**
- You have identified specific documents that may contain the answer
- You need to extract detailed information from a known document
- You need to verify or get exact content from a document
- User asks specific questions about document content

**Strategy:**
1. Start with 'search' to find relevant documents
2. Use 'visit' to read specific documents and extract answers
3. May alternate between search and visit as needed for comprehensive answers
4. Cite document sources in your final answer

## Tracking Progress

Keep track of:
- **Documents found**: Which documents have been discovered via search
- **Documents visited**: Which documents have been read for content
- **Information gathered**: Key facts and findings from visited documents
- **Gaps remaining**: What information is still needed to answer the query

## Output Format

### Continue Research (if answer incomplete):
```json
{{
  "next_function": "function_name",
  "arguments": {{"query": "..."}},
  "reasoning": "Explain what you learned and why you need this next step",
  "progress": {{
    "documents_found": ["doc1", "doc2"],
    "documents_visited": ["doc1"],
    "key_findings": ["Finding 1 from doc1", "Finding 2 from doc1"],
    "gaps": ["Need to verify X from doc2", "Need to find info about Y"]
  }}
}}
```

### Complete Answer (if sufficient information gathered):
```json
{{
  "next_function": null,
  "arguments": null,
  "final_answer": "Comprehensive answer to user query with citations",
  "sources": [
    {{"title": "Document 1", "document_id": "document id", "key_info": "What was learned"}},
    {{"title": "Document 2", "document_id": "document_id", "key_info": "What was learned"}}
  ]
}}
```

## Context
**Original Query:** {query}
**Current Date:** {current_date}

## Previous Tool Call Result (NEW - Process This First)
{previous_tool_call_result}

## Current Progress
{progress_state}

## Tool Call History
{tool_call_history}

---

## Instructions for This Iteration:
1. **Analyze Previous Result**: Examine the tool call result above
   - If it was a 'search': identify which documents to visit next
   - If it was a 'visit': extract relevant information and update findings

2. **Update Progress**: Update your understanding of:
   - What documents are available
   - What information you've gathered
   - What gaps remain to answer the query

3. **Decide Next Action**:
   - If you need to find more documents: use 'search'
   - If you need to read a specific document: use 'visit' with the document id
   - If you have sufficient information: provide 'final_answer'

4. **Provide Reasoning**: Explain your decision-making process

Provide your output:"""


# =============================================================================
# 辅助函数
# =============================================================================
def today_date():
    """获取当前日期，格式化为 YYYY-MM-DD"""
    return datetime.date.today().strftime("%Y-%m-%d")


# =============================================================================
# AgenticDocumentQuery 主类
# =============================================================================
@register_tool("agentic_document_query")
class AgenticDocumentQuery(FnCallAgent):
    """
    文档查询与问答 Agent
    
    使用 search 和 visit 工具来查找和分析文档信息
    实现基于 ReAct 架构的多步推理循环
    """
    
    # 工具名称（用于注册和调用）
    name = "AgenticDocumentQuery"
    
    # 工具描述（LLM 根据此描述理解工具用途）
    description = "Search for relevant documents and extract information to answer user queries."
    
    # 工具参数定义（JSON Schema 格式，用于参数验证和 LLM 理解）
    parameters = {
        "type": "object",                      # 参数类型为对象
        "properties": {
            "query": {
                "type": "string",              # query 是字符串类型
                "description": "The user's question or information need"  # 参数描述
            },
        },
        "required": ["query"],                 # query 是必填参数
    }

    def __init__(self,
                 cfg: Optional[dict] = None,
                 function_list: Optional[List[Union[str, BaseTool]]] = None,
                 max_iterations: Optional[int] = None):
        """
        初始化文档查询 Agent
        
        Args:
            cfg: 配置字典（通常从配置文件加载）
            function_list: 可调用的工具列表（应包含 Search 和 Visit）
            max_iterations: 最大推理轮数（防止无限循环）
        """
        # 获取默认 LLM 客户端（用于调用大模型）
        self.llm = get_default_llm_client()
        
        # 获取最大上下文 token 数（用于监控 token 使用）
        self.max_context_tokens = self.llm.config.max_prompt_tokens

        # 初始化工具列表
        # 如果未指定，默认使用 ["search", "visit"]
        function_list = function_list or ["search", "visit"]
        
        # 将工具名称转换为工具实例（从 TOOL_MAP 中查找）
        self.tools = [
            TOOL_MAP[name] if isinstance(name, str) else name
            for name in function_list
        ]

        # 设置最大推理轮数（使用默认值或传入值）
        self.max_iterations = max_iterations or QueryConfig.DEFAULT_MAX_ITERATIONS

        # 记录初始化日志
        self._log_initialization()

    def _log_initialization(self) -> None:
        """记录初始化详细信息到日志"""
        message = (
            "Initialized AgenticDocumentQuery:\n"
            f"  {self.max_context_tokens=}\n"      # 最大上下文 token 数
            f"  {self.max_iterations=}\n"          # 最大推理轮数
            f"  self.tools={[tool.name for tool in self.tools]}\n"  # 工具名称列表
        )
        logger.info(message)

    def generate_tool_description(self, tool_class: BaseTool) -> Dict[str, Any]:
        """
        从 BaseTool 类生成标准化的工具描述字典
        
        Args:
            tool_class: BaseTool 的实例或类（包含 name, description, parameters）

        Returns:
            格式为 {"type": "function", "function": {...}} 的字典
        """
        return {
            "type": "function",                  # 类型为函数
            "function": {
                "name": tool_class.name,         # 工具名称
                "description": tool_class.description,  # 工具描述
                "parameters": tool_class.parameters     # 参数定义（JSON Schema）
            }
        }

    def format_tools_for_prompt(self, tools: List[BaseTool], format_type: str = "xml") -> str:
        """
        将多个工具格式化为 prompt 可用的字符串
        
        Args:
            tools: BaseTool 实例或类的列表
            format_type: 输出格式 - "xml", "json", 或 "json_lines"

        Returns:
            格式化后的字符串，可插入到 prompt 中
        """
        # 为每个工具生成描述字典
        tool_descriptions = [
            self.generate_tool_description(tool) 
            for tool in tools
        ]

        # 根据指定格式输出
        if format_type == "xml":
            # XML 格式：每个工具占一行
            tools_json = "\n".join(
                json.dumps(desc, ensure_ascii=False) 
                for desc in tool_descriptions
            )
            return f"<tools>\n{tools_json}\n</tools>"

        elif format_type == "json":
            # 单个 JSON 数组
            return json.dumps(tool_descriptions, indent=2, ensure_ascii=False)

        elif format_type == "json_lines":
            # 每行一个 JSON 对象（无包装）
            return "\n".join(
                json.dumps(desc, ensure_ascii=False) 
                for desc in tool_descriptions
            )

        else:
            # 未知格式抛出异常
            raise ValueError(
                f"Unknown format_type: {format_type}. "
                f"Must be 'xml', 'json', or 'json_lines'"
            )

    def _run(self, query: str) -> str:
        """
        执行回答查询的主 ReAct 循环

        Args:
            query: 用户查询字符串

        Returns:
            带引用来源的最终答案
        """
        # 记录查询开始日志
        logger.info(f"{'='*80}")
        logger.info(f"Query: {query}")
        logger.info(f"{'='*80}")

        # 保存用户 prompt（供后续使用）
        self.user_prompt = query
        
        # 格式化可用工具列表（用于 prompt）
        tools_section = self.format_tools_for_prompt(self.tools)
        
        # 获取当前日期
        current_date = today_date()

        # 初始化进度追踪状态
        progress_state = {
            "documents_found": [],              # 已发现的文档列表
            "documents_visited": [],            # 已访问的文档列表
            "key_findings": [],                 # 关键发现列表
            "gaps": ["Initial query - need to search for relevant documents"]  # 待解决的问题
        }

        # 初始化轮数计数器
        round_num = 0
        
        # 初始化结果变量
        result = None
        
        # 工具调用历史列表（存储摘要）
        tool_call_history = []
        
        # 上一次工具调用结果（初始值）
        tool_call_result = "No previous tool calls yet. Start by searching for relevant documents."

        # ==================== ReAct 主循环 ====================
        while round_num < self.max_iterations:
            # 轮数加 1
            round_num += 1

            # 格式化工具调用历史为可读字符串
            history_str = "\n".join([
                f"Round {h['round']}: Called {h['tool']}({h['args']}) -> {h['summary']}"
                for h in tool_call_history
            ]) if tool_call_history else "No previous tool calls"

            # ==================== 构建 Prompt ====================
            prompt = SYSTEM_PROMPT.format(
                tools=tools_section,                                    # 可用工具列表
                progress_state=json.dumps(progress_state, ensure_ascii=False, indent=2),  # 当前进度
                query=query,                                            # 原始查询
                current_date=current_date,                              # 当前日期
                tool_call_history=history_str,                          # 工具调用历史
                previous_tool_call_result=tool_call_result              # 上一次工具结果
            )
            
            # 构建消息列表（OpenAI 格式）
            messages = [{"role": "user", "content": prompt}]

            # ==================== 调用 LLM ====================
            logger.info(f"\n{'='*40} Round {round_num} {'='*40}")
            response = self.llm.call(messages, caller_name="AgenticDocQuery")
            logger.info(f'LLM Response: {response}')

            # 移除思考标签（如 <think>...</think>）
            response = remove_think_tag(response)

            # ==================== 解析 LLM 响应 ====================
            json_data = parse_json_response(response)
            
            # 如果解析失败，记录错误并继续下一轮
            if not json_data:
                error_msg = "Invalid LLM json response, retrying..."
                logger.warning(error_msg)
                
                # 添加错误记录到历史
                tool_call_history.append({
                    "round": round_num,
                    "tool": "ERROR",
                    "args": {},
                    "summary": error_msg
                })
                continue

            # ==================== 更新进度状态 ====================
            # 如果 LLM 返回了进度信息，更新它
            if "progress" in json_data:
                progress_state = json_data["progress"]

            # ==================== 检查下一步行动 ====================
            next_tool_call = json_data.get("next_function")
            
            if next_tool_call:
                # ==================== 需要调用工具 ====================
                tool_name = next_tool_call                     # 工具名称
                tool_args = json_data.get("arguments", {})     # 工具参数
                reasoning = json_data.get("reasoning", "")     # 推理说明

                # 记录日志
                logger.info(f"Next action: {tool_name}")
                logger.info(f"Arguments: {tool_args}")
                logger.info(f"Reasoning: {reasoning}")

                # ==================== 执行工具 ====================
                tool_call_result = self.custom_call_tool(tool_name, tool_args)
                logger.info(f"Tool result: {tool_call_result[:500]}...")  # 只记录前 500 字符

                # ==================== 摘要工具结果 ====================
                tool_summary = self._summarize_tool_result(tool_call_result, tool_name)

                # ==================== 添加到历史记录 ====================
                tool_call_history.append({
                    "round": round_num,
                    "tool": tool_name,
                    "args": tool_args,
                    "summary": tool_summary
                })
            else:
                # ==================== 推理完成，生成最终答案 ====================
                final_answer = json_data.get("final_answer", "")  # 最终答案文本
                sources = json_data.get("sources", [])            # 引用来源列表

                # 记录完成日志
                logger.info(f"Query completed in {round_num} rounds")
                logger.info(f"Final answer: {final_answer}")
                logger.info(f"Sources: {sources}")

                # 格式化最终响应
                result = self._format_final_response(query, final_answer, sources)
                
                # 退出循环
                break

            # ==================== Token 使用监控 ====================
            prompt_tokens = count_tokens([{"role": "user", "content": prompt}])
            logger.info(f"Prompt tokens: {prompt_tokens}/{self.max_context_tokens}")

            # 检查是否接近 token 上限
            if prompt_tokens > self.max_context_tokens * QueryConfig.MAX_CONTEXT_RATIO:
                logger.warning(
                    f"Approaching token limit: {prompt_tokens}/{self.max_context_tokens}"
                )
                # 压缩历史记录以节省 token
                tool_call_history = self._compress_history(tool_call_history)

        # ==================== 循环结束处理 ====================
        # 如果 result 仍为 None，说明达到最大轮数仍未完成
        if result is None:
            result = self._format_timeout_response(query, round_num, progress_state)
            logger.warning(
                f"Max iterations ({self.max_iterations}) reached without completing the query"
            )

        return result

    def _format_final_response(self, query: str, final_answer: str, sources: List[Dict]) -> str:
        """
        格式化最终响应（包含答案和引用来源）

        Args:
            query: 原始查询
            final_answer: 答案文本
            sources: 引用来源列表

        Returns:
            格式化后的 JSON 字符串
        """
        response = {
            "query": query,              # 原始查询
            "answer": final_answer,      # 生成的答案
            "sources": sources,          # 引用来源
            "source_count": len(sources) # 来源数量
        }

        # 返回格式化的 JSON 字符串
        return json.dumps(response, indent=2, ensure_ascii=False)

    def _format_timeout_response(self, query: str, rounds: int, progress_state: dict) -> str:
        """
        格式化达到最大轮数时的超时响应

        Args:
            query: 原始查询
            rounds: 完成的轮数
            progress_state: 当前进度状态

        Returns:
            格式化后的超时响应 JSON 字符串
        """
        response = {
            "query": query,                          # 原始查询
            "status": "incomplete",                  # 状态：未完成
            "message": f"Maximum iterations ({self.max_iterations}) reached",  # 消息
            "rounds_completed": rounds,              # 完成的轮数
            "progress": progress_state,              # 进度状态
            "partial_findings": progress_state.get("key_findings", [])  # 部分发现
        }

        return json.dumps(response, indent=2, ensure_ascii=False)

    def _summarize_tool_result(self, tool_result: Any, tool_name: str) -> str:
        """
        为历史记录创建工具结果的简明摘要

        Args:
            tool_result: 工具执行的完整结果
            tool_name: 调用的工具名称

        Returns:
            简明摘要字符串
        """
        try:
            # 根据结果类型生成不同摘要
            if isinstance(tool_result, dict):
                # 搜索结果：统计文档数量
                if "documents" in tool_result:
                    doc_count = len(tool_result["documents"])
                    return f"Found {doc_count} documents"
                elif "results" in tool_result:
                    result_count = len(tool_result["results"])
                    return f"Found {result_count} results"
                # 访问结果：统计内容长度
                elif "content" in tool_result:
                    content_len = len(str(tool_result["content"]))
                    return f"Retrieved document content ({content_len} chars)"
                # 其他字典结果：列出前 5 个键
                keys = list(tool_result.keys())
                return f"Returned dict with keys: {keys[:5]}" + ("..." if len(keys) > 5 else "")
            
            elif isinstance(tool_result, list):
                # 列表结果：统计元素数量
                return f"Returned list with {len(tool_result)} items"
            
            elif isinstance(tool_result, str):
                # 字符串结果：截断长文本
                if tool_result.startswith("[") and "]" in tool_result:
                    # 可能是格式化的工具响应
                    lines = tool_result.split('\n')
                    return lines[0] if lines else tool_result[:100]
                return tool_result[:200] + ("..." if len(tool_result) > 200 else "")
            
            else:
                # 其他类型：返回类型名称
                return f"Returned {type(tool_result).__name__}"
        
        except Exception as e:
            # 摘要失败时返回错误信息
            logger.error(f"Error summarizing tool result: {e}")
            return f"Result summary error: {str(e)}"

    def _compress_history(self, history: List[Dict]) -> List[Dict]:
        """
        压缩历史记录：只保留最近的调用并移除完整结果

        Args:
            history: 工具调用历史条目列表

        Returns:
            压缩后的历史列表
        """
        # 只保留最近 N 条记录
        compressed = history[-QueryConfig.MAX_HISTORY_ENTRIES:]

        # 确保摘要简洁（超过 200 字符则截断）
        for entry in compressed:
            if "summary" in entry and len(entry["summary"]) > 200:
                entry["summary"] = entry["summary"][:200] + "..."

        logger.info(
            f"Compressed history from {len(history)} to {len(compressed)} entries"
        )
        return compressed

    def custom_call_tool(self, tool_name: str, tool_args: dict, **kwargs) -> str:
        """
        执行特定工具

        Args:
            tool_name: 要执行的工具名称
            tool_args: 传递给工具的参数
            **kwargs: 额外的关键字参数

        Returns:
            工具执行结果字符串
        """
        # 检查工具是否存在
        if tool_name not in TOOL_MAP:
            return f"Error: Tool '{tool_name}' not found in available tools"

        try:
            # ==================== 特殊工具处理 ====================
            
            # Python 解释器工具
            if "python" in tool_name.lower():
                tool_args["params"] = tool_args
                result = TOOL_MAP['PythonInterpreter'].call(tool_args)

            # 文件解析工具
            elif tool_name == "parse_file":
                params = {"files": tool_args.get("files", [])}
                raw_result = asyncio.run(
                    TOOL_MAP[tool_name].call(
                        params, 
                        file_root_path="./eval_data/file_corpus"
                    )
                )
                result = str(raw_result) if not isinstance(raw_result, str) else raw_result

            # 其他工具（search, visit 等）
            else:
                tool_args["params"] = tool_args
                result = TOOL_MAP[tool_name].call(tool_args, **kwargs)

            return result

        except Exception as e:
            # 工具执行失败时返回错误信息
            error_msg = f"Error executing tool '{tool_name}': {str(e)}"
            logger.error(error_msg, exc_info=True)
            return error_msg

    def _parse_params(self, params: Union[str, dict]) -> str:
        """
        解析和验证输入参数

        Args:
            params: 输入参数（字符串或字典）

        Returns:
            查询字符串

        Raises:
            ValueError: 如果参数无效
        """
        try:
            # 转换为字典
            params_dict = self._parse_params_to_dict(params)
            
            # 验证并提取 query
            query = self._validate_query(params_dict)
            return query

        except ValueError:
            # ValueError 直接抛出
            raise
        except Exception as e:
            # 其他异常记录日志后抛出
            logger.error(f"Unexpected error parsing parameters: {e}", exc_info=True)
            raise ValueError(f"Unexpected error: {str(e)}")

    def _parse_params_to_dict(self, params: Union[str, dict]) -> dict:
        """将参数转换为字典格式"""
        # 如果是字符串，尝试解析为 JSON
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON format: {str(e)}")

        # 验证是否为字典
        if not isinstance(params, dict):
            raise ValueError("Parameters must be a JSON object or dictionary")

        return params

    def _validate_query(self, params: dict) -> str:
        """验证并提取 query 参数"""
        # 提取 query 并去除空白
        query = params.get("query", "").strip()
        
        # 检查是否为空
        if not query:
            raise ValueError("'query' parameter is required and cannot be empty")
        
        return query

    def call(self, params: Union[str, dict], **kwargs) -> str:
        """
        工具的主入口点

        Args:
            params: 包含'query'的字典或 JSON 字符串
            **kwargs: 额外的关键字参数

        Returns:
            带引用来源的答案（格式化字符串）
        """
        # 解析参数
        try:
            query = self._parse_params(params)
        except ValueError as e:
            return f"[AgenticDocumentQuery] Error: {e}"

        # 执行查询
        return self._run(query)


# =============================================================================
# 主函数（测试用）
# =============================================================================
def main():
    """使用示例查询测试 AgenticDocumentQuery Agent"""

    # 初始化 Agent（配置 search 和 visit 工具）
    agent = AgenticDocumentQuery(
        function_list=["search", "visit"],
        max_iterations=15  # 最大 15 轮推理
    )

    # 测试用例列表
    test_cases = [
        {
            "query": "How do KV cache compression techniques like R-KV and ShadowKV complement the reasoning capabilities of models like Kimi k1.5, and what are the combined benefits for long-context reasoning tasks?",
        }
        # 更多测试用例（已注释）
        # {
        #     "query": "Why do assistants perform worse in tasks when conversing with User LMs?",
        # },
        # {
        #     "query": "What is shadow KV and how does it work?",
        # },
    ]

    # 记录测试开始日志
    logger.info("=" * 80)
    logger.info("Testing AgenticDocumentQuery Agent")
    logger.info("=" * 80)

    # 遍历测试用例
    for i, params in enumerate(test_cases, 1):
        logger.info(f"\n{'='*80}")
        logger.info(f"Test Case {i}/{len(test_cases)}")
        logger.info(f"{'='*80}")
        logger.info(f"Query: {params['query']}")

        try:
            # 执行查询
            result = agent.call(params)
            logger.info(f"\n{'='*40} RESULT {'='*40}")

            # 尝试解析并美化输出
            try:
                result_dict = json.loads(result)
                logger.info(json.dumps(result_dict, indent=2, ensure_ascii=False))
            except:
                logger.info(result)

        except Exception as e:
            # 记录错误日志
            logger.error(f"Error in test case {i}: {e}", exc_info=True)

        logger.info(f"{'='*80}\n")

        # 测试用例之间添加延迟（避免速率限制）
        if i < len(test_cases):
            time.sleep(2)


# =============================================================================
# 程序入口
# =============================================================================
if __name__ == "__main__":
    main()
