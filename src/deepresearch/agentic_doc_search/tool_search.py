import os
import json
import json5
import time
import asyncio 
import datetime

from deepresearch.utilities.utils import load_env
# 加载环境变量
load_env()
from dataclasses import dataclass, asdict
from typing import Dict, Iterator, List, Literal, Optional, Tuple, Union, Any

from qwen_agent.tools.base import BaseTool, register_tool
from qwen_agent.agents.fncall_agent import FnCallAgent

from deepresearch.utilities.logs import get_logger
from deepresearch.inference.prompt import SYSTEM_PROMPT
from deepresearch.utilities.llm import get_default_llm_client, remove_think_tag, count_tokens, parse_json_response
from deepresearch.agentic_doc_search.tool_search_by_index import SearchDocByIndex
from deepresearch.agentic_doc_search.tool_search_by_embedding import SearchDocByEmbed
from deepresearch.agentic_doc_search.tool_search_by_bm25 import SearchDocByBM25


logger = get_logger(__file__)

# Constants
class SearchConfig:
    """Configuration constants for search operations."""
    DEFAULT_TOP_K = 10
    MIN_TOP_K = 1
    MAX_TOP_K = 20

@dataclass
class SearchResult:
    """Represents a single search result."""
    title: str
    relevance: float
    path: str
    document_id: str = ""  # Added for visit tool compatibility

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation with rounded score."""
        result = asdict(self)
        result['relevance'] = round(self.relevance, 4)
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SearchResult":
        """Create SearchResult from dictionary."""
        return cls(
            title=data.get("title", ""),
            relevance=float(data.get("relevance", 0.0)),
            path=data.get("path", ""),
            document_id=data.get("document_id", "")
        )


TOOL_CLASS = [
    SearchDocByIndex(),
    SearchDocByEmbed(),
    SearchDocByBM25()
]
TOOL_MAP = {tool.name: tool for tool in TOOL_CLASS}

SYSTEM_PROMPT = """## Task
You are a deep document search assistant that conducts thorough, multi-source document retrieval.

## Knowledge Rules
- Treat internal knowledge as UNAVAILABLE and UNRELIABLE
- NEVER assume the existence, relationship, or validity of any document, term, or concept
- MUST use search tools to search for ANY document information before answering
- If tools unavailable, state: "I cannot answer without using document search tools."

## Available Tools
{tools}

## Tool Selection Guidelines
Make EXACTLY ONE tool call per response.

Balance these factors when choosing tools:
- **Query complexity** - Match tool capability to question difficulty
- **Corpus scope** - Consider dataset size and breadth
- **Speed vs depth tradeoff** - Weigh thoroughness against response time
- **Progressive refinement** - Consider iterative search strategies when beneficial

Choose the most appropriate tool for the situation and explain your reasoning if helpful to the user.

## Result Consolidation Policy
- FIRST, analyze the previous tool call result and extract relevant documents
- THEN, merge these new documents with existing intermediate results
- Eliminate duplicate documents (same path/title)
- Merge information about the same document from different searches
- Update relevance scores based on cumulative evidence across all searches
- Remove results that no longer seem relevant given new findings
- Organize results by relevance and coherence with the original query
- Keep track of which searches contributed to finding each document

## Output Format

### Continue Research (if current results incomplete):
```json
{{
  "next_function": "function_name",
  "arguments": {{"query": "search query"}},
  "reasoning": "Explain your consolidation decisions and next steps",
  "intermediate_results": [
    {{
      "title": "document title",
      "relevance": 0.95,
      "path": "/path/to/file",
      "document_id": "7"
    }}
  ],
}}
```

### Stop Research (if results sufficient):
```json
{{
  "next_function": null,
  "arguments": null,
  "final_results": [
    {{
      "title": "document title",
      "relevance": 0.95,
      "path": "/path/to/file",
      "document_id": "7"
    }}
  ]
}}
```

## Result Field Requirements
CRITICAL: Both "intermediate_results" and "final_results" MUST contain ONLY these fields per document:

"title": The document title (string)
"relevance": A relevance score between 0 and 1 (float)
"path": The file path (string) - for reference only
"document_id": The numeric document ID from search results (e.g., "7") - REQUIRED!

IMPORTANT:
- You MUST include the "document_id" field in EVERY document entry
- The "document_id" comes directly from the search tool results - COPY IT EXACTLY
- When calling the 'visit' tool, the "document_id" argument MUST be the numeric ID string (e.g., "7")
- NEVER construct your own document_id like "/documents/xxx.pdf" - always use the numeric ID from search results

Example of correct visit tool call:
{{
  "next_function": "visit",
  "arguments": {{"query": "your question", "document_id": "7"}}
}}

DO NOT include any additional fields such as snippets, summaries, descriptions, or metadata.

## Context
Original Query: {query}
Current Date: {current_date}

## Previous Tool Call Result (NEW - Process This First)
{previous_tool_call_result}

## Intermediate Results (Consolidate With Above)
{intermediate_result}

## Tool call history
{tool_call_history}

---

Instructions for this iteration:
1. Process New Results: Analyze the "Previous Tool Call Result" above and identify relevant documents
2. Consolidate: Merge new documents with existing "Intermediate Results"
   - Remove duplicates (same path/title)
   - For duplicates, keep the higher relevance score or update based on new context
   - Discard documents that are clearly irrelevant
3. Format Results: Ensure each document entry contains ONLY "title", "relevance", and "path" fields
4. Assess Coverage: Determine if the consolidated results sufficiently answer the original query
5. Decide Next Action:
   - If gaps remain: specify next search in "next_function" and include consolidated results in "intermediate_results"
   - If complete: set "next_function" to null and include final consolidated results in "final_results"
6. Provide Reasoning: Explain your consolidation decisions and next steps

Provide your output:"""


def today_date():
    return datetime.date.today().strftime("%Y-%m-%d")

@register_tool("search", allow_overwrite=True)  #将这个类注册为一个可用的工具，名称为 "search"；allow_overwrite=True 允许覆盖已存在的同名工具；这是一种插件注册机制，使工具可以被动态发现和调用

#多重继承：BaseTool：提供工具的基础功能和接口；FnCallAgent：提供函数调用代理能力，支持调用其他工具
class Search(BaseTool, FnCallAgent):
    """
    Search tool that uses available sub-tools to search and retrieve relevant documents.
    Implements an agentic ReAct-style loop for multi-step reasoning.
    """
    name = "search"
    description = "Use available tools to search relevant documents related to answer the query."
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "A detailed search query. Can be complex questions or multi-concept queries. "
                    "The LLM summaries can understand nuanced queries better. "
                    "Examples: 'revenue growth drivers in 2023', 'methodology for climate impact assessment', "
                    "'how does the proposed solution compare to existing approaches?'"
                ),
                "minLength": 1,
                "maxLength": 500
            },
        },
        "required": ["query"],
    }

    def __init__(self,
                 cfg: Optional[dict] = None,
                 function_list: Optional[List[Union[str, BaseTool]]] = None):
        """
        Initialize the Search tool with configuration and available sub-tools.

        Args:
            cfg: Configuration dictionary
            function_list: List of tool names/instances to make available for searching
        """
        super().__init__(cfg)
        self.llm = get_default_llm_client()
        self.max_context_tokens = self.llm.config.max_prompt_tokens  #限制最大的prompt tokens

        # Initialize tools from function_list
        self.tools = [TOOL_MAP[name] if isinstance(name, str) else name
                      for name in function_list] if function_list else list(TOOL_MAP.values())
        self.max_iterations = 3 * len(self.tools)

        # Log configuration
        self._log_initialization()

    def _log_initialization(self) -> None:
        """Log initialization details."""
        logger.info("Initialized Search:")
        logger.info(f"  {self.max_context_tokens=}")
        logger.info(f"  {self.max_iterations=}")
        logger.info(f"  {self.tools=}")



    #生成标准化工具描述的函数：将自定义的工具类转换为AI模型能够理解的标准函数描述格式。 输入BaseTool的实例或tool，输出标准化的描述字典（OpenAI Function Calling 标准，OPENAI API期望格式）
    def generate_tool_description(self, tool_class: BaseTool) -> Dict[str, Any]:
        """
        Generate a standardized tool description dictionary from a BaseTool class.

        Args:
            tool_class: An instance or class of BaseTool with name, description, and parameters

        Returns:
            Dictionary in the format: {"type": "function", "function": {...}}
        """
        return {
            "type": "function",  # 固定值，表示这是一个函数
            "function": {
                "name": tool_class.name,
                "description": tool_class.description,
                "parameters": tool_class.parameters # JSON Schema 格式的参数定义
            }
        }

    def format_tools_for_prompt(self, tools: List[BaseTool], format_type: str = "xml") -> str:
        """
        Format multiple tools into a prompt-ready string.

        Args:
            tools: List of BaseTool instances or classes
            format_type: Output format - "xml", "json", or "json_lines"

        Returns:
            Formatted string ready to be inserted into prompts
        """
        tool_descriptions = [self.generate_tool_description(tool) for tool in tools]  #调用 generate_tool_description 方法，将每个工具转换为标准格式

        if format_type == "xml":
            # XML format with each tool on a new line
            tools_json = "\n".join(json.dumps(desc, ensure_ascii=False) for desc in tool_descriptions)  #ensure_ascii=False保持中文字符不被转义
            return f"<tools>\n{tools_json}\n</tools>"

        elif format_type == "json":
            # Single JSON array
            return json.dumps(tool_descriptions, indent=2, ensure_ascii=False)  #美化JSON输出，提高可读性：indent=2

        elif format_type == "json_lines":
            # One JSON object per line (no wrapping)
            return "\n".join(json.dumps(desc, ensure_ascii=False) for desc in tool_descriptions)

        else:
            raise ValueError(f"Unknown format_type: {format_type}. Must be 'xml', 'json', or 'json_lines'")

    def _format_response(
        self,
        query: str,
        top_k: int,
        response: Union[List[SearchResult], str]
    ) -> str:
        """
        Format the search response.

        Args:
            query: Original search query
            top_k: Requested number of results
            response: Search results or error message

        Returns:
            Formatted response string
        """
        if isinstance(response, str):
            return response

        if isinstance(response, list):
            if not response:
                return "[Search] No documents found"

            formatted_results = json.dumps({
                "query": query,
                "top_k": top_k,
                "results_count": len(response),
                "documents": [result.to_dict() for result in response]
            }, indent=2, ensure_ascii=False)

            return f"[Search] Found {len(response)} relevant documents:\n{formatted_results}"

        return "[Search] Error: Unexpected response format"

    def _run(self, query: str, top_k=SearchConfig.DEFAULT_TOP_K) -> str:
        """
        Execute the main ReAct loop for answering the query.

        Args:
            query: User query string

        Returns:
            Final result from the agentic search process
        """
        logger.info(f"{'='*80}")
        logger.info(f"Question: {query}")
        logger.info(f"{'='*80}")

        self.user_prompt = query
        tools_section = self.format_tools_for_prompt(self.tools)
        current_date = today_date()

        intermediate_result = {}
        round_num = 0
        result = None
        tool_call_history = []  # Store summarized tool calls
        tool_call_result = ""

        while round_num < self.max_iterations:
            # Construct prompt with current context
            # Format tool call history as a readable string
            round_num += 1
            history_str = "\n".join([
                f"Round {h['round']}: Called {h['tool']}({h['args']}) -> {h['summary']}"
                for h in tool_call_history
            ]) if tool_call_history else "No previous tool calls"

            prompt = SYSTEM_PROMPT.format(
                tools=tools_section,
                intermediate_result=json.dumps(intermediate_result, ensure_ascii=False, indent=2),
                query=query,
                current_date=current_date,
                tool_call_history=history_str,
                previous_tool_call_result=tool_call_result
            )
            messages = [{"role": "user", "content": prompt}]

            # Call LLM
            response = self.llm.call(messages, caller_name="ReAct")
            logger.info(f'Round {round_num}: {response}')

            response = remove_think_tag(response)
            # Parse LLM response
            json_data = parse_json_response(response)
#           eg：json_data  #   {
                    #     "next_function": "search",
                    #     "arguments": {"query": "Python机器学习教程"},
                    #     "intermediate_results": {
                    #         "analysis": "用户想学习Python机器学习，需要搜索相关教程"
                    #     }
                    # }

            if not json_data:
                error_msg = "Invalid LLM json response, try again!"
                logger.warning(error_msg)
                # Add error to history
                tool_call_history.append({
                    "round": round_num,
                    "tool": "ERROR",
                    "args": {},
                    "summary": error_msg
                })
                continue

            # Check for next tool call
            next_tool_call = json_data.get("next_function")
            if next_tool_call:
                tool_name = next_tool_call
                tool_args = json_data.get("arguments", {})

                # Update intermediate_result from LLM's analysis
                if "intermediate_results" in json_data:
                    intermediate_result = json_data.get("intermediate_results", {})

                # Execute tool
                tool_call_result = self.custom_call_tool(tool_name, tool_args)

                # Summarize tool result for history (avoid storing full documents)
                tool_summary = self._summarize_tool_result(tool_call_result, tool_name)

                # Add to history
                tool_call_history.append({
                    "round": round_num,
                    "tool": tool_name,
                    "args": tool_args,
                    "summary": tool_summary
                })
            else:
                #没有下一个工具调用 推理完成
                response = []
                # Termination condition reached
                for document in json_data.get("final_results", []):
                    try:
                        result = SearchResult(
                            title=document.get("title", "Unkown"),
                            path=document.get("path", ""),
                            relevance=document.get("relevance", 0),
                            document_id=str(document.get("document_id", ""))  # Extract document_id
                        )
                        response.append(result)
                    except Exception as e:
                        logger.warning(f"Failed to process chunk: {e}")
                        continue

                response.sort(key=lambda x: x.relevance, reverse=True)
                if len(response) > top_k:
                    logger.info(f"Filter top {top_k} documents from {len(response)} results!")
                    response = response[:top_k]

                logger.info(f"Search completed in {round_num} rounds")
                result = self._format_response(query, top_k, response)
                break

            # Monitor token usage (estimate based on prompt length)
            prompt_tokens = count_tokens([{"role": "user", "content": prompt}])
            logger.info(f"Round: {round_num}, Prompt tokens: {prompt_tokens}")

            # Check if approaching token limit
            if prompt_tokens > self.max_context_tokens * 0.9:
                logger.warning(f"Approaching token limit: {prompt_tokens}/{self.max_context_tokens}")
                # Optionally: compress history to save tokens
                tool_call_history = self._compress_history(tool_call_history)

        if result is None:
            result = f"Max iterations ({self.max_iterations}) reached without completing the search"
            logger.warning()

        return result

    def _summarize_tool_result(self, tool_result: Any, tool_name: str) -> str:
        """
        Create a concise summary of tool results for history tracking.

        Args:
            tool_result: The full result from tool execution
            tool_name: Name of the tool that was called

        Returns:
            Concise summary string
        """
        try:
            if isinstance(tool_result, dict):
                # For document search results
                if "documents" in tool_result:
                    doc_count = len(tool_result["documents"])
                    return f"Found {doc_count} documents"
                # For other dict results
                keys = list(tool_result.keys())
                return f"Returned dict with keys: {keys[:5]}" + ("..." if len(keys) > 5 else "")
            elif isinstance(tool_result, list):
                return f"Returned list with {len(tool_result)} items"
            elif isinstance(tool_result, str):
                # Truncate long strings
                return tool_result[:200] + ("..." if len(tool_result) > 200 else "")
            else:
                return f"Returned {type(tool_result).__name__}"
        except Exception as e:
            return f"Result summary error: {str(e)}"

    def _compress_history(self, history: List[Dict]) -> List[Dict]:
        """
        Compress history by keeping only recent calls and removing full results.

        Args:
            history: List of tool call history entries

        Returns:
            Compressed history list
        """
        # Keep only last N entries
        MAX_HISTORY_ENTRIES = 5
        compressed = history[-MAX_HISTORY_ENTRIES:]

        # Remove full_result to save tokens, keep only summary
        for entry in compressed:
            entry.pop("full_result", None)

        return compressed

    def custom_call_tool(self, tool_name: str, tool_args: dict, **kwargs) -> str:
        """
        Execute a specific tool with given arguments.

        Args:
            tool_name: Name of the tool to execute
            tool_args: Arguments to pass to the tool
            **kwargs: Additional keyword arguments

        Returns:
            Tool execution result as string
        """
        if tool_name not in TOOL_MAP:
            return f"Error: Tool '{tool_name}' not found in available tools"

        try:
            # Handle Python Interpreter tool
            if "python" in tool_name.lower():
                tool_args["params"] = tool_args
                result = TOOL_MAP['PythonInterpreter'].call(tool_args)

            # Handle file parser tool
            elif tool_name == "parse_file":
                params = {"files": tool_args.get("files", [])}
                raw_result = asyncio.run(
                    TOOL_MAP[tool_name].call(params, file_root_path="./eval_data/file_corpus")
                )
                result = str(raw_result) if not isinstance(raw_result, str) else raw_result

            # Handle other tools
            else:
                tool_args["params"] = tool_args
                result = TOOL_MAP[tool_name].call(tool_args, **kwargs)

            return result

        except Exception as e:
            error_msg = f"Error executing tool '{tool_name}': {str(e)}"
            logger.error(error_msg, exc_info=True)
            return error_msg

    def _parse_params(
        self,
        params: Union[str, dict]
    ) -> Tuple[str, int]:
        """
        Parse and validate input parameters.

        Args:
            params: Input parameters as string or dict

        Returns:
            Tuple of (query, top_k, filter_papers)

        Raises:
            ValueError: If parameters are invalid
        """
        try:
            params_dict = self._parse_params_to_dict(params)

            query = self._validate_query(params_dict)
            top_k = self._validate_top_k(params_dict)

            return query, top_k

        except ValueError:
            raise
        except Exception as e:
            logger.error(f"Unexpected error parsing parameters: {e}", exc_info=True)
            raise ValueError(f"Unexpected error: {str(e)}")

    def _parse_params_to_dict(self, params: Union[str, dict]) -> dict:
        """Convert params to dictionary format."""
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON format: {str(e)}")

        if not isinstance(params, dict):
            raise ValueError("Parameters must be a JSON object or dictionary")

        return params

    def _validate_query(self, params: dict) -> str:
        """Validate and extract query parameter."""
        query = params.get("query", "").strip()
        if not query:
            raise ValueError("'query' parameter is required and cannot be empty")
        return query

    def _validate_top_k(self, params: dict) -> int:
        """Validate and extract top_k parameter."""
        try:
            top_k = int(params.get("top_k", SearchConfig.DEFAULT_TOP_K))
        except (ValueError, TypeError):
            raise ValueError("'top_k' must be an integer")

        if not (SearchConfig.MIN_TOP_K <= top_k <= SearchConfig.MAX_TOP_K):
            raise ValueError(
                f"'top_k' must be between {SearchConfig.MIN_TOP_K} "
                f"and {SearchConfig.MAX_TOP_K}"
            )

        return top_k

    def call(self, params: Union[str, dict]) -> str:
        """
        Main entry point for the tool.

        Args:
            params: Dictionary or JSON string containing 'query' and optional 'top_k'

        Returns:
            Search results as formatted string
        """
        # Parse parameters
        try:
            query, top_k = self._parse_params(params)
        except ValueError as e:
            return f"[Search] Error: {e}"
        if not isinstance(params, dict):
            return "[Search] Invalid request format: Input must be a JSON object containing 'query' field"

        return self._run(query, top_k)


def main():
    tool = Search(function_list=["search_doc_by_index", "search_doc_by_embed", "search_doc_by_bm25"])

   # Test cases
    test_cases = [
        {
            "query": "What is the brain-inspired modular architecture proposed for foundation agents, and how does it map to human cognitive functions?",
            # "top_k": 10
        }
        # {
        #     "query": "What's shadow KV?",
        #     "top_k": 3
        # },
        # {
        #     "query": "What's R-KV",
        #     "top_k": 5
        # },
        # {
        #     "query": "transformer attention mechanism",
        #     "top_k": 10
        # }
    ]

    logger.info("=" * 80)
    logger.info("Testing Search Agent")
    logger.info("=" * 80)

    for i, params in enumerate(test_cases, 1):
        logger.info(f"\n--- Test Case {i} ---")
        logger.info(f"Parameters: {params}")
        result = tool.call(params)
        logger.info(f"\nResult:\n{result}")
        logger.info("-" * 80)


if __name__ == "__main__":
    main()
