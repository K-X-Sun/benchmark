
import os
import json
import json5
import time
import asyncio
import datetime

from dataclasses import dataclass, asdict
from typing import Dict, Iterator, List, Literal, Optional, Tuple, Union, Any

from qwen_agent.tools.base import BaseTool, register_tool
from qwen_agent.agents.fncall_agent import FnCallAgent

from deepresearch.utilities.logs import get_logger
from deepresearch.inference.prompt import SYSTEM_PROMPT
from deepresearch.utilities.llm import get_default_llm_client, remove_think_tag, count_tokens, parse_json_response
from deepresearch.agentic_doc_search.tool_search import Search
from deepresearch.agentic_doc_search.tool_visit import Visit


logger = get_logger(__file__)

# Constants
class QueryConfig:
    """Configuration constants for query operations."""
    DEFAULT_MAX_ITERATIONS = 10
    MAX_CONTEXT_RATIO = 0.9  # Use 90% of max tokens before compression
    MAX_HISTORY_ENTRIES = 5  # Keep last N entries when compressing

@dataclass
class DocumentReference:
    """Represents a document reference with path and title."""
    title: str
    path: str
    relevance: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        result = asdict(self)
        if self.relevance is not None:
            result['relevance'] = round(self.relevance, 4)
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DocumentReference":
        """Create DocumentReference from dictionary."""
        return cls(
            title=data.get("title", ""),
            path=data.get("path", ""),
            relevance=float(data.get("relevance")) if data.get("relevance") is not None else None
        )


TOOL_CLASS = [
    Search(),
    Visit()
]
TOOL_MAP = {tool.name: tool for tool in TOOL_CLASS}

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
  "arguments": {{"query": "...", "path": "..."}},
  "reasoning": "Explain what you learned and why you need this next step",
  "progress": {{
    "documents_found": ["doc1.pdf", "doc2.pdf"],
    "documents_visited": ["doc1.pdf"],
    "key_findings": ["Finding 1 from doc1.pdf", "Finding 2 from doc1.pdf"],
    "gaps": ["Need to verify X from doc2.pdf", "Need to find info about Y"]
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
    {{"title": "Document 1", "path": "/path/to/doc1.pdf", "key_info": "What was learned"}},
    {{"title": "Document 2", "path": "/path/to/doc2.pdf", "key_info": "What was learned"}}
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
   - If you need to read a specific document: use 'visit' with the document path
   - If you have sufficient information: provide 'final_answer'

4. **Provide Reasoning**: Explain your decision-making process

Provide your output:"""


def today_date():
    return datetime.date.today().strftime("%Y-%m-%d")

class AgenticDocumentQuery(FnCallAgent):
    """
    Document Query and Answering agent that uses search and visit tools
    to find and analyze information from documents.
    Implements an agentic ReAct-style loop for multi-step reasoning.
    """
    name = "AgenticDocumentQuery"
    description = "Search for relevant documents and extract information to answer user queries."
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The user's question or information need"
            },
        },
        "required": ["query"],
    }

    def __init__(self,
                 cfg: Optional[dict] = None,
                 function_list: Optional[List[Union[str, BaseTool]]] = None,
                 max_iterations: Optional[int] = None):
        """
        Initialize the Document Query agent with configuration and tools.

        Args:
            cfg: Configuration dictionary
            function_list: List of tool names/instances (should include Search and Visit)
            max_iterations: Maximum number of reasoning iterations
        """
        self.llm = get_default_llm_client()
        self.max_context_tokens = self.llm.config.max_prompt_tokens

        # Initialize tools from function_list
        function_list = function_list or ["search", "visit"]
        self.tools = [TOOL_MAP[name] if isinstance(name, str) else name
                      for name in function_list]

        self.max_iterations = max_iterations or QueryConfig.DEFAULT_MAX_ITERATIONS

        # Log configuration
        self._log_initialization()

    def _log_initialization(self) -> None:
        """Log initialization details."""
        logger.info("Initialized AgenticDocumentQuery:")
        logger.info(f"  max_context_tokens={self.max_context_tokens}")
        logger.info(f"  max_iterations={self.max_iterations}")
        logger.info(f"  tools={[tool.name for tool in self.tools]}")

    def generate_tool_description(self, tool_class: BaseTool) -> Dict[str, Any]:
        """
        Generate a standardized tool description dictionary from a BaseTool class.

        Args:
            tool_class: An instance or class of BaseTool with name, description, and parameters

        Returns:
            Dictionary in the format: {"type": "function", "function": {...}}
        """
        return {
            "type": "function",
            "function": {
                "name": tool_class.name,
                "description": tool_class.description,
                "parameters": tool_class.parameters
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
        tool_descriptions = [self.generate_tool_description(tool) for tool in tools]

        if format_type == "xml":
            # XML format with each tool on a new line
            tools_json = "\n".join(json.dumps(desc, ensure_ascii=False) for desc in tool_descriptions)
            return f"<tools>\n{tools_json}\n</tools>"

        elif format_type == "json":
            # Single JSON array
            return json.dumps(tool_descriptions, indent=2, ensure_ascii=False)

        elif format_type == "json_lines":
            # One JSON object per line (no wrapping)
            return "\n".join(json.dumps(desc, ensure_ascii=False) for desc in tool_descriptions)

        else:
            raise ValueError(f"Unknown format_type: {format_type}. Must be 'xml', 'json', or 'json_lines'")

    def _run(self, query: str) -> str:
        """
        Execute the main ReAct loop for answering the query.

        Args:
            query: User query string

        Returns:
            Final answer with sources
        """
        logger.info(f"{'='*80}")
        logger.info(f"Query: {query}")
        logger.info(f"{'='*80}")

        self.user_prompt = query
        tools_section = self.format_tools_for_prompt(self.tools)
        current_date = today_date()

        # Initialize progress tracking
        progress_state = {
            "documents_found": [],
            "documents_visited": [],
            "key_findings": [],
            "gaps": ["Initial query - need to search for relevant documents"]
        }

        round_num = 0
        result = None
        tool_call_history = []  # Store summarized tool calls
        tool_call_result = "No previous tool calls yet. Start by searching for relevant documents."

        while round_num < self.max_iterations:
            round_num += 1

            # Format tool call history as a readable string
            history_str = "\n".join([
                f"Round {h['round']}: Called {h['tool']}({h['args']}) -> {h['summary']}"
                for h in tool_call_history
            ]) if tool_call_history else "No previous tool calls"

            # Construct prompt with current context
            prompt = SYSTEM_PROMPT.format(
                tools=tools_section,
                progress_state=json.dumps(progress_state, ensure_ascii=False, indent=2),
                query=query,
                current_date=current_date,
                tool_call_history=history_str,
                previous_tool_call_result=tool_call_result
            )
            messages = [{"role": "user", "content": prompt}]

            # Call LLM
            logger.info(f"\n{'='*40} Round {round_num} {'='*40}")
            response = self.llm.call(messages, caller_name="AgenticDocQuery")
            logger.info(f'LLM Response: {response}')

            response = remove_think_tag(response)

            # Parse LLM response
            json_data = parse_json_response(response)
            if not json_data:
                error_msg = "Invalid LLM json response, retrying..."
                logger.warning(error_msg)
                # Add error to history
                tool_call_history.append({
                    "round": round_num,
                    "tool": "ERROR",
                    "args": {},
                    "summary": error_msg
                })
                continue

            # Update progress state if provided
            if "progress" in json_data:
                progress_state = json_data["progress"]

            # Check for next tool call
            next_tool_call = json_data.get("next_function")
            if next_tool_call:
                tool_name = next_tool_call
                tool_args = json_data.get("arguments", {})
                reasoning = json_data.get("reasoning", "")

                logger.info(f"Next action: {tool_name}")
                logger.info(f"Arguments: {tool_args}")
                logger.info(f"Reasoning: {reasoning}")

                # Execute tool
                tool_call_result = self.custom_call_tool(tool_name, tool_args)
                logger.info(f"Tool result: {tool_call_result[:500]}...")  # Log first 500 chars

                # Summarize tool result for history
                tool_summary = self._summarize_tool_result(tool_call_result, tool_name)

                # Add to history
                tool_call_history.append({
                    "round": round_num,
                    "tool": tool_name,
                    "args": tool_args,
                    "summary": tool_summary
                })
            else:
                # Termination condition reached
                final_answer = json_data.get("final_answer", "")
                sources = json_data.get("sources", [])

                logger.info(f"Query completed in {round_num} rounds")
                logger.info(f"Final answer: {final_answer}")
                logger.info(f"Sources: {sources}")

                result = self._format_final_response(query, final_answer, sources)
                break

            # Monitor token usage
            prompt_tokens = count_tokens([{"role": "user", "content": prompt}])
            logger.info(f"Prompt tokens: {prompt_tokens}/{self.max_context_tokens}")

            # Check if approaching token limit
            if prompt_tokens > self.max_context_tokens * QueryConfig.MAX_CONTEXT_RATIO:
                logger.warning(f"Approaching token limit: {prompt_tokens}/{self.max_context_tokens}")
                # Compress history to save tokens
                tool_call_history = self._compress_history(tool_call_history)

        if result is None:
            result = self._format_timeout_response(query, round_num, progress_state)
            logger.warning(f"Max iterations ({self.max_iterations}) reached without completing the query")

        return result

    def _format_final_response(self, query: str, final_answer: str, sources: List[Dict]) -> str:
        """
        Format the final response with answer and sources.

        Args:
            query: Original query
            final_answer: The answer text
            sources: List of source documents

        Returns:
            Formatted response string
        """
        response = {
            "query": query,
            "answer": final_answer,
            "sources": sources,
            "source_count": len(sources)
        }

        return json.dumps(response, indent=2, ensure_ascii=False)

    def _format_timeout_response(self, query: str, rounds: int, progress_state: dict) -> str:
        """
        Format response when max iterations are reached.

        Args:
            query: Original query
            rounds: Number of rounds completed
            progress_state: Current progress state

        Returns:
            Formatted timeout response
        """
        response = {
            "query": query,
            "status": "incomplete",
            "message": f"Maximum iterations ({self.max_iterations}) reached",
            "rounds_completed": rounds,
            "progress": progress_state,
            "partial_findings": progress_state.get("key_findings", [])
        }

        return json.dumps(response, indent=2, ensure_ascii=False)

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
                # For search results
                if "documents" in tool_result:
                    doc_count = len(tool_result["documents"])
                    return f"Found {doc_count} documents"
                elif "results" in tool_result:
                    result_count = len(tool_result["results"])
                    return f"Found {result_count} results"
                # For visit results
                elif "content" in tool_result:
                    content_len = len(str(tool_result["content"]))
                    return f"Retrieved document content ({content_len} chars)"
                # For other dict results
                keys = list(tool_result.keys())
                return f"Returned dict with keys: {keys[:5]}" + ("..." if len(keys) > 5 else "")
            elif isinstance(tool_result, list):
                return f"Returned list with {len(tool_result)} items"
            elif isinstance(tool_result, str):
                # Truncate long strings
                if tool_result.startswith("[") and "]" in tool_result:
                    # Likely a formatted tool response
                    lines = tool_result.split('\n')
                    return lines[0] if lines else tool_result[:100]
                return tool_result[:200] + ("..." if len(tool_result) > 200 else "")
            else:
                return f"Returned {type(tool_result).__name__}"
        except Exception as e:
            logger.error(f"Error summarizing tool result: {e}")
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
        compressed = history[-QueryConfig.MAX_HISTORY_ENTRIES:]

        # Ensure summaries are concise
        for entry in compressed:
            if "summary" in entry and len(entry["summary"]) > 200:
                entry["summary"] = entry["summary"][:200] + "..."

        logger.info(f"Compressed history from {len(history)} to {len(compressed)} entries")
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

    def _parse_params(self, params: Union[str, dict]) -> str:
        """
        Parse and validate input parameters.

        Args:
            params: Input parameters as string or dict

        Returns:
            Query string

        Raises:
            ValueError: If parameters are invalid
        """
        try:
            params_dict = self._parse_params_to_dict(params)
            query = self._validate_query(params_dict)
            return query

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

    def call(self, params: Union[str, dict], **kwargs) -> str:
        """
        Main entry point for the tool.

        Args:
            params: Dictionary or JSON string containing 'query'
            **kwargs: Additional keyword arguments

        Returns:
            Answer with sources as formatted string
        """
        # Parse parameters
        try:
            query = self._parse_params(params)
        except ValueError as e:
            return f"[AgenticDocumentQuery] Error: {e}"

        return self._run(query)


def main():
    """Test the AgenticDocumentQuery agent with sample queries."""

    # Initialize agent with search and visit tools
    agent = AgenticDocumentQuery(
        function_list=["search", "visit"],
        max_iterations=15
    )

    # Test cases
    test_cases = [
        {
            "query": "How do KV cache compression techniques like R-KV and ShadowKV complement the reasoning capabilities of models like Kimi k1.5, and what are the combined benefits for long-context reasoning tasks?",
        },
        {
            "query": "Why do assistants perform worse in tasks when conversing with User LMs?",
        },
        {
            "query": "What is shadow KV and how does it work?",
        },
        {
            "query": "Explain the R-KV mechanism in detail",
        },
        {
            "query": "How does the transformer attention mechanism work?",
        },
        {
            "query": "Compare the performance metrics of different KV cache optimization techniques",
        }
    ]

    logger.info("=" * 80)
    logger.info("Testing AgenticDocumentQuery Agent")
    logger.info("=" * 80)

    for i, params in enumerate(test_cases, 1):
        logger.info(f"\n{'='*80}")
        logger.info(f"Test Case {i}/{len(test_cases)}")
        logger.info(f"{'='*80}")
        logger.info(f"Query: {params['query']}")

        try:
            result = agent.call(params)
            logger.info(f"\n{'='*40} RESULT {'='*40}")

            # Pretty print the result
            try:
                result_dict = json.loads(result)
                logger.info(json.dumps(result_dict, indent=2, ensure_ascii=False))
            except:
                logger.info(result)

        except Exception as e:
            logger.error(f"Error in test case {i}: {e}", exc_info=True)

        logger.info(f"{'='*80}\n")

        # Add delay between test cases to avoid rate limiting
        if i < len(test_cases):
            time.sleep(2)


if __name__ == "__main__":
    main()
