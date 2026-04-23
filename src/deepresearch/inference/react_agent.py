import json
import json5
import os
import time
import asyncio

from typing import Dict, Iterator, List, Literal, Optional, Tuple, Union
from qwen_agent.llm.schema import Message
from datetime import datetime
from qwen_agent.agents.fncall_agent import FnCallAgent
from qwen_agent.llm.schema import ASSISTANT, DEFAULT_SYSTEM_MESSAGE, Message
from qwen_agent.settings import MAX_LLM_CALL_PER_RUN
from qwen_agent.tools import BaseTool

from deepresearch.inference.prompt import *

from deepresearch.utilities.llm import count_tokens, get_default_llm_client
from deepresearch.utilities.logs import get_logger

from deepresearch.inference.tool_file import FileParser
from deepresearch.inference.tool_scholar import Scholar
from deepresearch.inference.tool_python import PythonInterpreter
from deepresearch.inference.tool_search import Search
from deepresearch.inference.tool_visit import Visit
from deepresearch.inference.tool_ask_document import AskDocuments


logger = get_logger(__file__)


OBS_START = '<tool_response>'
OBS_END = '\n</tool_response>'

MAX_LLM_CALL_PER_RUN = int(os.getenv('MAX_LLM_CALL_PER_RUN', 100))

TOOL_CLASS = [
    FileParser(),
    Scholar(),
    Visit(),
    Search(),
    PythonInterpreter(),
    AskDocuments()
]
TOOL_MAP = {tool.name: tool for tool in TOOL_CLASS}

import datetime

def today_date():
    return datetime.date.today().strftime("%Y-%m-%d")


from typing import Dict, Any, List
import json


class MultiTurnReactAgent(FnCallAgent):
    def __init__(self,
                 function_list: Optional[List[Union[str, Dict, BaseTool]]] = None):
        self.llm = get_default_llm_client()
        self.max_context_tokens = self.llm.config.max_prompt_tokens
        self.tools = [TOOL_MAP[name] for name in function_list]

    def sanity_check_output(self, content):
        return "<think>" in content and "</think>" in content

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
            raise ValueError(f"Unknown format_type: {format_type}")


    def build_system_prompt(self, tools: List[BaseTool], current_date: str, format_type: str = "xml") -> str:
        """
        Build a complete system prompt with tools section.

        Args:
            tools: List of BaseTool instances
            current_date: string of current date
            format_type: Format for tools section

        Returns:
            Complete system prompt string
        """
        tools_section = self.format_tools_for_prompt(tools, format_type)

        prompt = SYSTEM_PROMPT.format(tools=tools_section, current_date=current_date)
        return prompt

    def _run(self, data: str) -> List[List[Message]]:
        try:
            question = data['question']
        except:
            raw_msg = data['messages'][1]["content"]
            question = raw_msg.split("User:")[1].strip() if "User:" in raw_msg else raw_msg

        logger.info(f"{'='*80}")
        logger.info(f"Question: {question}")
        logger.info(f"{'='*80}")
        start_time = time.time()
        answer = data.get('answer', '')
        self.user_prompt = question
        system_prompt = self.build_system_prompt(self.tools, today_date())
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": question}]
        num_llm_calls_available = MAX_LLM_CALL_PER_RUN
        round = 0
        while num_llm_calls_available > 0:
            # Check whether time is reached
            if time.time() - start_time > 150 * 60:  # 150 minutes in seconds
                prediction = 'No answer found after 2h30mins'
                termination = 'No answer found after 2h30mins'
                result = {
                    "question": question,
                    "answer": answer,
                    "messages": messages,
                    "prediction": prediction,
                    "termination": termination
                }
                return result
            round += 1
            num_llm_calls_available -= 1
            content = self.llm.call(messages, caller_name="ReAct")
            logger.info(f'Round {round}: {content}')
            if '<tool_response>' in content:
                pos = content.find('<tool_response>')
                content = content[:pos]
            messages.append({"role": "assistant", "content": content.strip()})
            if '<tool_call>' in content and '</tool_call>' in content:
                tool_call = content.split('<tool_call>')[1].split('</tool_call>')[0]
                try:
                    if "python" in tool_call.lower():
                        try:
                            code_raw=content.split('<tool_call>')[1].split('</tool_call>')[0].split('<code>')[1].split('</code>')[0].strip()
                            result = TOOL_MAP['PythonInterpreter'].call(code_raw)
                        except:
                            result = "[Python Interpreter Error]: Formatting error."

                    else:
                        tool_call = json5.loads(tool_call)
                        tool_name = tool_call.get('name', '')
                        tool_args = tool_call.get('arguments', {})
                        result = self.custom_call_tool(tool_name, tool_args)

                except:
                    result = 'Error: Tool call is not a valid JSON. Tool call must contain a valid "name" and "arguments" field.'
                result = "<tool_response>\n" + str(result) + "\n</tool_response>"
                # logger.info(result)
                messages.append({"role": "user", "content": result})
            if '<answer>' in content and '</answer>' in content:
                termination = 'answer'
                break
            if num_llm_calls_available <= 0 and '<answer>' not in content:
                messages[-1]['content'] = 'Sorry, the number of llm calls exceeds the limit.'

            token_count = count_tokens(messages)
            logger.info(f"round: {round}, token count: {token_count}")

            if token_count > self.max_context_tokens:
                logger.info(f"Token quantity exceeds the limit: {token_count} > {self.max_context_tokens}")

                messages[-1]['content'] = "You have now reached the maximum context length you can handle. You should stop making tool calls and, based on all the information above, think again and provide what you consider the most likely answer in the following format:<think>your final thinking</think>\n<answer>your answer</answer>"
                content = self.llm.call(messages, caller_name="ReAct")
                messages.append({"role": "assistant", "content": content.strip()})
                if '<answer>' in content and '</answer>' in content:
                    prediction = messages[-1]['content'].split('<answer>')[1].split('</answer>')[0]
                    termination = 'generate an answer as token limit reached'
                else:
                    prediction = messages[-1]['content']
                    termination = 'format error: generate an answer as token limit reached'
                result = {
                    "question": question,
                    "answer": answer,
                    "messages": messages,
                    "prediction": prediction,
                    "termination": termination
                }
                return result

        if '<answer>' in messages[-1]['content']:
            prediction = messages[-1]['content'].rsplit('<answer>', 1)[1].split('</answer>')[0].strip()
            termination = 'answer'
        else:
            prediction = 'No answer found.'
            termination = 'answer not found'
            if num_llm_calls_available == 0:
                termination = 'exceed available llm calls'
        result = {
            "question": question,
            "answer": answer,
            "messages": messages,
            "prediction": prediction,
            "termination": termination
        }
        return result

    def custom_call_tool(self, tool_name: str, tool_args: dict, **kwargs):
        if tool_name in TOOL_MAP:
            tool_args["params"] = tool_args
            if "python" in tool_name.lower():
                result = TOOL_MAP['PythonInterpreter'].call(tool_args)
            elif tool_name == "parse_file":
                params = {"files": tool_args["files"]}

                raw_result = asyncio.run(TOOL_MAP[tool_name].call(params, file_root_path="./eval_data/file_corpus"))
                result = raw_result

                if not isinstance(raw_result, str):
                    result = str(raw_result)
            else:
                raw_result = TOOL_MAP[tool_name].call(tool_args, **kwargs)
                result = raw_result
            return result

        else:
            return f"Error: Tool {tool_name} not found"
