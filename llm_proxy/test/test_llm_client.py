from llm_proxy.utils.logs import get_logger
from llm_proxy.llms.gnai import GnaiLLM

logger = get_logger(__file__)

llm_client = GnaiLLM()

messages = [
    {"role": "user", "content": "Hello"}
]

response = llm_client.generate_response(messages=messages)
print(response)