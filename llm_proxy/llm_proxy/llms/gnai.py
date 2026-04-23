
import json
import os
from typing import Dict, List, Optional, Union

import requests
import httpx
from requests.auth import HTTPBasicAuth

from tenacity import (
    retry,
    wait_exponential_jitter,
    stop_after_attempt,
    retry_if_exception,
)

from openai import OpenAI

from llm_proxy.configs.llms.gnai import GnaiConfig
from llm_proxy.llms.base import LLMBase
from llm_proxy.utils.logs import get_logger


logger = get_logger(__name__)

import requests
import json
from requests.auth import HTTPBasicAuth


def _is_retryable_exception(e: Exception) -> bool:
    """Return True if the exception is retryable (HTTP 429 or network issues)."""
    if isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 429:
        return True
    if isinstance(e, httpx.TransportError):
        return True
    return False


class GnaiLLM(LLMBase):
    def __init__(self, config: Optional[Union[GnaiConfig, Dict]] = None):
        # Convert to VllmConfig if needed
        if config is None:
            config = GnaiConfig()
        elif isinstance(config, dict):
            config = GnaiConfig(**config)

        super().__init__(config)

    def _parse_response(self, response):
        """
        Process the response based on whether tools are used or not.

        Args:
            response: The raw response from API.
            tools: The list of tools provided in the request.

        Returns:
            str or dict: The processed response.
        """
        sep = "\n```"
        if sep in response:
            blocks = response.split(sep)
            if len(blocks) % 2 == 1:
                for i in range(1, len(blocks), 2):
                    blocks[i] = blocks[i].replace("\\_", "_")
            response = sep.join(blocks)
        return response

    @retry(
        retry=retry_if_exception(_is_retryable_exception),
        wait=wait_exponential_jitter(initial=1, max=30),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def _create_completion(self, client: OpenAI, model: str, messages: List[Dict[str, str]], stream: bool):
        """Call OpenAI completion API with automatic retry."""
        try:
            return client.chat.completions.create(model=model, messages=messages, stream=stream)
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429:
                logger.warning("Rate limit hit (HTTP 429). Retrying...")
            raise
        except httpx.TransportError as e:
            logger.warning(f"Network error: {e}. Retrying...")
            raise

    def _log_request(self, messages: Union[List, Dict], params: Dict=None) -> None:
        """Log the generated prompt for debugging."""
        separator = "-" * 30
        logger.debug(f'{separator} REQUEST {separator}:\n{messages}')
        if params:
            logger.debug(f'{params=}')

    def _log_response(self, response: str) -> None:
        """Log the LLM response."""
        separator = "-" * 30
        logger.info(f'{separator} RESPONSE {separator}:\n{response}')


    def generate_response_openai(
        self,
        messages: List[Dict[str, str]],
        **kwargs,
    ):
        if not self.config.api_key:
            raise ValueError("api_key must be set for GNAI OPEN AI mode!")

        stream = kwargs.get("stream")
        stream = bool(stream and (stream is True or str(stream).lower() == "true"))

        endpoint = "https://gnai.intel.com/api/providers/openai/v1"
        client = OpenAI(
            base_url=endpoint,
            api_key=self.config.api_key,
            http_client=httpx.Client(verify=False)
        )

        model = kwargs.get("model") or self.config.model
        # Perform the completion with retry handling
        response = self._create_completion(client, model, messages, stream)

        if stream:
            # Pass through the raw stream response as-is
            # The OpenAI client expects the proper JSON SSE format
            for chunk in response:
                # Serialize the chunk back to OpenAI format
                data = json.dumps(chunk.model_dump())
                yield f"data: {data}\n\n".encode('utf-8')

            # Send done signal
            yield b"data: [DONE]\n\n"
        else:
            # Non-streaming path: yield the dict formmat of response object
            yield response.model_dump()
    def generate_response(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict]] = None,
        tool_choice: str = "auto",
        **kwargs,
    ):
        """
        Implements the abstract method required by LLMBase.
        Delegates to generate_response_openai which already handles the logic.
        """
        # tools and tool_choice aren't currently used by GNAI OpenAI proxy,
        # but we keep them for compatibility with the base interface.
        return self.generate_response_openai(messages, **kwargs)