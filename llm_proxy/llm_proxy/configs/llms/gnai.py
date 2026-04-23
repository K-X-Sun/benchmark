import os
from typing import Dict, Optional, Union

from llm_proxy.configs.llms.base import BaseLlmConfig


class GnaiConfig(BaseLlmConfig):
    """
    Configuration class for GNAI-specific parameters.
    Inherits from BaseLlmConfig and adds GNAI-specific settings.
    """

    def __init__(
        self,
        # GNAI-specific parameters
        user_name: str = None,
        password: str = None,
        **kwargs: Dict
    ):
        """
        Initialize GNAI configuration.

        Args:
            user_name: GNAI user name
            password: GNAI password
        """
        # Initialize base parameters
        super().__init__(
            **kwargs
        )
        self.api_key = os.getenv("GNAI_API_KEY")
        self.base_url = os.getenv("GNAI_BASE_URL", "https://gnai.intel.com/api/chat/completion")
        self.user_name = user_name or os.getenv("GPUSWAI_USER_NAME")
        self.password = password or os.getenv("GPUSWAI_PASSWD")
        if not self.api_key and (not self.user_name or not self.password):
            raise ValueError("GNAI API_KEY or user credential must be set!")
