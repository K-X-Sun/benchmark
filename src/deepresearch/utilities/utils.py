import os
import re
import json

from pathlib import Path
from urllib.parse import urlparse

from deepresearch import ROOT_PATH

URL_CHECK_ENVS = ('ENDPOINT_URL', 'OLLAMA_HOST', 'QDRANT_URL')


def load_env():
    env_file = ROOT_PATH / '.env'
    if env_file.exists():
        urls_to_process = {}  # Store URLs that need NO_PROXY processing

        with open(env_file, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    key, value = key.strip(), value.strip().strip('"').strip("'")

                    if key not in os.environ:
                        os.environ[key] = value

                    # Capture URLs that need to be added to NO_PROXY
                    if key in URL_CHECK_ENVS:
                        urls_to_process[key] = value

        # Extract hostnames and update no_proxy
        if urls_to_process:
            current_no_proxy = os.environ.get('no_proxy', os.environ.get('NO_PROXY', ''))
            no_proxy_list = [entry.strip() for entry in current_no_proxy.split(',') if entry.strip()]

            # Add hostnames from all captured URLs
            for url in urls_to_process.values():
                parsed = urlparse(url)
                if parsed.hostname and parsed.hostname not in no_proxy_list:
                    no_proxy_list.append(parsed.hostname)

            # Update both no_proxy and NO_PROXY for compatibility
            updated_no_proxy = ','.join(no_proxy_list)
            os.environ['no_proxy'] = updated_no_proxy
            os.environ['NO_PROXY'] = updated_no_proxy
