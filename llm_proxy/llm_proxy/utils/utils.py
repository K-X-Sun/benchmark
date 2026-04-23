import os
from pathlib import Path
from urllib.parse import urlparse

def load_env():
    env_file = Path(__file__).parent.parent.parent / '.env'
    if env_file.exists():
        endpoint_url = None

        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    key, value = key.strip(), value.strip().strip('"').strip("'")

                    if key not in os.environ:
                        os.environ[key] = value

                    # Capture ENDPOINT_URL for later processing
                    if key == 'ENDPOINT_URL':
                        endpoint_url = value

        # Add ENDPOINT_URL host to no_proxy if it exists
        if endpoint_url:
            parsed = urlparse(endpoint_url)
            if parsed.hostname:
                current_no_proxy = os.environ.get('no_proxy', os.environ.get('NO_PROXY', ''))

                # Split existing no_proxy entries
                no_proxy_list = [entry.strip() for entry in current_no_proxy.split(',') if entry.strip()]

                # Add the hostname if not already present
                if parsed.hostname not in no_proxy_list:
                    no_proxy_list.append(parsed.hostname)

                # Update both no_proxy and NO_PROXY for compatibility
                updated_no_proxy = ','.join(no_proxy_list)
                os.environ['no_proxy'] = updated_no_proxy
                os.environ['NO_PROXY'] = updated_no_proxy


def remove_think_tag(text):
    if "</think>" in text:
        text = text.rsplit("</think>", maxsplit=1)[1]
    return text
