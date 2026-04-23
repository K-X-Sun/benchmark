
import os
from urllib.parse import urlparse

api_key = "Not Need"
base_url = "http://127.0.0.1:6001/v1"

import os
os.environ['NO_PROXY'] = '127.0.0.1'

import httpx
from openai import OpenAI

messages = [{'role': 'user', 'content': 'Hello'}]

client = OpenAI(
    base_url=base_url,
    api_key=api_key,
    http_client=httpx.Client(verify=False)
)

def test_stream_mode():
    stream = client.chat.completions.create(
        model='gpt-4o',
        # messages=[{'role': 'user', 'content': '详细描述LLM VIT 在视频内容理解中的应用'}],
        messages=messages,
        stream=True
    )

    # Iterate through streamed chunks
    for chunk in stream:
        if chunk.choices:
            content = chunk.choices[0].delta.content
            if content is not None:
                print(chunk.choices[0].delta.content, end='', flush=True)
    print()  # newline at the end

def test_not_stream_mode():
    try:
        # Make the chat completion request
        response = client.chat.completions.create(
            model="claude-4-sonnet",
            messages=messages
        )
        # Print the assistant's response
        print(response.choices[0].message.content)

    except Exception as e:
        print(f"An error occurred: {e}")


def main():
    test_not_stream_mode()
    test_stream_mode()


if __name__ == "__main__":
    main()
