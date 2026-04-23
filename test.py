import requests
import json

# # url = "http://10.239.140.112/sas/1/v3/chat/completions"
url = "http://10.239.140.112:9000/v3/chat/completions"
# payload = {
#     "model": "Qwen3-30B-int4-ov-gs128",
#     "messages": [{"role": "user", "content": "Tell me a short story, MUST in English"}],
#     "stream": True,
#     "temperature": 0.6,
# }

# 在payload中明确指定语言
payload = {
    "model": "Qwen3-30B-int4-ov-gs128",
    "messages": [
        {"role": "system", "content": "Please respond in English"},  # 指定语言
        {"role": "user", "content": "Tell me a short story"}
    ],
    "temperature": 0.6
}

response = requests.post(url, json=payload, stream=True)

if response.status_code == 200:
    for line in response.iter_lines():
        if line:
            print(line.decode('utf-8'))
else:
    print(f"Error: {response.status_code}")
    print(response.text)



# # 测试连接
# curl -v http://10.239.140.112:9000/v3/chat/completions

# 或者用Python测试
# import requests
# try:
#     response = requests.get("http://10.239.140.112:9000", timeout=5)
#     print(f"连接成功: {response.status_code}")
# except requests.exceptions.ConnectionError:
#     print("❌ 连接失败 - 服务器不可达")
# except requests.exceptions.Timeout:
#     print("❌ 连接超时")