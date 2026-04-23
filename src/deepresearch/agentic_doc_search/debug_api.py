# debug_api.py
import os
import requests
import json
from dotenv import load_dotenv

load_dotenv()

def debug_api():
    endpoint_url = os.getenv('ENDPOINT_URL')
    model = os.getenv('MODEL')
    
    print(f"测试配置:")
    print(f"  ENDPOINT_URL: {endpoint_url}")
    print(f"  MODEL: {model}")
    
    if not endpoint_url or not model:
        print("❌ 环境变量未正确设置")
        return
    
    # 测试不同的payload格式
    payloads = [
        # 标准格式
        {
            "model": model,
            "messages": [{"role": "user", "content": "Hello"}],
            "temperature": 0.7
        },
        # 简化格式
        {
            "model": model,
            "messages": [{"role": "user", "content": "Hello"}]
        },
        # 不同模型名
        {
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "Hello"}]
        }
    ]
    
    for i, payload in enumerate(payloads, 1):
        print(f"\n测试 {i}: {payload}")
        
        try:
            response = requests.post(
                endpoint_url,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=10
            )
            
            print(f"  状态码: {response.status_code}")
            print(f"  响应头: {dict(response.headers)}")
            print(f"  响应内容: {response.text[:500]}")
            
            if response.status_code == 200:
                print(f"  ✅ 成功！")
                return
                
        except Exception as e:
            print(f"  ❌ 异常: {e}")

if __name__ == "__main__":
    debug_api()