import os

# 尝试更多的环境变量组合
configs_to_try = [
    {
        "LLM_MODEL": "llama3.2:3b",
        "LLM_PROVIDER": "ollama",
        "OLLAMA_HOST": "http://localhost:11434"
    },
    {
        "MODEL_NAME": "llama3.2:3b",
        "PROVIDER": "ollama",
        "OLLAMA_BASE_URL": "http://localhost:11434"
    },
    {
        "LLM_MODEL_NAME": "llama3.2:3b",
        "LLM_PROVIDER_TYPE": "ollama",
        "OLLAMA_API_BASE": "http://localhost:11434"
    }
]

for i, config in enumerate(configs_to_try):
    print(f"\n=== Trying Config {i+1} ===")
    
    # 清除之前的环境变量
    for key in list(os.environ.keys()):
        if any(keyword in key.upper() for keyword in ["LLM", "OLLAMA", "MODEL", "PROVIDER"]):
            del os.environ[key]
    
    # 设置新的环境变量
    for key, value in config.items():
        os.environ[key] = value
        print(f"Set {key}: {value}")
    
    # 测试
    try:
        # 重新导入模块（强制重新加载）
        import importlib
        import sys
        if 'deepresearch.utilities.llm' in sys.modules:
            importlib.reload(sys.modules['deepresearch.utilities.llm'])
        
        from deepresearch.utilities.llm import get_default_llm_client
        client = get_default_llm_client()
        print(f"✓ Success with config {i+1}!")
        break
        
    except Exception as e:
        print(f"✗ Failed with config {i+1}: {e}")