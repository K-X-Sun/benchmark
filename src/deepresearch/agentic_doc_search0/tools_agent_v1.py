import os
from pathlib import Path

# 第一步：确保环境变量在所有导入之前设置
print("Setting environment variables...")
os.environ["LLM_MODEL"] = "llama3.2:3b"
os.environ["LLM_PROVIDER"] = "ollama"
os.environ["OLLAMA_HOST"] = "http://localhost:11434"

# 验证环境变量
print(f"LLM_MODEL: {os.environ.get('LLM_MODEL')}")
print(f"LLM_PROVIDER: {os.environ.get('LLM_PROVIDER')}")
print(f"OLLAMA_HOST: {os.environ.get('OLLAMA_HOST')}")

# 第二步：先测试 Ollama 连接
print("\n=== Testing Ollama Connection ===")
try:
    import requests
    response = requests.get("http://localhost:11434/api/tags", timeout=5)
    if response.status_code == 200:
        print("✓ Ollama server is running")
        models = response.json().get('models', [])
        model_names = [m['name'] for m in models]
        print(f"Available models: {model_names}")
        
        if 'llama3.2:3b' in model_names:
            print("✓ llama3.2:3b model is available")
        else:
            print("⚠️ llama3.2:3b model not found. Run: ollama pull llama3.2:3b")
    else:
        print(f"✗ Ollama server responded with status {response.status_code}")
except Exception as e:
    print(f"✗ Cannot connect to Ollama: {e}")
    print("Please start Ollama service: ollama serve")

# 第三步：修补 SearchDocByIndex 类
from deepresearch.agentic_doc_search.tool_search_by_index import SearchDocByIndex

def patched_init(self, cfg=None):
    """修补后的初始化方法"""
    cfg = {} if not cfg else cfg
    
    # 先初始化所有可能被访问的属性
    self.index_cache = {}
    
    # 初始化 index_dir（避免 None 错误）
    index_root_dir = cfg.get("index_dir", os.getenv("DOCUMENT_INDEX_DIR", "."))
    self.index_dir = Path(index_root_dir) / "index"
    
    # 确保环境变量存在
    if not os.environ.get("LLM_MODEL"):
        os.environ["LLM_MODEL"] = "llama3.2:3b"
    if not os.environ.get("LLM_PROVIDER"):
        os.environ["LLM_PROVIDER"] = "ollama"
    if not os.environ.get("OLLAMA_HOST"):
        os.environ["OLLAMA_HOST"] = "http://localhost:11434"
    
    # 调用父类初始化
    from qwen_agent.tools.base import BaseTool
    BaseTool.__init__(self, cfg)
    
    # 初始化 LLM 客户端
    try:
        from deepresearch.utilities.llm import get_default_llm_client
        self.llm = get_default_llm_client()
        self.max_context_tokens = self.llm.config.max_prompt_tokens
        print("✓ LLM client initialized successfully")
    except Exception as e:
        print(f"⚠️ LLM initialization failed: {e}")
        # 创建一个模拟的 LLM 客户端
        class MockLLM:
            class Config:
                max_prompt_tokens = 4000
            config = Config()
            def call(self, messages, **kwargs):
                return "Mock response"
        self.llm = MockLLM()
        self.max_context_tokens = 4000
    
    # 其他属性
    self.rank_document_batch_size = int(os.getenv("RANK_DOCUMENT_BATCH_SIZE", 10))
    
    # 检查索引目录
    if not self.index_dir.exists():
        print(f"⚠️ Index directory {self.index_dir} does not exist")
        self.index_dir = self.index_dir.parent
        if not self.index_dir.exists():
            print(f"⚠️ Parent directory {self.index_dir} also does not exist, using current directory")
            self.index_dir = Path(".")
    
    # 尝试加载资源（如果存在的话）
    try:
        if hasattr(self, '_load_resources'):
            self._load_resources()
            print(f"✓ Loaded {len(self.index_cache)} documents from index")
    except Exception as e:
        print(f"⚠️ Could not load resources: {e}")

# 修补 _get_document_count 方法
def patched_get_document_count(self):
    """修补后的文档计数方法"""
    try:
        # 检查 index_cache
        if hasattr(self, 'index_cache') and self.index_cache:
            return len(self.index_cache)
        
        # 检查 index_dir
        if hasattr(self, 'index_dir') and self.index_dir and self.index_dir.exists():
            doc_files = list(self.index_dir.rglob("*.json"))
            return len(doc_files)
        
        return 0
    except Exception as e:
        print(f"Warning in _get_document_count: {e}")
        return 0

# 应用补丁
SearchDocByIndex.__init__ = patched_init
SearchDocByIndex._get_document_count = patched_get_document_count

# 第四步：测试
def test_tools():
    print("\n=== Testing SearchDocByIndex ===")
    try:
        tool = SearchDocByIndex()
        print("✓ SearchDocByIndex created successfully")
        print(f"✓ Index cache initialized: {hasattr(tool, 'index_cache')}")
        print(f"✓ Index directory: {tool.index_dir}")
        print(f"✓ Document count: {tool._get_document_count()}")
        print(f"✓ LLM client type: {type(tool.llm).__name__}")
    except Exception as e:
        print(f"✗ SearchDocByIndex failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n=== Testing SearchDocByEmbed ===")
    try:
        from deepresearch.agentic_doc_search.tool_search_by_embedding import SearchDocByEmbed
        embed_tool = SearchDocByEmbed()
        print("✓ SearchDocByEmbed created successfully")
    except Exception as e:
        print(f"⚠️ SearchDocByEmbed failed: {e}")
        # 这个失败是正常的，如果没有向量数据库
    
    print("\n=== Testing Search Agent ===")
    try:
        from deepresearch.agentic_doc_search.tool_search_agent import Search
        
        search_tool = Search(function_list=["search_doc_by_index"])  # 只测试 index 搜索
        print("✓ Search agent created successfully")
        
        # 简单测试
        params = {"query": "test query"}
        result = search_tool.call(params)
        print("✓ Search agent call completed")
        print(f"✓ Result type: {type(result)}")
        print(f"✓ Result preview: {str(result)[:200]}...")
        
        return True
    except Exception as e:
        print(f"✗ Search agent failed: {e}")
        import traceback
        traceback.print_exc()
        return False

# 第五步：测试 LLM 配置
def test_llm_config():
    print("\n=== Testing LLM Configuration ===")
    try:
        from deepresearch.utilities.llm import get_default_llm_client
        
        # 直接测试 LLM 配置
        print("Attempting to create LLM client...")
        llm = get_default_llm_client()
        print(f"✓ LLM client created: {type(llm)}")
        print(f"✓ LLM config: {llm.config}")
        
        # 测试简单调用
        messages = [{"role": "user", "content": "Hello"}]
        response = llm.call(messages)
        print(f"✓ LLM call successful: {response[:100]}...")
        
        return True
    except Exception as e:
        print(f"✗ LLM test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("=" * 60)
    
    # 测试 LLM 配置
    llm_success = test_llm_config()
    
    # 测试工具
    tools_success = test_tools()
    
    print("\n" + "=" * 60)
    if llm_success and tools_success:
        print("🎉 All tests passed!")
    else:
        print("❌ Some tests failed")
        if not llm_success:
            print("  - LLM configuration issue")
        if not tools_success:
            print("  - Tools initialization issue")
            