# # # diagnose_llm.py
# # import os
# # import sys
# # sys.path.append(r'C:\Users\kexinsun\my_project\ToKexin\src')

# # MODEL_NAME = 'claude-4-5-sonnet'
# # LLM_URL = 'http://127.0.0.1:6001/v1/chat/completions'
# # # os.environ['LLM_MODEL'] = 'claude-4-5-sonnet'

# # def diagnose_llm_config():
# #     """诊断LLM配置问题"""
# #     print("=== 诊断LLM配置问题 ===")
    
# #     try:
# #         # 1. 检查导入
# #         print("1. 检查模块导入...")
# #         from deepresearch.utilities.llm import LLMConfig, get_default_llm_client
# #         print("✅ 模块导入成功")
        
# #         # 2. 查看LLMConfig的字段要求
# #         print("\n2. 检查LLMConfig字段...")
# #         if hasattr(LLMConfig, '__dataclass_fields__'):
# #             fields = LLMConfig.__dataclass_fields__
# #             for name, field in fields.items():
# #                 default_val = field.default if field.default != field.default_factory else "REQUIRED"
# #                 print(f"   {name}: {field.type} (默认: {default_val})")
        
# #         # 3. 尝试创建默认配置
# #         print("\n3. 尝试创建默认LLMConfig...")
# #         try:
# #             config = LLMConfig()
# #             print(f"✅ 默认配置: {config}")
# #         except Exception as e:
# #             print(f"❌ 默认配置失败: {e}")
            
# #             # 尝试手动创建配置
# #             print("\n4. 尝试手动创建配置...")
# #             try:
# #                 config = LLMConfig(
# #                     model="gpt-3.5-turbo",
# #                     api_key="dummy-key",
# #                     base_url="http://127.0.0.1:6001"
# #                 )
# #                 print(f"✅ 手动配置成功: {config}")
# #             except Exception as e2:
# #                 print(f"❌ 手动配置也失败: {e2}")
        
# #         # 4. 检查环境变量
# #         print("\n5. 检查相关环境变量...")
# #         env_vars = ['LLM_MODEL', 'LLM_API_KEY', 'LLM_BASE_URL', 'OPENAI_API_KEY', 'OPENAI_BASE_URL']
# #         for var in env_vars:
# #             value = os.environ.get(var, "未设置")
# #             print(f"   {var}: {value}")
        
# #         # 5. 尝试get_default_llm_client
# #         print("\n6. 尝试获取默认LLM客户端...")
# #         try:
# #             client = get_default_llm_client()
# #             print(f"✅ 客户端创建成功: {type(client)}")
# #         except Exception as e:
# #             print(f"❌ 客户端创建失败: {e}")
            
# #     except ImportError as e:
# #         print(f"❌ 导入失败: {e}")
# #     except Exception as e:
# #         print(f"❌ 其他错误: {e}")
# #         import traceback
# #         traceback.print_exc()

# # if __name__ == "__main__":
# #     diagnose_llm_config()

# # deep_diagnose.py
# import os
# import sys
# sys.path.append(r'C:\Users\kexinsun\my_project\ToKexin\src')

# def investigate_llm_system():
#     """深度调查LLM系统"""
#     print("=== 深度诊断LLM系统 ===")
    
#     try:
#         from deepresearch.utilities import llm
#         import inspect
        
#         # 1. 查看get_default_llm_client的源码
#         print("1. get_default_llm_client 源码:")
#         try:
#             source = inspect.getsource(llm.get_default_llm_client)
#             print(source)
#         except:
#             print("无法获取源码")
        
#         # 2. 查看LLMConfig的源码
#         print("\n2. LLMConfig 源码:")
#         try:
#             source = inspect.getsource(llm.LLMConfig)
#             print(source[:1000])  # 只显示前1000字符
#         except:
#             print("无法获取LLMConfig源码")
        
#         # 3. 查看模块中的所有函数和类
#         print("\n3. llm模块中的所有内容:")
#         for name in dir(llm):
#             if not name.startswith('_'):
#                 obj = getattr(llm, name)
#                 print(f"   {name}: {type(obj)}")
        
#         # 4. 查看是否有配置文件读取函数
#         print("\n4. 查找配置相关函数:")
#         for name in dir(llm):
#             if 'config' in name.lower() or 'load' in name.lower():
#                 print(f"   {name}: {getattr(llm, name)}")
        
#         # 5. 检查是否有环境变量读取
#         print("\n5. 检查环境变量读取:")
#         source_file = inspect.getfile(llm)
#         print(f"LLM模块文件位置: {source_file}")
        
#         # 读取文件内容查找环境变量
#         try:
#             with open(source_file, 'r', encoding='utf-8') as f:
#                 content = f.read()
                
#             # 查找环境变量相关代码
#             lines = content.split('\n')
#             for i, line in enumerate(lines):
#                 if 'environ' in line or 'getenv' in line:
#                     print(f"   Line {i+1}: {line.strip()}")
#         except Exception as e:
#             print(f"无法读取文件: {e}")
            
#     except Exception as e:
#         print(f"调查失败: {e}")
#         import traceback
#         traceback.print_exc()

# def check_config_files():
#     """检查配置文件"""
#     print("\n=== 检查配置文件 ===")
    
#     import glob
    
#     # 查找所有可能的配置文件
#     base_path = r'C:\Users\kexinsun\my_project\ToKexin'
#     patterns = [
#         '**/*.yaml',
#         '**/*.yml', 
#         '**/*.json',
#         '**/*.toml',
#         '**/*.ini',
#         '**/.env*'
#     ]
    
#     config_files = []
#     for pattern in patterns:
#         files = glob.glob(os.path.join(base_path, pattern), recursive=True)
#         config_files.extend(files)
    
#     # 过滤出可能相关的配置文件
#     relevant_files = []
#     for file in config_files:
#         filename = os.path.basename(file).lower()
#         if any(keyword in filename for keyword in ['config', 'llm', 'model', 'api', 'env']):
#             relevant_files.append(file)
    
#     print(f"找到 {len(relevant_files)} 个相关配置文件:")
#     for file in relevant_files:
#         print(f"   {file}")
        
#         # 尝试读取内容
#         try:
#             with open(file, 'r', encoding='utf-8') as f:
#                 content = f.read()
            
#             # 查找LLM相关配置
#             if any(keyword in content.lower() for keyword in ['llm', 'model', 'api_key', 'base_url']):
#                 print(f"     内容预览:")
#                 lines = content.split('\n')[:10]  # 只显示前10行
#                 for line in lines:
#                     if line.strip():
#                         print(f"       {line}")
#                 print("       ...")
#         except Exception as e:
#             print(f"     无法读取: {e}")

# def test_direct_api_call():
#     """直接测试API调用"""
#     print("\n=== 测试直接API调用 ===")
    
#     import requests
    
#     # 测试您的LLM代理
#     try:
#         print("测试LLM代理根路径...")
#         response = requests.get("http://127.0.0.1:6001/", timeout=5)
#         print(f"状态码: {response.status_code}")
#         print(f"响应: {response.text[:200]}")
        
#         print("\n测试OpenAI兼容接口...")
#         response = requests.get("http://127.0.0.1:6001/v1/models", timeout=5)
#         print(f"状态码: {response.status_code}")
#         if response.status_code == 200:
#             print(f"可用模型: {response.json()}")
#         else:
#             print(f"响应: {response.text[:200]}")
            
#         print("\n测试聊天接口...")
#         chat_data = {
#             "model": "gpt-3.5-turbo",
#             "messages": [{"role": "user", "content": "Hello"}],
#             "max_tokens": 50
#         }
#         response = requests.post(
#             "http://127.0.0.1:6001/v1/chat/completions",
#             json=chat_data,
#             headers={"Authorization": "Bearer dummy-key"},
#             timeout=10
#         )
#         print(f"聊天接口状态码: {response.status_code}")
#         if response.status_code == 200:
#             print(f"聊天响应: {response.json()}")
#         else:
#             print(f"聊天错误: {response.text[:200]}")
            
#     except Exception as e:
#         print(f"API测试失败: {e}")

# if __name__ == "__main__":
#     investigate_llm_system()
#     check_config_files()
#     test_direct_api_call()

import os
from pathlib import Path

print("=== ROOT_PATH 调试 ===")

# 检查 deepresearch/__init__.py 是否正确定义了 ROOT_PATH
try:
    from deepresearch import ROOT_PATH
    print(f"✅ ROOT_PATH 导入成功: {ROOT_PATH}")
    print(f"ROOT_PATH 绝对路径: {ROOT_PATH.absolute()}")
    print(f"ROOT_PATH 存在: {ROOT_PATH.exists()}")
    
    # 检查 .env 文件
    env_file = ROOT_PATH / '.env'
    print(f".env 路径: {env_file.absolute()}")
    print(f".env 存在: {env_file.exists()}")
    
    if env_file.exists():
        print("\n.env 文件内容:")
        with open(env_file, 'r') as f:
            for i, line in enumerate(f, 1):
                print(f"{i:2}: {line.rstrip()}")
    else:
        print("\n❌ .env 文件不存在!")
        print("ROOT_PATH 目录内容:")
        for item in ROOT_PATH.iterdir():
            print(f"  {item.name}")
            
except ImportError as e:
    print(f"❌ 无法导入 ROOT_PATH: {e}")
    print("可能 deepresearch/__init__.py 文件有问题")