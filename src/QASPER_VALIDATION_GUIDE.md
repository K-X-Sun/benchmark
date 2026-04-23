# QASPER 数据集完整验证流程指南

本文档说明如何在 QASPER 数据集上进行完整的验证流程，包括：生成索引、生成答案、验证结果。

## 📋 流程概览

```
1. 下载并准备 QASPER 数据集
   ↓
2. 生成文档索引 (Document Index)
   ↓
3. 生成预测答案 (Predicted Answers)
   ↓
4. 收集预测答案到 JSONL 格式
   ↓
5. 评估结果 (Evaluation)
```

---

## 步骤 1: 下载并准备 QASPER 数据集

### 入口代码
- **文件**: `deepresearch/agentic_doc_search/load_datasets_qasper.py`
- **函数**: `load_datasets_qasper()`

### 使用方式

```python
from deepresearch.agentic_doc_search.load_datasets_qasper import load_datasets_qasper

# 下载并加载数据集（会自动下载、解压、写入论文内容文件）
datasets = load_datasets_qasper(
    write_content_files=True,  # 将论文内容写入文件
    dataset_split="test"        # 或 "train", "dev", None (加载所有)
)

test_papers = datasets["test"]
```

### 输出
- 数据集文件保存在: `assets/qasper_data/`
- 论文内容文件保存在: `assets/qasper_data/paper_contents/{split}/`
- 每个论文保存为 `.md` 文件

### 环境要求
- 需要网络连接下载数据集
- 数据集会自动下载到 `assets/qasper_data/` 目录

---

## 步骤 2: 生成文档索引 (Document Index)

### 方法 1: 使用 `summarize_document` 工具批量生成

#### 入口代码
- **文件**: `deepresearch/inference/tool_summarize_document.py`
- **函数**: `summarize_qasper_batch()`

#### 使用方式

```python
from deepresearch.inference.tool_summarize_document import summarize_qasper_batch
from deepresearch.agentic_doc_search.load_datasets_qasper import load_datasets_qasper

# 1. 加载数据集
datasets = load_datasets_qasper(write_content_files=True)
test_papers = datasets["test"]

# 2. 批量生成索引
results = summarize_qasper_batch(
    papers=test_papers,
    output_dir="Documents_index_Qasper",  # 索引文件输出目录
    batch_size=10,                         # 每批处理10篇论文
    max_workers=10                         # 使用10个并行worker
)
```

#### 输出格式
- 每个论文生成一个 `summary_{论文标题}.json` 文件
- 文件包含：
  - `document_metadata`: 论文元数据
  - `overview`: 文档概览
  - `chunks`: 每个块的摘要和元数据
  - `document_terminology`: 文档术语
  - `document_questions`: 可回答问题列表

#### 配置环境变量
```bash
# 设置索引目录（用于后续的 ask_documents 工具）
export DOCUMENT_INDEX_DIR="Documents_index_Qasper"
```

### 方法 2: 使用 RAG 系统的向量索引（可选）

如果需要使用向量检索方式，可以使用 RAG 系统：

```python
from deepresearch.agentic_doc_search.rag_qa import RAGQASystem

qa_system = RAGQASystem(
    documents_folder="assets/qasper_data/paper_contents/test",
    chunk_size=4000,
    embedding_model="bge-m3"
)
qa_system.load_and_index_documents()
```

---

## 步骤 3: 生成预测答案

### 方法 1: 使用 ReAct Agent (推荐)

#### 入口代码
- **文件**: `deepresearch/agentic_doc_search/run_react_qa.py`
- **命令行入口**: `python run_react_qa.py`

#### 使用方式

```bash
# 基本用法
python run_react_qa.py \
    --input_mode qasper \
    --dataset_split test \
    --output ./output_react_qa \
    --num_workers 4 \
    --limit 100  # 可选：限制问题数量用于测试

# 完整参数示例
python run_react_qa.py \
    --input_mode qasper \
    --dataset_split test \
    --write_content_files \
    --output ./output_react_qa \
    --num_workers 4 \
    --batch_size 10 \
    --limit 0  # 0 表示处理所有问题
```

#### 参数说明
- `--input_mode`: 输入模式，可选 `qasper`, `single`, `custom`
- `--dataset_split`: 数据集分割，`train`, `validation`, `test`
- `--output`: 输出目录
- `--num_workers`: 并行worker数量（>1 为并行模式）
- `--limit`: 限制处理的问题数量（用于测试）
- `--ref_predicted_answer_file`: 只处理指定文件中已有的问题（用于增量处理）

#### 输出
- 每个问题的结果保存在: `{output_dir}/detailed_results/result_{question_id}.json`
- 进度文件: `{output_dir}/progress.json`
- 摘要报告: `{output_dir}/summary.json`

#### 环境变量配置
```bash
# 设置索引目录（ask_documents 工具会从这里加载索引）
export DOCUMENT_INDEX_DIR="Documents_index_Qasper"

# LLM 配置（根据你的环境设置）
export API_KEY="your-api-key"
export API_BASE="your-api-base-url"
export MODEL="your-model-name"
```

### 方法 2: 使用 RAG QA 系统

#### 入口代码
- **文件**: `deepresearch/agentic_doc_search/rag_qa.py`
- **命令行入口**: `python rag_qa.py`

#### 使用方式

```bash
python rag_qa.py \
    --input_mode qasper \
    --dataset_split test \
    --documents_folder assets/qasper_data/paper_contents/test \
    --output ./output_rag_qa \
    --num_workers 4 \
    --chunk_size 4000 \
    --embedding_model bge-m3 \
    --k 5  # 检索top-k个chunks
```

#### 参数说明
- `--documents_folder`: 文档文件夹路径
- `--chunk_documents_folder`: 预分割文档文件夹（可选）
- `--chunk_size`: 文档块大小
- `--embedding_model`: 嵌入模型名称
- `--k`: 检索的chunk数量

---

## 步骤 4: 收集预测答案到 JSONL 格式

### 入口代码
- **文件**: `deepresearch/agentic_doc_search/scripts/collect_qasper_predicted.py`
- **函数**: `collect_json_files()` 或 `collect_json_files_recursive()`

### 使用方式

```python
from deepresearch.agentic_doc_search.scripts.collect_qasper_predicted import collect_json_files

# 从输出目录收集所有预测答案
collect_json_files(
    folder_path="./output_react_qa/detailed_results",
    output_file="./predicted_answers.jsonl"
)
```

### 或者直接运行脚本

修改脚本中的路径：
```python
INPUT_FOLDER = "./output_react_qa/detailed_results"
OUTPUT_FILE = "./predicted_answers.jsonl"
```

然后运行：
```bash
python collect_qasper_predicted.py
```

### 输出格式 (JSONL)
每行一个 JSON 对象：
```json
{"question_id": "xxx", "predicted_answer": "...", "predicted_evidence": [...]}
```

**注意**: 需要根据实际输出格式调整 `extract_data_from_json()` 函数中的字段提取逻辑。

---

## 步骤 5: 评估结果

### 入口代码
- **文件**: `deepresearch/agentic_doc_search/qasper_evaluator.py`
- **命令行入口**: `python qasper_evaluator.py`

### 使用方式

```bash
python qasper_evaluator.py \
    --predictions ./predicted_answers.jsonl \
    --output ./output_qasper_evaluator \
    --max_workers 4 \
    --use_llm \
    --limit 0  # 0 表示评估所有问题
```

### 参数说明
- `--predictions`: 预测答案 JSONL 文件路径（必需）
- `--output`: 输出目录
- `--max_workers`: 并行评估worker数量
- `--use_llm`: 是否使用 LLM 进行语义评分（推荐）
- `--limit`: 限制评估的问题数量（用于测试）
- `--text_evidence_only`: 只考虑文本证据，忽略图表证据

### 输出
- **汇总结果**: `{output_dir}/results.json`
  - `Answer F1 (Token-based)`: 基于token的答案F1分数
  - `Answer Score (LLM-based)`: 基于LLM的语义分数（如果启用）
  - `Evidence F1`: 证据F1分数
  - 按答案类型的详细分数

- **详细结果**: `{output_dir}/detailed_results/{question_id}.json`
  - 每个问题的详细评估结果
  - 包含与每个参考答案的比较

- **索引文件**: `{output_dir}/index.json`
  - 所有评估问题的索引

### 评估指标
1. **Answer F1 (Token-based)**: 基于token匹配的F1分数
2. **Answer Score (LLM-based)**: 基于LLM语义理解的分数（0.0-1.0）
3. **Evidence F1**: 证据段落匹配的F1分数

### 完整评估脚本示例

```bash
# 使用提供的 shell 脚本
bash run_qasper_evaluator.sh
```

或者手动运行：
```bash
nohup bash -c "source ../.venv/bin/activate && python qasper_evaluator.py \
    --predictions predicted_answers.jsonl \
    --limit 9999 \
    --max_workers 4 \
    --out output_qasper_evaluator \
    --use_llm" > output_qasper_evaluator.log 2>&1 &
```

---

## 🔄 完整流程示例脚本

### 一键运行脚本

```bash
#!/bin/bash

# 步骤 1: 下载数据集
python -c "
from deepresearch.agentic_doc_search.load_datasets_qasper import load_datasets_qasper
datasets = load_datasets_qasper(write_content_files=True, dataset_split='test')
print(f'Loaded {len(datasets[\"test\"])} test papers')
"

# 步骤 2: 生成索引
python -c "
from deepresearch.inference.tool_summarize_document import summarize_qasper_batch
from deepresearch.agentic_doc_search.load_datasets_qasper import load_datasets_qasper
datasets = load_datasets_qasper(write_content_files=True, dataset_split='test')
summarize_qasper_batch(
    papers=datasets['test'],
    output_dir='Documents_index_Qasper',
    batch_size=10,
    max_workers=10
)
"

# 步骤 3: 生成答案
export DOCUMENT_INDEX_DIR="Documents_index_Qasper"
python run_react_qa.py \
    --input_mode qasper \
    --dataset_split test \
    --output ./output_react_qa \
    --num_workers 4

# 步骤 4: 收集预测答案
python collect_qasper_predicted.py

# 步骤 5: 评估
python qasper_evaluator.py \
    --predictions ./predicted_answers.jsonl \
    --output ./output_qasper_evaluator \
    --max_workers 4 \
    --use_llm
```

---

## 📝 输入输出总结

### 输入
1. **QASPER 数据集**: 自动从网络下载
2. **环境变量**:
   - `DOCUMENT_INDEX_DIR`: 索引文件目录
   - `API_KEY`, `API_BASE`, `MODEL`: LLM配置
   - `OLLAMA_HOST`: Ollama服务地址（如果使用向量检索）

### 输出
1. **索引文件**: `Documents_index_Qasper/summary_*.json`
2. **预测答案**: `output_react_qa/detailed_results/result_*.json`
3. **预测答案JSONL**: `predicted_answers.jsonl`
4. **评估结果**: `output_qasper_evaluator/results.json`

---

## ⚙️ 配置建议

### 开发/测试环境
```bash
# 限制问题数量进行快速测试
--limit 10
--num_workers 2
```

### 生产环境
```bash
# 处理所有问题
--limit 0  # 或省略
--num_workers 8-16  # 根据机器性能调整
--use_llm  # 启用LLM语义评估
```

---

## 🐛 常见问题

### 1. 索引文件找不到
- 确保设置了 `DOCUMENT_INDEX_DIR` 环境变量
- 检查索引文件是否在指定目录中

### 2. 答案生成失败
- 检查 LLM API 配置是否正确
- 查看日志文件了解详细错误

### 3. 评估结果为空
- 确保预测答案文件格式正确（JSONL格式）
- 检查 `question_id` 是否匹配

---

## 📚 相关文件

- `load_datasets_qasper.py`: 数据集加载
- `tool_summarize_document.py`: 文档索引生成
- `run_react_qa.py`: ReAct Agent 答案生成
- `rag_qa.py`: RAG 系统答案生成
- `collect_qasper_predicted.py`: 答案收集
- `qasper_evaluator.py`: 结果评估
- `batch_processor.py`: 批量处理框架

