import os
import json
from typing import List, Tuple, Optional, Union, Dict, Any
from pathlib import Path
from dataclasses import dataclass

from qwen_agent.tools.base import BaseTool, register_tool

from deepresearch.utilities.logs import get_logger
from deepresearch.utilities.llm import count_tokens, get_default_llm_client, remove_think_tag
from deepresearch.utilities.reader import read_text, read_docx, read_pdf
from deepresearch.agentic_doc_search.ranking_utils import RelevanceRanker
from deepresearch.agentic_doc_search.index_utils import DocumentIndexManager

logger = get_logger(__file__)


GENERATE_ANSWER_TEMPLATE = """Answer the following question using ONLY the information provided in the source documents below.

**Critical Instructions:**
1. Base your answer EXCLUSIVELY on the provided sources
2. Cite specific sources using [Source N] notation
3. If the sources don't contain enough information to fully answer the question, explicitly state what's missing
4. Include specific facts, figures, and technical details from the sources
5. Maintain technical accuracy - use exact terminology from sources
6. If sources conflict, note the discrepancy
7. Be comprehensive but concise

**Question:** {question}

**Source Documents:**
{context}

**Your Answer (with citations):**"""


@dataclass
class RetrievedContent:
    """Dataclass for retrieved content information."""
    document_title: str
    chunk_id: str
    chunk_index: int
    content: str
    tokens: int
    relevance_score: float = 0.0

    def __post_init__(self):
        """Validate required fields."""
        if not self.document_title:
            raise ValueError("document_title cannot be empty")
        if not self.content:
            raise ValueError("content cannot be empty")


@register_tool("visit", allow_overwrite=True)
class Visit(BaseTool):

    name = "visit"
    description = (
        "Tool for answering question using the provided document with specific document id."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The user's question to answer"
            },
            "document_id": {
                "type": "string",
                "description": "The document id of the document to search"
            }
        },
        "required": ["query", "document_id"],
    }

    # def __init__(self, cfg: Optional[dict] = None):
    #     cfg = cfg or {}
    #     super().__init__(cfg)

    #     self.llm = get_default_llm_client()
    #     self.max_context_tokens = self.llm.config.max_prompt_tokens

    #     self.ranker = RelevanceRanker(llm_client=self.llm)

    #     self.small_document_threshold = 20000
    #     self.rank_chunk_batch_size = int(os.getenv("RANK_CHUNK_BATCH_SIZE", 50))
    #     self.max_document_chunks = int(os.getenv("MAX_ASK_DOCUMENT_CHUNKS", 7))

    #     index_dir = os.getenv("INDEX_DIR", "./assets/Documents_index")  # 使用你的实际路径
    #     self.index_manager = DocumentIndexManager(index_dir=index_dir)

    #     # # 获取索引目录路径
    #     # index_dir = os.getenv("INDEX_DIR")
    #     # if not index_dir:
    #     # # 如果环境变量未设置，使用默认路径
    #     #     project_root = Path(__file__).parent.parent.parent
    #     #     index_dir = str(project_root / "data" / "document_indices")
    #     #     logger.warning(f"INDEX_DIR not set, using default: {index_dir}")

    #     # self.index_manager = DocumentIndexManager()
    #     self.index_manager.load_all_indices()
    #     # self.index_manager.load_all_chunks()

    #     # Cache for loaded indices and documents
    #     self.document_cache = {}
    #     self.chunk_cache = {}

    #     self._build_caches()

    #     # Log configuration
    #     self._log_initialization()

        # 完整的 __init__ 方法
    def __init__(self, cfg: Optional[dict] = None):
        cfg = cfg or {}
        super().__init__(cfg)

        self.llm = get_default_llm_client()
        self.max_context_tokens = self.llm.config.max_prompt_tokens

        self.ranker = RelevanceRanker(llm_client=self.llm)

        self.small_document_threshold = 20000
        self.rank_chunk_batch_size = int(os.getenv("RANK_CHUNK_BATCH_SIZE", 50))
        self.max_document_chunks = int(os.getenv("MAX_ASK_DOCUMENT_CHUNKS", 7))

    # 设置索引目录
        index_dir = os.getenv("INDEX_DIR", "assets/Documents_index")
        self.index_manager = DocumentIndexManager(index_dir)
    
    # 加载所有索引
        self.index_manager.load_all_indices()

    # 初始化缓存
        self.document_cache = {}
        self.chunk_cache = {}

    # 构建缓存
        self._build_caches()

    # 日志配置
        self._log_initialization()

    def _log_initialization(self) -> None:
        """Log initialization details."""
        message = (
            "Initialized Visist:\n"
            f"  {self.max_context_tokens=}\n"
            f"  {self.small_document_threshold=}\n"
            f"  {self.rank_chunk_batch_size=}\n"
            f"  {self.max_document_chunks=}\n"
        )
        logger.info(message)

    # def _build_caches(self) -> None:
    #     documents = self.index_manager.get_all_documents()
    #     for doc in documents:
    #         self.document_cache[doc["document_id"]] = doc
        
    #     chunks = self.index_manager.get_all_chunks()
    #     for chunk in chunks:
    #         self.chunk_cache[chunk["chunk_id"]] = chunk
   
   
   ###修改
    def _build_caches(self) -> None:
    # """构建文档和chunk缓存，适配DocumentIndexManager的结构"""
    
    # 获取所有已加载的索引
        all_indices = self.index_manager.get_all_indices()
    
        logger.info(f"构建缓存，共有 {len(all_indices)} 个索引")
    
        for index_path, index_data in all_indices.items():
            try:
            # 从索引数据中提取文档元数据
                doc_metadata = index_data.get("document_metadata", {})
            
            # 生成文档ID
                document_id = self._generate_document_id(doc_metadata, index_path)
            
            # 构建文档缓存条目
                document_entry = {
                    "document_id": document_id,
                    "title": doc_metadata.get("title", "Unknown"),
                    "path": doc_metadata.get("path", ""),
                    "content": self._load_document_content(doc_metadata.get("path", "")),
                    "chunks": []
                }
            
            # 处理chunks
                chunks_data = index_data.get("chunks", [])
                chunk_ids = []
            
                for i, chunk_data in enumerate(chunks_data):
                    chunk_id = f"{document_id}_chunk_{i}"
                
                    chunk_entry = {
                        "chunk_id": chunk_id,
                        "document_id": document_id,
                        "document_title": document_entry["title"],
                        "chunk_index": i,
                        "char_start": chunk_data.get("char_start", 0),
                        "char_end": chunk_data.get("char_end", 0),
                        "token_count": chunk_data.get("token_count", 0)
                    }   
                
                    self.chunk_cache[chunk_id] = chunk_entry
                    chunk_ids.append(chunk_id)
            
                document_entry["chunks"] = chunk_ids
                self.document_cache[document_id] = document_entry
            
                logger.debug(f"✓ 缓存文档: {document_entry['title']} ({len(chunk_ids)} chunks)")
            
            except Exception as e:
                logger.error(f"处理索引失败 {index_path}: {e}")
                continue
    
        logger.info(f"缓存构建完成: {len(self.document_cache)} 个文档, {len(self.chunk_cache)} 个chunks")

    def _generate_document_id(self, doc_metadata: Dict, index_path: str) -> str:
        """生成文档ID"""
    # 尝试从元数据中获取ID
        if "id" in doc_metadata:
            return str(doc_metadata["id"])
    
    # 或者从文件路径生成
        if "path" in doc_metadata:
            return Path(doc_metadata["path"]).stem
    
    # 最后从索引文件路径生成
        return Path(index_path).stem.replace("summary_", "")

    def _load_document_content(self, doc_path: str) -> str:
        """加载文档内容"""
        if not doc_path or not Path(doc_path).exists():
            logger.warning(f"文档路径不存在: {doc_path}")
            return ""
    
        try:
            path = Path(doc_path)
            if path.suffix.lower() == '.txt':
                return read_text(doc_path)
            elif path.suffix.lower() == '.pdf':
                return read_pdf(doc_path)
            elif path.suffix.lower() in ['.doc', '.docx']:
                return read_docx(doc_path)
            else:
                # 尝试作为文本文件读取
                with open(doc_path, 'r', encoding='utf-8') as f:
                    return f.read()
        except Exception as e:
            logger.error(f"加载文档内容失败 {doc_path}: {e}")
            return ""
###修改

    def _extract_raw_content(self, document_text: str, char_start: int, char_end: int,
                             include_context: bool = False) -> str:
        """Extract raw content from document using chunk location"""

        # Extract the main chunk
        content = document_text[char_start:char_end]

        if include_context:
            # Add surrounding context
            context_size = 500
            context_start = max(0, char_start - context_size)
            context_end = min(len(document_text), char_end + context_size)

            before_context = document_text[context_start:char_start]
            after_context = document_text[char_end:context_end]

            if before_context:
                content = f"[...{before_context}]\n\n{content}"
            if after_context:
                content = f"{content}\n\n[{after_context}...]"

        return content

    def _retrieve_relevant_content(self, question: str, document_id: str) -> List[Dict]:
        """Retrieve the most relevant raw content for answering the question."""
        all_chunks = self._collect_document_chunks(document_id)
        if not all_chunks:
            return []

        # Small documents: use all content; large documents: rank and select
        ranked_chunks = self._get_ranked_chunks(question, all_chunks)

        return self._build_retrieved_content(ranked_chunks)

    def _collect_document_chunks(self, document_id: str) -> List[Dict]:
        """Collect chunks with enriched metadata from document index."""
        if not document_id in self.document_cache:
            self._build_caches()

        document = self.document_cache.get(document_id, {})
        if not document:
            raise ValueError(f"Invalid document id {document_id}!")

        result = []
        chunks_id = document.get("chunks", [])
        for chunk_id in chunks_id:
            chunk_id = str(chunk_id)
            if not chunk_id in self.chunk_cache:
                self._build_caches()

            chunk = self.chunk_cache.get(chunk_id, {})
            if chunk:
                result.append(chunk)
            else:
                logger.warning(f"Missed chunk ({chunk_id=})")

        logger.info(f"Collected {len(result)} chunks total")
        return result

    def _get_ranked_chunks(self, question: str, chunks: List[Dict]) -> List[Tuple[Dict, float]]:
        """Get ranked chunks - all for small docs, top-k for large docs."""
        total_tokens = self._get_chunks_tokens(chunks)
        if total_tokens <= self.small_document_threshold:
            logger.info(f"Small document ({total_tokens} tokens), using all content")
            return [(chunk, 1.0) for chunk in chunks]

        logger.info(f"Large document ({total_tokens} tokens), ranking chunks")
        return self.ranker.rank_chunks(question, chunks, top_k=self.max_document_chunks)

    def _get_chunks_tokens(self, chunks: List[Dict]) -> int:
        """Get total tokens in chunks."""
        chunks_token_count = [chunk.get("token_count", 0) for chunk in chunks]
        return sum(chunks_token_count)

    def _build_retrieved_content(self, ranked_chunks: List[Tuple[Dict, float]]) -> List[RetrievedContent]:
        """Build retrieved content list within token budget."""
        logger.info("--- Retrieving chunks' content ---")

        retrieved = []
        total_tokens = 0

        for chunk, score in ranked_chunks:
            result = self._load_retrieved_content(chunk, score)
            if result is None:  # Skip failed chunks
                continue

            if total_tokens + result.tokens > self.max_context_tokens:
                logger.info(f"Token budget exceeded, stopping at {len(retrieved)} chunks")
                break

            retrieved.append(result)
            total_tokens += result.tokens

        logger.info(f"Total retrieved tokens: {total_tokens:,}")
        retrieved.sort(key=lambda x: x.chunk_index)

        return retrieved

    def _load_retrieved_content(self, chunk: Dict, score: float) -> Optional[RetrievedContent]:
        """Process a single chunk and return content entry or status."""
        chunk_content = self._load_chunk_raw_content(chunk)
        if not chunk_content:
            logger.warning(f"chunk content is empty ({chunk['chunk_id']})!")
            return None

        content_tokens = count_tokens(chunk_content)
        logger.info(
            f"  ✓ Chunk {chunk['chunk_id']} from '{chunk['document_title']}' "
            f"(score: {score:.3f}, tokens: {content_tokens})"
        )

        result = RetrievedContent(
            document_title=chunk['document_title'],
            chunk_index=chunk['chunk_index'],
            chunk_id=chunk['chunk_id'],
            content=chunk_content,
            tokens=content_tokens,
            relevance_score=score
            )
        return result

    def _load_chunk_raw_content(self, chunk: Dict) -> Optional[str]:
        """Load raw content for a specific chunk."""
        document_id = str(chunk.get("document_id"))
        if not document_id:
            logger.warning(f"Invalid document ID for chunk: {chunk.get('chunk_id')}!")
            return ""

        document = self.document_cache.get(document_id)
        if not document:
            self._build_caches()
            document = self.document_cache.get(document_id)

        content = document.get("content")
        if not content:
            "Invalid document content"

        return self._extract_raw_content(
            content,
            chunk['char_start'],
            chunk['char_end'],
            include_context=True
        )

    def _generate_answer(self, question: str, retrieved_content: List[RetrievedContent]) -> str:
        """Generate answer using retrieved content"""
        # Build context from retrieved content
        context_parts = []
        for i, content in enumerate(retrieved_content, 1):
            context_parts.append(
                f"[Source {i}] Document: {content.document_title}, Chunk {int(content.chunk_index) + 1}\n"
                f"{content.content}\n"
            )

        context = "\n" + "="*80 + "\n".join(context_parts)

        # Create prompt
        prompt = GENERATE_ANSWER_TEMPLATE.format(question=question, context=context)
        msgs = [{"role": "user", "content": prompt}]
        answer = self.llm.call(msgs, caller_name="GenerateAnswer")
        answer = remove_think_tag(answer)
        return answer.strip()

    def _format_final_response(self, question: str, answer: str,
                               retrieved_content: List[RetrievedContent]) -> Dict:
        """Format the final response with answer and metadata"""
        sources = []
        for content in retrieved_content:
            sources.append({
                'document': content.document_title,
                'chunk_id': content.chunk_id,
                'relevance_score': round(content.relevance_score, 3)
            })

        return {
            'question': question,
            'answer': answer,
            'sources': sources,
            'num_sources_used': len(sources),
            'total_tokens_retrieved': sum(c.tokens for c in retrieved_content)
        }

    # def call(self, params: Dict) -> Dict:
    #     """
    #     Answer a question using indexed documents with smart retrieval.

    #     Args:
    #         params: Dictionary with question and optional parameters

    #     Returns:
    #         Dictionary with answer, sources, and metadata
    #     """
    #     try:
    #         if not isinstance(params, dict):
    #             return f"{self.name.upper()} Invalid request format: Input must be a JSON object containing 'query' field"

    #         query = params.get("query", "")
    #         if not query:
    #             return f"{self.name.upper()} Invalid request format: 'query' field is required and cannot be empty"

    #         document_id = params.get("document_id", "")
    #         if not document_id:
    #             return f"{self.name.upper()} Invalid request format: 'document_id' field is required and cannot be empty"

    #         logger.info(f"{'='*80}")
    #         logger.info(f"Question: {query}")
    #         logger.info(f"{'='*80}")

    #         # if not self.index_manager.document_indices_cache:
    #         #     return f"{self.name.upper()} No document indices loaded. Check INDEX_DIR environment variable."

    #         # 正确的代码
        
    #         all_indices = self.index_manager.get_all_indices()
    #         if not all_indices:
    #             return f"{self.name.upper()} No document indices loaded. Check INDEX_DIR environment variable."
    #     # except Exception as e:
    #     #     return f"{self.name.upper()} Error accessing indices: {str(e)}"

    #         logger.info(f"Loaded indices: {len(self.index_manager.document_indices_cache)}, documents: {len(self.document_cache)}")

    #         # Retrieve relevant content
    #         retrieved_content = self._retrieve_relevant_content(query, document_id)

    #         # Generate answer
    #         logger.info("--- Generating answer ---")
    #         answer = self._generate_answer(query, retrieved_content)

    #         # Format response
    #         response = self._format_final_response(query, answer, retrieved_content)

    #         logger.info(f"{'='*80}")
    #         logger.info("✓ Answer generated successfully!")
    #         logger.info(f"  Sources used: {response['num_sources_used']}")
    #         logger.info(f"  Tokens retrieved: {response['total_tokens_retrieved']:,}")
    #         logger.info(f"{'='*80}")

    #         return json.dumps(response, indent=2)

    #     except Exception as e:
    #         error_msg = f"Error during question answering: {str(e)}"
    #         logger.error(f"❌ {error_msg}")
    #         import traceback
    #         traceback.print_exc()
    #         return {"error": error_msg}
    def call(self, params: Dict) -> Dict:
        """
        Answer a question using indexed documents with smart retrieval.

        Args:
        params: Dictionary with question and optional parameters

        Returns:
        Dictionary with answer, sources, and metadata
        """
        try:
            if not isinstance(params, dict):
                return f"{self.name.upper()} Invalid request format: Input must be a JSON object containing 'query' field"

            query = params.get("query", "")
            if not query:
                return f"{self.name.upper()} Invalid request format: 'query' field is required and cannot be empty"

            document_id = params.get("document_id", "")
            if not document_id:
                return f"{self.name.upper()} Invalid request format: 'document_id' field is required and cannot be empty"

            logger.info(f"{'='*80}")
            logger.info(f"Question: {query}")
            logger.info(f"{'='*80}")

        # 检查索引是否加载
            try:
                all_indices = self.index_manager.get_all_indices()
                if not all_indices:
                    return f"{self.name.upper()} No document indices loaded. Check INDEX_DIR environment variable."
            except Exception as e:
                return f"{self.name.upper()} Error accessing indices: {str(e)}"

        # 修复这一行：使用 all_indices 而不是 document_indices_cache
            logger.info(f"Loaded indices: {len(all_indices)}, documents: {len(self.document_cache)}")

        # Retrieve relevant content
            retrieved_content = self._retrieve_relevant_content(query, document_id)

        # Generate answer
            logger.info("--- Generating answer ---")
            answer = self._generate_answer(query, retrieved_content)

        # Format response
            response = self._format_final_response(query, answer, retrieved_content)

            logger.info(f"{'='*80}")
            logger.info("✓ Answer generated successfully!")
            logger.info(f"  Sources used: {response['num_sources_used']}")
            logger.info(f"  Tokens retrieved: {response['total_tokens_retrieved']:,}")
            logger.info(f"{'='*80}")

            return json.dumps(response, indent=2)

        except Exception as e:
            error_msg = f"Error during question answering: {str(e)}"
            logger.error(f"❌ {error_msg}")
            import traceback
            traceback.print_exc()
            return {"error": error_msg}

# def main():
#     """Test the SearchDocByEmbed tool."""
#     tool = Visit()

#     # Test cases
#     test_cases = [
#         {
#             "query": "What's shadow KV?",
#             "document_id": "4",
#             "top_k": 5
#         }
#     ]

#     logger.info("=" * 80)
#     logger.info("Testing Visit Tool")
#     logger.info("=" * 80)

#     for i, params in enumerate(test_cases, 1):
#         logger.info(f"\n--- Test Case {i} ---")
#         logger.info(f"Parameters: {params}")
#         result = tool.call(params)
#         logger.info(f"\nResult:\n{result}")
#         logger.info("-" * 80)


def main():
    """Test the Visit tool."""
    import os
    
    # 设置索引目录
    os.environ["INDEX_DIR"] = "assets/Documents_index"
    
    try:
        tool = Visit()
        print("✓ Visit工具初始化成功!")
        
        # 显示可用的文档ID
        print(f"\n=== 可用的文档ID ===")
        if tool.document_cache:
            for doc_id, doc_info in tool.document_cache.items():
                print(f"ID: {doc_id} | 标题: {doc_info['title']}")
        else:
            print("❌ 没有找到任何文档")
            return
        
        # 使用实际存在的文档ID进行测试
        available_ids = list(tool.document_cache.keys())
        test_doc_id = available_ids[0]  # 使用第一个可用的ID
        
        print(f"\n=== 使用文档ID: {test_doc_id} 进行测试 ===")
        
        test_cases = [
            {
                "query": "What's the main content of this document?",
                "document_id": test_doc_id  # 使用实际存在的ID
            }
        ]

        for i, params in enumerate(test_cases, 1):
            print(f"\n--- Test Case {i} ---")
            print(f"Parameters: {params}")
            result = tool.call(params)
            print(f"\nResult:\n{result}")
            print("-" * 80)
            
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()



# if __name__ == "__main__":
#     main()
