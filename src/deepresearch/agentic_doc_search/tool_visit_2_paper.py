import os
import json
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass

from qwen_agent.tools.base import BaseTool, register_tool

from deepresearch.utilities.logs import get_logger
from deepresearch.utilities.llm import count_tokens, get_default_llm_client, remove_think_tag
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
    document_id: str = ""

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
        "Tool for answering a question using two provided documents by their document ids."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The user's question to answer"
            },
            "document_ids": {
                "type": "array",
                "description": "Two document ids of the documents to search, in order",
                "items": {"type": "string"},
                "minItems": 2,
                "maxItems": 2
            }
        },
        "required": ["query", "document_ids"],
    }

    def __init__(self, cfg: Optional[dict] = None):
        cfg = cfg or {}
        super().__init__(cfg)

        self.llm = get_default_llm_client()
        self.max_context_tokens = self.llm.config.max_prompt_tokens

        self.ranker = RelevanceRanker(llm_client=self.llm)

        self.small_document_threshold = 20000
        self.rank_chunk_batch_size = int(os.getenv("RANK_CHUNK_BATCH_SIZE", 50))
        self.max_document_chunks = int(os.getenv("MAX_ASK_DOCUMENT_CHUNKS", 7))

        self.index_manager = DocumentIndexManager()
        self.index_manager.load_all_document_indices()
        self.index_manager.load_all_chunks()

        self.document_cache: Dict[str, Dict] = {}
        self.chunk_cache: Dict[str, Dict] = {}

        self._build_caches()
        self._log_initialization()

    def _log_initialization(self) -> None:
        """Log initialization details."""
        message = (
            "Initialized Visit:\n"
            f"  max_context_tokens={self.max_context_tokens}\n"
            f"  small_document_threshold={self.small_document_threshold}\n"
            f"  rank_chunk_batch_size={self.rank_chunk_batch_size}\n"
            f"  max_document_chunks={self.max_document_chunks}\n"
        )
        logger.info(message)

    def _build_caches(self) -> None:
        documents = self.index_manager.get_all_documents()
        for doc in documents:
            self.document_cache[str(doc["document_id"])] = doc

        chunks = self.index_manager.get_all_chunks()
        for chunk in chunks:
            self.chunk_cache[str(chunk["chunk_id"])] = chunk

    def _extract_raw_content(self, document_text: str, char_start: int, char_end: int,
                             include_context: bool = False) -> str:
        """Extract raw content from document using chunk location"""

        content = document_text[char_start:char_end]

        if include_context:
            context_size = 500
            context_start = max(0, char_start - context_size)
            context_end = min(len(document_text), char_end + context_size)

            before_context = document_text[context_start:char_start]
            after_context = document_text[char_end:context_end]

            if before_context:
                content = f"[{before_context}...]\n\n{content}"
            if after_context:
                content = f"{content}\n\n[{after_context}...]"

        return content

    def _retrieve_relevant_content(self, question: str, document_ids: List[str]) -> List[Dict]:
        """Retrieve the most relevant raw content across the provided documents."""
        ranked_chunks: List[Tuple[Dict, float]] = []

        for doc_id in document_ids:
            all_chunks = self._collect_document_chunks(doc_id)
            if not all_chunks:
                logger.warning(f"No chunks found for document_id={doc_id}")
                continue

            ranked = self._get_ranked_chunks(question, all_chunks)
            ranked_chunks.extend(ranked)

        if not ranked_chunks:
            return []

        ranked_chunks.sort(key=lambda x: x[1], reverse=True)
        return self._build_retrieved_content(ranked_chunks)

    def _collect_document_chunks(self, document_id: str) -> List[Dict]:
        """Collect chunks with enriched metadata from document index."""
        if document_id not in self.document_cache:
            self._build_caches()

        document = self.document_cache.get(document_id, {})
        if not document:
            raise ValueError(f"Invalid document id {document_id}!")

        result = []
        chunks_id = document.get("chunks", [])
        for chunk_id in chunks_id:
            chunk_key = str(chunk_id)
            if chunk_key not in self.chunk_cache:
                self._build_caches()

            chunk = self.chunk_cache.get(chunk_key, {})
            if chunk:
                result.append(chunk)
            else:
                logger.warning(f"Missed chunk (chunk_id={chunk_key})")

        logger.info(f"Collected {len(result)} chunks total for document_id={document_id}")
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

        retrieved: List[RetrievedContent] = []
        total_tokens = 0

        for chunk, score in ranked_chunks:
            result = self._load_retrieved_content(chunk, score)
            if result is None:
                continue

            if total_tokens + result.tokens > self.max_context_tokens:
                logger.info(f"Token budget exceeded, stopping at {len(retrieved)} chunks")
                break

            retrieved.append(result)
            total_tokens += result.tokens

        logger.info(f"Total retrieved tokens: {total_tokens:,}")
        retrieved.sort(key=lambda x: (x.document_id, x.chunk_index))

        return retrieved

    def _load_retrieved_content(self, chunk: Dict, score: float) -> Optional[RetrievedContent]:
        """Process a single chunk and return content entry or status."""
        chunk_content = self._load_chunk_raw_content(chunk)
        if not chunk_content:
            logger.warning(f"Chunk content is empty ({chunk.get('chunk_id')})!")
            return None

        content_tokens = count_tokens(chunk_content)
        logger.info(
            f"  Chunk {chunk.get('chunk_id')} from '{chunk.get('document_title')}' "
            f"(score: {score:.3f}, tokens: {content_tokens})"
        )

        return RetrievedContent(
            document_title=chunk.get('document_title', ''),
            document_id=str(chunk.get('document_id', '')),
            chunk_index=chunk.get('chunk_index', 0),
            chunk_id=str(chunk.get('chunk_id', '')),
            content=chunk_content,
            tokens=content_tokens,
            relevance_score=score
        )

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

        content = document.get("content") if document else None
        if not content:
            logger.warning(f"Invalid document content for document_id={document_id}")
            return ""

        return self._extract_raw_content(
            content,
            chunk['char_start'],
            chunk['char_end'],
            include_context=True
        )

    def _generate_answer(self, question: str, retrieved_content: List[RetrievedContent]) -> str:
        """Generate answer using retrieved content"""
        context_parts = []
        for i, content in enumerate(retrieved_content, 1):
            context_parts.append(
                f"[Source {i}] Document: {content.document_title} (ID: {content.document_id}), Chunk {int(content.chunk_index) + 1}\n"
                f"{content.content}\n"
            )

        context = "\n" + "="*80 + "\n".join(context_parts)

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
                'document_id': content.document_id,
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

            document_ids = params.get("document_ids", [])
            if not isinstance(document_ids, (list, tuple)) or len(document_ids) < 2:
                return f"{self.name.upper()} Invalid request format: 'document_ids' field must contain two document ids"

            document_ids = [str(doc_id) for doc_id in document_ids[:2]]

            logger.info(f"{'='*80}")
            logger.info(f"Question: {query}")
            logger.info(f"Document IDs: {document_ids}")
            logger.info(f"{'='*80}")

            if not self.index_manager.document_indices_cache:
                return f"{self.name.upper()} No document indices loaded. Check INDEX_DIR environment variable."

            logger.info(f"Loaded indices: {len(self.index_manager.document_indices_cache)}, documents: {len(self.document_cache)}")

            retrieved_content = self._retrieve_relevant_content(query, document_ids)

            logger.info("--- Generating answer ---")
            answer = self._generate_answer(query, retrieved_content)

            response = self._format_final_response(query, answer, retrieved_content)

            logger.info(f"{'='*80}")
            logger.info("Answer generated successfully!")
            logger.info(f"  Sources used: {response['num_sources_used']}")
            logger.info(f"  Tokens retrieved: {response['total_tokens_retrieved']:,}")
            logger.info(f"{'='*80}")

            return json.dumps(response, indent=2)

        except Exception as e:
            error_msg = f"Error during question answering: {str(e)}"
            logger.error(error_msg)
            import traceback
            traceback.print_exc()
            return {"error": error_msg}

def main():
    """Test the Visit tool."""
    tool = Visit()

    test_cases = [
        {
            "query": "What's shadow KV?",
            "document_ids": ["4", "5"],
            "top_k": 5
        }
    ]

    logger.info("=" * 80)
    logger.info("Testing Visit Tool")
    logger.info("=" * 80)

    for i, params in enumerate(test_cases, 1):
        logger.info(f"\n--- Test Case {i} ---")
        logger.info(f"Parameters: {params}")
        result = tool.call(params)
        logger.info(f"\nResult:\n{result}")
        logger.info("-" * 80)
        logger.info("-" * 80)

if __name__ == "__main__":
    main()
