import os
import json
from typing import List, Tuple, Optional, Union, Dict, Any
from pathlib import Path
from dataclasses import dataclass, asdict

from qwen_agent.tools.base import BaseTool, register_tool

from deepresearch.utilities.logs import get_logger
from deepresearch.agentic_doc_search.vector_store import VectorStore

logger = get_logger(__file__)

# Constants
class SearchConfig:
    """Configuration constants for search operations."""
    DEFAULT_TOP_K = 10
    MIN_TOP_K = 1
    MAX_TOP_K = 40

    # Configuration constants
    DEFAULT_INDEX_DIR = "."
    DEFAULT_EMBEDDING_MODEL = "bge-m3"
    DEFAULT_COLLECTION_NAME = "paper_abstracts"


@dataclass
class SearchResult:
    """Represents a single search result."""
    abstract: str
    path: str
    title: str
    relevance: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation with rounded relevance."""
        result = asdict(self)
        result['relevance'] = round(self.relevance, 4)
        return result


@register_tool("search_doc_by_embed", allow_overwrite=True)
class SearchDocByEmbed(BaseTool):
    """Tool for searching documents using embedding-based similarity."""

    name = "search_doc_by_embed"

    description = (
        "⚡ FAST vector search using abstract embeddings - typically completes in <1 second. "
        "Uses pre-computed document embeddings for instant similarity matching. "
        "**Performance scales well with corpus size.**"
        "\n\n**When to use:**"
        "\n- Simple, focused queries about specific topics or concepts"
        "\n- Keyword-based searches or named entity lookups"
        "\n- Exploratory searches to quickly find relevant documents"
        "\n- When speed is critical (recommended as first search approach)"
        "\n- As a first-pass search before using more precise tools"
        "\n\n**Performance:** Very fast (~1 second), constant time regardless of corpus size"
        "\n**Trade-offs:** Fast and efficient, but works on abstracts only and may miss subtle semantic nuances"
        "\n\n**Examples:** 'neural networks', 'CEO compensation', "
        "'papers about renewable energy', 'transformer architecture'"
    )

    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "A clear, focused search query. Works best with: "
                    "specific topics, keywords, named entities, or straightforward questions. "
                    "Keep it concise for better embedding matching. "
                    "Examples: 'attention mechanism', 'Q4 2023 earnings', 'BERT model'"
                ),
                "minLength": 1,
                "maxLength": 500
            },
            "top_k": {
                "type": "integer",
                "description": "Number of top relevant documents to return",
                "default": SearchConfig.DEFAULT_TOP_K,
                "minimum": SearchConfig.MIN_TOP_K,
                "maximum": SearchConfig.MAX_TOP_K
            }
        },
        "required": ["query"],
    }

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        """
        Initialize the SearchDocByEmbed tool.

        Args:
            cfg: Configuration dictionary with optional keys:
                - index_dir: Directory containing the vector store
                - embedding_model: Name of the embedding model to use
                - collection_name: Name of the vector store collection
        """
        cfg = cfg or {}
        super().__init__(cfg)

        # Configuration
        index_root_dir = cfg.get(
            "index_dir",
            os.getenv("DOCUMENT_INDEX_DIR", SearchConfig.DEFAULT_INDEX_DIR)
        )
        self.persist_directory = Path(index_root_dir) / "chroma_db"
        self.embedding_model = cfg.get("embedding_model", SearchConfig.DEFAULT_EMBEDDING_MODEL)
        self.collection_name = cfg.get("collection_name", SearchConfig.DEFAULT_COLLECTION_NAME)

        # Initialize vector store
        self.vector_store = self._initialize_vector_store()

        # Log configuration
        self._log_initialization()

    def _log_initialization(self) -> None:
        """Log initialization details."""
        logger.info("Initialized SearchDocByEmbed:")
        logger.info(f"  persist_directory={self.persist_directory}")
        logger.info(f"  embedding_model={self.embedding_model}")
        logger.info(f"  collection_name={self.collection_name}")
        logger.info(f"  vector_store_initialized={self.vector_store is not None}")

    def _initialize_vector_store(self) -> Optional[VectorStore]:
        """
        Initialize the vector store if it exists and contains documents.

        Returns:
            VectorStore instance if successful, None otherwise
        """
        if not self.persist_directory.exists():
            logger.warning(f"Persist directory does not exist: {self.persist_directory}")
            return None

        try:
            vector_store = VectorStore(
                embedding_model=self.embedding_model,
                collection_name=self.collection_name,
                persist_directory=self.persist_directory
            )

            # Check if collection has documents
            current_count = vector_store.collection.count()
            if current_count > 0:
                logger.info(f"Found document abstract index with {current_count} chunks")
                return vector_store
            else:
                logger.warning("Document abstract index exists but is empty")
                return None

        except Exception as e:
            logger.error(f"Failed to initialize vector store: {e}", exc_info=True)
            return None

    def _rag_rank_documents(self, query: str, k: int) -> List[SearchResult]:
        """
        Retrieve and rank documents using RAG approach.

        Args:
            query: Search query
            k: Number of top documents to retrieve

        Returns:
            List of SearchResult objects for relevant documents
        """
        if not self.vector_store:
            logger.warning("Vector store not available")
            return []

        try:
            logger.info(f"Retrieving top {k} relevant documents by abstract embeddings")
            chunks = self.vector_store.search(query, k=k)

            results = []
            for chunk in chunks:
                try:
                    result = SearchResult(
                        abstract=chunk.get("content", ""),
                        path=chunk.get("metadata", {}).get("file_path", ""),
                        title=chunk.get("metadata", {}).get("title", ""),
                        relevance=1 - chunk.get("distance", 1)
                    )
                    results.append(result)
                except Exception as e:
                    logger.warning(f"Failed to process chunk: {e}")
                    continue

            logger.info(f"Successfully processed {len(results)} documents")
            return results

        except Exception as e:
            logger.error(f"Error during document retrieval: {e}", exc_info=True)
            return []

    def search(self, query: str, top_k: int = SearchConfig.DEFAULT_TOP_K) -> Union[List[SearchResult], str]:
        """
        Execute document search.

        Args:
            query: Search query string
            top_k: Number of results to return

        Returns:
            List of SearchResult objects or error message string
        """
        if not query or not query.strip():
            return "[Search] Error: Query cannot be empty"

        if not self.vector_store:
            return "[Search] Error: Vector store not initialized. Please ensure documents are indexed."

        logger.info(f"Searching for: '{query}' (top_k={top_k})")
        logger.info("--- Using vector store to rank documents ---")

        results = self._rag_rank_documents(query, top_k)

        if not results:
            return "[Search] No relevant documents found"

        return results

    def _parse_params(
        self,
        params: Union[str, dict]
    ) -> Tuple[str, int]:
        """
        Parse and validate input parameters.

        Args:
            params: Input parameters as string or dict

        Returns:
            Tuple of (query, top_k, filter_papers)

        Raises:
            ValueError: If parameters are invalid
        """
        try:
            params_dict = self._parse_params_to_dict(params)

            query = self._validate_query(params_dict)
            top_k = self._validate_top_k(params_dict)

            return query, top_k

        except ValueError:
            raise
        except Exception as e:
            logger.error(f"Unexpected error parsing parameters: {e}", exc_info=True)
            raise ValueError(f"Unexpected error: {str(e)}")

    def _parse_params_to_dict(self, params: Union[str, dict]) -> dict:
        """Convert params to dictionary format."""
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON format: {str(e)}")

        if not isinstance(params, dict):
            raise ValueError("Parameters must be a JSON object or dictionary")

        return params

    def _validate_query(self, params: dict) -> str:
        """Validate and extract query parameter."""
        query = params.get("query", "").strip()
        if not query:
            raise ValueError("'query' parameter is required and cannot be empty")
        return query

    def _validate_top_k(self, params: dict) -> int:
        """Validate and extract top_k parameter."""
        try:
            top_k = int(params.get("top_k", SearchConfig.DEFAULT_TOP_K))
        except (ValueError, TypeError):
            raise ValueError("'top_k' must be an integer")

        if not (SearchConfig.MIN_TOP_K <= top_k <= SearchConfig.MAX_TOP_K):
            raise ValueError(
                f"'top_k' must be between {SearchConfig.MIN_TOP_K} "
                f"and {SearchConfig.MAX_TOP_K}"
            )

        return top_k

    def _format_response(
        self,
        query: str,
        top_k: int,
        response: Union[List[SearchResult], str]
    ) -> str:
        """
        Format the search response.

        Args:
            query: Original search query
            top_k: Requested number of results
            response: Search results or error message

        Returns:
            Formatted response string
        """
        if isinstance(response, str):
            return response

        if isinstance(response, list):
            if not response:
                return "[Search] No documents found"

            formatted_results = json.dumps({
                "query": query,
                "top_k": top_k,
                "results_count": len(response),
                "documents": [result.to_dict() for result in response]
            }, indent=2, ensure_ascii=False)

            return f"[Search] Found {len(response)} relevant documents:\n{formatted_results}"

        return "[Search] Error: Unexpected response format"

    def call(self, params: Union[str, dict]) -> str:
        """
        Main entry point for the tool.

        Args:
            params: Dictionary or JSON string containing 'query' and optional 'top_k'

        Returns:
            Search results as formatted string
        """
        # Parse parameters
        try:
            query, top_k = self._parse_params(params)
        except ValueError as e:
            return f"[Search] Error: {e}"

        # Execute search
        try:
            response = self.search(query, top_k)
        except Exception as e:
            logger.error(f"Search execution failed: {e}", exc_info=True)
            return f"[Search] Error: Search failed - {e}"

        # Format and return response
        return self._format_response(query, top_k, response)

def main():
    """Test the SearchDocByEmbed tool."""
    # Example configuration
    config = {
        "index_dir": os.getenv("DOCUMENT_INDEX_DIR", "."),
        "embedding_model": "bge-m3",
        "collection_name": "paper_abstracts",
    }

    tool = SearchDocByEmbed(cfg=config)

    # Test cases
    test_cases = [
        {
            "query": "What's shadow KV?",
            "top_k": 5
        }
    ]

    logger.info("=" * 80)
    logger.info("Testing SearchDocByEmbed Tool")
    logger.info("=" * 80)

    for i, params in enumerate(test_cases, 1):
        logger.info(f"\n--- Test Case {i} ---")
        logger.info(f"Parameters: {params}")
        result = tool.call(params)
        logger.info(f"\nResult:\n{result}")
        logger.info("-" * 80)

if __name__ == "__main__":
    main()
