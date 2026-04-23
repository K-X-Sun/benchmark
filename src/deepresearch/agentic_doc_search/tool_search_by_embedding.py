import os
import json

import ollama

from typing import List, Tuple, Optional, Union, Dict, Any
from pathlib import Path
from dataclasses import dataclass, asdict

from qwen_agent.tools.base import BaseTool, register_tool
from qdrant_client import QdrantClient

from deepresearch import ASSETS_PATH
from deepresearch.utilities.logs import get_logger


logger = get_logger(__file__)

# Constants
class SearchConfig:
    """Configuration constants for search operations."""
    DEFAULT_TOP_K = 10
    MIN_TOP_K = 1
    MAX_TOP_K = 40
    DEFAULT_RELEVANCE_THRESHOLD = 0.2

    # Configuration constants
    DEFAULT_EMBEDDING_MODEL = "bge-m3"


@dataclass
class SearchResult:
    """Represents a single search result."""
    document_id: str
    abstract: str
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
                - embedding_model: Name of the embedding model to use
                - collection_name: Name of the vector store collection
        """
        cfg = cfg or {}
        super().__init__(cfg)

        self.ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.embedding_model = SearchConfig.DEFAULT_EMBEDDING_MODEL
        self.relevance_threshold = SearchConfig.DEFAULT_RELEVANCE_THRESHOLD

        try:
            # Initialize Ollama client with custom host
            from ollama import Client
            self.ollama_client = Client(host=self.ollama_host)

            # Test the model with a simple embedding
            self.ollama_client.embeddings(model=self.embedding_model, prompt="test")
            logger.info("Ollama embedding model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Ollama model '{self.embedding_model}' from {self.ollama_host}: {e}")
            logger.info(f"Make sure to run: ollama pull {self.embedding_model}")
            logger.info(f"Or set OLLAMA_HOST environment variable to your Ollama endpoint")
            raise

        self.qdrant_url = os.getenv("QDRANT_URL", None)
        if not self.qdrant_url:
            logger.error("Qdrant server must be set!")
            raise ValueError("Qdrant server must be set!")

        self.collection_name = "PaperDocument"
        self.qdrant_client = QdrantClient(url=self.qdrant_url)

        # Log configuration
        self._log_initialization()

    def _log_initialization(self) -> None:
        """Log initialization details."""
        message = (
            "Initialized SearchDocByEmbed:\n"
            f"  {self.relevance_threshold=}\n"
            f"  {self.ollama_host=}\n"
            f"  {self.embedding_model=}\n"
            f"  {self.qdrant_url=}\n"
            f"  {self.collection_name=}\n"
        )
        logger.info(message)

    def _rag_rank_documents(self, query: str, k: int) -> List[SearchResult]:
        """
        Retrieve and rank documents using RAG approach.

        Args:
            query: Search query
            k: Number of top documents to retrieve

        Returns:
            List of SearchResult objects for relevant documents
        """
        if not self.qdrant_client:
            logger.warning("Qdrant Client not available")
            return []

        try:
            logger.info(f"Retrieving top {k} relevant documents by abstract embeddings")
            # Generate query embedding using Ollama 
            response = self.ollama_client.embeddings(
                model=self.embedding_model,
                prompt=query
            )
            query_embedding = response['embedding']

            # Search Qdrant database
            search_results = self.qdrant_client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                limit=k,
                with_payload=True,
                with_vectors=False
            )

            # Extract documents from search results
            documents = []
            for result in search_results:
                if not result.payload:
                    logger.warning(f"Invalid Qdrant result: {result}!")
                    continue

                doc = {**result.payload}
                doc["document_id"] = result.id
                doc["relevance"] = result.score
                documents.append(doc)

            logger.info(f"Successfully retrieved {len(documents)} documents")
            return documents

        except Exception as e:
            logger.error(f"Error searching Qdrant database: {e}", exc_info=True)
            return []

    def _doc_to_search_result(self, doc: Dict, relevance: float) -> SearchResult:
        """Convert a document dictionary to a SearchResult object."""
        return SearchResult(
            document_id=doc.get("document_id", ""),
            abstract=doc.get("abstract", ""),
            title=doc.get("title", "unknown"),
            relevance=relevance
        )

    def _create_search_results(
        self,
        ranked_docs: List[Tuple[Dict, float]],
        top_k: int
    ) -> List[SearchResult]:
        """
        Convert ranked documents to SearchResult objects.

        Args:
            ranked_docs: List of (document, score) tuples
            top_k: Maximum number of results to return

        Returns:
            List of SearchResult objects above relevance threshold
        """
        results = []
        logger.info(
            f"Filtering documents with relevance < {self.relevance_threshold}"
        )

        for doc in ranked_docs[:top_k]:
            relevance = doc["relevance"]
            if relevance < self.relevance_threshold:
                doc_title = doc.get('document_metadata', {}).get('title', 'Unknown')
                logger.debug(
                    f"Skipping document '{doc_title}' "
                    f"(relevance {relevance:.3f} < threshold {self.relevance_threshold})"
                )
                continue

            search_result = self._doc_to_search_result(doc, relevance)
            results.append(search_result)

        return results

    def search(self, query: str, top_k: int = SearchConfig.DEFAULT_TOP_K) -> Union[List[SearchResult], str]:
        """
        Execute document search.

        Args:
            query: Search query string
            top_k: Number of results to return

        Returns:
            List of SearchResult objects ordered by relevance or error message string
        """
        if not query or not query.strip():
            return "[Search] Error: Query cannot be empty"

        if not self.qdrant_client:
            return "[Search] Error: Qdrant client not initialized."

        logger.info(f"Searching for: '{query}' (top_k={top_k})")
        logger.info("--- Using vector store to rank documents ---")

        ranked_docs = self._rag_rank_documents(query, top_k)
        if not ranked_docs:
            return "[Search] No relevant documents found"

        # Convert to SearchResult objects
        return self._create_search_results(ranked_docs, top_k)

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
        Format the search response for output.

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
            return self._format_search_results(query, top_k, response)

        return "[Search] Error: Unexpected response format"

    def _format_search_results(
        self,
        query: str,
        top_k: int,
        results: List[SearchResult]
    ) -> str:
        """Format search results as JSON string."""
        if not results:
            return "[Search] No documents found"

        formatted_results = json.dumps(
            {
                "query": query,
                "top_k": top_k,
                "results_count": len(results),
                "documents": [result.to_dict() for result in results]
            },
            indent=2,
            ensure_ascii=False
        )

        return f"[Search] Found {len(results)} relevant documents:\n{formatted_results}"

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
    tool = SearchDocByEmbed()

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
