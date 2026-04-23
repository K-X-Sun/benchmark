import os
import json
from typing import List, Tuple, Optional, Union, Dict, Any
from pathlib import Path
from dataclasses import dataclass, asdict
import pickle
import numpy as np

from qwen_agent.tools.base import BaseTool, register_tool
from rank_bm25 import BM25Okapi
# import jieba

from deepresearch.utilities.logs import get_logger

logger = get_logger(__file__)

# Constants
class SearchConfig:
    """Configuration constants for BM25 search operations."""
    DEFAULT_TOP_K = 10
    MIN_TOP_K = 1
    MAX_TOP_K = 40

    # Score threshold for filtering results (0-1 range after normalization)
    DEFAULT_SCORE_THRESHOLD = 0.1

    # Configuration constants
    DEFAULT_INDEX_DIR = Path(os.getenv("DOCUMENT_INDEX_DIR", ".")) / "bm25_index"
    BM25_INDEX_FILENAME = "bm25_index.pkl"
    DOCUMENTS_FILENAME = "documents.pkl"

@dataclass
class SearchResult:
    """Represents a single BM25 search result."""
    abstract: str
    path: str
    title: str
    score: float
    raw_score: float  # Keep original score for debugging

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation with rounded score."""
        result = asdict(self)
        result['score'] = f"Normalized (0-1): {round(self.score, 4)}"
        result['raw_score'] = f"Original BM25: {round(self.raw_score, 4)}"
        return result

def bm25_tokenize(text: str) -> List[str]:
    """
    Tokenize text based on language setting.

    Args:
        text: Text to tokenize

    Returns:
        List of tokens
    """
    if not text or not text.strip():
        return []

    text = text.lower().strip()

    # if self.language == "zh":
    #     # Chinese tokenization using jieba
    #     tokens = list(jieba.cut_for_search(text))
    # else:
        # English tokenization (simple whitespace and punctuation)
        # Remove common punctuation and split
    import re
    text = re.sub(r'[^\w\s]', ' ', text)
    tokens = text.split()

    # Filter out empty tokens and very short tokens
    tokens = [t.strip() for t in tokens if t.strip() and len(t.strip()) > 1]

    return tokens

@register_tool("search_doc_by_bm25", allow_overwrite=True)
class SearchDocByBM25(BaseTool):
    """Tool for searching documents using BM25 keyword-based ranking."""

    name = "search_doc_by_bm25"

    description = (
        "🎯 PRECISE keyword-based search using BM25 algorithm - typically completes in <2 seconds. "
        "Uses term frequency and document frequency for exact keyword matching. "
        "**Better than embedding search for specific terms, names, and technical keywords.**"
        "\n\n**When to use:**"
        "\n- Searching for specific technical terms, acronyms, or jargon"
        "\n- Looking for exact phrases or specific terminology"
        "\n- Queries with rare or unique keywords"
        "\n- When embedding search fails to find relevant results"
        "\n- Searches involving proper nouns, product names, or specific entities"
        "\n- Multi-keyword queries where all terms should be present"
        "\n\n**Performance:** Fast (~1-2 seconds), scales linearly with corpus size"
        "\n**Trade-offs:** More precise for keyword matching but less semantic understanding than embeddings"
        "\n\n**Examples:** 'transformer attention mechanism', 'BERT fine-tuning', "
        "'quarterly revenue growth', 'COVID-19 vaccine efficacy', 'ResNet architecture'"
    )

    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "A keyword-focused search query. Works best with: "
                    "specific technical terms, exact phrases, acronyms, proper nouns, "
                    "or multiple important keywords. Can include multiple terms for better precision. "
                    "Examples: 'attention mechanism transformer', 'SARS-CoV-2 spike protein', "
                    "'gradient descent optimization'"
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
        Initialize the SearchDocByBM25 tool.

        Args:
            cfg: Configuration dictionary with optional keys:
                - index_dir: Directory containing the BM25 index and documents cache
                - language: Language for tokenization ('en' or 'zh', default: 'en')
                - score_threshold: Default score threshold for filtering results
        """
        cfg = cfg or {}
        super().__init__(cfg)

        # Configuration
        index_dir = Path(cfg.get("index_dir", SearchConfig.DEFAULT_INDEX_DIR))
        self.bm25_path = index_dir / SearchConfig.BM25_INDEX_FILENAME
        self.documents_path = index_dir / SearchConfig.DOCUMENTS_FILENAME
        self.language = cfg.get("language", "en")  # 'en' for English, 'zh' for Chinese
        self.score_threshold = cfg.get(
            "score_threshold",
            SearchConfig.DEFAULT_SCORE_THRESHOLD
        )

        # BM25 components
        self.bm25: Optional[BM25Okapi] = None
        self.documents: List[Dict[str, Any]] = []

        # Initialize BM25 index
        self._initialize_bm25_index()

        # Log configuration
        self._log_initialization()

    def _log_initialization(self) -> None:
        """Log initialization details."""
        logger.info("Initialized SearchDocByBM25:")
        logger.info(f"  bm25_path={self.bm25_path}")
        logger.info(f"  documents_path={self.documents_path}")
        logger.info(f"  language={self.language}")
        logger.info(f"  score_threshold={self.score_threshold}")
        logger.info(f"  bm25_initialized={self.bm25 is not None}")
        logger.info(f"  documents_count={len(self.documents)}")

    def _initialize_bm25_index(self) -> None:
        """
        Initialize or load the BM25 index.
        """
        try:
            if self.bm25_path.exists():
                logger.info(f"Loading existing BM25 index from {self.bm25_path}")
                with open(self.bm25_path, 'rb') as f:
                    self.bm25 = pickle.load(f)
            else:
                logger.warning(f"BM25 index not found at {self.bm25_path}")
                logger.info("Please run the indexing script to create BM25 index")
                return

            if self.documents_path.exists():
                with open(self.documents_path, 'rb') as f:
                    self.documents = pickle.load(f)

                logger.info(f"Loaded BM25 index with {len(self.documents)} documents")

        except Exception as e:
            logger.error(f"Failed to load BM25 index: {e}", exc_info=True)
            logger.info("Will attempt to rebuild index if documents are available")

    def _normalize_scores(self, scores: np.ndarray) -> np.ndarray:
        """
        Normalize BM25 scores to 0-1 range.

        Uses min-max normalization: (score - min) / (max - min)
        If all scores are the same, returns array of 1.0 for non-zero scores.

        Args:
            scores: Array of raw BM25 scores

        Returns:
            Normalized scores in 0-1 range
        """
        if len(scores) == 0:
            return np.array([])

        # Handle case where all scores are zero
        if np.max(scores) == 0:
            return np.zeros_like(scores)

        # Filter to positive scores for normalization
        positive_mask = scores > 0
        if not np.any(positive_mask):
            return np.zeros_like(scores)

        # Min-max normalization on positive scores
        min_score = np.min(scores[positive_mask])
        max_score = np.max(scores[positive_mask])

        # If all positive scores are the same, set them to 1.0
        if max_score == min_score:
            normalized = np.where(positive_mask, 1.0, 0.0)
        else:
            normalized = np.zeros_like(scores, dtype=float)
            normalized[positive_mask] = (scores[positive_mask] - min_score) / (max_score - min_score)

        return normalized

    def _bm25_search(
        self,
        query: str,
        k: int
    ) -> List[SearchResult]:
        """
        Search documents using BM25.

        Args:
            query: Search query
            k: Number of top documents to retrieve

        Returns:
            List of SearchResult objects
        """
        if not self.bm25 or not self.documents:
            logger.warning("BM25 index not available")
            return []

        try:
            logger.info(f"Searching with BM25 for: '{query}' (top_k={k}, threshold={self.score_threshold})")

            # Tokenize query
            query_tokens = bm25_tokenize(query)

            if not query_tokens:
                logger.warning("Query tokenization resulted in no tokens")
                return []

            logger.info(f"Query tokens: {query_tokens}")

            # Get BM25 scores
            raw_scores = self.bm25.get_scores(query_tokens)

            # Normalize scores to 0-1 range
            normalized_scores = self._normalize_scores(raw_scores)

            logger.info(f"Score range - Raw: [{np.min(raw_scores):.4f}, {np.max(raw_scores):.4f}], "
                       f"Normalized: [{np.min(normalized_scores):.4f}, {np.max(normalized_scores):.4f}]")

            # Get top-k documents based on normalized scores
            top_indices = sorted(
                range(len(normalized_scores)),
                key=lambda i: normalized_scores[i],
                reverse=True
            )[:k]

            results = []
            filtered_count = 0
            for idx in top_indices:
                normalized_score = normalized_scores[idx]
                raw_score = raw_scores[idx]

                # Skip documents below threshold
                if normalized_score < self.score_threshold:
                    filtered_count += 1
                    continue

                doc = self.documents[idx]

                try:
                    result = SearchResult(
                        abstract=doc.get("content", ""),
                        path=doc.get("metadata", {}).get("file_path", ""),
                        title=doc.get("metadata", {}).get("title", ""),
                        score=float(normalized_score),
                        raw_score=float(raw_score)
                    )
                    results.append(result)
                except Exception as e:
                    logger.warning(f"Failed to process document at index {idx}: {e}")
                    continue

            logger.info(f"Found {len(results)} relevant documents "
                       f"(filtered {filtered_count} below threshold {self.score_threshold})")
            return results

        except Exception as e:
            logger.error(f"Error during BM25 search: {e}", exc_info=True)
            return []

    def search(
        self,
        query: str,
        top_k: int = SearchConfig.DEFAULT_TOP_K,
    ) -> Union[List[SearchResult], str]:
        """
        Execute document search.

        Args:
            query: Search query string
            top_k: Number of results to return

        Returns:
            List of SearchResult objects or error message string
        """
        if not query or not query.strip():
            return "[BM25 Search] Error: Query cannot be empty"

        if not self.bm25 or not self.documents:
            return "[BM25 Search] Error: BM25 index not initialized. Please ensure documents are indexed."

        logger.info(f"BM25 searching for: '{query}' (top_k={top_k}, threshold={self.score_threshold})")

        results = self._bm25_search(query, top_k)

        if not results:
            return f"[BM25 Search] No relevant documents found above threshold {self.score_threshold}"

        return results

    def _parse_params(self, params: Union[str, dict]) -> Tuple[str, int, float]:
        """
        Parse and validate input parameters.

        Args:
            params: Input parameters as string or dict

        Returns:
            Tuple of (query, top_k, score_threshold)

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
                return f"[BM25 Search] No documents found above threshold {self.score_threshold}"

            formatted_results = json.dumps({
                "query": query,
                "top_k": top_k,
                "score_threshold": self.score_threshold,
                "results_count": len(response),
                "documents": [result.to_dict() for result in response]
            }, indent=2, ensure_ascii=False)

            return f"[BM25 Search] Found {len(response)} relevant documents:\n{formatted_results}"

        return "[BM25 Search] Error: Unexpected response format"

    def call(self, params: Union[str, dict]) -> str:
        """
        Main entry point for the tool.

        Args:
            params: Dictionary or JSON string containing 'query', optional 'top_k'

        Returns:
            Search results as formatted string
        """
        # Parse parameters
        try:
            query, top_k = self._parse_params(params)
        except ValueError as e:
            return f"[BM25 Search] Error: {e}"

        # Execute search
        try:
            response = self.search(query, top_k)
        except Exception as e:
            logger.error(f"BM25 search execution failed: {e}", exc_info=True)
            return f"[BM25 Search] Error: Search failed - {e}"

        # Format and return response
        return self._format_response(query, top_k, response)

def main():

    tool = SearchDocByBM25()

    # Test cases
    test_cases = [
        {
            "query": "Why do assistants perform worse in tasks when conversing with User LMs?",
            "top_k": 5
        },
        {
            "query": "What's shadow KV?",
            "top_k": 3
        },
        {
            "query": "What's R-KV",
            "top_k": 5
        },
        {
            "query": "transformer attention mechanism",
            "top_k": 10
        }
    ]

    logger.info("=" * 80)
    logger.info("Testing SearchDocByBM25 Tool with Score Normalization")
    logger.info("=" * 80)

    for i, params in enumerate(test_cases, 1):
        logger.info(f"\n--- Test Case {i} ---")
        logger.info(f"Parameters: {params}")
        result = tool.call(params)
        logger.info(f"\nResult:\n{result}")
        logger.info("-" * 80)

if __name__ == "__main__":
    main()
