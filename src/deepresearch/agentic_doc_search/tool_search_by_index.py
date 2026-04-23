import os
import re
import json
import time

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple, Optional, Union, Any
from pathlib import Path
from dataclasses import dataclass, asdict

from tqdm import tqdm
from qwen_agent.tools.base import BaseTool, register_tool

from deepresearch.utilities.logs import get_logger
from deepresearch.utilities.llm import get_default_llm_client, remove_think_tag
from deepresearch.agentic_doc_search.index_utils import DocumentIndexManager
from deepresearch.agentic_doc_search.ranking_utils import RelevanceRanker, RankingItemType


logger = get_logger(__file__)


# Constants
class SearchConfig:
    """Configuration constants for search operations."""
    DEFAULT_TOP_K = 5
    MIN_TOP_K = 1
    MAX_TOP_K = 20
    DEFAULT_RELEVANCE_THRESHOLD = 0.3
    DEFAULT_BATCH_SIZE = 20
    DEFAULT_MAX_WORKERS = 4
    BATCH_TIMEOUT_SECONDS = 60
    DEFAULT_FALLBACK_SCORE = 0.5
    FAILED_BATCH_SCORE = 0.3


@dataclass
class SearchResult:
    """Represents a single search result."""
    document_id: str
    overview: str
    title: str
    key_topics: List[Dict]
    relevance: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation with rounded relevance."""
        result = asdict(self)
        result['relevance'] = round(self.relevance, 4)
        return result


RANKING_PROMPT_TEMPLATE = """{system_msg}

## Items
{items}

## Ranking Instructions
You MUST return a STRICTLY VALID JSON array (no comments, no text outside JSON).
Each element must be an object with fields:
- "id" (integer)
- "score" (float between 0.0 and 1.0)

The array MUST be ordered by descending relevance (highest score first).

### Example Output
[{{"id": 1, "score": 0.95}}, {{"id": 0, "score": 0.78}}]

## Question
{question}

## Your Ranking:"""


class DocumentFilter:
    """Handles document filtering logic."""

    def filter_indices(
        self,
        all_indices: Dict[str, Dict],
        filter_papers: Optional[List[str]]
    ) -> List[Dict]:
        """
        Filter indices to only include documents matching the provided paper paths.

        Args:
            all_indices: Dictionary of all available indices
            filter_papers: Optional list of paper file paths to filter by

        Returns:
            List of filtered index documents
        """
        if not filter_papers:
            return list(all_indices.values())

        filter_paths = self._normalize_paths(filter_papers)

        if not filter_paths:
            logger.warning("No valid paths in filter_papers, searching all documents")
            return list(all_indices.values())

        filtered_indices = self._match_documents(all_indices, filter_paths)

        self._log_filter_results(filtered_indices, all_indices, filter_papers)

        return filtered_indices

    def _normalize_paths(self, paths: List[str]) -> set:
        """Normalize and validate file paths."""
        normalized = set()

        for path in paths:
            if not path or not isinstance(path, str):
                logger.warning(f"Invalid path in filter_papers: {path}")
                continue

            try:
                normalized.add(str(Path(path).resolve()))
            except Exception as e:
                logger.warning(f"Could not normalize path '{path}': {e}")
                normalized.add(str(path))  # Fallback to raw path

        return normalized

    def _match_documents(
        self,
        all_indices: Dict[str, Dict],
        filter_paths: set
    ) -> List[Dict]:
        """Match documents against filter paths."""
        filtered = []

        for index_data in all_indices.values():
            doc_path = index_data.get('document_metadata', {}).get('path')

            if not doc_path:
                continue

            if self._path_matches(doc_path, filter_paths):
                filtered.append(index_data)

        return filtered

    def _path_matches(self, doc_path: str, filter_paths: set) -> bool:
        """Check if document path matches any filter path."""
        try:
            normalized_doc_path = str(Path(doc_path).resolve())
            return normalized_doc_path in filter_paths or doc_path in filter_paths
        except Exception:
            return doc_path in filter_paths

    def _log_filter_results(
        self,
        filtered: List[Dict],
        all_indices: Dict[str, Dict],
        filter_papers: List[str]
    ):
        """Log filtering results."""
        logger.info(
            f"Filtered to {len(filtered)}/{len(all_indices)} documents "
            f"based on {len(filter_papers)} filter path(s)"
        )

        if not filtered:
            preview = list(filter_papers)[:5]
            ellipsis = '...' if len(filter_papers) > 5 else ''
            logger.warning(
                f"No documents matched filter_papers. "
                f"Requested paths: {preview}{ellipsis}"
            )


class RankingStats:
    """Tracks and logs ranking statistics."""

    def __init__(self, total_docs: int):
        self.total_docs = total_docs
        self.completed_batches = 0
        self.failed_batches = 0
        self.ranked_docs: List[Tuple[Dict, float]] = []

    def add_batch_success(self, ranked_batch: List[Tuple[Dict, float]]):
        """Record successful batch ranking."""
        self.ranked_docs.extend(ranked_batch)
        self.completed_batches += 1

    def add_batch_failure(self, batch_docs: List[Dict], score: float):
        """Record failed batch with fallback scores."""
        self.ranked_docs.extend([(doc, score) for doc in batch_docs])
        self.failed_batches += 1

    def get_progress_info(self, current_batch: int, total_batches: int) -> Dict:
        """Get current progress information."""
        return {
            'batch': f"{current_batch}/{total_batches}",
            'success': self.completed_batches,
            'failed': self.failed_batches
        }

    def get_summary(self) -> str:
        """Get final statistics summary."""
        if not self.ranked_docs:
            return "No documents were successfully ranked"

        scores = [score for _, score in self.ranked_docs]
        return (
            f"✓ Ranking complete: {len(self.ranked_docs)} documents | "
            f"Batches: {self.completed_batches} success, {self.failed_batches} failed | "
            f"Score range: [{min(scores):.2f}, {max(scores):.2f}] | "
            f"Mean: {sum(scores)/len(scores):.2f}"
        )


@register_tool("search_doc_by_index", allow_overwrite=True)
class SearchDocByIndex(BaseTool):
    name = "search_doc_by_index"

    _description_template = (
        "🔍 COMPREHENSIVE LLM-powered search using detailed summaries - slower but more accurate. "
        "Uses AI to analyze comprehensive document summaries for precise relevance matching. "
        "** Warning: Search time increases linearly with corpus size** (e.g., 15 docs ≈ 30 seconds, 1000 docs ≈ 30 minutes)."
        "** This tool contains {num_docs} available documents to query!** "
        "\n\n**When to use:**"
        "\n- When you need high precision and recall matters more than speed"
        "\n- When working with smaller document collections (<=30 docs)"
        "\n\n**Performance optimization:** 💡 Use 'filter_papers' to limit search scope and dramatically reduce query time"
        # "\n**Performance:** 🐌 Slow (scales linearly: ~10-30s per 100 documents), high token usage"
        "\n**Trade-offs:** Much slower and resource-intensive, but provides deeper semantic understanding and better accuracy for complex queries"
        # "\n**Recommendation:** Use search_doc_by_embed first; only use this tool when you need deeper analysis or if embedding search fails"
        "\n\n**Examples:** 'How do transformer models handle long sequences?', "
    )

    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "A detailed search query. Can be complex questions or multi-concept queries. "
                    "The LLM summaries can understand nuanced queries better. "
                    "Examples: 'revenue growth drivers in 2023', 'methodology for climate impact assessment', "
                    "'how does the proposed solution compare to existing approaches?'"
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
            },
            "filter_papers": {
                "type": "array",
                "description": (
                    "OPTIONAL: List of paper file paths to limit search scope. "
                    "When provided, only searches within these specific documents, dramatically reducing query time. "
                    "**Use this to narrow down search after initial broad results.** "
                    "Each item should be a file path string to the paper document."
                ),
                "items": {
                    "type": "string",
                    "description": "File path to the paper document (required)"
                },
                "default": []
            }
        },
        "required": ["query"],
    }

    index_manager = None

    @property
    def description(self) -> str:
        """Returns the dynamic description."""
        num_docs = self._get_document_count()
        return self._description_template.format(num_docs=num_docs)

    def _get_document_count(self) -> int:
        """
        Calculates the total number of documents available in the index.
        """
        if not self.index_manager:
            return 0

        return self.index_manager.count_index()

    def __init__(self, cfg: Optional[dict] = None):
        cfg = cfg or {}
        super().__init__(cfg)

        self.llm = get_default_llm_client()
        self.max_context_tokens = self.llm.config.max_prompt_tokens
        self.ranker = RelevanceRanker(llm_client=self.llm)

        # Configuration
        self.rank_document_batch_size = int(
            os.getenv("RANK_DOCUMENT_BATCH_SIZE", SearchConfig.DEFAULT_BATCH_SIZE)
        )
        self.relevance_threshold = SearchConfig.DEFAULT_RELEVANCE_THRESHOLD

        self.index_manager = DocumentIndexManager()
        self.index_manager.load_all_document_indices()

        # Initialize document filter
        self.document_filter = DocumentFilter()

        self._log_initialization()

    def _log_initialization(self) -> None:
        """Log initialization details."""
        message = (
            "Initialized SearchDocByIndex:\n"
            f"  {self.max_context_tokens=}\n"
            f"  {self.rank_document_batch_size=}\n"
            f"  {self.relevance_threshold=}\n"
        )
        logger.info(message)

    def search(
        self,
        query: str,
        top_k: int = SearchConfig.DEFAULT_TOP_K,
        filter_papers: Optional[List[str]] = None
    ) -> Union[List[SearchResult], str]:
        """
        Execute document search with LLM-based ranking.

        Args:
            query: Search query string
            top_k: Number of results to return
            filter_papers: Optional list of paper paths to limit search scope

        Returns:
            List of SearchResult objects ordered by relevance or error message string
        """
        logger.info(
            f"--- Using LLM to rank documents "
            f"(select relevance > {self.relevance_threshold}) ---"
        )

        # Get and filter documents
        indices = self._get_filtered_indices(filter_papers)
        if not indices:
            logger.warning("No documents available to rank (after filtering)")
            return "No documents available to rank"

        # Rank documents in batches
        all_ranked_docs = self._rank_documents_in_batches(query, indices)

        # Convert to SearchResult objects
        return self._create_search_results(all_ranked_docs, top_k)

    def _get_filtered_indices(self, filter_papers: Optional[List[str]]) -> List[Dict]:
        """Get and optionally filter document indices."""
        indices = self.document_filter.filter_indices(
            self.index_manager.document_indices_cache,
            filter_papers
        )

        if filter_papers:
            logger.info(
                f"🔍 Filtering enabled: searching {len(indices)} documents "
                f"(filtered from {len(self.index_manager.document_indices_cache)} total)"
            )
        else:
            logger.info(f"🔍 Searching all {len(indices)} documents")

        return indices

    def _rank_documents_in_batches(
        self,
        query: str,
        indices: List[Dict]
    ) -> List[Tuple[Dict, float]]:
        """
        Rank documents in parallel batches.

        Args:
            query: Search query
            indices: List of document indices to rank

        Returns:
            List of (document, score) tuples sorted by score
        """
        batches = [
            indices[i:i + self.rank_document_batch_size]
            for i in range(0, len(indices), self.rank_document_batch_size)
        ]

        stats = RankingStats(total_docs=len(indices))
        max_workers = min(SearchConfig.DEFAULT_MAX_WORKERS, len(batches))

        with self._create_progress_bar(len(indices)) as pbar:
            self._process_batches_parallel(
                query, batches, stats, max_workers, pbar
            )

        logger.info(stats.get_summary())

        # Sort by score descending
        stats.ranked_docs.sort(key=lambda x: x[1], reverse=True)
        return stats.ranked_docs

    def _create_progress_bar(self, total: int) -> tqdm:
        """Create a configured progress bar."""
        return tqdm(
            total=total,
            desc="Ranking documents",
            unit="doc",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
            ncols=100
        )

    def _process_batches_parallel(
        self,
        query: str,
        batches: List[List[Dict]],
        stats: RankingStats,
        max_workers: int,
        pbar: tqdm
    ):
        """Process ranking batches in parallel."""
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_batch = {
                executor.submit(self.ranker.rank_documents, query, batch): (idx, batch)
                for idx, batch in enumerate(batches, 1)
            }

            for future in as_completed(future_to_batch):
                batch_idx, batch_docs = future_to_batch[future]
                self._handle_batch_result(
                    future, batch_idx, batch_docs, batches, stats, pbar
                )

    def _handle_batch_result(
        self,
        future,
        batch_idx: int,
        batch_docs: List[Dict],
        all_batches: List[List[Dict]],
        stats: RankingStats,
        pbar: tqdm
    ):
        """Handle the result of a single batch ranking."""
        try:
            ranked_batch = future.result(timeout=SearchConfig.BATCH_TIMEOUT_SECONDS)

            if ranked_batch:
                stats.add_batch_success(ranked_batch)
            else:
                logger.warning(f"Batch {batch_idx} returned no results")
                stats.add_batch_failure(
                    batch_docs,
                    SearchConfig.DEFAULT_FALLBACK_SCORE
                )

        except Exception as e:
            logger.error(f"Batch {batch_idx} failed: {e}")
            stats.add_batch_failure(
                batch_docs,
                SearchConfig.FAILED_BATCH_SCORE
            )

        # Update progress bar
        pbar.set_postfix(stats.get_progress_info(batch_idx, len(all_batches)))
        pbar.update(len(batch_docs))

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

        for doc, relevance in ranked_docs[:top_k]:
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

    def _doc_to_search_result(self, doc: Dict, relevance: float) -> SearchResult:
        """Convert a document dictionary to a SearchResult object."""
        return SearchResult(
            document_id=doc.get("document_id", ""),
            overview=doc.get("overview_summary", ""),
            key_topics=doc.get('document_terminology', []),
            title=doc.get("title", "unknown"),
            relevance=relevance,
        )

    def _parse_params(
        self,
        params: Union[str, dict]
    ) -> Tuple[str, int, Optional[List[str]]]:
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
            filter_papers = self._validate_filter_papers(params_dict)

            return query, top_k, filter_papers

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

    def _validate_filter_papers(self, params: dict) -> Optional[List[str]]:
        """Validate and extract filter_papers parameter."""
        filter_papers = params.get("filter_papers")

        if filter_papers is None:
            return None

        if not isinstance(filter_papers, list):
            raise ValueError(
                "Invalid filter_papers format: must be a list of file paths (strings)"
            )

        # Validate each path
        for idx, paper_path in enumerate(filter_papers):
            if not isinstance(paper_path, str):
                raise ValueError(
                    f"Invalid filter_papers[{idx}]: must be a string (file path), "
                    f"got {type(paper_path).__name__}"
                )
            if not paper_path.strip():
                raise ValueError(
                    f"Invalid filter_papers[{idx}]: path cannot be empty"
                )

        logger.info(f"Filter applied: {len(filter_papers)} paper path(s) specified")
        return filter_papers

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
            params: Search parameters (query, top_k, filter_papers)

        Returns:
            Formatted search results or error message
        """
        # Check if index exists
        if not self.index_manager.document_indices_cache:
            return "[Search] No document index information exists!"

        # Parse parameters
        try:
            query, top_k, filter_papers = self._parse_params(params)
        except ValueError as e:
            return f"[Search] Error: {e}"

        # Execute search
        try:
            response = self.search(query, top_k, filter_papers)
        except Exception as e:
            logger.error(f"Search execution failed: {e}", exc_info=True)
            return f"[Search] Error: Search failed - {e}"

        # Format and return response
        return self._format_response(query, top_k, response)


def main():
    tool = SearchDocByIndex()
    params = {
        "query": "What's shadow KV?",
        "top_k": 5,
        # "filter_papers": ["/home/maxim/working3/DeepResearch/assets/Documents/Paper/Short_term_memory/snapkv.pdf"]
    }
    result = tool.call(params)
    logger.info(result)


if __name__ == "__main__":
    main()
