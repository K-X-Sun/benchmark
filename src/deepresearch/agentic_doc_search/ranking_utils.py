import os
import re
import json
import time

from typing import List, Tuple, Optional, Union, Dict, Any
from enum import Enum

from dataclasses import dataclass
from deepresearch.utilities.logs import get_logger
from deepresearch.utilities.llm import get_default_llm_client, remove_think_tag


logger = get_logger(__file__)


class RankingItemType(Enum):
    """Types of items that can be ranked."""
    DOCUMENT = "document"
    CHUNK = "chunk"


@dataclass
class RankingConfig:
    """Configuration for the ranking utility."""
    batch_size: int = 20
    max_retries: int = 3
    retry_delay: float = 2.0
    pre_filter_threshold: int = 50
    pre_filter_limit: int = 50


SYSTEM_PROMPTS = {
    RankingItemType.DOCUMENT: (
        "You are a document relevance expert. Given a question and a list of document summaries, "
        "rank the documents by how relevant they are to answering the question."
    ),
    RankingItemType.CHUNK: (
        "You are a document retrieval expert. Given a question and a list of document chunks, "
        "rank them by how well they could help answer the question."
    ),
}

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

class RelevanceRanker:
    """
    A utility class for ranking documents and chunks by relevance to a query.

    Supports both LLM-based semantic ranking and keyword-based fallback ranking.
    """

    def __init__(
        self,
        llm_client: Optional[Any] = None,
        config: Optional[RankingConfig] = None,
    ):
        """
        Initialize the relevance ranker.

        Args:
            llm_client: LLM client for semantic ranking. Uses default if not provided.
            config: Ranking configuration options.
        """
        self.llm = llm_client or get_default_llm_client()
        self.config = config or RankingConfig()

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def rank_documents(
        self,
        question: str,
        documents: List[Dict],
        top_k: Optional[int] = None,
    ) -> List[Tuple[Dict, float]]:
        """
        Rank documents by relevance to a question.

        Args:
            question: The query to rank against.
            documents: List of document dictionaries with metadata.
            top_k: Maximum number of results to return (None for all).

        Returns:
            List of (document, score) tuples sorted by descending relevance.
        """
        return self._rank_items(
            question=question,
            items=documents,
            item_type=RankingItemType.DOCUMENT,
            top_k=top_k,
        )

    def rank_chunks(
        self,
        question: str,
        chunks: List[Dict],
        top_k: int = 20,
    ) -> List[Tuple[Dict, float]]:
        """
        Rank document chunks by relevance to a question.

        Args:
            question: The query to rank against.
            chunks: List of chunk dictionaries with summaries.
            top_k: Maximum number of results to return.

        Returns:
            List of (chunk, score) tuples sorted by descending relevance.
        """
        # Pre-filter large chunk sets for efficiency
        if len(chunks) > self.config.pre_filter_threshold:
            logger.info(f"Pre-filtering {len(chunks)} chunks with keyword matching...")
            keyword_ranked = self._keyword_rank(question, chunks, RankingItemType.CHUNK)
            chunks = [item for item, _ in keyword_ranked[:self.config.pre_filter_limit]]

        return self._rank_items(
            question=question,
            items=chunks,
            item_type=RankingItemType.CHUNK,
            top_k=top_k,
        )

    # -------------------------------------------------------------------------
    # Core Ranking Logic
    # -------------------------------------------------------------------------

    def _rank_items(
        self,
        question: str,
        items: List[Dict],
        item_type: RankingItemType,
        top_k: Optional[int] = None,
    ) -> List[Tuple[Dict, float]]:
        """
        Generic ranking method for any item type.

        Processes items in batches and aggregates results.
        Falls back to keyword ranking on failure.
        """
        if not items:
            return []

        logger.info(f"Ranking {len(items)} {item_type.value}(s) with LLM")

        all_ranked = []
        for batch in self._batch_items(items, self.config.batch_size):
            ranked_batch = self._rank_batch(question, batch, item_type)
            all_ranked.extend(ranked_batch)

        # Fallback to keyword ranking if LLM ranking failed
        if not all_ranked:
            logger.warning(f"LLM ranking failed, falling back to keyword matching")
            all_ranked = self._keyword_rank(question, items, item_type)

        # Sort and limit results
        all_ranked.sort(key=lambda x: x[1], reverse=True)

        if top_k is not None:
            all_ranked = all_ranked[:top_k]

        logger.info(f"Returning {len(all_ranked)} ranked {item_type.value}(s)")
        return all_ranked

    def _rank_batch(
        self,
        question: str,
        items: List[Dict],
        item_type: RankingItemType,
    ) -> List[Tuple[Dict, float]]:
        """Rank a single batch with retry logic."""
        prompt = self._build_prompt(question, items, item_type)
        messages = [{"role": "user", "content": prompt}]

        for attempt in range(1, self.config.max_retries + 1):
            try:
                logger.debug(f"Ranking attempt {attempt}/{self.config.max_retries}")

                response = self.llm.call(messages, caller_name=f"Rank-{item_type.value}")
                response = remove_think_tag(response)

                ranked_items = self._parse_response(response, items)
                if ranked_items:
                    logger.debug(f"Successfully parsed ranking on attempt {attempt}")
                    return ranked_items

                logger.warning(f"Empty ranking result on attempt {attempt}")

            except Exception as e:
                logger.error(f"Ranking attempt {attempt} failed: {e}")

            if attempt < self.config.max_retries:
                delay = self.config.retry_delay * attempt
                logger.debug(f"Retrying in {delay:.1f}s...")
                time.sleep(delay)

        logger.error("All ranking attempts failed for batch")
        return []

    # -------------------------------------------------------------------------
    # Keyword-Based Fallback
    # -------------------------------------------------------------------------

    def _keyword_rank(
        self,
        question: str,
        items: List[Dict],
        item_type: RankingItemType,
    ) -> List[Tuple[Dict, float]]:
        """Fallback keyword-based ranking."""
        keywords = self._extract_keywords(question)
        if not keywords:
            return [(item, 0.0) for item in items]

        ranked = []
        for item in items:
            text = self._get_searchable_text(item, item_type).lower()
            matches = sum(1 for kw in keywords if kw in text)
            score = matches / len(keywords)
            ranked.append((item, score))

        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked

    def _extract_keywords(self, question: str) -> List[str]:
        """Extract meaningful keywords from a question."""
        # Remove common stop words and normalize
        stop_words = {
            'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been',
            'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
            'would', 'could', 'should', 'may', 'might', 'can', 'this',
            'that', 'these', 'those', 'what', 'which', 'who', 'whom',
            'how', 'when', 'where', 'why', 'and', 'or', 'but', 'if',
            'then', 'else', 'for', 'of', 'to', 'from', 'in', 'on', 'at',
            'by', 'with', 'about', 'into', 'through', 'during', 'before',
            'after', 'above', 'below', 'between', 'under', 'again',
        }

        words = re.findall(r'\b\w+\b', question.lower())
        return [w for w in words if w not in stop_words and len(w) > 2]

    def _get_searchable_text(self, item: Dict, item_type: RankingItemType) -> str:
        """Extract searchable text from an item."""
        if item_type == RankingItemType.DOCUMENT:
            parts = [
                item.get('overview', ''),
                ' '.join(item.get('document_terminology', {}).keys()),
                ' '.join(item.get('document_questions', [])),
            ]
            doc_meta = item.get('document_metadata', {})
            if doc_meta.get('title'):
                parts.insert(0, doc_meta['title'])
            return ' '.join(parts)
        else:
            return item.get('summary', '')

    # -------------------------------------------------------------------------
    # Prompt Building & Response Parsing
    # -------------------------------------------------------------------------

    def _build_prompt(
        self,
        question: str,
        items: List[Dict],
        item_type: RankingItemType,
    ) -> str:
        """Build the ranking prompt."""
        items_text = "\n".join(
            f"[{i}] {self._format_item(item, item_type)}"
            for i, item in enumerate(items)
        )

        return RANKING_PROMPT_TEMPLATE.format(
            system_msg=SYSTEM_PROMPTS[item_type],
            items=items_text,
            question=question,
        )

    def _format_item(self, item: Dict, item_type: RankingItemType) -> str:
        """Format a single item for the ranking prompt."""
        if item_type == RankingItemType.DOCUMENT:
            return self._format_document(item)
        return self._format_chunk(item)

    def _format_document(self, doc: Dict) -> str:
        """Format a document for the ranking prompt."""
        title = doc.get('title', 'Unknown')

        lines = [title]

        if overview := doc.get('overview_summary'):
            lines.append(f"Overview: {overview}")

        if topics := doc.get('document_terminology', {}):
            topic_list = ', '.join(list(topics.keys()))
            lines.append(f"Key topics: {topic_list}")

        if questions := doc.get('document_questions', []):
            questions_text = '; '.join(questions[:3])
            lines.append(f"Sample questions: {questions_text}")

        return '\n'.join(lines)

    def _format_chunk(self, chunk: Dict) -> str:
        """Format a chunk for the ranking prompt."""
        doc_title = chunk.get('document_title', 'Unknown')
        chunk_index = chunk.get('chunk_index', 0) + 1
        summary = chunk.get('chunk_summary', '')

        return f"{doc_title} - Chunk {chunk_index}\n{summary}"

    def _parse_response(
        self,
        response: str,
        items: List[Dict],
    ) -> List[Tuple[Dict, float]]:
        """Parse the LLM ranking response."""
        try:
            # Extract JSON array from response
            json_match = re.search(r'\[[\s\S]*?\]', response)
            if not json_match:
                logger.warning("No JSON array found in response")
                return []

            rankings = json.loads(json_match.group())

            # Build ID mapping: support both index-based and document_id-based
            id_to_index = {}
            for idx, item in enumerate(items):
                # Map by index (original behavior)
                id_to_index[idx] = idx
                # Map by document_id (for LLM confusion)
                doc_id = item.get('document_id')
                if doc_id is not None:
                    try:
                        id_to_index[int(doc_id)] = idx
                    except (ValueError, TypeError):
                        pass

            result = []
            for entry in rankings:
                item_id = entry.get('id')
                score = entry.get('score')

                if item_id is None or score is None:
                    continue

                # Try to resolve item_id to index
                item_index = id_to_index.get(item_id)

                if item_index is None:
                    logger.warning(f"Invalid item ID: {item_id}")
                    continue

                # Clamp score to valid range
                score = max(0.0, min(1.0, float(score)))
                result.append((items[item_index], score))

            return result

        except json.JSONDecodeError as e:
            logger.error(f"JSON parsing error: {e}")
            return []
        except Exception as e:
            logger.error(f"Response parsing error: {e}")
            return []

    # -------------------------------------------------------------------------
    # Utilities
    # -------------------------------------------------------------------------

    @staticmethod
    def _batch_items(items: List[Any], batch_size: int):
        """Yield successive batches from items list."""
        for i in range(0, len(items), batch_size):
            yield items[i:i + batch_size]
