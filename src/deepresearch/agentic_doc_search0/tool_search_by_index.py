import os
import re
import json
import json
import time

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Union, Tuple
from pathlib import Path

from tqdm import tqdm
from qwen_agent.tools.base import BaseTool, register_tool

from deepresearch.utilities.logs import get_logger
from deepresearch.utilities.llm import get_default_llm_client, remove_think_tag


logger = get_logger(__file__)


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

    @property
    def description(self) -> str:
        """Returns the dynamic description."""
        num_docs = self._get_document_count()
        return self._description_template.format(num_docs=num_docs)

    def _get_document_count(self) -> int:
        """
        Calculates the total number of documents available in the index.
        """
        try:
            # If index_cache exists, count from there
            if self.index_cache:
                return len(self.index_cache)

            # Fallback: try to count from index directory
            if self.index_dir.exists():
                # This depends on your index structure - adjust as needed
                doc_files = list(self.index_dir.rglob("*.json"))  # or whatever format you use
                return len(doc_files)

            return 0
        except Exception as e:
            logger.warning(f"Could not determine document count: {e}")
            return 0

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
                "default": 5,
                "minimum": 1,
                "maximum": 20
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

    def __init__(self, cfg: Optional[dict] = None):
        cfg = {} if not cfg else cfg
        super().__init__(cfg)

        self.llm = get_default_llm_client()
        self.max_context_tokens = self.llm.config.max_prompt_tokens

        # batch size
        self.rank_document_batch_size = int(os.getenv("RANK_DOCUMENT_BATCH_SIZE", 10))

        # Cache for loaded indices
        self.index_cache = {}

        index_root_dir = cfg.get("index_dir", os.getenv("DOCUMENT_INDEX_DIR", "."))
        self.index_dir = Path(index_root_dir) / "index"
        if not self.index_dir.exists():
            logger.warning(f"Document index dir {self.index_dir} does not exist, trace back to parent directory!")
            self.index_dir = self.index_dir.parent

        if not self.index_dir.exists():
            raise ValueError(f"DOCUMENT_INDEX_DIR dooes not exisit: {self.index_dir}")

        self._load_resources()

    def _load_resources(self):
        """Automatically load all indices from configured directories"""
        logger.info("--- Loading document indices ---")

        # Load all index files
        index_files = self._find_index_files(self.index_dir)
        logger.info(f"Found {len(index_files)} index files in {self.index_dir}")
        for index_file in index_files:
            self._load_index(index_file)

        logger.info(f"✓ Loaded {len(self.index_cache)} document indices\n")


    def _find_index_files(self, directory: str) -> List[str]:
        """Find all index JSON files in a directory"""
        path = Path(directory)
        if not path.exists():
            logger.warning(f"Index directory {directory} does not exist")
            return []

        # Look for summary_*.json patterns
        path = Path(path)
        index_files = list(path.rglob("summary_*.json"))

        return [str(f) for f in index_files]

    def _load_index(self, index_file: str) -> Optional[Dict]:
        """Load document index from JSON file with caching"""
        # Return cached version if available
        if index_file in self.index_cache:
            return self.index_cache[index_file]

        try:
            # Load index file
            with open(index_file, "r", encoding="utf-8") as f:
                index_data = json.load(f)

            # Validate document path exists
            doc_metadata = index_data.get("document_metadata", {})
            doc_title = doc_metadata.get("title", Path(index_file).stem)
            doc_path = doc_metadata.get("path")

            if not doc_path or not Path(doc_path).exists():
                logger.warning(f"Document path does not exist for {doc_title}")
                return None

            # Remove unnecessary fields for memory efficiency
            fields_to_remove = ["summary_type", "hierarchical", "total_chunks", "chunks", "document_questions"]
            for field in fields_to_remove:
                index_data.pop(field, None)  # Use pop with default to avoid KeyError

            # Cache the processed index
            self.index_cache[index_file] = index_data

            logger.debug(f"  ✓ Loaded index: {doc_title}")
            return index_data

        except FileNotFoundError:
            logger.error(f"Index file not found: {index_file}")
            return None
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in index file {index_file}: {e}")
            return None
        except Exception as e:
            logger.error(f"Failed to load index {index_file}: {e}")
            return None

    def _filter_indices_by_papers(self, filter_papers: List[str]) -> List[Dict]:
        """
        Filter cached indices to only include documents matching the provided paper paths.

        Args:
            filter_papers: List of paper file paths (strings)

        Returns:
            List of filtered index documents
        """
        if not filter_papers:
            return list(self.index_cache.values())

        # Extract and normalize paths from filter
        filter_paths = set()
        for path in filter_papers:
            if not path or not isinstance(path, str):
                logger.warning(f"Invalid path in filter_papers: {path}")
                continue

            # Normalize path for comparison (resolve to absolute path)
            try:
                normalized_path = str(Path(path).resolve())
                filter_paths.add(normalized_path)
            except Exception as e:
                logger.warning(f"Could not normalize path '{path}': {e}")
                # Also try the raw path as fallback
                filter_paths.add(str(path))

        if not filter_paths:
            logger.warning("No valid paths found in filter_papers, searching all documents")
            return list(self.index_cache.values())

        # Filter indices
        filtered_indices = []
        for index_data in self.index_cache.values():
            doc_metadata = index_data.get('document_metadata', {})
            doc_path = doc_metadata.get('path')

            if doc_path:
                # Try to match both normalized and raw paths
                try:
                    normalized_doc_path = str(Path(doc_path).resolve())
                    if normalized_doc_path in filter_paths or doc_path in filter_paths:
                        filtered_indices.append(index_data)
                except Exception:
                    # Fallback to raw path comparison
                    if doc_path in filter_paths:
                        filtered_indices.append(index_data)

        logger.info(
            f"Filtered to {len(filtered_indices)}/{len(self.index_cache)} documents "
            f"based on {len(filter_papers)} filter path(s)"
        )

        if not filtered_indices:
            logger.warning(
                f"No documents matched the provided filter_papers. "
                f"Requested paths: {list(filter_papers)[:5]}{'...' if len(filter_papers) > 5 else ''}"
            )

        return filtered_indices

    def _format_ranking_item(self, item: Dict, item_type: str = 'document') -> str:
        """Format a single item (document or chunk) for ranking prompt"""
        if item_type == 'document':
            doc_meta = item.get('document_metadata', {})
            title = doc_meta.get('title', 'Unknown')
            overview = item.get('overview', '')
            key_topics = item.get('document_terminology', {}).keys()
            sample_questions = item.get('document_questions', [])[:3]

            formatted = f"{title}\n"
            if overview:
                formatted += f"Overview: {overview}...\n"
            if key_topics:
                formatted += f"Key topics: {', '.join(list(key_topics)[:10])}\n"
            if sample_questions:
                formatted += f"Sample questions: {'; '.join(sample_questions)}\n"
            return formatted

        else:  # chunk
            doc_title = item.get('document_title', 'Unknown')
            chunk_num = item.get('chunk_id', 0) + 1
            summary = item.get('summary', '')
            return f"{doc_title} - Chunk {chunk_num}\n{summary}\n"

    def _parse_ranking_response(self, response: str, items: List[Dict]) -> List[Tuple[Dict, float]]:
        """Parse LLM ranking response and map back to items"""
        ranked_items = []
        try:
            json_match = re.search(r'\[[\s\S]*\]', response)
            if not json_match:
                logger.warning("Failed to find JSON array in LLM response")
                return []

            rankings = json.loads(json_match.group())

            for ranking in rankings:
                item_id = ranking.get('id')
                score = ranking.get('score')
                # Map back to original index considering batch offset
                if 0 <= item_id < len(items):
                    ranked_items.append((items[item_id], float(score)))
        except json.JSONDecodeError as e:
            logger.error(f"Error parsing JSON from LLM response: {e}")
        except Exception as e:
            logger.error(f"Error processing LLM rankings: {e}")

        return ranked_items

    def _build_ranking_prompt(self, question: str, items: List[Dict], item_type: str = 'document') -> str:
        """Build ranking prompt for documents or chunks"""
        if item_type == "document":
            system_msg = (
                "You are a document relevance expert. Given a question and a list of document summaries, "
                "rank the documents by how relevant they are to answering the question."
            )
        else:
            system_msg = (
                "You are a document retrieval expert. Given a question and a list of document chunks, "
                "rank them by how well they could help answer the question."
            )

        items_prompt = "\n".join(
            f"[{i}] {self._format_ranking_item(item, item_type)}" for i, item in enumerate(items)
        )

        return RANKING_PROMPT_TEMPLATE.format(
            system_msg=system_msg, items=items_prompt, question=question
        )

    def _rank_batch(self, question: str, items: List[Dict], item_type: str = 'document') -> List[Tuple[Dict, float]]:
        """Generic batch ranking method for documents or chunks"""
        item_label = "document" if item_type == 'document' else "chunk"
        logger.info(f"--- Ranking {len(items)} {item_label}s with LLM ---")

        # Build ranking prompt
        ranking_prompt = self._build_ranking_prompt(question, items, item_type)
        msgs = [{"role": "user", "content": ranking_prompt}]

        # Call LLM
        RETRY_DELAY = 2
        MAX_RETRIES = 3
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                logger.info(f"Attempt {attempt}/{MAX_RETRIES} - Requesting LLM ranking...")
                response = self.llm.call(msgs, caller_name=f"Rank-{item_type}")
                response = remove_think_tag(response)

                ranked_items = self._parse_ranking_response(response, items)
                if ranked_items:
                    logger.info(f"✅ Successfully parsed ranking on attempt {attempt}")
                    return ranked_items

                logger.warning(f"⚠️ Empty or invalid ranking result on attempt {attempt}")

            except Exception as e:
                logger.error(f"❌ Exception during ranking attempt {attempt}: {e}")

            if attempt < MAX_RETRIES:
                delay = RETRY_DELAY * attempt
                logger.info(f"Retrying in {delay:.1f}s...")
                time.sleep(delay)

        logger.error("❌ All ranking attempts failed — returning empty list.")
        return []

    def search(self, query: str, top_k=5, filter_papers=None) -> str:
        """
        Execute document search.

        Args:
            query: Search query string
            top_k: Number of results to return
            filter_papers: Optional list of paper file paths (strings) to limit search scope

        Returns:
            List of relevant document summaries/excerpts
        """
        logger.info("--- Using LLM to rank documents ---")

        # Apply filter if provided
        if filter_papers:
            indices = self._filter_indices_by_papers(filter_papers)
            logger.info(
                f"🔍 Filtering enabled: searching {len(indices)} documents "
                f"(filtered from {len(self.index_cache)} total)"
            )
        else:
            indices = list(self.index_cache.values())
            logger.info(f"🔍 Searching all {len(indices)} documents")

        if not indices:
            logger.warning("No documents available to rank (after filtering)")
            return "No documents available to rank"

        batch_size = self.rank_document_batch_size
        batches = [indices[i:i + batch_size] for i in range(0, len(indices), batch_size)]
        all_ranked_docs = []

        max_workers = min(10, len(batches))  # Limit concurrent API calls

        # Create progress bar with custom stats
        pbar = tqdm(
            total=len(indices),
            desc="Ranking documents",
            unit="doc",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
            ncols=100
        )

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_batch = {
                executor.submit(self._rank_batch, query, batch, 'document'): (idx, batch)
                for idx, batch in enumerate(batches, 1)
            }

            completed_batches = 0
            failed_batches = 0

            for future in as_completed(future_to_batch):
                batch_idx, batch_docs = future_to_batch[future]

                try:
                    ranked_batch = future.result(timeout=60)  # 60s timeout per batch

                    if ranked_batch:
                        all_ranked_docs.extend(ranked_batch)
                        completed_batches += 1
                        pbar.set_postfix({
                            'batch': f"{batch_idx}/{len(batches)}",
                            'success': completed_batches,
                            'failed': failed_batches
                        })
                    else:
                        logger.warning(f"Batch {batch_idx} returned no results")
                        all_ranked_docs.extend([(doc, 0.5) for doc in batch_docs])
                        failed_batches += 1

                except Exception as e:
                    logger.error(f"Batch {batch_idx} failed: {e}")
                    all_ranked_docs.extend([(doc, 0.3) for doc in batch_docs])
                    failed_batches += 1
                    pbar.set_postfix({
                        'batch': f"{batch_idx}/{len(batches)}",
                        'success': completed_batches,
                        'failed': failed_batches
                    })

                # Update progress
                pbar.update(len(batch_docs))

        pbar.close()

        # Sort by score
        all_ranked_docs.sort(key=lambda x: x[1], reverse=True)

        # Log final statistics
        if all_ranked_docs:
            scores = [score for _, score in all_ranked_docs]
            logger.info(
                f"✓ Ranking complete: {len(all_ranked_docs)} documents | "
                f"Batches: {completed_batches} success, {failed_batches} failed | "
                f"Score range: [{min(scores):.2f}, {max(scores):.2f}] | "
                f"Mean: {sum(scores)/len(scores):.2f}"
            )
        else:
            logger.warning("No documents were successfully ranked")

        response = []
        for doc, relevance in all_ranked_docs[:top_k]:
            doc["relevance"] = relevance
            response.append(doc)

        return response

    def call(self, params: Union[str, dict]) -> str:
        try:
            query = params["query"]
            top_k = int(params.get("top_k", 5))
            filter_papers = params.get("filter_papers", None)

            # Validate filter_papers format if provided
            if filter_papers is not None:
                if not isinstance(filter_papers, list):
                    return "[Search] Invalid filter_papers format: must be a list of file paths (strings)"

                # Check that each item is a non-empty string
                for idx, paper_path in enumerate(filter_papers):
                    if not isinstance(paper_path, str):
                        return (
                            f"[Search] Invalid filter_papers[{idx}]: must be a string (file path), "
                            f"got {type(paper_path).__name__}"
                        )
                    if not paper_path.strip():
                        return f"[Search] Invalid filter_papers[{idx}]: path cannot be empty"

                # Log filter information
                logger.info(f"Filter applied: {len(filter_papers)} paper path(s) specified")

        except KeyError as e:
            return f"[Search] Missing required field: {e}"
        except ValueError as e:
            return f"[Search] Invalid parameter value: {e}"
        except Exception as e:
            return f"[Search] Invalid request format: {e}"

        response = self.search(query, top_k, filter_papers)
        return response

def main():
    tool = SearchDocByIndex()
    params = {
        "query": "What's shadow KV?",
        "top_k": 5,
        "filter_papers": ["/home/maxim/working3/DeepResearch/assets/Documents/Paper/Short_term_memory/snapkv.pdf"]
    }
    result = tool.call(params)
    logger.info(result)


if __name__ == "__main__":
    main()
