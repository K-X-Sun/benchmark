import os
import re
import json
import time

from typing import Dict, List, Optional, Union, Tuple, Any, Iterable

from qdrant_client import QdrantClient

from deepresearch.utilities.logs import get_logger

logger = get_logger(__file__)

class DocumentIndexManager:
    """Manages loading and caching of document indices from a Qdrant collection."""

    def __init__(
        self,
        *,
        page_size: int = 500
    ) -> None:
        """
        Initialize the DocumentIndexManager.

        Args:
            page_size: Number of points to fetch per scroll page.
        """
        self.page_size = page_size

        self.qdrant_url = os.getenv("QDRANT_URL", None)
        if not self.qdrant_url:
            logger.error("Qdrant server must be set!")
            raise ValueError("Qdrant server must be set!")

        self.document_collection_name = "PaperDocument"
        self.chunk_collection_name = "PaperChunk"

        self.qdrant_client = QdrantClient(url=self.qdrant_url)

        self.document_indices_cache: Dict[str, Dict[str, Any]] = {}
        self.chunks_cache: Dict[str, Dict[str, Any]] = {}

    def load_all_document_indices(self) -> None:
        """Load all document indices from the configured vector store into the cache."""
        logger.info("--- Loading document indices from vector store ---")
        added = 0

        for point in self._iter_all_points(self.document_collection_name):
            try:
                # Ensure we have a dict payload
                payload = dict(point.payload or {})
                # Always set/override document_id with the Qdrant point id
                key = str(point.id)
                payload["document_id"] = key

                if key in self.document_indices_cache:
                    # Already cached; skip
                    continue

                # Optimize memory by removing unnecessary fields
                self._remove_unused_fields(payload)

                # Cache the processed index
                self.document_indices_cache[key] = payload
                added += 1

                logger.debug(f"  ✓ Loaded index: {payload.get('title', 'unknown')}")

            except Exception as e:
                logger.error(f"Failed to process point id={getattr(point, 'id', None)}: {e}")

        total = len(self.document_indices_cache)
        logger.info(f"✓ Loaded {added} new document indices (total cached: {total})")

    def load_all_chunks(self) -> None:
        """Load all chunk from the configured vector store into the cache."""
        logger.info("--- Loading chunks from vector store ---")
        added = 0
        for point in self._iter_all_points(self.chunk_collection_name):
            try:
                # Ensure we have a dict payload
                payload = dict(point.payload or {})
                # Always set/override document_id with the Qdrant point id
                key = str(point.id)
                payload["chunk_id"] = key

                if key in self.chunks_cache:
                    # Already cached; skip
                    continue

                # Cache the processed index
                self.chunks_cache[key] = payload
                added += 1

                doc_title = payload.get("document_title", "Unknown")
                chunk_index_in_doc = payload.get("chunk_index", -1)
                logger.debug(f"  ✓ Loaded chunk: {doc_title} - {chunk_index_in_doc}")

            except Exception as e:
                logger.error(f"Failed to process point id={getattr(point, 'id', None)}: {e}")

        total = len(self.chunks_cache)
        logger.info(f"✓ Loaded {added} new document indices (total cached: {total})")


    def _iter_all_points(self, collection_name: str) -> Iterable[Any]:
        """
        Iterate over all points in the collection with payloads, without vectors.

        Handles pagination for different Qdrant client return formats:
        - Tuple: (List[Record/ScoredPoint], Optional[int])
        - Object with attributes: points and next_page_offset
        """
        next_offset = None

        while True:
            points, next_offset = self._scroll_once(collection_name, next_offset)
            if not points:
                break

            for p in points:
                yield p

            if next_offset is None:
                break

    def _scroll_once(self, collection_name, offset: Optional[int]) -> Tuple[list, Optional[int]]:
        """
        Perform a single scroll call and normalize the return format.
        """
        result = self.qdrant_client.scroll(
            collection_name=collection_name,
            limit=self.page_size,
            with_payload=True,
            with_vectors=False,
            offset=offset,
        )

        # Normalize result into (points, next_offset)
        if isinstance(result, (tuple, list)):
            points = result[0] if len(result) > 0 else []
            next_offset = result[1] if len(result) > 1 else None
        else:
            # Newer clients may return an object
            points = getattr(result, "points", []) or []
            next_offset = getattr(result, "next_page_offset", None)

        return points, next_offset

    def _remove_unused_fields(self, index_data: Dict) -> None:
        """Remove unnecessary fields from index data to optimize memory"""
        FIELDS_TO_REMOVE = [
            "hierarchical"
        ]

        for field in FIELDS_TO_REMOVE:
            index_data.pop(field, None)

    def get_index(self, document: str) -> Optional[Dict]:
        """
        Get a specific index by file path

        Args:
            document: Path to the document file

        Returns:
            Cached index data or None if not found
        """
        for _, doc_index in self.document_indices_cache.items():
            metadata = doc_index.get("document_metadata", {})
            file_path = metadata.get("path", "")
            if file_path == document:
                return doc_index

        logger.warning(f"Document '{document}' does not exist!")
        return None

    def count_index(self):
        return len(self.document_indices_cache)

    def get_all_documents(self) -> List:
        """Get all loaded indices"""
        return list(self.document_indices_cache.values())

    def get_all_chunks(self) -> List:
        """Get all loaded chunks"""
        return list(self.chunks_cache.values())

    def clear_cache(self) -> None:
        """Clear the index cache"""
        self.document_indices_cache.clear()
        logger.info("Index cache cleared")
