import os
import re
import json
import time

from typing import Dict, List, Optional, Union, Tuple
from pathlib import Path

from deepresearch.utilities.logs import get_logger

logger = get_logger(__file__)


class DocumentIndexManager:
    """Manages loading and caching of document indices from JSON files"""

    def __init__(self, index_dir: str):
        """
        Initialize the DocumentIndexManager

        Args:
            index_dir: Directory containing index files
        """
        self.index_dir = Path(index_dir)
        self.index_cache: Dict[str, Dict] = {}

    def load_all_indices(self) -> None:
        """Load all document indices from configured directory"""
        logger.info("--- Loading document indices ---")

        index_files = self._discover_index_files()
        logger.info(f"Found {len(index_files)} index files in {self.index_dir}")

        for index_file in index_files:
            self._load_and_cache_index(index_file)

        logger.info(f"✓ Loaded {len(self.index_cache)} document indices\n")

    def _discover_index_files(self) -> List[Path]:
        """
        Discover all index JSON files in the index directory

        Returns:
            List of paths to index files matching the pattern summary_*.json
        """
        if not self.index_dir.exists():
            logger.warning(f"Index directory {self.index_dir} does not exist")
            return []

        # Find all files matching the summary_*.json pattern
        index_files = list(self.index_dir.rglob("summary_*.json"))

        return index_files

    def _load_and_cache_index(self, index_file: Path) -> Optional[Dict]:
        """
        Load a document index from JSON file with caching and validation

        Args:
            index_file: Path to the index JSON file

        Returns:
            Loaded and processed index data, or None if loading fails
        """
        index_key = str(index_file)

        # Return cached version if available
        if index_key in self.index_cache:
            return self.index_cache[index_key]

        try:
            index_data = self._read_index_file(index_file)

            if not self._validate_document_path(index_data, index_file):
                return None

            # Optimize memory by removing unnecessary fields
            self._remove_unused_fields(index_data)

            # Cache the processed index
            self.index_cache[index_key] = index_data

            doc_title = self._get_document_title(index_data, index_file)
            logger.debug(f"  ✓ Loaded index: {doc_title}")

            return index_data

        except FileNotFoundError:
            logger.error(f"Index file not found: {index_file}")
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in index file {index_file}: {e}")
        except Exception as e:
            logger.error(f"Failed to load index {index_file}: {e}")

        return None

    def _read_index_file(self, index_file: Path) -> Dict:
        """Read and parse JSON index file"""
        with open(index_file, "r", encoding="utf-8") as f:
            return json.load(f)

    def _validate_document_path(self, index_data: Dict, index_file: Path) -> bool:
        """
        Validate that the document path referenced in the index exists

        Args:
            index_data: The loaded index data
            index_file: Path to the index file (for logging)

        Returns:
            True if document path exists, False otherwise
        """
        doc_metadata = index_data.get("document_metadata", {})
        doc_path = doc_metadata.get("path")

        if not doc_path or not Path(doc_path).exists():
            doc_title = self._get_document_title(index_data, index_file)
            logger.warning(f"Document path does not exist for {doc_title}")
            return False

        return True

    def _remove_unused_fields(self, index_data: Dict) -> None:
        """Remove unnecessary fields from index data to optimize memory"""
        FIELDS_TO_REMOVE = [
            "hierarchical"
        ]

        for field in FIELDS_TO_REMOVE:
            index_data.pop(field, None)

    def _get_document_title(self, index_data: Dict, index_file: Path) -> str:
        """Extract document title from index data or fallback to filename"""
        doc_metadata = index_data.get("document_metadata", {})
        return doc_metadata.get("title", index_file.stem)

    def get_index(self, document: str) -> Optional[Dict]:
        """
        Get a specific index by file path

        Args:
            document: Path to the document file

        Returns:
            Cached index data or None if not found
        """
        for _, doc_index in self.index_cache.items():
            metadata = doc_index.get("document_metadata", {})
            file_path = metadata.get("path", "")
            if file_path == document:
                return doc_index

        logger.warning(f"Document '{document}' does not exist!")
        return None

    def get_all_indices(self) -> Dict[str, Dict]:
        """Get all loaded indices"""
        return self.index_cache.copy()

    def clear_cache(self) -> None:
        """Clear the index cache"""
        self.index_cache.clear()
        logger.info("Index cache cleared")
