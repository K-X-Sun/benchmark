import os
import pickle

from pathlib import Path
from typing import List, Tuple, Optional, Union, Dict, Any


from rank_bm25 import BM25Okapi

from deepresearch.utilities.logs import get_logger
from deepresearch.agentic_doc_search.tool_search_by_bm25 import SearchDocByBM25, SearchConfig, bm25_tokenize


logger = get_logger(__file__)


def build_index(documents: List[Dict[str, Any]], bm25_path: Path, documents_path: Path) -> bool:
    """
    Build BM25 index from documents.

    Args:
        documents: List of document dictionaries with keys:
            - content: Document text (abstract)
            - metadata: Dictionary with file_path, title, etc.

    Returns:
        True if successful, False otherwise
    """
    if not documents:
        logger.error("No documents provided for indexing")
        return False

    try:
        logger.info(f"Building BM25 index for {len(documents)} documents")

        # Tokenize all documents
        tokenized_corpus = []
        for doc in documents:
            content = doc.get("content", "")
            tokens = bm25_tokenize(content)
            tokenized_corpus.append(tokens)

        # Build BM25 index
        bm25 = BM25Okapi(tokenized_corpus)

        try:
            with open(bm25_path, 'wb') as f:
                pickle.dump(bm25, f)

            with open(documents_path, 'wb') as f:
                pickle.dump(documents, f)

            logger.info("BM25 index built successfully")

        except Exception as e:
            logger.error(f"Failed to save BM25 index: {e}", exc_info=True)

        return True

    except Exception as e:
        logger.error(f"Failed to build BM25 index: {e}", exc_info=True)
        return False


def create_bm25_index_from_vector_store(
    vector_store_path: Path,
    collection_name: str = "paper_abstracts",
    bm25_path: Path = Path(SearchConfig.BM25_INDEX_FILENAME),
    documents_path: Path = Path(SearchConfig.DOCUMENTS_FILENAME),
    language: str = "en"
) -> bool:
    """
    Utility function to create BM25 index from existing vector store.

    Args:
        vector_store_path: Path to ChromaDB vector store
        output_dir: Output directory for BM25 index
        collection_name: Name of the collection
        language: Language for tokenization

    Returns:
        True if successful, False otherwise
    """
    try:
        from deepresearch.agentic_doc_search.vector_store import VectorStore

        logger.info(f"Loading documents from vector store: {vector_store_path}")

        # Load vector store
        vector_store = VectorStore(
            embedding_model="bge-m3",  # Model doesn't matter for retrieval
            collection_name=collection_name,
            persist_directory=vector_store_path
        )

        # Get all documents
        collection = vector_store.collection
        total_docs = collection.count()
        
        if total_docs == 0:
            logger.error("No documents found in vector store")
            return False

        logger.info(f"Found {total_docs} documents in vector store")

        # Retrieve all documents
        results = collection.get(
            include=["documents", "metadatas"]
        )

        documents = []
        for i, (content, metadata) in enumerate(zip(results['documents'], results['metadatas'])):
            documents.append({
                "content": content,
                "metadata": metadata
            })

        logger.info(f"Retrieved {len(documents)} documents")

        success = build_index(documents, bm25_path, documents_path)
        if success:
            logger.info(f"Successfully created BM25 index at {bm25_path}")
        else:
            logger.error("Failed to create BM25 index")

        return success

    except Exception as e:
        logger.error(f"Failed to create BM25 index from vector store: {e}", exc_info=True)
        return False


def create_bm25_index_from_documents(
    documents: List[Dict[str, Any]],
    output_dir: Path,
    collection_name: str = "paper_abstracts",
    language: str = "en"
) -> bool:
    """
    Utility function to create BM25 index from document list.

    Args:
        documents: List of document dictionaries with 'content' and 'metadata'
        output_dir: Output directory for BM25 index
        collection_name: Name of the collection
        language: Language for tokenization

    Returns:
        True if successful, False otherwise
    """
    try:
        logger.info(f"Creating BM25 index from {len(documents)} documents")

        bm25_tool = SearchDocByBM25(cfg={
            "index_dir": str(output_dir),
            "collection_name": collection_name,
            "language": language
        })

        success = bm25_tool.build_index(documents)

        if success:
            logger.info(f"Successfully created BM25 index at {output_dir}")
        else:
            logger.error("Failed to create BM25 index")

        return success

    except Exception as e:
        logger.error(f"Failed to create BM25 index: {e}", exc_info=True)
        return False


def main():
    index_path = Path(os.getenv("DOCUMENT_INDEX_DIR", "."))
    vector_store_path = index_path / "chroma_db"
    collection = "paper_abstracts"
    output_dir = index_path / "bm25_index"
    bm25_path = output_dir / SearchConfig.BM25_INDEX_FILENAME
    documents_path = output_dir / SearchConfig.DOCUMENTS_FILENAME

    language = "en"

    logger.info("=" * 80)
    logger.info("Building BM25 Index")
    logger.info("=" * 80)
    logger.info(f"Vector store path: {vector_store_path}")
    logger.info(f"Collection: {collection}")
    logger.info(f"Output bm25 path: {bm25_path}")
    logger.info(f"Documents cache path:: {documents_path}")
    logger.info(f"Language: {language}")

    success = create_bm25_index_from_vector_store(
        vector_store_path=vector_store_path,
        collection_name=collection,
        bm25_path=bm25_path,
        documents_path=documents_path,
        language=language
    )

    if success:
        logger.info("✓ Index built successfully")
    else:
        logger.error("✗ Index building failed")


if __name__ == "__main__":
    main()
