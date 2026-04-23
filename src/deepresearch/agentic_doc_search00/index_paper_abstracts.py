import json
from pathlib import Path
from typing import List, Dict, Optional, Any

from deepresearch import ASSETS_PATH
from deepresearch.utilities.logs import get_logger
from deepresearch.agentic_doc_search.vector_store import VectorStore

logger = get_logger(__file__)

def load_papers_from_json(json_path: Path) -> List[Dict[str, str]]:
    """
    Load papers data from JSON file.

    Args:
        json_path: Path to the JSON file containing papers data

    Returns:
        List of paper dictionaries
    """
    try:
        if not json_path.exists():
            logger.error(f"JSON file not found: {json_path}")
            return []

        with open(json_path, 'r', encoding='utf-8') as f:
            papers = json.load(f)

        logger.info(f"Loaded {len(papers)} papers from {json_path}")
        return papers

    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON format in {json_path}: {str(e)}")
        return []
    except Exception as e:
        logger.error(f"Error loading papers from JSON: {str(e)}")
        return []

def prepare_abstract_chunks(papers: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """
    Prepare paper abstracts as chunks for embedding.
    Each abstract is embedded directly as a single chunk.

    Args:
        papers: List of paper dictionaries

    Returns:
        List of chunk dictionaries with abstract as content
    """
    chunks = []
    skipped = 0

    for idx, paper in enumerate(papers):
        abstract = paper.get("abstract", "").strip()

        # Skip papers without valid abstracts
        if not abstract or abstract == "Abstract not found" or len(abstract) < 50:
            logger.warning(f"Skipping paper without valid abstract: {paper.get('title', 'unknown')}")
            skipped += 1
            continue

        # Use file path as unique ID
        paper_id = paper.get("path", f"paper_{idx}")

        # Create chunk with abstract as content
        chunk = {
            "content": abstract,  # Direct abstract embedding
            "metadata": {
                "paper_id": paper_id,
                "title": paper.get("title", "Unknown Title"),
                "file_path": paper.get("path", ""),
                "filename": paper.get("filename", Path(paper.get("path", "")).name),
            }
        }
        chunks.append(chunk)

    logger.info(f"Prepared {len(chunks)} abstracts for embedding")
    if skipped > 0:
        logger.info(f"Skipped {skipped} papers without valid abstracts")

    return chunks

def indexing_paper_abstracts(
    papers: Optional[List[Dict[str, str]]] = None,
    cfg: Optional[Dict[str, Any]] = None
) -> bool:
    """
    Index paper abstracts for semantic document search.
    Each abstract is embedded directly to enable finding relevant papers.

    Args:
        papers: List of paper dictionaries (if None, loads from json_path)
        cfg: Configuration dictionary for VectorStore

    Returns:
        True if indexing successful, False otherwise
    """
    if not papers:
        logger.error("No papers to index")
        return False

    # Initialize configuration
    cfg = cfg or {}
    collection_name = cfg.get("collection_name", "paper_abstracts")

    try:
        # Initialize vector store
        vector_store = VectorStore(
            embedding_model=cfg.get("embedding_model", "bge-m3"),
            collection_name=collection_name,
            persist_directory=cfg.get(
                "persist_directory",
                str(ASSETS_PATH / "chroma_db" / collection_name)
            )
        )

        logger.info(f"Initialized vector store: {collection_name}")

        # Check for existing documents
        initial_count = vector_store.collection.count()
        # if initial_count > 0:
        #     logger.info(f"Found {initial_count} existing abstracts in collection")
        #     logger.info("Clearing collection for fresh indexing...")
        #     # Clear collection to avoid duplicates
        #     vector_store.collection.delete(
        #         where={}  # Delete all
        #     )
        # 替换原来的代码
        if initial_count > 0:
            logger.info(f"Found {initial_count} existing abstracts in collection")
            logger.info("Clearing collection for fresh indexing...")
    
            try:
                # 获取所有文档的ID
                all_docs = vector_store.collection.get()
                if all_docs and 'ids' in all_docs and all_docs['ids']:
                 # 通过ID删除所有文档
                    vector_store.collection.delete(ids=all_docs['ids'])
                    logger.info("Collection cleared successfully")
                else:
                    logger.info("No documents to clear")
            except Exception as e:
                logger.warning(f"Could not clear collection: {e}")
                logger.info("Continuing with existing documents...")





        # Prepare abstracts for embedding
        chunks = prepare_abstract_chunks(papers)

        if not chunks:
            logger.warning("No valid abstracts to index")
            return False

        logger.info(f"Indexing {len(chunks)} paper abstracts...")

        # Add all abstracts to vector store
        vector_store.add_chunks(chunks)

        # Verify indexing
        final_count = vector_store.collection.count()

        if final_count == len(chunks):
            logger.info(f"✓ Successfully indexed {final_count} paper abstracts")
            logger.info(f"✓ Papers are now searchable by semantic similarity")
            return True
        else:
            logger.warning(f"Expected {len(chunks)} but indexed {final_count} abstracts")
            return False

    except Exception as e:
        logger.error(f"Error during indexing: {str(e)}")
        return False

def search_relevant_papers(
    query: str,
    k: int = 5,
    cfg: Optional[Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    """
    Search for relevant papers based on query.

    Args:
        query: Search query (natural language)
        k: Number of top results to return
        cfg: Configuration dictionary for VectorStore

    Returns:
        List of relevant papers with metadata

    Example:
        results = search_relevant_papers(
            "deep learning for computer vision",
            k=5
        )
        for paper in results:
            print(f"Title: {paper['title']}")
            print(f"Score: {paper['score']}")
    """
    cfg = cfg or {}
    collection_name = cfg.get("collection_name", "paper_abstracts")

    try:
        # Initialize vector store
        vector_store = VectorStore(
            embedding_model=cfg.get("embedding_model", "bge-m3"),
            collection_name=collection_name,
            persist_directory=cfg.get(
                "persist_directory",
                str(ASSETS_PATH / "chroma_db" / collection_name)
            )
        )

        # Check if collection has documents
        count = vector_store.collection.count()
        if count == 0:
            logger.warning("No papers indexed yet. Please run indexing first.")
            return []

        logger.info(f"Searching among {count} papers for: '{query}'")

        # Search for relevant papers
        results = vector_store.search(query, k=k)

        # Format results
        relevant_papers = []
        for i, result in enumerate(results):
            paper = {
                "rank": i + 1,
                "title": result.get("metadata", {}).get("title", "Unknown"),
                "file_path": result.get("metadata", {}).get("file_path", ""),
                "filename": result.get("metadata", {}).get("filename", ""),
                "abstract": result.get("content", ""),
                "score": result.get("score", 0.0),
                "paper_id": result.get("metadata", {}).get("paper_id", "")
            }
            relevant_papers.append(paper)

        logger.info(f"Found {len(relevant_papers)} relevant papers")
        return relevant_papers

    except Exception as e:
        logger.error(f"Error during search: {str(e)}")
        return []

def main():
    """Main function demonstrating indexing and search."""

    document_root_dir = ASSETS_PATH / "Documents" 

    # Configuration
    cfg = {
        "embedding_model": "bge-m3",  # Good for semantic search
        "collection_name": "paper_abstracts",
        "persist_directory": str(document_root_dir / "chroma_db")
    }

    # Path to JSON file with papers
    json_path = document_root_dir / "papers_abstracts_cleaned_v2.json"

    # Step 0: Load papers
    papers = load_papers_from_json(json_path)

    # Step 1: Index paper abstracts
    logger.info("=" * 80)
    logger.info("STEP 1: Indexing paper abstracts")
    logger.info("=" * 80)

    success = indexing_paper_abstracts(papers, cfg=cfg)

    if not success:
        logger.error("Indexing failed. Exiting.")
        return

    # Step 2: Demonstrate search functionality
    logger.info("\n" + "=" * 80)
    logger.info("STEP 2: Searching for relevant papers")
    logger.info("=" * 80)

    # Example queries
    queries = [
        "machine learning for natural language processing",
        "computer vision and image recognition",
        "neural networks and deep learning"
    ]

    for query in queries:
        logger.info(f"\nQuery: '{query}'")
        results = search_relevant_papers(query, k=3, cfg=cfg)

        if results:
            logger.info(f"Top {len(results)} relevant papers:")
            for paper in results:
                logger.info(f"  {paper['rank']}. {paper['title']}")
                logger.info(f"     Score: {paper['score']:.4f}")
                logger.info(f"     File: {paper['filename']}")
        else:
            logger.warning("No results found")

if __name__ == "__main__":
    main()
