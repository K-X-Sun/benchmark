import os
import json
import re
import traceback

from pathlib import Path
from typing import List, Dict

from deepresearch import ASSETS_PATH
from deepresearch.utilities.logs import get_logger
from deepresearch.utilities.llm import get_default_llm_client, count_tokens, remove_think_tag
from deepresearch.agentic_doc_search.prepare_questions import (
    prepare_qasper_questions,
    filter_questions
)
from deepresearch.agentic_doc_search.batch_processor import (
    ProcessingMode,
    process_batch,
    generate_summary
)
from deepresearch.agentic_doc_search.text_chunker import (
    TextChunker,
    SegmentedTextChunker
)
from deepresearch.agentic_doc_search.vector_store import VectorStore


logger = get_logger(__file__)

# ============================================================================
# RAG QA System
# ============================================================================

class RAGQASystem:
    """
    RAG-based Question Answering System using OpenAI API
    """

    def __init__(
        self,
        documents_folder: str,
        chunk_documents_folder: Path,
        chunk_size: int = 4000,
        chunk_overlap: int = 10,
        embedding_model: str = "bge-m3",
        persist_directory: str = ASSETS_PATH / "chroma_db",
        collection_name: str = "documents"
    ):
        """
        Initialize RAG QA System

        Args:
            documents_folder: Path to folder containing documents
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            embedding_model: Sentence transformer model name
            persist_directory: Directory to persist vector database
            collection_name: Name of the ChromaDB collection
            logger: Custom logger (optional)
            log_file: Path to log file (optional)
            log_level: Logging level
        """

        logger.info("="*80)
        logger.info("Initializing RAG QA System")
        logger.info("="*80)

        self.documents_folder = documents_folder
        logger.info(f"Documents folder: {documents_folder}")

        self.llm = get_default_llm_client()
        logger.info("OpenAI client initialized")

        # Initialize components
        logger.info("Initializing components...")
        if chunk_documents_folder:
            self.chunker = SegmentedTextChunker(chunk_documents_folder=chunk_documents_folder)
        else:
            self.chunker = TextChunker(documents_folder, chunk_size, chunk_overlap)

        self.vector_store = VectorStore(
            embedding_model=embedding_model,
            collection_name=collection_name,
            persist_directory=persist_directory,
        )

        logger.info("RAG QA System initialization complete")

    def load_and_index_documents(self, force_reload: bool = False):
        """
        Load documents from folder and index them

        Args:
            force_reload: Force reload even if collection exists
        """
        logger.info("="*80)
        logger.info("Starting document loading and indexing process")
        logger.info("="*80)

        # Check if collection already has documents
        current_count = self.vector_store.collection.count()
        if current_count > 0 and not force_reload:
            logger.info(f"Found existing index with {current_count} chunks")
            logger.info("Skipping reload (use force_reload=True to reload)")
            return

        if force_reload:
            logger.info("Force reload enabled - clearing existing index")
            self.vector_store.clear()

        # Chunk documents
        chunks = self.chunker.chunk_documents()

        # Index chunks
        self.vector_store.add_chunks(chunks)

        logger.info("="*80)
        logger.info("Document loading and indexing complete")
        logger.info("="*80)

    def retrieve_context(self, query: str, k: int = 4) -> List[Dict]:
        """
        Retrieve relevant chunks for a query

        Args:
            query: Search query
            k: Number of chunks to retrieve

        Returns:
            List of relevant chunks
        """
        logger.info(f"Retrieving top {k} relevant chunks for query")
        chunks = self.vector_store.search(query, k=k)

        for i, chunk in enumerate(chunks, 1):
            logger.debug(f"Chunk {i}: {chunk['metadata'].get('filename', 'unknown')} "
                            f"(similarity: {1 - chunk.get('distance', 0):.3f})")

        return chunks

    def generate_answer(
        self,
        query: str,
        context_chunks: List[Dict]
    ) -> str:
        """
        Generate answer using OpenAI API

        Args:
            query: User question
            context_chunks: Retrieved context chunks
        Returns:
            Generated answer
        """
        # Build context from chunks
        context = "\n\n".join([
            f"[Source {i+1}: {chunk['metadata'].get('filename', 'unknown')}]\n{chunk['content']}"
            for i, chunk in enumerate(context_chunks)
        ])

        # Create prompt
        system_message = """You are a helpful AI assistant that answers questions based on the provided context.
Follow these rules:
1. Only use information from the provided context to answer questions
2. If the context doesn't contain enough information, say so clearly
3. Cite the source number [Source X] when using information from a specific source
4. Be concise but comprehensive
5. If you're uncertain, express that uncertainty"""

        user_message = f"""Context:
{context}

Question: {query}

Please provide a detailed answer based on the context above."""

        # Estimate tokens
        total_tokens = count_tokens(system_message + user_message)
        logger.info(f"Estimated context tokens: {total_tokens}")

        try:
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message}
            ]
            response = self.llm.call(messages, caller_name=f"GenerateAnswer")
            response = remove_think_tag(response)
            return response

        except Exception as e:
            logger.error(f"Error generating answer: {str(e)}", exc_info=True)
            return f"Error generating answer: {str(e)}"

    def ask(
        self,
        question: str,
        k: int = 4,
        return_sources: bool = True
    ) -> Dict:
        """
        Ask a question and get an answer

        Args:
            question: The question to ask
            k: Number of chunks to retrieve
            return_sources: Whether to return source chunks

        Returns:
            Dictionary with answer and optionally sources
        """
        logger.info("="*80)
        logger.info(f"Question: {question}")
        logger.info("="*80)

        # Retrieve relevant chunks
        chunks = self.retrieve_context(question, k=k)

        # Generate answer
        answer = self.generate_answer(
            query=question,
            context_chunks=chunks
        )

        logger.info(f"Answer generated: {answer[:100]}...")

        result = {
            "question": question,
            "answer": answer
        }

        if return_sources:
            result["sources"] = chunks
            logger.info(f"Returning {len(chunks)} source chunks")

            for i, chunk in enumerate(chunks, 1):
                logger.debug(f"Source {i}: {chunk['metadata'].get('filename', 'unknown')} - "
                                f"{chunk['content'][:100]}...")

        logger.info("="*80)
        return result


def process_single_question(qa_data: Dict, output_dir: Path, config: Dict) -> Dict:
    """
    Unified worker function for RAG question processing (both parallel and sequential modes).

    Args:
        qa_data: Question data dictionary
        output_dir: Output directory path
        config: Configuration dictionary with RAG settings
                - For sequential mode: must include pre-initialized 'qa_system'
                - For parallel mode: includes RAG initialization parameters

    Returns:
        Result dictionary with status and details
    """
    question_id = qa_data.get("question_id", "unknown")
    question = qa_data["question"]

    try:
        logger.info(f"Processing question: {question_id}")
        logger.info(f"Question: {question[:100]}...")

        # Get or initialize QA system
        if "qa_system" in config:
            # Sequential mode: use pre-initialized system
            qa_system = config["qa_system"]
        else:
            # Parallel mode: initialize system for this worker
            qa_system = RAGQASystem(
                documents_folder=config["documents_folder"],
                chunk_documents_folder=config["chunk_documents_folder"],
                chunk_size=config.get("chunk_size", 4000),
                chunk_overlap=config.get("chunk_overlap", 10),
                embedding_model=config.get("embedding_model", "bge-m3"),
                persist_directory=config.get("persist_directory", "./chroma_db"),
                collection_name=config.get("collection_name", "documents")
            )
            qa_system.load_and_index_documents(force_reload=config.get("force_reload", False))

        # Process question
        result = qa_system.ask(
            question=question,
            k=config.get("k", 5),
            return_sources=True
        )

        # Add any additional metadata from qa_data
        for key, value in qa_data.items():
            if key not in result and key not in ["question", "answer"]:
                result[key] = value

        logger.info(f"✓ Question {question_id} completed")

        return {
            "question_id": question_id,
            "status": "success",
            "result": result
        }

    except Exception as e:
        error_msg = f"Error processing question {question_id}: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())

        return {
            "question_id": question_id,
            "status": "error",
            "error": str(e),
            "traceback": traceback.format_exc()
        }

# ============================================================================
# Main Function
# ============================================================================
def main():
    """
    RAG QA System with flexible batch processing support
    """
    import argparse
    from multiprocessing import cpu_count

    parser = argparse.ArgumentParser(description="Process questions using RAG QA System")

    # Model and output arguments
    parser.add_argument("--model", type=str, default=os.getenv("MODEL"))
    parser.add_argument("--output", type=str, default="./output_rag")
    parser.add_argument("--temperature", type=float, default=float(os.getenv('TEMPERATURE', '0.6')))
    parser.add_argument("--top_p", type=float, default=0.95)

    parser.add_argument(
        "--chunk_documents_folder",
        type=str,
        help="Path to chunked documents folder"
    )

    # RAG-specific arguments
    parser.add_argument(
        "--documents_folder",
        type=str,
        default=str(ASSETS_PATH / "qasper_data" / "paper_contents" / "test"),
        help="Path to documents folder"
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=4000,
        help="Size of text chunks"
    )
    parser.add_argument(
        "--chunk_overlap",
        type=int,
        default=10,
        help="Overlap between chunks"
    )
    parser.add_argument(
        "--embedding_model",
        type=str,
        default="bge-m3",
        help="Ollama embedding model name"
    )
    parser.add_argument(
        "--persist_directory",
        type=str,
        default="./chroma_db",
        help="ChromaDB persistence directory"
    )
    parser.add_argument(
        "--collection_name",
        type=str,
        default="documents",
        help="ChromaDB collection name"
    )
    parser.add_argument(
        "--k",
        type=int,
        default=0,
        help="Number of chunks to retrieve"
    )
    parser.add_argument(
        "--force_reload",
        action="store_true",
        help="Force reload and reindex documents"
    )
    parser.add_argument(
        "--dataset_split",
        type=str,
        choices=["train", "validation", "test"],
        default="test",
        help="QASPER dataset split (for qasper mode)"
    )
    parser.add_argument(
        "--papers_limit",
        type=int,
        help="Limit number of qasper papers to process"
    )
    parser.add_argument(
        "--questions_per_paper",
        type=int,
        help="Limit questions per qasper paper"
    )
    parser.add_argument(
        "--use_augment_question",
        action="store_true",
        default=True,
        help="Use augmented questions from QASPER (for qasper mode)"
    )
    parser.add_argument(
        "--ref_predicted_answer_file",
        type=str,
        default=None,
        help="Only process questions in this file"
    )

    # Processing arguments
    parser.add_argument(
        "--num_workers",
        type=int,
        default=min(4, cpu_count()),
        help="Number of parallel workers (default: min(4, cpu_count))"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=10,
        help="Batch size for sequential processing"
    )
    parser.add_argument(
        "--no_resume",
        action="store_true",
        help="Start from scratch instead of resuming"
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Global limit on number of questions to process"
    )

    args = parser.parse_args()

    # Setup output directory
    output_dir = Path(f"{args.output}_{args.chunk_size}")
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_file = output_dir / "progress.json"

    logger.info("="*80)
    logger.info("RAG QA System - Batch Processing")
    logger.info("="*80)
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Progress file: {progress_file}")
    logger.info(f"Chunk Documents Folder: {args.chunk_documents_folder}")
    logger.info(f"Documents folder: {args.documents_folder}")
    logger.info(f"Processing mode: {'parallel' if args.num_workers == 1 else 'sequential'}")
    logger.info(f"Number of workers: {args.num_workers}")

    try:
        # Prepare questions based on input mode
        qa_datas = prepare_qasper_questions(
            use_augment_question=args.use_augment_question,
            dataset_split=args.dataset_split,
            papers_limit=args.papers_limit,
            questions_per_paper=args.questions_per_paper,
            total_limit=args.limit
            )

        if not qa_datas:
            logger.error("No questions to process!")
            exit(1)

        qa_datas = filter_questions(args.ref_predicted_answer_file, qa_datas)

        # RAG system configuration
        if args.chunk_documents_folder:
            k = 20
            logger.info(f"Using {k=} for segmented chunks!")
        else:
            k = args.k if args.k else 15000 // args.chunk_size
        persist_directory = f"{args.persist_directory}/{args.chunk_size}"

        # Initialize RAG system once to avoid duplicated documents chunking in parallel
        rag_config = {
            "documents_folder": args.documents_folder,
            "chunk_documents_folder": args.chunk_documents_folder,
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap,
            "embedding_model": args.embedding_model,
            "persist_directory": persist_directory,
            "collection_name": args.collection_name,
            "k": k,
            "force_reload": args.force_reload
        }
        logger.info(f"Initializing RAG QA System...{rag_config=}")
        qa_system = RAGQASystem(
            documents_folder=args.documents_folder,
            chunk_documents_folder=args.chunk_documents_folder,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            embedding_model=args.embedding_model,
            persist_directory=persist_directory,
            collection_name=args.collection_name
        )

        # Load and index documents
        logger.info("Loading and indexing documents...")
        qa_system.load_and_index_documents(force_reload=args.force_reload)

        # Determine processing mode
        mode = ProcessingMode.PARALLEL if args.num_workers > 1 else ProcessingMode.SEQUENTIAL

        # Process questions using unified process_batch
        logger.info(f"Starting {mode.value} processing...")
        progress_data = process_batch(
            items=qa_datas,
            output_dir=output_dir,
            progress_file=progress_file,
            worker_func=process_single_question,
            worker_config=rag_config,
            mode=mode,
            num_workers=args.num_workers,
            resume=not args.no_resume,
            item_id_key="question_id",
            log_interval=10,
            batch_size=args.batch_size
        )

        additional_info = {
            "processing_mode": "sequential",
            "batch_size": args.batch_size,
            "rag_config": {
                "chunk_size": args.chunk_size,
                "chunk_overlap": args.chunk_overlap,
                "embedding_model": args.embedding_model,
                "k": k
            }
        }

        # Generate summary report
        summary = generate_summary(
            progress_data=progress_data,
            output_dir=output_dir,
            additional_info=additional_info
        )

        logger.info("="*80)
        logger.info("RAG QA System - Processing Complete")
        logger.info("="*80)
        logger.info(f"Total questions: {summary['total_items']}")
        logger.info(f"Successfully processed: {summary['success']}")
        logger.info(f"Errors: {summary['errors']}")
        logger.info(f"Results saved in: {output_dir}")

    except Exception as e:
        logger.error(f"Error in main: {str(e)}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
