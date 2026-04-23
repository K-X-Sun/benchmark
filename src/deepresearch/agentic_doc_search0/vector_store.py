import os

# Embeddings and vector store
import ollama
import chromadb

from typing import List, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from deepresearch import ASSETS_PATH
from deepresearch.utilities.logs import get_logger


logger = get_logger(__file__)


class VectorStore:
    """Vector store using ChromaDB and Ollama embeddings"""

    def __init__(
        self,
        embedding_model: str,
        collection_name: str = "documents",
        persist_directory: str = ASSETS_PATH / "chroma_db",
    ):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.embedding_model = embedding_model

        # Verify Ollama model is available with custom endpoint
        ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        logger.info(f"Using Ollama endpoint: {ollama_host}")
        logger.info(f"Using Ollama embedding model: {embedding_model}")

        try:
            # Initialize Ollama client with custom host
            from ollama import Client
            ollama_client = Client(host=ollama_host)

            # Test the model with a simple embedding
            ollama_client.embeddings(model=embedding_model, prompt="test")
            logger.info("Ollama embedding model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Ollama model '{embedding_model}' from {ollama_host}: {e}")
            logger.info(f"Make sure to run: ollama pull {embedding_model}")
            logger.info(f"Or set OLLAMA_HOST environment variable to your Ollama endpoint")
            raise

        # Initialize ChromaDB with new persistent client
        logger.info(f"Initializing ChromaDB with persist_directory: {persist_directory}")
        self.client = chromadb.PersistentClient(path=persist_directory)

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        logger.info(f"Collection '{collection_name}' ready (current count: {self.collection.count()})")


    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using Ollama in parallel with error handling"""

        def get_single_embedding(index: int, text: str) -> tuple:
            try:
                response = ollama.embeddings(
                    model=self.embedding_model,
                    prompt=text
                )
                return (index, response['embedding'], None)
            except Exception as e:
                return (index, None, str(e))

        max_workers = min(10, len(texts))
        embeddings = [None] * len(texts)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(get_single_embedding, i, text)
                for i, text in enumerate(texts)
            ]

            # Process with progress bar
            for future in tqdm(as_completed(futures), total=len(texts), desc="Generating embeddings"):
                index, embedding, error = future.result()

                if error:
                    print(f"Error processing text at index {index}: {error}")
                    # You could implement retry logic here
                    continue

                embeddings[index] = embedding

        return embeddings

    def add_chunks(self, chunks: List[Dict]):
        """Add chunks to vector store"""
        logger.info(f"Adding {len(chunks)} chunks to vector store")

        texts = [chunk['content'] for chunk in chunks]
        metadatas = [chunk['metadata'] for chunk in chunks]
        ids = [f"chunk_{i}" for i in range(len(chunks))]

        # Generate embeddings using Ollama
        logger.info("Generating embeddings for chunks using Ollama")
        embeddings = self._get_embeddings(texts)
        logger.info("Embeddings generated successfully")

        # Add to collection in batches
        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            end_idx = min(i + batch_size, len(chunks))

            self.collection.add(
                embeddings=embeddings[i:end_idx],
                documents=texts[i:end_idx],
                metadatas=metadatas[i:end_idx],
                ids=ids[i:end_idx]
            )
            logger.debug(f"Added batch {i//batch_size + 1}: chunks {i}-{end_idx}")

        logger.info(f"Successfully added {len(chunks)} chunks to vector store")

    def search(self, query: str, k: int = 4) -> List[Dict]:
        """Search for similar chunks"""
        logger.debug(f"Searching for top {k} similar chunks for query: '{query[:100]}...'")

        # Generate query embedding using Ollama
        response = ollama.embeddings(
            model=self.embedding_model,
            prompt=query
        )
        query_embedding = response['embedding']

        # Search
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k
        )

        # Format results
        chunks = []
        if results['documents'] and len(results['documents']) > 0:
            for i in range(len(results['documents'][0])):
                chunks.append({
                    'content': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i] if 'distances' in results else None
                })

        logger.info(f"Found {len(chunks)} relevant chunks")
        return chunks

    def clear(self):
        """Clear the collection"""
        logger.warning(f"Clearing collection: {self.collection_name}")
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        logger.info("Collection cleared successfully")
