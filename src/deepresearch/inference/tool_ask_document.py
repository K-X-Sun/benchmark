import os
import json
import time
import re
from typing import Union, Optional, List, Dict, Tuple
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

from deepresearch import ASSETS_PATH
from deepresearch.utilities.logs import get_logger
from deepresearch.utilities.llm import count_tokens, get_default_llm_client, remove_think_tag
from deepresearch.utilities.reader import read_text, read_docx, read_pdf
from deepresearch.agentic_doc_search.vector_store import VectorStore

from qwen_agent.tools.base import BaseTool, register_tool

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

@register_tool("ask_documents", allow_overwrite=True)
class AskDocuments(BaseTool):
    name = "ask_documents"
    description = (
        "Answers questions using indexed technical documents with smart retrieval. "
        "Performs semantic search across document indices, retrieves relevant raw content, "
        "and generates accurate answers with precise citations. Uses LLM-powered ranking "
        "for superior relevance scoring. Optimized for multi-document knowledge bases."
    )
    parameters = {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The user's question to answer using the indexed documents"
            },
            "retrieval_strategy": {
                "type": "string",
                "enum": ["llm", "hybrid", "keyword"],
                "description": "Strategy for retrieving relevant chunks (llm=LLM-based ranking, hybrid=mixed, keyword=keyword matching)",
                "default": "llm"
            },
            "include_context": {
                "type": "boolean",
                "description": "Include surrounding context from adjacent chunks",
                "default": True
            }
        },
        "required": ["question"],
    }

    def __init__(self, cfg: Optional[dict] = None):
        super().__init__(cfg)

        self.llm = get_default_llm_client()
        self.max_context_tokens = self.llm.config.max_prompt_tokens

        # Cache for loaded indices and documents
        self.index_cache = {}
        self.document_cache = {}

        # batch size
        self.rank_document_batch_size = int(os.getenv("RANK_DOCUMENT_BATCH_SIZE", 10))
        self.rank_chunk_batch_size = int(os.getenv("RANK_CHUNK_BATCH_SIZE", 50))
        self.max_document_chunks = int(os.getenv("MAX_ASK_DOCUMENT_CHUNKS", 7))

        # Load indices from environment variables
        index_root_dir = cfg.get("index_dir", os.getenv("DOCUMENT_INDEX_DIR", "."))
        self.index_dir = Path(index_root_dir) / "index"
        self.persist_directory = Path(index_root_dir) / "chroma_db"
        self._load_resources()

        self.vector_store = None
        if self.persist_directory.exists():
            self.vector_store = VectorStore(
                embedding_model=cfg.get("embedding_model", "bge-m3"),
                collection_name=cfg.get("collection_name", "documents_abstract"),
                persist_directory=self.persist_directory
            )

            # Check if collection already has documents
            current_count = self.vector_store.collection.count()
            if current_count > 0:
                logger.info(f"Found document abstract index with {current_count} chunks")
            else:
                logger.info("No document abstract index found!")
                self.vector_store = None

        logger.info(f"Initialized AskDocuments:")
        logger.info(f"  {self.index_dir=}")
        logger.info(f"  {self.max_context_tokens=}")
        logger.info(f"  {self.rank_document_batch_size=}")
        logger.info(f"  {self.rank_chunk_batch_size=}")
        logger.info(f"  {self.max_document_chunks=}")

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

    def _load_document(self, doc_path: str) -> Optional[str]:
        """Load document content with caching"""
        doc_key = Path(doc_path).name
        try:
            if doc_path.endswith('.pdf'):
                content = read_pdf(doc_path)
            elif doc_path.endswith('.docx'):
                content = read_docx(doc_path)
            elif doc_path.endswith('txt') or doc_path.endswith('md'):
                content = read_text(doc_path)
            else:
                logger.warning(f"Unsupported file format: {doc_path}")
                return None

            self.document_cache[doc_key] = content
            logger.info(f"  ✓ Loaded document: {doc_key}")
            return content

        except Exception as e:
            logger.error(f"Failed to load document {doc_path}: {e}")
            return None

    def _load_index(self, index_file: str) -> Optional[Dict]:
        """Load document index from JSON file with caching"""
        if index_file in self.index_cache:
            return self.index_cache[index_file]

        try:
            with open(index_file, 'r', encoding='utf-8') as f:
                index_data = json.load(f)
            self.index_cache[index_file] = index_data
            doc_title = index_data.get('document_metadata', {}).get('title', Path(index_file).stem)
            doc_path = index_data.get('document_metadata', {}).get('path')
            if not doc_path or not Path(doc_path).exists():
                logger.warning(f"Document path does not exist for {doc_title}")
                return None

            logger.debug(f"  ✓ Loaded index: {doc_title}")
            return index_data
        except Exception as e:
            logger.error(f"Failed to load index {index_file}: {e}")
            return None

    def _extract_query_keywords(self, question: str) -> List[str]:
        """Extract important keywords from the question"""
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
                     'of', 'with', 'is', 'are', 'was', 'were', 'what', 'how', 'why', 'when',
                     'where', 'who', 'which', 'does', 'do', 'did', 'can', 'could', 'would'}

        words = re.findall(r'\b\w+\b', question.lower())
        keywords = [w for w in words if w not in stop_words and len(w) > 2]

        return keywords

    def _keyword_rank_documents(self, question: str, indices: List[Dict]) -> List[Tuple[Dict, float]]:
        """Fallback keyword-based document ranking"""
        keywords = self._extract_query_keywords(question)
        ranked_docs = []

        for index in indices:
            overview = index.get('overview', '').lower()
            terminology = ' '.join(index.get('document_terminology', {}).keys()).lower()

            score = sum(1 for kw in keywords if kw in overview or kw in terminology) / max(len(keywords), 1)
            ranked_docs.append((index, score))

        ranked_docs.sort(key=lambda x: x[1], reverse=True)
        return ranked_docs

    def _keyword_rank_chunks(self, question: str, chunks: List[Dict]) -> List[Tuple[Dict, float]]:
        """Fallback keyword-based chunk ranking"""
        keywords = self._extract_query_keywords(question)
        ranked_chunks = []

        for chunk in chunks:
            summary = chunk.get('summary', '').lower()
            score = sum(1 for kw in keywords if kw in summary) / max(len(keywords), 1)
            ranked_chunks.append((chunk, score))

        ranked_chunks.sort(key=lambda x: x[1], reverse=True)
        return ranked_chunks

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

    def _llm_rank_documents(self, question: str, indices: List[Dict]) -> List[Tuple[Dict, float]]:
        """Use LLM to rank documents by relevance to the question (parallel with progress)"""
        logger.info("--- Using LLM to rank documents ---")

        if not indices:
            logger.warning("No documents to rank")
            return []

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
                executor.submit(self._rank_batch, question, batch, 'document'): (idx, batch)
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

        if not all_ranked_docs:
            logger.warning("LLM ranking produced no results, falling back to keyword matching")
            return self._keyword_rank_documents(question, indices)

        # Sort by score
        all_ranked_docs.sort(key=lambda x: x[1], reverse=True)

        # Log final statistics
        scores = [score for _, score in all_ranked_docs]
        logger.info(
            f"✓ Ranking complete: {len(all_ranked_docs)} documents | "
            f"Batches: {completed_batches} success, {failed_batches} failed | "
            f"Score range: [{min(scores):.2f}, {max(scores):.2f}] | "
            f"Mean: {sum(scores)/len(scores):.2f}"
        )

        return all_ranked_docs

    def _llm_rank_chunks(self, question: str, chunks: List[Dict], top_k: int = 20) -> List[Tuple[Dict, float]]:
        """Use LLM to rank chunks within documents by relevance"""
        logger.info(f"--- Using LLM to rank {len(chunks)} chunks ---")

        # For efficiency, do initial filtering with keywords first
        if len(chunks) > 50:
            logger.info("Pre-filtering chunks with keyword matching...")
            keyword_ranked = self._keyword_rank_chunks(question, chunks)
            chunks = [c for c, _ in keyword_ranked[:50]]

        batch_size = getattr(self, 'rank_chunk_batch_size', 20)
        all_ranked_chunks = []

        for batch_start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[batch_start:batch_start + batch_size]
            ranked_batch = self._rank_batch(question, batch_chunks, item_type='chunk')
            all_ranked_chunks.extend(ranked_batch)

        if not all_ranked_chunks:
            logger.warning("LLM chunk ranking failed, falling back to keyword matching")
            return self._keyword_rank_chunks(question, chunks)[:top_k]

        # Sort by score and return top k
        all_ranked_chunks.sort(key=lambda x: x[1], reverse=True)
        logger.info(f"LLM ranked chunks, returning top {min(top_k, len(all_ranked_chunks))}")
        return all_ranked_chunks[:top_k]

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

    def _extract_raw_content(self, document_text: str, chunk_location: Dict,
                           include_context: bool = False) -> str:
        """Extract raw content from document using chunk location"""
        char_start = chunk_location['char_start']
        char_end = chunk_location['char_end']

        # Extract the main chunk
        content = document_text[char_start:char_end]

        if include_context:
            # Add surrounding context
            context_size = 500
            context_start = max(0, char_start - context_size)
            context_end = min(len(document_text), char_end + context_size)

            before_context = document_text[context_start:char_start]
            after_context = document_text[char_end:context_end]

            if before_context:
                content = f"[...{before_context}]\n\n{content}"
            if after_context:
                content = f"{content}\n\n[{after_context}...]"

        return content

    def _rag_rank_indexes(self, indices, question, k):
        logger.info(f"Retrieving top {k} relevant documents from {len(indices)} by abstract embedings.")
        chunks = self.vector_store.search(question, k=k)
        available_paths = set(chunk["metadata"]["file_path"] for chunk in chunks)
        new_indices = []
        for indice in indices:
            if indice["document_metadata"]["path"] in available_paths:
                new_indices.append(indice)

        return new_indices

    def _retrieve_relevant_content(self, question: str, strategy: str, include_context: bool) -> List[Dict]:
        """Retrieve the most relevant raw content for answering the question"""

        indices = list(self.index_cache.values())
        if not indices:
            logger.warning("No indices loaded!")
            return []

        # Step 0: Select most relevant documents by abstract embedings
        k = 15
        if self.vector_store and len(indices) > k:
            indices = self._rag_rank_indexes(indices, question, k)

        # Step 1: Rank documents
        logger.info("--- Step 1: Ranking documents by relevance ---")
        logger.info(f"Ranking {len(indices)} documents by document index files with LLM!")
        if strategy == "llm":
            ranked_docs = self._llm_rank_documents(question, indices)
        else:
            ranked_docs = self._keyword_rank_documents(question, indices)

        # Select top documents with reasonable scores
        relevant_docs = [(doc, score) for doc, score in ranked_docs if score > 0.1]
        if not relevant_docs:
            relevant_docs = ranked_docs[:5]

        logger.info(f"Selected {len(relevant_docs)} relevant documents:")
        for doc, score in relevant_docs[:5]:
            title = doc.get('document_metadata', {}).get('title', 'Unknown')
            logger.info(f"  - {title}: {score:.3f}")

        # Step 2: Collect chunks from relevant documents
        logger.info("--- Step 2: Collecting chunks from relevant documents ---")
        all_chunks = []

        for doc, doc_score in relevant_docs:
            doc_title = doc.get('document_metadata', {}).get('title', 'Unknown')
            doc_path = doc.get('document_metadata', {}).get('path')
            for chunk in doc.get('chunks', []):
                chunk_with_meta = chunk.copy()
                chunk_with_meta['document_title'] = doc_title
                chunk_with_meta['document_path'] = doc_path
                chunk_with_meta['document_score'] = doc_score
                chunk_with_meta['document_metadata'] = doc.get('document_metadata', {})
                all_chunks.append(chunk_with_meta)

        logger.info(f"Collected {len(all_chunks)} chunks total")

        # Step 3: Rank chunks
        if strategy == "llm":
            ranked_chunks = self._llm_rank_chunks(question, all_chunks, top_k=self.max_document_chunks)
        else:
            ranked_chunks = self._keyword_rank_chunks(question, all_chunks)[:self.max_document_chunks]

        # Step 4: Retrieve raw content
        logger.info(f"--- Step 3: Retrieving chunks' content ---")
        retrieved_content = []
        total_tokens = 0

        for chunk, score in ranked_chunks:
            doc_title = chunk['document_title']
            doc_path = chunk['document_path']
            if not doc_path:
                logger.warning(f"doc_path is empty for {doc_title}")
                continue

            # Find raw document
            if not doc_title in self.document_cache:
                self._load_document(doc_path)

            doc_key = Path(doc_path).name
            raw_doc = self.document_cache.get(doc_key)
            if not raw_doc:
                logger.warning(f"Raw document not found for {doc_title}")
                continue

            # Extract raw content
            raw_content = self._extract_raw_content(
                raw_doc,
                chunk['location'],
                include_context
            )

            # Check token budget
            content_tokens = count_tokens(raw_content)
            if total_tokens + content_tokens > self.max_context_tokens:
                logger.info(f"Token budget exceeded, stopping at {len(retrieved_content)} chunks")
                break

            retrieved_content.append({
                'document_title': doc_title,
                'document_metadata': chunk['document_metadata'],
                'chunk_id': chunk['chunk_id'],
                'chunk_summary': chunk['summary'],
                'raw_content': raw_content,
                'location': chunk['location'],
                'relevance_score': score,
                'tokens': content_tokens
            })

            total_tokens += content_tokens

            logger.info(f"  ✓ Chunk {chunk['chunk_id']} from '{doc_title}' "
                        f"(score: {score:.3f}, tokens: {content_tokens})")

        logger.info(f"Total retrieved tokens: {total_tokens:,}")
        return retrieved_content

    def _generate_answer(self, question: str, retrieved_content: List[Dict]) -> str:
        """Generate answer using retrieved content"""

        # Build context from retrieved content
        context_parts = []
        for i, content in enumerate(retrieved_content, 1):
            doc_title = content['document_title']
            chunk_id = content['chunk_id']
            raw_content = content['raw_content']

            context_parts.append(
                f"[Source {i}] Document: {doc_title}, Chunk {chunk_id + 1}\n"
                f"{raw_content}\n"
            )

        context = "\n" + "="*80 + "\n".join(context_parts)

        # Create prompt
        prompt = f"""Answer the following question using ONLY the information provided in the source documents below.

**Critical Instructions:**
1. Base your answer EXCLUSIVELY on the provided sources
2. Cite specific sources using [Source N] notation
3. If the sources don't contain enough information to fully answer the question, explicitly state what's missing
4. Include specific facts, figures, and technical details from the sources
5. Maintain technical accuracy - use exact terminology from sources
6. If sources conflict, note the discrepancy
7. Be comprehensive but concise

**Question:** {question}

**Source Documents:**
{context}

**Your Answer (with citations):**"""

        msgs = [{"role": "user", "content": prompt}]
        answer = self.llm.call(msgs, caller_name="GenerateAnswer")
        answer = remove_think_tag(answer)

        return answer.strip()

    def _format_final_response(self, question: str, answer: str,
                               retrieved_content: List[Dict]) -> Dict:
        """Format the final response with answer and metadata"""
        sources = []
        for content in retrieved_content:
            sources.append({
                'document': content['document_title'],
                'document_metadata': content['document_metadata'],
                'chunk_id': content['chunk_id'],
                'location': content['location'],
                'relevance_score': round(content['relevance_score'], 3),
                'summary': content['chunk_summary']
            })

        return {
            'question': question,
            'answer': answer,
            'sources': sources,
            'num_sources_used': len(sources),
            'total_tokens_retrieved': sum(c['tokens'] for c in retrieved_content)
        }

    def call(self, params: Union[str, dict], **kwargs) -> Dict:
        """
        Answer a question using indexed documents with smart retrieval.

        Args:
            params: Dictionary with question and optional parameters

        Returns:
            Dictionary with answer, sources, and metadata
        """
        try:
            # Parse parameters
            if isinstance(params, str):
                params = {"question": params}

            question = params.get("question", "")
            if not question:
                return {"error": "No question provided"}

            strategy = params.get("retrieval_strategy", "llm")
            include_context = params.get("include_context", True)

            logger.info(f"{'='*80}")
            logger.info(f"Question: {question}")
            logger.info(f"{'='*80}")
            logger.info(f"Strategy: {strategy}")
            logger.info(f"Loaded indices: {len(self.index_cache)}, documents: {len(self.document_cache)}")

            # Check if resources are loaded
            if not self.index_cache:
                return {"error": "No document indices loaded. Check INDEX_DIR environment variable."}

            # Retrieve relevant content
            retrieved_content = self._retrieve_relevant_content(
                question, strategy, include_context
            )

            if not retrieved_content:
                return {
                    "question": question,
                    "answer": "I couldn't find relevant information in the provided documents to answer this question.",
                    "sources": [],
                    "num_sources_used": 0
                }

            # Generate answer
            logger.info("--- Generating answer ---")
            answer = self._generate_answer(question, retrieved_content)

            # Format response
            response = self._format_final_response(question, answer, retrieved_content)

            logger.info(f"{'='*80}")
            logger.info("✓ Answer generated successfully!")
            logger.info(f"  Sources used: {response['num_sources_used']}")
            logger.info(f"  Tokens retrieved: {response['total_tokens_retrieved']:,}")
            logger.info(f"{'='*80}")

            return json.dumps(response, indent=2)

        except Exception as e:
            error_msg = f"Error during question answering: {str(e)}"
            logger.error(f"❌ {error_msg}")
            import traceback
            traceback.print_exc()
            return {"error": error_msg}


# Example usage
if __name__ == "__main__":
    # Initialize QA tool (auto-loads from environment variables)
    cfg = {
        "index_dir": ASSETS_PATH / "Documents_index_Qasper"
    }
    qa_tool = AskDocuments(cfg)

    # Ask a question - simple interface now!
    question = "How big is the ANTISCAM dataset?"

    result = qa_tool.call({
        "question": question,
        "max_chunks": 2,
        "retrieval_strategy": "llm",  # "llm", "hybrid", or "keyword"
        "include_context": True
    })

    result = json.loads(result)
    # Display result
    logger.info("="*80)
    logger.info("ANSWER:")
    logger.info("="*80)
    logger.info(result.get('answer', result.get('error', 'No answer')))

    if 'sources' in result:
        logger.info("="*80)
        logger.info("SOURCES:")
        logger.info("="*80)
        for i, source in enumerate(result['sources'], 1):
            logger.info(f"[{i}] {source['document']} - Chunk {source['chunk_id'] + 1}")
            logger.info(f"    Relevance: {source['relevance_score']:.3f}")
            logger.info(f"    Location: chars {source['location']['char_start']}-{source['location']['char_end']}")

        # Save result to file
        output_file = "qa_result.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        logger.info(f"✓ Full result saved to {output_file}")
