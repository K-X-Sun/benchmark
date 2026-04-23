import json
import re

from copy import deepcopy
from pathlib import Path
from typing import List, Dict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from deepresearch.utilities.logs import get_logger
from deepresearch.utilities.llm import count_tokens
from deepresearch.utilities.reader import read_docx, read_pdf, read_text

logger = get_logger(__file__)


# ============================================================================
# Document Loader
# ============================================================================

class DocumentLoader:
    """Load documents from various file formats"""

    def __init__(self):
        self.loaders = {
            '.txt': read_text,
            '.md': read_text,
            '.pdf': read_pdf,
            '.docx': read_docx,
        }

    def load_document(self, file_path: str) -> Dict:
        """Load document based on file extension"""
        file_path = Path(file_path)
        extension = file_path.suffix.lower()

        if extension not in self.loaders:
            raise ValueError(f"Unsupported file format: {extension}")

        logger.debug(f"Loading document: {file_path.name}")
        content = self.loaders[extension](str(file_path))

        return {
            'content': content,
            'metadata': {
                'source': str(file_path),
                'filename': file_path.name,
                'extension': extension
            }
        }

    def load_from_folder(self, folder_path: str) -> List[Dict]:
        """Load all supported documents from a folder"""
        logger.info(f"Loading documents from folder: {folder_path}")
        documents = []
        folder = Path(folder_path)

        for ext in self.loaders:
            for file_path in folder.rglob(f"*{ext}"):
                try:
                    doc = self.load_document(file_path)
                    documents.append(doc)
                    logger.info(f"Successfully loaded: {file_path.name}")
                except Exception as e:
                    logger.error(f"Error loading {file_path.name}: {str(e)}", exc_info=True)

        logger.info(f"Total documents loaded: {len(documents)}")
        return documents

# ============================================================================
# Text Chunker
# ============================================================================

class TextChunker:
    """Split text into chunks with overlap"""

    def __init__(
        self,
        documents_folder: Path,
        chunk_size: int = 4000,
        chunk_overlap: int = 10,
    ):
        self.document_loader = DocumentLoader()
        self.documents_folder = documents_folder
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        logger.debug(f"TextChunker initialized with chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")

    def _split_into_sentences(self, text: str) -> List[str]:
        """Enhanced sentence splitting for technical documents"""
        # Handle common technical abbreviations
        text = re.sub(r'\b(Dr|Mr|Mrs|Ms|Prof|Sr|Jr|etc|vs|Fig|eq|Eq)\.\s', r'\1<PERIOD> ', text)

        # Split on sentence boundaries
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)

        # Restore abbreviations
        sentences = [s.replace('<PERIOD>', '.').strip() for s in sentences if s.strip()]

        return sentences

    def _chunk_document_with_overlap(self, document: str, metadata: Dict=None) -> List[Dict]:
        """
        Split document into overlapping chunks with enhanced metadata.
        Uses semantic boundaries when possible (paragraphs, sections).
        """
        sentences = self._split_into_sentences(document)
        chunks = []
        i = 0
        sentence_position = 0

        while i < len(sentences):
            current_chunk = []
            current_size = 0
            start_sentence = i
            char_start = sentence_position

            # Build chunk up to size limit
            while i < len(sentences) and current_size < self.chunk_size:
                sentence = sentences[i]
                sentence_size = count_tokens(sentence)

                if current_size + sentence_size > self.chunk_size and current_chunk:
                    break

                current_chunk.append(sentence)
                current_size += sentence_size
                sentence_position += len(sentence) + 1
                i += 1

            if current_chunk:
                chunk_text = ' '.join(current_chunk)
                chunk_metadata = deepcopy(metadata) if metadata else {}
                chunk_metadata.update({
                        'chunk_index': len(chunks),
                        'start_sentence': start_sentence,
                        'end_sentence': i - 1,
                        'char_start': char_start,
                        'char_end': sentence_position,
                        'token_count': current_size
                    })
                chunks.append({
                    'content': chunk_text,
                    'metadata': chunk_metadata,
                })

            # Move back for overlap
            if i < len(sentences):
                i = max(start_sentence + 1, i - self.chunk_overlap)
                sentence_position = sum(len(s) + 1 for s in sentences[:i])

        return chunks

    def _identify_sections(self, document: str) -> List[Tuple[str, int]]:
        """Identify section headers in technical documents"""
        section_patterns = [
            r'^#+\s+(.+)$',  # Markdown headers
            r'^([A-Z][A-Z\s]+)$',  # ALL CAPS headers
            r'^(\d+\.?\s+[A-Z].+)$',  # Numbered sections
            r'^(Abstract|Introduction|Methods|Results|Discussion|Conclusion|References)[\s:]',
        ]

        sections = []
        lines = document.split('\n')

        for i, line in enumerate(lines):
            line = line.strip()
            for pattern in section_patterns:
                match = re.match(pattern, line, re.MULTILINE)
                if match:
                    sections.append((match.group(1), i))
                    break

        return sections

    def chunk_documents(self, max_workers: int = None) -> List[Dict]:
        """Chunk multiple documents in parallel with progress tracking"""
        # Load documents
        documents = self.document_loader.load_from_folder(self.documents_folder)

        if not documents:
            logger.error(f"No documents found in {self.documents_folder}")
            raise ValueError(f"No documents found in {self.documents_folder}")

        logger.info(f"Chunking {len(documents)} documents")

        if not documents:
            return []

        # Determine optimal number of workers
        if max_workers is None:
            max_workers = min(10, len(documents))

        def chunk_single_document(doc_tuple) -> tuple:
            """Chunk a single document and return results with metadata"""
            i, doc = doc_tuple
            doc_name = doc['metadata'].get('filename', 'unknown')

            try:
                chunks = self._chunk_document_with_overlap(doc['content'], doc['metadata'])
                doc_tokens = sum(c['metadata']['token_count'] for c in chunks)

                return {
                    'success': True,
                    'index': i,
                    'doc_name': doc_name,
                    'chunks': chunks,
                    'token_count': doc_tokens,
                    'chunk_count': len(chunks)
                }
            except Exception as e:
                logger.error(f"Error chunking document {doc_name}: {str(e)}")
                return {
                    'success': False,
                    'index': i,
                    'doc_name': doc_name,
                    'error': str(e)
                }

        # Parallel processing with progress bar
        all_chunks = []
        total_tokens = 0
        failed_docs = []

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks with enumeration
            futures = {
                executor.submit(chunk_single_document, (i, doc)): i
                for i, doc in enumerate(documents)
            }

            # Process completed tasks with progress bar
            with tqdm(total=len(documents), desc="Chunking documents", unit="doc") as pbar:
                for future in as_completed(futures):
                    result = future.result()

                    if result['success']:
                        all_chunks.extend(result['chunks'])
                        total_tokens += result['token_count']

                        logger.debug(
                            f"Document {result['index']+1}/{len(documents)}: {result['doc_name']} - "
                            f"{result['chunk_count']} chunks ({result['token_count']} tokens)"
                        )
                    else:
                        failed_docs.append(result['doc_name'])
                        logger.warning(
                            f"Failed to chunk document {result['index']+1}/{len(documents)}: "
                            f"{result['doc_name']}"
                        )

                    pbar.update(1)

        # Log summary
        successful_docs = len(documents) - len(failed_docs)
        avg_tokens = total_tokens / len(all_chunks) if all_chunks else 0

        logger.info(
            f"Chunking complete: {len(all_chunks)} total chunks from {successful_docs}/{len(documents)} documents "
            f"({total_tokens} total tokens, avg {avg_tokens:.1f} tokens/chunk)"
        )

        if failed_docs:
            logger.warning(f"Failed to chunk {len(failed_docs)} documents: {', '.join(failed_docs)}")

        return all_chunks


class SegmentedTextChunker:
    """Load pre-segmented text from JSON files and convert segments to chunks"""
    
    def __init__(self, chunk_documents_folder):
        """Initialize the segmented text chunker."""
        logger.debug("SegmentedTextChunker initialized")
        self.chunk_documents_folder = chunk_documents_folder
        self.pattern = "*.json"
    
    def _count_tokens(self, text: str) -> int:
        """
        Estimate token count for text.
        Simple approximation: ~4 characters per token.
        Override this method to use actual tokenizer.
        """
        return len(text) // 4
    
    def load_segmented_file(self, file_path: str) -> Dict:
        """
        Load a segmented JSON file.
        
        Args:
            file_path: Path to the JSON file containing segments
            
        Returns:
            Dictionary containing the parsed JSON data
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            logger.info(
                f"Loaded segmented file: {file_path} with "
                f"{data.get('total_segments', 0)} segments"
            )
            
            # Validate the structure
            if 'segments' not in data:
                raise ValueError("JSON file missing 'segments' field")
            
            return data
        
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in file {file_path}: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"Error loading file {file_path}: {str(e)}")
            raise
    
    def _segment_to_chunk(
        self,
        segment: Dict,
        base_metadata: Dict,
        chunk_index: int
    ) -> Dict:
        """
        Convert a segment to a chunk with metadata.
        
        Args:
            segment: Segment dictionary with 'id', 'content', 'reason'
            base_metadata: Base metadata to include
            chunk_index: Global chunk index
            
        Returns:
            Chunk dictionary with content and metadata
        """
        content = segment.get('content', '')
        token_count = self._count_tokens(content)
        
        # Build chunk metadata
        chunk_metadata = deepcopy(base_metadata)
        chunk_metadata.update({
            'chunk_index': chunk_index,
            'segment_id': segment.get('id'),
            'segment_reason': segment.get('reason'),
            'token_count': token_count,
            'char_count': len(content)
        })
        
        return {
            'content': content,
            'metadata': chunk_metadata
        }
    
    def chunk_segmented_file(
        self, 
        file_path: str,
    ) -> List[Dict]:
        """
        Load a segmented JSON file and convert each segment to a chunk.
        
        Args:
            file_path: Path to the segmented JSON file
            additional_metadata: Optional additional metadata to include
            
        Returns:
            List of chunk dictionaries (one per segment)
        """
        # Load the segmented file
        data = self.load_segmented_file(file_path)
        
        # Extract base metadata
        base_metadata = {
            'original_file': data.get('original_file'),
            'total_segments': data.get('total_segments'),
            'file_path': str(file_path),
        }

        # Convert each segment to a chunk
        segments = data.get('segments', [])
        chunks = []
        
        for i, segment in enumerate(segments):
            chunk = self._segment_to_chunk(segment, base_metadata, i)
            chunks.append(chunk)
        
        # Log summary
        total_tokens = sum(c['metadata']['token_count'] for c in chunks)
        avg_tokens = total_tokens / len(chunks) if chunks else 0
        
        logger.info(
            f"Converted {file_path}: {len(chunks)} chunks from {len(segments)} segments "
            f"({total_tokens} total tokens, avg {avg_tokens:.1f} tokens/chunk)"
        )
        
        return chunks
    
    def chunk_multiple_files(
        self,
        file_paths: List[str]
    ) -> List[Dict]:
        """
        Convert segments from multiple JSON files to chunks.
        
        Args:
            file_paths: List of paths to segmented JSON files
            additional_metadata: Optional metadata to include in all chunks
            
        Returns:
            List of all chunks from all files
        """
        all_chunks = []
        failed_files = []
        
        logger.info(f"Processing {len(file_paths)} segmented files")
        
        for i, file_path in enumerate(file_paths, 1):
            try:
                chunks = self.chunk_segmented_file(file_path)
                all_chunks.extend(chunks)
                
                logger.debug(
                    f"File {i}/{len(file_paths)}: {Path(file_path).name} - "
                    f"{len(chunks)} chunks"
                )
            except Exception as e:
                failed_files.append(Path(file_path).name)
                logger.error(f"Failed to process file {file_path}: {str(e)}")
                continue
        
        # Log summary
        total_tokens = sum(c['metadata']['token_count'] for c in all_chunks)
        avg_tokens = total_tokens / len(all_chunks) if all_chunks else 0
        successful_files = len(file_paths) - len(failed_files)
        
        logger.info(
            f"Processing complete: {len(all_chunks)} total chunks from "
            f"{successful_files}/{len(file_paths)} files "
            f"({total_tokens} total tokens, avg {avg_tokens:.1f} tokens/chunk)"
        )
        
        if failed_files:
            logger.warning(f"Failed to process {len(failed_files)} files: {', '.join(failed_files)}")
        
        return all_chunks
    
    def chunk_documents(self) -> List[Dict]:
        """
        Load all segmented JSON files from a directory and convert to chunks.
        
        Args:
            directory_path: Path to directory containing segmented JSON files
            pattern: Glob pattern for file matching (default: "*.json")
            
        Returns:
            List of all chunks from all files in directory
        """
        directory = Path(self.chunk_documents_folder)
        
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        
        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory}")
        
        # Find all matching files
        file_paths = [str(p) for p in directory.rglob(self.pattern)]
        
        if not file_paths:
            logger.warning(f"No files matching '{self.pattern}' found in {directory}")
            return []
        
        logger.info(f"Found {len(file_paths)} files in {directory}")
        
        return self.chunk_multiple_files(file_paths)
    
    def get_chunk_statistics(self, chunks: List[Dict]) -> Dict:
        """
        Calculate statistics for a list of chunks.
        
        Args:
            chunks: List of chunk dictionaries
            
        Returns:
            Dictionary with statistics
        """
        if not chunks:
            return {
                'total_chunks': 0,
                'total_tokens': 0,
                'total_chars': 0,
                'avg_tokens': 0,
                'avg_chars': 0,
                'min_tokens': 0,
                'max_tokens': 0,
                'unique_files': 0
            }
        
        total_tokens = sum(c['metadata']['token_count'] for c in chunks)
        total_chars = sum(c['metadata']['char_count'] for c in chunks)
        token_counts = [c['metadata']['token_count'] for c in chunks]
        unique_files = len(set(c['metadata'].get('original_file', '') for c in chunks))
        
        stats = {
            'total_chunks': len(chunks),
            'total_tokens': total_tokens,
            'total_chars': total_chars,
            'avg_tokens': total_tokens / len(chunks),
            'avg_chars': total_chars / len(chunks),
            'min_tokens': min(token_counts),
            'max_tokens': max(token_counts),
            'unique_files': unique_files
        }
        
        return stats