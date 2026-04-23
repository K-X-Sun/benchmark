import json
import re
from typing import Union, Optional, List, Dict, Tuple
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from deepresearch import ASSETS_PATH
from deepresearch.utilities.logs import get_logger
from deepresearch.utilities.llm import count_tokens, get_default_llm_client, remove_think_tag
from deepresearch.utilities.reader import read_text, read_pdf
from deepresearch.agentic_doc_search.load_datasets_qasper import load_datasets_qasper

from qwen_agent.tools.base import BaseTool, register_tool


logger = get_logger(__file__)

def generate_output_filename(title, prefix: str = "summary", extension: str = "json") -> str:
    """Generate a sanitized output filename from document metadata."""
    # Sanitize: keep only alphanumeric, spaces, hyphens, underscores
    safe_title = re.sub(r'[^\w\s\-]', '_', title)
    safe_title = re.sub(r'[\s_]+', '_', safe_title).strip('_')[:200] or 'document'

    return f"{prefix}_{safe_title}.{extension}"

class SummarizeDocument(BaseTool):
    name = "summarize_document"
    description = (
        "Creates semantically-rich indexed summaries of technical documents for efficient retrieval. "
        "Optimized for RAG systems: generates hierarchical summaries with question-answering focus, "
        "key terminology extraction, and precise content locators for multi-document knowledge bases."
    )

    def __init__(self, cfg: Optional[dict] = None):
        super().__init__(cfg)
        self.chunk_size = cfg.get("chunk_size", 4000) if cfg else 4000
        self.llm = get_default_llm_client()
        self.max_context_tokens = self.llm.config.max_prompt_tokens

        self.cache = {}  # Simple cache for repeated calls

    def _split_into_sentences(self, text: str) -> List[str]:
        """Enhanced sentence splitting for technical documents"""
        # Handle common technical abbreviations
        text = re.sub(r'\b(Dr|Mr|Mrs|Ms|Prof|Sr|Jr|etc|vs|Fig|eq|Eq)\.\s', r'\1<PERIOD> ', text)

        # Split on sentence boundaries
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)

        # Restore abbreviations
        sentences = [s.replace('<PERIOD>', '.').strip() for s in sentences if s.strip()]

        return sentences

    def _chunk_document_with_overlap(self, document: str, chunk_size: int,
                                     overlap: int) -> List[Dict]:
        """
        Split document into overlapping chunks with enhanced metadata.
        Uses semantic boundaries when possible (paragraphs, sections).
        """
        # Try to identify section headers for better chunking
        sections = self._identify_sections(document)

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
            while i < len(sentences) and current_size < chunk_size:
                sentence = sentences[i]
                sentence_size = count_tokens(sentence)

                if current_size + sentence_size > chunk_size and current_chunk:
                    break

                current_chunk.append(sentence)
                current_size += sentence_size
                sentence_position += len(sentence) + 1
                i += 1

            if current_chunk:
                chunk_text = ' '.join(current_chunk)
                chunks.append({
                    'text': chunk_text,
                    'chunk_id': len(chunks),
                    'start_sentence': start_sentence,
                    'end_sentence': i - 1,
                    'char_start': char_start,
                    'char_end': sentence_position,
                    'token_count': current_size
                })

            # Move back for overlap
            if i < len(sentences):
                i = max(start_sentence + 1, i - overlap)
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

    def _extract_metadata(self, chunk_text: str, chunk_id: int, max_retries: int = 3) -> Dict:
        """Extract comprehensive metadata optimized for technical documents"""

        for attempt in range(max_retries):
            prompt = self._build_metadata_prompt(chunk_text, chunk_id, attempt)

            msgs = [{"role": "user", "content": prompt}]
            result = self.llm.call(msgs)
            result = remove_think_tag(result)

            # Try to parse as JSON
            metadata = self._parse_json_metadata(result, chunk_id)

            if metadata is not None:
                return metadata

            logger.info(f"Attempt {attempt + 1}/{max_retries} failed to produce valid JSON for chunk {chunk_id}")

        # If all retries failed, return empty structure
        logger.warning(f"All {max_retries} attempts failed for chunk {chunk_id}. Returning empty metadata.")
        return self._get_empty_metadata()

    def _build_metadata_prompt(self, chunk_text: str, chunk_id: int, attempt: int) -> str:
        """Build metadata extraction prompt with increasing strictness on retries"""

        base_prompt = f"""Analyze this technical document chunk and extract structured metadata for indexing and retrieval.

Extract the following information:
1. **Main Topics** (3-5): Core concepts, methods, or subjects discussed
2. **Key Terminology**: Domain-specific terms with brief definitions
3. **Entities**: People, organizations, datasets, tools, models, algorithms
4. **Quantitative Data**: Important numbers, metrics, results, statistics
5. **Answerable Questions**: Specific questions this chunk can answer (3-5)
6. **Cross-references**: Figures, tables, equations, or citations mentioned

**Text Chunk {chunk_id + 1}:**
{chunk_text}"""

        if attempt == 0:
            # First attempt: standard instructions
            json_instructions = """

**CRITICAL: Respond with ONLY valid JSON. No explanations, no markdown, no additional text.**

Required format:
{
  "topics": ["topic1", "topic2", "topic3"],
  "terminology": {
    "term1": "definition1",
    "term2": "definition2"
  },
  "entities": ["entity1", "entity2"],
  "quantitative": ["metric1", "metric2"],
  "questions": ["question1?", "question2?"],
  "references": ["reference1", "reference2"]
}

All fields must be present. Use empty arrays [] or empty objects {} if no data found."""

        elif attempt == 1:
            # Second attempt: emphasize JSON-only output
            json_instructions = """

**THIS IS A RETRY - PREVIOUS OUTPUT WAS NOT VALID JSON**

Requirements:
- Output MUST be parseable by json.loads() in Python
- NO markdown code blocks (no ```json or ```)
- NO explanatory text before or after the JSON
- Start with { and end with }
- Use double quotes for strings, not single quotes
- Ensure all brackets and braces are properly closed

Format:
{
  "topics": ["topic1", "topic2"],
  "terminology": {"term1": "definition1"},
  "entities": ["entity1"],
  "quantitative": ["metric1"],
  "questions": ["question1?"],
  "references": ["ref1"]
}"""

        else:
            # Third attempt: minimal example with strong emphasis
            json_instructions = f"""

**FINAL RETRY - RESPOND WITH ONLY THE JSON OBJECT BELOW (with your extracted data):**

{{
  "topics": [],
  "terminology": {{}},
  "entities": [],
  "quantitative": [],
  "questions": [],
  "references": []
}}

Replace empty arrays/objects with your extracted data. Output NOTHING else - just the JSON."""

        return base_prompt + json_instructions

    def _parse_json_metadata(self, response: str, chunk_id: int) -> Dict | None:
        """Parse metadata response as JSON, return None if invalid"""
        required_keys = {'topics', 'terminology', 'entities', 'quantitative', 'questions', 'references'}

        try:
            # Clean up response
            response = response.strip()

            # Remove markdown code blocks if present
            response = re.sub(r'^```(?:json)?\s*\n', '', response)
            response = re.sub(r'\n```\s*$', '', response)
            response = response.strip()

            # Try to extract JSON object if there's extra text
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                json_str = json_match.group(0)
            else:
                json_str = response

            # Parse JSON
            metadata = json.loads(json_str)

            # Validate structure
            if not isinstance(metadata, dict):
                logger.warning(f"Chunk {chunk_id}: Response is not a JSON object")
                return None

            # Check all required keys exist
            missing_keys = required_keys - set(metadata.keys())
            if missing_keys:
                logger.warning(f"Chunk {chunk_id}: Missing required keys: {missing_keys}")
                return None

            # Validate data types
            list_keys = {'topics', 'entities', 'quantitative', 'questions', 'references'}
            for key in list_keys:
                if not isinstance(metadata[key], list):
                    logger.warning(f"Chunk {chunk_id}: '{key}' must be a list, got {type(metadata[key])}")
                    return None

            if not isinstance(metadata['terminology'], dict):
                logger.warning(f"Chunk {chunk_id}: 'terminology' must be a dict, got {type(metadata['terminology'])}")
                return None

            # Success!
            return metadata

        except json.JSONDecodeError as e:
            logger.error(f"Chunk {chunk_id}: JSON decode error: {e}")
            return None
        except Exception as e:
            logger.error(f"Chunk {chunk_id}: Unexpected error parsing JSON: {e}")
            return None

    def _get_empty_metadata(self) -> Dict:
        """Return empty metadata structure"""
        return {
            'topics': [],
            'terminology': {},
            'entities': [],
            'quantitative': [],
            'questions': [],
            'references': []
        }

    def _summarize_chunk_for_index(self, chunk_data: Dict, include_metadata: bool,
                                   doc_context: str = "") -> Dict:
        """Create retrieval-optimized summary of a chunk"""
        chunk_text = chunk_data['text']
        chunk_id = chunk_data['chunk_id']

        prompt = f"""Create a retrieval-optimized summary for this technical document section.

**Context:** {doc_context}

**Optimization Goals:**
1. Enable precise question-answering: What information does this section contain?
2. Highlight unique contributions: What makes this section distinct?
3. Identify key claims: What are the main assertions or findings?
4. Note methodological details: What techniques or approaches are used?
5. Capture relationships: How does this connect to other concepts?

**Document Section (Chunk {chunk_id + 1}):**
{chunk_text}

**Summary Requirements:**
- Be specific and concrete (avoid generic statements)
- Include technical terminology as-is
- Mention specific findings, methods, or results
- Note what questions this section can definitively answer
- Keep it concise but information-dense (150-250 words)

**Format:**
[Clear, structured summary optimized for semantic search and retrieval]"""

        msgs = [{"role": "user", "content": prompt}]
        summary = self.llm.call(msgs)
        summary = remove_think_tag(summary)

        result = {
            'chunk_id': chunk_id,
            'summary': summary.strip(),
            'start_sentence': chunk_data['start_sentence'],
            'end_sentence': chunk_data['end_sentence'],
            'char_start': chunk_data['char_start'],
            'char_end': chunk_data['char_end'],
            'token_count': chunk_data['token_count']
        }

        if include_metadata:
            logger.info(f"Extracting metadata for chunk {chunk_id + 1}...")
            metadata = self._extract_metadata(chunk_text, chunk_id)
            result['metadata'] = metadata

        return result

    def _create_document_overview(self, chunk_summaries: List[Dict],
                                  doc_metadata: Optional[Dict] = None) -> str:
        """Create executive summary optimized for document selection in RAG"""
        combined = "\n\n".join([
            f"Section {s['chunk_id'] + 1} (sentences {s['start_sentence']}-{s['end_sentence']}):\n{s['summary']}"
            for s in chunk_summaries
        ])

        metadata_context = ""
        if doc_metadata:
            metadata_context = f"""
**Document Metadata:**
- Title: {doc_metadata.get('title', 'Unknown')}
- Authors: {doc_metadata.get('authors', 'Unknown')}
- Date: {doc_metadata.get('publication_date', 'Unknown')}
- Type: {doc_metadata.get('document_type', 'Unknown')}
"""

        prompt = f"""Create an executive summary for this technical document optimized for retrieval system document selection.
{metadata_context}

**Purpose:** Help users quickly determine if this document contains relevant information for their query.

**Section Summaries:**
{combined}

**Required Content:**
1. **Core Contribution**: What is the main contribution or purpose of this document?
2. **Key Topics & Domains**: What fields, methods, or problems does it address?
3. **Unique Value**: What distinguishes this document from others in the domain?
4. **Question Coverage**: What types of questions can this document answer?
5. **Target Audience**: Who would find this document useful?
6. **Notable Findings/Claims**: Any significant results, metrics, or conclusions?

**Format:** Dense, information-rich overview (300-400 words) that enables accurate document relevance ranking."""

        msgs = [{"role": "user", "content": prompt}]
        result = self.llm.call(msgs)
        result = remove_think_tag(result)

        return result.strip()

    def _format_output(self, overview: str, chunk_summaries: List[Dict],
                      summary_type: str, doc_metadata: Optional[Dict] = None) -> Dict:
        """Format output as structured JSON for efficient storage and retrieval"""
        output = {
            "document_metadata": doc_metadata or {},
            "overview": overview,
            "summary_type": summary_type,
            "total_chunks": len(chunk_summaries),
            "chunks": []
        }

        # Aggregate all terminology and questions for document-level index
        all_terminology = {}
        all_questions = []

        for chunk_sum in chunk_summaries:
            chunk_entry = {
                "chunk_id": chunk_sum['chunk_id'],
                "location": {
                    "start_sentence": chunk_sum['start_sentence'],
                    "end_sentence": chunk_sum['end_sentence'],
                    "char_start": chunk_sum['char_start'],
                    "char_end": chunk_sum['char_end'],
                    "token_count": chunk_sum.get('token_count', 0)
                },
                "summary": chunk_sum['summary']
            }

            if 'metadata' in chunk_sum:
                chunk_entry['metadata'] = chunk_sum['metadata']

                # Aggregate terminology
                if 'terminology' in chunk_sum['metadata']:
                    all_terminology.update(chunk_sum['metadata']['terminology'])

                # Aggregate questions
                if 'questions' in chunk_sum['metadata']:
                    all_questions.extend(chunk_sum['metadata']['questions'])

            output['chunks'].append(chunk_entry)

        # Add document-level aggregations
        output['document_terminology'] = all_terminology
        output['document_questions'] = list(set(all_questions))  # Remove duplicates

        return output

    def get_chunks(self):
        return []

    def save_chunks(self, chunks):
        self.vector_store.add_chunks(chunks)

    def call(self, params: Union[str, dict], **kwargs) -> Union[str, Dict]:
        """
        Execute document indexing and summarization optimized for RAG systems.

        Args:
            params: Dictionary containing document and optional parameters

        Returns:
            Structured dictionary with indexed summaries and metadata
        """
        try:
            # Parse parameters
            if isinstance(params, str):
                params = {"document": params}

            document = params.get("document", "")
            if not document:
                return {"error": "No document provided for summarization."}

            doc_metadata = params.get("document_metadata", {})
            summary_type = params.get("summary_type", "qa_focused")
            include_metadata = params.get("include_metadata", True)
            chunk_overlap = params.get("chunk_overlap", 2)
            output_dir = params.get("output_dir", "document_indexing")

            # Create output directory
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

            logger.info(f"\n{'='*60}")
            logger.info(f"Starting document indexing for: {doc_metadata.get('title', 'Untitled Document')}")
            logger.info(f"Output directory: {output_dir}")
            logger.info(f"{'='*60}\n")

            # Chunk document with overlap
            logger.info("Chunking document with semantic boundaries...")
            chunks = self._chunk_document_with_overlap(
                document, self.chunk_size, chunk_overlap
            )

            logger.info(f"✓ Document split into {len(chunks)} chunks")
            total_tokens = sum(c['token_count'] for c in chunks)
            logger.info(f"✓ Total tokens: {total_tokens:,}\n")

            # Create document context for better summaries
            doc_context = f"Document: {doc_metadata.get('title', 'Technical Document')}"
            if doc_metadata.get('authors'):
                doc_context += f" by {doc_metadata['authors']}"

            # Summarize each chunk for indexing
            chunk_summaries = []
            for chunk_data in chunks:
                logger.info(f"Processing chunk {chunk_data['chunk_id'] + 1}/{len(chunks)}...")
                chunk_summary = self._summarize_chunk_for_index(
                    chunk_data, include_metadata, doc_context
                )
                chunk_summaries.append(chunk_summary)

            # Create document overview if needed
            overview = ""
            if summary_type in ["hierarchical", "qa_focused"]:
                logger.info("\nCreating document overview...")
                overview = self._create_document_overview(chunk_summaries, doc_metadata)

            # Format output
            result = self._format_output(overview, chunk_summaries, summary_type, doc_metadata)

            # Save to file
            output_filename = generate_output_filename(doc_metadata.get("title", "document"))
            output_file_path = output_path / output_filename
            with open(output_file_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)

            logger.info(f"\n{'='*60}")
            logger.info(f"✓ Document indexing complete!")
            logger.info(f"✓ Output saved to: {output_file_path}")
            logger.info(f"{'='*60}\n")

            return result

        except Exception as e:
            error_msg = f"Error during document indexing: {str(e)}"
            logger.error(f"\n❌ {error_msg}")
            return {"error": error_msg}

def get_pdfs_pathlib(folder_path):
    """Get all PDF files recursively using pathlib"""
    path = Path(folder_path)
    pdf_files = list(path.rglob("*.pdf"))
    return pdf_files

def summarize_local_pdfs(output_dir: str=""):
    """Summarize local PDF files"""
    cfg = {
        "chunk_size": 4000,
        "output_dir": output_dir
    }

    tool = SummarizeDocument(cfg=cfg)
    document_paths = get_pdfs_pathlib("Documents")

    for document_path in document_paths:
        # Read document
        output_filename = generate_output_filename(document_path.name)
        output_path = Path(output_dir) / output_filename
        if output_path.exists():
            logger.info(f"File {output_path} exists, skip it")
            continue

        document = read_pdf(document_path)
        document_metadata = {
            "title": document_path.name,
            "path": str(document_path.absolute())
        }

        # Create indexed summary with metadata
        result = tool.call({
            "document": document,
            "document_metadata": document_metadata,
            "summary_type": "hierarchical",
            "include_metadata": True,
            "chunk_overlap": 10,
            "output_dir": output_dir
        })

def process_single_paper(paper: Dict, cfg: Dict, output_dir: str) -> Dict:
    """Process a single paper (for parallel execution)"""
    try:
        tool = SummarizeDocument(cfg=cfg)

        # Read document
        file_path = Path(paper.get("file_path"))
        if not file_path:
            logger.error(f"file_path is empty for paper: {paper['title']}")
            return {
                "title": paper.get("title", "Unknown"),
                "status": "error",
                "error": "Empty file_path"
            }

        output_filename = generate_output_filename(file_path.name)
        output_path = Path(output_dir) / output_filename
        if output_path.exists():
            logger.info(f"File {output_path} exists, skip it")
            return {
                "title": paper["title"],
                "status": "skipped",
                "output_file": str(output_path)
            }

        document = read_text(file_path)
        document_metadata = {
            "title": paper["title"],
            "path": str(file_path.absolute())
        }

        # Create indexed summary with metadata
        result = tool.call({
            "document": document,
            "document_metadata": document_metadata,
            "summary_type": "hierarchical",
            "include_metadata": True,
            "chunk_overlap": 10,
            "output_dir": output_dir
        })

        if "error" in result:
            return {
                "title": paper["title"],
                "status": "error",
                "error": result["error"]
            }

        return {
            "title": paper["title"],
            "status": "success",
            "output_file": str(output_path)
        }

    except Exception as e:
        logger.error(f"Error processing paper {paper.get('title', 'Unknown')}: {str(e)}")
        return {
            "title": paper.get("title", "Unknown"),
            "status": "error",
            "error": str(e)
        }

def summarize_qasper_batch(
    papers: List[Dict],
    output_dir: str = "",
    batch_size: int = 10,
    max_workers: int = 10
) -> Dict:
    """
    Summarize Qasper papers in batches with parallel processing and progress tracking.
    """
    cfg = {"chunk_size": 4000, "output_dir": output_dir}

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    total_papers = len(papers)
    results = {
        "total": total_papers,
        "success": 0,
        "skipped": 0,
        "error": 0,
        "details": []
    }

    logger.info(f"\n{'='*80}")
    logger.info(f"Starting batch processing of {total_papers} papers")
    logger.info(f"Batch size: {batch_size}, Max workers: {max_workers}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"{'='*80}\n")

    # Main progress bar for all papers
    with tqdm(total=total_papers, desc="📄 Processing Papers",
              unit="paper", ncols=100, colour='green') as pbar:

        # Process papers in batches
        for batch_num, i in enumerate(range(0, total_papers, batch_size)):
            batch = papers[i:i + batch_size]

            # Process batch in parallel
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_paper = {
                    executor.submit(process_single_paper, paper, cfg, output_dir): paper
                    for paper in batch
                }

                # Process completed futures
                for future in as_completed(future_to_paper):
                    paper = future_to_paper[future]
                    try:
                        result = future.result()
                        results["details"].append(result)
                        results[result["status"]] += 1

                        # Update progress bar
                        status_emoji = {
                            "success": "✅",
                            "skipped": "⏭️",
                            "error": "❌"
                        }.get(result["status"], "❓")

                        pbar.set_postfix_str(
                            f"{status_emoji} {result['title'][:35]}..."
                        )

                    except Exception as e:
                        logger.error(f"Exception processing {paper.get('title', 'Unknown')}: {e}")
                        results["error"] += 1
                        results["details"].append({
                            "title": paper.get("title", "Unknown"),
                            "status": "error",
                            "error": str(e)
                        })

                    # Update main progress bar
                    pbar.update(1)
                    pbar.set_description(
                        f"📄 Papers [✅{results['success']} ⏭️{results['skipped']} ❌{results['error']}]"
                    )

    # Print final summary
    print(f"\n{'='*80}")
    print(f"🎉 BATCH PROCESSING COMPLETE")
    print(f"{'='*80}")
    print(f"📊 Total papers: {results['total']}")
    print(f"✅ Successfully processed: {results['success']}")
    print(f"⏭️  Skipped (already exist): {results['skipped']}")
    print(f"❌ Errors: {results['error']}")
    print(f"📁 Output directory: {output_dir}")
    print(f"{'='*80}\n")

    # Save processing report
    report_path = output_path / "processing_report.json"
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logger.info(f"📝 Processing report saved to: {report_path}\n")

    return results

if __name__ == "__main__":
    # Load datasets
    datasets = load_datasets_qasper(write_content_files=True, dataset_split="test")
    test_papers = datasets["test"]

    output_dir = ASSETS_PATH / "Documents_index_Qasper_test"
    # Option 1: Process papers in batch with parallel processing (recommended)
    results = summarize_qasper_batch(
        papers=test_papers,
        output_dir=output_dir,
        batch_size=10,  # Process 10 papers at a time
        max_workers=10  # Use 10 parallel workers
    )
