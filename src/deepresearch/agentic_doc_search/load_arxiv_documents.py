import arxiv
from typing import List, Dict
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import time
import requests
from urllib.parse import urlparse

from utilities.utils import ASSETS_PATH
from utilities.logs import get_logger

logger = get_logger(__file__)

class ArxivLLMFetcher:
    def __init__(self, download_dir: str = "papers"):
        self.llm_keywords = [
            "large language model",
            "LLM",
            "GPT",
            "BERT",
            "transformer",
            "foundation model",
            "pretrained language model"
        ]
        self.client = arxiv.Client()

        # Setup download directory
        self.download_dir = Path(ASSETS_PATH / download_dir)
        self.download_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"ArxivLLMFetcher initialized with {len(self.llm_keywords)} keywords")
        logger.info(f"Download directory: {self.download_dir.absolute()}")

    def build_query(self, keywords: List[str] = None, categories: List[str] = None):
        """Build advanced search query"""
        if keywords is None:
            keywords = self.llm_keywords

        if categories is None:
            categories = ["cs.CL", "cs.LG", "cs.AI"]

        # Build keyword query
        keyword_query = " OR ".join([f'all:"{kw}"' for kw in keywords])

        # Build category query
        category_query = " OR ".join([f'cat:{cat}' for cat in categories])

        query = f'({category_query}) AND ({keyword_query})'
        logger.debug(f"Built query: {query}")
        return query

    def download_pdf(self, paper: Dict, retry_count: int = 3) -> bool:
        """
        Download a single paper PDF

        Args:
            paper: Paper dictionary containing pdf_url and arxiv_id
            retry_count: Number of retry attempts

        Returns:
            bool: True if download successful, False otherwise
        """
        arxiv_id = paper['arxiv_id']
        pdf_url = paper['pdf_url']

        # Create safe filename
        safe_title = "".join(c for c in paper['title'] if c.isalnum() or c in (' ', '-', '_')).strip()
        safe_title = safe_title[:100]  # Limit filename length
        filename = f"{arxiv_id.replace('/', '_')}_{safe_title}.pdf"
        filepath = self.download_dir / filename

        # Skip if already downloaded
        if filepath.exists():
            logger.info(f"PDF already exists: {filename}")
            paper['pdf_path'] = str(filepath)
            paper['downloaded'] = True
            return True

        # Attempt download with retries
        for attempt in range(retry_count):
            try:
                logger.info(f"Downloading [{attempt + 1}/{retry_count}]: {filename}")

                # Download with timeout
                response = requests.get(pdf_url, timeout=30, stream=True)
                response.raise_for_status()

                # Write to file
                with open(filepath, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)

                # Verify file size
                file_size = filepath.stat().st_size
                if file_size < 1024:  # Less than 1KB, probably an error
                    logger.warning(f"Downloaded file too small ({file_size} bytes): {filename}")
                    filepath.unlink()
                    continue

                logger.info(f"Successfully downloaded: {filename} ({file_size / 1024:.1f} KB)")
                paper['pdf_path'] = str(filepath)
                paper['downloaded'] = True
                paper['file_size_kb'] = file_size / 1024
                return True

            except requests.exceptions.RequestException as e:
                logger.warning(f"Download attempt {attempt + 1} failed for {filename}: {str(e)}")
                if filepath.exists():
                    filepath.unlink()

                if attempt < retry_count - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff

            except Exception as e:
                logger.error(f"Unexpected error downloading {filename}: {str(e)}", exc_info=True)
                if filepath.exists():
                    filepath.unlink()
                break

        logger.error(f"Failed to download after {retry_count} attempts: {filename}")
        paper['downloaded'] = False
        return False

    def download_papers(self, papers: List[Dict], delay: float = 1.0) -> Dict[str, int]:
        """
        Download PDFs for multiple papers

        Args:
            papers: List of paper dictionaries
            delay: Delay between downloads in seconds

        Returns:
            Dictionary with download statistics
        """
        logger.info(f"Starting download of {len(papers)} papers")

        stats = {
            'total': len(papers),
            'successful': 0,
            'failed': 0,
            'skipped': 0
        }

        for i, paper in enumerate(papers, 1):
            logger.info(f"Processing paper {i}/{len(papers)}: {paper['title'][:60]}")

            # Check if already downloaded
            if paper.get('downloaded'):
                stats['skipped'] += 1
                continue

            # Download
            success = self.download_pdf(paper)

            if success:
                stats['successful'] += 1
            else:
                stats['failed'] += 1

            # Delay between downloads to be respectful
            if i < len(papers):
                time.sleep(delay)

        logger.info(f"Download complete: {stats['successful']} successful, "
                   f"{stats['failed']} failed, {stats['skipped']} skipped")

        return stats

    def fetch_papers(self, max_results: int = 50, days_back: int = 7) -> List[Dict]:
        """Fetch papers with advanced filtering"""
        logger.info(f"Fetching papers with max_results={max_results}, days_back={days_back}")

        query = self.build_query()

        # Calculate cutoff date - use timezone-aware datetime
        cutoff_date = datetime.now(timezone.utc) - timedelta(days=days_back)
        logger.info(f"Filtering papers published after {cutoff_date.strftime('%Y-%m-%d')}")

        search = arxiv.Search(
            query=query,
            max_results=max_results * 2,  # Fetch more to account for date filtering
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending
        )

        papers = []
        try:
            # Use client.results() instead of search.results()
            for result in self.client.results(search):
                # Apply date filter
                if result.published < cutoff_date:
                    logger.debug(f"Skipping paper '{result.title[:50]}' "
                               f"(published {result.published.strftime('%Y-%m-%d')}, before cutoff)")
                    continue

                paper = {
                    'title': result.title,
                    'authors': [author.name for author in result.authors],
                    'abstract': result.summary,
                    'summary': result.summary[:500] + "..." if len(result.summary) > 500 else result.summary,
                    'published': result.published,
                    'pdf_url': result.pdf_url,
                    'arxiv_id': result.entry_id.split('/')[-1],
                    'categories': result.categories,
                    'downloaded': False,
                    'pdf_path': None
                }
                papers.append(paper)
                logger.debug(f"Added paper: {paper['title'][:50]} (ID: {paper['arxiv_id']})")

                # Stop if we have enough papers
                if len(papers) >= max_results:
                    break

            logger.info(f"Successfully fetched {len(papers)} papers")
        except Exception as e:
            logger.error(f"Error fetching papers: {str(e)}", exc_info=True)
            raise

        return papers

    def save_to_json(self, papers: List[Dict], filename: str = "llm_papers.json"):
        """Save papers to JSON file"""
        logger.info(f"Saving {len(papers)} papers to {filename}")

        try:
            # Convert datetime objects to strings
            papers_serializable = []
            for paper in papers:
                paper_copy = paper.copy()
                paper_copy['published'] = paper['published'].isoformat()
                papers_serializable.append(paper_copy)

            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(papers_serializable, f, indent=2, ensure_ascii=False)

            logger.info(f"Successfully saved {len(papers)} papers to {filename}")
        except Exception as e:
            logger.error(f"Error saving papers to {filename}: {str(e)}", exc_info=True)
            raise

    def load_from_json(self, filename: str = "llm_papers.json") -> List[Dict]:
        """Load papers from JSON file"""
        logger.info(f"Loading papers from {filename}")

        try:
            with open(filename, 'r', encoding='utf-8') as f:
                papers_data = json.load(f)

            # Convert ISO format strings back to datetime
            for paper in papers_data:
                paper['published'] = datetime.fromisoformat(paper['published'])

            logger.info(f"Successfully loaded {len(papers_data)} papers from {filename}")
            return papers_data

        except FileNotFoundError:
            logger.warning(f"File not found: {filename}")
            return []
        except Exception as e:
            logger.error(f"Error loading papers from {filename}: {str(e)}", exc_info=True)
            raise

def main():
    """Main execution function"""
    logger.info("Starting ArXiv LLM paper fetcher with download")

    try:
        # Initialize fetcher
        fetcher = ArxivLLMFetcher(download_dir="papers")

        # Fetch papers
        papers = fetcher.fetch_papers(max_results=10, days_back=7)

        # Display sample results
        logger.info("=" * 80)
        logger.info("Top 5 Papers:")
        logger.info("=" * 80)

        for i, paper in enumerate(papers[:5], 1):
            logger.info("")
            logger.info(f"{i}. Title: {paper['title']}")
            logger.info(f"   Authors: {', '.join(paper['authors'][:2])}")
            logger.info(f"   Published: {paper['published'].strftime('%Y-%m-%d')}")
            logger.info(f"   ArXiv ID: {paper['arxiv_id']}")
            logger.info(f"   URL: {paper['pdf_url']}")
            logger.info(f"   Abstract length: {len(paper['abstract'])} characters")

        logger.info("")
        logger.info("=" * 80)

        # Save to file
        fetcher.save_to_json(papers)

        # Download PDFs
        logger.info("")
        logger.info("=" * 80)
        logger.info("Starting PDF downloads...")
        logger.info("=" * 80)

        download_stats = fetcher.download_papers(papers, delay=2.0)

        logger.info("")
        logger.info("=" * 80)
        logger.info("Download Statistics:")
        logger.info(f"  Total papers: {download_stats['total']}")
        logger.info(f"  Successfully downloaded: {download_stats['successful']}")
        logger.info(f"  Failed: {download_stats['failed']}")
        logger.info(f"  Skipped (already exist): {download_stats['skipped']}")
        logger.info("=" * 80)

        # Save updated metadata with download info
        fetcher.save_to_json(papers, filename="llm_papers_with_downloads.json")

        logger.info("ArXiv paper fetching and downloading completed successfully")

    except Exception as e:
        logger.error(f"Fatal error in main execution: {str(e)}", exc_info=True)
        raise

# Usage
if __name__ == "__main__":
    main()
