import re
import os
import json
import subprocess

from typing import List
from datetime import datetime, timedelta
from collections import Counter, defaultdict


from deepresearch import ROOT_PATH
from deepresearch.utilities.logs import get_logger
from deepresearch.utilities.llm import get_default_llm_client
from deepresearch.utilities.utils import remove_think_tag
from deepresearch.tools.prompts import GIT_SUMMARY_PROMPT

logger = get_logger(__file__)

class GitCommitAnalyzer:
    def __init__(self, repo_paths: List[str], author_email=None):
        """
        Initialize the Git Commit Analyzer

        Args:
            repo_paths: List of paths to git repositories
            author_email: Email of the commit author to filter
        """
        self.repo_paths = repo_paths if isinstance(repo_paths, list) else [repo_paths]
        self.author_email = author_email
        self.commits = []
        self.repo_commit_map = {}  # Track commits per repository
        self.llm_client = get_default_llm_client()

    def get_commits_last_year(self):
        """Fetch all commits from the last year for the specified author across all repos"""
        one_year_ago = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')

        all_commits = []

        for repo_path in self.repo_paths:
            logger.info(f"Fetching commits from: {repo_path}")

            # Build git log command - using %B for full commit message body
            cmd = [
                'git', '-C', repo_path, 'log',
                f'--since={one_year_ago}',
                '--pretty=format:%H<|>%an<|>%ae<|>%ad<|>%s<|>%b<||>',  # Added %b for body, using unique delimiters
                '--date=iso-strict'
            ]

            if self.author_email:
                cmd.append(f'--author={self.author_email}')

            try:
                result = subprocess.run(cmd, capture_output=True, text=True, check=True)
                commits_raw = result.stdout.strip().split('<||>')

                repo_commits = []

                for commit in commits_raw:
                    if commit.strip():
                        parts = commit.split('<|>')
                        if len(parts) >= 5:
                            # Combine subject and body for full message
                            subject = parts[4].strip()
                            body = parts[5].strip() if len(parts) > 5 else ''
                            full_message = f"{subject}\n\n{body}".strip() if body else subject

                            commit_data = {
                                'hash': parts[0].strip(),
                                'author_name': parts[1].strip(),
                                'author_email': parts[2].strip(),
                                'date': parts[3].strip(),
                                'subject': subject.strip(),  # Keep subject separate
                                'body': body.strip(),  # Keep body separate
                                'message': full_message.strip(),  # Full message combined
                                'repository': repo_path  # Add repository path
                            }
                            all_commits.append(commit_data)
                            repo_commits.append(commit_data)

                self.repo_commit_map[repo_path] = repo_commits
                logger.info(f"  Found {len(repo_commits)} commits in {repo_path}")

            except subprocess.CalledProcessError as e:
                logger.error(f"Error fetching commits from {repo_path}: {e}")
                self.repo_commit_map[repo_path] = []
                continue

        self.commits = all_commits
        logger.info(f"Total commits across all repositories: {len(all_commits)}")
        return self.commits

    def parse_date(self, date_string):
        """Parse git date string safely"""
        try:
            # Try iso-strict format first (e.g., 2025-01-15T10:30:45+00:00)
            return datetime.fromisoformat(date_string.replace('Z', '+00:00'))
        except (ValueError, AttributeError):
            pass

        try:
            # Try standard ISO format (e.g., 2025-01-15 10:30:45 +0000)
            # Remove timezone info and parse
            date_part = re.match(r'(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})', date_string)
            if date_part:
                return datetime.strptime(date_part.group(1), '%Y-%m-%d %H:%M:%S')
        except (ValueError, AttributeError):
            pass

        try:
            # Try parsing just the date part
            date_part = re.match(r'(\d{4}-\d{2}-\d{2})', date_string)
            if date_part:
                return datetime.strptime(date_part.group(1), '%Y-%m-%d')
        except (ValueError, AttributeError):
            pass

        # Return current date as fallback
        logger.warning(f"Warning: Could not parse date '{date_string}', using current time")
        return datetime.now()

    def get_commit_stats(self, commit_hash, repo_path):
        """Get statistics for a specific commit (files changed, insertions, deletions)"""
        cmd = [
            'git', '-C', repo_path, 'show',
            '--stat', '--format=', commit_hash
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            output = result.stdout

            # Parse the summary line
            match = re.search(r'(\d+) files? changed(?:, (\d+) insertions?\(\+\))?(?:, (\d+) deletions?\(-\))?', output)
            if match:
                return {
                    'files_changed': int(match.group(1)),
                    'insertions': int(match.group(2) or 0),
                    'deletions': int(match.group(3) or 0)
                }
        except subprocess.CalledProcessError:
            pass

        return {'files_changed': 0, 'insertions': 0, 'deletions': 0}

    def categorize_commits(self):
        """Categorize commits based on message patterns"""
        categories = {
            'feature': [],
            'bugfix': [],
            'refactor': [],
            'docs': [],
            'test': [],
            'chore': [],
            'other': []
        }

        patterns = {
            'feature': r'\b(feat|feature|add|new)\b',
            'bugfix': r'\b(fix|bug|patch|resolve)\b',
            'refactor': r'\b(refactor|refactoring|restructure|improve)\b',
            'docs': r'\b(doc|docs|documentation)\b',
            'test': r'\b(test|testing|spec)\b',
            'chore': r'\b(chore|update|upgrade|dependency|dependencies)\b'
        }

        for commit in self.commits:
            # Search in both subject and body for better categorization
            message = commit['message'].lower()
            categorized = False

            for category, pattern in patterns.items():
                if re.search(pattern, message, re.IGNORECASE):
                    categories[category].append(commit)
                    categorized = True
                    break

            if not categorized:
                categories['other'].append(commit)

        return categories

    def analyze_commit_frequency(self):
        """Analyze commit frequency by month and day of week"""
        monthly_commits = defaultdict(int)
        weekly_commits = defaultdict(int)
        hourly_commits = defaultdict(int)

        for commit in self.commits:
            try:
                date = self.parse_date(commit['date'])

                # Monthly analysis
                month_key = date.strftime('%Y-%m')
                monthly_commits[month_key] += 1

                # Day of week analysis
                day_name = date.strftime('%A')
                weekly_commits[day_name] += 1

                # Hourly analysis
                hour = date.hour
                hourly_commits[hour] += 1
            except Exception as e:
                logger.warning(f"Error processing commit date '{commit.get('date')}': {e}")
                continue

        return {
            'monthly': dict(sorted(monthly_commits.items())),
            'weekly': dict(weekly_commits),
            'hourly': dict(sorted(hourly_commits.items()))
        }

    def get_repo_stats(self):
        """Get statistics per repository"""
        repo_stats = {}

        for repo_path, commits in self.repo_commit_map.items():
            repo_name = os.path.basename(repo_path)
            repo_stats[repo_name] = {
                'path': repo_path,
                'commit_count': len(commits),
                'categories': self._categorize_commits_list(commits)
            }

        return repo_stats

    def _categorize_commits_list(self, commits_list):
        """Helper method to categorize a specific list of commits"""
        categories = {
            'feature': 0,
            'bugfix': 0,
            'refactor': 0,
            'docs': 0,
            'test': 0,
            'chore': 0,
            'other': 0
        }

        patterns = {
            'feature': r'\b(feat|feature|add|new)\b',
            'bugfix': r'\b(fix|bug|patch|resolve)\b',
            'refactor': r'\b(refactor|refactoring|restructure|improve)\b',
            'docs': r'\b(doc|docs|documentation)\b',
            'test': r'\b(test|testing|spec)\b',
            'chore': r'\b(chore|update|upgrade|dependency|dependencies)\b'
        }

        for commit in commits_list:
            message = commit['message'].lower()
            categorized = False

            for category, pattern in patterns.items():
                if re.search(pattern, message, re.IGNORECASE):
                    categories[category] += 1
                    categorized = True
                    break

            if not categorized:
                categories['other'] += 1

        return categories

    def format_commit_message(self, commit, show_full=False):
        """Format a commit message with proper wrapping and indentation"""
        lines = []

        # Get date
        date_str = commit['date']
        try:
            date = self.parse_date(date_str)
            date_display = date.strftime('%Y-%m-%d %H:%M')
        except:
            date_display = date_str[:16] if len(date_str) >= 16 else date_str

        # Subject line
        subject = commit['subject']
        subject = subject.replace('\n', ' ')
        repo_name = os.path.basename(commit['repository'])
        lines.append(f"  [{date_display}] [{repo_name}] {subject}")
        lines.append(f"    Commit Hash: {commit['hash'][:10]}")

        # Add body if present and show_full is True
        if show_full:
            message = commit['message']
            lines.append(f"    Commit Message: {message}")

        return '\n'.join(lines)

    def summarize_commits(self):
        commits = []
        for commit in self.commits:
            commits.append(self.format_commit_message(commit, show_full=True))
            commits.append("")  # Blank line between commits
        commits = '\n\n'.join(commits)
        prompt = GIT_SUMMARY_PROMPT.format(git_commits=commits)
        messages = [{
            "role": "user",
            "content": prompt
        }]
        response = self.llm_client.call(messages)
        response = remove_think_tag(response)
        return response

    def generate_report(self, include_detailed_stats=False, show_full_messages=False):
        """Generate a comprehensive summary report

        Args:
            include_detailed_stats: Include file changes, insertions, deletions (slower)
            show_full_messages: Show full commit messages including body (not just subject)
        """
        if not self.commits:
            self.get_commits_last_year()

        if not self.commits:
            return "No commits found for the specified criteria."

        # Basic statistics
        total_commits = len(self.commits)
        categories = self.categorize_commits()
        frequency = self.analyze_commit_frequency()
        repo_stats = self.get_repo_stats()

        # Calculate detailed stats if requested
        total_files = 0
        total_insertions = 0
        total_deletions = 0

        if include_detailed_stats:
            logger.info("Calculating detailed statistics (this may take a while)...")
            for i, commit in enumerate(self.commits, 1):
                if i % 50 == 0:
                    logger.info(f"  Processed {i}/{total_commits} commits...")
                stats = self.get_commit_stats(commit['hash'], commit['repository'])
                total_files += stats['files_changed']
                total_insertions += stats['insertions']
                total_deletions += stats['deletions']

        # Generate report
        report = []
        report.append("=" * 80)
        report.append("GIT COMMIT SUMMARY REPORT - LAST 12 MONTHS")
        report.append("=" * 80)
        report.append(f"\nReport Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Repositories Analyzed: {len(self.repo_paths)}")
        for repo_path in self.repo_paths:
            report.append(f"  - {repo_path}")
        if self.author_email:
            report.append(f"Author: {self.author_email}")
        report.append(f"\n{'─' * 80}")

        # Overview
        report.append("\n📊 OVERVIEW")
        report.append(f"{'─' * 80}")
        report.append(f"Total Commits: {total_commits}")

        if include_detailed_stats:
            report.append(f"Total Files Changed: {total_files}")
            report.append(f"Total Lines Added: {total_insertions}")
            report.append(f"Total Lines Deleted: {total_deletions}")
            report.append(f"Net Lines Changed: {total_insertions - total_deletions:+d}")

        # Per-repository breakdown
        report.append(f"\n📦 PER-REPOSITORY BREAKDOWN")
        report.append(f"{'─' * 80}")
        for repo_name, stats in repo_stats.items():
            percentage = (stats['commit_count'] / total_commits * 100) if total_commits > 0 else 0
            report.append(f"\n{repo_name}: {stats['commit_count']} commits ({percentage:.1f}%)")
            report.append(f"  Path: {stats['path']}")
            report.append(f"  Categories:")
            for category, count in stats['categories'].items():
                if count > 0:
                    report.append(f"    {category.capitalize()}: {count}")

        # Commit categories
        report.append(f"\n📁 COMMIT CATEGORIES (ALL REPOS)")
        report.append(f"{'─' * 80}")
        for category, commits in categories.items():
            percentage = (len(commits) / total_commits * 100) if total_commits > 0 else 0
            report.append(f"  {category.capitalize():12} : {len(commits):4} commits ({percentage:5.1f}%)")

        # Monthly breakdown
        report.append(f"\n📅 MONTHLY ACTIVITY")
        report.append(f"{'─' * 80}")
        if frequency['monthly']:
            max_monthly = max(frequency['monthly'].values())
            for month, count in frequency['monthly'].items():
                bar = '█' * int(count / max_monthly * 50) if max_monthly > 0 else ''
                report.append(f"  {month}: {bar} {count}")
        else:
            report.append("  No monthly data available")

        # Weekly breakdown
        report.append(f"\n📆 WEEKLY ACTIVITY")
        report.append(f"{'─' * 80}")
        days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        max_weekly = max(frequency['weekly'].values()) if frequency['weekly'] else 1
        for day in days_order:
            count = frequency['weekly'].get(day, 0)
            bar = '█' * int(count / max_weekly * 50) if max_weekly > 0 else ''
            report.append(f"  {day:10}: {bar} {count}")

        # Most productive hours
        report.append(f"\n⏰ MOST PRODUCTIVE HOURS")
        report.append(f"{'─' * 80}")
        if frequency['hourly']:
            top_hours = sorted(frequency['hourly'].items(), key=lambda x: x[1], reverse=True)[:5]
            for hour, count in top_hours:
                report.append(f"  {hour:02d}:00 - {hour:02d}:59: {count} commits")
        else:
            report.append("  No hourly data available")

        # All commits with full messages if requested
        report.append(f"\n📝 ALL COMMITS {'(Full Messages)' if show_full_messages else ''}")
        report.append(f"{'─' * 80}")
        for commit in self.commits:
            report.append(self.format_commit_message(commit, show_full=show_full_messages))
            report.append("")  # Blank line between commits

        report.append(f"{'=' * 80}")

        report.append(f"\n🤖 LLM SUMMARY\n")
        summary = self.summarize_commits()
        report.append(summary)

        return '\n'.join(report)

    def export_to_json(self, filename='commit_report.json'):
        """Export the analysis to a JSON file"""
        if not self.commits:
            self.get_commits_last_year()

        data = {
            'generated_at': datetime.now().isoformat(),
            'repositories': self.repo_paths,
            'author': self.author_email,
            'total_commits': len(self.commits),
            'repository_stats': self.get_repo_stats(),
            'categories': {k: len(v) for k, v in self.categorize_commits().items()},
            'frequency': self.analyze_commit_frequency(),
            'commits': self.commits
        }

        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)

        logger.info(f"Report exported to {filename}")


def main():
    """Main function to demonstrate usage"""
    import argparse

    parser = argparse.ArgumentParser(description='Generate Git Commit Summary Report')
    parser.add_argument('--repos', nargs='+', default=[ROOT_PATH],
                        help='Paths to git repositories (space-separated, default: current project root directory)')
    parser.add_argument('--author', default="maxim.xue@intel.com", help='Filter by author email')
    parser.add_argument('--detailed', action='store_true', help='Include detailed statistics (slower)')
    parser.add_argument('--full-messages', action='store_true', help='Show full commit messages including body')
    parser.add_argument('--export', action="store_true", help='Export to JSON file')

    args = parser.parse_args()
    
    # Create analyzer instance
    analyzer = GitCommitAnalyzer(repo_paths=args.repos, author_email=args.author)

    # Fetch commits
    logger.info("Fetching commits from the last year...")
    commits = analyzer.get_commits_last_year()

    if not commits:
        logger.info("No commits found!")
        return

    logger.info(f"Found {len(commits)} commits across all repositories\n")

    # Generate and print report
    report = analyzer.generate_report(
        include_detailed_stats=args.detailed,
        show_full_messages=args.full_messages
    )
    logger.info(report)

    # Export if requested
    if args.export:
        analyzer.export_to_json()

if __name__ == '__main__':
    main()

