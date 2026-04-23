import os
import sys
import re
import time
import random
import datetime
import json

from typing import Dict, List, Tuple, Optional, Union, Any
from pathlib import Path
from dataclasses import dataclass, field
from collections import defaultdict
from datetime import datetime, timedelta

from .utils import load_env
load_env()

# ============================================
# 硬编码 LLM API 配置（用于 ReAct Agent）
# 覆盖 .env 文件的配置，强制使用指定的 API
# ============================================
os.environ["MODEL"] = "claude-4-5-sonnet"
os.environ["ENDPOINT_URL"] = "http://127.0.0.1:6001/v1"
# ============================================

from .logs import get_logger

from transformers import AutoTokenizer
from openai import OpenAI, APIError, APIConnectionError, APITimeoutError


logger = get_logger(__file__)

tokenizer = None
llm_client = None


@dataclass
class TokenUsage:
    """Track token usage for a single LLM call"""
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    caller_name: str = "unknown"  # Added caller tracking
    timestamp: float = field(default_factory=time.time)
    model: str = ""
    duration_seconds: float = 0.0
    metadata: Dict = field(default_factory=dict)  # Additional context

    @property
    def cost_estimate(self) -> Dict[str, float]:
        """Estimate cost (customize based on your pricing model)"""
        # Updated pricing per 1M tokens (as of late 2024)
        pricing = {
            "gpt-4": {"input": 0.03, "output": 0.06},
            "gpt-4-turbo": {"input": 0.01, "output": 0.03},
            "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
            "claude-3-opus": {"input": 0.015, "output": 0.075},
            "claude-3-sonnet": {"input": 0.003, "output": 0.015},
        }
        rates = pricing.get(self.model, {"input": 0.001, "output": 0.002})
        input_cost = (self.prompt_tokens / 1_000_000) * rates["input"]
        output_cost = (self.completion_tokens / 1_000_000) * rates["output"]
        return {
            "input": input_cost,
            "output": output_cost,
            "total": input_cost + output_cost
        }

    @property
    def datetime(self) -> datetime:
        """Convert timestamp to datetime"""
        return datetime.fromtimestamp(self.timestamp)


@dataclass
class CallerStats:
    """Statistics for a specific caller"""
    caller_name: str
    total_calls: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0
    total_duration_seconds: float = 0.0
    model_usage: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    first_call_time: Optional[float] = None
    last_call_time: Optional[float] = None

    @property
    def average_tokens_per_call(self) -> float:
        return self.total_tokens / self.total_calls if self.total_calls > 0 else 0

    @property
    def average_duration(self) -> float:
        return self.total_duration_seconds / self.total_calls if self.total_calls > 0 else 0

    @property
    def average_cost_per_call(self) -> float:
        return self.total_cost / self.total_calls if self.total_calls > 0 else 0


class TokenUsageTracker:
    """Enhanced token usage tracker with caller-based statistics"""

    def __init__(self):
        self.all_usages: List[TokenUsage] = []
        self.caller_stats: Dict[str, CallerStats] = {}
        self.global_stats = CallerStats(caller_name="GLOBAL")

    def reset(self):
        """Reset Token Usage Tracker"""
        self.all_usages = []
        self.caller_stats = {}
        self.global_stats = CallerStats(caller_name="GLOBAL")

    def add_usage(self, usage: TokenUsage) -> None:
        """Add a token usage record and update statistics"""
        self.all_usages.append(usage)

        # Update global stats
        self._update_caller_stats(self.global_stats, usage)

        # Update caller-specific stats
        if usage.caller_name not in self.caller_stats:
            self.caller_stats[usage.caller_name] = CallerStats(caller_name=usage.caller_name)
        self._update_caller_stats(self.caller_stats[usage.caller_name], usage)

    def _update_caller_stats(self, stats: CallerStats, usage: TokenUsage) -> None:
        """Update statistics for a specific caller"""
        stats.total_calls += 1
        stats.total_prompt_tokens += usage.prompt_tokens
        stats.total_completion_tokens += usage.completion_tokens
        stats.total_tokens += usage.total_tokens
        stats.total_duration_seconds += usage.duration_seconds
        stats.total_cost += usage.cost_estimate["total"]
        stats.model_usage[usage.model] += 1

        if stats.first_call_time is None:
            stats.first_call_time = usage.timestamp
        stats.last_call_time = usage.timestamp

    def get_caller_stats(self, caller_name: str) -> Optional[CallerStats]:
        """Get statistics for a specific caller"""
        return self.caller_stats.get(caller_name)

    def get_top_callers(self, n: int = 10, sort_by: str = "total_tokens") -> List[Tuple[str, CallerStats]]:
        """Get top N callers by specified metric"""
        valid_metrics = ["total_tokens", "total_calls", "total_cost", "total_duration_seconds"]
        if sort_by not in valid_metrics:
            sort_by = "total_tokens"

        sorted_callers = sorted(
            self.caller_stats.items(),
            key=lambda x: getattr(x[1], sort_by),
            reverse=True
        )
        return sorted_callers[:n]

    def get_usage_by_time_range(self,
                                start_time: Optional[datetime] = None,
                                end_time: Optional[datetime] = None,
                                caller_name: Optional[str] = None) -> List[TokenUsage]:
        """Get usage records within a time range, optionally filtered by caller"""
        filtered = self.all_usages

        if caller_name:
            filtered = [u for u in filtered if u.caller_name == caller_name]

        if start_time:
            start_ts = start_time.timestamp()
            filtered = [u for u in filtered if u.timestamp >= start_ts]

        if end_time:
            end_ts = end_time.timestamp()
            filtered = [u for u in filtered if u.timestamp <= end_ts]

        return filtered

    def get_summary(self,
                    caller_name: Optional[str] = None,
                    detailed: bool = False,
                    top_n: int = 10,
                    include_model_breakdown: bool = True) -> str:
        """
        Generate a human-readable summary

        Args:
            caller_name: Specific caller to summarize (None for global + all callers)
            detailed: Include detailed breakdown
            top_n: Number of top callers to show in detailed view
            include_model_breakdown: Include model usage breakdown

        Returns:
            Formatted summary string
        """
        if caller_name:
            # Single caller summary
            stats = self.caller_stats.get(caller_name)
            if not stats:
                return f"No statistics found for caller: {caller_name}"
            return self._format_single_summary(stats, include_model_breakdown)

        # Global + all callers summary
        sections = []

        # 1. Global Summary Section
        sections.append(self._format_global_summary(detailed, top_n, include_model_breakdown))

        # 2. Individual Caller Summaries Section
        if self.caller_stats:
            sections.append(self._format_all_callers_summary(include_model_breakdown))

        # 3. Comparative Analysis Section (if detailed)
        if detailed:
            sections.append(self._format_comparative_analysis())

        return "\n".join(sections)

    def _format_single_summary(self, stats: CallerStats, include_model_breakdown: bool = True) -> str:
        """Format summary for a single caller"""
        lines = [
            f"\n{'='*70}",
            f"TOKEN USAGE SUMMARY - {stats.caller_name}",
            f"{'='*70}",
            f"Total Calls:              {stats.total_calls:,}",
            f"Total Prompt Tokens:      {stats.total_prompt_tokens:,}",
            f"Total Completion Tokens:  {stats.total_completion_tokens:,}",
            f"Total Tokens:             {stats.total_tokens:,}",
            f"Avg Tokens/Call:          {stats.average_tokens_per_call:,.1f}",
            f"Token Ratio (P/C):        {stats.total_prompt_tokens/stats.total_completion_tokens:.2f}"
                if stats.total_completion_tokens > 0 else "Token Ratio (P/C):        N/A",
            f"Total Duration:           {stats.total_duration_seconds:.2f}s",
            f"Avg Duration/Call:        {stats.average_duration:.2f}s",
            f"Estimated Cost:           ${stats.total_cost:.4f}",
            f"Avg Cost/Call:            ${stats.average_cost_per_call:.4f}",
        ]

        # Add time range info
        if stats.first_call_time:
            first_call = datetime.fromtimestamp(stats.first_call_time)
            last_call = datetime.fromtimestamp(stats.last_call_time)
            duration_days = (last_call - first_call).days

            lines.extend([
                f"First Call:               {first_call.strftime('%Y-%m-%d %H:%M:%S')}",
                f"Last Call:                {last_call.strftime('%Y-%m-%d %H:%M:%S')}",
                f"Active Period:            {duration_days} days" if duration_days > 0 else "Active Period:            < 1 day"
            ])

        # Model breakdown
        if include_model_breakdown and stats.model_usage:
            lines.append(f"\nModel Usage Breakdown:")
            for model, count in sorted(stats.model_usage.items(), key=lambda x: x[1], reverse=True):
                percentage = (count / stats.total_calls) * 100
                lines.append(f"  {model:20} {count:6,} calls ({percentage:5.1f}%)")

        lines.append(f"{'='*70}")
        return "\n".join(lines)

    def _format_global_summary(self, detailed: bool, top_n: int, include_model_breakdown: bool) -> str:
        """Format global summary section"""
        stats = self.global_stats
        lines = [
            f"\n{'='*70}",
            f"GLOBAL TOKEN USAGE SUMMARY",
            f"{'='*70}",
            f"Total Unique Callers:     {len(self.caller_stats):,}",
            f"Total Calls:              {stats.total_calls:,}",
            f"Total Prompt Tokens:      {stats.total_prompt_tokens:,}",
            f"Total Completion Tokens:  {stats.total_completion_tokens:,}",
            f"Total Tokens:             {stats.total_tokens:,}",
            f"Avg Tokens/Call:          {stats.average_tokens_per_call:,.1f}",
            f"Token Ratio (P/C):        {stats.total_prompt_tokens/stats.total_completion_tokens:.2f}"
                if stats.total_completion_tokens > 0 else "Token Ratio (P/C):        N/A",
            f"Total Duration:           {stats.total_duration_seconds:.2f}s",
            f"Avg Duration/Call:        {stats.average_duration:.2f}s",
            f"Total Estimated Cost:     ${stats.total_cost:.4f}",
            f"Avg Cost/Call:            ${stats.average_cost_per_call:.4f}",
        ]

        # Add time range
        if stats.first_call_time:
            first_call = datetime.fromtimestamp(stats.first_call_time)
            last_call = datetime.fromtimestamp(stats.last_call_time)
            duration = last_call - first_call

            lines.extend([
                f"Period Start:             {first_call.strftime('%Y-%m-%d %H:%M:%S')}",
                f"Period End:               {last_call.strftime('%Y-%m-%d %H:%M:%S')}",
                f"Total Period:             {duration.days} days, {duration.seconds//3600} hours"
            ])

            # Calculate daily averages
            if duration.days > 0:
                daily_calls = stats.total_calls / duration.days
                daily_tokens = stats.total_tokens / duration.days
                daily_cost = stats.total_cost / duration.days
                lines.extend([
                    f"\nDaily Averages:",
                    f"  Calls/Day:              {daily_calls:.1f}",
                    f"  Tokens/Day:             {daily_tokens:,.0f}",
                    f"  Cost/Day:               ${daily_cost:.4f}"
                ])

        # Global model breakdown
        if include_model_breakdown and stats.model_usage:
            lines.append(f"\nOverall Model Distribution:")
            for model, count in sorted(stats.model_usage.items(), key=lambda x: x[1], reverse=True):
                percentage = (count / stats.total_calls) * 100
                lines.append(f"  {model:20} {count:6,} calls ({percentage:5.1f}%)")

        # Top callers in detailed mode
        if detailed and self.caller_stats:
            lines.append(f"\nTop {top_n} Callers by Token Usage:")
            top_callers = self.get_top_callers(n=top_n, sort_by="total_tokens")
            for idx, (name, caller_stats) in enumerate(top_callers, 1):
                percentage = (caller_stats.total_tokens / stats.total_tokens) * 100
                lines.append(
                    f"  {idx:2}. {name:25} {caller_stats.total_tokens:12,} tokens "
                    f"({percentage:5.1f}%) ${caller_stats.total_cost:8.4f}"
                )

            # Also show top by cost if different
            top_by_cost = self.get_top_callers(n=5, sort_by="total_cost")
            top_by_tokens_names = [name for name, _ in top_callers[:5]]
            top_by_cost_names = [name for name, _ in top_by_cost]

            if top_by_cost_names != top_by_tokens_names:
                lines.append(f"\nTop 5 Callers by Cost:")
                for idx, (name, caller_stats) in enumerate(top_by_cost, 1):
                    percentage = (caller_stats.total_cost / stats.total_cost) * 100 if stats.total_cost > 0 else 0
                    lines.append(
                        f"  {idx:2}. {name:25} ${caller_stats.total_cost:8.4f} "
                        f"({percentage:5.1f}%) {caller_stats.total_tokens:12,} tokens"
                    )

        lines.append(f"{'='*70}")
        return "\n".join(lines)

    def _format_all_callers_summary(self, include_model_breakdown: bool) -> str:
        """Format individual summaries for all callers"""
        if not self.caller_stats:
            return ""

        lines = [
            f"\n{'='*70}",
            f"INDIVIDUAL CALLER SUMMARIES",
            f"{'='*70}"
        ]

        # Sort callers by total tokens (or make this configurable)
        sorted_callers = sorted(
            self.caller_stats.items(),
            key=lambda x: x[1].total_tokens,
            reverse=True
        )

        for caller_name, stats in sorted_callers:
            # Calculate percentage of global usage
            token_percentage = (stats.total_tokens / self.global_stats.total_tokens) * 100
            cost_percentage = (stats.total_cost / self.global_stats.total_cost) * 100 if self.global_stats.total_cost > 0 else 0

            lines.extend([
                f"\n{'-'*70}",
                f"Caller: {caller_name}",
                f"{'─'*40}",
                f"Calls:                    {stats.total_calls:,} ({stats.total_calls/self.global_stats.total_calls*100:.1f}% of total)",
                f"Total Tokens:             {stats.total_tokens:,} ({token_percentage:.1f}% of total)",
                f"  └─ Prompt:              {stats.total_prompt_tokens:,}",
                f"  └─ Completion:          {stats.total_completion_tokens:,}",
                f"Avg Tokens/Call:          {stats.average_tokens_per_call:,.1f}",
                f"Total Cost:               ${stats.total_cost:.4f} ({cost_percentage:.1f}% of total)",
                f"Avg Cost/Call:            ${stats.average_cost_per_call:.4f}",
                f"Total Duration:           {stats.total_duration_seconds:.2f}s",
                f"Avg Duration/Call:        {stats.average_duration:.2f}s",
            ])

            # Add activity period
            if stats.first_call_time:
                first_call = datetime.fromtimestamp(stats.first_call_time)
                last_call = datetime.fromtimestamp(stats.last_call_time)
                lines.append(f"Active Period:            {first_call.strftime('%Y-%m-%d')} to {last_call.strftime('%Y-%m-%d')}")

            # Model breakdown for this caller
            if include_model_breakdown and stats.model_usage:
                lines.append(f"Models Used:")
                for model, count in sorted(stats.model_usage.items(), key=lambda x: x[1], reverse=True):
                    percentage = (count / stats.total_calls) * 100
                    lines.append(f"  • {model}: {count} calls ({percentage:.1f}%)")

        lines.append(f"\n{'='*70}")
        return "\n".join(lines)

    def _format_comparative_analysis(self) -> str:
        """Format comparative analysis section"""
        if not self.caller_stats or len(self.caller_stats) < 2:
            return ""

        lines = [
            f"\n{'='*70}",
            f"COMPARATIVE ANALYSIS",
            f"{'='*70}"
        ]

        # Find outliers and interesting patterns
        avg_tokens_per_caller = self.global_stats.total_tokens / len(self.caller_stats)
        avg_cost_per_caller = self.global_stats.total_cost / len(self.caller_stats)

        # Identify heavy users (>2x average)
        heavy_users = [
            (name, stats) for name, stats in self.caller_stats.items()
            if stats.total_tokens > avg_tokens_per_caller * 2
        ]

        if heavy_users:
            lines.append(f"\nHeavy Users (>2x average tokens):")
            for name, stats in sorted(heavy_users, key=lambda x: x[1].total_tokens, reverse=True):
                factor = stats.total_tokens / avg_tokens_per_caller
                lines.append(f"  • {name}: {factor:.1f}x average ({stats.total_tokens:,} tokens)")

        # Identify most expensive callers
        expensive_callers = [
            (name, stats) for name, stats in self.caller_stats.items()
            if stats.total_cost > avg_cost_per_caller * 2
        ]

        if expensive_callers:
            lines.append(f"\nMost Expensive Callers (>2x average cost):")
            for name, stats in sorted(expensive_callers, key=lambda x: x[1].total_cost, reverse=True):
                factor = stats.total_cost / avg_cost_per_caller
                lines.append(f"  • {name}: {factor:.1f}x average (${stats.total_cost:.4f})")

        # Model preferences
        lines.append(f"\nModel Preferences by Caller:")
        model_preferences = {}
        for name, stats in self.caller_stats.items():
            if stats.model_usage:
                primary_model = max(stats.model_usage.items(), key=lambda x: x[1])[0]
                if primary_model not in model_preferences:
                    model_preferences[primary_model] = []
                model_preferences[primary_model].append(name)

        for model, callers in sorted(model_preferences.items()):
            lines.append(f"  • {model}: {', '.join(callers[:5])}" +
                        (f" (+{len(callers)-5} more)" if len(callers) > 5 else ""))

        # Efficiency metrics
        lines.append(f"\nEfficiency Metrics:")
        efficiency_data = [
            (name, stats.average_tokens_per_call, stats.average_cost_per_call)
            for name, stats in self.caller_stats.items()
            if stats.total_calls > 0  # Only include callers with actual calls
        ]

        # Most efficient (lowest avg tokens per call)
        if efficiency_data:
            sorted_by_tokens = sorted(efficiency_data, key=lambda x: x[1])
            lines.append(f"  Most Efficient (tokens/call):")
            for name, avg_tokens, _ in sorted_by_tokens[:3]:
                lines.append(f"    • {name}: {avg_tokens:.0f} tokens/call")

            # Least efficient (highest avg tokens per call)
            lines.append(f"  Least Efficient (tokens/call):")
            for name, avg_tokens, _ in sorted_by_tokens[-3:]:
                lines.append(f"    • {name}: {avg_tokens:.0f} tokens/call")

            # Most cost-effective (lowest avg cost per call)
            sorted_by_cost = sorted(efficiency_data, key=lambda x: x[2])
            lines.append(f"  Most Cost-Effective ($/call):")
            for name, _, avg_cost in sorted_by_cost[:3]:
                lines.append(f"    • {name}: ${avg_cost:.4f}/call")

        # Duration analysis
        duration_data = [
            (name, stats.average_duration)
            for name, stats in self.caller_stats.items()
            if stats.total_calls > 0 and stats.average_duration > 0
        ]

        if duration_data:
            sorted_by_duration = sorted(duration_data, key=lambda x: x[1])
            lines.append(f"\nPerformance Analysis:")
            lines.append(f"  Fastest Average Response:")
            for name, avg_duration in sorted_by_duration[:3]:
                lines.append(f"    • {name}: {avg_duration:.2f}s")

            lines.append(f"  Slowest Average Response:")
            for name, avg_duration in sorted_by_duration[-3:]:
                lines.append(f"    • {name}: {avg_duration:.2f}s")

        # Usage patterns over time
        if any(stats.first_call_time and stats.last_call_time for stats in self.caller_stats.values()):
            lines.append(f"\nUsage Patterns:")
            active_callers = [
                (name, stats.last_call_time - stats.first_call_time, stats.total_calls)
                for name, stats in self.caller_stats.items()
                if stats.first_call_time and stats.last_call_time
            ]

            if active_callers:
                # Sort by activity span
                sorted_by_span = sorted(active_callers, key=lambda x: x[1], reverse=True)
                longest_active = sorted_by_span[0]
                lines.append(f"  Longest Active: {longest_active[0]} ({longest_active[1]/3600:.1f} hours)")

                # Calculate call frequency
                lines.append(f"  Call Frequency:")
                for name, span, calls in sorted(active_callers, key=lambda x: x[2]/max(x[1], 1), reverse=True)[:3]:
                    if span > 0:
                        calls_per_hour = calls / (span / 3600)
                        lines.append(f"    • {name}: {calls_per_hour:.1f} calls/hour")

        return "\n".join(lines)


    def get_caller_comparison(self) -> str:
        """Generate a comparison report of all callers"""
        if not self.caller_stats:
            return "No caller statistics available"

        lines = [
            f"\n{'='*100}",
            f"CALLER COMPARISON REPORT",
            f"{'='*100}",
            f"{'Caller':<25} {'Calls':>10} {'Tokens':>15} {'Avg Tokens':>12} {'Duration(s)':>12} {'Cost':>10}",
            f"{'-'*100}"
        ]

        sorted_callers = sorted(
            self.caller_stats.items(),
            key=lambda x: x[1].total_tokens,
            reverse=True
        )

        for name, stats in sorted_callers:
            lines.append(
                f"{name:<25} {stats.total_calls:>10,} {stats.total_tokens:>15,} "
                f"{stats.average_tokens_per_call:>12,.1f} {stats.total_duration_seconds:>12.2f} "
                f"${stats.total_cost:>9.4f}"
            )

        lines.append(f"{'-'*100}")
        lines.append(
            f"{'TOTAL':<25} {self.global_stats.total_calls:>10,} "
            f"{self.global_stats.total_tokens:>15,} "
            f"{self.global_stats.average_tokens_per_call:>12,.1f} "
            f"{self.global_stats.total_duration_seconds:>12.2f} "
            f"${self.global_stats.total_cost:>9.4f}"
        )
        lines.append(f"{'='*100}\n")

        return "\n".join(lines)

    def export_stats(self,
                    filepath: str,
                    caller_name: Optional[str] = None,
                    include_usage_history: bool = False,
                    format: str = "json") -> None:
        """
        Export statistics to file with various options

        Args:
            filepath: Path to export file
            caller_name: Specific caller to export (None for all)
            include_usage_history: Whether to include individual usage records
            format: Export format ('json' or 'csv')
        """
        if format == "json":
            self._export_json(filepath, caller_name, include_usage_history)
        elif format == "csv":
            self._export_csv(filepath, caller_name, include_usage_history)
        else:
            raise ValueError(f"Unsupported format: {format}")

    def _export_json(self,
                    filepath: str,
                    caller_name: Optional[str] = None,
                    include_usage_history: bool = False) -> None:
        """Export statistics to JSON file"""
        data = {
            "export_timestamp": datetime.now().isoformat(),
            "summary": {
                "total_calls": self.global_stats.total_calls,
                "total_tokens": self.global_stats.total_tokens,
                "total_prompt_tokens": self.global_stats.total_prompt_tokens,
                "total_completion_tokens": self.global_stats.total_completion_tokens,
                "total_cost": round(self.global_stats.total_cost, 4),
                "total_duration_seconds": round(self.global_stats.total_duration_seconds, 2),
                "average_tokens_per_call": round(self.global_stats.average_tokens_per_call, 2),
                "average_cost_per_call": round(self.global_stats.average_cost_per_call, 4),
                "average_duration": round(self.global_stats.average_duration, 2),
                "first_call": datetime.fromtimestamp(self.global_stats.first_call_time).isoformat()
                    if self.global_stats.first_call_time else None,
                "last_call": datetime.fromtimestamp(self.global_stats.last_call_time).isoformat()
                    if self.global_stats.last_call_time else None,
                "model_usage": dict(self.global_stats.model_usage)
            }
        }

        # Filter by specific caller if requested
        if caller_name:
            if caller_name not in self.caller_stats:
                raise ValueError(f"No statistics found for caller: {caller_name}")

            stats = self.caller_stats[caller_name]
            data["caller_filter"] = caller_name
            data["caller_stats"] = self._stats_to_dict(stats)

            if include_usage_history:
                data["usage_history"] = [
                    self._usage_to_dict(u) for u in self.all_usages
                    if u.caller_name == caller_name
                ]
        else:
            # Export all caller statistics
            data["caller_stats"] = {
                name: self._stats_to_dict(stats)
                for name, stats in sorted(self.caller_stats.items())
            }

            # Add top callers analysis
            data["analysis"] = {
                "top_by_tokens": [
                    {"caller": name, "total_tokens": stats.total_tokens}
                    for name, stats in self.get_top_callers(n=10, sort_by="total_tokens")
                ],
                "top_by_cost": [
                    {"caller": name, "total_cost": round(stats.total_cost, 4)}
                    for name, stats in self.get_top_callers(n=10, sort_by="total_cost")
                ],
                "top_by_calls": [
                    {"caller": name, "total_calls": stats.total_calls}
                    for name, stats in self.get_top_callers(n=10, sort_by="total_calls")
                ]
            }

            if include_usage_history:
                data["usage_history"] = [
                    self._usage_to_dict(u) for u in self.all_usages
                ]

        # Write to file
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

        logger.info(f"Statistics exported to {filepath}")

    def _export_csv(self,
                filepath: str,
                caller_name: Optional[str] = None,
                include_usage_history: bool = False) -> None:
        """Export statistics to CSV file(s)"""
        import csv
        import os

        base_path = os.path.splitext(filepath)[0]

        # Export summary statistics
        summary_file = f"{base_path}_summary.csv" if not caller_name else f"{base_path}_{caller_name}_summary.csv"

        with open(summary_file, 'w', newline='') as f:
            writer = csv.writer(f)

            # Write headers
            headers = [
                "Caller", "Total Calls", "Total Tokens", "Prompt Tokens",
                "Completion Tokens", "Total Cost ($)", "Total Duration (s)",
                "Avg Tokens/Call", "Avg Cost/Call ($)", "Avg Duration (s)",
                "First Call", "Last Call", "Primary Model"
            ]
            writer.writerow(headers)

            # Write data
            if caller_name:
                if caller_name not in self.caller_stats:
                    raise ValueError(f"No statistics found for caller: {caller_name}")
                stats_list = [(caller_name, self.caller_stats[caller_name])]
            else:
                stats_list = sorted(self.caller_stats.items())
                # Add global stats at the end
                stats_list.append(("_GLOBAL_TOTAL", self.global_stats))

            for name, stats in stats_list:
                primary_model = max(stats.model_usage.items(), key=lambda x: x[1])[0] if stats.model_usage else "N/A"
                row = [
                    name,
                    stats.total_calls,
                    stats.total_tokens,
                    stats.total_prompt_tokens,
                    stats.total_completion_tokens,
                    round(stats.total_cost, 4),
                    round(stats.total_duration_seconds, 2),
                    round(stats.average_tokens_per_call, 2),
                    round(stats.average_cost_per_call, 4),
                    round(stats.average_duration, 2),
                    datetime.fromtimestamp(stats.first_call_time).isoformat() if stats.first_call_time else "",
                    datetime.fromtimestamp(stats.last_call_time).isoformat() if stats.last_call_time else "",
                    primary_model
                ]
                writer.writerow(row)

        logger.info(f"Summary statistics exported to {summary_file}")

        # Export model usage breakdown
        model_file = f"{base_path}_models.csv" if not caller_name else f"{base_path}_{caller_name}_models.csv"

        with open(model_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Caller", "Model", "Call Count", "Percentage"])

            if caller_name:
                stats_list = [(caller_name, self.caller_stats[caller_name])]
            else:
                stats_list = sorted(self.caller_stats.items())

            for name, stats in stats_list:
                for model, count in sorted(stats.model_usage.items()):
                    percentage = (count / stats.total_calls * 100) if stats.total_calls > 0 else 0
                    writer.writerow([name, model, count, round(percentage, 2)])

        logger.info(f"Model usage exported to {model_file}")

        # Export usage history if requested
        if include_usage_history:
            history_file = f"{base_path}_history.csv" if not caller_name else f"{base_path}_{caller_name}_history.csv"

            with open(history_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "Timestamp", "Caller", "Model", "Prompt Tokens",
                    "Completion Tokens", "Total Tokens", "Duration (s)",
                    "Cost ($)", "Metadata"
                ])

                usages = [u for u in self.all_usages if caller_name is None or u.caller_name == caller_name]
                for usage in usages:
                    row = [
                        usage.datetime.isoformat(),
                        usage.caller_name,
                        usage.model,
                        usage.prompt_tokens,
                        usage.completion_tokens,
                        usage.total_tokens,
                        round(usage.duration_seconds, 2),
                        round(usage.cost_estimate["total"], 4),
                        json.dumps(usage.metadata) if usage.metadata else ""
                    ]
                    writer.writerow(row)

            logger.info(f"Usage history exported to {history_file}")

    def _stats_to_dict(self, stats: CallerStats) -> Dict:
        """Convert CallerStats to dictionary"""
        return {
            "total_calls": stats.total_calls,
            "total_tokens": stats.total_tokens,
            "total_prompt_tokens": stats.total_prompt_tokens,
            "total_completion_tokens": stats.total_completion_tokens,
            "total_cost": round(stats.total_cost, 4),
            "total_duration_seconds": round(stats.total_duration_seconds, 2),
            "average_tokens_per_call": round(stats.average_tokens_per_call, 2),
            "average_cost_per_call": round(stats.average_cost_per_call, 4),
            "average_duration": round(stats.average_duration, 2),
            "first_call": datetime.fromtimestamp(stats.first_call_time).isoformat()
                if stats.first_call_time else None,
            "last_call": datetime.fromtimestamp(stats.last_call_time).isoformat()
                if stats.last_call_time else None,
            "model_usage": dict(stats.model_usage),
            "token_breakdown": {
                "prompt_ratio": round(stats.total_prompt_tokens / stats.total_tokens, 3)
                    if stats.total_tokens > 0 else 0,
                "completion_ratio": round(stats.total_completion_tokens / stats.total_tokens, 3)
                    if stats.total_tokens > 0 else 0
            }
        }

    def _usage_to_dict(self, usage: TokenUsage) -> Dict:
        """Convert TokenUsage to dictionary"""
        return {
            "timestamp": usage.datetime.isoformat(),
            "caller_name": usage.caller_name,
            "model": usage.model,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
            "duration_seconds": round(usage.duration_seconds, 2),
            "cost": {
                "input": round(usage.cost_estimate["input"], 6),
                "output": round(usage.cost_estimate["output"], 6),
                "total": round(usage.cost_estimate["total"], 6)
            },
            "metadata": usage.metadata
        }

    def export_detailed_report(self, directory: str) -> None:
        """
        Export a comprehensive report with multiple files

        Args:
            directory: Directory to save the report files
        """
        import os
        os.makedirs(directory, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Export JSON with full details
        json_path = os.path.join(directory, f"token_report_{timestamp}.json")
        self.export_stats(json_path, include_usage_history=True, format="json")

        # Export CSV summaries
        csv_path = os.path.join(directory, f"token_report_{timestamp}")
        self.export_stats(csv_path, include_usage_history=True, format="csv")

        # Export individual caller reports
        caller_dir = os.path.join(directory, f"callers_{timestamp}")
        os.makedirs(caller_dir, exist_ok=True)

        for caller_name in self.caller_stats.keys():
            caller_path = os.path.join(caller_dir, f"{caller_name}.json")
            self.export_stats(caller_path, caller_name=caller_name,
                            include_usage_history=True, format="json")

        # Generate and save text summary
        summary_path = os.path.join(directory, f"summary_{timestamp}.txt")
        with open(summary_path, 'w') as f:
            f.write(self.get_summary(detailed=True))
            f.write("\n\n")
            f.write(self.get_caller_comparison())
            f.write("\n\n")
            for caller_name in sorted(self.caller_stats.keys()):
                f.write(self.get_summary(caller_name=caller_name))
                f.write("\n")

        logger.info(f"Detailed report exported to {directory}")


def count_tokens(messages: Union[List, str]) -> int:
    """Count tokens in messages"""
    global tokenizer

    if not tokenizer:
        tokenizer_path = os.getenv("TOKNIZER_PATH")
        if tokenizer_path and not Path(tokenizer_path).exists():
            logger.error(f"TOKNIZER_PATH: {tokenizer_path} does not exist!")
            tokenizer_path = None

        tokenizer_path = "gpt-4o" if not tokenizer_path else tokenizer_path
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    try:
        if isinstance(messages, list):
            full_prompt = tokenizer.apply_chat_template(messages, tokenize=False)
        else:
            full_prompt = messages

        tokens = tokenizer(full_prompt, return_tensors="pt")
    except Exception as ex:
        logger.error(f"Error: count_tokens failed for {messages}")
        return len(str(messages)) / 4

    return len(tokens["input_ids"][0])


@dataclass
class LLMConfig:
    """Configuration for LLM generation parameters"""
    model: str = os.getenv("MODEL")
    temperature: float = 0.6
    top_p: float = 0.95
    presence_penalty: float = 1.1
    max_generation_tokens: int = 4096
    max_prompt_tokens: int = 40960 - 4096
    stop_sequences: List[str] = field(default_factory=lambda: ["\n<tool_response>", "<tool_response>"])
    timeout: float = 600.0
    track_tokens: bool  = True

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'LLMConfig':
        """Create config from dictionary"""
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in valid_fields}
        return cls(**filtered_dict)

    @classmethod
    def from_env(cls) -> 'LLMConfig':
        """Create config from environment variables"""
        max_generation_tokens=int(os.getenv("MAX_GENERATION_TOKENS", 4096))
        max_prompt_tokens = int(os.getenv("MAX_TOKENS", 40960)) - max_generation_tokens
        return cls(
            model=os.getenv("MODEL"),
            temperature=float(os.getenv("TEMPERATURE", 0.6)),
            top_p=float(os.getenv("TOP_P", 0.95)),
            presence_penalty=float(os.getenv("PRESENCE_PENALTY", 1.1)),
            max_generation_tokens=max_generation_tokens,
            max_prompt_tokens = max_prompt_tokens,
            timeout=float(os.getenv("LLM_TIMEOUT", 600.0))
        )

    def __post_init__(self):
        """Validate configuration after initialization"""
        if not self.model or not self.model.strip():
            logger.error("LLMConfig model is empty or not set")
            raise ValueError("LLMConfig model must be specified and non-empty")


class LLMClient:
    """
    Flexible LLM client that can be configured per-agent with different settings.
    Tracks and logs token usage for all calls.

    Usage:
        # Default client from environment
        client = LLMClient.from_env()

        # Custom configuration
        config = LLMConfig(temperature=0.8, max_tokens=2048)
        client = LLMClient(model="gpt-4", config=config)

        # Agent-specific client
        agent_client = client.with_config(temperature=0.3)

        # Token usage is automatically collected and logged on destruction
    """

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        track_tokens: bool = True
    ):
        self.config = config or LLMConfig()
        self.api_key = api_key or "EMPTY"
        self.track_tokens = track_tokens
        self.usage_tracker = TokenUsageTracker() if track_tokens else None

        # Determine base URL
        if base_url:
            self.base_url = base_url
        else:
            endpoint_url = os.getenv("ENDPOINT_URL")
            if endpoint_url:
                # Handle Ollama URLs: if it ends with :11434, add /v1
                # If it already has /v1, use as-is
                if endpoint_url.endswith("/v1"):
                    self.base_url = endpoint_url
                elif ":11434" in endpoint_url:
                    self.base_url = f"{endpoint_url}/v1"
                else:
                    self.base_url = endpoint_url
            else:
                self.base_url = None

        logger.info(f"--- LLM client configurations ---")
        logger.info(f"    {self.config=}")
        logger.info(f"    {self.base_url=}")
        logger.info(f"    {self.track_tokens=}")
        self._client = None

    @property
    def client(self) -> OpenAI:
        """Lazy initialization of OpenAI client"""
        if self._client is None:
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.config.timeout,
            )
        return self._client

    @classmethod
    def from_env(cls, model: Optional[str] = None) -> 'LLMClient':
        """Create LLM client from environment variables"""
        config = LLMConfig.from_env()

        return cls(config=config)

    def with_config(self, **kwargs) -> 'LLMClient':
        """
        Create a new client instance with modified configuration.
        Useful for creating agent-specific clients.

        Example:
            agent_client = base_client.with_config(temperature=0.3, max_tokens=1024)
        """
        new_config_dict = {
            'model': kwargs.get('model', self.config.model),
            'temperature': kwargs.get('temperature', self.config.temperature),
            'top_p': kwargs.get('top_p', self.config.top_p),
            'presence_penalty': kwargs.get('presence_penalty', self.config.presence_penalty),
            'max_generation_tokens': kwargs.get('max_generation_tokens', self.config.max_generation_tokens),
            'max_prompt_tokens': kwargs.get('max_prompt_tokens', self.config.max_prompt_tokens),
            'stop_sequences': kwargs.get('stop_sequences', self.config.stop_sequences),
            'timeout': kwargs.get('timeout', self.config.timeout),
            'track_tokens': kwargs.get('track_tokens', self.config.track_tokens),
        }
        new_config = LLMConfig.from_dict(new_config_dict)

        return LLMClient(
            config=new_config,
            api_key=self.api_key,
            base_url=self.base_url
        )

    def log_usage_summary(self) -> None:
        """Log token usage summary"""
        if self.usage_tracker:
            logger.debug(self.usage_tracker.get_summary())
        else:
            logger.debug("No token usage data collected")

    def call(
        self,
        messages: List[Dict[str, str]],
        max_retries: int = 10,
        caller_name: str = "N/A",
        override_config: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Call LLM server with retry logic and token usage tracking.

        Args:
            messages: List of message dictionaries with 'role' and 'content'
            max_retries: Maximum number of retry attempts
            caller_name: caller name for token usage tracking
            override_config: Optional config overrides for this specific call

        Returns:
            Generated text response
        """
        # Merge override config if provided
        config = self.config
        if override_config:
            config_dict = {
                'model': override_config.get('model', config.model),
                'temperature': override_config.get('temperature', config.temperature),
                'top_p': override_config.get('top_p', config.top_p),
                'presence_penalty': override_config.get('presence_penalty', config.presence_penalty),
                'max_generation_tokens': override_config.get('max_generation_tokens', config.max_generation_tokens),
                'max_prompt_tokens': override_config.get('max_prompt_tokens', config.max_prompt_tokens),
                'stop_sequences': override_config.get('stop_sequences', config.stop_sequences),
                'track_tokens': override_config.get('track_tokens', config.track_tokens),
            }
            config = LLMConfig.from_dict(config_dict)

        base_sleep_time = 1

        tokens = count_tokens(messages)
        logger.debug(f"[LLM] Messages: {messages}")
        logger.debug(f"[LLM] Config - Temperature: {config.temperature}, Top-P: {config.top_p}, "
                     f"Max tokens: {config.max_generation_tokens}")
        logger.info(f"[LLM] Estimited PROMPT Tokens: {tokens}")

        for attempt in range(max_retries):
            start_time = time.time()
            try:
                logger.info(f"[LLM] Attempt {attempt + 1}/{max_retries}")
                chat_response = self.client.chat.completions.create(
                    model=config.model,
                    messages=messages,
                    stop=config.stop_sequences,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    presence_penalty=config.presence_penalty,
                    max_tokens=config.max_generation_tokens,
                    logprobs=True,
                )

                elapsed_time = time.time() - start_time
                content = chat_response.choices[0].message.content

                if content and content.strip():
                    # Track token usage
                    if chat_response.usage:
                        usage = TokenUsage(
                            prompt_tokens=chat_response.usage.prompt_tokens,
                            completion_tokens=chat_response.usage.completion_tokens,
                            total_tokens=chat_response.usage.total_tokens,
                            model=config.model,
                            duration_seconds=elapsed_time,
                            caller_name=caller_name
                        )
                        logger.info(
                            f"[LLM] Success | Prompt: {usage.prompt_tokens} | "
                            f"Completion: {usage.completion_tokens} | "
                            f"Total: {usage.total_tokens} | "
                            f"Cost: ${sum(usage.cost_estimate.values()):.6f} | "
                            f"Time: {elapsed_time:.2f}s"
                        )

                        if self.track_tokens:
                            self.usage_tracker.add_usage(usage)
                            self.log_usage_summary()
                    else:
                        logger.info(f"[LLM] Success (total time: {elapsed_time:.2f}s)")

                    logger.debug(f"[LLM] Response content: {content.strip()}")

                    return content.strip()
                else:
                    logger.warning(f"[LLM] Empty response, retrying... (attempt took {elapsed_time:.2f}s)")

            except (APIError, APIConnectionError, APITimeoutError) as e:
                elapsed_time = time.time() - start_time
                logger.warning(f"[LLM] API error (attempt {attempt + 1}): {type(e).__name__} (time: {elapsed_time:.2f}s)")
                print(f"[URGENT DEBUG] Full error: {str(e)}")  
            except Exception as e:
                elapsed_time = time.time() - start_time
                logger.warning(f"[LLM] Unexpected error (attempt {attempt + 1}): {type(e).__name__} (time: {elapsed_time:.2f}s)")

            # Exponential backoff with jitter
            if attempt < max_retries - 1:
                sleep_time = base_sleep_time * (2 ** attempt) + random.uniform(0, 1)
                sleep_time = min(sleep_time, 30)
                logger.info(f"[LLM] Retrying in {sleep_time:.2f}s...")
                time.sleep(sleep_time)

        logger.error(f"[LLM] Failed after {max_retries} attempts")
        raise RuntimeError("LLM server error - all retries exhausted")

    def __repr__(self) -> str:
        return f"LLMClient({self.config.model=}, {self.config.temperature=})"


# Singleton pattern for default client (optional)
_default_llm_client: Optional[LLMClient] = None


def get_default_llm_client() -> LLMClient:
    """Get or create the default LLM client from environment variables"""
    global _default_llm_client

    if _default_llm_client is None:
        try:
            _default_llm_client = LLMClient.from_env()
            logger.info(f"Initialized default LLM client: {_default_llm_client}")
        except ValueError as e:
            logger.error(f"Error: {e}")
            sys.exit(1)

    return _default_llm_client


def reset_default_client():
    """Reset the default client (useful for testing)"""
    global _default_llm_client
    _default_llm_client = None


def remove_think_tag(text):
    if "</think>" in text:
        text = text.rsplit("</think>", maxsplit=1)[1]
    return text


def parse_json_response(response):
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
        return json.loads(json_str)
    except Exception as e:
        logger.info(f"LLM Generation Error: {e}")
        return None
