"""Per-question as-of dates. Never mutate a process-wide cutoff during rollouts."""

import re
from datetime import date


DEFAULT_QUERY_DATE = "2026-03-01"
_MONTHS = ("January", "February", "March", "April", "May", "June",
           "July", "August", "September", "October", "November", "December")


def normalize_query_date(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError(f"query_date must use YYYY-MM-DD, got {value!r}")
    return date.fromisoformat(value).isoformat()


def format_query_date(value: str) -> str:
    parsed = date.fromisoformat(normalize_query_date(value))
    return f"{_MONTHS[parsed.month - 1]} {parsed.day:02d}, {parsed.year:04d}"
