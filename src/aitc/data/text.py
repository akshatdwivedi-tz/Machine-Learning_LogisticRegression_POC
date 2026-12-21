"""The ONE place that defines how a ticket becomes model input text (training and inference must match)."""

from __future__ import annotations


def ticket_text(title: str, description: str) -> str:
    """Title and description joined the same way `clean_target` joins them for training."""
    return f"{title.strip()} . {description.strip()}".strip()
