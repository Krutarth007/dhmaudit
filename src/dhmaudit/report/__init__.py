"""Self-contained HTML and Markdown reports (no plotting libraries required)."""

from .benchmark import render_benchmark
from .card import RECOMMENDATIONS, render_card

__all__ = ["render_card", "render_benchmark", "RECOMMENDATIONS"]
