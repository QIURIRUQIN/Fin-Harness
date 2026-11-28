"""FAB v2-compatible public-set evaluator.

This package reconstructs the scoring rules disclosed by Vals for the public
rubrics.  It is not the proprietary ``finance_agent_v2_operator`` used by the
official leaderboard.
"""

from .rubric import load_rubrics
from .scoring import aggregate_question, compute_metrics

__all__ = ["aggregate_question", "compute_metrics", "load_rubrics"]

