"""Line search methods for the solvers."""

from collections.abc import Callable

from msca.optim.line_search.armijo import armijo_line_search
from msca.optim.line_search.base import backtrack

line_search_map: dict[str, Callable] = {"armijo": armijo_line_search}
"""Line search methods by name.

:meta hide-value:

"""

__all__ = ["armijo_line_search", "backtrack", "line_search_map"]
