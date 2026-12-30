"""Preconditioners for the conjugate gradient method in the solvers."""

from msca.optim.precon.lbfgs import LBFGSPreconBuilder

precon_builder_map: dict[str, type] = {"lbfgs": LBFGSPreconBuilder}
"""Preconditioner builders by name.

:meta hide-value:

"""

__all__ = ["LBFGSPreconBuilder", "precon_builder_map"]
