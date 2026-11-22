"""SfePy solver execution orchestrator."""
from __future__ import annotations

import logging
import time
from typing import Any, List, Optional

from sfepy.discrete import Problem

from .models import SolverStatus

logger = logging.getLogger(__name__)


class SolverExecutionResult:
    """Outcome of SfePy solver run."""

    def __init__(
        self,
        status: SolverStatus,
        variables: Optional[Any] = None,
        problem: Optional[Problem] = None,
        elapsed_seconds: float = 0.0,
        error_message: str = "",
        warnings: Optional[List[str]] = None,
    ) -> None:
        self.status = status
        self.variables = variables
        self.problem = problem
        self.elapsed_seconds = elapsed_seconds
        self.error_message = error_message
        self.warnings: List[str] = warnings or []


class SfePySolverRunner:
    """Executes SfePy linear elastic FEA solve."""

    def solve(self, problem: Problem) -> SolverExecutionResult:
        """Run SfePy linear static solve.

        Args:
            problem: Configured SfePy Problem.

        Returns:
            SolverExecutionResult.
        """
        logger.info("Executing SfePy linear-elastic static solve...")
        t0 = time.time()
        warnings: List[str] = []

        try:
            # SfePy solve call
            variables = problem.solve()
            elapsed = time.time() - t0
            logger.info("SfePy solver converged in %.3f seconds.", elapsed)

            return SolverExecutionResult(
                status=SolverStatus.SUCCESS,
                variables=variables,
                problem=problem,
                elapsed_seconds=round(elapsed, 3),
                warnings=warnings,
            )

        except Exception as exc:
            elapsed = time.time() - t0
            err_msg = f"SfePy solver execution failed: {exc}"
            logger.error(err_msg, exc_info=True)
            return SolverExecutionResult(
                status=SolverStatus.FAILED,
                elapsed_seconds=round(elapsed, 3),
                error_message=err_msg,
                warnings=warnings,
            )
