"""Abstract base class for all dispatch models."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.data_types import Assignment


class BaseDispatchModel(ABC):
    """Interface that all dispatch models must implement.

    Lifecycle: build() -> solve() -> extract_solution() / get_solve_stats()
    """

    @abstractmethod
    def build(self, **kwargs) -> None:
        """Construct the optimization model (variables, constraints, objective).

        Must NOT solve the model.
        """

    @abstractmethod
    def solve(self, time_limit: float = 300.0, mip_gap: float = 1e-4) -> bool:
        """Solve the model.

        Returns True if an optimal or feasible solution was found.
        """

    @abstractmethod
    def extract_solution(self) -> list[Assignment]:
        """Extract solution as a list of Assignment dataclasses."""

    @abstractmethod
    def get_solve_stats(self) -> dict:
        """Return solver statistics.

        Expected keys: solve_time, mip_gap, status, node_count (optional).
        """
