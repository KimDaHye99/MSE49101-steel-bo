"""Hidden-label frozen oracle for pool-based retrospective BO (MSE49101).

Labels stay private inside the oracle and are revealed one candidate at a time
only through `query(idx)`. This enforces the no-peeking invariant (Checklist A2).
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QueryResult:
    """Observation returned by a single oracle query."""

    step: int
    idx: int
    formula: str
    target: float
    constraint: float
    feasible: bool
    best_feasible_so_far: float


class HiddenLabelOracle:
    """Frozen-database oracle that hides all labels until explicitly queried."""

    def __init__(
        self,
        X: np.ndarray,
        y_target: np.ndarray,
        y_constraint: np.ndarray,
        formulas: list[str],
        constraint_threshold: float,
        budget: int,
    ) -> None:
        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")
        n = X.shape[0]
        if not (len(y_target) == n and len(y_constraint) == n and len(formulas) == n):
            raise ValueError("Mismatched lengths among X, y_target, y_constraint, formulas.")
        if budget < 1 or budget > n:
            raise ValueError(f"Invalid budget={budget} for pool size {n}.")

        self._X = np.array(X, dtype=float, copy=True)
        self._X.setflags(write=False)
        self.__y_target = np.array(y_target, dtype=float, copy=True)
        self.__y_constraint = np.array(y_constraint, dtype=float, copy=True)
        self._formulas = tuple(formulas)
        self.constraint_threshold = float(constraint_threshold)
        self.budget = int(budget)

        self._queried_set: set[int] = set()
        self._history: list[QueryResult] = []
        self._best_feasible = np.nan

    @property
    def n_candidates(self) -> int:
        return int(self._X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self._X.shape[1])

    @property
    def n_queried(self) -> int:
        return len(self._history)

    @property
    def remaining_budget(self) -> int:
        return self.budget - len(self._history)

    @property
    def queried_indices(self) -> list[int]:
        return [r.idx for r in self._history]

    @property
    def unqueried_indices(self) -> np.ndarray:
        return np.array(
            [i for i in range(self.n_candidates) if i not in self._queried_set],
            dtype=int,
        )

    @property
    def history(self) -> list[QueryResult]:
        return list(self._history)

    def get_features(self) -> np.ndarray:
        """Return a read-only copy of the input feature matrix X (no labels)."""
        return self._X.copy()

    def query(self, idx: int) -> QueryResult:
        """Reveal the target and constraint of a single unqueried candidate."""
        idx = int(idx)
        if idx < 0 or idx >= self.n_candidates:
            raise IndexError(f"Candidate index {idx} out of bounds [0, {self.n_candidates}).")
        if idx in self._queried_set:
            raise ValueError(f"Candidate {idx} has already been queried.")
        if self.n_queried >= self.budget:
            raise RuntimeError(f"Query budget ({self.budget}) exhausted.")

        y_val = float(self.__y_target[idx])
        c_val = float(self.__y_constraint[idx])
        feasible = bool(c_val >= self.constraint_threshold)

        if feasible and (np.isnan(self._best_feasible) or y_val > self._best_feasible):
            self._best_feasible = y_val

        res = QueryResult(
            step=self.n_queried + 1,
            idx=idx,
            formula=self._formulas[idx],
            target=y_val,
            constraint=c_val,
            feasible=feasible,
            best_feasible_so_far=float(self._best_feasible),
        )
        self._queried_set.add(idx)
        self._history.append(res)
        return res
