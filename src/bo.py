"""Pool-based Constrained Bayesian Optimization engine (MSE49101).

Implements:
- In-loop StandardScaler (fit strictly on queried observations, zero leakage)
- Independent GP surrogates (Constant * Matern-5/2 + WhiteKernel) for target
  yield strength and ductility constraint (elongation)
- Acquisition functions: random, greedy_mean, ei (unconstrained),
  cei (EI * P(feasible)), and cucb (UCB * P(feasible))
"""

import warnings

import numpy as np
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

from src.oracle import HiddenLabelOracle, QueryResult


def select_initial_indices(
    n_candidates: int,
    n_init: int,
    seed: int,
    strategy: str = "random_shared",
) -> list[int]:
    """Select starting candidate indices using only pool size and seed (no labels)."""
    if strategy != "random_shared":
        raise ValueError(f"Unsupported init_strategy: {strategy}")
    rng = np.random.default_rng(seed)
    return [int(i) for i in rng.choice(n_candidates, size=n_init, replace=False)]


def fit_gp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
    n_restarts: int = 3,
) -> GaussianProcessRegressor:
    """Fit a Matérn-5/2 + WhiteKernel Gaussian Process by marginal log-likelihood."""
    kernel = (
        C(1.0, (1e-2, 1e2))
        * Matern(length_scale=1.0, length_scale_bounds=(1e-2, 1e2), nu=2.5)
        + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1e1))
    )
    gp = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=n_restarts,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit(X_train, y_train)
    return gp


def expected_improvement(
    mu: np.ndarray,
    sigma: np.ndarray,
    best_y: float,
    xi: float = 0.01,
) -> np.ndarray:
    """Compute Expected Improvement for maximization."""
    sigma_safe = np.maximum(sigma, 1e-12)
    imp = mu - best_y - xi
    z = imp / sigma_safe
    ei = imp * norm.cdf(z) + sigma_safe * norm.pdf(z)
    return np.where(sigma > 1e-12, np.maximum(ei, 0.0), 0.0)


def probability_of_feasibility(
    mu_c: np.ndarray,
    sigma_c: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Compute P(constraint >= threshold) under the constraint GP posterior."""
    sigma_safe = np.maximum(sigma_c, 1e-12)
    z = (mu_c - threshold) / sigma_safe
    return norm.cdf(z)


def score_pool(
    method: str,
    X_obs: np.ndarray,
    y_obs: np.ndarray,
    c_obs: np.ndarray,
    X_cand: np.ndarray,
    threshold: float,
    seed: int,
    ucb_beta: float = 2.0,
    n_restarts: int = 3,
) -> np.ndarray:
    """Score unqueried candidates using in-loop standardized GP surrogates."""
    # Fit feature scaler strictly on observed points only (no pool leakage)
    scaler = StandardScaler()
    X_obs_s = scaler.fit_transform(X_obs)
    X_cand_s = scaler.transform(X_cand)

    gp_y = fit_gp(X_obs_s, y_obs, seed=seed, n_restarts=n_restarts)
    mu_y, std_y = gp_y.predict(X_cand_s, return_std=True)

    if method == "ei":
        best_y = float(np.max(y_obs))
        return expected_improvement(mu_y, std_y, best_y=best_y, xi=0.01)

    # Constraint GP updated on ALL queried points (feasible + infeasible)
    gp_c = fit_gp(X_obs_s, c_obs, seed=seed + 10_000, n_restarts=n_restarts)
    mu_c, std_c = gp_c.predict(X_cand_s, return_std=True)
    p_feas = probability_of_feasibility(mu_c, std_c, threshold=threshold)

    feas_mask = c_obs >= threshold
    if not np.any(feas_mask):
        # No feasible steel found yet: prioritize maximizing feasibility probability
        return p_feas

    if method == "greedy_mean":
        # Shift predicted mean above minimum observed to keep product non-negative
        y_shift = mu_y - float(np.min(y_obs)) + 1.0
        return np.maximum(y_shift, 0.0) * p_feas

    if method == "cei":
        best_feas_y = float(np.max(y_obs[feas_mask]))
        ei = expected_improvement(mu_y, std_y, best_y=best_feas_y, xi=0.01)
        scores = ei * p_feas
        # If EI numerically vanishes everywhere, fall back to p_feas * shifted mean
        if float(np.max(scores)) <= 0.0:
            y_shift = np.maximum(mu_y - float(np.min(y_obs)) + 1.0, 0.0)
            return y_shift * p_feas
        return scores

    if method == "cucb":
        # Standardize UCB acquisition to target scale before multiplying by P(feasible)
        y_mean = float(np.mean(y_obs))
        y_std = float(np.std(y_obs))
        y_std = y_std if y_std > 1e-12 else 1.0
        z_ucb = (mu_y - y_mean) / y_std + ucb_beta * (std_y / y_std)
        # Shift to strictly positive so multiplying by p_feas preserves ordering
        shifted = z_ucb - float(np.min(z_ucb)) + 1e-6
        return shifted * p_feas

    raise ValueError(f"Unknown acquisition method: {method}")


def run_campaign(
    oracle: HiddenLabelOracle,
    method: str,
    n_init: int,
    seed: int,
    init_strategy: str = "random_shared",
    ucb_beta: float = 2.0,
    n_restarts: int = 3,
) -> list[QueryResult]:
    """Run one retrospective BO campaign interacting ONLY with HiddenLabelOracle."""
    X_all = oracle.get_features()
    init_indices = select_initial_indices(
        n_candidates=oracle.n_candidates,
        n_init=n_init,
        seed=seed,
        strategy=init_strategy,
    )

    for idx in init_indices:
        oracle.query(idx)

    rng = np.random.default_rng(seed + 100_000)
    step_counter = 0

    while oracle.remaining_budget > 0:
        step_counter += 1
        unqueried = oracle.unqueried_indices
        if len(unqueried) == 0:
            break

        if method == "random":
            next_idx = int(rng.choice(unqueried))
        else:
            hist = oracle.history
            obs_idx = [r.idx for r in hist]
            X_obs = X_all[obs_idx]
            y_obs = np.array([r.target for r in hist], dtype=float)
            c_obs = np.array([r.constraint for r in hist], dtype=float)
            X_cand = X_all[unqueried]

            scores = score_pool(
                method=method,
                X_obs=X_obs,
                y_obs=y_obs,
                c_obs=c_obs,
                X_cand=X_cand,
                threshold=oracle.constraint_threshold,
                seed=seed * 100 + step_counter,
                ucb_beta=ucb_beta,
                n_restarts=n_restarts,
            )
            best_pos = int(np.argmax(scores))
            next_idx = int(unqueried[best_pos])

        oracle.query(next_idx)

    return oracle.history
