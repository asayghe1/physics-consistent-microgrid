"""Scenario tree reduction by Wasserstein distance.

The Temporal Fusion Transformer produces quantile forecasts; we sample
scenarios by inverse-CDF interpolation and then reduce them to a small
number `N_s` (typically 20) via greedy Wasserstein-distance reduction.

Reference: Heitsch & Römisch (2003), "Scenario reduction algorithms in
stochastic programming," Computational Optimization and Applications.
"""

from __future__ import annotations

import numpy as np


def wasserstein_scenario_reduction(
    samples: np.ndarray,
    n_target: int,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy fast-forward selection (Heitsch-Römisch Algorithm 2).

    Parameters
    ----------
    samples : np.ndarray of shape (N, T) or (N, T, D)
        N candidate scenarios over a horizon T (with optional feature dim D).
    n_target : int
        Number of scenarios to retain.
    weights : np.ndarray of shape (N,), optional
        Initial probability weights; defaults to uniform.

    Returns
    -------
    selected_samples : np.ndarray of shape (n_target, ...)
    selected_weights : np.ndarray of shape (n_target,)
    """
    N = samples.shape[0]
    if weights is None:
        weights = np.ones(N) / N
    else:
        weights = weights / weights.sum()

    if n_target >= N:
        return samples.copy(), weights.copy()

    # Pairwise distances (Euclidean, summed over horizon and features)
    flat = samples.reshape(N, -1)
    diff = flat[:, None, :] - flat[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)

    selected = []
    available = list(range(N))

    # Greedy: pick scenario minimizing weighted distance to remaining mass
    for _ in range(n_target):
        best_idx, best_score = None, np.inf
        for i in available:
            others = [j for j in available if j != i]
            if not others:
                score = 0.0
            else:
                # Each remaining scenario's mass goes to its nearest selected one
                score = float(np.sum(weights[others] * np.min(dist[others][:, [i]], axis=1)))
            if score < best_score:
                best_score, best_idx = score, i
        assert best_idx is not None
        selected.append(best_idx)
        available.remove(best_idx)

    selected = np.array(selected)
    # Redistribute mass: each unselected scenario contributes to its nearest selected
    selected_weights = weights[selected].copy()
    for j in range(N):
        if j in selected:
            continue
        nearest = selected[np.argmin(dist[j, selected])]
        selected_weights[np.where(selected == nearest)[0][0]] += weights[j]

    selected_weights = selected_weights / selected_weights.sum()
    return samples[selected], selected_weights
