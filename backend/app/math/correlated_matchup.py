from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


COUNTING_AND_VOLUME_CATS: tuple[str, ...] = (
    "pts",
    "reb",
    "ast",
    "stl",
    "blk",
    "tpm",
    "fgm",
    "fga",
    "ftm",
    "fta",
    "to",
)

NINE_CAT_ORDER: tuple[str, ...] = (
    "pts",
    "reb",
    "ast",
    "stl",
    "blk",
    "tpm",
    "fg_pct",
    "ft_pct",
    "to",
)

DEFAULT_STAT_CORRELATIONS: dict[tuple[str, str], float] = {
    ("pts", "fgm"): 0.85,
    ("pts", "fga"): 0.78,
    ("pts", "ftm"): 0.65,
    ("pts", "fta"): 0.62,
    ("pts", "tpm"): 0.55,
    ("fgm", "fga"): 0.88,
    ("ftm", "fta"): 0.90,
    ("ast", "to"): 0.45,
    ("ast", "tpm"): 0.30,
    ("reb", "blk"): 0.35,
    ("reb", "fgm"): 0.30,
    ("stl", "ast"): 0.25,
    ("to", "fga"): 0.35,
}


@dataclass(frozen=True)
class RosterPlayerScheduleInput:
    player_id: int
    name: str
    scheduled_games: int = 3
    play_prob: float = 1.0
    means: dict[str, float] | None = None
    stds: dict[str, float] | None = None


@dataclass(frozen=True)
class CorrelatedMatchupResult:
    iterations: int
    team_a_win_prob: float
    team_b_win_prob: float
    tie_prob: float
    expected_cat_wins_a: float
    expected_cat_losses_a: float
    expected_cat_ties: float
    category_win_probs_a: dict[str, float]
    team_a_expected_gp: float
    team_b_expected_gp: float
    team_a_projected_totals: dict[str, float]
    team_b_projected_totals: dict[str, float]


def build_correlation_matrix(
    categories: tuple[str, ...] = COUNTING_AND_VOLUME_CATS,
    pairwise_overrides: dict[tuple[str, str], float] | None = None,
) -> np.ndarray:
    n = len(categories)
    idx = {cat: i for i, cat in enumerate(categories)}
    corr = np.eye(n, dtype=np.float64)

    pairs = dict(DEFAULT_STAT_CORRELATIONS)
    if pairwise_overrides:
        for (a, b), rho in pairwise_overrides.items():
            pairs[(a.lower(), b.lower())] = float(rho)

    for (a, b), rho in pairs.items():
        if a in idx and b in idx and a != b:
            i, j = idx[a], idx[b]
            clamped = max(-0.95, min(0.95, float(rho)))
            corr[i, j] = clamped
            corr[j, i] = clamped

    # Project onto nearest positive-definite correlation matrix if needed
    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 1e-4)
    pd_corr = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(pd_corr))
    pd_corr = pd_corr / np.outer(d, d)
    np.fill_diagonal(pd_corr, 1.0)
    return pd_corr


def _sample_roster_weekly_totals(
    players: list[RosterPlayerScheduleInput],
    iterations: int,
    rng: np.random.Generator,
    chol: np.ndarray,
) -> tuple[dict[str, np.ndarray], float]:
    n_cats = len(COUNTING_AND_VOLUME_CATS)
    team_totals = {
        cat: np.zeros(iterations, dtype=np.float64) for cat in COUNTING_AND_VOLUME_CATS
    }
    expected_gp = 0.0

    for player in players:
        gp_sched = max(0, int(player.scheduled_games))
        p_play = max(0.0, min(1.0, float(player.play_prob)))
        expected_gp += gp_sched * p_play

        # Sample active games played per simulation iteration: (iterations,)
        active_gp = rng.binomial(n=gp_sched, p=p_play, size=iterations).astype(np.float64)

        p_means = {k.lower(): float(v) for k, v in (player.means or {}).items()}
        p_stds = {k.lower(): float(v) for k, v in (player.stds or {}).items()}

        means_vec = np.array(
            [p_means.get(cat, 0.0) for cat in COUNTING_AND_VOLUME_CATS], dtype=np.float64
        )
        stds_vec = np.array(
            [max(0.0, p_stds.get(cat, 0.0)) for cat in COUNTING_AND_VOLUME_CATS],
            dtype=np.float64,
        )

        # Correlated standard normal draws: (iterations, n_cats)
        z = rng.standard_normal(size=(iterations, n_cats))
        correlated_z = z @ chol.T

        # Scale per-game stat variability by sqrt(active_gp) so multi-game variance accumulates realistically
        gp_scale = np.sqrt(np.maximum(active_gp, 0.0))[:, None]
        player_draws = active_gp[:, None] * means_vec[None, :] + gp_scale * (
            correlated_z * stds_vec[None, :]
        )

        # Clamp non-negative counting stats
        player_draws = np.maximum(player_draws, 0.0)

        for col_idx, cat in enumerate(COUNTING_AND_VOLUME_CATS):
            team_totals[cat] += player_draws[:, col_idx]

    return team_totals, expected_gp


def _totals_to_9cat_matrix(totals: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    fg_pct = np.where(
        totals["fga"] > 1e-9,
        totals["fgm"] / np.maximum(totals["fga"], 1e-9),
        0.0,
    )
    ft_pct = np.where(
        totals["fta"] > 1e-9,
        totals["ftm"] / np.maximum(totals["fta"], 1e-9),
        0.0,
    )
    return {
        "pts": totals["pts"],
        "reb": totals["reb"],
        "ast": totals["ast"],
        "stl": totals["stl"],
        "blk": totals["blk"],
        "tpm": totals["tpm"],
        "fg_pct": fg_pct,
        "ft_pct": ft_pct,
        "to": totals["to"],
    }


def simulate_correlated_gp_matchup(
    team_a_players: list[RosterPlayerScheduleInput],
    team_b_players: list[RosterPlayerScheduleInput],
    iterations: int = 5_000,
    seed: int = 42,
    correlation_overrides: dict[tuple[str, str], float] | None = None,
) -> CorrelatedMatchupResult:
    if not team_a_players or not team_b_players:
        raise ValueError("Both team_a_players and team_b_players must be non-empty")
    if iterations < 1:
        raise ValueError("iterations must be >= 1")

    rng = np.random.default_rng(seed)
    corr = build_correlation_matrix(COUNTING_AND_VOLUME_CATS, correlation_overrides)
    chol = np.linalg.cholesky(corr)

    totals_a, exp_gp_a = _sample_roster_weekly_totals(team_a_players, iterations, rng, chol)
    totals_b, exp_gp_b = _sample_roster_weekly_totals(team_b_players, iterations, rng, chol)

    cats_a = _totals_to_9cat_matrix(totals_a)
    cats_b = _totals_to_9cat_matrix(totals_b)

    wins_a = np.zeros(iterations, dtype=np.int32)
    losses_a = np.zeros(iterations, dtype=np.int32)
    ties = np.zeros(iterations, dtype=np.int32)
    cat_win_probs: dict[str, float] = {}

    for cat in NINE_CAT_ORDER:
        a_arr = cats_a[cat]
        b_arr = cats_b[cat]
        if cat == "to":
            a_better = a_arr < b_arr
            b_better = b_arr < a_arr
        else:
            a_better = a_arr > b_arr
            b_better = b_arr > a_arr

        equal = (~a_better) & (~b_better)
        wins_a += a_better.astype(np.int32)
        losses_a += b_better.astype(np.int32)
        ties += equal.astype(np.int32)
        cat_win_probs[cat] = round(float(np.mean(a_better)), 6)

    matchup_wins_a = wins_a > losses_a
    matchup_wins_b = losses_a > wins_a
    matchup_ties = wins_a == losses_a

    proj_a = {cat: round(float(np.mean(arr)), 4) for cat, arr in cats_a.items()}
    proj_b = {cat: round(float(np.mean(arr)), 4) for cat, arr in cats_b.items()}

    return CorrelatedMatchupResult(
        iterations=iterations,
        team_a_win_prob=round(float(np.mean(matchup_wins_a)), 6),
        team_b_win_prob=round(float(np.mean(matchup_wins_b)), 6),
        tie_prob=round(float(np.mean(matchup_ties)), 6),
        expected_cat_wins_a=round(float(np.mean(wins_a)), 6),
        expected_cat_losses_a=round(float(np.mean(losses_a)), 6),
        expected_cat_ties=round(float(np.mean(ties)), 6),
        category_win_probs_a=cat_win_probs,
        team_a_expected_gp=round(exp_gp_a, 4),
        team_b_expected_gp=round(exp_gp_b, 4),
        team_a_projected_totals=proj_a,
        team_b_projected_totals=proj_b,
    )
