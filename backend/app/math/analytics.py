from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import numpy as np
import polars as pl


COUNTING_CATS = ("pts", "reb", "ast", "stl", "blk", "tpm", "to")
POSITIVE_COUNTING_CATS = ("pts", "reb", "ast", "stl", "blk", "tpm")
ALL_NINE_CATS = ("pts", "reb", "ast", "stl", "blk", "tpm", "fg_pct", "ft_pct", "to")
STAT_KEYS = ("pts", "reb", "ast", "stl", "blk", "tpm", "fgm", "fga", "ftm", "fta", "to")


@dataclass(frozen=True)
class MatchupSimulationResult:
    iterations: int
    team_a_win_prob: float
    team_b_win_prob: float
    tie_prob: float
    expected_cat_wins_a: float
    expected_cat_losses_a: float
    expected_cat_ties: float
    category_win_probs_a: dict[str, float]


@dataclass(frozen=True)
class SwapImpactResult:
    added_player_ids: list[int]
    dropped_player_ids: list[int]
    punted_categories: list[str]
    total_z_delta: float
    punt_z_delta: float
    category_z_deltas: dict[str, float]
    pre_swap_win_prob: float | None = None
    post_swap_win_prob: float | None = None
    win_prob_delta: float | None = None
    expected_cat_wins_delta: float | None = None


def _normalize_punt_cats(punt_cats: Iterable[str] | None) -> set[str]:
    if not punt_cats:
        return set()
    normalized = {c.strip().lower() for c in punt_cats}
    invalid = normalized - set(ALL_NINE_CATS)
    if invalid:
        raise ValueError(f"Unknown categories in punt_cats: {sorted(invalid)}")
    return normalized


def compute_volume_weighted_zscores(
    player_stats: pl.DataFrame,
    punt_cats: Iterable[str] | None = None,
) -> pl.DataFrame:
    """
    Computes 9-category Z-scores with volume weighting for FG% and FT%,
    plus a punt-adjusted Z-score sum (`punt_total_z`) excluding `punt_cats`.

    Expected columns in `player_stats`:
      - player_id, name
      - pts, reb, ast, stl, blk, tpm, to (per-game means)
      - fgm, fga, ftm, fta (per-game means)
    """
    punted = _normalize_punt_cats(punt_cats)
    if player_stats.height == 0:
        return player_stats

    df = player_stats.with_columns(
        pl.when(pl.col("fga") > 0)
        .then(pl.col("fgm") / pl.col("fga"))
        .otherwise(0.0)
        .alias("fg_pct"),
        pl.when(pl.col("fta") > 0)
        .then(pl.col("ftm") / pl.col("fta"))
        .otherwise(0.0)
        .alias("ft_pct"),
    )

    mean_fga = float(df["fga"].mean() or 0.0)
    mean_fta = float(df["fta"].mean() or 0.0)
    league_fg_pct = (
        float(df["fgm"].sum()) / float(df["fga"].sum())
        if float(df["fga"].sum() or 0.0) > 0
        else 0.0
    )
    league_ft_pct = (
        float(df["ftm"].sum()) / float(df["fta"].sum())
        if float(df["fta"].sum() or 0.0) > 0
        else 0.0
    )

    df = df.with_columns(
        ((pl.col("fg_pct") - league_fg_pct) * (pl.col("fga") / max(mean_fga, 1e-9))).alias("fg_impact"),
        ((pl.col("ft_pct") - league_ft_pct) * (pl.col("fta") / max(mean_fta, 1e-9))).alias("ft_impact"),
    )

    z_exprs: list[pl.Expr] = []
    for cat in (*POSITIVE_COUNTING_CATS, "fg_impact", "ft_impact"):
        mu = float(df[cat].mean() or 0.0)
        sigma = float(df[cat].std(ddof=1) or 0.0)
        z_name = (
            f"z_{'fg_pct' if cat == 'fg_impact' else 'ft_pct' if cat == 'ft_impact' else cat}"
        )
        if sigma > 1e-9:
            z_exprs.append(((pl.col(cat) - mu) / sigma).alias(z_name))
        else:
            z_exprs.append(pl.lit(0.0).alias(z_name))

    to_mu = float(df["to"].mean() or 0.0)
    to_sigma = float(df[ "to"].std(ddof=1) or 0.0)
    if to_sigma > 1e-9:
        z_exprs.append((-(pl.col("to") - to_mu) / to_sigma).alias("z_to"))
    else:
        z_exprs.append(pl.lit(0.0).alias("z_to"))

    df = df.with_columns(*z_exprs)

    all_z_cols = [f"z_{c}" for c in ALL_NINE_CATS]
    active_z_cols = [f"z_{c}" for c in ALL_NINE_CATS if c not in punted]

    punt_expr = (
        pl.sum_horizontal([pl.col(c) for c in active_z_cols]).alias("punt_total_z")
        if active_z_cols
        else pl.lit(0.0).alias("punt_total_z")
    )

    return df.with_columns(
        pl.sum_horizontal([pl.col(c) for c in all_z_cols]).alias("total_z"),
        punt_expr,
    )


def simulate_weekly_matchup(
    team_a_per_game_means: dict[str, float],
    team_a_per_game_stds: dict[str, float],
    team_a_games_played: int,
    team_b_per_game_means: dict[str, float],
    team_b_per_game_stds: dict[str, float],
    team_b_games_played: int,
    iterations: int = 10_000,
    seed: int = 42,
) -> MatchupSimulationResult:
    """
    Runs a Monte Carlo simulation of a weekly H2H 9-category matchup.
    """
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    if team_a_games_played < 0 or team_b_games_played < 0:
        raise ValueError("games played must be non-negative")

    rng = np.random.default_rng(seed)

    def sample_team_weekly(
        means: dict[str, float],
        stds: dict[str, float],
        gp: int,
    ) -> dict[str, np.ndarray]:
        totals: dict[str, np.ndarray] = {}
        for k in STAT_KEYS:
            m = float(means.get(k, 0.0))
            s = max(float(stds.get(k, 0.0)), 0.0)
            draws = rng.normal(
                loc=gp * m,
                scale=np.sqrt(gp) * s if gp > 0 else 0.0,
                size=iterations,
            )
            totals[k] = np.maximum(draws, 0.0)

        totals["fg_pct"] = np.where(
            totals["fga"] > 1e-9,
            totals["fgm"] / np.maximum(totals["fga"], 1e-9),
            0.0,
        )
        totals["ft_pct"] = np.where(
            totals["fta"] > 1e-9,
            totals["ftm"] / np.maximum(totals["fta"], 1e-9),
            0.0,
        )
        return totals

    sim_a = sample_team_weekly(team_a_per_game_means, team_a_per_game_stds, team_a_games_played)
    sim_b = sample_team_weekly(team_b_per_game_means, team_b_per_game_stds, team_b_games_played)

    a_wins = np.zeros(iterations, dtype=np.int32)
    b_wins = np.zeros(iterations, dtype=np.int32)
    ties = np.zeros(iterations, dtype=np.int32)
    cat_win_probs_a: dict[str, float] = {}

    for cat in ALL_NINE_CATS:
        val_a = sim_a[cat]
        val_b = sim_b[cat]
        if cat == "to":
            a_won = val_a < val_b
            b_won = val_b < val_a
        else:
            a_won = val_a > val_b
            b_won = val_b > val_a

        is_tie = (~a_won) & (~b_won)
        a_wins += a_won.astype(np.int32)
        b_wins += b_won.astype(np.int32)
        ties += is_tie.astype(np.int32)
        cat_win_probs_a[cat] = float(np.mean(a_won))

    return MatchupSimulationResult(
        iterations=iterations,
        team_a_win_prob=float(np.mean(a_wins > b_wins)),
        team_b_win_prob=float(np.mean(b_wins > a_wins)),
        tie_prob=float(np.mean(a_wins == b_wins)),
        expected_cat_wins_a=float(np.mean(a_wins)),
        expected_cat_losses_a=float(np.mean(b_wins)),
        expected_cat_ties=float(np.mean(ties)),
        category_win_probs_a=cat_win_probs_a,
    )


def score_player_swap(
    player_pool_stats: pl.DataFrame,
    roster_player_ids: list[int],
    drop_player_ids: list[int],
    add_player_ids: list[int],
    punt_cats: Iterable[str] | None = None,
    team_games_played: int = 35,
    opponent_per_game_means: dict[str, float] | None = None,
    opponent_per_game_stds: dict[str, float] | None = None,
    opponent_games_played: int = 35,
    iterations: int = 5_000,
    seed: int = 42,
) -> SwapImpactResult:
    """
    Evaluates swapping `drop_player_ids` out of `roster_player_ids` for `add_player_ids`.
    Computes category Z-score deltas (with optional punts) and optional Monte Carlo
    matchup win-probability impact against an opponent.
    """
    punted = _normalize_punt_cats(punt_cats)
    scored = compute_volume_weighted_zscores(player_pool_stats, punt_cats=punted)
    rows_by_id = {int(r["player_id"]): r for r in scored.iter_rows(named=True)}

    missing = [
        pid for pid in (*roster_player_ids, *drop_player_ids, *add_player_ids)
        if int(pid) not in rows_by_id
    ]
    if missing:
        raise ValueError(f"Player IDs not found in player_pool_stats: {missing}")

    drop_set = {int(pid) for pid in drop_player_ids}
    if not drop_set.issubset({int(pid) for pid in roster_player_ids}):
        raise ValueError("All drop_player_ids must be present in roster_player_ids")

    pre_ids = [int(pid) for pid in roster_player_ids]
    post_ids = [pid for pid in pre_ids if pid not in drop_set] + [int(pid) for pid in add_player_ids]

    def sum_z(ids: list[int]) -> dict[str, float]:
        totals = {cat: 0.0 for cat in ALL_NINE_CATS}
        for pid in ids:
            row = rows_by_id[pid]
            for cat in ALL_NINE_CATS:
                totals[cat] += float(row[f"z_{cat}"])
        return totals

    pre_z = sum_z(pre_ids)
    post_z = sum_z(post_ids)

    cat_deltas = {cat: post_z[cat] - pre_z[cat] for cat in ALL_NINE_CATS}
    total_z_delta = sum(cat_deltas.values())
    punt_z_delta = sum(val for cat, val in cat_deltas.items() if cat not in punted)

    pre_win_prob: float | None = None
    post_win_prob: float | None = None
    win_prob_delta: float | None = None
    expected_cat_wins_delta: float | None = None

    if opponent_per_game_means is not None and opponent_per_game_stds is not None:
        def team_projections(ids: list[int]) -> tuple[dict[str, float], dict[str, float]]:
            means = {k: 0.0 for k in STAT_KEYS}
            stds_sq = {k: 0.0 for k in STAT_KEYS}
            for pid in ids:
                row = rows_by_id[pid]
                for k in STAT_KEYS:
                    means[k] += float(row.get(k, 0.0) or 0.0)
                    std_val = float(row.get(f"std_{k}", 0.0) or 0.0)
                    stds_sq[k] += std_val * std_val
            return means, {k: float(np.sqrt(stds_sq[k])) for k in STAT_KEYS}

        pre_means, pre_stds = team_projections(pre_ids)
        post_means, post_stds = team_projections(post_ids)

        pre_sim = simulate_weekly_matchup(
            pre_means, pre_stds, team_games_played,
            opponent_per_game_means, opponent_per_game_stds, opponent_games_played,
            iterations=iterations, seed=seed,
        )
        post_sim = simulate_weekly_matchup(
            post_means, post_stds, team_games_played,
            opponent_per_game_means, opponent_per_game_stds, opponent_games_played,
            iterations=iterations, seed=seed,
        )
        pre_win_prob = pre_sim.team_a_win_prob
        post_win_prob = post_sim.team_a_win_prob
        win_prob_delta = post_win_prob - pre_win_prob
        expected_cat_wins_delta = post_sim.expected_cat_wins_a - pre_sim.expected_cat_wins_a

    return SwapImpactResult(
        added_player_ids=[int(pid) for pid in add_player_ids],
        dropped_player_ids=[int(pid) for pid in drop_player_ids],
        punted_categories=sorted(punted),
        total_z_delta=total_z_delta,
        punt_z_delta=punt_z_delta,
        category_z_deltas=cat_deltas,
        pre_swap_win_prob=pre_win_prob,
        post_swap_win_prob=post_win_prob,
        win_prob_delta=win_prob_delta,
        expected_cat_wins_delta=expected_cat_wins_delta,
    )
