from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import polars as pl

from app.math.analytics import SwapImpactResult, score_player_swap
from app.math.correlated_matchup import (
    COUNTING_AND_VOLUME_CATS,
    RosterPlayerScheduleInput,
    simulate_correlated_gp_matchup,
)


@dataclass(frozen=True)
class WaiverCandidateRecommendation:
    rank: int
    add_player_id: int
    add_player_name: str
    drop_player_id: int
    drop_player_name: str
    score: float
    swap: SwapImpactResult
    correlated_win_prob_before: float | None = None
    correlated_win_prob_after: float | None = None
    correlated_win_prob_delta: float | None = None
    correlated_expected_cat_wins_delta: float | None = None
    projected_team_gp_after: float | None = None


def _row_to_schedule_player(
    row: dict,
    scheduled_games: int,
    play_prob: float,
) -> RosterPlayerScheduleInput:
    means = {cat: float(row.get(cat, 0.0) or 0.0) for cat in COUNTING_AND_VOLUME_CATS}
    stds = {
        cat: float(row.get(f"std_{cat}", 0.0) or 0.0) for cat in COUNTING_AND_VOLUME_CATS
    }
    return RosterPlayerScheduleInput(
        player_id=int(row["player_id"]),
        name=str(row["name"]),
        scheduled_games=scheduled_games,
        play_prob=play_prob,
        means=means,
        stds=stds,
    )


def rank_waiver_adds(
    player_pool_stats: pl.DataFrame,
    roster_player_ids: list[int],
    free_agent_player_ids: list[int],
    allowed_drop_player_ids: list[int] | None = None,
    punt_cats: Iterable[str] | None = None,
    top_n: int = 5,
    team_games_played: int = 35,
    opponent_per_game_means: dict[str, float] | None = None,
    opponent_per_game_stds: dict[str, float] | None = None,
    opponent_games_played: int = 35,
    player_scheduled_games: dict[int, int] | None = None,
    player_play_probs: dict[int, float] | None = None,
    default_scheduled_games: int = 3,
    default_play_prob: float = 1.0,
    opponent_players: list[RosterPlayerScheduleInput] | None = None,
    correlation_overrides: dict[tuple[str, str], float] | None = None,
    use_correlated_gp: bool = True,
    iterations: int = 3_000,
    seed: int = 42,
) -> list[WaiverCandidateRecommendation]:
    """
    Evaluates (add_fa, drop_roster_player) pairs and returns the top `top_n`
    waiver moves. When `use_correlated_gp` is enabled and either `opponent_players`
    or `opponent_per_game_means` is provided, candidates are scored by weekly
    win probability delta from `simulate_correlated_gp_matchup` using per-player
    scheduled GP and availability probabilities.
    """
    if top_n < 1:
        raise ValueError("top_n must be >= 1")

    rows_by_id = {
        int(row["player_id"]): row for row in player_pool_stats.iter_rows(named=True)
    }
    roster_set = {int(pid) for pid in roster_player_ids}
    fa_ids = [int(pid) for pid in free_agent_player_ids if int(pid) not in roster_set]

    drop_candidates = (
        [int(pid) for pid in allowed_drop_player_ids if int(pid) in roster_set]
        if allowed_drop_player_ids is not None
        else [int(pid) for pid in roster_player_ids]
    )
    if not drop_candidates:
        raise ValueError("No valid droppable players found in roster_player_ids")

    gp_map = {int(k): int(v) for k, v in (player_scheduled_games or {}).items()}
    prob_map = {int(k): float(v) for k, v in (player_play_probs or {}).items()}

    resolved_opp_players: list[RosterPlayerScheduleInput] | None = None
    if use_correlated_gp:
        if opponent_players:
            resolved_opp_players = list(opponent_players)
        elif opponent_per_game_means is not None:
            opp_gp = max(1, int(opponent_games_played))
            # Distribute team GP evenly across a standard 10-man active slot proxy
            per_slot_gp = max(1, round(opp_gp / 10))
            resolved_opp_players = [
                RosterPlayerScheduleInput(
                    player_id=900_000 + idx,
                    name=f"OppSlot_{idx + 1}",
                    scheduled_games=per_slot_gp,
                    play_prob=1.0,
                    means=dict(opponent_per_game_means),
                    stds=dict(opponent_per_game_stds or {}),
                )
                for idx in range(10)
            ]

    base_roster_sched: list[RosterPlayerScheduleInput] | None = None
    base_sim = None
    if resolved_opp_players is not None:
        base_roster_sched = [
            _row_to_schedule_player(
                rows_by_id[pid],
                scheduled_games=gp_map.get(pid, default_scheduled_games),
                play_prob=prob_map.get(pid, default_play_prob),
            )
            for pid in roster_player_ids
            if pid in rows_by_id
        ]
        base_sim = simulate_correlated_gp_matchup(
            team_a_players=base_roster_sched,
            team_b_players=resolved_opp_players,
            iterations=iterations,
            seed=seed,
            correlation_overrides=correlation_overrides,
        )

    punted_set = {c.strip().lower() for c in (punt_cats or [])}
    candidates: list[WaiverCandidateRecommendation] = []

    for fa_id in fa_ids:
        if fa_id not in rows_by_id:
            continue
        for drop_id in drop_candidates:
            if drop_id not in rows_by_id:
                continue

            swap = score_player_swap(
                player_pool_stats=player_pool_stats,
                roster_player_ids=roster_player_ids,
                drop_player_ids=[drop_id],
                add_player_ids=[fa_id],
                punt_cats=punt_cats,
                team_games_played=team_games_played,
                opponent_per_game_means=opponent_per_game_means,
                opponent_per_game_stds=opponent_per_game_stds,
                opponent_games_played=opponent_games_played,
                iterations=iterations,
                seed=seed,
            )

            corr_before: float | None = None
            corr_after: float | None = None
            corr_win_delta: float | None = None
            corr_cat_delta: float | None = None
            proj_gp_after: float | None = None

            if resolved_opp_players is not None and base_sim is not None and base_roster_sched is not None:
                swapped_roster = [
                    _row_to_schedule_player(
                        rows_by_id[fa_id],
                        scheduled_games=gp_map.get(fa_id, default_scheduled_games),
                        play_prob=prob_map.get(fa_id, default_play_prob),
                    )
                    if p.player_id == drop_id
                    else p
                    for p in base_roster_sched
                ]
                after_sim = simulate_correlated_gp_matchup(
                    team_a_players=swapped_roster,
                    team_b_players=resolved_opp_players,
                    iterations=iterations,
                    seed=seed,
                    correlation_overrides=correlation_overrides,
                )
                corr_before = base_sim.team_a_win_prob
                corr_after = after_sim.team_a_win_prob
                corr_win_delta = round(corr_after - corr_before, 6)
                corr_cat_delta = round(
                    after_sim.expected_cat_wins_a - base_sim.expected_cat_wins_a, 6
                )
                proj_gp_after = after_sim.team_a_expected_gp
                primary_score = corr_win_delta
            elif swap.win_prob_delta is not None:
                primary_score = swap.win_prob_delta
            elif punted_set:
                primary_score = swap.punt_z_delta
            else:
                primary_score = swap.total_z_delta

            candidates.append(
                WaiverCandidateRecommendation(
                    rank=0,
                    add_player_id=fa_id,
                    add_player_name=str(rows_by_id[fa_id]["name"]),
                    drop_player_id=drop_id,
                    drop_player_name=str(rows_by_id[drop_id]["name"]),
                    score=primary_score,
                    swap=swap,
                    correlated_win_prob_before=corr_before,
                    correlated_win_prob_after=corr_after,
                    correlated_win_prob_delta=corr_win_delta,
                    correlated_expected_cat_wins_delta=corr_cat_delta,
                    projected_team_gp_after=proj_gp_after,
                )
            )

    candidates.sort(
        key=lambda c: (
            c.score,
            c.correlated_expected_cat_wins_delta
            if c.correlated_expected_cat_wins_delta is not None
            else (c.swap.punt_z_delta if punted_set else c.swap.total_z_delta),
            c.swap.total_z_delta,
        ),
        reverse=True,
    )

    ranked: list[WaiverCandidateRecommendation] = []
    for idx, item in enumerate(candidates[:top_n], start=1):
        ranked.append(
            WaiverCandidateRecommendation(
                rank=idx,
                add_player_id=item.add_player_id,
                add_player_name=item.add_player_name,
                drop_player_id=item.drop_player_id,
                drop_player_name=item.drop_player_name,
                score=item.score,
                swap=item.swap,
                correlated_win_prob_before=item.correlated_win_prob_before,
                correlated_win_prob_after=item.correlated_win_prob_after,
                correlated_win_prob_delta=item.correlated_win_prob_delta,
                correlated_expected_cat_wins_delta=item.correlated_expected_cat_wins_delta,
                projected_team_gp_after=item.projected_team_gp_after,
            )
        )
    return ranked
