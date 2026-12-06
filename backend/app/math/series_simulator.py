from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.math.correlated_matchup import (
    COUNTING_AND_VOLUME_CATS,
    NINE_CAT_ORDER,
    RosterPlayerScheduleInput,
    _sample_roster_weekly_totals,
    _totals_to_9cat_matrix,
    build_correlation_matrix,
)


@dataclass(frozen=True)
class WeeklyMatchupSchedule:
    week_number: int
    team_a_players: list[RosterPlayerScheduleInput]
    team_b_players: list[RosterPlayerScheduleInput]
    matchup_label: str | None = None


@dataclass(frozen=True)
class WeekSeriesOutcome:
    week_number: int
    matchup_label: str | None
    team_a_win_prob: float
    team_b_win_prob: float
    tie_prob: float
    expected_cat_wins_a: float
    team_a_expected_gp: float
    team_b_expected_gp: float
    cumulative_majority_win_prob_a: float
    cumulative_sweep_prob_a: float
    expected_cumulative_series_wins_a: float


@dataclass(frozen=True)
class MultiWeekSeriesResult:
    weeks_count: int
    iterations: int
    team_a_series_win_prob: float
    team_b_series_win_prob: float
    series_tie_prob: float
    team_a_sweep_prob: float
    expected_team_a_series_wins: float
    expected_team_b_series_wins: float
    expected_series_ties: float
    weekly_outcomes: list[WeekSeriesOutcome]


def simulate_multi_week_series(
    schedule_weeks: list[WeeklyMatchupSchedule],
    iterations: int = 5_000,
    seed: int = 42,
    correlation_overrides: dict[tuple[str, str], float] | None = None,
) -> MultiWeekSeriesResult:
    if not schedule_weeks:
        raise ValueError("schedule_weeks must be non-empty")
    if iterations < 1:
        raise ValueError("iterations must be >= 1")

    rng = np.random.default_rng(seed)
    corr = build_correlation_matrix(COUNTING_AND_VOLUME_CATS, correlation_overrides)
    chol = np.linalg.cholesky(corr)

    num_weeks = len(schedule_weeks)
    series_wins_a = np.zeros(iterations, dtype=np.int32)
    series_wins_b = np.zeros(iterations, dtype=np.int32)
    series_ties = np.zeros(iterations, dtype=np.int32)

    weekly_outcomes: list[WeekSeriesOutcome] = []

    for week_idx, week in enumerate(schedule_weeks, start=1):
        if not week.team_a_players or not week.team_b_players:
            raise ValueError(
                f"Week {week.week_number} must include non-empty team_a_players and team_b_players"
            )

        totals_a, exp_gp_a = _sample_roster_weekly_totals(
            week.team_a_players, iterations, rng, chol
        )
        totals_b, exp_gp_b = _sample_roster_weekly_totals(
            week.team_b_players, iterations, rng, chol
        )

        cats_a = _totals_to_9cat_matrix(totals_a)
        cats_b = _totals_to_9cat_matrix(totals_b)

        cat_wins_a = np.zeros(iterations, dtype=np.int32)
        cat_losses_a = np.zeros(iterations, dtype=np.int32)

        for cat in NINE_CAT_ORDER:
            a_arr = cats_a[cat]
            b_arr = cats_b[cat]
            if cat == "to":
                a_better = a_arr < b_arr
                b_better = b_arr < a_arr
            else:
                a_better = a_arr > b_arr
                b_better = b_arr > a_arr
            cat_wins_a += a_better.astype(np.int32)
            cat_losses_a += b_better.astype(np.int32)

        week_win_a = cat_wins_a > cat_losses_a
        week_win_b = cat_losses_a > cat_wins_a
        week_tie = cat_wins_a == cat_losses_a

        series_wins_a += week_win_a.astype(np.int32)
        series_wins_b += week_win_b.astype(np.int32)
        series_ties += week_tie.astype(np.int32)

        majority_threshold = (week_idx / 2.0)
        cum_majority_a = float(np.mean(series_wins_a > majority_threshold))
        cum_sweep_a = float(np.mean(series_wins_a == week_idx))

        weekly_outcomes.append(
            WeekSeriesOutcome(
                week_number=week.week_number,
                matchup_label=week.matchup_label,
                team_a_win_prob=round(float(np.mean(week_win_a)), 6),
                team_b_win_prob=round(float(np.mean(week_win_b)), 6),
                tie_prob=round(float(np.mean(week_tie)), 6),
                expected_cat_wins_a=round(float(np.mean(cat_wins_a)), 6),
                team_a_expected_gp=round(exp_gp_a, 4),
                team_b_expected_gp=round(exp_gp_b, 4),
                cumulative_majority_win_prob_a=round(cum_majority_a, 6),
                cumulative_sweep_prob_a=round(cum_sweep_a, 6),
                expected_cumulative_series_wins_a=round(float(np.mean(series_wins_a)), 6),
            )
        )

    final_series_win_a = series_wins_a > series_wins_b
    final_series_win_b = series_wins_b > series_wins_a
    final_series_tie = series_wins_a == series_wins_b
    final_sweep_a = series_wins_a == num_weeks

    return MultiWeekSeriesResult(
        weeks_count=num_weeks,
        iterations=iterations,
        team_a_series_win_prob=round(float(np.mean(final_series_win_a)), 6),
        team_b_series_win_prob=round(float(np.mean(final_series_win_b)), 6),
        series_tie_prob=round(float(np.mean(final_series_tie)), 6),
        team_a_sweep_prob=round(float(np.mean(final_sweep_a)), 6),
        expected_team_a_series_wins=round(float(np.mean(series_wins_a)), 6),
        expected_team_b_series_wins=round(float(np.mean(series_wins_b)), 6),
        expected_series_ties=round(float(np.mean(series_ties)), 6),
        weekly_outcomes=weekly_outcomes,
    )
