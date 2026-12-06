from __future__ import annotations

from dataclasses import dataclass
from typing import Any


NINE_CAT_KEYS = ("pts", "reb", "ast", "stl", "blk", "tpm", "fg_pct", "ft_pct", "to")


@dataclass(frozen=True)
class MatchupAuditMetrics:
    run_id: int
    predicted_team_a_win_prob: float
    predicted_won_a: bool
    actual_won_a: bool
    winner_hit: bool
    brier_score: float
    predicted_expected_cat_wins_a: float
    actual_cat_wins_a: float
    cat_wins_abs_error: float
    category_brier_scores: dict[str, float] | None


def compute_matchup_audit_metrics(
    run_id: int,
    team_a_win_prob: float,
    expected_cat_wins_a: float,
    category_win_probs_a: dict[str, float] | None,
    actual_cat_wins_a: float,
    actual_won_a: bool,
    actual_category_outcomes_a: dict[str, float] | None = None,
) -> MatchupAuditMetrics:
    actual_binary = 1.0 if actual_won_a else 0.0
    predicted_won_a = team_a_win_prob >= 0.5
    winner_hit = predicted_won_a == actual_won_a
    brier_score = round((team_a_win_prob - actual_binary) ** 2, 6)
    cat_wins_abs_error = round(abs(expected_cat_wins_a - actual_cat_wins_a), 6)

    category_brier: dict[str, float] | None = None
    if category_win_probs_a and actual_category_outcomes_a:
        category_brier = {}
        for cat in NINE_CAT_KEYS:
            if cat in category_win_probs_a and cat in actual_category_outcomes_a:
                p_hat = float(category_win_probs_a[cat])
                y_act = float(actual_category_outcomes_a[cat])
                category_brier[cat] = round((p_hat - y_act) ** 2, 6)

    return MatchupAuditMetrics(
        run_id=run_id,
        predicted_team_a_win_prob=team_a_win_prob,
        predicted_won_a=predicted_won_a,
        actual_won_a=actual_won_a,
        winner_hit=winner_hit,
        brier_score=brier_score,
        predicted_expected_cat_wins_a=expected_cat_wins_a,
        actual_cat_wins_a=actual_cat_wins_a,
        cat_wins_abs_error=cat_wins_abs_error,
        category_brier_scores=category_brier,
    )


def summarize_audited_runs(audited_runs: list[dict[str, Any]]) -> dict[str, Any]:
    total_audited = len(audited_runs)
    if total_audited == 0:
        return {
            "audited_count": 0,
            "winner_accuracy": None,
            "mean_brier_score": None,
            "mean_cat_wins_abs_error": None,
            "mean_actual_cat_wins_a": None,
            "mean_predicted_cat_wins_a": None,
        }

    hits = 0
    brier_sum = 0.0
    cat_err_sum = 0.0
    actual_cat_sum = 0.0
    pred_cat_sum = 0.0

    for item in audited_runs:
        prob = float(item["team_a_win_prob"])
        actual_won = bool(item["actual_won_a"])
        pred_cat = float(item["expected_cat_wins_a"])
        actual_cat = float(item["actual_cat_wins_a"])

        if (prob >= 0.5) == actual_won:
            hits += 1
        brier_sum += (prob - (1.0 if actual_won else 0.0)) ** 2
        cat_err_sum += abs(pred_cat - actual_cat)
        actual_cat_sum += actual_cat
        pred_cat_sum += pred_cat

    return {
        "audited_count": total_audited,
        "winner_accuracy": round(hits / total_audited, 6),
        "mean_brier_score": round(brier_sum / total_audited, 6),
        "mean_cat_wins_abs_error": round(cat_err_sum / total_audited, 6),
        "mean_actual_cat_wins_a": round(actual_cat_sum / total_audited, 6),
        "mean_predicted_cat_wins_a": round(pred_cat_sum / total_audited, 6),
    }
