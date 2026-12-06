from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
import polars as pl
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import MatchupSimulationRun, SeriesSimulationRun, PlayerProjectionRun, SwapEvaluationRun
from app.db.session import get_db_session
from app.math.analytics import (
    ALL_NINE_CATS,
    compute_volume_weighted_zscores,
    score_player_swap,
    simulate_weekly_matchup,
)


router = APIRouter(prefix="/api/v1/analytics", tags=["analytics"])


class PlayerStatInput(BaseModel):
    player_id: int
    name: str
    pts: float = 0.0
    reb: float = 0.0
    ast: float = 0.0
    stl: float = 0.0
    blk: float = 0.0
    tpm: float = 0.0
    to: float = 0.0
    fgm: float = 0.0
    fga: float = 0.0
    ftm: float = 0.0
    fta: float = 0.0
    std_pts: float = 0.0
    std_reb: float = 0.0
    std_ast: float = 0.0
    std_stl: float = 0.0
    std_blk: float = 0.0
    std_tpm: float = 0.0
    std_to: float = 0.0
    std_fgm: float = 0.0
    std_fga: float = 0.0
    std_ftm: float = 0.0
    std_fta: float = 0.0


class RankingsRequest(BaseModel):
    players: list[PlayerStatInput] = Field(..., min_length=1)
    punt_cats: list[str] | None = None
    persist: bool = True


class TeamProjectionInput(BaseModel):
    means: dict[str, float]
    stds: dict[str, float]
    games_played: int = Field(default=35, ge=0)


class MatchupSimulationRequest(BaseModel):
    team_a: TeamProjectionInput
    team_b: TeamProjectionInput
    iterations: int = Field(default=10_000, ge=100, le=250_000)
    seed: int = 42
    matchup_label: str | None = None
    week_number: int | None = None
    persist: bool = True


class SwapEvaluationRequest(BaseModel):
    player_pool: list[PlayerStatInput] = Field(..., min_length=1)
    roster_player_ids: list[int] = Field(..., min_length=1)
    drop_player_ids: list[int] = Field(default_factory=list)
    add_player_ids: list[int] = Field(default_factory=list)
    punt_cats: list[str] | None = None
    team_games_played: int = Field(default=35, ge=0)
    opponent: TeamProjectionInput | None = None
    iterations: int = Field(default=5_000, ge=100, le=250_000)
    seed: int = 42
    persist: bool = True


@router.post("/rankings")
async def get_rankings(
    req: RankingsRequest,
    db: AsyncSession = Depends(get_db_session),
) -> dict:
    try:
        raw_players = [p.model_dump() for p in req.players]
        df = pl.DataFrame(raw_players)
        scored = compute_volume_weighted_zscores(df, punt_cats=req.punt_cats)
        sort_col = "punt_total_z" if req.punt_cats else "total_z"
        ranked = scored.sort(sort_col, descending=True)
        rows = ranked.to_dicts()

        if req.persist:
            punted_list = sorted({c.strip().lower() for c in (req.punt_cats or [])})
            for idx, r in enumerate(rows):
                db.add(
                    PlayerProjectionRun(
                        player_id=int(r["player_id"]),
                        player_name=str(r["name"]),
                        punt_cats=punted_list,
                        total_z=float(r["total_z"]),
                        punt_total_z=float(r["punt_total_z"]),
                        z_breakdown={cat: float(r[f"z_{cat}"]) for cat in ALL_NINE_CATS},
                        raw_stats=raw_players[idx],
                    )
                )
            await db.commit()

        return {"sorted_by": sort_col, "players": rows}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/matchup/simulate")
async def run_matchup_simulation(
    req: MatchupSimulationRequest,
    db: AsyncSession = Depends(get_db_session),
) -> dict:
    try:
        sim = simulate_weekly_matchup(
            team_a_per_game_means=req.team_a.means,
            team_a_per_game_stds=req.team_a.stds,
            team_a_games_played=req.team_a.games_played,
            team_b_per_game_means=req.team_b.means,
            team_b_per_game_stds=req.team_b.stds,
            team_b_games_played=req.team_b.games_played,
            iterations=req.iterations,
            seed=req.seed,
        )

        run_id: int | None = None
        if req.persist:
            record = MatchupSimulationRun(
                matchup_label=req.matchup_label,
                week_number=req.week_number,
                iterations=sim.iterations,
                seed=req.seed,
                team_a_gp=req.team_a.games_played,
                team_b_gp=req.team_b.games_played,
                team_a_win_prob=sim.team_a_win_prob,
                team_b_win_prob=sim.team_b_win_prob,
                tie_prob=sim.tie_prob,
                expected_cat_wins_a=sim.expected_cat_wins_a,
                expected_cat_losses_a=sim.expected_cat_losses_a,
                expected_cat_ties=sim.expected_cat_ties,
                category_win_probs_a=sim.category_win_probs_a,
                inputs_payload={
                    "team_a": req.team_a.model_dump(),
                    "team_b": req.team_b.model_dump(),
                },
            )
            db.add(record)
            await db.commit()
            await db.refresh(record)
            run_id = record.id

        return {
            "run_id": run_id,
            "iterations": sim.iterations,
            "team_a_win_prob": sim.team_a_win_prob,
            "team_b_win_prob": sim.team_b_win_prob,
            "tie_prob": sim.tie_prob,
            "expected_cat_wins_a": sim.expected_cat_wins_a,
            "expected_cat_losses_a": sim.expected_cat_losses_a,
            "expected_cat_ties": sim.expected_cat_ties,
            "category_win_probs_a": sim.category_win_probs_a,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/matchup/runs")
async def list_matchup_runs(
    limit: int = Query(default=20, ge=1, le=200),
    db: AsyncSession = Depends(get_db_session),
) -> dict:
    stmt = (
        select(MatchupSimulationRun)
        .order_by(MatchupSimulationRun.id.desc())
        .limit(limit)
    )
    runs = (await db.execute(stmt)).scalars().all()
    return {
        "count": len(runs),
        "runs": [
            {
                "id": r.id,
                "created_at": r.created_at.isoformat(),
                "matchup_label": r.matchup_label,
                "week_number": r.week_number,
                "team_a_win_prob": r.team_a_win_prob,
                "expected_cat_wins_a": r.expected_cat_wins_a,
                "actual_cat_wins_a": r.actual_cat_wins_a,
                "actual_won_a": r.actual_won_a,
            }
            for r in runs
        ],
    }


@router.post("/swap/evaluate")
async def evaluate_swap(
    req: SwapEvaluationRequest,
    db: AsyncSession = Depends(get_db_session),
) -> dict:
    try:
        pool_df = pl.DataFrame([p.model_dump() for p in req.player_pool])
        res = score_player_swap(
            player_pool_stats=pool_df,
            roster_player_ids=req.roster_player_ids,
            drop_player_ids=req.drop_player_ids,
            add_player_ids=req.add_player_ids,
            punt_cats=req.punt_cats,
            team_games_played=req.team_games_played,
            opponent_per_game_means=req.opponent.means if req.opponent else None,
            opponent_per_game_stds=req.opponent.stds if req.opponent else None,
            opponent_games_played=req.opponent.games_played if req.opponent else 35,
            iterations=req.iterations,
            seed=req.seed,
        )

        run_id: int | None = None
        if req.persist:
            record = SwapEvaluationRun(
                added_player_ids=res.added_player_ids,
                dropped_player_ids=res.dropped_player_ids,
                punt_cats=res.punted_categories,
                total_z_delta=res.total_z_delta,
                punt_z_delta=res.punt_z_delta,
                category_z_deltas=res.category_z_deltas,
                pre_swap_win_prob=res.pre_swap_win_prob,
                post_swap_win_prob=res.post_swap_win_prob,
                win_prob_delta=res.win_prob_delta,
                expected_cat_wins_delta=res.expected_cat_wins_delta,
            )
            db.add(record)
            await db.commit()
            await db.refresh(record)
            run_id = record.id

        return {
            "run_id": run_id,
            "added_player_ids": res.added_player_ids,
            "dropped_player_ids": res.dropped_player_ids,
            "punted_categories": res.punted_categories,
            "total_z_delta": res.total_z_delta,
            "punt_z_delta": res.punt_z_delta,
            "category_z_deltas": res.category_z_deltas,
            "pre_swap_win_prob": res.pre_swap_win_prob,
            "post_swap_win_prob": res.post_swap_win_prob,
            "win_prob_delta": res.win_prob_delta,
            "expected_cat_wins_delta": res.expected_cat_wins_delta,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


from app.math.audit import compute_matchup_audit_metrics, summarize_audited_runs


class MatchupAuditRequest(BaseModel):
    actual_cat_wins_a: float = Field(..., ge=0.0, le=9.0)
    actual_won_a: bool | None = None
    actual_category_outcomes_a: dict[str, float] | None = None


@router.post("/matchup/{run_id}/audit")
async def audit_matchup_run(
    run_id: int,
    req: MatchupAuditRequest,
    db: AsyncSession = Depends(get_db_session),
) -> dict:
    run = await db.get(MatchupSimulationRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"MatchupSimulationRun {run_id} not found")

    if req.actual_category_outcomes_a is not None:
        for cat, val in req.actual_category_outcomes_a.items():
            if not (0.0 <= val <= 1.0):
                raise HTTPException(
                    status_code=400,
                    detail=f"actual_category_outcomes_a[{cat!r}] must be in [0.0, 1.0]",
                )

    resolved_actual_won_a = (
        req.actual_won_a if req.actual_won_a is not None else (req.actual_cat_wins_a > 4.5)
    )

    run.actual_cat_wins_a = float(req.actual_cat_wins_a)
    run.actual_won_a = bool(resolved_actual_won_a)
    await db.commit()
    await db.refresh(run)

    metrics = compute_matchup_audit_metrics(
        run_id=run.id,
        team_a_win_prob=float(run.team_a_win_prob),
        expected_cat_wins_a=float(run.expected_cat_wins_a),
        category_win_probs_a=run.category_win_probs_a,
        actual_cat_wins_a=float(run.actual_cat_wins_a),
        actual_won_a=bool(run.actual_won_a),
        actual_category_outcomes_a=req.actual_category_outcomes_a,
    )

    return {
        "run_id": run.id,
        "matchup_label": run.matchup_label,
        "week_number": run.week_number,
        "actual_cat_wins_a": run.actual_cat_wins_a,
        "actual_won_a": run.actual_won_a,
        "metrics": {
            "predicted_team_a_win_prob": metrics.predicted_team_a_win_prob,
            "predicted_won_a": metrics.predicted_won_a,
            "actual_won_a": metrics.actual_won_a,
            "winner_hit": metrics.winner_hit,
            "brier_score": metrics.brier_score,
            "predicted_expected_cat_wins_a": metrics.predicted_expected_cat_wins_a,
            "actual_cat_wins_a": metrics.actual_cat_wins_a,
            "cat_wins_abs_error": metrics.cat_wins_abs_error,
            "category_brier_scores": metrics.category_brier_scores,
        },
    }


@router.get("/matchup/audit/summary")
async def get_matchup_audit_summary(
    week_number: int | None = None,
    db: AsyncSession = Depends(get_db_session),
) -> dict:
    stmt = select(MatchupSimulationRun).where(
        MatchupSimulationRun.actual_cat_wins_a.is_not(None),
        MatchupSimulationRun.actual_won_a.is_not(None),
    )
    if week_number is not None:
        stmt = stmt.where(MatchupSimulationRun.week_number == week_number)
    stmt = stmt.order_by(MatchupSimulationRun.id.desc())

    result = await db.execute(stmt)
    rows = list(result.scalars().all())
    payload = [
        {
            "id": r.id,
            "team_a_win_prob": float(r.team_a_win_prob),
            "expected_cat_wins_a": float(r.expected_cat_wins_a),
            "actual_cat_wins_a": float(r.actual_cat_wins_a),
            "actual_won_a": bool(r.actual_won_a),
        }
        for r in rows
    ]
    return {"week_number": week_number, **summarize_audited_runs(payload)}


from app.math.correlated_matchup import (
    RosterPlayerScheduleInput,
    simulate_correlated_gp_matchup,
)


class RosterPlayerSchedulePayload(BaseModel):
    player_id: int
    name: str
    scheduled_games: int = Field(default=3, ge=0, le=7)
    play_prob: float = Field(default=1.0, ge=0.0, le=1.0)
    means: dict[str, float] = Field(default_factory=dict)
    stds: dict[str, float] = Field(default_factory=dict)


class CorrelationPairOverride(BaseModel):
    stat_a: str
    stat_b: str
    rho: float = Field(..., ge=-0.95, le=0.95)


def _summarize_schedule_roster_for_db(
    players: list[RosterPlayerSchedulePayload],
    expected_gp: float,
) -> dict:
    cats = ("pts", "reb", "ast", "stl", "blk", "tpm", "fgm", "fga", "ftm", "fta", "to")
    weighted_means: dict[str, float] = {}
    weighted_stds: dict[str, float] = {}
    total_weight = 0.0

    for pl_item in players:
        w = max(0.0, float(pl_item.scheduled_games) * float(pl_item.play_prob))
        total_weight += w
        for c in cats:
            weighted_means[c] = weighted_means.get(c, 0.0) + w * float((pl_item.means or {}).get(c, 0.0))
            weighted_stds[c] = weighted_stds.get(c, 0.0) + w * float((pl_item.stds or {}).get(c, 0.0))

    if total_weight > 0:
        for c in cats:
            weighted_means[c] = round(weighted_means[c] / total_weight, 4)
            weighted_stds[c] = round(weighted_stds[c] / total_weight, 4)
    else:
        for c in cats:
            weighted_means[c] = 0.0
            weighted_stds[c] = 0.0

    return {
        "mode": "correlated_gp",
        "means": weighted_means,
        "stds": weighted_stds,
        "games_played": round(expected_gp, 4),
        "player_count": len(players),
    }


class CorrelatedMatchupSimulateRequest(BaseModel):
    team_a_players: list[RosterPlayerSchedulePayload] = Field(..., min_length=1)
    team_b_players: list[RosterPlayerSchedulePayload] = Field(..., min_length=1)
    iterations: int = Field(default=5_000, ge=100, le=250_000)
    seed: int = 42
    correlation_overrides: list[CorrelationPairOverride] | None = None
    matchup_label: str | None = Field(default=None, max_length=128)
    week_number: int | None = Field(default=None, ge=1, le=60)
    persist: bool = False


@router.post("/matchup/simulate-correlated")
async def simulate_correlated_matchup_endpoint(
    req: CorrelatedMatchupSimulateRequest,
    db: AsyncSession = Depends(get_db_session),
) -> dict:
    try:
        overrides = {
            (item.stat_a.lower(), item.stat_b.lower()): item.rho
            for item in (req.correlation_overrides or [])
        }
        res = simulate_correlated_gp_matchup(
            team_a_players=[
                RosterPlayerScheduleInput(**p.model_dump()) for p in req.team_a_players
            ],
            team_b_players=[
                RosterPlayerScheduleInput(**p.model_dump()) for p in req.team_b_players
            ],
            iterations=req.iterations,
            seed=req.seed,
            correlation_overrides=overrides or None,
        )

        run_id: int | None = None
        if req.persist:
            sim_run = MatchupSimulationRun(
                matchup_label=req.matchup_label,
                week_number=req.week_number,
                iterations=res.iterations,
                seed=req.seed,
                team_a_gp=int(round(res.team_a_expected_gp)),
                team_b_gp=int(round(res.team_b_expected_gp)),
                team_a_win_prob=res.team_a_win_prob,
                team_b_win_prob=res.team_b_win_prob,
                tie_prob=res.tie_prob,
                expected_cat_wins_a=res.expected_cat_wins_a,
                expected_cat_losses_a=res.expected_cat_losses_a,
                expected_cat_ties=res.expected_cat_ties,
                category_win_probs_a=res.category_win_probs_a,
                inputs_payload={
                    "mode": "correlated_gp",
                    "team_a_expected_gp": res.team_a_expected_gp,
                    "team_b_expected_gp": res.team_b_expected_gp,
                    "team_a": _summarize_schedule_roster_for_db(req.team_a_players, res.team_a_expected_gp),
                    "team_b": _summarize_schedule_roster_for_db(req.team_b_players, res.team_b_expected_gp),
                },
            )
            db.add(sim_run)
            await db.commit()
            await db.refresh(sim_run)
            run_id = sim_run.id

        return {
            "run_id": run_id,
            "iterations": res.iterations,
            "team_a_win_prob": res.team_a_win_prob,
            "team_b_win_prob": res.team_b_win_prob,
            "tie_prob": res.tie_prob,
            "expected_cat_wins_a": res.expected_cat_wins_a,
            "expected_cat_losses_a": res.expected_cat_losses_a,
            "expected_cat_ties": res.expected_cat_ties,
            "category_win_probs_a": res.category_win_probs_a,
            "team_a_expected_gp": res.team_a_expected_gp,
            "team_b_expected_gp": res.team_b_expected_gp,
            "team_a_projected_totals": res.team_a_projected_totals,
            "team_b_projected_totals": res.team_b_projected_totals,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


from app.math.series_simulator import (
    WeeklyMatchupSchedule,
    simulate_multi_week_series,
)


class ScheduleWeekPayload(BaseModel):
    week_number: int = Field(..., ge=1, le=60)
    matchup_label: str | None = Field(default=None, max_length=128)
    team_a_players: list[RosterPlayerSchedulePayload] = Field(..., min_length=1)
    team_b_players: list[RosterPlayerSchedulePayload] = Field(..., min_length=1)


class MultiWeekSeriesSimulateRequest(BaseModel):
    weeks: list[ScheduleWeekPayload] = Field(..., min_length=1, max_length=20)
    iterations: int = Field(default=5_000, ge=100, le=250_000)
    seed: int = 42
    correlation_overrides: list[CorrelationPairOverride] | None = None
    series_label: str | None = Field(default=None, max_length=128)
    start_week: int | None = Field(default=None, ge=1, le=60)
    persist: bool = False


@router.post("/matchup/simulate-series")
async def simulate_multi_week_series_endpoint(
    req: MultiWeekSeriesSimulateRequest,
    db: AsyncSession = Depends(get_db_session),
) -> dict:
    try:
        overrides = {
            (item.stat_a.lower(), item.stat_b.lower()): item.rho
            for item in (req.correlation_overrides or [])
        }
        res = simulate_multi_week_series(
            schedule_weeks=[
                WeeklyMatchupSchedule(
                    week_number=w.week_number,
                    matchup_label=w.matchup_label,
                    team_a_players=[
                        RosterPlayerScheduleInput(**pl.model_dump()) for pl in w.team_a_players
                    ],
                    team_b_players=[
                        RosterPlayerScheduleInput(**pl.model_dump()) for pl in w.team_b_players
                    ],
                )
                for w in req.weeks
            ],
            iterations=req.iterations,
            seed=req.seed,
            correlation_overrides=overrides or None,
        )
        weekly_payload = [
            {
                "week_number": wk.week_number,
                "matchup_label": wk.matchup_label,
                "team_a_win_prob": wk.team_a_win_prob,
                "team_b_win_prob": wk.team_b_win_prob,
                "tie_prob": wk.tie_prob,
                "expected_cat_wins_a": wk.expected_cat_wins_a,
                "team_a_expected_gp": wk.team_a_expected_gp,
                "team_b_expected_gp": wk.team_b_expected_gp,
                "cumulative_majority_win_prob_a": wk.cumulative_majority_win_prob_a,
                "cumulative_sweep_prob_a": wk.cumulative_sweep_prob_a,
                "expected_cumulative_series_wins_a": wk.expected_cumulative_series_wins_a,
            }
            for wk in res.weekly_outcomes
        ]
        series_id: int | None = None
        if req.persist:
            resolved_start_week = req.start_week if req.start_week is not None else req.weeks[0].week_number
            run = SeriesSimulationRun(
                series_label=req.series_label,
                start_week=resolved_start_week,
                weeks_count=res.weeks_count,
                iterations=res.iterations,
                seed=req.seed,
                team_a_series_win_prob=res.team_a_series_win_prob,
                team_b_series_win_prob=res.team_b_series_win_prob,
                series_tie_prob=res.series_tie_prob,
                team_a_sweep_prob=res.team_a_sweep_prob,
                expected_team_a_series_wins=res.expected_team_a_series_wins,
                expected_team_b_series_wins=res.expected_team_b_series_wins,
                expected_series_ties=res.expected_series_ties,
                weekly_outcomes=weekly_payload,
                inputs_payload={
                    "weeks": [w.model_dump() for w in req.weeks],
                },
            )
            db.add(run)
            await db.commit()
            await db.refresh(run)
            series_id = run.id

        return {
            "series_id": series_id,
            "series_label": req.series_label,
            "start_week": req.start_week if req.start_week is not None else req.weeks[0].week_number,
            "weeks_count": res.weeks_count,
            "iterations": res.iterations,
            "team_a_series_win_prob": res.team_a_series_win_prob,
            "team_b_series_win_prob": res.team_b_series_win_prob,
            "series_tie_prob": res.series_tie_prob,
            "team_a_sweep_prob": res.team_a_sweep_prob,
            "expected_team_a_series_wins": res.expected_team_a_series_wins,
            "expected_team_b_series_wins": res.expected_team_b_series_wins,
            "expected_series_ties": res.expected_series_ties,
            "weekly_outcomes": weekly_payload,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/matchup/series/{series_id}")
async def get_series_simulation_run(
    series_id: int,
    db: AsyncSession = Depends(get_db_session),
) -> dict:
    run = await db.get(SeriesSimulationRun, series_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"SeriesSimulationRun {series_id} not found")
    return {
        "series_id": run.id,
        "created_at": run.created_at.isoformat() if run.created_at else None,
        "series_label": run.series_label,
        "start_week": run.start_week,
        "weeks_count": run.weeks_count,
        "iterations": run.iterations,
        "seed": run.seed,
        "team_a_series_win_prob": run.team_a_series_win_prob,
        "team_b_series_win_prob": run.team_b_series_win_prob,
        "series_tie_prob": run.series_tie_prob,
        "team_a_sweep_prob": run.team_a_sweep_prob,
        "expected_team_a_series_wins": run.expected_team_a_series_wins,
        "expected_team_b_series_wins": run.expected_team_b_series_wins,
        "expected_series_ties": run.expected_series_ties,
        "weekly_outcomes": run.weekly_outcomes,
    }


from sqlalchemy import select


class SeriesAuditRequest(BaseModel):
    actual_team_a_series_wins: float = Field(..., ge=0.0)
    actual_series_won_a: bool | None = None
    audit_notes: str | None = Field(default=None, max_length=256)


def _compute_series_audit_metrics(run: SeriesSimulationRun) -> dict | None:
    if run.actual_series_won_a is None:
        return None
    actual_bin = 1.0 if run.actual_series_won_a else 0.0
    pred_prob = float(run.team_a_series_win_prob)
    brier = round((pred_prob - actual_bin) ** 2, 6)
    pred_won = pred_prob > 0.5
    winner_hit = pred_won == bool(run.actual_series_won_a)

    series_wins_abs_error: float | None = None
    if run.actual_team_a_series_wins is not None:
        series_wins_abs_error = round(
            abs(float(run.expected_team_a_series_wins) - float(run.actual_team_a_series_wins)),
            6,
        )

    return {
        "predicted_team_a_series_win_prob": pred_prob,
        "predicted_series_won_a": pred_won,
        "actual_series_won_a": bool(run.actual_series_won_a),
        "winner_hit": winner_hit,
        "brier_score": brier,
        "expected_team_a_series_wins": float(run.expected_team_a_series_wins),
        "actual_team_a_series_wins": (
            float(run.actual_team_a_series_wins)
            if run.actual_team_a_series_wins is not None
            else None
        ),
        "series_wins_abs_error": series_wins_abs_error,
    }


@router.get("/matchup/series/audit/summary")
async def get_series_audit_summary(
    start_week: int | None = None,
    db: AsyncSession = Depends(get_db_session),
) -> dict:
    stmt = select(SeriesSimulationRun).where(SeriesSimulationRun.actual_series_won_a.is_not(None))
    if start_week is not None:
        stmt = stmt.where(SeriesSimulationRun.start_week == start_week)
    result = await db.execute(stmt)
    runs = list(result.scalars().all())

    if not runs:
        return {
            "start_week": start_week,
            "audited_count": 0,
            "winner_accuracy": None,
            "mean_brier_score": None,
            "mean_series_wins_abs_error": None,
            "mean_actual_team_a_series_wins": None,
            "mean_expected_team_a_series_wins": None,
        }

    metrics_list = [_compute_series_audit_metrics(r) for r in runs]
    valid = [m for m in metrics_list if m is not None]
    win_hits = [1.0 if m["winner_hit"] else 0.0 for m in valid]
    briers = [m["brier_score"] for m in valid]
    win_errs = [m["series_wins_abs_error"] for m in valid if m["series_wins_abs_error"] is not None]
    actual_wins = [m["actual_team_a_series_wins"] for m in valid if m["actual_team_a_series_wins"] is not None]
    exp_wins = [m["expected_team_a_series_wins"] for m in valid]

    return {
        "start_week": start_week,
        "audited_count": len(valid),
        "winner_accuracy": round(sum(win_hits) / len(win_hits), 6) if win_hits else None,
        "mean_brier_score": round(sum(briers) / len(briers), 6) if briers else None,
        "mean_series_wins_abs_error": round(sum(win_errs) / len(win_errs), 6) if win_errs else None,
        "mean_actual_team_a_series_wins": round(sum(actual_wins) / len(actual_wins), 6) if actual_wins else None,
        "mean_expected_team_a_series_wins": round(sum(exp_wins) / len(exp_wins), 6) if exp_wins else None,
    }


@router.post("/matchup/series/{series_id}/audit")
async def audit_series_simulation_run(
    series_id: int,
    req: SeriesAuditRequest,
    db: AsyncSession = Depends(get_db_session),
) -> dict:
    run = await db.get(SeriesSimulationRun, series_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"SeriesSimulationRun {series_id} not found")

    if req.actual_series_won_a is not None:
        resolved_won = req.actual_series_won_a
    else:
        resolved_won = float(req.actual_team_a_series_wins) > (float(run.weeks_count) / 2.0)

    run.actual_team_a_series_wins = float(req.actual_team_a_series_wins)
    run.actual_series_won_a = bool(resolved_won)
    if req.audit_notes is not None:
        run.audit_notes = req.audit_notes

    await db.commit()
    await db.refresh(run)

    return {
        "series_id": run.id,
        "series_label": run.series_label,
        "start_week": run.start_week,
        "weeks_count": run.weeks_count,
        "actual_team_a_series_wins": run.actual_team_a_series_wins,
        "actual_series_won_a": run.actual_series_won_a,
        "audit_notes": run.audit_notes,
        "metrics": _compute_series_audit_metrics(run),
    }
