from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any
from urllib import error, request

# Ensure backend/ is on sys.path when invoked directly as a script
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db.models import MatchupSimulationRun, SeriesSimulationRun
import app.db.session as db_session_mod
from app.db.models import Base
from app.ingestion.fixtures import load_league_fixture, players_to_dataframe
from app.math.audit import compute_matchup_audit_metrics
from app.math.correlated_matchup import (
    COUNTING_AND_VOLUME_CATS,
    RosterPlayerScheduleInput,
    simulate_correlated_gp_matchup,
)
from app.math.series_simulator import WeeklyMatchupSchedule, simulate_multi_week_series
from app.math.waiver_optimizer import rank_waiver_adds


SAMPLE_FIXTURE: dict[str, Any] = {
    "roster_player_ids": [101, 102],
    "free_agent_player_ids": [201, 202],
    "punt_cats": ["to"],
    "players": [
        {
            "player_id": 101,
            "name": "Core Guard",
            "pts": 21.0, "reb": 5.5, "ast": 6.5, "stl": 1.4, "blk": 0.4, "tpm": 2.6, "to": 2.3,
            "fgm": 7.8, "fga": 16.2, "ftm": 3.4, "fta": 4.0,
            "std_pts": 5.2, "std_reb": 1.8, "std_ast": 2.0, "std_stl": 0.8, "std_blk": 0.4,
            "std_tpm": 1.1, "std_to": 1.0, "std_fgm": 2.1, "std_fga": 3.4, "std_ftm": 1.3, "std_fta": 1.5,
            "scheduled_games": 3,
            "play_prob": 0.95,
        },
        {
            "player_id": 102,
            "name": "End-of-Bench Forward",
            "pts": 11.5, "reb": 4.2, "ast": 2.2, "stl": 0.8, "blk": 0.5, "tpm": 1.1, "to": 1.5,
            "fgm": 4.3, "fga": 9.8, "ftm": 1.8, "fta": 2.3,
            "std_pts": 4.0, "std_reb": 1.6, "std_ast": 1.2, "std_stl": 0.6, "std_blk": 0.4,
            "std_tpm": 0.9, "std_to": 0.8, "std_fgm": 1.7, "std_fga": 2.9, "std_ftm": 1.0, "std_fta": 1.2,
            "scheduled_games": 3,
            "play_prob": 1.0,
        },
        {
            "player_id": 201,
            "name": "Four-Game Streamer",
            "pts": 14.5, "reb": 4.8, "ast": 3.2, "stl": 1.0, "blk": 0.4, "tpm": 1.8, "to": 1.6,
            "fgm": 5.4, "fga": 11.2, "ftm": 2.1, "fta": 2.6,
            "std_pts": 4.2, "std_reb": 1.6, "std_ast": 1.3, "std_stl": 0.7, "std_blk": 0.4,
            "std_tpm": 1.0, "std_to": 0.9, "std_fgm": 1.8, "std_fga": 3.0, "std_ftm": 1.1, "std_fta": 1.3,
            "scheduled_games": 4,
            "play_prob": 1.0,
        },
        {
            "player_id": 202,
            "name": "Two-Game Wing",
            "pts": 14.0, "reb": 4.5, "ast": 2.8, "stl": 0.8, "blk": 0.4, "tpm": 1.5, "to": 1.5,
            "fgm": 5.2, "fga": 10.8, "ftm": 2.0, "fta": 2.5,
            "std_pts": 4.2, "std_reb": 1.6, "std_ast": 1.3, "std_stl": 0.7, "std_blk": 0.4,
            "std_tpm": 1.0, "std_to": 0.9, "std_fgm": 1.8, "std_fga": 3.0, "std_ftm": 1.1, "std_fta": 1.3,
            "scheduled_games": 2,
            "play_prob": 1.0,
        },
    ],
    "opponent_players": [
        {
            "player_id": 301,
            "name": "Opponent Anchor",
            "scheduled_games": 3,
            "play_prob": 1.0,
            "means": {
                "pts": 19.0, "reb": 7.0, "ast": 4.5, "stl": 1.1, "blk": 0.8, "tpm": 2.0,
                "fgm": 7.1, "fga": 15.2, "ftm": 3.0, "fta": 3.8, "to": 2.0,
            },
            "stds": {
                "pts": 4.8, "reb": 2.0, "ast": 1.6, "stl": 0.7, "blk": 0.5, "tpm": 1.0,
                "fgm": 2.0, "fga": 3.2, "ftm": 1.2, "fta": 1.5, "to": 0.9,
            },
        },
        {
            "player_id": 302,
            "name": "Opponent Rotation",
            "scheduled_games": 3,
            "play_prob": 0.9,
            "means": {
                "pts": 14.0, "reb": 5.0, "ast": 3.0, "stl": 0.9, "blk": 0.5, "tpm": 1.4,
                "fgm": 5.2, "fga": 11.4, "ftm": 2.2, "fta": 2.8, "to": 1.6,
            },
            "stds": {
                "pts": 4.2, "reb": 1.7, "ast": 1.3, "stl": 0.6, "blk": 0.4, "tpm": 0.9,
                "fgm": 1.8, "fga": 2.9, "ftm": 1.1, "fta": 1.3, "to": 0.8,
            },
        },
    ],
}



def _load_players_from_csv_file(csv_path: str) -> list[dict[str, Any]]:
    path_obj = Path(csv_path)
    if not path_obj.exists():
        raise FileNotFoundError(f"CSV player file not found: {csv_path}")

    import app.ingestion.fixtures as fixtures_mod
    for fn_name in ("load_players_from_csv", "load_players_csv"):
        fn = getattr(fixtures_mod, fn_name, None)
        if callable(fn):
            loaded = fn(str(path_obj))
            if isinstance(loaded, list):
                return [dict(row) for row in loaded]
            if hasattr(loaded, "to_dicts"):
                return list(loaded.to_dicts())

    rows: list[dict[str, Any]] = []
    with path_obj.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, raw_row in enumerate(reader, start=1):
            row: dict[str, Any] = {}
            for k, v in raw_row.items():
                if v is None or str(v).strip() == "":
                    continue
                val_str = str(v).strip()
                if k in ("player_id", "scheduled_games"):
                    row[k] = int(float(val_str))
                elif k == "name":
                    row[k] = val_str
                else:
                    try:
                        row[k] = float(val_str)
                    except ValueError:
                        row[k] = val_str
            if "player_id" not in row:
                row["player_id"] = idx
            if "name" not in row:
                row["name"] = f"Player {row["player_id"]}"
            rows.append(row)
    if not rows:
        raise ValueError(f"CSV player file contained no rows: {csv_path}")
    return rows


def _player_dict_to_schedule(p: dict[str, Any]) -> RosterPlayerScheduleInput:
    means = {
        cat: float(p.get("means", {}).get(cat, p.get(cat, 0.0)) or 0.0)
        for cat in COUNTING_AND_VOLUME_CATS
    }
    stds = {
        cat: float(p.get("stds", {}).get(cat, p.get(f"std_{cat}", 0.0)) or 0.0)
        for cat in COUNTING_AND_VOLUME_CATS
    }
    return RosterPlayerScheduleInput(
        player_id=int(p["player_id"]),
        name=str(p["name"]),
        scheduled_games=int(p.get("scheduled_games", 3)),
        play_prob=float(p.get("play_prob", 1.0)),
        means=means,
        stds=stds,
    )


def _post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    req = request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} calling {url}: {body}") from exc


async def _record_audit_in_db(
    db_url: str,
    week_number: int,
    matchup_label: str,
    iterations: int,
    seed: int,
    team_a_exp_gp: float,
    team_b_exp_gp: float,
    sim_win_prob: float,
    sim_loss_prob: float,
    sim_tie_prob: float,
    sim_exp_cat_wins: float,
    sim_exp_cat_losses: float,
    sim_exp_cat_ties: float,
    cat_win_probs: dict[str, float],
    actual_cat_wins_a: float,
    actual_won_a: bool | None,
    existing_run_id: int | None,
) -> dict[str, Any]:
    import os as _os
    _os.environ["DATABASE_URL"] = db_url
    if hasattr(db_session_mod, "get_engine"):
        engine = db_session_mod.get_engine()
    elif hasattr(db_session_mod, "engine"):
        engine = db_session_mod.engine
    else:
        raise ImportError("No engine helper found in app.db.session")

    if hasattr(db_session_mod, "get_session_factory"):
        session_factory = db_session_mod.get_session_factory()
    elif hasattr(db_session_mod, "AsyncSessionLocal"):
        session_factory = db_session_mod.AsyncSessionLocal
    elif hasattr(db_session_mod, "async_session_factory"):
        session_factory = db_session_mod.async_session_factory
    else:
        raise ImportError("No session factory found in app.db.session")

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        resolved_won = actual_won_a if actual_won_a is not None else (actual_cat_wins_a > 4.5)
        async with session_factory() as session:
            if existing_run_id is not None:
                run = await session.get(MatchupSimulationRun, existing_run_id)
                if run is None:
                    raise ValueError(f"MatchupSimulationRun {existing_run_id} not found")
                run.actual_cat_wins_a = float(actual_cat_wins_a)
                run.actual_won_a = bool(resolved_won)
            else:
                run = MatchupSimulationRun(
                    matchup_label=matchup_label,
                    week_number=week_number,
                    iterations=iterations,
                    seed=seed,
                    team_a_gp=int(round(team_a_exp_gp)),
                    team_b_gp=int(round(team_b_exp_gp)),
                    team_a_win_prob=sim_win_prob,
                    team_b_win_prob=sim_loss_prob,
                    tie_prob=sim_tie_prob,
                    expected_cat_wins_a=sim_exp_cat_wins,
                    expected_cat_losses_a=sim_exp_cat_losses,
                    expected_cat_ties=sim_exp_cat_ties,
                    category_win_probs_a=cat_win_probs,
                    inputs_payload={"source": "weekly_workflow.py"},
                    actual_cat_wins_a=float(actual_cat_wins_a),
                    actual_won_a=bool(resolved_won),
                )
                session.add(run)
            await session.commit()
            await session.refresh(run)

            metrics = compute_matchup_audit_metrics(
                run_id=run.id,
                team_a_win_prob=float(run.team_a_win_prob),
                expected_cat_wins_a=float(run.expected_cat_wins_a),
                category_win_probs_a=run.category_win_probs_a,
                actual_cat_wins_a=float(run.actual_cat_wins_a),
                actual_won_a=bool(run.actual_won_a),
            )
            return {
                "run_id": run.id,
                "actual_cat_wins_a": run.actual_cat_wins_a,
                "actual_won_a": run.actual_won_a,
                "brier_score": metrics.brier_score,
                "cat_wins_abs_error": metrics.cat_wins_abs_error,
                "winner_hit": metrics.winner_hit,
            }
    finally:
        await engine.dispose()


def _build_series_schedules(
    series_weeks_path: str | None,
    start_week: int,
    team_a_players: list[RosterPlayerScheduleInput],
    opp_players: list[RosterPlayerScheduleInput],
) -> list[WeeklyMatchupSchedule]:
    if series_weeks_path:
        raw = json.loads(Path(series_weeks_path).read_text(encoding="utf-8"))
        weeks_list = raw.get("weeks", raw) if isinstance(raw, dict) else raw
        schedules: list[WeeklyMatchupSchedule] = []
        for idx, wk in enumerate(weeks_list):
            wk_num = int(wk.get("week_number", start_week + idx))
            a_list = (
                [_player_dict_to_schedule(item) for item in wk["team_a_players"]]
                if "team_a_players" in wk
                else team_a_players
            )
            b_list = (
                [_player_dict_to_schedule(item) for item in wk["team_b_players"]]
                if "team_b_players" in wk
                else opp_players
            )
            schedules.append(
                WeeklyMatchupSchedule(
                    week_number=wk_num,
                    matchup_label=wk.get("matchup_label", f"Week {wk_num}"),
                    team_a_players=a_list,
                    team_b_players=b_list,
                )
            )
        return schedules

    # Default 3-week upcoming series with alternating GP schedules
    gp_cycle_a = [4, 3, 4]
    gp_cycle_b = [3, 4, 3]
    out: list[WeeklyMatchupSchedule] = []
    for offset in range(3):
        wk_num = start_week + offset
        wk_a = [
            RosterPlayerScheduleInput(
                player_id=pl.player_id,
                name=pl.name,
                scheduled_games=gp_cycle_a[offset],
                play_prob=pl.play_prob,
                means=pl.means,
                stds=pl.stds,
            )
            for pl in team_a_players
        ]
        wk_b = [
            RosterPlayerScheduleInput(
                player_id=pl.player_id,
                name=pl.name,
                scheduled_games=gp_cycle_b[offset],
                play_prob=pl.play_prob,
                means=pl.means,
                stds=pl.stds,
            )
            for pl in opp_players
        ]
        out.append(
            WeeklyMatchupSchedule(
                week_number=wk_num,
                matchup_label=f"Series Week {wk_num}",
                team_a_players=wk_a,
                team_b_players=wk_b,
            )
        )
    return out



def _compute_series_audit_summary(run: SeriesSimulationRun) -> dict[str, Any]:
    pred_prob = float(run.team_a_series_win_prob)
    actual_won = bool(run.actual_series_won_a)
    actual_bin = 1.0 if actual_won else 0.0
    pred_won = pred_prob > 0.5
    brier_score = round((pred_prob - actual_bin) ** 2, 6)
    series_wins_abs_error = (
        round(abs(float(run.expected_team_a_series_wins) - float(run.actual_team_a_series_wins)), 6)
        if run.actual_team_a_series_wins is not None
        else None
    )
    return {
        "predicted_team_a_series_win_prob": pred_prob,
        "predicted_series_won_a": pred_won,
        "actual_series_won_a": actual_won,
        "winner_hit": pred_won == actual_won,
        "brier_score": brier_score,
        "expected_team_a_series_wins": float(run.expected_team_a_series_wins),
        "actual_team_a_series_wins": (
            float(run.actual_team_a_series_wins)
            if run.actual_team_a_series_wins is not None
            else None
        ),
        "series_wins_abs_error": series_wins_abs_error,
    }


async def _record_series_audit_in_db(
    db_url: str,
    series_id: int,
    actual_series_wins_a: float,
    actual_series_won_a: bool | None = None,
    audit_notes: str | None = None,
) -> dict[str, Any]:
    os.environ["DATABASE_URL"] = db_url
    if hasattr(db_session_mod, "get_engine"):
        engine = db_session_mod.get_engine()
    elif hasattr(db_session_mod, "engine"):
        engine = db_session_mod.engine
    else:
        raise ImportError("No engine helper found in app.db.session")

    if hasattr(db_session_mod, "get_session_factory"):
        session_factory = db_session_mod.get_session_factory()
    elif hasattr(db_session_mod, "AsyncSessionLocal"):
        session_factory = db_session_mod.AsyncSessionLocal
    elif hasattr(db_session_mod, "async_session_factory"):
        session_factory = db_session_mod.async_session_factory
    else:
        raise ImportError("No session factory found in app.db.session")

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with session_factory() as session:
        run = await session.get(SeriesSimulationRun, series_id)
        if run is None:
            raise ValueError(f"SeriesSimulationRun {series_id} not found")

        resolved_won = (
            actual_series_won_a
            if actual_series_won_a is not None
            else float(actual_series_wins_a) > (float(run.weeks_count) / 2.0)
        )
        run.actual_team_a_series_wins = float(actual_series_wins_a)
        run.actual_series_won_a = bool(resolved_won)
        if audit_notes is not None:
            run.audit_notes = audit_notes

        await session.commit()
        await session.refresh(run)

        return {
            "series_id": run.id,
            "series_label": run.series_label,
            "start_week": run.start_week,
            "weeks_count": run.weeks_count,
            "actual_team_a_series_wins": run.actual_team_a_series_wins,
            "actual_series_won_a": run.actual_series_won_a,
            "audit_notes": run.audit_notes,
            "metrics": _compute_series_audit_summary(run),
        }



async def _persist_series_run_in_db(
    db_url: str,
    series_label: str,
    start_week: int,
    iterations: int,
    seed: int,
    series_res: Any,
    weekly_payload: list[dict[str, Any]],
    inputs_payload: dict[str, Any],
) -> int:
    os.environ["DATABASE_URL"] = db_url
    if hasattr(db_session_mod, "get_engine"):
        engine = db_session_mod.get_engine()
    elif hasattr(db_session_mod, "engine"):
        engine = db_session_mod.engine
    else:
        raise ImportError("No engine helper found in app.db.session")

    if hasattr(db_session_mod, "get_session_factory"):
        session_factory = db_session_mod.get_session_factory()
    elif hasattr(db_session_mod, "AsyncSessionLocal"):
        session_factory = db_session_mod.AsyncSessionLocal
    elif hasattr(db_session_mod, "async_session_factory"):
        session_factory = db_session_mod.async_session_factory
    else:
        raise ImportError("No session factory found in app.db.session")

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with session_factory() as session:
        run = SeriesSimulationRun(
            series_label=series_label,
            start_week=start_week,
            weeks_count=series_res.weeks_count,
            iterations=series_res.iterations,
            seed=seed,
            team_a_series_win_prob=series_res.team_a_series_win_prob,
            team_b_series_win_prob=series_res.team_b_series_win_prob,
            series_tie_prob=series_res.series_tie_prob,
            team_a_sweep_prob=series_res.team_a_sweep_prob,
            expected_team_a_series_wins=series_res.expected_team_a_series_wins,
            expected_team_b_series_wins=series_res.expected_team_b_series_wins,
            expected_series_ties=series_res.expected_series_ties,
            weekly_outcomes=weekly_payload,
            inputs_payload=inputs_payload,
        )
        session.add(run)
        await session.commit()
        await session.refresh(run)
        return int(run.id)


def run_workflow(
    fixture_path: str | None = None,
    csv_players_path: str | None = None,
    roster_player_ids_override: list[int] | None = None,
    fa_player_ids_override: list[int] | None = None,
    week_number: int = 1,
    matchup_label: str = "Weekly CLI Workflow",
    iterations: int = 1_500,
    seed: int = 42,
    top_n: int = 3,
    actual_cat_wins_a: float | None = None,
    actual_won_a: bool | None = None,
    run_id: int | None = None,
    db_url: str | None = None,
    api_base: str | None = None,
    run_series: bool = False,
    series_weeks_path: str | None = None,
    persist_series: bool = False,
    series_id: int | None = None,
    actual_series_wins_a: float | None = None,
    actual_series_won_a: bool | None = None,
    series_audit_notes: str | None = None,
) -> dict[str, Any]:
    if csv_players_path:
        players_raw = _load_players_from_csv_file(csv_players_path)
        all_pids = [int(pl["player_id"]) for pl in players_raw if "player_id" in pl]
        split_idx = max(1, len(all_pids) // 2)
        roster_ids = roster_player_ids_override if roster_player_ids_override is not None else all_pids[:split_idx]
        fa_ids = fa_player_ids_override if fa_player_ids_override is not None else all_pids[split_idx:]
        punt_cats = SAMPLE_FIXTURE["punt_cats"]
        opp_raw = SAMPLE_FIXTURE["opponent_players"]
    elif fixture_path:
        loaded = load_league_fixture(fixture_path)
        players_raw = loaded.players
        roster_ids = roster_player_ids_override if roster_player_ids_override is not None else loaded.roster_player_ids
        fa_ids = fa_player_ids_override if fa_player_ids_override is not None else loaded.free_agent_player_ids
        punt_cats = loaded.punt_cats
        opp_raw = SAMPLE_FIXTURE["opponent_players"]
    else:
        players_raw = SAMPLE_FIXTURE["players"]
        roster_ids = roster_player_ids_override if roster_player_ids_override is not None else SAMPLE_FIXTURE["roster_player_ids"]
        fa_ids = fa_player_ids_override if fa_player_ids_override is not None else SAMPLE_FIXTURE["free_agent_player_ids"]
        punt_cats = SAMPLE_FIXTURE["punt_cats"]
        opp_raw = SAMPLE_FIXTURE["opponent_players"]

    df = players_to_dataframe(players_raw)
    gp_map = {
        int(p["player_id"]): int(p.get("scheduled_games", 3))
        for p in players_raw
        if "player_id" in p
    }
    prob_map = {
        int(p["player_id"]): float(p.get("play_prob", 1.0))
        for p in players_raw
        if "player_id" in p
    }

    opp_players = [_player_dict_to_schedule(p) for p in opp_raw]
    roster_set = set(roster_ids)
    team_a_players = [
        _player_dict_to_schedule(p) for p in players_raw if int(p["player_id"]) in roster_set
    ]

    opp_means: dict[str, float] = {}
    opp_stds: dict[str, float] = {}
    for op in opp_players:
        for cat in COUNTING_AND_VOLUME_CATS:
            opp_means[cat] = opp_means.get(cat, 0.0) + op.scheduled_games * op.play_prob * (op.means or {}).get(cat, 0.0)
            opp_stds[cat] = opp_stds.get(cat, 0.0) + op.scheduled_games * op.play_prob * (op.stds or {}).get(cat, 0.0)
    opp_gp = max(1, int(round(sum(op.scheduled_games * op.play_prob for op in opp_players))))
    for cat in COUNTING_AND_VOLUME_CATS:
        opp_means[cat] = opp_means[cat] / opp_gp
        opp_stds[cat] = opp_stds[cat] / opp_gp

    waiver_recs = rank_waiver_adds(
        player_pool_stats=df,
        roster_player_ids=roster_ids,
        free_agent_player_ids=fa_ids,
        punt_cats=punt_cats,
        top_n=top_n,
        opponent_per_game_means=opp_means,
        opponent_per_game_stds=opp_stds,
        opponent_games_played=opp_gp,
        player_scheduled_games=gp_map,
        player_play_probs=prob_map,
        opponent_players=opp_players,
        use_correlated_gp=True,
        iterations=iterations,
        seed=seed,
    )

    sim = simulate_correlated_gp_matchup(
        team_a_players=team_a_players,
        team_b_players=opp_players,
        iterations=iterations,
        seed=seed,
    )

    audit_result: dict[str, Any] | None = None
    if actual_cat_wins_a is not None:
        if api_base and run_id is not None:
            audit_result = _post_json(
                f"{api_base.rstrip('/')}/api/v1/analytics/matchup/{run_id}/audit",
                {
                    "actual_cat_wins_a": actual_cat_wins_a,
                    **({"actual_won_a": actual_won_a} if actual_won_a is not None else {}),
                },
            )
        else:
            effective_db_url = db_url or os.environ.get(
                "DATABASE_URL", "sqlite+aiosqlite:///./weekly_workflow_audit.db"
            )
            audit_result = asyncio.run(
                _record_audit_in_db(
                    db_url=effective_db_url,
                    week_number=week_number,
                    matchup_label=matchup_label,
                    iterations=iterations,
                    seed=seed,
                    team_a_exp_gp=sim.team_a_expected_gp,
                    team_b_exp_gp=sim.team_b_expected_gp,
                    sim_win_prob=sim.team_a_win_prob,
                    sim_loss_prob=sim.team_b_win_prob,
                    sim_tie_prob=sim.tie_prob,
                    sim_exp_cat_wins=sim.expected_cat_wins_a,
                    sim_exp_cat_losses=sim.expected_cat_losses_a,
                    sim_exp_cat_ties=sim.expected_cat_ties,
                    cat_win_probs=sim.category_win_probs_a,
                    actual_cat_wins_a=actual_cat_wins_a,
                    actual_won_a=actual_won_a,
                    existing_run_id=run_id,
                )
            )

    series_summary: dict[str, Any] | None = None
    if run_series or series_weeks_path:
        schedules = _build_series_schedules(
            series_weeks_path=series_weeks_path,
            start_week=week_number,
            team_a_players=team_a_players,
            opp_players=opp_players,
        )
        series_res = simulate_multi_week_series(
            schedule_weeks=schedules,
            iterations=iterations,
            seed=seed,
        )
        weekly_cumulative_probs = [
            {
                "week_number": wk.week_number,
                "matchup_label": wk.matchup_label,
                "week_win_prob_a": wk.team_a_win_prob,
                "cumulative_majority_win_prob_a": wk.cumulative_majority_win_prob_a,
                "cumulative_sweep_prob_a": wk.cumulative_sweep_prob_a,
                "expected_cumulative_series_wins_a": wk.expected_cumulative_series_wins_a,
            }
            for wk in series_res.weekly_outcomes
        ]
        persisted_series_id: int | None = None
        if persist_series:
            effective_db_url = db_url or os.environ.get(
                "DATABASE_URL", "sqlite+aiosqlite:///./weekly_workflow_audit.db"
            )
            persisted_series_id = asyncio.run(
                _persist_series_run_in_db(
                    db_url=effective_db_url,
                    series_label=matchup_label,
                    start_week=schedules[0].week_number if schedules else week_number,
                    iterations=iterations,
                    seed=seed,
                    series_res=series_res,
                    weekly_payload=weekly_cumulative_probs,
                    inputs_payload={
                        "week_number": week_number,
                        "series_weeks_path": series_weeks_path,
                        "weeks_count": len(schedules),
                    },
                )
            )
        series_summary = {
            "persisted_series_id": persisted_series_id,
            "weeks_count": series_res.weeks_count,
            "team_a_series_win_prob": series_res.team_a_series_win_prob,
            "team_b_series_win_prob": series_res.team_b_series_win_prob,
            "series_tie_prob": series_res.series_tie_prob,
            "team_a_sweep_prob": series_res.team_a_sweep_prob,
            "expected_team_a_series_wins": series_res.expected_team_a_series_wins,
            "weekly_cumulative_probs": weekly_cumulative_probs,
        }

    series_audit_result: dict[str, Any] | None = None
    if series_id is not None and actual_series_wins_a is not None:
        if api_base:
            payload: dict[str, Any] = {"actual_team_a_series_wins": actual_series_wins_a}
            if actual_series_won_a is not None:
                payload["actual_series_won_a"] = actual_series_won_a
            if series_audit_notes is not None:
                payload["audit_notes"] = series_audit_notes
            series_audit_result = _post_json(
                f"{api_base.rstrip('/')}/api/v1/analytics/matchup/series/{series_id}/audit",
                payload,
            )
        else:
            effective_db_url = db_url or os.environ.get(
                "DATABASE_URL", "sqlite+aiosqlite:///./weekly_workflow_audit.db"
            )
            series_audit_result = asyncio.run(
                _record_series_audit_in_db(
                    db_url=effective_db_url,
                    series_id=series_id,
                    actual_series_wins_a=actual_series_wins_a,
                    actual_series_won_a=actual_series_won_a,
                    audit_notes=series_audit_notes,
                )
            )

    return {
        "week_number": week_number,
        "matchup_label": matchup_label,
        "waiver_recommendations": [
            {
                "rank": r.rank,
                "add": r.add_player_name,
                "drop": r.drop_player_name,
                "score": r.score,
                "correlated_expected_cat_wins_delta": r.correlated_expected_cat_wins_delta,
                "projected_team_gp_after": r.projected_team_gp_after,
            }
            for r in waiver_recs
        ],
        "matchup_simulation": {
            "team_a_win_prob": sim.team_a_win_prob,
            "team_b_win_prob": sim.team_b_win_prob,
            "expected_cat_wins_a": sim.expected_cat_wins_a,
            "team_a_expected_gp": sim.team_a_expected_gp,
            "team_b_expected_gp": sim.team_b_expected_gp,
        },
        "multi_week_series": series_summary,
        "audit": audit_result,
        "series_audit": series_audit_result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Weekly H2H 9-cat CLI workflow")
    parser.add_argument("--fixture", type=str, default=None, help="Path to league fixture JSON")
    parser.add_argument("--csv-players", type=str, default=None, help="Path to player pool CSV including stats and GP schedules")
    parser.add_argument("--roster-ids", type=str, default=None, help="Comma-separated roster player IDs when using --csv-players")
    parser.add_argument("--fa-ids", type=str, default=None, help="Comma-separated free-agent player IDs when using --csv-players")
    parser.add_argument("--week", type=int, default=1, help="Matchup week number")
    parser.add_argument("--label", type=str, default="Weekly CLI Workflow", help="Matchup label")
    parser.add_argument("--iterations", type=int, default=1_500, help="Monte Carlo iterations")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument("--top-n", type=int, default=3, help="Top N waiver moves")
    parser.add_argument("--actual-cat-wins", type=float, default=None, help="Actual Team A category wins (0..9)")
    parser.add_argument("--actual-won", type=str, default=None, choices=["true", "false"], help="Explicit Team A win flag")
    parser.add_argument("--run-id", type=int, default=None, help="Existing MatchupSimulationRun ID to audit")
    parser.add_argument("--db-url", type=str, default=None, help="Override DATABASE_URL for persistence/audit")
    parser.add_argument("--api-base", type=str, default=None, help="Optional API base URL when auditing an existing --run-id")
    parser.add_argument("--series", action="store_true", help="Run multi-week Monte Carlo series simulation")
    parser.add_argument("--series-weeks", type=str, default=None, help="Optional JSON file defining multi-week schedule")

    parser.add_argument("--series-id", type=int, default=None, help="Existing SeriesSimulationRun ID to audit")
    parser.add_argument("--actual-series-wins", type=float, default=None, help="Actual Team A series wins")
    parser.add_argument("--actual-series-won", type=str, default=None, choices=["true", "false"], help="Explicit Team A series win flag")
    parser.add_argument("--series-audit-notes", type=str, default=None, help="Optional notes stored with the series audit")

    parser.add_argument("--persist-series", action="store_true", help="Persist multi-week series simulation to database")

    args = parser.parse_args()
    parsed_won = None if args.actual_won is None else (args.actual_won.lower() == "true")

    parsed_roster_ids = (
        [int(x.strip()) for x in args.roster_ids.split(",") if x.strip()]
        if args.roster_ids
        else None
    )
    parsed_fa_ids = (
        [int(x.strip()) for x in args.fa_ids.split(",") if x.strip()]
        if args.fa_ids
        else None
    )

    output = run_workflow(
        fixture_path=args.fixture,
        csv_players_path=args.csv_players,
        roster_player_ids_override=parsed_roster_ids,
        fa_player_ids_override=parsed_fa_ids,
        week_number=args.week,
        matchup_label=args.label,
        iterations=args.iterations,
        seed=args.seed,
        top_n=args.top_n,
        actual_cat_wins_a=args.actual_cat_wins,
        actual_won_a=parsed_won,
        run_id=args.run_id,
        db_url=args.db_url,
        api_base=args.api_base,
        run_series=args.series,
        series_weeks_path=args.series_weeks,
        persist_series=args.persist_series,
        series_id=args.series_id,
        actual_series_wins_a=args.actual_series_wins,
        actual_series_won_a=(
            None if args.actual_series_won is None else (args.actual_series_won.lower() == "true")
        ),
        series_audit_notes=args.series_audit_notes,
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
