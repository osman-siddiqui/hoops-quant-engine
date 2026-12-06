import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT_DIR / "backend" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from weekly_workflow import run_workflow


def test_weekly_workflow_fixture_waiver_sim_and_audit(tmp_path) -> None:
    fixture_file = tmp_path / "league_fixture.json"
    fixture_payload = {
        "roster_player_ids": [1, 2],
        "free_agent_player_ids": [3, 4],
        "punt_cats": ["to"],
        "players": [
            {
                "player_id": 1, "name": "Starter One",
                "pts": 20.0, "reb": 6.0, "ast": 5.0, "stl": 1.2, "blk": 0.5, "tpm": 2.2, "to": 2.0,
                "fgm": 7.5, "fga": 15.5, "ftm": 3.0, "fta": 3.6,
                "std_pts": 5.0, "std_reb": 2.0, "std_ast": 1.8, "std_stl": 0.8, "std_blk": 0.5, "std_tpm": 1.1, "std_to": 1.0,
                "std_fgm": 2.0, "std_fga": 3.2, "std_ftm": 1.2, "std_fta": 1.4,
                "scheduled_games": 3, "play_prob": 1.0,
            },
            {
                "player_id": 2, "name": "Bench Two",
                "pts": 11.0, "reb": 4.0, "ast": 2.0, "stl": 0.7, "blk": 0.3, "tpm": 1.0, "to": 1.5,
                "fgm": 4.0, "fga": 9.0, "ftm": 2.0, "fta": 2.5,
                "std_pts": 4.0, "std_reb": 1.5, "std_ast": 1.2, "std_stl": 0.6, "std_blk": 0.4, "std_tpm": 1.0, "std_to": 0.9,
                "std_fgm": 1.6, "std_fga": 2.8, "std_ftm": 1.0, "std_fta": 1.2,
                "scheduled_games": 3, "play_prob": 1.0,
            },
            {
                "player_id": 3, "name": "High GP Streamer",
                "pts": 14.0, "reb": 4.5, "ast": 3.0, "stl": 1.0, "blk": 0.4, "tpm": 1.6, "to": 1.5,
                "fgm": 5.2, "fga": 10.5, "ftm": 2.0, "fta": 2.4,
                "std_pts": 4.0, "std_reb": 1.5, "std_ast": 1.2, "std_stl": 0.6, "std_blk": 0.4, "std_tpm": 1.0, "std_to": 0.9,
                "std_fgm": 1.8, "std_fga": 3.0, "std_ftm": 1.0, "std_fta": 1.2,
                "scheduled_games": 4, "play_prob": 1.0,
            },
            {
                "player_id": 4, "name": "Low GP FA",
                "pts": 14.0, "reb": 4.5, "ast": 3.0, "stl": 1.0, "blk": 0.4, "tpm": 1.6, "to": 1.5,
                "fgm": 5.2, "fga": 10.5, "ftm": 2.0, "fta": 2.4,
                "std_pts": 4.0, "std_reb": 1.5, "std_ast": 1.2, "std_stl": 0.6, "std_blk": 0.4, "std_tpm": 1.0, "std_to": 0.9,
                "std_fgm": 1.8, "std_fga": 3.0, "std_ftm": 1.0, "std_fta": 1.2,
                "scheduled_games": 2, "play_prob": 1.0,
            },
        ],
    }
    fixture_file.write_text(json.dumps(fixture_payload), encoding="utf-8")

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'workflow.db'}"
    res = run_workflow(
        fixture_path=str(fixture_file),
        week_number=4,
        matchup_label="CLI Week 4 Test",
        iterations=400,
        seed=42,
        actual_cat_wins_a=6.0,
        db_url=db_url,
    )
    assert res["waiver_recommendations"][0]["add"] == "High GP Streamer"
    assert res["matchup_simulation"]["team_a_expected_gp"] == 6.0
    assert res["audit"] is not None
    assert res["audit"]["actual_cat_wins_a"] == 6.0
    assert res["audit"]["actual_won_a"] is True


def test_weekly_workflow_multi_week_series_cumulative_probs(tmp_path) -> None:
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'series_workflow.db'}"
    res = run_workflow(
        week_number=5,
        iterations=400,
        seed=42,
        run_series=True,
        db_url=db_url,
    )
    series = res["multi_week_series"]
    assert series is not None
    assert series["weeks_count"] == 3
    assert len(series["weekly_cumulative_probs"]) == 3
    assert "cumulative_majority_win_prob_a" in series["weekly_cumulative_probs"][0]
    assert "cumulative_sweep_prob_a" in series["weekly_cumulative_probs"][0]


def test_weekly_workflow_csv_players_and_gp_schedule(tmp_path) -> None:
    csv_file = tmp_path / "players_schedule.csv"
    csv_file.write_text(
        "player_id,name,scheduled_games,play_prob,pts,reb,ast,stl,blk,tpm,fgm,fga,ftm,fta,to,std_pts,std_reb,std_ast,std_stl,std_blk,std_tpm,std_fgm,std_fga,std_ftm,std_fta,std_to\n"
        "10,Roster Star,3,1.0,21.0,6.0,5.5,1.2,0.5,2.2,7.8,16.0,3.2,3.8,2.0,5.0,1.9,1.8,0.8,0.5,1.1,2.0,3.2,1.2,1.4,0.9\n"
        "11,Roster Bench,3,1.0,11.0,4.0,2.0,0.7,0.3,1.0,4.0,9.0,2.0,2.5,1.5,4.0,1.5,1.2,0.6,0.4,1.0,1.6,2.8,1.0,1.2,0.9\n"
        "20,Four Game FA,4,1.0,15.0,5.0,3.2,1.0,0.4,1.7,5.5,11.0,2.1,2.6,1.5,4.1,1.6,1.2,0.6,0.4,1.0,1.8,3.0,1.1,1.3,0.9\n"
        "21,Two Game FA,2,1.0,14.5,4.5,3.0,0.8,0.4,1.5,5.3,10.8,2.0,2.5,1.5,4.1,1.6,1.2,0.6,0.4,1.0,1.8,3.0,1.1,1.3,0.9\n",
        encoding="utf-8",
    )

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'csv_workflow.db'}"
    res = run_workflow(
        csv_players_path=str(csv_file),
        roster_player_ids_override=[10, 11],
        fa_player_ids_override=[20, 21],
        week_number=8,
        iterations=400,
        seed=42,
        db_url=db_url,
    )
    assert res["waiver_recommendations"][0]["add"] == "Four Game FA"
    assert res["matchup_simulation"]["team_a_expected_gp"] == 6.0


def test_weekly_workflow_persist_series(monkeypatch, tmp_path) -> None:
    import asyncio
    import app.db.session as db_session_mod
    from app.db.models import Base, SeriesSimulationRun

    db_path = tmp_path / "persist_series_cli.db"
    db_url = f"sqlite+aiosqlite:///{db_path}"
    monkeypatch.setenv("DATABASE_URL", db_url)

    res = run_workflow(
        week_number=6,
        matchup_label="CLI Persisted Series Wks 6-8",
        iterations=300,
        seed=42,
        run_series=True,
        persist_series=True,
        db_url=db_url,
    )
    series_id = res["multi_week_series"]["persisted_series_id"]
    assert series_id is not None

    async def _check_row() -> SeriesSimulationRun | None:
        engine = db_session_mod.get_engine()
        session_factory = db_session_mod.get_session_factory()
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with session_factory() as session:
            return await session.get(SeriesSimulationRun, series_id)

    row = asyncio.run(_check_row())
    assert row is not None
    assert row.series_label == "CLI Persisted Series Wks 6-8"
    assert row.start_week == 6
