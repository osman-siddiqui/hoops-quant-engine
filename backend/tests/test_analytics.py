from fastapi import FastAPI
from fastapi.testclient import TestClient
import polars as pl
import pytest

from app.api.routes.analytics import router as analytics_router
from app.math.analytics import (
    compute_volume_weighted_zscores,
    score_player_swap,
    simulate_weekly_matchup,
)


def _sample_pool() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "player_id": [1, 2, 3, 4],
            "name": ["HighVolEfficient", "LowVolOneShot", "HighAstHighTO", "BigManPuntFT"],
            "pts": [26.0, 6.0, 21.0, 18.0],
            "reb": [6.0, 3.0, 5.0, 11.5],
            "ast": [7.0, 2.0, 9.5, 2.0],
            "stl": [1.5, 0.5, 1.6, 0.9],
            "blk": [0.8, 0.2, 0.4, 2.1],
            "tpm": [3.0, 0.5, 2.5, 0.4],
            "to": [2.5, 1.0, 4.2, 1.8],
            "fgm": [11.0, 1.0, 7.5, 7.6],
            "fga": [17.0, 1.0, 16.5, 13.0],
            "ftm": [6.0, 1.0, 5.0, 2.2],
            "fta": [7.0, 1.0, 6.0, 4.4],
        }
    )


def test_volume_weighted_zscores_penalizes_low_volume_pct() -> None:
    scored = compute_volume_weighted_zscores(_sample_pool())
    by_name = {row["name"]: row for row in scored.iter_rows(named=True)}

    assert by_name["HighVolEfficient"]["z_fg_pct"] > by_name["LowVolOneShot"]["z_fg_pct"]
    assert by_name["HighVolEfficient"]["total_z"] > by_name["LowVolOneShot"]["total_z"]


def test_punt_categories_changes_punt_total_z() -> None:
    pool = _sample_pool()
    scored = compute_volume_weighted_zscores(pool, punt_cats=["to", "ft_pct"])
    by_name = {row["name"]: row for row in scored.iter_rows(named=True)}

    # HighAstHighTO has heavy turnovers (negative z_to) and BigManPuntFT has poor FT% (negative z_ft_pct)
    assert by_name["HighAstHighTO"]["punt_total_z"] > by_name["HighAstHighTO"]["total_z"]
    assert by_name["BigManPuntFT"]["punt_total_z"] > by_name["BigManPuntFT"]["total_z"]


def test_monte_carlo_reproducible_and_probabilities_sum_to_one() -> None:
    means_a = {
        "pts": 115.0, "reb": 44.0, "ast": 26.0, "stl": 8.0, "blk": 5.0,
        "tpm": 13.0, "fgm": 42.0, "fga": 88.0, "ftm": 18.0, "fta": 22.0, "to": 13.0,
    }
    stds_a = {
        "pts": 12.0, "reb": 6.0, "ast": 4.5, "stl": 2.0, "blk": 1.8,
        "tpm": 3.0, "fgm": 5.0, "fga": 8.0, "ftm": 4.0, "fta": 4.5, "to": 2.5,
    }
    means_b = {
        "pts": 108.0, "reb": 42.0, "ast": 24.0, "stl": 7.5, "blk": 4.5,
        "tpm": 12.0, "fgm": 40.0, "fga": 86.0, "ftm": 17.0, "fta": 21.0, "to": 14.0,
    }
    stds_b = dict(stds_a)

    res1 = simulate_weekly_matchup(means_a, stds_a, 35, means_b, stds_b, 35, iterations=2_000, seed=123)
    res2 = simulate_weekly_matchup(means_a, stds_a, 35, means_b, stds_b, 35, iterations=2_000, seed=123)

    assert res1 == res2
    prob_sum = res1.team_a_win_prob + res1.team_b_win_prob + res1.tie_prob
    assert prob_sum == pytest.approx(1.0, abs=1e-6)
    assert res1.team_a_win_prob > res1.team_b_win_prob


def test_score_player_swap_with_and_without_matchup_sim() -> None:
    pool = _sample_pool()
    opp_means = {
        "pts": 110.0, "reb": 43.0, "ast": 25.0, "stl": 7.5, "blk": 4.8,
        "tpm": 12.5, "fgm": 41.0, "fga": 87.0, "ftm": 17.5, "fta": 21.5, "to": 13.5,
    }
    opp_stds = {
        "pts": 12.0, "reb": 6.0, "ast": 4.5, "stl": 2.0, "blk": 1.8,
        "tpm": 3.0, "fgm": 5.0, "fga": 8.0, "ftm": 4.0, "fta": 4.5, "to": 2.5,
    }

    swap = score_player_swap(
        player_pool_stats=pool,
        roster_player_ids=[2, 3],
        drop_player_ids=[2],
        add_player_ids=[1],
        punt_cats=["to"],
        opponent_per_game_means=opp_means,
        opponent_per_game_stds=opp_stds,
        iterations=1_000,
        seed=99,
    )

    assert swap.total_z_delta > 0
    assert swap.punt_z_delta > 0
    assert swap.pre_swap_win_prob is not None
    assert swap.post_swap_win_prob is not None
    assert swap.win_prob_delta is not None


def test_fastapi_analytics_endpoints() -> None:
    import asyncio
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from app.db.models import Base
    from app.db.session import get_db_session

    async def _setup():
        eng = create_async_engine("sqlite+aiosqlite:///:memory:")
        async with eng.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        return eng, async_sessionmaker(eng, expire_on_commit=False)

    eng, factory = asyncio.run(_setup())

    async def _override():
        async with factory() as session:
            yield session

    app = FastAPI()
    app.include_router(analytics_router)
    app.dependency_overrides[get_db_session] = _override
    try:
        client = TestClient(app)
        payload_players = _sample_pool().to_dicts()
        resp = client.post(
            "/api/v1/analytics/rankings",
            json={"players": payload_players, "punt_cats": ["to"]},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["sorted_by"] == "punt_total_z"
        assert len(body["players"]) == 4
    finally:
        asyncio.run(eng.dispose())


def test_fastapi_persistence_and_history_with_lifespan(monkeypatch, tmp_path) -> None:
    db_path = tmp_path / "test_hoops.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_path}")

    from app.main import app

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        sim_payload = {
            "team_a": {
                "means": {
                    "pts": 115.0, "reb": 44.0, "ast": 26.0, "stl": 8.0, "blk": 5.0,
                    "tpm": 13.0, "fgm": 42.0, "fga": 88.0, "ftm": 18.0, "fta": 22.0, "to": 13.0,
                },
                "stds": {
                    "pts": 12.0, "reb": 6.0, "ast": 4.5, "stl": 2.0, "blk": 1.8,
                    "tpm": 3.0, "fgm": 5.0, "fga": 8.0, "ftm": 4.0, "fta": 4.5, "to": 2.5,
                },
                "games_played": 35,
            },
            "team_b": {
                "means": {
                    "pts": 108.0, "reb": 42.0, "ast": 24.0, "stl": 7.5, "blk": 4.5,
                    "tpm": 12.0, "fgm": 40.0, "fga": 86.0, "ftm": 17.0, "fta": 21.0, "to": 14.0,
                },
                "stds": {
                    "pts": 12.0, "reb": 6.0, "ast": 4.5, "stl": 2.0, "blk": 1.8,
                    "tpm": 3.0, "fgm": 5.0, "fga": 8.0, "ftm": 4.0, "fta": 4.5, "to": 2.5,
                },
                "games_played": 35,
            },
            "iterations": 500,
            "seed": 42,
            "matchup_label": "Week 1 Test",
            "week_number": 1,
            "persist": True,
        }
        sim_resp = client.post("/api/v1/analytics/matchup/simulate", json=sim_payload)
        assert sim_resp.status_code == 200
        assert sim_resp.json()["run_id"] is not None

        runs_resp = client.get("/api/v1/analytics/matchup/runs")
        assert runs_resp.status_code == 200
        assert runs_resp.json()["count"] == 1
        assert runs_resp.json()["runs"][0]["matchup_label"] == "Week 1 Test"
