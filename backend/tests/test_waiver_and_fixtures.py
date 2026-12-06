import json
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes.waiver_and_fixtures import router as waiver_fixtures_router
from app.ingestion.fixtures import (
    load_league_fixture,
    load_players_from_csv,
    load_players_from_json,
    players_to_dataframe,
)
from app.math.waiver_optimizer import rank_waiver_adds


def _sample_players() -> list[dict]:
    return [
        {
            "player_id": 101, "name": "RosterCore",
            "pts": 22.0, "reb": 7.0, "ast": 6.0, "stl": 1.4, "blk": 0.7, "tpm": 2.5, "to": 2.6,
            "fgm": 8.0, "fga": 16.5, "ftm": 4.0, "fta": 4.8,
            "std_pts": 5.0, "std_reb": 2.0, "std_ast": 2.0, "std_stl": 0.9, "std_blk": 0.6, "std_tpm": 1.2, "std_to": 1.1,
            "std_fgm": 2.2, "std_fga": 3.5, "std_ftm": 1.5, "std_fta": 1.7,
        },
        {
            "player_id": 102, "name": "RosterDropCandidate",
            "pts": 9.0, "reb": 3.5, "ast": 2.0, "stl": 0.6, "blk": 0.3, "tpm": 1.0, "to": 1.8,
            "fgm": 3.4, "fga": 8.5, "ftm": 1.2, "fta": 1.7,
            "std_pts": 4.0, "std_reb": 1.5, "std_ast": 1.2, "std_stl": 0.6, "std_blk": 0.4, "std_tpm": 1.0, "std_to": 0.9,
            "std_fgm": 1.6, "std_fga": 2.8, "std_ftm": 0.9, "std_fta": 1.1,
        },
        {
            "player_id": 201, "name": "WaiverGem",
            "pts": 19.5, "reb": 6.5, "ast": 5.0, "stl": 1.6, "blk": 0.8, "tpm": 2.8, "to": 1.9,
            "fgm": 7.2, "fga": 14.5, "ftm": 3.5, "fta": 4.1,
            "std_pts": 4.5, "std_reb": 2.0, "std_ast": 1.8, "std_stl": 0.9, "std_blk": 0.6, "std_tpm": 1.2, "std_to": 1.0,
            "std_fgm": 2.0, "std_fga": 3.2, "std_ftm": 1.3, "std_fta": 1.5,
        },
        {
            "player_id": 202, "name": "WaiverBench",
            "pts": 10.0, "reb": 4.0, "ast": 2.2, "stl": 0.7, "blk": 0.4, "tpm": 1.1, "to": 1.7,
            "fgm": 3.8, "fga": 9.0, "ftm": 1.4, "fta": 1.9,
            "std_pts": 4.0, "std_reb": 1.6, "std_ast": 1.2, "std_stl": 0.6, "std_blk": 0.4, "std_tpm": 1.0, "std_to": 0.9,
            "std_fgm": 1.7, "std_fga": 2.9, "std_ftm": 1.0, "std_fta": 1.2,
        },
    ]


def test_csv_json_and_league_fixture_ingestion(tmp_path) -> None:
    players = _sample_players()

    json_file = tmp_path / "players.json"
    json_file.write_text(json.dumps({"players": players}), encoding="utf-8")
    loaded_json = load_players_from_json(json_file)
    assert len(loaded_json) == 4
    assert loaded_json[0]["player_id"] == 101

    csv_file = tmp_path / "players.csv"
    headers = list(players[0].keys())
    lines = [",".join(headers)]
    for p in players:
        lines.append(",".join(str(p[h]) for h in headers))
    csv_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    loaded_csv = load_players_from_csv(csv_file)
    assert len(loaded_csv) == 4
    assert loaded_csv[2]["name"] == "WaiverGem"

    league_file = tmp_path / "league.json"
    league_file.write_text(
        json.dumps(
            {
                "players": players,
                "roster_player_ids": [101, 102],
                "free_agent_player_ids": [201, 202],
                "punt_cats": ["to"],
            }
        ),
        encoding="utf-8",
    )
    fixture = load_league_fixture(league_file)
    assert fixture.roster_player_ids == [101, 102]
    assert fixture.free_agent_player_ids == [201, 202]
    assert fixture.punt_cats == ["to"]


def test_waiver_optimizer_ranks_best_add_and_drop() -> None:
    df = players_to_dataframe(_sample_players())
    recs = rank_waiver_adds(
        player_pool_stats=df,
        roster_player_ids=[101, 102],
        free_agent_player_ids=[201, 202],
        punt_cats=["to"],
        top_n=2,
        iterations=500,
        seed=42,
    )
    assert len(recs) == 2
    assert recs[0].rank == 1
    assert recs[0].add_player_id == 201
    assert recs[0].drop_player_id == 102
    assert recs[0].score > recs[1].score


def test_waiver_and_fixture_api_routes(tmp_path) -> None:
    players = _sample_players()
    league_file = tmp_path / "league.json"
    league_file.write_text(
        json.dumps(
            {
                "players": players,
                "roster_player_ids": [101, 102],
                "free_agent_player_ids": [201, 202],
                "punt_cats": ["to"],
            }
        ),
        encoding="utf-8",
    )

    app = FastAPI()
    app.include_router(waiver_fixtures_router)
    client = TestClient(app)

    load_resp = client.post(
        "/api/v1/fixtures/load",
        json={"path": str(league_file), "format": "league_json"},
    )
    assert load_resp.status_code == 200
    assert load_resp.json()["player_count"] == 4

    opt_resp = client.post(
        "/api/v1/waiver/optimize",
        json={
            "player_pool": players,
            "roster_player_ids": [101, 102],
            "free_agent_player_ids": [201, 202],
            "punt_cats": ["to"],
            "top_n": 3,
            "iterations": 500,
            "seed": 42,
        },
    )
    assert opt_resp.status_code == 200
    body = opt_resp.json()
    assert body["count"] == 3
    assert body["recommendations"][0]["add_player_id"] == 201


def test_waiver_optimizer_correlated_gp_schedule_advantage() -> None:
    players = [
        {
            "player_id": 101, "name": "RosterCore",
            "pts": 20.0, "reb": 6.5, "ast": 5.0, "stl": 1.3, "blk": 0.6, "tpm": 2.2, "to": 2.2,
            "fgm": 7.5, "fga": 15.5, "ftm": 3.5, "fta": 4.2,
            "std_pts": 5.0, "std_reb": 2.0, "std_ast": 1.8, "std_stl": 0.8, "std_blk": 0.5, "std_tpm": 1.1, "std_to": 1.0,
            "std_fgm": 2.2, "std_fga": 3.5, "std_ftm": 1.4, "std_fta": 1.6,
        },
        {
            "player_id": 102, "name": "RosterDrop",
            "pts": 12.0, "reb": 4.0, "ast": 2.5, "stl": 0.8, "blk": 0.4, "tpm": 1.2, "to": 1.6,
            "fgm": 4.5, "fga": 10.0, "ftm": 1.8, "fta": 2.2,
            "std_pts": 4.0, "std_reb": 1.5, "std_ast": 1.2, "std_stl": 0.6, "std_blk": 0.4, "std_tpm": 1.0, "std_to": 0.9,
            "std_fgm": 1.8, "std_fga": 3.0, "std_ftm": 1.0, "std_fta": 1.2,
        },
        {
            "player_id": 201, "name": "FourGameStreamer",
            "pts": 13.0, "reb": 4.5, "ast": 3.0, "stl": 0.9, "blk": 0.4, "tpm": 1.5, "to": 1.5,
            "fgm": 4.8, "fga": 10.2, "ftm": 2.0, "fta": 2.4,
            "std_pts": 4.0, "std_reb": 1.5, "std_ast": 1.2, "std_stl": 0.6, "std_blk": 0.4, "std_tpm": 1.0, "std_to": 0.9,
            "std_fgm": 1.8, "std_fga": 3.0, "std_ftm": 1.0, "std_fta": 1.2,
        },
        {
            "player_id": 202, "name": "TwoGameFA",
            "pts": 13.0, "reb": 4.5, "ast": 3.0, "stl": 0.9, "blk": 0.4, "tpm": 1.5, "to": 1.5,
            "fgm": 4.8, "fga": 10.2, "ftm": 2.0, "fta": 2.4,
            "std_pts": 4.0, "std_reb": 1.5, "std_ast": 1.2, "std_stl": 0.6, "std_blk": 0.4, "std_tpm": 1.0, "std_to": 0.9,
            "std_fgm": 1.8, "std_fga": 3.0, "std_ftm": 1.0, "std_fta": 1.2,
        },
    ]
    df = players_to_dataframe(players)
    recs = rank_waiver_adds(
        player_pool_stats=df,
        roster_player_ids=[101, 102],
        free_agent_player_ids=[201, 202],
        opponent_per_game_means={
            "pts": 15.0, "reb": 5.0, "ast": 3.5, "stl": 1.0, "blk": 0.5, "tpm": 1.8, "to": 1.8,
            "fgm": 5.5, "fga": 11.5, "ftm": 2.4, "fta": 3.0,
        },
        opponent_per_game_stds={
            "pts": 4.0, "reb": 1.5, "ast": 1.2, "stl": 0.6, "blk": 0.4, "tpm": 1.0, "to": 0.9,
            "fgm": 1.8, "fga": 3.0, "ftm": 1.0, "fta": 1.2,
        },
        player_scheduled_games={101: 3, 102: 3, 201: 4, 202: 2},
        use_correlated_gp=True,
        iterations=500,
        seed=42,
    )
    assert recs[0].add_player_id == 201
    assert recs[0].correlated_win_prob_delta is not None
    assert recs[0].projected_team_gp_after == 7.0
