from fastapi.testclient import TestClient

from app.main import app
from app.math.correlated_matchup import (
    RosterPlayerScheduleInput,
    simulate_correlated_gp_matchup,
)


def _sample_player(pid: int, name: str, gp: int, play_prob: float = 1.0) -> RosterPlayerScheduleInput:
    return RosterPlayerScheduleInput(
        player_id=pid,
        name=name,
        scheduled_games=gp,
        play_prob=play_prob,
        means={
            "pts": 18.0, "reb": 6.0, "ast": 4.0, "stl": 1.1, "blk": 0.6,
            "tpm": 2.0, "fgm": 6.8, "fga": 14.0, "ftm": 2.4, "fta": 3.0, "to": 2.0,
        },
        stds={
            "pts": 5.5, "reb": 2.2, "ast": 1.8, "stl": 0.7, "blk": 0.5,
            "tpm": 1.2, "fgm": 2.2, "fga": 3.5, "ftm": 1.4, "fta": 1.6, "to": 1.0,
        },
    )


def test_gp_advantage_boosts_expected_gp_and_win_prob() -> None:
    a_players = [_sample_player(1, "A1", 4), _sample_player(2, "A2", 4)]
    b_players = [_sample_player(3, "B1", 2), _sample_player(4, "B2", 2)]

    res = simulate_correlated_gp_matchup(
        team_a_players=a_players,
        team_b_players=b_players,
        iterations=1000,
        seed=42,
    )
    assert res.team_a_expected_gp == 8.0
    assert res.team_b_expected_gp == 4.0
    assert res.team_a_win_prob > res.team_b_win_prob
    assert abs((res.team_a_win_prob + res.team_b_win_prob + res.tie_prob) - 1.0) < 1e-6


def test_correlated_matchup_endpoint_and_play_prob(monkeypatch, tmp_path) -> None:
    db_path = tmp_path / "correlated_test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_path}")

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/analytics/matchup/simulate-correlated",
            json={
                "team_a_players": [
                    {
                        "player_id": 10,
                        "name": "Player A1",
                        "scheduled_games": 4,
                        "play_prob": 0.75,
                        "means": {"pts": 20.0, "fgm": 7.5, "fga": 15.0, "to": 2.2},
                        "stds": {"pts": 6.0, "fgm": 2.5, "fga": 4.0, "to": 1.1},
                    }
                ],
                "team_b_players": [
                    {
                        "player_id": 20,
                        "name": "Player B1",
                        "scheduled_games": 3,
                        "play_prob": 1.0,
                        "means": {"pts": 16.0, "fgm": 6.0, "fga": 13.0, "to": 1.8},
                        "stds": {"pts": 5.0, "fgm": 2.0, "fga": 3.5, "to": 1.0},
                    }
                ],
                "iterations": 800,
                "seed": 123,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["team_a_expected_gp"] == 3.0
        assert body["team_b_expected_gp"] == 3.0
        assert len(body["category_win_probs_a"]) == 9


def test_correlated_matchup_persistence_and_audit(monkeypatch, tmp_path) -> None:
    db_path = tmp_path / "correlated_persist_audit.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_path}")

    with TestClient(app) as client:
        sim_resp = client.post(
            "/api/v1/analytics/matchup/simulate-correlated",
            json={
                "team_a_players": [
                    {
                        "player_id": 1,
                        "name": "Star A",
                        "scheduled_games": 4,
                        "play_prob": 1.0,
                        "means": {"pts": 24.0, "reb": 7.0, "ast": 6.0, "fgm": 9.0, "fga": 18.0, "to": 2.2},
                        "stds": {"pts": 5.0, "reb": 2.0, "ast": 1.8, "fgm": 2.2, "fga": 3.5, "to": 1.0},
                    }
                ],
                "team_b_players": [
                    {
                        "player_id": 2,
                        "name": "Star B",
                        "scheduled_games": 3,
                        "play_prob": 1.0,
                        "means": {"pts": 18.0, "reb": 5.5, "ast": 4.0, "fgm": 6.8, "fga": 15.0, "to": 2.0},
                        "stds": {"pts": 5.0, "reb": 2.0, "ast": 1.6, "fgm": 2.0, "fga": 3.2, "to": 0.9},
                    }
                ],
                "iterations": 600,
                "seed": 42,
                "matchup_label": "Correlated Week 3",
                "week_number": 3,
                "persist": True,
            },
        )
        assert sim_resp.status_code == 200
        sim_body = sim_resp.json()
        run_id = sim_body["run_id"]
        assert run_id is not None

        audit_resp = client.post(
            f"/api/v1/analytics/matchup/{run_id}/audit",
            json={"actual_cat_wins_a": 6.0},
        )
        assert audit_resp.status_code == 200
        assert audit_resp.json()["run_id"] == run_id
        assert audit_resp.json()["actual_won_a"] is True

        summary_resp = client.get("/api/v1/analytics/matchup/audit/summary?week_number=3")
        assert summary_resp.status_code == 200
        assert summary_resp.json()["audited_count"] == 1
