from fastapi.testclient import TestClient

from app.main import app
from app.math.correlated_matchup import RosterPlayerScheduleInput
from app.math.series_simulator import WeeklyMatchupSchedule, simulate_multi_week_series


def _player(pid: int, name: str, gp: int, pts: float = 18.0) -> RosterPlayerScheduleInput:
    return RosterPlayerScheduleInput(
        player_id=pid,
        name=name,
        scheduled_games=gp,
        play_prob=1.0,
        means={
            "pts": pts, "reb": 6.0, "ast": 4.5, "stl": 1.2, "blk": 0.6,
            "tpm": 2.0, "fgm": 6.8, "fga": 14.5, "ftm": 2.8, "fta": 3.4, "to": 2.0,
        },
        stds={
            "pts": 5.0, "reb": 2.0, "ast": 1.6, "stl": 0.7, "blk": 0.5,
            "tpm": 1.1, "fgm": 2.0, "fga": 3.2, "ftm": 1.2, "fta": 1.5, "to": 0.9,
        },
    )


def test_multi_week_series_cumulative_probabilities() -> None:
    weeks = [
        WeeklyMatchupSchedule(
            week_number=4,
            matchup_label="Week 4",
            team_a_players=[_player(1, "A1", 4, 22.0)],
            team_b_players=[_player(2, "B1", 3, 17.0)],
        ),
        WeeklyMatchupSchedule(
            week_number=5,
            matchup_label="Week 5",
            team_a_players=[_player(1, "A1", 2, 22.0)],
            team_b_players=[_player(2, "B1", 4, 17.0)],
        ),
        WeeklyMatchupSchedule(
            week_number=6,
            matchup_label="Week 6",
            team_a_players=[_player(1, "A1", 4, 22.0)],
            team_b_players=[_player(2, "B1", 3, 17.0)],
        ),
    ]
    res = simulate_multi_week_series(weeks, iterations=800, seed=42)
    assert res.weeks_count == 3
    assert len(res.weekly_outcomes) == 3
    assert abs((res.team_a_series_win_prob + res.team_b_series_win_prob + res.series_tie_prob) - 1.0) < 1e-6
    assert res.weekly_outcomes[2].cumulative_sweep_prob_a <= res.weekly_outcomes[0].cumulative_sweep_prob_a


def test_simulate_series_endpoint(monkeypatch, tmp_path) -> None:
    db_path = tmp_path / "series_test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_path}")

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/analytics/matchup/simulate-series",
            json={
                "weeks": [
                    {
                        "week_number": 4,
                        "matchup_label": "Wk 4",
                        "team_a_players": [
                            {
                                "player_id": 1, "name": "A1", "scheduled_games": 4, "play_prob": 1.0,
                                "means": {"pts": 21.0, "fgm": 7.8, "fga": 16.0, "to": 2.0},
                                "stds": {"pts": 5.0, "fgm": 2.0, "fga": 3.2, "to": 0.9},
                            }
                        ],
                        "team_b_players": [
                            {
                                "player_id": 2, "name": "B1", "scheduled_games": 3, "play_prob": 1.0,
                                "means": {"pts": 17.0, "fgm": 6.2, "fga": 14.0, "to": 2.0},
                                "stds": {"pts": 5.0, "fgm": 2.0, "fga": 3.2, "to": 0.9},
                            }
                        ],
                    },
                    {
                        "week_number": 5,
                        "matchup_label": "Wk 5",
                        "team_a_players": [
                            {
                                "player_id": 1, "name": "A1", "scheduled_games": 3, "play_prob": 1.0,
                                "means": {"pts": 21.0, "fgm": 7.8, "fga": 16.0, "to": 2.0},
                                "stds": {"pts": 5.0, "fgm": 2.0, "fga": 3.2, "to": 0.9},
                            }
                        ],
                        "team_b_players": [
                            {
                                "player_id": 2, "name": "B1", "scheduled_games": 4, "play_prob": 1.0,
                                "means": {"pts": 17.0, "fgm": 6.2, "fga": 14.0, "to": 2.0},
                                "stds": {"pts": 5.0, "fgm": 2.0, "fga": 3.2, "to": 0.9},
                            }
                        ],
                    },
                ],
                "iterations": 600,
                "seed": 42,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["weeks_count"] == 2
        assert len(body["weekly_outcomes"]) == 2


def test_simulate_series_persistence_and_retrieval(monkeypatch, tmp_path) -> None:
    db_path = tmp_path / "series_persist.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_path}")

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/analytics/matchup/simulate-series",
            json={
                "series_label": "Playoff Push Weeks 4-5",
                "start_week": 4,
                "persist": True,
                "iterations": 500,
                "seed": 42,
                "weeks": [
                    {
                        "week_number": 4,
                        "matchup_label": "Wk 4",
                        "team_a_players": [
                            {
                                "player_id": 1, "name": "A1", "scheduled_games": 4, "play_prob": 1.0,
                                "means": {"pts": 22.0, "fgm": 8.0, "fga": 16.0, "to": 2.0},
                                "stds": {"pts": 5.0, "fgm": 2.0, "fga": 3.2, "to": 0.9},
                            }
                        ],
                        "team_b_players": [
                            {
                                "player_id": 2, "name": "B1", "scheduled_games": 3, "play_prob": 1.0,
                                "means": {"pts": 17.0, "fgm": 6.2, "fga": 14.0, "to": 2.0},
                                "stds": {"pts": 5.0, "fgm": 2.0, "fga": 3.2, "to": 0.9},
                            }
                        ],
                    },
                    {
                        "week_number": 5,
                        "matchup_label": "Wk 5",
                        "team_a_players": [
                            {
                                "player_id": 1, "name": "A1", "scheduled_games": 3, "play_prob": 1.0,
                                "means": {"pts": 22.0, "fgm": 8.0, "fga": 16.0, "to": 2.0},
                                "stds": {"pts": 5.0, "fgm": 2.0, "fga": 3.2, "to": 0.9},
                            }
                        ],
                        "team_b_players": [
                            {
                                "player_id": 2, "name": "B1", "scheduled_games": 4, "play_prob": 1.0,
                                "means": {"pts": 17.0, "fgm": 6.2, "fga": 14.0, "to": 2.0},
                                "stds": {"pts": 5.0, "fgm": 2.0, "fga": 3.2, "to": 0.9},
                            }
                        ],
                    },
                ],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["series_id"] is not None
        series_id = body["series_id"]

        fetched = client.get(f"/api/v1/analytics/matchup/series/{series_id}")
        assert fetched.status_code == 200
        fetched_body = fetched.json()
        assert fetched_body["series_label"] == "Playoff Push Weeks 4-5"
        assert len(fetched_body["weekly_outcomes"]) == 2
        assert "cumulative_majority_win_prob_a" in fetched_body["weekly_outcomes"][0]


def test_series_audit_and_summary_endpoint(monkeypatch, tmp_path) -> None:
    db_path = tmp_path / "series_audit.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_path}")

    with TestClient(app) as client:
        sim_resp = client.post(
            "/api/v1/analytics/matchup/simulate-series",
            json={
                "series_label": "Audit Series Wks 1-2",
                "start_week": 1,
                "persist": True,
                "iterations": 500,
                "seed": 42,
                "weeks": [
                    {
                        "week_number": 1,
                        "matchup_label": "Wk 1",
                        "team_a_players": [
                            {
                                "player_id": 1, "name": "A1", "scheduled_games": 4, "play_prob": 1.0,
                                "means": {"pts": 23.0, "fgm": 8.4, "fga": 16.5, "to": 2.0},
                                "stds": {"pts": 5.0, "fgm": 2.0, "fga": 3.2, "to": 0.9},
                            }
                        ],
                        "team_b_players": [
                            {
                                "player_id": 2, "name": "B1", "scheduled_games": 3, "play_prob": 1.0,
                                "means": {"pts": 16.5, "fgm": 6.0, "fga": 14.0, "to": 2.1},
                                "stds": {"pts": 5.0, "fgm": 2.0, "fga": 3.2, "to": 0.9},
                            }
                        ],
                    },
                    {
                        "week_number": 2,
                        "matchup_label": "Wk 2",
                        "team_a_players": [
                            {
                                "player_id": 1, "name": "A1", "scheduled_games": 4, "play_prob": 1.0,
                                "means": {"pts": 23.0, "fgm": 8.4, "fga": 16.5, "to": 2.0},
                                "stds": {"pts": 5.0, "fgm": 2.0, "fga": 3.2, "to": 0.9},
                            }
                        ],
                        "team_b_players": [
                            {
                                "player_id": 2, "name": "B1", "scheduled_games": 3, "play_prob": 1.0,
                                "means": {"pts": 16.5, "fgm": 6.0, "fga": 14.0, "to": 2.1},
                                "stds": {"pts": 5.0, "fgm": 2.0, "fga": 3.2, "to": 0.9},
                            }
                        ],
                    },
                ],
            },
        )
        assert sim_resp.status_code == 200
        series_id = sim_resp.json()["series_id"]

        audit_resp = client.post(
            f"/api/v1/analytics/matchup/series/{series_id}/audit",
            json={"actual_team_a_series_wins": 2.0, "audit_notes": "Clean 2-0 sweep"},
        )
        assert audit_resp.status_code == 200
        audit_body = audit_resp.json()
        assert audit_body["actual_series_won_a"] is True
        assert "brier_score" in audit_body["metrics"]
        assert "series_wins_abs_error" in audit_body["metrics"]

        summary_resp = client.get("/api/v1/analytics/matchup/series/audit/summary?start_week=1")
        assert summary_resp.status_code == 200
        summary_body = summary_resp.json()
        assert summary_body["audited_count"] == 1
        assert summary_body["winner_accuracy"] in (0.0, 1.0)
