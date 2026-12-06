from fastapi.testclient import TestClient

from app.main import app


def _sim_payload(label: str, week: int, a_pts: float = 115.0, b_pts: float = 108.0) -> dict:
    return {
        "team_a": {
            "means": {
                "pts": a_pts, "reb": 44.0, "ast": 26.0, "stl": 8.0, "blk": 5.0,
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
                "pts": b_pts, "reb": 42.0, "ast": 24.0, "stl": 7.5, "blk": 4.5,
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
        "matchup_label": label,
        "week_number": week,
        "persist": True,
    }


def test_matchup_audit_and_accuracy_summary(monkeypatch, tmp_path) -> None:
    db_path = tmp_path / "audit_test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_path}")

    with TestClient(app) as client:
        r1 = client.post("/api/v1/analytics/matchup/simulate", json=_sim_payload("Wk1 A", 1, 118.0, 105.0))
        assert r1.status_code == 200
        run1_id = r1.json()["run_id"]

        r2 = client.post("/api/v1/analytics/matchup/simulate", json=_sim_payload("Wk1 B", 1, 114.0, 108.0))
        assert r2.status_code == 200
        run2_id = r2.json()["run_id"]

        # 404 on unknown run_id
        missing = client.post(
            "/api/v1/analytics/matchup/99999/audit",
            json={"actual_cat_wins_a": 5.0},
        )
        assert missing.status_code == 404

        # Audit run 1 (Team A wins 6-3)
        audit1 = client.post(
            f"/api/v1/analytics/matchup/{run1_id}/audit",
            json={
                "actual_cat_wins_a": 6.0,
                "actual_category_outcomes_a": {
                    "pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 0.0, "blk": 1.0,
                    "tpm": 1.0, "fg_pct": 1.0, "ft_pct": 0.0, "to": 0.0,
                },
            },
        )
        assert audit1.status_code == 200
        m1 = audit1.json()["metrics"]
        assert m1["actual_won_a"] is True
        assert 0.0 <= m1["brier_score"] <= 1.0
        assert "pts" in m1["category_brier_scores"]

        # Audit run 2 (Team A loses 3-6)
        audit2 = client.post(
            f"/api/v1/analytics/matchup/{run2_id}/audit",
            json={"actual_cat_wins_a": 3.0, "actual_won_a": False},
        )
        assert audit2.status_code == 200

        summary = client.get("/api/v1/analytics/matchup/audit/summary?week_number=1")
        assert summary.status_code == 200
        s_body = summary.json()
        assert s_body["audited_count"] == 2
        assert 0.0 <= s_body["winner_accuracy"] <= 1.0
        assert s_body["mean_brier_score"] is not None
        assert s_body["mean_cat_wins_abs_error"] is not None
