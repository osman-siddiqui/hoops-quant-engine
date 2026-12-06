from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.api.routes.analytics import (
    CorrelationPairOverride,
    PlayerStatInput,
    RosterPlayerSchedulePayload,
    TeamProjectionInput,
)
from app.ingestion.fixtures import (
    load_league_fixture,
    load_players_from_csv,
    load_players_from_json,
    players_to_dataframe,
)
from app.math.correlated_matchup import RosterPlayerScheduleInput
from app.math.waiver_optimizer import rank_waiver_adds


router = APIRouter(prefix="/api/v1", tags=["waiver-and-fixtures"])


class FixtureLoadRequest(BaseModel):
    path: str = Field(..., min_length=1)
    format: str = Field(default="auto", pattern="^(auto|json|csv|league_json)$")


class WaiverOptimizeRequest(BaseModel):
    player_pool: list[PlayerStatInput] = Field(..., min_length=1)
    roster_player_ids: list[int] = Field(..., min_length=1)
    free_agent_player_ids: list[int] = Field(..., min_length=1)
    allowed_drop_player_ids: list[int] | None = None
    punt_cats: list[str] | None = None
    top_n: int = Field(default=5, ge=1, le=50)
    team_games_played: int = Field(default=35, ge=0)
    opponent: TeamProjectionInput | None = None
    opponent_players: list[RosterPlayerSchedulePayload] | None = None
    player_scheduled_games: dict[int, int] | None = None
    player_play_probs: dict[int, float] | None = None
    default_scheduled_games: int = Field(default=3, ge=0, le=7)
    default_play_prob: float = Field(default=1.0, ge=0.0, le=1.0)
    correlation_overrides: list[CorrelationPairOverride] | None = None
    use_correlated_gp: bool = True
    iterations: int = Field(default=3_000, ge=100, le=250_000)
    seed: int = 42


@router.post("/fixtures/load")
def load_fixture_endpoint(req: FixtureLoadRequest) -> dict:
    try:
        fmt = req.format.lower()
        if fmt == "auto":
            if req.path.lower().endswith(".csv"):
                fmt = "csv"
            else:
                fmt = "league_json"

        if fmt == "csv":
            players = load_players_from_csv(req.path)
            return {"format": "csv", "player_count": len(players), "players": players}
        if fmt == "json":
            players = load_players_from_json(req.path)
            return {"format": "json", "player_count": len(players), "players": players}

        fixture = load_league_fixture(req.path)
        return {
            "format": "league_json",
            "player_count": len(fixture.players),
            "roster_player_ids": fixture.roster_player_ids,
            "free_agent_player_ids": fixture.free_agent_player_ids,
            "punt_cats": fixture.punt_cats,
            "players": fixture.players,
        }
    except (FileNotFoundError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/waiver/optimize")
def optimize_waiver_endpoint(req: WaiverOptimizeRequest) -> dict:
    try:
        df = players_to_dataframe([p.model_dump() for p in req.player_pool])
        opp_players = (
            [RosterPlayerScheduleInput(**p.model_dump()) for p in req.opponent_players]
            if req.opponent_players
            else None
        )
        overrides = {
            (item.stat_a.lower(), item.stat_b.lower()): item.rho
            for item in (req.correlation_overrides or [])
        }
        recs = rank_waiver_adds(
            player_pool_stats=df,
            roster_player_ids=req.roster_player_ids,
            free_agent_player_ids=req.free_agent_player_ids,
            allowed_drop_player_ids=req.allowed_drop_player_ids,
            punt_cats=req.punt_cats,
            top_n=req.top_n,
            team_games_played=req.team_games_played,
            opponent_per_game_means=req.opponent.means if req.opponent else None,
            opponent_per_game_stds=req.opponent.stds if req.opponent else None,
            opponent_games_played=req.opponent.games_played if req.opponent else 35,
            player_scheduled_games=req.player_scheduled_games,
            player_play_probs=req.player_play_probs,
            default_scheduled_games=req.default_scheduled_games,
            default_play_prob=req.default_play_prob,
            opponent_players=opp_players,
            correlation_overrides=overrides or None,
            use_correlated_gp=req.use_correlated_gp,
            iterations=req.iterations,
            seed=req.seed,
        )
        return {
            "count": len(recs),
            "recommendations": [
                {
                    "rank": r.rank,
                    "add_player_id": r.add_player_id,
                    "add_player_name": r.add_player_name,
                    "drop_player_id": r.drop_player_id,
                    "drop_player_name": r.drop_player_name,
                    "score": r.score,
                    "total_z_delta": r.swap.total_z_delta,
                    "punt_z_delta": r.swap.punt_z_delta,
                    "win_prob_delta": r.swap.win_prob_delta,
                    "expected_cat_wins_delta": r.swap.expected_cat_wins_delta,
                    "correlated_win_prob_before": r.correlated_win_prob_before,
                    "correlated_win_prob_after": r.correlated_win_prob_after,
                    "correlated_win_prob_delta": r.correlated_win_prob_delta,
                    "correlated_expected_cat_wins_delta": r.correlated_expected_cat_wins_delta,
                    "projected_team_gp_after": r.projected_team_gp_after,
                }
                for r in recs
            ],
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
