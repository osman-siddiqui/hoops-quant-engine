from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yahoo_fantasy_api as yfa
from yahoo_oauth import OAuth2

from app.core.config import settings

logger = logging.getLogger(__name__)

DEFAULT_TOKEN_PATH = Path("oauth2.json")


@dataclass(frozen=True)
class RosterPlayerDTO:
    yahoo_player_key: str
    yahoo_player_id: int
    full_name: str
    eligible_positions: list[str]
    selected_position: str
    status: str | None


@dataclass(frozen=True)
class TeamRosterDTO:
    yahoo_team_key: str
    team_name: str
    manager_name: str | None
    is_owned_by_current_login: bool
    players: list[RosterPlayerDTO]


class YahooFantasyClient:
    """Wrapper around yahoo_oauth + yahoo_fantasy_api for H2H 9-Cat NBA leagues."""

    def __init__(self, league_key: str, token_file: Path = DEFAULT_TOKEN_PATH) -> None:
        self.league_key = league_key
        self.token_file = token_file
        self._oauth = self._init_oauth()
        self._game = yfa.Game(self._oauth, "nba")
        self._league = self._game.to_league(self.league_key)

    def _init_oauth(self) -> OAuth2:
        """
        Initializes OAuth2 from existing token file or bootstraps it from env credentials.
        On first run, yahoo_oauth opens a browser prompt for the Yahoo verifier code
        and persists access_token + refresh_token to `oauth2.json`.
        """
        if not self.token_file.exists():
            if not settings.yahoo_client_id or not settings.yahoo_client_secret:
                raise ValueError("YAHOO_CLIENT_ID and YAHOO_CLIENT_SECRET must be set in .env")
            bootstrap_payload = {
                "consumer_key": settings.yahoo_client_id,
                "consumer_secret": settings.yahoo_client_secret,
            }
            self.token_file.write_text(json.dumps(bootstrap_payload, indent=2))

        sc = OAuth2(None, None, from_file=str(self.token_file))
        if not sc.token_is_valid():
            sc.refresh_access_token()
        return sc

    def get_league_settings(self) -> dict[str, Any]:
        """Returns league metadata, scoring categories, and active roster slot counts."""
        raw_settings = self._league.settings()
        return {
            "league_key": self.league_key,
            "name": raw_settings.get("name"),
            "season": int(raw_settings.get("season", 2026)),
            "num_teams": int(raw_settings.get("num_teams", 12)),
            "scoring_type": raw_settings.get("scoring_type"),
            "roster_positions": self._league.positions(),
            "stat_categories": self._league.stat_categories(),
        }

    def fetch_all_rosters(self, target_date: date | None = None) -> list[TeamRosterDTO]:
        """Fetches every team's roster for a given date (defaults to today)."""
        teams_dict: dict[str, dict[str, Any]] = self._league.teams()
        results: list[TeamRosterDTO] = []

        for team_key, team_meta in teams_dict.items():
            team_obj = self._league.to_team(team_key)
            raw_roster = team_obj.roster(day=target_date) if target_date else team_obj.roster()

            parsed_players = [
                RosterPlayerDTO(
                    yahoo_player_key=f"nba.p.{p['player_id']}",
                    yahoo_player_id=int(p["player_id"]),
                    full_name=p["name"],
                    eligible_positions=p.get("eligible_positions", []),
                    selected_position=p.get("selected_position", "BN"),
                    status=p.get("status") or None,
                )
                for p in raw_roster
            ]

            managers = team_meta.get("managers", [])
            manager_name = (
                managers[0].get("manager", {}).get("nickname")
                if managers and isinstance(managers[0], dict)
                else None
            )

            results.append(
                TeamRosterDTO(
                    yahoo_team_key=team_key,
                    team_name=team_meta.get("name", team_key),
                    manager_name=manager_name,
                    is_owned_by_current_login=bool(team_meta.get("is_owned_by_current_login", 0)),
                    players=parsed_players,
                )
            )

        return results

    def fetch_weekly_matchups(self, week: int | None = None) -> dict[str, Any]:
        """
        Pulls raw H2H scoreboard matchups for a specific week (or current week if None).
        Includes live/final 9-cat team totals and category winners.
        """
        target_week = week or self._league.current_week()
        return {
            "week": target_week,
            "scoreboard": self._league.matchups(week=target_week),
        }

    def fetch_free_agents(self, position: str = "Util") -> list[dict[str, Any]]:
        """Pulls available free agents + waiver players for the waiver optimizer."""
        free_agents = self._league.free_agents(position)
        waivers = self._league.waivers()
        return free_agents + waivers
