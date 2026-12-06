from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl


NUMERIC_STAT_COLUMNS = (
    "pts", "reb", "ast", "stl", "blk", "tpm", "to",
    "fgm", "fga", "ftm", "fta",
    "std_pts", "std_reb", "std_ast", "std_stl", "std_blk", "std_tpm", "std_to",
    "std_fgm", "std_fga", "std_ftm", "std_fta",
)


@dataclass(frozen=True)
class LeagueFixture:
    players: list[dict[str, Any]]
    roster_player_ids: list[int]
    free_agent_player_ids: list[int]
    punt_cats: list[str] = field(default_factory=list)


def _normalize_player_row(row: dict[str, Any]) -> dict[str, Any]:
    if "player_id" not in row or "name" not in row:
        raise ValueError("Each player record must include 'player_id' and 'name'")

    normalized: dict[str, Any] = {
        "player_id": int(row["player_id"]),
        "name": str(row["name"]).strip(),
    }
    for col in NUMERIC_STAT_COLUMNS:
        val = row.get(col, 0.0)
        normalized[col] = 0.0 if val in (None, "") else float(val)
    return normalized


def load_players_from_json(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    raw_players = payload["players"] if isinstance(payload, dict) and "players" in payload else payload
    if not isinstance(raw_players, list) or not raw_players:
        raise ValueError(f"No player records found in JSON fixture: {file_path}")
    return [_normalize_player_row(r) for r in raw_players]


def load_players_from_csv(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = [_normalize_player_row(dict(r)) for r in reader]
    if not rows:
        raise ValueError(f"No player records found in CSV fixture: {file_path}")
    return rows


def load_league_fixture(path: str | Path) -> LeagueFixture:
    file_path = Path(path)
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "players" not in data:
        raise ValueError(f"League fixture must be a JSON object with 'players': {file_path}")

    players = [_normalize_player_row(r) for r in data["players"]]
    pool_ids = {p["player_id"] for p in players}

    roster_ids = [int(pid) for pid in data.get("roster_player_ids", [])]
    missing_roster = [pid for pid in roster_ids if pid not in pool_ids]
    if missing_roster:
        raise ValueError(f"Roster player IDs missing from player pool: {missing_roster}")

    if "free_agent_player_ids" in data and data["free_agent_player_ids"] is not None:
        fa_ids = [int(pid) for pid in data["free_agent_player_ids"]]
    else:
        roster_set = set(roster_ids)
        fa_ids = [p["player_id"] for p in players if p["player_id"] not in roster_set]

    missing_fa = [pid for pid in fa_ids if pid not in pool_ids]
    if missing_fa:
        raise ValueError(f"Free-agent player IDs missing from player pool: {missing_fa}")

    punt_cats = [str(c).strip().lower() for c in data.get("punt_cats", []) if str(c).strip()]
    return LeagueFixture(
        players=players,
        roster_player_ids=roster_ids,
        free_agent_player_ids=fa_ids,
        punt_cats=punt_cats,
    )


def players_to_dataframe(players: list[dict[str, Any]]) -> pl.DataFrame:
    if not players:
        raise ValueError("players list cannot be empty")
    return pl.DataFrame([_normalize_player_row(p) for p in players])
