# backend/app/models/entities.py
from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


class Player(Base):
    __tablename__ = "players"

    id: Mapped[int] = mapped_column(primary_key=True)
    nba_player_id: Mapped[int] = mapped_column(Integer, unique=True, index=True)
    yahoo_player_key: Mapped[str | None] = mapped_column(String(32), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(120), index=True)
    team_abbr: Mapped[str | None] = mapped_column(String(10))
    positions: Mapped[list[str]] = mapped_column(JSONB, default=list)  # e.g. ["PG", "SG"]
    injury_status: Mapped[str | None] = mapped_column(String(32))  # e.g. "ACTIVE", "DTD", "OUT"
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    game_logs: Mapped[list["NbaPlayerGameLog"]] = relationship(back_populates="player")
    roster_entries: Mapped[list["YahooRosterEntry"]] = relationship(back_populates="player")


class NbaPlayerGameLog(Base):
    __tablename__ = "nba_player_game_logs"
    __table_args__ = (
        UniqueConstraint("player_id", "nba_game_id", name="uq_player_nba_game"),
        Index("ix_game_logs_player_date", "player_id", "game_date"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    player_id: Mapped[int] = mapped_column(ForeignKey("players.id", ondelete="CASCADE"), index=True)
    nba_game_id: Mapped[str] = mapped_column(String(24), index=True)
    season: Mapped[str] = mapped_column(String(16), index=True)  # e.g. "2026-27"
    game_date: Mapped[date] = mapped_column(Date, index=True)
    opponent_abbr: Mapped[str] = mapped_column(String(10))
    is_home: Mapped[bool] = mapped_column(Boolean, default=True)
    did_not_play: Mapped[bool] = mapped_column(Boolean, default=False)

    # Core 9-cat stats + volume components for weighted FG% / FT%
    minutes: Mapped[Decimal] = mapped_column(Numeric(5, 1), default=Decimal("0.0"))
    fgm: Mapped[int] = mapped_column(Integer, default=0)
    fga: Mapped[int] = mapped_column(Integer, default=0)
    ftm: Mapped[int] = mapped_column(Integer, default=0)
    fta: Mapped[int] = mapped_column(Integer, default=0)
    tpm: Mapped[int] = mapped_column(Integer, default=0)  # 3PM
    rebounds: Mapped[int] = mapped_column(Integer, default=0)
    assists: Mapped[int] = mapped_column(Integer, default=0)
    steals: Mapped[int] = mapped_column(Integer, default=0)
    blocks: Mapped[int] = mapped_column(Integer, default=0)
    turnovers: Mapped[int] = mapped_column(Integer, default=0)
    points: Mapped[int] = mapped_column(Integer, default=0)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    player: Mapped["Player"] = relationship(back_populates="game_logs")


class YahooLeague(Base):
    __tablename__ = "yahoo_leagues"

    id: Mapped[int] = mapped_column(primary_key=True)
    yahoo_league_key: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(150))
    season_year: Mapped[int] = mapped_column(Integer)
    num_teams: Mapped[int] = mapped_column(Integer)
    scoring_type: Mapped[str] = mapped_column(String(32), default="head")  # H2H 9-cat
    roster_positions: Mapped[list[str]] = mapped_column(JSONB, default=list)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    teams: Mapped[list["YahooTeam"]] = relationship(back_populates="league")
    matchups: Mapped[list["MatchupPredictionSnapshot"]] = relationship(back_populates="league")


class YahooTeam(Base):
    __tablename__ = "yahoo_teams"
    __table_args__ = (
        UniqueConstraint("league_id", "yahoo_team_key", name="uq_league_yahoo_team"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    league_id: Mapped[int] = mapped_column(ForeignKey("yahoo_leagues.id", ondelete="CASCADE"), index=True)
    yahoo_team_key: Mapped[str] = mapped_column(String(64), index=True)
    team_name: Mapped[str] = mapped_column(String(150))
    manager_name: Mapped[str | None] = mapped_column(String(120))
    is_user_team: Mapped[bool] = mapped_column(Boolean, default=False)

    league: Mapped["YahooLeague"] = relationship(back_populates="teams")
    roster_entries: Mapped[list["YahooRosterEntry"]] = relationship(back_populates="team")


class YahooRosterEntry(Base):
    __tablename__ = "yahoo_roster_entries"
    __table_args__ = (
        UniqueConstraint("team_id", "player_id", "snapshot_date", name="uq_team_player_snapshot"),
        Index("ix_roster_snapshot_date", "snapshot_date"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("yahoo_teams.id", ondelete="CASCADE"), index=True)
    player_id: Mapped[int] = mapped_column(ForeignKey("players.id", ondelete="CASCADE"), index=True)
    snapshot_date: Mapped[date] = mapped_column(Date)
    selected_position: Mapped[str] = mapped_column(String(16))  # e.g. "PG", "UTIL", "BN", "IL"

    team: Mapped["YahooTeam"] = relationship(back_populates="roster_entries")
    player: Mapped["Player"] = relationship(back_populates="roster_entries")


class MatchupPredictionSnapshot(Base):
    """Frozen pre-game/pre-week probabilistic forecast for calibration auditing."""

    __tablename__ = "matchup_prediction_snapshots"
    __table_args__ = (
        UniqueConstraint(
            "league_id", "matchup_week", "team_a_id", "team_b_id", "model_version", "snapshot_kind",
            name="uq_matchup_snapshot",
        ),
        Index("ix_snapshot_week_kind", "matchup_week", "snapshot_kind"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    league_id: Mapped[int] = mapped_column(ForeignKey("yahoo_leagues.id", ondelete="CASCADE"), index=True)
    matchup_week: Mapped[int] = mapped_column(Integer, index=True)
    team_a_id: Mapped[int] = mapped_column(ForeignKey("yahoo_teams.id", ondelete="CASCADE"))
    team_b_id: Mapped[int] = mapped_column(ForeignKey("yahoo_teams.id", ondelete="CASCADE"))

    model_version: Mapped[str] = mapped_column(String(64), index=True)  # e.g. "v1.0-mc10k-r14"
    snapshot_kind: Mapped[str] = mapped_column(String(24))  # "WEEK_START" or "DAILY_INTRADAY"
    num_simulations: Mapped[int] = mapped_column(Integer, default=10000)
    captured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    # Win probabilities (0.0 to 1.0) for team_a across all 9 categories + expected category wins
    category_win_probs: Mapped[dict[str, float]] = mapped_column(JSONB)
    expected_cat_wins_a: Mapped[Decimal] = mapped_column(Numeric(4, 2))
    projected_totals_a: Mapped[dict[str, float]] = mapped_column(JSONB)
    projected_totals_b: Mapped[dict[str, float]] = mapped_column(JSONB)

    actual_outcome: Mapped["MatchupActualResult | None"] = relationship(
        back_populates="snapshot", uselist=False
    )
    league: Mapped["YahooLeague"] = relationship(back_populates="matchups")


class MatchupActualResult(Base):
    """Final matchup box scores & per-category outcomes used to compute hit rate and Brier score."""

    __tablename__ = "matchup_actual_results"

    id: Mapped[int] = mapped_column(primary_key=True)
    snapshot_id: Mapped[int] = mapped_column(
        ForeignKey("matchup_prediction_snapshots.id", ondelete="CASCADE"), unique=True
    )
    actual_totals_a: Mapped[dict[str, float]] = mapped_column(JSONB)
    actual_totals_b: Mapped[dict[str, float]] = mapped_column(JSONB)
    # 1.0 = team_a won cat, 0.5 = tie, 0.0 = team_a lost cat
    category_outcomes_a: Mapped[dict[str, float]] = mapped_column(JSONB)
    actual_cat_wins_a: Mapped[Decimal] = mapped_column(Numeric(4, 2))
    brier_score_mean: Mapped[Decimal | None] = mapped_column(Numeric(6, 4))
    settled_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    snapshot: Mapped["MatchupPredictionSnapshot"] = relationship(back_populates="actual_outcome")