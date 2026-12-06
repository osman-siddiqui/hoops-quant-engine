from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, DateTime, Float, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class PlayerProjectionRun(Base):
    __tablename__ = "player_projection_runs"
    __table_args__ = {"extend_existing": True}

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    player_id: Mapped[int] = mapped_column(Integer, index=True)
    player_name: Mapped[str] = mapped_column(String(120))
    punt_cats: Mapped[list[str]] = mapped_column(JSON, default=list)
    total_z: Mapped[float] = mapped_column(Float)
    punt_total_z: Mapped[float] = mapped_column(Float)
    z_breakdown: Mapped[dict[str, float]] = mapped_column(JSON)
    raw_stats: Mapped[dict[str, Any]] = mapped_column(JSON)


class MatchupSimulationRun(Base):
    __tablename__ = "matchup_simulation_runs"
    __table_args__ = {"extend_existing": True}

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    matchup_label: Mapped[str | None] = mapped_column(String(200), nullable=True)
    week_number: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    iterations: Mapped[int] = mapped_column(Integer)
    seed: Mapped[int] = mapped_column(Integer)
    team_a_gp: Mapped[int] = mapped_column(Integer)
    team_b_gp: Mapped[int] = mapped_column(Integer)
    team_a_win_prob: Mapped[float] = mapped_column(Float)
    team_b_win_prob: Mapped[float] = mapped_column(Float)
    tie_prob: Mapped[float] = mapped_column(Float)
    expected_cat_wins_a: Mapped[float] = mapped_column(Float)
    expected_cat_losses_a: Mapped[float] = mapped_column(Float)
    expected_cat_ties: Mapped[float] = mapped_column(Float)
    category_win_probs_a: Mapped[dict[str, float]] = mapped_column(JSON)
    inputs_payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    # Audit fields populated once actual matchup results are recorded
    actual_cat_wins_a: Mapped[float | None] = mapped_column(Float, nullable=True)
    actual_won_a: Mapped[bool | None] = mapped_column(nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)


class SwapEvaluationRun(Base):
    __tablename__ = "swap_evaluation_runs"
    __table_args__ = {"extend_existing": True}

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    added_player_ids: Mapped[list[int]] = mapped_column(JSON)
    dropped_player_ids: Mapped[list[int]] = mapped_column(JSON)
    punt_cats: Mapped[list[str]] = mapped_column(JSON, default=list)
    total_z_delta: Mapped[float] = mapped_column(Float)
    punt_z_delta: Mapped[float] = mapped_column(Float)
    category_z_deltas: Mapped[dict[str, float]] = mapped_column(JSON)
    pre_swap_win_prob: Mapped[float | None] = mapped_column(Float, nullable=True)
    post_swap_win_prob: Mapped[float | None] = mapped_column(Float, nullable=True)
    win_prob_delta: Mapped[float | None] = mapped_column(Float, nullable=True)
    expected_cat_wins_delta: Mapped[float | None] = mapped_column(Float, nullable=True)


class SeriesSimulationRun(Base):
    __tablename__ = "series_simulation_runs"
    __table_args__ = {"extend_existing": True}
    actual_team_a_series_wins: Mapped[float | None] = mapped_column(Float, nullable=True)
    actual_series_won_a: Mapped[bool | None] = mapped_column(nullable=True)
    audit_notes: Mapped[str | None] = mapped_column(String(256), nullable=True)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    series_label: Mapped[str | None] = mapped_column(String(128), nullable=True)
    start_week: Mapped[int | None] = mapped_column(Integer, nullable=True)
    weeks_count: Mapped[int] = mapped_column(Integer, nullable=False)
    iterations: Mapped[int] = mapped_column(Integer, nullable=False)
    seed: Mapped[int] = mapped_column(Integer, nullable=False)
    team_a_series_win_prob: Mapped[float] = mapped_column(Float, nullable=False)
    team_b_series_win_prob: Mapped[float] = mapped_column(Float, nullable=False)
    series_tie_prob: Mapped[float] = mapped_column(Float, nullable=False)
    team_a_sweep_prob: Mapped[float] = mapped_column(Float, nullable=False)
    expected_team_a_series_wins: Mapped[float] = mapped_column(Float, nullable=False)
    expected_team_b_series_wins: Mapped[float] = mapped_column(Float, nullable=False)
    expected_series_ties: Mapped[float] = mapped_column(Float, nullable=False)
    weekly_outcomes: Mapped[list[dict]] = mapped_column(JSON, nullable=False)
    inputs_payload: Mapped[dict | None] = mapped_column(JSON, nullable=True)
