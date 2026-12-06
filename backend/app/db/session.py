from __future__ import annotations

import os
from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase


DEFAULT_DATABASE_URL = (
    "postgresql+asyncpg://postgres:postgres@localhost:5432/hoops_quant"
)


def get_database_url() -> str:
    url = os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL).strip()
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
    return url


class Base(DeclarativeBase):
    pass


_engine_cache: dict[str, AsyncEngine] = {}
_factory_cache: dict[str, async_sessionmaker[AsyncSession]] = {}


def get_engine(database_url: str | None = None) -> AsyncEngine:
    resolved_url = (database_url or get_database_url()).strip()
    if resolved_url not in _engine_cache:
        _engine_cache[resolved_url] = create_async_engine(
            resolved_url,
            pool_pre_ping=True,
            echo=False,
        )
    return _engine_cache[resolved_url]


def get_session_factory(
    database_url: str | None = None,
) -> async_sessionmaker[AsyncSession]:
    resolved_url = (database_url or get_database_url()).strip()
    if resolved_url not in _factory_cache:
        _factory_cache[resolved_url] = async_sessionmaker(
            bind=get_engine(resolved_url),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _factory_cache[resolved_url]


async def dispose_all_engines() -> None:
    for eng in list(_engine_cache.values()):
        await eng.dispose()
    _engine_cache.clear()
    _factory_cache.clear()


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    factory = get_session_factory()
    async with factory() as session:
        yield session
