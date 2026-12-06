from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes.analytics import router as analytics_router
from app.api.routes.waiver_and_fixtures import router as waiver_fixtures_router
from app.db.models import Base
from app.db.session import dispose_all_engines, get_engine


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    eng = get_engine()
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        yield
    finally:
        await dispose_all_engines()


app = FastAPI(
    title="Hoops Quant Engine",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(analytics_router)
app.include_router(waiver_fixtures_router)


@app.get("/health")
async def healthcheck() -> dict[str, str]:
    return {"status": "ok"}
