FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/backend

WORKDIR /app

COPY backend/requirements.txt* /app/backend/
RUN pip install --no-cache-dir \
    fastapi \
    uvicorn[standard] \
    numpy \
    polars \
    "sqlalchemy[asyncio]" \
    asyncpg \
    pydantic

COPY backend/app /app/backend/app

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
