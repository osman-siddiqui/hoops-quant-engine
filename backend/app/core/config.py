# backend/app/core/config.py
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Hoops Quant Engine"
    environment: str = "dev"
    database_url: str = "postgresql+asyncpg://hoops:hoops_dev_password@localhost:5432/hoops_quant"
    yahoo_client_id: str | None = None
    yahoo_client_secret: str | None = None

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()