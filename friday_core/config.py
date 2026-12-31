"""Configuration settings loaded from environment variables and .env file using Pydantic Settings."""
from __future__ import annotations

from pathlib import Path
import secrets
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class FridayBaseSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


class DatabaseSettings(FridayBaseSettings):
    user: str = Field(default="friday", validation_alias="POSTGRES_USER")
    password: str = Field(default="friday_secure_pass", validation_alias="POSTGRES_PASSWORD")
    db: str = Field(default="friday", validation_alias="POSTGRES_DB")
    host: str = Field(default="127.0.0.1", validation_alias="POSTGRES_HOST")
    port: int = Field(default=5432, validation_alias="POSTGRES_PORT")

    @property
    def async_url(self) -> str:
        return f"postgresql+asyncpg://{self.user}:{self.password}@{self.host}:{self.port}/{self.db}"

    @property
    def sync_url(self) -> str:
        return f"postgresql+psycopg2://{self.user}:{self.password}@{self.host}:{self.port}/{self.db}"


class RedisSettings(FridayBaseSettings):
    host: str = Field(default="127.0.0.1", validation_alias="REDIS_HOST")
    port: int = Field(default=6379, validation_alias="REDIS_PORT")

    @property
    def url(self) -> str:
        return f"redis://{self.host}:{self.port}"


class SecuritySettings(FridayBaseSettings):
    jwt_secret: str = Field(default="friday_development_jwt_secret_key_change_me", validation_alias="JWT_SECRET")
    jwt_algorithm: str = Field(default="HS256", validation_alias="JWT_ALGORITHM")
    access_token_expire_minutes: int = Field(default=30, validation_alias="ACCESS_TOKEN_EXPIRE_MINUTES")
    refresh_token_expire_days: int = Field(default=7, validation_alias="REFRESH_TOKEN_EXPIRE_DAYS")
    pairing_code_ttl_secs: int = Field(default=300, validation_alias="PAIRING_CODE_TTL_SECS")


class PhoneSettings(FridayBaseSettings):
    port: int = Field(default=8765, validation_alias="PHONE_HUB_PORT")
    token: str = Field(default_factory=lambda: secrets.token_hex(16), validation_alias="PHONE_HUB_TOKEN")


class LiveKitSettings(FridayBaseSettings):
    api_key: str = Field(default="devkey", validation_alias="LIVEKIT_API_KEY")
    api_secret: str = Field(default="secret", validation_alias="LIVEKIT_API_SECRET")
    url: str = Field(default="http://localhost:7880", validation_alias="LIVEKIT_URL")


class ToolsSettings(FridayBaseSettings):
    sandbox_enabled: bool = Field(default=True, validation_alias="SANDBOX_ENABLED")
    sandbox_image: str = Field(default="python:3.11-slim", validation_alias="SANDBOX_IMAGE")
    auto_approve_r3: bool = Field(default=False, validation_alias="AUTO_APPROVE_R3")
    confirm_r2: bool = Field(default=True, validation_alias="CONFIRM_R2")
    sandbox_dir: str = Field(default="~/friday-sandbox", validation_alias="SANDBOX_DIR")
    shell_timeout: int = Field(default=240, validation_alias="SHELL_TIMEOUT")
    shell_output_limit: int = Field(default=6000, validation_alias="SHELL_OUTPUT_LIMIT")


class Settings(FridayBaseSettings):
    api_host: str = Field(default="127.0.0.1", validation_alias="API_HOST")
    api_port: int = Field(default=8000, validation_alias="API_PORT")
    allow_non_tailscale: bool = Field(default=False, validation_alias="ALLOW_NON_TAILSCALE")

    db: DatabaseSettings = DatabaseSettings()
    redis: RedisSettings = RedisSettings()
    security: SecuritySettings = SecuritySettings()
    phone: PhoneSettings = PhoneSettings()
    livekit: LiveKitSettings = LiveKitSettings()
    tools: ToolsSettings = ToolsSettings()




# Global settings instance
settings = Settings()
