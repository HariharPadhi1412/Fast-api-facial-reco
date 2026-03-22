"""
config/settings.py
──────────────────
Centralised settings loaded from environment / .env file.
All tuneable parameters live here — never hardcoded in business logic.
"""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ───────────────────────────────────────────
    app_env: str = Field(default="development")
    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=8000)
    app_workers: int = Field(default=2)

    # ── Model thresholds ──────────────────────────────
    arcface_threshold: float = Field(default=0.52)
    facenet512_threshold: float = Field(default=0.45)
    sface_threshold: float = Field(default=0.55)
    min_model_agreement: int = Field(default=2)
    age_gap_threshold: float = Field(default=0.60)

    # ── Anti-spoofing ─────────────────────────────────
    antispoofing_enabled: bool = Field(default=True)
    antispoofing_min_score: float = Field(default=0.80)

    # ── Preprocessing ─────────────────────────────────
    enhance_id_photos: bool = Field(default=True)
    normalize_lighting: bool = Field(default=True)
    upscale_factor: int = Field(default=2)
    clahe_clip_limit: float = Field(default=3.0)

    # ── Resilience ────────────────────────────────────
    max_retries: int = Field(default=3)
    retry_wait_seconds: int = Field(default=1)

    # ── Logging ───────────────────────────────────────
    log_level: str = Field(default="INFO")
    log_file: str = Field(default="logs/kyc.log")

    # ── Upload ────────────────────────────────────────
    max_file_size_mb: int = Field(default=10)
    allowed_extensions: str = Field(default="jpg,jpeg,png,webp")
    temp_dir: str = Field(default="/tmp/kyc_temp")

    @property
    def allowed_ext_set(self) -> set[str]:
        return {ext.strip().lower() for ext in self.allowed_extensions.split(",")}

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def model_configs(self) -> list[dict]:
        """Returns list of (model_name, threshold) pairs used for voting."""
        return [
            {"name": "ArcFace",    "threshold": self.arcface_threshold},
            {"name": "Facenet512", "threshold": self.facenet512_threshold},
            {"name": "SFace",      "threshold": self.sface_threshold},
        ]


@lru_cache
def get_settings() -> Settings:
    """Singleton settings — cached after first load."""
    return Settings()