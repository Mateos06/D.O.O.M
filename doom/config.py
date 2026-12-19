"""Settings, limits and defaults. Read once from environment variables (and ``.env``)."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # optional dependency
        return
    load_dotenv(override=False)


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "none"
    llm_model: str | None = None
    seed: int = 42
    max_upload_mb: int = 50
    max_rows: int = 200_000
    max_cols: int = 300
    max_cv_folds: int = 10
    max_models: int = 5
    max_k: int = 10

    @property
    def llm_enabled(self) -> bool:
        return self.llm_provider != "none"


def get_settings() -> Settings:
    """Build settings from the environment. Cheap; call it where needed."""
    _load_dotenv()
    model = os.environ.get("DOOM_LLM_MODEL", "").strip() or None
    return Settings(
        llm_provider=os.environ.get("DOOM_LLM_PROVIDER", "none").strip().lower() or "none",
        llm_model=model,
        seed=_int("DOOM_SEED", 42),
        max_upload_mb=_int("DOOM_MAX_UPLOAD_MB", 50),
    )
