from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


# The repo's .env when run from a checkout (services/tts/app/config.py); in the container there is
# no such folder and settings come from the environment.
_parents = Path(__file__).resolve().parents
_REPO_ROOT_ENV = _parents[3] / ".env" if len(_parents) > 3 else Path("/nonexistent/.env")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(_REPO_ROOT_ENV, ".env"), extra="ignore")

    openai_api_key: str | None = None  # only for scripts/eval_tts.py (transcribing the speech back)

    # Pocket TTS model: "english" (100M parameters) or e.g. "english_18m_2026-10" (smaller, faster).
    tts_language: str = "english"
    tts_quantize: bool = True  # int8 on CPU: about 1.6x faster here, with first audio sooner
    tts_threads: int = 2  # CPU threads for generation
    tts_voice: str = "alba"  # default voice: a built-in name, or a file stem in TTS_VOICES_DIR
    tts_voices_dir: str | None = None  # operator-provided .safetensors voices (exported with consent)
    tts_max_chars: int = 2000  # per request


@lru_cache
def get_settings() -> Settings:
    return Settings()
