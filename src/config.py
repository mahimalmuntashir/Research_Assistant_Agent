from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env_bool(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path(os.getenv("RPAA_DATA_DIR", "./data"))
    default_max_results: int = int(os.getenv("RPAA_DEFAULT_MAX_RESULTS", "10"))
    request_timeout: int = int(os.getenv("RPAA_REQUEST_TIMEOUT", "20"))

    # First-priority hosted model settings (NVIDIA NIM / Build API)
    nvidia_llm_enabled: bool = _env_bool("RPAA_NVIDIA_LLM_ENABLED", "true")
    nvidia_api_key: str = os.getenv("NVIDIA_API_KEY", "")
    nvidia_base_url: str = os.getenv("RPAA_NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
    nvidia_model: str = os.getenv("RPAA_NVIDIA_MODEL", "z-ai/glm-5.1")
    nvidia_timeout: int = int(os.getenv("RPAA_NVIDIA_TIMEOUT", "120"))
    nvidia_max_tokens: int = int(os.getenv("RPAA_NVIDIA_MAX_TOKENS", "1600"))
    nvidia_temperature: float = float(os.getenv("RPAA_NVIDIA_TEMPERATURE", "0.15"))

    # Local fallback model settings
    local_llm_enabled: bool = _env_bool("RPAA_LOCAL_LLM_ENABLED", "true")
    local_llm_model: str = os.getenv("RPAA_LOCAL_LLM_MODEL", "google/gemma-2-2b-it")
    local_llm_timeout: int = int(os.getenv("RPAA_LOCAL_LLM_TIMEOUT", "240"))
    local_llm_max_new_tokens: int = int(os.getenv("RPAA_LOCAL_LLM_MAX_NEW_TOKENS", "900"))
    local_llm_temperature: float = float(os.getenv("RPAA_LOCAL_LLM_TEMPERATURE", "0.2"))
    hf_token: str = os.getenv("HF_TOKEN", os.getenv("HUGGINGFACEHUB_API_TOKEN", ""))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "papers.db"

    @property
    def vectorizer_path(self) -> Path:
        return self.data_dir / "vectorizer.joblib"

    @property
    def matrix_path(self) -> Path:
        return self.data_dir / "matrix.joblib"

    @property
    def library_export_path(self) -> Path:
        return self.data_dir / "library.csv"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def downloads_dir(self) -> Path:
        return self.data_dir / "downloads"


settings = Settings()
settings.data_dir.mkdir(parents=True, exist_ok=True)
settings.uploads_dir.mkdir(parents=True, exist_ok=True)
settings.downloads_dir.mkdir(parents=True, exist_ok=True)
