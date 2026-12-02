"""Configuração central da aplicação, resolvida por variáveis de ambiente."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Parâmetros de execução. Prefixo de ambiente: ``SUPORTE_``."""

    model_config = SettingsConfigDict(
        env_prefix="SUPORTE_",
        env_file=".env",
        extra="ignore",
        protected_namespaces=(),
    )

    data_dir: Path = PROJECT_ROOT / "data"
    models_dir: Path = PROJECT_ROOT / "models"
    metrics_dir: Path = PROJECT_ROOT / "metrics"
    reports_dir: Path = PROJECT_ROOT / "reports"
    mlruns_dir: Path = PROJECT_ROOT / "mlruns"

    model_filename: str = "model.joblib"

    random_seed: int = 42
    test_size: float = 0.2

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def interim_dir(self) -> Path:
        return self.data_dir / "interim"

    @property
    def model_path(self) -> Path:
        return self.models_dir / self.model_filename


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
