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

    # "IT Service Ticket Classification Dataset" (Kaggle, CC0): 47.837 chamados reais de
    # um service desk corporativo, anonimizados, em 8 categorias. O endpoint de download
    # responde sem autenticação, o que mantém o clone limpo e a CI funcionando sem segredo.
    dataset_url: str = (
        "https://www.kaggle.com/api/v1/datasets/download/"
        "adisongoh/it-service-ticket-classification-dataset"
    )
    dataset_filename: str = "all_tickets_processed_improved_v3.csv"
    # md5 do CSV, não do zip: o zip é empacotado pelo servidor e pode mudar de byte sem o
    # conteúdo mudar; o que precisa ser idêntico entre execuções é o dado.
    dataset_md5: str = "a05aa13d753884547cc46e6f525bfb82"

    model_filename: str = "model.joblib"
    candidate_filename: str = "candidate.joblib"

    random_seed: int = 42
    test_size: float = 0.2
    validation_size: float = 0.2

    # Pisos do gate de promoção, calibrados sobre medição e não sobre chute: o valor do
    # modelo publicado no conjunto de teste menos uma margem de 0,05, que absorve a
    # variação entre retreinos (versão de biblioteca, ordem de partição) sem deixar passar
    # uma queda real de qualidade.
    #
    # F1-macro medido: 0,8586.
    min_f1_macro: float = 0.8086
    # Recall técnico medido: 0,9169 — fração dos chamados técnicos que continuam numa
    # categoria técnica e, portanto, chegam à resposta assistida pelo manual.
    min_recall_tecnico: float = 0.8669

    mlflow_experimento: str = "suporte-triagem"
    mlflow_modelo_registrado: str = "suporte-triagem"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def interim_dir(self) -> Path:
        return self.data_dir / "interim"

    @property
    def dataset_path(self) -> Path:
        return self.raw_dir / self.dataset_filename

    @property
    def model_path(self) -> Path:
        return self.models_dir / self.model_filename

    @property
    def candidate_path(self) -> Path:
        return self.models_dir / self.candidate_filename

    @property
    def mlflow_tracking_uri(self) -> str:
        # SQLite em vez de diretório de arquivos: é o backend que a interface do MLflow
        # lê com registro de modelos habilitado, e continua sendo um arquivo local.
        return f"sqlite:///{self.mlruns_dir / 'mlflow.db'}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
