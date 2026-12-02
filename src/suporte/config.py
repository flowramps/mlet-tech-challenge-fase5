"""Configuração central da aplicação, resolvida por variáveis de ambiente."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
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

    # Guia do usuário do roteador TP-Link Archer AX23 (REV2.0.0, 137 páginas), baixado da
    # página do fabricante e conferido por md5. Não é versionado: é material de terceiro.
    manual_url: str = (
        "https://static.tp-link.com/upload/manual/2025/202503/20250310/"
        "1910013875_Archer%20AX23_2.0%20UG_REV2.0.0.pdf"
    )
    manual_filename: str = "archer-ax23-user-guide.pdf"
    manual_md5: str = "0b8aacd37f1d32a1e47e5ade2c222529"
    # Só o conteúdo instrucional é indexado. As páginas 1 a 4 são capa e sumário (títulos
    # que casam com qualquer pergunta sem responder nenhuma) e as 126 a 137 são avisos
    # regulatórios em vários idiomas, que apareciam no topo de perguntas em português.
    manual_primeira_pagina: int = 5
    manual_ultima_pagina: int = 125

    # Escolhidos por medição sobre `avaliacao/golden_set.jsonl` (`make avaliar-rag`), não
    # por convenção. O modelo multilíngue perde 3 pontos de hit rate em inglês para o
    # só-inglês (0,969 contra 1,000) e ganha 69 em português (0,846 contra 0,154) — e quem
    # abre o chamado escreve em português sobre um manual em inglês.
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    # Onde o modelo de embedding fica em disco. Vazio, usa o cache padrão da biblioteca e
    # baixa na primeira subida; a imagem aponta para um diretório já preenchido no build,
    # para o container subir sem depender de rede.
    embedding_cache_dir: Path | None = None
    chunk_size: int = 1200
    chunk_overlap: int = 180
    # Oito trechos, não quatro: um procedimento do manual ocupa mais de um trecho, e com
    # quatro o modelo recebia os passos 5 a 7 sem os passos 1 a 4 e recusava a resposta.
    top_k: int = 8
    # Piso de relevância: abaixo dele nenhum trecho é enviado ao LLM e a resposta é a
    # recusa. Calibrado como a menor pontuação de topo entre as perguntas que o manual
    # responde (0,426) menos margem de 0,05 — não barra nenhuma delas.
    min_relevancia: float = 0.376

    # `gemini` chama a API; `extrativo` devolve os próprios trechos recuperados, sem rede
    # nem chave — é o que a esteira e um clone sem credencial usam.
    llm_backend: str = "gemini"
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    # Baixa de propósito: a tarefa é reproduzir o que o manual diz, não variar a redação.
    llm_temperatura: float = 0.1
    llm_max_tokens: int = 800
    llm_timeout_segundos: float = 30.0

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
    def manual_path(self) -> Path:
        return self.raw_dir / self.manual_filename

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
