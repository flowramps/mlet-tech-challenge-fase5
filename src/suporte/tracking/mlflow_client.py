"""Registro das execuções de treino no MLflow local.

Único módulo que importa ``mlflow``. As etapas do treino não sabem que são rastreadas, e a
API não carrega o MLflow — a imagem de inferência não precisa dele para responder.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import mlflow
import sklearn
import xgboost
from mlflow.tracking import MlflowClient

from suporte.config import Settings

ALIAS_PUBLICADO = "champion"

_ESCALARES = ("acuracia", "f1_macro", "f1_ponderado", "recall_tecnico")


def configurar(settings: Settings, *, experimento: str | None = None) -> None:
    experimento = experimento or settings.mlflow_experimento
    settings.mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    if mlflow.get_experiment_by_name(experimento) is None:
        mlflow.create_experiment(
            experimento,
            artifact_location=(settings.mlruns_dir / "artifacts").resolve().as_uri(),
        )
    mlflow.set_experiment(experimento)


@contextmanager
def execucao(nome: str, *, aninhada: bool = False) -> Iterator[str]:
    """Abre um run. Uma exceção que escape do bloco encerra o run como ``FAILED``."""
    with mlflow.start_run(run_name=nome, nested=aninhada) as run:
        yield run.info.run_id


def registrar_parametros(parametros: dict) -> None:
    mlflow.log_params(parametros)


def registrar_metricas(metricas: dict, *, prefixo: str) -> None:
    """Registra os escalares e o F1 de cada categoria com o prefixo da partição."""
    valores = {f"{prefixo}_{nome}": metricas[nome] for nome in _ESCALARES}
    for categoria, f1 in metricas["f1_por_categoria"].items():
        valores[f"{prefixo}_f1__{categoria.lower().replace(' ', '_')}"] = f1
    mlflow.log_metrics(valores)


def registrar_metrica(nome: str, valor: float) -> None:
    mlflow.log_metric(nome, valor)


def marcar(etiquetas: dict[str, str]) -> None:
    mlflow.set_tags(etiquetas)


def registrar_json(conteudo: dict, nome: str) -> None:
    with tempfile.TemporaryDirectory() as pasta:
        arquivo = Path(pasta) / nome
        arquivo.write_text(json.dumps(conteudo, indent=2, ensure_ascii=False), encoding="utf-8")
        mlflow.log_artifact(str(arquivo))


def registrar_arquivo(caminho: str) -> None:
    mlflow.log_artifact(caminho)


def publicar_modelo(pipeline, settings: Settings) -> str:
    """Registra o modelo promovido e aponta o alias de publicado para a nova versão."""
    # Requisitos declarados em vez de inferidos: a inferência importa o modelo num
    # processo à parte para descobrir as dependências — medido, 56 s por publicação —
    # e o ambiente já é fixado pelo lock do projeto.
    info = mlflow.sklearn.log_model(
        pipeline,
        name="modelo",
        registered_model_name=settings.mlflow_modelo_registrado,
        pip_requirements=[
            f"scikit-learn=={sklearn.__version__}",
            f"xgboost=={xgboost.__version__}",
        ],
    )
    versao = str(info.registered_model_version)
    MlflowClient().set_registered_model_alias(
        settings.mlflow_modelo_registrado, ALIAS_PUBLICADO, versao
    )
    return versao
