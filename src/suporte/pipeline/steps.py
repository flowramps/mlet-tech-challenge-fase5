"""Etapas do treino. Cada uma recebe e devolve só tipos serializáveis.

Caminhos trafegam como ``str`` e resultados como ``dict``: as mesmas funções servem a
``make train`` e a qualquer orquestrador que passe valores entre tarefas, sem uma segunda
implementação que possa divergir. Artefato grande vai para disco, não para o retorno.
"""

from __future__ import annotations

import json
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd

from suporte.config import Settings
from suporte.data.download import baixar
from suporte.data.prepare import carregar, limpar, separar
from suporte.model.evaluate import avaliar
from suporte.model.train import CANDIDATOS, Triador, treinar
from suporte.schema import COLUNA_CATEGORIA, COLUNA_TEXTO, MAX_CARACTERES


def baixar_dados(settings: Settings) -> str:
    return str(baixar(settings))


def preparar(
    csv_bruto: str, interim_dir: str, *, test_size: float, validation_size: float, seed: int
) -> dict:
    """Limpa, particiona e materializa as três partições; devolve caminhos e o relatório."""
    dados, relatorio = limpar(pd.read_csv(csv_bruto), max_caracteres=MAX_CARACTERES)
    treino, validacao, teste = separar(
        dados, test_size=test_size, validation_size=validation_size, seed=seed
    )
    destino = Path(interim_dir)
    destino.mkdir(parents=True, exist_ok=True)
    caminhos = {}
    for nome, parte in (("treino", treino), ("validacao", validacao), ("teste", teste)):
        caminhos[nome] = str(destino / f"{nome}.csv")
        parte.to_csv(caminhos[nome], index=False)
    return {
        **caminhos,
        "limpeza": relatorio.como_dict(),
        "linhas": {"treino": len(treino), "validacao": len(validacao), "teste": len(teste)},
    }


def _medir(triador: Triador, csv: str) -> dict:
    dados = carregar(csv)
    previstas = [categoria for categoria, _ in triador.prever(dados[COLUNA_TEXTO].tolist())]
    return avaliar(dados[COLUNA_CATEGORIA].tolist(), previstas)


def treinar_candidato(
    candidato: str, treino_csv: str, validacao_csv: str, models_dir: str, *, seed: int
) -> dict:
    """Treina um candidato, mede-o na validação e o grava em disco."""
    dados = carregar(treino_csv)
    inicio = time.perf_counter()
    triador = treinar(
        candidato, dados[COLUNA_TEXTO].tolist(), dados[COLUNA_CATEGORIA].tolist(), seed=seed
    )
    segundos = time.perf_counter() - inicio

    destino = Path(models_dir) / "candidatos" / f"{candidato}.joblib"
    destino.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(triador, destino)
    return {
        "candidato": candidato,
        "caminho": str(destino),
        "segundos_de_treino": segundos,
        "validacao": _medir(triador, validacao_csv),
    }


def escolher(resultados: list[dict]) -> str:
    """O candidato de maior F1-macro na validação; empate fica com o primeiro declarado."""
    ordem = list(CANDIDATOS)
    melhor = max(
        resultados, key=lambda r: (r["validacao"]["f1_macro"], -ordem.index(r["candidato"]))
    )
    return melhor["candidato"]


def avaliar_escolhido(resultado: dict, teste_csv: str, candidate_path: str, destino: str) -> dict:
    """Mede o escolhido no teste e grava as métricas **do candidato**.

    Arquivo separado do que descreve o modelo publicado: gravar direto em ``metrics.json``
    antes da decisão deixaria o arquivo descrevendo um modelo recusado enquanto outro serve.
    """
    shutil.copyfile(resultado["caminho"], candidate_path)
    metricas = {
        "candidato": resultado["candidato"],
        "treinado_em": datetime.now(UTC).isoformat(timespec="seconds"),
        "segundos_de_treino": resultado["segundos_de_treino"],
        "validacao": resultado["validacao"],
        "teste": _medir(joblib.load(candidate_path), teste_csv),
    }
    Path(destino).parent.mkdir(parents=True, exist_ok=True)
    Path(destino).write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
    return metricas


def ler_metricas(caminho: str) -> dict | None:
    arquivo = Path(caminho)
    return json.loads(arquivo.read_text(encoding="utf-8")) if arquivo.exists() else None


def promover(candidate_path: str, model_path: str, candidate_metrics: str, metrics: str) -> None:
    """Publica o candidato: modelo e métricas trocam juntos, nesta ordem."""
    shutil.copyfile(candidate_path, model_path)
    shutil.copyfile(candidate_metrics, metrics)


def registrar_historico(caminho: str, registro: dict) -> None:
    """Uma linha por execução, promovida ou não. Só acrescenta, nunca reescreve."""
    arquivo = Path(caminho)
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    with arquivo.open("a", encoding="utf-8") as saida:
        saida.write(json.dumps(registro, ensure_ascii=False) + "\n")
