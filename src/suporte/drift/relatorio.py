"""Relatório de drift do Evidently: Referência contra Produção."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, MulticlassClassification, Report
from evidently.presets import ClassificationPreset, DataDriftPreset

from suporte.drift.descritores import CATEGORIA_PREVISTA, CATEGORICOS, NUMERICOS
from suporte.schema import COLUNA_CATEGORIA

# PSI em todas as colunas, com a convenção de mercado: abaixo de 0,10 a distribuição é
# estável, de 0,10 a 0,25 houve mudança moderada e acima de 0,25 a mudança é material.
# Um teste de hipótese (K-S, qui-quadrado) com milhares de linhas rejeita a igualdade por
# diferenças sem consequência; o PSI mede o tamanho da mudança, não só a existência dela.
LIMIAR_MODERADO = 0.10
LIMIAR_SEVERO = 0.25

_COLUNAS = [*NUMERICOS, *CATEGORICOS]


def classificar_psi(psi: float) -> str:
    if psi >= LIMIAR_SEVERO:
        return "severo"
    if psi >= LIMIAR_MODERADO:
        return "moderado"
    return "estavel"


def gerar(referencia: pd.DataFrame, producao: pd.DataFrame, destino: Path | str) -> dict:
    """Grava o HTML e devolve o PSI de cada coluna e quais passaram do limiar severo.

    Os dois lotes trazem os descritores, a categoria prevista e a categoria verdadeira. A
    verdadeira só existe porque o lote é simulado a partir de dado rotulado: ela entra no
    relatório para mostrar, ao lado do drift, quanto ele custou ao modelo.
    """
    definicao = DataDefinition(
        numerical_columns=list(NUMERICOS),
        categorical_columns=[*CATEGORICOS, COLUNA_CATEGORIA],
        classification=[
            MulticlassClassification(target=COLUNA_CATEGORIA, prediction_labels=CATEGORIA_PREVISTA)
        ],
    )
    relatorio = Report(
        [
            DataDriftPreset(columns=_COLUNAS, method="psi", threshold=LIMIAR_SEVERO),
            ClassificationPreset(),
        ]
    )
    resultado = relatorio.run(
        Dataset.from_pandas(producao, definicao), Dataset.from_pandas(referencia, definicao)
    )
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    resultado.save_html(str(destino))

    psi = {}
    for metrica in resultado.dict()["metrics"]:
        nome = metrica.get("metric_name") or metrica.get("metric_id") or ""
        if nome.startswith("ValueDrift("):
            coluna = nome.split("column=")[1].split(",")[0]
            psi[coluna] = float(metrica["value"])
    if set(psi) != set(_COLUNAS):
        raise RuntimeError(f"o relatório não trouxe o PSI de todas as colunas: {sorted(psi)}")
    return {
        "psi": psi,
        "colunas_com_drift": sorted(c for c, v in psi.items() if v >= LIMIAR_SEVERO),
        "html": str(destino),
    }
