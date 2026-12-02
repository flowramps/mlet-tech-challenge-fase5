"""Fixtures compartilhadas: uma base pequena no formato do arquivo publicado."""

from __future__ import annotations

import hashlib
import random

import pandas as pd
import pytest

from suporte.config import Settings
from suporte.schema import CATEGORIAS, COLUNA_CATEGORIA_BRUTA, COLUNA_TEXTO_BRUTA

_VOCABULARIO = {
    "Access": ["login", "password", "account", "locked", "permission", "vpn"],
    "Administrative rights": ["admin", "rights", "install", "elevated", "privileges", "local"],
    "HR Support": ["leave", "payroll", "holiday", "contract", "timesheet", "onboarding"],
    "Hardware": ["laptop", "monitor", "keyboard", "printer", "battery", "screen"],
    "Internal Project": ["project", "code", "budget", "allocation", "milestone", "sprint"],
    "Miscellaneous": ["question", "information", "general", "other", "request", "misc"],
    "Purchase": ["purchase", "order", "invoice", "vendor", "quote", "license"],
    "Storage": ["disk", "space", "quota", "mailbox", "folder", "drive"],
}
_COMUM = ["please", "help", "hello", "thanks", "issue", "need", "regards", "today"]


def gerar_base(linhas_por_categoria: int = 40, seed: int = 0) -> pd.DataFrame:
    """Chamados sintéticos de teste: três termos da categoria e três de ruído comum.

    Serve para exercitar o encanamento do pipeline, não para medir qualidade de modelo —
    os números publicados saem da base real.
    """
    sorteio = random.Random(seed)
    registros = []
    for categoria in CATEGORIAS:
        for i in range(linhas_por_categoria):
            termos = sorteio.sample(_VOCABULARIO[categoria], 3) + sorteio.sample(_COMUM, 3)
            sorteio.shuffle(termos)
            registros.append(
                {COLUNA_TEXTO_BRUTA: " ".join(termos) + f" {i}", COLUNA_CATEGORIA_BRUTA: categoria}
            )
    return pd.DataFrame(registros)


@pytest.fixture
def base_bruta() -> pd.DataFrame:
    return gerar_base()


@pytest.fixture
def settings_tmp(tmp_path, base_bruta) -> Settings:
    """Settings isolado em ``tmp_path``, com a base de teste já em cache e o md5 dela fixado."""
    settings = Settings(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        metrics_dir=tmp_path / "metrics",
        reports_dir=tmp_path / "reports",
        mlruns_dir=tmp_path / "mlruns",
        dataset_url="http://invalido.invalid/nao-deve-ser-chamado",
        min_f1_macro=0.0,
        min_recall_tecnico=0.0,
    )
    settings.raw_dir.mkdir(parents=True)
    base_bruta.to_csv(settings.dataset_path, index=False)
    md5 = hashlib.md5(settings.dataset_path.read_bytes(), usedforsecurity=False).hexdigest()
    return settings.model_copy(update={"dataset_md5": md5})
