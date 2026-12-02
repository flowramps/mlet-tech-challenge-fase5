from __future__ import annotations

import joblib
import pytest
from fastapi.testclient import TestClient

from suporte.config import get_settings
from suporte.data.prepare import limpar
from suporte.model.train import treinar
from suporte.rag.indice import Indice
from suporte.rag.servico import ServicoDeChat
from suporte.schema import COLUNA_CATEGORIA, COLUNA_TEXTO
from tests.conftest import (
    PAGINAS_DO_MANUAL,
    EmbeddingsDeTeste,
    GeradorFalso,
    escrever_pdf,
    gerar_base,
)

# O manual de teste ganha uma página no vocabulário dos chamados técnicos da base de teste,
# para que o fluxo completo (triagem → chat) tenha o que recuperar.
PAGINA_DE_HARDWARE = (
    "Hardware. If the laptop screen or battery fails, check the keyboard and monitor cables."
)


@pytest.fixture(scope="session")
def modelo_de_teste(tmp_path_factory):
    dados, _ = limpar(gerar_base(), max_caracteres=1000)
    triador = treinar(
        "logreg", dados[COLUNA_TEXTO].tolist(), dados[COLUNA_CATEGORIA].tolist(), seed=0
    )
    pasta = tmp_path_factory.mktemp("models")
    joblib.dump(triador, pasta / "model.joblib")
    return pasta


@pytest.fixture
def gerador():
    return GeradorFalso("Follow the steps in the manual [1].")


@pytest.fixture
def cliente(modelo_de_teste, tmp_path, gerador, monkeypatch):
    pdf = escrever_pdf(tmp_path / "manual.pdf", [*PAGINAS_DO_MANUAL, PAGINA_DE_HARDWARE])
    indice = Indice.construir(pdf, EmbeddingsDeTeste(), chunk_size=400, chunk_overlap=40)
    servico = ServicoDeChat(indice, gerador, top_k=2, min_relevancia=0.2)
    monkeypatch.setattr(ServicoDeChat, "montar", classmethod(lambda cls, settings: servico))
    monkeypatch.setenv("SUPORTE_MODELS_DIR", str(modelo_de_teste))
    get_settings.cache_clear()
    from suporte.api.main import app

    with TestClient(app) as cliente:
        yield cliente
    get_settings.cache_clear()
