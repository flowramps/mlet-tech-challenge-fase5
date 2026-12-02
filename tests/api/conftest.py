from __future__ import annotations

import joblib
import pytest
from fastapi.testclient import TestClient

from suporte.config import get_settings
from suporte.data.prepare import limpar
from suporte.model.train import treinar
from suporte.schema import COLUNA_CATEGORIA, COLUNA_TEXTO
from tests.conftest import gerar_base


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
def cliente(modelo_de_teste, monkeypatch):
    monkeypatch.setenv("SUPORTE_MODELS_DIR", str(modelo_de_teste))
    get_settings.cache_clear()
    from suporte.api.main import app

    with TestClient(app) as cliente:
        yield cliente
    get_settings.cache_clear()
