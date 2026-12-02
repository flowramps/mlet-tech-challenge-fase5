from __future__ import annotations

import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from suporte.config import get_settings


def test_health_diz_qual_modelo_esta_publicado(cliente):
    resposta = cliente.get("/health")

    assert resposta.status_code == 200
    assert resposta.json()["status"] == "ok"
    assert resposta.json()["modelo"] == "logreg"


def test_chamado_tecnico_segue_para_a_resposta_assistida(cliente):
    resposta = cliente.post("/triagem", json={"texto": "laptop screen battery broken"})

    corpo = resposta.json()
    assert resposta.status_code == 200
    assert corpo["categoria"] == "Hardware"
    assert corpo["tecnico"] is True
    assert corpo["encaminhamento"] == "resposta_assistida"
    assert corpo["origem_do_encaminhamento"] == "regra_de_negocio"
    assert corpo["modelo"] == "logreg"
    assert 0.5 < corpo["confianca"] <= 1.0


def test_chamado_de_rh_segue_para_a_fila_humana(cliente):
    corpo = cliente.post("/triagem", json={"texto": "payroll holiday leave"}).json()

    assert corpo["categoria"] == "HR Support"
    assert corpo["tecnico"] is False
    assert corpo["encaminhamento"] == "fila_humana"


@pytest.mark.parametrize(
    "corpo",
    [{"texto": ""}, {"texto": "    "}, {"texto": "a" * 1001}, {}, {"text": "printer"}],
)
def test_entrada_invalida_e_recusada_antes_do_modelo(cliente, corpo, monkeypatch):
    def _proibido(textos):
        raise AssertionError("o modelo foi chamado com entrada inválida")

    monkeypatch.setattr(cliente.app.state.triador, "prever", _proibido)

    assert cliente.post("/triagem", json=corpo).status_code == 422


def test_sem_modelo_publicado_a_api_nao_sobe(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPORTE_MODELS_DIR", str(tmp_path))
    get_settings.cache_clear()
    from suporte.api.main import app

    with pytest.raises(RuntimeError, match="make train"), TestClient(app):
        pass
    get_settings.cache_clear()


def test_a_api_nao_carrega_o_mlflow():
    # O rastreamento é do treino. Se a API passar a importá-lo, a imagem de inferência
    # precisa carregar o MLflow inteiro para responder uma triagem.
    codigo = "import sys, suporte.api.main; sys.exit('mlflow' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", codigo], check=False).returncode == 0


def test_erro_de_validacao_diz_o_problema_sem_devolver_o_texto(cliente):
    texto = "meu cpf e 123.456.789-09 " + "a" * 1000

    resposta = cliente.post("/triagem", json={"texto": texto})

    assert resposta.status_code == 422
    assert "123.456.789-09" not in resposta.text
    detalhe = resposta.json()["detail"][0]
    assert detalhe == {
        "loc": ["body", "texto"],
        "msg": "String should have at most 1000 characters",
        "type": "string_too_long",
    }
