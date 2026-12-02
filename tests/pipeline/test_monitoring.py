"""O monitoramento de ponta a ponta sobre um modelo treinado na base de teste."""

from __future__ import annotations

import json

import pytest
from mlflow.tracking import MlflowClient

from suporte.pipeline.monitoring import EXPERIMENTO, executar_monitoramento
from suporte.pipeline.training import executar_pipeline


def test_sem_modelo_publicado_o_monitoramento_diz_o_que_fazer(settings_tmp):
    with pytest.raises(RuntimeError, match="make train"):
        executar_monitoramento(settings_tmp)


def test_cada_cenario_gera_relatorio_medida_e_registro(settings_tmp):
    executar_pipeline(settings_tmp)

    resultado = executar_monitoramento(settings_tmp)

    cenarios = {c["cenario"]: c for c in resultado["cenarios"]}
    assert list(cenarios) == ["controle", "leve", "moderado", "severo"]
    for nome, medida in cenarios.items():
        html = settings_tmp.reports_dir / f"drift_{nome}.html"
        assert html.exists() and html.stat().st_size > 100_000
        assert medida["html"] == str(html)

    # Os chamados da base de teste têm sete palavras, então o corte de tamanho não os
    # alcança; o que degrada o cenário severo aqui é a troca de letras, que tira termos do
    # vocabulário do modelo e derruba a acurácia.
    controle, severo = cenarios["controle"], cenarios["severo"]
    oov = "fracao_fora_do_vocabulario"
    assert severo["psi"][oov] > 0.25 > controle["psi"][oov]
    assert oov in severo["colunas_com_drift"]
    assert severo["qualidade"]["acuracia"] < controle["qualidade"]["acuracia"]
    assert controle["qualidade"]["acuracia"] == pytest.approx(
        resultado["referencia"]["acuracia"], abs=0.15
    )

    gravado = json.loads((settings_tmp.metrics_dir / "drift.json").read_text(encoding="utf-8"))
    assert gravado == resultado

    cliente = MlflowClient(tracking_uri=settings_tmp.mlflow_tracking_uri)
    experimento = cliente.get_experiment_by_name(EXPERIMENTO)
    runs = cliente.search_runs([experimento.experiment_id])
    por_cenario = {r.data.params["cenario"]: r for r in runs if "cenario" in r.data.params}
    assert set(por_cenario) == set(cenarios)
    assert por_cenario["severo"].data.metrics[f"psi__{oov}"] == pytest.approx(severo["psi"][oov])
    assert por_cenario["severo"].data.metrics["acuracia"] == severo["qualidade"]["acuracia"]
