"""O treino de ponta a ponta, com o MLflow gravando de verdade num SQLite temporário."""

from __future__ import annotations

import json

import joblib
import pytest
from mlflow.tracking import MlflowClient

from suporte.pipeline.gate import QualityGateError
from suporte.pipeline.training import executar_pipeline
from suporte.tracking.mlflow_client import ALIAS_PUBLICADO


def _historico(settings) -> list[dict]:
    arquivo = settings.metrics_dir / "training_history.jsonl"
    return [json.loads(linha) for linha in arquivo.read_text(encoding="utf-8").splitlines()]


def _runs(settings) -> list:
    cliente = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    experimento = cliente.get_experiment_by_name(settings.mlflow_experimento)
    return cliente.search_runs([experimento.experiment_id], order_by=["attributes.start_time ASC"])


def test_primeira_execucao_publica_e_segunda_nao_tem_o_que_promover(settings_tmp):
    primeiro = executar_pipeline(settings_tmp)

    assert primeiro["desfecho"] == "promovido"
    publicado = settings_tmp.model_path.read_bytes()
    metricas = json.loads((settings_tmp.metrics_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metricas["candidato"] == primeiro["candidato"]
    assert joblib.load(settings_tmp.model_path).candidato == primeiro["candidato"]
    assert metricas["teste"]["amostras"] == 64

    segundo = executar_pipeline(settings_tmp)

    # Mesma base, mesma semente: o retreino reproduz o publicado. Não é falha — a função
    # retorna em vez de levantar — e o modelo que está servindo não é tocado.
    assert segundo["desfecho"] == "nao_promovido"
    assert "não supera" in segundo["motivo"]
    assert settings_tmp.model_path.read_bytes() == publicado
    assert [linha["desfecho"] for linha in _historico(settings_tmp)] == [
        "promovido",
        "nao_promovido",
    ]


def test_execucoes_ficam_no_mlflow_com_metricas_e_modelo_registrado(settings_tmp):
    executar_pipeline(settings_tmp)
    executar_pipeline(settings_tmp)

    runs = _runs(settings_tmp)
    pais = [r for r in runs if "mlflow.parentRunId" not in r.data.tags]
    filhos = [r for r in runs if "mlflow.parentRunId" in r.data.tags]

    # Dois treinos, cada um com um run por candidato.
    assert len(pais) == 2
    assert sorted(r.data.params["candidato"] for r in filhos) == ["logreg"] * 2 + ["xgboost"] * 2
    assert all({"validacao_acuracia", "validacao_f1_macro"} <= set(r.data.metrics) for r in filhos)
    assert [r.data.tags["desfecho"] for r in pais] == ["promovido", "nao_promovido"]
    assert all(r.info.status == "FINISHED" for r in pais)
    assert {"teste_acuracia", "teste_f1_macro", "teste_recall_tecnico"} <= set(pais[0].data.metrics)
    assert pais[0].data.params["dataset_md5"] == settings_tmp.dataset_md5

    # Só a execução promovida gera versão: o registro é o histórico do que foi publicado.
    cliente = MlflowClient(tracking_uri=settings_tmp.mlflow_tracking_uri)
    versoes = cliente.search_model_versions(f"name='{settings_tmp.mlflow_modelo_registrado}'")
    assert [v.version for v in versoes] == ["1"] or [v.version for v in versoes] == [1]
    publicado = cliente.get_model_version_by_alias(
        settings_tmp.mlflow_modelo_registrado, ALIAS_PUBLICADO
    )
    assert publicado.run_id == pais[0].info.run_id


def test_piso_violado_falha_a_execucao_e_preserva_o_modelo_publicado(settings_tmp):
    executar_pipeline(settings_tmp)
    publicado = settings_tmp.model_path.read_bytes()
    metricas = (settings_tmp.metrics_dir / "metrics.json").read_bytes()
    exigente = settings_tmp.model_copy(update={"min_f1_macro": 1.01})

    with pytest.raises(QualityGateError, match="f1_macro"):
        executar_pipeline(exigente)

    assert settings_tmp.model_path.read_bytes() == publicado
    assert (settings_tmp.metrics_dir / "metrics.json").read_bytes() == metricas
    ultima = _historico(settings_tmp)[-1]
    assert ultima["desfecho"] == "reprovado"
    assert "abaixo do piso" in ultima["motivo"]
    pai = [r for r in _runs(settings_tmp) if "mlflow.parentRunId" not in r.data.tags][-1]
    assert pai.info.status == "FAILED"
    assert pai.data.tags["desfecho"] == "reprovado"


def test_falha_fora_do_gate_tambem_deixa_rastro(settings_tmp):
    settings_tmp.dataset_path.write_bytes(b"Document,Topic_group\n")
    sem_dado = settings_tmp.model_copy(
        update={
            "dataset_md5": "d41d8cd98f00b204e9800998ecf8427e",
            "dataset_url": "http://x.invalid",
        }
    )

    with pytest.raises(Exception):  # noqa: B017 — qualquer falha de rede/dado serve aqui
        executar_pipeline(sem_dado)

    assert _historico(settings_tmp)[-1]["desfecho"] == "falha"
    assert not settings_tmp.model_path.exists()


def test_linha_de_comando_devolve_zero_quando_nada_ha_a_promover(settings_tmp, monkeypatch, capsys):
    from suporte.pipeline import training

    monkeypatch.setattr(training, "get_settings", lambda: settings_tmp)

    assert training.main() == 0
    assert training.main() == 0
    assert "nao_promovido" in capsys.readouterr().out


def test_linha_de_comando_devolve_um_quando_o_gate_reprova(settings_tmp, monkeypatch, capsys):
    from suporte.pipeline import training

    exigente = settings_tmp.model_copy(update={"min_recall_tecnico": 1.01})
    monkeypatch.setattr(training, "get_settings", lambda: exigente)

    assert training.main() == 1
    assert "recall_tecnico" in capsys.readouterr().err
