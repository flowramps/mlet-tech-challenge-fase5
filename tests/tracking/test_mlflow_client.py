from __future__ import annotations

import mlflow
from mlflow.tracking import MlflowClient

from suporte.tracking import mlflow_client as tracking


def test_metricas_levam_o_prefixo_da_particao_e_uma_serie_por_categoria(settings_tmp):
    tracking.configurar(settings_tmp)
    metricas = {
        "acuracia": 0.9,
        "f1_macro": 0.8,
        "f1_ponderado": 0.85,
        "recall_tecnico": 0.95,
        "f1_por_categoria": {"HR Support": 0.7, "Administrative rights": 0.6},
        "matriz_de_confusao": [[1]],
    }

    with tracking.execucao("teste") as run_id:
        tracking.registrar_metricas(metricas, prefixo="validacao")

    registradas = MlflowClient().get_run(run_id).data.metrics
    assert registradas == {
        "validacao_acuracia": 0.9,
        "validacao_f1_macro": 0.8,
        "validacao_f1_ponderado": 0.85,
        "validacao_recall_tecnico": 0.95,
        "validacao_f1__hr_support": 0.7,
        "validacao_f1__administrative_rights": 0.6,
    }


def test_artefatos_ficam_dentro_do_mlruns_dir(settings_tmp):
    # Sem `artifact_location`, o MLflow grava em ./mlruns do diretório corrente — fora do
    # diretório configurado e, na imagem, fora do volume.
    tracking.configurar(settings_tmp)

    with tracking.execucao("teste"):
        tracking.registrar_json({"a": 1}, "x.json")
        uri = mlflow.get_artifact_uri()

    assert uri.startswith((settings_tmp.mlruns_dir / "artifacts").resolve().as_uri())
    assert list((settings_tmp.mlruns_dir / "artifacts").rglob("x.json"))
