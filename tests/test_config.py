"""A configuração é a única fonte de caminhos e parâmetros do projeto."""

from __future__ import annotations

from pathlib import Path

from suporte.config import Settings, get_settings


def test_prefixo_de_ambiente_e_suporte(monkeypatch):
    monkeypatch.setenv("SUPORTE_RANDOM_SEED", "7")
    assert Settings().random_seed == 7


def test_variavel_sem_o_prefixo_e_ignorada(monkeypatch):
    # Sem o prefixo, um RANDOM_SEED qualquer do ambiente do runner mudaria a partição dos
    # dados sem ninguém pedir.
    monkeypatch.setenv("RANDOM_SEED", "7")
    assert Settings().random_seed == 42


def test_diretorios_derivam_do_data_dir():
    settings = Settings(data_dir=Path("/tmp/x"))
    assert settings.raw_dir == Path("/tmp/x/raw")
    assert settings.interim_dir == Path("/tmp/x/interim")
    assert settings.dataset_path == Path("/tmp/x/raw") / settings.dataset_filename


def test_caminhos_de_modelo_derivam_do_models_dir():
    settings = Settings(models_dir=Path("/tmp/m"), model_filename="triagem.joblib")
    assert settings.model_path == Path("/tmp/m/triagem.joblib")
    assert settings.candidate_path == Path("/tmp/m/candidate.joblib")


def test_mlflow_grava_num_sqlite_dentro_do_mlruns_dir():
    assert Settings(mlruns_dir=Path("/tmp/r")).mlflow_tracking_uri == "sqlite:////tmp/r/mlflow.db"


def test_get_settings_devolve_a_mesma_instancia():
    assert get_settings() is get_settings()


def test_md5_do_dataset_esta_fixado():
    # O download confere integridade contra este valor; se ele virar vazio, a conferência
    # passa a não conferir nada.
    assert Settings().dataset_md5 == "a05aa13d753884547cc46e6f525bfb82"


def test_pisos_do_gate_nao_sao_enfeite():
    # Piso em zero aprova qualquer modelo. Os valores vêm da medição do modelo publicado
    # menos a margem; este teste impede que voltem a zero numa edição distraída.
    settings = Settings()
    assert settings.min_f1_macro == 0.8086
    assert settings.min_recall_tecnico == 0.8669
