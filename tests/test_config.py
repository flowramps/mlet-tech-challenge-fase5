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


def test_caminho_do_modelo_deriva_do_models_dir():
    settings = Settings(models_dir=Path("/tmp/m"), model_filename="triagem.joblib")
    assert settings.model_path == Path("/tmp/m/triagem.joblib")


def test_get_settings_devolve_a_mesma_instancia():
    assert get_settings() is get_settings()
