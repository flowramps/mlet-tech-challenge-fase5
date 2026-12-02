from __future__ import annotations

import hashlib

import pytest

from suporte.data import download
from suporte.rag.manual import ManualCorrompidoError, baixar_manual

CONTEUDO = b"%PDF-1.7 manual de teste"


@pytest.fixture
def settings_manual(settings_tmp):
    md5 = hashlib.md5(CONTEUDO, usedforsecurity=False).hexdigest()
    return settings_tmp.model_copy(update={"manual_md5": md5})


def test_baixa_confere_e_grava(settings_manual, monkeypatch):
    monkeypatch.setattr(download, "_buscar", lambda url: CONTEUDO)

    assert baixar_manual(settings_manual).read_bytes() == CONTEUDO


def test_cache_integro_nao_vai_a_rede(settings_manual, monkeypatch):
    settings_manual.manual_path.write_bytes(CONTEUDO)

    def _proibido(url):
        raise AssertionError("foi à rede com o cache íntegro")

    monkeypatch.setattr(download, "_buscar", _proibido)
    assert baixar_manual(settings_manual) == settings_manual.manual_path


def test_manual_trocado_na_origem_falha_e_nao_e_gravado(settings_manual, monkeypatch):
    monkeypatch.setattr(download, "_buscar", lambda url: b"%PDF-1.7 outro documento")

    with pytest.raises(ManualCorrompidoError, match=settings_manual.manual_md5):
        baixar_manual(settings_manual)

    assert not settings_manual.manual_path.exists()
