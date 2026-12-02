from __future__ import annotations

import hashlib
import io
import zipfile

import pytest

from suporte.data import download
from suporte.data.download import DatasetCorrompidoError, baixar


def _zip_com(nome: str, conteudo: bytes) -> bytes:
    memoria = io.BytesIO()
    with zipfile.ZipFile(memoria, "w") as pacote:
        pacote.writestr(nome, conteudo)
    return memoria.getvalue()


def test_cache_integro_nao_vai_a_rede(settings_tmp, monkeypatch):
    def _proibido(url):
        raise AssertionError("foi à rede com o cache íntegro")

    monkeypatch.setattr(download, "_buscar", _proibido)
    assert baixar(settings_tmp) == settings_tmp.dataset_path


def test_cache_adulterado_e_baixado_de_novo(settings_tmp, monkeypatch):
    original = settings_tmp.dataset_path.read_bytes()
    settings_tmp.dataset_path.write_bytes(b"adulterado")
    monkeypatch.setattr(
        download, "_buscar", lambda url: _zip_com(settings_tmp.dataset_filename, original)
    )

    baixar(settings_tmp)

    assert settings_tmp.dataset_path.read_bytes() == original


def test_download_divergente_falha_e_nao_grava_nada(settings_tmp, monkeypatch):
    settings_tmp.dataset_path.unlink()
    monkeypatch.setattr(
        download, "_buscar", lambda url: _zip_com(settings_tmp.dataset_filename, b"outro dado")
    )

    with pytest.raises(DatasetCorrompidoError, match=settings_tmp.dataset_md5):
        baixar(settings_tmp)

    assert not settings_tmp.dataset_path.exists()


def test_md5_do_arquivo_bate_com_hashlib(tmp_path):
    arquivo = tmp_path / "a.bin"
    arquivo.write_bytes(b"x" * (3 << 20))
    esperado = hashlib.md5(arquivo.read_bytes(), usedforsecurity=False).hexdigest()
    assert download.md5_do_arquivo(arquivo) == esperado
