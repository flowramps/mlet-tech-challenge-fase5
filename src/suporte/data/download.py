"""Download do dataset público, com cache verificado por md5."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import httpx

from suporte.config import Settings, get_settings


class DatasetCorrompidoError(RuntimeError):
    """O arquivo obtido não é o dataset esperado: o md5 do conteúdo diverge do fixado."""


def md5_do_arquivo(caminho: Path) -> str:
    resumo = hashlib.md5(usedforsecurity=False)
    with caminho.open("rb") as arquivo:
        for bloco in iter(lambda: arquivo.read(1 << 20), b""):
            resumo.update(bloco)
    return resumo.hexdigest()


def _buscar(url: str) -> bytes:
    resposta = httpx.get(url, follow_redirects=True, timeout=120.0)
    resposta.raise_for_status()
    return resposta.content


def baixar(settings: Settings | None = None) -> Path:
    """Garante o CSV em disco e íntegro; só vai à rede se o cache não servir."""
    settings = settings or get_settings()
    destino = settings.dataset_path

    if destino.exists() and md5_do_arquivo(destino) == settings.dataset_md5:
        return destino

    pacote = zipfile.ZipFile(io.BytesIO(_buscar(settings.dataset_url)))
    conteudo = pacote.read(settings.dataset_filename)
    obtido = hashlib.md5(conteudo, usedforsecurity=False).hexdigest()
    if obtido != settings.dataset_md5:
        # Nada é gravado: um arquivo divergente em disco seria tomado por cache válido
        # por qualquer código que não refizesse a conferência.
        raise DatasetCorrompidoError(f"md5 do dataset é {obtido}, esperado {settings.dataset_md5}")

    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_bytes(conteudo)
    return destino


if __name__ == "__main__":
    print(baixar())
