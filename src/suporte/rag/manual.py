"""Download do manual em PDF, com cache verificado por md5."""

from __future__ import annotations

import hashlib
from pathlib import Path

from suporte.config import Settings, get_settings
from suporte.data import download


class ManualCorrompidoError(RuntimeError):
    """O arquivo obtido não é o manual esperado: o md5 diverge do fixado."""


def baixar_manual(settings: Settings | None = None) -> Path:
    """Garante o PDF em disco e íntegro; só vai à rede se o cache não servir."""
    settings = settings or get_settings()
    destino = settings.manual_path

    if destino.exists() and download.md5_do_arquivo(destino) == settings.manual_md5:
        return destino

    conteudo = download._buscar(settings.manual_url)
    obtido = hashlib.md5(conteudo, usedforsecurity=False).hexdigest()
    if obtido != settings.manual_md5:
        # O índice responderia perguntas com o conteúdo de outro documento — e um PDF
        # trocado na origem é exatamente o caminho de uma instrução plantada no contexto.
        raise ManualCorrompidoError(f"md5 do manual é {obtido}, esperado {settings.manual_md5}")

    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_bytes(conteudo)
    return destino


if __name__ == "__main__":
    print(baixar_manual())
