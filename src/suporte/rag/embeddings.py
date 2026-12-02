"""Modelo de embedding local: nenhum texto sai da máquina para virar vetor."""

from __future__ import annotations

from pathlib import Path

from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_core.embeddings import Embeddings


def criar_embeddings(modelo: str, cache_dir: Path | None = None) -> Embeddings:
    # ONNX em CPU, sem PyTorch: a imagem não carrega um framework de treino para fazer
    # inferência de um modelo de 220 MB.
    return FastEmbedEmbeddings(model_name=modelo, cache_dir=str(cache_dir) if cache_dir else None)
