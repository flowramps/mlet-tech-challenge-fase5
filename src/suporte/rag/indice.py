"""Do PDF ao índice vetorial em memória: leitura, quebra em trechos e busca."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


class _Normalizados(Embeddings):
    """Entrega vetores de norma 1, qualquer que seja o modelo por baixo.

    Com norma 1 o produto interno é o cosseno. Sem isto, a escala da pontuação dependeria
    de o modelo normalizar ou não a própria saída, e o piso de relevância calibrado para
    um modelo não significaria nada para outro.
    """

    def __init__(self, base: Embeddings) -> None:
        self._base = base

    @staticmethod
    def _unitario(vetor: list[float]) -> list[float]:
        norma = math.sqrt(sum(v * v for v in vetor)) or 1.0
        return [v / norma for v in vetor]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._unitario(v) for v in self._base.embed_documents(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self._unitario(self._base.embed_query(text))


@dataclass(frozen=True)
class Trecho:
    """Pedaço do manual devolvido pela busca."""

    texto: str
    pagina: int
    relevancia: float


class Indice:
    """Banco vetorial em memória sobre os trechos do manual."""

    def __init__(self, banco: FAISS, total_de_trechos: int) -> None:
        self._banco = banco
        self.total_de_trechos = total_de_trechos

    @classmethod
    def construir(
        cls,
        pdf: Path | str,
        embeddings: Embeddings,
        *,
        chunk_size: int,
        chunk_overlap: int,
        primeira_pagina: int = 1,
        ultima_pagina: int | None = None,
    ) -> Indice:
        """Lê o PDF, quebra em trechos e indexa as páginas do intervalo (a partir de 1)."""
        paginas = [
            pagina
            for pagina in PyPDFLoader(str(pdf)).load()
            if primeira_pagina <= pagina.metadata["page"] + 1 <= (ultima_pagina or 10**9)
        ]
        # Quebra recursiva: tenta parágrafo, depois linha, depois frase, e só corta no
        # meio de uma frase se nada disso couber — um passo numerado do manual fica
        # inteiro num trecho sempre que possível. A sobreposição cobre o passo que cairia
        # exatamente na fronteira.
        divisor = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        trechos = divisor.split_documents(paginas)
        if not trechos:
            raise ValueError(f"nenhum texto extraído de {pdf}")
        banco = FAISS.from_documents(
            trechos,
            _Normalizados(embeddings),
            distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
        )
        return cls(banco, len(trechos))

    def buscar(self, pergunta: str, k: int) -> list[Trecho]:
        """Os ``k`` trechos mais próximos da pergunta, do mais para o menos relevante."""
        achados = self._banco.similarity_search_with_score(pergunta, k=k)
        return [
            # `page` do leitor começa em zero; a página que o leitor de PDF mostra, em um.
            Trecho(texto=d.page_content, pagina=int(d.metadata["page"]) + 1, relevancia=float(s))
            for d, s in achados
        ]
