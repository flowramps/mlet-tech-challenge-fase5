"""Simulação da degradação dos dados que chegam ao modelo de triagem.

Três mudanças que um service desk sofre sem que nenhum chamado fique inválido — todos
continuam passando pela validação de entrada da API:

- **canal**: os chamados passam a vir de um chat, e ficam mais curtos;
- **digitação**: escritos no celular, chegam com letras trocadas;
- **mistura**: uma categoria passa a dominar (uma migração de login gera uma onda de
  chamados de acesso).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from suporte.schema import COLUNA_CATEGORIA, COLUNA_TEXTO


@dataclass(frozen=True)
class Cenario:
    """Intensidade de cada mudança. O cenário de controle não muda nada."""

    nome: str
    max_palavras: int | None = None
    fracao_com_erro: float = 0.0
    categoria_em_alta: str | None = None
    multiplicador: float = 1.0


# Conjunto fechado, em ordem crescente de intensidade: o nome vira rótulo de métrica e nome
# de arquivo. O controle existe para provar que o relatório não acusa drift onde não há.
CENARIOS: tuple[Cenario, ...] = (
    Cenario("controle"),
    Cenario("leve", max_palavras=40, fracao_com_erro=0.10, categoria_em_alta="Access",
            multiplicador=1.5),
    Cenario("moderado", max_palavras=20, fracao_com_erro=0.25, categoria_em_alta="Access",
            multiplicador=2.5),
    Cenario("severo", max_palavras=10, fracao_com_erro=0.45, categoria_em_alta="Access",
            multiplicador=4.0),
)  # fmt: skip


def encurtar(texto: str, max_palavras: int) -> str:
    """Mantém só as primeiras palavras, como numa mensagem de chat."""
    return " ".join(texto.split()[:max_palavras])


def trocar_letras(texto: str, fracao: float, rng: np.random.Generator) -> str:
    """Troca duas letras vizinhas no miolo de uma fração das palavras de 4 letras ou mais."""
    palavras = texto.split()
    for i, palavra in enumerate(palavras):
        if len(palavra) >= 4 and rng.random() < fracao:
            j = int(rng.integers(1, len(palavra) - 2))
            palavras[i] = palavra[:j] + palavra[j + 1] + palavra[j] + palavra[j + 2 :]
    return " ".join(palavras)


def mudar_mistura(
    dados: pd.DataFrame, categoria: str, multiplicador: float, rng: np.random.Generator
) -> pd.DataFrame:
    """Reamostra o lote, com reposição, dando à categoria o peso multiplicado."""
    pesos = np.where(dados[COLUNA_CATEGORIA] == categoria, multiplicador, 1.0)
    escolhidos = rng.choice(len(dados), size=len(dados), replace=True, p=pesos / pesos.sum())
    return dados.iloc[escolhidos].reset_index(drop=True)


def aplicar(dados: pd.DataFrame, cenario: Cenario, *, seed: int) -> pd.DataFrame:
    """Devolve o lote de produção do cenário. O rótulo verdadeiro de cada chamado não muda."""
    rng = np.random.default_rng(seed)
    lote = dados.reset_index(drop=True)
    if cenario.categoria_em_alta is not None:
        lote = mudar_mistura(lote, cenario.categoria_em_alta, cenario.multiplicador, rng)
    textos = lote[COLUNA_TEXTO].tolist()
    if cenario.max_palavras is not None:
        textos = [encurtar(t, cenario.max_palavras) for t in textos]
    if cenario.fracao_com_erro > 0:
        textos = [trocar_letras(t, cenario.fracao_com_erro, rng) for t in textos]
    return lote.assign(**{COLUNA_TEXTO: textos})
