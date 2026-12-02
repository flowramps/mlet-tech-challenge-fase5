"""Limpeza auditável e particionamento estratificado da base de chamados."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from suporte.schema import (
    CATEGORIAS,
    COLUNA_CATEGORIA,
    COLUNA_CATEGORIA_BRUTA,
    COLUNA_TEXTO,
    COLUNA_TEXTO_BRUTA,
)


@dataclass(frozen=True)
class RelatorioDeLimpeza:
    """Quantas linhas cada regra afetou — a limpeza deixa rastro, não some com dado."""

    linhas_lidas: int
    sem_texto: int
    categoria_desconhecida: int
    duplicadas: int
    truncadas: int
    linhas_finais: int

    def como_dict(self) -> dict[str, int]:
        return asdict(self)


def limpar(bruto: pd.DataFrame, *, max_caracteres: int) -> tuple[pd.DataFrame, RelatorioDeLimpeza]:
    """Aplica as regras de limpeza, na ordem, e conta o efeito de cada uma."""
    dados = bruto.rename(
        columns={COLUNA_TEXTO_BRUTA: COLUNA_TEXTO, COLUNA_CATEGORIA_BRUTA: COLUNA_CATEGORIA}
    )[[COLUNA_TEXTO, COLUNA_CATEGORIA]]
    lidas = len(dados)

    texto = dados[COLUNA_TEXTO].fillna("").astype(str).str.strip()
    com_texto = texto != ""
    dados = dados.loc[com_texto].assign(**{COLUNA_TEXTO: texto[com_texto]})
    sem_texto = lidas - len(dados)

    conhecida = dados[COLUNA_CATEGORIA].isin(CATEGORIAS)
    categoria_desconhecida = int((~conhecida).sum())
    dados = dados.loc[conhecida]

    # O truncamento vem antes da deduplicação: dois chamados que só diferem depois do
    # limite são o mesmo texto para o modelo, e mantê-los nos dois lados da partição
    # vazaria teste para dentro do treino.
    longos = dados[COLUNA_TEXTO].str.len() > max_caracteres
    truncadas = int(longos.sum())
    dados = dados.assign(**{COLUNA_TEXTO: dados[COLUNA_TEXTO].str.slice(0, max_caracteres)})

    antes = len(dados)
    dados = dados.drop_duplicates(subset=COLUNA_TEXTO).reset_index(drop=True)
    duplicadas = antes - len(dados)

    relatorio = RelatorioDeLimpeza(
        linhas_lidas=lidas,
        sem_texto=sem_texto,
        categoria_desconhecida=categoria_desconhecida,
        duplicadas=duplicadas,
        truncadas=truncadas,
        linhas_finais=len(dados),
    )
    return dados, relatorio


def separar(
    dados: pd.DataFrame, *, test_size: float, validation_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Treino, validação e teste estratificados pela categoria.

    A validação escolhe o candidato; o teste só é lido uma vez, para medir o escolhido.
    Escolher e medir no mesmo conjunto publicaria um número otimista.
    """
    resto, teste = train_test_split(
        dados, test_size=test_size, stratify=dados[COLUNA_CATEGORIA], random_state=seed
    )
    treino, validacao = train_test_split(
        resto, test_size=validation_size, stratify=resto[COLUNA_CATEGORIA], random_state=seed
    )
    return (
        treino.reset_index(drop=True),
        validacao.reset_index(drop=True),
        teste.reset_index(drop=True),
    )


def carregar(caminho: Path | str) -> pd.DataFrame:
    """Lê uma partição já preparada, sem deixar o pandas reinterpretar texto como nulo."""
    return pd.read_csv(caminho, keep_default_na=False, dtype=str)
