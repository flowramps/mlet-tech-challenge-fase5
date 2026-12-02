"""Contrato de entrada e saída da API."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from suporte.schema import MAX_CARACTERES

# Espaço nas pontas é removido antes de medir: um chamado só de espaços é um chamado
# vazio, e sem isso passaria pela checagem de tamanho mínimo.
TextoDoChamado = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_CARACTERES)
]


class Chamado(BaseModel):
    # `extra="forbid"`: um campo com nome errado (`text`, `mensagem`) vira erro explícito
    # em vez de ser ignorado em silêncio.
    model_config = ConfigDict(extra="forbid")

    texto: TextoDoChamado = Field(
        description=f"Texto do chamado, de 1 a {MAX_CARACTERES} caracteres.",
        examples=["my laptop screen stays black after the update, please help"],
    )


class Triagem(BaseModel):
    categoria: str = Field(description="Categoria prevista pelo modelo.")
    confianca: float = Field(description="Probabilidade atribuída à categoria prevista.")
    tecnico: bool = Field(description="Se a categoria é atendida pelo manual técnico.")
    encaminhamento: Literal["resposta_assistida", "fila_humana"]
    # O modelo prevê a categoria; o encaminhamento sai de uma tabela fixa. A resposta diz
    # isso para que ninguém leia a decisão de rota como predição.
    origem_do_encaminhamento: Literal["regra_de_negocio"] = "regra_de_negocio"
    modelo: str = Field(description="Candidato que está publicado.")


class Saude(BaseModel):
    status: Literal["ok"] = "ok"
    modelo: str
