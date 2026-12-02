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
    modelo: str = Field(description="Candidato de triagem publicado.")
    llm: str = Field(description="Modelo de linguagem que gera as respostas.")
    trechos_indexados: int = Field(description="Trechos do manual no índice em memória.")


class Pergunta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pergunta: TextoDoChamado = Field(
        description=f"Dúvida sobre o equipamento, de 1 a {MAX_CARACTERES} caracteres.",
        examples=["Como eu crio uma rede para convidados?"],
    )


class Fonte(BaseModel):
    pagina: int = Field(description="Página do PDF de onde o trecho foi tirado.")
    trecho: str = Field(description="Início do trecho citado.")
    relevancia: float = Field(description="Similaridade do trecho com a pergunta (cosseno).")


class Uso(BaseModel):
    modelo: str
    chamou_llm: bool
    tokens_de_entrada: int
    tokens_de_saida: int
    latencia_ms: float


class RespostaDoChat(BaseModel):
    respondida: bool = Field(description="Falso quando o manual não cobre a pergunta.")
    resposta: str
    fontes: list[Fonte]
    motivo_da_recusa: Literal["fora_do_manual", "sem_fonte"] | None = None
    trechos_descartados: int = Field(
        description="Trechos recuperados e descartados por conterem instrução embutida."
    )
    dados_mascarados: dict[str, int] = Field(
        description="Quantos dados pessoais de cada tipo foram mascarados antes do LLM.",
        examples=[{"CPF": 1, "EMAIL": 1}],
    )
    uso: Uso


class BloqueioDeGuardrail(BaseModel):
    guardrail: str = Field(description="Nome do guardrail que barrou a requisição.")
    motivo: str


class Atendimento(BaseModel):
    triagem: Triagem
    chat: RespostaDoChat | None = Field(
        description="Presente só quando a triagem encaminha para a resposta assistida."
    )
