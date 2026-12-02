"""Fronteira com o modelo de linguagem. O serviço de chat fala com isto, nunca com o provedor."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from suporte.config import Settings
from suporte.rag.prompt import SEM_RESPOSTA

BACKENDS = ("gemini", "extrativo")


class LlmIndisponivelError(RuntimeError):
    """O provedor não respondeu (cota, rede, indisponibilidade). Vira HTTP 503."""


@dataclass(frozen=True)
class Geracao:
    texto: str
    tokens_de_entrada: int
    tokens_de_saida: int


class Gerador(Protocol):
    """Gera a resposta a partir das instruções e da mensagem já montadas."""

    nome: str

    def gerar(self, sistema: str, usuario: str) -> Geracao: ...


class GeradorGemini:
    def __init__(self, settings: Settings) -> None:
        if settings.gemini_api_key is None:
            raise RuntimeError(
                "SUPORTE_GEMINI_API_KEY não definida; defina a chave ou use "
                "SUPORTE_LLM_BACKEND=extrativo"
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        self.nome = settings.gemini_model
        self._modelo = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key.get_secret_value(),
            temperature=settings.llm_temperatura,
            max_output_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_segundos,
            max_retries=1,
        )

    def gerar(self, sistema: str, usuario: str) -> Geracao:
        try:
            resposta = self._modelo.invoke([("system", sistema), ("human", usuario)])
        except Exception as erro:
            # O texto da exceção do provedor pode trazer a URL com a chave; só o tipo sai.
            raise LlmIndisponivelError(type(erro).__name__) from None
        uso = resposta.usage_metadata or {}
        return Geracao(
            texto=resposta.text.strip() if hasattr(resposta, "text") else str(resposta.content),
            tokens_de_entrada=int(uso.get("input_tokens", 0)),
            tokens_de_saida=int(uso.get("output_tokens", 0)),
        )


class GeradorExtrativo:
    """Devolve o início do trecho mais relevante, com a citação. Sem rede, sem chave.

    Não é um modelo de linguagem e não tenta parecer um: existe para que a busca, os
    guardrails e a API sejam exercitados de ponta a ponta onde não há credencial.
    """

    nome = "extrativo"

    def gerar(self, sistema: str, usuario: str) -> Geracao:
        primeiro = re.search(r'<trecho numero="1"[^>]*>\n(.*?)\n</trecho>', usuario, re.DOTALL)
        texto = f"{primeiro.group(1)[:600].strip()} [1]" if primeiro else SEM_RESPOSTA
        return Geracao(texto=texto, tokens_de_entrada=0, tokens_de_saida=0)


def criar_gerador(settings: Settings) -> Gerador:
    """Resolve o backend por configuração — trocar não reescreve nem recompila nada."""
    if settings.llm_backend == "gemini":
        return GeradorGemini(settings)
    if settings.llm_backend == "extrativo":
        return GeradorExtrativo()
    raise ValueError(f"llm_backend desconhecido: {settings.llm_backend!r}; use um de {BACKENDS}")
