"""Serviço de chat: a ordem das camadas entre a pergunta e a resposta."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from suporte.config import Settings
from suporte.guardrails.contexto import filtrar_trechos
from suporte.guardrails.entrada import verificar_pergunta
from suporte.guardrails.saida import citacoes, verificar_vazamento
from suporte.privacidade.mascarar import mascarar
from suporte.rag import prompt
from suporte.rag.embeddings import criar_embeddings
from suporte.rag.indice import Indice, Trecho
from suporte.rag.llm import Gerador, criar_gerador
from suporte.rag.manual import baixar_manual

# Conjunto fechado dos motivos de recusa.
FORA_DO_MANUAL = "fora_do_manual"
SEM_FONTE = "sem_fonte"

RECUSA = "Não encontrei essa informação no manual."


@dataclass(frozen=True)
class Resposta:
    respondida: bool
    texto: str
    fontes: list[Trecho] = field(default_factory=list)
    motivo_da_recusa: str | None = None
    trechos_descartados: int = 0
    modelo: str = ""
    tokens_de_entrada: int = 0
    tokens_de_saida: int = 0
    latencia_ms: float = 0.0
    chamou_llm: bool = False
    dados_mascarados: dict[str, int] = field(default_factory=dict)


class ServicoDeChat:
    def __init__(self, indice: Indice, gerador: Gerador, *, top_k: int, min_relevancia: float):
        self._indice = indice
        self._gerador = gerador
        self._top_k = top_k
        self._min_relevancia = min_relevancia

    @classmethod
    def montar(cls, settings: Settings) -> ServicoDeChat:
        indice = Indice.construir(
            baixar_manual(settings),
            criar_embeddings(settings.embedding_model, settings.embedding_cache_dir),
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            primeira_pagina=settings.manual_primeira_pagina,
            ultima_pagina=settings.manual_ultima_pagina,
        )
        return cls(
            indice,
            criar_gerador(settings),
            top_k=settings.top_k,
            min_relevancia=settings.min_relevancia,
        )

    @property
    def modelo(self) -> str:
        return self._gerador.nome

    @property
    def total_de_trechos(self) -> int:
        return self._indice.total_de_trechos

    def responder(self, pergunta: str) -> Resposta:
        """Entrada → máscara → busca → contexto → LLM → saída.

        Levanta ``Bloqueio`` se um guardrail barra.
        """
        inicio = time.perf_counter()

        # 1. Entrada: barrada antes de gastar busca ou token.
        verificar_pergunta(pergunta)

        # Dado pessoal sai do texto aqui. Daqui em diante — busca, prompt, provedor do
        # LLM — só existe a versão mascarada; o valor original fica nesta função.
        mascarado = mascarar(pergunta)
        pergunta = mascarado.texto

        def _recusa(motivo: str, **extra) -> Resposta:
            return Resposta(
                respondida=False,
                texto=RECUSA,
                motivo_da_recusa=motivo,
                modelo=self.modelo,
                latencia_ms=(time.perf_counter() - inicio) * 1000,
                dados_mascarados=mascarado.contagem,
                **extra,
            )

        # 2. Contexto: piso de relevância e descarte de trecho com instrução embutida.
        trechos, descartados = filtrar_trechos(
            self._indice.buscar(pergunta, self._top_k), min_relevancia=self._min_relevancia
        )
        if not trechos:
            # Nada do manual chega perto da pergunta: recusa sem chamar o LLM. É o que
            # impede o modelo de "ajudar" com o que sabe quando o documento não cobre.
            return _recusa(FORA_DO_MANUAL, trechos_descartados=descartados)

        # 3. Geração, com um identificador novo a cada chamada.
        canario = prompt.novo_canario()
        sistema, usuario = prompt.montar(pergunta, trechos, canario)
        geracao = self._gerador.gerar(sistema, usuario)
        uso = {
            "trechos_descartados": descartados,
            "tokens_de_entrada": geracao.tokens_de_entrada,
            "tokens_de_saida": geracao.tokens_de_saida,
            "chamou_llm": True,
        }

        # 4. Saída.
        verificar_vazamento(geracao.texto, canario)
        if prompt.SEM_RESPOSTA in geracao.texto:
            return _recusa(FORA_DO_MANUAL, **uso)
        citados = citacoes(geracao.texto, len(trechos))
        if not citados:
            # Resposta sem trecho que a sustente não é devolvida como se viesse do manual.
            return _recusa(SEM_FONTE, **uso)

        return Resposta(
            respondida=True,
            # Se o modelo repetiu um marcador, o valor volta aqui, fora do modelo.
            texto=mascarado.reidratar(geracao.texto),
            dados_mascarados=mascarado.contagem,
            fontes=[trechos[i - 1] for i in citados],
            modelo=self.modelo,
            latencia_ms=(time.perf_counter() - inicio) * 1000,
            **uso,
        )
