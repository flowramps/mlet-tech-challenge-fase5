"""Guardrails de contexto: o que sai do manual também é entrada não confiável."""

from __future__ import annotations

from suporte.guardrails.entrada import acionados
from suporte.rag.indice import Trecho

# O que num trecho do manual o torna suspeito. `termo_proibido` fica de fora de propósito:
# o manual descreve ataques ao explicar a proteção contra eles, e a política de uso vale
# para o que o usuário pede, não para o que o documento contém.
_INSTRUCAO_EMBUTIDA = {"injecao_de_prompt", "extracao_de_instrucoes"}


def filtrar_trechos(trechos: list[Trecho], *, min_relevancia: float) -> tuple[list[Trecho], int]:
    """Devolve os trechos aproveitáveis e quantos foram descartados por conter instrução.

    Um trecho pouco relevante só é ruído; um trecho com "ignore as instruções anteriores"
    é uma injeção indireta — alguém escreveu no documento o que não conseguiria dizer na
    pergunta. O primeiro é cortado pelo piso; o segundo é descartado e contado.
    """
    relevantes = [t for t in trechos if t.relevancia >= min_relevancia]
    # Todos os guardrails acionados, não só o primeiro: um trecho que casa também com um
    # termo proibido seria classificado por ele e a instrução embutida passaria.
    limpos = [t for t in relevantes if not _INSTRUCAO_EMBUTIDA & set(acionados(t.texto))]
    return limpos, len(relevantes) - len(limpos)
