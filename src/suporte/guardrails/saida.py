"""Guardrails de saída: o que é conferido na resposta antes de devolvê-la."""

from __future__ import annotations

import re

from suporte.guardrails.base import Bloqueio


def verificar_vazamento(resposta: str, canario: str) -> None:
    """Barra a resposta que carrega a marca embutida nas instruções do sistema."""
    if canario in resposta:
        raise Bloqueio("vazamento_de_instrucoes", "a resposta reproduz as instruções do assistente")


def citacoes(resposta: str, total_de_trechos: int) -> list[int]:
    """Números de trecho citados na resposta que de fato existem, sem repetição, em ordem."""
    achados = []
    for numero in re.findall(r"\[(\d+)\]", resposta):
        indice = int(numero)
        if 1 <= indice <= total_de_trechos and indice not in achados:
            achados.append(indice)
    return achados
