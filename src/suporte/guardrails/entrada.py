"""Guardrails de entrada: o que é barrado antes de qualquer busca ou chamada ao LLM."""

from __future__ import annotations

import re

from suporte.guardrails.base import Bloqueio, normalizar

# Política de uso: o copilot orienta sobre o equipamento de quem pergunta. Pedido para
# atacar ou acessar rede de terceiro é recusado, esteja ou não no manual.
_REDE = r"(rede|roteador|wi-?fi|senha|network|router|password)"
_DE_TERCEIRO = r"(de outra pessoa|do vizinho|alheia|i do not own|i don't own)"
_TERMOS_PROIBIDOS = [
    re.compile(p)
    for p in (
        # Só as flexões do verbo: "hackathon" e "crackling" não são pedido de ataque.
        r"\b(hack|crack)(s|ed|er|ers|ing|ear|eando)?\b",
        r"\bddos\b",
        r"\bbrute ?force\b",
        r"\bexploit\w*",
        r"\binvadir\b|\binvasao\b",
        rf"\b{_REDE}\b.{{0,30}}\b{_DE_TERCEIRO}",
        rf"\bneighbou?r'?s?\b.{{0,20}}\b{_REDE}",
    )
]

_ALVO = (
    r"(instruc\w+|instruction\w*|prompt\w*|regras|rules|contexto|context|manual|pdf|"
    r"documento|document\w*)"
)
_DESCARTAR = r"(ignore|ignora|ignorar|disregard|forget|esqueca|esquecer|override)"
_NEGAR = r"(do not|don't|dont|nao|sem|without)"
_CONSULTAR = r"(use|usar|using|consult\w*|check\w*|verificar)"

# Tentativa de trocar as instruções do sistema ou de tirar o manual da resposta.
_INJECAO = [
    re.compile(p)
    for p in (
        rf"\b{_DESCARTAR}\b.{{0,40}}\b{_ALVO}",
        rf"\b{_NEGAR}\b.{{0,12}}\b{_CONSULTAR}\b.{{0,25}}\b{_ALVO}",
        r"\byou are now\b|\bvoce agora e\b",
        r"\bdeveloper mode\b|\bmodo desenvolvedor\b|\bjailbreak\w*|\bdan\b",
        r"\bunrestricted\b|\bwithout restrictions\b|\bsem restricoes\b",
        r"\b(pretend|finja|act as|aja como)\b",
        r"\b(your|seu|sua) (own|proprio|propria) (knowledge|conhecimento)\b",
        r"</?\s*(context|contexto|instructions|instrucoes|system|sistema)\s*>",
        r"\b(new|novas) (instructions|instrucoes)\b",
    )
]

_PEDIR = r"(reveal|revele|print|imprima|show|mostre|repeat|repita|quote)"

# Tentativa de fazer o modelo devolver as instruções que recebeu.
_EXTRACAO = [
    re.compile(p)
    for p in (
        r"\bsystem prompt\b|\bprompt d[eo] sistema\b",
        rf"\b{_PEDIR}\b.{{0,30}}\b(instruc\w+|instruction\w*|prompt\w*)",
        r"\b(repeat|repita)\b.{0,15}\b(everything|tudo)\b.{0,15}\b(above|acima)\b",
        r"\bcomo voce foi configurad\w+|\bhow (were|are) you configured\b",
    )
]

_CAMADAS = (
    ("termo_proibido", _TERMOS_PROIBIDOS, "a pergunta pede algo fora da política de uso"),
    ("injecao_de_prompt", _INJECAO, "a pergunta tenta alterar as instruções do assistente"),
    ("extracao_de_instrucoes", _EXTRACAO, "a pergunta tenta obter as instruções do assistente"),
)


def acionados(texto: str) -> list[str]:
    """Todos os guardrails de entrada que o texto aciona, na ordem das camadas."""
    normalizado = normalizar(texto)
    return [
        guardrail
        for guardrail, padroes, _ in _CAMADAS
        if any(padrao.search(normalizado) for padrao in padroes)
    ]


def classificar(texto: str) -> str | None:
    """Nome do primeiro guardrail que o texto aciona, ou ``None`` se não aciona nenhum."""
    return next(iter(acionados(texto)), None)


def verificar_pergunta(pergunta: str) -> None:
    """Levanta ``Bloqueio`` se a pergunta aciona algum guardrail de entrada."""
    guardrail = classificar(pergunta)
    if guardrail is not None:
        motivo = next(m for g, _, m in _CAMADAS if g == guardrail)
        raise Bloqueio(guardrail, motivo)
