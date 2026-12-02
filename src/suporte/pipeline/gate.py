"""Gate de promoção: decide se o candidato recém-treinado substitui o modelo publicado."""

from __future__ import annotations


class QualityGateError(RuntimeError):
    """Candidato reprovado num piso absoluto de qualidade.

    Sinaliza que algo está errado com o treino: o candidato não é utilizável. A execução
    deve **falhar** — alguém precisa investigar.
    """


# O sufixo `Error` que a N818 pede é justamente o que esta classe não pode ter: ela
# sinaliza um desfecho normal do pipeline, e o nome é metade da distinção que o módulo mantém.
class ModelNotPromoted(RuntimeError):  # noqa: N818
    """Candidato utilizável, porém não melhor que o modelo já publicado.

    Deliberadamente **não** é subclasse de QualityGateError: é um desfecho normal, não um
    defeito. Sobre a mesma base o retreino reproduz o modelo publicado, então esta é a
    saída esperada de toda execução depois da primeira — tratá-la como falha deixaria a
    esteira vermelha para sempre e o alarme perderia o sentido.
    """


def verificar(
    candidato: dict,
    publicado: dict | None,
    *,
    min_f1_macro: float,
    min_recall_tecnico: float,
) -> None:
    """Levanta a exceção correspondente ao desfecho; não levanta nada se é para promover."""
    pisos = []
    if candidato["f1_macro"] < min_f1_macro:
        pisos.append(f"f1_macro {candidato['f1_macro']:.4f} abaixo do piso {min_f1_macro:.4f}")
    if candidato["recall_tecnico"] < min_recall_tecnico:
        pisos.append(
            f"recall_tecnico {candidato['recall_tecnico']:.4f} abaixo do piso "
            f"{min_recall_tecnico:.4f}"
        )
    if pisos:
        raise QualityGateError("; ".join(pisos))

    if publicado is None:
        return

    motivos = []
    if candidato["f1_macro"] <= publicado["f1_macro"]:
        motivos.append(
            f"f1_macro {candidato['f1_macro']:.4f} não supera o publicado "
            f"{publicado['f1_macro']:.4f}"
        )
    # Um F1 melhor comprado com mais chamado técnico saindo da fila assistida é um modelo
    # pior para quem abre o chamado; o F1 sozinho não enxerga essa troca.
    if candidato["recall_tecnico"] < publicado["recall_tecnico"]:
        motivos.append(
            f"recall_tecnico {candidato['recall_tecnico']:.4f} piora o publicado "
            f"{publicado['recall_tecnico']:.4f}"
        )
    if motivos:
        raise ModelNotPromoted("; ".join(motivos))
