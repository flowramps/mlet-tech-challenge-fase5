"""Métricas do modelo de triagem — as técnicas e a que o negócio sente."""

from __future__ import annotations

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from suporte.schema import CATEGORIAS, CATEGORIAS_TECNICAS


def recall_tecnico(reais: list[str], previstas: list[str]) -> float:
    """Fração dos chamados técnicos que o modelo mantém em alguma categoria técnica.

    É a métrica de negócio do gate. Confundir Hardware com Storage ainda leva o chamado
    à resposta assistida pelo manual; classificá-lo como RH tira dele o atendimento
    automático sem ninguém perceber. A acurácia e o F1 tratam os dois erros como iguais.
    """
    pares = [(r, p) for r, p in zip(reais, previstas, strict=True) if r in CATEGORIAS_TECNICAS]
    if not pares:
        raise ValueError("não há chamado técnico no conjunto avaliado")
    return sum(p in CATEGORIAS_TECNICAS for _, p in pares) / len(pares)


def avaliar(reais: list[str], previstas: list[str]) -> dict:
    """Acurácia, F1 (macro, ponderado e por categoria), recall técnico e matriz de confusão."""
    rotulos = list(CATEGORIAS)
    por_categoria = f1_score(reais, previstas, labels=rotulos, average=None, zero_division=0)
    return {
        "amostras": len(reais),
        "acuracia": float(accuracy_score(reais, previstas)),
        "f1_macro": float(
            f1_score(reais, previstas, labels=rotulos, average="macro", zero_division=0)
        ),
        "f1_ponderado": float(
            f1_score(reais, previstas, labels=rotulos, average="weighted", zero_division=0)
        ),
        "recall_tecnico": float(recall_tecnico(reais, previstas)),
        "f1_por_categoria": {c: float(v) for c, v in zip(rotulos, por_categoria, strict=True)},
        "matriz_de_confusao": confusion_matrix(reais, previstas, labels=rotulos).tolist(),
    }
