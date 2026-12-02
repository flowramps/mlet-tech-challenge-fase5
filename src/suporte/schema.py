"""Vocabulário fechado do domínio: colunas, categorias e a regra que separa o que é técnico."""

from __future__ import annotations

COLUNA_TEXTO = "texto"
COLUNA_CATEGORIA = "categoria"

# Nomes das colunas no arquivo publicado; o preparo renomeia para os nomes acima.
COLUNA_TEXTO_BRUTA = "Document"
COLUNA_CATEGORIA_BRUTA = "Topic_group"

# Limite de tamanho do texto de um chamado, o mesmo no treino e na API: o modelo só vê no
# treino o que a API aceita em produção. Medido na base: 4,36% dos chamados passam de
# 1.000 caracteres (mediana 175, p95 926) e são truncados no preparo. É constante do
# domínio, não parâmetro de ambiente — mudá-la sem retreinar quebraria essa garantia.
MAX_CARACTERES = 1000

# A ordem é o contrato entre treino e inferência: o índice nesta tupla é o inteiro que o
# classificador aprende. Acrescentar uma categoria no meio trocaria o significado de todo
# modelo já publicado — por isso é tupla, e um teste trava a ordem.
CATEGORIAS: tuple[str, ...] = (
    "Access",
    "Administrative rights",
    "HR Support",
    "Hardware",
    "Internal Project",
    "Miscellaneous",
    "Purchase",
    "Storage",
)

# Regra de negócio, não predição: o modelo prevê a categoria, e esta tabela decide se o
# chamado segue para a resposta assistida por manual. Só o que um manual técnico consegue
# responder entra — pedido de compra, assunto de RH e projeto interno são fila humana.
CATEGORIAS_TECNICAS: frozenset[str] = frozenset(
    {"Access", "Administrative rights", "Hardware", "Storage"}
)


def eh_tecnico(categoria: str) -> bool:
    """Decide, pela tabela acima, se a categoria é atendida pelo manual técnico."""
    if categoria not in CATEGORIAS:
        raise ValueError(f"categoria desconhecida: {categoria!r}")
    return categoria in CATEGORIAS_TECNICAS
