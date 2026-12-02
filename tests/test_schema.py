from __future__ import annotations

import pytest

from suporte.schema import CATEGORIAS, CATEGORIAS_TECNICAS, MAX_CARACTERES, eh_tecnico


def test_ordem_das_categorias_esta_travada():
    # O índice de cada categoria é o inteiro que o modelo publicado aprendeu. Reordenar a
    # tupla faria um modelo já treinado responder "Storage" onde aprendeu "Purchase".
    assert CATEGORIAS == (
        "Access",
        "Administrative rights",
        "HR Support",
        "Hardware",
        "Internal Project",
        "Miscellaneous",
        "Purchase",
        "Storage",
    )


def test_toda_categoria_tecnica_existe():
    assert set(CATEGORIAS) > CATEGORIAS_TECNICAS


@pytest.mark.parametrize(
    ("categoria", "esperado"),
    [("Hardware", True), ("Storage", True), ("HR Support", False), ("Purchase", False)],
)
def test_regra_de_encaminhamento(categoria, esperado):
    assert eh_tecnico(categoria) is esperado


def test_categoria_fora_do_conjunto_nao_vira_fila_humana_em_silencio():
    with pytest.raises(ValueError, match="desconhecida"):
        eh_tecnico("Hardwares")


def test_limite_de_caracteres():
    assert MAX_CARACTERES == 1000
