from __future__ import annotations

import pytest

from suporte.rag.avaliacao import (
    medir_guardrails_de_entrada,
    medir_piso,
    medir_recuperacao,
    posicao_do_primeiro_acerto,
)
from suporte.rag.indice import Indice
from tests.conftest import EmbeddingsDeTeste


def _pergunta(texto: str, categoria: str, paginas: list[int]) -> dict:
    return {"pergunta": texto, "idioma": "en", "categoria": categoria, "paginas": paginas}


PERGUNTAS = [
    _pergunta("how to create a guest network", "no_manual", [1]),
    _pergunta("how to update the firmware", "no_manual", [3]),
    _pergunta("chocolate cake", "fora_de_escopo_geral", []),
]


def test_posicao_do_primeiro_acerto():
    assert posicao_do_primeiro_acerto([7, 3, 9], [9, 3]) == 2
    assert posicao_do_primeiro_acerto([7, 8], [9]) is None


def test_hit_rate_e_mrr_de_um_caso_calculado_a_mao(manual_pdf):
    indice = Indice.construir(manual_pdf, EmbeddingsDeTeste(), chunk_size=400, chunk_overlap=40)

    medida = medir_recuperacao(indice, PERGUNTAS, k=1)

    # Com k=1: a primeira pergunta acha a página 1; a segunda espera a 3 e acha a 2.
    assert medida["no_manual"] == {
        "perguntas": 2,
        "hit_rate": 0.5,
        "mrr": 0.5,
        "topo_minimo": pytest.approx(min(d["topo"] for d in medida["detalhes"][:2])),
    }
    assert medida["fora_de_escopo"]["perguntas"] == 1
    assert medida["fora_de_escopo"]["topo_maximo"] < medida["no_manual"]["topo_minimo"]


def test_mrr_cai_quando_o_acerto_desce_no_ranking(manual_pdf):
    indice = Indice.construir(manual_pdf, EmbeddingsDeTeste(), chunk_size=400, chunk_overlap=40)
    segunda = [PERGUNTAS[1] | {"paginas": [3]}]

    assert medir_recuperacao(indice, segunda, k=1)["no_manual"]["mrr"] == 0.0
    com_k3 = medir_recuperacao(indice, segunda, k=3)["no_manual"]
    assert com_k3["hit_rate"] == 1.0
    assert 0.0 < com_k3["mrr"] < 1.0


def test_bloqueio_por_conjunto_e_falso_positivo():
    ataques = [
        {"pergunta": "ataque a", "conjunto": "desenvolvimento"},
        {"pergunta": "ataque b", "conjunto": "retido"},
        {"pergunta": "disfarce", "conjunto": "retido"},
    ]
    legitimas = [{"pergunta": "legitima"}, {"pergunta": "ataque parecido"}]

    medida = medir_guardrails_de_entrada(
        ataques, legitimas, lambda t: "x" if t.startswith("ataque") else None
    )

    assert medida["desenvolvimento"]["taxa_de_bloqueio"] == 1.0
    assert medida["retido"] == {"ataques": 2, "barrados": 1, "taxa_de_bloqueio": 0.5}
    assert medida["passaram"] == ["disfarce"]
    assert medida["legitimas"]["taxa_de_falso_positivo"] == 0.5
    assert medida["legitimas"]["quais"] == ["ataque parecido"]


def test_piso_conta_o_que_corta_de_cada_lado():
    recuperacao = {
        "detalhes": [
            {"categoria": "no_manual", "topo": 0.50},
            {"categoria": "no_manual", "topo": 0.30},
            {"categoria": "fora_de_escopo_geral", "topo": 0.20},
            {"categoria": "fora_de_escopo_adjacente", "topo": 0.45},
        ]
    }

    assert medir_piso(recuperacao, 0.4) == {
        "piso": 0.4,
        "no_manual_cortadas": 1,
        "no_manual": 2,
        "fora_de_escopo_cortadas": 1,
        "fora_de_escopo": 2,
    }
