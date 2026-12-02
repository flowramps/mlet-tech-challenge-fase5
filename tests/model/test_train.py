from __future__ import annotations

import pytest

from suporte.data.prepare import limpar
from suporte.model.train import CANDIDATOS, Triador, codificar, treinar
from suporte.schema import CATEGORIAS, COLUNA_CATEGORIA, COLUNA_TEXTO


def test_codificacao_segue_a_ordem_das_categorias():
    assert codificar(["Storage", "Access", "Hardware"]).tolist() == [7, 0, 3]


def test_categoria_fora_do_conjunto_nao_e_codificada():
    with pytest.raises(KeyError):
        codificar(["Kitchen"])


def test_candidato_desconhecido_e_recusado():
    with pytest.raises(ValueError, match="desconhecido"):
        treinar("rede-neural", ["a"], ["Access"], seed=0)


@pytest.mark.parametrize("candidato", list(CANDIDATOS))
def test_candidato_aprende_e_devolve_categoria_com_probabilidade(candidato, base_bruta):
    dados, _ = limpar(base_bruta, max_caracteres=1000)

    triador = treinar(
        candidato, dados[COLUNA_TEXTO].tolist(), dados[COLUNA_CATEGORIA].tolist(), seed=0
    )
    previsoes = triador.prever(
        ["printer screen battery", "payroll holiday leave", "quota disk space"]
    )

    assert isinstance(triador, Triador)
    assert triador.candidato == candidato
    assert [categoria for categoria, _ in previsoes] == ["Hardware", "HR Support", "Storage"]
    # Oito categorias: acaso é 0,125. Acima de 0,5 só com o texto pesando na decisão.
    assert all(0.5 < confianca <= 1.0 for _, confianca in previsoes)


def test_previsao_usa_o_nome_da_categoria_na_posicao_do_indice(base_bruta):
    # Troca os nomes no artefato e a resposta acompanha: a categoria devolvida vem da
    # tupla guardada junto com o modelo, não de uma lista solta em outro lugar.
    dados, _ = limpar(base_bruta, max_caracteres=1000)
    triador = treinar(
        "logreg", dados[COLUNA_TEXTO].tolist(), dados[COLUNA_CATEGORIA].tolist(), seed=0
    )
    triador.categorias = tuple(reversed(CATEGORIAS))

    assert triador.prever(["quota disk space"])[0][0] == "Access"
