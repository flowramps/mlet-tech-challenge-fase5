from __future__ import annotations

import pandas as pd

from suporte.data.prepare import carregar, limpar, separar
from suporte.schema import COLUNA_CATEGORIA, COLUNA_TEXTO


def _bruto(linhas: list[tuple[object, str]]) -> pd.DataFrame:
    return pd.DataFrame(linhas, columns=["Document", "Topic_group"])


def test_limpeza_conta_o_efeito_de_cada_regra():
    bruto = _bruto(
        [
            ("printer broken", "Hardware"),
            ("   ", "Hardware"),
            (None, "Access"),
            ("coffee machine", "Kitchen"),
            ("printer broken", "Hardware"),
            ("x" * 30, "Storage"),
        ]
    )

    dados, relatorio = limpar(bruto, max_caracteres=20)

    assert relatorio.como_dict() == {
        "linhas_lidas": 6,
        "sem_texto": 2,
        "categoria_desconhecida": 1,
        "duplicadas": 1,
        "truncadas": 1,
        "linhas_finais": 2,
    }
    assert dados[COLUNA_TEXTO].tolist() == ["printer broken", "x" * 20]
    assert list(dados.columns) == [COLUNA_TEXTO, COLUNA_CATEGORIA]


def test_textos_que_so_diferem_depois_do_limite_viram_um_so():
    # Para o modelo os dois são o mesmo texto. Se sobrevivessem como linhas distintas,
    # um poderia cair no treino e o outro no teste.
    bruto = _bruto([("a" * 10 + "final um", "Access"), ("a" * 10 + "final dois", "Access")])

    dados, relatorio = limpar(bruto, max_caracteres=10)

    assert len(dados) == 1
    assert relatorio.duplicadas == 1


def test_particoes_sao_disjuntas_estratificadas_e_cobrem_tudo(base_bruta):
    dados, _ = limpar(base_bruta, max_caracteres=1000)

    treino, validacao, teste = separar(dados, test_size=0.2, validation_size=0.25, seed=1)

    textos = [set(p[COLUNA_TEXTO]) for p in (treino, validacao, teste)]
    assert not (textos[0] & textos[1] or textos[0] & textos[2] or textos[1] & textos[2])
    assert len(treino) + len(validacao) + len(teste) == len(dados)
    # 40 por categoria: 8 no teste, e dos 32 restantes 8 na validação e 24 no treino.
    assert set(teste[COLUNA_CATEGORIA].value_counts()) == {8}
    assert set(validacao[COLUNA_CATEGORIA].value_counts()) == {8}
    assert set(treino[COLUNA_CATEGORIA].value_counts()) == {24}


def test_mesma_semente_mesma_particao(base_bruta):
    dados, _ = limpar(base_bruta, max_caracteres=1000)
    um = separar(dados, test_size=0.2, validation_size=0.2, seed=3)[2]
    dois = separar(dados, test_size=0.2, validation_size=0.2, seed=3)[2]
    outro = separar(dados, test_size=0.2, validation_size=0.2, seed=4)[2]

    assert um.equals(dois)
    assert not um.equals(outro)


def test_carregar_nao_transforma_texto_em_nulo(tmp_path):
    # "null", "NA" e "nan" são textos de chamado plausíveis; o padrão do pandas os leria
    # como ausentes e o treino quebraria ao vetorizar um float.
    arquivo = tmp_path / "p.csv"
    pd.DataFrame({COLUNA_TEXTO: ["null", "NA", "nan"], COLUNA_CATEGORIA: ["Access"] * 3}).to_csv(
        arquivo, index=False
    )

    assert carregar(arquivo)[COLUNA_TEXTO].tolist() == ["null", "NA", "nan"]
