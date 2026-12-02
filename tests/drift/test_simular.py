from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from suporte.drift.simular import CENARIOS, Cenario, aplicar, encurtar, mudar_mistura, trocar_letras
from suporte.schema import COLUNA_CATEGORIA, COLUNA_TEXTO


@pytest.fixture
def lote():
    return pd.DataFrame(
        {
            COLUNA_TEXTO: [f"printer keeps failing after update number {i}" for i in range(400)],
            COLUNA_CATEGORIA: ["Access"] * 100 + ["Hardware"] * 300,
        }
    )


def test_cenarios_sao_um_conjunto_fechado_em_ordem_de_intensidade():
    assert [c.nome for c in CENARIOS] == ["controle", "leve", "moderado", "severo"]
    erros = [c.fracao_com_erro for c in CENARIOS]
    assert erros == sorted(erros)


def test_encurtar_mantem_as_primeiras_palavras():
    assert encurtar("one two three four", 2) == "one two"
    assert encurtar("one two", 5) == "one two"


def test_troca_de_letras_so_embaralha_o_miolo_de_palavras_longas():
    rng = np.random.default_rng(0)

    trocado = trocar_letras("the printer is not working", 1.0, rng).split()

    # Palavras de até três letras ficam como estão; nas outras, as mesmas letras, com a
    # primeira e a última no lugar.
    assert trocado[0] == "the" and trocado[2] == "is" and trocado[3] == "not"
    for original, novo in (("printer", trocado[1]), ("working", trocado[4])):
        assert novo != original
        assert sorted(novo) == sorted(original)
        assert (novo[0], novo[-1]) == (original[0], original[-1])


def test_fracao_zero_nao_altera_o_texto():
    texto = "the printer is not working"
    assert trocar_letras(texto, 0.0, np.random.default_rng(0)) == texto


def test_fracao_de_palavras_alteradas_acompanha_o_parametro():
    texto = " ".join(["printer"] * 2000)
    alteradas = sum(
        p != "printer" for p in trocar_letras(texto, 0.25, np.random.default_rng(0)).split()
    )
    assert 0.20 < alteradas / 2000 < 0.30


def test_mistura_aumenta_a_fatia_da_categoria_sem_mudar_o_tamanho_do_lote(lote):
    novo = mudar_mistura(lote, "Access", 4.0, np.random.default_rng(0))

    # 100 de 400 com peso 4: fatia esperada de 400/700 = 0,571.
    fatia = (novo[COLUNA_CATEGORIA] == "Access").mean()
    assert len(novo) == len(lote)
    assert 0.50 < fatia < 0.64


def test_controle_devolve_o_lote_intacto(lote):
    assert aplicar(lote, CENARIOS[0], seed=1).equals(lote)


def test_cenario_preserva_o_rotulo_de_cada_chamado(lote):
    # A simulação muda como o chamado chega, não o que ele é. Se texto e rótulo se
    # desalinhassem na reamostragem, a queda de acurácia medida seria artefato.
    marcado = lote.assign(**{COLUNA_TEXTO: lote[COLUNA_CATEGORIA] + " ticket about printer"})
    severo = Cenario("severo", fracao_com_erro=0.0, categoria_em_alta="Access", multiplicador=4.0)

    novo = aplicar(marcado, severo, seed=1)

    assert (novo[COLUNA_TEXTO].str.split().str[0] == novo[COLUNA_CATEGORIA]).all()


def test_mesma_semente_mesmo_lote(lote):
    severo = CENARIOS[-1]
    assert aplicar(lote, severo, seed=7).equals(aplicar(lote, severo, seed=7))
    assert not aplicar(lote, severo, seed=7).equals(aplicar(lote, severo, seed=8))
