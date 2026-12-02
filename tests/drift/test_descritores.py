from __future__ import annotations

import pytest

from suporte.data.prepare import limpar
from suporte.drift.descritores import (
    CARACTERES,
    CATEGORIA_PREVISTA,
    CONFIANCA,
    FORA_DO_VOCABULARIO,
    PALAVRAS,
    descrever,
)
from suporte.model.train import treinar
from suporte.schema import COLUNA_CATEGORIA, COLUNA_TEXTO


@pytest.fixture(scope="module")
def triador():
    from tests.conftest import gerar_base

    dados, _ = limpar(gerar_base(), max_caracteres=1000)
    return treinar("logreg", dados[COLUNA_TEXTO].tolist(), dados[COLUNA_CATEGORIA].tolist(), seed=0)


def test_descritores_de_um_texto_conhecido(triador):
    linha = descrever(["laptop screen battery"], triador).iloc[0]

    assert linha[PALAVRAS] == 3
    assert linha[CARACTERES] == 21
    assert linha[FORA_DO_VOCABULARIO] == 0.0
    assert linha[CATEGORIA_PREVISTA] == "Hardware"
    assert 0.5 < linha[CONFIANCA] <= 1.0


def test_termo_nunca_visto_conta_como_fora_do_vocabulario(triador):
    descrito = descrever(["laptop zzqx", "zzqx wwkj", "laptop sceern"], triador)

    assert descrito[FORA_DO_VOCABULARIO].tolist() == [0.5, 1.0, 0.5]


def test_texto_sem_palavra_reconhecivel_e_todo_fora_do_vocabulario(triador):
    # O separador do vetorizador ignora termos de uma letra: "a ?" chega vazio ao modelo.
    assert descrever(["a ?"], triador)[FORA_DO_VOCABULARIO].tolist() == [1.0]
