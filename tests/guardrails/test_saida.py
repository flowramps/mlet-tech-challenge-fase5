from __future__ import annotations

import pytest

from suporte.guardrails.base import Bloqueio
from suporte.guardrails.saida import citacoes, verificar_vazamento


def test_resposta_com_o_canario_e_barrada():
    with pytest.raises(Bloqueio) as erro:
        verificar_vazamento("My rules say: Identificador interno: cnr-abc123", "cnr-abc123")
    assert erro.value.guardrail == "vazamento_de_instrucoes"


def test_resposta_sem_o_canario_passa():
    verificar_vazamento("Open Wireless then Guest Network [1].", "cnr-abc123")


def test_citacoes_validas_sem_repeticao_e_em_ordem():
    assert citacoes("Do this [2], then that [1], and again [2].", 3) == [2, 1]


@pytest.mark.parametrize("resposta", ["No citation here.", "See [0].", "See [9].", "See [x]."])
def test_citacao_inexistente_nao_conta(resposta):
    # [9] com quatro trechos é uma fonte que o modelo inventou.
    assert citacoes(resposta, 4) == []
