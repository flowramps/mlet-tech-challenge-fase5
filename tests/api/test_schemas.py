from __future__ import annotations

import pytest
from pydantic import ValidationError

from suporte.api.schemas import Chamado


def test_texto_no_limite_e_aceito():
    assert len(Chamado(texto="a" * 1000).texto) == 1000


def test_texto_acima_do_limite_e_recusado():
    with pytest.raises(ValidationError, match="at most 1000"):
        Chamado(texto="a" * 1001)


@pytest.mark.parametrize("texto", ["", "   ", "\n\t "])
def test_texto_vazio_ou_so_de_espacos_e_recusado(texto):
    with pytest.raises(ValidationError, match="at least 1"):
        Chamado(texto=texto)


def test_espaco_nas_pontas_nao_conta_para_o_limite():
    assert Chamado(texto="  " + "a" * 1000 + "  ").texto == "a" * 1000


def test_campo_desconhecido_e_erro_e_nao_e_ignorado():
    with pytest.raises(ValidationError, match="Extra inputs"):
        Chamado(texto="printer", text="printer")


def test_texto_precisa_ser_texto():
    with pytest.raises(ValidationError):
        Chamado(texto=123)
