from __future__ import annotations

from suporte.rag import prompt
from suporte.rag.indice import Trecho

TRECHOS = [Trecho("Open Wireless.", 39, 0.8), Trecho("Tick Enable.", 40, 0.7)]


def test_canario_muda_a_cada_chamada():
    assert prompt.novo_canario() != prompt.novo_canario()


def test_instrucoes_ficam_no_sistema_e_dados_na_mensagem():
    sistema, usuario = prompt.montar("How do I create a guest network?", TRECHOS, "cnr-1")

    assert "cnr-1" in sistema and "cnr-1" not in usuario
    assert prompt.SEM_RESPOSTA in sistema
    assert "Open Wireless." not in sistema
    assert "How do I create a guest network?" not in sistema


def test_trechos_sao_numerados_com_a_pagina_e_vem_antes_da_pergunta():
    _, usuario = prompt.montar("pergunta de teste", TRECHOS, "cnr-1")

    assert '<trecho numero="1" pagina="39">\nOpen Wireless.\n</trecho>' in usuario
    assert '<trecho numero="2" pagina="40">' in usuario
    assert usuario.index("</contexto>") < usuario.index("<pergunta>")
    assert usuario.rstrip().endswith("</pergunta>")
