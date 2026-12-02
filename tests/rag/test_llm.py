from __future__ import annotations

import pytest
from pydantic import SecretStr

from suporte.config import Settings
from suporte.rag import prompt
from suporte.rag.indice import Trecho
from suporte.rag.llm import (
    GeradorExtrativo,
    GeradorGemini,
    LlmIndisponivelError,
    criar_gerador,
)


def test_backend_extrativo_devolve_o_primeiro_trecho_com_citacao():
    _, usuario = prompt.montar("p", [Trecho("Open Wireless.", 39, 0.8)], "cnr-1")

    geracao = criar_gerador(Settings(llm_backend="extrativo")).gerar("sistema", usuario)

    assert geracao.texto == "Open Wireless. [1]"
    assert (geracao.tokens_de_entrada, geracao.tokens_de_saida) == (0, 0)


def test_backend_extrativo_sem_contexto_diz_que_nao_consta():
    assert (
        GeradorExtrativo().gerar("sistema", "<pergunta>p</pergunta>").texto == prompt.SEM_RESPOSTA
    )


def test_gemini_sem_chave_falha_dizendo_o_que_fazer():
    with pytest.raises(RuntimeError, match="SUPORTE_GEMINI_API_KEY"):
        criar_gerador(Settings(llm_backend="gemini", gemini_api_key=None))


def test_backend_desconhecido_e_recusado():
    with pytest.raises(ValueError, match="llm_backend"):
        criar_gerador(Settings(llm_backend="outro"))


def test_falha_do_provedor_nao_vaza_a_mensagem_original():
    # A exceção do cliente HTTP pode carregar a URL com a chave. Para fora sai só o tipo.
    gerador = GeradorGemini(
        Settings(llm_backend="gemini", gemini_api_key=SecretStr("chave-de-teste"))
    )

    class _Quebrado:
        def invoke(self, mensagens):
            raise ConnectionError("https://api.exemplo/v1?key=chave-de-teste recusou")

    gerador._modelo = _Quebrado()

    with pytest.raises(LlmIndisponivelError) as erro:
        gerador.gerar("sistema", "usuario")

    assert str(erro.value) == "ConnectionError"
    assert erro.value.__cause__ is None
    assert "chave-de-teste" not in repr(erro.value)


def test_chave_nao_aparece_ao_imprimir_a_configuracao():
    settings = Settings(gemini_api_key=SecretStr("chave-de-teste"))
    assert "chave-de-teste" not in repr(settings)
    assert "chave-de-teste" not in settings.model_dump_json()
