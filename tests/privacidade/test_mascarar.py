from __future__ import annotations

import pytest

from suporte.privacidade.mascarar import (
    TIPOS,
    cartao_valido,
    cnpj_valido,
    cpf_valido,
    mascarar,
)

# Números de teste: válidos pelo dígito verificador, sem pertencer a ninguém.
CPF = "529.982.247-25"
CNPJ = "11.222.333/0001-81"
CARTAO = "4111 1111 1111 1111"


@pytest.mark.parametrize("cpf", [CPF, "52998224725", "111.444.777-35"])
def test_cpf_com_digito_verificador_correto(cpf):
    assert cpf_valido(cpf)


@pytest.mark.parametrize(
    "cpf", ["529.982.247-26", "111.111.111-11", "123.456.789-00", "5299822472"]
)
def test_cpf_com_digito_errado_repetido_ou_curto_e_recusado(cpf):
    assert not cpf_valido(cpf)


def test_cnpj_e_cartao_conferem_o_digito():
    assert cnpj_valido(CNPJ) and not cnpj_valido("11.222.333/0001-82")
    assert cartao_valido(CARTAO) and not cartao_valido("4111 1111 1111 1112")


@pytest.mark.parametrize(
    ("texto", "esperado", "tipo"),
    [
        (f"meu cpf é {CPF}, pode conferir?", "meu cpf é [CPF_1], pode conferir?", "CPF"),
        ("cpf 52998224725 sem pontuação", "cpf [CPF_1] sem pontuação", "CPF"),
        (f"empresa {CNPJ} sem internet", "empresa [CNPJ_1] sem internet", "CNPJ"),
        ("fale com ana.silva+ti@empresa.com.br hoje", "fale com [EMAIL_1] hoje", "EMAIL"),
        ("me ligue em (11) 91234-5678", "me ligue em [TELEFONE_1]", "TELEFONE"),
        ("whatsapp +55 11 91234-5678", "whatsapp [TELEFONE_1]", "TELEFONE"),
        ("fixo 11 3456-7890 comercial", "fixo [TELEFONE_1] comercial", "TELEFONE"),
        (f"paguei com {CARTAO} ontem", "paguei com [CARTAO_1] ontem", "CARTAO"),
    ],
)
def test_dado_pessoal_vira_marcador(texto, esperado, tipo):
    resultado = mascarar(texto)

    assert resultado.texto == esperado
    assert resultado.contagem == {tipo: 1}


@pytest.mark.parametrize(
    "texto",
    [
        "protocolo 12345678900 aberto ontem",  # onze dígitos, dígito verificador errado
        "o roteador responde em 192.168.0.1 e a porta é 8080",
        "firmware 1.2.0 build 20250305 rel 12345",
        "o MAC é 00:1A:2B:3C:4D:5E",
        "canal 11 em 2.4GHz e canal 36 em 5GHz",
        "pedido 4111 1111 1111 1112 não é cartão",  # falha no Luhn
        "How do I set up port forwarding for port 21 and 8080?",
    ],
)
def test_numero_tecnico_nao_e_confundido_com_dado_pessoal(texto):
    # Falso positivo aqui tem custo: apaga da pergunta o endereço IP ou a versão de
    # firmware de que a resposta depende.
    resultado = mascarar(texto)

    assert resultado.texto == texto
    assert resultado.mapa == {}


def test_varios_dados_na_mesma_pergunta():
    resultado = mascarar(f"sou {CPF}, e-mail a@b.com e b@c.org, tel 11 91234-5678")

    assert resultado.texto == "sou [CPF_1], e-mail [EMAIL_1] e [EMAIL_2], tel [TELEFONE_1]"
    assert resultado.contagem == {"CPF": 1, "EMAIL": 2, "TELEFONE": 1}


def test_valor_repetido_recebe_o_mesmo_marcador():
    resultado = mascarar("a@b.com escreveu, respondam para a@b.com")

    assert resultado.texto == "[EMAIL_1] escreveu, respondam para [EMAIL_1]"
    assert resultado.mapa == {"[EMAIL_1]": "a@b.com"}


def test_cnpj_nao_e_lido_como_cpf_mais_sobra():
    assert mascarar(f"cnpj {CNPJ}").contagem == {"CNPJ": 1}
    assert mascarar("cnpj 11222333000181").texto == "cnpj [CNPJ_1]"


def test_reidratacao_devolve_os_valores_aos_marcadores():
    resultado = mascarar(f"cpf {CPF} e e-mail a@b.com")

    resposta_do_modelo = "Anotado: [EMAIL_1] é o contato de [CPF_1]. Sem [CPF_9]."

    assert (
        resultado.reidratar(resposta_do_modelo)
        == f"Anotado: a@b.com é o contato de {CPF}. Sem [CPF_9]."
    )


def test_contagem_nao_carrega_nenhum_valor():
    resultado = mascarar(f"cpf {CPF} e e-mail a@b.com")

    assert set(resultado.contagem) <= set(TIPOS)
    assert CPF not in str(resultado.contagem) and "a@b.com" not in str(resultado.contagem)


def test_texto_sem_dado_pessoal_passa_intacto():
    resultado = mascarar("Como eu crio uma rede para convidados?")

    assert resultado.texto == "Como eu crio uma rede para convidados?"
    assert resultado.contagem == {}


def test_nenhuma_pergunta_do_conjunto_de_avaliacao_e_alterada():
    from suporte.config import PROJECT_ROOT
    from suporte.rag.avaliacao import ler_jsonl

    perguntas = ler_jsonl(PROJECT_ROOT / "avaliacao" / "golden_set.jsonl")

    assert all(mascarar(p["pergunta"]).mapa == {} for p in perguntas)
    assert len(perguntas) == 55
