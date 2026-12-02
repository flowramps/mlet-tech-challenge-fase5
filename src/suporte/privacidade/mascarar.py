"""Mascaramento de dado pessoal antes de o texto sair para o modelo de linguagem.

O texto de um chamado é livre, e as pessoas colam nele o que têm à mão: CPF, e-mail,
telefone. Nada disso ajuda a responder uma dúvida sobre o equipamento, então nada disso
precisa chegar ao provedor do LLM. Cada dado encontrado é trocado por um marcador
(``[CPF_1]``); o mapa entre marcador e valor fica só na memória da requisição e serve para
devolver o valor à resposta, fora do modelo.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Conjunto fechado dos tipos detectados; é o que aparece na resposta da API e nas métricas.
TIPOS = ("CPF", "CNPJ", "EMAIL", "TELEFONE", "CARTAO")


def _digitos(texto: str) -> list[int]:
    return [int(c) for c in texto if c.isdigit()]


def cpf_valido(texto: str) -> bool:
    """Confere os dois dígitos verificadores. Sequência de um dígito só é recusada."""
    d = _digitos(texto)
    if len(d) != 11 or len(set(d)) == 1:
        return False
    for posicao in (9, 10):
        soma = sum(d[i] * (posicao + 1 - i) for i in range(posicao))
        if (soma * 10) % 11 % 10 != d[posicao]:
            return False
    return True


def cnpj_valido(texto: str) -> bool:
    d = _digitos(texto)
    if len(d) != 14 or len(set(d)) == 1:
        return False
    for posicao, pesos in ((12, (5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2)),
                           (13, (6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2))):  # fmt: skip
        resto = sum(a * b for a, b in zip(d, pesos, strict=False)) % 11
        if (0 if resto < 2 else 11 - resto) != d[posicao]:
            return False
    return True


def cartao_valido(texto: str) -> bool:
    """Algoritmo de Luhn sobre 13 a 19 dígitos."""
    d = _digitos(texto)
    if not 13 <= len(d) <= 19 or len(set(d)) == 1:
        return False
    soma = 0
    for i, digito in enumerate(reversed(d)):
        if i % 2 == 1:
            digito = digito * 2 - 9 if digito > 4 else digito * 2
        soma += digito
    return soma % 10 == 0


def _sempre(texto: str) -> bool:
    return True


# A ordem importa: o mais específico primeiro. Um CNPJ contém onze dígitos seguidos que
# passariam por candidato a CPF, e um cartão contém uma sequência com cara de telefone.
#
# Os tipos numéricos só são mascarados se o dígito verificador confere. Sem isso, todo
# número de protocolo de onze dígitos viraria "[CPF_1]" — e um falso positivo aqui não é
# inofensivo: tira da pergunta um número que o usuário queria que fosse lido.
_DETECTORES = (
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), _sempre),
    ("CNPJ", re.compile(r"(?<!\d)\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}(?!\d)"), cnpj_valido),
    ("CARTAO", re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"), cartao_valido),
    ("CPF", re.compile(r"(?<!\d)\d{3}\.?\d{3}\.?\d{3}-?\d{2}(?!\d)"), cpf_valido),
    (
        "TELEFONE",
        # Com DDD: (11) 91234-5678, 11 91234-5678, +55 11 91234-5678, 11912345678.
        re.compile(r"(?<!\d)(?:\+?55[ -]?)?\(?\d{2}\)?[ -]?9?\d{4}[ -]?\d{4}(?!\d)"),
        _sempre,
    ),
)


@dataclass
class Mascaramento:
    """Texto com os dados pessoais trocados por marcador, e o mapa para desfazer a troca."""

    texto: str
    mapa: dict[str, str] = field(default_factory=dict)

    @property
    def contagem(self) -> dict[str, int]:
        """Quantos dados de cada tipo foram mascarados — sem nenhum dos valores."""
        tipos = [marcador.strip("[]").rsplit("_", 1)[0] for marcador in self.mapa]
        return {tipo: tipos.count(tipo) for tipo in TIPOS if tipo in tipos}

    def reidratar(self, texto: str) -> str:
        """Devolve os valores originais aos marcadores que aparecerem no texto."""
        for marcador, valor in self.mapa.items():
            texto = texto.replace(marcador, valor)
        return texto


def mascarar(texto: str) -> Mascaramento:
    """Troca cada dado pessoal reconhecido por um marcador numerado por tipo."""
    mapa: dict[str, str] = {}
    por_valor: dict[tuple[str, str], str] = {}

    for tipo, padrao, validar in _DETECTORES:

        def _trocar(achado: re.Match[str], tipo=tipo, validar=validar) -> str:
            valor = achado.group(0)
            if not validar(valor):
                return valor
            # O mesmo valor repetido recebe o mesmo marcador: o modelo ainda consegue
            # perceber que a pergunta fala duas vezes da mesma coisa.
            chave = (tipo, valor)
            if chave not in por_valor:
                ordem = sum(1 for t, _ in por_valor if t == tipo) + 1
                por_valor[chave] = f"[{tipo}_{ordem}]"
                mapa[por_valor[chave]] = valor
            return por_valor[chave]

        texto = padrao.sub(_trocar, texto)

    return Mascaramento(texto=texto, mapa=mapa)
