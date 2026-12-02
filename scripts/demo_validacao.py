"""Mostra a validação de entrada da API recusando chamados inválidos.

Envia entradas válidas e inválidas a ``POST /triagem`` de uma API em execução
(``make api``) e imprime, para cada uma, o código devolvido e o motivo.
"""

from __future__ import annotations

import argparse
import sys

import httpx

from suporte.schema import MAX_CARACTERES

CASOS = [
    ("chamado válido", {"texto": "my laptop screen stays black after docking"}, 200),
    ("texto no limite", {"texto": "a" * MAX_CARACTERES}, 200),
    ("texto vazio", {"texto": ""}, 422),
    ("só espaços", {"texto": "     "}, 422),
    ("acima do limite", {"texto": "a" * (MAX_CARACTERES + 1)}, 422),
    ("campo ausente", {}, 422),
    ("campo com nome errado", {"text": "printer is broken"}, 422),
    ("texto que não é texto", {"texto": 12345}, 422),
]


def main() -> int:
    argumentos = argparse.ArgumentParser(description=__doc__)
    argumentos.add_argument("--url", default="http://127.0.0.1:8000")
    url = argumentos.parse_args().url

    divergencias = 0
    for nome, corpo, esperado in CASOS:
        resposta = httpx.post(f"{url}/triagem", json=corpo, timeout=30.0)
        if resposta.status_code == 200:
            motivo = f"categoria {resposta.json()['categoria']}"
        else:
            motivo = "; ".join(d["msg"] for d in resposta.json()["detail"])
        confere = resposta.status_code == esperado
        divergencias += not confere
        print(f"{'ok  ' if confere else 'ERRO'} {resposta.status_code}  {nome:24s} {motivo}")
    return 1 if divergencias else 0


if __name__ == "__main__":
    sys.exit(main())
