"""Invariantes do ferramental que nenhum teste de comportamento alcança.

São afirmações que os arquivos de configuração fazem sobre si mesmos. Um comentário
pedindo "mantenha estes três valores iguais" não mantém nada igual; o teste mantém.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def _versao(caminho: Path, padrao: str) -> str:
    texto = (RAIZ / caminho).read_text(encoding="utf-8")
    casamento = re.search(padrao, texto)
    assert casamento, f"versão do ruff não encontrada em {caminho}"
    return casamento.group(1)


def _ruff_do_pyproject() -> str:
    pyproject = tomllib.loads((RAIZ / "pyproject.toml").read_text(encoding="utf-8"))
    return pyproject["tool"]["poetry"]["group"]["dev"]["dependencies"]["ruff"]


def test_versao_do_ruff_e_a_mesma_nos_tres_lugares():
    # Três pinos separados para a mesma ferramenta: o hook de pre-commit, o job de lint do
    # CI e o grupo `dev`. Divergência entre eles produz o clássico "passa local, falha no
    # CI" por regra nova ou formatação diferente.
    do_hook = _versao(Path(".pre-commit-config.yaml"), r"ruff-pre-commit\s*\n\s*rev:\s*v(\S+)")
    do_ci = _versao(Path(".github/workflows/ci.yml"), r"pip install ruff==(\S+)")

    assert _ruff_do_pyproject() == do_hook == do_ci


def test_versao_do_ruff_no_pyproject_e_exata():
    # Uma faixa deixaria o ambiente local subir uma minor sozinho e sair de sincronia com
    # os outros dois pinos sem ninguém editar nada.
    declarada = _ruff_do_pyproject()

    assert re.fullmatch(r"\d+\.\d+\.\d+", declarada), declarada
