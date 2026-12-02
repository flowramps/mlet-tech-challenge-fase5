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


def _nome(bruto: str) -> str:
    return re.sub(r"[-_.]+", "-", bruto).lower()


def test_requirements_txt_e_o_lock_do_grupo_main():
    # A imagem instala de `requirements.txt`; os testes rodam sobre o `poetry.lock`. Se os
    # dois divergem, o que foi testado não é o que sobe. O arquivo é exportado por
    # `make requirements` — este teste falha quando alguém muda dependência e esquece.
    lock = tomllib.loads((RAIZ / "poetry.lock").read_text(encoding="utf-8"))
    do_lock = {
        (_nome(p["name"]), p["version"]) for p in lock["package"] if "main" in p.get("groups", [])
    }
    do_arquivo = set()
    for linha in (RAIZ / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if "==" in linha:
            nome, versao = linha.split(";")[0].strip().split("==")
            do_arquivo.add((_nome(nome.split("[")[0]), versao))

    assert do_arquivo, "requirements.txt vazio"
    # O lock inclui pacotes de outras plataformas (colorama, por exemplo, só no Windows);
    # a exportação os traz com marcador. Por isso a comparação é nos dois sentidos.
    assert do_arquivo == do_lock


def test_a_imagem_instala_de_requirements_txt_e_nao_leva_segredo():
    dockerfile = (RAIZ / "Dockerfile").read_text(encoding="utf-8")
    ignorados = (RAIZ / ".dockerignore").read_text(encoding="utf-8")

    assert "pip install -r requirements.txt" in dockerfile
    assert "USER appuser" in dockerfile
    # Contexto por lista de permissão: tudo fora, e só o necessário de volta. `.env` não
    # está entre as exceções, então a chave do LLM não tem como virar camada da imagem.
    assert ignorados.split("\n*\n")[0].startswith("#") and "\n*\n" in ignorados
    assert "!.env" not in ignorados
    assert "GEMINI_API_KEY" not in dockerfile


def test_a_api_nao_importa_o_que_so_o_treino_usa():
    # `pandas`, `xgboost`, `mlflow` e `evidently` ficam no grupo `pipeline` e não vão para
    # a imagem. Se um módulo que a API carrega passar a importá-los, o container quebra na
    # subida — e a suíte, que tem tudo instalado, não veria.
    import subprocess
    import sys

    codigo = (
        "import builtins, sys\n"
        "proibidos = {'pandas', 'xgboost', 'mlflow', 'evidently'}\n"
        "original = builtins.__import__\n"
        "def vigia(nome, *a, **k):\n"
        "    if nome.split('.')[0] in proibidos:\n"
        "        raise ImportError(f'import proibido na API: {nome}')\n"
        "    return original(nome, *a, **k)\n"
        "builtins.__import__ = vigia\n"
        "import suporte.api.main\n"
    )
    resultado = subprocess.run(
        [sys.executable, "-c", codigo], capture_output=True, text=True, check=False
    )
    assert resultado.returncode == 0, resultado.stderr[-600:]
