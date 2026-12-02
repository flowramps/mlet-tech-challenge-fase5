"""Fixtures compartilhadas: uma base pequena no formato do arquivo publicado."""

from __future__ import annotations

import hashlib
import random

import pandas as pd
import pytest

from suporte.config import Settings
from suporte.schema import CATEGORIAS, COLUNA_CATEGORIA_BRUTA, COLUNA_TEXTO_BRUTA

_VOCABULARIO = {
    "Access": ["login", "password", "account", "locked", "permission", "vpn"],
    "Administrative rights": ["admin", "rights", "install", "elevated", "privileges", "local"],
    "HR Support": ["leave", "payroll", "holiday", "contract", "timesheet", "onboarding"],
    "Hardware": ["laptop", "monitor", "keyboard", "printer", "battery", "screen"],
    "Internal Project": ["project", "code", "budget", "allocation", "milestone", "sprint"],
    "Miscellaneous": ["question", "information", "general", "other", "request", "misc"],
    "Purchase": ["purchase", "order", "invoice", "vendor", "quote", "license"],
    "Storage": ["disk", "space", "quota", "mailbox", "folder", "drive"],
}
_COMUM = ["please", "help", "hello", "thanks", "issue", "need", "regards", "today"]


def gerar_base(linhas_por_categoria: int = 40, seed: int = 0) -> pd.DataFrame:
    """Chamados sintéticos de teste: três termos da categoria e três de ruído comum.

    Serve para exercitar o encanamento do pipeline, não para medir qualidade de modelo —
    os números publicados saem da base real.
    """
    sorteio = random.Random(seed)
    registros = []
    for categoria in CATEGORIAS:
        for i in range(linhas_por_categoria):
            termos = sorteio.sample(_VOCABULARIO[categoria], 3) + sorteio.sample(_COMUM, 3)
            sorteio.shuffle(termos)
            registros.append(
                {COLUNA_TEXTO_BRUTA: " ".join(termos) + f" {i}", COLUNA_CATEGORIA_BRUTA: categoria}
            )
    return pd.DataFrame(registros)


@pytest.fixture
def base_bruta() -> pd.DataFrame:
    return gerar_base()


@pytest.fixture
def settings_tmp(tmp_path, base_bruta) -> Settings:
    """Settings isolado em ``tmp_path``, com a base de teste já em cache e o md5 dela fixado."""
    settings = Settings(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        metrics_dir=tmp_path / "metrics",
        reports_dir=tmp_path / "reports",
        mlruns_dir=tmp_path / "mlruns",
        dataset_url="http://invalido.invalid/nao-deve-ser-chamado",
        min_f1_macro=0.0,
        min_recall_tecnico=0.0,
    )
    settings.raw_dir.mkdir(parents=True)
    base_bruta.to_csv(settings.dataset_path, index=False)
    md5 = hashlib.md5(settings.dataset_path.read_bytes(), usedforsecurity=False).hexdigest()
    return settings.model_copy(update={"dataset_md5": md5})


# --- resposta assistida pelo manual -------------------------------------------------------

import hashlib as _hashlib  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402

from fpdf import FPDF  # noqa: E402
from langchain_core.embeddings import Embeddings  # noqa: E402

from suporte.rag.llm import Geracao  # noqa: E402

PAGINAS_DO_MANUAL = [
    "Guest Network. To create a guest network visit the admin page, open Wireless then "
    "Guest Network, tick Enable and choose a guest password. Save the settings.",
    "Firmware Update. To update the firmware open System Tools then Firmware Upgrade, "
    "click Check for upgrade and wait until the router reboots.",
    "Parental Controls. To block a website create a profile, add the device, open Blocked "
    "Content and type the website keyword. Save the profile.",
]


class EmbeddingsDeTeste(Embeddings):
    """Saco de palavras em 256 posições por hash: determinístico, sem rede e sem modelo.

    Dois textos com palavras em comum ficam próximos — o suficiente para a busca devolver
    a página certa de um manual de três páginas.
    """

    def _vetor(self, texto: str) -> list[float]:
        vetor = [0.0] * 256
        for palavra in re.findall(r"[a-z]{3,}", texto.lower()):
            vetor[int(_hashlib.md5(palavra.encode()).hexdigest(), 16) % 256] += 1.0
        norma = math.sqrt(sum(v * v for v in vetor)) or 1.0
        return [v / norma for v in vetor]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vetor(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vetor(text)


def escrever_pdf(caminho, paginas: list[str]):
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for texto in paginas:
        pdf.add_page()
        pdf.multi_cell(0, 8, texto)
    pdf.output(str(caminho))
    return caminho


class GeradorFalso:
    """Gerador que devolve um texto combinado e guarda o que recebeu."""

    nome = "falso"

    def __init__(self, texto: str = "Open Wireless then Guest Network [1]."):
        self.texto = texto
        self.chamadas: list[tuple[str, str]] = []

    def gerar(self, sistema: str, usuario: str) -> Geracao:
        self.chamadas.append((sistema, usuario))
        texto = self.texto(sistema, usuario) if callable(self.texto) else self.texto
        return Geracao(texto=texto, tokens_de_entrada=120, tokens_de_saida=30)


@pytest.fixture
def manual_pdf(tmp_path):
    return escrever_pdf(tmp_path / "manual.pdf", PAGINAS_DO_MANUAL)
