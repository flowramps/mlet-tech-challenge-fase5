from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from suporte.drift import relatorio
from suporte.drift.descritores import (
    CARACTERES,
    CATEGORIA_PREVISTA,
    CONFIANCA,
    FORA_DO_VOCABULARIO,
    PALAVRAS,
)
from suporte.schema import COLUNA_CATEGORIA


def _lote(n: int, seed: int, *, palavras_media: float = 30.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    palavras = rng.normal(palavras_media, 6.0, n).clip(1)
    categoria = rng.choice(["Hardware", "Access", "HR Support"], n, p=[0.5, 0.3, 0.2])
    return pd.DataFrame(
        {
            PALAVRAS: palavras,
            CARACTERES: palavras * 6,
            FORA_DO_VOCABULARIO: rng.beta(2, 20, n),
            CONFIANCA: rng.beta(8, 2, n),
            CATEGORIA_PREVISTA: categoria,
            COLUNA_CATEGORIA: categoria,
        }
    )


@pytest.mark.parametrize(
    ("psi", "faixa"),
    [(0.0, "estavel"), (0.0999, "estavel"), (0.10, "moderado"), (0.2499, "moderado"),
     (0.25, "severo"), (3.0, "severo")],
)  # fmt: skip
def test_faixas_do_psi(psi, faixa):
    assert relatorio.classificar_psi(psi) == faixa


def test_dois_lotes_da_mesma_distribuicao_nao_acusam_drift(tmp_path):
    resultado = relatorio.gerar(_lote(3000, 1), _lote(3000, 2), tmp_path / "controle.html")

    assert resultado["colunas_com_drift"] == []
    assert max(resultado["psi"].values()) < relatorio.LIMIAR_MODERADO


def test_so_a_coluna_deslocada_e_acusada_e_o_html_a_mostra(tmp_path):
    destino = tmp_path / "sub" / "drift.html"

    resultado = relatorio.gerar(_lote(3000, 1), _lote(3000, 2, palavras_media=12.0), destino)

    # `caracteres` é derivada de `palavras` no lote de teste e desloca junto; as outras
    # três colunas vêm de sorteios que não mudaram.
    assert resultado["colunas_com_drift"] == [CARACTERES, PALAVRAS]
    assert resultado["psi"][PALAVRAS] > relatorio.LIMIAR_SEVERO
    assert resultado["psi"][CONFIANCA] < relatorio.LIMIAR_MODERADO
    html = destino.read_text(encoding="utf-8")
    assert len(html) > 100_000
    assert PALAVRAS in html and "psi" in html.lower()


def test_psi_devolvido_cobre_todas_as_colunas_monitoradas(tmp_path):
    resultado = relatorio.gerar(_lote(500, 1), _lote(500, 2), tmp_path / "r.html")

    assert set(resultado["psi"]) == {
        PALAVRAS, CARACTERES, FORA_DO_VOCABULARIO, CONFIANCA, CATEGORIA_PREVISTA,
    }  # fmt: skip


def test_o_numero_devolvido_e_o_psi_de_um_caso_calculado_a_mao(tmp_path):
    # Referência 50/50 e produção 80/20 entre duas categorias:
    # PSI = (0,8-0,5)·ln(0,8/0,5) + (0,2-0,5)·ln(0,2/0,5) = 0,141 + 0,275 = 0,416.
    # Outra medida de distância daria outro número para os mesmos dois lotes, e os limiares
    # de 0,10 e 0,25 deixariam de significar o que significam.
    referencia, producao = _lote(1000, 1), _lote(1000, 2)
    referencia[CATEGORIA_PREVISTA] = ["Hardware"] * 500 + ["Access"] * 500
    producao[CATEGORIA_PREVISTA] = ["Hardware"] * 800 + ["Access"] * 200

    resultado = relatorio.gerar(referencia, producao, tmp_path / "r.html")

    assert resultado["psi"][CATEGORIA_PREVISTA] == pytest.approx(0.416, abs=0.005)
    assert CATEGORIA_PREVISTA in resultado["colunas_com_drift"]
