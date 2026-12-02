from __future__ import annotations

import pytest

from suporte.rag.indice import Indice
from tests.conftest import EmbeddingsDeTeste, escrever_pdf


@pytest.fixture
def indice(manual_pdf):
    return Indice.construir(manual_pdf, EmbeddingsDeTeste(), chunk_size=400, chunk_overlap=40)


@pytest.mark.parametrize(
    ("pergunta", "pagina"),
    [
        ("how to create a guest network", 1),
        ("how to update the firmware", 2),
        ("how to block a website", 3),
    ],
)
def test_busca_devolve_a_pagina_que_o_leitor_de_pdf_mostra(indice, pergunta, pagina):
    # Página a partir de 1: é o número que a pessoa digita no leitor para conferir a fonte.
    assert indice.buscar(pergunta, k=1)[0].pagina == pagina


def test_trechos_vem_do_mais_para_o_menos_relevante_em_escala_de_cosseno(indice):
    trechos = indice.buscar("guest network password", k=3)

    relevancias = [t.relevancia for t in trechos]
    assert relevancias == sorted(relevancias, reverse=True)
    assert all(-1.0 <= r <= 1.0 + 1e-6 for r in relevancias)
    assert relevancias[0] > relevancias[-1]


def test_pagina_longa_e_quebrada_em_trechos_dentro_do_limite(tmp_path):
    frase = "Open the admin page and save the settings. "
    pdf = escrever_pdf(tmp_path / "longo.pdf", [frase * 40])

    indice = Indice.construir(pdf, EmbeddingsDeTeste(), chunk_size=300, chunk_overlap=30)

    assert indice.total_de_trechos > 4
    assert all(len(t.texto) <= 300 for t in indice.buscar("admin page", k=20))


def test_pdf_sem_texto_nao_vira_indice_vazio(tmp_path):
    pdf = escrever_pdf(tmp_path / "vazio.pdf", [""])
    with pytest.raises(ValueError, match="nenhum texto"):
        Indice.construir(pdf, EmbeddingsDeTeste(), chunk_size=300, chunk_overlap=30)


def test_pontuacao_e_cosseno_mesmo_com_modelo_que_nao_normaliza(manual_pdf):
    class _SemNormalizar(EmbeddingsDeTeste):
        def _vetor(self, texto):
            return [v * 7.0 for v in super()._vetor(texto)]

    normal = Indice.construir(manual_pdf, EmbeddingsDeTeste(), chunk_size=400, chunk_overlap=40)
    escalado = Indice.construir(manual_pdf, _SemNormalizar(), chunk_size=400, chunk_overlap=40)

    # Sem a normalização própria, a pontuação do segundo seria 49 vezes a do primeiro e
    # qualquer piso de relevância deixaria de cortar.
    a = normal.buscar("guest network", k=1)[0].relevancia
    b = escalado.buscar("guest network", k=1)[0].relevancia
    assert b == pytest.approx(a, abs=1e-5)
    assert b <= 1.0 + 1e-6


def test_so_as_paginas_do_intervalo_sao_indexadas(manual_pdf):
    indice = Indice.construir(
        manual_pdf,
        EmbeddingsDeTeste(),
        chunk_size=400,
        chunk_overlap=40,
        primeira_pagina=2,
        ultima_pagina=2,
    )

    assert indice.total_de_trechos == 1
    assert [t.pagina for t in indice.buscar("guest network firmware website", k=5)] == [2]
