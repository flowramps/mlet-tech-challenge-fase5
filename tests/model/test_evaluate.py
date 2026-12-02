from __future__ import annotations

import pytest

from suporte.model.evaluate import avaliar, recall_tecnico


def test_erro_entre_categorias_tecnicas_nao_derruba_o_recall_tecnico():
    # Hardware lido como Storage ainda chega à resposta assistida.
    assert recall_tecnico(["Hardware", "Access"], ["Storage", "Access"]) == 1.0


def test_chamado_tecnico_lido_como_nao_tecnico_derruba():
    assert recall_tecnico(["Hardware", "Access"], ["HR Support", "Access"]) == 0.5


def test_chamado_nao_tecnico_nao_entra_na_conta():
    # O erro abaixo é real, mas é de outro tipo: um chamado de RH indo para o manual.
    assert recall_tecnico(["HR Support", "Storage"], ["Hardware", "Storage"]) == 1.0


def test_sem_chamado_tecnico_nao_existe_recall():
    with pytest.raises(ValueError, match="técnico"):
        recall_tecnico(["HR Support"], ["HR Support"])


def test_metricas_de_um_caso_calculado_a_mao():
    reais = ["Hardware", "Hardware", "Storage", "HR Support"]
    previstas = ["Hardware", "Storage", "Storage", "HR Support"]

    metricas = avaliar(reais, previstas)

    assert metricas["amostras"] == 4
    assert metricas["acuracia"] == 0.75
    # Hardware: P=1, R=0,5 → 2/3. Storage: P=0,5, R=1 → 2/3. HR Support: 1.
    assert metricas["f1_por_categoria"]["Hardware"] == pytest.approx(2 / 3)
    assert metricas["f1_por_categoria"]["Storage"] == pytest.approx(2 / 3)
    assert metricas["f1_por_categoria"]["HR Support"] == 1.0
    # Macro sobre as oito categorias do domínio: as cinco ausentes contam zero. É o que
    # impede um modelo que nunca prevê uma categoria de esconder isso na média.
    assert metricas["f1_macro"] == pytest.approx((2 / 3 + 2 / 3 + 1) / 8)
    assert metricas["recall_tecnico"] == 1.0
    assert sum(map(sum, metricas["matriz_de_confusao"])) == 4
    assert metricas["matriz_de_confusao"][3][7] == 1
