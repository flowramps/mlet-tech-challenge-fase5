from __future__ import annotations

import pytest

from suporte.pipeline.gate import ModelNotPromoted, QualityGateError, verificar

PISOS = {"min_f1_macro": 0.80, "min_recall_tecnico": 0.85}
PUBLICADO = {"f1_macro": 0.86, "recall_tecnico": 0.92}


def test_as_duas_excecoes_sao_independentes():
    # Com herança, um `except QualityGateError` engoliria o "nada a promover" e a esteira
    # voltaria a falhar a cada retreino sobre a mesma base.
    assert not issubclass(ModelNotPromoted, QualityGateError)
    assert not issubclass(QualityGateError, ModelNotPromoted)


def test_primeiro_modelo_acima_dos_pisos_e_promovido():
    verificar({"f1_macro": 0.81, "recall_tecnico": 0.86}, None, **PISOS)


def test_piso_de_f1_reprova_mesmo_com_recall_bom():
    with pytest.raises(QualityGateError, match="f1_macro"):
        verificar({"f1_macro": 0.79, "recall_tecnico": 0.99}, None, **PISOS)


def test_piso_de_recall_tecnico_reprova_mesmo_com_f1_bom():
    # Cada piso é testado com o outro folgado: se os dois caíssem juntos, o teste
    # passaria mesmo com um dos dois critérios apagado do gate.
    with pytest.raises(QualityGateError, match="recall_tecnico") as erro:
        verificar({"f1_macro": 0.99, "recall_tecnico": 0.84}, None, **PISOS)
    assert "f1_macro" not in str(erro.value)


def test_piso_violado_falha_mesmo_superando_o_publicado():
    fraco = {"f1_macro": 0.50, "recall_tecnico": 0.60}
    with pytest.raises(QualityGateError):
        verificar({"f1_macro": 0.70, "recall_tecnico": 0.90}, fraco, **PISOS)


def test_retreino_identico_nao_e_promovido_nem_e_falha():
    with pytest.raises(ModelNotPromoted, match="não supera"):
        verificar(dict(PUBLICADO), PUBLICADO, **PISOS)


def test_f1_melhor_com_recall_tecnico_pior_nao_e_promovido():
    with pytest.raises(ModelNotPromoted, match="recall_tecnico") as motivo:
        verificar({"f1_macro": 0.90, "recall_tecnico": 0.91}, PUBLICADO, **PISOS)
    assert "não supera" not in str(motivo.value)


def test_melhor_nos_dois_criterios_e_promovido():
    verificar({"f1_macro": 0.87, "recall_tecnico": 0.92}, PUBLICADO, **PISOS)
