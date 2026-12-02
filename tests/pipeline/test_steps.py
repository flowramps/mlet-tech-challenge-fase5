from __future__ import annotations

import json

from suporte.data.prepare import carregar
from suporte.pipeline import steps


def _resultado(candidato: str, f1: float) -> dict:
    return {"candidato": candidato, "validacao": {"f1_macro": f1}}


def test_preparar_materializa_as_particoes_e_devolve_so_serializavel(settings_tmp):
    saida = steps.preparar(
        steps.baixar_dados(settings_tmp),
        str(settings_tmp.interim_dir),
        test_size=0.2,
        validation_size=0.25,
        seed=0,
    )

    assert json.loads(json.dumps(saida)) == saida
    assert saida["linhas"] == {"treino": 192, "validacao": 64, "teste": 64}
    assert saida["limpeza"]["linhas_lidas"] == 320
    assert len(carregar(saida["teste"])) == 64


def test_escolhe_o_maior_f1_da_validacao():
    assert steps.escolher([_resultado("logreg", 0.80), _resultado("xgboost", 0.81)]) == "xgboost"
    assert steps.escolher([_resultado("logreg", 0.82), _resultado("xgboost", 0.81)]) == "logreg"


def test_empate_fica_com_o_primeiro_declarado_em_qualquer_ordem_de_chegada():
    # Sem regra de desempate, o escolhido dependeria da ordem em que os treinos terminam.
    empate = [_resultado("xgboost", 0.80), _resultado("logreg", 0.80)]
    assert steps.escolher(empate) == "logreg"
    assert steps.escolher(empate[::-1]) == "logreg"


def test_promover_troca_modelo_e_metricas(tmp_path):
    (tmp_path / "c.joblib").write_bytes(b"novo")
    (tmp_path / "c.json").write_text('{"candidato": "novo"}')
    (tmp_path / "m.joblib").write_bytes(b"antigo")

    steps.promover(
        str(tmp_path / "c.joblib"),
        str(tmp_path / "m.joblib"),
        str(tmp_path / "c.json"),
        str(tmp_path / "m.json"),
    )

    assert (tmp_path / "m.joblib").read_bytes() == b"novo"
    assert steps.ler_metricas(str(tmp_path / "m.json")) == {"candidato": "novo"}


def test_metricas_ausentes_significam_que_nada_foi_publicado(tmp_path):
    assert steps.ler_metricas(str(tmp_path / "nao-existe.json")) is None


def test_historico_so_acrescenta(tmp_path):
    arquivo = tmp_path / "metrics" / "h.jsonl"

    steps.registrar_historico(str(arquivo), {"desfecho": "promovido"})
    steps.registrar_historico(str(arquivo), {"desfecho": "nao_promovido", "motivo": "não supera"})

    linhas = [json.loads(linha) for linha in arquivo.read_text(encoding="utf-8").splitlines()]
    assert [linha["desfecho"] for linha in linhas] == ["promovido", "nao_promovido"]
    assert linhas[1]["motivo"] == "não supera"
