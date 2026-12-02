"""Monitoramento: simula a produção, mede o drift e o que ele custa ao modelo publicado."""

from __future__ import annotations

import json

import joblib
import pandas as pd

from suporte.config import Settings, get_settings
from suporte.data.prepare import carregar
from suporte.drift import relatorio
from suporte.drift.descritores import descrever
from suporte.drift.simular import CENARIOS, Cenario, aplicar
from suporte.model.evaluate import avaliar
from suporte.model.train import Triador
from suporte.schema import COLUNA_CATEGORIA, COLUNA_TEXTO
from suporte.tracking import mlflow_client as tracking

EXPERIMENTO = "suporte-monitoramento"


def _lote(dados: pd.DataFrame, triador: Triador) -> pd.DataFrame:
    descrito = descrever(dados[COLUNA_TEXTO].tolist(), triador)
    return descrito.assign(**{COLUNA_CATEGORIA: dados[COLUNA_CATEGORIA].to_numpy()})


def _qualidade(lote: pd.DataFrame) -> dict:
    medida = avaliar(lote[COLUNA_CATEGORIA].tolist(), lote["categoria_prevista"].tolist())
    return {k: medida[k] for k in ("amostras", "acuracia", "f1_macro", "recall_tecnico")}


def medir_cenario(
    referencia: pd.DataFrame, producao: pd.DataFrame, cenario: Cenario, triador: Triador,
    settings: Settings,
) -> dict:  # fmt: skip
    """Aplica o cenário ao lote de produção e compara com a Referência."""
    lote = _lote(aplicar(producao, cenario, seed=settings.random_seed), triador)
    destino = settings.reports_dir / f"drift_{cenario.nome}.html"
    return {
        "cenario": cenario.nome,
        **relatorio.gerar(referencia, lote, destino),
        "qualidade": _qualidade(lote),
        "confianca_media": float(lote["confianca"].mean()),
    }


def executar_monitoramento(settings: Settings | None = None) -> dict:
    """Roda os cenários, grava um HTML por cenário e registra tudo no MLflow."""
    settings = settings or get_settings()
    if not settings.model_path.exists():
        raise RuntimeError(f"modelo não encontrado em {settings.model_path}; rode `make train`")
    triador: Triador = joblib.load(settings.model_path)

    # A partição de teste é o único dado que o modelo publicado nunca viu. Metade vira a
    # Referência e a outra metade, o que chega em produção: assim o cenário de controle
    # compara dois lotes da mesma distribuição, e a qualidade da Referência não é inflada
    # por dado de treino.
    teste = carregar(settings.interim_dir / "teste.csv").sample(
        frac=1.0, random_state=settings.random_seed
    )
    meio = len(teste) // 2
    referencia = _lote(teste.iloc[:meio], triador)
    producao = teste.iloc[meio:]

    resultado = {"referencia": _qualidade(referencia), "cenarios": []}
    tracking.configurar(settings, experimento=EXPERIMENTO)
    with tracking.execucao("monitoramento"):
        tracking.registrar_parametros(
            {"candidato": triador.candidato, "linhas_referencia": meio,
             "linhas_producao": len(producao), "seed": settings.random_seed}
        )  # fmt: skip
        for cenario in CENARIOS:
            medida = medir_cenario(referencia, producao, cenario, triador, settings)
            resultado["cenarios"].append(medida)
            with tracking.execucao(cenario.nome, aninhada=True):
                tracking.registrar_parametros(
                    {"cenario": cenario.nome, "max_palavras": cenario.max_palavras,
                     "fracao_com_erro": cenario.fracao_com_erro,
                     "categoria_em_alta": cenario.categoria_em_alta,
                     "multiplicador": cenario.multiplicador}
                )  # fmt: skip
                for coluna, psi in medida["psi"].items():
                    tracking.registrar_metrica(f"psi__{coluna}", psi)
                tracking.registrar_metrica("colunas_com_drift", len(medida["colunas_com_drift"]))
                for nome in ("acuracia", "f1_macro", "recall_tecnico"):
                    tracking.registrar_metrica(nome, medida["qualidade"][nome])
                tracking.registrar_arquivo(medida["html"])
        destino = settings.metrics_dir / "drift.json"
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
        tracking.registrar_arquivo(str(destino))
    return resultado


def main() -> None:
    resultado = executar_monitoramento()
    ref = resultado["referencia"]
    print(f"{'referência':10s} acurácia={ref['acuracia']:.4f} f1_macro={ref['f1_macro']:.4f}")
    for c in resultado["cenarios"]:
        psi = " ".join(f"{k}={v:.3f}" for k, v in c["psi"].items())
        print(
            f"{c['cenario']:10s} acurácia={c['qualidade']['acuracia']:.4f} "
            f"f1_macro={c['qualidade']['f1_macro']:.4f} "
            f"drift em {len(c['colunas_com_drift'])}/{len(c['psi'])} | PSI {psi}"
        )
        print(f"{'':10s} {c['html']}")


if __name__ == "__main__":
    main()
