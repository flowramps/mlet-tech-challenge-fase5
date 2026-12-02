"""Treino de ponta a ponta: dado, candidatos, medição, gate e publicação."""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import joblib

from suporte.config import Settings, get_settings
from suporte.model.train import CANDIDATOS
from suporte.pipeline import steps
from suporte.pipeline.gate import ModelNotPromoted, QualityGateError, verificar
from suporte.tracking import mlflow_client as tracking


def executar_pipeline(settings: Settings | None = None) -> dict:
    """Roda o treino e devolve o desfecho. Levanta ``QualityGateError`` se o gate reprova."""
    settings = settings or get_settings()
    metrics_json = str(settings.metrics_dir / "metrics.json")
    candidate_json = str(settings.metrics_dir / "candidate_metrics.json")
    historico = str(settings.metrics_dir / "training_history.jsonl")

    tracking.configurar(settings)
    with tracking.execucao("treino") as run_id:
        registro = {"executado_em": datetime.now(UTC).isoformat(timespec="seconds"), "run": run_id}
        try:
            particoes = steps.preparar(
                steps.baixar_dados(settings),
                str(settings.interim_dir),
                test_size=settings.test_size,
                validation_size=settings.validation_size,
                seed=settings.random_seed,
            )
            tracking.registrar_parametros(
                {
                    "dataset_md5": settings.dataset_md5,
                    "seed": settings.random_seed,
                    "min_f1_macro": settings.min_f1_macro,
                    "min_recall_tecnico": settings.min_recall_tecnico,
                    **{f"linhas_{k}": v for k, v in particoes["linhas"].items()},
                    **{f"limpeza_{k}": v for k, v in particoes["limpeza"].items()},
                }
            )

            resultados = []
            for candidato in CANDIDATOS:
                with tracking.execucao(candidato, aninhada=True):
                    resultado = steps.treinar_candidato(
                        candidato,
                        particoes["treino"],
                        particoes["validacao"],
                        str(settings.models_dir),
                        seed=settings.random_seed,
                    )
                    tracking.registrar_parametros({"candidato": candidato})
                    tracking.registrar_metricas(resultado["validacao"], prefixo="validacao")
                    tracking.registrar_metrica(
                        "segundos_de_treino", resultado["segundos_de_treino"]
                    )
                resultados.append(resultado)

            escolhido = steps.escolher(resultados)
            metricas = steps.avaliar_escolhido(
                next(r for r in resultados if r["candidato"] == escolhido),
                particoes["teste"],
                str(settings.candidate_path),
                candidate_json,
            )
            tracking.marcar({"candidato_escolhido": escolhido})
            tracking.registrar_metricas(metricas["teste"], prefixo="teste")
            tracking.registrar_json(metricas, "candidate_metrics.json")
            registro |= {
                "candidato": escolhido,
                "f1_macro": metricas["teste"]["f1_macro"],
                "recall_tecnico": metricas["teste"]["recall_tecnico"],
            }

            publicado = steps.ler_metricas(metrics_json)
            try:
                verificar(
                    metricas["teste"],
                    publicado["teste"] if publicado else None,
                    min_f1_macro=settings.min_f1_macro,
                    min_recall_tecnico=settings.min_recall_tecnico,
                )
            except ModelNotPromoted as motivo:
                # Desfecho normal: o run termina como concluído, só marcado como não promovido.
                registro |= {"desfecho": "nao_promovido", "motivo": str(motivo)}
                tracking.marcar({"desfecho": "nao_promovido", "motivo": str(motivo)})
                return registro
            except QualityGateError as motivo:
                registro |= {"desfecho": "reprovado", "motivo": str(motivo)}
                tracking.marcar({"desfecho": "reprovado", "motivo": str(motivo)})
                raise

            steps.promover(
                str(settings.candidate_path), str(settings.model_path), candidate_json, metrics_json
            )
            versao = tracking.publicar_modelo(joblib.load(settings.model_path).pipeline, settings)
            registro |= {"desfecho": "promovido", "versao_registrada": versao}
            tracking.marcar({"desfecho": "promovido"})
            return registro
        except Exception as erro:
            # Falha fora do gate (rede, dado corrompido, bug) também deixa linha no histórico.
            registro.setdefault("desfecho", "falha")
            registro.setdefault("motivo", f"{type(erro).__name__}: {erro}")
            raise
        finally:
            steps.registrar_historico(historico, registro)


def main() -> int:
    try:
        registro = executar_pipeline()
    except QualityGateError as motivo:
        print(f"gate reprovou o candidato: {motivo}", file=sys.stderr)
        return 1
    print(
        f"{registro['desfecho']}: {registro['candidato']} "
        f"f1_macro={registro['f1_macro']:.4f} recall_tecnico={registro['recall_tecnico']:.4f}"
        + (f" — {registro['motivo']}" if "motivo" in registro else "")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
