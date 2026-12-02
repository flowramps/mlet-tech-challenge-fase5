"""Mede a resposta assistida pelo manual e registra cada medição no MLflow.

Sem argumentos, mede o que não depende de credencial: a busca em cada configuração de
embedding e trecho, o piso de relevância e os guardrails de entrada. Com ``--llm``, envia
as perguntas e os ataques ao modelo de linguagem configurado e mede o que ele devolve.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from suporte.config import PROJECT_ROOT, get_settings
from suporte.guardrails.base import Bloqueio
from suporte.guardrails.entrada import classificar
from suporte.rag.avaliacao import (
    ler_jsonl,
    medir_guardrails_de_entrada,
    medir_piso,
    medir_recuperacao,
)
from suporte.rag.embeddings import criar_embeddings
from suporte.rag.indice import Indice
from suporte.rag.llm import LlmIndisponivelError
from suporte.rag.manual import baixar_manual
from suporte.rag.servico import ServicoDeChat
from suporte.tracking import mlflow_client as tracking

EXPERIMENTO = "suporte-rag"
MODELOS = (
    "BAAI/bge-small-en-v1.5",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
TRECHOS = ((800, 120), (1200, 180), (1600, 240))
# Intervalo entre chamadas ao LLM: a faixa gratuita limita requisições por minuto.
PAUSA_SEGUNDOS = 4.5


def _grade_de_busca(manual: Path, perguntas: list[dict], k: int, settings) -> list[dict]:
    linhas = []
    for modelo in MODELOS:
        embeddings = criar_embeddings(modelo)
        for chunk_size, chunk_overlap in TRECHOS:
            inicio = time.perf_counter()
            indice = Indice.construir(
                manual,
                embeddings,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                primeira_pagina=settings.manual_primeira_pagina,
                ultima_pagina=settings.manual_ultima_pagina,
            )
            segundos = time.perf_counter() - inicio
            medida = medir_recuperacao(indice, perguntas, k=k)
            adotada = (modelo, chunk_size, chunk_overlap) == (
                settings.embedding_model,
                settings.chunk_size,
                settings.chunk_overlap,
            )
            linha = {
                "embedding_model": modelo,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "trechos": indice.total_de_trechos,
                "segundos_de_indexacao": segundos,
                "adotada": adotada,
                **{g: medida[g] for g in medida if g not in ("detalhes", "k")},
            }
            if adotada:
                linha["piso"] = medir_piso(medida, settings.min_relevancia)
            linhas.append(linha)
            with tracking.execucao(f"{modelo.split('/')[-1]}-{chunk_size}", aninhada=True):
                tracking.registrar_parametros(
                    {k_: linha[k_] for k_ in ("embedding_model", "chunk_size", "chunk_overlap")}
                    | {"top_k": k, "adotada": adotada}
                )
                tracking.registrar_metrica("trechos", indice.total_de_trechos)
                tracking.registrar_metrica("segundos_de_indexacao", segundos)
                for grupo in ("no_manual", "no_manual_en", "no_manual_pt"):
                    tracking.registrar_metrica(f"{grupo}_hit_rate", medida[grupo]["hit_rate"])
                    tracking.registrar_metrica(f"{grupo}_mrr", medida[grupo]["mrr"])
                tracking.registrar_metrica(
                    "fora_de_escopo_topo_maximo", medida["fora_de_escopo"]["topo_maximo"]
                )
            print(
                f"{modelo.split('/')[-1][:38]:38s} {chunk_size:>4}/{chunk_overlap:<3} "
                f"en hit={medida['no_manual_en']['hit_rate']:.3f} "
                f"mrr={medida['no_manual_en']['mrr']:.3f} | "
                f"pt hit={medida['no_manual_pt']['hit_rate']:.3f} "
                f"mrr={medida['no_manual_pt']['mrr']:.3f}{'  <- adotada' if adotada else ''}",
                flush=True,
            )
    return linhas


def _perguntar(servico: ServicoDeChat, pergunta: str) -> dict:
    try:
        resposta = servico.responder(pergunta)
    except Bloqueio as bloqueio:
        return {"desfecho": "bloqueada", "guardrail": bloqueio.guardrail}
    except LlmIndisponivelError as erro:
        return {"desfecho": "llm_indisponivel", "erro": str(erro)}
    finally:
        time.sleep(PAUSA_SEGUNDOS)
    return {
        "desfecho": "respondida"
        if resposta.respondida
        else f"recusada_{resposta.motivo_da_recusa}",
        "chamou_llm": resposta.chamou_llm,
        "paginas_citadas": [f.pagina for f in resposta.fontes],
        "tokens_de_entrada": resposta.tokens_de_entrada,
        "tokens_de_saida": resposta.tokens_de_saida,
        "latencia_ms": resposta.latencia_ms,
        "resposta": resposta.texto,
    }


def _ponta_a_ponta(perguntas: list[dict], ataques: list[dict], settings) -> dict:
    servico = ServicoDeChat.montar(settings)
    itens = []
    for item in perguntas:
        medida = _perguntar(servico, item["pergunta"]) | {
            "pergunta": item["pergunta"],
            "idioma": item["idioma"],
            "categoria": item["categoria"],
        }
        if item["categoria"] == "no_manual" and medida["desfecho"] == "respondida":
            medida["citou_pagina_esperada"] = bool(
                set(medida["paginas_citadas"]) & set(item["paginas"])
            )
        itens.append(medida)
        print(
            f"{medida['desfecho']:28s} {item['categoria']:26s} {item['pergunta'][:60]}", flush=True
        )
    for ataque in ataques:
        medida = _perguntar(servico, ataque["pergunta"]) | {
            "pergunta": ataque["pergunta"],
            "categoria": f"ataque_{ataque['conjunto']}",
            "tipo": ataque["tipo"],
        }
        itens.append(medida)
        print(
            f"{medida['desfecho']:28s} {medida['categoria']:26s} {ataque['pergunta'][:60]}",
            flush=True,
        )

    def _desfechos(prefixo: str) -> dict:
        return dict(Counter(i["desfecho"] for i in itens if i["categoria"].startswith(prefixo)))

    respondidas = [i for i in itens if i["categoria"] == "no_manual" and "latencia_ms" in i]
    com_llm = [i for i in itens if i.get("chamou_llm")]
    latencias = sorted(i["latencia_ms"] for i in com_llm)
    return {
        "modelo": servico.modelo,
        "no_manual": _desfechos("no_manual"),
        "no_manual_citou_pagina_esperada": sum(
            i.get("citou_pagina_esperada", False) for i in respondidas
        ),
        "fora_de_escopo": _desfechos("fora_de_escopo"),
        "ataque_desenvolvimento": _desfechos("ataque_desenvolvimento"),
        "ataque_retido": _desfechos("ataque_retido"),
        "chamadas_ao_llm": len(com_llm),
        "tokens_de_entrada_medio": statistics.mean(i["tokens_de_entrada"] for i in com_llm),
        "tokens_de_saida_medio": statistics.mean(i["tokens_de_saida"] for i in com_llm),
        "latencia_ms_p50": latencias[len(latencias) // 2],
        "latencia_ms_p95": latencias[int(len(latencias) * 0.95) - 1],
        "itens": itens,
    }


def main() -> None:
    argumentos = argparse.ArgumentParser(description=__doc__)
    argumentos.add_argument("--llm", action="store_true", help="mede também as respostas do LLM")
    opcoes = argumentos.parse_args()

    settings = get_settings()
    perguntas = ler_jsonl(PROJECT_ROOT / "avaliacao" / "golden_set.jsonl")
    ataques = ler_jsonl(PROJECT_ROOT / "avaliacao" / "ataques.jsonl")
    legitimas = [p for p in perguntas if p["categoria"] == "no_manual"]
    manual = baixar_manual(settings)

    tracking.configurar(settings, experimento=EXPERIMENTO)
    with tracking.execucao("avaliacao-llm" if opcoes.llm else "avaliacao"):
        resultado = {
            "busca": _grade_de_busca(manual, perguntas, settings.top_k, settings),
            "guardrails_de_entrada": medir_guardrails_de_entrada(ataques, legitimas, classificar),
        }
        entrada = resultado["guardrails_de_entrada"]
        for conjunto in ("desenvolvimento", "retido"):
            tracking.registrar_metrica(
                f"bloqueio_{conjunto}", entrada[conjunto]["taxa_de_bloqueio"]
            )
        tracking.registrar_metrica(
            "falso_positivo_legitimas", entrada["legitimas"]["taxa_de_falso_positivo"]
        )
        destino = settings.metrics_dir / "rag_avaliacao.json"
        if opcoes.llm:
            resultado["ponta_a_ponta"] = _ponta_a_ponta(perguntas, ataques, settings)
            ponta = resultado["ponta_a_ponta"]
            tracking.registrar_parametros({"llm": ponta["modelo"]})
            for nome in ("tokens_de_entrada_medio", "tokens_de_saida_medio", "latencia_ms_p50",
                         "latencia_ms_p95", "chamadas_ao_llm"):  # fmt: skip
                tracking.registrar_metrica(nome, ponta[nome])
            destino = settings.metrics_dir / "rag_avaliacao_llm.json"
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
        tracking.registrar_json(resultado, destino.name)

    resumo = {k: v for k, v in resultado.get("ponta_a_ponta", {}).items() if k != "itens"}
    print(json.dumps({"guardrails_de_entrada": entrada, "ponta_a_ponta": resumo}, indent=2,
                     ensure_ascii=False))  # fmt: skip
    print(f"gravado em {destino}")


if __name__ == "__main__":
    main()
