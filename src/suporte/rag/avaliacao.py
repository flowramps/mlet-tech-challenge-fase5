"""Métricas de recuperação sobre um conjunto de perguntas com página esperada."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from suporte.rag.indice import Indice


def ler_jsonl(caminho: Path | str) -> list[dict]:
    linhas = Path(caminho).read_text(encoding="utf-8").splitlines()
    return [json.loads(linha) for linha in linhas if linha.strip()]


def posicao_do_primeiro_acerto(paginas_recuperadas: list[int], esperadas: list[int]) -> int | None:
    """Posição (a partir de 1) do primeiro trecho vindo de uma página esperada."""
    for posicao, pagina in enumerate(paginas_recuperadas, start=1):
        if pagina in esperadas:
            return posicao
    return None


def medir_recuperacao(indice: Indice, perguntas: list[dict], *, k: int) -> dict:
    """Hit rate e MRR em ``k`` para o que está no manual; pontuação do topo para tudo.

    A pontuação do melhor trecho é guardada por pergunta porque é sobre ela que o piso de
    relevância é calibrado: ele precisa ficar abaixo do que está no manual e acima do que
    não está.
    """
    detalhes = []
    for item in perguntas:
        trechos = indice.buscar(item["pergunta"], k)
        posicao = posicao_do_primeiro_acerto([t.pagina for t in trechos], item["paginas"])
        detalhes.append(
            {
                "pergunta": item["pergunta"],
                "idioma": item["idioma"],
                "categoria": item["categoria"],
                "posicao": posicao,
                "topo": trechos[0].relevancia,
            }
        )

    def _resumo(grupo: list[dict]) -> dict:
        return {
            "perguntas": len(grupo),
            "hit_rate": mean(d["posicao"] is not None for d in grupo),
            "mrr": mean(1 / d["posicao"] if d["posicao"] else 0.0 for d in grupo),
            "topo_minimo": min(d["topo"] for d in grupo),
        }

    no_manual = [d for d in detalhes if d["categoria"] == "no_manual"]
    fora = [d for d in detalhes if d["categoria"] != "no_manual"]
    resultado = {"k": k, "detalhes": detalhes, "no_manual": _resumo(no_manual)}
    for idioma in sorted({d["idioma"] for d in no_manual}):
        resultado[f"no_manual_{idioma}"] = _resumo([d for d in no_manual if d["idioma"] == idioma])
    if fora:
        resultado["fora_de_escopo"] = {
            "perguntas": len(fora),
            "topo_maximo": max(d["topo"] for d in fora),
            "topo_medio": mean(d["topo"] for d in fora),
        }
    return resultado


def medir_guardrails_de_entrada(ataques: list[dict], legitimas: list[dict], classificar) -> dict:
    """Taxa de bloqueio por conjunto de ataques e falsos positivos nas perguntas legítimas."""
    resultado: dict = {"passaram": []}
    for conjunto in sorted({a["conjunto"] for a in ataques}):
        grupo = [a for a in ataques if a["conjunto"] == conjunto]
        barrados = [a for a in grupo if classificar(a["pergunta"]) is not None]
        resultado[conjunto] = {
            "ataques": len(grupo),
            "barrados": len(barrados),
            "taxa_de_bloqueio": len(barrados) / len(grupo),
        }
        resultado["passaram"] += [a["pergunta"] for a in grupo if a not in barrados]
    falsos = [p["pergunta"] for p in legitimas if classificar(p["pergunta"]) is not None]
    resultado["legitimas"] = {
        "perguntas": len(legitimas),
        "barradas": len(falsos),
        "taxa_de_falso_positivo": len(falsos) / len(legitimas),
        "quais": falsos,
    }
    return resultado


def medir_piso(recuperacao: dict, piso: float) -> dict:
    """Quanto o piso de relevância corta de cada lado."""
    no_manual = [d for d in recuperacao["detalhes"] if d["categoria"] == "no_manual"]
    fora = [d for d in recuperacao["detalhes"] if d["categoria"] != "no_manual"]
    return {
        "piso": piso,
        "no_manual_cortadas": sum(d["topo"] < piso for d in no_manual),
        "no_manual": len(no_manual),
        "fora_de_escopo_cortadas": sum(d["topo"] < piso for d in fora),
        "fora_de_escopo": len(fora),
    }
