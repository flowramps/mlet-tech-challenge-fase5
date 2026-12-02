"""Do texto do chamado às colunas que o monitoramento compara.

Drift em texto não se mede no texto: mede-se em números que o descrevem e no que o modelo
faz com ele. Nenhum descritor depende do rótulo verdadeiro — é o que permite calculá-los
em produção, onde o rótulo não existe.
"""

from __future__ import annotations

import pandas as pd

from suporte.model.train import Triador

PALAVRAS = "palavras"
CARACTERES = "caracteres"
FORA_DO_VOCABULARIO = "fracao_fora_do_vocabulario"
CONFIANCA = "confianca"
CATEGORIA_PREVISTA = "categoria_prevista"

NUMERICOS = (PALAVRAS, CARACTERES, FORA_DO_VOCABULARIO, CONFIANCA)
CATEGORICOS = (CATEGORIA_PREVISTA,)


def descrever(textos: list[str], triador: Triador) -> pd.DataFrame:
    """Uma linha por chamado, com os descritores do texto e a saída do modelo."""
    vetorizador = triador.pipeline.named_steps["tfidf"]
    separar = vetorizador.build_tokenizer()
    vocabulario = vetorizador.vocabulary_

    fora = []
    for texto in textos:
        termos = separar(texto.lower())
        # Chamado sem nenhum termo reconhecível como palavra conta como todo fora do
        # vocabulário: para o modelo, ele chega vazio.
        fora.append(sum(t not in vocabulario for t in termos) / len(termos) if termos else 1.0)

    previsoes = triador.prever(textos)
    return pd.DataFrame(
        {
            PALAVRAS: [len(t.split()) for t in textos],
            CARACTERES: [len(t) for t in textos],
            FORA_DO_VOCABULARIO: fora,
            CONFIANCA: [confianca for _, confianca in previsoes],
            CATEGORIA_PREVISTA: [categoria for categoria, _ in previsoes],
        }
    )
