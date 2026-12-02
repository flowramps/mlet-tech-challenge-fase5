"""Candidatos a modelo de triagem e o artefato que a inferência carrega."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from suporte.schema import CATEGORIAS


def _logreg(seed: int) -> Pipeline:
    # Unigramas e bigramas: "remote access" e "access card" caem em categorias diferentes
    # e só o bigrama as separa. `class_weight="balanced"` porque a maior categoria tem
    # 7,7 vezes o tamanho da menor; sem o peso, o erro se concentra nas raras.
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=50_000
                ),
            ),
            (
                "clf",
                LogisticRegression(C=10, max_iter=1000, class_weight="balanced", random_state=seed),
            ),
        ]
    )


def _xgboost(seed: int) -> Pipeline:
    # Import dentro da função: só o treino precisa do XGBoost. A API carrega este módulo
    # para desserializar o modelo publicado e, com o import no topo, a imagem de inferência
    # teria de levar a biblioteca inteira mesmo servindo uma regressão logística.
    from xgboost import XGBClassifier

    # Vocabulário menor e histograma grosso (max_bin=64): medido, a configuração cheia
    # (50 mil termos, 300 árvores) levou 363 s para ganhar 0,004 de F1-macro sobre esta,
    # que treina em cerca de um minuto — custo que a esteira pagaria a cada push.
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(sublinear_tf=True, min_df=3, max_features=20_000)),
            (
                "clf",
                XGBClassifier(
                    n_estimators=200,
                    learning_rate=0.3,
                    max_depth=6,
                    tree_method="hist",
                    max_bin=64,
                    n_jobs=4,
                    random_state=seed,
                ),
            ),
        ]
    )


# Conjunto fechado: o nome do candidato vira parâmetro de run e rótulo de métrica.
CANDIDATOS: dict[str, Callable[[int], Pipeline]] = {"logreg": _logreg, "xgboost": _xgboost}


def codificar(categorias) -> np.ndarray:
    """Categoria → índice em ``CATEGORIAS``. Falha em categoria fora do conjunto."""
    indice = {nome: i for i, nome in enumerate(CATEGORIAS)}
    return np.array([indice[c] for c in categorias], dtype=int)


@dataclass
class Triador:
    """Modelo publicado: o pipeline treinado mais o que é preciso para interpretá-lo."""

    candidato: str
    pipeline: Pipeline
    categorias: tuple[str, ...] = CATEGORIAS

    def prever(self, textos: list[str]) -> list[tuple[str, float]]:
        """Categoria mais provável de cada texto e a probabilidade atribuída a ela."""
        probabilidades = self.pipeline.predict_proba(textos)
        escolhida = probabilidades.argmax(axis=1)
        return [
            (self.categorias[i], float(p[i]))
            for i, p in zip(escolhida, probabilidades, strict=True)
        ]


def treinar(candidato: str, textos: list[str], categorias: list[str], *, seed: int) -> Triador:
    """Treina um candidato do conjunto fechado e devolve o artefato de inferência."""
    if candidato not in CANDIDATOS:
        raise ValueError(f"candidato desconhecido: {candidato!r}")
    pipeline = CANDIDATOS[candidato](seed)
    pipeline.fit(textos, codificar(categorias))
    return Triador(candidato=candidato, pipeline=pipeline)
