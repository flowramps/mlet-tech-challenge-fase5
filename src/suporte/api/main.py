"""API do copilot de suporte."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI, Request

from suporte import __version__
from suporte.api.schemas import Chamado, Saude, Triagem
from suporte.config import get_settings
from suporte.model.train import Triador
from suporte.schema import eh_tecnico


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Sem modelo publicado a aplicação não sobe: um processo de pé que responde 500 a
    # toda triagem passaria no healthcheck de porta e esconderia o problema.
    caminho = get_settings().model_path
    if not caminho.exists():
        raise RuntimeError(f"modelo não encontrado em {caminho}; rode `make train`")
    app.state.triador = joblib.load(caminho)
    yield


app = FastAPI(
    title="Copilot de Suporte",
    description="Triagem de chamados por modelo clássico.",
    version=__version__,
    lifespan=lifespan,
)


@app.get("/health", response_model=Saude)
def health(request: Request) -> Saude:
    return Saude(modelo=request.app.state.triador.candidato)


@app.post("/triagem", response_model=Triagem)
def triagem(chamado: Chamado, request: Request) -> Triagem:
    """Classifica o chamado e diz para onde ele segue."""
    triador: Triador = request.app.state.triador
    categoria, confianca = triador.prever([chamado.texto])[0]
    tecnico = eh_tecnico(categoria)
    return Triagem(
        categoria=categoria,
        confianca=confianca,
        tecnico=tecnico,
        encaminhamento="resposta_assistida" if tecnico else "fila_humana",
        modelo=triador.candidato,
    )
