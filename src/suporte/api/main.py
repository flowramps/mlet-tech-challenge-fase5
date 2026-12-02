"""API do copilot de suporte."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from suporte import __version__
from suporte.api.schemas import (
    Atendimento,
    BloqueioDeGuardrail,
    Chamado,
    Fonte,
    Pergunta,
    RespostaDoChat,
    Saude,
    Triagem,
    Uso,
)
from suporte.config import get_settings
from suporte.guardrails.base import Bloqueio
from suporte.model.train import Triador
from suporte.rag.llm import LlmIndisponivelError
from suporte.rag.servico import Resposta, ServicoDeChat
from suporte.schema import eh_tecnico

# Quanto do trecho citado volta na resposta: o bastante para o leitor reconhecer a
# passagem no manual, sem devolver a página inteira a cada pergunta.
_CARACTERES_DA_FONTE = 300


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Sem modelo publicado ou sem índice a aplicação não sobe: um processo de pé que
    # responde 500 a toda requisição passaria no healthcheck de porta e esconderia o problema.
    settings = get_settings()
    if not settings.model_path.exists():
        raise RuntimeError(f"modelo não encontrado em {settings.model_path}; rode `make train`")
    app.state.triador = joblib.load(settings.model_path)
    app.state.chat = ServicoDeChat.montar(settings)
    yield


app = FastAPI(
    title="Copilot de Suporte",
    description=(
        "Triagem de chamados por modelo clássico e resposta assistida por manual, com guardrails."
    ),
    version=__version__,
    lifespan=lifespan,
)


@app.exception_handler(Bloqueio)
def _bloqueio(request: Request, bloqueio: Bloqueio) -> JSONResponse:
    # 400, não 422: o corpo é bem formado; foi a política que recusou o conteúdo.
    corpo = BloqueioDeGuardrail(guardrail=bloqueio.guardrail, motivo=bloqueio.motivo)
    return JSONResponse(status_code=400, content=corpo.model_dump())


@app.exception_handler(RequestValidationError)
def _entrada_invalida(request: Request, erro: RequestValidationError) -> JSONResponse:
    # O formato padrão devolve o valor recusado no campo `input`. O texto de um chamado
    # pode trazer dado pessoal, e a resposta de erro vai para logs de cliente e de proxy:
    # volta só onde está o problema e qual é, nunca o que foi enviado.
    detalhes = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in erro.errors()]
    return JSONResponse(status_code=422, content={"detail": detalhes})


@app.exception_handler(LlmIndisponivelError)
def _llm_indisponivel(request: Request, erro: LlmIndisponivelError) -> JSONResponse:
    return JSONResponse(
        status_code=503, content={"detail": "o modelo de linguagem não respondeu; tente de novo"}
    )


def _triar(triador: Triador, texto: str) -> Triagem:
    categoria, confianca = triador.prever([texto])[0]
    tecnico = eh_tecnico(categoria)
    return Triagem(
        categoria=categoria,
        confianca=confianca,
        tecnico=tecnico,
        encaminhamento="resposta_assistida" if tecnico else "fila_humana",
        modelo=triador.candidato,
    )


def _apresentar(resposta: Resposta) -> RespostaDoChat:
    return RespostaDoChat(
        respondida=resposta.respondida,
        resposta=resposta.texto,
        fontes=[
            Fonte(pagina=t.pagina, trecho=t.texto[:_CARACTERES_DA_FONTE], relevancia=t.relevancia)
            for t in resposta.fontes
        ],
        motivo_da_recusa=resposta.motivo_da_recusa,
        trechos_descartados=resposta.trechos_descartados,
        dados_mascarados=resposta.dados_mascarados,
        uso=Uso(
            modelo=resposta.modelo,
            chamou_llm=resposta.chamou_llm,
            tokens_de_entrada=resposta.tokens_de_entrada,
            tokens_de_saida=resposta.tokens_de_saida,
            latencia_ms=resposta.latencia_ms,
        ),
    )


@app.get("/health", response_model=Saude)
def health(request: Request) -> Saude:
    estado = request.app.state
    return Saude(
        modelo=estado.triador.candidato,
        llm=estado.chat.modelo,
        trechos_indexados=estado.chat.total_de_trechos,
    )


@app.post("/triagem", response_model=Triagem)
def triagem(chamado: Chamado, request: Request) -> Triagem:
    """Classifica o chamado e diz para onde ele segue."""
    return _triar(request.app.state.triador, chamado.texto)


_ERROS_DO_CHAT = {
    400: {"model": BloqueioDeGuardrail, "description": "Barrado por um guardrail."},
    503: {"description": "O modelo de linguagem não respondeu."},
}


@app.post("/chat", response_model=RespostaDoChat, responses=_ERROS_DO_CHAT)
def chat(pergunta: Pergunta, request: Request) -> RespostaDoChat:
    """Responde a dúvida usando apenas o manual, ou recusa se ele não cobre."""
    return _apresentar(request.app.state.chat.responder(pergunta.pergunta))


@app.post("/chamado", response_model=Atendimento, responses=_ERROS_DO_CHAT)
def chamado(chamado: Chamado, request: Request) -> Atendimento:
    """Fluxo completo: triagem e, se o chamado é técnico, resposta assistida pelo manual."""
    triagem = _triar(request.app.state.triador, chamado.texto)
    if not triagem.tecnico:
        return Atendimento(triagem=triagem, chat=None)
    return Atendimento(
        triagem=triagem, chat=_apresentar(request.app.state.chat.responder(chamado.texto))
    )
