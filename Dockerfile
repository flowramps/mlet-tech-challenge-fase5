# Build em dois estágios: o primeiro instala dependências e baixa o que a aplicação precisa
# ter em disco; o final leva só o virtualenv pronto, o código e esses artefatos.

FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN python -m venv /app/.venv
ENV PATH="/app/.venv/bin:${PATH}"

# As dependências vêm de `requirements.txt`, exportado do lock do projeto: mesmas versões
# que os testes usaram, sem Poetry dentro da imagem. A camada só é refeita quando o arquivo
# muda — alterar código não reinstala nada.
COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
# `--no-deps`: tudo já veio do requirements; aqui só o pacote é registrado, apontando para
# /app/src, o mesmo caminho em que o estágio final o copia.
RUN pip install --no-deps -e .

# O manual e o modelo de embedding entram na imagem no build, conferidos (md5 do manual) e
# prontos: o container sobe sem buscar nada na rede e sem diretório gravável. A única
# chamada externa em execução é a do modelo de linguagem.
ENV SUPORTE_DATA_DIR=/app/data \
    SUPORTE_EMBEDDING_CACHE_DIR=/app/embeddings
RUN python -m suporte.rag.manual \
    && python -c "from suporte.config import get_settings as g; from suporte.rag.embeddings import criar_embeddings as c; s = g(); c(s.embedding_model, s.embedding_cache_dir).embed_query('ok')" \
    && pip uninstall --yes pip


FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:${PATH}" \
    SUPORTE_DATA_DIR=/app/data \
    SUPORTE_EMBEDDING_CACHE_DIR=/app/embeddings \
    HF_HUB_OFFLINE=1

WORKDIR /app

# Usuário sem privilégio: um comprometimento do processo não vira root no container.
# Sem pip na imagem final — a aplicação nunca instala nada em execução, e o pip carrega
# cópias próprias de bibliotecas que só aumentam a superfície do scan.
# `apt-get upgrade`: a imagem base demora a ser reconstruída depois que o Debian publica
# uma correção; as dependências Python seguem travadas, só o sistema recebe as correções.
RUN useradd --create-home --uid 1000 appuser \
    && python -m pip uninstall --yes pip \
    && apt-get update \
    && apt-get upgrade --yes --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/data /app/data
COPY --from=builder /app/embeddings /app/embeddings
COPY pyproject.toml ./
COPY src ./src

# O modelo de triagem publicado por `make train` (fora do git; a esteira treina antes de
# construir). Só o publicado entra — os candidatos ficam fora pelo `.dockerignore`.
COPY models/ ./models/

# Nada é entregue ao `appuser`: código, virtualenv, modelo e manual ficam de root, legíveis
# e não graváveis. O processo só lê; se for comprometido, não reescreve o próprio código
# nem troca o modelo.
USER appuser

EXPOSE 8000

# A subida monta o índice vetorial do manual em memória (medido: cerca de 10 s). O
# `start-period` dá folga para isso; antes dele, falha de healthcheck não conta.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import httpx,sys; sys.exit(0 if httpx.get('http://localhost:8000/health').status_code==200 else 1)"

CMD ["uvicorn", "suporte.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
