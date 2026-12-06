# Interface do projeto: o README manda rodar `make X` e `make help` lista tudo.

.PHONY: help install lint format test data train mlflow-up api manual avaliar-rag avaliar-rag-llm drift demo-validacao notebooks requirements docker-build docker-up docker-down

help:             ## Lista os alvos disponíveis
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install:          ## Instala dependências e hooks
	poetry install
	poetry run pre-commit install

lint:             ## Verifica estilo e formatação
	poetry run ruff check .
	poetry run ruff format --check .

format:           ## Aplica formatação
	poetry run ruff check --fix .
	poetry run ruff format .

test:             ## Roda a suíte com cobertura
	poetry run pytest -ra --cov=suporte --cov-report=term-missing

data:             ## Baixa o dataset público e confere o md5
	poetry run python -m suporte.data.download

train:            ## Treina os candidatos, mede, aplica o gate e publica o modelo aprovado
	poetry run python -m suporte.pipeline.training

mlflow-up:        ## Sobe o servidor local do MLflow sobre o mesmo banco que `make train` grava
	MLFLOW_DISABLE_TELEMETRY=true poetry run mlflow server \
		--backend-store-uri sqlite:///mlruns/mlflow.db --host 127.0.0.1 --port 5000

api:              ## Sobe a API localmente (documentação interativa em /docs)
	poetry run uvicorn suporte.api.main:app --host 127.0.0.1 --port 8000 --reload

manual:           ## Baixa o manual em PDF e confere o md5
	poetry run python -m suporte.rag.manual

avaliar-rag:      ## Mede a busca, o piso de relevância e os guardrails de entrada (sem credencial)
	poetry run python scripts/avaliar_rag.py

avaliar-rag-llm:  ## Idem, e envia perguntas e ataques ao LLM configurado (~7 min na faixa gratuita)
	poetry run python scripts/avaliar_rag.py --llm

drift:            ## Simula a degradação dos dados e gera os relatórios do Evidently em reports/
	poetry run python scripts/simular_drift.py

demo-validacao:   ## Envia chamados válidos e inválidos à API em execução e mostra o que é recusado
	poetry run python scripts/demo_validacao.py

notebooks:        ## Reexecuta os notebooks de análise (EDA e modelo) e grava as saídas
	poetry run python -m nbconvert --to notebook --execute --inplace \
		notebooks/01_eda.ipynb notebooks/02_modelo.ipynb

requirements:     ## Exporta requirements.txt do lock (requer o plugin poetry-plugin-export)
	poetry export --only main -f requirements.txt --without-hashes -o requirements.txt

docker-build:     ## Constrói a imagem da API (requer `make train` antes: a imagem embute o modelo)
	docker build -t suporte-api:local .

docker-up:        ## Sobe a API em container, em http://127.0.0.1:8000/docs
	docker compose up -d --build

docker-down:      ## Derruba o container subido por `make docker-up`
	docker compose down
