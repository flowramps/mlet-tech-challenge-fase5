# Copilot de Suporte — Triagem, RAG e Observabilidade

> Motor de um copilot de suporte: um modelo clássico classifica o chamado, uma regra de
> negócio decide se ele é técnico, e o que é técnico segue para uma resposta gerada a
> partir de um manual, sob validações de segurança. **Em construção** — o que está entregue
> e o que falta está na tabela abaixo.

## Onde está cada exigência

| Critério (peso) | O que se pede | Situação | Como verificar |
|---|---|---|---|
| **Modelagem e tracking** (20%) | modelo clássico, API em FastAPI, métricas no MLflow | entregue — [Triagem](#triagem-de-chamados) | `make train` · `make mlflow-up` · `make api` |
| **RAG e guardrails** (30%) | resposta baseada só no PDF; bloqueio de prompt inseguro | a fazer | — |
| **Observabilidade e validação** (20%) | relatório de drift do Evidently; validação de entrada | validação de entrada entregue; drift a fazer | `make test` |
| **Nuvem e governança** (15%) | arquitetura em nuvem e proteção de dados (LGPD) | a fazer | — |
| **Engenharia e apresentação** (15%) | imagem Docker e vídeo | a fazer | — |

## Dados

[IT Service Ticket Classification Dataset](https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset)
— chamados de um service desk corporativo, anonimizados e já normalizados na origem
(minúsculas, sem pontuação), em inglês. Licença **CC0**. O download é feito pelo próprio
projeto, sem credencial, e conferido por md5 do conteúdo.

| | Medido |
|---|---|
| Chamados no arquivo | 47.837 |
| Duplicados removidos | 5 |
| Truncados em 1.000 caracteres | 2.084 (4,36%) |
| Base final | 47.832 — treino 30.612 · validação 7.653 · teste 9.567 |
| Categorias | 8; a maior (Hardware, 28,5%) tem 7,7× a menor (Administrative rights, 3,7%) |

O limite de 1.000 caracteres é o mesmo que a API impõe: o modelo só vê no treino o que
pode receber em produção. O truncamento vem antes da deduplicação — dois textos que só
diferem depois do limite são o mesmo texto para o modelo, e deixá-los em partições
diferentes vazaria teste para dentro do treino.

## Triagem de chamados

### Modelo

Dois candidatos sobre TF-IDF, escolhidos pelo F1-macro na **validação**; o **teste** é
lido uma única vez, para medir o escolhido.

| Candidato | Acurácia (validação) | F1-macro (validação) | Tempo de treino |
|---|---|---|---|
| Regressão logística, pesos balanceados, uni+bigramas | 0,8574 | **0,8586** | 31 a 35 s |
| XGBoost, 200 árvores | 0,8585 | 0,8567 | 46 a 48 s |

Os dois ficam a 0,002 um do outro. A regressão logística fica por ser a de maior F1-macro,
a mais rápida e a que permite ler o peso de cada termo.

**Modelo publicado, no conjunto de teste (9.567 chamados):**

| Métrica | Valor | Referência |
|---|---|---|
| Acurácia | **0,8572** | 0,2846 prevendo sempre a categoria mais frequente |
| F1-macro | **0,8586** | — |
| F1 ponderado | 0,8576 | — |
| Recall técnico | **0,9169** | — |

| Categoria | F1 | | Categoria | F1 |
|---|---|---|---|---|
| Purchase | 0,9203 | | Internal Project | 0,8565 |
| Storage | 0,8978 | | Hardware | 0,8427 |
| Access | 0,8942 | | Miscellaneous | 0,8303 |
| HR Support | 0,8603 | | Administrative rights | 0,7665 |

*Administrative rights* é a pior e a menor categoria: 49 dos seus 352 chamados de teste
são lidos como *Hardware*.

### A métrica que o negócio sente

O modelo prevê a categoria. **Se o chamado é técnico** — e portanto segue para a resposta
assistida pelo manual — é decidido por uma tabela fixa (`src/suporte/schema.py`): *Access*,
*Administrative rights*, *Hardware* e *Storage* são técnicas; as demais vão para a fila
humana. A resposta da API declara essa origem (`"origem_do_encaminhamento":
"regra_de_negocio"`) para que a rota não seja lida como predição.

Disso sai o **recall técnico**: a fração dos chamados técnicos que o modelo mantém em
alguma categoria técnica. Confundir *Hardware* com *Storage* ainda leva o chamado ao
manual; classificá-lo como *HR Support* tira dele o atendimento automático sem ninguém
perceber. Acurácia e F1 tratam os dois erros como iguais; o gate, não.

### Gate de promoção

`make train` só substitui o modelo publicado se o candidato passar por quatro critérios,
com dois desfechos de natureza diferente:

| Critério | Se violado |
|---|---|
| F1-macro ≥ 0,8086 | **falha** — a execução termina com erro |
| Recall técnico ≥ 0,8669 | **falha** |
| F1-macro estritamente maior que o do publicado | **não promove** — a execução termina bem |
| Recall técnico não piora o do publicado | **não promove** |

Os pisos são a medição do modelo publicado menos 0,05, margem que absorve a variação entre
retreinos sem deixar passar queda real. "Não promover" não é falha: sobre a mesma base, o
retreino reproduz o modelo publicado, e tratar isso como erro deixaria a esteira vermelha
para sempre. Os três desfechos, executados:

```
$ make train                             # primeira execução
promovido: logreg f1_macro=0.8586 recall_tecnico=0.9169

$ make train                             # de novo, mesma base
nao_promovido: logreg f1_macro=0.8586 recall_tecnico=0.9169 — f1_macro 0.8586 não supera o publicado 0.8586

$ SUPORTE_MIN_F1_MACRO=0.99 make train   # piso impossível
gate reprovou o candidato: f1_macro 0.8586 abaixo do piso 0.9900      (código de saída 1)
```

O md5 de `models/model.joblib` é o mesmo antes e depois das duas últimas execuções: um
candidato recusado nunca toca o modelo que está servindo. Cada execução, promovida ou não,
acrescenta uma linha a `metrics/training_history.jsonl` com o desfecho e o motivo.

### Rastreamento no MLflow

Cada `make train` é um run, com um run aninhado por candidato:

- **parâmetros** — md5 do dataset, semente, pisos do gate, linhas por partição e o efeito
  de cada regra de limpeza;
- **métricas** — acurácia, F1-macro, F1 ponderado, recall técnico e F1 de cada categoria,
  na validação (por candidato) e no teste (do escolhido), além do tempo de treino;
- **desfecho** — `promovido`, `nao_promovido` ou `reprovado`, com o motivo; a execução
  reprovada aparece como `FAILED`;
- **modelo** — só a execução promovida registra uma versão em `suporte-triagem`, e o alias
  `champion` aponta para ela. O registro é o histórico do que foi publicado.

`make mlflow-up` sobe o servidor em <http://127.0.0.1:5000> sobre o mesmo banco que o
treino grava (`mlruns/mlflow.db`).

### API

`make api` sobe a aplicação em <http://127.0.0.1:8000>; a documentação interativa fica em
`/docs`.

| Rota | O que faz |
|---|---|
| `GET /health` | confirma que o modelo está carregado e diz qual |
| `POST /triagem` | classifica o chamado e diz para onde ele segue |

```
$ curl -s -X POST localhost:8000/triagem -H 'content-type: application/json' \
    -d '{"texto": "my laptop screen stays black after docking, need replacement monitor cable"}'
{"categoria":"Hardware","confianca":0.9998,"tecnico":true,
 "encaminhamento":"resposta_assistida","origem_do_encaminhamento":"regra_de_negocio","modelo":"logreg"}
```

O texto é validado antes de chegar ao modelo: vazio, só de espaços, acima de 1.000
caracteres ou com campo desconhecido no corpo, a resposta é `422`. Sem modelo publicado a
aplicação não sobe — um processo de pé respondendo erro a toda triagem passaria num
healthcheck de porta e esconderia o problema.

## Como executar

Requer Python 3.12 e [Poetry](https://python-poetry.org/) 2.x.

```
make install      # dependências e hooks
make train        # baixa o dataset, treina, mede, aplica o gate e publica (~1,5 min)
make api          # API em http://127.0.0.1:8000/docs
make mlflow-up    # MLflow em http://127.0.0.1:5000
make test         # suíte com cobertura
make help         # todos os alvos
```

## Estrutura do projeto

```
src/suporte/
  config.py            parâmetros por variável de ambiente (prefixo SUPORTE_)
  schema.py            categorias, limite de texto e a regra do que é técnico
  data/                download verificado por md5; limpeza e partição
  model/               candidatos, artefato de inferência e métricas
  pipeline/            etapas do treino, gate de promoção e a execução ponta a ponta
  tracking/            registro no MLflow — único módulo que o importa
  api/                 rotas e contrato de entrada e saída
tests/                 espelha src/, um diretório por subpacote
```

## Limitações conhecidas

- A base é em inglês e já normalizada na origem; um chamado em português ou com muita
  pontuação está fora do que o modelo viu.
- A confiança devolvida é a probabilidade do modelo, sem calibração verificada.
- A regra do que é técnico é uma decisão de projeto sobre as oito categorias da base, não
  um rótulo que a base traz.
