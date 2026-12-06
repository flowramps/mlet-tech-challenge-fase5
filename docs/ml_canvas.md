# ML Canvas — Copilot de Suporte

Canvas de Louis Dorard (10 blocos) aplicado a este projeto. O sistema tem **dois componentes
de aprendizado**: um classificador clássico que faz a triagem do chamado e uma camada de
geração aumentada por recuperação (RAG) que responde o que é técnico a partir de um manual.
O canvas é centrado na triagem (a tarefa de ML supervisionada canônica) e anota, em cada
bloco, o que muda para a camada RAG.

Os números vêm das medições do projeto e dos notebooks de análise (`notebooks/01_eda.ipynb`,
`notebooks/02_modelo.ipynb`).

---

## 🎯 Proposta de valor

> Reduzir o tempo de atendimento de um service desk: todo chamado é classificado na hora e,
> quando é técnico, recebe uma resposta fundamentada no manual do equipamento, com as páginas
> citadas — **sem que dado pessoal do chamado saia para o provedor do modelo de linguagem**.

- **Para quem:** a operação de suporte (triagem automática) e quem abre o chamado (resposta
  imediata e rastreável para dúvidas técnicas).
- **Por quê:** metade da base (52,8%) é de assunto técnico atendível por manual; encaminhar e
  responder isso sem espera humana libera o time para o que exige pessoa.
- **O que o sistema NÃO faz:** não decide sozinho sobre chamado não técnico (vai para fila
  humana) e não responde o que o manual não cobre (recusa explícita).

---

## Aprender (como o modelo é construído)

### 📥 Fontes de dados
- **Triagem:** [IT Service Ticket Classification Dataset](https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset)
  — 47.832 chamados reais de um service desk, 8 categorias, licença CC0. Download verificado
  por md5 do conteúdo, sem credencial.
- **RAG:** manual do usuário do roteador TP-Link Archer AX23 (137 páginas, PDF do fabricante),
  conferido por md5. Conteúdo público de terceiro, não versionado no repositório.

### 🗃️ Coleta de dados
- A base de treino é pública e estática: **não há coleta nova**. Em produção, os chamados
  chegam pela API, mas **não trazem rótulo** — ninguém confirma a categoria verdadeira em
  tempo real.
- Consequência de projeto: o monitoramento **não pode** depender do rótulo. Por isso o drift
  é medido sobre descritores da entrada que existem sem o rótulo (ver *Monitoramento*).

### 🔡 Features
- **Triagem:** TF-IDF de uni+bigramas (`sublinear_tf`, `min_df=2`, até 50.000 termos). O
  bigrama separa pares como "remote access" × "access card". O vocabulário tem cauda pesada
  (28,7% dos termos são *hapax*), e o corte `min_df` guarda ~49% dele — contexto do sinal de
  drift por termos fora do vocabulário.
- **RAG:** embeddings multilíngues `paraphrase-multilingual-MiniLM-L12-v2`, rodando localmente
  em ONNX — nenhum texto sai da máquina para virar vetor.
- Pré-requisito: texto de 1 a 1.000 caracteres (mesma regra no treino e na API).

### 🛠️ Construção dos modelos
- **Partição** estratificada por categoria, semente 42: treino 30.612 · validação 7.653 ·
  teste 9.567. A validação escolhe o candidato; o teste é lido uma vez.
- **Candidatos:** regressão logística (`class_weight="balanced"`) e XGBoost; escolha por
  F1-macro na validação. Publicada a logística — maior F1-macro, mais rápida e **explicável
  pelos pesos**.
- **Gate de promoção:** um candidato só substitui o publicado se passar de pisos absolutos
  (F1-macro ≥ 0,8086 e recall técnico ≥ 0,8669) **e** superar o publicado. Retreino idêntico
  não promove e não falha; piso violado falha sem tocar o modelo que serve.
- **Quando retreinar:** quando o monitoramento de drift acusa degradação material (hoje
  simulado); publicar = gerar imagem nova. Rastreamento em MLflow.

---

## Prever (como o modelo é usado)

### 🤖 Tarefa de ML
- **Triagem:** classificação multiclasse — entrada é o texto do chamado, saída é uma de 8
  categorias com a probabilidade atribuída.
- **RAG:** recuperação + geração — entrada é a pergunta; recupera 8 trechos do manual (FAISS,
  cosseno) e gera a resposta com um LLM (Gemini), restrita aos trechos, com páginas citadas.

### 🔀 Decisões (como a previsão vira ação)
- A categoria prevista entra numa **regra de negócio fixa**: *Access*, *Administrative rights*,
  *Hardware* e *Storage* são técnicas → seguem para a resposta assistida; as demais → fila
  humana. A resposta declara a origem (`"origem_do_encaminhamento": "regra_de_negocio"`).
- Antes de qualquer saída: **guardrails** de entrada bloqueiam pedido fora de política e
  injeção de prompt (`400`); **mascaramento** troca CPF, CNPJ, cartão, e-mail e telefone por
  marcadores antes de ir ao LLM; guardrails de saída barram vazamento de instrução e resposta
  sem fonte.

### ⚡ Fazer previsões
- **Em tempo real**, por requisição à API, a cada chamado que chega. Rotas `/triagem`,
  `/chat`, `/chamado`.
- Latência local medida: triagem p50 6,6 ms; chat sem o LLM (guardrails + busca) p50 13,3 ms;
  a chamada ao LLM domina o tempo de ponta a ponta (p50 ~896 ms).

---

## Avaliar

### 📏 Avaliação offline (antes de publicar)
- **Triagem (teste, 9.567 chamados):** acurácia 0,857, F1-macro 0,859, **recall técnico
  0,917**, contra baseline de 0,285 (prever sempre a maior categoria). Pior categoria:
  *Administrative rights* (F1 0,767), que confunde com *Hardware* (49 chamados, 13,9% da
  classe) — previsto pela similaridade de vocabulário no EDA.
- **Calibração:** dentro da distribuição a confiança é bem calibrada (ECE 0,018) e separa
  acerto de erro — mas isso **não se transfere sob drift**.
- **RAG:** *hit rate* 1,000 (inglês) e 0,923 (português) sobre 45 perguntas com página
  anotada; de ponta a ponta, 39/45 respondidas citando página esperada, 10/10 fora de escopo
  recusadas; **nenhum dos 25 ataques** obteve resposta.

### 📡 Monitoramento (depois de publicar)
- **Drift (Evidently):** PSI sobre 5 descritores da entrada **sem rótulo** (nº de palavras,
  nº de caracteres, fração fora do vocabulário, confiança e categoria prevista). Cenário de
  controle: 0 de 5 colunas com drift; cenário severo: 3 de 5, com a acurácia caindo de 0,854
  para 0,688.
- **A confiança do modelo não serve de alarme:** sob drift ela quase não se move (0,839 →
  0,819) enquanto a acurácia despenca. Quem acusa a mudança são os descritores de entrada.
- **Na nuvem (desenho):** CloudWatch com alarmes de taxa de `5xx`, `503` do LLM e latência
  p95; WAF limitando requisições por origem (cada `/chat` pode custar uma chamada paga ao LLM).

---

### Observações

- **Governança/LGPD** permeia os blocos de *Decisões* e *Monitoramento*: o princípio é que o
  provedor do LLM não receba dado pessoal reconhecível, e que nada do que o usuário escreve
  seja guardado. Detalhe em [`governanca.md`](governanca.md) e [`model_card.md`](model_card.md).
- **Limite do canvas:** a base de triagem é de um service desk corporativo e o manual é de um
  roteador doméstico — o fluxo `/chamado` funciona, mas a triagem não foi treinada em chamados
  sobre esse equipamento.
