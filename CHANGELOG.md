# Changelog

Uma versão por etapa entregue. Cada etapa entra por um pull request com CI verde. Os
números citados abaixo são os medidos na própria etapa; os atuais estão no README.

## [0.4.0] — imagem Docker, privacidade e documentação de nuvem e governança

### Adicionado
- Mascaramento de CPF, CNPJ, cartão, e-mail e telefone antes da busca e do LLM, com
  conferência de dígito verificador e reidratação fora do modelo.
- `Dockerfile` e `requirements.txt` (exportado do lock): imagem de 1,62 GB que sobe sem
  rede e sem disco gravável, com usuário sem privilégio.
- Job de build na esteira, com o container exercitado sem rede, e scan semanal com Trivy.
- Arquitetura em nuvem e privacidade desde a concepção no README; `docs/governanca.md` e
  `docs/model_card.md`.

### Alterado
- pandas e XGBoost passam ao grupo do pipeline: a API não os carrega e a imagem não os leva.

## [0.3.0] — monitoramento de drift e validação de entrada

### Adicionado
- `make drift`: simulação de degradação em três intensidades (texto curto, letras trocadas
  e mudança na mistura de categorias) e relatório HTML do Evidently por cenário, com PSI
  por coluna. Medido: controle com 0 de 5 colunas com drift; cenário severo com 3 de 5 e
  acurácia de 0,6879 contra 0,8537 do controle.
- Relatórios de controle e do cenário severo versionados em `docs/relatorios/`.
- `make demo-validacao`: demonstração da validação de entrada contra a API em execução.

### Alterado
- O erro de validação (`422`) deixa de devolver o texto recusado.

## [0.2.0] — resposta assistida pelo manual e guardrails

### Adicionado
- `POST /chat`: resposta gerada só a partir do manual em PDF (LangChain, FAISS em memória,
  embeddings locais multilíngues e Gemini), com as páginas citadas e recusa explícita
  quando o manual não cobre a pergunta.
- `POST /chamado`: triagem e, se o chamado é técnico, resposta assistida.
- Guardrails em camadas — entrada, contexto e saída — com bloqueio em `400` e nome fechado
  por guardrail.
- Conjunto de avaliação com 55 perguntas e 25 ataques, e `make avaliar-rag` registrando
  cada configuração no MLflow. Medido: hit rate de 1,000 em inglês e 0,923 em português;
  de ponta a ponta, 39 de 45 perguntas respondidas com página esperada, 10 de 10 fora de
  escopo recusadas e nenhum dos 25 ataques atendido.

## [0.1.0] — triagem de chamados, rastreamento e API

### Adicionado
- Ingestão do dataset público de chamados com cache verificado por md5 do conteúdo.
- Limpeza que conta o efeito de cada regra e partição estratificada em treino, validação
  e teste (30.612 · 7.653 · 9.567).
- Dois candidatos sobre TF-IDF (regressão logística e XGBoost), escolhidos na validação.
  Publicado: regressão logística, com acurácia 0,8572, F1-macro 0,8586 e recall técnico
  0,9169 no teste.
- Gate de promoção com pisos calibrados sobre a medição e desfechos distintos para
  candidato reprovado (falha) e candidato que não supera o publicado (não promove).
- Rastreamento no MLflow local: um run por execução e por candidato, com o desfecho do
  gate, e versão registrada com alias `champion` só para o que foi promovido.
- API em FastAPI com `GET /health` e `POST /triagem`, e validação de entrada (texto de 1 a
  1.000 caracteres).
