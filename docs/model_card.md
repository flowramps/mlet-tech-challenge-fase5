# Model card — triagem de chamados

## O que é

Classificador de texto que atribui a um chamado de suporte uma de oito categorias. É a
primeira etapa do copilot: a categoria alimenta uma regra de negócio que decide se o chamado
segue para a resposta assistida pelo manual ou para a fila humana.

| | |
|---|---|
| Algoritmo | regressão logística multinomial sobre TF-IDF de unigramas e bigramas, com peso de classe balanceado |
| Versão | a publicada por `make train`; registrada no MLflow como `suporte-triagem`, alias `champion` |
| Entrada | texto de 1 a 1.000 caracteres |
| Saída | categoria e a probabilidade atribuída a ela |

## Uso pretendido

Encaminhar chamados de um service desk corporativo em inglês. **Não** foi feito para:
decidir prioridade ou prazo, avaliar pessoas, nem classificar texto fora do domínio de
suporte de TI.

## Dados

[IT Service Ticket Classification Dataset](https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset),
licença CC0: 47.837 chamados anonimizados e normalizados na origem (minúsculas, sem
pontuação). Depois da limpeza, 47.832 — treino 30.612, validação 7.653, teste 9.567,
estratificados. A maior categoria tem 7,7 vezes o tamanho da menor.

A base não traz data, autor, idioma além do inglês nem atributo demográfico. Não é possível,
com ela, avaliar o modelo por grupo de pessoas, nem saber se os chamados representam um
período ou uma organização específicos.

## Desempenho

No conjunto de teste, lido uma única vez depois de escolhido o candidato:

| Métrica | Valor |
|---|---|
| Acurácia | 0,8572 |
| F1-macro | 0,8586 |
| F1 ponderado | 0,8576 |
| Recall técnico | 0,9169 |

| Categoria | F1 | Categoria | F1 |
|---|---|---|---|
| Purchase | 0,9203 | Internal Project | 0,8565 |
| Storage | 0,8978 | Hardware | 0,8427 |
| Access | 0,8942 | Miscellaneous | 0,8303 |
| HR Support | 0,8603 | Administrative rights | 0,7665 |

O número varia na quarta casa entre máquinas e versões de biblioteca; o gate de promoção
usa pisos 0,05 abaixo da medição justamente para absorver isso.

A análise que sustenta esta seção — desempenho por categoria, matriz de confusão,
explicabilidade pelos pesos e calibração — está em `notebooks/02_modelo.ipynb`, e a
caracterização da base em `notebooks/01_eda.ipynb`.

## Limitações

- **Idioma e forma.** Treinado em inglês já normalizado. Chamado em português, ou com muita
  pontuação e maiúsculas, está fora do que o modelo viu.
- **Categoria pequena.** *Administrative rights* tem o pior F1 (0,7665); 49 dos seus 352
  chamados de teste são lidos como *Hardware*. Essa confusão era previsível antes do treino:
  as duas categorias são o par técnico de maior sobreposição de vocabulário (notebook `01`),
  e a matriz de confusão do modelo treinado a confirma (notebook `02`).
- **A confiança é calibrada no teste, mas não sob drift.** Verificada contra a frequência
  observada (notebook `02`): dentro da distribuição o erro de calibração é baixo (ECE 0,018) e
  a confiança separa acerto de erro (~0,88 quando acerta, ~0,61 quando erra). O que ela **não**
  faz é se transferir para dado deslocado: na simulação de drift a acurácia perde 17 pontos e
  a confiança média só vai de 0,839 para 0,819. Por isso a confiança não serve de alarme de
  drift — quem acusa a mudança são os descritores da entrada.
- **Sensível a mudança na entrada.** Texto mais curto e com erro de digitação derruba a
  acurácia para 0,6879 no cenário mais severo simulado.
- **A regra do que é técnico não é do modelo.** É uma tabela fixa sobre as categorias;
  mudar a tabela muda o encaminhamento sem retreinar nada.

## Riscos e como são tratados

| Risco | Tratamento |
|---|---|
| Chamado técnico lido como não técnico perde a resposta automática | medido pelo recall técnico, que entra no gate de promoção |
| Modelo pior substituir o publicado | gate com pisos absolutos e não regressão contra o publicado |
| Degradação silenciosa em produção | monitoramento de descritores da entrada, que acusam a mudança que a confiança não acusa |
| Chamado classificado errado seguir para o LLM | a resposta assistida recusa o que o manual não cobre |

## Componente generativo

O modelo de linguagem não é treinado nem ajustado neste projeto: é um modelo de terceiro
(`gemini-3.5-flash-lite`), usado com instruções fixas e contexto recuperado de um manual.
O que o cerca — busca, piso de relevância, guardrails e máscara de dado pessoal — e como
foi medido está no README.
