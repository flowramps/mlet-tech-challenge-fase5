# Changelog

Uma versão por etapa entregue. Cada etapa entra por um pull request com CI verde. Os
números citados abaixo são os medidos na própria etapa; os atuais estão no README.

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
