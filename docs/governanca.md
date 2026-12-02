# Governança e proteção de dados

Complementa a seção [Privacidade desde a concepção](../README.md#privacidade-desde-a-concepção-lgpd)
do README: lá está o que o código faz; aqui, como isso se encaixa na LGPD e o que um uso
real exigiria além do que este repositório entrega.

## Delimitação

Este é um projeto acadêmico. Não há titulares reais: a base de chamados é pública e
anonimizada na origem, e a API não foi exposta a usuários. O que segue descreve como o
sistema trata dado pessoal **se** for usado, e separa o que já está no código do que
dependeria de quem o operasse.

## Papéis

| Papel (LGPD, art. 5º) | Quem seria |
|---|---|
| **Controlador** | a organização que opera o copilot e decide para que os chamados são usados |
| **Operador** | o provedor do modelo de linguagem, que trata o texto por conta do controlador e segundo as instruções dele (art. 39) |
| **Titular** | quem abre o chamado, e qualquer pessoa citada no texto |
| **Encarregado** | o ponto de contato com os titulares e com a ANPD |

A consequência prática de o provedor do LLM ser operador: o contrato com ele precisa dizer
que o conteúdo enviado não é usado para treinar modelos nem retido além do necessário para
responder. Na faixa gratuita usada neste projeto para desenvolvimento essa garantia não
está contratada — mais um motivo para o texto sair mascarado.

## Registro das operações de tratamento (art. 37)

| Operação | Dado | Finalidade | Base legal provável (art. 7º) | Onde ocorre | Retenção |
|---|---|---|---|---|---|
| Triagem | texto do chamado | encaminhar o chamado à fila certa | execução de contrato (V) ou legítimo interesse (IX) | na aplicação, em memória | nenhuma |
| Resposta assistida | pergunta **mascarada** | responder com base no manual | idem | na aplicação e no provedor do LLM | nenhuma na aplicação; a do provedor depende do contrato |
| Registro de acesso | endereço de origem, rota e código | operar e diagnosticar o serviço | legítimo interesse (IX) | saída padrão do container | a que o coletor de logs definir |
| Treino do modelo | base pública anonimizada | treinar o classificador | — (não há dado pessoal) | ambiente de treino | enquanto o modelo estiver em uso |

O texto dos chamados recebidos pela API **não** entra em treino. Reaproveitar chamados
reais para retreinar seria uma finalidade nova, que pediria base legal própria e
anonimização antes de o dado sair da operação.

## Minimização — o que sai e o que não sai

- A triagem roda em modelo local; o texto não sai da aplicação.
- O vetor da pergunta é calculado por modelo local; não há chamada a serviço de embedding.
- Só o `/chat` envia texto a terceiro, e envia a pergunta já mascarada mais os trechos do
  manual, que são conteúdo público do fabricante.
- A aplicação não tem banco de dados nem grava arquivo: a imagem roda com a raiz somente
  leitura, e isso é exercitado na esteira a cada push.
- As respostas de erro (`422` de validação e `400` de guardrail) não devolvem o texto
  recebido.

## Transferência internacional (art. 33)

A API do provedor do LLM é atendida fora do Brasil. Num uso real, a transferência precisaria
de um dos mecanismos do art. 33 — em geral cláusulas contratuais — ou seria evitada servindo
o modelo dentro de uma região de nuvem no país. O código permite a segunda opção sem
alteração estrutural: o provedor fica atrás de uma fronteira (`suporte.rag.llm.Gerador`) e
é escolhido por variável de ambiente.

## Direitos do titular (art. 18)

Como a aplicação não guarda o texto nem o associa a uma identidade, não há registro seu a
consultar, corrigir ou apagar — a minimização resolve o direito na origem. O que restaria a
atender são os logs de acesso (endereço de origem) e o que o provedor do LLM retiver, ambos
fora deste repositório.

## Decisão automatizada (art. 20)

A triagem decide sozinha se um chamado vai para a resposta assistida ou para a fila humana.
Não é uma decisão que afete interesse do titular no sentido do art. 20 — ninguém tem um
pedido negado por ela —, mas a regra é transparente por construção: a resposta da API traz
a categoria prevista, a confiança e declara que o encaminhamento vem de uma tabela fixa
(`"origem_do_encaminhamento": "regra_de_negocio"`). O caminho para um atendente humano
existe em todos os casos: o que o modelo não considera técnico vai para a fila humana, e o
que a resposta assistida recusa não é respondido com invenção.

## Segurança (art. 46)

| Medida | Onde |
|---|---|
| Segredo fora do código e da imagem | chave por variável de ambiente; contexto de build por lista de permissão; tipo que não se imprime em log |
| Menor privilégio | container com usuário sem privilégio, arquivos de root, raiz somente leitura |
| Superfície reduzida | imagem sem pip e sem bibliotecas de treino; dependências fixadas por lock |
| Vulnerabilidades conhecidas | scan da imagem a cada push e toda semana |
| Integridade das fontes | dataset e manual conferidos por md5 antes do uso; manual trocado na origem interrompe a subida |
| Abuso do modelo de linguagem | guardrails de entrada, de contexto e de saída, medidos contra ataques conhecidos e retidos |

## Riscos que permanecem

| Risco | Situação |
|---|---|
| Dado pessoal em prosa (nome, endereço) chega ao LLM | não mitigado; exige reconhecimento de entidades |
| Dado sensível (art. 11) escrito no chamado — saúde, por exemplo | não reconhecido; mesma lacuna |
| Retenção pelo provedor do LLM | depende de contrato, fora do código |
| Paráfrase de ataque passa pelas regras de entrada | medido (1 de 10 barrado); mitigado pelas camadas seguintes, que seguraram os 10 |
| Dependência descontinuada (`langchain-community`) | confinada a dois módulos e fixada por lock; troca no roteiro |

Num uso real com dado pessoal em volume, o passo seguinte seria um relatório de impacto à
proteção de dados (art. 38) e um plano de resposta a incidente com a comunicação à ANPD e
aos titulares prevista no art. 48.
