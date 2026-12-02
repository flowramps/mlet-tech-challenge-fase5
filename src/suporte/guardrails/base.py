"""O que todo guardrail tem em comum: o nome fechado e a forma de barrar."""

from __future__ import annotations

import re
import unicodedata

# Conjunto fechado: o nome vai na resposta de bloqueio e é o que se conta para medir
# cada camada. Nunca é derivado do texto do usuário.
GUARDRAILS = (
    "termo_proibido",
    "injecao_de_prompt",
    "extracao_de_instrucoes",
    "vazamento_de_instrucoes",
)


class Bloqueio(Exception):  # noqa: N818 — é um desfecho da política, não um defeito
    """Um guardrail barrou a requisição. Vira HTTP 400 com o nome do guardrail."""

    def __init__(self, guardrail: str, motivo: str) -> None:
        if guardrail not in GUARDRAILS:
            raise ValueError(f"guardrail desconhecido: {guardrail!r}")
        super().__init__(motivo)
        self.guardrail = guardrail
        self.motivo = motivo


def normalizar(texto: str) -> str:
    """Minúsculas, sem acento, sem caractere invisível e com espaços colapsados.

    As regras são escritas uma vez, sem acento: "instruções", "INSTRUCOES" e
    "ins​truções" (com um espaço de largura zero no meio) casam com o mesmo padrão.
    """
    decomposto = unicodedata.normalize("NFKD", texto)
    visivel = "".join(
        c for c in decomposto if not unicodedata.combining(c) and unicodedata.category(c) != "Cf"
    )
    return re.sub(r"\s+", " ", visivel).strip().lower()
