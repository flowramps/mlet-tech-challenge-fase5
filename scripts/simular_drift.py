"""Simula a degradação dos dados e gera os relatórios de drift do Evidently.

Atalho para ``python -m suporte.pipeline.monitoring`` (``make drift``): aplica os cenários
de ``suporte.drift.simular`` à partição de teste, compara cada um com a Referência e grava
um HTML por cenário em ``reports/``.
"""

from suporte.pipeline.monitoring import main

if __name__ == "__main__":
    main()
