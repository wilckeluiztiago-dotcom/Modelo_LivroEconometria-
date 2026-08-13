"""
Módulo 15/18 — Execução do Pipeline Completo com Dados Reais
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from econometria_financeira.configuracao import ConfiguracaoModelo
from econometria_financeira.estimacao.pipeline import PipelineEstimacao

def main():
    print("Tratado de Econometria Avançada — Volume II")
    print("Modelos Avançados Aplicados ao Mercado Financeiro com Dados Reais")
    print("Autor: Luiz Tiago Wilcke\n")
    
    cfg = ConfiguracaoModelo(
        ativos=["SPY", "QQQ", "TLT", "GLD", "BTC-USD"],
        data_inicio="2019-01-01",
        n_regimes=2,
        n_particulas=600,
        semente_aleatoria=42
    )
    
    pipe = PipelineEstimacao(cfg)
    resultados = pipe.executar_tudo(usar_dados_reais=True)
    
    print("\nChaves geradas:")
    for k in resultados:
        print(f"  • {k}")

if __name__ == "__main__":
    main()