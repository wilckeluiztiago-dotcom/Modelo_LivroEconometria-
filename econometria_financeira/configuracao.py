"""
Módulo 1/18 — Configurações Globais
Autor: Luiz Tiago Wilcke
"""

from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np

@dataclass
class ConfiguracaoModelo:
    """Configuração central para todos os modelos."""
    
    # Ativos reais do mercado brasileiro (B3 / yfinance)
    ativos: List[str] = field(default_factory=lambda: [
        "^BVSP",     # Ibovespa
        "PETR4.SA",  # Petrobras
        "VALE3.SA",  # Vale
        "ITUB4.SA",  # Itaú
        "BBDC4.SA",  # Bradesco
        "ABEV3.SA",  # Ambev
        "B3SA3.SA",  # B3
    ])
    data_inicio: str = "2020-01-01"
    data_fim: Optional[str] = None
    frequencia: str = "1d"
    
    # Regimes (Cap. 5)
    n_regimes: int = 2
    nomes_regimes: List[str] = field(default_factory=lambda: ["baixa_volatilidade", "alta_volatilidade"])
    
    # Volatilidade Estocástica
    persistencia_sv: float = 0.95
    vol_da_vol: float = 0.20
    
    # DCC
    dcc_a: float = 0.05
    dcc_b: float = 0.90
    
    # Kalman
    usar_forma_joseph: bool = True
    
    # Particle Filter
    n_particulas: int = 800
    
    # LSTM Hybrid
    unidades_lstm: int = 64
    janela_lookback: int = 60
    
    # Controle Sintético
    periodos_pre_tratamento: int = 120
    
    # Estimação
    max_iteracoes: int = 400
    tolerancia: float = 1e-6
    semente_aleatoria: int = 42
    
    # Risco
    niveis_confianca: List[float] = field(default_factory=lambda: [0.95, 0.99])
    horizontes: List[int] = field(default_factory=lambda: [1, 5, 10])

CONFIG_PADRAO = ConfiguracaoModelo()

def matriz_transicao_padrao(n_regimes: int = 2) -> np.ndarray:
    if n_regimes == 2:
        return np.array([[0.96, 0.04],
                         [0.08, 0.92]])
    P = np.eye(n_regimes) * 0.90
    P += (0.10 / (n_regimes - 1)) * (1 - np.eye(n_regimes))
    return P