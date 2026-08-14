"""Configurações do modelo macro SVAR/VECM."""
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class ConfiguracaoMacro:
    series: List[str] = field(default_factory=lambda: [
        "IBOV", "SP500", "OIL", "GOLD", "EURUSD"
    ])
    data_inicio: str = "2015-01-01"
    frequencia: str = "ME"  # mensal
    lags_max: int = 8
    lags_escolhido: Optional[int] = None  # se None, usa AIC
    nivel_confianca: float = 0.05
    horizonte_irf: int = 24
    n_fatores: int = 2
    semente: int = 42

CONFIG = ConfiguracaoMacro()