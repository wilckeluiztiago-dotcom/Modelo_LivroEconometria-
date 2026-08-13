"""
Módulo 9/18 — Alternativa 3: Híbrido LSTM + Kalman
Caps. 1, 20 e 37 — Luiz Tiago Wilcke
"""

import numpy as np
from typing import Optional, Dict, Tuple
from ..configuracao import ConfiguracaoModelo
from ..nucleo.espaco_estados import ModeloEspacoEstados, MatrizesEspacoEstados
from ..nucleo.filtro_kalman import FiltroKalman

class HibridoLSTMKalman:
    """
    Pipeline híbrido didático (proxy de LSTM + Kalman nos resíduos).
    Em produção substitua o proxy por rede LSTM real (PyTorch/TensorFlow).
    """
    
    def __init__(self, config: Optional[ConfiguracaoModelo] = None):
        self.cfg = config or ConfiguracaoModelo()
        self.esta_ajustado = False
        self.media_pred = None
    
    def _criar_sequencias(self, dados: np.ndarray, lookback: int) -> Tuple[np.ndarray, np.ndarray]:
        X, y = [], []
        for i in range(lookback, len(dados)):
            X.append(dados[i - lookback:i])
            y.append(dados[i])
        return np.array(X), np.array(y)
    
    def estimar(self, retornos: np.ndarray) -> dict:
        lookback = self.cfg.janela_lookback
        vol = np.sqrt(np.convolve(retornos**2, np.ones(21)/21, mode="same"))
        features = np.column_stack([retornos, vol])
        X, y = self._criar_sequencias(features, lookback)
        
        self.media_pred = np.mean(y, axis=0)
        self.esta_ajustado = True
        
        return {
            "n_sequencias": len(X),
            "lookback": lookback,
            "nota": "Proxy de LSTM. Substitua por modelo real de deep learning."
        }
    
    def filtrar_latente(self, residuos: np.ndarray) -> dict:
        mats = MatrizesEspacoEstados(
            T=np.array([[1.0]]),
            Z=np.array([[1.0]]),
            R=np.array([[1.0]]),
            Q=np.array([[0.15]]),
            H=np.array([[1.0]])
        )
        ssm = ModeloEspacoEstados(mats)
        kf = FiltroKalman(ssm, a0=np.array([0.0]), P0=np.array([[1.0]]))
        return kf.filtrar(residuos.reshape(-1, 1))