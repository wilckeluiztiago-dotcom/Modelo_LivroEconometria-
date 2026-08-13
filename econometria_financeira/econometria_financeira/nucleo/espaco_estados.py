"""
Módulo 2/18 — Formulação de Espaço de Estados
Capítulo 1 do Tratado — Luiz Tiago Wilcke
"""

import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass

@dataclass
class MatrizesEspacoEstados:
    """Matrizes do sistema linear de espaço de estados."""
    T: np.ndarray          # Transição
    Z: np.ndarray          # Medida
    R: np.ndarray          # Seleção de ruído
    Q: np.ndarray          # Covariância dos choques de estado
    H: np.ndarray          # Covariância do erro de medida
    c: Optional[np.ndarray] = None  # intercepto transição
    d: Optional[np.ndarray] = None  # intercepto medida

class ModeloEspacoEstados:
    """
    Sistema dinâmico linear:
        α_t = T α_{t-1} + c + R η_t
        y_t = Z α_t + d + ε_t
    """
    
    def __init__(self, matrizes: MatrizesEspacoEstados):
        self.base = matrizes
        self.m = matrizes.T.shape[0]
        self.N = matrizes.Z.shape[0]
    
    def obter_matrizes(self, regime: Optional[int] = None) -> MatrizesEspacoEstados:
        return self.base
    
    def simular(self, n_obs: int, a0: np.ndarray, P0: np.ndarray,
                semente: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(semente)
        estados = np.zeros((n_obs, self.m))
        observacoes = np.zeros((n_obs, self.N))
        a = a0.copy().reshape(-1, 1)
        
        for t in range(n_obs):
            mat = self.obter_matrizes()
            eta = rng.multivariate_normal(np.zeros(mat.Q.shape[0]), mat.Q).reshape(-1, 1)
            a = mat.T @ a + (mat.c.reshape(-1, 1) if mat.c is not None else 0) + mat.R @ eta
            eps = rng.multivariate_normal(np.zeros(self.N), mat.H).reshape(-1, 1)
            y = mat.Z @ a + (mat.d.reshape(-1, 1) if mat.d is not None else 0) + eps
            estados[t] = a.flatten()
            observacoes[t] = y.flatten()
        return estados, observacoes