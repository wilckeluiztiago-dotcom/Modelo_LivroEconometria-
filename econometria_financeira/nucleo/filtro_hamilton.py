"""
Módulo 4/18 — Filtro de Hamilton (Mudança de Regime Markov)
Capítulo 5 — Luiz Tiago Wilcke
"""

import numpy as np
from typing import Dict

class FiltroHamilton:
    """Filtro de Hamilton para modelos Markov-Switching."""
    
    def __init__(self, matriz_transicao: np.ndarray):
        self.P = np.asarray(matriz_transicao, dtype=float)
        self.K = self.P.shape[0]
        self.xi0 = self._distribuicao_estacionaria()
    
    def _distribuicao_estacionaria(self) -> np.ndarray:
        A = np.vstack([self.P.T - np.eye(self.K), np.ones(self.K)])
        b = np.zeros(self.K + 1)
        b[-1] = 1.0
        try:
            pi = np.linalg.lstsq(A, b, rcond=None)[0]
            return pi / pi.sum()
        except Exception:
            return np.ones(self.K) / self.K
    
    def filtrar(self, densidades_condicionais: np.ndarray) -> Dict:
        """
        densidades_condicionais: (T, K) com f(y_t | s_t = j)
        """
        T, K = densidades_condicionais.shape
        xi_filtrado = np.zeros((T, K))
        xi_predito = np.zeros((T, K))
        loglik = 0.0
        xi = self.xi0.copy()
        
        for t in range(T):
            xi_predito[t] = self.P.T @ xi
            conjunta = xi_predito[t] * densidades_condicionais[t]
            lik_t = conjunta.sum()
            if lik_t <= 0 or not np.isfinite(lik_t):
                lik_t = 1e-300
            xi = conjunta / lik_t
            xi_filtrado[t] = xi
            loglik += np.log(lik_t)
        
        return {
            "xi_filtrado": xi_filtrado,
            "xi_predito": xi_predito,
            "loglik": loglik,
            "xi0": self.xi0
        }
    
    def suavizar(self, filtrado: Dict) -> np.ndarray:
        """Suavização de Kim."""
        T = filtrado["xi_filtrado"].shape[0]
        xi_suave = np.zeros_like(filtrado["xi_filtrado"])
        xi_suave[-1] = filtrado["xi_filtrado"][-1]
        
        for t in range(T - 2, -1, -1):
            razao = np.divide(xi_suave[t + 1], filtrado["xi_predito"][t + 1] + 1e-300)
            xi_suave[t] = filtrado["xi_filtrado"][t] * (self.P @ razao)
            xi_suave[t] /= xi_suave[t].sum()
        return xi_suave