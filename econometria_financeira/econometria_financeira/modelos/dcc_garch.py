"""
Módulo 7/18 — Alternativa 2: DCC-GARCH
Capítulos 13 e 19 — Luiz Tiago Wilcke
"""

import numpy as np
from typing import Optional, Dict
from ..configuracao import ConfiguracaoModelo

class ModeloDCCGARCH:
    """
    Dynamic Conditional Correlation GARCH de Engle (2002).
    Etapa 1: GARCH univariado por ativo.
    Etapa 2: Correlação dinâmica.
    """
    
    def __init__(self, config: Optional[ConfiguracaoModelo] = None):
        self.cfg = config or ConfiguracaoModelo()
        self.parametros = None
        self.n_ativos = None
    
    def _variancia_garch(self, residuos: np.ndarray, omega: float, alpha: float, beta: float) -> np.ndarray:
        T = len(residuos)
        sigma2 = np.zeros(T)
        sigma2[0] = np.var(residuos)
        for t in range(1, T):
            sigma2[t] = omega + alpha * residuos[t-1]**2 + beta * sigma2[t-1]
            sigma2[t] = max(sigma2[t], 1e-10)
        return sigma2
    
    def _correlacao_dcc(self, residuos_padronizados: np.ndarray, a: float, b: float) -> np.ndarray:
        T, N = residuos_padronizados.shape
        Q_barra = np.cov(residuos_padronizados.T)
        Q = Q_barra.copy()
        R = np.zeros((T, N, N))
        
        for t in range(T):
            if t > 0:
                u = residuos_padronizados[t-1:t].T
                Q = (1 - a - b) * Q_barra + a * (u @ u.T) + b * Q
            diag_q = np.sqrt(np.maximum(np.diag(Q), 1e-10))
            R[t] = Q / np.outer(diag_q, diag_q)
            R[t] = (R[t] + R[t].T) / 2
            np.fill_diagonal(R[t], 1.0)
        return R
    
    def estimar(self, retornos: np.ndarray) -> dict:
        self.n_ativos = retornos.shape[1]
        T, N = retornos.shape
        
        omega = np.var(retornos, axis=0) * 0.05
        alpha = np.full(N, 0.07)
        beta = np.full(N, 0.90)
        
        residuos_pad = np.zeros_like(retornos)
        sigma2 = np.zeros_like(retornos)
        
        for i in range(N):
            sigma2[:, i] = self._variancia_garch(retornos[:, i], omega[i], alpha[i], beta[i])
            residuos_pad[:, i] = retornos[:, i] / np.sqrt(sigma2[:, i])
        
        a, b = self.cfg.dcc_a, self.cfg.dcc_b
        R = self._correlacao_dcc(residuos_pad, a, b)
        
        self.parametros = {
            "omega": omega, "alpha": alpha, "beta": beta,
            "dcc_a": a, "dcc_b": b,
            "sigma2": sigma2, "R": R, "residuos_padronizados": residuos_pad
        }
        
        loglik = 0.0
        for t in range(T):
            Dt = np.diag(np.sqrt(sigma2[t]))
            H = Dt @ R[t] @ Dt
            try:
                invH = np.linalg.inv(H)
                logdet = np.linalg.slogdet(H)[1]
                loglik += -0.5 * (N * np.log(2*np.pi) + logdet + float(retornos[t] @ invH @ retornos[t]))
            except Exception:
                pass
        
        return {"parametros": self.parametros, "loglik": loglik}
    
    def prever_covariancia(self, horizonte: int = 1) -> np.ndarray:
        if self.parametros is None:
            raise RuntimeError("Estime o modelo primeiro com .estimar()")
        ultima_R = self.parametros["R"][-1]
        ultima_sig = np.sqrt(self.parametros["sigma2"][-1])
        D = np.diag(ultima_sig)
        return D @ ultima_R @ D