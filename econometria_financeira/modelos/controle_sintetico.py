"""
Módulo 10/18 — Alternativa 5: Controle Sintético + Matrix Completion
Caps. 2 e 33 — Luiz Tiago Wilcke
Aplicado a estudos de eventos financeiros.
"""

import numpy as np
from typing import Dict
from scipy.optimize import minimize

class ControleSinteticoFinanceiro:
    """Controle Sintético clássico de Abadie et al. + Matrix Completion."""
    
    def __init__(self, periodos_pre: int = 120):
        self.T0 = periodos_pre
        self.pesos = None
        self.idx_tratado = 0
    
    def estimar(self, Y: np.ndarray, idx_tratado: int = 0) -> dict:
        self.idx_tratado = idx_tratado
        N, T = Y.shape
        assert self.T0 < T
        
        y1 = Y[idx_tratado, :self.T0]
        Y0 = np.delete(Y[:, :self.T0], idx_tratado, axis=0)
        
        def perda(w):
            return np.sum((y1 - Y0.T @ w)**2)
        
        n_doadores = Y0.shape[0]
        restricao = {"type": "eq", "fun": lambda w: np.sum(w) - 1}
        limites = [(0, 1)] * n_doadores
        w0 = np.ones(n_doadores) / n_doadores
        
        res = minimize(perda, w0, method="SLSQP", bounds=limites, constraints=restricao)
        self.pesos = res.x
        
        Y0_full = np.delete(Y, idx_tratado, axis=0)
        sintetico = Y0_full.T @ self.pesos
        tratado = Y[idx_tratado]
        gap = tratado - sintetico
        
        return {
            "pesos": self.pesos,
            "sintetico": sintetico,
            "tratado": tratado,
            "gap": gap,
            "att_pos": float(np.mean(gap[self.T0:])),
            "rmse_pre": float(np.sqrt(np.mean(gap[:self.T0]**2)))
        }
    
    def completar_matriz(self, Y: np.ndarray, mascara: np.ndarray, posto: int = 3,
                         max_iter: int = 80, tol: float = 1e-5) -> np.ndarray:
        """Soft-Impute aproximado (norma nuclear)."""
        X = Y.copy()
        X[mascara == 0] = 0.0
        
        for _ in range(max_iter):
            U, S, Vt = np.linalg.svd(X, full_matrices=False)
            S_thresh = np.maximum(S - 0.1, 0)
            X_novo = (U[:, :posto] * S_thresh[:posto]) @ Vt[:posto, :]
            X_novo[mascara == 1] = Y[mascara == 1]
            if np.linalg.norm(X_novo - X) < tol:
                break
            X = X_novo
        return X