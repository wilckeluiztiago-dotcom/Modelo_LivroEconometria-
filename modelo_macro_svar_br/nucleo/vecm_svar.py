"""
Capítulo 24 — VECM e SVAR (identificação de Cholesky)
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple, List
from statsmodels.tsa.vector_ar.vecm import VECM
from statsmodels.tsa.api import VAR

class ModeloVECM:
    """
    Vetor de Correção de Erros:

        Δy_t = α β' y_{t-1} + Σ_{i=1}^{p-1} Γ_i Δy_{t-i} + μ + ε_t

    onde β são os vetores de cointegração e α as velocidades de ajuste.
    """

    def __init__(self, rank: int = 1, lags: int = 2, deterministic: str = "co"):
        self.rank = rank
        self.lags = lags
        self.deterministic = deterministic  # 'n','co','ci','lo','li'
        self.modelo = None
        self.resultado = None

    def ajustar(self, dados: np.ndarray, nomes: Optional[List[str]] = None) -> Dict:
        self.nomes = nomes or [f"y{i}" for i in range(dados.shape[1])]
        self.modelo = VECM(
            dados,
            k_ar_diff=self.lags,
            coint_rank=self.rank,
            deterministic=self.deterministic,
        )
        self.resultado = self.modelo.fit()
        beta = np.asarray(self.resultado.beta)
        alpha = np.asarray(self.resultado.alpha)
        return {
            "alpha": alpha,
            "beta": beta,
            "nomes": self.nomes,
            "rank": self.rank,
            "lags": self.lags,
            "summary": str(self.resultado.summary()),
        }


class ModeloSVAR:
    """
    VAR em diferenças (ou níveis) + identificação recursiva (Cholesky).

    Forma reduzida:
        y_t = A_1 y_{t-1} + ... + A_p y_{t-p} + u_t
        u_t = B ε_t,  B triangular inferior (Cholesky de Σ_u)

    IRF estrutural: resposta a ε.
    """

    def __init__(self, lags: int = 2):
        self.lags = lags
        self.var = None
        self.resultado = None
        self.sigma = None
        self.B = None  # impacto contemporâneo Cholesky

    def ajustar(self, dados: np.ndarray, nomes: Optional[List[str]] = None) -> Dict:
        self.nomes = nomes or [f"y{i}" for i in range(dados.shape[1])]
        self.var = VAR(dados)
        self.resultado = self.var.fit(self.lags)
        self.sigma = np.asarray(self.resultado.sigma_u)
        # Cholesky: Σ = P P'
        self.B = np.linalg.cholesky(self.sigma)
        return {
            "aic": float(self.resultado.aic),
            "bic": float(self.resultado.bic),
            "sigma": self.sigma,
            "B_cholesky": self.B,
            "nomes": self.nomes,
            "lags": self.lags,
        }

    def irf(self, horizonte: int = 24) -> Dict:
        """Impulse Response Functions (ortogonalizadas via Cholesky)."""
        irf_res = self.resultado.irf(horizonte)
        # orth_irfs: (h+1, neqs, neqs)
        orth = np.asarray(irf_res.orth_irfs)
        return {
            "orth_irfs": orth,
            "horizonte": horizonte,
            "nomes": self.nomes,
        }

    def fevd(self, horizonte: int = 24) -> Dict:
        """Forecast Error Variance Decomposition."""
        fevd_res = self.resultado.fevd(horizonte)
        # fevd_res.decomp: list ou array
        decomp = np.asarray(fevd_res.decomp)
        return {"decomp": decomp, "horizonte": horizonte, "nomes": self.nomes}