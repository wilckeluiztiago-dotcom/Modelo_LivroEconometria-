"""
Capítulo 24 — Cointegração e Teorema de Representação de Granger
Teste de Johansen (traço e máximo autovalor)
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from statsmodels.tsa.api import VAR

def selecionar_lags(dados: np.ndarray, maxlags: int = 8, criterio: str = "aic") -> int:
    """Seleciona ordem do VAR em níveis pelo AIC/BIC."""
    modelo = VAR(dados)
    sel = modelo.select_order(maxlags=maxlags)
    if criterio.lower() == "bic":
        return int(sel.bic)
    return int(sel.aic)

class TesteJohansen:
    """
    Teste de cointegração de Johansen.

    Modelo:
        Δy_t = μ + Π y_{t-1} + Σ Γ_i Δy_{t-i} + ε_t
        Π = α β'

    Rank de cointegração r = posto(Π).
    """

    def __init__(self, det_order: int = 0, k_ar_diff: int = 1):
        """
        det_order: 0 = sem constante, -1 = sem determinísticos,
                   0 no statsmodels: constant inside coint relation (ver docs)
        """
        self.det_order = det_order
        self.k_ar_diff = k_ar_diff
        self.resultado = None

    def ajustar(self, dados: np.ndarray, nomes: Optional[list] = None) -> Dict:
        """
        dados: (T, N) em níveis (tipicamente log)
        """
        self.nomes = nomes or [f"y{i}" for i in range(dados.shape[1])]
        self.resultado = coint_johansen(dados, det_order=self.det_order, k_ar_diff=self.k_ar_diff)

        r = self.resultado
        n = dados.shape[1]
        # Estatísticas de traço e máximo autovalor
        # r.lr1 = trace, r.lr2 = max eig
        # r.cvt / r.cvm = valores críticos 90%, 95%, 99%
        tabela = []
        for i in range(n):
            tabela.append({
                "H0": f"r <= {i}",
                "trace": float(r.lr1[i]),
                "cv_95_trace": float(r.cvt[i, 1]),
                "max_eig": float(r.lr2[i]),
                "cv_95_max": float(r.cvm[i, 1]),
                "rejeita_trace_5pct": bool(r.lr1[i] > r.cvt[i, 1]),
                "rejeita_max_5pct": bool(r.lr2[i] > r.cvm[i, 1]),
            })

        # Rank sugerido: maior r tal que não se rejeita r<=r*
        rank_trace = 0
        for i, row in enumerate(tabela):
            if row["rejeita_trace_5pct"]:
                rank_trace = i + 1
            else:
                break
        rank_trace = min(rank_trace, n - 1)

        return {
            "tabela": tabela,
            "rank_sugerido_trace": rank_trace,
            "autovalores": r.eig.tolist(),
            "beta": r.evec[:, :max(rank_trace, 1)],  # vetores de cointegração
            "nomes": self.nomes,
        }

    def resumo(self, out: Dict) -> str:
        linhas = ["Teste de Johansen (traço e máximo autovalor)", "-" * 60]
        for row in out["tabela"]:
            linhas.append(
                f"{row['H0']}: trace={row['trace']:.2f} (cv95={row['cv_95_trace']:.2f}) "
                f"{'*' if row['rejeita_trace_5pct'] else ' '}"
                f" | maxeig={row['max_eig']:.2f} (cv95={row['cv_95_max']:.2f}) "
                f"{'*' if row['rejeita_max_5pct'] else ' '}"
            )
        linhas.append(f"Rank sugerido (traço, 5%): r = {out['rank_sugerido_trace']}")
        return "\n".join(linhas)