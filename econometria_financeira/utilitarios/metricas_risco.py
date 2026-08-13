"""
Módulo 11/18 — Métricas de Risco (VaR, ES, Testes)
"""

import numpy as np
from typing import Dict, List
from scipy.stats import norm, chi2

def var_parametrico(mu: float, sigma: float, alpha: float = 0.05, horizonte: int = 1) -> float:
    return -(mu * horizonte + sigma * np.sqrt(horizonte) * norm.ppf(alpha))

def var_historico(retornos: np.ndarray, alpha: float = 0.05) -> float:
    return -np.percentile(retornos, alpha * 100)

def expected_shortfall(retornos: np.ndarray, alpha: float = 0.05) -> float:
    var = var_historico(retornos, alpha)
    cauda = retornos[retornos <= -var]
    return -cauda.mean() if len(cauda) > 0 else var

def teste_kupiec(hits: np.ndarray, alpha: float) -> Dict:
    n = len(hits)
    n_hits = hits.sum()
    p_hat = n_hits / n if n > 0 else 0
    if n_hits == 0 or n_hits == n:
        return {"LR": np.nan, "pvalue": np.nan, "taxa_hit": p_hat}
    LR = -2 * (n_hits * np.log(alpha / p_hat) + (n - n_hits) * np.log((1 - alpha) / (1 - p_hat)))
    pvalue = 1 - chi2.cdf(LR, 1)
    return {"LR": float(LR), "pvalue": float(pvalue), "taxa_hit": float(p_hat)}

def calcular_tabela_risco(retornos: np.ndarray, niveis: List[float] = [0.95, 0.99]) -> Dict:
    tabela = {}
    for cl in niveis:
        alpha = 1 - cl
        tabela[cl] = {
            "VaR_historico": var_historico(retornos, alpha),
            "ES": expected_shortfall(retornos, alpha),
            "VaR_parametrico": var_parametrico(retornos.mean(), retornos.std(), alpha)
        }
    return tabela