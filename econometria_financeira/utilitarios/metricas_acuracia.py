"""
Módulo 17/18 — Métricas de Acurácia e Diagnóstico
"""

import numpy as np
from typing import Dict
from scipy.stats import norm

def erro_quadratico_medio(y_verdadeiro: np.ndarray, y_previsto: np.ndarray) -> float:
    return float(np.mean((y_verdadeiro - y_previsto)**2))

def erro_absoluto_medio(y_verdadeiro: np.ndarray, y_previsto: np.ndarray) -> float:
    return float(np.mean(np.abs(y_verdadeiro - y_previsto)))

def perda_quasi_verossimilhanca(var_realizada: np.ndarray, var_prevista: np.ndarray) -> float:
    razao = var_realizada / (var_prevista + 1e-12)
    return float(np.mean(razao - np.log(razao) - 1))

def teste_diebold_mariano(perda1: np.ndarray, perda2: np.ndarray) -> Dict:
    d = perda1 - perda2
    d_media = d.mean()
    d_ep = d.std(ddof=1) / np.sqrt(len(d))
    if d_ep == 0:
        return {"estatistica": 0.0, "pvalue": 1.0}
    estat = d_media / d_ep
    pvalor = 2 * (1 - norm.cdf(abs(estat)))
    return {"estatistica": float(estat), "pvalue": float(pvalor)}