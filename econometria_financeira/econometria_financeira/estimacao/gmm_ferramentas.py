"""
Módulo 16/18 — Ferramentas GMM (Capítulo 4)
"""

import numpy as np
from typing import Callable, Dict, Optional
from scipy.optimize import minimize

def estimar_gmm(funcao_momentos: Callable, dados: np.ndarray,
                theta0: np.ndarray) -> Dict:
    """Estimador GMM de duas etapas."""
    def objetivo(theta, W):
        m = funcao_momentos(theta, dados)
        g = m.mean(axis=0)
        return float(g.T @ W @ g)
    
    q = funcao_momentos(theta0, dados).shape[1]
    W1 = np.eye(q)
    res1 = minimize(lambda th: objetivo(th, W1), theta0, method="BFGS")
    theta1 = res1.x
    
    m1 = funcao_momentos(theta1, dados)
    S = np.cov(m1.T) + 1e-8 * np.eye(q)
    try:
        W2 = np.linalg.inv(S)
    except Exception:
        W2 = np.eye(q)
    
    res2 = minimize(lambda th: objetivo(th, W2), theta1, method="BFGS")
    return {"theta": res2.x, "objetivo": res2.fun, "sucesso": res2.success}