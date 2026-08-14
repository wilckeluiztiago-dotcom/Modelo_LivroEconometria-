"""
Capítulo 9 — Fatores Comuns e Redução de Dimensionalidade
PCA / componentes principais como fatores latentes (espírito CCE/Bai)
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Dict, Optional, Tuple

class ExtratorFatores:
    """
    Extrai fatores comuns de um painel/série multivariada via SVD/PCA.

    y_{it} ≈ λ_i' F_t + e_{it}

    Os fatores F_t são as primeiras componentes principais.
    """

    def __init__(self, n_fatores: int = 2):
        self.n_fatores = n_fatores
        self.fatores = None
        self.cargas = None
        self.variancia_explicada = None

    def ajustar(self, dados: np.ndarray) -> Dict:
        """
        dados: (T, N) — tipicamente residualizado ou em diferença/log-retorno
        """
        X = dados - dados.mean(axis=0, keepdims=True)
        # SVD: X = U S V'
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        k = min(self.n_fatores, X.shape[1])
        # Fatores = U * S (escala)
        self.fatores = U[:, :k] * S[:k]
        self.cargas = Vt[:k, :].T  # (N, k)
        var_total = (S ** 2).sum()
        self.variancia_explicada = (S[:k] ** 2) / var_total

        return {
            "fatores": self.fatores,
            "cargas": self.cargas,
            "variancia_explicada": self.variancia_explicada,
            "variancia_acumulada": float(self.variancia_explicada.sum()),
            "n_fatores": k,
        }