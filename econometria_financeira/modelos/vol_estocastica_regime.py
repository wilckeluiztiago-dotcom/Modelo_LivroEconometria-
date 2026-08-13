"""
Módulo 6/18 — Alternativa 1: Volatilidade Estocástica com Mudança de Regime
Caps. 1, 5 e 13 — Luiz Tiago Wilcke
"""

import numpy as np
from typing import Dict, Optional
from ..nucleo.espaco_estados import ModeloEspacoEstados, MatrizesEspacoEstados
from ..nucleo.filtro_kalman import FiltroKalman
from ..nucleo.filtro_hamilton import FiltroHamilton
from ..configuracao import ConfiguracaoModelo, matriz_transicao_padrao

class VolatilidadeEstocasticaRegime:
    """
    Modelo MS-SV:
        h_t = μ(s_t) + φ(s_t) h_{t-1} + σ_η(s_t) η_t
        r_t = exp(h_t/2) ε_t
    Aproximação QML via Kalman + Hamilton.
    """
    
    def __init__(self, config: Optional[ConfiguracaoModelo] = None):
        self.cfg = config or ConfiguracaoModelo()
        self.K = self.cfg.n_regimes
        self.P = matriz_transicao_padrao(self.K)
        self.parametros = None
    
    def _construir_espaco_estados(self, regime: int, parametros: dict) -> ModeloEspacoEstados:
        mu = parametros["mu"][regime]
        phi = parametros["phi"][regime]
        sigma_eta = parametros["sigma_eta"][regime]
        
        T = np.array([[phi]])
        Z = np.array([[0.5]])
        R = np.array([[1.0]])
        Q = np.array([[sigma_eta**2]])
        H = np.array([[np.pi**2 / 8]])
        c = np.array([mu])
        
        mats = MatrizesEspacoEstados(T=T, Z=Z, R=R, Q=Q, H=H, c=c)
        return ModeloEspacoEstados(mats)
    
    def log_verossimilhanca(self, retornos: np.ndarray, parametros: dict) -> float:
        y = np.log(retornos**2 + 1e-8).reshape(-1, 1)
        T = len(retornos)
        densidades = np.zeros((T, self.K))
        
        for j in range(self.K):
            ssm = self._construir_espaco_estados(j, parametros)
            kf = FiltroKalman(ssm, a0=np.array([0.0]), P0=np.array([[1.0]]))
            res = kf.filtrar(y)
            for t in range(T):
                v = res["inovacoes"][t]
                F = res["F"][t]
                if np.ndim(F) == 0:
                    F = np.array([[F]])
                try:
                    invF = np.linalg.inv(F)
                    logdet = np.linalg.slogdet(F)[1]
                    dens = np.exp(-0.5 * (np.log(2*np.pi) + logdet + float(v.T @ invF @ v)))
                except Exception:
                    dens = 1e-300
                densidades[t, j] = max(float(dens), 1e-300)
        
        ham = FiltroHamilton(self.P)
        saida = ham.filtrar(densidades)
        return saida["loglik"]
    
    def estimar(self, retornos: np.ndarray, parametros_iniciais: Optional[dict] = None) -> dict:
        if parametros_iniciais is None:
            parametros_iniciais = {
                "mu": np.array([-0.8, 0.3]),
                "phi": np.array([0.92, 0.97]),
                "sigma_eta": np.array([0.18, 0.35])
            }
        self.parametros = parametros_iniciais
        ll = self.log_verossimilhanca(retornos, self.parametros)
        return {
            "parametros": self.parametros,
            "loglik": ll,
            "matriz_transicao": self.P
        }