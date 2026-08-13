"""
Módulo 8/18 — Alternativa 4: Filtro de Partículas para SV Não-Linear
Caps. 13 e 41 — Luiz Tiago Wilcke
"""

import numpy as np
from typing import Optional, Dict
from ..configuracao import ConfiguracaoModelo

class FiltroParticulasSV:
    """
    Filtro de Partículas (SIR) para o modelo clássico de Volatilidade Estocástica.
    """
    
    def __init__(self, config: Optional[ConfiguracaoModelo] = None):
        self.cfg = config or ConfiguracaoModelo()
        self.n_particulas = self.cfg.n_particulas
        self.parametros = {"mu": -0.6, "phi": 0.95, "sigma_eta": 0.22}
    
    def _transicao(self, h_anterior: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        mu = self.parametros["mu"]
        phi = self.parametros["phi"]
        sig = self.parametros["sigma_eta"]
        return mu + phi * h_anterior + sig * rng.normal(size=len(h_anterior))
    
    def _verossimilhanca(self, r_t: float, h_t: np.ndarray) -> np.ndarray:
        sigma = np.exp(h_t / 2.0)
        return (1.0 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * (r_t / sigma)**2)
    
    def filtrar(self, retornos: np.ndarray, semente: Optional[int] = None) -> dict:
        rng = np.random.default_rng(semente or self.cfg.semente_aleatoria)
        T = len(retornos)
        N = self.n_particulas
        
        h = rng.normal(0, 1, size=N)
        pesos = np.ones(N) / N
        
        h_filtrado = np.zeros(T)
        particulas = np.zeros((T, N))
        tamanho_efetivo = np.zeros(T)
        
        for t in range(T):
            h = self._transicao(h, rng)
            lik = self._verossimilhanca(retornos[t], h)
            pesos *= lik
            soma = pesos.sum()
            if soma <= 0 or not np.isfinite(soma):
                pesos = np.ones(N) / N
            else:
                pesos /= soma
            
            tamanho_efetivo[t] = 1.0 / np.sum(pesos**2)
            
            if tamanho_efetivo[t] < N / 2:
                indices = rng.choice(N, size=N, p=pesos)
                h = h[indices]
                pesos = np.ones(N) / N
            
            h_filtrado[t] = np.average(h, weights=pesos)
            particulas[t] = h
        
        return {
            "h_filtrado": h_filtrado,
            "vol_filtrada": np.exp(h_filtrado / 2),
            "particulas": particulas,
            "tamanho_efetivo": tamanho_efetivo,
            "parametros": self.parametros
        }
    
    def definir_parametros(self, mu: float, phi: float, sigma_eta: float):
        self.parametros = {"mu": mu, "phi": phi, "sigma_eta": sigma_eta}