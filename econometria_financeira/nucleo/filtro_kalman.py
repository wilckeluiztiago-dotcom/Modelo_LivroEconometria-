"""
Módulo 3/18 — Filtro de Kalman e Suavizador RTS
Capítulo 1 (Equações 1.5–1.13 e 1.24) — Luiz Tiago Wilcke
"""

import numpy as np
from typing import Dict
from .espaco_estados import ModeloEspacoEstados

class FiltroKalman:
    """Filtro de Kalman linear gaussiano com forma de Joseph."""
    
    def __init__(self, modelo: ModeloEspacoEstados, a0: np.ndarray, P0: np.ndarray,
                 usar_joseph: bool = True):
        self.modelo = modelo
        self.a0 = np.asarray(a0, dtype=float).reshape(-1, 1)
        self.P0 = np.asarray(P0, dtype=float)
        self.usar_joseph = usar_joseph
        self.m = modelo.m
    
    def filtrar(self, y: np.ndarray) -> Dict:
        n_obs = y.shape[0]
        N = self.modelo.N
        
        a_filtrado = np.zeros((n_obs, self.m))
        P_filtrado = np.zeros((n_obs, self.m, self.m))
        a_predito = np.zeros((n_obs, self.m))
        P_predito = np.zeros((n_obs, self.m, self.m))
        inovacoes = np.zeros((n_obs, N))
        F_t_lista = np.zeros((n_obs, N, N))
        loglik = 0.0
        
        a = self.a0.copy()
        P = self.P0.copy()
        
        for t in range(n_obs):
            mat = self.modelo.obter_matrizes()
            
            # Predição
            a_ttm1 = mat.T @ a + (mat.c.reshape(-1, 1) if mat.c is not None else 0)
            P_ttm1 = mat.T @ P @ mat.T.T + mat.R @ mat.Q @ mat.R.T
            
            a_predito[t] = a_ttm1.flatten()
            P_predito[t] = P_ttm1
            
            y_t = y[t].reshape(-1, 1)
            if np.any(np.isnan(y_t)):
                a, P = a_ttm1, P_ttm1
            else:
                y_hat = mat.Z @ a_ttm1 + (mat.d.reshape(-1, 1) if mat.d is not None else 0)
                v_t = y_t - y_hat
                F_t = mat.Z @ P_ttm1 @ mat.Z.T + mat.H
                
                try:
                    K_t = np.linalg.solve(F_t.T, (P_ttm1 @ mat.Z.T).T).T
                except np.linalg.LinAlgError:
                    K_t = P_ttm1 @ mat.Z.T @ np.linalg.pinv(F_t)
                
                a = a_ttm1 + K_t @ v_t
                
                if self.usar_joseph:
                    I_KZ = np.eye(self.m) - K_t @ mat.Z
                    P = I_KZ @ P_ttm1 @ I_KZ.T + K_t @ mat.H @ K_t.T
                else:
                    P = P_ttm1 - K_t @ mat.Z @ P_ttm1
                
                sinal, logdet = np.linalg.slogdet(F_t)
                quad = float(np.asarray(v_t.T @ np.linalg.solve(F_t, v_t)).squeeze())
                loglik += -0.5 * (N * np.log(2 * np.pi) + logdet + quad)
                
                inovacoes[t] = v_t.flatten()
                F_t_lista[t] = F_t
            
            a_filtrado[t] = a.flatten()
            P_filtrado[t] = P
        
        return {
            "a_filtrado": a_filtrado,
            "P_filtrado": P_filtrado,
            "a_predito": a_predito,
            "P_predito": P_predito,
            "inovacoes": inovacoes,
            "F": F_t_lista,
            "loglik": loglik
        }
    
    def suavizar(self, filtrado: Dict) -> Dict:
        """Suavizador Rauch-Tung-Striebel (RTS)."""
        n_obs = filtrado["a_filtrado"].shape[0]
        a_suave = filtrado["a_filtrado"].copy()
        P_suave = filtrado["P_filtrado"].copy()
        
        for t in range(n_obs - 2, -1, -1):
            mat = self.modelo.obter_matrizes()
            P_ttm1 = filtrado["P_predito"][t + 1]
            try:
                J = filtrado["P_filtrado"][t] @ mat.T.T @ np.linalg.inv(P_ttm1)
            except np.linalg.LinAlgError:
                J = filtrado["P_filtrado"][t] @ mat.T.T @ np.linalg.pinv(P_ttm1)
            
            a_suave[t] = filtrado["a_filtrado"][t] + J @ (a_suave[t + 1] - filtrado["a_predito"][t + 1])
            P_suave[t] = filtrado["P_filtrado"][t] + J @ (P_suave[t + 1] - P_ttm1) @ J.T
        
        return {"a_suavizado": a_suave, "P_suavizado": P_suave}