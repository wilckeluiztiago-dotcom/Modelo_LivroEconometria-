"""
Módulo 12/18 — Visualizações (resumo textual + placeholders)
"""

import numpy as np
from typing import Dict

def resumir_resultados(resultados: Dict):
    print("\n=== Resumo dos Resultados ===")
    for chave, valor in resultados.items():
        if isinstance(valor, (int, float, str)):
            print(f"  {chave}: {valor}")
        elif isinstance(valor, np.ndarray) and valor.size < 15:
            print(f"  {chave}: {valor}")
        elif isinstance(valor, dict):
            print(f"  {chave}:")
            for k2, v2 in valor.items():
                print(f"      {k2}: {v2}")
        else:
            print(f"  {chave}: shape={getattr(valor, 'shape', type(valor))}")

def plotar_regimes(retornos, xi_filtrado, titulo="Regimes Detectados"):
    print(f"[Visualização] {titulo} — retornos {retornos.shape}, probs {xi_filtrado.shape}")

def plotar_volatilidade(vol_filtrada, vol_realizada=None):
    print(f"[Visualização] Vol filtrada média = {np.mean(vol_filtrada):.4f}")