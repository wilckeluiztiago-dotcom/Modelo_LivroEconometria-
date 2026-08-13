"""
Módulo 14/18 — Demo do Exemplo Numérico do Capítulo 1 (Livro)
"""

import numpy as np
from ..nucleo.espaco_estados import ModeloEspacoEstados, MatrizesEspacoEstados
from ..nucleo.filtro_kalman import FiltroKalman

def executar_exemplo_livro():
    print("\n=== Exemplo Numérico do Livro (Cap. 1) — Local Level ===")
    print("H=2.0, Q=1.0, a0=10.0, P0=4.0, y1=12.0")
    
    mats = MatrizesEspacoEstados(
        T=np.array([[1.0]]),
        Z=np.array([[1.0]]),
        R=np.array([[1.0]]),
        Q=np.array([[1.0]]),
        H=np.array([[2.0]])
    )
    ssm = ModeloEspacoEstados(mats)
    kf = FiltroKalman(ssm, a0=np.array([10.0]), P0=np.array([[4.0]]), usar_joseph=True)
    
    y = np.array([[12.0]])
    res = kf.filtrar(y)
    
    a1 = res["a_filtrado"][0, 0]
    P1 = res["P_filtrado"][0, 0, 0]
    
    print(f"a1 filtrado  = {a1:.4f}  (livro ≈ 11.4286)")
    print(f"P1 filtrado  = {P1:.4f}  (livro ≈ 1.4286)")
    return a1, P1

if __name__ == "__main__":
    executar_exemplo_livro()