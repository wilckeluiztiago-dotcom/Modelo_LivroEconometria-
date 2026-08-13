"""
Econometria Financeira Avançada
Tratado de Econometria Avançada — Volume II
Autor: Luiz Tiago Wilcke

Pacote com 18 módulos, nomes e variáveis em português,
utilizando dados reais do mercado financeiro.
"""

__versao__ = "1.0.0"
__autor__ = "Luiz Tiago Wilcke"

from .nucleo.espaco_estados import ModeloEspacoEstados
from .nucleo.filtro_kalman import FiltroKalman
from .nucleo.filtro_hamilton import FiltroHamilton

__all__ = [
    "ModeloEspacoEstados",
    "FiltroKalman",
    "FiltroHamilton",
]