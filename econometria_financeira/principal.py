"""
Módulo 18/18 — Ponto de Entrada Principal
Autor: Luiz Tiago Wilcke
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from econometria_financeira.exemplos.executar_pipeline import main as executar_tudo
from econometria_financeira.exemplos.demo_kalman_livro import executar_exemplo_livro

def main():
    parser = argparse.ArgumentParser(
        description="Econometria Financeira Avançada — Luiz Tiago Wilcke"
    )
    parser.add_argument(
        "--modo",
        choices=["tudo", "kalman", "pipeline"],
        default="pipeline",
        help="Modo de execução"
    )
    args = parser.parse_args()
    
    if args.modo in ("tudo", "pipeline"):
        executar_tudo()
    if args.modo in ("tudo", "kalman"):
        executar_exemplo_livro()

if __name__ == "__main__":
    main()