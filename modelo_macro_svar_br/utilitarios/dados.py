"""Carregamento e transformação de dados."""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List

def carregar_mensal(caminho: str = None) -> Tuple[pd.DataFrame, List[str]]:
    base = Path(__file__).resolve().parents[1] / "dados"
    path = Path(caminho) if caminho else base / "series_mensal.csv"
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    nomes = list(df.columns)
    return df, nomes

def para_log(df: pd.DataFrame) -> pd.DataFrame:
    return np.log(df.clip(lower=1e-8))

def primeiras_diferencas(df: pd.DataFrame) -> pd.DataFrame:
    return df.diff().dropna()