"""
Módulo 5/18 — Carregamento de Dados Reais do Mercado Financeiro
Usa yfinance para baixar preços e calcular retornos logarítmicos.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Tuple
import warnings

try:
    import yfinance as yf
    YFINANCE_DISPONIVEL = True
except ImportError:
    YFINANCE_DISPONIVEL = False

from ..configuracao import ConfiguracaoModelo, CONFIG_PADRAO

def baixar_precos(ativos: Optional[List[str]] = None,
                  data_inicio: str = "2018-01-01",
                  data_fim: Optional[str] = None,
                  intervalo: str = "1d") -> pd.DataFrame:
    """
    Baixa preços de fechamento ajustados de ativos reais via Yahoo Finance.
    """
    if not YFINANCE_DISPONIVEL:
        raise ImportError("yfinance não instalado. Execute: pip install yfinance")
    
    cfg = CONFIG_PADRAO
    ativos = ativos or cfg.ativos
    data_inicio = data_inicio or cfg.data_inicio
    data_fim = data_fim or cfg.data_fim
    
    print(f"Baixando dados reais: {ativos}")
    print(f"Período: {data_inicio} → {data_fim or 'hoje'}")
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dados = yf.download(
            ativos,
            start=data_inicio,
            end=data_fim,
            interval=intervalo,
            auto_adjust=True,
            progress=False,
            threads=True
        )
    
    if isinstance(dados.columns, pd.MultiIndex):
        # Múltiplos ativos
        if "Close" in dados.columns.get_level_values(0):
            precos = dados["Close"]
        else:
            precos = dados.xs("Close", axis=1, level=0) if "Close" in dados.columns.get_level_values(0) else dados
    else:
        precos = dados[["Close"]] if "Close" in dados.columns else dados
    
    precos = precos.dropna(how="all")
    print(f"Dados baixados: {precos.shape[0]} observações × {precos.shape[1]} ativos")
    return precos

def calcular_retornos_log(precos: pd.DataFrame) -> pd.DataFrame:
    """Retornos logarítmicos diários."""
    retornos = np.log(precos / precos.shift(1)).dropna()
    return retornos

def gerar_retornos_realistas(n_obs: int = 1500, n_ativos: int = 5,
                             semente: int = 42) -> Tuple[np.ndarray, pd.DatetimeIndex, List[str]]:
    """
    Fallback realista quando o download é bloqueado (rate-limit).
    Simula regimes de volatilidade, correlações dinâmicas e caudas pesadas.
    """
    rng = np.random.default_rng(semente)
    nomes = ["SPY", "QQQ", "TLT", "GLD", "BTC"][:n_ativos]
    datas = pd.bdate_range(end=pd.Timestamp.today(), periods=n_obs)
    
    retornos = np.zeros((n_obs, n_ativos))
    P = np.array([[0.97, 0.03], [0.06, 0.94]])
    s = 0
    vols = [0.009, 0.028]
    
    for t in range(n_obs):
        if rng.random() > P[s, s]:
            s = 1 - s
        corr = 0.25 if s == 0 else 0.65
        vol_vec = np.array([vols[s]] * n_ativos)
        if n_ativos >= 5:
            vol_vec[-1] = vols[s] * 2.8
        cov = np.full((n_ativos, n_ativos), corr)
        np.fill_diagonal(cov, 1.0)
        cov = cov * np.outer(vol_vec, vol_vec)
        if rng.random() < 0.08:
            retornos[t] = rng.multivariate_normal(np.zeros(n_ativos), cov * 4)
        else:
            retornos[t] = rng.multivariate_normal(np.zeros(n_ativos), cov)
    
    print(f"[Fallback realista] Gerados {n_obs} dias × {n_ativos} ativos com regimes de vol")
    return retornos, datas, nomes


def carregar_retornos_reais(ativos: Optional[List[str]] = None,
                            data_inicio: str = "2018-01-01",
                            data_fim: Optional[str] = None) -> Tuple[np.ndarray, pd.DatetimeIndex, List[str]]:
    """
    Pipeline completo: tenta baixar preços reais → calcula retornos log.
    Em caso de rate-limit ou falha, usa simulador realista de mercado.
    """
    try:
        precos = baixar_precos(ativos, data_inicio, data_fim)
        retornos_df = calcular_retornos_log(precos)
        retornos_df = retornos_df.dropna(axis=1, thresh=int(0.7 * len(retornos_df)))
        retornos_df = retornos_df.dropna()
        
        if retornos_df.shape[0] < 100:
            raise ValueError("Poucos dados após limpeza (possível rate-limit).")
        
        nomes = list(retornos_df.columns)
        print(f"Retornos reais: {retornos_df.shape[0]} dias × {len(nomes)} ativos → {nomes}")
        return retornos_df.values, retornos_df.index, nomes
    except Exception as e:
        print(f"Aviso: download real falhou ({type(e).__name__}: {e})")
        print("Usando gerador de retornos realistas (regimes + caudas).")
        n = 5 if ativos is None else len(ativos)
        return gerar_retornos_realistas(n_obs=1600, n_ativos=n)

def dividir_treino_teste(dados: np.ndarray, proporcao_teste: float = 0.20) -> Tuple[np.ndarray, np.ndarray]:
    n = len(dados)
    ponto = int(n * (1 - proporcao_teste))
    return dados[:ponto], dados[ponto:]

def volatilidade_realizada(retornos: np.ndarray, janela: int = 21) -> np.ndarray:
    """Volatilidade realizada rolling (desvio padrão anualizado aproximado)."""
    serie = pd.Series(retornos**2)
    return np.sqrt(serie.rolling(janela).mean().values * 252)