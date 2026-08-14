"""
Pipeline completo: Johansen → VECM → SVAR → Fatores → IRF/FEVD
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict

from ..configuracao import ConfiguracaoMacro, CONFIG
from ..utilitarios.dados import carregar_mensal, para_log, primeiras_diferencas
from ..nucleo.cointegracao import TesteJohansen, selecionar_lags
from ..nucleo.vecm_svar import ModeloVECM, ModeloSVAR
from ..nucleo.fatores import ExtratorFatores

class PipelineMacro:
    def __init__(self, config: ConfiguracaoMacro = None):
        self.cfg = config or CONFIG
        self.resultados = {}

    def executar(self) -> Dict:
        print("=" * 65)
        print("PIPELINE MACRO AVANÇADO — COINTEGRAÇÃO / VECM / SVAR / FATORES")
        print("Autor: Luiz Tiago Wilcke | Caps. 1, 9 e 24 do Tratado Vol. II")
        print("=" * 65)

        df, nomes = carregar_mensal()
        # Filtrar colunas da config se existirem
        cols = [c for c in self.cfg.series if c in df.columns]
        if not cols:
            cols = list(df.columns)
        df = df[cols].dropna()
        nomes = cols
        print(f"Séries: {nomes}")
        print(f"Período: {df.index.min().date()} → {df.index.max().date()} | T={len(df)}")

        log_df = para_log(df)
        y_niveis = log_df.values
        dy = primeiras_diferencas(log_df).values
        nomes_dy = nomes

        # Lags
        lags = self.cfg.lags_escolhido or selecionar_lags(y_niveis, maxlags=self.cfg.lags_max)
        lags = max(1, min(lags, 6))
        print(f"Lags selecionados (AIC): {lags}")

        # Johansen
        print("\n[1] Teste de Johansen...")
        joh = TesteJohansen(det_order=0, k_ar_diff=lags)
        out_j = joh.ajustar(y_niveis, nomes=nomes)
        print(joh.resumo(out_j))
        rank = max(1, out_j["rank_sugerido_trace"])
        self.resultados["johansen"] = out_j

        # VECM
        print(f"\n[2] VECM (rank={rank}, lags_diff={lags})...")
        vecm = ModeloVECM(rank=rank, lags=lags, deterministic="co")
        out_v = vecm.ajustar(y_niveis, nomes=nomes)
        print(f"  alpha shape: {out_v['alpha'].shape} | beta shape: {out_v['beta'].shape}")
        self.resultados["vecm"] = out_v

        # SVAR em diferenças (estacionário)
        print(f"\n[3] SVAR/VAR em diferenças (lags={lags})...")
        svar = ModeloSVAR(lags=lags)
        out_s = svar.ajustar(dy, nomes=nomes_dy)
        print(f"  AIC={out_s['aic']:.2f} | BIC={out_s['bic']:.2f}")
        irf = svar.irf(self.cfg.horizonte_irf)
        fevd = svar.fevd(self.cfg.horizonte_irf)
        self.resultados["svar"] = out_s
        self.resultados["irf"] = irf
        self.resultados["fevd"] = fevd

        # Fatores comuns nos retornos/diffs
        print(f"\n[4] Fatores comuns (PCA, k={self.cfg.n_fatores})...")
        fat = ExtratorFatores(n_fatores=self.cfg.n_fatores)
        out_f = fat.ajustar(dy)
        print(f"  Variância acumulada: {out_f['variancia_acumulada']*100:.1f}%")
        print(f"  Var. por fator: {np.round(out_f['variancia_explicada']*100, 1)}")
        self.resultados["fatores"] = out_f
        self.resultados["nomes"] = nomes
        self.resultados["datas"] = df.index
        self.resultados["log_df"] = log_df
        self.resultados["dy"] = dy
        self.resultados["lags"] = lags
        self.resultados["rank"] = rank

        print("\nPipeline concluído.")
        return self.resultados