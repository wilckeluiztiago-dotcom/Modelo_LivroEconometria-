"""
Módulo 13/18 — Pipeline Unificado com Dados Reais
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Dict, Optional
from ..configuracao import ConfiguracaoModelo
from ..utilitarios.dados_reais import carregar_retornos_reais, dividir_treino_teste
from ..utilitarios.metricas_risco import calcular_tabela_risco
from ..modelos.vol_estocastica_regime import VolatilidadeEstocasticaRegime
from ..modelos.dcc_garch import ModeloDCCGARCH
from ..modelos.hibrido_lstm_kalman import HibridoLSTMKalman
from ..modelos.filtro_particulas_sv import FiltroParticulasSV
from ..modelos.controle_sintetico import ControleSinteticoFinanceiro

class PipelineEstimacao:
    """Executa as 5 alternativas avançadas com dados reais do mercado."""
    
    def __init__(self, config: Optional[ConfiguracaoModelo] = None):
        self.cfg = config or ConfiguracaoModelo()
        self.resultados = {}
    
    def executar_tudo(self, usar_dados_reais: bool = True) -> Dict:
        print("=" * 65)
        print("PIPELINE DE MODELOS AVANÇADOS — DADOS REAIS DO MERCADO")
        print("Autor: Luiz Tiago Wilcke | Tratado de Econometria Avançada Vol. II")
        print("=" * 65)
        
        if usar_dados_reais:
            try:
                retornos, datas, nomes = carregar_retornos_reais(
                    ativos=self.cfg.ativos,
                    data_inicio=self.cfg.data_inicio
                )
                print(f"Ativos carregados: {nomes}")
            except Exception as e:
                print(f"Falha ao baixar dados reais ({e}). Usando sintéticos de fallback.")
                rng = np.random.default_rng(self.cfg.semente_aleatoria)
                retornos = rng.normal(0, 0.012, size=(1500, 4))
                nomes = ["Ativo1", "Ativo2", "Ativo3", "Ativo4"]
        else:
            rng = np.random.default_rng(self.cfg.semente_aleatoria)
            retornos = rng.normal(0, 0.012, size=(1500, 4))
            nomes = ["Ativo1", "Ativo2", "Ativo3", "Ativo4"]
        
        treino, teste = dividir_treino_teste(retornos, proporcao_teste=0.20)
        print(f"Treino: {treino.shape[0]} obs | Teste: {teste.shape[0]} obs")
        
        # 1. MS-SV
        print("\n[1/5] Volatilidade Estocástica com Mudança de Regime (Kalman + Hamilton)")
        ms = VolatilidadeEstocasticaRegime(self.cfg)
        res1 = ms.estimar(treino[:, 0])
        self.resultados["ms_sv"] = res1
        print(f"  Log-verossimilhança: {res1['loglik']:.2f}")
        
        # 2. DCC-GARCH
        print("\n[2/5] DCC-GARCH Multivariado")
        dcc = ModeloDCCGARCH(self.cfg)
        res2 = dcc.estimar(treino)
        self.resultados["dcc_garch"] = {"loglik": res2["loglik"]}
        print(f"  Log-verossimilhança: {res2['loglik']:.2f}")
        if res2["parametros"]["R"].shape[0] > 0:
            print(f"  Correlação média (0,1): {np.mean(res2['parametros']['R'][:,0,1]):.3f}")
        
        # 3. Híbrido
        print("\n[3/5] Híbrido LSTM + Kalman")
        hib = HibridoLSTMKalman(self.cfg)
        res3 = hib.estimar(treino[:, 0])
        self.resultados["hibrido"] = res3
        print(f"  Sequências: {res3['n_sequencias']}")
        
        # 4. Particle Filter
        print("\n[4/5] Filtro de Partículas (SV Não-Linear)")
        pf = FiltroParticulasSV(self.cfg)
        res4 = pf.filtrar(treino[:, 0])
        self.resultados["particulas"] = {
            "vol_media": float(np.mean(res4["vol_filtrada"])),
            "ess_medio": float(np.mean(res4["tamanho_efetivo"]))
        }
        print(f"  Volatilidade filtrada média: {self.resultados['particulas']['vol_media']:.4f}")
        print(f"  Tamanho efetivo médio (ESS): {self.resultados['particulas']['ess_medio']:.1f}")
        
        # 5. Controle Sintético (simulação de evento sobre o primeiro ativo)
        print("\n[5/5] Controle Sintético Financeiro (estudo de evento simulado)")
        N, T = min(8, retornos.shape[1] + 4), min(300, retornos.shape[0])
        Y = np.cumsum(np.random.randn(N, T) * 0.015, axis=1)
        Y[0, int(T*0.6):] += 0.12  # choque artificial
        sc = ControleSinteticoFinanceiro(periodos_pre=int(T*0.6))
        res5 = sc.estimar(Y, idx_tratado=0)
        self.resultados["controle_sintetico"] = {
            "att_pos": res5["att_pos"],
            "rmse_pre": res5["rmse_pre"]
        }
        print(f"  ATT pós-tratamento: {res5['att_pos']:.4f}")
        print(f"  RMSE pré-tratamento: {res5['rmse_pre']:.4f}")
        
        # Risco na amostra de teste
        print("\n[Risco — amostra de teste do primeiro ativo]")
        risco = calcular_tabela_risco(teste[:, 0], self.cfg.niveis_confianca)
        self.resultados["risco_teste"] = risco
        for cl, m in risco.items():
            print(f"  {cl*100:.0f}% → VaR histórico={m['VaR_historico']:.4f} | ES={m['ES']:.4f}")
        
        print("\n" + "=" * 65)
        print("Pipeline concluído com sucesso.")
        return self.resultados