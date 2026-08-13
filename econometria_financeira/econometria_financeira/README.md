# Econometria Financeira Avançada

**Tratado de Econometria Avançada — Volume II**  
**Autor: Luiz Tiago Wilcke**

Pacote Python modular com **modelos estatísticos avançados aplicados ao mercado financeiro**, implementados com nomes, variáveis e documentação em **português**.

Baseado nos Capítulos 1, 2, 5, 13, 19, 20, 33, 37, 40 e 41 do livro.

---

## 1. O que este pacote faz?

Implementa e compara **cinco alternativas avançadas** de modelagem financeira:

| # | Modelo | Capítulos do Livro | Objetivo |
|---|--------|--------------------|----------|
| 1 | **Volatilidade Estocástica com Mudança de Regime (MS-SV)** | 1, 5, 13 | Capturar volatilidade latente + regimes de alta/baixa volatilidade via Kalman + Hamilton |
| 2 | **DCC-GARCH Multivariado** | 13, 19 | Modelar volatilidades individuais e correlações dinâmicas entre ativos |
| 3 | **Híbrido LSTM + Kalman** | 1, 20, 37 | Combinar memória de longo prazo (deep learning) com filtragem ótima de estados |
| 4 | **Filtro de Partículas (SV Não-Linear)** | 13, 41 | Estimação não-linear de volatilidade estocástica sem aproximação linear |
| 5 | **Controle Sintético + Matrix Completion** | 2, 33 | Estudos de eventos financeiros (impacto de políticas, crises, listagens etc.) |

Além disso, contém:
- Filtro de Kalman completo (incluindo forma de Joseph e suavizador RTS)
- Filtro de Hamilton para regimes de Markov
- Métricas de risco (VaR, Expected Shortfall, teste de Kupiec)
- Ferramentas GMM
- Carregamento de **dados reais** via Yahoo Finance (com fallback realista)

---

## 2. Estrutura de Pastas

```
econometria_financeira/
│
├── README.md                    ← este arquivo
├── requirements.txt             ← dependências
├── principal.py                 ← ponto de entrada principal
├── configuracao.py              ← hiperparâmetros e configurações
├── __init__.py
│
├── nucleo/                      ← componentes fundamentais (Cap. 1 e 5)
│   ├── espaco_estados.py        ← formulação teórica de espaço de estados
│   ├── filtro_kalman.py         ← Filtro de Kalman + Suavizador RTS
│   └── filtro_hamilton.py       ← Filtro de Hamilton (regimes Markov)
│
├── modelos/                     ← as 5 alternativas avançadas
│   ├── vol_estocastica_regime.py
│   ├── dcc_garch.py
│   ├── hibrido_lstm_kalman.py
│   ├── filtro_particulas_sv.py
│   └── controle_sintetico.py
│
├── utilitarios/
│   ├── dados_reais.py           ← download yfinance + gerador realista
│   ├── metricas_risco.py        ← VaR, ES, Kupiec
│   ├── metricas_acuracia.py     ← MSE, QL-loss, Diebold-Mariano
│   └── visualizacao.py
│
├── estimacao/
│   ├── pipeline.py              ← executa as 5 alternativas de uma vez
│   └── gmm_ferramentas.py       ← estimador GMM de duas etapas
│
└── exemplos/
    ├── executar_pipeline.py     ← script principal de demonstração
    └── demo_kalman_livro.py     ← reproduz o exemplo numérico do Cap. 1
```

---

## 3. Equações dos Modelos

Todas as equações abaixo são renderizadas em LaTeX e aparecem corretamente no GitHub.

### 3.1 Espaço de Estados (Capítulo 1)

**Equação de Transição (estado latente)**

$$
\boldsymbol{\alpha}_t = \mathbf{T}_t \boldsymbol{\alpha}_{t-1} + \mathbf{c}_t + \mathbf{R}_t \boldsymbol{\eta}_t, \qquad \boldsymbol{\eta}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{Q}_t)
$$

**Equação de Medida (observação)**

$$
\mathbf{y}_t = \mathbf{Z}_t \boldsymbol{\alpha}_t + \mathbf{d}_t + \boldsymbol{\varepsilon}_t, \qquad \boldsymbol{\varepsilon}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{H}_t)
$$

**Ortogonalidade dos erros**

$$
\text{Cov}(\boldsymbol{\eta}_t, \boldsymbol{\varepsilon}_s) = \mathbf{0}, \quad \forall\, t,s
$$

---

### 3.2 Filtro de Kalman — Predição (a priori)

$$
\mathbf{a}_{t|t-1} = \mathbf{T}_t \mathbf{a}_{t-1}
$$

$$
\mathbf{P}_{t|t-1} = \mathbf{T}_t \mathbf{P}_{t-1} \mathbf{T}_t^\top + \mathbf{R}_t \mathbf{Q}_t \mathbf{R}_t^\top
$$

$$
\hat{\mathbf{y}}_{t|t-1} = \mathbf{Z}_t \mathbf{a}_{t|t-1} + \mathbf{d}_t
$$

---

### 3.3 Filtro de Kalman — Atualização (a posteriori)

**Inovação e sua variância**

$$
\mathbf{v}_t = \mathbf{y}_t - \hat{\mathbf{y}}_{t|t-1}
$$

$$
\mathbf{F}_t = \mathbf{Z}_t \mathbf{P}_{t|t-1} \mathbf{Z}_t^\top + \mathbf{H}_t
$$

**Ganho de Kalman**

$$
\mathbf{K}_t = \mathbf{P}_{t|t-1} \mathbf{Z}_t^\top \mathbf{F}_t^{-1}
$$

**Atualização do estado e da covariância**

$$
\mathbf{a}_t = \mathbf{a}_{t|t-1} + \mathbf{K}_t \mathbf{v}_t
$$

$$
\mathbf{P}_t = \mathbf{P}_{t|t-1} - \mathbf{K}_t \mathbf{Z}_t \mathbf{P}_{t|t-1}
$$

**Forma de Joseph (numericamente estável)**

$$
\mathbf{P}_t = (\mathbf{I} - \mathbf{K}_t \mathbf{Z}_t)\mathbf{P}_{t|t-1}(\mathbf{I} - \mathbf{K}_t \mathbf{Z}_t)^\top + \mathbf{K}_t \mathbf{H}_t \mathbf{K}_t^\top
$$

---

### 3.4 Suavizador de Rauch-Tung-Striebel (RTS)

$$
\mathbf{s}_t = \mathbf{a}_t + \mathbf{J}_t \bigl(\mathbf{s}_{t+1} - \mathbf{a}_{t+1|t}\bigr)
$$

onde o ganho de suavização é

$$
\mathbf{J}_t = \mathbf{P}_t \mathbf{T}_{t+1}^\top \mathbf{P}_{t+1|t}^{-1}
$$

---

### 3.5 Modelo de Nível Local (exemplo do livro)

$$
y_t = \alpha_t + \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, H)
$$

$$
\alpha_t = \alpha_{t-1} + \eta_t, \qquad \eta_t \sim \mathcal{N}(0, Q)
$$

Com $H = 2$, $Q = 1$, $a_0 = 10$, $P_0 = 4$ e $y_1 = 12$, o filtro produz:

$$
a_1 = 11{,}4286, \qquad P_1 = 1{,}4286
$$

---

### 3.6 Filtro de Hamilton — Mudança de Regime de Markov (Capítulo 5)

**Matriz de transição**

$$
p_{ij} = \Pr(s_t = j \mid s_{t-1} = i), \qquad \sum_j p_{ij} = 1
$$

**Predição das probabilidades de regime**

$$
\boldsymbol{\xi}_{t|t-1} = \mathbf{P}^\top \boldsymbol{\xi}_{t-1|t-1}
$$

**Atualização (Bayes)**

$$
\boldsymbol{\xi}_{t|t} = \frac{\boldsymbol{\xi}_{t|t-1} \odot \boldsymbol{\eta}_t}{\mathbf{1}^\top (\boldsymbol{\xi}_{t|t-1} \odot \boldsymbol{\eta}_t)}
$$

onde $\boldsymbol{\eta}_t$ contém as densidades condicionais $f(y_t \mid s_t = j, \mathcal{Y}_{t-1})$.

---

### 3.7 Volatilidade Estocástica com Mudança de Regime (MS-SV)

**Equação de estado (log-volatilidade)**

$$
h_t = \mu(s_t) + \phi(s_t)\, h_{t-1} + \sigma_\eta(s_t)\, \eta_t, \qquad \eta_t \sim \mathcal{N}(0,1)
$$

**Equação de medida**

$$
r_t = \exp\Bigl(\frac{h_t}{2}\Bigr) \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0,1)
$$

**Aproximação linearizada para o Kalman (Harvey et al.)**

$$
\log(r_t^2) \approx \text{constante} + h_t + \xi_t
$$

onde $\xi_t$ tem variância $\pi^2/8$.

---

### 3.8 GARCH(1,1) Univariado

$$
r_t = \mu + \varepsilon_t, \qquad \varepsilon_t = \sigma_t z_t, \qquad z_t \sim \text{i.i.d.}(0,1)
$$

$$
\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2
$$

**Condição de estacionariedade**

$$
\alpha + \beta < 1
$$

---

### 3.9 DCC-GARCH (Engle, 2002) — Capítulo 19

**Etapa 1 — GARCH univariado por ativo**

$$
\sigma_{i,t}^2 = \omega_i + \alpha_i \varepsilon_{i,t-1}^2 + \beta_i \sigma_{i,t-1}^2
$$

**Resíduos padronizados**

$$
u_{i,t} = \frac{\varepsilon_{i,t}}{\sigma_{i,t}}
$$

**Etapa 2 — Dinâmica da correlação**

$$
\mathbf{Q}_t = (1 - a - b)\bar{\mathbf{Q}} + a\, \mathbf{u}_{t-1}\mathbf{u}_{t-1}^\top + b\, \mathbf{Q}_{t-1}
$$

$$
\mathbf{R}_t = \operatorname{diag}(\mathbf{Q}_t)^{-1/2}\, \mathbf{Q}_t\, \operatorname{diag}(\mathbf{Q}_t)^{-1/2}
$$

**Matriz de covariância condicional**

$$
\mathbf{H}_t = \mathbf{D}_t \mathbf{R}_t \mathbf{D}_t, \qquad \mathbf{D}_t = \operatorname{diag}(\sigma_{1,t},\ldots,\sigma_{N,t})
$$

---

### 3.10 Filtro de Partículas (SIR) para SV Não-Linear

**Transição das partículas**

$$
h_t^{(i)} = \mu + \phi\, h_{t-1}^{(i)} + \sigma_\eta\, \eta_t^{(i)}
$$

**Peso de importância**

$$
w_t^{(i)} \propto w_{t-1}^{(i)} \cdot p\bigl(r_t \mid h_t^{(i)}\bigr)
$$

**Tamanho efetivo da amostra (ESS)**

$$
\text{ESS}_t = \frac{1}{\sum_{i=1}^{N} \bigl(w_t^{(i)}\bigr)^2}
$$

Quando $\text{ESS}_t < N/2$, realiza-se reamostragem.

---

### 3.11 Controle Sintético (Capítulo 2)

**Resultados potenciais**

$$
Y_{it} = Y_{it}^{N} + \tau_{it} D_{it}
$$

**Unidade sintética**

$$
\hat{Y}_{1t}^{N} = \sum_{j=2}^{J+1} w_j^{*} Y_{jt}
$$

**Pesos ótimos (pré-tratamento)**

$$
\mathbf{w}^{*} = \arg\min_{\mathbf{w}} \bigl\| \mathbf{X}_1 - \mathbf{X}_0 \mathbf{w} \bigr\|^2
\quad \text{s.a.} \quad w_j \ge 0,\; \sum_j w_j = 1
$$

**Efeito do tratamento**

$$
\hat{\tau}_{1t} = Y_{1t} - \hat{Y}_{1t}^{N}, \qquad t > T_0
$$

---

### 3.12 Matrix Completion / Norma Nuclear (Capítulo 33)

$$
\min_{\mathbf{L}} \frac{1}{2} \sum_{(i,t) \in \Omega} (Y_{it} - L_{it})^2 + \lambda \|\mathbf{L}\|_*
$$

onde $\|\mathbf{L}\|_*$ é a norma nuclear (soma dos valores singulares) e $\Omega$ é o conjunto de observações não-tratadas.

---

### 3.13 Métricas de Risco

**Value-at-Risk histórico**

$$
\text{VaR}_{\alpha} = -\text{Percentil}_{\alpha}(\{r_t\})
$$

**Expected Shortfall (CVaR)**

$$
\text{ES}_{\alpha} = -\mathbb{E}\bigl[r_t \mid r_t \le -\text{VaR}_{\alpha}\bigr]
$$

**VaR paramétrico gaussiano**

$$
\text{VaR}_{\alpha} = -(\mu + \sigma\, \Phi^{-1}(\alpha))
$$

---

## 4. Instalação

```bash
cd econometria_financeira
pip install -r requirements.txt
```

Dependências:
- `numpy`
- `pandas`
- `scipy`
- `yfinance` (recomendado para dados reais)

---

## 5. Como Executar

### Pipeline completo (recomendado)

```bash
cd /caminho/para/artifacts
python -m econometria_financeira.exemplos.executar_pipeline
```

### Exemplo numérico do livro (Capítulo 1)

```bash
python -c "
from econometria_financeira.exemplos.demo_kalman_livro import executar_exemplo_livro
executar_exemplo_livro()
"
```

Resultado esperado:

```
a1 filtrado  = 11.4286  (livro ≈ 11.4286)
P1 filtrado  = 1.4286  (livro ≈ 1.4286)
```

### Uso programático

```python
from econometria_financeira.configuracao import ConfiguracaoModelo
from econometria_financeira.estimacao.pipeline import PipelineEstimacao
from econometria_financeira.utilitarios.dados_reais import carregar_retornos_reais
from econometria_financeira.modelos.dcc_garch import ModeloDCCGARCH

# Dados reais (ou fallback automático)
retornos, datas, nomes = carregar_retornos_reais(
    ativos=["SPY", "QQQ", "TLT", "GLD", "BTC-USD"],
    data_inicio="2019-01-01"
)

# DCC-GARCH
modelo = ModeloDCCGARCH()
resultado = modelo.estimar(retornos)
print(resultado["loglik"])

# Pipeline completo
cfg = ConfiguracaoModelo(n_particulas=500)
pipe = PipelineEstimacao(cfg)
resultados = pipe.executar_tudo(usar_dados_reais=True)
```

---

## 6. Dados

O módulo `utilitarios/dados_reais.py`:

1. Tenta baixar preços ajustados via **yfinance**
2. Calcula retornos logarítmicos
3. Se houver rate-limit ou falha de rede → usa automaticamente um **gerador realista** com:
   - Regimes de volatilidade (Markov)
   - Correlações dinâmicas
   - Caudas pesadas (mistura gaussiana)

Ativos padrão: `SPY`, `QQQ`, `TLT`, `GLD`, `BTC-USD`.

---

## 7. Análise GARCH (resumo)

O pacote implementa a versão **DCC-GARCH de duas etapas**.  
Principais características típicas em dados financeiros:

- Persistência da correlação dinâmica ($a+b$) próxima de $0{,}95$
- Volatilidade anualizada de criptomoedas muito superior à de ETFs tradicionais
- Correlações que variam fortemente entre regimes de calmaria e de crise

Extensões naturais:
- GJR-GARCH / APARCH univariado
- MS-DCC-GARCH (regimes + correlação dinâmica)
- Cópulas dinâmicas (Cap. 19)
- Realized GARCH / GARCH-X com volatilidade realizada

---


---

## Resultados — Mercado Financeiro Brasileiro (B3)

Análise com **dados reais** (2020-01-03 → 2026-08-13): Ibovespa, Petrobras, Vale, Itaú, Bradesco, Ambev e B3.

Arquivos em `resultados/`:

| Arquivo | Conteúdo |
|---------|----------|
| `01_precos_normalizados_br.png` | Preços normalizados (base 100) |
| `02_volatilidade_dcc_br.png` | Volatilidades condicionais GARCH/DCC |
| `03_correlacoes_dcc_br.png` | Correlações dinâmicas estimadas |
| `04_ibovespa_particle_filter.png` | Ibovespa: retornos + vol SV/PF |
| `05_heatmap_correlacao_br.png` | Heatmap da última matriz R_t |
| `relatorio_resultados_br.txt` | Relatório numérico completo |

**Parâmetros reestimados (MLE/QMLE):**

- GARCH Ibovespa: α≈0,08 · β≈0,90 · vol média ≈ **20,6% a.a.**
- DCC: â≈0,011 · b̂≈0,973 · persistência ≈ **0,985**
- SV Ibovespa: φ̂≈0,99 · vol filtrada ≈ **21–23% a.a.** (alinhada à vol realizada ~20%)
- Correlação Itaú–Bradesco ≈ 0,75 · Ibovespa–Itaú ≈ 0,73 · Petrobras–Vale ≈ 0,28

Dados brutos: `dados/dados_brutos_br.csv`


## 8. Autor e Referência

**Luiz Tiago Wilcke**  
*Tratado de Econometria Avançada — Volume II*  
Teoria, Modelagem Matemática e Implementação com Python e R  

Tópicos: Inferência Causal • Machine Learning • Séries Temporais

---

## 9. Licença e Uso

Material didático e de pesquisa.  
Os códigos são fornecidos para fins educacionais e de reprodução dos métodos do livro.  
Use com responsabilidade em aplicações reais (sempre valide, faça backtesting e considere incerteza de modelo).
