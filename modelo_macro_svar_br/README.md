# Modelo Macro Avançado: Cointegração, VECM, SVAR e Fatores Latentes

**Tratado de Econometria Avançada — Volume II**  
**Autor: Luiz Tiago Wilcke**

Modelo complexo baseado nos **Capítulos 1, 9 e 24** do livro (Espaço de Estados / fatores, painéis com fatores comuns, VAR, cointegração de Johansen e VECM), aplicado a **dados reais** de mercado com relevância para a macroeconomia brasileira.

---

## 1. Ideia do modelo

Sistema multivariado com:

1. **Teste de cointegração de Johansen** (traço e máximo autovalor)  
2. **VECM** (Vetor de Correção de Erros) com rank estimado  
3. **SVAR** identificado por Cholesky (IRF e FEVD)  
4. **Fatores comuns latentes** via PCA (espírito do Cap. 9 — Bai / Pesaran)

Séries (frequência mensal, 2015–2026):

| Série | Descrição |
|-------|-----------|
| IBOV | Ibovespa |
| SP500 | S&P 500 |
| OIL | Petróleo WTI |
| GOLD | Ouro |
| EURUSD | Euro / Dólar |

---

## 2. Equações

### 2.1 Representação VAR em níveis

$$
\mathbf{y}_t = \boldsymbol{\mu} + \mathbf{A}_1 \mathbf{y}_{t-1} + \cdots + \mathbf{A}_p \mathbf{y}_{t-p} + \mathbf{u}_t
$$

### 2.2 Forma de correção de erros (Granger)

$$
\Delta \mathbf{y}_t = \boldsymbol{\mu} + \boldsymbol{\Pi} \mathbf{y}_{t-1} + \sum_{i=1}^{p-1} \boldsymbol{\Gamma}_i \Delta \mathbf{y}_{t-i} + \boldsymbol{\varepsilon}_t
$$

$$
\boldsymbol{\Pi} = \boldsymbol{\alpha} \boldsymbol{\beta}'
$$

onde \(\boldsymbol{\beta}\) contém os **vetores de cointegração** e \(\boldsymbol{\alpha}\) as **velocidades de ajuste**.

### 2.3 Teste de Johansen

Hipóteses sobre o posto \(r = \mathrm{rank}(\boldsymbol{\Pi})\):

- Estatística de **traço**: \(H_0: r \le r_0\)
- Estatística de **máximo autovalor**: \(H_0: r = r_0\) vs \(r = r_0+1\)

### 2.4 SVAR (identificação de Cholesky)

$$
\mathbf{u}_t = \mathbf{B} \boldsymbol{\varepsilon}_t, \qquad \mathbf{B} = \mathrm{chol}(\boldsymbol{\Sigma}_u)
$$

Funções de impulso-resposta ortogonalizadas e decomposição da variância do erro de previsão (FEVD).

### 2.5 Fatores comuns (PCA / Cap. 9)

$$
y_{it} \approx \boldsymbol{\lambda}_i^\top \mathbf{F}_t + e_{it}
$$

Os fatores \(\mathbf{F}_t\) são as primeiras componentes principais do painel de variações.

---

## 3. Resultados principais (dados reais)

- **Rank de cointegração (traço, 5%)**: \(r = 1\)
- **Lags (AIC)**: 1  
- **Fatores PCA**: 2 fatores explicam **≈ 87%** da variância das diferenças  
- SVAR com IRF e FEVD do Ibovespa a choques externos (S&P, petróleo, ouro, FX)

Arquivos em `resultados/`:

| Arquivo | Conteúdo |
|---------|----------|
| `01_series_log.png` | Séries em log |
| `02_fatores_pca.png` | Fatores comuns |
| `03_irf_choque_ibov.png` | IRF a choque no Ibovespa |
| `04_irf_ibov_a_choques.png` | Resposta do IBOV a cada choque |
| `05_fevd_ibov.png` | Decomposição da variância (IBOV) |
| `relatorio_macro_svar.txt` | Relatório numérico |

---

## 4. Estrutura

```
modelo_macro_svar_br/
├── README.md
├── configuracao.py
├── nucleo/
│   ├── cointegracao.py   # Johansen
│   ├── vecm_svar.py      # VECM + SVAR/IRF/FEVD
│   └── fatores.py        # PCA / fatores comuns
├── utilitarios/dados.py
├── estimacao/pipeline.py
├── dados/                # CSV mensal e diário
└── resultados/           # gráficos + relatório
```

---

## 5. Como executar

```bash
cd /caminho/para/artifacts
python -c "
from modelo_macro_svar_br.estimacao.pipeline import PipelineMacro
PipelineMacro().executar()
"
```

---

## 6. Relação com o livro

| Capítulo | Conteúdo usado |
|----------|----------------|
| 24 | VAR, cointegração, Granger, Johansen, VECM, SVAR |
| 9 | Fatores comuns, redução de dimensionalidade |
| 1 | Interpretação de estados latentes / dinâmica |

Este modelo **não repete** o pacote de volatilidade/DCC anterior: aqui o foco é **equilíbrio de longo prazo, ajuste de curto prazo e transmissão de choques** em um sistema macro-financeiro.

---

**Luiz Tiago Wilcke**  
*Tratado de Econometria Avançada — Volume II*
