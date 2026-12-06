# Retenção de clientes sob orçamento: Programação Inteira × Heurística Gulosa

Trabalho final de Otimização de Sistemas (PUC Minas, Prof. Maury Gouvêa).
Grupo: Glória Eleanor, Layla Silva, Pedro Couto.

Seleção de clientes para ações de retenção (problema da mochila 0-1) a partir
de probabilidades de churn estimadas sobre a base IBM Telco Customer Churn.

## Estrutura

```
data/raw/                     base original (IBM Telco Customer Churn)
data/processed/clientes_pi.csv  entrada da otimização (gerado pelo script 01)
src/config.py                 caminhos e PREMISSAS FINANCEIRAS (editar aqui)
src/dados.py                  leitura e limpeza
src/modelo.py                 Regressão Logística e XGBoost
src/parametros.py             cálculo de v_i, c_i e lucro_i
src/otimizacao/               PI com PuLP (Pessoa 2) e guloso (Pessoa 3)
scripts/01_dados_modelo.py    etapa 1: limpeza, treino e exportação de p_i
scripts/02_experimentos.py    etapa 3: PI × guloso, tabelas e gráficos
resultados/                   métricas, resumo da base, experimentos e figuras
artigo/                       artigo (LaTeX, modelo IEEE) e PDF
```

## Como rodar

Requer Python 3.12 ou mais novo (exigência do PuLP 4).

```bash
pip install -r requirements.txt
python scripts/01_dados_modelo.py
python scripts/02_experimentos.py
```

## Arquivo `data/processed/clientes_pi.csv`

| coluna | significado |
|---|---|
| `customerID` | identificador do cliente |
| `churn_real` | churn observado (0/1), só para análise |
| `monthly_charges`, `tenure`, `contract` | atributos de apoio |
| `p_i` | probabilidade de churn (XGBoost, fora da amostra via CV 5-fold) |
| `v_i` | valor do cliente = `MonthlyCharges × 12` |
| `c_i` | custo da ação = `5 + 0,20 × MonthlyCharges × 3` (peso na mochila) |
| `ganho_i` | `p_i × 0,30 × v_i` |
| `lucro_i` | `ganho_i − c_i` (coeficiente da função objetivo) |
| `p_logistica`, `p_xgboost` | probabilidades de cada modelo, para comparação |

Formulação para as etapas seguintes:

```
max  Σ lucro_i · x_i
s.a. Σ c_i · x_i ≤ B,   x_i ∈ {0,1}
```

Orçamentos de referência (`FRACOES_ORCAMENTO` em `src/config.py`): 5%, 10%,
20% e 30% do custo de abordar todos (US$ 308.885), ou seja,
US$ 15.444, 30.888, 61.777 e 92.665.

## Premissas financeiras

Hipotéticas (a base não tem dados de campanha), definidas em `src/config.py`:

- horizonte de valor: 12 meses de mensalidade;
- custo da ação: US$ 5 de contato + 20% de desconto por 3 meses;
- taxa de sucesso da retenção: 30%.

## Resultados da etapa 1

| Modelo | Avaliação | AUC | Brier |
|---|---|---|---|
| Regressão Logística | CV 5-fold | 0,845 | 0,136 |
| XGBoost | CV 5-fold | 0,845 | 0,135 |

XGBoost escolhido por menor Brier (melhor calibração). Detalhes em
`resultados/metricas_modelos.csv` e `resultados/resumo_base.txt`.
