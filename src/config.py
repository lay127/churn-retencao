"""Configurações e premissas do projeto.

Todos os parâmetros financeiros ficam aqui para que as etapas de
otimização (Programação Inteira e heurística gulosa) usem os mesmos valores.
Valores monetários na moeda da base (US$).
"""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DADOS_BRUTOS = RAIZ / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DADOS_PROCESSADOS = RAIZ / "data" / "processed"
ARQ_CLIENTES = DADOS_PROCESSADOS / "clientes_pi.csv"
RESULTADOS = RAIZ / "resultados"
FIGURAS = RESULTADOS / "figuras"

SEMENTE = 42
N_FOLDS = 5          # validação cruzada estratificada
FRACAO_TESTE = 0.20  # holdout usado só para reportar métricas

# ---------------------------------------------------------------------------
# Premissas financeiras (ver artigo/artigo.tex, seção "Parâmetros financeiros")
# ---------------------------------------------------------------------------
# Valor do cliente: receita que deixa de ser perdida se ele permanecer
#   V_i = MonthlyCharges_i * HORIZONTE_MESES
HORIZONTE_MESES = 12

# Custo da ação de retenção (pago sempre que o cliente é abordado):
#   c_i = CUSTO_FIXO_CONTATO + DESCONTO * MonthlyCharges_i * MESES_DESCONTO
CUSTO_FIXO_CONTATO = 5.0   # contato da central / operação da campanha
DESCONTO = 0.20            # 20% de desconto na mensalidade
MESES_DESCONTO = 3         # durante 3 meses

# Probabilidade de a ação reter um cliente que iria cancelar
TAXA_SUCESSO = 0.30

# Orçamento de referência: fração do custo de abordar todos os clientes
FRACOES_ORCAMENTO = [0.05, 0.10, 0.20, 0.30]
