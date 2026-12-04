"""Etapa 1: limpeza da base, treino dos modelos e exportação de p_i.

Uso (na raiz do repositório):
    python scripts/01_dados_modelo.py

Saídas:
    data/processed/clientes_pi.csv     p_i, v_i, c_i e lucro_i por cliente
    resultados/metricas_modelos.csv    métricas no holdout e na validação cruzada
    resultados/resumo_base.txt         estatísticas descritivas usadas no artigo
    resultados/figuras/*.png           curva ROC e curva de calibração
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (brier_score_loss, f1_score, log_loss,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     train_test_split)

from src import config as C
from src import parametros
from src.dados import carregar_bruto, limpar, separar_xy
from src.modelo import MODELOS


def metricas(y, p):
    return {
        "auc": roc_auc_score(y, p),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, p),
        "f1@0.5": f1_score(y, (p >= 0.5).astype(int)),
    }


def main():
    C.DADOS_PROCESSADOS.mkdir(parents=True, exist_ok=True)
    C.FIGURAS.mkdir(parents=True, exist_ok=True)

    bruto = carregar_bruto()
    n_ausentes = pd.to_numeric(bruto["TotalCharges"].str.strip(), errors="coerce").isna().sum()
    df = limpar(bruto)
    X, y = separar_xy(df)

    resumo = [
        f"Clientes: {len(df)}",
        f"Atributos usados: {X.shape[1]}",
        f"TotalCharges ausentes (tenure=0) tratados como 0: {n_ausentes}",
        f"Taxa de churn: {y.mean():.4f} ({y.sum()} clientes)",
        f"MonthlyCharges: media={df.MonthlyCharges.mean():.2f} mediana={df.MonthlyCharges.median():.2f} "
        f"min={df.MonthlyCharges.min():.2f} max={df.MonthlyCharges.max():.2f}",
        "Churn por contrato:\n" + df.groupby("Contract")["Churn"].mean().round(4).to_string(),
    ]

    # 1) Holdout estratificado (80/20) apenas para reportar desempenho
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=C.FRACAO_TESTE, stratify=y, random_state=C.SEMENTE)
    # 2) Validação cruzada: probabilidades fora da amostra para TODOS os clientes
    skf = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEMENTE)

    linhas, prob_cv, prob_te = [], {}, {}
    for nome, fabrica in MODELOS.items():
        m = fabrica().fit(X_tr, y_tr)
        prob_te[nome] = m.predict_proba(X_te)[:, 1]
        linhas.append({"modelo": nome, "avaliacao": "holdout_20%", **metricas(y_te, prob_te[nome])})

        prob_cv[nome] = cross_val_predict(fabrica(), X, y, cv=skf, method="predict_proba")[:, 1]
        linhas.append({"modelo": nome, "avaliacao": f"cv_{C.N_FOLDS}fold", **metricas(y, prob_cv[nome])})

    met = pd.DataFrame(linhas).round(4)
    met.to_csv(C.RESULTADOS / "metricas_modelos.csv", index=False)
    print(met.to_string(index=False))

    # Escolha: menor Brier na validação cruzada (p_i entra no valor esperado,
    # então a calibração importa mais que a ordenação isolada)
    cv = met[met.avaliacao.str.startswith("cv")].set_index("modelo")
    escolhido = cv["brier"].idxmin()
    print(f"\nModelo escolhido para p_i: {escolhido}")
    resumo.append(f"Modelo escolhido (menor Brier na CV): {escolhido}")

    tabela = parametros.calcular(df, pd.Series(prob_cv[escolhido]))
    for nome in MODELOS:
        tabela[f"p_{nome}"] = np.round(prob_cv[nome], 6)
    tabela.to_csv(C.ARQ_CLIENTES, index=False)

    custo_total = tabela["c_i"].sum()
    resumo += [
        f"Custo de abordar todos: {custo_total:.2f}",
        f"Clientes com lucro_i > 0: {(tabela.lucro_i > 0).sum()}",
        f"Soma de lucro_i positivos: {tabela.loc[tabela.lucro_i > 0, 'lucro_i'].sum():.2f}",
        "Orcamentos de referencia: " + ", ".join(
            f"{int(f*100)}% = {f*custo_total:.2f}" for f in C.FRACOES_ORCAMENTO),
    ]
    (C.RESULTADOS / "resumo_base.txt").write_text("\n".join(resumo) + "\n", encoding="utf-8")
    print("\n".join(resumo))

    # Figuras (holdout)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for nome, rot in [("logistica", "Regressão Logística"), ("xgboost", "XGBoost")]:
        fpr, tpr, _ = roc_curve(y_te, prob_te[nome])
        ax[0].plot(fpr, tpr, label=f"{rot} (AUC={roc_auc_score(y_te, prob_te[nome]):.3f})")
        fp, mp = calibration_curve(y_te, prob_te[nome], n_bins=10, strategy="quantile")
        ax[1].plot(mp, fp, marker="o", label=rot)
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(xlabel="Taxa de falsos positivos", ylabel="Taxa de verdadeiros positivos", title="Curva ROC")
    ax[1].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[1].set(xlabel="Probabilidade prevista", ylabel="Frequência observada de churn", title="Calibração")
    for a in ax:
        a.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIGURAS / "roc_calibracao.png", dpi=200)


if __name__ == "__main__":
    main()
