"""Etapa 3 (Pessoa 3): experimentos PI x guloso, tabelas e gráficos.

Uso:
    python scripts/02_experimentos.py                       # padrão
    python scripts/02_experimentos.py --reps 10 --limite-tempo 120
    python scripts/02_experimentos.py --escala 20000 50000  # teste de escala

Para cada tamanho n e cada orçamento B (fração do custo de abordar todos os
n clientes), roda: PI exata, guloso por razão e guloso por probabilidade.
Para n < tamanho da base, são sorteadas ``reps`` subamostras (sem reposição);
para n = base completa há uma única instância. Em ``--escala`` (n maior que a
base) usa-se reamostragem com reposição, apenas para medir tempo.

Saídas em resultados/: experimentos.csv (uma linha por execução),
resumo_experimentos.csv, tabela_principal.tex e figuras/*.png|pdf.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.otimizacao.guloso import guloso, limite_superior_lp  # noqa: E402

try:
    from src.config import FRACOES_ORCAMENTO  # noqa: E402
except Exception:  # config ausente ou sem a constante
    FRACOES_ORCAMENTO = [0.05, 0.10, 0.20, 0.30]

_AVISO_PULP = False
METODOS = ["PI (exato)", "Guloso razão", "Guloso prob."]


# --------------------------------------------------------------------------
# Solver exato. Se o módulo da Pessoa 2 tiver uma função equivalente, basta
# trocar o corpo de resolver_exato() por uma chamada a ela, mantendo o retorno.
# --------------------------------------------------------------------------
def _var_binaria(pulp, nome):
    """Cria variável binária tolerando mudanças de assinatura entre versões do PuLP."""
    tentativas = (
        lambda: pulp.LpVariable(nome, lowBound=0, upBound=1, cat="Binary"),
        lambda: pulp.LpVariable(nome, 0, 1, pulp.LpBinary),
        lambda: pulp.LpVariable(nome, lowBound=0, upBound=1, cat="Integer"),
        lambda: pulp.LpVariable(nome, 0, 1, "Integer"),
    )
    ultimo = None
    for t in tentativas:
        try:
            return t()
        except (TypeError, AttributeError) as e:
            ultimo = e
    raise TypeError(f"Nenhuma assinatura de LpVariable funcionou: {ultimo}")


def resolver_exato(lucro, custo, B, limite_tempo):
    """Mochila 0-1 exata. Usa PuLP/CBC; se PuLP não existir, cai para
    scipy.optimize.milp (HiGHS). Só entram variáveis com lucro_i > 0 (as demais
    nunca melhoram a solução), o mesmo conjunto de candidatos do guloso."""
    n = len(custo)
    cand = np.flatnonzero(lucro > 0)
    x = np.zeros(n, dtype=np.int8)
    t0 = time.perf_counter()
    try:
        import pulp

        prob = pulp.LpProblem("retencao", pulp.LpMaximize)
        xv = {int(i): _var_binaria(pulp, f"x_{i}") for i in cand}
        prob += pulp.lpSum(float(lucro[i]) * v for i, v in xv.items())
        prob += pulp.lpSum(float(custo[i]) * v for i, v in xv.items()) <= float(B)
        prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=limite_tempo, gapRel=0.0))
        status = pulp.LpStatus[prob.status]
        for i, v in xv.items():
            x[i] = int(round(v.value() or 0))
        solver = "PuLP/CBC"
        # CBC reporta "Optimal" também ao estourar tempo com solução viável
        # em algumas versões; o tempo medido ajuda a identificar.
    except (ImportError, TypeError, AttributeError) as e:
        global _AVISO_PULP
        if not _AVISO_PULP:
            _AVISO_PULP = True
            print(f"AVISO: PuLP indisponível/incompatível ({type(e).__name__}: {e}); "
                  "usando scipy/HiGHS em todas as execuções.", flush=True)
        x[:] = 0
        from scipy.optimize import Bounds, LinearConstraint, milp

        res = milp(
            c=-lucro[cand],
            constraints=LinearConstraint(custo[cand][None, :], -np.inf, B),
            integrality=np.ones(len(cand)),
            bounds=Bounds(0, 1),
            options={"time_limit": limite_tempo, "mip_rel_gap": 0.0},
        )
        if res.x is not None:
            x[cand] = np.round(res.x).astype(np.int8)
        status = "Optimal" if res.status == 0 else "TimeLimit"
        solver = "scipy/HiGHS"
    tempo = time.perf_counter() - t0
    return {
        "x": x,
        "lucro": float(lucro[x == 1].sum()),
        "custo_usado": float(custo[x == 1].sum()),
        "n_sel": int(x.sum()),
        "tempo_s": tempo,
        "status": status,
        "solver": solver,
    }


def medir_guloso(df_arrays, B, criterio, repeticoes=5):
    """Roda o guloso `repeticoes` vezes e devolve a mediana do tempo."""
    p, ganho, custo = df_arrays
    tempos, sol = [], None
    for _ in range(repeticoes):
        sol = guloso(p, ganho, custo, B, criterio)
        tempos.append(sol["tempo_s"])
    sol["tempo_s"] = float(np.median(tempos))
    return sol


def rodar(df, tamanhos, reps, limite_tempo, seed):
    linhas = []
    N = len(df)
    for n in tamanhos:
        n_reps = 1 if n == N else reps
        for r in range(n_reps):
            rng = np.random.default_rng(seed + r)
            if n == N:
                sub = df
            else:
                sub = df.iloc[rng.choice(N, size=n, replace=n > N)]
            p = sub["p_i"].to_numpy(float)
            custo = sub["c_i"].to_numpy(float)
            ganho = sub["ganho_i"].to_numpy(float)
            lucro = ganho - custo
            total = custo.sum()
            for f in FRACOES_ORCAMENTO:
                B = f * total
                ex = resolver_exato(lucro, custo, B, limite_tempo)
                ub = limite_superior_lp(lucro, custo, B)
                resultados = {
                    "PI (exato)": ex,
                    "Guloso razão": medir_guloso((p, ganho, custo), B, "razao"),
                    "Guloso prob.": medir_guloso((p, ganho, custo), B, "prob"),
                }
                for m, s in resultados.items():
                    linhas.append({
                        "n": n, "rep": r, "fracao": f, "B": B, "metodo": m,
                        "lucro": s["lucro"], "custo_usado": s["custo_usado"],
                        "n_sel": s["n_sel"], "tempo_s": s["tempo_s"],
                        "gap_pct": 100 * (ex["lucro"] - s["lucro"]) / ex["lucro"],
                        "limite_lp": ub,
                        "status_exato": ex["status"], "solver": ex["solver"],
                    })
            print(f"n={n:>6} rep={r} ok", flush=True)
    return pd.DataFrame(linhas)


# --------------------------------------------------------------------------
def tabela_latex(res, N, caminho):
    d = res[res.n == N]
    piv = d.pivot_table(index="fracao", columns="metodo",
                        values=["lucro", "gap_pct", "tempo_s"], aggfunc="mean")
    fmt = lambda v, c: f"{v:,.0f}".replace(",", ".") if c == "lucro" else (
        f"{v:.2f}".replace(".", ",") if c == "gap_pct" else f"{v:.4f}".replace(".", ","))
    linhas = [r"\begin{table}[ht]", r"\centering",
              r"\caption{Lucro (US\$), gap em relação ao ótimo (\%) e tempo (s) na base completa.}"
              r"\label{tab:principal}",
              r"\begin{tabular}{lccccccccc}", r"\toprule",
              r" & \multicolumn{3}{c}{Lucro} & \multicolumn{3}{c}{Gap (\%)} & \multicolumn{3}{c}{Tempo (s)} \\",
              r"$B$ & PI & Razão & Prob. & PI & Razão & Prob. & PI & Razão & Prob. \\", r"\midrule"]
    for f in piv.index:
        cel = []
        for c in ["lucro", "gap_pct", "tempo_s"]:
            for m in METODOS:
                cel.append(fmt(piv.loc[f, (c, m)], c))
        linhas.append(f"{int(round(f*100))}\\% & " + " & ".join(cel) + r" \\")
    linhas += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    Path(caminho).write_text("\n".join(linhas), encoding="utf-8")


def graficos(res, N, pasta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pasta.mkdir(parents=True, exist_ok=True)
    cores = {"PI (exato)": "#1f3b73", "Guloso razão": "#2a9d8f", "Guloso prob.": "#e76f51"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    salvar = lambda fig, nome: [fig.savefig(pasta / f"{nome}.{e}", dpi=200, bbox_inches="tight")
                                for e in ("png", "pdf")]

    full = res[res.n == N]
    fr = sorted(full.fracao.unique())
    xs = np.arange(len(fr))

    # 1) lucro por orçamento
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    w = 0.27
    for k, m in enumerate(METODOS):
        v = [full[(full.fracao == f) & (full.metodo == m)].lucro.mean() for f in fr]
        ax.bar(xs + (k - 1) * w, v, w, label=m, color=cores[m])
    ax.set_xticks(xs, [f"{int(round(f*100))}%" for f in fr])
    ax.set_xlabel("Orçamento (% do custo de abordar todos)")
    ax.set_ylabel("Lucro esperado (US$)")
    ax.legend(frameon=False)
    salvar(fig, "fig1_lucro_por_orcamento"); plt.close(fig)

    # 2) gap por orçamento
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    w = 0.38
    for k, m in enumerate(["Guloso razão", "Guloso prob."]):
        v = [full[(full.fracao == f) & (full.metodo == m)].gap_pct.mean() for f in fr]
        ax.bar(xs + (k - 0.5) * w, v, w, label=m, color=cores[m])
    ax.set_xticks(xs, [f"{int(round(f*100))}%" for f in fr])
    ax.set_xlabel("Orçamento (% do custo de abordar todos)")
    ax.set_ylabel("Gap em relação ao ótimo (%)")
    ax.legend(frameon=False)
    salvar(fig, "fig2_gap_por_orcamento"); plt.close(fig)

    # 3) tempo x n (log-log)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for m in METODOS:
        g = res[res.metodo == m].groupby("n").tempo_s.mean()
        ax.plot(g.index, g.values, "o-", label=m, color=cores[m])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Número de clientes n")
    ax.set_ylabel("Tempo médio de execução (s)")
    ax.legend(frameon=False)
    salvar(fig, "fig3_tempo_por_n"); plt.close(fig)

    # 4) gap x n, uma linha por orçamento, para as duas heurísticas
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, m in zip(axs, ["Guloso razão", "Guloso prob."]):
        for f in fr:
            g = res[(res.metodo == m) & (res.fracao == f)].groupby("n").gap_pct
            ax.errorbar(g.mean().index, g.mean().values, yerr=g.std().fillna(0).values,
                        marker="o", capsize=2, label=f"B = {int(round(f*100))}%")
        ax.set_xscale("log"); ax.set_title(m)
        ax.set_xlabel("Número de clientes n")
    axs[0].set_ylabel("Gap em relação ao ótimo (%)")
    axs[1].legend(frameon=False)
    salvar(fig, "fig4_gap_por_n"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", default=str(ROOT / "data/processed/clientes_pi.csv"))
    ap.add_argument("--saida", default=str(ROOT / "resultados"))
    ap.add_argument("--tamanhos", type=int, nargs="*", default=None,
                    help="padrão: 500, 1000, 2000, 4000 e a base completa")
    ap.add_argument("--escala", type=int, nargs="*", default=[],
                    help="tamanhos maiores que a base (reamostragem com reposição)")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--limite-tempo", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    df = pd.read_csv(a.entrada)
    N = len(df)
    tamanhos = a.tamanhos or [500, 1000, 2000, 4000, N]
    tamanhos = sorted(set([t for t in tamanhos if t <= N] + list(a.escala)))
    saida = Path(a.saida); saida.mkdir(parents=True, exist_ok=True)

    res = rodar(df, tamanhos, a.reps, a.limite_tempo, a.seed)
    res.to_csv(saida / "experimentos.csv", index=False)

    resumo = (res.groupby(["n", "fracao", "metodo"])
                 .agg(lucro=("lucro", "mean"), gap_pct=("gap_pct", "mean"),
                      gap_dp=("gap_pct", "std"), tempo_s=("tempo_s", "mean"),
                      n_sel=("n_sel", "mean"), custo_usado=("custo_usado", "mean"))
                 .reset_index())
    resumo.to_csv(saida / "resumo_experimentos.csv", index=False)
    tabela_latex(res, N, saida / "tabela_principal.tex")
    graficos(res, N, saida / "figuras")

    nao_otimos = res[(res.metodo == "PI (exato)") & (res.status_exato != "Optimal")]
    if len(nao_otimos):
        print(f"ATENÇÃO: {len(nao_otimos)} execuções do exato sem prova de otimalidade "
              f"(ver status_exato; gap calculado contra a melhor solução encontrada).")
    print("Solver usado:", res.solver.iloc[0])
    print(resumo[resumo.n == N].round(4).to_string(index=False))


if __name__ == "__main__":
    main()