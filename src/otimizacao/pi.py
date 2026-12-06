"""Programação Inteira para a mochila 0-1 de retenção de clientes (Pessoa 2).

Problema:   max  sum(lucro_i * x_i)   s.a.  sum(c_i * x_i) <= B,  x_i in {0,1}

O modelo é escrito em PuLP e resolvido pelo CBC (branch-and-cut). Com gap
relativo 0 o solver só para quando prova a otimalidade (ou estoura o limite de
tempo), então a solução serve de referência para medir o guloso.

Só entram no modelo clientes com lucro_i > 0, o mesmo conjunto de candidatos do
guloso: como c_i > 0, uma variável com lucro_i <= 0 vale 0 em alguma solução
ótima, e tirá-la reduz o modelo sem mudar o ótimo.

Requer PuLP 4 com o CBC:  pip install "pulp[cbc]"

Conferência rápida (na raiz do repositório):
    python -m src.otimizacao.pi
"""
from __future__ import annotations

import time

import numpy as np
import pulp


def resolver_pi(lucro, custo, orcamento, limite_tempo=120):
    """Resolve a mochila 0-1 e devolve um dicionário com a solução.

    Parâmetros
    ----------
    lucro, custo : arrays de tamanho n (lucro_i = ganho_i - c_i e c_i).
    orcamento    : B.
    limite_tempo : segundos; ao estourar, devolve a melhor solução inteira
                   encontrada, ou x todo zero se ainda não havia nenhuma.

    Retorno
    -------
    dict com x (array 0/1), lucro, custo_usado, n_sel, tempo_s (montagem do
    modelo + solver), status ("Optimal" só com otimalidade provada; "TimeLimit"
    se parou no limite de tempo), limite_sup (melhor limite superior provado
    pelo solver; igual ao lucro quando o status é "Optimal"), nos (nós
    explorados no branch-and-cut) e solver.
    """
    lucro = np.asarray(lucro, dtype=float)
    custo = np.asarray(custo, dtype=float)
    cand = np.flatnonzero(lucro > 0)

    t0 = time.perf_counter()
    prob = pulp.LpProblem("retencao", pulp.LpMaximize)
    xv = [prob.add_variable(f"x_{i}", cat="Binary") for i in cand]
    prob += pulp.lpDot(lucro[cand].tolist(), xv)
    prob += pulp.lpDot(custo[cand].tolist(), xv) <= float(orcamento)
    # Simetria desligada: clientes repetidos (reamostragem com reposição no teste
    # de escala) geram colunas idênticas, e a detecção de simetria do CBC gasta
    # segundos nelas e derruba o solver com n = 200 mil. Na base real não muda nada.
    stats = prob.solve(pulp.COIN_CMD(msg=False, timeLimit=limite_tempo, gapRel=0.0,
                                     options=["OrbitalBranching off"]))
    tempo = time.perf_counter() - t0

    x = np.zeros(len(custo), dtype=np.int8)
    # Sem solução inteira o CBC grava a relaxação linear nas variáveis, e
    # arredondá-la estouraria o orçamento.
    if stats.has_solution:
        x[cand] = [round(v.value() or 0) for v in xv]
    return {
        "x": x,
        "lucro": float(lucro[x == 1].sum()),
        "custo_usado": float(custo[x == 1].sum()),
        "n_sel": int(x.sum()),
        "tempo_s": tempo,
        # O CBC às vezes encerra por "gap atingido"; com gapRel=0 isso é gap
        # zero, ou seja, ótimo provado.
        "status": "Optimal" if stats.status.name == "GapLimit" else stats.status.name,
        "limite_sup": stats.best_bound,
        "nos": stats.nodes,
        "solver": "PuLP/CBC",
    }


def _conferir():
    """Roda a PI na base completa e confere guloso <= PI <= relaxação linear."""
    import pandas as pd

    from ..config import ARQ_CLIENTES, FRACOES_ORCAMENTO
    from .guloso import guloso, limite_superior_lp

    df = pd.read_csv(ARQ_CLIENTES)
    p, ganho, custo = (df[c].to_numpy(float) for c in ("p_i", "ganho_i", "c_i"))
    lucro = ganho - custo
    print(f"{'B':>10} {'lucro PI':>12} {'guloso':>12} {'limite LP':>12} "
          f"{'custo':>10} {'n_sel':>6} {'tempo_s':>8}  status")
    for f in FRACOES_ORCAMENTO:
        B = f * custo.sum()
        s = resolver_pi(lucro, custo, B)
        g = guloso(p, ganho, custo, B, "razao")["lucro"]
        ub = limite_superior_lp(lucro, custo, B)
        print(f"{B:>10.2f} {s['lucro']:>12.2f} {g:>12.2f} {ub:>12.2f} "
              f"{s['custo_usado']:>10.2f} {s['n_sel']:>6} {s['tempo_s']:>8.2f}  {s['status']}")
        assert s["custo_usado"] <= B + 1e-6, "PI estourou o orçamento"
        assert s["lucro"] <= ub + 1e-6, "PI acima da relaxação linear"
        if s["status"] == "Optimal":
            assert s["lucro"] >= g - 1e-6, "guloso acima do ótimo provado"


if __name__ == "__main__":
    _conferir()
