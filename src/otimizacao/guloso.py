"""Heurística gulosa para a mochila 0-1 de retenção de clientes (Pessoa 3).

Problema:   max  sum(lucro_i * x_i)   s.a.  sum(c_i * x_i) <= B,  x_i in {0,1}

Duas versões, diferindo apenas no critério de ordenação:

* ``"prob"``  : clientes em ordem decrescente de p_i (abordar quem tem maior
                risco de sair; ignora o custo da ação).
* ``"razao"`` : clientes em ordem decrescente de ganho_i / c_i, onde
                ganho_i = p_i * gamma * v_i é o valor esperado retido.
                Como lucro_i / c_i = ganho_i / c_i - 1, a ordem é idêntica à
                da razão lucro/custo (clássica da mochila).

Em ambas, percorre-se a lista ordenada e inclui-se o cliente se ele ainda
couber no orçamento restante; se não couber, ele é pulado e a varredura
continua (isso aproveita sobras de orçamento).

Só são considerados candidatos clientes com lucro_i > 0: abordar quem tem
lucro esperado negativo nunca ajuda, então o filtro vale para as duas
versões e a comparação entre elas fica restrita ao critério de ordenação.
"""
from __future__ import annotations

import time

import numpy as np

CRITERIOS = ("prob", "razao")


def guloso(p, ganho, custo, orcamento, criterio="razao", somente_lucro_positivo=True):
    """Executa o guloso e devolve um dicionário com a solução.

    Parâmetros
    ----------
    p, ganho, custo : arrays de tamanho n (p_i, ganho_i = p_i*gamma*v_i, c_i).
    orcamento       : B.
    criterio        : "prob" ou "razao".

    Retorno
    -------
    dict com x (array 0/1), lucro, custo_usado, n_sel e tempo_s (inclui a
    ordenação, que domina o custo: O(n log n)).
    """
    if criterio not in CRITERIOS:
        raise ValueError(f"criterio deve ser um de {CRITERIOS}")
    p = np.asarray(p, dtype=float)
    ganho = np.asarray(ganho, dtype=float)
    custo = np.asarray(custo, dtype=float)
    lucro = ganho - custo
    n = len(custo)

    t0 = time.perf_counter()
    cand = np.flatnonzero(lucro > 0) if somente_lucro_positivo else np.arange(n)
    chave = p[cand] if criterio == "prob" else ganho[cand] / custo[cand]
    ordem = cand[np.argsort(-chave, kind="stable")]

    x = np.zeros(n, dtype=np.int8)
    restante = float(orcamento)
    c_min = custo[cand].min() if len(cand) else np.inf
    for i in ordem:
        if restante < c_min:          # nada mais cabe
            break
        if custo[i] <= restante:
            x[i] = 1
            restante -= custo[i]
    tempo = time.perf_counter() - t0

    return {
        "x": x,
        "lucro": float(lucro[x == 1].sum()),
        "custo_usado": float(custo[x == 1].sum()),
        "n_sel": int(x.sum()),
        "tempo_s": tempo,
    }


def limite_superior_lp(lucro, custo, orcamento):
    """Relaxação linear da mochila (mochila fracionária): limite superior do
    lucro ótimo inteiro. Útil como referência quando o solver não prova
    otimalidade dentro do limite de tempo."""
    lucro = np.asarray(lucro, dtype=float)
    custo = np.asarray(custo, dtype=float)
    cand = np.flatnonzero(lucro > 0)
    ordem = cand[np.argsort(-(lucro[cand] / custo[cand]), kind="stable")]
    restante, total = float(orcamento), 0.0
    for i in ordem:
        if custo[i] <= restante:
            restante -= custo[i]
            total += lucro[i]
        else:
            total += lucro[i] * restante / custo[i]
            break
    return total