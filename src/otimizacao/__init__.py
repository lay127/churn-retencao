"""Etapas de otimização (Pessoas 2 e 3).

Entrada comum: data/processed/clientes_pi.csv
    max  sum_i lucro_i * x_i
    s.a. sum_i c_i * x_i <= B,   x_i in {0,1}

- pi.py      Programação Inteira com PuLP (Pessoa 2)
- guloso.py  heurística gulosa (Pessoa 3)
"""
