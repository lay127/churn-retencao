"""Parâmetros financeiros por cliente (entrada do problema da mochila)."""
import pandas as pd

from . import config as C


def calcular(df: pd.DataFrame, p: pd.Series) -> pd.DataFrame:
    """Retorna, por cliente:

    p_i     probabilidade estimada de churn
    v_i     valor do cliente  = MonthlyCharges * HORIZONTE_MESES
    c_i     custo da ação     = CUSTO_FIXO + DESCONTO * MonthlyCharges * MESES_DESCONTO
    ganho_i ganho esperado    = p_i * TAXA_SUCESSO * v_i
    lucro_i lucro esperado    = ganho_i - c_i   (coeficiente da função objetivo)
    """
    out = pd.DataFrame({"customerID": df["customerID"]})
    out["churn_real"] = df["Churn"].values
    out["monthly_charges"] = df["MonthlyCharges"].values
    out["tenure"] = df["tenure"].values
    out["contract"] = df["Contract"].values
    out["p_i"] = p.values
    out["v_i"] = df["MonthlyCharges"].values * C.HORIZONTE_MESES
    out["c_i"] = C.CUSTO_FIXO_CONTATO + C.DESCONTO * df["MonthlyCharges"].values * C.MESES_DESCONTO
    out["ganho_i"] = out["p_i"] * C.TAXA_SUCESSO * out["v_i"]
    out["lucro_i"] = out["ganho_i"] - out["c_i"]
    return out.round(6)
