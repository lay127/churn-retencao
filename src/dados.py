"""Leitura e limpeza da base IBM Telco Customer Churn."""
import pandas as pd

from .config import DADOS_BRUTOS

COLUNAS_BINARIAS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
COLUNAS_CATEGORICAS = [
    "gender", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaymentMethod",
]
COLUNAS_NUMERICAS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]


def carregar_bruto(caminho=DADOS_BRUTOS) -> pd.DataFrame:
    return pd.read_csv(caminho)


def limpar(df: pd.DataFrame) -> pd.DataFrame:
    """Corrige tipos e trata ausentes.

    - TotalCharges vem como texto; 11 clientes com tenure = 0 têm valor em
      branco. Como ainda não foram faturados, o total é definido como 0.
    - Churn e colunas Yes/No viram 0/1.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    for c in COLUNAS_BINARIAS:
        df[c] = (df[c] == "Yes").astype(int)
    df = df.drop_duplicates(subset="customerID").reset_index(drop=True)
    return df


def separar_xy(df: pd.DataFrame):
    X = df[COLUNAS_NUMERICAS + COLUNAS_BINARIAS + COLUNAS_CATEGORICAS]
    y = df["Churn"]
    return X, y
