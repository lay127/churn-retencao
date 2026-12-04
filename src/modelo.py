"""Modelos preditivos de churn: Regressão Logística e XGBoost."""
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .config import SEMENTE
from .dados import COLUNAS_BINARIAS, COLUNAS_CATEGORICAS, COLUNAS_NUMERICAS


def _preprocessador(escalar: bool) -> ColumnTransformer:
    num = StandardScaler() if escalar else "passthrough"
    return ColumnTransformer([
        ("num", num, COLUNAS_NUMERICAS),
        ("bin", "passthrough", COLUNAS_BINARIAS),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), COLUNAS_CATEGORICAS),
    ])


def regressao_logistica() -> Pipeline:
    return Pipeline([
        ("prep", _preprocessador(escalar=True)),
        ("clf", LogisticRegression(max_iter=2000, C=1.0)),
    ])


def xgboost() -> Pipeline:
    return Pipeline([
        ("prep", _preprocessador(escalar=False)),
        ("clf", XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.8, min_child_weight=5,
            eval_metric="logloss", random_state=SEMENTE, n_jobs=-1,
        )),
    ])


MODELOS = {"logistica": regressao_logistica, "xgboost": xgboost}
