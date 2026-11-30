"""Funções de dados e modelo (usadas pelo app.py, treinar.py e pelo notebook)."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAIZ = Path(__file__).parent
CSV = RAIZ / "dados" / "temperatura_simulada.csv"
ARQ_MODELO = RAIZ / "modelos" / "modelo_temperatura.joblib"
ARQ_METRICAS = RAIZ / "modelos" / "metricas.json"

ALVO = "temp_max"
NUMERICAS = ["umidade", "chuva_mm", "nebulosidade", "temp_ontem"]
CATEGORICAS = ["mes"]
COLUNAS = CATEGORICAS + NUMERICAS

# limites aceitos pelo site (validação das entradas)
LIMITES = {
    "mes": (1, 12),
    "umidade": (0.0, 100.0),
    "chuva_mm": (0.0, 300.0),
    "nebulosidade": (0.0, 100.0),
    "temp_ontem": (10.0, 45.0),
}

MESES = ["Janeiro", "Fevereiro", "Março", "Abril", "Maio", "Junho",
         "Julho", "Agosto", "Setembro", "Outubro", "Novembro", "Dezembro"]


def montar_pipeline() -> Pipeline:
    """Preparação dos dados + Regressão Linear em um único objeto."""
    numericas = Pipeline([
        ("preencher_ausentes", SimpleImputer(strategy="median")),  # trata valores ausentes
        ("padronizar", StandardScaler()),                          # coloca tudo na mesma escala
    ])
    pre = ColumnTransformer([
        ("num", numericas, NUMERICAS),
        ("mes", OneHotEncoder(categories=[list(range(1, 13))], handle_unknown="ignore"), CATEGORICAS),
    ])
    return Pipeline([("preparo", pre), ("regressao", LinearRegression())])


def treinar_e_salvar(salvar: bool = True):
    """Lê o CSV, divide em treino/teste (80/20), treina, mede e salva o modelo."""
    df = pd.read_csv(CSV)
    X, y = df[COLUNAS], df[ALVO]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    modelo = montar_pipeline().fit(X_tr, y_tr)
    pred = modelo.predict(X_te)

    # efeito de cada variável numérica, em °C por unidade (desfaz a padronização)
    escala = modelo.named_steps["preparo"].named_transformers_["num"].named_steps["padronizar"].scale_
    coef = modelo.named_steps["regressao"].coef_[: len(NUMERICAS)] / escala

    metricas = {
        "n_linhas": int(len(df)),
        "n_treino": int(len(X_tr)),
        "n_teste": int(len(X_te)),
        "r2": round(float(r2_score(y_te, pred)), 3),
        "mae": round(float(mean_absolute_error(y_te, pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_te, pred))), 3),
        "mae_ingenuo": round(float(mean_absolute_error(y_te, np.full(len(y_te), y_tr.mean()))), 3),
        "efeitos_por_unidade": {c: round(float(v), 4) for c, v in zip(NUMERICAS, coef)},
    }
    if salvar:
        ARQ_MODELO.parent.mkdir(exist_ok=True)
        joblib.dump(modelo, ARQ_MODELO)
        ARQ_METRICAS.write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
    return modelo, metricas


def carregar_modelo():
    """Carrega o modelo salvo. Se faltar ou for incompatível, retreina (leva ~1 s)."""
    try:
        modelo = joblib.load(ARQ_MODELO)
        metricas = json.loads(ARQ_METRICAS.read_text(encoding="utf-8"))
        return modelo, metricas
    except Exception:
        try:
            return treinar_e_salvar(salvar=True)
        except Exception:
            return treinar_e_salvar(salvar=False)


def validar_tabela(df: pd.DataFrame):
    """Valida um DataFrame (CSV enviado). Devolve (linhas_validas, lista_de_erros)."""
    erros = []
    faltando = [c for c in COLUNAS if c not in df.columns]
    if faltando:
        return None, [f"Faltam as colunas: {', '.join(faltando)}"]

    df = df[COLUNAS].copy()
    for c in COLUNAS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    if df.isna().all(axis=1).any() or df.empty:
        erros.append("Há linhas vazias ou com texto onde deveria ser número.")

    ok = pd.Series(True, index=df.index)
    for c, (lo, hi) in LIMITES.items():
        # ausente é permitido (o modelo preenche), mas fora do limite não
        fora = df[c].notna() & ((df[c] < lo) | (df[c] > hi))
        if fora.any():
            linhas = ", ".join(str(i + 2) for i in df.index[fora][:5])
            erros.append(f"Coluna '{c}': valores fora de {lo} a {hi} (linhas {linhas} do arquivo).")
            ok &= ~fora
    ok &= ~df["mes"].isna()  # sem o mês não dá para prever
    if (~ok).any() and not any("mês" in e for e in erros):
        erros.append("Linhas sem 'mes' foram ignoradas.")
    return df[ok], erros


def descrever(temp: float) -> str:
    if temp < 25:
        return "Dia ameno: pode ficar mais fresco que o normal."
    if temp < 29:
        return "Dia agradável, com calor moderado."
    if temp < 32:
        return "Dia quente: vale se hidratar e evitar o sol do meio-dia."
    return "Dia muito quente: cuidado com a exposição ao sol e beba bastante água."
