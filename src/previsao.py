"""Funcoes usadas pelo site: carregar o modelo, validar entradas e prever."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
CAMINHO_MODELO = RAIZ / "modelo" / "modelo_temperatura.joblib"
CAMINHO_METRICAS = RAIZ / "modelo" / "metricas.json"

# Limites aceitos nas entradas (intervalo fisico plausivel)
LIMITES = {
    "mes": (1, 12),
    "umidade": (0.0, 100.0),     # %
    "pressao": (900.0, 1100.0),  # hPa
    "vento": (0.0, 40.0),        # m/s
}
ROTULOS = {"mes": "Mês", "umidade": "Umidade (%)", "pressao": "Pressão (hPa)", "vento": "Vento (m/s)"}


def criar_atributos(df: pd.DataFrame) -> pd.DataFrame:
    """Transforma o mes (1-12) em seno/cosseno, pois dezembro esta perto de janeiro."""
    X = df[["umidade", "pressao", "vento"]].copy()
    X["mes_sen"] = np.sin(2 * np.pi * df["mes"] / 12)
    X["mes_cos"] = np.cos(2 * np.pi * df["mes"] / 12)
    return X


def validar(mes, umidade, pressao, vento):
    """Devolve (valores_limpos, lista_de_erros). Nunca levanta excecao."""
    entradas = {"mes": mes, "umidade": umidade, "pressao": pressao, "vento": vento}
    limpos, erros = {}, []
    for campo, valor in entradas.items():
        try:
            v = float(str(valor).replace(",", "."))
        except (TypeError, ValueError):
            erros.append(f"{ROTULOS[campo]}: informe um número.")
            continue
        if not np.isfinite(v):
            erros.append(f"{ROTULOS[campo]}: valor inválido.")
            continue
        lo, hi = LIMITES[campo]
        if not lo <= v <= hi:
            erros.append(f"{ROTULOS[campo]}: deve estar entre {lo:g} e {hi:g}.")
            continue
        if campo == "mes" and v != int(v):
            erros.append("Mês: informe um número inteiro de 1 a 12.")
            continue
        limpos[campo] = int(v) if campo == "mes" else v
    return limpos, erros


def carregar_modelo():
    modelo = joblib.load(CAMINHO_MODELO)
    metricas = json.loads(CAMINHO_METRICAS.read_text(encoding="utf-8"))
    return modelo, metricas


def prever(modelo, metricas, mes, umidade, pressao, vento):
    """Retorna (temperatura_prevista, mae, aviso_ou_None)."""
    linha = pd.DataFrame([{"mes": mes, "umidade": umidade, "pressao": pressao, "vento": vento}])
    temp = float(modelo.predict(linha)[0])
    aviso = None
    faixa = metricas["faixa_treino"]
    valores = {"umidade": umidade, "pressao": pressao, "vento": vento}
    for campo, v in valores.items():
        lo, hi = faixa[campo]
        if not lo <= v <= hi:
            aviso = (f"{ROTULOS[campo]} está fora da faixa vista no treino ({lo:g} a {hi:g}); "
                     "a previsão pode ser menos confiável.")
            break
    return temp, metricas["mae_teste"], aviso
