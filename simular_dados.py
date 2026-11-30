"""
Gera o dataset SIMULADO de temperatura máxima diária (clima parecido com o sul da Bahia).

Rode:  python simular_dados.py
Saída: dados/temperatura_simulada.csv  (1460 linhas, 4 anos de dias)

Regras usadas (as colunas se relacionam de forma realista com a resposta, + ruído):
  - Sazonalidade: temperatura base de 27,5 °C, com pico em fevereiro (+2,3 °C) e mínimo em agosto (-2,3 °C).
  - Nebulosidade (0-100 %): mais nublado no outono/inverno, com variação aleatória grande.
  - Chuva (mm): a chance de chover cresce com a nebulosidade; quando chove, o volume segue
    distribuição exponencial (média 8 mm).
  - temp_max = base sazonal
               - 0,025 * (nebulosidade - 55)      -> mais nuvem, menos calor
               - 0,08  * min(chuva, 40)           -> chuva esfria o dia
               + ruído com memória (AR(1), coef. 0,5, desvio 0,9 °C)
  - Umidade (%) = 80 - 1,5 * (temp_max - base sazonal) + 0,12 * chuva + ruído N(0; 3,5), limitada a 35-100.
  - temp_ontem = temperatura máxima do dia anterior.
  - Valores ausentes propositais: ~2 % da umidade, ~1,5 % da nebulosidade e ~1 % da chuva
    (para o código de preparação ter o que tratar).
"""
from pathlib import Path
import numpy as np
import pandas as pd

SEMENTE = 42
rng = np.random.default_rng(SEMENTE)

datas = pd.date_range("2019-01-01", "2022-12-31", freq="D")
n = len(datas)
doy = datas.dayofyear.to_numpy()

base = 27.5 + 2.3 * np.cos(2 * np.pi * (doy - 50) / 365)

nebulosidade = np.clip(55 + 15 * np.cos(2 * np.pi * (doy - 120) / 365) + rng.normal(0, 22, n), 0, 100)

chove = rng.random(n) < (0.10 + 0.35 * nebulosidade / 100)
chuva = np.where(chove, rng.exponential(8, n), 0.0)

ruido = np.zeros(n)
for i in range(1, n):
    ruido[i] = 0.5 * ruido[i - 1] + rng.normal(0, 0.9)

temp_max = base - 0.025 * (nebulosidade - 55) - 0.08 * np.minimum(chuva, 40) + ruido

umidade = np.clip(80 - 1.5 * (temp_max - base) + 0.12 * chuva + rng.normal(0, 3.5, n), 35, 100)

df = pd.DataFrame({
    "data": datas,
    "mes": datas.month,
    "umidade": umidade.round(1),
    "chuva_mm": chuva.round(1),
    "nebulosidade": nebulosidade.round(0),
    "temp_ontem": pd.Series(temp_max).shift(1).round(1),
    "temp_max": temp_max.round(1),
})
df = df.iloc[1:].reset_index(drop=True)  # o 1º dia não tem "ontem"

# valores ausentes propositais
for col, frac in [("umidade", 0.02), ("nebulosidade", 0.015), ("chuva_mm", 0.01)]:
    idx = rng.choice(df.index, size=int(len(df) * frac), replace=False)
    df.loc[idx, col] = np.nan

Path("dados").mkdir(exist_ok=True)
df.to_csv("dados/temperatura_simulada.csv", index=False)
print(f"OK: {len(df)} linhas salvas em dados/temperatura_simulada.csv")
print(df.describe().round(2))
