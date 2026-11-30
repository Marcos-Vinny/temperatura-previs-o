"""Gera o dataset SIMULADO de clima para Itabuna-BA.

Regras (documentadas no README e no relatório):
  1. O mês define a "temperatura sazonal": mais quente em fev/mar, mais fria em jul/ago.
  2. Umidade, pressão e vento também têm ciclo anual, mais ruído.
  3. A temperatura final = sazonalidade + efeito da umidade (-) + efeito da pressão (-)
     + efeito do vento (-) + ruído gaussiano (desvio 0,9 °C).
Os dados não são aleatórios: a temperatura depende das colunas, com um pouco de ruído.
"""
import numpy as np
import pandas as pd

SEMENTE = 42
N = 1500  # linhas (mínimo exigido: 300)

rng = np.random.default_rng(SEMENTE)
mes = rng.integers(1, 13, N)
fase = 2 * np.pi * (mes - 2.5) / 12          # pico de calor em fev/mar
cos_m = np.cos(fase)

# Variáveis explicativas (intervalos realistas para o sul da Bahia)
umidade = np.clip(78 - 4 * cos_m + rng.normal(0, 6, N), 45, 100)       # % (média ~78)
pressao = np.clip(1012 - 1.5 * cos_m + rng.normal(0, 2.2, N), 1002, 1022)  # hPa
vento = np.clip(2.2 + 0.4 * cos_m + rng.gamma(2.0, 0.55, N) - 1.1, 0.2, 8.0)  # m/s

# Temperatura média diária (°C)
temp = (
    24.6
    + 2.2 * cos_m                 # sazonalidade
    - 0.11 * (umidade - 78)       # mais úmido -> mais ameno
    - 0.18 * (pressao - 1012)     # pressão alta -> tempo estável e um pouco mais fresco
    - 0.35 * (vento - 2.2)        # vento resfria
    + rng.normal(0, 0.9, N)       # ruído
)

df = pd.DataFrame({
    "mes": mes,
    "umidade": umidade.round(1),
    "pressao": pressao.round(1),
    "vento": vento.round(2),
    "temperatura": temp.round(1),
})
df.to_csv("dados/clima_itabuna_simulado.csv", index=False)
print(df.describe().round(2))
print(f"\nSalvo: dados/clima_itabuna_simulado.csv ({len(df)} linhas)")
