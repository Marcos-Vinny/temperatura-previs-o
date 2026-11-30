"""Site: Previsão de temperatura máxima do dia (Regressão Linear) - Streamlit."""
import io

import pandas as pd
import streamlit as st

from modelo import COLUNAS, LIMITES, MESES, carregar_modelo, descrever, validar_tabela

st.set_page_config(page_title="Previsão de temperatura", page_icon="🌡️")


@st.cache_resource
def get_modelo():
    return carregar_modelo()  # carrega o modelo salvo (não treina a cada acesso)


modelo, metricas = get_modelo()

st.title("🌡️ Previsão de temperatura")
st.write("Informe como está o tempo e veja a **temperatura máxima prevista para hoje**.")

aba1, aba2, aba3 = st.tabs(["Previsão", "Enviar vários dias (CSV)", "Como funciona"])

# ---------------------------------------------------------------- aba 1: formulário
with aba1:
    with st.form("form_previsao"):
        mes_nome = st.selectbox("Mês", MESES, index=0)
        c1, c2 = st.columns(2)
        umidade = c1.number_input("Umidade do ar (%)", min_value=0.0, max_value=100.0, value=75.0, step=1.0)
        chuva = c2.number_input("Chuva prevista/ocorrida hoje (mm)", min_value=0.0, max_value=300.0, value=0.0, step=1.0)
        nebulosidade = c1.number_input("Céu coberto por nuvens (%)", min_value=0.0, max_value=100.0, value=50.0, step=5.0)
        ontem = c2.number_input("Temperatura máxima de ontem (°C)", min_value=10.0, max_value=45.0, value=27.0, step=0.5)
        enviar = st.form_submit_button("Prever temperatura")

    if enviar:
        entrada = pd.DataFrame([{
            "mes": MESES.index(mes_nome) + 1,
            "umidade": umidade,
            "chuva_mm": chuva,
            "nebulosidade": nebulosidade,
            "temp_ontem": ontem,
        }])[COLUNAS]
        try:
            previsao = float(modelo.predict(entrada)[0])
            st.metric("Temperatura máxima prevista", f"{previsao:.1f} °C")
            st.info(descrever(previsao))
            st.caption(f"Em testes, o modelo erra em média cerca de ±{metricas['mae']:.1f} °C. "
                       f"Ou seja, o esperado é algo entre {previsao - metricas['mae']:.1f} °C e "
                       f"{previsao + metricas['mae']:.1f} °C.")
        except Exception:
            st.error("Não foi possível calcular a previsão com esses valores. Confira os campos e tente de novo.")

# ---------------------------------------------------------------- aba 2: upload CSV
with aba2:
    st.write("Envie um CSV com uma linha por dia e estas colunas: "
             "`mes` (1 a 12), `umidade`, `chuva_mm`, `nebulosidade`, `temp_ontem`.")
    modelo_csv = pd.DataFrame([
        {"mes": 1, "umidade": 78, "chuva_mm": 0, "nebulosidade": 40, "temp_ontem": 29.5},
        {"mes": 7, "umidade": 85, "chuva_mm": 6, "nebulosidade": 80, "temp_ontem": 25.0},
    ])
    st.download_button("Baixar arquivo de exemplo", modelo_csv.to_csv(index=False).encode("utf-8"),
                       file_name="exemplo_entrada.csv", mime="text/csv")

    arquivo = st.file_uploader("Arquivo CSV", type=["csv"])
    if arquivo is not None:
        try:
            bruto = pd.read_csv(arquivo)
        except Exception:
            bruto = None
            st.error("Não consegui ler esse arquivo. Verifique se é um CSV separado por vírgulas.")
        if bruto is not None:
            validas, erros = validar_tabela(bruto)
            for e in erros:
                st.warning(e)
            if validas is not None and len(validas) > 0:
                saida = validas.copy()
                saida["mes"] = saida["mes"].astype(int)
                saida["temp_max_prevista"] = modelo.predict(validas[COLUNAS]).round(1)
                st.success(f"{len(saida)} previsões geradas.")
                st.dataframe(saida)
                st.download_button("Baixar resultado em CSV", saida.to_csv(index=False).encode("utf-8"),
                                   file_name="previsoes.csv", mime="text/csv")
            elif validas is not None:
                st.error("Nenhuma linha válida no arquivo.")

# ---------------------------------------------------------------- aba 3: como funciona
with aba3:
    st.subheader("Como funciona")
    st.markdown(f"""
**Técnica:** Regressão Linear (scikit-learn). O modelo aprende uma conta simples: parte de uma temperatura
base do mês e soma/subtrai um pouco conforme a umidade, a chuva, a nebulosidade e a temperatura de ontem.

**Dataset:** ⚠️ **os dados são SIMULADOS**, gerados por um script (`simular_dados.py`) que imita o clima do
sul da Bahia: {metricas['n_linhas']} dias (2019 a 2022), com sazonalidade, relação entre as variáveis e ruído aleatório.
Por isso, a previsão serve para demonstrar a técnica e **não** substitui a previsão oficial do tempo.

**Preparação dos dados:** valores ausentes preenchidos pela mediana, variáveis numéricas padronizadas,
mês transformado em 12 colunas (uma por mês) e divisão em 80 % treino / 20 % teste.

**Métricas (no conjunto de teste, {metricas['n_teste']} dias):**
- **R² = {metricas['r2']:.2f}**: o modelo explica cerca de {metricas['r2']*100:.0f} % da variação da temperatura.
- **Erro médio (MAE) = {metricas['mae']:.2f} °C**: em média, a previsão erra {metricas['mae']:.2f} °C
  (chutar sempre a média erraria {metricas['mae_ingenuo']:.2f} °C).
- **RMSE = {metricas['rmse']:.2f} °C**.
""")
    ef = metricas["efeitos_por_unidade"]
    st.markdown("**O que cada informação faz com a previsão:**")
    st.markdown(
        f"- Cada **+10 pontos de umidade** muda a previsão em **{ef['umidade']*10:+.2f} °C**\n"
        f"- Cada **+10 mm de chuva** muda em **{ef['chuva_mm']*10:+.2f} °C**\n"
        f"- Cada **+10 pontos de nebulosidade** muda em **{ef['nebulosidade']*10:+.2f} °C**\n"
        f"- Cada **+1 °C na temperatura de ontem** muda em **{ef['temp_ontem']:+.2f} °C**"
    )
    st.markdown("**Limites aceitos nos campos:** " + "; ".join(
        f"{k}: {lo:g} a {hi:g}" for k, (lo, hi) in LIMITES.items()))
