# Relatório: Previsão de temperatura (Regressão Linear)

**Autor:** Marcos Vinícius Farias Silva · Mineração de Dados · Tema 2: Previsão de temperatura

## Problema
Estimar a temperatura máxima de um dia a partir de informações simples do tempo (mês, umidade do ar, chuva, nebulosidade e temperatura máxima de ontem). O usuário preenche um formulário (ou envia um CSV) e recebe a temperatura prevista, uma frase explicativa e a margem de erro típica.

## Dados
Dataset **simulado** (script `simular_dados.py`, semente 42), com 1460 dias (2019 a 2022), clima inspirado no sul da Bahia. Regras: temperatura base de 27,5 °C com pico em fevereiro (+2,3 °C) e mínimo em agosto; nebulosidade entre 0 e 100 %; chuva com probabilidade crescente com a nebulosidade e volume exponencial (média 8 mm); temp_max = base − 0,025·(nebulosidade − 55) − 0,08·min(chuva, 40) + ruído com memória (AR(1), desvio 0,9 °C); umidade = 80 − 1,5·(temp_max − base) + 0,12·chuva + ruído (desvio 3,5), limitada a 35–100 %. Foram inseridos ~1 a 2 % de valores ausentes de propósito. O site informa que os dados são simulados.

## Técnica
Regressão Linear com pipeline do scikit-learn: preenchimento de ausentes pela mediana, padronização das variáveis numéricas, mês em 12 colunas (one-hot) e divisão 80 % treino / 20 % teste. O modelo é salvo com joblib e carregado pelo site (Streamlit), sem treinar a cada acesso. Escolhemos regressão linear por ser simples de explicar: cada variável tem um efeito direto em °C (ex.: +10 pontos de umidade reduzem a previsão em cerca de 1 °C).

## Métricas (conjunto de teste, 292 dias)
R² = 0,79; MAE = 0,70 °C; RMSE = 0,91 °C. Um modelo ingênuo (sempre a média) teria MAE de 1,64 °C, ou seja, o modelo reduz o erro em mais da metade.

## Limitações
- Os dados são simulados: o modelo aprende as regras que nós mesmos definimos e não reflete o clima real. Serve para demonstrar a técnica.
- A relação linear é uma simplificação; o clima real tem efeitos não lineares.
- Usa a temperatura de ontem como entrada, então o usuário precisa saber esse valor.
- Não substitui previsões oficiais (INMET, CEPLAC etc.).

## Divisão de tarefas
A dupla era Marcos Vinícius Farias Silva e Daniel dos Santos Souza. Daniel trancou a disciplina, então todas as etapas (dados, modelo, site, publicação e documentação) foram feitas por Marcos. Foi utilizada IA (Claude) como apoio, conforme declarado no README.
