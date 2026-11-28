# -*- coding: utf-8 -*-
"""
Avaliador de Imóveis: sistema completo (Streamlit)

Parte do Luan  (Tópicos 1, 2, 3 e 5): base, descrição dos dados, motor de inferência
               (Regressão Linear Múltipla) e relatórios de desempenho. Código original mantido.
Parte do Cairo (Tópicos 4 e 6): gráficos e análise de sensibilidade.

Rodar:     streamlit run app.py        (com o train.csv na mesma pasta)
Instalar:  pip install streamlit pandas numpy scikit-learn plotly
"""
import streamlit as st

st.set_page_config(page_title="Avaliador de Imóveis", page_icon="🏠", layout="wide")

# =====================================================================
# PARTE DO LUAN: Tópicos 1, 2, 3 e 5
# =====================================================================
from pathlib import Path

import pandas as pd

# Carregar a base histórica
# (no Colab era: uploaded = files.upload(). Aqui lê da pasta ou pede o upload na tela)
if Path("train.csv").exists():
    df = pd.read_csv("train.csv")
else:
    enviado = st.sidebar.file_uploader("Envie o train.csv (base histórica)", type="csv")
    if enviado is None:
        st.info("Envie o arquivo train.csv no menu lateral para começar.")
        st.stop()
    df = pd.read_csv(enviado)

colunas_x = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "FullBath",
    "BedroomAbvGr",
    "YearBuilt",
]
coluna_y = "SalePrice"

# Filtrar apenas as colunas necessárias e remover linhas vazias nesses campos
base_limpa = df[colunas_x + [coluna_y]].dropna()

print("Total de imóveis na base original:", len(df))
print("Total de imóveis válidos após limpeza:", len(base_limpa))
print("\nResumo estatístico das variáveis:")
# display(base_limpa.describe())  -> exibido na aba "Comparação com o mercado"

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Separar entradas (X) e saída (y)
X = base_limpa[colunas_x]
y = base_limpa[coluna_y]

# Dividir em 80% treino e 20% teste
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Criar e treinar o modelo de Regressão Linear Múltipla
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# Fazer previsões nos dados de teste
y_pred = modelo.predict(X_test)

# Calcular métricas de desempenho
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"R² (Coeficiente de Determinação): {r2:.4f}")
print(f"MAE  (Erro Médio Absoluto): US$ {mae:,.2f}")
print(f"RMSE (Raiz do Erro Quadrático Médio): US$ {rmse:,.2f}")

print("\nIntercepto:", round(modelo.intercept_, 2))
print("Pesos (coeficientes) de cada variável:")
for coluna, peso in zip(colunas_x, modelo.coef_):
  print(f"  - {coluna}: {peso:,.2f}")

# =====================================================================
# PARTE DO CAIRO: Tópicos 4 e 6
# =====================================================================
import plotly.express as px
import plotly.graph_objects as go

AZUL, VERDE, AMBAR, CINZA = "#1B4965", "#2A9D8F", "#E9A23B", "#8A94A0"

ROTULOS = {
    "OverallQual": "Qualidade geral (1 a 10)",
    "GrLivArea": "Área habitável (sq ft)",
    "GarageCars": "Vagas na garagem",
    "FullBath": "Banheiros completos",
    "BedroomAbvGr": "Quartos",
    "YearBuilt": "Ano de construção",
}
PASSOS = {"GrLivArea": 10}  # as demais características usam passo 1

# Faixa de cada barra deslizante, tirada da própria base: (mínimo, máximo, passo)
FAIXAS = {}
for col in colunas_x:
    passo = PASSOS.get(col, 1)
    FAIXAS[col] = (
        int(np.floor(base_limpa[col].min() / passo) * passo),
        int(np.ceil(base_limpa[col].max() / passo) * passo),
        passo,
    )


def usd(v, sinal=False):
    texto = f"{abs(v):,.0f}".replace(",", ".")
    prefixo = ("+" if v >= 0 else "-") if sinal else ("-" if v < 0 else "")
    return f"{prefixo}US$ {texto}"


def prever(valores):
    """Preço previsto para um imóvel (dicionário característica -> valor)."""
    return float(modelo.predict(pd.DataFrame([valores])[colunas_x])[0])


def prever_serie(base, coluna, valores):
    """Preços previstos variando só `coluna` e mantendo o resto do imóvel fixo."""
    Xs = pd.DataFrame([base] * len(valores))
    Xs[coluna] = list(valores)
    return modelo.predict(Xs[colunas_x])


def estilo(fig, altura=380):
    fig.update_layout(template="simple_white", height=altura, separators=",.",
                      margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=-0.2), font=dict(size=13))
    return fig


# ---------- Menu lateral: entradas do corretor ----------
st.sidebar.header("Dados do imóvel")
imovel = {}
for col in colunas_x:
    mn, mx, passo = FAIXAS[col]
    padrao = int(round(base_limpa[col].median() / passo) * passo)
    imovel[col] = st.sidebar.slider(ROTULOS[col], mn, mx, padrao, passo)

preco = prever(imovel)
media_mercado = base_limpa[coluna_y].mean()

# ---------- Tela principal ----------
st.title("Avaliador de Imóveis")

k1, k2, k3 = st.columns(3)
k1.metric("Preço estimado", usd(preco))
k2.metric("Faixa provável (± erro médio)", f"{usd(preco - mae)} a {usd(preco + mae)}")
k3.metric("Frente à média do mercado", f"{preco / media_mercado - 1:+.0%}",
          delta=usd(preco - media_mercado, sinal=True), delta_color="off")

with st.expander("Desempenho do modelo"):
    m1, m2, m3 = st.columns(3)
    m1.metric("R²", f"{r2:.3f}")
    m2.metric("MAE (erro médio)", usd(mae))
    m3.metric("RMSE", usd(rmse))
    st.dataframe(pd.DataFrame({
        "Característica": [ROTULOS[col] for col in colunas_x],
        "Peso (US$ por unidade)": modelo.coef_.round(2),
    }), hide_index=True)

aba1, aba2, aba3 = st.tabs(["Por que esse preço?", "Análise de sensibilidade",
                            "Comparação com o mercado"])

# ---------- Aba 1: como o sistema explica o resultado ----------
with aba1:
    medias = base_limpa[colunas_x].mean().to_dict()
    base_preco = prever(medias)

    # Contribuição de cada característica = quanto o preço cairia se ela voltasse à média.
    contribs = {}
    for col in colunas_x:
        contribs[ROTULOS[col]] = preco - prever_serie(imovel, col, [medias[col]])[0]
    resto = preco - base_preco - sum(contribs.values())
    if abs(resto) > 1:
        contribs["Outras interações"] = resto

    fig = go.Figure(go.Waterfall(
        x=["Imóvel médio"] + list(contribs) + ["Preço estimado"],
        y=[base_preco] + list(contribs.values()) + [preco],
        measure=["absolute"] + ["relative"] * len(contribs) + ["total"],
        text=[usd(base_preco)] + [usd(v, True) for v in contribs.values()] + [usd(preco)],
        textposition="outside",
        increasing=dict(marker=dict(color=VERDE)),
        decreasing=dict(marker=dict(color=AMBAR)),
        totals=dict(marker=dict(color=AZUL)),
        connector=dict(line=dict(color=CINZA, width=1)),
    ))
    fig.update_yaxes(title="Preço (US$)", tickformat=",.0f")
    st.plotly_chart(estilo(fig, 430), width="stretch")

    ordem = sorted(contribs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:2]
    lado = "acima" if preco >= base_preco else "abaixo"
    destaques = " e ".join(f"{nome} ({usd(v, True)})" for nome, v in ordem)
    st.info(f"Este imóvel ficou {usd(abs(preco - base_preco))} {lado} de um imóvel médio da base. "
            f"O que mais pesou: {destaques}.")

# ---------- Aba 2: análise de sensibilidade ----------
with aba2:
    var = st.selectbox("Qual característica você quer simular?", colunas_x,
                       format_func=lambda col: ROTULOS[col],
                       index=colunas_x.index("BedroomAbvGr"))
    mn, mx, passo = FAIXAS[var]
    sim = st.slider(f"Simular: {ROTULOS[var]}", mn, mx, int(imovel[var]), passo)

    grade = np.arange(mn, mx + passo, passo)
    curva = prever_serie(imovel, var, grade)
    p_sim = prever_serie(imovel, var, [sim])[0]
    efeito_passo = (curva[-1] - curva[0]) / (len(grade) - 1)

    esq, dir_ = st.columns([2, 1])
    with esq:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=grade, y=curva, mode="lines", name="Preço previsto",
                                 line=dict(color=AZUL, width=3)))
        fig.add_trace(go.Scatter(x=[imovel[var]], y=[preco], mode="markers", name="Imóvel atual",
                                 marker=dict(size=12, color=AZUL, line=dict(width=2, color="white"))))
        fig.add_trace(go.Scatter(x=[sim], y=[p_sim], mode="markers", name="Cenário simulado",
                                 marker=dict(size=16, color=AMBAR, symbol="diamond",
                                             line=dict(width=2, color=AZUL))))
        fig.update_xaxes(title=ROTULOS[var])
        fig.update_yaxes(title="Preço (US$)", tickformat=",.0f")
        st.plotly_chart(estilo(fig, 400), width="stretch")
    with dir_:
        st.metric("Preço no cenário simulado", usd(p_sim),
                  delta=f"{usd(p_sim - preco, True)} ({p_sim / preco - 1:+.1%})", delta_color="off")
        st.write(f"Cada {passo} a mais em **{ROTULOS[var]}** muda o preço em "
                 f"**{usd(efeito_passo, True)}**, mantendo o resto igual.")
        if efeito_passo < 0:
            st.caption("Aqui o preço cai quando a característica sobe. Isso pode acontecer quando "
                       "duas variáveis se sobrepõem (por exemplo, mais quartos na mesma área).")

    # Tornado: quanto o preço oscila entre um valor baixo e um valor alto típicos.
    st.subheader("Qual característica mexe mais no preço?")
    linhas = []
    for col in colunas_x:
        baixo, alto = base_limpa[col].quantile([0.05, 0.95])
        p_baixo, p_alto = prever_serie(imovel, col, [baixo, alto])
        linhas.append((ROTULOS[col], p_baixo - preco, p_alto - preco))
    linhas.sort(key=lambda r: abs(r[1]) + abs(r[2]))
    fig = go.Figure()
    fig.add_trace(go.Bar(y=[r[0] for r in linhas], x=[r[1] for r in linhas], orientation="h",
                         name="Valor baixo (5% da base)", marker_color=CINZA))
    fig.add_trace(go.Bar(y=[r[0] for r in linhas], x=[r[2] for r in linhas], orientation="h",
                         name="Valor alto (95% da base)", marker_color=AZUL))
    fig.update_layout(barmode="relative")
    fig.update_xaxes(title="Variação do preço em relação ao imóvel atual (US$)", tickformat=",.0f")
    st.plotly_chart(estilo(fig, 360), width="stretch")
    st.caption(f"Maior influência no preço: **{linhas[-1][0]}**.")

# ---------- Aba 3: comparação com o mercado ----------
with aba3:
    x_col = st.selectbox("Comparar por", colunas_x, format_func=lambda col: ROTULOS[col])
    amostra = base_limpa.sample(min(len(base_limpa), 800), random_state=1)
    esq, dir_ = st.columns(2)
    with esq:
        fig = px.scatter(amostra, x=x_col, y=coluna_y, opacity=0.35,
                         color_discrete_sequence=[CINZA],
                         labels={x_col: ROTULOS[x_col], coluna_y: "Preço (US$)"})
        fig.add_trace(go.Scatter(x=[imovel[x_col]], y=[preco], mode="markers", name="Seu imóvel",
                                 marker=dict(size=16, color=AMBAR, line=dict(width=2, color=AZUL))))
        fig.update_yaxes(tickformat=",.0f")
        st.plotly_chart(estilo(fig), width="stretch")
    with dir_:
        fig = go.Figure(go.Histogram(x=base_limpa[coluna_y], marker_color=VERDE, nbinsx=30,
                                     name="Imóveis da base"))
        fig.add_vline(x=preco, line_color=AMBAR, line_width=3,
                      annotation_text="Seu imóvel", annotation_position="top")
        fig.update_xaxes(title="Preço (US$)", tickformat=",.0f")
        fig.update_yaxes(title="Quantidade de imóveis")
        st.plotly_chart(estilo(fig), width="stretch")

    with st.expander("Resumo estatístico da base"):
        st.caption(f"{len(df)} imóveis na base original, {len(base_limpa)} válidos após a limpeza.")
        st.dataframe(base_limpa.describe())
