from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent

arquivo = (
    BASE_DIR
    / "data"
    / "processed"
    / "vendas_mensais_categoria.csv"
)

df = pd.read_csv(arquivo, parse_dates=["mes"])

print("=== DIMENSÕES ===")
print(df.shape)

print("\n=== TIPOS DE DADOS ===")
print(df.dtypes)

print("\n=== VALORES AUSENTES ===")
print(df.isna().sum())

print("\n=== REGISTROS DUPLICADOS ===")
print(df.duplicated(subset=["mes", "categoria"]).sum())

print("\n=== ESTATÍSTICAS DESCRITIVAS ===")
print(df["unidades_vendidas"].describe())

print("\n=== TOTAL DE UNIDADES POR CATEGORIA ===")
print(
    df.groupby("categoria")["unidades_vendidas"]
    .sum()
    .sort_values(ascending=False)
)

print("\n=== TOTAL DE UNIDADES POR ANO ===")
print(
    df.assign(ano=df["mes"].dt.year)
    .groupby("ano")["unidades_vendidas"]
    .sum()
)

# ==================================================
# GRÁFICO 1 - EVOLUÇÃO MENSAL DAS VENDAS
# ==================================================

FIGURES_DIR = BASE_DIR / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

vendas_mensais = (
    df.groupby("mes")["unidades_vendidas"]
    .sum()
    .sort_index()
)

plt.figure(figsize=(12, 5))

plt.plot(
    vendas_mensais.index,
    vendas_mensais.values,
    marker="o"
)

plt.title("Evolução Mensal das Unidades Vendidas")
plt.xlabel("Mês")
plt.ylabel("Unidades vendidas")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "evolucao_mensal_vendas.png",
    dpi=150
)

plt.show()

# ==================================================
# GRÁFICO 2 - EVOLUÇÃO MENSAL POR CATEGORIA
# ==================================================

plt.figure(figsize=(14, 7))

sns.lineplot(
    data=df,
    x="mes",
    y="unidades_vendidas",
    hue="categoria"
)

plt.title("Evolução das Vendas por Categoria")
plt.xlabel("Mês")
plt.ylabel("Unidades vendidas")
plt.grid(alpha=0.3)
plt.legend(title="Categoria", bbox_to_anchor=(1.02, 1))
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "evolucao_categorias.png",
    dpi=150
)

plt.show()

# ==================================================
# ANALISE DE VARIABILIDADE POR CATEGORIA
# ==================================================

estatisticas_categoria = (
    df.groupby("categoria")["unidades_vendidas"]
    .agg(
        media="mean",
        desvio_padrao="std",
        minimo="min",
        maximo="max"
    )
)

estatisticas_categoria["coef_variacao_pct"] = (
    estatisticas_categoria["desvio_padrao"]
    / estatisticas_categoria["media"]
    * 100
)

estatisticas_categoria = (
    estatisticas_categoria
    .sort_values("coef_variacao_pct")
    .round(2)
)

print("\n=== VARIABILIDADE POR CATEGORIA ===")
print(estatisticas_categoria.to_string())

# ==================================================
# IDENTIFICACAO EXPLORATORIA DE VALORES EXTREMOS
# ==================================================

resultados_outliers = []

for categoria, grupo in df.groupby("categoria"):

    q1 = grupo["unidades_vendidas"].quantile(0.25)
    q3 = grupo["unidades_vendidas"].quantile(0.75)

    iqr = q3 - q1

    limite_inferior = q1 - 1.5 * iqr
    limite_superior = q3 + 1.5 * iqr

    outliers = grupo[
        (grupo["unidades_vendidas"] < limite_inferior)
        | (grupo["unidades_vendidas"] > limite_superior)
    ]

    resultados_outliers.append({
        "categoria": categoria,
        "quantidade_outliers": len(outliers),
        "limite_inferior": round(limite_inferior, 2),
        "limite_superior": round(limite_superior, 2)
    })

df_outliers = pd.DataFrame(resultados_outliers)

print("\n=== POSSIVEIS OUTLIERS POR CATEGORIA ===")
print(df_outliers.to_string(index=False))

# ==================================================
# SAZONALIDADE - MEDIA POR MES DO ANO
# ==================================================

df["numero_mes"] = df["mes"].dt.month

sazonalidade = (
    df.groupby("numero_mes")["unidades_vendidas"]
    .sum()
    .div(3)
    .round(2)
)

print("\n=== MEDIA DE UNIDADES VENDIDAS POR MES ===")
print(sazonalidade.to_string())