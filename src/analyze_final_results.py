
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. CARREGAR PREVISOES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    REPORTS_DIR / "previsoes_teste_final.csv",
    parse_dates=["mes"]
)

print("=== DADOS DO TESTE FINAL ===")
print(f"Registros: {len(df)}")
print(f"Categorias: {df['categoria'].nunique()}")


# ==========================================
# 2. CALCULAR ERROS POR CATEGORIA
# ==========================================

resultados = []

for categoria, grupo in df.groupby("categoria"):

    real = grupo["unidades_vendidas"].to_numpy()

    for nome, coluna in [
        ("Sazonal", "previsao_sazonal"),
        ("Random Forest", "previsao_random_forest")
    ]:

        previsto = grupo[coluna].to_numpy()

        mae = np.mean(np.abs(real - previsto))

        wape = (
            np.sum(np.abs(real - previsto))
            / np.sum(np.abs(real))
            * 100
        )

        resultados.append({
            "categoria": categoria,
            "modelo": nome,
            "MAE": round(mae, 2),
            "WAPE (%)": round(wape, 2)
        })

resultados = pd.DataFrame(resultados)

tabela = resultados.pivot(
    index="categoria",
    columns="modelo",
    values="MAE"
)

tabela["Diferenca_RF_menos_Sazonal"] = (
    tabela["Random Forest"] - tabela["Sazonal"]
)

print("\n=== MAE POR CATEGORIA NO TESTE ===")
print(tabela.round(2).to_string())

resultados.to_csv(
    REPORTS_DIR / "erros_categoria_teste.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 3. GRAFICO: VENDAS REAIS X PREVISTAS
# ==========================================

mensal = (
    df.groupby("mes")[
        [
            "unidades_vendidas",
            "previsao_sazonal",
            "previsao_random_forest"
        ]
    ]
    .sum()
    .sort_index()
)

plt.figure(figsize=(11, 5))

plt.plot(
    mensal.index,
    mensal["unidades_vendidas"],
    marker="o",
    label="Vendas reais"
)

plt.plot(
    mensal.index,
    mensal["previsao_sazonal"],
    marker="s",
    linestyle="--",
    label="Baseline sazonal"
)

plt.plot(
    mensal.index,
    mensal["previsao_random_forest"],
    marker="^",
    linestyle="--",
    label="Random Forest"
)

plt.title("Demanda Observada x Prevista - Teste Final")
plt.xlabel("Mes")
plt.ylabel("Unidades vendidas")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "previsoes_teste_final.png",
    dpi=150
)

plt.show()


# ==========================================
# 4. GRAFICO: MAE POR CATEGORIA
# ==========================================

tabela[
    ["Sazonal", "Random Forest"]
].plot(
    kind="bar",
    figsize=(12, 5)
)

plt.title("MAE por Categoria - Teste Final")
plt.xlabel("Categoria")
plt.ylabel("Erro Absoluto Medio (unidades)")
plt.xticks(rotation=35, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "mae_categoria_teste.png",
    dpi=150
)

plt.show()

print("\nGraficos salvos em reports/figures/")
