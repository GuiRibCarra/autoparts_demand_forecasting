
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. CAMINHOS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. CARREGAR DADOS
# ==========================================

historico = pd.read_csv(
    DATA_DIR / "vendas_mensais_categoria.csv",
    parse_dates=["mes"]
)

previsao = pd.read_csv(
    REPORTS_DIR / "previsao_janeiro_2026.csv",
    parse_dates=["mes"]
)


# ==========================================
# 3. AGRUPAR VENDAS MENSAIS
# ==========================================

vendas_mensais = (
    historico.groupby("mes")["unidades_vendidas"]
    .sum()
    .sort_index()
)

previsao_total = previsao["unidades_previstas"].sum()
data_previsao = previsao["mes"].iloc[0]

# Mostrar apenas os ultimos 12 meses do historico
historico_recente = vendas_mensais.tail(12)


# ==========================================
# 4. CRIAR GRAFICO
# ==========================================

plt.figure(figsize=(12, 6))

plt.plot(
    historico_recente.index,
    historico_recente.values,
    marker="o",
    linewidth=2,
    label="Vendas observadas"
)

# Conectar dezembro de 2025 com janeiro de 2026
plt.plot(
    [
        historico_recente.index[-1],
        data_previsao
    ],
    [
        historico_recente.iloc[-1],
        previsao_total
    ],
    marker="o",
    linestyle="--",
    linewidth=2,
    label="Previsão Random Forest"
)

plt.axvline(
    historico_recente.index[-1],
    linestyle=":",
    alpha=0.5
)

plt.annotate(
    f"{previsao_total:,} unidades".replace(",", "."),
    xy=(data_previsao, previsao_total),
    xytext=(-90, -35),
    textcoords="offset points",
    fontsize=10,
    fontweight="bold",
    arrowprops={"arrowstyle": "->"}
)

plt.title(
    "AutoParts Demand Forecasting - Previsão Janeiro/2026"
)

plt.xlabel("Mês")
plt.ylabel("Unidades vendidas")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()


# ==========================================
# 5. SALVAR
# ==========================================

plt.savefig(
    FIGURES_DIR / "previsao_janeiro_2026.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

print("Gráfico salvo em reports/figures/")
