
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error


# ==========================================
# 1. CAMINHOS DOS ARQUIVOS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"

features = pd.read_csv(
    DATA_DIR / "features_mensais.csv",
    parse_dates=["mes"]
)

rf = pd.read_csv(
    REPORTS_DIR / "previsoes_rf_validacao.csv",
    parse_dates=["mes"]
)

gb = pd.read_csv(
    REPORTS_DIR / "previsoes_gb_validacao.csv",
    parse_dates=["mes"]
)


# ==========================================
# 2. SELECIONAR APENAS A VALIDACAO
# ==========================================

validacao = features[
    (features["mes"] >= "2025-01-01")
    & (features["mes"] < "2025-07-01")
][
    ["mes", "categoria", "unidades_vendidas", "lag_12"]
].copy()

validacao = validacao.rename(
    columns={"lag_12": "previsao_sazonal"}
)


# ==========================================
# 3. REUNIR AS PREVISOES
# ==========================================

chaves = ["mes", "categoria"]

comparacao = validacao.merge(
    rf[chaves + ["previsao_random_forest"]],
    on=chaves,
    how="inner",
    validate="one_to_one"
)

comparacao = comparacao.merge(
    gb[chaves + ["previsao_gradient_boosting"]],
    on=chaves,
    how="inner",
    validate="one_to_one"
)

if len(comparacao) != 48:
    raise ValueError(
        f"Esperados 48 registros, encontrados {len(comparacao)}"
    )


# ==========================================
# 4. CALCULAR ERROS POR CATEGORIA
# ==========================================

modelos = {
    "Sazonal": "previsao_sazonal",
    "Random Forest": "previsao_random_forest",
    "Gradient Boosting": "previsao_gradient_boosting"
}

resultados = []

for categoria, grupo in comparacao.groupby("categoria"):

    y_real = grupo["unidades_vendidas"].to_numpy()

    for nome, coluna in modelos.items():

        y_previsto = grupo[coluna].to_numpy()

        mae = mean_absolute_error(y_real, y_previsto)

        wape = (
            np.sum(np.abs(y_real - y_previsto))
            / np.sum(np.abs(y_real))
            * 100
        )

        resultados.append({
            "categoria": categoria,
            "modelo": nome,
            "MAE": round(mae, 2),
            "WAPE (%)": round(wape, 2)
        })

df_resultados = pd.DataFrame(resultados)


# ==========================================
# 5. COMPARAR OS MODELOS
# ==========================================

tabela_mae = df_resultados.pivot(
    index="categoria",
    columns="modelo",
    values="MAE"
)

tabela_mae["Melhor Modelo"] = tabela_mae[
    list(modelos.keys())
].idxmin(axis=1)

print("=== COMPARACAO DO MAE POR CATEGORIA ===")
print(tabela_mae.to_string())

print("\n=== MELHOR MODELO POR CATEGORIA ===")
print(tabela_mae["Melhor Modelo"].value_counts())


# ==========================================
# 6. SALVAR RESULTADOS
# ==========================================

df_resultados.to_csv(
    REPORTS_DIR / "comparacao_modelos_categoria.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nComparação salva em reports/")
