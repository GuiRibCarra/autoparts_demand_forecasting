
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ==========================================
# 1. CARREGAR DADOS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

arquivo = (
    BASE_DIR / "data" / "processed"
    / "features_mensais.csv"
)

df = pd.read_csv(arquivo, parse_dates=["mes"])
df = df.sort_values(["mes", "categoria"]).reset_index(drop=True)


# ==========================================
# 2. DIVISAO TEMPORAL FINAL
# ==========================================

treino = df[df["mes"] < "2025-07-01"].copy()

teste = df[df["mes"] >= "2025-07-01"].copy()

print("=== DIVISAO FINAL ===")
print(f"Treino: {len(treino)} registros")
print(f"Teste: {len(teste)} registros")

assert len(treino) == 144
assert len(teste) == 48


# ==========================================
# 3. ATRIBUTOS
# ==========================================

numericos = [
    "ano",
    "numero_mes",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_12",
    "media_movel_3",
    "media_movel_6"
]

categoricos = ["categoria"]
atributos = numericos + categoricos

X_treino = treino[atributos]
y_treino = treino["unidades_vendidas"]

X_teste = teste[atributos]
y_teste = teste["unidades_vendidas"]


# ==========================================
# 4. PREPROCESSAMENTO E MODELO
# ==========================================

preprocessamento = ColumnTransformer(
    transformers=[
        (
            "categorias",
            OneHotEncoder(handle_unknown="ignore"),
            categoricos
        ),
        (
            "numericos",
            "passthrough",
            numericos
        )
    ]
)

modelo = Pipeline([
    ("preprocessamento", preprocessamento),
    (
        "random_forest",
        RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    )
])


# ==========================================
# 5. TREINAR E GERAR PREVISOES
# ==========================================

modelo.fit(X_treino, y_treino)

previsao_rf = np.maximum(
    modelo.predict(X_teste),
    0
)

previsao_sazonal = teste["lag_12"].to_numpy()


# ==========================================
# 6. METRICAS
# ==========================================

def avaliar(y_real, y_previsto):
    y_real = np.asarray(y_real)
    y_previsto = np.asarray(y_previsto)

    mae = mean_absolute_error(y_real, y_previsto)
    rmse = np.sqrt(mean_squared_error(y_real, y_previsto))

    wape = (
        np.sum(np.abs(y_real - y_previsto))
        / np.sum(np.abs(y_real))
        * 100
    )

    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "WAPE (%)": round(wape, 2)
    }


resultados = pd.DataFrame([
    {
        "Modelo": "Sazonal (12 meses)",
        **avaliar(y_teste, previsao_sazonal)
    },
    {
        "Modelo": "Random Forest",
        **avaliar(y_teste, previsao_rf)
    }
])

print("\n=== RESULTADOS DO TESTE FINAL ===")
print(resultados.to_string(index=False))


# ==========================================
# 7. SALVAR PREVISOES E RESULTADOS
# ==========================================

pasta = BASE_DIR / "reports"
pasta.mkdir(parents=True, exist_ok=True)

previsoes = teste[
    ["mes", "categoria", "unidades_vendidas"]
].copy()

previsoes["previsao_sazonal"] = previsao_sazonal
previsoes["previsao_random_forest"] = previsao_rf

previsoes.to_csv(
    pasta / "previsoes_teste_final.csv",
    index=False,
    encoding="utf-8-sig"
)

resultados.to_csv(
    pasta / "metricas_teste_final.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nArquivos salvos:")
print("reports/previsoes_teste_final.csv")
print("reports/metricas_teste_final.csv")
