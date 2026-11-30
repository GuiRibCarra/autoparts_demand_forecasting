
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ==========================================
# 1. CARREGAMENTO DOS DADOS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

arquivo = (
    BASE_DIR / "data" / "processed"
    / "features_mensais.csv"
)

df = pd.read_csv(arquivo, parse_dates=["mes"])

df = df.sort_values(
    ["mes", "categoria"]
).reset_index(drop=True)


# ==========================================
# 2. DIVISAO TEMPORAL
# ==========================================

treino = df[df["mes"] < "2025-01-01"].copy()

validacao = df[
    (df["mes"] >= "2025-01-01")
    & (df["mes"] < "2025-07-01")
].copy()

# O teste final permanece reservado.


# ==========================================
# 3. DEFINICAO DOS ATRIBUTOS
# ==========================================

atributos_numericos = [
    "ano",
    "numero_mes",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_12",
    "media_movel_3",
    "media_movel_6"
]

atributos_categoricos = [
    "categoria"
]

atributos = (
    atributos_numericos
    + atributos_categoricos
)

X_treino = treino[atributos]
y_treino = treino["unidades_vendidas"]

X_validacao = validacao[atributos]
y_validacao = validacao["unidades_vendidas"]


# ==========================================
# 4. PREPROCESSAMENTO
# ==========================================

preprocessamento = ColumnTransformer(
    transformers=[
        (
            "categorias",
            OneHotEncoder(handle_unknown="ignore"),
            atributos_categoricos
        ),
        (
            "numericos",
            "passthrough",
            atributos_numericos
        )
    ]
)


# ==========================================
# 5. MODELO RANDOM FOREST
# ==========================================

random_forest = RandomForestRegressor(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

modelo = Pipeline(
    steps=[
        ("preprocessamento", preprocessamento),
        ("random_forest", random_forest)
    ]
)


# ==========================================
# 6. TREINAMENTO
# ==========================================

modelo.fit(X_treino, y_treino)

previsoes = modelo.predict(X_validacao)

# Demanda não pode ser negativa
previsoes = np.maximum(previsoes, 0)


# ==========================================
# 7. AVALIACAO
# ==========================================

mae = mean_absolute_error(
    y_validacao,
    previsoes
)

rmse = np.sqrt(
    mean_squared_error(
        y_validacao,
        previsoes
    )
)

wape = (
    np.sum(np.abs(
        y_validacao.to_numpy() - previsoes
    ))
    / np.sum(np.abs(y_validacao.to_numpy()))
    * 100
)

print("=== RANDOM FOREST - VALIDACAO ===")

print(f"Treino: {len(treino)} registros")
print(f"Validação: {len(validacao)} registros")

print(f"\nMAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"WAPE: {wape:.2f}%")


# ==========================================
# 8. COMPARACAO COM BASELINE
# ==========================================

mae_baseline = 20.35

print("\n=== COMPARACAO ===")
print(f"MAE Baseline Sazonal: {mae_baseline:.2f}")
print(f"MAE Random Forest: {mae:.2f}")

if mae < mae_baseline:
    print("Random Forest superou o baseline!")
else:
    print("Baseline sazonal continua melhor.")


# ==========================================
# 9. SALVAR PREVISOES
# ==========================================

resultado = validacao[
    ["mes", "categoria", "unidades_vendidas"]
].copy()

resultado["previsao_random_forest"] = previsoes

pasta_resultados = BASE_DIR / "reports"
pasta_resultados.mkdir(parents=True, exist_ok=True)

resultado.to_csv(
    pasta_resultados / "previsoes_rf_validacao.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nPrevisões salvas em reports/")
