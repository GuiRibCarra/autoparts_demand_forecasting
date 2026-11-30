
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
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
# 3. ATRIBUTOS E ALVO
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

atributos_categoricos = ["categoria"]

atributos = atributos_numericos + atributos_categoricos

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
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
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
# 5. MODELO
# ==========================================

gradient_boosting = HistGradientBoostingRegressor(
    max_iter=200,
    learning_rate=0.05,
    max_leaf_nodes=15,
    min_samples_leaf=5,
    l2_regularization=1.0,
    random_state=42
)

modelo = Pipeline(
    steps=[
        ("preprocessamento", preprocessamento),
        ("gradient_boosting", gradient_boosting)
    ]
)


# ==========================================
# 6. TREINAR E PREVER
# ==========================================

modelo.fit(X_treino, y_treino)

previsoes = modelo.predict(X_validacao)

previsoes = np.maximum(previsoes, 0)


# ==========================================
# 7. CALCULAR METRICAS
# ==========================================

y_real = y_validacao.to_numpy()

mae = mean_absolute_error(y_real, previsoes)

rmse = np.sqrt(
    mean_squared_error(y_real, previsoes)
)

wape = (
    np.sum(np.abs(y_real - previsoes))
    / np.sum(np.abs(y_real))
    * 100
)


print("=== GRADIENT BOOSTING - VALIDACAO ===")

print(f"Treino: {len(treino)} registros")
print(f"Validação: {len(validacao)} registros")

print(f"\nMAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"WAPE: {wape:.2f}%")


# ==========================================
# 8. COMPARACAO
# ==========================================

print("\n=== COMPARACAO DOS MODELOS ===")

print("Baseline Sazonal: MAE 20.35")
print("Random Forest:   MAE 19.03")
print(f"Gradient Boosting: MAE {mae:.2f}")

if mae < 19.03:
    print("Gradient Boosting superou o Random Forest!")
else:
    print("Random Forest continua melhor.")


# ==========================================
# 9. SALVAR PREVISOES
# ==========================================

resultado = validacao[
    ["mes", "categoria", "unidades_vendidas"]
].copy()

resultado["previsao_gradient_boosting"] = previsoes

pasta_resultados = BASE_DIR / "reports"
pasta_resultados.mkdir(parents=True, exist_ok=True)

resultado.to_csv(
    pasta_resultados / "previsoes_gb_validacao.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nPrevisões salvas em reports/")
