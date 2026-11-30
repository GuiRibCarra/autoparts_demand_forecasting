
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ==========================================
# 1. CAMINHOS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. CARREGAR DADOS
# ==========================================

historico = pd.read_csv(
    DATA_DIR / "vendas_mensais_categoria.csv",
    parse_dates=["mes"]
)

features = pd.read_csv(
    DATA_DIR / "features_mensais.csv",
    parse_dates=["mes"]
)

historico = historico.sort_values(
    ["categoria", "mes"]
).reset_index(drop=True)

# Trabalhar somente com a base até dezembro de 2025
historico = historico[
    historico["mes"] <= "2025-12-01"
].copy()

features = features[
    features["mes"] <= "2025-12-01"
].copy()


# ==========================================
# 3. DEFINIR ATRIBUTOS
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


# ==========================================
# 4. TREINAR MODELO DEFINITIVO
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

X = features[atributos]
y = features["unidades_vendidas"]

modelo.fit(X, y)

print("=== MODELO DEFINITIVO ===")
print(f"Registros de treinamento: {len(features)}")


# ==========================================
# 5. PREPARAR PREVISOES PARA JAN/2026
# ==========================================

data_previsao = pd.Timestamp("2026-01-01")
novos_registros = []

for categoria, grupo in historico.groupby("categoria"):

    grupo = grupo.sort_values("mes")

    vendas = grupo["unidades_vendidas"].to_numpy()

    # Precisamos de 12 meses anteriores
    if len(vendas) < 12:
        raise ValueError(
            f"Historico insuficiente: {categoria}"
        )

    if grupo["mes"].max() != pd.Timestamp("2025-12-01"):
        raise ValueError(
            f"Ultimo mes inesperado: {categoria}"
        )

    novos_registros.append({
        "mes": data_previsao,
        "categoria": categoria,
        "ano": data_previsao.year,
        "numero_mes": data_previsao.month,
        "lag_1": vendas[-1],
        "lag_2": vendas[-2],
        "lag_3": vendas[-3],
        "lag_12": vendas[-12],
        "media_movel_3": vendas[-3:].mean(),
        "media_movel_6": vendas[-6:].mean()
    })

futuro = pd.DataFrame(novos_registros)


# ==========================================
# 6. GERAR PREVISOES
# ==========================================

previsoes = modelo.predict(futuro[atributos])

previsoes = np.maximum(previsoes, 0)
previsoes = np.rint(previsoes).astype(int)

resultado = futuro[["mes", "categoria"]].copy()

resultado["unidades_previstas"] = previsoes

resultado = resultado.sort_values(
    "unidades_previstas",
    ascending=False
).reset_index(drop=True)

print("\n=== PREVISAO PARA JANEIRO DE 2026 ===")
print(resultado.to_string(index=False))

print(
    "\nTotal previsto:",
    resultado["unidades_previstas"].sum()
)


# ==========================================
# 7. SALVAR MODELO E PREVISOES
# ==========================================

joblib.dump(
    modelo,
    MODELS_DIR / "random_forest_final.joblib"
)

resultado.to_csv(
    REPORTS_DIR / "previsao_janeiro_2026.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nArquivos salvos com sucesso!")
