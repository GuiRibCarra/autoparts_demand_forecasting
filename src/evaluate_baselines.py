
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==========================================
# 1. CARREGAR OS DADOS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

arquivo = (
    BASE_DIR / "data" / "processed"
    / "features_mensais.csv"
)

df = pd.read_csv(arquivo, parse_dates=["mes"])

df = df.sort_values(["mes", "categoria"]).reset_index(drop=True)


# ==========================================
# 2. DIVISAO CRONOLOGICA
# ==========================================

treino = df[df["mes"] < "2025-01-01"].copy()

validacao = df[
    (df["mes"] >= "2025-01-01")
    & (df["mes"] < "2025-07-01")
].copy()

teste = df[df["mes"] >= "2025-07-01"].copy()

print("=== DIVISAO DOS DADOS ===")
print(f"Treino: {len(treino)} registros")
print(f"Validação: {len(validacao)} registros")
print(f"Teste reservado: {len(teste)} registros")


# ==========================================
# 3. FUNCAO DE AVALIACAO
# ==========================================

def avaliar_modelo(y_real, y_previsto):

    mae = mean_absolute_error(y_real, y_previsto)

    rmse = np.sqrt(
        mean_squared_error(y_real, y_previsto)
    )

    denominador = np.sum(np.abs(y_real))

    wape = (
        np.sum(np.abs(y_real - y_previsto))
        / denominador * 100
        if denominador != 0
        else np.nan
    )

    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "WAPE (%)": round(wape, 2)
    }


# ==========================================
# 4. BASELINE: MES ANTERIOR
# ==========================================

y_real = validacao["unidades_vendidas"].to_numpy()

previsao_mes_anterior = (
    validacao["lag_1"].to_numpy()
)

resultado_mes_anterior = avaliar_modelo(
    y_real,
    previsao_mes_anterior
)


# ==========================================
# 5. BASELINE: MESMO MES DO ANO ANTERIOR
# ==========================================

previsao_sazonal = (
    validacao["lag_12"].to_numpy()
)

resultado_sazonal = avaliar_modelo(
    y_real,
    previsao_sazonal
)


# ==========================================
# 6. COMPARACAO
# ==========================================

resultados = pd.DataFrame(
    [
        {
            "Modelo": "Mês anterior",
            **resultado_mes_anterior
        },
        {
            "Modelo": "Sazonal (12 meses)",
            **resultado_sazonal
        }
    ]
)

print("\n=== RESULTADOS NA VALIDACAO ===")
print(resultados.to_string(index=False))


# ==========================================
# 7. SALVAR RESULTADOS
# ==========================================

pasta_resultados = BASE_DIR / "reports"
pasta_resultados.mkdir(parents=True, exist_ok=True)

resultados.to_csv(
    pasta_resultados / "resultados_baselines_validacao.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nResultados salvos em reports/")
