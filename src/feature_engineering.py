
from pathlib import Path
import pandas as pd

# Caminhos do projeto
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "vendas_mensais_categoria.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "features_mensais.csv"
)

# Carregar a base
df = pd.read_csv(INPUT_FILE, parse_dates=["mes"])

# Garantir ordem cronológica por categoria
df = df.sort_values(
    ["categoria", "mes"]
).reset_index(drop=True)

# Variáveis de calendário
df["ano"] = df["mes"].dt.year
df["numero_mes"] = df["mes"].dt.month

# Vendas de períodos anteriores
grupo = df.groupby("categoria")["unidades_vendidas"]

df["lag_1"] = grupo.shift(1)
df["lag_2"] = grupo.shift(2)
df["lag_3"] = grupo.shift(3)
df["lag_12"] = grupo.shift(12)

# Médias móveis usando apenas dados anteriores
df["media_movel_3"] = (
    df.groupby("categoria")["unidades_vendidas"]
    .transform(
        lambda serie: serie.shift(1).rolling(3).mean()
    )
)

df["media_movel_6"] = (
    df.groupby("categoria")["unidades_vendidas"]
    .transform(
        lambda serie: serie.shift(1).rolling(6).mean()
    )
)

# Remover linhas sem histórico suficiente
df_modelo = df.dropna().copy()

# Garantir a categoria como texto
df_modelo["categoria"] = df_modelo["categoria"].astype(str)

# Salvar
df_modelo.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("=== ENGENHARIA DE ATRIBUTOS ===")

print(f"Registros originais: {len(df)}")
print(f"Registros disponíveis para modelagem: {len(df_modelo)}")

print("\nColunas criadas:")
print(df_modelo.columns.tolist())

print("\nPrimeiras linhas:")
print(df_modelo.head(10).to_string(index=False))

print(f"\nArquivo salvo em: {OUTPUT_FILE}")
