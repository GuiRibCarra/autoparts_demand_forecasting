from pathlib import Path
import os
from getpass import getpass

import pandas as pd
import psycopg2


# Caminho principal do projeto
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Conexão com PostgreSQL
password = os.getenv("AUTOPARTS_DB_PASSWORD")

if not password:
    password = getpass("Senha do PostgreSQL: ")

connection = psycopg2.connect(
    host="localhost",
    port=5432,
    dbname="autoparts",
    user="postgres",
    password=password
)


# Extração das vendas mensais por categoria
query = """
SELECT
    DATE_TRUNC('month', v.data_venda)::date AS mes,
    c.categoria,
    SUM(v.quantidade) AS unidades_vendidas
FROM autoparts_bi.fato_vendas v
JOIN autoparts_bi.dim_produto p
    ON v.id_produto = p.id_produto
JOIN autoparts_bi.dim_categoria c
    ON p.id_categoria = c.id_categoria
GROUP BY
    DATE_TRUNC('month', v.data_venda)::date,
    c.categoria
ORDER BY
    mes,
    c.categoria;
"""

try:
    with connection.cursor() as cursor:
        cursor.execute(query)
        registros = cursor.fetchall()
        colunas = [coluna[0] for coluna in cursor.description]

    df = pd.DataFrame(registros, columns=colunas)
finally:
    connection.close()


# Padronização dos tipos
df["mes"] = pd.to_datetime(df["mes"])
df["unidades_vendidas"] = df["unidades_vendidas"].astype(int)


# Construir a grade completa de meses e categorias
meses = pd.date_range(
    start="2023-01-01",
    end="2025-12-01",
    freq="MS"
)

categorias = sorted(df["categoria"].unique())

grade = pd.MultiIndex.from_product(
    [meses, categorias],
    names=["mes", "categoria"]
)

df = (
    df.set_index(["mes", "categoria"])
      .reindex(grade, fill_value=0)
      .reset_index()
      .sort_values(["categoria", "mes"])
      .reset_index(drop=True)
)


# Salvar os dados preparados
arquivo_saida = OUTPUT_DIR / "vendas_mensais_categoria.csv"

df.to_csv(
    arquivo_saida,
    index=False,
    encoding="utf-8-sig"
)


print("\nDados preparados com sucesso!")
print(f"Quantidade de registros: {len(df)}")
print(f"Categorias: {df['categoria'].nunique()}")
print(f"Meses: {df['mes'].nunique()}")

print("\nPrimeiras linhas:")
print(df.head(10))

print(f"\nArquivo salvo em: {arquivo_saida}")