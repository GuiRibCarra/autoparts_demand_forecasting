import os
import psycopg2
from getpass import getpass

# Configuração da conexão
host = "localhost"
port = "5432"
database = "autoparts"
user = "postgres"

# A senha não fica armazenada no código
password = os.getenv("AUTOPARTS_DB_PASSWORD")

if not password:
    password = getpass("Senha do PostgreSQL: ")

try:
    connection = psycopg2.connect(
        host=host,
        port=port,
        dbname=database,
        user=user,
        password=password
    )

    cursor = connection.cursor()

    cursor.execute("""
        SELECT COUNT(*)
        FROM autoparts_bi.fato_vendas;
    """)

    total = cursor.fetchone()[0]

    print("Conexão realizada com sucesso!")
    print(f"Total de registros de vendas: {total:,}")

    cursor.close()
    connection.close()

except psycopg2.Error as error:
    print("Erro ao conectar ao PostgreSQL:")
    print(error)
