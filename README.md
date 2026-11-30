# AutoParts Demand Forecasting — Previsão de Vendas com Machine Learning

**Projeto de Ciência de Dados | Python • Pandas • Scikit-learn • PostgreSQL • Séries Temporais**

O **AutoParts Demand Forecasting** é um projeto de Ciência de Dados desenvolvido para prever a quantidade mensal de unidades vendidas por categoria de autopeças.

Utilizando dados sintéticos provenientes do projeto [AutoParts BI](https://github.com/GuiRibCarra/AutoParts-BI), a solução aplica análise exploratória, engenharia de atributos temporais, modelos de regressão e avaliação cronológica para investigar a capacidade de previsão das vendas.

O objetivo é demonstrar como técnicas de Machine Learning podem apoiar o planejamento comercial e fornecer informações relevantes para decisões de estoque.

> **Nota:** todos os dados utilizados são sintéticos e representam uma empresa fictícia. Os resultados possuem finalidade educacional e de portfólio profissional.

---

## 1. Problema de Negócio

Empresas que comercializam autopeças precisam planejar compras e estoques considerando possíveis variações na demanda.

Estimativas imprecisas podem contribuir para excesso de mercadorias, capital imobilizado ou indisponibilidade de produtos.

Este projeto busca responder à seguinte pergunta:

**Quantas unidades de cada categoria de autopeças serão vendidas no próximo mês, considerando o histórico de vendas disponível?**

A variável prevista é a quantidade de unidades efetivamente vendidas. Ela é utilizada como aproximação da demanda, pois a base não registra integralmente possíveis vendas perdidas por ruptura de estoque.

### Objetivos

- Investigar padrões históricos, tendências e sazonalidade.
- Preparar séries temporais mensais por categoria.
- Criar atributos baseados em informações históricas.
- Comparar modelos de referência e algoritmos de Machine Learning.
- Avaliar a capacidade preditiva em períodos futuros.
- Gerar previsões mensais que possam apoiar o planejamento.

---

## 2. Principais Resultados

<text>**Modelo selecionado: Random Forest Regressor**</text>

O Random Forest apresentou o menor erro absoluto médio na validação e superou o baseline sazonal no teste final reservado.

| Indicador | Resultado |
|---|---:|
| MAE no teste final | **26,22 unidades** |
| RMSE no teste final | **34,36 unidades** |
| WAPE no teste final | **5,32%** |
| Redução do MAE em relação ao baseline sazonal | **7,25%** |
| Categorias com menor MAE do que o baseline no teste | **5 de 8** |
| Previsão agregada para janeiro/2026 | **3.395 unidades** |

Os resultados foram obtidos com avaliação temporal de um mês à frente, utilizando atributos históricos atualizados mensalmente.

A redução observada não garante superioridade do modelo em outros períodos ou conjuntos de dados.

### Visualização da previsão

![Previsão de janeiro de 2026](reports/figures/previsao_janeiro_2026.png)

O gráfico apresenta as vendas observadas durante 2025 e a previsão produzida para janeiro de 2026.

A linha tracejada representa a previsão do modelo, separada dos dados históricos.

---

## 3. Tecnologias Utilizadas

| Tecnologia | Aplicação |
|---|---|
| **Python** | Desenvolvimento do fluxo de análise e previsão |
| **Pandas** | Preparação, agregação e manipulação dos dados |
| **NumPy** | Operações numéricas e métricas |
| **Matplotlib** | Visualização de resultados e séries temporais |
| **Seaborn** | Análise exploratória |
| **Scikit-learn** | Pré-processamento, treinamento e avaliação |
| **PostgreSQL** | Fonte dos dados históricos |
| **Psycopg2** | Conexão Python–PostgreSQL |
| **Joblib** | Persistência do modelo treinado |
| **Git/GitHub** | Versionamento e documentação |

### Técnicas aplicadas

- Análise exploratória de séries temporais.
- Estatística descritiva e coeficiente de variação.
- Investigação exploratória de valores extremos por IQR.
- Engenharia de atributos com *lags* e médias móveis.
- Codificação de variáveis categóricas com One-Hot Encoding.
- Treinamento de Random Forest e Gradient Boosting.
- Validação cronológica e teste final reservado.
- Avaliação com MAE, RMSE e WAPE.
- Análise de erros por categoria.
- Previsão de vendas para o mês seguinte.

---

## 4. Base de Dados

O projeto utiliza dados sintéticos de vendas de uma empresa fictícia do setor de autopeças.

A base original foi extraída do PostgreSQL e agregada mensalmente por categoria.

| Característica | Quantidade |
|---|---:|
| Período histórico | Janeiro/2023–Dezembro/2025 |
| Categorias | 8 |
| Meses | 36 |
| Observações mensais | 288 |
| Registros modeláveis após criação dos atributos | 192 |
| Variável-alvo | `unidades_vendidas` |

### Categorias

Acessórios, Arrefecimento, Elétrica, Filtros e Lubrificantes, Freios, Motor, Suspensão e Direção e Transmissão.

### Arquivos preparados

- `data/processed/vendas_mensais_categoria.csv`: base mensal por categoria.
- `data/processed/features_mensais.csv`: base com variáveis históricas utilizadas pelos modelos.

A extração dos dados utiliza as tabelas de vendas, produtos e categorias do banco `autoparts`.

---

## 5. Análise Exploratória

A análise exploratória identificou diferenças de volume e variabilidade entre as categorias, além de indícios de sazonalidade anual.

O volume de vendas apresentou picos próximos de novembro e quedas relevantes em dezembro e janeiro.

### Evolução mensal das vendas

![Evolução mensal das vendas](reports/figures/evolucao_mensal_vendas.png)

### Evolução por categoria

![Evolução das vendas por categoria](reports/figures/evolucao_categorias.png)

Alguns resultados observados:

- Novembro apresentou média de **4.123 unidades vendidas**.
- Janeiro apresentou média de aproximadamente **3.265,67 unidades**.
- A categoria Suspensão e Direção teve o maior volume acumulado no período, com **20.038 unidades**.
- Arrefecimento apresentou o menor coeficiente de variação relativa entre as categorias, com **6,83%**.

Essas descobertas orientaram a escolha das variáveis temporais utilizadas na modelagem.

---

## 6. Engenharia de Atributos

Para representar informações disponíveis antes de cada previsão, foram criados os seguintes atributos:

| Atributo | Descrição |
|---|---|
| `ano` | Ano da observação |
| `numero_mes` | Mês do calendário |
| `lag_1` | Vendas do mês anterior |
| `lag_2` | Vendas de dois meses antes |
| `lag_3` | Vendas de três meses antes |
| `lag_12` | Vendas do mesmo mês do ano anterior |
| `media_movel_3` | Média dos três meses anteriores |
| `media_movel_6` | Média dos seis meses anteriores |
| `categoria` | Categoria de autopeças |

Os atributos históricos foram calculados por categoria, respeitando a ordem temporal e utilizando operações como `shift()`.

Isso impede que o valor do próprio mês previsto seja incorporado indevidamente aos atributos.

Como `lag_12` exige doze meses anteriores, a base de modelagem passou a conter 192 registros.

---

## 7. Modelos Avaliados

Foram comparadas quatro abordagens.

| Modelo | Descrição |
|---|---|
| Mês anterior | Repete as vendas registradas no mês anterior |
| Sazonal (12 meses) | Utiliza as vendas do mesmo mês do ano anterior |
| Random Forest | Modelo global baseado em múltiplas árvores de decisão |
| HistGradientBoosting | Modelo global baseado em árvores construídas sequencialmente |

Os modelos de Machine Learning utilizaram as mesmas variáveis explicativas e o mesmo período de validação.

### Resultados na validação

**Período: janeiro a junho de 2025 — 48 observações.**

| Modelo | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Mês anterior | 26,10 | 30,36 | 5,66% |
| Sazonal | 20,35 | 25,57 | 4,41% |
| **Random Forest** | **19,03** | **23,63** | **4,13%** |
| Gradient Boosting | 19,64 | 26,32 | 4,26% |

O Random Forest apresentou o menor erro agregado e foi selecionado para avaliação final.

---

## 8. Avaliação Temporal

A divisão dos dados foi realizada cronologicamente para preservar a ordem dos acontecimentos e reduzir o risco de vazamento de informações futuras.

### Validação inicial

| Conjunto | Período | Registros |
|---|---|---:|
| Treinamento | Jan/2024–Dez/2024 | 96 |
| Validação | Jan/2025–Jun/2025 | 48 |
| Teste reservado | Jul/2025–Dez/2025 | 48 |

Após selecionar o modelo, treinamento e validação foram reunidos, resultando em 144 registros para a avaliação final.

### Resultados do teste final

**Período: julho a dezembro de 2025 — 48 observações.**

| Modelo | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Baseline sazonal | 28,27 | 34,37 | 5,74% |
| **Random Forest** | **26,22** | **34,36** | **5,32%** |

O Random Forest reduziu o MAE em aproximadamente 7,25% frente ao baseline sazonal.

A vantagem no RMSE foi praticamente nula.

### Demanda observada versus prevista

![Demanda observada versus prevista](reports/figures/previsoes_teste_final.png)

### Erro por categoria

![MAE por categoria no teste](reports/figures/mae_categoria_teste.png)

O Random Forest apresentou menor MAE em cinco das oito categorias.

As categorias Acessórios e Freios apresentaram melhorias relevantes. Já em Suspensão e Direção, Arrefecimento e Transmissão, o baseline sazonal teve desempenho superior.

Esse resultado evidencia a importância de avaliar modelos tanto de maneira agregada quanto por categoria.

A análise completa está disponível em [Resultados dos Experimentos](docs/RESULTADOS.md).

---

## 9. Previsão para Janeiro de 2026

Após a avaliação, o Random Forest foi treinado novamente utilizando todos os 192 registros modeláveis disponíveis até dezembro de 2025.

Foram geradas previsões para as oito categorias no mês seguinte.

| Categoria | Unidades previstas |
|---|---:|
| Transmissão | 506 |
| Suspensão e Direção | 480 |
| Filtros e Lubrificantes | 434 |
| Acessórios | 432 |
| Elétrica | 426 |
| Arrefecimento | 425 |
| Motor | 353 |
| Freios | 339 |
| **Total previsto** | **3.395** |

A previsão agregada ficou aproximadamente 3,96% acima da média histórica dos meses de janeiro disponíveis na base.

Essa comparação indica plausibilidade em relação ao comportamento histórico, mas não comprova a precisão da previsão.

**Nota temporal:** a previsão de janeiro de 2026 foi produzida utilizando somente dados até dezembro de 2025 e representa uma simulação retrospectiva. Não deve ser interpretada como previsão operacional atualizada.

---

## 10. Estrutura do Repositório

```text
autoparts_demand_forecasting/
├── data/
│   ├── raw/
│   └── processed/
│       ├── vendas_mensais_categoria.csv
│       └── features_mensais.csv
├── docs/
│   ├── METODOLOGIA.md
│   └── RESULTADOS.md
├── models/
│   └── random_forest_final.joblib
├── notebooks/
├── reports/
│   ├── figures/
│   │   ├── evolucao_categorias.png
│   │   ├── evolucao_mensal_vendas.png
│   │   ├── mae_categoria_teste.png
│   │   ├── previsao_janeiro_2026.png
│   │   └── previsoes_teste_final.png
│   └── arquivos CSV dos experimentos
├── src/
│   ├── analyze_final_results.py
│   ├── compare_models.py
│   ├── evaluate_baselines.py
│   ├── exploratory_analysis.py
│   ├── feature_engineering.py
│   ├── final_evaluation.py
│   ├── forecast_next_month.py
│   ├── prepare_data.py
│   ├── test_connection.py
│   ├── train_gradient_boosting.py
│   ├── train_random_forest.py
│   └── visualize_forecast.py
├── .gitignore
├── README.md
└── requirements.txt
```

A pasta `.venv/` contém o ambiente virtual local e não deve ser incluída no repositório.

---

## 11. Como Reproduzir o Projeto

### Pré-requisitos

- Python 3.10 ou superior.
- Dependências listadas em `requirements.txt`.
- PostgreSQL para realizar novamente a extração dos dados.
- Acesso à base sintética do AutoParts BI, caso queira reproduzir o processo desde a origem.

### 1. Clonar o repositório

Após a publicação no GitHub:

```bash
git clone https://github.com/GuiRibCarra/autoparts_demand_forecasting.git
cd autoparts_demand_forecasting
```

### 2. Criar o ambiente virtual

```bash
python -m venv .venv
```

No PowerShell do Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Instalar dependências

```bash
python -m pip install -r requirements.txt
```

### 4. Preparar os dados

Os arquivos CSV preparados já estão incluídos no repositório, permitindo executar os experimentos sem uma conexão ativa com o PostgreSQL.

Para regenerar os dados a partir do banco original, é necessário configurar o PostgreSQL e executar:

```bash
python src/prepare_data.py
```

Esse script solicita a senha do PostgreSQL durante a execução, caso a variável de ambiente `AUTOPARTS_DB_PASSWORD` não esteja definida.

### 5. Executar análise exploratória e engenharia de atributos

```bash
python src/exploratory_analysis.py
python src/feature_engineering.py
```

### 6. Avaliar os baselines e modelos

```bash
python src/evaluate_baselines.py
python src/train_random_forest.py
python src/train_gradient_boosting.py
python src/compare_models.py
```

### 7. Executar avaliação final

```bash
python src/final_evaluation.py
python src/analyze_final_results.py
```

### 8. Gerar previsão e visualização

```bash
python src/forecast_next_month.py
python src/visualize_forecast.py
```

**Observação:** o script de previsão está configurado para reproduzir o experimento de janeiro de 2026 com histórico encerrado em dezembro de 2025. Para outros períodos, o processo precisa ser adaptado e validado.

---

## 12. Documentação Técnica

Para detalhes sobre os procedimentos e os resultados, consulte:

| Documento | Conteúdo |
|---|---|
| [Metodologia](docs/METODOLOGIA.md) | Preparação, atributos, modelos e validação temporal |
| [Resultados](docs/RESULTADOS.md) | Métricas, comparações, erros por categoria e previsões |
| [Resultados finais CSV](reports/metricas_teste_final.csv) | Métricas do teste reservado |
| [Previsões janeiro/2026](reports/previsao_janeiro_2026.csv) | Quantidades previstas por categoria |

---

## 13. Limitações

Este projeto apresenta limitações importantes:

- Os dados são sintéticos e não representam a operação de uma empresa real.
- Existem somente 36 meses de histórico por categoria.
- Os períodos de validação e teste contêm seis meses cada.
- A variável-alvo representa vendas observadas, não necessariamente toda a demanda.
- As previsões são mensais por categoria, não por SKU.
- Os modelos não consideram preços futuros, promoções ou fatores macroeconômicos.
- A avaliação pressupõe disponibilidade de histórico atualizado até o mês anterior.
- Não foram produzidos intervalos de previsão calibrados.
- Resultados obtidos no teste não garantem desempenho equivalente em dados futuros.

---

## 14. Possíveis Evoluções

As próximas melhorias possíveis incluem:

- Validação temporal com múltiplas janelas.
- Comparação com métodos adicionais de séries temporais.
- Inclusão de variáveis externas.
- Previsões individualizadas por produto.
- Avaliação de modelos específicos por categoria.
- Estimativa de intervalos de previsão.
- Integração com dashboards e indicadores de estoque.
- Desenvolvimento de uma API ou interface para utilização do modelo.

Essas melhorias são propostas futuras, não funcionalidades já implementadas.

---

## 15. Conclusão

O **AutoParts Demand Forecasting** demonstra um fluxo completo de Ciência de Dados, desde a extração e preparação dos dados até a construção, avaliação e utilização de modelos preditivos.

A comparação com baselines permitiu verificar se o uso de Machine Learning realmente trouxe melhorias em relação a métodos mais simples.

O Random Forest apresentou o melhor desempenho agregado na validação e manteve vantagem sobre o baseline sazonal no teste final, alcançando **MAE de 26,22 unidades e WAPE de 5,32%**.

O modelo também foi utilizado para gerar uma previsão agregada de **3.395 unidades para janeiro de 2026**, distribuídas entre oito categorias.

Além do resultado numérico, o projeto destaca a importância da validação cronológica, da prevenção de vazamento temporal, da análise dos erros e da interpretação crítica das limitações.

O trabalho reúne competências de **Python, análise exploratória, engenharia de atributos, Machine Learning, avaliação estatística e comunicação de resultados**, aplicadas a um problema de negócio simulado.

---

**Projeto desenvolvido para fins educacionais e de portfólio profissional, utilizando exclusivamente dados sintéticos.**