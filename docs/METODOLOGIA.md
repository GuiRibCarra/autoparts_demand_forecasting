# AutoParts Demand Forecasting — Metodologia

## 1. Visão Geral

O **AutoParts Demand Forecasting** é um projeto de Ciência de Dados desenvolvido para prever vendas mensais por categoria de autopeças, utilizando técnicas de análise exploratória, engenharia de atributos e Machine Learning.

O projeto utiliza dados sintéticos provenientes do banco PostgreSQL do projeto [AutoParts BI](https://github.com/GuiRibCarra/AutoParts-BI).

O objetivo é construir e avaliar modelos capazes de estimar a quantidade de unidades vendidas no mês seguinte, fornecendo informações que possam apoiar o planejamento comercial e de estoque.

O desenvolvimento foi organizado nas seguintes etapas:

1. Extração e preparação dos dados.
2. Análise exploratória de séries temporais.
3. Engenharia de atributos.
4. Construção de modelos de referência (*baselines*).
5. Treinamento de modelos de Machine Learning.
6. Comparação e seleção de modelos.
7. Avaliação em um conjunto de teste temporal reservado.
8. Treinamento final e geração de previsões.

**Importante:** todos os dados utilizados são sintéticos. O projeto possui finalidade educacional e de portfólio profissional.

---

## 2. Tecnologias Utilizadas

| Tecnologia | Aplicação |
|---|---|
| Python | Desenvolvimento do fluxo de análise e previsão |
| Pandas | Manipulação, agregação e tratamento dos dados |
| NumPy | Operações numéricas e métricas |
| Matplotlib | Visualização das séries temporais e resultados |
| Seaborn | Visualização exploratória por categoria |
| Scikit-learn | Pré-processamento, treinamento e avaliação |
| PostgreSQL | Fonte dos registros históricos |
| Psycopg2 | Conexão entre Python e PostgreSQL |
| Joblib | Serialização do modelo treinado |

Os principais algoritmos de Machine Learning utilizados foram `RandomForestRegressor` e `HistGradientBoostingRegressor`.

---

## 3. Definição do Problema

O problema foi formulado como uma tarefa de **regressão supervisionada com dados temporais**.

A variável-alvo é a quantidade de unidades vendidas por categoria em determinado mês.

O modelo utiliza informações históricas de vendas e variáveis de calendário para estimar o volume do mês seguinte.

### Unidade de previsão

Cada observação representa uma combinação de:

- Categoria de autopeças.
- Mês de referência.
- Quantidade de unidades vendidas.

O projeto prevê vendas mensais agregadas por categoria, não a quantidade individual de cada SKU.

### Horizonte de previsão

A avaliação foi desenvolvida para um horizonte de **um mês à frente**, considerando a disponibilidade de dados históricos atualizados mensalmente.

Por exemplo, para estimar março de 2025, as vendas reais de fevereiro de 2025 são consideradas conhecidas.

A metodologia não representa uma previsão simultânea de vários meses futuros a partir de uma única data de origem.

### Demanda versus vendas

A quantidade vendida foi utilizada como aproximação da demanda.

Entretanto, vendas observadas e demanda real não são necessariamente equivalentes: situações de ruptura de estoque podem impedir que toda a demanda seja atendida.

Como a base não disponibiliza uma identificação completa da demanda não atendida, o modelo prevê diretamente as **unidades vendidas**.

---

## 4. Origem e Preparação dos Dados

### 4.1 Fonte de dados

Os registros foram extraídos do banco PostgreSQL `autoparts`, desenvolvido anteriormente no projeto AutoParts BI.

A extração utiliza principalmente:

- `fato_vendas`
- `dim_produto`
- `dim_categoria`

As tabelas são relacionadas pelo identificador de produto e pelo identificador de categoria.

### 4.2 Agregação mensal

As vendas transacionais foram agregadas por categoria e mês, utilizando a soma da quantidade vendida.

A operação pode ser representada por:

**Unidades vendidas no mês = Soma das quantidades vendidas nos itens daquela categoria e daquele mês.**

O script responsável pela extração e preparação é:

`src/prepare_data.py`

### 4.3 Características da base

| Característica | Quantidade |
|---|---:|
| Período | Janeiro/2023 a dezembro/2025 |
| Meses | 36 |
| Categorias | 8 |
| Registros mensais | 288 |
| Variável-alvo | `unidades_vendidas` |

O processo também construiu uma grade completa de meses e categorias para representar combinações eventualmente ausentes.

Na preparação inicial, essas combinações foram preenchidas com zero. Essa estratégia pressupõe que a ausência de registros corresponda à ausência de vendas, hipótese que precisaria ser validada em um cenário operacional real.

O arquivo gerado foi:

`data/processed/vendas_mensais_categoria.csv`

---

## 5. Análise Exploratória dos Dados

A análise exploratória foi desenvolvida no arquivo:

`src/exploratory_analysis.py`

Foram realizadas verificações de qualidade, estatísticas descritivas e análises do comportamento temporal.

### 5.1 Qualidade da base

Os resultados obtidos foram:

| Verificação | Resultado |
|---|---:|
| Registros | 288 |
| Colunas iniciais | 3 |
| Valores ausentes | 0 |
| Combinações duplicadas de mês e categoria | 0 |
| Meses por categoria | 36 |

### 5.2 Estatísticas descritivas

A variável `unidades_vendidas` apresentou:

| Estatística | Valor |
|---|---:|
| Média | 469,70 |
| Mediana | 477 |
| Desvio padrão | 77,20 |
| Mínimo | 277 |
| Máximo | 699 |

Essas estatísticas consideram conjuntamente as observações das oito categorias.

### 5.3 Variabilidade entre categorias

Para comparar a dispersão relativa das vendas, foi utilizado o coeficiente de variação:

**CV (%) = (Desvio padrão / Média) × 100**

| Categoria | CV |
|---|---:|
| Arrefecimento | 6,83% |
| Elétrica | 6,84% |
| Filtros e Lubrificantes | 6,89% |
| Acessórios | 7,98% |
| Transmissão | 8,16% |
| Motor | 8,29% |
| Freios | 8,62% |
| Suspensão e Direção | 8,80% |

O coeficiente de variação foi utilizado como medida exploratória de dispersão, não como uma medida direta da dificuldade de previsão.

### 5.4 Investigação de valores extremos

Foi aplicado o método do intervalo interquartil (IQR) separadamente por categoria.

Foram sinalizadas quatro observações potencialmente extremas:

- Elétrica: 2 observações.
- Freios: 1 observação.
- Suspensão e Direção: 1 observação.

Essas observações não foram removidas automaticamente.

Em séries temporais, valores extremos podem refletir sazonalidade ou variações legítimas. Além disso, o IQR não considera explicitamente a ordem temporal.

### 5.5 Sazonalidade

A análise indicou comportamento sazonal recorrente na base sintética.

Os principais resultados foram:

- Novembro: média de 4.123 unidades vendidas.
- Janeiro: média de aproximadamente 3.265,67 unidades.
- Dezembro: média de aproximadamente 3.450,33 unidades.

O comportamento observado motivou a inclusão de atributos de calendário e do mesmo mês do ano anterior.

Como o histórico possui somente três anos e foi gerado sinteticamente, o padrão deve ser interpretado com cautela.

---

## 6. Engenharia de Atributos

A engenharia de atributos foi implementada em:

`src/feature_engineering.py`

O objetivo foi transformar observações históricas em variáveis explicativas disponíveis no momento de cada previsão.

### 6.1 Variáveis utilizadas

| Atributo | Descrição |
|---|---|
| `ano` | Ano da observação |
| `numero_mes` | Mês do calendário, de 1 a 12 |
| `lag_1` | Vendas do mês anterior |
| `lag_2` | Vendas de dois meses antes |
| `lag_3` | Vendas de três meses antes |
| `lag_12` | Vendas do mesmo mês do ano anterior |
| `media_movel_3` | Média das vendas dos três meses anteriores |
| `media_movel_6` | Média das vendas dos seis meses anteriores |
| `categoria` | Identificação da categoria de autopeças |

A variável-alvo permaneceu como `unidades_vendidas`.

### 6.2 Prevenção de vazamento temporal

Os atributos históricos foram calculados respeitando a ordem cronológica de cada categoria.

Por exemplo:

```python
df["media_movel_3"] = (
    df.groupby("categoria")["unidades_vendidas"]
    .transform(
        lambda serie: serie.shift(1).rolling(3).mean()
    )
)
```

O uso de `shift(1)` garante que a média móvel utilize somente períodos anteriores ao mês que se deseja prever.

Esse procedimento evita que o próprio valor-alvo seja incorporado indevidamente à variável explicativa.

### 6.3 Redução da base de modelagem

O atributo `lag_12` exige doze meses anteriores de histórico.

Por esse motivo, as primeiras doze observações de cada categoria não possuem todos os atributos necessários.

Após remover as linhas com histórico insuficiente, a base passou de 288 para **192 registros modeláveis**.

| Característica | Resultado |
|---|---:|
| Registros originais | 288 |
| Registros para modelagem | 192 |
| Meses por categoria para modelagem | 24 |
| Período modelável | Jan/2024–Dez/2025 |

O ano de 2023 continuou sendo utilizado como histórico para a construção dos atributos.

---

## 7. Estratégia de Validação Temporal

Para evitar vazamento de informações futuras, os conjuntos de treinamento, validação e teste foram definidos cronologicamente.

### 7.1 Divisão inicial

| Conjunto | Período | Registros |
|---|---|---:|
| Treinamento | Jan/2024–Dez/2024 | 96 |
| Validação | Jan/2025–Jun/2025 | 48 |
| Teste reservado | Jul/2025–Dez/2025 | 48 |

A validação foi utilizada para comparar os modelos e escolher a abordagem principal.

O conjunto de teste permaneceu reservado durante essa escolha.

### 7.2 Divisão da avaliação final

Após a seleção do Random Forest, os conjuntos de treinamento e validação foram reunidos.

| Conjunto | Período | Registros |
|---|---|---:|
| Treinamento ampliado | Jan/2024–Jun/2025 | 144 |
| Teste final | Jul/2025–Dez/2025 | 48 |

O teste foi utilizado para avaliar o desempenho do modelo selecionado em observações posteriores às utilizadas no treinamento.

### 7.3 Tipo de avaliação

A avaliação utiliza atributos históricos calculados com as vendas efetivamente observadas nos meses anteriores.

Consequentemente, os resultados representam uma avaliação de **previsão de um mês à frente com atualização mensal do histórico**, e não uma previsão de seis meses simultâneos.

Na execução dos experimentos, o modelo permaneceu fixo durante cada período de avaliação; os atributos históricos, por sua vez, utilizaram informações disponíveis até o mês anterior a cada observação.

---

## 8. Modelos Avaliados

Foram considerados quatro métodos.

### 8.1 Baseline — Mês anterior

O primeiro baseline utiliza a quantidade vendida no mês imediatamente anterior como previsão.

**Previsão(t) = Vendas(t − 1)**

Esse método representa uma referência simples, sem treinamento de Machine Learning.

### 8.2 Baseline sazonal

O segundo baseline utiliza as vendas do mesmo mês do ano anterior.

**Previsão(t) = Vendas(t − 12)**

Foi incluído devido aos indícios de sazonalidade anual identificados na análise exploratória.

### 8.3 Random Forest Regressor

O Random Forest combina as previsões de múltiplas árvores de decisão.

Os parâmetros utilizados foram:

| Parâmetro | Valor |
|---|---|
| `n_estimators` | 300 |
| `max_depth` | 8 |
| `min_samples_leaf` | 2 |
| `random_state` | 42 |
| `n_jobs` | -1 |

As categorias foram transformadas por meio de `OneHotEncoder`, dentro de um pipeline do Scikit-learn.

O modelo foi desenvolvido em:

`src/train_random_forest.py`

### 8.4 HistGradientBoostingRegressor

O HistGradientBoosting constrói árvores sequencialmente para reduzir os erros de previsão.

Os parâmetros utilizados foram:

| Parâmetro | Valor |
|---|---|
| `max_iter` | 200 |
| `learning_rate` | 0.05 |
| `max_leaf_nodes` | 15 |
| `min_samples_leaf` | 5 |
| `l2_regularization` | 1.0 |
| `random_state` | 42 |

O modelo foi desenvolvido em:

`src/train_gradient_boosting.py`

Ambos os modelos de Machine Learning utilizaram os mesmos atributos e conjuntos temporais na comparação inicial.

---

## 9. Métricas de Avaliação

Foram utilizadas três métricas.

### 9.1 Mean Absolute Error (MAE)

Mede o erro absoluto médio das previsões.

\[
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
\]

Sua unidade corresponde à variável-alvo: unidades vendidas.

### 9.2 Root Mean Squared Error (RMSE)

Mede a raiz quadrada da média dos erros quadráticos.

\[
RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
\]

O RMSE penaliza erros maiores mais intensamente que o MAE.

### 9.3 Weighted Absolute Percentage Error (WAPE)

Relaciona a soma dos erros absolutos à soma dos valores reais absolutos.

\[
WAPE = \frac{\sum_{i=1}^{n}|y_i-\hat{y}_i|}{\sum_{i=1}^{n}|y_i|}\times100
\]

O WAPE foi utilizado para apresentar o erro agregado em termos percentuais.

Valores menores indicam melhor desempenho nas três métricas.

---

## 10. Seleção do Modelo

Na validação, o Random Forest apresentou o menor MAE entre os quatro métodos avaliados.

A seleção considerou o desempenho agregado no período de janeiro a junho de 2025.

A comparação por categoria também foi realizada para identificar diferenças de comportamento, mas não foi utilizada para definir um modelo diferente para cada categoria.

Essa decisão evitou selecionar múltiplos modelos com base em apenas seis observações de validação por categoria.

O Random Forest global foi então escolhido para a avaliação final.

---

## 11. Avaliação Final

O modelo selecionado foi treinado novamente com 144 registros, correspondentes a janeiro de 2024 até junho de 2025.

A avaliação foi realizada nos 48 registros de julho a dezembro de 2025.

O baseline sazonal foi utilizado como referência.

Os resultados detalhados estão disponíveis em:

[Resultados dos Experimentos](RESULTADOS.md)

A interpretação do teste foi mantida separada da seleção do modelo, evitando utilizar o conjunto de teste para ajustar os hiperparâmetros.

---

## 12. Treinamento Final e Geração de Previsões

Após a avaliação, o Random Forest foi treinado novamente utilizando todos os **192 registros modeláveis**, correspondentes a janeiro de 2024 até dezembro de 2025.

Os dados de 2023 permaneceram disponíveis como histórico para construção dos atributos.

O script responsável por essa etapa é:

`src/forecast_next_month.py`

### Previsão para janeiro de 2026

Os atributos foram construídos a partir das vendas conhecidas até dezembro de 2025.

O modelo gerou uma previsão individual para cada uma das oito categorias.

As previsões foram limitadas inferiormente a zero e arredondadas para números inteiros de unidades.

O resultado agregado foi de **3.395 unidades previstas** para janeiro de 2026.

O modelo treinado foi armazenado em:

`models/random_forest_final.joblib`

O arquivo com as previsões foi salvo em:

`reports/previsao_janeiro_2026.csv`

Essa etapa representa uma simulação retrospectiva de previsão, com origem no encerramento de dezembro de 2025.

---

## 13. Reprodutibilidade

O projeto contém scripts separados para cada etapa do fluxo de trabalho.

| Script | Responsabilidade |
|---|---|
| `prepare_data.py` | Extrair e agregar os dados do PostgreSQL |
| `exploratory_analysis.py` | Análise exploratória |
| `feature_engineering.py` | Criar atributos temporais |
| `evaluate_baselines.py` | Avaliar os métodos de referência |
| `train_random_forest.py` | Treinar e validar Random Forest |
| `train_gradient_boosting.py` | Treinar e validar Gradient Boosting |
| `compare_models.py` | Comparar modelos por categoria na validação |
| `final_evaluation.py` | Avaliar o modelo selecionado no teste |
| `analyze_final_results.py` | Analisar os erros e gerar gráficos |
| `forecast_next_month.py` | Treinar o modelo final e gerar previsões |
| `visualize_forecast.py` | Produzir a visualização da previsão |

O script `test_connection.py` permite verificar a conexão com o PostgreSQL.

Os dados preparados, resultados e gráficos foram salvos em diretórios específicos para facilitar a auditoria e a reprodução dos experimentos.

---

## 14. Limitações Metodológicas

As principais limitações são:

1. **Dados sintéticos:** os padrões observados podem refletir regras do processo de geração da base, e não comportamentos naturais de mercado.
2. **Histórico reduzido:** cada categoria possui somente 36 meses de vendas, dos quais 24 são diretamente modeláveis.
3. **Avaliação temporal limitada:** a validação e o teste possuem seis meses cada, restringindo conclusões sobre estabilidade de longo prazo.
4. **Previsão agregada:** os resultados são produzidos por categoria, não por SKU.
5. **Demanda não observada:** a variável-alvo representa vendas efetivamente registradas.
6. **Ausência de variáveis externas:** o modelo não utiliza preços futuros, promoções, condições macroeconômicas, feriados específicos ou rupturas de estoque.
7. **Dependência de histórico atualizado:** a aplicação pressupõe a disponibilidade das vendas reais dos meses anteriores.
8. **Incerteza:** o modelo produz previsões pontuais, sem intervalos de previsão calibrados.
9. **Generalização:** a melhoria observada no teste não garante superioridade em outros períodos ou bases de dados.

---

## 15. Conclusão Metodológica

O AutoParts Demand Forecasting foi desenvolvido com uma abordagem orientada por evidências.

O processo começou pela compreensão dos dados e pela construção de baselines simples, avançando para modelos de Machine Learning somente após a identificação de características temporais relevantes.

A divisão cronológica, a criação de atributos baseados exclusivamente no passado e a reserva de um conjunto de teste foram fundamentais para uma avaliação mais realista.

O projeto demonstra a aplicação integrada de preparação de dados, análise estatística, engenharia de atributos, regressão supervisionada e avaliação temporal em um problema de previsão de vendas.

**Todos os experimentos foram realizados com dados sintéticos e possuem finalidade educacional e de demonstração profissional.**