# AutoParts Demand Forecasting — Resultados e Análise dos Modelos

## 1. Resumo Executivo

O projeto AutoParts Demand Forecasting avaliou quatro métodos para prever vendas mensais de oito categorias de autopeças, utilizando dados sintéticos de 2023 a 2025.

Os experimentos compararam dois modelos simples de referência com dois algoritmos de Machine Learning:

- Baseline do mês anterior.
- Baseline sazonal de 12 meses.
- Random Forest Regressor.
- HistGradientBoostingRegressor.

O **Random Forest apresentou o menor erro absoluto médio na validação e superou o baseline sazonal no teste final**.

### Resultado principal

| Indicador | Resultado |
|---|---:|
| Modelo selecionado | Random Forest Regressor |
| MAE no teste final | 26,22 unidades |
| RMSE no teste final | 34,36 unidades |
| WAPE no teste final | 5,32% |
| Redução do MAE frente ao baseline sazonal | 7,25% |
| Previsão para janeiro de 2026 | 3.395 unidades |

A melhoria foi observada em uma base sintética e em um período de teste limitado a seis meses.

---

## 2. Resultados da Análise Exploratória

### 2.1 Volume histórico por categoria

O volume total de unidades vendidas entre 2023 e 2025 apresentou a seguinte distribuição:

| Categoria | Unidades vendidas |
|---|---:|
| Suspensão e Direção | 20.038 |
| Transmissão | 19.535 |
| Filtros e Lubrificantes | 18.064 |
| Acessórios | 17.571 |
| Arrefecimento | 17.075 |
| Elétrica | 16.627 |
| Motor | 13.999 |
| Freios | 12.365 |

Suspensão e Direção apresentou o maior volume acumulado de unidades vendidas, enquanto Freios registrou o menor.

Essa distribuição evidencia diferenças importantes de escala entre as categorias.

### 2.2 Evolução anual

| Ano | Unidades vendidas |
|---|---:|
| 2023 | 44.508 |
| 2024 | 44.999 |
| 2025 | 45.767 |

Os volumes anuais apresentaram crescimento moderado durante o período analisado.

### 2.3 Sazonalidade

A média de unidades vendidas por mês do calendário foi:

| Mês | Média de unidades |
|---|---:|
| Janeiro | 3.265,67 |
| Fevereiro | 3.520,67 |
| Março | 3.731,00 |
| Abril | 3.688,00 |
| Maio | 3.818,33 |
| Junho | 3.884,33 |
| Julho | 3.994,33 |
| Agosto | 3.860,67 |
| Setembro | 3.793,67 |
| Outubro | 3.961,33 |
| Novembro | 4.123,00 |
| Dezembro | 3.450,33 |

**Principal observação:** novembro apresentou o maior volume médio, enquanto janeiro apresentou o menor.

A queda média de novembro para dezembro foi de aproximadamente 16,3%.

Esse comportamento motivou a inclusão de atributos sazonais, especialmente `numero_mes` e `lag_12`.

### Visualização histórica

![Evolução mensal das vendas](../reports/figures/evolucao_mensal_vendas.png)

![Evolução das vendas por categoria](../reports/figures/evolucao_categorias.png)

---

## 3. Comparação dos Modelos na Validação

A validação utilizou 48 registros, referentes a janeiro até junho de 2025.

Os modelos de Machine Learning foram treinados inicialmente com os 96 registros modeláveis de janeiro a dezembro de 2024.

### Resultados agregados

| Modelo | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Mês anterior | 26,10 | 30,36 | 5,66% |
| Sazonal (12 meses) | 20,35 | 25,57 | 4,41% |
| **Random Forest** | **19,03** | **23,63** | **4,13%** |
| Gradient Boosting | 19,64 | 26,32 | 4,26% |

### Interpretação

O baseline sazonal apresentou desempenho superior ao baseline do mês anterior nas três métricas.

Isso reforçou a importância dos padrões anuais presentes na base.

O Random Forest apresentou o melhor desempenho agregado, com MAE de 19,03 unidades.

Em relação ao baseline sazonal, a redução aproximada do MAE foi de 6,49%.

O Gradient Boosting também apresentou desempenho competitivo, porém inferior ao Random Forest na comparação agregada.

**Decisão:** selecionar o Random Forest global para avaliação final, mantendo seus parâmetros estabelecidos durante os experimentos.

---

## 4. Comparação por Categoria na Validação

O desempenho dos modelos não foi uniforme entre as oito categorias.

| Categoria | Sazonal | Random Forest | Gradient Boosting | Melhor |
|---|---:|---:|---:|---|
| Acessórios | 23,00 | 19,41 | 18,97 | Gradient Boosting |
| Arrefecimento | 26,17 | 25,17 | 25,44 | Random Forest |
| Elétrica | 20,00 | 12,25 | 16,25 | Random Forest |
| Filtros e Lubrificantes | 15,83 | 14,16 | 18,46 | Random Forest |
| Freios | 22,17 | 25,40 | 23,85 | Sazonal |
| Motor | 12,67 | 18,07 | 19,68 | Sazonal |
| Suspensão e Direção | 24,33 | 21,83 | 24,87 | Random Forest |
| Transmissão | 18,67 | 15,91 | 9,58 | Gradient Boosting |

O Random Forest apresentou o menor MAE em quatro categorias, o Gradient Boosting em duas e o baseline sazonal em duas.

### Principais observações

- **Elétrica:** o Random Forest apresentou desempenho significativamente melhor do que o baseline sazonal.
- **Transmissão:** o Gradient Boosting obteve o menor MAE, de 9,58 unidades.
- **Motor:** o baseline sazonal superou ambos os modelos de Machine Learning.
- **Freios:** o baseline sazonal também apresentou o menor erro.

Essas diferenças sugeriram a possibilidade de modelos específicos por categoria.

Entretanto, cada categoria possuía somente seis observações de validação.

Por esse motivo, a estratégia adotada foi manter um único modelo global, evitando selecionar modelos especializados com base em uma amostra temporal muito pequena.

---

## 5. Resultados do Teste Final

Após a seleção do Random Forest, o modelo foi treinado novamente com os dados de janeiro de 2024 até junho de 2025.

O teste final utilizou os seis meses seguintes, de julho a dezembro de 2025.

### Divisão final

| Conjunto | Registros | Período |
|---|---:|---|
| Treinamento ampliado | 144 | Jan/2024–Jun/2025 |
| Teste final | 48 | Jul/2025–Dez/2025 |

### Resultados

| Modelo | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Sazonal (12 meses) | 28,27 | 34,37 | 5,74% |
| **Random Forest** | **26,22** | **34,36** | **5,32%** |

### Interpretação

O Random Forest apresentou o melhor desempenho agregado no período de teste.

A redução aproximada do MAE em relação ao baseline sazonal foi de **7,25%**.

Entretanto, a diferença no RMSE foi praticamente nula, indicando que os modelos tiveram desempenho muito semelhante quando erros maiores receberam maior penalização.

O MAE também aumentou em ambos os modelos em relação à validação.

Isso sugere que o segundo semestre de 2025 apresentou maior dificuldade de previsão, mas não permite concluir, isoladamente, que houve sobreajuste do Random Forest.

### Comparação visual

![Vendas reais versus previstas no teste](../reports/figures/previsoes_teste_final.png)

O gráfico apresenta as vendas observadas e as previsões agregadas das oito categorias.

O Random Forest acompanhou parte das variações sazonais, incluindo a queda registrada em dezembro.

Entretanto, a visualização agregada deve ser interpretada com cuidado: erros positivos e negativos entre categorias podem se compensar na soma.

---

## 6. Análise dos Erros por Categoria no Teste

| Categoria | MAE Random Forest | MAE Sazonal | Diferença RF − Sazonal |
|---|---:|---:|---:|
| Acessórios | 13,53 | 26,33 | -12,80 |
| Arrefecimento | 20,22 | 19,00 | +1,22 |
| Elétrica | 25,05 | 26,33 | -1,28 |
| Filtros e Lubrificantes | 37,05 | 38,83 | -1,78 |
| Freios | 24,36 | 34,67 | -10,31 |
| Motor | 20,65 | 20,83 | -0,18 |
| Suspensão e Direção | 39,66 | 32,67 | +6,99 |
| Transmissão | 29,20 | 27,50 | +1,70 |

Valores negativos na última coluna indicam vantagem do Random Forest.

### Principais descobertas

**Acessórios:** apresentou a maior melhoria do Random Forest, reduzindo o MAE em aproximadamente 48,6% em comparação ao baseline sazonal.

**Freios:** o Random Forest reduziu o erro de 34,67 para 24,36 unidades.

**Suspensão e Direção:** apresentou o maior MAE do Random Forest no teste, de 39,66 unidades, e o baseline sazonal obteve desempenho superior.

**Motor:** os modelos apresentaram desempenho praticamente equivalente.

No total, o Random Forest apresentou menor MAE em cinco das oito categorias.

### Gráfico de comparação

![MAE por categoria no teste](../reports/figures/mae_categoria_teste.png)

### Interpretação

Os resultados mostram que um modelo pode apresentar o melhor desempenho geral sem necessariamente ser superior em todas as séries individuais.

Essa diferença é especialmente relevante em aplicações empresariais, nas quais categorias podem possuir comportamentos próprios.

Entretanto, os resultados do teste foram utilizados para análise e documentação, não para redefinir a escolha do modelo ou ajustar seus hiperparâmetros.

---

## 7. Previsão para Janeiro de 2026

Após a avaliação final, o Random Forest foi treinado novamente com todos os 192 registros modeláveis disponíveis até dezembro de 2025.

A previsão foi construída utilizando atributos calculados a partir do histórico conhecido até esse período.

### Previsões por categoria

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
| **Total** | **3.395** |

A categoria Transmissão apresentou a maior previsão individual, enquanto Freios apresentou a menor.

### Comparação com o histórico

A média de unidades vendidas nos meses de janeiro de 2023 a 2025 foi de aproximadamente **3.265,67 unidades**.

A previsão de 3.395 unidades para janeiro de 2026 ficou aproximadamente **3,96% acima dessa média histórica**.

Essa proximidade sugere coerência com o comportamento sazonal observado, mas não constitui uma validação da precisão para janeiro de 2026.

### Visualização final

![Previsão para janeiro de 2026](../reports/figures/previsao_janeiro_2026.png)

O gráfico apresenta as vendas mensais observadas em 2025 e a previsão produzida para janeiro de 2026.

A linha tracejada identifica a previsão, enquanto a linha contínua representa os valores observados.

**Importante:** janeiro de 2026 é posterior ao fim do histórico da base sintética, mas anterior à data atual. Portanto, o resultado deve ser apresentado como uma simulação retrospectiva de previsão, não como uma previsão atualizada.

---

## 8. Aplicações Potenciais

Em um ambiente operacional real, previsões mensais por categoria poderiam apoiar:

### Planejamento de compras

Estimar volumes futuros de vendas para subsidiar decisões de aquisição de mercadorias.

### Gestão de estoque

Identificar categorias que podem exigir maior acompanhamento de reposição.

### Planejamento comercial

Antecipar oscilações sazonais e apoiar o planejamento de campanhas e operações.

### Alocação de recursos

Fornecer informações complementares para decisões de capital investido em estoque.

Entretanto, a previsão de vendas, isoladamente, não determina a quantidade ideal de compra.

Para isso, seriam necessários fatores adicionais, como estoque disponível, prazo de entrega, estoque de segurança, pedidos em aberto e custos operacionais.

---

## 9. Limitações dos Resultados

As principais limitações são:

- **Dados sintéticos:** os resultados não demonstram desempenho em uma operação comercial real.
- **Histórico reduzido:** existem apenas 36 meses por categoria.
- **Teste limitado:** o conjunto final possui seis meses, restringindo conclusões sobre estabilidade de longo prazo.
- **Granularidade:** as previsões são mensais por categoria, não por produto.
- **Disponibilidade de informações:** os modelos pressupõem acesso às vendas reais dos períodos anteriores.
- **Ausência de fatores externos:** preços futuros, promoções, condições macroeconômicas e eventos excepcionais não foram incorporados.
- **Incerteza:** as previsões são pontuais e não possuem intervalos de previsão calibrados.
- **Demanda versus vendas:** o histórico contém vendas observadas, não necessariamente toda a demanda existente.

Essas limitações devem ser consideradas antes de qualquer aplicação operacional.

---

## 10. Possíveis Melhorias Futuras

Entre as evoluções que podem ser exploradas estão:

1. Avaliação temporal com múltiplas janelas de validação (*rolling-origin*).
2. Teste de modelos de séries temporais especializados.
3. Comparação com modelos simples adicionais, como médias móveis.
4. Inclusão de variáveis externas e informações de calendário.
5. Investigação de modelos por categoria ou grupos de categorias.
6. Construção de intervalos de previsão.
7. Ampliação do histórico disponível.
8. Desenvolvimento de uma interface ou API para geração de previsões.
9. Integração das previsões com indicadores de estoque e reposição.
10. Adaptação para previsão por SKU, caso exista histórico suficiente.

Essas melhorias representam possibilidades de evolução, não funcionalidades já implementadas.

---

## 11. Conclusão

O AutoParts Demand Forecasting demonstrou a aplicação de técnicas de Ciência de Dados para prever vendas mensais a partir de dados históricos.

A análise exploratória identificou indícios de sazonalidade, que foram incorporados à engenharia de atributos.

A comparação entre quatro métodos mostrou que o Random Forest apresentou o melhor desempenho agregado na validação.

No teste final, o modelo manteve vantagem sobre o baseline sazonal, com **MAE de 26,22 unidades e WAPE de 5,32%**.

A avaliação por categoria também mostrou que a superioridade do modelo não foi uniforme, evidenciando a importância de analisar resultados agregados e específicos.

Após o treinamento com todo o histórico modelável, o sistema gerou uma previsão de **3.395 unidades vendidas para janeiro de 2026**, distribuídas entre oito categorias.

O projeto demonstra competências em preparação de dados, análise exploratória, engenharia de atributos temporais, treinamento de modelos, validação cronológica e comunicação de resultados.

**Todos os resultados foram obtidos com dados sintéticos e possuem finalidade educacional e de portfólio profissional.**