# previsao-hipertireoidismo
Desenvolvimento de um modelo de Machine Learning para classificação e previsão de hipertireoidismo a partir de dados clínicos e laboratoriais, com comparação de algoritmos e otimização de hiperparâmetros

![Gráfico de barras](imagens/diagnostico_sexo.png)
![Curva ROC-AUC](imagens/curva_roc_rf.png)
![Comportamento variáveis](imagens/tsh_tt4_fti.png)

## Sobre o projeto

Este projeto tem como objetivo desenvolver modelos de Machine Learning capazes de identificar padrões em dados clínicos e laboratoriais de pacientes para prever a presença ou ausência de hipertireoidismo.

A proposta consiste em utilizar técnicas de aprendizado supervisionado, especificamente de classificação binária, para explorar a relação entre características demográficas, histórico médico e exames laboratoriais, buscando identificar pacientes com maior probabilidade de apresentar diagnóstico positivo para hipertireoidismo.

O projeto também busca comparar diferentes algoritmos de classificação, avaliar seus desempenhos e selecionar o modelo com melhor capacidade de identificação dos casos positivos, priorizando a redução de falsos negativos.

## Problema de negócio

O desenvolvimento de ferramentas computacionais capazes de identificar padrões em dados clínicos pode contribuir para processos de triagem e investigação de possíveis alterações na função tireoidiana.

Nesse contexto, o projeto propõe a construção de um modelo preditivo que auxilie na identificação de pacientes com hipertireoidismo, utilizando informações disponíveis em seus históricos médicos e exames laboratoriais.

O objetivo é explorar o potencial do Machine Learning como ferramenta de apoio à identificação de casos suspeitos, contribuindo para a priorização de pacientes que possam necessitar de investigação clínica adicional.

## Base de dados

O projeto utiliza uma base de dados aberta contendo informações clínicas e laboratoriais de 3.772 pacientes.

As variáveis contemplam diferentes dimensões:

- **Demográficas:** idade e sexo dos pacientes.
- **Histórico médico:** uso de medicamentos, gravidez, histórico de cirurgia na tireoide, tratamento com iodo radioativo, presença de bócio, tumor e outras condições clínicas.
- **Exames laboratoriais:** TSH, T3, TT4, T4U e FTI.
- **Informações complementares:** indicadores de realização dos exames e origem do encaminhamento médico.

A variável-alvo é `binaryClass`, que representa a classificação diagnóstica dos pacientes:

- `1`: Diagnóstico positivo para hipertireoidismo.
- `0`: Diagnóstico negativo para hipertireoidismo.

A base apresenta desbalanceamento entre as classes, com aproximadamente 92,3% de diagnósticos positivos e 7,7% de diagnósticos negativos.

## Etapas do projeto

### 1. Conhecimento e tratamento dos dados

Foi realizada uma inspeção inicial da base para compreender sua estrutura, identificar os tipos de variáveis e verificar a presença de valores inválidos e ausentes.

As principais etapas de tratamento incluíram:

- Identificação e substituição de valores inválidos por valores ausentes (`NaN`).
- Conversão das variáveis numéricas para os tipos adequados.
- Imputação de valores ausentes utilizando mediana e moda.
- Identificação e tratamento de valores extremos na variável idade.
- Análise de outliers nos exames laboratoriais por meio do intervalo interquartil (IQR).
- Remoção de variáveis sem informação útil para a análise, como TBG e TBG measured.

Os valores extremos dos exames laboratoriais foram preservados quando considerados plausíveis no contexto clínico, evitando a remoção de informações potencialmente relevantes.

### 2. Análise Exploratória dos Dados (EDA)

A análise exploratória buscou compreender o comportamento das variáveis e investigar possíveis relações com o diagnóstico de hipertireoidismo.

Foram utilizadas técnicas de estatística descritiva e visualização de dados, incluindo:

- Distribuição das variáveis demográficas.
- Análise da frequência das variáveis categóricas.
- Histogramas e boxplots dos exames laboratoriais.
- Identificação de correlações entre as variáveis e o diagnóstico.
- Comparação das distribuições dos exames entre pacientes positivos e negativos.
- Teste estatístico não paramétrico de Mann-Whitney.

A análise destacou diferenças nas distribuições de TSH, T3, TT4 e FTI entre os grupos de diagnóstico positivo e negativo.

### 3. Pré-processamento e preparação dos dados

Para a etapa de modelagem, foram realizadas as seguintes transformações:

- Codificação das variáveis binárias.
- Codificação da variável sexo.
- Transformação da variável-alvo em formato numérico.
- One-Hot Encoding para a variável de origem do encaminhamento.
- Imputação de valores ausentes.
- Padronização das variáveis numéricas.
- Separação entre variáveis preditoras (X) e variável-alvo (y).

A base foi dividida em 80% para treinamento e 20% para teste, utilizando estratificação para preservar a proporção das classes.

O pré-processamento foi incorporado aos pipelines dos modelos, permitindo que os parâmetros de imputação e padronização fossem ajustados exclusivamente nos dados de treinamento, inclusive durante a validação cruzada.

### 4. Construção e avaliação dos modelos

Foram desenvolvidas diferentes versões de modelos de classificação, com o objetivo de comparar seus desempenhos e investigar estratégias para lidar com o desbalanceamento da variável-alvo.

Os algoritmos e estratégias avaliados incluíram:

- Regressão Logística.
- Regressão Logística com validação cruzada.
- Regressão Logística com otimização de hiperparâmetros.
- Regressão Logística com balanceamento de classes.
- Random Forest.
- Random Forest com validação cruzada.
- Random Forest com validação cruzada e otimização de hiperparâmetros.

Para a otimização dos modelos, foi utilizado o GridSearchCV, enquanto a validação cruzada foi realizada pelo método Stratified K-Fold, com cinco partições.

### 5. Métricas de avaliação

Considerando o desbalanceamento da base e a importância de identificar corretamente os pacientes com hipertireoidismo, foram utilizadas diferentes métricas de avaliação:

- **Acurácia (Accuracy):** proporção de classificações corretas.
- **Precisão (Precision):** proporção de previsões positivas que realmente pertencem à classe positiva.
- **Sensibilidade (Recall):** proporção de pacientes positivos corretamente identificados.
- **F1-score:** média harmônica entre precisão e sensibilidade.
- **AUC-ROC:** capacidade de discriminação entre as classes.
- **Matriz de confusão:** identificação de verdadeiros positivos, verdadeiros negativos, falsos positivos e falsos negativos.

A sensibilidade (Recall) recebeu atenção especial durante a comparação dos modelos, devido à necessidade de reduzir a quantidade de falsos negativos.

## Resultados

Após a comparação dos modelos, o **Random Forest com validação cruzada e ajuste de hiperparâmetros** foi selecionado como modelo final.

Os resultados obtidos no conjunto de teste foram:

| Métrica | Resultado |
|---|---:|
| Acurácia | 99,74% |
| Precisão | 100% |
| Recall | 99,71% |
| F1-score | 99,86% |
| F1-score médio na validação cruzada | 99,68% |

### Matriz de confusão

O modelo apresentou os seguintes resultados:

- Verdadeiros negativos: 58
- Verdadeiros positivos: 695
- Falsos positivos: 0
- Falsos negativos: 2

Os resultados demonstram uma elevada capacidade de identificação dos pacientes positivos, com apenas dois falsos negativos no conjunto de teste.

### Importância das variáveis

A análise de importância das variáveis do Random Forest destacou os exames laboratoriais como os principais atributos utilizados pelo modelo.

As três variáveis de maior importância foram:

1. **TSH:** aproximadamente 57%.
2. **TT4:** aproximadamente 11,2%.
3. **FTI:** aproximadamente 10,3%.

Juntas, essas variáveis concentraram aproximadamente 77,5% da importância total atribuída pelo modelo.

Outras variáveis, como uso de tiroxina, T3, T4U e idade, também contribuíram para as previsões.

## Conclusões

O projeto demonstrou o potencial de algoritmos de Machine Learning para identificar padrões associados ao diagnóstico de hipertireoidismo a partir de informações clínicas e laboratoriais.

Entre os modelos avaliados, o Random Forest com validação cruzada e otimização de hiperparâmetros apresentou o melhor resultado geral, alcançando F1-score de 99,86% e sensibilidade de 99,71% no conjunto de teste.

A análise de importância das variáveis também destacou a relevância dos indicadores laboratoriais, especialmente TSH, TT4 e FTI, para as decisões realizadas pelo modelo.

Apesar dos resultados elevados, é importante considerar que o modelo foi desenvolvido utilizando uma base de dados específica. Seu desempenho precisa ser avaliado em outras populações e conjuntos de dados antes de qualquer aplicação prática.

Além disso, deve-se investigar se as variáveis laboratoriais utilizadas participam diretamente da definição do diagnóstico original, uma vez que isso poderia superestimar o desempenho preditivo.

**A proposta é utilizar o modelo como ferramenta de apoio à triagem e à investigação clínica, não como substituto do diagnóstico ou da avaliação médica.**

## Tecnologias e bibliotecas utilizadas

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn

## Como executar o projeto

1. Clone este repositório:

```bash
git clone URL_DO_REPOSITORIO
```

2. Acesse o diretório:

```bash
cd previsao-hipertireoidismo
```

3. Instale as bibliotecas necessárias:

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn
```

4. Execute o script:

```bash
python hipertireoidismo-previsao.py
```

**Observação:** o script utiliza o arquivo CSV diretamente do diretório de execução e gera arquivos CSV com as divisões de treinamento e teste, além de apresentar os gráficos e resultados das análises e dos modelos.

## Limitações e considerações

Os resultados apresentados não representam validação clínica do modelo. Sua utilização em contextos reais exigiria validação externa, avaliação de possíveis vieses e investigação de possíveis relações entre as variáveis preditoras e a definição do diagnóstico original.
